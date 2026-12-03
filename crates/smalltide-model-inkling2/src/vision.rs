//! Inkling 2's vision tower (transformers' Inkling2VisionModel; ported from TideLM's
//! inkling_vision.rs): an image's patches (bf16 `[tokens x 4][20 x 20 x 3]`, token-major, a token's
//! 2 x 2 patches in (in_row, in_col) order, each (y, x, channel)) in, one `text_hidden`-wide f32 row
//! an image token out - the rows the image placeholders take in place of their embeddings.
//!
//! Nothing of the tower is resident: its weights (636 MB BF16) stay in the checkpoint file and are
//! streamed through a pinned staging buffer into one device buffer a layer at a time, the scratch
//! is allocated for the image and freed after it. The text engine's pools are not touched.
//!
//! The sequence is [class token; patches]. Embeddings: patch_embedding (K padded 1200 -> 1216)
//! plus the learned 32 x 32 position table resampled bilinearly (half-pixel centres, taps clamped)
//! to the image's patch grid; the class token is class_embedding + cls_position_embedding; ln_pre.
//! Per layer: LayerNorm, q | k | v with biases, axial 2D RoPE (theta 1e4; patches at (row + 1,
//! col + 1), the class token at (0, 0)), full attention, out_proj, LayerScale, residual; LayerNorm,
//! fc + GELU (erf), proj, LayerScale, residual. No final norm. The merger: a token's 4 patch rows
//! are one row of 4096, proj_in, GELU, proj_out. Activations are f32 (the reference's are bf16:
//! the rows agree to rounding).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use smalltide_core::{ComputeBackend, DeviceBuf, Event, PinnedBuf, Result, SmallTideError, Stream};
use smalltide_io::safetensors::inspect_safetensors_header;

const D: usize = 1024;
const HEADS: usize = 16;
const HD: usize = 64;
const INTER: usize = 4096;
const DEPTH: usize = 23;
/// a patch's values: 20 x 20 x 3
pub const PATCH_K: usize = 1200;
/// padded to the GEMM's multiple of 32
const PATCH_KP: usize = 1216;
/// patches a token (2 x 2)
pub const PER_TOKEN: usize = 4;
/// side of the learned position table
const SIDE: usize = 32;
const PROJ: usize = 4096;
const EPS: f32 = 1e-5;
const THETA: f32 = 10000.0;
/// rows of the MLP's 4096-wide activation held at once
const MLP_ROWS: usize = 1024;
const P: &str = "model.visual.";

fn err(m: String) -> SmallTideError {
    SmallTideError::InvalidModel(m)
}

fn bf(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// fp32 -> bf16, round to nearest even
fn to_bf(f: f32) -> u16 {
    let b = f.to_bits();
    if f.is_nan() {
        return ((b >> 16) | 0x40) as u16;
    }
    (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

/// One axis' two taps into the position table and their weights for index `i` of `size`
/// (bilinear, align_corners False, border padding).
fn taps(i: usize, size: usize) -> ([usize; 2], [f32; 2]) {
    let src = (i as f32 + 0.5) * SIDE as f32 / size as f32 - 0.5;
    let fl = src.floor();
    let tap = |o: i64| (fl as i64 + o).clamp(0, SIDE as i64 - 1) as usize;
    let w = |o: f32| (1.0 - (src - fl - o).abs()).max(0.0);
    ([tap(0), tap(1)], [w(0.0), w(1.0)])
}

/// How a tensor is stored in the file. The tower always reads BF16 in the safetensors layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stored {
    /// BF16, the layout the tower reads (safetensors, and the GGUF matrices)
    Bf16,
    /// F32 (the mmproj GGUF's vectors and tables: BF16 widened, so narrowing is exact)
    F32,
    /// F32 conv2d patch embedding `[out][channel][y][x]` (the mmproj GGUF): back to the linear
    /// `[out][(y * 20 + x) * 3 + channel]` layout of the checkpoint
    F32PatchConv,
    /// FITQ `int8row` lookup table (`scale` fp16 `[rows]` + `u8` `[rows * cols]`) decoded to BF16.
    Int8Row { scale_off: u64, rows: usize, cols: usize },
}

/// A tensor's place: file offset, bytes the tower reads (BF16), storage.
#[derive(Debug, Clone, Copy)]
struct At {
    off: u64,
    len: usize,
    stored: Stored,
}

/// Where the tower's tensors are in the checkpoint file (safetensors) or in a llama.cpp
/// `mmproj` GGUF (projector type `inkling2v`).
pub struct VisionTower {
    path: PathBuf,
    /// name (safetensors name without `model.visual.`) -> place
    at: BTreeMap<String, At>,
    /// width of a feature row (the language model's hidden size)
    pub out: usize,
}

/// The safetensors name (without `model.visual.`) of a llama.cpp `inkling2v` mmproj tensor.
fn mmproj_to_safetensors(name: &str) -> Option<String> {
    let fixed = match name {
        "v.class_embd" => Some("backbone.embeddings.class_embedding"),
        "v.class_position_embd.weight" => Some("backbone.embeddings.cls_position_embedding"),
        "v.patch_embd.weight" => Some("backbone.embeddings.patch_embedding.weight"),
        "v.position_embd.weight" => Some("backbone.embeddings.position_embedding"),
        "v.pre_ln.weight" => Some("backbone.ln_pre.weight"),
        "v.pre_ln.bias" => Some("backbone.ln_pre.bias"),
        "mm.1.weight" => Some("proj_in.weight"),
        "mm.2.weight" => Some("proj_out.weight"),
        _ => None,
    };
    if let Some(f) = fixed {
        return Some(f.to_string());
    }
    let rest = name.strip_prefix("v.blk.")?;
    let (i, t) = rest.split_once('.')?;
    let i: usize = i.parse().ok()?;
    let mapped = match t {
        "attn_q.weight" => "self_attn.q_proj.weight",
        "attn_k.weight" => "self_attn.k_proj.weight",
        "attn_v.weight" => "self_attn.v_proj.weight",
        "attn_q.bias" => "self_attn.q_proj.bias",
        "attn_k.bias" => "self_attn.k_proj.bias",
        "attn_v.bias" => "self_attn.v_proj.bias",
        "attn_out.weight" => "self_attn.out_proj.weight",
        "attn_out.bias" => "self_attn.out_proj.bias",
        "ln1.weight" => "ln_1.weight",
        "ln1.bias" => "ln_1.bias",
        "ls1.weight" => "ls_1.gamma",
        "ln2.weight" => "ln_2.weight",
        "ln2.bias" => "ln_2.bias",
        "ls2.weight" => "ls_2.gamma",
        "ffn_up.weight" => "mlp.c_fc.weight",
        "ffn_up.bias" => "mlp.c_fc.bias",
        "ffn_down.weight" => "mlp.c_proj.weight",
        "ffn_down.bias" => "mlp.c_proj.bias",
        _ => return None,
    };
    Some(format!("backbone.layers.{i}.{mapped}"))
}

/// F32 -> BF16 for a run of little-endian f32 bytes (exact for widened BF16 values).
fn f32_bytes_to_bf16(src: &[u8], dst: &mut [u8]) {
    for (o, c) in dst.chunks_exact_mut(2).zip(src.chunks_exact(4)) {
        let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        o.copy_from_slice(&to_bf(v).to_le_bytes());
    }
}

/// The conv2d patch embedding `[D][3][20][20]` (bf16) back to the linear `[D][20 * 20 * 3]`
/// layout, patch values in (y, x, channel) order.
fn unconv_patch(conv: &[u16]) -> Vec<u16> {
    const PS: usize = 20;
    let mut out = vec![0u16; conv.len()];
    let per = 3 * PS * PS;
    for (src, dst) in conv.chunks_exact(per).zip(out.chunks_exact_mut(per)) {
        for c in 0..3 {
            for y in 0..PS {
                for x in 0..PS {
                    dst[(y * PS + x) * 3 + c] = src[(c * PS + y) * PS + x];
                }
            }
        }
    }
    out
}

/// A layer's pieces in the device weight buffer, byte offsets (each a multiple of 256).
struct Bundle {
    names: Vec<(String, usize, usize)>, // (tensor, offset, bytes)
    bytes: usize,
}

fn bundle(pieces: &[(String, usize)]) -> Bundle {
    let mut off = 0usize;
    let mut names = Vec::new();
    for (n, b) in pieces {
        names.push((n.clone(), off, *b));
        off += b.div_ceil(256) * 256;
    }
    Bundle { names, bytes: off }
}

fn layer_pieces(i: usize) -> Vec<(String, usize)> {
    let l = format!("backbone.layers.{i}.");
    let a = format!("{l}self_attn.");
    vec![
        (format!("{a}q_proj.weight"), 2 * D * D),
        (format!("{a}k_proj.weight"), 2 * D * D),
        (format!("{a}v_proj.weight"), 2 * D * D),
        (format!("{a}q_proj.bias"), 2 * D),
        (format!("{a}k_proj.bias"), 2 * D),
        (format!("{a}v_proj.bias"), 2 * D),
        (format!("{a}out_proj.weight"), 2 * D * D),
        (format!("{a}out_proj.bias"), 2 * D),
        (format!("{l}ln_1.weight"), 2 * D),
        (format!("{l}ln_1.bias"), 2 * D),
        (format!("{l}ls_1.gamma"), 2 * D),
        (format!("{l}ln_2.weight"), 2 * D),
        (format!("{l}ln_2.bias"), 2 * D),
        (format!("{l}ls_2.gamma"), 2 * D),
        (format!("{l}mlp.c_fc.weight"), 2 * INTER * D),
        (format!("{l}mlp.c_fc.bias"), 2 * INTER),
        (format!("{l}mlp.c_proj.weight"), 2 * D * INTER),
        (format!("{l}mlp.c_proj.bias"), 2 * D),
    ]
}

/// What an encode took, for the log.
#[derive(Debug, Clone, Copy, Default)]
pub struct EncodeStats {
    pub tokens: usize,
    pub ms: f64,
    pub device_bytes: usize,
}

impl VisionTower {
    /// The tower of the checkpoint at `safetensors` (only its header is read).
    pub fn open(safetensors: &Path, text_hidden: usize) -> Result<Self> {
        let hdr = inspect_safetensors_header(safetensors)?;
        let base = 8 + hdr.header_len;
        let mut at = BTreeMap::new();
        for (name, e) in &hdr.tensors {
            if let Some(n) = name.strip_prefix(P) {
                if e.dtype != "BF16" {
                    return Err(err(format!("{name}: {} (BF16 expected)", e.dtype)));
                }
                at.insert(
                    n.to_string(),
                    At { off: base + e.data_offsets[0] as u64, len: e.data_offsets[1] - e.data_offsets[0], stored: Stored::Bf16 },
                );
            }
        }
        let t = VisionTower { path: safetensors.to_path_buf(), at, out: text_hidden };
        t.check()?;
        Ok(t)
    }

    /// The tower of a llama.cpp `mmproj` GGUF of Inkling 2 (`clip.vision.projector_type` =
    /// `inkling2v`, e.g. `mmproj-Inkling-2-Mini-BF16.gguf`): BF16 matrices, F32 vectors and
    /// tables, the patch embedding laid out as a conv2d. Only the header is read here.
    pub fn open_mmproj(gguf: &Path, text_hidden: usize) -> Result<Self> {
        let g = smalltide_io::gguf::Gguf::open(gguf).map_err(|e| err(format!("{}: {e}", gguf.display())))?;
        let meta_u = |k: &str| g.meta_u64(k);
        match g.meta_str("clip.vision.projector_type") {
            Some("inkling2v") => {}
            other => return Err(err(format!("{}: projector type {other:?} (inkling2v expected)", gguf.display()))),
        }
        let want_meta = [
            ("clip.vision.embedding_length", D),
            ("clip.vision.feed_forward_length", INTER),
            ("clip.vision.block_count", DEPTH),
            ("clip.vision.attention.head_count", HEADS),
            ("clip.vision.patch_size", 20),
            ("clip.vision.spatial_merge_size", 2),
            ("clip.vision.projection_dim", text_hidden),
        ];
        for (k, v) in want_meta {
            if let Some(got) = meta_u(k) {
                if got as usize != v {
                    return Err(err(format!("{}: {k} = {got} ({v} expected)", gguf.display())));
                }
            }
        }
        let mut at = BTreeMap::new();
        for ti in &g.tensors {
            let Some(n) = mmproj_to_safetensors(&ti.name) else { continue };
            let ne = ti.ne as usize;
            let stored = match (ti.ggml_type, n.as_str()) {
                (0, "backbone.embeddings.patch_embedding.weight") => {
                    if ti.dims != [20, 20, 3, D as u64] {
                        return Err(err(format!("{}: dims {:?} ([20, 20, 3, {D}] expected)", ti.name, ti.dims)));
                    }
                    Stored::F32PatchConv
                }
                (0, _) => Stored::F32,
                (30, _) => Stored::Bf16,
                (ty, _) => {
                    return Err(err(format!(
                        "{}: {} (BF16 or F32 expected)",
                        ti.name,
                        smalltide_io::gguf::ggml_type_name(ty)
                    )))
                }
            };
            at.insert(n, At { off: g.data_start + ti.offset, len: 2 * ne, stored });
        }
        let t = VisionTower { path: gguf.to_path_buf(), at, out: text_hidden };
        t.check()?;
        Ok(t)
    }

    /// The vision tower embedded inside a `.fitq` checkpoint (`model.visual.*`).
    pub fn open_fitq(fitq_path: &Path, text_hidden: usize) -> Result<Self> {
        use smalltide_io::fitq::{FitqFile, FitqKind};
        let fitq = FitqFile::open(fitq_path).map_err(|e| err(format!("{}: {e}", fitq_path.display())))?;
        let mut at = BTreeMap::new();
        for (name, rec) in &fitq.tensors {
            let Some(n) = name.strip_prefix(P) else { continue };
            match &rec.kind {
                FitqKind::Exact { dtype } if dtype == "BF16" => {
                    let (off, len) = rec.part("data")?;
                    at.insert(
                        n.to_string(),
                        At { off: fitq.data_start + off, len: len as usize, stored: Stored::Bf16 },
                    );
                }
                FitqKind::Exact { dtype } if dtype == "F32" => {
                    let (off, len) = rec.part("data")?;
                    at.insert(
                        n.to_string(),
                        At { off: fitq.data_start + off, len: (len as usize) / 2, stored: Stored::F32 },
                    );
                }
                FitqKind::Int8Row => {
                    if rec.shape.len() != 2 {
                        return Err(err(format!("{name}: expected 2D shape for int8row")));
                    }
                    let (rows, cols) = (rec.shape[0], rec.shape[1]);
                    let (s_off, s_len) = rec.part("scale")?;
                    let (u_off, u_len) = rec.part("u8")?;
                    if s_len as usize != rows * 2 || u_len as usize != rows * cols {
                        return Err(err(format!("{name}: int8row part length mismatch")));
                    }
                    at.insert(
                        n.to_string(),
                        At {
                            off: fitq.data_start + u_off,
                            len: rows * cols * 2,
                            stored: Stored::Int8Row {
                                scale_off: fitq.data_start + s_off,
                                rows,
                                cols,
                            },
                        },
                    );
                }
                other => {
                    return Err(err(format!("{name}: unsupported vision FITQ kind {other:?}")));
                }
            }
        }
        let t = VisionTower { path: fitq_path.to_path_buf(), at, out: text_hidden };
        t.check()?;
        Ok(t)
    }

    /// Every tensor the tower reads is there, with the size it is written for.
    fn check(&self) -> Result<()> {
        let text_hidden = self.out;
        let mut want: Vec<(String, usize)> = vec![
            ("backbone.embeddings.patch_embedding.weight".into(), 2 * D * PATCH_K),
            ("backbone.embeddings.position_embedding".into(), 2 * SIDE * SIDE * D),
            ("backbone.embeddings.class_embedding".into(), 2 * D),
            ("backbone.embeddings.cls_position_embedding".into(), 2 * D),
            ("backbone.ln_pre.weight".into(), 2 * D),
            ("backbone.ln_pre.bias".into(), 2 * D),
            ("proj_in.weight".into(), 2 * PROJ * PER_TOKEN * D),
            ("proj_out.weight".into(), 2 * text_hidden * PROJ),
        ];
        for i in 0..DEPTH {
            want.extend(layer_pieces(i));
        }
        for (n, b) in &want {
            match self.at.get(n) {
                Some(a) if a.len == *b => {}
                Some(a) => return Err(err(format!("{P}{n}: {} bytes ({b} expected)", a.len))),
                None => return Err(err(format!("{P}{n}: not in the checkpoint"))),
            }
        }
        if self.at.contains_key(&format!("backbone.layers.{DEPTH}.ln_1.weight")) {
            return Err(err(format!("the vision tower has more than {DEPTH} layers")));
        }
        Ok(())
    }

    /// The tensor `name` as BF16 bytes in the checkpoint's layout into `dst`.
    fn read_into(&self, f: &mut File, name: &str, dst: &mut [u8]) -> Result<()> {
        let &At { off, len, stored } = self.at.get(name).ok_or_else(|| err(format!("{P}{name}: not in the checkpoint")))?;
        if len != dst.len() {
            return Err(err(format!("{P}{name}: {len} bytes ({} expected)", dst.len())));
        }
        f.seek(SeekFrom::Start(off))?;
        match stored {
            Stored::Bf16 => f.read_exact(dst)?,
            Stored::F32 | Stored::F32PatchConv => {
                let mut wide = vec![0u8; 2 * len];
                f.read_exact(&mut wide)?;
                f32_bytes_to_bf16(&wide, dst);
                if stored == Stored::F32PatchConv {
                    let conv: Vec<u16> = dst.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                    for (o, v) in dst.chunks_exact_mut(2).zip(unconv_patch(&conv)) {
                        o.copy_from_slice(&v.to_le_bytes());
                    }
                }
            }
            Stored::Int8Row { scale_off, rows, cols } => {
                use smalltide_io::fitq::f16_to_f32;
                let mut u8_buf = vec![0u8; rows * cols];
                f.read_exact(&mut u8_buf)?;
                let mut scale_buf = vec![0u8; rows * 2];
                f.seek(SeekFrom::Start(scale_off))?;
                f.read_exact(&mut scale_buf)?;
                for r in 0..rows {
                    let s = f16_to_f32(u16::from_le_bytes([scale_buf[2 * r], scale_buf[2 * r + 1]]));
                    let src = &u8_buf[r * cols..(r + 1) * cols];
                    let out = &mut dst[r * cols * 2..(r + 1) * cols * 2];
                    for (c, &u) in src.iter().enumerate() {
                        let b = to_bf(s * ((u as i32 - 128) as f32)).to_le_bytes();
                        out[2 * c] = b[0];
                        out[2 * c + 1] = b[1];
                    }
                }
            }
        }
        Ok(())
    }

    fn read_u16(&self, f: &mut File, name: &str, elems: usize) -> Result<Vec<u16>> {
        let mut b = vec![0u8; elems * 2];
        self.read_into(f, name, &mut b)?;
        Ok(b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
    }

    /// Device bytes an encode of `tokens` image tokens allocates (weights buffer and scratch).
    pub fn device_bytes(&self, tokens: usize) -> usize {
        let s = PER_TOKEN * tokens + 1;
        let w = self.weight_buf_bytes();
        w + 4 * (PER_TOKEN * tokens * PATCH_KP + 3 * s * D + s * 3 * D + 2 * s * 32 + s.min(MLP_ROWS) * INTER + tokens * PROJ + tokens * self.out)
    }

    fn weight_buf_bytes(&self) -> usize {
        let layer = bundle(&layer_pieces(0)).bytes;
        layer.max(2 * PROJ * PER_TOKEN * D).max(2 * self.out * PROJ).max(2 * D * PATCH_KP + 1024)
    }

    /// One image of `rows` x `cols` tokens: `patches` bf16 `[rows * cols * 4][1200]` (token-major,
    /// (in_row, in_col) within a token, each patch (y, x, channel), normalized) -> the feature rows
    /// f32 `[rows * cols][out]`. Every device and pinned buffer it takes is freed before it returns.
    pub fn encode<B: ComputeBackend>(&self, b: &B, st: Stream, patches: &[u16], rows: usize, cols: usize) -> Result<(Vec<f32>, EncodeStats)> {
        let t = rows.checked_mul(cols).unwrap_or(0);
        if t == 0 || patches.len() != t * PER_TOKEN * PATCH_K {
            return Err(err(format!("vision: an image of {rows} x {cols} tokens, {} patch values", patches.len())));
        }
        let t0 = std::time::Instant::now();
        let mut dev: Vec<DeviceBuf> = Vec::new();
        let mut pin: Vec<PinnedBuf> = Vec::new();
        let mut evs: Vec<Event> = Vec::new();
        let r = self.encode_inner(b, st, patches, rows, cols, &mut dev, &mut pin, &mut evs);
        // nothing may still be reading the buffers when they go
        let _ = b.sync_stream(st);
        let bytes: usize = dev.iter().map(|d| d.size_bytes).sum();
        for d in dev {
            let _ = b.free_device(d);
        }
        for p in pin {
            let _ = b.free_pinned(p);
        }
        for e in evs {
            let _ = b.destroy_event(e);
        }
        r.map(|v| (v, EncodeStats { tokens: t, ms: t0.elapsed().as_secs_f64() * 1e3, device_bytes: bytes }))
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_inner<B: ComputeBackend>(&self, b: &B, st: Stream, patches: &[u16], rows: usize, cols: usize,
        dev: &mut Vec<DeviceBuf>, pin: &mut Vec<PinnedBuf>, evs: &mut Vec<Event>) -> Result<Vec<f32>> {
        let t = rows * cols;
        let (n, gh, gw) = (PER_TOKEN * t, 2 * rows, 2 * cols);
        let s = n + 1;
        let out_w = self.out;
        let mut f = File::open(&self.path)?;
        let mut dalloc = |bytes: usize| -> Result<DeviceBuf> {
            let d = b.alloc_device(bytes)?;
            dev.push(d);
            Ok(d)
        };
        let wbytes = self.weight_buf_bytes();
        let wbuf = dalloc(wbytes)?;
        let d_patch = dalloc(4 * n * PATCH_KP)?;
        let x = dalloc(4 * s * D)?;
        let h = dalloc(4 * s * D)?;
        let att = dalloc(4 * s * D)?;
        let qkv = dalloc(4 * s * 3 * D)?;
        let cs = dalloc(4 * s * 32)?;
        let sn = dalloc(4 * s * 32)?;
        let mo = dalloc(4 * s.min(MLP_ROWS) * INTER)?;
        let y = dalloc(4 * t * PROJ)?;
        let outb = dalloc(4 * t * out_w)?;
        // two pinned staging buffers: a layer's weights are read from the file into one while the
        // GPU still computes with the previous layer's
        let stage_bytes = wbytes.max(4 * n * PATCH_KP).max(4 * s * D);
        let mut stage = Vec::new();
        for _ in 0..2 {
            let pb = b.alloc_pinned(stage_bytes)?;
            pin.push(pb);
            let ev = b.create_event()?;
            evs.push(ev);
            stage.push((pb, ev, false));
        }
        // host f32 -> device through staging buffer 0, synchronously (setup only)
        let put = |dst: DeviceBuf, v: &[f32]| -> Result<()> {
            let bytes = v.len() * 4;
            unsafe {
                let p = b.pinned_as_mut_slice(stage[0].0)?;
                std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, p.as_mut_ptr(), bytes);
            }
            b.memcpy_h2d_async(dst, 0, stage[0].0, 0, bytes, st)?;
            b.sync_stream(st)
        };
        let dump = |name: &str, buf: DeviceBuf, rows: usize, cols: usize| -> Result<()> {
            let Ok(prefix) = std::env::var("SMALLTIDE_VISION_DUMP") else { return Ok(()) };
            let mut v = vec![0u8; rows * cols * 4];
            let len = v.len();
            b.memcpy_d2h_sync(&mut v, buf.slice(0, len), 0, st)?;
            std::fs::write(format!("{prefix}.{name}.bin"), v)?;
            Ok(())
        };
        // patch p's place on the grid (the patches are block-major)
        let place = |p: usize| -> (usize, usize) {
            let (tok, inb) = (p / PER_TOKEN, p % PER_TOKEN);
            (2 * (tok / cols) + inb / 2, 2 * (tok % cols) + inb % 2)
        };
        // the patches as f32, padded to 1216 columns
        {
            let mut pp = vec![0f32; n * PATCH_KP];
            for r in 0..n {
                for (o, &v) in pp[r * PATCH_KP..r * PATCH_KP + PATCH_K].iter_mut().zip(&patches[r * PATCH_K..(r + 1) * PATCH_K]) {
                    *o = bf(v);
                }
            }
            put(d_patch, &pp)?;
        }
        // row 0: the class token; row 1 + p: patch p's position embedding (the table's four taps
        // weighted and summed in fp32, then bf16 as the reference)
        {
            let pos: Vec<f32> = self.read_u16(&mut f, "backbone.embeddings.position_embedding", SIDE * SIDE * D)?.iter().map(|&v| bf(v)).collect();
            let ce = self.read_u16(&mut f, "backbone.embeddings.class_embedding", D)?;
            let cp = self.read_u16(&mut f, "backbone.embeddings.cls_position_embedding", D)?;
            let (th, tw): (Vec<_>, Vec<_>) = ((0..gh).map(|i| taps(i, gh)).collect(), (0..gw).map(|i| taps(i, gw)).collect());
            let mut e = vec![0f32; s * D];
            for d in 0..D {
                e[d] = bf(to_bf(bf(ce[d]) + bf(cp[d])));
            }
            for p in 0..n {
                let (r, c) = place(p);
                let ((hi, hw), (wi, ww)) = (th[r], tw[c]);
                let row = |a: usize, bb: usize| &pos[(hi[a] * SIDE + wi[bb]) * D..][..D];
                let (t00, t01, t10, t11) = (row(0, 0), row(0, 1), row(1, 0), row(1, 1));
                let (w00, w01, w10, w11) = (hw[0] * ww[0], hw[0] * ww[1], hw[1] * ww[0], hw[1] * ww[1]);
                for (d, o) in e[(1 + p) * D..(2 + p) * D].iter_mut().enumerate() {
                    *o = bf(to_bf(t00[d] * w00 + t01[d] * w01 + t10[d] * w10 + t11[d] * w11));
                }
            }
            put(h, &e)?;
        }
        // the RoPE table [s][32]: pair j < 16 turns by the column's angle j, pair 16 + j by the row's
        {
            let inv: Vec<f32> = (0..HD / 4).map(|j| 1.0f32 / THETA.powf((2 * j) as f32 / (HD / 2) as f32)).collect();
            let (mut c, mut si) = (Vec::with_capacity(s * 32), Vec::with_capacity(s * 32));
            for q in 0..s {
                let (ph, pw) = if q == 0 { (0.0f32, 0.0f32) } else { let (r, cc) = place(q - 1); ((r + 1) as f32, (cc + 1) as f32) };
                for j in 0..HD / 2 {
                    let a = if j < HD / 4 { pw * inv[j] } else { ph * inv[j - HD / 4] };
                    c.push(a.cos());
                    si.push(a.sin());
                }
            }
            put(cs, &c)?;
            put(sn, &si)?;
        }
        // a bundle of tensors from the file -> a staging buffer -> wbuf, stream-ordered after the
        // kernels already queued (they read wbuf's previous contents)
        let mut turn = 0usize;
        let mut upload = |f: &mut File, bd: &Bundle, pad_patch: bool| -> Result<()> {
            let k = turn % 2;
            turn += 1;
            let (pb, ev, used) = stage[k];
            if used {
                b.sync_event(ev)?;
            }
            unsafe {
                let p = b.pinned_as_mut_slice(pb)?;
                if pad_patch {
                    // patch_embedding [1024][1200] -> [1024][1216], K padded with zeros
                    let w = self.read_u16(f, "backbone.embeddings.patch_embedding.weight", D * PATCH_K)?;
                    p[..2 * D * PATCH_KP].fill(0);
                    for o in 0..D {
                        for (i, v) in w[o * PATCH_K..(o + 1) * PATCH_K].iter().enumerate() {
                            p[2 * (o * PATCH_KP + i)..2 * (o * PATCH_KP + i) + 2].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                } else {
                    for (name, off, bytes) in &bd.names {
                        self.read_into(f, name, &mut p[*off..*off + *bytes])?;
                    }
                }
            }
            b.memcpy_h2d_async(wbuf, 0, pb, 0, bd.bytes, st)?;
            b.record_event(ev, st)?;
            stage[k].2 = true;
            Ok(())
        };
        let piece = |bd: &Bundle, name: &str| -> DeviceBuf {
            let (_, off, bytes) = bd.names.iter().find(|(n, _, _)| n.ends_with(name)).expect("bundle piece");
            wbuf.slice(*off, *bytes)
        };

        // embeddings: h[1..] += patches . W^T, then ln_pre over the sequence
        let pre = bundle(&[
            ("backbone.embeddings.patch_embedding.weight".to_string(), 2 * D * PATCH_KP),
            ("backbone.ln_pre.weight".to_string(), 2 * D),
            ("backbone.ln_pre.bias".to_string(), 2 * D),
        ]);
        upload(&mut f, &Bundle { names: vec![], bytes: 2 * D * PATCH_KP }, true)?;
        let x1 = x.slice(4 * D, 4 * n * D);
        let h1 = h.slice(4 * D, 4 * n * D);
        b.vit_gemm_bf16(x1, d_patch, wbuf.slice(0, 2 * D * PATCH_KP), n, D, PATCH_KP, st)?;
        b.vit_epilogue(h1, x1, None, None, Some(h1), n, D, false, st)?;
        dump("embed", h, s, D)?;
        let lnb = bundle(&pre.names[1..].iter().map(|(nm, _, by)| (nm.clone(), *by)).collect::<Vec<_>>());
        upload(&mut f, &lnb, false)?;
        b.vit_ln(x, h, piece(&lnb, "ln_pre.weight"), piece(&lnb, "ln_pre.bias"), s, D, EPS, st)?;
        dump("pre", x, s, D)?;

        for li in 0..DEPTH {
            let bd = bundle(&layer_pieces(li));
            upload(&mut f, &bd, false)?;
            let w = |nm: &str| piece(&bd, nm);
            b.vit_ln(h, x, w("ln_1.weight"), w("ln_1.bias"), s, D, EPS, st)?;
            // q | k | v: three [1024][1024] projections into the row's three thirds
            // (q_proj.weight, k_proj.weight and v_proj.weight are adjacent in the bundle: one GEMM)
            let qkv_w = wbuf.slice(bd.names[0].1, 2 * 3 * D * D);
            let qkv_b = wbuf.slice(bd.names[3].1, 2 * 3 * D);
            b.vit_gemm_bf16(qkv, h, qkv_w, s, 3 * D, D, st)?;
            b.vit_epilogue(qkv, qkv, Some(qkv_b), None, None, s, 3 * D, false, st)?;
            b.vit_rope(qkv, s, HEADS, cs, sn, st)?;
            b.vit_attn(att, qkv, s, HEADS, st)?;
            b.vit_gemm_bf16(h, att, w("out_proj.weight"), s, D, D, st)?;
            b.vit_epilogue(x, h, Some(w("out_proj.bias")), Some(w("ls_1.gamma")), Some(x), s, D, false, st)?;
            b.vit_ln(h, x, w("ln_2.weight"), w("ln_2.bias"), s, D, EPS, st)?;
            for r0 in (0..s).step_by(MLP_ROWS) {
                let m = MLP_ROWS.min(s - r0);
                let (hr, xr, ar) = (h.slice(4 * r0 * D, 4 * m * D), x.slice(4 * r0 * D, 4 * m * D), att.slice(4 * r0 * D, 4 * m * D));
                let mob = mo.slice(0, 4 * m * INTER);
                b.vit_gemm_bf16(mob, hr, w("mlp.c_fc.weight"), m, INTER, D, st)?;
                b.vit_epilogue(mob, mob, Some(w("mlp.c_fc.bias")), None, None, m, INTER, true, st)?;
                b.vit_gemm_bf16(ar, mob, w("mlp.c_proj.weight"), m, D, INTER, st)?;
                b.vit_epilogue(xr, ar, Some(w("mlp.c_proj.bias")), Some(w("ls_2.gamma")), Some(xr), m, D, false, st)?;
            }
            dump(&format!("b{li}"), x, s, D)?;
        }
        // the merger: past the class token, a token's 4 patch rows are one row of 4096
        let pin_b = bundle(&[("proj_in.weight".to_string(), 2 * PROJ * PER_TOKEN * D)]);
        upload(&mut f, &pin_b, false)?;
        b.vit_gemm_bf16(y, x1, wbuf.slice(0, 2 * PROJ * PER_TOKEN * D), t, PROJ, PER_TOKEN * D, st)?;
        b.vit_epilogue(y, y, None, None, None, t, PROJ, true, st)?;
        dump("merge", y, t, PROJ)?;
        let pout_b = bundle(&[("proj_out.weight".to_string(), 2 * out_w * PROJ)]);
        upload(&mut f, &pout_b, false)?;
        b.vit_gemm_bf16(outb, y, wbuf.slice(0, 2 * out_w * PROJ), t, out_w, PROJ, st)?;
        let mut bytes = vec![0u8; 4 * t * out_w];
        b.memcpy_d2h_sync(&mut bytes, outb, 0, st)?;
        Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_rounds_to_nearest_even() {
        assert_eq!(to_bf(1.0), 0x3f80);
        assert_eq!(bf(to_bf(-2.5)), -2.5);
        assert_eq!(to_bf(f32::from_bits(0x3f80_8000)), 0x3f80);
        assert_eq!(to_bf(f32::from_bits(0x3f81_8000)), 0x3f82);
        assert_eq!(to_bf(f32::from_bits(0x3f80_8001)), 0x3f81);
    }

    #[test]
    fn taps_match_half_pixel_bilinear() {
        for i in 0..SIDE {
            let (t, w) = taps(i, SIDE);
            assert_eq!((t[0], w[0], w[1]), (i, 1.0, 0.0));
        }
        let (t, w) = taps(0, 2 * SIDE);
        assert_eq!((t, w), ([0, 0], [0.25, 0.75]));
        let (t, w) = taps(1, 2 * SIDE);
        assert_eq!((t, w), ([0, 1], [0.75, 0.25]));
        let (t, w) = taps(2 * SIDE - 1, 2 * SIDE);
        assert_eq!((t, w), ([SIDE - 1, SIDE - 1], [0.75, 0.25]));
    }

    #[test]
    fn a_layer_bundle_keeps_q_k_v_adjacent() {
        let bd = bundle(&layer_pieces(3));
        assert_eq!(bd.names[1].1, 2 * D * D);
        assert_eq!(bd.names[2].1, 4 * D * D);
        assert_eq!(bd.names[4].1 - bd.names[3].1, 2 * D);
        assert!(bd.bytes < 26 << 20);
    }

    #[test]
    fn mmproj_names_cover_every_layer_piece() {
        let blk = [
            "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_q.bias", "attn_k.bias", "attn_v.bias",
            "attn_out.weight", "attn_out.bias", "ln1.weight", "ln1.bias", "ls1.weight", "ln2.weight",
            "ln2.bias", "ls2.weight", "ffn_up.weight", "ffn_up.bias", "ffn_down.weight", "ffn_down.bias",
        ];
        let mapped: Vec<String> = blk.iter().map(|t| mmproj_to_safetensors(&format!("v.blk.7.{t}")).unwrap()).collect();
        let want: Vec<String> = layer_pieces(7).into_iter().map(|(n, _)| n).collect();
        let mut a = mapped.clone();
        let mut b = want.clone();
        a.sort();
        b.sort();
        assert_eq!(a, b);
        assert_eq!(mmproj_to_safetensors("mm.1.weight").as_deref(), Some("proj_in.weight"));
        assert_eq!(mmproj_to_safetensors("v.blk.7.unknown"), None);
    }

    #[test]
    fn unconv_patch_restores_hwc_order() {
        // conv [1][3][20][20] with value = c * 1000 + y * 20 + x
        let mut conv = vec![0u16; 1200];
        for c in 0..3 {
            for y in 0..20 {
                for x in 0..20 {
                    conv[(c * 20 + y) * 20 + x] = (c * 1000 + y * 20 + x) as u16;
                }
            }
        }
        let lin = unconv_patch(&conv);
        for y in 0..20 {
            for x in 0..20 {
                for c in 0..3 {
                    assert_eq!(lin[(y * 20 + x) * 3 + c], (c * 1000 + y * 20 + x) as u16);
                }
            }
        }
    }

    #[test]
    fn f32_narrowing_is_exact_for_widened_bf16() {
        let vals = [1.0f32, -2.5, 3.140625, f32::from_bits(0x3f81_0000)];
        let src: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut dst = vec![0u8; 2 * vals.len()];
        f32_bytes_to_bf16(&src, &mut dst);
        for (i, v) in vals.iter().enumerate() {
            assert_eq!(bf(u16::from_le_bytes([dst[2 * i], dst[2 * i + 1]])), *v);
        }
    }

    /// The bundled `mmproj-Inkling-2-Mini-BF16.gguf` opens and maps every tensor
    /// (`SMALLTIDE_TEST_MMPROJ=path`; skipped when unset).
    #[test]
    fn opens_the_inkling2v_mmproj() {
        let Ok(p) = std::env::var("SMALLTIDE_TEST_MMPROJ") else { return };
        let t = VisionTower::open_mmproj(Path::new(&p), 2304).expect("open mmproj");
        assert_eq!(t.at["backbone.embeddings.patch_embedding.weight"].stored, Stored::F32PatchConv);
        assert_eq!(t.at["backbone.layers.0.self_attn.q_proj.weight"].stored, Stored::Bf16);
        assert_eq!(t.at["backbone.layers.22.ls_2.gamma"].stored, Stored::F32);
        // every F32 value is a widened BF16 (lossless narrowing)
        let mut f = File::open(&p).unwrap();
        for (n, a) in &t.at {
            if a.stored == Stored::Bf16 {
                continue;
            }
            let mut wide = vec![0u8; 2 * a.len];
            f.seek(SeekFrom::Start(a.off)).unwrap();
            f.read_exact(&mut wide).unwrap();
            let lossy = wide.chunks_exact(4).filter(|c| c[0] != 0 || c[1] != 0).count();
            assert_eq!(lossy, 0, "{n}: {lossy} F32 values are not BF16");
        }
    }
}
