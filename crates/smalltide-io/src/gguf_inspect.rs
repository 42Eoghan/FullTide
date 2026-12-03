//! Fast GGUF v3 header inspector & validator for Inkling-2-Mini (`smalltide-io`).
//!
//! Reads ONLY metadata + tensor headers via buffered I/O (zero tensor data reads, <20 ms),
//! validates architecture (`inkling2` / `inkling2_loop`) and GPU/CPU quant types, and estimates
//! 16 GB RDNA 4 VRAM usage across context presets.

use crate::gguf::ggml_type_name;
use serde::Serialize;
use smalltide_core::Inkling2Config;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek};
use std::path::Path;

/// GPU-supported MoE `w13` (`ffn_gate_up_exps.weight`) GGML type IDs in `backend.rs`.
pub const SUPPORTED_MOE_W13_TYPES: &[u32] = &[
    16, // IQ2_XXS
    17, // IQ2_XS
    18, // IQ3_XXS
    19, // IQ1_S
    21, // IQ3_S
    22, // IQ2_S
    29, // IQ1_M
];

/// GPU-supported MoE `w2` (`ffn_down_exps.weight`) GGML type IDs in `backend.rs`.
pub const SUPPORTED_MOE_W2_TYPES: &[u32] = &[
    6,  // Q5_0
    20, // IQ4_NL
    39, // MXFP4
    40, // NVFP4
    42, // Q2_0 (Unsloth fork)
];

/// CPU-dequant-supported GGML type IDs in `gguf_dequant::dequant()` (dense weights, lm_head, scales).
pub const SUPPORTED_DENSE_TYPES: &[u32] = &[
    0,  // F32
    1,  // F16
    2,  // Q4_0
    6,  // Q5_0
    8,  // Q8_0
    12, // Q4_K (native GPU Q4_K fast-path for output.weight)
    13, // Q5_K
    14, // Q6_K
    16, // IQ2_XXS
    17, // IQ2_XS
    18, // IQ3_XXS
    19, // IQ1_S
    20, // IQ4_NL
    21, // IQ3_S
    22, // IQ2_S
    23, // IQ4_XS
    29, // IQ1_M
    30, // BF16 (zero-copy Host RAM fast-path for token_embd.weight)
    39, // MXFP4
    40, // NVFP4
    42, // Q2_0
];

/// Conservative 16 GB WDDM resident ceiling (~13.6 GiB) leaving headroom for Windows DWM.
const WDDM_16G_SAFE_BYTES: u64 = 14_602_888_806; // 13.6 GiB
const DFLASH2_VRAM_EST_BYTES: u64 = 414_187_520; // ~395 MiB
const WORKSPACE_VRAM_EST_BYTES: u64 = 256 * 1024 * 1024; // ~256 MiB activations/rows scratch

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct VramCtxEstimate {
    pub ctx_label: String,
    pub max_ctx: usize,
    pub k8v4_dflash2_bytes: u64,
    pub fp8_dflash2_bytes: u64,
    pub k8v4_plain_bytes: u64,
    pub fp8_plain_bytes: u64,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct RecommendedPreset {
    pub label: String,
    pub max_ctx: usize,
    pub kv_fmt: String,
    pub spec: bool,
    pub est_vram_bytes: u64,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct GgufInspectReport {
    pub file_name: String,
    pub file_size_bytes: u64,
    pub tensor_count: u64,
    pub arch: String,
    pub model_name: Option<String>,
    pub supported: bool,
    pub unsupported_reason: Option<String>,
    pub unsupported_types: Vec<String>,
    pub has_lm_head: bool,
    pub lm_head_type: Option<String>,
    pub experts_bytes: u64,
    pub dense_vram_est_bytes: u64,
    pub total_vram_est_bytes_at_ctx: Vec<VramCtxEstimate>,
    pub recommended_preset: RecommendedPreset,
}

#[derive(Debug)]
struct HeaderTensor {
    name: String,
    ggml_type: u32,
    offset: u64,
}

struct HeaderReader {
    r: BufReader<File>,
}

impl HeaderReader {
    fn new(file: File) -> Self {
        Self {
            r: BufReader::with_capacity(256 * 1024, file),
        }
    }

    fn u8(&mut self) -> Result<u8, String> {
        let mut b = [0u8; 1];
        self.r.read_exact(&mut b).map_err(|e| format!("read u8: {e}"))?;
        Ok(b[0])
    }

    fn u16(&mut self) -> Result<u16, String> {
        let mut b = [0u8; 2];
        self.r.read_exact(&mut b).map_err(|e| format!("read u16: {e}"))?;
        Ok(u16::from_le_bytes(b))
    }

    fn u32(&mut self) -> Result<u32, String> {
        let mut b = [0u8; 4];
        self.r.read_exact(&mut b).map_err(|e| format!("read u32: {e}"))?;
        Ok(u32::from_le_bytes(b))
    }

    fn u64(&mut self) -> Result<u64, String> {
        let mut b = [0u8; 8];
        self.r.read_exact(&mut b).map_err(|e| format!("read u64: {e}"))?;
        Ok(u64::from_le_bytes(b))
    }

    fn skip_bytes(&mut self, n: u64) -> Result<(), String> {
        if n > 0 {
            let off = i64::try_from(n).map_err(|_| "seek overflow".to_string())?;
            self.r
                .seek_relative(off)
                .map_err(|e| format!("skip {n} bytes: {e}"))?;
        }
        Ok(())
    }

    fn string(&mut self) -> Result<String, String> {
        let n = self.u64()?;
        if n > 16 * 1024 * 1024 {
            return Err(format!("GGUF string too large: {n} bytes"));
        }
        let mut buf = vec![0u8; n as usize];
        self.r.read_exact(&mut buf).map_err(|e| format!("read string: {e}"))?;
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }

    fn skip_string(&mut self) -> Result<(), String> {
        let buf = self.r.fill_buf().map_err(|e| format!("fill_buf: {e}"))?;
        if buf.len() >= 8 {
            let n = u64::from_le_bytes(buf[..8].try_into().unwrap());
            if let Some(total) = usize::try_from(n).ok().and_then(|len| len.checked_add(8)) {
                if buf.len() >= total {
                    self.r.consume(total);
                    return Ok(());
                }
            }
        }
        let n = self.u64()?;
        self.skip_bytes(n)
    }

    fn skip_value(&mut self, t: u32) -> Result<(), String> {
        match t {
            0 | 1 | 7 => self.skip_bytes(1),
            2 | 3 => self.skip_bytes(2),
            4 | 5 | 6 => self.skip_bytes(4),
            8 => self.skip_string(),
            9 => {
                let et = self.u32()?;
                let n = self.u64()?;
                match et {
                    0 | 1 | 7 => self.skip_bytes(n),
                    2 | 3 => self.skip_bytes(n.saturating_mul(2)),
                    4 | 5 | 6 => self.skip_bytes(n.saturating_mul(4)),
                    10 | 11 | 12 => self.skip_bytes(n.saturating_mul(8)),
                    8 => {
                        for _ in 0..n {
                            self.skip_string()?;
                        }
                        Ok(())
                    }
                    _ => {
                        for _ in 0..n {
                            self.skip_value(et)?;
                        }
                        Ok(())
                    }
                }
            }
            10 | 11 | 12 => self.skip_bytes(8),
            other => Err(format!("unknown GGUF metadata value type {other}")),
        }
    }

    fn read_scalar_str(&mut self, t: u32) -> Result<Option<String>, String> {
        if t == 8 {
            Ok(Some(self.string()?))
        } else {
            self.skip_value(t)?;
            Ok(None)
        }
    }

    fn read_scalar_u64(&mut self, t: u32) -> Result<Option<u64>, String> {
        let v = match t {
            0 => Some(self.u8()? as u64),
            1 => Some(self.u8()? as i8 as u64),
            2 => Some(self.u16()? as u64),
            3 => Some(self.u16()? as i16 as u64),
            4 => Some(self.u32()? as u64),
            5 => Some(self.u32()? as i32 as u64),
            10 => Some(self.u64()?),
            11 => Some(self.u64()?),
            _ => {
                self.skip_value(t)?;
                None
            }
        };
        Ok(v)
    }
}

#[inline]
fn align_up_u64(v: u64, align: u64) -> u64 {
    (v + align - 1) & !(align - 1)
}

fn estimate_dense_vram_bytes(cfg: &Inkling2Config, lm_head_type: Option<u32>) -> u64 {
    let h = cfg.hidden_size as u64;
    let q_dim = (cfg.num_attention_heads * cfg.head_dim) as u64;
    let kv_dim = (cfg.num_key_value_heads * cfg.head_dim) as u64;
    let rel_dim = (cfg.num_attention_heads * cfg.d_rel) as u64;
    let loop_len = (cfg.loop_end_exclusive - cfg.loop_start_layer) as u64;
    let v_pad = cfg.vocab_size as u64;

    // FP8 matrix bytes: n_rows * k_cols + n_rows * 4 (row scales)
    let fp8_mat = |rows: u64, cols: u64| -> u64 { rows * cols + rows * 4 };

    // Global vectors (F32); token_embd stays in Host RAM (0 VRAM).
    let mut b = (h * 3 + 4 * loop_len * h) * 4;

    // lm_head (output.weight): native Q4_K when ggml_type == 12, else FP8_SWZ16x32
    b += match lm_head_type {
        Some(12) if h % 256 == 0 => v_pad * (h / 256) * 144,
        _ => fp8_mat(v_pad, h),
    };

    for l in 0..cfg.num_physical_layers {
        let is_local = cfg.is_local_layer(l);
        // Attention projections (FP8)
        b += fp8_mat(q_dim, h)
            + fp8_mat(kv_dim, h)
            + fp8_mat(kv_dim, h)
            + fp8_mat(h, q_dim)
            + fp8_mat(q_dim, h)
            + fp8_mat(rel_dim, h);

        // Small F32 vectors per layer
        let mut f32_elems = (cfg.num_attention_heads as u64) * h // attn_sink
            + q_dim                                            // q_l2_clip_scale
            + rel_dim                                          // rel_l2_clip_scale
            + (cfg.rel_extent * cfg.d_rel) as u64              // rel_logits_proj
            + kv_dim * (cfg.sconv_kernel_size as u64) * 2      // k/v_sconv_static
            + h * (cfg.sconv_kernel_size as u64) * 2           // attn/mlp_sconv
            + h                                                // mlp_norm
            + (cfg.n_routed_experts as u64) * h                // router_weight
            + (cfg.n_routed_experts as u64)                    // router_bias
            + h; // mlp_res_query
        if is_local {
            f32_elems += h; // attn_norm
        } else {
            f32_elems += 3 * h + 2 * (cfg.num_key_value_heads * cfg.sconv_kernel_size) as u64 * h;
        }
        if l > 0 {
            f32_elems += if is_local { h } else { 3 * h }; // attn_res_query
        }
        b += f32_elems * 4;

        if cfg.is_loop_core_layer(l) {
            let r = cfg.loop_gate_rank as u64;
            let ctrl = fp8_mat(r, 2 * h) + fp8_mat(h, r) + fp8_mat(h, r);
            b += ctrl * 4 + 4 * h * 4; // 4 controllers + loop_msg_queries
        }
    }
    b
}

fn estimate_kv_vram_bytes(cfg: &Inkling2Config, max_ctx: usize, k8v4: bool) -> u64 {
    const PAGE_POS: usize = 256;
    const NUM_GLOBAL_LAYERS: usize = 8;
    const LANES: usize = 4;
    let global_head_bytes: u64 = if k8v4 { (128 + 4) + (64 + 16) } else { 2 * (128 + 4) };
    let single_page_bytes = (PAGE_POS * cfg.num_key_value_heads) as u64 * global_head_bytes;
    let kv_pages = (NUM_GLOBAL_LAYERS * max_ctx.div_ceil(PAGE_POS) + 256 * LANES) as u64;
    kv_pages * single_page_bytes + (LANES as u64) * 4 * 1024 * 1024
}

fn build_vram_estimates(
    cfg: &Inkling2Config,
    experts_bytes: u64,
    dense_vram_est_bytes: u64,
) -> (Vec<VramCtxEstimate>, RecommendedPreset) {
    let base = experts_bytes
        .saturating_add(dense_vram_est_bytes)
        .saturating_add(WORKSPACE_VRAM_EST_BYTES);
    let contexts = [
        ("32K", 32_768usize),
        ("48K", 49_152usize),
        ("64K", 65_536usize),
        ("96K", 98_304usize),
        ("128K", 131_072usize),
    ];
    let mut estimates = Vec::with_capacity(contexts.len());
    for (label, ctx) in contexts {
        let kv_k8v4 = estimate_kv_vram_bytes(cfg, ctx, true);
        let kv_fp8 = estimate_kv_vram_bytes(cfg, ctx, false);
        estimates.push(VramCtxEstimate {
            ctx_label: label.to_string(),
            max_ctx: ctx,
            k8v4_dflash2_bytes: base + kv_k8v4 + DFLASH2_VRAM_EST_BYTES,
            fp8_dflash2_bytes: base + kv_fp8 + DFLASH2_VRAM_EST_BYTES,
            k8v4_plain_bytes: base + kv_k8v4,
            fp8_plain_bytes: base + kv_fp8,
        });
    }

    // Choose best 16 GB preset (highest context that stays under the WDDM 16 GB safe ceiling).
    let candidates = [
        ("128K k8v4 + DFlash2", 4usize, true, true),
        ("96K k8v4 + DFlash2", 3, true, true),
        ("64K k8v4 + DFlash2", 2, true, true),
        ("48K k8v4 + DFlash2", 1, true, true),
        ("32K k8v4 + DFlash2", 0, true, true),
        ("32K k8v4 Plain T=1", 0, true, false),
    ];
    let mut recommended = None;
    for (label, idx, k8v4, spec) in candidates {
        let e = &estimates[idx];
        let vram = match (k8v4, spec) {
            (true, true) => e.k8v4_dflash2_bytes,
            (false, true) => e.fp8_dflash2_bytes,
            (true, false) => e.k8v4_plain_bytes,
            (false, false) => e.fp8_plain_bytes,
        };
        if vram <= WDDM_16G_SAFE_BYTES {
            recommended = Some(RecommendedPreset {
                label: label.to_string(),
                max_ctx: e.max_ctx,
                kv_fmt: if k8v4 { "k8v4" } else { "fp8" }.to_string(),
                spec,
                est_vram_bytes: vram,
            });
            break;
        }
    }
    let recommended_preset = recommended.unwrap_or_else(|| RecommendedPreset {
        label: "32K k8v4 Plain T=1".to_string(),
        max_ctx: estimates[0].max_ctx,
        kv_fmt: "k8v4".to_string(),
        spec: false,
        est_vram_bytes: estimates[0].k8v4_plain_bytes,
    });

    (estimates, recommended_preset)
}

fn push_unique(list: &mut Vec<String>, item: String) {
    if !list.iter().any(|x| x == &item) {
        list.push(item);
    }
}

/// Inspects ONLY GGUF metadata and tensor headers (<20 ms, zero tensor data reads) and validates
/// whether the file can run on FullTide's native RDNA 4 (`gfx1201`/`gfx1200`) GGUF engine.
pub fn inspect_gguf_header(path: &Path) -> Result<GgufInspectReport, String> {
    let file = File::open(path).map_err(|e| format!("open '{}': {e}", path.display()))?;
    let file_size_bytes = file
        .metadata()
        .map_err(|e| format!("stat '{}': {e}", path.display()))?
        .len();
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();

    let mut r = HeaderReader::new(file);
    let mut magic = [0u8; 4];
    r.r.read_exact(&mut magic)
        .map_err(|e| format!("read GGUF magic: {e}"))?;
    if &magic != b"GGUF" {
        return Err("Not a valid GGUF file (missing 'GGUF' magic)".to_string());
    }
    let version = r.u32()?;
    if version != 3 {
        return Err(format!("Unsupported GGUF version {version} (expected 3)"));
    }
    let tensor_count = r.u64()?;
    let meta_count = r.u64()?;

    let mut arch: Option<String> = None;
    let mut model_name: Option<String> = None;
    let mut align: u64 = 32;

    for _ in 0..meta_count {
        let key = r.string()?;
        let vtype = r.u32()?;
        match key.as_str() {
            "general.architecture" => arch = r.read_scalar_str(vtype)?,
            "general.name" => model_name = r.read_scalar_str(vtype)?,
            "general.alignment" => {
                if let Some(a) = r.read_scalar_u64(vtype)? {
                    if a > 0 {
                        align = a;
                    }
                }
            }
            _ => r.skip_value(vtype)?,
        }
    }

    let cap = usize::try_from(tensor_count).map_err(|_| "tensor_count overflow".to_string())?;
    let mut tensors = Vec::with_capacity(cap.min(16384));
    for _ in 0..tensor_count {
        let name = r.string()?;
        let nd = r.u32()?;
        if nd > 8 {
            return Err(format!("tensor '{name}' has invalid ndims={nd}"));
        }
        r.skip_bytes((nd as u64) * 8)?;
        let ggml_type = r.u32()?;
        let offset = r.u64()?;
        tensors.push(HeaderTensor {
            name,
            ggml_type,
            offset,
        });
    }

    let cursor = r
        .r
        .stream_position()
        .map_err(|e| format!("stream_position: {e}"))?;
    let data_start = align_up_u64(cursor, align);
    if data_start > file_size_bytes {
        return Err("Truncated GGUF file (header exceeds file size)".to_string());
    }
    let data_len = file_size_bytes - data_start;

    let arch_str = arch.unwrap_or_else(|| "unknown".to_string());
    let cfg = Inkling2Config::default();

    let mut has_lm_head = false;
    let mut lm_head_type_id: Option<u32> = None;
    let mut has_embed = false;
    let mut w13_layers_seen = vec![false; cfg.num_physical_layers];
    let mut w2_layers_seen = vec![false; cfg.num_physical_layers];
    let mut unsupported_types = Vec::new();
    let mut experts_cursor: u64 = 0;

    for i in 0..tensors.len() {
        let t = &tensors[i];
        let end = if i + 1 < tensors.len() {
            tensors[i + 1].offset
        } else {
            data_len
        };
        if end < t.offset || end > data_len {
            return Err(format!("Corrupt tensor offset for '{}'", t.name));
        }
        let bytes = end - t.offset;

        if t.name == "output.weight" {
            has_lm_head = true;
            lm_head_type_id = Some(t.ggml_type);
        } else if t.name == "token_embd.weight" {
            has_embed = true;
        }

        let is_w13 = t.name.ends_with(".ffn_gate_up_exps.weight");
        let is_w2 = t.name.ends_with(".ffn_down_exps.weight");

        if is_w13 || is_w2 {
            if let Some(layer_str) = t
                .name
                .strip_prefix("blk.")
                .and_then(|s| s.split('.').next())
            {
                if let Ok(l) = layer_str.parse::<usize>() {
                    if l < cfg.num_physical_layers {
                        if is_w13 {
                            w13_layers_seen[l] = true;
                        } else {
                            w2_layers_seen[l] = true;
                        }
                    }
                }
            }
            experts_cursor = align_up_u64(experts_cursor, 64) + bytes;
            let ok = if is_w13 {
                SUPPORTED_MOE_W13_TYPES.contains(&t.ggml_type)
            } else {
                SUPPORTED_MOE_W2_TYPES.contains(&t.ggml_type)
            };
            if !ok {
                let role = if is_w13 { "w13" } else { "w2" };
                push_unique(
                    &mut unsupported_types,
                    format!("{role}:{}({})", ggml_type_name(t.ggml_type), t.ggml_type),
                );
            }
        } else if !SUPPORTED_DENSE_TYPES.contains(&t.ggml_type) {
            push_unique(
                &mut unsupported_types,
                format!("dense:{}({})", ggml_type_name(t.ggml_type), t.ggml_type),
            );
        }
    }

    // Include 64-byte alignment tail + 24 * 2 * 128 * 4 bytes for MoE expert scale vectors.
    let experts_bytes = if experts_cursor > 0 {
        align_up_u64(experts_cursor, 64) + (cfg.num_physical_layers * cfg.n_routed_experts * 2 * 4) as u64
    } else {
        0
    };

    let dense_vram_est_bytes = estimate_dense_vram_bytes(&cfg, lm_head_type_id);
    let (total_vram_est_bytes_at_ctx, recommended_preset) =
        build_vram_estimates(&cfg, experts_bytes, dense_vram_est_bytes);

    let arch_ok = arch_str == "inkling2" || arch_str == "inkling2_loop";
    let missing_w13 = w13_layers_seen.iter().filter(|&&b| !b).count();
    let missing_w2 = w2_layers_seen.iter().filter(|&&b| !b).count();

    let mut reasons = Vec::new();
    if !arch_ok {
        reasons.push(format!(
            "unsupported architecture '{arch_str}' (expected 'inkling2' or 'inkling2_loop')"
        ));
    }
    if !has_lm_head {
        reasons.push("missing 'output.weight' (lm_head)".to_string());
    }
    if !has_embed {
        reasons.push("missing 'token_embd.weight'".to_string());
    }
    if missing_w13 > 0 || missing_w2 > 0 {
        reasons.push(format!(
            "missing MoE expert tensors (w13 missing {missing_w13}/24, w2 missing {missing_w2}/24)"
        ));
    }
    if !unsupported_types.is_empty() {
        reasons.push(format!(
            "unsupported quant types: {}",
            unsupported_types.join(", ")
        ));
    }

    let unsupported_reason = if reasons.is_empty() {
        None
    } else {
        Some(reasons.join("; "))
    };
    let supported = unsupported_reason.is_none();

    Ok(GgufInspectReport {
        file_name,
        file_size_bytes,
        tensor_count,
        arch: arch_str,
        model_name,
        supported,
        unsupported_reason,
        unsupported_types,
        has_lm_head,
        lm_head_type: lm_head_type_id.map(|id| ggml_type_name(id).to_string()),
        experts_bytes,
        dense_vram_est_bytes,
        total_vram_est_bytes_at_ctx,
        recommended_preset,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

    fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn build_synthetic_inkling_gguf(
        arch: &str,
        w13_type: u32,
        w2_type: u32,
        lm_head_type: Option<u32>,
        vocab_array_len: usize,
    ) -> std::path::PathBuf {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3

        let mut tensors: Vec<(String, u32, u64)> = Vec::new();
        tensors.push(("token_embd.weight".into(), 30, 64));
        if let Some(lt) = lm_head_type {
            tensors.push(("output.weight".into(), lt, 64));
        }
        for l in 0..24 {
            tensors.push((format!("blk.{l}.ffn_gate_up_exps.weight"), w13_type, 256));
            tensors.push((format!("blk.{l}.ffn_down_exps.weight"), w2_type, 128));
        }

        let has_vocab = vocab_array_len > 0;
        let meta_count: u64 = if has_vocab { 3 } else { 2 };
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&meta_count.to_le_bytes());

        // general.architecture
        write_gguf_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_gguf_str(&mut buf, arch);

        // general.name
        write_gguf_str(&mut buf, "general.name");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_gguf_str(&mut buf, "Inkling-2-Mini-Test");

        if has_vocab {
            write_gguf_str(&mut buf, "tokenizer.ggml.tokens");
            buf.extend_from_slice(&9u32.to_le_bytes()); // array
            buf.extend_from_slice(&8u32.to_le_bytes()); // str
            buf.extend_from_slice(&(vocab_array_len as u64).to_le_bytes());
            for _ in 0..vocab_array_len {
                write_gguf_str(&mut buf, "tok");
            }
        }

        let mut off = 0u64;
        for (name, ty, sz) in &tensors {
            write_gguf_str(&mut buf, name);
            buf.extend_from_slice(&2u32.to_le_bytes());
            buf.extend_from_slice(&64u64.to_le_bytes());
            buf.extend_from_slice(&64u64.to_le_bytes());
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&off.to_le_bytes());
            off += *sz;
        }

        // Pad to 32-byte alignment + fake tensor data length (without writing huge payload)
        let data_start = align_up_u64(buf.len() as u64, 32) as usize;
        buf.resize(data_start + off as usize, 0);

        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("fulltide_inspect_test_{}_{}.gguf", std::process::id(), id));
        let mut f = File::create(&p).unwrap();
        f.write_all(&buf).unwrap();
        p
    }

    #[test]
    fn inspect_supports_inkling2_and_inkling2_loop_types() {
        // inkling2 with IQ2_S (22) + Q2_0 (42) + Q4_K lm_head (12)
        let p1 = build_synthetic_inkling_gguf("inkling2", 22, 42, Some(12), 0);
        let r1 = inspect_gguf_header(&p1).expect("inspect inkling2");
        let _ = std::fs::remove_file(&p1);
        assert!(r1.supported, "unexpected reason: {:?}", r1.unsupported_reason);
        assert_eq!(r1.arch, "inkling2");
        assert!(r1.has_lm_head);
        assert_eq!(r1.lm_head_type.as_deref(), Some("Q4_K"));
        assert_eq!(r1.total_vram_est_bytes_at_ctx.len(), 5);
        assert_eq!(r1.recommended_preset.max_ctx, 131_072);
        assert_eq!(r1.recommended_preset.kv_fmt, "k8v4");
        assert!(r1.recommended_preset.spec);

        // inkling2_loop with IQ3_S (21) + IQ4_NL (20) + Q5_K lm_head (13)
        let p2 = build_synthetic_inkling_gguf("inkling2_loop", 21, 20, Some(13), 0);
        let r2 = inspect_gguf_header(&p2).expect("inspect inkling2_loop");
        let _ = std::fs::remove_file(&p2);
        assert!(r2.supported, "unexpected reason: {:?}", r2.unsupported_reason);
        assert_eq!(r2.arch, "inkling2_loop");
        assert_eq!(r2.lm_head_type.as_deref(), Some("Q5_K"));
        assert!(r2.dense_vram_est_bytes > r1.dense_vram_est_bytes);

        // Also check IQ3_XXS (18) + MXFP4 (39), IQ1_S (19) + NVFP4 (40), and IQ3_S (21) + Q5_0 (6)
        for &(w13, w2) in &[(18u32, 39u32), (19, 40), (16, 42), (17, 20), (21, 6)] {
            let p = build_synthetic_inkling_gguf("inkling2_loop", w13, w2, Some(12), 0);
            let r = inspect_gguf_header(&p).expect("inspect supported pair");
            let _ = std::fs::remove_file(&p);
            assert!(r.supported, "pair ({w13}, {w2}) failed: {:?}", r.unsupported_reason);
        }
    }

    #[test]
    fn inspect_rejects_unsupported_arch_types_and_missing_lm_head() {
        // Unsupported arch
        let p_arch = build_synthetic_inkling_gguf("llama", 22, 42, Some(12), 0);
        let r_arch = inspect_gguf_header(&p_arch).unwrap();
        let _ = std::fs::remove_file(&p_arch);
        assert!(!r_arch.supported);
        assert!(r_arch.unsupported_reason.as_deref().unwrap().contains("llama"));

        // Unsupported w2=1 (F16 is NOT Q2_0; Q2_0 is 42) and w13=12 (Q4_K)
        let p_ty = build_synthetic_inkling_gguf("inkling2", 12, 1, Some(12), 0);
        let r_ty = inspect_gguf_header(&p_ty).unwrap();
        let _ = std::fs::remove_file(&p_ty);
        assert!(!r_ty.supported);
        assert!(r_ty.unsupported_types.contains(&"w13:Q4_K(12)".to_string()));
        assert!(r_ty.unsupported_types.contains(&"w2:F16(1)".to_string()));

        // Missing output.weight
        let p_lm = build_synthetic_inkling_gguf("inkling2_loop", 21, 20, None, 0);
        let r_lm = inspect_gguf_header(&p_lm).unwrap();
        let _ = std::fs::remove_file(&p_lm);
        assert!(!r_lm.supported);
        assert!(!r_lm.has_lm_head);
        assert!(r_lm.lm_head_type.is_none());
    }

    #[test]
    fn inspect_header_with_201k_vocab_is_fast() {
        let p = build_synthetic_inkling_gguf("inkling2_loop", 21, 20, Some(13), 201_024);
        let t0 = std::time::Instant::now();
        let r = inspect_gguf_header(&p).unwrap();
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let _ = std::fs::remove_file(&p);
        assert!(r.supported);
        assert!(elapsed_ms < 50.0, "header inspect took {elapsed_ms:.1} ms (expected <50 ms)");
    }
}
