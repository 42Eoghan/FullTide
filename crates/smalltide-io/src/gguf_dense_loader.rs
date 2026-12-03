//! Dense text weight loader for Inkling-2-Mini GGUF (`UD-Q2_K_XL` and compatible Unsloth/mainline layouts).
//!
//! Reads all non-expert dense weights from GGUF, dequantizing in parallel and packing:
//! - `token_embd.weight` -> BF16 bytes in Host RAM (`~883 MiB`, 0 VRAM)
//! - Linear projections + `output.weight` (`lm_head`) -> FP8 E4M3FN + row scales (or BF16 if `dense_bf16`)
//! - Small vectors (norms, `attn_res`, `sconv`, `rel_logits_proj`, `clip`, routers) -> F32
//!
//! Handles dual Unsloth naming (`inkling2` root vs `Mainline_Support` `inkling2_loop`); global
//! `attn_{k,v}_conv_proj` rows are already laid out as `[head=8, lag=4]` matching `sconv_step`.

use crate::dense_loader::{DenseLayerHost, Fp8MatrixHost, Inkling2DenseHost, LoopControllerHost};
use crate::gguf::{Gguf, TensorInfo};
use crate::gguf_dequant::dequant_par;
use crate::quant::{f32_slice_to_bf16_bytes, quantize_f32_rows_to_fp8};
use smalltide_core::{Inkling2Config, Result, SmallTideError};
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

struct GgufReader<'a> {
    file: File,
    data_start: u64,
    by_name: HashMap<&'a str, &'a TensorInfo>,
}

impl<'a> GgufReader<'a> {
    fn new(gguf: &'a Gguf, path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let mut by_name = HashMap::with_capacity(gguf.tensors.len());
        for t in &gguf.tensors {
            by_name.insert(t.name.as_str(), t);
        }
        Ok(Self {
            file,
            data_start: gguf.data_start,
            by_name,
        })
    }

    fn tensor_any(&self, names: &[&str]) -> Result<&'a TensorInfo> {
        for &n in names {
            if let Some(&t) = self.by_name.get(n) {
                return Ok(t);
            }
        }
        Err(SmallTideError::InvalidModel(format!(
            "missing GGUF tensor (tried {:?})",
            names
        )))
    }

    fn read_f32_any(&mut self, names: &[&str]) -> Result<(Vec<f32>, Vec<u64>)> {
        let t = self.tensor_any(names)?;
        let mut raw = vec![0u8; t.bytes as usize];
        self.file.seek(SeekFrom::Start(self.data_start + t.offset))?;
        self.file.read_exact(&mut raw)?;
        let vals = dequant_par(t.ggml_type, &raw, t.ne as usize).map_err(|e| {
            SmallTideError::InvalidModel(format!("dequant '{}' failed: {e}", t.name))
        })?;
        Ok((vals, t.dims.clone()))
    }

    /// Raw BF16 fast-path for `token_embd.weight` when `ggml_type == 30` (BF16):
    /// reads raw bytes directly, skipping the temporary `Vec<f32>` allocation.
    fn read_bf16_raw_if_native(&mut self, names: &[&str]) -> Result<Option<Vec<u8>>> {
        let t = self.tensor_any(names)?;
        if t.ggml_type != 30 {
            return Ok(None);
        }
        let mut raw = vec![0u8; t.bytes as usize];
        self.file.seek(SeekFrom::Start(self.data_start + t.offset))?;
        self.file.read_exact(&mut raw)?;
        Ok(Some(raw))
    }

    fn read_vec_any(&mut self, names: &[&str], expected_len: usize) -> Result<Vec<f32>> {
        let (vals, _) = self.read_f32_any(names)?;
        if vals.len() != expected_len {
            return Err(SmallTideError::InvalidModel(format!(
                "tensor {:?}: expected {} elems, got {}",
                names,
                expected_len,
                vals.len()
            )));
        }
        Ok(vals)
    }

    fn read_dense_matrix_any(
        &mut self,
        names: &[&str],
        expected_n_rows: usize,
        expected_k_cols: usize,
        keep_bf16: bool,
    ) -> Result<Fp8MatrixHost> {
        let (vals, dims) = self.read_f32_any(names)?;
        if dims.len() != 2
            || dims[0] as usize != expected_k_cols
            || dims[1] as usize != expected_n_rows
        {
            return Err(SmallTideError::InvalidModel(format!(
                "matrix {:?}: expected GGUF dims [{}, {}], got {:?}",
                names, expected_k_cols, expected_n_rows, dims
            )));
        }
        if keep_bf16 {
            Ok(Fp8MatrixHost {
                n_rows: expected_n_rows,
                k_cols: expected_k_cols,
                data: f32_slice_to_bf16_bytes(&vals),
                row_scales: Vec::new(),
                is_bf16: true,
                is_q4_k: false,
            })
        } else {
            let (data, row_scales) =
                quantize_f32_rows_to_fp8(&vals, expected_n_rows, expected_k_cols);
            Ok(Fp8MatrixHost {
                n_rows: expected_n_rows,
                k_cols: expected_k_cols,
                data,
                row_scales,
                is_bf16: false,
                is_q4_k: false,
            })
        }
    }

    /// Reads a 2D tensor as raw GGML `Q4_K` (`ggml_type == 12`, `144 B / 256`) directly from GGUF
    /// without CPU dequant/requant when the tensor is native `Q4_K` and `k_cols % 256 == 0`.
    fn read_q4_k_matrix_if_native(
        &mut self,
        names: &[&str],
        expected_n_rows: usize,
        expected_k_cols: usize,
    ) -> Result<Option<Fp8MatrixHost>> {
        let t = self.tensor_any(names)?;
        if t.ggml_type != 12 || expected_k_cols % 256 != 0 {
            return Ok(None);
        }
        if t.dims.len() != 2
            || t.dims[0] as usize != expected_k_cols
            || t.dims[1] as usize != expected_n_rows
        {
            return Err(SmallTideError::InvalidModel(format!(
                "Q4_K matrix {:?}: expected GGUF dims [{}, {}], got {:?}",
                names, expected_k_cols, expected_n_rows, t.dims
            )));
        }
        let expected_len = expected_n_rows * (expected_k_cols / 256) * 144;
        if t.bytes as usize != expected_len {
            return Err(SmallTideError::InvalidModel(format!(
                "Q4_K matrix '{}': expected {} bytes, got {}",
                t.name, expected_len, t.bytes
            )));
        }
        let mut raw = vec![0u8; expected_len];
        self.file.seek(SeekFrom::Start(self.data_start + t.offset))?;
        self.file.read_exact(&mut raw)?;
        Ok(Some(Fp8MatrixHost {
            n_rows: expected_n_rows,
            k_cols: expected_k_cols,
            data: raw,
            row_scales: Vec::new(),
            is_bf16: false,
            is_q4_k: true,
        }))
    }
}

/// Loads all Inkling-2-Mini dense weights from a GGUF file into `Inkling2DenseHost`.
pub fn load_dense_from_gguf(
    cfg: &Inkling2Config,
    gguf: &Gguf,
    gguf_path: &Path,
    dense_bf16: bool,
) -> Result<Inkling2DenseHost> {
    let mut r = GgufReader::new(gguf, gguf_path)?;
    let h = cfg.hidden_size;
    let v_pad = cfg.vocab_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let rel_dim = cfg.num_attention_heads * cfg.d_rel;
    let loop_len = cfg.loop_end_exclusive - cfg.loop_start_layer;

    // BF16 fast-path: if the GGUF stores token_embd as raw BF16 (type 30), read raw bytes
    // directly without allocating a ~1.8 GB Vec<f32>.
    let embed_bf16 = {
        let embed_t = r.tensor_any(&["token_embd.weight"])?;
        if embed_t.dims != [h as u64, v_pad as u64] {
            return Err(SmallTideError::InvalidModel(format!(
                "token_embd.weight: expected [{h}, {v_pad}], got {:?}",
                embed_t.dims
            )));
        }
        if let Some(raw_bf16) = r.read_bf16_raw_if_native(&["token_embd.weight"])? {
            raw_bf16
        } else {
            let (embed_f32, _) = r.read_f32_any(&["token_embd.weight"])?;
            f32_slice_to_bf16_bytes(&embed_f32)
        }
    };

    let embed_norm = r.read_vec_any(&["token_embd_norm.weight"], h)?;
    let final_norm = r.read_vec_any(&["output_norm.weight"], h)?;
    let output_res_query = r.read_vec_any(&["output_res_query.weight"], h)?;
    // Unsloth root: global loop_res_query + loop_kv_res_query; inkling2_loop: per-layer blk.N.loop_msg_query.
    let (middle_cycle_cross_pass_queries, middle_cycle_cross_pass_kv_queries) =
        match r.read_vec_any(&["loop_res_query.weight"], 2 * loop_len * h) {
            Ok(q) => (
                q,
                r.read_vec_any(&["loop_kv_res_query.weight"], 2 * loop_len * h)?,
            ),
            Err(_) => {
                // inkling2_loop fallback: per-layer blk.{l}.loop_msg_query.weight [h, 4]
                // rows [attn, k, v, mlp] — assembled into the same 2*loop_len*h layout per tensor.
                let mut qr = vec![0.0f32; 2 * loop_len * h];
                let mut kv = vec![0.0f32; 2 * loop_len * h];
                for i in 0..loop_len {
                    let l = cfg.loop_start_layer + i;
                    let mq = r.read_vec_any(&[&format!("blk.{l}.loop_msg_query.weight")], 4 * h)?;
                    qr[(2 * i) * h..(2 * i + 1) * h].copy_from_slice(&mq[0 * h..1 * h]); // attn
                    kv[(2 * i) * h..(2 * i + 1) * h].copy_from_slice(&mq[1 * h..2 * h]); // k
                    kv[(2 * i + 1) * h..(2 * i + 2) * h].copy_from_slice(&mq[2 * h..3 * h]); // v
                    qr[(2 * i + 1) * h..(2 * i + 2) * h].copy_from_slice(&mq[3 * h..4 * h]); // mlp
                }
                (qr, kv)
            }
        };
    let force_fp8_lmhead = std::env::var("SMALLTIDE_LMHEAD_FP8")
        .map(|v| !v.trim().is_empty() && v.trim() != "0")
        .unwrap_or(false);
    let unembed_fp8 = if !dense_bf16 && !force_fp8_lmhead {
        if let Some(q4k) = r.read_q4_k_matrix_if_native(&["output.weight"], v_pad, h)? {
            q4k
        } else {
            r.read_dense_matrix_any(&["output.weight"], v_pad, h, false)?
        }
    } else {
        r.read_dense_matrix_any(&["output.weight"], v_pad, h, dense_bf16)?
    };

    let mut layers = Vec::with_capacity(cfg.num_physical_layers);
    for l in 0..cfg.num_physical_layers {
        let is_local = cfg.is_local_layer(l);
        let p = format!("blk.{l}");

        let wq = r.read_dense_matrix_any(&[&format!("{p}.attn_q.weight")], q_dim, h, dense_bf16)?;
        let wk = r.read_dense_matrix_any(&[&format!("{p}.attn_k.weight")], kv_dim, h, dense_bf16)?;
        let wv = r.read_dense_matrix_any(&[&format!("{p}.attn_v.weight")], kv_dim, h, dense_bf16)?;
        let wo =
            r.read_dense_matrix_any(&[&format!("{p}.attn_output.weight")], h, q_dim, dense_bf16)?;
        let gate_attn =
            r.read_dense_matrix_any(&[&format!("{p}.attn_gate.weight")], q_dim, h, dense_bf16)?;
        let wr =
            r.read_dense_matrix_any(&[&format!("{p}.attn_rel.weight")], rel_dim, h, dense_bf16)?;

        let attn_sink = r.read_vec_any(
            &[&format!("{p}.attn_sink_proj.weight")],
            cfg.num_attention_heads * h,
        )?;
        let q_l2_clip_scale = r.read_vec_any(&[&format!("{p}.attn_q_clip.weight")], q_dim)?;
        let rel_l2_clip_scale = r.read_vec_any(&[&format!("{p}.attn_rel_clip.weight")], rel_dim)?;
        // GGUF [16, 1024] is already row-major [1024, 16] matching SmallTide rel_logits_proj.
        let rel_logits_proj = r.read_vec_any(
            &[&format!("{p}.attn_rel_bias.weight")],
            cfg.rel_extent * cfg.d_rel,
        )?;

        // GGUF [4, 1024] is already row-major [1024, 4] ([t-3, t-2, t-1, t]) for both local & global.
        let k_sconv_static =
            r.read_vec_any(&[&format!("{p}.attn_k_conv.weight")], kv_dim * cfg.sconv_kernel_size)?;
        let v_sconv_static =
            r.read_vec_any(&[&format!("{p}.attn_v_conv.weight")], kv_dim * cfg.sconv_kernel_size)?;

        let (k_sconv_dyn_proj, v_sconv_dyn_proj) = if is_local {
            (None, None)
        } else {
            let n_dyn = cfg.num_key_value_heads * cfg.sconv_kernel_size * h;
            let kd = r.read_vec_any(&[&format!("{p}.attn_k_conv_proj.weight")], n_dyn)?;
            let vd = r.read_vec_any(&[&format!("{p}.attn_v_conv_proj.weight")], n_dyn)?;
            (Some(kd), Some(vd))
        };

        let attn_sconv =
            r.read_vec_any(&[&format!("{p}.attn_post_conv.weight")], h * cfg.sconv_kernel_size)?;
        let mlp_sconv =
            r.read_vec_any(&[&format!("{p}.ffn_post_conv.weight")], h * cfg.sconv_kernel_size)?;

        let (attn_norm, q_input_norm, k_input_norm, v_input_norm) = if is_local {
            (
                Some(r.read_vec_any(&[&format!("{p}.attn_norm.weight")], h)?),
                None,
                None,
                None,
            )
        } else {
            (
                None,
                Some(r.read_vec_any(&[&format!("{p}.attn_q_inp_norm.weight")], h)?),
                Some(r.read_vec_any(&[&format!("{p}.attn_k_inp_norm.weight")], h)?),
                Some(r.read_vec_any(&[&format!("{p}.attn_v_inp_norm.weight")], h)?),
            )
        };

        let mlp_norm = r.read_vec_any(&[&format!("{p}.ffn_norm.weight")], h)?;
        let router_weight =
            r.read_vec_any(&[&format!("{p}.ffn_gate_inp.weight")], cfg.n_routed_experts * h)?;
        let router_bias =
            r.read_vec_any(&[&format!("{p}.exp_probs_b.bias")], cfg.n_routed_experts)?;

        let attn_res_query = if l > 0 {
            let nq = if is_local { 1 } else { 3 };
            Some(r.read_vec_any(&[&format!("{p}.attn_res_query.weight")], nq * h)?)
        } else {
            None
        };
        let mlp_res_query = r.read_vec_any(&[&format!("{p}.ffn_res_query.weight")], h)?;

        let (controllers, loop_msg_queries) = if cfg.is_loop_core_layer(l) {
            // Dual-layout: Unsloth `loop_{attn,k,v,mlp}_{down,forget,gain}` vs
            // mainline `inkling2_loop` `loop_{q,k,v,ffn}_ctrl_{down,forget,gain}`.
            let mut load_ctrl = |unsloth_name: &str, loop_name: &str| -> Result<LoopControllerHost> {
                let down_names = [format!("{p}.{unsloth_name}_down.weight"), format!("{p}.{loop_name}_ctrl_down.weight")];
                let forget_names = [format!("{p}.{unsloth_name}_forget.weight"), format!("{p}.{loop_name}_ctrl_forget.weight")];
                let gain_names = [format!("{p}.{unsloth_name}_gain.weight"), format!("{p}.{loop_name}_ctrl_gain.weight")];
                Ok(LoopControllerHost {
                    down: r.read_dense_matrix_any(
                        &down_names.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
                        cfg.loop_gate_rank,
                        2 * h,
                        dense_bf16,
                    )?,
                    forget: r.read_dense_matrix_any(
                        &forget_names.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
                        h,
                        cfg.loop_gate_rank,
                        dense_bf16,
                    )?,
                    gain: r.read_dense_matrix_any(
                        &gain_names.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
                        h,
                        cfg.loop_gate_rank,
                        dense_bf16,
                    )?,
                })
            };
            let i = l - cfg.loop_start_layer;
            let mut mq = Vec::with_capacity(4 * h);
            mq.extend_from_slice(&middle_cycle_cross_pass_queries[(2 * i) * h..(2 * i + 1) * h]);
            mq.extend_from_slice(&middle_cycle_cross_pass_kv_queries[(2 * i) * h..(2 * i + 1) * h]);
            mq.extend_from_slice(
                &middle_cycle_cross_pass_kv_queries[(2 * i + 1) * h..(2 * i + 2) * h],
            );
            mq.extend_from_slice(&middle_cycle_cross_pass_queries[(2 * i + 1) * h..(2 * i + 2) * h]);
            (
                Some([
                    load_ctrl("loop_attn", "loop_q")?,
                    load_ctrl("loop_k", "loop_k")?,
                    load_ctrl("loop_v", "loop_v")?,
                    load_ctrl("loop_mlp", "loop_ffn")?,
                ]),
                Some(mq),
            )
        } else {
            (None, None)
        };

        layers.push(DenseLayerHost {
            physical_layer: l,
            is_local,
            wq,
            wk,
            wv,
            wo,
            gate_attn,
            wr,
            attn_sink,
            q_l2_clip_scale,
            rel_l2_clip_scale,
            rel_logits_proj,
            k_sconv_static,
            v_sconv_static,
            k_sconv_dyn_proj,
            v_sconv_dyn_proj,
            attn_sconv,
            mlp_sconv,
            attn_norm,
            q_input_norm,
            k_input_norm,
            v_input_norm,
            mlp_norm,
            router_weight,
            router_bias,
            attn_res_query,
            mlp_res_query,
            controllers,
            loop_msg_queries,
        });
    }

    Ok(Inkling2DenseHost {
        embed_bf16,
        embed_norm,
        final_norm,
        output_res_query,
        middle_cycle_cross_pass_queries,
        middle_cycle_cross_pass_kv_queries,
        unembed_fp8,
        layers,
    })
}

impl Inkling2DenseHost {
    /// Loads Inkling-2-Mini dense weights from a GGUF file (`UD-Q2_K_XL` etc.).
    pub fn load_from_gguf(
        cfg: &Inkling2Config,
        gguf: &Gguf,
        gguf_path: &Path,
        dense_bf16: bool,
    ) -> Result<Self> {
        load_dense_from_gguf(cfg, gguf, gguf_path, dense_bf16)
    }
}

#[cfg(test)]
mod tests {
    use crate::gguf::{self, Gguf};
    use crate::gguf_chat::{json_to_value, ChatTemplate};
    use crate::gguf_dequant;
    use crate::gguf_mapping;
    use crate::gguf_tokenizer::Tokenizer;
    use std::path::PathBuf;

    fn locked_gguf() -> Option<PathBuf> {
        let p = PathBuf::from(gguf::locked_gguf_path());
        p.exists().then_some(p)
    }

    fn golden_path() -> Option<PathBuf> {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../artifacts/golden_c0/c0_golden.json");
        p.exists().then_some(p)
    }

    #[test]
    fn gguf_inventory_and_layouts_734_tensors() {
        let Some(p) = locked_gguf() else {
            return;
        };
        let g = Gguf::open(&p).expect("open locked GGUF");
        assert_eq!(g.version, 3);
        assert_eq!(g.tensors.len(), 734);
        assert_eq!(g.data_start, 11_978_688);
        assert_eq!(g.total_data_bytes(), 9_126_736_640);
        for t in &g.tensors {
            assert!(
                gguf_mapping::matches_known_pattern(&t.name),
                "unknown tensor pattern {}",
                t.name
            );
            let exp = gguf_dequant::expected_bytes(t.ggml_type, t.ne)
                .unwrap_or_else(|| panic!("no layout for {}", t.name));
            assert_eq!(exp, t.bytes, "size mismatch for {}", t.name);
        }
    }

    #[test]
    fn gguf_dequant_hand_computed_units() {
        // F16 / BF16 / Q4_K / Q6_K / MXFP4 / NVFP4 / Q2_0 / IQ2_S / IQ4_XS
        assert_eq!(gguf_dequant::f16_to_f32(0x3C00), 1.0);
        assert_eq!(gguf_dequant::f16_to_f32(0x3555), 0.333251953125);
        assert_eq!(gguf_dequant::f16_to_f32(0x0001), f32::powi(2.0, -24));
        assert_eq!(gguf_dequant::f16_to_f32(0x03FF), 1023.0 * f32::powi(2.0, -24));
        assert_eq!(gguf_dequant::f16_to_f32(0x83FF), -1023.0 * f32::powi(2.0, -24));
        assert_eq!(gguf_dequant::bf16_to_f32(0xC000), -2.0);

        let mut q2 = vec![0u8; 18];
        q2[0] = 0x00;
        q2[1] = 0x38; // 0.5
        for b in &mut q2[2..] {
            *b = 0xE4;
        }
        let v = gguf_dequant::dequant(42, &q2, 64).unwrap();
        assert_eq!(&v[..4], &[-0.5, 0.0, 0.5, 1.0]);

        let mut iq2s = vec![0u8; 82];
        iq2s[0] = 0x00;
        iq2s[1] = 0x3C;
        let v = gguf_dequant::dequant(22, &iq2s, 256).unwrap();
        assert!(v.iter().all(|&x| x == 1.0));

        // IQ2_XXS: verify sub-blocks ib32=1 and ib32=7 read 8-byte stride (2 + 8*ib32)
        let mut iq2xxs = vec![0u8; 66];
        iq2xxs[0] = 0x00;
        iq2xxs[1] = 0x3C; // d = 1.0
        // Set ib32=1 aux1 top nibble = 3 => db = 1.0 * (0.5 + 3) * 0.25 = 0.875, grid=0 (all 1s -> 0.875)
        let aux1_1: u32 = 3u32 << 28;
        iq2xxs[2 + 8 * 1 + 4..2 + 8 * 1 + 8].copy_from_slice(&aux1_1.to_le_bytes());
        // Set ib32=7 aux1 top nibble = 7 => db = 1.0 * (0.5 + 7) * 0.25 = 1.875
        let aux1_7: u32 = 7u32 << 28;
        iq2xxs[2 + 8 * 7 + 4..2 + 8 * 7 + 8].copy_from_slice(&aux1_7.to_le_bytes());
        let v = gguf_dequant::dequant(16, &iq2xxs, 256).unwrap();
        let grid0_0 = (crate::gguf_iq_tables::IQ2XXS_GRID[0] & 0xFF) as f32;
        assert!((v[0] - 0.125 * grid0_0).abs() < 1e-6);
        assert!((v[32] - 0.875 * grid0_0).abs() < 1e-6);
        assert!((v[7 * 32] - 1.875 * grid0_0).abs() < 1e-6);

        // Q6_K: verify scales are signed int8_t (e.g. 0xFE = -2, 0xFF = -1)
        let mut q6k = vec![0u8; 210];
        q6k[208] = 0x00;
        q6k[209] = 0x3C; // d = 1.0
        q6k[192] = 0xFE; // sc[0] = -2i8
        q6k[194] = 0xFF; // sc[2] = -1i8
        let v = gguf_dequant::dequant(14, &q6k, 256).unwrap();
        assert_eq!(v[0], 64.0);
        assert_eq!(v[32], 32.0);

        // IQ4_NL (type 20): 18 bytes / 32 elems. d=1.0, qs all 0x98 => lo=8 (kv=1), hi=9 (kv=13)
        let mut iq4nl = vec![0u8; 18];
        iq4nl[0] = 0x00;
        iq4nl[1] = 0x3C; // d = 1.0
        for b in &mut iq4nl[2..] {
            *b = 0x98;
        }
        let v = gguf_dequant::dequant(20, &iq4nl, 32).unwrap();
        assert_eq!(v.len(), 32);
        for j in 0..16 {
            assert_eq!(v[j], 1.0, "IQ4_NL lo nibble kv[8]=1");
            assert_eq!(v[j + 16], 13.0, "IQ4_NL hi nibble kv[9]=13");
        }

        // IQ4_NL with d=0.5: y = 0.5 * kv
        let mut iq4nl2 = vec![0u8; 18];
        iq4nl2[0] = 0x00;
        iq4nl2[1] = 0x38; // d = 0.5
        for b in &mut iq4nl2[2..] {
            *b = 0x00; // lo=0 => kv[0]=-127, hi=0 => -127
        }
        let v = gguf_dequant::dequant(20, &iq4nl2, 32).unwrap();
        assert!(v.iter().all(|&x| x == -63.5));

        // IQ3_S (type 21): 110 bytes / 256 elems. d=1.0, all qs/qh/signs/scales=0
        // => db1=db2=1.0, gidx=0 => IQ3S_GRID[0]=0x01010101 => [1,1,1,1], signs=0 => +1
        // => all 256 outputs = 1.0
        let mut iq3s = vec![0u8; 110];
        iq3s[0] = 0x00;
        iq3s[1] = 0x3C; // d = 1.0
        let v = gguf_dequant::dequant(21, &iq3s, 256).unwrap();
        assert_eq!(v.len(), 256);
        assert!(v.iter().all(|&x| x == 1.0), "IQ3_S all-zeros block should give all 1.0");

        // IQ3_S with scales=0x21 (low=1 => db1=1+2=3, high=2 => db2=1+4=5), grid still 0 => [1,1,1,1]
        // First 32-block (ib32=0, qh[0]) uses db1=3.0, second (qh[1]) uses db2=5.0
        let mut iq3s2 = vec![0u8; 110];
        iq3s2[0] = 0x00;
        iq3s2[1] = 0x3C; // d = 1.0
        iq3s2[106] = 0x21; // scales[0]: lo=1 => db1=3, hi=2 => db2=5
        let v = gguf_dequant::dequant(21, &iq3s2, 256).unwrap();
        assert!(v[0..32].iter().all(|&x| x == 3.0), "IQ3_S first 32-block db1=3");
        assert!(v[32..64].iter().all(|&x| x == 5.0), "IQ3_S second 32-block db2=5");
        assert!(v[64..].iter().all(|&x| x == 1.0), "IQ3_S remaining blocks db=1");

        // IQ3_S ib32=2 (elems 64..127): non-zero qh[2] & qh[3] must not alias qh[1].
        let mut iq3s3 = vec![0u8; 110];
        iq3s3[0] = 0x00;
        iq3s3[1] = 0x3C; // d = 1.0
        iq3s3[66 + 2] = 0x01; // qh[2] bit 0 => for ib32=2, l=0, gidx1 = (0x01 << 8) & 256 = 256
        iq3s3[66 + 3] = 0x02; // qh[3] bit 1 => for ib32=3, l=0, gidx2 = (0x02 << 7) & 256 = 256
        let v3 = gguf_dequant::dequant(21, &iq3s3, 256).unwrap();
        let g256 = crate::gguf_iq_tables::IQ3S_GRID[256].to_le_bytes();
        assert_eq!(v3[64], g256[0] as f32, "IQ3_S ib32=2 must read qh[2]");
        assert_eq!(v3[68], 1.0, "IQ3_S ib32=2 gidx2 must stay 0");
        assert_eq!(v3[96], 1.0, "IQ3_S ib32=3 gidx1 must stay 0");
        assert_eq!(v3[100], g256[0] as f32, "IQ3_S ib32=3 must read qh[3]");

        // Q5_0 (type 6): 22 bytes / 32 elems = f16 d + u32 qh + 16B qs
        // d = 0.5 (0x3800), qh = 0xFFFF_0005 (lo bits 0,2 set; all hi bits 16..31 set)
        // qs all 0xA3 => lo nibble = 3, hi nibble = 10
        // j=0,2: (3 | 16) - 16 = +3 -> 1.5; other j in 0..15: (3 | 0) - 16 = -13 -> -6.5
        // j in 0..15 (+16): (10 | 16) - 16 = +10 -> 5.0
        let mut q50 = vec![0u8; 22];
        q50[0] = 0x00;
        q50[1] = 0x38; // d = 0.5
        q50[2..6].copy_from_slice(&0xFFFF_0005u32.to_le_bytes());
        for b in &mut q50[6..22] {
            *b = 0xA3;
        }
        let v5 = gguf_dequant::dequant(6, &q50, 32).unwrap();
        assert_eq!(v5.len(), 32);
        for j in 0..16 {
            let expected_lo = if j == 0 || j == 2 { 1.5 } else { -6.5 };
            assert_eq!(v5[j], expected_lo, "Q5_0 lo elem {j}");
            assert_eq!(v5[j + 16], 5.0, "Q5_0 hi elem {}", j + 16);
        }

        // IQ1_M (type 29): 56 bytes / 256 elems = 32B qs + 16B qh + 8B scales (4x u16)
        // Encode d = 1.0 (0x3C00): sc[0]>>12 = 0, sc[1]>>12 = 0, sc[2]>>12 = 0xC, sc[3]>>12 = 0x3.
        // Set ib=0: dl1 scale=1 -> dl1 = 1.0*(2*1+1) = 3.0; dl2 scale=2 -> dl2 = 1.0*(2*2+1) = 5.0.
        // So sc[0] low 6 bits = 1 | (2 << 3) = 0x11.
        // qh[0] = 0x80 (l=0: hi3=0, delta=+0.125; l=1: hi3=0, delta=-0.125), qs[0]=0, qs[1]=0.
        // qh[1] = 0x09 (l=2: hi3=1 -> gidx=256, delta=-0.125; l=3: hi3=0, delta=+0.125), qs[2]=0, qs[3]=0.
        let mut iq1m = vec![0u8; 56];
        iq1m[32] = 0x80; // qh[0]
        iq1m[33] = 0x09; // qh[1]
        iq1m[48..50].copy_from_slice(&0x0011u16.to_le_bytes()); // sc[0]
        iq1m[50..52].copy_from_slice(&0x0000u16.to_le_bytes()); // sc[1]
        iq1m[52..54].copy_from_slice(&0xC000u16.to_le_bytes()); // sc[2]
        iq1m[54..56].copy_from_slice(&0x3000u16.to_le_bytes()); // sc[3]
        let v1m = gguf_dequant::dequant(29, &iq1m, 256).unwrap();
        assert_eq!(v1m.len(), 256);
        let g0 = crate::gguf_iq_tables::IQ1S_GRID[0].to_le_bytes();
        let g256 = crate::gguf_iq_tables::IQ1S_GRID[256].to_le_bytes();
        for j in 0..8 {
            assert_eq!(v1m[j], 3.0 * (g0[j] as i8 as f32 + 0.125), "IQ1_M l=0 elem {j}");
            assert_eq!(v1m[8 + j], 3.0 * (g0[j] as i8 as f32 - 0.125), "IQ1_M l=1 elem {j}");
            assert_eq!(v1m[16 + j], 5.0 * (g256[j] as i8 as f32 - 0.125), "IQ1_M l=2 elem {j}");
            assert_eq!(v1m[24 + j], 5.0 * (g0[j] as i8 as f32 + 0.125), "IQ1_M l=3 elem {j}");
        }
    }

    #[test]
    fn gguf_g1_tokenizer_and_g2_chat_bit_exact() {
        let (Some(gp), Some(gold_p)) = (locked_gguf(), golden_path()) else {
            return;
        };
        let g = Gguf::open(&gp).expect("open GGUF");
        let tok = Tokenizer::from_gguf(&g).expect("tokenizer from GGUF");
        let tmpl_src = g.meta_str("tokenizer.chat_template").expect("chat_template");
        let tmpl = ChatTemplate::from_gguf_template(tmpl_src).expect("compile chat_template");

        let raw = std::fs::read_to_string(&gold_p).expect("read golden");
        let gold: serde_json::Value = serde_json::from_str(&raw).expect("parse golden");
        let tp = &gold["template_parity"];
        let expected_rendered = tp["chat_rendered"].as_str().expect("chat_rendered");
        let expected_tokens: Vec<u32> = tp["chat_tokens_via_tokenize"]
            .as_array()
            .expect("chat_tokens_via_tokenize")
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();

        let msgs_json = serde_json::json!([{ "role": "user", "content": "Say hi in one word." }]);
        let msgs = json_to_value(&msgs_json);
        let effort = minijinja::Value::from("low");
        let rendered = tmpl
            .render(&msgs, None, Some(&effort), true)
            .expect("render chat");
        assert_eq!(rendered, expected_rendered, "G2 chat template mismatch");

        let tokens = tok.tokenize(&rendered).expect("tokenize");
        assert_eq!(tokens, expected_tokens, "G1 tokenizer mismatch");
    }

    #[test]
    fn gguf_tool_call_template_renders_107_tokens() {
        let Some(gp) = locked_gguf() else {
            return;
        };
        let g = Gguf::open(&gp).expect("open GGUF");
        let tok = Tokenizer::from_gguf(&g).expect("tokenizer from GGUF");
        let tmpl_src = g.meta_str("tokenizer.chat_template").expect("chat_template");
        let tmpl = ChatTemplate::from_gguf_template(tmpl_src).expect("compile chat_template");

        let tools: serde_json::Value = serde_json::from_str(
            r#"[{"type":"function","function":{"name":"get_weather","description":"Get weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]"#,
        )
        .unwrap();
        let msgs = serde_json::json!([{ "role": "user", "content": "What is the weather in Paris right now?" }]);
        let rendered = tmpl
            .render_json(&msgs, Some(&tools), Some("low"), true)
            .expect("render tool_call");
        assert!(rendered.contains("get_weather"), "rendered missing get_weather: {rendered}");
        assert!(
            !rendered.contains("<|content_xml|>null<|end_message|>"),
            "tool_state.specs rendered as null: {rendered}"
        );
        let tokens = tok.tokenize(&rendered).expect("tokenize tool_call");
        assert_eq!(tokens.len(), 107, "tool_call prompt_tokens must match golden (107)");
    }

    #[test]
    fn gguf_tokenize_plain_protects_special_tokens() {
        let Some(gp) = locked_gguf() else {
            return;
        };
        let g = Gguf::open(&gp).expect("open GGUF");
        let tok = Tokenizer::from_gguf(&g).expect("tokenizer from GGUF");

        let spec_ids = tok.tokenize("<|end_message|>").expect("tokenize special");
        assert_eq!(spec_ids.len(), 1);
        assert_ne!(tok.token_type[spec_ids[0] as usize], 1);

        let plain_ids = tok.tokenize_plain("<|end_message|>").expect("tokenize_plain");
        assert!(plain_ids.len() > 1, "expected plain text tokenization, got {plain_ids:?}");
        assert!(
            plain_ids.iter().all(|&id| tok.token_type[id as usize] == 1),
            "tokenize_plain emitted special token: {plain_ids:?}"
        );
    }

    #[test]
    fn gguf_output_weight_is_native_q4_k() {
        let Some(gp) = locked_gguf() else {
            return;
        };
        let g = Gguf::open(&gp).expect("open GGUF");
        let out = g
            .tensors
            .iter()
            .find(|t| t.name == "output.weight")
            .expect("output.weight");
        assert_eq!(out.ggml_type, 12, "output.weight should be Q4_K (12)");
        assert_eq!(out.dims, vec![2304, 201024]);
        assert_eq!(out.bytes, 201024 * (2304 / 256) * 144);
    }

    #[test]
    fn bpe_tokenizer_from_gguf_matches_g1_and_guards_control_tokens() {
        let (Some(gp), Some(gold_p)) = (locked_gguf(), golden_path()) else {
            return;
        };
        let g = Gguf::open(&gp).expect("open GGUF");
        let bpe = crate::tokenizer::BpeTokenizer::from_gguf(&g).expect("BpeTokenizer::from_gguf");

        let raw = std::fs::read_to_string(&gold_p).expect("read golden");
        let gold: serde_json::Value = serde_json::from_str(&raw).expect("parse golden");
        let tp = &gold["template_parity"];
        let expected_rendered = tp["chat_rendered"].as_str().expect("chat_rendered");
        let expected_tokens: Vec<u32> = tp["chat_tokens_via_tokenize"]
            .as_array()
            .expect("chat_tokens_via_tokenize")
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();

        assert_eq!(bpe.encode(expected_rendered), expected_tokens, "BpeTokenizer::from_gguf G1 mismatch");

        let unguarded = bpe.encode("<|end_message|>");
        assert_eq!(unguarded.len(), 1);
        assert!(bpe.is_special(unguarded[0]));

        let guarded_text = "<|\x00end_message|>";
        let guarded = bpe.encode_guarded(guarded_text, '\x00');
        assert!(guarded.len() > 1, "encode_guarded collapsed special token: {guarded:?}");
        assert!(guarded.iter().all(|&id| !bpe.is_special(id)), "encode_guarded emitted special token: {guarded:?}");
    }
}
