//! Dense text weight loader for Inkling-2-Mini `.fitq` checkpoints (`smalltide-io`).
//!
//! Reads all non-expert `model.llm.*` tensors from a `FitqFile`:
//! - Streams `model.llm.embed.weight` (`int8row` / `BF16`) into Host RAM as BF16 (`~883 MiB`, 0 VRAM)
//! - Un-rotates `plain8`/`packed` attention projections and `model.llm.unembed.weight` in `f64`
//!   and packs them into `FP8_E4M3FN` + per-row `f32` scales (or native `BF16` if `dense_bf16`)
//! - Loads small `exact` tensors (norms, `attn_res`, `sconv`, `rel_logits_proj`, `clip`, routers) as `f32`.

use crate::dense_loader::{DenseLayerHost, Fp8MatrixHost, Inkling2DenseHost, LoopControllerHost};
use crate::fitq::{FitqFile, FitqKind};
use crate::quant::{f32_slice_to_bf16_bytes, quantize_bf16_bytes_to_fp8_rows, quantize_f32_rows_to_fp8};
use smalltide_core::{Inkling2Config, Result, SmallTideError};
use std::fs::File;
use std::path::Path;

fn read_vec_f32(fitq: &FitqFile, file: &mut File, name: &str, expected_len: usize) -> Result<Vec<f32>> {
    let vals = fitq.read_exact_f32(file, name)?;
    if vals.len() != expected_len {
        return Err(SmallTideError::InvalidModel(format!(
            "FITQ tensor '{name}': expected {expected_len} elems, got {}",
            vals.len()
        )));
    }
    Ok(vals)
}

fn read_matrix(
    fitq: &FitqFile,
    file: &mut File,
    name: &str,
    expected_n_rows: usize,
    expected_k_cols: usize,
    keep_bf16: bool,
) -> Result<Fp8MatrixHost> {
    let rec = fitq.record(name)?;
    if rec.shape != [expected_n_rows, expected_k_cols] {
        return Err(SmallTideError::InvalidModel(format!(
            "FITQ matrix '{name}': expected shape [{expected_n_rows}, {expected_k_cols}], got {:?}",
            rec.shape
        )));
    }

    if let FitqKind::Exact { dtype } = &rec.kind {
        if dtype == "BF16" {
            let raw = fitq.read_part_bytes(file, rec, "data")?;
            return if keep_bf16 {
                Ok(Fp8MatrixHost {
                    n_rows: expected_n_rows,
                    k_cols: expected_k_cols,
                    data: raw,
                    row_scales: Vec::new(),
                    is_bf16: true,
                    is_q4_k: false,
                })
            } else {
                let (data, row_scales) =
                    quantize_bf16_bytes_to_fp8_rows(&raw, expected_n_rows, expected_k_cols);
                Ok(Fp8MatrixHost {
                    n_rows: expected_n_rows,
                    k_cols: expected_k_cols,
                    data,
                    row_scales,
                    is_bf16: false,
                    is_q4_k: false,
                })
            };
        }
    }

    let (vals, _, _) = fitq.read_matrix_unrotated_f32(file, name)?;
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

/// Loads all Inkling-2-Mini dense text weights from a `.fitq` checkpoint.
pub fn load_dense_from_fitq(
    cfg: &Inkling2Config,
    fitq: &FitqFile,
    fitq_path: &Path,
    dense_bf16: bool,
) -> Result<Inkling2DenseHost> {
    let mut file = File::open(fitq_path)?;
    let h = cfg.hidden_size;
    let v_pad = cfg.vocab_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let rel_dim = cfg.num_attention_heads * cfg.d_rel;
    let loop_len = cfg.loop_end_exclusive - cfg.loop_start_layer;

    let embed_rec = fitq.record("model.llm.embed.weight")?;
    if embed_rec.shape != [v_pad, h] {
        return Err(SmallTideError::InvalidModel(format!(
            "model.llm.embed.weight: expected [{v_pad}, {h}], got {:?}",
            embed_rec.shape
        )));
    }
    let embed_bf16 = fitq.read_table_as_bf16(&mut file, "model.llm.embed.weight")?;

    let embed_norm = read_vec_f32(fitq, &mut file, "model.llm.embed_norm.weight", h)?;
    let final_norm = read_vec_f32(fitq, &mut file, "model.llm.norm.weight", h)?;
    let output_res_query = read_vec_f32(fitq, &mut file, "model.llm.attn_res.output_query", h)?;
    let middle_cycle_cross_pass_queries = read_vec_f32(
        fitq,
        &mut file,
        "model.llm.middle_cycle_cross_pass_queries",
        2 * loop_len * h,
    )?;
    let middle_cycle_cross_pass_kv_queries = read_vec_f32(
        fitq,
        &mut file,
        "model.llm.middle_cycle_cross_pass_kv_queries",
        2 * loop_len * h,
    )?;
    let unembed_fp8 = read_matrix(fitq, &mut file, "model.llm.unembed.weight", v_pad, h, dense_bf16)?;

    let mut layers = Vec::with_capacity(cfg.num_physical_layers);
    for l in 0..cfg.num_physical_layers {
        let p = format!("model.llm.layers.{l}");
        let is_local = cfg.is_local_layer(l);

        let wq = read_matrix(fitq, &mut file, &format!("{p}.attn.wq_du.weight"), q_dim, h, dense_bf16)?;
        let wk = read_matrix(fitq, &mut file, &format!("{p}.attn.wk_dv.weight"), kv_dim, h, dense_bf16)?;
        let wv = read_matrix(fitq, &mut file, &format!("{p}.attn.wv_dv.weight"), kv_dim, h, dense_bf16)?;
        let wo = read_matrix(fitq, &mut file, &format!("{p}.attn.wo_ud.weight"), h, q_dim, dense_bf16)?;
        let gate_attn =
            read_matrix(fitq, &mut file, &format!("{p}.attn.gate_attn.weight"), q_dim, h, dense_bf16)?;
        let wr = read_matrix(fitq, &mut file, &format!("{p}.attn.wr_du.weight"), rel_dim, h, dense_bf16)?;
        let attn_sink = read_vec_f32(
            fitq,
            &mut file,
            &format!("{p}.attn.attn_sink_proj.weight"),
            cfg.num_attention_heads * h,
        )?;

        let q_l2_clip_scale = read_vec_f32(
            fitq,
            &mut file,
            &format!("{p}.attn.q_l2_clip.scale"),
            cfg.num_attention_heads * cfg.head_dim,
        )?;
        let rel_l2_clip_scale = read_vec_f32(
            fitq,
            &mut file,
            &format!("{p}.attn.rel_l2_clip.scale"),
            cfg.num_attention_heads * cfg.d_rel,
        )?;
        let rel_logits_proj_raw = read_vec_f32(
            fitq,
            &mut file,
            &format!("{p}.attn.rel_logits_proj.proj"),
            cfg.d_rel * cfg.rel_extent,
        )?;
        let d_rel = cfg.d_rel;
        let rel_extent = cfg.rel_extent;
        let mut rel_logits_proj = vec![0.0f32; rel_extent * d_rel];
        for r in 0..d_rel {
            for dist in 0..rel_extent {
                rel_logits_proj[dist * d_rel + r] = rel_logits_proj_raw[r * rel_extent + dist];
            }
        }

        let (k_sconv_static, v_sconv_static, k_sconv_dyn_proj, v_sconv_dyn_proj) = if is_local {
            (
                read_vec_f32(fitq, &mut file, &format!("{p}.attn.k_sconv.weight"), kv_dim * 4)?,
                read_vec_f32(fitq, &mut file, &format!("{p}.attn.v_sconv.weight"), kv_dim * 4)?,
                None,
                None,
            )
        } else {
            let k_raw =
                read_vec_f32(fitq, &mut file, &format!("{p}.attn.k_sconv.static_w"), kv_dim * 4)?;
            let v_raw =
                read_vec_f32(fitq, &mut file, &format!("{p}.attn.v_sconv.static_w"), kv_dim * 4)?;
            let flip_transpose = |raw: &[f32]| -> Vec<f32> {
                let mut out = vec![0.0f32; kv_dim * 4];
                for c in 0..kv_dim {
                    for k in 0..4 {
                        out[c * 4 + k] = raw[(3 - k) * kv_dim + c];
                    }
                }
                out
            };
            (
                flip_transpose(&k_raw),
                flip_transpose(&v_raw),
                Some(read_vec_f32(
                    fitq,
                    &mut file,
                    &format!("{p}.attn.k_sconv.weight_proj"),
                    32 * h,
                )?),
                Some(read_vec_f32(
                    fitq,
                    &mut file,
                    &format!("{p}.attn.v_sconv.weight_proj"),
                    32 * h,
                )?),
            )
        };

        let attn_sconv = read_vec_f32(fitq, &mut file, &format!("{p}.attn_sconv.weight"), h * 4)?;
        let mlp_sconv = read_vec_f32(fitq, &mut file, &format!("{p}.mlp_sconv.weight"), h * 4)?;

        let (attn_norm, q_input_norm, k_input_norm, v_input_norm) = if is_local {
            (
                Some(read_vec_f32(fitq, &mut file, &format!("{p}.attn_norm.weight"), h)?),
                None,
                None,
                None,
            )
        } else {
            (
                None,
                Some(read_vec_f32(fitq, &mut file, &format!("{p}.q_input_norm.weight"), h)?),
                Some(read_vec_f32(fitq, &mut file, &format!("{p}.k_input_norm.weight"), h)?),
                Some(read_vec_f32(fitq, &mut file, &format!("{p}.v_input_norm.weight"), h)?),
            )
        };

        let mlp_norm = read_vec_f32(fitq, &mut file, &format!("{p}.mlp_norm.weight"), h)?;
        let router_weight = read_vec_f32(
            fitq,
            &mut file,
            &format!("{p}.mlp.gate.weight"),
            cfg.n_routed_experts * h,
        )?;
        let router_bias = read_vec_f32(
            fitq,
            &mut file,
            &format!("{p}.mlp.gate.bias"),
            cfg.n_routed_experts,
        )?;

        let attn_res_query = if l > 0 {
            let expected = if is_local { h } else { 3 * h };
            Some(read_vec_f32(
                fitq,
                &mut file,
                &format!("model.llm.attn_res.attn_queries.{}", l - 1),
                expected,
            )?)
        } else {
            None
        };
        let mlp_res_query = read_vec_f32(
            fitq,
            &mut file,
            &format!("model.llm.attn_res.mlp_queries.{l}"),
            h,
        )?;

        let (controllers, loop_msg_queries) = if cfg.is_loop_core_layer(l) {
            let rank = cfg.loop_gate_rank;
            let mut load_ctrl = |name: &str| -> Result<LoopControllerHost> {
                Ok(LoopControllerHost {
                    down: read_matrix(
                        fitq,
                        &mut file,
                        &format!("{p}.controllers.{name}.down_weight"),
                        rank,
                        2 * h,
                        dense_bf16,
                    )?,
                    forget: read_matrix(
                        fitq,
                        &mut file,
                        &format!("{p}.controllers.{name}.forget_weight"),
                        h,
                        rank,
                        dense_bf16,
                    )?,
                    gain: read_matrix(
                        fitq,
                        &mut file,
                        &format!("{p}.controllers.{name}.gain_weight"),
                        h,
                        rank,
                        dense_bf16,
                    )?,
                })
            };
            let i = l - cfg.loop_start_layer;
            let mut mq = Vec::with_capacity(4 * h);
            mq.extend_from_slice(&middle_cycle_cross_pass_queries[(2 * i) * h..(2 * i + 1) * h]);
            mq.extend_from_slice(&middle_cycle_cross_pass_kv_queries[(2 * i) * h..(2 * i + 1) * h]);
            mq.extend_from_slice(&middle_cycle_cross_pass_kv_queries[(2 * i + 1) * h..(2 * i + 2) * h]);
            mq.extend_from_slice(&middle_cycle_cross_pass_queries[(2 * i + 1) * h..(2 * i + 2) * h]);
            (
                Some([
                    load_ctrl("attn")?,
                    load_ctrl("k")?,
                    load_ctrl("v")?,
                    load_ctrl("mlp")?,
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
    pub fn load_from_fitq(
        cfg: &Inkling2Config,
        fitq: &FitqFile,
        fitq_path: &Path,
        dense_bf16: bool,
    ) -> Result<Self> {
        load_dense_from_fitq(cfg, fitq, fitq_path, dense_bf16)
    }
}
