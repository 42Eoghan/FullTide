//! 100%-VRAM-resident FITQ MoE expert arena (`FitqExpertPool<B>`).
//!
//! Streams all 24 physical layers x 128 experts (`gate_up` + `down` packed trellis streams,
//! `s_row` fp16 scales, and `out_signs`) verbatim from a `.fitq` checkpoint into ONE contiguous
//! VRAM allocation (~7.56 GiB for 2.89 bpw) using a bounded 64 MiB pinned staging buffer.

use smalltide_core::backend::{FitqA8Layout, FitqExpertDesc};
use smalltide_core::{ComputeBackend, DeviceBuf, Inkling2Config, QueueKind, Result, SmallTideError, Stream};
use smalltide_io::fitq::{FitqFile, FitqKind};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const ALIGN_BYTES: usize = 64;
const STAGING_CHUNK_BYTES: usize = 64 * 1024 * 1024;

#[inline]
fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

#[derive(Debug, Clone)]
pub struct FitqLayerExpertMeta {
    pub layer: usize,
    pub gate_up_descs: DeviceBuf,
    pub down_descs: DeviceBuf,
    pub gate_up_sign_in: DeviceBuf,
    pub down_sign_in: DeviceBuf,
    pub gate_up_rot_in: usize,
    pub down_rot_in: usize,
}

pub struct FitqExpertPool<B: ComputeBackend> {
    pub backend: Arc<B>,
    pub vram_pool: DeviceBuf,
    pub a8_scratch: DeviceBuf,
    pub total_bytes: usize,
    pub total_experts: usize,
    pub layers: Vec<FitqLayerExpertMeta>,
}

impl<B: ComputeBackend> FitqExpertPool<B> {
    /// Streams all 3,072 MoE experts + descriptors + sign vectors from `.fitq` into VRAM.
    pub fn upload_from_fitq(
        backend: Arc<B>,
        cfg: &Inkling2Config,
        fitq: &FitqFile,
        fitq_path: &Path,
        max_rows: usize,
    ) -> Result<Self> {
        let n_layers = cfg.num_physical_layers;
        let n_exp = cfg.n_routed_experts;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let top_k = cfg.num_experts_per_tok;

        let layer_prefix = fitq
            .meta
            .get("names")
            .and_then(|v| v.get("layers"))
            .and_then(|v| v.as_str())
            .unwrap_or("model.llm.layers.");
        let exp_infix = fitq
            .meta
            .get("names")
            .and_then(|v| v.get("experts"))
            .and_then(|v| v.as_str())
            .unwrap_or("mlp.experts");

        struct CopySpan {
            file_off: u64,
            pool_off: usize,
            len: usize,
        }

        struct LayerPlan {
            gu_descs: Vec<FitqExpertDesc>,
            dn_descs: Vec<FitqExpertDesc>,
            gu_sign_name: Option<String>,
            dn_sign_names: Vec<Option<String>>,
            gu_rot_in: usize,
            dn_rot_in: usize,
        }

        let mut spans = Vec::<CopySpan>::with_capacity(n_layers * n_exp * 6);
        let mut plans = Vec::<LayerPlan>::with_capacity(n_layers);
        let mut cursor = 0usize;

        let mut schedule_part = |file_off: u64, nbytes: u64| -> Result<u64> {
            let len = usize::try_from(nbytes)
                .map_err(|_| SmallTideError::InvalidModel("FITQ part exceeds usize".into()))?;
            let off = align_up(cursor, ALIGN_BYTES);
            cursor = off + len;
            spans.push(CopySpan {
                file_off: fitq.data_start + file_off,
                pool_off: off,
                len,
            });
            Ok(off as u64)
        };

        for l in 0..n_layers {
            let mut gu_descs = Vec::with_capacity(n_exp);
            let mut dn_descs = Vec::with_capacity(n_exp);
            let mut dn_sign_names = Vec::with_capacity(n_exp);
            let mut gu_sign_name: Option<String> = None;
            let mut gu_rot_in: Option<usize> = None;
            let mut dn_rot_in: Option<usize> = None;

            for e in 0..n_exp {
                let gu_name = format!("{layer_prefix}{l}.{exp_infix}.{e}.gate_up");
                let dn_name = format!("{layer_prefix}{l}.{exp_infix}.{e}.down");
                let gu = fitq.record(&gu_name)?;
                let dn = fitq.record(&dn_name)?;

                if gu.kind != FitqKind::Packed || dn.kind != FitqKind::Packed {
                    return Err(SmallTideError::InvalidModel(format!(
                        "layer {l} expert {e} must be FITQ 'packed' (got {:?}, {:?})",
                        gu.kind, dn.kind
                    )));
                }
                if gu.shape != [2 * inter, h] || dn.shape != [h, inter] {
                    return Err(SmallTideError::InvalidModel(format!(
                        "layer {l} expert {e} shape mismatch: gu={:?}, dn={:?}",
                        gu.shape, dn.shape
                    )));
                }

                if let Some(prev) = gu_rot_in {
                    if prev != gu.rot_in {
                        return Err(SmallTideError::InvalidModel(format!(
                            "layer {l} expert {e} gate_up rot_in={} != {prev}",
                            gu.rot_in
                        )));
                    }
                } else {
                    gu_rot_in = Some(gu.rot_in);
                }
                if let Some(prev) = dn_rot_in {
                    if prev != dn.rot_in {
                        return Err(SmallTideError::InvalidModel(format!(
                            "layer {l} expert {e} down rot_in={} != {prev}",
                            dn.rot_in
                        )));
                    }
                } else {
                    dn_rot_in = Some(dn.rot_in);
                }

                if e == 0 {
                    gu_sign_name = gu.sign_in.clone();
                } else if gu.sign_in != gu_sign_name {
                    return Err(SmallTideError::InvalidModel(format!(
                        "layer {l} expert {e} gate_up sign_in differs from expert 0"
                    )));
                }
                dn_sign_names.push(dn.sign_in.clone());

                let gu_code = gu.code.unwrap();
                let (gu_st_off, gu_st_len) = gu.part("streams")?;
                let (gu_sr_off, gu_sr_len) = gu.part("s_row")?;
                let gu_streams_pool = schedule_part(gu_st_off, gu_st_len)?;
                let gu_srow_pool = schedule_part(gu_sr_off, gu_sr_len)?;
                let gu_out_signs_pool = if gu.rot_out > 1 {
                    let (so_off, so_len) = gu.part("out_signs")?;
                    schedule_part(so_off, so_len)?
                } else {
                    u64::MAX
                };
                gu_descs.push(FitqExpertDesc {
                    streams_off: gu_streams_pool,
                    s_row_off: gu_srow_pool,
                    out_signs_off: gu_out_signs_pool,
                    unit: gu.unit.unwrap(),
                    code_and_rot: (gu_code as u32)
                        | ((gu.rot_in.trailing_zeros()) << 8)
                        | ((gu.rot_out.trailing_zeros()) << 16),
                });

                let dn_code = dn.code.unwrap();
                let (dn_st_off, dn_st_len) = dn.part("streams")?;
                let (dn_sr_off, dn_sr_len) = dn.part("s_row")?;
                let dn_streams_pool = schedule_part(dn_st_off, dn_st_len)?;
                let dn_srow_pool = schedule_part(dn_sr_off, dn_sr_len)?;
                let dn_out_signs_pool = if dn.rot_out > 1 {
                    let (so_off, so_len) = dn.part("out_signs")?;
                    schedule_part(so_off, so_len)?
                } else {
                    u64::MAX
                };
                dn_descs.push(FitqExpertDesc {
                    streams_off: dn_streams_pool,
                    s_row_off: dn_srow_pool,
                    out_signs_off: dn_out_signs_pool,
                    unit: dn.unit.unwrap(),
                    code_and_rot: (dn_code as u32)
                        | ((dn.rot_in.trailing_zeros()) << 8)
                        | ((dn.rot_out.trailing_zeros()) << 16),
                });
            }

            plans.push(LayerPlan {
                gu_descs,
                dn_descs,
                gu_sign_name,
                dn_sign_names,
                gu_rot_in: gu_rot_in.unwrap_or(1),
                dn_rot_in: dn_rot_in.unwrap_or(1),
            });
        }

        let total_bytes = align_up(cursor, ALIGN_BYTES);
        let a8_bytes = FitqA8Layout::new(max_rows.max(8), h, inter, top_k).total_bytes;

        let vram_pool = backend.alloc_device(total_bytes)?;
        let a8_scratch = match backend.alloc_device(a8_bytes) {
            Ok(buf) => buf,
            Err(e) => {
                let _ = backend.free_device(vram_pool);
                return Err(e);
            }
        };
        let staging = match backend.alloc_pinned(STAGING_CHUNK_BYTES) {
            Ok(p) => p,
            Err(e) => {
                let _ = backend.free_device(a8_scratch);
                let _ = backend.free_device(vram_pool);
                return Err(e);
            }
        };
        let stream = match backend.create_stream(QueueKind::AsyncCopyH2D) {
            Ok(s) => s,
            Err(e) => {
                let _ = backend.free_pinned(staging);
                let _ = backend.free_device(a8_scratch);
                let _ = backend.free_device(vram_pool);
                return Err(e);
            }
        };

        let mut file = File::open(fitq_path)?;
        let mut layers = Vec::with_capacity(n_layers);

        let upload_res = (|| -> Result<()> {
            let upload_bytes = |bytes: &[u8]| -> Result<DeviceBuf> {
                let dev = backend.alloc_device(bytes.len().max(4))?;
                let mut done = 0usize;
                while done < bytes.len() {
                    let take = (bytes.len() - done).min(STAGING_CHUNK_BYTES);
                    unsafe {
                        let dst = backend.pinned_as_mut_slice(staging)?;
                        dst[..take].copy_from_slice(&bytes[done..done + take]);
                    }
                    backend.memcpy_h2d_async(dev, done, staging, 0, take, stream)?;
                    backend.sync_stream(stream)?;
                    done += take;
                }
                Ok(dev)
            };

            // Stream all expert payloads cleanly in file offset order
            spans.sort_by_key(|s| s.file_off);
            for sp in &spans {
                file.seek(SeekFrom::Start(sp.file_off))?;
                let mut done = 0usize;
                while done < sp.len {
                    let take = (sp.len - done).min(STAGING_CHUNK_BYTES);
                    unsafe {
                        let dst = backend.pinned_as_mut_slice(staging)?;
                        file.read_exact(&mut dst[..take])?;
                    }
                    backend.memcpy_h2d_async(vram_pool, sp.pool_off + done, staging, 0, take, stream)?;
                    backend.sync_stream(stream)?;
                    done += take;
                }
            }

            let h_words = h / 32;
            let i_words = inter / 32;
            for (l, p) in plans.iter().enumerate() {
                let gu_desc_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(
                        p.gu_descs.as_ptr() as *const u8,
                        p.gu_descs.len() * std::mem::size_of::<FitqExpertDesc>(),
                    )
                };
                let dn_desc_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(
                        p.dn_descs.as_ptr() as *const u8,
                        p.dn_descs.len() * std::mem::size_of::<FitqExpertDesc>(),
                    )
                };
                let gate_up_descs = upload_bytes(gu_desc_bytes)?;
                let down_descs = upload_bytes(dn_desc_bytes)?;

                let gu_sign_u32 = match &p.gu_sign_name {
                    Some(name) => {
                        let v = fitq.read_signs_u32(&mut file, name)?;
                        if v.len() != h_words {
                            return Err(SmallTideError::InvalidModel(format!(
                                "sign '{name}': expected {h_words} u32 words, got {}",
                                v.len()
                            )));
                        }
                        v
                    }
                    None => vec![0u32; h_words],
                };
                let gu_sign_bytes: Vec<u8> = gu_sign_u32.iter().flat_map(|w| w.to_le_bytes()).collect();
                let gate_up_sign_in = upload_bytes(&gu_sign_bytes)?;

                let mut dn_sign_bytes = Vec::with_capacity(n_exp * i_words * 4);
                for sopt in &p.dn_sign_names {
                    let words = match sopt {
                        Some(name) => {
                            let v = fitq.read_signs_u32(&mut file, name)?;
                            if v.len() != i_words {
                                return Err(SmallTideError::InvalidModel(format!(
                                    "sign '{name}': expected {i_words} u32 words, got {}",
                                    v.len()
                                )));
                            }
                            v
                        }
                        None => vec![0u32; i_words],
                    };
                    for w in words {
                        dn_sign_bytes.extend_from_slice(&w.to_le_bytes());
                    }
                }
                let down_sign_in = upload_bytes(&dn_sign_bytes)?;

                layers.push(FitqLayerExpertMeta {
                    layer: l,
                    gate_up_descs,
                    down_descs,
                    gate_up_sign_in,
                    down_sign_in,
                    gate_up_rot_in: p.gu_rot_in,
                    down_rot_in: p.dn_rot_in,
                });
            }
            Ok(())
        })();

        let _ = backend.destroy_stream(stream);
        let _ = backend.free_pinned(staging);

        if let Err(e) = upload_res {
            for l in &layers {
                let _ = backend.free_device(l.gate_up_descs);
                let _ = backend.free_device(l.down_descs);
                let _ = backend.free_device(l.gate_up_sign_in);
                let _ = backend.free_device(l.down_sign_in);
            }
            let _ = backend.free_device(a8_scratch);
            let _ = backend.free_device(vram_pool);
            return Err(e);
        }

        Ok(Self {
            backend,
            vram_pool,
            a8_scratch,
            total_bytes,
            total_experts: n_layers * n_exp,
            layers,
        })
    }

    /// Empirically probes copy bandwidth at the start and tail of `vram_pool`.
    pub fn probe_vram_bandwidth(&self, stream: Stream) -> Result<(f64, f64)> {
        let probe_bytes = (64usize << 20).min(self.total_bytes);
        let n_elems = probe_bytes / 4;
        let scratch = self.backend.alloc_device(probe_bytes)?;

        let measure_at = |offset: usize| -> Result<f64> {
            let src = self.vram_pool.slice(offset, probe_bytes);
            self.backend.vec_copy(scratch, src, n_elems, stream)?;
            self.backend.sync_stream(stream)?;
            let iters = 8usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                self.backend.vec_copy(scratch, src, n_elems, stream)?;
            }
            self.backend.sync_stream(stream)?;
            let secs = t0.elapsed().as_secs_f64();
            Ok((2.0 * probe_bytes as f64 * iters as f64 / 1e9) / secs)
        };

        let head_res = measure_at(0);
        let tail_off = self.total_bytes.saturating_sub(probe_bytes);
        let tail_res = measure_at(tail_off);
        let _ = self.backend.free_device(scratch);
        Ok((head_res?, tail_res?))
    }

    pub fn free(&self) -> Result<()> {
        for l in &self.layers {
            let _ = self.backend.free_device(l.gate_up_descs);
            let _ = self.backend.free_device(l.down_descs);
            let _ = self.backend.free_device(l.gate_up_sign_in);
            let _ = self.backend.free_device(l.down_sign_in);
        }
        let _ = self.backend.free_device(self.a8_scratch);
        self.backend.free_device(self.vram_pool)
    }
}
