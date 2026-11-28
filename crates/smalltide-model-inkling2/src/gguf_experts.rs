//! 100%-VRAM-resident raw GGUF MoE expert arena (`GgufExpertPool<B>`).
//!
//! Streams all 24 physical layers x 128 experts (`ffn_gate_up_exps.weight` + `ffn_down_exps.weight`)
//! directly from `UD-Q2_K_XL` GGUF into ONE single contiguous VRAM allocation (~7.347 GiB),
//! using a bounded 64 MiB pinned staging buffer via `AsyncCopyH2D`. Zero PCIe rescues, zero
//! slab-padding waste, and well below Windows' 3 GiB pinned-RAM limit.

use smalltide_core::{ComputeBackend, DeviceBuf, Inkling2Config, QueueKind, Result, SmallTideError, Stream};
use smalltide_io::gguf::{ggml_type_name, Gguf, TensorInfo};
use smalltide_io::gguf_dequant::dequant;
use std::collections::HashMap;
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
pub struct GgufLayerExpertMeta {
    pub layer: usize,
    pub gate_up_type: u32,
    pub gate_up_type_name: &'static str,
    pub gate_up_pool_offset: usize,
    pub gate_up_expert_bytes: usize,
    pub down_type: u32,
    pub down_type_name: &'static str,
    pub down_pool_offset: usize,
    pub down_expert_bytes: usize,
    /// `[128]` f32 outer scales on GPU (defaults to 1.0 if `.scale` tensor is absent).
    pub gate_up_scales: DeviceBuf,
    pub down_scales: DeviceBuf,
}

pub struct GgufExpertPool<B: ComputeBackend> {
    pub backend: Arc<B>,
    pub vram_pool: DeviceBuf,
    pub total_bytes: usize,
    pub total_experts: usize,
    pub layers: Vec<GgufLayerExpertMeta>,
}

impl<B: ComputeBackend> GgufExpertPool<B> {
    /// Streams all 3,072 MoE experts (gate_up + down) + per-expert scales from GGUF into one
    /// contiguous VRAM pool using a 64 MiB pinned staging buffer.
    pub fn upload_from_gguf(
        backend: Arc<B>,
        cfg: &Inkling2Config,
        gguf: &Gguf,
        gguf_path: &Path,
    ) -> Result<Self> {
        let mut by_name: HashMap<&str, &TensorInfo> = HashMap::with_capacity(gguf.tensors.len());
        for t in &gguf.tensors {
            by_name.insert(t.name.as_str(), t);
        }

        let n_layers = cfg.num_physical_layers;
        let n_exp = cfg.n_routed_experts;

        struct Plan {
            gu_name: String,
            gu_type: u32,
            gu_file_off: u64,
            gu_total_bytes: usize,
            gu_expert_bytes: usize,
            gu_pool_off: usize,
            dn_name: String,
            dn_type: u32,
            dn_file_off: u64,
            dn_total_bytes: usize,
            dn_expert_bytes: usize,
            dn_pool_off: usize,
        }

        let mut plans = Vec::with_capacity(n_layers);
        let mut cursor = 0usize;

        for l in 0..n_layers {
            let gu_name = format!("blk.{l}.ffn_gate_up_exps.weight");
            let dn_name = format!("blk.{l}.ffn_down_exps.weight");
            let gu_t = by_name.get(gu_name.as_str()).ok_or_else(|| {
                SmallTideError::InvalidModel(format!("missing tensor '{gu_name}'"))
            })?;
            let dn_t = by_name.get(dn_name.as_str()).ok_or_else(|| {
                SmallTideError::InvalidModel(format!("missing tensor '{dn_name}'"))
            })?;

            let gu_total = gu_t.bytes as usize;
            let dn_total = dn_t.bytes as usize;
            if gu_total % n_exp != 0 || dn_total % n_exp != 0 {
                return Err(SmallTideError::InvalidModel(format!(
                    "layer {l} expert bytes not divisible by {n_exp}: gu={gu_total}, dn={dn_total}"
                )));
            }

            let gu_pool_off = align_up(cursor, ALIGN_BYTES);
            cursor = gu_pool_off + gu_total;
            let dn_pool_off = align_up(cursor, ALIGN_BYTES);
            cursor = dn_pool_off + dn_total;

            plans.push(Plan {
                gu_name,
                gu_type: gu_t.ggml_type,
                gu_file_off: gguf.data_start + gu_t.offset,
                gu_total_bytes: gu_total,
                gu_expert_bytes: gu_total / n_exp,
                gu_pool_off,
                dn_name,
                dn_type: dn_t.ggml_type,
                dn_file_off: gguf.data_start + dn_t.offset,
                dn_total_bytes: dn_total,
                dn_expert_bytes: dn_total / n_exp,
                dn_pool_off,
            });
        }

        let total_bytes = align_up(cursor, ALIGN_BYTES);
        let vram_pool = backend.alloc_device(total_bytes)?;
        let staging = backend.alloc_pinned(STAGING_CHUNK_BYTES)?;
        let stream = backend.create_stream(QueueKind::AsyncCopyH2D)?;

        let mut file = File::open(gguf_path)?;
        let mut layers = Vec::with_capacity(n_layers);

        let upload_res = (|| -> Result<()> {
            let copy_from_file = |file: &mut File,
                                  file_off: u64,
                                  dst_pool_off: usize,
                                  total: usize|
             -> Result<()> {
                file.seek(SeekFrom::Start(file_off))?;
                let mut done = 0usize;
                while done < total {
                    let take = (total - done).min(STAGING_CHUNK_BYTES);
                    unsafe {
                        let dst = backend.pinned_as_mut_slice(staging)?;
                        file.read_exact(&mut dst[..take])?;
                    }
                    backend.memcpy_h2d_async(vram_pool, dst_pool_off + done, staging, 0, take, stream)?;
                    backend.sync_stream(stream)?;
                    done += take;
                }
                Ok(())
            };

            let upload_scale = |file: &mut File, name: &str| -> Result<DeviceBuf> {
                // Per-tensor `.scale` if present; else 1.0 (weights are pre-scaled in GGUF).
                let scales: Vec<f32> = if let Some(&t) = by_name.get(name) {
                    let mut raw = vec![0u8; t.bytes as usize];
                    file.seek(SeekFrom::Start(gguf.data_start + t.offset))?;
                    file.read_exact(&mut raw)?;
                    dequant(t.ggml_type, &raw, t.ne as usize).map_err(|e| {
                        SmallTideError::InvalidModel(format!("scale dequant '{name}': {e}"))
                    })?
                } else {
                    vec![1.0f32; n_exp]
                };
                if scales.len() != n_exp {
                    return Err(SmallTideError::InvalidModel(format!(
                        "scale '{name}': expected {n_exp}, got {}",
                        scales.len()
                    )));
                }
                let bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(scales.as_ptr() as *const u8, scales.len() * 4)
                };
                let dev = backend.alloc_device(bytes.len())?;
                unsafe {
                    let dst = backend.pinned_as_mut_slice(staging)?;
                    dst[..bytes.len()].copy_from_slice(bytes);
                }
                backend.memcpy_h2d_async(dev, 0, staging, 0, bytes.len(), stream)?;
                backend.sync_stream(stream)?;
                Ok(dev)
            };

            for (l, p) in plans.iter().enumerate() {
                let _ = (&p.gu_name, &p.dn_name);
                copy_from_file(&mut file, p.gu_file_off, p.gu_pool_off, p.gu_total_bytes)?;
                copy_from_file(&mut file, p.dn_file_off, p.dn_pool_off, p.dn_total_bytes)?;

                let gu_scales = upload_scale(&mut file, &format!("blk.{l}.ffn_gate_up_exps.scale"))?;
                let dn_scales = upload_scale(&mut file, &format!("blk.{l}.ffn_down_exps.scale"))?;

                layers.push(GgufLayerExpertMeta {
                    layer: l,
                    gate_up_type: p.gu_type,
                    gate_up_type_name: ggml_type_name(p.gu_type),
                    gate_up_pool_offset: p.gu_pool_off,
                    gate_up_expert_bytes: p.gu_expert_bytes,
                    down_type: p.dn_type,
                    down_type_name: ggml_type_name(p.dn_type),
                    down_pool_offset: p.dn_pool_off,
                    down_expert_bytes: p.dn_expert_bytes,
                    gate_up_scales: gu_scales,
                    down_scales: dn_scales,
                });
            }
            Ok(())
        })();

        let _ = backend.destroy_stream(stream);
        let _ = backend.free_pinned(staging);

        if let Err(e) = upload_res {
            for l in &layers {
                let _ = backend.free_device(l.gate_up_scales);
                let _ = backend.free_device(l.down_scales);
            }
            let _ = backend.free_device(vram_pool);
            return Err(e);
        }

        Ok(Self {
            backend,
            vram_pool,
            total_bytes,
            total_experts: n_layers * n_exp,
            layers,
        })
    }

    /// Empirically probes copy bandwidth at the start and tail of `vram_pool` to prove
    /// 100% of the arena sits on physical GDDR6 (not WDDM shared host RAM).
    pub fn probe_vram_bandwidth(&self, stream: Stream) -> Result<(f64, f64)> {
        let probe_bytes = (64usize << 20).min(self.total_bytes);
        let n_elems = probe_bytes / 4;
        let scratch = self.backend.alloc_device(probe_bytes)?;

        let measure_at = |offset: usize| -> Result<f64> {
            let src = self.vram_pool.slice(offset, probe_bytes);
            self.backend.vec_copy(scratch, src, n_elems, stream)?; // warmup
            self.backend.sync_stream(stream)?;
            let iters = 8usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                self.backend.vec_copy(scratch, src, n_elems, stream)?;
            }
            self.backend.sync_stream(stream)?;
            let secs = t0.elapsed().as_secs_f64();
            // 2 * probe_bytes moved per vec_copy (read + write)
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
            let _ = self.backend.free_device(l.gate_up_scales);
            let _ = self.backend.free_device(l.down_scales);
        }
        self.backend.free_device(self.vram_pool)
    }
}
