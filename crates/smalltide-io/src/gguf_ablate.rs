//! GGUF v3 control-vector loader and auto-discovery for runtime refusal-direction ablation.

use crate::gguf::Gguf;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// Host-side dual-direction refusal bank (`[n_visits][2][hidden_size]`, F32).
#[derive(Debug, Clone)]
pub struct AblationBankHost {
    pub path: PathBuf,
    pub name: String,
    pub fitted_on: String,
    pub scope: String,
    pub site: String,
    pub scale: f32,
    pub hidden_size: usize,
    pub n_dirs: usize,
    pub n_visits: usize,
    /// Flat row-major `[n_visits][2][hidden_size]` (if `n_dirs == 1`, slot 1 is zero-padded).
    pub directions: Vec<f32>,
    pub active_visits: Vec<bool>,
    pub n_steered: usize,
}

impl AblationBankHost {
    /// Loads and validates a `controlvector` GGUF bank targeting `expected_hidden` and `expected_visits`.
    pub fn load(path: &Path, expected_hidden: usize, expected_visits: usize) -> Result<Self, String> {
        let gguf = Gguf::open(path)
            .map_err(|e| format!("open ablation GGUF '{}': {e}", path.display()))?;

        let arch = gguf.meta_str("general.architecture").unwrap_or("");
        if arch != "controlvector" {
            return Err(format!(
                "ablation GGUF '{}' has general.architecture={arch:?}, expected \"controlvector\"",
                path.display()
            ));
        }

        let scope = gguf.meta_str("maya.ablate.scope").unwrap_or("visit").to_string();
        if scope != "visit" {
            return Err(format!(
                "ablation GGUF '{}' has unsupported maya.ablate.scope={scope:?} (expected \"visit\")",
                path.display()
            ));
        }

        let site = gguf.meta_str("maya.ablate.site").unwrap_or("stream_moe").to_string();
        if site != "stream_moe" {
            return Err(format!(
                "ablation GGUF '{}' has unsupported maya.ablate.site={site:?} (expected \"stream_moe\")",
                path.display()
            ));
        }

        let scale = gguf.meta_f64("maya.ablate.scale").unwrap_or(1.0) as f32;
        if !scale.is_finite() {
            return Err(format!("ablation GGUF '{}' has non-finite scale", path.display()));
        }

        let name = gguf
            .meta_str("general.name")
            .unwrap_or("controlvector")
            .to_string();
        let fitted_on = gguf
            .meta_str("maya.ablate.fitted_on")
            .unwrap_or("unknown")
            .to_string();

        let tensor = gguf
            .tensors
            .iter()
            .find(|t| t.name == "directions")
            .ok_or_else(|| format!("ablation GGUF '{}' is missing 'directions' tensor", path.display()))?;

        if tensor.ggml_type != 0 {
            return Err(format!(
                "ablation GGUF '{}' tensor 'directions' has ggml_type={}, expected 0 (F32)",
                path.display(),
                tensor.ggml_type
            ));
        }

        if tensor.dims.len() != 3
            || tensor.dims[0] != expected_hidden as u64
            || !(tensor.dims[1] == 1 || tensor.dims[1] == 2)
            || tensor.dims[2] != expected_visits as u64
        {
            return Err(format!(
                "ablation GGUF '{}' tensor 'directions' has dims {:?}, expected [{expected_hidden}, 1|2, {expected_visits}]",
                path.display(),
                tensor.dims
            ));
        }

        let n_dirs = tensor.dims[1] as usize;
        let expected_bytes = tensor.ne as usize * 4;
        let mut raw = vec![0u8; expected_bytes];
        let mut f = File::open(path)
            .map_err(|e| format!("open ablation GGUF '{}' payload: {e}", path.display()))?;
        f.seek(SeekFrom::Start(gguf.data_start + tensor.offset))
            .map_err(|e| format!("seek ablation GGUF '{}': {e}", path.display()))?;
        f.read_exact(&mut raw)
            .map_err(|e| format!("read ablation GGUF '{}': {e}", path.display()))?;

        let mut directions = vec![0.0f32; expected_visits * 2 * expected_hidden];
        for v in 0..expected_visits {
            for d in 0..n_dirs {
                let src_base = (v * n_dirs + d) * expected_hidden;
                let dst_base = (v * 2 + d) * expected_hidden;
                for i in 0..expected_hidden {
                    let b = (src_base + i) * 4;
                    directions[dst_base + i] =
                        f32::from_le_bytes([raw[b], raw[b + 1], raw[b + 2], raw[b + 3]]);
                }
            }
        }

        let mut active_visits = Vec::with_capacity(expected_visits);
        for v in 0..expected_visits {
            let v0 = &directions[(v * 2) * expected_hidden..(v * 2 + 1) * expected_hidden];
            let v1 = &directions[(v * 2 + 1) * expected_hidden..(v * 2 + 2) * expected_hidden];
            let norm_sq0: f32 = v0.iter().map(|x| x * x).sum();
            let norm_sq1: f32 = v1.iter().map(|x| x * x).sum();
            active_visits.push(norm_sq0 > 1e-12 || norm_sq1 > 1e-12);
        }
        let n_steered = active_visits.iter().filter(|&&b| b).count();

        Ok(Self {
            path: path.to_path_buf(),
            name,
            fitted_on,
            scope,
            site,
            scale,
            hidden_size: expected_hidden,
            n_dirs,
            n_visits: expected_visits,
            directions,
            active_visits,
            n_steered,
        })
    }
}

/// Returns true if `path` looks like a `*-refusal-direction.gguf` control-vector file.
pub fn is_refusal_direction_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.to_ascii_lowercase().ends_with("-refusal-direction.gguf"))
}

/// Resolves the matching refusal-direction GGUF from an explicit override or sibling paths.
pub fn find_matching_ablation_gguf(model_gguf: &Path, explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return p.is_file().then(|| p.to_path_buf());
    }
    let stem = model_gguf.file_stem()?.to_str()?;
    let fname = format!("{stem}-refusal-direction.gguf");
    let candidates = [
        model_gguf.parent().map(|d| d.join("refusal-directions").join(&fname)),
        model_gguf.parent().map(|d| d.join(&fname)),
        Some(PathBuf::from("models").join("refusal-directions").join(&fname)),
    ];
    candidates
        .into_iter()
        .flatten()
        .find(|p| p.is_file())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_test_gguf(
        path: &Path,
        arch: &str,
        ggml_type: u32,
        dims: [u64; 3],
        scale: f32,
        vals: &[f32],
    ) {
        let mut buf = Vec::new();
        let push_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        let push_kv_str = |b: &mut Vec<u8>, k: &str, v: &str| {
            push_str(b, k);
            b.extend_from_slice(&8u32.to_le_bytes());
            push_str(b, v);
        };

        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version
        buf.extend_from_slice(&1u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&5u64.to_le_bytes()); // meta_count

        push_kv_str(&mut buf, "general.architecture", arch);
        push_kv_str(&mut buf, "general.name", "Test refusal bank");
        push_kv_str(&mut buf, "maya.ablate.scope", "visit");
        push_kv_str(&mut buf, "maya.ablate.site", "stream_moe");
        push_str(&mut buf, "maya.ablate.scale");
        buf.extend_from_slice(&6u32.to_le_bytes()); // F32
        buf.extend_from_slice(&scale.to_le_bytes());

        // Tensor header: "directions"
        push_str(&mut buf, "directions");
        buf.extend_from_slice(&3u32.to_le_bytes());
        for d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&ggml_type.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        let aligned = (buf.len() + 31) / 32 * 32;
        buf.resize(aligned, 0);
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }

        let mut f = File::create(path).unwrap();
        f.write_all(&buf).unwrap();
    }

    #[test]
    fn loads_and_validates_controlvector_gguf() {
        let dir = std::env::temp_dir().join("smalltide_ablate_unit_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let hidden = 8usize;
        let visits = 4usize;
        let mut vals = vec![0.0f32; visits * 2 * hidden];
        // Active on visit 1 (dir 0) and visit 2 (dir 1)
        vals[(1 * 2 + 0) * hidden + 0] = 1.0;
        vals[(2 * 2 + 1) * hidden + 3] = -1.0;

        let ok_path = dir.join("ok.gguf");
        write_test_gguf(&ok_path, "controlvector", 0, [hidden as u64, 2, visits as u64], 1.25, &vals);
        let bank = AblationBankHost::load(&ok_path, hidden, visits).unwrap();
        assert_eq!(bank.scale, 1.25);
        assert_eq!(bank.n_steered, 2);
        assert_eq!(bank.active_visits, vec![false, true, true, false]);
        assert_eq!(bank.directions[(1 * 2) * hidden], 1.0);
        assert_eq!(bank.directions[(2 * 2 + 1) * hidden + 3], -1.0);

        // Wrong architecture rejected
        let bad_arch = dir.join("bad_arch.gguf");
        write_test_gguf(&bad_arch, "inkling2", 0, [hidden as u64, 2, visits as u64], 1.0, &vals);
        assert!(AblationBankHost::load(&bad_arch, hidden, visits).is_err());

        // Wrong ggml_type rejected
        let bad_type = dir.join("bad_type.gguf");
        write_test_gguf(&bad_type, "controlvector", 1, [hidden as u64, 2, visits as u64], 1.0, &vals);
        assert!(AblationBankHost::load(&bad_type, hidden, visits).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn matches_refusal_direction_files_and_filters_names() {
        assert!(is_refusal_direction_file(Path::new(
            "Inkling-2-Mini-GSQ-RCO-IQ3_S-refusal-direction.gguf"
        )));
        assert!(!is_refusal_direction_file(Path::new(
            "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
        )));

        let dir = std::env::temp_dir().join("smalltide_ablate_discover_test");
        let _ = std::fs::remove_dir_all(&dir);
        let ref_dir = dir.join("refusal-directions");
        std::fs::create_dir_all(&ref_dir).unwrap();

        let iq3s = dir.join("Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf");
        let ud = dir.join("Inkling-2-Mini-UD-Q2_K_XL.gguf");
        let bank = ref_dir.join("Inkling-2-Mini-GSQ-RCO-IQ3_S-refusal-direction.gguf");
        std::fs::write(&iq3s, b"stub").unwrap();
        std::fs::write(&ud, b"stub").unwrap();
        std::fs::write(&bank, b"stub").unwrap();

        assert_eq!(find_matching_ablation_gguf(&iq3s, None).as_deref(), Some(bank.as_path()));
        assert_eq!(find_matching_ablation_gguf(&ud, None), None);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
