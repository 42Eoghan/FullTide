//! Web UI static asset, filesystem browser/scanner, GGUF header inspector adapter,
//! hardware probe helper, and `.env` writer for FullTide.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

pub const PAGE: &str = include_str!("webui.html");

/// Opens a URL in the user's default browser without blocking the server thread.
pub fn open_browser(url: &str) {
    #[cfg(windows)]
    {
        let _ = std::process::Command::new("cmd")
            .args(["/c", "start", "", url])
            .spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open").arg(url).spawn();
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let _ = std::process::Command::new("xdg-open").arg(url).spawn();
    }
}

/// Decodes `%XX` UTF-8 percent-encoded query strings cleanly (preserving literal `+`).
pub fn url_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = &s[i + 1..i + 3];
            if let Ok(b) = u8::from_str_radix(hex, 16) {
                out.push(b);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub fn query_param(query: &str, key: &str) -> Option<String> {
    for kv in query.split('&') {
        if let Some((k, v)) = kv.split_once('=') {
            if k == key {
                return Some(url_decode(v));
            }
        }
    }
    None
}

#[derive(Debug, Clone, Serialize)]
pub struct HardwareInfo {
    pub available: bool,
    pub device_name: String,
    pub device_arch: String,
    pub kernel_arch: String,
    pub total_vram_gib: f64,
    pub free_vram_gib: f64,
    pub system_mem: crate::profiles::SystemMemoryInfo,
}

impl HardwareInfo {
    pub fn probe() -> Self {
        let gib = (1u64 << 30) as f64;
        let system_mem = crate::profiles::SystemMemoryInfo::probe();
        let Ok(rt) = smalltide_backend_hip::HipRuntime::load() else {
            return Self::unavailable(system_mem);
        };
        let Ok(dev) = rt.select_device() else {
            return Self::unavailable(system_mem);
        };
        match rt.probe_device(dev) {
            Ok(info) => Self {
                available: true,
                device_name: info.device_name,
                device_arch: info.device_arch.unwrap_or_else(|| info.kernel_arch.clone()),
                kernel_arch: info.kernel_arch,
                total_vram_gib: info.total_vram_bytes as f64 / gib,
                free_vram_gib: info.free_vram_bytes as f64 / gib,
                system_mem,
            },
            Err(_) => Self::unavailable(system_mem),
        }
    }

    fn unavailable(system_mem: crate::profiles::SystemMemoryInfo) -> Self {
        Self {
            available: false,
            device_name: "HIP GPU unavailable".into(),
            device_arch: String::new(),
            kernel_arch: String::new(),
            total_vram_gib: 0.0,
            free_vram_gib: 0.0,
            system_mem,
        }
    }
}

/// True when `dir` is a native `Inkling-2-Mini` safetensors/TideLM directory (`>= 8 GiB`
/// safetensors or `experts.stide` alongside `tokenizer.json`), never a `< 4 GiB` DFlash 2 dir.
pub fn is_native_model_dir(dir: &Path) -> bool {
    if !dir.is_dir() || !dir.join("tokenizer.json").is_file() {
        return false;
    }
    if dir.join("experts.stide").is_file() {
        return true;
    }
    const MIN_PRIMARY_ST_BYTES: u64 = 8 * 1024 * 1024 * 1024;
    for name in ["model-00001-of-00001.safetensors", "model.safetensors"] {
        if let Ok(meta) = std::fs::metadata(dir.join(name)) {
            if meta.is_file() && meta.len() >= MIN_PRIMARY_ST_BYTES {
                return true;
            }
        }
    }
    false
}

fn native_dir_total_bytes(dir: &Path) -> u64 {
    let mut total = 0u64;
    for name in [
        "experts.stide",
        "model-00001-of-00001.safetensors",
        "model.safetensors",
    ] {
        if let Ok(meta) = std::fs::metadata(dir.join(name)) {
            if meta.is_file() {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

fn is_gguf_file(p: &Path) -> bool {
    p.is_file()
        && p.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

fn is_fitq_file(p: &Path) -> bool {
    p.is_file()
        && p.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("fitq"))
}

fn is_checkpoint_file(p: &Path) -> bool {
    is_gguf_file(p) || is_fitq_file(p)
}

pub(crate) fn is_mmproj_file(p: &Path) -> bool {
    p.is_file()
        && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
            let low = n.to_ascii_lowercase();
            low.starts_with("mmproj") && low.ends_with(".gguf")
        })
}

pub(crate) fn find_sibling_mmproj(gguf_path: &Path) -> Option<PathBuf> {
    let dir = gguf_path.parent()?;
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| is_mmproj_file(p))
        .collect();
    found.sort();
    found.into_iter().next()
}

fn dflash2_safetensors_bytes(dir: &Path) -> Option<u64> {
    let st = dir.join("model.safetensors");
    if !st.is_file() {
        return None;
    }
    let meta = std::fs::metadata(&st).ok()?;
    // DFlash 2 is ~944 MB; guard against unrelated multi-GB model.safetensors checkpoints.
    if meta.len() > 0 && meta.len() < 4 * 1024 * 1024 * 1024 {
        Some(meta.len())
    } else {
        None
    }
}

fn fs_shortcuts() -> Vec<Value> {
    let mut out = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        out.push(json!({ "name": "Working Folder", "path": cwd.to_string_lossy() }));
        let models = cwd.join("models");
        if models.is_dir() {
            out.push(json!({ "name": "models/", "path": models.to_string_lossy() }));
        }
        if let Some(parent) = cwd.parent() {
            let p_models = parent.join("models");
            if p_models.is_dir() {
                out.push(json!({ "name": "../models/", "path": p_models.to_string_lossy() }));
            }
        }
    }
    out
}

/// Safely lists drives (when `path_arg` is empty on Windows) or directory entries
/// (subfolders + `.gguf` files + DFlash 2 folders containing `model.safetensors`).
pub fn list_fs(path_arg: Option<&str>) -> Result<Value, String> {
    let raw = path_arg.map(str::trim).unwrap_or("");
    let cwd = std::env::current_dir()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();
    let shortcuts = fs_shortcuts();

    if raw.is_empty() {
        #[cfg(windows)]
        {
            let mut entries = Vec::new();
            for letter in b'A'..=b'Z' {
                let drive = format!("{}:\\", letter as char);
                if Path::new(&drive).exists() {
                    entries.push(json!({
                        "name": drive,
                        "path": drive,
                        "kind": "drive",
                        "is_dflash2": false,
                        "size_bytes": 0u64,
                    }));
                }
            }
            return Ok(json!({
                "path": "",
                "parent": Value::Null,
                "cwd": cwd,
                "shortcuts": shortcuts,
                "entries": entries,
            }));
        }
        #[cfg(not(windows))]
        {
            return list_fs(Some("/"));
        }
    }

    let dir = PathBuf::from(raw);
    if !dir.is_dir() {
        return Err(format!("directory not found: '{}'", dir.display()));
    }
    let parent = match dir.parent() {
        Some(p) if !p.as_os_str().is_empty() => Value::String(p.to_string_lossy().into_owned()),
        _ => {
            #[cfg(windows)]
            {
                Value::String(String::new()) // Return to Windows drive selector
            }
            #[cfg(not(windows))]
            {
                Value::Null
            }
        }
    };

    let read_dir = std::fs::read_dir(&dir)
        .map_err(|e| format!("cannot list '{}': {e}", dir.display()))?;

    let mut dirs = Vec::new();
    let mut files = Vec::new();
    for item in read_dir.flatten() {
        let p = item.path();
        let name = item.file_name().to_string_lossy().into_owned();
        if let Ok(ft) = item.file_type() {
            if ft.is_dir() {
                let is_native = is_native_model_dir(&p);
                let df_size = if is_native { None } else { dflash2_safetensors_bytes(&p) };
                dirs.push((
                    name.to_ascii_lowercase(),
                    json!({
                        "name": name,
                        "path": p.to_string_lossy(),
                        "kind": "dir",
                        "is_native_dir": is_native,
                        "is_dflash2": df_size.is_some(),
                        "size_bytes": if is_native { native_dir_total_bytes(&p) } else { df_size.unwrap_or(0) },
                    }),
                ));
            } else if ft.is_file() && is_checkpoint_file(&p) {
                let sz = item.metadata().map(|m| m.len()).unwrap_or(0);
                files.push((
                    name.to_ascii_lowercase(),
                    json!({
                        "name": name,
                        "path": p.to_string_lossy(),
                        "kind": if is_fitq_file(&p) { "fitq" } else { "gguf" },
                        "is_dflash2": false,
                        "size_bytes": sz,
                    }),
                ));
            }
        }
    }

    dirs.sort_by(|a, b| a.0.cmp(&b.0));
    files.sort_by(|a, b| a.0.cmp(&b.0));

    let mut entries = Vec::with_capacity(dirs.len() + files.len());
    entries.extend(dirs.into_iter().map(|(_, v)| v));
    entries.extend(files.into_iter().map(|(_, v)| v));

    Ok(json!({
        "path": dir.to_string_lossy(),
        "parent": parent,
        "cwd": cwd,
        "shortcuts": shortcuts,
        "entries": entries,
    }))
}

fn scan_dir_recursive(
    dir: &Path,
    depth: usize,
    max_depth: usize,
    seen: &mut HashSet<PathBuf>,
    gguf_files: &mut Vec<(String, Value)>,
    native_dirs: &mut Vec<(String, Value)>,
    dflash2_dirs: &mut Vec<(String, Value)>,
) {
    if depth > max_depth || !dir.is_dir() {
        return;
    }
    let canon = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    if !seen.insert(canon) {
        return;
    }
    if is_native_model_dir(dir) {
        let name = dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| dir.to_string_lossy().into_owned());
        let low = name.to_ascii_lowercase();
        native_dirs.push((
            low,
            json!({
                "name": name,
                "path": dir.to_string_lossy(),
                "kind": "native_dir",
                "has_stide": dir.join("experts.stide").is_file(),
                "size_bytes": native_dir_total_bytes(dir),
            }),
        ));
    } else if let Some(sz) = dflash2_safetensors_bytes(dir) {
        let name = dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| dir.to_string_lossy().into_owned());
        let low = name.to_ascii_lowercase();
        if low.contains("dflash") || depth <= 2 {
            dflash2_dirs.push((
                low,
                json!({
                    "name": name,
                    "path": dir.to_string_lossy(),
                    "size_bytes": sz,
                }),
            ));
        }
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        let low = name.to_ascii_lowercase();
        if matches!(
            low.as_str(),
            ".git" | "target" | "node_modules" | "refs" | "artifacts" | "logs" | ".cargo" | "refusal-directions"
        ) {
            continue;
        }
        if let Ok(ft) = entry.file_type() {
            if ft.is_file()
                && is_checkpoint_file(&p)
                && !smalltide_io::gguf_ablate::is_refusal_direction_file(&p)
                && !is_mmproj_file(&p)
            {
                let sz = entry.metadata().map(|m| m.len()).unwrap_or(0);
                let kind = if is_fitq_file(&p) { "fitq" } else { "gguf" };
                gguf_files.push((
                    low,
                    json!({
                        "name": name,
                        "path": p.to_string_lossy(),
                        "kind": kind,
                        "size_bytes": sz,
                    }),
                ));
            } else if ft.is_dir() && depth < max_depth {
                scan_dir_recursive(&p, depth + 1, max_depth, seen, gguf_files, native_dirs, dflash2_dirs);
            }
        }
    }
}

/// Scans `./models`, `.` (cwd), and `../models` (if present) for `.gguf`, `.fitq`, native dirs, and DFlash 2 folders.
pub fn scan_models() -> Value {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut roots = vec![cwd.join("models"), cwd.clone()];
    if let Some(parent) = cwd.parent() {
        let pm = parent.join("models");
        if pm.is_dir() {
            roots.push(pm);
        }
    }
    let mut seen = HashSet::new();
    let mut gguf_files = Vec::new();
    let mut native_dirs = Vec::new();
    let mut dflash2_dirs = Vec::new();
    for root in roots {
        if root.is_dir() {
            scan_dir_recursive(&root, 0, 3, &mut seen, &mut gguf_files, &mut native_dirs, &mut dflash2_dirs);
        }
    }
    gguf_files.sort_by(|a, b| a.0.cmp(&b.0));
    native_dirs.sort_by(|a, b| a.0.cmp(&b.0));
    dflash2_dirs.sort_by(|a, b| a.0.cmp(&b.0));

    let mut models_combined: Vec<(String, Value)> = Vec::with_capacity(gguf_files.len() + native_dirs.len());
    models_combined.extend(gguf_files.iter().cloned());
    models_combined.extend(native_dirs.iter().cloned());
    models_combined.sort_by(|a, b| a.0.cmp(&b.0));

    let gguf_list: Vec<Value> = gguf_files.into_iter().map(|(_, v)| v).collect();
    let native_list: Vec<Value> = native_dirs.into_iter().map(|(_, v)| v).collect();
    let models_list: Vec<Value> = models_combined.into_iter().map(|(_, v)| v).collect();
    let dflash_list: Vec<Value> = dflash2_dirs.into_iter().map(|(_, v)| v).collect();

    json!({
        "cwd": cwd.to_string_lossy(),
        "gguf_files": gguf_list,
        "native_dirs": native_list,
        "models": models_list,
        "dflash2_dirs": dflash_list,
    })
}

/// GPU-supported MoE quant types in `smalltide-backend-hip` (`backend.rs`).
fn is_supported_w13_type(t: u32) -> bool {
    matches!(t, 16 | 17 | 18 | 19 | 21 | 22)
}

fn is_supported_w2_type(t: u32) -> bool {
    matches!(t, 20 | 39 | 40 | 42)
}

fn estimate_kv_vram_bytes(max_ctx: usize, kv_v_q4: bool, lanes: usize) -> usize {
    let page = smalltide_model_inkling2::kv_pager::PAGE_POS;
    let n_glob = smalltide_model_inkling2::kv_pager::NUM_GLOBAL_LAYERS;
    let global_head_bytes = if kv_v_q4 { (128 + 4) + (64 + 16) } else { 2 * (128 + 4) };
    let single_page_bytes = page * 8 * global_head_bytes;
    let extra_lanes = lanes.max(1) - 1;
    let lane_ctx = 8192usize.min(max_ctx).max(1024);
    let kv_tokens = max_ctx + extra_lanes * lane_ctx;
    let pages = n_glob * kv_tokens.div_ceil(page) + 256 * lanes.max(1);
    pages * single_page_bytes + lanes.max(1) * 4 * 1024 * 1024
}

fn build_presets_and_rec(dense_vram_est_bytes: u64, experts_bytes: u64) -> (Value, Vec<Value>, Value) {
    let dflash2_est_bytes: u64 = 395 * 1024 * 1024;
    let card_16gb_usable: u64 = (15.5 * 1024.0 * 1024.0 * 1024.0) as u64;

    let preset_specs = [
        ("128K k8v4 + DFlash2", 131_072usize, "k8v4", true),
        ("96K k8v4 + DFlash2", 98_304usize, "k8v4", true),
        ("64K k8v4 + DFlash2", 65_536usize, "k8v4", true),
        ("48K k8v4 + DFlash2", 49_152usize, "k8v4", true),
        ("32K k8v4 + DFlash2", 32_768usize, "k8v4", true),
        ("64K fp8 Plain T=1", 65_536usize, "fp8", false),
    ];

    let mut presets = Vec::with_capacity(preset_specs.len());
    let mut ctx_map = serde_json::Map::new();
    let gib = (1u64 << 30) as f64;
    for (label, ctx, kv_fmt, spec) in preset_specs {
        let kv_b = estimate_kv_vram_bytes(ctx, kv_fmt == "k8v4", 4) as u64;
        let df_b = if spec { dflash2_est_bytes } else { 0 };
        let total = dense_vram_est_bytes + experts_bytes + kv_b + df_b;
        let fits = total <= card_16gb_usable;
        let headroom = (16.0 * gib - total as f64) / gib;
        ctx_map.insert(label.to_string(), json!(total));
        presets.push(json!({
            "label": label,
            "max_ctx": ctx,
            "kv_fmt": kv_fmt,
            "spec": spec,
            "kv_vram_est_bytes": kv_b,
            "dflash2_est_bytes": df_b,
            "total_vram_est_bytes": total,
            "total_vram_est_gib": (total as f64 / gib * 100.0).round() / 100.0,
            "fits_16gb": fits,
            "headroom_gib": (headroom * 100.0).round() / 100.0,
        }));
    }

    let base_gib = (dense_vram_est_bytes + experts_bytes) as f64 / gib;
    let rec = if base_gib <= 9.5 {
        json!({
            "label": "128K k8v4 + DFlash2",
            "max_ctx": 131_072usize,
            "kv_fmt": "k8v4",
            "spec": true,
            "reason": "Compact expert footprint fits 128K k8v4 + DFlash 2 with generous headroom on 16 GB cards (RX 9060 XT / RX 9070 XT)."
        })
    } else if base_gib <= 11.4 {
        json!({
            "label": "64K k8v4 + DFlash2",
            "max_ctx": 65_536usize,
            "kv_fmt": "k8v4",
            "spec": true,
            "reason": "Recommended balanced 16 GB preset for higher-precision weights (~3.5 GiB headroom; 128K k8v4 also fits on headless GPUs)."
        })
    } else {
        json!({
            "label": "32K k8v4 + DFlash2",
            "max_ctx": 32_768usize,
            "kv_fmt": "k8v4",
            "spec": true,
            "reason": "Larger expert footprint — 32K k8v4 + DFlash 2 keeps KV compact to avoid WDDM spill on 16 GB."
        })
    };
    (Value::Object(ctx_map), presets, rec)
}

fn inspect_fitq_header_report(path: &Path) -> Result<Value, String> {
    use smalltide_io::fitq::{FitqFile, FitqKind};
    let fitq = FitqFile::open(path).map_err(|e| format!("failed to open FITQ: {e}"))?;
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_string_lossy().into_owned());

    let mut experts_bytes: u64 = 0;
    let mut n_gu = 0usize;
    let mut n_dn = 0usize;
    let mut codes = BTreeMap::<String, usize>::new();
    let mut has_vision = false;

    for (name, rec) in &fitq.tensors {
        if rec.role == "experts" {
            experts_bytes += rec.total_bytes();
            if name.ends_with(".gate_up") {
                n_gu += 1;
            } else if name.ends_with(".down") {
                n_dn += 1;
            }
            if let Some(c) = rec.code {
                *codes.entry(c.name().to_string()).or_insert(0) += 1;
            }
        } else if name.starts_with("model.visual.") {
            has_vision = true;
        }
    }
    let has_token_embd = fitq.tensors.contains_key("model.llm.embed.weight");
    let lm_head_type = match fitq.tensors.get("model.llm.unembed.weight") {
        Some(r) => match &r.kind {
            FitqKind::Plain8 => "FITQ_PLAIN8",
            FitqKind::Packed => r.code.map(|c| c.name()).unwrap_or("FITQ_PACKED"),
            FitqKind::Exact { dtype } => dtype.as_str(),
            _ => "other",
        },
        None => "none",
    };
    let has_lm_head = lm_head_type != "none";
    let mut unsupported_reasons = Vec::new();
    if !has_token_embd {
        unsupported_reasons.push("missing 'model.llm.embed.weight'".into());
    }
    if !has_lm_head {
        unsupported_reasons.push("missing 'model.llm.unembed.weight'".into());
    }
    if n_gu < 24 * 128 || n_dn < 24 * 128 {
        unsupported_reasons.push(format!("expected 3072 experts, found gu={n_gu}, down={n_dn}"));
    }
    let supported = unsupported_reasons.is_empty();
    let unsupported_reason = if supported { None } else { Some(unsupported_reasons.join("; ")) };

    let dense_vram_est_bytes: u64 = (1180 + 232) * 1024 * 1024;
    let (ctx_map, presets, rec) = build_presets_and_rec(dense_vram_est_bytes, experts_bytes);
    let code_labels: Vec<String> = codes.into_iter().map(|(k, v)| format!("{k}({v})")).collect();
    let ablate_gguf = smalltide_io::gguf_ablate::find_matching_ablation_gguf(path, None)
        .map(|p| p.to_string_lossy().into_owned());

    Ok(json!({
        "ok": true,
        "kind": "fitq",
        "file_name": file_name,
        "file_size_bytes": fitq.file_len,
        "tensor_count": fitq.tensors.len(),
        "arch": "inkling2_fitq",
        "supported": supported,
        "unsupported_reason": unsupported_reason,
        "unsupported_types": Vec::<String>::new(),
        "w13_types": code_labels,
        "w2_types": ["FITQ_A8"],
        "has_lm_head": has_lm_head,
        "lm_head_type": lm_head_type,
        "experts_bytes": experts_bytes,
        "dense_vram_est_bytes": dense_vram_est_bytes,
        "total_vram_est_bytes_at_ctx": ctx_map,
        "presets": presets,
        "recommended_preset": rec,
        "ablate_gguf": ablate_gguf,
        "mmproj_gguf": Value::Null,
        "has_vision": has_vision,
    }))
}

fn inspect_native_dir_report(dir: &Path) -> Result<Value, String> {
    if !dir.is_dir() {
        return Err(format!("Native model directory not found: '{}'", dir.display()));
    }
    let dir_name = dir
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| dir.to_string_lossy().into_owned());
    let has_tok = dir.join("tokenizer.json").is_file();
    let has_stide = dir.join("experts.stide").is_file();
    let primary_st = ["model-00001-of-00001.safetensors", "model.safetensors"]
        .iter()
        .map(|n| dir.join(n))
        .find(|p| p.is_file());
    let mut unsupported_reasons = Vec::<String>::new();
    if !has_tok {
        unsupported_reasons.push("missing 'tokenizer.json'".into());
    }
    if primary_st.is_none() {
        unsupported_reasons.push("missing 'model-00001-of-00001.safetensors'".into());
    }
    if !has_stide {
        unsupported_reasons.push("missing 'experts.stide' (run `fulltide pack ...` first)".into());
    }
    let supported = unsupported_reasons.is_empty();
    let unsupported_reason = if supported {
        None
    } else {
        Some(unsupported_reasons.join("; "))
    };
    let experts_bytes: u64 = 16_879_222_784; // ~15.72 GiB (NVFP4 layers 0..19 + MXFP8 layers 20..23)
    let dense_vram_est_bytes: u64 = 1_181_116_006; // ~1.10 GiB FP8 dense + runtime scratch
    let total_bytes = native_dir_total_bytes(dir);
    let rec = json!({
        "label": "64K k8v4 + DFlash2 (TideLM)",
        "max_ctx": 65_536usize,
        "kv_fmt": "k8v4",
        "spec": true,
        "reason": "Native 21 GB weights exceed 16 GB VRAM — TideLM automatically pins Loop Core in VRAM and streams Prelude/Coda misses from RAM.",
    });

    Ok(json!({
        "ok": true,
        "kind": "native_dir",
        "file_name": dir_name,
        "file_size_bytes": total_bytes,
        "tensor_count": 3072,
        "arch": "inkling2_native",
        "supported": supported,
        "unsupported_reason": unsupported_reason,
        "unsupported_types": Vec::<String>::new(),
        "w13_types": ["NVFP4", "MXFP8"],
        "w2_types": ["NVFP4", "MXFP8"],
        "has_lm_head": primary_st.is_some(),
        "lm_head_type": "FP8",
        "has_stide": has_stide,
        "experts_bytes": experts_bytes,
        "dense_vram_est_bytes": dense_vram_est_bytes,
        "total_vram_est_bytes_at_ctx": Value::Null,
        "presets": Vec::<Value>::new(),
        "recommended_preset": rec,
        "ablate_gguf": Value::Null,
        "mmproj_gguf": Value::Null,
        "has_vision": primary_st.is_some(),
    }))
}

/// Unified checkpoint inspector (`.gguf`, `.fitq`, or native `safetensors`/`.stide` directory).
pub fn inspect_checkpoint_report(path: &Path) -> Result<Value, String> {
    if path.is_dir() {
        return inspect_native_dir_report(path);
    }
    if is_fitq_file(path) {
        return inspect_fitq_header_report(path);
    }
    if !path.is_file() {
        return Err(format!("Checkpoint file or folder not found: '{}'", path.display()));
    }
    let gguf = smalltide_io::gguf::Gguf::open(path).map_err(|e| format!("failed to open GGUF: {e}"))?;
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_string_lossy().into_owned());
    let arch = gguf
        .meta_str("general.architecture")
        .unwrap_or("unknown")
        .to_string();

    let mut has_lm_head = false;
    let mut lm_head_type = String::from("none");
    let mut has_token_embd = false;
    let mut experts_bytes: u64 = 0;
    let mut w13_types_set = BTreeMap::<u32, &'static str>::new();
    let mut w2_types_set = BTreeMap::<u32, &'static str>::new();
    let mut unsupported_types = Vec::<String>::new();
    let mut unsupported_seen = HashSet::<String>::new();
    let mut n_w13_layers = 0usize;
    let mut n_w2_layers = 0usize;

    for t in &gguf.tensors {
        if t.name == "output.weight" {
            has_lm_head = true;
            lm_head_type = smalltide_io::gguf::ggml_type_name(t.ggml_type).to_string();
        } else if t.name == "token_embd.weight" {
            has_token_embd = true;
        } else if t.name.ends_with(".ffn_gate_up_exps.weight") {
            n_w13_layers += 1;
            experts_bytes += t.bytes;
            let name = smalltide_io::gguf::ggml_type_name(t.ggml_type);
            w13_types_set.insert(t.ggml_type, name);
            if !is_supported_w13_type(t.ggml_type) {
                let label = format!("w13:{name}({})", t.ggml_type);
                if unsupported_seen.insert(label.clone()) {
                    unsupported_types.push(label);
                }
            }
        } else if t.name.ends_with(".ffn_down_exps.weight") {
            n_w2_layers += 1;
            experts_bytes += t.bytes;
            let name = smalltide_io::gguf::ggml_type_name(t.ggml_type);
            w2_types_set.insert(t.ggml_type, name);
            if !is_supported_w2_type(t.ggml_type) {
                let label = format!("w2:{name}({})", t.ggml_type);
                if unsupported_seen.insert(label.clone()) {
                    unsupported_types.push(label);
                }
            }
        }
    }

    let arch_ok = matches!(arch.as_str(), "inkling2" | "inkling2_loop");
    let mut unsupported_reasons = Vec::new();
    if !arch_ok {
        unsupported_reasons.push(format!(
            "unsupported architecture '{arch}' (expected 'inkling2' or 'inkling2_loop')"
        ));
    }
    if !has_token_embd {
        unsupported_reasons.push("missing 'token_embd.weight'".into());
    }
    if !has_lm_head {
        unsupported_reasons.push("missing 'output.weight' (lm_head)".into());
    }
    if n_w13_layers < 24 || n_w2_layers < 24 {
        unsupported_reasons.push(format!(
            "expected 24 MoE expert layers, found w13={n_w13_layers}, w2={n_w2_layers}"
        ));
    }
    if !unsupported_types.is_empty() {
        unsupported_reasons.push(format!(
            "unsupported MoE GPU quant type(s): {}",
            unsupported_types.join(", ")
        ));
    }
    let supported = unsupported_reasons.is_empty();
    let unsupported_reason = if supported {
        None
    } else {
        Some(unsupported_reasons.join("; "))
    };

    // Dense VRAM estimate: ~0.91 GiB for FP8 dense + Q4_K lm_head (~1.05 GiB if non-Q4_K lm_head) + ~0.22 GiB runtime scratch.
    let dense_base: u64 = if lm_head_type == "Q4_K" {
        980 * 1024 * 1024
    } else {
        1180 * 1024 * 1024
    };
    let scratch_est: u64 = 220 * 1024 * 1024;
    let dense_vram_est_bytes = dense_base + scratch_est;
    let (ctx_map, presets, rec) = build_presets_and_rec(dense_vram_est_bytes, experts_bytes);

    let w13_types: Vec<&str> = w13_types_set.values().copied().collect();
    let w2_types: Vec<&str> = w2_types_set.values().copied().collect();
    let ablate_gguf = smalltide_io::gguf_ablate::find_matching_ablation_gguf(path, None)
        .map(|p| p.to_string_lossy().into_owned());
    let mmproj_gguf = find_sibling_mmproj(path).map(|p| p.to_string_lossy().into_owned());

    Ok(json!({
        "ok": true,
        "kind": "gguf",
        "file_name": file_name,
        "file_size_bytes": gguf.file_size,
        "tensor_count": gguf.tensors.len(),
        "arch": arch,
        "supported": supported,
        "unsupported_reason": unsupported_reason,
        "unsupported_types": unsupported_types,
        "w13_types": w13_types,
        "w2_types": w2_types,
        "has_lm_head": has_lm_head,
        "lm_head_type": lm_head_type,
        "experts_bytes": experts_bytes,
        "dense_vram_est_bytes": dense_vram_est_bytes,
        "total_vram_est_bytes_at_ctx": ctx_map,
        "presets": presets,
        "recommended_preset": rec,
        "ablate_gguf": ablate_gguf,
        "mmproj_gguf": mmproj_gguf,
    }))
}

/// Backward-compatible alias for `inspect_checkpoint_report`.
pub fn inspect_gguf_header_report(path: &Path) -> Result<Value, String> {
    inspect_checkpoint_report(path)
}

#[derive(Deserialize)]
pub struct SaveConfigReq {
    pub gguf_path: String,
    #[serde(default)]
    pub dflash2_dir: Option<String>,
    #[serde(default)]
    pub max_ctx: Option<usize>,
    #[serde(default)]
    pub kv_fmt: Option<String>,
    #[serde(default)]
    pub spec: Option<bool>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub host: Option<String>,
    #[serde(default)]
    pub port: Option<u16>,
}

fn sanitize_env_val(s: &str) -> String {
    s.replace(['\r', '\n'], "").trim().to_string()
}

pub fn save_dotenv_file(req: &SaveConfigReq) -> Result<PathBuf, String> {
    let gguf = sanitize_env_val(&req.gguf_path);
    if gguf.is_empty() {
        return Err("gguf_path cannot be empty".into());
    }
    let max_ctx = req.max_ctx.unwrap_or(65_536).clamp(2048, 262_144);
    let kv_fmt = match req.kv_fmt.as_deref().unwrap_or("k8v4") {
        "fp8" | "k8v8" => "fp8",
        _ => "k8v4",
    };
    let spec = req.spec.unwrap_or(true);
    let effort = req
        .reasoning_effort
        .as_deref()
        .map(sanitize_env_val)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "medium".into());
    let host = req
        .host
        .as_deref()
        .map(sanitize_env_val)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "127.0.0.1".into());
    let port = req.port.unwrap_or(8890);

    let mut out = String::new();
    out.push_str("# FullTide configuration (generated by Web UI)\n");
    let cp = Path::new(&gguf);
    if is_native_model_dir(cp) || cp.is_dir() {
        out.push_str(&format!("SMALLTIDE_MODEL_DIR={gguf}\n"));
        out.push_str("SMALLTIDE_POOL_BUDGET=resident\n");
    } else if crate::settings::Settings::is_fitq_path(cp) {
        out.push_str(&format!("SMALLTIDE_FITQ={gguf}\n"));
    } else {
        out.push_str(&format!("SMALLTIDE_GGUF={gguf}\n"));
    }
    if let Some(df) = req.dflash2_dir.as_deref().map(sanitize_env_val).filter(|s| !s.is_empty()) {
        out.push_str(&format!("SMALLTIDE_DFLASH2_DIR={df}\n"));
    }
    out.push_str(&format!("SMALLTIDE_MAX_CTX={max_ctx}\n"));
    out.push_str(&format!("SMALLTIDE_KV_TOKENS={}\n", max_ctx + 3 * 8192));
    out.push_str(&format!("SMALLTIDE_MAX_TOKENS={max_ctx}\n"));
    out.push_str(&format!("SMALLTIDE_PREFIX_TOKENS={max_ctx}\n"));
    out.push_str(&format!("SMALLTIDE_KV_FMT={kv_fmt}\n"));
    out.push_str(&format!("SMALLTIDE_SPEC={}\n", if spec { 1 } else { 0 }));
    if spec {
        out.push_str("SMALLTIDE_DRAFTER=dflash2\n");
    }
    out.push_str(&format!("SMALLTIDE_REASONING_EFFORT={effort}\n"));
    out.push_str(&format!("SMALLTIDE_HOST={host}\n"));
    out.push_str(&format!("SMALLTIDE_PORT={port}\n"));

    let path = PathBuf::from(".env");
    std::fs::write(&path, out).map_err(|e| format!("failed to write {}: {e}", path.display()))?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::{list_fs, query_param, url_decode};

    #[test]
    fn decodes_percent_encoded_paths_preserving_plus() {
        assert_eq!(
            url_decode("C%3A%5CMy%20Models%2Bv2%5CInkling.gguf"),
            r"C:\My Models+v2\Inkling.gguf"
        );
        assert_eq!(
            query_param("foo=1&path=D%3A%5Cwith%20spaces", "path").as_deref(),
            Some(r"D:\with spaces")
        );
        assert_eq!(query_param("a=1", "path"), None);
    }

    #[test]
    fn lists_folders_dflash2_and_gguf_sorted_in_spaced_dir() {
        let base = std::env::temp_dir().join("fulltide webui fs test");
        let _ = std::fs::remove_dir_all(&base);
        let df = base.join("Inkling-2-Mini-DFlash2");
        let other = base.join("alpha folder");
        std::fs::create_dir_all(&df).unwrap();
        std::fs::create_dir_all(&other).unwrap();
        std::fs::write(df.join("model.safetensors"), b"stub").unwrap();
        std::fs::write(base.join("z_model.gguf"), b"gguf").unwrap();
        std::fs::write(base.join("a_model.GGUF"), b"gguf").unwrap();
        std::fs::write(base.join("ignore.txt"), b"txt").unwrap();

        let res = list_fs(Some(&base.to_string_lossy())).unwrap();
        let entries = res["entries"].as_array().unwrap();
        assert_eq!(entries.len(), 4);
        assert_eq!(entries[0]["name"], "alpha folder");
        assert_eq!(entries[0]["is_dflash2"], false);
        assert_eq!(entries[1]["name"], "Inkling-2-Mini-DFlash2");
        assert_eq!(entries[1]["is_dflash2"], true);
        assert_eq!(entries[2]["name"], "a_model.GGUF");
        assert_eq!(entries[2]["kind"], "gguf");
        assert_eq!(entries[3]["name"], "z_model.gguf");

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn scan_ignores_mmproj_gguf_and_finds_sibling() {
        use std::collections::HashSet;
        let base = std::env::temp_dir().join("fulltide_webui_mmproj_test");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let llm = base.join("Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf");
        let mm = base.join("mmproj-Inkling-2-Mini-BF16.gguf");
        std::fs::write(&llm, b"gguf").unwrap();
        std::fs::write(&mm, b"gguf").unwrap();

        assert!(super::is_mmproj_file(&mm));
        assert!(!super::is_mmproj_file(&llm));
        assert_eq!(super::find_sibling_mmproj(&llm).as_deref(), Some(mm.as_path()));

        let mut seen = HashSet::new();
        let mut ggufs = Vec::new();
        let mut native = Vec::new();
        let mut dflash = Vec::new();
        super::scan_dir_recursive(&base, 0, 2, &mut seen, &mut ggufs, &mut native, &mut dflash);
        assert_eq!(ggufs.len(), 1);
        assert_eq!(ggufs[0].1["name"], "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf");

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn scan_includes_fitq_and_ignores_fitq_part() {
        use std::collections::HashSet;
        let base = std::env::temp_dir().join("fulltide_webui_fitq_test");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let fq = base.join("Inkling-2-Mini-FITQ-2.89bpw.fitq");
        let part = base.join("Inkling-2-Mini-FITQ-2.89bpw.fitq.part");
        std::fs::write(&fq, b"fitq").unwrap();
        std::fs::write(&part, b"partial").unwrap();

        assert!(super::is_fitq_file(&fq));
        assert!(!super::is_fitq_file(&part));

        let mut seen = HashSet::new();
        let mut ggufs = Vec::new();
        let mut native = Vec::new();
        let mut dflash = Vec::new();
        super::scan_dir_recursive(&base, 0, 2, &mut seen, &mut ggufs, &mut native, &mut dflash);
        assert_eq!(ggufs.len(), 1);
        assert_eq!(ggufs[0].1["name"], "Inkling-2-Mini-FITQ-2.89bpw.fitq");

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn scan_classifies_native_dir_and_excludes_dflash2() {
        use std::collections::HashSet;
        let base = std::env::temp_dir().join("fulltide_webui_native_test");
        let _ = std::fs::remove_dir_all(&base);
        let native_dir = base.join("Inkling-2-Mini-Native");
        let dflash_dir = base.join("Inkling-2-Mini-DFlash2");
        std::fs::create_dir_all(&native_dir).unwrap();
        std::fs::create_dir_all(&dflash_dir).unwrap();

        std::fs::write(native_dir.join("tokenizer.json"), b"{}").unwrap();
        std::fs::write(native_dir.join("experts.stide"), b"stide").unwrap();
        std::fs::write(native_dir.join("model-00001-of-00001.safetensors"), b"st").unwrap();

        // DFlash 2 also has model.safetensors (< 4 GiB) + optional tokenizer, must not be native_dir
        std::fs::write(dflash_dir.join("model.safetensors"), b"df2").unwrap();
        std::fs::write(dflash_dir.join("tokenizer.json"), b"{}").unwrap();

        assert!(super::is_native_model_dir(&native_dir));
        assert!(!super::is_native_model_dir(&dflash_dir));

        let mut seen = HashSet::new();
        let mut ggufs = Vec::new();
        let mut natives = Vec::new();
        let mut dflash = Vec::new();
        super::scan_dir_recursive(&base, 0, 2, &mut seen, &mut ggufs, &mut natives, &mut dflash);
        assert_eq!(natives.len(), 1);
        assert_eq!(natives[0].1["name"], "Inkling-2-Mini-Native");
        assert_eq!(natives[0].1["has_stide"], true);
        assert_eq!(dflash.len(), 1);
        assert_eq!(dflash[0].1["name"], "Inkling-2-Mini-DFlash2");

        let rep_ok = super::inspect_checkpoint_report(&native_dir).unwrap();
        assert_eq!(rep_ok["kind"], "native_dir");
        assert_eq!(rep_ok["supported"], true);

        std::fs::remove_file(native_dir.join("experts.stide")).unwrap();
        let rep_no_stide = super::inspect_checkpoint_report(&native_dir).unwrap();
        assert_eq!(rep_no_stide["kind"], "native_dir");
        assert_eq!(rep_no_stide["supported"], false);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn webui_html_contains_profile_and_planner_controls() {
        for needle in [
            "id=\"hdr-profile-select\"",
            "id=\"mode-cards\"",
            "id=\"vram-bar\"",
            "id=\"ram-bar\"",
            "/api/plan",
            "/api/profile/activate",
        ] {
            assert!(
                super::PAGE.contains(needle),
                "webui.html missing required control/endpoint marker: {needle}"
            );
        }
    }
}
