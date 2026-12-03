//! Pure-Rust operating profiles, hardware capacity planning (DXGI VRAM + host RAM),
//! and Day/Night model alias routing shared across CLI, HTTP server, WebUI, and native GUIs.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Set to `true` once Milestone L (`K2V1` two-tier KV cache) lands.
pub const K2V1_COMPILED: bool = false;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckpointKind {
    Gguf,
    Fitq,
    NativeDir,
}

impl CheckpointKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Gguf => "gguf",
            Self::Fitq => "fitq",
            Self::NativeDir => "native_dir",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum KvMode {
    Fp8,
    K8v4,
    AutoK2v1 { exact_tail_tokens: usize },
    K2v1,
}

impl KvMode {
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fp8" | "k8v8" => Some(Self::Fp8),
            "k8v4" | "v4" => Some(Self::K8v4),
            "auto" | "auto_k2v1" => Some(Self::AutoK2v1 { exact_tail_tokens: 49_152 }),
            "k2v1" | "kvq" => Some(Self::K2v1),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Fp8 => "fp8",
            Self::K8v4 => "k8v4",
            Self::AutoK2v1 { .. } => "auto",
            Self::K2v1 => "k2v1",
        }
    }

    pub fn is_v_q4(&self) -> bool {
        !matches!(self, Self::Fp8)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", content = "threshold", rename_all = "snake_case")]
pub enum ExpertMode {
    Auto,
    Resident,
    TideExact,
    TideThreshold(f32),
}

impl ExpertMode {
    pub fn parse_str(raw: &str, threshold: Option<f32>) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "resident" => Some(Self::Resident),
            "tide_exact" | "exact" => Some(Self::TideExact),
            "tide_threshold" | "threshold" => Some(Self::TideThreshold(threshold.unwrap_or(0.25).clamp(0.0, 1.0))),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Resident => "resident",
            Self::TideExact => "tide_exact",
            Self::TideThreshold(_) => "tide_threshold",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngineProfile {
    pub id: String,
    pub label: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub model_path: Option<PathBuf>,
    #[serde(default)]
    pub dflash2_dir: Option<PathBuf>,
    pub max_ctx: usize,
    pub kv_mode: KvMode,
    pub expert_mode: ExpertMode,
    pub spec: bool,
    pub reasoning_effort: String,
    #[serde(default = "default_desktop_reserve_mib")]
    pub desktop_reserve_mib: usize,
    #[serde(default = "default_lanes")]
    pub lanes: usize,
}

fn default_desktop_reserve_mib() -> usize {
    1024
}

fn default_lanes() -> usize {
    1
}

impl EngineProfile {
    /// True when switching to `target` only updates runtime metadata (`reasoning_effort`,
    /// smaller `max_ctx` within the active pool, profile label) with identical GPU weights/KV.
    pub fn can_hot_swap_metadata(&self, target: &Self) -> bool {
        let is_file = self.model_path.as_ref().is_some_and(|p| !p.is_dir());
        let experts_match = self.expert_mode == target.expert_mode
            || (is_file
                && matches!(self.expert_mode, ExpertMode::Auto | ExpertMode::Resident)
                && matches!(target.expert_mode, ExpertMode::Auto | ExpertMode::Resident));
        self.model_path == target.model_path
            && self.dflash2_dir == target.dflash2_dir
            && self.kv_mode == target.kv_mode
            && experts_match
            && self.spec == target.spec
            && self.lanes == target.lanes
            && target.max_ctx <= self.max_ctx
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemMemoryInfo {
    pub total_ram_gib: f64,
    pub avail_ram_gib: f64,
    pub dxgi_usage_gib: Option<f64>,
    pub dxgi_budget_gib: Option<f64>,
    pub dxgi_dedicated_gib: Option<f64>,
}

impl SystemMemoryInfo {
    pub fn probe() -> Self {
        let gib = (1u64 << 30) as f64;
        let (total_ram_gib, avail_ram_gib) = probe_host_ram_bytes()
            .map(|(t, a)| (t as f64 / gib, a as f64 / gib))
            .unwrap_or((32.0, 24.0));
        let (dxgi_usage_gib, dxgi_budget_gib, dxgi_dedicated_gib) = probe_dxgi_vram();
        Self {
            total_ram_gib,
            avail_ram_gib,
            dxgi_usage_gib,
            dxgi_budget_gib,
            dxgi_dedicated_gib,
        }
    }

    /// Resident VRAM headroom available on the GPU for FullTide (`budget - external_usage`),
    /// falling back to 15.5 GiB if DXGI is unavailable.
    pub fn safe_vram_budget_gib(&self, desktop_reserve_mib: usize) -> f64 {
        let reserve = desktop_reserve_mib as f64 / 1024.0;
        if let Some(budget) = self.dxgi_budget_gib {
            // Leave `reserve` headroom on top of what the OS already counts against this process
            // or non-process desktop apps.
            let used = self.dxgi_usage_gib.unwrap_or(0.0);
            (budget.max(used) - reserve.min(budget * 0.25)).max(1.0)
        } else {
            (15.5 - reserve).max(1.0)
        }
    }
}

#[cfg(windows)]
fn probe_host_ram_bytes() -> Option<(u64, u64)> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut ms = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut ms) };
    if ok != 0 && ms.ull_total_phys > 0 {
        Some((ms.ull_total_phys, ms.ull_avail_phys))
    } else {
        None
    }
}

#[cfg(not(windows))]
fn probe_host_ram_bytes() -> Option<(u64, u64)> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut total_kib = None;
    let mut avail_kib = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kib = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok());
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kib = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok());
        }
    }
    Some((total_kib? * 1024, avail_kib? * 1024))
}

#[cfg(windows)]
fn probe_dxgi_vram() -> (Option<f64>, Option<f64>, Option<f64>) {
    let gib = (1u64 << 30) as f64;
    let Some(adapter) = smalltide_backend_hip::wddm::Adapter::open_amd() else {
        return (None, None, None);
    };
    let Some(info) = adapter.local_info() else {
        return (None, None, Some(adapter.dedicated_bytes as f64 / gib));
    };
    let resident = match adapter.adapter_resident_bytes() {
        Some(all) => {
            let others = all.saturating_sub(info.current_usage);
            (adapter.dedicated_bytes as u64)
                .saturating_sub(others)
                .min(info.budget)
        }
        None => info.current_reservation.max(info.available_for_reservation),
    };
    (
        Some(info.current_usage as f64 / gib),
        Some(resident as f64 / gib),
        Some(adapter.dedicated_bytes as f64 / gib),
    )
}

#[cfg(not(windows))]
fn probe_dxgi_vram() -> (Option<f64>, Option<f64>, Option<f64>) {
    (None, None, None)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwarePlan {
    pub checkpoint_kind: CheckpointKind,
    pub resolved_kv: KvMode,
    pub resolved_experts: ExpertMode,
    pub resolved_max_ctx: usize,
    pub vram_weights_gib: f64,
    pub vram_kv_gib: f64,
    pub vram_drafter_gib: f64,
    pub vram_scratch_gib: f64,
    pub vram_total_gib: f64,
    pub vram_budget_gib: f64,
    pub ram_offload_gib: f64,
    pub ram_avail_gib: f64,
    pub will_spill_vram: bool,
    pub will_exceed_ram: bool,
    pub est_plain_tps: f64,
    pub est_spec_tps: f64,
    pub notes: Vec<String>,
}

impl HardwarePlan {
    #[allow(clippy::too_many_arguments)]
    pub fn estimate_from_sizes(
        kind: CheckpointKind,
        experts_gib: f64,
        dense_gib: f64,
        max_ctx: usize,
        kv_mode: KvMode,
        expert_mode: ExpertMode,
        spec: bool,
        lanes: usize,
        mem: &SystemMemoryInfo,
        k2v1_compiled: bool,
    ) -> Self {
        let gib = (1u64 << 30) as f64;
        let mut notes = Vec::new();
        let resolved_max_ctx = max_ctx.clamp(2048, 1_048_576);
        let lanes = lanes.max(1);

        let resolved_kv = match kv_mode {
            KvMode::AutoK2v1 { exact_tail_tokens } if !k2v1_compiled => {
                notes.push(format!(
                    "AutoK2v1 ({}K tail) pending Milestone L — resolving to k8v4 for now.",
                    exact_tail_tokens / 1024
                ));
                KvMode::K8v4
            }
            KvMode::K2v1 if !k2v1_compiled => {
                notes.push("K2V1 pending Milestone L — estimating using K2V1 target footprint; runtime uses k8v4 until Milestone L lands.".into());
                KvMode::K8v4
            }
            other => other,
        };

        let extra_lanes = lanes - 1;
        let lane_ctx = 8192usize.min(resolved_max_ctx).max(1024);
        let total_kv_tokens = resolved_max_ctx + extra_lanes * lane_ctx;
        let local_kv_gib = (40.0 * 1024.0 * 8.0 * 2.0 * 132.0 * lanes as f64) / gib;

        // Global KV bytes per token across 8 global layers:
        // fp8 = 16,640 B/tok, k8v4 = 13,568 B/tok, k2v1 = 3,072 B/tok + ~152.5 MiB fixed LRU/meta.
        let (vram_global_kv_gib, ram_kv_gib) = match resolved_kv {
            KvMode::Fp8 => ((total_kv_tokens as f64 * 16_640.0) / gib, 0.0),
            KvMode::K8v4 => ((total_kv_tokens as f64 * 13_568.0) / gib, 0.0),
            KvMode::K2v1 => {
                let code_gib = (total_kv_tokens as f64 * 3_072.0) / gib + 0.15;
                let host_gib = (total_kv_tokens as f64 * 13_568.0) / gib;
                (code_gib, host_gib)
            }
            KvMode::AutoK2v1 { exact_tail_tokens } => {
                if total_kv_tokens <= exact_tail_tokens {
                    ((total_kv_tokens as f64 * 13_568.0) / gib, 0.0)
                } else {
                    let tail_gib = (exact_tail_tokens as f64 * 13_568.0) / gib;
                    let coarse_tok = total_kv_tokens - exact_tail_tokens;
                    let code_gib = tail_gib + (coarse_tok as f64 * 3_072.0) / gib + 0.15;
                    let host_gib = (coarse_tok as f64 * 13_568.0) / gib;
                    (code_gib, host_gib)
                }
            }
        };

        let vram_kv_gib = local_kv_gib + vram_global_kv_gib;
        let vram_drafter_gib = if spec { 0.386 } else { 0.0 };
        let vram_scratch_gib = 0.25;

        let raw_budget = mem
            .dxgi_budget_gib
            .unwrap_or(15.5)
            .max(mem.dxgi_usage_gib.unwrap_or(0.0));
        // Reserve ~0.5 GiB for WDDM/OS margin when checking whether weights+KV fit resident.
        let vram_budget_gib = (raw_budget - 0.35).max(1.0);

        let total_if_resident = dense_gib + experts_gib + vram_kv_gib + vram_drafter_gib + vram_scratch_gib;
        let resolved_experts = match (kind, expert_mode) {
            (CheckpointKind::NativeDir, ExpertMode::Auto | ExpertMode::Resident) => {
                if matches!(expert_mode, ExpertMode::Resident) {
                    notes.push("Native 21 GB checkpoints require TideLM expert paging on 16 GB cards; using TideExact.".into());
                }
                ExpertMode::TideExact
            }
            (_, ExpertMode::Auto) => {
                if total_if_resident <= vram_budget_gib {
                    ExpertMode::Resident
                } else {
                    notes.push("Model + KV exceeds resident VRAM budget — TideLM expert offloading recommended.".into());
                    ExpertMode::TideExact
                }
            }
            (_, other) => other,
        };

        let (vram_weights_gib, ram_experts_gib) = match resolved_experts {
            ExpertMode::Resident => (dense_gib + experts_gib, 0.0),
            ExpertMode::TideExact | ExpertMode::TideThreshold(_) => {
                let non_expert = dense_gib + vram_kv_gib + vram_drafter_gib + vram_scratch_gib;
                let room_for_experts = (vram_budget_gib - non_expert).max(0.5).min(experts_gib);
                let offloaded = (experts_gib - room_for_experts).max(0.0);
                (dense_gib + room_for_experts, offloaded)
            }
            ExpertMode::Auto => unreachable!(),
        };

        let vram_total_gib = vram_weights_gib + vram_kv_gib + vram_drafter_gib + vram_scratch_gib;
        // All three loaders keep `embed_bf16_host` (~883 MiB = 0.86 GiB) in host RAM.
        let ram_offload_gib = ram_kv_gib + ram_experts_gib + 0.86;
        let will_spill_vram = vram_total_gib > vram_budget_gib + 0.05;
        let will_exceed_ram = ram_offload_gib > (mem.avail_ram_gib - 1.0).max(1.0);

        if will_spill_vram {
            notes.push(format!(
                "Estimated VRAM ({:.2} GiB) exceeds resident DXGI budget ({:.2} GiB) — WDDM spill likely.",
                vram_total_gib, vram_budget_gib
            ));
        }
        if will_exceed_ram {
            notes.push(format!(
                "Host RAM offload ({:.2} GiB) approaches available RAM ({:.2} GiB).",
                ram_offload_gib, mem.avail_ram_gib
            ));
        }

        // Amdahl speed estimate anchored to measured RX 9060 XT (275 GB/s effective GDDR6).
        let base_plain = match kind {
            CheckpointKind::Gguf if experts_gib < 8.0 => 65.3,  // UD-Q2_K_XL
            CheckpointKind::Gguf => 57.5,                       // GSQ-RCO IQ3_S
            CheckpointKind::Fitq => 38.9,                       // FITQ 2.89bpw A8
            CheckpointKind::NativeDir => 42.0,                  // TideLM NVFP4+MXFP8
        };
        let kv_bw_gb_per_step = match resolved_kv {
            KvMode::Fp8 => (resolved_max_ctx as f64 * 16_640.0) / 1e9,
            KvMode::K8v4 => (resolved_max_ctx as f64 * 13_568.0) / 1e9,
            KvMode::K2v1 | KvMode::AutoK2v1 { .. } => (resolved_max_ctx as f64 * 5_120.0) / 1e9,
        };
        let kv_penalty_ms = (kv_bw_gb_per_step / 275.0) * 1000.0 * 0.5;
        let tide_penalty = if ram_experts_gib > 0.25 {
            0.70_f64.max(1.0 - (ram_experts_gib / experts_gib.max(1.0)) * 0.75)
        } else {
            1.0
        };
        let spill_penalty = if will_spill_vram { 0.25 } else { 1.0 };

        let plain_ms = (1000.0 / (base_plain * tide_penalty)) + kv_penalty_ms;
        let est_plain_tps = ((1000.0 / plain_ms) * spill_penalty * 10.0).round() / 10.0;
        let spec_mult = match kind {
            CheckpointKind::Fitq => 1.42,
            CheckpointKind::NativeDir => 1.45,
            CheckpointKind::Gguf => 1.78,
        };
        let est_spec_tps = if spec {
            (est_plain_tps * spec_mult * 10.0).round() / 10.0
        } else {
            est_plain_tps
        };

        Self {
            checkpoint_kind: kind,
            resolved_kv,
            resolved_experts,
            resolved_max_ctx,
            vram_weights_gib: round2(vram_weights_gib),
            vram_kv_gib: round2(vram_kv_gib),
            vram_drafter_gib: round2(vram_drafter_gib),
            vram_scratch_gib: round2(vram_scratch_gib),
            vram_total_gib: round2(vram_total_gib),
            vram_budget_gib: round2(vram_budget_gib),
            ram_offload_gib: round2(ram_offload_gib),
            ram_avail_gib: round2(mem.avail_ram_gib),
            will_spill_vram,
            will_exceed_ram,
            est_plain_tps,
            est_spec_tps,
            notes,
        }
    }
}

#[inline]
fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileStore {
    pub active_id: String,
    pub profiles: BTreeMap<String, EngineProfile>,
}

impl ProfileStore {
    pub fn builtin_defaults() -> Self {
        let mut profiles = BTreeMap::new();
        profiles.insert(
            "daily".into(),
            EngineProfile {
                id: "daily".into(),
                label: "Daily Fast".into(),
                description: "Desktop-safe interactive coding (medium effort, 48K KV, DFlash 2).".into(),
                model_path: None,
                dflash2_dir: None,
                max_ctx: 49_152,
                kv_mode: KvMode::K8v4,
                expert_mode: ExpertMode::Auto,
                spec: true,
                reasoning_effort: "medium".into(),
                desktop_reserve_mib: 1536,
                lanes: 1,
            },
        );
        profiles.insert(
            "fast".into(),
            EngineProfile {
                id: "fast".into(),
                label: "Max Speed".into(),
                description: "Peak tok/s interactive mode (low effort, resident experts, DFlash 2).".into(),
                model_path: None,
                dflash2_dir: None,
                max_ctx: 65_536,
                kv_mode: KvMode::K8v4,
                expert_mode: ExpertMode::Resident,
                spec: true,
                reasoning_effort: "low".into(),
                desktop_reserve_mib: 1536,
                lanes: 1,
            },
        );
        profiles.insert(
            "night".into(),
            EngineProfile {
                id: "night".into(),
                label: "Night / Long Ctx".into(),
                description: "Autonomous night runs (high effort, 128K-500K Auto-K2V1, DFlash 2).".into(),
                model_path: None,
                dflash2_dir: None,
                max_ctx: 131_072,
                kv_mode: KvMode::AutoK2v1 { exact_tail_tokens: 49_152 },
                expert_mode: ExpertMode::Auto,
                spec: true,
                reasoning_effort: "high".into(),
                desktop_reserve_mib: 512,
                lanes: 1,
            },
        );
        profiles.insert(
            "native".into(),
            EngineProfile {
                id: "native".into(),
                label: "Native 21GB TideLM".into(),
                description: "Unquantized NVFP4+MXFP8 reference weights via TideLM expert paging.".into(),
                model_path: None,
                dflash2_dir: None,
                max_ctx: 65_536,
                kv_mode: KvMode::AutoK2v1 { exact_tail_tokens: 49_152 },
                expert_mode: ExpertMode::TideExact,
                spec: true,
                reasoning_effort: "high".into(),
                desktop_reserve_mib: 768,
                lanes: 1,
            },
        );
        Self {
            active_id: "daily".into(),
            profiles,
        }
    }

    pub fn default_store_path() -> PathBuf {
        if let Some(p) = std::env::var_os("SMALLTIDE_PROFILES") {
            let pb = PathBuf::from(p);
            if !pb.as_os_str().is_empty() {
                return pb;
            }
        }
        PathBuf::from("profiles.json")
    }

    pub fn load_or_default(path: &Path) -> Self {
        let mut base = Self::builtin_defaults();
        let Ok(raw) = std::fs::read_to_string(path) else {
            return base;
        };
        let Ok(disk) = serde_json::from_str::<Self>(&raw) else {
            eprintln!("[profiles] ignoring unreadable {}", path.display());
            return base;
        };
        for (id, prof) in disk.profiles {
            base.profiles.insert(id, prof);
        }
        if base.profiles.contains_key(&disk.active_id) {
            base.active_id = disk.active_id;
        }
        base
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| format!("serialize profiles: {e}"))?;
        std::fs::write(path, json)
            .map_err(|e| format!("write {}: {e}", path.display()))
    }

    pub fn active(&self) -> Option<&EngineProfile> {
        self.profiles
            .get(&self.active_id)
            .or_else(|| self.profiles.values().next())
    }

    pub fn active_mut(&mut self) -> Option<&mut EngineProfile> {
        let id = self.active_id.clone();
        self.profiles.get_mut(&id)
    }

    /// Resolves `"inkling-2-mini"` / `"default"` / `""` to the active profile,
    /// `"inkling-2-mini-<id>"` to profile `<id>`, or an exact profile `<id>`.
    pub fn resolve_model_alias(&self, requested_model: &str) -> Option<&EngineProfile> {
        let trimmed = requested_model.trim();
        if trimmed.is_empty()
            || trimmed.eq_ignore_ascii_case("inkling-2-mini")
            || trimmed.eq_ignore_ascii_case("default")
        {
            return self.active();
        }
        if let Some(id) = trimmed
            .strip_prefix("inkling-2-mini-")
            .or_else(|| trimmed.strip_prefix("inkling-2-mini:"))
        {
            return self.profiles.get(id);
        }
        self.profiles.get(trimmed)
    }

    /// Virtual model IDs exposed by `GET /v1/models`.
    pub fn virtual_model_ids(&self) -> Vec<(String, String)> {
        let mut out = Vec::with_capacity(self.profiles.len() + 1);
        out.push(("inkling-2-mini".into(), self.active_id.clone()));
        for id in self.profiles.keys() {
            out.push((format!("inkling-2-mini-{id}"), id.clone()));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_alias_maps_default_and_virtual_model_ids() {
        let mut store = ProfileStore::builtin_defaults();
        store.active_id = "night".into();
        assert_eq!(store.resolve_model_alias("inkling-2-mini").unwrap().id, "night");
        assert_eq!(store.resolve_model_alias("").unwrap().id, "night");
        assert_eq!(store.resolve_model_alias("inkling-2-mini-daily").unwrap().id, "daily");
        assert_eq!(store.resolve_model_alias("inkling-2-mini-native").unwrap().id, "native");
        assert_eq!(store.resolve_model_alias("fast").unwrap().id, "fast");
        assert!(store.resolve_model_alias("unknown-model").is_none());
    }

    #[test]
    fn hot_swap_metadata_true_only_when_weights_and_kv_match() {
        let mut a = ProfileStore::builtin_defaults().profiles["daily"].clone();
        a.model_path = Some("models/iq3s.gguf".into());
        let mut b = a.clone();
        b.reasoning_effort = "high".into();
        b.max_ctx = 32_768; // <= a.max_ctx (49_152)
        assert!(a.can_hot_swap_metadata(&b));
        b.max_ctx = 131_072; // grows KV arena -> requires reload
        assert!(!a.can_hot_swap_metadata(&b));
        let mut c = a.clone();
        c.spec = !a.spec;
        assert!(!a.can_hot_swap_metadata(&c));
    }

    #[test]
    fn hardware_plan_flags_spill_and_forces_tide_on_21gb_native() {
        let mem = SystemMemoryInfo {
            total_ram_gib: 31.77,
            avail_ram_gib: 22.0,
            dxgi_usage_gib: Some(1.60),
            dxgi_budget_gib: Some(13.80),
            dxgi_dedicated_gib: Some(15.92),
        };
        let plan_spill = HardwarePlan::estimate_from_sizes(
            CheckpointKind::Gguf,
            8.869,
            1.100,
            262_144,
            KvMode::K8v4,
            ExpertMode::Resident,
            true,
            1,
            &mem,
            false,
        );
        assert!(plan_spill.will_spill_vram);

        let plan_native = HardwarePlan::estimate_from_sizes(
            CheckpointKind::NativeDir,
            15.72,
            1.100,
            65_536,
            KvMode::K8v4,
            ExpertMode::Auto,
            true,
            1,
            &mem,
            false,
        );
        assert_eq!(plan_native.resolved_experts, ExpertMode::TideExact);
        assert!(!plan_native.will_spill_vram);
        assert!(plan_native.ram_offload_gib > 5.0);
    }

    #[test]
    fn hardware_plan_k2v1_projection_fits_500k_iq3s_in_16gb() {
        let mem = SystemMemoryInfo {
            total_ram_gib: 31.77,
            avail_ram_gib: 24.0,
            dxgi_usage_gib: Some(1.50),
            dxgi_budget_gib: Some(13.80),
            dxgi_dedicated_gib: Some(15.92),
        };
        let plan = HardwarePlan::estimate_from_sizes(
            CheckpointKind::Gguf,
            8.869,
            1.100,
            524_288,
            KvMode::AutoK2v1 { exact_tail_tokens: 49_152 },
            ExpertMode::Resident,
            true,
            1,
            &mem,
            true,
        );
        assert!(!plan.will_spill_vram);
        assert!(!plan.will_exceed_ram);
        assert!(plan.vram_total_gib < 13.5);
        assert!(plan.ram_offload_gib > 5.0 && plan.ram_offload_gib < 10.0);
    }

    #[test]
    fn profile_store_roundtrip_json() {
        let dir = std::env::temp_dir().join("fulltide_profile_store_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("profiles.json");

        let mut store = ProfileStore::builtin_defaults();
        store.active_id = "night".into();
        store.profiles.get_mut("night").unwrap().model_path = Some(PathBuf::from("models/test.gguf"));
        store.save(&path).unwrap();

        let loaded = ProfileStore::load_or_default(&path);
        assert_eq!(loaded.active_id, "night");
        assert_eq!(
            loaded.profiles["night"].model_path.as_deref(),
            Some(Path::new("models/test.gguf"))
        );
        assert!(loaded.profiles.contains_key("daily"));
        assert!(loaded.profiles.contains_key("native"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn system_memory_probe_returns_nonzero_ram() {
        let mem = SystemMemoryInfo::probe();
        assert!(mem.total_ram_gib > 1.0);
        assert!(mem.avail_ram_gib > 0.1);
    }
}
