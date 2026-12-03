//! OpenAI-Compatible HTTP/1.1 + SSE Server for SmallTide (`smalltide-cli serve`).
//!
//! Serves model **`inkling-2-mini`** on port **`8000`** (configurable via `--port`):
//! - `GET  /v1/models`           OpenAI model listing (`inkling-2-mini`)
//! - `POST /v1/completions`      OpenAI legacy Completion API (streaming SSE + non-streaming)
//! - `POST /v1/chat/completions` OpenAI Chat Completion API (streaming SSE + non-streaming,
//!                               exact Inkling-2-Mini chat template + `reasoning_content` split)
//! - `GET  /v1/tide/stats`       Live TideLM telemetry (hit rates, Stage 1/2 stats, VRAM, tok/s)
//! - `POST /v1/tide/config`      Live rescue knob tuning (`rescue_mode`, `rescue_threshold`)
//! - `GET  /health`              Health check

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use smalltide_backend_hip::HipBackend;
use smalltide_core::{ComputeBackend, RescuePolicy};
use smalltide_io::tokenizer::BpeTokenizer;
use crate::chat_format::{self, AnswerEvent, AnswerParser, OJson, StopMatcher};
use crate::prefix_cache::{PrefixCache, PrefixPlan};
use smalltide_io::tokenizer::Utf8Stream;
use smalltide_model_inkling2::engine::{Inkling2Engine, SamplingParams, SeqSnapshot};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, RwLock};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const SERVED_MODEL_NAME: &str = "inkling-2-mini";

/// Adapter for `@expert-map`'s `smalltide_model_inkling2::engine::mark_expert_map_polled()`.
/// After merging `#expert-map`, swap this body to:
/// `smalltide_model_inkling2::engine::mark_expert_map_polled();`
#[inline]
fn notify_expert_map_polled() {
    smalltide_model_inkling2::engine::mark_expert_map_polled();
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelInfo {
    pub source: String,
    pub gguf_path: Option<String>,
    pub checkpoint_path: Option<String>,
    pub active_profile: String,
    pub expert_mode: String,
    pub dflash2_dir: Option<String>,
    pub max_ctx: usize,
    pub kv_fmt: String,
    pub spec: bool,
    pub drafter: Option<String>,
    pub lm_head: String,
    pub experts_resident: usize,
    pub kv_vram_gib: f64,
    pub vram_free_gib: Option<f64>,
    pub vram_total_gib: Option<f64>,
    pub load_secs: f64,
    pub reasoning_effort: String,
    pub ablate_available: bool,
    pub ablate_enabled: bool,
    pub ablate_fitted_on: Option<String>,
    pub ablate_scale: Option<f32>,
    pub ablate_n_steered: Option<usize>,
    pub ablate_path: Option<String>,
    /// Image input available (a vision tower is loaded: safetensors, or the GGUF's mmproj).
    pub vision: bool,
    /// The mmproj GGUF the vision tower is read from (GGUF checkpoints).
    pub mmproj_path: Option<String>,
}

#[derive(Debug, Clone)]
pub enum ServerLifecycle {
    Standby,
    Loading {
        gguf_path: String,
        dflash2_dir: Option<String>,
        max_ctx: usize,
        kv_fmt: String,
        spec: bool,
    },
    Ready {
        model_info: ModelInfo,
    },
    Error(String),
}

pub struct SharedServerState {
    pub lifecycle: Mutex<ServerLifecycle>,
    pub hardware: Mutex<crate::webui::HardwareInfo>,
    pub reasoning_effort: RwLock<Option<String>>,
    pub profiles: Mutex<crate::profiles::ProfileStore>,
    pub profiles_path: PathBuf,
    pub loaded_profile: Mutex<Option<crate::profiles::EngineProfile>>,
    pub in_flight: (Mutex<usize>, std::sync::Condvar),
    pub profile_switch_lock: Mutex<()>,
    pub host: String,
    pub port: u16,
}

struct InFlightGuard<'a> {
    shared: &'a SharedServerState,
}

impl<'a> InFlightGuard<'a> {
    fn enter(shared: &'a SharedServerState) -> Self {
        let mut g = shared.in_flight.0.lock().unwrap();
        *g += 1;
        Self { shared }
    }
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        let mut g = self.shared.in_flight.0.lock().unwrap();
        *g = g.saturating_sub(1);
        if *g == 0 {
            self.shared.in_flight.1.notify_all();
        }
    }
}

impl SharedServerState {
    fn status_json(&self) -> Value {
        let lc = self.lifecycle.lock().unwrap().clone();
        let hw = self.hardware.lock().unwrap().clone();
        let active_profile = self.profiles.lock().unwrap().active_id.clone();
        let (state, loading, ready, error) = match lc {
            ServerLifecycle::Standby => ("standby", Value::Null, Value::Null, Value::Null),
            ServerLifecycle::Loading {
                gguf_path,
                dflash2_dir,
                max_ctx,
                kv_fmt,
                spec,
            } => (
                "loading",
                json!({
                    "gguf_path": gguf_path,
                    "dflash2_dir": dflash2_dir,
                    "max_ctx": max_ctx,
                    "kv_fmt": kv_fmt,
                    "spec": spec,
                }),
                Value::Null,
                Value::Null,
            ),
            ServerLifecycle::Ready { model_info } => (
                "ready",
                Value::Null,
                serde_json::to_value(model_info).unwrap_or(Value::Null),
                Value::Null,
            ),
            ServerLifecycle::Error(msg) => ("error", Value::Null, Value::Null, Value::String(msg)),
        };
        json!({
            "state": state,
            "model": SERVED_MODEL_NAME,
            "active_profile": active_profile,
            "loading": loading,
            "ready": ready,
            "error": error,
            "server": {
                "host": self.host,
                "port": self.port,
                "version": env!("CARGO_PKG_VERSION"),
            },
            "hardware": hw,
        })
    }
}

const TOK_MESSAGE_USER: u32 = 200_000;
const TOK_EOS: u32 = 200_006;
const TOK_EOT: u32 = 199_999;

static REQ_COUNTER: AtomicU64 = AtomicU64::new(1);

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputChannel {
    Text,
    Thinking,
}

#[derive(Debug)]
enum StreamEvent {
    Delta {
        channel: OutputChannel,
        text: String,
    },
    ToolCall {
        index: usize,
        id: String,
        name: String,
        arguments: String,
    },
    Done {
        finish_reason: &'static str,
        /// Prompt tokens served from the prefix cache (not re-prefilled).
        cached_tokens: usize,
        prompt_tokens: usize,
        completion_tokens: usize,
        prefill_secs: f64,
        decode_secs: f64,
        vram_hit_rate: f64,
    },
    /// Sent once the prompt passes validation (non-empty, fits in `max_ctx`) before prefill starts,
    /// so streaming callers can return HTTP 400 on oversized prompts instead of 200 OK SSE.
    Admitted,
    /// Periodic liveness probe sent while output is buffered (e.g. inside an unterminated tool call)
    /// so disconnected clients abort generation immediately instead of running to `max_tokens`.
    Heartbeat,
    BadRequest {
        code: &'static str,
        message: String,
    },
    Error(String),
}

/// Non-blocking check for whether the HTTP peer has closed the TCP connection.
fn peer_disconnected(stream: &TcpStream) -> bool {
    let mut b = [0u8; 1];
    let _ = stream.set_nonblocking(true);
    let closed = match stream.peek(&mut b) {
        Ok(0) => true,
        Ok(_) => false,
        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => false,
        Err(_) => true,
    };
    let _ = stream.set_nonblocking(false);
    closed
}

thread_local! {
    /// The engine thread's fault report (`Inkling2Engine::rescue_state_report`), printed with
    /// every engine error.
    static FAULT_REPORT: std::cell::RefCell<Option<Box<dyn Fn() -> String>>> = const { std::cell::RefCell::new(None) };
}

/// Logs an engine error for a request; a lost GPU context (HIP launch failure / illegal address:
/// sticky, every later launch fails too) ends the process with a clear message instead of a server
/// that answers every request with an error.
fn engine_error(what: &str, msg: &str) -> String {
    let line = format!("{what}: {msg}");
    eprintln!("[error] {line}");
    // Where the rescue handshake stood (host memory only: safe with the GPU context lost).
    FAULT_REPORT.with(|f| {
        if let Some(report) = f.borrow().as_ref() {
            eprint!("{}", report());
        }
    });
    if ["hipError_t=719", "hipError_t=700", "hipError_t=999"].iter().any(|c| msg.contains(c)) {
        eprintln!("[fatal] the GPU context is lost ({msg}); the server must be restarted - exiting");
        std::process::exit(2);
    }
    line
}

/// `max_tokens` when a request gives none: `SMALLTIDE_MAX_TOKENS` (default 48K); the lane's
/// context still bounds it.
fn default_max_tokens() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("SMALLTIDE_MAX_TOKENS").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&v| v > 0).unwrap_or(48 * 1024)
    })
}

enum EngineCommand {
    Generate {
        prompt_text: String,
        is_chat: bool,
        /// Chat only: the prompt already opens this tool's call (`tool_choice` names a function).
        forced_tool: Option<String>,
        /// Stop after the first completed tool call (`parallel_tool_calls: false` or forced tool).
        single_tool_call: bool,
        max_tokens: usize,
        sampling: SamplingParams,
        stop_strings: Vec<String>,
        cache_prompt: bool,
        learn_routing: bool,
        ablate: Option<bool>,
        disallow_tool_calls: bool,
        tool_loop_break_note: Option<String>,
        /// Chat only: the prompt's images, in the order of their placeholders.
        images: Vec<crate::image::Prepared>,
        event_tx: Sender<StreamEvent>,
    },
    SetAblate {
        enabled: bool,
        reply_tx: Sender<std::result::Result<Value, (u16, String)>>,
    },
    GetStats {
        reply_tx: Sender<Value>,
    },
    /// Expert map snapshot as JSON (`with_text`: include the routed tokens' text).
    ExpertMap {
        ask: crate::expert_map::Ask,
        with_text: bool,
        reply_tx: Sender<Value>,
    },
    UpdateConfig {
        rescue_policy: Option<RescuePolicy>,
        rescue_budget: Option<usize>,
        rescue_zone_budgets: Option<[usize; 3]>,
        loop_core_gate: Option<f32>,
        rescue_auto_gate: Option<bool>,
        rescue_auto_target: Option<f32>,
        async_per_token: Option<usize>,
        async_hysteresis: Option<f64>,
        reply_tx: Sender<Value>,
    },
    Load {
        settings: crate::settings::Settings,
        reasoning_effort: Option<String>,
        reply_tx: Sender<Result<ModelInfo, String>>,
    },
    UpdateMetadata {
        profile_id: String,
        reasoning_effort: String,
        max_ctx: usize,
        reply_tx: Sender<Result<ModelInfo, String>>,
    },
    Unload {
        reply_tx: Sender<Value>,
    },
}

#[derive(Deserialize)]
struct ChatCompletionReq {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    /// llama.cpp-style: `false` bypasses the prompt prefix cache for this request.
    cache_prompt: Option<bool>,
    /// `false`: this request's routing is not added to the routing history that places experts
    /// (for test and benchmark prompts, which would otherwise pull the placement towards themselves).
    learn_routing: Option<bool>,
    #[serde(default)]
    ablate: Option<bool>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stop: Option<Value>,
}

#[derive(Deserialize)]
struct CompletionReq {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    prompt: Value,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    /// llama.cpp-style: `false` bypasses the prompt prefix cache for this request.
    cache_prompt: Option<bool>,
    /// `false`: this request's routing is not added to the routing history that places experts
    /// (for test and benchmark prompts, which would otherwise pull the placement towards themselves).
    learn_routing: Option<bool>,
    #[serde(default)]
    ablate: Option<bool>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stop: Option<Value>,
}

#[derive(Deserialize)]
struct TideConfigReq {
    rescue_mode: Option<String>,
    rescue_threshold: Option<f32>,
    rescue_budget: Option<usize>,
    rescue_zone_budgets: Option<[usize; 3]>,
    loop_core_gate: Option<f32>,
    /// Steer each block's gate towards `rescue_auto_target` (0.8) of its rescue budget.
    rescue_auto_gate: Option<bool>,
    rescue_auto_target: Option<f32>,
    async_per_token: Option<usize>,
    async_hysteresis: Option<f64>,
}

#[derive(Serialize)]
struct ErrorBody<'a> {
    error: ErrorDetail<'a>,
}

#[derive(Serialize)]
struct ErrorDetail<'a> {
    message: &'a str,
    #[serde(rename = "type")]
    err_type: &'a str,
}

fn parse_stop_strings(v: &Option<Value>) -> Vec<String> {
    match v {
        Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|x| x.as_str().map(String::from))
            .filter(|s| !s.is_empty())
            .collect(),
        _ => Vec::new(),
    }
}

fn default_reasoning_effort() -> Option<OJson> {
    let raw = std::env::var("SMALLTIDE_REASONING_EFFORT").ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(n) = trimmed.parse::<f64>() {
        Some(OJson::Float(n))
    } else {
        Some(OJson::Str(trimmed.to_string()))
    }
}

fn env_truthy(key: &str, default: bool) -> bool {
    match std::env::var(key) {
        Ok(v) => {
            let t = v.trim();
            if t.is_empty() {
                default
            } else if t == "1" || t.eq_ignore_ascii_case("true") || t.eq_ignore_ascii_case("on") || t.eq_ignore_ascii_case("yes") {
                true
            } else if t == "0" || t.eq_ignore_ascii_case("false") || t.eq_ignore_ascii_case("off") || t.eq_ignore_ascii_case("no") {
                false
            } else {
                default
            }
        }
        Err(_) => default,
    }
}

fn reasoning_effort_override() -> bool {
    env_truthy("SMALLTIDE_REASONING_EFFORT_OVERRIDE", false)
}

fn reasoning_preserve_enabled() -> bool {
    env_truthy("SMALLTIDE_REASONING_PRESERVE", true)
}

fn env_f32(key: &str, default: f32) -> f32 {
    std::env::var(key).ok().and_then(|v| v.trim().parse::<f32>().ok()).unwrap_or(default)
}

fn env_usize_opt(key: &str, default: usize) -> usize {
    std::env::var(key).ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(default)
}

fn default_temperature() -> f32 {
    env_f32("SMALLTIDE_DEFAULT_TEMP", 0.8)
}

fn default_top_p() -> f32 {
    env_f32("SMALLTIDE_DEFAULT_TOP_P", 0.95)
}

fn default_top_k() -> usize {
    env_usize_opt("SMALLTIDE_DEFAULT_TOP_K", 40)
}

fn default_min_p() -> f32 {
    env_f32("SMALLTIDE_DEFAULT_MIN_P", 0.05)
}

fn default_repetition_penalty() -> f32 {
    env_f32("SMALLTIDE_DEFAULT_REPETITION_PENALTY", 1.0)
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ToolLoopAction {
    SoftNudge {
        kind: &'static str,
        repeats: usize,
        summary: String,
    },
    HardBreak {
        kind: &'static str,
        repeats: usize,
        summary: String,
    },
}

fn tool_loop_detect_enabled() -> bool {
    env_truthy("SMALLTIDE_TOOL_LOOP_DETECT", true)
}

fn tool_loop_nudge_threshold() -> usize {
    env_usize_opt("SMALLTIDE_TOOL_LOOP_NUDGE", 3).max(2)
}

fn tool_loop_break_threshold() -> usize {
    let nudge = tool_loop_nudge_threshold();
    env_usize_opt("SMALLTIDE_TOOL_LOOP_BREAK", 5).max(nudge + 1)
}

fn max_tool_calls_per_turn() -> usize {
    env_usize_opt("SMALLTIDE_MAX_TOOL_CALLS_PER_TURN", 16)
}

fn sort_json_value(v: &Value) -> Value {
    match v {
        Value::Array(arr) => Value::Array(arr.iter().map(sort_json_value).collect()),
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by(|a, b| a.0.cmp(b.0));
            let mut out = serde_json::Map::new();
            for (k, val) in entries {
                out.insert(k.clone(), sort_json_value(val));
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

fn canonicalize_tool_args_str(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "{}".to_string();
    }
    match serde_json::from_str::<Value>(trimmed) {
        Ok(v) => serde_json::to_string(&sort_json_value(&v)).unwrap_or_else(|_| trimmed.to_string()),
        Err(_) => trimmed.to_string(),
    }
}

fn tool_call_signature(name: &str, args_str: &str) -> String {
    format!("{name}\0{}", canonicalize_tool_args_str(args_str))
}

fn ojson_to_value(v: &OJson) -> Value {
    match v {
        OJson::Null => Value::Null,
        OJson::Bool(b) => Value::Bool(*b),
        OJson::Int(s) => s
            .parse::<i64>()
            .map(|i| Value::Number(i.into()))
            .or_else(|_| s.parse::<u64>().map(|u| Value::Number(u.into())))
            .unwrap_or_else(|_| Value::String(s.clone())),
        OJson::Float(f) => serde_json::Number::from_f64(*f)
            .map(Value::Number)
            .unwrap_or(Value::Null),
        OJson::Str(s) => Value::String(s.clone()),
        OJson::Arr(a) => Value::Array(a.iter().map(ojson_to_value).collect()),
        OJson::Obj(kv) => {
            let mut m = serde_json::Map::new();
            for (k, val) in kv {
                m.insert(k.clone(), ojson_to_value(val));
            }
            Value::Object(m)
        }
    }
}

fn canonicalize_ojson_args(v: &OJson) -> String {
    match v {
        OJson::Str(s) => canonicalize_tool_args_str(s),
        OJson::Null => "{}".to_string(),
        other => serde_json::to_string(&sort_json_value(&ojson_to_value(other)))
            .unwrap_or_else(|_| "{}".to_string()),
    }
}

fn detect_cross_turn_tool_loop(
    messages: &[OJson],
    nudge_at: usize,
    break_at: usize,
) -> Option<ToolLoopAction> {
    let mut rev_turns: Vec<(String, String)> = Vec::new();
    for m in messages.iter().rev() {
        let role = m.get("role").and_then(OJson::as_str).unwrap_or("");
        match role {
            "user" => break,
            "tool" | "system" | "developer" => continue,
            "assistant" => {
                let Some(OJson::Arr(calls)) = m.get("tool_calls").filter(|v| v.truthy()) else {
                    break;
                };
                if calls.is_empty() {
                    break;
                }
                let mut sigs = Vec::with_capacity(calls.len());
                let mut first_name = String::new();
                for tc in calls {
                    let Some(fn_) = tc.get("function") else { continue };
                    let name = fn_.get("name").and_then(OJson::as_str).unwrap_or("");
                    if name.is_empty() {
                        continue;
                    }
                    if first_name.is_empty() {
                        first_name = name.to_string();
                    }
                    let args_can = fn_
                        .get("arguments")
                        .map(canonicalize_ojson_args)
                        .unwrap_or_else(|| "{}".to_string());
                    sigs.push(format!("{name}\0{args_can}"));
                }
                if sigs.is_empty() {
                    break;
                }
                sigs.sort();
                let summary = if sigs.len() > 1 {
                    format!("{first_name}+{}", sigs.len() - 1)
                } else {
                    first_name
                };
                rev_turns.push((sigs.join("\x1f"), summary));
            }
            _ => continue,
        }
    }
    if rev_turns.len() < 2 {
        return None;
    }
    rev_turns.reverse();
    let n = rev_turns.len();

    // 1. Exact repeat streak at the tail of the current user turn.
    let last_sig = &rev_turns[n - 1].0;
    let streak = rev_turns.iter().rev().take_while(|(s, _)| s == last_sig).count();
    let summary = rev_turns[n - 1].1.clone();
    if streak >= break_at {
        return Some(ToolLoopAction::HardBreak {
            kind: "exact_repeat",
            repeats: streak,
            summary,
        });
    }
    if streak >= nudge_at {
        return Some(ToolLoopAction::SoftNudge {
            kind: "exact_repeat",
            repeats: streak,
            summary,
        });
    }

    // 2. Two-step ping-pong cycle (A, B, A, B, ...) with A != B.
    if n >= 4 {
        let a = &rev_turns[n - 2].0;
        let b = &rev_turns[n - 1].0;
        if a != b {
            let mut cycles = 1usize;
            let mut i = n - 2;
            while i >= 2 && rev_turns[i - 2].0 == *a && rev_turns[i - 1].0 == *b {
                cycles += 1;
                i -= 2;
            }
            let cyc_summary = format!("{} <-> {}", rev_turns[n - 2].1, rev_turns[n - 1].1);
            if cycles >= 3 {
                return Some(ToolLoopAction::HardBreak {
                    kind: "ping_pong_cycle",
                    repeats: cycles,
                    summary: cyc_summary,
                });
            }
            if cycles >= 2 {
                return Some(ToolLoopAction::SoftNudge {
                    kind: "ping_pong_cycle",
                    repeats: cycles,
                    summary: cyc_summary,
                });
            }
        }
    }

    None
}

fn render_chat_request_with(
    body: &OJson,
    default_effort: Option<&OJson>,
    override_effort: bool,
    preserve_reasoning: bool,
) -> Result<(String, Option<String>, bool, Vec<OJson>, Option<ToolLoopAction>), String> {
    let mut messages = match body.get("messages") {
        Some(OJson::Arr(m)) if !m.is_empty() => m.clone(),
        _ => return Err("`messages` must be a non-empty list".into()),
    };
    let tools = body.get("tools").filter(|t| !matches!(t, OJson::Null));
    let mut forced = None;
    let mut use_tools = tools;
    match body.get("tool_choice") {
        None | Some(OJson::Null) => {}
        Some(OJson::Str(s)) => match s.as_str() {
            "none" => use_tools = None,
            // "required" cannot be forced without naming a tool; it behaves like "auto".
            "auto" | "required" => {}
            other => return Err(format!("unsupported tool_choice: {other}")),
        },
        Some(tc) => {
            let name = tc
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(OJson::as_str)
                .ok_or("tool_choice must be \"none\", \"auto\", \"required\" or {\"type\":\"function\",\"function\":{\"name\":...}}")?;
            let declared = match tools {
                Some(OJson::Arr(list)) => list.iter().any(|t| {
                    t.get("function").unwrap_or(t).get("name").and_then(OJson::as_str) == Some(name)
                }),
                _ => false,
            };
            if !declared {
                return Err(format!("tool_choice names `{name}`, which is not in `tools`"));
            }
            forced = Some(name.to_string());
        }
    }
    let tool_loop = if tool_loop_detect_enabled() && forced.is_none() && use_tools.is_some() {
        detect_cross_turn_tool_loop(&messages, tool_loop_nudge_threshold(), tool_loop_break_threshold())
    } else {
        None
    };
    match &tool_loop {
        Some(ToolLoopAction::SoftNudge { kind, repeats, summary }) => {
            messages.push(OJson::Obj(vec![
                ("role".into(), OJson::Str("system".into())),
                (
                    "content".into(),
                    OJson::Str(format!(
                        "[Tool-loop guard] You have repeated the same tool call pattern ({kind}, {repeats}x: {summary}). Do not repeat identical tool calls; try a different approach or explain the blocker directly."
                    )),
                ),
            ]));
        }
        Some(ToolLoopAction::HardBreak { kind, repeats, summary }) => {
            messages.push(OJson::Obj(vec![
                ("role".into(), OJson::Str("system".into())),
                (
                    "content".into(),
                    OJson::Str(format!(
                        "[Tool-loop guard] Tool calling is paused for this turn because the same tool call pattern repeated ({kind}, {repeats}x: {summary}). Do not call any tools; explain the blocker or summarize your findings directly to the user."
                    )),
                ),
            ]));
        }
        None => {}
    }
    let req_effort = body.get("reasoning_effort").filter(|v| !matches!(v, OJson::Null));
    let effort = if override_effort {
        default_effort.or(req_effort)
    } else {
        req_effort.or(default_effort)
    };
    let r = chat_format::render_chat_with_options(&messages, use_tools, effort, preserve_reasoning)?;
    let images = r.images;
    let mut prompt = r.prompt;
    if let Some(n) = &forced {
        prompt.push_str(&format!("<|message_model|>{}<|content_invoke_tool_json|>", chat_format::guard_text(n)));
    }
    let single = forced.is_some() || matches!(body.get("parallel_tool_calls"), Some(OJson::Bool(false)));
    Ok((prompt, forced, single, images, tool_loop))
}

/// Renders a chat request (messages, tools, tool_choice, reasoning_effort) with the exact
/// chat template. Returns the prompt and the forced tool name, if `tool_choice` names one.
fn render_chat_request(body: &OJson, shared: &SharedServerState) -> Result<(String, Option<String>, bool, Vec<OJson>, Option<ToolLoopAction>), String> {
    let runtime_effort = shared.reasoning_effort.read().unwrap().as_ref().map(|s| {
        let t = s.trim();
        if let Ok(n) = t.parse::<f64>() {
            OJson::Float(n)
        } else {
            OJson::Str(t.to_string())
        }
    });
    let env_effort = runtime_effort.or_else(default_reasoning_effort);
    render_chat_request_with(
        body,
        env_effort.as_ref(),
        reasoning_effort_override(),
        reasoning_preserve_enabled(),
    )
}

/// The image token a placeholder is (`chat_format::IMAGE_PLACEHOLDER`).
const TOK_IMAGE: u32 = 200054;

/// The vision projector for a GGUF checkpoint: `SMALLTIDE_MMPROJ` if set, else the first
/// `mmproj-*.gguf` (name order) in the GGUF's directory.
fn find_mmproj(s: &crate::settings::Settings) -> Option<std::path::PathBuf> {
    if let Ok(p) = std::env::var("SMALLTIDE_MMPROJ") {
        let p = std::path::PathBuf::from(p.trim());
        return p.is_file().then_some(p);
    }
    let dir = s.gguf_path.as_ref()?.parent()?;
    let mut found: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file()
                && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                    let n = n.to_ascii_lowercase();
                    n.starts_with("mmproj") && n.ends_with(".gguf")
                })
        })
        .collect();
    found.sort();
    found.into_iter().next()
}

/// Whether image input is on (`SMALLTIDE_VISION=0` turns it off).
fn vision_enabled() -> bool {
    std::env::var("SMALLTIDE_VISION").map(|v| v.trim() != "0").unwrap_or(true)
}

/// The most tokens one image takes (`SMALLTIDE_VISION_MAX_TOKENS`, default 1536; a larger image
/// is scaled down; one token is a 40 x 40 pixel cell).
fn vision_max_tokens() -> usize {
    std::env::var("SMALLTIDE_VISION_MAX_TOKENS").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&n| n > 0).unwrap_or(1536)
}

/// An image part's bytes: OpenAI's `image_url` (an object with `url`, or the URL itself),
/// `input_image`'s `image_url`, or Anthropic's `source` (base64 `data`, or a `url`).
fn image_part_bytes(part: &OJson) -> Result<Vec<u8>, String> {
    let url = match part.get("image_url") {
        Some(OJson::Str(u)) => Some(u.as_str()),
        Some(o) => o.get("url").and_then(OJson::as_str),
        None => None,
    };
    if let Some(u) = url {
        return crate::image::load_url(u);
    }
    if let Some(src) = part.get("source") {
        if let Some(d) = src.get("data").and_then(OJson::as_str) {
            return crate::image::b64(d);
        }
        if let Some(u) = src.get("url").and_then(OJson::as_str) {
            return crate::image::load_url(u);
        }
    }
    if let Some(u) = part.get("url").and_then(OJson::as_str) {
        return crate::image::load_url(u);
    }
    if let Some(d) = part.get("data").and_then(OJson::as_str) {
        return crate::image::b64(d);
    }
    Err("an image part needs `image_url` (a data: URL) or a base64 `source`".into())
}

/// Decodes and preprocesses a request's image parts (on the HTTP thread).
fn prepare_images(parts: &[OJson]) -> Result<Vec<crate::image::Prepared>, String> {
    if parts.is_empty() {
        return Ok(Vec::new());
    }
    if !vision_enabled() {
        return Err("image input is off on this server (SMALLTIDE_VISION=0)".into());
    }
    let max = vision_max_tokens();
    parts
        .iter()
        .enumerate()
        .map(|(i, p)| image_part_bytes(p).and_then(|b| crate::image::prepare(&b, max)).map_err(|e| format!("image {}: {e}", i + 1)))
        .collect()
}

/// The prompt's ids with every image placeholder expanded into its image's tokens, and each
/// image's first position. An image position's id is a key no vocabulary reaches (bit 31 set, 31
/// bits of the image's digest mixed with the row), so the prefix cache tells one image from
/// another; the engine reads those rows from the vision tower, not the embedding table.
fn expand_images(ids: Vec<u32>, images: &[crate::image::Prepared]) -> Result<(Vec<u32>, Vec<usize>), String> {
    let found = ids.iter().filter(|&&t| t == TOK_IMAGE).count();
    if found != images.len() {
        return Err(format!(
            "{found} image placeholders for {} images (is {} typed in the text?)",
            images.len(),
            chat_format::IMAGE_PLACEHOLDER
        ));
    }
    if images.is_empty() {
        return Ok((ids, Vec::new()));
    }
    let mut out = Vec::with_capacity(ids.len() + images.iter().map(|p| p.tokens()).sum::<usize>());
    let mut starts = Vec::with_capacity(images.len());
    let mut k = 0;
    for &t in &ids {
        if t != TOK_IMAGE {
            out.push(t);
            continue;
        }
        let p = &images[k];
        k += 1;
        starts.push(out.len());
        let d = p.digest;
        for j in 0..p.tokens() {
            let h = (d as u64 ^ (d >> 64) as u64).wrapping_add((j as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let h = (h ^ (h >> 31)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            out.push(0x8000_0000 | (h >> 33) as u32);
        }
    }
    Ok((out, starts))
}

pub fn run_serve(args: &[String]) {
    let mut open_ui = env_truthy("FULLTIDE_OPEN_UI", false);
    for flag in args {
        if flag == "--open" {
            open_ui = true;
        } else {
            crate::reject_config_flag(flag);
        }
    }
    let s = crate::settings::Settings::from_env();
    let (host, port) = (s.host.clone(), s.port);
    println!("=== FullTide Web UI & OpenAI API Server (based on SmallTide MIT, model: {SERVED_MODEL_NAME}) ===");
    // The port first: a second server stops here, before it loads a second copy of the model
    // next to the running one (two copies overfill the card and the RAM within seconds).
    let bind_addr = format!("{host}:{port}");
    let listener = match TcpListener::bind(&bind_addr) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("[fatal] cannot listen on {bind_addr}: {e} - is another FullTide server already running?");
            std::process::exit(1);
        }
    };

    let hw = crate::webui::HardwareInfo::probe();
    let init_effort = std::env::var("SMALLTIDE_REASONING_EFFORT")
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty());
    let profiles_path = crate::profiles::ProfileStore::default_store_path();
    let mut store = crate::profiles::ProfileStore::load_or_default(&profiles_path);
    let has_model = s.has_startup_model();
    let startup_profile = if has_model {
        let cp = s
            .active_fitq_path()
            .or(s.gguf_path.as_ref())
            .unwrap_or(&s.model_dir)
            .clone();
        let eff = init_effort.clone().unwrap_or_else(|| "medium".into());
        let exp_mode = if cp.is_dir() {
            match s.rescue_policy {
                RescuePolicy::Exact => crate::profiles::ExpertMode::TideExact,
                RescuePolicy::Threshold(t) => crate::profiles::ExpertMode::TideThreshold(t),
                RescuePolicy::Disabled => crate::profiles::ExpertMode::Auto,
            }
        } else {
            crate::profiles::ExpertMode::Auto
        };
        let kv_mode = if s.kv_v_q4 {
            crate::profiles::KvMode::K8v4
        } else {
            crate::profiles::KvMode::Fp8
        };
        if let Some(active) = store.active_mut() {
            if active.model_path.is_none() {
                active.model_path = Some(cp.clone());
                if s.dflash2_dir.is_some() {
                    active.dflash2_dir = s.dflash2_dir.clone();
                }
                active.max_ctx = s.max_ctx;
                active.kv_mode = kv_mode;
                active.spec = s.spec;
                active.lanes = s.lanes;
                active.reasoning_effort = eff.clone();
                if cp.is_dir() {
                    active.expert_mode = exp_mode;
                }
            }
        }
        Some(crate::profiles::EngineProfile {
            id: store.active_id.clone(),
            label: store.active().map(|p| p.label.clone()).unwrap_or_else(|| "Daily".into()),
            description: String::new(),
            model_path: Some(cp),
            dflash2_dir: s.dflash2_dir.clone(),
            max_ctx: s.max_ctx,
            kv_mode,
            expert_mode: exp_mode,
            spec: s.spec,
            reasoning_effort: eff,
            desktop_reserve_mib: 1024,
            lanes: s.lanes,
        })
    } else {
        None
    };

    let shared = Arc::new(SharedServerState {
        lifecycle: Mutex::new(ServerLifecycle::Standby),
        hardware: Mutex::new(hw),
        reasoning_effort: RwLock::new(init_effort),
        profiles: Mutex::new(store),
        profiles_path,
        loaded_profile: Mutex::new(None),
        in_flight: (Mutex::new(0), std::sync::Condvar::new()),
        profile_switch_lock: Mutex::new(()),
        host: host.clone(),
        port,
    });

    let initial_loaded = if has_model && !open_ui {
        let src_disp = s.active_fitq_path().or(s.gguf_path.as_ref()).unwrap_or(&s.model_dir);
        println!("Loading tokenizer, dense weights, and expert pools from {} ...", src_disp.display());
        let t0 = Instant::now();
        match crate::settings::try_build_engine(&s, s.lanes) {
            Ok(loaded) => {
                *shared.loaded_profile.lock().unwrap() = startup_profile.clone();
                Some((loaded, s.clone(), t0.elapsed().as_secs_f64()))
            }
            Err(e) => {
                eprintln!("[standby] startup model load failed ({e}); starting Web UI in standby/error mode");
                *shared.lifecycle.lock().unwrap() = ServerLifecycle::Error(e);
                None
            }
        }
    } else {
        if !has_model {
            if let Some(fp) = s.active_fitq_path() {
                println!("[standby] configured SMALLTIDE_FITQ not found: '{}'; starting Web UI in standby mode", fp.display());
            } else if let Some(gp) = &s.gguf_path {
                println!("[standby] configured SMALLTIDE_GGUF not found: '{}'; starting Web UI in standby mode", gp.display());
            } else {
                println!("[standby] no .env / model found; starting Web UI in standby mode on http://127.0.0.1:{port}/");
            }
        }
        None
    };

    let (cmd_tx, cmd_rx) = mpsc::channel::<EngineCommand>();
    let shared_worker = shared.clone();
    thread::spawn(move || engine_worker_loop(initial_loaded, shared_worker, cmd_rx));

    if has_model && open_ui {
        let (tx, _rx) = mpsc::channel();
        let _ = cmd_tx.send(EngineCommand::Load {
            settings: s.clone(),
            reasoning_effort: None,
            reply_tx: tx,
        });
    }

    println!("Listening on http://{bind_addr}");
    println!(
        "[chat] reasoning_effort={} (override={}) | reasoning_preserve={} | sampling temp={} top_p={} top_k={} min_p={} rep={}",
        std::env::var("SMALLTIDE_REASONING_EFFORT").unwrap_or_else(|_| "0.9 (default)".into()),
        reasoning_effort_override(),
        reasoning_preserve_enabled(),
        default_temperature(),
        default_top_p(),
        default_top_k(),
        default_min_p(),
        default_repetition_penalty()
    );
    println!(
        "[tool-loop-detect] enabled={} nudge={} break={} max_calls_per_turn={}",
        tool_loop_detect_enabled(),
        tool_loop_nudge_threshold(),
        tool_loop_break_threshold(),
        max_tool_calls_per_turn()
    );
    println!("  GET  http://127.0.0.1:{port}/              (FullTide Web UI)");
    println!("  GET  http://127.0.0.1:{port}/expert-map");
    println!("  GET  http://127.0.0.1:{port}/health");
    println!("  GET  http://127.0.0.1:{port}/v1/models");
    println!("  POST http://127.0.0.1:{port}/v1/completions");
    println!("  POST http://127.0.0.1:{port}/v1/chat/completions");
    println!("  GET  http://127.0.0.1:{port}/v1/tide/stats");
    println!("  POST http://127.0.0.1:{port}/v1/tide/config");

    if open_ui {
        let ui_url = format!("http://127.0.0.1:{port}/");
        println!("[ui] opening {ui_url} in browser...");
        crate::webui::open_browser(&ui_url);
    }

    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let tx = cmd_tx.clone();
                let sh = shared.clone();
                thread::spawn(move || handle_client(stream, tx, sh));
            }
            Err(e) => eprintln!("[HTTP accept error] {e}"),
        }
    }
}

/// One generation in flight on an engine lane.
/// Detected degenerate repetition loop in a lane's generated token tail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoopHit {
    /// Exact repeating suffix of `period` tokens repeated `repeats` consecutive times.
    Exact { period: usize, repeats: usize },
    /// Fuzzy paragraph loop: `pct`% of 8-grams in the last 256 tokens appeared in the prior 768.
    Fuzzy { pct: usize },
}

fn loop_detect_enabled() -> bool {
    std::env::var("SMALLTIDE_LOOP_DETECT")
        .map(|v| {
            let t = v.trim();
            t != "0" && !t.eq_ignore_ascii_case("false") && !t.eq_ignore_ascii_case("off")
        })
        .unwrap_or(true)
}

/// Checks the tail of `tokens` for either an exact periodic loop (`1..=256` tokens, covering
/// single-token spam up to 1-paragraph repeats) or (outside tool-call JSON) a fuzzy near-exact
/// paragraph loop (8-grams in the trailing 256 tokens that already appeared >= 2 times in the
/// preceding 768 tokens, so 2-copy before/after diffs never false-positive).
fn detect_loop(tokens: &[u32], in_thinking: bool, in_tool_call: bool) -> Option<LoopHit> {
    let n = tokens.len();
    if n < 16 {
        return None;
    }
    let last = tokens[n - 1];
    // 1. Exact consecutive periodic repeats up to 256 tokens (covers 1-paragraph loops).
    let max_p = (n / 3).min(256);
    for p in 1..=max_p {
        let need = match p {
            1 => 24,
            2..=7 => 8,
            8..=31 => 4,
            _ => 3,
        };
        let span = p * need;
        if n < span || tokens[n - 1 - p] != last {
            continue;
        }
        if tokens[n - span..n - p] == tokens[n - span + p..n] {
            return Some(LoopHit::Exact { period: p, repeats: need });
        }
    }
    // 2. Fuzzy paragraph loop: skip inside ToolJson (edit_file / python replace calls legitimately
    // emit near-identical old_text/new_text blocks and repetitive HTML/code tables). Elsewhere,
    // require each matched 8-gram to have appeared >= 2 times in the prior window (i.e. 3rd+ pass)
    // so before/after code diffs never false-positive.
    if !in_tool_call && n >= 512 && n % 16 == 0 {
        const TAIL: usize = 256;
        const NG: usize = 8;
        let prior_start = n.saturating_sub(1024);
        let prior = &tokens[prior_start..n - TAIL];
        let tail = &tokens[n - TAIL..n];
        let hash8 = |w: &[u32]| -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &x in w {
                h ^= x as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            h
        };
        let mut prior_counts: std::collections::HashMap<u64, u16> =
            std::collections::HashMap::with_capacity(prior.len());
        for w in prior.windows(NG) {
            *prior_counts.entry(hash8(w)).or_insert(0) += 1;
        }
        let mut matched = 0usize;
        let mut distinct = std::collections::HashSet::new();
        for w in tail.windows(NG) {
            let h = hash8(w);
            if prior_counts.get(&h).copied().unwrap_or(0) >= 2 {
                matched += 1;
                distinct.insert(h);
            }
        }
        let total = TAIL - NG + 1;
        let pct = (matched * 100) / total;
        let thresh = if in_thinking { 60 } else { 75 };
        if pct >= thresh && distinct.len() >= 16 {
            return Some(LoopHit::Fuzzy { pct });
        }
    }
    None
}

struct ActiveReq {
    lane: usize,
    /// Fold this request's routing into the routing history when it ends.
    learn_routing: bool,
    /// Where the decode time went (for the `[req]` line): draft-verify steps with their draft and
    /// verify times, single-token steps (no draft: the drafter was not in step with the lane, or
    /// another lane was decoding too), and the rescue timers at the request's start.
    t_steps: (u32, f64, f64),
    t_single: (u32, f64),
    t_rescue0: (u64, f64, f64),
    /// `prompt[..len - 1]`: key of this prompt's end snapshot (conversation memory).
    prompt_key: Vec<u32>,
    is_chat: bool,
    single_tool_call: bool,
    max_tokens: usize,
    sampling: SamplingParams,
    parser: AnswerParser,
    raw_utf8: Utf8Stream,
    stopper: StopMatcher,
    event_tx: Sender<StreamEvent>,
    req_tag: u64,
    n_tool_calls: usize,
    prompt_len: usize,
    reuse_len: usize,
    pf_secs: f64,
    t_dec: Instant,
    generated: Vec<u32>,
    /// Position the pending `next_tok` will be fed at.
    pos: usize,
    /// Tap row index of `pos - 1` in `engine.taps_buf` (for DSpark speculative drafting).
    tap_row: usize,
    /// Sampled, already streamed to the client, not yet fed to the model.
    next_tok: u32,
    finish_reason: &'static str,
    /// Request log: answer / thinking characters streamed, the last output characters, and the
    /// routing-weight telemetry (total, skipped) at admission.
    log_text: usize,
    log_think: usize,
    log_tail: String,
    log_w0: (f64, f64),
    /// (sync rescues, skipped misses, disk reads) telemetry at admission.
    log_c0: (u64, u64, u64),
    /// Loop detection state (exact 1..=256 period + fuzzy 8-gram paragraph overlap).
    loop_detect: bool,
    loop_scan_start: usize,
    thinking_loop_exited: bool,
    pending_thinking_exit: Option<LoopHit>,
    /// Server-side intra-turn & cross-turn tool-call loop guards.
    tool_loop_detect: bool,
    seen_tool_calls: std::collections::HashSet<String>,
    max_tool_calls_per_turn: usize,
    disallow_tool_calls: bool,
    tool_loop_break_note: Option<String>,
}

impl ActiveReq {
    fn log_out(&mut self, t: &str, thinking: bool) {
        if thinking {
            self.log_think += t.chars().count();
        } else {
            self.log_text += t.chars().count();
        }
        self.log_tail.push_str(t);
        let n = self.log_tail.chars().count();
        if n > 80 {
            self.log_tail = self.log_tail.chars().skip(n - 80).collect();
        }
    }

    /// Routes parsed answer events to the client. Returns false to stop generating.
    fn emit(&mut self, evs: Vec<AnswerEvent>) -> bool {
        for ev in evs {
            let sent = match ev {
                AnswerEvent::Text(t) => {
                    let (out, stopped) = self.stopper.push(&t);
                    self.log_out(&out, false);
                    let ok = out.is_empty()
                        || self.event_tx.send(StreamEvent::Delta { channel: OutputChannel::Text, text: out }).is_ok();
                    if stopped {
                        self.finish_reason = "stop";
                        return false;
                    }
                    ok
                }
                AnswerEvent::Thinking(t) => {
                    self.log_out(&t, true);
                    self.event_tx.send(StreamEvent::Delta { channel: OutputChannel::Thinking, text: t }).is_ok()
                }
                AnswerEvent::ToolCall { name, arguments } => {
                    if self.disallow_tool_calls {
                        eprintln!(
                            "[tool-loop-detect] lane {}: blocked tool call `{name}` under hard-break mode",
                            self.lane
                        );
                        if self.log_text == 0 {
                            let note = self.tool_loop_break_note.clone().unwrap_or_else(|| {
                                "[Tool-loop guard] Stopped repeated tool-calling loop. Please review the previous tool output or adjust the request.".into()
                            });
                            self.log_out(&note, false);
                            let _ = self.event_tx.send(StreamEvent::Delta {
                                channel: OutputChannel::Text,
                                text: note,
                            });
                        }
                        self.finish_reason = "stop";
                        return false;
                    }
                    if self.tool_loop_detect {
                        let sig = tool_call_signature(&name, &arguments);
                        if !self.seen_tool_calls.insert(sig) {
                            eprintln!(
                                "[tool-loop-detect] lane {}: suppressed duplicate intra-turn tool call `{name}` after {} unique call(s); stopping turn",
                                self.lane,
                                self.n_tool_calls
                            );
                            self.finish_reason = "stop";
                            return false;
                        }
                        if self.max_tool_calls_per_turn > 0 && self.n_tool_calls >= self.max_tool_calls_per_turn {
                            eprintln!(
                                "[tool-loop-detect] lane {}: reached max_tool_calls_per_turn ({}); stopping turn",
                                self.lane,
                                self.max_tool_calls_per_turn
                            );
                            self.finish_reason = "stop";
                            return false;
                        }
                    }
                    let index = self.n_tool_calls;
                    self.n_tool_calls += 1;
                    let ok = self
                        .event_tx
                        .send(StreamEvent::ToolCall {
                            index,
                            id: format!("call_{:x}_{index}", self.req_tag),
                            name,
                            arguments,
                        })
                        .is_ok();
                    if ok && self.single_tool_call {
                        // A single call was requested: the answer ends here.
                        self.finish_reason = "stop";
                        return false;
                    }
                    ok
                }
                AnswerEvent::EndOfAnswer => {
                    self.finish_reason = "stop";
                    return false;
                }
            };
            if !sent {
                // Client disconnected: abort generation.
                self.finish_reason = "stop";
                return false;
            }
        }
        true
    }

    /// Consumes the freshly sampled `next_tok`: streams it and decides whether generation goes on
    /// (then `next_tok` must be fed at `pos`).
    fn accept(&mut self, tok: &BpeTokenizer, lane_max_seq: usize) -> bool {
        let t = self.next_tok;
        if t == TOK_EOS || t == TOK_EOT {
            self.finish_reason = "stop";
            return false;
        }
        self.generated.push(t);
        let bytes = tok.token_bytes(t);
        let evs = if self.is_chat {
            self.parser.feed(t, bytes, tok.is_special(t))
        } else {
            let s = self.raw_utf8.push(bytes);
            if s.is_empty() { Vec::new() } else { vec![AnswerEvent::Text(s)] }
        };
        if !self.emit(evs) {
            return false;
        }
        if self.loop_detect && self.pending_thinking_exit.is_none() {
            let in_thinking = self.is_chat && self.parser.in_thinking();
            let in_tool_call = self.is_chat && self.parser.in_tool_call();
            if let Some(hit) = detect_loop(&self.generated[self.loop_scan_start..], in_thinking, in_tool_call) {
                if in_thinking && !self.thinking_loop_exited {
                    self.pending_thinking_exit = Some(hit);
                } else {
                    eprintln!(
                        "[loop-detect] lane {}: stopped on {hit:?} at {} generated tokens",
                        self.lane,
                        self.generated.len()
                    );
                    self.finish_reason = "stop";
                    return false;
                }
            }
        }
        if self.generated.len() % 64 == 0 && self.event_tx.send(StreamEvent::Heartbeat).is_err() {
            self.finish_reason = "stop";
            return false;
        }
        self.generated.len() < self.max_tokens && self.pos < lane_max_seq
    }

    /// Flushes held-back output and sends `Done`. Returns the request's decode tok/s.
    fn finish(mut self, vram_hit_rate: f64) -> f64 {
        // Flush held-back UTF-8, partial stop-string prefixes and an unterminated call.
        let tail = if self.is_chat {
            self.parser.finish()
        } else {
            let t = self.raw_utf8.finish();
            if t.is_empty() { Vec::new() } else { vec![AnswerEvent::Text(t)] }
        };
        let tail_ok = self.emit(tail);
        if tail_ok && self.finish_reason != "stop" {
            let held = self.stopper.finish();
            if !held.is_empty() {
                let _ = self.event_tx.send(StreamEvent::Delta { channel: OutputChannel::Text, text: held });
            }
        }
        if self.n_tool_calls > 0 && self.finish_reason == "stop" {
            self.finish_reason = "tool_calls";
        }
        let dec_secs = self.t_dec.elapsed().as_secs_f64();
        let _ = self.event_tx.send(StreamEvent::Done {
            finish_reason: self.finish_reason,
            cached_tokens: self.reuse_len,
            prompt_tokens: self.prompt_len,
            completion_tokens: self.generated.len(),
            prefill_secs: self.pf_secs,
            decode_secs: dec_secs,
            vram_hit_rate,
        });
        if self.generated.is_empty() { 0.0 } else { self.generated.len() as f64 / dec_secs.max(1e-6) }
    }
}

/// Finishes `req` and remembers its routing demand (prompt + answer) as its conversation's
/// expected routing: on its lane (next turn extends it) and on its prompt's end snapshot (next
/// turn restores it, possibly on another lane).
fn finish_req(
    engine: &mut Inkling2Engine<HipBackend>,
    pc: &mut PrefixCache<SeqSnapshot>,
    lane_demand: &mut [Option<Vec<f32>>],
    req: ActiveReq,
) -> (f64, serde_json::Value) {
    let lane = req.lane;
    let req_learn = req.learn_routing;
    engine.set_lane_pinned(lane, false);
    let demand = engine.tide.scheduler.cache.take_lane_demand(lane);
    if demand.iter().any(|&d| d > 0.0) {
        pc.set_demand(&req.prompt_key, &demand);
        lane_demand[lane] = Some(demand);
    }
    let hit = if engine.gguf_experts.is_some() { 1.0 } else { engine.telemetry().total_vram_hit_rate() };
    let tel = engine.telemetry();
    let (dw, ds) = (tel.routed_weight_total - req.log_w0.0, tel.routed_weight_skipped - req.log_w0.1);
    let (dr, dm, dd) = (
        tel.stage1_sync_rescues - req.log_c0.0,
        tel.stage1_skipped_tail_misses - req.log_c0.1,
        tel.rescue_disk_reads - req.log_c0.2,
    );
    let ntok = req.generated.len().max(1) as f64;
    let new_pf = req.prompt_len.saturating_sub(req.reuse_len);
    let pf_tps = if new_pf > 0 && req.pf_secs > 0.0 { new_pf as f64 / req.pf_secs } else { 0.0 };
    eprintln!(
        "[req] lane {lane}: finish={} prompt {} (cached {}, prefill {:.0} tok/s in {:.2}s) -> {} tokens: answer {} chars, thinking {} chars, {} tool call(s) | skipped expert weight {:.1}% | per token: {:.1} rescue loads, {:.1} skipped experts, {:.1} disk reads with the GPU waiting | ends with {:?}",
        if req.n_tool_calls > 0 && req.finish_reason == "stop" { "tool_calls" } else { req.finish_reason },
        req.prompt_len,
        req.reuse_len,
        pf_tps,
        req.pf_secs,
        req.generated.len(),
        req.log_text,
        req.log_think,
        req.n_tool_calls,
        if dw > 0.0 { 100.0 * ds / dw } else { 0.0 },
        dr as f64 / ntok,
        dm as f64 / ntok,
        dd as f64 / ntok,
        req.log_tail
    );
    let (n, d_ms, v_ms) = req.t_steps;
    let (n1, ms1) = req.t_single;
    let (rb, rf, rw) = engine.tide.rescue_stats;
    let (b, f, w) = (rb - req.t_rescue0.0, rf - req.t_rescue0.1, rw - req.t_rescue0.2);
    let toks_spec = (req.generated.len() as f64 - n1 as f64).max(0.0);
    let total_decode_ms = (d_ms + v_ms + ms1).max(1e-9);
    {
        let mut parts: Vec<String> = Vec::new();
        if n > 0 {
            parts.push(format!(
                "{n} draft-verify steps of {:.2} tokens: {:.1} ms draft + {:.1} ms verify each",
                toks_spec / n as f64,
                d_ms / n as f64,
                v_ms / n as f64
            ));
        }
        if n1 > 0 {
            parts.push(format!("{n1} single-token steps: {:.1} ms each", ms1 / n1 as f64));
        }
        if b > 0 {
            parts.push(format!(
                "{b} rescue batches: {:.2} ms staging + {:.2} ms waiting for the copy each ({:.0}% of the decode time)",
                f / b as f64,
                w / b as f64,
                100.0 * (f + w) / total_decode_ms
            ));
        }
        if !parts.is_empty() {
            eprintln!("[req] lane {lane}: decode time: {}", parts.join(" | "));
        }
    }
    let gen_len = req.generated.len();
    let tps = req.finish(hit);
    let probe = json!({
        "tokens": gen_len,
        "decode_tok_s": tps,
        "spec_steps": n,
        "tokens_per_step": if n > 0 { toks_spec / n as f64 } else { 0.0 },
        "draft_ms": if n > 0 { d_ms / n as f64 } else { 0.0 },
        "verify_ms": if n > 0 { v_ms / n as f64 } else { 0.0 },
        "single_steps": n1,
        "single_ms": if n1 > 0 { ms1 / n1 as f64 } else { 0.0 },
        "rescue_batches": b,
        "rescue_staging_ms": if b > 0 { f / b as f64 } else { 0.0 },
        "rescue_wait_ms": if b > 0 { w / b as f64 } else { 0.0 },
        "rescue_pct": 100.0 * (f + w) / total_decode_ms,
        "rescue_disk_reads": dd,
        "skipped_weight_pct": if dw > 0.0 { 100.0 * ds / dw } else { 0.0 },
    });
    if !req_learn {
        engine.tide.scheduler.discard_request_demand();
    } else if let Some(line) = engine.tide.scheduler.finish_request() {
        println!("{line}");
    }
    (tps, probe)
}

struct LoadedWorkerState {
    engine: Inkling2Engine<HipBackend>,
    tok: Arc<BpeTokenizer>,
    n_lanes: usize,
    pc: PrefixCache<SeqSnapshot>,
    vision: Option<smalltide_model_inkling2::vision::VisionTower>,
    active: Vec<Option<ActiveReq>>,
    lane_demand: Vec<Option<Vec<f32>>>,
    last_decode_tok_s: f64,
    last_req_probe: Option<Value>,
    last_prefill_tok_s: f64,
    last_prefill_info: Option<(usize, f64, f64)>,
    max_lane_ctx: usize,
    batch_decode: bool,
    fixed_spec_width: Option<usize>,
    drafter_pos: Vec<Option<usize>>,
    drafter_per_lane: bool,
    spec_resync_tokens: usize,
    spec_pred_ema: f64,
    spec_obs_ema: f64,
    spec_draft_ema: f64,
    spec_vbase_ema: f64,
    batch_spec: bool,
    batch_spec_rr: usize,
    idle_shrink_secs: u64,
    idle_since: Option<Instant>,
    lane_cacheable: Vec<bool>,
    lane_last_used: Vec<u64>,
    lane_use_tick: u64,
    model_info: ModelInfo,
}

fn init_loaded_worker_state(
    loaded: crate::settings::Loaded,
    s: &crate::settings::Settings,
    load_secs: f64,
    shared: &SharedServerState,
) -> Box<LoadedWorkerState> {
    let crate::settings::Loaded {
        engine,
        tok,
        backend,
        nvfp4_slots,
        mxfp8_slots,
        lm_head_fmt,
        is_gguf,
        fitq_path,
    } = loaded;
    let tok = Arc::new(tok);
    let n_lanes = engine.num_lanes();
    let env_usize = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(d);
    let pc: PrefixCache<SeqSnapshot> = PrefixCache::new(
        n_lanes,
        env_usize("SMALLTIDE_PREFIX_SNAPSHOTS", 12),
        env_usize("SMALLTIDE_PREFIX_TOKENS", 65_536),
    );
    let mmproj_used: Option<std::path::PathBuf> = if is_gguf { find_mmproj(s) } else { None };
    let vision: Option<smalltide_model_inkling2::vision::VisionTower> = vision_enabled()
        .then(|| {
            if let Some(fp) = fitq_path.as_ref() {
                println!("[vision] embedded FITQ vision: {}", fp.display());
                smalltide_model_inkling2::vision::VisionTower::open_fitq(fp, engine.cfg.hidden_size)
            } else if is_gguf {
                // GGUF: the llama.cpp vision projector bundled with the checkpoint
                // (`SMALLTIDE_MMPROJ`, else `mmproj-*.gguf` next to the GGUF)
                let Some(p) = mmproj_used.as_ref() else {
                    return Err(smalltide_core::SmallTideError::InvalidModel(
                        "no mmproj-*.gguf next to the GGUF (set SMALLTIDE_MMPROJ)".into(),
                    ));
                };
                println!("[vision] mmproj: {}", p.display());
                smalltide_model_inkling2::vision::VisionTower::open_mmproj(p, engine.cfg.hidden_size)
            } else {
                smalltide_model_inkling2::vision::VisionTower::open(
                    &s.model_dir.join("model-00001-of-00001.safetensors"),
                    engine.cfg.hidden_size,
                )
            }
        })
        .and_then(|r| match r {
            Ok(t) => {
                println!(
                    "[vision] image input on: up to {} tokens an image (one a 40 x 40 px cell), the tower streamed from the checkpoint per image",
                    vision_max_tokens()
                );
                Some(t)
            }
            Err(e) => {
                println!("[vision] image input off: {e}");
                None
            }
        });

    let max_lane_ctx = (0..n_lanes).map(|l| engine.lane_max_seq(l)).max().unwrap_or(0);
    let batch_decode = std::env::var("SMALLTIDE_BATCH_DECODE").map(|v| v != "0").unwrap_or(true);
    let fixed_spec_width = std::env::var("SMALLTIDE_SPEC_WIDTH")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|w| w.clamp(2, 8));
    let drafter_pos = vec![None; n_lanes];
    let drafter_per_lane = engine.drafter_per_lane();
    let spec_resync_tokens: usize = std::env::var("SMALLTIDE_SPEC_RESYNC_TOKENS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(16_384);
    let batch_spec = std::env::var("SMALLTIDE_BATCH_SPEC").map(|v| v != "0").unwrap_or(true);
    let idle_shrink_secs: u64 = std::env::var("SMALLTIDE_KV_IDLE_SHRINK_SECS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(300);

    let gib = (1u64 << 30) as f64;
    let dev_info = backend.device_info().ok();
    let experts_resident = if let Some(g) = &engine.gguf_experts {
        g.total_experts
    } else if let Some(f) = &engine.fitq_experts {
        f.total_experts
    } else {
        let (p, c, d) = engine.tide.scheduler.cache.count_vram_resident();
        let _ = (nvfp4_slots, mxfp8_slots);
        p + c + d
    };
    let effort = shared
        .reasoning_effort
        .read()
        .unwrap()
        .clone()
        .unwrap_or_else(|| "medium".into());
    let active_prof = shared.profiles.lock().unwrap().active().cloned();
    let active_profile_id = active_prof.as_ref().map(|p| p.id.clone()).unwrap_or_else(|| "daily".into());
    let expert_mode_label = if engine.fitq_experts.is_some() || engine.gguf_experts.is_some() {
        "resident".to_string()
    } else {
        active_prof
            .as_ref()
            .map(|p| p.expert_mode.as_str().to_string())
            .unwrap_or_else(|| "tide".into())
    };
    let cp_path = fitq_path
        .as_ref()
        .or(s.gguf_path.as_ref())
        .unwrap_or(&s.model_dir)
        .to_string_lossy()
        .into_owned();
    let ab_ref = engine.ablation.as_ref();
    let model_info = ModelInfo {
        source: if fitq_path.is_some() { "fitq".into() } else if is_gguf { "gguf".into() } else { "stide".into() },
        gguf_path: fitq_path
            .as_ref()
            .or(s.gguf_path.as_ref())
            .map(|p| p.to_string_lossy().into_owned()),
        checkpoint_path: Some(cp_path),
        active_profile: active_profile_id,
        expert_mode: expert_mode_label,
        dflash2_dir: s.dflash2_dir.as_ref().map(|p| p.to_string_lossy().into_owned()),
        max_ctx: s.max_ctx,
        kv_fmt: if s.kv_v_q4 { "k8v4".into() } else { "fp8".into() },
        spec: s.spec,
        drafter: engine.drafter.as_ref().map(|d| d.kind_name().to_string()),
        lm_head: lm_head_fmt,
        experts_resident,
        kv_vram_gib: engine.kv_vram_bytes() as f64 / gib,
        vram_free_gib: dev_info.as_ref().map(|d| d.free_vram_bytes as f64 / gib),
        vram_total_gib: dev_info.as_ref().map(|d| d.total_vram_bytes as f64 / gib),
        load_secs,
        reasoning_effort: effort,
        ablate_available: ab_ref.is_some(),
        ablate_enabled: ab_ref.is_some_and(|a| a.enabled),
        ablate_fitted_on: ab_ref.map(|a| a.fitted_on.clone()),
        ablate_scale: ab_ref.map(|a| a.scale),
        ablate_n_steered: ab_ref.map(|a| a.n_steered),
        ablate_path: ab_ref.map(|a| a.path.to_string_lossy().into_owned()),
        vision: vision.is_some(),
        mmproj_path: vision.as_ref().and(mmproj_used.as_ref()).map(|p| p.to_string_lossy().into_owned()),
    };

    let boxed = Box::new(LoadedWorkerState {
        engine,
        tok,
        n_lanes,
        pc,
        vision,
        active: (0..n_lanes).map(|_| None).collect(),
        lane_demand: vec![None; n_lanes],
        last_decode_tok_s: 0.0,
        last_req_probe: None,
        last_prefill_tok_s: 0.0,
        last_prefill_info: None,
        max_lane_ctx,
        batch_decode,
        fixed_spec_width,
        drafter_pos,
        drafter_per_lane,
        spec_resync_tokens,
        spec_pred_ema: 3.0,
        spec_obs_ema: 2.0,
        spec_draft_ema: 3.0,
        spec_vbase_ema: 16.0,
        batch_spec,
        batch_spec_rr: 0,
        idle_shrink_secs,
        idle_since: None,
        lane_cacheable: vec![true; n_lanes],
        lane_last_used: vec![0; n_lanes],
        lane_use_tick: 0,
        model_info,
    });
    let engine_ptr: *const Inkling2Engine<HipBackend> = std::ptr::addr_of!(boxed.engine);
    FAULT_REPORT.with(|f| *f.borrow_mut() = Some(Box::new(move || unsafe { (*engine_ptr).rescue_state_report() })));
    boxed
}

fn drop_loaded_worker_state(
    loaded: &mut Option<Box<LoadedWorkerState>>,
    queue: &mut std::collections::VecDeque<EngineCommand>,
    shared: &SharedServerState,
) {
    while let Some(cmd) = queue.pop_front() {
        if let EngineCommand::Generate { event_tx, .. } = cmd {
            let _ = event_tx.send(StreamEvent::Error("engine unloaded/reloaded".into()));
        }
    }
    if let Some(mut st) = loaded.take() {
        for slot in st.active.iter_mut() {
            if let Some(req) = slot.take() {
                let _ = req.event_tx.send(StreamEvent::Error("engine unloaded/reloaded".into()));
            }
        }
        FAULT_REPORT.with(|f| *f.borrow_mut() = None);
        drop(st);
    }
    *shared.hardware.lock().unwrap() = crate::webui::HardwareInfo::probe();
}

/// Switches the active engine ablation mode and clears KV/prefix state so stale un-ablated or
/// ablated KV entries are never reused across modes. Does not mutate the server/WebUI default.
fn sync_engine_ablation_mode(
    engine: &mut Inkling2Engine<HipBackend>,
    pc: &mut PrefixCache<SeqSnapshot>,
    drafter_pos: &mut [Option<usize>],
    n_lanes: usize,
    enabled: bool,
    source_tag: &str,
) {
    if engine.ablation_enabled() == enabled {
        return;
    }
    engine.set_ablation_enabled(enabled);
    pc.clear();
    let _ = engine.free_snapshots(pc.drain_pool());
    for l in 0..n_lanes {
        engine.select_lane(l);
        let _ = engine.reset_sequence();
    }
    drafter_pos.fill(None);
    println!(
        "[ablate] {source_tag} -> {} (prefix cache cleared)",
        if enabled { "ON" } else { "OFF" }
    );
}

/// Engine worker: manages `Option<Box<LoadedWorkerState>>` (Standby / Loading / Ready / Error)
/// and serves up to `engine.num_lanes()` concurrent requests when loaded.
fn engine_worker_loop(
    initial_loaded: Option<(crate::settings::Loaded, crate::settings::Settings, f64)>,
    shared: Arc<SharedServerState>,
    cmd_rx: Receiver<EngineCommand>,
) {
    let mut loaded: Option<Box<LoadedWorkerState>> = initial_loaded.map(|(l, s, dt)| {
        let st = init_loaded_worker_state(l, &s, dt, &shared);
        *shared.lifecycle.lock().unwrap() = ServerLifecycle::Ready {
            model_info: st.model_info.clone(),
        };
        st
    });
    let mut queue: std::collections::VecDeque<EngineCommand> = std::collections::VecDeque::new();

    loop {
        // 1. Commands: block only when there is nothing to do.
        let idle = match loaded.as_ref() {
            None => queue.is_empty(),
            Some(st) => queue.is_empty() && st.active.iter().all(|a| a.is_none()),
        };
        let mut cmds = Vec::new();
        if !idle {
            if let Some(st) = loaded.as_mut() {
                st.idle_since = None;
            }
        } else if let Some(st) = loaded.as_mut().filter(|st| st.idle_shrink_secs > 0 && st.engine.kv_is_expanded()) {
            let since = *st.idle_since.get_or_insert_with(Instant::now);
            let wait = Duration::from_secs(st.idle_shrink_secs).saturating_sub(since.elapsed());
            let timed_out = if wait.is_zero() {
                true
            } else {
                match cmd_rx.recv_timeout(wait) {
                    Ok(c) => {
                        cmds.push(c);
                        false
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => true,
                    Err(mpsc::RecvTimeoutError::Disconnected) => return,
                }
            };
            if timed_out {
                while let Ok(c) = cmd_rx.try_recv() {
                    cmds.push(c);
                }
                let has_work = cmds.iter().any(|c| matches!(c, EngineCommand::Generate { .. } | EngineCommand::Load { .. } | EngineCommand::Unload { .. }));
                if !has_work {
                    let mut blocking = st.engine.kv_lanes_blocking_shrink();
                    blocking.sort_by_key(|&l| st.lane_last_used[l]);
                    let mut released_any = false;
                    for l in blocking {
                        let pos = st.pc.live[l].len();
                        let mut saved_or_ok = pos <= 1 || !st.lane_cacheable[l] || st.pc.has_snapshot_of(&st.pc.live[l]);
                        if !saved_or_ok {
                            st.engine.select_lane(l);
                            let coherent = st.drafter_pos[l] == Some(pos);
                            let mut slot = st.pc.take_payload(pos);
                            let _ = st.engine.free_snapshots(st.pc.drain_pool());
                            match st.engine.snapshot_state_opt(pos, &mut slot, coherent) {
                                Ok(()) => {
                                    let toks = st.pc.live[l].clone();
                                    st.pc.insert_as(l, pos, slot.unwrap(), crate::prefix_cache::SnapKind::Turn);
                                    if let Some(ref d) = st.lane_demand[l] {
                                        st.pc.set_demand(&toks, d);
                                    }
                                    let _ = st.engine.free_snapshots(st.pc.drain_pool());
                                    println!("[kv-elastic] idle shrink: offloaded lane {l} ({pos} tokens) to RAM prefix cache");
                                    saved_or_ok = true;
                                }
                                Err(e) => {
                                    if let Some(sn) = slot {
                                        let _ = st.engine.free_snapshot(sn);
                                    }
                                    eprintln!("[kv-elastic] idle shrink: snapshot of lane {l} ({pos} tokens) failed: {e}");
                                }
                            }
                        }
                        if saved_or_ok {
                            let _ = st.engine.kv_release(l, 0);
                            st.pc.invalidate(l);
                            st.drafter_pos[l] = None;
                            released_any = true;
                        }
                    }
                    if released_any || st.engine.kv_lanes_blocking_shrink().is_empty() {
                        if let Err(e) = st.engine.maybe_shrink_kv_pool() {
                            eprintln!("[kv-elastic] idle shrink failed: {e}");
                        }
                    }
                    st.idle_since = Some(Instant::now());
                    if cmds.is_empty() {
                        continue;
                    }
                }
            }
        } else {
            if let Some(st) = loaded.as_mut() {
                st.idle_since = None;
            }
            match cmd_rx.recv() {
                Ok(c) => cmds.push(c),
                Err(_) => return,
            }
        }
        while let Ok(c) = cmd_rx.try_recv() {
            cmds.push(c);
        }
        for cmd in cmds {
            match cmd {
                EngineCommand::Load { settings, reasoning_effort, reply_tx } => {
                    // Drop the existing LoadedEngine completely first, freeing 100% of VRAM.
                    drop_loaded_worker_state(&mut loaded, &mut queue, &shared);
                    if let Some(eff) = reasoning_effort.as_ref().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) {
                        *shared.reasoning_effort.write().unwrap() = Some(eff);
                    }
                    let gguf_disp = settings
                        .active_fitq_path()
                        .or(settings.gguf_path.as_ref())
                        .unwrap_or(&settings.model_dir)
                        .to_string_lossy()
                        .into_owned();
                    *shared.lifecycle.lock().unwrap() = ServerLifecycle::Loading {
                        gguf_path: gguf_disp,
                        dflash2_dir: settings.dflash2_dir.as_ref().map(|p| p.to_string_lossy().into_owned()),
                        max_ctx: settings.max_ctx,
                        kv_fmt: if settings.kv_v_q4 { "k8v4".into() } else { "fp8".into() },
                        spec: settings.spec,
                    };
                    let t0 = Instant::now();
                    match crate::settings::try_build_engine(&settings, settings.lanes) {
                        Ok(l) => {
                            let st = init_loaded_worker_state(l, &settings, t0.elapsed().as_secs_f64(), &shared);
                            let info = st.model_info.clone();
                            *shared.lifecycle.lock().unwrap() = ServerLifecycle::Ready { model_info: info.clone() };
                            *shared.hardware.lock().unwrap() = crate::webui::HardwareInfo::probe();
                            loaded = Some(st);
                            let _ = reply_tx.send(Ok(info));
                        }
                        Err(err) => {
                            eprintln!("[load-error] {err}");
                            *shared.lifecycle.lock().unwrap() = ServerLifecycle::Error(err.clone());
                            let _ = reply_tx.send(Err(err));
                        }
                    }
                }
                EngineCommand::UpdateMetadata {
                    profile_id,
                    reasoning_effort,
                    max_ctx,
                    reply_tx,
                } => {
                    let Some(st) = loaded.as_mut() else {
                        let _ = reply_tx.send(Err("engine is in standby".into()));
                        continue;
                    };
                    st.model_info.active_profile = profile_id;
                    st.model_info.reasoning_effort = reasoning_effort;
                    st.model_info.max_ctx = max_ctx;
                    let info = st.model_info.clone();
                    *shared.lifecycle.lock().unwrap() = ServerLifecycle::Ready { model_info: info.clone() };
                    let _ = reply_tx.send(Ok(info));
                }
                EngineCommand::Unload { reply_tx } => {
                    drop_loaded_worker_state(&mut loaded, &mut queue, &shared);
                    *shared.loaded_profile.lock().unwrap() = None;
                    *shared.lifecycle.lock().unwrap() = ServerLifecycle::Standby;
                    println!("[standby] model unloaded; VRAM freed");
                    let _ = reply_tx.send(json!({ "ok": true, "state": "standby" }));
                }
                EngineCommand::ExpertMap { ask, with_text, reply_tx } => {
                    let Some(st) = loaded.as_ref() else {
                        let _ = reply_tx.send(json!({"error": "engine is in standby", "state": "standby"}));
                        continue;
                    };
                    let busy = !queue.is_empty() || st.active.iter().any(|a| a.is_some());
                    let m = st.engine.expert_map(busy, ask.since);
                    let text = |id: u32| st.tok.decode(&[id]);
                    let mut v = crate::expert_map::json(&m, SERVED_MODEL_NAME, "inkling2", &ask, with_text.then_some(&text as &dyn Fn(u32) -> String));
                    if let Some((toks, tps, pure_tps)) = st.last_prefill_info {
                        v["prefill"] = json!({ "tokens": toks, "tok_s": tps, "pure_tok_s": pure_tps });
                    }
                    let _ = reply_tx.send(v);
                }
                EngineCommand::GetStats { reply_tx } => {
                    let Some(st) = loaded.as_ref() else {
                        let _ = reply_tx.send(json!({
                            "model": SERVED_MODEL_NAME,
                            "state": "standby",
                            "ready": false,
                            "vram_hit_rate_pct": 0.0,
                            "experts_vram_resident": { "prelude": 0, "loop_core": 0, "coda": 0, "total": 0 },
                        }));
                        continue;
                    };
                    let engine = &st.engine;
                    let is_fitq = engine.fitq_experts.is_some();
                    let is_gguf = engine.gguf_experts.is_some();
                    let is_resident = is_gguf || is_fitq;
                    let tel = engine.telemetry();
                    let (pre, core, coda) = if is_resident {
                        let e = engine.cfg.n_routed_experts;
                        let mut p = 0usize;
                        let mut lc = 0usize;
                        let mut c = 0usize;
                        for l in 0..engine.cfg.num_physical_layers {
                            if engine.cfg.is_loop_core_layer(l) {
                                lc += e;
                            } else if l < engine.cfg.loop_start_layer {
                                p += e;
                            } else {
                                c += e;
                            }
                        }
                        (p, lc, c)
                    } else {
                        engine.tide.scheduler.cache.count_vram_resident()
                    };
                    let ram = engine.tide.scheduler.cache.count_ram_resident();
                    let (disk_only, ram_in_flight, ram_dup) = engine.tide.scheduler.cache.ram_tier_breakdown();
                    let (nvfp4_slots, mxfp8_slots) = engine.tide.pool_slots();
                    let dxgi = engine.backend.resident_vram_info();
                    let vram_info = engine.backend.device_info().ok();
                    let pct = |h: u64, m: u64| {
                        let tot = h + m;
                        if tot == 0 { 100.0 } else { (h as f64 / tot as f64) * 100.0 }
                    };
                    let residency_probe = json!({
                        "nvfp4_slots": nvfp4_slots,
                        "mxfp8_slots": mxfp8_slots,
                        "disk_only_experts": disk_only,
                        "ram_in_flight_experts": ram_in_flight,
                        "ram_duplicate_experts": ram_dup,
                        "pool_bw_gbs": engine.tide.last_pool_bw_gbs,
                        "dxgi_usage_gib": dxgi.map(|(u, _)| u as f64 / (1024.0 * 1024.0 * 1024.0)),
                        "dxgi_budget_gib": dxgi.map(|(_, b)| b as f64 / (1024.0 * 1024.0 * 1024.0)),
                    });
                    let prefix_cache_json = json!({
                        "requests": st.pc.stats.requests,
                        "extend_hits": st.pc.stats.extend_hits,
                        "restore_hits": st.pc.stats.restore_hits,
                        "cross_restores": st.pc.stats.cross_restores,
                        "evictions": st.pc.stats.evictions,
                        "snapshot_tokens": st.pc.snapshot_tokens(),
                        "misses": st.pc.stats.misses,
                        "reused_tokens": st.pc.stats.reused_tokens,
                        "prefilled_tokens": st.pc.stats.prefilled_tokens,
                        "snapshots_taken": st.pc.stats.snapshots_taken,
                        "snapshot_positions": st.pc.snapshot_positions(),
                        "live_tokens": st.pc.live.iter().map(|l| l.len()).collect::<Vec<_>>(),
                        "snapshot_mib": engine.snapshot_bytes() as f64 / (1024.0 * 1024.0),
                    });
                    let mut stats = json!({
                        "model": SERVED_MODEL_NAME,
                        "state": "ready",
                        "ready": true,
                        "mode": if is_fitq { "fitq_100pct_vram" } else if is_gguf { "gguf_100pct_vram" } else { "tidelm_adaptive" },
                        "gguf_pool_gib": engine
                            .gguf_experts
                            .as_ref()
                            .map(|g| g.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0))
                            .or_else(|| engine.fitq_experts.as_ref().map(|f| f.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0))),
                        "rescue_policy": format!("{:?}", engine.tide.scheduler.tide_cfg.rescue_policy),
                        "last_prefill_tok_s": st.last_prefill_tok_s,
                        "last_decode_tok_s": st.last_decode_tok_s,
                        "last_req": st.last_req_probe,
                        "lanes": {
                            "count": st.n_lanes,
                            "active": st.active.iter().filter(|a| a.is_some()).count(),
                            "queued": queue.len(),
                            "ctx": (0..st.n_lanes).map(|l| engine.lane_max_seq(l)).collect::<Vec<_>>(),
                        },
                        "vram_hit_rate_pct": if is_resident { 100.0 } else { tel.total_vram_hit_rate() * 100.0 },
                        "prelude_hit_rate_pct": if is_resident { 100.0 } else { pct(tel.vram_hits_prelude, tel.vram_misses_prelude) },
                        "loop_core_hit_rate_pct": if is_resident { 100.0 } else { pct(tel.vram_hits_loop, tel.vram_misses_loop) },
                        "coda_hit_rate_pct": if is_resident { 100.0 } else { pct(tel.vram_hits_coda, tel.vram_misses_coda) },
                        "stage1_sync_rescues": tel.stage1_sync_rescues,
                        "stage1_async_promotions": tel.stage1_async_promotions,
                        "stage1_skipped_tail_misses": tel.stage1_skipped_tail_misses,
                        "stage2_disk_reads": tel.stage2_disk_reads,
                        "rescue_disk_reads": tel.rescue_disk_reads,
                        "stage1_bytes_transferred": tel.stage1_bytes_transferred,
                        "routed_weight_total": tel.routed_weight_total,
                        "routed_weight_skipped": tel.routed_weight_skipped,
                        "prefill_weight_total": tel.prefill_weight_total,
                        "prefill_weight_skipped": tel.prefill_weight_skipped,
                        "decode_async_promotions": tel.decode_async_promotions,
                        "prompt_aware_swaps": tel.prompt_aware_swaps,
                        "experts_vram_resident": { "prelude": pre, "loop_core": core, "coda": coda, "total": pre + core + coda },
                        "experts_ram_warm": ram,
                        "residency_probe": residency_probe,
                        "rescue": crate::expert_map::rescue_json(&engine.tide.scheduler.rescue_snapshot()),
                        "kv_pool": engine.kv_pool_info().map(|(pages, free, per, _)| json!({"pages": pages, "free": free, "positions_per_page": per})),
                        "prefix_cache": prefix_cache_json,
                        "drafter": engine.drafter.as_ref().map(|d| d.kind_name()),
                        "kv_max_ctx": st.max_lane_ctx,
                        "kv_vram_gib": engine.kv_vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                        "vram_free_gib": vram_info.as_ref().map(|d| d.free_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)),
                        "vram_total_gib": vram_info.as_ref().map(|d| d.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)),
                    });
                    stats["ablate"] = json!({
                        "available": engine.has_ablation(),
                        "enabled": st.model_info.ablate_enabled,
                        "active": engine.ablation_enabled(),
                        "fitted_on": engine.ablation.as_ref().map(|a| a.fitted_on.as_str()),
                        "scale": engine.ablation.as_ref().map(|a| a.scale),
                        "n_steered": engine.ablation.as_ref().map(|a| a.n_steered),
                    });
                    let _ = reply_tx.send(stats);
                }
                EngineCommand::UpdateConfig {
                    rescue_policy,
                    rescue_budget,
                    rescue_zone_budgets,
                    loop_core_gate,
                    rescue_auto_gate,
                    rescue_auto_target,
                    async_per_token,
                    async_hysteresis,
                    reply_tx,
                } => {
                    let Some(st) = loaded.as_mut() else {
                        let _ = reply_tx.send(json!({"error": "engine is in standby"}));
                        continue;
                    };
                    let s = &mut st.engine.tide.scheduler;
                    if let Some(p) = rescue_policy {
                        s.tide_cfg.rescue_policy = p;
                    }
                    if let Some(b) = rescue_budget {
                        s.rescue_budget = b;
                    }
                    if let Some(z) = rescue_zone_budgets {
                        s.rescue_zone_budgets = Some(z);
                    }
                    if let Some(g) = loop_core_gate {
                        s.loop_core_gate = Some(g);
                    }
                    if rescue_policy.is_some() || loop_core_gate.is_some() || rescue_auto_gate.is_some() || rescue_auto_target.is_some() {
                        let mut auto = s.auto_gate();
                        if let Some(on) = rescue_auto_gate {
                            auto.enabled = on;
                        }
                        if let Some(t) = rescue_auto_target {
                            auto.target = t;
                        }
                        s.set_auto_gate(auto);
                    }
                    if let Some(a) = async_per_token {
                        s.tide_cfg.max_async_vram_promotions_per_token = a;
                    }
                    if let Some(h) = async_hysteresis {
                        s.async_hysteresis = h.max(1.0);
                    }
                    s.reset_rescue_window();
                    let _ = reply_tx.send(json!({
                        "ok": true,
                        "rescue_policy": format!("{:?}", s.tide_cfg.rescue_policy),
                        "rescue_zone_budgets": s.effective_zone_budgets(1),
                        "loop_core_gate": s.loop_core_gate,
                        "rescue_auto_gate": s.auto_gate().enabled,
                        "rescue_auto_target": s.auto_gate().target,
                        "async_per_token": s.tide_cfg.max_async_vram_promotions_per_token,
                        "async_hysteresis": s.async_hysteresis,
                        "rescue": crate::expert_map::rescue_json(&s.rescue_snapshot()),
                    }));
                }
                EngineCommand::SetAblate { enabled, reply_tx } => {
                    let Some(st) = loaded.as_mut() else {
                        let _ = reply_tx.send(Err((400, "No model is loaded (standby).".into())));
                        continue;
                    };
                    if !st.engine.has_ablation() {
                        let _ = reply_tx.send(Err((400, "No refusal-direction bank is loaded for this model.".into())));
                        continue;
                    }
                    if st.active.iter().any(|a| a.is_some()) {
                        let _ = reply_tx.send(Err((409, "Cannot toggle ablation while a generation is in progress; wait or press Stop.".into())));
                        continue;
                    }
                    st.model_info.ablate_enabled = enabled;
                    *shared.lifecycle.lock().unwrap() = ServerLifecycle::Ready {
                        model_info: st.model_info.clone(),
                    };
                    sync_engine_ablation_mode(
                        &mut st.engine,
                        &mut st.pc,
                        &mut st.drafter_pos,
                        st.n_lanes,
                        enabled,
                        "server default",
                    );
                    let ab = st.engine.ablation.as_ref().unwrap();
                    let _ = reply_tx.send(Ok(json!({
                        "ok": true,
                        "ablate_available": true,
                        "ablate_enabled": st.model_info.ablate_enabled,
                        "fitted_on": ab.fitted_on,
                        "scale": ab.scale,
                        "n_steered": ab.n_steered,
                    })));
                }
                EngineCommand::Generate { event_tx, .. } if loaded.is_none() => {
                    let _ = event_tx.send(StreamEvent::BadRequest {
                        code: "model_not_loaded",
                        message: "No model is loaded (server is in standby). Open the Web UI or POST /api/engine/load.".into(),
                    });
                }
                g @ EngineCommand::Generate { .. } => queue.push_back(g),
            }
        }

        if let Some(st) = loaded.as_mut() {
            step_loaded(st, &mut queue);
        }
    }
}

fn step_loaded(
    st: &mut LoadedWorkerState,
    queue: &mut std::collections::VecDeque<EngineCommand>,
) {
    let LoadedWorkerState {
        engine,
        tok,
        n_lanes,
        pc,
        vision,
        active,
        lane_demand,
        last_decode_tok_s,
        last_req_probe,
        last_prefill_tok_s,
        last_prefill_info,
        max_lane_ctx,
        batch_decode,
        fixed_spec_width,
        drafter_pos,
        drafter_per_lane,
        spec_resync_tokens,
        spec_pred_ema,
        spec_obs_ema,
        spec_draft_ema,
        spec_vbase_ema,
        batch_spec,
        batch_spec_rr,
        idle_shrink_secs: _,
        idle_since: _,
        lane_cacheable,
        lane_last_used,
        lane_use_tick,
        model_info,
    } = st;
    let n_lanes = *n_lanes;
    let max_lane_ctx = *max_lane_ctx;
    let batch_decode = *batch_decode;
    let fixed_spec_width = *fixed_spec_width;
    let drafter_per_lane = *drafter_per_lane;
    let spec_resync_tokens = *spec_resync_tokens;
    let batch_spec = *batch_spec;
    let set_drafter = |v: &mut Vec<Option<usize>>, lane: usize, pos: Option<usize>| {
        if !drafter_per_lane {
            v.iter_mut().for_each(|x| *x = None);
        }
        v[lane] = pos;
    };

        // Paged KV: lanes whose pages went to another lane no longer hold their sequence on the
        // device (their conversations live on in the prefix cache's snapshots).
        for l in engine.take_lost_lanes() {
            pc.invalidate(l);
        }
        // 2. Admission: at most one queued request per round (its prefill pauses the others).
        if let Some(EngineCommand::Generate { ablate, .. }) = queue.front() {
            let want = ablate.unwrap_or(model_info.ablate_enabled);
            let need_ablate_switch = engine.has_ablation() && want != engine.ablation_enabled();
            let free: Vec<usize> = (0..n_lanes).filter(|&l| active[l].is_none()).collect();
            if !(need_ablate_switch && active.iter().any(|a| a.is_some())) && !free.is_empty() {
                let Some(EngineCommand::Generate {
                    prompt_text,
                    is_chat,
                    forced_tool,
                    single_tool_call,
                    max_tokens,
                    sampling,
                    stop_strings,
                    cache_prompt,
                    learn_routing,
                    ablate,
                    disallow_tool_calls,
                    tool_loop_break_note,
                    images,
                    event_tx,
                }) = queue.pop_front()
                else {
                    unreachable!()
                };
                let want = ablate.unwrap_or(model_info.ablate_enabled);
                if engine.has_ablation() && want != engine.ablation_enabled() {
                    sync_engine_ablation_mode(
                        engine,
                        pc,
                        drafter_pos,
                        n_lanes,
                        want,
                        if ablate.is_some() { "per-request override" } else { "restore server default" },
                    );
                }
                // A chat prompt's caller text is guarded: control tokens typed or quoted in a
                // message (a fetched page showing the chat template) stay plain text.
                let ids = if is_chat { tok.encode_guarded(&prompt_text, chat_format::TEXT_GUARD) } else { tok.encode(&prompt_text) };
                let (prompt_ids, image_starts, image_err) = match expand_images(ids, &images) {
                    Ok((ids, starts)) => (ids, starts, None),
                    Err(e) => (Vec::new(), Vec::new(), Some(e)),
                };
                let image_err = image_err.or_else(|| {
                    (!images.is_empty() && vision.is_none()).then(|| "image input is not available on this server (no vision tower in the checkpoint)".to_string())
                });
                if let Some(message) = image_err {
                    eprintln!("[bad-request] {message}");
                    let _ = event_tx.send(StreamEvent::BadRequest { code: "invalid_image", message });
                } else if prompt_ids.is_empty() {
                    let _ = event_tx.send(StreamEvent::BadRequest {
                        code: "invalid_prompt",
                        message: "empty prompt".into(),
                    });
                } else if prompt_ids.len() >= max_lane_ctx {
                    eprintln!("[reject] prompt length {} exceeds max_ctx {}", prompt_ids.len(), max_lane_ctx);
                    let _ = event_tx.send(StreamEvent::BadRequest {
                        code: "context_length_exceeded",
                        message: format!(
                            "This model's maximum context length is {} tokens. However, your messages resulted in {} tokens.",
                            max_lane_ctx,
                            prompt_ids.len()
                        ),
                    });
                } else {
                    let fits: Vec<usize> = free.iter().copied().filter(|&l| engine.lane_max_seq(l) > prompt_ids.len()).collect();
                    if fits.is_empty() {
                        // Only a busy (larger) lane can hold this prompt: wait for it.
                        queue.push_front(EngineCommand::Generate {
                            prompt_text,
                            is_chat,
                            forced_tool,
                            single_tool_call,
                            max_tokens,
                            sampling,
                            stop_strings,
                            cache_prompt,
                            learn_routing,
                            ablate,
                            disallow_tool_calls,
                            tool_loop_break_note,
                            images,
                            event_tx,
                        });
                    } else {
                        let (lane, mut plan) = if cache_prompt {
                            pc.best_lane(&fits, &prompt_ids).unwrap()
                        } else {
                            (fits[0], PrefixPlan::Reset)
                        };
                        // The drafter holds one conversation's state. If another request ran in
                        // between (or two decoded at once), it is out of step with this lane, the
                        // whole request would decode a token at a time, and so would every later
                        // turn (their snapshots carry no drafter state either). So resume from the
                        // longest snapshot that does hold the drafter's state, or from the start,
                        // when that costs at most SMALLTIDE_SPEC_RESYNC_TOKENS more prompt tokens.
                        if cache_prompt && engine.drafter.is_some() && spec_resync_tokens > 0 {
                            let in_step = match &plan {
                                PrefixPlan::Reset => true,
                                PrefixPlan::Extend { from } => drafter_pos[lane].is_some_and(|dp| *from == dp || (dp <= 1024 && *from <= dp)),
                                PrefixPlan::Restore { snap_idx, .. } => pc.snapshot(*snap_idx).drafter_valid,
                            };
                            if !in_step {
                                let alt = pc.plan_restore_where(lane, &prompt_ids, |sn| sn.drafter_valid).unwrap_or(PrefixPlan::Reset);
                                let have = PrefixCache::<SeqSnapshot>::plan_reuse(&plan);
                                let extra = have.saturating_sub(PrefixCache::<SeqSnapshot>::plan_reuse(&alt));
                                if extra <= spec_resync_tokens {
                                    eprintln!("[spec] lane {lane}: the drafter is out of step with this conversation; reading {extra} more prompt tokens again to bring it back");
                                    plan = alt;
                                } else {
                                    eprintln!("[spec] lane {lane}: the drafter is out of step with this conversation and bringing it back would mean reading {extra} prompt tokens again (limit {spec_resync_tokens}): this request decodes a token at a time");
                                }
                            }
                        }
                        // Prompt-aware loading: the conversation's remembered routing (the
                        // snapshot it restores, or this lane's live conversation it extends).
                        let memory: Option<Vec<f32>> = match &plan {
                            PrefixPlan::Restore { snap_idx, .. } => pc.snapshot_demand(*snap_idx).map(|d| d.to_vec()),
                            PrefixPlan::Extend { .. } => lane_demand[lane].clone(),
                            PrefixPlan::Reset => None,
                        };
                        engine.select_lane(lane);
                        engine.set_lane_pinned(lane, true);
                        lane_cacheable[lane] = cache_prompt;
                        *lane_use_tick += 1;
                        lane_last_used[lane] = *lane_use_tick;
                        let _ = engine.tide.scheduler.cache.take_lane_demand(lane);
                        if let Some(d) = &memory {
                            let _ = engine.anticipate(d);
                        }
                        let drafter_coherent_in = engine.drafter.is_some()
                            && match &plan {
                                PrefixPlan::Reset => true,
                                PrefixPlan::Extend { from } => drafter_pos[lane].is_some_and(|dp| *from == dp || (dp <= 1024 && *from <= dp)),
                                PrefixPlan::Restore { snap_idx, .. } => pc.snapshot(*snap_idx).drafter_valid,
                            };
                        let _ = event_tx.send(StreamEvent::Admitted);
                        if let Some(req) = admit(
                            engine, tok, pc, lane, plan, prompt_ids, is_chat, forced_tool,
                            single_tool_call, max_tokens, sampling, stop_strings, cache_prompt, learn_routing,
                            disallow_tool_calls, tool_loop_break_note,
                            drafter_coherent_in, event_tx, last_prefill_tok_s, last_prefill_info,
                            vision.as_ref(), &images, &image_starts,
                        ) {
                            if engine.drafter.is_some() {
                                set_drafter(drafter_pos, lane, drafter_coherent_in.then_some(req.pos));
                            }
                            let mut req = req;
                            if req.accept(tok, engine.lane_max_seq(lane)) {
                                // Run post-prefill expert rebalance AFTER emitting Token 1 to the
                                // client so it does not inflate TTFT (~50-100 ms faster first token).
                                let reb_swaps: usize = std::env::var("SMALLTIDE_REBALANCE_SWAPS")
                                    .ok()
                                    .and_then(|v| v.trim().parse().ok())
                                    .unwrap_or(128);
                                if reb_swaps > 0 {
                                    let _ = engine.rebalance_after_prefill(reb_swaps);
                                }
                                active[lane] = Some(req);
                            } else {
                                let (tps, probe) = finish_req(engine, pc, lane_demand, req);
                                *last_decode_tok_s = tps;
                                *last_req_probe = Some(probe);
                            }
                        } else {
                            drafter_pos[lane] = None;
                            engine.set_lane_pinned(lane, false);
                        }
                        for l in engine.take_lost_lanes() {
                            pc.invalidate(l);
                        }
                    }
                }
            }
        }

        // 2b. Thinking-loop escape: if any active lane tripped the loop detector inside
        // `<|content_thinking|>`, inject `<|end_message|><|message_model|><|content_text|>` so
        // the model exits the thinking loop cleanly and writes a final answer instead of looping.
        for l in 0..n_lanes {
            let Some(hit) = active[l].as_mut().and_then(|r| r.pending_thinking_exit.take()) else {
                continue;
            };
            let req = active[l].as_mut().unwrap();
            let bridge = [
                req.next_tok,
                chat_format::TOK_END_MESSAGE,
                chat_format::TOK_MESSAGE_MODEL,
                chat_format::TOK_CONTENT_TEXT,
            ];
            let end_pos = req.pos + bridge.len();
            eprintln!(
                "[loop-detect] lane {l}: thinking loop ({hit:?}) at {} generated tokens — force-exiting thinking block",
                req.generated.len()
            );
            req.thinking_loop_exited = true;
            req.loop_scan_start = req.generated.len();
            req.sampling.repetition_penalty = req.sampling.repetition_penalty.max(1.12);
            drafter_pos[l] = None;
            let ok_kv = end_pos < engine.lane_max_seq(l)
                && matches!(engine.kv_reserve(l, end_pos), Ok(true));
            for lost in engine.take_lost_lanes() {
                pc.invalidate(lost);
            }
            let mut done = !ok_kv;
            if !done {
                for &ctl in &bridge[1..] {
                    let evs = req.parser.feed(ctl, b"", true);
                    if !req.emit(evs) {
                        done = true;
                        break;
                    }
                }
            }
            if !done {
                engine.select_lane(l);
                if let Err(e) = engine.prefill(&bridge, req.pos, true) {
                    let _ = req.event_tx.send(StreamEvent::Error(engine_error("thinking-exit prefill error", &e.to_string())));
                    pc.invalidate(l);
                    done = true;
                } else {
                    pc.live[l].extend_from_slice(&bridge);
                    req.pos = end_pos;
                    match engine.sample_next_token(&req.sampling, &req.generated) {
                        Ok(t) => {
                            req.next_tok = t;
                            if !req.accept(&tok, engine.lane_max_seq(l)) {
                                done = true;
                            }
                        }
                        Err(e) => {
                            let _ = req.event_tx.send(StreamEvent::Error(engine_error("thinking-exit sample error", &e.to_string())));
                            done = true;
                        }
                    }
                }
            }
            if done {
                let mut req = active[l].take().unwrap();
                if !ok_kv {
                    req.finish_reason = "stop";
                }
                let (tps, probe) = finish_req(engine, pc, lane_demand, req);
                *last_decode_tok_s = tps;
                *last_req_probe = Some(probe);
            }
        }

        // 3. Decode: one token for every active lane - one batched pass when several are active.
        // Paged KV: back each lane's next position first; a lane the pool cannot hold any more
        // ends its request (finish_reason "length").
        for l in 0..n_lanes {
            let Some(req) = active[l].as_ref() else { continue };
            match engine.kv_reserve(l, req.pos + 1) {
                Ok(true) => {}
                Ok(false) => {
                    eprintln!("[kv] lane {l}: the KV pool cannot hold position {} - request ends (length)", req.pos + 1);
                    let req = active[l].take().unwrap();
                    let (tps, probe) = finish_req(engine, pc, lane_demand, req);
                    *last_decode_tok_s = tps;
                    *last_req_probe = Some(probe);
                }
                Err(e) => {
                    let msg = engine_error("kv reserve", &e.to_string());
                    let req = active[l].take().unwrap();
                    let _ = req.event_tx.send(StreamEvent::Error(msg));
                    pc.invalidate(l);
                    let (tps, probe) = finish_req(engine, pc, lane_demand, req);
                    *last_decode_tok_s = tps;
                    *last_req_probe = Some(probe);
                }
            }
        }
        for l in engine.take_lost_lanes() {
            pc.invalidate(l);
        }
        let act: Vec<usize> = (0..n_lanes).filter(|&l| active[l].is_some()).collect();
        // Multi-lane Batched Speculative Verify: run all active lanes together in one shared
        // forward pass (up to 8 total rows, e.g. 2x4, 3x[3,3,2], 4x2), sharing every dense weight
        // read, MoE expert read, and rescued expert across concurrent users.
        if act.len() >= 2
            && act.len() <= smalltide_model_inkling2::engine::MAX_BATCH_ROWS
            && batch_decode
            && batch_spec
            && drafter_per_lane
            && engine.drafter_is_dflash2()
            && act.iter().any(|&l| {
                let r = active[l].as_ref().unwrap();
                drafter_pos[l] == Some(r.pos) && r.pos + 2 <= engine.lane_max_seq(l)
            })
        {
            let k = act.len();
            let mut widths = vec![1usize; k];
            let mut budget = smalltide_model_inkling2::engine::MAX_BATCH_ROWS - k;
            let spec_indices: Vec<usize> = (0..k)
                .filter(|&i| {
                    let l = act[i];
                    let r = active[l].as_ref().unwrap();
                    drafter_pos[l] == Some(r.pos) && r.pos + 2 <= engine.lane_max_seq(l)
                })
                .collect();
            let max_w_cap = fixed_spec_width.unwrap_or(8).min(8);
            let mut rr = *batch_spec_rr % spec_indices.len().max(1);
            *batch_spec_rr = batch_spec_rr.wrapping_add(1);
            while budget > 0 {
                let mut progressed = false;
                for step in 0..spec_indices.len() {
                    if budget == 0 {
                        break;
                    }
                    let i = spec_indices[(rr + step) % spec_indices.len()];
                    let l = act[i];
                    let r = active[l].as_ref().unwrap();
                    let lane_cap = (engine.lane_max_seq(l) - r.pos).min(max_w_cap);
                    if widths[i] < lane_cap {
                        widths[i] += 1;
                        budget -= 1;
                        progressed = true;
                    }
                }
                if !progressed {
                    break;
                }
                rr = (rr + 1) % spec_indices.len().max(1);
            }
            for i in 0..k {
                let l = act[i];
                let r_pos = active[l].as_ref().unwrap().pos;
                while widths[i] >= 2 && !matches!(engine.kv_reserve(l, r_pos + widths[i]), Ok(true)) {
                    widths[i] -= 1;
                }
            }
            for lost in engine.take_lost_lanes() {
                pc.invalidate(lost);
            }

            let td = Instant::now();
            // Batch-draft all speculative lanes together in ONE shared weight read of DFlash 2 + unembed!
            let mut draft_reqs: Vec<smalltide_model_inkling2::dflash2::DraftLaneReq> = Vec::with_capacity(k);
            let mut draft_slot_for: Vec<Option<usize>> = vec![None; k];
            for i in 0..k {
                let l = act[i];
                let req = active[l].as_ref().unwrap();
                if widths[i] >= 2 && drafter_pos[l] == Some(req.pos) {
                    let draft_temp = if req.sampling.temperature > 0.0
                        && (req.sampling.repetition_penalty - 1.0).abs() < 1e-6
                    {
                        req.sampling.temperature
                    } else {
                        0.0
                    };
                    draft_slot_for[i] = Some(draft_reqs.len());
                    draft_reqs.push(smalltide_model_inkling2::dflash2::DraftLaneReq {
                        lane: l,
                        anchor: req.next_tok,
                        pos: req.pos,
                        n_draft: widths[i] - 1,
                        temperature: draft_temp,
                    });
                }
            }
            let batched_props = if draft_reqs.is_empty() {
                Ok(Vec::new())
            } else {
                engine.draft_proposals_batch(&draft_reqs)
            };
            let mut blocks: Vec<Vec<u32>> = Vec::with_capacity(k);
            let mut q_dists: Vec<Vec<Option<Vec<(u32, f32)>>>> = Vec::with_capacity(k);
            let mut slices: Vec<smalltide_model_inkling2::prefill::VerifySlice> = Vec::with_capacity(k);
            let mut all_tokens: Vec<u32> = Vec::with_capacity(smalltide_model_inkling2::engine::MAX_BATCH_ROWS);
            let mut ingest_flags: Vec<bool> = Vec::with_capacity(k);
            let mut next_hist_row = 0usize;

            let mut props_vec = match batched_props {
                Ok(v) => Some(v),
                Err(e) => {
                    eprintln!("[spec-batch] batched draft failed ({e}); falling back to width 1");
                    None
                }
            };
            for i in 0..k {
                let l = act[i];
                let (anchor, r_pos) = {
                    let req = active[l].as_ref().unwrap();
                    (req.next_tok, req.pos)
                };
                let mut block = vec![anchor];
                let mut qd = Vec::new();
                let mut w = widths[i];
                let mut coherent = drafter_pos[l] == Some(r_pos);
                if let Some(ds) = draft_slot_for[i] {
                    if let Some(pv) = props_vec.as_mut() {
                        for prop in std::mem::take(&mut pv[ds]) {
                            block.push(prop.token);
                            qd.push(prop.q_dist);
                        }
                    } else {
                        w = 1;
                        coherent = false;
                        drafter_pos[l] = None;
                    }
                } else {
                    w = 1;
                }
                let row_off = all_tokens.len();
                let hist_off = if w >= 2 {
                    let h0 = next_hist_row;
                    next_hist_row += 3 + w;
                    Some(h0)
                } else {
                    None
                };
                all_tokens.extend_from_slice(&block);
                blocks.push(block);
                q_dists.push(qd);
                ingest_flags.push(coherent);
                slices.push(smalltide_model_inkling2::prefill::VerifySlice {
                    lane: l,
                    pos0: r_pos,
                    row_off,
                    width: w,
                    hist_off,
                });
            }
            let dt_d = td.elapsed().as_secs_f64() * 1000.0;

            let all_greedy = act.iter().all(|&l| {
                let s = &active[l].as_ref().unwrap().sampling;
                s.temperature <= 0.0 && (s.repetition_penalty - 1.0).abs() < 1e-6
            });
            let tv = Instant::now();
            let vres: std::result::Result<Vec<(usize, u32)>, (&'static str, String)> =
                match engine.verify_batch(&all_tokens, &slices, all_greedy) {
                    Err(e) => Err(("verify_batch forward error", e.to_string())),
                    Ok(()) => {
                        let b_refs: Vec<&[u32]> = blocks.iter().map(Vec::as_slice).collect();
                        let q_refs: Vec<&[Option<Vec<(u32, f32)>>]> = q_dists.iter().map(Vec::as_slice).collect();
                        let p_refs: Vec<&SamplingParams> = act.iter().map(|&l| &active[l].as_ref().unwrap().sampling).collect();
                        let r_refs: Vec<&[u32]> = act.iter().map(|&l| active[l].as_ref().unwrap().generated.as_slice()).collect();
                        engine
                            .verify_batch_sample(&slices, &b_refs, &q_refs, &p_refs, &r_refs)
                            .map_err(|e| ("verify_batch sample error", e.to_string()))
                    }
                };
            match vres {
                Err((what, e)) => {
                    for &l in &act {
                        let req = active[l].take().unwrap();
                        let _ = req.event_tx.send(StreamEvent::Error(engine_error(what, &e)));
                        pc.invalidate(l);
                        drafter_pos[l] = None;
                        let (tps, probe) = finish_req(engine, pc, lane_demand, req);
                        *last_decode_tok_s = tps;
                        *last_req_probe = Some(probe);
                    }
                }
                Ok(outcomes) => {
                    let mut mask = 0u64;
                    let mut keeps = Vec::with_capacity(k);
                    for (si, &(c, _)) in outcomes.iter().enumerate() {
                        let keep = c + 1;
                        keeps.push(keep);
                        for j in 0..keep {
                            mask |= 1u64 << (slices[si].row_off + j);
                        }
                    }
                    engine.commit_batch_row_mask(mask, all_tokens.len());
                    if let Err(e) = engine.post_batch_tide_step() {
                        let _ = engine_error("post verify_batch tide step", &e.to_string());
                    }
                    let rewind_res = engine.verify_batch_rewind(&slices, &keeps, &ingest_flags);
                    let dt_v = tv.elapsed().as_secs_f64() * 1000.0;
                    if let Err(e) = rewind_res {
                        for &l in &act {
                            let req = active[l].take().unwrap();
                            let _ = req.event_tx.send(StreamEvent::Error(engine_error("verify_batch rewind error", &e.to_string())));
                            pc.invalidate(l);
                            drafter_pos[l] = None;
                            let (tps, probe) = finish_req(engine, pc, lane_demand, req);
                            *last_decode_tok_s = tps;
                            *last_req_probe = Some(probe);
                        }
                    } else {
                        for (si, &l) in act.iter().enumerate() {
                            let (c, next_tok) = outcomes[si];
                            let lane_max = engine.lane_max_seq(l);
                            let req = active[l].as_mut().unwrap();
                            req.t_steps = (req.t_steps.0 + 1, req.t_steps.1 + dt_d / k as f64, req.t_steps.2 + dt_v);
                            pc.live[l].extend_from_slice(&blocks[si][..=c]);
                            req.pos += c + 1;
                            req.tap_row = slices[si].row_off + c;
                            if ingest_flags[si] {
                                drafter_pos[l] = Some(req.pos);
                            }
                            let mut done = false;
                            for &t in &blocks[si][1..=c] {
                                req.next_tok = t;
                                if !req.accept(tok, lane_max) {
                                    done = true;
                                    break;
                                }
                            }
                            if !done {
                                req.next_tok = next_tok;
                                if !req.accept(tok, lane_max) {
                                    done = true;
                                }
                            }
                            if done {
                                let req = active[l].take().unwrap();
                                let (tps, probe) = finish_req(engine, pc, lane_demand, req);
                                *last_decode_tok_s = tps;
                                *last_req_probe = Some(probe);
                            }
                        }
                    }
                }
            }
            return;
        }
        if act.len() >= 2 && batch_decode {
            // A batched round feeds no drafter: these lanes' contexts fall behind.
            for &l in &act {
                drafter_pos[l] = None;
            }
            let rows: Vec<(usize, u32, usize)> = act
                .iter()
                .map(|&l| {
                    let r = active[l].as_ref().unwrap();
                    (l, r.next_tok, r.pos)
                })
                .collect();
            let fwd = engine.forward_batch(&rows);
            let mut sampled: Vec<std::result::Result<u32, String>> = Vec::with_capacity(act.len());
            if let Err(e) = &fwd {
                sampled.extend(act.iter().map(|_| Err(format!("decode error: {e}"))));
            } else {
                for (i, &l) in act.iter().enumerate() {
                    let req = active[l].as_mut().unwrap();
                    pc.live[l].push(req.next_tok);
                    req.pos += 1;
                    sampled.push(engine.sample_batch_row(i, l, &req.sampling, &req.generated).map_err(|e| format!("sample error: {e}")));
                }
                let _ = engine.post_batch_tide_step();
            }
            for (&l, res) in act.iter().zip(sampled) {
                let req = active[l].as_mut().unwrap();
                let done = match res {
                    Ok(t) => {
                        req.next_tok = t;
                        !req.accept(tok, engine.lane_max_seq(l))
                    }
                    Err(msg) => {
                        let _ = req.event_tx.send(StreamEvent::Error(engine_error("decode", &msg)));
                        pc.invalidate(l);
                        true
                    }
                };
                if done {
                    let req = active[l].take().unwrap();
                    let (tps, probe) = finish_req(engine, pc, lane_demand, req);
                    *last_decode_tok_s = tps;
                    *last_req_probe = Some(probe);
                }
            }
            return;
        }
        // Single-lane speculative decoding (greedy & stochastic rejection sampling) when DSpark is coherent.
        if act.len() == 1 && engine.drafter.is_some() {
            let l = act[0];
            let can_spec = active[l].as_ref().is_some_and(|req| {
                drafter_pos[l] == Some(req.pos)
                    && req.pos + 2 <= engine.lane_max_seq(l)
            });
            if can_spec {
                let req_pos = active[l].as_ref().unwrap().pos;
                let mut max_w = (engine.lane_max_seq(l) - req_pos).min(8);
                while max_w >= 2 && !matches!(engine.kv_reserve(l, req_pos + max_w), Ok(true)) {
                    max_w -= 1;
                }
                for lost in engine.take_lost_lanes() {
                    pc.invalidate(lost);
                }
                if max_w >= 2 {
                    engine.select_lane(l);
                    let req = active[l].as_mut().unwrap();
                    let n_draft = fixed_spec_width.map(|w| w.min(max_w) - 1).unwrap_or(max_w - 1);
                    let draft_temp = if req.sampling.temperature > 0.0
                        && (req.sampling.repetition_penalty - 1.0).abs() < 1e-6
                    {
                        req.sampling.temperature
                    } else {
                        0.0
                    };
                    let td = Instant::now();
                    let step_res = engine.draft_proposals(req.next_tok, req.pos, req.tap_row, n_draft, draft_temp);
                    let dt_d = td.elapsed().as_secs_f64() * 1000.0;
                    let mut done = false;
                    match step_res {
                        Err(e) => {
                            let _ = req.event_tx.send(StreamEvent::Error(engine_error("draft error", &e.to_string())));
                            pc.invalidate(l);
                            drafter_pos[l] = None;
                            done = true;
                        }
                        Ok(draft_props) => {
                            *spec_draft_ema = 0.8 * *spec_draft_ema + 0.2 * dt_d;
                            let calib = (*spec_obs_ema / spec_pred_ema.max(0.5)).clamp(0.25, 1.80);
                            let mut probs = [0.0f64; 7];
                            for (k, prop) in draft_props.iter().enumerate() {
                                probs[k] = (1.0 / (1.0 + (-(prop.margin as f64)).exp()) * calib).clamp(0.05, 0.98);
                            }
                            let spec_width = fixed_spec_width.map(|w| w.min(max_w)).unwrap_or_else(|| {
                                let (mut best_w, mut best_rate, mut surv, mut exp_toks) = (2usize, 0.0f64, 1.0f64, 1.0f64);
                                for w in 2..=max_w {
                                    surv *= probs[w - 2];
                                    exp_toks += surv;
                                    let cost = *spec_draft_ema + *spec_vbase_ema + 2.3 * (w - 1) as f64;
                                    let rate = exp_toks / cost;
                                    if rate > best_rate {
                                        best_rate = rate;
                                        best_w = w;
                                    }
                                }
                                best_w
                            });
                            let n = spec_width - 1;
                            let mut block = Vec::with_capacity(spec_width);
                            block.push(req.next_tok);
                            let mut q_dists = Vec::with_capacity(n);
                            for prop in &draft_props[..n] {
                                block.push(prop.token);
                                q_dists.push(prop.q_dist.clone());
                            }
                            let greedy = req.sampling.temperature <= 0.0
                                && (req.sampling.repetition_penalty - 1.0).abs() < 1e-6;
                            let tv = Instant::now();
                            let vres: std::result::Result<(usize, u32), (&'static str, String)> =
                                match engine.verify_for_sampling(&block, req.pos, greedy) {
                                    Err(e) => Err(("verify forward error", e.to_string())),
                                    Ok(()) => engine
                                        .verify_sample_with_q(&block, &q_dists, &req.sampling, &req.generated)
                                        .map_err(|e| ("verify sample error", e.to_string())),
                                };
                            match vres {
                                Err((what, e)) => {
                                    let _ = req.event_tx.send(StreamEvent::Error(engine_error(what, &e)));
                                    pc.invalidate(l);
                                    drafter_pos[l] = None;
                                    done = true;
                                }
                                Ok((c, next_tok)) => {
                                    // Read back batch_route_log BEFORE verify_rewind queues drafter_ingest +
                                    // sconv_rewind: compute_stream is already idle from verify_sample, so
                                    // post_batch_tide_step avoids waiting behind drafter_ingest/sconv_rewind,
                                    // and those kernels overlap token streaming and chain into draft_with_margins.
                                    engine.commit_batch_rows(c + 1);
                                    if let Err(e) = engine.post_batch_tide_step() {
                                        let _ = engine_error("post verify tide step", &e.to_string());
                                    }
                                    if let Err(e) = engine.verify_rewind(spec_width, c + 1) {
                                        let _ = req.event_tx.send(StreamEvent::Error(engine_error("verify rewind error", &e.to_string())));
                                        pc.invalidate(l);
                                        drafter_pos[l] = None;
                                        done = true;
                                    } else {
                                        let dt_v = tv.elapsed().as_secs_f64() * 1000.0;
                                        req.t_steps = (req.t_steps.0 + 1, req.t_steps.1 + dt_d, req.t_steps.2 + dt_v);
                                        *spec_vbase_ema = 0.85 * *spec_vbase_ema + 0.15 * (dt_v - 2.3 * n as f64).clamp(10.0, 30.0);
                                        let eval_n = (c + 1).min(n);
                                        let pred_sum: f64 = (0..eval_n)
                                            .map(|k| 1.0 / (1.0 + (-(draft_props[k].margin as f64)).exp()))
                                            .sum();
                                        *spec_pred_ema = 0.85 * *spec_pred_ema + pred_sum;
                                        *spec_obs_ema = 0.85 * *spec_obs_ema + c as f64;
                                        pc.live[l].extend_from_slice(&block[..=c]);
                                        req.pos += c + 1;
                                        req.tap_row = c;
                                        drafter_pos[l] = Some(req.pos);
                                        let lane_max = engine.lane_max_seq(l);
                                        for &t in &block[1..=c] {
                                            req.next_tok = t;
                                            if !req.accept(tok, lane_max) {
                                                done = true;
                                                break;
                                            }
                                        }
                                        if !done {
                                            req.next_tok = next_tok;
                                            if !req.accept(tok, lane_max) {
                                                done = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if done {
                        let req = active[l].take().unwrap();
                        let (tps, probe) = finish_req(engine, pc, lane_demand, req);
                        *last_decode_tok_s = tps;
                        *last_req_probe = Some(probe);
                    }
                    return;
                }
            }
        }

        for l in 0..n_lanes {
            let Some(req) = active[l].as_mut() else { continue };
            drafter_pos[l] = None;
            engine.select_lane(l);
            let mut done = false;
            let t_one = Instant::now();
            if let Err(e) = engine.forward_token(req.next_tok, req.pos, false, true) {
                let _ = req.event_tx.send(StreamEvent::Error(engine_error("decode error", &e.to_string())));
                pc.invalidate(l);
                done = true;
            } else {
                pc.live[l].push(req.next_tok);
                req.pos += 1;
                let sampled = engine.sample_next_token(&req.sampling, &req.generated);
                let _ = engine.post_decode_tide_step();
                req.t_single = (req.t_single.0 + 1, req.t_single.1 + t_one.elapsed().as_secs_f64() * 1000.0);
                match sampled {
                    Ok(t) => {
                        req.next_tok = t;
                        if !req.accept(&tok, engine.lane_max_seq(l)) {
                            done = true;
                        }
                    }
                    Err(e) => {
                        let _ = req.event_tx.send(StreamEvent::Error(engine_error("sample error", &e.to_string())));
                        done = true;
                    }
                }
            }
            if done {
                let req = active[l].take().unwrap();
                let (tps, probe) = finish_req(engine, pc, lane_demand, req);
                *last_decode_tok_s = tps;
                *last_req_probe = Some(probe);
            }
        }
}

/// Prefills a request's prompt on `lane` (reusing the prefix cache per `plan`) and samples its
/// first token. `None` if it failed (the error was sent to the client).
#[allow(clippy::too_many_arguments)]
fn admit(
    engine: &mut Inkling2Engine<HipBackend>,
    tok: &BpeTokenizer,
    pc: &mut PrefixCache<SeqSnapshot>,
    lane: usize,
    plan: PrefixPlan,
    prompt_ids: Vec<u32>,
    is_chat: bool,
    forced_tool: Option<String>,
    single_tool_call: bool,
    max_tokens: usize,
    sampling: SamplingParams,
    stop_strings: Vec<String>,
    cache_prompt: bool,
    learn_routing: bool,
    disallow_tool_calls: bool,
    tool_loop_break_note: Option<String>,
    drafter_coherent: bool,
    event_tx: Sender<StreamEvent>,
    last_prefill_tok_s: &mut f64,
    last_prefill_info: &mut Option<(usize, f64, f64)>,
    vision: Option<&smalltide_model_inkling2::vision::VisionTower>,
    images: &[crate::image::Prepared],
    image_starts: &[usize],
) -> Option<ActiveReq> {
    engine.select_lane(lane);
    let t_pf = Instant::now();
    if std::env::var_os("SMALLTIDE_PREFIX_DEBUG").is_some() {
        let cached = &pc.live[lane];
        let lcp = cached.iter().zip(&prompt_ids).take_while(|(a, b)| a == b).count();
        let show = |ids: &[u32]| -> String {
            let end = (lcp + 6).min(ids.len());
            format!("{:?}", ids[lcp.min(end)..end].iter().map(|&t| tok.decode(&[t])).collect::<Vec<_>>())
        };
        eprintln!(
            "[prefix] lane={lane} plan={plan:?} live={} prompt={} lcp={lcp} live_next={} prompt_next={}",
            cached.len(),
            prompt_ids.len(),
            show(cached),
            show(&prompt_ids)
        );
    }
    let t_restore = Instant::now();
    let rewind = match &plan {
        PrefixPlan::Extend { from } => Ok(*from),
        PrefixPlan::Restore { snap_idx, pos, global } => engine.restore_state(pc.snapshot(*snap_idx), *global).map(|_| *pos),
        PrefixPlan::Reset => engine.reset_sequence().map(|_| 0),
    };
    let restore_ms = t_restore.elapsed().as_secs_f64() * 1000.0;
    let reuse_len = match rewind {
        Ok(p) => p,
        Err(e) => {
            pc.invalidate(lane);
            let _ = event_tx.send(StreamEvent::Error(engine_error("prefix restore", &e.to_string())));
            return None;
        }
    };
    let elastic_init = engine.elastic_kv_initial_positions();
    if elastic_init > 0 && prompt_ids.len() + 2048 <= elastic_init {
        if let Err(e) = engine.maybe_shrink_kv_pool() {
            eprintln!("[kv-elastic] shrink warning: {e}");
        }
    }
    // Where the prompt first differs from what a lane last held: when that is well past the
    // reused prefix, the client rewrote earlier history and the tokens between were read again.
    let live_match = pc.longest_live_match(&prompt_ids);
    pc.rewound_to(lane, &plan, reuse_len);
    pc.touch_prefixes(&prompt_ids);
    eprintln!(
        "[prefix] lane {lane}: {} - reused {reuse_len} of {} prompt tokens{}",
        match &plan {
            PrefixPlan::Extend { .. } => "same conversation",
            PrefixPlan::Restore { global: true, .. } => "restored a snapshot from another conversation",
            PrefixPlan::Restore { .. } => "restored a snapshot",
            PrefixPlan::Reset => "no cached prefix",
        },
        prompt_ids.len(),
        if live_match > reuse_len + 256 && live_match + 1 < prompt_ids.len() {
            format!(" (the prompt matches the previous one up to token {live_match}; no snapshot there)")
        } else {
            String::new()
        }
    );

    // Images the prefill reaches (not wholly inside the reused prefix): the vision tower's rows
    // take their placeholders' places.
    let mut image_rows: Vec<(usize, Vec<f32>)> = Vec::new();
    for (i, (im, &start)) in images.iter().zip(image_starts).enumerate() {
        if start + im.tokens() <= reuse_len {
            continue;
        }
        let Some(tower) = vision else { continue };
        match engine.vision_encode(tower, &im.patches, im.rows, im.cols) {
            Ok((rows, st)) => {
                eprintln!(
                    "[vision] lane {lane}: image {} of {}: {} x {} = {} tokens at position {start}, encoded in {:.0} ms ({:.0} MB of VRAM for the encode)",
                    i + 1,
                    images.len(),
                    im.rows,
                    im.cols,
                    st.tokens,
                    st.ms,
                    st.device_bytes as f64 / 1e6
                );
                image_rows.push((start, rows));
            }
            Err(e) => {
                pc.invalidate(lane);
                let _ = event_tx.send(StreamEvent::Error(engine_error("image encode", &e.to_string())));
                return None;
            }
        }
    }
    engine.set_image_rows(image_rows);

    // Snapshot points: the first user-message boundary (shared system/tool prefix) and one
    // token before the prompt end (the last token is always re-processed, so this serves exact
    // repeats and follow-up turns alike). Prefill runs in segments so each snapshot lands
    // exactly on its point.
    let end = prompt_ids.len();
    let mut points: Vec<usize> = Vec::new();
    let shared_point = prompt_ids.iter().position(|&t| t == TOK_MESSAGE_USER);
    if let Some(bd) = shared_point {
        if bd > reuse_len && bd >= 16 {
            points.push(bd);
        }
    }
    // The turn's anchor: the start of the last user message. A client that rewrites what follows
    // it between the requests of one turn (a replaced screenshot, an edited reply) resumes here.
    let anchor_point = prompt_ids.iter().rposition(|&t| t == TOK_MESSAGE_USER).filter(|&bd| Some(bd) != shared_point);
    if let Some(bd) = anchor_point {
        if bd > reuse_len && bd >= 16 {
            points.push(bd);
        }
    }
    if end >= 2 && end - 1 > reuse_len {
        points.push(end - 1);
    }
    points.sort_unstable();
    points.dedup();
    let mut cuts = vec![reuse_len];
    cuts.extend(points.iter().copied());
    cuts.push(end);
    let mut snap_ms = 0.0f64;
    let mut snap_cnt = 0usize;
    let mut prefill_only_ms = 0.0f64;
    for w in cuts.windows(2) {
        let (a, b) = (w[0], w[1]);
        if a >= b {
            continue;
        }
        if cache_prompt && points.contains(&a) && !pc.has_snapshot_of(&prompt_ids[..a]) {
            let t_snap = Instant::now();
            let mut slot = pc.take_payload(a);
            let _ = engine.free_snapshots(pc.drain_pool());
            match engine.snapshot_state_opt(a, &mut slot, drafter_coherent) {
                Ok(()) => {
                    let kind = if Some(a) == shared_point {
                        crate::prefix_cache::SnapKind::Shared
                    } else if Some(a) == anchor_point {
                        crate::prefix_cache::SnapKind::Anchor
                    } else {
                        crate::prefix_cache::SnapKind::Turn
                    };
                    pc.insert_as(lane, a, slot.unwrap(), kind);
                    let _ = engine.free_snapshots(pc.drain_pool());
                    snap_cnt += 1;
                }
                Err(e) => {
                    if let Some(sn) = slot {
                        let _ = engine.free_snapshot(sn);
                    }
                    eprintln!("[prefix-cache] snapshot at {a} failed: {e}");
                }
            }
            snap_ms += t_snap.elapsed().as_secs_f64() * 1000.0;
        }
        let t_cut = Instant::now();
        if let Err(e) = engine.prefill(&prompt_ids[a..b], a, b == end) {
            engine.set_image_rows(Vec::new());
            pc.invalidate(lane);
            let _ = event_tx.send(StreamEvent::Error(engine_error(&format!("prefill error at pos {a}..{b}"), &e.to_string())));
            return None;
        }
        prefill_only_ms += t_cut.elapsed().as_secs_f64() * 1000.0;
        pc.live[lane].extend_from_slice(&prompt_ids[a..b]);
    }
    engine.set_image_rows(Vec::new());
    let pf_secs = t_pf.elapsed().as_secs_f64();
    let new_pf_toks = end - reuse_len;
    pc.stats.prefilled_tokens += new_pf_toks as u64;
    if new_pf_toks > 0 {
        *last_prefill_tok_s = new_pf_toks as f64 / pf_secs.max(1e-6);
        let pure_tps = new_pf_toks as f64 / (prefill_only_ms / 1000.0).max(1e-6);
        *last_prefill_info = Some((new_pf_toks, *last_prefill_tok_s, pure_tps));
        eprintln!(
            "[prefill] lane {lane}: {new_pf_toks} new tok in {:.2}s ({:.1} tok/s; pure prefill {:.1} tok/s) | restore {:.0} ms, {snap_cnt} snap(s) {:.0} ms, compute {:.0} ms",
            pf_secs,
            *last_prefill_tok_s,
            pure_tps,
            restore_ms,
            snap_ms,
            prefill_only_ms,
        );
    }

    let next_tok = match engine.sample_next_token(&sampling, &[]) {
        Ok(t) => t,
        Err(e) => {
            let _ = event_tx.send(StreamEvent::Error(engine_error("sample error", &e.to_string())));
            return None;
        }
    };
    Some(ActiveReq {
        lane,
        prompt_key: prompt_ids[..end.saturating_sub(1)].to_vec(),
        learn_routing,
        t_steps: (0, 0.0, 0.0),
        t_single: (0, 0.0),
        t_rescue0: engine.tide.rescue_stats,
        is_chat,
        single_tool_call,
        max_tokens,
        sampling,
        parser: match &forced_tool {
            Some(n) => AnswerParser::new_forced_tool(n),
            None => AnswerParser::new(),
        },
        raw_utf8: Utf8Stream::default(),
        stopper: StopMatcher::new(stop_strings),
        event_tx,
        req_tag: REQ_COUNTER.load(Ordering::Relaxed),
        n_tool_calls: 0,
        prompt_len: end,
        reuse_len,
        pf_secs,
        t_dec: Instant::now(),
        generated: Vec::with_capacity(max_tokens.min(4096)),
        pos: end,
        tap_row: engine.last_tap_rows.max(1) - 1,
        next_tok,
        finish_reason: "length",
        log_text: 0,
        log_think: 0,
        log_tail: String::new(),
        log_w0: (engine.telemetry().routed_weight_total, engine.telemetry().routed_weight_skipped),
        log_c0: {
            let t = engine.telemetry();
            (t.stage1_sync_rescues, t.stage1_skipped_tail_misses, t.rescue_disk_reads)
        },
        loop_detect: loop_detect_enabled(),
        loop_scan_start: 0,
        thinking_loop_exited: false,
        pending_thinking_exit: None,
        tool_loop_detect: is_chat && tool_loop_detect_enabled(),
        seen_tool_calls: std::collections::HashSet::new(),
        max_tool_calls_per_turn: max_tool_calls_per_turn(),
        disallow_tool_calls,
        tool_loop_break_note,
    })
}

fn write_json_response(stream: &mut TcpStream, status: &str, body: &Value) {
    let payload = body.to_string();
    let resp = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Connection: close\r\n\r\n{}",
        payload.len(),
        payload
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn write_sse_headers(stream: &mut TcpStream) -> std::io::Result<()> {
    let hdr = "HTTP/1.1 200 OK\r\n\
               Content-Type: text/event-stream\r\n\
               Cache-Control: no-cache\r\n\
               Access-Control-Allow-Origin: *\r\n\
               Access-Control-Allow-Headers: *\r\n\
               Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
               Connection: close\r\n\r\n";
    stream.write_all(hdr.as_bytes())?;
    stream.flush()
}

fn write_html_response(stream: &mut TcpStream, page: &str) {
    let resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        page.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.write_all(page.as_bytes());
    let _ = stream.flush();
}

#[derive(Deserialize)]
struct InspectModelReq {
    gguf_path: String,
}

#[derive(Deserialize)]
struct AblateReq {
    enabled: bool,
}

#[derive(Deserialize)]
struct LoadEngineReq {
    gguf_path: String,
    #[serde(default)]
    dflash2_dir: Option<String>,
    #[serde(default)]
    max_ctx: Option<usize>,
    #[serde(default)]
    kv_fmt: Option<String>,
    #[serde(default)]
    expert_mode: Option<String>,
    #[serde(default)]
    spec: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    lanes: Option<usize>,
}

#[derive(Deserialize)]
struct ActivateProfileReq {
    profile: String,
    #[serde(default = "default_activate_timeout_ms")]
    timeout_ms: u64,
}

fn default_activate_timeout_ms() -> u64 {
    30_000
}

#[derive(Deserialize)]
struct PlanReq {
    #[serde(default)]
    model_path: Option<String>,
    #[serde(default)]
    max_ctx: Option<usize>,
    #[serde(default)]
    kv_mode: Option<String>,
    #[serde(default)]
    expert_mode: Option<String>,
    #[serde(default)]
    spec: Option<bool>,
    #[serde(default)]
    lanes: Option<usize>,
    #[serde(default)]
    desktop_reserve_mib: Option<usize>,
}

fn wait_for_in_flight_zero(shared: &SharedServerState, timeout_ms: u64) -> bool {
    let (lock, cvar) = &shared.in_flight;
    let mut guard = lock.lock().unwrap();
    if *guard == 0 {
        return true;
    }
    if timeout_ms == 0 {
        return false;
    }
    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    while *guard > 0 {
        let now = Instant::now();
        if now >= deadline {
            return false;
        }
        let (g, res) = cvar.wait_timeout(guard, deadline - now).unwrap();
        guard = g;
        if res.timed_out() && *guard > 0 {
            return false;
        }
    }
    true
}

fn activate_profile_locked(
    profile_id: &str,
    timeout_ms: u64,
    shared: &SharedServerState,
    cmd_tx: &Sender<EngineCommand>,
) -> Result<Value, (u16, &'static str, String)> {
    let _switch_guard = shared.profile_switch_lock.lock().unwrap();
    let mut target = {
        let store = shared.profiles.lock().unwrap();
        store
            .profiles
            .get(profile_id)
            .cloned()
            .ok_or_else(|| (404, "profile_not_found", format!("unknown profile '{profile_id}'")))?
    };

    let current_loaded = shared.loaded_profile.lock().unwrap().clone();
    if target.model_path.is_none() {
        if let Some(ref cur) = current_loaded {
            if cur.model_path.is_some() {
                target.model_path = cur.model_path.clone();
                if target.dflash2_dir.is_none() {
                    target.dflash2_dir = cur.dflash2_dir.clone();
                }
            }
        }
    }

    if let Some(ref cur) = current_loaded {
        if cur.can_hot_swap_metadata(&target) {
            let (tx, rx) = mpsc::channel();
            cmd_tx
                .send(EngineCommand::UpdateMetadata {
                    profile_id: target.id.clone(),
                    reasoning_effort: target.reasoning_effort.clone(),
                    max_ctx: target.max_ctx,
                    reply_tx: tx,
                })
                .map_err(|_| (500, "engine_down", "engine worker down".to_string()))?;
            let info = rx
                .recv()
                .map_err(|_| (500, "engine_down", "engine worker disconnected".to_string()))?
                .map_err(|e| (500, "server_error", e))?;
            *shared.reasoning_effort.write().unwrap() = Some(target.reasoning_effort.clone());
            *shared.loaded_profile.lock().unwrap() = Some(target.clone());
            {
                let mut store = shared.profiles.lock().unwrap();
                store.active_id = target.id.clone();
                let _ = store.save(&shared.profiles_path);
            }
            return Ok(json!({
                "ok": true,
                "active_profile": target.id,
                "hot_swapped": true,
                "reloaded": false,
                "model_info": info,
            }));
        }
    }

    let Some(ref model_path) = target.model_path else {
        return Err((
            400,
            "missing_model_path",
            format!(
                "profile '{}' has no model_path configured; bind a model in WebUI or profiles.json",
                target.id
            ),
        ));
    };

    // Pre-flight validation BEFORE waiting on streams or unloading the currently loaded engine.
    let rep = crate::webui::inspect_checkpoint_report(model_path)
        .map_err(|e| (400, "invalid_model_path", e))?;
    if !rep["supported"].as_bool().unwrap_or(false) {
        let reason = rep["unsupported_reason"]
            .as_str()
            .unwrap_or("unsupported checkpoint")
            .to_string();
        return Err((400, "unsupported_model", reason));
    }
    if let Some(ref df) = target.dflash2_dir {
        if !df.join("model.safetensors").is_file() && !df.is_file() {
            return Err((
                400,
                "invalid_drafter_path",
                format!("DFlash 2 model.safetensors not found in '{}'", df.display()),
            ));
        }
    }

    if !wait_for_in_flight_zero(shared, timeout_ms) {
        return Err((
            409,
            "engine_busy",
            "cannot switch profile while generation is in flight".into(),
        ));
    }

    let load_s = crate::settings::settings_from_profile(&target)
        .map_err(|e| (400, "invalid_profile", e))?;
    {
        let mut store = shared.profiles.lock().unwrap();
        store.active_id = target.id.clone();
    }
    let (tx, rx) = mpsc::channel();
    cmd_tx
        .send(EngineCommand::Load {
            settings: load_s,
            reasoning_effort: Some(target.reasoning_effort.clone()),
            reply_tx: tx,
        })
        .map_err(|_| (500, "engine_down", "engine worker down".to_string()))?;

    let info = rx
        .recv()
        .map_err(|_| (500, "engine_down", "engine worker disconnected".to_string()))?
        .map_err(|e| (500, "server_error", e))?;
    *shared.loaded_profile.lock().unwrap() = Some(target.clone());
    {
        let store = shared.profiles.lock().unwrap();
        let _ = store.save(&shared.profiles_path);
    }
    Ok(json!({
        "ok": true,
        "active_profile": target.id,
        "hot_swapped": false,
        "reloaded": true,
        "model_info": info,
    }))
}

fn v1_models_json(shared: &SharedServerState) -> Value {
    let store = shared.profiles.lock().unwrap();
    let active_id = store.active_id.clone();
    let created = unix_secs();
    let data: Vec<Value> = store
        .virtual_model_ids()
        .into_iter()
        .map(|(id, prof_id)| {
            json!({
                "id": id,
                "object": "model",
                "created": created,
                "owned_by": "fulltide",
                "profile": prof_id,
                "active": prof_id == active_id,
            })
        })
        .collect();
    json!({
        "object": "list",
        "active_profile": active_id,
        "data": data,
    })
}

fn maybe_switch_for_requested_model(
    stream: &mut TcpStream,
    requested_model: Option<&str>,
    shared: &SharedServerState,
    cmd_tx: &Sender<EngineCommand>,
) -> bool {
    let Some(raw) = requested_model.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    let resolved = {
        let store = shared.profiles.lock().unwrap();
        let active_id = store.active_id.clone();
        store.resolve_model_alias(raw).map(|p| (p.id.clone(), active_id))
    };
    let Some((target_id, active_id)) = resolved else {
        return true; // Unknown model name: fall back to active served model like standard local servers.
    };
    let is_standby = matches!(*shared.lifecycle.lock().unwrap(), ServerLifecycle::Standby);
    let need_activate = target_id != active_id || (is_standby && shared.profiles.lock().unwrap().profiles.get(&target_id).is_some_and(|p| p.model_path.is_some()));
    if !need_activate {
        return true;
    }
    match activate_profile_locked(&target_id, 30_000, shared, cmd_tx) {
        Ok(_) => true,
        Err((status_code, err_type, msg)) => {
            let status_line = match status_code {
                404 => "404 Not Found",
                409 => "409 Conflict",
                500 => "500 Internal Server Error",
                _ => "400 Bad Request",
            };
            write_json_response(
                stream,
                status_line,
                &json!({"ok": false, "error": {"message": msg, "type": err_type}}),
            );
            false
        }
    }
}

fn compute_plan_json(req: &PlanReq, shared: &SharedServerState) -> Result<Value, String> {
    let mem = crate::profiles::SystemMemoryInfo::probe();
    let gib = (1u64 << 30) as f64;
    let active_prof = shared.profiles.lock().unwrap().active().cloned();
    let path_str = req
        .model_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .or_else(|| {
            shared
                .loaded_profile
                .lock()
                .unwrap()
                .as_ref()
                .and_then(|p| p.model_path.as_ref())
                .map(|p| p.to_string_lossy().into_owned())
        })
        .or_else(|| {
            active_prof
                .as_ref()
                .and_then(|p| p.model_path.as_ref())
                .map(|p| p.to_string_lossy().into_owned())
        });

    let (kind, experts_gib, dense_gib) = if let Some(ref p_str) = path_str {
        let rep = crate::webui::inspect_checkpoint_report(std::path::Path::new(p_str))?;
        let k = match rep["kind"].as_str() {
            Some("native_dir") => crate::profiles::CheckpointKind::NativeDir,
            Some("fitq") => crate::profiles::CheckpointKind::Fitq,
            _ => crate::profiles::CheckpointKind::Gguf,
        };
        let exp = rep["experts_bytes"].as_u64().unwrap_or(8_869_000_000) as f64 / gib;
        let den = rep["dense_vram_est_bytes"].as_u64().unwrap_or(1_180_000_000) as f64 / gib;
        (k, exp, den)
    } else {
        (crate::profiles::CheckpointKind::Gguf, 8.869, 1.100)
    };

    let max_ctx = req
        .max_ctx
        .or_else(|| active_prof.as_ref().map(|p| p.max_ctx))
        .unwrap_or(65_536);
    let kv_mode = req
        .kv_mode
        .as_deref()
        .and_then(crate::profiles::KvMode::parse_str)
        .or_else(|| active_prof.as_ref().map(|p| p.kv_mode))
        .unwrap_or(crate::profiles::KvMode::K8v4);
    let expert_mode = req
        .expert_mode
        .as_deref()
        .and_then(|s| crate::profiles::ExpertMode::parse_str(s, None))
        .or_else(|| active_prof.as_ref().map(|p| p.expert_mode))
        .unwrap_or(crate::profiles::ExpertMode::Auto);
    let spec = req
        .spec
        .or_else(|| active_prof.as_ref().map(|p| p.spec))
        .unwrap_or(true);
    let lanes = req
        .lanes
        .or_else(|| active_prof.as_ref().map(|p| p.lanes))
        .unwrap_or(1);
    let _reserve_mib = req
        .desktop_reserve_mib
        .or_else(|| active_prof.as_ref().map(|p| p.desktop_reserve_mib))
        .unwrap_or(1024);

    let plan = crate::profiles::HardwarePlan::estimate_from_sizes(
        kind,
        experts_gib,
        dense_gib,
        max_ctx,
        kv_mode,
        expert_mode,
        spec,
        lanes,
        &mem,
        crate::profiles::K2V1_COMPILED,
    );
    Ok(json!({
        "ok": true,
        "system_mem": mem,
        "plan": plan,
        "k2v1_compiled": crate::profiles::K2V1_COMPILED,
    }))
}

fn ensure_engine_ready_for_inference(stream: &mut TcpStream, shared: &SharedServerState) -> bool {
    let lc = shared.lifecycle.lock().unwrap().clone();
    match lc {
        ServerLifecycle::Ready { .. } => true,
        ServerLifecycle::Standby => {
            write_json_response(
                stream,
                "400 Bad Request",
                &json!({
                    "error": {
                        "message": format!(
                            "No model is loaded (server is in standby). Open http://127.0.0.1:{}/ or POST /api/engine/load to load a GGUF model.",
                            shared.port
                        ),
                        "type": "invalid_request_error",
                        "code": "model_not_loaded"
                    }
                }),
            );
            false
        }
        ServerLifecycle::Loading { gguf_path, .. } => {
            write_json_response(
                stream,
                "400 Bad Request",
                &json!({
                    "error": {
                        "message": format!("Model '{gguf_path}' is currently loading into VRAM. Retry once ready."),
                        "type": "invalid_request_error",
                        "code": "model_loading"
                    }
                }),
            );
            false
        }
        ServerLifecycle::Error(msg) => {
            write_json_response(
                stream,
                "400 Bad Request",
                &json!({
                    "error": {
                        "message": format!("Model failed to load: {msg}"),
                        "type": "invalid_request_error",
                        "code": "model_load_error"
                    }
                }),
            );
            false
        }
    }
}

fn handle_client(mut stream: TcpStream, cmd_tx: Sender<EngineCommand>, shared: Arc<SharedServerState>) {
    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });

    let mut request_line = String::new();
    if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
        return;
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or("/");
    let query = parts[1].split_once('?').map(|(_, q)| q).unwrap_or("");

    let mut content_length = 0usize;
    let mut line = String::new();
    loop {
        line.clear();
        if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }

    if method == "OPTIONS" {
        let resp = "HTTP/1.1 204 No Content\r\n\
                    Access-Control-Allow-Origin: *\r\n\
                    Access-Control-Allow-Headers: *\r\n\
                    Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
                    Content-Length: 0\r\n\
                    Connection: close\r\n\r\n";
        let _ = stream.write_all(resp.as_bytes());
        return;
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 && reader.read_exact(&mut body).is_err() {
        return;
    }

    if path.starts_with("/api/") {
        let local = stream.peer_addr().map(|a| a.ip().is_loopback()).unwrap_or(false);
        if !local {
            write_json_response(
                &mut stream,
                "403 Forbidden",
                &json!({
                    "error": {
                        "message": "Management API (/api/*) is restricted to loopback callers (127.0.0.1 / ::1).",
                        "type": "forbidden"
                    }
                }),
            );
            return;
        }
    }

    match (method, path) {
        ("GET", "/") => {
            write_html_response(&mut stream, crate::webui::PAGE);
        }
        ("GET", "/api/status") => {
            write_json_response(&mut stream, "200 OK", &shared.status_json());
        }
        ("GET", "/api/fs/list") => {
            let p = crate::webui::query_param(query, "path");
            match crate::webui::list_fs(p.as_deref()) {
                Ok(v) => write_json_response(&mut stream, "200 OK", &v),
                Err(e) => write_json_response(
                    &mut stream,
                    "400 Bad Request",
                    &json!({"error": {"message": e, "type": "invalid_request_error"}}),
                ),
            }
        }
        ("GET", "/api/fs/scan") => {
            write_json_response(&mut stream, "200 OK", &crate::webui::scan_models());
        }
        ("POST", "/api/model/inspect") => {
            let req: InspectModelReq = match serde_json::from_slice(&body) {
                Ok(r) => r,
                Err(e) => {
                    write_json_response(
                        &mut stream,
                        "400 Bad Request",
                        &json!({"error": {"message": e.to_string(), "type": "invalid_request_error"}}),
                    );
                    return;
                }
            };
            let trimmed = req.gguf_path.trim();
            match crate::webui::inspect_gguf_header_report(std::path::Path::new(trimmed)) {
                Ok(v) => write_json_response(&mut stream, "200 OK", &v),
                Err(e) => write_json_response(
                    &mut stream,
                    "400 Bad Request",
                    &json!({"ok": false, "error": {"message": e, "type": "invalid_request_error"}}),
                ),
            }
        }
        ("POST", "/api/engine/load") => {
            let req: LoadEngineReq = match serde_json::from_slice(&body) {
                Ok(r) => r,
                Err(e) => {
                    write_json_response(
                        &mut stream,
                        "400 Bad Request",
                        &json!({"ok": false, "error": {"message": e.to_string(), "type": "invalid_request_error"}}),
                    );
                    return;
                }
            };
            let gguf_trimmed = req.gguf_path.trim();
            if gguf_trimmed.is_empty() {
                write_json_response(
                    &mut stream,
                    "400 Bad Request",
                    &json!({"ok": false, "error": {"message": "gguf_path cannot be empty", "type": "invalid_request_error"}}),
                );
                return;
            }
            let gguf_path = PathBuf::from(gguf_trimmed);
            match crate::webui::inspect_gguf_header_report(&gguf_path) {
                Ok(rep) => {
                    if !rep["supported"].as_bool().unwrap_or(false) {
                        let reason = rep["unsupported_reason"].as_str().unwrap_or("unsupported GGUF model").to_string();
                        write_json_response(
                            &mut stream,
                            "400 Bad Request",
                            &json!({"ok": false, "error": {"message": reason, "type": "invalid_request_error"}}),
                        );
                        return;
                    }
                }
                Err(e) => {
                    write_json_response(
                        &mut stream,
                        "400 Bad Request",
                        &json!({"ok": false, "error": {"message": e, "type": "invalid_request_error"}}),
                    );
                    return;
                }
            }
            let dflash2_dir = req
                .dflash2_dir
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from);
            if let Some(df) = &dflash2_dir {
                if !df.join("model.safetensors").is_file() && !df.is_file() {
                    write_json_response(
                        &mut stream,
                        "400 Bad Request",
                        &json!({"ok": false, "error": {"message": format!("DFlash 2 model.safetensors not found in '{}'", df.display()), "type": "invalid_request_error"}}),
                    );
                    return;
                }
            }

            let _switch_guard = shared.profile_switch_lock.lock().unwrap();
            if !wait_for_in_flight_zero(&shared, 30_000) {
                write_json_response(
                    &mut stream,
                    "409 Conflict",
                    &json!({"ok": false, "error": {"message": "cannot load model while generation is in flight", "type": "engine_busy"}}),
                );
                return;
            }
            let mut load_s = crate::settings::Settings::from_env();
            let is_native = gguf_path.is_dir() || crate::webui::is_native_model_dir(&gguf_path);
            if is_native {
                load_s.model_dir = gguf_path.clone();
                load_s.fitq_path = None;
                load_s.gguf_path = None;
                load_s.pool_budget = crate::settings::PoolBudget::Resident;
            } else if crate::settings::Settings::is_fitq_path(&gguf_path) {
                load_s.fitq_path = Some(gguf_path.clone());
                load_s.gguf_path = None;
            } else {
                load_s.fitq_path = None;
                load_s.gguf_path = Some(gguf_path.clone());
            }
            load_s.dflash2_dir = dflash2_dir.clone();
            if let Some(ctx) = req.max_ctx {
                load_s.max_ctx = ctx.clamp(2048, 1_048_576);
            }
            let kv_mode = req
                .kv_fmt
                .as_deref()
                .and_then(crate::profiles::KvMode::parse_str)
                .unwrap_or(if load_s.kv_v_q4 {
                    crate::profiles::KvMode::K8v4
                } else {
                    crate::profiles::KvMode::Fp8
                });
            if req.kv_fmt.is_some() {
                load_s.kv_v_q4 = kv_mode.is_v_q4();
            }
            let expert_mode = req
                .expert_mode
                .as_deref()
                .and_then(|s| crate::profiles::ExpertMode::parse_str(s, None))
                .unwrap_or(if is_native {
                    crate::profiles::ExpertMode::TideExact
                } else {
                    crate::profiles::ExpertMode::Auto
                });
            match expert_mode {
                crate::profiles::ExpertMode::TideExact => load_s.rescue_policy = RescuePolicy::Exact,
                crate::profiles::ExpertMode::TideThreshold(t) => load_s.rescue_policy = RescuePolicy::Threshold(t),
                crate::profiles::ExpertMode::Auto | crate::profiles::ExpertMode::Resident => {}
            }
            if let Some(sp) = req.spec {
                load_s.spec = sp;
            }
            if let Some(l) = req.lanes {
                load_s.lanes = l.max(1);
            }
            if !is_native && load_s.spec && load_s.drafter_kind == "dspark" {
                load_s.drafter_kind = "auto".into();
            }
            let extra = load_s.lanes.saturating_sub(1);
            let lctx = load_s.lane_ctx.min(load_s.max_ctx).max(1024);
            load_s.kv_tokens_override = Some(load_s.max_ctx + extra * lctx);

            let (tx, rx) = mpsc::channel();
            if cmd_tx
                .send(EngineCommand::Load {
                    settings: load_s.clone(),
                    reasoning_effort: req.reasoning_effort.clone(),
                    reply_tx: tx,
                })
                .is_err()
            {
                write_json_response(&mut stream, "500 Internal Server Error", &json!({"ok": false, "error": {"message": "engine worker down"}}));
                return;
            }
            match rx.recv() {
                Ok(Ok(info)) => {
                    let active_id = shared.profiles.lock().unwrap().active_id.clone();
                    let prof = crate::profiles::EngineProfile {
                        id: active_id,
                        label: "Custom".into(),
                        description: String::new(),
                        model_path: Some(gguf_path),
                        dflash2_dir,
                        max_ctx: load_s.max_ctx,
                        kv_mode,
                        expert_mode,
                        spec: load_s.spec,
                        reasoning_effort: req.reasoning_effort.unwrap_or_else(|| info.reasoning_effort.clone()),
                        desktop_reserve_mib: 1024,
                        lanes: load_s.lanes,
                    };
                    *shared.loaded_profile.lock().unwrap() = Some(prof);
                    write_json_response(&mut stream, "200 OK", &json!({ "ok": true, "state": "ready", "model_info": info }));
                }
                Ok(Err(msg)) => {
                    write_json_response(&mut stream, "500 Internal Server Error", &json!({ "ok": false, "state": "error", "error": { "message": msg, "type": "server_error" } }));
                }
                Err(_) => {
                    write_json_response(&mut stream, "500 Internal Server Error", &json!({ "ok": false, "error": { "message": "engine worker disconnected" } }));
                }
            }
        }
        ("POST", "/api/engine/unload") => {
            let (tx, rx) = mpsc::channel();
            if cmd_tx.send(EngineCommand::Unload { reply_tx: tx }).is_err() {
                write_json_response(&mut stream, "500 Internal Server Error", &json!({"ok": false, "error": {"message": "engine worker down"}}));
                return;
            }
            match rx.recv() {
                Ok(v) => write_json_response(&mut stream, "200 OK", &v),
                Err(_) => write_json_response(&mut stream, "500 Internal Server Error", &json!({"ok": false, "error": {"message": "engine worker disconnected"}})),
            }
        }
        ("POST", "/api/engine/ablate") => {
            let req: AblateReq = match serde_json::from_slice(&body) {
                Ok(r) => r,
                Err(e) => {
                    write_json_response(
                        &mut stream,
                        "400 Bad Request",
                        &json!({"ok": false, "error": {"message": e.to_string(), "type": "invalid_request_error"}}),
                    );
                    return;
                }
            };
            let (tx, rx) = mpsc::channel();
            if cmd_tx.send(EngineCommand::SetAblate { enabled: req.enabled, reply_tx: tx }).is_err() {
                write_json_response(&mut stream, "500 Internal Server Error", &json!({"ok": false, "error": {"message": "engine worker down"}}));
                return;
            }
            match rx.recv() {
                Ok(Ok(v)) => write_json_response(&mut stream, "200 OK", &v),
                Ok(Err((409, msg))) => write_json_response(
                    &mut stream,
                    "409 Conflict",
                    &json!({"ok": false, "error": {"message": msg, "type": "conflict"}}),
                ),
                Ok(Err((_, msg))) => write_json_response(
                    &mut stream,
                    "400 Bad Request",
                    &json!({"ok": false, "error": {"message": msg, "type": "invalid_request_error"}}),
                ),
                Err(_) => write_json_response(&mut stream, "500 Internal Server Error", &json!({"ok": false, "error": {"message": "engine worker disconnected"}})),
            }
        }
        ("POST", "/api/config/save") => {
            let req: crate::webui::SaveConfigReq = match serde_json::from_slice(&body) {
                Ok(r) => r,
                Err(e) => {
                    write_json_response(
                        &mut stream,
                        "400 Bad Request",
                        &json!({"ok": false, "error": {"message": e.to_string(), "type": "invalid_request_error"}}),
                    );
                    return;
                }
            };
            if let Some(eff) = req.reasoning_effort.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                *shared.reasoning_effort.write().unwrap() = Some(eff.to_string());
            }
            match crate::webui::save_dotenv_file(&req) {
                Ok(path) => write_json_response(&mut stream, "200 OK", &json!({ "ok": true, "path": path.to_string_lossy() })),
                Err(e) => write_json_response(&mut stream, "400 Bad Request", &json!({ "ok": false, "error": { "message": e, "type": "invalid_request_error" } })),
            }
        }
        ("GET", "/api/profiles") => {
            let store = shared.profiles.lock().unwrap().clone();
            let loaded_profile = shared.loaded_profile.lock().unwrap().clone();
            let list: Vec<&crate::profiles::EngineProfile> = store.profiles.values().collect();
            write_json_response(
                &mut stream,
                "200 OK",
                &json!({
                    "ok": true,
                    "active_id": store.active_id,
                    "profiles": list,
                    "loaded_profile": loaded_profile,
                }),
            );
        }
        ("POST", "/api/profiles") => {
            let prof: crate::profiles::EngineProfile = match serde_json::from_slice(&body) {
                Ok(p) => p,
                Err(e) => {
                    write_json_response(
                        &mut stream,
                        "400 Bad Request",
                        &json!({"ok": false, "error": {"message": e.to_string(), "type": "invalid_request_error"}}),
                    );
                    return;
                }
            };
            if prof.id.trim().is_empty() {
                write_json_response(
                    &mut stream,
                    "400 Bad Request",
                    &json!({"ok": false, "error": {"message": "profile.id cannot be empty", "type": "invalid_request_error"}}),
                );
                return;
            }
            let id = prof.id.trim().to_string();
            let mut saved_prof = prof;
            saved_prof.id = id.clone();
            let mut store = shared.profiles.lock().unwrap();
            store.profiles.insert(id.clone(), saved_prof.clone());
            match store.save(&shared.profiles_path) {
                Ok(()) => write_json_response(
                    &mut stream,
                    "200 OK",
                    &json!({"ok": true, "profile": saved_prof, "active_id": store.active_id}),
                ),
                Err(e) => write_json_response(
                    &mut stream,
                    "500 Internal Server Error",
                    &json!({"ok": false, "error": {"message": e, "type": "server_error"}}),
                ),
            }
        }
        ("POST", "/api/profile/activate") => {
            let req: ActivateProfileReq = match serde_json::from_slice(&body) {
                Ok(r) => r,
                Err(e) => {
                    write_json_response(
                        &mut stream,
                        "400 Bad Request",
                        &json!({"ok": false, "error": {"message": e.to_string(), "type": "invalid_request_error"}}),
                    );
                    return;
                }
            };
            match activate_profile_locked(req.profile.trim(), req.timeout_ms, &shared, &cmd_tx) {
                Ok(v) => write_json_response(&mut stream, "200 OK", &v),
                Err((status_code, err_type, msg)) => {
                    let status_line = match status_code {
                        404 => "404 Not Found",
                        409 => "409 Conflict",
                        500 => "500 Internal Server Error",
                        _ => "400 Bad Request",
                    };
                    write_json_response(
                        &mut stream,
                        status_line,
                        &json!({"ok": false, "error": {"message": msg, "type": err_type}}),
                    );
                }
            }
        }
        ("POST", "/api/plan") => {
            let req: PlanReq = match serde_json::from_slice(&body) {
                Ok(r) => r,
                Err(e) => {
                    write_json_response(
                        &mut stream,
                        "400 Bad Request",
                        &json!({"ok": false, "error": {"message": e.to_string(), "type": "invalid_request_error"}}),
                    );
                    return;
                }
            };
            match compute_plan_json(&req, &shared) {
                Ok(v) => write_json_response(&mut stream, "200 OK", &v),
                Err(e) => write_json_response(
                    &mut stream,
                    "400 Bad Request",
                    &json!({"ok": false, "error": {"message": e, "type": "invalid_request_error"}}),
                ),
            }
        }
        ("GET", "/health") => {
            let lc = shared.lifecycle.lock().unwrap().clone();
            let active_profile = shared.profiles.lock().unwrap().active_id.clone();
            let (st, ready) = match lc {
                ServerLifecycle::Ready { .. } => ("ok", true),
                ServerLifecycle::Standby => ("standby", false),
                ServerLifecycle::Loading { .. } => ("loading", false),
                ServerLifecycle::Error(_) => ("error", false),
            };
            write_json_response(
                &mut stream,
                "200 OK",
                &json!({"status": st, "ready": ready, "model": SERVED_MODEL_NAME, "active_profile": active_profile}),
            );
        }
        ("GET", "/v1/models") => {
            write_json_response(&mut stream, "200 OK", &v1_models_json(&shared));
        }
        ("GET", "/expert-map") => {
            write_html_response(&mut stream, crate::expert_map::PAGE);
        }
        ("GET", "/v1/expert-map") => {
            notify_expert_map_polled();
            if !matches!(*shared.lifecycle.lock().unwrap(), ServerLifecycle::Ready { .. }) {
                write_json_response(&mut stream, "503 Service Unavailable", &json!({"error": "the engine is in standby (no model loaded)"}));
                return;
            }
            // Token text only to this machine: the server has no API keys and may listen on the LAN.
            let local = stream.peer_addr().map(|a| a.ip().is_loopback()).unwrap_or(false);
            let ask = crate::expert_map::Ask::parse(query);
            let (tx, rx) = mpsc::channel();
            static LAST: std::sync::Mutex<Option<Value>> = std::sync::Mutex::new(None);
            if cmd_tx.send(EngineCommand::ExpertMap { ask, with_text: local, reply_tx: tx }).is_err() {
                write_json_response(&mut stream, "503 Service Unavailable", &json!({"error": "the engine is not running"}));
                return;
            }
            match rx.recv_timeout(std::time::Duration::from_millis(1500)) {
                Ok(v) => {
                    let mut kept = v.clone();
                    if let Some(rs) = kept["routes"].as_array_mut() {
                        for r in rs {
                            r["token"] = Value::Null;
                        }
                    }
                    kept["tokens_shown"] = false.into();
                    let mut last = LAST.lock().unwrap();
                    if kept["states"].is_null() {
                        if let Some(prev) = last.as_ref() {
                            kept["states"] = prev["states"].clone();
                        }
                    }
                    *last = Some(kept);
                    write_json_response(&mut stream, "200 OK", &v);
                }
                Err(_) => match LAST.lock().unwrap().clone() {
                    // The engine is inside a long step (a prefill): the last snapshot, marked old.
                    Some(mut v) => {
                        v["stale"] = true.into();
                        v["busy"] = true.into();
                        v["routes"] = json!([]);
                        v["events"] = json!([]);
                        v["route_seq"] = ask.since.into();
                        v["event_seq"] = ask.events_since.into();
                        write_json_response(&mut stream, "200 OK", &v);
                    }
                    None => write_json_response(&mut stream, "503 Service Unavailable", &json!({"error": "the engine is busy: no snapshot yet"})),
                },
            }
        }
        ("GET", "/v1/tide/stats") => {
            let (tx, rx) = mpsc::channel();
            if cmd_tx.send(EngineCommand::GetStats { reply_tx: tx }).is_ok() {
                if let Ok(stats) = rx.recv() {
                    write_json_response(&mut stream, "200 OK", &stats);
                    return;
                }
            }
            write_json_response(&mut stream, "500 Internal Server Error", &json!({"error": "engine unavailable"}));
        }
        ("POST", "/v1/tide/config") => {
            let req: TideConfigReq = match serde_json::from_slice(&body) {
                Ok(r) => r,
                Err(e) => {
                    write_json_response(
                        &mut stream,
                        "400 Bad Request",
                        &serde_json::to_value(ErrorBody {
                            error: ErrorDetail { message: &e.to_string(), err_type: "invalid_request_error" },
                        }).unwrap(),
                    );
                    return;
                }
            };
            let policy = if req.rescue_mode.is_some() || req.rescue_threshold.is_some() {
                Some(match req.rescue_mode.as_deref().unwrap_or("threshold") {
                    "exact" => RescuePolicy::Exact,
                    "disabled" | "none" => RescuePolicy::Disabled,
                    _ => RescuePolicy::Threshold(req.rescue_threshold.unwrap_or(0.12)),
                })
            } else {
                None
            };
            let (tx, rx) = mpsc::channel();
            if cmd_tx
                .send(EngineCommand::UpdateConfig {
                    rescue_policy: policy,
                    rescue_budget: req.rescue_budget,
                    rescue_zone_budgets: req.rescue_zone_budgets,
                    loop_core_gate: req.loop_core_gate,
                    rescue_auto_gate: req.rescue_auto_gate,
                    rescue_auto_target: req.rescue_auto_target,
                    async_per_token: req.async_per_token,
                    async_hysteresis: req.async_hysteresis,
                    reply_tx: tx,
                })
                .is_ok()
            {
                if let Ok(reply) = rx.recv() {
                    write_json_response(&mut stream, "200 OK", &reply);
                    return;
                }
            }
            write_json_response(&mut stream, "500 Internal Server Error", &json!({"error": "engine unavailable"}));
        }
        ("POST", "/v1/chat/completions") => {
            // Dev: SMALLTIDE_CAPTURE_DIR keeps every chat request body (replaying a failing one).
            if let Some(dir) = std::env::var_os("SMALLTIDE_CAPTURE_DIR") {
                let f = std::path::Path::new(&dir).join(format!("chat_{}.json", std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0)));
                let _ = std::fs::write(&f, &body);
            }
            let req: ChatCompletionReq = match serde_json::from_slice(&body) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("[bad-request] /v1/chat/completions JSON parse failed: {e}");
                    write_json_response(
                        &mut stream,
                        "400 Bad Request",
                        &json!({"error": {"message": e.to_string(), "type": "invalid_request_error"}}),
                    );
                    return;
                }
            };
            if !maybe_switch_for_requested_model(&mut stream, req.model.as_deref(), &shared, &cmd_tx) {
                return;
            }
            if !ensure_engine_ready_for_inference(&mut stream, &shared) {
                return;
            }
            let _in_flight = InFlightGuard::enter(&shared);
            let rendered = std::str::from_utf8(&body)
                .map_err(|e| e.to_string())
                .and_then(chat_format::parse_json)
                .and_then(|b| render_chat_request(&b, &shared));
            let rendered = rendered.and_then(|(p, f, s, parts, tl)| prepare_images(&parts).map(|im| (p, f, s, im, tl)));
            let (prompt_text, forced_tool, single_tool_call, images, tool_loop) = match rendered {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("[bad-request] /v1/chat/completions render failed: {e}");
                    write_json_response(
                        &mut stream,
                        "400 Bad Request",
                        &json!({"error": {"message": e, "type": "invalid_request_error"}}),
                    );
                    return;
                }
            };
            // No limit given: like OpenAI, generate until the answer ends or the lane's context is
            // full (a thinking model can spend hundreds of tokens before its answer starts).
            let max_tokens = req.max_completion_tokens.or(req.max_tokens).unwrap_or(default_max_tokens());
            let mut sampling = SamplingParams {
                temperature: req.temperature.unwrap_or_else(default_temperature),
                top_p: req.top_p.unwrap_or_else(default_top_p),
                top_k: req.top_k.unwrap_or_else(default_top_k),
                min_p: req.min_p.unwrap_or_else(default_min_p),
                repetition_penalty: req.repetition_penalty.unwrap_or_else(default_repetition_penalty),
                seed: unix_secs() ^ REQ_COUNTER.load(Ordering::Relaxed),
            };
            let (disallow_tool_calls, tool_loop_break_note) = match &tool_loop {
                Some(ToolLoopAction::SoftNudge { kind, repeats, summary }) => {
                    eprintln!("[tool-loop-detect] cross-turn soft nudge ({kind}, {repeats}x: {summary})");
                    if sampling.temperature < 0.6 {
                        sampling.temperature = 0.6;
                    }
                    (false, None)
                }
                Some(ToolLoopAction::HardBreak { kind, repeats, summary }) => {
                    eprintln!("[tool-loop-detect] cross-turn hard break ({kind}, {repeats}x: {summary})");
                    if sampling.temperature < 0.6 {
                        sampling.temperature = 0.6;
                    }
                    (
                        true,
                        Some(format!(
                            "[Tool-loop guard] Stopped repeated tool-calling loop ({kind}, {repeats}x: {summary}). Please review the previous tool output or adjust the request."
                        )),
                    )
                }
                None => (false, None),
            };
            let stop_strings = parse_stop_strings(&req.stop);
            let is_stream = req.stream.unwrap_or(false);
            let req_id = format!("chatcmpl-st-{}", REQ_COUNTER.fetch_add(1, Ordering::Relaxed));
            let created = unix_secs();

            let (ev_tx, ev_rx) = mpsc::channel();
            if cmd_tx
                .send(EngineCommand::Generate {
                    prompt_text,
                    is_chat: true,
                    forced_tool,
                    single_tool_call,
                    max_tokens,
                    sampling,
                    stop_strings,
                    cache_prompt: req.cache_prompt.unwrap_or(true),
                    learn_routing: req.learn_routing.unwrap_or(true),
                    ablate: req.ablate,
                    disallow_tool_calls,
                    tool_loop_break_note,
                    images,
                    event_tx: ev_tx,
                })
                .is_err()
            {
                write_json_response(&mut stream, "500 Internal Server Error", &json!({"error": "engine down"}));
                return;
            }

            if is_stream {
                let mut sse_started = false;
                let start_sse = |stream: &mut TcpStream, started: &mut bool| -> bool {
                    if *started {
                        return true;
                    }
                    if write_sse_headers(stream).is_err() {
                        return false;
                    }
                    let role_chunk = json!({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": SERVED_MODEL_NAME,
                        "choices": [{
                            "index": 0,
                            "delta": { "role": "assistant" },
                            "finish_reason": Value::Null
                        }]
                    });
                    if write!(stream, "data: {}\n\n", role_chunk).is_err() || stream.flush().is_err() {
                        return false;
                    }
                    *started = true;
                    true
                };

                while let Ok(ev) = ev_rx.recv() {
                    match ev {
                        StreamEvent::Admitted => {
                            if !start_sse(&mut stream, &mut sse_started) {
                                return;
                            }
                        }
                        StreamEvent::BadRequest { code, message } => {
                            let body = json!({"error": {"message": message, "type": "invalid_request_error", "code": code}});
                            if !sse_started {
                                write_json_response(&mut stream, "400 Bad Request", &body);
                            } else {
                                let _ = write!(stream, "data: {}\n\ndata: [DONE]\n\n", body);
                                let _ = stream.flush();
                            }
                            return;
                        }
                        StreamEvent::Delta { channel, text } => {
                            if !start_sse(&mut stream, &mut sse_started) {
                                return;
                            }
                            let delta = match channel {
                                OutputChannel::Thinking => json!({ "reasoning_content": text }),
                                OutputChannel::Text => json!({ "content": text }),
                            };
                            let chunk = json!({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": SERVED_MODEL_NAME,
                                "choices": [{
                                    "index": 0,
                                    "delta": delta,
                                    "finish_reason": Value::Null
                                }]
                            });
                            if write!(stream, "data: {}\n\n", chunk).is_err() || stream.flush().is_err() {
                                return;
                            }
                        }
                        StreamEvent::ToolCall { index, id, name, arguments } => {
                            if !start_sse(&mut stream, &mut sse_started) {
                                return;
                            }
                            let chunk = json!({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": SERVED_MODEL_NAME,
                                "choices": [{
                                    "index": 0,
                                    "delta": { "tool_calls": [{
                                        "index": index,
                                        "id": id,
                                        "type": "function",
                                        "function": { "name": name, "arguments": arguments }
                                    }]},
                                    "finish_reason": Value::Null
                                }]
                            });
                            if write!(stream, "data: {}\n\n", chunk).is_err() || stream.flush().is_err() {
                                return;
                            }
                        }
                        StreamEvent::Done {
                            finish_reason,
                            prompt_tokens,
                            completion_tokens,
                            cached_tokens,
                            ..
                        } => {
                            if !start_sse(&mut stream, &mut sse_started) {
                                return;
                            }
                            let end_chunk = json!({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": SERVED_MODEL_NAME,
                                "choices": [{
                                    "index": 0,
                                    "delta": {},
                                    "finish_reason": finish_reason
                                }],
                                "usage": {
                                    "prompt_tokens": prompt_tokens,
                                    "completion_tokens": completion_tokens,
                                    "total_tokens": prompt_tokens + completion_tokens,
                                    "prompt_tokens_details": { "cached_tokens": cached_tokens }
                                }
                            });
                            let _ = write!(stream, "data: {}\n\ndata: [DONE]\n\n", end_chunk);
                            let _ = stream.flush();
                            break;
                        }
                        StreamEvent::Heartbeat => {
                            if sse_started && (write!(stream, ": keepalive\n\n").is_err() || stream.flush().is_err()) {
                                return;
                            }
                        }
                        StreamEvent::Error(msg) => {
                            let body = json!({"error": {"message": msg, "type": "server_error"}});
                            if !sse_started {
                                write_json_response(&mut stream, "500 Internal Server Error", &body);
                            } else {
                                let _ = write!(stream, "data: {}\n\ndata: [DONE]\n\n", body);
                                let _ = stream.flush();
                            }
                            break;
                        }
                    }
                }
            } else {
                let mut content = String::new();
                let mut reasoning = String::new();
                let mut tool_calls: Vec<Value> = Vec::new();
                let mut finish_reason = "length";
                let (mut pt, mut ct, mut pf_s, mut dec_s, mut hit) = (0usize, 0usize, 0.0, 0.0, 1.0);
                let mut cached = 0usize;
                while let Ok(ev) = ev_rx.recv() {
                    match ev {
                        StreamEvent::Admitted => {}
                        StreamEvent::BadRequest { code, message } => {
                            write_json_response(
                                &mut stream,
                                "400 Bad Request",
                                &json!({"error": {"message": message, "type": "invalid_request_error", "code": code}}),
                            );
                            return;
                        }
                        StreamEvent::Heartbeat => {
                            if peer_disconnected(&stream) {
                                return;
                            }
                        }
                        StreamEvent::Delta { channel, text } => match channel {
                            OutputChannel::Thinking => reasoning.push_str(&text),
                            OutputChannel::Text => content.push_str(&text),
                        },
                        StreamEvent::ToolCall { id, name, arguments, .. } => tool_calls.push(json!({
                            "id": id,
                            "type": "function",
                            "function": { "name": name, "arguments": arguments }
                        })),
                        StreamEvent::Done {
                            finish_reason: fr,
                            prompt_tokens,
                            completion_tokens,
                            cached_tokens,
                            prefill_secs,
                            decode_secs,
                            vram_hit_rate,
                        } => {
                            finish_reason = fr;
                            cached = cached_tokens;
                            pt = prompt_tokens;
                            ct = completion_tokens;
                            pf_s = prefill_secs;
                            dec_s = decode_secs;
                            hit = vram_hit_rate;
                            break;
                        }
                        StreamEvent::Error(msg) => {
                            write_json_response(&mut stream, "500 Internal Server Error", &json!({"error": {"message": msg, "type": "server_error"}}));
                            return;
                        }
                    }
                }
                let mut message = json!({
                    "role": "assistant",
                    "content": if content.is_empty() && !tool_calls.is_empty() { Value::Null } else { Value::String(content) },
                });
                if !reasoning.is_empty() {
                    message["reasoning_content"] = Value::String(reasoning);
                }
                if !tool_calls.is_empty() {
                    message["tool_calls"] = Value::Array(tool_calls);
                }
                let resp = json!({
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": SERVED_MODEL_NAME,
                    "choices": [{
                        "index": 0,
                        "message": message,
                        "finish_reason": finish_reason
                    }],
                    "usage": {
                        "prompt_tokens": pt,
                        "completion_tokens": ct,
                        "total_tokens": pt + ct,
                        "prompt_tokens_details": { "cached_tokens": cached }
                    },
                    "timings": {
                        "prompt_ms": pf_s * 1000.0,
                        "prompt_per_second": (pt - cached) as f64 / pf_s.max(1e-6),
                        "predicted_per_second": ct as f64 / dec_s.max(1e-6),
                        "vram_hit_rate_pct": hit * 100.0
                    }
                });
                write_json_response(&mut stream, "200 OK", &resp);
            }
        }
        ("POST", "/v1/completions") => {
            let req: CompletionReq = match serde_json::from_slice(&body) {
                Ok(r) => r,
                Err(e) => {
                    write_json_response(
                        &mut stream,
                        "400 Bad Request",
                        &json!({"error": {"message": e.to_string(), "type": "invalid_request_error"}}),
                    );
                    return;
                }
            };
            if !maybe_switch_for_requested_model(&mut stream, req.model.as_deref(), &shared, &cmd_tx) {
                return;
            }
            if !ensure_engine_ready_for_inference(&mut stream, &shared) {
                return;
            }
            let _in_flight = InFlightGuard::enter(&shared);
            let prompt_text = match &req.prompt {
                Value::String(s) => s.clone(),
                Value::Array(arr) => arr
                    .first()
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                _ => String::new(),
            };
            let max_tokens = req.max_tokens.unwrap_or(default_max_tokens());
            let sampling = SamplingParams {
                temperature: req.temperature.unwrap_or_else(default_temperature),
                top_p: req.top_p.unwrap_or_else(default_top_p),
                top_k: req.top_k.unwrap_or_else(default_top_k),
                min_p: req.min_p.unwrap_or_else(default_min_p),
                repetition_penalty: req.repetition_penalty.unwrap_or_else(default_repetition_penalty),
                seed: unix_secs() ^ REQ_COUNTER.load(Ordering::Relaxed),
            };
            let stop_strings = parse_stop_strings(&req.stop);
            let is_stream = req.stream.unwrap_or(false);
            let req_id = format!("cmpl-st-{}", REQ_COUNTER.fetch_add(1, Ordering::Relaxed));
            let created = unix_secs();

            let (ev_tx, ev_rx) = mpsc::channel();
            if cmd_tx
                .send(EngineCommand::Generate {
                    prompt_text,
                    is_chat: false,
                    forced_tool: None,
                    single_tool_call: false,
                    max_tokens,
                    sampling,
                    stop_strings,
                    cache_prompt: req.cache_prompt.unwrap_or(true),
                    learn_routing: req.learn_routing.unwrap_or(true),
                    ablate: req.ablate,
                    disallow_tool_calls: false,
                    tool_loop_break_note: None,
                    images: Vec::new(),
                    event_tx: ev_tx,
                })
                .is_err()
            {
                write_json_response(&mut stream, "500 Internal Server Error", &json!({"error": "engine down"}));
                return;
            }

            if is_stream {
                let mut sse_started = false;
                let start_sse = |stream: &mut TcpStream, started: &mut bool| -> bool {
                    if *started {
                        return true;
                    }
                    if write_sse_headers(stream).is_err() {
                        return false;
                    }
                    *started = true;
                    true
                };
                while let Ok(ev) = ev_rx.recv() {
                    match ev {
                        StreamEvent::Admitted => {
                            if !start_sse(&mut stream, &mut sse_started) {
                                return;
                            }
                        }
                        StreamEvent::BadRequest { code, message } => {
                            let body = json!({"error": {"message": message, "type": "invalid_request_error", "code": code}});
                            if !sse_started {
                                write_json_response(&mut stream, "400 Bad Request", &body);
                            } else {
                                let _ = write!(stream, "data: {}\n\ndata: [DONE]\n\n", body);
                                let _ = stream.flush();
                            }
                            return;
                        }
                        StreamEvent::ToolCall { .. } => {}
                        StreamEvent::Delta { text, .. } => {
                            if !start_sse(&mut stream, &mut sse_started) {
                                return;
                            }
                            let chunk = json!({
                                "id": req_id,
                                "object": "text_completion",
                                "created": created,
                                "model": SERVED_MODEL_NAME,
                                "choices": [{
                                    "index": 0,
                                    "text": text,
                                    "finish_reason": Value::Null
                                }]
                            });
                            if write!(stream, "data: {}\n\n", chunk).is_err() || stream.flush().is_err() {
                                return;
                            }
                        }
                        StreamEvent::Done {
                            finish_reason,
                            prompt_tokens,
                            completion_tokens,
                            cached_tokens,
                            ..
                        } => {
                            if !start_sse(&mut stream, &mut sse_started) {
                                return;
                            }
                            let end_chunk = json!({
                                "id": req_id,
                                "object": "text_completion",
                                "created": created,
                                "model": SERVED_MODEL_NAME,
                                "choices": [{
                                    "index": 0,
                                    "text": "",
                                    "finish_reason": finish_reason
                                }],
                                "usage": {
                                    "prompt_tokens": prompt_tokens,
                                    "completion_tokens": completion_tokens,
                                    "total_tokens": prompt_tokens + completion_tokens,
                                    "prompt_tokens_details": { "cached_tokens": cached_tokens }
                                }
                            });
                            let _ = write!(stream, "data: {}\n\ndata: [DONE]\n\n", end_chunk);
                            let _ = stream.flush();
                            break;
                        }
                        StreamEvent::Heartbeat => {
                            if sse_started && (write!(stream, ": keepalive\n\n").is_err() || stream.flush().is_err()) {
                                return;
                            }
                        }
                        StreamEvent::Error(msg) => {
                            let body = json!({"error": {"message": msg, "type": "server_error"}});
                            if !sse_started {
                                write_json_response(&mut stream, "500 Internal Server Error", &body);
                            } else {
                                let _ = write!(stream, "data: {}\n\ndata: [DONE]\n\n", body);
                                let _ = stream.flush();
                            }
                            break;
                        }
                    }
                }
            } else {
                let mut text = String::new();
                let mut finish_reason = "length";
                let (mut pt, mut ct, mut pf_s, mut dec_s, mut hit) = (0usize, 0usize, 0.0, 0.0, 1.0);
                let mut cached = 0usize;
                while let Ok(ev) = ev_rx.recv() {
                    match ev {
                        StreamEvent::Admitted => {}
                        StreamEvent::BadRequest { code, message } => {
                            write_json_response(
                                &mut stream,
                                "400 Bad Request",
                                &json!({"error": {"message": message, "type": "invalid_request_error", "code": code}}),
                            );
                            return;
                        }
                        StreamEvent::Heartbeat => {
                            if peer_disconnected(&stream) {
                                return;
                            }
                        }
                        StreamEvent::Delta { text: piece, .. } => text.push_str(&piece),
                        StreamEvent::ToolCall { .. } => {}
                        StreamEvent::Done {
                            finish_reason: fr,
                            prompt_tokens,
                            completion_tokens,
                            cached_tokens,
                            prefill_secs,
                            decode_secs,
                            vram_hit_rate,
                        } => {
                            finish_reason = fr;
                            cached = cached_tokens;
                            pt = prompt_tokens;
                            ct = completion_tokens;
                            pf_s = prefill_secs;
                            dec_s = decode_secs;
                            hit = vram_hit_rate;
                            break;
                        }
                        StreamEvent::Error(msg) => {
                            write_json_response(&mut stream, "500 Internal Server Error", &json!({"error": {"message": msg, "type": "server_error"}}));
                            return;
                        }
                    }
                }
                let resp = json!({
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": SERVED_MODEL_NAME,
                    "choices": [{
                        "index": 0,
                        "text": text,
                        "finish_reason": finish_reason
                    }],
                    "usage": {
                        "prompt_tokens": pt,
                        "completion_tokens": ct,
                        "total_tokens": pt + ct,
                        "prompt_tokens_details": { "cached_tokens": cached }
                    },
                    "timings": {
                        "prompt_ms": pf_s * 1000.0,
                        "prompt_per_second": (pt - cached) as f64 / pf_s.max(1e-6),
                        "predicted_per_second": ct as f64 / dec_s.max(1e-6),
                        "vram_hit_rate_pct": hit * 100.0
                    }
                });
                write_json_response(&mut stream, "200 OK", &resp);
            }
        }
        _ => {
            write_json_response(
                &mut stream,
                "404 Not Found",
                &json!({"error": {"message": format!("unknown route {method} {path}"), "type": "invalid_request_error"}}),
            );
        }
    }
}

#[cfg(test)]
mod loop_detect_tests {
    use super::{detect_loop, LoopHit};

    #[test]
    fn catches_single_token_and_short_phrase_loops() {
        let single = vec![42u32; 24];
        assert_eq!(detect_loop(&single, false, false), Some(LoopHit::Exact { period: 1, repeats: 24 }));
        assert_eq!(detect_loop(&vec![42u32; 12], false, false), None);

        let phrase = vec![1u32, 2, 3, 4];
        let mut seq = Vec::new();
        for _ in 0..8 {
            seq.extend_from_slice(&phrase);
        }
        assert_eq!(detect_loop(&seq, false, false), Some(LoopHit::Exact { period: 4, repeats: 8 }));
        let idx = seq.len() - 4;
        seq[idx] = 99;
        assert_eq!(detect_loop(&seq, false, false), None);
    }

    #[test]
    fn catches_exact_one_paragraph_loop() {
        let para: Vec<u32> = (1000..1120).collect(); // 120-token paragraph
        let mut seq = vec![10, 20, 30];
        seq.extend_from_slice(&para);
        seq.extend_from_slice(&para);
        assert_eq!(detect_loop(&seq, true, false), None); // 2 copies: not yet
        seq.extend_from_slice(&para);
        assert_eq!(detect_loop(&seq, true, false), Some(LoopHit::Exact { period: 120, repeats: 3 }));
    }

    #[test]
    fn catches_fuzzy_mutated_paragraph_loop_and_ignores_diffs_and_tool_json() {
        // 120-token paragraph repeated with a few mutated tokens each pass (no exact period).
        let base: Vec<u32> = (5000..5120).collect();
        let mut seq: Vec<u32> = Vec::new();
        for rep in 0..6u32 {
            let mut p = base.clone();
            p[0] = 90_000 + rep;
            p[60] = 91_000 + rep;
            seq.extend_from_slice(&p);
        }
        // Align length to a multiple of 16 (>= 512) where fuzzy check runs.
        let n = (seq.len() / 16) * 16;
        let hit = detect_loop(&seq[..n], true, false);
        assert!(matches!(hit, Some(LoopHit::Fuzzy { pct }) if pct >= 60), "got {hit:?}");
        // Inside ToolJson, fuzzy check is disabled so repetitive HTML/code edits aren't cut off.
        assert_eq!(detect_loop(&seq[..n], false, true), None);

        // A 2-copy before/after diff (e.g. old_text + new_text of 260 tokens) must NOT trigger fuzzy.
        let mut diff: Vec<u32> = (2000..2260).collect();
        let mut after = diff.clone();
        after[130] = 99_999;
        diff.extend_from_slice(&after);
        let dn = (diff.len() / 16) * 16;
        assert_eq!(detect_loop(&diff[..dn], false, false), None);
        assert_eq!(detect_loop(&diff[..dn], true, false), None);

        // Distinct non-repeating tokens must never trigger.
        let normal: Vec<u32> = (0..1024).collect();
        assert_eq!(detect_loop(&normal, true, false), None);
        assert_eq!(detect_loop(&normal, false, false), None);
    }

    #[test]
    fn canonicalize_tool_args_ignores_key_order_and_whitespace() {
        let a = super::tool_call_signature("read_file", r#" { "b" : 2, "a": 1 } "#);
        let b = super::tool_call_signature("read_file", r#"{"a":1,"b":2}"#);
        assert_eq!(a, b);
    }

    fn tool_turn(calls: &[(&str, &str)]) -> [crate::chat_format::OJson; 2] {
        use crate::chat_format::parse_json;
        let tc_json: Vec<String> = calls
            .iter()
            .enumerate()
            .map(|(i, (n, a))| {
                format!(
                    r#"{{"id":"c{i}","type":"function","function":{{"name":{},"arguments":{}}}}}"#,
                    serde_json::to_string(n).unwrap(),
                    serde_json::to_string(a).unwrap()
                )
            })
            .collect();
        let asst = parse_json(&format!(
            r#"{{"role":"assistant","content":null,"tool_calls":[{}]}}"#,
            tc_json.join(",")
        ))
        .unwrap();
        let tool = parse_json(r#"{"role":"tool","tool_call_id":"c0","content":"ok"}"#).unwrap();
        [asst, tool]
    }

    #[test]
    fn cross_turn_exact_repeat_nudges_then_breaks_and_resets_on_user_turn() {
        use super::{detect_cross_turn_tool_loop, ToolLoopAction};
        use crate::chat_format::parse_json;

        let user = parse_json(r#"{"role":"user","content":"Check x"}"#).unwrap();
        let mut msgs = vec![user.clone()];
        for _ in 0..2 {
            msgs.extend(tool_turn(&[("read_file", r#"{"path":"x.rs"}"#)]));
        }
        assert_eq!(detect_cross_turn_tool_loop(&msgs, 3, 5), None);

        // 3rd identical call (with reordered keys) -> SoftNudge
        msgs.extend(tool_turn(&[("read_file", r#"{ "path" : "x.rs" }"#)]));
        assert_eq!(
            detect_cross_turn_tool_loop(&msgs, 3, 5),
            Some(ToolLoopAction::SoftNudge {
                kind: "exact_repeat",
                repeats: 3,
                summary: "read_file".into(),
            })
        );

        // 5th identical call -> HardBreak
        msgs.extend(tool_turn(&[("read_file", r#"{"path":"x.rs"}"#)]));
        msgs.extend(tool_turn(&[("read_file", r#"{"path":"x.rs"}"#)]));
        assert_eq!(
            detect_cross_turn_tool_loop(&msgs, 3, 5),
            Some(ToolLoopAction::HardBreak {
                kind: "exact_repeat",
                repeats: 5,
                summary: "read_file".into(),
            })
        );

        // New user turn resets the window.
        msgs.push(parse_json(r#"{"role":"user","content":"Now try y"}"#).unwrap());
        msgs.extend(tool_turn(&[("read_file", r#"{"path":"x.rs"}"#)]));
        assert_eq!(detect_cross_turn_tool_loop(&msgs, 3, 5), None);
    }

    #[test]
    fn cross_turn_ping_pong_cycle_nudges_then_breaks() {
        use super::{detect_cross_turn_tool_loop, ToolLoopAction};
        use crate::chat_format::parse_json;

        let mut msgs = vec![parse_json(r#"{"role":"user","content":"Fix bug"}"#).unwrap()];
        msgs.extend(tool_turn(&[("read_file", r#"{"path":"a"}"#)]));
        msgs.extend(tool_turn(&[("grep", r#"{"q":"b"}"#)]));
        msgs.extend(tool_turn(&[("read_file", r#"{"path":"a"}"#)]));
        assert_eq!(detect_cross_turn_tool_loop(&msgs, 3, 5), None);

        msgs.extend(tool_turn(&[("grep", r#"{"q":"b"}"#)]));
        assert_eq!(
            detect_cross_turn_tool_loop(&msgs, 3, 5),
            Some(ToolLoopAction::SoftNudge {
                kind: "ping_pong_cycle",
                repeats: 2,
                summary: "read_file <-> grep".into(),
            })
        );

        msgs.extend(tool_turn(&[("read_file", r#"{"path":"a"}"#)]));
        msgs.extend(tool_turn(&[("grep", r#"{"q":"b"}"#)]));
        assert_eq!(
            detect_cross_turn_tool_loop(&msgs, 3, 5),
            Some(ToolLoopAction::HardBreak {
                kind: "ping_pong_cycle",
                repeats: 3,
                summary: "read_file <-> grep".into(),
            })
        );
    }

    #[test]
    fn render_chat_request_preserves_prefix_and_appends_nudge_on_loop() {
        use super::{render_chat_request_with, ToolLoopAction};
        use crate::chat_format::{parse_json, OJson};

        let tools = r#"[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}]"#;
        let base_body = parse_json(&format!(
            r#"{{
                "tools": {tools},
                "messages": [
                    {{"role":"system","content":"You are helpful."}},
                    {{"role":"user","content":"Check x"}},
                    {{"role":"assistant","content":null,"tool_calls":[{{"id":"c1","type":"function","function":{{"name":"read_file","arguments":"{{\"path\":\"x\"}}"}}}}]}},
                    {{"role":"tool","tool_call_id":"c1","content":"ok"}},
                    {{"role":"assistant","content":null,"tool_calls":[{{"id":"c2","type":"function","function":{{"name":"read_file","arguments":"{{\"path\":\"x\"}}"}}}}]}},
                    {{"role":"tool","tool_call_id":"c2","content":"ok"}}
                ]
            }}"#
        ))
        .unwrap();

        let loop_body = parse_json(&format!(
            r#"{{
                "tools": {tools},
                "messages": [
                    {{"role":"system","content":"You are helpful."}},
                    {{"role":"user","content":"Check x"}},
                    {{"role":"assistant","content":null,"tool_calls":[{{"id":"c1","type":"function","function":{{"name":"read_file","arguments":"{{\"path\":\"x\"}}"}}}}]}},
                    {{"role":"tool","tool_call_id":"c1","content":"ok"}},
                    {{"role":"assistant","content":null,"tool_calls":[{{"id":"c2","type":"function","function":{{"name":"read_file","arguments":"{{\"path\":\"x\"}}"}}}}]}},
                    {{"role":"tool","tool_call_id":"c2","content":"ok"}},
                    {{"role":"assistant","content":null,"tool_calls":[{{"id":"c3","type":"function","function":{{"name":"read_file","arguments":"{{\"path\":\"x\"}}"}}}}]}},
                    {{"role":"tool","tool_call_id":"c3","content":"ok"}}
                ]
            }}"#
        ))
        .unwrap();

        let low = OJson::Str("low".into());
        let (p_base, _, _, _, tl_base) = render_chat_request_with(&base_body, Some(&low), false, false).unwrap();
        let (p_loop, _, _, _, tl_loop) = render_chat_request_with(&loop_body, Some(&low), false, false).unwrap();
        assert_eq!(tl_base, None);
        assert!(matches!(tl_loop, Some(ToolLoopAction::SoftNudge { repeats: 3, .. })));
        assert!(p_loop.starts_with(&p_base), "prefix changed; prefix cache would miss");
        assert!(p_loop.contains("[Tool-loop guard]"));
    }
}

#[cfg(test)]
mod reasoning_tests {
    use super::render_chat_request_with;
    use crate::chat_format::{parse_json, OJson};

    #[test]
    fn default_effort_and_strip_preserve_work_without_request_fields() {
        let body = parse_json(
            r#"{
                "messages": [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi!", "reasoning_content": "HIDDEN_HISTORY_THINKING"},
                    {"role": "user", "content": "Next step"}
                ]
            }"#,
        )
        .unwrap();
        let low = OJson::Str("low".into());
        let (prompt, _, _, _, _) = render_chat_request_with(&body, Some(&low), false, false).unwrap();
        assert!(prompt.contains("Thinking effort level: 0.2"));
        assert!(!prompt.contains("HIDDEN_HISTORY_THINKING"));
        assert!(prompt.contains("Hi!"));

        // When client specifies reasoning_effort and override=false, client wins.
        let body_high = parse_json(
            r#"{"reasoning_effort": "high", "messages": [{"role": "user", "content": "Hi"}]}"#,
        )
        .unwrap();
        let (p_cli, _, _, _, _) = render_chat_request_with(&body_high, Some(&low), false, false).unwrap();
        assert!(p_cli.contains("Thinking effort level: 0.9"));

        // When override=true, server default wins even if client sent "high".
        let (p_ov, _, _, _, _) = render_chat_request_with(&body_high, Some(&low), true, false).unwrap();
        assert!(p_ov.contains("Thinking effort level: 0.2"));
    }
}

#[cfg(test)]
mod profile_server_tests {
    use super::*;
    use crate::profiles::{EngineProfile, ExpertMode, KvMode, ProfileStore};

    fn test_shared_state(dir: &std::path::Path, model_path: PathBuf) -> Arc<SharedServerState> {
        let mut store = ProfileStore::builtin_defaults();
        store.profiles.get_mut("daily").unwrap().model_path = Some(model_path.clone());
        let mut night = store.profiles["daily"].clone();
        night.id = "night".into();
        night.label = "Night".into();
        night.reasoning_effort = "high".into();
        night.max_ctx = 32_768; // <= daily 49_152 for hot-swap metadata test
        store.profiles.insert("night".into(), night);

        let loaded_prof = store.profiles["daily"].clone();
        let hw = crate::webui::HardwareInfo {
            available: false,
            device_name: "Test".into(),
            device_arch: String::new(),
            kernel_arch: String::new(),
            total_vram_gib: 16.0,
            free_vram_gib: 14.0,
            system_mem: crate::profiles::SystemMemoryInfo {
                total_ram_gib: 32.0,
                avail_ram_gib: 24.0,
                dxgi_usage_gib: Some(1.5),
                dxgi_budget_gib: Some(13.8),
                dxgi_dedicated_gib: Some(15.9),
            },
        };
        let dummy_info = ModelInfo {
            source: "gguf".into(),
            gguf_path: Some(model_path.to_string_lossy().into_owned()),
            checkpoint_path: Some(model_path.to_string_lossy().into_owned()),
            active_profile: "daily".into(),
            expert_mode: "auto".into(),
            dflash2_dir: None,
            max_ctx: 49_152,
            kv_fmt: "k8v4".into(),
            spec: true,
            drafter: None,
            lm_head: "Q4_K".into(),
            experts_resident: 3072,
            kv_vram_gib: 0.5,
            vram_free_gib: Some(5.0),
            vram_total_gib: Some(15.9),
            load_secs: 1.0,
            reasoning_effort: "medium".into(),
            ablate_available: false,
            ablate_enabled: false,
            ablate_fitted_on: None,
            ablate_scale: None,
            ablate_n_steered: None,
            ablate_path: None,
            vision: false,
            mmproj_path: None,
        };
        Arc::new(SharedServerState {
            lifecycle: Mutex::new(ServerLifecycle::Ready { model_info: dummy_info }),
            hardware: Mutex::new(hw),
            reasoning_effort: RwLock::new(Some("medium".into())),
            profiles: Mutex::new(store),
            profiles_path: dir.join("profiles.json"),
            loaded_profile: Mutex::new(Some(loaded_prof)),
            in_flight: (Mutex::new(0), std::sync::Condvar::new()),
            profile_switch_lock: Mutex::new(()),
            host: "127.0.0.1".into(),
            port: 8890,
        })
    }

    #[test]
    fn v1_models_lists_default_and_virtual_profile_ids() {
        let dir = std::env::temp_dir().join("fulltide_srv_models_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sh = test_shared_state(&dir, dir.join("m.gguf"));
        let v = v1_models_json(&sh);
        let ids: Vec<&str> = v["data"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|x| x["id"].as_str())
            .collect();
        assert!(ids.contains(&"inkling-2-mini"));
        assert!(ids.contains(&"inkling-2-mini-daily"));
        assert!(ids.contains(&"inkling-2-mini-night"));
        assert!(ids.contains(&"inkling-2-mini-fast"));
        assert!(ids.contains(&"inkling-2-mini-native"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn activate_profile_hot_swaps_metadata_without_unload() {
        let dir = std::env::temp_dir().join("fulltide_srv_hotswap_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sh = test_shared_state(&dir, dir.join("m.gguf"));
        let (tx, rx) = mpsc::channel::<EngineCommand>();

        let sh_w = sh.clone();
        let worker = thread::spawn(move || {
            while let Ok(cmd) = rx.recv() {
                match cmd {
                    EngineCommand::UpdateMetadata { profile_id, reasoning_effort, max_ctx, reply_tx } => {
                        let mut info = match sh_w.lifecycle.lock().unwrap().clone() {
                            ServerLifecycle::Ready { model_info } => model_info,
                            _ => unreachable!(),
                        };
                        info.active_profile = profile_id;
                        info.reasoning_effort = reasoning_effort;
                        info.max_ctx = max_ctx;
                        *sh_w.lifecycle.lock().unwrap() = ServerLifecycle::Ready { model_info: info.clone() };
                        let _ = reply_tx.send(Ok(info));
                    }
                    EngineCommand::Load { .. } => panic!("must not reload on metadata-only hot swap"),
                    _ => {}
                }
            }
        });

        let res = activate_profile_locked("night", 1000, &sh, &tx).unwrap();
        assert_eq!(res["hot_swapped"], true);
        assert_eq!(res["reloaded"], false);
        assert_eq!(sh.profiles.lock().unwrap().active_id, "night");
        assert_eq!(sh.reasoning_effort.read().unwrap().as_deref(), Some("high"));

        drop(tx);
        let _ = worker.join();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn activate_profile_returns_409_when_in_flight_and_400_on_bad_path_without_unloading() {
        let dir = std::env::temp_dir().join("fulltide_srv_guard_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let fake_native = dir.join("native_ok");
        std::fs::create_dir_all(&fake_native).unwrap();
        std::fs::write(fake_native.join("tokenizer.json"), b"{}").unwrap();
        std::fs::write(fake_native.join("experts.stide"), b"stide").unwrap();
        std::fs::write(fake_native.join("model-00001-of-00001.safetensors"), b"st").unwrap();

        let sh = test_shared_state(&dir, dir.join("m.gguf"));
        {
            let mut store = sh.profiles.lock().unwrap();
            store.profiles.insert(
                "bad".into(),
                EngineProfile {
                    id: "bad".into(),
                    label: "Bad".into(),
                    description: String::new(),
                    model_path: Some(dir.join("does_not_exist.gguf")),
                    dflash2_dir: None,
                    max_ctx: 65_536,
                    kv_mode: KvMode::K8v4,
                    expert_mode: ExpertMode::Auto,
                    spec: false,
                    reasoning_effort: "low".into(),
                    desktop_reserve_mib: 1024,
                    lanes: 1,
                },
            );
            store.profiles.get_mut("native").unwrap().model_path = Some(fake_native);
        }
        let (tx, rx) = mpsc::channel::<EngineCommand>();

        // 1. Bad path fails pre-flight (400) and keeps active engine Ready on "daily"
        let err_bad = activate_profile_locked("bad", 500, &sh, &tx).unwrap_err();
        assert_eq!(err_bad.0, 400);
        assert!(matches!(*sh.lifecycle.lock().unwrap(), ServerLifecycle::Ready { .. }));
        assert_eq!(sh.profiles.lock().unwrap().active_id, "daily");
        assert!(rx.try_recv().is_err(), "Load command must not be sent on pre-flight failure");

        // 2. Valid reload target returns 409 engine_busy when an inference stream is in flight
        let _guard = InFlightGuard::enter(&sh);
        let err_busy = activate_profile_locked("native", 0, &sh, &tx).unwrap_err();
        assert_eq!(err_busy.0, 409);
        assert_eq!(err_busy.1, "engine_busy");
        assert!(rx.try_recv().is_err(), "Load command must not be sent while in_flight > 0");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
