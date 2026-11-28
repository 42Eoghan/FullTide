# FullTide

**100%-VRAM GGUF MoE fork of SmallTide (GSQ-RCO IQ3_S & UD-Q2_K_XL, Wave32 IQ/Q + FP8_SWZ16x32 kernels) — ~100 tok/s & 128K–144K zero-spill context on a 16 GB RX 9060 XT.**

FullTide is an MIT-licensed fork of [`raspy135/SmallTide`](https://github.com/raspy135/SmallTide) (Ryan Kojima). While upstream SmallTide streams ~21 GB native BF16/NVFP4/MXFP8 safetensors weights with dynamic RAM/NVMe expert swaps, FullTide runs quantized GGUF checkpoints **100% resident in 16 GB GDDR6 VRAM** (`3,072 / 3,072` experts on-card, zero PCIe rescues, `0%` skipped routing weight) using standalone Rust + native RDNA 4 HIP kernels — with zero `llama.cpp`, `ggml`, `rocBLAS`, or Python runtime dependencies.

---

## What FullTide Adds over Upstream SmallTide

- **100% VRAM Expert Residency (`3,072 / 3,072`):** Every routed expert across all 24 physical (48 logical) layers fits inside 16 GB VRAM simultaneously — **0 PCIe rescues** and **0% skipped routing weight**.
- **16 Wave32 GGUF MoE HIP Kernels (`0` VGPR spill):** Native RDNA 4 GPU dequantization and fused SwiGLU/accumulators for `IQ1_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `Q2_0`, `MXFP4`, `NVFP4`, plus native `Q4_K` / `Q5_K` / `Q6_K` `lm_head`.
- **`FP8_SWZ16x32` Swizzled Dense WMMA Tiles:** Swizzled FP8 dense weight layout delivering **+11.1% decode throughput** on `GSQ-RCO IQ3_S` with DFlash 2.
- **`inkling2_loop` GGUF Loader & Header Advisor:** Fast (<20 ms) header-only GGUF validator checking architecture and GPU quant types and estimating VRAM budgets across `32K`–`128K` (`k8v4` & `fp8`).
- **Embedded Web UI (`GET /`), Standby Mode & Hot-Reload:** Run `fulltide.cmd` with no `.env` to enter Standby mode on `http://127.0.0.1:8890`, browse local folders/drives, inspect GGUFs, load/unload/hot-reload models (freeing 100% VRAM before loading the next model), save `.env`, and chat with streaming SSE + collapsible `<thinking>` drawer.
- **Live `/expert-map` with 0 ms Closed Overhead:** Lock-free `AtomicU64` poll tracking skips device-to-host route copies whenever the Expert Map is closed (`0.00 ms` hot-path overhead), and streams live `3,072 / 3,072` residency + animated token routes when open.
- **Pageable `SeqSnapshot` (`174.4 MiB` shared RAM):** Stores prefix-cache snapshots in pageable host RAM via a single 16 MiB pinned staging buffer instead of consuming multi-GB page-locked host memory (`hipError_t=719` safe).
- **Sampling & Reasoning Controls:** Supports `top_k=0`, `min_p`, and `SMALLTIDE_REASONING_EFFORT` / `SMALLTIDE_REASONING_EFFORT_OVERRIDE` / `SMALLTIDE_REASONING_PRESERVE`.

---

## Verified Performance (RX 9060 XT 16 GB, `gfx1200`, Windows 11)

**Plain `T=1`** (speculative decoding OFF) and **DFlash 2 Lossless** (speculative decoding ON, exact rejection sampling) are reported strictly separately.

### `GSQ-RCO IQ3_S` (`11.4 GB` disk — Recommended Quality)

| Mode / Benchmark | Config | Speed / Result | VRAM / Notes |
| --- | --- | --- | --- |
| **DFlash 2 Lossless** (`128K` API) | `128K k8v4 + DFlash 2` | **101.84 tok/s** med / **106.72 tok/s** avg | `12.91 / 13.41 GiB`, `0` spill |
| **DFlash 2 Lossless** (`48K` API / ABBA) | `48K k8v4 + DFlash 2` | **104.20 tok/s** med (`89.30` ABBA quicksort) | `3,072 / 3,072` experts resident |
| **Context Ceiling** (`k8v4 + DFlash 2`) | `144K` clean / `160K` DXGI max | `0` spill | `174.4 MiB` shared RAM (`SeqSnapshot`) |
| **Plain `T=1`** (DFlash 2 OFF) | `64K fp8` | **57.74 tok/s** API (`57.16` ABBA) | Deterministic single-token path |
| **Agentic (OpenCode)** | `4/4` tasks | **96.6 tok/s** median | Full tool-calling pass |
| **Parity & Long-Context Recall** | Tier-1 parity / `55.8K` NIAH | **3/3** `cos = 1.0`, `KLD <= 5.05e-10` · **3/3** needles | Exact CPU/GPU parity & zero-drop recall |

### `UD-Q2_K_XL` (`9.1 GB` disk — Fastest / Extra VRAM Headroom)

| Mode / Benchmark | Config | Speed / Result | Notes |
| --- | --- | --- | --- |
| **DFlash 2 Lossless** (`64K fp8`) | `64K fp8 + DFlash 2` | **119.00 tok/s** ABBA (`4.77 tok/step`) | `91.70 tok/s` med on short code; `5+ GiB` free |
| **Plain `T=1`** (DFlash 2 OFF) | `64K fp8` | **65.91 tok/s** FLAT / **65.25 tok/s** SWZ | Single-token baseline |
| **Prompt Prefill (`pp4k`)** | `4K` prompt | **1,665.3 tok/s** | Batched prefill |
| **Agentic (OpenCode)** | `4/4` tasks | **88.5–102.0 tok/s** | Full tool-calling pass |

### Comparison vs. Upstream `SmallTide v0.1.1` on RX 9060 XT 16 GB

| Engine (RX 9060 XT 16 GB, Windows 11) | Weights | Resident Experts | Decode Speed |
| --- | --- | ---: | --- |
| Upstream `SmallTide v0.1.1` *(community report)* | Native safetensors + `.stide` | `2,187 / 3,072` (PCIe rescues) | `48–71 tok/s` |
| **FullTide v0.1.0** (`GSQ-RCO IQ3_S + DFlash 2`) | GGUF `IQ3_S` | **`3,072 / 3,072` (100% VRAM)** | **`101.84–106.72 tok/s`** (`128K k8v4`) |
| **FullTide v0.1.0** (`UD-Q2_K_XL + DFlash 2`) | GGUF `UD-Q2_K_XL` | **`3,072 / 3,072` (100% VRAM)** | **`119.00 tok/s`** (`64K fp8` ABBA) |

---

## Supported Hardware (RDNA 4)

`fulltide.exe` embeds ahead-of-time compiled `.hsaco` GPU kernels for both `gfx1201` and `gfx1200` and selects the matching architecture at runtime.

| Architecture | Cards | Kernel Status | Hardware Status |
| --- | --- | --- | --- |
| `gfx1200` | **Radeon RX 9060 XT 16 GB** | Compiled & ELF-verified (`Wave32`, `0` spill) | **Verified** on Windows 11 (Adrenalin `>= 26.10.44`) — all primary benchmarks above. |
| `gfx1201` | **Radeon RX 9070 / RX 9070 XT / Radeon AI PRO R9700** | Dual-arch `.hsaco` compiled & ELF-verified (`Wave32`, `0` spill) and embedded in `fulltide.exe` | **Untested live on `gfx1201` hardware.** Upstream & RX 9070 / 9070 XT testers are warmly invited to run `.\fulltide.cmd probe` and report results! |

> **Note:** 8 GB cards and RDNA 3 (`gfx1100`) or older GPUs are not supported.

---

## Quick Start (Windows 11 — No Rust or ROCm SDK Needed)

1. **Download and extract** `FullTide-v0.1.0-windows-x64-rdna4.zip`.
2. **Download a GGUF model + DFlash 2 drafter** into `models/` (or anywhere on disk):
   - **Recommended Quality (~99% fidelity, `11.4 GB`):** [`ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) → `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`
   - **Fastest / Extra VRAM Headroom (`9.1 GB`):** [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) → `Inkling-2-Mini-UD-Q2_K_XL.gguf`
   - **Lossless Accelerator (~1.8x speed, `944 MB` disk / `395 MiB` VRAM):** [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) (`config.json` + `model.safetensors`)
3. **Launch FullTide:**

```powershell
.\fulltide.cmd
```

Double-clicking `fulltide.cmd` (or running it without arguments) starts the server on `http://127.0.0.1:8890` (entering **Standby** mode if no `.env` is configured yet) and opens the embedded **Web UI** in your default browser:

- **Chat:** Streaming SSE client to `/v1/chat/completions`, collapsible `<thinking>` reasoning drawer, live `tok/s` / TTFT / context counter, reasoning effort (`low`/`medium`/`high`), temperature, `max_tokens`, and Stop button.
- **Models & Config:** Built-in model advisor, local folder/drive browser, auto-scanner (`./models`), instant <20 ms GGUF Inspector & VRAM estimator, one-click presets (`128K k8v4 + DFlash2`, `64K k8v4 + DFlash2`, `48K k8v4 + DFlash2`, `64K fp8 Plain T=1`), **Load Model** / **Unload** hot-reload, and **Save to `.env`**.
- **Expert Map:** Embedded live `/expert-map` view showing `3,072 / 3,072` VRAM residency and active token routes (`0.00 ms` overhead when closed).
- **API & Telemetry:** OpenAI endpoint URL, copyable `opencode.json` + `curl` snippets, and live `/v1/tide/stats` & hardware status.

### CLI Commands

```powershell
.\fulltide.cmd probe                          # Verify HIP runtime, GPU, and embedded RDNA 4 kernels
.\fulltide.cmd vram-probe                     # Measure DXGI resident VRAM budget vs shared memory
.\fulltide.cmd serve .env --open              # Start HTTP server + Web UI using .env and open browser
.\fulltide.cmd run -p "Hello world" -n 256    # One-shot CLI generation
```

---

## OpenCode Configuration

Point OpenCode (or any OpenAI-compatible client) at `http://127.0.0.1:8890/v1` with model `inkling-2-mini`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "fulltide": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "FullTide (local)",
      "options": {
        "baseURL": "http://127.0.0.1:8890/v1",
        "apiKey": "local"
      },
      "models": {
        "inkling-2-mini": {
          "name": "Inkling-2-Mini (FullTide)",
          "limit": { "context": 131072, "output": 32768 }
        }
      }
    }
  },
  "model": "fulltide/inkling-2-mini"
}
```

---

## Building from Source

Prerequisites on Windows 11:
- **[Rust](https://rustup.rs/)** (MSVC toolchain)
- **AMD ROCm HIP SDK for Windows** (`hipcc.exe`, auto-detected under `C:\Program Files\AMD\ROCm\*\bin\` or `ROCM_PATH` / `SMALLTIDE_HIPCC`)
- Note: FullTide bundles `tools/stlshim/cmath` so `hipcc` compiles cleanly with MSVC 14.51 `<cmath>` out of the box (no manual system header edits).

```powershell
# Build release fulltide.exe (embeds both gfx1201 and gfx1200 .hsaco kernels)
.\fulltide.cmd build
# or directly:
cargo build --release -p smalltide-cli

# Run workspace tests
cargo test --release --workspace

# Build standalone Windows release zip + .sha256 in dist/
powershell -ExecutionPolicy Bypass -File .\scripts\package-release.ps1
```

---

## Troubleshooting & Driver Notes (Windows 11)

- **AMD Adrenalin `>= 26.10.44` required:** Adrenalin `26.5.1`–`26.9.1` had a WDDM residency cap bug (~8 GiB cap). Upgrade to **Adrenalin 26.10.44 or newer** (ships `amdhip64_7.dll`).
- **Headless / secondary GPU (`SMALLTIDE_IDLE_HEARTBEAT_MS=1000`):** Leave `SMALLTIDE_IDLE_HEARTBEAT_MS=1000` enabled in `.env` so Windows WDDM does not put an idle GPU to sleep and evict VRAM to shared system RAM.
- **Browser / desktop VRAM contention:** If your monitor is plugged into the RX 9060 XT / 9070 XT, assign browsers/Electron apps to integrated graphics in **Windows Settings → System → Display → Graphics → Power saving** to keep maximum VRAM headroom for `128K` context.

---

## License & Attributions

Repository code is [MIT-licensed](LICENSE) (`Copyright (c) 2026 Ryan Kojima`, `Copyright (c) 2026 42Eoghan (FullTide fork)`). See [CREDITS.md](CREDITS.md) for full upstream, model, quantization, and library attributions, and [LIMITATIONS.md](LIMITATIONS.md) for known constraints.
