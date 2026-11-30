![FullTide — Inkling 2 Mini on an RX 9060 XT, 100% in 16 GB VRAM](docs/splash.png)

# FullTide

FullTide runs Inkling-2-Mini completely inside 16 GB of VRAM on AMD RDNA 4 GPUs on Windows 11. It hits **96–119 tok/s** with lossless DFlash 2 speculative decoding, **57–66 tok/s** single-token (`T=1`), and up to **128K–144K context** with zero WDDM memory spill on an RX 9060 XT 16 GB.

It is an MIT-licensed fork of [`raspy135/SmallTide`](https://github.com/raspy135/SmallTide), written in standalone Rust and native RDNA 4 HIP kernels. There is no `llama.cpp`, `ggml`, `rocBLAS`, or Python in the inference path.

---

## Benchmarks (RX 9060 XT 16 GB, Windows 11)

All numbers below were measured on the same Radeon RX 9060 XT 16 GB (`gfx1200`, Windows 11) running Inkling-2-Mini. **Plain `T=1`** (speculative decoding off) and **DFlash 2 Lossless** (exact rejection sampling on) are reported separately.

### Cross-engine comparison

| Engine & model | Plain `T=1` decode | DFlash 2 lossless | Prompt prefill (`pp4k`) | 0-spill context | OpenCode (4 repos) |
| --- | ---: | ---: | ---: | ---: | --- |
| `llama.cpp` Vulkan (`b12588`, `UD-Q2_K_XL`) | `10.8 tok/s` | n/a | `186 tok/s` (`pp512`) | `< 8K` | n/a |
| `llama.cpp` ROCm (`b12651`, `UD-Q2_K_XL`, tuned) | `45.4 tok/s` | n/a | `459 tok/s` | `~32.8K` | `4/4` · `292.9 s` med (`~40 tok/s`) |
| Upstream `SmallTide v0.1.1` *(community report)* | n/a | `48–71 tok/s` | n/a | `2,187/3,072` experts | n/a |
| **FullTide v0.1.0** (`GSQ-RCO IQ3_S`, ~99% quality) | **`57.7 tok/s`** | **`96–107 tok/s`** | **`1,577 tok/s`** (`1,775` pure) | **`128K–144K`** (`k8v4`) | `96.6 tok/s` med (`3/4`, `4/4` retry) |
| **FullTide v0.1.0** (`UD-Q2_K_XL`, max speed) | **`65.9 tok/s`** | **`119.0 tok/s`** ABBA | **`1,665 tok/s`** (`1,863` pure) | **`64K+`** (`~5 GiB` free) | **`4/4` · `130.1 s` med (`88.5–102 tok/s`)** |

In practice on an RX 9060 XT:
- **2.2×–2.5× faster than `llama.cpp` ROCm** on real coding sessions (`130.1 s` vs `292.9 s` median on OpenCode, `2.25×` faster wall-clock), and **1.3×–1.45× faster** even with speculative decoding turned off.
- **~1.5×–2× faster than upstream SmallTide** because every routed expert stays on-card (`3,072 / 3,072` vs `2,187 / 3,072`).
- **3.4×–3.8× faster prompt prefill** (`1,577–1,775 tok/s` vs `459 tok/s` on `llama.cpp` ROCm).
- **4× more zero-spill context** (`128K–144K` clean vs `llama.cpp` spilling into system RAM past `32.8K`).

### Detailed FullTide numbers

- **`GSQ-RCO IQ3_S` (`128K k8v4 + DFlash 2`):** `101.8 tok/s` median / `106.7 tok/s` avg (`12.91 / 13.41 GiB` VRAM, `174.4 MiB` shared RAM, `0` spill). At `48K k8v4`: `104.2 tok/s` median (`89.3 tok/s` ABBA). Holds `0` spill up to `144K` clean (`13.62 GiB`) and `160K` at the DXGI ceiling (`13.83 GiB`). Plain `T=1` (`64K fp8`): `57.7 tok/s` API (`57.2 tok/s` ABBA). Parity: `3/3` exact (`cos = 1.0`, `KLD <= 5.05e-10`) and `3/3` needle recall at `55.8K`.
- **`UD-Q2_K_XL` (`64K fp8 + DFlash 2`):** `119.0 tok/s` ABBA (`4.77 tok/step`), `91.7 tok/s` median on short Python API prompts, `10.47 GiB` internal / `10.97 GiB` process VRAM (`~5 GiB` headroom). Plain `T=1` (`64K fp8`): `65.9 tok/s` FLAT (`65.3 tok/s` SWZ).

---

## Why FullTide is faster on 16 GB RDNA 4

1. **Vs. `llama.cpp` (ROCm and Vulkan):** FullTide compiles 16 native RDNA 4 Wave32 HIP kernels for quantized GGUF MoE formats (`IQ1_S` through `IQ4_NL`, `Q2_0`, `MXFP4`, `NVFP4`, plus `Q4_K`/`Q5_K`/`Q6_K` `lm_head`) with zero VGPR spill, pairs them with `FP8_SWZ16x32` swizzled dense WMMA tiles (+11.1% decode on `IQ3_S + DFlash 2`), runs lossless DFlash 2 speculative decoding, and uses a paged `k8v4` KV cache with pageable `SeqSnapshot` prefix caching (`174.4 MiB` shared RAM).
2. **Vs. upstream `SmallTide`:** Upstream SmallTide streams ~21 GB of native safetensors weights from system RAM or NVMe on a 16 GB card, leaving `~885` experts off-card and triggering PCIe rescues. FullTide keeps all `3,072 / 3,072` experts resident in GDDR6 with `0` PCIe rescues, `0%` skipped routing weight, and ~40–50% fewer bytes read per token on the RX 9060 XT's 320 GB/s memory bus.
3. **Built-in Web UI and live `/expert-map`:** Launching `fulltide.cmd` with no `.env` enters Standby mode on `http://127.0.0.1:8890`. You can browse local drives, validate GGUF headers and VRAM budgets in under 20 ms, hot-reload models (freeing 100% VRAM first), chat with streaming SSE and collapsible `<thinking>` blocks, and inspect live expert routing in `/expert-map` (`0.00 ms` overhead when closed).

---

## Which model should I download?

[![ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF](docs/gsq-rco-banner.webp)](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)

| Goal | Model file | Size | Source |
| --- | --- | ---: | --- |
| **Best quality (recommended)** | `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (~99% fidelity, `128K k8v4`) | 11.4 GB | [`ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) |
| **Maximum speed / extra VRAM** | `Inkling-2-Mini-UD-Q2_K_XL.gguf` (`~5 GiB` free at `64K`) | 9.1 GB | [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) |

**Optional lossless drafter (~1.8× faster decode, exact output):** Download [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) (`config.json` + `model.safetensors`, `944 MB` on disk / `395 MiB` VRAM).

---

## Supported GPUs (RDNA 4)

`fulltide.exe` embeds ahead-of-time compiled `.hsaco` kernels for both `gfx1200` and `gfx1201` and selects the right binary at startup.

| Arch | GPUs | Status |
| --- | --- | --- |
| `gfx1200` | Radeon RX 9060 XT 16 GB | **Verified live** on Windows 11 (Adrenalin `>= 26.10.44`): `96–107 tok/s` decode & `1,577–1,775 tok/s` prefill on `GSQ-RCO IQ3_S`. All benchmarks above were run on this card. |
| `gfx1201` | Radeon RX 9070 / RX 9070 XT / AI PRO R9700 | **Community-verified on RX 9070 XT** ([@LOREbeginning](https://x.com/LOREbeginning): `104.0–128.8 tok/s` decode, `2,139–2,149 tok/s` @ `38K` prefill, `12.91 GiB` VRAM @ `128K k8v4`, `40/40` easy & `17/24` hard matching upstream SmallTide on `GSQ-RCO IQ3_S`). RX 9070 / AI PRO R9700 reports are still welcome. |

8 GB cards and RDNA 3 (`gfx1100`) or older GPUs are not supported.

---

## Quick start (Windows 11)

**Direct Downloads (v0.1.0):**
- **Full bundle (recommended)** — includes `fulltide.cmd`, `.env.example`, and docs: [`FullTide-v0.1.0-windows-x64-rdna4.zip`](https://github.com/42Eoghan/FullTide/releases/download/fulltide-v0.1.0/FullTide-v0.1.0-windows-x64-rdna4.zip)
- **Standalone binary** — run `fulltide.exe serve --open`: [`fulltide.exe`](https://github.com/42Eoghan/FullTide/releases/download/fulltide-v0.1.0/fulltide.exe)

No Rust toolchain or ROCm SDK is needed to run a release build.

1. Download and extract `FullTide-v0.1.0-windows-x64-rdna4.zip`.
2. Put your chosen `.gguf` file (and optional `Inkling-2-Mini-DFlash2` folder) in `models/` or anywhere on disk.
3. Run `fulltide.cmd` (or double-click it):

```powershell
.\fulltide.cmd
```

This starts the local server on `http://127.0.0.1:8890` and opens the Web UI. From **Models & Config**, pick your GGUF and drafter, select a preset (`128K k8v4 + DFlash2`, `64K k8v4 + DFlash2`, `48K k8v4 + DFlash2`, or `64K fp8 Plain T=1`), click **Load Model**, and optionally **Save to `.env`**.

### Useful CLI commands

```powershell
.\fulltide.cmd probe                          # Check HIP runtime, GPU arch, and embedded kernels
.\fulltide.cmd vram-probe                     # Check DXGI VRAM budget vs shared memory
.\fulltide.cmd serve .env --open              # Start server with .env and open the Web UI
.\fulltide.cmd run -p "Hello world" -n 256    # One-shot CLI generation
```

---

## OpenCode setup

Point OpenCode (or any OpenAI-compatible client) to `http://127.0.0.1:8890/v1` using model `inkling-2-mini`:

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

Sampling and reasoning options supported in `.env` and API requests: `top_k=0`, `min_p`, `SMALLTIDE_REASONING_EFFORT`, `SMALLTIDE_REASONING_EFFORT_OVERRIDE`, and `SMALLTIDE_REASONING_PRESERVE`.

- **Server-side tool-call loop guard (`SMALLTIDE_TOOL_LOOP_DETECT=1`):** deduplicates identical intra-turn calls, caps per-turn tool calls (`SMALLTIDE_MAX_TOOL_CALLS_PER_TURN=16`), and breaks cross-turn exact or ping-pong agentic loops (`SMALLTIDE_TOOL_LOOP_NUDGE=3`, `SMALLTIDE_TOOL_LOOP_BREAK=5`) while preserving the KV prefix cache.

---

## Runtime Refusal Ablation (Optional)

FullTide supports **non-destructive runtime refusal ablation** — leaving your GGUF model weights completely untouched while allowing you to toggle refusal suppression on or off live:

- **Auto-discovery:** drop a matching Apache-2.0 `controlvector` GGUF (`<stem>-refusal-direction.gguf`, e.g. from [`alesha-pro/Inkling-2-Mini-GSQ-RCO-Uncensored-GGUF`](https://huggingface.co/alesha-pro/Inkling-2-Mini-GSQ-RCO-Uncensored-GGUF)) into `models/refusal-directions/`, or point to one explicitly with `SMALLTIDE_ABLATE_GGUF`.
- **Defaults OFF:** `SMALLTIDE_ABLATE=0` by default, so standard model behavior is preserved unless enabled.
- **Live WebUI & API control:** when a direction file is present, an **Ablate** toggle appears in the Web UI (`POST /api/engine/ablate`), and `/v1/chat/completions` accepts per-request `"ablate": true|false` overrides.
- **Sampling tip:** keep `temp >= 0.6` when ablation is **ON** with thinking enabled.

---

## Multimodal Vision (Optional)

FullTide supports Inkling-2-Mini's native vision tower for GGUF checkpoints via a standard `mmproj` projector:

- **Auto-discovery:** place `mmproj-*.gguf` (e.g. `mmproj-F16.gguf` from [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)) next to your model GGUF, or point to it explicitly with `SMALLTIDE_MMPROJ`.
- **Web UI & OpenAI API:** upload or paste images directly in the built-in Chat UI, or send standard OpenAI `image_url` content parts to `/v1/chat/completions`.
- **Controls:** enabled automatically when a projector is found (`SMALLTIDE_VISION=0` disables it); cap per-image tokens with `SMALLTIDE_VISION_MAX_TOKENS` (default `1536`).

---

## Building from source

Prerequisites on Windows 11:
- [Rust](https://rustup.rs/) (MSVC toolchain)
- AMD ROCm HIP SDK for Windows (`hipcc.exe`, auto-detected in `C:\Program Files\AMD\ROCm\*\bin\`, `ROCM_PATH`, or `SMALLTIDE_HIPCC`)

FullTide bundles `tools/stlshim/cmath` so `hipcc` builds cleanly against MSVC 14.51 `<cmath>` without editing system headers.

```powershell
# Build release fulltide.exe (embeds both gfx1201 and gfx1200 .hsaco kernels)
.\fulltide.cmd build

# Run workspace tests
cargo test --release --workspace

# Build standalone Windows release zip + .sha256 in dist/
powershell -ExecutionPolicy Bypass -File .\scripts\package-release.ps1
```

---

## Windows driver notes

- **Adrenalin `>= 26.10.44` required:** Adrenalin `26.5.1` through `26.9.1` had a WDDM residency cap bug (~8 GiB). Use **Adrenalin 26.10.44 or newer** (ships `amdhip64_7.dll`).
- **Idle GPU eviction:** Keep `SMALLTIDE_IDLE_HEARTBEAT_MS=1000` in `.env` so Windows WDDM does not sleep an idle GPU and evict model weights to shared RAM.
- **Desktop VRAM headroom:** If your display is plugged into the RX 9060 XT / 9070 XT, assign browsers and Electron apps to integrated graphics in **Windows Settings > System > Display > Graphics > Power saving** to keep enough free VRAM for `128K` context.

---

## Web UI & Live Expert Map

FullTide ships an embedded Web UI (`http://127.0.0.1:8890`) with Standby/hot-reload model management, a fast GGUF header & 16 GB VRAM budget inspector, one-click presets (`128K` / `64K` / `48K` `k8v4 + DFlash2`, `64K fp8 Plain T=1`), streaming Chat with collapsible `<thinking>` blocks, and a live 3D **Expert Map** (`/expert-map`) visualizing all `3,072 / 3,072` resident MoE experts with `0.00 ms` hot-path overhead when closed.

![FullTide Web UI — Models & Config](docs/gui.png)

![FullTide Live 3D Expert Map](docs/expert-map.png)

---

## License

MIT License (`Copyright (c) 2026 raspy135`, `Copyright (c) 2026 42Eoghan (FullTide fork)`). See [LICENSE](LICENSE), [CREDITS.md](CREDITS.md), and [LIMITATIONS.md](LIMITATIONS.md).
