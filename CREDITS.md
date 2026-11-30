# Credits

FullTide is an MIT-licensed fork of **SmallTide** built for 100%-VRAM GGUF MoE inference on AMD RDNA 4 GPUs. It builds on the work, models, quantization research, and open-source tools of the following projects.

## Upstream Engine & Architecture

- **[raspy135/SmallTide](https://github.com/raspy135/SmallTide)** (MIT License, `@raspy135`) — The upstream native Rust + HIP RDNA 4 inference engine for Inkling-2-Mini that FullTide forks, including the core HIP runtime/FFI loader, paged KV pool, DSpark & DFlash 2 speculative decoding pipeline, live `/expert-map` visualizer, and OpenAI-compatible HTTP/SSE server.
- **[TideLM](https://github.com/raspy135/tideLM)** (MIT License, Khaled Bakeer / 0xBakeer and `@raspy135`) — Adaptive MoE residency concepts, `/expert-map` telemetry conventions, and the `bench/bench.py` benchmark harness.

## Models, Quantizations & Speculative Drafter

- **[Thinking Machines — Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** (Apache-2.0) — The 30B-total / 3.8B-active looped MoE architecture (`inkling2` / `inkling2_loop`: 6 Prelude, 12×3-looped Core, and 6 Coda layers, 128 routed experts per physical layer, sliding-window + global attention with short convolutions and attention-residual mixing), tokenizer, chat template, and built-in DSpark drafter.
- **[ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)** — `GSQ-RCO IQ3_S` GGUF quantization (`11.4 GB` disk, ~99% fidelity).
- **[unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)** — `UD-Q2_K_XL` and dynamic GGUF quantizations (`9.1 GB` disk).
- **[incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)** — 5-layer lossless speculative drafter (`~944 MB` disk, `~395 MiB` VRAM).

## Quantization Tables & Libraries

- **`ggml` IQ Lookup Tables & Quant Specifications** (MIT License) — Standard `IQ1_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `Q2_0`, `Q4_K`/`Q5_K`/`Q6_K`, and `MXFP4`/`NVFP4` lookup tables and block layouts, re-implemented natively in standalone Rust and HIP with zero `llama.cpp` or `ggml` runtime dependency.
- **Rust Ecosystem (MIT / Apache-2.0 / ISC)** — `fancy-regex` (MIT), `minijinja` (Apache-2.0), `serde` & `serde_json` (MIT / Apache-2.0), `thiserror` (MIT / Apache-2.0), `libloading` (ISC), `png` & `zune-jpeg` (MIT / Apache-2.0).

## Hardware & Compiler Toolchain

- **AMD ROCm / HIP & Adrenalin** — RDNA 4 (`gfx1200` / `gfx1201`) Wave32 WMMA ISA, `hipcc` ahead-of-time `.hsaco` compilation, and the Windows HIP runtime (`amdhip64_7.dll`) shipped with AMD Software: Adrenalin Edition (`>= 26.10.44`).
