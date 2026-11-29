# AGENTS.md — `smalltide-backend-hip` (`gfx1200` HIP & WDDM)

## Reference Guides
- Read `docs/rdna_4_gfx1200_navi_44_kernel_cheatsheet.md` before writing HIP kernels.
- Read `docs/windows_11_rust_hip_ffi_wddm_engineering_guide.md` before changing FFI or memory allocation.
- Read `docs/perf-discipline.md` before tuning any kernel.

## RDNA 4 (`gfx1200`) ISA Prohibitions
- Emit Wave32 only. Never emit Wave64.
- Never emit `MFMA`, `v_dot4_i32_i8`, `__builtin_amdgcn_sdot4`, RDNA 3 `half16_t` WMMA with trailing `OPSEL`, `glc`/`slc`, or `s_waitcnt`.
- Use RDNA 4 `half8_t` WMMA (`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12`) and `TH_LOAD_NT` when appropriate.
- Every hot-path `.hsaco` kernel must pass the ELF gate: `.wavefront_size == 32` and `.private_segment_fixed_size == 0` (zero VGPR spill).
- Keep hot kernel bodies compact (watch the ~32 KB instruction-prefetch cliff) and target <= 80 VGPRs.
- Issue global activation loads before weight dequantization to hide memory latency.

## Windows 11 FFI and WDDM Rules
- Probe HIP DLLs in order: ROCm `amdhip64_7.dll` -> `amdhip64_6.dll` -> `amdhip64.dll`.
- Never call `hipGetDeviceProperties`. Use `hipDeviceGetAttribute` and `hipDeviceTotalMem`.
- Allocate fixed contiguous VRAM arenas at startup. Do not call `hipMalloc` or `hipFree` after model load.
- Keep total page-locked host RAM (`hipHostMalloc`) under 3 GiB to prevent `hipError_t=719`.
- Keep prefix snapshots in pageable host RAM (`Vec<u8>`) and transfer through a single 16 MiB pinned staging buffer.
- Never copy Top-8 expert IDs back to the CPU mid-layer.
- Keep `tools/stlshim` (`-isystem ../../../tools/stlshim`) in `build.rs` to shadow MSVC 14.51 `<cmath>`.
- Require Adrenalin >= 26.10.44. Keep `SMALLTIDE_IDLE_HEARTBEAT_MS=1000` for headless iGPU setups.

## Kernel Verification
- Pass isolated 2-second GPU micro-tests (`max_abs_err <= 1e-4` vs CPU `gguf_dequant`) before full-model runs.
- Never borrow row floors, split-K cutoffs, or draft depths from `gfx1201`/`gfx1151` without measuring on `gfx1200`.
- Add an env-var kill switch (`SMALLTIDE_NO_*=1`) for every new perf path and verify with `VERIFY_SELFTEST=64`.
