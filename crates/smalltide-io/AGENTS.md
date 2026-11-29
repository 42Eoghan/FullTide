# AGENTS.md — `smalltide-io` (GGUF Loader, Dequant, Tokenizer)

## Reference Guides
- Read `docs/ggml_quantization_block_layouts_unsloth_dual_layout_guide.md` before adding or editing any quant decoder.
- Read `docs/inkling2-tensors.md` for the frozen 734-tensor inventory of `UD-Q2_K_XL`. Do not regenerate it.

## GGUF Dual-Layout Rules
- Support both Unsloth root (`inkling2`) and mainline `llama.cpp b12611+` (`inkling2_loop`) tensor names.
- Never hardcode one layout without a fallback check.
- Default missing MoE `.scale` tensors (`ffn_*_exps.scale`) to `1.0f32`.
- Keep `token_embd.weight` in Host RAM (`embed_bf16_host`, 0 VRAM). Use a zero-copy raw read when `ggml_type == 30` (`BF16`).
- Keep `output.weight` as native `Q4_K` when `ggml_type == 12`; convert other types to `FP8_SWZ16x32` automatically.

## Dequantization and Tokenizer Rules
- Verify `(block_bytes, block_elems)` in `BLOCK_LAYOUTS` against real tensor byte sizes before decoding.
- Add a hand-computed unit test in `gguf_dense_loader.rs` for every new `ggml_type` added to `gguf_dequant.rs`.
- Keep all IQ lookup tables MIT-licensed (from `ggml-common.h`).
- Keep `G1` tokenizer (`BpeTokenizer::from_gguf`) and `G2` Jinja chat template bit-exact against `artifacts/golden_c0/c0_golden.json`.
- Protect control tokens in tool/file text with `encode_guarded` / `tokenize_plain` (PR #360).
- Run `cargo test --manifest-path engine/Cargo.toml --release --workspace` after every edit.
