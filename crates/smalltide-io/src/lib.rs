//! Stage 2 storage I/O: Win32 `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` / IoRing
//! async expert reader, Safetensors & GGUF parsers, and optional 4 KB-aligned expert packer.

pub mod dense_loader;
pub mod fitq;
pub mod fitq_dense_loader;
pub mod gguf;
pub mod gguf_ablate;
pub mod gguf_chat;
pub mod gguf_dense_loader;
pub mod gguf_dequant;
pub mod gguf_inspect;
pub mod gguf_iq_tables;
pub mod gguf_mapping;
pub mod gguf_tokenizer;
pub mod quant;
pub mod safetensors;
pub mod stide_pack;
pub mod tokenizer;
pub mod unicode_cats;
#[cfg(windows)]
pub mod win_direct_io;
// Linux build: same API under the same module path, so callers are identical on both platforms.
#[cfg(not(windows))]
#[path = "linux_direct_io.rs"]
pub mod win_direct_io;
