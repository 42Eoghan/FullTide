//! Pure-stdlib GGUF v3 parser — read-only metadata & tensor header reader.

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

pub use crate::gguf_inspect::{
    inspect_gguf_header, GgufInspectReport, RecommendedPreset, VramCtxEstimate,
};

/// Returns the GGUF path from `SMALLTIDE_GGUF` (or legacy `GFX1200_GGUF`), or empty string if unset.
pub fn locked_gguf_path() -> String {
    if let Ok(p) = std::env::var("SMALLTIDE_GGUF") {
        if !p.is_empty() {
            return p;
        }
    }
    std::env::var("GFX1200_GGUF").unwrap_or_default()
}

/// Noms GGML, y compris les types fork du build Unsloth (39=MXFP4, 40=NVFP4, 42=Q2_0).
pub fn ggml_type_name(t: u32) -> &'static str {
    match t {
        0 => "F32", 1 => "F16", 2 => "Q4_0", 3 => "Q4_1", 6 => "Q5_0", 7 => "Q5_1", 8 => "Q8_0",
        9 => "Q8_1", 10 => "Q2_K", 11 => "Q3_K", 12 => "Q4_K", 13 => "Q5_K", 14 => "Q6_K", 15 => "Q8_K",
        16 => "IQ2_XXS", 17 => "IQ2_XS", 18 => "IQ3_XXS", 19 => "IQ1_S", 20 => "IQ4_NL", 21 => "IQ3_S",
        22 => "IQ2_S", 23 => "IQ4_XS", 24 => "I8", 25 => "I16", 26 => "I32", 27 => "I64", 28 => "F64",
        29 => "IQ1_M", 30 => "BF16",
        39 => "MXFP4", 40 => "NVFP4", 42 => "Q2_0", // fork Unsloth b12651
        _ => "UNKNOWN",
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum MetaValue {
    U8(u8), I8(i8), U16(u16), I16(i16), U32(u32), I32(i32), F32(f32), Bool(bool),
    U64(u64), I64(i64), F64(f64), Str(String), Arr(Vec<MetaValue>),
}

#[allow(dead_code)]
impl MetaValue {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            MetaValue::U8(v) => Some(*v as u64), MetaValue::I8(v) => Some(*v as u64),
            MetaValue::U16(v) => Some(*v as u64), MetaValue::I16(v) => Some(*v as u64),
            MetaValue::U32(v) => Some(*v as u64), MetaValue::I32(v) => Some(*v as u64),
            MetaValue::U64(v) => Some(*v), MetaValue::I64(v) => Some(*v as u64),
            MetaValue::Bool(v) => Some(*v as u64), _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            MetaValue::F32(v) => Some(*v as f64), MetaValue::F64(v) => Some(*v),
            _ => self.as_u64().map(|v| v as f64),
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self { MetaValue::Str(s) => Some(s), _ => None }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,   // relatif à data_start
    pub bytes: u64,    // via deltas d'offset
    pub ne: u64,       // nombre d'éléments
}

pub struct Gguf {
    pub version: u32,
    pub metadata: Vec<(String, MetaValue)>,
    pub tensors: Vec<TensorInfo>,
    pub alignment: u64,
    pub data_start: u64,
    pub file_size: u64,
}

impl Gguf {
    pub fn open(path: &Path) -> std::io::Result<Gguf> {
        let f = File::open(path)?;
        let file_size = f.metadata()?.len();
        let mut r = Reader { f: BufReader::with_capacity(256 * 1024, f) };
        let mut magic = [0u8; 4];
        r.f.read_exact(&mut magic)?;
        if &magic != b"GGUF" {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "pas un GGUF"));
        }
        let version = r.u32()?;
        let tensor_count = r.u64()?;
        let meta_count = r.u64()?;
        let mut metadata = Vec::with_capacity(meta_count as usize);
        for _ in 0..meta_count {
            let k = r.string()?;
            let t = r.u32()?;
            let v = r.value(t)?;
            metadata.push((k, v));
        }
        let mut tensors = Vec::with_capacity(tensor_count as usize);
        for _ in 0..tensor_count {
            let name = r.string()?;
            let nd = r.u32()?;
            let mut dims = Vec::with_capacity(nd as usize);
            for _ in 0..nd { dims.push(r.u64()?); }
            let ggml_type = r.u32()?;
            let offset = r.u64()?;
            tensors.push(TensorInfo { name, dims, ggml_type, offset, bytes: 0, ne: 0 });
        }
        let align = metadata
            .iter()
            .find(|(k, _)| k == "general.alignment")
            .and_then(|(_, v)| v.as_u64())
            .unwrap_or(32);
        let cursor = r.f.stream_position()?;
        let data_start = (cursor + align - 1) / align * align;
        // tailles exactes via deltas d'offset
        for i in 0..tensors.len() {
            let end = if i + 1 < tensors.len() { tensors[i + 1].offset } else { file_size - data_start };
            tensors[i].bytes = end - tensors[i].offset;
            tensors[i].ne = tensors[i].dims.iter().product();
        }
        Ok(Gguf { version, metadata, tensors, alignment: align, data_start, file_size })
    }

    pub fn meta(&self, key: &str) -> Option<&MetaValue> {
        self.metadata.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
    pub fn meta_u64(&self, key: &str) -> Option<u64> { self.meta(key).and_then(|v| v.as_u64()) }
    pub fn meta_f64(&self, key: &str) -> Option<f64> { self.meta(key).and_then(|v| v.as_f64()) }
    pub fn meta_str(&self, key: &str) -> Option<&str> { self.meta(key).and_then(|v| v.as_str()) }
    pub fn total_data_bytes(&self) -> u64 { self.tensors.iter().map(|t| t.bytes).sum() }
}

struct Reader { f: BufReader<File> }

impl Reader {
    fn u8(&mut self) -> std::io::Result<u8> { let mut b = [0u8; 1]; self.f.read_exact(&mut b)?; Ok(b[0]) }
    fn u16(&mut self) -> std::io::Result<u16> { let mut b = [0u8; 2]; self.f.read_exact(&mut b)?; Ok(u16::from_le_bytes(b)) }
    fn u32(&mut self) -> std::io::Result<u32> { let mut b = [0u8; 4]; self.f.read_exact(&mut b)?; Ok(u32::from_le_bytes(b)) }
    fn i32(&mut self) -> std::io::Result<i32> { Ok(self.u32()? as i32) }
    fn u64(&mut self) -> std::io::Result<u64> { let mut b = [0u8; 8]; self.f.read_exact(&mut b)?; Ok(u64::from_le_bytes(b)) }
    fn string(&mut self) -> std::io::Result<String> {
        let n = self.u64()? as usize;
        let mut buf = vec![0u8; n];
        self.f.read_exact(&mut buf)?;
        Ok(String::from_utf8_lossy(&buf).to_string())
    }
    fn value(&mut self, t: u32) -> std::io::Result<MetaValue> {
        Ok(match t {
            0 => MetaValue::U8(self.u8()?),
            1 => MetaValue::I8(self.u8()? as i8),
            2 => MetaValue::U16(self.u16()?),
            3 => MetaValue::I16(self.u16()? as i16),
            4 => MetaValue::U32(self.u32()?),
            5 => MetaValue::I32(self.i32()?),
            6 => { let b = self.u32()?; MetaValue::F32(f32::from_bits(b)) }
            7 => MetaValue::Bool(self.u8()? != 0),
            8 => MetaValue::Str(self.string()?),
            9 => {
                let et = self.u32()?;
                let n = self.u64()?;
                let mut arr = Vec::with_capacity(n as usize);
                for _ in 0..n { arr.push(self.value(et)?); }
                MetaValue::Arr(arr)
            }
            10 => MetaValue::U64(self.u64()?),
            11 => { let v = self.u64()?; MetaValue::I64(v as i64) }
            12 => { let b = self.u64()?; MetaValue::F64(f64::from_bits(b)) }
            other => return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("type meta inconnu {}", other))),
        })
    }
}

#[allow(dead_code)]
fn _seek(f: &mut BufReader<File>, pos: u64) -> std::io::Result<()> { f.seek(SeekFrom::Start(pos))?; Ok(()) }
