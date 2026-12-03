//! Pure-Rust Apache-2.0 FITQ v1 container parser, normative decoder, and FP64 un-rotator.
//!
//! Implements the FITQ v1 format specification (`t2`, `t2p5`, `t3`, `t3p5`, `t4`, `t5`, `t6`,
//! `plain8`, `int8row`, `packedrow`, `exact`, `signs`) with zero lookup tables and bit-exact
//! conformance against the official FITQ §6.8 test vectors.

use crate::quant::{bf16_to_f32, decode_fp8_e4m3fn, f32_to_bf16};
use serde_json::Value;
use smalltide_core::{Result, SmallTideError};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

const FITQ_MAGIC: &[u8; 4] = b"FITQ";
const FITQ_CONTAINER_VERSION: u32 = 1;

/// Low-bit `SyAv` multipliers (phase `t mod 4`, §6.2).
const SYAV_K: [u32; 4] = [0x229C_08B7, 0x1721_C301, 0x1CBE_79B1, 0xEF93_FDED];
const SYAV_M: u32 = 0x8787_8787;

/// Split-trellis coarse multipliers (phase `t mod 4`, §6.3).
const FITQ_K0: [u32; 4] = [0xA4B0_A0D3, 0x56A3_8BFB, 0x67BC_822D, 0xED74_4423];
const FITQ_K1: [u32; 4] = [0xCA26_0199, 0xE0A3_BAE7, 0x3054_1CA5, 0x6764_AA37];

#[inline]
fn invalid(msg: impl Into<String>) -> SmallTideError {
    SmallTideError::InvalidModel(msg.into())
}

/// Seven normative FITQ trellis code types (§6.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FitqCode {
    T2 = 0,
    T2p5 = 1,
    T3 = 2,
    T3p5 = 3,
    T4 = 4,
    T5 = 5,
    T6 = 6,
}

#[derive(Debug, Clone, Copy)]
pub struct FitqCodeSpec {
    pub name: &'static str,
    pub bits: f32,
    pub l: usize,
    pub k_s: usize,
    pub w: usize,
    pub w_c: usize,
    pub w_f: usize,
    pub k_s_c: usize,
    pub f_bits: usize,
    pub is_q2: bool,
    pub sc: u32,
    pub delta: u32,
    pub centre256: u32,
}

impl FitqCode {
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "t2" => Some(Self::T2),
            "t2p5" => Some(Self::T2p5),
            "t3" => Some(Self::T3),
            "t3p5" => Some(Self::T3p5),
            "t4" => Some(Self::T4),
            "t5" => Some(Self::T5),
            "t6" => Some(Self::T6),
            _ => None,
        }
    }

    pub const fn spec(self) -> FitqCodeSpec {
        match self {
            Self::T2 => FitqCodeSpec {
                name: "t2",
                bits: 2.0,
                l: 32,
                k_s: 8,
                w: 16,
                w_c: 16,
                w_f: 0,
                k_s_c: 8,
                f_bits: 0,
                is_q2: false,
                sc: 0,
                delta: 0,
                centre256: 32347,
            },
            Self::T2p5 => FitqCodeSpec {
                name: "t2p5",
                bits: 2.5,
                l: 32,
                k_s: 10,
                w: 20,
                w_c: 20,
                w_f: 0,
                k_s_c: 10,
                f_bits: 0,
                is_q2: false,
                sc: 0,
                delta: 0,
                centre256: 32347,
            },
            Self::T3 => FitqCodeSpec {
                name: "t3",
                bits: 3.0,
                l: 32,
                k_s: 12,
                w: 24,
                w_c: 24,
                w_f: 0,
                k_s_c: 12,
                f_bits: 0,
                is_q2: false,
                sc: 0,
                delta: 0,
                centre256: 32347,
            },
            Self::T3p5 => FitqCodeSpec {
                name: "t3p5",
                bits: 3.5,
                l: 24,
                k_s: 14,
                w: 28,
                w_c: 12,
                w_f: 16,
                k_s_c: 6,
                f_bits: 2,
                is_q2: true,
                sc: 1,
                delta: 4,
                centre256: 5376,
            },
            Self::T4 => FitqCodeSpec {
                name: "t4",
                bits: 4.0,
                l: 32,
                k_s: 16,
                w: 32,
                w_c: 16,
                w_f: 16,
                k_s_c: 8,
                f_bits: 2,
                is_q2: false,
                sc: 1,
                delta: 4,
                centre256: 7296,
            },
            Self::T5 => FitqCodeSpec {
                name: "t5",
                bits: 5.0,
                l: 32,
                k_s: 20,
                w: 40,
                w_c: 16,
                w_f: 24,
                k_s_c: 8,
                f_bits: 3,
                is_q2: false,
                sc: 4,
                delta: 7,
                centre256: 29312,
            },
            Self::T6 => FitqCodeSpec {
                name: "t6",
                bits: 6.0,
                l: 32,
                k_s: 24,
                w: 48,
                w_c: 16,
                w_f: 32,
                k_s_c: 8,
                f_bits: 4,
                is_q2: false,
                sc: 4,
                delta: 3,
                centre256: 28800,
            },
        }
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        self.spec().name
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FitqKind {
    Packed,
    Plain8,
    Int8Row,
    PackedRow,
    Exact { dtype: String },
    Signs { n: usize, block: usize },
}

#[derive(Debug, Clone)]
pub struct FitqTensorRecord {
    pub kind: FitqKind,
    pub role: String,
    pub layer: i32,
    pub shape: Vec<usize>,
    /// Part name -> `(payload_offset, nbytes)` relative to `data_start`.
    pub parts: BTreeMap<String, (u64, u64)>,
    pub code: Option<FitqCode>,
    pub unit: Option<f32>,
    pub rot_in: usize,
    pub rot_out: usize,
    pub sign_in: Option<String>,
}

impl FitqTensorRecord {
    pub fn total_bytes(&self) -> u64 {
        self.parts.values().map(|&(_, len)| len).sum()
    }

    pub fn part(&self, name: &str) -> Result<(u64, u64)> {
        self.parts
            .get(name)
            .copied()
            .ok_or_else(|| invalid(format!("missing part '{name}'")))
    }
}

pub struct FitqFile {
    pub path: PathBuf,
    pub data_start: u64,
    pub file_len: u64,
    pub meta: Value,
    pub tensors: HashMap<String, FitqTensorRecord>,
}

fn parse_usize_field(obj: &serde_json::Map<String, Value>, key: &str, ctx: &str) -> Result<usize> {
    let v = obj
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| invalid(format!("{ctx}: missing or invalid integer '{key}'")))?;
    usize::try_from(v).map_err(|_| invalid(format!("{ctx}: '{key}' overflows usize")))
}

fn parse_optional_pow2(
    obj: &serde_json::Map<String, Value>,
    key: &str,
    default: usize,
    ctx: &str,
) -> Result<usize> {
    match obj.get(key) {
        None => Ok(default),
        Some(v) => {
            let n = v
                .as_u64()
                .ok_or_else(|| invalid(format!("{ctx}: '{key}' must be a positive integer")))?;
            let n = usize::try_from(n).map_err(|_| invalid(format!("{ctx}: '{key}' overflow")))?;
            if n == 0 || !n.is_power_of_two() {
                return Err(invalid(format!("{ctx}: '{key}'={n} is not a power of two")));
            }
            Ok(n)
        }
    }
}

impl FitqFile {
    /// Opens a `.fitq` file, validating the container header and tensor part bounds.
    pub fn open(path: &Path) -> Result<Self> {
        let f = File::open(path)?;
        let file_len = f.metadata()?.len();
        if file_len < 16 {
            return Err(invalid("FITQ file shorter than 16 bytes"));
        }

        let mut r = BufReader::new(f);
        let mut preamble = [0u8; 16];
        r.read_exact(&mut preamble)?;
        if &preamble[0..4] != FITQ_MAGIC {
            return Err(invalid("bad magic (expected 'FITQ')"));
        }
        let ver = u32::from_le_bytes([preamble[4], preamble[5], preamble[6], preamble[7]]);
        if ver != FITQ_CONTAINER_VERSION {
            return Err(invalid(format!("unsupported FITQ container version {ver}")));
        }
        let h_len = u64::from_le_bytes(preamble[8..16].try_into().unwrap());
        let data_start = 16u64
            .checked_add(h_len)
            .ok_or_else(|| invalid("FITQ header length overflow"))?;
        if data_start % 64 != 0 || data_start > file_len {
            return Err(invalid(format!(
                "invalid FITQ header length {h_len} (data_start={data_start}, file_len={file_len})"
            )));
        }

        let h_usize =
            usize::try_from(h_len).map_err(|_| invalid("FITQ header exceeds addressable RAM"))?;
        let mut hdr_bytes = vec![0u8; h_usize];
        r.read_exact(&mut hdr_bytes)?;

        // Check minimal ASCII space (0x20) padding (§3.1)
        let trimmed_len = hdr_bytes
            .iter()
            .rposition(|&b| b != b' ')
            .map_or(0, |idx| idx + 1);
        let pad_spaces = h_usize - trimmed_len;
        if pad_spaces >= 64 {
            return Err(invalid(format!(
                "non-minimal FITQ header padding ({pad_spaces} trailing spaces)"
            )));
        }

        let hdr_str = std::str::from_utf8(&hdr_bytes[..trimmed_len])
            .map_err(|e| invalid(format!("FITQ header is not UTF-8: {e}")))?;
        let root: Value = serde_json::from_str(hdr_str)
            .map_err(|e| invalid(format!("FITQ header JSON parse failed: {e}")))?;
        let root_obj = root
            .as_object()
            .ok_or_else(|| invalid("FITQ header root must be a JSON object"))?;

        if root_obj.get("format").and_then(Value::as_str) != Some("FITQ") {
            return Err(invalid("FITQ header 'format' must be \"FITQ\""));
        }
        if root_obj.get("version").and_then(Value::as_u64) != Some(1) {
            return Err(invalid("FITQ header 'version' must be 1"));
        }

        let meta = root_obj
            .get("meta")
            .cloned()
            .ok_or_else(|| invalid("FITQ header missing 'meta'"))?;
        let tensors_obj = root_obj
            .get("tensors")
            .and_then(Value::as_object)
            .ok_or_else(|| invalid("FITQ header missing 'tensors' object"))?;

        let mut tensors = HashMap::with_capacity(tensors_obj.len());
        for (name, val) in tensors_obj {
            let obj = val
                .as_object()
                .ok_or_else(|| invalid(format!("tensor '{name}': record must be an object")))?;
            let kind_str = obj
                .get("kind")
                .and_then(Value::as_str)
                .ok_or_else(|| invalid(format!("tensor '{name}': missing 'kind'")))?;
            let role = obj
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let layer = obj
                .get("layer")
                .and_then(Value::as_i64)
                .map(|v| v as i32)
                .unwrap_or(-1);

            let shape_arr = obj
                .get("shape")
                .and_then(Value::as_array)
                .ok_or_else(|| invalid(format!("tensor '{name}': missing 'shape'")))?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            for dim in shape_arr {
                let d = dim
                    .as_u64()
                    .ok_or_else(|| invalid(format!("tensor '{name}': invalid shape dim")))?;
                shape.push(usize::try_from(d).map_err(|_| invalid("shape dim overflow"))?);
            }

            let parts_obj = obj
                .get("parts")
                .and_then(Value::as_object)
                .ok_or_else(|| invalid(format!("tensor '{name}': missing 'parts'")))?;
            let mut parts = BTreeMap::new();
            for (pname, pval) in parts_obj {
                let pair = pval.as_array().ok_or_else(|| {
                    invalid(format!("tensor '{name}' part '{pname}': expected [offset, nbytes]"))
                })?;
                if pair.len() != 2 {
                    return Err(invalid(format!(
                        "tensor '{name}' part '{pname}': expected 2-element array"
                    )));
                }
                let off = pair[0].as_u64().ok_or_else(|| {
                    invalid(format!("tensor '{name}' part '{pname}': invalid offset"))
                })?;
                let len = pair[1].as_u64().ok_or_else(|| {
                    invalid(format!("tensor '{name}' part '{pname}': invalid nbytes"))
                })?;
                let end = data_start
                    .checked_add(off)
                    .and_then(|v| v.checked_add(len))
                    .ok_or_else(|| invalid(format!("tensor '{name}' part '{pname}': offset overflow")))?;
                if len == 0 || end > file_len {
                    return Err(invalid(format!(
                        "tensor '{name}' part '{pname}' out of bounds (off={off}, len={len}, end={end}, file_len={file_len})"
                    )));
                }
                parts.insert(pname.clone(), (off, len));
            }

            let mut code = None;
            let mut unit = None;
            let rot_in = parse_optional_pow2(obj, "rot_in", 1, name)?;
            let rot_out = parse_optional_pow2(obj, "rot_out", 1, name)?;
            let sign_in = match obj.get("sign_in") {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) => Some(s.clone()),
                Some(_) => return Err(invalid(format!("tensor '{name}': invalid 'sign_in'"))),
            };

            let kind = match kind_str {
                "packed" | "packedrow" => {
                    let c_name = obj
                        .get("code")
                        .and_then(Value::as_str)
                        .ok_or_else(|| invalid(format!("tensor '{name}': missing 'code'")))?;
                    let c = FitqCode::from_name(c_name).ok_or_else(|| {
                        invalid(format!("tensor '{name}': unknown code '{c_name}'"))
                    })?;
                    let u = obj
                        .get("unit")
                        .and_then(Value::as_f64)
                        .ok_or_else(|| invalid(format!("tensor '{name}': missing 'unit'")))?;
                    let u32_f = u as f32;
                    if !u32_f.is_finite() || u32_f <= 0.0 {
                        return Err(invalid(format!("tensor '{name}': invalid unit {u}")));
                    }
                    code = Some(c);
                    unit = Some(u32_f);
                    if kind_str == "packed" {
                        FitqKind::Packed
                    } else {
                        FitqKind::PackedRow
                    }
                }
                "plain8" => FitqKind::Plain8,
                "int8row" => FitqKind::Int8Row,
                "exact" => {
                    let dtype = obj
                        .get("dtype")
                        .and_then(Value::as_str)
                        .ok_or_else(|| invalid(format!("tensor '{name}': missing 'dtype'")))?
                        .to_string();
                    FitqKind::Exact { dtype }
                }
                "signs" => {
                    let n = parse_usize_field(obj, "n", name)?;
                    let block = parse_optional_pow2(obj, "block", 1, name)?;
                    FitqKind::Signs { n, block }
                }
                other => {
                    return Err(invalid(format!(
                        "tensor '{name}': unsupported FITQ kind '{other}'"
                    )));
                }
            };

            tensors.insert(
                name.clone(),
                FitqTensorRecord {
                    kind,
                    role,
                    layer,
                    shape,
                    parts,
                    code,
                    unit,
                    rot_in,
                    rot_out,
                    sign_in,
                },
            );
        }

        Ok(Self {
            path: path.to_path_buf(),
            data_start,
            file_len,
            meta,
            tensors,
        })
    }

    pub fn record(&self, name: &str) -> Result<&FitqTensorRecord> {
        self.tensors
            .get(name)
            .ok_or_else(|| invalid(format!("missing FITQ tensor '{name}'")))
    }

    /// Reads exact part bytes from an open file handle.
    pub fn read_part_bytes(&self, file: &mut File, rec: &FitqTensorRecord, part: &str) -> Result<Vec<u8>> {
        let (off, len) = rec.part(part)?;
        let len_usize = usize::try_from(len).map_err(|_| invalid("part size overflows usize"))?;
        let mut buf = vec![0u8; len_usize];
        file.seek(SeekFrom::Start(self.data_start + off))?;
        file.read_exact(&mut buf)?;
        Ok(buf)
    }

    /// Reads `signs` record bits as `Vec<u32>`.
    pub fn read_signs_u32(&self, file: &mut File, name: &str) -> Result<Vec<u32>> {
        let rec = self.record(name)?;
        match rec.kind {
            FitqKind::Signs { .. } => {}
            _ => return Err(invalid(format!("'{name}' is not a 'signs' record"))),
        }
        let raw = self.read_part_bytes(file, rec, "bits")?;
        Ok(bytes_to_u32_le(&raw))
    }

    /// Reads an `exact` tensor and converts it to `Vec<f32>`.
    pub fn read_exact_f32(&self, file: &mut File, name: &str) -> Result<Vec<f32>> {
        let rec = self.record(name)?;
        let dtype = match &rec.kind {
            FitqKind::Exact { dtype } => dtype.as_str(),
            _ => return Err(invalid(format!("'{name}' is not an 'exact' record"))),
        };
        let raw = self.read_part_bytes(file, rec, "data")?;
        exact_bytes_to_f32(dtype, &raw)
    }

    /// Reads an `exact` tensor's raw bytes (zero-conversion).
    pub fn read_exact_raw(&self, file: &mut File, name: &str) -> Result<Vec<u8>> {
        let rec = self.record(name)?;
        match &rec.kind {
            FitqKind::Exact { .. } => self.read_part_bytes(file, rec, "data"),
            _ => Err(invalid(format!("'{name}' is not an 'exact' record"))),
        }
    }

    /// Streams an `int8row` (or `exact BF16`) lookup table directly into packed BF16 bytes (`[R, d]`)
    /// without allocating a large intermediate `Vec<f32>`.
    pub fn read_table_as_bf16(&self, file: &mut File, name: &str) -> Result<Vec<u8>> {
        let rec = self.record(name)?;
        match &rec.kind {
            FitqKind::Exact { dtype } if dtype == "BF16" => self.read_part_bytes(file, rec, "data"),
            FitqKind::Exact { dtype } => {
                let f = exact_bytes_to_f32(dtype, &self.read_part_bytes(file, rec, "data")?)?;
                Ok(crate::quant::f32_slice_to_bf16_bytes(&f))
            }
            FitqKind::Int8Row => {
                if rec.shape.len() != 2 {
                    return Err(invalid(format!("'{name}': expected 2D shape")));
                }
                let (rows, cols) = (rec.shape[0], rec.shape[1]);
                let scale_bytes = self.read_part_bytes(file, rec, "scale")?;
                if scale_bytes.len() != rows * 2 {
                    return Err(invalid(format!("'{name}': scale len mismatch")));
                }
                let (u8_off, u8_len) = rec.part("u8")?;
                if u8_len as usize != rows * cols {
                    return Err(invalid(format!("'{name}': u8 len mismatch")));
                }
                file.seek(SeekFrom::Start(self.data_start + u8_off))?;

                let mut bf16 = vec![0u8; rows * cols * 2];
                const CHUNK_ROWS: usize = 4096;
                let mut row_buf = vec![0u8; CHUNK_ROWS.min(rows) * cols];
                let mut r0 = 0usize;
                while r0 < rows {
                    let take_rows = (rows - r0).min(CHUNK_ROWS);
                    let u8_slice = &mut row_buf[..take_rows * cols];
                    file.read_exact(u8_slice)?;
                    for lr in 0..take_rows {
                        let r = r0 + lr;
                        let s_bits = u16::from_le_bytes([scale_bytes[2 * r], scale_bytes[2 * r + 1]]);
                        let s = f16_to_f32(s_bits);
                        let src = &u8_slice[lr * cols..(lr + 1) * cols];
                        let dst = &mut bf16[(r * cols) * 2..((r + 1) * cols) * 2];
                        for (c, &u) in src.iter().enumerate() {
                            let val = s * ((u as i32 - 128) as f32);
                            let b = f32_to_bf16(val).to_le_bytes();
                            dst[2 * c] = b[0];
                            dst[2 * c + 1] = b[1];
                        }
                    }
                    r0 += take_rows;
                }
                Ok(bf16)
            }
            _ => Err(invalid(format!(
                "'{name}': expected int8row or exact for table read"
            ))),
        }
    }

    /// Reads any matrix (`plain8`, `packed`, or `exact`) and returns `(original_basis_f32, n_rows, k_cols)`.
    pub fn read_matrix_unrotated_f32(
        &self,
        file: &mut File,
        name: &str,
    ) -> Result<(Vec<f32>, usize, usize)> {
        let rec = self.record(name)?;
        if rec.shape.len() != 2 {
            return Err(invalid(format!(
                "'{name}': expected 2D matrix shape, got {:?}",
                rec.shape
            )));
        }
        let (n_rows, k_cols) = (rec.shape[0], rec.shape[1]);

        if let FitqKind::Exact { dtype } = &rec.kind {
            let vals = exact_bytes_to_f32(dtype, &self.read_part_bytes(file, rec, "data")?)?;
            if vals.len() != n_rows * k_cols {
                return Err(invalid(format!("'{name}': element count mismatch")));
            }
            return Ok((vals, n_rows, k_cols));
        }

        let s_row_bytes = self.read_part_bytes(file, rec, "s_row")?;
        if s_row_bytes.len() != n_rows * 2 {
            return Err(invalid(format!("'{name}': s_row byte length mismatch")));
        }
        let mut s_row = Vec::with_capacity(n_rows);
        for c in s_row_bytes.chunks_exact(2) {
            s_row.push(f16_to_f32(u16::from_le_bytes([c[0], c[1]])));
        }

        let wt = match &rec.kind {
            FitqKind::Plain8 => {
                let u8_bytes = self.read_part_bytes(file, rec, "u8")?;
                if u8_bytes.len() != n_rows * k_cols {
                    return Err(invalid(format!("'{name}': u8 byte length mismatch")));
                }
                let mut wt = vec![0.0f32; n_rows * k_cols];
                for r in 0..n_rows {
                    let sr = s_row[r];
                    let src = &u8_bytes[r * k_cols..(r + 1) * k_cols];
                    let dst = &mut wt[r * k_cols..(r + 1) * k_cols];
                    for (c, &u) in src.iter().enumerate() {
                        dst[c] = sr * ((u as i32 - 128) as f32);
                    }
                }
                wt
            }
            FitqKind::Packed => {
                if n_rows % 16 != 0 || k_cols % 16 != 0 {
                    return Err(invalid(format!(
                        "'{name}': packed shape [{n_rows}, {k_cols}] must be multiples of 16"
                    )));
                }
                let code = rec.code.ok_or_else(|| invalid(format!("'{name}': missing code")))?;
                let unit = rec.unit.ok_or_else(|| invalid(format!("'{name}': missing unit")))?;
                let stream_bytes = self.read_part_bytes(file, rec, "streams")?;
                let words = bytes_to_u32_le(&stream_bytes);
                let tiles_n = n_rows / 16;
                let tiles_k = k_cols / 16;
                let w_words = code.spec().w;
                if words.len() != tiles_n * tiles_k * w_words {
                    return Err(invalid(format!("'{name}': stream word count mismatch")));
                }
                let centre = (code.spec().centre256 as f64 / 256.0) as f32;
                let mut wt = vec![0.0f32; n_rows * k_cols];
                let mut q = [0u8; 256];
                for ti in 0..tiles_n {
                    for tj in 0..tiles_k {
                        let tw = &words[(ti * tiles_k + tj) * w_words..][..w_words];
                        decode_tile(code, tw, &mut q);
                        for lr in 0..16 {
                            let r = ti * 16 + lr;
                            let sr = s_row[r];
                            let dst = &mut wt[r * k_cols + tj * 16..][..16];
                            for lc in 0..16 {
                                let qv = q[lr * 16 + lc] as f32;
                                dst[lc] = ((qv - centre) * unit) * sr;
                            }
                        }
                    }
                }
                wt
            }
            _ => {
                return Err(invalid(format!(
                    "'{name}': unsupported matrix kind {:?}",
                    rec.kind
                )))
            }
        };

        if rec.rot_in == 1 && rec.rot_out == 1 {
            return Ok((wt, n_rows, k_cols));
        }

        let sign_in = match &rec.sign_in {
            Some(sname) => Some(self.read_signs_u32(file, sname)?),
            None => None,
        };
        let sign_out = if rec.rot_out > 1 {
            Some(bytes_to_u32_le(&self.read_part_bytes(file, rec, "out_signs")?))
        } else {
            None
        };

        let orig = unrotate_matrix_f64_to_f32(
            &wt,
            n_rows,
            k_cols,
            rec.rot_in,
            sign_in.as_deref(),
            rec.rot_out,
            sign_out.as_deref(),
        );
        Ok((orig, n_rows, k_cols))
    }
}

#[inline]
fn bytes_to_u32_le(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Exact IEEE 754 binary16 -> binary32 conversion (subnormals and Inf/NaN included, §6.6).
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let mut e = ((h >> 10) & 31) as u32;
    let mut m = (h & 1023) as u32;
    let f = if e == 31 {
        s | 0x7F80_0000 | (m << 13)
    } else if e != 0 {
        s | ((e + 112) << 23) | (m << 13)
    } else if m == 0 {
        s
    } else {
        e = 113;
        while (m & 1024) == 0 {
            m <<= 1;
            e -= 1;
        }
        s | (e << 23) | ((m & 1023) << 13)
    };
    f32::from_bits(f)
}

#[inline]
fn f8_e5m2_to_f32(v: u8) -> f32 {
    let s = ((v as u32) & 0x80) << 24;
    let e = ((v >> 2) & 31) as i32;
    let m = (v & 3) as f32;
    if e == 31 {
        if m == 0.0 {
            if s != 0 { f32::NEG_INFINITY } else { f32::INFINITY }
        } else {
            f32::NAN
        }
    } else if e == 0 {
        let val = m * 2.0f32.powi(-16);
        if s != 0 { -val } else { val }
    } else {
        let val = (1.0 + m * 0.25) * 2.0f32.powi(e - 15);
        if s != 0 { -val } else { val }
    }
}

pub fn exact_bytes_to_f32(dtype: &str, raw: &[u8]) -> Result<Vec<f32>> {
    match dtype {
        "F32" => Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        "BF16" => Ok(raw
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        "F16" => Ok(raw
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        "F8_E4M3" => Ok(raw.iter().map(|&b| decode_fp8_e4m3fn(b)).collect()),
        "F8_E5M2" => Ok(raw.iter().map(|&b| f8_e5m2_to_f32(b)).collect()),
        "F64" => Ok(raw
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32)
            .collect()),
        other => Err(invalid(format!("unsupported FITQ exact dtype '{other}'"))),
    }
}

#[inline]
fn stream_bit(w: &[u32], b_bits: isize, mut x: isize) -> u32 {
    x %= b_bits;
    if x < 0 {
        x += b_bits;
    }
    let ux = x as usize;
    (w[ux >> 5] >> (31 - (ux & 31))) & 1
}

#[inline]
fn bit_window(w: &[u32], b_bits: isize, e: isize, l: usize) -> u32 {
    let mut s = 0u32;
    for i in 0..l {
        s = (s << 1) | stream_bit(w, b_bits, e - (l as isize) + (i as isize));
    }
    s
}

#[inline]
fn word_syav(x: u32, t: usize) -> u32 {
    let r1 = x.wrapping_mul(SYAV_K[t & 3]);
    (r1 & SYAV_M).wrapping_mul(0x11).wrapping_add(r1)
}

#[inline]
fn coarse_q2(x: u32, t: usize) -> u32 {
    let a = x.wrapping_mul(FITQ_K0[t & 3]);
    (a & 0x0F0F_0F0F).wrapping_add((a >> 4) & 0x0F0F_0F0F)
}

#[inline]
fn coarse_q3(x: u32, t: usize) -> u32 {
    let a = x.wrapping_mul(FITQ_K0[t & 3]);
    let b = x.wrapping_mul(FITQ_K1[t & 3]);
    (a & 0x0F0F_0F0F)
        .wrapping_add((a >> 4) & 0x0F0F_0F0F)
        .wrapping_add(b & 0x0F0F_0F0F)
}

#[inline]
fn fine_word(wf: &[u32], t: usize, f_bits: usize) -> u32 {
    match f_bits {
        2 => (wf[t >> 2] >> (2 * (t & 3))) & 0x0303_0303,
        4 => (wf[t >> 1] >> (4 * (t & 1))) & 0x0F0F_0F0F,
        3 => {
            let g = t >> 3;
            let s = t & 7;
            let u0 = wf[3 * g];
            let u1 = wf[3 * g + 1];
            let u2 = wf[3 * g + 2];
            match s {
                0 => u0 & 0x0707_0707,
                1 => (u0 >> 3) & 0x0707_0707,
                2 => u1 & 0x0707_0707,
                3 => (u1 >> 3) & 0x0707_0707,
                4 => u2 & 0x0707_0707,
                5 => (u2 >> 3) & 0x0707_0707,
                6 => ((u0 >> 6) & 0x0303_0303) | ((u1 >> 4) & 0x0404_0404),
                _ => ((u1 >> 7) & 0x0101_0101) | ((u2 >> 5) & 0x0606_0606),
            }
        }
        _ => 0,
    }
}

/// Decodes one FITQ ring of `nvals = 32 * m` values into `out_q[..nvals]`.
pub fn decode_ring(code: FitqCode, words: &[u32], nvals: usize, out_q: &mut [u8]) {
    let sp = code.spec();
    debug_assert!(nvals > 0 && nvals % 32 == 0);
    debug_assert!(out_q.len() >= nvals);
    let n_steps = nvals / 4;

    if sp.f_bits > 0 {
        let b_c = (n_steps * sp.k_s_c) as isize;
        let w_c = ((n_steps * sp.k_s_c) + 31) / 32;
        let wf = &words[w_c..];
        for t in 0..n_steps {
            let x = bit_window(words, b_c, ((t + 1) * sp.k_s_c) as isize, sp.l);
            let cv = if sp.is_q2 { coarse_q2(x, t) } else { coarse_q3(x, t) };
            let fv = fine_word(wf, t, sp.f_bits);
            let r = sp.sc.wrapping_mul(cv).wrapping_add(sp.delta.wrapping_mul(fv));
            out_q[4 * t] = r as u8;
            out_q[4 * t + 1] = (r >> 8) as u8;
            out_q[4 * t + 2] = (r >> 16) as u8;
            out_q[4 * t + 3] = (r >> 24) as u8;
        }
    } else {
        let b = (n_steps * sp.k_s) as isize;
        for t in 0..n_steps {
            let x = bit_window(words, b, ((t + 1) * sp.k_s) as isize, sp.l);
            let r = word_syav(x, t);
            out_q[4 * t] = r as u8;
            out_q[4 * t + 1] = (r >> 8) as u8;
            out_q[4 * t + 2] = (r >> 16) as u8;
            out_q[4 * t + 3] = (r >> 24) as u8;
        }
    }
}

/// Decodes one `16 x 16` FITQ tile (256 values in row-major tile order).
#[inline]
pub fn decode_tile(code: FitqCode, words: &[u32], out_q: &mut [u8; 256]) {
    decode_ring(code, words, 256, out_q);
}

/// Sylvester-order orthonormal FWHT in `f64` over consecutive blocks of size `block`.
pub fn fwht_inplace_f64(v: &mut [f64], block: usize) {
    if block <= 1 {
        return;
    }
    debug_assert!(block.is_power_of_two() && v.len() % block == 0);
    let scale = 1.0 / (block as f64).sqrt();
    for chunk in v.chunks_exact_mut(block) {
        let mut h = 1usize;
        while h < block {
            let step = h * 2;
            for i in (0..block).step_by(step) {
                for j in i..i + h {
                    let a = chunk[j];
                    let b = chunk[j + h];
                    chunk[j] = a + b;
                    chunk[j + h] = a - b;
                }
            }
            h = step;
        }
        for x in chunk.iter_mut() {
            *x *= scale;
        }
    }
}

#[inline]
fn sign_bit_f64(bits: &[u32], idx: usize) -> f64 {
    if ((bits[idx >> 5] >> (idx & 31)) & 1) != 0 {
        -1.0
    } else {
        1.0
    }
}

/// Computes `W = diag(σ_out) · had_out · W̃ · had_in · diag(σ_in)` in `f64`, rounded once to `f32` (§7.4).
pub fn unrotate_matrix_f64_to_f32(
    wt: &[f32],
    n_rows: usize,
    k_cols: usize,
    rot_in: usize,
    sign_in: Option<&[u32]>,
    rot_out: usize,
    sign_out: Option<&[u32]>,
) -> Vec<f32> {
    assert_eq!(wt.len(), n_rows * k_cols);
    assert!(rot_in >= 1 && rot_in.is_power_of_two() && k_cols % rot_in == 0);
    assert!(rot_out >= 1 && rot_out.is_power_of_two() && n_rows % rot_out == 0);

    let mut out = vec![0.0f32; n_rows * k_cols];
    let n_workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16);
    let blocks_total = n_rows / rot_out;
    let blocks_per_chunk = (blocks_total.div_ceil(n_workers)).max(1);
    let rows_per_chunk = blocks_per_chunk * rot_out;

    std::thread::scope(|scope| {
        for (chunk_idx, out_chunk) in out.chunks_mut(rows_per_chunk * k_cols).enumerate() {
            let r_start = chunk_idx * rows_per_chunk;
            let chunk_rows = out_chunk.len() / k_cols;
            let wt_chunk = &wt[r_start * k_cols..(r_start + chunk_rows) * k_cols];
            scope.spawn(move || {
                let mut row_buf = vec![0.0f64; rot_out * k_cols];
                let mut col_buf = vec![0.0f64; rot_out];
                for b in 0..(chunk_rows / rot_out) {
                    let br = b * rot_out;
                    let src = &wt_chunk[br * k_cols..(br + rot_out) * k_cols];
                    for lr in 0..rot_out {
                        let dst_r = &mut row_buf[lr * k_cols..(lr + 1) * k_cols];
                        for c in 0..k_cols {
                            dst_r[c] = src[lr * k_cols + c] as f64;
                        }
                        if rot_in > 1 {
                            fwht_inplace_f64(dst_r, rot_in);
                            if let Some(si) = sign_in {
                                for c in 0..k_cols {
                                    dst_r[c] *= sign_bit_f64(si, c);
                                }
                            }
                        }
                    }

                    let dst = &mut out_chunk[br * k_cols..(br + rot_out) * k_cols];
                    if rot_out > 1 {
                        for c in 0..k_cols {
                            for lr in 0..rot_out {
                                col_buf[lr] = row_buf[lr * k_cols + c];
                            }
                            fwht_inplace_f64(&mut col_buf, rot_out);
                            for lr in 0..rot_out {
                                let s = sign_out
                                    .map(|so| sign_bit_f64(so, r_start + br + lr))
                                    .unwrap_or(1.0);
                                dst[lr * k_cols + c] = (col_buf[lr] * s) as f32;
                            }
                        }
                    } else {
                        for (d, &v) in dst.iter_mut().zip(row_buf.iter()) {
                            *d = v as f32;
                        }
                    }
                }
            });
        }
    });

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_vector(
        code: FitqCode,
        nvals: usize,
        words: &[u32],
        q_prefix: &[u8],
        expected_sum: u64,
        expected_check: u32,
        unit_srow_w: Option<(u32, u16, [u32; 8])>,
    ) {
        let mut q = vec![0u8; nvals];
        decode_ring(code, words, nvals, &mut q);
        assert_eq!(&q[..q_prefix.len()], q_prefix, "{:?} ring {nvals} q prefix", code);

        let sum: u64 = q.iter().map(|&v| v as u64).sum();
        assert_eq!(sum, expected_sum, "{:?} ring {nvals} sum", code);

        let check: u32 = q
            .iter()
            .enumerate()
            .map(|(i, &v)| ((i as u64 + 1) * (v as u64)) as u32)
            .fold(0u32, u32::wrapping_add);
        assert_eq!(check, expected_check, "{:?} ring {nvals} check", code);

        if let Some((unit_bits, srow_bits, expected_w)) = unit_srow_w {
            let unit = f32::from_bits(unit_bits);
            let srow = f16_to_f32(srow_bits);
            let centre = (code.spec().centre256 as f64 / 256.0) as f32;
            let got: [u32; 8] = std::array::from_fn(|i| {
                let w = ((q[i] as f32 - centre) * unit) * srow;
                w.to_bits()
            });
            assert_eq!(got, expected_w, "{:?} w[0:8]", code);
        }
    }

    #[test]
    fn test_fitq_spec_vectors_all_7_codes() {
        // §6.8 official FITQ conformance vectors
        assert_vector(
            FitqCode::T2,
            256,
            &[
                0x87985AA5, 0x155B24A3, 0x4820F4C4, 0x81B3AC98, 0x703A0788, 0x29A8E24D, 0x89CA4F1D, 0xC5186E29,
                0xD37862A7, 0x3AB14B11, 0x69BF3DF8, 0x4E0F25F8, 0xFCBE64A0, 0x3565EA15, 0x8CC6CEC6, 0xF6DAAD69,
            ],
            &[
                18, 167, 117, 147, 24, 207, 108, 84, 92, 96, 125, 129, 82, 183, 223, 66,
                54, 76, 73, 41, 142, 204, 104, 135, 168, 135, 16, 89, 222, 27, 166, 134,
                120, 120, 85, 160, 32, 40, 111, 57, 120, 105, 44, 59, 184, 162, 184, 105,
                174, 0, 65, 115, 102, 133, 77, 121, 176, 99, 91, 170, 56, 9, 66, 40,
            ],
            32953,
            0x0043D88E,
            Some((
                0x3C99E99B,
                0x3555,
                [0xBF2DADD8, 0x3E824B99, 0xBD6FEDC0, 0x3E045C8C, 0xBF240FD8, 0x3F014321, 0xBDEB5EDD, 0xBE87C7B6],
            )),
        );

        assert_vector(
            FitqCode::T2p5,
            256,
            &[
                0x87985AA5, 0x155B24A3, 0x4820F4C4, 0x81B3AC98, 0x703A0788, 0x29A8E24D, 0x89CA4F1D, 0xC5186E29,
                0xD37862A7, 0x3AB14B11, 0x69BF3DF8, 0x4E0F25F8, 0xFCBE64A0, 0x3565EA15, 0x8CC6CEC6, 0xF6DAAD69,
                0xCD8C4692, 0xEE9AA39D, 0xE7C283C9, 0x40C4FA94,
            ],
            &[
                148, 86, 115, 106, 90, 81, 219, 165, 106, 71, 83, 228, 130, 106, 159, 126,
                120, 112, 72, 65, 108, 16, 148, 83, 84, 174, 128, 106, 32, 195, 98, 79,
                170, 143, 121, 73, 72, 104, 148, 220, 112, 229, 148, 222, 128, 116, 104, 124,
                206, 62, 121, 104, 54, 80, 63, 122, 66, 0, 246, 183, 104, 105, 100, 44,
            ],
            31815,
            0x003F11F1,
            Some((
                0x3CA84241,
                0x3555,
                [0x3E17B545, 0xBE8D6D5D, 0xBD9F2EBE, 0xBE0EAC46, 0xBE7ED16F, 0xBE9EF32B, 0x3F22568A, 0x3E876E60],
            )),
        );
        assert_vector(
            FitqCode::T2p5,
            32,
            &[0x87985AA5, 0x155B24A3, 0x48200000],
            &[
                148, 166, 115, 121, 90, 81, 155, 79, 106, 71, 83, 228, 130, 106, 159, 126,
                120, 112, 72, 65, 108, 16, 148, 83, 84, 174, 128, 106, 32, 195, 98, 79,
            ],
            3584,
            0x0000DE96,
            None,
        );

        assert_vector(
            FitqCode::T3,
            256,
            &[
                0x87985AA5, 0x155B24A3, 0x4820F4C4, 0x81B3AC98, 0x703A0788, 0x29A8E24D, 0x89CA4F1D, 0xC5186E29,
                0xD37862A7, 0x3AB14B11, 0x69BF3DF8, 0x4E0F25F8, 0xFCBE64A0, 0x3565EA15, 0x8CC6CEC6, 0xF6DAAD69,
                0xCD8C4692, 0xEE9AA39D, 0xE7C283C9, 0x40C4FA94, 0x2D54BEBF, 0xEAE37C3E, 0x29FB2F0C, 0xCF4BA921,
            ],
            &[
                246, 172, 230, 149, 124, 140, 148, 104, 18, 62, 26, 238, 182, 120, 57, 90,
                204, 109, 185, 117, 72, 174, 144, 199, 214, 54, 122, 117, 184, 162, 184, 105,
                162, 150, 128, 88, 112, 183, 35, 139, 206, 122, 24, 166, 84, 183, 206, 126,
                72, 211, 110, 115, 58, 118, 135, 102, 148, 156, 155, 117, 90, 60, 165, 180,
            ],
            33981,
            0x0040FF36,
            Some((
                0x3CAB35F1,
                0x3555,
                [0x3F5553CD, 0x3EA2C4EE, 0x3F38CC96, 0x3E21806D, 0xBC8664F3, 0x3DC2A06B, 0x3E1A5E9F, 0xBE1F70A7],
            )),
        );

        assert_vector(
            FitqCode::T3p5,
            256,
            &[
                0x87985AA5, 0x155B24A3, 0x4820F4C4, 0x81B3AC98, 0x703A0788, 0x29A8E24D, 0x89CA4F1D, 0xC5186E29,
                0xD37862A7, 0x3AB14B11, 0x69BF3DF8, 0x4E0F25F8, 0xFCBE64A0, 0x3565EA15, 0x8CC6CEC6, 0xF6DAAD69,
                0xCD8C4692, 0xEE9AA39D, 0xE7C283C9, 0x40C4FA94, 0x2D54BEBF, 0xEAE37C3E, 0x29FB2F0C, 0xCF4BA921,
                0xF79556D6, 0xF4B8B651, 0xAC2E0A68, 0xC104A7F9,
            ],
            &[
                6, 14, 24, 21, 13, 13, 39, 31, 21, 26, 26, 18, 26, 27, 29, 20,
                19, 25, 33, 13, 21, 31, 15, 29, 20, 23, 26, 20, 8, 20, 21, 25,
                29, 17, 21, 28, 26, 39, 20, 27, 21, 17, 13, 9, 33, 21, 13, 19,
                21, 17, 24, 20, 24, 31, 24, 27, 16, 15, 25, 27, 28, 22, 22, 16,
            ],
            5395,
            0x000A6906,
            Some((
                0x3E14F4B8,
                0x3555,
                [0xBF3A2642, 0xBEADBD4F, 0x3E14EB69, 0x00000000, 0xBEC68F36, 0xBEC68F36, 0x3F5F611D, 0x3EF83304],
            )),
        );
        assert_vector(
            FitqCode::T3p5,
            160,
            &[
                0x87985AA5, 0x155B24A3, 0x4820F4C4, 0x81B3AC98, 0x703A0788, 0x29A8E24D, 0x89CA4F1D, 0xC5180000,
                0xD37862A7, 0x3AB14B11, 0x69BF3DF8, 0x4E0F25F8, 0xFCBE64A0, 0x3565EA15, 0x8CC6CEC6, 0xF6DAAD69,
                0xCD8C4692, 0xEE9AA39D,
            ],
            &[
                18, 27, 15, 23, 17, 9, 14, 2, 21, 26, 34, 17, 26, 27, 25, 20,
                19, 29, 33, 17, 17, 31, 11, 33, 20, 15, 30, 20, 8, 12, 25, 25,
                21, 13, 25, 32, 30, 39, 28, 23, 33, 29, 25, 17, 33, 9, 9, 15,
                17, 17, 28, 20, 24, 23, 28, 35, 20, 15, 21, 15, 36, 14, 10, 8,
            ],
            3394,
            0x00042672,
            None,
        );

        assert_vector(
            FitqCode::T4,
            256,
            &[
                0x87985AA5, 0x155B24A3, 0x4820F4C4, 0x81B3AC98, 0x703A0788, 0x29A8E24D, 0x89CA4F1D, 0xC5186E29,
                0xD37862A7, 0x3AB14B11, 0x69BF3DF8, 0x4E0F25F8, 0xFCBE64A0, 0x3565EA15, 0x8CC6CEC6, 0xF6DAAD69,
                0xCD8C4692, 0xEE9AA39D, 0xE7C283C9, 0x40C4FA94, 0x2D54BEBF, 0xEAE37C3E, 0x29FB2F0C, 0xCF4BA921,
                0xF79556D6, 0xF4B8B651, 0xAC2E0A68, 0xC104A7F9, 0xEA8E0D84, 0x4CED9B7B, 0x0FD213FA, 0xF803D0AC,
            ],
            &[
                32, 31, 20, 36, 16, 31, 45, 43, 21, 28, 22, 14, 34, 26, 31, 39,
                36, 29, 31, 33, 37, 17, 30, 40, 17, 39, 31, 23, 26, 39, 26, 25,
                25, 39, 42, 34, 14, 12, 24, 22, 22, 26, 25, 23, 48, 36, 36, 47,
                17, 25, 20, 27, 18, 30, 11, 20, 31, 52, 29, 33, 36, 39, 31, 13,
            ],
            7444,
            0x000E8E63,
            Some((
                0x3DF62ACF,
                0x3555,
                [0x3E0F8FFF, 0x3DCD16DA, 0xBEAE536D, 0x3E99D124, 0xBF002E49, 0x3DCD16DA, 0x3F2932DA, 0x3F14B092],
            )),
        );

        assert_vector(
            FitqCode::T5,
            256,
            &[
                0x87985AA5, 0x155B24A3, 0x4820F4C4, 0x81B3AC98, 0x703A0788, 0x29A8E24D, 0x89CA4F1D, 0xC5186E29,
                0xD37862A7, 0x3AB14B11, 0x69BF3DF8, 0x4E0F25F8, 0xFCBE64A0, 0x3565EA15, 0x8CC6CEC6, 0xF6DAAD69,
                0xCD8C4692, 0xEE9AA39D, 0xE7C283C9, 0x40C4FA94, 0x2D54BEBF, 0xEAE37C3E, 0x29FB2F0C, 0xCF4BA921,
                0xF79556D6, 0xF4B8B651, 0xAC2E0A68, 0xC104A7F9, 0xEA8E0D84, 0x4CED9B7B, 0x0FD213FA, 0xF803D0AC,
                0xC0D42547, 0xCBE00859, 0x9782E8AC, 0x9876B107, 0x8498B3AC, 0xCF42219A, 0xE555A062, 0x7A60D10E,
            ],
            &[
                110, 134, 108, 163, 78, 108, 139, 131, 103, 133, 102, 98, 125, 116, 113, 143,
                135, 89, 106, 149, 107, 68, 88, 140, 66, 131, 122, 109, 121, 159, 121, 101,
                112, 122, 164, 88, 38, 97, 96, 72, 137, 146, 128, 95, 193, 161, 110, 175,
                110, 96, 101, 122, 105, 137, 56, 115, 122, 181, 165, 139, 119, 129, 118, 78,
            ],
            29464,
            0x00395CEA,
            Some((
                0x3D073D59,
                0x3555,
                [0xBD4ACF58, 0x3E5BB5F4, 0xBD92794E, 0x3F089D72, 0xBECDA073, 0xBD92794E, 0x3E8A05FF, 0x3E39E8BB],
            )),
        );

        assert_vector(
            FitqCode::T6,
            256,
            &[
                0x87985AA5, 0x155B24A3, 0x4820F4C4, 0x81B3AC98, 0x703A0788, 0x29A8E24D, 0x89CA4F1D, 0xC5186E29,
                0xD37862A7, 0x3AB14B11, 0x69BF3DF8, 0x4E0F25F8, 0xFCBE64A0, 0x3565EA15, 0x8CC6CEC6, 0xF6DAAD69,
                0xCD8C4692, 0xEE9AA39D, 0xE7C283C9, 0x40C4FA94, 0x2D54BEBF, 0xEAE37C3E, 0x29FB2F0C, 0xCF4BA921,
                0xF79556D6, 0xF4B8B651, 0xAC2E0A68, 0xC104A7F9, 0xEA8E0D84, 0x4CED9B7B, 0x0FD213FA, 0xF803D0AC,
                0xC0D42547, 0xCBE00859, 0x9782E8AC, 0x9876B107, 0x8498B3AC, 0xCF42219A, 0xE555A062, 0x7A60D10E,
                0x686504EE, 0xD7ECB2D2, 0x776C9329, 0x4431F40D, 0x2CBD43F5, 0x1CB79314, 0x3479EBBE, 0x28CBC819,
            ],
            &[
                102, 110, 116, 167, 91, 120, 156, 160, 107, 121, 118, 98, 131, 118, 119, 150,
                155, 77, 98, 121, 136, 92, 124, 154, 64, 154, 120, 60, 99, 169, 108, 64,
                129, 150, 148, 127, 57, 81, 111, 78, 130, 140, 109, 90, 153, 133, 138, 182,
                104, 113, 113, 135, 56, 94, 73, 86, 111, 187, 149, 177, 118, 138, 88, 72,
            ],
            29236,
            0x0038D490,
            Some((
                0x3D16A4F8,
                0x3555,
                [0xBE03C81C, 0xBCFB0341, 0x3D2FB57B, 0x3F2B009E, 0xBE86EB59, 0x3DBC4270, 0x3F087CF8, 0x3F1509EF],
            )),
        );
    }

    #[test]
    fn test_fitq_rotation_roundtrip() {
        for &(n, k, rot_in, rot_out) in &[(128usize, 256usize, 256usize, 128usize), (256, 128, 128, 128)] {
            let mut rng = 0x9E37_79B9u32;
            let mut next_f = || -> f32 {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                ((rng as f32) / (u32::MAX as f32)) - 0.5
            };
            let wt: Vec<f32> = (0..n * k).map(|_| next_f()).collect();
            let x: Vec<f32> = (0..k).map(|_| next_f()).collect();
            let sign_in: Vec<u32> = (0..k / 32).map(|i| 0xA55A_0F0Fu32.wrapping_mul(i as u32 + 1)).collect();
            let sign_out: Vec<u32> = (0..n / 32).map(|i| 0x5AA5_F0F0u32.wrapping_mul(i as u32 + 3)).collect();

            let w_orig = unrotate_matrix_f64_to_f32(
                &wt,
                n,
                k,
                rot_in,
                Some(&sign_in),
                rot_out,
                Some(&sign_out),
            );

            // R_out^-1(W_tilde * R_in(x))
            let mut x_rot: Vec<f64> = x
                .iter()
                .enumerate()
                .map(|(i, &v)| (v as f64) * sign_bit_f64(&sign_in, i))
                .collect();
            fwht_inplace_f64(&mut x_rot, rot_in);
            let mut y_tilde = vec![0.0f64; n];
            for r in 0..n {
                let mut acc = 0.0f64;
                for c in 0..k {
                    acc += (wt[r * k + c] as f64) * x_rot[c];
                }
                y_tilde[r] = acc;
            }
            fwht_inplace_f64(&mut y_tilde, rot_out);
            for r in 0..n {
                y_tilde[r] *= sign_bit_f64(&sign_out, r);
            }

            let mut max_err = 0.0f64;
            for r in 0..n {
                let mut acc = 0.0f64;
                for c in 0..k {
                    acc += (w_orig[r * k + c] as f64) * (x[c] as f64);
                }
                max_err = max_err.max((acc - y_tilde[r]).abs());
            }
            assert!(max_err < 1e-5, "rotation roundtrip max_err={max_err}");
        }
    }
}
