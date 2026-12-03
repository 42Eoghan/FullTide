//! Dequant GGML — layouts exacts (docs/ggml_quantization_block_layouts_unsloth_dual_layout_guide.md).
//! Table (block_bytes, block_elems) **validée structurellement contre les 734 tenseurs** de
//! l'inventaire figé (test dequant_layout) : bytes == ceil(ne/block_elems) * block_bytes.

/// (type_id, block_bytes, block_elems)
pub const BLOCK_LAYOUTS: &[(u32, u64, u64)] = &[
    (0, 4, 1),     // F32
    (1, 2, 1),     // F16
    (30, 2, 1),    // BF16
    (26, 4, 1),    // I32
    (8, 34, 32),   // Q8_0
    (9, 40, 32),   // Q8_1
    (2, 18, 32),   // Q4_0
    (3, 20, 32),   // Q4_1
    (6, 22, 32),   // Q5_0
    (7, 24, 32),   // Q5_1
    (10, 84, 256), // Q2_K
    (11, 110, 256),// Q3_K
    (12, 144, 256),// Q4_K
    (13, 176, 256),// Q5_K
    (14, 210, 256),// Q6_K
    (16, 66, 256), // IQ2_XXS
    (17, 74, 256), // IQ2_XS
    (18, 98, 256), // IQ3_XXS
    (19, 50, 256), // IQ1_S
    (20, 18, 32),  // IQ4_NL
    (21, 110, 256),// IQ3_S
    (22, 82, 256), // IQ2_S
    (23, 136, 256),// IQ4_XS
    (29, 56, 256), // IQ1_M
    (39, 136, 256),// MXFP4 (fork Unsloth)
    (40, 144, 256),// NVFP4 (fork Unsloth)
    (42, 72, 256), // Q2_0 (fork Unsloth)
];

pub fn block_layout(ggml_type: u32) -> Option<(u64, u64)> {
    BLOCK_LAYOUTS
        .iter()
        .find(|(t, _, _)| *t == ggml_type)
        .map(|(_, b, n)| (*b, *n))
}

/// Taille attendue en octets d'un tenseur de `ne` éléments.
pub fn expected_bytes(ggml_type: u32, ne: u64) -> Option<u64> {
    let (bb, bn) = block_layout(ggml_type)?;
    Some(ne.div_ceil(bn) * bb)
}

pub fn f16_to_f32(h: u16) -> f32 {
    // IEEE half -> float (bit manipulation, exact)
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as i32;
    let frac = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        // subnormal
        if frac == 0 {
            sign << 31
        } else {
            let mut e = -14i32;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x3ff;
            ((sign << 31) | ((127 + e) as u32) << 23) | (f << 13)
        }
    } else if exp == 31 {
        (sign << 31) | 0x7f800000 | (frac << 13) // inf/nan
    } else {
        (sign << 31) | (((exp + 112) as u32) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

use crate::gguf_iq_tables::*;

const QK_K: usize = 256;

/// Dequant un seul bloc (bb octets -> bn éléments) à la volée, pour le matvec quantisé.
pub fn dequant_block_into(ggml_type: u32, src: &[u8], out: &mut Vec<f32>) {
    let start = out.len();
    match ggml_type {
        0 => out.extend(src.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))),
        1 => out.extend(src.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))),
        30 => out.extend(src.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))),
        _ => {
            // réutilise le chemin complet sur un buffer temporaire
            let ne = {
                let (_, bn) = block_layout(ggml_type).unwrap();
                bn as usize
            };
            let full = dequant(ggml_type, src, ne).unwrap();
            out.extend(full);
        }
    }
    debug_assert_eq!(out.len() - start, {
        let (_, bn) = block_layout(ggml_type).unwrap();
        bn as usize
    });
}

/// Dispatch complet : tous les types présents dans le GGUF verrouillé.
/// `data` = octets du tenseur (depuis data_start + offset), `ne` = nombre d'éléments.
pub fn dequant(ggml_type: u32, data: &[u8], ne: usize) -> Result<Vec<f32>, String> {
    let out = match ggml_type {
        0 | 1 | 30 | 8 | 2 => dequant_simple(ggml_type, data, ne)?,
        6 => dequant_q5_0(data, ne)?,
        12 => dequant_q4_k(data, ne)?,
        13 => dequant_q5_k(data, ne)?,
        14 => dequant_q6_k(data, ne)?,
        16 => dequant_iq2_xxs(data, ne)?,
        17 => dequant_iq2_xs(data, ne)?,
        22 => dequant_iq2_s(data, ne)?,
        18 => dequant_iq3_xxs(data, ne)?,
        19 => dequant_iq1_s(data, ne)?,
        20 => dequant_iq4_nl(data, ne)?,
        21 => dequant_iq3_s(data, ne)?,
        23 => dequant_iq4_xs(data, ne)?,
        29 => dequant_iq1_m(data, ne)?,
        39 => dequant_mxfp4(data, ne)?,
        40 => dequant_nvfp4(data, ne)?,
        42 => dequant_q2_0(data, ne)?,
        other => return Err(format!("dequant: type {} non supporté", other)),
    };
    if out.len() != ne {
        return Err(format!("dequant: {} elems lus pour ne={}", out.len(), ne));
    }
    Ok(out)
}

#[inline]
fn rd_f16(d: &[u8], off: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([d[off], d[off + 1]]))
}
#[inline]
fn rd_u16(d: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([d[off], d[off + 1]])
}
#[inline]
fn rd_u32(d: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]])
}

/// E8M0 -> float "half" (ggml_e8m0_to_fp32_half) : 2^(e-128), e=255 -> NaN.
fn e8m0_half(e: u8) -> f32 {
    if e < 2 {
        f32::from_bits(0x0020_0000u32 << e)
    } else if e == 255 {
        f32::NAN
    } else {
        f32::from_bits(((e as u32) - 1) << 23)
    }
}

/// UE4M3 -> float (ggml_ue4m3_to_fp32, déjà ×0.5) : 0 et 0x7F -> 0.
fn ue4m3(x: u8) -> f32 {
    if x == 0 || x == 0x7F {
        return 0.0;
    }
    let exp = (x >> 3) & 0xF;
    let man = x & 7;
    let raw = if exp == 0 {
        (man as f32) * f32::powi(2.0, -9)
    } else {
        (1.0 + (man as f32) / 8.0) * f32::powi(2.0, (exp as i32) - 7)
    };
    raw * 0.5
}

/// 6-bit scale+min K4 (get_scale_min_k4).
#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Q5_0 (type 6): 22 bytes / 32 elems = f16 d + u32 qh (5th bit) + 16B qs (32 x 4-bit nibbles).
/// y[j]      = d * (((qs[j] & 0xF) | (((qh >> j) & 1) << 4)) as i32 - 16)
/// y[j + 16] = d * (((qs[j] >> 4)  | (((qh >> (j + 16)) & 1) << 4)) as i32 - 16)
fn dequant_q5_0(data: &[u8], ne: usize) -> Result<Vec<f32>, String> {
    let mut y = Vec::with_capacity(ne);
    for blk in data.chunks_exact(22) {
        let d = rd_f16(blk, 0);
        let qh = rd_u32(blk, 2);
        let qs = &blk[6..22];
        for j in 0..16 {
            let xh0 = ((qh >> j) & 1) << 4;
            let q0 = ((qs[j] & 0x0F) as u32 | xh0) as i32 - 16;
            y.push(d * q0 as f32);
        }
        for j in 0..16 {
            let xh1 = ((qh >> (j + 16)) & 1) << 4;
            let q1 = ((qs[j] >> 4) as u32 | xh1) as i32 - 16;
            y.push(d * q1 as f32);
        }
    }
    Ok(y)
}

fn dequant_q4_k(data: &[u8], ne: usize) -> Result<Vec<f32>, String> {
    let mut y = Vec::with_capacity(ne);
    for blk in data.chunks_exact(144) {
        let d = rd_f16(blk, 0);
        let mn = rd_f16(blk, 2);
        let scales = &blk[4..16];
        let mut q = &blk[16..];
        let mut is = 0usize;
        for _ in 0..QK_K / 64 {
            let (sc, m) = get_scale_min_k4(is, scales);
            let d1 = d * sc as f32;
            let m1 = mn * m as f32;
            let (sc, m) = get_scale_min_k4(is + 1, scales);
            let d2 = d * sc as f32;
            let m2 = mn * m as f32;
            for l in 0..32 {
                y.push(d1 * (q[l] & 0xF) as f32 - m1);
            }
            for l in 0..32 {
                y.push(d2 * (q[l] >> 4) as f32 - m2);
            }
            q = &q[32..];
            is += 2;
        }
    }
    Ok(y)
}

fn dequant_q5_k(data: &[u8], ne: usize) -> Result<Vec<f32>, String> {
    let mut y = Vec::with_capacity(ne);
    for blk in data.chunks_exact(176) {
        let d = rd_f16(blk, 0);
        let mn = rd_f16(blk, 2);
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let mut ql = &blk[48..];
        let mut is = 0usize;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        for _ in 0..QK_K / 64 {
            let (sc, m) = get_scale_min_k4(is, scales);
            let d1 = d * sc as f32;
            let m1 = mn * m as f32;
            let (sc, m) = get_scale_min_k4(is + 1, scales);
            let d2 = d * sc as f32;
            let m2 = mn * m as f32;
            for l in 0..32 {
                y.push(d1 * ((ql[l] & 0xF) + if qh[l] & u1 != 0 { 16 } else { 0 }) as f32 - m1);
            }
            for l in 0..32 {
                y.push(d2 * ((ql[l] >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 }) as f32 - m2);
            }
            ql = &ql[32..];
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    Ok(y)
}

fn dequant_q6_k(data: &[u8], ne: usize) -> Result<Vec<f32>, String> {
    let mut y = vec![0.0f32; ne];
    let mut base = 0usize;
    for blk in data.chunks_exact(210) {
        let d = rd_f16(blk, 208);
        let ql0 = &blk[0..128];
        let qh0 = &blk[128..192];
        let sc0 = &blk[192..208];
        for n in (0..QK_K).step_by(128) {
            let ql = &ql0[n / 2..n / 2 + 64];
            let qh = &qh0[n / 4..n / 4 + 32];
            let sc = &sc0[n / 16..n / 16 + 8];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0xF) | (((qh[l]) & 3) << 4)) as i32 - 32;
                let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                y[base + n + l] = d * (sc[is] as i8) as f32 * q1 as f32;
                y[base + n + l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                y[base + n + l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                y[base + n + l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
            }
        }
        base += QK_K;
    }
    Ok(y)
}

#[inline]
fn grid8(tab: &[u64], idx: usize) -> [f32; 8] {
    let b = tab[idx].to_le_bytes();
    [
        b[0] as f32, b[1] as f32, b[2] as f32, b[3] as f32,
        b[4] as f32, b[5] as f32, b[6] as f32, b[7] as f32,
    ]
}

#[inline]
fn sign(tab: u8, j: usize) -> f32 {
    if tab & KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 }
}

fn dequant_iq2_xxs(data: &[u8], ne: usize) -> Result<Vec<f32>, String> {
    let mut y = Vec::with_capacity(ne);
    for blk in data.chunks_exact(66) {
        let d = rd_f16(blk, 0);
        for ib32 in 0..QK_K / 32 {
            let aux0 = rd_u32(blk, 2 + 8 * ib32);
            let aux1 = rd_u32(blk, 2 + 8 * ib32 + 4);
            let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
            let aux8 = aux0.to_le_bytes();
            for l in 0..4 {
                let g = grid8(&IQ2XXS_GRID, aux8[l] as usize);
                let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                for j in 0..8 {
                    y.push(db * g[j] * sign(signs, j));
                }
            }
        }
    }
    Ok(y)
}

fn dequant_iq2_xs(data: &[u8], ne: usize) -> Result<Vec<f32>, String> {
    let mut y = Vec::with_capacity(ne);
    for blk in data.chunks_exact(74) {
        let d = rd_f16(blk, 0);
        let scales = &blk[66..74];
        for ib32 in 0..QK_K / 32 {
            let db0 = d * (0.5 + (scales[ib32] & 0xF) as f32) * 0.25;
            let db1 = d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25;
            for l in 0..4 {
                let q = rd_u16(blk, 2 + 2 * (4 * ib32 + l));
                let g = grid8(&IQ2XS_GRID, (q & 511) as usize);
                let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                let db = if l / 2 == 0 { db0 } else { db1 };
                for j in 0..8 {
                    y.push(db * g[j] * sign(signs, j));
                }
            }
        }
    }
    Ok(y)
}

fn dequant_iq2_s(data: &[u8], ne: usize) -> Result<Vec<f32>, String> {
    let mut y = Vec::with_capacity(ne);
    for blk in data.chunks_exact(82) {
        let d = rd_f16(blk, 0);
        let qs0 = &blk[2..66];
        let qh = &blk[66..74];
        let scales = &blk[74..82];
        let signs0 = &qs0[32..64];
        for ib32 in 0..QK_K / 32 {
            let db0 = d * (0.5 + (scales[ib32] & 0xF) as f32) * 0.25;
            let db1 = d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25;
            for l in 0..4 {
                let dl = if l / 2 == 0 { db0 } else { db1 };
                let gidx = qs0[4 * ib32 + l] as usize | ((((qh[ib32] as usize) >> (2 * l)) & 3) << 8);
                let g = grid8(&IQ2S_GRID, gidx);
                let s = signs0[4 * ib32 + l];
                for j in 0..8 {
                    y.push(dl * g[j] * sign(s, j));
                }
            }
        }
    }
    Ok(y)
}

#[inline]
fn grid4_u8(tab: &[u32], idx: usize) -> [f32; 4] {
    let b = tab[idx].to_le_bytes();
    [b[0] as f32, b[1] as f32, b[2] as f32, b[3] as f32]
}

fn dequant_iq3_xxs(data: &[u8], ne: usize) -> Result<Vec<f32>, String> {
    let mut y = Vec::with_capacity(ne);
    for blk in data.chunks_exact(98) {
        let d = rd_f16(blk, 0);
        let qs = &blk[2..98];
        let ss = 2 + QK_K / 4; // scales_and_signs = qs + 64
        for ib32 in 0..QK_K / 32 {
            let aux = rd_u32(blk, ss + 4 * ib32);
            let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                let g1 = grid4_u8(&IQ3XXS_GRID, qs[8 * ib32 + 2 * l] as usize);
                let g2 = grid4_u8(&IQ3XXS_GRID, qs[8 * ib32 + 2 * l + 1] as usize);
                for j in 0..4 {
                    y.push(db * g1[j] * sign(signs, j));
                }
                for j in 0..4 {
                    y.push(db * g2[j] * sign(signs, j + 4));
                }
            }
        }
    }
    Ok(y)
}

fn dequant_iq1_s(data: &[u8], ne: usize) -> Result<Vec<f32>, String> {
    const IQ1S_DELTA: f32 = 0.125;
    let mut y = Vec::with_capacity(ne);
    for blk in data.chunks_exact(50) {
        let d = rd_f16(blk, 0);
        let qs = &blk[2..34];
        for ib in 0..QK_K / 32 {
            let qh = rd_u16(blk, 34 + 2 * ib);
            let dl = d * (2.0 * (((qh >> 12) & 7) as f32) + 1.0);
            let delta = if qh & 0x8000 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
            for l in 0..4 {
                let gidx = qs[4 * ib + l] as usize | ((((qh >> (3 * l)) & 7) as usize) << 8);
                let g = grid8_i8(&IQ1S_GRID, gidx);
                for j in 0..8 {
                    y.push(dl * (g[j] + delta));
                }
            }
        }
    }
    Ok(y)
}

/// IQ1_M (type 29): 56 bytes / 256 elems = 32B qs + 16B qh + 8B scales (4x u16).
/// Super-scale f16 `d` is packed into the top 4 bits of each u16 in `scales[0..4]`.
fn dequant_iq1_m(data: &[u8], ne: usize) -> Result<Vec<f32>, String> {
    const IQ1M_DELTA: f32 = 0.125;
    let mut y = Vec::with_capacity(ne);
    for blk in data.chunks_exact(56) {
        let qs = &blk[0..32];
        let qh = &blk[32..48];
        let sc = [
            rd_u16(blk, 48),
            rd_u16(blk, 50),
            rd_u16(blk, 52),
            rd_u16(blk, 54),
        ];
        let d_bits = (sc[0] >> 12)
            | ((sc[1] >> 8) & 0x00f0)
            | ((sc[2] >> 4) & 0x0f00)
            | (sc[3] & 0xf000);
        let d = f16_to_f32(d_bits);
        for ib in 0..QK_K / 32 {
            let s16 = sc[ib / 2];
            let sh = 6 * (ib % 2);
            let dl1 = d * (2.0 * (((s16 >> sh) & 7) as f32) + 1.0);
            let dl2 = d * (2.0 * (((s16 >> (sh + 3)) & 7) as f32) + 1.0);
            let qh0 = qh[2 * ib];
            let qh1 = qh[2 * ib + 1];
            let idxs = [
                qs[4 * ib] as usize | (((qh0 as usize) << 8) & 0x700),
                qs[4 * ib + 1] as usize | (((qh0 as usize) << 4) & 0x700),
                qs[4 * ib + 2] as usize | (((qh1 as usize) << 8) & 0x700),
                qs[4 * ib + 3] as usize | (((qh1 as usize) << 4) & 0x700),
            ];
            let deltas = [
                if qh0 & 0x08 != 0 { -IQ1M_DELTA } else { IQ1M_DELTA },
                if qh0 & 0x80 != 0 { -IQ1M_DELTA } else { IQ1M_DELTA },
                if qh1 & 0x08 != 0 { -IQ1M_DELTA } else { IQ1M_DELTA },
                if qh1 & 0x80 != 0 { -IQ1M_DELTA } else { IQ1M_DELTA },
            ];
            for l in 0..4 {
                let dl = if l < 2 { dl1 } else { dl2 };
                let g = grid8_i8(&IQ1S_GRID, idxs[l]);
                for j in 0..8 {
                    y.push(dl * (g[j] + deltas[l]));
                }
            }
        }
    }
    Ok(y)
}

#[inline]
fn grid8_i8(tab: &[u64], idx: usize) -> [f32; 8] {
    let b = tab[idx].to_le_bytes();
    [
        b[0] as i8 as f32, b[1] as i8 as f32, b[2] as i8 as f32, b[3] as i8 as f32,
        b[4] as i8 as f32, b[5] as i8 as f32, b[6] as i8 as f32, b[7] as i8 as f32,
    ]
}

fn dequant_iq4_xs(data: &[u8], ne: usize) -> Result<Vec<f32>, String> {
    let mut y = Vec::with_capacity(ne);
    for blk in data.chunks_exact(136) {
        let d = rd_f16(blk, 0);
        let scales_h = rd_u16(blk, 2);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        for ib in 0..QK_K / 32 {
            let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) as u16
                | ((((scales_h >> (2 * ib)) & 3) as u16) << 4);
            let dl = d * (ls as i32 - 32) as f32;
            for j in 0..16 {
                y.push(dl * KVALUES_IQ4NL[(qs[16 * ib + j] & 0xF) as usize] as f32);
            }
            for j in 0..16 {
                y.push(dl * KVALUES_IQ4NL[(qs[16 * ib + j] >> 4) as usize] as f32);
            }
        }
    }
    Ok(y)
}

/// IQ4_NL: 18 bytes / 32 elems — f16 scale d + 16 bytes (4-bit indices lo/hi).
/// y[j] = d * kvalues_iq4nl[qs[j] & 0xF], y[j+16] = d * kvalues_iq4nl[qs[j] >> 4]
fn dequant_iq4_nl(data: &[u8], ne: usize) -> Result<Vec<f32>, String> {
    let mut y = Vec::with_capacity(ne);
    for blk in data.chunks_exact(18) {
        let d = rd_f16(blk, 0);
        let qs = &blk[2..18];
        for j in 0..16 {
            y.push(d * KVALUES_IQ4NL[(qs[j] & 0xF) as usize] as f32);
        }
        for j in 0..16 {
            y.push(d * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32);
        }
    }
    Ok(y)
}

/// IQ3_S: 110 bytes / 256 elems.
/// Layout: d(f16,2) + qs[64] + qh[8] + signs[32] + scales[4]
/// Pairs of 32-blocks (ib32 = 0,2,4,6): db1 = d*(1+2*(sc&0xF)), db2 = d*(1+2*(sc>>4))
/// grid idx = qs[2*l+{0,1}] | ((qh[0/1] << (8-2*l / 7-2*l)) & 256)
/// y[j+{0,4}] = db * grid{j} * sign(signs[l] & kmask[j+{0,4}])
fn dequant_iq3_s(data: &[u8], ne: usize) -> Result<Vec<f32>, String> {
    let mut y = Vec::with_capacity(ne);
    for blk in data.chunks_exact(110) {
        let d = rd_f16(blk, 0);
        let qs = &blk[2..66];      // 64 bytes
        let qh = &blk[66..74];     // 8 bytes
        let signs = &blk[74..106]; // 32 bytes
        let scales = &blk[106..110]; // 4 bytes
        let mut qs_off = 0usize;
        let mut signs_off = 0usize;
        for ib32 in (0..QK_K / 32).step_by(2) {
            let sc = scales[ib32 / 2];
            let db1 = d * (1.0 + 2.0 * (sc & 0xF) as f32);
            let db2 = d * (1.0 + 2.0 * (sc >> 4) as f32);
            // First 32-block uses qh[ib32], db1
            for l in 0..4 {
                let gidx1 = qs[qs_off + 2 * l] as usize | (((qh[ib32] as usize) << (8 - 2 * l)) & 256);
                let gidx2 = qs[qs_off + 2 * l + 1] as usize | (((qh[ib32] as usize) << (7 - 2 * l)) & 256);
                let g1 = grid4_u8(&IQ3S_GRID, gidx1);
                let g2 = grid4_u8(&IQ3S_GRID, gidx2);
                let s = signs[signs_off + l];
                for j in 0..4 {
                    y.push(db1 * g1[j] * sign(s, j));
                }
                for j in 0..4 {
                    y.push(db1 * g2[j] * sign(s, j + 4));
                }
            }
            qs_off += 8;
            signs_off += 4;
            // Second 32-block uses qh[ib32+1], db2
            for l in 0..4 {
                let gidx1 = qs[qs_off + 2 * l] as usize | (((qh[ib32 + 1] as usize) << (8 - 2 * l)) & 256);
                let gidx2 = qs[qs_off + 2 * l + 1] as usize | (((qh[ib32 + 1] as usize) << (7 - 2 * l)) & 256);
                let g1 = grid4_u8(&IQ3S_GRID, gidx1);
                let g2 = grid4_u8(&IQ3S_GRID, gidx2);
                let s = signs[signs_off + l];
                for j in 0..4 {
                    y.push(db2 * g1[j] * sign(s, j));
                }
                for j in 0..4 {
                    y.push(db2 * g2[j] * sign(s, j + 4));
                }
            }
            qs_off += 8;
            signs_off += 4;
        }
    }
    Ok(y)
}

fn dequant_mxfp4(data: &[u8], ne: usize) -> Result<Vec<f32>, String> {
    let mut y = vec![0.0f32; ne];
    let mut base = 0usize;
    for blk in data.chunks_exact(17) {
        let d = e8m0_half(blk[0]);
        for j in 0..16 {
            y[base + j] = KVALUES_FP4[(blk[1 + j] & 0x0F) as usize] as f32 * d;
            y[base + j + 16] = KVALUES_FP4[(blk[1 + j] >> 4) as usize] as f32 * d;
        }
        base += 32;
    }
    Ok(y)
}

fn dequant_nvfp4(data: &[u8], ne: usize) -> Result<Vec<f32>, String> {
    let mut y = vec![0.0f32; ne];
    let mut base = 0usize;
    for blk in data.chunks_exact(36) {
        for s in 0..4 {
            let d = ue4m3(blk[s]);
            for j in 0..8 {
                let q = blk[4 + s * 8 + j];
                y[base + s * 16 + j] = KVALUES_FP4[(q & 0x0F) as usize] as f32 * d;
                y[base + s * 16 + j + 8] = KVALUES_FP4[(q >> 4) as usize] as f32 * d;
            }
        }
        base += 64;
    }
    Ok(y)
}

fn dequant_q2_0(data: &[u8], ne: usize) -> Result<Vec<f32>, String> {
    let mut y = Vec::with_capacity(ne);
    for blk in data.chunks_exact(18) {
        let d = rd_f16(blk, 0);
        for j in 0..64 {
            let q = (blk[2 + j / 4] >> ((j % 4) * 2)) & 0x03;
            y.push((q as i32 - 1) as f32 * d);
        }
    }
    Ok(y)
}

/// Dequant simple et exact. `data` = octets du tenseur (depuis data_start + offset).
/// Retourne `ne` floats. Types K/IQ/fork : voir `dequant`.
pub fn dequant_simple(ggml_type: u32, data: &[u8], ne: usize) -> Result<Vec<f32>, String> {
    let out = match ggml_type {
        0 => data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        1 => data
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        30 => data
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        8 => {
            // Q8_0 : blocs de 32 = fp16 scale + 32 x int8
            let mut v = Vec::with_capacity(ne);
            for blk in data.chunks_exact(34) {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for q in &blk[2..] {
                    v.push(d * (*q as i8) as f32);
                }
            }
            v
        }
        2 => {
            // Q4_0 : 18 o / 32 = fp16 scale + 16 o (2 quants/octet, high nibble first)
            let mut v = Vec::with_capacity(ne);
            for blk in data.chunks_exact(18) {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for q in &blk[2..] {
                    v.push(d * ((q >> 4) as i8 - 8) as f32);
                    v.push(d * ((q & 0xF) as i8 - 8) as f32);
                }
            }
            v
        }
        other => return Err(format!("dequant_simple: type {} non supporté (K/IQ/fork en M2)", other)),
    };
    if out.len() != ne {
        return Err(format!("dequant: {} elems lus pour ne={}", out.len(), ne));
    }
    Ok(out)
}

/// Parallel dequantization across block chunks for large 2D tensors (`token_embd`, `output.weight`).
pub fn dequant_par(ggml_type: u32, data: &[u8], ne: usize) -> Result<Vec<f32>, String> {
    let Some((bb, bn)) = block_layout(ggml_type) else {
        return dequant(ggml_type, data, ne);
    };
    let bb = bb as usize;
    let bn = bn as usize;
    let nblocks = ne.div_ceil(bn);
    if nblocks * bb != data.len() || nblocks < 2048 || ne != nblocks * bn {
        return dequant(ggml_type, data, ne);
    }
    let nthreads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(16);
    if nthreads <= 1 {
        return dequant(ggml_type, data, ne);
    }
    let blocks_per_thread = nblocks.div_ceil(nthreads);
    let mut out = vec![0.0f32; ne];
    let mut err: Option<String> = None;
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        let mut out_rest = out.as_mut_slice();
        let mut b0 = 0usize;
        while b0 < nblocks {
            let take = blocks_per_thread.min(nblocks - b0);
            let src_chunk = &data[b0 * bb..(b0 + take) * bb];
            let (dst_chunk, dst_next) = out_rest.split_at_mut(take * bn);
            handles.push(s.spawn(move || -> Result<(), String> {
                let v = dequant(ggml_type, src_chunk, take * bn)?;
                dst_chunk.copy_from_slice(&v);
                Ok(())
            }));
            out_rest = dst_next;
            b0 += take;
        }
        for h in handles {
            if let Err(e) = h.join().unwrap() {
                if err.is_none() {
                    err = Some(e);
                }
            }
        }
    });
    if let Some(e) = err {
        return Err(e);
    }
    Ok(out)
}
