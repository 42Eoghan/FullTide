//! Fast load-time BF16 -> FP8 E4M3FN per-row quantizer for `--fp8-dense`
//! (Inkling-2-Mini attention projections, loop controllers, and `lm_head`).

/// Max finite representable magnitude in OCP FP8 E4M3FN (`(1 + 6/8) * 2^8 = 448.0`).
pub const FP8_E4M3FN_MAX: f32 = 448.0;

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let round = ((bits >> 16) & 1).wrapping_add(0x7FFF);
    (bits.wrapping_add(round) >> 16) as u16
}

/// Exact OCP FP8 E4M3FN decode (matches `smalltide_backend_hip` & `smalltide_backend_cpu`).
#[inline]
pub fn decode_fp8_e4m3fn(b: u8) -> f32 {
    let sign = ((b as u32) & 0x80) << 24;
    let exp = ((b as u32) >> 3) & 0x0F;
    let mant = (b as u32) & 0x07;
    if exp == 0 {
        let val = (mant as f32) * (1.0 / 512.0);
        if sign != 0 { -val } else { val }
    } else if exp == 15 && mant == 7 {
        0.0
    } else {
        f32::from_bits(sign | ((exp + 120) << 23) | (mant << 20))
    }
}

/// Round-to-nearest-even conversion from `f32` to OCP FP8 E4M3FN (saturating at ±448.0, never NaN).
#[inline]
pub fn f32_to_fp8_e4m3fn(x: f32) -> u8 {
    if !x.is_finite() {
        return 0;
    }
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0x00u8 };
    let ax = x.abs();
    if ax == 0.0 {
        return sign;
    }
    if ax >= FP8_E4M3FN_MAX {
        // Max finite E4M3FN: exp=15 (0x78), mant=6 (0x06) => 0x7E (0x7F is NaN!)
        return sign | 0x7E;
    }
    // Subnormal range: < 2^-6 = 1/64 = 0.015625; step is 2^-9 = 1/512
    if ax < (1.0 / 64.0) {
        let m = (ax * 512.0).round() as u32;
        if m >= 8 {
            return sign | 0x08; // smallest normal: exp=1, mant=0
        }
        return sign | (m as u8);
    }

    let bits = ax.to_bits();
    let f32_exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let f32_mant = bits & 0x007F_FFFF;

    // FP8 E4M3FN bias = 7 => exp_field = f32_exp + 7 (guaranteed 1..=15 here)
    let mut exp_field = (f32_exp + 7) as u32;
    // Top 3 mantissa bits + round-to-nearest on remaining 20 bits
    let top3 = f32_mant >> 20;
    let rem = f32_mant & 0x000F_FFFF;
    let round_up = rem > 0x0008_0000 || (rem == 0x0008_0000 && (top3 & 1) == 1);
    let mut mant_field = top3 + if round_up { 1 } else { 0 };
    if mant_field == 8 {
        mant_field = 0;
        exp_field += 1;
    }
    if exp_field >= 15 && mant_field >= 7 {
        return sign | 0x7E; // clamp before NaN
    }
    sign | (((exp_field as u8) << 3) | (mant_field as u8))
}

/// Quantizes a row-major `[n_rows, k_cols]` BF16 matrix (raw little-endian bytes)
/// into `(fp8_weights [n_rows * k_cols], row_scales [n_rows])` where `W_approx[r, c] = decode(fp8) * scale[r]`.
pub fn quantize_bf16_bytes_to_fp8_rows(
    bf16_bytes: &[u8],
    n_rows: usize,
    k_cols: usize,
) -> (Vec<u8>, Vec<f32>) {
    assert_eq!(bf16_bytes.len(), n_rows * k_cols * 2);
    let mut fp8 = vec![0u8; n_rows * k_cols];
    let mut scales = vec![0.0f32; n_rows];

    for r in 0..n_rows {
        let row_byte_base = r * k_cols * 2;
        let mut max_abs = 0.0f32;
        for c in 0..k_cols {
            let b0 = bf16_bytes[row_byte_base + c * 2];
            let b1 = bf16_bytes[row_byte_base + c * 2 + 1];
            let v = bf16_to_f32(u16::from_le_bytes([b0, b1])).abs();
            if v > max_abs {
                max_abs = v;
            }
        }
        let scale = if max_abs > 0.0 {
            max_abs / FP8_E4M3FN_MAX
        } else {
            1.0
        };
        let inv_scale = 1.0 / scale;
        scales[r] = scale;

        let out_row = &mut fp8[r * k_cols..(r + 1) * k_cols];
        for c in 0..k_cols {
            let b0 = bf16_bytes[row_byte_base + c * 2];
            let b1 = bf16_bytes[row_byte_base + c * 2 + 1];
            let v = bf16_to_f32(u16::from_le_bytes([b0, b1]));
            out_row[c] = f32_to_fp8_e4m3fn(v * inv_scale);
        }
    }

    (fp8, scales)
}

/// Quantizes a row-major `[n_rows, k_cols]` F32 matrix into `(fp8_weights, row_scales)`
/// using parallel threads when `n_rows >= 256`.
pub fn quantize_f32_rows_to_fp8(src: &[f32], n_rows: usize, k_cols: usize) -> (Vec<u8>, Vec<f32>) {
    assert_eq!(src.len(), n_rows * k_cols);
    let mut fp8 = vec![0u8; n_rows * k_cols];
    let mut scales = vec![0.0f32; n_rows];

    let quant_chunk = |row_start: usize, fp8_slice: &mut [u8], scale_slice: &mut [f32]| {
        for (local_r, out_row) in fp8_slice.chunks_exact_mut(k_cols).enumerate() {
            let r = row_start + local_r;
            let row = &src[r * k_cols..(r + 1) * k_cols];
            let mut max_abs = 0.0f32;
            for &v in row {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            let scale = if max_abs > 0.0 {
                max_abs / FP8_E4M3FN_MAX
            } else {
                1.0
            };
            let inv_scale = 1.0 / scale;
            scale_slice[local_r] = scale;
            for (dst, &v) in out_row.iter_mut().zip(row.iter()) {
                *dst = f32_to_fp8_e4m3fn(v * inv_scale);
            }
        }
    };

    let nthreads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(16);
    if n_rows < 256 || nthreads <= 1 {
        quant_chunk(0, &mut fp8, &mut scales);
        return (fp8, scales);
    }

    let rows_per_thread = n_rows.div_ceil(nthreads);
    std::thread::scope(|s| {
        let mut fp8_rest = fp8.as_mut_slice();
        let mut scale_rest = scales.as_mut_slice();
        let mut r0 = 0usize;
        while !scale_rest.is_empty() {
            let take = rows_per_thread.min(scale_rest.len());
            let (fp8_chunk, fp8_next) = fp8_rest.split_at_mut(take * k_cols);
            let (sc_chunk, sc_next) = scale_rest.split_at_mut(take);
            s.spawn(move || quant_chunk(r0, fp8_chunk, sc_chunk));
            fp8_rest = fp8_next;
            scale_rest = sc_next;
            r0 += take;
        }
    });

    (fp8, scales)
}

/// Converts a slice of `f32` values into little-endian BF16 bytes (parallelized for large slices).
pub fn f32_slice_to_bf16_bytes(src: &[f32]) -> Vec<u8> {
    let mut out = vec![0u8; src.len() * 2];
    let nthreads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(16);
    if src.len() < (1 << 18) || nthreads <= 1 {
        for (dst, &v) in out.chunks_exact_mut(2).zip(src.iter()) {
            let b = f32_to_bf16(v).to_le_bytes();
            dst[0] = b[0];
            dst[1] = b[1];
        }
        return out;
    }

    let elems_per_thread = src.len().div_ceil(nthreads);
    std::thread::scope(|s| {
        let mut out_rest = out.as_mut_slice();
        let mut off = 0usize;
        while off < src.len() {
            let take = elems_per_thread.min(src.len() - off);
            let src_chunk = &src[off..off + take];
            let (dst_chunk, dst_next) = out_rest.split_at_mut(take * 2);
            s.spawn(move || {
                for (dst, &v) in dst_chunk.chunks_exact_mut(2).zip(src_chunk.iter()) {
                    let b = f32_to_bf16(v).to_le_bytes();
                    dst[0] = b[0];
                    dst[1] = b[1];
                }
            });
            out_rest = dst_next;
            off += take;
        }
    });

    out
}

/// Repacks row-major FP8 `[n_rows, k_cols]` (`n_rows % 16 == 0`, `k_cols % 32 == 0`) into
/// `FP8_SWZ16x32` order for RDNA 4 Wave32 coalesced loads and WMMA:
///   for nt in 0..n_rows/16, kt in 0..k_cols/32, l in 0..32:
///     W_swz[(nt * k_tiles + kt) * 512 + l * 16 .. +16] = W[nt*16 + (l&15), kt*32 + (l>>4)*16 .. +16].
pub fn swizzle_fp8_16x32(src: &[u8], n_rows: usize, k_cols: usize) -> Vec<u8> {
    assert_eq!(n_rows % 16, 0, "swizzle_fp8_16x32: n_rows ({n_rows}) must be multiple of 16");
    assert_eq!(k_cols % 32, 0, "swizzle_fp8_16x32: k_cols ({k_cols}) must be multiple of 32");
    assert_eq!(src.len(), n_rows * k_cols);

    let n_tiles = n_rows / 16;
    let k_tiles = k_cols / 32;
    let tile_bytes = k_tiles * 512;
    let mut dst = vec![0u8; src.len()];

    let pack_chunk = |nt_start: usize, dst_slice: &mut [u8]| {
        for (local_nt, out_nt) in dst_slice.chunks_exact_mut(tile_bytes).enumerate() {
            let r_base = (nt_start + local_nt) * 16;
            for (kt, out_kt) in out_nt.chunks_exact_mut(512).enumerate() {
                let c_base = kt * 32;
                for l in 0..32 {
                    let row = r_base + (l & 15);
                    let col0 = c_base + ((l >> 4) << 4);
                    let s_off = row * k_cols + col0;
                    let d_off = l * 16;
                    out_kt[d_off..d_off + 16].copy_from_slice(&src[s_off..s_off + 16]);
                }
            }
        }
    };

    let nthreads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(16);
    if n_tiles < 16 || src.len() < (1 << 20) || nthreads <= 1 {
        pack_chunk(0, &mut dst);
        return dst;
    }

    let tiles_per_thread = n_tiles.div_ceil(nthreads);
    std::thread::scope(|s| {
        let mut rest = dst.as_mut_slice();
        let mut nt0 = 0usize;
        while nt0 < n_tiles {
            let take = tiles_per_thread.min(n_tiles - nt0);
            let (chunk, next) = rest.split_at_mut(take * tile_bytes);
            s.spawn(move || pack_chunk(nt0, chunk));
            rest = next;
            nt0 += take;
        }
    });

    dst
}

/// Inverse of `swizzle_fp8_16x32` (for tests and roundtrip verification).
pub fn unswizzle_fp8_16x32(src: &[u8], n_rows: usize, k_cols: usize) -> Vec<u8> {
    assert_eq!(n_rows % 16, 0);
    assert_eq!(k_cols % 32, 0);
    assert_eq!(src.len(), n_rows * k_cols);

    let n_tiles = n_rows / 16;
    let k_tiles = k_cols / 32;
    let mut dst = vec![0u8; src.len()];
    for nt in 0..n_tiles {
        let r_base = nt * 16;
        for kt in 0..k_tiles {
            let c_base = kt * 32;
            let t_off = (nt * k_tiles + kt) * 512;
            for l in 0..32 {
                let row = r_base + (l & 15);
                let col0 = c_base + ((l >> 4) << 4);
                let d_off = row * k_cols + col0;
                let s_off = t_off + l * 16;
                dst[d_off..d_off + 16].copy_from_slice(&src[s_off..s_off + 16]);
            }
        }
    }
    dst
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fp8_e4m3fn_roundtrip_and_no_nan() {
        for &val in &[0.0f32, -0.0, 0.002, 0.125, 1.0, -1.5, 12.5, 240.0, 448.0, 999.0, -999.0] {
            let q = f32_to_fp8_e4m3fn(val);
            assert_ne!(q & 0x7F, 0x7F, "Must never produce NaN encoding");
            let d = decode_fp8_e4m3fn(q);
            let clamped = val.clamp(-FP8_E4M3FN_MAX, FP8_E4M3FN_MAX);
            let tol = (clamped.abs() * 0.07).max(0.002);
            assert!((d - clamped).abs() <= tol, "val={val} q=0x{q:02x} d={d}");
        }
    }

    #[test]
    fn test_bf16_matrix_to_fp8_rows() {
        let n_rows = 4;
        let k_cols = 64;
        let mut src = Vec::with_capacity(n_rows * k_cols);
        let mut bf16_bytes = Vec::with_capacity(n_rows * k_cols * 2);
        for r in 0..n_rows {
            for c in 0..k_cols {
                let v = ((r * 17 + c) as f32 * 0.13).sin() * ((r + 1) as f32 * 0.5);
                let b = f32_to_bf16(v);
                src.push(bf16_to_f32(b));
                bf16_bytes.extend_from_slice(&b.to_le_bytes());
            }
        }
        let (fp8, scales) = quantize_bf16_bytes_to_fp8_rows(&bf16_bytes, n_rows, k_cols);
        for r in 0..n_rows {
            for c in 0..k_cols {
                let orig = src[r * k_cols + c];
                let rec = decode_fp8_e4m3fn(fp8[r * k_cols + c]) * scales[r];
                let tol = (orig.abs() * 0.075).max(scales[r] * 0.01);
                assert!((orig - rec).abs() <= tol, "r={r} c={c} orig={orig} rec={rec}");
            }
        }
    }

    #[test]
    fn test_swizzle_fp8_16x32_roundtrip_and_coords() {
        for &(n_rows, k_cols) in &[(16usize, 32usize), (32usize, 96usize), (64usize, 2304usize)] {
            let src: Vec<u8> = (0..(n_rows * k_cols))
                .map(|i| ((i * 131 + i / 37 + 7) & 0xFF) as u8)
                .collect();
            let swz = swizzle_fp8_16x32(&src, n_rows, k_cols);
            assert_eq!(swz.len(), src.len());

            // Verify exact Wave32 coordinate bijection on sample tiles
            let k_tiles = k_cols / 32;
            for nt in [0usize, n_rows / 16 - 1] {
                for kt in [0usize, k_tiles - 1] {
                    for l in 0..32 {
                        let row = nt * 16 + (l & 15);
                        let col0 = kt * 32 + ((l >> 4) << 4);
                        let swz_off = (nt * k_tiles + kt) * 512 + l * 16;
                        let flat_off = row * k_cols + col0;
                        assert_eq!(&swz[swz_off..swz_off + 16], &src[flat_off..flat_off + 16]);
                    }
                }
            }

            let rt = unswizzle_fp8_16x32(&swz, n_rows, k_cols);
            assert_eq!(rt, src);
        }
    }
}
