// GGUF UD-Q2_K_XL MoE Kernels for RDNA 4 (gfx1200, Wave32, 0 VGPR spill)
// Covers all 7 MoE quantization formats in Inkling-2-Mini-UD-Q2_K_XL.gguf:
//   w13 (stacked [gate (0..inter), up (inter..2*inter)], k=2304):
//     19 = IQ1_S (50 B / 256), 16 = IQ2_XXS (66 B / 256), 17 = IQ2_XS (74 B / 256), 22 = IQ2_S (82 B / 256)
//   w2  (k=1152):
//     39 = MXFP4 (17 B / 32), 40 = NVFP4 (36 B / 64), 42 = Q2_0 (18 B / 64)

#include "gguf_iq_tables.hip"

__device__ __forceinline__ uint16_t gguf_ld_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

__device__ __forceinline__ uint32_t gguf_ld_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0])
        | (static_cast<uint32_t>(p[1]) << 8)
        | (static_cast<uint32_t>(p[2]) << 16)
        | (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ float gguf_f16_to_f32(uint16_t bits) {
    _Float16 h;
    __builtin_memcpy(&h, &bits, 2);
    return static_cast<float>(h);
}

__device__ __forceinline__ float gguf_e8m0_half(uint32_t e) {
    if (e < 2u) return __uint_as_float(0x00200000u << e);
    if (e == 255u) return 0.0f;
    return __uint_as_float((e - 1u) << 23);
}

__device__ __forceinline__ float gguf_ue4m3_half(uint32_t x) {
    if (x == 0u || x == 0x7Fu) return 0.0f;
    uint32_t exp = (x >> 3) & 0xFu;
    uint32_t man = x & 7u;
    if (exp == 0u) return static_cast<float>(man) * (1.0f / 1024.0f);
    return __uint_as_float(((exp + 119u) << 23) | (man << 20));
}

__device__ __forceinline__ float gguf_q50_val(uint32_t nib, uint32_t qh_bit) {
    return static_cast<float>(static_cast<int32_t>(nib | ((qh_bit & 1u) << 4)) - 16);
}

// Dot 8 unsigned grid bytes with signs against x[0..7] (two float4s)
__device__ __forceinline__ float gguf_dot8_u8_signed(uint64_t g, uint32_t signs, float4 x0, float4 x1) {
    uint32_t glo = static_cast<uint32_t>(g);
    uint32_t ghi = static_cast<uint32_t>(g >> 32);
    float s = 0.0f;
    s = fmaf(static_cast<float>(glo & 0xFFu),         (signs & 1u)   ? -x0.x : x0.x, s);
    s = fmaf(static_cast<float>((glo >> 8) & 0xFFu),  (signs & 2u)   ? -x0.y : x0.y, s);
    s = fmaf(static_cast<float>((glo >> 16) & 0xFFu), (signs & 4u)   ? -x0.z : x0.z, s);
    s = fmaf(static_cast<float>((glo >> 24) & 0xFFu), (signs & 8u)   ? -x0.w : x0.w, s);
    s = fmaf(static_cast<float>(ghi & 0xFFu),         (signs & 16u)  ? -x1.x : x1.x, s);
    s = fmaf(static_cast<float>((ghi >> 8) & 0xFFu),  (signs & 32u)  ? -x1.y : x1.y, s);
    s = fmaf(static_cast<float>((ghi >> 16) & 0xFFu), (signs & 64u)  ? -x1.z : x1.z, s);
    s = fmaf(static_cast<float>((ghi >> 24) & 0xFFu), (signs & 128u) ? -x1.w : x1.w, s);
    return s;
}

// Dot 8 signed int8 grid bytes + delta against x[0..7] (two float4s)
__device__ __forceinline__ float gguf_dot8_i8_delta(uint64_t g, float delta, float4 x0, float4 x1) {
    uint32_t glo = static_cast<uint32_t>(g);
    uint32_t ghi = static_cast<uint32_t>(g >> 32);
    float s = 0.0f;
    s = fmaf(static_cast<float>(static_cast<int8_t>(glo & 0xFFu)) + delta,         x0.x, s);
    s = fmaf(static_cast<float>(static_cast<int8_t>((glo >> 8) & 0xFFu)) + delta,  x0.y, s);
    s = fmaf(static_cast<float>(static_cast<int8_t>((glo >> 16) & 0xFFu)) + delta, x0.z, s);
    s = fmaf(static_cast<float>(static_cast<int8_t>((glo >> 24) & 0xFFu)) + delta, x0.w, s);
    s = fmaf(static_cast<float>(static_cast<int8_t>(ghi & 0xFFu)) + delta,         x1.x, s);
    s = fmaf(static_cast<float>(static_cast<int8_t>((ghi >> 8) & 0xFFu)) + delta,  x1.y, s);
    s = fmaf(static_cast<float>(static_cast<int8_t>((ghi >> 16) & 0xFFu)) + delta, x1.z, s);
    s = fmaf(static_cast<float>(static_cast<int8_t>((ghi >> 24) & 0xFFu)) + delta, x1.w, s);
    return s;
}

// 4-element dot for u32 grid entries (IQ3_XXS / IQ3_S): 4 bytes + 4-bit sign mask
__device__ __forceinline__ float gguf_dot4_u8_signed(uint32_t g, uint32_t s4, float4 x) {
    float s = static_cast<float>(g & 0xFFu) * __uint_as_float(__float_as_uint(x.x) ^ ((s4 & 1u) << 31));
    s = fmaf(static_cast<float>((g >> 8) & 0xFFu),  __uint_as_float(__float_as_uint(x.y) ^ ((s4 & 2u) << 30)), s);
    s = fmaf(static_cast<float>((g >> 16) & 0xFFu), __uint_as_float(__float_as_uint(x.z) ^ ((s4 & 4u) << 29)), s);
    s = fmaf(static_cast<float>((g >> 24) & 0xFFu), __uint_as_float(__float_as_uint(x.w) ^ ((s4 & 8u) << 28)), s);
    return s;
}

// 4-way dot4 for u32 grids (T=2..8 grouped fallback)
__device__ __forceinline__ void gguf_dot4_u8_signed_dot4(uint32_t g, uint32_t s4,
    const float4* xv0, const float4* xv1, const float4* xv2, const float4* xv3,
    uint32_t idx, float& s0, float& s1, float& s2, float& s3) {
    float4 t0 = xv0[idx], t1 = xv1[idx], t2 = xv2[idx], t3 = xv3[idx];
    s0 = fmaf(static_cast<float>(g & 0xFFu),         __uint_as_float(__float_as_uint(t0.x) ^ ((s4 & 1u) << 31)), s0);
    s1 = fmaf(static_cast<float>(g & 0xFFu),         __uint_as_float(__float_as_uint(t1.x) ^ ((s4 & 1u) << 31)), s1);
    s2 = fmaf(static_cast<float>(g & 0xFFu),         __uint_as_float(__float_as_uint(t2.x) ^ ((s4 & 1u) << 31)), s2);
    s3 = fmaf(static_cast<float>(g & 0xFFu),         __uint_as_float(__float_as_uint(t3.x) ^ ((s4 & 1u) << 31)), s3);
    s0 = fmaf(static_cast<float>((g >> 8) & 0xFFu),  __uint_as_float(__float_as_uint(t0.y) ^ ((s4 & 2u) << 30)), s0);
    s1 = fmaf(static_cast<float>((g >> 8) & 0xFFu),  __uint_as_float(__float_as_uint(t1.y) ^ ((s4 & 2u) << 30)), s1);
    s2 = fmaf(static_cast<float>((g >> 8) & 0xFFu),  __uint_as_float(__float_as_uint(t2.y) ^ ((s4 & 2u) << 30)), s2);
    s3 = fmaf(static_cast<float>((g >> 8) & 0xFFu),  __uint_as_float(__float_as_uint(t3.y) ^ ((s4 & 2u) << 30)), s3);
    s0 = fmaf(static_cast<float>((g >> 16) & 0xFFu), __uint_as_float(__float_as_uint(t0.z) ^ ((s4 & 4u) << 29)), s0);
    s1 = fmaf(static_cast<float>((g >> 16) & 0xFFu), __uint_as_float(__float_as_uint(t1.z) ^ ((s4 & 4u) << 29)), s1);
    s2 = fmaf(static_cast<float>((g >> 16) & 0xFFu), __uint_as_float(__float_as_uint(t2.z) ^ ((s4 & 4u) << 29)), s2);
    s3 = fmaf(static_cast<float>((g >> 16) & 0xFFu), __uint_as_float(__float_as_uint(t3.z) ^ ((s4 & 4u) << 29)), s3);
    s0 = fmaf(static_cast<float>((g >> 24) & 0xFFu), __uint_as_float(__float_as_uint(t0.w) ^ ((s4 & 8u) << 28)), s0);
    s1 = fmaf(static_cast<float>((g >> 24) & 0xFFu), __uint_as_float(__float_as_uint(t1.w) ^ ((s4 & 8u) << 28)), s1);
    s2 = fmaf(static_cast<float>((g >> 24) & 0xFFu), __uint_as_float(__float_as_uint(t2.w) ^ ((s4 & 8u) << 28)), s2);
    s3 = fmaf(static_cast<float>((g >> 24) & 0xFFu), __uint_as_float(__float_as_uint(t3.w) ^ ((s4 & 8u) << 28)), s3);
}

// Row dot for w13 GGUF types (k_cols multiple of 256): 1 lane per 32-elem sub-block
__device__ __forceinline__ float gguf_w13_row_dot(
    uint32_t ggml_type,
    const uint8_t* __restrict__ row_ptr,
    const float* __restrict__ x,
    uint32_t k_cols,
    uint32_t lane
) {
    uint32_t n32 = k_cols >> 5;
    const float4* xv = reinterpret_cast<const float4*>(x);
    float acc = 0.0f;

    if (ggml_type == 19u) {
        // IQ1_S: 50 bytes / 256
        for (uint32_t s32 = lane; s32 < n32; s32 += 32u) {
            uint32_t blk_idx = s32 >> 3;
            uint32_t ib = s32 & 7u;
            const uint8_t* blk = row_ptr + static_cast<size_t>(blk_idx) * 50u;
            float d = gguf_f16_to_f32(gguf_ld_u16(blk));
            uint16_t qh = gguf_ld_u16(blk + 34u + 2u * ib);
            float dl = d * static_cast<float>(2u * ((qh >> 12) & 7u) + 1u);
            float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
            uint32_t xbase = s32 << 3;
            float sub = 0.0f;
            #pragma unroll
            for (uint32_t l = 0u; l < 4u; ++l) {
                uint32_t gidx = static_cast<uint32_t>(blk[2u + 4u * ib + l])
                    | (((static_cast<uint32_t>(qh) >> (3u * l)) & 7u) << 8);
                uint64_t g = GGUF_IQ1S_GRID[gidx];
                sub += gguf_dot8_i8_delta(g, delta, xv[xbase + 2u * l], xv[xbase + 2u * l + 1u]);
            }
            acc = fmaf(sub, dl, acc);
        }
    } else if (ggml_type == 29u) {
        // IQ1_M: 56 bytes / 256 (32B qs + 16B qh + 8B scales)
        for (uint32_t s32 = lane; s32 < n32; s32 += 32u) {
            uint32_t blk_idx = s32 >> 3;
            uint32_t ib = s32 & 7u;
            const uint8_t* blk = row_ptr + static_cast<size_t>(blk_idx) * 56u;
            uint16_t sc0 = gguf_ld_u16(blk + 48u);
            uint16_t sc1 = gguf_ld_u16(blk + 50u);
            uint16_t sc2 = gguf_ld_u16(blk + 52u);
            uint16_t sc3 = gguf_ld_u16(blk + 54u);
            uint16_t d_bits = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
            float d = gguf_f16_to_f32(d_bits);
            uint16_t s16 = gguf_ld_u16(blk + 48u + 2u * (ib >> 1));
            uint32_t sh = 6u * (ib & 1u);
            float dl1 = d * static_cast<float>(2u * ((s16 >> sh) & 7u) + 1u);
            float dl2 = d * static_cast<float>(2u * ((s16 >> (sh + 3u)) & 7u) + 1u);
            uint32_t qh0 = blk[32u + 2u * ib];
            uint32_t qh1 = blk[32u + 2u * ib + 1u];
            uint32_t xbase = s32 << 3;
            float sub1 = gguf_dot8_i8_delta(GGUF_IQ1S_GRID[static_cast<uint32_t>(blk[4u * ib + 0u]) | ((qh0 << 8) & 0x700u)], (qh0 & 0x08u) ? -0.125f : 0.125f, xv[xbase + 0u], xv[xbase + 1u]);
            sub1      += gguf_dot8_i8_delta(GGUF_IQ1S_GRID[static_cast<uint32_t>(blk[4u * ib + 1u]) | ((qh0 << 4) & 0x700u)], (qh0 & 0x80u) ? -0.125f : 0.125f, xv[xbase + 2u], xv[xbase + 3u]);
            float sub2 = gguf_dot8_i8_delta(GGUF_IQ1S_GRID[static_cast<uint32_t>(blk[4u * ib + 2u]) | ((qh1 << 8) & 0x700u)], (qh1 & 0x08u) ? -0.125f : 0.125f, xv[xbase + 4u], xv[xbase + 5u]);
            sub2      += gguf_dot8_i8_delta(GGUF_IQ1S_GRID[static_cast<uint32_t>(blk[4u * ib + 3u]) | ((qh1 << 4) & 0x700u)], (qh1 & 0x80u) ? -0.125f : 0.125f, xv[xbase + 6u], xv[xbase + 7u]);
            acc = fmaf(sub1, dl1, acc);
            acc = fmaf(sub2, dl2, acc);
        }
    } else if (ggml_type == 16u) {
        // IQ2_XXS: 66 bytes / 256
        for (uint32_t s32 = lane; s32 < n32; s32 += 32u) {
            uint32_t blk_idx = s32 >> 3;
            uint32_t ib = s32 & 7u;
            const uint8_t* blk = row_ptr + static_cast<size_t>(blk_idx) * 66u;
            float d = gguf_f16_to_f32(gguf_ld_u16(blk));
            uint32_t aux0 = gguf_ld_u32(blk + 2u + 8u * ib);
            uint32_t aux1 = gguf_ld_u32(blk + 6u + 8u * ib);
            float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
            uint32_t xbase = s32 << 3;
            float sub = 0.0f;
            #pragma unroll
            for (uint32_t l = 0u; l < 4u; ++l) {
                uint32_t gidx = (aux0 >> (8u * l)) & 0xFFu;
                uint32_t signs = GGUF_KSIGNS_IQ2XS[(aux1 >> (7u * l)) & 127u];
                uint64_t g = GGUF_IQ2XXS_GRID[gidx];
                sub += gguf_dot8_u8_signed(g, signs, xv[xbase + 2u * l], xv[xbase + 2u * l + 1u]);
            }
            acc = fmaf(sub, db, acc);
        }
    } else if (ggml_type == 17u) {
        // IQ2_XS: 74 bytes / 256
        for (uint32_t s32 = lane; s32 < n32; s32 += 32u) {
            uint32_t blk_idx = s32 >> 3;
            uint32_t ib = s32 & 7u;
            const uint8_t* blk = row_ptr + static_cast<size_t>(blk_idx) * 74u;
            float d = gguf_f16_to_f32(gguf_ld_u16(blk));
            uint8_t sc = blk[66u + ib];
            float db0 = d * (0.5f + static_cast<float>(sc & 0xFu)) * 0.25f;
            float db1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
            uint32_t xbase = s32 << 3;
            #pragma unroll
            for (uint32_t l = 0u; l < 4u; ++l) {
                uint16_t q = gguf_ld_u16(blk + 2u + 2u * (4u * ib + l));
                uint32_t gidx = q & 511u;
                uint32_t signs = GGUF_KSIGNS_IQ2XS[q >> 9];
                uint64_t g = GGUF_IQ2XS_GRID[gidx];
                float sub = gguf_dot8_u8_signed(g, signs, xv[xbase + 2u * l], xv[xbase + 2u * l + 1u]);
                acc = fmaf(sub, (l < 2u) ? db0 : db1, acc);
            }
        }
    } else if (ggml_type == 18u) {
        // IQ3_XXS: 98 bytes / 256
        for (uint32_t s32 = lane; s32 < n32; s32 += 32u) {
            uint32_t blk_idx = s32 >> 3;
            uint32_t ib = s32 & 7u;
            const uint8_t* blk = row_ptr + static_cast<size_t>(blk_idx) * 98u;
            float d = gguf_f16_to_f32(gguf_ld_u16(blk));
            uint32_t aux = gguf_ld_u32(blk + 66u + 4u * ib);
            float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            uint32_t xbase = s32 << 3;
            float sub = 0.0f;
            #pragma unroll
            for (uint32_t l = 0u; l < 4u; ++l) {
                uint32_t signs = GGUF_KSIGNS_IQ2XS[(aux >> (7u * l)) & 127u];
                uint32_t g1 = GGUF_IQ3XXS_GRID[blk[2u + 8u * ib + 2u * l]];
                uint32_t g2 = GGUF_IQ3XXS_GRID[blk[2u + 8u * ib + 2u * l + 1u]];
                sub += gguf_dot4_u8_signed(g1, signs & 0xFu, xv[xbase + 2u * l]);
                sub += gguf_dot4_u8_signed(g2, (signs >> 4) & 0xFu, xv[xbase + 2u * l + 1u]);
            }
            acc = fmaf(sub, db, acc);
        }
    } else if (ggml_type == 21u) {
        // IQ3_S: 110 bytes / 256
        for (uint32_t s32 = lane; s32 < n32; s32 += 32u) {
            uint32_t blk_idx = s32 >> 3;
            const uint8_t* blk = row_ptr + static_cast<size_t>(blk_idx) * 110u;
            float d = gguf_f16_to_f32(gguf_ld_u16(blk));
            uint32_t ib32 = s32 & 7u;            // 32-block index (0..7)
            uint32_t is_second = ib32 & 1u;      // odd = second half of pair
            uint32_t pair_idx = ib32 >> 1;       // pair index (0..3)
            uint8_t sc = blk[106u + pair_idx];
            float db = is_second ? d * (1.0f + 2.0f * static_cast<float>(sc >> 4))
                                 : d * (1.0f + 2.0f * static_cast<float>(sc & 0xFu));
            uint32_t qs_off = pair_idx * 16u + (is_second ? 8u : 0u);
            uint32_t qh_idx = pair_idx * 2u + (is_second ? 1u : 0u);
            uint32_t signs_off = pair_idx * 8u + (is_second ? 4u : 0u);
            uint32_t xbase = s32 << 3;
            float sub = 0.0f;
            #pragma unroll
            for (uint32_t l = 0u; l < 4u; ++l) {
                uint32_t gidx1 = static_cast<uint32_t>(blk[2u + qs_off + 2u * l])
                    | (((static_cast<uint32_t>(blk[66u + qh_idx]) << (8u - 2u * l)) & 256u));
                uint32_t gidx2 = static_cast<uint32_t>(blk[2u + qs_off + 2u * l + 1u])
                    | (((static_cast<uint32_t>(blk[66u + qh_idx]) << (7u - 2u * l)) & 256u));
                uint32_t g1 = GGUF_IQ3S_GRID[gidx1];
                uint32_t g2 = GGUF_IQ3S_GRID[gidx2];
                uint8_t s = blk[74u + signs_off + l];
                sub += gguf_dot4_u8_signed(g1, s & 0xFu, xv[xbase + 2u * l]);
                sub += gguf_dot4_u8_signed(g2, (s >> 4) & 0xFu, xv[xbase + 2u * l + 1u]);
            }
            acc = fmaf(sub, db, acc);
        }
    } else {
        // IQ2_S (22): 82 bytes / 256
        for (uint32_t s32 = lane; s32 < n32; s32 += 32u) {
            uint32_t blk_idx = s32 >> 3;
            uint32_t ib = s32 & 7u;
            const uint8_t* blk = row_ptr + static_cast<size_t>(blk_idx) * 82u;
            float d = gguf_f16_to_f32(gguf_ld_u16(blk));
            uint8_t qh_b = blk[66u + ib];
            uint8_t sc = blk[74u + ib];
            float db0 = d * (0.5f + static_cast<float>(sc & 0xFu)) * 0.25f;
            float db1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
            uint32_t xbase = s32 << 3;
            #pragma unroll
            for (uint32_t l = 0u; l < 4u; ++l) {
                uint32_t gidx = static_cast<uint32_t>(blk[2u + 4u * ib + l])
                    | (((static_cast<uint32_t>(qh_b) >> (2u * l)) & 3u) << 8);
                uint32_t signs = blk[34u + 4u * ib + l];
                uint64_t g = GGUF_IQ2S_GRID[gidx];
                float sub = gguf_dot8_u8_signed(g, signs, xv[xbase + 2u * l], xv[xbase + 2u * l + 1u]);
                acc = fmaf(sub, (l < 2u) ? db0 : db1, acc);
            }
        }
    }
    return wave32_sum(acc);
}

// Row dot for w2 GGUF types (k_cols=1152, multiple of 64): MXFP4 (39), NVFP4 (40), Q2_0 (42)
__device__ __forceinline__ float gguf_w2_row_dot(
    uint32_t ggml_type,
    const uint8_t* __restrict__ row_ptr,
    const float* __restrict__ x,
    uint32_t k_cols,
    uint32_t lane
) {
    const float4* xv = reinterpret_cast<const float4*>(x);
    float acc = 0.0f;

    if (ggml_type == 39u) {
        // MXFP4: 17 bytes / 32
        uint32_t n32 = k_cols >> 5;
        for (uint32_t b = lane; b < n32; b += 32u) {
            const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 17u;
            float d = gguf_e8m0_half(blk[0]);
            uint32_t xbase = b << 3;
            float sub = 0.0f;
            #pragma unroll
            for (uint32_t j4 = 0u; j4 < 4u; ++j4) {
                uint32_t q4 = gguf_ld_u32(blk + 1u + j4 * 4u);
                float4 xlo = xv[xbase + j4];
                float4 xhi = xv[xbase + 4u + j4];
                sub = fmaf(fp4x2(q4 & 0xFu),         xlo.x, sub);
                sub = fmaf(fp4x2((q4 >> 4) & 0xFu),  xhi.x, sub);
                sub = fmaf(fp4x2((q4 >> 8) & 0xFu),  xlo.y, sub);
                sub = fmaf(fp4x2((q4 >> 12) & 0xFu), xhi.y, sub);
                sub = fmaf(fp4x2((q4 >> 16) & 0xFu), xlo.z, sub);
                sub = fmaf(fp4x2((q4 >> 20) & 0xFu), xhi.z, sub);
                sub = fmaf(fp4x2((q4 >> 24) & 0xFu), xlo.w, sub);
                sub = fmaf(fp4x2((q4 >> 28) & 0xFu), xhi.w, sub);
            }
            acc = fmaf(sub, d, acc);
        }
    } else if (ggml_type == 40u) {
        // NVFP4 (Unsloth fork): 36 bytes / 64 = 4 sub-blocks of 16
        uint32_t n16 = k_cols >> 4;
        for (uint32_t s16 = lane; s16 < n16; s16 += 32u) {
            uint32_t blk_idx = s16 >> 2;
            uint32_t sub_idx = s16 & 3u;
            const uint8_t* blk = row_ptr + static_cast<size_t>(blk_idx) * 36u;
            float d = gguf_ue4m3_half(blk[sub_idx]);
            const uint8_t* qs = blk + 4u + sub_idx * 8u;
            uint32_t q0 = gguf_ld_u32(qs);
            uint32_t q1 = gguf_ld_u32(qs + 4u);
            uint32_t xbase = s16 << 2;
            float4 xlo0 = xv[xbase + 0u], xlo1 = xv[xbase + 1u];
            float4 xhi0 = xv[xbase + 2u], xhi1 = xv[xbase + 3u];
            float sub = 0.0f;
            sub = fmaf(fp4x2(q0 & 0xFu),         xlo0.x, sub);
            sub = fmaf(fp4x2((q0 >> 4) & 0xFu),  xhi0.x, sub);
            sub = fmaf(fp4x2((q0 >> 8) & 0xFu),  xlo0.y, sub);
            sub = fmaf(fp4x2((q0 >> 12) & 0xFu), xhi0.y, sub);
            sub = fmaf(fp4x2((q0 >> 16) & 0xFu), xlo0.z, sub);
            sub = fmaf(fp4x2((q0 >> 20) & 0xFu), xhi0.z, sub);
            sub = fmaf(fp4x2((q0 >> 24) & 0xFu), xlo0.w, sub);
            sub = fmaf(fp4x2((q0 >> 28) & 0xFu), xhi0.w, sub);
            sub = fmaf(fp4x2(q1 & 0xFu),         xlo1.x, sub);
            sub = fmaf(fp4x2((q1 >> 4) & 0xFu),  xhi1.x, sub);
            sub = fmaf(fp4x2((q1 >> 8) & 0xFu),  xlo1.y, sub);
            sub = fmaf(fp4x2((q1 >> 12) & 0xFu), xhi1.y, sub);
            sub = fmaf(fp4x2((q1 >> 16) & 0xFu), xlo1.z, sub);
            sub = fmaf(fp4x2((q1 >> 20) & 0xFu), xhi1.z, sub);
            sub = fmaf(fp4x2((q1 >> 24) & 0xFu), xlo1.w, sub);
            sub = fmaf(fp4x2((q1 >> 28) & 0xFu), xhi1.w, sub);
            acc = fmaf(sub, d, acc);
        }
    } else if (ggml_type == 20u) {
        // IQ4_NL: 18 bytes / 32, 1 lane per 32-elem block
        // y[j] = d * kv[qs[j] & 0xF], y[j+16] = d * kv[qs[j] >> 4]
        // Byte bb of qw (bits 8*bb) -> element j=w*4+bb: lo nibble -> xv[xbase+w].comp[bb], hi -> xv[xbase+4+w].comp[bb]
        uint32_t n32 = k_cols >> 5;
        for (uint32_t b = lane; b < n32; b += 32u) {
            const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 18u;
            float d = gguf_f16_to_f32(gguf_ld_u16(blk));
            const uint8_t* qs = blk + 2u;
            uint32_t xbase = b << 3;
            float sub = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                uint32_t qw = gguf_ld_u32(qs + w * 4u);
                float4 xlo = xv[xbase + w];
                float4 xhi = xv[xbase + 4u + w];
                sub = fmaf(static_cast<float>(GGUF_KVALUES_IQ4NL[(qw >> 0) & 0xFu]),  xlo.x, sub);
                sub = fmaf(static_cast<float>(GGUF_KVALUES_IQ4NL[(qw >> 4) & 0xFu]),  xhi.x, sub);
                sub = fmaf(static_cast<float>(GGUF_KVALUES_IQ4NL[(qw >> 8) & 0xFu]),  xlo.y, sub);
                sub = fmaf(static_cast<float>(GGUF_KVALUES_IQ4NL[(qw >> 12) & 0xFu]), xhi.y, sub);
                sub = fmaf(static_cast<float>(GGUF_KVALUES_IQ4NL[(qw >> 16) & 0xFu]), xlo.z, sub);
                sub = fmaf(static_cast<float>(GGUF_KVALUES_IQ4NL[(qw >> 20) & 0xFu]), xhi.z, sub);
                sub = fmaf(static_cast<float>(GGUF_KVALUES_IQ4NL[(qw >> 24) & 0xFu]), xlo.w, sub);
                sub = fmaf(static_cast<float>(GGUF_KVALUES_IQ4NL[(qw >> 28) & 0xFu]), xhi.w, sub);
            }
            acc = fmaf(sub, d, acc);
        }
    } else if (ggml_type == 6u) {
        // Q5_0: 22 bytes / 32 (f16 d + u32 qh + 16B qs), 1 lane per 32-elem block
        uint32_t n32 = k_cols >> 5;
        for (uint32_t b = lane; b < n32; b += 32u) {
            const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 22u;
            float d = gguf_f16_to_f32(gguf_ld_u16(blk));
            uint32_t qh = gguf_ld_u32(blk + 2u);
            const uint8_t* qs = blk + 6u;
            uint32_t xbase = b << 3;
            float sub = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                uint32_t qw = gguf_ld_u32(qs + w * 4u);
                uint32_t qh_lo = qh >> (w * 4u);
                uint32_t qh_hi = qh >> (16u + w * 4u);
                float4 xlo = xv[xbase + w];
                float4 xhi = xv[xbase + 4u + w];
                sub = fmaf(gguf_q50_val((qw >> 0) & 0xFu,  qh_lo),      xlo.x, sub);
                sub = fmaf(gguf_q50_val((qw >> 4) & 0xFu,  qh_hi),      xhi.x, sub);
                sub = fmaf(gguf_q50_val((qw >> 8) & 0xFu,  qh_lo >> 1), xlo.y, sub);
                sub = fmaf(gguf_q50_val((qw >> 12) & 0xFu, qh_hi >> 1), xhi.y, sub);
                sub = fmaf(gguf_q50_val((qw >> 16) & 0xFu, qh_lo >> 2), xlo.z, sub);
                sub = fmaf(gguf_q50_val((qw >> 20) & 0xFu, qh_hi >> 2), xhi.z, sub);
                sub = fmaf(gguf_q50_val((qw >> 24) & 0xFu, qh_lo >> 3), xlo.w, sub);
                sub = fmaf(gguf_q50_val((qw >> 28) & 0xFu, qh_hi >> 3), xhi.w, sub);
            }
            acc = fmaf(sub, d, acc);
        }
    } else {
        // Q2_0 (42, Unsloth fork): 18 bytes / 64, 1 lane per 32-elem half-block
        uint32_t n32 = k_cols >> 5;
        for (uint32_t h32 = lane; h32 < n32; h32 += 32u) {
            uint32_t blk_idx = h32 >> 1;
            uint32_t half_idx = h32 & 1u;
            const uint8_t* blk = row_ptr + static_cast<size_t>(blk_idx) * 18u;
            float d = gguf_f16_to_f32(gguf_ld_u16(blk));
            const uint8_t* qs = blk + 2u + half_idx * 8u;
            uint32_t xbase = h32 << 3;
            float sub = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 2u; ++w) {
                uint32_t qw = gguf_ld_u32(qs + w * 4u);
                float4 xa = xv[xbase + w * 4u + 0u];
                float4 xb = xv[xbase + w * 4u + 1u];
                float4 xc = xv[xbase + w * 4u + 2u];
                float4 xd = xv[xbase + w * 4u + 3u];
                sub = fmaf(static_cast<float>(static_cast<int32_t>((qw >> 0) & 3u) - 1),  xa.x, sub);
                sub = fmaf(static_cast<float>(static_cast<int32_t>((qw >> 2) & 3u) - 1),  xa.y, sub);
                sub = fmaf(static_cast<float>(static_cast<int32_t>((qw >> 4) & 3u) - 1),  xa.z, sub);
                sub = fmaf(static_cast<float>(static_cast<int32_t>((qw >> 6) & 3u) - 1),  xa.w, sub);
                sub = fmaf(static_cast<float>(static_cast<int32_t>((qw >> 8) & 3u) - 1),  xb.x, sub);
                sub = fmaf(static_cast<float>(static_cast<int32_t>((qw >> 10) & 3u) - 1), xb.y, sub);
                sub = fmaf(static_cast<float>(static_cast<int32_t>((qw >> 12) & 3u) - 1), xb.z, sub);
                sub = fmaf(static_cast<float>(static_cast<int32_t>((qw >> 14) & 3u) - 1), xb.w, sub);
                sub = fmaf(static_cast<float>(static_cast<int32_t>((qw >> 16) & 3u) - 1), xc.x, sub);
                sub = fmaf(static_cast<float>(static_cast<int32_t>((qw >> 18) & 3u) - 1), xc.y, sub);
                sub = fmaf(static_cast<float>(static_cast<int32_t>((qw >> 20) & 3u) - 1), xc.z, sub);
                sub = fmaf(static_cast<float>(static_cast<int32_t>((qw >> 22) & 3u) - 1), xc.w, sub);
                sub = fmaf(static_cast<float>(static_cast<int32_t>((qw >> 24) & 3u) - 1), xd.x, sub);
                sub = fmaf(static_cast<float>(static_cast<int32_t>((qw >> 26) & 3u) - 1), xd.y, sub);
                sub = fmaf(static_cast<float>(static_cast<int32_t>((qw >> 28) & 3u) - 1), xd.z, sub);
                sub = fmaf(static_cast<float>(static_cast<int32_t>((qw >> 30) & 3u) - 1), xd.w, sub);
            }
            acc = fmaf(sub, d, acc);
        }
    }
    return wave32_sum(acc);
}

// Dot4 variants sharing one decoded weight load across up to 4 activation vectors (low VGPR pressure)
__device__ __forceinline__ void gguf_dot8_u8_signed_dot4(
    uint64_t g,
    uint32_t signs,
    const float4* __restrict__ xv0,
    const float4* __restrict__ xv1,
    const float4* __restrict__ xv2,
    const float4* __restrict__ xv3,
    uint32_t idx,
    float& s0,
    float& s1,
    float& s2,
    float& s3
) {
    uint32_t glo = static_cast<uint32_t>(g);
    float w0 = static_cast<float>(glo & 0xFFu);         if (signs & 1u)  w0 = -w0;
    float w1 = static_cast<float>((glo >> 8) & 0xFFu);  if (signs & 2u)  w1 = -w1;
    float w2 = static_cast<float>((glo >> 16) & 0xFFu); if (signs & 4u)  w2 = -w2;
    float w3 = static_cast<float>((glo >> 24) & 0xFFu); if (signs & 8u)  w3 = -w3;
    float4 t = xv0[idx];
    s0 = fmaf(w0, t.x, fmaf(w1, t.y, fmaf(w2, t.z, fmaf(w3, t.w, s0))));
    t = xv1[idx];
    s1 = fmaf(w0, t.x, fmaf(w1, t.y, fmaf(w2, t.z, fmaf(w3, t.w, s1))));
    t = xv2[idx];
    s2 = fmaf(w0, t.x, fmaf(w1, t.y, fmaf(w2, t.z, fmaf(w3, t.w, s2))));
    t = xv3[idx];
    s3 = fmaf(w0, t.x, fmaf(w1, t.y, fmaf(w2, t.z, fmaf(w3, t.w, s3))));

    uint32_t ghi = static_cast<uint32_t>(g >> 32);
    w0 = static_cast<float>(ghi & 0xFFu);         if (signs & 16u)  w0 = -w0;
    w1 = static_cast<float>((ghi >> 8) & 0xFFu);  if (signs & 32u)  w1 = -w1;
    w2 = static_cast<float>((ghi >> 16) & 0xFFu); if (signs & 64u)  w2 = -w2;
    w3 = static_cast<float>((ghi >> 24) & 0xFFu); if (signs & 128u) w3 = -w3;
    t = xv0[idx + 1u];
    s0 = fmaf(w0, t.x, fmaf(w1, t.y, fmaf(w2, t.z, fmaf(w3, t.w, s0))));
    t = xv1[idx + 1u];
    s1 = fmaf(w0, t.x, fmaf(w1, t.y, fmaf(w2, t.z, fmaf(w3, t.w, s1))));
    t = xv2[idx + 1u];
    s2 = fmaf(w0, t.x, fmaf(w1, t.y, fmaf(w2, t.z, fmaf(w3, t.w, s2))));
    t = xv3[idx + 1u];
    s3 = fmaf(w0, t.x, fmaf(w1, t.y, fmaf(w2, t.z, fmaf(w3, t.w, s3))));
}

__device__ __forceinline__ void gguf_dot8_i8_delta_dot4(
    uint64_t g,
    float delta,
    const float4* __restrict__ xv0,
    const float4* __restrict__ xv1,
    const float4* __restrict__ xv2,
    const float4* __restrict__ xv3,
    uint32_t idx,
    float& s0,
    float& s1,
    float& s2,
    float& s3
) {
    uint32_t glo = static_cast<uint32_t>(g);
    float w0 = static_cast<float>(static_cast<int8_t>(glo & 0xFFu)) + delta;
    float w1 = static_cast<float>(static_cast<int8_t>((glo >> 8) & 0xFFu)) + delta;
    float w2 = static_cast<float>(static_cast<int8_t>((glo >> 16) & 0xFFu)) + delta;
    float w3 = static_cast<float>(static_cast<int8_t>((glo >> 24) & 0xFFu)) + delta;
    float4 t = xv0[idx];
    s0 = fmaf(w0, t.x, fmaf(w1, t.y, fmaf(w2, t.z, fmaf(w3, t.w, s0))));
    t = xv1[idx];
    s1 = fmaf(w0, t.x, fmaf(w1, t.y, fmaf(w2, t.z, fmaf(w3, t.w, s1))));
    t = xv2[idx];
    s2 = fmaf(w0, t.x, fmaf(w1, t.y, fmaf(w2, t.z, fmaf(w3, t.w, s2))));
    t = xv3[idx];
    s3 = fmaf(w0, t.x, fmaf(w1, t.y, fmaf(w2, t.z, fmaf(w3, t.w, s3))));

    uint32_t ghi = static_cast<uint32_t>(g >> 32);
    w0 = static_cast<float>(static_cast<int8_t>(ghi & 0xFFu)) + delta;
    w1 = static_cast<float>(static_cast<int8_t>((ghi >> 8) & 0xFFu)) + delta;
    w2 = static_cast<float>(static_cast<int8_t>((ghi >> 16) & 0xFFu)) + delta;
    w3 = static_cast<float>(static_cast<int8_t>((ghi >> 24) & 0xFFu)) + delta;
    t = xv0[idx + 1u];
    s0 = fmaf(w0, t.x, fmaf(w1, t.y, fmaf(w2, t.z, fmaf(w3, t.w, s0))));
    t = xv1[idx + 1u];
    s1 = fmaf(w0, t.x, fmaf(w1, t.y, fmaf(w2, t.z, fmaf(w3, t.w, s1))));
    t = xv2[idx + 1u];
    s2 = fmaf(w0, t.x, fmaf(w1, t.y, fmaf(w2, t.z, fmaf(w3, t.w, s2))));
    t = xv3[idx + 1u];
    s3 = fmaf(w0, t.x, fmaf(w1, t.y, fmaf(w2, t.z, fmaf(w3, t.w, s3))));
}

__device__ __forceinline__ float4 gguf_w13_row_dot4(
    uint32_t ggml_type,
    const uint8_t* __restrict__ row_ptr,
    const float* __restrict__ x0,
    const float* __restrict__ x1,
    const float* __restrict__ x2,
    const float* __restrict__ x3,
    uint32_t k_cols,
    uint32_t lane
) {
    uint32_t n32 = k_cols >> 5;
    const float4* xv0 = reinterpret_cast<const float4*>(x0);
    const float4* xv1 = reinterpret_cast<const float4*>(x1);
    const float4* xv2 = reinterpret_cast<const float4*>(x2);
    const float4* xv3 = reinterpret_cast<const float4*>(x3);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    if (ggml_type == 19u) {
        for (uint32_t s32 = lane; s32 < n32; s32 += 32u) {
            uint32_t blk_idx = s32 >> 3;
            uint32_t ib = s32 & 7u;
            const uint8_t* blk = row_ptr + static_cast<size_t>(blk_idx) * 50u;
            float d = gguf_f16_to_f32(gguf_ld_u16(blk));
            uint16_t qh = gguf_ld_u16(blk + 34u + 2u * ib);
            float dl = d * static_cast<float>(2u * ((qh >> 12) & 7u) + 1u);
            float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
            uint32_t xbase = s32 << 3;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (uint32_t l = 0u; l < 4u; ++l) {
                uint32_t gidx = static_cast<uint32_t>(blk[2u + 4u * ib + l])
                    | (((static_cast<uint32_t>(qh) >> (3u * l)) & 7u) << 8);
                uint64_t g = GGUF_IQ1S_GRID[gidx];
                gguf_dot8_i8_delta_dot4(g, delta, xv0, xv1, xv2, xv3, xbase + 2u * l, s0, s1, s2, s3);
            }
            a0 = fmaf(s0, dl, a0);
            a1 = fmaf(s1, dl, a1);
            a2 = fmaf(s2, dl, a2);
            a3 = fmaf(s3, dl, a3);
        }
    } else if (ggml_type == 29u) {
        // IQ1_M: 56 bytes / 256
        for (uint32_t s32 = lane; s32 < n32; s32 += 32u) {
            uint32_t blk_idx = s32 >> 3;
            uint32_t ib = s32 & 7u;
            const uint8_t* blk = row_ptr + static_cast<size_t>(blk_idx) * 56u;
            uint16_t sc0 = gguf_ld_u16(blk + 48u);
            uint16_t sc1 = gguf_ld_u16(blk + 50u);
            uint16_t sc2 = gguf_ld_u16(blk + 52u);
            uint16_t sc3 = gguf_ld_u16(blk + 54u);
            uint16_t d_bits = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
            float d = gguf_f16_to_f32(d_bits);
            uint16_t s16 = gguf_ld_u16(blk + 48u + 2u * (ib >> 1));
            uint32_t sh = 6u * (ib & 1u);
            float dl1 = d * static_cast<float>(2u * ((s16 >> sh) & 7u) + 1u);
            float dl2 = d * static_cast<float>(2u * ((s16 >> (sh + 3u)) & 7u) + 1u);
            uint32_t qh0 = blk[32u + 2u * ib];
            uint32_t qh1 = blk[32u + 2u * ib + 1u];
            uint32_t xbase = s32 << 3;
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            gguf_dot8_i8_delta_dot4(GGUF_IQ1S_GRID[static_cast<uint32_t>(blk[4u * ib + 0u]) | ((qh0 << 8) & 0x700u)], (qh0 & 0x08u) ? -0.125f : 0.125f, xv0, xv1, xv2, xv3, xbase + 0u, p0, p1, p2, p3);
            gguf_dot8_i8_delta_dot4(GGUF_IQ1S_GRID[static_cast<uint32_t>(blk[4u * ib + 1u]) | ((qh0 << 4) & 0x700u)], (qh0 & 0x80u) ? -0.125f : 0.125f, xv0, xv1, xv2, xv3, xbase + 2u, p0, p1, p2, p3);
            a0 = fmaf(p0, dl1, a0); a1 = fmaf(p1, dl1, a1); a2 = fmaf(p2, dl1, a2); a3 = fmaf(p3, dl1, a3);
            p0 = 0.0f; p1 = 0.0f; p2 = 0.0f; p3 = 0.0f;
            gguf_dot8_i8_delta_dot4(GGUF_IQ1S_GRID[static_cast<uint32_t>(blk[4u * ib + 2u]) | ((qh1 << 8) & 0x700u)], (qh1 & 0x08u) ? -0.125f : 0.125f, xv0, xv1, xv2, xv3, xbase + 4u, p0, p1, p2, p3);
            gguf_dot8_i8_delta_dot4(GGUF_IQ1S_GRID[static_cast<uint32_t>(blk[4u * ib + 3u]) | ((qh1 << 4) & 0x700u)], (qh1 & 0x80u) ? -0.125f : 0.125f, xv0, xv1, xv2, xv3, xbase + 6u, p0, p1, p2, p3);
            a0 = fmaf(p0, dl2, a0); a1 = fmaf(p1, dl2, a1); a2 = fmaf(p2, dl2, a2); a3 = fmaf(p3, dl2, a3);
        }
    } else if (ggml_type == 16u) {
        for (uint32_t s32 = lane; s32 < n32; s32 += 32u) {
            uint32_t blk_idx = s32 >> 3;
            uint32_t ib = s32 & 7u;
            const uint8_t* blk = row_ptr + static_cast<size_t>(blk_idx) * 66u;
            float d = gguf_f16_to_f32(gguf_ld_u16(blk));
            uint32_t aux0 = gguf_ld_u32(blk + 2u + 8u * ib);
            uint32_t aux1 = gguf_ld_u32(blk + 6u + 8u * ib);
            float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
            uint32_t xbase = s32 << 3;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (uint32_t l = 0u; l < 4u; ++l) {
                uint32_t gidx = (aux0 >> (8u * l)) & 0xFFu;
                uint32_t signs = GGUF_KSIGNS_IQ2XS[(aux1 >> (7u * l)) & 127u];
                uint64_t g = GGUF_IQ2XXS_GRID[gidx];
                gguf_dot8_u8_signed_dot4(g, signs, xv0, xv1, xv2, xv3, xbase + 2u * l, s0, s1, s2, s3);
            }
            a0 = fmaf(s0, db, a0);
            a1 = fmaf(s1, db, a1);
            a2 = fmaf(s2, db, a2);
            a3 = fmaf(s3, db, a3);
        }
    } else if (ggml_type == 17u) {
        for (uint32_t s32 = lane; s32 < n32; s32 += 32u) {
            uint32_t blk_idx = s32 >> 3;
            uint32_t ib = s32 & 7u;
            const uint8_t* blk = row_ptr + static_cast<size_t>(blk_idx) * 74u;
            float d = gguf_f16_to_f32(gguf_ld_u16(blk));
            uint8_t sc = blk[66u + ib];
            float db0 = d * (0.5f + static_cast<float>(sc & 0xFu)) * 0.25f;
            float db1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
            uint32_t xbase = s32 << 3;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (uint32_t l = 0u; l < 2u; ++l) {
                uint16_t q = gguf_ld_u16(blk + 2u + 2u * (4u * ib + l));
                gguf_dot8_u8_signed_dot4(GGUF_IQ2XS_GRID[q & 511u], GGUF_KSIGNS_IQ2XS[q >> 9], xv0, xv1, xv2, xv3, xbase + 2u * l, s0, s1, s2, s3);
            }
            a0 = fmaf(s0, db0, a0); a1 = fmaf(s1, db0, a1); a2 = fmaf(s2, db0, a2); a3 = fmaf(s3, db0, a3);
            s0 = 0.0f; s1 = 0.0f; s2 = 0.0f; s3 = 0.0f;
            #pragma unroll
            for (uint32_t l = 2u; l < 4u; ++l) {
                uint16_t q = gguf_ld_u16(blk + 2u + 2u * (4u * ib + l));
                gguf_dot8_u8_signed_dot4(GGUF_IQ2XS_GRID[q & 511u], GGUF_KSIGNS_IQ2XS[q >> 9], xv0, xv1, xv2, xv3, xbase + 2u * l, s0, s1, s2, s3);
            }
            a0 = fmaf(s0, db1, a0); a1 = fmaf(s1, db1, a1); a2 = fmaf(s2, db1, a2); a3 = fmaf(s3, db1, a3);
        }
    } else if (ggml_type == 18u) {
        // IQ3_XXS: 98 bytes / 256
        for (uint32_t s32 = lane; s32 < n32; s32 += 32u) {
            uint32_t blk_idx = s32 >> 3;
            uint32_t ib = s32 & 7u;
            const uint8_t* blk = row_ptr + static_cast<size_t>(blk_idx) * 98u;
            float d = gguf_f16_to_f32(gguf_ld_u16(blk));
            uint32_t aux = gguf_ld_u32(blk + 66u + 4u * ib);
            float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            uint32_t xbase = s32 << 3;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (uint32_t l = 0u; l < 4u; ++l) {
                uint32_t signs = GGUF_KSIGNS_IQ2XS[(aux >> (7u * l)) & 127u];
                uint32_t g1 = GGUF_IQ3XXS_GRID[blk[2u + 8u * ib + 2u * l]];
                uint32_t g2 = GGUF_IQ3XXS_GRID[blk[2u + 8u * ib + 2u * l + 1u]];
                gguf_dot4_u8_signed_dot4(g1, signs & 0xFu, xv0, xv1, xv2, xv3, xbase + 2u * l, s0, s1, s2, s3);
                gguf_dot4_u8_signed_dot4(g2, (signs >> 4) & 0xFu, xv0, xv1, xv2, xv3, xbase + 2u * l + 1u, s0, s1, s2, s3);
            }
            a0 = fmaf(s0, db, a0); a1 = fmaf(s1, db, a1); a2 = fmaf(s2, db, a2); a3 = fmaf(s3, db, a3);
        }
    } else if (ggml_type == 21u) {
        // IQ3_S: 110 bytes / 256
        for (uint32_t s32 = lane; s32 < n32; s32 += 32u) {
            uint32_t blk_idx = s32 >> 3;
            const uint8_t* blk = row_ptr + static_cast<size_t>(blk_idx) * 110u;
            float d = gguf_f16_to_f32(gguf_ld_u16(blk));
            uint32_t ib32 = s32 & 7u;
            uint32_t is_second = ib32 & 1u;
            uint32_t pair_idx = ib32 >> 1;
            uint8_t sc = blk[106u + pair_idx];
            float db = is_second ? d * (1.0f + 2.0f * static_cast<float>(sc >> 4))
                                 : d * (1.0f + 2.0f * static_cast<float>(sc & 0xFu));
            uint32_t qs_off = pair_idx * 16u + (is_second ? 8u : 0u);
            uint32_t qh_idx = pair_idx * 2u + (is_second ? 1u : 0u);
            uint32_t signs_off = pair_idx * 8u + (is_second ? 4u : 0u);
            uint32_t xbase = s32 << 3;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (uint32_t l = 0u; l < 4u; ++l) {
                uint32_t gidx1 = static_cast<uint32_t>(blk[2u + qs_off + 2u * l])
                    | (((static_cast<uint32_t>(blk[66u + qh_idx]) << (8u - 2u * l)) & 256u));
                uint32_t gidx2 = static_cast<uint32_t>(blk[2u + qs_off + 2u * l + 1u])
                    | (((static_cast<uint32_t>(blk[66u + qh_idx]) << (7u - 2u * l)) & 256u));
                uint32_t g1 = GGUF_IQ3S_GRID[gidx1];
                uint32_t g2 = GGUF_IQ3S_GRID[gidx2];
                uint8_t s = blk[74u + signs_off + l];
                gguf_dot4_u8_signed_dot4(g1, s & 0xFu, xv0, xv1, xv2, xv3, xbase + 2u * l, s0, s1, s2, s3);
                gguf_dot4_u8_signed_dot4(g2, (s >> 4) & 0xFu, xv0, xv1, xv2, xv3, xbase + 2u * l + 1u, s0, s1, s2, s3);
            }
            a0 = fmaf(s0, db, a0); a1 = fmaf(s1, db, a1); a2 = fmaf(s2, db, a2); a3 = fmaf(s3, db, a3);
        }
    } else {
        // IQ2_S (22): 82 bytes / 256 (4-way)
        for (uint32_t s32 = lane; s32 < n32; s32 += 32u) {
            uint32_t blk_idx = s32 >> 3;
            uint32_t ib = s32 & 7u;
            const uint8_t* blk = row_ptr + static_cast<size_t>(blk_idx) * 82u;
            float d = gguf_f16_to_f32(gguf_ld_u16(blk));
            uint8_t qh_b = blk[66u + ib];
            uint8_t sc = blk[74u + ib];
            float db0 = d * (0.5f + static_cast<float>(sc & 0xFu)) * 0.25f;
            float db1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
            uint32_t xbase = s32 << 3;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (uint32_t l = 0u; l < 2u; ++l) {
                uint32_t gidx = static_cast<uint32_t>(blk[2u + 4u * ib + l])
                    | (((static_cast<uint32_t>(qh_b) >> (2u * l)) & 3u) << 8);
                uint32_t signs = blk[34u + 4u * ib + l];
                gguf_dot8_u8_signed_dot4(GGUF_IQ2S_GRID[gidx], signs, xv0, xv1, xv2, xv3, xbase + 2u * l, s0, s1, s2, s3);
            }
            a0 = fmaf(s0, db0, a0); a1 = fmaf(s1, db0, a1); a2 = fmaf(s2, db0, a2); a3 = fmaf(s3, db0, a3);
            s0 = 0.0f; s1 = 0.0f; s2 = 0.0f; s3 = 0.0f;
            #pragma unroll
            for (uint32_t l = 2u; l < 4u; ++l) {
                uint32_t gidx = static_cast<uint32_t>(blk[2u + 4u * ib + l])
                    | (((static_cast<uint32_t>(qh_b) >> (2u * l)) & 3u) << 8);
                uint32_t signs = blk[34u + 4u * ib + l];
                gguf_dot8_u8_signed_dot4(GGUF_IQ2S_GRID[gidx], signs, xv0, xv1, xv2, xv3, xbase + 2u * l, s0, s1, s2, s3);
            }
            a0 = fmaf(s0, db1, a0); a1 = fmaf(s1, db1, a1); a2 = fmaf(s2, db1, a2); a3 = fmaf(s3, db1, a3);
        }
    }
    return make_float4(wave32_sum(a0), wave32_sum(a1), wave32_sum(a2), wave32_sum(a3));
}

__device__ __forceinline__ void gguf_fma4(
    float w0, float w1, float w2, float w3,
    const float4* __restrict__ xv0,
    const float4* __restrict__ xv1,
    const float4* __restrict__ xv2,
    const float4* __restrict__ xv3,
    uint32_t idx,
    float& s0, float& s1, float& s2, float& s3
) {
    float4 t = xv0[idx];
    s0 = fmaf(w0, t.x, fmaf(w1, t.y, fmaf(w2, t.z, fmaf(w3, t.w, s0))));
    t = xv1[idx];
    s1 = fmaf(w0, t.x, fmaf(w1, t.y, fmaf(w2, t.z, fmaf(w3, t.w, s1))));
    t = xv2[idx];
    s2 = fmaf(w0, t.x, fmaf(w1, t.y, fmaf(w2, t.z, fmaf(w3, t.w, s2))));
    t = xv3[idx];
    s3 = fmaf(w0, t.x, fmaf(w1, t.y, fmaf(w2, t.z, fmaf(w3, t.w, s3))));
}

__device__ __forceinline__ float4 gguf_w2_row_dot4(
    uint32_t ggml_type,
    const uint8_t* __restrict__ row_ptr,
    const float* __restrict__ x0,
    const float* __restrict__ x1,
    const float* __restrict__ x2,
    const float* __restrict__ x3,
    uint32_t k_cols,
    uint32_t lane
) {
    const float4* xv0 = reinterpret_cast<const float4*>(x0);
    const float4* xv1 = reinterpret_cast<const float4*>(x1);
    const float4* xv2 = reinterpret_cast<const float4*>(x2);
    const float4* xv3 = reinterpret_cast<const float4*>(x3);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    if (ggml_type == 39u) {
        uint32_t n32 = k_cols >> 5;
        for (uint32_t b = lane; b < n32; b += 32u) {
            const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 17u;
            float d = gguf_e8m0_half(blk[0]);
            uint32_t xbase = b << 3;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (uint32_t j4 = 0u; j4 < 4u; ++j4) {
                uint32_t q4 = gguf_ld_u32(blk + 1u + j4 * 4u);
                gguf_fma4(fp4x2(q4 & 0xFu), fp4x2((q4 >> 8) & 0xFu), fp4x2((q4 >> 16) & 0xFu), fp4x2((q4 >> 24) & 0xFu),
                          xv0, xv1, xv2, xv3, xbase + j4, s0, s1, s2, s3);
                gguf_fma4(fp4x2((q4 >> 4) & 0xFu), fp4x2((q4 >> 12) & 0xFu), fp4x2((q4 >> 20) & 0xFu), fp4x2((q4 >> 28) & 0xFu),
                          xv0, xv1, xv2, xv3, xbase + 4u + j4, s0, s1, s2, s3);
            }
            a0 = fmaf(s0, d, a0); a1 = fmaf(s1, d, a1); a2 = fmaf(s2, d, a2); a3 = fmaf(s3, d, a3);
        }
    } else if (ggml_type == 40u) {
        uint32_t n16 = k_cols >> 4;
        for (uint32_t s16 = lane; s16 < n16; s16 += 32u) {
            uint32_t blk_idx = s16 >> 2;
            uint32_t sub_idx = s16 & 3u;
            const uint8_t* blk = row_ptr + static_cast<size_t>(blk_idx) * 36u;
            float d = gguf_ue4m3_half(blk[sub_idx]);
            const uint8_t* qs = blk + 4u + sub_idx * 8u;
            uint32_t q0 = gguf_ld_u32(qs);
            uint32_t q1 = gguf_ld_u32(qs + 4u);
            uint32_t xbase = s16 << 2;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            gguf_fma4(fp4x2(q0 & 0xFu), fp4x2((q0 >> 8) & 0xFu), fp4x2((q0 >> 16) & 0xFu), fp4x2((q0 >> 24) & 0xFu),
                      xv0, xv1, xv2, xv3, xbase + 0u, s0, s1, s2, s3);
            gguf_fma4(fp4x2(q1 & 0xFu), fp4x2((q1 >> 8) & 0xFu), fp4x2((q1 >> 16) & 0xFu), fp4x2((q1 >> 24) & 0xFu),
                      xv0, xv1, xv2, xv3, xbase + 1u, s0, s1, s2, s3);
            gguf_fma4(fp4x2((q0 >> 4) & 0xFu), fp4x2((q0 >> 12) & 0xFu), fp4x2((q0 >> 20) & 0xFu), fp4x2((q0 >> 28) & 0xFu),
                      xv0, xv1, xv2, xv3, xbase + 2u, s0, s1, s2, s3);
            gguf_fma4(fp4x2((q1 >> 4) & 0xFu), fp4x2((q1 >> 12) & 0xFu), fp4x2((q1 >> 20) & 0xFu), fp4x2((q1 >> 28) & 0xFu),
                      xv0, xv1, xv2, xv3, xbase + 3u, s0, s1, s2, s3);
            a0 = fmaf(s0, d, a0); a1 = fmaf(s1, d, a1); a2 = fmaf(s2, d, a2); a3 = fmaf(s3, d, a3);
        }
    } else if (ggml_type == 20u) {
        // IQ4_NL: 18 bytes / 32, 1 lane per 32-elem block (4-way)
        uint32_t n32 = k_cols >> 5;
        for (uint32_t b = lane; b < n32; b += 32u) {
            const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 18u;
            float d = gguf_f16_to_f32(gguf_ld_u16(blk));
            const uint8_t* qs = blk + 2u;
            uint32_t xbase = b << 3;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                uint32_t qw = gguf_ld_u32(qs + w * 4u);
                gguf_fma4(
                    static_cast<float>(GGUF_KVALUES_IQ4NL[(qw >> 0) & 0xFu]),
                    static_cast<float>(GGUF_KVALUES_IQ4NL[(qw >> 8) & 0xFu]),
                    static_cast<float>(GGUF_KVALUES_IQ4NL[(qw >> 16) & 0xFu]),
                    static_cast<float>(GGUF_KVALUES_IQ4NL[(qw >> 24) & 0xFu]),
                    xv0, xv1, xv2, xv3, xbase + w, s0, s1, s2, s3);
                gguf_fma4(
                    static_cast<float>(GGUF_KVALUES_IQ4NL[(qw >> 4) & 0xFu]),
                    static_cast<float>(GGUF_KVALUES_IQ4NL[(qw >> 12) & 0xFu]),
                    static_cast<float>(GGUF_KVALUES_IQ4NL[(qw >> 20) & 0xFu]),
                    static_cast<float>(GGUF_KVALUES_IQ4NL[(qw >> 28) & 0xFu]),
                    xv0, xv1, xv2, xv3, xbase + 4u + w, s0, s1, s2, s3);
            }
            a0 = fmaf(s0, d, a0); a1 = fmaf(s1, d, a1); a2 = fmaf(s2, d, a2); a3 = fmaf(s3, d, a3);
        }
    } else if (ggml_type == 6u) {
        // Q5_0: 22 bytes / 32, 1 lane per 32-elem block (4-way)
        uint32_t n32 = k_cols >> 5;
        for (uint32_t b = lane; b < n32; b += 32u) {
            const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 22u;
            float d = gguf_f16_to_f32(gguf_ld_u16(blk));
            uint32_t qh = gguf_ld_u32(blk + 2u);
            const uint8_t* qs = blk + 6u;
            uint32_t xbase = b << 3;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                uint32_t qw = gguf_ld_u32(qs + w * 4u);
                uint32_t qh_lo = qh >> (w * 4u);
                uint32_t qh_hi = qh >> (16u + w * 4u);
                gguf_fma4(
                    gguf_q50_val((qw >> 0) & 0xFu,  qh_lo),
                    gguf_q50_val((qw >> 8) & 0xFu,  qh_lo >> 1),
                    gguf_q50_val((qw >> 16) & 0xFu, qh_lo >> 2),
                    gguf_q50_val((qw >> 24) & 0xFu, qh_lo >> 3),
                    xv0, xv1, xv2, xv3, xbase + w, s0, s1, s2, s3);
                gguf_fma4(
                    gguf_q50_val((qw >> 4) & 0xFu,  qh_hi),
                    gguf_q50_val((qw >> 12) & 0xFu, qh_hi >> 1),
                    gguf_q50_val((qw >> 20) & 0xFu, qh_hi >> 2),
                    gguf_q50_val((qw >> 28) & 0xFu, qh_hi >> 3),
                    xv0, xv1, xv2, xv3, xbase + 4u + w, s0, s1, s2, s3);
            }
            a0 = fmaf(s0, d, a0); a1 = fmaf(s1, d, a1); a2 = fmaf(s2, d, a2); a3 = fmaf(s3, d, a3);
        }
    } else {
        // Q2_0 (42): 18 bytes / 64, 1 lane per 32-elem half-block (4-way)
        uint32_t n32 = k_cols >> 5;
        for (uint32_t h32 = lane; h32 < n32; h32 += 32u) {
            uint32_t blk_idx = h32 >> 1;
            uint32_t half_idx = h32 & 1u;
            const uint8_t* blk = row_ptr + static_cast<size_t>(blk_idx) * 18u;
            float d = gguf_f16_to_f32(gguf_ld_u16(blk));
            const uint8_t* qs = blk + 2u + half_idx * 8u;
            uint32_t xbase = h32 << 3;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 2u; ++w) {
                uint32_t qw = gguf_ld_u32(qs + w * 4u);
                gguf_fma4(
                    static_cast<float>(static_cast<int32_t>((qw >> 0) & 3u) - 1),
                    static_cast<float>(static_cast<int32_t>((qw >> 2) & 3u) - 1),
                    static_cast<float>(static_cast<int32_t>((qw >> 4) & 3u) - 1),
                    static_cast<float>(static_cast<int32_t>((qw >> 6) & 3u) - 1),
                    xv0, xv1, xv2, xv3, xbase + w * 4u + 0u, s0, s1, s2, s3);
                gguf_fma4(
                    static_cast<float>(static_cast<int32_t>((qw >> 8) & 3u) - 1),
                    static_cast<float>(static_cast<int32_t>((qw >> 10) & 3u) - 1),
                    static_cast<float>(static_cast<int32_t>((qw >> 12) & 3u) - 1),
                    static_cast<float>(static_cast<int32_t>((qw >> 14) & 3u) - 1),
                    xv0, xv1, xv2, xv3, xbase + w * 4u + 1u, s0, s1, s2, s3);
                gguf_fma4(
                    static_cast<float>(static_cast<int32_t>((qw >> 16) & 3u) - 1),
                    static_cast<float>(static_cast<int32_t>((qw >> 18) & 3u) - 1),
                    static_cast<float>(static_cast<int32_t>((qw >> 20) & 3u) - 1),
                    static_cast<float>(static_cast<int32_t>((qw >> 22) & 3u) - 1),
                    xv0, xv1, xv2, xv3, xbase + w * 4u + 2u, s0, s1, s2, s3);
                gguf_fma4(
                    static_cast<float>(static_cast<int32_t>((qw >> 24) & 3u) - 1),
                    static_cast<float>(static_cast<int32_t>((qw >> 26) & 3u) - 1),
                    static_cast<float>(static_cast<int32_t>((qw >> 28) & 3u) - 1),
                    static_cast<float>(static_cast<int32_t>((qw >> 30) & 3u) - 1),
                    xv0, xv1, xv2, xv3, xbase + w * 4u + 3u, s0, s1, s2, s3);
            }
            a0 = fmaf(s0, d, a0); a1 = fmaf(s1, d, a1); a2 = fmaf(s2, d, a2); a3 = fmaf(s3, d, a3);
        }
    }
    return make_float4(wave32_sum(a0), wave32_sum(a1), wave32_sum(a2), wave32_sum(a3));
}

__device__ __forceinline__ uint32_t gguf_w13_row_bytes(uint32_t ggml_type, uint32_t k_cols) {
    uint32_t nb = k_cols >> 8;
    if (ggml_type == 19u) return nb * 50u;
    if (ggml_type == 29u) return nb * 56u;
    if (ggml_type == 16u) return nb * 66u;
    if (ggml_type == 17u) return nb * 74u;
    if (ggml_type == 18u) return nb * 98u;
    if (ggml_type == 21u) return nb * 110u;
    return nb * 82u;
}

__device__ __forceinline__ uint32_t gguf_w2_row_bytes(uint32_t ggml_type, uint32_t k_cols) {
    if (ggml_type == 39u) return (k_cols >> 5) * 17u;
    if (ggml_type == 40u) return (k_cols >> 6) * 36u;
    if (ggml_type == 20u) return (k_cols >> 5) * 18u;
    if (ggml_type == 6u) return (k_cols >> 5) * 22u;
    return (k_cols >> 6) * 18u;
}

// ---------------------------------------------------------------------------
// Fast RDNA 4 (gfx1200) Decode-Specific Helpers (Wave32, 0 VGPR spill)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint16_t gguf_ld16_u(const uint8_t* p) {
    uint16_t v;
    __builtin_memcpy(&v, p, 2);
    return v;
}

__device__ __forceinline__ uint32_t gguf_ld32_u(const uint8_t* p) {
    uint32_t v;
    __builtin_memcpy(&v, p, 4);
    return v;
}

__device__ __forceinline__ uint64_t gguf_ld64_u(const uint8_t* p) {
    uint64_t v;
    __builtin_memcpy(&v, p, 8);
    return v;
}

__device__ __forceinline__ float wave16_sum(float v) {
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float wave8_sum(float v) {
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float wave4_sum(float v) {
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

// Bit-exact GGUF_KSIGNS_IQ2XS[s7]: 7-bit mask with even-parity bit 7 (0 memory loads)
__device__ __forceinline__ uint32_t gguf_ksigns_parity(uint32_t s7) {
    return s7 | ((static_cast<uint32_t>(__popc(s7)) & 1u) << 7);
}

// Bit-exact IQ2_{XXS,XS,S} 8-elem dot via direct IEEE sign-bit XOR (zero FP8 sign cvts, zero vcc!)
__device__ __forceinline__ float gguf_dot8_u8_signed_v5(uint64_t g, uint32_t signs, float4 x0, float4 x1) {
    uint32_t glo = static_cast<uint32_t>(g);
    uint32_t ghi = static_cast<uint32_t>(g >> 32);
    float s0 = static_cast<float>(glo & 0xFFu)         * __uint_as_float(__float_as_uint(x0.x) ^ (signs << 31));
    float s1 = static_cast<float>((glo >> 8) & 0xFFu)  * __uint_as_float(__float_as_uint(x0.y) ^ ((signs << 30) & 0x80000000u));
    s0 = fmaf(static_cast<float>((glo >> 16) & 0xFFu), __uint_as_float(__float_as_uint(x0.z) ^ ((signs << 29) & 0x80000000u)), s0);
    s1 = fmaf(static_cast<float>((glo >> 24) & 0xFFu), __uint_as_float(__float_as_uint(x0.w) ^ ((signs << 28) & 0x80000000u)), s1);
    s0 = fmaf(static_cast<float>(ghi & 0xFFu),         __uint_as_float(__float_as_uint(x1.x) ^ ((signs << 27) & 0x80000000u)), s0);
    s1 = fmaf(static_cast<float>((ghi >> 8) & 0xFFu),  __uint_as_float(__float_as_uint(x1.y) ^ ((signs << 26) & 0x80000000u)), s1);
    s0 = fmaf(static_cast<float>((ghi >> 16) & 0xFFu), __uint_as_float(__float_as_uint(x1.z) ^ ((signs << 25) & 0x80000000u)), s0);
    s1 = fmaf(static_cast<float>((ghi >> 24) & 0xFFu), __uint_as_float(__float_as_uint(x1.w) ^ ((signs << 24) & 0x80000000u)), s1);
    return s0 + s1;
}

// Bit-exact IQ1_S 8-elem {-1, 0, +1} dot via v_perm_b32 + hw v_cvt_pk_f32_fp8
__device__ __forceinline__ float gguf_dot8_iq1s_v3(uint64_t g, float4 x0, float4 x1) {
    const uint32_t IQ1_LUT = 0xB8003800u; // 0->0.0(0x00), 1->+1.0(0x38), 3->-1.0(0xB8)
    uint32_t glo = static_cast<uint32_t>(g);
    uint32_t ghi = static_cast<uint32_t>(g >> 32);
    float4 w0 = decode_fp8x4(__builtin_amdgcn_perm(0u, IQ1_LUT, glo & 0x03030303u));
    float4 w1 = decode_fp8x4(__builtin_amdgcn_perm(0u, IQ1_LUT, ghi & 0x03030303u));
    float s0 = w0.x * x0.x;
    float s1 = w0.y * x0.y;
    s0 = fmaf(w0.z, x0.z, s0); s1 = fmaf(w0.w, x0.w, s1);
    s0 = fmaf(w1.x, x1.x, s0); s1 = fmaf(w1.y, x1.y, s1);
    s0 = fmaf(w1.z, x1.z, s0); s1 = fmaf(w1.w, x1.w, s1);
    return s0 + s1;
}

// Bit-exact 8-nibble fp4x2 {0,1,2,3,4,6,8,12} -> exact OCP FP8 E4M3 {0x00,38,40,44,48,4C,50,54} + hw cvt
__device__ __forceinline__ void gguf_fp4x2_x8(uint32_t w, float4& ev, float4& od) {
    const uint32_t LUT_LO = 0x44403800u, LUT_HI = 0x54504C48u;
    uint32_t lo = w & 0x0F0F0F0Fu;
    uint32_t hi = (w >> 4) & 0x0F0F0F0Fu;
    uint32_t c_lo = __builtin_amdgcn_perm(LUT_HI, LUT_LO, lo & 0x07070707u) | ((lo & 0x08080808u) << 4);
    uint32_t c_hi = __builtin_amdgcn_perm(LUT_HI, LUT_LO, hi & 0x07070707u) | ((hi & 0x08080808u) << 4);
    ev = decode_fp8x4(c_lo);
    od = decode_fp8x4(c_hi);
}

// Bit-exact Q2_0 16-weight word (2-bit q -> q-1 in {-1, 0, +1, +2}) via v_perm_b32 + hw v_cvt_pk_f32_fp8
__device__ __forceinline__ float gguf_q2_0_word_dot(uint32_t qw, float4 xa, float4 xb, float4 xc, float4 xd) {
    const uint32_t LUT = 0x403800B8u; // 0->-1.0(0xB8), 1->0.0(0x00), 2->+1.0(0x38), 3->+2.0(0x40)
    float4 w0 = decode_fp8x4(__builtin_amdgcn_perm(0u, LUT, qw & 0x03030303u));
    float4 w1 = decode_fp8x4(__builtin_amdgcn_perm(0u, LUT, (qw >> 2) & 0x03030303u));
    float4 w2 = decode_fp8x4(__builtin_amdgcn_perm(0u, LUT, (qw >> 4) & 0x03030303u));
    float4 w3 = decode_fp8x4(__builtin_amdgcn_perm(0u, LUT, (qw >> 6) & 0x03030303u));
    float s0 = w0.x * xa.x;
    float s1 = w1.x * xa.y;
    s0 = fmaf(w2.x, xa.z, s0); s1 = fmaf(w3.x, xa.w, s1);
    s0 = fmaf(w0.y, xb.x, s0); s1 = fmaf(w1.y, xb.y, s1);
    s0 = fmaf(w2.y, xb.z, s0); s1 = fmaf(w3.y, xb.w, s1);
    s0 = fmaf(w0.z, xc.x, s0); s1 = fmaf(w1.z, xc.y, s1);
    s0 = fmaf(w2.z, xc.z, s0); s1 = fmaf(w3.z, xc.w, s1);
    s0 = fmaf(w0.w, xd.x, s0); s1 = fmaf(w1.w, xd.y, s1);
    s0 = fmaf(w2.w, xd.z, s0); s1 = fmaf(w3.w, xd.w, s1);
    return s0 + s1;
}

// ---------------------------------------------------------------------------
// 1. Format-Specialized Software-Pipelined w13 Decoders (Wave32, 0 VGPR spill)
//    16 lanes/row, 1 row/sub-warp -> 16 rows/block sharing LDS sx4 (576 WGs -> high WGP occupancy),
//    2-super-block-in-flight software pipelining overlaps GDDR6 fetch with LUT + VALU.
//    Grid: (ceil(inter / 16), top_k, 1), Block: 256
// ---------------------------------------------------------------------------
template <uint32_t FMT>
__device__ __forceinline__ void gguf_w13_decode_spec_body(
    float* __restrict__ mid,
    const float* __restrict__ x,
    const uint8_t* __restrict__ layer_exps,
    const float* __restrict__ scales,
    const uint32_t* __restrict__ topk_ids,
    uint64_t expert_stride,
    uint32_t hidden,
    uint32_t inter,
    float gate_cap,
    float up_cap
) {
    __shared__ float4 sx4[2304 / 4];
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (uint32_t i = threadIdx.x; i < (hidden >> 2); i += 256u) {
        sx4[i] = x4[i];
    }
    __syncthreads();

    uint32_t k_idx = blockIdx.y;
    uint32_t l16 = threadIdx.x & 15u;
    uint32_t sub16 = threadIdx.x >> 4;
    uint32_t row = blockIdx.x * 16u + sub16;
    if (row >= inter) return;

    uint32_t exp_id = topk_ids[k_idx];
    const uint8_t* exp_ptr = layer_exps + static_cast<size_t>(exp_id) * static_cast<size_t>(expert_stride);
    uint32_t row_bytes = gguf_w13_row_bytes(FMT, hidden);
    const uint8_t* r_g = exp_ptr + static_cast<size_t>(row) * row_bytes;
    const uint8_t* r_u = exp_ptr + static_cast<size_t>(row + inter) * row_bytes;

    uint32_t nb = hidden >> 8;
    uint32_t ib = l16 >> 1;
    uint32_t hi = l16 & 1u;
    float sc = scales[exp_id];
    float acc_g = 0.0f, acc_u = 0.0f;

    if constexpr (FMT == 22u) {
        // IQ2_S: 82 B / 256
        uint32_t sh4 = hi * 4u;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t* pg = r_g + b * 82u;
            const uint8_t* pu = r_u + b * 82u;

            uint32_t qsg = gguf_ld16_u(pg + 2u + 2u * l16);
            uint32_t qsu = gguf_ld16_u(pu + 2u + 2u * l16);
            uint32_t sng = gguf_ld16_u(pg + 34u + 2u * l16);
            uint32_t snu = gguf_ld16_u(pu + 34u + 2u * l16);
            uint32_t qhg = (static_cast<uint32_t>(pg[66u + ib]) >> sh4) & 0xFu;
            uint32_t qhu = (static_cast<uint32_t>(pu[66u + ib]) >> sh4) & 0xFu;
            float dg = gguf_f16_to_f32(gguf_ld16_u(pg)) * (0.5f + static_cast<float>((pg[74u + ib] >> sh4) & 0xFu)) * 0.25f;
            float du = gguf_f16_to_f32(gguf_ld16_u(pu)) * (0.5f + static_cast<float>((pu[74u + ib] >> sh4) & 0xFu)) * 0.25f;

            uint32_t xb = (b << 6) + (l16 << 2);
            uint64_t gg0 = GGUF_IQ2S_GRID[(qsg & 0xFFu) | ((qhg & 3u) << 8)];
            uint64_t gu0 = GGUF_IQ2S_GRID[(qsu & 0xFFu) | ((qhu & 3u) << 8)];
            uint64_t gg1 = GGUF_IQ2S_GRID[(qsg >> 8)   | ((qhg >> 2) << 8)];
            uint64_t gu1 = GGUF_IQ2S_GRID[(qsu >> 8)   | ((qhu >> 2) << 8)];

            float4 x0 = sx4[xb + 0u], x1 = sx4[xb + 1u];
            float sg = gguf_dot8_u8_signed_v5(gg0, sng & 0xFFu, x0, x1);
            float su = gguf_dot8_u8_signed_v5(gu0, snu & 0xFFu, x0, x1);
            float4 x2 = sx4[xb + 2u], x3 = sx4[xb + 3u];
            sg += gguf_dot8_u8_signed_v5(gg1, sng >> 8, x2, x3);
            su += gguf_dot8_u8_signed_v5(gu1, snu >> 8, x2, x3);

            acc_g = fmaf(sg, dg, acc_g);
            acc_u = fmaf(su, du, acc_u);
        }
    } else if constexpr (FMT == 16u) {
        // IQ2_XXS: 66 B / 256
        uint32_t q_sh = hi * 16u;
        uint32_t s_sh = hi * 14u;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t* pg = r_g + b * 66u;
            const uint8_t* pu = r_u + b * 66u;

            uint64_t ag = gguf_ld64_u(pg + 2u + 8u * ib);
            uint64_t au = gguf_ld64_u(pu + 2u + 8u * ib);
            uint32_t a0g = static_cast<uint32_t>(ag) >> q_sh;
            uint32_t a0u = static_cast<uint32_t>(au) >> q_sh;
            uint32_t a1g = static_cast<uint32_t>(ag >> 32);
            uint32_t a1u = static_cast<uint32_t>(au >> 32);
            float dg = gguf_f16_to_f32(gguf_ld16_u(pg)) * (0.5f + static_cast<float>(a1g >> 28)) * 0.25f;
            float du = gguf_f16_to_f32(gguf_ld16_u(pu)) * (0.5f + static_cast<float>(a1u >> 28)) * 0.25f;

            uint32_t xb = (b << 6) + (l16 << 2);
            uint64_t gg0 = GGUF_IQ2XXS_GRID[a0g & 0xFFu];
            uint64_t gu0 = GGUF_IQ2XXS_GRID[a0u & 0xFFu];
            uint64_t gg1 = GGUF_IQ2XXS_GRID[(a0g >> 8) & 0xFFu];
            uint64_t gu1 = GGUF_IQ2XXS_GRID[(a0u >> 8) & 0xFFu];

            float4 x0 = sx4[xb + 0u], x1 = sx4[xb + 1u];
            float sg = gguf_dot8_u8_signed_v5(gg0, gguf_ksigns_parity((a1g >> s_sh) & 127u), x0, x1);
            float su = gguf_dot8_u8_signed_v5(gu0, gguf_ksigns_parity((a1u >> s_sh) & 127u), x0, x1);
            float4 x2 = sx4[xb + 2u], x3 = sx4[xb + 3u];
            sg += gguf_dot8_u8_signed_v5(gg1, gguf_ksigns_parity((a1g >> (s_sh + 7u)) & 127u), x2, x3);
            su += gguf_dot8_u8_signed_v5(gu1, gguf_ksigns_parity((a1u >> (s_sh + 7u)) & 127u), x2, x3);

            acc_g = fmaf(sg, dg, acc_g);
            acc_u = fmaf(su, du, acc_u);
        }
    } else if constexpr (FMT == 19u) {
        // IQ1_S: 50 B / 256
        uint32_t h_sh = hi * 6u;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t* pg = r_g + b * 50u;
            const uint8_t* pu = r_u + b * 50u;

            uint32_t qsg = gguf_ld16_u(pg + 2u + 2u * l16);
            uint32_t qsu = gguf_ld16_u(pu + 2u + 2u * l16);
            uint32_t qhg = gguf_ld16_u(pg + 34u + 2u * ib);
            uint32_t qhu = gguf_ld16_u(pu + 34u + 2u * ib);
            float dg = gguf_f16_to_f32(gguf_ld16_u(pg)) * static_cast<float>(2u * ((qhg >> 12) & 7u) + 1u);
            float du = gguf_f16_to_f32(gguf_ld16_u(pu)) * static_cast<float>(2u * ((qhu >> 12) & 7u) + 1u);

            uint32_t xb = (b << 6) + (l16 << 2);
            uint64_t gg0 = GGUF_IQ1S_GRID[(qsg & 0xFFu) | (((qhg >> h_sh) & 7u) << 8)];
            uint64_t gu0 = GGUF_IQ1S_GRID[(qsu & 0xFFu) | (((qhu >> h_sh) & 7u) << 8)];
            uint64_t gg1 = GGUF_IQ1S_GRID[(qsg >> 8)   | (((qhg >> (h_sh + 3u)) & 7u) << 8)];
            uint64_t gu1 = GGUF_IQ1S_GRID[(qsu >> 8)   | (((qhu >> (h_sh + 3u)) & 7u) << 8)];

            float4 x0 = sx4[xb + 0u], x1 = sx4[xb + 1u];
            float sx16 = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
            float sg = gguf_dot8_iq1s_v3(gg0, x0, x1);
            float su = gguf_dot8_iq1s_v3(gu0, x0, x1);
            float4 x2 = sx4[xb + 2u], x3 = sx4[xb + 3u];
            sx16 += (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w);
            sg += gguf_dot8_iq1s_v3(gg1, x2, x3);
            su += gguf_dot8_iq1s_v3(gu1, x2, x3);

            acc_g = fmaf(fmaf((qhg & 0x8000u) ? -0.125f : 0.125f, sx16, sg), dg, acc_g);
            acc_u = fmaf(fmaf((qhu & 0x8000u) ? -0.125f : 0.125f, sx16, su), du, acc_u);
        }
    } else if constexpr (FMT == 29u) {
        // IQ1_M: 56 B / 256 (32B qs + 16B qh + 8B scales)
        // l16 in 0..15 maps 1:1 to a 16-elem sub-block: 1 qh byte, 2 qs bytes, 1 3-bit sub-scale.
        uint32_t sc_off = 48u + 2u * (l16 >> 2);
        uint32_t sc_sh  = 3u * (l16 & 3u);
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t* pg = r_g + b * 56u;
            const uint8_t* pu = r_u + b * 56u;

            uint32_t qsg = gguf_ld16_u(pg + 2u * l16);
            uint32_t qsu = gguf_ld16_u(pu + 2u * l16);
            uint32_t qhg = pg[32u + l16];
            uint32_t qhu = pu[32u + l16];

            uint32_t dg_bits = (gguf_ld16_u(pg + 48u) >> 12) | ((gguf_ld16_u(pg + 50u) >> 8) & 0x00F0u)
                             | ((gguf_ld16_u(pg + 52u) >> 4) & 0x0F00u) | (gguf_ld16_u(pg + 54u) & 0xF000u);
            uint32_t du_bits = (gguf_ld16_u(pu + 48u) >> 12) | ((gguf_ld16_u(pu + 50u) >> 8) & 0x00F0u)
                             | ((gguf_ld16_u(pu + 52u) >> 4) & 0x0F00u) | (gguf_ld16_u(pu + 54u) & 0xF000u);
            float dg = gguf_f16_to_f32(static_cast<uint16_t>(dg_bits))
                     * static_cast<float>(2u * ((gguf_ld16_u(pg + sc_off) >> sc_sh) & 7u) + 1u);
            float du = gguf_f16_to_f32(static_cast<uint16_t>(du_bits))
                     * static_cast<float>(2u * ((gguf_ld16_u(pu + sc_off) >> sc_sh) & 7u) + 1u);

            uint32_t xb = (b << 6) + (l16 << 2);
            uint64_t gg0 = GGUF_IQ1S_GRID[(qsg & 0xFFu) | ((qhg & 7u) << 8)];
            uint64_t gu0 = GGUF_IQ1S_GRID[(qsu & 0xFFu) | ((qhu & 7u) << 8)];
            uint64_t gg1 = GGUF_IQ1S_GRID[(qsg >> 8)   | (((qhg >> 4) & 7u) << 8)];
            uint64_t gu1 = GGUF_IQ1S_GRID[(qsu >> 8)   | (((qhu >> 4) & 7u) << 8)];

            float4 x0 = sx4[xb + 0u], x1 = sx4[xb + 1u];
            float sx0 = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
            float sg = fmaf((qhg & 0x08u) ? -0.125f : 0.125f, sx0, gguf_dot8_iq1s_v3(gg0, x0, x1));
            float su = fmaf((qhu & 0x08u) ? -0.125f : 0.125f, sx0, gguf_dot8_iq1s_v3(gu0, x0, x1));

            float4 x2 = sx4[xb + 2u], x3 = sx4[xb + 3u];
            float sx1 = (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w);
            sg += fmaf((qhg & 0x80u) ? -0.125f : 0.125f, sx1, gguf_dot8_iq1s_v3(gg1, x2, x3));
            su += fmaf((qhu & 0x80u) ? -0.125f : 0.125f, sx1, gguf_dot8_iq1s_v3(gu1, x2, x3));

            acc_g = fmaf(sg, dg, acc_g);
            acc_u = fmaf(su, du, acc_u);
        }
    } else if constexpr (FMT == 18u) {
        // IQ3_XXS: 98 B / 256, 16 lanes/row (2 lanes per 32-block)
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t* pg = r_g + b * 98u;
            const uint8_t* pu = r_u + b * 98u;
            uint32_t ib = l16 >> 1;
            uint32_t hi = l16 & 1u;
            uint32_t aux_g = gguf_ld32_u(pg + 66u + 4u * ib);
            uint32_t aux_u = gguf_ld32_u(pu + 66u + 4u * ib);
            float dg = gguf_f16_to_f32(gguf_ld16_u(pg)) * (0.5f + static_cast<float>(aux_g >> 28)) * 0.5f;
            float du = gguf_f16_to_f32(gguf_ld16_u(pu)) * (0.5f + static_cast<float>(aux_u >> 28)) * 0.5f;
            uint32_t xb = (b << 6) + (l16 << 2);
            float sg = 0.0f, su = 0.0f;
            #pragma unroll
            for (uint32_t l = 0u; l < 2u; ++l) {
                uint32_t ll = hi * 2u + l;
                uint32_t sgn_g = gguf_ksigns_parity((aux_g >> (7u * ll)) & 127u);
                uint32_t sgn_u = gguf_ksigns_parity((aux_u >> (7u * ll)) & 127u);
                uint32_t g1g = GGUF_IQ3XXS_GRID[pg[2u + 8u * ib + 2u * ll]];
                uint32_t g2g = GGUF_IQ3XXS_GRID[pg[2u + 8u * ib + 2u * ll + 1u]];
                uint32_t g1u = GGUF_IQ3XXS_GRID[pu[2u + 8u * ib + 2u * ll]];
                uint32_t g2u = GGUF_IQ3XXS_GRID[pu[2u + 8u * ib + 2u * ll + 1u]];
                float4 x0 = sx4[xb + 2u * l], x1 = sx4[xb + 2u * l + 1u];
                sg += gguf_dot4_u8_signed(g1g, sgn_g & 0xFu, x0);
                sg += gguf_dot4_u8_signed(g2g, (sgn_g >> 4) & 0xFu, x1);
                su += gguf_dot4_u8_signed(g1u, sgn_u & 0xFu, x0);
                su += gguf_dot4_u8_signed(g2u, (sgn_u >> 4) & 0xFu, x1);
            }
            acc_g = fmaf(sg, dg, acc_g);
            acc_u = fmaf(su, du, acc_u);
        }
    } else if constexpr (FMT == 21u) {
        // IQ3_S: 110 B / 256, 16 lanes/row (2 lanes per 32-block)
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t* pg = r_g + b * 110u;
            const uint8_t* pu = r_u + b * 110u;
            uint32_t ib32 = l16 >> 1;
            uint32_t hi = l16 & 1u;
            uint32_t is_second = ib32 & 1u;
            uint32_t pair_idx = ib32 >> 1;
            uint8_t sc_g = pg[106u + pair_idx];
            uint8_t sc_u = pu[106u + pair_idx];
            float dg = is_second ? gguf_f16_to_f32(gguf_ld16_u(pg)) * (1.0f + 2.0f * (sc_g >> 4))
                                 : gguf_f16_to_f32(gguf_ld16_u(pg)) * (1.0f + 2.0f * (sc_g & 0xF));
            float du = is_second ? gguf_f16_to_f32(gguf_ld16_u(pu)) * (1.0f + 2.0f * (sc_u >> 4))
                                 : gguf_f16_to_f32(gguf_ld16_u(pu)) * (1.0f + 2.0f * (sc_u & 0xF));
            uint32_t qs_off = pair_idx * 16u + (is_second ? 8u : 0u);
            uint32_t qh_idx = pair_idx * 2u + (is_second ? 1u : 0u);
            uint32_t signs_off = pair_idx * 8u + (is_second ? 4u : 0u);
            uint32_t xb = (b << 6) + (l16 << 2);
            float sg = 0.0f, su = 0.0f;
            #pragma unroll
            for (uint32_t l = 0u; l < 2u; ++l) {
                uint32_t ll = hi * 2u + l;
                uint32_t g1g = GGUF_IQ3S_GRID[static_cast<uint32_t>(pg[2u + qs_off + 2u * ll])
                    | (((static_cast<uint32_t>(pg[66u + qh_idx]) << (8u - 2u * ll)) & 256u))];
                uint32_t g2g = GGUF_IQ3S_GRID[static_cast<uint32_t>(pg[2u + qs_off + 2u * ll + 1u])
                    | (((static_cast<uint32_t>(pg[66u + qh_idx]) << (7u - 2u * ll)) & 256u))];
                uint32_t g1u = GGUF_IQ3S_GRID[static_cast<uint32_t>(pu[2u + qs_off + 2u * ll])
                    | (((static_cast<uint32_t>(pu[66u + qh_idx]) << (8u - 2u * ll)) & 256u))];
                uint32_t g2u = GGUF_IQ3S_GRID[static_cast<uint32_t>(pu[2u + qs_off + 2u * ll + 1u])
                    | (((static_cast<uint32_t>(pu[66u + qh_idx]) << (7u - 2u * ll)) & 256u))];
                uint8_t sgn_g = pg[74u + signs_off + ll];
                uint8_t sgn_u = pu[74u + signs_off + ll];
                float4 x0 = sx4[xb + 2u * l], x1 = sx4[xb + 2u * l + 1u];
                sg += gguf_dot4_u8_signed(g1g, sgn_g & 0xFu, x0);
                sg += gguf_dot4_u8_signed(g2g, (sgn_g >> 4) & 0xFu, x1);
                su += gguf_dot4_u8_signed(g1u, sgn_u & 0xFu, x0);
                su += gguf_dot4_u8_signed(g2u, (sgn_u >> 4) & 0xFu, x1);
            }
            acc_g = fmaf(sg, dg, acc_g);
            acc_u = fmaf(su, du, acc_u);
        }
    } else {
        // IQ2_XS (17): 74 B / 256

        uint32_t sc_sh = hi * 4u;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t* pg = r_g + b * 74u;
            const uint8_t* pu = r_u + b * 74u;

            uint32_t qg = gguf_ld32_u(pg + 2u + 4u * l16);
            uint32_t qu = gguf_ld32_u(pu + 2u + 4u * l16);
            float dg = gguf_f16_to_f32(gguf_ld16_u(pg)) * (0.5f + static_cast<float>((pg[66u + ib] >> sc_sh) & 0xFu)) * 0.25f;
            float du = gguf_f16_to_f32(gguf_ld16_u(pu)) * (0.5f + static_cast<float>((pu[66u + ib] >> sc_sh) & 0xFu)) * 0.25f;

            uint32_t xb = (b << 6) + (l16 << 2);
            uint32_t wg0 = qg & 0xFFFFu, wg1 = qg >> 16;
            uint32_t wu0 = qu & 0xFFFFu, wu1 = qu >> 16;
            uint64_t gg0 = GGUF_IQ2XS_GRID[wg0 & 511u];
            uint64_t gu0 = GGUF_IQ2XS_GRID[wu0 & 511u];
            uint64_t gg1 = GGUF_IQ2XS_GRID[wg1 & 511u];
            uint64_t gu1 = GGUF_IQ2XS_GRID[wu1 & 511u];

            float4 x0 = sx4[xb + 0u], x1 = sx4[xb + 1u];
            float sg = gguf_dot8_u8_signed_v5(gg0, gguf_ksigns_parity(wg0 >> 9), x0, x1);
            float su = gguf_dot8_u8_signed_v5(gu0, gguf_ksigns_parity(wu0 >> 9), x0, x1);
            float4 x2 = sx4[xb + 2u], x3 = sx4[xb + 3u];
            sg += gguf_dot8_u8_signed_v5(gg1, gguf_ksigns_parity(wg1 >> 9), x2, x3);
            su += gguf_dot8_u8_signed_v5(gu1, gguf_ksigns_parity(wu1 >> 9), x2, x3);

            acc_g = fmaf(sg, dg, acc_g);
            acc_u = fmaf(su, du, acc_u);
        }
    }

    float g = wave16_sum(acc_g);
    float u = wave16_sum(acc_u);
    if (l16 == 0u) {
        mid[static_cast<size_t>(k_idx) * inter + row] = situ_f32(g * sc, u * sc, gate_cap, up_cap);
    }
}

#define DEFINE_GGUF_W13_DECODE_SPEC(NAME, FMT)                                      \
extern "C" __global__ __launch_bounds__(256) void NAME(                             \
    float* __restrict__ mid,                                                        \
    const float* __restrict__ x,                                                    \
    const uint8_t* __restrict__ layer_exps,                                         \
    const float* __restrict__ scales,                                               \
    const uint32_t* __restrict__ topk_ids,                                          \
    uint64_t expert_stride,                                                         \
    uint32_t hidden,                                                                \
    uint32_t inter,                                                                 \
    float gate_cap,                                                                 \
    float up_cap                                                                    \
) {                                                                                 \
    gguf_w13_decode_spec_body<FMT>(                                                 \
        mid, x, layer_exps, scales, topk_ids,                                       \
        expert_stride, hidden, inter, gate_cap, up_cap                              \
    );                                                                              \
}

DEFINE_GGUF_W13_DECODE_SPEC(smalltide_gguf_moe_w13_decode_iq1s,   19u)
DEFINE_GGUF_W13_DECODE_SPEC(smalltide_gguf_moe_w13_decode_iq2xxs, 16u)
DEFINE_GGUF_W13_DECODE_SPEC(smalltide_gguf_moe_w13_decode_iq2xs,  17u)
DEFINE_GGUF_W13_DECODE_SPEC(smalltide_gguf_moe_w13_decode_iq2s,   22u)
DEFINE_GGUF_W13_DECODE_SPEC(smalltide_gguf_moe_w13_decode_iq3xxs, 18u)
DEFINE_GGUF_W13_DECODE_SPEC(smalltide_gguf_moe_w13_decode_iq3s,  21u)
DEFINE_GGUF_W13_DECODE_SPEC(smalltide_gguf_moe_w13_decode_iq1m,  29u)
#undef DEFINE_GGUF_W13_DECODE_SPEC

// ---------------------------------------------------------------------------
// 2. Format-Specialized Software-Pipelined w2 Decoders (Wave32, 0 VGPR spill)
//    64 rows/block, hardware v_perm_b32 + v_cvt_pk_f32_fp8, 2-block prefetch.
//    Grid: (ceil(hidden / 64), top_k, 1), Block: 256
// ---------------------------------------------------------------------------
template <uint32_t FMT>
__device__ __forceinline__ void gguf_w2_decode_spec_body(
    float* __restrict__ tmp,
    const float* __restrict__ mid,
    const uint8_t* __restrict__ layer_exps,
    const float* __restrict__ scales,
    const uint32_t* __restrict__ topk_ids,
    uint64_t expert_stride,
    uint32_t hidden,
    uint32_t inter
) {
    __shared__ float4 sm4[1152 / 4];
    uint32_t k_idx = blockIdx.y;
    const float4* m4 = reinterpret_cast<const float4*>(mid + static_cast<size_t>(k_idx) * inter);
    for (uint32_t i = threadIdx.x; i < (inter >> 2); i += 256u) {
        sm4[i] = m4[i];
    }
    __syncthreads();

    uint32_t exp_id = topk_ids[k_idx];
    const uint8_t* exp_ptr = layer_exps + static_cast<size_t>(exp_id) * static_cast<size_t>(expert_stride);
    uint32_t row_bytes = gguf_w2_row_bytes(FMT, inter);
    float sc = scales[exp_id];
    uint32_t h_base = blockIdx.x * 64u;

    if constexpr (FMT == 40u) {
        uint32_t l8 = threadIdx.x & 7u;
        uint32_t sub8 = threadIdx.x >> 3;
        uint32_t ha = h_base + sub8 * 2u;
        if (ha >= hidden) return;
        uint32_t hb = (ha + 1u < hidden) ? (ha + 1u) : ha;
        const uint8_t* ra = exp_ptr + static_cast<size_t>(ha) * row_bytes;
        const uint8_t* rb = exp_ptr + static_cast<size_t>(hb) * row_bytes;
        uint32_t n16 = inter >> 4;
        float acc_a = 0.0f, acc_b = 0.0f;

        for (uint32_t s16 = l8; s16 < n16; s16 += 8u) {
            uint32_t blk_idx = s16 >> 2;
            uint32_t sub_idx = s16 & 3u;
            const uint8_t* ba = ra + blk_idx * 36u;
            const uint8_t* bb = rb + blk_idx * 36u;

            float da = gguf_ue4m3_half(ba[sub_idx]);
            uint64_t qa = gguf_ld64_u(ba + 4u + sub_idx * 8u);
            float db = gguf_ue4m3_half(bb[sub_idx]);
            uint64_t qb = gguf_ld64_u(bb + 4u + sub_idx * 8u);

            uint32_t xb = s16 << 2;
            float4 xlo0 = sm4[xb + 0u], xlo1 = sm4[xb + 1u];
            float4 xhi0 = sm4[xb + 2u], xhi1 = sm4[xb + 3u];

            float4 ev0, od0, ev1, od1;
            gguf_fp4x2_x8(static_cast<uint32_t>(qa), ev0, od0);
            gguf_fp4x2_x8(static_cast<uint32_t>(qa >> 32), ev1, od1);
            float sa0 = ev0.x * xlo0.x;
            float sa1 = od0.x * xhi0.x;
            sa0 = fmaf(ev0.y, xlo0.y, sa0); sa1 = fmaf(od0.y, xhi0.y, sa1);
            sa0 = fmaf(ev0.z, xlo0.z, sa0); sa1 = fmaf(od0.z, xhi0.z, sa1);
            sa0 = fmaf(ev0.w, xlo0.w, sa0); sa1 = fmaf(od0.w, xhi0.w, sa1);
            sa0 = fmaf(ev1.x, xlo1.x, sa0); sa1 = fmaf(od1.x, xhi1.x, sa1);
            sa0 = fmaf(ev1.y, xlo1.y, sa0); sa1 = fmaf(od1.y, xhi1.y, sa1);
            sa0 = fmaf(ev1.z, xlo1.z, sa0); sa1 = fmaf(od1.z, xhi1.z, sa1);
            sa0 = fmaf(ev1.w, xlo1.w, sa0); sa1 = fmaf(od1.w, xhi1.w, sa1);
            acc_a = fmaf(sa0 + sa1, da, acc_a);

            gguf_fp4x2_x8(static_cast<uint32_t>(qb), ev0, od0);
            gguf_fp4x2_x8(static_cast<uint32_t>(qb >> 32), ev1, od1);
            float sb0 = ev0.x * xlo0.x;
            float sb1 = od0.x * xhi0.x;
            sb0 = fmaf(ev0.y, xlo0.y, sb0); sb1 = fmaf(od0.y, xhi0.y, sb1);
            sb0 = fmaf(ev0.z, xlo0.z, sb0); sb1 = fmaf(od0.z, xhi0.z, sb1);
            sb0 = fmaf(ev0.w, xlo0.w, sb0); sb1 = fmaf(od0.w, xhi0.w, sb1);
            sb0 = fmaf(ev1.x, xlo1.x, sb0); sb1 = fmaf(od1.x, xhi1.x, sb1);
            sb0 = fmaf(ev1.y, xlo1.y, sb0); sb1 = fmaf(od1.y, xhi1.y, sb1);
            sb0 = fmaf(ev1.z, xlo1.z, sb0); sb1 = fmaf(od1.z, xhi1.z, sb1);
            sb0 = fmaf(ev1.w, xlo1.w, sb0); sb1 = fmaf(od1.w, xhi1.w, sb1);
            acc_b = fmaf(sb0 + sb1, db, acc_b);
        }

        float va = wave8_sum(acc_a) * sc;
        float vb = wave8_sum(acc_b) * sc;
        if (l8 == 0u) {
            tmp[static_cast<size_t>(k_idx) * hidden + ha] = va;
            if (ha + 1u < hidden) tmp[static_cast<size_t>(k_idx) * hidden + ha + 1u] = vb;
        }
    } else if constexpr (FMT == 42u) {
        uint32_t l8 = threadIdx.x & 7u;
        uint32_t sub8 = threadIdx.x >> 3;
        uint32_t ha = h_base + sub8 * 2u;
        if (ha >= hidden) return;
        uint32_t hb = (ha + 1u < hidden) ? (ha + 1u) : ha;
        const uint8_t* ra = exp_ptr + static_cast<size_t>(ha) * row_bytes;
        const uint8_t* rb = exp_ptr + static_cast<size_t>(hb) * row_bytes;
        uint32_t n16 = inter >> 4;
        float acc_a = 0.0f, acc_b = 0.0f;

        for (uint32_t q16 = l8; q16 < n16; q16 += 8u) {
            uint32_t blk_idx = q16 >> 2;
            uint32_t w_idx = q16 & 3u;
            const uint8_t* ba = ra + blk_idx * 18u;
            const uint8_t* bb = rb + blk_idx * 18u;

            float da = gguf_f16_to_f32(gguf_ld16_u(ba));
            uint32_t qa = gguf_ld32_u(ba + 2u + w_idx * 4u);
            float db = gguf_f16_to_f32(gguf_ld16_u(bb));
            uint32_t qb = gguf_ld32_u(bb + 2u + w_idx * 4u);

            uint32_t xb = q16 << 2;
            float4 x0 = sm4[xb + 0u], x1 = sm4[xb + 1u], x2 = sm4[xb + 2u], x3 = sm4[xb + 3u];
            acc_a = fmaf(gguf_q2_0_word_dot(qa, x0, x1, x2, x3), da, acc_a);
            acc_b = fmaf(gguf_q2_0_word_dot(qb, x0, x1, x2, x3), db, acc_b);
        }

        float va = wave8_sum(acc_a) * sc;
        float vb = wave8_sum(acc_b) * sc;
        if (l8 == 0u) {
            tmp[static_cast<size_t>(k_idx) * hidden + ha] = va;
            if (ha + 1u < hidden) tmp[static_cast<size_t>(k_idx) * hidden + ha + 1u] = vb;
        }
    } else if constexpr (FMT == 20u) {
        // IQ4_NL: 18 B / 32, 8 lanes/row, 2 rows/sub8 -> 64 rows/block
        uint32_t l8 = threadIdx.x & 7u;
        uint32_t sub8 = threadIdx.x >> 3;
        uint32_t ha = h_base + sub8 * 2u;
        if (ha >= hidden) return;
        uint32_t hb = (ha + 1u < hidden) ? (ha + 1u) : ha;
        const uint8_t* ra = exp_ptr + static_cast<size_t>(ha) * row_bytes;
        const uint8_t* rb = exp_ptr + static_cast<size_t>(hb) * row_bytes;
        uint32_t n32 = inter >> 5;
        float acc_a = 0.0f, acc_b = 0.0f;
        for (uint32_t b = l8; b < n32; b += 8u) {
            const uint8_t* ba = ra + b * 18u;
            const uint8_t* bb = rb + b * 18u;
            float da = gguf_f16_to_f32(gguf_ld16_u(ba));
            float db = gguf_f16_to_f32(gguf_ld16_u(bb));
            const uint8_t* qsa = ba + 2u;
            const uint8_t* qsb = bb + 2u;
            uint32_t xb = b << 3;
            float sub_a = 0.0f, sub_b = 0.0f;
            #pragma nounroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                uint32_t qwa = gguf_ld_u32(qsa + w * 4u);
                uint32_t qwb = gguf_ld_u32(qsb + w * 4u);
                float4 xlo = sm4[xb + w];
                float4 xhi = sm4[xb + 4u + w];
                sub_a = fmaf(static_cast<float>(GGUF_KVALUES_IQ4NL[(qwa >> 0) & 0xFu]),  xlo.x, sub_a);
                sub_a = fmaf(static_cast<float>(GGUF_KVALUES_IQ4NL[(qwa >> 4) & 0xFu]),  xhi.x, sub_a);
                sub_a = fmaf(static_cast<float>(GGUF_KVALUES_IQ4NL[(qwa >> 8) & 0xFu]),  xlo.y, sub_a);
                sub_a = fmaf(static_cast<float>(GGUF_KVALUES_IQ4NL[(qwa >> 12) & 0xFu]), xhi.y, sub_a);
                sub_a = fmaf(static_cast<float>(GGUF_KVALUES_IQ4NL[(qwa >> 16) & 0xFu]), xlo.z, sub_a);
                sub_a = fmaf(static_cast<float>(GGUF_KVALUES_IQ4NL[(qwa >> 20) & 0xFu]), xhi.z, sub_a);
                sub_a = fmaf(static_cast<float>(GGUF_KVALUES_IQ4NL[(qwa >> 24) & 0xFu]), xlo.w, sub_a);
                sub_a = fmaf(static_cast<float>(GGUF_KVALUES_IQ4NL[(qwa >> 28) & 0xFu]), xhi.w, sub_a);
                sub_b = fmaf(static_cast<float>(GGUF_KVALUES_IQ4NL[(qwb >> 0) & 0xFu]),  xlo.x, sub_b);
                sub_b = fmaf(static_cast<float>(GGUF_KVALUES_IQ4NL[(qwb >> 4) & 0xFu]),  xhi.x, sub_b);
                sub_b = fmaf(static_cast<float>(GGUF_KVALUES_IQ4NL[(qwb >> 8) & 0xFu]),  xlo.y, sub_b);
                sub_b = fmaf(static_cast<float>(GGUF_KVALUES_IQ4NL[(qwb >> 12) & 0xFu]), xhi.y, sub_b);
                sub_b = fmaf(static_cast<float>(GGUF_KVALUES_IQ4NL[(qwb >> 16) & 0xFu]), xlo.z, sub_b);
                sub_b = fmaf(static_cast<float>(GGUF_KVALUES_IQ4NL[(qwb >> 20) & 0xFu]), xhi.z, sub_b);
                sub_b = fmaf(static_cast<float>(GGUF_KVALUES_IQ4NL[(qwb >> 24) & 0xFu]), xlo.w, sub_b);
                sub_b = fmaf(static_cast<float>(GGUF_KVALUES_IQ4NL[(qwb >> 28) & 0xFu]), xhi.w, sub_b);
            }
            acc_a = fmaf(sub_a, da, acc_a);
            acc_b = fmaf(sub_b, db, acc_b);
        }
        float va = wave8_sum(acc_a) * sc;
        float vb = wave8_sum(acc_b) * sc;
        if (l8 == 0u) {
            tmp[static_cast<size_t>(k_idx) * hidden + ha] = va;
            if (ha + 1u < hidden) tmp[static_cast<size_t>(k_idx) * hidden + ha + 1u] = vb;
        }
    } else if constexpr (FMT == 6u) {
        // Q5_0: 22 B / 32, 8 lanes/row, 2 rows/sub8 -> 64 rows/block
        uint32_t l8 = threadIdx.x & 7u;
        uint32_t sub8 = threadIdx.x >> 3;
        uint32_t ha = h_base + sub8 * 2u;
        if (ha >= hidden) return;
        uint32_t hb = (ha + 1u < hidden) ? (ha + 1u) : ha;
        const uint8_t* ra = exp_ptr + static_cast<size_t>(ha) * row_bytes;
        const uint8_t* rb = exp_ptr + static_cast<size_t>(hb) * row_bytes;
        uint32_t n32 = inter >> 5;
        float acc_a = 0.0f, acc_b = 0.0f;
        for (uint32_t b = l8; b < n32; b += 8u) {
            const uint8_t* ba = ra + b * 22u;
            const uint8_t* bb = rb + b * 22u;
            float da = gguf_f16_to_f32(gguf_ld16_u(ba));
            float db = gguf_f16_to_f32(gguf_ld16_u(bb));
            uint32_t qha = gguf_ld_u32(ba + 2u);
            uint32_t qhb = gguf_ld_u32(bb + 2u);
            const uint8_t* qsa = ba + 6u;
            const uint8_t* qsb = bb + 6u;
            uint32_t xb = b << 3;
            float sub_a = 0.0f, sub_b = 0.0f;
            #pragma nounroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                uint32_t qwa = gguf_ld_u32(qsa + w * 4u);
                uint32_t qwb = gguf_ld_u32(qsb + w * 4u);
                uint32_t qha_lo = qha >> (w * 4u), qha_hi = qha >> (16u + w * 4u);
                uint32_t qhb_lo = qhb >> (w * 4u), qhb_hi = qhb >> (16u + w * 4u);
                float4 xlo = sm4[xb + w];
                float4 xhi = sm4[xb + 4u + w];
                sub_a = fmaf(gguf_q50_val((qwa >> 0) & 0xFu,  qha_lo),      xlo.x, sub_a);
                sub_a = fmaf(gguf_q50_val((qwa >> 4) & 0xFu,  qha_hi),      xhi.x, sub_a);
                sub_a = fmaf(gguf_q50_val((qwa >> 8) & 0xFu,  qha_lo >> 1), xlo.y, sub_a);
                sub_a = fmaf(gguf_q50_val((qwa >> 12) & 0xFu, qha_hi >> 1), xhi.y, sub_a);
                sub_a = fmaf(gguf_q50_val((qwa >> 16) & 0xFu, qha_lo >> 2), xlo.z, sub_a);
                sub_a = fmaf(gguf_q50_val((qwa >> 20) & 0xFu, qha_hi >> 2), xhi.z, sub_a);
                sub_a = fmaf(gguf_q50_val((qwa >> 24) & 0xFu, qha_lo >> 3), xlo.w, sub_a);
                sub_a = fmaf(gguf_q50_val((qwa >> 28) & 0xFu, qha_hi >> 3), xhi.w, sub_a);
                sub_b = fmaf(gguf_q50_val((qwb >> 0) & 0xFu,  qhb_lo),      xlo.x, sub_b);
                sub_b = fmaf(gguf_q50_val((qwb >> 4) & 0xFu,  qhb_hi),      xhi.x, sub_b);
                sub_b = fmaf(gguf_q50_val((qwb >> 8) & 0xFu,  qhb_lo >> 1), xlo.y, sub_b);
                sub_b = fmaf(gguf_q50_val((qwb >> 12) & 0xFu, qhb_hi >> 1), xhi.y, sub_b);
                sub_b = fmaf(gguf_q50_val((qwb >> 16) & 0xFu, qhb_lo >> 2), xlo.z, sub_b);
                sub_b = fmaf(gguf_q50_val((qwb >> 20) & 0xFu, qhb_hi >> 2), xhi.z, sub_b);
                sub_b = fmaf(gguf_q50_val((qwb >> 24) & 0xFu, qhb_lo >> 3), xlo.w, sub_b);
                sub_b = fmaf(gguf_q50_val((qwb >> 28) & 0xFu, qhb_hi >> 3), xhi.w, sub_b);
            }
            acc_a = fmaf(sub_a, da, acc_a);
            acc_b = fmaf(sub_b, db, acc_b);
        }
        float va = wave8_sum(acc_a) * sc;
        float vb = wave8_sum(acc_b) * sc;
        if (l8 == 0u) {
            tmp[static_cast<size_t>(k_idx) * hidden + ha] = va;
            if (ha + 1u < hidden) tmp[static_cast<size_t>(k_idx) * hidden + ha + 1u] = vb;
        }
    } else {
        // MXFP4 (39): 4 lanes/row -> 64 rows/block

        uint32_t l4 = threadIdx.x & 3u;
        uint32_t h = h_base + (threadIdx.x >> 2);
        if (h >= hidden) return;
        const uint8_t* rptr = exp_ptr + static_cast<size_t>(h) * row_bytes;
        uint32_t n32 = inter >> 5;
        float acc = 0.0f;

        for (uint32_t b = l4; b < n32; b += 4u) {
            const uint8_t* blk = rptr + b * 17u;
            float d = gguf_e8m0_half(blk[0]);
            uint64_t qlo = gguf_ld64_u(blk + 1u);
            uint64_t qhi = gguf_ld64_u(blk + 9u);
            uint32_t wd[4] = {
                static_cast<uint32_t>(qlo), static_cast<uint32_t>(qlo >> 32),
                static_cast<uint32_t>(qhi), static_cast<uint32_t>(qhi >> 32)
            };
            uint32_t xb = b << 3;
            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll
            for (uint32_t j4 = 0u; j4 < 4u; ++j4) {
                float4 ev, od;
                gguf_fp4x2_x8(wd[j4], ev, od);
                float4 xlo = sm4[xb + j4];
                float4 xhi = sm4[xb + 4u + j4];
                s0 = fmaf(ev.x, xlo.x, s0); s1 = fmaf(od.x, xhi.x, s1);
                s0 = fmaf(ev.y, xlo.y, s0); s1 = fmaf(od.y, xhi.y, s1);
                s0 = fmaf(ev.z, xlo.z, s0); s1 = fmaf(od.z, xhi.z, s1);
                s0 = fmaf(ev.w, xlo.w, s0); s1 = fmaf(od.w, xhi.w, s1);
            }
            acc = fmaf(s0 + s1, d, acc);
        }

        float v = wave4_sum(acc) * sc;
        if (l4 == 0u) {
            tmp[static_cast<size_t>(k_idx) * hidden + h] = v;
        }
    }
}

#define DEFINE_GGUF_W2_DECODE_SPEC(NAME, FMT)                                       \
extern "C" __global__ __launch_bounds__(256) void NAME(                             \
    float* __restrict__ tmp,                                                        \
    const float* __restrict__ mid,                                                  \
    const uint8_t* __restrict__ layer_exps,                                         \
    const float* __restrict__ scales,                                               \
    const uint32_t* __restrict__ topk_ids,                                          \
    uint64_t expert_stride,                                                         \
    uint32_t hidden,                                                                \
    uint32_t inter                                                                  \
) {                                                                                 \
    gguf_w2_decode_spec_body<FMT>(                                                  \
        tmp, mid, layer_exps, scales, topk_ids,                                     \
        expert_stride, hidden, inter                                                \
    );                                                                              \
}

DEFINE_GGUF_W2_DECODE_SPEC(smalltide_gguf_moe_w2_decode_mxfp4, 39u)
DEFINE_GGUF_W2_DECODE_SPEC(smalltide_gguf_moe_w2_decode_nvfp4, 40u)
DEFINE_GGUF_W2_DECODE_SPEC(smalltide_gguf_moe_w2_decode_q20,   42u)
DEFINE_GGUF_W2_DECODE_SPEC(smalltide_gguf_moe_w2_decode_iq4nl, 20u)
DEFINE_GGUF_W2_DECODE_SPEC(smalltide_gguf_moe_w2_decode_q50,   6u)
#undef DEFINE_GGUF_W2_DECODE_SPEC

// ---------------------------------------------------------------------------
// 3. Decode post-reduce (100% resident: no slot_table check, optional sconv + residual)
//    Grid: (ceil(hidden / 256), 1, 1), Block: 256
// ---------------------------------------------------------------------------
extern "C" __global__ void smalltide_gguf_moe_post_decode(
    float* __restrict__ out,
    const float* __restrict__ tmp,            // [top_k, hidden]
    const float* __restrict__ topk_w,         // [top_k]
    uint32_t top_k,
    float* __restrict__ sconv_state,
    const float* __restrict__ sconv_w,
    const float* __restrict__ residual,
    uint32_t hidden
) {
    uint32_t h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= hidden) return;

    float acc = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        acc = fmaf(topk_w[k], tmp[static_cast<size_t>(k) * hidden + h], acc);
    }
    if (sconv_state != nullptr) {
        float s0 = sconv_state[h], s1 = sconv_state[hidden + h], s2 = sconv_state[2u * hidden + h];
        const float4 w = reinterpret_cast<const float4*>(sconv_w)[h];
        float y = fmaf(s0, w.x, fmaf(s1, w.y, fmaf(s2, w.z, acc * w.w)));
        y = (acc + y) * 0.4472135954999579f;
        sconv_state[h] = s1;
        sconv_state[hidden + h] = s2;
        sconv_state[2u * hidden + h] = acc;
        out[h] = residual[h] + y;
    } else {
        out[h] = acc;
    }
}

// ---------------------------------------------------------------------------
// 4. Grouped w13 for batched verify / prefill (BM <= 4 pairs per pass, 128 rows/WG, 0 VGPR spill)
//    work[wi] = {exp_id, pair_start, n_pairs, 0}, pairs[p] = row * 8 + k_idx
//    Grid: (ceil(inter / 128), n_work, 1), Block: 256
// ---------------------------------------------------------------------------
extern "C" __global__ void smalltide_gguf_moe_w13_grouped(
    float* __restrict__ mid,                  // [rows * 8, inter]
    const float* __restrict__ x,              // [rows, hidden]
    const uint8_t* __restrict__ layer_exps,   // [n_exp, expert_stride]
    const float* __restrict__ scales,         // [n_exp]
    const uint32_t* __restrict__ work,        // [n_work, 4]
    const uint32_t* __restrict__ pairs,
    uint32_t ggml_type,
    uint64_t expert_stride,
    uint32_t hidden,
    uint32_t inter,
    float gate_cap,
    float up_cap
) {
    uint32_t wi = blockIdx.y;
    uint32_t exp_id = work[wi * 4u + 0u];
    uint32_t p0     = work[wi * 4u + 1u];
    uint32_t np     = work[wi * 4u + 2u];
    if (np == 0u) return;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r_start = blockIdx.x * 128u;
    uint32_t r_end = (r_start + 128u < inter) ? (r_start + 128u) : inter;

    const uint8_t* exp_ptr = layer_exps + static_cast<size_t>(exp_id) * static_cast<size_t>(expert_stride);
    uint32_t row_bytes = gguf_w13_row_bytes(ggml_type, hidden);
    float sc = scales[exp_id];

    __shared__ float sx0[2304];
    __shared__ float sx1[2304];
    __shared__ float sx2[2304];
    __shared__ float sx3[2304];

    for (uint32_t base = 0u; base < np; base += 4u) {
        uint32_t bm = (np - base < 4u) ? (np - base) : 4u;
        uint32_t pr0 = (pairs[p0 + base + 0u] >> 3);
        uint32_t pr1 = (bm > 1u) ? (pairs[p0 + base + 1u] >> 3) : 0u;
        uint32_t pr2 = (bm > 2u) ? (pairs[p0 + base + 2u] >> 3) : 0u;
        uint32_t pr3 = (bm > 3u) ? (pairs[p0 + base + 3u] >> 3) : 0u;

        for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
            sx0[i] = x[static_cast<size_t>(pr0) * hidden + i];
            if (bm > 1u) sx1[i] = x[static_cast<size_t>(pr1) * hidden + i];
            if (bm > 2u) sx2[i] = x[static_cast<size_t>(pr2) * hidden + i];
            if (bm > 3u) sx3[i] = x[static_cast<size_t>(pr3) * hidden + i];
        }
        __syncthreads();

        if (bm == 1u) {
            uint32_t pa0 = pairs[p0 + base + 0u];
            for (uint32_t r = r_start + warp; r < r_end; r += 8u) {
                const uint8_t* wg = exp_ptr + static_cast<size_t>(r) * row_bytes;
                const uint8_t* wu = exp_ptr + static_cast<size_t>(r + inter) * row_bytes;
                float g0 = gguf_w13_row_dot(ggml_type, wg, sx0, hidden, lane) * sc;
                float u0 = gguf_w13_row_dot(ggml_type, wu, sx0, hidden, lane) * sc;
                if (lane == 0u) mid[static_cast<size_t>(pa0) * inter + r] = situ_f32(g0, u0, gate_cap, up_cap);
            }
        } else {
            uint32_t pa0 = pairs[p0 + base + 0u];
            uint32_t pa1 = pairs[p0 + base + 1u];
            uint32_t pa2 = (bm > 2u) ? pairs[p0 + base + 2u] : 0u;
            uint32_t pa3 = (bm > 3u) ? pairs[p0 + base + 3u] : 0u;
            const float* px2 = (bm > 2u) ? sx2 : sx0;
            const float* px3 = (bm > 3u) ? sx3 : sx0;
            for (uint32_t r = r_start + warp; r < r_end; r += 8u) {
                const uint8_t* wg = exp_ptr + static_cast<size_t>(r) * row_bytes;
                const uint8_t* wu = exp_ptr + static_cast<size_t>(r + inter) * row_bytes;
                float4 gv = gguf_w13_row_dot4(ggml_type, wg, sx0, sx1, px2, px3, hidden, lane);
                float4 uv = gguf_w13_row_dot4(ggml_type, wu, sx0, sx1, px2, px3, hidden, lane);
                if (lane == 0u) {
                    mid[static_cast<size_t>(pa0) * inter + r] = situ_f32(gv.x * sc, uv.x * sc, gate_cap, up_cap);
                    mid[static_cast<size_t>(pa1) * inter + r] = situ_f32(gv.y * sc, uv.y * sc, gate_cap, up_cap);
                    if (bm > 2u) mid[static_cast<size_t>(pa2) * inter + r] = situ_f32(gv.z * sc, uv.z * sc, gate_cap, up_cap);
                    if (bm > 3u) mid[static_cast<size_t>(pa3) * inter + r] = situ_f32(gv.w * sc, uv.w * sc, gate_cap, up_cap);
                }
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 5. Grouped w2 for batched verify / prefill (BM <= 4 pairs per pass, 128 rows/WG, 0 VGPR spill)
//    Grid: (ceil(hidden / 128), n_work, 1), Block: 256
// ---------------------------------------------------------------------------
extern "C" __global__ void smalltide_gguf_moe_w2_grouped(
    float* __restrict__ tmp,                  // [rows * 8, hidden]
    const float* __restrict__ mid,            // [rows * 8, inter]
    const uint8_t* __restrict__ layer_exps,   // [n_exp, expert_stride]
    const float* __restrict__ scales,         // [n_exp]
    const uint32_t* __restrict__ work,        // [n_work, 4]
    const uint32_t* __restrict__ pairs,
    uint32_t ggml_type,
    uint64_t expert_stride,
    uint32_t hidden,
    uint32_t inter
) {
    uint32_t wi = blockIdx.y;
    uint32_t exp_id = work[wi * 4u + 0u];
    uint32_t p0     = work[wi * 4u + 1u];
    uint32_t np     = work[wi * 4u + 2u];
    if (np == 0u) return;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t h_start = blockIdx.x * 128u;
    uint32_t h_end = (h_start + 128u < hidden) ? (h_start + 128u) : hidden;

    const uint8_t* exp_ptr = layer_exps + static_cast<size_t>(exp_id) * static_cast<size_t>(expert_stride);
    uint32_t row_bytes = gguf_w2_row_bytes(ggml_type, inter);
    float sc = scales[exp_id];

    __shared__ float sm0[1152];
    __shared__ float sm1[1152];
    __shared__ float sm2[1152];
    __shared__ float sm3[1152];

    for (uint32_t base = 0u; base < np; base += 4u) {
        uint32_t bm = (np - base < 4u) ? (np - base) : 4u;
        uint32_t pa0 = pairs[p0 + base + 0u];
        uint32_t pa1 = (bm > 1u) ? pairs[p0 + base + 1u] : 0u;
        uint32_t pa2 = (bm > 2u) ? pairs[p0 + base + 2u] : 0u;
        uint32_t pa3 = (bm > 3u) ? pairs[p0 + base + 3u] : 0u;

        for (uint32_t i = threadIdx.x; i < inter; i += blockDim.x) {
            sm0[i] = mid[static_cast<size_t>(pa0) * inter + i];
            if (bm > 1u) sm1[i] = mid[static_cast<size_t>(pa1) * inter + i];
            if (bm > 2u) sm2[i] = mid[static_cast<size_t>(pa2) * inter + i];
            if (bm > 3u) sm3[i] = mid[static_cast<size_t>(pa3) * inter + i];
        }
        __syncthreads();

        if (bm == 1u) {
            for (uint32_t h = h_start + warp; h < h_end; h += 8u) {
                const uint8_t* w2 = exp_ptr + static_cast<size_t>(h) * row_bytes;
                float v0 = gguf_w2_row_dot(ggml_type, w2, sm0, inter, lane) * sc;
                if (lane == 0u) tmp[static_cast<size_t>(pa0) * hidden + h] = v0;
            }
        } else {
            const float* pm2 = (bm > 2u) ? sm2 : sm0;
            const float* pm3 = (bm > 3u) ? sm3 : sm0;
            for (uint32_t h = h_start + warp; h < h_end; h += 8u) {
                const uint8_t* w2 = exp_ptr + static_cast<size_t>(h) * row_bytes;
                float4 vv = gguf_w2_row_dot4(ggml_type, w2, sm0, sm1, pm2, pm3, inter, lane);
                if (lane == 0u) {
                    tmp[static_cast<size_t>(pa0) * hidden + h] = vv.x * sc;
                    tmp[static_cast<size_t>(pa1) * hidden + h] = vv.y * sc;
                    if (bm > 2u) tmp[static_cast<size_t>(pa2) * hidden + h] = vv.z * sc;
                    if (bm > 3u) tmp[static_cast<size_t>(pa3) * hidden + h] = vv.w * sc;
                }
            }
        }
        __syncthreads();
    }
}
