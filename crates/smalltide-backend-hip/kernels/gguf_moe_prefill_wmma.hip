// GGUF UD-Q2_K_XL WMMA Prefill MoE Kernels v3 for RDNA 4 (gfx1200, Wave32, 0 VGPR spill)
// 100% MIT/Apache-2.0.
//
// Key RDNA 4 (gfx1200 / Navi 44) optimizations:
//   1. Coalesced 128-bit non-temporal (__builtin_nontemporal_load -> TH_LOAD_NT) cooperative
//      loading of contiguous expert weight rows into LDS once per workgroup -> eliminates
//      strided weight cache-line waste & keeps 32 KB L1 / 4 MB L2 clean for x16 + IQ grids.
//   2. IQ grid tables stay in clean 32 KB L1/L2 (zero per-WG 16 KB LDS copy overhead, zero LDS
//      bank conflicts, doubles WG/WGP occupancy from 4 to 6-8), with all 4 sub-step LUT loads
//      (g0..g3) prefetched together per 64-elem block.
//   3. Exact parity formula for KSIGNS_IQ2XS: x | ((__popc(x) & 1u) << 7) -> 1 VALU op, 0 memory.
//   4. Branchless packed-FP16 sign XOR in IQ2 decode -> zero v_cmp_eq / v_cndmask stalls.
//   5. Overlapped pipeline: issue unconditional global_load_b128 activation loads BEFORE weight
//      dequantization so L1/L2 activation latency hides completely behind dequant VALU.
//   6. 4-warp (128-thread) 2N x 2K Split-K workgroups -> balanced even on small np, high wave
//      residency, union-aliased Split-K reduction in LDS (0 extra LDS bytes).
//
// Uses RDNA 4 native 16x16x16 FP16->FP32 matrix core instruction:
//   __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c)
// where a, b are ext_vector_type(8) _Float16 and c is ext_vector_type(8) float.

typedef _Float16 gguf_half8 __attribute__((ext_vector_type(8)));
typedef float    gguf_float8 __attribute__((ext_vector_type(8)));
typedef uint32_t gguf_u32x4 __attribute__((ext_vector_type(4)));

#define GGUF_MOE_PAIRS_M64 64u

__device__ __forceinline__ gguf_half8 gguf_as_half8(uint4 v) {
    return __builtin_bit_cast(gguf_half8, v);
}

__device__ __forceinline__ uint16_t gguf_wmma_ld_u16(const uint8_t* p) {
    uint16_t v;
    __builtin_memcpy(&v, p, 2);
    return v;
}

__device__ __forceinline__ uint32_t gguf_wmma_ld_u32(const uint8_t* p) {
    uint32_t v;
    __builtin_memcpy(&v, p, 4);
    return v;
}

// Exact bit-for-bit equivalent of GGUF_KSIGNS_IQ2XS[x & 127]: even-parity bit 7
__device__ __forceinline__ uint32_t gguf_ksigns_iq2xs(uint32_t x7) {
    return x7 | ((__popc(x7) & 1u) << 7);
}

// Convert two u32 grid entries (IQ3_XXS / IQ3_S, 4 bytes each) to half8 (8 halfs) with sign bits
__device__ __forceinline__ gguf_half8 gguf_iq3_to_half8(uint32_t g1, uint32_t g2, uint32_t s8, float db) {
    gguf_half8 r;
    r[0] = static_cast<_Float16>(static_cast<float>(g1 & 0xFFu) * db * ((s8 & 1u) ? -1.0f : 1.0f));
    r[1] = static_cast<_Float16>(static_cast<float>((g1 >> 8) & 0xFFu) * db * ((s8 & 2u) ? -1.0f : 1.0f));
    r[2] = static_cast<_Float16>(static_cast<float>((g1 >> 16) & 0xFFu) * db * ((s8 & 4u) ? -1.0f : 1.0f));
    r[3] = static_cast<_Float16>(static_cast<float>((g1 >> 24) & 0xFFu) * db * ((s8 & 8u) ? -1.0f : 1.0f));
    r[4] = static_cast<_Float16>(static_cast<float>(g2 & 0xFFu) * db * ((s8 & 16u) ? -1.0f : 1.0f));
    r[5] = static_cast<_Float16>(static_cast<float>((g2 >> 8) & 0xFFu) * db * ((s8 & 32u) ? -1.0f : 1.0f));
    r[6] = static_cast<_Float16>(static_cast<float>((g2 >> 16) & 0xFFu) * db * ((s8 & 64u) ? -1.0f : 1.0f));
    r[7] = static_cast<_Float16>(static_cast<float>((g2 >> 24) & 0xFFu) * db * ((s8 & 128u) ? -1.0f : 1.0f));
    return r;
}

// 8 signed int8 grid bytes in {-1, 0, +1} -> (val * dl + d_off) as gguf_half8 (IQ1_S)
__device__ __forceinline__ gguf_half8 gguf_iq1s_to_half8(uint64_t g, float dl, float d_off) {
    uint32_t glo = static_cast<uint32_t>(g);
    uint32_t ghi = static_cast<uint32_t>(g >> 32);
    gguf_half8 b;
    b[0] = static_cast<_Float16>(fmaf(static_cast<float>(static_cast<int8_t>(glo & 0xFFu)),         dl, d_off));
    b[1] = static_cast<_Float16>(fmaf(static_cast<float>(static_cast<int8_t>((glo >> 8) & 0xFFu)),  dl, d_off));
    b[2] = static_cast<_Float16>(fmaf(static_cast<float>(static_cast<int8_t>((glo >> 16) & 0xFFu)), dl, d_off));
    b[3] = static_cast<_Float16>(fmaf(static_cast<float>(static_cast<int8_t>((glo >> 24) & 0xFFu)), dl, d_off));
    b[4] = static_cast<_Float16>(fmaf(static_cast<float>(static_cast<int8_t>(ghi & 0xFFu)),         dl, d_off));
    b[5] = static_cast<_Float16>(fmaf(static_cast<float>(static_cast<int8_t>((ghi >> 8) & 0xFFu)),  dl, d_off));
    b[6] = static_cast<_Float16>(fmaf(static_cast<float>(static_cast<int8_t>((ghi >> 16) & 0xFFu)), dl, d_off));
    b[7] = static_cast<_Float16>(fmaf(static_cast<float>(static_cast<int8_t>((ghi >> 24) & 0xFFu)), dl, d_off));
    return b;
}

// 8 unsigned grid bytes with 8 sign bits * db -> gguf_half8 (IQ2_XXS / IQ2_XS / IQ2_S)
// Fuses byte*db -> f16 directly via hardware v_fma_mixlo/hi_f16, then flips signs via 4x v_xor_b32!
__device__ __forceinline__ gguf_half8 gguf_iq2_to_half8(uint64_t g, uint32_t signs, float db) {
    uint32_t glo = static_cast<uint32_t>(g);
    uint32_t ghi = static_cast<uint32_t>(g >> 32);
    gguf_half8 b;
    b[0] = static_cast<_Float16>(static_cast<float>(glo & 0xFFu) * db);
    b[1] = static_cast<_Float16>(static_cast<float>((glo >> 8) & 0xFFu) * db);
    b[2] = static_cast<_Float16>(static_cast<float>((glo >> 16) & 0xFFu) * db);
    b[3] = static_cast<_Float16>(static_cast<float>((glo >> 24) & 0xFFu) * db);
    b[4] = static_cast<_Float16>(static_cast<float>(ghi & 0xFFu) * db);
    b[5] = static_cast<_Float16>(static_cast<float>((ghi >> 8) & 0xFFu) * db);
    b[6] = static_cast<_Float16>(static_cast<float>((ghi >> 16) & 0xFFu) * db);
    b[7] = static_cast<_Float16>(static_cast<float>((ghi >> 24) & 0xFFu) * db);
    uint4 pk = __builtin_bit_cast(uint4, b);
    pk.x ^= ((signs & 0x01u) << 15) | ((signs & 0x02u) << 30);
    pk.y ^= ((signs & 0x04u) << 13) | ((signs & 0x08u) << 28);
    pk.z ^= ((signs & 0x10u) << 11) | ((signs & 0x20u) << 26);
    pk.w ^= ((signs & 0x40u) << 9)  | ((signs & 0x80u) << 24);
    return gguf_as_half8(pk);
}

// Pack two float4s * scale -> gguf_half8 (MXFP4 / NVFP4 via hardware e2m1x8)
__device__ __forceinline__ gguf_half8 gguf_f4x2_to_half8(float4 a, float4 c, float s) {
    gguf_half8 b;
    b[0] = static_cast<_Float16>(a.x * s);
    b[1] = static_cast<_Float16>(a.y * s);
    b[2] = static_cast<_Float16>(a.z * s);
    b[3] = static_cast<_Float16>(a.w * s);
    b[4] = static_cast<_Float16>(c.x * s);
    b[5] = static_cast<_Float16>(c.y * s);
    b[6] = static_cast<_Float16>(c.z * s);
    b[7] = static_cast<_Float16>(c.w * s);
    return b;
}

// 8 consecutive 2-bit values in low 16 bits of qw: (q - 1) * d -> gguf_half8 (Q2_0)
__device__ __forceinline__ gguf_half8 gguf_q20_to_half8(uint32_t qw16, float d, float neg_d) {
    gguf_half8 b;
    b[0] = static_cast<_Float16>(fmaf(static_cast<float>((qw16 >> 0)  & 3u), d, neg_d));
    b[1] = static_cast<_Float16>(fmaf(static_cast<float>((qw16 >> 2)  & 3u), d, neg_d));
    b[2] = static_cast<_Float16>(fmaf(static_cast<float>((qw16 >> 4)  & 3u), d, neg_d));
    b[3] = static_cast<_Float16>(fmaf(static_cast<float>((qw16 >> 6)  & 3u), d, neg_d));
    b[4] = static_cast<_Float16>(fmaf(static_cast<float>((qw16 >> 8)  & 3u), d, neg_d));
    b[5] = static_cast<_Float16>(fmaf(static_cast<float>((qw16 >> 10) & 3u), d, neg_d));
    b[6] = static_cast<_Float16>(fmaf(static_cast<float>((qw16 >> 12) & 3u), d, neg_d));
    b[7] = static_cast<_Float16>(fmaf(static_cast<float>((qw16 >> 14) & 3u), d, neg_d));
    return b;
}

// 8 values from two 32-bit nibble words + 8-bit qh slice -> gguf_half8 (Q5_0)
__device__ __forceinline__ gguf_half8 gguf_q50_to_half8(uint32_t qa, uint32_t qb, uint32_t qh8, uint32_t shift, float d) {
    gguf_half8 b;
    b[0] = static_cast<_Float16>(static_cast<float>(static_cast<int32_t>(((qa >> (0u  + shift)) & 0xFu) | (((qh8 >> 0u) & 1u) << 4)) - 16) * d);
    b[1] = static_cast<_Float16>(static_cast<float>(static_cast<int32_t>(((qa >> (8u  + shift)) & 0xFu) | (((qh8 >> 1u) & 1u) << 4)) - 16) * d);
    b[2] = static_cast<_Float16>(static_cast<float>(static_cast<int32_t>(((qa >> (16u + shift)) & 0xFu) | (((qh8 >> 2u) & 1u) << 4)) - 16) * d);
    b[3] = static_cast<_Float16>(static_cast<float>(static_cast<int32_t>(((qa >> (24u + shift)) & 0xFu) | (((qh8 >> 3u) & 1u) << 4)) - 16) * d);
    b[4] = static_cast<_Float16>(static_cast<float>(static_cast<int32_t>(((qb >> (0u  + shift)) & 0xFu) | (((qh8 >> 4u) & 1u) << 4)) - 16) * d);
    b[5] = static_cast<_Float16>(static_cast<float>(static_cast<int32_t>(((qb >> (8u  + shift)) & 0xFu) | (((qh8 >> 5u) & 1u) << 4)) - 16) * d);
    b[6] = static_cast<_Float16>(static_cast<float>(static_cast<int32_t>(((qb >> (16u + shift)) & 0xFu) | (((qh8 >> 6u) & 1u) << 4)) - 16) * d);
    b[7] = static_cast<_Float16>(static_cast<float>(static_cast<int32_t>(((qb >> (24u + shift)) & 0xFu) | (((qh8 >> 7u) & 1u) << 4)) - 16) * d);
    return b;
}

// Split activation load and WMMA execution so global_load_b128 overlaps weight dequant VALU!
template <uint32_t MG>
__device__ __forceinline__ void gguf_wmma_load_mg(
    const _Float16* __restrict__ base_a,
    uint32_t o0, uint32_t o1, uint32_t o2, uint32_t o3,
    uint32_t k_elem,
    uint4& a0, uint4& a1, uint4& a2, uint4& a3
) {
    a0 = *reinterpret_cast<const uint4*>(base_a + static_cast<size_t>(o0) + k_elem);
    if constexpr (MG >= 2u) a1 = *reinterpret_cast<const uint4*>(base_a + static_cast<size_t>(o1) + k_elem);
    if constexpr (MG >= 3u) a2 = *reinterpret_cast<const uint4*>(base_a + static_cast<size_t>(o2) + k_elem);
    if constexpr (MG >= 4u) a3 = *reinterpret_cast<const uint4*>(base_a + static_cast<size_t>(o3) + k_elem);
}

template <uint32_t MG>
__device__ __forceinline__ void gguf_wmma_exec_mg(
    uint4 a0, uint4 a1, uint4 a2, uint4 a3,
    uint32_t mask_last,
    gguf_half8 b,
    gguf_float8& c0, gguf_float8& c1, gguf_float8& c2, gguf_float8& c3
) {
    if constexpr (MG == 1u) {
        a0.x &= mask_last; a0.y &= mask_last; a0.z &= mask_last; a0.w &= mask_last;
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(gguf_as_half8(a0), b, c0);
    } else if constexpr (MG == 2u) {
        a1.x &= mask_last; a1.y &= mask_last; a1.z &= mask_last; a1.w &= mask_last;
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(gguf_as_half8(a0), b, c0);
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(gguf_as_half8(a1), b, c1);
    } else if constexpr (MG == 3u) {
        a2.x &= mask_last; a2.y &= mask_last; a2.z &= mask_last; a2.w &= mask_last;
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(gguf_as_half8(a0), b, c0);
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(gguf_as_half8(a1), b, c1);
        c2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(gguf_as_half8(a2), b, c2);
    } else {
        a3.x &= mask_last; a3.y &= mask_last; a3.z &= mask_last; a3.w &= mask_last;
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(gguf_as_half8(a0), b, c0);
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(gguf_as_half8(a1), b, c1);
        c2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(gguf_as_half8(a2), b, c2);
        c3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(gguf_as_half8(a3), b, c3);
    }
}

// ---------------------------------------------------------------------------
// 0. GPU-side MoE grouping for 100%-VRAM GGUF prefill (up to 1024 rows / 8192 pairs)
//    Splits each expert's pairs into chunks of up to 64 (matching M64 WMMA work items).
//    Eliminates 48x memcpy_d2h_sync + host grouping + H2D descriptor upload per chunk.
//    Grid: (1, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void smalltide_gguf_moe_group_rows_m64(
    uint32_t* __restrict__ work,
    uint32_t* __restrict__ pairs,
    const uint32_t* __restrict__ route,
    uint32_t rows,
    uint32_t max_work
) {
    __shared__ uint8_t s_pe[8192];
    __shared__ uint32_t s_cnt[128], s_nw[128], s_wi[128], s_off[128];
    __shared__ uint32_t s_tot_nw;

    uint32_t tid = threadIdx.x;
    uint32_t np_total = rows * 8u;

    if (tid < 128u) s_cnt[tid] = 0u;
    __syncthreads();

    for (uint32_t p = tid; p < np_total; p += blockDim.x) {
        uint32_t e = route[(p >> 3) * 16u + (p & 7u)] & 127u;
        s_pe[p] = static_cast<uint8_t>(e);
        atomicAdd(&s_cnt[e], 1u);
    }
    __syncthreads();

    if (tid < 128u) {
        s_nw[tid] = (s_cnt[tid] + 63u) >> 6;
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t wsum = 0u, osum = 0u;
        for (uint32_t e = 0u; e < 128u; ++e) {
            s_wi[e] = wsum;
            s_off[e] = osum;
            wsum += s_nw[e];
            osum += s_cnt[e];
        }
        s_tot_nw = wsum;
    }
    __syncthreads();

    if (tid < 128u && s_nw[tid] > 0u) {
        uint32_t cnt = s_cnt[tid];
        uint32_t off = s_off[tid];
        uint32_t wi0 = s_wi[tid];
        uint32_t nw  = s_nw[tid];
        uint32_t j = 0u;
        for (uint32_t q = 0u; q < np_total; ++q) {
            if (static_cast<uint32_t>(s_pe[q]) == tid) {
                pairs[off + j++] = q;
            }
        }
        for (uint32_t ch = 0u; ch < nw; ++ch) {
            uint32_t wi = wi0 + ch;
            uint32_t c0 = ch * 64u;
            uint32_t cn = (cnt - c0 < 64u) ? (cnt - c0) : 64u;
            work[wi * 4u + 0u] = tid;
            work[wi * 4u + 1u] = off + c0;
            work[wi * 4u + 2u] = cn;
            work[wi * 4u + 3u] = 0u;
        }
    }

    for (uint32_t wi = s_tot_nw + tid; wi < max_work; wi += blockDim.x) {
        work[wi * 4u + 0u] = 0u;
        work[wi * 4u + 1u] = 0u;
        work[wi * 4u + 2u] = 0u;
        work[wi * 4u + 3u] = 0u;
    }
}

// Helper to write one MG tile of w13 (gate/up shuffle + SiTU) to mid16
__device__ __forceinline__ void gguf_w13_store_tile(
    _Float16* __restrict__ mid16,
    const uint32_t* s_pairs,
    uint32_t np,
    gguf_float8 cv,
    float sc,
    uint32_t g_idx,
    uint32_t r,
    uint32_t l,
    uint32_t inter,
    float gate_cap,
    float up_cap
) {
    uint32_t kh = l >> 4;
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        float gval = cv[i] * sc;
        float uval = __shfl_xor(cv[i], 1, 32) * sc;
        uint32_t mm = 16u * g_idx + kh * 8u + i;
        if ((l & 1u) == 0u && mm < np && r < inter) {
            mid16[static_cast<size_t>(s_pairs[mm]) * inter + r] =
                static_cast<_Float16>(situ_f32(gval, uval, gate_cap, up_cap));
        }
    }
}

// ---------------------------------------------------------------------------
// 1. WMMA Grouped w13 v3: 128 threads (2N x 2K Split-K), coalesced TH_LOAD_NT LDS weights,
//    L1-resident IQ grid tables with 4-way prefetch + overlapped x16 loads.
//    Grid: (ceil(inter / 16), n_work, 1), Block: (128, 1, 1)
// ---------------------------------------------------------------------------
template <uint32_t FMT> struct GgufW13Traits;
template <> struct GgufW13Traits<19u> { static constexpr uint32_t BLK_B = 50u; };
template <> struct GgufW13Traits<29u> { static constexpr uint32_t BLK_B = 56u; };
template <> struct GgufW13Traits<16u> { static constexpr uint32_t BLK_B = 66u; };
template <> struct GgufW13Traits<17u> { static constexpr uint32_t BLK_B = 74u; };
template <> struct GgufW13Traits<22u> { static constexpr uint32_t BLK_B = 82u; };
template <> struct GgufW13Traits<18u> { static constexpr uint32_t BLK_B = 98u; };
template <> struct GgufW13Traits<21u> { static constexpr uint32_t BLK_B = 110u; };

template <uint32_t FMT, uint32_t MG>
__device__ __forceinline__ void gguf_w13_wmma_m64_body(
    _Float16* __restrict__ mid16,
    const _Float16* __restrict__ x16,
    const uint32_t* s_pairs,
    float (*s_red)[32][32],
    uint32_t np,
    const uint8_t* w_row_lds,
    float sc,
    uint32_t r,
    uint32_t warp_n,
    uint32_t warp_k,
    uint32_t l,
    uint32_t hidden,
    uint32_t inter,
    float gate_cap,
    float up_cap
) {
    uint32_t nl = l & 15u;
    uint32_t kh = l >> 4;

    uint32_t m_last = 16u * (MG - 1u) + nl;
    uint32_t mask_last = (m_last < np) ? 0xFFFFFFFFu : 0u;

    uint32_t o0 = (MG > 1u || nl < np) ? (s_pairs[nl] >> 3) * hidden : 0u;
    uint32_t o1 = (MG >= 2u && (MG > 2u || 16u + nl < np)) ? (s_pairs[16u + nl] >> 3) * hidden : 0u;
    uint32_t o2 = (MG >= 3u && (MG > 3u || 32u + nl < np)) ? (s_pairs[32u + nl] >> 3) * hidden : 0u;
    uint32_t o3 = (MG >= 4u && (48u + nl < np))            ? (s_pairs[48u + nl] >> 3) * hidden : 0u;

    gguf_float8 c0 = {}, c1 = {}, c2 = {}, c3 = {};

    uint32_t n64 = hidden >> 6;
    uint32_t p_mid = n64 >> 1;
    uint32_t p_start = warp_k ? p_mid : 0u;
    uint32_t p_end   = warp_k ? n64   : p_mid;

    if constexpr (FMT == 19u) {
        // IQ1_S: 50 B / 256
        #pragma nounroll
        for (uint32_t p64 = p_start; p64 < p_end; ++p64) {
            uint32_t blk_idx = p64 >> 2;
            uint32_t ib = ((p64 & 3u) << 1) + kh;
            const uint8_t* blk = w_row_lds + blk_idx * 50u;
            float d = gguf_f16_to_f32(gguf_wmma_ld_u16(blk));
            uint16_t qh = gguf_wmma_ld_u16(blk + 34u + 2u * ib);
            float dl = d * static_cast<float>(2u * ((qh >> 12) & 7u) + 1u);
            float d_off = ((qh & 0x8000u) ? -0.125f : 0.125f) * dl;
            uint32_t qs4 = gguf_wmma_ld_u32(blk + 2u + 4u * ib);
            uint32_t qh32 = static_cast<uint32_t>(qh);
            // Prefetch all 4 64-bit grid entries together in one L1/L2 memory clause
            uint64_t g0 = GGUF_IQ1S_GRID[(qs4 & 0xFFu)          | ((qh32 & 7u) << 8)];
            uint64_t g1 = GGUF_IQ1S_GRID[((qs4 >> 8) & 0xFFu)   | (((qh32 >> 3) & 7u) << 8)];
            uint64_t g2 = GGUF_IQ1S_GRID[((qs4 >> 16) & 0xFFu)  | (((qh32 >> 6) & 7u) << 8)];
            uint64_t g3 = GGUF_IQ1S_GRID[((qs4 >> 24) & 0xFFu)  | (((qh32 >> 9) & 7u) << 8)];
            uint32_t k_sub = (blk_idx << 8) + (ib << 5);
            uint4 a0, a1, a2, a3;

            gguf_wmma_load_mg<MG>(x16, o0, o1, o2, o3, k_sub + 0u, a0, a1, a2, a3);
            gguf_half8 b0 = gguf_iq1s_to_half8(g0, dl, d_off);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b0, c0, c1, c2, c3);

            gguf_wmma_load_mg<MG>(x16, o0, o1, o2, o3, k_sub + 8u, a0, a1, a2, a3);
            gguf_half8 b1 = gguf_iq1s_to_half8(g1, dl, d_off);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b1, c0, c1, c2, c3);

            gguf_wmma_load_mg<MG>(x16, o0, o1, o2, o3, k_sub + 16u, a0, a1, a2, a3);
            gguf_half8 b2 = gguf_iq1s_to_half8(g2, dl, d_off);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b2, c0, c1, c2, c3);

            gguf_wmma_load_mg<MG>(x16, o0, o1, o2, o3, k_sub + 24u, a0, a1, a2, a3);
            gguf_half8 b3 = gguf_iq1s_to_half8(g3, dl, d_off);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b3, c0, c1, c2, c3);
        }
    } else if constexpr (FMT == 29u) {
        // IQ1_M: 56 B / 256 (32B qs + 16B qh + 8B scales)
        #pragma nounroll
        for (uint32_t p64 = p_start; p64 < p_end; ++p64) {
            uint32_t blk_idx = p64 >> 2;
            uint32_t ib = ((p64 & 3u) << 1) + kh;
            const uint8_t* blk = w_row_lds + blk_idx * 56u;
            uint16_t sc0 = gguf_wmma_ld_u16(blk + 48u);
            uint16_t sc1 = gguf_wmma_ld_u16(blk + 50u);
            uint16_t sc2 = gguf_wmma_ld_u16(blk + 52u);
            uint16_t sc3 = gguf_wmma_ld_u16(blk + 54u);
            uint16_t d_bits = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
            float d = gguf_f16_to_f32(d_bits);
            uint16_t s16 = gguf_wmma_ld_u16(blk + 48u + 2u * (ib >> 1));
            uint32_t sh = 6u * (ib & 1u);
            float dl1 = d * static_cast<float>(2u * ((s16 >> sh) & 7u) + 1u);
            float dl2 = d * static_cast<float>(2u * ((s16 >> (sh + 3u)) & 7u) + 1u);
            uint32_t qh0 = blk[32u + 2u * ib];
            uint32_t qh1 = blk[32u + 2u * ib + 1u];
            uint32_t qs4 = gguf_wmma_ld_u32(blk + 4u * ib);
            uint64_t g0 = GGUF_IQ1S_GRID[(qs4 & 0xFFu)          | ((qh0 & 7u) << 8)];
            uint64_t g1 = GGUF_IQ1S_GRID[((qs4 >> 8) & 0xFFu)   | (((qh0 >> 4) & 7u) << 8)];
            uint64_t g2 = GGUF_IQ1S_GRID[((qs4 >> 16) & 0xFFu)  | ((qh1 & 7u) << 8)];
            uint64_t g3 = GGUF_IQ1S_GRID[((qs4 >> 24) & 0xFFu)  | (((qh1 >> 4) & 7u) << 8)];
            uint32_t k_sub = (blk_idx << 8) + (ib << 5);
            uint4 a0, a1, a2, a3;

            gguf_wmma_load_mg<MG>(x16, o0, o1, o2, o3, k_sub + 0u, a0, a1, a2, a3);
            gguf_half8 b0 = gguf_iq1s_to_half8(g0, dl1, ((qh0 & 0x08u) ? -0.125f : 0.125f) * dl1);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b0, c0, c1, c2, c3);

            gguf_wmma_load_mg<MG>(x16, o0, o1, o2, o3, k_sub + 8u, a0, a1, a2, a3);
            gguf_half8 b1 = gguf_iq1s_to_half8(g1, dl1, ((qh0 & 0x80u) ? -0.125f : 0.125f) * dl1);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b1, c0, c1, c2, c3);

            gguf_wmma_load_mg<MG>(x16, o0, o1, o2, o3, k_sub + 16u, a0, a1, a2, a3);
            gguf_half8 b2 = gguf_iq1s_to_half8(g2, dl2, ((qh1 & 0x08u) ? -0.125f : 0.125f) * dl2);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b2, c0, c1, c2, c3);

            gguf_wmma_load_mg<MG>(x16, o0, o1, o2, o3, k_sub + 24u, a0, a1, a2, a3);
            gguf_half8 b3 = gguf_iq1s_to_half8(g3, dl2, ((qh1 & 0x80u) ? -0.125f : 0.125f) * dl2);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b3, c0, c1, c2, c3);
        }
    } else if constexpr (FMT == 16u) {
        // IQ2_XXS: 66 B / 256
        #pragma nounroll
        for (uint32_t p64 = p_start; p64 < p_end; ++p64) {
            uint32_t blk_idx = p64 >> 2;
            uint32_t ib = ((p64 & 3u) << 1) + kh;
            const uint8_t* blk = w_row_lds + blk_idx * 66u;
            float d = gguf_f16_to_f32(gguf_wmma_ld_u16(blk));
            uint32_t aux0 = gguf_wmma_ld_u32(blk + 2u + 8u * ib);
            uint32_t aux1 = gguf_wmma_ld_u32(blk + 6u + 8u * ib);
            float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
            uint64_t g0 = GGUF_IQ2XXS_GRID[aux0 & 0xFFu];
            uint64_t g1 = GGUF_IQ2XXS_GRID[(aux0 >> 8) & 0xFFu];
            uint64_t g2 = GGUF_IQ2XXS_GRID[(aux0 >> 16) & 0xFFu];
            uint64_t g3 = GGUF_IQ2XXS_GRID[(aux0 >> 24) & 0xFFu];
            uint32_t k_sub = (blk_idx << 8) + (ib << 5);
            uint4 a0, a1, a2, a3;

            gguf_wmma_load_mg<MG>(x16, o0, o1, o2, o3, k_sub + 0u, a0, a1, a2, a3);
            gguf_half8 b0 = gguf_iq2_to_half8(g0, gguf_ksigns_iq2xs(aux1 & 127u), db);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b0, c0, c1, c2, c3);

            gguf_wmma_load_mg<MG>(x16, o0, o1, o2, o3, k_sub + 8u, a0, a1, a2, a3);
            gguf_half8 b1 = gguf_iq2_to_half8(g1, gguf_ksigns_iq2xs((aux1 >> 7) & 127u), db);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b1, c0, c1, c2, c3);

            gguf_wmma_load_mg<MG>(x16, o0, o1, o2, o3, k_sub + 16u, a0, a1, a2, a3);
            gguf_half8 b2 = gguf_iq2_to_half8(g2, gguf_ksigns_iq2xs((aux1 >> 14) & 127u), db);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b2, c0, c1, c2, c3);

            gguf_wmma_load_mg<MG>(x16, o0, o1, o2, o3, k_sub + 24u, a0, a1, a2, a3);
            gguf_half8 b3 = gguf_iq2_to_half8(g3, gguf_ksigns_iq2xs((aux1 >> 21) & 127u), db);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b3, c0, c1, c2, c3);
        }
    } else if constexpr (FMT == 17u) {
        // IQ2_XS: 74 B / 256
        #pragma nounroll
        for (uint32_t p64 = p_start; p64 < p_end; ++p64) {
            uint32_t blk_idx = p64 >> 2;
            uint32_t ib = ((p64 & 3u) << 1) + kh;
            const uint8_t* blk = w_row_lds + blk_idx * 74u;
            float d = gguf_f16_to_f32(gguf_wmma_ld_u16(blk));
            uint8_t scb = blk[66u + ib];
            float db0 = d * (0.5f + static_cast<float>(scb & 0xFu)) * 0.25f;
            float db1 = d * (0.5f + static_cast<float>(scb >> 4)) * 0.25f;
            uint32_t q01 = gguf_wmma_ld_u32(blk + 2u + 8u * ib);
            uint32_t q23 = gguf_wmma_ld_u32(blk + 6u + 8u * ib);
            uint32_t q0 = q01 & 0xFFFFu, q1 = q01 >> 16;
            uint32_t q2 = q23 & 0xFFFFu, q3 = q23 >> 16;
            uint64_t g0 = GGUF_IQ2XS_GRID[q0 & 511u];
            uint64_t g1 = GGUF_IQ2XS_GRID[q1 & 511u];
            uint64_t g2 = GGUF_IQ2XS_GRID[q2 & 511u];
            uint64_t g3 = GGUF_IQ2XS_GRID[q3 & 511u];
            uint32_t k_sub = (blk_idx << 8) + (ib << 5);
            uint4 a0, a1, a2, a3;

            gguf_wmma_load_mg<MG>(x16, o0, o1, o2, o3, k_sub + 0u, a0, a1, a2, a3);
            gguf_half8 b0 = gguf_iq2_to_half8(g0, gguf_ksigns_iq2xs(q0 >> 9), db0);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b0, c0, c1, c2, c3);

            gguf_wmma_load_mg<MG>(x16, o0, o1, o2, o3, k_sub + 8u, a0, a1, a2, a3);
            gguf_half8 b1 = gguf_iq2_to_half8(g1, gguf_ksigns_iq2xs(q1 >> 9), db0);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b1, c0, c1, c2, c3);

            gguf_wmma_load_mg<MG>(x16, o0, o1, o2, o3, k_sub + 16u, a0, a1, a2, a3);
            gguf_half8 b2 = gguf_iq2_to_half8(g2, gguf_ksigns_iq2xs(q2 >> 9), db1);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b2, c0, c1, c2, c3);

            gguf_wmma_load_mg<MG>(x16, o0, o1, o2, o3, k_sub + 24u, a0, a1, a2, a3);
            gguf_half8 b3 = gguf_iq2_to_half8(g3, gguf_ksigns_iq2xs(q3 >> 9), db1);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b3, c0, c1, c2, c3);
        }
    } else if constexpr (FMT == 18u) {
        // IQ3_XXS: 98 B / 256
        #pragma nounroll
        for (uint32_t p64 = p_start; p64 < p_end; ++p64) {
            uint32_t blk_idx = p64 >> 2;
            uint32_t ib = ((p64 & 3u) << 1) + kh;
            const uint8_t* blk = w_row_lds + blk_idx * 98u;
            float d = gguf_f16_to_f32(gguf_wmma_ld_u16(blk));
            uint32_t aux = gguf_wmma_ld_u32(blk + 66u + 4u * ib);
            float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            uint32_t k_sub = (blk_idx << 8) + (ib << 5);
            uint4 a0, a1, a2, a3;
            #pragma unroll
            for (uint32_t l = 0u; l < 4u; ++l) {
                uint32_t signs = GGUF_KSIGNS_IQ2XS[(aux >> (7u * l)) & 127u];
                uint32_t g1 = GGUF_IQ3XXS_GRID[blk[2u + 8u * ib + 2u * l]];
                uint32_t g2 = GGUF_IQ3XXS_GRID[blk[2u + 8u * ib + 2u * l + 1u]];
                gguf_wmma_load_mg<MG>(x16, o0, o1, o2, o3, k_sub + 8u * l, a0, a1, a2, a3);
                gguf_half8 b = gguf_iq3_to_half8(g1, g2, signs, db);
                gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b, c0, c1, c2, c3);
            }
        }
    } else if constexpr (FMT == 21u) {
        // IQ3_S: 110 B / 256
        #pragma nounroll
        for (uint32_t p64 = p_start; p64 < p_end; ++p64) {
            uint32_t blk_idx = p64 >> 2;
            uint32_t ib = ((p64 & 3u) << 1) + kh;
            const uint8_t* blk = w_row_lds + blk_idx * 110u;
            float d = gguf_f16_to_f32(gguf_wmma_ld_u16(blk));
            uint32_t is_second = ib & 1u;
            uint32_t pair_idx = ib >> 1;
            uint8_t sc = blk[106u + pair_idx];
            float db = is_second ? d * (1.0f + 2.0f * (sc >> 4)) : d * (1.0f + 2.0f * (sc & 0xF));
            uint32_t qs_off = pair_idx * 16u + (is_second ? 8u : 0u);
            uint32_t qh_idx = pair_idx * 2u + (is_second ? 1u : 0u);
            uint32_t signs_off = pair_idx * 8u + (is_second ? 4u : 0u);
            uint32_t k_sub = (blk_idx << 8) + (ib << 5);
            uint4 a0, a1, a2, a3;
            #pragma unroll
            for (uint32_t l = 0u; l < 4u; ++l) {
                uint32_t gidx1 = static_cast<uint32_t>(blk[2u + qs_off + 2u * l])
                    | (((static_cast<uint32_t>(blk[66u + qh_idx]) << (8u - 2u * l)) & 256u));
                uint32_t gidx2 = static_cast<uint32_t>(blk[2u + qs_off + 2u * l + 1u])
                    | (((static_cast<uint32_t>(blk[66u + qh_idx]) << (7u - 2u * l)) & 256u));
                uint32_t g1 = GGUF_IQ3S_GRID[gidx1];
                uint32_t g2 = GGUF_IQ3S_GRID[gidx2];
                uint8_t s = blk[74u + signs_off + l];
                gguf_wmma_load_mg<MG>(x16, o0, o1, o2, o3, k_sub + 8u * l, a0, a1, a2, a3);
                gguf_half8 b = gguf_iq3_to_half8(g1, g2, s, db);
                gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b, c0, c1, c2, c3);
            }
        }
    } else {
        // IQ2_S (22): 82 B / 256
        #pragma nounroll
        for (uint32_t p64 = p_start; p64 < p_end; ++p64) {
            uint32_t blk_idx = p64 >> 2;
            uint32_t ib = ((p64 & 3u) << 1) + kh;
            const uint8_t* blk = w_row_lds + blk_idx * 82u;
            float d = gguf_f16_to_f32(gguf_wmma_ld_u16(blk));
            uint32_t qh_b = static_cast<uint32_t>(blk[66u + ib]);
            uint8_t scb   = blk[74u + ib];
            float db0 = d * (0.5f + static_cast<float>(scb & 0xFu)) * 0.25f;
            float db1 = d * (0.5f + static_cast<float>(scb >> 4)) * 0.25f;
            uint32_t qs4 = gguf_wmma_ld_u32(blk + 2u + 4u * ib);
            uint32_t sg4 = gguf_wmma_ld_u32(blk + 34u + 4u * ib);
            uint64_t g0 = GGUF_IQ2S_GRID[(qs4 & 0xFFu)          | ((qh_b & 3u) << 8)];
            uint64_t g1 = GGUF_IQ2S_GRID[((qs4 >> 8) & 0xFFu)   | (((qh_b >> 2) & 3u) << 8)];
            uint64_t g2 = GGUF_IQ2S_GRID[((qs4 >> 16) & 0xFFu)  | (((qh_b >> 4) & 3u) << 8)];
            uint64_t g3 = GGUF_IQ2S_GRID[((qs4 >> 24) & 0xFFu)  | (((qh_b >> 6) & 3u) << 8)];
            uint32_t k_sub = (blk_idx << 8) + (ib << 5);
            uint4 a0, a1, a2, a3;

            gguf_wmma_load_mg<MG>(x16, o0, o1, o2, o3, k_sub + 0u, a0, a1, a2, a3);
            gguf_half8 b0 = gguf_iq2_to_half8(g0, sg4 & 0xFFu, db0);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b0, c0, c1, c2, c3);

            gguf_wmma_load_mg<MG>(x16, o0, o1, o2, o3, k_sub + 8u, a0, a1, a2, a3);
            gguf_half8 b1 = gguf_iq2_to_half8(g1, (sg4 >> 8) & 0xFFu, db0);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b1, c0, c1, c2, c3);

            gguf_wmma_load_mg<MG>(x16, o0, o1, o2, o3, k_sub + 16u, a0, a1, a2, a3);
            gguf_half8 b2 = gguf_iq2_to_half8(g2, (sg4 >> 16) & 0xFFu, db1);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b2, c0, c1, c2, c3);

            gguf_wmma_load_mg<MG>(x16, o0, o1, o2, o3, k_sub + 24u, a0, a1, a2, a3);
            gguf_half8 b3 = gguf_iq2_to_half8(g3, (sg4 >> 24) & 0xFFu, db1);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b3, c0, c1, c2, c3);
        }
    }

    // Split-K reduction via union-aliased s_red (sync first so all warps finished reading s_w)
    __syncthreads();
    if (warp_k == 1u) {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) s_red[warp_n][0u + i][l] = c0[i];
        if constexpr (MG >= 2u) {
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) s_red[warp_n][8u + i][l] = c1[i];
        }
        if constexpr (MG >= 3u) {
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) s_red[warp_n][16u + i][l] = c2[i];
        }
        if constexpr (MG >= 4u) {
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) s_red[warp_n][24u + i][l] = c3[i];
        }
    }
    __syncthreads();

    if (warp_k == 0u) {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) c0[i] += s_red[warp_n][0u + i][l];
        gguf_w13_store_tile(mid16, s_pairs, np, c0, sc, 0u, r, l, inter, gate_cap, up_cap);
        if constexpr (MG >= 2u) {
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) c1[i] += s_red[warp_n][8u + i][l];
            gguf_w13_store_tile(mid16, s_pairs, np, c1, sc, 1u, r, l, inter, gate_cap, up_cap);
        }
        if constexpr (MG >= 3u) {
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) c2[i] += s_red[warp_n][16u + i][l];
            gguf_w13_store_tile(mid16, s_pairs, np, c2, sc, 2u, r, l, inter, gate_cap, up_cap);
        }
        if constexpr (MG >= 4u) {
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) c3[i] += s_red[warp_n][24u + i][l];
            gguf_w13_store_tile(mid16, s_pairs, np, c3, sc, 3u, r, l, inter, gate_cap, up_cap);
        }
    }
}

template <uint32_t FMT>
__device__ __forceinline__ void gguf_w13_wmma_m64_dispatch(
    _Float16* __restrict__ mid16,
    const _Float16* __restrict__ x16,
    const uint8_t* __restrict__ layer_exps,
    const float* __restrict__ scales,
    const uint32_t* __restrict__ work,
    const uint32_t* __restrict__ pairs,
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

    uint32_t r_wg = blockIdx.x * 16u;
    if (r_wg >= inter) return;

    constexpr uint32_t BLK_B = GgufW13Traits<FMT>::BLK_B;
    constexpr uint32_t MAX_W_BYTES = 32u * 9u * BLK_B;
    constexpr uint32_t MAX_W_U4    = MAX_W_BYTES / 16u;

    __shared__ uint32_t s_pairs[GGUF_MOE_PAIRS_M64];
    __shared__ union {
        gguf_u32x4 w_u4[MAX_W_U4];
        uint8_t    w_bytes[MAX_W_BYTES];
        float      red[2][32][32];
    } s_u;

    uint32_t tid = threadIdx.x;
    if (tid < np) s_pairs[tid] = pairs[p0 + tid];

    // Cooperatively stream 16 contiguous gate rows + 16 contiguous up rows into LDS (TH_LOAD_NT)
    uint32_t row_bytes = gguf_w13_row_bytes(FMT, hidden);
    const uint8_t* exp_ptr = layer_exps + static_cast<size_t>(exp_id) * static_cast<size_t>(expert_stride);
    uint32_t half_bytes = 16u * row_bytes;
    uint32_t half_u4 = half_bytes >> 4;
    const gguf_u32x4* g_src = reinterpret_cast<const gguf_u32x4*>(exp_ptr + static_cast<size_t>(r_wg) * row_bytes);
    const gguf_u32x4* u_src = reinterpret_cast<const gguf_u32x4*>(exp_ptr + static_cast<size_t>(inter + r_wg) * row_bytes);
    for (uint32_t i = tid; i < half_u4; i += 128u) {
        s_u.w_u4[i]           = __builtin_nontemporal_load(g_src + i);
        s_u.w_u4[half_u4 + i] = __builtin_nontemporal_load(u_src + i);
    }
    __syncthreads();

    uint32_t warp   = tid >> 5;
    uint32_t l      = tid & 31u;
    uint32_t warp_n = warp & 1u;
    uint32_t warp_k = warp >> 1;
    uint32_t nl     = l & 15u;

    uint32_t local_r = warp_n * 8u + (nl >> 1);
    uint32_t r       = r_wg + local_r;
    const uint8_t* w_row_lds = s_u.w_bytes + (((nl & 1u) ? 16u : 0u) + local_r) * row_bytes;
    float sc = scales[exp_id];

    if (np <= 16u) {
        gguf_w13_wmma_m64_body<FMT, 1u>(mid16, x16, s_pairs, s_u.red, np, w_row_lds, sc, r, warp_n, warp_k, l, hidden, inter, gate_cap, up_cap);
    } else if (np <= 32u) {
        gguf_w13_wmma_m64_body<FMT, 2u>(mid16, x16, s_pairs, s_u.red, np, w_row_lds, sc, r, warp_n, warp_k, l, hidden, inter, gate_cap, up_cap);
    } else if (np <= 48u) {
        gguf_w13_wmma_m64_body<FMT, 3u>(mid16, x16, s_pairs, s_u.red, np, w_row_lds, sc, r, warp_n, warp_k, l, hidden, inter, gate_cap, up_cap);
    } else {
        gguf_w13_wmma_m64_body<FMT, 4u>(mid16, x16, s_pairs, s_u.red, np, w_row_lds, sc, r, warp_n, warp_k, l, hidden, inter, gate_cap, up_cap);
    }
}

#define DEFINE_GGUF_W13_WMMA_KERNEL(NAME, FMT)                                          \
extern "C" __global__ __launch_bounds__(128) void NAME(                                 \
    _Float16* __restrict__ mid16,                                                       \
    const _Float16* __restrict__ x16,                                                   \
    const uint8_t* __restrict__ layer_exps,                                             \
    const float* __restrict__ scales,                                                   \
    const uint32_t* __restrict__ work,                                                  \
    const uint32_t* __restrict__ pairs,                                                 \
    uint64_t expert_stride,                                                             \
    uint32_t hidden,                                                                    \
    uint32_t inter,                                                                     \
    float gate_cap,                                                                     \
    float up_cap                                                                        \
) {                                                                                     \
    gguf_w13_wmma_m64_dispatch<FMT>(                                                    \
        mid16, x16, layer_exps, scales, work, pairs,                                    \
        expert_stride, hidden, inter, gate_cap, up_cap                                  \
    );                                                                                  \
}

DEFINE_GGUF_W13_WMMA_KERNEL(smalltide_gguf_moe_w13_wmma_m64_iq1s,   19u)
DEFINE_GGUF_W13_WMMA_KERNEL(smalltide_gguf_moe_w13_wmma_m64_iq2xxs, 16u)
DEFINE_GGUF_W13_WMMA_KERNEL(smalltide_gguf_moe_w13_wmma_m64_iq2xs,  17u)
DEFINE_GGUF_W13_WMMA_KERNEL(smalltide_gguf_moe_w13_wmma_m64_iq2s,   22u)
DEFINE_GGUF_W13_WMMA_KERNEL(smalltide_gguf_moe_w13_wmma_m64_iq3xxs, 18u)
DEFINE_GGUF_W13_WMMA_KERNEL(smalltide_gguf_moe_w13_wmma_m64_iq3s,  21u)
DEFINE_GGUF_W13_WMMA_KERNEL(smalltide_gguf_moe_w13_wmma_m64_iq1m,  29u)

#undef DEFINE_GGUF_W13_WMMA_KERNEL

// Helper to write one MG tile of w2 to f32 tmp
__device__ __forceinline__ void gguf_w2_store_tile(
    float* __restrict__ tmp,
    const uint32_t* s_pairs,
    uint32_t np,
    gguf_float8 cv,
    float sc,
    uint32_t g_idx,
    uint32_t hh,
    uint32_t kh,
    uint32_t hidden
) {
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t mm = 16u * g_idx + kh * 8u + i;
        if (mm < np && hh < hidden) {
            tmp[static_cast<size_t>(s_pairs[mm]) * hidden + hh] = cv[i] * sc;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. WMMA Grouped w2 v3: 128 threads (2N x 2K Split-K), coalesced TH_LOAD_NT LDS weights,
//    overlapped mid16 loads + dequant VALU.
//    Grid: (ceil(hidden / 32), n_work, 1), Block: (128, 1, 1)
// ---------------------------------------------------------------------------
template <uint32_t FMT> struct GgufW2Traits;
template <> struct GgufW2Traits<39u> { static constexpr uint32_t ROW_B_1152 = 36u * 17u; }; // 612 B
template <> struct GgufW2Traits<40u> { static constexpr uint32_t ROW_B_1152 = 18u * 36u; }; // 648 B
template <> struct GgufW2Traits<42u> { static constexpr uint32_t ROW_B_1152 = 18u * 18u; }; // 324 B
template <> struct GgufW2Traits<20u> { static constexpr uint32_t ROW_B_1152 = 18u * 36u; }; // 648 B (IQ4_NL: 36 blocks x 18 B)
template <> struct GgufW2Traits<6u>  { static constexpr uint32_t ROW_B_1152 = 22u * 36u; }; // 792 B (Q5_0: 36 blocks x 22 B)

template <uint32_t FMT, uint32_t MG>
__device__ __forceinline__ void gguf_w2_wmma_m64_body(
    float* __restrict__ tmp,
    const _Float16* __restrict__ mid16,
    const uint32_t* s_pairs,
    float (*s_red)[32][32],
    uint32_t np,
    const uint8_t* w_row_lds,
    float sc,
    uint32_t hh,
    uint32_t warp_n,
    uint32_t warp_k,
    uint32_t l,
    uint32_t hidden,
    uint32_t inter
) {
    uint32_t nl = l & 15u;
    uint32_t kh = l >> 4;

    uint32_t m_last = 16u * (MG - 1u) + nl;
    uint32_t mask_last = (m_last < np) ? 0xFFFFFFFFu : 0u;

    uint32_t o0 = (MG > 1u || nl < np) ? s_pairs[nl] * inter : 0u;
    uint32_t o1 = (MG >= 2u && (MG > 2u || 16u + nl < np)) ? s_pairs[16u + nl] * inter : 0u;
    uint32_t o2 = (MG >= 3u && (MG > 3u || 32u + nl < np)) ? s_pairs[32u + nl] * inter : 0u;
    uint32_t o3 = (MG >= 4u && (48u + nl < np))            ? s_pairs[48u + nl] * inter : 0u;

    gguf_float8 c0 = {}, c1 = {}, c2 = {}, c3 = {};

    uint32_t k_mid   = ((inter >> 6) >> 1) << 6;
    uint32_t k_start = warp_k ? k_mid : 0u;
    uint32_t k_end   = warp_k ? inter : k_mid;

    if constexpr (FMT == 39u) {
        // MXFP4: 17 B / 32
        #pragma nounroll
        for (uint32_t k = k_start; k < k_end; k += 64u) {
            uint32_t b_idx = (k >> 5) + kh;
            const uint8_t* blk = w_row_lds + b_idx * 17u;
            float s = 2.0f * gguf_e8m0_half(blk[0]);
            uint32_t q0 = gguf_wmma_ld_u32(blk + 1u);
            uint32_t q1 = gguf_wmma_ld_u32(blk + 5u);
            uint32_t q2 = gguf_wmma_ld_u32(blk + 9u);
            uint32_t q3 = gguf_wmma_ld_u32(blk + 13u);
            uint32_t k_base = k + (kh << 5);
            uint4 a0, a1, a2, a3;
            float4 lo0, hi0, lo1, hi1;

            gguf_wmma_load_mg<MG>(mid16, o0, o1, o2, o3, k_base + 0u, a0, a1, a2, a3);
            e2m1x8(q0, lo0, hi0);
            e2m1x8(q1, lo1, hi1);
            gguf_half8 b0 = gguf_f4x2_to_half8(lo0, lo1, s);
            gguf_half8 b2 = gguf_f4x2_to_half8(hi0, hi1, s);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b0, c0, c1, c2, c3);

            gguf_wmma_load_mg<MG>(mid16, o0, o1, o2, o3, k_base + 16u, a0, a1, a2, a3);
            e2m1x8(q2, lo0, hi0);
            e2m1x8(q3, lo1, hi1);
            gguf_half8 b1 = gguf_f4x2_to_half8(lo0, lo1, s);
            gguf_half8 b3 = gguf_f4x2_to_half8(hi0, hi1, s);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b2, c0, c1, c2, c3);

            gguf_wmma_load_mg<MG>(mid16, o0, o1, o2, o3, k_base + 8u, a0, a1, a2, a3);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b1, c0, c1, c2, c3);

            gguf_wmma_load_mg<MG>(mid16, o0, o1, o2, o3, k_base + 24u, a0, a1, a2, a3);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b3, c0, c1, c2, c3);
        }
    } else if constexpr (FMT == 40u) {
        // NVFP4 (Unsloth fork): 36 B / 64
        #pragma nounroll
        for (uint32_t k = k_start; k < k_end; k += 64u) {
            const uint8_t* blk = w_row_lds + (k >> 6) * 36u;
            uint32_t sub0 = kh << 1;
            uint32_t k_base = k + (kh << 5);
            uint4 a0, a1, a2, a3;
            float4 lo0, hi0, lo1, hi1;

            float s0 = 2.0f * gguf_ue4m3_half(blk[sub0]);
            const uint8_t* qs0 = blk + 4u + sub0 * 8u;
            uint32_t q0 = gguf_wmma_ld_u32(qs0);
            uint32_t q1 = gguf_wmma_ld_u32(qs0 + 4u);
            gguf_wmma_load_mg<MG>(mid16, o0, o1, o2, o3, k_base + 0u, a0, a1, a2, a3);
            e2m1x8(q0, lo0, hi0);
            e2m1x8(q1, lo1, hi1);
            gguf_half8 b0 = gguf_f4x2_to_half8(lo0, lo1, s0);
            gguf_half8 b1 = gguf_f4x2_to_half8(hi0, hi1, s0);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b0, c0, c1, c2, c3);

            float s1 = 2.0f * gguf_ue4m3_half(blk[sub0 + 1u]);
            const uint8_t* qs1 = qs0 + 8u;
            uint32_t q2 = gguf_wmma_ld_u32(qs1);
            uint32_t q3 = gguf_wmma_ld_u32(qs1 + 4u);
            gguf_wmma_load_mg<MG>(mid16, o0, o1, o2, o3, k_base + 8u, a0, a1, a2, a3);
            e2m1x8(q2, lo0, hi0);
            e2m1x8(q3, lo1, hi1);
            gguf_half8 b2 = gguf_f4x2_to_half8(lo0, lo1, s1);
            gguf_half8 b3 = gguf_f4x2_to_half8(hi0, hi1, s1);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b1, c0, c1, c2, c3);

            gguf_wmma_load_mg<MG>(mid16, o0, o1, o2, o3, k_base + 16u, a0, a1, a2, a3);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b2, c0, c1, c2, c3);

            gguf_wmma_load_mg<MG>(mid16, o0, o1, o2, o3, k_base + 24u, a0, a1, a2, a3);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b3, c0, c1, c2, c3);
        }
    } else if constexpr (FMT == 20u) {
        // IQ4_NL: 18 B / 32, 64-step loop with kh half-block select (like Q2_0)
        #pragma nounroll
        for (uint32_t k = k_start; k < k_end; k += 64u) {
            uint32_t k_base = k + (kh << 5);
            const uint8_t* blk = w_row_lds + (k_base >> 5) * 18u;
            float d = gguf_f16_to_f32(gguf_wmma_ld_u16(blk));
            const uint8_t* qs = blk + 2u;
            uint32_t q0 = gguf_wmma_ld_u32(qs);
            uint32_t q1 = gguf_wmma_ld_u32(qs + 4u);
            uint32_t q2 = gguf_wmma_ld_u32(qs + 8u);
            uint32_t q3 = gguf_wmma_ld_u32(qs + 12u);
            uint4 a0, a1, a2, a3;
            gguf_wmma_load_mg<MG>(mid16, o0, o1, o2, o3, k_base + 0u, a0, a1, a2, a3);
            { gguf_half8 b;
                b[0] = static_cast<_Float16>(static_cast<float>(GGUF_KVALUES_IQ4NL[(q0 >> 0) & 0xFu]) * d);
                b[1] = static_cast<_Float16>(static_cast<float>(GGUF_KVALUES_IQ4NL[(q0 >> 8) & 0xFu]) * d);
                b[2] = static_cast<_Float16>(static_cast<float>(GGUF_KVALUES_IQ4NL[(q0 >> 16) & 0xFu]) * d);
                b[3] = static_cast<_Float16>(static_cast<float>(GGUF_KVALUES_IQ4NL[(q0 >> 24) & 0xFu]) * d);
                b[4] = static_cast<_Float16>(static_cast<float>(GGUF_KVALUES_IQ4NL[(q1 >> 0) & 0xFu]) * d);
                b[5] = static_cast<_Float16>(static_cast<float>(GGUF_KVALUES_IQ4NL[(q1 >> 8) & 0xFu]) * d);
                b[6] = static_cast<_Float16>(static_cast<float>(GGUF_KVALUES_IQ4NL[(q1 >> 16) & 0xFu]) * d);
                b[7] = static_cast<_Float16>(static_cast<float>(GGUF_KVALUES_IQ4NL[(q1 >> 24) & 0xFu]) * d);
              gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b, c0, c1, c2, c3); }
            gguf_wmma_load_mg<MG>(mid16, o0, o1, o2, o3, k_base + 8u, a0, a1, a2, a3);
            { gguf_half8 b;
                b[0] = static_cast<_Float16>(static_cast<float>(GGUF_KVALUES_IQ4NL[(q2 >> 0) & 0xFu]) * d);
                b[1] = static_cast<_Float16>(static_cast<float>(GGUF_KVALUES_IQ4NL[(q2 >> 8) & 0xFu]) * d);
                b[2] = static_cast<_Float16>(static_cast<float>(GGUF_KVALUES_IQ4NL[(q2 >> 16) & 0xFu]) * d);
                b[3] = static_cast<_Float16>(static_cast<float>(GGUF_KVALUES_IQ4NL[(q2 >> 24) & 0xFu]) * d);
                b[4] = static_cast<_Float16>(static_cast<float>(GGUF_KVALUES_IQ4NL[(q3 >> 0) & 0xFu]) * d);
                b[5] = static_cast<_Float16>(static_cast<float>(GGUF_KVALUES_IQ4NL[(q3 >> 8) & 0xFu]) * d);
                b[6] = static_cast<_Float16>(static_cast<float>(GGUF_KVALUES_IQ4NL[(q3 >> 16) & 0xFu]) * d);
                b[7] = static_cast<_Float16>(static_cast<float>(GGUF_KVALUES_IQ4NL[(q3 >> 24) & 0xFu]) * d);
              gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b, c0, c1, c2, c3); }
            gguf_wmma_load_mg<MG>(mid16, o0, o1, o2, o3, k_base + 16u, a0, a1, a2, a3);
            { gguf_half8 b;
                b[0] = static_cast<_Float16>(static_cast<float>(GGUF_KVALUES_IQ4NL[(q0 >> 4) & 0xFu]) * d);
                b[1] = static_cast<_Float16>(static_cast<float>(GGUF_KVALUES_IQ4NL[(q0 >> 12) & 0xFu]) * d);
                b[2] = static_cast<_Float16>(static_cast<float>(GGUF_KVALUES_IQ4NL[(q0 >> 20) & 0xFu]) * d);
                b[3] = static_cast<_Float16>(static_cast<float>(GGUF_KVALUES_IQ4NL[(q0 >> 28) & 0xFu]) * d);
                b[4] = static_cast<_Float16>(static_cast<float>(GGUF_KVALUES_IQ4NL[(q1 >> 4) & 0xFu]) * d);
                b[5] = static_cast<_Float16>(static_cast<float>(GGUF_KVALUES_IQ4NL[(q1 >> 12) & 0xFu]) * d);
                b[6] = static_cast<_Float16>(static_cast<float>(GGUF_KVALUES_IQ4NL[(q1 >> 20) & 0xFu]) * d);
                b[7] = static_cast<_Float16>(static_cast<float>(GGUF_KVALUES_IQ4NL[(q1 >> 28) & 0xFu]) * d);
              gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b, c0, c1, c2, c3); }
            gguf_wmma_load_mg<MG>(mid16, o0, o1, o2, o3, k_base + 24u, a0, a1, a2, a3);
            { gguf_half8 b;
                b[0] = static_cast<_Float16>(static_cast<float>(GGUF_KVALUES_IQ4NL[(q2 >> 4) & 0xFu]) * d);
                b[1] = static_cast<_Float16>(static_cast<float>(GGUF_KVALUES_IQ4NL[(q2 >> 12) & 0xFu]) * d);
                b[2] = static_cast<_Float16>(static_cast<float>(GGUF_KVALUES_IQ4NL[(q2 >> 20) & 0xFu]) * d);
                b[3] = static_cast<_Float16>(static_cast<float>(GGUF_KVALUES_IQ4NL[(q2 >> 28) & 0xFu]) * d);
                b[4] = static_cast<_Float16>(static_cast<float>(GGUF_KVALUES_IQ4NL[(q3 >> 4) & 0xFu]) * d);
                b[5] = static_cast<_Float16>(static_cast<float>(GGUF_KVALUES_IQ4NL[(q3 >> 12) & 0xFu]) * d);
                b[6] = static_cast<_Float16>(static_cast<float>(GGUF_KVALUES_IQ4NL[(q3 >> 20) & 0xFu]) * d);
                b[7] = static_cast<_Float16>(static_cast<float>(GGUF_KVALUES_IQ4NL[(q3 >> 28) & 0xFu]) * d);
              gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b, c0, c1, c2, c3); }
        }
    } else if constexpr (FMT == 6u) {
        // Q5_0: 22 B / 32 (f16 d + u32 qh + 16B qs), 64-step loop with kh half-block select
        #pragma nounroll
        for (uint32_t k = k_start; k < k_end; k += 64u) {
            uint32_t k_base = k + (kh << 5);
            const uint8_t* blk = w_row_lds + (k_base >> 5) * 22u;
            float d = gguf_f16_to_f32(gguf_wmma_ld_u16(blk));
            uint32_t qh = gguf_wmma_ld_u32(blk + 2u);
            const uint8_t* qs = blk + 6u;
            uint32_t q0 = gguf_wmma_ld_u32(qs);
            uint32_t q1 = gguf_wmma_ld_u32(qs + 4u);
            uint32_t q2 = gguf_wmma_ld_u32(qs + 8u);
            uint32_t q3 = gguf_wmma_ld_u32(qs + 12u);
            uint4 a0, a1, a2, a3;
            gguf_wmma_load_mg<MG>(mid16, o0, o1, o2, o3, k_base + 0u, a0, a1, a2, a3);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, gguf_q50_to_half8(q0, q1, qh,       0u, d), c0, c1, c2, c3);
            gguf_wmma_load_mg<MG>(mid16, o0, o1, o2, o3, k_base + 8u, a0, a1, a2, a3);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, gguf_q50_to_half8(q2, q3, qh >> 8u,  0u, d), c0, c1, c2, c3);
            gguf_wmma_load_mg<MG>(mid16, o0, o1, o2, o3, k_base + 16u, a0, a1, a2, a3);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, gguf_q50_to_half8(q0, q1, qh >> 16u, 4u, d), c0, c1, c2, c3);
            gguf_wmma_load_mg<MG>(mid16, o0, o1, o2, o3, k_base + 24u, a0, a1, a2, a3);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, gguf_q50_to_half8(q2, q3, qh >> 24u, 4u, d), c0, c1, c2, c3);
        }
    } else {
        // Q2_0 (42, Unsloth fork): 18 B / 64
        #pragma nounroll
        for (uint32_t k = k_start; k < k_end; k += 64u) {
            const uint8_t* blk = w_row_lds + (k >> 6) * 18u;
            float d = gguf_f16_to_f32(gguf_wmma_ld_u16(blk));
            float neg_d = -d;
            const uint8_t* qs = blk + 2u + (kh << 3);
            uint32_t qw0 = gguf_wmma_ld_u32(qs);
            uint32_t qw1 = gguf_wmma_ld_u32(qs + 4u);
            uint32_t k_base = k + (kh << 5);
            uint4 a0, a1, a2, a3;

            gguf_wmma_load_mg<MG>(mid16, o0, o1, o2, o3, k_base + 0u, a0, a1, a2, a3);
            gguf_half8 b0 = gguf_q20_to_half8(qw0, d, neg_d);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b0, c0, c1, c2, c3);

            gguf_wmma_load_mg<MG>(mid16, o0, o1, o2, o3, k_base + 8u, a0, a1, a2, a3);
            gguf_half8 b1 = gguf_q20_to_half8(qw0 >> 16, d, neg_d);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b1, c0, c1, c2, c3);

            gguf_wmma_load_mg<MG>(mid16, o0, o1, o2, o3, k_base + 16u, a0, a1, a2, a3);
            gguf_half8 b2 = gguf_q20_to_half8(qw1, d, neg_d);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b2, c0, c1, c2, c3);

            gguf_wmma_load_mg<MG>(mid16, o0, o1, o2, o3, k_base + 24u, a0, a1, a2, a3);
            gguf_half8 b3 = gguf_q20_to_half8(qw1 >> 16, d, neg_d);
            gguf_wmma_exec_mg<MG>(a0, a1, a2, a3, mask_last, b3, c0, c1, c2, c3);
        }
    }

    // Split-K reduction via union-aliased s_red
    __syncthreads();
    if (warp_k == 1u) {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) s_red[warp_n][0u + i][l] = c0[i];
        if constexpr (MG >= 2u) {
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) s_red[warp_n][8u + i][l] = c1[i];
        }
        if constexpr (MG >= 3u) {
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) s_red[warp_n][16u + i][l] = c2[i];
        }
        if constexpr (MG >= 4u) {
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) s_red[warp_n][24u + i][l] = c3[i];
        }
    }
    __syncthreads();

    if (warp_k == 0u) {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) c0[i] += s_red[warp_n][0u + i][l];
        gguf_w2_store_tile(tmp, s_pairs, np, c0, sc, 0u, hh, kh, hidden);
        if constexpr (MG >= 2u) {
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) c1[i] += s_red[warp_n][8u + i][l];
            gguf_w2_store_tile(tmp, s_pairs, np, c1, sc, 1u, hh, kh, hidden);
        }
        if constexpr (MG >= 3u) {
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) c2[i] += s_red[warp_n][16u + i][l];
            gguf_w2_store_tile(tmp, s_pairs, np, c2, sc, 2u, hh, kh, hidden);
        }
        if constexpr (MG >= 4u) {
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) c3[i] += s_red[warp_n][24u + i][l];
            gguf_w2_store_tile(tmp, s_pairs, np, c3, sc, 3u, hh, kh, hidden);
        }
    }
}

template <uint32_t FMT>
__device__ __forceinline__ void gguf_w2_wmma_m64_dispatch(
    float* __restrict__ tmp,
    const _Float16* __restrict__ mid16,
    const uint8_t* __restrict__ layer_exps,
    const float* __restrict__ scales,
    const uint32_t* __restrict__ work,
    const uint32_t* __restrict__ pairs,
    uint64_t expert_stride,
    uint32_t hidden,
    uint32_t inter
) {
    uint32_t wi = blockIdx.y;
    uint32_t exp_id = work[wi * 4u + 0u];
    uint32_t p0     = work[wi * 4u + 1u];
    uint32_t np     = work[wi * 4u + 2u];
    if (np == 0u) return;

    uint32_t h_wg = blockIdx.x * 32u;
    if (h_wg >= hidden) return;

    constexpr uint32_t MAX_W_BYTES = 32u * GgufW2Traits<FMT>::ROW_B_1152;
    constexpr uint32_t MAX_W_U4    = MAX_W_BYTES / 16u;

    __shared__ uint32_t s_pairs[GGUF_MOE_PAIRS_M64];
    __shared__ union {
        gguf_u32x4 w_u4[MAX_W_U4];
        uint8_t    w_bytes[MAX_W_BYTES];
        float      red[2][32][32];
    } s_u;

    uint32_t tid = threadIdx.x;
    if (tid < np) s_pairs[tid] = pairs[p0 + tid];

    // Cooperatively stream 32 contiguous hidden rows into LDS via coalesced TH_LOAD_NT uint4
    uint32_t row_bytes = gguf_w2_row_bytes(FMT, inter);
    const uint8_t* exp_ptr = layer_exps + static_cast<size_t>(exp_id) * static_cast<size_t>(expert_stride);
    uint32_t total_u4 = (32u * row_bytes) >> 4;
    const gguf_u32x4* w_src = reinterpret_cast<const gguf_u32x4*>(exp_ptr + static_cast<size_t>(h_wg) * row_bytes);
    for (uint32_t i = tid; i < total_u4; i += 128u) {
        s_u.w_u4[i] = __builtin_nontemporal_load(w_src + i);
    }
    __syncthreads();

    uint32_t warp   = tid >> 5;
    uint32_t l      = tid & 31u;
    uint32_t warp_n = warp & 1u;
    uint32_t warp_k = warp >> 1;
    uint32_t nl     = l & 15u;

    uint32_t local_h = warp_n * 16u + nl;
    uint32_t hh      = h_wg + local_h;
    const uint8_t* w_row_lds = s_u.w_bytes + local_h * row_bytes;
    float sc = scales[exp_id];

    if (np <= 16u) {
        gguf_w2_wmma_m64_body<FMT, 1u>(tmp, mid16, s_pairs, s_u.red, np, w_row_lds, sc, hh, warp_n, warp_k, l, hidden, inter);
    } else if (np <= 32u) {
        gguf_w2_wmma_m64_body<FMT, 2u>(tmp, mid16, s_pairs, s_u.red, np, w_row_lds, sc, hh, warp_n, warp_k, l, hidden, inter);
    } else if (np <= 48u) {
        gguf_w2_wmma_m64_body<FMT, 3u>(tmp, mid16, s_pairs, s_u.red, np, w_row_lds, sc, hh, warp_n, warp_k, l, hidden, inter);    } else {
        gguf_w2_wmma_m64_body<FMT, 4u>(tmp, mid16, s_pairs, s_u.red, np, w_row_lds, sc, hh, warp_n, warp_k, l, hidden, inter);
    }
}

#define DEFINE_GGUF_W2_WMMA_KERNEL(NAME, FMT)                                           \
extern "C" __global__ __launch_bounds__(128) void NAME(                                 \
    float* __restrict__ tmp,                                                            \
    const _Float16* __restrict__ mid16,                                                 \
    const uint8_t* __restrict__ layer_exps,                                             \
    const float* __restrict__ scales,                                                   \
    const uint32_t* __restrict__ work,                                                  \
    const uint32_t* __restrict__ pairs,                                                 \
    uint64_t expert_stride,                                                             \
    uint32_t hidden,                                                                    \
    uint32_t inter                                                                      \
) {                                                                                     \
    gguf_w2_wmma_m64_dispatch<FMT>(                                                     \
        tmp, mid16, layer_exps, scales, work, pairs,                                    \
        expert_stride, hidden, inter                                                    \
    );                                                                                  \
}

DEFINE_GGUF_W2_WMMA_KERNEL(smalltide_gguf_moe_w2_wmma_m64_mxfp4, 39u)
DEFINE_GGUF_W2_WMMA_KERNEL(smalltide_gguf_moe_w2_wmma_m64_nvfp4, 40u)
DEFINE_GGUF_W2_WMMA_KERNEL(smalltide_gguf_moe_w2_wmma_m64_q20,   42u)
DEFINE_GGUF_W2_WMMA_KERNEL(smalltide_gguf_moe_w2_wmma_m64_iq4nl, 20u)
DEFINE_GGUF_W2_WMMA_KERNEL(smalltide_gguf_moe_w2_wmma_m64_q50,   6u)

#undef DEFINE_GGUF_W2_WMMA_KERNEL
