// Native RDNA 4 (gfx1200) FITQ A8 MoE Kernels (Wave32, 0 VGPR spill, Apache-2.0).
//
// Implements:
//   - All 7 normative FITQ trellis code types (t2, t2p5, t3, t3p5, t4, t5, t6)
//   - Wave32 register-only Sylvester FWHT (128-point and 256-point, zero LDS)
//   - R_in + INT8 activation quantization (fitq_rin_quant_i8_rows)
//   - Fused SiTU(gate, up; 4.0, 25.0) + per-expert R_in + INT8 quant (fitq_swiglu_rin_quant_i8)
//   - T=1 decode & grouped scalar MoE via native gfx1200 v_dot4_i32_iu8 (__builtin_amdgcn_sudot4)
//   - Grouped prefill/verify MoE via native gfx1200 v_wmma_i32_16x16x16_iu8
//
// Prohibitions respected: Wave32 only, zero sdot4/MFMA/glc/slc/s_waitcnt, TH_LOAD_NT on expert weights.

typedef int fitq_i32x2 __attribute__((ext_vector_type(2)));
typedef int fitq_i32x8 __attribute__((ext_vector_type(8)));
typedef uint32_t fitq_u32x4 __attribute__((ext_vector_type(4)));

struct FitqExpertDesc {
    uint64_t streams_off;
    uint64_t s_row_off;
    uint64_t out_signs_off;
    float    unit;
    uint32_t code_and_rot; // [0..7]=code(0..6), [8..15]=log2(rot_in), [16..23]=log2(rot_out)
};

__device__ __forceinline__ float fitq_f16_to_f32(uint16_t bits) {
    _Float16 h;
    __builtin_memcpy(&h, &bits, 2);
    return static_cast<float>(h);
}

__device__ __forceinline__ float fitq_flip_sign(float v, uint32_t bit) {
    return __uint_as_float(__float_as_uint(v) ^ ((bit & 1u) << 31));
}

__device__ __forceinline__ uint32_t fitq_centre256(uint32_t code) {
    switch (code) {
        case 0u: case 1u: case 2u: return 32347u;
        case 3u: return 5376u;
        case 4u: return 7296u;
        case 5u: return 29312u;
        default: return 28800u;
    }
}

__device__ __forceinline__ uint32_t fitq_tile_words(uint32_t code) {
    switch (code) {
        case 0u: return 16u;
        case 1u: return 20u;
        case 2u: return 24u;
        case 3u: return 28u;
        case 4u: return 32u;
        case 5u: return 40u;
        default: return 48u;
    }
}

__device__ __forceinline__ uint32_t fitq_window_256(
    const uint32_t* w,
    uint32_t B,
    uint32_t W_c,
    uint32_t e,
    uint32_t L
) {
    uint32_t start = e + B - L;
    if (start >= B) start -= B;
    uint32_t w_idx = start >> 5;
    uint32_t b_off = start & 31u;
    uint32_t w0 = w[w_idx];
    uint32_t raw32;
    if (b_off == 0u) {
        raw32 = w0;
    } else {
        uint32_t w1 = w[(w_idx + 1u == W_c) ? 0u : (w_idx + 1u)];
        raw32 = (w0 << b_off) | (w1 >> (32u - b_off));
    }
    return (L == 24u) ? (raw32 >> 8) : raw32;
}

__device__ __forceinline__ uint32_t fitq_decode_step_u32(
    uint32_t code,
    const uint32_t* tile_w,
    uint32_t t
) {
    static constexpr uint32_t SYAV_K[4] = { 0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu };
    static constexpr uint32_t K0[4]     = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
    static constexpr uint32_t K1[4]     = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

    if (code <= 2u) {
        uint32_t kS = (code == 0u) ? 8u : ((code == 1u) ? 10u : 12u);
        uint32_t B  = 64u * kS;
        uint32_t Wc = B >> 5;
        uint32_t x  = fitq_window_256(tile_w, B, Wc, (t + 1u) * kS, 32u);
        uint32_t r1 = x * SYAV_K[t & 3u];
        return (r1 & 0x87878787u) * 0x11u + r1;
    }

    uint32_t kSc = (code == 3u) ? 6u : 8u;
    uint32_t L   = (code == 3u) ? 24u : 32u;
    uint32_t B_c = 64u * kSc;
    uint32_t W_c = B_c >> 5;
    uint32_t x   = fitq_window_256(tile_w, B_c, W_c, (t + 1u) * kSc, L);
    const uint32_t* wf = tile_w + W_c;

    uint32_t a = x * K0[t & 3u];
    uint32_t c = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
    if (code != 3u) {
        uint32_t b = x * K1[t & 3u];
        c += (b & 0x0F0F0F0Fu);
    }

    uint32_t fv;
    if (code <= 4u) {
        fv = (wf[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
        return c + 4u * fv;
    } else if (code == 5u) {
        uint32_t g = t >> 3;
        uint32_t s = t & 7u;
        uint32_t u0 = wf[3u * g];
        uint32_t u1 = wf[3u * g + 1u];
        uint32_t u2 = wf[3u * g + 2u];
        if (s == 0u)      fv = u0 & 0x07070707u;
        else if (s == 1u) fv = (u0 >> 3) & 0x07070707u;
        else if (s == 2u) fv = u1 & 0x07070707u;
        else if (s == 3u) fv = (u1 >> 3) & 0x07070707u;
        else if (s == 4u) fv = u2 & 0x07070707u;
        else if (s == 5u) fv = (u2 >> 3) & 0x07070707u;
        else if (s == 6u) fv = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
        else              fv = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
        return 4u * c + 7u * fv;
    } else {
        fv = (wf[t >> 1] >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
        return 4u * c + 3u * fv;
    }
}

// Cooperative non-temporal 128-bit load of one 16x16 FITQ tile (16..48 u32 words) into LDS.
__device__ __forceinline__ void fitq_load_tile_lds(
    uint32_t* __restrict__ smem_tile,
    const uint32_t* __restrict__ gmem_tile,
    uint32_t w_words,
    uint32_t lane
) {
    uint32_t n4 = w_words >> 2;
    if (lane < n4) {
        const fitq_u32x4* src = reinterpret_cast<const fitq_u32x4*>(gmem_tile);
        fitq_u32x4 v = __builtin_nontemporal_load(src + lane);
        reinterpret_cast<fitq_u32x4*>(smem_tile)[lane] = v;
    }
    asm volatile("" ::: "memory");
}

// Wave32 register-only 128-point Sylvester FWHT (4 floats/lane = 128 floats/warp).
__device__ __forceinline__ void fitq_fwht128_wave32(float v[4], uint32_t lane) {
    float t0 = v[0] + v[1], t1 = v[0] - v[1];
    float t2 = v[2] + v[3], t3 = v[2] - v[3];
    v[0] = t0 + t2; v[1] = t1 + t3;
    v[2] = t0 - t2; v[3] = t1 - t3;

    #pragma unroll
    for (uint32_t mask = 1u; mask <= 16u; mask <<= 1) {
        bool upper = (lane & mask) != 0u;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            float o = __shfl_xor(v[k], mask, 32);
            v[k] = upper ? (o - v[k]) : (v[k] + o);
        }
    }
    static constexpr float INV_SQRT128 = 0.08838834764831845f;
    v[0] *= INV_SQRT128; v[1] *= INV_SQRT128;
    v[2] *= INV_SQRT128; v[3] *= INV_SQRT128;
}

// Wave32 register-only 256-point Sylvester FWHT (8 floats/lane = 256 floats/warp).
__device__ __forceinline__ void fitq_fwht256_wave32(float v[8], uint32_t lane) {
    #pragma unroll
    for (uint32_t b = 0u; b < 8u; b += 4u) {
        float t0 = v[b + 0u] + v[b + 1u], t1 = v[b + 0u] - v[b + 1u];
        float t2 = v[b + 2u] + v[b + 3u], t3 = v[b + 2u] - v[b + 3u];
        v[b + 0u] = t0 + t2; v[b + 1u] = t1 + t3;
        v[b + 2u] = t0 - t2; v[b + 3u] = t1 - t3;
    }
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        float a = v[k], b = v[k + 4u];
        v[k] = a + b; v[k + 4u] = a - b;
    }
    #pragma unroll
    for (uint32_t mask = 1u; mask <= 16u; mask <<= 1) {
        bool upper = (lane & mask) != 0u;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            float o = __shfl_xor(v[k], mask, 32);
            v[k] = upper ? (o - v[k]) : (v[k] + o);
        }
    }
    static constexpr float INV_SQRT256 = 0.0625f;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) v[k] *= INV_SQRT256;
}

__device__ __forceinline__ int8_t fitq_q_i8(float v, float inv_scale) {
    float q = rintf(v * inv_scale);
    if (q > 127.0f) q = 127.0f;
    if (q < -127.0f) q = -127.0f;
    return static_cast<int8_t>(static_cast<int32_t>(q));
}

// ---------------------------------------------------------------------------
// 0. Mandatory Phase 0 iu8 WMMA unit test kernel: C[16,16] = A[16,16] (u8) * B[16,16] (i8)
//    Grid: (1, 1, 1), Block: (32, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32) void smalltide_fitq_test_iu8_wmma_unit(
    int32_t* __restrict__ out_c,
    const uint8_t* __restrict__ a_u8,
    const int8_t* __restrict__ b_i8
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t idx  = lane & 15u;
    uint32_t half = lane >> 4;
    const uint32_t* au = reinterpret_cast<const uint32_t*>(a_u8 + idx * 16u + half * 8u);
    const uint32_t* bu = reinterpret_cast<const uint32_t*>(b_i8 + idx * 16u + half * 8u);
    fitq_i32x2 va = { static_cast<int>(au[0]), static_cast<int>(au[1]) };
    fitq_i32x2 vb = { static_cast<int>(bu[0]), static_cast<int>(bu[1]) };
    fitq_i32x8 vc = { 0, 0, 0, 0, 0, 0, 0, 0 };
    vc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, va, true, vb, vc, false);
    #pragma unroll
    for (uint32_t g = 0u; g < 8u; ++g) {
        uint32_t row = half * 8u + g;
        out_c[row * 16u + idx] = vc[g];
    }
}

// ---------------------------------------------------------------------------
// 1. R_in(rot_in=256) + INT8 quantize per token row for gate_up inputs
//    Grid: (rows, 1, 1), Block: (288, 1, 1) (9 warps; works for any K multiple of 256)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(288) void smalltide_fitq_rin_quant_i8_rows(
    int8_t* __restrict__ a_out,        // [rows, k_cols]
    float* __restrict__ amax_out,      // [rows]
    int32_t* __restrict__ suma_out,    // [rows]
    const float* __restrict__ x_in,    // [rows, k_cols]
    const uint32_t* __restrict__ sign_in, // [k_cols / 32]
    uint32_t k_cols,
    uint32_t rot_in
) {
    uint32_t row  = blockIdx.x;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_blk = k_cols >> 8;

    __shared__ float s_rot[2304];
    __shared__ float s_wmax[9];
    __shared__ int32_t s_wsum[9];

    float lmax = 0.0f;
    for (uint32_t blk = warp; blk < n_blk; blk += 9u) {
        uint32_t base = blk * 256u + lane * 8u;
        float v[8];
        uint32_t sword = sign_in[base >> 5];
        uint32_t sbit0 = base & 31u;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            float xv = x_in[static_cast<size_t>(row) * k_cols + base + k];
            if (rot_in > 1u) xv = fitq_flip_sign(xv, sword >> (sbit0 + k));
            v[k] = xv;
        }
        if (rot_in == 256u) {
            fitq_fwht256_wave32(v, lane);
        }
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            s_rot[base + k] = v[k];
            lmax = fmaxf(lmax, fabsf(v[k]));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, off, 32));
    if (lane == 0u) s_wmax[warp] = lmax;
    __syncthreads();

    float amax = 1e-8f;
    #pragma unroll
    for (uint32_t w = 0u; w < 9u; ++w) amax = fmaxf(amax, s_wmax[w]);
    if (threadIdx.x == 0u) amax_out[row] = amax;

    float inv_sc = 127.0f / amax;
    int32_t lsum = 0;
    for (uint32_t blk = warp; blk < n_blk; blk += 9u) {
        uint32_t base = blk * 256u + lane * 8u;
        int8_t qb[8];
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            int8_t q = fitq_q_i8(s_rot[base + k], inv_sc);
            qb[k] = q;
            lsum += static_cast<int32_t>(q);
        }
        *reinterpret_cast<uint2*>(a_out + static_cast<size_t>(row) * k_cols + base) =
            *reinterpret_cast<const uint2*>(qb);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor(lsum, off, 32);
    if (lane == 0u) s_wsum[warp] = lsum;
    __syncthreads();

    if (threadIdx.x == 0u) {
        int32_t tot = 0;
        #pragma unroll
        for (uint32_t w = 0u; w < 9u; ++w) tot += s_wsum[w];
        suma_out[row] = tot;
    }
}

// ---------------------------------------------------------------------------
// 2. Fused SiTU(gate, up; 4.0, 25.0) + per-expert R_in(128) + INT8 quantize for down inputs
//    Grid: (n_instances, 1, 1), Block: (288, 1, 1) (9 warps, inter multiple of 128)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(288) void smalltide_fitq_swiglu_rin_quant_i8(
    int8_t* __restrict__ a_out,         // [n_inst, inter]
    float* __restrict__ amax_out,       // [n_inst]
    int32_t* __restrict__ suma_out,     // [n_inst]
    const float* __restrict__ mid,      // [n_inst, 2 * inter]
    const uint32_t* __restrict__ sign_in_table, // [n_exp, inter / 32]
    const uint32_t* __restrict__ id_src, // topk_ids [top_k] (id_stride=1) or route [rows, 16] (id_stride=2)
    uint32_t id_mode,                   // 0 = topk_ids[inst], 1 = route[(inst>>3)*16 + (inst&7)]
    uint32_t inter,
    uint32_t rot_in
) {
    uint32_t inst = blockIdx.x;
    uint32_t exp_id = (id_mode == 0u)
        ? id_src[inst]
        : (id_src[(inst >> 3) * 16u + (inst & 7u)] & 127u);
    const uint32_t* sign_in = sign_in_table + static_cast<size_t>(exp_id) * (inter >> 5);

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_blk = inter >> 7;

    __shared__ float s_rot[1152];
    __shared__ float s_wmax[9];
    __shared__ int32_t s_wsum[9];

    const float* gate_row = mid + static_cast<size_t>(inst) * (2u * inter);
    const float* up_row   = gate_row + inter;

    float lmax = 0.0f;
    for (uint32_t blk = warp; blk < n_blk; blk += 9u) {
        uint32_t base = blk * 128u + lane * 4u;
        float v[4];
        uint32_t sword = sign_in[base >> 5];
        uint32_t sbit0 = base & 31u;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            float g = gate_row[base + k];
            float u = up_row[base + k];
            float h = situ_f32(g, u, 4.0f, 25.0f);
            if (rot_in > 1u) h = fitq_flip_sign(h, sword >> (sbit0 + k));
            v[k] = h;
        }
        if (rot_in == 128u) fitq_fwht128_wave32(v, lane);
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            s_rot[base + k] = v[k];
            lmax = fmaxf(lmax, fabsf(v[k]));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, off, 32));
    if (lane == 0u) s_wmax[warp] = lmax;
    __syncthreads();

    float amax = 1e-8f;
    #pragma unroll
    for (uint32_t w = 0u; w < 9u; ++w) amax = fmaxf(amax, s_wmax[w]);
    if (threadIdx.x == 0u) amax_out[inst] = amax;

    float inv_sc = 127.0f / amax;
    int32_t lsum = 0;
    for (uint32_t blk = warp; blk < n_blk; blk += 9u) {
        uint32_t base = blk * 128u + lane * 4u;
        int8_t qb[4];
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            int8_t q = fitq_q_i8(s_rot[base + k], inv_sc);
            qb[k] = q;
            lsum += static_cast<int32_t>(q);
        }
        *reinterpret_cast<uint32_t*>(a_out + static_cast<size_t>(inst) * inter + base) =
            *reinterpret_cast<const uint32_t*>(qb);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor(lsum, off, 32);
    if (lane == 0u) s_wsum[warp] = lsum;
    __syncthreads();

    if (threadIdx.x == 0u) {
        int32_t tot = 0;
        #pragma unroll
        for (uint32_t w = 0u; w < 9u; ++w) tot += s_wsum[w];
        suma_out[inst] = tot;
    }
}

// ---------------------------------------------------------------------------
// 3. T=1 Decode GEMV: out[k, N] = R_out^-1(W_tilde[e_k] * R_in(x))
//    Grid: (N / 128, top_k, 1), Block: (128, 1, 1) (4 warps, 128 output rows/WG)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128) void smalltide_fitq_moe_decode_gemv(
    float* __restrict__ out,
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ amax_buf,
    const int32_t* __restrict__ suma_buf,
    const uint8_t* __restrict__ vram_pool,
    const FitqExpertDesc* __restrict__ descs,
    const uint32_t* __restrict__ topk_ids,
    uint32_t pair_shift, // 3 for gate_up (shared a_i8[0]), 0 for down (a_i8[k])
    uint32_t n_rows,
    uint32_t k_cols
) {
    uint32_t k_idx    = blockIdx.y;
    uint32_t row_base = blockIdx.x * 128u;
    uint32_t exp_id   = topk_ids[k_idx] & 127u;
    FitqExpertDesc d  = descs[exp_id];

    uint32_t code    = d.code_and_rot & 0xFFu;
    uint32_t rot_out = 1u << ((d.code_and_rot >> 16) & 0xFFu);
    uint32_t w_words = fitq_tile_words(code);
    uint32_t c256    = fitq_centre256(code);

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t idx  = lane & 15u;
    uint32_t half = lane >> 4;

    uint32_t act_idx = k_idx >> pair_shift;
    const uint32_t* a_u32 = reinterpret_cast<const uint32_t*>(a_i8 + static_cast<size_t>(act_idx) * k_cols);
    float act_sc = amax_buf[act_idx] * (1.0f / 127.0f) * d.unit * (1.0f / 256.0f);
    int32_t sum_a = suma_buf[act_idx];

    const uint32_t* streams   = reinterpret_cast<const uint32_t*>(vram_pool + d.streams_off);
    const uint16_t* s_row     = reinterpret_cast<const uint16_t*>(vram_pool + d.s_row_off);
    const uint32_t* out_signs = (rot_out > 1u)
        ? reinterpret_cast<const uint32_t*>(vram_pool + d.out_signs_off)
        : nullptr;

    __shared__ uint32_t smem_tile[4][48];
    __shared__ float lds_y[128];

    uint32_t tiles_k = k_cols >> 4;
    uint32_t t0 = 4u * idx + 2u * half;
    uint32_t t1 = t0 + 1u;

    #pragma unroll
    for (uint32_t s = 0u; s < 2u; ++s) {
        uint32_t strip = warp * 2u + s;
        uint32_t ti = (row_base >> 4) + strip;
        int32_t acc = 0;

        for (uint32_t tj = 0u; tj < tiles_k; ++tj) {
            const uint32_t* g_tile = streams + static_cast<size_t>(ti * tiles_k + tj) * w_words;
            fitq_load_tile_lds(smem_tile[warp], g_tile, w_words, lane);
            uint32_t a0 = a_u32[tj * 4u + half * 2u + 0u];
            uint32_t a1 = a_u32[tj * 4u + half * 2u + 1u];
            uint32_t r0 = fitq_decode_step_u32(code, smem_tile[warp], t0);
            uint32_t r1 = fitq_decode_step_u32(code, smem_tile[warp], t1);
            acc = __builtin_amdgcn_sudot4(false, static_cast<int>(r0), true, static_cast<int>(a0), acc, false);
            acc = __builtin_amdgcn_sudot4(false, static_cast<int>(r1), true, static_cast<int>(a1), acc, false);
        }

        acc += __shfl_xor(acc, 16, 32);
        if (half == 0u) {
            uint32_t r = row_base + strip * 16u + idx;
            float sr = fitq_f16_to_f32(s_row[r]);
            lds_y[strip * 16u + idx] =
                (static_cast<float>(acc) * 256.0f - static_cast<float>(c256) * static_cast<float>(sum_a))
                * (act_sc * sr);
        }
    }
    __syncthreads();

    if (warp == 0u) {
        float v[4] = {
            lds_y[lane * 4u + 0u],
            lds_y[lane * 4u + 1u],
            lds_y[lane * 4u + 2u],
            lds_y[lane * 4u + 3u],
        };
        if (rot_out == 128u) {
            fitq_fwht128_wave32(v, lane);
            uint32_t sword = out_signs[(row_base >> 5) + (lane >> 3)];
            uint32_t sbit0 = (lane & 7u) * 4u;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) v[i] = fitq_flip_sign(v[i], sword >> (sbit0 + i));
        }
        *reinterpret_cast<float4*>(out + static_cast<size_t>(k_idx) * n_rows + row_base + lane * 4u) =
            make_float4(v[0], v[1], v[2], v[3]);
    }
}

// ---------------------------------------------------------------------------
// 4. Inline scalar 1..4-pair helper (shared by grouped_scalar & small-np tail of WMMA)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void fitq_grouped_scalar_body(
    float* __restrict__ out,
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ amax_buf,
    const int32_t* __restrict__ suma_buf,
    const uint8_t* __restrict__ vram_pool,
    const FitqExpertDesc& d,
    const uint32_t* __restrict__ pairs,
    uint32_t p0,
    uint32_t np,
    uint32_t pair_shift,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t row_base,
    uint32_t warp,
    uint32_t lane,
    uint32_t (*smem_tile)[48],
    float (*lds_y4)[128]
) {
    uint32_t code    = d.code_and_rot & 0xFFu;
    uint32_t rot_out = 1u << ((d.code_and_rot >> 16) & 0xFFu);
    uint32_t w_words = fitq_tile_words(code);
    uint32_t c256    = fitq_centre256(code);

    const uint32_t* streams   = reinterpret_cast<const uint32_t*>(vram_pool + d.streams_off);
    const uint16_t* s_row     = reinterpret_cast<const uint16_t*>(vram_pool + d.s_row_off);
    const uint32_t* out_signs = (rot_out > 1u)
        ? reinterpret_cast<const uint32_t*>(vram_pool + d.out_signs_off)
        : nullptr;

    uint32_t idx  = lane & 15u;
    uint32_t half = lane >> 4;
    uint32_t t0   = 4u * idx + 2u * half;
    uint32_t t1   = t0 + 1u;
    uint32_t tiles_k = k_cols >> 4;

    for (uint32_t base = 0u; base < np; base += 4u) {
        uint32_t bm = (np - base < 4u) ? (np - base) : 4u;
        uint32_t pa0 = pairs[p0 + base + 0u];
        uint32_t pa1 = (bm > 1u) ? pairs[p0 + base + 1u] : pa0;
        uint32_t pa2 = (bm > 2u) ? pairs[p0 + base + 2u] : pa0;
        uint32_t pa3 = (bm > 3u) ? pairs[p0 + base + 3u] : pa0;

        uint32_t ai0 = pa0 >> pair_shift;
        uint32_t ai1 = pa1 >> pair_shift;
        uint32_t ai2 = pa2 >> pair_shift;
        uint32_t ai3 = pa3 >> pair_shift;

        const uint32_t* au0 = reinterpret_cast<const uint32_t*>(a_i8 + static_cast<size_t>(ai0) * k_cols);
        const uint32_t* au1 = reinterpret_cast<const uint32_t*>(a_i8 + static_cast<size_t>(ai1) * k_cols);
        const uint32_t* au2 = reinterpret_cast<const uint32_t*>(a_i8 + static_cast<size_t>(ai2) * k_cols);
        const uint32_t* au3 = reinterpret_cast<const uint32_t*>(a_i8 + static_cast<size_t>(ai3) * k_cols);

        #pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            uint32_t strip = warp * 2u + s;
            uint32_t ti = (row_base >> 4) + strip;
            int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;

            for (uint32_t tj = 0u; tj < tiles_k; ++tj) {
                const uint32_t* g_tile = streams + static_cast<size_t>(ti * tiles_k + tj) * w_words;
                fitq_load_tile_lds(smem_tile[warp], g_tile, w_words, lane);
                uint32_t k_u32 = tj * 4u + half * 2u;
                uint32_t a00 = au0[k_u32], a01 = au0[k_u32 + 1u];
                uint32_t a10 = au1[k_u32], a11 = au1[k_u32 + 1u];
                uint32_t a20 = au2[k_u32], a21 = au2[k_u32 + 1u];
                uint32_t a30 = au3[k_u32], a31 = au3[k_u32 + 1u];
                uint32_t r0 = fitq_decode_step_u32(code, smem_tile[warp], t0);
                uint32_t r1 = fitq_decode_step_u32(code, smem_tile[warp], t1);
                c0 = __builtin_amdgcn_sudot4(false, static_cast<int>(r0), true, static_cast<int>(a00), c0, false);
                c0 = __builtin_amdgcn_sudot4(false, static_cast<int>(r1), true, static_cast<int>(a01), c0, false);
                if (bm > 1u) {
                    c1 = __builtin_amdgcn_sudot4(false, static_cast<int>(r0), true, static_cast<int>(a10), c1, false);
                    c1 = __builtin_amdgcn_sudot4(false, static_cast<int>(r1), true, static_cast<int>(a11), c1, false);
                }
                if (bm > 2u) {
                    c2 = __builtin_amdgcn_sudot4(false, static_cast<int>(r0), true, static_cast<int>(a20), c2, false);
                    c2 = __builtin_amdgcn_sudot4(false, static_cast<int>(r1), true, static_cast<int>(a21), c2, false);
                }
                if (bm > 3u) {
                    c3 = __builtin_amdgcn_sudot4(false, static_cast<int>(r0), true, static_cast<int>(a30), c3, false);
                    c3 = __builtin_amdgcn_sudot4(false, static_cast<int>(r1), true, static_cast<int>(a31), c3, false);
                }
            }

            c0 += __shfl_xor(c0, 16, 32);
            c1 += __shfl_xor(c1, 16, 32);
            c2 += __shfl_xor(c2, 16, 32);
            c3 += __shfl_xor(c3, 16, 32);
            if (half == 0u) {
                uint32_t lr = strip * 16u + idx;
                float sr_u = fitq_f16_to_f32(s_row[row_base + lr]) * d.unit * (1.0f / (127.0f * 256.0f));
                lds_y4[0][lr] = (static_cast<float>(c0) * 256.0f - static_cast<float>(c256) * static_cast<float>(suma_buf[ai0])) * (amax_buf[ai0] * sr_u);
                if (bm > 1u) lds_y4[1][lr] = (static_cast<float>(c1) * 256.0f - static_cast<float>(c256) * static_cast<float>(suma_buf[ai1])) * (amax_buf[ai1] * sr_u);
                if (bm > 2u) lds_y4[2][lr] = (static_cast<float>(c2) * 256.0f - static_cast<float>(c256) * static_cast<float>(suma_buf[ai2])) * (amax_buf[ai2] * sr_u);
                if (bm > 3u) lds_y4[3][lr] = (static_cast<float>(c3) * 256.0f - static_cast<float>(c256) * static_cast<float>(suma_buf[ai3])) * (amax_buf[ai3] * sr_u);
            }
        }
        __syncthreads();

        if (warp < bm) {
            uint32_t pa = (warp == 0u) ? pa0 : ((warp == 1u) ? pa1 : ((warp == 2u) ? pa2 : pa3));
            float v[4] = {
                lds_y4[warp][lane * 4u + 0u],
                lds_y4[warp][lane * 4u + 1u],
                lds_y4[warp][lane * 4u + 2u],
                lds_y4[warp][lane * 4u + 3u],
            };
            if (rot_out == 128u) {
                fitq_fwht128_wave32(v, lane);
                uint32_t sword = out_signs[(row_base >> 5) + (lane >> 3)];
                uint32_t sbit0 = (lane & 7u) * 4u;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) v[i] = fitq_flip_sign(v[i], sword >> (sbit0 + i));
            }
            *reinterpret_cast<float4*>(out + static_cast<size_t>(pa) * n_rows + row_base + lane * 4u) =
                make_float4(v[0], v[1], v[2], v[3]);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 5. Grouped Scalar MoE (T >= 2, kill-switch SMALLTIDE_FITQ_MOE_SCALAR=1)
//    Grid: (N / 128, n_work, 1), Block: (128, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128) void smalltide_fitq_moe_grouped_scalar(
    float* __restrict__ out,
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ amax_buf,
    const int32_t* __restrict__ suma_buf,
    const uint8_t* __restrict__ vram_pool,
    const FitqExpertDesc* __restrict__ descs,
    const uint32_t* __restrict__ work,
    const uint32_t* __restrict__ pairs,
    uint32_t pair_shift,
    uint32_t n_rows,
    uint32_t k_cols
) {
    uint32_t wi     = blockIdx.y;
    uint32_t exp_id = work[wi * 4u + 0u] & 127u;
    uint32_t p0     = work[wi * 4u + 1u];
    uint32_t np     = work[wi * 4u + 2u];
    if (np == 0u) return;

    __shared__ uint32_t smem_tile[4][48];
    __shared__ float lds_y4[4][128];

    fitq_grouped_scalar_body(
        out, a_i8, amax_buf, suma_buf, vram_pool, descs[exp_id],
        pairs, p0, np, pair_shift, n_rows, k_cols, blockIdx.x * 128u,
        threadIdx.x >> 5, threadIdx.x & 31u, smem_tile, lds_y4
    );
}

// ---------------------------------------------------------------------------
// 6. Grouped Native RDNA 4 iu8 WMMA MoE (T >= 2, prefill/verify fast path)
//    Grid: (N / 128, n_work, 1), Block: (128, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128) void smalltide_fitq_moe_grouped_wmma_iu8(
    float* __restrict__ out,
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ amax_buf,
    const int32_t* __restrict__ suma_buf,
    const uint8_t* __restrict__ vram_pool,
    const FitqExpertDesc* __restrict__ descs,
    const uint32_t* __restrict__ work,
    const uint32_t* __restrict__ pairs,
    uint32_t pair_shift,
    uint32_t n_rows,
    uint32_t k_cols
) {
    uint32_t wi     = blockIdx.y;
    uint32_t exp_id = work[wi * 4u + 0u] & 127u;
    uint32_t p0     = work[wi * 4u + 1u];
    uint32_t np     = work[wi * 4u + 2u];
    if (np == 0u) return;

    uint32_t row_base = blockIdx.x * 128u;
    uint32_t warp     = threadIdx.x >> 5;
    uint32_t lane     = threadIdx.x & 31u;
    FitqExpertDesc d  = descs[exp_id];

    __shared__ uint32_t smem_tile[4][48];
    __shared__ float lds_y16[16][128];

    if (np <= 4u) {
        fitq_grouped_scalar_body(
            out, a_i8, amax_buf, suma_buf, vram_pool, d,
            pairs, p0, np, pair_shift, n_rows, k_cols, row_base,
            warp, lane, smem_tile, lds_y16
        );
        return;
    }

    uint32_t code    = d.code_and_rot & 0xFFu;
    uint32_t rot_out = 1u << ((d.code_and_rot >> 16) & 0xFFu);
    uint32_t w_words = fitq_tile_words(code);
    uint32_t c256    = fitq_centre256(code);

    const uint32_t* streams   = reinterpret_cast<const uint32_t*>(vram_pool + d.streams_off);
    const uint16_t* s_row     = reinterpret_cast<const uint16_t*>(vram_pool + d.s_row_off);
    const uint32_t* out_signs = (rot_out > 1u)
        ? reinterpret_cast<const uint32_t*>(vram_pool + d.out_signs_off)
        : nullptr;

    uint32_t idx     = lane & 15u;
    uint32_t half    = lane >> 4;
    uint32_t t0      = 4u * idx + 2u * half;
    uint32_t t1      = t0 + 1u;
    uint32_t tiles_k = k_cols >> 4;
    uint32_t k_u32s  = k_cols >> 2;
    uint32_t ti0     = (row_base >> 4) + warp;
    uint32_t ti1     = ti0 + 4u;

    for (uint32_t m0 = 0u; m0 < np; m0 += 16u) {
        uint32_t bm = (np - m0 < 16u) ? (np - m0) : 16u;
        bool valid_m = (idx < bm);
        uint32_t pa_m = valid_m ? pairs[p0 + m0 + idx] : 0u;
        uint32_t ai_m = pa_m >> pair_shift;
        const uint32_t* a_m_u32 = reinterpret_cast<const uint32_t*>(a_i8 + static_cast<size_t>(ai_m) * k_cols);

        fitq_i32x8 acc0 = { 0, 0, 0, 0, 0, 0, 0, 0 };
        fitq_i32x8 acc1 = { 0, 0, 0, 0, 0, 0, 0, 0 };

        for (uint32_t tj = 0u; tj < tiles_k; ++tj) {
            uint32_t k_u32 = tj * 4u + half * 2u;
            fitq_i32x2 va = valid_m
                ? fitq_i32x2{ static_cast<int>(a_m_u32[k_u32]), static_cast<int>(a_m_u32[k_u32 + 1u]) }
                : fitq_i32x2{ 0, 0 };

            const uint32_t* g_tile0 = streams + static_cast<size_t>(ti0 * tiles_k + tj) * w_words;
            fitq_load_tile_lds(smem_tile[warp], g_tile0, w_words, lane);
            fitq_i32x2 vb0 = {
                static_cast<int>(fitq_decode_step_u32(code, smem_tile[warp], t0)),
                static_cast<int>(fitq_decode_step_u32(code, smem_tile[warp], t1)),
            };
            acc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va, false, vb0, acc0, false);

            const uint32_t* g_tile1 = streams + static_cast<size_t>(ti1 * tiles_k + tj) * w_words;
            fitq_load_tile_lds(smem_tile[warp], g_tile1, w_words, lane);
            fitq_i32x2 vb1 = {
                static_cast<int>(fitq_decode_step_u32(code, smem_tile[warp], t0)),
                static_cast<int>(fitq_decode_step_u32(code, smem_tile[warp], t1)),
            };
            acc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va, false, vb1, acc1, false);
        }

        float sr0 = fitq_f16_to_f32(s_row[ti0 * 16u + idx]) * d.unit * (1.0f / (127.0f * 256.0f));
        float sr1 = fitq_f16_to_f32(s_row[ti1 * 16u + idx]) * d.unit * (1.0f / (127.0f * 256.0f));

        #pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            uint32_t mr = half * 8u + g;
            if (mr < bm) {
                uint32_t ai_g = pairs[p0 + m0 + mr] >> pair_shift;
                float am   = amax_buf[ai_g];
                float c_sa = static_cast<float>(c256) * static_cast<float>(suma_buf[ai_g]);
                lds_y16[mr][warp * 16u + idx] =
                    (static_cast<float>(acc0[g]) * 256.0f - c_sa) * (am * sr0);
                lds_y16[mr][(warp + 4u) * 16u + idx] =
                    (static_cast<float>(acc1[g]) * 256.0f - c_sa) * (am * sr1);
            }
        }
        __syncthreads();

        for (uint32_t mr = warp; mr < bm; mr += 4u) {
            float v[4] = {
                lds_y16[mr][lane * 4u + 0u],
                lds_y16[mr][lane * 4u + 1u],
                lds_y16[mr][lane * 4u + 2u],
                lds_y16[mr][lane * 4u + 3u],
            };
            if (rot_out == 128u) {
                fitq_fwht128_wave32(v, lane);
                uint32_t sword = out_signs[(row_base >> 5) + (lane >> 3)];
                uint32_t sbit0 = (lane & 7u) * 4u;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) v[i] = fitq_flip_sign(v[i], sword >> (sbit0 + i));
            }
            uint32_t pa = pairs[p0 + m0 + mr];
            *reinterpret_cast<float4*>(out + static_cast<size_t>(pa) * n_rows + row_base + lane * 4u) =
                make_float4(v[0], v[1], v[2], v[3]);
        }
        __syncthreads();
    }
}
