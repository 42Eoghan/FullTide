// Native GGML Q4_K GEMV Kernels for RDNA 4 (gfx1200, Wave32, 0 VGPR spill)
// Exact block_q4_K layout (144 bytes / 256 elements, 16-byte aligned):
//   bytes [0..2)   : f16 d
//   bytes [2..4)   : f16 dmin
//   bytes [4..16)  : uint8_t scales[12] (8 x 6-bit scales + 8 x 6-bit mins)
//   bytes [16..144): uint8_t qs[128]    (4 groups of 64 elems: 32 low nibbles + 32 high nibbles)
//
// Matches `smalltide_io::gguf_dequant::dequant_q4_k` bit-for-bit on weight decoding.

__device__ __forceinline__ float q4k_f16_to_f32(uint16_t bits) {
    _Float16 h;
    __builtin_memcpy(&h, &bits, 2);
    return static_cast<float>(h);
}

// Decode per-lane (d1, m1, d2, m2) for group `g = lane >> 3` (0..3) from the 16-byte block header.
__device__ __forceinline__ void q4k_decode_scales(
    uint4 hdr,
    uint32_t g,
    float& d1,
    float& m1,
    float& d2,
    float& m2
) {
    float d    = q4k_f16_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
    float dmin = q4k_f16_to_f32(static_cast<uint16_t>(hdr.x >> 16));

    uint32_t s0 = hdr.y;
    uint32_t s1 = hdr.z;
    uint32_t s2 = hdr.w;

    // Bit-parallel unpack of 8 x 6-bit scales and 8 x 6-bit mins (exact `get_scale_min_k4`):
    //   sc03 bytes 0..3 = sc[0..3], mn03 bytes 0..3 = m[0..3]
    //   sc47 bytes 0..3 = sc[4..7], mn47 bytes 0..3 = m[4..7]
    uint32_t sc03 = s0 & 0x3F3F3F3Fu;
    uint32_t mn03 = s1 & 0x3F3F3F3Fu;
    uint32_t sc47 = (s2 & 0x0F0F0F0Fu) | ((s0 & 0xC0C0C0C0u) >> 2);
    uint32_t mn47 = ((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 & 0xC0C0C0C0u) >> 2);

    uint32_t sc_w = (g < 2u) ? sc03 : sc47;
    uint32_t mn_w = (g < 2u) ? mn03 : mn47;
    uint32_t sh   = (g & 1u) << 4; // 0 for g=0,2; 16 for g=1,3

    d1 = d    * static_cast<float>((sc_w >> sh) & 0xFFu);
    d2 = d    * static_cast<float>((sc_w >> (sh + 8u)) & 0xFFu);
    m1 = dmin * static_cast<float>((mn_w >> sh) & 0xFFu);
    m2 = dmin * static_cast<float>((mn_w >> (sh + 8u)) & 0xFFu);
}

// Dot 8 Q4_K elements (4 low nibbles + 4 high nibbles in `q4`) against `x_lo`, `x_hi`.
__device__ __forceinline__ float q4k_dot8(
    uint32_t q4,
    float d1,
    float m1,
    float d2,
    float m2,
    float4 x_lo,
    float4 x_hi,
    float sum_x_lo,
    float sum_x_hi
) {
    float dot_lo = fmaf(static_cast<float>(q4 & 0xFu),         x_lo.x,
                   fmaf(static_cast<float>((q4 >> 8) & 0xFu),  x_lo.y,
                   fmaf(static_cast<float>((q4 >> 16) & 0xFu), x_lo.z,
                        static_cast<float>((q4 >> 24) & 0xFu) * x_lo.w)));
    float dot_hi = fmaf(static_cast<float>((q4 >> 4) & 0xFu),  x_hi.x,
                   fmaf(static_cast<float>((q4 >> 12) & 0xFu), x_hi.y,
                   fmaf(static_cast<float>((q4 >> 20) & 0xFu), x_hi.z,
                        static_cast<float>((q4 >> 28) & 0xFu) * x_hi.w)));
    float v = fmaf(d1, dot_lo, -m1 * sum_x_lo);
    v = fmaf(d2, dot_hi, v);
    v = fmaf(-m2, sum_x_hi, v);
    return v;
}

// ---------------------------------------------------------------------------
// 1. Q4_K GEMV (T = 1 decode / prefill last-token lm_head):
//    y[n] = sum_k dequant_q4_k(W[n, k]) * x[k]
//    Grid : (ceil(n_rows / 8), 1, 1)
//    Block: (128, 1, 1) -> 4 Wave32 warps, 2 output rows per warp.
//    Uses regular L2-cached loads (144-byte blocks straddle 128-byte L2 cache lines;
//    regular loads coalesce adjacent hdr+qs lines with zero re-fetch) and keeps
//    2 blocks x 2 rows (576 bytes) in flight per iteration for high GDDR6 bandwidth.
//    k_cols MUST be a multiple of 256 (Inkling-2-Mini: 2304 = 9 * 256).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128) void smalltide_gemv_q4_k_f32(
    float* __restrict__ y,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_q4k,
    uint32_t n_rows,
    uint32_t k_cols
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row0 = (blockIdx.x * 4u + warp) * 2u;
    if (row0 >= n_rows) return;
    uint32_t row1 = row0 + 1u;

    uint32_t n_blocks = k_cols >> 8; // k_cols / 256
    size_t row_bytes = static_cast<size_t>(n_blocks) * 144u;
    const uint8_t* w0 = w_q4k + static_cast<size_t>(row0) * row_bytes;

    const float4* xv = reinterpret_cast<const float4*>(x);
    uint32_t g = lane >> 3;          // 0..3 (which 64-elem group)
    uint32_t x_off_lo = (g << 4) + (lane & 7u);
    uint32_t x_off_hi = x_off_lo + 8u;

    if (row1 < n_rows) {
        const uint8_t* w1 = w0 + row_bytes;
        float acc0_a = 0.0f, acc0_b = 0.0f;
        float acc1_a = 0.0f, acc1_b = 0.0f;

        uint32_t b = 0u;
        for (; b + 1u < n_blocks; b += 2u) {
            const uint8_t* b0a = w0 + static_cast<size_t>(b) * 144u;
            const uint8_t* b0b = b0a + 144u;
            const uint8_t* b1a = w1 + static_cast<size_t>(b) * 144u;
            const uint8_t* b1b = b1a + 144u;

            // Issue all 4 block headers + 4 coalesced 128B qs loads before ALU
            uint4 hdr0a = *reinterpret_cast<const uint4*>(b0a);
            uint32_t q0a = reinterpret_cast<const uint32_t*>(b0a + 16u)[lane];
            uint4 hdr1a = *reinterpret_cast<const uint4*>(b1a);
            uint32_t q1a = reinterpret_cast<const uint32_t*>(b1a + 16u)[lane];

            uint4 hdr0b = *reinterpret_cast<const uint4*>(b0b);
            uint32_t q0b = reinterpret_cast<const uint32_t*>(b0b + 16u)[lane];
            uint4 hdr1b = *reinterpret_cast<const uint4*>(b1b);
            uint32_t q1b = reinterpret_cast<const uint32_t*>(b1b + 16u)[lane];

            uint32_t xbase_a = b << 6;
            float4 x_lo_a = xv[xbase_a + x_off_lo];
            float4 x_hi_a = xv[xbase_a + x_off_hi];
            float s_lo_a = (x_lo_a.x + x_lo_a.y) + (x_lo_a.z + x_lo_a.w);
            float s_hi_a = (x_hi_a.x + x_hi_a.y) + (x_hi_a.z + x_hi_a.w);

            float d1, m1, d2, m2;
            q4k_decode_scales(hdr0a, g, d1, m1, d2, m2);
            acc0_a += q4k_dot8(q0a, d1, m1, d2, m2, x_lo_a, x_hi_a, s_lo_a, s_hi_a);
            q4k_decode_scales(hdr1a, g, d1, m1, d2, m2);
            acc1_a += q4k_dot8(q1a, d1, m1, d2, m2, x_lo_a, x_hi_a, s_lo_a, s_hi_a);

            uint32_t xbase_b = (b + 1u) << 6;
            float4 x_lo_b = xv[xbase_b + x_off_lo];
            float4 x_hi_b = xv[xbase_b + x_off_hi];
            float s_lo_b = (x_lo_b.x + x_lo_b.y) + (x_lo_b.z + x_lo_b.w);
            float s_hi_b = (x_hi_b.x + x_hi_b.y) + (x_hi_b.z + x_hi_b.w);

            q4k_decode_scales(hdr0b, g, d1, m1, d2, m2);
            acc0_b += q4k_dot8(q0b, d1, m1, d2, m2, x_lo_b, x_hi_b, s_lo_b, s_hi_b);
            q4k_decode_scales(hdr1b, g, d1, m1, d2, m2);
            acc1_b += q4k_dot8(q1b, d1, m1, d2, m2, x_lo_b, x_hi_b, s_lo_b, s_hi_b);
        }
        if (b < n_blocks) {
            const uint8_t* b0a = w0 + static_cast<size_t>(b) * 144u;
            const uint8_t* b1a = w1 + static_cast<size_t>(b) * 144u;
            uint4 hdr0a = *reinterpret_cast<const uint4*>(b0a);
            uint32_t q0a = reinterpret_cast<const uint32_t*>(b0a + 16u)[lane];
            uint4 hdr1a = *reinterpret_cast<const uint4*>(b1a);
            uint32_t q1a = reinterpret_cast<const uint32_t*>(b1a + 16u)[lane];

            uint32_t xbase_a = b << 6;
            float4 x_lo_a = xv[xbase_a + x_off_lo];
            float4 x_hi_a = xv[xbase_a + x_off_hi];
            float s_lo_a = (x_lo_a.x + x_lo_a.y) + (x_lo_a.z + x_lo_a.w);
            float s_hi_a = (x_hi_a.x + x_hi_a.y) + (x_hi_a.z + x_hi_a.w);

            float d1, m1, d2, m2;
            q4k_decode_scales(hdr0a, g, d1, m1, d2, m2);
            acc0_a += q4k_dot8(q0a, d1, m1, d2, m2, x_lo_a, x_hi_a, s_lo_a, s_hi_a);
            q4k_decode_scales(hdr1a, g, d1, m1, d2, m2);
            acc1_a += q4k_dot8(q1a, d1, m1, d2, m2, x_lo_a, x_hi_a, s_lo_a, s_hi_a);
        }

        float sum0 = wave32_sum(acc0_a + acc0_b);
        float sum1 = wave32_sum(acc1_a + acc1_b);
        if (lane == 0u) {
            y[row0] = sum0;
            y[row1] = sum1;
        }
    } else {
        float acc0 = 0.0f;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk0 = w0 + static_cast<size_t>(b) * 144u;
            uint4 hdr0 = *reinterpret_cast<const uint4*>(blk0);
            uint32_t q0 = reinterpret_cast<const uint32_t*>(blk0 + 16u)[lane];

            uint32_t xbase = b << 6;
            float4 x_lo = xv[xbase + x_off_lo];
            float4 x_hi = xv[xbase + x_off_hi];
            float s_lo = (x_lo.x + x_lo.y) + (x_lo.z + x_lo.w);
            float s_hi = (x_hi.x + x_hi.y) + (x_hi.z + x_hi.w);

            float d1, m1, d2, m2;
            q4k_decode_scales(hdr0, g, d1, m1, d2, m2);
            acc0 += q4k_dot8(q0, d1, m1, d2, m2, x_lo, x_hi, s_lo, s_hi);
        }
        float sum0 = wave32_sum(acc0);
        if (lane == 0u) y[row0] = sum0;
    }
}

// ---------------------------------------------------------------------------
// 2. Q4_K Batched-Rows GEMV (T = 1..8 verify / multi-token logits):
//    y[m, n] = sum_k dequant_q4_k(W[n, k]) * x[m, k]
//    Grid : (ceil(n_rows / 4), 1, 1)
//    Block: (128, 1, 1) -> 4 Wave32 warps, 1 output row per warp.
//    Uses regular L2-cached loads with 2 blocks in flight per iteration (zero barriers,
//    full overlap between GDDR6 weight fetches and FMA), decoding each Q4_K block ONCE
//    across all m_rows <= 8!
//    k_cols MUST be a multiple of 256.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128) void smalltide_gemv_q4_k_rows_f32(
    float* __restrict__ y,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_q4k,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row  = blockIdx.x * 4u + warp;
    if (row >= n_rows) return;

    uint32_t n_blocks = k_cols >> 8;
    const uint8_t* w_row = w_q4k + static_cast<size_t>(row) * static_cast<size_t>(n_blocks) * 144u;

    uint32_t g = lane >> 3;
    uint32_t x_off_lo = (g << 4) + (lane & 7u);
    uint32_t x_off_hi = x_off_lo + 8u;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    auto accum_blk = [&](uint4 hdr, uint32_t q4, uint32_t xbase) {
        float d1, m1, d2, m2;
        q4k_decode_scales(hdr, g, d1, m1, d2, m2);

        float w0 = fmaf(d1, static_cast<float>(q4 & 0xFu),         -m1);
        float w1 = fmaf(d1, static_cast<float>((q4 >> 8) & 0xFu),  -m1);
        float w2 = fmaf(d1, static_cast<float>((q4 >> 16) & 0xFu), -m1);
        float w3 = fmaf(d1, static_cast<float>((q4 >> 24) & 0xFu), -m1);
        float w4 = fmaf(d2, static_cast<float>((q4 >> 4) & 0xFu),  -m2);
        float w5 = fmaf(d2, static_cast<float>((q4 >> 12) & 0xFu), -m2);
        float w6 = fmaf(d2, static_cast<float>((q4 >> 20) & 0xFu), -m2);
        float w7 = fmaf(d2, static_cast<float>((q4 >> 28) & 0xFu), -m2);

        #pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) {
            if (m < m_rows) {
                const float4* xv = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * k_cols);
                float4 x_lo = xv[xbase + x_off_lo];
                float4 x_hi = xv[xbase + x_off_hi];
                float a = acc[m];
                a = fmaf(w0, x_lo.x, a);
                a = fmaf(w1, x_lo.y, a);
                a = fmaf(w2, x_lo.z, a);
                a = fmaf(w3, x_lo.w, a);
                a = fmaf(w4, x_hi.x, a);
                a = fmaf(w5, x_hi.y, a);
                a = fmaf(w6, x_hi.z, a);
                a = fmaf(w7, x_hi.w, a);
                acc[m] = a;
            }
        }
    };

    uint32_t b = 0u;
    for (; b + 1u < n_blocks; b += 2u) {
        const uint8_t* ba = w_row + static_cast<size_t>(b) * 144u;
        const uint8_t* bb = ba + 144u;
        uint4 hdra = *reinterpret_cast<const uint4*>(ba);
        uint32_t qa = reinterpret_cast<const uint32_t*>(ba + 16u)[lane];
        uint4 hdrb = *reinterpret_cast<const uint4*>(bb);
        uint32_t qb = reinterpret_cast<const uint32_t*>(bb + 16u)[lane];
        accum_blk(hdra, qa, b << 6);
        accum_blk(hdrb, qb, (b + 1u) << 6);
    }
    if (b < n_blocks) {
        const uint8_t* ba = w_row + static_cast<size_t>(b) * 144u;
        uint4 hdra = *reinterpret_cast<const uint4*>(ba);
        uint32_t qa = reinterpret_cast<const uint32_t*>(ba + 16u)[lane];
        accum_blk(hdra, qa, b << 6);
    }

    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        if (m < m_rows) {
            float sum = wave32_sum(acc[m]);
            if (lane == 0u) {
                y[static_cast<size_t>(m) * n_rows + row] = sum;
            }
        }
    }
}
