#include "dense_dequant.h"
#include "cuda_dense_fp16.h"

namespace {
#if defined(__CUDACC__) && !defined(INK_CUDA_DENSE_GFX12_LAYOUT)
using namespace ink_cuda_dense;

__device__ __forceinline__ uint32_t dequant_pair(const ink_quant::block_q4_K &b, uint k16, uint frag, float d, float dm) {
    const uint j = k16 / 2;
    const auto sm = ink_quant::q4k_scale_min(b, j, d, dm);
    const uint l = (k16 & 1u) * 16u + frag;
    const uint16_t p16 = *reinterpret_cast<const uint16_t *>(b.qs + (j >> 1) * 32u + l);
    const uint sh = (j & 1u) * 4u;
    const uint q0 = (p16 >> sh) & 15u;
    const uint q1 = (p16 >> (sh + 8u)) & 15u;
    return pair(float(q0) * sm.scale - sm.min, float(q1) * sm.scale - sm.min);
}

__device__ __forceinline__ uint32_t dequant_pair(const ink_quant::block_q5_K &b, uint k16, uint frag, float d, float dm) {
    const uint j = k16 / 2;
    const auto sm = ink_quant::q5k_scale_min(b, j, d, dm);
    const uint l = (k16 & 1u) * 16u + frag;
    const uint16_t lo16 = *reinterpret_cast<const uint16_t *>(b.qs + (j >> 1) * 32u + l);
    const uint16_t hi16 = *reinterpret_cast<const uint16_t *>(b.qh + l);
    const uint sh = (j & 1u) * 4u;
    const uint q0 = ((lo16 >> sh) & 15u) | (((hi16 >> j) & 1u) << 4u);
    const uint q1 = ((lo16 >> (sh + 8u)) & 15u) | (((hi16 >> (j + 8u)) & 1u) << 4u);
    return pair(float(q0) * sm.scale - sm.min, float(q1) * sm.scale - sm.min);
}

__device__ __forceinline__ uint32_t dequant_pair(const ink_quant::block_q6_K &b, uint k16, uint frag, float d, float) {
    const uint n = k16 / 8, g = k16 / 2 % 4, l0 = k16 % 2 * 16;
    const uint l = l0 + frag;
    const float scale = d * float(b.scales[8 * n + 2 * g + l0 / 16]);
    const uint16_t lo16 = *reinterpret_cast<const uint16_t *>(b.ql + 64 * n + (g & 1) * 32 + l);
    const uint16_t hi16 = *reinterpret_cast<const uint16_t *>(b.qh + 32 * n + l);
    const uint sh_lo = (g >> 1) * 4u, sh_hi = g * 2u;
    const uint q0 = ((lo16 >> sh_lo) & 15u) | (((hi16 >> sh_hi) & 3u) << 4u);
    const uint q1 = ((lo16 >> (sh_lo + 8u)) & 15u) | (((hi16 >> (sh_hi + 8u)) & 3u) << 4u);
    return pair((float(q0) - 32.0f) * scale, (float(q1) - 32.0f) * scale);
}

template<class Block>
__device__ __forceinline__ uint32_t dequant_pair(const Block &b, uint k16, uint frag, float d, float) {
    float w[2];
    ink_quant::lowbit_weights(b, k16 * 16 + frag, d, w);
    return pair(w[0], w[1]);
}

template<bool TwoTiles, class Block>
__device__ __forceinline__ void project(const Seg &s, uint stride, uint row0, uint token,
                                       uint lane_id, const uchar *base, float *A) {
    const Lane lane(lane_id);
    const auto *w0 = reinterpret_cast<const Block *>(base + (row0 + lane.group) * s.row_bytes);
    const auto *w1 = reinterpret_cast<const Block *>(base + (row0 + lane.group + 8) * s.row_bytes);
    const float *x = A + (token + lane.group) * stride + s.in_off + lane.pair_k;
    Tile c, c2;
    for (uint k = 0; k < s.K; k += 256, ++w0, ++w1) {
        const float d0 = __half2float(w0->d), d1 = __half2float(w1->d);
        float dm0 = 0, dm1 = 0;
        if constexpr (std::is_same_v<Block, ink_quant::block_q5_K> || std::is_same_v<Block, ink_quant::block_q4_K>) {
            dm0 = __half2float(w0->dmin);
            dm1 = __half2float(w1->dmin);
        }
        // Keep each K16 dependent on the previous one without unrolling an
        // entire 256-column block into overlapping weight/activation lifetimes.
#pragma unroll 1
        for (uint i = 0; i < 16; ++i) {
            const uint f = lane.pair_k;
            const Weights w{dequant_pair(*w0, i, f, d0, dm0), dequant_pair(*w1, i, f, d1, dm1),
                            dequant_pair(*w0, i, f + 8, d0, dm0), dequant_pair(*w1, i, f + 8, d1, dm1)};
            const float *lo = x + k + i * 16, *hi = lo + 8 * stride;
            c.add(w, lo, hi);
            if constexpr (TwoTiles) c2.add(w, lo + 16 * stride, hi + 16 * stride);
        }
    }
    float *y = A + token * stride + s.out_off + row0;
    c.store(y, stride, lane);
    if constexpr (TwoTiles) c2.store(y + 16 * stride, stride, lane);
}
#else
__device__ __forceinline__ U8x8 bytes(const uchar *p) {
    U8x8 result;
    ink_memcpy(&result, p, sizeof(result));
    return result;
}

__device__ __forceinline__ F16x8 fragment(const ink_quant::block_q4_K &b, uint k16, uint frag, float d, float dm) {
    const uint j = k16 >> 1;
    const auto sm = ink_quant::q4k_scale_min(b, j, d, dm);
    const uint l = (k16 & 1u) * 16u + frag;
    const U8x8 q = (bytes(b.qs + (j >> 1) * 32u + l) >> ((j & 1u) * 4u)) & 15;
    const F32x8 fq = ink_u8x8_to_f32x8(q);
    return ink_f32x8_to_f16x8(fq * sm.scale - sm.min);
}

// Within a K block all eight lanes' values belong to the same scale group.
__device__ __forceinline__ F16x8 fragment(const ink_quant::block_q5_K &b, uint k16, uint frag, float d, float dm) {
    const uint j = k16 >> 1;
    const auto sm = ink_quant::q5k_scale_min(b, j, d, dm);
    const uint l = (k16 & 1u) * 16u + frag;
    const U8x8 lo = bytes(b.qs + (j >> 1) * 32u + l), hi = bytes(b.qh + l);
    const U8x8 q = ((lo >> ((j & 1u) * 4u)) & 15) | (((hi >> j) & 1) << 4);
    const F32x8 fq = ink_u8x8_to_f32x8(q);
    return ink_f32x8_to_f16x8(fq * sm.scale - sm.min);
}

__device__ __forceinline__ F16x8 fragment(const ink_quant::block_q6_K &b, uint k16, uint frag, float d, float) {
    const uint n = k16 >> 3, g = (k16 >> 1) & 3u, l0 = (k16 & 1u) * 16u;
    const uint l = l0 + frag;
    const U8x8 lo = bytes(b.ql + 64u * n + (g & 1u) * 32u + l), hi = bytes(b.qh + 32u * n + l);
    const U8x8 q = ((lo >> ((g >> 1) * 4u)) & 15) | (((hi >> (g * 2u)) & 3) << 4);
    const F32x8 fq = ink_u8x8_to_f32x8(q) - 32.0f;
    const float scale = d * float(b.scales[8u * n + 2u * g + (l0 >> 4)]);
    return ink_f32x8_to_f16x8(fq * scale);
}

template<class Block>
__device__ __forceinline__ F16x8 fragment(const Block &b, uint k16, uint frag, float d, float) {
    float w[8];
    ink_quant::lowbit_weights(b, k16 * 16u + frag, d, w);
    F32x8 v;
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) v[i] = w[i];
    return ink_f32x8_to_f16x8(v);
}

__device__ __forceinline__ uint4 activation_u4(const float *x) {
    const auto *p = reinterpret_cast<const float4 *>(x);
    const float4 lo = p[0], hi = p[1];
    F32x8 v;
    v[0] = lo.x; v[1] = lo.y; v[2] = lo.z; v[3] = lo.w;
    v[4] = hi.x; v[5] = hi.y; v[6] = hi.z; v[7] = hi.w;
    return __builtin_bit_cast(uint4, ink_f32x8_to_f16x8(v));
}

// 4-tile (up to 64 tokens/CTA) LDS-staged FP16 WMMA on RDNA4:
// stages 4 K16 sub-blocks (64 cols) x NT tiles in 8 KB LDS so all 4 waves reuse FP16
// activations and every weight row is read half as often with ~100 VGPRs instead of 184.
template<uint NT, class Block>
__device__ __forceinline__ void project_lds(
    const Seg &s, uint stride, uint row0, uint token0, uint lane,
    const uchar *base, float *A, uint4 (&x_lds)[4][4][2][16]
) {
    const uint tid = threadIdx.x;
    const uint col = lane & 15u, plane = lane >> 4, frag = plane * 8u;
    const uint load_tok = tid >> 3;     // 0..15
    const uint load_kc = tid & 7u;      // 0..7 (4 k16 x 2 planes = 64 floats)
    const uint load_kl = load_kc >> 1;  // 0..3
    const uint load_pl = load_kc & 1u;  // 0..1

    const auto *w = reinterpret_cast<const Block *>(base + (row0 + col) * s.row_bytes);
    F32x8 c[NT]{};

    for (uint k = 0; k < s.K; k += 256u, ++w) {
        const float d = __half2float(w->d);
        float dm = 0.0f;
        if constexpr (std::is_same_v<Block, ink_quant::block_q5_K> || std::is_same_v<Block, ink_quant::block_q4_K>) {
            dm = __half2float(w->dmin);
        }
        #pragma unroll 1
        for (uint k_base = 0; k_base < 16u; k_base += 4u) {
            const float *xp = A + (token0 + load_tok) * stride + s.in_off + k + k_base * 16u + load_kc * 8u;
            #pragma unroll
            for (uint t = 0; t < NT; ++t) {
                x_lds[load_kl][t][load_pl][load_tok] = activation_u4(xp + t * 16u * stride);
            }
            __syncthreads();

            #pragma unroll 1
            for (uint kl = 0; kl < 4u; ++kl) {
                const WmmaF16Frag wf = ink_wmma_prep_f16(fragment(*w, k_base + kl, frag, d, dm));
                #pragma unroll
                for (uint t = 0; t < NT; ++t) {
                    const WmmaF16Frag xf = ink_wmma_f16_from_planes(
                        [&](uint32_t pl) { return __builtin_bit_cast(F16x8, x_lds[kl][t][pl][col]); }, plane);
                    c[t] = ink_wmma_f16_native(wf, xf, c[t]);
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (uint t = 0; t < NT; ++t) {
        c[t] = ink_wmma_finish(c[t]);
        float *y = A + (token0 + t * 16u + col) * stride + s.out_off + row0 + frag;
        ink_memcpy(y, &c[t], sizeof(c[t]));
    }
}

template<class Block>
__device__ __forceinline__ void project(const Seg &s, uint stride, uint row0, uint token,
                                       uint lane, uint tokens, const uchar *base, float *A,
                                       uint4 (&x_lds)[4][4][2][16]) {
    const uint rem = tokens - token;
    if (rem >= 64u) project_lds<4, Block>(s, stride, row0, token, lane, base, A, x_lds);
    else if (rem >= 48u) project_lds<3, Block>(s, stride, row0, token, lane, base, A, x_lds);
    else if (rem >= 32u) project_lds<2, Block>(s, stride, row0, token, lane, base, A, x_lds);
    else project_lds<1, Block>(s, stride, row0, token, lane, base, A, x_lds);
}
#endif

#if defined(__CUDACC__) && !defined(INK_CUDA_DENSE_GFX12_LAYOUT)
template<class Block>
__device__ __forceinline__ void project(const Seg &s, uint stride, uint row0, uint token,
                                       uint lane, uint tokens, const uchar *base, float *A) {
    if (token + 32 <= tokens) project<true, Block>(s, stride, row0, token, lane, base, A);
    else project<false, Block>(s, stride, row0, token, lane, base, A);
}
#endif

#if defined(__CUDACC__) && !defined(INK_CUDA_DENSE_GFX12_LAYOUT)
// 64 rows x up to 64 tokens per CTA. The four warps share fp16 activations staged in shared
// memory 64 K columns at a time, and each warp reuses one dequantized A fragment for up to
// eight n8 tiles. Every output still takes one m16n8k16 per K16 step, in K order, with the
// operands project<TwoTiles> gives it (the same dequant_pair weights, the same pair()
// rounding of the activations), so the results are identical.
constexpr uint QK_KC = 64;              // K columns staged per pass
constexpr uint QK_ROW = QK_KC / 2 + 4;  // words per staged token; the 4 extra words make B reads conflict-free
struct QkStage { uint32_t x[64][QK_ROW]; };

template<uint NT, class Block>
__device__ __forceinline__ void project_staged(const Seg &s, uint stride, uint row0, uint token0,
                                               uint lane_id, const uchar *base, float *A, QkStage &st) {
    const Lane lane(lane_id);
    const uint tid = threadIdx.x;
    const auto *w0 = reinterpret_cast<const Block *>(base + (row0 + lane.group) * s.row_bytes);
    const auto *w1 = reinterpret_cast<const Block *>(base + (row0 + lane.group + 8) * s.row_bytes);
    float c[2 * NT][4] = {};
    for (uint k = 0; k < s.K; k += 256, ++w0, ++w1) {
        const float d0 = __half2float(w0->d), d1 = __half2float(w1->d);
        float dm0 = 0, dm1 = 0;
        if constexpr (std::is_same_v<Block, ink_quant::block_q5_K> || std::is_same_v<Block, ink_quant::block_q4_K>) {
            dm0 = __half2float(w0->dmin);
            dm1 = __half2float(w1->dmin);
        }
        for (uint kc = 0; kc < 256; kc += QK_KC) {
            // NT*16 tokens x 64 columns, 16 float4 per token, converted once for all four warps.
            #pragma unroll
            for (uint it = 0; it < NT * 2; ++it) {
                const uint idx = it * 128 + tid, tok = idx / 16, q4 = idx % 16;
                const float4 v = *reinterpret_cast<const float4 *>(
                    A + (token0 + tok) * stride + s.in_off + k + kc + q4 * 4);
                *reinterpret_cast<uint2 *>(&st.x[tok][q4 * 2]) = make_uint2(pair(v.x, v.y), pair(v.z, v.w));
            }
            __syncthreads();
#pragma unroll 1
            for (uint i = kc / 16; i < (kc + QK_KC) / 16; ++i) {
                const uint f = lane.pair_k;
                const Weights w{dequant_pair(*w0, i, f, d0, dm0), dequant_pair(*w1, i, f, d1, dm1),
                                dequant_pair(*w0, i, f + 8, d0, dm0), dequant_pair(*w1, i, f + 8, d1, dm1)};
                // Word of the K pair (16i + 2t, +1) in this pass; +4 words is K + 8.
                const uint col = (i * 16 - kc + f) / 2;
                #pragma unroll
                for (uint n = 0; n < 2 * NT; ++n) {
                    const uint32_t *row = st.x[n * 8 + lane.group];
                    ink_cuda_mma::mma_f16_m16n8k16(w.a0, w.a1, w.a2, w.a3, row[col], row[col + 4],
                                                   c[n][0], c[n][1], c[n][2], c[n][3]);
                }
            }
            __syncthreads();
        }
    }
    // Tile::store per n8 tile: C lanes hold tokens 2t, 2t+1 of rows g and g+8.
    float *y = A + token0 * stride + s.out_off + row0;
    #pragma unroll
    for (uint n = 0; n < 2 * NT; ++n) {
        float *out = y + (n * 8 + lane.pair_k) * stride + lane.group;
        out[0] = c[n][0];
        out[stride] = c[n][1];
        out[8] = c[n][2];
        out[stride + 8] = c[n][3];
    }
}

template<class Block>
__device__ __forceinline__ void project_staged(const Seg &s, uint stride, uint row0, uint token,
                                               uint lane, uint tokens, const uchar *base, float *A,
                                               QkStage &st) {
    const uint rem = tokens - token;  // a multiple of 16 (covered_rows)
    if (rem >= 64) project_staged<4, Block>(s, stride, row0, token, lane, base, A, st);
    else if (rem >= 48) project_staged<3, Block>(s, stride, row0, token, lane, base, A, st);
    else if (rem >= 32) project_staged<2, Block>(s, stride, row0, token, lane, base, A, st);
    else project_staged<1, Block>(s, stride, row0, token, lane, base, A, st);
}
#endif
} // namespace

INK_KERNEL(k_mv_qk_wmma) {
    (void)KV; (void)CS; (void)toks;
    const auto &batch = arg<MvQ8Args>(packed_args);
    const auto &args = batch.mv;
    uint si = 0;
    while (si + 1 < args.nseg && blockIdx.x >= args.seg[si + 1].tg_start) ++si;
    const Seg &s = args.seg[si];
    const uint row0 = (blockIdx.x - s.tg_start) * 64 + threadIdx.x / 32 * 16;
    const uchar *base = (s.weight_src == 1 ? PB : W) + ((ulong(s.w_hi) << 32) | s.w_lo);
    const uint lane = threadIdx.x % 32;
#if defined(__CUDACC__) && !defined(INK_CUDA_DENSE_GFX12_LAYOUT)
    const uint token = blockIdx.y * 32;
    if (s.wtype == 12) project<ink_quant::block_q4_K>(s, args.tstride, row0, token, lane, batch.tokens, base, A);
    else if (s.wtype == 13) project<ink_quant::block_q5_K>(s, args.tstride, row0, token, lane, batch.tokens, base, A);
    else if (s.wtype == 18) project<ink_quant::block_iq3_xxs>(s, args.tstride, row0, token, lane, batch.tokens, base, A);
    else if (s.wtype == 23) project<ink_quant::block_iq4_xs>(s, args.tstride, row0, token, lane, batch.tokens, base, A);
    else project<ink_quant::block_q6_K>(s, args.tstride, row0, token, lane, batch.tokens, base, A);
#else
    __shared__ uint4 x_lds[4][4][2][16];
    const uint token = blockIdx.y * 64u;
    if (s.wtype == 12) project<ink_quant::block_q4_K>(s, args.tstride, row0, token, lane, batch.tokens, base, A, x_lds);
    else if (s.wtype == 13) project<ink_quant::block_q5_K>(s, args.tstride, row0, token, lane, batch.tokens, base, A, x_lds);
    else if (s.wtype == 18) project<ink_quant::block_iq3_xxs>(s, args.tstride, row0, token, lane, batch.tokens, base, A, x_lds);
    else if (s.wtype == 23) project<ink_quant::block_iq4_xs>(s, args.tstride, row0, token, lane, batch.tokens, base, A, x_lds);
    else project<ink_quant::block_q6_K>(s, args.tstride, row0, token, lane, batch.tokens, base, A, x_lds);
#endif
}

#if defined(__CUDACC__) && !defined(INK_CUDA_DENSE_GFX12_LAYOUT)
// k_mv_qk_wmma with 64-token tiles and staged activations (CUDA only; grid y = tokens / 64).
INK_KERNEL(k_mv_qk_wmma64) {
    (void)KV; (void)CS; (void)toks;
    const auto &batch = arg<MvQ8Args>(packed_args);
    const auto &args = batch.mv;
    uint si = 0;
    while (si + 1 < args.nseg && blockIdx.x >= args.seg[si + 1].tg_start) ++si;
    const Seg &s = args.seg[si];
    const uint row0 = (blockIdx.x - s.tg_start) * 64 + threadIdx.x / 32 * 16;
    const uchar *base = (s.weight_src == 1 ? PB : W) + ((ulong(s.w_hi) << 32) | s.w_lo);
    const uint lane = threadIdx.x % 32;
    const uint token = blockIdx.y * 64;
    __shared__ QkStage st;
    if (s.wtype == 12) project_staged<ink_quant::block_q4_K>(s, args.tstride, row0, token, lane, batch.tokens, base, A, st);
    else if (s.wtype == 13) project_staged<ink_quant::block_q5_K>(s, args.tstride, row0, token, lane, batch.tokens, base, A, st);
    else if (s.wtype == 18) project_staged<ink_quant::block_iq3_xxs>(s, args.tstride, row0, token, lane, batch.tokens, base, A, st);
    else if (s.wtype == 23) project_staged<ink_quant::block_iq4_xs>(s, args.tstride, row0, token, lane, batch.tokens, base, A, st);
    else project_staged<ink_quant::block_q6_K>(s, args.tstride, row0, token, lane, batch.tokens, base, A, st);
}
#endif
