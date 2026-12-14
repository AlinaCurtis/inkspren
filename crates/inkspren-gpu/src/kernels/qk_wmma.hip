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

#if defined(__CUDACC__) && !defined(INK_CUDA_DENSE_GFX12_LAYOUT)
namespace {
// k_mv_qk_wmma64 with the raw K-quant blocks staged through shared memory (CUDA only, lever 4,
// DENSE_PREFILL.md, 2026-12-12). k_mv_qk_wmma64 dequantizes each lane's fragments with 2-byte
// loads straight from global memory (one warp load touches 16 rows), so warps waited on the load
// queue (ncu: lg_throttle 42 %, tensor pipe 9 %), and every CTA converted its own activations.
// Here each 256-column superblock of the CTA's 64 rows is copied into shared memory with
// coalesced 8-byte loads one superblock ahead (each row keeps its byte offset mod 8, so every
// field keeps the alignment it has in global memory), and the activations arrive as FP16 pairs
// from k_quant_x_f16 (the same __floats2half2_rn pairs, made once per token instead of once per
// CTA), staged 64 columns at a time one stage ahead. The fragments are dequant_pair's, read from
// the shared copy, and every output gets the same m16n8k16 sequence in K order, so the result
// is bit-identical. Host conditions: Q4_K/Q5_K/Q6_K, an 8-byte-aligned weight offset, whole
// 64-row tiles, K % 256 == 0, FP16 activations at in2_off with in2_off and the stride % 4 == 0.
template <uint Bytes> struct QkStageLayout {
    static constexpr uint bytes = Bytes;
    static constexpr uint wpr = (Bytes + 6u + 7u) / 8u;                // 8-byte words per row copy
    static constexpr uint pitch = ((2u * wpr + 3u) / 8u) * 8u + 4u;    // words per row, = 4 mod 8
};
template <class B> struct QkBlockStage;
template <> struct QkBlockStage<ink_quant::block_q4_K> : QkStageLayout<144> {};
template <> struct QkBlockStage<ink_quant::block_q5_K> : QkStageLayout<176> {};
template <> struct QkBlockStage<ink_quant::block_q6_K> : QkStageLayout<210> {};
constexpr uint QKS_WS = 64u * 60u;   // the largest pitch (Q6_K: 60 words)
constexpr uint QKS_XP = 36u;         // words per staged token (32 used)

template <uint NT, class Block>
__device__ __forceinline__ void project_blocks(const Seg &s, uint stride, uint cta_row0, uint token0,
                                               const uchar *base, float *A, uint32_t *ws, uint32_t *xs) {
    constexpr uint BB = QkBlockStage<Block>::bytes, WPR = QkBlockStage<Block>::wpr, PITCH = QkBlockStage<Block>::pitch;
    const uint tid = threadIdx.x, lane = tid % 32u, warp = tid / 32u;
    const uint group = lane / 4u, f = 2u * (lane % 4u);
    constexpr uint WITEMS = 64u * WPR, WPER = (WITEMS + 127u) / 128u;
    constexpr uint XITEMS = NT * 16u * 8u, XPER = (XITEMS + 127u) / 128u;
    uint2 wr[WPER];
    uint4 xr[XPER];
    const size_t rb = s.row_bytes;
    const uchar *wbase = base + size_t(cta_row0) * rb;
    auto wload = [&](uint kb) {
        #pragma unroll
        for (uint m = 0; m < WPER; ++m) {
            const uint i = tid + 128u * m;
            if (WITEMS % 128u == 0 || i < WITEMS) {
                const size_t at = size_t(i / WPR) * rb + kb * BB;
                wr[m] = *reinterpret_cast<const uint2 *>(wbase + (at & ~size_t(7)) + (i % WPR) * 8u);
            }
        }
    };
    auto wstore = [&]() {
        #pragma unroll
        for (uint m = 0; m < WPER; ++m) {
            const uint i = tid + 128u * m;
            if (WITEMS % 128u == 0 || i < WITEMS)
                *reinterpret_cast<uint2 *>(ws + (i / WPR) * PITCH + (i % WPR) * 2u) = wr[m];
        }
    };
    const uint32_t *xbase = reinterpret_cast<const uint32_t *>(A + size_t(token0) * stride + uint(s.in2_off));
    auto xload = [&](uint kstage) {
        #pragma unroll
        for (uint m = 0; m < XPER; ++m) {
            const uint i = tid + 128u * m;
            if (XITEMS % 128u == 0 || i < XITEMS)
                xr[m] = *reinterpret_cast<const uint4 *>(xbase + size_t(i / 8u) * stride + kstage * 32u + (i % 8u) * 4u);
        }
    };
    auto xstore = [&]() {
        #pragma unroll
        for (uint m = 0; m < XPER; ++m) {
            const uint i = tid + 128u * m;
            if (XITEMS % 128u == 0 || i < XITEMS)
                *reinterpret_cast<uint4 *>(xs + (i / 8u) * QKS_XP + (i % 8u) * 4u) = xr[m];
        }
    };
    float c[2 * NT][4] = {};
    const uint nkb = s.K / 256u;
    const uint r0 = warp * 16u + group, r1 = r0 + 8u;
    wload(0);
    xload(0);
    wstore();
    xstore();
    __syncthreads();
    for (uint kb = 0; kb < nkb; ++kb) {
        const uint o0 = uint((size_t(r0) * rb + kb * BB) & 7u), o1 = uint((size_t(r1) * rb + kb * BB) & 7u);
        const auto &w0 = *reinterpret_cast<const Block *>(reinterpret_cast<const uchar *>(ws + r0 * PITCH) + o0);
        const auto &w1 = *reinterpret_cast<const Block *>(reinterpret_cast<const uchar *>(ws + r1 * PITCH) + o1);
        const float d0 = __half2float(w0.d), d1 = __half2float(w1.d);
        float dm0 = 0, dm1 = 0;
        if constexpr (std::is_same_v<Block, ink_quant::block_q5_K> || std::is_same_v<Block, ink_quant::block_q4_K>) {
            dm0 = __half2float(w0.dmin);
            dm1 = __half2float(w1.dmin);
        }
        if (kb + 1u < nkb) wload(kb + 1u);
        for (uint kc = 0; kc < 4u; ++kc) {
            const uint st = kb * 4u + kc;
            const bool more = st + 1u < nkb * 4u;
            if (more) xload(st + 1u);
#pragma unroll 1
            for (uint ii = 0; ii < 4u; ++ii) {
                const uint i = kc * 4u + ii;
                const Weights w{dequant_pair(w0, i, f, d0, dm0), dequant_pair(w1, i, f, d1, dm1),
                                dequant_pair(w0, i, f + 8, d0, dm0), dequant_pair(w1, i, f + 8, d1, dm1)};
                const uint col = ii * 8u + f / 2u;
                #pragma unroll
                for (uint n = 0; n < 2 * NT; ++n) {
                    const uint32_t *row = xs + (n * 8u + group) * QKS_XP;
                    ink_cuda_mma::mma_f16_m16n8k16(w.a0, w.a1, w.a2, w.a3, row[col], row[col + 4],
                                                   c[n][0], c[n][1], c[n][2], c[n][3]);
                }
            }
            __syncthreads();
            if (more) xstore();
            if (kc == 3u && kb + 1u < nkb) wstore();
            __syncthreads();
        }
    }
    float *y = A + size_t(token0) * stride + s.out_off + cta_row0 + warp * 16u;
    #pragma unroll
    for (uint n = 0; n < 2 * NT; ++n) {
        float *out = y + (n * 8u + f) * stride + group;
        out[0] = c[n][0];
        out[stride] = c[n][1];
        out[8] = c[n][2];
        out[stride + 8] = c[n][3];
    }
}

template <class Block>
__device__ __forceinline__ void project_blocks(const Seg &s, uint stride, uint row0, uint token, uint tokens,
                                               const uchar *base, float *A, uint32_t *ws, uint32_t *xs) {
    const uint rem = tokens - token;  // a multiple of 16 (covered_rows)
    if (rem >= 64) project_blocks<4, Block>(s, stride, row0, token, base, A, ws, xs);
    else if (rem >= 48) project_blocks<3, Block>(s, stride, row0, token, base, A, ws, xs);
    else if (rem >= 32) project_blocks<2, Block>(s, stride, row0, token, base, A, ws, xs);
    else project_blocks<1, Block>(s, stride, row0, token, base, A, ws, xs);
}
} // namespace

// FP16 activations for k_mv_qk_staged: segment z's K floats at in_off -> K/2 half pairs at
// in2_off, for each of `tokens` rows (grid x * 256 threads cover K/4, one float4 each).
namespace {
// Segment z of a launch's MvArgs, read at a constant offset (a runtime index into the copied
// argument struct would put it in local memory).
template <uint I>
__device__ __forceinline__ Seg qk_seg_at(const ArgPack &pack) {
    Seg s;
    ink_memcpy(&s, pack.bytes + offsetof(MvArgs, seg) + I * sizeof(Seg), sizeof(Seg));
    return s;
}

__device__ __forceinline__ Seg qk_seg(const ArgPack &pack, uint z) {
    switch (z) {
        case 0: return qk_seg_at<0>(pack);
        case 1: return qk_seg_at<1>(pack);
        case 2: return qk_seg_at<2>(pack);
        case 3: return qk_seg_at<3>(pack);
        case 4: return qk_seg_at<4>(pack);
        case 5: return qk_seg_at<5>(pack);
        case 6: return qk_seg_at<6>(pack);
        case 7: return qk_seg_at<7>(pack);
        case 8: return qk_seg_at<8>(pack);
        case 9: return qk_seg_at<9>(pack);
        case 10: return qk_seg_at<10>(pack);
        default: return qk_seg_at<11>(pack);
    }
}
} // namespace

INK_KERNEL(k_quant_x_f16) {
    (void)W; (void)PB; (void)KV; (void)CS; (void)toks;
    uint tstride, tokens;
    ink_memcpy(&tstride, packed_args.bytes + offsetof(MvArgs, tstride), sizeof(uint));
    ink_memcpy(&tokens, packed_args.bytes + offsetof(MvQ8Args, tokens), sizeof(uint));
    const Seg s = qk_seg(packed_args, blockIdx.z);
    const uint tok = blockIdx.y, q = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= tokens || q >= s.K / 4u) return;
    const size_t row = size_t(tok) * tstride;
    const float4 v = *reinterpret_cast<const float4 *>(A + row + s.in_off + 4u * q);
    *reinterpret_cast<uint2 *>(A + row + uint(s.in2_off) + 2u * q) =
        make_uint2(ink_cuda_dense::pair(v.x, v.y), ink_cuda_dense::pair(v.z, v.w));
}

// grid x = 64-row tiles over all segments, y = tokens / 64; the host checks the conditions above.
INK_KERNEL(k_mv_qk_staged) {
    (void)KV; (void)CS; (void)toks;
    const auto &batch = arg<MvQ8Args>(packed_args);
    const auto &args = batch.mv;
    uint si = 0;
    while (si + 1 < args.nseg && blockIdx.x >= args.seg[si + 1].tg_start) ++si;
    const Seg &s = args.seg[si];
    const uint row0 = (blockIdx.x - s.tg_start) * 64;
    const uchar *base = (s.weight_src == 1 ? PB : W) + ((ulong(s.w_hi) << 32) | s.w_lo);
    const uint token = blockIdx.y * 64;
    __shared__ __align__(16) uint32_t ws[QKS_WS];
    __shared__ __align__(16) uint32_t xs[64u * QKS_XP];
    if (s.wtype == 12) project_blocks<ink_quant::block_q4_K>(s, args.tstride, row0, token, batch.tokens, base, A, ws, xs);
    else if (s.wtype == 13) project_blocks<ink_quant::block_q5_K>(s, args.tstride, row0, token, batch.tokens, base, A, ws, xs);
    else project_blocks<ink_quant::block_q6_K>(s, args.tstride, row0, token, batch.tokens, base, A, ws, xs);
}

namespace {
// Lever 4 v2 (2026-12-14):
// 1. Hoists scale decoding across (k16 = 2j, 2j+1) and (frag = f, f+8), cutting scale extractions
//    and shared loads by 4x on Q4_K/Q5_K and 2x on Q6_K while preserving exact IEEE-754 arithmetic.
// 2. Replaces 16 scalar LDS.U32 activation loads per K16 step with ldmatrix.m8n8.x4.shared.b16 over
//    a zero-padding 32-word XOR-swizzled activation stage (chunk c ^ (tok & 7)), keeping total
//    shared memory at 15,360 + 16,384 = 31,744 B <= 32 KB even at 128 tokens/CTA so 2 CTAs/SM run
//    on all three K-quant formats (including Q6_K).
// 3. 128-token tiles (NT = 8 per warp in k_mv_qk_staged128) amortize both global weight reads and
//    per-warp weight dequantization over twice as many Tensor Core MMAs.
struct QkRowFrag2 {
    uint32_t e_lo, e_hi;
    uint32_t o_lo, o_hi;
};

__device__ __forceinline__ QkRowFrag2 dequant_group2(
    const ink_quant::block_q4_K &b, uint j, uint f, float d, float dm
) {
    const auto sm = ink_quant::q4k_scale_min(b, j, d, dm);
    const uchar *qp = b.qs + (j >> 1) * 32u + f;
    const uint16_t e0 = *reinterpret_cast<const uint16_t *>(qp);
    const uint16_t e1 = *reinterpret_cast<const uint16_t *>(qp + 8u);
    const uint16_t o0 = *reinterpret_cast<const uint16_t *>(qp + 16u);
    const uint16_t o1 = *reinterpret_cast<const uint16_t *>(qp + 24u);
    const uint sh = (j & 1u) * 4u;
    auto cvt = [&](uint16_t p) {
        return ink_cuda_dense::pair(float((p >> sh) & 15u) * sm.scale - sm.min,
                                    float((p >> (sh + 8u)) & 15u) * sm.scale - sm.min);
    };
    return {cvt(e0), cvt(e1), cvt(o0), cvt(o1)};
}

__device__ __forceinline__ QkRowFrag2 dequant_group2(
    const ink_quant::block_q5_K &b, uint j, uint f, float d, float dm
) {
    const auto sm = ink_quant::q5k_scale_min(b, j, d, dm);
    const uchar *qp = b.qs + (j >> 1) * 32u + f;
    const uchar *hp = b.qh + f;
    const uint16_t elo0 = *reinterpret_cast<const uint16_t *>(qp);
    const uint16_t elo1 = *reinterpret_cast<const uint16_t *>(qp + 8u);
    const uint16_t olo0 = *reinterpret_cast<const uint16_t *>(qp + 16u);
    const uint16_t olo1 = *reinterpret_cast<const uint16_t *>(qp + 24u);
    const uint16_t ehi0 = *reinterpret_cast<const uint16_t *>(hp);
    const uint16_t ehi1 = *reinterpret_cast<const uint16_t *>(hp + 8u);
    const uint16_t ohi0 = *reinterpret_cast<const uint16_t *>(hp + 16u);
    const uint16_t ohi1 = *reinterpret_cast<const uint16_t *>(hp + 24u);
    const uint sh = (j & 1u) * 4u;
    auto cvt = [&](uint16_t lo16, uint16_t hi16) {
        const uint q0 = ((lo16 >> sh) & 15u) | (((hi16 >> j) & 1u) << 4u);
        const uint q1 = ((lo16 >> (sh + 8u)) & 15u) | (((hi16 >> (j + 8u)) & 1u) << 4u);
        return ink_cuda_dense::pair(float(q0) * sm.scale - sm.min, float(q1) * sm.scale - sm.min);
    };
    return {cvt(elo0, ehi0), cvt(elo1, ehi1), cvt(olo0, ohi0), cvt(olo1, ohi1)};
}

__device__ __forceinline__ QkRowFrag2 dequant_group2(
    const ink_quant::block_q6_K &b, uint j, uint f, float d, float
) {
    const uint n = j >> 2, g = j & 3u;
    const uint16_t sc16 = *reinterpret_cast<const uint16_t *>(b.scales + 8u * n + 2u * g);
    const float se = d * float(int8_t(sc16 & 0xffu));
    const float so = d * float(int8_t(sc16 >> 8));
    const uchar *lp = b.ql + 64u * n + (g & 1u) * 32u + f;
    const uchar *hp = b.qh + 32u * n + f;
    const uint16_t elo0 = *reinterpret_cast<const uint16_t *>(lp);
    const uint16_t elo1 = *reinterpret_cast<const uint16_t *>(lp + 8u);
    const uint16_t olo0 = *reinterpret_cast<const uint16_t *>(lp + 16u);
    const uint16_t olo1 = *reinterpret_cast<const uint16_t *>(lp + 24u);
    const uint16_t ehi0 = *reinterpret_cast<const uint16_t *>(hp);
    const uint16_t ehi1 = *reinterpret_cast<const uint16_t *>(hp + 8u);
    const uint16_t ohi0 = *reinterpret_cast<const uint16_t *>(hp + 16u);
    const uint16_t ohi1 = *reinterpret_cast<const uint16_t *>(hp + 24u);
    const uint sh_lo = (g >> 1) * 4u, sh_hi = g * 2u;
    auto cvt = [&](uint16_t lo16, uint16_t hi16, float scale) {
        const uint q0 = ((lo16 >> sh_lo) & 15u) | (((hi16 >> sh_hi) & 3u) << 4u);
        const uint q1 = ((lo16 >> (sh_lo + 8u)) & 15u) | (((hi16 >> (sh_hi + 8u)) & 3u) << 4u);
        return ink_cuda_dense::pair((float(q0) - 32.0f) * scale, (float(q1) - 32.0f) * scale);
    };
    return {cvt(elo0, ehi0, se), cvt(elo1, ehi1, se), cvt(olo0, ohi0, so), cvt(olo1, ohi1, so)};
}

__device__ __forceinline__ void qk_ldsm_x4(
    const uint32_t *p, uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3
) {
    const uint32_t addr = uint32_t(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

template <uint NT, class Block>
__device__ __forceinline__ void project_blocks_v2(
    const Seg &s, uint stride, uint cta_row0, uint token0,
    const uchar *base, float *A, uint32_t *ws, uint32_t *xs
) {
    constexpr uint BB = QkBlockStage<Block>::bytes, WPR = QkBlockStage<Block>::wpr, PITCH = QkBlockStage<Block>::pitch;
    const uint tid = threadIdx.x, lane = tid % 32u, warp = tid / 32u;
    const uint group = lane / 4u, f = 2u * (lane % 4u);
    const uint lm = lane / 8u, lr = lane % 8u;
    constexpr uint WITEMS = 64u * WPR, WPER = (WITEMS + 127u) / 128u;
    constexpr uint XPER = NT; // NT * 16 tokens * 8 uint4s / 128 threads == NT
    uint2 wr[WPER];
    uint4 xr[XPER];
    const size_t rb = s.row_bytes;
    const uchar *wbase = base + size_t(cta_row0) * rb;
    auto wload = [&](uint kb) {
        #pragma unroll
        for (uint m = 0; m < WPER; ++m) {
            const uint i = tid + 128u * m;
            if (WITEMS % 128u == 0 || i < WITEMS) {
                const size_t at = size_t(i / WPR) * rb + kb * BB;
                wr[m] = *reinterpret_cast<const uint2 *>(wbase + (at & ~size_t(7)) + (i % WPR) * 8u);
            }
        }
    };
    auto wstore = [&]() {
        #pragma unroll
        for (uint m = 0; m < WPER; ++m) {
            const uint i = tid + 128u * m;
            if (WITEMS % 128u == 0 || i < WITEMS)
                *reinterpret_cast<uint2 *>(ws + (i / WPR) * PITCH + (i % WPR) * 2u) = wr[m];
        }
    };
    const uint32_t *xbase = reinterpret_cast<const uint32_t *>(A + size_t(token0) * stride + uint(s.in2_off));
    auto xload = [&](uint kstage) {
        #pragma unroll
        for (uint m = 0; m < XPER; ++m) {
            const uint i = tid + 128u * m;
            xr[m] = *reinterpret_cast<const uint4 *>(xbase + size_t(i / 8u) * stride + kstage * 32u + (i % 8u) * 4u);
        }
    };
    auto xstore = [&]() {
        #pragma unroll
        for (uint m = 0; m < XPER; ++m) {
            const uint i = tid + 128u * m;
            const uint tok = i / 8u, c = i % 8u;
            *reinterpret_cast<uint4 *>(xs + tok * 32u + (c ^ (tok & 7u)) * 4u) = xr[m];
        }
    };
    float c[2 * NT][4] = {};
    const uint nkb = s.K / 256u;
    const uint r0 = warp * 16u + group, r1 = r0 + 8u;
    wload(0);
    xload(0);
    wstore();
    xstore();
    __syncthreads();
    for (uint kb = 0; kb < nkb; ++kb) {
        const uint o0 = uint((size_t(r0) * rb + kb * BB) & 7u), o1 = uint((size_t(r1) * rb + kb * BB) & 7u);
        const auto &w0 = *reinterpret_cast<const Block *>(reinterpret_cast<const uchar *>(ws + r0 * PITCH) + o0);
        const auto &w1 = *reinterpret_cast<const Block *>(reinterpret_cast<const uchar *>(ws + r1 * PITCH) + o1);
        const float d0 = __half2float(w0.d), d1 = __half2float(w1.d);
        float dm0 = 0, dm1 = 0;
        if constexpr (std::is_same_v<Block, ink_quant::block_q5_K> || std::is_same_v<Block, ink_quant::block_q4_K>) {
            dm0 = __half2float(w0.dmin);
            dm1 = __half2float(w1.dmin);
        }
        if (kb + 1u < nkb) wload(kb + 1u);
        for (uint kc = 0; kc < 4u; ++kc) {
            const uint st = kb * 4u + kc;
            const bool more = st + 1u < nkb * 4u;
            if (more) xload(st + 1u);
            #pragma unroll 1
            for (uint jp = 0; jp < 2u; ++jp) {
                const uint j = kc * 2u + jp;
                const QkRowFrag2 f0 = dequant_group2(w0, j, f, d0, dm0);
                const QkRowFrag2 f1 = dequant_group2(w1, j, f, d1, dm1);
                const uint ce = (4u * jp + (lm & 1u)) ^ lr;
                const uint co = (4u * jp + 2u + (lm & 1u)) ^ lr;
                const uint r_off = ((lm >> 1) * 8u + lr) * 32u;
                #pragma unroll
                for (uint t = 0; t < NT; ++t) {
                    uint32_t x0, x1, x2, x3;
                    qk_ldsm_x4(xs + t * 16u * 32u + r_off + ce * 4u, x0, x1, x2, x3);
                    ink_cuda_mma::mma_f16_m16n8k16(f0.e_lo, f1.e_lo, f0.e_hi, f1.e_hi, x0, x1,
                                                   c[2 * t][0], c[2 * t][1], c[2 * t][2], c[2 * t][3]);
                    ink_cuda_mma::mma_f16_m16n8k16(f0.e_lo, f1.e_lo, f0.e_hi, f1.e_hi, x2, x3,
                                                   c[2 * t + 1][0], c[2 * t + 1][1], c[2 * t + 1][2], c[2 * t + 1][3]);
                }
                #pragma unroll
                for (uint t = 0; t < NT; ++t) {
                    uint32_t x0, x1, x2, x3;
                    qk_ldsm_x4(xs + t * 16u * 32u + r_off + co * 4u, x0, x1, x2, x3);
                    ink_cuda_mma::mma_f16_m16n8k16(f0.o_lo, f1.o_lo, f0.o_hi, f1.o_hi, x0, x1,
                                                   c[2 * t][0], c[2 * t][1], c[2 * t][2], c[2 * t][3]);
                    ink_cuda_mma::mma_f16_m16n8k16(f0.o_lo, f1.o_lo, f0.o_hi, f1.o_hi, x2, x3,
                                                   c[2 * t + 1][0], c[2 * t + 1][1], c[2 * t + 1][2], c[2 * t + 1][3]);
                }
            }
            __syncthreads();
            if (more) xstore();
            if (kc == 3u && kb + 1u < nkb) wstore();
            __syncthreads();
        }
    }
    float *y = A + size_t(token0) * stride + s.out_off + cta_row0 + warp * 16u;
    #pragma unroll
    for (uint n = 0; n < 2 * NT; ++n) {
        float *out = y + (n * 8u + f) * stride + group;
        out[0] = c[n][0];
        out[stride] = c[n][1];
        out[8] = c[n][2];
        out[stride + 8] = c[n][3];
    }
}

template <class Block>
__device__ __forceinline__ void dispatch_blocks_v2_64(
    const Seg &s, uint stride, uint row0, uint token, uint tokens,
    const uchar *base, float *A, uint32_t *ws, uint32_t *xs
) {
    const uint rem = tokens - token;
    if (rem >= 64) project_blocks_v2<4, Block>(s, stride, row0, token, base, A, ws, xs);
    else if (rem >= 48) project_blocks_v2<3, Block>(s, stride, row0, token, base, A, ws, xs);
    else if (rem >= 32) project_blocks_v2<2, Block>(s, stride, row0, token, base, A, ws, xs);
    else project_blocks_v2<1, Block>(s, stride, row0, token, base, A, ws, xs);
}

template <class Block>
__device__ __forceinline__ void dispatch_blocks_v2_128(
    const Seg &s, uint stride, uint row0, uint token, uint tokens,
    const uchar *base, float *A, uint32_t *ws, uint32_t *xs
) {
    const uint rem = tokens - token;
    if (rem >= 128) project_blocks_v2<8, Block>(s, stride, row0, token, base, A, ws, xs);
    else if (rem >= 112) project_blocks_v2<7, Block>(s, stride, row0, token, base, A, ws, xs);
    else if (rem >= 96) project_blocks_v2<6, Block>(s, stride, row0, token, base, A, ws, xs);
    else if (rem >= 80) project_blocks_v2<5, Block>(s, stride, row0, token, base, A, ws, xs);
    else if (rem >= 64) project_blocks_v2<4, Block>(s, stride, row0, token, base, A, ws, xs);
    else if (rem >= 48) project_blocks_v2<3, Block>(s, stride, row0, token, base, A, ws, xs);
    else if (rem >= 32) project_blocks_v2<2, Block>(s, stride, row0, token, base, A, ws, xs);
    else project_blocks_v2<1, Block>(s, stride, row0, token, base, A, ws, xs);
}
} // namespace

INK_KERNEL(k_mv_qk_staged64_v2) {
    (void)KV; (void)CS; (void)toks;
    const auto &batch = arg<MvQ8Args>(packed_args);
    const auto &args = batch.mv;
    uint si = 0;
    while (si + 1 < args.nseg && blockIdx.x >= args.seg[si + 1].tg_start) ++si;
    const Seg &s = args.seg[si];
    const uint row0 = (blockIdx.x - s.tg_start) * 64;
    const uchar *base = (s.weight_src == 1 ? PB : W) + ((ulong(s.w_hi) << 32) | s.w_lo);
    const uint token = blockIdx.y * 64;
    __shared__ __align__(16) uint32_t ws[QKS_WS];
    __shared__ __align__(16) uint32_t xs[64u * 32u];
    if (s.wtype == 12) dispatch_blocks_v2_64<ink_quant::block_q4_K>(s, args.tstride, row0, token, batch.tokens, base, A, ws, xs);
    else if (s.wtype == 13) dispatch_blocks_v2_64<ink_quant::block_q5_K>(s, args.tstride, row0, token, batch.tokens, base, A, ws, xs);
    else dispatch_blocks_v2_64<ink_quant::block_q6_K>(s, args.tstride, row0, token, batch.tokens, base, A, ws, xs);
}

INK_KERNEL(k_mv_qk_staged128) {
    (void)KV; (void)CS; (void)toks;
    const auto &batch = arg<MvQ8Args>(packed_args);
    const auto &args = batch.mv;
    uint si = 0;
    while (si + 1 < args.nseg && blockIdx.x >= args.seg[si + 1].tg_start) ++si;
    const Seg &s = args.seg[si];
    const uint row0 = (blockIdx.x - s.tg_start) * 64;
    const uchar *base = (s.weight_src == 1 ? PB : W) + ((ulong(s.w_hi) << 32) | s.w_lo);
    const uint token = blockIdx.y * 128;
    __shared__ __align__(16) uint32_t ws[QKS_WS];
    __shared__ __align__(16) uint32_t xs[128u * 32u];
    if (s.wtype == 12) dispatch_blocks_v2_128<ink_quant::block_q4_K>(s, args.tstride, row0, token, batch.tokens, base, A, ws, xs);
    else if (s.wtype == 13) dispatch_blocks_v2_128<ink_quant::block_q5_K>(s, args.tstride, row0, token, batch.tokens, base, A, ws, xs);
    else dispatch_blocks_v2_128<ink_quant::block_q6_K>(s, args.tstride, row0, token, batch.tokens, base, A, ws, xs);
}
#endif
