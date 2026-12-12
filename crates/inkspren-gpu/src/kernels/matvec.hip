// Inkling 2 Mini (inkling2_loop) decode matvec and MoE experts for ROCm/HIP.
//
// Port of k_mv, k_moe_gu and k_moe_down from kernels.metal. k_mv multiplies one pre-normalized
// activation by a chain of Q4_K, Q5_K, Q6_K, Q8_0 or BF16 matrix segments. Each segment selects W
// or PB and writes each output row straight out or through the short-conv + residual
// epilogue. k_moe_gu computes the gate and up rows of the TOPK routed experts (SiTU activation);
// k_moe_down down-projects them, sums the weighted expert outputs and applies the same post-conv +
// residual epilogue.
//
// The Metal k_mv's fused router top-k (post == 1: the last workgroup of the dispatch, found with the
// last_tg atomic counter, runs topk_sg) is not ported. The baseline sets post = 0 and dispatches
// k_topk separately, so no workgroup ever waits on another workgroup. MvArgs keeps the fused-path
// fields (post, ctr, bias_off, sel_off, wscale) because engine.rs packs that layout.
//
// ABI (decode_common.h): buffers W, PB, A, KV, CS, toks and an ArgPack. KV and toks are unused here.
// ArgPack index 0 carries this dispatch's argument struct, as engine.rs hands one struct per
// dispatch to buffer 5.
//
// k_mv:       grid (sum of ceil(seg.nrows / 8)), 128 threads (4 waves of 32). Wave sg of a
//             workgroup computes MV_NR = 2 rows of its segment; the 32 lanes split each 256-value
//             quantized block, BF16 rows 8 floats per lane per step.
// k_moe_gu:   grid (FF / 4, TOPK), 128 threads. Each wave computes gate row i and up row i of the
//             expert routed in slot k.
// k_moe_down: grid (E / 4), 64 threads (2 waves). Each wave accumulates 2 output rows over all TOPK
//             experts; lane + 32*s enumerates the (expert, 32-value block) items, TOPK*36 = 288.
//
// HIP notes:
//  * HIP vector types have no operators or scalar constructors: the float4 math of the reference is
//    spelled with make_float4 and components, same accumulation order.
//  * Q4_K scale ushorts stay 2-byte aligned (GGUF tensor bases are 32-byte aligned, block strides
//    even), so the ushort casts of the reference remain. Q8_0 / Q5_0 payload quads sit at 2-mod-4
//    offsets inside their 34/22-byte blocks and are read as bytes.
#include "dense_dequant.h"
#include "verifier_prefix.h"
#include "routed_q4_scratch.h"

namespace {

using ink_quant::block_iq3_xxs;
using ink_quant::block_iq4_xs;
using ink_quant::block_q4_K;
using ink_quant::block_q5_0;
using ink_quant::block_q5_K;
using ink_quant::block_q6_K;
using ink_quant::block_q8_0;
using ink_quant::load_q8_pair;
using ink_quant::QK8_0;
using ink_quant::QK_K;

// quantized row dot products against x in device memory. NR rows, row pointers w[r]. all 32 lanes
// participate; leaves per-lane partial sums in sumf[r] (caller simd_sums).
template <int NR>
__device__ void dot_q4k(const uchar *const *w, int nb, const float *x, uint lane, float *sumf) {
    const int ix = lane / 8, it = lane % 8, iq = it / 4, ir = it % 4;
    float yl[16], yh[16];
    for (int ib = ix; ib < nb; ib += 4) {
        const float *y4 = x + ib * 256 + 64 * iq + 8 * ir;
        float sumy[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int i = 0; i < 8; ++i) {
            yl[i + 0] = y4[i + 0];   sumy[0] += yl[i + 0];
            yl[i + 8] = y4[i + 32];  sumy[1] += yl[i + 8];
            yh[i + 0] = y4[i + 128]; sumy[2] += yh[i + 0];
            yh[i + 8] = y4[i + 160]; sumy[3] += yh[i + 8];
        }
        for (int row = 0; row < NR; ++row) {
            const block_q4_K *b = (const block_q4_K *) w[row] + ib;
            const ushort *sc = (const ushort *) b->scales + iq;
            const ushort *q1 = (const ushort *) b->qs + 16 * iq + 4 * ir;
            const ushort *q2 = q1 + 32;
            ushort sc16[4];
            const uchar *sc8 = (const uchar *) sc16;
            sc16[0] = sc[0] & 0x3f3f;
            sc16[1] = sc[2] & 0x3f3f;
            sc16[2] = ((sc[4] >> 0) & 0x0f0f) | ((sc[0] & 0xc0c0) >> 2);
            sc16[3] = ((sc[4] >> 4) & 0x0f0f) | ((sc[2] & 0xc0c0) >> 2);
            float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f}, acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int i = 0; i < 4; ++i) {
                acc1[0] += yl[2 * i + 0] * (q1[i] & 0x000F);
                acc1[1] += yl[2 * i + 1] * (q1[i] & 0x0F00);
                acc1[2] += yl[2 * i + 8] * (q1[i] & 0x00F0);
                acc1[3] += yl[2 * i + 9] * (q1[i] & 0xF000);
                acc2[0] += yh[2 * i + 0] * (q2[i] & 0x000F);
                acc2[1] += yh[2 * i + 1] * (q2[i] & 0x0F00);
                acc2[2] += yh[2 * i + 8] * (q2[i] & 0x00F0);
                acc2[3] += yh[2 * i + 9] * (q2[i] & 0xF000);
            }
            sumf[row] += __half2float(b->d) *
                         ((acc1[0] + 1.f / 256.f * acc1[1]) * sc8[0] +
                          (acc1[2] + 1.f / 256.f * acc1[3]) * sc8[1] * 1.f / 16.f +
                          (acc2[0] + 1.f / 256.f * acc2[1]) * sc8[4] +
                          (acc2[2] + 1.f / 256.f * acc2[3]) * sc8[5] * 1.f / 16.f) -
                         __half2float(b->dmin) * (sumy[0] * sc8[2] + sumy[1] * sc8[3] +
                                                  sumy[2] * sc8[6] + sumy[3] * sc8[7]);
        }
    }
}

template <int NR>
__device__ void dot_q6k(const uchar *const *w, int nb, const float *x, uint lane, float *sumf) {
    const int tid = lane / 2, ix = lane % 2, ip = tid / 8, il = tid % 8, l0 = 4 * il, is = 8 * ip + l0 / 16;
    const int y_offset = 128 * ip + l0, q_offset_l = 64 * ip + l0, q_offset_h = 32 * ip + l0;
    float yl[16];
    for (int i = ix; i < nb; i += 2) {
        const float *y = x + i * 256 + y_offset;
        for (int l = 0; l < 4; ++l) {
            yl[4 * l + 0] = y[l + 0]; yl[4 * l + 1] = y[l + 32]; yl[4 * l + 2] = y[l + 64]; yl[4 * l + 3] = y[l + 96];
        }
        for (int row = 0; row < NR; ++row) {
            const block_q6_K *b = (const block_q6_K *) w[row] + i;
            const uchar *q1 = b->ql + q_offset_l;
            const uchar *q2 = q1 + 32;
            const uchar *qh = b->qh + q_offset_h;
            const int8_t *sc = b->scales + is;
            float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int l = 0; l < 4; ++l) {
                sums[0] += yl[4 * l + 0] * ((int8_t) ((q1[l] & 0xF) | ((qh[l] & 0x03) << 4)) - 32);
                sums[1] += yl[4 * l + 1] * ((int8_t) ((q2[l] & 0xF) | ((qh[l] & 0x0C) << 2)) - 32);
                sums[2] += yl[4 * l + 2] * ((int8_t) ((q1[l] >> 4)  | ((qh[l] & 0x30) << 0)) - 32);
                sums[3] += yl[4 * l + 3] * ((int8_t) ((q2[l] >> 4)  | ((qh[l] & 0xC0) >> 2)) - 32);
            }
            sumf[row] += __half2float(b->d) * (sums[0] * sc[0] + sums[1] * sc[2] + sums[2] * sc[4] + sums[3] * sc[6]);
        }
    }
}

#ifdef INK_ROCM_IQ3
template <int NR>
__device__ void dot_q5k(const uchar *const *w, int nb, const float *x, uint lane,
                        [[maybe_unused]] float *tile, float *sumf) {
    const uint i = 64 * (lane / 8) + 4 * (lane % 8);
    for (int ib = 0; ib < nb; ++ib) {
        const float *v = x + ib * QK_K + i;
        const float4 v0 = *reinterpret_cast<const float4 *>(v);
        const float4 v1 = *reinterpret_cast<const float4 *>(v + 32);
        #pragma unroll
        for (int row = 0; row < NR; ++row) {
            float4 lo, hi;
            ink_quant::load_q5k_lane_reg(reinterpret_cast<const block_q5_K *>(w[row])[ib], lane, lo, hi);
            sumf[row] += dot(v0, lo) + dot(v1, hi);
        }
    }
}

#endif

template <class Block, int RHS>
__device__ __forceinline__ void lowbit_rhs(const uchar *row, int nb, const float *x, uint stride,
                                          uint lane, float (&acc)[RHS],
                                          const uint32_t *iq3_lut = nullptr) {
    const auto *blocks = reinterpret_cast<const Block *>(row);
    for (int b = 0; b < nb; ++b) {
        float w[8];
        ink_quant::lowbit_weights(blocks[b], lane * 8, __half2float(blocks[b].d), w, iq3_lut);
        #pragma unroll
        for (int t = 0; t < RHS; ++t) {
            const float *v = x + b * QK_K + lane * 8 + t * stride;
            #pragma unroll
            for (uint i = 0; i < 8; ++i) acc[t] = fmaf(w[i], v[i], acc[t]);
        }
    }
}

template <class Block, int NR>
__device__ __forceinline__ void dot_lowbit(const uchar *const *w, int nb, const float *x,
                                           uint lane, float *sum,
                                           const uint32_t *iq3_lut = nullptr) {
    #pragma unroll
    for (int row = 0; row < NR; ++row) {
        float acc[1]{};
        lowbit_rhs<Block>(w[row], nb, x, 0, lane, acc, iq3_lut);
        sum[row] = acc[0];
    }
}

__device__ __forceinline__ uint32_t read_u32_align2(const void *p) {
    const auto *h = reinterpret_cast<const uint16_t *>(p);
    return uint32_t(h[0]) | (uint32_t(h[1]) << 16);
}

template <int NR>
__device__ void dot_q8_0(const uchar *const *w, int nb, const float *x, uint lane, float *sumf) {
    const uint grp = lane & 3u;
    for (int ib = int(lane >> 2); ib < nb; ib += 8) {
        const float *xp = x + ib * QK8_0 + grp * 8u;
        const float4 v0 = *reinterpret_cast<const float4 *>(xp);
        const float4 v1 = *reinterpret_cast<const float4 *>(xp + 4);
        #pragma unroll
        for (int row = 0; row < NR; ++row) {
            const auto &b = reinterpret_cast<const block_q8_0 *>(w[row])[ib];
#if defined(__CUDACC__)
            const uint32_t q0 = read_u32_align2(b.qs + grp * 8u);
            const uint32_t q1 = read_u32_align2(b.qs + grp * 8u + 4u);
            const float p = fmaf(v0.x, float(int8_t(q0)),
                                 fmaf(v0.y, float(int8_t(q0 >> 8)),
                                      fmaf(v0.z, float(int8_t(q0 >> 16)), v0.w * float(int8_t(q0 >> 24)))))
                          + fmaf(v1.x, float(int8_t(q1)),
                                 fmaf(v1.y, float(int8_t(q1 >> 8)),
                                      fmaf(v1.z, float(int8_t(q1 >> 16)), v1.w * float(int8_t(q1 >> 24)))));
#else
            int8_t qs[8];
            ink_memcpy(qs, b.qs + grp * 8u, 8);
            const float p = fmaf(v0.x, float(qs[0]), fmaf(v0.y, float(qs[1]),
                                 fmaf(v0.z, float(qs[2]), v0.w * float(qs[3]))))
                          + fmaf(v1.x, float(qs[4]), fmaf(v1.y, float(qs[5]),
                                 fmaf(v1.z, float(qs[6]), v1.w * float(qs[7]))));
#endif
            sumf[row] = fmaf(__half2float(b.d), p, sumf[row]);
        }
    }
}

template <int NR>
__device__ void dot_bf16(const uchar *const *w, int K, const float *x, uint lane, float *sumf) {
    for (int i = lane * 8; i < K; i += 256) {
        const float4 xa = *(const float4 *) (x + i), xb = *(const float4 *) (x + i + 4);
        for (int row = 0; row < NR; ++row) {
            const ushort4 a = *(const ushort4 *) (w[row] + 2 * i);
            const ushort4 b = *(const ushort4 *) (w[row] + 2 * i + 8);
            sumf[row] += dot(xa, make_float4(bf16f(a.x), bf16f(a.y), bf16f(a.z), bf16f(a.w))) +
                         dot(xb, make_float4(bf16f(b.x), bf16f(b.y), bf16f(b.z), bf16f(b.w)));
        }
    }
}

// one 32-value Q8_0 quad as float4 (signed bytes at 2-mod-4 offsets inside 34-byte blocks)
__device__ __forceinline__ float4 q8_quad(const int8_t *q) {
    return make_float4(q[0], q[1], q[2], q[3]);
}
// one Q5_0 quad: nibbles of q, each ORed with bit j of h as its high bit
__device__ __forceinline__ float4 q5_quad(uchar4 q, uint h) {
    return make_float4(float((q.x & 0xF) | ((h & 1) << 4)) - 16.0f,
                       float((q.y & 0xF) | (((h >> 1) & 1) << 4)) - 16.0f,
                       float((q.z & 0xF) | (((h >> 2) & 1) << 4)) - 16.0f,
                       float((q.w & 0xF) | (((h >> 3) & 1) << 4)) - 16.0f);
}

// down projection rows: Q8_0 or Q5_0 (K = FF); b indexes the 36 32-value blocks of a row
template <int NR>
__device__ void down_rows(const uchar *eb, uint row0, uint row_bytes, uint type, int b,
                          const float4 *xv, float wk, float *acc) {
    for (int rr = 0; rr < NR; rr++) {
        const uchar *rowp = eb + (ulong) (row0 + rr) * row_bytes;
        float sum = 0;
        if (type == 8) {
            const block_q8_0 *bq = (const block_q8_0 *) rowp + b;
            for (int i = 0; i < 8; i++) sum += dot(xv[i], q8_quad(bq->qs + 4 * i));
            sum *= __half2float(bq->d);
        } else {
            const block_q5_0 *bq = (const block_q5_0 *) rowp + b;
            const uint qh = as_type<uint>(make_uchar4(bq->qh[0], bq->qh[1], bq->qh[2], bq->qh[3]));
            for (int i = 0; i < 4; i++) {
                const uchar4 q = make_uchar4(bq->qs[4 * i + 0], bq->qs[4 * i + 1], bq->qs[4 * i + 2], bq->qs[4 * i + 3]);
                const uint hl = qh >> (4 * i), hh = qh >> (4 * i + 16);
                const float4 lo = q5_quad(q, hl);
                const float4 hi = q5_quad(make_uchar4((uchar) (q.x >> 4), (uchar) (q.y >> 4), (uchar) (q.z >> 4), (uchar) (q.w >> 4)), hh);
                sum += dot(xv[i], lo) + dot(xv[4 + i], hi);
            }
            sum *= __half2float(bq->d);
        }
        acc[rr] += wk * sum;
    }
}

__device__ void mv_epilogue(const Seg &S, uint row, float y, float *A, float *CS, const uchar *PB) {
    if (S.epi == 0) { A[S.out_off + row] = y; return; }
    // post short-conv (static taps) over channel `row`
    float *h = CS + S.cs_off + row * 3;
    const float *w = (const float *) (PB + S.convw_off) + row * 4;
    const float h0 = h[0], h1 = h[1], h2 = h[2];
    const float conv = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * y;
    h[0] = h1; h[1] = h2; h[2] = y;
    float o = (y + conv) * 0.4472135954999579f;  // 1/sqrt(5)
    if (S.res_off >= 0) o += A[S.res_off + row];
    A[S.out_off + row] = o;
}

// mv_epilogue in two halves (lever 8 item 7, DECODE_ITEMS.md): the conv history, taps and
// residual are read before the main loop, so a warp's last DRAM round trip is not added after its
// dot product. The arithmetic is mv_epilogue's, so the results are bit-identical. Each row's
// operands are read and written by the one lane that stores the row, as before.
struct MvEpi { float h0, h1, h2, w0, w1, w2, w3, res; };

__device__ __forceinline__ MvEpi mv_epilogue_load(const Seg &S, uint row, const float *A,
                                                  const float *CS, const uchar *PB) {
    MvEpi e = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (S.epi != 0) {
        const float *h = CS + S.cs_off + row * 3;
        const float *w = (const float *) (PB + S.convw_off) + row * 4;
        e.h0 = h[0]; e.h1 = h[1]; e.h2 = h[2];
        e.w0 = w[0]; e.w1 = w[1]; e.w2 = w[2]; e.w3 = w[3];
        if (S.res_off >= 0) e.res = A[S.res_off + row];
    }
    return e;
}

__device__ __forceinline__ void mv_epilogue_store(const Seg &S, uint row, float y, const MvEpi &e,
                                                  float *A, float *CS) {
    if (S.epi == 0) { A[S.out_off + row] = y; return; }
    float *h = CS + S.cs_off + row * 3;
    const float conv = e.w0 * e.h0 + e.w1 * e.h1 + e.w2 * e.h2 + e.w3 * y;
    h[0] = e.h1; h[1] = e.h2; h[2] = y;
    float o = (y + conv) * 0.4472135954999579f;  // 1/sqrt(5)
    if (S.res_off >= 0) o += e.res;
    A[S.out_off + row] = o;
}

struct SelectedMv {
    Seg seg;
    uint tstride;
    uint tokens;
};

template <uint I>
__device__ __forceinline__ Seg load_mv_seg(const ArgPack &pack) {
    Seg s;
    ink_memcpy(&s, pack.bytes + offsetof(MvArgs, seg) + I * sizeof(Seg), sizeof(Seg));
    return s;
}

__device__ __forceinline__ Seg load_mv_seg_by_idx(const ArgPack &pack, uint idx) {
    switch (idx) {
        case 0: return load_mv_seg<0>(pack);
        case 1: return load_mv_seg<1>(pack);
        case 2: return load_mv_seg<2>(pack);
        case 3: return load_mv_seg<3>(pack);
        case 4: return load_mv_seg<4>(pack);
        case 5: return load_mv_seg<5>(pack);
        case 6: return load_mv_seg<6>(pack);
        case 7: return load_mv_seg<7>(pack);
        case 8: return load_mv_seg<8>(pack);
        case 9: return load_mv_seg<9>(pack);
        case 10: return load_mv_seg<10>(pack);
        default: return load_mv_seg<11>(pack);
    }
}

// Read only the selected 80-byte Seg at constant parameter offsets so nvcc keeps it in
// registers instead of copying the 996-byte MvQ8Args array onto a local stack frame.
template <bool HasTokens>
__device__ __forceinline__ SelectedMv select_mv_seg(const ArgPack &pack, uint tg) {
    uint nseg, tstride, tokens = 1u;
    ink_memcpy(&nseg, pack.bytes + offsetof(MvArgs, nseg), sizeof(uint));
    ink_memcpy(&tstride, pack.bytes + offsetof(MvArgs, tstride), sizeof(uint));
    if constexpr (HasTokens) {
        ink_memcpy(&tokens, pack.bytes + offsetof(MvQ8Args, tokens), sizeof(uint));
    }
    uint si = 0;
    uint starts[6];
    ink_memcpy(starts, pack.bytes + offsetof(MvArgs, seg_starts), sizeof(starts));
    if ((starts[0] & 0xFFFFu) == 0u) {
        // The u16 table next to nseg: one constant line (lever 8 item 7, DECODE_ITEMS.md).
        #pragma unroll
        for (uint i = 1; i < 12u; ++i) {
            const uint tg_start = (starts[i / 2] >> (16 * (i % 2))) & 0xFFFFu;
            if (i < nseg && tg >= tg_start) si = i;
        }
    } else {
        #pragma unroll
        for (uint i = 1; i < 12u; ++i) {
            if (i < nseg) {
                uint tg_start;
                ink_memcpy(&tg_start,
                           pack.bytes + offsetof(MvArgs, seg) + i * sizeof(Seg) + offsetof(Seg, tg_start),
                           sizeof(uint));
                if (tg >= tg_start) si = i;
            }
        }
    }
    return {load_mv_seg_by_idx(pack, si), tstride, tokens};
}

} // namespace

#define MV_NSG 4
#define MV_NR  2
#define MV_ROWS (MV_NSG * MV_NR)

// inputs are pre-normalized; x is read straight from device memory (L1/L2 cached), no staging/barriers
static __device__ __forceinline__ void mv(const Seg &S, const uchar *W, const uchar *PB,
                                          float *A, float *CS, [[maybe_unused]] float *quant_tiles) {
    __shared__ uint32_t iq3_lut[256];
    if (S.wtype == 18u) {
        iq3_lut[threadIdx.x] = ink_routed_gu::grid_iq3_xxs[threadIdx.x];
        iq3_lut[threadIdx.x + 128u] = ink_routed_gu::grid_iq3_xxs[threadIdx.x + 128u];
        __syncthreads();
    }
    const uint tg = blockIdx.x, sg = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint row0 = (tg - S.tg_start) * MV_ROWS + sg * MV_NR;
    if (row0 < S.nrows) {
        const ulong wbase = ulong(S.w_hi) << 32 | S.w_lo;
        const uchar *base = S.weight_src == 1 ? PB : W;
        const uchar *wp[MV_NR];
        for (int rr = 0; rr < MV_NR; rr++) wp[rr] = base + wbase + (ulong) min(row0 + rr, S.nrows - 1) * S.row_bytes;
        float sumf[MV_NR] = {0.0f, 0.0f};
        const float *x = A + S.in_off;
        if (S.wtype == 12) dot_q4k<MV_NR>(wp, S.K / 256, x, lane, sumf);
#ifdef INK_ROCM_IQ3
        else if (S.wtype == 13) dot_q5k<MV_NR>(wp, S.K / QK_K, x, lane, quant_tiles + sg * QK_K, sumf);
#endif
        else if (S.wtype == 14) dot_q6k<MV_NR>(wp, S.K / 256, x, lane, sumf);
        else if (S.wtype == 18) dot_lowbit<block_iq3_xxs, MV_NR>(wp, S.K / QK_K, x, lane, sumf, iq3_lut);
        else if (S.wtype == 23) dot_lowbit<block_iq4_xs, MV_NR>(wp, S.K / QK_K, x, lane, sumf);
        else if (S.wtype == 8) dot_q8_0<MV_NR>(wp, S.K / QK8_0, x, lane, sumf);
        else if (S.wtype == 30) dot_bf16<MV_NR>(wp, S.K, x, lane, sumf);
        else ink_trap();
        for (int rr = 0; rr < MV_NR; rr++) {
            const float y = simd_sum(sumf[rr]);
            if (lane == 0 && row0 + rr < S.nrows) mv_epilogue(S, row0 + rr, y, A, CS, PB);
        }
    }
}

INK_KERNEL(k_mv) {
    extern __shared__ float quant_tiles[];
    const auto sel = select_mv_seg<false>(packed_args, blockIdx.x);
    mv(sel.seg, W, PB, A, CS, quant_tiles);
}

#if defined(__CUDACC__)
// IQ3_XXS decode matvec (lever 8 item 6, DECODE_ITEMS.md, 2026-12-12). k_mv's IQ3_XXS path reads
// x as eight strided scalar loads per lane, block and row, and walks a row's blocks one at a time.
// Here a warp loads the weights of every block of both its rows first, reads x as two float4 per
// block for both rows, and reads the epilogue's operands up front. Rows, lanes, the octet decode
// (unpack + iq3_xxs_octet) and each row's fmaf order over blocks and weights are those of
// mv/dot_lowbit/lowbit_rhs, so the outputs are bit-identical to k_mv. K <= 256 * IQ3_LF_NB.
constexpr uint IQ3_LF_NB = 12u;

extern "C" __global__ __launch_bounds__(128) void k_mv_iq3_xxs_lf(
    [[maybe_unused]] const uchar *W, [[maybe_unused]] const uchar *PB,
    [[maybe_unused]] float *A, [[maybe_unused]] half *KV, [[maybe_unused]] float *CS,
    [[maybe_unused]] int *toks, INK_PACK_PARAM
) {
    __shared__ uint32_t iq3_lut[256];
    iq3_lut[threadIdx.x] = ink_routed_gu::grid_iq3_xxs[threadIdx.x];
    iq3_lut[threadIdx.x + 128u] = ink_routed_gu::grid_iq3_xxs[threadIdx.x + 128u];
    __syncthreads();
    const auto sel = select_mv_seg<false>(packed_args, blockIdx.x);
    const Seg &S = sel.seg;
    const uint tg = blockIdx.x, sg = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint row0 = (tg - S.tg_start) * MV_ROWS + sg * MV_NR;
    if (row0 >= S.nrows) return;
    const ulong wbase = ulong(S.w_hi) << 32 | S.w_lo;
    const uchar *base = S.weight_src == 1 ? PB : W;
    const uint nb = S.K / QK_K;
    const uint group = lane / 4u, within = lane % 4u;
    uint32_t d16[MV_NR][IQ3_LF_NB], index[MV_NR][IQ3_LF_NB], meta[MV_NR][IQ3_LF_NB];
    #pragma unroll
    for (int rr = 0; rr < MV_NR; rr++) {
        const uchar *row = base + wbase + (ulong) min(row0 + rr, S.nrows - 1) * S.row_bytes;
        #pragma unroll
        for (uint b = 0; b < IQ3_LF_NB; ++b) {
            if (b < nb) {
                const uchar *raw = row + b * sizeof(block_iq3_xxs);
                d16[rr][b] = ink_routed_gu::le16(raw);
                index[rr][b] = ink_routed_gu::le16(raw + 2 + 2 * lane);
                meta[rr][b] = ink_routed_gu::le32(raw + 66 + group * 4);
            }
        }
    }
    MvEpi epi[MV_NR] = {};
    #pragma unroll
    for (int rr = 0; rr < MV_NR; rr++) {
        if (lane == 0 && row0 + rr < S.nrows) epi[rr] = mv_epilogue_load(S, row0 + rr, A, CS, PB);
    }
    // x as two float4 per lane and block, shared by both rows: k_mv reads it as eight strided
    // scalars per row, which made it L1-bound (ncu: 85 % excessive sectors). Each row still
    // accumulates over blocks in order and over a block's eight weights in order.
    const float *x = A + S.in_off;
    float acc[MV_NR] = {};
    #pragma unroll
    for (uint b = 0; b < IQ3_LF_NB; ++b) {
        if (b < nb) {
            const float4 x0 = *reinterpret_cast<const float4 *>(x + b * QK_K + lane * 8);
            const float4 x1 = *reinterpret_cast<const float4 *>(x + b * QK_K + lane * 8 + 4);
            const float v[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            #pragma unroll
            for (int rr = 0; rr < MV_NR; rr++) {
                const float d = __half2float(__ushort_as_half(uint16_t(d16[rr][b])));
                const uint32_t m = meta[rr][b], g = index[rr][b];
                const ink_quant::Iq3Octet q = {
                    iq3_lut[g & 255], iq3_lut[g >> 8],
                    ink_routed_gu::signed_octet_mask((m >> (7 * within)) & 127),
                    ink_routed_gu::scale<ink_routed_gu::Format::iq3_xxs>(d, 1 + 2 * (m >> 28))};
                #pragma unroll
                for (uint i = 0; i < 8; ++i) {
                    const float w = q.scale * ink_quant::iq3_xxs_level(q, i);
                    acc[rr] = fmaf(w, v[i], acc[rr]);
                }
            }
        }
    }
    #pragma unroll
    for (int rr = 0; rr < MV_NR; rr++) {
        const float y = simd_sum(acc[rr]);
        if (lane == 0 && row0 + rr < S.nrows) mv_epilogue_store(S, row0 + rr, y, epi[rr], A, CS);
    }
}
#endif

// Controlled B1 FFN only. Each router CTA independently normalizes the
// controller vector; CTA 0 also publishes it for the later expert consumer.
INK_KERNEL(k_ffn_norm_router) {
    const FfnRouterArgs args = arg<FfnRouterArgs>(packed_args);
    const Seg &S = args.router;
    const uint tid = threadIdx.x;
    const float r = rms_gain(A + args.ss_off, E / 32, 1e-6f);
    const float *w = (const float *) (PB + args.norm_w);
    alignas(16) __shared__ float x[E];
    for (uint i = tid; i < E; i += 128) {
        const float y = rms_weighted(A[S.in_off + i], r, w[i]);
        x[i] = y;
        if (blockIdx.x == 0) A[args.expert_x_off + i] = y;
    }
    __syncthreads();
    const uint lane = tid & 31;
    const uint row0 = blockIdx.x * MV_ROWS + (tid >> 5) * MV_NR;
    const uchar *wp[MV_NR];
    for (int rr = 0; rr < MV_NR; rr++) wp[rr] = PB + S.w_lo + (row0 + rr) * S.row_bytes;
    float sumf[MV_NR] = {};
    dot_q8_0<MV_NR>(wp, E / QK8_0, x, lane, sumf);
    for (int rr = 0; rr < MV_NR; rr++) {
        const float y = simd_sum(sumf[rr]);
        if (lane == 0) A[S.out_off + row0 + rr] = y;
    }
}

// Grouped FFN controller-down only. Use the same workgroup and arithmetic per arena.
INK_KERNEL(k_mv_ffn_ctrl) {
    extern __shared__ float quant_tiles[];
    const auto sel = select_mv_seg<false>(packed_args, blockIdx.x);
    mv(sel.seg, W, PB, A + blockIdx.y * sel.tstride, CS, quant_tiles);
}

#if defined(__CUDACC__)
namespace {

constexpr uint MV_DP4A_TILE_NB = 144u; // 144 * 32 = 4608 elements (fits K=2304 & K=3072 in 1 tile)

// Quantize `tile_nb` 32-element x groups into padded shared memory [group][part]
// so warp __dp4a reads have zero shared-memory bank conflicts.
template <bool NeedSum = false>
__device__ __forceinline__ void quantize_x_tile(
    const float *__restrict__ x, uint tile_nb,
    uint32_t (&sh_q)[MV_DP4A_TILE_NB][9], float (&sh_d)[MV_DP4A_TILE_NB],
    float *sh_s = nullptr
) {
    const uint tid = threadIdx.x;
    const uint g0 = tid >> 3;
    const uint part = tid & 7u;
    for (uint g = g0; g < tile_nb; g += 16u) {
        const float4 v = *reinterpret_cast<const float4 *>(x + g * 32u + part * 4u);
        uint32_t packed;
        float d, sum;
        quantize_x_subwarp<NeedSum>(v, packed, d, sum);
        sh_q[g][part] = packed;
        if (part == 0u) {
            sh_d[g] = d;
            if constexpr (NeedSum) sh_s[g] = sum;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ uint32_t iq4_nl_pack4_shfl(int lut_lane, uint32_t nibs) {
    const uint32_t b0 = uint32_t(__shfl_sync(0xffffffffu, lut_lane, int(nibs & 15u))) & 0xFFu;
    const uint32_t b1 = uint32_t(__shfl_sync(0xffffffffu, lut_lane, int((nibs >> 8u) & 15u))) & 0xFFu;
    const uint32_t b2 = uint32_t(__shfl_sync(0xffffffffu, lut_lane, int((nibs >> 16u) & 15u))) & 0xFFu;
    const uint32_t b3 = uint32_t(__shfl_sync(0xffffffffu, lut_lane, int((nibs >> 24u) & 15u))) & 0xFFu;
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

__device__ __forceinline__ float iq4_xs_block_step(
    const uint8_t *raw, uint lane, uint g, int lut_lane,
    uint32_t qx_lo, uint32_t qx_hi, float xd
) {
    const uint32_t *w32 = reinterpret_cast<const uint32_t *>(raw);
    const uint32_t hdr0 = w32[0];
    const uint32_t hdr1 = w32[1];
    const uint32_t packed = w32[2u + lane];
    const uint32_t w_lo = iq4_nl_pack4_shfl(lut_lane, packed);
    const uint32_t w_hi = iq4_nl_pack4_shfl(lut_lane, packed >> 4u);
    int acc = ink_dot4_s8(w_lo, qx_lo, 0);
    acc = ink_dot4_s8(w_hi, qx_hi, acc);
    const float d = __half2float(__ushort_as_half(uint16_t(hdr0 & 0xFFFFu)));
    const uint32_t lo_s = (hdr1 >> (4u * g)) & 15u;
    const uint32_t hi_s = (hdr0 >> (16u + 2u * g)) & 3u;
    const float ls = d * float(int(lo_s | (hi_s << 4u)) - 32);
    return (ls * xd) * float(acc);
}

template <int NR>
__device__ __forceinline__ void mv_q8_dp4a_impl(
    const uchar *W, const uchar *PB, float *A, float *CS, const ArgPack &packed_args
) {
    const auto sel = select_mv_seg<false>(packed_args, blockIdx.x);
    const Seg &S = sel.seg;
    const uint tg = blockIdx.x, sg = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint row0 = (tg - S.tg_start) * (MV_NSG * NR) + sg * NR;
    const uchar *base = (S.weight_src == 1 ? PB : W) + ((ulong(S.w_hi) << 32) | S.w_lo);
    const uchar *wp[NR];
    #pragma unroll
    for (int rr = 0; rr < NR; ++rr) {
        wp[rr] = base + ulong(min(row0 + uint(rr), S.nrows - 1u)) * S.row_bytes;
    }
    __shared__ uint32_t sh_q[MV_DP4A_TILE_NB][9];
    __shared__ float sh_d[MV_DP4A_TILE_NB];
    const uint nb = S.K / QK8_0;
    const uint grp = lane & 3u;
    float sumf[NR] = {};
    for (uint tile_base = 0u; tile_base < nb; tile_base += MV_DP4A_TILE_NB) {
        const uint tile_nb = min(MV_DP4A_TILE_NB, nb - tile_base);
        quantize_x_tile(A + S.in_off + tile_base * QK8_0, tile_nb, sh_q, sh_d);
        if (row0 < S.nrows) {
            #pragma unroll 1
            for (uint ib = lane >> 2; ib < tile_nb; ib += 8u) {
                const uint32_t qx0 = sh_q[ib][grp * 2u];
                const uint32_t qx1 = sh_q[ib][grp * 2u + 1u];
                const float xd = sh_d[ib];
                #pragma unroll
                for (int rr = 0; rr < NR; ++rr) {
                    const auto &b = reinterpret_cast<const block_q8_0 *>(wp[rr])[tile_base + ib];
                    const uint32_t wq0 = read_u32_align2(b.qs + grp * 8u);
                    const uint32_t wq1 = read_u32_align2(b.qs + grp * 8u + 4u);
                    int acc = ink_dot4_s8(wq0, qx0, 0);
                    acc = ink_dot4_s8(wq1, qx1, acc);
                    sumf[rr] = fmaf(__half2float(b.d) * xd, float(acc), sumf[rr]);
                }
            }
        }
        if (tile_base + MV_DP4A_TILE_NB < nb) __syncthreads();
    }
    if (row0 < S.nrows) {
        #pragma unroll
        for (int rr = 0; rr < NR; ++rr) {
            const float y = simd_sum(sumf[rr]);
            if (lane == 0u && row0 + uint(rr) < S.nrows) mv_epilogue(S, row0 + uint(rr), y, A, CS, PB);
        }
    }
}

__device__ __forceinline__ void q8_dp4a_preq_8blocks(
    const uchar *wp, uint ib0, uint lane, const uint32_t *pq, const float *pd, float &sumf
) {
    const uint grp = lane & 3u;
    const uint sub = lane & 7u;
    const uint pair = lane >> 3;
    const bool is_odd = (sub >= 4u);
    const uint ib = ib0 + (lane >> 2);
    const uint2 qx = *reinterpret_cast<const uint2 *>(pq + ib * 8u + grp * 2u);
    const float xd = pd[ib];
    const uint32_t *p32 = reinterpret_cast<const uint32_t *>(
        wp + ulong(ib0 + pair * 2u) * sizeof(block_q8_0));
    const uint32_t u0 = p32[is_odd ? (9u + grp * 2u) : (grp * 2u)];
    const uint32_t u1 = p32[is_odd ? (10u + grp * 2u) : (1u + grp * 2u)];
    const uint32_t u_mid = (sub == 4u) ? p32[8] : u0;
    const uint32_t u_next = __shfl_sync(0xffffffffu, u_mid, (lane & ~7u) | ((sub + 1u) & 7u));
    const uint32_t d_word = __shfl_sync(0xffffffffu, u_mid, lane & ~3u);
    const uint32_t wq0 = is_odd ? u0 : __funnelshift_r(u0, u1, 16u);
    const uint32_t wq1 = is_odd ? u1 : __funnelshift_r(u1, u_next, 16u);
    const uint16_t d_bits = is_odd ? uint16_t(d_word >> 16) : uint16_t(d_word & 0xFFFFu);
    int acc = ink_dot4_s8(wq0, qx.x, 0);
    acc = ink_dot4_s8(wq1, qx.y, acc);
    sumf = fmaf(__half2float(__ushort_as_half(d_bits)) * xd, float(acc), sumf);
}

__device__ __forceinline__ void q8_dp4a_preq_1block(
    const uchar *wp, uint ib, uint grp, const uint32_t *pq, const float *pd, float &sumf
) {
    const uint2 qx = *reinterpret_cast<const uint2 *>(pq + ib * 8u + grp * 2u);
    const float xd = pd[ib];
    const auto &b = reinterpret_cast<const block_q8_0 *>(wp)[ib];
    const uint32_t wq0 = read_u32_align2(b.qs + grp * 8u);
    const uint32_t wq1 = read_u32_align2(b.qs + grp * 8u + 4u);
    int acc = ink_dot4_s8(wq0, qx.x, 0);
    acc = ink_dot4_s8(wq1, qx.y, acc);
    sumf = fmaf(__half2float(b.d) * xd, float(acc), sumf);
}

} // namespace

extern "C" __global__ __launch_bounds__(128) void k_mv_q8_dp4a(
    [[maybe_unused]] const uchar *W, [[maybe_unused]] const uchar *PB,
    [[maybe_unused]] float *A, [[maybe_unused]] half *KV, [[maybe_unused]] float *CS,
    [[maybe_unused]] int *toks, INK_PACK_PARAM
) {
    mv_q8_dp4a_impl<2>(W, PB, A, CS, packed_args);
}

extern "C" __global__ __launch_bounds__(128) void k_mv_q8_dp4a_preq(
    [[maybe_unused]] const uchar *W, [[maybe_unused]] const uchar *PB,
    [[maybe_unused]] float *A, [[maybe_unused]] half *KV, [[maybe_unused]] float *CS,
    [[maybe_unused]] int *toks, INK_PACK_PARAM
) {
    const auto sel = select_mv_seg<false>(packed_args, blockIdx.x);
    const Seg &S = sel.seg;
    const uint tg = blockIdx.x, sg = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint row = (tg - S.tg_start) * MV_NSG + sg;
    if (row >= S.nrows) return;
    MvEpi epi = {};
    if (lane == 0u) epi = mv_epilogue_load(S, row, A, CS, PB);
    const uchar *base = (S.weight_src == 1 ? PB : W) + ((ulong(S.w_hi) << 32) | S.w_lo);
    const uchar *wp = base + ulong(row) * S.row_bytes;
    const uint nb = S.K / QK8_0;
    const uint grp = lane & 3u;
    const uint32_t *pq = reinterpret_cast<const uint32_t *>(A + S.in2_off);
    const float *pd = reinterpret_cast<const float *>(pq + nb * 8u);
    float sumf = 0.0f;
    if ((nb & 7u) == 0u && ((S.w_lo | S.row_bytes) & 3u) == 0u) {
        #pragma unroll 1
        for (uint ib0 = 0u; ib0 < nb; ib0 += 8u) {
            q8_dp4a_preq_8blocks(wp, ib0, lane, pq, pd, sumf);
        }
    } else {
        #pragma unroll 1
        for (uint ib = lane >> 2; ib < nb; ib += 8u) {
            q8_dp4a_preq_1block(wp, ib, grp, pq, pd, sumf);
        }
    }
    const float y = simd_sum(sumf);
    if (lane == 0u) mv_epilogue_store(S, row, y, epi, A, CS);
}

extern "C" __global__ __launch_bounds__(128) void k_mv_q8_dp4a_preq_1r(
    [[maybe_unused]] const uchar *W, [[maybe_unused]] const uchar *PB,
    [[maybe_unused]] float *A, [[maybe_unused]] half *KV, [[maybe_unused]] float *CS,
    [[maybe_unused]] int *toks, INK_PACK_PARAM
) {
    const auto sel = select_mv_seg<false>(packed_args, blockIdx.x);
    const Seg &S = sel.seg;
    const uint row = blockIdx.x - S.tg_start;
    if (row >= S.nrows) return;
    MvEpi epi = {};
    if (threadIdx.x == 0u) epi = mv_epilogue_load(S, row, A, CS, PB);
    const uint sg = threadIdx.x >> 5, lane = threadIdx.x & 31u, grp = lane & 3u;
    const uchar *base = (S.weight_src == 1 ? PB : W) + ((ulong(S.w_hi) << 32) | S.w_lo);
    const uchar *wp = base + ulong(row) * S.row_bytes;
    const uint nb = S.K / QK8_0;
    const uint32_t *pq = reinterpret_cast<const uint32_t *>(A + S.in2_off);
    const float *pd = reinterpret_cast<const float *>(pq + nb * 8u);
    float sumf = 0.0f;
    if ((nb & 7u) == 0u && ((S.w_lo | S.row_bytes) & 3u) == 0u) {
        #pragma unroll 1
        for (uint ib0 = sg * 8u; ib0 < nb; ib0 += 32u) {
            q8_dp4a_preq_8blocks(wp, ib0, lane, pq, pd, sumf);
        }
    } else {
        #pragma unroll 1
        for (uint ib = sg * 8u + (lane >> 2); ib < nb; ib += 32u) {
            q8_dp4a_preq_1block(wp, ib, grp, pq, pd, sumf);
        }
    }
    __shared__ float sh[4];
    const float y = simd_sum(sumf);
    if (lane == 0u) sh[sg] = y;
    __syncthreads();
    if (threadIdx.x == 0u) mv_epilogue_store(S, row, (sh[0] + sh[1]) + (sh[2] + sh[3]), epi, A, CS);
}

extern "C" __global__ __launch_bounds__(128) void k_mv_bf16_1r(
    [[maybe_unused]] const uchar *W, [[maybe_unused]] const uchar *PB,
    [[maybe_unused]] float *A, [[maybe_unused]] half *KV, [[maybe_unused]] float *CS,
    [[maybe_unused]] int *toks, INK_PACK_PARAM
) {
    const auto sel = select_mv_seg<false>(packed_args, blockIdx.x);
    const Seg &S = sel.seg;
    const uint row = blockIdx.x - S.tg_start;
    if (row >= S.nrows) return;
    MvEpi epi = {};
    if (threadIdx.x == 0u) epi = mv_epilogue_load(S, row, A, CS, PB);
    const uchar *wp = (S.weight_src == 1 ? PB : W) + ((ulong(S.w_hi) << 32) | S.w_lo)
                    + ulong(row) * S.row_bytes;
    const float *x = A + S.in_off;
    float sumf = 0.0f;
    auto bf_lo = [](uint32_t u) -> float { return __uint_as_float(u << 16); };
    auto bf_hi = [](uint32_t u) -> float { return __uint_as_float(u & 0xFFFF0000u); };
    #pragma unroll 1
    for (uint i = threadIdx.x * 8u; i < S.K; i += 1024u) {
        const float4 xa = *reinterpret_cast<const float4 *>(x + i);
        const float4 xb = *reinterpret_cast<const float4 *>(x + i + 4u);
        const uint4 w4 = *reinterpret_cast<const uint4 *>(wp + i * 2u);
        sumf = fmaf(xa.x, bf_lo(w4.x), fmaf(xa.y, bf_hi(w4.x),
               fmaf(xa.z, bf_lo(w4.y), fmaf(xa.w, bf_hi(w4.y), sumf))));
        sumf = fmaf(xb.x, bf_lo(w4.z), fmaf(xb.y, bf_hi(w4.z),
               fmaf(xb.z, bf_lo(w4.w), fmaf(xb.w, bf_hi(w4.w), sumf))));
    }
    __shared__ float sh[4];
    const float y = simd_sum(sumf);
    if (threadIdx.x % 32u == 0u) sh[threadIdx.x >> 5] = y;
    __syncthreads();
    if (threadIdx.x == 0u) mv_epilogue_store(S, row, (sh[0] + sh[1]) + (sh[2] + sh[3]), epi, A, CS);
}

extern "C" __global__ __launch_bounds__(128) void k_ffn_norm_router_dp4a(
    [[maybe_unused]] const uchar *W, [[maybe_unused]] const uchar *PB,
    [[maybe_unused]] float *A, [[maybe_unused]] half *KV, [[maybe_unused]] float *CS,
    [[maybe_unused]] int *toks, INK_PACK_PARAM
) {
    const FfnRouterArgs args = arg<FfnRouterArgs>(packed_args);
    const Seg &S = args.router;
    const uint row = blockIdx.x;
    const uint tid = threadIdx.x;
    const uint subwarp = tid >> 3;
    const uint part = tid & 7u;
    const float r = rms_gain(A + args.ss_off, E / 32, 1e-6f);
    const uchar *rowp = PB + S.w_lo + ulong(row) * S.row_bytes;
    float sumf = 0.0f;
    #pragma unroll 1
    for (uint g = subwarp; g < E / QK8_0; g += 16u) {
        const float4 x4 = *reinterpret_cast<const float4 *>(A + S.in_off + g * QK8_0 + part * 4u);
        const float *wp = reinterpret_cast<const float *>(PB + args.norm_w) + g * QK8_0 + part * 4u;
        const float4 y4 = make_float4(x4.x * r * wp[0], x4.y * r * wp[1], x4.z * r * wp[2], x4.w * r * wp[3]);
        if (row == 0u) {
            *reinterpret_cast<float4 *>(A + args.expert_x_off + g * QK8_0 + part * 4u) = y4;
        }
        uint32_t packed;
        float xd, unused_sum;
        quantize_x_subwarp<false>(y4, packed, xd, unused_sum);
        const auto &b = reinterpret_cast<const block_q8_0 *>(rowp)[g];
        const uint32_t wq = read_u32_align2(b.qs + part * 4u);
        sumf = fmaf(__half2float(b.d) * xd, float(ink_dot4_s8(wq, packed, 0)), sumf);
    }
    __shared__ float sh[4];
    const float y = simd_sum(sumf);
    if ((tid & 31u) == 0u) sh[tid >> 5] = y;
    __syncthreads();
    if (tid == 0u) A[S.out_off + row] = (sh[0] + sh[1]) + (sh[2] + sh[3]);
}

extern "C" __global__ __launch_bounds__(128) void k_mv_iq4_xs_dp4a(
    [[maybe_unused]] const uchar *W, [[maybe_unused]] const uchar *PB,
    [[maybe_unused]] float *A, [[maybe_unused]] half *KV, [[maybe_unused]] float *CS,
    [[maybe_unused]] int *toks, INK_PACK_PARAM
) {
    constexpr uint IQ4_NR = 4u;
    constexpr uint IQ4_ROWS = MV_NSG * IQ4_NR;
    constexpr uint TILE_BLOCKS = MV_DP4A_TILE_NB / 8u;
    const auto sel = select_mv_seg<false>(packed_args, blockIdx.x);
    const Seg &S = sel.seg;
    const uint tg = blockIdx.x, sg = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint row0 = (tg - S.tg_start) * IQ4_ROWS + sg * IQ4_NR;
    const uchar *base = (S.weight_src == 1 ? PB : W) + ((ulong(S.w_hi) << 32) | S.w_lo);
    const uchar *wp[IQ4_NR];
    #pragma unroll
    for (uint rr = 0u; rr < IQ4_NR; ++rr) {
        wp[rr] = base + ulong(min(row0 + rr, S.nrows - 1u)) * S.row_bytes;
    }
    __shared__ uint32_t sh_q[MV_DP4A_TILE_NB][9];
    __shared__ float sh_d[MV_DP4A_TILE_NB];
    const uint nb_blocks = S.K / QK_K;
    const uint g = lane >> 2;
    const uint q = lane & 3u;
    const int lut_lane = ink_routed_gu::iq4_nl_level_fast(lane & 15u);
    float sumf[IQ4_NR] = {};
    for (uint tile_base = 0u; tile_base < nb_blocks; tile_base += TILE_BLOCKS) {
        const uint tile_blocks = min(TILE_BLOCKS, nb_blocks - tile_base);
        quantize_x_tile(A + S.in_off + tile_base * QK_K, tile_blocks * 8u, sh_q, sh_d);
        if (row0 < S.nrows) {
            for (uint b = 0u; b < tile_blocks; ++b) {
                const uint32_t qx_lo = sh_q[b * 8u + g][q];
                const uint32_t qx_hi = sh_q[b * 8u + g][4u + q];
                const float xd = sh_d[b * 8u + g];
                #pragma unroll
                for (uint rr = 0u; rr < IQ4_NR; ++rr) {
                    const uint8_t *raw = wp[rr] + (tile_base + b) * ink_quant::iq4_xs_bytes;
                    sumf[rr] += iq4_xs_block_step(raw, lane, g, lut_lane, qx_lo, qx_hi, xd);
                }
            }
        }
        if (tile_base + TILE_BLOCKS < nb_blocks) __syncthreads();
    }
    if (row0 < S.nrows) {
        #pragma unroll
        for (uint rr = 0u; rr < IQ4_NR; ++rr) {
            const float y = simd_sum(sumf[rr]);
            if (lane == 0u && row0 + rr < S.nrows) mv_epilogue(S, row0 + rr, y, A, CS, PB);
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void k_quant_x_q8_b1(
    [[maybe_unused]] const uchar *W, [[maybe_unused]] const uchar *PB,
    [[maybe_unused]] float *A, [[maybe_unused]] half *KV, [[maybe_unused]] float *CS,
    [[maybe_unused]] int *toks, INK_PACK_PARAM
) {
    const Seg S = load_mv_seg_by_idx(packed_args, blockIdx.y);
    const uint nb = S.K / QK8_0;
    const uint g = blockIdx.x * 16u + (threadIdx.x >> 3);
    if (g >= nb) return;
    const uint part = threadIdx.x & 7u;
    const float4 v = *reinterpret_cast<const float4 *>(A + S.in_off + g * QK8_0 + part * 4u);
    store_preq_group(A, uint(S.in2_off), nb, g, part, v);
}

extern "C" __global__ __launch_bounds__(128) void k_mv_iq4_xs_dp4a_preq(
    [[maybe_unused]] const uchar *W, [[maybe_unused]] const uchar *PB,
    [[maybe_unused]] float *A, [[maybe_unused]] half *KV, [[maybe_unused]] float *CS,
    [[maybe_unused]] int *toks, INK_PACK_PARAM
) {
    constexpr uint IQ4_NR = 4u;
    constexpr uint IQ4_ROWS = MV_NSG * IQ4_NR;
    const auto sel = select_mv_seg<false>(packed_args, blockIdx.x);
    const Seg &S = sel.seg;
    const uint tg = blockIdx.x, sg = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint row0 = (tg - S.tg_start) * IQ4_ROWS + sg * IQ4_NR;
    if (row0 >= S.nrows) return;
    const uchar *base = (S.weight_src == 1 ? PB : W) + ((ulong(S.w_hi) << 32) | S.w_lo);
    const uchar *wp[IQ4_NR];
    #pragma unroll
    for (uint rr = 0u; rr < IQ4_NR; ++rr) {
        wp[rr] = base + ulong(min(row0 + rr, S.nrows - 1u)) * S.row_bytes;
    }
    const int lut_lane = ink_routed_gu::iq4_nl_level_fast(lane & 15u);
    const uint nb_blocks = S.K / QK_K;
    const uint nb = nb_blocks * 8u;
    const uint32_t *pq = reinterpret_cast<const uint32_t *>(A + S.in2_off);
    const float *pd = reinterpret_cast<const float *>(pq + nb * 8u);
    const uint g = lane >> 2;
    const uint q = lane & 3u;
    float sumf[IQ4_NR] = {};
    for (uint b = 0u; b < nb_blocks; ++b) {
        const uint g_idx = b * 8u + g;
        const uint32_t qx_lo = pq[g_idx * 8u + q];
        const uint32_t qx_hi = pq[g_idx * 8u + 4u + q];
        const float xd = pd[g_idx];
        #pragma unroll
        for (uint rr = 0u; rr < IQ4_NR; ++rr) {
            const uint8_t *raw = wp[rr] + b * ink_quant::iq4_xs_bytes;
            sumf[rr] += iq4_xs_block_step(raw, lane, g, lut_lane, qx_lo, qx_hi, xd);
        }
    }
    #pragma unroll
    for (uint rr = 0u; rr < IQ4_NR; ++rr) {
        const float y = simd_sum(sumf[rr]);
        if (lane == 0u && row0 + rr < S.nrows) mv_epilogue(S, row0 + rr, y, A, CS, PB);
    }
}

extern "C" __global__ __launch_bounds__(128) void k_mv_q6k_dp4a(
    [[maybe_unused]] const uchar *W, [[maybe_unused]] const uchar *PB,
    [[maybe_unused]] float *A, [[maybe_unused]] half *KV, [[maybe_unused]] float *CS,
    [[maybe_unused]] int *toks, INK_PACK_PARAM
) {
    constexpr uint TILE_BLOCKS = MV_DP4A_TILE_NB / 8u;
    const auto sel = select_mv_seg<false>(packed_args, blockIdx.x);
    const Seg &S = sel.seg;
    const uint tg = blockIdx.x, sg = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint row0 = (tg - S.tg_start) * MV_ROWS + sg * MV_NR;
    const uchar *base = (S.weight_src == 1 ? PB : W) + ((ulong(S.w_hi) << 32) | S.w_lo);
    const uchar *wp[MV_NR];
    #pragma unroll
    for (int rr = 0; rr < MV_NR; ++rr) {
        wp[rr] = base + ulong(min(row0 + uint(rr), S.nrows - 1u)) * S.row_bytes;
    }
    __shared__ uint32_t sh_q[MV_DP4A_TILE_NB][9];
    __shared__ float sh_d[MV_DP4A_TILE_NB];
    const uint nb_blocks = S.K / QK_K;
    const uint ix = lane >> 4;
    const uint ip = (lane >> 3) & 1u;
    const uint j = lane & 7u;
    const uint l0 = 4u * j;
    const uint is = 8u * ip + (j >> 2);
    float sumf[MV_NR] = {};
    auto sub32 = [](uint32_t v) -> uint32_t {
        return ((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
    };
    for (uint tile_base = 0u; tile_base < nb_blocks; tile_base += TILE_BLOCKS) {
        const uint tile_blocks = min(TILE_BLOCKS, nb_blocks - tile_base);
        quantize_x_tile<false>(A + S.in_off + tile_base * QK_K, tile_blocks * 8u, sh_q, sh_d);
        if (row0 < S.nrows) {
            for (uint b = ix; b < tile_blocks; b += 2u) {
                const uint g_base = b * 8u + 4u * ip;
                const uint32_t qx0 = sh_q[g_base + 0u][j];
                const uint32_t qx1 = sh_q[g_base + 1u][j];
                const uint32_t qx2 = sh_q[g_base + 2u][j];
                const uint32_t qx3 = sh_q[g_base + 3u][j];
                const float xd0 = sh_d[g_base + 0u];
                const float xd1 = sh_d[g_base + 1u];
                const float xd2 = sh_d[g_base + 2u];
                const float xd3 = sh_d[g_base + 3u];
                #pragma unroll
                for (int rr = 0; rr < MV_NR; ++rr) {
                    const auto &blk = reinterpret_cast<const block_q6_K *>(wp[rr])[tile_base + b];
                    const uint32_t ql0 = read_u32_align2(blk.ql + 64u * ip + l0);
                    const uint32_t ql1 = read_u32_align2(blk.ql + 64u * ip + 32u + l0);
                    const uint32_t qh4 = read_u32_align2(blk.qh + 32u * ip + l0);
                    const uint32_t w0 = sub32((ql0 & 0x0F0F0F0Fu) | ((qh4 & 0x03030303u) << 4));
                    const uint32_t w1 = sub32((ql1 & 0x0F0F0F0Fu) | ((qh4 & 0x0C0C0C0Cu) << 2));
                    const uint32_t w2 = sub32(((ql0 >> 4) & 0x0F0F0F0Fu) | (qh4 & 0x30303030u));
                    const uint32_t w3 = sub32(((ql1 >> 4) & 0x0F0F0F0Fu) | ((qh4 >> 2) & 0x30303030u));
                    const int8_t *sc = blk.scales + is;
                    const float acc = fmaf(float(sc[0]) * xd0, float(ink_dot4_s8(w0, qx0, 0)),
                                           fmaf(float(sc[2]) * xd1, float(ink_dot4_s8(w1, qx1, 0)),
                                                fmaf(float(sc[4]) * xd2, float(ink_dot4_s8(w2, qx2, 0)),
                                                     float(sc[6]) * xd3 * float(ink_dot4_s8(w3, qx3, 0)))));
                    sumf[rr] = fmaf(__half2float(blk.d), acc, sumf[rr]);
                }
            }
        }
        if (tile_base + TILE_BLOCKS < nb_blocks) __syncthreads();
    }
    if (row0 < S.nrows) {
        #pragma unroll
        for (int rr = 0; rr < MV_NR; ++rr) {
            const float y = simd_sum(sumf[rr]);
            if (lane == 0u && row0 + uint(rr) < S.nrows) mv_epilogue(S, row0 + uint(rr), y, A, CS, PB);
        }
    }
}

namespace {
template <bool IsQ5>
__device__ __forceinline__ void mv_qk_k_dp4a(
    const uchar *W, const uchar *PB, float *A, float *CS, const ArgPack &packed_args
) {
    constexpr uint TILE_BLOCKS = MV_DP4A_TILE_NB / 8u;
    const auto sel = select_mv_seg<false>(packed_args, blockIdx.x);
    const Seg &S = sel.seg;
    const uint tg = blockIdx.x, sg = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint row0 = (tg - S.tg_start) * MV_ROWS + sg * MV_NR;
    const uchar *base = (S.weight_src == 1 ? PB : W) + ((ulong(S.w_hi) << 32) | S.w_lo);
    const uchar *wp[MV_NR];
    #pragma unroll
    for (int rr = 0; rr < MV_NR; ++rr) {
        wp[rr] = base + ulong(min(row0 + uint(rr), S.nrows - 1u)) * S.row_bytes;
    }
    __shared__ uint32_t sh_q[MV_DP4A_TILE_NB][9];
    __shared__ float sh_d[MV_DP4A_TILE_NB];
    __shared__ float sh_s[MV_DP4A_TILE_NB];
    const uint nb_blocks = S.K / QK_K;
    const uint lane_g = lane >> 3;
    const uint group = 2u * lane_g;
    const uint part = lane & 7u;
    float sumf[MV_NR] = {};
    for (uint tile_base = 0u; tile_base < nb_blocks; tile_base += TILE_BLOCKS) {
        const uint tile_blocks = min(TILE_BLOCKS, nb_blocks - tile_base);
        quantize_x_tile<true>(A + S.in_off + tile_base * QK_K, tile_blocks * 8u, sh_q, sh_d, sh_s);
        if (row0 < S.nrows) {
            for (uint b = 0u; b < tile_blocks; ++b) {
                const uint32_t qx_lo = sh_q[b * 8u + group][part];
                const uint32_t qx_hi = sh_q[b * 8u + group + 1u][part];
                const float xd_lo = sh_d[b * 8u + group];
                const float xd_hi = sh_d[b * 8u + group + 1u];
                const float xs_lo = sh_s[b * 8u + group];
                const float xs_hi = sh_s[b * 8u + group + 1u];
                #pragma unroll
                for (int rr = 0; rr < MV_NR; ++rr) {
                    using Block = std::conditional_t<IsQ5, block_q5_K, block_q4_K>;
                    const auto &blk = reinterpret_cast<const Block *>(wp[rr])[tile_base + b];
                    ink_quant::ScaleMin lo, hi;
                    ink_quant::qk_header_scales_u4(*reinterpret_cast<const uint4 *>(&blk), lane_g, lo, hi);
                    const uint32_t p32 = *reinterpret_cast<const uint32_t *>(blk.qs + 16u * group + 4u * part);
                    uint32_t w_lo = p32 & 0x0F0F0F0Fu;
                    uint32_t w_hi = (p32 >> 4) & 0x0F0F0F0Fu;
                    if constexpr (IsQ5) {
                        const uint32_t qh32 = *reinterpret_cast<const uint32_t *>(blk.qh + 4u * part);
                        w_lo |= ((qh32 >> group) & 0x01010101u) << 4;
                        w_hi |= ((qh32 >> (group + 1u)) & 0x01010101u) << 4;
                    }
                    sumf[rr] = fmaf(lo.scale * xd_lo, float(ink_dot4_s8(w_lo, qx_lo, 0)),
                                    fmaf(hi.scale * xd_hi, float(ink_dot4_s8(w_hi, qx_hi, 0)), sumf[rr]));
                    if (part == 0u) sumf[rr] = fmaf(-lo.min, xs_lo, fmaf(-hi.min, xs_hi, sumf[rr]));
                }
            }
        }
        if (tile_base + TILE_BLOCKS < nb_blocks) __syncthreads();
    }
    if (row0 < S.nrows) {
        #pragma unroll
        for (int rr = 0; rr < MV_NR; ++rr) {
            const float y = simd_sum(sumf[rr]);
            if (lane == 0u && row0 + uint(rr) < S.nrows) mv_epilogue(S, row0 + uint(rr), y, A, CS, PB);
        }
    }
}
} // namespace

extern "C" __global__ __launch_bounds__(128) void k_mv_q6k_dp4a_preq(
    [[maybe_unused]] const uchar *W, [[maybe_unused]] const uchar *PB,
    [[maybe_unused]] float *A, [[maybe_unused]] half *KV, [[maybe_unused]] float *CS,
    [[maybe_unused]] int *toks, INK_PACK_PARAM
) {
    const auto sel = select_mv_seg<false>(packed_args, blockIdx.x);
    const Seg &S = sel.seg;
    const uint tg = blockIdx.x, sg = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint row0 = (tg - S.tg_start) * MV_ROWS + sg * MV_NR;
    if (row0 >= S.nrows) return;
    const uchar *base = (S.weight_src == 1 ? PB : W) + ((ulong(S.w_hi) << 32) | S.w_lo);
    const uchar *wp[MV_NR];
    #pragma unroll
    for (int rr = 0; rr < MV_NR; ++rr) {
        wp[rr] = base + ulong(min(row0 + uint(rr), S.nrows - 1u)) * S.row_bytes;
    }
    const uint nb_blocks = S.K / QK_K;
    const uint32_t *pq = reinterpret_cast<const uint32_t *>(A + S.in2_off);
    const float *pd = reinterpret_cast<const float *>(pq + nb_blocks * 64u);
    const uint ix = lane >> 4;
    const uint ip = (lane >> 3) & 1u;
    const uint j = lane & 7u;
    const uint l0 = 4u * j;
    const uint is = 8u * ip + (j >> 2);
    float sumf[MV_NR] = {};
    auto sub32 = [](uint32_t v) -> uint32_t {
        return ((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
    };
    for (uint b = ix; b < nb_blocks; b += 2u) {
        const uint g_base = b * 8u + 4u * ip;
        const uint32_t qx0 = pq[(g_base + 0u) * 8u + j];
        const uint32_t qx1 = pq[(g_base + 1u) * 8u + j];
        const uint32_t qx2 = pq[(g_base + 2u) * 8u + j];
        const uint32_t qx3 = pq[(g_base + 3u) * 8u + j];
        const float xd0 = pd[g_base + 0u];
        const float xd1 = pd[g_base + 1u];
        const float xd2 = pd[g_base + 2u];
        const float xd3 = pd[g_base + 3u];
        #pragma unroll
        for (int rr = 0; rr < MV_NR; ++rr) {
            const auto &blk = reinterpret_cast<const block_q6_K *>(wp[rr])[b];
            const uint32_t ql0 = read_u32_align2(blk.ql + 64u * ip + l0);
            const uint32_t ql1 = read_u32_align2(blk.ql + 64u * ip + 32u + l0);
            const uint32_t qh4 = read_u32_align2(blk.qh + 32u * ip + l0);
            const uint32_t w0 = sub32((ql0 & 0x0F0F0F0Fu) | ((qh4 & 0x03030303u) << 4));
            const uint32_t w1 = sub32((ql1 & 0x0F0F0F0Fu) | ((qh4 & 0x0C0C0C0Cu) << 2));
            const uint32_t w2 = sub32(((ql0 >> 4) & 0x0F0F0F0Fu) | (qh4 & 0x30303030u));
            const uint32_t w3 = sub32(((ql1 >> 4) & 0x0F0F0F0Fu) | ((qh4 >> 2) & 0x30303030u));
            const int8_t *sc = blk.scales + is;
            const float acc = fmaf(float(sc[0]) * xd0, float(ink_dot4_s8(w0, qx0, 0)),
                                   fmaf(float(sc[2]) * xd1, float(ink_dot4_s8(w1, qx1, 0)),
                                        fmaf(float(sc[4]) * xd2, float(ink_dot4_s8(w2, qx2, 0)),
                                             float(sc[6]) * xd3 * float(ink_dot4_s8(w3, qx3, 0)))));
            sumf[rr] = fmaf(__half2float(blk.d), acc, sumf[rr]);
        }
    }
    #pragma unroll
    for (int rr = 0; rr < MV_NR; ++rr) {
        const float y = simd_sum(sumf[rr]);
        if (lane == 0u && row0 + uint(rr) < S.nrows) mv_epilogue(S, row0 + uint(rr), y, A, CS, PB);
    }
}

namespace {
template <bool IsQ5>
__device__ __forceinline__ void mv_qk_k_dp4a_preq(
    const uchar *W, const uchar *PB, float *A, float *CS, const ArgPack &packed_args
) {
    const auto sel = select_mv_seg<false>(packed_args, blockIdx.x);
    const Seg &S = sel.seg;
    const uint tg = blockIdx.x, sg = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint row0 = (tg - S.tg_start) * MV_ROWS + sg * MV_NR;
    if (row0 >= S.nrows) return;
    const uchar *base = (S.weight_src == 1 ? PB : W) + ((ulong(S.w_hi) << 32) | S.w_lo);
    const uchar *wp[MV_NR];
    #pragma unroll
    for (int rr = 0; rr < MV_NR; ++rr) {
        wp[rr] = base + ulong(min(row0 + uint(rr), S.nrows - 1u)) * S.row_bytes;
    }
    const uint nb_blocks = S.K / QK_K;
    const uint nb = nb_blocks * 8u;
    const uint32_t *pq = reinterpret_cast<const uint32_t *>(A + S.in2_off);
    const float *pd = reinterpret_cast<const float *>(pq + nb * 8u);
    const float *ps = pd + nb;
    const uint lane_g = lane >> 3;
    const uint group = 2u * lane_g;
    const uint part = lane & 7u;
    float sumf[MV_NR] = {};
    for (uint b = 0u; b < nb_blocks; ++b) {
        const uint g0 = b * 8u + group;
        const uint g1 = g0 + 1u;
        const uint32_t qx_lo = pq[g0 * 8u + part];
        const uint32_t qx_hi = pq[g1 * 8u + part];
        const float xd_lo = pd[g0];
        const float xd_hi = pd[g1];
        const float xs_lo = ps[g0];
        const float xs_hi = ps[g1];
        #pragma unroll
        for (int rr = 0; rr < MV_NR; ++rr) {
            using Block = std::conditional_t<IsQ5, block_q5_K, block_q4_K>;
            const auto &blk = reinterpret_cast<const Block *>(wp[rr])[b];
            ink_quant::ScaleMin lo, hi;
            ink_quant::qk_header_scales_u4(*reinterpret_cast<const uint4 *>(&blk), lane_g, lo, hi);
            const uint32_t p32 = *reinterpret_cast<const uint32_t *>(blk.qs + 16u * group + 4u * part);
            uint32_t w_lo = p32 & 0x0F0F0F0Fu;
            uint32_t w_hi = (p32 >> 4) & 0x0F0F0F0Fu;
            if constexpr (IsQ5) {
                const uint32_t qh32 = *reinterpret_cast<const uint32_t *>(blk.qh + 4u * part);
                w_lo |= ((qh32 >> group) & 0x01010101u) << 4;
                w_hi |= ((qh32 >> (group + 1u)) & 0x01010101u) << 4;
            }
            sumf[rr] = fmaf(lo.scale * xd_lo, float(ink_dot4_s8(w_lo, qx_lo, 0)),
                            fmaf(hi.scale * xd_hi, float(ink_dot4_s8(w_hi, qx_hi, 0)), sumf[rr]));
            if (part == 0u) sumf[rr] = fmaf(-lo.min, xs_lo, fmaf(-hi.min, xs_hi, sumf[rr]));
        }
    }
    #pragma unroll
    for (int rr = 0; rr < MV_NR; ++rr) {
        const float y = simd_sum(sumf[rr]);
        if (lane == 0u && row0 + uint(rr) < S.nrows) mv_epilogue(S, row0 + uint(rr), y, A, CS, PB);
    }
}
// Loads-first K-quant decode matvecs (lever 8 item 6, DECODE_ITEMS.md, 2026-12-12). The
// kernels above load a block's weights and then use them, one block at a time, so each block
// costs a memory round trip per warp. These issue the loads of U blocks (both rows, and their
// pre-quantized x) before the math of those blocks, which runs in the original order: each row
// still accumulates over blocks in ascending order with the same expressions, so the outputs are
// bit-identical. They also read the epilogue's operands up front (mv_epilogue_load).
template <bool IsQ5, uint U>
__device__ __forceinline__ void mv_qk_k_dp4a_preq_lf(
    const uchar *W, const uchar *PB, float *A, float *CS, const ArgPack &packed_args
) {
    using Block = std::conditional_t<IsQ5, block_q5_K, block_q4_K>;
    const auto sel = select_mv_seg<false>(packed_args, blockIdx.x);
    const Seg &S = sel.seg;
    const uint tg = blockIdx.x, sg = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint row0 = (tg - S.tg_start) * MV_ROWS + sg * MV_NR;
    if (row0 >= S.nrows) return;
    MvEpi epi[MV_NR] = {};
    #pragma unroll
    for (int rr = 0; rr < MV_NR; ++rr) {
        if (lane == 0u && row0 + uint(rr) < S.nrows) epi[rr] = mv_epilogue_load(S, row0 + uint(rr), A, CS, PB);
    }
    const uchar *base = (S.weight_src == 1 ? PB : W) + ((ulong(S.w_hi) << 32) | S.w_lo);
    const uchar *wp[MV_NR];
    #pragma unroll
    for (int rr = 0; rr < MV_NR; ++rr) {
        wp[rr] = base + ulong(min(row0 + uint(rr), S.nrows - 1u)) * S.row_bytes;
    }
    const uint nb_blocks = S.K / QK_K;
    const uint nb = nb_blocks * 8u;
    const uint32_t *pq = reinterpret_cast<const uint32_t *>(A + S.in2_off);
    const float *pd = reinterpret_cast<const float *>(pq + nb * 8u);
    const float *ps = pd + nb;
    const uint lane_g = lane >> 3;
    const uint group = 2u * lane_g;
    const uint part = lane & 7u;
    float sumf[MV_NR] = {};
    #pragma unroll 1
    for (uint b0 = 0u; b0 < nb_blocks; b0 += U) {
        uint4 hdr[U][MV_NR];
        uint32_t q32[U][MV_NR], h32[U][MV_NR];
        uint32_t qx_lo[U], qx_hi[U];
        float xd_lo[U], xd_hi[U], xs_lo[U], xs_hi[U];
        #pragma unroll
        for (uint u = 0u; u < U; ++u) {
            const uint b = b0 + u;
            if (b < nb_blocks) {
                const uint g0 = b * 8u + group;
                const uint g1 = g0 + 1u;
                qx_lo[u] = pq[g0 * 8u + part];
                qx_hi[u] = pq[g1 * 8u + part];
                xd_lo[u] = pd[g0];
                xd_hi[u] = pd[g1];
                xs_lo[u] = ps[g0];
                xs_hi[u] = ps[g1];
                #pragma unroll
                for (int rr = 0; rr < MV_NR; ++rr) {
                    const auto &blk = reinterpret_cast<const Block *>(wp[rr])[b];
                    hdr[u][rr] = *reinterpret_cast<const uint4 *>(&blk);
                    q32[u][rr] = *reinterpret_cast<const uint32_t *>(blk.qs + 16u * group + 4u * part);
                    if constexpr (IsQ5) h32[u][rr] = *reinterpret_cast<const uint32_t *>(blk.qh + 4u * part);
                }
            }
        }
        #pragma unroll
        for (uint u = 0u; u < U; ++u) {
            if (b0 + u < nb_blocks) {
                #pragma unroll
                for (int rr = 0; rr < MV_NR; ++rr) {
                    ink_quant::ScaleMin lo, hi;
                    ink_quant::qk_header_scales_u4(hdr[u][rr], lane_g, lo, hi);
                    const uint32_t p32 = q32[u][rr];
                    uint32_t w_lo = p32 & 0x0F0F0F0Fu;
                    uint32_t w_hi = (p32 >> 4) & 0x0F0F0F0Fu;
                    if constexpr (IsQ5) {
                        const uint32_t qh32 = h32[u][rr];
                        w_lo |= ((qh32 >> group) & 0x01010101u) << 4;
                        w_hi |= ((qh32 >> (group + 1u)) & 0x01010101u) << 4;
                    }
                    sumf[rr] = fmaf(lo.scale * xd_lo[u], float(ink_dot4_s8(w_lo, qx_lo[u], 0)),
                                    fmaf(hi.scale * xd_hi[u], float(ink_dot4_s8(w_hi, qx_hi[u], 0)), sumf[rr]));
                    if (part == 0u) sumf[rr] = fmaf(-lo.min, xs_lo[u], fmaf(-hi.min, xs_hi[u], sumf[rr]));
                }
            }
        }
    }
    #pragma unroll
    for (int rr = 0; rr < MV_NR; ++rr) {
        const float y = simd_sum(sumf[rr]);
        if (lane == 0u && row0 + uint(rr) < S.nrows) mv_epilogue_store(S, row0 + uint(rr), y, epi[rr], A, CS);
    }
}

template <uint U>
__device__ __forceinline__ void mv_q6k_dp4a_preq_lf(
    const uchar *W, const uchar *PB, float *A, float *CS, const ArgPack &packed_args
) {
    const auto sel = select_mv_seg<false>(packed_args, blockIdx.x);
    const Seg &S = sel.seg;
    const uint tg = blockIdx.x, sg = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint row0 = (tg - S.tg_start) * MV_ROWS + sg * MV_NR;
    if (row0 >= S.nrows) return;
    MvEpi epi[MV_NR] = {};
    #pragma unroll
    for (int rr = 0; rr < MV_NR; ++rr) {
        if (lane == 0u && row0 + uint(rr) < S.nrows) epi[rr] = mv_epilogue_load(S, row0 + uint(rr), A, CS, PB);
    }
    const uchar *base = (S.weight_src == 1 ? PB : W) + ((ulong(S.w_hi) << 32) | S.w_lo);
    const uchar *wp[MV_NR];
    #pragma unroll
    for (int rr = 0; rr < MV_NR; ++rr) {
        wp[rr] = base + ulong(min(row0 + uint(rr), S.nrows - 1u)) * S.row_bytes;
    }
    const uint nb_blocks = S.K / QK_K;
    const uint32_t *pq = reinterpret_cast<const uint32_t *>(A + S.in2_off);
    const float *pd = reinterpret_cast<const float *>(pq + nb_blocks * 64u);
    const uint ix = lane >> 4;
    const uint ip = (lane >> 3) & 1u;
    const uint j = lane & 7u;
    const uint l0 = 4u * j;
    const uint is = 8u * ip + (j >> 2);
    float sumf[MV_NR] = {};
    auto sub32 = [](uint32_t v) -> uint32_t {
        return ((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
    };
    #pragma unroll 1
    for (uint b0 = ix; b0 < nb_blocks; b0 += 2u * U) {
        uint32_t qx[U][4], ql0[U][MV_NR], ql1[U][MV_NR], qh4[U][MV_NR];
        float xd[U][4];
        int8_t sc[U][MV_NR][4];
        half d[U][MV_NR];
        #pragma unroll
        for (uint u = 0u; u < U; ++u) {
            const uint b = b0 + 2u * u;
            if (b < nb_blocks) {
                const uint g_base = b * 8u + 4u * ip;
                #pragma unroll
                for (uint k = 0u; k < 4u; ++k) {
                    qx[u][k] = pq[(g_base + k) * 8u + j];
                    xd[u][k] = pd[g_base + k];
                }
                #pragma unroll
                for (int rr = 0; rr < MV_NR; ++rr) {
                    const auto &blk = reinterpret_cast<const block_q6_K *>(wp[rr])[b];
                    ql0[u][rr] = read_u32_align2(blk.ql + 64u * ip + l0);
                    ql1[u][rr] = read_u32_align2(blk.ql + 64u * ip + 32u + l0);
                    qh4[u][rr] = read_u32_align2(blk.qh + 32u * ip + l0);
                    #pragma unroll
                    for (uint k = 0u; k < 4u; ++k) sc[u][rr][k] = blk.scales[is + 2u * k];
                    d[u][rr] = blk.d;
                }
            }
        }
        #pragma unroll
        for (uint u = 0u; u < U; ++u) {
            if (b0 + 2u * u < nb_blocks) {
                #pragma unroll
                for (int rr = 0; rr < MV_NR; ++rr) {
                    const uint32_t w0 = sub32((ql0[u][rr] & 0x0F0F0F0Fu) | ((qh4[u][rr] & 0x03030303u) << 4));
                    const uint32_t w1 = sub32((ql1[u][rr] & 0x0F0F0F0Fu) | ((qh4[u][rr] & 0x0C0C0C0Cu) << 2));
                    const uint32_t w2 = sub32(((ql0[u][rr] >> 4) & 0x0F0F0F0Fu) | (qh4[u][rr] & 0x30303030u));
                    const uint32_t w3 = sub32(((ql1[u][rr] >> 4) & 0x0F0F0F0Fu) | ((qh4[u][rr] >> 2) & 0x30303030u));
                    const float acc = fmaf(float(sc[u][rr][0]) * xd[u][0], float(ink_dot4_s8(w0, qx[u][0], 0)),
                                           fmaf(float(sc[u][rr][1]) * xd[u][1], float(ink_dot4_s8(w1, qx[u][1], 0)),
                                                fmaf(float(sc[u][rr][2]) * xd[u][2], float(ink_dot4_s8(w2, qx[u][2], 0)),
                                                     float(sc[u][rr][3]) * xd[u][3] * float(ink_dot4_s8(w3, qx[u][3], 0)))));
                    sumf[rr] = fmaf(__half2float(d[u][rr]), acc, sumf[rr]);
                }
            }
        }
    }
    #pragma unroll
    for (int rr = 0; rr < MV_NR; ++rr) {
        const float y = simd_sum(sumf[rr]);
        if (lane == 0u && row0 + uint(rr) < S.nrows) mv_epilogue_store(S, row0 + uint(rr), y, epi[rr], A, CS);
    }
}
} // namespace

#define QK_LF(NAME, CALL) \
extern "C" __global__ __launch_bounds__(128) void NAME( \
    [[maybe_unused]] const uchar *W, [[maybe_unused]] const uchar *PB, \
    [[maybe_unused]] float *A, [[maybe_unused]] half *KV, [[maybe_unused]] float *CS, \
    [[maybe_unused]] int *toks, INK_PACK_PARAM) { CALL(W, PB, A, CS, packed_args); }
QK_LF(k_mv_q5k_dp4a_preq_lf2, (mv_qk_k_dp4a_preq_lf<true, 2>))
QK_LF(k_mv_q5k_dp4a_preq_lf3, (mv_qk_k_dp4a_preq_lf<true, 3>))
QK_LF(k_mv_q4k_dp4a_preq_lf2, (mv_qk_k_dp4a_preq_lf<false, 2>))
QK_LF(k_mv_q4k_dp4a_preq_lf3, (mv_qk_k_dp4a_preq_lf<false, 3>))
QK_LF(k_mv_q6k_dp4a_preq_lf2, mv_q6k_dp4a_preq_lf<2>)
QK_LF(k_mv_q6k_dp4a_preq_lf3, mv_q6k_dp4a_preq_lf<3>)
#undef QK_LF


extern "C" __global__ __launch_bounds__(128) void k_mv_q5k_dp4a_preq(
    [[maybe_unused]] const uchar *W, [[maybe_unused]] const uchar *PB,
    [[maybe_unused]] float *A, [[maybe_unused]] half *KV, [[maybe_unused]] float *CS,
    [[maybe_unused]] int *toks, INK_PACK_PARAM
) {
    mv_qk_k_dp4a_preq<true>(W, PB, A, CS, packed_args);
}

extern "C" __global__ __launch_bounds__(128) void k_mv_q4k_dp4a_preq(
    [[maybe_unused]] const uchar *W, [[maybe_unused]] const uchar *PB,
    [[maybe_unused]] float *A, [[maybe_unused]] half *KV, [[maybe_unused]] float *CS,
    [[maybe_unused]] int *toks, INK_PACK_PARAM
) {
    mv_qk_k_dp4a_preq<false>(W, PB, A, CS, packed_args);
}

extern "C" __global__ __launch_bounds__(128) void k_mv_q5k_dp4a(
    [[maybe_unused]] const uchar *W, [[maybe_unused]] const uchar *PB,
    [[maybe_unused]] float *A, [[maybe_unused]] half *KV, [[maybe_unused]] float *CS,
    [[maybe_unused]] int *toks, INK_PACK_PARAM
) {
    mv_qk_k_dp4a<true>(W, PB, A, CS, packed_args);
}

extern "C" __global__ __launch_bounds__(128) void k_mv_q4k_dp4a(
    [[maybe_unused]] const uchar *W, [[maybe_unused]] const uchar *PB,
    [[maybe_unused]] float *A, [[maybe_unused]] half *KV, [[maybe_unused]] float *CS,
    [[maybe_unused]] int *toks, INK_PACK_PARAM
) {
    mv_qk_k_dp4a<false>(W, PB, A, CS, packed_args);
}

#ifdef INK_ROCM_IQ3
namespace {
struct VerifyIq4ArgmaxArgs {
    uint weight_lo, weight_hi, row_bytes, nrows, k;
    uint input, stride, q8_off, part_off, width;
};
static_assert(sizeof(VerifyIq4ArgmaxArgs) == 40);

template <int Width>
__device__ __forceinline__ void verify_iq4_xs_argmax_w(
    const VerifyIq4ArgmaxArgs &a, const uchar *W, float *A
) {
    const uint sg = threadIdx.x >> 5;
    const uint lane = threadIdx.x & 31u;
    const uint g = lane >> 2;
    const uint q = lane & 3u;
    const int lut_lane = ink_routed_gu::iq4_nl_level_fast(lane & 15u);
    const uchar *base = W + ((ulong(a.weight_hi) << 32) | a.weight_lo);
    const uint nb_blocks = a.k / QK_K;
    const uint nb = nb_blocks * 8u;
    const uint q8_stride = nb * 10u;

    float best_v[Width];
    int best_i[Width];
    #pragma unroll
    for (int r = 0; r < Width; ++r) {
        best_v[r] = -INFINITY;
        best_i[r] = 0x7fffffff;
    }

    const uint row_step = gridDim.x * 4u;
    for (uint row = blockIdx.x * 4u + sg; row < a.nrows; row += row_step) {
        const uchar *wp = base + ulong(row) * a.row_bytes;
        float sumf[Width] = {};
        for (uint b = 0u; b < nb_blocks; ++b) {
            const uint32_t *w32 = reinterpret_cast<const uint32_t *>(wp + b * ink_quant::iq4_xs_bytes);
            const uint32_t hdr0 = w32[0];
            const uint32_t hdr1 = w32[1];
            const uint32_t packed = w32[2u + lane];
            const uint32_t w_lo = iq4_nl_pack4_shfl(lut_lane, packed);
            const uint32_t w_hi = iq4_nl_pack4_shfl(lut_lane, packed >> 4u);
            const float d = __half2float(__ushort_as_half(uint16_t(hdr0 & 0xFFFFu)));
            const uint32_t lo_s = (hdr1 >> (4u * g)) & 15u;
            const uint32_t hi_s = (hdr0 >> (16u + 2u * g)) & 3u;
            const float ls = d * float(int(lo_s | (hi_s << 4u)) - 32);
            const uint g_idx = b * 8u + g;
            #pragma unroll
            for (int r = 0; r < Width; ++r) {
                const uint32_t *pq = reinterpret_cast<const uint32_t *>(A + a.q8_off + uint(r) * q8_stride);
                const float *pd = reinterpret_cast<const float *>(pq + nb * 8u);
                const uint32_t qx_lo = pq[g_idx * 8u + q];
                const uint32_t qx_hi = pq[g_idx * 8u + 4u + q];
                int acc = ink_dot4_s8(w_lo, qx_lo, 0);
                acc = ink_dot4_s8(w_hi, qx_hi, acc);
                sumf[r] += (ls * pd[g_idx]) * float(acc);
            }
        }
        #pragma unroll
        for (int r = 0; r < Width; ++r) {
            const float v = simd_sum(sumf[r]);
            if (lane == 0u && (v > best_v[r] || (v == best_v[r] && int(row) < best_i[r]))) {
                best_v[r] = v;
                best_i[r] = int(row);
            }
        }
    }

    __shared__ float sh_v[4][8];
    __shared__ int sh_i[4][8];
    if (lane == 0u) {
        #pragma unroll
        for (int r = 0; r < Width; ++r) {
            sh_v[sg][r] = best_v[r];
            sh_i[sg][r] = best_i[r];
        }
    }
    __syncthreads();
    if (sg == 0u && lane < uint(Width)) {
        const uint r = lane;
        float mv = sh_v[0][r];
        int mi = sh_i[0][r];
        #pragma unroll
        for (uint w = 1u; w < 4u; ++w) {
            const float v = sh_v[w][r];
            const int ii = sh_i[w][r];
            if (v > mv || (v == mv && ii < mi)) {
                mv = v;
                mi = ii;
            }
        }
        const uint out_off = a.part_off + r * (2u * gridDim.x) + 2u * blockIdx.x;
        A[out_off] = mv;
        A[out_off + 1u] = __int_as_float(mi);
    }
}
} // namespace

extern "C" __global__ __launch_bounds__(128) void k_quant_x_q8_batch(
    [[maybe_unused]] const uchar *W, [[maybe_unused]] const uchar *PB,
    [[maybe_unused]] float *A, [[maybe_unused]] half *KV, [[maybe_unused]] float *CS,
    [[maybe_unused]] int *toks, INK_PACK_PARAM
) {
    const auto a = arg<VerifyIq4ArgmaxArgs>(packed_args);
    const uint r = blockIdx.y;
    if (r >= a.width) return;
    const uint nb = a.k / QK8_0;
    const uint g = blockIdx.x * 16u + (threadIdx.x >> 3);
    if (g >= nb) return;
    const uint part = threadIdx.x & 7u;
    const float4 v = *reinterpret_cast<const float4 *>(A + a.input + size_t(r) * a.stride + g * QK8_0 + part * 4u);
    uint32_t packed;
    float d, sum;
    quantize_x_subwarp<true>(v, packed, d, sum);
    uint32_t *pq = reinterpret_cast<uint32_t *>(A + a.q8_off + size_t(r) * (nb * 10u));
    float *pd = reinterpret_cast<float *>(pq + nb * 8u);
    float *ps = pd + nb;
    pq[g * 8u + part] = packed;
    if (part == 0u) {
        pd[g] = d;
        ps[g] = sum;
    }
}

extern "C" __global__ __launch_bounds__(128) void k_verify_iq4_xs_argmax(
    [[maybe_unused]] const uchar *W, [[maybe_unused]] const uchar *PB,
    [[maybe_unused]] float *A, [[maybe_unused]] half *KV, [[maybe_unused]] float *CS,
    [[maybe_unused]] int *toks, INK_PACK_PARAM
) {
    const auto a = arg<VerifyIq4ArgmaxArgs>(packed_args);
    switch (a.width) {
        case 2: verify_iq4_xs_argmax_w<2>(a, W, A); return;
        case 3: verify_iq4_xs_argmax_w<3>(a, W, A); return;
        case 4: verify_iq4_xs_argmax_w<4>(a, W, A); return;
        case 5: verify_iq4_xs_argmax_w<5>(a, W, A); return;
        case 6: verify_iq4_xs_argmax_w<6>(a, W, A); return;
        case 7: verify_iq4_xs_argmax_w<7>(a, W, A); return;
        default: verify_iq4_xs_argmax_w<8>(a, W, A); return;
    }
}
#endif // INK_ROCM_IQ3
#endif // __CUDACC__

namespace {

template <int RHS>
__device__ __forceinline__ void mv_post_epilogue(const Seg &s, uint row, uint stride,
                                                 const float (&ys)[RHS], float *A, float *CS,
                                                 const uchar *PB, const VerifierPrefix &prefix) {
    float *h = CS + s.cs_off + row * 3u;
    const float *w = reinterpret_cast<const float *>(PB + s.convw_off) + row * 4u;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    #pragma unroll
    for (int k = 0; k < RHS; ++k) {
        const int t = RHS - 1 - k;
        float *arena = A + t * stride;
        const float y = ys[t];
        const float conv = w0 * h0 + w1 * h1 + w2 * h2 + w3 * y;
        h0 = h1; h1 = h2; h2 = y;
        if (prefix && uint(k) + 3u < uint(RHS)) prefix.record(s.cs_off / 3u + row, uint(k), y);
        if (uint(k) + 1u == prefix.keep) { h[0] = h0; h[1] = h1; h[2] = h2; }
        float o = (y + conv) * 0.4472135954999579f;
        if (s.res_off >= 0) o += arena[s.res_off + row];
        arena[s.out_off + row] = o;
    }
    if (!prefix.keep) { h[0] = h0; h[1] = h1; h[2] = h2; }
}

// Each lane decodes its 8-element Q8_0 slice once into registers for all RHS arenas.
template <int RHS, int NR = MV_NR, bool FusePost = true>
__device__ __forceinline__ void mv_q8_tile(const Seg &s, uint row0, uint stride, const uchar *base,
                                          const uchar *PB, float *A, float *CS, uint lane,
                                          const ArgPack &packed_args) {
    const uchar *w[NR];
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        w[r] = base + ulong(min(row0 + r, s.nrows - 1)) * s.row_bytes;
    }
    const uint grp = lane & 3u;
    const int nb = int(s.K / QK8_0);
    float sum[RHS][NR] = {};
    for (int ib = int(lane >> 2); ib < nb; ib += 8) {
        const float *x = A + s.in_off + ib * QK8_0 + grp * 8u;
        float4 v0[RHS], v1[RHS];
        #pragma unroll
        for (int t = 0; t < RHS; ++t) {
            v0[t] = *reinterpret_cast<const float4 *>(x + t * stride);
            v1[t] = *reinterpret_cast<const float4 *>(x + t * stride + 4);
        }
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            const auto &b = reinterpret_cast<const block_q8_0 *>(w[r])[ib];
            const float d = __half2float(b.d);
            int8_t qs[8];
            ink_memcpy(qs, b.qs + grp * 8u, 8);
            const float q0 = float(qs[0]), q1 = float(qs[1]), q2 = float(qs[2]), q3 = float(qs[3]);
            const float q4 = float(qs[4]), q5 = float(qs[5]), q6 = float(qs[6]), q7 = float(qs[7]);
            #pragma unroll
            for (int t = 0; t < RHS; ++t) {
                const float p = fmaf(v0[t].x, q0, fmaf(v0[t].y, q1, fmaf(v0[t].z, q2, v0[t].w * q3)))
                              + fmaf(v1[t].x, q4, fmaf(v1[t].y, q5, fmaf(v1[t].z, q6, v1[t].w * q7)));
                sum[t][r] = fmaf(d, p, sum[t][r]);
            }
        }
    }
    if constexpr (FusePost) {
        if (s.epi != 0) {
            const VerifierPrefix prefix = VerifierPrefix::read(packed_args);
            #pragma unroll
            for (int r = 0; r < NR; ++r) {
                float ys[RHS];
                #pragma unroll
                for (int t = 0; t < RHS; ++t) ys[t] = simd_sum(sum[t][r]);
                if (lane == 0 && row0 + r < s.nrows) {
                    mv_post_epilogue<RHS>(s, row0 + r, stride, ys, A, CS, PB, prefix);
                }
            }
            return;
        }
    }
    #pragma unroll
    for (int t = 0; t < RHS; ++t) {
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            const float y = simd_sum(sum[t][r]);
            if (lane == 0 && row0 + r < s.nrows) A[t * stride + s.out_off + row0 + r] = y;
        }
    }
}

} // namespace

INK_KERNEL(k_mv_q8_proj) {
    const auto sel = select_mv_seg<true>(packed_args, blockIdx.x);
    const Seg &s = sel.seg;
    const uint row0 = (blockIdx.x - s.tg_start) * MV_ROWS + (threadIdx.x >> 5) * MV_NR;
    if (row0 >= s.nrows) return;
    constexpr uint tile_width = 4;
    const uint token = blockIdx.y * tile_width;
    const uint lane = threadIdx.x & 31;
    const uchar *base = (s.weight_src == 1 ? PB : W) + ((ulong(s.w_hi) << 32) | s.w_lo);
    float *arena = A + token * sel.tstride;
    const uint n = min(tile_width, sel.tokens - token);
    switch (n) {
        case 1: mv_q8_tile<1, MV_NR, true>(s, row0, sel.tstride, base, PB, arena, CS, lane, packed_args); break;
        case 2: mv_q8_tile<2, MV_NR, true>(s, row0, sel.tstride, base, PB, arena, CS, lane, packed_args); break;
        case 3: mv_q8_tile<3, MV_NR, true>(s, row0, sel.tstride, base, PB, arena, CS, lane, packed_args); break;
        default: mv_q8_tile<4, MV_NR, true>(s, row0, sel.tstride, base, PB, arena, CS, lane, packed_args); break;
    }
}

INK_KERNEL(k_mv_q8_proj_1r) {
    const auto sel = select_mv_seg<true>(packed_args, blockIdx.x);
    const Seg &s = sel.seg;
    const uint row0 = blockIdx.x - s.tg_start;
    if (row0 >= s.nrows) return;
    constexpr uint tile_width = 4;
    const uint token = blockIdx.y * tile_width;
    const uint lane = threadIdx.x & 31;
    const uchar *base = (s.weight_src == 1 ? PB : W) + ((ulong(s.w_hi) << 32) | s.w_lo);
    float *arena = A + token * sel.tstride;
    const uint n = min(tile_width, sel.tokens - token);
    switch (n) {
        case 1: mv_q8_tile<1, 1, false>(s, row0, sel.tstride, base, PB, arena, CS, lane, packed_args); break;
        case 2: mv_q8_tile<2, 1, false>(s, row0, sel.tstride, base, PB, arena, CS, lane, packed_args); break;
        case 3: mv_q8_tile<3, 1, false>(s, row0, sel.tstride, base, PB, arena, CS, lane, packed_args); break;
        default: mv_q8_tile<4, 1, false>(s, row0, sel.tstride, base, PB, arena, CS, lane, packed_args); break;
    }
}

namespace {

// Same lane ownership, per-block arithmetic and wave sum as the generic
// projection. Only independent RHS are interleaved; scale Q6_K after its four sums.
template <int RHS>
__device__ __forceinline__ void q6k_rhs(const uchar *w, int nb, const float *x, uint stride,
                                       uint lane, float (&acc)[RHS]) {
    const int tid = lane >> 1, ip = tid >> 3, l0 = 4 * (tid & 7), is = 8 * ip + (l0 >> 4);
    for (int ib = int(lane & 1u); ib < nb; ib += 2) {
        const auto &b = reinterpret_cast<const block_q6_K *>(w)[ib];
        const uchar *q1 = b.ql + 64 * ip + l0;
        const uchar *q2 = q1 + 32;
        const uchar *qh = b.qh + 32 * ip + l0;
        const int8_t *sc = b.scales + is;
        float sums[RHS][4] = {};
        #pragma unroll 1
        for (int l = 0; l < 4; ++l) {
            const float q0 = ((q1[l] & 0xF) | ((qh[l] & 0x03) << 4)) - 32;
            const float q1h = ((q2[l] & 0xF) | ((qh[l] & 0x0C) << 2)) - 32;
            const float q2h = ((q1[l] >> 4) | (qh[l] & 0x30)) - 32;
            const float q3 = ((q2[l] >> 4) | ((qh[l] & 0xC0) >> 2)) - 32;
            #pragma unroll
            for (int t = 0; t < RHS; ++t) {
                const float *v = x + ib * QK_K + 128 * ip + l0 + l + t * stride;
                sums[t][0] += v[0] * q0;
                sums[t][1] += v[32] * q1h;
                sums[t][2] += v[64] * q2h;
                sums[t][3] += v[96] * q3;
            }
        }
        const float d = __half2float(b.d);
        #pragma unroll
        for (int t = 0; t < RHS; ++t) {
            acc[t] += d * (sums[t][0] * sc[0] + sums[t][1] * sc[2] + sums[t][2] * sc[4] + sums[t][3] * sc[6]);
        }
    }
}

#ifdef INK_ROCM_IQ3
template <int RHS>
__device__ __forceinline__ void q5k_rhs2(const uchar *w0, const uchar *w1, int nb, const float *x,
                                         uint stride, uint lane, float (&acc)[MV_NR][RHS]) {
    const auto *b0 = reinterpret_cast<const block_q5_K *>(w0);
    const auto *b1 = reinterpret_cast<const block_q5_K *>(w1);
    const uint i = 64u * (lane >> 3) + 4u * (lane & 7u);
    for (int ib = 0; ib < nb; ++ib) {
        const float *xbase = x + ib * QK_K + i;
        float4 v0[RHS], v1[RHS];
        #pragma unroll
        for (int t = 0; t < RHS; ++t) {
            const float *v = xbase + t * stride;
            v0[t] = *reinterpret_cast<const float4 *>(v);
            v1[t] = *reinterpret_cast<const float4 *>(v + 32);
        }
        float4 lo, hi;
        ink_quant::load_q5k_lane_reg(b0[ib], lane, lo, hi);
        #pragma unroll
        for (int t = 0; t < RHS; ++t) acc[0][t] += dot(v0[t], lo) + dot(v1[t], hi);
        ink_quant::load_q5k_lane_reg(b1[ib], lane, lo, hi);
        #pragma unroll
        for (int t = 0; t < RHS; ++t) acc[1][t] += dot(v0[t], lo) + dot(v1[t], hi);
    }
}

__device__ __forceinline__ void q5k_rhs_dyn(const uchar *w, int nb, const float *x, uint stride,
                                            uint lane, uint n, float (&acc)[8]) {
    const uint i = 64u * (lane >> 3) + 4u * (lane & 7u);
    for (int ib = 0; ib < nb; ++ib) {
        float4 lo, hi;
        ink_quant::load_q5k_lane_reg(reinterpret_cast<const block_q5_K *>(w)[ib], lane, lo, hi);
        const float *base_v = x + ib * QK_K + i;
        #pragma unroll 1
        for (uint t = 0; t < n; ++t) {
            const float *v = base_v + t * stride;
            acc[t] += dot(*reinterpret_cast<const float4 *>(v), lo)
                    + dot(*reinterpret_cast<const float4 *>(v + 32), hi);
        }
    }
}
#endif

template <int RHS>
__device__ __forceinline__ void q4k_rhs2(const uchar *w0, const uchar *w1, int nb, const float *x,
                                         uint stride, uint lane, float (&acc)[MV_NR][RHS]) {
    const auto *b0 = reinterpret_cast<const block_q4_K *>(w0);
    const auto *b1 = reinterpret_cast<const block_q4_K *>(w1);
    const uint i = 64u * (lane >> 3) + 4u * (lane & 7u);
    for (int ib = 0; ib < nb; ++ib) {
        const float *xbase = x + ib * QK_K + i;
        float4 v0[RHS], v1[RHS];
        #pragma unroll
        for (int t = 0; t < RHS; ++t) {
            const float *v = xbase + t * stride;
            v0[t] = *reinterpret_cast<const float4 *>(v);
            v1[t] = *reinterpret_cast<const float4 *>(v + 32);
        }
        float4 lo, hi;
        ink_quant::load_q4k_lane_reg(b0[ib], lane, lo, hi);
        #pragma unroll
        for (int t = 0; t < RHS; ++t) acc[0][t] += dot(v0[t], lo) + dot(v1[t], hi);
        ink_quant::load_q4k_lane_reg(b1[ib], lane, lo, hi);
        #pragma unroll
        for (int t = 0; t < RHS; ++t) acc[1][t] += dot(v0[t], lo) + dot(v1[t], hi);
    }
}

template <int RHS>
__device__ __forceinline__ void bf16_rhs2(const uchar *w0, const uchar *w1, int K, const float *x,
                                          uint stride, uint lane, float (&acc)[MV_NR][RHS]) {
    for (int i = int(lane) * 8; i < K; i += 256) {
        float4 v0[RHS], v1[RHS];
        #pragma unroll
        for (int t = 0; t < RHS; ++t) {
            const float *v = x + i + t * stride;
            v0[t] = *reinterpret_cast<const float4 *>(v);
            v1[t] = *reinterpret_cast<const float4 *>(v + 4);
        }
        const ushort4 a0 = *reinterpret_cast<const ushort4 *>(w0 + 2 * i);
        const ushort4 b0 = *reinterpret_cast<const ushort4 *>(w0 + 2 * i + 8);
        const float4 wa0 = make_float4(bf16f(a0.x), bf16f(a0.y), bf16f(a0.z), bf16f(a0.w));
        const float4 wb0 = make_float4(bf16f(b0.x), bf16f(b0.y), bf16f(b0.z), bf16f(b0.w));
        #pragma unroll
        for (int t = 0; t < RHS; ++t) acc[0][t] += dot(v0[t], wa0) + dot(v1[t], wb0);
        const ushort4 a1 = *reinterpret_cast<const ushort4 *>(w1 + 2 * i);
        const ushort4 b1 = *reinterpret_cast<const ushort4 *>(w1 + 2 * i + 8);
        const float4 wa1 = make_float4(bf16f(a1.x), bf16f(a1.y), bf16f(a1.z), bf16f(a1.w));
        const float4 wb1 = make_float4(bf16f(b1.x), bf16f(b1.y), bf16f(b1.z), bf16f(b1.w));
        #pragma unroll
        for (int t = 0; t < RHS; ++t) acc[1][t] += dot(v0[t], wa1) + dot(v1[t], wb1);
    }
}

template <int RHS>
__device__ __forceinline__ void mv_qk_tile(const Seg &s, uint row0, uint stride, const uchar *base,
                                          const uchar *PB, float *arena, float *CS, uint lane,
                                          const ArgPack &packed_args,
                                          const uint32_t *iq3_lut) {
    const float *x = arena + s.in_off;
    float acc[MV_NR][RHS] = {};
    const uint r1 = min(row0 + 1u, s.nrows - 1u);
    const uchar *w0 = base + ulong(row0) * s.row_bytes;
    const uchar *w1 = base + ulong(r1) * s.row_bytes;
    if (s.wtype == 12) {
        q4k_rhs2(w0, w1, s.K / QK_K, x, stride, lane, acc);
    }
    #ifdef INK_ROCM_IQ3
    else if (s.wtype == 13) {
        q5k_rhs2(w0, w1, s.K / QK_K, x, stride, lane, acc);
    }
    #endif
    else if (s.wtype == 30) {
        bf16_rhs2(w0, w1, s.K, x, stride, lane, acc);
    } else {
        for (uint rr = 0; rr < MV_NR; ++rr) {
            const uint row = row0 + rr;
            if (row >= s.nrows) break;
            const uchar *w = base + ulong(row) * s.row_bytes;
            if (s.wtype == 18) lowbit_rhs<block_iq3_xxs>(w, s.K / QK_K, x, stride, lane, acc[rr], iq3_lut);
            else if (s.wtype == 23) lowbit_rhs<block_iq4_xs>(w, s.K / QK_K, x, stride, lane, acc[rr]);
            else q6k_rhs(w, s.K / QK_K, x, stride, lane, acc[rr]);
        }
    }
    if (s.epi != 0) {
        const VerifierPrefix prefix = VerifierPrefix::read(packed_args);
        #pragma unroll
        for (uint rr = 0; rr < MV_NR; ++rr) {
            const uint row = row0 + rr;
            if (row >= s.nrows) break;
            float ys[RHS];
            #pragma unroll
            for (int t = 0; t < RHS; ++t) ys[t] = simd_sum(acc[rr][t]);
            if (lane == 0) mv_post_epilogue<RHS>(s, row, stride, ys, arena, CS, PB, prefix);
        }
        return;
    }
    #pragma unroll
    for (uint rr = 0; rr < MV_NR; ++rr) {
        const uint row = row0 + rr;
        if (row >= s.nrows) break;
        #pragma unroll
        for (int t = 0; t < RHS; ++t) {
            const float y = simd_sum(acc[rr][t]);
            if (lane == 0) arena[t * stride + s.out_off + row] = y;
        }
    }
}


#ifdef INK_ROCM_IQ3
struct VerifyQ5Head {
    uint weight_lo, weight_hi, row_bytes, nrows, k;
    uint input, stride, logits, extra_logits, width;
};
static_assert(sizeof(VerifyQ5Head) == 40);

// Share the activation vector loads across MV_NR=2 rows per wave (bit-identical FP32).
template <int RHS>
__device__ __forceinline__ void verify_q5_head(VerifyQ5Head a, const uchar *W, float *A,
                                               [[maybe_unused]] float *tiles) {
    const uint sg = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint first = blockIdx.x * MV_ROWS + sg * MV_NR;
    if (first >= a.nrows) return;
    const auto *base = W + ((ulong(a.weight_hi) << 32) | a.weight_lo);
    const uint r1 = min(first + 1u, a.nrows - 1u);
    const auto *b0 = reinterpret_cast<const block_q5_K *>(base + ulong(first) * a.row_bytes);
    const auto *b1 = reinterpret_cast<const block_q5_K *>(base + ulong(r1) * a.row_bytes);
    const uint nb = a.k / QK_K;
    const uint i = 64u * (lane >> 3) + 4u * (lane & 7u);
    float sums[MV_NR][RHS] = {};
    #pragma unroll 1
    for (uint ib = 0; ib < nb; ++ib) {
        float4 lo0, hi0, lo1, hi1;
        ink_quant::load_q5k_lane_reg(b0[ib], lane, lo0, hi0);
        ink_quant::load_q5k_lane_reg(b1[ib], lane, lo1, hi1);
        #if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
        #endif
        const float *xbase = A + a.input + ib * QK_K + i;
        #pragma unroll
        for (int t = 0; t < RHS; ++t) {
            const float *v = xbase + t * a.stride;
            const float4 v0 = *reinterpret_cast<const float4 *>(v);
            const float4 v1 = *reinterpret_cast<const float4 *>(v + 32);
            sums[0][t] += dot(v0, lo0) + dot(v1, hi0);
            sums[1][t] += dot(v0, lo1) + dot(v1, hi1);
            #if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
            #endif
        }
    }
    #pragma unroll
    for (uint rr = 0; rr < MV_NR; ++rr) {
        const uint row = first + rr;
        if (row < a.nrows) {
            #pragma unroll
            for (int t = 0; t < RHS; ++t) {
                const float sum = simd_sum(sums[rr][t]);
                if (lane == 0) {
                    const uint dst = t == 0 ? a.logits : a.extra_logits + (t - 1) * a.nrows;
                    A[dst + row] = sum;
                }
            }
        }
    }
}

__device__ __forceinline__ void verify_q5_head_dyn(VerifyQ5Head a, const uchar *W, float *A) {
    const uint sg = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint first = blockIdx.x * MV_ROWS + sg * MV_NR;
    const auto *base = W + ((ulong(a.weight_hi) << 32) | a.weight_lo);
    for (uint row = first; row < min(first + MV_NR, a.nrows); ++row) {
        float sums[8] = {};
        q5k_rhs_dyn(base + ulong(row) * a.row_bytes, a.k / QK_K, A + a.input,
                    a.stride, lane, a.width, sums);
        #pragma unroll 1
        for (uint t = 0; t < a.width; ++t) {
            const float sum = simd_sum(sums[t]);
            if (lane == 0) {
                const uint dst = t == 0 ? a.logits : a.extra_logits + (t - 1u) * a.nrows;
                A[dst + row] = sum;
            }
        }
    }
}
#endif

} // namespace

#ifdef INK_ROCM_IQ3
INK_KERNEL(k_verify_q5_head) {
    extern __shared__ float tiles[];
    const auto a = arg<VerifyQ5Head>(packed_args);
    switch (a.width) {
        case 1: verify_q5_head<1>(a, W, A, tiles); break;
        case 2: verify_q5_head<2>(a, W, A, tiles); break;
        case 3: verify_q5_head<3>(a, W, A, tiles); break;
        default: verify_q5_head<4>(a, W, A, tiles); break;
    }
}

INK_KERNEL(k_verify_q5_head_wide) {
    const auto a = arg<VerifyQ5Head>(packed_args);
    verify_q5_head_dyn(a, W, A);
}
#endif

INK_KERNEL(k_mv_qk_proj) {
    const auto sel = select_mv_seg<true>(packed_args, blockIdx.x);
    const Seg &s = sel.seg;
    __shared__ uint32_t iq3_lut[256];
    if (s.wtype == 18u) {
        iq3_lut[threadIdx.x] = ink_routed_gu::grid_iq3_xxs[threadIdx.x];
        iq3_lut[threadIdx.x + 128u] = ink_routed_gu::grid_iq3_xxs[threadIdx.x + 128u];
        __syncthreads();
    }
    const uint sg = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint row0 = (blockIdx.x - s.tg_start) * MV_ROWS + sg * MV_NR;
    if (row0 >= s.nrows) return;
    constexpr uint tile_width = 4u;
    const uint token = blockIdx.y * tile_width;
    const uchar *base = (s.weight_src == 1 ? PB : W) + ((ulong(s.w_hi) << 32) | s.w_lo);
    float *arena = A + token * sel.tstride;
    const uint n = min(tile_width, sel.tokens - token);
    switch (n) {
        case 1: mv_qk_tile<1>(s, row0, sel.tstride, base, PB, arena, CS, lane, packed_args, iq3_lut); break;
        case 2: mv_qk_tile<2>(s, row0, sel.tstride, base, PB, arena, CS, lane, packed_args, iq3_lut); break;
        case 3: mv_qk_tile<3>(s, row0, sel.tstride, base, PB, arena, CS, lane, packed_args, iq3_lut); break;
        default: mv_qk_tile<4>(s, row0, sel.tstride, base, PB, arena, CS, lane, packed_args, iq3_lut); break;
    }
}

namespace {

#define GU_NSG 4

// One wave computes gate row i and up row i of one expert -> SiTU.
template <bool Direct = false>
__device__ __forceinline__ void moe_gu(const MoeArgs &a, const uchar *W, float *A,
                                       uint k, const HotWeights *hot = nullptr) {
    const uint sg = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = (int) A[a.sel_off + k];
    const uint i = blockIdx.x * GU_NSG + sg;
    const ulong base = (ulong(a.gu_hi) << 32 | a.gu_lo) + (ulong) e * a.gu_expert_bytes;
    const uchar *expert = W + base;
    if constexpr (Direct) expert = hot->expert(expert, e, a.gu_expert_bytes, hot->gu_lo, hot->gu_hi);
    const uchar *wp[2] = { expert + (ulong) i * a.gu_row_bytes,
                           expert + (ulong) (FF + i) * a.gu_row_bytes };
    float sumf[2] = {0.0f, 0.0f};
    dot_q4k<2>(wp, E / 256, A + a.x_off, lane, sumf);
    const float gt = simd_sum(sumf[0]), up = simd_sum(sumf[1]);
    if (lane == 0) {
        const float act = a.beta * tanhf(gt / a.beta) * sigm(gt) * (a.lbeta > 0 ? a.lbeta * tanhf(up / a.lbeta) : up);
        A[a.act_off + k * FF + i] = act;
    }
}

__device__ __forceinline__ void moe_post(const MoeArgs &a, const uchar *PB, float *A,
                                         float *CS, uint row, float y) {
    float *h = CS + a.cs_off + row * 3;
    const float *w = (const float *) (PB + a.convw_off) + row * 4;
    moe_post_channel(h, w, A[a.res_off + row], A + a.out_off + row, y);
}

// Down projection for all TOPK experts at once + weighted sum. Q8_0 or Q5_0 rows (K = FF);
// lane handles (expert, block) items f = lane + 32*s (TOPK*36 = 288 = 9*32).
#define DN_NSG 2
#define DN_NR  2

template <bool StoreSum, bool Direct = false>
__device__ __forceinline__ void moe_down(const MoeArgs &a, const uchar *W, const uchar *PB,
                                         float *A, float *CS, uint sum_off,
                                         const HotWeights *hot = nullptr) {
    const uint tg = blockIdx.x, sg = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint row0 = (tg * DN_NSG + sg) * DN_NR;
    const ulong base = ulong(a.dn_hi) << 32 | a.dn_lo;
    float acc[DN_NR] = {0.0f, 0.0f};
    for (int s = 0; s < 9; s++) {
        const int f = lane + 32 * s, k = f / 36, b = f % 36;
        const float4 *x4 = (const float4 *) (A + a.act_off + k * FF + b * 32);
        float4 xv[8];
        for (int i = 0; i < 8; i++) xv[i] = x4[i];
        const int e = (int) A[a.sel_off + k];
        const uchar *expert = W + base + (ulong) e * a.dn_expert_bytes;
        if constexpr (Direct) expert = hot->expert(expert, e, a.dn_expert_bytes, hot->dn_lo, hot->dn_hi);
        down_rows<DN_NR>(expert, row0, a.dn_row_bytes, a.dn_type, b, xv, A[a.sel_off + TOPK + k], acc);
    }
    for (int rr = 0; rr < DN_NR; rr++) {
        const float y = simd_sum(acc[rr]);
        if (lane == 0) {
            const uint row = row0 + rr;
            if constexpr (StoreSum) A[sum_off + row] = y;
            else moe_post(a, PB, A, CS, row, y);
        }
    }
}

} // namespace

INK_KERNEL(k_moe_gu) {
    moe_gu(arg<MoeArgs>(packed_args), W, A, blockIdx.y);
}

INK_KERNEL(k_moe_down) {
    moe_down<false>(arg<MoeArgs>(packed_args), W, PB, A, CS, 0);
}

// Same per-token workgroups as scalar GU/down, with grid.z equal to the chunk's token_count.
INK_KERNEL(k_moe_gu_batch) {
    const MoeBatchArgs batch = arg<MoeBatchArgs>(packed_args);
    moe_gu(batch.moe, W, batch.arena(A, blockIdx.z), blockIdx.y);
}

extern "C" __global__ __launch_bounds__(128) void k_q4_route_sparse(const uchar *W, float *A,
    HotArgs<MoeBatchArgs> args, uint *scratch) {
    const auto &batch = args.moe;
    const ink_routed_q4::Scratch work{scratch, batch.token_count};
    for (uint j = blockIdx.y; j < work.total()[0]; j += gridDim.y) {
        const uint a = work.sparse()[j];
        moe_gu<true>(batch.moe, W, batch.arena(A, a / TOPK), a % TOPK, &args.hot);
    }
}

INK_KERNEL(k_moe_down_batch) {
    const MoeBatchArgs batch = arg<MoeBatchArgs>(packed_args);
    moe_down<true>(batch.moe, W, PB, batch.arena(A, blockIdx.z), CS, batch.sum_off);
}

INK_KERNEL(k_moe_gu_hot) {
    const auto args = arg<HotArgs<MoeArgs>>(packed_args);
    moe_gu<true>(args.moe, W, A, blockIdx.y, &args.hot);
}

INK_KERNEL(k_moe_down_hot) {
    const auto args = arg<HotArgs<MoeArgs>>(packed_args);
    moe_down<false, true>(args.moe, W, PB, A, CS, 0, &args.hot);
}

INK_KERNEL(k_moe_gu_batch_hot) {
    const auto args = arg<HotArgs<MoeBatchArgs>>(packed_args);
    moe_gu<true>(args.moe.moe, W, args.moe.arena(A, blockIdx.z), blockIdx.y, &args.hot);
}

INK_KERNEL(k_moe_down_batch_hot) {
    const auto args = arg<HotArgs<MoeBatchArgs>>(packed_args);
    moe_down<true, true>(args.moe.moe, W, PB, args.moe.arena(A, blockIdx.z), CS, args.moe.sum_off, &args.hot);
}

// One token, E / 128 workgroups of 128 threads. The host launches in chronological order.
INK_KERNEL(k_moe_post_batch) {
    const MoeBatchArgs batch = arg<MoeBatchArgs>(packed_args);
    const uint row = blockIdx.x * blockDim.x + threadIdx.x;
    float *arena = batch.arena(A, 0);
    moe_post(batch.moe, PB, arena, CS, row, arena[batch.sum_off + row]);
}

// A thread owns one channel, keeping its oldest-to-newest taps through the whole chunk.
template<bool Prefix>
__device__ __forceinline__ void moe_post_chunk(const MoeBatchArgs &batch, const uchar *PB,
                                              float *A, float *CS, VerifierPrefix prefix = {}) {
    const MoeArgs &a = batch.moe;
    const uint row = blockIdx.x * blockDim.x + threadIdx.x;
    float *h = CS + a.cs_off + row * 3;
    const float *w = (const float *) (PB + a.convw_off) + row * 4;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    for (uint token = 0; token < batch.token_count; ++token) {
        float *arena = batch.arena(A, token);
        const float y = arena[batch.sum_off + row];
        const float conv = moe_post_conv(w, h0, h1, h2, y);
        h0 = h1; h1 = h2; h2 = y;
        if constexpr (Prefix) {
            if (prefix && token + 3u < batch.token_count) prefix.record(a.cs_off / 3 + row, token, y);
            if (token + 1 == prefix.keep) { h[0] = h0; h[1] = h1; h[2] = h2; }
        }
        arena[a.out_off + row] = moe_post_output(arena[a.res_off + row], y, conv);
    }
    if (!Prefix || !prefix.keep) { h[0] = h0; h[1] = h1; h[2] = h2; }
}
INK_KERNEL(k_moe_post_chunk) {
    moe_post_chunk<false>(arg<MoeBatchArgs>(packed_args), PB, A, CS);
}
INK_KERNEL(k_moe_post_chunk_prefix) {
    moe_post_chunk<true>(arg<MoeBatchArgs>(packed_args), PB, A, CS, VerifierPrefix::read(packed_args));
}

// Parallel 4-tap FIR MoE post-conv for prefill (reads sum_off, writes disjoint out_off).
// Grid: (E / 64, token_count.div_ceil(8), 1), block: 64.
INK_KERNEL(k_moe_post_par) {
    const auto batch = arg<MoeBatchArgs>(packed_args);
    const MoeArgs &a = batch.moe;
    const uint ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= E) return;
    const uint t0 = blockIdx.y * 8u;
    const uint t1 = min(batch.token_count, t0 + 8u);
    if (t0 >= t1) return;
    const float *h = CS + a.cs_off + ch * 3;
    const float *w = reinterpret_cast<const float *>(PB + a.convw_off) + ch * 4;
    auto raw_at = [&](uint t) -> float {
        return batch.arena(A, t)[batch.sum_off + ch];
    };
    float h0 = t0 >= 3u ? raw_at(t0 - 3u) : h[t0];
    float h1 = t0 >= 2u ? raw_at(t0 - 2u) : h[t0 + 1u];
    float h2 = t0 >= 1u ? raw_at(t0 - 1u) : h[t0 + 2u];
    for (uint t = t0; t < t1; ++t) {
        float *arena = batch.arena(A, t);
        const float y = arena[batch.sum_off + ch];
        const float conv = moe_post_conv(w, h0, h1, h2, y);
        h0 = h1; h1 = h2; h2 = y;
        arena[a.out_off + ch] = moe_post_output(arena[a.res_off + ch], y, conv);
    }
}

// Publishes the final 3 raw taps from sum_off into CS after k_moe_post_par.
// Grid: (E / 64, 1, 1), block: 64.
INK_KERNEL(k_moe_post_cs) {
    const auto batch = arg<MoeBatchArgs>(packed_args);
    const MoeArgs &a = batch.moe;
    const uint ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= E) return;
    float *h = CS + a.cs_off + ch * 3;
    const float ho[3] = {h[0], h[1], h[2]};
    auto raw_at = [&](uint t) -> float {
        return batch.arena(A, t)[batch.sum_off + ch];
    };
#pragma unroll
    for (uint k = 0; k < 3u; ++k) {
        const uint src = batch.token_count + k;
        h[k] = src < 3u ? ho[src] : raw_at(src - 3u);
    }
}
