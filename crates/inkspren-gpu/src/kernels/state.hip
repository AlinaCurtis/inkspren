// Inkling 2 Mini decode state-path kernels: HIP port of the k_embed / k_mix / k_norm / k_ctrl_apply /
// k_topk / k_argmax1 / k_argmax2 kernels from src/kernels.metal (source of truth; edit both together).
// Buffers: W = mmapped GGUF (quantized weights), PB = small f32 params + bf16 matrices, A = f32 activation
// arena, KV = K/V cache, CS = f32 conv state, toks = token ids. Arguments arrive packed in ArgPack.
// Arg structs mirror the repr(C) layouts in src/engine.rs exactly (sizes asserted below).
// "simdgroup" = 32 lanes (wave32): sg = threadIdx.x / 32, lane = threadIdx.x % 32.

#include "decode_common.h"
#include "whole_decode.h"
#include "dense_dequant.h"

struct EmbedArgs { uint emb_lo, emb_hi, row_bytes, norm_off, out0, out1, tok_index; float eps; };

// hcopy/hout/hstride/nof32 are prefill-batch fields, unused here. q8_out bit q: the CUDA B1 mix also
// writes output q pre-quantized at (q8_out & ~63) + q * E / 32 * 10 (store_preq_group, lever 8 item 5).
struct MixJob { uint nS, nQ; uint s_off[6]; int q_off; uint out_off[4]; int norm_off[4]; float eps; uint tstride;
                int ncopy[4][3]; uint q8_out; int hcopy[4][3]; int hout[4]; uint hstride, nof32; };

struct NormJob { uint in_off, out_off, w_off, ss_off; };
struct NormArgs { uint n, nparts; float eps; uint tstride; NormJob job[4]; };

struct CtrlJob { uint u_off, m_off, d_off, out_off, gain_off, forget_off, res_out, ss_off; int norm_w; uint ctr; };
struct CtrlArgs { uint nC; uint tstride; uint pad1, pad2; CtrlJob job[4]; };

struct ArgmaxArgs { uint logits_off, n, part_off, nparts, out_index; uint pad0, pad1, pad2; };

static_assert(sizeof(EmbedArgs) == 32);
static_assert(sizeof(MixJob) == 200);
static_assert(sizeof(NormArgs) == 80);
static_assert(sizeof(CtrlArgs) == 176);
static_assert(sizeof(ArgmaxArgs) == 32);

// q4_K sub-block scale / minimum pair for sub-block j (scale_min_k4 in kernels.metal)
__device__ __forceinline__ void scale_min_k4(int j, const uchar * q, float & sc, float & m) {
    if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// ---------------------------------------------------------------------------------------------
// embedding lookup (Q4_K row) + RMSNorm(token_embd_norm). 256 threads, one TG per token.

__device__ __forceinline__ void embed_q4(const EmbedArgs &a, const uchar *W, const uchar *PB,
                                         float *A, uint tok, int t, float *sh) {
    const uint tid = threadIdx.x, sg = tid / 32, lane = tid % 32;
    const ulong off = ((ulong) a.emb_hi << 32 | a.emb_lo) + (ulong) t * a.row_bytes;
    const ink_quant::block_q4_K * row = (const ink_quant::block_q4_K *) (W + off);
    float v[9];
    float ss = 0.0f;
    for (int k = 0; k < 9; k++) {
        const int j = tid, pair = j / 64, l = j % 64;
        const ink_quant::block_q4_K & b = row[k];
        const int sub = pair * 2 + (l >= 32 ? 1 : 0);
        const uchar q = b.qs[pair * 32 + (l & 31)];
        const int qv = l >= 32 ? (q >> 4) : (q & 0xF);
        float sc, m;
        scale_min_k4(sub, b.scales, sc, m);
        v[k] = __half2float(b.d) * sc * qv - __half2float(b.dmin) * m;
        ss += v[k] * v[k];
    }
    ss = tg_sum(ss, sh, sg, lane, 8);
    const float r = rsqrtf(ss / E + a.eps);
    const float * w = (const float *) (PB + a.norm_off);
    for (int k = 0; k < 9; k++) {
        const int i = tid + k * 256;
        const float o = v[k] * r * w[i];
        A[a.out0 + tok * E + i] = o;
        A[a.out1 + tok * E + i] = o;
    }
}

INK_KERNEL(k_embed) {
    const EmbedArgs a = arg<EmbedArgs>(packed_args);
    __shared__ float sh[32];
    const uint tok = blockIdx.x;
    embed_q4(a, W, PB, A, tok, toks[a.tok_index + tok], sh);
}

#if defined(__HIP_PLATFORM_AMD__) || defined(__CUDACC__)
struct VerifyEmbed { EmbedArgs embed; uint meta[2], proposals[2], table[2]; };
static_assert(sizeof(VerifyEmbed) == sizeof(EmbedArgs) + 24);

INK_KERNEL(k_verify_embed) {
    const auto args = arg<VerifyEmbed>(packed_args);
    const uint row = args.embed.tok_index;
    const uint pos = (&whole_meta(args.meta[0], args.meta[1]))[row].pos;
    const uint64_t proposals = (uint64_t(args.proposals[1]) << 32) | args.proposals[0];
    const uint64_t table = (uint64_t(args.table[1]) << 32) | args.table[0];
    const int id = reinterpret_cast<const int *>(proposals)[row];
    if (threadIdx.x == 0) toks[pos] = id;
    __shared__ float sh[32];
    embed_q4(args.embed, reinterpret_cast<const uchar *>(table), PB, A, 0, id, sh);
}
struct VerifyProposalArgs { uint source[2], proposals[2], receipt[2], conf[2], root, eos, width, vocab; };
static_assert(sizeof(VerifyProposalArgs) == 48);

template<class T> __device__ inline T *verify_ptr(const uint (&address)[2]) {
    return reinterpret_cast<T *>((uint64_t(address[1]) << 32) | address[0]);
}

INK_KERNEL(k_verify_pack) {
    const auto args = arg<VerifyProposalArgs>(packed_args);
    const auto *source = verify_ptr<const uint>(args.source);
    auto *out = verify_ptr<uint>(args.proposals);
    auto *receipt = verify_ptr<uint>(args.receipt);
    const auto *conf = (args.conf[0] | args.conf[1]) ? verify_ptr<const uint>(args.conf) : nullptr;
    out[0] = args.root;
    uint valid = args.width;
    for (uint i = 0; i < 7; ++i) {
        const uint id = source[i];
        receipt[i] = id;
        receipt[8 + i] = conf ? conf[i] : 0u;
        if (i + 1 < args.width) {
            if ((id == args.eos || id >= args.vocab) && valid == args.width) valid = i + 1;
            out[i + 1] = i + 1 < valid ? id : args.root;
        }
    }
    receipt[7] = valid;
}

struct VerifyCollectArgs { uint receipt[2], pos, width; };
static_assert(sizeof(VerifyCollectArgs) == 16);

INK_KERNEL(k_verify_collect) {
    const auto args = arg<VerifyCollectArgs>(packed_args);
    auto *receipt = verify_ptr<uint>(args.receipt);
    const uint i = threadIdx.x;
    if (i < args.width) receipt[8 + i] = toks[args.pos + i + 1];
}
#endif

// ---------------------------------------------------------------------------------------------
INK_KERNEL(k_embed_iq4_xs) {
    const EmbedArgs a = arg<EmbedArgs>(packed_args);
    const uint tok = blockIdx.x, tid = threadIdx.x, sg = tid / 32, lane = tid % 32;
    __shared__ float sh[32];
    const int t = toks[a.tok_index + tok];
    const ulong off = ((ulong) a.emb_hi << 32 | a.emb_lo) + (ulong) t * a.row_bytes;
    const auto *row = reinterpret_cast<const ink_quant::block_iq4_xs *>(W + off);
    float values[E / 256];
    float ss = 0.0f;
    for (uint k = 0; k < E / 256; ++k) {
        const auto *block = reinterpret_cast<const uint8_t *>(row + k);
        const float scale = ink_quant::iq4_xs_scale(block, tid / 32, __half2float(row[k].d));
        values[k] = scale * ink_quant::iq4_xs_level(block, tid);
        ss += values[k] * values[k];
    }
    const float r = rsqrtf(tg_sum(ss, sh, sg, lane, 8) / E + a.eps);
    const float *norm = reinterpret_cast<const float *>(PB + a.norm_off);
    for (uint k = 0; k < E / 256; ++k) {
        const uint i = k * 256 + tid;
        const float value = values[k] * r * norm[i];
        A[a.out0 + tok * E + i] = value;
        A[a.out1 + tok * E + i] = value;
    }
}

struct EmbedBatchArgs {
    uint row_bytes, norm_off, out0, arena_stride, tokens;
    float eps;
};
static_assert(sizeof(EmbedBatchArgs) == 24);

// Batched prefill embedding: grid = (tokens, 1, 1), block = 256.
// Tile row `tile` lives at W + tile * row_bytes and writes to arena row (tokens - 1 - tile).
INK_KERNEL(k_embed_batch) {
    const auto a = arg<EmbedBatchArgs>(packed_args);
    const uint tile = blockIdx.x;
    if (tile >= a.tokens) return;
    const uint tid = threadIdx.x, sg = tid / 32, lane = tid % 32;
    __shared__ float sh[32];
    const auto *row = reinterpret_cast<const ink_quant::block_q4_K *>(W + ulong(tile) * a.row_bytes);
    float v[9];
    float ss = 0.0f;
    for (int k = 0; k < 9; ++k) {
        const int j = tid, pair = j / 64, l = j % 64;
        const ink_quant::block_q4_K &b = row[k];
        const int sub = pair * 2 + (l >= 32 ? 1 : 0);
        const uchar q = b.qs[pair * 32 + (l & 31)];
        const int qv = l >= 32 ? (q >> 4) : (q & 0xF);
        float sc, m;
        scale_min_k4(sub, b.scales, sc, m);
        v[k] = __half2float(b.d) * sc * qv - __half2float(b.dmin) * m;
        ss += v[k] * v[k];
    }
    const float r = rsqrtf(tg_sum(ss, sh, sg, lane, 8) / E + a.eps);
    const float *w = reinterpret_cast<const float *>(PB + a.norm_off);
    float *dst = A + size_t(a.tokens - 1u - tile) * a.arena_stride + a.out0;
    for (int k = 0; k < 9; ++k) {
        const int i = tid + k * 256;
        dst[i] = v[k] * r * w[i];
    }
}

INK_KERNEL(k_embed_iq4_xs_batch) {
    const auto a = arg<EmbedBatchArgs>(packed_args);
    const uint tile = blockIdx.x;
    if (tile >= a.tokens) return;
    const uint tid = threadIdx.x, sg = tid / 32, lane = tid % 32;
    __shared__ float sh[32];
    const auto *row = reinterpret_cast<const ink_quant::block_iq4_xs *>(W + ulong(tile) * a.row_bytes);
    float values[E / 256];
    float ss = 0.0f;
    for (uint k = 0; k < E / 256; ++k) {
        const auto *block = reinterpret_cast<const uint8_t *>(row + k);
        const float scale = ink_quant::iq4_xs_scale(block, tid / 32, __half2float(row[k].d));
        values[k] = scale * ink_quant::iq4_xs_level(block, tid);
        ss += values[k] * values[k];
    }
    const float r = rsqrtf(tg_sum(ss, sh, sg, lane, 8) / E + a.eps);
    const float *norm = reinterpret_cast<const float *>(PB + a.norm_off);
    float *dst = A + size_t(a.tokens - 1u - tile) * a.arena_stride + a.out0;
    for (uint k = 0; k < E / 256; ++k) {
        const uint i = k * 256 + tid;
        dst[i] = values[k] * r * norm[i];
    }
}

// depth attention ("block attention residuals"): out_q = sum_i softmax_i(q . n_i / sqrt(E)) n_i, n_i = rmsnorm(s_i)
// optionally followed by RMSNorm with a weight. q_off < 0: identity (out = raw s_0). One TG per job, 192 threads (3 x float4 = 12 ch/thread).

#if defined(__CUDACC__)
extern "C" __global__ __launch_bounds__(576) void k_mix(
    [[maybe_unused]] const uchar *W, const uchar *PB, float *A, [[maybe_unused]] half *KV,
    [[maybe_unused]] float *CS, [[maybe_unused]] int *toks, INK_PACK_PARAM
) {
    constexpr uint NWARPS = 18u;
    const MixJob J = arg<MixJob>(packed_args, blockIdx.x);
    const uint tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u;
    const uint toff = blockIdx.y * J.tstride;
    __shared__ float part[NWARPS][32];
    __shared__ float red[32];
    __shared__ float sh2[NWARPS][4];
    __shared__ float coefficients[4][6];
    const uint nS = J.nS, nQ = J.nQ;
    float4 s[6];
    #pragma unroll
    for (uint i = 0; i < 6; i++) {
        if (i < nS) {
            const float4 *sp = reinterpret_cast<const float4 *>(A + J.s_off[i] + toff);
            s[i] = sp[tid];
        } else {
            s[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    auto dot4 = [](float4 a, float4 b) -> float {
        return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
    };
    float4 o[4];
    if (J.q_off < 0) {
        o[0] = s[0];
        o[1] = o[2] = o[3] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
        const float4 *Q = reinterpret_cast<const float4 *>(PB + J.q_off);
        float4 qv[4];
        #pragma unroll
        for (uint q = 0; q < 4; q++) {
            qv[q] = (q < nQ) ? Q[q * (E / 4u) + tid] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        #pragma unroll
        for (uint i = 0; i < 6; i++) {
            if (i < nS) {
                float ss = simd_sum(dot4(s[i], s[i]));
                float d0 = simd_sum(dot4(s[i], qv[0]));
                float d1 = nQ > 1 ? simd_sum(dot4(s[i], qv[1])) : 0.0f;
                float d2 = nQ > 2 ? simd_sum(dot4(s[i], qv[2])) : 0.0f;
                float d3 = nQ > 3 ? simd_sum(dot4(s[i], qv[3])) : 0.0f;
                if (lane == 0u) {
                    part[sg][i * 5u + 0u] = ss;
                    part[sg][i * 5u + 1u] = d0;
                    part[sg][i * 5u + 2u] = d1;
                    part[sg][i * 5u + 3u] = d2;
                    part[sg][i * 5u + 4u] = d3;
                }
            } else if (lane == 0u) {
                part[sg][i * 5u + 0u] = 0.0f;
                part[sg][i * 5u + 1u] = 0.0f;
                part[sg][i * 5u + 2u] = 0.0f;
                part[sg][i * 5u + 3u] = 0.0f;
                part[sg][i * 5u + 4u] = 0.0f;
            }
        }
        __syncthreads();
        if (tid < 30u) {
            float acc = 0.0f;
            #pragma unroll
            for (uint w = 0u; w < NWARPS; ++w) acc += part[w][tid];
            red[tid] = acc;
        }
        __syncthreads();
        if (tid < 4u) {
            const uint q = tid;
            float rr[6];
            #pragma unroll
            for (uint i = 0; i < 6; i++) rr[i] = rsqrtf(red[i * 5u] / E + 1e-6f);
            float sc[6], mx = -INFINITY;
            #pragma unroll
            for (uint i = 0; i < 6; i++) {
                sc[i] = i < nS ? rr[i] * red[i * 5u + 1u + q] * (1.0f / 48.0f) : -INFINITY;
                mx = fmaxf(mx, sc[i]);
            }
            float den = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 6; i++) {
                sc[i] = i < nS ? expf(sc[i] - mx) : 0.0f;
                den += sc[i];
            }
            const float inv_den = 1.0f / den;
            #pragma unroll
            for (uint i = 0; i < 6; i++) coefficients[q][i] = sc[i] * inv_den * rr[i];
        }
        __syncthreads();
        #pragma unroll
        for (uint q = 0; q < 4; q++) {
            if (q >= nQ) {
                o[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                continue;
            }
            float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 6; i++) {
                const float c = coefficients[q][i];
                ax = fmaf(c, s[i].x, ax);
                ay = fmaf(c, s[i].y, ay);
                az = fmaf(c, s[i].z, az);
                aw = fmaf(c, s[i].w, aw);
            }
            o[q] = make_float4(ax, ay, az, aw);
        }
    }
    const uint nOut = J.q_off < 0 ? 1u : nQ;
    float ssq[4];
    #pragma unroll
    for (uint q = 0; q < 4; q++) {
        ssq[q] = (q < nOut) ? simd_sum(dot4(o[q], o[q])) : 0.0f;
    }
    if (lane == 0u) {
        #pragma unroll
        for (int q = 0; q < 4; q++) sh2[sg][q] = ssq[q];
    }
    __syncthreads();
    float4 vals[4] = {};
    #pragma unroll
    for (uint q = 0; q < 4; q++) {
        if (q >= nOut) break;
        float t = 0.0f;
        #pragma unroll
        for (uint w = 0u; w < NWARPS; ++w) t += sh2[w][q];
        const float rn = rsqrtf(t / E + 1e-6f);
        const float4 on = make_float4(o[q].x * rn, o[q].y * rn, o[q].z * rn, o[q].w * rn);
        for (int c = 0; c < 3; c++) {
            if (J.ncopy[q][c] >= 0) {
                float4 *dp = reinterpret_cast<float4 *>(A + J.ncopy[q][c] + toff);
                dp[tid] = on;
            }
        }
        float4 *outp = reinterpret_cast<float4 *>(A + J.out_off[q] + toff);
        float4 val;
        if (J.norm_off[q] >= 0) {
            const float r = rsqrtf(t / E + J.eps);
            const float4 *wp = reinterpret_cast<const float4 *>(PB + J.norm_off[q]);
            const float4 wv = wp[tid];
            val = make_float4(o[q].x * r * wv.x, o[q].y * r * wv.y, o[q].z * r * wv.z, o[q].w * r * wv.w);
        } else {
            val = o[q];
        }
        outp[tid] = val;
        vals[q] = val;
    }
    // The next dp4a matvec's input, pre-quantized here instead of by k_quant_x_q8_b1 (lever 8 item 5).
    if ((J.q8_out & 15u) != 0u && gridDim.y == 1u)
        store_preq_outputs(A, J.q8_out, nOut, tid, vals[0], vals[1], vals[2], vals[3]);
}
#else
INK_KERNEL(k_mix) {
    // jobs are packed contiguously in the ArgPack: one MixJob per grid.x block
    const MixJob J = arg<MixJob>(packed_args, blockIdx.x);
    const uint tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u;
    const uint toff = blockIdx.y * J.tstride;
    // 192 threads (6 waves), 3 float4s (12 channels) per thread -> 192 * 12 = 2304 = E.
    __shared__ float part[6][32];
    __shared__ float red[32];
    __shared__ float sh2[6][4];
    const uint nS = J.nS, nQ = J.nQ;
    float4 s[6][3];
    #pragma unroll
    for (uint i = 0; i < 6; i++) {
        if (i < nS) {
            const float4 *sp = reinterpret_cast<const float4 *>(A + J.s_off[i] + toff);
            s[i][0] = sp[tid];
            s[i][1] = sp[tid + 192u];
            s[i][2] = sp[tid + 384u];
        } else {
            s[i][0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            s[i][1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            s[i][2] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    auto dot4 = [](float4 a, float4 b) -> float {
        return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
    };
    float4 o[4][3];
    if (J.q_off < 0) {
        #pragma unroll
        for (int k = 0; k < 3; k++) {
            o[0][k] = s[0][k];
            o[1][k] = o[2][k] = o[3][k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    } else {
        const float4 *Q = reinterpret_cast<const float4 *>(PB + J.q_off);
        float4 qv[4][3];
        #pragma unroll
        for (uint q = 0; q < 4; q++) {
            if (q < nQ) {
                const float4 *qp = Q + q * (E / 4);
                qv[q][0] = qp[tid];
                qv[q][1] = qp[tid + 192u];
                qv[q][2] = qp[tid + 384u];
            } else {
                qv[q][0] = qv[q][1] = qv[q][2] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        // v index: i*5 + 0 -> ss_i ; i*5 + 1 + q -> dot_iq
        #pragma unroll
        for (uint i = 0; i < 6; i++) {
            if (i < nS) {
                float ss = dot4(s[i][0], s[i][0]) + dot4(s[i][1], s[i][1]) + dot4(s[i][2], s[i][2]);
                float d0 = dot4(s[i][0], qv[0][0]) + dot4(s[i][1], qv[0][1]) + dot4(s[i][2], qv[0][2]);
                float d1 = nQ > 1 ? (dot4(s[i][0], qv[1][0]) + dot4(s[i][1], qv[1][1]) + dot4(s[i][2], qv[1][2])) : 0.0f;
                float d2 = nQ > 2 ? (dot4(s[i][0], qv[2][0]) + dot4(s[i][1], qv[2][1]) + dot4(s[i][2], qv[2][2])) : 0.0f;
                float d3 = nQ > 3 ? (dot4(s[i][0], qv[3][0]) + dot4(s[i][1], qv[3][1]) + dot4(s[i][2], qv[3][2])) : 0.0f;
                ss = simd_sum(ss);
                d0 = simd_sum(d0);
                if (nQ > 1) d1 = simd_sum(d1);
                if (nQ > 2) d2 = simd_sum(d2);
                if (nQ > 3) d3 = simd_sum(d3);
                if (lane == 0) {
                    part[sg][i * 5 + 0] = ss;
                    part[sg][i * 5 + 1] = d0;
                    part[sg][i * 5 + 2] = d1;
                    part[sg][i * 5 + 3] = d2;
                    part[sg][i * 5 + 4] = d3;
                }
            } else if (lane == 0) {
                part[sg][i * 5 + 0] = 0.0f;
                part[sg][i * 5 + 1] = 0.0f;
                part[sg][i * 5 + 2] = 0.0f;
                part[sg][i * 5 + 3] = 0.0f;
                part[sg][i * 5 + 4] = 0.0f;
            }
        }
        __syncthreads();
        if (tid < 30) {
            red[tid] = part[0][tid] + part[1][tid] + part[2][tid] + part[3][tid] + part[4][tid] + part[5][tid];
        }
        __syncthreads();
        float rr[6];
        #pragma unroll
        for (uint i = 0; i < 6; i++) rr[i] = rsqrtf(red[i * 5] / E + 1e-6f);
        #pragma unroll
        for (uint q = 0; q < 4; q++) {
            if (q >= nQ) {
                o[q][0] = o[q][1] = o[q][2] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                continue;
            }
            float sc[6], mx = -INFINITY;
            #pragma unroll
            for (uint i = 0; i < 6; i++) {
                sc[i] = i < nS ? rr[i] * red[i * 5 + 1 + q] * (1.0f / 48.0f) : -INFINITY;
                mx = fmaxf(mx, sc[i]);
            }
            float den = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 6; i++) {
                sc[i] = i < nS ? expf(sc[i] - mx) : 0.0f;
                den += sc[i];
            }
            const float inv_den = 1.0f / den;
            #pragma unroll
            for (uint i = 0; i < 6; i++) sc[i] = sc[i] * inv_den * rr[i];
            #pragma unroll
            for (int k = 0; k < 3; k++) {
                float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
                #pragma unroll
                for (uint i = 0; i < 6; i++) {
                    ax = fmaf(sc[i], s[i][k].x, ax);
                    ay = fmaf(sc[i], s[i][k].y, ay);
                    az = fmaf(sc[i], s[i][k].z, az);
                    aw = fmaf(sc[i], s[i][k].w, aw);
                }
                o[q][k] = make_float4(ax, ay, az, aw);
            }
        }
    }
    const uint nOut = J.q_off < 0 ? 1 : nQ;
    // optional RMSNorm per output: one reduction round for all outputs
    float ssq[4];
    #pragma unroll
    for (uint q = 0; q < 4; q++) {
        if (q < nOut) {
            const float t = dot4(o[q][0], o[q][0]) + dot4(o[q][1], o[q][1]) + dot4(o[q][2], o[q][2]);
            ssq[q] = simd_sum(t);
        } else {
            ssq[q] = 0.0f;
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int q = 0; q < 4; q++) sh2[sg][q] = ssq[q];
    }
    __syncthreads();
    #pragma unroll
    for (uint q = 0; q < 4; q++) {
        if (q >= nOut) break;
        const float t = sh2[0][q] + sh2[1][q] + sh2[2][q] + sh2[3][q] + sh2[4][q] + sh2[5][q];
        // plain RMSNorm copies (eps 1e-6, no weight) for the loop controllers' inputs
        const float rn = rsqrtf(t / E + 1e-6f);
        for (int c = 0; c < 3; c++) {
            if (J.ncopy[q][c] >= 0) {
                float4 *dp = reinterpret_cast<float4 *>(A + J.ncopy[q][c] + toff);
                #pragma unroll
                for (int k = 0; k < 3; k++) {
                    dp[tid + k * 192u] = make_float4(o[q][k].x * rn, o[q][k].y * rn, o[q][k].z * rn, o[q][k].w * rn);
                }
            }
        }
        float4 *outp = reinterpret_cast<float4 *>(A + J.out_off[q] + toff);
        if (J.norm_off[q] >= 0) {
            const float r = rsqrtf(t / E + J.eps);
            const float4 *wp = reinterpret_cast<const float4 *>(PB + J.norm_off[q]);
            #pragma unroll
            for (int k = 0; k < 3; k++) {
                const float4 wv = wp[tid + k * 192u];
                outp[tid + k * 192u] = make_float4(
                    o[q][k].x * r * wv.x, o[q][k].y * r * wv.y,
                    o[q][k].z * r * wv.z, o[q][k].w * r * wv.w);
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 3; k++) outp[tid + k * 192u] = o[q][k];
        }
    }
}
#endif

// ---------------------------------------------------------------------------------------------
// RMSNorm of up to 4 vectors from precomputed partial sums of squares (written by k_ctrl_apply). 256 threads,
// one TG per vector.

INK_KERNEL(k_norm) {
    const NormArgs a = arg<NormArgs>(packed_args);
    const NormJob J = a.job[blockIdx.x];
    const uint tok = blockIdx.y, toff = tok * a.tstride;
    const uint tid = threadIdx.x;
    const float r = rms_gain(A + J.ss_off + toff, a.nparts, a.eps);
    const float * w = (const float *) (PB + J.w_off);
    for (uint i = tid; i < E; i += 256) A[J.out_off + toff + i] = rms_weighted(A[J.in_off + toff + i], r, w[i]);
}

// ---------------------------------------------------------------------------------------------
// loop controller: out = u*(1 - tanh(F.g)) + tanh(G.g)*m ; G,F: E x 64 bf16. 8 lanes per channel;
// 256-thread TG = 32 channels. Writes the unnormalized out and per-TG partial sums of squares to ss_off
// (for k_norm in a separate dispatch); unlike the Metal original there is no last-TG normalization here.

INK_KERNEL(k_ctrl_apply) {
    const CtrlArgs a = arg<CtrlArgs>(packed_args);
    const uint tg = blockIdx.x, tok = blockIdx.z, toff = tok * a.tstride;
    const uint tid = threadIdx.x, sg = threadIdx.x / 32, lane = threadIdx.x % 32;
    __shared__ float sh[32];
    const CtrlJob J = a.job[blockIdx.y];
    const uint ch = tg * 32 + sg * 4 + lane / 8;
    const uint p = lane % 8;
    float g[8];
    for (int i = 0; i < 8; i++) g[i] = A[J.out_off + toff + p * 8 + i];
    auto q8_dot8 = [&](uint off) -> float {
        const auto *blk = reinterpret_cast<const ink_quant::block_q8_0 *>(
            PB + off + size_t(ch) * 68u + (p >> 2) * 34u);
        const float d = __half2float(blk->d);
        int8_t q[8];
        ink_memcpy(q, blk->qs + (p & 3u) * 8u, 8);
        return (q[0] * g[0] + q[1] * g[1] + q[2] * g[2] + q[3] * g[3] +
                q[4] * g[4] + q[5] * g[5] + q[6] * g[6] + q[7] * g[7]) * d;
    };
    float dg = q8_dot8(J.gain_off);
    float df = q8_dot8(J.forget_off);
    dg += simd_shuffle_xor(dg, 1); dg += simd_shuffle_xor(dg, 2); dg += simd_shuffle_xor(dg, 4);
    df += simd_shuffle_xor(df, 1); df += simd_shuffle_xor(df, 2); df += simd_shuffle_xor(df, 4);
    float o = 0;
    if (p == 0) {
        const float u = A[J.u_off + toff + ch], m = A[J.m_off + toff + ch];
        o = u - tanhf(df) * u + tanhf(dg) * m;
        A[J.res_out + toff + ch] = o;
    }
    const float ss = tg_sum(o * o, sh, sg, lane, 8);
    if (tid == 0) A[J.ss_off + toff + tg] = ss;
}

// ---------------------------------------------------------------------------------------------
// top-k over NEXP router logits (sigmoid scores + selection bias), normalized weights * wscale. one wave32.

static __device__ __forceinline__ void topk(const MoeArgs &a, float *A, const uchar *PB) {
    const uint lane = threadIdx.x;
    const float * lg = A + a.logits_off;
    const float * bias = (const float *) (PB + a.bias_off);
    float pr[4], sel[4];
    for (int i = 0; i < 4; i++) { const int e = lane * 4 + i; pr[i] = sigm(lg[e]); sel[i] = pr[i] + bias[e]; }
    float wsum = 0, myw = 0; int myid = 0;
    for (int k = 0; k < TOPK; k++) {
        float bv = sel[0]; int bi = 0;
        for (int i = 1; i < 4; i++) if (sel[i] > bv) { bv = sel[i]; bi = i; }
        const float mv = simd_max(bv);
        const int win = simd_min((bv == mv) ? (int) (lane * 4 + bi) : 1 << 20);
        const float pw = simd_shuffle(pr[win % 4], win / 4);
        if ((int) (lane * 4 + bi) == win) sel[bi] = -INFINITY;
        if (lane == (uint) k) { myid = win; myw = pw; }
        wsum += pw;
    }
    if (lane < TOPK) {
        A[a.sel_off + lane] = (float) myid;
        A[a.sel_off + TOPK + lane] = myw / (wsum + 1e-20f) * a.wscale;
    }
}

INK_KERNEL(k_topk) {
    topk(arg<MoeArgs>(packed_args), A, PB);
}

INK_KERNEL(k_topk_batch) {
    const MoeBatchArgs args = arg<MoeBatchArgs>(packed_args);
    topk(args.moe, A + blockIdx.y * args.arena_stride, PB);
}

// ---------------------------------------------------------------------------------------------
// argmax over the vocab logits: k_argmax1 (1024-thread TGs) writes per-TG (max, index) pairs to A,
// k_argmax2 (one wave32) reduces them and writes the winning token to toks[out_index].

INK_KERNEL(k_argmax1) {
    const ArgmaxArgs a = arg<ArgmaxArgs>(packed_args);
    const uint tg = blockIdx.x, ntg = gridDim.x;
    const uint tid = threadIdx.x, sg = threadIdx.x / 32, lane = threadIdx.x % 32;
    __shared__ float bv[32];
    __shared__ int bi[32];
    float best = -INFINITY; int idx = 0;
    for (uint i = tg * 1024 + tid; i < a.n; i += ntg * 1024) { const float v = A[a.logits_off + i]; if (v > best) { best = v; idx = i; } }
    const float m = simd_max(best);
    int c = best == m ? idx : 0x7fffffff; c = simd_min(c);
    if (lane == 0) { bv[sg] = m; bi[sg] = c; }
    __syncthreads();
    if (sg == 0) {
        float v = bv[lane]; int ii = bi[lane];
        const float m2 = simd_max(v);
        int c2 = v == m2 ? ii : 0x7fffffff; c2 = simd_min(c2);
        if (lane == 0) { A[a.part_off + 2 * tg] = m2; A[a.part_off + 2 * tg + 1] = as_type<float>(c2); }
    }
}

__device__ __forceinline__ int argmax2(const float *A, ArgmaxArgs a) {
    const uint lane = threadIdx.x;
    float best = -INFINITY; int idx = 0x7fffffff;
    for (uint i = lane; i < a.nparts; i += 32) {
        const float v = A[a.part_off + 2 * i]; const int ii = as_type<int>(A[a.part_off + 2 * i + 1]);
        if (v > best || (v == best && ii < idx)) { best = v; idx = ii; }
    }
    const float m = simd_max(best);
    int c = best == m ? idx : 0x7fffffff; c = simd_min(c);
    return c;
}

INK_KERNEL(k_argmax2) {
    const ArgmaxArgs a = arg<ArgmaxArgs>(packed_args);
    const int c = argmax2(A, a);
    if (threadIdx.x == 0) toks[a.out_index] = c;
}

#if defined(__HIP_PLATFORM_AMD__) || defined(__CUDACC__)
struct DraftTapArgs { uint src, stride, rows, tap, dst_lo, dst_hi; };
static_assert(sizeof(DraftTapArgs) == 24);

INK_KERNEL(k_draft_tap) {
    const auto a = arg<DraftTapArgs>(packed_args);
    auto *dst = reinterpret_cast<uint16_t *>((uint64_t(a.dst_hi) << 32) | a.dst_lo);
    const uint row = blockIdx.y, lane = blockIdx.x * blockDim.x + threadIdx.x;
#ifdef __CUDACC__
    const uint bits = __float_as_uint(A[a.src + (a.rows - 1 - row) * a.stride + lane]);
#else
    const uint bits = as_type<uint>(A[a.src + (a.rows - 1 - row) * a.stride + lane]);
#endif
    const uint rounded = bits + 0x7fffu + ((bits >> 16) & 1u);
    dst[(row * 4 + a.tap) * E + lane] = static_cast<uint16_t>(rounded >> 16);
}
#endif

#if defined(__HIP_PLATFORM_AMD__) || defined(__CUDACC__)
struct WholeArgmaxArgs { ArgmaxArgs argmax; uint meta_lo, meta_hi; };
static_assert(sizeof(WholeArgmaxArgs) == 40);

INK_KERNEL(k_whole_argmax2) {
    const auto args = arg<WholeArgmaxArgs>(packed_args);
    const int c = argmax2(A, args.argmax);
    if (threadIdx.x == 0) toks[whole_meta(args.meta_lo, args.meta_hi).pos + 1] = c;
}
#endif

INK_KERNEL(k_gather_routes) {
    const auto args = arg<MoeBatchArgs>(packed_args);
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= args.token_count * TOPK) return;
    const uint row = i / TOPK;
    A[args.sum_off + i] = args.arena(A, row)[args.moe.sel_off + i % TOPK];
}

struct RingXferArgs {
    uint ring_lo, ring_hi;
    uint ring_row_stride;
    uint ring_vec_off;
    uint arena_stride;
    uint arena_vec_off;
    uint rows;
    uint mode; // 0 = ring -> A, 1 = A -> ring, 2 = A[arena_vec_off] -> A[ring_vec_off + k*E]
    uint count;
};
static_assert(sizeof(RingXferArgs) == 36);

INK_KERNEL(k_ring_xfer) {
    const auto a = arg<RingXferArgs>(packed_args);
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint k = blockIdx.y;
    const uint r = blockIdx.z;
    if (i >= E || k >= a.count || r >= a.rows) return;
    if (a.mode == 2u) {
        const size_t base = size_t(r) * a.arena_stride;
        A[base + a.ring_vec_off + k * E + i] = A[base + a.arena_vec_off + i];
        return;
    }
    auto *ring = reinterpret_cast<float *>((uint64_t(a.ring_hi) << 32) | a.ring_lo);
    float *rptr = ring + size_t(r) * a.ring_row_stride + a.ring_vec_off + k * E + i;
    float *aptr = A + size_t(r) * a.arena_stride + a.arena_vec_off + k * E + i;
    if (a.mode == 1u) {
        *rptr = *aptr;
    } else {
        *aptr = *rptr;
    }
}

// ---------------------------------------------------------------------------------------------
// Exact GPU top-candidate extractor for fast non-greedy sampling (2 KB D2H vs 800 KB/row).
// Output layout (516 u32 words):
//   [0] count of tokens with softcapped(x) >= gmax - 12*temp (up to 256 stored)
//   [1] gmax bits (softcapped max)
//   [2] Z bits (full-vocab sum of exp((softcapped(x) - gmax) / temp))
//   [3] bad flag (non-zero if any NaN logit encountered)
//   [4 + 2*s], [4 + 2*s + 1] = raw logit bits, token id
extern "C" __global__ __launch_bounds__(256) void k_sample_cands_stage1(
    const float *logits, float *blk_max, uint *out, uint n_vocab, float softcap
) {
    const uint b = blockIdx.x;
    const uint tid = threadIdx.x, sg = tid >> 5, lane = tid & 31;
    if (b == 0 && tid == 0) {
        out[0] = 0;
        out[2] = 0;
        out[3] = 0;
    }
    const uint chunk = (n_vocab + 127u) >> 7;
    const uint v0 = b * chunk;
    const uint v1 = min(n_vocab, v0 + chunk);
    float mx = -INFINITY;
    uint bad = 0;
    for (uint v = v0 + tid; v < v1; v += 256u) {
        const float raw = logits[v];
        bad |= uint(isnan(raw));
        const float x = softcap > 0.0f ? softcap * tanhf(raw / softcap) : raw;
        mx = fmaxf(mx, x);
    }
    if (bad) atomicOr(&out[3], 1u);
    mx = simd_max(mx);
    __shared__ float s_w[8];
    if (lane == 0) s_w[sg] = mx;
    __syncthreads();
    if (sg == 0) {
        float v = lane < 8 ? s_w[lane] : -INFINITY;
        v = simd_max(v);
        if (lane == 0) blk_max[b] = v;
    }
}

extern "C" __global__ __launch_bounds__(256) void k_sample_cands_stage2(
    const float *logits, const float *blk_max, uint *out, uint n_vocab, float softcap, float temp
) {
    const uint b = blockIdx.x;
    const uint tid = threadIdx.x, sg = tid >> 5, lane = tid & 31;
    __shared__ float s_max, s_w[8];
    if (sg == 0) {
        float mx = fmaxf(fmaxf(blk_max[lane], blk_max[lane + 32]),
                         fmaxf(blk_max[lane + 64], blk_max[lane + 96]));
        mx = simd_max(mx);
        if (lane == 0) s_max = mx;
    }
    __syncthreads();
    const float gmax = s_max;
    const float t = fmaxf(temp, 1e-6f);
    const float inv_t = 1.0f / t;
    const float cut = gmax - 12.0f * t;
    if (b == 0 && tid == 0) out[1] = as_type<uint>(gmax);

    const uint chunk = (n_vocab + 127u) >> 7;
    const uint v0 = b * chunk;
    const uint v1 = min(n_vocab, v0 + chunk);
    float z_acc = 0.0f;
    for (uint v = v0 + tid; v < v1; v += 256u) {
        const float raw = logits[v];
        const float x = softcap > 0.0f ? softcap * tanhf(raw / softcap) : raw;
        const float scaled = (x - gmax) * inv_t;
        if (scaled > -40.0f) z_acc += expf(scaled);
        if (x >= cut) {
            const uint slot = atomicAdd(&out[0], 1u);
            if (slot < 256u) {
                out[4u + 2u * slot] = as_type<uint>(raw);
                out[4u + 2u * slot + 1u] = v;
            }
        }
    }
    z_acc = simd_sum(z_acc);
    if (lane == 0) s_w[sg] = z_acc;
    __syncthreads();
    if (sg == 0) {
        float v = lane < 8 ? s_w[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0 && v > 0.0f) atomicAdd(reinterpret_cast<float *>(&out[2]), v);
    }
}
