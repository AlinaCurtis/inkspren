#pragma once

#include "gpu_compat.h"

using uchar = unsigned char;
using ushort = unsigned short;
using uint = unsigned int;
using ulong = uint64_t;
using half = __half;
using kv_t = half;

constexpr int E = 2304, NH = 24, NKV = 8, HD = 128, NREL = 16;
constexpr int EXT = 1024, NEXP = 128, TOPK = 8, FF = 1152;
__device__ __forceinline__ float rms_gain(const float *partials, uint n, float eps) {
    float ss = 0;
    for (uint i = 0; i < n; i++) ss += partials[i];
    return rsqrtf(ss / E + eps);
}

__device__ __forceinline__ float rms_weighted(float x, float gain, float w) {
    return x * gain * w;
}

__device__ __forceinline__ float moe_post_conv(const float *w, float h0, float h1, float h2,
                                              float y) {
    return w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * y;
}

__device__ __forceinline__ float moe_post_output(float residual, float y, float conv) {
    return residual + (y + conv) * 0.4472135954999579f;
}

__device__ __forceinline__ void moe_post_channel(float *h, const float *w, float residual,
                                                float *out, float y) {
    const float h0 = h[0], h1 = h[1], h2 = h[2];
    const float conv = moe_post_conv(w, h0, h1, h2, y);
    h[0] = h1; h[1] = h2; h[2] = y;
    *out = moe_post_output(residual, y, conv);
}

constexpr float QK_CLIP = 22.627416610717773f, REL_CLIP = 8.0f;

namespace ink_quant {
constexpr int QK8_0 = 32, QK_K = 256;

struct block_q4_K { half d, dmin; uchar scales[12], qs[128]; };
struct block_q5_K { half d, dmin; uchar scales[12], qh[32], qs[128]; };
struct block_q6_K { uchar ql[128], qh[64]; int8_t scales[16]; half d; };
struct block_q8_0 { half d; int8_t qs[32]; };
struct block_q5_0 { half d; uchar qh[4], qs[16]; };
static_assert(sizeof(block_q4_K) == 144 && sizeof(block_q6_K) == 210);
static_assert(sizeof(block_q5_K) == 176 && offsetof(block_q5_K, scales) == 4
              && offsetof(block_q5_K, qh) == 16 && offsetof(block_q5_K, qs) == 48);
static_assert(sizeof(block_q8_0) == 34 && sizeof(block_q5_0) == 22);
} // namespace ink_quant

// Mirrors abi.rs Seg: 20 32-bit fields (in2_off/norm_off/ss_* are packed for other dispatches)
struct alignas(4) Seg {
    uint w_lo, w_hi, row_bytes, wtype;
    uint nrows, K, tg_start, in_off;
    int in2_off, norm_off, ss_off, ss_n;
    uint out_off, epi; int res_off; uint cs_off;
    uint convw_off, weight_src, pad1, pad2;
};
static_assert(sizeof(Seg) == 80 && offsetof(Seg, weight_src) == 68);

// Mirrors abi.rs MvArgs. seg_starts holds every segment's tg_start as 12 u16 (two per word), so a
// workgroup finds its segment in one constant line instead of one line per segment (lever 8 item
// 7, DECODE_ITEMS.md); entry 0 is 0 when the table is valid. These six words held the dropped
// fused top-k's eps/post/ctr/bias_off/sel_off/wscale, which no kernel read.
struct alignas(4) MvArgs {
    uint nseg; uint seg_starts[6]; uint tstride;
    Seg seg[12];
};
static_assert(sizeof(MvArgs) == 992);

struct FfnRouterArgs {
    Seg router;
    uint ss_off, norm_w, expert_x_off;
};
static_assert(sizeof(FfnRouterArgs) == 92);

struct MvQ8Args {
    MvArgs mv;
    uint tokens;
};
static_assert(sizeof(MvQ8Args) == 996);

// Mirrors abi.rs. Routing and expert projections share the scalar layout.
struct MoeArgs {
    uint logits_off, bias_off, sel_off, x_off;
    int norm_off, ss_off, ss_n; float eps;
    uint gu_lo, gu_hi, gu_expert_bytes, gu_row_bytes;
    uint act_off; float wscale, beta, lbeta;
    uint dn_lo, dn_hi, dn_expert_bytes, dn_row_bytes;
    uint dn_type, out_off; int res_off; uint cs_off;
    uint convw_off, pad0, pad1, pad2;
};
static_assert(sizeof(MoeArgs) == 112);

// A is a contiguous slice of the activation arena, measured in f32 elements. Chronological
// token zero is at arena_base; later tokens occupy progressively lower addresses.
struct MoeBatchArgs {
    MoeArgs moe;
    uint arena_base, arena_stride, token_count, sum_off;

    __device__ __forceinline__ float *arena(float *A, uint token) const {
        return A + (arena_base - token * arena_stride);
    }
};
static_assert(sizeof(MoeBatchArgs) == 128);

struct HotWeights {
    uint gu_lo, gu_hi, dn_lo, dn_hi, mask0, mask1, mask2, mask3;

    __device__ __forceinline__ const uchar *expert(const uchar *fallback, uint id, uint stride,
                                                   uint lo, uint hi) const {
        const ulong lower = (ulong(mask1) << 32) | mask0;
        const ulong upper = (ulong(mask3) << 32) | mask2;
        const ulong mask = id < 64 ? lower : upper;
        const ulong bit = ulong(1) << (id & 63);
        if (!(mask & bit)) return fallback;
        const uint rank = __popcll(mask & (bit - 1)) + (id < 64 ? 0 : __popcll(lower));
        return reinterpret_cast<const uchar *>((ulong(hi) << 32) | lo) + ulong(rank) * stride;
    }
};

template <typename T> struct HotArgs { HotWeights hot; T moe; };
static_assert(sizeof(HotWeights) == 32);
static_assert(sizeof(HotArgs<MoeArgs>) == 144 && sizeof(HotArgs<MoeBatchArgs>) == 160);

struct alignas(16) ArgPack { uchar bytes[1024]; };

#ifdef INK_PREFILL_GRAPH
#define INK_PACK_PARAM [[maybe_unused]] const ArgPack *graph_args
#define packed_args (*graph_args)
#else
#define INK_PACK_PARAM [[maybe_unused]] ArgPack packed_args
#endif
#define INK_KERNEL(name) extern "C" __global__ void name( \
    [[maybe_unused]] const uchar *W, [[maybe_unused]] const uchar *PB, \
    [[maybe_unused]] float *A, [[maybe_unused]] half *KV, [[maybe_unused]] float *CS, \
    [[maybe_unused]] int *toks, INK_PACK_PARAM)

// Host layouts contain only 32-bit scalars and arrays of them.
template <class T>
__device__ __forceinline__ T arg(const ArgPack &pack, uint index = 0) {
    static_assert(sizeof(T) <= sizeof(ArgPack));
    T value;
    ink_memcpy(&value, pack.bytes + sizeof(T) * index, sizeof(T));
    return value;
}

template <class To, class From>
__device__ __forceinline__ To as_type(From value) {
    static_assert(sizeof(To) == sizeof(From));
#if defined(__HIPCC__) && !defined(__CUDACC__)
    return __builtin_bit_cast(To, value);
#else
    To out;
    ink_memcpy(&out, &value, sizeof(To));
    return out;
#endif
}

__device__ inline float bf16f(ushort value) { return __uint_as_float(uint(value) << 16); }
__device__ inline float sigm(float value) { return 1.0f / (1.0f + expf(-value)); }
__device__ inline float dot(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

template <class T>
__device__ inline T clamp(T value, T lo, T hi) { return min(max(value, lo), hi); }

template <class T>
__device__ __forceinline__ T simd_shuffle(T value, int lane) { return ink_shfl32(value, lane); }
template <class T>
__device__ __forceinline__ T simd_shuffle_xor(T value, int lane) { return ink_shfl_xor32(value, lane); }
template <class T>
__device__ __forceinline__ T simd_sum(T value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) value += simd_shuffle_xor(value, offset);
    return value;
}
template <class T>
__device__ __forceinline__ T simd_max(T value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) value = max(value, simd_shuffle_xor(value, offset));
    return value;
}
template <class T>
__device__ __forceinline__ T simd_min(T value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) value = min(value, simd_shuffle_xor(value, offset));
    return value;
}

__device__ inline float tg_sum(float value, float *shared, uint wave, uint lane, uint waves) {
    value = simd_sum(value);
    __syncthreads();
    if (lane == 0) shared[wave] = value;
    __syncthreads();
    return simd_sum(lane < waves ? shared[lane] : 0.0f);
}
__device__ inline float tg_max(float value, float *shared, uint wave, uint lane, uint waves) {
    value = simd_max(value);
    __syncthreads();
    if (lane == 0) shared[wave] = value;
    __syncthreads();
    return simd_max(lane < waves ? shared[lane] : -INFINITY);
}

#if defined(__CUDACC__)
// XOR shuffle within 8-lane groups. FullWarp: all 32 lanes are known to be active, so the full mask
// gives the same values; a computed mask makes ptxas route every shuffle of the kernel, its other
// reductions included, through a call (seen in the B1 mixes, lever 8 item 5).
template <bool FullWarp, typename T>
__device__ __forceinline__ T sub8_xor(T val, int lane_mask) {
    if constexpr (FullWarp) {
        return __shfl_xor_sync(0xffffffffu, val, lane_mask, 8);
    } else {
        return ink_subwarp_xor<8>(val, lane_mask);
    }
}

// Quantize 4 floats per thread across an 8-thread subwarp (32 elements per group).
template <bool NeedSum = false, bool FullWarp = false>
__device__ __forceinline__ void quantize_x_subwarp(
    const float4 v, uint32_t &out_packed, float &out_d, float &out_sum
) {
    uint32_t bad = !(isfinite(v.x) && isfinite(v.y) && isfinite(v.z) && isfinite(v.w));
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    float sum = NeedSum ? ((v.x + v.y) + (v.z + v.w)) : 0.0f;
    #pragma unroll
    for (int offset = 4; offset != 0; offset >>= 1) {
        amax = fmaxf(amax, sub8_xor<FullWarp>(amax, offset));
        bad |= sub8_xor<FullWarp>(bad, offset);
        if constexpr (NeedSum) sum += sub8_xor<FullWarp>(sum, offset);
    }
    out_d = bad ? __int_as_float(0x7fc00000) : (amax * (1.0f / 127.0f));
    out_sum = sum;
    out_packed = 0u;
    if (!bad && amax > 0.0f) {
        const float inv = 127.0f / amax;
        const bool normal_inv = isfinite(inv);
        auto q_byte = [&](float val) -> uint32_t {
            const float scaled = normal_inv ? (val * inv) : ((val / amax) * 127.0f);
            const int q = min(127, max(-127, __float2int_rn(scaled)));
            return uint32_t(uint8_t(int8_t(q)));
        };
        out_packed = q_byte(v.x) | (q_byte(v.y) << 8) | (q_byte(v.z) << 16) | (q_byte(v.w) << 24);
    }
}

// k_quant_x_q8_b1 for one 32-value group per 8 lanes (lane `part` holds values 4 part..4 part + 3
// of group g): the same quantize_x_subwarp and the same stores, so a producer that holds the
// values can write the dp4a matvecs' pre-quantized input itself (lever 8 item 5, DECODE_ITEMS.md).
template <bool FullWarp = false>
__device__ __forceinline__ void store_preq_group(float *A, uint dst, uint nb, uint g, uint part,
                                                 float4 v) {
    uint32_t packed;
    float d, sum;
    quantize_x_subwarp<true, FullWarp>(v, packed, d, sum);
    uint32_t *pq = reinterpret_cast<uint32_t *>(A + dst);
    float *pd = reinterpret_cast<float *>(pq + nb * 8u);
    float *ps = pd + nb;
    pq[g * 8u + part] = packed;
    if (part == 0u) {
        pd[g] = d;
        ps[g] = sum;
    }
}

// The B1 mixes' pre-quantized outputs (MixJob.q8_out): bit q set writes output q (thread tid holds
// its values 4 tid..4 tid + 3) at (q8 & ~63) + q * E / 32 * 10. All 576 threads call it; one
// copy of the quantize code (a loop, not unrolled per output) keeps the kernels small.
__device__ __forceinline__ void store_preq_outputs(float *A, uint q8, uint n_out, uint tid, float4 v0,
                                                   float4 v1, float4 v2, float4 v3) {
    #pragma unroll 1
    for (uint q = 0; q < n_out; q++) {
        if (!((q8 >> q) & 1u)) continue;
        const float4 v = q == 0u ? v0 : q == 1u ? v1 : q == 2u ? v2 : v3;
        store_preq_group<true>(A, (q8 & ~63u) + q * (uint(E) / 32u * 10u), uint(E) / 32u, tid >> 3,
                               tid & 7u, v);
    }
}
#endif
