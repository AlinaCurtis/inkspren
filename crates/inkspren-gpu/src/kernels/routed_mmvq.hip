#include "decode_common.h"
#include "routed_mmvq.h"
#include "lowbit_quant.h"
#include "routed_down_q8_layout.h"
#include "routed_q8.h"
#include "routed_codebooks_packed.h"

namespace {
using namespace ink_mmvq;
constexpr uint32_t waves = 4;

struct Q8_1 {
    uint32_t ds;
    uint32_t q[8];
};
static_assert(sizeof(Q8_1) == 36);

__device__ __forceinline__ float q8_d(const Q8_1 &q) {
    return __half2float(__ushort_as_half(uint16_t(q.ds)));
}

__device__ __forceinline__ float invalid() { return __int_as_float(0x7fc00000); }

#if defined(__HIP_DEVICE_COMPILE__)
#define INK_GLOBAL_ADDR(T) const T __attribute__((address_space(1))) *
template <typename T>
__device__ __forceinline__ INK_GLOBAL_ADDR(T) as_global_ptr(uint64_t addr) {
    return reinterpret_cast<INK_GLOBAL_ADDR(T)>(addr);
}
template <typename T>
__device__ __forceinline__ INK_GLOBAL_ADDR(T) as_global_ptr(const T *ptr) {
    return reinterpret_cast<INK_GLOBAL_ADDR(T)>(reinterpret_cast<uintptr_t>(ptr));
}
#else
#define INK_GLOBAL_ADDR(T) const T *
template <typename T>
__device__ __forceinline__ const T *as_global_ptr(uint64_t addr) {
    return reinterpret_cast<const T *>(addr);
}
template <typename T>
__device__ __forceinline__ const T *as_global_ptr(const T *ptr) {
    return ptr;
}
#endif

__device__ __forceinline__ uint2 load_q8_pair(const Q8_1 *__restrict__ qx, uint32_t idx, uint32_t part) {
#if defined(__CUDACC__)
    return make_uint2(qx[idx].q[2 * part], qx[idx].q[2 * part + 1]);
#else
    uint2 v;
    ink_memcpy(&v, &qx[idx].q[2 * part], sizeof(v));
    return v;
#endif
}

#if defined(__CUDACC__)
// GU owns an octet per lane; down owns a K32 group per lane. Down's
// nine word planes let adjacent CUDA lanes load adjacent dp4a operands.
struct DownQ8Planes {
    static constexpr uint32_t groups = hidden / 32;
    uint32_t ds[groups];
    uint32_t q[8][groups];
};
static_assert(sizeof(DownQ8Planes) == DownQ8Planes::groups * sizeof(Q8_1));

__device__ __forceinline__ Q8_1 load_down_group(const DownQ8Planes &x, uint32_t group) {
    Q8_1 q;
    q.ds = x.ds[group];
    #pragma unroll
    for (uint32_t i = 0; i < 8; ++i) q.q[i] = x.q[i][group];
    return q;
}

// Each eight-lane subgroup publishes one K32 group.
template <uint32_t Width, bool Down = false>
#else
template <uint32_t Width>
#endif
__device__ __forceinline__ void quantize(const float *x, Q8_1 *out) {
    const uint32_t part = threadIdx.x % 8;
    const uint32_t group = blockIdx.x * 16 + threadIdx.x / 8;
    if (group >= Width / 32) return;
    float values[4];
    ink_memcpy(values, x + group * 32 + 4 * part, sizeof(values));
    float high = 0.0f;
    uint32_t bad = 0;
    for (float v : values) {
        high = fmaxf(high, fabsf(v));
        bad |= !isfinite(v);
    }
    for (uint32_t step = 4; step != 0; step /= 2) {
        high = fmaxf(high, ink_subwarp_xor<8>(high, int(step)));
        bad |= ink_subwarp_xor<8>(bad, int(step));
    }
    const float d = bad ? invalid() : high / 127.0f;
    uint32_t word = 0;
    int sum = 0;
    if (!bad && high != 0.0f) {
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            const int q = q8_round(d > 0.0f ? values[i] / d : (values[i] / high) * 127.0f);
            word = insert_byte(word, q, i);
            sum += q;
        }
    }
    for (uint32_t step = 4; step != 0; step /= 2) sum += ink_subwarp_xor<8>(sum, int(step));
#if defined(__CUDACC__)
    if constexpr (Down) reinterpret_cast<DownQ8Planes *>(out)->q[part][group] = word;
    else
#endif
        out[group].q[part] = word;
    if (part == 0) {
        const auto ds = uint32_t(__half_as_ushort(__float2half_rn(d)))
                      | (uint32_t(__half_as_ushort(__float2half_rn(d * float(sum)))) << 16);
#if defined(__CUDACC__)
        if constexpr (Down) reinterpret_cast<DownQ8Planes *>(out)->ds[group] = ds;
        else
#endif
            out[group].ds = ds;
    }
}

__device__ __forceinline__ int dot4(uint32_t a, uint32_t b, int sum = 0) {
    return ink_dot4_s8(a, b, sum);
}

template <Format F>
struct CodebookLds;

template <>
struct CodebookLds<Format::iq2_xxs> {
    alignas(16) uint64_t lut[256];
    __device__ __forceinline__ void load(uint32_t tid) {
        const uint4 *src = reinterpret_cast<const uint4 *>(grid_iq2_xxs);
        uint4 *dst = reinterpret_cast<uint4 *>(lut);
        dst[tid] = src[tid];
        __syncthreads();
    }
    __device__ __forceinline__ uint64_t lookup(uint32_t code) const {
        return lut[code];
    }
};

template <>
struct CodebookLds<Format::iq2_xs> {
    alignas(16) uint64_t lut[512];
    __device__ __forceinline__ void load(uint32_t tid) {
        const uint4 *src = reinterpret_cast<const uint4 *>(grid_iq2_xs);
        uint4 *dst = reinterpret_cast<uint4 *>(lut);
        dst[tid] = src[tid];
        dst[tid + 128u] = src[tid + 128u];
        __syncthreads();
    }
    __device__ __forceinline__ uint64_t lookup(uint32_t code) const {
        return lut[code];
    }
};

template <>
struct CodebookLds<Format::iq1_s> {
    alignas(16) uint16_t lut[2048];
    __device__ __forceinline__ void load(uint32_t tid) {
        const uint4 *src = reinterpret_cast<const uint4 *>(grid_iq1_s);
        uint4 *dst = reinterpret_cast<uint4 *>(lut);
        dst[tid] = src[tid];
        dst[tid + 128u] = src[tid + 128u];
        __syncthreads();
    }
    __device__ __forceinline__ const uint16_t *table() const {
        return lut;
    }
};

template <>
struct CodebookLds<Format::iq3_xxs> {
    uint32_t lut[256];
    __device__ __forceinline__ void load(uint32_t tid) {
        lut[tid] = grid_iq3_xxs[tid];
        lut[tid + 128u] = grid_iq3_xxs[tid + 128u];
        __syncthreads();
    }
    __device__ __forceinline__ uint64_t lookup(uint32_t code) const {
        return uint64_t(lut[code >> 8]) << 32 | lut[code & 255u];
    }
};

template <>
struct CodebookLds<Format::iq2_s> {
    uint64_t lut[1024];
    __device__ __forceinline__ void load(uint32_t tid) {
        const uint4 *src = reinterpret_cast<const uint4 *>(grid_iq2_s);
        uint4 *dst = reinterpret_cast<uint4 *>(lut);
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            dst[i * 128u + tid] = src[i * 128u + tid];
        }
        __syncthreads();
    }
    __device__ __forceinline__ uint64_t lookup(uint32_t code) const {
        return lut[code];
    }
};

#if defined(__CUDACC__)
// The previous CUDA decode gate_up, kept as k_mmvq_gu_<format>_ref: the bit-exactness reference
// for gate_up below (test gate_up_matches_reference) and an A/B switch (INK_MMVQ_GU_REF=1).
template <Format F>
__device__ __forceinline__ void gate_up_ref(
    const uint8_t *__restrict__ stack, const ExpertAddress *__restrict__ addresses,
    const float *__restrict__ scales, const float *__restrict__ routes,
    const Q8_1 *__restrict__ q, float *__restrict__ act,
    float beta, float lbeta, float inv_beta, float inv_lbeta) {
    __shared__ CodebookLds<F> cb;
    cb.load(threadIdx.x);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t part = lane & 3u;
    const uint32_t row_base = (blockIdx.x * waves + (threadIdx.x >> 5)) * 4u;
    const uint32_t slot = blockIdx.y;
    const float id = routes[slot];
    const auto base = valid_route(id)
        ? (addresses
            ? as_global_ptr<uint8_t>(addresses[uint32_t(id)].gu)
            : as_global_ptr<uint8_t>(stack + uint32_t(id) * expert_bytes<F>))
        : nullptr;
    if (!base) {
        if (lane == 0u) {
            const float inv = invalid();
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) act[slot * hidden + row_base + r] = inv;
        }
        return;
    }
    const float s = scales ? scales[uint32_t(id)] : 1.0f;
    #pragma unroll 1
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t r0 = row_base + pass * 2u;
        const auto gate0 = base + r0 * row_bytes<F>;
        const auto up0 = gate0 + hidden * row_bytes<F>;
        float g[2] = {0.0f, 0.0f}, u[2] = {0.0f, 0.0f};
        #pragma unroll 1
        for (uint32_t b = 0; b < width / block_cols; ++b) {
            const uint32_t g_idx = b * 8 + (lane >> 2);
            const uint2 q01 = load_q8_pair(q, g_idx, part);
            const float dq = q8_d(q[g_idx]);
            #pragma unroll
            for (uint32_t rr = 0u; rr < 2u; ++rr) {
                const auto gb = gate0 + rr * row_bytes<F> + b * block_bytes<F>;
                const auto ub = up0 + rr * row_bytes<F> + b * block_bytes<F>;
                if constexpr (F == Format::iq1_s) {
                    const float gd = __half2float(__ushort_as_half(uint16_t(le16(gb))));
                    const float ud = __half2float(__ushort_as_half(uint16_t(le16(ub))));
                    const auto gc = ink_quant::iq1_s_octet(gb, lane, gd, cb.table());
                    const auto uc = ink_quant::iq1_s_octet(ub, lane, ud, cb.table());
                    int gs = dot4(ink_quant::iq1_s_word(gc, 1), q01.y,
                                  dot4(ink_quant::iq1_s_word(gc, 0), q01.x));
                    int us = dot4(ink_quant::iq1_s_word(uc, 1), q01.y,
                                  dot4(ink_quant::iq1_s_word(uc, 0), q01.x));
                    gs += ink_subwarp_xor<4>(gs, 1);
                    us += ink_subwarp_xor<4>(us, 1);
                    const int go = ink_subwarp_xor<4>(gs, 2);
                    const int uo = ink_subwarp_xor<4>(us, 2);
                    if (part == 0) {
                        g[rr] += (gc.scale * dq) * float(gs + go);
                        u[rr] += (uc.scale * dq) * float(us + uo);
                    }
                } else {
                    const auto gc = unpack<F>(gb, lane);
                    const auto uc = unpack<F>(ub, lane);
                    const uint64_t gp = cb.lookup(gc.grid);
                    const uint64_t upk = cb.lookup(uc.grid);
                    const uint32_t gw0 = signed_codebook_word(uint32_t(gp), gc.signs);
                    const uint32_t gw1 = signed_codebook_word(uint32_t(gp >> 32), gc.signs >> 4);
                    const uint32_t uw0 = signed_codebook_word(uint32_t(upk), uc.signs);
                    const uint32_t uw1 = signed_codebook_word(uint32_t(upk >> 32), uc.signs >> 4);
                    const int gls = int(gc.twice_scale >> 1);
                    const int uls = int(uc.twice_scale >> 1);
                    int gls1 = 0, uls1 = 0;
                    if constexpr (F != Format::iq2_xxs && F != Format::iq3_xxs) {
                        gls1 = ink_subwarp_xor<4>(gls, 2);
                        uls1 = ink_subwarp_xor<4>(uls, 2);
                    }
                    int gs = dot4(gw1, q01.y, dot4(gw0, q01.x));
                    int us = dot4(uw1, q01.y, dot4(uw0, q01.x));
                    gs += ink_subwarp_xor<4>(gs, 1);
                    us += ink_subwarp_xor<4>(us, 1);
                    const int go = ink_subwarp_xor<4>(gs, 2);
                    const int uo = ink_subwarp_xor<4>(us, 2);
                    if (part == 0) {
                        const float gd = __half2float(__ushort_as_half(uint16_t(le16(gb))));
                        const float ud = __half2float(__ushort_as_half(uint16_t(le16(ub))));
                        int ga, ua;
                        if constexpr (F == Format::iq2_xxs) {
                            ga = (gs + go) * (2 * gls + 1) / 8;
                            ua = (us + uo) * (2 * uls + 1) / 8;
                        } else if constexpr (F == Format::iq3_xxs) {
                            const int gcomb = gs + go;
                            const int ucomb = us + uo;
                            ga = (gls * gcomb + gcomb / 2) / 2;
                            ua = (uls * ucomb + ucomb / 2) / 2;
                        } else {
                            ga = (gs * gls + go * gls1 + (gs + go) / 2) / 4;
                            ua = (us * uls + uo * uls1 + (us + uo) / 2) / 4;
                        }
                        g[rr] += (gd * dq) * float(ga);
                        u[rr] += (ud * dq) * float(ua);
                    }
                }
            }
        }
        #pragma unroll
        for (uint32_t rr = 0u; rr < 2u; ++rr) {
            const float gr = simd_sum(g[rr]);
            const float ur = simd_sum(u[rr]);
            if (lane == 0u) {
                float value = invalid();
                const float gs_v = gr * s, us_v = ur * s;
                if (isfinite(gs_v) && isfinite(us_v)) {
                    const float sigmoid = 1.0f / (1.0f + expf(-gs_v));
                    value = (beta * tanhf(gs_v * inv_beta) * sigmoid) * (lbeta * tanhf(us_v * inv_lbeta));
                }
                act[slot * hidden + r0 + rr] = value;
            }
        }
    }
}
// Decode gate_up codebooks (CUDA). Every IQ2 grid byte is 0x08, 0x19 or 0x2b, so an entry is
// eight levels in {0, 1, 2}, stored in 16 bits (grid_*_p16, 512 B to 2 KB per table instead of
// 2 to 8 KB). A __byte_perm selector nibble (level | sign << 2) picks the signed byte from
// {+8, +25, +43, 0, -8, -25, -43, 0}, so one PRMT yields four signed weights, bit-identical to
// signed_codebook_word. Tables are copied from global memory with 16-byte loads: the old
// prologue read __constant__ with a different address on each lane, which serializes.
__device__ __forceinline__ uint32_t sign_nibbles(uint32_t s8) {
    // Sign bit i -> bit 4i + 2. Each multiply adds non-overlapping shifted copies.
    uint32_t t = (s8 * 0x1001u) & 0x000F000Fu;  // bits 0-3 stay, 4-7 -> 16-19
    t = (t * 0x41u) & 0x03030303u;              // -> 0,1 | 8,9 | 16,17 | 24,25
    return (t * 0x24u) & 0x44444444u;           // even -> +2, odd -> +5
}

// 2-bit levels in the low 16 bits of x -> one level per nibble (bits 0-1 of each nibble).
__device__ __forceinline__ uint32_t spread_levels(uint32_t x) {
    x = __byte_perm(x, 0u, 0x4140u);            // bytes b0, 0, b1, 0
    x = (x | (x << 4)) & 0x0F0F0F0Fu;
    return (x | (x << 2)) & 0x33333333u;
}

__device__ __forceinline__ uint2 perm_words(uint32_t table, uint32_t table_hi, uint32_t sel) {
    return make_uint2(__byte_perm(table, table_hi, sel), __byte_perm(table, table_hi, sel >> 16));
}

template <Format F>
struct GuCodebook {  // IQ2_XXS, IQ2_XS, IQ2_S
    static constexpr uint32_t n = F == Format::iq2_xxs ? 256u : F == Format::iq2_xs ? 512u : 1024u;
    alignas(16) uint16_t lut[n];
    __device__ __forceinline__ void load(uint32_t tid) {
        const uint16_t *grid = F == Format::iq2_xxs ? grid_iq2_xxs_p16
                             : F == Format::iq2_xs ? grid_iq2_xs_p16 : grid_iq2_s_p16;
        const uint4 *src = reinterpret_cast<const uint4 *>(grid);
        uint4 *dst = reinterpret_cast<uint4 *>(lut);
        #pragma unroll
        for (uint32_t i = tid; i < n / 8u; i += 128u) dst[i] = src[i];
        __syncthreads();
    }
    // Two dp4a words: weights 0-3 and 4-7, signed by bits 0-7 of signs.
    __device__ __forceinline__ uint2 words(uint32_t grid, uint32_t signs) const {
        return perm_words(0x002b1908u, 0x00d5e7f8u, spread_levels(lut[grid]) | sign_nibbles(signs));
    }
};

template <>
struct GuCodebook<Format::iq3_xxs> {
    CodebookLds<Format::iq3_xxs> lds;
    __device__ __forceinline__ void load(uint32_t tid) { lds.load(tid); }
    __device__ __forceinline__ uint2 words(uint32_t grid, uint32_t signs) const {
        const uint64_t p = lds.lookup(grid);
        return make_uint2(signed_codebook_word(uint32_t(p), signs),
                          signed_codebook_word(uint32_t(p >> 32), signs >> 4));
    }
};

template <>
struct GuCodebook<Format::iq1_s> {
    alignas(16) uint16_t lut[2048];
    __device__ __forceinline__ void load(uint32_t tid) {
        const uint4 *src = reinterpret_cast<const uint4 *>(grid_iq1_s_g);
        uint4 *dst = reinterpret_cast<uint4 *>(lut);
        dst[tid] = src[tid];
        dst[tid + 128u] = src[tid + 128u];
        __syncthreads();
    }
    // The weights (l - 1) * 8 + delta8 (l in {0, 1, 2}, delta8 = +-1) from one PRMT per word
    // against {-7, 1, 9} or {-9, -1, 7}; the same bytes as ink_quant::iq1_s_word.
    __device__ __forceinline__ static uint2 words(const ink_quant::Iq1Octet &o) {
        return perm_words(o.delta8 > 0 ? 0x000901f9u : 0x0007fff7u, 0u, spread_levels(o.grid));
    }
};

// Each warp owns 4 rows (gate and up). Per 256-column block it first issues every weight load of
// all 4 rows, then does the dot products, so a block costs one DRAM round trip instead of one
// per row: the old loop waited on each row's loads after the previous row's shuffles, and
// stalled on long scoreboard ~50 % of the time. Lane mapping, integer sums and the per-row
// float accumulation order are those of gate_up_ref, so the results are bit-identical.
template <Format F>
__device__ __forceinline__ void gate_up(
    const uint8_t *__restrict__ stack, const ExpertAddress *__restrict__ addresses,
    const float *__restrict__ scales, const float *__restrict__ routes,
    const Q8_1 *__restrict__ q, float *__restrict__ act,
    float beta, float lbeta, float inv_beta, float inv_lbeta) {
    constexpr uint32_t R = 4u;
    __shared__ GuCodebook<F> cb;
    cb.load(threadIdx.x);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t part = lane & 3u;
    const uint32_t r0 = (blockIdx.x * waves + (threadIdx.x >> 5)) * R;
    const uint32_t slot = blockIdx.y;
    const float id = routes[slot];
    const auto base = valid_route(id)
        ? (addresses
            ? as_global_ptr<uint8_t>(addresses[uint32_t(id)].gu)
            : as_global_ptr<uint8_t>(stack + uint32_t(id) * expert_bytes<F>))
        : nullptr;
    if (!base) {
        if (lane == 0u) {
            const float inv = invalid();
            #pragma unroll
            for (uint32_t r = 0u; r < R; ++r) act[slot * hidden + r0 + r] = inv;
        }
        return;
    }
    const float s = scales ? scales[uint32_t(id)] : 1.0f;
    const auto gate0 = base + r0 * row_bytes<F>;
    const auto up0 = gate0 + hidden * row_bytes<F>;
    float g[R], u[R];
    #pragma unroll
    for (uint32_t rr = 0u; rr < R; ++rr) g[rr] = u[rr] = 0.0f;
    #pragma unroll 1
    for (uint32_t b = 0; b < width / block_cols; ++b) {
        const uint32_t g_idx = b * 8 + (lane >> 2);
        const uint2 q01 = load_q8_pair(q, g_idx, part);
        const float dq = q8_d(q[g_idx]);
        float gd[R], ud[R];
        if constexpr (F == Format::iq1_s) {
            ink_quant::Iq1Octet gc[R], uc[R];
            #pragma unroll
            for (uint32_t rr = 0u; rr < R; ++rr) {
                const auto gb = gate0 + rr * row_bytes<F> + b * block_bytes<F>;
                const auto ub = up0 + rr * row_bytes<F> + b * block_bytes<F>;
                gd[rr] = __half2float(__ushort_as_half(uint16_t(le16(gb))));
                ud[rr] = __half2float(__ushort_as_half(uint16_t(le16(ub))));
                gc[rr] = ink_quant::iq1_s_octet(gb, lane, gd[rr], cb.lut);
                uc[rr] = ink_quant::iq1_s_octet(ub, lane, ud[rr], cb.lut);
            }
            #pragma unroll
            for (uint32_t rr = 0u; rr < R; ++rr) {
                const uint2 gw = GuCodebook<F>::words(gc[rr]);
                const uint2 uw = GuCodebook<F>::words(uc[rr]);
                int gs = dot4(gw.y, q01.y, dot4(gw.x, q01.x));
                int us = dot4(uw.y, q01.y, dot4(uw.x, q01.x));
                gs += ink_subwarp_xor<4>(gs, 1);
                us += ink_subwarp_xor<4>(us, 1);
                const int go = ink_subwarp_xor<4>(gs, 2);
                const int uo = ink_subwarp_xor<4>(us, 2);
                if (part == 0) {
                    g[rr] += (gc[rr].scale * dq) * float(gs + go);
                    u[rr] += (uc[rr].scale * dq) * float(us + uo);
                }
            }
        } else {
            Octet gc[R], uc[R];
            #pragma unroll
            for (uint32_t rr = 0u; rr < R; ++rr) {
                const auto gb = gate0 + rr * row_bytes<F> + b * block_bytes<F>;
                const auto ub = up0 + rr * row_bytes<F> + b * block_bytes<F>;
                gd[rr] = __half2float(__ushort_as_half(uint16_t(le16(gb))));
                ud[rr] = __half2float(__ushort_as_half(uint16_t(le16(ub))));
                gc[rr] = unpack<F>(gb, lane);
                uc[rr] = unpack<F>(ub, lane);
            }
            #pragma unroll
            for (uint32_t rr = 0u; rr < R; ++rr) {
                const uint2 gw = cb.words(gc[rr].grid, gc[rr].signs);
                const uint2 uw = cb.words(uc[rr].grid, uc[rr].signs);
                const int gls = int(gc[rr].twice_scale >> 1);
                const int uls = int(uc[rr].twice_scale >> 1);
                int gls1 = 0, uls1 = 0;
                if constexpr (F != Format::iq2_xxs && F != Format::iq3_xxs) {
                    gls1 = ink_subwarp_xor<4>(gls, 2);
                    uls1 = ink_subwarp_xor<4>(uls, 2);
                }
                int gs = dot4(gw.y, q01.y, dot4(gw.x, q01.x));
                int us = dot4(uw.y, q01.y, dot4(uw.x, q01.x));
                gs += ink_subwarp_xor<4>(gs, 1);
                us += ink_subwarp_xor<4>(us, 1);
                const int go = ink_subwarp_xor<4>(gs, 2);
                const int uo = ink_subwarp_xor<4>(us, 2);
                if (part == 0) {
                    int ga, ua;
                    if constexpr (F == Format::iq2_xxs) {
                        ga = (gs + go) * (2 * gls + 1) / 8;
                        ua = (us + uo) * (2 * uls + 1) / 8;
                    } else if constexpr (F == Format::iq3_xxs) {
                        const int gcomb = gs + go;
                        const int ucomb = us + uo;
                        ga = (gls * gcomb + gcomb / 2) / 2;
                        ua = (uls * ucomb + ucomb / 2) / 2;
                    } else {
                        ga = (gs * gls + go * gls1 + (gs + go) / 2) / 4;
                        ua = (us * uls + uo * uls1 + (us + uo) / 2) / 4;
                    }
                    g[rr] += (gd[rr] * dq) * float(ga);
                    u[rr] += (ud[rr] * dq) * float(ua);
                }
            }
        }
    }
    #pragma unroll
    for (uint32_t rr = 0u; rr < R; ++rr) {
        const float gr = simd_sum(g[rr]);
        const float ur = simd_sum(u[rr]);
        if (lane == 0u) {
            float value = invalid();
            const float gs_v = gr * s, us_v = ur * s;
            if (isfinite(gs_v) && isfinite(us_v)) {
                const float sigmoid = 1.0f / (1.0f + expf(-gs_v));
                value = (beta * tanhf(gs_v * inv_beta) * sigmoid) * (lbeta * tanhf(us_v * inv_lbeta));
            }
            act[slot * hidden + r0 + rr] = value;
        }
    }
}

// Gate+up v2 (2026-12-05). Each lane owns whole 32-weight groups: lane = 8 * row + group of the
// 256-column block, so a group's integer dot product is summed inside one lane and the block loop
// has no shuffles (gate_up spends 2-3 per row and block). A lane's float accumulation is the one
// the part-0 lane of gate_up does for the same group, in the same block order, and the final
// xor 4, 2, 1 reduction over a row's eight lanes is the tree simd_sum builds over lanes 0, 4, ..,
// 28 (its offsets 16, 8, 4; offsets 2 and 1 only add +0.0). Integer sums are exact, so the results
// are bit-identical. RL rows per lane (4 * RL per warp). Measured 2026-12-05 (DECODE_SHORTCTX.md
// section 14): RL = 1 is the fastest; RL = 2, and loading the next block's weights before the
// current block's math, were slower or no faster, and were dropped.

// The activation's 72 groups in shared memory: each group's eight words as two 16-byte halves,
// swapped for groups with bit 2 set, so the eight groups a quarter-warp reads hit distinct banks.
struct GuQ8Smem {
    static constexpr uint32_t groups = width / 32u;
    uint4 w[groups][2];
    uint32_t ds[groups];
    __device__ __forceinline__ void load(const Q8_1 *__restrict__ q, uint32_t tid) {
        const uint32_t *src = reinterpret_cast<const uint32_t *>(q);
        uint32_t *words = reinterpret_cast<uint32_t *>(w);
        for (uint32_t i = tid; i < groups * 9u; i += 128u) {
            const uint32_t g = i / 9u, k = i - g * 9u;
            const uint32_t v = src[i];
            if (k == 0u) {
                ds[g] = v;
            } else {
                const uint32_t c = k - 1u;
                words[g * 8u + (((c >> 2) ^ (g >> 2)) & 1u) * 4u + (c & 3u)] = v;
            }
        }
    }
    __device__ __forceinline__ void get(uint32_t g, uint32_t (&qw)[8], float &dq) const {
        const uint32_t s = (g >> 2) & 1u;
        const uint4 lo = w[g][s], hi = w[g][s ^ 1u];
        qw[0] = lo.x; qw[1] = lo.y; qw[2] = lo.z; qw[3] = lo.w;
        qw[4] = hi.x; qw[5] = hi.y; qw[6] = hi.z; qw[7] = hi.w;
        dq = __half2float(__ushort_as_half(uint16_t(ds[g])));
    }
};

__device__ __forceinline__ uint32_t ld32(const uint8_t *p) { return *reinterpret_cast<const uint32_t *>(p); }
__device__ __forceinline__ uint32_t ld16(const uint8_t *p) { return *reinterpret_cast<const uint16_t *>(p); }

// Fields at 2-byte aligned addresses are read as aligned words: a 4-byte field at p is the word
// at p & ~3 plus, when p is 2 mod 4, the 16 bits after it; otherwise the second load repeats the
// first word's address. sh (0 or 16) is p's misalignment in bits. Nothing past the field is read.
struct Field4 {
    uint32_t a, b;
    __device__ __forceinline__ void load(const uint8_t *p, uint32_t sh) {
        const uint8_t *w = p - sh / 8u;
        a = ld32(w);
        b = ld16(w + sh / 4u);
    }
    __device__ __forceinline__ uint32_t get(uint32_t sh) const { return __funnelshift_r(a, b, sh); }
};

struct Field8 {
    uint32_t a, b, c;
    __device__ __forceinline__ void load(const uint8_t *p, uint32_t sh) {
        const uint8_t *w = p - sh / 8u;
        a = ld32(w);
        b = ld32(w + 4);
        c = ld16(w + 4 + sh / 4u);
    }
    __device__ __forceinline__ uint2 get(uint32_t sh) const {
        return make_uint2(__funnelshift_r(a, b, sh), __funnelshift_r(b, c, sh));
    }
};

// One 32-weight group's raw bytes; dot() returns what gate_up's part-0 lane multiplies by dq:
// mul (the block scale, or IQ1_S's group scale) and the group's integer sum.
struct GuDot {
    float mul;
    int dot;
};

__device__ __forceinline__ float half_at(uint32_t bits) { return __half2float(__ushort_as_half(uint16_t(bits))); }

template <Format F>
struct GuGroup;

template <>
struct GuGroup<Format::iq2_xxs> {
    Field8 qs;  // four grid indices, then signs and scale
    uint32_t d;
    __device__ __forceinline__ void load(const uint8_t *blk, uint32_t j, uint32_t sh) {
        d = ld16(blk);
        qs.load(blk + 2 + 8 * j, sh);
    }
    __device__ __forceinline__ GuDot dot(const GuCodebook<Format::iq2_xxs> &cb, const uint32_t (&qw)[8],
                                         uint32_t sh) const {
        const uint2 v = qs.get(sh);
        int sum = 0;
        #pragma unroll
        for (uint32_t k = 0; k < 4u; ++k) {
            const uint2 w = cb.words((v.x >> (8 * k)) & 255u, signed_octet_mask((v.y >> (7 * k)) & 127u));
            sum = dot4(w.y, qw[2 * k + 1], dot4(w.x, qw[2 * k], sum));
        }
        const int ls = int(v.y >> 28);
        return {half_at(d), sum * (2 * ls + 1) / 8};
    }
};

template <>
struct GuGroup<Format::iq2_xs> {
    Field8 qs;  // four 16-bit codes: grid index and seven sign bits
    uint32_t d, sc;
    __device__ __forceinline__ void load(const uint8_t *blk, uint32_t j, uint32_t sh) {
        d = ld16(blk);
        qs.load(blk + 2 + 8 * j, sh);
        sc = blk[66 + j];
    }
    __device__ __forceinline__ GuDot dot(const GuCodebook<Format::iq2_xs> &cb, const uint32_t (&qw)[8],
                                         uint32_t sh) const {
        const uint2 v = qs.get(sh);
        int s[2] = {0, 0};
        #pragma unroll
        for (uint32_t k = 0; k < 4u; ++k) {
            const uint32_t code = ((k < 2u ? v.x : v.y) >> (16 * (k & 1u))) & 0xffffu;
            const uint2 w = cb.words(code & 511u, signed_octet_mask(code >> 9));
            s[k / 2] = dot4(w.y, qw[2 * k + 1], dot4(w.x, qw[2 * k], s[k / 2]));
        }
        const int ls0 = int(sc & 15u), ls1 = int(sc >> 4);
        return {half_at(d), (s[0] * ls0 + s[1] * ls1 + (s[0] + s[1]) / 2) / 4};
    }
};

template <>
struct GuGroup<Format::iq2_s> {
    Field4 qs, signs;  // low grid index bytes, sign bytes
    uint32_t d, qh, sc;
    __device__ __forceinline__ void load(const uint8_t *blk, uint32_t j, uint32_t sh) {
        d = ld16(blk);
        qs.load(blk + 2 + 4 * j, sh);
        signs.load(blk + 34 + 4 * j, sh);
        qh = blk[66 + j];
        sc = blk[74 + j];
    }
    __device__ __forceinline__ GuDot dot(const GuCodebook<Format::iq2_s> &cb, const uint32_t (&qw)[8],
                                         uint32_t sh) const {
        const uint32_t lo = qs.get(sh), sg = signs.get(sh);
        int s[2] = {0, 0};
        #pragma unroll
        for (uint32_t k = 0; k < 4u; ++k) {
            const uint32_t grid = ((lo >> (8 * k)) & 255u) | (((qh >> (2 * k)) & 3u) << 8);
            const uint2 w = cb.words(grid, (sg >> (8 * k)) & 255u);
            s[k / 2] = dot4(w.y, qw[2 * k + 1], dot4(w.x, qw[2 * k], s[k / 2]));
        }
        const int ls0 = int(sc & 15u), ls1 = int(sc >> 4);
        return {half_at(d), (s[0] * ls0 + s[1] * ls1 + (s[0] + s[1]) / 2) / 4};
    }
};

template <>
struct GuGroup<Format::iq3_xxs> {
    Field8 qs;    // four 16-bit grid indices
    Field4 meta;  // signs and scale
    uint32_t d;
    __device__ __forceinline__ void load(const uint8_t *blk, uint32_t j, uint32_t sh) {
        d = ld16(blk);
        qs.load(blk + 2 + 8 * j, sh);
        meta.load(blk + 66 + 4 * j, sh);
    }
    __device__ __forceinline__ GuDot dot(const GuCodebook<Format::iq3_xxs> &cb, const uint32_t (&qw)[8],
                                         uint32_t sh) const {
        const uint2 v = qs.get(sh);
        const uint32_t m = meta.get(sh);
        int sum = 0;
        #pragma unroll
        for (uint32_t k = 0; k < 4u; ++k) {
            const uint32_t code = ((k < 2u ? v.x : v.y) >> (16 * (k & 1u))) & 0xffffu;
            const uint2 w = cb.words(code, signed_octet_mask((m >> (7 * k)) & 127u));
            sum = dot4(w.y, qw[2 * k + 1], dot4(w.x, qw[2 * k], sum));
        }
        const int ls = int(m >> 28);
        return {half_at(d), (ls * sum + sum / 2) / 2};
    }
};

template <>
struct GuGroup<Format::iq1_s> {
    Field4 qs;  // low grid index bytes
    uint32_t d, meta;
    __device__ __forceinline__ void load(const uint8_t *blk, uint32_t j, uint32_t sh) {
        d = ld16(blk);
        qs.load(blk + 2 + 4 * j, sh);
        meta = ld16(blk + 34 + 2 * j);
    }
    __device__ __forceinline__ GuDot dot(const GuCodebook<Format::iq1_s> &cb, const uint32_t (&qw)[8],
                                         uint32_t sh) const {
        const uint32_t lo = qs.get(sh);
        const int delta8 = (meta & 0x8000u) ? -1 : 1;
        const float scale = ink_quant::iq1_s_scale(meta, half_at(d));
        int sum = 0;
        #pragma unroll
        for (uint32_t k = 0; k < 4u; ++k) {
            const uint32_t code = ((lo >> (8 * k)) & 255u) | (((meta >> (3 * k)) & 7u) << 8);
            const uint2 w = GuCodebook<Format::iq1_s>::words({cb.lut[code], delta8, scale});
            sum = dot4(w.y, qw[2 * k + 1], dot4(w.x, qw[2 * k], sum));
        }
        return {scale, sum};
    }
};

template <Format F, uint32_t RL>
__device__ __forceinline__ void gate_up_v2(
    const uint8_t *__restrict__ stack, const ExpertAddress *__restrict__ addresses,
    const float *__restrict__ scales, const float *__restrict__ routes,
    const Q8_1 *__restrict__ q, float *__restrict__ act,
    float beta, float lbeta, float inv_beta, float inv_lbeta) {
    constexpr uint32_t M = 2u * RL;  // groups per lane per block: gate and up of RL rows
    constexpr uint32_t blocks = width / block_cols;
    __shared__ GuCodebook<F> cb;
    __shared__ GuQ8Smem qs;
    qs.load(q, threadIdx.x);
    cb.load(threadIdx.x);  // ends with __syncthreads, which also covers qs
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t j = lane & 7u;
    // This lane's rows: r0 + 4 * k, k < RL.
    const uint32_t r0 = (blockIdx.x * waves + (threadIdx.x >> 5)) * (4u * RL) + (lane >> 3);
    const uint32_t slot = blockIdx.y;
    const float id = routes[slot];
    const auto base = valid_route(id)
        ? (addresses
            ? as_global_ptr<uint8_t>(addresses[uint32_t(id)].gu)
            : as_global_ptr<uint8_t>(stack + uint32_t(id) * expert_bytes<F>))
        : nullptr;
    if (!base) {
        if (j == 0u) {
            #pragma unroll
            for (uint32_t k = 0u; k < RL; ++k) act[slot * hidden + r0 + 4u * k] = invalid();
        }
        return;
    }
    const float s = scales ? scales[uint32_t(id)] : 1.0f;
    const uint8_t *gate = base + r0 * row_bytes<F>;
    // Group m: gate (m < RL) or up of row r0 + 4 * (m % RL). Rows 4 apart and gate/up
    // (hidden rows apart) are a multiple of 4 bytes apart, so all M groups share one alignment.
    auto block_ptr = [&](uint32_t m, uint32_t b) {
        return gate + (m / RL) * (hidden * row_bytes<F>) + 4u * (m % RL) * row_bytes<F> + b * block_bytes<F>;
    };
    auto shift = [&](uint32_t b) {
        return uint32_t((reinterpret_cast<uintptr_t>(block_ptr(0, b)) + 2u) & 2u) * 8u;
    };
    float acc[M];
    #pragma unroll
    for (uint32_t m = 0u; m < M; ++m) acc[m] = 0.0f;
    GuGroup<F> cur[M];
    uint32_t sh = shift(0);
    #pragma unroll
    for (uint32_t m = 0u; m < M; ++m) cur[m].load(block_ptr(m, 0), j, sh);
    auto accumulate = [&](uint32_t b) {
        uint32_t qw[8];
        float dq;
        qs.get(b * 8u + j, qw, dq);
        #pragma unroll
        for (uint32_t m = 0u; m < M; ++m) {
            const GuDot t = cur[m].dot(cb, qw, sh);
            acc[m] += (t.mul * dq) * float(t.dot);
        }
    };
    #pragma unroll 1
    for (uint32_t b = 0; b < blocks; ++b) {
        accumulate(b);
        if (b + 1u < blocks) {
            sh = shift(b + 1u);
            #pragma unroll
            for (uint32_t m = 0u; m < M; ++m) cur[m].load(block_ptr(m, b + 1u), j, sh);
        }
    }
    #pragma unroll
    for (uint32_t k = 0u; k < RL; ++k) {
        float gr = acc[k], ur = acc[RL + k];
        #pragma unroll
        for (int offset = 4; offset > 0; offset /= 2) {
            gr += simd_shuffle_xor(gr, offset);
            ur += simd_shuffle_xor(ur, offset);
        }
        if (j == 0u) {
            float value = invalid();
            const float gs_v = gr * s, us_v = ur * s;
            if (isfinite(gs_v) && isfinite(us_v)) {
                const float sigmoid = 1.0f / (1.0f + expf(-gs_v));
                value = (beta * tanhf(gs_v * inv_beta) * sigmoid) * (lbeta * tanhf(us_v * inv_lbeta));
            }
            act[slot * hidden + r0 + 4u * k] = value;
        }
    }
}
#else
template <Format F>
__device__ __forceinline__ void gate_up(
    const uint8_t *__restrict__ stack, const ExpertAddress *__restrict__ addresses,
    const float *__restrict__ scales, const float *__restrict__ routes,
    const Q8_1 *__restrict__ q, float *__restrict__ act,
    float beta, float lbeta, float inv_beta, float inv_lbeta) {
    __shared__ CodebookLds<F> cb;
    cb.load(threadIdx.x);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t part = lane & 3u;
    const uint32_t row = blockIdx.x * waves + (threadIdx.x >> 5);
    const uint32_t slot = blockIdx.y;
    const float id = routes[slot];
    float value = invalid();
    if (valid_route(id)) {
        const auto expert = uint32_t(id);
        const auto base = addresses
            ? as_global_ptr<uint8_t>(addresses[expert].gu)
            : as_global_ptr<uint8_t>(stack + expert * expert_bytes<F>);
        if (base) {
            const auto gate = base + row * row_bytes<F>;
            const auto up = gate + hidden * row_bytes<F>;
            float g = 0.0f, u = 0.0f;
            #pragma unroll 1
            for (uint32_t b = 0; b < width / block_cols; ++b) {
                const uint32_t g_idx = b * 8 + (lane >> 2);
                const uint2 q01 = load_q8_pair(q, g_idx, part);
                const float dq = q8_d(q[g_idx]);
                if constexpr (F == Format::iq1_s) {
                    const auto gb = gate + b * block_bytes<F>;
                    const auto ub = up + b * block_bytes<F>;
                    const float gd = __half2float(__ushort_as_half(uint16_t(le16(gb))));
                    const float ud = __half2float(__ushort_as_half(uint16_t(le16(ub))));
                    const auto gc = ink_quant::iq1_s_octet(gb, lane, gd, cb.table());
                    const auto uc = ink_quant::iq1_s_octet(ub, lane, ud, cb.table());
                    int gs = dot4(ink_quant::iq1_s_word(gc, 1), q01.y,
                                  dot4(ink_quant::iq1_s_word(gc, 0), q01.x));
                    int us = dot4(ink_quant::iq1_s_word(uc, 1), q01.y,
                                  dot4(ink_quant::iq1_s_word(uc, 0), q01.x));
                    gs += ink_subwarp_xor<4>(gs, 1);
                    us += ink_subwarp_xor<4>(us, 1);
                    const int go = ink_subwarp_xor<4>(gs, 2);
                    const int uo = ink_subwarp_xor<4>(us, 2);
                    if (part == 0) {
                        g += (gc.scale * dq) * float(gs + go);
                        u += (uc.scale * dq) * float(us + uo);
                    }
                } else {
                    const auto gb = gate + b * block_bytes<F>;
                    const auto ub = up + b * block_bytes<F>;
                    const auto gc = unpack<F>(gb, lane);
                    const auto uc = unpack<F>(ub, lane);
                    const float gd = __half2float(__ushort_as_half(uint16_t(le16(gb))));
                    const float ud = __half2float(__ushort_as_half(uint16_t(le16(ub))));
                    const uint32_t gw0 = signed_codebook_word(cb.lookup_lo(gc.grid), gc.signs);
                    const uint32_t gw1 = signed_codebook_word(cb.lookup_hi(gc.grid), gc.signs >> 4);
                    const uint32_t uw0 = signed_codebook_word(cb.lookup_lo(uc.grid), uc.signs);
                    const uint32_t uw1 = signed_codebook_word(cb.lookup_hi(uc.grid), uc.signs >> 4);
                    const int gls = int(gc.twice_scale >> 1);
                    const int uls = int(uc.twice_scale >> 1);
                    int gls1 = 0, uls1 = 0;
                    if constexpr (F != Format::iq2_xxs && F != Format::iq3_xxs) {
                        gls1 = ink_subwarp_xor<4>(gls, 2);
                        uls1 = ink_subwarp_xor<4>(uls, 2);
                    }
                    int gs = dot4(gw1, q01.y, dot4(gw0, q01.x));
                    int us = dot4(uw1, q01.y, dot4(uw0, q01.x));
                    gs += ink_subwarp_xor<4>(gs, 1);
                    us += ink_subwarp_xor<4>(us, 1);
                    const int go = ink_subwarp_xor<4>(gs, 2);
                    const int uo = ink_subwarp_xor<4>(us, 2);
                    if (part == 0) {
                        int ga, ua;
                        if constexpr (F == Format::iq2_xxs) {
                            ga = (gs + go) * (2 * gls + 1) / 8;
                            ua = (us + uo) * (2 * uls + 1) / 8;
                        } else if constexpr (F == Format::iq3_xxs) {
                            const int gcomb = gs + go;
                            const int ucomb = us + uo;
                            ga = (gls * gcomb + gcomb / 2) / 2;
                            ua = (uls * ucomb + ucomb / 2) / 2;
                        } else {
                            ga = (gs * gls + go * gls1 + (gs + go) / 2) / 4;
                            ua = (us * uls + uo * uls1 + (us + uo) / 2) / 4;
                        }
                        g += (gd * dq) * float(ga);
                        u += (ud * dq) * float(ua);
                    }
                }
            }
            g = simd_sum(g);
            u = simd_sum(u);
            if (lane == 0) {
                const float s = scales ? scales[expert] : 1.0f;
                g *= s;
                u *= s;
                if (isfinite(g) && isfinite(u)) {
                    const float sigmoid = 1.0f / (1.0f + expf(-g));
                    value = (beta * tanhf(g * inv_beta) * sigmoid) * (lbeta * tanhf(u * inv_lbeta));
                }
            }
        }
    }
    if (lane == 0) act[slot * hidden + row] = value;
}
#endif
} // namespace

extern "C" __global__ __launch_bounds__(128) void k_mmvq_quantize_x(
    const float *arena, uint32_t x, Q8_1 *q) {
    quantize<width>(arena + x, q);
}

#define GU(F) \
extern "C" __global__ __launch_bounds__(128) void k_mmvq_gu_##F( \
    const uint8_t *stack, const ExpertAddress *table, const float *scales, \
    const float *arena, uint32_t routes, const Q8_1 *q, float *act, \
    float beta, float lbeta, float inv_beta, float inv_lbeta) { \
    gate_up<Format::F>(stack, table, scales, arena + routes, q, act, beta, lbeta, inv_beta, inv_lbeta); \
}

GU(iq3_xxs)
GU(iq2_xxs)
GU(iq2_xs)
GU(iq2_s)
GU(iq1_s)

#if defined(__CUDACC__)
#define GU_REF(F) \
extern "C" __global__ __launch_bounds__(128) void k_mmvq_gu_##F##_ref( \
    const uint8_t *stack, const ExpertAddress *table, const float *scales, \
    const float *arena, uint32_t routes, const Q8_1 *q, float *act, \
    float beta, float lbeta, float inv_beta, float inv_lbeta) { \
    gate_up_ref<Format::F>(stack, table, scales, arena + routes, q, act, beta, lbeta, inv_beta, inv_lbeta); \
}
GU_REF(iq3_xxs)
GU_REF(iq2_xxs)
GU_REF(iq2_xs)
GU_REF(iq2_s)
GU_REF(iq1_s)
#undef GU_REF

// Gate+up v2, k_mmvq_gu_<format>_r1 (the CUDA default): one row per lane. Grid: hidden / 16
// blocks of 128 threads per slot.
#define GU_V2(F, NAME, RL) \
extern "C" __global__ __launch_bounds__(128) void k_mmvq_gu_##F##_##NAME( \
    const uint8_t *stack, const ExpertAddress *table, const float *scales, \
    const float *arena, uint32_t routes, const Q8_1 *q, float *act, \
    float beta, float lbeta, float inv_beta, float inv_lbeta) { \
    gate_up_v2<Format::F, RL>(stack, table, scales, arena + routes, q, act, beta, lbeta, inv_beta, inv_lbeta); \
}
GU_V2(iq3_xxs, r1, 1)
GU_V2(iq2_xxs, r1, 1)
GU_V2(iq2_xs, r1, 1)
GU_V2(iq2_s, r1, 1)
GU_V2(iq1_s, r1, 1)
#undef GU_V2
#endif

namespace {
template <Format F, uint32_t TileW>
__device__ __forceinline__ void gate_up_block_multi(
    INK_GLOBAL_ADDR(uint8_t) gb, INK_GLOBAL_ADDR(uint8_t) ub,
    const Q8_1 *__restrict__ qx, const uint32_t (&tok_base)[TileW], uint32_t g_idx,
    uint32_t count, uint32_t lane, const CodebookLds<F> &cb,
    float (&g_acc)[TileW], float (&u_acc)[TileW]
) {
    const uint32_t part = lane & 3u;
    // Load Q8 inputs ONCE for both gate and up projections.
    uint2 q01[TileW];
    float dq[TileW];
    #pragma unroll
    for (uint32_t i = 0; i < TileW; ++i) {
        if constexpr (TileW == 1) {
            q01[0] = load_q8_pair(qx, tok_base[0] + g_idx, part);
            dq[0] = q8_d(qx[tok_base[0] + g_idx]);
        } else if (i < count) {
            const uint32_t idx = tok_base[i] + g_idx;
            q01[i] = load_q8_pair(qx, idx, part);
            dq[i] = q8_d(qx[idx]);
        } else {
            q01[i] = {0u, 0u};
            dq[i] = 0.0f;
        }
    }
    if constexpr (F == Format::iq1_s) {
        const float gd = __half2float(__ushort_as_half(uint16_t(le16(gb))));
        const float ud = __half2float(__ushort_as_half(uint16_t(le16(ub))));
        const auto gc = ink_quant::iq1_s_octet(gb, lane, gd, cb.table());
        const auto uc = ink_quant::iq1_s_octet(ub, lane, ud, cb.table());
        const uint32_t gw0 = ink_quant::iq1_s_word(gc, 0);
        const uint32_t gw1 = ink_quant::iq1_s_word(gc, 1);
        const uint32_t uw0 = ink_quant::iq1_s_word(uc, 0);
        const uint32_t uw1 = ink_quant::iq1_s_word(uc, 1);
        int gs[TileW], us[TileW];
        #pragma unroll
        for (uint32_t i = 0; i < TileW; ++i) {
            gs[i] = dot4(gw1, q01[i].y, dot4(gw0, q01[i].x));
            us[i] = dot4(uw1, q01[i].y, dot4(uw0, q01[i].x));
        }
        int gs_x1[TileW], us_x1[TileW];
        #pragma unroll
        for (uint32_t i = 0; i < TileW; ++i) {
            gs_x1[i] = ink_subwarp_xor<4>(gs[i], 1);
            us_x1[i] = ink_subwarp_xor<4>(us[i], 1);
        }
        #pragma unroll
        for (uint32_t i = 0; i < TileW; ++i) {
            gs[i] += gs_x1[i];
            us[i] += us_x1[i];
        }
        int go[TileW], uo[TileW];
        #pragma unroll
        for (uint32_t i = 0; i < TileW; ++i) {
            go[i] = ink_subwarp_xor<4>(gs[i], 2);
            uo[i] = ink_subwarp_xor<4>(us[i], 2);
        }
        if (part == 0) {
            #pragma unroll
            for (uint32_t i = 0; i < TileW; ++i) {
                if constexpr (TileW == 1) {
                    g_acc[0] += (gc.scale * dq[0]) * float(gs[0] + go[0]);
                    u_acc[0] += (uc.scale * dq[0]) * float(us[0] + uo[0]);
                } else if (i < count) {
                    g_acc[i] += (gc.scale * dq[i]) * float(gs[i] + go[i]);
                    u_acc[i] += (uc.scale * dq[i]) * float(us[i] + uo[i]);
                }
            }
        }
    } else {
        // Issue all global weight loads for gate & up together before LDS codebook reads.
        const auto gc = unpack<F>(gb, lane);
        const auto uc = unpack<F>(ub, lane);
        const float gd = __half2float(__ushort_as_half(uint16_t(le16(gb))));
        const float ud = __half2float(__ushort_as_half(uint16_t(le16(ub))));
        const uint64_t gp = cb.lookup(gc.grid);
        const uint64_t upk = cb.lookup(uc.grid);
        const uint32_t gw0 = signed_codebook_word(uint32_t(gp), gc.signs);
        const uint32_t gw1 = signed_codebook_word(uint32_t(gp >> 32), gc.signs >> 4);
        const uint32_t uw0 = signed_codebook_word(uint32_t(upk), uc.signs);
        const uint32_t uw1 = signed_codebook_word(uint32_t(upk >> 32), uc.signs >> 4);
        const int gls = int(gc.twice_scale >> 1);
        const int uls = int(uc.twice_scale >> 1);
        int gls1 = 0, uls1 = 0;
        if constexpr (F != Format::iq2_xxs && F != Format::iq3_xxs) {
            gls1 = ink_subwarp_xor<4>(gls, 2);
            uls1 = ink_subwarp_xor<4>(uls, 2);
        }
        int gs[TileW], us[TileW];
        #pragma unroll
        for (uint32_t i = 0; i < TileW; ++i) {
            gs[i] = dot4(gw1, q01[i].y, dot4(gw0, q01[i].x));
            us[i] = dot4(uw1, q01[i].y, dot4(uw0, q01[i].x));
        }
        int gs_x1[TileW], us_x1[TileW];
        #pragma unroll
        for (uint32_t i = 0; i < TileW; ++i) {
            gs_x1[i] = ink_subwarp_xor<4>(gs[i], 1);
            us_x1[i] = ink_subwarp_xor<4>(us[i], 1);
        }
        #pragma unroll
        for (uint32_t i = 0; i < TileW; ++i) {
            gs[i] += gs_x1[i];
            us[i] += us_x1[i];
        }
        int go[TileW], uo[TileW];
        #pragma unroll
        for (uint32_t i = 0; i < TileW; ++i) {
            go[i] = ink_subwarp_xor<4>(gs[i], 2);
            uo[i] = ink_subwarp_xor<4>(us[i], 2);
        }
        if (part == 0) {
            #pragma unroll
            for (uint32_t i = 0; i < TileW; ++i) {
                if constexpr (TileW > 1) {
                    if (i >= count) break;
                }
                int ga, ua;
                if constexpr (F == Format::iq2_xxs) {
                    ga = (gs[i] + go[i]) * (2 * gls + 1) / 8;
                    ua = (us[i] + uo[i]) * (2 * uls + 1) / 8;
                } else if constexpr (F == Format::iq3_xxs) {
                    const int gcomb = gs[i] + go[i];
                    const int ucomb = us[i] + uo[i];
                    ga = (gls * gcomb + gcomb / 2) / 2;
                    ua = (uls * ucomb + ucomb / 2) / 2;
                } else {
                    ga = (gs[i] * gls + go[i] * gls1 + (gs[i] + go[i]) / 2) / 4;
                    ua = (us[i] * uls + uo[i] * uls1 + (us[i] + uo[i]) / 2) / 4;
                }
                g_acc[i] += (gd * dq[i]) * float(ga);
                u_acc[i] += (ud * dq[i]) * float(ua);
            }
        }
    }
}

template <Format F>
__device__ __forceinline__ void grouped_gate_up(
    const uint8_t *__restrict__ stack, const ExpertAddress *__restrict__ addresses,
    const float *__restrict__ scales, const Q8_1 *__restrict__ qx, float *__restrict__ act,
    const uint32_t *__restrict__ perm, const Tile *__restrict__ tiles,
    const uint32_t *__restrict__ tile_count,
    float beta, float lbeta, float inv_beta, float inv_lbeta
) {
    const uint32_t ti = blockIdx.y;
    if (ti >= *tile_count) return;
    __shared__ CodebookLds<F> cb;
    cb.load(threadIdx.x);
    const Tile tile = tiles[ti];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * waves + (threadIdx.x >> 5);
    const auto base = addresses
        ? as_global_ptr<uint8_t>(addresses[tile.expert].gu)
        : as_global_ptr<uint8_t>(stack + tile.expert * expert_bytes<F>);
    uint32_t asgn[4]{};
    uint32_t tok_base[4]{};
    #pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        if (i < tile.count) {
            asgn[i] = perm[tile.first + i];
            tok_base[i] = (asgn[i] / slots) * (width / 32);
        }
    }
    float g[4]{}, u[4]{};
    if (base) {
        const auto gate = base + row * row_bytes<F>;
        const auto up = gate + hidden * row_bytes<F>;
        if (tile.count == 1) {
            const uint32_t tb1[1] = {tok_base[0]};
            float g1[1] = {0.0f}, u1[1] = {0.0f};
            #pragma unroll 1
            for (uint32_t b = 0; b < width / block_cols; ++b) {
                const uint32_t g_idx = b * 8 + (lane >> 2);
                gate_up_block_multi<F, 1>(
                    gate + b * block_bytes<F>, up + b * block_bytes<F>,
                    qx, tb1, g_idx, 1, lane, cb, g1, u1);
            }
            g[0] = simd_sum(g1[0]);
            u[0] = simd_sum(u1[0]);
        } else {
            #pragma unroll 1
            for (uint32_t b = 0; b < width / block_cols; ++b) {
                const uint32_t g_idx = b * 8 + (lane >> 2);
                gate_up_block_multi<F, 4>(
                    gate + b * block_bytes<F>, up + b * block_bytes<F>,
                    qx, tok_base, g_idx, tile.count, lane, cb, g, u);
            }
            #pragma unroll
            for (uint32_t i = 0; i < 4; ++i) {
                if (i >= tile.count) break;
                g[i] = simd_sum(g[i]);
                u[i] = simd_sum(u[i]);
            }
        }
    }
    if (lane == 0) {
        const float s = scales ? scales[tile.expert] : 1.0f;
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            if (i >= tile.count) break;
            float value = invalid();
            if (base) {
                const float gv = g[i] * s, uv = u[i] * s;
                if (isfinite(gv) && isfinite(uv)) {
                    const float sigmoid = 1.0f / (1.0f + expf(-gv));
                    value = (beta * tanhf(gv * inv_beta) * sigmoid) * (lbeta * tanhf(uv * inv_lbeta));
                }
            }
            act[asgn[i] * hidden + row] = value;
        }
    }
}
} // namespace

extern "C" __global__ __launch_bounds__(128) void k_mmvq_quantize_x_batch(
    const float *arena, uint32_t x, int32_t stride, Q8_1 *q) {
    const uint32_t tok = blockIdx.y;
    quantize<width>(arena + x + int64_t(tok) * stride, q + tok * (width / 32));
}

#define GROUPED_GU(F) \
extern "C" __global__ __launch_bounds__(128) void k_mmvq_grouped_gu_##F( \
    const uint8_t *stack, const ExpertAddress *table, const float *scales, \
    const Q8_1 *qx, float *act, const uint32_t *perm, const Tile *tiles, const uint32_t *count, \
    float beta, float lbeta, float inv_beta, float inv_lbeta) { \
    grouped_gate_up<Format::F>(stack, table, scales, qx, act, perm, tiles, count, \
                               beta, lbeta, inv_beta, inv_lbeta); \
}

GROUPED_GU(iq3_xxs)
GROUPED_GU(iq2_xxs)
GROUPED_GU(iq2_xs)
GROUPED_GU(iq2_s)
GROUPED_GU(iq1_s)
#undef GROUPED_GU


namespace {
#if defined(__CUDACC__)
__device__ __forceinline__ uint32_t nvfp4_pack4(uint32_t raw_shifted) {
    const uint32_t t = raw_shifted & 0x07070707u;
    const uint32_t t0 = (t | (t >> 4)) & 0x00770077u;
    const uint32_t sel = t0 | (t0 >> 8);
    const uint32_t pos = __byte_perm(0x03020100u, 0x0c080604u, sel);
    const uint32_t neg = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, sel);
    const uint32_t mask = ((raw_shifted & 0x08080808u) >> 3) * 0xFFu;
    return (pos & ~mask) | (neg & mask);
}
#endif

template <Down F>
__device__ __forceinline__ float down_group(const uint8_t *w, const Q8_1 &q, uint32_t group) {
#if defined(__GFX11__) || defined(__GFX12__) || defined(__CUDACC__)
    if constexpr (F == Down::q2_0) {
        const uint8_t *block = w + (group / 2) * down_block_bytes<F>;
#if defined(__CUDACC__)
        const uint16_t *p16 = reinterpret_cast<const uint16_t *>(block + 2 + (group % 2) * 8);
        const uint32_t packed[2] = {
            uint32_t(p16[0]) | (uint32_t(p16[1]) << 16),
            uint32_t(p16[2]) | (uint32_t(p16[3]) << 16),
        };
#else
        uint32_t packed[2];
        ink_memcpy(packed, block + 2 + (group % 2) * 8, sizeof(packed));
#endif
        int low = 0, high = 0;
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            low = dot4(q2_signed_word((packed[0] >> (8 * i)) & 255), q.q[i], low);
            high = dot4(q2_signed_word((packed[1] >> (8 * i)) & 255), q.q[i + 4], high);
        }
        const float d = __half2float(__ushort_as_half(uint16_t(le16(block))));
        return (d * q8_d(q)) * float(low + high);
    }
#endif
#if defined(__CUDACC__)
    if constexpr (F == Down::nvfp4) {
        const uint8_t *block = w + (group >> 1) * down_block_bytes<F>;
        const uint32_t first = (group & 1u) * 32u;
        const uint32_t *p32 = reinterpret_cast<const uint32_t *>(block + 4u + (first / 16u) * 8u);
        const uint32_t r0 = p32[0], r1 = p32[1], r2 = p32[2], r3 = p32[3];
        int low = dot4(nvfp4_pack4(r0), q.q[0], 0);
        low = dot4(nvfp4_pack4(r1), q.q[1], low);
        low = dot4(nvfp4_pack4(r0 >> 4), q.q[2], low);
        low = dot4(nvfp4_pack4(r1 >> 4), q.q[3], low);
        int high = dot4(nvfp4_pack4(r2), q.q[4], 0);
        high = dot4(nvfp4_pack4(r3), q.q[5], high);
        high = dot4(nvfp4_pack4(r2 >> 4), q.q[6], high);
        high = dot4(nvfp4_pack4(r3 >> 4), q.q[7], high);
        const uint16_t s16 = *reinterpret_cast<const uint16_t *>(block + (first >> 4));
        const float d0 = nvfp4_scale(uint8_t(s16 & 0xFFu));
        const float d1 = nvfp4_scale(uint8_t(s16 >> 8));
        const float d = q8_d(q);
        return (d0 * d) * float(low) + (d1 * d) * float(high);
    }
#endif
    const uint8_t *block = w + (group * 32 / down_block_cols<F>) * down_block_bytes<F>;
    const uint32_t first = group * 32 % down_block_cols<F>;
    int low = 0, high = 0;
    #pragma unroll
    for (uint32_t part = 0; part < 8; ++part) {
        const uint32_t packed = down_q8_word<F>(block, first / 4 + part);
        if (part < 4) low = dot4(packed, q.q[part], low);
        else high = dot4(packed, q.q[part], high);
    }
    if constexpr (F == Down::nvfp4) {
        const float d0 = nvfp4_scale(block[first / 16]);
        const float d1 = nvfp4_scale(block[first / 16 + 1]);
        const float d = q8_d(q);
        return (d0 * d) * float(low) + (d1 * d) * float(high);
    } else {
        const float d = __half2float(__ushort_as_half(uint16_t(le16(block))));
        return (d * q8_d(q)) * float(low + high);
    }
}

template <Down F>
__device__ __forceinline__ float down_wave(
    const uint8_t *__restrict__ stack, const ExpertAddress *__restrict__ addresses,
    float id, const Q8_1 *__restrict__ x, uint32_t row, uint32_t lane) {
    if (valid_route(id)) {
        const auto expert = uint32_t(id);
        const auto base = addresses
            ? as_global_ptr<uint8_t>(addresses[expert].down)
            : as_global_ptr<uint8_t>(stack + expert * width * down_row_bytes<F>);
        if (base) {
            const auto w = base + row * down_row_bytes<F>;
#if defined(__CUDACC__)
            const auto &planes = *reinterpret_cast<const DownQ8Planes *>(x);
            float sum = down_group<F>(w, load_down_group(planes, lane), lane);
            if (lane < hidden / 32 - 32) {
                sum += down_group<F>(w, load_down_group(planes, lane + 32), lane + 32);
            }
#else
            float sum = down_group<F>(w, x[lane], lane);
            if (lane < hidden / 32 - 32) sum += down_group<F>(w, x[lane + 32], lane + 32);
#endif
            return simd_sum(sum);
        }
    }
    return invalid();
}

template <Down F>
__device__ __forceinline__ void project_down(const uint8_t *stack, const ExpertAddress *addresses,
    const float *routes, const Q8_1 *q, float *out) {
    const uint32_t lane = threadIdx.x % 32;
    const uint32_t row = blockIdx.x * waves + threadIdx.x / 32;
    const uint32_t slot = blockIdx.y;
    const float sum = down_wave<F>(stack, addresses, routes[slot],
                                  q + slot * (hidden / 32), row, lane);
    if (lane == 0) out[slot * width + row] = sum;
}

template <Down F>
__device__ __forceinline__ void project_down_post(const uint8_t *stack,
    const ExpertAddress *addresses, const float *scales, float *arena, uint32_t routes_off,
    uint32_t sum_off, const Q8_1 *q, uint32_t *failed, const uint8_t *pb, float *cs,
    PostOffsets post) {
    const float *routes = arena + routes_off;
#if defined(__CUDACC__)
    constexpr uint32_t groups = hidden / 32u;
    static_assert(slots * groups == 288u);
    const uint32_t tid = threadIdx.x;
    const uint32_t slot = tid / groups;
    const uint32_t grp = tid % groups;
    const uint32_t row0 = blockIdx.x * 2u;
    const float id = routes[slot];
    float s0 = invalid(), s1 = invalid();
    if (valid_route(id)) {
        const auto expert = uint32_t(id);
        const auto base = addresses
            ? as_global_ptr<uint8_t>(addresses[expert].down)
            : as_global_ptr<uint8_t>(stack + expert * width * down_row_bytes<F>);
        if (base) {
            const auto w0 = base + row0 * down_row_bytes<F>;
            const auto w1 = w0 + down_row_bytes<F>;
            const auto &planes = *reinterpret_cast<const DownQ8Planes *>(q + slot * groups);
            const Q8_1 qv = load_down_group(planes, grp);
            s0 = down_group<F>(w0, qv, grp);
            s1 = down_group<F>(w1, qv, grp);
        }
    }
    __shared__ float partials[2][slots][groups];
    __shared__ float values[2][slots];
    partials[0][slot][grp] = s0;
    partials[1][slot][grp] = s1;
    __syncthreads();
    if (tid < 256u) {
        const uint32_t s = tid >> 5;
        const uint32_t lane = tid & 31u;
        float a0 = partials[0][s][lane];
        float a1 = partials[1][s][lane];
        if (lane < groups - 32u) {
            a0 += partials[0][s][lane + 32u];
            a1 += partials[1][s][lane + 32u];
        }
        a0 = simd_sum(a0);
        a1 = simd_sum(a1);
        if (lane == 0u) {
            values[0][s] = a0;
            values[1][s] = a1;
        }
    }
    __syncthreads();
    if (tid < 2u) {
        const uint32_t row = row0 + tid;
        float sum;
        if (!routed_fold<1>(scales, values[tid], routes, sum)) {
            atomicOr(failed, 1u);
            sum = invalid();
        }
        arena[sum_off + row] = sum;
        moe_post_channel(cs + post.history + 3 * row,
                         reinterpret_cast<const float *>(pb + post.convw) + 4 * row,
                         arena[post.residual + row], arena + post.out + row, sum);
    }
#else
    const uint32_t lane = threadIdx.x % 32;
    const uint32_t slot = threadIdx.x / 32;
    const uint32_t row = blockIdx.x;
    __shared__ float values[slots];
    const float raw = down_wave<F>(stack, addresses, routes[slot],
                                  q + slot * (hidden / 32), row, lane);
    if (lane == 0) values[slot] = raw;
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum;
        if (!routed_fold<1>(scales, values, routes, sum)) {
            atomicOr(failed, 1u);
            sum = invalid();
        }
        arena[sum_off + row] = sum;
        moe_post_channel(cs + post.history + 3 * row,
                         reinterpret_cast<const float *>(pb + post.convw) + 4 * row,
                         arena[post.residual + row], arena + post.out + row, sum);
    }
#endif
}

#if defined(__CUDACC__)
// Down + post v2 (lever 8 item 4, DECODE_ITEMS.md, 2026-12-12): R output rows per CTA instead
// of 2. A (slot, group) lane reads its route, expert address and activation group once, then
// the weights of all R rows before their math. Each group's value (down_group), the per (row,
// slot) reduction (lane + lane 32, then simd_sum) and routed_fold are the ones
// project_down_post uses, so every sum and output is bit-identical to it. The tail's conv
// history and taps (and the residual, unless it aliases the sum) are read at the start.
template <Down F, uint32_t R>
__device__ __forceinline__ void project_down_post_rows(const uint8_t *stack,
    const ExpertAddress *addresses, const float *scales, float *arena, uint32_t routes_off,
    uint32_t sum_off, const Q8_1 *q, uint32_t *failed, const uint8_t *pb, float *cs,
    PostOffsets post) {
    constexpr uint32_t groups = hidden / 32u;
    static_assert(slots * groups == 288u && width % R == 0u);
    const float *routes = arena + routes_off;
    const uint32_t tid = threadIdx.x;
    const uint32_t slot = tid / groups;
    const uint32_t grp = tid % groups;
    const uint32_t row0 = blockIdx.x * R;
    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, residual = 0.0f;
    float taps[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool early_residual = post.residual != sum_off;
    if (tid < R) {
        const float *h = cs + post.history + 3u * (row0 + tid);
        const float *w = reinterpret_cast<const float *>(pb + post.convw) + 4u * (row0 + tid);
        h0 = h[0]; h1 = h[1]; h2 = h[2];
        taps[0] = w[0]; taps[1] = w[1]; taps[2] = w[2]; taps[3] = w[3];
        if (early_residual) residual = arena[post.residual + row0 + tid];
    }
    const float id = routes[slot];
    float s[R];
    #pragma unroll
    for (uint32_t r = 0; r < R; ++r) s[r] = invalid();
    if (valid_route(id)) {
        const auto expert = uint32_t(id);
        const auto base = addresses
            ? as_global_ptr<uint8_t>(addresses[expert].down)
            : as_global_ptr<uint8_t>(stack + expert * width * down_row_bytes<F>);
        if (base) {
            const auto w0 = base + row0 * down_row_bytes<F>;
            const auto &planes = *reinterpret_cast<const DownQ8Planes *>(q + slot * groups);
            const Q8_1 qv = load_down_group(planes, grp);
            #pragma unroll
            for (uint32_t r = 0; r < R; ++r) s[r] = down_group<F>(w0 + r * down_row_bytes<F>, qv, grp);
        }
    }
    __shared__ float partials[R][slots][groups];
    __shared__ float values[R][slots];
    #pragma unroll
    for (uint32_t r = 0; r < R; ++r) partials[r][slot][grp] = s[r];
    __syncthreads();
    const uint32_t warp = tid >> 5, lane = tid & 31u;
    #pragma unroll 1
    for (uint32_t i = warp; i < R * slots; i += 288u / 32u) {
        const uint32_t r = i / slots, sl = i % slots;
        float a = partials[r][sl][lane];
        if (lane < groups - 32u) a += partials[r][sl][lane + 32u];
        a = simd_sum(a);
        if (lane == 0u) values[r][sl] = a;
    }
    __syncthreads();
    if (tid < R) {
        const uint32_t row = row0 + tid;
        float sum;
        if (!routed_fold<1>(scales, values[tid], routes, sum)) {
            atomicOr(failed, 1u);
            sum = invalid();
        }
        arena[sum_off + row] = sum;
        if (!early_residual) residual = arena[post.residual + row];
        float *h = cs + post.history + 3u * row;
        const float conv = moe_post_conv(taps, h0, h1, h2, sum);
        h[0] = h1; h[1] = h2; h[2] = sum;
        arena[post.out + row] = moe_post_output(residual, sum, conv);
    }
}
#endif
} // namespace

extern "C" __global__ __launch_bounds__(128) void k_mmvq_quantize_situ(const float *act, Q8_1 *q) {
    constexpr uint32_t groups = hidden / 32;
#if defined(__CUDACC__)
    quantize<hidden, true>(act + blockIdx.y * hidden, q + blockIdx.y * groups);
#else
    quantize<hidden>(act + blockIdx.y * hidden, q + blockIdx.y * groups);
#endif
}

#define DOWN(F) \
extern "C" __global__ __launch_bounds__(128) void k_mmvq_down_##F( \
    const uint8_t *stack, const ExpertAddress *table, const float *arena, uint32_t routes, \
    const Q8_1 *q, float *out) { \
    project_down<Down::F>(stack, table, arena + routes, q, out); \
}

DOWN(iq4_nl)
DOWN(nvfp4)
DOWN(q2_0)

#if defined(__CUDACC__)
#define DOWN_POST_THREADS 288
#else
#define DOWN_POST_THREADS 256
#endif

#define DOWN_POST(F) \
extern "C" __global__ __launch_bounds__(DOWN_POST_THREADS) void k_mmvq_down_post_##F( \
    const uint8_t *stack, const ExpertAddress *table, const float *scales, float *arena, \
    uint32_t routes, uint32_t sum, const Q8_1 *q, uint32_t *failed, const uint8_t *pb, \
    float *cs, PostOffsets post) { \
    project_down_post<Down::F>(stack, table, scales, arena, routes, sum, q, failed, pb, cs, post); \
}

DOWN_POST(iq4_nl)
DOWN_POST(nvfp4)
DOWN_POST(q2_0)
#undef DOWN_POST

#if defined(__CUDACC__)
#define DOWN_POST_R(F, R) \
extern "C" __global__ __launch_bounds__(288) void k_mmvq_down_post_##F##_r##R( \
    const uint8_t *stack, const ExpertAddress *table, const float *scales, float *arena, \
    uint32_t routes, uint32_t sum, const Q8_1 *q, uint32_t *failed, const uint8_t *pb, \
    float *cs, PostOffsets post) { \
    project_down_post_rows<Down::F, R>(stack, table, scales, arena, routes, sum, q, failed, pb, \
                                       cs, post); \
}
#define DOWN_POST_RS(F) DOWN_POST_R(F, 4) DOWN_POST_R(F, 6) DOWN_POST_R(F, 8) DOWN_POST_R(F, 12) \
    DOWN_POST_R(F, 16)
DOWN_POST_RS(iq4_nl)
DOWN_POST_RS(nvfp4)
DOWN_POST_RS(q2_0)
#undef DOWN_POST_RS
#undef DOWN_POST_R
#endif

namespace {
template <Down F, uint32_t TileW>
__device__ __forceinline__ void down_group_multi(
    INK_GLOBAL_ADDR(uint8_t) w, const Q8_1 *__restrict__ qx, const uint32_t (&tok_base)[TileW],
    uint32_t group, uint32_t count, float (&acc)[TileW]
) {
#if defined(__GFX11__) || defined(__GFX12__) || defined(__CUDACC__)
    if constexpr (F == Down::q2_0) {
        const auto block = w + (group / 2) * down_block_bytes<F>;
        uint32_t packed[2];
        ink_memcpy(packed, block + 2 + (group % 2) * 8, sizeof(packed));
        uint32_t wl[4], wh[4];
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            wl[i] = q2_signed_word((packed[0] >> (8 * i)) & 255);
            wh[i] = q2_signed_word((packed[1] >> (8 * i)) & 255);
        }
        const float d = __half2float(__ushort_as_half(uint16_t(le16(block))));
        #pragma unroll
        for (uint32_t t = 0; t < TileW; ++t) {
            if (t >= count) break;
#if defined(__CUDACC__)
            const Q8_1 q = load_down_group(*reinterpret_cast<const DownQ8Planes *>(qx + tok_base[t]), group);
#else
            const Q8_1 &q = qx[tok_base[t] + group];
#endif
            int low = 0, high = 0;
            #pragma unroll
            for (uint32_t i = 0; i < 4; ++i) {
                low = dot4(wl[i], q.q[i], low);
                high = dot4(wh[i], q.q[i + 4], high);
            }
            acc[t] += (d * q8_d(q)) * float(low + high);
        }
        return;
    }
#endif
    const auto block = w + (group * 32 / down_block_cols<F>) * down_block_bytes<F>;
    const uint32_t first = group * 32 % down_block_cols<F>;
    uint32_t wp[8];
    #pragma unroll
    for (uint32_t part = 0; part < 8; ++part) {
        wp[part] = down_q8_word<F>(block, first / 4 + part);
    }
    float d0 = 0.0f, d1 = 0.0f;
    if constexpr (F == Down::nvfp4) {
        d0 = nvfp4_scale(block[first / 16]);
        d1 = nvfp4_scale(block[first / 16 + 1]);
    } else {
        d0 = __half2float(__ushort_as_half(uint16_t(le16(block))));
    }
    #pragma unroll
    for (uint32_t t = 0; t < TileW; ++t) {
        if (t >= count) break;
#if defined(__CUDACC__)
        const Q8_1 q = load_down_group(*reinterpret_cast<const DownQ8Planes *>(qx + tok_base[t]), group);
#else
        const Q8_1 &q = qx[tok_base[t] + group];
#endif
        int low = 0, high = 0;
        #pragma unroll
        for (uint32_t part = 0; part < 4; ++part) {
            low = dot4(wp[part], q.q[part], low);
            high = dot4(wp[part + 4], q.q[part + 4], high);
        }
        const float dq = q8_d(q);
        if constexpr (F == Down::nvfp4) {
            acc[t] += (d0 * dq) * float(low) + (d1 * dq) * float(high);
        } else {
            acc[t] += (d0 * dq) * float(low + high);
        }
    }
}

template <Down F, uint32_t TileW>
__device__ __forceinline__ void grouped_down_w(
    const uint8_t *__restrict__ stack, const ExpertAddress *__restrict__ addresses,
    const Q8_1 *__restrict__ q, float *__restrict__ out,
    const uint32_t *__restrict__ perm, Tile tile, uint32_t row
) {
    const auto base = addresses
        ? as_global_ptr<uint8_t>(addresses[tile.expert].down)
        : as_global_ptr<uint8_t>(stack + tile.expert * width * down_row_bytes<F>);
    const uint32_t lane = threadIdx.x & 31u;
    uint32_t asgn[TileW];
    uint32_t tok_base[TileW];
    #pragma unroll
    for (uint32_t i = 0; i < TileW; ++i) {
        asgn[i] = perm[tile.first + i];
        tok_base[i] = asgn[i] * (hidden / 32);
    }
    float sum[TileW]{};
    if (base) {
        const auto w = base + row * down_row_bytes<F>;
        #pragma unroll 1
        for (uint32_t g = lane; g < hidden / 32; g += 32) {
            down_group_multi<F, TileW>(w, q, tok_base, g, TileW, sum);
        }
#if defined(__CUDACC__)
        __syncwarp();
#endif
        #pragma unroll
        for (uint32_t i = 0; i < TileW; ++i) {
            sum[i] = simd_sum(sum[i]);
        }
    }
    if (lane == 0u) {
        #pragma unroll
        for (uint32_t i = 0; i < TileW; ++i) {
            out[asgn[i] * width + row] = base ? sum[i] : invalid();
        }
    }
}

template <Down F>
__device__ __forceinline__ void grouped_down(
    const uint8_t *__restrict__ stack, const ExpertAddress *__restrict__ addresses,
    const Q8_1 *__restrict__ q, float *__restrict__ out,
    const uint32_t *__restrict__ perm, const Tile *__restrict__ tiles,
    const uint32_t *__restrict__ tile_count
) {
    const uint32_t ti = blockIdx.y;
    if (ti >= *tile_count) return;
    const Tile tile = tiles[ti];
    if (tile.count == 0u) return;
    const uint32_t row = blockIdx.x * waves + (threadIdx.x >> 5);
    switch (tile.count) {
        case 1: grouped_down_w<F, 1>(stack, addresses, q, out, perm, tile, row); return;
        case 2: grouped_down_w<F, 2>(stack, addresses, q, out, perm, tile, row); return;
        case 3: grouped_down_w<F, 3>(stack, addresses, q, out, perm, tile, row); return;
        default: grouped_down_w<F, 4>(stack, addresses, q, out, perm, tile, row); return;
    }
}
} // namespace

#define GROUPED_DOWN(F) \
extern "C" __global__ __launch_bounds__(128) void k_mmvq_grouped_down_##F( \
    const uint8_t *stack, const ExpertAddress *table, const Q8_1 *q, float *out, \
    const uint32_t *perm, const Tile *tiles, const uint32_t *count) { \
    grouped_down<Down::F>(stack, table, q, out, perm, tiles, count); \
}

GROUPED_DOWN(iq4_nl)
GROUPED_DOWN(nvfp4)
GROUPED_DOWN(q2_0)
#undef GROUPED_DOWN
