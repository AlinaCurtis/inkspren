#pragma once
// MoE prefill matrix kernels, v2 helpers (CUDA sm_75; PLAN.md lever 3, 2026-12-05).
//
// The v1 kernels (tensor_gu_q8_cuda, project_cuda) spent most warp stalls in "LG throttle":
// every q8 group issued 6-12 one- and two-byte global loads per lane for the weights, plus 9
// four-byte loads per staged activation group. v2 moves the same bytes with 16-byte loads:
//   - each warp copies its weight rows for the next K stage into registers (aligned 16-byte
//     chunks around each row's unaligned span), stores them to shared memory after the
//     current stage, and decodes from there;
//   - activations are staged 4 q8 groups (144 contiguous bytes per token) at a time with
//     16-byte loads, also prefetched one stage ahead in registers;
//   - int32 dot products start at the bit pattern of 1.5 * 2^23, so one FADD turns the IMMA
//     sum into the float of the dot product: the same value float(int) gives (|dot| < 2^22),
//     without the conversion unit (16 per clock per SM on sm_75).
// None of this changes an arithmetic operation or its order, so outputs stay bit-identical.
#include "routed_q8.h"
#include "cuda_routed_s8.h"

#if defined(INK_CUDA_ROUTED_S8)
namespace ink_moe_v2 {
using namespace ink_routed_gu;

constexpr int32_t magic_bias = 0x4B400000;  // the float 12582912.0f = 1.5 * 2^23

template <bool Magic>
__device__ __forceinline__ int32_t acc_zero() {
    return Magic ? magic_bias : 0;
}

// Exact for every int32 dot these kernels form: |dot| <= 32 * 127 * 127 < 2^22.
template <bool Magic>
__device__ __forceinline__ float acc_float(int32_t v) {
    if constexpr (Magic) return __int_as_float(v) - 12582912.0f;
    else return float(v);
}

template <bool Magic, uint32_t N>
__device__ __forceinline__ void acc_reset(I32x8 (&acc)[N]) {
    #pragma unroll
    for (uint32_t t = 0; t < N; ++t) {
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) acc[t][i] = acc_zero<Magic>();
    }
}

__device__ __forceinline__ uint32_t lds16(const uint8_t *p) {
    return *reinterpret_cast<const uint16_t *>(p);
}
__device__ __forceinline__ uint32_t lds32(const uint8_t *p) {
    return *reinterpret_cast<const uint32_t *>(p);
}
__device__ __forceinline__ float lds_half(const uint8_t *p) {
    return __half2float(__ushort_as_half(uint16_t(lds16(p))));
}

// ---- Activations: NT tiles x 16 tokens x 4 q8 groups, 36 words (144 B) per token ----
constexpr uint32_t xs_groups = 4;
constexpr uint32_t xs_words = xs_groups * 9;
constexpr uint32_t xs_chunks = xs_words / 4;  // 9 uint4 per token
static_assert(xs_words % 4 == 0);
constexpr uint32_t none = ~0u;

// Shared layout: words[(t * 16 + column) * 36 + group * 9 + word], word 8 = the group's scale.
template <uint32_t NT>
struct XStage {
    static constexpr uint32_t total = NT * 16 * xs_chunks;
    static constexpr uint32_t items = (total + 127) / 128;
    uint4 v[items];
    uint32_t src[items];  // uint4 index of the token row + chunk, `none` = zero column

    // row_of(t, column) returns the token's row index in uint4 units, or `none`.
    template <class RowOf>
    __device__ __forceinline__ void init(RowOf row_of) {
        #pragma unroll
        for (uint32_t k = 0; k < items; ++k) {
            const uint32_t idx = threadIdx.x + 128 * k;
            src[k] = none;
            if (idx < total) {
                const uint32_t token = idx / xs_chunks, chunk = idx % xs_chunks;
                const uint32_t row = row_of(token / 16, token % 16);
                if (row != none) src[k] = row + chunk;
            }
        }
    }
    __device__ __forceinline__ void load(const uint4 *base, uint32_t stage) {
        #pragma unroll
        for (uint32_t k = 0; k < items; ++k) {
            v[k] = src[k] != none ? __ldg(base + src[k] + stage * xs_chunks) : make_uint4(0, 0, 0, 0);
        }
    }
    __device__ __forceinline__ void store(uint32_t *words) const {
        #pragma unroll
        for (uint32_t k = 0; k < items; ++k) {
            const uint32_t idx = threadIdx.x + 128 * k;
            if (idx < total) reinterpret_cast<uint4 *>(words)[idx] = v[k];
        }
    }
};

__device__ __forceinline__ uint32_t x_word(const uint32_t *words, uint32_t t, uint32_t column,
                                           uint32_t group, uint32_t word) {
    return words[(t * 16 + column) * xs_words + group * 9 + word];
}
__device__ __forceinline__ float x_scale(const uint32_t *words, uint32_t t, uint32_t column, uint32_t group) {
    return __int_as_float(int(words[(t * 16 + column) * xs_words + group * 9 + 8]));
}

// ---- Weights: per warp, Rows rows of Bytes bytes (2-byte aligned) per K stage ----
// Each row's span is copied as the aligned 16-byte chunks that cover it, to `Stride` bytes
// per row in shared memory; the span starts at byte (address & 15) of the row's slot.
// Chunks past the span are not read, so no load leaves the 16-byte granules of the span.
template <uint32_t Rows, uint32_t Bytes, uint32_t Stride>
struct RawStage {
    static constexpr uint32_t chunks = (Bytes + 14 + 15) / 16;
    static constexpr uint32_t items = (Rows * chunks + 31) / 32;
    static_assert(Stride >= chunks * 16 && Stride % 16 == 0);
    uint4 v[items];
    uint32_t off[items];  // byte offset of the item's row from the expert base, `none` = no item

    template <class RowOffset>
    __device__ __forceinline__ void init(uint32_t lane, RowOffset row_offset) {
        #pragma unroll
        for (uint32_t k = 0; k < items; ++k) {
            const uint32_t idx = lane + 32 * k;
            off[k] = idx < Rows * chunks ? row_offset(idx / chunks) : none;
            v[k] = make_uint4(0, 0, 0, 0);
        }
    }
    __device__ __forceinline__ void load(const uint8_t *base, uint32_t lane, uint32_t offset) {
        #pragma unroll
        for (uint32_t k = 0; k < items; ++k) {
            if (off[k] == none) continue;
            const uintptr_t at = reinterpret_cast<uintptr_t>(base) + off[k] + offset;
            const uint32_t chunk = ((lane + 32 * k) % chunks) * 16;
            if (chunk < uint32_t(at & 15) + Bytes)
                v[k] = __ldg(reinterpret_cast<const uint4 *>((at & ~uintptr_t(15)) + chunk));
        }
    }
    __device__ __forceinline__ void store(uint8_t *slots, uint32_t lane) const {
        #pragma unroll
        for (uint32_t k = 0; k < items; ++k) {
            const uint32_t idx = lane + 32 * k;
            if (idx < Rows * chunks)
                *reinterpret_cast<uint4 *>(slots + (idx / chunks) * Stride + (idx % chunks) * 16) = v[k];
        }
    }
};

// Byte offset of a row's span inside its shared slot.
__device__ __forceinline__ uint32_t phase(const uint8_t *base, uint32_t offset) {
    return uint32_t(reinterpret_cast<uintptr_t>(base) + offset) & 15u;
}

} // namespace ink_moe_v2
#endif
