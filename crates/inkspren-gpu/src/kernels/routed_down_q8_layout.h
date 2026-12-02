#pragma once
#include "routed_gu_layout.h"
#include "routed_codebooks.h"

#if defined(__HIPCC__) || defined(__CUDACC__)
#define INK_DOWN_LAYOUT __host__ __device__ __forceinline__
#else
#define INK_DOWN_LAYOUT inline
#endif

namespace ink_routed_gu {

INK_DOWN_LAYOUT uint32_t q2_signed_word(uint32_t packed) {
    uint32_t lanes = (packed | (packed << 12)) & 0x000f000f;
    lanes = (lanes | (lanes << 6)) & 0x03030303;
    // Bias each byte without borrowing from its neighbours.
    return ((lanes | 0x80808080) - 0x01010101) ^ 0x80808080;
}

template <Down F, class Ptr>
INK_DOWN_LAYOUT uint32_t down_q8_word(Ptr block, uint32_t word) {
    if constexpr (F == Down::nvfp4) {
        const uint32_t sub = word >> 2;
        const uint32_t hi = (word & 2u) ? 4u : 0u;
        uint32_t raw;
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_memcpy(&raw, block + 4u + sub * 8u + (word & 1u) * 4u, 4);
#else
        memcpy(&raw, block + 4u + sub * 8u + (word & 1u) * 4u, 4);
#endif
        raw >>= hi;
        const uint32_t b0 = uint32_t(uint8_t(nvfp4_level(raw & 15u)));
        const uint32_t b1 = uint32_t(uint8_t(nvfp4_level((raw >> 8) & 15u)));
        const uint32_t b2 = uint32_t(uint8_t(nvfp4_level((raw >> 16) & 15u)));
        const uint32_t b3 = uint32_t(uint8_t(nvfp4_level((raw >> 24) & 15u)));
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    uint32_t packed = 0;
    #pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t col = word * 4 + i;
        int level;
        if constexpr (F == Down::q2_0) {
            level = q2_0_level(block, col);
        } else {
            const uint32_t code = iq4_nl_code(block, col);
#if defined(__CUDACC__)
            level = iq4_nl_level_fast(code);
#else
            level = levels_iq4_nl[code];
#endif
        }
        packed |= uint32_t(uint8_t(level)) << (8 * i);
    }
    return packed;
}

} // namespace ink_routed_gu
#undef INK_DOWN_LAYOUT
