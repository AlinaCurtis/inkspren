#pragma once
#include <stdint.h>
#include <string.h>
#include <math.h>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define INK_LAYOUT __host__ __device__ __forceinline__
#else
#define INK_LAYOUT inline
#endif

#ifndef INK_GLOBAL_ADDR
#if defined(__HIP_DEVICE_COMPILE__)
#define INK_GLOBAL_ADDR(T) const T __attribute__((address_space(1))) *
#else
#define INK_GLOBAL_ADDR(T) const T *
#endif
#endif

namespace ink_routed_gu {
template <class T>
INK_LAYOUT INK_GLOBAL_ADDR(T) as_global_ptr(uint64_t addr) {
    return (INK_GLOBAL_ADDR(T))(uintptr_t)(addr);
}
template <class T>
INK_LAYOUT INK_GLOBAL_ADDR(T) as_global_ptr(const T *p) {
    return (INK_GLOBAL_ADDR(T))(uintptr_t)(p);
}
constexpr uint32_t block_cols = 256;
constexpr uint32_t width = 2304;
constexpr uint32_t experts = 128;
constexpr uint32_t slots = 8;

enum class Format { iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq1_s };

template <Format F>
constexpr uint32_t block_bytes = F == Format::iq2_xxs ? 66 :
    F == Format::iq2_xs ? 74 : F == Format::iq2_s ? 82 : F == Format::iq3_xxs ? 98 : 50;

template <Format F>
constexpr uint32_t row_bytes = width / block_cols * block_bytes<F>;

template <Format F>
constexpr uint32_t expert_bytes = width * row_bytes<F>;

template <Format F>
INK_LAYOUT uint32_t row_offset(uint32_t expert, uint32_t row) {
    return expert * expert_bytes<F> + row * row_bytes<F>;
}

template <class Ptr>
INK_LAYOUT uint32_t le16(Ptr p) {
#if defined(__HIP_DEVICE_COMPILE__)
    uint16_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return uint32_t(v);
#elif defined(__CUDA_ARCH__)
    return uint32_t(*reinterpret_cast<const uint16_t *>(p));
#else
    return uint32_t(p[0]) | uint32_t(p[1]) << 8;
#endif
}

template <class Ptr>
INK_LAYOUT uint32_t le32(Ptr p) {
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
#else
    return le16(p) | le16(p + 2) << 16;
#endif
}

INK_LAYOUT uint32_t signed_octet_mask(uint32_t bits) {
    // The format stores seven bits and makes the high bit their parity.
#if defined(__CUDA_ARCH__)
    const auto parity = uint32_t(__popc(bits)) & 1u;
#else
    const auto parity = uint32_t(__builtin_popcount(bits)) & 1u;
#endif
    return bits | parity << 7;
}

struct Octet {
    uint32_t grid;
    uint32_t signs;
    uint32_t twice_scale;
};

template <Format F, class Ptr>
INK_LAYOUT Octet unpack(Ptr block, uint32_t octet) {
    const auto group = octet / 4;
    const auto within = octet % 4;
    if constexpr (F == Format::iq2_xxs || F == Format::iq3_xxs) {
        const auto meta_ptr = F == Format::iq2_xxs ? block + 6 + group * 8 : block + 66 + group * 4;
        const uint32_t meta = le32(meta_ptr);
        const auto index = F == Format::iq2_xxs ? block[2 + group * 8 + within] : le16(block + 2 + 2 * octet);
        return {index, signed_octet_mask((meta >> (7 * within)) & 127), 1 + 2 * (meta >> 28)};
    } else {
        const uint32_t scale = (block[block_bytes<F> - 8 + group] >> (within / 2 * 4)) & 15;
        if constexpr (F == Format::iq2_xs) {
            const uint32_t code = le16(block + 2 + 2 * octet);
            return {code & 511, signed_octet_mask(code >> 9), 1 + 2 * scale};
        } else {
            const uint32_t high = (block[66 + group] >> (2 * within)) & 3;
            return {block[2 + octet] | (high << 8), block[34 + octet], 1 + 2 * scale};
        }
    }
}

template <Format F>
INK_LAYOUT float scale(float signed_block_scale, uint32_t twice_scale) {
    return signed_block_scale * (float(twice_scale) * (F == Format::iq3_xxs ? 0.25f : 0.125f));
}

INK_LAYOUT int level(uint32_t grid_half, uint32_t signs, uint32_t lane) {
    const int magnitude = int((grid_half >> (8 * (lane % 4))) & 255);
    return (signs >> lane) & 1 ? -magnitude : magnitude;
}
constexpr uint32_t hidden = width / 2;

enum class Down { nvfp4, iq4_nl, q2_0 };

template <Down F>
constexpr uint32_t down_block_cols = F == Down::iq4_nl ? 32 : 64;

template <Down F>
constexpr uint32_t down_block_bytes = F == Down::nvfp4 ? 36 : 18;

template <Down F>
constexpr uint32_t down_row_bytes = hidden / down_block_cols<F> * down_block_bytes<F>;

template <class Ptr>
INK_LAYOUT uint32_t nvfp4_code(Ptr b, uint32_t col) {
    const uint8_t packed = b[4 + (col / 16) * 8 + col % 8];
    return (packed >> ((col % 16) / 8 * 4)) & 15;
}

INK_LAYOUT float nvfp4_scale(uint8_t bits) {
    if (bits == 0x7f) return 0.0f;
    const uint32_t exp = (bits >> 3) & 15u;
    const uint32_t mantissa = bits & 7u;
    if (!exp) return float(mantissa) * (1.0f / 1024.0f);
    // Exact IEEE-754 representation of ldexpf(float(8 + mantissa), int(exp) - 11):
    // exponent = exp + 119 in [120..134] (always normal).
    const uint32_t fbits = ((exp + 119u) << 23) | (mantissa << 20);
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return __uint_as_float(fbits);
#else
    float out;
    memcpy(&out, &fbits, sizeof(out));
    return out;
#endif
}

INK_LAYOUT int nvfp4_level(uint32_t code) {
    // Twice the E2M1 magnitude; nvfp4_scale includes the reciprocal factor.
    // Magnitudes for 0..7 are {0, 1, 2, 3, 4, 6, 8, 12}; bit 3 negates (-0 == 0).
    const int mag = int((0x0c08060403020100ull >> ((code & 7u) * 8u)) & 0xffu);
    return (code & 8u) ? -mag : mag;
}

template <class Ptr>
INK_LAYOUT int q2_0_level(Ptr b, uint32_t i) {
    return int((b[2 + i / 4] >> (2 * (i % 4))) & 3) - 1;
}

template <class Ptr>
INK_LAYOUT uint32_t iq4_nl_code(Ptr b, uint32_t col) {
    return (b[2 + col % 16] >> (col / 16 * 4)) & 15;
}

struct PostOffsets {
    uint32_t history, convw, residual, out;
};
static_assert(sizeof(PostOffsets) == 16);

INK_LAYOUT bool valid_route(float id) {
    return id >= 0 && id < experts && truncf(id) == id;
}

template <uint32_t Stride>
INK_LAYOUT bool routed_fold(const float *scales, const float *values, const float *routes,
                           float &sum) {
    sum = 0.0f;
    bool valid = true;
    #if defined(__HIPCC__) || defined(__CUDACC__)
    #pragma unroll
    #endif
    for (uint32_t s = 0; s < slots; ++s) {
        const float id = routes[s];
        valid &= valid_route(id);
        for (uint32_t p = 0; p < s; ++p) valid &= id != routes[p];
        if (!valid) continue;
        const float d = values[s * Stride];
        const float weighted = (scales ? d * scales[uint32_t(id)] : d) * routes[slots + s];
        sum = s == 0 ? weighted : sum + weighted;
    }
    return valid & isfinite(sum);
}

struct Tile {
    uint32_t expert, first, count;
};
static_assert(sizeof(Tile) == 12 && alignof(Tile) == 4);

struct ExpertAddress {
    uint64_t gu;
    uint64_t down;
};
static_assert(sizeof(ExpertAddress) == 16 && alignof(ExpertAddress) == 8);

}  // namespace ink_routed_gu
#undef INK_LAYOUT
