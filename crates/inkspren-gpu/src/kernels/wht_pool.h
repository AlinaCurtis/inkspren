// SPDX-License-Identifier: GPL-3.0-or-later
// Eris, Inkling Engine 4be5bed685e937e4cb6f0143bb17afa5cb51a763,
// src/batch_opt.metal (KV256k pool). Adapted for wave32 GPU kernels, 2026-11-28.
#pragma once

#include <cstdint>

namespace ink_wht_pool {
constexpr uint32_t width = 128, kv_heads = 8;

// Engine pool codes, not the IKV1 disk codec.
enum class Mode : uint32_t { K2V2 = 2, K3V2 = 3, KV4 = 4, KV3 = 33 };

#if defined(__HIPCC__) || defined(__CUDACC__)
#define INK_WHT_INLINE __host__ __device__ inline
#define INK_WHT_BLOCK __device__ inline
#else
#define INK_WHT_INLINE inline
#define INK_WHT_BLOCK inline
#endif

INK_WHT_INLINE constexpr uint32_t key_bits(Mode mode) {
    return mode == Mode::KV4 ? 4u : (mode == Mode::K3V2 || mode == Mode::KV3 ? 3u : 2u);
}

INK_WHT_INLINE constexpr uint32_t value_bits(Mode mode) {
    return mode == Mode::KV4 ? 4u : (mode == Mode::KV3 ? 3u : 2u);
}

struct Layout {
    uint32_t page_rows, pool_pages;
    Mode mode;

    INK_WHT_INLINE constexpr uint64_t vectors_per_plane() const { return uint64_t(kv_heads) * page_rows; }
    INK_WHT_INLINE constexpr uint64_t words_per_page() const {
        return 4u * (key_bits(mode) + value_bits(mode)) * vectors_per_plane();
    }
    INK_WHT_INLINE constexpr uint64_t scales_per_page() const { return 2u * vectors_per_plane(); }
    INK_WHT_INLINE constexpr uint64_t payload_bytes_per_page() const {
        return 4u * words_per_page() + 2u * scales_per_page();
    }
    INK_WHT_INLINE constexpr uint64_t physical_page(uint32_t slot, uint32_t page) const {
        return uint64_t(slot) * pool_pages + page;
    }
    INK_WHT_INLINE constexpr uint64_t scale(uint32_t slot, uint32_t page, uint32_t head,
                                             bool value, uint32_t row) const {
        return (2u * physical_page(slot, page) + uint32_t(value)) * vectors_per_plane()
            + uint64_t(head) * page_rows + row;
    }
    INK_WHT_INLINE constexpr uint64_t word(uint32_t slot, uint32_t page, uint32_t head,
                                            bool value, uint32_t row) const {
        const uint64_t at = uint64_t(head) * page_rows + row;
        const uint64_t k = 4u * key_bits(mode), v = 4u * value_bits(mode);
        return physical_page(slot, page) * words_per_page()
            + (value ? k * vectors_per_plane() + at * v : at * k);
    }
};
static_assert(sizeof(Layout) == 12);

INK_WHT_INLINE float sign(uint32_t layer_visit, uint32_t head, uint32_t dim) {
    uint32_t h = (layer_visit * 2654435761u) ^ (head * 2246822519u) ^ (dim * 3266489917u);
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    return (h & 1u) ? -1.0f : 1.0f;
}

INK_WHT_INLINE float unpack(const uint32_t *words, float scale, uint32_t bits, uint32_t dim) {
    constexpr float lm2[] = {-1.5104176f, -0.45278004f, 0.45278004f, 1.5104176f};
    constexpr float lm3[] = {-2.1519456f, -1.3439093f, -0.7560053f, -0.24509418f,
                              0.24509418f, 0.7560053f, 1.3439093f, 2.1519456f};
    if (bits == 4u) {
        return float(int((words[dim >> 3] >> ((dim & 7u) * 4u)) & 0xFu) - 8) * scale;
    }
    if (bits == 3u) {
        const uint32_t chunk = dim >> 5, bit = dim & 31u;
        const uint32_t q = ((words[chunk] >> bit) & 1u)
                         | (((words[4u + chunk] >> bit) & 1u) << 1)
                         | (((words[8u + chunk] >> bit) & 1u) << 2);
        return lm3[q] * scale;
    }
    return lm2[(words[dim >> 4] >> ((dim & 15u) * 2u)) & 3u] * scale;
}

// Ops supplies the wave32 collectives; these blocks require 128 uniformly active lanes.
template <class Ops>
INK_WHT_BLOCK float transform(Ops &op, float x, uint32_t dim, float *scratch) {
    const uint32_t lane = dim & 31u;
    for (uint32_t stride = 1; stride < 32; stride <<= 1) {
        const float other = op.xor_lane(x, stride);
        x = (lane & stride) ? other - x : x + other;
    }
    scratch[dim] = x;
    op.sync();
    const float a0 = scratch[lane], a1 = scratch[32u + lane];
    const float a2 = scratch[64u + lane], a3 = scratch[96u + lane];
    const float b0 = a0 + a1, b1 = a0 - a1, b2 = a2 + a3, b3 = a2 - a3;
    const uint32_t wave = dim >> 5;
    const float r = wave == 0 ? b0 + b2 : wave == 1 ? b1 + b3 : wave == 2 ? b0 - b2 : b1 - b3;
    op.sync();
    return r * 0.08838834764831845f;
}

// KV4 format v2 (lever 22): 4-bit codes use all 16 levels, -8..7. The step fits the row's
// one-sided extremes, 0.88 * max(max/7, -min/8): the larger end clips by 12 %, either sign. The
// decoders are unchanged ((c - 8) * scale); only the encoder differs.
constexpr float grid16_clip = 0.88f;

template <class Ops>
INK_WHT_BLOCK void pack(Ops &op, float val, uint32_t bits, uint32_t dim, float *partials,
                         uint32_t *words, typename Ops::Half *scale, bool grid16 = false) {
    const uint32_t wave = dim >> 5, lane = dim & 31u;
    const float stat = bits == 4u
        ? op.wave_max(grid16 ? op.max(val * (1.0f / 7.0f), val * (-1.0f / 8.0f)) : op.abs(val))
        : op.wave_sum(val * val);
    if (lane == 0) partials[wave] = stat;
    op.sync();
    const float amax = op.max(op.max(partials[0], partials[1]), op.max(partials[2], partials[3]));
    const float sc = bits == 4u
        ? op.max(grid16 ? amax * grid16_clip : amax / 7.0f, 1e-7f)
        : op.max(op.sqrt((partials[0] + partials[1] + partials[2] + partials[3]) * (1.0f / 128.0f)), 1e-7f);
    const float u = val / sc;
    if (bits == 3u) {
        const uint32_t q = (u >= -1.7479275f) + (u >= -1.0499573f) + (u >= -0.5005497f)
                         + (u >= 0.0f) + (u >= 0.5005497f) + (u >= 1.0499573f) + (u >= 1.7479275f);
        for (uint32_t b = 0; b < 3; ++b) {
            const uint32_t mask = op.ballot((q >> b) & 1u);
            if (lane == 0) words[b * 4 + wave] = mask;
        }
    } else {
        const uint32_t elements = 32u / bits;
        const uint32_t q = bits == 4u
            ? uint32_t((grid16 ? op.clip_code16(int(op.round_even(u))) : op.clip_code(int(op.round_even(u)))) + 8)
            : uint32_t((u >= -0.9815988f) + (u >= 0.0f) + (u >= 0.9815988f));
        uint32_t w = q << ((dim & (elements - 1u)) * bits);
        for (uint32_t stride = 1; stride < elements; stride <<= 1) w |= op.xor_lane(w, stride);
        if ((dim & (elements - 1u)) == 0) words[dim / elements] = w;
    }
    if (dim == 0) *scale = op.to_half(sc);
    op.sync();
}

#undef INK_WHT_BLOCK
#undef INK_WHT_INLINE
} // namespace ink_wht_pool
