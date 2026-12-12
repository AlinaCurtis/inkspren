// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "gpu_compat.h"
#include "wht_pool.h"

namespace ink_wht_pool {
struct Wave32 {
    using Half = ink_f16;

    template <class T> __device__ T xor_lane(T value, uint32_t stride) {
        return ink_shfl_xor32(value, stride);
    }
    __device__ void sync() { __syncthreads(); }
    __device__ float wave_max(float x) {
        #pragma unroll
        for (uint32_t s = 1; s < 32; s <<= 1) x = max(x, xor_lane(x, s));
        return x;
    }
    __device__ float wave_sum(float x) {
        #pragma unroll
        for (uint32_t s = 1; s < 32; s <<= 1) x += xor_lane(x, s);
        return x;
    }
    __device__ uint32_t ballot(uint32_t x) { return uint32_t(ink_ballot32(int(x))); }
    __device__ float abs(float x) { return fabsf(x); }
    __device__ float max(float a, float b) { return fmaxf(a, b); }
    __device__ float sqrt(float x) { return sqrtf(x); }
    __device__ float round_even(float x) { return rintf(x); }
    __device__ int clip_code(int x) { return x < -7 ? -7 : x > 7 ? 7 : x; }
    __device__ int clip_code16(int x) { return x < -8 ? -8 : x > 7 ? 7 : x; }
    __device__ Half to_half(float x) { return ink_to_f16(x); }
};
} // namespace ink_wht_pool
