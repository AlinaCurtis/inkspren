// SPDX-License-Identifier: GPL-3.0-or-later
// Eris, Inkling Engine 4be5bed685e937e4cb6f0143bb17afa5cb51a763,
// src/batch_opt.metal page summary math and score sources; native adaptation.
#pragma once

#include "paged_attention.h"
#include "wht_pool_device.h"

namespace ink_wht_sparse {
namespace pool = ink_wht_pool;
constexpr uint subblocks = 8, subgroup = 16, page_rows = 128, max_top = 128;
constexpr float pin_score = 1e20f;

struct alignas(16) Quest {
    int8_t k_min[HD], k_max[HD], k_mean[HD], v_mean[HD];
    ink_f16 sc_kmin, sc_kmax, sc_kmean, sc_vmean;
    uint count, page_id;
};
struct alignas(16) Wht2 {
    uint k_sk[subblocks][8], k_mean4[16], v_mean4[16];
    ink_f16 sc_sk[subblocks], sc_kmean, sc_vmean;
    uint count, page_id, pad0;
};
static_assert(sizeof(Quest) == 528 && offsetof(Quest, count) == 520);
static_assert(sizeof(Wht2) == 416 && offsetof(Wht2, count) == 404);

__device__ inline float coord(const uint32_t *codes, const ink_f16 *scales,
                             pool::Layout l, uint g, uint t, uint d, bool v) {
    const uint bits = v ? pool::value_bits(l.mode) : pool::key_bits(l.mode);
    return pool::unpack(codes + l.word(0, 0, g, v, t), ink_from_f16(scales[l.scale(0, 0, g, v, t)]), bits, d);
}

__device__ inline void quest_vector(float x, int8_t *q, ink_f16 *out_scale, uint d, float *scratch) {
    const float m = tg_max(fabsf(x), scratch, d >> 5, d & 31, 4);
    const float scale = max(m / 127.0f, 1e-7f);
    q[d] = int8_t(clamp(int(rintf(x / scale)), -127, 127));
    if (d == 0) *out_scale = ink_to_f16(scale);
}

__device__ inline void summarize(Quest &out, const uint32_t *codes, const ink_f16 *scales,
                                 pool::Layout l, uint count, uint page, uint g, uint d, float *scratch,
                                 bool = false) {
    float mn = 1e30f, mx = -1e30f, sum = 0.f, vs = 0.f;
    for (uint t = 0; t < count; ++t) {
        const float k = coord(codes, scales, l, g, t, d, false);
        mn = min(mn, k); mx = max(mx, k); sum += k;
        vs += coord(codes, scales, l, g, t, d, true);
    }
    const float inv = 1.f / float(count);
    quest_vector(mn, out.k_min, &out.sc_kmin, d, scratch);
    quest_vector(mx, out.k_max, &out.sc_kmax, d, scratch);
    quest_vector(sum * inv, out.k_mean, &out.sc_kmean, d, scratch);
    quest_vector(vs * inv, out.v_mean, &out.sc_vmean, d, scratch);
    if (d == 0) { out.count = count; out.page_id = page; }
}

__device__ inline void summarize(Wht2 &out, const uint32_t *codes, const ink_f16 *scales,
                                 pool::Layout l, uint count, uint page, uint g, uint d, float *scratch,
                                 bool grid16 = false) {
    pool::Wave32 wave;
    const uint sub_rows = l.page_rows / subblocks;
    float ks = 0.f, vs = 0.f;
    for (uint s = 0; s < subblocks; ++s) {
        const uint begin = s * sub_rows, end = min(count, begin + sub_rows);
        if (end > begin) {
            float sub_sum = 0.f;
            for (uint t = begin; t < end; ++t) sub_sum += coord(codes, scales, l, g, t, d, false);
            ks += sub_sum;
            pool::pack(wave, sub_sum / float(end - begin), 2, d, scratch, out.k_sk[s], out.sc_sk+s);
        } else {
            if ((d & 15u) == 0) out.k_sk[s][d >> 4] = 0;
            if (d == 0) out.sc_sk[s] = ink_to_f16(0);
        }
    }
    for (uint t = 0; t < count; ++t) vs += coord(codes, scales, l, g, t, d, true);
    const float inv = 1.f / float(count);
    pool::pack(wave, ks * inv, 4, d, scratch, out.k_mean4, &out.sc_kmean, grid16);
    pool::pack(wave, vs * inv, 4, d, scratch, out.v_mean4, &out.sc_vmean, grid16);
    if (d == 0) { out.count = count; out.page_id = page; out.pad0 = 0; }
}

// Lever 28 (INK_KV4_SCORER=kmeans, PAGE_SCORER.md): the page's 128 keys in 8 k-means clusters
// instead of 8 contiguous 16-row sub-block means. Clusters 0-3 take the Wht2 sketch's place
// (k_sk as 4 x 16 words of 4-bit codes; sc_sk[0..3] their scales, sc_sk[4..7] ln of their
// row counts, -inf when empty); clusters 4-7 live in a KmHigh in a second per-slot buffer.
// Centroids, values, count and page id stay where the fold reads them.
constexpr uint km_clusters = 8, km_iters = 10;
struct alignas(16) KmHigh {
    uint codes[4][16];
    ink_f16 sc[4], logn[4];
};
static_assert(sizeof(KmHigh) == 272);

// Shared state of one block's k-means: the page's 4-bit key codes per row (rows padded to 33
// words so a thread per row reads conflict-free), their row scales, the centroids, and the
// row assignments and cluster sizes.
struct KmScratch {
    int8_t code[page_rows][132];
    float row_scale[page_rows];
    float centre[km_clusters][HD];
    uint8_t assign[page_rows];
    uint count[km_clusters];
};

// Lloyd's k-means over the page's rotated 4-bit keys, started from the 8 contiguous 16-row
// sub-block means (today's sketch). 128 threads, one per row in the assignment step and one per
// dimension in the update step; ties go to the lower cluster; an empty cluster keeps its centre
// and gets ln 0 = -inf. Writes clusters 0-3 into `lo`'s sketch and 4-7 into `hi`.
__device__ inline void summarize_kmeans(Wht2 &lo, KmHigh &hi, const uint32_t *codes,
                                        const ink_f16 *scales, pool::Layout l, uint count, uint g,
                                        uint d, float *scratch, KmScratch &s) {
    pool::Wave32 wave;
    for (uint t = 0; t < page_rows; ++t) {
        int c = 0;
        if (t < count) {
            const uint32_t *w = codes + l.word(0, 0, g, false, t);
            c = int((w[d >> 3] >> ((d & 7u) * 4u)) & 0xFu) - 8;
        }
        s.code[t][d] = int8_t(c);
    }
    {
        const uint t = d;
        s.row_scale[t] = t < count ? ink_from_f16(scales[l.scale(0, 0, g, false, t)]) : 0.f;
    }
    const uint sub_rows = page_rows / km_clusters;
    __syncthreads();
    for (uint c = 0; c < km_clusters; ++c) {
        const uint begin = c * sub_rows, end = min(count, begin + sub_rows);
        float sum = 0.f;
        for (uint t = begin; t < end; ++t) sum += float(s.code[t][d]) * s.row_scale[t];
        s.centre[c][d] = end > begin ? sum / float(end - begin) : 0.f;
        if (d == 0) s.count[c] = end > begin ? end - begin : 0;
    }
    __syncthreads();
    for (uint it = 0; it < km_iters; ++it) {
        // assignment: thread d owns row d
        if (d < count) {
            float dist[km_clusters];
            #pragma unroll
            for (uint c = 0; c < km_clusters; ++c) dist[c] = 0.f;
            const float rs = s.row_scale[d];
            const auto *row = reinterpret_cast<const char4 *>(s.code[d]);
            for (uint w = 0; w < HD / 4; ++w) {
                const char4 q4 = row[w];
                const float x[4] = {float(q4.x) * rs, float(q4.y) * rs, float(q4.z) * rs, float(q4.w) * rs};
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    #pragma unroll
                    for (uint c = 0; c < km_clusters; ++c) {
                        const float e = x[j] - s.centre[c][4 * w + j];
                        dist[c] = fmaf(e, e, dist[c]);
                    }
                }
            }
            uint best = 0;
            #pragma unroll
            for (uint c = 1; c < km_clusters; ++c) if (dist[c] < dist[best]) best = c;
            s.assign[d] = uint8_t(best);
        }
        __syncthreads();
        // update: thread d owns dimension d
        float sum[km_clusters];
        uint n[km_clusters];
        #pragma unroll
        for (uint c = 0; c < km_clusters; ++c) { sum[c] = 0.f; n[c] = 0; }
        for (uint t = 0; t < count; ++t) {
            const uint a = s.assign[t];
            const float x = float(s.code[t][d]) * s.row_scale[t];
            #pragma unroll
            for (uint c = 0; c < km_clusters; ++c) {
                sum[c] += a == c ? x : 0.f;
                n[c] += a == c ? 1u : 0u;
            }
        }
        #pragma unroll
        for (uint c = 0; c < km_clusters; ++c) {
            if (n[c] > 0) s.centre[c][d] = sum[c] / float(n[c]);
        }
        if (d == 0) {
            #pragma unroll
            for (uint c = 0; c < km_clusters; ++c) s.count[c] = n[c];
        }
        __syncthreads();
    }
    for (uint c = 0; c < km_clusters; ++c) {
        uint32_t *words = c < 4 ? &lo.k_sk[0][0] + 16 * c : hi.codes[c - 4];
        ink_f16 *scale = c < 4 ? lo.sc_sk + c : hi.sc + (c - 4);
        pool::pack(wave, s.centre[c][d], 4, d, scratch, words, scale);
    }
    if (d < km_clusters) {
        const float ln = s.count[d] > 0 ? logf(float(s.count[d])) : -INFINITY;
        if (d < 4) lo.sc_sk[4 + d] = ink_to_f16(ln);
        else hi.logn[d - 4] = ink_to_f16(ln);
    }
}

__device__ inline float quest_score(const Quest &s, const float *q, const float *sink, uint lane) {
    const float mn = ink_from_f16(s.sc_kmin), mx = ink_from_f16(s.sc_kmax);
    float best = -INFINITY;
    for (uint h = 0; h < 3; ++h) {
        float x = 0;
        for (uint i = 0; i < 4; ++i) {
            const uint d = 4*lane+i;
            const float v = q[h*HD+d];
            x += max(v * (mn*s.k_min[d]), v * (mx*s.k_max[d]));
        }
        best = max(best, simd_sum(x) - sink[h]);
    }
    return best;
}

__device__ inline float sketch_score(const Wht2 &s, const float *q, const float *sink, uint lane) {
    const uint sb = lane >> 2, d0 = (lane & 3u) * 32;
    const float scale = ink_from_f16(s.sc_sk[sb]);
    float best = -INFINITY;
    if (scale > 0.f) {
        for (uint h = 0; h < 3; ++h) {
            float x = 0;
            for (uint i = 0; i < 32; ++i) {
                const uint d = d0+i;
                x += q[h*HD+d] * pool::unpack(s.k_sk[sb], 1.f, 2, d);
            }
            // Four lanes per sketch; all four have the same scale and validity.
            x += ink_subwarp_xor<4>(x, 1);
            x += ink_subwarp_xor<4>(x, 2);
            best = max(best, x*scale - sink[h]);
        }
    }
    return simd_max(best);
}

__device__ inline float centroid(const Quest &s, uint d, bool v) {
    return v ? float(s.v_mean[d]) * ink_from_f16(s.sc_vmean)
             : float(s.k_mean[d]) * ink_from_f16(s.sc_kmean);
}
__device__ inline float centroid(const Wht2 &s, uint d, bool v) {
    return pool::unpack(v ? s.v_mean4 : s.k_mean4, ink_from_f16(v ? s.sc_vmean : s.sc_kmean), 4, d);
}

__device__ inline uint order(float x) {
    const auto bits = as_type<uint>(x);
    return bits ^ ((bits >> 31) ? UINT32_MAX : 0x80000000u);
}
} // namespace ink_wht_sparse
