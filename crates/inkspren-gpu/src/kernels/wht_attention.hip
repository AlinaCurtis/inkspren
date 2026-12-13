// SPDX-License-Identifier: GPL-3.0-or-later
// Multi-page WHT attention adapted from Eris, Inkling Engine
// batch_opt.metal k_attn_wht_chunk and k_attn_sparse_wht_b
// 4be5bed685e937e4cb6f0143bb17afa5cb51a763, 2026-11-28.
#include "paged_attention.h"
#include "kv8_device.h"
#include "wht_sparse.h"

namespace {
namespace pool = ink_wht_pool;
static_assert(NKV == pool::kv_heads && HD == pool::width);
namespace sp = ink_wht_sparse;
constexpr uint page_rows = sp::page_rows;

struct WhtArgs {
    PagedArgs chunk;
    uint visit, mode, page_start, valid_rows, first_row, row_count;
    // KV4 format v2 (lever 22, INK_KV4_V2): bit 0, the 16-level clipped grid (wht_pool.h);
    // bit 1, mean-centred keys: `mu` holds each visit's rotated mean key, [visit][NKV][HD] FP32,
    // subtracted before packing; k_wht_query folds q.mu into the sink.
    uint v2;
    WideWords mu;
};
static_assert(sizeof(WhtArgs) == 736 && alignof(WhtArgs) == 4);
constexpr uint v2_grid = 1u, v2_center = 2u;
// Lever 28 (INK_KV4_SCORER=kmeans): pages carry k-means cluster sketches (sp::summarize_kmeans)
// and the selector scores them by log-sum-exp. Shares the format-flags word with KV4 v2.
constexpr uint v2_kmeans = 4u;
// INK_KV4_SCORER=lse: today's WHT2 sketch, scored by log-sum-exp instead of max.
constexpr uint v2_lse = 8u;

__device__ inline const float *mean_key(const WhtArgs &a, uint g) {
    return reinterpret_cast<const float *>(a.mu.value()) + (size_t(a.visit) * NKV + g) * HD;
}

struct SparseArgs {
    WhtArgs base;
    WideWords summary, work, pins, counters;
    uint style, far, top, words;
    // Nonzero (INK_KV4_SHARE_SELECT, lever 18): the masks live here, [group][KV head][words],
    // in a store shared by a looped layer's passes; zero: after each scores row in `work`.
    WideWords masks;
    // v2_kmeans (lever 28): the slot's sp::KmHigh entries, [page][KV head]; zero otherwise.
    WideWords km;
};
static_assert(sizeof(SparseArgs) == 800 && alignof(SparseArgs) == 4);

struct FoldArgs {
    SparseArgs sparse;
    WideWords table, partial;
    uint page_width, tiles, begin, end, emit;
    // Nonzero: `table` holds one frame per (page, KV head), `[page - begin][g]`; zero: one per page.
    uint head_table;
};
static_assert(sizeof(FoldArgs) == 840 && alignof(FoldArgs) == 4);

// Exact-recent hybrid: the native paged splits are reduced into an external
// [row][head][HD+2] buffer while A.part_off is reused for the far fold's packed state.
struct RecentArgs {
    PagedArgs chunk;
    WideWords recent;
    uint visit;      // pool slot; the save pass ignores it
};
static_assert(sizeof(RecentArgs) == 712 && alignof(RecentArgs) == 4);

__device__ inline uint *score_for(SparseArgs a, uint group, uint g) {
    return reinterpret_cast<uint *>(a.work.value()) + (size_t(group) * NKV + g) * (a.far + a.words);
}

__device__ inline uint *mask_for(SparseArgs a, uint group, uint g) {
    if (a.masks.value() != 0)
        return reinterpret_cast<uint *>(a.masks.value()) + (size_t(group) * NKV + g) * a.words;
    return score_for(a, group, g) + a.far;
}

template<class Summary>
__device__ void make_summary(const SparseArgs a, const half *kv, float *scratch,
                             sp::KmScratch *km = nullptr) {
    const auto l = pool::Layout{page_rows, 1, pool::Mode(a.base.mode)};
    const auto *code = reinterpret_cast<const uint *>(kv);
    const auto *scale = reinterpret_cast<const ink_f16 *>(code + l.words_per_page());
    const uint pg = a.base.page_start / page_rows, g = blockIdx.x;
    const auto sums = reinterpret_cast<Summary *>(a.summary.value());
    sp::summarize(sums[pg*NKV+g], code, scale, l, a.base.valid_rows, pg, g, threadIdx.x, scratch,
                  (a.base.v2 & v2_grid) != 0);
    if constexpr (std::is_same_v<Summary, sp::Wht2>) {
        if ((a.base.v2 & v2_kmeans) && km) {
            __syncthreads();
            auto *high = reinterpret_cast<sp::KmHigh *>(a.km.value());
            sp::summarize_kmeans(sums[pg*NKV+g], high[pg*NKV+g], code, scale, l, a.base.valid_rows,
                                 g, threadIdx.x, scratch, *km);
        }
    }
}

__device__ inline pool::Layout layout(uint mode) { return {page_rows, 1, pool::Mode(mode)}; }

__device__ inline ink_f16 *scales(half *page, pool::Layout l) {
    return reinterpret_cast<ink_f16 *>(reinterpret_cast<uint32_t *>(page) + l.words_per_page());
}

__device__ inline float4 read4(half *page, pool::Layout l, uint row, uint head, uint dim, bool value) {
    const auto bits = value ? pool::value_bits(l.mode) : pool::key_bits(l.mode);
    const auto *words = reinterpret_cast<const uint32_t *>(page) + l.word(0, 0, head, value, row);
    const float sc = ink_from_f16(scales(page, l)[l.scale(0, 0, head, value, row)]);
    return make_float4(pool::unpack(words, sc, bits, dim), pool::unpack(words, sc, bits, dim + 1),
                       pool::unpack(words, sc, bits, dim + 2), pool::unpack(words, sc, bits, dim + 3));
}

struct Fold {
    float4 q[3][HD / 4];
    float4 rel[3][NREL / 4];
    float m[4][3], l[4][3];
    float4 o[4][3][HD / 4];
};
} // namespace

// Normalize Q and relative projections exactly once per query. K/V inputs have
// already been normalized by the native convolution and cache prepare pass.
INK_KERNEL(k_wht_query) {
    const auto a = arg<WhtArgs>(packed_args);
    const auto &c = a.chunk;
    const auto &d = c.attn;
    const uint tid = threadIdx.x, g = blockIdx.y, row = blockIdx.x;
    const uint lane = tid & 31u, sg = tid >> 5;
    const float *qc = reinterpret_cast<const float *>(PB + d.qclip_w);
    const float *rc = reinterpret_cast<const float *>(PB + d.relclip_w);
    float *act = c.arena(A, row);
    __shared__ float reduce[4], scratch[HD];
    pool::Wave32 wave;
    for (uint h = 0; h < 3; ++h) {
        const uint qi = (g * 3 + h) * HD + tid;
        const float q = act[d.q_off + qi] * qc[qi];
        const float ss = tg_sum(q * q, reduce, sg, lane, 4);
        const float f = clamp(QK_CLIP / (sqrtf(ss) + 1e-6f), 0.0f, 1.0f) * c.tau[row] * 0.08838834764831845f;
        const float qr = pool::transform(wave, pool::sign(a.visit, g, tid) * (q * f), tid, scratch);
        const float qh = ink_from_f16(ink_to_f16(qr));
        act[d.q_off + qi] = qh;
        if (a.v2 & v2_center) {
            // Pages hold k - mu: q.k - sink = q.(k - mu) - (sink - q.mu). Every page reader runs
            // after this kernel and reads the sink from here; exact recent rows ran before it.
            const float dc = tg_sum(qh * mean_key(a, g)[tid], reduce, sg, lane, 4);
            if (tid == 0) act[d.sink_off + g * 3 + h] -= dc;
        }
    }
    const uint h = tid / NREL, i = tid % NREL;
    const uint ci = (g * 3 + h) * NREL + i;
    const float r = h < 3 ? act[d.r_off + ci] * rc[ci] : 0.0f;
    float ss = r * r;
    for (uint s = 1; s < NREL; s <<= 1) ss += simd_shuffle_xor(ss, s);
    if (h < 3) act[d.r_off + ci] = r * clamp(REL_CLIP / (sqrtf(ss) + 1e-6f), 0.0f, 1.0f) * c.tau[row];
}

// Move one complete 128-row page of already normalized native head-strided FP16 or KV8 K/V
// into the pool: the slot's sign seasoning and WHT rotation are applied exactly as the
// append path would, so folds and summaries read imported pages like any other page.
extern "C" __global__ void k_wht_import_page(const half *source, half *target, uint visit,
                                             size_t k_base, size_t v_base, size_t head_stride,
                                             uint kv8, uint v2, const float *mu) {
    const uint row = blockIdx.x, g = blockIdx.y, tid = threadIdx.x;
    const auto l = pool::Layout{page_rows, 1, pool::Mode::KV4};
    auto *codes = reinterpret_cast<uint32_t *>(target);
    auto *sc = scales(target, l);
    __shared__ float scratch[HD], reduce[4];
    pool::Wave32 wave;
    const size_t row_words = kv8 ? (HD / 2) : HD;
    const size_t row_at = size_t(g) * head_stride + size_t(row) * row_words;
    for (bool value : {false, true}) {
        const half *src_row = source + (value ? v_base : k_base) + row_at;
        float x;
        if (kv8) {
            const auto *p = ink_kv8::row(src_row);
            x = float(p[tid]) * ink_kv8::scale(ink_kv8::stored_code(p));
        } else {
            x = __half2float(src_row[tid]);
        }
        float rot = pool::transform(wave, x * pool::sign(visit, g, tid), tid, scratch);
        if (!value && (v2 & v2_center)) rot -= mu[(size_t(visit) * NKV + g) * HD + tid];
        const uint bits = value ? pool::value_bits(l.mode) : pool::key_bits(l.mode);
        pool::pack(wave, rot, bits, tid, reduce, codes + l.word(0, 0, g, value, row),
                   sc + l.scale(0, 0, g, value, row), (v2 & v2_grid) != 0);
    }
}

// Per-head Wht2 sketch of the freshly imported page, keyed by its logical page id. With
// v2_kmeans the k-means clusters replace the sketch; `km` holds the slot's KmHigh entries.
extern "C" __global__ void k_wht_import_summary(const half *page, void *summary, uint logical_page,
                                                uint v2, void *km) {
    const auto l = pool::Layout{page_rows, 1, pool::Mode::KV4};
    const auto *code = reinterpret_cast<const uint *>(page);
    const auto *scale = reinterpret_cast<const ink_f16 *>(code + l.words_per_page());
    auto *sums = reinterpret_cast<sp::Wht2 *>(summary);
    __shared__ float scratch[4];
    __shared__ sp::KmScratch kms;
    sp::summarize(sums[logical_page * NKV + blockIdx.x], code, scale, l, page_rows,
                  logical_page, blockIdx.x, threadIdx.x, scratch, (v2 & v2_grid) != 0);
    if ((v2 & v2_kmeans) && km) {
        __syncthreads();
        auto *high = reinterpret_cast<sp::KmHigh *>(km);
        sp::summarize_kmeans(sums[logical_page * NKV + blockIdx.x], high[logical_page * NKV + blockIdx.x],
                             code, scale, l, page_rows, blockIdx.x, threadIdx.x, scratch, kms);
    }
}

namespace {
__device__ __forceinline__ void append_row(const WhtArgs &a, float *A, half *page,
                                            uint i, uint row, float *scratch, float *reduce) {
    const uint tid = threadIdx.x, g = blockIdx.y;
    const auto l = layout(a.mode);
    const float *act = a.chunk.arena(A, i);
    auto *codes = reinterpret_cast<uint32_t *>(page);
    auto *sc = scales(page, l);
    pool::Wave32 wave;
    for (bool value : {false, true}) {
        const uint offset = value ? a.chunk.attn.v_off : a.chunk.attn.k_off;
        const uint bits = value ? pool::value_bits(l.mode) : pool::key_bits(l.mode);
        const float x = act[offset + g * HD + tid] * pool::sign(a.visit, g, tid);
        float rot = pool::transform(wave, x, tid, scratch);
        if (!value && (a.v2 & v2_center)) rot -= mean_key(a, g)[tid];
        pool::pack(wave, rot, bits, tid, reduce, codes + l.word(0, 0, g, value, row),
                   sc + l.scale(0, 0, g, value, row), (a.v2 & v2_grid) != 0);
    }
}
} // namespace

#ifdef INK_WHT_TEST_REFERENCE
INK_KERNEL(k_wht_append) {
    const auto a = arg<WhtArgs>(packed_args);
    const uint i = blockIdx.x;
    if (i >= a.row_count) return;
    const uint row = a.chunk.attn.pos + a.first_row + i - a.page_start;
    __shared__ float scratch[HD], reduce[4];
    append_row(a, A, KV, a.first_row + i, row, scratch, reduce);
}

INK_KERNEL(k_wht_summary) {
    const auto a = arg<SparseArgs>(packed_args);
    __shared__ float scratch[4];
    __shared__ sp::KmScratch km;
    if (a.style == 1) make_summary<sp::Wht2>(a, KV, scratch, &km);
    else make_summary<sp::Quest>(a, KV, scratch);
}
#endif

INK_KERNEL(k_wht_append_chunk) {
    const auto a = arg<FoldArgs>(packed_args);
    const auto *table = reinterpret_cast<const uint64_t *>(a.table.value());
    const uint pos = a.sparse.base.chunk.attn.pos + blockIdx.x;
    auto *page = reinterpret_cast<half *>(table[pos / page_rows - a.begin]);
    __shared__ float scratch[HD], reduce[4];
    append_row(a.sparse.base, A, page, blockIdx.x, pos % page_rows, scratch, reduce);
}

INK_KERNEL(k_wht_seal_chunk) {
    const auto f = arg<FoldArgs>(packed_args);
    auto a = f.sparse;
    const auto *table = reinterpret_cast<const uint64_t *>(f.table.value());
    const uint p = a.base.chunk.attn.pos / page_rows + blockIdx.y;
    a.base.page_start = p * page_rows;
    a.base.valid_rows = page_rows;
    const auto *page = reinterpret_cast<const half *>(table[p - f.begin]);
    __shared__ float scratch[4];
    __shared__ sp::KmScratch km;
    if (a.style == 1) make_summary<sp::Wht2>(a, page, scratch, &km);
    else make_summary<sp::Quest>(a, page, scratch);
}

// This stage scores up to sixteen chronological queries together, sharing a retrieval mask.
// Four radix passes keep the complete threshold bucket; ties choose lower logical page IDs.
// Group = 1 scores one row per block instead, so every row of a trial keeps its own exact
// mask; a trial shares one far cutoff because the caller confines it to a single page.
namespace {
template<uint Group>
__device__ __forceinline__ void select_pages(SparseArgs a, float *A) {
    const auto &c = a.base.chunk;
    const uint tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
    const uint group = blockIdx.x, g = blockIdx.y;
    const uint first = group*Group, end = min(first+Group,c.tokens);
    if (a.base.v2 & (v2_kmeans | v2_lse)) ink_trap();  // INK_KV4_SCORER: only the split selector scores it
    auto *mask = mask_for(a,group,g);
    auto *score = score_for(a,group,g);
    const auto *pins = reinterpret_cast<const uint *>(a.pins.value());
    const auto *wht = reinterpret_cast<const sp::Wht2 *>(a.summary.value());
    const auto *quest = reinterpret_cast<const sp::Quest *>(a.summary.value());
    __shared__ float q[Group][3 * HD], sink[Group][3];
    __shared__ uint hist[256], prefix, remaining, equal_base;
    __shared__ uint counts[8];

    for (uint i = tid; i < a.words; i += 256) mask[i] = 0;
    for (uint i = tid; i < (end-first)*3*HD; i += 256) {
        const uint row = i / (3*HD), d = i % (3*HD);
        q[row][d] = c.arena(A, first+row)[c.attn.q_off + g*3*HD + d];
    }
    for (uint i = tid; i < (end-first)*3; i += 256)
        sink[i/3][i%3] = c.arena(A, first+i/3)[c.attn.sink_off + g*3+i%3];
    __syncthreads();
    for (uint p = wave; p < a.far; p += 8) {
        const bool pinned = pins && ((pins[p/32] >> (p%32)) & 1u);
        float best = pinned ? sp::pin_score : -INFINITY;
        if (!pinned) {
            const uint at = p * NKV + g;
            if (a.style == 1) {
                const auto &s = wht[at];
                const uint sb = lane >> 2, d0 = (lane & 3u) * 32;
                const float scale = ink_from_f16(s.sc_sk[sb]);
                float local_best = -INFINITY;
                if (scale > 0.f) {
                    constexpr float lm2[4] = {-1.5104176f, -0.45278004f, 0.45278004f, 1.5104176f};
                    const uint w0 = s.k_sk[sb][(lane & 3u) * 2];
                    const uint w1 = s.k_sk[sb][(lane & 3u) * 2 + 1];
                    float sk[32];
                    #pragma unroll
                    for (uint i = 0; i < 16; ++i) {
                        sk[i]      = lm2[(w0 >> (2u * i)) & 3u];
                        sk[16 + i] = lm2[(w1 >> (2u * i)) & 3u];
                    }
                    const uint nrows = end - first;
                    for (uint r = 0; r < nrows; ++r) {
                        const float *qr = q[r];
                        const float *sr = sink[r];
                        #pragma unroll
                        for (uint h = 0; h < 3; ++h) {
                            const float *qh = qr + h * HD + d0;
                            float x = 0.f;
                            #pragma unroll
                            for (uint i = 0; i < 32; ++i) x += qh[i] * sk[i];
                            x += ink_subwarp_xor<4>(x, 1);
                            x += ink_subwarp_xor<4>(x, 2);
                            local_best = max(local_best, x * scale - sr[h]);
                        }
                    }
                }
                best = simd_max(local_best);
            } else {
                for (uint r = 0; r < end - first; ++r) {
                    best = max(best, sp::quest_score(quest[at], q[r], sink[r], lane));
                }
            }
        }
        if (lane == 0) score[p] = sp::order(best);
    }
    if (tid == 0) { prefix = 0; remaining = a.top; }
    __syncthreads();
    uint known = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        for (uint p = tid; p < a.far; p += 256) {
            const uint v = score[p];
            if ((v & known) == prefix) atomicAdd(hist + ((v>>shift)&255u),1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint cut = 255;
            while (hist[cut] < remaining) { remaining -= hist[cut]; --cut; }
            prefix |= cut << shift;
        }
        known |= 255u << shift;
        __syncthreads();
    }
    if (tid == 0) equal_base = 0;
    __syncthreads();
    for (uint start = 0; start < a.far; start += 256) {
        const uint p = start+tid;
        const uint v = p < a.far ? score[p] : 0;
        const bool equal = p < a.far && v == prefix;
        const uint bits = uint(ink_ballot32(equal));
        if (lane == 0) counts[wave] = __popc(bits);
        __syncthreads();
        uint rank = equal_base + __popc(bits & ((1u<<lane)-1u));
        for (uint i = 0; i < wave; ++i) rank += counts[i];
        if (p < a.far && (v > prefix || (equal && rank < remaining))) atomicOr(mask+p/32,1u<<(p%32));
        __syncthreads();
        if (tid == 0) for (uint i = 0; i < 8; ++i) equal_base += counts[i];
        __syncthreads();
    }
}
} // namespace

INK_KERNEL(k_wht_select) {
    select_pages<sp::subgroup>(arg<SparseArgs>(packed_args), A);
}

INK_KERNEL(k_wht_select_independent) {
    select_pages<1>(arg<SparseArgs>(packed_args), A);
}

// Split selector: k_wht_select_score scores one tile of far pages per CTA (blockIdx.z), so a
// single decode row or a short chunk still spreads over the whole device instead of eight
// or sixty-four CTAs; k_wht_select_topk then runs the radix pass above over those scores.
// Per-page arithmetic matches select_pages term for term, so scores and masks are identical.
// Q is staged as [row][head][quarter][36]: the four quarter lanes of a sketch then hit
// different banks, and each lane reads its 32 coordinates as eight float4 loads.
namespace {
constexpr uint select_tile_pages = 64, quarter_stride = 36;

template<uint Group>
__device__ __forceinline__ void score_pages(SparseArgs a, float *A) {
    const auto &c = a.base.chunk;
    const uint tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
    const uint group = blockIdx.x, g = blockIdx.y;
    const uint begin = blockIdx.z * select_tile_pages;
    if (begin >= a.far) return;
    const uint stop = min(a.far, begin + select_tile_pages);
    const uint first = group*Group, end = min(first+Group,c.tokens);
    auto *score = score_for(a,group,g);
    const auto *pins = reinterpret_cast<const uint *>(a.pins.value());
    const auto *wht = reinterpret_cast<const sp::Wht2 *>(a.summary.value());
    const auto *quest = reinterpret_cast<const sp::Quest *>(a.summary.value());
    __shared__ __align__(16) float q[Group][3][4][quarter_stride];
    __shared__ float sink[Group][3];
    for (uint i = tid; i < (end-first)*3*HD; i += 256) {
        const uint row = i / (3*HD), d = i % (3*HD), h = d / HD, dim = d % HD;
        q[row][h][dim / 32][dim % 32] = c.arena(A, first+row)[c.attn.q_off + g*3*HD + d];
    }
    for (uint i = tid; i < (end-first)*3; i += 256)
        sink[i/3][i%3] = c.arena(A, first+i/3)[c.attn.sink_off + g*3+i%3];
    __syncthreads();
    const auto pinned = [&](uint p) { return pins && ((pins[p/32] >> (p%32)) & 1u); };
    if (a.style == 1 && (a.base.v2 & (v2_kmeans | v2_lse))) {
        // Lever 28: one page per warp pass; lane = (cluster or sub-block, quarter of the dims).
        // Score = log-sum-exp over the group's rows, the 3 query heads and the 8 clusters of
        // q.centre * scale + ln(rows in the cluster) - sink: an estimate of the page's mass.
        // v2_lse: the same over today's 2-bit sub-block sketch (16 rows each, so no size term).
        const bool kmeans = (a.base.v2 & v2_kmeans) != 0;
        const auto *high = reinterpret_cast<const sp::KmHigh *>(a.km.value());
        const uint cl = lane >> 2, quarter = lane & 3u;
        for (uint p = begin + wave; p < stop; p += 8) {
            const auto &s = wht[p * NKV + g];
            float kc[32], scale, logn;
            if (kmeans) {
                const auto &h = high[p * NKV + g];
                const uint *w = cl < 4 ? &s.k_sk[0][0] + 16 * cl + 4 * quarter : &h.codes[cl - 4][4 * quarter];
                scale = ink_from_f16(cl < 4 ? s.sc_sk[cl] : h.sc[cl - 4]);
                logn = ink_from_f16(cl < 4 ? s.sc_sk[4 + cl] : h.logn[cl - 4]);
                #pragma unroll
                for (uint i = 0; i < 4; ++i) {
                    const uint word = w[i];
                    #pragma unroll
                    for (uint j = 0; j < 8; ++j) kc[8 * i + j] = float(int((word >> (4u * j)) & 0xFu) - 8);
                }
            } else {
                constexpr float lm2[4] = {-1.5104176f, -0.45278004f, 0.45278004f, 1.5104176f};
                const uint w0 = s.k_sk[cl][quarter * 2], w1 = s.k_sk[cl][quarter * 2 + 1];
                scale = ink_from_f16(s.sc_sk[cl]);
                logn = scale > 0.f ? 0.f : -INFINITY;  // empty sub-blocks never score
                #pragma unroll
                for (uint i = 0; i < 16; ++i) {
                    kc[i]      = lm2[(w0 >> (2u * i)) & 3u];
                    kc[16 + i] = lm2[(w1 >> (2u * i)) & 3u];
                }
            }
            float m = -INFINITY, z = 0.f;
            const uint nrows = end - first;
            for (uint r = 0; r < nrows; ++r) {
                #pragma unroll
                for (uint hh = 0; hh < 3; ++hh) {
                    const auto *qh = reinterpret_cast<const float4 *>(q[r][hh][quarter]);
                    float x = 0.f;
                    #pragma unroll
                    for (uint i = 0; i < 8; ++i) {
                        const float4 v = qh[i];
                        x += v.x * kc[4 * i];
                        x += v.y * kc[4 * i + 1];
                        x += v.z * kc[4 * i + 2];
                        x += v.w * kc[4 * i + 3];
                    }
                    x += ink_subwarp_xor<4>(x, 1);
                    x += ink_subwarp_xor<4>(x, 2);
                    const float v = x * scale + logn - sink[r][hh];
                    // Running log-sum-exp; quarters 1-3 hold copies of quarter 0's value.
                    if (quarter == 0 && v > -INFINITY) {
                        if (v > m) { z = z * expf(m - v) + 1.f; m = v; }
                        else z += expf(v - m);
                    }
                }
            }
            const float m_all = simd_max(m);
            const float z_all = simd_sum(m_all > -INFINITY && m > -INFINITY ? z * expf(m - m_all) : 0.f);
            const float best = m_all > -INFINITY ? m_all + logf(z_all) : -INFINITY;
            if (lane == 0) score[p] = sp::order(pinned(p) ? sp::pin_score : best);
        }
        return;
    }
    if (a.style == 1) {
        // Two pages per warp pass: every staged Q float4 feeds both pages' sketches.
        constexpr float lm2[4] = {-1.5104176f, -0.45278004f, 0.45278004f, 1.5104176f};
        const uint sb = lane >> 2, quarter = lane & 3u;
        for (uint p0 = begin + 2 * wave; p0 < stop; p0 += 16) {
            const uint p1 = min(p0 + 1, stop - 1);
            const auto &s0 = wht[p0 * NKV + g];
            const auto &s1 = wht[p1 * NKV + g];
            const float scale0 = ink_from_f16(s0.sc_sk[sb]);
            const float scale1 = ink_from_f16(s1.sc_sk[sb]);
            float sk0[32], sk1[32];
            {
                const uint a0 = s0.k_sk[sb][quarter * 2], a1 = s0.k_sk[sb][quarter * 2 + 1];
                const uint b0 = s1.k_sk[sb][quarter * 2], b1 = s1.k_sk[sb][quarter * 2 + 1];
                #pragma unroll
                for (uint i = 0; i < 16; ++i) {
                    sk0[i]      = lm2[(a0 >> (2u * i)) & 3u];
                    sk0[16 + i] = lm2[(a1 >> (2u * i)) & 3u];
                    sk1[i]      = lm2[(b0 >> (2u * i)) & 3u];
                    sk1[16 + i] = lm2[(b1 >> (2u * i)) & 3u];
                }
            }
            float best0 = -INFINITY, best1 = -INFINITY;
            const uint nrows = end - first;
            for (uint r = 0; r < nrows; ++r) {
                #pragma unroll
                for (uint h = 0; h < 3; ++h) {
                    const auto *qh = reinterpret_cast<const float4 *>(q[r][h][quarter]);
                    float x0 = 0.f, x1 = 0.f;
                    #pragma unroll
                    for (uint i = 0; i < 8; ++i) {
                        const float4 v = qh[i];
                        x0 += v.x * sk0[4 * i];
                        x1 += v.x * sk1[4 * i];
                        x0 += v.y * sk0[4 * i + 1];
                        x1 += v.y * sk1[4 * i + 1];
                        x0 += v.z * sk0[4 * i + 2];
                        x1 += v.z * sk1[4 * i + 2];
                        x0 += v.w * sk0[4 * i + 3];
                        x1 += v.w * sk1[4 * i + 3];
                    }
                    x0 += ink_subwarp_xor<4>(x0, 1);
                    x1 += ink_subwarp_xor<4>(x1, 1);
                    x0 += ink_subwarp_xor<4>(x0, 2);
                    x1 += ink_subwarp_xor<4>(x1, 2);
                    best0 = max(best0, x0 * scale0 - sink[r][h]);
                    best1 = max(best1, x1 * scale1 - sink[r][h]);
                }
            }
            // Same outcome as select_pages: empty sub-blocks never score, pins always win.
            best0 = simd_max(scale0 > 0.f ? best0 : -INFINITY);
            best1 = simd_max(scale1 > 0.f ? best1 : -INFINITY);
            if (lane == 0) {
                score[p0] = sp::order(pinned(p0) ? sp::pin_score : best0);
                if (p0 + 1 < stop) score[p0 + 1] = sp::order(pinned(p0 + 1) ? sp::pin_score : best1);
            }
        }
        return;
    }
    for (uint p = begin + wave; p < stop; p += 8) {
        float best = pinned(p) ? sp::pin_score : -INFINITY;
        if (!pinned(p)) {
            // sp::quest_score over the padded Q layout.
            const auto &s = quest[p * NKV + g];
            const float mn = ink_from_f16(s.sc_kmin), mx = ink_from_f16(s.sc_kmax);
            for (uint r = 0; r < end - first; ++r) {
                float row_best = -INFINITY;
                for (uint h = 0; h < 3; ++h) {
                    float x = 0;
                    for (uint i = 0; i < 4; ++i) {
                        const uint d = 4*lane+i;
                        const float v = q[r][h][d / 32][d % 32];
                        x += max(v * (mn*s.k_min[d]), v * (mx*s.k_max[d]));
                    }
                    row_best = max(row_best, simd_sum(x) - sink[r][h]);
                }
                best = max(best, row_best);
            }
        }
        if (lane == 0) score[p] = sp::order(best);
    }
}

template<uint Group>
__device__ __forceinline__ void top_pages(SparseArgs a) {
    const uint tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
    auto *mask = mask_for(a, blockIdx.x, blockIdx.y);
    const auto *score = score_for(a, blockIdx.x, blockIdx.y);
    __shared__ uint hist[256], prefix, remaining, equal_base;
    __shared__ uint counts[8];
    for (uint i = tid; i < a.words; i += 256) mask[i] = 0;
    if (tid == 0) { prefix = 0; remaining = a.top; }
    __syncthreads();
    uint known = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        for (uint p = tid; p < a.far; p += 256) {
            const uint v = score[p];
            if ((v & known) == prefix) atomicAdd(hist + ((v>>shift)&255u),1u);
        }
        __syncthreads();
        // The same top-down bucket walk as select_pages, spread over warp 0: lane l sums
        // buckets 255-8l down to 248-8l, a prefix scan finds the lane holding the cut, and
        // that lane walks its eight buckets serially.
        if (wave == 0) {
            const uint top = 255u - 8u * lane;
            uint sum = 0;
            #pragma unroll
            for (uint b = 0; b < 8; ++b) sum += hist[top - b];
            uint inclusive = sum;
            #pragma unroll
            for (uint d = 1; d < 32; d <<= 1) {
                const uint below = simd_shuffle(inclusive, int(lane >= d ? lane - d : lane));
                if (lane >= d) inclusive += below;
            }
            const uint need = remaining;
            const uint owner = __ffs(uint(ink_ballot32(inclusive >= need))) - 1;
            if (lane == owner) {
                uint left = need - (inclusive - sum), cut = top;
                while (hist[cut] < left) { left -= hist[cut]; --cut; }
                remaining = left;
                prefix |= cut << shift;
            }
        }
        known |= 255u << shift;
        __syncthreads();
    }
    if (tid == 0) equal_base = 0;
    __syncthreads();
    for (uint start = 0; start < a.far; start += 256) {
        const uint p = start+tid;
        const uint v = p < a.far ? score[p] : 0;
        const bool equal = p < a.far && v == prefix;
        const uint bits = uint(ink_ballot32(equal));
        if (lane == 0) counts[wave] = __popc(bits);
        __syncthreads();
        uint rank = equal_base + __popc(bits & ((1u<<lane)-1u));
        for (uint i = 0; i < wave; ++i) rank += counts[i];
        if (p < a.far && (v > prefix || (equal && rank < remaining))) atomicOr(mask+p/32,1u<<(p%32));
        __syncthreads();
        if (tid == 0) for (uint i = 0; i < 8; ++i) equal_base += counts[i];
        __syncthreads();
    }
}
} // namespace

INK_KERNEL(k_wht_select_score) {
    score_pages<sp::subgroup>(arg<SparseArgs>(packed_args), A);
}

INK_KERNEL(k_wht_select_score_independent) {
    score_pages<1>(arg<SparseArgs>(packed_args), A);
}

INK_KERNEL(k_wht_select_topk) {
    top_pages<sp::subgroup>(arg<SparseArgs>(packed_args));
}

INK_KERNEL(k_wht_select_topk_independent) {
    top_pages<1>(arg<SparseArgs>(packed_args));
}

#ifdef INK_WHT_TEST_REFERENCE
template<class Summary>
__device__ void fold_centroid(const SparseArgs a, float *act, uint pg, uint g, uint d, float *sync) {
    const auto &c = a.base.chunk.attn;
    const auto &s = reinterpret_cast<const Summary *>(a.summary.value())[pg*NKV+g];
    const float k = sp::centroid(s,d,false), v = sp::centroid(s,d,true);
    const float log_mass = logf(float(s.count));
    for (uint h = 3*g; h < 3*g+3; ++h) {
        const float dot = tg_sum(act[c.q_off + h*HD+d]*k,sync,d>>5,d&31,4);
        const float logit = dot + log_mass - act[c.sink_off+h];
        float *out = act + c.part_off + h*(HD+2);
        const float before = pg == 0 ? -INFINITY : out[0];
        const float mass = pg == 0 ? 0.f : out[1];
        const float old = pg == 0 ? 0.f : out[2+d];
        __syncthreads();
        const float high = max(before,logit);
        const float old_w = expf(before-high), new_w = expf(logit-high);
        if (d==0) { out[0]=high; out[1]=mass*old_w+new_w; }
        out[2+d] = old*old_w+v*new_w;
    }
}

// Oldest-to-newest page fold. The numerator stays rotated across all pages;
// including the newly appended page uses the same causal score and V decoder.
INK_KERNEL(k_wht_fold) {
    const auto a = arg<WhtArgs>(packed_args);
    const auto &c = a.chunk;
    const auto &d = c.attn;
    const auto l = layout(a.mode);
    const uint g = blockIdx.y, row = blockIdx.x, tid = threadIdx.x;
    const uint lane = tid & 31u, sg = tid >> 5, kk = lane >> 2, pp = lane & 3u;
    const uint pos = d.pos + row;
    const uint count = pos >= a.page_start ? min(a.valid_rows, pos - a.page_start + 1u) : 0u;
    if (!count) return;
    const auto sparse = arg<SparseArgs>(packed_args);
    if (sparse.style != 0) {
        const uint page = a.page_start/page_rows;
        const bool far = page < sparse.far;
        const bool exact = !far || sparse.top >= sparse.far || (sparse.top &&
            ((mask_for(sparse,row/sp::subgroup,g)[page/32] >> (page%32)) & 1u));
        // Per-dispatch read accounting by query/KV head, not memory-bus bandwidth.
        if (tid == 0 && sparse.counters.value() != 0) {
            auto *counter = reinterpret_cast<unsigned long long *>(sparse.counters.value());
            atomicAdd(counter + (exact ? (far ? 0 : 1) : 2), 1ull);
            if (exact) atomicAdd(counter + 3, (unsigned long long)count);
        }
        if (!exact) {
            __shared__ float sync[4];
            if (sparse.style == 1) fold_centroid<sp::Wht2>(sparse,c.arena(A,row),page,g,tid,sync);
            else fold_centroid<sp::Quest>(sparse,c.arena(A,row),page,g,tid,sync);
            return;
        }
    }

    __shared__ Fold tile;
    float *act = c.arena(A, row);
    float sink[3];
    for (uint h = 0; h < 3; ++h) {
        const uint head = g * 3 + h;
        reinterpret_cast<float *>(tile.q[h])[tid] = act[d.q_off + head * HD + tid];
        sink[h] = act[d.sink_off + head];
    }
    if (tid < 3 * NREL) {
        reinterpret_cast<float *>(tile.rel)[tid] = act[d.r_off + g * 3 * NREL + tid];
    }
    __syncthreads();

    const float4 *relb = reinterpret_cast<const float4 *>(PB + d.relbias_w);
    float m[3] = {-INFINITY, -INFINITY, -INFINITY}, z[3] = {};
    float4 val[3] = {};
    for (uint j = 8 * sg; j < count; j += 32u) {
        const uint i = j + kk;
        const bool valid = i < count;
        float acc[3] = {};
        if (valid) {
            for (uint k = 0; k < HD / 16; ++k) {
                const uint at = pp * (HD / 16) + k;
                const float4 key = read4(KV, l, i, g, at * 4, false);
                for (uint h = 0; h < 3; ++h) acc[h] += dot(tile.q[h][at], key);
            }
            const uint dist = pos - a.page_start - i;
            if (dist < EXT) {
                for (uint h = 0; h < 3; ++h) acc[h] += dot(tile.rel[h][pp], relb[dist * 4 + pp]);
            }
            if (dist == 0) for (auto &x : acc) x += d.lastbias * 0.25f;
        }
        float p[3];
        for (uint h = 0; h < 3; ++h) {
            float logit = acc[h];
            logit += simd_shuffle_xor(logit, 1);
            logit += simd_shuffle_xor(logit, 2);
            logit = valid ? logit - sink[h] : -INFINITY;
            const float high = max(m[h], simd_max(logit));
            const float w = expf(m[h] - high);
            p[h] = expf(logit - high);
            z[h] = z[h] * w + simd_sum(p[h]) * 0.25f;
            val[h] = make_float4(val[h].x * w, val[h].y * w, val[h].z * w, val[h].w * w);
            m[h] = high;
        }
        for (uint k = 0; k < 8 && j + k < count; ++k) {
            const float4 v = read4(KV, l, j + k, g, lane * 4, true);
            for (uint h = 0; h < 3; ++h) {
                const float w = simd_shuffle(p[h], int(k * 4));
                val[h] = make_float4(val[h].x + v.x * w, val[h].y + v.y * w,
                                     val[h].z + v.z * w, val[h].w + v.w * w);
            }
        }
    }
    for (uint h = 0; h < 3; ++h) {
        if (lane == 0) { tile.m[sg][h] = m[h]; tile.l[sg][h] = z[h]; }
        tile.o[sg][h][lane] = val[h];
    }
    __syncthreads();
    for (uint h = 0; h < 3; ++h) {
        float *out = act + d.part_off + (g * 3 + h) * (HD + 2);
        const bool first = a.page_start == 0;
        const float old_m = first ? -INFINITY : out[0];
        const float old_n = first ? 0.0f : out[1];
        const float old_o = first ? 0.0f : out[2 + tid];
        __syncthreads();
        float high = old_m;
        for (uint s = 0; s < 4; ++s) high = max(high, tile.m[s][h]);
        const float w0 = expf(old_m - high);
        float o = old_o * w0, n = old_n * w0;
        for (uint s = 0; s < 4; ++s) {
            const float w = expf(tile.m[s][h] - high);
            n += tile.l[s][h] * w;
            o += reinterpret_cast<const float *>(tile.o[s][h])[tid] * w;
        }
        if (tid == 0) { out[0] = high; out[1] = n; }
        out[2 + tid] = o;
    }
}

INK_KERNEL(k_wht_finish) {
    const auto a = arg<WhtArgs>(packed_args);
    const auto &d = a.chunk.attn;
    const uint tid = threadIdx.x, h = blockIdx.y;
    float *act = a.chunk.arena(A, blockIdx.x);
    const float *part = act + d.part_off + h * (HD + 2);
    const float high = max(0.0f, part[0]);
    const float w = expf(part[0] - high);
    const float norm = expf(-high) + part[1] * w;
    const uint i = h * HD + tid;
    __shared__ float scratch[HD];
    pool::Wave32 wave;
    const float o = pool::transform(wave, part[2 + tid] * w / norm, tid, scratch) * pool::sign(a.visit, h / 3, tid);
    act[d.out_off + i] = o * sigm(act[d.gate_off + i]);
}
#endif

namespace {
// One KV4 code as the float c - 8. Placing c in the low mantissa bits of 2^23 and subtracting
// 2^23 + 8 gives exactly float(int(c) - 8) without the quarter-rate integer conversion.
__device__ __forceinline__ float kv4_code(uint word, uint shift) {
    return __uint_as_float(0x4B000000u | ((word >> shift) & 15u)) - 8388616.0f;
}

__device__ __forceinline__ float4 unpack_kv4x4_raw(uint word) {
    return make_float4(kv4_code(word, 0), kv4_code(word, 4), kv4_code(word, 8), kv4_code(word, 12));
}

__device__ __forceinline__ float4 load_kv4_value_raw(half *kv, pool::Layout l, uint row, uint head, uint lane) {
    const auto *words = reinterpret_cast<const uint *>(kv) + l.word(0, 0, head, true, row);
    // `words` is 4-byte aligned, so each lane's half word is a 16-bit load (memcpy made it two
    // byte loads and a permute).
    return unpack_kv4x4_raw(reinterpret_cast<const uint16_t *>(words)[lane]);
}

// Stage Q and R once per CTA. The four wave32 accumulators persist across
// pages: four lanes per key dot, with one four-coordinate V vector per lane.
// KV4 pages use accumulate_page_kv4 below.
__device__ __forceinline__ void accumulate_page(
    const Fold &tile, const float4 *relb, half *kv, pool::Layout l, uint page_start,
    uint pos, uint count, uint g, uint lane, uint sg, float lastbias,
    const float (&sink)[3], float (&m)[3], float (&z)[3], float4 (&val)[3]) {
    const uint kk = lane >> 2, pp = lane & 3u;
    for (uint j = 8 * sg; j < count; j += 32u) {
        const uint i = j + kk;
        const bool valid = i < count;
        float acc[3] = {};
        if (valid) {
            for (uint k = 0; k < HD / 16; ++k) {
                const uint at = pp * (HD / 16) + k;
                const float4 key = read4(kv, l, i, g, at * 4, false);
                for (uint h = 0; h < 3; ++h) acc[h] += dot(tile.q[h][at], key);
            }
            const uint dist = pos - page_start - i;
            if (dist < EXT) {
                for (uint h = 0; h < 3; ++h) acc[h] += dot(tile.rel[h][pp], relb[dist * 4 + pp]);
            }
            if (dist == 0) for (auto &x : acc) x += lastbias * 0.25f;
        }
        float p[3];
        for (uint h = 0; h < 3; ++h) {
            float logit = acc[h];
            logit += simd_shuffle_xor(logit, 1);
            logit += simd_shuffle_xor(logit, 2);
            logit = valid ? logit - sink[h] : -INFINITY;
            const float high = max(m[h], simd_max(logit));
            const float w = expf(m[h] - high);
            p[h] = expf(logit - high);
            z[h] = z[h] * w + simd_sum(p[h]) * 0.25f;
            val[h] = make_float4(val[h].x * w, val[h].y * w, val[h].z * w, val[h].w * w);
            m[h] = high;
        }
        for (uint k = 0; k < 8 && j + k < count; ++k) {
            const float4 v = read4(kv, l, j + k, g, lane * 4, true);
            for (uint h = 0; h < 3; ++h) {
                const float w = simd_shuffle(p[h], int(k * 4));
                val[h] = make_float4(val[h].x + v.x * w, val[h].y + v.y * w,
                                     val[h].z + v.z * w, val[h].w + v.w * w);
            }
        }
    }

}

// After the xor-1 and xor-2 sums, the four lanes of one key hold the same logit, so the last two
// butterfly steps of simd_max are max(x, x) = x and those of simd_sum are x + x twice: exactly
// 4x, which the fold's `* 0.25f` takes back exactly. The quad forms skip those steps.
__device__ __forceinline__ float quad_max(float value) {
    #pragma unroll
    for (int offset = 16; offset > 2; offset /= 2) value = max(value, simd_shuffle_xor(value, offset));
    return value;
}
__device__ __forceinline__ float quad_sum(float value) {
    #pragma unroll
    for (int offset = 16; offset > 2; offset /= 2) value += simd_shuffle_xor(value, offset);
    return value;
}

// The KV4 page fold. Each load of q is shared by KB of a warp's key blocks in the page
// (keys 8*sg + 32*b + lane/4). Each key keeps its own dot order; the online softmax and the
// value sums then run block by block, in the same order.
template<uint KB>
__device__ __forceinline__ void accumulate_page_kv4(
    const Fold &tile, const float4 *relb, half *kv, pool::Layout l, uint page_start,
    uint pos, uint count, uint g, uint lane, uint sg, float lastbias,
    const float (&sink)[3], float (&m)[3], float (&z)[3], float4 (&val)[3]) {
    static_assert(page_rows % (32 * KB) == 0);
    const uint kk = lane >> 2, pp = lane & 3u;
    for (uint j0 = 8 * sg; j0 < count; j0 += 32 * KB) {
        uint code[KB][4];
        float scale[KB];
        #pragma unroll
        for (uint b = 0; b < KB; ++b) {
            const uint i = j0 + 32 * b + kk;
            if (i < count) {
                // A key row is 64 bytes and pages are 16-byte aligned: one 16-byte load per lane.
                const auto *words = reinterpret_cast<const uint *>(kv) + l.word(0, 0, g, false, i);
                const uint4 quarter = *reinterpret_cast<const uint4 *>(words + pp * 4);
                code[b][0] = quarter.x; code[b][1] = quarter.y; code[b][2] = quarter.z; code[b][3] = quarter.w;
                scale[b] = ink_from_f16(scales(kv, l)[l.scale(0, 0, g, false, i)]);
            } else {
                #pragma unroll
                for (uint w = 0; w < 4; ++w) code[b][w] = 0u;
                scale[b] = 0.f;
            }
        }
        float acc[KB][3];
        {
            float raw[KB][3] = {};
            #pragma unroll
            for (uint w = 0; w < 4; ++w) {
                const uint at = pp * 8 + w * 2;
                float4 qa[3], qb[3];
                #pragma unroll
                for (uint h = 0; h < 3; ++h) { qa[h] = tile.q[h][at]; qb[h] = tile.q[h][at + 1]; }
                #pragma unroll
                for (uint b = 0; b < KB; ++b) {
                    const float4 lo = unpack_kv4x4_raw(code[b][w]);
                    const float4 hi = unpack_kv4x4_raw(code[b][w] >> 16);
                    #pragma unroll
                    for (uint h = 0; h < 3; ++h) {
                        raw[b][h] += dot(qa[h], lo);
                        raw[b][h] += dot(qb[h], hi);
                    }
                }
            }
            #pragma unroll
            for (uint b = 0; b < KB; ++b) {
                #pragma unroll
                for (uint h = 0; h < 3; ++h) acc[b][h] = 0.f;
                const uint i = j0 + 32 * b + kk;
                if (i < count) {
                    #pragma unroll
                    for (uint h = 0; h < 3; ++h) acc[b][h] += raw[b][h] * scale[b];
                    const uint dist = pos - page_start - i;
                    if (dist < EXT) {
                        for (uint h = 0; h < 3; ++h) acc[b][h] += dot(tile.rel[h][pp], relb[dist * 4 + pp]);
                    }
                    if (dist == 0) for (auto &x : acc[b]) x += lastbias * 0.25f;
                }
            }
        }
        #pragma unroll
        for (uint b = 0; b < KB; ++b) {
            const uint j = j0 + 32 * b;
            if (j >= count) break;
            const bool valid = j + kk < count;
            float p[3];
            #pragma unroll
            for (uint h = 0; h < 3; ++h) {
                float logit = acc[b][h];
                logit += simd_shuffle_xor(logit, 1);
                logit += simd_shuffle_xor(logit, 2);
                logit = valid ? logit - sink[h] : -INFINITY;
                const float high = max(m[h], quad_max(logit));
                const float w = expf(m[h] - high);
                p[h] = expf(logit - high);
                z[h] = z[h] * w + quad_sum(p[h]);
                val[h] = make_float4(val[h].x * w, val[h].y * w, val[h].z * w, val[h].w * w);
                m[h] = high;
            }
            const ink_f16 *v_scales = scales(kv, l) + l.scale(0, 0, g, true, j);
            const auto value_row = [&](uint k, float vsc) {
                const float4 v = load_kv4_value_raw(kv, l, j + k, g, lane);
                #pragma unroll
                for (uint h = 0; h < 3; ++h) {
                    const float w = simd_shuffle(p[h], int(k * 4)) * vsc;
                    val[h] = make_float4(val[h].x + v.x * w, val[h].y + v.y * w,
                                         val[h].z + v.z * w, val[h].w + v.w * w);
                }
            };
            if (j + 8 <= count) {
                // A block's eight value scales start at a multiple of 8 halves: one 16-byte load.
                struct alignas(16) Half8 { ink_f16 h[8]; };
                const Half8 sc = *reinterpret_cast<const Half8 *>(v_scales);
                #pragma unroll
                for (uint k = 0; k < 8; ++k) value_row(k, ink_from_f16(sc.h[k]));
            } else {
                for (uint k = 0; j + k < count; ++k) value_row(k, ink_from_f16(v_scales[k]));
            }
        }
    }
}

__device__ __forceinline__ void accumulate_centroid(
    const Fold &tile, const sp::Wht2 &s, uint lane, const float (&sink)[3],
    float (&m)[3], float (&z)[3], float4 (&val)[3]) {
    uint16_t kw, vw;
    ink_memcpy(&kw, reinterpret_cast<const uint16_t *>(s.k_mean4) + lane, sizeof(kw));
    ink_memcpy(&vw, reinterpret_cast<const uint16_t *>(s.v_mean4) + lane, sizeof(vw));
    const float sc_k = ink_from_f16(s.sc_kmean);
    const float sc_v = ink_from_f16(s.sc_vmean);
    const float4 raw_k = unpack_kv4x4_raw(kw);
    const float4 raw_v = unpack_kv4x4_raw(vw);
    const float log_mass = s.count == page_rows ? 4.85203026f : logf(float(s.count));
    #pragma unroll
    for (uint h = 0; h < 3; ++h) {
        const float t = simd_sum(dot(tile.q[h][lane], raw_k)) * sc_k + log_mass - sink[h];
        const float high = max(m[h], t);
        const float old = expf(m[h] - high), fresh = expf(t - high);
        const float fv = fresh * sc_v;
        m[h] = high;
        z[h] = z[h] * old + fresh;
        val[h] = make_float4(val[h].x * old + raw_v.x * fv,
            val[h].y * old + raw_v.y * fv, val[h].z * old + raw_v.z * fv,
            val[h].w * old + raw_v.w * fv);
    }
}

__device__ __forceinline__ void accumulate_centroid(
    const Fold &tile, const sp::Quest &s, uint lane, const float (&sink)[3],
    float (&m)[3], float (&z)[3], float4 (&val)[3]) {
    const uint dim = 4 * lane;
    const float4 key = make_float4(sp::centroid(s, dim, false),
        sp::centroid(s, dim + 1, false), sp::centroid(s, dim + 2, false),
        sp::centroid(s, dim + 3, false));
    const float4 value = make_float4(sp::centroid(s, dim, true),
        sp::centroid(s, dim + 1, true), sp::centroid(s, dim + 2, true),
        sp::centroid(s, dim + 3, true));
    const float log_mass = s.count == page_rows ? 4.85203026f : logf(float(s.count));
    for (uint h = 0; h < 3; ++h) {
        const float t = simd_sum(dot(tile.q[h][lane], key)) + log_mass - sink[h];
        const float high = max(m[h], t);
        const float old = expf(m[h] - high), fresh = expf(t - high);
        m[h] = high;
        z[h] = z[h] * old + fresh;
        val[h] = make_float4(val[h].x * old + value.x * fresh,
            val[h].y * old + value.y * fresh, val[h].z * old + value.z * fresh,
            val[h].w * old + value.w * fresh);
    }
}

__device__ __forceinline__ void wht_output(
    float *act, const WhtArgs &a, uint h, uint tid, float m, float mass,
    float value, float *scratch) {
    const auto &d = a.chunk.attn;
    const float high = max(0.f, m), w = expf(m - high);
    const float norm = expf(-high) + mass * w;
    const uint i = h * HD + tid;
    pool::Wave32 wave;
    const float o = pool::transform(wave, value * w / norm, tid, scratch) * pool::sign(a.visit, h / 3, tid);
    act[d.out_off + i] = o * sigm(act[d.gate_off + i]);
}
__device__ __forceinline__ void resolve_range(
    float *act, const FoldArgs &f, uint h, uint tid, float m, float mass,
    float value, float *scratch) {
    const auto &a = f.sparse.base;
    float *accum = act + a.chunk.attn.part_off + h * (HD + 2);
    if (f.begin != 0) {
        const float pm = accum[0], pl = accum[1], pv = accum[2 + tid];
        // Keep the whole block's loads ahead of lane-zero's next scalar store.
        __syncthreads();
        const float high = max(pm, m);
        const float prev = pl > 0.f ? expf(pm - high) : 0.f;
        const float next = mass > 0.f ? expf(m - high) : 0.f;
        m = high;
        mass = pl * prev + mass * next;
        value = pv * prev + value * next;
    }
    if (f.emit != 0) {
        wht_output(act, a, h, tid, m, mass, value, scratch);
    } else {
        if (tid == 0) { accum[0] = m; accum[1] = mass; }
        accum[2 + tid] = value;
    }
}


template<bool Kv4, uint Group = sp::subgroup, uint KB = 4>
__device__ __forceinline__ void fold_pages(
    const FoldArgs &f, const uchar *PB, float *A, Fold &tile, float *scratch) {
    const auto &s = f.sparse;
    const auto &a = s.base;
    const auto &c = a.chunk;
    const auto &d = c.attn;
    const auto l = Kv4 ? pool::Layout{page_rows, 1, pool::Mode::KV4} : layout(a.mode);
    const uint row = blockIdx.x, g = blockIdx.y, part = blockIdx.z, tid = threadIdx.x;
    const uint lane = tid & 31u, sg = tid >> 5;
    const uint pos = d.pos + row;
    // Tile `part` takes every f.tiles-th page: selected pages cluster (recent pages, a hot
    // passage), and contiguous tiles left one CTA folding most of them while the rest idled.
    const uint first = f.begin + part;
    const uint last = min(f.end, pos / page_rows + 1u);
    float *act = c.arena(A, row);
    float sink[3];
    for (uint h = 0; h < 3; ++h) {
        const uint head = g * 3 + h;
        reinterpret_cast<float *>(tile.q[h])[tid] = act[d.q_off + head * HD + tid];
        sink[h] = act[d.sink_off + head];
    }
    if (tid < 3 * NREL) reinterpret_cast<float *>(tile.rel)[tid] = act[d.r_off + g * 3 * NREL + tid];
    __syncthreads();

    const auto *tables = reinterpret_cast<const uint64_t *>(f.table.value());
    const auto *relb = reinterpret_cast<const float4 *>(PB + d.relbias_w);
    const auto *mask = s.style != 0 && s.top != 0 && s.top < s.far ? mask_for(s, row / Group, g) : nullptr;
    float m[3] = {-INFINITY, -INFINITY, -INFINITY}, z[3] = {};
    float4 val[3] = {};
    // `turn` rotates centroid pages over the four warps (page % 4 when untiled, as before).
    for (uint page = first, turn = f.tiles == 1 ? first : 0; page < last; page += f.tiles, ++turn) {
        const uint start = page * page_rows;
        const uint count = min(page_rows, pos - start + 1u);
        const bool far = s.style != 0 && page < s.far;
        const bool exact = !far || s.top >= s.far || (mask && ((mask[page / 32] >> (page % 32)) & 1u));
        if (exact) {
            const uint entry = f.head_table ? (page - f.begin) * NKV + g : page - f.begin;
            auto *kv = reinterpret_cast<half *>(tables[entry]);
            if constexpr (Kv4) {
                accumulate_page_kv4<KB>(tile, relb, kv, l, start, pos, count, g, lane, sg, d.lastbias, sink, m, z, val);
            } else {
                accumulate_page(tile, relb, kv, l, start, pos, count, g, lane, sg, d.lastbias, sink, m, z, val);
            }
        } else if (sg == turn % 4) {
            // All three grouped query heads use the same selected/centroid decision.
            if (s.style == 1) {
                const auto *summary = reinterpret_cast<const sp::Wht2 *>(s.summary.value());
                accumulate_centroid(tile, summary[page*NKV+g], lane, sink, m, z, val);
            } else {
                const auto *summary = reinterpret_cast<const sp::Quest *>(s.summary.value());
                accumulate_centroid(tile, summary[page*NKV+g], lane, sink, m, z, val);
            }
        }
    }
    for (uint h = 0; h < 3; ++h) {
        if (lane == 0) { tile.m[sg][h] = m[h]; tile.l[sg][h] = z[h]; }
        tile.o[sg][h][lane] = val[h];
    }
    __syncthreads();
    for (uint h = 0; h < 3; ++h) {
        float m_all = -INFINITY, mass = 0.f, value = 0.f;
        for (uint w = 0; w < 4; ++w) m_all = max(m_all, tile.m[w][h]);
        for (uint w = 0; w < 4; ++w) if (tile.l[w][h] != 0.f) {
            const float n = expf(tile.m[w][h] - m_all);
            mass += n * tile.l[w][h];
            value += n * reinterpret_cast<const float *>(tile.o[w][h])[tid];
        }
        const uint head = g * 3 + h;
        if (f.tiles == 1) {
            resolve_range(act, f, head, tid, m_all, mass, value, scratch);
        } else {
            // The split applies to B=1 only. Entries are independent stores in
            // [tile][head][m, mass, rotated V], reused by the next Full visit.
            float *out = reinterpret_cast<float *>(f.partial.value()) + (size_t(part) * NH + head) * (HD + 2);
            if (tid == 0) { out[0] = m_all; out[1] = mass; }
            out[2 + tid] = value;
        }
    }
}


#if defined(__CUDACC__)
// Tensor-core KV4 page fold for prefill (lever 9). One CTA folds one 16-row selection group for
// one query head. The 16 rows read the same pages, so each key and value tile is unpacked once
// for 16 queries and multiplied with FP16 mma.sync (m16n8k8 on sm_75, FP32 accumulate).
// k_wht_query already rounds q to FP16 and KV4 codes are integers in [-8, 7], so every product
// is exact; the sums round in another order than the scalar fold, and the probabilities (times
// each key's value scale) enter P·V as FP16, so the output is close to the scalar fold but not
// bit-identical.
// Work items are 64-key tiles: halves of exact pages, then up to 64 centroid pseudo-keys (one
// per unselected far page). The four warps take items round robin, each with its own online
// softmax, and merge in a fixed order at the end.
namespace fold_tc {
constexpr uint Warps = 4, Keys = 64, Rows = sp::subgroup;
// The relative-bias table covers 32 keys at a time: row r, key k reads column r - k + 31.
constexpr uint BiasCols = 48, BiasStride = BiasCols + 1;
constexpr float Log2e = 1.44269504088896340736f;
static_assert(Rows == 16 && page_rows == 2 * Keys && HD == 128 && NREL == 16);

struct Merge {
    float o[Rows][HD];
    float m[Rows], z[Rows];
};
struct Smem {
    // Q fragments for k-step k and lane: rows g and g + 8, the dims fold_tile's keys use.
    uint4 q[8][32];
    float rel[Rows][NREL];
    float sink[Rows];
    uint cent[Warps][Keys];
    union {
        float bias[Warps][Rows][BiasStride];
        Merge merge;
    };
    float scratch[HD];
};

// One warp's online softmax over its items: rows g and g + 8 (index r), and for each n8 tile d
// of P·V the columns 2t and 2t + 1, which hold dims 32t + d and 32t + 16 + d.
struct State {
    float o[16][4];
    float m[2], z[2];
};

__device__ __forceinline__ uint32_t f16x2_bits(half2 x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return bits;
}
__device__ __forceinline__ uint32_t pack_f16(float lo, float hi) {
    return f16x2_bits(__floats2half2_rn(lo, hi));
}
// The FP16 pair (hi, lo) with hi + lo ~ x to about 22 bits.
__device__ __forceinline__ void split_f16(float2 x, uint32_t &hi, uint32_t &lo) {
    const half2 h = __floats2half2_rn(x.x, x.y);
    const float2 back = __half22float2(h);
    hi = f16x2_bits(h);
    lo = pack_f16(x.x - back.x, x.y - back.y);
}

// The nibbles at bits `shift` and `shift + 16` as the FP16 pair {c0 - 8, c1 - 8}: 1024 + c is
// exact in FP16, and so is subtracting 1032.
__device__ __forceinline__ uint32_t code_pair(uint32_t word, uint shift) {
    const uint32_t x = ((word >> shift) & 0x000F000Fu) | 0x64006400u;
    uint32_t r;
    asm("sub.f16x2 %0, %1, %2;" : "=r"(r) : "r"(x), "r"(0x64086408u));
    return r;
}

// Fold one 64-key tile into the warp's state. `key_words(k)` gives words 4t..4t+3 of key row k
// (dims 32t..32t+31), `value_words(k)` words 2g and 2g+1 of value row k (dims 16g..16g+15), and
// `finish(s, vs)` turns raw dots into logits (natural units, -inf where masked) and gives each
// key's value scale (0 where the key may not be written).
//
// QK: the B operand of k-step k for key n = g holds word k/2 of the lane's quarter, nibbles
// (2(k%2), +4) and (2(k%2)+1, +5); the Q fragments use the same dim order. P·V: column n = g of
// n8 tile d is dim 16g + d, so each lane reads 8 bytes of each value row it needs.
template<class KeyWords, class ValueWords, class Finish>
__device__ __forceinline__ void fold_tile(const uint4 (*qs)[32], State &st, uint lane, uint g, uint t,
                                          KeyWords key_words, ValueWords value_words, Finish finish) {
    float s[8][4];
    #pragma unroll
    for (uint jh = 0; jh < 2; ++jh) {
        uint4 kw[4];
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            kw[j] = key_words(8 * (4 * jh + j) + g);
            s[4 * jh + j][0] = s[4 * jh + j][1] = s[4 * jh + j][2] = s[4 * jh + j][3] = 0.f;
        }
        #pragma unroll
        for (uint k = 0; k < 8; ++k) {
            const uint4 q = qs[k][lane];
            const uint shift = (k & 1u) * 8u;
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const uint32_t w = (k >> 1) == 0 ? kw[j].x : (k >> 1) == 1 ? kw[j].y : (k >> 1) == 2 ? kw[j].z : kw[j].w;
                float (&c)[4] = s[4 * jh + j];
                ink_cuda_mma::mma_f16_m16n8k16(q.x, q.y, q.z, q.w,
                    code_pair(w, shift), code_pair(w, shift + 4u), c[0], c[1], c[2], c[3]);
            }
        }
    }
    float vs[8][2];
    finish(s, vs);
    uint32_t p[8][2];
    #pragma unroll
    for (uint r = 0; r < 2; ++r) {
        float high = st.m[r];
        #pragma unroll
        for (uint j = 0; j < 8; ++j) high = fmaxf(high, fmaxf(s[j][2 * r], s[j][2 * r + 1]));
        high = fmaxf(high, __shfl_xor_sync(0xffffffffu, high, 1));
        high = fmaxf(high, __shfl_xor_sync(0xffffffffu, high, 2));
        // Nothing seen yet: every p is 0 and the state stays empty.
        const float base = high == -INFINITY ? 0.f : high;
        const float rescale = exp2f((st.m[r] - base) * Log2e);
        float sum = 0.f;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            const float p0 = exp2f((s[j][2 * r] - base) * Log2e);
            const float p1 = exp2f((s[j][2 * r + 1] - base) * Log2e);
            sum += p0;
            sum += p1;
            p[j][r] = pack_f16(p0 * vs[j][0], p1 * vs[j][1]);
        }
        st.z[r] = st.z[r] * rescale + sum;
        #pragma unroll
        for (uint d = 0; d < 16; ++d) {
            st.o[d][2 * r] *= rescale;
            st.o[d][2 * r + 1] *= rescale;
        }
        st.m[r] = high;
    }
    #pragma unroll
    for (uint u = 0; u < 4; ++u) {
        const uint k0 = 16 * u + 2 * t;
        const uint2 v0 = value_words(k0), v1 = value_words(k0 + 1);
        const uint2 v2 = value_words(k0 + 8), v3 = value_words(k0 + 9);
        #pragma unroll
        for (uint part = 0; part < 2; ++part) {
            const uint32_t a0 = part ? v0.y : v0.x, a1 = part ? v1.y : v1.x;
            const uint32_t a2 = part ? v2.y : v2.x, a3 = part ? v3.y : v3.x;
            #pragma unroll
            for (uint b = 0; b < 4; ++b) {
                // Byte b of the first key row in byte 0, of the second in byte 2.
                const uint sel = b | (b << 4) | ((b + 4) << 8) | ((b + 4) << 12);
                const uint32_t low = __byte_perm(a0, a1, sel), high = __byte_perm(a2, a3, sel);
                #pragma unroll
                for (uint n = 0; n < 2; ++n) {
                    const uint d = part * 8 + b * 2 + n;
                    ink_cuda_mma::mma_f16_m16n8k16(p[2 * u][0], p[2 * u][1], p[2 * u + 1][0], p[2 * u + 1][1],
                        code_pair(low, 4 * n), code_pair(high, 4 * n),
                        st.o[d][0], st.o[d][1], st.o[d][2], st.o[d][3]);
                }
            }
        }
    }
}

// The relative bias (plus the last-key bias) of one warp's 32-key half tile as a table
// bias[r][r - k + 31]: column c is distance `first + c` for every row, so the table is
// rel(16 x 16) times relbias rows, one tensor-core product with split FP16 operands.
__device__ __forceinline__ void bias_table(float (*table)[BiasStride], const Smem &sm,
                                           const float *relb, int first, float lastbias,
                                           uint g, uint t) {
    uint32_t ah[4], al[4];
    split_f16(make_float2(sm.rel[g][2 * t], sm.rel[g][2 * t + 1]), ah[0], al[0]);
    split_f16(make_float2(sm.rel[g + 8][2 * t], sm.rel[g + 8][2 * t + 1]), ah[1], al[1]);
    split_f16(make_float2(sm.rel[g][2 * t + 8], sm.rel[g][2 * t + 9]), ah[2], al[2]);
    split_f16(make_float2(sm.rel[g + 8][2 * t + 8], sm.rel[g + 8][2 * t + 9]), ah[3], al[3]);
    #pragma unroll
    for (uint n = 0; n < BiasCols / 8; ++n) {
        const int dist = first + int(8 * n + g);
        float2 lo = make_float2(0.f, 0.f), hi = lo;
        if (dist >= 0 && dist < int(EXT)) {
            const float *row = relb + size_t(dist) * NREL;
            lo = *reinterpret_cast<const float2 *>(row + 2 * t);
            hi = *reinterpret_cast<const float2 *>(row + 2 * t + 8);
        }
        uint32_t bh0, bl0, bh1, bl1;
        split_f16(lo, bh0, bl0);
        split_f16(hi, bh1, bl1);
        float c[4] = {0.f, 0.f, 0.f, 0.f};
        ink_cuda_mma::mma_f16_m16n8k16(ah[0], ah[1], ah[2], ah[3], bh0, bh1, c[0], c[1], c[2], c[3]);
        ink_cuda_mma::mma_f16_m16n8k16(ah[0], ah[1], ah[2], ah[3], bl0, bl1, c[0], c[1], c[2], c[3]);
        ink_cuda_mma::mma_f16_m16n8k16(al[0], al[1], al[2], al[3], bh0, bh1, c[0], c[1], c[2], c[3]);
        #pragma unroll
        for (uint i = 0; i < 2; ++i) {
            const uint col = 8 * n + 2 * t + i;
            const float last = first + int(col) == 0 ? lastbias : 0.f;
            table[g][col] = c[i] + last;
            table[g + 8][col] = c[2 + i] + last;
        }
    }
}

__device__ __forceinline__ void fold_pages_tc(const FoldArgs &f, const uchar *PB, float *A, Smem &sm) {
    const auto &s = f.sparse;
    const auto &a = s.base;
    const auto &c = a.chunk;
    const auto &d = c.attn;
    const uint group = blockIdx.x, kv_head = blockIdx.y, head = kv_head * 3 + blockIdx.z;
    const uint tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const uint g = lane >> 2, t = lane & 3u;
    const uint row0 = group * Rows;
    const uint valid = min(Rows, c.tokens - row0);
    const uint pos_lo = d.pos + row0, pos_hi = pos_lo + valid - 1u;
    const bool ragged = valid < Rows;

    for (uint i = tid; i < Rows * NREL; i += blockDim.x) {
        const uint r = i / NREL;
        sm.rel[r][i % NREL] = r < valid ? c.arena(A, row0 + r)[d.r_off + head * NREL + i % NREL] : 0.f;
    }
    if (tid < Rows) sm.sink[tid] = tid < valid ? c.arena(A, row0 + tid)[d.sink_off + head] : 0.f;

    // Q fragments: warp w writes k-steps 2w and 2w + 1. Lane (g, t) holds rows g and g + 8,
    // dims 32t + i with i = 8(k / 2) + 2(k % 2) + {0, 4} (a0, a1) and + {1, 5} (a2, a3).
    #pragma unroll
    for (uint kk = 0; kk < 2; ++kk) {
        const uint k = 2 * warp + kk, i = 32 * t + 8 * (k >> 1) + 2 * (k & 1u);
        float q[2][6];
        #pragma unroll
        for (uint r = 0; r < 2; ++r) {
            const uint row = g + 8 * r;
            const float *src = c.arena(A, row0 + min(row, valid - 1u)) + d.q_off + head * HD + i;
            #pragma unroll
            for (uint e = 0; e < 6; ++e) q[r][e] = row < valid ? src[e] : 0.f;
        }
        sm.q[k][lane] = make_uint4(pack_f16(q[0][0], q[0][4]), pack_f16(q[1][0], q[1][4]),
                                   pack_f16(q[0][1], q[0][5]), pack_f16(q[1][1], q[1][5]));
    }
    __syncthreads();

    const bool row_ok[2] = {g < valid, g + 8 < valid};
    const uint row_pos[2] = {pos_lo + g, pos_lo + g + 8};
    const float sink[2] = {sm.sink[g], sm.sink[g + 8]};
    const auto *relb = reinterpret_cast<const float *>(PB + d.relbias_w);
    const auto *tables = reinterpret_cast<const uint64_t *>(f.table.value());
    const uint first = f.begin;
    const uint last = min(f.end, pos_hi / page_rows + 1u);
    const uint *mask = s.style != 0 && s.top != 0 && s.top < s.far ? mask_for(s, group, kv_head) : nullptr;
    const auto exact = [&](uint page) {
        const bool far = s.style != 0 && page < s.far;
        return !far || s.top >= s.far || (mask && ((mask[page / 32] >> (page % 32)) & 1u));
    };

    State st;
    #pragma unroll
    for (uint i = 0; i < 16; ++i) st.o[i][0] = st.o[i][1] = st.o[i][2] = st.o[i][3] = 0.f;
    st.m[0] = st.m[1] = -INFINITY;
    st.z[0] = st.z[1] = 0.f;
    uint item = 0;

    // Exact pages, two items each.
    for (uint base = first; base < last; base += 32) {
        const uint page = base + lane;
        uint bits = __ballot_sync(0xffffffffu, page < last && exact(page));
        while (bits) {
            const uint pg = base + __ffs(bits) - 1u;
            bits &= bits - 1u;
            for (uint half = 0; half < 2; ++half, ++item) {
                const uint start = pg * page_rows + half * Keys;
                if (item % Warps != warp || start > pos_hi) continue;
                const uint entry = f.head_table ? (pg - f.begin) * NKV + kv_head : pg - f.begin;
                const auto *words = reinterpret_cast<const uint32_t *>(tables[entry]);
                const uint at = kv_head * page_rows + half * Keys;
                const uint32_t *keys = words + size_t(at) * 16;
                const uint32_t *values = words + size_t(NKV * page_rows + at) * 16;
                const auto *scale = reinterpret_cast<const ink_f16 *>(words + 32 * NKV * page_rows);
                const ink_f16 *kscale = scale + at, *vscale = scale + NKV * page_rows + at;
                const bool masked = ragged || start + Keys - 1u > pos_lo;
                const bool relative = pos_lo < start + Keys - 1u + EXT;
                fold_tile(sm.q, st, lane, g, t,
                    [&](uint k) { return *reinterpret_cast<const uint4 *>(keys + k * 16 + 4 * t); },
                    [&](uint k) { return *reinterpret_cast<const uint2 *>(values + k * 16 + 2 * g); },
                    [&](float (&x)[8][4], float (&vs)[8][2]) {
                        #pragma unroll
                        for (uint hf = 0; hf < 2; ++hf) {
                            float (*table)[BiasStride] = sm.bias[warp];
                            if (relative) {
                                __syncwarp();
                                bias_table(table, sm, relb, int(pos_lo) - int(start + 32 * hf) - 31,
                                           d.lastbias, g, t);
                                __syncwarp();
                            }
                            #pragma unroll
                            for (uint jj = 0; jj < 4; ++jj) {
                                const uint j = 4 * hf + jj, k = 8 * j + 2 * t;
                                const float2 ks = __half22float2(*reinterpret_cast<const half2 *>(kscale + k));
                                const float2 sv = __half22float2(*reinterpret_cast<const half2 *>(vscale + k));
                                #pragma unroll
                                for (uint e = 0; e < 2; ++e) {
                                    const uint key = start + k + e;
                                    vs[j][e] = key <= pos_hi ? (e ? sv.y : sv.x) : 0.f;
                                    #pragma unroll
                                    for (uint r = 0; r < 2; ++r) {
                                        float logit = x[j][2 * r + e] * (e ? ks.y : ks.x);
                                        if (relative) logit += table[g + 8 * r][g + 8 * r + 31 - 8 * jj - 2 * t - e];
                                        logit -= sink[r];
                                        const bool ok = row_ok[r] && key <= row_pos[r];
                                        x[j][2 * r + e] = masked && !ok ? -INFINITY : logit;
                                    }
                                }
                            }
                        }
                    });
            }
        }
    }

    // Centroids of the unselected far pages, 64 pseudo-keys per item.
    if (s.style == 1 && s.top < s.far) {
        const auto *summary = reinterpret_cast<const sp::Wht2 *>(s.summary.value());
        uint *list = sm.cent[warp];
        const uint end = min(last, s.far);
        const auto fold_centroids = [&](uint count) {
            fold_tile(sm.q, st, lane, g, t,
                [&](uint k) {
                    const auto &e = summary[list[k < count ? k : 0] * NKV + kv_head];
                    return *reinterpret_cast<const uint4 *>(e.k_mean4 + 4 * t);
                },
                [&](uint k) {
                    const auto &e = summary[list[k < count ? k : 0] * NKV + kv_head];
                    return *reinterpret_cast<const uint2 *>(e.v_mean4 + 2 * g);
                },
                [&](float (&x)[8][4], float (&vs)[8][2]) {
                    #pragma unroll
                    for (uint j = 0; j < 8; ++j) {
                        #pragma unroll
                        for (uint e = 0; e < 2; ++e) {
                            const uint k = 8 * j + 2 * t + e;
                            const bool ok = k < count;
                            const auto &sum = summary[list[ok ? k : 0] * NKV + kv_head];
                            const float2 sc = __half22float2(*reinterpret_cast<const half2 *>(&sum.sc_kmean));
                            const float mass = sum.count == page_rows ? 4.85203026f : logf(float(sum.count));
                            vs[j][e] = ok ? sc.y : 0.f;
                            #pragma unroll
                            for (uint r = 0; r < 2; ++r) {
                                const float logit = x[j][2 * r + e] * sc.x + mass - sink[r];
                                x[j][2 * r + e] = ok && row_ok[r] ? logit : -INFINITY;
                            }
                        }
                    }
                });
        };
        uint fill = 0;
        for (uint base = first; base < end; base += 32) {
            const uint page = base + lane;
            const bool cent = page < end && !exact(page);
            const uint bits = __ballot_sync(0xffffffffu, cent);
            const uint at = fill + __popc(bits & ((1u << lane) - 1u));
            if (cent && at < Keys && item % Warps == warp) list[at] = page;
            fill += __popc(bits);
            if (fill >= Keys) {
                __syncwarp();
                if (item % Warps == warp) fold_centroids(Keys);
                ++item;
                fill -= Keys;
                __syncwarp();
                if (cent && at >= Keys && item % Warps == warp) list[at - Keys] = page;
            }
        }
        if (fill > 0) {
            __syncwarp();
            if (item % Warps == warp) fold_centroids(fill);
        }
    }

    #pragma unroll
    for (uint r = 0; r < 2; ++r) {
        st.z[r] += __shfl_xor_sync(0xffffffffu, st.z[r], 1);
        st.z[r] += __shfl_xor_sync(0xffffffffu, st.z[r], 2);
    }
    // The merge buffer shares memory with the bias tables.
    __syncthreads();
    const auto put = [&]() {
        #pragma unroll
        for (uint r = 0; r < 2; ++r) {
            const uint row = g + 8 * r;
            if (t == 0) { sm.merge.m[row] = st.m[r]; sm.merge.z[row] = st.z[r]; }
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                sm.merge.o[row][32 * t + i] = st.o[i][2 * r];
                sm.merge.o[row][32 * t + 16 + i] = st.o[i][2 * r + 1];
            }
        }
    };
    for (uint w = Warps - 1; w > 0; --w) {
        if (warp == w) put();
        __syncthreads();
        if (warp == w - 1) {
            #pragma unroll
            for (uint r = 0; r < 2; ++r) {
                const uint row = g + 8 * r;
                const float mb = sm.merge.m[row], zb = sm.merge.z[row];
                const float high = fmaxf(st.m[r], mb);
                const float wa = st.z[r] > 0.f ? expf(st.m[r] - high) : 0.f;
                const float wb = zb > 0.f ? expf(mb - high) : 0.f;
                st.m[r] = high;
                st.z[r] = st.z[r] * wa + zb * wb;
                #pragma unroll
                for (uint i = 0; i < 16; ++i) {
                    st.o[i][2 * r] = st.o[i][2 * r] * wa + sm.merge.o[row][32 * t + i] * wb;
                    st.o[i][2 * r + 1] = st.o[i][2 * r + 1] * wa + sm.merge.o[row][32 * t + 16 + i] * wb;
                }
            }
        }
        __syncthreads();
    }
    if (warp == 0) put();
    __syncthreads();
    for (uint r = 0; r < valid; ++r) {
        resolve_range(c.arena(A, row0 + r), f, head, tid, sm.merge.m[r], sm.merge.z[r],
                      sm.merge.o[r][tid], sm.scratch);
    }
}
} // namespace fold_tc
#endif

} // namespace

INK_KERNEL(k_wht_fold_pages) {
    __shared__ Fold tile;
    __shared__ float scratch[HD];
    fold_pages<false>(arg<FoldArgs>(packed_args), PB, A, tile, scratch);
}

INK_KERNEL(k_wht_fold_pages_kv4) {
    __shared__ Fold tile;
    __shared__ float scratch[HD];
    fold_pages<true>(arg<FoldArgs>(packed_args), PB, A, tile, scratch);
}

INK_KERNEL(k_wht_fold_pages_kv4_independent) {
    __shared__ Fold tile;
    __shared__ float scratch[HD];
    fold_pages<true, 1>(arg<FoldArgs>(packed_args), PB, A, tile, scratch);
}

INK_KERNEL(k_wht_fold_pages_kv4_kb1) {
    __shared__ Fold tile;
    __shared__ float scratch[HD];
    fold_pages<true, sp::subgroup, 1>(arg<FoldArgs>(packed_args), PB, A, tile, scratch);
}

INK_KERNEL(k_wht_fold_pages_kv4_kb2) {
    __shared__ Fold tile;
    __shared__ float scratch[HD];
    fold_pages<true, sp::subgroup, 2>(arg<FoldArgs>(packed_args), PB, A, tile, scratch);
}

#if defined(__CUDACC__)
// Grid (16-row groups, KV heads, 3 query heads), 128 threads; prefill only (`tiles` == 1).
extern "C" __global__ __launch_bounds__(128, 3) void k_wht_fold_pages_kv4_tc(
    [[maybe_unused]] const uchar *W, [[maybe_unused]] const uchar *PB,
    [[maybe_unused]] float *A, [[maybe_unused]] half *KV, [[maybe_unused]] float *CS,
    [[maybe_unused]] int *toks, INK_PACK_PARAM) {
    __shared__ fold_tc::Smem sm;
    fold_tc::fold_pages_tc(arg<FoldArgs>(packed_args), PB, A, sm);
}
#endif

INK_KERNEL(k_wht_merge_pages) {
    const auto f = arg<FoldArgs>(packed_args);
    const auto &a = f.sparse.base;
    const uint tid = threadIdx.x, h = blockIdx.y;
    float *act = a.chunk.arena(A, 0);
    const float *p = reinterpret_cast<const float *>(f.partial.value()) + h * (HD + 2);
    float high = -INFINITY, mass = 0.f, value = 0.f;
    for (uint t = 0; t < f.tiles; ++t) high = max(high, p[t * NH * (HD + 2)]);
    for (uint t = 0; t < f.tiles; ++t, p += NH * (HD + 2)) if (p[1] != 0.f) {
        const float w = expf(p[0] - high);
        mass += w * p[1];
        value += w * p[2 + tid];
    }
    __shared__ float scratch[HD];
    resolve_range(act, f, h, tid, high, mass, value, scratch);
}

// Stage one of the exact-recent hybrid, launched before WhtQuery: fold the eight native
// paged splits into the external [row][head][HD+2] buffer. Values stay in the original V
// basis; sink and gate are applied later, once, by the finish pass.
INK_KERNEL(k_wht_recent_save) {
    const auto a = arg<RecentArgs>(packed_args);
    const uint h = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    const float *part = a.chunk.arena(A, row) + a.chunk.attn.part_off + (h * PAGED_SPLITS) * (HD + 2);
    float *out = reinterpret_cast<float *>(a.recent.value()) + (row * NH + h) * (HD + 2);
    float m = -INFINITY, mass = 0.f, v = 0.f;
    for (uint s = 0; s < PAGED_SPLITS; ++s) {
        const float *p = part + s * (HD + 2);
        if (p[0] == -INFINITY) continue;
        if (m == -INFINITY) {
            m = p[0]; mass = p[1]; v = p[2 + tid];
            continue;
        }
        const float high = max(m, p[0]);
        const float old = expf(m - high), fresh = expf(p[0] - high);
        m = high;
        mass = mass * old + p[1] * fresh;
        v = v * old + p[2 + tid] * fresh;
    }
    if (tid == 0) { out[0] = m; out[1] = mass; }
    out[2 + tid] = v;
}

// Stage two, after the far folds packed {m, mass, rotated V} per head into A.part_off:
// undo the rotation and seasoning once, merge with the saved recent state, then apply
// the zero-logit sink and output gate once. Far pages always exist in this mode.
INK_KERNEL(k_wht_recent_finish) {
    const auto a = arg<RecentArgs>(packed_args);
    const auto &d = a.chunk.attn;
    const uint h = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    float *act = a.chunk.arena(A, row);
    const float *saved = reinterpret_cast<const float *>(a.recent.value())
        + (row * NH + h) * (HD + 2);
    float m = saved[0], mass = saved[1], v = saved[2 + tid];
    const float *far = act + d.part_off + h * (HD + 2);
    __shared__ float scratch[HD];
    pool::Wave32 wave;
    const float unrotated = pool::transform(wave, far[2 + tid], tid, scratch)
        * pool::sign(a.visit, h / 3, tid);
    const float merged = max(m, far[0]);
    const float old = expf(m - merged), fresh = expf(far[0] - merged);
    mass = mass * old + far[1] * fresh;
    v = v * old + unrotated * fresh;
    const float high = max(0.f, merged), w = expf(merged - high);
    const float norm = expf(-high) + mass * w;
    const uint i = h * HD + tid;
    act[d.out_off + i] = v * w / norm * sigm(act[d.gate_off + i]);
}

namespace {
struct FetchArgs {
    SparseArgs sparse;
    WideWords target;
    uint words;
};
static_assert(sizeof(FetchArgs) == 812 && alignof(FetchArgs) == 4);
} // namespace

// Fold masks remain per query group/KV head; the cold payloads each KV head requests are
// unioned over query groups into `target[g * words + word]`. One readback for this visit,
// before any backing transfer.
// Group = 1 unions each row's exact mask, so a per-row trial transfers exactly the
// pages some row asked for: no padded bits, no page beyond the caller's far cutoff.
namespace {
template<uint Group>
__device__ __forceinline__ void fetch_union(FetchArgs f) {
    const uint word = blockIdx.x * blockDim.x + threadIdx.x;
    if (word >= f.words) return;
    const auto &s = f.sparse;
    const uint groups = (s.base.chunk.tokens + Group - 1) / Group;
    for (uint g = 0; g < NKV; ++g) {
        uint bits = 0;
        for (uint q = 0; q < groups; ++q) bits |= mask_for(s, q, g)[word];
        reinterpret_cast<uint *>(f.target.value())[g * f.words + word] = bits;
    }
}

// Copies KV heads of cold pages into cache frames. `descs` holds pairs
// [source page, frame | head]: the source is page-locked host memory read over the bus
// (or any device address), and the frame keeps the page layout, so head g lands at the
// same offsets it has in the source. blockIdx.y picks one of the head's four regions
// (K codes, V codes, K scales, V scales), each `{offset, head stride, bytes}`, 16-byte multiples.
struct GatherArgs {
    WideWords descs;
    uint count;
    uint regions[4][3];
};
static_assert(sizeof(GatherArgs) == 60 && alignof(GatherArgs) == 4);

struct CacheLookupArgs {
    WideWords work;
    WideWords visit_slots;
    WideWords pinned_bases;
    WideWords page_to_frame;
    WideWords frame_slot;
    WideWords frame_meta;
    WideWords clock_hand;
    WideWords table;
    WideWords miss_descs;
    WideWords miss_count;
    WideWords stats;
    WideWords seg_bases[9];
    uint seg_firsts[9];
    uint num_segs;
    uint cap;
    uint max_frames;
    uint far;
    uint mask_words;
    uint hot_start;
    uint page_bytes;
    uint epoch;
};
static_assert(sizeof(CacheLookupArgs) == 228 && alignof(CacheLookupArgs) == 4);

struct GatherIndirectArgs {
    WideWords descs;
    WideWords count_ptr;
    uint regions[4][3];
};
static_assert(sizeof(GatherIndirectArgs) == 64 && alignof(GatherIndirectArgs) == 4);

__device__ __forceinline__ uint64_t cache_frame_addr(const CacheLookupArgs &a, uint frame) {
    uint64_t base = a.seg_bases[0].value();
    uint first = a.seg_firsts[0];
    #pragma unroll
    for (uint s = 1; s < 9; ++s) {
        if (s < a.num_segs && a.seg_firsts[s] <= frame) {
            base = a.seg_bases[s].value();
            first = a.seg_firsts[s];
        }
    }
    return base + uint64_t(frame - first) * uint64_t(a.page_bytes);
}
} // namespace

INK_KERNEL(k_wht_gather_heads) {
    const auto a = arg<GatherArgs>(packed_args);
    const auto *descs = reinterpret_cast<const uint64_t *>(a.descs.value());
    for (uint i = blockIdx.x; i < a.count; i += gridDim.x) {
        const uint64_t source = descs[2 * i], target = descs[2 * i + 1];
        const uint g = uint(target & 7u);
        const uint *region = a.regions[blockIdx.y];
        const uint64_t at = region[0] + uint64_t(g) * region[1];
        const auto *from = reinterpret_cast<const uint4 *>(source + at);
        auto *to = reinterpret_cast<uint4 *>((target & ~uint64_t(7)) + at);
        for (uint v = threadIdx.x; v < region[2] / 16u; v += blockDim.x) to[v] = from[v];
    }
}

INK_KERNEL(k_wht_gather_heads_indirect) {
    const auto a = arg<GatherIndirectArgs>(packed_args);
    const uint count = *reinterpret_cast<const uint *>(a.count_ptr.value());
    if (count == 0u) return;
    const auto *descs = reinterpret_cast<const uint64_t *>(a.descs.value());
    for (uint i = blockIdx.x; i < count; i += gridDim.x) {
        const uint64_t source = descs[2 * i], target = descs[2 * i + 1];
        const uint g = uint(target & 7u);
        const uint *region = a.regions[blockIdx.y];
        const uint64_t at = region[0] + uint64_t(g) * region[1];
        const auto *from = reinterpret_cast<const uint4 *>(source + at);
        auto *to = reinterpret_cast<uint4 *>((target & ~uint64_t(7)) + at);
        for (uint v = threadIdx.x; v < region[2] / 16u; v += blockDim.x) to[v] = from[v];
    }
}

// GPU-side per-head CLOCK cold page cache lookup & eviction (decode, batch=1).
// One warp per KV head (8 warps = 256 threads). Reads selector masks directly from `work`,
// updates `page_to_frame` / `frame_slot` / `frame_meta` / `clock_hand`, writes `table`, and
// emits `[source, target | head]` descriptors for `k_wht_gather_heads_indirect`.
INK_KERNEL(k_wht_cache_lookup) {
    const auto a = arg<CacheLookupArgs>(packed_args);
    const uint g = threadIdx.x >> 5;
    const uint lane = threadIdx.x & 31u;

    __shared__ uint s_logical[NKV][128];
    __shared__ uint s_pslot[NKV][128];
    __shared__ uint s_head_hits[NKV];
    __shared__ uint s_head_misses[NKV];
    __shared__ uint s_miss_base[NKV];
    __shared__ uint8_t s_miss[NKV][128];

    // Step A: warp-parallel deterministic scan of head g's selector mask over 0..hot_start.
    const uint *mask = reinterpret_cast<const uint *>(a.work.value())
        + size_t(g) * (a.far + a.mask_words) + a.far;
    const uint cold_words = (a.hot_start + 31u) >> 5;
    uint n_sel = 0u;
    for (uint base_w = 0u; base_w < cold_words; base_w += 32u) {
        const uint w = base_w + lane;
        uint bits = (w < cold_words) ? mask[w] : 0u;
        if (w < cold_words) {
            const uint rem = a.hot_start - (w << 5);
            if (rem < 32u) bits &= (1u << rem) - 1u;
        }
        const uint cnt = __popc(bits);
        uint inc = cnt;
        #pragma unroll
        for (uint d = 1u; d < 32u; d <<= 1) {
            const uint below = simd_shuffle(inc, int(lane >= d ? lane - d : lane));
            if (lane >= d) inc += below;
        }
        uint pos = n_sel + (inc - cnt);
        while (bits != 0u) {
            const uint b = uint(__ffs(int(bits)) - 1);
            if (pos < 128u) s_logical[g][pos] = (w << 5) + b;
            ++pos;
            bits &= bits - 1u;
        }
        n_sel += simd_shuffle(inc, 31);
        if (n_sel >= 128u) {
            n_sel = 128u;
            break;
        }
    }

    // Step B: Pass 1 - hit check and pin used frames with ref=1, used=epoch.
    const auto *visit_slots = reinterpret_cast<const uint *>(a.visit_slots.value());
    const auto *chunk_bases = reinterpret_cast<const uint64_t *>(a.pinned_bases.value());
    auto *p2f = reinterpret_cast<uint16_t *>(a.page_to_frame.value());
    auto *fslot = reinterpret_cast<uint *>(a.frame_slot.value()) + size_t(g) * a.max_frames;
    auto *fmeta = reinterpret_cast<uint *>(a.frame_meta.value()) + size_t(g) * a.max_frames;
    auto *hands = reinterpret_cast<uint *>(a.clock_hand.value());
    auto *table = reinterpret_cast<uint64_t *>(a.table.value());
    auto *descs = reinterpret_cast<uint64_t *>(a.miss_descs.value());

    uint local_hits = 0u, local_misses = 0u;
    for (uint i = lane; i < n_sel; i += 32u) {
        const uint logical = s_logical[g][i];
        const uint pslot = visit_slots[logical];
        s_pslot[g][i] = pslot;
        const uint16_t entry = p2f[size_t(pslot) * NKV + g];
        if (entry != 0u) {
            const uint frame = uint(entry) - 1u;
            fmeta[frame] = 0x80000000u | a.epoch;
            table[size_t(logical) * NKV + g] = cache_frame_addr(a, frame);
            s_miss[g][i] = 0u;
            ++local_hits;
        } else {
            s_miss[g][i] = 1u;
            ++local_misses;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_hits += simd_shuffle_xor(local_hits, off);
        local_misses += simd_shuffle_xor(local_misses, off);
    }
    if (lane == 0u) {
        s_head_hits[g] = local_hits;
        s_head_misses[g] = local_misses;
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
        uint total_h = 0u, total_m = 0u;
        #pragma unroll
        for (uint h = 0u; h < NKV; ++h) {
            s_miss_base[h] = total_m;
            total_h += s_head_hits[h];
            total_m += s_head_misses[h];
        }
        *reinterpret_cast<uint *>(a.miss_count.value()) = total_m;
        auto *stats = reinterpret_cast<uint64_t *>(a.stats.value());
        stats[0] += uint64_t(total_h);
        stats[1] += uint64_t(total_m);
    }
    __syncthreads();

    // Step C: Pass 2 - warp-parallel CLOCK victim selection per head.
    if (s_head_misses[g] == 0u) return;

    const uint cap = a.cap;
    const uint step = cap < 32u ? cap : 32u;
    uint hand = hands[g];
    if (hand >= cap) hand = 0u;
    uint out_idx = s_miss_base[g];

    for (uint i = 0u; i < n_sel; ++i) {
        if (!s_miss[g][i]) continue;
        uint victim = 0u;
        for (;;) {
            const bool active = lane < step;
            uint f = hand + lane;
            if (f >= cap) f -= cap;
            const uint meta = active ? fmeta[f] : 0x80000000u;
            const bool busy = (meta & 0x7FFFFFFFu) == a.epoch;
            const bool ref = (meta & 0x80000000u) != 0u;
            const uint avail_mask = uint(ink_ballot32(active && !busy && !ref));
            if (avail_mask != 0u) {
                const uint first = uint(__ffs(int(avail_mask)) - 1);
                if (active && lane < first && ref) fmeta[f] = meta & 0x7FFFFFFFu;
                victim = hand + first;
                if (victim >= cap) victim -= cap;
                hand = victim + 1u;
                if (hand >= cap) hand = 0u;
                break;
            } else {
                if (active && ref) fmeta[f] = meta & 0x7FFFFFFFu;
                hand += step;
                if (hand >= cap) hand -= cap;
            }
            #ifdef __CUDACC__
            __syncwarp();
            #endif
        }
        #ifdef __CUDACC__
        __syncwarp();
        #endif
        if (lane == 0u) {
            const uint old_entry = fslot[victim];
            if (old_entry != 0u) p2f[size_t(old_entry - 1u) * NKV + g] = 0u;
            const uint pslot = s_pslot[g][i];
            const uint logical = s_logical[g][i];
            fslot[victim] = pslot + 1u;
            fmeta[victim] = a.epoch;
            p2f[size_t(pslot) * NKV + g] = uint16_t(victim + 1u);
            const uint64_t faddr = cache_frame_addr(a, victim);
            table[size_t(logical) * NKV + g] = faddr;
            const uint64_t src = chunk_bases[pslot >> 8]
                + uint64_t(pslot & 255u) * uint64_t(a.page_bytes);
            descs[2u * out_idx] = src;
            descs[2u * out_idx + 1u] = faddr | uint64_t(g);
        }
        ++out_idx;
        #ifdef __CUDACC__
        __syncwarp();
        #endif
    }
    if (lane == 0u) hands[g] = hand;
}

INK_KERNEL(k_wht_fetch_union) {
    fetch_union<sp::subgroup>(arg<FetchArgs>(packed_args));
}

INK_KERNEL(k_wht_fetch_union_independent) {
    fetch_union<1>(arg<FetchArgs>(packed_args));
}
