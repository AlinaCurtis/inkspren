// TCQ9: routed expert `down` tables in our trellis code, 2.264 bits per weight (CUDA sm_75 prototype, 2026-12-25;
// docs/engine/BETTER_CODE.md in the workspace).
//
// Four neighbouring inputs of one output row are a tile of 9 bits. The tiles of 32 rows of one 4-input strip form a
// stream of 288 bits (first bit = top bit of word 0) that wraps around. A tile is read from a 16-bit window: its own
// 9 bits b (low) and the 7 bits a before them (high). Table row = (window ^ a * 157) & 4095, four INT8 in one word.
//
// Expert, 2304 x 326 bytes: 2304 FP16 row scales, then 72 blocks of 32 rows, each [quad 18][group 36] uint4. A group is
// 32 inputs = 8 strips; words 0..7 of strip s are quads 2s and 2s + 1, word 8 of strips 0..7 is in quads 16 and 17.
#include "decode_common.h"
#include "routed_gu_layout.h"
#include "routed_down_q8_layout.h"
#include "routed_q8.h"
#include "cuda_routed_s8.h"
#include "cuda_moe_v2.h"

#if defined(__CUDACC__)
#include "tcq9_table.h"


namespace {
using namespace ink_routed_gu;
using ink_moe_v2::magic_bias;

constexpr uint32_t tcq_expert_bytes = width * 326u;
constexpr uint32_t tcq_block_rows = 32u;
constexpr uint32_t tcq_groups = hidden / 32u;              // 36
constexpr uint32_t tcq_block_quads = 18u * tcq_groups;     // uint4 per block of 32 rows
constexpr uint32_t tcq_block_bytes = tcq_block_quads * 16u;
constexpr uint32_t tcq_scale_bytes = 2u * width;
static_assert(tcq_scale_bytes + width / tcq_block_rows * tcq_block_bytes == tcq_expert_bytes);

__device__ __forceinline__ float magic_float(int v) { return __int_as_float(v) - 12582912.0f; }
__device__ __forceinline__ float nan_value() { return __int_as_float(0x7fc00000); }

// x holds a tile's window at bits 2..17 (b at 2..10, a at 11..17). Returns the table row's byte offset.
__device__ __forceinline__ uint32_t tcq_offset(uint32_t x) {
    const uint32_t y = __umulhi(x & 0x3F800u, 628u << 21);  // a * 157 * 4
    return (x ^ y) & 0x3FFCu;
}
__device__ __forceinline__ uint32_t tcq_row(const uint32_t *table, uint32_t x) {
    return *reinterpret_cast<const uint32_t *>(reinterpret_cast<const char *>(table) + tcq_offset(x));
}

// Window of row r of a strip at bits 2..17, from the strip's nine words. r is a constant after unrolling.
__device__ __forceinline__ uint32_t tcq_window(const uint32_t (&w)[9], uint32_t r) {
    const uint32_t next = (9u * r + 10u) / 32u;             // word after the one that holds the upper half
    const uint32_t shift = 30u - (9u * r + 9u) + 32u * next;  // stream bit 9r + 8 lands on bit 2
    return __funnelshift_rc(next < 9u ? w[next] : 0u, w[(next + 8u) % 9u], shift);
}

struct DownQ8Planes {
    uint32_t ds[tcq_groups];
    uint32_t q[8][tcq_groups];
};

// Reduce and scatter: after the last step lane l holds the warp's sum of row l (modulo the row count).
template <uint32_t Half, uint32_t N>
__device__ __forceinline__ void tcq_scatter(float (&y)[N], uint32_t lane) {
    if constexpr (Half > 0u) {
        const bool upper = lane & Half;
        #pragma unroll
        for (uint32_t r = 0; r < Half; ++r) {
            const float keep = upper ? y[r + Half] : y[r], send = upper ? y[r] : y[r + Half];
            y[r] = keep + simd_shuffle_xor(send, int(Half));
        }
        tcq_scatter<Half / 2u>(y, lane);
    }
}

#if defined(INK_TCQ_BENCH)
// ---- Decode, first version: one block per row block (27.1 us per launch against 23.0 for the one below) ----
// Rows output rows (32 or 16) per block. Warps 0..7 own groups 0..31 of slot 0..7, warp 8 the last four groups of
// every slot. Each lane runs its 8 strips; the sums are then reduced and scattered over the warp, so that lane r ends
// with row r. Ahead = strips loaded ahead of their use.
template <uint32_t Rows, uint32_t Ahead, uint32_t Step, int Unroll, int Diag = 0>
__device__ __forceinline__ void tcq_down_post(const uint8_t *stack, const ExpertAddress *addresses,
    const float *scales, float *arena, uint32_t routes_off, uint32_t sum_off, const uint32_t *q, uint32_t *failed,
    const uint8_t *pb, float *cs, PostOffsets post, uint32_t *table) {
    static_assert(Rows == 32u || Rows == 16u);
    const float *routes = arena + routes_off;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const bool tail = tid >= 256u;
    const uint32_t slot = tail ? (tid - 256u) >> 2 : warp;
    const uint32_t grp = tail ? 32u + (tid & 3u) : lane;
    const uint32_t row0 = blockIdx.x * Rows;
    const float id = routes[slot];
    const uint8_t *base = nullptr;
    if (valid_route(id)) {
        const auto expert = uint32_t(id);
        base = addresses ? reinterpret_cast<const uint8_t *>(addresses[expert].down) : stack + expert * tcq_expert_bytes;
    }
    const uint4 *codes = reinterpret_cast<const uint4 *>(base + tcq_scale_bytes) + (row0 / 32u) * tcq_block_quads + grp;
    const auto &planes = reinterpret_cast<const DownQ8Planes *>(q)[slot];
    int acc[Rows];
    #pragma unroll
    for (uint32_t r = 0; r < Rows; ++r) acc[r] = magic_bias;
    // The first strips are on their way while the table is copied.
    uint4 lo[Ahead], hi[Ahead];
    uint32_t last[Ahead], x[Ahead];
    auto fetch = [&](uint32_t s, uint32_t k) {
        if (!base || (Diag == 1 && s >= Ahead)) return;
        lo[k] = __ldg(codes + 2u * s * tcq_groups);
        hi[k] = __ldg(codes + (2u * s + 1u) * tcq_groups);
        last[k] = __ldg(reinterpret_cast<const uint32_t *>(codes + (16u + (s >> 2)) * tcq_groups) + (s & 3u));
        x[k] = planes.q[s][grp];
    };
    #pragma unroll
    for (uint32_t k = 0; k < Ahead; ++k) {
        lo[k] = hi[k] = make_uint4(0, 0, 0, 0);
        last[k] = x[k] = 0;
        fetch(k, k);
    }
    const float d = base ? __half2float(__ushort_as_half(uint16_t(planes.ds[grp]))) : nan_value();
    if (tid < 256u && Diag != 3) {
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i)
            reinterpret_cast<uint4 *>(table)[tid + 256u * i] = __ldg(reinterpret_cast<const uint4 *>(tcq9_rows) + tid + 256u * i);
    }
    __syncthreads();
    #pragma unroll (Unroll)
    for (uint32_t s = 0; s < 8u; ++s) {
        const uint32_t w[9]{lo[0].x, lo[0].y, lo[0].z, lo[0].w, hi[0].x, hi[0].y, hi[0].z, hi[0].w, last[0]};
        const uint32_t xs = x[0];
        #pragma unroll
        for (uint32_t k = 0; k + 1u < Ahead; ++k) { lo[k] = lo[k + 1u]; hi[k] = hi[k + 1u]; last[k] = last[k + 1u]; x[k] = x[k + 1u]; }
        if (s + Ahead < 8u) fetch(s + Ahead, Ahead - 1u);
        auto rows = [&](uint32_t first) {
            #pragma unroll
            for (uint32_t r = 0; r < Rows; r += Step) {
                uint32_t v[Step];
                #pragma unroll
                for (uint32_t i = 0; i < Step; ++i) v[i] = Diag == 2 ? tcq_offset(tcq_window(w, first + r + i)) : tcq_row(table, tcq_window(w, first + r + i));
                #pragma unroll
                for (uint32_t i = 0; i < Step; ++i) acc[r + i] = ink_dot4_s8(v[i], xs, acc[r + i]);
            }
        };
        if (Rows == 32u || !(blockIdx.x & 1u)) rows(0u);
        else rows(16u);
    }
    float y[Rows];
    #pragma unroll
    for (uint32_t r = 0; r < Rows; ++r) y[r] = magic_float(acc[r]) * d;
    // The table is no longer needed: its space holds warp 8's part, then the finished values.
    __syncthreads();
    auto *part = reinterpret_cast<float (*)[8][4]>(table);
    if (tail) {
        #pragma unroll
        for (uint32_t r = 0; r < Rows; ++r) part[r][slot][lane & 3u] = y[r];
    }
    __syncthreads();
    auto *values = reinterpret_cast<float (*)[8]>(table + 32u * 8u * 4u);
    if (!tail) {
        if constexpr (Rows == 16u) {
            #pragma unroll
            for (uint32_t r = 0; r < Rows; ++r) y[r] += simd_shuffle_xor(y[r], 16);
        }
        tcq_scatter<Rows / 2u>(y, lane);
        const uint32_t r = lane % Rows;
        if (lane < Rows) {
            const float rest = (part[r][slot][0] + part[r][slot][1]) + (part[r][slot][2] + part[r][slot][3]);
            const float scale = base ? __half2float(__ushort_as_half(reinterpret_cast<const uint16_t *>(base)[row0 + r])) : 0.0f;
            values[r][slot] = (y[0] + rest) * scale;
        }
    }
    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, residual = 0.0f;
    float taps[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t row = row0 + tid;
    const bool early_residual = post.residual != sum_off;
    float *h = cs + post.history + 3u * row;
    if (tid < Rows) {
        const float *w = reinterpret_cast<const float *>(pb + post.convw) + 4u * row;
        h0 = h[0]; h1 = h[1]; h2 = h[2];
        taps[0] = w[0]; taps[1] = w[1]; taps[2] = w[2]; taps[3] = w[3];
        if (early_residual) residual = arena[post.residual + row];
    }
    __syncthreads();
    if (tid < Rows) {
        float sum;
        if (!routed_fold<1>(scales, values[tid], routes, sum)) {
            atomicOr(failed, 1u);
            sum = nan_value();
        }
        arena[sum_off + row] = sum;
        if (!early_residual) residual = arena[post.residual + row];
        const float conv = moe_post_conv(taps, h0, h1, h2, sum);
        h[0] = h1; h[1] = h2; h[2] = sum;
        arena[post.out + row] = moe_post_output(residual, sum, conv);
    }
}

#endif // INK_TCQ_BENCH

// ---- Decode: down + post for one token, spread evenly over the SMs (idea: Carbon, 2026-12-25) ----
// The work is 72 row blocks x 9 warps (warps 0..7: groups 0..31 of one slot; warp 8: the last four groups of all slots).
// One block per SM: its warps 0..8 take the row block of its number, the warps above take the row blocks past the grid
// width, one piece each. The last warp to finish a row block adds up its nine pieces and writes the result.
// Any grid width gives the same output. tcq_far is shared by all launches, so they must not overlap (one decode stream).
constexpr uint32_t tcq_row_blocks = width / tcq_block_rows;  // 72
struct TcqPieces {
    float main[8][32];                                      // slot, row
    float scale[8][32];
    float tail[32][8];                                      // row, slot
};
__device__ TcqPieces tcq_far[tcq_row_blocks];
__device__ uint32_t tcq_far_done[tcq_row_blocks];            // back to 0 after every launch

template <uint32_t Warps, uint32_t Ahead, int Unroll>
__device__ __forceinline__ void tcq_down_post_even(const uint8_t *stack, const ExpertAddress *addresses,
    const float *scales, float *arena, uint32_t routes_off, uint32_t sum_off, const uint32_t *q, uint32_t *failed,
    const uint8_t *pb, float *cs, PostOffsets post, uint32_t *table, TcqPieces &near, uint32_t &near_done) {
    const float *routes = arena + routes_off;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    constexpr uint32_t copiers = Warps >= 16u ? 512u : 256u;
    uint4 rows[1024u / copiers];
    if (tid < copiers) {
        #pragma unroll
        for (uint32_t i = 0; i < 1024u / copiers; ++i) rows[i] = __ldg(reinterpret_cast<const uint4 *>(tcq9_rows) + tid + copiers * i);
    }
    // Piece number: 9 * row block + part.
    const uint32_t grid = gridDim.x < tcq_row_blocks ? gridDim.x : tcq_row_blocks, pieces = tcq_row_blocks * 9u;
    const uint32_t step = (Warps - 9u) * gridDim.x;
    uint32_t piece = warp < 9u ? 9u * blockIdx.x + warp : 9u * grid + (warp - 9u) * gridDim.x + blockIdx.x;
    if (warp < 9u && blockIdx.x >= tcq_row_blocks) piece = pieces;
    bool copied = false;
    do {
        const uint32_t rb = piece / 9u, part = piece % 9u;
        const bool any = piece < pieces, tail = part == 8u;
        const uint32_t slot = tail ? lane >> 2 : part, grp = tail ? 32u + (lane & 3u) : lane;
        const float id = any ? routes[slot] : -1.0f;
        const uint8_t *base = nullptr;
        if (any && valid_route(id)) {
            const auto expert = uint32_t(id);
            base = addresses ? reinterpret_cast<const uint8_t *>(addresses[expert].down) : stack + expert * tcq_expert_bytes;
        }
        const uint4 *codes = reinterpret_cast<const uint4 *>(base + tcq_scale_bytes) + rb * tcq_block_quads + grp;
        const auto &planes = reinterpret_cast<const DownQ8Planes *>(q)[slot];
        int acc[32];
        #pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) acc[r] = magic_bias;
        uint4 lo[Ahead], hi[Ahead], last4 = make_uint4(0, 0, 0, 0);
        uint32_t last[Ahead], x[Ahead];
        auto fetch = [&](uint32_t s, uint32_t k) {
            if (!base) return;
            lo[k] = __ldg(codes + 2u * s * tcq_groups);
            hi[k] = __ldg(codes + (2u * s + 1u) * tcq_groups);
            if ((s & 3u) == 0u) last4 = __ldg(codes + (16u + (s >> 2)) * tcq_groups);
            last[k] = (s & 3u) == 0u ? last4.x : (s & 3u) == 1u ? last4.y : (s & 3u) == 2u ? last4.z : last4.w;
            x[k] = __ldg(&planes.q[s][grp]);
        };
        #pragma unroll
        for (uint32_t k = 0; k < Ahead; ++k) {
            lo[k] = hi[k] = make_uint4(0, 0, 0, 0);
            last[k] = x[k] = 0;
            fetch(k, k);
        }
        const float d = base ? __half2float(__ushort_as_half(uint16_t(__ldg(&planes.ds[grp])))) : nan_value();
        if (!copied) {
            if (tid < copiers) {
                #pragma unroll
                for (uint32_t i = 0; i < 1024u / copiers; ++i) reinterpret_cast<uint4 *>(table)[tid + copiers * i] = rows[i];
            }
            if (tid == 0u) near_done = 0u;
            __syncthreads();
            copied = true;
        }
        if (!any) break;
        #pragma unroll (Unroll)
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t w[9]{lo[0].x, lo[0].y, lo[0].z, lo[0].w, hi[0].x, hi[0].y, hi[0].z, hi[0].w, last[0]};
            const uint32_t xs = x[0];
            #pragma unroll
            for (uint32_t k = 0; k + 1u < Ahead; ++k) { lo[k] = lo[k + 1u]; hi[k] = hi[k + 1u]; last[k] = last[k + 1u]; x[k] = x[k + 1u]; }
            if (s + Ahead < 8u) fetch(s + Ahead, Ahead - 1u);
            #pragma unroll
            for (uint32_t r = 0; r < 32u; r += 8u) {
                uint32_t v[8];
                #pragma unroll
                for (uint32_t i = 0; i < 8u; ++i) v[i] = tcq_row(table, tcq_window(w, r + i));
                #pragma unroll
                for (uint32_t i = 0; i < 8u; ++i) acc[r + i] = ink_dot4_s8(v[i], xs, acc[r + i]);
            }
        }
        float y[32];
        #pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) y[r] = magic_float(acc[r]) * d;
        const bool local = warp < 9u;
        TcqPieces &to = local ? near : tcq_far[rb];
        if (tail) {                                         // four lanes per slot: (p0 + p1) + (p2 + p3), eight rows each
            #pragma unroll
            for (uint32_t r = 0; r < 16u; ++r) {
                const float keep = lane & 1u ? y[r + 16u] : y[r], send = lane & 1u ? y[r] : y[r + 16u];
                y[r] = keep + simd_shuffle_xor(send, 1);
            }
            #pragma unroll
            for (uint32_t r = 0; r < 8u; ++r) {
                const float keep = lane & 2u ? y[r + 8u] : y[r], send = lane & 2u ? y[r] : y[r + 8u];
                to.tail[(lane & 1u) * 16u + (lane & 2u) * 4u + r][slot] = keep + simd_shuffle_xor(send, 2);
            }
        } else {
            tcq_scatter<16u>(y, lane);
            to.main[slot][lane] = y[0];
            to.scale[slot][lane] = base ? __half2float(__ushort_as_half(reinterpret_cast<const uint16_t *>(base)[rb * 32u + lane])) : 0.0f;
        }
        __threadfence();
        __syncwarp();
        uint32_t before = 0u;
        if (lane == 0u) before = atomicAdd(local ? &near_done : &tcq_far_done[rb], 1u);
        before = __shfl_sync(~0u, before, 0);
        if (before == 8u) {                                 // this warp was the last one
            __threadfence();
            const uint32_t row = rb * 32u + lane;
            const float *taps_at = reinterpret_cast<const float *>(pb + post.convw) + 4u * row;
            float *h = cs + post.history + 3u * row;
            const bool early_residual = post.residual != sum_off;
            const float h0 = h[0], h1 = h[1], h2 = h[2], taps[4]{taps_at[0], taps_at[1], taps_at[2], taps_at[3]};
            float residual = early_residual ? arena[post.residual + row] : 0.0f, values[8], sum;
            #pragma unroll
            for (uint32_t k = 0; k < 8u; ++k) values[k] = (to.main[k][lane] + to.tail[lane][k]) * to.scale[k][lane];
            if (!routed_fold<1>(scales, values, routes, sum)) {
                atomicOr(failed, 1u);
                sum = nan_value();
            }
            arena[sum_off + row] = sum;
            if (!early_residual) residual = arena[post.residual + row];
            const float conv = moe_post_conv(taps, h0, h1, h2, sum);
            h[0] = h1; h[1] = h2; h[2] = sum;
            arena[post.out + row] = moe_post_output(residual, sum, conv);
            if (!local && lane == 0u) tcq_far_done[rb] = 0u;
        }
        piece += step;
    } while (warp >= 9u && piece < pieces);
}

// ---- Prefill: jobs of 1, 2 or 4 tiles of 16 tokens of one expert (the engine's pair queue) ----
// Warps x 16 output rows per block. Activations are staged as in cuda_moe_v2.h, codes per stage of 4 groups (128 inputs)
// go to shared memory as they lie in the record. The A rows of an mma are rows 2i and 2i + 1: their two windows are
// neighbours in the stream, so one funnel shift of one word pair gives both.
constexpr uint32_t tcq_stage_words = 4u * 72u;             // code words per block of 32 rows and stage

template <uint32_t Warps, uint32_t NTmax>
struct TcqShared {
    uint32_t table[4096];
    uint32_t x[NTmax * 16 * ink_moe_v2::xs_words];
    uint32_t codes[Warps / 2][tcq_stage_words];
};

template <uint32_t Total, uint32_t Threads>
struct TcqStage {                                          // 16-byte pieces loaded one stage ahead by all threads
    static constexpr uint32_t items = (Total + Threads - 1) / Threads;
    uint4 v[items];
};

__device__ __forceinline__ void tcq_copy_table(uint32_t *table, uint32_t threads) {
    for (uint32_t i = threadIdx.x; i < 1024u; i += threads)
        reinterpret_cast<uint4 *>(table)[i] = __ldg(reinterpret_cast<const uint4 *>(tcq9_rows) + i);
}

template <bool Indirect, uint32_t NT, uint32_t Warps, uint32_t NTmax>
__device__ __forceinline__ void tcq_project(const uint8_t *stack, const ExpertAddress *addresses, const Q8Group *q8,
    float *out, const uint32_t *perm, const Tile (&tiles)[NT], TcqShared<Warps, NTmax> &sh) {
    using namespace ink_moe_v2;
    constexpr uint32_t threads = Warps * 32u, blocks = Warps / 2u;
    constexpr uint32_t x_total = NT * 16u * xs_chunks, c_total = blocks * 72u;
    const ink_routed_s8::Layout mma{threadIdx.x & 31u};
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, w = lane & 3u;
    const uint32_t first_row = blockIdx.x * Warps * 16u;
    const uint32_t row = first_row + warp * 16u + 2u * (lane >> 2);      // this lane's A rows: row, row + 1
    const uint8_t *base = Indirect ? reinterpret_cast<const uint8_t *>(addresses[tiles[0].expert].down)
                                   : stack + tiles[0].expert * tcq_expert_bytes;
    F32x8 values[NT]{};
    float scale[2] = {0.0f, 0.0f};
    if (base) {
        const auto *halves = reinterpret_cast<const uint16_t *>(base) + row;
        const uint16_t s0 = halves[0], s1 = halves[1];
        // Activation pieces: token rows of this block's tiles.
        TcqStage<x_total, threads> xs;
        uint32_t x_at[xs.items];
        const auto *xbase = reinterpret_cast<const uint4 *>(q8);
        #pragma unroll
        for (uint32_t k = 0; k < xs.items; ++k) {
            const uint32_t i = tid + threads * k, token = i / xs_chunks, t = token / 16u, column = token % 16u;
            uint32_t tile_first = tiles[0].first, tile_count = tiles[0].count;
            #pragma unroll
            for (uint32_t u = 1; u < NT; ++u) if (t == u) { tile_first = tiles[u].first; tile_count = tiles[u].count; }
            x_at[k] = i < x_total && (NT > 1 || column < tile_count)
                ? perm[tile_first + column] * (tcq_groups * 9u / 4u) + i % xs_chunks : none;
        }
        // Code pieces: [block of 32 rows][quad][group of the stage].
        TcqStage<c_total, threads> cs;
        const uint4 *cbase = reinterpret_cast<const uint4 *>(base + tcq_scale_bytes) + (first_row / 32u) * tcq_block_quads;
        auto fetch = [&](uint32_t stage) {
            #pragma unroll
            for (uint32_t k = 0; k < xs.items; ++k)
                xs.v[k] = x_at[k] != none ? __ldg(xbase + x_at[k] + stage * xs_chunks) : make_uint4(0, 0, 0, 0);
            #pragma unroll
            for (uint32_t k = 0; k < cs.items; ++k) {
                const uint32_t i = tid + threads * k, in = i % 72u;
                if (i < c_total) cs.v[k] = __ldg(cbase + (i / 72u) * tcq_block_quads + (in / 4u) * tcq_groups + in % 4u + 4u * stage);
            }
        };
        #pragma unroll
        for (uint32_t k = 0; k < cs.items; ++k) cs.v[k] = make_uint4(0, 0, 0, 0);
        // The window of row 2i starts at stream bit 9r - 7; both rows' windows lie in the 25 bits from there.
        const uint32_t start = (9u * (row & 31u) + 281u) % 288u, shift = start & 31u;
        const uint32_t hi = start >> 5, lo = hi == 8u ? 0u : hi + 1u;
        const uint32_t hi_at = hi == 8u ? 64u : hi, hi_step = hi == 8u ? 1u : 8u;
        const uint32_t lo_at = lo == 8u ? 64u : lo, lo_step = lo == 8u ? 1u : 8u;
        const uint32_t *codes = sh.codes[warp >> 1];
        fetch(0);
        constexpr uint32_t stages = tcq_groups / xs_groups;
        #pragma unroll 1
        for (uint32_t stage = 0; stage < stages; ++stage) {
            #pragma unroll
            for (uint32_t k = 0; k < xs.items; ++k)
                if (tid + threads * k < x_total) reinterpret_cast<uint4 *>(sh.x)[tid + threads * k] = xs.v[k];
            #pragma unroll
            for (uint32_t k = 0; k < cs.items; ++k) {
                const uint32_t i = tid + threads * k, in = i % 72u;
                if (i < c_total) reinterpret_cast<uint4 *>(sh.codes[i / 72u])[(in % 4u) * 18u + in / 4u] = cs.v[k];
            }
            __syncthreads();
            if (stage + 1u < stages) fetch(stage + 1u);
            #pragma unroll 1
            for (uint32_t kk = 0; kk < xs_groups; ++kk) {
                uint32_t a[2][2];
                #pragma unroll
                for (uint32_t s = 0; s < 2; ++s) {
                    const uint32_t strip = 4u * s + w;
                    const uint32_t both = __funnelshift_lc(codes[kk * 72u + lo_at + strip * lo_step],
                                                           codes[kk * 72u + hi_at + strip * hi_step], shift);
                    a[0][s] = tcq_row(sh.table, both >> 14);
                    a[1][s] = tcq_row(sh.table, both >> 5);
                }
                I32x8 dots[NT];
                acc_reset<true>(dots);
                #pragma unroll
                for (uint32_t s = 0; s < 2; ++s) {
                    #pragma unroll
                    for (uint32_t t = 0; t < NT; ++t) {
                        const uint32_t b0 = x_word(sh.x, t, mma.b_column(0), kk, 4u * s + w);
                        const uint32_t b1 = x_word(sh.x, t, mma.b_column(1), kk, 4u * s + w);
                        ink_routed_s8::accumulate(a[0][s], a[1][s], b0, b1, dots[t]);
                    }
                }
                #pragma unroll
                for (uint32_t t = 0; t < NT; ++t) {
                    #pragma unroll
                    for (uint32_t i = 0; i < 8; ++i)
                        values[t][i] += acc_float<true>(dots[t][i]) * x_scale(sh.x, t, mma.c_column(i), kk);
                }
            }
            __syncthreads();
        }
        scale[0] = __half2float(__ushort_as_half(s0));
        scale[1] = __half2float(__ushort_as_half(s1));
    }
    #pragma unroll
    for (uint32_t t = 0; t < NT; ++t) {
        // Cells i and i + 2 are rows `row` and `row + 1` of one token; written together they fill whole memory sectors.
        #pragma unroll
        for (uint32_t k = 0; k < 4; ++k) {
            const uint32_t i = 4u * (k / 2u) + k % 2u, col = mma.c_column(i);
            if (NT > 1 || col < tiles[t].count)
                *reinterpret_cast<float2 *>(out + perm[tiles[t].first + col] * width + row) =
                    base ? make_float2(values[t][i] * scale[0], values[t][i + 2u] * scale[1]) : make_float2(nan_value(), nan_value());
        }
    }
}

template <bool Indirect, uint32_t Warps, uint32_t NTmax>
__device__ __forceinline__ void tcq_pair_job(const uint8_t *stack, const ExpertAddress *addresses, const Q8Group *q8,
    float *out, const uint32_t *perm, const Tile *matrix, uint32_t job, TcqShared<Warps, NTmax> &sh) {
    const uint32_t bt = job >> 2, take = (job & 3u) + 1u;
    if constexpr (NTmax == 4u) {
        if (take == 4u) {
            const Tile t4[4]{matrix[bt], matrix[bt + 1], matrix[bt + 2], matrix[bt + 3]};
            tcq_project<Indirect, 4>(stack, addresses, q8, out, perm, t4, sh);
            return;
        }
    }
    if (take >= 2u) {
        #pragma unroll 1
        for (uint32_t i = 0; i < take; i += 2u) {
            const Tile t2[2]{matrix[bt + i], matrix[bt + i + 1u]};
            tcq_project<Indirect, 2>(stack, addresses, q8, out, perm, t2, sh);
        }
    } else {
        const Tile t1[1]{matrix[bt]};
        tcq_project<Indirect, 1>(stack, addresses, q8, out, perm, t1, sh);
    }
}

// ---- Experts with few tokens, and single tokens outside decode: up to W tokens, FP32 activations ----
// 128 threads and 32 output rows per block; thread i owns strips i, i + 128, i + 256.
template <uint32_t W>
__device__ __forceinline__ void tcq_sparse(const uint8_t *base, const float *const (&x)[W], float *const (&out)[W],
                                           const uint32_t *table, float (*part)[32]) {
    constexpr uint32_t rows = 32u / W;                     // rows per pass: 32 sums per lane in all
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, row0 = blockIdx.x * 32u;
    const uint4 *codes = reinterpret_cast<const uint4 *>(base + tcq_scale_bytes) + blockIdx.x * tcq_block_quads;
    #pragma unroll
    for (uint32_t first = 0; first < 32u; first += rows) {
        float y[32];
        #pragma unroll
        for (uint32_t i = 0; i < 32u; ++i) y[i] = 0.0f;
        #pragma unroll 1
        for (uint32_t i = tid; i < 288u && base; i += 128u) {
            const uint32_t g = i >> 3, s = i & 7u;
            const uint4 lo = __ldg(codes + 2u * s * tcq_groups + g), hi = __ldg(codes + (2u * s + 1u) * tcq_groups + g);
            const uint32_t w[9]{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w,
                                __ldg(reinterpret_cast<const uint32_t *>(codes + (16u + (s >> 2)) * tcq_groups + g) + (s & 3u))};
            float4 xv[W];
            #pragma unroll
            for (uint32_t t = 0; t < W; ++t)
                xv[t] = x[t] ? *reinterpret_cast<const float4 *>(x[t] + 4u * i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (uint32_t r = 0; r < rows; ++r) {
                const int v = int(tcq_row(table, tcq_window(w, first + r)));
                const float a = float(int8_t(v)), b = float(int8_t(v >> 8)), c = float(int8_t(v >> 16)), d = float(v >> 24);
                #pragma unroll
                for (uint32_t t = 0; t < W; ++t)
                    y[t * rows + r] = fmaf(d, xv[t].w, fmaf(c, xv[t].z, fmaf(b, xv[t].y, fmaf(a, xv[t].x, y[t * rows + r]))));
            }
        }
        tcq_scatter<16>(y, lane);
        part[warp][lane] = y[0];
        __syncthreads();
        if (warp == 0u) {
            const uint32_t t = lane / rows, row = row0 + first + lane % rows;
            float *o = nullptr;
            #pragma unroll
            for (uint32_t k = 0; k < W; ++k) if (k == t) o = out[k];
            if (o) o[row] = base ? ((part[0][lane] + part[1][lane]) + (part[2][lane] + part[3][lane])) *
                                       __half2float(__ushort_as_half(reinterpret_cast<const uint16_t *>(base)[row])) : nan_value();
        }
        __syncthreads();
    }
}

struct Rows { uint32_t x, routes, y; int32_t stride; };
static_assert(sizeof(Rows) == 16);

template <bool Indirect>
__device__ __forceinline__ const uint8_t *tcq_base(const uint8_t *stack, const ExpertAddress *addresses, uint32_t id) {
    return Indirect ? reinterpret_cast<const uint8_t *>(addresses[id].down) : stack + id * tcq_expert_bytes;
}

template <bool Indirect>
__device__ __forceinline__ void tcq_single(const uint8_t *stack, const ExpertAddress *addresses, const float *arena,
    const float *act, float *out, Rows rows, uint32_t *table, float (*part)[32]) {
    const uint32_t slot = blockIdx.y, token = blockIdx.z, at = token * slots + slot;
    const float id = arena[rows.routes + int64_t(token) * rows.stride + slot];
    const float *const x[1]{act + at * hidden};
    float *const o[1]{out + at * width};
    tcq_copy_table(table, 128u);
    __syncthreads();
    tcq_sparse<1>(valid_route(id) ? tcq_base<Indirect>(stack, addresses, uint32_t(id)) : nullptr, x, o, table, part);
}

template <bool Indirect>
__device__ __forceinline__ void tcq_grouped(const uint8_t *stack, const ExpertAddress *addresses, const float *act,
    float *out, const uint32_t *perm, const Tile *tiles, uint32_t count, uint32_t *table, float (*part)[32]) {
    if (blockIdx.y < count) tcq_copy_table(table, 128u);
    __syncthreads();
    for (uint32_t k = blockIdx.y; k < count; k += gridDim.y) {
        const Tile tile = tiles[k];
        const uint8_t *base = tcq_base<Indirect>(stack, addresses, tile.expert);
        if (tile.count == 1u) {
            const uint32_t a = perm[tile.first];
            const float *const x[1]{act + a * hidden};
            float *const o[1]{out + a * width};
            tcq_sparse<1>(base, x, o, table, part);
        } else {
            uint32_t a[4];
            #pragma unroll
            for (uint32_t t = 0; t < 4u; ++t) a[t] = t < tile.count ? perm[tile.first + t] : ~0u;
            const float *const x[4]{act + a[0] * hidden, act + a[1] * hidden, a[2] != ~0u ? act + a[2] * hidden : nullptr,
                                    a[3] != ~0u ? act + a[3] * hidden : nullptr};
            float *const o[4]{out + a[0] * width, out + a[1] * width, a[2] != ~0u ? out + a[2] * width : nullptr,
                              a[3] != ~0u ? out + a[3] * width : nullptr};
            tcq_sparse<4>(base, x, o, table, part);
        }
    }
}
} // namespace

#define TCQ_SPARSE(MODE, INDIRECT) \
extern "C" __global__ __launch_bounds__(128) void k_routed_down_tcq9_##MODE( \
    const uint8_t *stack, const ExpertAddress *addresses, const float *arena, const float *act, float *out, Rows rows) { \
    __shared__ __align__(16) uint32_t table[4096]; \
    __shared__ float part[4][32]; \
    tcq_single<INDIRECT>(stack, addresses, arena, act, out, rows, table, part); \
} \
extern "C" __global__ __launch_bounds__(128) void k_grouped_down_tcq9_##MODE( \
    const uint8_t *stack, const ExpertAddress *addresses, const float *act, float *out, const uint32_t *perm, \
    const Tile *tiles, const uint32_t *count) { \
    __shared__ __align__(16) uint32_t table[4096]; \
    __shared__ float part[4][32]; \
    tcq_grouped<INDIRECT>(stack, addresses, act, out, perm, tiles, *count, table, part); \
} \
/* One N16 tile per job: the path without the pair queue. */ \
extern "C" __global__ __launch_bounds__(256) void k_routed_down_mmq_tcq9_##MODE##_v2( \
    const uint8_t *stack, const ExpertAddress *addresses, const Q8Group *q8, float *out, const uint32_t *perm, \
    const Tile *tiles, const uint32_t *counts, uint32_t sparse_capacity) { \
    __shared__ __align__(16) TcqShared<8, 1> sh; \
    if (blockIdx.y < counts[1]) tcq_copy_table(sh.table, 256u); \
    for (uint32_t y = blockIdx.y; y < counts[1]; y += gridDim.y) { \
        const Tile t1[1]{tiles[sparse_capacity + y]}; \
        tcq_project<INDIRECT>(stack, addresses, q8, out, perm, t1, sh); \
    } \
}
TCQ_SPARSE(direct, false)
TCQ_SPARSE(indirect, true)
#undef TCQ_SPARSE

#define TCQ_PAIR(MODE, INDIRECT, NAME, WARPS, NTMAX) \
extern "C" __global__ __launch_bounds__(WARPS * 32) void k_routed_down_mmq_tcq9_##MODE##_pair_v2##NAME( \
    const uint8_t *stack, const ExpertAddress *addresses, const Q8Group *q8, float *out, const uint32_t *perm, \
    const Tile *tiles, const uint32_t *counts, uint32_t sparse_capacity, uint32_t matrix_capacity) { \
    __shared__ __align__(16) TcqShared<WARPS, NTMAX> sh; \
    const Tile *matrix = tiles + sparse_capacity; \
    const uint32_t *queue = reinterpret_cast<const uint32_t *>(matrix + matrix_capacity); \
    if (blockIdx.y < counts[2]) tcq_copy_table(sh.table, WARPS * 32u); \
    for (uint32_t y = blockIdx.y; y < counts[2]; y += gridDim.y) \
        tcq_pair_job<INDIRECT>(stack, addresses, q8, out, perm, matrix, queue[y], sh); \
}
TCQ_PAIR(direct, false, , 8, 4)
TCQ_PAIR(indirect, true, , 8, 4)
#if defined(INK_TCQ_BENCH)
#endif
#undef TCQ_PAIR

#define TCQ_DOWN_POST_EVEN(NAME, WARPS, ...) \
extern "C" __global__ __launch_bounds__(WARPS * 32) void k_mmvq_down_post_tcq9##NAME( \
    const uint8_t *stack, const ExpertAddress *table, const float *scales, float *arena, \
    uint32_t routes, uint32_t sum, const uint32_t *q, uint32_t *failed, const uint8_t *pb, \
    float *cs, PostOffsets post) { \
    __shared__ __align__(16) uint32_t rows[4096]; \
    __shared__ TcqPieces near; \
    __shared__ uint32_t near_done; \
    tcq_down_post_even<WARPS, __VA_ARGS__>(stack, table, scales, arena, routes, sum, q, failed, pb, cs, post, rows, near, near_done); \
}
TCQ_DOWN_POST_EVEN(, 16, 2, 8)                              // 46 blocks x 512 threads
#if defined(INK_TCQ_BENCH)
TCQ_DOWN_POST_EVEN(_e15, 15, 1, 1)
TCQ_DOWN_POST_EVEN(_e17u8, 17, 1, 8)
#endif
#undef TCQ_DOWN_POST_EVEN

#if defined(INK_TCQ_BENCH)
#define TCQ_DOWN_POST(NAME, ROWS, AHEAD, ...) \
extern "C" __global__ __launch_bounds__(288) void k_mmvq_down_post_tcq9##NAME( \
    const uint8_t *stack, const ExpertAddress *table, const float *scales, float *arena, \
    uint32_t routes, uint32_t sum, const uint32_t *q, uint32_t *failed, const uint8_t *pb, \
    float *cs, PostOffsets post) { \
    __shared__ __align__(16) uint32_t rows[4096]; \
    tcq_down_post<ROWS, AHEAD, __VA_ARGS__>(stack, table, scales, arena, routes, sum, q, failed, pb, cs, post, rows); \
}
TCQ_DOWN_POST(_old, 32, 1, 8, 1)
TCQ_DOWN_POST(_a2, 32, 2, 8, 1)
TCQ_DOWN_POST(_a1u4, 32, 1, 8, 4)
TCQ_DOWN_POST(_a1u8, 32, 1, 8, 8)
TCQ_DOWN_POST(_a3, 32, 3, 8, 1)
TCQ_DOWN_POST(_s4, 32, 2, 4, 1)
TCQ_DOWN_POST(_s16, 32, 2, 16, 1)
TCQ_DOWN_POST(_u2, 32, 2, 8, 2)
TCQ_DOWN_POST(_u8, 32, 2, 8, 8)
TCQ_DOWN_POST(_r16, 16, 1, 8, 1)
TCQ_DOWN_POST(_r16u2, 16, 1, 8, 2)
TCQ_DOWN_POST(_d1, 32, 2, 8, 1, 1)
TCQ_DOWN_POST(_d2, 32, 2, 8, 1, 2)
TCQ_DOWN_POST(_d3, 32, 2, 8, 1, 3)
#endif
#undef TCQ_DOWN_POST
#endif
