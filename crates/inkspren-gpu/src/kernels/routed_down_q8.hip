#include "decode_common.h"
#include "routed_down_q8_layout.h"
#include "routed_q8.h"
#include "cuda_routed_s8.h"
#include "cuda_moe_v2.h"

namespace {
using namespace ink_routed_gu;

constexpr uint32_t q8_groups = hidden / q8_group_width;
constexpr uint32_t matrix_width = 16;
constexpr uint32_t waves = 4;
static_assert(hidden % 128 == 0 && width % (matrix_width * waves) == 0);

template <Down F, class Ptr>
__device__ __forceinline__ I32x2 down_fragment(Ptr block, uint32_t start) {
    return {int(down_q8_word<F>(block, start)), int(down_q8_word<F>(block, start + 1))};
}

#if defined(INK_CUDA_ROUTED_S8)
// Activation groups staged per pass. The four warps of a block share them, and each
// thread loads one whole group instead of each warp gathering words from 8 rows.
constexpr uint32_t stage_groups = 4;
static_assert(q8_groups % stage_groups == 0);
using Staging = Q8Group[4][4][matrix_width];

template <Down F, bool Indirect, uint32_t NTiles>
__device__ __forceinline__ void project_cuda(const uint8_t *stack, const ExpertAddress *addresses,
    const Q8Group *q8, float *out, const uint32_t *perm, const Tile (&tiles)[NTiles], Staging &staging) {
    constexpr uint32_t bytes = down_block_bytes<F>;
    constexpr bool block_scale = F != Down::nvfp4;
    constexpr uint32_t groups_per_block = down_block_cols<F> / q8_group_width;
    static_assert(NTiles * stage_groups * matrix_width <= 128 && sizeof(Staging) >= 128 * sizeof(Q8Group));
    auto *staged = reinterpret_cast<Q8Group (*)[stage_groups][matrix_width]>(&staging[0][0][0]);
    const ink_routed_s8::Layout lane{threadIdx.x & 31};
    const uint32_t first_row = (blockIdx.x * waves + threadIdx.x / 32) * matrix_width;
    const auto *base = Indirect
        ? reinterpret_cast<const uint8_t *>(addresses[tiles[0].expert].down)
        : stack + tiles[0].expert * width * down_row_bytes<F>;
    bool live[NTiles][4]{};
    uint32_t assignment[NTiles][4]{};
    #pragma unroll
    for (uint32_t t = 0; t < NTiles; ++t) {
        #pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t col = lane.token(j);
            if (ink_routed_s8::active_column<NTiles>(tiles[t].count, col)) {
                assignment[t][j] = perm[tiles[t].first + col];
                live[t][j] = true;
            }
        }
    }
    // Thread -> (tile, group, column) of the staging pass.
    const uint32_t load_t = threadIdx.x / (stage_groups * matrix_width);
    const uint32_t load_g = (threadIdx.x / matrix_width) % stage_groups;
    const uint32_t load_col = threadIdx.x % matrix_width;
    const bool load_live = load_t < NTiles &&
        ink_routed_s8::active_column<NTiles>(tiles[load_t < NTiles ? load_t : 0].count, load_col);
    const Q8Group *load_row = load_live
        ? q8 + perm[tiles[load_t].first + load_col] * q8_groups + load_g : nullptr;
    F32x8 values[NTiles]{};
    if (base) {
        const uint8_t *weights[2]{base + (first_row + lane.row(0)) * down_row_bytes<F>,
                                  base + (first_row + lane.row(1)) * down_row_bytes<F>};
        for (uint32_t k0 = 0; k0 < q8_groups; k0 += stage_groups) {
            if (load_t < NTiles) staged[load_t][load_g][load_col] = load_live ? load_row[k0] : Q8Group{};
            __syncthreads();
            #pragma unroll 1
            for (uint32_t kk = 0; kk < stage_groups; ++kk) {
                const uint32_t k = k0 + kk;
                const uint8_t *blocks[2]{weights[0] + (k / groups_per_block) * bytes,
                                         weights[1] + (k / groups_per_block) * bytes};
                constexpr uint32_t steps = block_scale ? 2 : 1;
                #pragma unroll
                for (uint32_t first = 0; first < 2; first += steps) {
                    I32x8 dots[NTiles]{};
                    #pragma unroll
                    for (uint32_t step = first; step < first + steps; ++step) {
                        const uint32_t xword = 4 * step + lane.k_word();
                        const uint32_t wword = (k % groups_per_block) * 8 + xword;
                        const uint32_t a0 = down_q8_word<F>(blocks[0], wword);
                        const uint32_t a1 = down_q8_word<F>(blocks[1], wword);
                        #pragma unroll
                        for (uint32_t t = 0; t < NTiles; ++t) {
                            const uint32_t b0 = staged[t][kk][lane.b_column(0)].q[xword];
                            const uint32_t b1 = staged[t][kk][lane.b_column(1)].q[xword];
                            ink_routed_s8::accumulate(a0, a1, b0, b1, dots[t]);
                        }
                    }
                    const uint32_t sub = (k % 2) * 2 + first;
                    float dw[2];
                    #pragma unroll
                    for (uint32_t r = 0; r < 2; ++r) {
                        dw[r] = block_scale ? __half2float(__ushort_as_half(uint16_t(le16(blocks[r]))))
                                    : nvfp4_scale(blocks[r][sub]);
                    }
                    #pragma unroll
                    for (uint32_t t = 0; t < NTiles; ++t) {
                        #pragma unroll
                        for (uint32_t i = 0; i < 8; ++i) {
                            // Inactive columns were staged as zero groups (d == 0), as before.
                            const float d = staged[t][kk][lane.c_column(i)].d;
                            values[t][i] += (float(dots[t][i]) * dw[lane.c_row_half(i)]) * d;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
    #pragma unroll
    for (uint32_t t = 0; t < NTiles; ++t) {
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t j = lane.c_token_slot(i);
            if (live[t][j])
                out[assignment[t][j] * width + first_row + lane.c_row(i)] =
                    base ? values[t][i] : __int_as_float(0x7fc00000);
        }
    }
}

// ---- v2 (cuda_moe_v2.h): staged weights, wide loads, one pass per job ----
// Same outputs and per-output operation order as project_cuda. Each K stage covers 4 q8
// groups: two 64-column quant blocks per row. q2_0 (one scale per block) permutes K inside
// each q8 group so a lane reads its two weight bytes with one 16-bit load.
namespace v2 {
using namespace ink_moe_v2;

template <Down F>
constexpr uint32_t stage_bytes = (xs_groups * q8_group_width / down_block_cols<F>) * down_block_bytes<F>;
template <Down F>
constexpr uint32_t raw_stride = F == Down::nvfp4 ? 112 : 80;  // 8 rows per access land in distinct banks

template <Down F, uint32_t NTmax>
struct DownShared {
    alignas(16) uint32_t x[NTmax * 16 * xs_words];
    alignas(16) uint8_t raw[waves][16][raw_stride<F>];
};

template <uint32_t NT>
__device__ __forceinline__ bool live_column(uint32_t count, uint32_t column) {
    return NT > 1 || column < count;
}

template <Down F, bool Indirect, uint32_t NT, bool Magic = true, uint32_t NTmax>
__device__ __forceinline__ void project(const uint8_t *stack, const ExpertAddress *addresses,
    const Q8Group *q8, float *out, const uint32_t *perm, const Tile (&tiles)[NT], DownShared<F, NTmax> &sh) {
    static_assert(F == Down::q2_0 || F == Down::nvfp4, "iq4_nl keeps the v1 kernel");
    static_assert(NT <= NTmax && down_block_cols<F> == 2 * q8_group_width);
    constexpr uint32_t bytes = down_block_bytes<F>;
    constexpr uint32_t stages = q8_groups / xs_groups;
    using Raw = RawStage<16, stage_bytes<F>, raw_stride<F>>;
    const ink_routed_s8::Layout lane{threadIdx.x & 31};
    const uint32_t w = lane.k_word();
    const uint32_t warp = threadIdx.x / 32;
    const uint32_t first_row = (blockIdx.x * waves + warp) * matrix_width;
    const auto *base = Indirect
        ? reinterpret_cast<const uint8_t *>(addresses[tiles[0].expert].down)
        : stack + tiles[0].expert * width * down_row_bytes<F>;
    F32x8 values[NT]{};
    if (base) {
        auto row_offset = [&](uint32_t r) { return (first_row + r) * down_row_bytes<F>; };
        Raw raw;
        raw.init(lane.lane, row_offset);
        XStage<NT> xs;
        xs.init([&](uint32_t t, uint32_t column) {
            // `t` is a runtime value: select with constant indices so `tiles` stays in registers.
            uint32_t tile_first = tiles[0].first, tile_count = tiles[0].count;
            #pragma unroll
            for (uint32_t u = 1; u < NT; ++u) {
                if (t == u) { tile_first = tiles[u].first; tile_count = tiles[u].count; }
            }
            return live_column<NT>(tile_count, column)
                ? perm[tile_first + column] * (q8_groups * 9 / 4) : none;
        });
        const auto *xbase = reinterpret_cast<const uint4 *>(q8);
        uint8_t *slots_w = &sh.raw[warp][0][0];
        const uint32_t rows[2]{lane.row(0), lane.row(1)};
        raw.load(base, lane.lane, 0);
        xs.load(xbase, 0);
        #pragma unroll 1
        for (uint32_t stage = 0; stage < stages; ++stage) {
            raw.store(slots_w, lane.lane);
            xs.store(sh.x);
            __syncthreads();
            if (stage + 1 < stages) {
                raw.load(base, lane.lane, (stage + 1) * stage_bytes<F>);
                xs.load(xbase, stage + 1);
            }
            const uint8_t *row_at[2];
            #pragma unroll
            for (uint32_t r = 0; r < 2; ++r)
                row_at[r] = slots_w + rows[r] * raw_stride<F> + phase(base, row_offset(rows[r]) + stage * stage_bytes<F>);
            #pragma unroll 1
            for (uint32_t kk = 0; kk < xs_groups; ++kk) {
                const uint32_t h = kk % 2;  // q8 group within its quant block
                const uint8_t *blk[2]{row_at[0] + (kk / 2) * bytes, row_at[1] + (kk / 2) * bytes};
                if constexpr (F == Down::q2_0) {
                    // Lane w owns quant bytes 8h + 2w and 8h + 2w + 1, i.e. activation words 2w, 2w + 1.
                    uint32_t a[2][2];
                    float dw[2];
                    #pragma unroll
                    for (uint32_t r = 0; r < 2; ++r) {
                        const uint32_t pair = lds16(blk[r] + 2 + 8 * h + 2 * w);
                        a[r][0] = q2_signed_word(pair & 0xff);
                        a[r][1] = q2_signed_word(pair >> 8);
                        dw[r] = lds_half(blk[r]);
                    }
                    I32x8 dots[NT];
                    acc_reset<Magic>(dots);
                    #pragma unroll
                    for (uint32_t s = 0; s < 2; ++s) {
                        #pragma unroll
                        for (uint32_t t = 0; t < NT; ++t) {
                            const uint32_t b0 = x_word(sh.x, t, lane.b_column(0), kk, 2 * w + s);
                            const uint32_t b1 = x_word(sh.x, t, lane.b_column(1), kk, 2 * w + s);
                            ink_routed_s8::accumulate(a[0][s], a[1][s], b0, b1, dots[t]);
                        }
                    }
                    #pragma unroll
                    for (uint32_t t = 0; t < NT; ++t) {
                        #pragma unroll
                        for (uint32_t i = 0; i < 8; ++i) {
                            const float d = x_scale(sh.x, t, lane.c_column(i), kk);
                            values[t][i] += (acc_float<Magic>(dots[t][i]) * dw[lane.c_row_half(i)]) * d;
                        }
                    }
                } else {
                    #pragma unroll
                    for (uint32_t s = 0; s < 2; ++s) {
                        const uint32_t sub = 2 * h + s;
                        uint32_t a[2];
                        float dw[2];
                        #pragma unroll
                        for (uint32_t r = 0; r < 2; ++r) {
                            // down_q8_word<nvfp4>(blk[r], 8h + 4s + w), with one 4-byte load
                            // (stacks are 128-byte aligned and rows multiples of 4 bytes).
                            const uint32_t raw4 = lds32(blk[r] + 4 + 8 * sub + 4 * (w & 1)) >> ((w & 2) ? 4 : 0);
                            a[r] = uint32_t(uint8_t(nvfp4_level(raw4 & 15u))) |
                                   uint32_t(uint8_t(nvfp4_level((raw4 >> 8) & 15u))) << 8 |
                                   uint32_t(uint8_t(nvfp4_level((raw4 >> 16) & 15u))) << 16 |
                                   uint32_t(uint8_t(nvfp4_level((raw4 >> 24) & 15u))) << 24;
                            dw[r] = nvfp4_scale(blk[r][sub]);
                        }
                        I32x8 dots[NT];
                        acc_reset<Magic>(dots);
                        #pragma unroll
                        for (uint32_t t = 0; t < NT; ++t) {
                            const uint32_t b0 = x_word(sh.x, t, lane.b_column(0), kk, 4 * s + w);
                            const uint32_t b1 = x_word(sh.x, t, lane.b_column(1), kk, 4 * s + w);
                            ink_routed_s8::accumulate(a[0], a[1], b0, b1, dots[t]);
                        }
                        #pragma unroll
                        for (uint32_t t = 0; t < NT; ++t) {
                            #pragma unroll
                            for (uint32_t i = 0; i < 8; ++i) {
                                const float d = x_scale(sh.x, t, lane.c_column(i), kk);
                                values[t][i] += (acc_float<Magic>(dots[t][i]) * dw[lane.c_row_half(i)]) * d;
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
    #pragma unroll
    for (uint32_t t = 0; t < NT; ++t) {
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t col = lane.c_column(i);
            if (live_column<NT>(tiles[t].count, col))
                out[perm[tiles[t].first + col] * width + first_row + lane.c_row(i)] =
                    base ? values[t][i] : __int_as_float(0x7fc00000);
        }
    }
}
// One queued pair job (take 1, 2 or 4 consecutive N16 tiles of one expert).
template <Down F, bool Indirect, bool Magic, bool Fuse, uint32_t NTmax>
__device__ __forceinline__ void pair_job(const uint8_t *stack, const ExpertAddress *addresses,
    const Q8Group *q8, float *out, const uint32_t *perm, const Tile *matrix, uint32_t job,
    DownShared<F, NTmax> &sh) {
    const uint32_t bt = job >> 2;
    const uint32_t take = (job & 3u) + 1u;
    if constexpr (Fuse) {
        if (take == 4u) {
            const Tile t4[4]{matrix[bt], matrix[bt + 1], matrix[bt + 2], matrix[bt + 3]};
            project<F, Indirect, 4, Magic>(stack, addresses, q8, out, perm, t4, sh);
            return;
        }
    }
    if (take >= 2u) {
        const Tile p0[2]{matrix[bt], matrix[bt + 1]};
        project<F, Indirect, 2, Magic>(stack, addresses, q8, out, perm, p0, sh);
        if (take == 4u) {
            const Tile p1[2]{matrix[bt + 2], matrix[bt + 3]};
            project<F, Indirect, 2, Magic>(stack, addresses, q8, out, perm, p1, sh);
        }
    } else {
        const Tile t1[1]{matrix[bt]};
        project<F, Indirect, 1, Magic>(stack, addresses, q8, out, perm, t1, sh);
    }
}
} // namespace v2
#endif

template <Down F, bool Indirect>
__device__ __forceinline__ void project(const uint8_t *stack, const ExpertAddress *addresses,
    const Q8Group *q8, float *out, const uint32_t *perm, Tile tile, Q8Group (&staging)[4][4][matrix_width]) {
#if defined(INK_CUDA_ROUTED_S8)
    const Tile tiles[1]{tile};
    project_cuda<F, Indirect>(stack, addresses, q8, out, perm, tiles, staging);
#else
    (void)staging;
    const uint32_t lane = threadIdx.x % 32;
    const uint32_t column = lane % matrix_width;
    const uint32_t plane = lane / matrix_width;
    const uint32_t first_row = (blockIdx.x * waves + threadIdx.x / 32) * matrix_width;
    const bool live = column < tile.count;
    const uint32_t assignment = live ? perm[tile.first + column] : 0;
    const auto base = Indirect
        ? as_global_ptr<uint8_t>(addresses[tile.expert].down)
        : as_global_ptr<uint8_t>(stack + tile.expert * width * down_row_bytes<F>);
    F32x8 values{};
    if (base) {
        const auto w = base + (first_row + column) * down_row_bytes<F>;
        const auto *x = q8 + assignment * q8_groups;
        for (uint32_t k = 0; k < q8_groups; ++k) {
            constexpr uint32_t bytes = down_block_bytes<F>;
            constexpr uint32_t groups_per_block = down_block_cols<F> / q8_group_width;
            const float d = live ? x[k].d : 0.0f;
            if constexpr (F != Down::nvfp4) {
                const auto block = w + (k / groups_per_block) * bytes;
                const uint32_t word = (k % groups_per_block) * 8 + plane * 2;
                const WmmaS8Frag a0 = ink_wmma_prep_s8(down_fragment<F>(block, word));
                const WmmaS8Frag a1 = ink_wmma_prep_s8(down_fragment<F>(block, word + 4));
                const WmmaS8Frag b0 = live ? q8_wmma_words(x[k], 0, plane) : WmmaS8Frag{};
                const WmmaS8Frag b1 = live ? q8_wmma_words(x[k], 1, plane) : WmmaS8Frag{};
                const auto dots = ink_wmma_s8_native(a1, b1, ink_wmma_s8_native(a0, b0, I32x8{}));
                const float my_dw = __half2float(__ushort_as_half(uint16_t(le16(block))));
                #pragma unroll
                for (uint32_t i = 0; i < 8; ++i) {
                    const float dw = ink_shfl32(my_dw, int(ink_wmma_row(plane, i)));
                    values[i] += (float(dots[i]) * dw) * d;
                }
            } else {
                const auto block = w + (k / 2) * bytes;
                #pragma unroll
                for (uint32_t half = 0; half < 2; ++half) {
                    const uint32_t sub = (k % 2) * 2 + half;
                    const WmmaS8Frag a = ink_wmma_prep_s8(down_fragment<F>(block, sub * 4 + plane * 2));
                    const WmmaS8Frag b = live ? q8_wmma_words(x[k], half, plane) : WmmaS8Frag{};
                    const auto dots = ink_wmma_s8_native(a, b, I32x8{});
                    const float my_dw = nvfp4_scale(block[sub]);
                    #pragma unroll
                    for (uint32_t i = 0; i < 8; ++i) {
                        const float dw = ink_shfl32(my_dw, int(ink_wmma_row(plane, i)));
                        values[i] += (float(dots[i]) * dw) * d;
                    }
                }
            }
        }
        values = ink_wmma_finish(values);
    }
    if (live) {
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) {
            out[assignment * width + first_row + plane * 8 + i] =
                base ? values[i] : __int_as_float(0x7fc00000);
        }
    }
#endif
}
template <Down F, bool Indirect, uint32_t NT>
__device__ __forceinline__ void project_multi(const uint8_t *stack, const ExpertAddress *addresses,
    const Q8Group *q8, float *out, const uint32_t *perm, const Tile *matrix, uint32_t base_tile,
    Q8Group (&staged)[4][4][matrix_width]) {
#if defined(INK_CUDA_ROUTED_S8)
    if constexpr (NT == 2) {
        const Tile tiles[2]{matrix[base_tile], matrix[base_tile + 1]};
        project_cuda<F, Indirect>(stack, addresses, q8, out, perm, tiles, staged);
    } else if constexpr (NT == 3) {
        const Tile pair[2]{matrix[base_tile], matrix[base_tile + 1]};
        project_cuda<F, Indirect>(stack, addresses, q8, out, perm, pair, staged);
        const Tile rem[1]{matrix[base_tile + 2]};
        project_cuda<F, Indirect>(stack, addresses, q8, out, perm, rem, staged);
    } else {
        const Tile pair0[2]{matrix[base_tile], matrix[base_tile + 1]};
        project_cuda<F, Indirect>(stack, addresses, q8, out, perm, pair0, staged);
        const Tile pair1[2]{matrix[base_tile + 2], matrix[base_tile + 3]};
        project_cuda<F, Indirect>(stack, addresses, q8, out, perm, pair1, staged);
    }
#else
    static_assert(NT >= 2 && NT <= 4 && q8_groups % 4 == 0);
    const Tile first_tile = matrix[base_tile];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t column = lane & 15u;
    const uint32_t plane = lane >> 4;
    const uint32_t first_row = (blockIdx.x * waves + (tid >> 5)) * matrix_width;
    const auto base = Indirect
        ? as_global_ptr<uint8_t>(addresses[first_tile.expert].down)
        : as_global_ptr<uint8_t>(stack + first_tile.expert * width * down_row_bytes<F>);

    uint32_t assignments[NT];
    #pragma unroll
    for (uint32_t t = 0; t < NT; ++t) {
        assignments[t] = perm[first_tile.first + t * matrix_width + column];
    }

    F32x8 values[NT]{};
    if (base) {
        const auto w = base + (first_row + column) * down_row_bytes<F>;
        const uint32_t load_tok = tid & 15u;
        const uint32_t load_slot = tid >> 4; // 0..7
        const uint32_t load_kg = load_slot & 3u;
        const uint32_t load_t0 = load_slot >> 2; // 0..1
        const uint32_t load_a0 = perm[first_tile.first + load_t0 * matrix_width + load_tok];
        const uint32_t load_a1 = (NT == 4 || (NT == 3 && load_t0 == 0))
            ? perm[first_tile.first + (load_t0 + 2u) * matrix_width + load_tok]
            : 0u;

        constexpr uint32_t bytes = down_block_bytes<F>;
        for (uint32_t k_base = 0; k_base < q8_groups; k_base += 4u) {
            staged[load_kg][load_t0][load_tok] = q8[load_a0 * q8_groups + k_base + load_kg];
            if constexpr (NT == 4) {
                staged[load_kg][load_t0 + 2u][load_tok] = q8[load_a1 * q8_groups + k_base + load_kg];
            } else if constexpr (NT == 3) {
                if (load_t0 == 0) {
                    staged[load_kg][2u][load_tok] = q8[load_a1 * q8_groups + k_base + load_kg];
                }
            }
            __syncthreads();

            #pragma unroll 1
            for (uint32_t kg = 0; kg < 4u; ++kg) {
                const uint32_t k = k_base + kg;
                if constexpr (F != Down::nvfp4) {
                    constexpr uint32_t groups_per_block = down_block_cols<F> / q8_group_width;
                    const auto block = w + (k / groups_per_block) * bytes;
                    const uint32_t word = (k % groups_per_block) * 8 + plane * 2;
                    const WmmaS8Frag a0 = ink_wmma_prep_s8(down_fragment<F>(block, word));
                    const WmmaS8Frag a1 = ink_wmma_prep_s8(down_fragment<F>(block, word + 4));
                    const float my_dw = __half2float(__ushort_as_half(uint16_t(le16(block))));
                    float dw[8];
                    #pragma unroll
                    for (uint32_t i = 0; i < 8; ++i) dw[i] = ink_shfl32(my_dw, int(ink_wmma_row(plane, i)));
                    #pragma unroll
                    for (uint32_t t = 0; t < NT; ++t) {
                        const Q8Group &xt = staged[kg][t][column];
                        const auto dots = ink_wmma_s8_native(a1, q8_wmma_words(xt, 1, plane),
                            ink_wmma_s8_native(a0, q8_wmma_words(xt, 0, plane), I32x8{}));
                        #pragma unroll
                        for (uint32_t i = 0; i < 8; ++i) {
                            values[t][i] = fmaf(float(dots[i]) * dw[i], xt.d, values[t][i]);
                        }
                        __builtin_amdgcn_sched_barrier(0);
                    }
                } else {
                    const auto block = w + (k / 2) * bytes;
                    #pragma unroll 1
                    for (uint32_t half = 0; half < 2; ++half) {
                        const uint32_t sub = (k % 2) * 2 + half;
                        const WmmaS8Frag a = ink_wmma_prep_s8(down_fragment<F>(block, sub * 4 + plane * 2));
                        const float my_dw = nvfp4_scale(block[sub]);
                        float dw[8];
                        #pragma unroll
                        for (uint32_t i = 0; i < 8; ++i) dw[i] = ink_shfl32(my_dw, int(ink_wmma_row(plane, i)));
                        #pragma unroll
                        for (uint32_t t = 0; t < NT; ++t) {
                            const Q8Group &xt = staged[kg][t][column];
                            const auto dots = ink_wmma_s8_native(a, q8_wmma_words(xt, half, plane), I32x8{});
                            #pragma unroll
                            for (uint32_t i = 0; i < 8; ++i) {
                                values[t][i] = fmaf(float(dots[i]) * dw[i], xt.d, values[t][i]);
                            }
                            __builtin_amdgcn_sched_barrier(0);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
    #pragma unroll
    for (uint32_t rhs = 0; rhs < NT; ++rhs) {
        const F32x8 v = ink_wmma_finish(values[rhs]);
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) {
            out[assignments[rhs] * width + first_row + plane * 8 + i] =
                base ? v[i] : __int_as_float(0x7fc00000);
        }
    }
#endif
}
} // namespace

extern "C" __global__ __launch_bounds__(128) void k_routed_down_quant_q8(const float *act,
    Q8Group *q8, const uint32_t *perm, const Tile *tiles, const uint32_t *counts,
    uint32_t sparse_capacity) {
    const uint32_t group = blockIdx.x * 4 + threadIdx.x / 32;
    const uint32_t token = (threadIdx.x % 32) / 8;
    const uint32_t part = threadIdx.x % 8;
    for (uint32_t y = blockIdx.y; y < counts[1]; y += gridDim.y) {
        const auto tile = tiles[sparse_capacity + y];
        // Only published matrix assignments have an SiTU row to read here.
        for (uint32_t t = token; t < tile.count; t += 4) {
            const uint32_t assignment = perm[tile.first + t];
            quantize_q8_part(act + assignment * hidden + group * q8_group_width,
                             q8[assignment * q8_groups + group], part);
        }
    }
}

#define DOWN_MMQ(format, mode, indirect, name) \
    extern "C" __global__ __launch_bounds__(128) void k_routed_down_mmq_##format##_##mode##name( \
        const uint8_t *stack, const ExpertAddress *addresses, const Q8Group *q8, float *out, \
        const uint32_t *perm, const Tile *tiles, const uint32_t *counts, uint32_t sparse_capacity) { \
        __shared__ Q8Group staged[4][4][matrix_width]; \
        for (uint32_t y = blockIdx.y; y < counts[1]; y += gridDim.y) { \
            project<Down::format, indirect>(stack, addresses, q8, out, perm, tiles[sparse_capacity + y], staged); \
        } \
    }
#define DOWN_MMQ_FORMAT(format, name) DOWN_MMQ(format, direct, false, name) DOWN_MMQ(format, indirect, true, name)
DOWN_MMQ_FORMAT(iq4_nl, )
DOWN_MMQ_FORMAT(nvfp4, )
DOWN_MMQ_FORMAT(q2_0, )
// v2 names (`_v2`, `_pair_v2`); the engine loads them unless INK_MOE_V2=0. iq4_nl, and
// every format on HIP, run the v1 code under the v2 name.
DOWN_MMQ_FORMAT(iq4_nl, _v2)
#if defined(INK_CUDA_ROUTED_S8)
#define DOWN_MMQ_V2(format, mode, indirect) \
    extern "C" __global__ __launch_bounds__(128) void k_routed_down_mmq_##format##_##mode##_v2( \
        const uint8_t *stack, const ExpertAddress *addresses, const Q8Group *q8, float *out, \
        const uint32_t *perm, const Tile *tiles, const uint32_t *counts, uint32_t sparse_capacity) { \
        __shared__ v2::DownShared<Down::format, 1> sh; \
        for (uint32_t y = blockIdx.y; y < counts[1]; y += gridDim.y) { \
            const Tile t1[1]{tiles[sparse_capacity + y]}; \
            v2::project<Down::format, indirect, 1>(stack, addresses, q8, out, perm, t1, sh); \
        } \
    }
DOWN_MMQ_V2(nvfp4, direct, false)
DOWN_MMQ_V2(nvfp4, indirect, true)
DOWN_MMQ_V2(q2_0, direct, false)
DOWN_MMQ_V2(q2_0, indirect, true)
#undef DOWN_MMQ_V2
#else
DOWN_MMQ_FORMAT(nvfp4, _v2)
DOWN_MMQ_FORMAT(q2_0, _v2)
#endif
#undef DOWN_MMQ_FORMAT
#undef DOWN_MMQ

#define DOWN_PAIR(format, mode, indirect, name) \
    extern "C" __global__ __launch_bounds__(128) void k_routed_down_mmq_##format##_##mode##_pair##name( \
        const uint8_t *stack, const ExpertAddress *addresses, const Q8Group *q8, float *out, \
        const uint32_t *perm, const Tile *tiles, const uint32_t *counts, uint32_t sparse_capacity, \
        uint32_t matrix_capacity) { \
        __shared__ Q8Group staged[4][4][matrix_width]; \
        const auto *matrix = tiles + sparse_capacity; \
        const auto *queue = reinterpret_cast<const uint32_t *>(matrix + matrix_capacity); \
        for (uint32_t y = blockIdx.y; y < counts[2]; y += gridDim.y) { \
            const uint32_t job = queue[y]; \
            const uint32_t base_tile = job >> 2; \
            const uint32_t take = (job & 3u) + 1u; \
            if (take == 4u) \
                project_multi<Down::format, indirect, 4>(stack, addresses, q8, out, perm, matrix, base_tile, staged); \
            else if (take == 2u) \
                project_multi<Down::format, indirect, 2>(stack, addresses, q8, out, perm, matrix, base_tile, staged); \
            else \
                project<Down::format, indirect>(stack, addresses, q8, out, perm, matrix[base_tile], staged); \
        } \
    }
#define DOWN_PAIR_FORMAT(format, name) DOWN_PAIR(format, direct, false, name) DOWN_PAIR(format, indirect, true, name)
DOWN_PAIR_FORMAT(iq4_nl, )
DOWN_PAIR_FORMAT(nvfp4, )
DOWN_PAIR_FORMAT(q2_0, )
DOWN_PAIR_FORMAT(iq4_nl, _v2)
#if defined(INK_CUDA_ROUTED_S8)
#define DOWN_PAIR_V2(format, mode, indirect, name, magic, fuse) \
    extern "C" __global__ __launch_bounds__(128) void k_routed_down_mmq_##format##_##mode##_pair_v2##name( \
        const uint8_t *stack, const ExpertAddress *addresses, const Q8Group *q8, float *out, \
        const uint32_t *perm, const Tile *tiles, const uint32_t *counts, uint32_t sparse_capacity, \
        uint32_t matrix_capacity) { \
        __shared__ v2::DownShared<Down::format, fuse ? 4 : 2> sh; \
        const auto *matrix = tiles + sparse_capacity; \
        const auto *queue = reinterpret_cast<const uint32_t *>(matrix + matrix_capacity); \
        for (uint32_t y = blockIdx.y; y < counts[2]; y += gridDim.y) { \
            v2::pair_job<Down::format, indirect, magic, fuse>(stack, addresses, q8, out, perm, matrix, queue[y], sh); \
        } \
    }
DOWN_PAIR_V2(nvfp4, direct, false, , true, true)
DOWN_PAIR_V2(nvfp4, indirect, true, , true, true)
DOWN_PAIR_V2(q2_0, direct, false, , true, true)
DOWN_PAIR_V2(q2_0, indirect, true, , true, true)
#if defined(INK_MOE_V2_BENCH)
DOWN_PAIR_V2(nvfp4, direct, false, _nofuse, true, false)
DOWN_PAIR_V2(nvfp4, direct, false, _i2f, false, true)
DOWN_PAIR_V2(q2_0, direct, false, _nofuse, true, false)
DOWN_PAIR_V2(q2_0, direct, false, _i2f, false, true)
#endif
#undef DOWN_PAIR_V2
#else
DOWN_PAIR_FORMAT(nvfp4, _v2)
DOWN_PAIR_FORMAT(q2_0, _v2)
#endif
#undef DOWN_PAIR_FORMAT
#undef DOWN_PAIR
