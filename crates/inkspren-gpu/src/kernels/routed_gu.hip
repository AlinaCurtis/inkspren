#include "decode_common.h"
#include "verifier_prefix.h"
#include "routed_gu_layout.h"
#include "lowbit_quant.h"
#include "routed_q8.h"
#include "cuda_routed_s8.h"
#include "routed_iq2_q8.h"
#include "cuda_moe_v2.h"

namespace {
using namespace ink_routed_gu;
constexpr uint32_t waves = 4;
template <Format F>
__device__ __forceinline__ uint64_t grid(uint32_t code) {
    if constexpr (F == Format::iq2_xxs) return grid_iq2_xxs[code];
    if constexpr (F == Format::iq2_xs) return grid_iq2_xs[code];
    if constexpr (F == Format::iq2_s) return grid_iq2_s[code];
    return uint64_t(grid_iq3_xxs[code >> 8]) << 32 | grid_iq3_xxs[code & 255];
}

// Codebooks copied to LDS by each block of the prefill kernels. Their lanes look up
// different entries, which __constant__ memory serves one distinct address at a time.
template <Format F> struct CodebookLds;
template <> struct CodebookLds<Format::iq3_xxs> {
    uint32_t table[256];
    __device__ __forceinline__ void load(uint32_t tid) {
        for (uint32_t i = tid; i < 256u; i += 128u) table[i] = grid_iq3_xxs[i];
    }
};
template <> struct CodebookLds<Format::iq2_xxs> {
    uint64_t table[256];
    __device__ __forceinline__ void load(uint32_t tid) {
        for (uint32_t i = tid; i < 256u; i += 128u) table[i] = grid_iq2_xxs[i];
    }
};
template <> struct CodebookLds<Format::iq2_xs> {
    uint64_t table[512];
    __device__ __forceinline__ void load(uint32_t tid) {
        for (uint32_t i = tid; i < 512u; i += 128u) table[i] = grid_iq2_xs[i];
    }
};
template <> struct CodebookLds<Format::iq2_s> {
    uint64_t table[1024];
    __device__ __forceinline__ void load(uint32_t tid) {
        for (uint32_t i = tid; i < 1024u; i += 128u) table[i] = grid_iq2_s[i];
    }
};
template <> struct CodebookLds<Format::iq1_s> {
    uint16_t table[2048];
    __device__ __forceinline__ void load(uint32_t tid) {
        for (uint32_t i = tid; i < 2048u; i += 128u) table[i] = grid_iq1_s[i];
    }
};

template <Format F>
__device__ __forceinline__ uint64_t grid(uint32_t code, const CodebookLds<F> *cb) {
    if (!cb) return grid<F>(code);
    if constexpr (F == Format::iq3_xxs) return uint64_t(cb->table[code >> 8]) << 32 | cb->table[code & 255];
    else return cb->table[code];
}

template <Format F, uint32_t Tile>
__device__ __forceinline__ void gu_rows(INK_GLOBAL_ADDR(uint8_t) weight,
    const float *__restrict__ arena, const int64_t (&x_off)[Tile],
    uint32_t count, uint32_t lane, float (&sum)[Tile], const CodebookLds<F> *cb = nullptr) {
    // Each lane reads 8 consecutive floats per token; two 16-byte loads touch 2 lines per
    // warp-instruction where 8 scalar loads touch 8 each. Rows are usually 4-float aligned.
    bool aligned = true;
    #pragma unroll
    for (uint32_t token = 0; token < Tile; ++token) {
        if (token >= count) break;
        aligned &= (x_off[token] & 3) == 0;
    }
    for (uint32_t b = 0; b < width / block_cols; ++b) {
        const auto block = weight + b * block_bytes<F>;
        const float d = __half2float(__ushort_as_half(uint16_t(le16(block))));
        float ds;
        int levels[8];
        if constexpr (F == Format::iq1_s) {
            const auto code = cb ? ink_quant::iq1_s_octet(block, lane, d, cb->table)
                                 : ink_quant::iq1_s_octet(block, lane, d);
            ds = code.scale;
            #pragma unroll
            for (uint32_t i = 0; i < 8; ++i) levels[i] = ink_quant::iq1_s_level(code, i);
        } else {
            const auto code = unpack<F>(block, lane);
            ds = scale<F>(d, code.twice_scale);
            const uint64_t packed = grid<F>(code.grid, cb);
            #pragma unroll
            for (uint32_t i = 0; i < 8; ++i) levels[i] = level(uint32_t(packed >> (i / 4 * 32)), code.signs, i);
        }
        #pragma unroll
        for (uint32_t token = 0; token < Tile; ++token) {
            if (token >= count) break;
            const float *input = arena + x_off[token] + b * block_cols + lane * 8;
            float x[8];
            if (aligned) {
                const float4 lo = reinterpret_cast<const float4 *>(input)[0];
                const float4 hi = reinterpret_cast<const float4 *>(input)[1];
                x[0] = lo.x; x[1] = lo.y; x[2] = lo.z; x[3] = lo.w;
                x[4] = hi.x; x[5] = hi.y; x[6] = hi.z; x[7] = hi.w;
            } else {
                #pragma unroll
                for (uint32_t i = 0; i < 8; ++i) x[i] = input[i];
            }
            float partial = 0.0f;
            #pragma unroll
            for (uint32_t i = 0; i < 8; ++i) {
                partial = fmaf(float(levels[i]), x[i], partial);
            }
            sum[token] = fmaf(ds, partial, sum[token]);
        }
    }
    #pragma unroll
    for (uint32_t token = 0; token < Tile; ++token) {
        if (token >= count) break;
        sum[token] = simd_sum(sum[token]);
    }
}

template <Format F>
__device__ __forceinline__ float gu_dot(INK_GLOBAL_ADDR(uint8_t) weight,
    const float *__restrict__ arena, int64_t x_off, uint32_t lane) {
    const int64_t offsets[]{x_off};
    float sums[1]{};
    gu_rows<F>(weight, arena, offsets, 1, lane, sums);
    return sums[0];
}

struct Rows {
    uint32_t x;
    uint32_t routes;
    uint32_t y;
    int32_t stride;
};
static_assert(sizeof(Rows) == 16);

__device__ __forceinline__ float invalid_number() {
    return __int_as_float(0x7fc00000);
}

template <bool Indirect, bool GateUp>
__device__ __forceinline__ INK_GLOBAL_ADDR(uint8_t) expert_base(const uint8_t *stack,
    const ExpertAddress *addresses, uint32_t id, uint32_t bytes) {
    if constexpr (Indirect) {
        return as_global_ptr<uint8_t>(GateUp ? addresses[id].gu : addresses[id].down);
    } else {
        return as_global_ptr<uint8_t>(stack + id * bytes);
    }
}

__device__ __forceinline__ float situ(float gate, float up, float scale,
    float beta, float lbeta, float inv_beta, float inv_lbeta) {
    gate *= scale;
    up *= scale;
    if (!isfinite(gate) || !isfinite(up)) return invalid_number();
    const float g = beta * tanhf(gate * inv_beta);
    const float sigmoid = 1.0f / (1.0f + expf(-gate));
    return (g * sigmoid) * (lbeta * tanhf(up * inv_lbeta));
}

template <Format F, bool Indirect>
__device__ __forceinline__ void gate_up(const uint8_t *stack, const ExpertAddress *addresses,
    const float *scales, const float *arena, float *act, Rows rows, float beta, float lbeta,
    float inv_beta, float inv_lbeta) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t row = blockIdx.x * waves + threadIdx.x / 32;
    const uint32_t slot = blockIdx.y;
    const uint32_t token = blockIdx.z;
    const int64_t delta = int64_t(token) * rows.stride;
    const float id = arena[rows.routes + delta + slot];
    float value = invalid_number();
    if (valid_route(id)) {
        const uint32_t expert = uint32_t(id);
        const auto base = expert_base<Indirect, true>(stack, addresses, expert, expert_bytes<F>);
        if (base) {
            const int64_t x_off = int64_t(rows.x) + delta;
            float gate = gu_dot<F>(base + row * row_bytes<F>, arena, x_off, lane);
            float up = gu_dot<F>(base + (row + hidden) * row_bytes<F>, arena, x_off, lane);
            if (lane == 0) value = situ(gate, up, scales ? scales[expert] : 1.0f, beta, lbeta, inv_beta, inv_lbeta);
        }
    }
    if (lane == 0) act[(token * slots + slot) * hidden + row] = value;
}

template <Down F>
__device__ __forceinline__ float down_value(INK_GLOBAL_ADDR(uint8_t) row, uint32_t col) {
    const auto b = row + col / down_block_cols<F> * down_block_bytes<F>;
    const uint32_t i = col % down_block_cols<F>;
    if constexpr (F == Down::nvfp4) {
        return nvfp4_scale(b[i / 16]) * nvfp4_level(nvfp4_code(b, i));
    } else if constexpr (F == Down::q2_0) {
        return __half2float(__ushort_as_half(uint16_t(le16(b)))) * ink_quant::q2_0_level(b, i);
    } else {
        return __half2float(__ushort_as_half(uint16_t(le16(b)))) * levels_iq4_nl[iq4_nl_code(b, i)];
    }
}

template <Down F, bool Indirect>
__device__ __forceinline__ void down(const uint8_t *stack, const ExpertAddress *addresses,
    const float *arena, const float *act, float *out, Rows rows) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t row = blockIdx.x * waves + threadIdx.x / 32;
    const uint32_t slot = blockIdx.y;
    const uint32_t token = blockIdx.z;
    const uint32_t assignment = token * slots + slot;
    const float id = arena[rows.routes + int64_t(token) * rows.stride + slot];
    float sum = invalid_number();
    if (valid_route(id)) {
        const auto base = expert_base<Indirect, false>(stack, addresses, uint32_t(id), width * down_row_bytes<F>);
        if (base) {
            const auto w = base + row * down_row_bytes<F>;
            const float *x = act + assignment * hidden;
            sum = 0.0f;
            for (uint32_t col = lane; col < hidden; col += 32) {
                sum = fmaf(down_value<F>(w, col), x[col], sum);
            }
            sum = simd_sum(sum);
        }
    }
    if (lane == 0) out[assignment * width + row] = sum;
}
constexpr uint32_t tile_width = 4;

template <uint32_t Width, Format F, bool Indirect>
__device__ __forceinline__ void grouped_gu(const uint8_t *stack, const ExpertAddress *addresses,
    const float *scales, const float *arena, float *act, Rows rows, const uint32_t *perm,
    Tile tile, float beta, float lbeta, float inv_beta, float inv_lbeta, const CodebookLds<F> *cb) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t output = blockIdx.x * waves + threadIdx.x / 32;
    const auto base = expert_base<Indirect, true>(stack, addresses, tile.expert, expert_bytes<F>);
    int64_t x_off[Width];
    uint32_t assignments[Width];
    #pragma unroll
    for (uint32_t i = 0; i < Width; ++i) {
        if (i >= tile.count) break;
        assignments[i] = perm[tile.first + i];
        x_off[i] = int64_t(rows.x) + int64_t(assignments[i] / slots) * rows.stride;
    }
    float gate[Width]{}, up[Width]{};
    if (base) {
        gu_rows<F>(base + output * row_bytes<F>, arena, x_off, tile.count, lane, gate, cb);
        gu_rows<F>(base + (output + hidden) * row_bytes<F>, arena, x_off, tile.count, lane, up, cb);
    }
    if (lane == 0) {
        const float scale = scales ? scales[tile.expert] : 1.0f;
        #pragma unroll
        for (uint32_t i = 0; i < Width; ++i) {
            if (i >= tile.count) break;
            act[assignments[i] * hidden + output] = base ? situ(gate[i], up[i], scale,
                beta, lbeta, inv_beta, inv_lbeta) : invalid_number();
        }
    }
}

template <uint32_t Width, Down F, bool Indirect>
__device__ __forceinline__ void grouped_down(const uint8_t *stack, const ExpertAddress *addresses,
    const float *act, float *out, const uint32_t *perm, Tile tile) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t output = blockIdx.x * waves + threadIdx.x / 32;
    const auto base = expert_base<Indirect, false>(stack, addresses, tile.expert, width * down_row_bytes<F>);
    uint32_t assignments[Width];
    #pragma unroll
    for (uint32_t i = 0; i < Width; ++i) {
        if (i >= tile.count) break;
        assignments[i] = perm[tile.first + i];
    }
    float sums[Width]{};
    if (base) {
        const auto w = base + output * down_row_bytes<F>;
        for (uint32_t col = lane; col < hidden; col += 32) {
            const float d = down_value<F>(w, col);
            #pragma unroll
            for (uint32_t i = 0; i < Width; ++i) {
                if (i >= tile.count) break;
                sums[i] = fmaf(d, act[assignments[i] * hidden + col], sums[i]);
            }
        }
        #pragma unroll
        for (uint32_t i = 0; i < Width; ++i) {
            if (i >= tile.count) break;
            sums[i] = simd_sum(sums[i]);
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (uint32_t i = 0; i < Width; ++i) {
            if (i >= tile.count) break;
            out[assignments[i] * width + output] = base ? sums[i] : invalid_number();
        }
    }
}

constexpr uint32_t tensor_width = 16;
constexpr uint32_t tensor_min = 8;

__device__ __forceinline__ F16x8 half_fragment(const float *input) {
    F32x8 values;
    ink_memcpy(&values, input, sizeof(values));
    return ink_f32x8_to_f16x8(values);
}

template <Format F>
__device__ __forceinline__ F16x8 gu_fragment(INK_GLOBAL_ADDR(uint8_t) row, uint32_t col) {
    const auto block = row + col / block_cols * block_bytes<F>;
    const uint32_t octet = (col % block_cols) / 8;
    const float d = __half2float(__ushort_as_half(uint16_t(le16(block))));
    F32x8 weight;
    if constexpr (F == Format::iq1_s) {
        const auto code = ink_quant::iq1_s_octet(block, octet, d);
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) weight[i] = code.scale * ink_quant::iq1_s_level(code, i);
    } else {
        const auto code = unpack<F>(block, octet);
        const auto bits = grid<F>(code.grid);
        const float ds = scale<F>(d, code.twice_scale);
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) weight[i] = ds * float(level(uint32_t(bits >> (i / 4 * 32)), code.signs, i));
    }
    return ink_f32x8_to_f16x8(weight);
}

template <Down F>
__device__ __forceinline__ F16x8 down_fragment(INK_GLOBAL_ADDR(uint8_t) row, uint32_t col) {
    // 8-value fragments cannot straddle a scale or quant-block boundary.
    const auto b = row + col / down_block_cols<F> * down_block_bytes<F>;
    const uint32_t start = col % down_block_cols<F>;
    F32x8 weight;
    if constexpr (F == Down::nvfp4) {
        const float scale = nvfp4_scale(b[start / 16]);
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) weight[i] = scale * nvfp4_level(nvfp4_code(b, start + i));
    } else {
        const float scale = __half2float(__ushort_as_half(uint16_t(le16(b))));
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) {
            if constexpr (F == Down::q2_0) weight[i] = scale * ink_quant::q2_0_level(b, start + i);
            else weight[i] = scale * levels_iq4_nl[iq4_nl_code(b, start + i)];
        }
    }
    return ink_f32x8_to_f16x8(weight);
}

template <Format F, bool Indirect>
__device__ __forceinline__ void tensor_gu(const uint8_t *stack, const ExpertAddress *addresses,
    const float *scales, const float *arena, float *act, Rows rows, const uint32_t *perm,
    Tile tile, float beta, float lbeta, float inv_beta, float inv_lbeta) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t token = lane % tensor_width;
    const uint32_t plane = lane / tensor_width;
    const uint32_t frag = plane * 8;
    const uint32_t output = (blockIdx.x * waves + threadIdx.x / 32) * tensor_width;
    const auto base = expert_base<Indirect, true>(stack, addresses, tile.expert, expert_bytes<F>);
    const bool live = token < tile.count;
    const uint32_t assignment = live ? perm[tile.first + token] : 0;
    F32x8 gate{}, up{};
    if (base) {
        const auto w0 = base + (output + token) * row_bytes<F>;
        const auto w1 = w0 + hidden * row_bytes<F>;
        const float *x = arena + rows.x + int64_t(assignment / slots) * rows.stride;
        for (uint32_t k = 0; k < width; k += tensor_width) {
            const WmmaF16Frag input = live
                ? ink_wmma_f16_from_planes([&](uint32_t p) { return half_fragment(x + k + p * 8u); }, plane)
                : WmmaF16Frag{};
            gate = ink_wmma_f16_native(ink_wmma_prep_f16(gu_fragment<F>(w0, k + frag)), input, gate);
            up = ink_wmma_f16_native(ink_wmma_prep_f16(gu_fragment<F>(w1, k + frag)), input, up);
        }
        gate = ink_wmma_finish(gate);
        up = ink_wmma_finish(up);
    }
    if (!live) return;
    const float scale = scales ? scales[tile.expert] : 1.0f;
    #pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
        act[assignment * hidden + output + frag + i] = base
            ? situ(gate[i], up[i], scale, beta, lbeta, inv_beta, inv_lbeta) : invalid_number();
    }
}

template <Down F, bool Indirect>
__device__ __forceinline__ void tensor_down(const uint8_t *stack, const ExpertAddress *addresses,
    const float *act, float *out, const uint32_t *perm, Tile tile) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t token = lane % tensor_width;
    const uint32_t plane = lane / tensor_width;
    const uint32_t frag = plane * 8;
    const uint32_t output = (blockIdx.x * waves + threadIdx.x / 32) * tensor_width;
    const auto base = expert_base<Indirect, false>(stack, addresses, tile.expert, width * down_row_bytes<F>);
    const bool live = token < tile.count;
    const uint32_t assignment = live ? perm[tile.first + token] : 0;
    F32x8 values{};
    if (base) {
        const auto w = base + (output + token) * down_row_bytes<F>;
        const float *x = act + assignment * hidden;
        for (uint32_t k = 0; k < hidden; k += tensor_width) {
            const WmmaF16Frag input = live
                ? ink_wmma_f16_from_planes([&](uint32_t p) { return half_fragment(x + k + p * 8u); }, plane)
                : WmmaF16Frag{};
            values = ink_wmma_f16_native(ink_wmma_prep_f16(down_fragment<F>(w, k + frag)), input, values);
        }
        values = ink_wmma_finish(values);
    }
    if (!live) return;
    #pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
        out[assignment * width + output + frag + i] = base ? values[i] : invalid_number();
    }
}
}  // namespace

extern "C" __global__ void k_routed_spill_mask(const float *arena, uint32_t routes,
    int32_t stride, uint32_t first, uint32_t count, uint32_t *mask) {
    __shared__ uint32_t selected[5];
    if (threadIdx.x < 5) selected[threadIdx.x] = 0;
    __syncthreads();
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count * slots) {
        const float id = arena[int64_t(routes) + int64_t(first + i / slots) * stride + i % slots];
        if (valid_route(id)) {
            const uint32_t expert = uint32_t(id);
            atomicOr(selected + expert / 32, 1u << (expert % 32));
        } else {
            atomicOr(selected + 4, 1u);
        }
    }
    __syncthreads();
    if (threadIdx.x < 5 && selected[threadIdx.x]) {
        atomicOr(mask + threadIdx.x, selected[threadIdx.x]);
    }
}

// One direct B1 launch, otherwise a device counting sort. The permutation stores
// original flat assignments (token * 8 + slot), so no reduction order changes.
template <bool Tensor, bool Tail = false, bool Pair = false>
__device__ __forceinline__ void group(const float *arena, Rows rows,
    uint32_t n, uint32_t *perm, Tile *tiles, uint32_t *tile_count, uint32_t sparse_capacity,
    uint32_t first_live = 0, uint32_t matrix_capacity = 0) {
    static_assert(!Pair || Tensor);
    __shared__ uint32_t pair_begin[Pair ? experts : 1];
    __shared__ uint32_t counts[experts], live[Tensor && Tail ? experts : 1];
    __shared__ uint32_t begin[experts], fill[experts], tile_begin[experts], tensor_begin[experts];
    const uint32_t lane = threadIdx.x;
    if (lane < experts) {
        counts[lane] = 0; fill[lane] = 0;
        if constexpr (Tail) live[lane] = 0;
    }
    __syncthreads();
    for (uint32_t a = lane; a < n; a += blockDim.x) {
        const float id = arena[rows.routes + int64_t(a / slots) * rows.stride + a % slots];
        if (valid_route(id)) {
            atomicAdd(counts + uint32_t(id), 1u);
            if constexpr (Tail) if (a >= first_live) atomicAdd(live + uint32_t(id), 1u);
        }
    }
    __syncthreads();
    if (lane == 0) {
        uint32_t assignments = 0, jobs = 0, matrix_jobs = 0, gu_jobs = 0;
        for (uint32_t e = 0; e < experts; ++e) {
            begin[e] = assignments;
            tile_begin[e] = jobs;
            tensor_begin[e] = matrix_jobs;
            const uint32_t count = Tail ? live[e] : counts[e];
            assignments += count;
            if constexpr (Tensor) {
                // Every assignment for a busy expert uses the same precision, regardless
                // of which lanes win the atomics. Matrix kernels mask the padded lanes.
                if (counts[e] >= tensor_min) {
                    const uint32_t matrix_tiles = (count + tensor_width - 1) / tensor_width;
                    matrix_jobs += matrix_tiles;
                    if constexpr (Pair) {
                        pair_begin[e] = gu_jobs;
                        const uint32_t full = count / tensor_width;
                        const uint32_t rem = (count % tensor_width) != 0 ? 1u : 0u;
                        const uint32_t tail = full & 3u;
                        gu_jobs += (full >> 2) + (tail >> 1) + (tail & 1u) + rem;
                    }
                } else jobs += (count + tile_width - 1) / tile_width;
            } else {
                jobs += (count + tile_width - 1) / tile_width;
            }
        }
        tile_count[0] = jobs;
        if constexpr (Tensor) tile_count[1] = matrix_jobs;
        if constexpr (Pair) tile_count[2] = gu_jobs;
    }
    __syncthreads();
    for (uint32_t a = first_live + lane; a < n; a += blockDim.x) {
        const float id = arena[rows.routes + int64_t(a / slots) * rows.stride + a % slots];
        if (valid_route(id)) {
            const auto e = uint32_t(id);
            perm[begin[e] + atomicAdd(fill + e, 1u)] = a;
        }
    }
    if (lane < experts) {
        const uint32_t count = Tail ? live[lane] : counts[lane];
        uint32_t used = 0;
        if constexpr (Tensor) {
            uint32_t j = 0;
            while (counts[lane] >= tensor_min && used < count) {
                const uint32_t n = min(tensor_width, count - used);
                tiles[sparse_capacity + tensor_begin[lane] + j++] = {lane, begin[lane] + used, n};
                used += n;
            }
        }
        if constexpr (Pair) {
            if (counts[lane] >= tensor_min) {
                // Keep the original N16 descriptors for quantization. The grouped queue packs
                // up to 4 consecutive full descriptors (job = (tile << 2) | (take - 1)) or
                // one trailing partial descriptor (take = 1).
                auto *gu = reinterpret_cast<uint32_t *>(tiles + sparse_capacity + matrix_capacity);
                uint32_t j = 0, tile = tensor_begin[lane];
                uint32_t full = count / tensor_width;
                while (full >= 4u) {
                    gu[pair_begin[lane] + j++] = (tile << 2) | 3u;
                    tile += 4u;
                    full -= 4u;
                }
                if (full >= 2u) {
                    gu[pair_begin[lane] + j++] = (tile << 2) | 1u;
                    tile += 2u;
                    full -= 2u;
                }
                if (full == 1u) {
                    gu[pair_begin[lane] + j++] = tile << 2;
                    tile += 1u;
                }
                if (count % tensor_width != 0) {
                    gu[pair_begin[lane] + j++] = tile << 2;
                }
            }
        }
        for (uint32_t i = used; i < count; i += tile_width) {
            tiles[tile_begin[lane] + (i - used) / tile_width] = {lane, begin[lane] + i, min(tile_width, count - i)};
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void k_routed_group(const float *arena, Rows rows,
    uint32_t n, uint32_t *perm, Tile *tiles, uint32_t *count) {
    group<false>(arena, rows, n, perm, tiles, count, 0);
}
extern "C" __global__ __launch_bounds__(256) void k_wmma_group(const float *arena, Rows rows,
    uint32_t n, uint32_t *perm, Tile *tiles, uint32_t *counts, uint32_t sparse_capacity) {
    group<true>(arena, rows, n, perm, tiles, counts, sparse_capacity);
}

extern "C" __global__ __launch_bounds__(256) void k_wmma_group_tail(const float *arena, Rows rows,
    uint32_t n, uint32_t *perm, Tile *tiles, uint32_t *counts, uint32_t sparse_capacity,
    uint32_t first_live) {
    group<true, true>(arena, rows, n, perm, tiles, counts, sparse_capacity, first_live);
}

extern "C" __global__ __launch_bounds__(256) void k_wmma_group_pair(const float *arena, Rows rows,
    uint32_t n, uint32_t *perm, Tile *tiles, uint32_t *counts, uint32_t sparse_capacity,
    uint32_t matrix_capacity, uint32_t first_live) {
    if (first_live == 0)
        group<true, false, true>(arena, rows, n, perm, tiles, counts, sparse_capacity, 0, matrix_capacity);
    else
        group<true, true, true>(arena, rows, n, perm, tiles, counts, sparse_capacity, first_live, matrix_capacity);
}

// Each logical tile owns distinct original-slot outputs. Keep blockIdx.x
// unchanged and visit logical Y indices with no atomics or readback.
template <bool Bounded, typename Run>
__device__ __forceinline__ void launch_tiles(uint32_t count, Run run) {
    if constexpr (Bounded) {
        for (uint32_t y = blockIdx.y; y < count; y += gridDim.y) run(y);
    } else {
        if (blockIdx.y < count) run(blockIdx.y);
    }
}

#define GU(format, mode, indirect) \
    extern "C" __global__ __launch_bounds__(128) void k_routed_gu_##format##_##mode( \
        const uint8_t *stack, const ExpertAddress *addresses, const float *scales, \
        const float *arena, float *act, Rows rows, float beta, float lbeta, float inv_beta, float inv_lbeta) { \
        gate_up<Format::format, indirect>(stack, addresses, scales, arena, act, rows, beta, lbeta, inv_beta, inv_lbeta); \
    }
#define GROUPED_GU(format, mode, indirect, suffix, bounded) \
    extern "C" __global__ __launch_bounds__(128) void k_grouped_gu_##format##_##mode##suffix( \
        const uint8_t *stack, const ExpertAddress *addresses, const float *scales, \
        const float *arena, float *act, Rows rows, float beta, float lbeta, float inv_beta, float inv_lbeta, \
        const uint32_t *perm, const Tile *tiles, const uint32_t *count) { \
        __shared__ CodebookLds<Format::format> codebook; \
        codebook.load(threadIdx.x); \
        __syncthreads(); \
        const CodebookLds<Format::format> *cb = &codebook; \
        launch_tiles<bounded>(*count, [=](uint32_t y) { \
            const Tile tile = tiles[y]; \
            if (tile.count == 1) grouped_gu<1, Format::format, indirect>(stack, addresses, scales, arena, act, rows, perm, tile, beta, lbeta, inv_beta, inv_lbeta, cb); \
            else grouped_gu<tile_width, Format::format, indirect>(stack, addresses, scales, arena, act, rows, perm, tile, beta, lbeta, inv_beta, inv_lbeta, cb); \
        }); \
    }
#define GU_FORMAT(format) \
    GU(format, direct, false) GU(format, indirect, true) \
    GROUPED_GU(format, direct, false, , false) GROUPED_GU(format, indirect, true, , false) \
    GROUPED_GU(format, direct, false, _bounded, true) GROUPED_GU(format, indirect, true, _bounded, true)
GU_FORMAT(iq2_xxs)
GU_FORMAT(iq2_xs)
GU_FORMAT(iq2_s)
GU_FORMAT(iq3_xxs)
GU_FORMAT(iq1_s)
#undef GU_FORMAT
#undef GROUPED_GU
#undef GU

#define DOWN(format, mode, indirect) \
    extern "C" __global__ __launch_bounds__(128) void k_routed_down_##format##_##mode( \
        const uint8_t *stack, const ExpertAddress *addresses, const float *arena, const float *act, float *out, Rows rows) { \
        down<Down::format, indirect>(stack, addresses, arena, act, out, rows); \
    }
#define GROUPED_DOWN(format, mode, indirect, suffix, bounded) \
    extern "C" __global__ __launch_bounds__(128) void k_grouped_down_##format##_##mode##suffix( \
        const uint8_t *stack, const ExpertAddress *addresses, const float *act, float *out, \
        const uint32_t *perm, const Tile *tiles, const uint32_t *count) { \
        launch_tiles<bounded>(*count, [=](uint32_t y) { \
            const Tile tile = tiles[y]; \
            if (tile.count == 1) grouped_down<1, Down::format, indirect>(stack, addresses, act, out, perm, tile); \
            else grouped_down<tile_width, Down::format, indirect>(stack, addresses, act, out, perm, tile); \
        }); \
    }
#define DOWN_FORMAT(format) \
    DOWN(format, direct, false) DOWN(format, indirect, true) \
    GROUPED_DOWN(format, direct, false, , false) GROUPED_DOWN(format, indirect, true, , false) \
    GROUPED_DOWN(format, direct, false, _bounded, true) GROUPED_DOWN(format, indirect, true, _bounded, true)
DOWN_FORMAT(nvfp4)
DOWN_FORMAT(iq4_nl)
DOWN_FORMAT(q2_0)
#undef DOWN_FORMAT
#undef GROUPED_DOWN
#undef DOWN


#define MATRIX_GU(format, mode, indirect, suffix, bounded) \
    extern "C" __global__ __launch_bounds__(128) void k_wmma_gu_##format##_##mode##suffix( \
        const uint8_t *stack, const ExpertAddress *addresses, const float *scales, \
        const float *arena, float *act, Rows rows, float beta, float lbeta, float inv_beta, float inv_lbeta, \
        const uint32_t *perm, const Tile *tiles, const uint32_t *counts, uint32_t sparse_capacity) { \
        launch_tiles<bounded>(counts[1], [=](uint32_t y) { \
            tensor_gu<Format::format, indirect>(stack, addresses, scales, arena, act, rows, perm, \
                tiles[sparse_capacity + y], beta, lbeta, inv_beta, inv_lbeta); \
        }); \
    }
#define MATRIX_GU_FORMAT(format) \
    MATRIX_GU(format, direct, false, , false) MATRIX_GU(format, indirect, true, , false) \
    MATRIX_GU(format, direct, false, _bounded, true) MATRIX_GU(format, indirect, true, _bounded, true)
MATRIX_GU_FORMAT(iq2_xxs)
MATRIX_GU_FORMAT(iq2_xs)
MATRIX_GU_FORMAT(iq2_s)
MATRIX_GU_FORMAT(iq3_xxs)
MATRIX_GU_FORMAT(iq1_s)
#undef MATRIX_GU_FORMAT
#undef MATRIX_GU

namespace {
constexpr uint32_t q8_groups = width / q8_group_width;
constexpr uint32_t groups_per_block = block_cols / q8_group_width;


template <Format F>
__device__ __forceinline__ float quant_scale(INK_GLOBAL_ADDR(uint8_t) block, uint32_t octet, uint32_t meta, float d) {
    if constexpr (F == Format::iq1_s) return ink_quant::iq1_s_scale(ink_quant::iq1_s_meta(block, octet), d);
    else if constexpr (F == Format::iq3_xxs) return scale<F>(d, 1 + 2 * (meta >> 28));
    else return scale<F>(d, unpack<F>(block, octet).twice_scale);
}

template <Format F>
__device__ __forceinline__ I32x2 quant_words_lds(INK_GLOBAL_ADDR(uint8_t) block, uint32_t group,
                                                 uint32_t octet, uint32_t meta,
                                                 const CodebookLds<F> &cb) {
    if constexpr (F == Format::iq3_xxs) {
        const uint32_t signs = signed_octet_mask((meta >> (octet * 7)) & 127);
        const auto codes = block + 2 + group * 8 + octet * 2;
        return {int32_t(signed_codebook_word(cb.table[codes[0]], signs)),
                int32_t(signed_codebook_word(cb.table[codes[1]], signs >> 4))};
    } else if constexpr (F == Format::iq1_s) {
        const uint32_t oct = group * 4 + octet;
        const uint32_t m = ink_quant::iq1_s_meta(block, oct);
        const uint32_t code = block[2 + oct] | (((m >> (3 * (oct % 4))) & 7) << 8);
        const ink_quant::Iq1Octet q{cb.table[code], (m & 0x8000) ? -1 : 1, 1.0f};
        return {int32_t(ink_quant::iq1_s_word(q, 0)), int32_t(ink_quant::iq1_s_word(q, 1))};
    } else {
        const auto code = unpack<F>(block, group * 4 + octet);
        const uint64_t g = cb.table[code.grid];
        return {int32_t(signed_codebook_word(uint32_t(g), code.signs & 15)),
                int32_t(signed_codebook_word(uint32_t(g >> 32), code.signs >> 4))};
    }
}

#if defined(INK_CUDA_ROUTED_S8)
template <Format F, bool Indirect, uint32_t NTiles>
__device__ __forceinline__ void tensor_gu_q8_cuda(const uint8_t *stack, const ExpertAddress *addresses,
    const float *scales, const Q8Group *quant, float *act, const uint32_t *perm,
    Tile tile, uint32_t first, float beta, float lbeta, float inv_beta, float inv_lbeta,
    Q8Group (*staged)[groups_per_block][tensor_width], const CodebookLds<F> &cb) {
    constexpr bool iq3 = F == Format::iq3_xxs;
    const ink_routed_s8::Layout lane{threadIdx.x & 31};
    const uint32_t output = (blockIdx.x * waves + threadIdx.x / 32) * tensor_width;
    const auto base = expert_base<Indirect, true>(stack, addresses, tile.expert, expert_bytes<F>);
    F32x8 gate[NTiles]{}, up[NTiles]{};
    if (base) {
        const auto *w0 = base + (output + lane.row(0)) * row_bytes<F>;
        const auto *w1 = base + (output + lane.row(1)) * row_bytes<F>;
        const uint32_t load_token = threadIdx.x % tensor_width;
        const uint32_t load_group = threadIdx.x / tensor_width;
        const bool live = ink_routed_s8::active_column<NTiles>(tile.count, load_token);
        uint32_t load_row[NTiles]{};
        #pragma unroll
        for (uint32_t t = 0; t < NTiles; ++t) {
            if (live) load_row[t] = perm[tile.first + t * tensor_width + load_token] / slots - first;
        }
        for (uint32_t b = 0; b < width / block_cols; ++b) {
            #pragma unroll
            for (uint32_t t = 0; t < NTiles; ++t) {
                const auto *src = quant + load_row[t] * q8_groups + b * groups_per_block;
                staged[t][load_group][load_token] = live ? src[load_group] : Q8Group{};
            }
            __syncthreads();
            const uint8_t *wg[2]{w0 + b * block_bytes<F>, w1 + b * block_bytes<F>};
            const uint8_t *wu[2]{wg[0] + hidden * row_bytes<F>, wg[1] + hidden * row_bytes<F>};
            const float dg[2]{__half2float(__ushort_as_half(uint16_t(le16(wg[0])))),
                              __half2float(__ushort_as_half(uint16_t(le16(wg[1]))))};
            const float du[2]{__half2float(__ushort_as_half(uint16_t(le16(wu[0])))),
                              __half2float(__ushort_as_half(uint16_t(le16(wu[1]))))};
            for (uint32_t g = 0; g < groups_per_block; ++g) {
                const uint32_t mg[2]{iq3 ? le32(wg[0] + 66 + 4 * g) : 0,
                                     iq3 ? le32(wg[1] + 66 + 4 * g) : 0};
                const uint32_t mu[2]{iq3 ? le32(wu[0] + 66 + 4 * g) : 0,
                                     iq3 ? le32(wu[1] + 66 + 4 * g) : 0};
                constexpr uint32_t steps = iq2_q8_scale_cols<F> == 16 && !iq3 ? 1 : 2;
                #pragma unroll
                for (uint32_t first_step = 0; first_step < 2; first_step += steps) {
                    I32x8 ng[NTiles]{}, nu[NTiles]{};
                    const uint32_t word = lane.k_word();
                    if constexpr (steps == 2) {
                        // One scale spans the group, so both K16 steps sum into the same int32
                        // accumulators and K can be permuted: lane `word` owns octet `word`
                        // (k-words 2*word and 2*word+1) and decodes it once instead of twice.
                        const I32x2 g0 = quant_words_lds<F>(wg[0], g, word, mg[0], cb);
                        const I32x2 g1 = quant_words_lds<F>(wg[1], g, word, mg[1], cb);
                        const I32x2 u0 = quant_words_lds<F>(wu[0], g, word, mu[0], cb);
                        const I32x2 u1 = quant_words_lds<F>(wu[1], g, word, mu[1], cb);
                        #pragma unroll
                        for (uint32_t step = 0; step < 2; ++step) {
                            #pragma unroll
                            for (uint32_t t = 0; t < NTiles; ++t) {
                                const auto *x = staged[t][g];
                                const uint32_t b0 = x[lane.b_column(0)].q[2 * word + step];
                                const uint32_t b1 = x[lane.b_column(1)].q[2 * word + step];
                                ink_routed_s8::accumulate(g0[step], g1[step], b0, b1, ng[t]);
                                ink_routed_s8::accumulate(u0[step], u1[step], b0, b1, nu[t]);
                            }
                        }
                    } else {
                        const uint32_t step = first_step;
                        const uint32_t octet = word / 2 + 2 * step;
                        const uint32_t a0g = quant_words_lds<F>(wg[0], g, octet, mg[0], cb)[word % 2];
                        const uint32_t a1g = quant_words_lds<F>(wg[1], g, octet, mg[1], cb)[word % 2];
                        const uint32_t a0u = quant_words_lds<F>(wu[0], g, octet, mu[0], cb)[word % 2];
                        const uint32_t a1u = quant_words_lds<F>(wu[1], g, octet, mu[1], cb)[word % 2];
                        #pragma unroll
                        for (uint32_t t = 0; t < NTiles; ++t) {
                            const auto *x = staged[t][g];
                            const uint32_t b0 = x[lane.b_column(0)].q[4 * step + word];
                            const uint32_t b1 = x[lane.b_column(1)].q[4 * step + word];
                            ink_routed_s8::accumulate(a0g, a1g, b0, b1, ng[t]);
                            ink_routed_s8::accumulate(a0u, a1u, b0, b1, nu[t]);
                        }
                    }
                    const uint32_t octet = g * 4 + 2 * first_step;
                    float sg[2], su[2];
                    #pragma unroll
                    for (uint32_t j = 0; j < 2; ++j) {
                        sg[j] = quant_scale<F>(wg[j], octet, mg[j], dg[j]);
                        su[j] = quant_scale<F>(wu[j], octet, mu[j], du[j]);
                    }
                    #pragma unroll
                    for (uint32_t t = 0; t < NTiles; ++t) {
                        #pragma unroll
                        for (uint32_t i = 0; i < 8; ++i) {
                            const uint32_t j = lane.c_row_half(i);
                            const float d = staged[t][g][lane.c_column(i)].d;
                            gate[t][i] = fmaf(sg[j] * d, float(ng[t][i]), gate[t][i]);
                            up[t][i] = fmaf(su[j] * d, float(nu[t][i]), up[t][i]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
    const float scale = scales ? scales[tile.expert] : 1.0f;
    #pragma unroll
    for (uint32_t t = 0; t < NTiles; ++t) {
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t col = lane.c_column(i);
            if (ink_routed_s8::active_column<NTiles>(tile.count, col)) {
                const uint32_t assignment = perm[tile.first + t * tensor_width + col];
                act[assignment * hidden + output + lane.c_row(i)] = base
                    ? situ(gate[t][i], up[t][i], scale, beta, lbeta, inv_beta, inv_lbeta) : invalid_number();
            }
        }
    }
}
#endif

template <Format F, bool Indirect>
__device__ __forceinline__ void tensor_gu_q8(const uint8_t *stack, const ExpertAddress *addresses,
    const float *scales, const Q8Group *quant, float *act, const uint32_t *perm,
    Tile tile, uint32_t first, float beta, float lbeta, float inv_beta, float inv_lbeta,
    Q8Group (&staged)[groups_per_block][tensor_width], const CodebookLds<F> &cb) {
#if defined(INK_CUDA_ROUTED_S8)
    tensor_gu_q8_cuda<F, Indirect, 1>(stack, addresses, scales, quant, act, perm, tile,
        first, beta, lbeta, inv_beta, inv_lbeta, &staged, cb);
#else
    constexpr bool iq3 = F == Format::iq3_xxs;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t token = lane % tensor_width;
    const uint32_t half = lane / tensor_width;
    const uint32_t frag = half * 8;
    const uint32_t output = (blockIdx.x * waves + threadIdx.x / 32) * tensor_width;
    const auto base = expert_base<Indirect, true>(stack, addresses, tile.expert, expert_bytes<F>);
    const bool live = token < tile.count;
    const uint32_t assignment = live ? perm[tile.first + token] : 0;
    F32x8 gate{}, up{};
    if (base) {
        const auto w = base + (output + token) * row_bytes<F>;
        const uint32_t load_token = threadIdx.x % tensor_width;
        const uint32_t load_group = threadIdx.x / tensor_width;
        const bool load_live = load_token < tile.count;
        static_assert(groups_per_block * tensor_width == 128);
        const uint32_t load_row = load_live ? perm[tile.first + load_token] / slots - first : 0;
        for (uint32_t b = 0; b < width / block_cols; ++b) {
            const Q8Group *src = quant + load_row * q8_groups + b * groups_per_block;
            staged[load_group][load_token] = load_live ? src[load_group] : Q8Group{};
            __syncthreads();
            const auto wg = w + b * block_bytes<F>;
            const auto wu = wg + hidden * row_bytes<F>;
            const float dg = __half2float(__ushort_as_half(uint16_t(le16(wg))));
            const float du = __half2float(__ushort_as_half(uint16_t(le16(wu))));
            for (uint32_t g = 0; g < groups_per_block; ++g) {
                const uint32_t mg = iq3 ? le32(wg + 66 + 4 * g) : 0;
                const uint32_t mu = iq3 ? le32(wu + 66 + 4 * g) : 0;
                const Q8Group &x = staged[g][token];
                constexpr uint32_t steps = iq2_q8_scale_cols<F> == 16 && !iq3 ? 1 : 2;
                #pragma unroll
                for (uint32_t first_step = 0; first_step < 2; first_step += steps) {
                    I32x8 ng{}, nu{};
                    #pragma unroll
                    for (uint32_t step = first_step; step < first_step + steps; ++step) {
                        const uint32_t octet = half + 2 * step;
                        const WmmaS8Frag v = q8_wmma_words(x, step, half);
                        ng = ink_wmma_s8_native(ink_wmma_prep_s8(quant_words_lds<F>(wg, g, octet, mg, cb)), v, ng);
                        nu = ink_wmma_s8_native(ink_wmma_prep_s8(quant_words_lds<F>(wu, g, octet, mu, cb)), v, nu);
                    }
                    const uint32_t octet = g * 4 + 2 * first_step;
                    const float sg = quant_scale<F>(wg, octet, mg, dg);
                    const float su = quant_scale<F>(wu, octet, mu, du);
                    #pragma unroll
                    for (uint32_t i = 0; i < 8; ++i) {
                        const int row = int(ink_wmma_row(half, i));
                        gate[i] = fmaf(ink_shfl32(sg, row) * x.d, float(ng[i]), gate[i]);
                        up[i] = fmaf(ink_shfl32(su, row) * x.d, float(nu[i]), up[i]);
                    }
                }
            }
            __syncthreads();
        }
        gate = ink_wmma_finish(gate);
        up = ink_wmma_finish(up);
    }
    if (!live) return;
    const float scale = scales ? scales[tile.expert] : 1.0f;
    #pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
        act[assignment * hidden + output + frag + i] = base
            ? situ(gate[i], up[i], scale, beta, lbeta, inv_beta, inv_lbeta) : invalid_number();
    }
#endif
}
template <Format F, bool Indirect, uint32_t NT>
__device__ __forceinline__ void tensor_gu_q8_multi(const uint8_t *stack, const ExpertAddress *addresses,
    const float *scales, const Q8Group *quant, float *act, const uint32_t *perm,
    Tile tile, uint32_t first, float beta, float lbeta, float inv_beta, float inv_lbeta,
    Q8Group (&staged)[4][4][tensor_width], const CodebookLds<F> &cb) {
#if defined(INK_CUDA_ROUTED_S8)
    // Two N16 tiles of staged activations fill the same bytes as the HIP layout.
    static_assert(sizeof(staged) == 2 * groups_per_block * tensor_width * sizeof(Q8Group));
    auto *cuda_staged = reinterpret_cast<Q8Group (*)[groups_per_block][tensor_width]>(&staged[0][0][0]);
    if constexpr (NT == 2) {
        tensor_gu_q8_cuda<F, Indirect, 2>(stack, addresses, scales, quant, act, perm, tile,
            first, beta, lbeta, inv_beta, inv_lbeta, cuda_staged, cb);
    } else {
        tensor_gu_q8_cuda<F, Indirect, 2>(stack, addresses, scales, quant, act, perm, tile,
            first, beta, lbeta, inv_beta, inv_lbeta, cuda_staged, cb);
        Tile t2{tile.expert, tile.first + 2u * tensor_width, tensor_width};
        tensor_gu_q8_cuda<F, Indirect, 2>(stack, addresses, scales, quant, act, perm, t2,
            first, beta, lbeta, inv_beta, inv_lbeta, cuda_staged, cb);
    }
#else
    static_assert(NT == 2 || NT == 4);
    constexpr bool iq3 = F == Format::iq3_xxs;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31;
    const uint32_t token = lane % tensor_width;
    const uint32_t half = lane / tensor_width;
    const uint32_t frag = half * 8;
    const uint32_t output = (blockIdx.x * waves + tid / 32) * tensor_width;
    const auto base = expert_base<Indirect, true>(stack, addresses, tile.expert, expert_bytes<F>);
    uint32_t assign[NT];
    #pragma unroll
    for (uint32_t t = 0; t < NT; ++t) {
        assign[t] = perm[tile.first + t * tensor_width + token];
    }
    F32x8 gate[NT]{}, up[NT]{};
    if (base) {
        const auto w = base + (output + token) * row_bytes<F>;
        // 128 threads = 16 tokens x 4 groups x 2 tiles -> loads 9.2 KB LDS in 1-2 loads/thread.
        const uint32_t load_tok = tid & 15u;
        const uint32_t load_slot = tid >> 4; // 0..7
        const uint32_t load_g = load_slot & 3u;
        const uint32_t load_t0 = load_slot >> 2; // 0..1
        const uint32_t load_row0 = perm[tile.first + load_t0 * tensor_width + load_tok] / slots - first;
        const uint32_t load_row1 = NT == 4
            ? perm[tile.first + (load_t0 + 2u) * tensor_width + load_tok] / slots - first
            : 0u;
        for (uint32_t b = 0; b < width / block_cols; ++b) {
            const auto wg = w + b * block_bytes<F>;
            const auto wu = wg + hidden * row_bytes<F>;
            const float dg = __half2float(__ushort_as_half(uint16_t(le16(wg))));
            const float du = __half2float(__ushort_as_half(uint16_t(le16(wu))));
            #pragma unroll 1
            for (uint32_t g_base = 0; g_base < groups_per_block; g_base += 4u) {
                staged[load_t0][load_g][load_tok] = quant[load_row0 * q8_groups + b * groups_per_block + g_base + load_g];
                if constexpr (NT == 4) {
                    staged[load_t0 + 2u][load_g][load_tok] = quant[load_row1 * q8_groups + b * groups_per_block + g_base + load_g];
                }
                __syncthreads();
                #pragma unroll 1
                for (uint32_t gl = 0; gl < 4u; ++gl) {
                    const uint32_t g = g_base + gl;
                    const uint32_t mg = iq3 ? le32(wg + 66 + 4 * g) : 0;
                    const uint32_t mu = iq3 ? le32(wu + 66 + 4 * g) : 0;
                    constexpr uint32_t steps = iq2_q8_scale_cols<F> == 16 && !iq3 ? 1 : 2;
                    #pragma unroll 1
                    for (uint32_t first_step = 0; first_step < 2; first_step += steps) {
                        const uint32_t octet_base = g * 4 + 2 * first_step;
                        WmmaS8Frag wg_i8[steps];
                        #pragma unroll
                        for (uint32_t s = 0; s < steps; ++s) {
                            wg_i8[s] = ink_wmma_prep_s8(quant_words_lds<F>(wg, g, half + 2 * (first_step + s), mg, cb));
                        }
                        const float sg = quant_scale<F>(wg, octet_base, mg, dg);
                        float gscale[8];
                        #pragma unroll
                        for (uint32_t i = 0; i < 8; ++i) gscale[i] = ink_shfl32(sg, int(ink_wmma_row(half, i)));
                        #pragma unroll
                        for (uint32_t t = 0; t < NT; ++t) {
                            const Q8Group &xt = staged[t][gl][token];
                            I32x8 ng{};
                            #pragma unroll
                            for (uint32_t s = 0; s < steps; ++s) {
                                ng = ink_wmma_s8_native(wg_i8[s], q8_wmma_words(xt, first_step + s, half), ng);
                            }
                            #pragma unroll
                            for (uint32_t i = 0; i < 8; ++i) {
                                gate[t][i] = fmaf(gscale[i] * xt.d, float(ng[i]), gate[t][i]);
                            }
                            __builtin_amdgcn_sched_barrier(0);
                        }

                        WmmaS8Frag wu_i8[steps];
                        #pragma unroll
                        for (uint32_t s = 0; s < steps; ++s) {
                            wu_i8[s] = ink_wmma_prep_s8(quant_words_lds<F>(wu, g, half + 2 * (first_step + s), mu, cb));
                        }
                        const float su = quant_scale<F>(wu, octet_base, mu, du);
                        float uscale[8];
                        #pragma unroll
                        for (uint32_t i = 0; i < 8; ++i) uscale[i] = ink_shfl32(su, int(ink_wmma_row(half, i)));
                        #pragma unroll
                        for (uint32_t t = 0; t < NT; ++t) {
                            const Q8Group &xt = staged[t][gl][token];
                            I32x8 nu{};
                            #pragma unroll
                            for (uint32_t s = 0; s < steps; ++s) {
                                nu = ink_wmma_s8_native(wu_i8[s], q8_wmma_words(xt, first_step + s, half), nu);
                            }
                            #pragma unroll
                            for (uint32_t i = 0; i < 8; ++i) {
                                up[t][i] = fmaf(uscale[i] * xt.d, float(nu[i]), up[t][i]);
                            }
                            __builtin_amdgcn_sched_barrier(0);
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
    const float scale = scales ? scales[tile.expert] : 1.0f;
    #pragma unroll
    for (uint32_t t = 0; t < NT; ++t) {
        const F32x8 g_out = ink_wmma_finish(gate[t]);
        const F32x8 u_out = ink_wmma_finish(up[t]);
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) {
            act[assign[t] * hidden + output + frag + i] = base
                ? situ(g_out[i], u_out[i], scale, beta, lbeta, inv_beta, inv_lbeta) : invalid_number();
        }
    }
#endif
}

#if defined(INK_CUDA_ROUTED_S8)
// ---- v2 gate_up (cuda_moe_v2.h): staged weights, wide loads, one pass per job ----
// One CTA of 4 warps computes 64 gate and 64 up rows for NT N16 tiles of one expert, as
// tensor_gu_q8_cuda does, with the same int32 sums, scales and fmaf order per output:
//   - weight rows go through shared memory (RawStage) one 256-column quant block at a time;
//   - every octet is decoded once. Formats with one scale per 16 columns (iq2_xs, iq2_s)
//     hand the octet's two words to the lanes that use them with two quad shuffles;
//   - 4-tile jobs make one pass over the weights instead of two.
namespace v2 {
using namespace ink_moe_v2;

template <Format F>
constexpr uint32_t raw_stride = (block_bytes<F> + 29) / 16 == 4 ? 80 : (block_bytes<F> + 29) / 16 * 16;

template <Format F, uint32_t NTmax>
struct GuShared {
    alignas(16) uint32_t x[NTmax * 16 * xs_words];
    alignas(16) uint8_t raw[waves][32][raw_stride<F>];
};

template <Format F>
using GuRaw = RawStage<32, block_bytes<F>, raw_stride<F>>;

struct Octet2 {
    uint32_t lo, hi;
};

// The two s8 words of octet `octet` of q8 group `group` of the quant block at `blk`
// (shared memory), the same words quant_words_lds returns.
template <Format F>
__device__ __forceinline__ Octet2 octet_words(const uint8_t *blk, uint32_t group, uint32_t octet,
                                              const CodebookLds<F> &cb) {
    if constexpr (F == Format::iq2_xxs) {
        const uint32_t meta = lds16(blk + 6 + 8 * group) | lds16(blk + 8 + 8 * group) << 16;
        const uint32_t signs = signed_octet_mask((meta >> (7 * octet)) & 127);
        const uint64_t g = cb.table[blk[2 + 8 * group + octet]];
        return {signed_codebook_word(uint32_t(g), signs & 15), signed_codebook_word(uint32_t(g >> 32), signs >> 4)};
    } else if constexpr (F == Format::iq2_xs) {
        const uint32_t code = lds16(blk + 2 + 2 * (4 * group + octet));
        const uint32_t signs = signed_octet_mask(code >> 9);
        const uint64_t g = cb.table[code & 511];
        return {signed_codebook_word(uint32_t(g), signs & 15), signed_codebook_word(uint32_t(g >> 32), signs >> 4)};
    } else if constexpr (F == Format::iq2_s) {
        const uint32_t high = (blk[66 + group] >> (2 * octet)) & 3;
        const uint32_t signs = blk[34 + 4 * group + octet];
        const uint64_t g = cb.table[blk[2 + 4 * group + octet] | (high << 8)];
        return {signed_codebook_word(uint32_t(g), signs & 15), signed_codebook_word(uint32_t(g >> 32), signs >> 4)};
    } else {
        static_assert(F == Format::iq1_s);
        const uint32_t m = lds16(blk + 34 + 2 * group);
        const uint32_t code = blk[2 + 4 * group + octet] | (((m >> (3 * octet)) & 7) << 8);
        const ink_quant::Iq1Octet q{cb.table[code], (m & 0x8000) ? -1 : 1, 1.0f};
        return {ink_quant::iq1_s_word(q, 0), ink_quant::iq1_s_word(q, 1)};
    }
}

// Row scale of q8 group `group`, K16 step `step`: quant_scale<F>(block, group * 4 + 2 * step, ...).
template <Format F>
__device__ __forceinline__ float row_scale(const uint8_t *blk, uint32_t group, uint32_t step, float d) {
    if constexpr (F == Format::iq2_xxs) {
        return scale<F>(d, 1 + 2 * (lds16(blk + 8 + 8 * group) >> 12));
    } else if constexpr (F == Format::iq1_s) {
        return ink_quant::iq1_s_scale(lds16(blk + 34 + 2 * group), d);
    } else {
        const uint32_t byte = blk[block_bytes<F> - 8 + group];
        return scale<F>(d, 1 + 2 * ((byte >> (4 * step)) & 15));
    }
}

// Lane w holds words (lo, hi) of octet w of a 16-column-scale group; the K16 step `step`
// layout wants word w % 2 of octet 2 * step + w / 2 on lane w. Two quad shuffles move them.
__device__ __forceinline__ void quad_transpose(Octet2 o, uint32_t w, uint32_t (&out)[2]) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t src = (lane & ~3u) | ((~w & 1u) << 1) | (w >> 1);  // 2, 0, 3, 1
    const uint32_t s1 = __shfl_sync(0xffffffffu, w < 2 ? o.hi : o.lo, int(src), 32);
    const uint32_t s2 = __shfl_xor_sync(0xffffffffu, w >= 2 ? o.hi : o.lo, 3, 32);
    out[0] = w == 0 ? o.lo : w == 2 ? s2 : s1;
    out[1] = w == 3 ? o.hi : w == 1 ? s2 : s1;
}

template <uint32_t NT>
__device__ __forceinline__ bool live_column(uint32_t count, uint32_t column) {
    // Multi-tile jobs hold only full N16 descriptors of one expert.
    return NT > 1 || column < count;
}

// Adds one group's (or one K16 step's) int32 sums into `out` the way v1 does:
// out = fmaf(row_scale * column_scale, float(sum), out).
template <bool Magic, uint32_t NT>
__device__ __forceinline__ void scale_into(F32x8 (&out)[NT], const I32x8 (&acc)[NT], const float (&rs)[2],
                                           const uint32_t *xw, uint32_t group, ink_routed_s8::Layout lane) {
    #pragma unroll
    for (uint32_t t = 0; t < NT; ++t) {
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) {
            const float d = x_scale(xw, t, lane.c_column(i), group);
            out[t][i] = fmaf(rs[lane.c_row_half(i)] * d, acc_float<Magic>(acc[t][i]), out[t][i]);
        }
    }
}

template <Format F, bool Indirect, uint32_t NT, bool Shuffle = true, bool Magic = true, uint32_t NTmax>
__device__ __forceinline__ void gate_up_q8(const uint8_t *stack, const ExpertAddress *addresses,
    const float *scales, const Q8Group *quant, float *act, const uint32_t *perm,
    Tile tile, uint32_t first, float beta, float lbeta, float inv_beta, float inv_lbeta,
    GuShared<F, NTmax> &sh, const CodebookLds<F> &cb) {
    static_assert(F != Format::iq3_xxs, "iq3_xxs keeps the v1 kernel");
    static_assert(NT <= NTmax);
    constexpr bool whole = iq2_q8_scale_cols<F> == 32;  // one scale per q8 group: K permuted
    constexpr uint32_t blocks = width / block_cols;
    constexpr uint32_t stages = blocks * (groups_per_block / xs_groups);
    const ink_routed_s8::Layout lane{threadIdx.x & 31};
    const uint32_t w = lane.k_word();
    const uint32_t warp = threadIdx.x / 32;
    const uint32_t output = (blockIdx.x * waves + warp) * tensor_width;
    const auto base = expert_base<Indirect, true>(stack, addresses, tile.expert, expert_bytes<F>);
    F32x8 gate[NT]{}, up[NT]{};
    if (base) {
        // Warp-local rows 0-15 are gate rows output + r, rows 16-31 the matching up rows.
        auto row_offset = [&](uint32_t r) {
            return (output + (r & 15) + (r >= 16 ? hidden : 0)) * row_bytes<F>;
        };
        GuRaw<F> raw;
        raw.init(lane.lane, row_offset);
        XStage<NT> xs;
        xs.init([&](uint32_t t, uint32_t column) {
            return live_column<NT>(tile.count, column)
                ? (perm[tile.first + t * tensor_width + column] / slots - first) * (q8_groups * 9 / 4) : none;
        });
        const auto *xbase = reinterpret_cast<const uint4 *>(quant);
        uint8_t *slots_w = &sh.raw[warp][0][0];
        // This lane's four rows: gate r, gate r + 8, up r, up r + 8.
        const uint32_t r0 = lane.row(0);
        const uint32_t rows[4]{r0, r0 + 8, r0 + 16, r0 + 24};
        raw.load(base, lane.lane, 0);
        xs.load(xbase, 0);
        #pragma unroll 1
        for (uint32_t b = 0; b < blocks; ++b) {
            raw.store(slots_w, lane.lane);
            if (b + 1 < blocks) raw.load(base, lane.lane, (b + 1) * block_bytes<F>);
            const uint8_t *blk[4];
            #pragma unroll
            for (uint32_t q = 0; q < 4; ++q)
                blk[q] = slots_w + rows[q] * raw_stride<F> + phase(base, row_offset(rows[q]) + b * block_bytes<F>);
            float d[4];
            #pragma unroll 1
            for (uint32_t half = 0; half < groups_per_block / xs_groups; ++half) {
                const uint32_t stage = b * (groups_per_block / xs_groups) + half;
                xs.store(sh.x);
                __syncthreads();
                if (stage + 1 < stages) xs.load(xbase, stage + 1);
                if (half == 0) {
                    #pragma unroll
                    for (uint32_t q = 0; q < 4; ++q) d[q] = lds_half(blk[q]);
                }
                #pragma unroll 1
                for (uint32_t gl = 0; gl < xs_groups; ++gl) {
                    const uint32_t g = half * xs_groups + gl;
                    // a[q][s]: the A word of row q for K16 step s. Whole-scale formats use the
                    // octet's own words (K permuted); the others use the canonical layout.
                    uint32_t a[4][2];
                    if constexpr (whole || Shuffle) {
                        #pragma unroll
                        for (uint32_t q = 0; q < 4; ++q) {
                            const Octet2 o = octet_words<F>(blk[q], g, w, cb);
                            if constexpr (whole) { a[q][0] = o.lo; a[q][1] = o.hi; }
                            else quad_transpose(o, w, a[q]);
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t step = 0; step < 2; ++step) {
                            #pragma unroll
                            for (uint32_t q = 0; q < 4; ++q) {
                                const Octet2 e = octet_words<F>(blk[q], g, w / 2 + 2 * step, cb);
                                a[q][step] = w % 2 ? e.hi : e.lo;
                            }
                        }
                    }
                    #pragma unroll
                    for (uint32_t step = 0; step < 2; step += whole ? 2 : 1) {
                        float rs[4];
                        #pragma unroll
                        for (uint32_t q = 0; q < 4; ++q) rs[q] = row_scale<F>(blk[q], g, step, d[q]);
                        #pragma unroll
                        for (uint32_t m = 0; m < 2; ++m) {  // gate, then up
                            I32x8 acc[NT];
                            acc_reset<Magic>(acc);
                            #pragma unroll
                            for (uint32_t s = 0; s < (whole ? 2u : 1u); ++s) {
                                const uint32_t word = whole ? 2 * w + s : 4 * step + w;
                                const uint32_t a0 = a[2 * m][whole ? s : step];
                                const uint32_t a1 = a[2 * m + 1][whole ? s : step];
                                #pragma unroll
                                for (uint32_t t = 0; t < NT; ++t) {
                                    const uint32_t b0 = x_word(sh.x, t, lane.b_column(0), gl, word);
                                    const uint32_t b1 = x_word(sh.x, t, lane.b_column(1), gl, word);
                                    ink_routed_s8::accumulate(a0, a1, b0, b1, acc[t]);
                                }
                            }
                            const float pair[2]{rs[2 * m], rs[2 * m + 1]};
                            scale_into<Magic>(m == 0 ? gate : up, acc, pair, sh.x, gl, lane);
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
    const float scale = scales ? scales[tile.expert] : 1.0f;
    #pragma unroll
    for (uint32_t t = 0; t < NT; ++t) {
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t col = lane.c_column(i);
            if (live_column<NT>(tile.count, col)) {
                const uint32_t assignment = perm[tile.first + t * tensor_width + col];
                act[assignment * hidden + output + lane.c_row(i)] = base
                    ? situ(gate[t][i], up[t][i], scale, beta, lbeta, inv_beta, inv_lbeta) : invalid_number();
            }
        }
    }
}
} // namespace v2
#endif
} // namespace

extern "C" __global__ __launch_bounds__(128) void k_route_quantize_q8(
    const float *arena, Rows rows, uint32_t first, const uint32_t *counts, Q8Group *quant) {
    if (counts[1] == 0) return;
    constexpr uint32_t threads_per_group = 8;
    const uint32_t group = blockIdx.x * (128 / threads_per_group) + threadIdx.x / threads_per_group;
    if (group >= q8_groups) return;
    const uint32_t part = threadIdx.x % threads_per_group;
    const uint32_t token = blockIdx.y;
    const float *p = arena + rows.x + int64_t(first + token) * rows.stride + group * q8_group_width;
    quantize_q8_part(p, quant[token * q8_groups + group], part);
}

#define MATRIX_Q8(format, mode, indirect, suffix, bounded) \
    extern "C" __global__ __launch_bounds__(128) void k_wmma_q8_gu_##format##_##mode##suffix( \
        const uint8_t *stack, const ExpertAddress *addresses, const float *scales, \
        const Q8Group *quant, float *act, uint32_t first, float beta, float lbeta, float inv_beta, float inv_lbeta, \
        const uint32_t *perm, const Tile *tiles, const uint32_t *counts, uint32_t sparse_capacity) { \
        if (blockIdx.y >= counts[1]) return; \
        __shared__ Q8Group staged[groups_per_block][tensor_width]; \
        __shared__ CodebookLds<Format::format> cb; \
        cb.load(threadIdx.x); \
        __syncthreads(); \
        launch_tiles<bounded>(counts[1], [&](uint32_t y) { \
            tensor_gu_q8<Format::format, indirect>(stack, addresses, scales, quant, act, perm, tiles[sparse_capacity + y], \
                first, beta, lbeta, inv_beta, inv_lbeta, staged, cb); \
        }); \
    }
#define MATRIX_Q8_FORMAT(format) \
    MATRIX_Q8(format, direct, false, , false) MATRIX_Q8(format, indirect, true, , false) \
    MATRIX_Q8(format, direct, false, _bounded, true) MATRIX_Q8(format, indirect, true, _bounded, true)
MATRIX_Q8_FORMAT(iq2_xxs)
MATRIX_Q8_FORMAT(iq2_xs)
MATRIX_Q8_FORMAT(iq2_s)
MATRIX_Q8_FORMAT(iq3_xxs)
MATRIX_Q8_FORMAT(iq1_s)
#define MATRIX_Q8_AS_V2(format) \
    MATRIX_Q8(format, direct, false, _v2, false) MATRIX_Q8(format, indirect, true, _v2, false) \
    MATRIX_Q8(format, direct, false, _bounded_v2, true) MATRIX_Q8(format, indirect, true, _bounded_v2, true)
#if !defined(INK_CUDA_ROUTED_S8)
MATRIX_Q8_AS_V2(iq2_xxs)
MATRIX_Q8_AS_V2(iq2_xs)
MATRIX_Q8_AS_V2(iq2_s)
MATRIX_Q8_AS_V2(iq1_s)
#endif
MATRIX_Q8_AS_V2(iq3_xxs)
#undef MATRIX_Q8_AS_V2
#undef MATRIX_Q8_FORMAT
#undef MATRIX_Q8

#define MATRIX_Q8_PAIR(format, mode, indirect, name) \
    extern "C" __global__ __launch_bounds__(128) void k_wmma_q8_gu_##format##_##mode##_pair##name( \
        const uint8_t *stack, const ExpertAddress *addresses, const float *scales, \
        const Q8Group *quant, float *act, uint32_t first, float beta, float lbeta, float inv_beta, float inv_lbeta, \
        const uint32_t *perm, const Tile *tiles, const uint32_t *counts, uint32_t sparse_capacity, uint32_t matrix_capacity) { \
        if (blockIdx.y >= counts[2]) return; \
        union SharedQ8 { \
            Q8Group multi[4][4][tensor_width]; \
            Q8Group single[groups_per_block][tensor_width]; \
        }; \
        __shared__ SharedQ8 staged; \
        __shared__ CodebookLds<Format::format> cb; \
        cb.load(threadIdx.x); \
        __syncthreads(); \
        const auto *m = tiles + sparse_capacity; \
        const auto *gu = reinterpret_cast<const uint32_t *>(m + matrix_capacity); \
        launch_tiles<true>(counts[2], [&](uint32_t y) { \
            const uint32_t job = gu[y]; \
            const uint32_t base_tile = job >> 2; \
            const uint32_t take = (job & 3u) + 1u; \
            if (take == 4u) \
                tensor_gu_q8_multi<Format::format, indirect, 4>(stack, addresses, scales, quant, act, perm, m[base_tile], \
                    first, beta, lbeta, inv_beta, inv_lbeta, staged.multi, cb); \
            else if (take == 2u) \
                tensor_gu_q8_multi<Format::format, indirect, 2>(stack, addresses, scales, quant, act, perm, m[base_tile], \
                    first, beta, lbeta, inv_beta, inv_lbeta, staged.multi, cb); \
            else \
                tensor_gu_q8<Format::format, indirect>(stack, addresses, scales, quant, act, perm, m[base_tile], \
                    first, beta, lbeta, inv_beta, inv_lbeta, staged.single, cb); \
        }); \
    }
#define MATRIX_Q8_PAIR_FORMAT(format, name) \
    MATRIX_Q8_PAIR(format, direct, false, name) MATRIX_Q8_PAIR(format, indirect, true, name)
MATRIX_Q8_PAIR_FORMAT(iq2_xxs, )
MATRIX_Q8_PAIR_FORMAT(iq2_xs, )
MATRIX_Q8_PAIR_FORMAT(iq2_s, )
MATRIX_Q8_PAIR_FORMAT(iq3_xxs, )
MATRIX_Q8_PAIR_FORMAT(iq1_s, )

// v2 entry points (`_pair_v2`, and `_v2` after the non-pair names). The engine loads them
// unless INK_MOE_V2=0. iq3_xxs, and every format on HIP, run the v1 code under the v2 name.
#if defined(INK_CUDA_ROUTED_S8)
#define V2_GU(format, indirect, NT, shuffle, magic, tile_value) \
    v2::gate_up_q8<Format::format, indirect, NT, shuffle, magic>(stack, addresses, scales, quant, act, perm, \
        tile_value, first, beta, lbeta, inv_beta, inv_lbeta, sh, cb)
#define MATRIX_Q8_PAIR_V2(format, mode, indirect, name, shuffle, magic, fuse) \
    extern "C" __global__ __launch_bounds__(128) void k_wmma_q8_gu_##format##_##mode##_pair_v2##name( \
        const uint8_t *stack, const ExpertAddress *addresses, const float *scales, \
        const Q8Group *quant, float *act, uint32_t first, float beta, float lbeta, float inv_beta, float inv_lbeta, \
        const uint32_t *perm, const Tile *tiles, const uint32_t *counts, uint32_t sparse_capacity, uint32_t matrix_capacity) { \
        if (blockIdx.y >= counts[2]) return; \
        __shared__ v2::GuShared<Format::format, fuse ? 4 : 2> sh; \
        __shared__ CodebookLds<Format::format> cb; \
        cb.load(threadIdx.x); \
        __syncthreads(); \
        const auto *m = tiles + sparse_capacity; \
        const auto *gu = reinterpret_cast<const uint32_t *>(m + matrix_capacity); \
        launch_tiles<true>(counts[2], [&](uint32_t y) { \
            const uint32_t job = gu[y]; \
            const Tile tile = m[job >> 2]; \
            const uint32_t take = (job & 3u) + 1u; \
            if constexpr (fuse) { \
                if (take == 4u) { V2_GU(format, indirect, (fuse ? 4 : 2), shuffle, magic, tile); return; } \
            } \
            if (take >= 2u) { \
                V2_GU(format, indirect, 2, shuffle, magic, tile); \
                if (take == 4u) \
                    V2_GU(format, indirect, 2, shuffle, magic, (Tile{tile.expert, tile.first + 2u * tensor_width, tensor_width})); \
            } else { \
                V2_GU(format, indirect, 1, shuffle, magic, tile); \
            } \
        }); \
    }
#define MATRIX_Q8_V2(format, mode, indirect, suffix, bounded) \
    extern "C" __global__ __launch_bounds__(128) void k_wmma_q8_gu_##format##_##mode##suffix##_v2( \
        const uint8_t *stack, const ExpertAddress *addresses, const float *scales, \
        const Q8Group *quant, float *act, uint32_t first, float beta, float lbeta, float inv_beta, float inv_lbeta, \
        const uint32_t *perm, const Tile *tiles, const uint32_t *counts, uint32_t sparse_capacity) { \
        if (blockIdx.y >= counts[1]) return; \
        __shared__ v2::GuShared<Format::format, 1> sh; \
        __shared__ CodebookLds<Format::format> cb; \
        cb.load(threadIdx.x); \
        __syncthreads(); \
        launch_tiles<bounded>(counts[1], [&](uint32_t y) { \
            V2_GU(format, indirect, 1, true, true, tiles[sparse_capacity + y]); \
        }); \
    }
#define MATRIX_Q8_V2_FORMAT(format) \
    MATRIX_Q8_PAIR_V2(format, direct, false, , true, true, true) \
    MATRIX_Q8_PAIR_V2(format, indirect, true, , true, true, true) \
    MATRIX_Q8_V2(format, direct, false, , false) MATRIX_Q8_V2(format, indirect, true, , false) \
    MATRIX_Q8_V2(format, direct, false, _bounded, true) MATRIX_Q8_V2(format, indirect, true, _bounded, true)
MATRIX_Q8_V2_FORMAT(iq2_xxs)
MATRIX_Q8_V2_FORMAT(iq2_xs)
MATRIX_Q8_V2_FORMAT(iq2_s)
MATRIX_Q8_V2_FORMAT(iq1_s)
#if defined(INK_MOE_V2_BENCH)
// Micro-benchmark variants (bench/micro/moe_prefill.cu): one change left out at a time.
#define MATRIX_Q8_V2_BENCH(format) \
    MATRIX_Q8_PAIR_V2(format, direct, false, _nofuse, true, true, false) \
    MATRIX_Q8_PAIR_V2(format, direct, false, _noshuf, false, true, true) \
    MATRIX_Q8_PAIR_V2(format, direct, false, _i2f, true, false, true)
MATRIX_Q8_V2_BENCH(iq2_xxs)
MATRIX_Q8_V2_BENCH(iq2_xs)
MATRIX_Q8_V2_BENCH(iq2_s)
MATRIX_Q8_V2_BENCH(iq1_s)
#undef MATRIX_Q8_V2_BENCH
#endif
#undef MATRIX_Q8_V2_FORMAT
#undef MATRIX_Q8_V2
#undef MATRIX_Q8_PAIR_V2
#undef V2_GU
MATRIX_Q8_PAIR_FORMAT(iq3_xxs, _v2)
#else
MATRIX_Q8_PAIR_FORMAT(iq2_xxs, _v2)
MATRIX_Q8_PAIR_FORMAT(iq2_xs, _v2)
MATRIX_Q8_PAIR_FORMAT(iq2_s, _v2)
MATRIX_Q8_PAIR_FORMAT(iq3_xxs, _v2)
MATRIX_Q8_PAIR_FORMAT(iq1_s, _v2)
#endif
#undef MATRIX_Q8_PAIR_FORMAT
#undef MATRIX_Q8_PAIR

#define MATRIX_DOWN(format, mode, indirect, suffix, bounded) \
    extern "C" __global__ __launch_bounds__(128) void k_wmma_down_##format##_##mode##suffix( \
        const uint8_t *stack, const ExpertAddress *addresses, const float *act, float *out, \
        const uint32_t *perm, const Tile *tiles, const uint32_t *counts, uint32_t sparse_capacity) { \
        launch_tiles<bounded>(counts[1], [=](uint32_t y) { \
            tensor_down<Down::format, indirect>(stack, addresses, act, out, perm, tiles[sparse_capacity + y]); \
        }); \
    }
#define MATRIX_DOWN_FORMAT(format) \
    MATRIX_DOWN(format, direct, false, , false) MATRIX_DOWN(format, indirect, true, , false) \
    MATRIX_DOWN(format, direct, false, _bounded, true) MATRIX_DOWN(format, indirect, true, _bounded, true)
MATRIX_DOWN_FORMAT(nvfp4)
MATRIX_DOWN_FORMAT(iq4_nl)
MATRIX_DOWN_FORMAT(q2_0)
#undef MATRIX_DOWN_FORMAT
#undef MATRIX_DOWN

namespace {

__device__ __forceinline__ float routed_sum(const float *scales, const float *values,
                                          const float *routes, uint32_t *failed) {
    float sum;
    const bool valid = routed_fold<width>(scales, values, routes, sum);
    if (ink_ballot32(!valid) && (threadIdx.x & 31) == 0) atomicOr(failed, 1u);
    return valid ? sum : invalid_number();
}

} // namespace

extern "C" __global__ __launch_bounds__(128) void k_routed_reduce(
    const float *scales, const float *down, float *arena, uint32_t *failed, Rows rows) {
    const uint32_t token = blockIdx.y;
    const uint32_t col = blockIdx.x * 128 + threadIdx.x;
    const int64_t delta = int64_t(token) * rows.stride;
    arena[rows.y + delta + col] = routed_sum(scales, down + token * slots * width + col,
                                           arena + rows.routes + delta, failed);
}

extern "C" __global__ __launch_bounds__(128) void k_routed_reduce_post(
    const float *scales, const float *down, float *arena, uint32_t *failed, Rows rows,
    const uint8_t *pb, float *cs, PostOffsets post) {
    const uint32_t col = blockIdx.x * 128 + threadIdx.x;
    const float sum = routed_sum(scales, down + col, arena + rows.routes, failed);
    arena[rows.y + col] = sum;
    moe_post_channel(cs + post.history + 3 * col,
                     reinterpret_cast<const float *>(pb + post.convw) + 4 * col,
                     arena[post.residual + col], arena + post.out + col, sum);
}

template <uint32_t Tokens>
__device__ __forceinline__ void routed_reduce_post_prefix_static(
    const float *__restrict__ scales, const float *__restrict__ down,
    float *__restrict__ arena, uint32_t *__restrict__ failed, Rows rows,
    const uint8_t *__restrict__ pb, float *__restrict__ cs, PostOffsets post,
    VerifierPrefix prefix) {
    static_assert(Tokens >= 2 && Tokens <= 4 && Tokens * slots <= 32);
    const uint32_t lane = threadIdx.x;
    const uint32_t col = blockIdx.x * 32u + lane;
    float my_sc = 1.0f, my_w = 0.0f;
    bool my_ok = true;
    if (lane < Tokens * slots) {
        const uint32_t lt = lane / slots;
        const uint32_t ls = lane % slots;
        const float *rptr = arena + int64_t(rows.routes) + int64_t(lt) * rows.stride;
        const float id = rptr[ls];
        my_ok = valid_route(id);
        for (uint32_t p = 0; p < ls; ++p) my_ok &= (id != rptr[p]);
        if (my_ok) {
            if (scales) my_sc = scales[uint32_t(id)];
            my_w = rptr[slots + ls];
        }
    }
    const uint32_t bad_mask = ink_ballot32(!my_ok);

    // Preload all Tokens x 8 down values & accumulate in parallel across tokens.
    float ys[Tokens];
    bool any_bad = false;
    #pragma unroll
    for (uint32_t t = 0; t < Tokens; ++t) {
        const bool tok_ok = ((bad_mask >> (t * slots)) & 0xFFu) == 0u;
        float sum = 0.0f;
        if (tok_ok) {
            const float *dp = down + t * slots * width + col;
            #pragma unroll
            for (uint32_t s = 0; s < slots; ++s) {
                const int src_lane = int(t * slots + s);
                const float sc = ink_shfl32(my_sc, src_lane);
                const float wt = ink_shfl32(my_w, src_lane);
                const float d = dp[s * width];
                const float weighted = (scales ? d * sc : d) * wt;
                sum = s == 0 ? weighted : sum + weighted;
            }
        }
        const bool ok = tok_ok && isfinite(sum);
        any_bad |= !ok;
        ys[t] = ok ? sum : invalid_number();
    }
    if (ink_ballot32(any_bad) && lane == 0) atomicOr(failed, 1u);

    float *h = cs + post.history + 3u * col;
    const float *w = reinterpret_cast<const float *>(pb + post.convw) + 4u * col;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    #pragma unroll
    for (uint32_t t = 0; t < Tokens; ++t) {
        const int64_t delta = int64_t(t) * rows.stride;
        const float y = ys[t];
        const float conv = w0 * h0 + w1 * h1 + w2 * h2 + w3 * y;
        h0 = h1; h1 = h2; h2 = y;
        if (prefix && t + 3u < Tokens) prefix.record(post.history / 3u + col, t, y);
        if (t + 1u == prefix.keep) { h[0] = h0; h[1] = h1; h[2] = h2; }
        arena[int64_t(post.out) + delta + col] =
            moe_post_output(arena[int64_t(post.residual) + delta + col], y, conv);
    }
    if (!prefix.keep) { h[0] = h0; h[1] = h1; h[2] = h2; }
}

// Fused multi-token MoE reduce + chronological 4-tap post-conv + verifier prefix journal.
// Replaces k_routed_reduce + k_moe_post_chunk_prefix on verify rows without MoE hooks.
// Grid: (E / 32, 1, 1), block: 32.
extern "C" __global__ __launch_bounds__(32) void k_routed_reduce_post_prefix(
    const float *__restrict__ scales, const float *__restrict__ down,
    float *__restrict__ arena, uint32_t *__restrict__ failed, Rows rows,
    const uint8_t *__restrict__ pb, float *__restrict__ cs, PostOffsets post,
    uint32_t tokens, uint32_t prefix_lo, uint32_t prefix_hi, uint32_t prefix_keep) {
    const VerifierPrefix prefix{prefix_lo, prefix_hi, prefix_keep};
    switch (tokens) {
        case 2: routed_reduce_post_prefix_static<2>(scales, down, arena, failed, rows, pb, cs, post, prefix); return;
        case 3: routed_reduce_post_prefix_static<3>(scales, down, arena, failed, rows, pb, cs, post, prefix); return;
        case 4: routed_reduce_post_prefix_static<4>(scales, down, arena, failed, rows, pb, cs, post, prefix); return;
        default: break;
    }
    const uint32_t col = blockIdx.x * 32u + threadIdx.x;
    float *h = cs + post.history + 3u * col;
    const float *w = reinterpret_cast<const float *>(pb + post.convw) + 4u * col;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    for (uint32_t token = 0; token < tokens; ++token) {
        const int64_t delta = int64_t(token) * rows.stride;
        const float y = routed_sum(scales, down + token * slots * width + col,
                                   arena + int64_t(rows.routes) + delta, failed);
        const float conv = w0 * h0 + w1 * h1 + w2 * h2 + w3 * y;
        h0 = h1; h1 = h2; h2 = y;
        if (prefix && token + 3u < tokens) prefix.record(post.history / 3u + col, token, y);
        if (token + 1u == prefix.keep) { h[0] = h0; h[1] = h1; h[2] = h2; }
        arena[int64_t(post.out) + delta + col] =
            moe_post_output(arena[int64_t(post.residual) + delta + col], y, conv);
    }
    if (!prefix.keep) { h[0] = h0; h[1] = h1; h[2] = h2; }
}
