#pragma once

namespace {
constexpr uint TileHalf = 8, LaneGroup = 4;
static_assert(QTile == 16 && KTile == Waves * 16 && HD == Waves * 32);

struct TensorLds {
    F16x8 q[QTile][HD / Fragment];
    float relative[QTile][NREL];
    float diagonal[QTile];
    float maxima[Waves][QTile];
    float sums[Waves][QTile];
    float diagonal_prob[QTile];
    uint32_t prob[QTile][KTile / 2];
    uint32_t value[HD][KTile / 2 + 1]; // Pad feature stride for the transpose.
};

__device__ __forceinline__ uint32_t pair_bits(const ink_f16 *x) {
    uint32_t bits;
    // Q rows and FP16 history rows are aligned; every offset selects an even lane.
    ink_memcpy(&bits, __builtin_assume_aligned(x, sizeof(bits)), sizeof(bits));
    return bits;
}

__device__ __forceinline__ uint32_t pack_pair(half2 x) {
    uint32_t bits;
    ink_memcpy(&bits, &x, sizeof(bits));
    return bits;
}

__device__ __forceinline__ uint32_t key_pair(const half *row, uint d) {
#ifdef INK_KV8
    const auto *p = ink_kv8::row(row);
    const float scale = ink_kv8::scale(ink_kv8::stored_code(p));
    return pack_pair(__floats2half2_rn(p[d] * scale, p[d + 1] * scale));
#else
    return pair_bits(row + d);
#endif
}

// One lane owns two query rows (g,g+8) and two contiguous columns per N8.
// P is the left operand for PV, so the query row ownership never changes.
struct NativeTile {
    float c[2][2][2]{}; // N8, row half, adjacent column

    __device__ __forceinline__ void add(
        uint n, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
    ) {
        auto &x = c[n];
        ink_cuda_mma::mma_f16_m16n8k16(a0, a1, a2, a3, b0, b1, x[0][0], x[0][1], x[1][0], x[1][1]);
    }
};

__device__ __forceinline__ void stage_values(
    const F16x8 &lo, const F16x8 &hi, uint feature, uint pair, TensorLds &lds
) {
#pragma unroll
    for (uint i = 0; i < Fragment; ++i) {
        lds.value[feature + i][pair] = pack_pair(__halves2half2(lo[i], hi[i]));
    }
}
} // namespace

template<bool Sliding>
__device__ __forceinline__ void tensor_attention(
    const FullAttentionArgs &chunk, uint stage_off, const uchar *PB, float *A, half *KV
) {
    const auto &a = chunk.attn;
    const uint start = blockIdx.x * QTile, head = blockIdx.y;
    const uint warp = threadIdx.x / Wave, lane = threadIdx.x % Wave;
    const uint g = lane / LaneGroup, t = lane % LaneGroup, col = 2 * t;
    const uint valid = min(QTile, chunk.tokens - start), end = a.pos + start + valid;
    const uint cache_head = head / 3, tile_pos = a.pos + start;
    const uint first = Sliding ? tile_pos + 1 - min(tile_pos + 1, uint(EXT)) : 0;
    const auto *bias = reinterpret_cast<const float *>(PB + a.relbias_w);
    const TensorHistory<Sliding> history{
        KV + a.k_base + cache_head * a.gstr, KV + a.v_base + cache_head * a.gstr,
        {chunk.arena(A, 0) + stage_off, a.pos, chunk.arena_stride}, cache_head, a.istr,
    };
    __shared__ TensorLds lds;
    pack_queries(chunk, PB, A, head, start, valid, warp, lane, lds);
    __syncthreads();

    const ink_f16 *q0 = reinterpret_cast<const ink_f16 *>(lds.q[g]);
    const ink_f16 *q1 = reinterpret_cast<const ink_f16 *>(lds.q[g + TileHalf]);
    uint32_t q[HD / 16][4];
#pragma unroll
    for (uint d = 0; d < HD / 16; ++d) {
        const uint at = d * 16 + col;
        q[d][0] = pair_bits(q0 + at);
        q[d][1] = pair_bits(q1 + at);
        q[d][2] = pair_bits(q0 + at + TileHalf);
        q[d][3] = pair_bits(q1 + at + TileHalf);
    }

    const uint qrow[2]{g, g + TileHalf};
    const uint pos[2]{tile_pos + qrow[0], tile_pos + qrow[1]};
    const bool active[2]{qrow[0] < valid, qrow[1] < valid};
    const float *query[2]{chunk.arena(A, start + min(qrow[0], valid - 1)),
                          chunk.arena(A, start + min(qrow[1], valid - 1))};
    const float sink[2]{query[0][a.sink_off + head], query[1][a.sink_off + head]};
    NativeTile out0, out1;
    // Seed the online softmax with the zero-logit sink.
    float peak[2]{0.0f, 0.0f}, mass[2]{1.0f, 1.0f};
    for (uint kb = first; kb < end; kb += KTile) {
        const uint key_base = kb + warp * 16;
        NativeTile score;
#pragma unroll
        for (uint n = 0; n < 2; ++n) {
            const uint key = key_base + g + n * TileHalf;
            const auto *row = key < end ? history.template row<false>(key) : nullptr;
#pragma unroll
            for (uint d = 0; d < HD / 16; ++d) {
                const uint at = d * 16 + col;
                const uint32_t lo = row ? key_pair(row, at) : 0;
                const uint32_t hi = row ? key_pair(row, at + TileHalf) : 0;
                score.add(n, q[d][0], q[d][1], q[d][2], q[d][3], lo, hi);
            }
        }

#pragma unroll
        for (uint r = 0; r < 2; ++r) {
            float high = -INFINITY;
#pragma unroll
            for (uint n = 0; n < 2; ++n) {
#pragma unroll
                for (uint p = 0; p < 2; ++p) {
                    const uint key = key_base + n * TileHalf + col + p;
                    float &s = score.c[n][r][p];
                    if (active[r] && key <= pos[r] && (!Sliding || pos[r] - key < EXT)) {
                        const float dot = key == pos[r] ? lds.diagonal[qrow[r]] : s;
                        s = dot + relative(lds.relative[qrow[r]], bias, pos[r] - key) - sink[r];
                    } else s = -INFINITY;
                    high = max(high, s);
                }
            }
            high = max(high, ink_subwarp_xor<LaneGroup>(high, 1));
            high = max(high, ink_subwarp_xor<LaneGroup>(high, 2));
            if (t == 0) lds.maxima[warp][qrow[r]] = high;
        }

        // PV's B operand needs adjacent keys for one feature; stage that transpose once.
        constexpr uint Blocks = HD / Fragment;
        for (uint i = threadIdx.x; i < KTile / 2 * Blocks; i += Waves * Wave) {
            const uint pair = i / Blocks, fragment = i % Blocks, key = kb + 2 * pair;
            F16x8 lo{}, hi{};
            if (key < end) lo = history8(history.template row<true>(key), fragment);
            if (key + 1 < end) hi = history8(history.template row<true>(key + 1), fragment);
            stage_values(lo, hi, fragment * Fragment, pair, lds);
        }
        __syncthreads();

        float rescale[2];
#pragma unroll
        for (uint r = 0; r < 2; ++r) {
            float high = peak[r];
#pragma unroll
            for (uint w = 0; w < Waves; ++w) high = max(high, lds.maxima[w][qrow[r]]);
            rescale[r] = expf(peak[r] - high);
            peak[r] = high;
            float sum = 0.0f;
#pragma unroll
            for (uint n = 0; n < 2; ++n) {
                float prob[2];
#pragma unroll
                for (uint p = 0; p < 2; ++p) {
                    const uint key = key_base + n * TileHalf + col + p;
                    const float w = expf(score.c[n][r][p] - high);
                    sum += w;
                    if (active[r] && key == pos[r]) {
                        lds.diagonal_prob[qrow[r]] = w * PScale;
                        prob[p] = 0.0f;
                    } else prob[p] = w * PScale;
                }
                lds.prob[qrow[r]][warp * 8 + n * 4 + t] = pack_pair(__floats2half2_rn(prob[0], prob[1]));
            }
            sum += ink_subwarp_xor<LaneGroup>(sum, 1);
            sum += ink_subwarp_xor<LaneGroup>(sum, 2);
            if (t == 0) lds.sums[warp][qrow[r]] = sum;
        }
        __syncthreads();

#pragma unroll
        for (uint r = 0; r < 2; ++r) {
            float sum = 0.0f;
#pragma unroll
            for (uint w = 0; w < Waves; ++w) sum += lds.sums[w][qrow[r]];
            mass[r] = mass[r] * rescale[r] + sum;
#pragma unroll
            for (uint n = 0; n < 2; ++n) {
#pragma unroll
                for (uint p = 0; p < 2; ++p) {
                    out0.c[n][r][p] *= rescale[r];
                    out1.c[n][r][p] *= rescale[r];
                }
            }
        }
#pragma unroll
        for (uint k = 0; k < KTile / 16; ++k) {
            const uint at = k * 8 + t;
            const uint32_t a0 = lds.prob[qrow[0]][at], a1 = lds.prob[qrow[1]][at];
            const uint32_t a2 = lds.prob[qrow[0]][at + 4], a3 = lds.prob[qrow[1]][at + 4];
#pragma unroll
            for (uint n = 0; n < 2; ++n) {
                const uint d = warp * 32 + n * TileHalf + g;
                out0.add(n, a0, a1, a2, a3, lds.value[d][at], lds.value[d][at + 4]);
                out1.add(n, a0, a1, a2, a3, lds.value[d + 16][at], lds.value[d + 16][at + 4]);
            }
        }
#pragma unroll
        for (uint r = 0; r < 2; ++r) {
            if (active[r] && pos[r] >= kb && pos[r] < kb + KTile) {
                const float own = lds.diagonal_prob[qrow[r]];
                const float *v = query[r] + a.v_off + cache_head * HD;
#pragma unroll
                for (uint n = 0; n < 2; ++n) {
#pragma unroll
                    for (uint p = 0; p < 2; ++p) {
                        const uint d = warp * 32 + n * TileHalf + col + p;
                        out0.c[n][r][p] += own * v[d];
                        out1.c[n][r][p] += own * v[d + 16];
                    }
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (uint r = 0; r < 2; ++r) {
        if (active[r]) {
            float *out = chunk.arena(A, start + qrow[r]) + a.out_off + head * HD;
            const float *gate = query[r] + a.gate_off + head * HD;
#pragma unroll
            for (uint n = 0; n < 2; ++n) {
#pragma unroll
                for (uint p = 0; p < 2; ++p) {
                    const uint d = warp * 32 + n * TileHalf + col + p;
                    out[d] = (out0.c[n][r][p] / (mass[r] * PScale)) * sigm(gate[d]);
                    out[d + 16] = (out1.c[n][r][p] / (mass[r] * PScale)) * sigm(gate[d + 16]);
                }
            }
        }
    }
}

#if defined(INK_SWA_TENSOR) && !defined(INK_KV8)
namespace {
__device__ __forceinline__ float flash_ex2_approx(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ uint32_t flash_cvt_smem_ptr(const void *ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void flash_ldmatrix_x4(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, uint32_t addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void flash_ldmatrix_x4_trans(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, uint32_t addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void flash_mma_m16n8k8_f32(
    uint32_t a0, uint32_t a1, uint32_t b0,
    float &d0, float &d1, float &d2, float &d3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(b0), "f"(d0), "f"(d1), "f"(d2), "f"(d3));
}

__device__ __forceinline__ float flash_subwarp4_max(float v) {
    const uint32_t mask = 0xfu << ((threadIdx.x & 31u) & ~3u);
    v = fmaxf(v, __shfl_xor_sync(mask, v, 1, 4));
    v = fmaxf(v, __shfl_xor_sync(mask, v, 2, 4));
    return v;
}

__device__ __forceinline__ float flash_subwarp4_sum(float v) {
    const uint32_t mask = 0xfu << ((threadIdx.x & 31u) & ~3u);
    v += __shfl_xor_sync(mask, v, 1, 4);
    v += __shfl_xor_sync(mask, v, 2, 4);
    return v;
}

__device__ __forceinline__ uint32_t flash_kv_swiz(uint32_t row, uint32_t chunk16) {
    return chunk16 ^ (row & 7u);
}
} // namespace

// Register-fused sm_75 PTX-MMA sliding-window attention (f32_smem_4w_bn64_pipeV):
// 4 warps (BM=64 Q rows, 3:1 GQA-packed per KV head), BN=64 keys per step,
// padded FP32 SMEM rel-bias + FP32 PV accumulation, software-pipelined V prefetch.
__device__ __forceinline__ void swa_flash_f32_smem_pipev(
    const SlidingAttentionArgs &args, const uchar *PB, float *A, const half *KV
) {
    constexpr uint32_t WARPS = 4u;
    constexpr uint32_t BM = WARPS * 16u;       // 64
    constexpr uint32_t BN = 64u;
    constexpr uint32_t NT = BN / 8u;           // 8
    constexpr uint32_t GQA = NH / NKV;         // 3
    constexpr uint32_t CHUNKS_D = HD / 8u;     // 16 uint4 chunks per 128-half row
    constexpr uint32_t MAX_REL_ROWS = (BM / GQA) + BN + 2u; // 87
    constexpr uint32_t REL_Q_STRIDE = 20u;
    constexpr uint32_t BIAS_F32_STRIDE = 20u;
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    constexpr float kLog2E = 1.44269504088896340736f;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2; // 0..7
    const uint32_t t = lane & 3u; // 0..3

    const uint32_t q_base = blockIdx.x * BM;
    const uint32_t kv_head = blockIdx.y;
    const uint32_t total_q = args.chunk.tokens * GQA;
    if (q_base >= total_q) return;

    const AttnArgs &a = args.chunk.attn;
    const uint32_t tile_qtok_min = q_base / GQA;
    const uint32_t tile_qtok_max = min(args.chunk.tokens - 1u, (q_base + BM - 1u) / GQA);
    const uint32_t tile_pos_min = a.pos + tile_qtok_min;
    const uint32_t tile_pos_max = a.pos + tile_qtok_max;
    const uint32_t tile_k_begin = tile_pos_min + 1u - min(tile_pos_min + 1u, uint32_t(EXT));
    const uint32_t tile_k_end = tile_pos_max + 1u;

    struct FlashSmem {
        __align__(16) half kv[BN][HD];
        __align__(16) float rel_q[BM][REL_Q_STRIDE];
        __align__(16) float bias_f32[MAX_REL_ROWS][BIAS_F32_STRIDE];
    };
    __shared__ FlashSmem smem;

    const uint32_t qrow[2]{warp * 16u + g, warp * 16u + g + 8u};
    const uint32_t row_idx[2]{q_base + qrow[0], q_base + qrow[1]};
    const bool valid[2]{row_idx[0] < total_q, row_idx[1] < total_q};
    const uint32_t q_tok[2]{valid[0] ? (row_idx[0] / GQA) : 0u, valid[1] ? (row_idx[1] / GQA) : 0u};
    const uint32_t q_head[2]{
        valid[0] ? (kv_head * GQA + (row_idx[0] - q_tok[0] * GQA)) : (kv_head * GQA),
        valid[1] ? (kv_head * GQA + (row_idx[1] - q_tok[1] * GQA)) : (kv_head * GQA)
    };
    const uint32_t q_pos[2]{a.pos + q_tok[0], a.pos + q_tok[1]};
    const float *query[2]{args.chunk.arena(A, q_tok[0]), args.chunk.arena(A, q_tok[1])};

    uint32_t q_reg[16][2];
    float diag_dot[2]{0.0f, 0.0f};
    float peak[2]{0.0f, 0.0f};
    float mass[2]{1.0f, 1.0f};

    const float *qclip_base = reinterpret_cast<const float *>(PB + a.qclip_w);
    const float *rclip_base = reinterpret_cast<const float *>(PB + a.relclip_w);
    const float *bias_global = reinterpret_cast<const float *>(PB + a.relbias_w);

#pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (valid[r]) {
            const float *qp = query[r] + a.q_off + q_head[r] * HD;
            const float *qcp = qclip_base + q_head[r] * HD;
            const float *kp = query[r] + a.k_off + kv_head * HD;

            float qv[32];
            float norm2 = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const uint32_t d = ks * 8u + t * 2u;
                const float2 q2 = *reinterpret_cast<const float2 *>(qp + d);
                const float2 c2 = *reinterpret_cast<const float2 *>(qcp + d);
                const float v0 = q2.x * c2.x;
                const float v1 = q2.y * c2.y;
                qv[ks * 2 + 0] = v0;
                qv[ks * 2 + 1] = v1;
                norm2 += v0 * v0 + v1 * v1;
            }
            norm2 = flash_subwarp4_sum(norm2);
            const float q_scale = clamp(QK_CLIP / (sqrtf(norm2) + 1e-6f), 0.0f, 1.0f) * kInvSqrt128;
            float ddot = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const uint32_t d = ks * 8u + t * 2u;
                const float2 k2 = *reinterpret_cast<const float2 *>(kp + d);
                const float s0 = qv[ks * 2 + 0] * q_scale;
                const float s1 = qv[ks * 2 + 1] * q_scale;
                ddot += s0 * k2.x + s1 * k2.y;
                q_reg[ks][r] = pack_pair(__floats2half2_rn(s0 * kLog2E, s1 * kLog2E));
            }
            diag_dot[r] = flash_subwarp4_sum(ddot) * kLog2E;

            const float sink = query[r][a.sink_off + q_head[r]];
            peak[r] = sink * kLog2E;

            const float *rp = query[r] + a.r_off + q_head[r] * NREL + t * 4u;
            const float *rcp = rclip_base + q_head[r] * NREL + t * 4u;
            const float4 rv = *reinterpret_cast<const float4 *>(rp);
            const float4 rc = *reinterpret_cast<const float4 *>(rcp);
            const float4 rprod = make_float4(rv.x * rc.x, rv.y * rc.y, rv.z * rc.z, rv.w * rc.w);
            float rn2 = rprod.x * rprod.x + rprod.y * rprod.y + rprod.z * rprod.z + rprod.w * rprod.w;
            rn2 = flash_subwarp4_sum(rn2);
            const float rfac = clamp(REL_CLIP / (sqrtf(rn2) + 1e-6f), 0.0f, 1.0f) * kLog2E;
            *reinterpret_cast<float4 *>(smem.rel_q[qrow[r]] + t * 4u) = make_float4(
                rprod.x * rfac, rprod.y * rfac, rprod.z * rfac, rprod.w * rfac);
        } else {
#pragma unroll
            for (int ks = 0; ks < 16; ++ks) q_reg[ks][r] = 0u;
            *reinterpret_cast<float4 *>(smem.rel_q[qrow[r]] + t * 4u) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }

    float out_f32[16][2][2];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        out_f32[dt][0][0] = 0.0f; out_f32[dt][0][1] = 0.0f;
        out_f32[dt][1][0] = 0.0f; out_f32[dt][1][1] = 0.0f;
    }

    const half *k_ring = KV + a.k_base + kv_head * a.gstr;
    const half *v_ring = KV + a.v_base + kv_head * a.gstr;
    const float *stage0 = args.chunk.arena(A, 0) + args.kv_stage_off;
    constexpr uint32_t ring_cap_mask = uint32_t(EXT) - 1u;

    __syncthreads();

    for (uint32_t kb = tile_k_begin; kb < tile_k_end; kb += BN) {
        constexpr uint32_t TOTAL_CHUNKS = BN * CHUNKS_D;
        for (uint32_t idx = tid; idx < TOTAL_CHUNKS; idx += WARPS * 32u) {
            const uint32_t kr = idx / CHUNKS_D;
            const uint32_t kc = idx % CHUNKS_D;
            const uint32_t key = kb + kr;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (key < tile_k_end) {
                const half *src = (key < a.pos)
                    ? (k_ring + (key & ring_cap_mask) * a.istr)
                    : (reinterpret_cast<const half *>(stage0 - size_t(key - a.pos) * args.chunk.arena_stride)
                       + kv_head * a.istr);
                val = *reinterpret_cast<const uint4 *>(src + kc * 8u);
            }
            *reinterpret_cast<uint4 *>(smem.kv[kr] + flash_kv_swiz(kr, kc) * 8u) = val;
        }

        const uint32_t rel_base_dist = (tile_pos_min > kb + BN - 1u) ? (tile_pos_min - (kb + BN - 1u)) : 0u;
        const uint32_t max_dist = min(uint32_t(EXT) - 1u, tile_pos_max - kb);
        if (max_dist >= rel_base_dist) {
            const uint32_t rel_rows = max_dist - rel_base_dist + 1u;
            const uint32_t total_f4 = rel_rows * 4u;
            for (uint32_t idx = tid; idx < total_f4; idx += WARPS * 32u) {
                const uint32_t dr = idx >> 2;
                const uint32_t dc = (idx & 3u) * 4u;
                const float4 bf = __ldg(reinterpret_cast<const float4 *>(
                    bias_global + (rel_base_dist + dr) * NREL + dc));
                *reinterpret_cast<float4 *>(smem.bias_f32[dr] + dc) = bf;
            }
        }
        __syncthreads();

        constexpr uint32_t V_PER_THR = (TOTAL_CHUNKS + WARPS * 32u - 1u) / (WARPS * 32u);
        uint4 v_pref[V_PER_THR];
#pragma unroll
        for (uint32_t p = 0; p < V_PER_THR; ++p) {
            const uint32_t idx = tid + p * (WARPS * 32u);
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (idx < TOTAL_CHUNKS) {
                const uint32_t vr = idx / CHUNKS_D;
                const uint32_t vc = idx % CHUNKS_D;
                const uint32_t key = kb + vr;
                if (key < tile_k_end) {
                    const half *src = (key < a.pos)
                        ? (v_ring + (key & ring_cap_mask) * a.istr)
                        : (reinterpret_cast<const half *>(stage0 - size_t(key - a.pos) * args.chunk.arena_stride)
                           + (NKV + kv_head) * a.istr);
                    val = *reinterpret_cast<const uint4 *>(src + vc * 8u);
                }
            }
            v_pref[p] = val;
        }

        float S[NT][2][2];
#pragma unroll
        for (uint32_t nt = 0; nt < NT; ++nt) {
            S[nt][0][0] = 0.0f; S[nt][0][1] = 0.0f;
            S[nt][1][0] = 0.0f; S[nt][1][1] = 0.0f;
        }

#pragma unroll
        for (int dc = 0; dc < 8; ++dc) {
            const uint32_t c_idx = uint32_t(dc) * 2u + (lane >> 4);
#pragma unroll
            for (uint32_t nt2 = 0; nt2 < NT / 2; ++nt2) {
                const uint32_t k_row = nt2 * 16u + (lane & 15u);
                const uint32_t smem_addr = flash_cvt_smem_ptr(smem.kv[k_row] + flash_kv_swiz(k_row, c_idx) * 8u);
                uint32_t b00, b10, b01, b11;
                flash_ldmatrix_x4(b00, b10, b01, b11, smem_addr);
                flash_mma_m16n8k8_f32(q_reg[dc * 2 + 0][0], q_reg[dc * 2 + 0][1], b00,
                                      S[nt2 * 2 + 0][0][0], S[nt2 * 2 + 0][0][1],
                                      S[nt2 * 2 + 0][1][0], S[nt2 * 2 + 0][1][1]);
                flash_mma_m16n8k8_f32(q_reg[dc * 2 + 1][0], q_reg[dc * 2 + 1][1], b01,
                                      S[nt2 * 2 + 0][0][0], S[nt2 * 2 + 0][0][1],
                                      S[nt2 * 2 + 0][1][0], S[nt2 * 2 + 0][1][1]);
                flash_mma_m16n8k8_f32(q_reg[dc * 2 + 0][0], q_reg[dc * 2 + 0][1], b10,
                                      S[nt2 * 2 + 1][0][0], S[nt2 * 2 + 1][0][1],
                                      S[nt2 * 2 + 1][1][0], S[nt2 * 2 + 1][1][1]);
                flash_mma_m16n8k8_f32(q_reg[dc * 2 + 1][0], q_reg[dc * 2 + 1][1], b11,
                                      S[nt2 * 2 + 1][0][0], S[nt2 * 2 + 1][0][1],
                                      S[nt2 * 2 + 1][1][0], S[nt2 * 2 + 1][1][1]);
            }
        }

        const bool tile_interior = (kb + BN - 1u < tile_pos_min) && (tile_pos_max - kb < uint32_t(EXT));
        uint32_t p_reg[NT][2];
        float diag_w[2]{0.0f, 0.0f};
        bool has_diag[2]{false, false};

#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float4 *rqp = reinterpret_cast<const float4 *>(smem.rel_q[qrow[r]]);
            float4 rq0{}, rq1{}, rq2{}, rq3{};
            if (valid[r]) {
                rq0 = rqp[0]; rq1 = rqp[1]; rq2 = rqp[2]; rq3 = rqp[3];
            }

            auto eval_rel = [&](uint32_t dist) -> float {
                const float4 *bp = reinterpret_cast<const float4 *>(smem.bias_f32[dist - rel_base_dist]);
                float acc = 0.0f;
                const float4 b0 = bp[0];
                acc = fmaf(rq0.x, b0.x, fmaf(rq0.y, b0.y, fmaf(rq0.z, b0.z, fmaf(rq0.w, b0.w, acc))));
                const float4 b1 = bp[1];
                acc = fmaf(rq1.x, b1.x, fmaf(rq1.y, b1.y, fmaf(rq1.z, b1.z, fmaf(rq1.w, b1.w, acc))));
                const float4 b2 = bp[2];
                acc = fmaf(rq2.x, b2.x, fmaf(rq2.y, b2.y, fmaf(rq2.z, b2.z, fmaf(rq2.w, b2.w, acc))));
                const float4 b3 = bp[3];
                acc = fmaf(rq3.x, b3.x, fmaf(rq3.y, b3.y, fmaf(rq3.z, b3.z, fmaf(rq3.w, b3.w, acc))));
                asm volatile("" : "+f"(acc));
                return acc;
            };

            float row_max = peak[r];
            if (tile_interior && valid[r]) {
#pragma unroll
                for (uint32_t nt = 0; nt < NT; ++nt) {
#pragma unroll
                    for (uint32_t p = 0; p < 2; ++p) {
                        const uint32_t key = kb + nt * 8u + 2u * t + p;
                        const float s = S[nt][r][p] + eval_rel(q_pos[r] - key);
                        S[nt][r][p] = s;
                        row_max = fmaxf(row_max, s);
                    }
                }
            } else {
#pragma unroll
                for (uint32_t nt = 0; nt < NT; ++nt) {
#pragma unroll
                    for (uint32_t p = 0; p < 2; ++p) {
                        const uint32_t key = kb + nt * 8u + 2u * t + p;
                        if (valid[r] && key <= q_pos[r] && (q_pos[r] - key) < uint32_t(EXT)) {
                            const float rel = eval_rel(q_pos[r] - key);
                            const float dot = (key == q_pos[r]) ? diag_dot[r] : S[nt][r][p];
                            const float s = dot + rel;
                            S[nt][r][p] = s;
                            row_max = fmaxf(row_max, s);
                        } else {
                            S[nt][r][p] = -INFINITY;
                        }
                    }
                }
            }

            row_max = flash_subwarp4_max(row_max);
            const float rescale = flash_ex2_approx(peak[r] - row_max);
            peak[r] = row_max;
            mass[r] *= rescale;

#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                out_f32[dt][r][0] *= rescale;
                out_f32[dt][r][1] *= rescale;
            }

            float row_sum = 0.0f;
            float my_diag = 0.0f;
            if (tile_interior && valid[r]) {
#pragma unroll
                for (uint32_t nt = 0; nt < NT; ++nt) {
                    const float w0 = flash_ex2_approx(S[nt][r][0] - row_max);
                    const float w1 = flash_ex2_approx(S[nt][r][1] - row_max);
                    row_sum += w0 + w1;
                    p_reg[nt][r] = pack_pair(__floats2half2_rn(w0 * PScale, w1 * PScale));
                }
            } else {
#pragma unroll
                for (uint32_t nt = 0; nt < NT; ++nt) {
                    const uint32_t k0 = kb + nt * 8u + 2u * t;
                    const uint32_t k1 = k0 + 1u;
                    const float s0 = S[nt][r][0];
                    const float s1 = S[nt][r][1];
                    const float w0 = isfinite(s0) ? flash_ex2_approx(s0 - row_max) : 0.0f;
                    const float w1 = isfinite(s1) ? flash_ex2_approx(s1 - row_max) : 0.0f;
                    row_sum += w0 + w1;
                    float pv0 = w0 * PScale;
                    float pv1 = w1 * PScale;
                    if (valid[r] && k0 == q_pos[r]) { my_diag = pv0; pv0 = 0.0f; }
                    if (valid[r] && k1 == q_pos[r]) { my_diag = pv1; pv1 = 0.0f; }
                    p_reg[nt][r] = pack_pair(__floats2half2_rn(pv0, pv1));
                }
                has_diag[r] = valid[r] && (q_pos[r] >= kb) && (q_pos[r] < kb + BN);
                if (has_diag[r]) diag_w[r] = flash_subwarp4_sum(my_diag);
            }
            mass[r] += flash_subwarp4_sum(row_sum);
        }

        __syncthreads();
#pragma unroll
        for (uint32_t p = 0; p < V_PER_THR; ++p) {
            const uint32_t idx = tid + p * (WARPS * 32u);
            if (idx < TOTAL_CHUNKS) {
                const uint32_t vr = idx / CHUNKS_D;
                const uint32_t vc = idx % CHUNKS_D;
                *reinterpret_cast<uint4 *>(smem.kv[vr] + flash_kv_swiz(vr, vc) * 8u) = v_pref[p];
            }
        }
        __syncthreads();

#pragma unroll
        for (uint32_t kt = 0; kt < NT / 2; ++kt) {
            const uint32_t v_row = kt * 16u + (lane & 7u) + ((lane & 16u) >> 1);
            const uint32_t d_off = (lane >> 3) & 1u;
#pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                const uint32_t v_chunk = uint32_t(dc) * 2u + d_off;
                const uint32_t smem_addr = flash_cvt_smem_ptr(smem.kv[v_row] + flash_kv_swiz(v_row, v_chunk) * 8u);
                uint32_t b00, b01, b10, b11;
                flash_ldmatrix_x4_trans(b00, b01, b10, b11, smem_addr);
                flash_mma_m16n8k8_f32(p_reg[kt * 2 + 0][0], p_reg[kt * 2 + 0][1], b00,
                                      out_f32[dc * 2 + 0][0][0], out_f32[dc * 2 + 0][0][1],
                                      out_f32[dc * 2 + 0][1][0], out_f32[dc * 2 + 0][1][1]);
                flash_mma_m16n8k8_f32(p_reg[kt * 2 + 1][0], p_reg[kt * 2 + 1][1], b10,
                                      out_f32[dc * 2 + 0][0][0], out_f32[dc * 2 + 0][0][1],
                                      out_f32[dc * 2 + 0][1][0], out_f32[dc * 2 + 0][1][1]);
                flash_mma_m16n8k8_f32(p_reg[kt * 2 + 0][0], p_reg[kt * 2 + 0][1], b01,
                                      out_f32[dc * 2 + 1][0][0], out_f32[dc * 2 + 1][0][1],
                                      out_f32[dc * 2 + 1][1][0], out_f32[dc * 2 + 1][1][1]);
                flash_mma_m16n8k8_f32(p_reg[kt * 2 + 1][0], p_reg[kt * 2 + 1][1], b11,
                                      out_f32[dc * 2 + 1][0][0], out_f32[dc * 2 + 1][0][1],
                                      out_f32[dc * 2 + 1][1][0], out_f32[dc * 2 + 1][1][1]);
            }
        }

#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (has_diag[r]) {
                const float own = diag_w[r];
                const float *vp = query[r] + a.v_off + kv_head * HD;
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    const uint32_t d = uint32_t(dt) * 8u + t * 2u;
                    const float2 v2 = *reinterpret_cast<const float2 *>(vp + d);
                    out_f32[dt][r][0] += own * v2.x;
                    out_f32[dt][r][1] += own * v2.y;
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (valid[r]) {
            const float inv = 1.0f / (mass[r] * PScale);
            float *out = args.chunk.arena(A, q_tok[r]) + a.out_off + q_head[r] * HD;
            const float *gate = query[r] + a.gate_off + q_head[r] * HD;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const uint32_t d = uint32_t(dt) * 8u + t * 2u;
                const float2 g2 = *reinterpret_cast<const float2 *>(gate + d);
                const float2 res = make_float2(
                    (out_f32[dt][r][0] * inv) * sigm(g2.x),
                    (out_f32[dt][r][1] * inv) * sigm(g2.y));
                *reinterpret_cast<float2 *>(out + d) = res;
            }
        }
    }
}
#endif
