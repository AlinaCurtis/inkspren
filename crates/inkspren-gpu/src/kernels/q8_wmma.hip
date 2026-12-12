#include "decode_common.h"
#include "cuda_dense_fp16.h"
#include "cuda_routed_s8.h"

namespace {
__device__ __forceinline__ uint32_t read_u32_align2(const void *p) {
    const auto *h = reinterpret_cast<const uint16_t *>(p);
    return uint32_t(h[0]) | (uint32_t(h[1]) << 16);
}

template <uint I>
__device__ __forceinline__ Seg load_q8_wmma_seg(const ArgPack &pack) {
    Seg s;
    ink_memcpy(&s, pack.bytes + offsetof(MvArgs, seg) + I * sizeof(Seg), sizeof(Seg));
    return s;
}

__device__ __forceinline__ Seg load_q8_wmma_seg_idx(const ArgPack &pack, uint si) {
    switch (si) {
        case 0: return load_q8_wmma_seg<0>(pack);
        case 1: return load_q8_wmma_seg<1>(pack);
        case 2: return load_q8_wmma_seg<2>(pack);
        case 3: return load_q8_wmma_seg<3>(pack);
        case 4: return load_q8_wmma_seg<4>(pack);
        case 5: return load_q8_wmma_seg<5>(pack);
        case 6: return load_q8_wmma_seg<6>(pack);
        case 7: return load_q8_wmma_seg<7>(pack);
        case 8: return load_q8_wmma_seg<8>(pack);
        case 9: return load_q8_wmma_seg<9>(pack);
        case 10: return load_q8_wmma_seg<10>(pack);
        default: return load_q8_wmma_seg<11>(pack);
    }
}

__device__ __forceinline__ Seg select_q8_wmma_seg(
    const ArgPack &pack, uint tg, uint &tstride, uint &tokens
) {
    uint nseg;
    ink_memcpy(&nseg, pack.bytes + offsetof(MvArgs, nseg), sizeof(uint));
    ink_memcpy(&tstride, pack.bytes + offsetof(MvArgs, tstride), sizeof(uint));
    ink_memcpy(&tokens, pack.bytes + offsetof(MvQ8Args, tokens), sizeof(uint));
    uint si = 0;
    #pragma unroll
    for (uint i = 1; i < 12u; ++i) {
        if (i < nseg) {
            uint tg_start;
            ink_memcpy(&tg_start,
                       pack.bytes + offsetof(MvArgs, seg) + i * sizeof(Seg) + offsetof(Seg, tg_start),
                       sizeof(uint));
            if (tg >= tg_start) si = i;
        }
    }
    return load_q8_wmma_seg_idx(pack, si);
}

__device__ __forceinline__ uint32_t pack_q8_4(float4 v, float inv_d) {
#if defined(__CUDACC__)
    auto q = [&](float val) -> uint32_t {
        return uint32_t(uint8_t(int8_t(min(127, max(-127, __float2int_rn(val * inv_d))))));
    };
    return q(v.x) | (q(v.y) << 8u) | (q(v.z) << 16u) | (q(v.w) << 24u);
#else
    const uint32_t b0 = uint32_t(uint8_t(int8_t(rintf(v.x * inv_d))));
    const uint32_t b1 = uint32_t(uint8_t(int8_t(rintf(v.y * inv_d))));
    const uint32_t b2 = uint32_t(uint8_t(int8_t(rintf(v.z * inv_d))));
    const uint32_t b3 = uint32_t(uint8_t(int8_t(rintf(v.w * inv_d))));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#endif
}

union Q8WmmaShared {
    struct {
        // Pad inner dimension to 9 dwords so lane col=0..15 hits 16 distinct LDS banks.
        int32_t x_q[4][16][9];
        float x_d[4][16];
    } live;
    uint32_t staged[4][4][16][9]; // [kg 0..3][tile 0..3][tok 0..15][9 dwords] = 9216 B
};

#if defined(__CUDACC__) && !defined(INK_CUDA_DENSE_GFX12_LAYOUT)
template<uint NT>
__device__ __forceinline__ void project(
    const Seg &s, const uint stride, const uint row0, const uint token0, const uint lane,
    const uchar *base, float *A, Q8WmmaShared &sh
) {
    auto &x_q = sh.live.x_q;
    auto &x_d = sh.live.x_d;

    const uint tid = threadIdx.x;
    const ink_routed_s8::Layout L{lane};
    const uint group = L.row(0);
    const uint k_word = L.k_word();
    const uint b_col0 = L.b_column(0);
    const uint b_col1 = L.b_column(1);
    const uint q_tok = tid >> 2;  // 0..31
    const uint q_part = tid & 3u; // 0..3

    const auto *w0 = reinterpret_cast<const ink_quant::block_q8_0 *>(base + (row0 + group) * s.row_bytes);
    const auto *w1 = reinterpret_cast<const ink_quant::block_q8_0 *>(base + (row0 + group + 8u) * s.row_bytes);
    F32x8 c[NT]{};

    for (uint k = 0; k < s.K; k += 32u, ++w0, ++w1) {
        constexpr uint passes = (NT + 1u) / 2u;
        #pragma unroll
        for (uint p = 0; p < passes; ++p) {
            const uint tok_idx = p * 32u + q_tok;
            if (NT == 4u || NT == 2u || tok_idx < NT * 16u) {
                const float *xp = A + (token0 + tok_idx) * stride + s.in_off + k + q_part * 8u;
                const float4 v0 = *reinterpret_cast<const float4 *>(xp);
                const float4 v1 = *reinterpret_cast<const float4 *>(xp + 4u);
                float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
                amax = fmaxf(amax, ink_shfl_xor32(amax, 1));
                amax = fmaxf(amax, ink_shfl_xor32(amax, 2));
                const float d = amax * (1.0f / 127.0f);
                const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
                const uint ti = tok_idx >> 4;
                const uint tl = tok_idx & 15u;
                x_q[ti][tl][q_part * 2u] = int32_t(pack_q8_4(v0, inv_d));
                x_q[ti][tl][q_part * 2u + 1u] = int32_t(pack_q8_4(v1, inv_d));
                if (q_part == 0u) x_d[ti][tl] = d;
            }
        }
        __syncthreads();

        const ink_quant::block_q8_0 &blk0 = *w0;
        const ink_quant::block_q8_0 &blk1 = *w1;
        const uint32_t a0_lo = read_u32_align2(blk0.qs + k_word * 4u);
        const uint32_t a1_lo = read_u32_align2(blk1.qs + k_word * 4u);
        const uint32_t a0_hi = read_u32_align2(blk0.qs + 16u + k_word * 4u);
        const uint32_t a1_hi = read_u32_align2(blk1.qs + 16u + k_word * 4u);
        const float wd[2] = {__half2float(blk0.d), __half2float(blk1.d)};

        #pragma unroll
        for (uint t = 0; t < NT; ++t) {
            const uint32_t b0_lo = uint32_t(x_q[t][b_col0][k_word]);
            const uint32_t b1_lo = uint32_t(x_q[t][b_col1][k_word]);
            const uint32_t b0_hi = uint32_t(x_q[t][b_col0][4u + k_word]);
            const uint32_t b1_hi = uint32_t(x_q[t][b_col1][4u + k_word]);
            I32x8 dots{};
            ink_routed_s8::accumulate(a0_lo, a1_lo, b0_lo, b1_lo, dots);
            ink_routed_s8::accumulate(a0_hi, a1_hi, b0_hi, b1_hi, dots);
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                const float xd = x_d[t][L.c_column(i)];
                c[t][i] = fmaf(wd[L.c_row_half(i)] * xd, float(dots[i]), c[t][i]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint t = 0; t < NT; ++t) {
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            A[(token0 + t * 16u + L.c_column(i)) * stride + s.out_off + row0 + L.c_row(i)] = c[t][i];
        }
    }
}

template<uint NT>
__device__ __forceinline__ void project_prequant(
    const Seg &s, const uint stride, const uint row0, const uint token0, const uint lane,
    const uchar *base, float *A, Q8WmmaShared &sh
) {
    auto &staged = sh.staged;

    const uint tid = threadIdx.x;
    const ink_routed_s8::Layout L{lane};
    const uint group = L.row(0);
    const uint k_word = L.k_word();
    const uint b_col0 = L.b_column(0);
    const uint b_col1 = L.b_column(1);
    const uint load_tok = tid & 15u;
    const uint load_slot = tid >> 4; // 0..7
    const uint load_kg = load_slot & 3u;
    const uint load_t0 = load_slot >> 2; // 0..1
    const uint q_off = uint(s.in2_off);
    const uint nb = s.K >> 5;

    const auto *w0 = reinterpret_cast<const ink_quant::block_q8_0 *>(base + (row0 + group) * s.row_bytes);
    const auto *w1 = reinterpret_cast<const ink_quant::block_q8_0 *>(base + (row0 + group + 8u) * s.row_bytes);
    F32x8 c[NT]{};

    auto load_group = [&](uint tile_i, uint k_idx) {
        uint32_t *dst = staged[load_kg][tile_i][load_tok];
        if (k_idx < nb) {
            const uint32_t *src = reinterpret_cast<const uint32_t *>(
                A + (token0 + tile_i * 16u + load_tok) * stride + q_off + k_idx * 9u);
            #pragma unroll
            for (uint j = 0; j < 9u; ++j) dst[j] = src[j];
        }
    };

    for (uint k_base = 0; k_base < nb; k_base += 4u) {
        if constexpr (NT == 1u) {
            if (load_t0 == 0u) load_group(0u, k_base + load_kg);
        } else {
            load_group(load_t0, k_base + load_kg);
            if constexpr (NT == 4u) {
                load_group(load_t0 + 2u, k_base + load_kg);
            } else if constexpr (NT == 3u) {
                if (load_t0 == 0u) load_group(2u, k_base + load_kg);
            }
        }
        __syncthreads();

        const uint kg_end = min(4u, nb - k_base);
        #pragma unroll 1
        for (uint kg = 0; kg < kg_end; ++kg) {
            const ink_quant::block_q8_0 &blk0 = w0[k_base + kg];
            const ink_quant::block_q8_0 &blk1 = w1[k_base + kg];
            const uint32_t a0_lo = read_u32_align2(blk0.qs + k_word * 4u);
            const uint32_t a1_lo = read_u32_align2(blk1.qs + k_word * 4u);
            const uint32_t a0_hi = read_u32_align2(blk0.qs + 16u + k_word * 4u);
            const uint32_t a1_hi = read_u32_align2(blk1.qs + 16u + k_word * 4u);
            const float wd[2] = {__half2float(blk0.d), __half2float(blk1.d)};

            #pragma unroll
            for (uint t = 0; t < NT; ++t) {
                const uint32_t b0_lo = staged[kg][t][b_col0][k_word];
                const uint32_t b1_lo = staged[kg][t][b_col1][k_word];
                const uint32_t b0_hi = staged[kg][t][b_col0][4u + k_word];
                const uint32_t b1_hi = staged[kg][t][b_col1][4u + k_word];
                I32x8 dots{};
                ink_routed_s8::accumulate(a0_lo, a1_lo, b0_lo, b1_lo, dots);
                ink_routed_s8::accumulate(a0_hi, a1_hi, b0_hi, b1_hi, dots);
                #pragma unroll
                for (uint i = 0; i < 8u; ++i) {
                    const float xd = __uint_as_float(staged[kg][t][L.c_column(i)][8u]);
                    c[t][i] = fmaf(wd[L.c_row_half(i)] * xd, float(dots[i]), c[t][i]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint t = 0; t < NT; ++t) {
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            A[(token0 + t * 16u + L.c_column(i)) * stride + s.out_off + row0 + L.c_row(i)] = c[t][i];
        }
    }
}
#else
// LDS-tiled INT8 WMMA (wmma_i32_16x16x16_iu8) for Q8_0 dense prefill projections on RDNA4.
// Each 128-thread CTA (4 waves) computes 64 output rows x NT*16 tokens (NT in 1..4, up to 64
// tokens/CTA), reusing quantized int8 activations across all 4 waves via 2.5 KB bank-conflict-free
// LDS and reusing raw int8 Q8_0 weight bytes directly in INT8 WMMA with zero weight dequantization.

template <class Word>
__device__ __forceinline__ WmmaS8Frag load_q8_b(const Word *xt, uint32_t half_group, uint32_t plane) {
    const uint32_t base = half_group * 4u;
    return ink_wmma_s8_from_planes(
        [&](uint32_t pl) { return I32x2{int32_t(xt[base + pl * 2u]), int32_t(xt[base + pl * 2u + 1u])}; },
        plane);
}

template<uint NT>
__device__ __forceinline__ void project(
    const Seg &s, const uint stride, const uint row0, const uint token0, const uint lane,
    const uchar *base, float *A, Q8WmmaShared &sh
) {
    auto &x_q = sh.live.x_q;
    auto &x_d = sh.live.x_d;

    const uint tid = threadIdx.x;
    const uint col = lane & 15u, plane = lane >> 4;
    const uint q_tok = tid >> 2;     // 0..31 (4 threads quantize 1 token's 32 floats)
    const uint q_part = tid & 3u;    // 0..3  (each thread owns 8 contiguous floats)

    const auto *w = reinterpret_cast<const ink_quant::block_q8_0 *>(base + (row0 + col) * s.row_bytes);
    F32x8 c[NT]{};

    for (uint k = 0; k < s.K; k += 32u, ++w) {
        // 1. Cooperatively load & quantize NT*16 tokens x 32 floats into LDS.
        constexpr uint passes = (NT + 1u) / 2u;
        #pragma unroll
        for (uint p = 0; p < passes; ++p) {
            const uint tok_idx = p * 32u + q_tok;
            if (NT == 4u || NT == 2u || tok_idx < NT * 16u) {
                const float *xp = A + (token0 + tok_idx) * stride + s.in_off + k + q_part * 8u;
                const float4 v0 = *reinterpret_cast<const float4 *>(xp);
                const float4 v1 = *reinterpret_cast<const float4 *>(xp + 4u);
                float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
                amax = fmaxf(amax, ink_shfl_xor32(amax, 1));
                amax = fmaxf(amax, ink_shfl_xor32(amax, 2));
                const float d = amax * (1.0f / 127.0f);
                const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
                const uint ti = tok_idx >> 4;
                const uint tl = tok_idx & 15u;
                x_q[ti][tl][q_part * 2u] = int32_t(pack_q8_4(v0, inv_d));
                x_q[ti][tl][q_part * 2u + 1u] = int32_t(pack_q8_4(v1, inv_d));
                if (q_part == 0u) x_d[ti][tl] = d;
            }
        }
        __syncthreads();

        // 2. Load raw Q8_0 int8 weights directly (zero dequant!) and run INT8 WMMA.
        I32x2 a0_raw, a1_raw;
        ink_memcpy(&a0_raw, w->qs + plane * 8u, sizeof(a0_raw));
        ink_memcpy(&a1_raw, w->qs + 16u + plane * 8u, sizeof(a1_raw));
        const WmmaS8Frag a0 = ink_wmma_prep_s8(a0_raw);
        const WmmaS8Frag a1 = ink_wmma_prep_s8(a1_raw);
        const float my_dw = __half2float(w->d);
        float dw[8];
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            dw[i] = ink_shfl32(my_dw, int(ink_wmma_row(plane, i)));
        }

        #pragma unroll
        for (uint t = 0; t < NT; ++t) {
            const int32_t *xt = x_q[t][col];
            const WmmaS8Frag b0 = load_q8_b(xt, 0u, plane);
            const WmmaS8Frag b1 = load_q8_b(xt, 1u, plane);
            const I32x8 dots = ink_wmma_s8_native(
                a1, b1, ink_wmma_s8_native(a0, b0, I32x8{}));
            const float xd = x_d[t][col];
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                c[t][i] = fmaf(float(dots[i]) * dw[i], xd, c[t][i]);
            }
        }
        __syncthreads();
    }

    // Operand A is one Q8_0 weight row per lane pair; B is one physical token.
    // C holds eight contiguous output channels for that same token.
    #pragma unroll
    for (uint t = 0; t < NT; ++t) {
        c[t] = ink_wmma_finish(c[t]);
        float *y = A + (token0 + t * 16u + col) * stride + s.out_off + row0 + plane * 8u;
        ink_memcpy(y, &c[t], sizeof(c[t]));
    }
}

// Fast pre-quantized Q8Group path (s.in2_off >= 0): activations were quantized ONCE per
// unique input into ar.act (9 words = 36 bytes per 32-element group, 4x smaller than f32
// and 100% MALL-resident). Stages 4 K-groups x NT tiles in 9.2 KB bank-conflict-free LDS.
template<uint NT>
__device__ __forceinline__ void project_prequant(
    const Seg &s, const uint stride, const uint row0, const uint token0, const uint lane,
    const uchar *base, float *A, Q8WmmaShared &sh
) {
    auto &staged = sh.staged;

    const uint tid = threadIdx.x;
    const uint col = lane & 15u, plane = lane >> 4;
    const uint load_tok = tid & 15u;
    const uint load_slot = tid >> 4; // 0..7
    const uint load_kg = load_slot & 3u;
    const uint load_t0 = load_slot >> 2; // 0..1
    const uint q_off = uint(s.in2_off);
    const uint nb = s.K >> 5;

    const auto *w = reinterpret_cast<const ink_quant::block_q8_0 *>(base + (row0 + col) * s.row_bytes);
    F32x8 c[NT]{};

    auto load_group = [&](uint tile_i, uint k_idx) {
        uint32_t *dst = staged[load_kg][tile_i][load_tok];
        if (k_idx < nb) {
            const uint32_t *src = reinterpret_cast<const uint32_t *>(
                A + (token0 + tile_i * 16u + load_tok) * stride + q_off + k_idx * 9u);
            #pragma unroll
            for (uint j = 0; j < 9u; ++j) dst[j] = src[j];
        }
    };

    for (uint k_base = 0; k_base < nb; k_base += 4u) {
        if constexpr (NT == 1u) {
            if (load_t0 == 0u) load_group(0u, k_base + load_kg);
        } else {
            load_group(load_t0, k_base + load_kg);
            if constexpr (NT == 4u) {
                load_group(load_t0 + 2u, k_base + load_kg);
            } else if constexpr (NT == 3u) {
                if (load_t0 == 0u) load_group(2u, k_base + load_kg);
            }
        }
        __syncthreads();

        const uint kg_end = min(4u, nb - k_base);
        #pragma unroll 1
        for (uint kg = 0; kg < kg_end; ++kg) {
            const auto &blk = w[k_base + kg];
            I32x2 a0_raw, a1_raw;
            ink_memcpy(&a0_raw, blk.qs + plane * 8u, sizeof(a0_raw));
            ink_memcpy(&a1_raw, blk.qs + 16u + plane * 8u, sizeof(a1_raw));
            const WmmaS8Frag a0 = ink_wmma_prep_s8(a0_raw);
            const WmmaS8Frag a1 = ink_wmma_prep_s8(a1_raw);
            const float my_dw = __half2float(blk.d);
            float dw[8];
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) dw[i] = ink_shfl32(my_dw, int(ink_wmma_row(plane, i)));

            #pragma unroll
            for (uint t = 0; t < NT; ++t) {
                const uint32_t *xt = staged[kg][t][col];
                const WmmaS8Frag b0 = load_q8_b(xt, 0u, plane);
                const WmmaS8Frag b1 = load_q8_b(xt, 1u, plane);
                const I32x8 dots = ink_wmma_s8_native(
                    a1, b1, ink_wmma_s8_native(a0, b0, I32x8{}));
                const float xd = __uint_as_float(xt[8u]);
                #pragma unroll
                for (uint i = 0; i < 8u; ++i) {
                    c[t][i] = fmaf(float(dots[i]) * dw[i], xd, c[t][i]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint t = 0; t < NT; ++t) {
        c[t] = ink_wmma_finish(c[t]);
        float *y = A + (token0 + t * 16u + col) * stride + s.out_off + row0 + plane * 8u;
        ink_memcpy(y, &c[t], sizeof(c[t]));
    }
}
#endif
} // namespace

INK_KERNEL(k_quant_x_q8) {
    (void)W; (void)PB; (void)KV; (void)CS; (void)toks;
    uint tstride, tokens;
    ink_memcpy(&tstride, packed_args.bytes + offsetof(MvArgs, tstride), sizeof(uint));
    ink_memcpy(&tokens, packed_args.bytes + offsetof(MvQ8Args, tokens), sizeof(uint));
    const Seg s = load_q8_wmma_seg_idx(packed_args, blockIdx.z);
    const uint tok = blockIdx.y;
    const uint g = blockIdx.x * 64u + (threadIdx.x >> 2);
    const uint part = threadIdx.x & 3u;
    if (tok >= tokens || g >= (s.K >> 5)) return;
    const float *xp = A + tok * tstride + s.in_off + g * 32u + part * 8u;
    const float4 v0 = *reinterpret_cast<const float4 *>(xp);
    const float4 v1 = *reinterpret_cast<const float4 *>(xp + 4u);
    float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    amax = fmaxf(amax, ink_shfl_xor32(amax, 1));
    amax = fmaxf(amax, ink_shfl_xor32(amax, 2));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
    uint32_t *dst = reinterpret_cast<uint32_t *>(A + tok * tstride + uint(s.in2_off) + g * 9u);
    const uint32_t w0 = pack_q8_4(v0, inv_d);
    const uint32_t w1 = pack_q8_4(v1, inv_d);
    dst[part * 2u] = w0;
    dst[part * 2u + 1u] = w1;
    if (part == 0u) A[tok * tstride + uint(s.in2_off) + g * 9u + 8u] = d;
}

INK_KERNEL(k_mv_q8_wmma) {
    (void)KV; (void)CS; (void)toks;
    uint tstride, tokens;
    const Seg s = select_q8_wmma_seg(packed_args, blockIdx.x, tstride, tokens);
    const uint row0 = (blockIdx.x - s.tg_start) * 64 + threadIdx.x / 32 * 16;
    const uchar *base = (s.weight_src == 1 ? PB : W) + ((ulong(s.w_hi) << 32) | s.w_lo);
    const uint lane = threadIdx.x % 32;
    __shared__ Q8WmmaShared sh;
    const uint token = blockIdx.y * 64u;
    const uint rem = tokens - token;
    if (s.in2_off >= 0) {
        if (rem >= 64u) project_prequant<4>(s, tstride, row0, token, lane, base, A, sh);
        else if (rem >= 48u) project_prequant<3>(s, tstride, row0, token, lane, base, A, sh);
        else if (rem >= 32u) project_prequant<2>(s, tstride, row0, token, lane, base, A, sh);
        else project_prequant<1>(s, tstride, row0, token, lane, base, A, sh);
        return;
    }
    if (rem >= 64u) project<4>(s, tstride, row0, token, lane, base, A, sh);
    else if (rem >= 48u) project<3>(s, tstride, row0, token, lane, base, A, sh);
    else if (rem >= 32u) project<2>(s, tstride, row0, token, lane, base, A, sh);
    else project<1>(s, tstride, row0, token, lane, base, A, sh);
}

#if defined(__CUDACC__) && !defined(INK_CUDA_DENSE_GFX12_LAYOUT)
// k_mv_q8_wmma with 16-token tiles (CUDA only, lever 4, DENSE_PREFILL.md, 2026-12-12; grid y =
// tokens / 16, a multiple of 16 here). For launches with few 64-row tiles (the loop controllers'
// down projections, 64-192 rows at K = 4608, and the 128-row router) 64-token tiles left most
// SMs idle: 8-60 CTAs. Each CTA runs the NT = 1 path k_mv_q8_wmma uses for its last tile, so
// every output gets the same arithmetic in the same order.
INK_KERNEL(k_mv_q8_wmma16) {
    (void)KV; (void)CS; (void)toks;
    uint tstride, tokens;
    const Seg s = select_q8_wmma_seg(packed_args, blockIdx.x, tstride, tokens);
    const uint row0 = (blockIdx.x - s.tg_start) * 64 + threadIdx.x / 32 * 16;
    const uchar *base = (s.weight_src == 1 ? PB : W) + ((ulong(s.w_hi) << 32) | s.w_lo);
    const uint lane = threadIdx.x % 32;
    __shared__ Q8WmmaShared sh;
    const uint token = blockIdx.y * 16u;
    if (s.in2_off >= 0) project_prequant<1>(s, tstride, row0, token, lane, base, A, sh);
    else project<1>(s, tstride, row0, token, lane, base, A, sh);
}

namespace {
// k_mv_q8_wmma's pre-quantized path with coalesced staging (CUDA only, 2026-12-05).
// project_prequant reads each weight fragment as two u16 loads from 8 rows and each activation
// word from 16-32 token records, so a 32-byte L1 sector carried ~4.5 useful bytes and warps
// waited on the load queue (L1 at 94 % of peak, tensor pipe at 10 %). Here each 4-block K step
// copies a row's 136-byte weight segment as 17 uint2 and a token's 36-word activation record as
// 9 uint4 into shared memory, while the previous step computes from it. Fragments come from
// shared memory: an even block's quants start 2 bytes past a word boundary (34-byte blocks) and
// are realigned with one byte_perm. Same tiles, lane layout and accumulation order as
// project_prequant, so the output is bit-identical. Host conditions: K % 256 == 0, 64-row
// segments, an 8-byte-aligned weight offset, and a 4-word-aligned stride and activation slot.
constexpr uint Q8S_PITCH = 36u;            // words per staged row (34 used) or token (36)
constexpr uint Q8S_STAGE = 64u * Q8S_PITCH;

__device__ __forceinline__ float q8s_half_lo(uint32_t w) { return __half2float(__ushort_as_half(uint16_t(w & 0xFFFFu))); }
__device__ __forceinline__ float q8s_half_hi(uint32_t w) { return __half2float(__ushort_as_half(uint16_t(w >> 16))); }

// Exact for |x| < 2^22 (|dot| <= 32 * 128 * 127): the INT and FP32 pipes instead of I2F.
__device__ __forceinline__ float q8s_i2f(int x) { return __int_as_float(x + 0x4B400000) - 12582912.0f; }

template<uint NT>
__device__ __forceinline__ void project_prequant_staged(
    const Seg &s, const uint stride, const uint row0, const uint token0,
    const uchar *base, float *A, uint32_t *ws, uint32_t *xs
) {
    const uint tid = threadIdx.x, lane = tid % 32u, warp = tid / 32u;
    const ink_routed_s8::Layout L{lane};
    const uint group = L.row(0), kw = L.k_word();
    const uint ngroups = (s.K >> 5) / 4u;
    constexpr uint WITEMS = 64u * 17u, XITEMS = 16u * NT * 9u;
    constexpr uint WPER = (WITEMS + 127u) / 128u, XPER = (XITEMS + 127u) / 128u;
    uint2 wr[WPER];
    uint4 xr[XPER];
    const uchar *wbase = base + size_t(row0) * s.row_bytes;
    const uint32_t *xbase = reinterpret_cast<const uint32_t *>(A + size_t(token0) * stride + uint(s.in2_off));
    auto gload = [&](uint g) {
        #pragma unroll
        for (uint m = 0; m < WPER; ++m) {
            const uint i = tid + 128u * m;
            if (WITEMS % 128u == 0 || i < WITEMS)
                wr[m] = *reinterpret_cast<const uint2 *>(wbase + size_t(i / 17u) * s.row_bytes + g * 136u + (i % 17u) * 8u);
        }
        #pragma unroll
        for (uint m = 0; m < XPER; ++m) {
            const uint i = tid + 128u * m;
            if (XITEMS % 128u == 0 || i < XITEMS)
                xr[m] = *reinterpret_cast<const uint4 *>(xbase + size_t(i / 9u) * stride + g * 36u + (i % 9u) * 4u);
        }
    };
    auto sstore = [&]() {
        #pragma unroll
        for (uint m = 0; m < WPER; ++m) {
            const uint i = tid + 128u * m;
            if (WITEMS % 128u == 0 || i < WITEMS)
                *reinterpret_cast<uint2 *>(ws + (i / 17u) * Q8S_PITCH + (i % 17u) * 2u) = wr[m];
        }
        #pragma unroll
        for (uint m = 0; m < XPER; ++m) {
            const uint i = tid + 128u * m;
            if (XITEMS % 128u == 0 || i < XITEMS)
                *reinterpret_cast<uint4 *>(xs + (i / 9u) * Q8S_PITCH + (i % 9u) * 4u) = xr[m];
        }
    };
    F32x8 c[NT]{};
    gload(0);
    sstore();
    __syncthreads();
    const uint32_t *wa = ws + (warp * 16u + group) * Q8S_PITCH;
    const uint32_t *wb = wa + 8u * Q8S_PITCH;
    for (uint g = 0; g < ngroups; ++g) {
        const bool more = g + 1u < ngroups;
        if (more) gload(g + 1u);
        #pragma unroll
        for (uint kg = 0; kg < 4u; ++kg) {
            uint32_t a0_lo, a1_lo, a0_hi, a1_hi;
            float wd[2];
            if (kg % 2u == 0u) {
                // Block at byte 34 * kg = word b: d in the low half of word b, quants from byte 2.
                const uint b = kg / 2u * 17u;
                a0_lo = __byte_perm(wa[b + kw], wa[b + kw + 1u], 0x5432);
                a1_lo = __byte_perm(wb[b + kw], wb[b + kw + 1u], 0x5432);
                a0_hi = __byte_perm(wa[b + 4u + kw], wa[b + 5u + kw], 0x5432);
                a1_hi = __byte_perm(wb[b + 4u + kw], wb[b + 5u + kw], 0x5432);
                wd[0] = q8s_half_lo(wa[b]);
                wd[1] = q8s_half_lo(wb[b]);
            } else {
                // Block at byte 34 * kg = 2 mod 4: d in the high half of word b, quants word aligned.
                const uint b = kg == 1u ? 8u : 25u;
                a0_lo = wa[b + 1u + kw];
                a1_lo = wb[b + 1u + kw];
                a0_hi = wa[b + 5u + kw];
                a1_hi = wb[b + 5u + kw];
                wd[0] = q8s_half_hi(wa[b]);
                wd[1] = q8s_half_hi(wb[b]);
            }
            #pragma unroll
            for (uint t = 0; t < NT; ++t) {
                const uint32_t *s0 = xs + (t * 16u + L.b_column(0)) * Q8S_PITCH + 9u * kg;
                const uint32_t *s1 = xs + (t * 16u + L.b_column(1)) * Q8S_PITCH + 9u * kg;
                I32x8 dots{};
                ink_routed_s8::accumulate(a0_lo, a1_lo, s0[kw], s1[kw], dots);
                ink_routed_s8::accumulate(a0_hi, a1_hi, s0[4u + kw], s1[4u + kw], dots);
                #pragma unroll
                for (uint i = 0; i < 8u; ++i) {
                    const float xd = __uint_as_float(xs[(t * 16u + L.c_column(i)) * Q8S_PITCH + 9u * kg + 8u]);
                    const float dot = (i & 1u) ? q8s_i2f(dots[i]) : float(dots[i]);
                    c[t][i] = fmaf(wd[L.c_row_half(i)] * xd, dot, c[t][i]);
                }
            }
        }
        if (more) {
            __syncthreads();
            sstore();
            __syncthreads();
        }
    }
    const uint row = row0 + warp * 16u;
    #pragma unroll
    for (uint t = 0; t < NT; ++t) {
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            A[(token0 + t * 16u + L.c_column(i)) * stride + s.out_off + row + L.c_row(i)] = c[t][i];
        }
    }
}
} // namespace

// grid x = 64-row tiles over all segments, y = tokens / 64; the host checks the conditions above.
INK_KERNEL(k_mv_q8_wmma_staged) {
    (void)KV; (void)CS; (void)toks;
    uint tstride, tokens;
    const Seg s = select_q8_wmma_seg(packed_args, blockIdx.x, tstride, tokens);
    const uint row0 = (blockIdx.x - s.tg_start) * 64u;
    const uchar *base = (s.weight_src == 1 ? PB : W) + ((ulong(s.w_hi) << 32) | s.w_lo);
    __shared__ __align__(16) uint32_t ws[Q8S_STAGE];
    __shared__ __align__(16) uint32_t xs[Q8S_STAGE];
    const uint token = blockIdx.y * 64u;
    const uint rem = tokens - token;
    if (rem >= 64u) project_prequant_staged<4>(s, tstride, row0, token, base, A, ws, xs);
    else if (rem >= 48u) project_prequant_staged<3>(s, tstride, row0, token, base, A, ws, xs);
    else if (rem >= 32u) project_prequant_staged<2>(s, tstride, row0, token, base, A, ws, xs);
    else project_prequant_staged<1>(s, tstride, row0, token, base, A, ws, xs);
}
#endif
