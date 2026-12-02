#pragma once
#include "decode_common.h"

struct CtrlJob { uint u_off, m_off, d_off, out_off, gain_off, forget_off, res_out, ss_off; int norm_w; uint ctr; };
struct CtrlArgs { uint nC; uint tstride; uint pad1, pad2; CtrlJob job[4]; };

static_assert(sizeof(CtrlArgs) == 176);

__device__ __forceinline__ float ctrl_q8_dot8(const uchar *base, uint ch, uint p,
                                              const float (&g)[8]) {
    const auto *blk = reinterpret_cast<const ink_quant::block_q8_0 *>(
        base + size_t(ch) * 68u + (p >> 2) * 34u);
    const float d = __half2float(blk->d);
#if defined(__CUDA_ARCH__)
    const auto *h = reinterpret_cast<const uint16_t *>(blk->qs + (p & 3u) * 8u);
    const uint32_t w0 = uint32_t(h[0]) | (uint32_t(h[1]) << 16);
    const uint32_t w1 = uint32_t(h[2]) | (uint32_t(h[3]) << 16);
    const float acc = int8_t(w0) * g[0] + int8_t(w0 >> 8) * g[1]
                    + int8_t(w0 >> 16) * g[2] + int8_t(w0 >> 24) * g[3]
                    + int8_t(w1) * g[4] + int8_t(w1 >> 8) * g[5]
                    + int8_t(w1 >> 16) * g[6] + int8_t(w1 >> 24) * g[7];
#else
    int8_t q[8];
    ink_memcpy(q, blk->qs + (p & 3u) * 8u, 8);
    const float acc = q[0] * g[0] + q[1] * g[1] + q[2] * g[2] + q[3] * g[3]
                    + q[4] * g[4] + q[5] * g[5] + q[6] * g[6] + q[7] * g[7];
#endif
    return acc * d;
}
