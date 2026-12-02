#include "controller_common.h"

namespace {
template <uint I>
__device__ __forceinline__ CtrlJob load_ctrl_job(const ArgPack &pack) {
    CtrlJob j;
    ink_memcpy(&j, pack.bytes + offsetof(CtrlArgs, job) + I * sizeof(CtrlJob), sizeof(CtrlJob));
    return j;
}
} // namespace

INK_KERNEL(k_ctrl_norm_b1) {
    uint tstride;
    ink_memcpy(&tstride, packed_args.bytes + offsetof(CtrlArgs, tstride), sizeof(uint));
    const uint tg = blockIdx.x, tok = blockIdx.z, toff = tok * tstride;
    const uint tid = threadIdx.x, sg = threadIdx.x / 32, lane = threadIdx.x % 32;
    __shared__ float sh[32];
    __shared__ bool last;
    CtrlJob J;
    switch (blockIdx.y) {
        case 0: J = load_ctrl_job<0>(packed_args); break;
        case 1: J = load_ctrl_job<1>(packed_args); break;
        case 2: J = load_ctrl_job<2>(packed_args); break;
        default: J = load_ctrl_job<3>(packed_args); break;
    }
    const uint ch = tg * 32 + sg * 4 + lane / 8;
    const uint p = lane % 8;
    float g[8];
    for (int i = 0; i < 8; i++) g[i] = A[J.out_off + toff + p * 8 + i];
    float dg = ctrl_q8_dot8(PB + J.gain_off, ch, p, g);
    float df = ctrl_q8_dot8(PB + J.forget_off, ch, p, g);
    dg += simd_shuffle_xor(dg, 1); dg += simd_shuffle_xor(dg, 2); dg += simd_shuffle_xor(dg, 4);
    df += simd_shuffle_xor(df, 1); df += simd_shuffle_xor(df, 2); df += simd_shuffle_xor(df, 4);
    float o = 0;
    if (p == 0) {
        const float u = A[J.u_off + toff + ch], m = A[J.m_off + toff + ch];
        o = u - tanhf(df) * u + tanhf(dg) * m;
        A[J.res_out + toff + ch] = o;
    }
    const float ss = tg_sum(o * o, sh, sg, lane, 8);
    if (tid == 0) A[J.ss_off + toff + tg] = ss;
    static_assert(E / 32 < 127);
    auto *counter = reinterpret_cast<uint *>(A + J.ss_off + toff + 127);
    // Raw rows and per-CTA partials must be globally published before arrival.
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint prior = ink_atomic_fetch_add_acq_rel(counter, 1u);
        last = prior == E / 32 - 1;
    }
    __syncthreads();
    if (!last) return;
    // This CTA is the last arrival. Each consumer explicitly acquires the chain.
    (void) ink_atomic_load_acquire(counter);
    const float r = rms_gain(A + J.ss_off + toff, E / 32, 1e-6f);
    const float *w = reinterpret_cast<const float *>(PB + J.norm_w);
    for (uint i = tid; i < E; i += 256) {
        A[J.res_out + toff + i] = rms_weighted(A[J.res_out + toff + i], r, w[i]);
    }
    __syncthreads();
    if (tid == 0) ink_atomic_store_release(counter, 0u);
}
