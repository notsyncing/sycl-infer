// qwen4exp token-mixer decode fusion.
//
// q4_gdn_norm_quant_gemv_launch merges gated_norm_launch into the activation
// quantization phase of the following dense int8 ssm_out GEMV, so the decode
// loses one launch per GDN layer without changing any arithmetic.  Phase 1
// computes the per-head RMSNorm + sigmoid(z) gate and quantizes each 32-value
// group to int8 exactly as gated_norm + the quantizer do (same accumulation
// order, same expression tree, same f16 scale); phases 2/3 are the weight-scale
// staging and dp4a row loop (PF_Q4_GN_GEMV_FAST=0 restores that original form;
// the default signed-dp4a/direct-scale/RB=32 form is bit-identical and
// described on gdn_norm_quant_gemv_impl below).
//
// The attention combine+wo counterpart was tried and rejected: attn_combine
// is only ~4 us/layer while duplicating the combine into every wo work-group
// measured 2.4x slower than the two-launch path (see docs/PERFORMANCE.md).
//
// M == 1 decode only (n_rows == 1); every other geometry keeps the two-launch
// path and this launcher returns false without launching.
#include "kernels.h"
#include "kernel_utils.h"
#include "device/device_profile.h"
#include "common/env.h"

namespace si {

using namespace sycl;
using namespace si::kd;

namespace {

// f16 bits -> f32, the same conversion w4_gemv.cpp's grouped-int8 row loop
// uses (so the fused weight-scale multiply stays bit-identical).
static inline float q4_h2f(uint16_t h) {
    sycl::half x;
    __builtin_memcpy((void *)&x, &h, sizeof(x));
    return (float)x;
}

// Phase 2/3 of i8_grp_quant_gemv_impl for one segment: stages the f16 weight
// scales into SLM and runs one output row per sub-group with the original
// dp4a loop and reduction.  Expanded inline in each kernel below.
//
// FAST (default, PF_Q4_GN_GEMV_FAST=0 restores the original): the int8 group
// dot uses dp4a_s8s8 directly (no 0x80 bias XOR, no per-group activation sum
// reduction and no xs plane - mathematically identical integer qd), the
// weight scale is read straight from the g-major plane (the work-group's
// consecutive rows hit the same cache lines across its warps, so the staging
// pass and its barrier are dead weight), and RB=32 fits twice as many rows in
// one work-group, halving the phase-1 gated-norm/quant redundancy (32 warps
// per work-group = one warp per head for the 32-head 35B geometry).
template <int RB, bool FAST>
static void gdn_norm_quant_gemv_impl(queue & q, const i8_grp_seg & seg, const float * attn, const float * z,
                                     const float * weight, int n_heads, int head_dim, float eps, bool sigmoid_gate) {
    const int K = n_heads * head_dim;
    const int ng = K / 32;
    const int gph = head_dim / 32;
    constexpr int TX = RB * 32;
    const int nwg = (seg.n_rows + RB - 1) / RB;
    const i8_grp_seg S = seg;
    q.submit([&](handler & h) {
        local_accessor<int, 1> xq_s((size_t)K / 4, h);
        local_accessor<uint16_t, 1> asa_s((size_t)ng, h);
        local_accessor<float, 1> xs_s((size_t)(FAST ? 1 : ng), h);
        local_accessor<uint16_t, 1> meta((size_t)(FAST ? 1 : RB * ng), h);
        h.parallel_for(nd_range<1>((size_t)nwg * TX, TX), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int lid = (int)it.get_local_id(0);
            const int sg = lid / 32;
            const int lane = lid % 32;
            int8_t * xq_b = reinterpret_cast<int8_t *>(xq_s.get_pointer().get());
            const sub_group sgg = it.get_sub_group();
            // phase 1: gated_norm_launch's per-head RMSNorm + gate, then the
            // activation quantizer's per-32-group int8 quantization.
            for (int hd = sg; hd < n_heads; hd += RB) {
                const int base = hd * head_dim;
                float ss = 0.f;
#pragma unroll
                for (int i = 0; i < gph; i++) {
                    const float v = attn[base + lane + 32 * i];
                    ss += v * v;
                }
                const float inv = 1.0f / sycl::sqrt(sg_sum(ss, sgg) / head_dim + eps);
#pragma unroll
                for (int i = 0; i < gph; i++) {
                    const int d = lane + 32 * i;
                    const float zv = z[base + d];
                    const float v = attn[base + d] * inv * weight[d] * (sigmoid_gate ? sigmoid_f(zv) : silu_f(zv));
                    const float mx = reduce_over_group(sgg, sycl::fabs(v), sycl::maximum<float>());
                    const float sc = mx > 0.f ? mx / 127.0f : 1.0f;
                    const float invs = 1.0f / sc;
                    const int qi = (int)sycl::round(v * invs);
                    const int8_t qv = (int8_t)sycl::max(-127, sycl::min(127, qi));
                    const int g = hd * gph + i;
                    if (!FAST) {
                        const int gsum = reduce_over_group(sgg, (int)qv, sycl::plus<int>());
                        if (lane == 0) xs_s[g] = (float)gsum;
                    }
                    if (lane == 0) {
                        sycl::half hsc(sc);
                        uint16_t bits;
                        __builtin_memcpy((void *)&bits, &hsc, sizeof(bits));
                        asa_s[g] = bits;
                    }
                    xq_b[g * 32 + lane] = qv;
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
            if constexpr (!FAST) {
                for (int i = lid; i < RB * ng; i += TX) {
                    const int g = i / RB;
                    const int row = (int)it.get_group(0) * RB + (i % RB);
                    uint16_t bits = 0;
                    if (row < S.n_rows) {
                        bits = S.wsc[(size_t)g * S.n_rows + row];
                    }
                    meta[i] = bits;
                }
                it.barrier(sycl::access::fence_space::local_space);
            }
            const int row = (int)it.get_group(0) * RB + sg;
            if (row >= S.n_rows) {
                return;
            }
            const int8_t * wrow = S.w8 + (size_t)row * K;
            float acc = 0.f;
            for (int g = lane; g < ng; g += 32) {
                const uint4 w0 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32);
                const uint4 w1 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32 + 16);
                const int * xp = xq_s.get_pointer().get() + (size_t)g * 8;
                int32_t qd = 0;
                if constexpr (FAST) {
                    qd = dp4a_s8s8(xp[0], w0.x(), qd);
                    qd = dp4a_s8s8(xp[1], w0.y(), qd);
                    qd = dp4a_s8s8(xp[2], w0.z(), qd);
                    qd = dp4a_s8s8(xp[3], w0.w(), qd);
                    qd = dp4a_s8s8(xp[4], w1.x(), qd);
                    qd = dp4a_s8s8(xp[5], w1.y(), qd);
                    qd = dp4a_s8s8(xp[6], w1.z(), qd);
                    qd = dp4a_s8s8(xp[7], w1.w(), qd);
                } else {
                    qd = dp4a_s8u8(xp[0], w0.x() ^ 0x80808080u, qd);
                    qd = dp4a_s8u8(xp[1], w0.y() ^ 0x80808080u, qd);
                    qd = dp4a_s8u8(xp[2], w0.z() ^ 0x80808080u, qd);
                    qd = dp4a_s8u8(xp[3], w0.w() ^ 0x80808080u, qd);
                    qd = dp4a_s8u8(xp[4], w1.x() ^ 0x80808080u, qd);
                    qd = dp4a_s8u8(xp[5], w1.y() ^ 0x80808080u, qd);
                    qd = dp4a_s8u8(xp[6], w1.z() ^ 0x80808080u, qd);
                    qd = dp4a_s8u8(xp[7], w1.w() ^ 0x80808080u, qd);
                    qd -= 128 * (int32_t)xs_s[g];
                }
                const float ma = FAST ? q4_h2f(S.wsc[(size_t)g * S.n_rows + row])
                                      : q4_h2f(meta[(size_t)g * RB + sg]);
                acc += q4_h2f(asa_s[g]) * ma * (float)qd;
            }
            const float tot = reduce_over_group(sgg, acc, plus<float>());
            if (lane == 0) {
                float v = S.alpha * tot;
                if (S.residual) {
                    v += S.residual[row];
                }
                S.out[row] = v;
            }
        });
    });
}

} // namespace

bool q4_gdn_norm_quant_gemv_launch(queue & q, const i8_grp_seg & seg, const float * attn, const float * z,
                                   const float * weight, int n_heads, int head_dim, float eps, bool sigmoid_gate,
                                   int K) {
    if (!seg.w8 || !seg.wsc || !seg.out || !attn || !z || !weight || n_heads <= 0 || head_dim <= 0
        || (head_dim % 32) != 0 || head_dim > 256 || K != n_heads * head_dim || seg.n_rows <= 0 || K % 32) {
        return false;
    }
    const si::dev::profile & dp = si::dev::for_queue(q);
    const bool fast = si::dev::profile_flag(q, "PF_Q4_GN_GEMV_FAST", dp.decode.gn_gemv_fast != 0);
    const int ng = K / 32;
    const int max_wg = si::dev::wg_clamped_for_queue(q, 1024);
    if (fast) {
        const size_t slm = (size_t)K + (size_t)ng * 2;
        if (slm > (size_t)dp.slm.budget_bytes / 2) {
            return false;
        }
        if (dp.shape.i8q_fast_rb == 32 && max_wg >= 1024) {
            gdn_norm_quant_gemv_impl<32, true>(q, seg, attn, z, weight, n_heads, head_dim, eps, sigmoid_gate);
        } else if (max_wg >= 512) {
            gdn_norm_quant_gemv_impl<16, true>(q, seg, attn, z, weight, n_heads, head_dim, eps, sigmoid_gate);
        } else {
            return false;
        }
        return true;
    }
    const size_t slm = (size_t)K + (size_t)ng * 6 + (size_t)16 * (size_t)ng * 2;
    if (slm > (size_t)si::dev::for_queue(q).slm.budget_bytes / 2) {
        return false;
    }
    gdn_norm_quant_gemv_impl<16, false>(q, seg, attn, z, weight, n_heads, head_dim, eps, sigmoid_gate);
    return true;
}

} // namespace si
