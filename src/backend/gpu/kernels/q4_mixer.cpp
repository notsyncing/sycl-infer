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


// Compile-time geometry form of the gated-norm + int8-grouped ssm_out GEMV
// (35B: NH=32, HD=128, K=4096): the head norm and per-32 quantization loops
// become fixed-trip loops.  Same expressions, same accumulation order and same
// reduction as gdn_norm_quant_gemv_impl<32,true> -> bit-identical.
template <int NH, int HD>
static void gdn_norm_quant_gemv_spec_impl(queue & q, const i8_grp_seg & seg, const float * attn, const float * z,
                                          const float * weight, float eps, bool sigmoid_gate, int ng) {
    constexpr int RB = 32;
    constexpr int TX = RB * 32;
    constexpr int K = NH * HD;
    constexpr int gph = HD / 32;
    const int nwg = (seg.n_rows + RB - 1) / RB;
    const i8_grp_seg S = seg;
    q.submit([&](handler & h) {
        local_accessor<int, 1> xq_s((size_t)K / 4, h);
        local_accessor<uint16_t, 1> asa_s((size_t)ng, h);
        h.parallel_for(nd_range<1>((size_t)nwg * TX, TX), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int lid = (int)it.get_local_id(0);
            const int sg = lid / 32;
            const int lane = lid % 32;
            int8_t * xq_b = reinterpret_cast<int8_t *>(xq_s.get_pointer().get());
            const sub_group sgg = it.get_sub_group();
            {
                const int hd = sg;
                const int base = hd * HD;
                float ss = 0.f;
#pragma unroll
                for (int i = 0; i < gph; i++) {
                    const float v = attn[base + lane + 32 * i];
                    ss += v * v;
                }
                const float inv = 1.0f / sycl::sqrt(sg_sum(ss, sgg) / HD + eps);
#pragma unroll
                for (int i = 0; i < gph; i++) {
                    const int d = lane + 32 * i;
                    const float zv = z[base + d];
                    const float v = attn[base + d] * inv * weight[d]
                                    * (sigmoid_gate ? sigmoid_f(zv) : silu_f(zv));
                    const float mx = reduce_over_group(sgg, sycl::fabs(v), sycl::maximum<float>());
                    const float sc = mx > 0.f ? mx / 127.0f : 1.0f;
                    const float invs = 1.0f / sc;
                    const int qi = (int)sycl::round(v * invs);
                    const int8_t qv = (int8_t)sycl::max(-127, sycl::min(127, qi));
                    const int g = hd * gph + i;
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
                qd = dp4a_s8s8(xp[0], w0.x(), qd);
                qd = dp4a_s8s8(xp[1], w0.y(), qd);
                qd = dp4a_s8s8(xp[2], w0.z(), qd);
                qd = dp4a_s8s8(xp[3], w0.w(), qd);
                qd = dp4a_s8s8(xp[4], w1.x(), qd);
                qd = dp4a_s8s8(xp[5], w1.y(), qd);
                qd = dp4a_s8s8(xp[6], w1.z(), qd);
                qd = dp4a_s8s8(xp[7], w1.w(), qd);
                const float ma = q4_h2f(S.wsc[(size_t)g * S.n_rows + row]);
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

// ---------------------------------------------------------------------------
// GDN decode: conv + window shift folded into the four-segment grouped-int8
// GEMV (qkv, gate, beta, alpha), with the q/k L2 norm deferred to gdn_launch.
//
// The QKV GEMV rows map one-to-one to conv channels, and the single-token
// causal conv + window shift are per-channel, so the row epilogue (lane 0 of
// the row's warp) can compute the conv output, update the 3-tap window and
// write the prefix-cache snapshot with no cross-work-group sync.  The L2 norm
// over a 128-channel q/k group needs the whole group, which the GEMV's
// row-per-warp grid does not own; it is applied in the recurrence kernel from
// the pre-norm conv_out with the same association tree the WG4 conv kernel
// used (bit-identical).
//
// Arithmetic is copied from i8_grp_quant_gemv_fast_impl (same activation
// quantization, same dp4a loop/order, same reduce_over_group and scalar
// multiply) and from gdn_conv_wg4_kernel / gdn_head_coeffs (same conv loop,
// silu, state shift and bt/g expressions).  The beta and alpha segments share
// one work-group (warp h computes beta row h then alpha row h) so the
// coefficient precompute sees both values, as the conv kernel did.
static inline void q4_gdn_head_coeffs(float alpha_v, float beta_v, float dt_bias_v, float A, float & bt, float & g) {
    bt = sigmoid_f(beta_v);
    const float sp = sycl::log(1.0f + sycl::exp(alpha_v + dt_bias_v));
    g = sycl::exp(A * sp);
}

static inline float q4_i8_row_tot(const int * xq_i, const uint16_t * asa_s, const i8_grp_seg & S, int n, int K,
                                  int ng, const sub_group & sgg, int lane) {
    const int8_t * wrow = S.w8 + (size_t)n * (size_t)K;
    float acc = 0.f;
    for (int g = lane; g < ng; g += 32) {
        const uint4 w0 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32);
        const uint4 w1 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32 + 16);
        const int * xp = xq_i + (size_t)g * 8;
        int32_t qd = 0;
        qd = dp4a_s8s8(xp[0], w0.x(), qd);
        qd = dp4a_s8s8(xp[1], w0.y(), qd);
        qd = dp4a_s8s8(xp[2], w0.z(), qd);
        qd = dp4a_s8s8(xp[3], w0.w(), qd);
        qd = dp4a_s8s8(xp[4], w1.x(), qd);
        qd = dp4a_s8s8(xp[5], w1.y(), qd);
        qd = dp4a_s8s8(xp[6], w1.z(), qd);
        qd = dp4a_s8s8(xp[7], w1.w(), qd);
        const float ma = q4_h2f(S.wsc[(size_t)g * S.n_rows + n]);
        acc += q4_h2f(asa_s[g]) * ma * (float)qd;
    }
    return reduce_over_group(sgg, acc, plus<float>());
}

template <int RB, bool EARLY>
static void q4_gdn_conv_gemv_impl(queue & q, const i8_grp_seg & s0, const i8_grp_seg & s1, const i8_grp_seg & s2,
                                  const i8_grp_seg & s3, const float * x, int K, int ng, const step_info * info,
                                  float * conv_state, const float * conv_w, float * conv_out, int conv_dim,
                                  pc_snap snap, const float * dt_bias, const float * ssm_a, float * pre_bt,
                                  float * pre_g) {
    constexpr int TX = RB * 32;
    const int qkv_wgs = (s0.n_rows + RB - 1) / RB;
    const int gate_wgs = (s1.n_rows + RB - 1) / RB;
    const int nwg = EARLY ? (qkv_wgs + gate_wgs) : (qkv_wgs + gate_wgs + 1);
    const int n_heads = s2.n_rows;
    q.submit([&](handler & h) {
        local_accessor<int, 1> xq_s((size_t)K / 4, h);
        local_accessor<uint16_t, 1> asa_s((size_t)ng, h);
        h.parallel_for(nd_range<1>((size_t)nwg * TX, TX), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int lid = (int)it.get_local_id(0);
            const int sg = lid / 32;
            const int lane = lid % 32;
            int8_t * xq_b = reinterpret_cast<int8_t *>(xq_s.get_pointer().get());
            const int * xq_i = xq_s.get_pointer().get();
            const sub_group sgg = it.get_sub_group();
            // phase 1: the same 32-value group activation quantizer
            for (int g = sg; g < ng; g += RB) {
                const int idx = g * 32 + lane;
                float v = x[idx];
                const float mx = reduce_over_group(sgg, sycl::fabs(v), sycl::maximum<float>());
                const float sc = mx > 0.f ? mx / 127.0f : 1.0f;
                const float inv = 1.0f / sc;
                const int qi = (int)sycl::round(v * inv);
                const int8_t qv = (int8_t)sycl::max(-127, sycl::min(127, qi));
                if (lane == 0) {
                    sycl::half hsc(sc);
                    uint16_t bits;
                    __builtin_memcpy((void *)&bits, &hsc, sizeof(bits));
                    asa_s[g] = bits;
                }
                xq_b[idx] = qv;
            }
            it.barrier(sycl::access::fence_space::local_space);
            const uint16_t * asa = asa_s.get_pointer().get();
            const int grp = (int)it.get_group(0);
            auto beta_alpha_head = [&](int h) {
                const float tb = q4_i8_row_tot(xq_i, asa, s2, h, K, ng, sgg, lane);
                float bv = 0.f;
                if (lane == 0) {
                    bv = s2.alpha * tb;
                    if (s2.residual) {
                        bv += s2.residual[h];
                    }
                    s2.out[h] = bv;
                }
                const float ta = q4_i8_row_tot(xq_i, asa, s3, h, K, ng, sgg, lane);
                if (lane == 0) {
                    float av = s3.alpha * ta;
                    if (s3.residual) {
                        av += s3.residual[h];
                    }
                    s3.out[h] = av;
                    float bt, gg;
                    q4_gdn_head_coeffs(av, bv, dt_bias[h], ssm_a[h], bt, gg);
                    pre_bt[h] = bt;
                    pre_g[h] = gg;
                }
            };
            if (grp < qkv_wgs) {
                const int n = grp * RB + sg;
                if (n < s0.n_rows) {
                    const float tot = q4_i8_row_tot(xq_i, asa, s0, n, K, ng, sgg, lane);
                    if (lane == 0) {
                        float v = s0.alpha * tot;
                        if (s0.residual) {
                            v += s0.residual[n];
                        }
                        s0.out[n] = v;
                        // single-token (t == 0) causal conv: taps [t-3, t-2, t-1, t]
                        const int ch = n;
                        const int slot = info->slot[0];
                        float * cstate = conv_state + (size_t)slot * 3 * conv_dim;
                        float acc = 0.f;
#pragma unroll
                        for (int i = 0; i < 4; i++) {
                            const float wv = conv_w[(size_t)i + (size_t)4 * ch];
                            const float xv = (i < 3) ? cstate[(size_t)i * conv_dim + ch] : v;
                            acc = sycl::fma(wv, xv, acc);
                        }
                        const float cv = silu_f(acc);
                        conv_out[ch] = cv;
                        const int end_tok = info->pos[0] + 1;
                        const int cap = (info->pc_active && end_tok % kBlockSize == 0)
                                            ? info->pc_row_slot[(end_tok / kBlockSize) % kPcMapLen]
                                            : -1;
                        float * snapdst = cap >= 0
                                              ? snap.base + (size_t)cap * snap.stride + snap.layer_off
                                                    + snap.gdn_per
                                              : nullptr;
                        const float old1 = cstate[(size_t)1 * conv_dim + ch];
                        const float old2 = cstate[(size_t)2 * conv_dim + ch];
                        if (!info->mtp_dry) {
                            cstate[(size_t)0 * conv_dim + ch] = old1;
                            cstate[(size_t)1 * conv_dim + ch] = old2;
                            cstate[(size_t)2 * conv_dim + ch] = v;
                        }
                        if (snapdst) {
                            snapdst[(size_t)0 * conv_dim + ch] = old1;
                            snapdst[(size_t)1 * conv_dim + ch] = old2;
                            snapdst[(size_t)2 * conv_dim + ch] = v;
                        }
                    }
                }
            } else if (grp < qkv_wgs + gate_wgs) {
                const int n = (grp - qkv_wgs) * RB + sg;
                if (n < s1.n_rows) {
                    const float tot = q4_i8_row_tot(xq_i, asa, s1, n, K, ng, sgg, lane);
                    if (lane == 0) {
                        float v = s1.alpha * tot;
                        if (s1.residual) {
                            v += s1.residual[n];
                        }
                        s1.out[n] = v;
                    }
                }
            } else if constexpr (!EARLY) {
                for (int h = sg; h < n_heads; h += RB) {
                    beta_alpha_head(h);
                }
            }
            if constexpr (EARLY) {
                // The beta/alpha heads ride on warp 0 of the first n_heads main
                // work-groups: the grid is then exactly qkv+gate work-groups
                // (3 full waves on the 35B) instead of 3 waves + a 1-WG tail
                // whose 64 serial rows measured ~3 us of the call.
                if (grp < n_heads && sg == 0) {
                    beta_alpha_head(grp);
                }
            }
        });
    });
}

// Round-11 GDN conv/qkv GEMV persistent grid (35B: 384 main tiles; slots=64
// on the A770 measured 80.5 -> 77.0 us/layer, 334 -> 349 GB/s).  Each WG
// quantizes the activation once and walks several row tiles, so phase 1 runs
// slots times instead of once per 32-row tile.  Group 0 carries the 32
// beta/alpha heads on all 32 warps (2 row times) and gives two main tiles to
// groups 1 and 2, balancing 386 work units over 64 groups as 7/7/6...6.
template <int RB>
static void q4_gdn_conv_gemv_persist_impl(queue & q, const i8_grp_seg & s0, const i8_grp_seg & s1,
                                          const i8_grp_seg & s2, const i8_grp_seg & s3, const float * x, int K,
                                          int ng, const step_info * info, float * conv_state, const float * conv_w,
                                          float * conv_out, int conv_dim, pc_snap snap, const float * dt_bias,
                                          const float * ssm_a, float * pre_bt, float * pre_g, int slots) {
    constexpr int TX = RB * 32;
    const int qkv_wgs = (s0.n_rows + RB - 1) / RB;
    const int gate_wgs = (s1.n_rows + RB - 1) / RB;
    const int tiles = qkv_wgs + gate_wgs;
    const int nwg = slots;
    const int n_heads = s2.n_rows;
    q.submit([&](handler & h) {
        local_accessor<int, 1> xq_s((size_t)K / 4, h);
        local_accessor<uint16_t, 1> asa_s((size_t)ng, h);
        h.parallel_for(nd_range<1>((size_t)nwg * TX, TX), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int lid = (int)it.get_local_id(0);
            const int sg = lid / 32;
            const int lane = lid % 32;
            int8_t * xq_b = reinterpret_cast<int8_t *>(xq_s.get_pointer().get());
            const int * xq_i = xq_s.get_pointer().get();
            const sub_group sgg = it.get_sub_group();
            for (int g = sg; g < ng; g += RB) {
                const int idx = g * 32 + lane;
                float v = x[idx];
                const float mx = reduce_over_group(sgg, sycl::fabs(v), sycl::maximum<float>());
                const float sc = mx > 0.f ? mx / 127.0f : 1.0f;
                const float inv = 1.0f / sc;
                const int qi = (int)sycl::round(v * inv);
                const int8_t qv = (int8_t)sycl::max(-127, sycl::min(127, qi));
                if (lane == 0) {
                    sycl::half hsc(sc);
                    uint16_t bits;
                    __builtin_memcpy((void *)&bits, &hsc, sizeof(bits));
                    asa_s[g] = bits;
                }
                xq_b[idx] = qv;
            }
            it.barrier(sycl::access::fence_space::local_space);
            const uint16_t * asa = asa_s.get_pointer().get();
            const int grp = (int)it.get_group(0);
            auto beta_alpha_head = [&](int h) {
                const float tb = q4_i8_row_tot(xq_i, asa, s2, h, K, ng, sgg, lane);
                float bv = 0.f;
                if (lane == 0) {
                    bv = s2.alpha * tb;
                    if (s2.residual) {
                        bv += s2.residual[h];
                    }
                    s2.out[h] = bv;
                }
                const float ta = q4_i8_row_tot(xq_i, asa, s3, h, K, ng, sgg, lane);
                if (lane == 0) {
                    float av = s3.alpha * ta;
                    if (s3.residual) {
                        av += s3.residual[h];
                    }
                    s3.out[h] = av;
                    float bt, gg;
                    q4_gdn_head_coeffs(av, bv, dt_bias[h], ssm_a[h], bt, gg);
                    pre_bt[h] = bt;
                    pre_g[h] = gg;
                }
            };
            auto main_tile = [&](int tile) {
                if (tile < qkv_wgs) {
                    const int n = tile * RB + sg;
                    if (n < s0.n_rows) {
                        const float tot = q4_i8_row_tot(xq_i, asa, s0, n, K, ng, sgg, lane);
                        if (lane == 0) {
                            float v = s0.alpha * tot;
                            if (s0.residual) {
                                v += s0.residual[n];
                            }
                            s0.out[n] = v;
                            const int ch = n;
                            const int slot = info->slot[0];
                            float * cstate = conv_state + (size_t)slot * 3 * conv_dim;
                            float acc = 0.f;
#pragma unroll
                            for (int i = 0; i < 4; i++) {
                                const float wv = conv_w[(size_t)i + (size_t)4 * ch];
                                const float xv = (i < 3) ? cstate[(size_t)i * conv_dim + ch] : v;
                                acc = sycl::fma(wv, xv, acc);
                            }
                            const float cv = silu_f(acc);
                            conv_out[ch] = cv;
                            const int end_tok = info->pos[0] + 1;
                            const int cap = (info->pc_active && end_tok % kBlockSize == 0)
                                                ? info->pc_row_slot[(end_tok / kBlockSize) % kPcMapLen]
                                                : -1;
                            float * snapdst = cap >= 0
                                                  ? snap.base + (size_t)cap * snap.stride + snap.layer_off
                                                        + snap.gdn_per
                                                  : nullptr;
                            const float old1 = cstate[(size_t)1 * conv_dim + ch];
                            const float old2 = cstate[(size_t)2 * conv_dim + ch];
                            if (!info->mtp_dry) {
                                cstate[(size_t)0 * conv_dim + ch] = old1;
                                cstate[(size_t)1 * conv_dim + ch] = old2;
                                cstate[(size_t)2 * conv_dim + ch] = v;
                            }
                            if (snapdst) {
                                snapdst[(size_t)0 * conv_dim + ch] = old1;
                                snapdst[(size_t)1 * conv_dim + ch] = old2;
                                snapdst[(size_t)2 * conv_dim + ch] = v;
                            }
                        }
                    }
                } else {
                    const int n = (tile - qkv_wgs) * RB + sg;
                    if (n < s1.n_rows) {
                        const float tot = q4_i8_row_tot(xq_i, asa, s1, n, K, ng, sgg, lane);
                        if (lane == 0) {
                            float v = s1.alpha * tot;
                            if (s1.residual) {
                                v += s1.residual[n];
                            }
                            s1.out[n] = v;
                        }
                    }
                }
            };
            if (grp == 0) {
                for (int h = sg; h < n_heads; h += RB) {
                    beta_alpha_head(h);
                }
            }
            const int first = (grp == 0) ? 2 * nwg : grp;
            for (int tile = first; tile < tiles; tile += nwg) {
                main_tile(tile);
            }
            if (grp == 1 && tiles > 0) {
                main_tile(0);
            }
            if (grp == 2 && nwg >= 3 && nwg < tiles) {
                main_tile(nwg);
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
            const bool spec_on = si::dev::profile_flag(q, "PF_Q4_GN_SPEC", dp.decode.gn_gemv_spec != 0);
            if (spec_on && n_heads == 32 && head_dim == 128 && K == 4096) {
                gdn_norm_quant_gemv_spec_impl<32, 128>(q, seg, attn, z, weight, eps, sigmoid_gate, ng);
            } else {
                gdn_norm_quant_gemv_impl<32, true>(q, seg, attn, z, weight, n_heads, head_dim, eps, sigmoid_gate);
            }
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



bool q4_gdn_conv_gemv_launch(queue & q, const i8_grp_seg * segs, int n_segs, const float * x, int K,
                             const step_info * info, float * conv_state, const float * conv_w, float * conv_out,
                             int conv_dim, pc_snap snap, const float * dt_bias, const float * ssm_a, float * pre_bt,
                             float * pre_g) {
    if (!segs || n_segs != 4 || !x || !info || !conv_state || !conv_w || !conv_out || !dt_bias || !ssm_a || !pre_bt
        || !pre_g || K <= 0 || (K % 32) != 0 || conv_dim <= 0) {
        return false;
    }
    for (int i = 0; i < 4; i++) {
        if (!segs[i].w8 || !segs[i].wsc || !segs[i].out || segs[i].n_rows <= 0) {
            return false;
        }
    }
    if (segs[0].n_rows != conv_dim || segs[0].out_stride != segs[0].n_rows
        || segs[1].out_stride != segs[1].n_rows || segs[2].n_rows != segs[3].n_rows
        || segs[2].out_stride != segs[2].n_rows || segs[3].out_stride != segs[3].n_rows) {
        return false;
    }
    const int ng = K / 32;
    const si::dev::profile & dp = si::dev::for_queue(q);
    if ((size_t)K + (size_t)ng * 2 > (size_t)dp.slm.budget_bytes / 2) {
        return false;
    }
    const bool early_on = si::dev::profile_flag(q, "PF_Q4_GDN_BETA_EARLY", dp.decode.gdn_conv_beta_early != 0);
    const int conv_pslots = si::dev::profile_int(q, "PF_Q4_GDN_CONV_SLOTS",
                                                 dp.decode.gdn_conv_persist_wgs > 0
                                                     ? dp.decode.gdn_conv_persist_wgs : 64);
    if (dp.shape.i8q_fast_rb == 32 && si::dev::wg_clamped_for_queue(q, 1024) >= 1024 && conv_pslots >= 3
        && si::dev::profile_flag(q, "PF_Q4_GDN_CONV_PERSIST", dp.decode.gdn_conv_persist_wgs > 0)) {
        q4_gdn_conv_gemv_persist_impl<32>(q, segs[0], segs[1], segs[2], segs[3], x, K, ng, info, conv_state, conv_w,
                                          conv_out, conv_dim, snap, dt_bias, ssm_a, pre_bt, pre_g, conv_pslots);
        return true;
    }
    if (dp.shape.i8q_fast_rb == 32 && si::dev::wg_clamped_for_queue(q, 1024) >= 1024) {
        const int nwg = (segs[0].n_rows + 31) / 32 + (segs[1].n_rows + 31) / 32;
        const bool early = early_on && segs[2].n_rows <= nwg && segs[3].n_rows == segs[2].n_rows;
        if (early) {
            q4_gdn_conv_gemv_impl<32, true>(q, segs[0], segs[1], segs[2], segs[3], x, K, ng, info, conv_state, conv_w,
                                            conv_out, conv_dim, snap, dt_bias, ssm_a, pre_bt, pre_g);
        } else {
            q4_gdn_conv_gemv_impl<32, false>(q, segs[0], segs[1], segs[2], segs[3], x, K, ng, info, conv_state,
                                             conv_w, conv_out, conv_dim, snap, dt_bias, ssm_a, pre_bt, pre_g);
        }
    } else if (si::dev::wg_clamped_for_queue(q, 512) >= 512) {
        const int nwg = (segs[0].n_rows + 15) / 16 + (segs[1].n_rows + 15) / 16;
        const bool early = early_on && segs[2].n_rows <= nwg && segs[3].n_rows == segs[2].n_rows;
        if (early) {
            q4_gdn_conv_gemv_impl<16, true>(q, segs[0], segs[1], segs[2], segs[3], x, K, ng, info, conv_state, conv_w,
                                            conv_out, conv_dim, snap, dt_bias, ssm_a, pre_bt, pre_g);
        } else {
            q4_gdn_conv_gemv_impl<16, false>(q, segs[0], segs[1], segs[2], segs[3], x, K, ng, info, conv_state,
                                             conv_w, conv_out, conv_dim, snap, dt_bias, ssm_a, pre_bt, pre_g);
        }
    } else {
        return false;
    }
    return true;
}

} // namespace si
