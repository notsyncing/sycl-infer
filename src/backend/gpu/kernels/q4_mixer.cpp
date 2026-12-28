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
            int8_t * xq_b = reinterpret_cast<int8_t *>(xq_s.get_multi_ptr<sycl::access::decorated::no>().get());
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
            sycl::group_barrier(it.get_group());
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
                sycl::group_barrier(it.get_group());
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
                const int * xp = xq_s.get_multi_ptr<sycl::access::decorated::no>().get() + (size_t)g * 8;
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
            int8_t * xq_b = reinterpret_cast<int8_t *>(xq_s.get_multi_ptr<sycl::access::decorated::no>().get());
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
            sycl::group_barrier(it.get_group());
            const int row = (int)it.get_group(0) * RB + sg;
            if (row >= S.n_rows) {
                return;
            }
            const int8_t * wrow = S.w8 + (size_t)row * K;
            float acc = 0.f;
            for (int g = lane; g < ng; g += 32) {
                const uint4 w0 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32);
                const uint4 w1 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32 + 16);
                const int * xp = xq_s.get_multi_ptr<sycl::access::decorated::no>().get() + (size_t)g * 8;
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
            int8_t * xq_b = reinterpret_cast<int8_t *>(xq_s.get_multi_ptr<sycl::access::decorated::no>().get());
            const int * xq_i = xq_s.get_multi_ptr<sycl::access::decorated::no>().get();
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
            sycl::group_barrier(it.get_group());
            const uint16_t * asa = asa_s.get_multi_ptr<sycl::access::decorated::no>().get();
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
            int8_t * xq_b = reinterpret_cast<int8_t *>(xq_s.get_multi_ptr<sycl::access::decorated::no>().get());
            const int * xq_i = xq_s.get_multi_ptr<sycl::access::decorated::no>().get();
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
            sycl::group_barrier(it.get_group());
            const uint16_t * asa = asa_s.get_multi_ptr<sycl::access::decorated::no>().get();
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

// ---------------------------------------------------------------------------
// Round-12 GDN decode mega-fusion (35B geometry).
//
// One launch runs the whole per-layer GDN token mixer:
//   (0, optional) qkv/wgate/beta/alpha grouped-int8 GEMV + causal conv
//   (1)           single-token GDN recurrence
//   (2)           gated_norm + per-32-group activation quant + ssm_out int8
//                 grouped GEMV.
// A device-wide sense barrier between the phases replaces the launches.  The
// kernel must be fully resident (the A770's resident work-group ceiling is 128
// WGs), so the grid is one of:
//   grid_wgs=64,  RB=32 (1024-thread WG, 2048 warps, recurrence C=2)
//   grid_wgs=128, RB=16 ( 512-thread WG, 2048 warps, recurrence C=2)
//   grid_wgs=129, RB=32 (1024-thread WG, 4096 warps, recurrence C=1)
// and the caller falls back to the three-launch path when not viable.  Every
// phase copies its standalone kernel's expression tree and reduction order and
// the phase-C weight loop keeps the runtime `ng` (constexpr `ng` changed FMA
// contraction and caused a 1-ULP diff), so outputs are bit-identical to the
// three-launch path (pinned in test_kernel_units_native).
//
// The barrier state is a persistent {count, generation} pair in device memory
// (qwen4exp state.q4_bufs::gdn_bar).  The generation is monotonic and count is
// zeroed by the last arriving work-group before the generation bump, so it is
// self-resetting across launches and across command-graph replays with no host
// memset per call.
static inline void q4_gdn_grid_sync(uint32_t * bar, uint32_t nwg, nd_item<1> & it) {
    sycl::group_barrier(it.get_group());
    if ((int)it.get_local_id(0) == 0) {
        using A = sycl::atomic_ref<uint32_t, sycl::memory_order::seq_cst, sycl::memory_scope::device,
                                   sycl::access::address_space::global_space>;
        A agen(bar[1]);
        const uint32_t g0 = agen.load();
        A acnt(bar[0]);
        const uint32_t old = acnt.fetch_add(1);
        if (old == nwg - 1) {
            acnt.store(0);
            agen.fetch_add(1);
        } else {
            while (agen.load() == g0) {
            }
        }
    }
    sycl::group_barrier(it.get_group());
}

static bool q4_gdn_mega_geom_ok(int K, int conv_dim) {
    return K == 2048 && conv_dim == 8192;
}

template <bool DO_CONV, int GRID_WGS, int RB>
static void q4_gdn_mega_impl(queue & q, const i8_grp_seg s0, const i8_grp_seg s1, const i8_grp_seg s2,
                             const i8_grp_seg s3, const i8_grp_seg s4, const float * x, int K, int ng_a, int ng2,
                             const step_info * info, float * conv_state, const float * conv_w, float * conv_out,
                             int conv_dim, pc_snap snap, const float * dt_bias, const float * ssm_a, float * pre_bt,
                             float * pre_g, float * state, float * attn_out, float scale, const float * z,
                             const float * norm_w, float eps, bool sigmoid_gate, uint32_t * bar) {
    constexpr int kWG = RB * 32;
    constexpr int kK = 2048;
    constexpr int kNgA = 64;
    constexpr int kConvDim = 8192;
    constexpr int kHeads = 32;
    constexpr int kHeadDim = 128;
    constexpr int kNKHeads = 16;
    constexpr int kKOff = kNKHeads * kHeadDim;     // 2048
    constexpr int kVOff = 2 * kNKHeads * kHeadDim; // 4096
    constexpr int kK2 = 4096;
    constexpr int kNg2 = 128;
    constexpr int kGph = 4; // kHeadDim / 32
    constexpr int kOutRows = 2048;
    constexpr int kStateRows = kHeads * kHeadDim;
    constexpr int kC = kStateRows / (GRID_WGS * RB);
    static_assert(kStateRows % (GRID_WGS * RB) == 0 && (kC == 1 || kC == 2 || kC == 4), "grid must cover state rows");
    constexpr int kColGroups = kHeadDim / kC;
    static_assert(kColGroups % RB == 0, "recurrence head group must align to the work-group");
    constexpr int kOutWgs = kOutRows / RB;
    static_assert(kOutRows % RB == 0 && kOutWgs <= GRID_WGS, "phase C rows must map onto the grid");
    constexpr int kTotalRows = kConvDim + 4096 + 32 + 32; // qkv + gate + beta + alpha
    static_assert(kTotalRows % RB == 0);
    constexpr int kTiles = kTotalRows / RB;

    q.submit([&](handler & h) {
        local_accessor<int, 1> xq_s((size_t)(kK2 / 4), h); // 1024 ints: phase A uses 512, phase C 1024
        local_accessor<uint16_t, 1> asa_s((size_t)kNg2, h);
        local_accessor<float, 1> qk_s((size_t)(2 * kHeadDim), h);
        local_accessor<float, 1> bg_s(2, h);
        h.parallel_for(nd_range<1>((size_t)GRID_WGS * kWG, kWG),
                       [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int lid = (int)it.get_local_id(0);
            const int grp = (int)it.get_group(0);
            const int sg = lid / 32;
            const int lane = lid % 32;
            const sub_group sgg = it.get_sub_group();
            int8_t * xq_b = reinterpret_cast<int8_t *>(xq_s.get_multi_ptr<sycl::access::decorated::no>().get());
            const int * xq_i = xq_s.get_multi_ptr<sycl::access::decorated::no>().get();
            const uint16_t * asa = asa_s.get_multi_ptr<sycl::access::decorated::no>().get();

            // ---- phase 0: qkv/wgate/beta/alpha GEMV + conv ----------------
            if constexpr (DO_CONV) {
                for (int g = sg; g < ng_a; g += RB) {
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
                sycl::group_barrier(it.get_group());
                auto row_job = [&](const i8_grp_seg &S, int kind, int n) {
                    const float tot = q4_i8_row_tot(xq_i, asa, S, n, K, ng_a, sgg, lane);
                    if (lane == 0) {
                        float v = S.alpha * tot;
                        if (S.residual) {
                            v += S.residual[n];
                        }
                        S.out[n] = v;
                        if (kind == 0) {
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
                            float * snapdst = cap >= 0 ? snap.base + (size_t)cap * snap.stride + snap.layer_off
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
                };
                for (int tile = grp; tile < kTiles; tile += GRID_WGS) {
                    const int flat = tile * RB + sg;
                    if (flat < kConvDim) {
                        row_job(s0, 0, flat);
                    } else if (flat < kConvDim + 4096) {
                        row_job(s1, 1, flat - kConvDim);
                    } else if (flat < kConvDim + 4096 + 32) {
                        row_job(s2, 2, flat - (kConvDim + 4096));
                    } else {
                        row_job(s3, 3, flat - (kConvDim + 4096 + 32));
                    }
                }
                q4_gdn_grid_sync(bar, (uint32_t)GRID_WGS, it);
            }

            // ---- phase 1: single-token GDN recurrence (float4, C rows) -----
            {
                const int wid = grp * RB + sg;
                const int head = wid / kColGroups;
                const int col0 = (wid % kColGroups) * kC;
                const int qk_head = head % kNKHeads;
                const bool valid = info->n_rows > 0 && info->active[0] != 0;
                if (valid && lid < 2 * kHeadDim) {
                    const int src = qk_head * kHeadDim + (lid < kHeadDim ? lid : (kKOff + lid - kHeadDim));
                    qk_s[lid] = conv_out[src];
                }
                if (lid == 0) {
                    float bt = 0.f, gv = 0.f;
                    if (valid) {
                        if constexpr (DO_CONV) {
                            q4_gdn_head_coeffs(s3.out[head], s2.out[head], dt_bias[head], ssm_a[head], bt, gv);
                            if ((grp % (kColGroups / RB)) == 0) {
                                pre_bt[head] = bt;
                                pre_g[head] = gv;
                            }
                        } else {
                            bt = pre_bt[head];
                            gv = pre_g[head];
                        }
                    }
                    bg_s[0] = bt;
                    bg_s[1] = gv;
                }
                sycl::group_barrier(it.get_group());
                if (valid) {
                    const int j0 = 4 * lane;
                    const int slot = info->slot[0];
                    float * st = state + (size_t)slot * kHeads * kHeadDim * kHeadDim
                                 + ((size_t)head * kHeadDim + col0) * kHeadDim;
                    float4 s[kC];
#pragma unroll
                    for (int c = 0; c < kC; c++) {
                        s[c] = *(const float4 *)(st + (size_t)c * kHeadDim + j0);
                    }
                    float4 q4{qk_s[j0], qk_s[j0 + 1], qk_s[j0 + 2], qk_s[j0 + 3]};
                    float4 k4{qk_s[kHeadDim + j0], qk_s[kHeadDim + j0 + 1], qk_s[kHeadDim + j0 + 2],
                              qk_s[kHeadDim + j0 + 3]};
                    {
                        const float q0 = qk_s[lane], q1 = qk_s[lane + 32], q2 = qk_s[lane + 64],
                                    q3 = qk_s[lane + 96];
                        const float aq = q0 * q0 + q2 * q2;
                        const float bq = q1 * q1 + q3 * q3;
                        const float invq = 1.0f / sycl::fmax(sycl::sqrt(sg_sum(aq + bq, sgg)), eps);
                        const float k0 = qk_s[kHeadDim + lane], k1 = qk_s[kHeadDim + lane + 32];
                        const float k2 = qk_s[kHeadDim + lane + 64], k3 = qk_s[kHeadDim + lane + 96];
                        const float ak = k0 * k0 + k2 * k2;
                        const float bk = k1 * k1 + k3 * k3;
                        const float invk = 1.0f / sycl::fmax(sycl::sqrt(sg_sum(ak + bk, sgg)), eps);
                        q4 = mul4(q4, invq);
                        k4 = mul4(k4, invk);
                    }
                    const float bt = bg_s[0];
                    const float g = bg_s[1];
                    float del[kC];
#pragma unroll
                    for (int c = 0; c < kC; c++) {
                        const float vval = conv_out[kVOff + head * kHeadDim + col0 + c];
                        const float kvv = sg_sum(dot4(s[c], k4), sgg);
                        del[c] = (vval - g * kvv) * bt;
                    }
                    float at[kC];
#pragma unroll
                    for (int c = 0; c < kC; c++) {
                        s[c] = fma4(k4, del[c], mul4(s[c], g));
                        at[c] = sg_sum(dot4(s[c], q4), sgg) * scale;
                    }
                    if (lane == 0) {
#pragma unroll
                        for (int c = 0; c < kC; c++) {
                            attn_out[(size_t)head * kHeadDim + col0 + c] = at[c];
                        }
                    }
                    const int pc_on = info->pc_active;
                    const int pbase = info->pos[0];
                    if (pc_on && (info->mtp_dt || (pbase + 1) % kBlockSize == 0)) {
                        const int stt = info->pc_row_slot[(info->mtp_dt ? 0 : (pbase + 1) / kBlockSize) % kPcMapLen];
                        if (stt >= 0) {
                            float * dst = snap.base + (size_t)stt * snap.stride + snap.layer_off
                                          + ((size_t)head * kHeadDim + col0) * kHeadDim;
#pragma unroll
                            for (int c = 0; c < kC; c++) {
                                *(float4 *)(dst + (size_t)c * kHeadDim + j0) = s[c];
                            }
                        }
                    }
                    if (!info->mtp_dry) {
#pragma unroll
                        for (int c = 0; c < kC; c++) {
                            *(float4 *)(st + (size_t)c * kHeadDim + j0) = s[c];
                        }
                    }
                }
            }
            q4_gdn_grid_sync(bar, (uint32_t)GRID_WGS, it);

            // ---- phase 2: gated_norm + quant + ssm_out grouped-int8 GEMV ---
            if (grp < kOutWgs) {
                const i8_grp_seg S = s4;
                for (int hd = sg; hd < kHeads; hd += RB) {
                    const int base = hd * kHeadDim;
                    float ss = 0.f;
#pragma unroll
                    for (int i = 0; i < kGph; i++) {
                        const float v = attn_out[base + lane + 32 * i];
                        ss += v * v;
                    }
                    const float inv = 1.0f / sycl::sqrt(sg_sum(ss, sgg) / (float)kHeadDim + eps);
#pragma unroll
                    for (int i = 0; i < kGph; i++) {
                        const int d = lane + 32 * i;
                        const float zv = z[base + d];
                        const float v = attn_out[base + d] * inv * norm_w[d]
                                        * (sigmoid_gate ? sigmoid_f(zv) : silu_f(zv));
                        const float mx = reduce_over_group(sgg, sycl::fabs(v), sycl::maximum<float>());
                        const float sc = mx > 0.f ? mx / 127.0f : 1.0f;
                        const float invs = 1.0f / sc;
                        const int qi = (int)sycl::round(v * invs);
                        const int8_t qv = (int8_t)sycl::max(-127, sycl::min(127, qi));
                        const int g = hd * kGph + i;
                        if (lane == 0) {
                            sycl::half hsc(sc);
                            uint16_t bits;
                            __builtin_memcpy((void *)&bits, &hsc, sizeof(bits));
                            asa_s[g] = bits;
                        }
                        xq_b[g * 32 + lane] = qv;
                    }
                }
                sycl::group_barrier(it.get_group());
                const int row = grp * RB + sg;
                if (row < S.n_rows) {
                    const int8_t * wrow = S.w8 + (size_t)row * kK2;
                    float acc = 0.f;
                    for (int g = lane; g < ng2; g += 32) {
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
                        const float ma = q4_h2f(S.wsc[(size_t)g * S.n_rows + row]);
                        acc += q4_h2f(asa_s[g]) * ma * (float)qd;
                    }
                    const float tot = reduce_over_group(sgg, acc, sycl::plus<float>());
                    if (lane == 0) {
                        float v = S.alpha * tot;
                        if (S.residual) {
                            v += S.residual[row];
                        }
                        S.out[row] = v;
                    }
                }
            }
        });
    });
}

template <bool DO_CONV>
static bool q4_gdn_mega_dispatch(queue & q, const i8_grp_seg * segs, const float * x, int K, const step_info * info,
                                 float * conv_state, const float * conv_w, float * conv_out, int conv_dim,
                                 pc_snap snap, const float * dt_bias, const float * ssm_a, float * pre_bt,
                                 float * pre_g, float * state, float * attn_out, float scale, const float * z,
                                 const float * norm_w, float eps, bool sigmoid_gate, uint32_t * bar, int grid_wgs) {
    if (!segs || !info || !conv_out || !pre_bt || !pre_g || !state || !attn_out || !z || !norm_w || !bar) {
        return false;
    }
    if (!q4_gdn_mega_geom_ok(K, conv_dim)) {
        return false;
    }
    const i8_grp_seg &so = segs[4];
    if (!so.w8 || !so.wsc || !so.out || so.n_rows != 2048) {
        return false;
    }
    if constexpr (DO_CONV) {
        if (!x || !conv_state || !conv_w || !dt_bias || !ssm_a || K != 2048) {
            return false;
        }
        for (int i = 0; i < 4; i++) {
            const int want = i == 0 ? 8192 : (i == 1 ? 4096 : 32);
            if (!segs[i].w8 || !segs[i].wsc || !segs[i].out || segs[i].n_rows != want
                || segs[i].out_stride != want) {
                return false;
            }
        }
    }
    const si::dev::profile & dp = si::dev::for_queue(q);
    const int want_wg = grid_wgs == 128 ? 512 : 1024;
    if (si::dev::wg_clamped_for_queue(q, want_wg) < want_wg) {
        return false;
    }
    if ((size_t)(4096 + 256 + 1024 + 8) > (size_t)dp.slm.budget_bytes) {
        return false;
    }
    const int ng_a = K / 32;
    i8_grp_seg p0{}, p1{}, p2{}, p3{};
    if constexpr (DO_CONV) {
        p0 = segs[0];
        p1 = segs[1];
        p2 = segs[2];
        p3 = segs[3];
    }
    if (grid_wgs == 64) {
        q4_gdn_mega_impl<DO_CONV, 64, 32>(q, p0, p1, p2, p3, so, x, K, ng_a, 128, info, conv_state, conv_w, conv_out,
                                          conv_dim, snap, dt_bias, ssm_a, pre_bt, pre_g, state, attn_out, scale, z,
                                          norm_w, eps, sigmoid_gate, bar);
    } else if (grid_wgs == 128) {
        q4_gdn_mega_impl<DO_CONV, 128, 16>(q, p0, p1, p2, p3, so, x, K, ng_a, 128, info, conv_state, conv_w, conv_out,
                                           conv_dim, snap, dt_bias, ssm_a, pre_bt, pre_g, state, attn_out, scale, z,
                                           norm_w, eps, sigmoid_gate, bar);
    } else if (grid_wgs == 129) {
        q4_gdn_mega_impl<DO_CONV, 128, 32>(q, p0, p1, p2, p3, so, x, K, ng_a, 128, info, conv_state, conv_w, conv_out,
                                           conv_dim, snap, dt_bias, ssm_a, pre_bt, pre_g, state, attn_out, scale, z,
                                           norm_w, eps, sigmoid_gate, bar);
    } else {
        return false;
    }
    return true;
}

bool q4_gdn_mega_launch(queue & q, const i8_grp_seg * segs, const float * x, int K, const step_info * info,
                        float * conv_state, const float * conv_w, float * conv_out, int conv_dim, pc_snap snap,
                        const float * dt_bias, const float * ssm_a, float * pre_bt, float * pre_g, float * state,
                        float * attn_out, float scale, const float * z, const float * norm_w, float eps,
                        bool sigmoid_gate, uint32_t * bar, int grid_wgs) {
    return q4_gdn_mega_dispatch<true>(q, segs, x, K, info, conv_state, conv_w, conv_out, conv_dim, snap, dt_bias,
                                      ssm_a, pre_bt, pre_g, state, attn_out, scale, z, norm_w, eps, sigmoid_gate, bar,
                                      grid_wgs);
}

bool q4_gdn_recur_gn_launch(queue & q, const i8_grp_seg & out_seg, const float * conv_out, int conv_dim,
                            const step_info * info, const float * pre_bt, const float * pre_g, float * state,
                            float * attn_out, float scale, const float * z, const float * norm_w, float eps,
                            bool sigmoid_gate, uint32_t * bar, int grid_wgs) {
    i8_grp_seg segs[5] = {};
    segs[4] = out_seg;
    // DO_CONV=false reuses the pre_bt/pre_g the separate stage-A launch wrote.
    return q4_gdn_mega_dispatch<false>(q, segs, nullptr, 2048, info, nullptr, nullptr, const_cast<float *>(conv_out),
                                       conv_dim, {}, nullptr, nullptr, const_cast<float *>(pre_bt),
                                       const_cast<float *>(pre_g), state, attn_out, scale, z, norm_w, eps,
                                       sigmoid_gate, bar, grid_wgs);
}

} // namespace si
