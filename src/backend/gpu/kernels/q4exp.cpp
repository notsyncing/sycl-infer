// qwen4exp additions: hyper-connection mixing and the token-side helpers.
// These are the only new per-layer kernels: GDN, attention and the GEMVs all
// use the existing launchers.
#include "kernels.h"
#include "kernel_utils.h"
#include "dp4a.h"
#include "gguf.h"
#include "common/env.h"
#include "device/device_profile.h"
#include <stdexcept>

namespace si {

using namespace sycl;
using namespace si::kd;

namespace {

// One workgroup per (token, stream).  n_embd is 2560 on the reference model.
template <int WG>
static sycl::event hc_norm_impl(queue & q, const float * x, const float * w, float * out, int n_tok, int n_embd, int hc,
                                float eps) {
    constexpr int NSG = WG / 32;
    return q.submit([&](handler & h) {
        local_accessor<float, 1> red(NSG, h);
        h.parallel_for(nd_range<1>((size_t)n_tok * hc * WG, WG), [=](nd_item<1> it) {
            const int j = it.get_group(0);
            const int i = j / hc;
            const int s = j % hc;
            const int tid = it.get_local_id(0);
            const sub_group sg = it.get_sub_group();
            const float * xr = x + ((size_t)i * hc + s) * n_embd;
            const float * g = w + (size_t)s * n_embd;
            float * orow = out + ((size_t)i * hc + s) * n_embd;
            float ss = 0.f;
            for (int k = tid; k < n_embd; k += WG) {
                ss += xr[k] * xr[k];
            }
            ss = reduce_over_group(sg, ss, plus<float>());
            const int sgl = (int)sg.get_local_linear_id();
            const int sgi = (int)sg.get_group_linear_id();
            if (sgl == 0) {
                red[sgi] = ss;
            }
            sycl::group_barrier(it.get_group());
            // Every sub-group reduces the 32 partial sums itself (same tree as
            // the baseline's sub-group-0 pass): one barrier instead of two.
            float tot = (sgl < NSG && sgl < 32) ? red[sgl] : 0.f;
            tot = reduce_over_group(sg, tot, plus<float>());
            const float scale = 1.0f / sycl::sqrt(tot / n_embd + eps);
            for (int k = tid; k < n_embd; k += WG) {
                orow[k] = xr[k] * scale * g[k];
            }
        });
    });
}

template <int WG>
static sycl::event hc_combine_norm_impl(queue & q, float * residual, const float * block_out, const float * inject,
                                        const float * w, float * out, int n_tok, int n_embd, int hc, float eps) {
    constexpr int NSG = WG / 32;
    return q.submit([&](handler & h) {
        local_accessor<float, 1> red(NSG, h);
        h.parallel_for(nd_range<1>((size_t)n_tok * hc * WG, WG), [=](nd_item<1> it) {
            const int j = it.get_group(0);
            const int i = j / hc;
            const int s = j % hc;
            const int tid = it.get_local_id(0);
            const sub_group sg = it.get_sub_group();
            float * rr = residual + ((size_t)i * hc + s) * n_embd;
            const float * br = block_out + (size_t)i * n_embd;
            const float wgt = 2.0f * sigmoid_f(inject[(size_t)i * hc + s] / (float)hc);
            const float * g = w + (size_t)s * n_embd;
            float * orow = out + ((size_t)i * hc + s) * n_embd;
            float ss = 0.f;
            for (int k = tid; k < n_embd; k += WG) {
                const float v = rr[k] + br[k] * wgt;
                rr[k] = v;
                ss += v * v;
            }
            ss = reduce_over_group(sg, ss, plus<float>());
            const int sgl = (int)sg.get_local_linear_id();
            const int sgi = (int)sg.get_group_linear_id();
            if (sgl == 0) {
                red[sgi] = ss;
            }
            sycl::group_barrier(it.get_group());
            float tot = (sgl < NSG && sgl < 32) ? red[sgl] : 0.f;
            tot = reduce_over_group(sg, tot, plus<float>());
            const float scale = 1.0f / sycl::sqrt(tot / n_embd + eps);
            for (int k = tid; k < n_embd; k += WG) {
                orow[k] = rr[k] * scale * g[k];
            }
        });
    });
}

// Compile-time geometry copy of hc_combine_norm_impl<256> for the 35B decode
// (n_embd 2048, hc 4): the same per-thread k stride, sub-group tree and SLM
// reduction.  The first pass deliberately keeps the runtime-order loop: a
// #pragma unroll there let AOT acm-g10 contract/reassociate the ss += x*x chain
// into a 1-ulp different sum (measured max|d| 4.8e-7 at n_tok 512, out_bad 93148),
// whereas unrolling only the final store loop is bit-identical.  The constant
// bound still removes the runtime loop comparison and pointer math.
template <int WG, int NEMBD, int HC_T>
static sycl::event hc_combine_norm_fixed_impl(queue & q, float * residual, const float * block_out, const float * inject,
                                              const float * w, float * out, int n_tok, float eps) {
    constexpr int NSG = WG / 32;
    constexpr int ITERS = NEMBD / WG;
    return q.submit([&](handler & h) {
        local_accessor<float, 1> red(NSG, h);
        h.parallel_for(nd_range<1>((size_t)n_tok * HC_T * WG, WG), [=](nd_item<1> it) {
            const int j = it.get_group(0);
            const int i = j / HC_T;
            const int s = j % HC_T;
            const int tid = (int)it.get_local_id(0);
            const sub_group sg = it.get_sub_group();
            float * rr = residual + ((size_t)i * HC_T + s) * NEMBD;
            const float * br = block_out + (size_t)i * NEMBD;
            const float wgt = 2.0f * sigmoid_f(inject[(size_t)i * HC_T + s] / (float)HC_T);
            const float * g = w + (size_t)s * NEMBD;
            float * orow = out + ((size_t)i * HC_T + s) * NEMBD;
            float ss = 0.f;
            for (int k = tid; k < NEMBD; k += WG) {
                const float x = rr[k] + br[k] * wgt;
                rr[k] = x;
                ss += x * x;
            }
            ss = reduce_over_group(sg, ss, plus<float>());
            const int sgl = (int)sg.get_local_linear_id();
            const int sgi = (int)sg.get_group_linear_id();
            if (sgl == 0) {
                red[sgi] = ss;
            }
            sycl::group_barrier(it.get_group());
            float tot = (sgl < NSG && sgl < 32) ? red[sgl] : 0.f;
            tot = reduce_over_group(sg, tot, plus<float>());
            const float scale = 1.0f / sycl::sqrt(tot / (float)NEMBD + eps);
#pragma unroll
            for (int it = 0; it < ITERS; it++) {
                const int k = tid + it * WG;
                orow[k] = rr[k] * scale * g[k];
            }
        });
    });
}

// Fixed-geometry combine + norm + grouped-int8 activation quantizer: the same
// math and reduction order as hc_combine_norm_fixed_impl above, and in the
// same final store pass each sub-group (which already holds one 32-value
// group of one stream) computes the group max, f16 scale and int8 values that
// i8_grp_quant_gemv_fast_impl's phase 1 would compute from the normalized xn.
// The max is exact (order independent) and round/clamp/f16 conversion are
// elementwise, so xq/asa are bit-identical to combine_norm + quantizer.
template <int WG, int NEMBD, int HC_T, bool WRITE_XN = true, bool INJ = false>
static sycl::event hc_combine_norm_quant_fixed_impl(queue & q, float * residual, const float * block_out,
                                                    const float * inject, const float * w, float * out, int8_t * xq,
                                                    uint16_t * asa, int n_tok, float eps, float * scale_out = nullptr,
                                                    const float * next_inject = nullptr,
                                                    float * inj_part = nullptr) {
    constexpr int NSG = WG / 32;
    constexpr int ITERS = NEMBD / WG;
    return q.submit([&](handler & h) {
        local_accessor<float, 1> red(NSG, h);
        local_accessor<float, 1> red_inj(INJ ? (size_t)4 * NSG : 1, h);
        h.parallel_for(nd_range<1>((size_t)n_tok * HC_T * WG, WG),
                       [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int g0 = (int)it.get_group(0);
            const int i = g0 / HC_T;
            const int s = g0 % HC_T;
            const int tid = (int)it.get_local_id(0);
            const sub_group sg = it.get_sub_group();
            const int lane = (int)sg.get_local_linear_id();
            const int sgi = (int)sg.get_group_linear_id();
            float * rr = residual + ((size_t)i * HC_T + s) * NEMBD;
            const float * br = block_out + (size_t)i * NEMBD;
            const float wgt = 2.0f * si::kd::sigmoid_f(inject[(size_t)i * HC_T + s] / (float)HC_T);
            const float * g = w + (size_t)s * NEMBD;
            float * orow = nullptr;
            if constexpr (WRITE_XN) {
                orow = out + ((size_t)i * HC_T + s) * NEMBD;
            }
            float ss = 0.f;
            float gv[ITERS];
            float ai0 = 0.f, ai1 = 0.f, ai2 = 0.f, ai3 = 0.f;
            if constexpr (INJ) {
                for (int iter = 0; iter < ITERS; iter++) {
                    const int k = tid + iter * WG;
                    const float x = rr[k] + br[k] * wgt;
                    rr[k] = x;
                    ss += x * x;
                    const float gk = g[k];
                    gv[iter] = gk;
                    const float4 wv = *reinterpret_cast<const float4 *>(
                            next_inject + 4 * ((size_t)s * NEMBD + (size_t)k));
                    const float xg = x * gk;
                    ai0 += xg * wv.x();
                    ai1 += xg * wv.y();
                    ai2 += xg * wv.z();
                    ai3 += xg * wv.w();
                }
            } else {
                for (int k = tid; k < NEMBD; k += WG) {
                    const float x = rr[k] + br[k] * wgt;
                    rr[k] = x;
                    ss += x * x;
                }
            }
            ss = reduce_over_group(sg, ss, plus<float>());
            if constexpr (INJ) {
                ai0 = reduce_over_group(sg, ai0, plus<float>());
                ai1 = reduce_over_group(sg, ai1, plus<float>());
                ai2 = reduce_over_group(sg, ai2, plus<float>());
                ai3 = reduce_over_group(sg, ai3, plus<float>());
            }
            if (lane == 0) {
                red[sgi] = ss;
                if constexpr (INJ) {
                    red_inj[(size_t)0 * NSG + sgi] = ai0;
                    red_inj[(size_t)1 * NSG + sgi] = ai1;
                    red_inj[(size_t)2 * NSG + sgi] = ai2;
                    red_inj[(size_t)3 * NSG + sgi] = ai3;
                }
            }
            sycl::group_barrier(it.get_group());
            float tot = (lane < NSG && lane < 32) ? red[lane] : 0.f;
            tot = reduce_over_group(sg, tot, plus<float>());
            const float scale = 1.0f / sycl::sqrt(tot / (float)NEMBD + eps);
            if constexpr (!WRITE_XN) {
                if (tid == 0) {
                    scale_out[g0] = scale;
                }
            }
            if constexpr (INJ) {
                if (tid < HC_T) {
                    float sum = 0.f;
                    for (int j = 0; j < NSG; j++) {
                        sum += red_inj[(size_t)tid * NSG + j];
                    }
                    inj_part[((size_t)i * HC_T + (size_t)tid) * HC_T + (size_t)s] = sum * scale;
                }
            }
            int8_t * xqr = xq + ((size_t)i * HC_T + s) * NEMBD;
            uint16_t * asar = asa + ((size_t)i * HC_T + s) * (NEMBD / 32);
#pragma unroll
            for (int iter = 0; iter < ITERS; iter++) {
                const int k = tid + iter * WG;
                float gk;
                if constexpr (INJ) {
                    gk = gv[iter];
                } else {
                    gk = g[k];
                }
                const float val = rr[k] * scale * gk;
                if constexpr (WRITE_XN) {
                    orow[k] = val;
                }
                const float mx = reduce_over_group(sg, sycl::fabs(val), sycl::maximum<float>());
                const float sc = mx > 0.f ? mx / 127.0f : 1.0f;
                const float inv = 1.0f / sc;
                const int qi = (int)sycl::round(val * inv);
                const int8_t qv = (int8_t)sycl::max(-127, sycl::min(127, qi));
                xqr[k] = qv;
                if (lane == 0) {
                    sycl::half hsc(sc);
                    uint16_t bits;
                    __builtin_memcpy((void *)&bits, &hsc, sizeof(bits));
                    asar[sgi + iter * NSG] = bits;
                }
            }
        });
    });
}

static inline float q4_h2f(uint16_t h) {
    sycl::half x;
    __builtin_memcpy((void *)&x, &h, sizeof(x));
    return (float)x;
}

template <uint32_t GT>
static inline float hc_gate_rd(const char * p, int k) {
    if constexpr (GT == GGML_TYPE_F32) {
        return ((const float *)p)[k];
    } else if constexpr (GT == GGML_TYPE_F16) {
        return fast_h2f(((const uint16_t *)p)[k]);
    } else {
        const uint32_t b = (uint32_t)(((const uint16_t *)p)[k]) << 16;
        float f;
        __builtin_memcpy(&f, &b, sizeof(f));
        return f;
    }
}

template <uint32_t GT>
static void moe_reduce_gate_combine_impl(queue & q, const float * acc, const float * wts, int top_k, int n_tok,
                                         int n_embd, const char * gate, const float * mixed, int x_stride,
                                         const float * shared, int sh_stride, const float * inject, int hc,
                                         float * residual, float * block_out, int out_stride, bool prefetch,
                                         bool acc_pref, const float * sgate_pre) {
    const int n_eb = (n_embd + 255) / 256;
    q.submit([&](handler & h) {
        local_accessor<float, 1> red(1, h);
        h.parallel_for(nd_range<1>((size_t)n_tok * n_eb * 256, 256),
                         [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int tid = (int)it.get_local_id(0);
            const int g = (int)it.get_group(0);
            const int t = g / n_eb;
            const int e = (g - t * n_eb) * 256 + tid;
            if (sgate_pre) {
                if (tid == 0) {
                    red[0] = sigmoid_f(sgate_pre[t]);
                }
            } else if (tid < 32) {
                if (gate) {
                    const float * xr = mixed + (size_t)t * (size_t)x_stride;
                    float a = 0.f;
                    const int lane = tid;
                    if (prefetch) {
                        int k = lane;
                        for (; k + 7 * 32 < n_embd; k += 8 * 32) {
                            const float g0 = hc_gate_rd<GT>(gate, k);
                            const float g1 = hc_gate_rd<GT>(gate, k + 32);
                            const float g2 = hc_gate_rd<GT>(gate, k + 64);
                            const float g3 = hc_gate_rd<GT>(gate, k + 96);
                            const float g4 = hc_gate_rd<GT>(gate, k + 128);
                            const float g5 = hc_gate_rd<GT>(gate, k + 160);
                            const float g6 = hc_gate_rd<GT>(gate, k + 192);
                            const float g7 = hc_gate_rd<GT>(gate, k + 224);
                            const float x0 = xr[k], x1 = xr[k + 32], x2 = xr[k + 64], x3 = xr[k + 96];
                            const float x4 = xr[k + 128], x5 = xr[k + 160], x6 = xr[k + 192], x7 = xr[k + 224];
                            a += g0 * x0;
                            a += g1 * x1;
                            a += g2 * x2;
                            a += g3 * x3;
                            a += g4 * x4;
                            a += g5 * x5;
                            a += g6 * x6;
                            a += g7 * x7;
                        }
                        for (; k < n_embd; k += 32) {
                            a += hc_gate_rd<GT>(gate, k) * xr[k];
                        }
                    } else {
                        for (int k = lane; k < n_embd; k += 32) {
                            a += hc_gate_rd<GT>(gate, k) * xr[k];
                        }
                    }
                    a = reduce_over_group(it.get_sub_group(), a, plus<float>());
                    if (lane == 0) {
                        red[0] = sigmoid_f(a);
                    }
                } else if (tid == 0) {
                    red[0] = 1.f;
                }
            }
            sycl::group_barrier(it.get_group());
            if (e >= n_embd) {
                return;
            }
            float a = 0.f;
            if (acc_pref && top_k >= 8) {
                int j = 0;
                for (; j + 8 <= top_k; j += 8) {
                    const size_t p0 = (size_t)t * top_k + j;
                    const float w0 = wts[p0], w1 = wts[p0 + 1], w2 = wts[p0 + 2], w3 = wts[p0 + 3];
                    const float w4 = wts[p0 + 4], w5 = wts[p0 + 5], w6 = wts[p0 + 6], w7 = wts[p0 + 7];
                    const size_t be = (size_t)n_embd;
                    const float a0 = acc[p0 * be + e], a1 = acc[(p0 + 1) * be + e];
                    const float a2 = acc[(p0 + 2) * be + e], a3 = acc[(p0 + 3) * be + e];
                    const float a4 = acc[(p0 + 4) * be + e], a5 = acc[(p0 + 5) * be + e];
                    const float a6 = acc[(p0 + 6) * be + e], a7 = acc[(p0 + 7) * be + e];
                    a += w0 * a0;
                    a += w1 * a1;
                    a += w2 * a2;
                    a += w3 * a3;
                    a += w4 * a4;
                    a += w5 * a5;
                    a += w6 * a6;
                    a += w7 * a7;
                }
                for (; j < top_k; j++) {
                    const size_t pr = (size_t)t * top_k + j;
                    a += wts[pr] * acc[pr * (size_t)n_embd + e];
                }
            } else {
                for (int j = 0; j < top_k; j++) {
                    const size_t pr = (size_t)t * top_k + j;
                    a += wts[pr] * acc[pr * (size_t)n_embd + e];
                }
            }
            const float gsc = red[0];
            const float* srow = shared + (size_t)t * (size_t)sh_stride;
            const float v = a + gsc * srow[e];
            if (block_out) {
                block_out[(size_t)t * out_stride + e] = v;
            }
            if (residual) {
                for (int s = 0; s < hc; s++) {
                    const float wgt = 2.0f * sigmoid_f(inject[(size_t)t * hc + s] / (float)hc);
                    residual[((size_t)t * hc + s) * n_embd + e] += v * wgt;
                }
            }
        });
    });
}


template <uint32_t GT>
static void moe_reduce_gate_combine_shdn_impl(queue & q, const float * acc, const float * wts, int top_k, int n_tok,
                                              int n_embd, const char * gate, const float * mixed, int x_stride,
                                              const float * sh_h, const float * sh_up, int sh_stride, int sh_K, int sh_N,
                                              const int8_t * sh_w8, const uint16_t * sh_wsc, const float * inject,
                                              int hc, float * residual, float * block_out, int out_stride,
                                              bool prefetch, bool acc_pref, const float * sgate_pre) {
    constexpr int RB = 16;
    constexpr int WG = RB * 32;
    const int ng = sh_K / 32;
    const int n_cb = (n_embd + RB - 1) / RB;
    q.submit([&](handler & h) {
        local_accessor<int, 1> xq_s((size_t)sh_K / 4, h);
        local_accessor<uint16_t, 1> asa_s((size_t)ng, h);
        local_accessor<float, 1> xs_s((size_t)ng, h);
        local_accessor<uint16_t, 1> meta((size_t)RB * (size_t)ng, h);
        local_accessor<float, 1> red(1, h);
        h.parallel_for(nd_range<1>((size_t)n_tok * (size_t)n_cb * WG, WG),
                       [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int lid = (int)it.get_local_id(0);
            const int sg = lid / 32;
            const int lane = lid % 32;
            const int g = (int)it.get_group(0);
            const int t = g / n_cb;
            const int cb = g - t * n_cb;
            const int ebase = cb * RB;
            const int row = ebase + sg;
            // shared gate scalar (same computation as the original tail)
            if (sgate_pre) {
                if (lid == 0) {
                    red[0] = sigmoid_f(sgate_pre[t]);
                }
            } else if (lid < 32) {
                if (gate) {
                    const float * xr = mixed + (size_t)t * (size_t)x_stride;
                    float a = 0.f;
                    const int lane0 = lid;
                    if (prefetch) {
                        int k = lane0;
                        for (; k + 7 * 32 < n_embd; k += 8 * 32) {
                            const float g0 = hc_gate_rd<GT>(gate, k);
                            const float g1 = hc_gate_rd<GT>(gate, k + 32);
                            const float g2 = hc_gate_rd<GT>(gate, k + 64);
                            const float g3 = hc_gate_rd<GT>(gate, k + 96);
                            const float g4 = hc_gate_rd<GT>(gate, k + 128);
                            const float g5 = hc_gate_rd<GT>(gate, k + 160);
                            const float g6 = hc_gate_rd<GT>(gate, k + 192);
                            const float g7 = hc_gate_rd<GT>(gate, k + 224);
                            const float x0 = xr[k], x1 = xr[k + 32], x2 = xr[k + 64], x3 = xr[k + 96];
                            const float x4 = xr[k + 128], x5 = xr[k + 160], x6 = xr[k + 192], x7 = xr[k + 224];
                            a += g0 * x0;
                            a += g1 * x1;
                            a += g2 * x2;
                            a += g3 * x3;
                            a += g4 * x4;
                            a += g5 * x5;
                            a += g6 * x6;
                            a += g7 * x7;
                        }
                        for (; k < n_embd; k += 32) {
                            a += hc_gate_rd<GT>(gate, k) * xr[k];
                        }
                    } else {
                        for (int k = lane0; k < n_embd; k += 32) {
                            a += hc_gate_rd<GT>(gate, k) * xr[k];
                        }
                    }
                    a = reduce_over_group(it.get_sub_group(), a, plus<float>());
                    if (lane0 == 0) {
                        red[0] = sigmoid_f(a);
                    }
                } else if (lid == 0) {
                    red[0] = 1.f;
                }
            }
            // phase 1: quantize the shared hidden (gate*up) exactly as
            // i8_grp_quant_gemv_impl<16> does.
            int8_t * xq_b = reinterpret_cast<int8_t *>(xq_s.get_multi_ptr<sycl::access::decorated::no>().get());
            const float * x = sh_h + (size_t)t * (size_t)sh_stride;
            const float * up = sh_up ? (sh_up + (size_t)t * (size_t)sh_stride) : nullptr;
            for (int gg = sg; gg < ng; gg += RB) {
                const int idx = gg * 32 + lane;
                float v = x[idx];
                if (up) {
                    v = silu_f(v) * up[idx];
                }
                const float mx = reduce_over_group(it.get_sub_group(), sycl::fabs(v), sycl::maximum<float>());
                const float sc = mx > 0.f ? mx / 127.0f : 1.0f;
                const float inv = 1.0f / sc;
                const int qi = (int)sycl::round(v * inv);
                const int8_t qv = (int8_t)sycl::max(-127, sycl::min(127, qi));
                const int gsum = reduce_over_group(it.get_sub_group(), (int)qv, sycl::plus<int>());
                if (lane == 0) {
                    sycl::half hsc(sc);
                    uint16_t bits;
                    __builtin_memcpy((void *)&bits, &hsc, sizeof(bits));
                    asa_s[gg] = bits;
                    xs_s[gg] = (float)gsum;
                }
                xq_b[idx] = qv;
            }
            sycl::group_barrier(it.get_group());
            // phase 2: this workgroup's row tile's weight scales
            for (int i = lid; i < RB * ng; i += WG) {
                const int gg = i / RB;
                const int rr = i % RB;
                const int rn = ebase + rr;
                meta[i] = (rn < sh_N) ? sh_wsc[(size_t)gg * sh_N + rn] : (uint16_t)0;
            }
            sycl::group_barrier(it.get_group());
            if (row >= sh_N) {
                return;
            }
            // shared down row = one warp (the original i8_grp_gemv_impl loop)
            const int8_t * wrow = sh_w8 + (size_t)row * sh_K;
            float acc_sh = 0.f;
            for (int gg = lane; gg < ng; gg += 32) {
                const uint4 w0 = *reinterpret_cast<const uint4 *>(wrow + (size_t)gg * 32);
                const uint4 w1 = *reinterpret_cast<const uint4 *>(wrow + (size_t)gg * 32 + 16);
                const int * xp = xq_s.get_multi_ptr<sycl::access::decorated::no>().get() + (size_t)gg * 8;
                int32_t qd = 0;
                qd = dp4a_s8u8(xp[0], w0.x() ^ 0x80808080u, qd);
                qd = dp4a_s8u8(xp[1], w0.y() ^ 0x80808080u, qd);
                qd = dp4a_s8u8(xp[2], w0.z() ^ 0x80808080u, qd);
                qd = dp4a_s8u8(xp[3], w0.w() ^ 0x80808080u, qd);
                qd = dp4a_s8u8(xp[4], w1.x() ^ 0x80808080u, qd);
                qd = dp4a_s8u8(xp[5], w1.y() ^ 0x80808080u, qd);
                qd = dp4a_s8u8(xp[6], w1.z() ^ 0x80808080u, qd);
                qd = dp4a_s8u8(xp[7], w1.w() ^ 0x80808080u, qd);
                qd -= 128 * (int32_t)xs_s[gg];
                acc_sh += q4_h2f(asa_s[gg]) * q4_h2f(meta[(size_t)gg * RB + sg]) * (float)qd;
            }
            const float tot = reduce_over_group(it.get_sub_group(), acc_sh, plus<float>());
            if (lane == 0) {
                const int e = row;
                float a = 0.f;
                if (acc_pref && top_k >= 8) {
                    int j = 0;
                    for (; j + 8 <= top_k; j += 8) {
                        const size_t p0 = (size_t)t * top_k + j;
                        const float w0 = wts[p0], w1 = wts[p0 + 1], w2 = wts[p0 + 2], w3 = wts[p0 + 3];
                        const float w4 = wts[p0 + 4], w5 = wts[p0 + 5], w6 = wts[p0 + 6], w7 = wts[p0 + 7];
                        const size_t be = (size_t)n_embd;
                        const float a0 = acc[p0 * be + e], a1 = acc[(p0 + 1) * be + e];
                        const float a2 = acc[(p0 + 2) * be + e], a3 = acc[(p0 + 3) * be + e];
                        const float a4 = acc[(p0 + 4) * be + e], a5 = acc[(p0 + 5) * be + e];
                        const float a6 = acc[(p0 + 6) * be + e], a7 = acc[(p0 + 7) * be + e];
                        a += w0 * a0;
                        a += w1 * a1;
                        a += w2 * a2;
                        a += w3 * a3;
                        a += w4 * a4;
                        a += w5 * a5;
                        a += w6 * a6;
                        a += w7 * a7;
                    }
                    for (; j < top_k; j++) {
                        const size_t pr = (size_t)t * top_k + j;
                        a += wts[pr] * acc[pr * (size_t)n_embd + e];
                    }
                } else {
                    for (int j = 0; j < top_k; j++) {
                        const size_t pr = (size_t)t * top_k + j;
                        a += wts[pr] * acc[pr * (size_t)n_embd + e];
                    }
                }
                const float gsc = red[0];
                const float v = a + gsc * tot;
                if (block_out) {
                    block_out[(size_t)t * out_stride + e] = v;
                }
                if (residual) {
                    for (int s = 0; s < hc; s++) {
                        const float wgt = 2.0f * sigmoid_f(inject[(size_t)t * hc + s] / (float)hc);
                        residual[((size_t)t * hc + s) * n_embd + e] += v * wgt;
                    }
                }
            }
        });
    });
}

} // namespace

sycl::event q4_hc_combine_norm_launch(queue & q, float * residual, const float * block_out, const float * inject,
                                      const float * norm_w, float * out, int n_tok, int n_embd, int hc, float eps) {
    const si::dev::profile & hdp = si::dev::for_queue(q);
    const bool hcn_fast = si::dev::profile_flag(q, "PF_Q4_HCN_FAST", hdp.decode.hcn_fast != 0);
    // Work-group width is a per-card tuning (profile shape.hc_combine_wg,
    // PF_Q4_HCN_WG for an A/B) clamped to the device's actual maximum.  The
    // fixed 35B geometry keeps its unrolled store loop for all three widths;
    // the first pass is deliberately not unrolled (see the comment above).
    const int want = si::dev::wg_clamped_for_queue(
            q, si::dev::profile_int(q, "PF_Q4_HCN_WG", hdp.shape.hc_combine_wg));
    if (n_embd == 2048 && hc == 4 && hcn_fast) {
        if (want >= 1024) {
            return hc_combine_norm_fixed_impl<1024, 2048, 4>(q, residual, block_out, inject, norm_w, out, n_tok, eps);
        }
        if (want >= 512) {
            return hc_combine_norm_fixed_impl<512, 2048, 4>(q, residual, block_out, inject, norm_w, out, n_tok, eps);
        }
        return hc_combine_norm_fixed_impl<256, 2048, 4>(q, residual, block_out, inject, norm_w, out, n_tok, eps);
    }
    if (want >= 1024) {
        return hc_combine_norm_impl<1024>(q, residual, block_out, inject, norm_w, out, n_tok, n_embd, hc, eps);
    }
    if (want >= 512) {
        return hc_combine_norm_impl<512>(q, residual, block_out, inject, norm_w, out, n_tok, n_embd, hc, eps);
    }
    return hc_combine_norm_impl<256>(q, residual, block_out, inject, norm_w, out, n_tok, n_embd, hc, eps);
}

static inline float hc_up_h2f(uint16_t h);

sycl::event q4_hc_combine_norm_quant_launch(queue & q, float * residual, const float * block_out, const float * inject,
                                            const float * norm_w, float * out, int8_t * xq, uint16_t * asa, int n_tok,
                                            int n_embd, int hc, float eps) {
    const si::dev::profile & hdp = si::dev::for_queue(q);
    const int want = si::dev::wg_clamped_for_queue(
            q, si::dev::profile_int(q, "PF_Q4_HCN_WG", hdp.shape.hc_combine_wg));
    if (n_embd == 2048 && hc == 4) {
        if (want >= 1024) {
            return hc_combine_norm_quant_fixed_impl<1024, 2048, 4>(q, residual, block_out, inject, norm_w, out, xq, asa,
                                                                   n_tok, eps);
        }
        if (want >= 512) {
            return hc_combine_norm_quant_fixed_impl<512, 2048, 4>(q, residual, block_out, inject, norm_w, out, xq, asa,
                                                                  n_tok, eps);
        }
        return hc_combine_norm_quant_fixed_impl<256, 2048, 4>(q, residual, block_out, inject, norm_w, out, xq, asa,
                                                              n_tok, eps);
    }
    // Other geometry: no quantized form; the caller gates on the fixed shape.
    return q4_hc_combine_norm_launch(q, residual, block_out, inject, norm_w, out, n_tok, n_embd, hc, eps);
}

// Same combine + grouped-int8 quantizer, but skips writing the normalized xn
// and instead stores the per-(token, stream) RMS scale in `scale`; the HC
// inject/mix step reconstructs xn as (residual * scale) * norm_w.  Saves the
// 32 KiB/token xn write (the largest single store in combine) on the prefill
// geometry.  The residual, xq and asa outputs are bit-identical to
// q4_hc_combine_norm_quant_launch.  Caller gates n_embd == 2048, hc == 4.
bool q4_hc_combine_norm_quant_nox_inj_ok(queue & q) {
    const si::dev::profile & hdp = si::dev::for_queue(q);
    const int want = si::dev::wg_clamped_for_queue(
            q, si::dev::profile_int(q, "PF_Q4_HCN_WG", hdp.shape.hc_combine_wg));
    return want >= 1024;
}

sycl::event q4_hc_combine_norm_quant_nox_launch(queue & q, float * residual, const float * block_out,
                                                const float * inject, const float * norm_w, int8_t * xq,
                                                uint16_t * asa, float * scale, int n_tok, int n_embd, int hc,
                                                float eps, const float * next_inject, float * inj_part) {
    const si::dev::profile & hdp = si::dev::for_queue(q);
    const int want = si::dev::wg_clamped_for_queue(
            q, si::dev::profile_int(q, "PF_Q4_HCN_WG", hdp.shape.hc_combine_wg));
    if (n_embd != 2048 || hc != 4) {
        throw std::runtime_error("q4_hc_combine_norm_quant_nox_launch: unsupported geometry");
    }
    if (want >= 1024) {
        if (next_inject && inj_part) {
            return hc_combine_norm_quant_fixed_impl<1024, 2048, 4, false, true>(
                    q, residual, block_out, inject, norm_w, nullptr, xq, asa, n_tok, eps, scale, next_inject,
                    inj_part);
        }
        return hc_combine_norm_quant_fixed_impl<1024, 2048, 4, false>(q, residual, block_out, inject, norm_w, nullptr,
                                                                      xq, asa, n_tok, eps, scale);
    }
    if (want >= 512) {
        return hc_combine_norm_quant_fixed_impl<512, 2048, 4, false>(q, residual, block_out, inject, norm_w, nullptr,
                                                                     xq, asa, n_tok, eps, scale);
    }
    return hc_combine_norm_quant_fixed_impl<256, 2048, 4, false>(q, residual, block_out, inject, norm_w, nullptr, xq,
                                                                 asa, n_tok, eps, scale);
}

// HC down from the prequantized activation: the signed-dp4a warp-split kernel
// (RB=8 rows/WG, W=4 warps/row, 1024-thread work-group, signed dp4a) with the
// activation quantizer replaced by reading the caller's xq/asa.  META stages
// the g-major f16 weight scales into SLM coalesced (default on) instead of the
// direct strided wsc read; both paths have the same integer qd, per-lane float
// accumulation order and sub-group reduction as
// i8_grp_quant_gemv_vsplit_signed_impl<8,4>, so the output is bit-identical.
template <bool META = false>
static bool hc_down_quant_impl(queue & q, const int8_t * xq, const uint16_t * asa, const int8_t * w8,
                               const uint16_t * wsc, float * out, int N, float post_silu_scale) {
    constexpr int RB = 8;
    constexpr int W = 4;
    constexpr int K = 8192;
    constexpr int NG = 256;
    constexpr int TX = RB * W * 32;
    if (!xq || !asa || !w8 || !wsc || !out || N != 256) {
        return false;
    }
    const int nwg = N / RB;
    q.submit([&](handler & h) {
        local_accessor<int32_t, 1> exch((size_t)RB * NG, h);
        local_accessor<uint16_t, 1> meta((size_t)(META ? RB * NG : 1), h);
        h.parallel_for(nd_range<1>((size_t)nwg * TX, TX), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int lid = (int)it.get_local_id(0);
            const int warp = lid / 32;
            const int lane = lid % 32;
            const int rloc = warp / W;
            const int wi = warp % W;
            const sub_group sg = it.get_sub_group();
            const int row = (int)it.get_group(0) * RB + rloc;
            // xq/asa are 8.5 KB and stay hot in L2 for all 32 work-groups;
            // reading them directly (no per-WG SLM copy or staging barrier)
            // measured 13.8 vs 18.1 us/call and frees the SLM budget so more
            // work-groups are resident.
            if constexpr (META) {
                // Stage the (group, row) f16 weight scales coalesced into SLM;
                // direct g-major reads are one cache line per lane across g.
                const int gid = (int)it.get_group(0);
                for (int i = lid; i < RB * NG; i += TX) {
                    const int g = i / RB;
                    const int ln = i % RB;
                    meta[i] = wsc[(size_t)g * N + gid * RB + ln];
                }
            }
            const int * xqg = reinterpret_cast<const int *>(xq);
            if (row < N) {
                const int8_t * wrow = w8 + (size_t)row * K;
                for (int g = wi * 32 + lane; g < NG; g += W * 32) {
                    const uint4 w0 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32);
                    const uint4 w1 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32 + 16);
                    const int * xp = xqg + (size_t)g * 8;
                    int32_t q0 = 0, q1 = 0, q2 = 0, q3 = 0;
                    q0 = dp4a_s8s8((int32_t)xp[0], w0.x(), q0);
                    q1 = dp4a_s8s8((int32_t)xp[1], w0.y(), q1);
                    q2 = dp4a_s8s8((int32_t)xp[2], w0.z(), q2);
                    q3 = dp4a_s8s8((int32_t)xp[3], w0.w(), q3);
                    q0 = dp4a_s8s8((int32_t)xp[4], w1.x(), q0);
                    q1 = dp4a_s8s8((int32_t)xp[5], w1.y(), q1);
                    q2 = dp4a_s8s8((int32_t)xp[6], w1.z(), q2);
                    q3 = dp4a_s8s8((int32_t)xp[7], w1.w(), q3);
                    exch[(size_t)rloc * NG + g] = (q0 + q1) + (q2 + q3);
                }
            }
            sycl::group_barrier(it.get_group());
            if (row < N && wi == 0) {
                const int32_t * qrow = exch.get_multi_ptr<sycl::access::decorated::no>().get() + (size_t)rloc * NG;
                float acc = 0.f;
                for (int g = lane; g < NG; g += 32) {
                    const uint16_t ws = META ? meta[(size_t)g * RB + rloc] : wsc[(size_t)g * N + row];
                    acc += hc_up_h2f(asa[g]) * hc_up_h2f(ws) * (float)qrow[g];
                }
                const float tot = reduce_over_group(sg, acc, plus<float>());
                if (lane == 0) {
                    out[row] = silu_f(tot * post_silu_scale);
                }
            }
        });
    });
    return true;
}

// Distributed-finalize variant of the 35B HC down (~1.3-2 us/call faster on
// A770): each of the four W=4 warps of a row already holds the int32 qd of its
// two K-groups per lane in registers.  Instead of exchanging 256 int32 through
// SLM and leaving 3/4 of the work-group idle while warp 0 recomputes every
// product, every warp forms its two float terms (a*b and qd) and stores them
// to SLM; after the single barrier warp 0 sums the 8 terms per lane in the
// exact reference order.  The scale table is the row-major transpose
// [N][NG] of the g-major oneDNN plane, so the two scale loads per lane are a
// coalesced 64 B read instead of a 512 B stride.  The per-lane accumulation
// loop trips on a runtime N>>5 so the AOT compiler does not unroll/reassociate
// it: the result is bit-identical to hc_down_quant_impl (test_q4_hc_prequant).
static void hc_down_quant_dist_impl(queue & q, const int8_t * xq, const uint16_t * asa, const int8_t * w8,
                                    const uint16_t * wsc_t, float * out, int N, float post_silu_scale) {
    constexpr int RB = 8, W = 4, K = 8192, NG = 256, TX = RB * W * 32;
    const int nwg = N / RB;
    q.submit([&](handler & h) {
        local_accessor<float, 1> terms((size_t)RB * NG * 2, h);
        h.parallel_for(nd_range<1>((size_t)nwg * TX, TX), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int lid = (int)it.get_local_id(0);
            const int warp = lid / 32;
            const int lane = lid % 32;
            const int rloc = warp / W;
            const int wi = warp % W;
            const sub_group sg = it.get_sub_group();
            const int row = (int)it.get_group(0) * RB + rloc;
            const int * xqg = reinterpret_cast<const int *>(xq);
            float * tr = terms.get_multi_ptr<sycl::access::decorated::no>().get() + (size_t)rloc * (2 * NG);
            float * tq = tr + NG;
            if (row < N) {
                const int8_t * wrow = w8 + (size_t)row * K;
                const uint16_t * srow = wsc_t + (size_t)row * NG;
#pragma unroll
                for (int kk = 0; kk < 2; kk++) {
                    const int k = wi + 4 * kk;
                    const int g = lane + 32 * k;
                    const uint4 w0 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32);
                    const uint4 w1 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32 + 16);
                    const int * xp = xqg + (size_t)g * 8;
                    int32_t q0 = 0, q1 = 0, q2 = 0, q3 = 0;
                    q0 = dp4a_s8s8((int32_t)xp[0], w0.x(), q0);
                    q1 = dp4a_s8s8((int32_t)xp[1], w0.y(), q1);
                    q2 = dp4a_s8s8((int32_t)xp[2], w0.z(), q2);
                    q3 = dp4a_s8s8((int32_t)xp[3], w0.w(), q3);
                    q0 = dp4a_s8s8((int32_t)xp[4], w1.x(), q0);
                    q1 = dp4a_s8s8((int32_t)xp[5], w1.y(), q1);
                    q2 = dp4a_s8s8((int32_t)xp[6], w1.z(), q2);
                    q3 = dp4a_s8s8((int32_t)xp[7], w1.w(), q3);
                    const int32_t qd = (q0 + q1) + (q2 + q3);
                    tr[k * 32 + lane] = hc_up_h2f(asa[g]) * hc_up_h2f(srow[g]);
                    tq[k * 32 + lane] = (float)qd;
                }
            }
            sycl::group_barrier(it.get_group());
            if (row < N && wi == 0) {
                const float * tp = terms.get_multi_ptr<sycl::access::decorated::no>().get() + (size_t)rloc * (2 * NG);
                const float * qp = tp + NG;
                const int nk = N >> 5; // runtime trip count: keep the exact add order
                float acc = 0.f;
                for (int k = 0; k < nk; k++) {
                    acc += tp[k * 32 + lane] * qp[k * 32 + lane];
                }
                const float tot = reduce_over_group(sg, acc, plus<float>());
                if (lane == 0) {
                    out[row] = silu_f(tot * post_silu_scale);
                }
            }
        });
    });
}

bool q4_hc_down_quant_launch(queue & q, const int8_t * xq, const uint16_t * asa, const int8_t * w8,
                             const uint16_t * wsc, float * out, int K, int N, float post_silu_scale,
                             const uint16_t * wsc_t) {
    if (K != 8192) {
        return false;
    }
    const si::dev::profile & hdp = si::dev::for_queue(q);
    if (wsc_t && N == 256 && si::dev::wg_clamped_for_queue(q, 1024) >= 1024
        && si::dev::profile_flag(q, "PF_Q4_HCDN_DIST", hdp.decode.hcdn_dist != 0)) {
        hc_down_quant_dist_impl(q, xq, asa, w8, wsc_t, out, N, post_silu_scale);
        return true;
    }
    if (si::dev::profile_flag(q, "PF_Q4_HCDN_META", hdp.decode.hcdn_meta != 0)) {
        return hc_down_quant_impl<true>(q, xq, asa, w8, wsc, out, N, post_silu_scale);
    }
    return hc_down_quant_impl<false>(q, xq, asa, w8, wsc, out, N, post_silu_scale);
}

// MTP-verify multi-row HC down (K = 8192, N = 256): one 256-thread work-group
// per output column.  Thread t owns group g = t (32 int8 values) of every row's
// activation and the weight row, so the weight stream is read once for all M
// rows and each lane's dp4a chain matches hc_down_quant_dist_impl's
// (q0+q1)+(q2+q3) term order.  The warp partials for all M rows are reduced in
// SLM; a fixed order keeps the result deterministic across launches.  The
// epilogue applies silu(scale * tot), like the M=1 launcher.
template <int M>
static void hc_down_quant_rows_impl(queue & q, const int8_t * xq, const uint16_t * asa, const int8_t * w8,
                                    const uint16_t * wsc_t, float * out, int N, float post_silu_scale) {
    constexpr int K = 8192, NG = 256, TX = 256, NW = TX / 32;
    q.submit([&](handler & h) {
        local_accessor<float, 1> red((size_t)M * NW, h);
        h.parallel_for(nd_range<1>((size_t)N * TX, TX), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int n = (int)it.get_group(0);
            const int tid = (int)it.get_local_id(0);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const int g = tid; // NG == TX
            const int8_t * wrow = w8 + (size_t)n * K;
            const uint4 w0 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32);
            const uint4 w1 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32 + 16);
            const float sw = q4_h2f(wsc_t[(size_t)n * NG + g]);
            float acc[M];
#pragma unroll
            for (int m = 0; m < M; m++) {
                const int * xp = reinterpret_cast<const int *>(xq + (size_t)m * K + (size_t)g * 32);
                const float aval = q4_h2f(asa[(size_t)m * NG + g]);
                int32_t q0 = 0, q1 = 0, q2 = 0, q3 = 0;
                q0 = dp4a_s8s8((int32_t)xp[0], w0.x(), q0);
                q1 = dp4a_s8s8((int32_t)xp[1], w0.y(), q1);
                q2 = dp4a_s8s8((int32_t)xp[2], w0.z(), q2);
                q3 = dp4a_s8s8((int32_t)xp[3], w0.w(), q3);
                q0 = dp4a_s8s8((int32_t)xp[4], w1.x(), q0);
                q1 = dp4a_s8s8((int32_t)xp[5], w1.y(), q1);
                q2 = dp4a_s8s8((int32_t)xp[6], w1.z(), q2);
                q3 = dp4a_s8s8((int32_t)xp[7], w1.w(), q3);
                const int32_t qd = (q0 + q1) + (q2 + q3);
                acc[m] = aval * sw * (float)qd;
            }
            const sub_group sg = it.get_sub_group();
#pragma unroll
            for (int m = 0; m < M; m++) {
                const float tot = reduce_over_group(sg, acc[m], plus<float>());
                if (lane == 0) {
                    red[(size_t)m * NW + warp] = tot;
                }
            }
            sycl::group_barrier(it.get_group());
            if (tid < M) {
                const int m = tid;
                float s = 0.f;
#pragma unroll
                for (int w = 0; w < NW; w++) {
                    s += red[(size_t)m * NW + w];
                }
                out[(size_t)m * N + n] = silu_f(s * post_silu_scale);
            }
        });
    });
}

bool q4_hc_down_quant_rows_launch(queue & q, const int8_t * xq, const uint16_t * asa, const int8_t * w8,
                                  const uint16_t * wsc_t, float * out, int M, int K, int N, float post_silu_scale) {
    if (!xq || !asa || !w8 || !wsc_t || !out || K != 8192 || N != 256 || M < 2 || (M > 9 && M != 16)) {
        return false;
    }
#define HCDR(mm)                                                                                                       \
    case mm:                                                                                                           \
        hc_down_quant_rows_impl<mm>(q, xq, asa, w8, wsc_t, out, N, post_silu_scale);                                  \
        return true;
    switch (M) {
        HCDR(2)
        HCDR(3)
        HCDR(4)
        HCDR(5)
        HCDR(6)
        HCDR(7)
        HCDR(8)
        HCDR(9)
        HCDR(16)
    default:
        return false;
    }
#undef HCDR
}

sycl::event q4_hc_norm_launch(queue & q, const float * x, const float * w, float * out, int n_tok, int n_embd,
                              int hc, float eps, int wg_override) {
    static const int norm_wg = si::env::i32("PF_Q4_HCNORM_WG", 256);
    const int want = si::dev::wg_clamped_for_queue(q, wg_override > 0 ? wg_override : norm_wg);
    if (want >= 1024) {
        return hc_norm_impl<1024>(q, x, w, out, n_tok, n_embd, hc, eps);
    }
    if (want >= 512) {
        return hc_norm_impl<512>(q, x, w, out, n_tok, n_embd, hc, eps);
    }
    return hc_norm_impl<256>(q, x, w, out, n_tok, n_embd, hc, eps);
}

void q4_mtp_cat_launch(queue & q, const float * emb_norm, const float * hprev, const float * hnorm, float * cat,
                       int hc, int n_embd, float eps) {
    const int hc_dim = hc * n_embd;
    constexpr int kWG = 256;
    q.submit([&](handler & h) {
        local_accessor<float, 1> red((size_t)kWG, h);
        h.parallel_for(nd_range<1>((size_t)kWG, (size_t)kWG), [=](nd_item<1> it) {
            const int tid = (int)it.get_local_id(0);
            float ss = 0.f;
            for (int i = tid; i < hc_dim; i += kWG) {
                const float v = hprev[i];
                ss += v * v;
            }
            red[(size_t)tid] = ss;
            sycl::group_barrier(it.get_group());
            for (int off = kWG / 2; off > 0; off >>= 1) {
                if (tid < off) {
                    red[(size_t)tid] += red[(size_t)(tid + off)];
                }
                sycl::group_barrier(it.get_group());
            }
            const float rms = 1.0f / sycl::sqrt(red[0] / (float)hc_dim + eps);
            for (int i = tid; i < n_embd; i += kWG) {
                for (int s = 0; s < hc; s++) {
                    const size_t base = (size_t)s * 2 * (size_t)n_embd;
                    cat[base + (size_t)i] = emb_norm[i];
                    cat[base + (size_t)n_embd + (size_t)i] =
                        hprev[(size_t)s * (size_t)n_embd + (size_t)i] * rms *
                        hnorm[(size_t)s * (size_t)n_embd + (size_t)i];
                }
            }
        });
    });
}

sycl::event q4_hc_mix_launch(queue & q, const float * xn, const float * gate, float * mixed, int n_tok, int n_embd,
                             int hc) {
    return q.parallel_for(range<2>((size_t)n_tok, (size_t)n_embd), [=](id<2> id) {
        const int i = (int)id[0];
        const int c = (int)id[1];
        float acc = 0.f;
        for (int s = 0; s < hc; s++) {
            const size_t o = ((size_t)i * hc + s) * n_embd + c;
            acc += xn[o] * sigmoid_f(gate[o]);
        }
        mixed[(size_t)i * n_embd + c] = acc / (float)hc;
    });
}

sycl::event q4_hc_combine_launch(queue & q, float * residual, const float * block_out, const float * inject, int n_tok,
                                 int n_embd, int hc) {
    return q.parallel_for(range<2>((size_t)n_tok * hc, (size_t)n_embd), [=](id<2> id) {
        const int j = (int)id[0];
        const int c = (int)id[1];
        const int i = j / hc;
        const int s = j % hc;
        const float wgt = 2.0f * sigmoid_f(inject[(size_t)i * hc + s] / (float)hc);
        residual[(size_t)j * n_embd + c] += block_out[(size_t)i * n_embd + c] * wgt;
    });
}

sycl::event q4_silu_scale_launch(queue & q, float * x, int n, float scale) {
    return q.parallel_for(range<1>((size_t)n), [=](id<1> i) { x[i[0]] = silu_f(x[i[0]] * scale); });
}

// Prefill HC up input: silu(x*scale) fused with the per-32 grouped-int8
// activation quantizer, so the padded 256-wide lo buffer is read once and
// neither written back nor re-read by D->quantize.  One 256-thread work-group
// per token (8 subgroups = the 8 32-value groups); the arithmetic, f16 scale
// bits and round/clamp are those of act_quant_grp_launch on silu(x*scale).
bool q4_hc_prefill_siluq_launch(queue & q, const float * x, int8_t * xq, uint16_t * asa, int n_tok, int lowr,
                                float scale) {
    constexpr int WG = 256, NG = 8;
    if (!x || !xq || !asa || n_tok <= 0 || lowr != WG) {
        return false;
    }
    static const bool vec = si::env::i32("PF_Q4_HC_SILUQ_VEC", 1) != 0;
    if (!vec || (((uintptr_t)x & 15) != 0) || (((uintptr_t)xq & 3) != 0)) {
        q.submit([&](handler & h) {
            h.parallel_for(nd_range<1>((size_t)n_tok * WG, WG), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const int tok = (int)it.get_group(0);
                const int tid = (int)it.get_local_id(0);
                const int g = tid >> 5;
                const int lane = tid & 31;
                const sub_group sg = it.get_sub_group();
                const size_t idx = (size_t)tok * WG + (size_t)g * 32 + (size_t)lane;
                const float v = silu_f(x[idx] * scale);
                const float mx = sycl::reduce_over_group(sg, sycl::fabs(v), sycl::maximum<float>());
                const float sc = mx > 0.f ? mx / 127.0f : 1.0f;
                const float inv = 1.0f / sc;
                const int qi = (int)sycl::round(v * inv);
                const int8_t q8 = (int8_t)sycl::max(-127, sycl::min(127, qi));
                xq[idx] = q8;
                if (lane == 0) {
                    sycl::half hs(sc);
                    uint16_t bits;
                    __builtin_memcpy((void *)&bits, &hs, sizeof(bits));
                    asa[(size_t)tok * NG + g] = bits;
                }
            });
        });
        return true;
    }
    // Float4 per lane: one warp covers four 32-value groups (8 lanes -> 4
    // values, 8-lane XOR max ladder), two warps per token, four tokens per WG.
    // Same silu/scale/round/clamp/f16 bits as the scalar form (max is exact
    // and ordering-independent); only the memory/instruction shape changes.
    const int nwg = (n_tok + 3) / 4;
    q.submit([&](handler & h) {
        h.parallel_for(nd_range<1>((size_t)nwg * WG, WG), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int wg = (int)it.get_group(0);
            const int tid = (int)it.get_local_id(0);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int sub = lane >> 3;
            const int t = lane & 7;
            const int tok = wg * 4 + (warp >> 1);
            if (tok >= n_tok) {
                return;
            }
            const int g = (warp & 1) * 4 + sub;
            const int k0 = g * 32 + t * 4;
            const sub_group sg = it.get_sub_group();
            const float4 xv = *reinterpret_cast<const float4 *>(x + (size_t)tok * WG + k0);
            const float v0 = silu_f(xv.x() * scale);
            const float v1 = silu_f(xv.y() * scale);
            const float v2 = silu_f(xv.z() * scale);
            const float v3 = silu_f(xv.w() * scale);
            float mx = sycl::fmax(sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)),
                                  sycl::fmax(sycl::fabs(v2), sycl::fabs(v3)));
#pragma unroll
            for (int d = 1; d < 8; d <<= 1) {
                mx = sycl::fmax(mx, sycl::permute_group_by_xor(sg, mx, d));
            }
            const float sc = mx > 0.f ? mx / 127.0f : 1.0f;
            const float inv = 1.0f / sc;
            const int q0 = sycl::max(-127, sycl::min(127, (int)sycl::round(v0 * inv)));
            const int q1 = sycl::max(-127, sycl::min(127, (int)sycl::round(v1 * inv)));
            const int q2 = sycl::max(-127, sycl::min(127, (int)sycl::round(v2 * inv)));
            const int q3 = sycl::max(-127, sycl::min(127, (int)sycl::round(v3 * inv)));
            const uint32_t pk = (uint32_t)(uint8_t)(int8_t)q0 | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
                                | ((uint32_t)(uint8_t)(int8_t)q2 << 16) | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
            *reinterpret_cast<uint32_t *>(xq + (size_t)tok * WG + k0) = pk;
            if (t == 0) {
                sycl::half hs(sc);
                uint16_t bits;
                __builtin_memcpy((void *)&bits, &hs, sizeof(bits));
                asa[(size_t)tok * NG + g] = bits;
            }
        });
    });
    return true;
}

void q4_up_gemv_launch(queue & q, const void * w, uint32_t type, const float * x, int xs, float * out, int os,
                       int n_tok, int K, int N) {
    const int nb = K / 32;
    if (type == 8) {
        // One work-group per (token, column).  Lane l of warp w owns position l
        // of block b when (b % NSGw == w), so each warp reads one contiguous
        // 32-byte qs run per its blocks (coalesced) and the dot uses 32*NSGw
        // lanes instead of one work-item serially walking K elements.  NSGw is 1
        // when there are enough columns to fill the GPU (the HC `up`: N=8192), and
        // 8 when there are very few (the HC `inject`: N=4, K=8192 - four warps
        // is 128 threads on a 512-EU card).  Warp-shuffle then SLM reduction.
        // The per-element math is unchanged (`d*qs[i]*x[i]`); only the summation
        // order moves, which the token stream validated.
        const int NSGw = ((size_t)n_tok * (size_t)N <= 64 && nb >= 16) ? 8 : 1;
        const int WG = 32 * NSGw;
        q.submit([&](handler & h) {
            local_accessor<float, 1> red((size_t)NSGw, h);
            h.parallel_for(nd_range<1>((size_t)n_tok * (size_t)N * WG, WG),
                           [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                               const int g = (int)it.get_group(0);
                               const int row = g % N;
                               const int tok = g / N;
                               const int tid = (int)it.get_local_id(0);
                               const int warp = tid >> 5;
                               const int lane = tid & 31;
                               const sub_group sg = it.get_sub_group();
                               const char * rp = (const char *)w + (size_t)row * (size_t)nb * 34;
                               const float * xr = x + (size_t)tok * (size_t)xs;
                               float acc = 0.f;
                               for (int b = warp; b < nb; b += NSGw) {
                                   const block_q8_0 * q8 = (const block_q8_0 *)(rp + (size_t)b * 34);
                                   const float d = fast_h2f(q8->d);
                                   acc += d * (float)q8->qs[lane] * xr[b * 32 + lane];
                               }
                               for (int off = 16; off > 0; off >>= 1) {
                                   acc += sycl::shift_group_left(sg, acc, off);
                               }
                               if (NSGw == 1) {
                                   if (lane == 0) {
                                       out[(size_t)tok * os + row] = acc;
                                   }
                               } else {
                                   if (lane == 0) {
                                       red[(size_t)warp] = acc;
                                   }
                                   sycl::group_barrier(it.get_group());
                                   if (tid == 0) {
                                       float t = 0.f;
                                       for (int i = 0; i < NSGw; i++) {
                                           t += red[(size_t)i];
                                       }
                                       out[(size_t)tok * os + row] = t;
                                   }
                               }
                           });
        });
        return;
    }
    q.parallel_for(range<2>((size_t)n_tok, (size_t)N), [=](id<2> id) {
        const int t = (int)id[0];
        const int n = (int)id[1];
        const float * xr = x + (size_t)t * xs;
        float acc = 0.f;
        if (type == 8) {
            const char * rp = (const char *)w + (size_t)n * nb * 34;
            for (int b = 0; b < nb; b++) {
                const block_q8_0 * q8 = (const block_q8_0 *)(rp + (size_t)b * 34);
                const float d = fast_h2f(q8->d);
                for (int i = 0; i < 32; i++) {
                    acc += d * (float)q8->qs[i] * xr[b * 32 + i];
                }
            }
        } else if (type == 30) {
            const uint16_t * rp = (const uint16_t *)w + (size_t)n * K;
            for (int k = 0; k < K; k++) {
                acc += sycl::bit_cast<float>((uint32_t)rp[k] << 16) * xr[k];
            }
        } else if (type == 7) {
            const char * rp = (const char *)w + (size_t)n * nb * 24;
            for (int b = 0; b < nb; b++) {
                const block_q5_1 * q5 = (const block_q5_1 *)(rp + (size_t)b * 24);
                const float d = fast_h2f(q5->d), m = fast_h2f(q5->m);
                for (int i = 0; i < 32; i++) {
                    const int hi = (q5->qh[i / 8] >> (i % 8)) & 1;
                    const int lo = (q5->qs[i % 16] >> (4 * (i / 16))) & 0xF;
                    acc += (d * (float)(lo | (hi << 4)) + m) * xr[b * 32 + i];
                }
            }
        } else {
            // F32: the HC inject projection (K = hc_dim = 10240, N = hc = 4) is
            // the only caller.  One work-item per output row leaves four lanes
            // to stream 80 KB between them, so the plain loop is DRAM-latency
            // bound: the compiler emits each load immediately before the FMA
            // that consumes it and the warp stalls on every one.  Two 16-value
            // batches are loaded into registers before they are accumulated,
            // which puts 32 requests in flight; the per-element accumulation
            // order is unchanged, so the sum is bit-identical to the plain
            // loop (measured on the 104 GiB qwen4exp: 75 -> 29 ms/token over
            // the 96 calls, 0.78 -> 0.31 ms each).
            const float * rp = (const float *)w + (size_t)n * K;
            int k = 0;
            for (; k + 16 <= K; k += 16) {
                float wv[16], xv[16];
#pragma unroll
                for (int j = 0; j < 16; j++) {
                    wv[j] = rp[k + j];
                }
#pragma unroll
                for (int j = 0; j < 16; j++) {
                    xv[j] = xr[k + j];
                }
#pragma unroll
                for (int j = 0; j < 16; j++) {
                    acc += wv[j] * xv[j];
                }
            }
            for (; k < K; k++) {
                acc += rp[k] * xr[k];
            }
        }
        out[(size_t)t * os + n] = acc;
    });
}

// ---------------------------------------------------------------------------
// F32 HC inject (K = 10240, N = hc = 4, called twice per layer = 96 a token).
//
// The old path gave each (token, stream) ONE work-item, so four lanes streamed
// 160 KB of weights between them and every load was consumed by the FMA that
// followed it: ~0.31 ms per call, 30.8 ms/token over the 96 calls, the largest
// dense phase left after the Q8_0 GEMV work.  One 256-thread workgroup per
// (token, stream) gives the dot 256 lanes: each lane owns a strided float4
// chunk (a warp reads 512 contiguous bytes per step) with four independent
// accumulators, and the sum reduces through a warp shuffle plus one SLM slot
// per sub-group.  Four float4 pairs are loaded before the first FMA of each
// step - the same latency-covering trick the old F32 branch used with two
// 16-value batches, one level up.
//
// This changes the summation order (per-lane chunks and a tree instead of one
// serial prefix), so it is not bit-identical to the old path; it was validated
// against the token stream and the 27B decode-vs-prefill oracle, not assumed.
// PF_Q4_INJECT=0 restores the old one-lane-per-row kernel for the A/B.
template <int WG>
static void inject_f32_impl(queue & q, const float * w, const float * x, int xs, float * out, int os, int n_tok,
                            int K, int N, bool v4) {
    constexpr int NSG = WG / 32;
    const int n4 = K >> 2;
    q.submit([&](handler & h) {
        local_accessor<float, 1> red(NSG, h);
        h.parallel_for(nd_range<1>((size_t)n_tok * (size_t)N * WG, WG),
                       [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                           const int g = (int)it.get_group(0);
                           const int row = g % N;
                           const int tok = g / N;
                           const int tid = (int)it.get_local_id(0);
                           const sub_group sg = it.get_sub_group();
                           const float * wp = w + (size_t)row * (size_t)K;
                           const float * xp = x + (size_t)tok * (size_t)xs;
                           float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                           if (v4) {
                               const float4 * w4 = (const float4 *)wp;
                               const float4 * x4 = (const float4 *)xp;
                               int i = tid;
                               for (; i + 3 * WG < n4; i += 4 * WG) {
                                   const float4 w0 = w4[i], x0 = x4[i];
                                   const float4 w1 = w4[i + WG], x1 = x4[i + WG];
                                   const float4 w2 = w4[i + 2 * WG], x2 = x4[i + 2 * WG];
                                   const float4 w3 = w4[i + 3 * WG], x3 = x4[i + 3 * WG];
                                   a0 += w0.x() * x0.x();
                                   a1 += w0.y() * x0.y();
                                   a2 += w0.z() * x0.z();
                                   a3 += w0.w() * x0.w();
                                   a0 += w1.x() * x1.x();
                                   a1 += w1.y() * x1.y();
                                   a2 += w1.z() * x1.z();
                                   a3 += w1.w() * x1.w();
                                   a0 += w2.x() * x2.x();
                                   a1 += w2.y() * x2.y();
                                   a2 += w2.z() * x2.z();
                                   a3 += w2.w() * x2.w();
                                   a0 += w3.x() * x3.x();
                                   a1 += w3.y() * x3.y();
                                   a2 += w3.z() * x3.z();
                                   a3 += w3.w() * x3.w();
                               }
                               for (; i < n4; i += WG) {
                                   const float4 wv = w4[i], xv = x4[i];
                                   a0 += wv.x() * xv.x();
                                   a1 += wv.y() * xv.y();
                                   a2 += wv.z() * xv.z();
                                   a3 += wv.w() * xv.w();
                               }
                           } else {
                               // K or the row stride is not 4-float aligned: the
                               // same workgroup/reduction shape on scalars.
                               for (int k = tid; k < K; k += WG) {
                                   a0 += wp[k] * xp[k];
                               }
                           }
                           float v = (a0 + a1) + (a2 + a3);
                           v = reduce_over_group(sg, v, plus<float>());
                           const int sgl = (int)sg.get_local_linear_id();
                           const int sgi = (int)sg.get_group_linear_id();
                           if (sgl == 0) {
                               red[sgi] = v;
                           }
                           sycl::group_barrier(it.get_group());
                           if (tid == 0) {
                               float s = red[0];
                               for (int i = 1; i < NSG; i++) {
                                   s += red[i];
                               }
                               out[(size_t)tok * (size_t)os + row] = s;
                           }
                       });
    });
}

// HC inject + HC mix in one nd_range.  They are independent (inject reads
// `xn`, mix reads `xn`/`gate`; the inject output is only consumed later by
// hc_combine), so the two launches per layer can share one dispatch: the first
// n_tok*N groups are the inject workgroups and the rest are the mixer's.
//
// The inject body is copied from inject_f32_impl verbatim (same 256-lane
// float4 chunks, same four accumulators, same warp reduce + SLM fold +
// sequential red[0..NSG-1] sum), and each mixer work-item keeps the
// per-(token, channel) s-loop and /hc of q4_hc_mix_launch.  The result is
// therefore bit-identical to the two-launch path, which is the A/B
// (PF_Q4_HCFUSE=0).  Requires the F32 workgroup inject path (the only caller)
// and n_embd divisible by WG; otherwise the launcher falls back.
template <int WG, bool V4>
static sycl::event hc_inject_mix_impl(queue & q, const float * iw, const float * ix, int ixs, float * iout, int ios,
                                      int iK, int iN, const float * xn, const float * gate, float * mixed,
                                      int n_tok, int n_embd, int hc, bool tok_major) {
    constexpr int NSG = WG / 32;
    const int n4 = iK >> 2;
    const int mix_per_tok = n_embd / WG;
    // Token-major group order: a token's inject groups (iN) are followed by
    // its mix groups (mix_per_tok), so both consumers read that token's 32 KB
    // `xn` row while it is still in L2 instead of the inject reading all
    // tokens and the mix re-reading them after they were evicted.  Pure
    // scheduling: arithmetic and reduction order are unchanged (bit-identical).
    const int per_tok = iN + mix_per_tok;
    return q.submit([&](handler & h) {
        local_accessor<float, 1> red(NSG, h);
        h.parallel_for(nd_range<1>((size_t)n_tok * per_tok * WG, WG),
                       [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                           const int g = (int)it.get_group(0);
                           const int tid = (int)it.get_local_id(0);
                           int tok = 0, rem = 0;
                           if (tok_major) {
                               tok = g / per_tok;
                               rem = g - tok * per_tok;
                           } else {
                               tok = (g < n_tok * iN) ? (g / iN) : ((g - n_tok * iN) / mix_per_tok);
                               rem = (g < n_tok * iN) ? (g % iN) : (iN + (g - n_tok * iN) % mix_per_tok);
                           }
                           if (rem < iN) {
                               const int row = rem;
                               const sub_group sg = it.get_sub_group();
                               const float * wp = iw + (size_t)row * (size_t)iK;
                               const float * xp = ix + (size_t)tok * (size_t)ixs;
                               float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                               if constexpr (V4) {
                                   const float4 * w4 = (const float4 *)wp;
                                   const float4 * x4 = (const float4 *)xp;
                                   int i = tid;
                                   for (; i + 3 * WG < n4; i += 4 * WG) {
                                       const float4 w0 = w4[i], x0 = x4[i];
                                       const float4 w1 = w4[i + WG], x1 = x4[i + WG];
                                       const float4 w2 = w4[i + 2 * WG], x2 = x4[i + 2 * WG];
                                       const float4 w3 = w4[i + 3 * WG], x3 = x4[i + 3 * WG];
                                       a0 += w0.x() * x0.x();
                                       a1 += w0.y() * x0.y();
                                       a2 += w0.z() * x0.z();
                                       a3 += w0.w() * x0.w();
                                       a0 += w1.x() * x1.x();
                                       a1 += w1.y() * x1.y();
                                       a2 += w1.z() * x1.z();
                                       a3 += w1.w() * x1.w();
                                       a0 += w2.x() * x2.x();
                                       a1 += w2.y() * x2.y();
                                       a2 += w2.z() * x2.z();
                                       a3 += w2.w() * x2.w();
                                       a0 += w3.x() * x3.x();
                                       a1 += w3.y() * x3.y();
                                       a2 += w3.z() * x3.z();
                                       a3 += w3.w() * x3.w();
                                   }
                                   for (; i < n4; i += WG) {
                                       const float4 wv = w4[i], xv = x4[i];
                                       a0 += wv.x() * xv.x();
                                       a1 += wv.y() * xv.y();
                                       a2 += wv.z() * xv.z();
                                       a3 += wv.w() * xv.w();
                                   }
                               } else {
                                   for (int k = tid; k < iK; k += WG) {
                                       a0 += wp[k] * xp[k];
                                   }
                               }
                               float v = (a0 + a1) + (a2 + a3);
                               v = reduce_over_group(sg, v, plus<float>());
                               const int sgl = (int)sg.get_local_linear_id();
                               const int sgi = (int)sg.get_group_linear_id();
                               if (sgl == 0) {
                                   red[sgi] = v;
                               }
                               sycl::group_barrier(it.get_group());
                               if (tid == 0) {
                                   float s = red[0];
                                   for (int i = 1; i < NSG; i++) {
                                       s += red[i];
                                   }
                                   iout[(size_t)tok * (size_t)ios + row] = s;
                               }
                           } else {
                               const int i = tok;
                               const int c = (rem - iN) * WG + tid;
                               float acc = 0.f;
                               for (int s = 0; s < hc; s++) {
                                   const size_t o = ((size_t)i * hc + s) * n_embd + c;
                                   acc += xn[o] * sigmoid_f(gate[o]);
                               }
                               mixed[(size_t)i * n_embd + c] = acc / (float)hc;
                           }
                       });
    });
}

// 4-stream inject + mix in one dispatch: one workgroup per token computes all
// four inject rows together, so the 8192-wide `xn` row is loaded once instead
// of four times (the four row groups previously each streamed the whole
// activation).  Per-row accumulation and reduction order are unchanged, so
// the result is bit-identical to hc_inject_mix_impl.
template <int WG, bool V4>
static sycl::event hc_inject_mix4_impl(queue & q, const float * iw, const float * ix, int ixs, float * iout, int ios,
                                       int iK, int iN, const float * xn, const float * gate, float * mixed,
                                       int n_tok, int n_embd, int hc) {
    constexpr int NSG = WG / 32;
    const int n4 = iK >> 2;
    const int mix_per_tok = n_embd / WG;
    const int mix_groups = n_tok * mix_per_tok;
    return q.submit([&](handler & h) {
        local_accessor<float, 1> red((size_t)NSG * 4, h);
        h.parallel_for(nd_range<1>((size_t)(n_tok + mix_groups) * WG, WG),
                       [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                           const int g = (int)it.get_group(0);
                           const int tid = (int)it.get_local_id(0);
                           if (g < n_tok) {
                               const int tok = g;
                               const sub_group sg = it.get_sub_group();
                               const float * xp = ix + (size_t)tok * (size_t)ixs;
                               float a[4][4];
#pragma unroll
                               for (int r = 0; r < 4; r++)
#pragma unroll
                                   for (int j = 0; j < 4; j++) a[r][j] = 0.f;
                               if constexpr (V4) {
                                   const float4 * x4 = (const float4 *)xp;
                                   int i = tid;
                                   for (; i + 3 * WG < n4; i += 4 * WG) {
                                       const float4 x0 = x4[i], x1 = x4[i + WG], x2 = x4[i + 2 * WG],
                                                    x3 = x4[i + 3 * WG];
#pragma unroll
                                       for (int r = 0; r < 4; r++) {
                                           const float4 * w4 = (const float4 *)(iw + (size_t)r * (size_t)iK);
                                           const float4 w0 = w4[i], w1 = w4[i + WG], w2 = w4[i + 2 * WG],
                                                        w3 = w4[i + 3 * WG];
                                           a[r][0] += w0.x() * x0.x();
                                           a[r][1] += w0.y() * x0.y();
                                           a[r][2] += w0.z() * x0.z();
                                           a[r][3] += w0.w() * x0.w();
                                           a[r][0] += w1.x() * x1.x();
                                           a[r][1] += w1.y() * x1.y();
                                           a[r][2] += w1.z() * x1.z();
                                           a[r][3] += w1.w() * x1.w();
                                           a[r][0] += w2.x() * x2.x();
                                           a[r][1] += w2.y() * x2.y();
                                           a[r][2] += w2.z() * x2.z();
                                           a[r][3] += w2.w() * x2.w();
                                           a[r][0] += w3.x() * x3.x();
                                           a[r][1] += w3.y() * x3.y();
                                           a[r][2] += w3.z() * x3.z();
                                           a[r][3] += w3.w() * x3.w();
                                       }
                                   }
                                   for (; i < n4; i += WG) {
                                       const float4 xv = x4[i];
#pragma unroll
                                       for (int r = 0; r < 4; r++) {
                                           const float4 wv = ((const float4 *)(iw + (size_t)r * (size_t)iK))[i];
                                           a[r][0] += wv.x() * xv.x();
                                           a[r][1] += wv.y() * xv.y();
                                           a[r][2] += wv.z() * xv.z();
                                           a[r][3] += wv.w() * xv.w();
                                       }
                                   }
                               } else {
                                   for (int k = tid; k < iK; k += WG) {
                                       const float xv = xp[k];
#pragma unroll
                                       for (int r = 0; r < 4; r++) a[r][0] += iw[(size_t)r * (size_t)iK + k] * xv;
                                   }
                               }
                               const int sgl = (int)sg.get_local_linear_id();
                               const int sgi = (int)sg.get_group_linear_id();
#pragma unroll
                               for (int r = 0; r < 4; r++) {
                                   float v = (a[r][0] + a[r][1]) + (a[r][2] + a[r][3]);
                                   v = reduce_over_group(sg, v, plus<float>());
                                   if (sgl == 0) red[(size_t)sgi * 4 + r] = v;
                               }
                               sycl::group_barrier(it.get_group());
                               if (tid < 4) {
                                   float s = red[tid];
                                   for (int i = 1; i < NSG; i++) s += red[(size_t)i * 4 + tid];
                                   iout[(size_t)tok * (size_t)ios + tid] = s;
                               }
                           } else {
                               const int mg = g - n_tok;
                               const int i = mg / mix_per_tok;
                               const int c = (mg % mix_per_tok) * WG + tid;
                               float acc = 0.f;
                               for (int s = 0; s < hc; s++) {
                                   const size_t o = ((size_t)i * hc + s) * n_embd + c;
                                   acc += xn[o] * sigmoid_f(gate[o]);
                               }
                               mixed[(size_t)i * n_embd + c] = acc / (float)hc;
                           }
                       });
    });
}

template <int WG, bool V4>
static sycl::event hc_inject_mix4_fused_impl(queue & q, const float * iw, const float * ix, int ixs, float * iout,
                                             int ios, int iK, int iN, const float * xn, const float * gate,
                                             float * mixed, int n_tok, int n_embd, int hc) {
    constexpr int NSG = WG / 32;
    const int n4 = iK >> 2;
    return q.submit([&](handler & h) {
        local_accessor<float, 1> red((size_t)NSG * 4, h);
        h.parallel_for(nd_range<1>((size_t)n_tok * WG, WG),
                       [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                           const int tok = (int)it.get_group(0);
                           const int tid = (int)it.get_local_id(0);
                           const sub_group sg = it.get_sub_group();
                           const float * xp = ix + (size_t)tok * (size_t)ixs;
                           float a[4][4];
#pragma unroll
                           for (int r = 0; r < 4; r++)
#pragma unroll
                               for (int j = 0; j < 4; j++) a[r][j] = 0.f;
                           if constexpr (V4) {
                               const float4 * x4 = (const float4 *)xp;
                               int i = tid;
                               for (; i + 3 * WG < n4; i += 4 * WG) {
                                   const float4 x0 = x4[i], x1 = x4[i + WG], x2 = x4[i + 2 * WG],
                                                x3 = x4[i + 3 * WG];
#pragma unroll
                                   for (int r = 0; r < 4; r++) {
                                       const float4 * w4 = (const float4 *)(iw + (size_t)r * (size_t)iK);
                                       const float4 w0 = w4[i], w1 = w4[i + WG], w2 = w4[i + 2 * WG],
                                                    w3 = w4[i + 3 * WG];
                                       a[r][0] += w0.x() * x0.x();
                                       a[r][1] += w0.y() * x0.y();
                                       a[r][2] += w0.z() * x0.z();
                                       a[r][3] += w0.w() * x0.w();
                                       a[r][0] += w1.x() * x1.x();
                                       a[r][1] += w1.y() * x1.y();
                                       a[r][2] += w1.z() * x1.z();
                                       a[r][3] += w1.w() * x1.w();
                                       a[r][0] += w2.x() * x2.x();
                                       a[r][1] += w2.y() * x2.y();
                                       a[r][2] += w2.z() * x2.z();
                                       a[r][3] += w2.w() * x2.w();
                                       a[r][0] += w3.x() * x3.x();
                                       a[r][1] += w3.y() * x3.y();
                                       a[r][2] += w3.z() * x3.z();
                                       a[r][3] += w3.w() * x3.w();
                                   }
                               }
                               for (; i < n4; i += WG) {
                                   const float4 xv = x4[i];
#pragma unroll
                                   for (int r = 0; r < 4; r++) {
                                       const float4 wv = ((const float4 *)(iw + (size_t)r * (size_t)iK))[i];
                                       a[r][0] += wv.x() * xv.x();
                                       a[r][1] += wv.y() * xv.y();
                                       a[r][2] += wv.z() * xv.z();
                                       a[r][3] += wv.w() * xv.w();
                                   }
                               }
                           } else {
                               for (int k = tid; k < iK; k += WG) {
                                   const float xv = xp[k];
#pragma unroll
                                   for (int r = 0; r < 4; r++) a[r][0] += iw[(size_t)r * (size_t)iK + k] * xv;
                               }
                           }
                           const int sgl = (int)sg.get_local_linear_id();
                           const int sgi = (int)sg.get_group_linear_id();
#pragma unroll
                           for (int r = 0; r < 4; r++) {
                               float v = (a[r][0] + a[r][1]) + (a[r][2] + a[r][3]);
                               v = reduce_over_group(sg, v, plus<float>());
                               if (sgl == 0) red[(size_t)sgi * 4 + r] = v;
                           }
                           sycl::group_barrier(it.get_group());
                           if (tid < 4) {
                               float s = red[tid];
                               for (int i = 1; i < NSG; i++) s += red[(size_t)i * 4 + tid];
                               iout[(size_t)tok * (size_t)ios + tid] = s;
                           }
                           if constexpr (V4) {
                               const int nv = n_embd >> 2;
                               const float4 * x4 = (const float4 *)xn;
                               const float4 * g4 = (const float4 *)gate;
                               float4 * m4 = (float4 *)mixed + (size_t)tok * (size_t)nv;
                               for (int qv = tid; qv < nv; qv += WG) {
                                   const size_t row = (size_t)tok * (size_t)hc * (size_t)nv + (size_t)qv;
                                   float4 acc = float4(0.f, 0.f, 0.f, 0.f);
                                   for (int s = 0; s < hc; s++) {
                                       const size_t o = row + (size_t)s * (size_t)nv;
                                       const float4 xv = x4[o];
                                       const float4 gv = g4[o];
                                       acc.x() += xv.x() * sigmoid_f(gv.x());
                                       acc.y() += xv.y() * sigmoid_f(gv.y());
                                       acc.z() += xv.z() * sigmoid_f(gv.z());
                                       acc.w() += xv.w() * sigmoid_f(gv.w());
                                   }
                                   const float fc = (float)hc;
                                   acc.x() /= fc;
                                   acc.y() /= fc;
                                   acc.z() /= fc;
                                   acc.w() /= fc;
                                   m4[qv] = acc;
                               }
                           } else {
                               for (int c = tid; c < n_embd; c += WG) {
                                   float acc = 0.f;
                                   for (int s = 0; s < hc; s++) {
                                       const size_t o = ((size_t)tok * hc + s) * n_embd + c;
                                       acc += xn[o] * sigmoid_f(gate[o]);
                                   }
                                   mixed[(size_t)tok * n_embd + c] = acc / (float)hc;
                               }
                           }
                       });
    });
}

// f16 bits -> f32, the same conversion i8_grp_quant_gemv_impl uses.
static inline float hc_up_h2f(uint16_t h) {
    sycl::half x;
    __builtin_memcpy((void *)&x, &h, sizeof(x));
    return (float)x;
}

// Fused decode HC sublayer prologue: the residual combine
// (q4_hc_combine_norm_launch's residual update + per-stream RMSNorm) and the
// grouped-int8 `down` GEMV with the post-silu epilogue, in one launch.
//
// The old decode sequence is 80 launches per token of
// q4_hc_combine_norm_launch (4 work-groups = one per stream) followed by
// i8_grp_quant_gemv_launch on the down projection (16 work-groups, each
// redundantly quantizing the whole 8192-element activation into SLM).  Here
// each down work-group runs two passes, two streams per pass (threads 0..255
// carry the first stream of the pair and 256..511 the second, each with the
// exact WG256 / 8-subgroup layout of hc_combine_norm_impl<256>); the per-thread
// v values stay in registers and are normalized + quantized by the same
// subgroup, so the residual/block are read once per element.  Work-group 0
// also writes the updated residual and the normalized `xn` once.  The residual
// update goes to a separate output buffer (the caller swaps buffers), so the
// read of the old residual and the write of the new one never race.
//
// Specialized for the 35B geometry: hc == 4, n_embd == 2048, N == 256,
// K == 8192, one token, one segment (alpha 1, no residual, post-silu).
// Bit-identical to q4_hc_combine_norm_launch + i8_grp_quant_gemv_launch
// (test_kernel_units q4_hc_combine_down res/xn/lo max|diff| = 0 on A770).
// Measured neutral-to-slightly-slower than the two launches on 2x A770 (the
// profiling-queue 24 us/call overstates the real in-order launch cost), so
// PF_Q4_FUSE_HCD defaults off.
static sycl::event hc_combine_down_impl(queue & q, const float * residual_in, float * residual_out,
                                        const float * block_out, const float * inject, const float * norm_w,
                                        float * xn_out, float * out, const int8_t * w8, const uint16_t * wsc,
                                        int K, int N, int n_embd, float eps, float post_silu_scale) {
    // 35B geometry: hc 4, n_embd 2048, K = hc * n_embd = 8192, N = 256.
    constexpr int HCD = 4;
    constexpr int NEMB = 2048;
    constexpr int KK = 8192;
    constexpr int NG = 256;
    constexpr int RB = 16;
    constexpr int TX = RB * 32;
    constexpr int NN = 256;
    constexpr int M = NEMB / 256; // values per thread per stream
    (void)K;
    (void)n_embd;
    const int nwg = NN / RB;
    return q.submit([&](handler & h) {
        local_accessor<int, 1> xq_s((size_t)KK / 4, h);
        local_accessor<uint16_t, 1> asa_s((size_t)NG, h);
        local_accessor<float, 1> xs_s((size_t)NG, h);
        local_accessor<uint16_t, 1> meta((size_t)RB * NG, h);
        local_accessor<float, 1> red((size_t)HCD * 8, h);
        h.parallel_for(nd_range<1>((size_t)nwg * TX, TX), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int lid = (int)it.get_local_id(0);
            const int gid = (int)it.get_group(0);
            const int sgid = lid / 32;
            const int lane = lid % 32;
            const int ltid = lid & 255;
            const int lsg = sgid & 7;
            const sub_group sg = it.get_sub_group();
            int8_t * xq_b = reinterpret_cast<int8_t *>(xq_s.get_multi_ptr<sycl::access::decorated::no>().get());
            // Two passes, two streams per pass: threads 0..255 carry the first
            // stream of the pair and threads 256..511 the second, each with the
            // exact WG256 / 8-subgroup layout of hc_combine_norm_impl.  The
            // per-thread v values stay in registers, so the normalized xn and
            // its 32-value groups are produced by the same subgroup in the
            // quantize pass without re-reading the residual/block.
#pragma unroll
            for (int p = 0; p < 2; p++) {
                const int s = p * 2 + (lid >> 8);
                const float wgt = 2.0f * si::kd::sigmoid_f(inject[s] / (float)HCD);
                float vv[M];
                float ss = 0.f;
                const float * rr = residual_in + (size_t)s * NEMB;
                float * ro = residual_out + (size_t)s * NEMB;
#pragma unroll
                for (int i = 0; i < M; i++) {
                    const int k = ltid + i * 256;
                    const float v = rr[k] + block_out[k] * wgt;
                    vv[i] = v;
                    if (gid == 0) {
                        ro[k] = v;
                    }
                    ss += v * v;
                }
                ss = reduce_over_group(sg, ss, plus<float>());
                if (lane == 0) {
                    red[(size_t)s * 8 + lsg] = ss;
                }
                sycl::group_barrier(it.get_group());
                if (lsg == 0) {
                    float v = (lane < 8) ? red[(size_t)s * 8 + lane] : 0.f;
                    v = reduce_over_group(sg, v, plus<float>());
                    if (lane == 0) {
                        red[(size_t)s * 8] = v;
                    }
                }
                sycl::group_barrier(it.get_group());
                const float scale = 1.0f / sycl::sqrt(red[(size_t)s * 8] / (float)NEMB + eps);
                const int gbase = s * (NEMB / 32);
#pragma unroll
                for (int i = 0; i < M; i++) {
                    const int k = ltid + i * 256;
                    const int idx = s * NEMB + k;
                    const float val = (vv[i] * scale) * norm_w[idx];
                    if (gid == 0) {
                        xn_out[idx] = val;
                    }
                    const int g = gbase + lsg + i * 8;
                    const float mx = reduce_over_group(sg, sycl::fabs(val), sycl::maximum<float>());
                    const float sc = mx > 0.f ? mx / 127.0f : 1.0f;
                    const float inv = 1.0f / sc;
                    const int qi = (int)sycl::round(val * inv);
                    const int8_t qv = (int8_t)sycl::max(-127, sycl::min(127, qi));
                    const int gsum = reduce_over_group(sg, (int)qv, sycl::plus<int>());
                    if (lane == 0) {
                        sycl::half hsc(sc);
                        uint16_t bits;
                        __builtin_memcpy((void *)&bits, &hsc, sizeof(bits));
                        asa_s[g] = bits;
                        xs_s[g] = (float)gsum;
                    }
                    xq_b[idx] = qv;
                }
            }
            sycl::group_barrier(it.get_group());
            // ---- weight-scale staging ----
            for (int i = lid; i < RB * NG; i += TX) {
                const int g = i / RB;
                const int row = gid * RB + (i % RB);
                meta[i] = row < NN ? wsc[(size_t)g * (size_t)NN + (size_t)row] : (uint16_t)0;
            }
            sycl::group_barrier(it.get_group());
            // ---- row dot: i8_grp_quant_gemv_impl's loop ----
            const int row = gid * RB + sgid;
            if (row >= NN) {
                return;
            }
            const int8_t * wrow = w8 + (size_t)row * (size_t)KK;
            float acc = 0.f;
            for (int g = lane; g < NG; g += 32) {
                const uint4 w0 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32);
                const uint4 w1 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32 + 16);
                const int * xp = xq_s.get_multi_ptr<sycl::access::decorated::no>().get() + (size_t)g * 8;
                int32_t qd = 0;
                qd = dp4a_s8u8(xp[0], w0.x() ^ 0x80808080u, qd);
                qd = dp4a_s8u8(xp[1], w0.y() ^ 0x80808080u, qd);
                qd = dp4a_s8u8(xp[2], w0.z() ^ 0x80808080u, qd);
                qd = dp4a_s8u8(xp[3], w0.w() ^ 0x80808080u, qd);
                qd = dp4a_s8u8(xp[4], w1.x() ^ 0x80808080u, qd);
                qd = dp4a_s8u8(xp[5], w1.y() ^ 0x80808080u, qd);
                qd = dp4a_s8u8(xp[6], w1.z() ^ 0x80808080u, qd);
                qd = dp4a_s8u8(xp[7], w1.w() ^ 0x80808080u, qd);
                qd -= 128 * (int32_t)xs_s[g];
                acc += hc_up_h2f(asa_s[g]) * hc_up_h2f(meta[(size_t)g * RB + sgid]) * (float)qd;
            }
            const float tot = reduce_over_group(sg, acc, plus<float>());
            if (lane == 0) {
                float v = tot;
                v = si::kd::silu_f(v * post_silu_scale);
                out[row] = v;
            }
        });
    });
}

sycl::event q4_hc_combine_down_launch(queue & q, const float * residual_in, float * residual_out,
                                      const float * block_out, const float * inject, const float * norm_w,
                                      float * xn_out, float * out, const int8_t * w8, const uint16_t * wsc, int K,
                                      int N, int n_embd, float eps, float post_silu_scale) {
    return hc_combine_down_impl(q, residual_in, residual_out, block_out, inject, norm_w, xn_out, out, w8, wsc, K,
                                N, n_embd, eps, post_silu_scale);
}

// Fused decode HC sublayer tail: the grouped-int8 `up` GEMV (K = 256,
// N = hc*n_embd), the `inject` projection (N = hc, K = hc_dim) and the stream
// mix in one dispatch.
//
// The old path pays three launches per HC sublayer (80 per token on the 35B)
// and the up GEMV's RB=16 shape maps one sub-group to one output row with only
// 8 of its 32 lanes carrying a K-group (ng = 8), so three quarters of the
// weight-dot work is masked off.  Here one sub-group handles one channel of
// all four streams: lane l = s*8 + g owns stream s, K-group g (all 32 lanes
// active, 8 contiguous weight rows per sub-group).  The per-lane arithmetic is
// copied from i8_grp_quant_gemv_impl (same activation quantization, same
// wsc layout, same qd/asa/wsc expression), and each stream's eight lane
// accumulators are repacked into lanes 0..7 before reduce_over_group, so the
// float reduction tree is byte-identical to the old 32-lane reduction with 24
// zero lanes.  A work-group covers 16 channels; the four per-stream gate
// reduction results stay in registers in the channel's sub-group and lane 0
// assembles the sequential `acc += xn * sigmoid(gate)` mix in the same s order
// as q4_hc_mix_launch (no SLM exchange or second barrier).  The extra
// work-groups carry the inject
// projection with the old 256-thread per-row reduction order (two rows per
// 512-thread group): Q8_0 follows q4_up_gemv_launch's warp-per-column split-K
// path, F32 follows hc_inject_mix_impl's float4/scalar per-row path.
//
// INJ_KIND: 0 = Q8_0, 1 = F32 scalar, 2 = F32 float4, 3 = F32 preconverted
// Q8_0 weights with the exact Q8_0 reference lane/warp/reduction order.
template <int WG, int INJ_KIND>
static sycl::event hc_up_mix_inject_impl(queue & q, const int8_t * w8, const uint16_t * wsc, int n_up_rows,
                                         const float * lo, float * gate_out, const void * iw, const float * ix,
                                         int ixs, float * iout, int ios, int iK, int iN, const float * xn,
                                         float * mixed, int n_embd, int hc) {
    constexpr int K = 256;
    constexpr int NG = K / 32;
    constexpr int C_PER_WG = 16;
    const int mix_groups = n_embd / C_PER_WG;
    const int inj_groups = (iN + 1) / 2;
    const int total_groups = mix_groups + inj_groups;
    (void)ios;
    (void)ixs;
    return q.submit([&](handler & h) {
        local_accessor<int, 1> xq_s((size_t)K / 4, h);
        local_accessor<uint16_t, 1> asa_s((size_t)NG, h);
        local_accessor<uint16_t, 1> sw_s((size_t)NG * 4 * C_PER_WG, h);
        local_accessor<float, 1> inj_red(2 * 8, h);
        h.parallel_for(nd_range<1>((size_t)total_groups * WG, WG),
                       [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                           const int gid = (int)it.get_group(0);
                           const int tid = (int)it.get_local_id(0);
                           const sub_group sg = it.get_sub_group();
                           const int sgid = (int)sg.get_group_linear_id();
                           const int lane = (int)sg.get_local_linear_id();
                           if (gid < mix_groups) {
                               const int cbase = gid * C_PER_WG;
                               // ---- activation quantization (same code as i8_grp_quant_gemv_impl) ----
                               if (sgid < NG) {
                                   const int g = sgid;
                                   const int idx = g * 32 + lane;
                                   const float v = lo[idx];
                                   const float mx = reduce_over_group(sg, sycl::fabs(v), sycl::maximum<float>());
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
                                   reinterpret_cast<int8_t *>(xq_s.get_multi_ptr<sycl::access::decorated::no>().get())[idx] = qv;
                               }
                               // ---- weight-scale staging: g-major, 16 channels / stream contiguous ----
                               // The 256-thread activation quantizer above uses sub-groups 0..NG-1;
                               // on a 512-thread work-group the remaining 256 threads stage the
                               // 512 scales concurrently instead of waiting at the barrier.
                               if constexpr (WG > NG * 32) {
                                   if (sgid >= NG) {
                                       constexpr int STAGE_T = WG - NG * 32;
                                       constexpr int STAGE_N = NG * 4 * C_PER_WG;
                                       for (int i = tid - NG * 32; i < STAGE_N; i += STAGE_T) {
                                           const int cl = i % C_PER_WG;
                                           const int s = (i / C_PER_WG) & 3;
                                           const int g = i / (4 * C_PER_WG);
                                           const int row = s * n_embd + cbase + cl;
                                           sw_s[((size_t)g * 4 + (size_t)s) * C_PER_WG + (size_t)cl] =
                                                   wsc[(size_t)g * (size_t)n_up_rows + (size_t)row];
                                       }
                                   }
                               } else {
                                   const int cl = tid & (C_PER_WG - 1);
                                   const int s = (tid >> 4) & 3;
                                   const int g = tid >> 6;
                                   const int row = s * n_embd + cbase + cl;
                                   sw_s[((size_t)g * 4 + (size_t)s) * C_PER_WG + (size_t)cl] =
                                           wsc[(size_t)g * (size_t)n_up_rows + (size_t)row];
                               }
                               sycl::group_barrier(it.get_group());
                               // ---- weight dots: one sub-group = one channel, 4 streams x 8 groups ----
                               const int cl = sgid;
                               const int c = cbase + cl;
                               const int lstr = lane >> 3;
                               const int lgrp = lane & 7;
                               const int8_t * wrow = w8 + ((size_t)lstr * (size_t)n_embd + (size_t)c) * K;
                               const uint4 w0 = *reinterpret_cast<const uint4 *>(wrow + (size_t)lgrp * 32);
                               const uint4 w1 = *reinterpret_cast<const uint4 *>(wrow + (size_t)lgrp * 32 + 16);
                               const int * xp = xq_s.get_multi_ptr<sycl::access::decorated::no>().get() + (size_t)lgrp * 8;
                               int32_t qd = 0;
                               qd = dp4a_s8s8((int32_t)xp[0], w0.x(), qd);
                               qd = dp4a_s8s8((int32_t)xp[1], w0.y(), qd);
                               qd = dp4a_s8s8((int32_t)xp[2], w0.z(), qd);
                               qd = dp4a_s8s8((int32_t)xp[3], w0.w(), qd);
                               qd = dp4a_s8s8((int32_t)xp[4], w1.x(), qd);
                               qd = dp4a_s8s8((int32_t)xp[5], w1.y(), qd);
                               qd = dp4a_s8s8((int32_t)xp[6], w1.z(), qd);
                               qd = dp4a_s8s8((int32_t)xp[7], w1.w(), qd);
                               const uint16_t wsv = sw_s[((size_t)lgrp * 4 + (size_t)lstr) * C_PER_WG + (size_t)cl];
                               float acc = 0.f;
                               acc += hc_up_h2f(asa_s[lgrp]) * hc_up_h2f(wsv) * (float)qd;
                               // Each stream's 8 accumulators are moved to lanes 0..7 and
                               // reduced over the old 32-lane shape (24 lanes zero), so the
                               // reduction tree and result bits match the old kernel exactly.
                               // The mix runs in lane 0 of the channel's sub-group from the
                               // four reduction results held in registers: no SLM gate round
                               // trip and no second work-group barrier (bit-identical).
                               float rs[4];
#pragma unroll
                               for (int sd = 0; sd < 4; sd++) {
                                   float v = sycl::permute_group_by_xor(sg, acc, sd * 8);
                                   if (lane >= 8) {
                                       v = 0.f;
                                   }
                                   const float r = reduce_over_group(sg, v, sycl::plus<float>());
                                   rs[sd] = r;
                                   if (lane == 0 && gate_out) {
                                       gate_out[(size_t)sd * (size_t)n_embd + (size_t)c] = r;
                                   }
                               }
                               if (lane == 0) {
                                   float a = 0.f;
                                   for (int ss = 0; ss < hc; ss++) {
                                       a += xn[(size_t)ss * (size_t)n_embd + (size_t)c] * sigmoid_f(rs[ss]);
                                   }
                                   mixed[(size_t)c] = a / (float)hc;
                               }
                           } else {
                               // ---- inject projection: two rows per group, old 256-thread halves ----
                               const int ig = gid - mix_groups;
                               const int half = tid >> 8;
                               const int tidh = tid & 255;
                               const int row = ig * 2 + half;
                               const int warph = (tidh >> 5) & 7;
                               if constexpr (INJ_KIND == 0 || INJ_KIND == 3) {
                                   float acc = 0.f;
                                   if (row < iN) {
                                       const int nb = iK / 32;
                                       const float * xr = ix;
                                       if constexpr (INJ_KIND == 0) {
                                           const char * rp = (const char *)iw + (size_t)row * (size_t)nb * 34;
                                           for (int b = warph; b < nb; b += 8) {
                                               const block_q8_0 * q8 = (const block_q8_0 *)(rp + (size_t)b * 34);
                                               const float d = fast_h2f(q8->d);
                                               acc += d * (float)q8->qs[lane] * xr[b * 32 + lane];
                                           }
                                       } else {
                                           // Preconverted wf[row*K + b*32 + lane] = fl(cl(d * qs)):
                                           // the same float product the Q8_0 path forms before
                                           // multiplying by x, accumulated in the same b order.
                                           // The 8-block preload only overlaps the loads; the add
                                           // sequence below stays left-to-right.
                                           const float * wr = (const float *)iw + (size_t)row * (size_t)iK;
                                           int b = warph;
                                           for (; b + 56 < nb; b += 64) {
                                               float wv[8], xv[8];
#pragma unroll
                                               for (int u = 0; u < 8; u++) {
                                                   const int bb = b + u * 8;
                                                   wv[u] = wr[bb * 32 + lane];
                                                   xv[u] = xr[bb * 32 + lane];
                                               }
#pragma unroll
                                               for (int u = 0; u < 8; u++) {
                                                   acc += wv[u] * xv[u];
                                               }
                                           }
                                           for (; b < nb; b += 8) {
                                               acc += wr[b * 32 + lane] * xr[b * 32 + lane];
                                           }
                                       }
                                       for (int off = 16; off > 0; off >>= 1) {
                                           acc += sycl::shift_group_left(sg, acc, off);
                                       }
                                       if (lane == 0) {
                                           inj_red[(size_t)half * 8 + (size_t)warph] = acc;
                                       }
                                   } else if (lane == 0) {
                                       inj_red[(size_t)half * 8 + (size_t)warph] = 0.f;
                                   }
                                   sycl::group_barrier(it.get_group());
                                   if (tidh == 0 && row < iN) {
                                       float t = 0.f;
                                       for (int i = 0; i < 8; i++) {
                                           t += inj_red[(size_t)half * 8 + (size_t)i];
                                       }
                                       iout[(size_t)row] = t;
                                   }
                               } else {
                                   float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                                   if (row < iN) {
                                       const float * wp = (const float *)iw + (size_t)row * (size_t)iK;
                                       const float * xp = ix;
                                       if constexpr (INJ_KIND == 2) {
                                           const int n4 = iK >> 2;
                                           const float4 * w4 = (const float4 *)wp;
                                           const float4 * x4 = (const float4 *)xp;
                                           int i = tidh;
                                           for (; i + 3 * 256 < n4; i += 1024) {
                                               const float4 w0 = w4[i], x0 = x4[i];
                                               const float4 w1 = w4[i + 256], x1 = x4[i + 256];
                                               const float4 w2 = w4[i + 512], x2 = x4[i + 512];
                                               const float4 w3 = w4[i + 768], x3 = x4[i + 768];
                                               a0 += w0.x() * x0.x();
                                               a1 += w0.y() * x0.y();
                                               a2 += w0.z() * x0.z();
                                               a3 += w0.w() * x0.w();
                                               a0 += w1.x() * x1.x();
                                               a1 += w1.y() * x1.y();
                                               a2 += w1.z() * x1.z();
                                               a3 += w1.w() * x1.w();
                                               a0 += w2.x() * x2.x();
                                               a1 += w2.y() * x2.y();
                                               a2 += w2.z() * x2.z();
                                               a3 += w2.w() * x2.w();
                                               a0 += w3.x() * x3.x();
                                               a1 += w3.y() * x3.y();
                                               a2 += w3.z() * x3.z();
                                               a3 += w3.w() * x3.w();
                                           }
                                           for (; i < n4; i += 256) {
                                               const float4 wv = w4[i], xv = x4[i];
                                               a0 += wv.x() * xv.x();
                                               a1 += wv.y() * xv.y();
                                               a2 += wv.z() * xv.z();
                                               a3 += wv.w() * xv.w();
                                           }
                                       } else {
                                           for (int k = tidh; k < iK; k += 256) {
                                               a0 += wp[k] * xp[k];
                                           }
                                       }
                                       float v = (a0 + a1) + (a2 + a3);
                                       v = reduce_over_group(sg, v, sycl::plus<float>());
                                       if (lane == 0) {
                                           inj_red[(size_t)half * 8 + (size_t)warph] = v;
                                       }
                                   } else if (lane == 0) {
                                       inj_red[(size_t)half * 8 + (size_t)warph] = 0.f;
                                   }
                                   sycl::group_barrier(it.get_group());
                                   if (tidh == 0 && row < iN) {
                                       float s = inj_red[(size_t)half * 8 + 0];
                                       for (int i = 1; i < 8; i++) {
                                           s += inj_red[(size_t)half * 8 + (size_t)i];
                                       }
                                       iout[(size_t)row] = s;
                                   }
                               }
                           }
                       });
    });
}

// The HC scatter projection has N = hc = 4, which the generic GEMV's tiling
// does not accept; the F32 case (the only user of this launcher) is the
// parallel workgroup dot above, and the block formats keep the row-dot kernel.
void q4_inject_launch(queue & q, const void * w, uint32_t type, const float * x, int xs, float * out, int os,
                      int n_tok, int K, int N) {
    const bool f32 = type != 8 && type != 30 && type != 7; // q4_up_gemv's F32 catch-all
    static const bool par = si::env::i32("PF_Q4_INJECT", 1) != 0;
    if (f32 && par && n_tok > 0 && N > 0 && K > 0) {
        const bool v4 =
            ((K & 3) == 0) && ((xs & 3) == 0) && (((uintptr_t)w & 15) == 0) && (((uintptr_t)x & 15) == 0);
        inject_f32_impl<256>(q, (const float *)w, x, xs, out, os, n_tok, K, N, v4);
        return;
    }
    q4_up_gemv_launch(q, w, type, x, xs, out, os, n_tok, K, N);
}

// Token-batched F32 inject + mix (prefill tail): one inject work-group handles
// up to TOKB tokens of one inject row, loading the 32 KB float weight row once
// per tile instead of once per token (weight L2 traffic / TOKB), while keeping
// the exact per-token V4 accumulation order (i ascending -> a0..a3), subgroup
// reduce and red[0..NSG-1] sequential sum.  Token tiles are emitted inject-first
// then mix for the same tokens so the tile's xn rows stay hot in L2 for both.
template <int WG, int TOKB>
static sycl::event hc_inject_mix_tokb_impl(queue & q, const float * iw, const float * ix, int ixs, float * iout,
                                           int ios, int iK, int iN, const float * xn, const float * gate,
                                           float * mixed, int n_tok, int n_embd, int hc) {
    constexpr int NSG = WG / 32;
    const int n4 = iK >> 2;
    const int mix_per_tok = n_embd / WG;
    const int ntiles = (n_tok + TOKB - 1) / TOKB;
    const int full = iN + TOKB * mix_per_tok;
    const int rem_tok = n_tok - (ntiles - 1) * TOKB;
    const int total = (ntiles - 1) * full + iN + rem_tok * mix_per_tok;
    return q.submit([&](handler & h) {
        local_accessor<float, 1> red((size_t)TOKB * NSG, h);
        h.parallel_for(nd_range<1>((size_t)total * WG, WG),
                       [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                           const int g = (int)it.get_group(0);
                           const int tid = (int)it.get_local_id(0);
                           int tok0 = 0, within = 0, tcnt = 0;
                           const int last_base = (ntiles - 1) * full;
                           if (g < last_base) {
                               const int tile = g / full;
                               within = g - tile * full;
                               tok0 = tile * TOKB;
                               tcnt = TOKB;
                           } else {
                               tok0 = (ntiles - 1) * TOKB;
                               within = g - last_base;
                               tcnt = n_tok - tok0;
                           }
                           if (within < iN) {
                               const int row = within;
                               const sub_group sg = it.get_sub_group();
                               const float4 * w4 = (const float4 *)(iw + (size_t)row * (size_t)iK);
                               const float4 * xbase = (const float4 *)(ix + (size_t)tok0 * (size_t)ixs);
                               const int xstride4 = ixs >> 2;
                               float a0[TOKB], a1[TOKB], a2[TOKB], a3[TOKB];
#pragma unroll
                               for (int t = 0; t < TOKB; t++) {
                                   a0[t] = 0.f;
                                   a1[t] = 0.f;
                                   a2[t] = 0.f;
                                   a3[t] = 0.f;
                               }
                               for (int i = tid; i < n4; i += WG) {
                                   const float4 wv = w4[i];
#pragma unroll
                                   for (int t = 0; t < TOKB; t++) {
                                       if (t < tcnt) {
                                           const float4 xv = xbase[(size_t)t * (size_t)xstride4 + i];
                                           a0[t] += wv.x() * xv.x();
                                           a1[t] += wv.y() * xv.y();
                                           a2[t] += wv.z() * xv.z();
                                           a3[t] += wv.w() * xv.w();
                                       }
                                   }
                               }
                               const int sgl = (int)sg.get_local_linear_id();
                               const int sgi = (int)sg.get_group_linear_id();
#pragma unroll
                               for (int t = 0; t < TOKB; t++) {
                                   if (t < tcnt) {
                                       float v = (a0[t] + a1[t]) + (a2[t] + a3[t]);
                                       v = reduce_over_group(sg, v, plus<float>());
                                       if (sgl == 0) red[(size_t)t * NSG + sgi] = v;
                                   }
                               }
                               sycl::group_barrier(it.get_group());
                               if (tid == 0) {
#pragma unroll
                                   for (int t = 0; t < TOKB; t++) {
                                       if (t < tcnt) {
                                           float s = red[(size_t)t * NSG];
                                           for (int i = 1; i < NSG; i++) s += red[(size_t)t * NSG + i];
                                           iout[(size_t)(tok0 + t) * (size_t)ios + row] = s;
                                       }
                                   }
                               }
                           } else {
                               const int rem = within - iN;
                               const int mt = rem / mix_per_tok;
                               const int chunk = rem - mt * mix_per_tok;
                               const int i = tok0 + mt;
                               const int c = chunk * WG + tid;
                               float acc = 0.f;
                               for (int s = 0; s < hc; s++) {
                                   const size_t o = ((size_t)i * hc + s) * n_embd + c;
                                   acc += xn[o] * sigmoid_f(gate[o]);
                               }
                               mixed[(size_t)i * n_embd + c] = acc / (float)hc;
                           }
                       });
    });
}


// No-xn prefill variant: reads the residual update + per-(token,stream) RMS
// scale from q4_hc_combine_norm_quant_nox_launch and reconstructs the
// normalized activation as (residual * scale) * norm_w on the fly, keeping the
// same token-tiled inject scheduling and exact per-row arithmetic/reduction
// order as hc_inject_mix_tokb_impl.
template <int WG, int TOKB, bool V4>
static sycl::event hc_inject_mix_nox_tokb_impl(queue & q, const float * iw, const float * res, const float * xscale,
                                               const float * normw, float * iout, int ios, int iK, int iN,
                                               const float * gate, float * mixed, int n_tok, int n_embd, int hc) {
    constexpr int NSG = WG / 32;
    const int n4 = iK >> 2;
    const int nv = n_embd >> 2;
    const int mix_per_tok = n_embd / WG;
    const int ntiles = (n_tok + TOKB - 1) / TOKB;
    const int full = iN + TOKB * mix_per_tok;
    const int rem_tok = n_tok - (ntiles - 1) * TOKB;
    const int total = (ntiles - 1) * full + iN + rem_tok * mix_per_tok;
    return q.submit([&](handler & h) {
        local_accessor<float, 1> red((size_t)TOKB * NSG, h);
        h.parallel_for(nd_range<1>((size_t)total * WG, WG),
                       [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                           const int g = (int)it.get_group(0);
                           const int tid = (int)it.get_local_id(0);
                           int tok0 = 0, within = 0, tcnt = 0;
                           const int last_base = (ntiles - 1) * full;
                           if (g < last_base) {
                               const int tile = g / full;
                               within = g - tile * full;
                               tok0 = tile * TOKB;
                               tcnt = TOKB;
                           } else {
                               tok0 = (ntiles - 1) * TOKB;
                               within = g - last_base;
                               tcnt = n_tok - tok0;
                           }
                           if (within < iN) {
                               const int row = within;
                               const sub_group sg = it.get_sub_group();
                               const int sgl = (int)sg.get_local_linear_id();
                               const int sgi = (int)sg.get_group_linear_id();
                               float a0[TOKB], a1[TOKB], a2[TOKB], a3[TOKB];
#pragma unroll
                               for (int t = 0; t < TOKB; t++) {
                                   a0[t] = 0.f;
                                   a1[t] = 0.f;
                                   a2[t] = 0.f;
                                   a3[t] = 0.f;
                               }
                               if constexpr (V4) {
                                   const float4 * w4 = (const float4 *)(iw + (size_t)row * (size_t)iK);
                                   const float4 * res4 = (const float4 *)res;
                                   const float4 * g4 = (const float4 *)normw;
                                   const int xstride4 = iK >> 2;
                                   for (int i = tid; i < n4; i += WG) {
                                       const int s = i / nv;
                                       const float4 wv = w4[i];
                                       const float4 gv = g4[i];
#pragma unroll
                                       for (int t = 0; t < TOKB; t++) {
                                           if (t < tcnt) {
                                               const size_t tok = (size_t)(tok0 + t);
                                               const float sc = xscale[tok * (size_t)hc + (size_t)s];
                                               const float4 rv = res4[tok * (size_t)xstride4 + (size_t)i];
                                               const float x0 = (rv.x() * sc) * gv.x();
                                               const float x1 = (rv.y() * sc) * gv.y();
                                               const float x2 = (rv.z() * sc) * gv.z();
                                               const float x3 = (rv.w() * sc) * gv.w();
                                               a0[t] += wv.x() * x0;
                                               a1[t] += wv.y() * x1;
                                               a2[t] += wv.z() * x2;
                                               a3[t] += wv.w() * x3;
                                           }
                                       }
                                   }
                               } else {
                                   const float * wrow = iw + (size_t)row * (size_t)iK;
                                   for (int k = tid; k < iK; k += WG) {
                                       const int s = k / n_embd;
                                       const float gv = normw[k];
                                       const float wv = wrow[k];
#pragma unroll
                                       for (int t = 0; t < TOKB; t++) {
                                           if (t < tcnt) {
                                               const size_t tok = (size_t)(tok0 + t);
                                               const float sc = xscale[tok * (size_t)hc + (size_t)s];
                                               const float xv =
                                                       (res[tok * (size_t)iK + (size_t)k] * sc) * gv;
                                               a0[t] += wv * xv;
                                           }
                                       }
                                   }
                               }
#pragma unroll
                               for (int t = 0; t < TOKB; t++) {
                                   if (t < tcnt) {
                                       float v;
                                       if constexpr (V4) {
                                           v = (a0[t] + a1[t]) + (a2[t] + a3[t]);
                                       } else {
                                           v = a0[t];
                                       }
                                       v = reduce_over_group(sg, v, plus<float>());
                                       if (sgl == 0) red[(size_t)t * NSG + sgi] = v;
                                   }
                               }
                               sycl::group_barrier(it.get_group());
                               if (tid == 0) {
#pragma unroll
                                   for (int t = 0; t < TOKB; t++) {
                                       if (t < tcnt) {
                                           float s = red[(size_t)t * NSG];
                                           for (int i = 1; i < NSG; i++) s += red[(size_t)t * NSG + i];
                                           iout[(size_t)(tok0 + t) * (size_t)ios + row] = s;
                                       }
                                   }
                               }
                           } else {
                               const int rem = within - iN;
                               const int mt = rem / mix_per_tok;
                               const int chunk = rem - mt * mix_per_tok;
                               const int i = tok0 + mt;
                               const int c = chunk * WG + tid;
                               float acc = 0.f;
                               for (int s = 0; s < hc; s++) {
                                   const size_t o = ((size_t)i * hc + s) * n_embd + c;
                                   const float sc = xscale[(size_t)i * hc + s];
                                   const float xv = (res[o] * sc) * normw[(size_t)s * n_embd + c];
                                   acc += xv * sigmoid_f(gate[o]);
                               }
                               mixed[(size_t)i * n_embd + c] = acc / (float)hc;
                           }
                       });
    });
}

// Mix-only variant that reads the quantized activation (xq + per-32 f16 asa)
// instead of reconstructing xn from residual/norm_w, so the mix avoids the
// 32 KiB/token residual + norm_w reads.  Same per-(token, chunk) layout and
// inject-partial reduction as hc_mix_nox_part_impl.
template <int WG>
static sycl::event hc_mix_nox_q_part_impl(queue & q, const int8_t * xq, const uint16_t * asa, const float * gate,
                                          float * mixed, float * iout, const float * inj_part, int ios, int n_tok,
                                          int n_embd, int hc) {
    const int mix_per_tok = n_embd / WG;
    const int ng_str = n_embd / 32;
    const int ng_tot = hc * ng_str;
    return q.submit([&](handler & h) {
        h.parallel_for(nd_range<1>((size_t)n_tok * mix_per_tok * WG, WG),
                       [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int g = (int)it.get_group(0);
            const int tid = (int)it.get_local_id(0);
            const int i = g / mix_per_tok;
            const int chunk = g - i * mix_per_tok;
            const int c = chunk * WG + tid;
            float acc = 0.f;
            for (int s = 0; s < hc; s++) {
                const size_t o = ((size_t)i * hc + s) * n_embd + c;
                const size_t ag = (size_t)i * ng_tot + (size_t)s * ng_str + (size_t)(c >> 5);
                const float sc = fast_h2f(asa[ag]);
                const float xv = (float)xq[o] * sc;
                acc += xv * sigmoid_f(gate[o]);
            }
            mixed[(size_t)i * n_embd + c] = acc / (float)hc;
            if (chunk == 0 && tid < ios) {
                float sum = 0.f;
                for (int o = 0; o < hc; o++) {
                    sum += inj_part[((size_t)i * hc + (size_t)tid) * hc + (size_t)o];
                }
                iout[(size_t)i * (size_t)ios + tid] = sum;
            }
        });
    });
}

// Mix-only no-xn prefill kernel when the inject rows were already accumulated
// by the previous combine: same per-(token, chunk) mix groups as the fused
// kernel, plus a tiny reduction of the four per-stream inject partials into
// iout for the first chunk group of each token.  No inject groups or
// register-heavy inject branch in this grid.
template <int WG>
static sycl::event hc_mix_nox_part_impl(queue & q, const float * res, const float * xscale, const float * normw,
                                        const float * gate, float * mixed, float * iout, const float * inj_part, int ios,
                                        int n_tok, int n_embd, int hc) {
    const int mix_per_tok = n_embd / WG;
    return q.submit([&](handler & h) {
        h.parallel_for(nd_range<1>((size_t)n_tok * mix_per_tok * WG, WG),
                       [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int g = (int)it.get_group(0);
            const int tid = (int)it.get_local_id(0);
            const int i = g / mix_per_tok;
            const int chunk = g - i * mix_per_tok;
            const int c = chunk * WG + tid;
            float acc = 0.f;
            for (int s = 0; s < hc; s++) {
                const size_t o = ((size_t)i * hc + s) * n_embd + c;
                const float sc = xscale[(size_t)i * hc + s];
                const float xv = (res[o] * sc) * normw[(size_t)s * n_embd + c];
                acc += xv * sigmoid_f(gate[o]);
            }
            mixed[(size_t)i * n_embd + c] = acc / (float)hc;
            if (chunk == 0 && tid < ios) {
                float sum = 0.f;
                for (int o = 0; o < hc; o++) {
                    sum += inj_part[((size_t)i * hc + (size_t)tid) * hc + (size_t)o];
                }
                iout[(size_t)i * (size_t)ios + tid] = sum;
            }
        });
    });
}

bool q4_hc_inject_mix_nox_launch(queue & q, const void * iw, const float * res, const float * xscale,
                                 const float * normw, float * iout, int ios, int iK, int iN, const float * gate,
                                 float * mixed, int n_tok, int n_embd, int hc, const float * inj_part,
                                 const int8_t * mix_xq, const uint16_t * mix_asa) {
    if (!iw || !res || !xscale || !normw || !gate || !mixed || n_tok <= 0 || iN != 4 || hc != 4 || iK != hc * n_embd
        || n_embd <= 0 || (n_embd % 256) != 0) {
        return false;
    }
    constexpr int WG = 256;
    const bool v4 =
            ((iK & 3) == 0) && ((n_embd & 3) == 0) && (((uintptr_t)iw & 15) == 0) && (((uintptr_t)res & 15) == 0)
            && (((uintptr_t)normw & 15) == 0) && (((uintptr_t)gate & 15) == 0) && (((uintptr_t)mixed & 15) == 0);
    const float * fw = (const float *)iw;
    if (inj_part && n_tok >= 1 && iN == 4 && hc == 4 && ios == 4 && (n_embd % WG) == 0) {
        if (mix_xq && mix_asa && (n_embd % 32) == 0) {
            hc_mix_nox_q_part_impl<WG>(q, mix_xq, mix_asa, gate, mixed, iout, inj_part, ios, n_tok, n_embd, hc);
            return true;
        }
        hc_mix_nox_part_impl<WG>(q, res, xscale, normw, gate, mixed, iout, inj_part, ios, n_tok, n_embd, hc);
        return true;
    }
    if (v4 && n_tok >= 2) {
        static const int inject_toks = si::env::i32("PF_Q4_INJECT_TOKS", 4);
        if (inject_toks == 2) {
            hc_inject_mix_nox_tokb_impl<WG, 2, true>(q, fw, res, xscale, normw, iout, ios, iK, iN, gate, mixed, n_tok,
                                                     n_embd, hc);
            return true;
        }
        if (inject_toks == 4) {
            hc_inject_mix_nox_tokb_impl<WG, 4, true>(q, fw, res, xscale, normw, iout, ios, iK, iN, gate, mixed, n_tok,
                                                     n_embd, hc);
            return true;
        }
        if (inject_toks == 8) {
            hc_inject_mix_nox_tokb_impl<WG, 8, true>(q, fw, res, xscale, normw, iout, ios, iK, iN, gate, mixed, n_tok,
                                                     n_embd, hc);
            return true;
        }
    }
    if (v4) {
        hc_inject_mix_nox_tokb_impl<WG, 1, true>(q, fw, res, xscale, normw, iout, ios, iK, iN, gate, mixed, n_tok,
                                                 n_embd, hc);
    } else {
        hc_inject_mix_nox_tokb_impl<WG, 1, false>(q, fw, res, xscale, normw, iout, ios, iK, iN, gate, mixed, n_tok,
                                                  n_embd, hc);
    }
    return true;
}

// One dispatch for the layer's HC inject and HC mix (see the kernel above).
// Falls back to the two existing launchers when the inject is not the F32
// workgroup path or n_embd is not a multiple of the 256-thread group.
sycl::event q4_hc_inject_mix_launch(queue & q, const void * iw, uint32_t type, const float * ix, int ixs, float * iout,
                                    int ios, int iK, int iN, const float * xn, const float * gate, float * mixed,
                                    int n_tok, int n_embd, int hc) {
    const bool f32 = type != 8 && type != 30 && type != 7;
    static const bool par = si::env::i32("PF_Q4_INJECT", 1) != 0;
    static const bool tok_major = si::env::i32("PF_Q4_INJECT_TOKMAJOR", 1) != 0;
    constexpr int WG = 256;
    if (f32 && par && n_tok > 0 && iN > 0 && iK > 0 && n_embd > 0 && (n_embd % WG) == 0) {
        const bool v4 =
            ((iK & 3) == 0) && ((ixs & 3) == 0) && (((uintptr_t)iw & 15) == 0) && (((uintptr_t)ix & 15) == 0);
        if (iN == 4 && si::env::i32("PF_Q4_INJECT4", 0) != 0) {
            const bool mix_v4 = v4 && (n_embd & 3) == 0 && (((uintptr_t)xn & 15) == 0)
                                && (((uintptr_t)gate & 15) == 0) && (((uintptr_t)mixed & 15) == 0);
            const bool fuse_on = si::env::i32("PF_Q4_INJECT4_FUSE", 1) != 0;
            const int fuse_min = si::env::i32("PF_Q4_INJECT4_FUSE_MIN", 256);
            if (fuse_on && n_tok >= fuse_min) {
                if (mix_v4) {
                    return hc_inject_mix4_fused_impl<WG, true>(q, (const float *)iw, ix, ixs, iout, ios, iK, iN, xn,
                                                               gate, mixed, n_tok, n_embd, hc);
                }
                return hc_inject_mix4_fused_impl<WG, false>(q, (const float *)iw, ix, ixs, iout, ios, iK, iN, xn,
                                                            gate, mixed, n_tok, n_embd, hc);
            }
            if (v4) {
                return hc_inject_mix4_impl<WG, true>(q, (const float *)iw, ix, ixs, iout, ios, iK, iN, xn, gate,
                                                     mixed, n_tok, n_embd, hc);
            }
            return hc_inject_mix4_impl<WG, false>(q, (const float *)iw, ix, ixs, iout, ios, iK, iN, xn, gate, mixed,
                                                  n_tok, n_embd, hc);
        }
        static const int inject_toks = si::env::i32("PF_Q4_INJECT_TOKS", 4);
        if (v4 && tok_major && inject_toks >= 2 && n_tok >= 2) {
            if (inject_toks == 2) {
                return hc_inject_mix_tokb_impl<WG, 2>(q, (const float *)iw, ix, ixs, iout, ios, iK, iN, xn, gate,
                                                      mixed, n_tok, n_embd, hc);
            }
            if (inject_toks == 4) {
                return hc_inject_mix_tokb_impl<WG, 4>(q, (const float *)iw, ix, ixs, iout, ios, iK, iN, xn, gate,
                                                      mixed, n_tok, n_embd, hc);
            }
            if (inject_toks == 8) {
                return hc_inject_mix_tokb_impl<WG, 8>(q, (const float *)iw, ix, ixs, iout, ios, iK, iN, xn, gate,
                                                      mixed, n_tok, n_embd, hc);
            }
        }
        if (v4) {
            return hc_inject_mix_impl<WG, true>(q, (const float *)iw, ix, ixs, iout, ios, iK, iN, xn, gate, mixed,
                                                n_tok, n_embd, hc, tok_major);
        }
        return hc_inject_mix_impl<WG, false>(q, (const float *)iw, ix, ixs, iout, ios, iK, iN, xn, gate, mixed, n_tok,
                                             n_embd, hc, tok_major);
    }
    q4_inject_launch(q, iw, type, ix, ixs, iout, ios, n_tok, iK, iN);
    return q4_hc_mix_launch(q, xn, gate, mixed, n_tok, n_embd, hc);
}

sycl::event q4_hc_up_mix_inject_launch(queue & q, const int8_t * w8, const uint16_t * wsc, const float * lo,
                                       float * gate_out, const void * iw, uint32_t type, const float * ix, int ixs,
                                       float * iout, int ios, int iK, int iN, const float * xn, float * mixed,
                                       int n_embd, int hc, const float * iw_f32) {
    // Caller guarantees the specialized geometry (hc == 4, low-rank K == 256,
    // n_embd % 16 == 0, one token) and a Q8_0 or F32 inject.
    if (type == 8) {
        if (iw_f32) {
            return hc_up_mix_inject_impl<512, 3>(q, w8, wsc, hc * n_embd, lo, gate_out, iw_f32, ix, ixs, iout,
                                                 ios, iK, iN, xn, mixed, n_embd, hc);
        }
        return hc_up_mix_inject_impl<512, 0>(q, w8, wsc, hc * n_embd, lo, gate_out, iw, ix, ixs, iout, ios, iK,
                                             iN, xn, mixed, n_embd, hc);
    }
    const bool v4 =
            ((iK & 3) == 0) && ((ixs & 3) == 0) && (((uintptr_t)iw & 15) == 0) && (((uintptr_t)ix & 15) == 0);
    if (v4) {
        return hc_up_mix_inject_impl<512, 2>(q, w8, wsc, hc * n_embd, lo, gate_out, iw, ix, ixs, iout, ios, iK, iN,
                                             xn, mixed, n_embd, hc);
    }
    return hc_up_mix_inject_impl<512, 1>(q, w8, wsc, hc * n_embd, lo, gate_out, iw, ix, ixs, iout, ios, iK, iN, xn,
                                         mixed, n_embd, hc);
}


// ---------------------------------------------------------------------------
// Cooperative HC sublayer: combine+norm+quant (optional), down+silu, and
// up+mix+inject in ONE persistent kernel for the 35B decode geometry.
//
// The separate path launches three kernels per HC sublayer (80 sublayers per
// token on Qwen4-35B-A3B, 240 launches): q4_hc_combine_norm_quant_launch (4
// work-groups), q4_hc_down_quant_launch (32 x 1024) and
// q4_hc_up_mix_inject_launch (130 x 512).  A persistent grid of 32 work-groups
// of 1024 threads (one full Xe core each on the A770, all co-resident) runs
// the phases in sequence with a device-scope grid barrier between them.
//
// Bit-exactness: every phase reproduces the arithmetic, lane mapping and
// reduction tree of the kernel it replaces:
//  - phase A (do_combine): hc_combine_norm_quant_fixed_impl<1024, 2048, 4>,
//    work-groups 0..3 = streams 0..3 (in-place residual update).
//  - phase B: hc_down_quant_dist_impl (distributed exact finalize, row-major
//    transposed scale table, runtime N>>5 trip count to preserve the add
//    order), one work-group per row tile of 8 rows.
//  - phase C: hc_up_mix_inject_impl<512, KIND>.  Work-groups 0 and 1 each
//    carry two inject rows with all 8 warps per row (16 inject warps per WG,
//    high per-core MLP for the cold 128 KiB FP32 inject stream) plus 8 mix
//    channels on their other 16 warps; work-groups 2..31 carry the remaining
//    2032 mix channels (68 channels for the first 22, 67 for the last 8).
//    Per-core bytes are balanced (~72 KiB: an inject WG reads 64 KiB of
//    inject weights plus 8 KiB of mix/scale; a mix WG reads 67-68 KiB plus
//    its scale stage).
//    Each WG quantizes `lo` once (subgroups 0..7) and stages its channel
//    scales into a bank-conflict-free sw_s[lane][cl] (stride 70 halfwords).
//    The inject partials reduce in the WG's own shared `red[32]` with a
//    work-group barrier and are summed in order by threads 0..1; no global
//    scratch and no grid barrier after phase C.  (Spreading one inject warp
//    per WG instead made each core's cold FP32 slice latency-bound and was
//    measured ~5 us/sublayer slower.)
//
// Grid barrier: slot layout [0]=arrival count, [32]=monotonic generation on
// a separate cache line (128 B apart) so 31 spinning waiters do not fight the
// arrival fetch_adds on one line.  Both must be zeroed once at setup; the
// kernel keeps count==0 between launches and never resets generation, so
// graph replay and repeated launches are safe with no host involvement.
// All 32 work-groups must be co-resident; the launcher requires the profile's
// 32-WG/1024-thread geometry.
static constexpr int kHcCoopNWG = 32;

static inline void hc_coop_grid_barrier(sycl::nd_item<1> it, uint32_t * bar, uint32_t & gen, int lid) {
    sycl::group_barrier(it.get_group());
    if (lid == 0) {
        sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::device> cnt(bar[0]);
        sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::device> g(bar[32]);
        const uint32_t old = cnt.fetch_add(1, sycl::memory_order::acq_rel);
        if (old == (uint32_t)kHcCoopNWG - 1) {
            cnt.store(0, sycl::memory_order::relaxed);
            g.store(gen + 1, sycl::memory_order::release);
        } else {
            uint32_t cur = g.load(sycl::memory_order::acquire);
            while (cur == gen) {
                // Back off the poll: 31 work-groups wait on this one L2 line
                // through phase A (only 4 WGs work there).  A dependent
                // multiply chain between polls keeps the line traffic low;
                // the observable impossible branch stops DCE of the chain.
                uint32_t v = cur + (uint32_t)lid;
#pragma unroll 1
                for (int i = 0; i < 64; i++) {
                    v = v * 1664525u + 1013904223u;
                }
                if (v == 0xdeadbeefu) {
                    bar[63] = v;
                }
                cur = g.load(sycl::memory_order::acquire);
            }
        }
        gen++;
    }
    sycl::group_barrier(it.get_group());
}

template <int INJ_KIND>
static sycl::event hc_sublayer_coop_impl(queue & q, bool do_combine, float * residual, const float * block_out,
                                        const float * inject_old, const float * norm_w, float * xn_out, int8_t * xq,
                                        uint16_t * asa, float eps, const int8_t * down_w8,
                                        const uint16_t * down_wsc_t, float * lo_out, const int8_t * up_w8,
                                        const uint16_t * up_wsc, float * gate_out, const void * inj_w,
                                        const float * ix, int iK, int iN, float * inj_out, float * mixed_out,
                                        int hc, int n_embd, int lowr, float post_silu_scale, uint32_t * bar) {
    constexpr int HC = 4;
    constexpr int NEMBD = 2048;
    constexpr int HCDIM = 8192;
    constexpr int NUP = 8192;
    constexpr int KUP = 256;
    constexpr int NGUP = 8;
    constexpr int NGD = 256;
    constexpr int RB = 8;
    constexpr int W = 4;
    constexpr int NSG = 32;
    constexpr int NWG = kHcCoopNWG;
    const int down_n = static_cast<int>(lowr); // runtime 256: keeps the finalize loop un-unrolled
    (void)hc;
    (void)n_embd;
    (void)lowr;
    return q.submit([&](handler & h) {
        local_accessor<float, 1> red(NSG, h);
        local_accessor<float, 1> terms((size_t)RB * NGD * 2, h);
        local_accessor<int, 1> xq_s((size_t)KUP / 4, h);
        local_accessor<uint16_t, 1> asa_s((size_t)NGUP, h);
        // 32 lanes x 64 channels, row stride 70 halfwords (140 B = 35 banks):
        // lane*35 mod 32 is a permutation, so the 32-lane scale load is
        // bank-conflict-free (the 64-halfword stride put all 32 lanes on one
        // bank: measured ~5 us/sublayer in the 35B decode probe).
        local_accessor<uint16_t, 1> sw_s((size_t)32 * 70, h);
        h.parallel_for(nd_range<1>((size_t)NWG * 1024, 1024),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int lid = (int)it.get_local_id(0);
            const int gid = (int)it.get_group(0);
            const int sgid = lid / 32;
            const int lane = lid % 32;
            const sycl::sub_group sg = it.get_sub_group();
            uint32_t gen = 0;
            if (lid == 0) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> g(bar[32]);
                gen = g.load(sycl::memory_order::relaxed);
            }
            // ---- phase A: combine + norm + quant (optional) ----------------
            if (do_combine) {
                if (gid < HC) {
                    const int s = gid;
                    const float *br = block_out;
                    const float wgt = 2.0f * si::kd::sigmoid_f(inject_old[s] / (float)HC);
                    const float *g = norm_w + (size_t)s * NEMBD;
                    float *rr = residual + (size_t)s * NEMBD;
                    float *orow = xn_out + (size_t)s * NEMBD;
                    float ss = 0.f;
                    for (int k = lid; k < NEMBD; k += 1024) {
                        const float x = rr[k] + br[k] * wgt;
                        rr[k] = x;
                        ss += x * x;
                    }
                    ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
                    if (lane == 0) {
                        red[sgid] = ss;
                    }
                    sycl::group_barrier(it.get_group());
                    float tot = (lane < NSG && lane < 32) ? red[lane] : 0.f;
                    tot = sycl::reduce_over_group(sg, tot, sycl::plus<float>());
                    const float scale = 1.0f / sycl::sqrt(tot / (float)NEMBD + eps);
                    int8_t *xqr = xq + (size_t)s * NEMBD;
                    uint16_t *asar = asa + (size_t)s * (NEMBD / 32);
#pragma unroll
                    for (int iter = 0; iter < NEMBD / 1024; iter++) {
                        const int k = lid + iter * 1024;
                        const float val = rr[k] * scale * g[k];
                        orow[k] = val;
                        const float mx =
                                sycl::reduce_over_group(sg, sycl::fabs(val), sycl::maximum<float>());
                        const float sc = mx > 0.f ? mx / 127.0f : 1.0f;
                        const float inv = 1.0f / sc;
                        const int qi = (int)sycl::round(val * inv);
                        const int8_t qv = (int8_t)sycl::max(-127, sycl::min(127, qi));
                        xqr[k] = qv;
                        if (lane == 0) {
                            sycl::half hsc(sc);
                            uint16_t bits;
                            __builtin_memcpy((void *)&bits, &hsc, sizeof(bits));
                            asar[sgid + iter * NSG] = bits;
                        }
                    }
                }
                hc_coop_grid_barrier(it, bar, gen, lid);
            }
            // ---- phase B: grouped-int8 HC down, distributed finalize -------
            {
                const int warp = lid / 32;
                const int rloc = warp / W;
                const int wi = warp % W;
                const int row = gid * RB + rloc;
                float *tr = terms.get_multi_ptr<sycl::access::decorated::no>().get() + (size_t)rloc * (2 * NGD);
                float *tq = tr + NGD;
                if (row < down_n) {
                    const int8_t *wrow = down_w8 + (size_t)row * HCDIM;
                    const uint16_t *srow = down_wsc_t + (size_t)row * NGD;
#pragma unroll
                    for (int kk = 0; kk < 2; kk++) {
                        const int k = wi + 4 * kk;
                        const int g = lane + 32 * k;
                        const uint4 w0 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32);
                        const uint4 w1 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32 + 16);
                        const int *xp = reinterpret_cast<const int *>(xq) + (size_t)g * 8;
                        int32_t q0 = 0, q1 = 0, q2 = 0, q3 = 0;
                        q0 = dp4a_s8s8((int32_t)xp[0], w0.x(), q0);
                        q1 = dp4a_s8s8((int32_t)xp[1], w0.y(), q1);
                        q2 = dp4a_s8s8((int32_t)xp[2], w0.z(), q2);
                        q3 = dp4a_s8s8((int32_t)xp[3], w0.w(), q3);
                        q0 = dp4a_s8s8((int32_t)xp[4], w1.x(), q0);
                        q1 = dp4a_s8s8((int32_t)xp[5], w1.y(), q1);
                        q2 = dp4a_s8s8((int32_t)xp[6], w1.z(), q2);
                        q3 = dp4a_s8s8((int32_t)xp[7], w1.w(), q3);
                        const int32_t qd = (q0 + q1) + (q2 + q3);
                        tr[k * 32 + lane] = hc_up_h2f(asa[g]) * hc_up_h2f(srow[g]);
                        tq[k * 32 + lane] = (float)qd;
                    }
                }
                sycl::group_barrier(it.get_group());
                if (row < down_n && wi == 0) {
                    const float *tp = terms.get_multi_ptr<sycl::access::decorated::no>().get() + (size_t)rloc * (2 * NGD);
                    const float *qp = tp + NGD;
                    const int nk = down_n >> 5;
                    float acc = 0.f;
                    for (int k = 0; k < nk; k++) {
                        acc += tp[k * 32 + lane] * qp[k * 32 + lane];
                    }
                    const float tot = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                    if (lane == 0) {
                        lo_out[row] = si::kd::silu_f(tot * post_silu_scale);
                    }
                }
            }
            hc_coop_grid_barrier(it, bar, gen, lid);
            // ---- phase C: up + mix + inject ---------------------------------
            // Two work-groups carry the inject projection (16 warps each =
            // two rows each, 8 warps per row) so its cold 128 KiB FP32 weight
            // stream is read with high per-core MLP; their other 16 warps and
            // the other 30 work-groups carry the remaining mix channels.  Per-core
            // bytes: an inject WG reads ~64 KiB of inject weights + 8 KiB of
            // mix/scale stage; a mix WG reads 67-68 channels = 67-68 KiB.  The
            // inject reduces inside its own work-group (no global scratch and
            // no grid barrier after phase C).
            int cbase, cpw;
            if (gid < 2) {
                cbase = gid * 8;
                cpw = 8;
            } else {
                const int gi = gid - 2;
                if (gi < 22) {
                    cbase = 16 + gi * 68;
                    cpw = 68;
                } else {
                    cbase = 16 + 22 * 68 + (gi - 22) * 67;
                    cpw = 67;
                }
            }
            if (sgid < NGUP) {
                const int g = sgid;
                const int idx = g * 32 + lane;
                const float v = lo_out[idx];
                const float mx = sycl::reduce_over_group(sg, sycl::fabs(v), sycl::maximum<float>());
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
                reinterpret_cast<int8_t *>(xq_s.get_multi_ptr<sycl::access::decorated::no>().get())[idx] = qv;
            }
            {
                // sw_s[channel][lane] with row stride 70 halfwords (140 B = 35
                // banks): lane*35 mod 32 is a permutation, so the 32-lane
                // scale load is conflict-free; staging tids vary cl mostly
                // contiguous inside a (s,g) row.
                const int items = NGUP * 4 * cpw;
                for (int i = lid; i < items; i += 1024) {
                    const int cl = i % cpw;
                    const int q = i / cpw;
                    const int s2 = q & 3;
                    const int gg = q >> 2;
                    const int row2 = s2 * NEMBD + cbase + cl;
                    sw_s[(size_t)(s2 * 8 + gg) * 70 + (size_t)cl] =
                            up_wsc[(size_t)gg * (size_t)NUP + (size_t)row2];
                }
            }
            sycl::group_barrier(it.get_group());
            if (gid < 2 && sgid < 16) {
                // Inject warp-slice: 8 warps per row x 4 rows on two WGs.
                const int row = gid * 2 + (sgid >> 3);
                const int warph = sgid & 7;
                if constexpr (INJ_KIND == 0 || INJ_KIND == 3) {
                    float acc = 0.f;
                    if (row < iN) {
                        const int nb = iK / 32;
                        const float *xr = ix;
                        if constexpr (INJ_KIND == 0) {
                            const char *rp = (const char *)inj_w + (size_t)row * (size_t)nb * 34;
                            for (int b = warph; b < nb; b += 8) {
                                const block_q8_0 *q8 = (const block_q8_0 *)(rp + (size_t)b * 34);
                                const float d = fast_h2f(q8->d);
                                acc += d * (float)q8->qs[lane] * xr[b * 32 + lane];
                            }
                        } else {
                            const float *wr = (const float *)inj_w + (size_t)row * (size_t)iK;
                            int b = warph;
                            for (; b + 56 < nb; b += 64) {
                                float wv[8], xv[8];
#pragma unroll
                                for (int u = 0; u < 8; u++) {
                                    const int bb = b + u * 8;
                                    wv[u] = wr[bb * 32 + lane];
                                    xv[u] = xr[bb * 32 + lane];
                                }
#pragma unroll
                                for (int u = 0; u < 8; u++) {
                                    acc += wv[u] * xv[u];
                                }
                            }
                            for (; b < nb; b += 8) {
                                acc += wr[b * 32 + lane] * xr[b * 32 + lane];
                            }
                        }
                        for (int off = 16; off > 0; off >>= 1) {
                            acc += sycl::shift_group_left(sg, acc, off);
                        }
                        if (lane == 0) {
                            red[row * 8 + warph] = acc;
                        }
                    } else if (lane == 0) {
                        red[row * 8 + warph] = 0.f;
                    }
                } else {
                    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                    if (row < iN) {
                        const float *wp = (const float *)inj_w + (size_t)row * (size_t)iK;
                        const float *xp = ix;
                        const int tidh = warph * 32 + lane;
                        if constexpr (INJ_KIND == 2) {
                            const int n4 = iK >> 2;
                            const float4 *w4 = (const float4 *)wp;
                            const float4 *x4 = (const float4 *)xp;
                            int i = tidh;
                            for (; i + 3 * 256 < n4; i += 1024) {
                                const float4 w0 = w4[i], x0 = x4[i];
                                const float4 w1 = w4[i + 256], x1 = x4[i + 256];
                                const float4 w2 = w4[i + 512], x2 = x4[i + 512];
                                const float4 w3 = w4[i + 768], x3 = x4[i + 768];
                                a0 += w0.x() * x0.x();
                                a1 += w0.y() * x0.y();
                                a2 += w0.z() * x0.z();
                                a3 += w0.w() * x0.w();
                                a0 += w1.x() * x1.x();
                                a1 += w1.y() * x1.y();
                                a2 += w1.z() * x1.z();
                                a3 += w1.w() * x1.w();
                                a0 += w2.x() * x2.x();
                                a1 += w2.y() * x2.y();
                                a2 += w2.z() * x2.z();
                                a3 += w2.w() * x2.w();
                                a0 += w3.x() * x3.x();
                                a1 += w3.y() * x3.y();
                                a2 += w3.z() * x3.z();
                                a3 += w3.w() * x3.w();
                            }
                            for (; i < n4; i += 256) {
                                const float4 wv = w4[i], xv = x4[i];
                                a0 += wv.x() * xv.x();
                                a1 += wv.y() * xv.y();
                                a2 += wv.z() * xv.z();
                                a3 += wv.w() * xv.w();
                            }
                        } else {
                            for (int k = tidh; k < iK; k += 256) {
                                a0 += wp[k] * xp[k];
                            }
                        }
                        float v = (a0 + a1) + (a2 + a3);
                        v = sycl::reduce_over_group(sg, v, sycl::plus<float>());
                        if (lane == 0) {
                            red[row * 8 + warph] = v;
                        }
                    } else if (lane == 0) {
                        red[row * 8 + warph] = 0.f;
                    }
                }
            } else {
                const bool inj_wg = gid < 2;
                const int wid = inj_wg ? sgid - 16 : sgid;
                const int stride = inj_wg ? 16 : 32;
                for (int t = wid; t < cpw; t += stride) {
                    const int cl = t;
                    const int c = cbase + cl;
                    const int lstr = lane >> 3;
                    const int lgrp = lane & 7;
                    const int8_t *wrow = up_w8 + ((size_t)lstr * (size_t)n_embd + (size_t)c) * KUP;
                    const uint4 w0 = *reinterpret_cast<const uint4 *>(wrow + (size_t)lgrp * 32);
                    const uint4 w1 = *reinterpret_cast<const uint4 *>(wrow + (size_t)lgrp * 32 + 16);
                    const int *xp = xq_s.get_multi_ptr<sycl::access::decorated::no>().get() + (size_t)lgrp * 8;
                    int32_t qd = 0;
                    qd = dp4a_s8s8((int32_t)xp[0], w0.x(), qd);
                    qd = dp4a_s8s8((int32_t)xp[1], w0.y(), qd);
                    qd = dp4a_s8s8((int32_t)xp[2], w0.z(), qd);
                    qd = dp4a_s8s8((int32_t)xp[3], w0.w(), qd);
                    qd = dp4a_s8s8((int32_t)xp[4], w1.x(), qd);
                    qd = dp4a_s8s8((int32_t)xp[5], w1.y(), qd);
                    qd = dp4a_s8s8((int32_t)xp[6], w1.z(), qd);
                    qd = dp4a_s8s8((int32_t)xp[7], w1.w(), qd);
                    const uint16_t wsv = sw_s[(size_t)lane * 70 + (size_t)cl];
                    float acc = 0.f;
                    acc += hc_up_h2f(asa_s[lgrp]) * hc_up_h2f(wsv) * (float)qd;
                    float rs[4];
#pragma unroll
                    for (int sd = 0; sd < 4; sd++) {
                        float v = sycl::permute_group_by_xor(sg, acc, sd * 8);
                        if (lane >= 8) {
                            v = 0.f;
                        }
                        const float r = sycl::reduce_over_group(sg, v, sycl::plus<float>());
                        rs[sd] = r;
                        if (lane == 0 && gate_out) {
                            gate_out[(size_t)sd * (size_t)n_embd + (size_t)c] = r;
                        }
                    }
                    if (lane == 0) {
                        float a = 0.f;
                        for (int ss = 0; ss < hc; ss++) {
                            a += xn_out[(size_t)ss * (size_t)n_embd + (size_t)c] * sigmoid_f(rs[ss]);
                        }
                        mixed_out[(size_t)c] = a / (float)hc;
                    }
                }
            }
            if (gid < 2) {
                sycl::group_barrier(it.get_group());
                if (lid < 2) {
                    const int row = gid * 2 + lid;
                    float sum = red[row * 8 + 0];
                    for (int i = 1; i < 8; i++) {
                        sum += red[row * 8 + i];
                    }
                    inj_out[row] = sum;
                }
            }
        });
    });
}

bool q4_hc_sublayer_coop_launch(queue & q, bool do_combine, float * residual, const float * block_out,
                                const float * inject_old, const float * norm_w, float * xn_out, int8_t * xq,
                                uint16_t * asa, float eps, const int8_t * down_w8, const uint16_t * down_wsc_t,
                                float * lo_out, const int8_t * up_w8, const uint16_t * up_wsc, float * gate_out,
                                const void * inj_w, const float * inj_f32, uint32_t inj_type, const float * ix,
                                int ixs, float * inj_out, int iK, int iN, float * mixed_out, int hc, int n_embd,
                                int lowr, float post_silu_scale, uint32_t * bar, sycl::event * ev_out) {
    const si::dev::profile & hdp = si::dev::for_queue(q);
    if (!si::dev::profile_flag(q, "PF_Q4_HC_COOP", hdp.decode.hc_coop != 0)) {
        return false;
    }
    if (si::dev::profile_int(q, "PF_Q4_HC_COOP_WGS", hdp.shape.hc_coop_wgs) != kHcCoopNWG) {
        return false;
    }
    if (si::dev::wg_clamped_for_queue(q, 1024) < 1024) {
        return false;
    }
    if (!si::dev::profile_flag(q, "PF_Q4_HCDN_DIST", hdp.decode.hcdn_dist != 0)) {
        return false;
    }
    if (hc != 4 || n_embd != 2048 || lowr != 256 || iK != 8192 || iN != 4) {
        return false;
    }
    if (!bar || !down_w8 || !down_wsc_t || !up_w8 || !up_wsc || !lo_out || !xn_out || !inj_w || !inj_out
        || !mixed_out || !ix) {
        return false;
    }
    if (!xq || !asa) {
        return false;
    }
    if (do_combine && (!residual || !block_out || !inject_old || !norm_w)) {
        return false;
    }
    int kind = -1;
    if (inj_type == 8) {
        if (inj_f32) {
            kind = 3;
            inj_w = inj_f32;
        } else {
            kind = 0;
        }
    } else if (inj_type != 7 && inj_type != 30) {
        const bool v4 =
                ((iK & 3) == 0) && ((ixs & 3) == 0) && (((uintptr_t)inj_w & 15) == 0)
                && (((uintptr_t)ix & 15) == 0);
        kind = v4 ? 2 : 1;
    }
    if (kind < 0) {
        return false;
    }
    sycl::event ev;
    switch (kind) {
    case 0:
        ev = hc_sublayer_coop_impl<0>(q, do_combine, residual, block_out, inject_old, norm_w, xn_out, xq, asa, eps,
                                      down_w8, down_wsc_t, lo_out, up_w8, up_wsc, gate_out, inj_w, ix, iK, iN, inj_out,
                                      mixed_out, hc, n_embd, lowr, post_silu_scale, bar);
        break;
    case 1:
        ev = hc_sublayer_coop_impl<1>(q, do_combine, residual, block_out, inject_old, norm_w, xn_out, xq, asa, eps,
                                      down_w8, down_wsc_t, lo_out, up_w8, up_wsc, gate_out, inj_w, ix, iK, iN, inj_out,
                                      mixed_out, hc, n_embd, lowr, post_silu_scale, bar);
        break;
    case 2:
        ev = hc_sublayer_coop_impl<2>(q, do_combine, residual, block_out, inject_old, norm_w, xn_out, xq, asa, eps,
                                      down_w8, down_wsc_t, lo_out, up_w8, up_wsc, gate_out, inj_w, ix, iK, iN, inj_out,
                                      mixed_out, hc, n_embd, lowr, post_silu_scale, bar);
        break;
    default:
        ev = hc_sublayer_coop_impl<3>(q, do_combine, residual, block_out, inject_old, norm_w, xn_out, xq, asa, eps,
                                      down_w8, down_wsc_t, lo_out, up_w8, up_wsc, gate_out, inj_w, ix, iK, iN, inj_out,
                                      mixed_out, hc, n_embd, lowr, post_silu_scale, bar);
        break;
    }
    if (ev_out) {
        *ev_out = ev;
    }
    return true;
}

void q4_repeat_launch(queue & q, const float * emb, float * residual, int n_tok, int n_embd, int hc) {
    q.parallel_for(range<2>((size_t)n_tok * hc, (size_t)n_embd), [=](id<2> id) {
        const int j = (int)id[0];
        const int c = (int)id[1];
        residual[(size_t)j * n_embd + c] = emb[(size_t)(j / hc) * n_embd + c];
    });
}



void q4_moe_reduce_gate_combine_launch(queue & q, const float * acc, const float * wts, int top_k, int n_tok,
                                       int n_embd, const void * gate, uint32_t gtype, const float * mixed,
                                       int x_stride, const float * shared, int sh_stride, const float * inject, int hc,
                                       float * residual, float * block_out, int out_stride,
                                       const float * sgate_pre) {
    static const bool prefetch = si::env::i32("PF_Q4_SHPREF", 1) != 0;
    static const bool acc_pref = si::env::i32("PF_Q4_TAIL_PREF", 0) != 0;
    if (!gate) {
        moe_reduce_gate_combine_impl<GGML_TYPE_F32>(q, acc, wts, top_k, n_tok, n_embd, nullptr, mixed, x_stride,
                                                    shared, sh_stride, inject, hc, residual, block_out, out_stride,
                                                    prefetch, acc_pref, sgate_pre);
    } else if (gtype == GGML_TYPE_BF16) {
        moe_reduce_gate_combine_impl<GGML_TYPE_BF16>(q, acc, wts, top_k, n_tok, n_embd, (const char *)gate, mixed,
                                                     x_stride, shared, sh_stride, inject, hc, residual, block_out,
                                                     out_stride, prefetch, acc_pref, sgate_pre);
    } else if (gtype == GGML_TYPE_F16) {
        moe_reduce_gate_combine_impl<GGML_TYPE_F16>(q, acc, wts, top_k, n_tok, n_embd, (const char *)gate, mixed,
                                                    x_stride, shared, sh_stride, inject, hc, residual, block_out,
                                                    out_stride, prefetch, acc_pref, sgate_pre);
    } else {
        moe_reduce_gate_combine_impl<GGML_TYPE_F32>(q, acc, wts, top_k, n_tok, n_embd, (const char *)gate, mixed,
                                                    x_stride, shared, sh_stride, inject, hc, residual, block_out,
                                                    out_stride, prefetch, acc_pref, sgate_pre);
    }
}

void q4_moe_reduce_gate_combine_shdn_launch(queue & q, const float * acc, const float * wts, int top_k, int n_tok,
                                            int n_embd, const void * gate, uint32_t gtype, const float * mixed,
                                            int x_stride, const float * sh_h, const float * sh_up, int sh_stride, int sh_K, int sh_N,
                                            const int8_t * sh_w8, const uint16_t * sh_wsc, const float * inject,
                                            int hc, float * residual, float * block_out, int out_stride,
                                            const float * sgate_pre) {
    static const bool prefetch = si::env::i32("PF_Q4_SHPREF", 1) != 0;
    static const bool acc_pref = si::env::i32("PF_Q4_TAIL_PREF", 0) != 0;
    if (!gate) {
        moe_reduce_gate_combine_shdn_impl<GGML_TYPE_F32>(
            q, acc, wts, top_k, n_tok, n_embd, nullptr, mixed, x_stride, sh_h, sh_up, sh_stride, sh_K, sh_N, sh_w8, sh_wsc,
            inject, hc, residual, block_out, out_stride, prefetch, acc_pref, sgate_pre);
    } else if (gtype == GGML_TYPE_BF16) {
        moe_reduce_gate_combine_shdn_impl<GGML_TYPE_BF16>(
            q, acc, wts, top_k, n_tok, n_embd, (const char *)gate, mixed, x_stride, sh_h, sh_up, sh_stride, sh_K, sh_N, sh_w8,
            sh_wsc, inject, hc, residual, block_out, out_stride, prefetch, acc_pref, sgate_pre);
    } else if (gtype == GGML_TYPE_F16) {
        moe_reduce_gate_combine_shdn_impl<GGML_TYPE_F16>(
            q, acc, wts, top_k, n_tok, n_embd, (const char *)gate, mixed, x_stride, sh_h, sh_up, sh_stride, sh_K, sh_N, sh_w8,
            sh_wsc, inject, hc, residual, block_out, out_stride, prefetch, acc_pref, sgate_pre);
    } else {
        moe_reduce_gate_combine_shdn_impl<GGML_TYPE_F32>(
            q, acc, wts, top_k, n_tok, n_embd, (const char *)gate, mixed, x_stride, sh_h, sh_up, sh_stride, sh_K, sh_N, sh_w8,
            sh_wsc, inject, hc, residual, block_out, out_stride, prefetch, acc_pref, sgate_pre);
    }
}


} // namespace si
