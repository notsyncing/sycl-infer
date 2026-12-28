// qwen4exp MTP-verify (M = 2..9 rows) kernels for the 35B geometry.
//
// Shared-expert + HC M-row kernels (round 14 shared/HC) and GDN +
// attention M-row kernels (round 14 GDN/attention) live in this translation
// unit; both share the same grouped-int8 activation-quantization contract.
#include "kernels.h"
#include "kernel_utils.h"
#include "dp4a.h"
#include "device/device_profile.h"
#include "common/env.h"

namespace si {

using namespace sycl;
using namespace si::kd;
namespace {

static inline float vfy_h2f(uint16_t h) {
    sycl::half x;
    __builtin_memcpy((void *)&x, &h, sizeof(x));
    return (float)x;
}
static inline uint16_t vfy_f2h(float f) {
    sycl::half h(f);
    uint16_t b;
    __builtin_memcpy((void *)&b, &h, sizeof(b));
    return b;
}
// Per-32-value group quantization into SLM: 8 lanes per group, each holding a
// float4 (4 values), so one warp covers four groups.  Same scale/round/clamp
// arithmetic as act_quant_grp_launch.
template <int M, int K, int NG>
static inline void vfy_quant_slm(const float * x, int8_t * xq_s, uint16_t * asa_s, const sub_group & sg, int lane,
                                 int warp, int nwarps) {
    const int sub = lane & 7;
    const int gsub = lane >> 3;
    for (int gi = warp * 4; gi < M * NG; gi += nwarps * 4) {
        const int idx = gi + gsub;
        if (idx < M * NG) {
            const int m = idx / NG;
            const int g = idx - m * NG;
            const float4 v4 = *reinterpret_cast<const float4 *>(x + (size_t)m * K + (size_t)g * 32 + sub * 4);
            float mx = sycl::fmax(sycl::fmax(sycl::fabs(v4.x()), sycl::fabs(v4.y())),
                                  sycl::fmax(sycl::fabs(v4.z()), sycl::fabs(v4.w())));
            mx = sycl::fmax(mx, sycl::permute_group_by_xor(sg, mx, 1));
            mx = sycl::fmax(mx, sycl::permute_group_by_xor(sg, mx, 2));
            mx = sycl::fmax(mx, sycl::permute_group_by_xor(sg, mx, 4));
            const float sc = mx > 0.f ? mx / 127.0f : 1.0f;
            const float inv = 1.0f / sc;
            uint32_t qword = 0;
            const float vv[4] = {v4.x(), v4.y(), v4.z(), v4.w()};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int qi = (int)sycl::round(vv[j] * inv);
                const int8_t qv = (int8_t)sycl::max(-127, sycl::min(127, qi));
                qword |= (uint32_t)(uint8_t)qv << (8 * j);
            }
            *reinterpret_cast<uint32_t *>(xq_s + (size_t)m * K + (size_t)g * 32 + sub * 4) = qword;
            if (sub == 0) {
                asa_s[(size_t)m * NG + g] = vfy_f2h(sc);
            }
        }
    }
}

template <int M>
static void shared_gateup_impl(queue & q, const float * x, const int8_t * gw, const uint16_t * gsc,
                               const int8_t * uw, const uint16_t * usc, float * hout, int nc) {
    constexpr int K = 2048, NG = 64, N = 512;
    constexpr int W = 4;
    constexpr int TX = 128; // per column: 4 warps of 32 lanes
    const int tx = nc * TX;
    const int nwarps = nc * W;
    const int nwg = N / nc;
    q.submit([&](handler & h) {
        local_accessor<int8_t, 1> xq_s((size_t)M * K, h);
        local_accessor<uint16_t, 1> asa_s((size_t)M * NG, h);
        local_accessor<uint16_t, 1> sc_s((size_t)2 * NG * nc, h);
        local_accessor<float, 1> part_s((size_t)nc * 2 * M * W, h);
        h.parallel_for(nd_range<1>((size_t)nwg * tx, tx),
                       [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int lid = (int)it.get_local_id(0);
            const int warp = lid / 32;
            const int lane = lid % 32;
            const int gid = (int)it.get_group(0);
            const int n0 = gid * nc;
            const sub_group sg = it.get_sub_group();
            vfy_quant_slm<M, K, NG>(x, xq_s.get_multi_ptr<access::decorated::no>().get(),
                                    asa_s.get_multi_ptr<access::decorated::no>().get(), sg, lane, warp, nwarps);
            for (int i = lid; i < 2 * NG * nc; i += tx) {
                const int which = i / (NG * nc);
                const int rem = i - which * NG * nc;
                const int g = rem / nc;
                const int cl = rem - g * nc;
                const int n = n0 + cl;
                sc_s[((size_t)which * NG + (size_t)g) * nc + cl] =
                        which ? usc[(size_t)g * N + n] : gsc[(size_t)g * N + n];
            }
            sycl::group_barrier(it.get_group());
            const int col = warp / W;
            const int wi = warp - col * W;
            const int n = n0 + col;
            const int gl = lane >> 1; // 16 groups per warp, 2 lanes per group
            const int part = lane & 1;
            const int g = wi * 16 + gl;
            const int8_t * xqb = xq_s.get_multi_ptr<access::decorated::no>().get();
            const int8_t * gwrow = gw + (size_t)n * K;
            const int8_t * uwrow = uw + (size_t)n * K;
            const float sg_ = vfy_h2f(sc_s[((size_t)0 * NG + (size_t)g) * nc + col]);
            const float su_ = vfy_h2f(sc_s[((size_t)1 * NG + (size_t)g) * nc + col]);
            const uint4 a = *reinterpret_cast<const uint4 *>(gwrow + (size_t)g * 32 + part * 16);
            const uint4 b = *reinterpret_cast<const uint4 *>(uwrow + (size_t)g * 32 + part * 16);
            const uint32_t gv[4] = {a.x(), a.y(), a.z(), a.w()};
            const uint32_t uv[4] = {b.x(), b.y(), b.z(), b.w()};
            float pg[M], pu[M];
#pragma unroll
            for (int m = 0; m < M; m++) {
                const uint4 xa = *reinterpret_cast<const uint4 *>(
                        xqb + (size_t)m * K + (size_t)g * 32 + part * 16);
                const uint32_t xv[4] = {xa.x(), xa.y(), xa.z(), xa.w()};
                int32_t ag = 0, au = 0;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    ag = dp4a_s8s8((int32_t)xv[j], (int32_t)gv[j], ag);
                    au = dp4a_s8s8((int32_t)xv[j], (int32_t)uv[j], au);
                }
                ag += sycl::permute_group_by_xor(sg, ag, 1);
                au += sycl::permute_group_by_xor(sg, au, 1);
                const float asa = vfy_h2f(asa_s[(size_t)m * NG + g]);
                const float agf = (part == 0) ? asa * sg_ * (float)ag : 0.f;
                const float auf = (part == 0) ? asa * su_ * (float)au : 0.f;
                pg[m] = sycl::reduce_over_group(sg, agf, sycl::plus<float>());
                pu[m] = sycl::reduce_over_group(sg, auf, sycl::plus<float>());
            }
            if (lane == 0) {
#pragma unroll
                for (int m = 0; m < M; m++) {
                    part_s[(((size_t)col * 2 + 0) * M + m) * W + wi] = pg[m];
                    part_s[(((size_t)col * 2 + 1) * M + m) * W + wi] = pu[m];
                }
            }
            sycl::group_barrier(it.get_group());
            for (int idx = lid; idx < nc * M; idx += tx) {
                const int col2 = idx / M;
                const int m = idx - col2 * M;
                float gs = 0.f, us = 0.f;
#pragma unroll
                for (int w = 0; w < W; w++) {
                    gs += part_s[(((size_t)col2 * 2 + 0) * M + m) * W + w];
                    us += part_s[(((size_t)col2 * 2 + 1) * M + m) * W + w];
                }
                hout[(size_t)m * N + (n0 + col2)] = silu_f(gs) * us;
            }
        });
    });
}

template <int M>
static void shared_down_impl(queue & q, const float * hf, const int8_t * dw, const uint16_t * dsc, float * out,
                             int nc) {
    constexpr int K = 512, NG = 16, N = 2048;
    const int tx = nc * 32;
    const int nwg = N / nc;
    q.submit([&](handler & h) {
        local_accessor<int8_t, 1> xq_s((size_t)M * K, h);
        local_accessor<uint16_t, 1> asa_s((size_t)M * NG, h);
        local_accessor<uint16_t, 1> sc_s((size_t)NG * nc, h);
        h.parallel_for(nd_range<1>((size_t)nwg * tx, tx),
                       [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int lid = (int)it.get_local_id(0);
            const int warp = lid / 32;
            const int lane = lid % 32;
            const int gid = (int)it.get_group(0);
            const int n0 = gid * nc;
            const sub_group sg = it.get_sub_group();
            vfy_quant_slm<M, K, NG>(hf, xq_s.get_multi_ptr<access::decorated::no>().get(),
                                    asa_s.get_multi_ptr<access::decorated::no>().get(), sg, lane, warp, nc);
            for (int i = lid; i < NG * nc; i += tx) {
                const int g = i / nc;
                const int cl = i - g * nc;
                sc_s[(size_t)g * nc + cl] = dsc[(size_t)g * N + (n0 + cl)];
            }
            sycl::group_barrier(it.get_group());
            const int n = n0 + warp;
            const int gl = lane >> 1; // 16 groups, 2 lanes per group
            const int part = lane & 1;
            const int g = gl;
            const int8_t * xqb = xq_s.get_multi_ptr<access::decorated::no>().get();
            const int8_t * dwrow = dw + (size_t)n * K;
            const float sw = vfy_h2f(sc_s[(size_t)g * nc + warp]);
            const uint4 wv4 = *reinterpret_cast<const uint4 *>(dwrow + (size_t)g * 32 + part * 16);
            const uint32_t wv[4] = {wv4.x(), wv4.y(), wv4.z(), wv4.w()};
#pragma unroll
            for (int m = 0; m < M; m++) {
                const uint4 xa = *reinterpret_cast<const uint4 *>(
                        xqb + (size_t)m * K + (size_t)g * 32 + part * 16);
                const uint32_t xv[4] = {xa.x(), xa.y(), xa.z(), xa.w()};
                int32_t qd = 0;
#pragma unroll
                for (int j = 0; j < 4; j++) qd = dp4a_s8s8((int32_t)xv[j], (int32_t)wv[j], qd);
                qd += sycl::permute_group_by_xor(sg, qd, 1);
                const float term = (part == 0) ? vfy_h2f(asa_s[(size_t)m * NG + g]) * sw * (float)qd : 0.f;
                const float acc = sycl::reduce_over_group(sg, term, sycl::plus<float>());
                if (lane == 0) {
                    out[(size_t)m * N + n] = acc;
                }
            }
        });
    });
}

template <int M>
static void hc_up_mix_impl(queue & q, const float * lo, const int8_t * upw8, const uint16_t * upwsc, int n_up_rows,
                           const float * iw, int iK, int iN, const float * xn, float * inj_out, float * mixed,
                           float * gate_out) {
    constexpr int K = 256, NG = 8, C_PER_WG = 16, NEMBD = 2048, HC = 4, WG = 512;
    const int mix_groups = NEMBD / C_PER_WG;
    const int inj_groups = (M * iN + 1) / 2;
    const int total_groups = mix_groups + inj_groups;
    const int n4 = iK >> 2;
    q.submit([&](handler & h) {
        local_accessor<int8_t, 1> xq_s((size_t)M * K, h);
        local_accessor<uint16_t, 1> asa_s((size_t)M * NG, h);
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
                vfy_quant_slm<M, K, NG>(lo, xq_s.get_multi_ptr<access::decorated::no>().get(),
                                        asa_s.get_multi_ptr<access::decorated::no>().get(), sg, lane, sgid, 16);
                {
                    const int cl = tid & (C_PER_WG - 1);
                    const int s = (tid >> 4) & 3;
                    const int g = tid >> 6;
                    const int row = s * NEMBD + cbase + cl;
                    sw_s[((size_t)g * 4 + (size_t)s) * C_PER_WG + (size_t)cl] =
                            upwsc[(size_t)g * (size_t)n_up_rows + (size_t)row];
                }
                sycl::group_barrier(it.get_group());
                const int cl = sgid;
                const int c = cbase + cl;
                const int lstr = lane >> 3;
                const int lgrp = lane & 7;
                const int8_t * wrow = upw8 + ((size_t)lstr * (size_t)NEMBD + (size_t)c) * K;
                const uint4 w0 = *reinterpret_cast<const uint4 *>(wrow + (size_t)lgrp * 32);
                const uint4 w1 = *reinterpret_cast<const uint4 *>(wrow + (size_t)lgrp * 32 + 16);
                const uint16_t wsv = sw_s[((size_t)lgrp * 4 + (size_t)lstr) * C_PER_WG + (size_t)cl];
                const float wsv_f = vfy_h2f(wsv);
                const int * xqb =
                        reinterpret_cast<const int *>(xq_s.get_multi_ptr<access::decorated::no>().get());
#pragma unroll
                for (int m = 0; m < M; m++) {
                    const int * xp = xqb + (size_t)m * (K / 4) + (size_t)lgrp * 8;
                    const float asa_f = vfy_h2f(asa_s[(size_t)m * NG + lgrp]);
                    int32_t qd = 0;
                    qd = dp4a_s8s8(xp[0], (int32_t)w0.x(), qd);
                    qd = dp4a_s8s8(xp[1], (int32_t)w0.y(), qd);
                    qd = dp4a_s8s8(xp[2], (int32_t)w0.z(), qd);
                    qd = dp4a_s8s8(xp[3], (int32_t)w0.w(), qd);
                    qd = dp4a_s8s8(xp[4], (int32_t)w1.x(), qd);
                    qd = dp4a_s8s8(xp[5], (int32_t)w1.y(), qd);
                    qd = dp4a_s8s8(xp[6], (int32_t)w1.z(), qd);
                    qd = dp4a_s8s8(xp[7], (int32_t)w1.w(), qd);
                    float r = asa_f * wsv_f * (float)qd;
                    r += sycl::permute_group_by_xor(sg, r, 1);
                    r += sycl::permute_group_by_xor(sg, r, 2);
                    r += sycl::permute_group_by_xor(sg, r, 4);
                    if (gate_out && lgrp == 0) {
                        gate_out[((size_t)m * 4 + (size_t)lstr) * (size_t)NEMBD + (size_t)c] = r;
                    }
                    // Each stream segment's lgrp==0 lane loads its own xn and
                    // evaluates its sigmoid in parallel (4 lanes, not 1); the
                    // xor gathers preserve the s0+s1+s2+s3 add order.
                    const float contrib =
                            (lgrp == 0) ? xn[((size_t)m * 4 + (size_t)lstr) * (size_t)NEMBD + (size_t)c] * sigmoid_f(r)
                                        : 0.f;
                    const float s1 = sycl::permute_group_by_xor(sg, contrib, 8);
                    const float s2 = sycl::permute_group_by_xor(sg, contrib, 16);
                    const float s3 = sycl::permute_group_by_xor(sg, contrib, 24);
                    if (lane == 0) {
                        float a = contrib + s1;
                        a += s2;
                        a += s3;
                        mixed[(size_t)m * NEMBD + (size_t)c] = a / (float)HC;
                    }
                }
            } else {
                const int ig = gid - mix_groups;
                const int half = tid >> 8;
                const int tidh = tid & 255;
                const int idx = ig * 2 + half;
                const int row = idx % iN;
                const int tok = idx / iN;
                const int warph = (tidh >> 5) & 7;
                float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                if (idx < M * iN) {
                    const float * wp = iw + (size_t)row * (size_t)iK;
                    const float * xp = xn + (size_t)tok * (size_t)iK;
                    const float4 * w4 = (const float4 *)wp;
                    const float4 * x4 = (const float4 *)xp;
                    int i = tidh;
                    for (; i + 3 * 256 < n4; i += 1024) {
                        const float4 w0 = w4[i], x0 = x4[i];
                        const float4 w1 = w4[i + 256], x1 = x4[i + 256];
                        const float4 w2 = w4[i + 512], x2 = x4[i + 512];
                        const float4 w3 = w4[i + 768], x3 = x4[i + 768];
                        a0 += w0.x() * x0.x(); a1 += w0.y() * x0.y(); a2 += w0.z() * x0.z(); a3 += w0.w() * x0.w();
                        a0 += w1.x() * x1.x(); a1 += w1.y() * x1.y(); a2 += w1.z() * x1.z(); a3 += w1.w() * x1.w();
                        a0 += w2.x() * x2.x(); a1 += w2.y() * x2.y(); a2 += w2.z() * x2.z(); a3 += w2.w() * x2.w();
                        a0 += w3.x() * x3.x(); a1 += w3.y() * x3.y(); a2 += w3.z() * x3.z(); a3 += w3.w() * x3.w();
                    }
                    for (; i < n4; i += 256) {
                        const float4 wv = w4[i], xv = x4[i];
                        a0 += wv.x() * xv.x(); a1 += wv.y() * xv.y(); a2 += wv.z() * xv.z(); a3 += wv.w() * xv.w();
                    }
                    float v = (a0 + a1) + (a2 + a3);
                    v = sycl::reduce_over_group(sg, v, sycl::plus<float>());
                    if (lane == 0) inj_red[(size_t)half * 8 + (size_t)warph] = v;
                } else if (lane == 0) {
                    inj_red[(size_t)half * 8 + (size_t)warph] = 0.f;
                }
                sycl::group_barrier(it.get_group());
                if (tidh == 0 && idx < M * iN) {
                    float s = inj_red[(size_t)half * 8 + 0];
                    for (int i = 1; i < 8; i++) s += inj_red[(size_t)half * 8 + (size_t)i];
                    inj_out[(size_t)tok * (size_t)iN + row] = s;
                }
            }
        });
    });
}

} // namespace

bool q4_shared_gateup_verify_launch(queue & q, const float * x, const int8_t * gw, const uint16_t * gsc,
                                    const int8_t * uw, const uint16_t * usc, float * hout, int M, int nc, int n_embd,
                                    int n_ff) {
    if (!x || !gw || !gsc || !uw || !usc || !hout || n_embd != 2048 || n_ff != 512 || M < 2 || M > 9 || nc <= 0
        || nc > 8 || (512 % nc) != 0) {
        return false;
    }
    const int tx = nc * 128;
    if (si::dev::wg_clamped_for_queue(q, tx) < tx) {
        return false;
    }
#define VFY_GU(mm)                                                                                                     \
    case mm:                                                                                                           \
        shared_gateup_impl<mm>(q, x, gw, gsc, uw, usc, hout, nc);                                                      \
        return true;
    switch (M) {
        VFY_GU(2)
        VFY_GU(3)
        VFY_GU(4)
        VFY_GU(5)
        VFY_GU(6)
        VFY_GU(7)
        VFY_GU(8)
        VFY_GU(9)
    default:
        return false;
    }
#undef VFY_GU
}

bool q4_shared_down_verify_launch(queue & q, const float * h, const int8_t * dw, const uint16_t * dsc, float * out,
                                  int M, int nc, int K, int N) {
    if (!h || !dw || !dsc || !out || K != 512 || N != 2048 || M < 2 || M > 9 || nc <= 0 || nc > 32
        || (2048 % nc) != 0) {
        return false;
    }
    const int tx = nc * 32;
    if (si::dev::wg_clamped_for_queue(q, tx) < tx) {
        return false;
    }
#define VFY_DN(mm)                                                                                                     \
    case mm:                                                                                                           \
        shared_down_impl<mm>(q, h, dw, dsc, out, nc);                                                                  \
        return true;
    switch (M) {
        VFY_DN(2)
        VFY_DN(3)
        VFY_DN(4)
        VFY_DN(5)
        VFY_DN(6)
        VFY_DN(7)
        VFY_DN(8)
        VFY_DN(9)
    default:
        return false;
    }
#undef VFY_DN
}

bool q4_hc_up_mix_verify_launch(queue & q, const float * lo, const int8_t * upw8, const uint16_t * upwsc, int n_up_rows,
                                const float * iw_f32, int iK, int iN, const float * xn, float * inj_out, float * mixed,
                                float * gate_out, int M, int n_embd, int hc) {
    if (!lo || !upw8 || !upwsc || !iw_f32 || !xn || !inj_out || !mixed || n_embd != 2048 || hc != 4 || n_up_rows != 8192
        || iK != 8192 || iN != 4 || M < 2 || (M > 9 && M != 16) || (((uintptr_t)iw_f32 & 15) != 0)
        || (((uintptr_t)xn & 15) != 0)) {
        return false;
    }
    if (si::dev::wg_clamped_for_queue(q, 512) < 512) {
        return false;
    }
#define VFY_HC(mm)                                                                                                     \
    case mm:                                                                                                           \
        hc_up_mix_impl<mm>(q, lo, upw8, upwsc, n_up_rows, iw_f32, iK, iN, xn, inj_out, mixed, gate_out);              \
        return true;
    switch (M) {
        VFY_HC(2)
        VFY_HC(3)
        VFY_HC(4)
        VFY_HC(5)
        VFY_HC(6)
        VFY_HC(7)
        VFY_HC(8)
        VFY_HC(9)
        VFY_HC(16)
    default:
        return false;
    }
#undef VFY_HC
}

namespace {

static inline float qv_h2f(uint16_t h) {
    sycl::half x;
    __builtin_memcpy((void *)&x, &h, sizeof(x));
    return (float)x;
}

static inline uint16_t qv_f2h(float v) {
    sycl::half h(v);
    uint16_t bits;
    __builtin_memcpy((void *)&bits, &h, sizeof(bits));
    return bits;
}

// Phase 1: quantize M activation rows [M][x_stride] into SLM, per 32-value
// group symmetric int8 (exactly act_quant_grp_launch's arithmetic).  `sg` is
// the warp index inside the work-group (one 32-lane subgroup per warp here).
static inline void qv_quant_rows(const float * x, int x_stride, int M, int ng, int APAD, int sg, int RB, int lane,
                                 const sub_group & sgg, int8_t * xq_b, uint16_t * asa_s) {
    for (int task = sg; task < M * ng; task += RB) {
        const int m = task / ng;
        const int g = task - m * ng;
        const int idx = g * 32 + lane;
        const float v = x[(size_t)m * (size_t)x_stride + (size_t)idx];
        const float mx = reduce_over_group(sgg, sycl::fabs(v), sycl::maximum<float>());
        const float sc = mx > 0.f ? mx / 127.0f : 1.0f;
        const float inv = 1.0f / sc;
        const int qi = (int)sycl::round(v * inv);
        const int8_t q8 = (int8_t)sycl::max(-127, sycl::min(127, qi));
        if (lane == 0) {
            asa_s[(size_t)m * (size_t)ng + (size_t)g] = qv_f2h(sc);
        }
        xq_b[(size_t)m * (size_t)ng * (size_t)APAD + (size_t)g * (size_t)APAD + (size_t)lane] = q8;
    }
}

// SG-lane / C=2 activation quantizer for the C2 kernels: one 8-lane slice
// owns one 32-value group (4 values per lane), mirroring nat_gemm's subgroup
// width so the reduction and weight-column reuse match it.  SG=16 splits each
// group across two lanes (16 bytes each) to double the resident warps for the
// low-row shapes (wo, ssm_out) without changing the group scale.
template <int SG>
static inline void qv_quant_rows_sg(const float * x, int x_stride, int M, int ng, int APAD, int sg, int NSG,
                                    int lane, const sub_group & sgg, int8_t * xq_b, uint16_t * asa_s) {
    constexpr int G_PER = SG / 8;
    const int gpart = lane >> 3;
    const int lane8 = lane & 7;
    for (int task = sg * G_PER + gpart; task < M * ng; task += NSG * G_PER) {
        const int m = task / ng;
        const int g = task - m * ng;
        float v[4];
        float lmax = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int pos = lane8 * 4 + j;
            const float val = x[(size_t)m * (size_t)x_stride + (size_t)g * 32 + (size_t)pos];
            v[j] = val;
            lmax = sycl::fmax(lmax, sycl::fabs(val));
        }
        // Masks 1..4 stay inside each 8-lane slice for both SG=8 and SG=16.
        lmax = sycl::fmax(lmax, sycl::permute_group_by_xor(sgg, lmax, 1));
        lmax = sycl::fmax(lmax, sycl::permute_group_by_xor(sgg, lmax, 2));
        lmax = sycl::fmax(lmax, sycl::permute_group_by_xor(sgg, lmax, 4));
        const float sc = lmax > 0.f ? lmax / 127.0f : 1.0f;
        const float inv = 1.0f / sc;
        uint32_t packed = 0u;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int qi = (int)sycl::round(v[j] * inv);
            const int8_t q8 = (int8_t)sycl::max(-127, sycl::min(127, qi));
            packed |= (uint32_t)(uint8_t)q8 << (8 * j);
        }
        *reinterpret_cast<uint32_t *>(xq_b + (size_t)m * (size_t)ng * (size_t)APAD + (size_t)g * (size_t)APAD
                                      + (size_t)lane8 * 4) = packed;
        if (lane8 == 0) {
            asa_s[(size_t)m * (size_t)ng + (size_t)g] = qv_f2h(sc);
        }
    }
}

// SG=8 / C=2 multi-row grouped-int8 GEMV: one 8-lane subgroup owns C=2
// columns, a warp owns 8 columns, and the whole 512-thread work-group owns
// 128 columns.  The activation group is loaded once and reused for both
// columns and broadcast across the four subgroups of a warp (nat_gemm's
// geometry, with signed dp4a and no XOR correction).  Non-persistent: the
// callers' row counts fit in <=128 resident work-groups.
template <int M>
static void q4_verify_i8_gemv_c2_impl(queue & q, const i8_grp_seg s0, const i8_grp_seg s1, const i8_grp_seg s2,
                                      const i8_grp_seg s3, int total_rows, const float * x, int x_stride, int K) {
    const int ng = K / 32;
    constexpr int APAD = (M <= 7) ? 48 : 32;
    constexpr int SG = 8, C = 2, TX = 512;
    constexpr int NSG = TX / SG;
    constexpr int RB = NSG * C;
    const int nwg = (total_rows + RB - 1) / RB;
    q.submit([&](handler & h) {
        local_accessor<int, 1> xq_s((size_t)M * (size_t)ng * APAD / 4, h);
        local_accessor<uint16_t, 1> asa_s((size_t)M * (size_t)ng, h);
        h.parallel_for(nd_range<1>((size_t)nwg * TX, TX), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int lid = (int)it.get_local_id(0);
            const int sg = lid / SG;
            const int lane = lid % SG;
            const sub_group sgg = it.get_sub_group();
            int8_t * xq_b = reinterpret_cast<int8_t *>(xq_s.get_multi_ptr<sycl::access::decorated::no>().get());
            const int * xq_i = xq_s.get_multi_ptr<sycl::access::decorated::no>().get();
            const uint16_t * asa = asa_s.get_multi_ptr<sycl::access::decorated::no>().get();
            qv_quant_rows_sg<SG>(x, x_stride, M, ng, APAD, sg, NSG, lane, sgg, xq_b, asa_s.get_multi_ptr<sycl::access::decorated::no>().get());
            sycl::group_barrier(it.get_group());
            const int row0 = (int)it.get_group(0) * RB + sg * C;
            i8_grp_seg sv[C];
            int nv[C] = {0, 0};
            bool ok[C] = {false, false};
            for (int c = 0; c < C; c++) {
                const int row = row0 + c;
                if (row < total_rows) {
                    ok[c] = true;
                    if (row < s0.n_rows) {
                        sv[c] = s0;
                        nv[c] = row;
                    } else if (row < s0.n_rows + s1.n_rows) {
                        sv[c] = s1;
                        nv[c] = row - s0.n_rows;
                    } else if (row < s0.n_rows + s1.n_rows + s2.n_rows) {
                        sv[c] = s2;
                        nv[c] = row - s0.n_rows - s1.n_rows;
                    } else {
                        sv[c] = s3;
                        nv[c] = row - s0.n_rows - s1.n_rows - s2.n_rows;
                    }
                } else {
                    sv[c] = s0;
                }
            }
            float acc[M][C];
#pragma unroll
            for (int m = 0; m < M; m++) {
#pragma unroll
                for (int c = 0; c < C; c++) {
                    acc[m][c] = 0.f;
                }
            }
            for (int g = lane; g < ng; g += SG) {
                uint4 w0[C], w1[C];
                float scw[C];
                for (int c = 0; c < C; c++) {
                    if (ok[c]) {
                        const int sws = sv[c].wsc_stride > 0 ? sv[c].wsc_stride : sv[c].n_rows;
                        const int8_t * wr = sv[c].w8 + (size_t)nv[c] * (size_t)K + (size_t)g * 32;
                        w0[c] = *reinterpret_cast<const uint4 *>(wr);
                        w1[c] = *reinterpret_cast<const uint4 *>(wr + 16);
                        scw[c] = qv_h2f(sv[c].wsc[(size_t)g * (size_t)sws + (size_t)nv[c]]);
                    } else {
                        w0[c] = uint4(0, 0, 0, 0);
                        w1[c] = uint4(0, 0, 0, 0);
                        scw[c] = 0.f;
                    }
                }
#pragma unroll
                for (int m = 0; m < M; m++) {
                    const int * xp = xq_i + ((size_t)m * (size_t)ng + (size_t)g) * (APAD / 4);
                    const uint4 xe = *reinterpret_cast<const uint4 *>(xp);
                    const uint4 xo = *reinterpret_cast<const uint4 *>(xp + 4);
                    const float sa = qv_h2f(asa[(size_t)m * (size_t)ng + (size_t)g]);
#pragma unroll
                    for (int c = 0; c < C; c++) {
                        int32_t qd = 0;
                        qd = dp4a_s8s8((int32_t)xe.x(), (int32_t)w0[c].x(), qd);
                        qd = dp4a_s8s8((int32_t)xe.y(), (int32_t)w0[c].y(), qd);
                        qd = dp4a_s8s8((int32_t)xe.z(), (int32_t)w0[c].z(), qd);
                        qd = dp4a_s8s8((int32_t)xe.w(), (int32_t)w0[c].w(), qd);
                        qd = dp4a_s8s8((int32_t)xo.x(), (int32_t)w1[c].x(), qd);
                        qd = dp4a_s8s8((int32_t)xo.y(), (int32_t)w1[c].y(), qd);
                        qd = dp4a_s8s8((int32_t)xo.z(), (int32_t)w1[c].z(), qd);
                        qd = dp4a_s8s8((int32_t)xo.w(), (int32_t)w1[c].w(), qd);
                        acc[m][c] += sa * (scw[c] * (float)qd);
                    }
                }
            }
            for (int c = 0; c < C; c++) {
                if (!ok[c]) {
                    continue;
                }
#pragma unroll
                for (int m = 0; m < M; m++) {
                    const float tot = reduce_over_group(sgg, acc[m][c], plus<float>());
                    if (lane == 0) {
                        float v = sv[c].alpha * tot;
                        if (sv[c].residual) {
                            v += sv[c].residual[(size_t)m * (size_t)sv[c].out_stride + (size_t)nv[c]];
                        }
                        sv[c].out[(size_t)m * (size_t)sv[c].out_stride + (size_t)nv[c]] = v;
                    }
                }
            }
        });
    });
}

// SG=16 / C=2 form of the same GEMV: each 32-value group is split across a
// lane pair (16 bytes each) so the warp count doubles for the low-row shapes
// (wo, ssm_out) while the integer per-group dot stays exact.  The host requires
// every segment row count to be even, so a subgroup's two adjacent columns
// always live in one segment and the per-segment metadata is a single copy
// (keeps the SIMD16 register footprint under the spill threshold).
template <int M, int TX>
static void q4_verify_i8_gemv_c2_sg16_impl(queue & q, const i8_grp_seg s0, const i8_grp_seg s1,
                                           const i8_grp_seg s2, const i8_grp_seg s3, int total_rows, const float * x,
                                           int x_stride, int K) {
    const int ng = K / 32;
    constexpr int APAD = (M <= 7) ? 48 : 32;
    constexpr int SG = 16, C = 2;
    constexpr int NSG = TX / SG;
    constexpr int RB = NSG * C;
    const int nwg = (total_rows + RB - 1) / RB;
    q.submit([&](handler & h) {
        local_accessor<int, 1> xq_s((size_t)M * (size_t)ng * APAD / 4, h);
        local_accessor<uint16_t, 1> asa_s((size_t)M * (size_t)ng, h);
        h.parallel_for(nd_range<1>((size_t)nwg * TX, TX), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int lid = (int)it.get_local_id(0);
            const int sg = lid / SG;
            const int lane = lid % SG;
            const sub_group sgg = it.get_sub_group();
            int8_t * xq_b = reinterpret_cast<int8_t *>(xq_s.get_multi_ptr<sycl::access::decorated::no>().get());
            const int * xq_i = xq_s.get_multi_ptr<sycl::access::decorated::no>().get();
            const uint16_t * asa = asa_s.get_multi_ptr<sycl::access::decorated::no>().get();
            qv_quant_rows_sg<SG>(x, x_stride, M, ng, APAD, sg, NSG, lane, sgg, xq_b, asa_s.get_multi_ptr<sycl::access::decorated::no>().get());
            sycl::group_barrier(it.get_group());
            const int row0 = (int)it.get_group(0) * RB + sg * C;
            if (row0 >= total_rows) {
                return;
            }
            const bool ok1 = row0 + 1 < total_rows;
            int nv0 = row0;
            int8_t const * w8 = s0.w8;
            uint16_t const * wsc = s0.wsc;
            int sws = s0.wsc_stride > 0 ? s0.wsc_stride : s0.n_rows;
            float alpha = s0.alpha;
            float * out = s0.out;
            int ostr = s0.out_stride;
            const float * residual = s0.residual;
            if (row0 >= s0.n_rows) {
                if (row0 < s0.n_rows + s1.n_rows) {
                    nv0 = row0 - s0.n_rows;
                    w8 = s1.w8;
                    wsc = s1.wsc;
                    sws = s1.wsc_stride > 0 ? s1.wsc_stride : s1.n_rows;
                    alpha = s1.alpha;
                    out = s1.out;
                    ostr = s1.out_stride;
                    residual = s1.residual;
                } else if (row0 < s0.n_rows + s1.n_rows + s2.n_rows) {
                    nv0 = row0 - s0.n_rows - s1.n_rows;
                    w8 = s2.w8;
                    wsc = s2.wsc;
                    sws = s2.wsc_stride > 0 ? s2.wsc_stride : s2.n_rows;
                    alpha = s2.alpha;
                    out = s2.out;
                    ostr = s2.out_stride;
                    residual = s2.residual;
                } else {
                    nv0 = row0 - s0.n_rows - s1.n_rows - s2.n_rows;
                    w8 = s3.w8;
                    wsc = s3.wsc;
                    sws = s3.wsc_stride > 0 ? s3.wsc_stride : s3.n_rows;
                    alpha = s3.alpha;
                    out = s3.out;
                    ostr = s3.out_stride;
                    residual = s3.residual;
                }
            }
            float acc[M][C];
#pragma unroll
            for (int m = 0; m < M; m++) {
#pragma unroll
                for (int c = 0; c < C; c++) {
                    acc[m][c] = 0.f;
                }
            }
            const int lane_g = lane >> 1;
            const int part = lane & 1;
            const int8_t * wbase = w8 + (size_t)nv0 * (size_t)K;
            const uint16_t * wscb = wsc + (size_t)nv0;
            for (int base = 0; base < ng; base += 8) {
                const int g = base + lane_g;
                if (g < ng) {
                    uint4 wv[C];
                    float scw[C];
                    const int8_t * wr = wbase + (size_t)g * 32 + (size_t)part * 16;
                    wv[0] = *reinterpret_cast<const uint4 *>(wr);
                    wv[1] = ok1 ? *reinterpret_cast<const uint4 *>(wr + K) : uint4(0, 0, 0, 0);
                    scw[0] = 0.f;
                    scw[1] = 0.f;
                    if (part == 0) {
                        scw[0] = qv_h2f(wscb[(size_t)g * (size_t)sws]);
                        if (ok1) {
                            scw[1] = qv_h2f(wscb[(size_t)g * (size_t)sws + 1]);
                        }
                    }
#pragma unroll
                    for (int m = 0; m < M; m++) {
                        const int * xp = xq_i + ((size_t)m * (size_t)ng + (size_t)g) * (APAD / 4) + part * 4;
                        const uint4 xv = *reinterpret_cast<const uint4 *>(xp);
                        const float sa = qv_h2f(asa[(size_t)m * (size_t)ng + (size_t)g]);
#pragma unroll
                        for (int c = 0; c < C; c++) {
                            int32_t qd = 0;
                            qd = dp4a_s8s8((int32_t)xv.x(), (int32_t)wv[c].x(), qd);
                            qd = dp4a_s8s8((int32_t)xv.y(), (int32_t)wv[c].y(), qd);
                            qd = dp4a_s8s8((int32_t)xv.z(), (int32_t)wv[c].z(), qd);
                            qd = dp4a_s8s8((int32_t)xv.w(), (int32_t)wv[c].w(), qd);
                            qd += sycl::permute_group_by_xor(sgg, qd, 1);
                            if (part == 0) {
                                acc[m][c] += sa * (scw[c] * (float)qd);
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < C; c++) {
                if (c == 1 && !ok1) {
                    continue;
                }
#pragma unroll
                for (int m = 0; m < M; m++) {
                    const float tot = reduce_over_group(sgg, acc[m][c], plus<float>());
                    if (lane == 0) {
                        float v = alpha * tot;
                        if (residual) {
                            v += residual[(size_t)m * (size_t)ostr + (size_t)nv0 + (size_t)c];
                        }
                        out[(size_t)m * (size_t)ostr + (size_t)nv0 + (size_t)c] = v;
                    }
                }
            }
        });
    });
}

template <int M, int RB>
static void q4_verify_i8_gemv_impl(queue & q, const i8_grp_seg s0, const i8_grp_seg s1, const i8_grp_seg s2,
                                   const i8_grp_seg s3, int total_rows, const float * x, int x_stride, int K,
                                   int slots) {
    const int ng = K / 32;
    constexpr int APAD = (M <= 7) ? 48 : 32;
    constexpr int TX = RB * 32;
    const int full_wgs = (total_rows + RB - 1) / RB;
    const int nwg = (slots > 0 && slots < full_wgs) ? slots : full_wgs;
    q.submit([&](handler & h) {
        local_accessor<int, 1> xq_s((size_t)M * (size_t)ng * APAD / 4, h);
        local_accessor<uint16_t, 1> asa_s((size_t)M * (size_t)ng, h);
        h.parallel_for(nd_range<1>((size_t)nwg * TX, TX), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int lid = (int)it.get_local_id(0);
            const int sg = lid / 32;
            const int lane = lid % 32;
            const sub_group sgg = it.get_sub_group();
            int8_t * xq_b = reinterpret_cast<int8_t *>(xq_s.get_multi_ptr<sycl::access::decorated::no>().get());
            const int * xq_i = xq_s.get_multi_ptr<sycl::access::decorated::no>().get();
            const uint16_t * asa = asa_s.get_multi_ptr<sycl::access::decorated::no>().get();
            qv_quant_rows(x, x_stride, M, ng, APAD, sg, RB, lane, sgg, xq_b, asa_s.get_multi_ptr<sycl::access::decorated::no>().get());
            sycl::group_barrier(it.get_group());
            const int grp = (int)it.get_group(0);
            for (int tile = grp; tile < full_wgs; tile += nwg) {
                const int row = tile * RB + sg;
                if (row >= total_rows) {
                    continue;
                }
                i8_grp_seg S = s0;
                int n = row;
                if (row >= s0.n_rows) {
                    if (row < s0.n_rows + s1.n_rows) {
                        S = s1;
                        n = row - s0.n_rows;
                    } else if (row < s0.n_rows + s1.n_rows + s2.n_rows) {
                        S = s2;
                        n = row - s0.n_rows - s1.n_rows;
                    } else {
                        S = s3;
                        n = row - s0.n_rows - s1.n_rows - s2.n_rows;
                    }
                }
                const int sws = S.wsc_stride > 0 ? S.wsc_stride : S.n_rows;
                const int8_t * wrow = S.w8 + (size_t)n * (size_t)K;
                float acc[M];
#pragma unroll
                for (int m = 0; m < M; m++) {
                    acc[m] = 0.f;
                }
                for (int g = lane; g < ng; g += 32) {
                    const uint4 w0 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32);
                    const uint4 w1 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32 + 16);
                    const float scw = qv_h2f(S.wsc[(size_t)g * (size_t)sws + (size_t)n]);
#pragma unroll
                    for (int m = 0; m < M; m++) {
                        const int * xp = xq_i + ((size_t)m * (size_t)ng + (size_t)g) * (APAD / 4);
                        const uint4 xe = *reinterpret_cast<const uint4 *>(xp);
                        const uint4 xo = *reinterpret_cast<const uint4 *>(xp + 4);
                        int32_t qd = 0;
                        qd = dp4a_s8s8((int32_t)xe.x(), (int32_t)w0.x(), qd);
                        qd = dp4a_s8s8((int32_t)xe.y(), (int32_t)w0.y(), qd);
                        qd = dp4a_s8s8((int32_t)xe.z(), (int32_t)w0.z(), qd);
                        qd = dp4a_s8s8((int32_t)xe.w(), (int32_t)w0.w(), qd);
                        qd = dp4a_s8s8((int32_t)xo.x(), (int32_t)w1.x(), qd);
                        qd = dp4a_s8s8((int32_t)xo.y(), (int32_t)w1.y(), qd);
                        qd = dp4a_s8s8((int32_t)xo.z(), (int32_t)w1.z(), qd);
                        qd = dp4a_s8s8((int32_t)xo.w(), (int32_t)w1.w(), qd);
                        const float sa = qv_h2f(asa[(size_t)m * (size_t)ng + (size_t)g]);
                        acc[m] += sa * (scw * (float)qd);
                    }
                }
#pragma unroll
                for (int m = 0; m < M; m++) {
                    const float tot = reduce_over_group(sgg, acc[m], plus<float>());
                    if (lane == 0) {
                        float v = S.alpha * tot;
                        if (S.residual) {
                            v += S.residual[(size_t)m * (size_t)S.out_stride + (size_t)n];
                        }
                        S.out[(size_t)m * (size_t)S.out_stride + (size_t)n] = v;
                    }
                }
            }
        });
    });
}

template <int M, int SG>
static void q4_gdn_verify_pre_c2_impl(queue & q, const i8_grp_seg s0, const i8_grp_seg s1, const i8_grp_seg s2,
                                      const i8_grp_seg s3, const float * x, const step_info * info, float * conv_state,
                                      const float * conv_w, float * conv_out, int conv_dim, pc_snap snap,
                                      const float * dt_bias, const float * ssm_a, float * pre_bt, float * pre_g,
                                      float * qsave, int K, int n_k_heads, float norm_eps) {
    const int ng = K / 32;
    constexpr int APAD = (M <= 7) ? 48 : 32;
    constexpr int C = 2, TX = (SG == 16 ? 1024 : 512);
    constexpr int NSG = TX / SG;
    constexpr int RB = NSG * C;
    const int n_main = s0.n_rows + s1.n_rows;
    const int total_rows = n_main + s2.n_rows + s3.n_rows;
    const int nwg = (total_rows + RB - 1) / RB;
    const int special_wg = n_main / RB;
    const int n_heads = s2.n_rows;
    const int n_norm_groups = 2 * n_k_heads;
    q.submit([&](handler & h) {
        local_accessor<int, 1> xq_s((size_t)M * (size_t)ng * APAD / 4, h);
        local_accessor<uint16_t, 1> asa_s((size_t)M * (size_t)ng, h);
        local_accessor<float, 1> bb_s((size_t)2 * (size_t)M * (size_t)n_heads, h);
        local_accessor<float, 1> cv_s((size_t)M * 128, h);
        local_accessor<float, 1> red_s((size_t)M * 4, h);
        h.parallel_for(nd_range<1>((size_t)nwg * TX, TX), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int lid = (int)it.get_local_id(0);
            const int sg = lid / SG;
            const int lane = lid % SG;
            const sub_group sgg = it.get_sub_group();
            int8_t * xq_b = reinterpret_cast<int8_t *>(xq_s.get_multi_ptr<sycl::access::decorated::no>().get());
            const int * xq_i = xq_s.get_multi_ptr<sycl::access::decorated::no>().get();
            const uint16_t * asa = asa_s.get_multi_ptr<sycl::access::decorated::no>().get();
            qv_quant_rows_sg<SG>(x, K, M, ng, APAD, sg, NSG, lane, sgg, xq_b, asa_s.get_multi_ptr<sycl::access::decorated::no>().get());
            sycl::group_barrier(it.get_group());
            const int grp = (int)it.get_group(0);
            const int row0 = grp * RB + sg * C;
            i8_grp_seg sv[C];
            int nv[C] = {0, 0};
            int kind[C] = {-1, -1};
            bool ok[C] = {false, false};
            for (int c = 0; c < C; c++) {
                const int row = row0 + c;
                if (row < total_rows) {
                    ok[c] = true;
                    if (row < s0.n_rows) {
                        sv[c] = s0;
                        nv[c] = row;
                        kind[c] = 0;
                    } else if (row < n_main) {
                        sv[c] = s1;
                        nv[c] = row - s0.n_rows;
                        kind[c] = 1;
                    } else if (row < n_main + s2.n_rows) {
                        sv[c] = s2;
                        nv[c] = row - n_main;
                        kind[c] = 2;
                    } else {
                        sv[c] = s3;
                        nv[c] = row - n_main - s2.n_rows;
                        kind[c] = 3;
                    }
                } else {
                    sv[c] = s0;
                }
            }
            float acc[M][C];
#pragma unroll
            for (int m = 0; m < M; m++) {
#pragma unroll
                for (int c = 0; c < C; c++) {
                    acc[m][c] = 0.f;
                }
            }
            if constexpr (SG == 8) {
                for (int g = lane; g < ng; g += 8) {
                    uint4 w0[C], w1[C];
                    float scw[C];
#pragma unroll
                    for (int c = 0; c < C; c++) {
                        if (ok[c]) {
                            const int sws = sv[c].wsc_stride > 0 ? sv[c].wsc_stride : sv[c].n_rows;
                            const int8_t * wr = sv[c].w8 + (size_t)nv[c] * (size_t)K + (size_t)g * 32;
                            w0[c] = *reinterpret_cast<const uint4 *>(wr);
                            w1[c] = *reinterpret_cast<const uint4 *>(wr + 16);
                            scw[c] = qv_h2f(sv[c].wsc[(size_t)g * (size_t)sws + (size_t)nv[c]]);
                        } else {
                            w0[c] = uint4(0, 0, 0, 0);
                            w1[c] = uint4(0, 0, 0, 0);
                            scw[c] = 0.f;
                        }
                    }
#pragma unroll
                    for (int m = 0; m < M; m++) {
                        const int * xp = xq_i + ((size_t)m * (size_t)ng + (size_t)g) * (APAD / 4);
                        const uint4 xe = *reinterpret_cast<const uint4 *>(xp);
                        const uint4 xo = *reinterpret_cast<const uint4 *>(xp + 4);
                        const float sa = qv_h2f(asa[(size_t)m * (size_t)ng + (size_t)g]);
#pragma unroll
                        for (int c = 0; c < C; c++) {
                            int32_t qd = 0;
                            qd = dp4a_s8s8((int32_t)xe.x(), (int32_t)w0[c].x(), qd);
                            qd = dp4a_s8s8((int32_t)xe.y(), (int32_t)w0[c].y(), qd);
                            qd = dp4a_s8s8((int32_t)xe.z(), (int32_t)w0[c].z(), qd);
                            qd = dp4a_s8s8((int32_t)xe.w(), (int32_t)w0[c].w(), qd);
                            qd = dp4a_s8s8((int32_t)xo.x(), (int32_t)w1[c].x(), qd);
                            qd = dp4a_s8s8((int32_t)xo.y(), (int32_t)w1[c].y(), qd);
                            qd = dp4a_s8s8((int32_t)xo.z(), (int32_t)w1[c].z(), qd);
                            qd = dp4a_s8s8((int32_t)xo.w(), (int32_t)w1[c].w(), qd);
                            acc[m][c] += sa * (scw[c] * (float)qd);
                        }
                    }
                }
            } else {
                constexpr int LPG = SG / 8;
                constexpr int BYTES = 32 / LPG;
                const int lane_g = lane / LPG;
                const int part = lane % LPG;
                for (int base = 0; base < ng; base += 8) {
                    const int g = base + lane_g;
                    if (g < ng) {
                        uint4 wv[C];
                        float scw[C];
#pragma unroll
                        for (int c = 0; c < C; c++) {
                            scw[c] = 0.f;
                            if (ok[c]) {
                                const int sws = sv[c].wsc_stride > 0 ? sv[c].wsc_stride : sv[c].n_rows;
                                const int8_t * wr = sv[c].w8 + (size_t)nv[c] * (size_t)K + (size_t)g * 32
                                                    + (size_t)part * BYTES;
                                if constexpr (BYTES == 16) {
                                    wv[c] = *reinterpret_cast<const uint4 *>(wr);
                                } else {
                                    const uint2 u = *reinterpret_cast<const uint2 *>(wr);
                                    wv[c] = uint4(u.x(), u.y(), 0, 0);
                                }
                                if (part == 0) {
                                    scw[c] = qv_h2f(sv[c].wsc[(size_t)g * (size_t)sws + (size_t)nv[c]]);
                                }
                            } else {
                                wv[c] = uint4(0, 0, 0, 0);
                            }
                        }
#pragma unroll
                        for (int m = 0; m < M; m++) {
                            const int * xp = xq_i + ((size_t)m * (size_t)ng + (size_t)g) * (APAD / 4)
                                             + (size_t)part * (BYTES / 4);
                            uint4 xv;
                            if constexpr (BYTES == 16) {
                                xv = *reinterpret_cast<const uint4 *>(xp);
                            } else {
                                const uint2 u = *reinterpret_cast<const uint2 *>(xp);
                                xv = uint4(u.x(), u.y(), 0, 0);
                            }
                            const float sa = qv_h2f(asa[(size_t)m * (size_t)ng + (size_t)g]);
#pragma unroll
                            for (int c = 0; c < C; c++) {
                                int32_t qd = 0;
                                qd = dp4a_s8s8((int32_t)xv.x(), (int32_t)wv[c].x(), qd);
                                qd = dp4a_s8s8((int32_t)xv.y(), (int32_t)wv[c].y(), qd);
                                if constexpr (BYTES > 8) {
                                    qd = dp4a_s8s8((int32_t)xv.z(), (int32_t)wv[c].z(), qd);
                                    qd = dp4a_s8s8((int32_t)xv.w(), (int32_t)wv[c].w(), qd);
                                }
                                if constexpr (LPG >= 2) qd += sycl::permute_group_by_xor(sgg, qd, 1);
                                if constexpr (LPG >= 4) qd += sycl::permute_group_by_xor(sgg, qd, 2);
                                if (part == 0) acc[m][c] += sa * (scw[c] * (float)qd);
                            }
                        }
                    }
                }
            }
            for (int c = 0; c < C; c++) {
                if (!ok[c]) {
                    continue;
                }
                float tot[M];
#pragma unroll
                for (int m = 0; m < M; m++) {
                    tot[m] = reduce_over_group(sgg, acc[m][c], plus<float>());
                }
                if (lane == 0) {
                    for (int m = 0; m < M; m++) {
                        float v = sv[c].alpha * tot[m];
                        if (sv[c].residual) {
                            v += sv[c].residual[(size_t)m * (size_t)sv[c].out_stride + (size_t)nv[c]];
                        }
                        tot[m] = v;
                        sv[c].out[(size_t)m * (size_t)sv[c].out_stride + (size_t)nv[c]] = v;
                    }
                    if (kind[c] == 0) {
                        const int n = nv[c];
                        if (qsave) {
                            for (int m = 0; m < M; m++) {
                                qsave[(size_t)m * (size_t)conv_dim + (size_t)n] = tot[m];
                            }
                        }
                        float * cstate = conv_state + (size_t)info->slot[0] * 3 * (size_t)conv_dim;
                        const float cw0 = conv_w[0 + (size_t)4 * n];
                        const float cw1 = conv_w[1 + (size_t)4 * n];
                        const float cw2 = conv_w[2 + (size_t)4 * n];
                        const float cw3 = conv_w[3 + (size_t)4 * n];
                        for (int m = 0; m < M; m++) {
                            float cv = 0.f;
                            const int r0 = m - 3;
                            const float x0 = r0 >= 0 ? tot[r0]
                                                     : cstate[(size_t)(r0 + 3) * (size_t)conv_dim + (size_t)n];
                            cv = sycl::fma(cw0, x0, cv);
                            const int r1 = m - 2;
                            const float x1 = r1 >= 0 ? tot[r1]
                                                     : cstate[(size_t)(r1 + 3) * (size_t)conv_dim + (size_t)n];
                            cv = sycl::fma(cw1, x1, cv);
                            const int r2 = m - 1;
                            const float x2 = r2 >= 0 ? tot[r2]
                                                     : cstate[(size_t)(r2 + 3) * (size_t)conv_dim + (size_t)n];
                            cv = sycl::fma(cw2, x2, cv);
                            cv = sycl::fma(cw3, tot[m], cv);
                            if (grp < n_norm_groups) {
                                cv_s[(size_t)m * 128 + (size_t)(sg * C + c)] = silu_f(cv);
                            } else {
                                conv_out[(size_t)m * (size_t)conv_dim + (size_t)n] = silu_f(cv);
                            }
                        }
                        float nw[3];
#pragma unroll
                        for (int r = 0; r < 3; r++) {
                            const int rel = M - 3 + r;
                            nw[r] = rel >= 0 ? tot[rel]
                                             : cstate[(size_t)(rel + 3) * (size_t)conv_dim + (size_t)n];
                        }
                        const int end_tok = info->pos[0] + M;
                        const int cap = (info->pc_active && end_tok % kBlockSize == 0)
                                            ? info->pc_row_slot[(end_tok / kBlockSize) % kPcMapLen]
                                            : -1;
                        if (!info->mtp_dry) {
                            cstate[(size_t)0 * (size_t)conv_dim + (size_t)n] = nw[0];
                            cstate[(size_t)1 * (size_t)conv_dim + (size_t)n] = nw[1];
                            cstate[(size_t)2 * (size_t)conv_dim + (size_t)n] = nw[2];
                        }
                        if (cap >= 0) {
                            float * dst =
                                    snap.base + (size_t)cap * (size_t)snap.stride + snap.layer_off + snap.gdn_per;
                            dst[(size_t)0 * (size_t)conv_dim + (size_t)n] = nw[0];
                            dst[(size_t)1 * (size_t)conv_dim + (size_t)n] = nw[1];
                            dst[(size_t)2 * (size_t)conv_dim + (size_t)n] = nw[2];
                        }
                    } else if (kind[c] == 2 || kind[c] == 3) {
                        const int h = nv[c];
                        const int which = kind[c] - 2;
                        for (int m = 0; m < M; m++) {
                            bb_s[((size_t)which * (size_t)M + (size_t)m) * (size_t)n_heads + (size_t)h] = tot[m];
                        }
                    }
                }
            }
            if (grp < n_norm_groups) {
                sycl::group_barrier(it.get_group());
                const int warp_id = lid / 32;
                constexpr int NCH = 32 / SG;
                constexpr int PER_CH = SG * 4;
                const int chunk = (lid % 32) / SG;
                if (warp_id < M) {
                    float ss = 0.f;
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const int ch = chunk * PER_CH + (lid % SG) + SG * j;
                        const float v = cv_s[(size_t)warp_id * 128 + (size_t)ch];
                        ss += v * v;
                    }
                    const float ps = reduce_over_group(sgg, ss, plus<float>());
                    if (lane == 0) {
                        red_s[(size_t)warp_id * 4 + (size_t)chunk] = ps;
                    }
                }
                sycl::group_barrier(it.get_group());
                if (warp_id < M) {
                    float sum = 0.f;
#pragma unroll
                    for (int q4 = 0; q4 < NCH; q4++) {
                        sum += red_s[(size_t)warp_id * 4 + (size_t)q4];
                    }
                    const float inv = 1.0f / sycl::fmax(sycl::sqrt(sum), norm_eps);
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const int ch = chunk * PER_CH + (lid % SG) + SG * j;
                        const float v = cv_s[(size_t)warp_id * 128 + (size_t)ch];
                        conv_out[(size_t)warp_id * (size_t)conv_dim + (size_t)grp * 128 + (size_t)ch] = v * inv;
                    }
                }
            }
            if (grp == special_wg) {
                sycl::group_barrier(it.get_group());
                if (lid < n_heads) {
                    const int h = lid;
                    const float A = ssm_a[h];
                    for (int m = 0; m < M; m++) {
                        const float bv = bb_s[((size_t)0 * (size_t)M + (size_t)m) * (size_t)n_heads + (size_t)h];
                        const float av = bb_s[((size_t)1 * (size_t)M + (size_t)m) * (size_t)n_heads + (size_t)h];
                        const float bt = sigmoid_f(bv);
                        const float sp = sycl::log(1.0f + sycl::exp(av + dt_bias[h]));
                        const float gg = sycl::exp(A * sp);
                        pre_bt[(size_t)m * (size_t)n_heads + (size_t)h] = bt;
                        pre_g[(size_t)m * (size_t)n_heads + (size_t)h] = gg;
                    }
                }
            }
        });
    });
}

// SG=16 / C=2 GDN verify pre-token-mixer: same fused projections + conv/norm/
// snapshot/coeffs as the SG=8 form, but two lanes share each 32-value group
// (TX=1024, same 128-row work-group so the norm-group mapping is unchanged)
// and the paired segment metadata is a single copy (even segment rows) to keep
// the SIMD16 image below the register-spill threshold.
template <int M>
static void q4_gdn_verify_pre_sg16_impl(queue & q, const i8_grp_seg s0, const i8_grp_seg s1, const i8_grp_seg s2,
                                        const i8_grp_seg s3, const float * x, const step_info * info,
                                        float * conv_state, const float * conv_w, float * conv_out, int conv_dim,
                                        pc_snap snap, const float * dt_bias, const float * ssm_a, float * pre_bt,
                                        float * pre_g, float * qsave, int K, int n_k_heads, float norm_eps) {
    const int ng = K / 32;
    constexpr int APAD = (M <= 7) ? 48 : 32;
    constexpr int SG = 16, C = 2, TX = 1024;
    constexpr int NSG = TX / SG;
    constexpr int RB = NSG * C;
    const int n_main = s0.n_rows + s1.n_rows;
    const int total_rows = n_main + s2.n_rows + s3.n_rows;
    const int nwg = (total_rows + RB - 1) / RB;
    const int special_wg = n_main / RB;
    const int n_heads = s2.n_rows;
    const int n_norm_groups = 2 * n_k_heads;
    q.submit([&](handler & h) {
        local_accessor<int, 1> xq_s((size_t)M * (size_t)ng * APAD / 4, h);
        local_accessor<uint16_t, 1> asa_s((size_t)M * (size_t)ng, h);
        local_accessor<float, 1> bb_s((size_t)2 * (size_t)M * (size_t)n_heads, h);
        local_accessor<float, 1> cv_s((size_t)M * 128, h);
        local_accessor<float, 1> red_s((size_t)M * 4, h);
        h.parallel_for(nd_range<1>((size_t)nwg * TX, TX), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int lid = (int)it.get_local_id(0);
            const int sg = lid / SG;
            const int lane = lid % SG;
            const sub_group sgg = it.get_sub_group();
            int8_t * xq_b = reinterpret_cast<int8_t *>(xq_s.get_multi_ptr<sycl::access::decorated::no>().get());
            const int * xq_i = xq_s.get_multi_ptr<sycl::access::decorated::no>().get();
            const uint16_t * asa = asa_s.get_multi_ptr<sycl::access::decorated::no>().get();
            qv_quant_rows_sg<SG>(x, K, M, ng, APAD, sg, NSG, lane, sgg, xq_b, asa_s.get_multi_ptr<sycl::access::decorated::no>().get());
            sycl::group_barrier(it.get_group());
            const int grp = (int)it.get_group(0);
            const int row0 = grp * RB + sg * C;
            const bool valid = row0 < total_rows;
            int nv0 = 0;
            int kind = 0;
            int8_t const * w8 = s0.w8;
            uint16_t const * wsc = s0.wsc;
            int sws = s0.wsc_stride > 0 ? s0.wsc_stride : s0.n_rows;
            float * out = s0.out;
            int ostr = s0.out_stride;
            if (valid) {
                if (row0 < s0.n_rows) {
                    nv0 = row0;
                    kind = 0;
                } else if (row0 < n_main) {
                    nv0 = row0 - s0.n_rows;
                    kind = 1;
                    w8 = s1.w8;
                    wsc = s1.wsc;
                    sws = s1.wsc_stride > 0 ? s1.wsc_stride : s1.n_rows;
                    out = s1.out;
                    ostr = s1.out_stride;
                } else if (row0 < n_main + s2.n_rows) {
                    nv0 = row0 - n_main;
                    kind = 2;
                    w8 = s2.w8;
                    wsc = s2.wsc;
                    sws = s2.wsc_stride > 0 ? s2.wsc_stride : s2.n_rows;
                    out = s2.out;
                    ostr = s2.out_stride;
                } else {
                    nv0 = row0 - n_main - s2.n_rows;
                    kind = 3;
                    w8 = s3.w8;
                    wsc = s3.wsc;
                    sws = s3.wsc_stride > 0 ? s3.wsc_stride : s3.n_rows;
                    out = s3.out;
                    ostr = s3.out_stride;
                }
            }
            float acc[M][C];
#pragma unroll
            for (int m = 0; m < M; m++) {
#pragma unroll
                for (int c = 0; c < C; c++) {
                    acc[m][c] = 0.f;
                }
            }
            if (valid) {
                const int lane_g = lane >> 1;
                const int part = lane & 1;
                const int8_t * wbase = w8 + (size_t)nv0 * (size_t)K;
                const uint16_t * wscb = wsc + (size_t)nv0;
                for (int base = 0; base < ng; base += 8) {
                    const int g = base + lane_g;
                    if (g < ng) {
                        uint4 wv[C];
                        float scw[C];
                        const int8_t * wr = wbase + (size_t)g * 32 + (size_t)part * 16;
                        wv[0] = *reinterpret_cast<const uint4 *>(wr);
                        wv[1] = *reinterpret_cast<const uint4 *>(wr + K);
                        scw[0] = 0.f;
                        scw[1] = 0.f;
                        if (part == 0) {
                            scw[0] = qv_h2f(wscb[(size_t)g * (size_t)sws]);
                            scw[1] = qv_h2f(wscb[(size_t)g * (size_t)sws + 1]);
                        }
#pragma unroll
                        for (int m = 0; m < M; m++) {
                            const int * xp = xq_i + ((size_t)m * (size_t)ng + (size_t)g) * (APAD / 4) + part * 4;
                            const uint4 xv = *reinterpret_cast<const uint4 *>(xp);
                            const float sa = qv_h2f(asa[(size_t)m * (size_t)ng + (size_t)g]);
#pragma unroll
                            for (int c = 0; c < C; c++) {
                                int32_t qd = 0;
                                qd = dp4a_s8s8((int32_t)xv.x(), (int32_t)wv[c].x(), qd);
                                qd = dp4a_s8s8((int32_t)xv.y(), (int32_t)wv[c].y(), qd);
                                qd = dp4a_s8s8((int32_t)xv.z(), (int32_t)wv[c].z(), qd);
                                qd = dp4a_s8s8((int32_t)xv.w(), (int32_t)wv[c].w(), qd);
                                qd += sycl::permute_group_by_xor(sgg, qd, 1);
                                if (part == 0) {
                                    acc[m][c] += sa * (scw[c] * (float)qd);
                                }
                            }
                        }
                    }
                }
            }
            if (valid) {
#pragma unroll
                for (int c = 0; c < C; c++) {
                    float tot[M];
#pragma unroll
                    for (int m = 0; m < M; m++) {
                        tot[m] = reduce_over_group(sgg, acc[m][c], plus<float>());
                    }
                    if (lane == 0) {
                        const int n = nv0 + c;
#pragma unroll
                        for (int m = 0; m < M; m++) {
                            out[(size_t)m * (size_t)ostr + (size_t)n] = tot[m];
                            if (kind == 0 && qsave) {
                                qsave[(size_t)m * (size_t)conv_dim + (size_t)n] = tot[m];
                            }
                        }
                        if (kind == 0) {
                            float * cstate = conv_state + (size_t)info->slot[0] * 3 * (size_t)conv_dim;
                            const float cw0 = conv_w[0 + (size_t)4 * n];
                            const float cw1 = conv_w[1 + (size_t)4 * n];
                            const float cw2 = conv_w[2 + (size_t)4 * n];
                            const float cw3 = conv_w[3 + (size_t)4 * n];
#pragma unroll
                            for (int m = 0; m < M; m++) {
                                float cv = 0.f;
                                const int r0 = m - 3;
                                const float x0 = r0 >= 0 ? tot[r0]
                                                         : cstate[(size_t)(r0 + 3) * (size_t)conv_dim + (size_t)n];
                                cv = sycl::fma(cw0, x0, cv);
                                const int r1 = m - 2;
                                const float x1 = r1 >= 0 ? tot[r1]
                                                         : cstate[(size_t)(r1 + 3) * (size_t)conv_dim + (size_t)n];
                                cv = sycl::fma(cw1, x1, cv);
                                const int r2 = m - 1;
                                const float x2 = r2 >= 0 ? tot[r2]
                                                         : cstate[(size_t)(r2 + 3) * (size_t)conv_dim + (size_t)n];
                                cv = sycl::fma(cw2, x2, cv);
                                cv = sycl::fma(cw3, tot[m], cv);
                                if (grp < n_norm_groups) {
                                    cv_s[(size_t)m * 128 + (size_t)(sg * C + c)] = silu_f(cv);
                                } else {
                                    conv_out[(size_t)m * (size_t)conv_dim + (size_t)n] = silu_f(cv);
                                }
                            }
                            float nw[3];
#pragma unroll
                            for (int r = 0; r < 3; r++) {
                                const int rel = M - 3 + r;
                                nw[r] = rel >= 0 ? tot[rel]
                                                 : cstate[(size_t)(rel + 3) * (size_t)conv_dim + (size_t)n];
                            }
                            const int end_tok = info->pos[0] + M;
                            const int cap = (info->pc_active && end_tok % kBlockSize == 0)
                                                ? info->pc_row_slot[(end_tok / kBlockSize) % kPcMapLen]
                                                : -1;
                            if (!info->mtp_dry) {
                                cstate[(size_t)0 * (size_t)conv_dim + (size_t)n] = nw[0];
                                cstate[(size_t)1 * (size_t)conv_dim + (size_t)n] = nw[1];
                                cstate[(size_t)2 * (size_t)conv_dim + (size_t)n] = nw[2];
                            }
                            if (cap >= 0) {
                                float * dst = snap.base + (size_t)cap * (size_t)snap.stride + snap.layer_off
                                              + snap.gdn_per;
                                dst[(size_t)0 * (size_t)conv_dim + (size_t)n] = nw[0];
                                dst[(size_t)1 * (size_t)conv_dim + (size_t)n] = nw[1];
                                dst[(size_t)2 * (size_t)conv_dim + (size_t)n] = nw[2];
                            }
                        } else if (kind == 2 || kind == 3) {
                            const int which = kind - 2;
#pragma unroll
                            for (int m = 0; m < M; m++) {
                                bb_s[((size_t)which * (size_t)M + (size_t)m) * (size_t)n_heads + (size_t)n] = tot[m];
                            }
                        }
                    }
                }
            }
            if (grp < n_norm_groups) {
                sycl::group_barrier(it.get_group());
                const int warp_id = lid / 32;
                // Keep the SG=8 channel partition (4 chunks of 32 channels,
                // 4 channels per lane, 8-lane reduction tree) so the RMS sum
                // is bit-identical to the SG=8 kernel; the 16-lane subgroup
                // holds two independent 8-lane halves and XOR masks 1/2/4
                // stay inside each half.
                const int chunk = (lid % 32) / 8;
                const int l8 = lid % 8;
                const float * rsp = red_s.get_multi_ptr<sycl::access::decorated::no>().get();
                if (warp_id < M) {
                    float ss = 0.f;
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const int ch = chunk * 32 + l8 + 8 * j;
                        const float v = cv_s[(size_t)warp_id * 128 + (size_t)ch];
                        ss += v * v;
                    }
                    // Reduce each 8-lane half through the builtin with the
                    // other half zeroed: the 16-lane tree with half zeros is
                    // bit-identical to the SG=8 tree (and avoids relying on
                    // hand-rolled shuffle association).
                    const int half = (lane >> 3) & 1;
                    const float r0 = reduce_over_group(sgg, half == 0 ? ss : 0.f, plus<float>());
                    const float r1 = reduce_over_group(sgg, half == 1 ? ss : 0.f, plus<float>());
                    if (l8 == 0) {
                        red_s[(size_t)warp_id * 4 + (size_t)chunk] = (chunk & 1) ? r1 : r0;
                    }
                }
                sycl::group_barrier(it.get_group());
                if (warp_id < M) {
                    float sum = 0.f;
#pragma unroll
                    for (int q4 = 0; q4 < 4; q4++) {
                        sum += rsp[(size_t)warp_id * 4 + (size_t)q4];
                    }
                    const float inv = 1.0f / sycl::fmax(sycl::sqrt(sum), norm_eps);
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const int ch = chunk * 32 + l8 + 8 * j;
                        const float v = cv_s[(size_t)warp_id * 128 + (size_t)ch];
                        conv_out[(size_t)warp_id * (size_t)conv_dim + (size_t)grp * 128 + (size_t)ch] = v * inv;
                    }
                }
            }
            if (grp == special_wg) {
                sycl::group_barrier(it.get_group());
                if (lid < n_heads) {
                    const int h = lid;
                    const float A = ssm_a[h];
                    for (int m = 0; m < M; m++) {
                        const float bv = bb_s[((size_t)0 * (size_t)M + (size_t)m) * (size_t)n_heads + (size_t)h];
                        const float av = bb_s[((size_t)1 * (size_t)M + (size_t)m) * (size_t)n_heads + (size_t)h];
                        const float bt = sigmoid_f(bv);
                        const float sp = sycl::log(1.0f + sycl::exp(av + dt_bias[h]));
                        const float gg = sycl::exp(A * sp);
                        pre_bt[(size_t)m * (size_t)n_heads + (size_t)h] = bt;
                        pre_g[(size_t)m * (size_t)n_heads + (size_t)h] = gg;
                    }
                }
            }
        });
    });
}

static inline float qv_norm_inv(const float * v, const sub_group & sgg, float eps) {
    const float a = v[0] * v[0] + v[2] * v[2];
    const float b = v[1] * v[1] + v[3] * v[3];
    return 1.0f / sycl::fmax(sycl::sqrt(sg_sum(a + b, sgg)), eps);
}

template <int M>
static void gdn_verify_recur_impl(queue & q, const float * conv_out, const float * pre_bt, const float * pre_g,
                                  float * state, float * attn_out, const step_info * info, int n_k_heads, int n_heads,
                                  int conv_dim, float scale, pc_snap snap, bool norm_pre, float norm_eps) {
    constexpr int head_dim = 128;
    constexpr int WPW = 8;
    const int col_groups = head_dim;
    const int total_warps = n_heads * col_groups;
    const int n_wg = (total_warps + WPW - 1) / WPW;
    const int k_off = n_k_heads * head_dim;
    const int v_off = 2 * n_k_heads * head_dim;
    q.parallel_for(nd_range<1>((size_t)n_wg * WPW * 32, WPW * 32),
                   [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int gid = (int)it.get_group(0) * WPW + (int)it.get_local_id(0) / 32;
        const int wid = gid % total_warps;
        const int head = wid / col_groups;
        const int col0 = wid - head * col_groups;
        const int lane = (int)it.get_local_id(0) % 32;
        const int qk_head = head % n_k_heads;
        const sub_group sgg = it.get_sub_group();
        float * st = state + (size_t)info->slot[0] * (size_t)n_heads * head_dim * head_dim
                     + ((size_t)head * head_dim + (size_t)col0) * head_dim;
        float s[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            s[j] = st[lane + 32 * j];
        }
        const int pc_on = info->pc_active;
        const int pbase = info->pos[0];
        const float * cor = conv_out;
        for (int t = 0; t < M; t++) {
            const float * qv = cor + (size_t)t * (size_t)conv_dim + (size_t)qk_head * head_dim;
            const float * kv = cor + (size_t)t * (size_t)conv_dim + (size_t)k_off + (size_t)qk_head * head_dim;
            float qreg[4], kreg[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                qreg[j] = qv[lane + 32 * j];
                kreg[j] = kv[lane + 32 * j];
            }
            if (norm_pre) {
                const float invq = qv_norm_inv(qreg, sgg, norm_eps);
                const float invk = qv_norm_inv(kreg, sgg, norm_eps);
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    qreg[j] *= invq;
                    kreg[j] *= invk;
                }
            }
            const float bt = pre_bt[(size_t)t * (size_t)n_heads + (size_t)head];
            const float g = pre_g[(size_t)t * (size_t)n_heads + (size_t)head];
            const float vval = cor[(size_t)t * (size_t)conv_dim + (size_t)v_off + (size_t)head * head_dim
                                   + (size_t)col0];
            float a = 0.f;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                a += s[j] * kreg[j];
            }
            const float del = (vval - g * sg_sum(a, sgg)) * bt;
            float a2 = 0.f;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                s[j] = g * s[j] + kreg[j] * del;
                a2 += s[j] * qreg[j];
            }
            const float at = sg_sum(a2, sgg) * scale;
            if (lane == 0) {
                attn_out[((size_t)t * (size_t)n_heads + (size_t)head) * head_dim + (size_t)col0] = at;
            }
            if (pc_on && (info->mtp_dt || (pbase + t + 1) % kBlockSize == 0)) {
                const int stt = info->pc_row_slot[(info->mtp_dt ? t : (pbase + t + 1) / kBlockSize) % kPcMapLen];
                if (stt >= 0) {
                    float * dst = snap.base + (size_t)stt * (size_t)snap.stride + snap.layer_off
                                  + ((size_t)head * head_dim + (size_t)col0) * head_dim;
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        dst[lane + 32 * j] = s[j];
                    }
                }
            }
        }
        if (!info->mtp_dry) {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                st[lane + 32 * j] = s[j];
            }
        }
    });
}

static void q4_gdn_norm_quant_rows_kernel(queue & q, const float * attn, const float * z, const float * weight,
                                          int8_t * xq_tmp, uint16_t * asa_tmp, int n_heads, int head_dim, float eps,
                                          bool sigmoid_gate, int M, int K) {
    const int ng = K / 32;
    const int gph = head_dim / 32;
    q.parallel_for(nd_range<1>((size_t)M * (size_t)n_heads * 32, 32),
                   [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int task = (int)it.get_group(0);
        const int m = task / n_heads;
        const int hd = task - m * n_heads;
        const int lane = (int)it.get_local_id(0);
        const sub_group sgg = it.get_sub_group();
        const size_t base = (size_t)m * (size_t)K + (size_t)hd * (size_t)head_dim;
        float ss = 0.f;
        for (int i = 0; i < gph; i++) {
            const float v = attn[base + (size_t)(lane + 32 * i)];
            ss += v * v;
        }
        const float inv = 1.0f / sycl::sqrt(sg_sum(ss, sgg) / head_dim + eps);
        for (int i = 0; i < gph; i++) {
            const int d = lane + 32 * i;
            const float zv = z[base + (size_t)d];
            const float gv = sigmoid_gate ? sigmoid_f(zv) : silu_f(zv);
            const float v = attn[base + (size_t)d] * inv * weight[(size_t)d] * gv;
            const float mx = reduce_over_group(sgg, sycl::fabs(v), sycl::maximum<float>());
            const float sc = mx > 0.f ? mx / 127.0f : 1.0f;
            const float invs = 1.0f / sc;
            const int qi = (int)sycl::round(v * invs);
            const int8_t q8 = (int8_t)sycl::max(-127, sycl::min(127, qi));
            const int g = hd * gph + i;
            xq_tmp[(size_t)m * (size_t)K + (size_t)g * 32 + (size_t)lane] = q8;
            if (lane == 0) {
                asa_tmp[(size_t)m * (size_t)ng + (size_t)g] = qv_f2h(sc);
            }
        }
    });
}

template <int M, int RB>
static void q4_gdn_norm_quant_gemv_rows_impl(queue & q, const i8_grp_seg seg, const float * attn, const float * z,
                                             const float * weight, int n_heads, int head_dim, float eps,
                                             bool sigmoid_gate, int K, const int8_t * xq_tmp,
                                             const uint16_t * asa_tmp) {
    const int ng = K / 32;
    const int gph = head_dim / 32;
    constexpr int APAD = (M <= 7) ? 48 : 32;
    constexpr int TX = RB * 32;
    const int nwg = (seg.n_rows + RB - 1) / RB;
    q.submit([&](handler & h) {
        local_accessor<int, 1> xq_s((size_t)M * (size_t)ng * APAD / 4, h);
        local_accessor<uint16_t, 1> asa_s((size_t)M * (size_t)ng, h);
        local_accessor<uint16_t, 1> meta_s((size_t)RB * (size_t)ng, h);
        h.parallel_for(nd_range<1>((size_t)nwg * TX, TX), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int lid = (int)it.get_local_id(0);
            const int sg = lid / 32;
            const int lane = lid % 32;
            const sub_group sgg = it.get_sub_group();
            int8_t * xq_b = reinterpret_cast<int8_t *>(xq_s.get_multi_ptr<sycl::access::decorated::no>().get());
            const int * xq_i = xq_s.get_multi_ptr<sycl::access::decorated::no>().get();
            const uint16_t * asa = asa_s.get_multi_ptr<sycl::access::decorated::no>().get();
            if (xq_tmp && asa_tmp) {
                // Pre-quantized by the tiny per-head kernel: stage the compact
                // global rows into the padded SLM tile once per work-group.
                const int wpg = APAD / 4;
                const int * src_i = reinterpret_cast<const int *>(xq_tmp);
                int * dst_i = xq_s.get_multi_ptr<sycl::access::decorated::no>().get();
                for (int idx = lid; idx < M * ng * wpg; idx += TX) {
                    const int mg = idx / wpg;
                    const int wd = idx - mg * wpg;
                    dst_i[idx] = wd < 8 ? src_i[(size_t)mg * 8 + (size_t)wd] : 0;
                }
                uint16_t * dst_a = asa_s.get_multi_ptr<sycl::access::decorated::no>().get();
                for (int idx = lid; idx < M * ng; idx += TX) {
                    dst_a[idx] = asa_tmp[idx];
                }
            } else {
                // Phase 1: gated_norm_launch's per-head RMSNorm + gate, then
                // the per-32-group activation quantizer (both copied arith).
                for (int task = sg; task < M * n_heads; task += RB) {
                    const int m = task / n_heads;
                    const int hd = task - m * n_heads;
                    const size_t base = (size_t)m * (size_t)K + (size_t)hd * (size_t)head_dim;
                    float ss = 0.f;
                    for (int i = 0; i < gph; i++) {
                        const float v = attn[base + (size_t)(lane + 32 * i)];
                        ss += v * v;
                    }
                    const float inv = 1.0f / sycl::sqrt(sg_sum(ss, sgg) / head_dim + eps);
                    for (int i = 0; i < gph; i++) {
                        const int d = lane + 32 * i;
                        const float zv = z[base + (size_t)d];
                        const float gv = sigmoid_gate ? sigmoid_f(zv) : silu_f(zv);
                        const float v = attn[base + (size_t)d] * inv * weight[(size_t)d] * gv;
                        const float mx = reduce_over_group(sgg, sycl::fabs(v), sycl::maximum<float>());
                        const float sc = mx > 0.f ? mx / 127.0f : 1.0f;
                        const float invs = 1.0f / sc;
                        const int qi = (int)sycl::round(v * invs);
                        const int8_t q8 = (int8_t)sycl::max(-127, sycl::min(127, qi));
                        const int g = hd * gph + i;
                        if (lane == 0) {
                            asa_s[(size_t)m * (size_t)ng + (size_t)g] = qv_f2h(sc);
                        }
                        xq_b[(size_t)m * (size_t)ng * (size_t)APAD + (size_t)g * (size_t)APAD + (size_t)lane] = q8;
                    }
                }
            }
            // Coalesce the g-major weight-scale plane into SLM once per row
            // tile (the per-group read seg.wsc[g*sws + row] otherwise gathers
            // one halfword per 32-row stride, same layout as the M=1 kernel).
            const int sws = seg.wsc_stride > 0 ? seg.wsc_stride : seg.n_rows;
            const int rowbase = (int)it.get_group(0) * RB;
            for (int idx = lid; idx < RB * ng; idx += TX) {
                const int g = idx / RB;
                const int rr = rowbase + (idx - g * RB);
                meta_s[(size_t)idx] = rr < seg.n_rows ? seg.wsc[(size_t)g * (size_t)sws + (size_t)rr] : (uint16_t)0;
            }
            sycl::group_barrier(it.get_group());
            const int row = rowbase + sg;
            if (row >= seg.n_rows) {
                return;
            }
            const int8_t * wrow = seg.w8 + (size_t)row * (size_t)K;
            float acc[M];
#pragma unroll
            for (int m = 0; m < M; m++) {
                acc[m] = 0.f;
            }
            for (int g = lane; g < ng; g += 32) {
                const uint4 w0 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32);
                const uint4 w1 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32 + 16);
                const float scw = qv_h2f(meta_s[(size_t)g * RB + (size_t)sg]);
#pragma unroll
                for (int m = 0; m < M; m++) {
                    const int * xp = xq_i + ((size_t)m * (size_t)ng + (size_t)g) * (APAD / 4);
                    const uint4 xe = *reinterpret_cast<const uint4 *>(xp);
                    const uint4 xo = *reinterpret_cast<const uint4 *>(xp + 4);
                    int32_t qd = 0;
                    qd = dp4a_s8s8((int32_t)xe.x(), (int32_t)w0.x(), qd);
                    qd = dp4a_s8s8((int32_t)xe.y(), (int32_t)w0.y(), qd);
                    qd = dp4a_s8s8((int32_t)xe.z(), (int32_t)w0.z(), qd);
                    qd = dp4a_s8s8((int32_t)xe.w(), (int32_t)w0.w(), qd);
                    qd = dp4a_s8s8((int32_t)xo.x(), (int32_t)w1.x(), qd);
                    qd = dp4a_s8s8((int32_t)xo.y(), (int32_t)w1.y(), qd);
                    qd = dp4a_s8s8((int32_t)xo.z(), (int32_t)w1.z(), qd);
                    qd = dp4a_s8s8((int32_t)xo.w(), (int32_t)w1.w(), qd);
                    const float sa = qv_h2f(asa[(size_t)m * (size_t)ng + (size_t)g]);
                    acc[m] += sa * (scw * (float)qd);
                }
            }
#pragma unroll
            for (int m = 0; m < M; m++) {
                const float tot = reduce_over_group(sgg, acc[m], plus<float>());
                if (lane == 0) {
                    float v = seg.alpha * tot;
                    if (seg.residual) {
                        v += seg.residual[(size_t)m * (size_t)seg.out_stride + (size_t)row];
                    }
                    seg.out[(size_t)m * (size_t)seg.out_stride + (size_t)row] = v;
                }
            }
        });
    });
}

static int qv_slots(const sycl::queue & q, const char * env, int profile_default) {
    const int env_v = si::env::i32(env, 0);
    if (env_v > 0) {
        return env_v;
    }
    return profile_default;
}

template <int RB>
static bool q4_verify_gemv_dispatch_m(sycl::queue & q, const i8_grp_seg * s, int total_rows, const float * x,
                                      int x_stride, int M, int K, int slots) {
    switch (M) {
    case 2: q4_verify_i8_gemv_impl<2, RB>(q, s[0], s[1], s[2], s[3], total_rows, x, x_stride, K, slots); return true;
    case 3: q4_verify_i8_gemv_impl<3, RB>(q, s[0], s[1], s[2], s[3], total_rows, x, x_stride, K, slots); return true;
    case 4: q4_verify_i8_gemv_impl<4, RB>(q, s[0], s[1], s[2], s[3], total_rows, x, x_stride, K, slots); return true;
    case 5: q4_verify_i8_gemv_impl<5, RB>(q, s[0], s[1], s[2], s[3], total_rows, x, x_stride, K, slots); return true;
    case 6: q4_verify_i8_gemv_impl<6, RB>(q, s[0], s[1], s[2], s[3], total_rows, x, x_stride, K, slots); return true;
    case 7: q4_verify_i8_gemv_impl<7, RB>(q, s[0], s[1], s[2], s[3], total_rows, x, x_stride, K, slots); return true;
    case 8: q4_verify_i8_gemv_impl<8, RB>(q, s[0], s[1], s[2], s[3], total_rows, x, x_stride, K, slots); return true;
    case 9: q4_verify_i8_gemv_impl<9, RB>(q, s[0], s[1], s[2], s[3], total_rows, x, x_stride, K, slots); return true;
    default: return false;
    }
}

template <int M, int SG>
static bool q4_verify_gemv_dispatch_c2_m(sycl::queue & q, const i8_grp_seg * s, int total_rows, const float * x,
                                         int x_stride, int K) {
    if constexpr (SG == 8) {
        q4_verify_i8_gemv_c2_impl<M>(q, s[0], s[1], s[2], s[3], total_rows, x, x_stride, K);
    } else {
        q4_verify_i8_gemv_c2_sg16_impl<M, 512>(q, s[0], s[1], s[2], s[3], total_rows, x, x_stride, K);
    }
    return true;
}

template <int SG>
static bool q4_verify_gemv_dispatch_c2(sycl::queue & q, const i8_grp_seg * s, int total_rows, const float * x,
                                       int x_stride, int M, int K) {
    switch (M) {
    case 2: return q4_verify_gemv_dispatch_c2_m<2, SG>(q, s, total_rows, x, x_stride, K);
    case 3: return q4_verify_gemv_dispatch_c2_m<3, SG>(q, s, total_rows, x, x_stride, K);
    case 4: return q4_verify_gemv_dispatch_c2_m<4, SG>(q, s, total_rows, x, x_stride, K);
    case 5: return q4_verify_gemv_dispatch_c2_m<5, SG>(q, s, total_rows, x, x_stride, K);
    case 6: return q4_verify_gemv_dispatch_c2_m<6, SG>(q, s, total_rows, x, x_stride, K);
    case 7: return q4_verify_gemv_dispatch_c2_m<7, SG>(q, s, total_rows, x, x_stride, K);
    case 8: return q4_verify_gemv_dispatch_c2_m<8, SG>(q, s, total_rows, x, x_stride, K);
    case 9: return q4_verify_gemv_dispatch_c2_m<9, SG>(q, s, total_rows, x, x_stride, K);
    case 16: return q4_verify_gemv_dispatch_c2_m<16, SG>(q, s, total_rows, x, x_stride, K);
    default: return false;
    }
}

template <int M, int SG>
static bool q4_gdn_pre_dispatch_c2_m(sycl::queue & q, const i8_grp_seg * s, const float * x, int K,
                                     const step_info * info, float * conv_state, const float * conv_w, float * conv_out,
                                     int conv_dim, pc_snap snap, const float * dt_bias, const float * ssm_a,
                                     float * pre_bt, float * pre_g, float * qsave, int n_k_heads, float norm_eps) {
    if constexpr (SG == 8) {
        q4_gdn_verify_pre_c2_impl<M, SG>(q, s[0], s[1], s[2], s[3], x, info, conv_state, conv_w, conv_out, conv_dim,
                                         snap, dt_bias, ssm_a, pre_bt, pre_g, qsave, K, n_k_heads, norm_eps);
    } else {
        q4_gdn_verify_pre_sg16_impl<M>(q, s[0], s[1], s[2], s[3], x, info, conv_state, conv_w, conv_out, conv_dim,
                                       snap, dt_bias, ssm_a, pre_bt, pre_g, qsave, K, n_k_heads, norm_eps);
    }
    return true;
}

template <int SG>
static bool q4_gdn_pre_dispatch_c2(sycl::queue & q, const i8_grp_seg * s, const float * x, int M, int K,
                                   const step_info * info, float * conv_state, const float * conv_w, float * conv_out,
                                   int conv_dim, pc_snap snap, const float * dt_bias, const float * ssm_a,
                                   float * pre_bt, float * pre_g, float * qsave, int n_k_heads, float norm_eps) {
#define QV_PRE(MM) q4_gdn_pre_dispatch_c2_m<MM, SG>(q, s, x, K, info, conv_state, conv_w, conv_out, conv_dim, snap,   \
                                                    dt_bias, ssm_a, pre_bt, pre_g, qsave, n_k_heads, norm_eps)
    switch (M) {
    case 2: return QV_PRE(2);
    case 3: return QV_PRE(3);
    case 4: return QV_PRE(4);
    case 5: return QV_PRE(5);
    case 6: return QV_PRE(6);
    case 7: return QV_PRE(7);
    case 8: return QV_PRE(8);
    case 9: return QV_PRE(9);
    default: return false;
    }
#undef QV_PRE
}

template <int RB>
static bool q4_gdn_norm_rows_dispatch_m(sycl::queue & q, const i8_grp_seg & seg, const float * attn, const float * z,
                                        const float * weight, int n_heads, int head_dim, float eps,
                                        bool sigmoid_gate, int M, int K, const int8_t * xq_tmp,
                                        const uint16_t * asa_tmp) {
#define QV_NRM(MM)     q4_gdn_norm_quant_gemv_rows_impl<MM, RB>(q, seg, attn, z, weight, n_heads, head_dim, eps, sigmoid_gate, K, xq_tmp, asa_tmp);     return true
    switch (M) {
    case 2: QV_NRM(2);
    case 3: QV_NRM(3);
    case 4: QV_NRM(4);
    case 5: QV_NRM(5);
    case 6: QV_NRM(6);
    case 7: QV_NRM(7);
    case 8: QV_NRM(8);
    case 9: QV_NRM(9);
    default: return false;
    }
#undef QV_NRM
}

static bool qv_slm_ok(const sycl::queue & q, int M, int K) {
    const si::dev::profile & dp = si::dev::for_queue(q);
    const size_t ng = (size_t)(K / 32);
    const size_t apad = (M <= 7 ? 48 : 32);
    const size_t slm = (size_t)M * (ng * apad + ng * 2);
    return slm <= (size_t)dp.slm.budget_bytes;
}

} // namespace

bool q4_verify_i8_gemv_launch(queue & q, const i8_grp_seg * segs, int n_segs, int total_rows, const float * x,
                              int x_stride, int M, int K) {
    if (!segs || n_segs < 1 || n_segs > 4 || !x || total_rows <= 0 || x_stride <= 0 || M < 2
        || (M > 9 && M != 16) || K <= 0 || (K % 32) != 0) {
        return false;
    }
    int sum_rows = 0;
    for (int i = 0; i < n_segs; i++) {
        if (!segs[i].w8 || !segs[i].wsc || !segs[i].out || segs[i].n_rows <= 0) {
            return false;
        }
        sum_rows += segs[i].n_rows;
    }
    if (sum_rows != total_rows || !qv_slm_ok(q, M, K)) {
        return false;
    }
    const si::dev::profile & dp = si::dev::for_queue(q);
    int slots = qv_slots(q, "PF_Q4_VERIFY_GEMV_SLOTS", dp.decode.gemv_persist_wgs);
    if (slots <= 0) {
        slots = 32;
    }
    i8_grp_seg s[4] = {segs[0], {}, {}, {}};
    for (int i = 1; i < n_segs; i++) {
        s[i] = segs[i];
    }
    const int maxwg = si::dev::wg_clamped_for_queue(q, 1024);
    const int c2_min = si::env::i32("PF_Q4_VERIFY_C2_MIN_ROWS", 1);
    const bool c2_on = si::env::i32("PF_Q4_VERIFY_C2", 1) != 0;
    if (c2_on && total_rows >= c2_min && maxwg >= 512) {
        const int sg_v = si::dev::profile_int(q, "PF_Q4_VERIFY_SG", si::dev::for_queue(q).decode.verify_sg);
        bool even_segs = (total_rows & 1) == 0;
        for (int i = 0; i < n_segs; i++) {
            if (segs[i].n_rows & 1) {
                even_segs = false;
            }
        }
        if (sg_v >= 16 && even_segs) {
            return q4_verify_gemv_dispatch_c2<16>(q, s, total_rows, x, x_stride, M, K);
        }
        return q4_verify_gemv_dispatch_c2<8>(q, s, total_rows, x, x_stride, M, K);
    }
    if (maxwg < 1024) {
        return false;
    }
    return q4_verify_gemv_dispatch_m<32>(q, s, total_rows, x, x_stride, M, K, slots);
}

bool q4_gdn_verify_pre_launch(queue & q, const i8_grp_seg * segs, const float * x, int M, int K,
                              const step_info * info, float * conv_state, const float * conv_w, float * conv_out,
                              int conv_dim, pc_snap snap, const float * dt_bias, const float * ssm_a, float * pre_bt,
                              float * pre_g, float * qsave, int n_k_heads, float norm_eps) {
    if (!segs || !x || !info || !conv_state || !conv_w || !conv_out || !dt_bias || !ssm_a || !pre_bt || !pre_g
        || M < 2 || M > 9 || K <= 0 || (K % 32) != 0 || conv_dim <= 0) {
        return false;
    }
    for (int i = 0; i < 4; i++) {
        if (!segs[i].w8 || !segs[i].wsc || !segs[i].out || segs[i].n_rows <= 0) {
            return false;
        }
    }
    // C2 geometry: 512-thread work-groups own 128 rows; the beta/alpha rows
    // must occupy their own trailing work-group (<=128 rows) so the coefficient
    // barrier is work-group-local.  The qkv/gate row counts must be multiples
    // of 128 (8192/4096 and the unit tests are).
    constexpr int RB_C2 = 128;
    if (segs[0].n_rows != conv_dim || segs[0].out_stride != conv_dim || segs[1].out_stride != segs[1].n_rows
        || segs[2].n_rows != segs[3].n_rows || segs[2].out_stride != segs[2].n_rows
        || segs[3].out_stride != segs[3].n_rows || (segs[0].n_rows % RB_C2) != 0
        || (segs[1].n_rows % RB_C2) != 0 || 2 * segs[2].n_rows > RB_C2 || n_k_heads <= 0
        || 2 * n_k_heads > segs[0].n_rows / 128 || conv_dim != segs[0].n_rows
        || si::dev::wg_clamped_for_queue(q, 512) < 512) {
        return false;
    }
    const si::dev::profile & dp = si::dev::for_queue(q);
    const size_t ng = (size_t)(K / 32);
    const size_t apad = (M <= 7 ? 48 : 32);
    const size_t slm = (size_t)M * (ng * apad + ng * 2) + (size_t)2 * (size_t)M * (size_t)segs[2].n_rows * 4
                       + (size_t)M * (128 + 4) * 4;
    if (slm > (size_t)dp.slm.budget_bytes) {
        return false;
    }
    const int sg_v = si::dev::profile_int(q, "PF_Q4_VERIFY_SG", si::dev::for_queue(q).decode.verify_sg);
    const bool segs_even = ((segs[0].n_rows | segs[1].n_rows | segs[2].n_rows | segs[3].n_rows) & 1) == 0;
    if (sg_v >= 16 && segs_even && si::dev::wg_clamped_for_queue(q, 1024) >= 1024) {
        return q4_gdn_pre_dispatch_c2<16>(q, segs, x, M, K, info, conv_state, conv_w, conv_out, conv_dim, snap,
                                          dt_bias, ssm_a, pre_bt, pre_g, qsave, n_k_heads, norm_eps);
    }
    return q4_gdn_pre_dispatch_c2<8>(q, segs, x, M, K, info, conv_state, conv_w, conv_out, conv_dim, snap, dt_bias,
                                     ssm_a, pre_bt, pre_g, qsave, n_k_heads, norm_eps);
}

bool gdn_verify_recur_launch(queue & q, const float * conv_out, const float * pre_bt, const float * pre_g,
                             float * state, float * attn_out, const step_info * info, int head_dim, int n_k_heads,
                             int n_heads, int conv_dim, float scale, int n_rows, int tpb_arg, pc_snap snap,
                             bool norm_pre, float norm_eps, int M) {
    if (!conv_out || !pre_bt || !pre_g || !state || !attn_out || !info || head_dim != 128 || n_k_heads <= 0
        || n_heads <= 0 || conv_dim <= 0 || n_rows != 1 || M < 2 || M > 9) {
        return false;
    }
    (void)tpb_arg;
#define GV_REC(MM)                                                                                                   \
    do {                                                                                                             \
        gdn_verify_recur_impl<MM>(q, conv_out, pre_bt, pre_g, state, attn_out, info, n_k_heads, n_heads, conv_dim,  \
                                  scale, snap, norm_pre, norm_eps);                                                  \
        return true;                                                                                                 \
    } while (0)
    switch (M) {
    case 2: GV_REC(2);
    case 3: GV_REC(3);
    case 4: GV_REC(4);
    case 5: GV_REC(5);
    case 6: GV_REC(6);
    case 7: GV_REC(7);
    case 8: GV_REC(8);
    case 9: GV_REC(9);
    default: return false;
    }
#undef GV_REC
}

bool q4_gdn_norm_quant_gemv_rows_launch(queue & q, const i8_grp_seg & seg, const float * attn, const float * z,
                                        const float * weight, int n_heads, int head_dim, float eps, bool sigmoid_gate,
                                        int M, int K, int8_t * xq_tmp, uint16_t * asa_tmp) {
    if (!seg.w8 || !seg.wsc || !seg.out || !attn || !z || !weight || n_heads <= 0 || head_dim <= 0
        || (head_dim % 32) != 0 || head_dim > 256 || K != n_heads * head_dim || seg.n_rows <= 0 || (K % 32) != 0
        || M < 2 || M > 9 || !qv_slm_ok(q, M, K)) {
        return false;
    }
    if (!(xq_tmp && asa_tmp)) {
        xq_tmp = nullptr;
        asa_tmp = nullptr;
    }
    if (si::dev::wg_clamped_for_queue(q, 1024) < 1024) {
        return false;
    }
    if (xq_tmp) {
        q4_gdn_norm_quant_rows_kernel(q, attn, z, weight, xq_tmp, asa_tmp, n_heads, head_dim, eps, sigmoid_gate, M, K);
    }
    return q4_gdn_norm_rows_dispatch_m<32>(q, seg, attn, z, weight, n_heads, head_dim, eps, sigmoid_gate, M, K,
                                           xq_tmp, asa_tmp);
}

bool q4_mtp_eh_quant_launch(queue & q, const float * x, int x_stride, int n_rows, int K, int8_t * xq, uint16_t * asa) {
    if (!x || !xq || !asa || n_rows <= 0 || K <= 0 || (K % 32) != 0 || x_stride < K) {
        return false;
    }
    const int ng = K / 32;
    const int cells = n_rows * ng;
    const int nwarps = (cells + 3) / 4;
    q.parallel_for(nd_range<1>((size_t)nwarps * 32, 32), [=](nd_item<1> it) {
        const int lane = (int)it.get_local_id(0);
        const int sub = lane >> 3;
        const int l8 = lane & 7;
        const int task = (int)it.get_group(0) * 4 + sub;
        if (task < cells) {
            const sub_group sgg = it.get_sub_group();
            const int m = task / ng;
            const int g = task - m * ng;
            const float * xr = x + (size_t)m * (size_t)x_stride + (size_t)g * 32;
            float v[4];
            float lmax = 0.f;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float val = xr[l8 * 4 + j];
                v[j] = val;
                lmax = sycl::fmax(lmax, sycl::fabs(val));
            }
            lmax = sycl::fmax(lmax, sycl::permute_group_by_xor(sgg, lmax, 1));
            lmax = sycl::fmax(lmax, sycl::permute_group_by_xor(sgg, lmax, 2));
            lmax = sycl::fmax(lmax, sycl::permute_group_by_xor(sgg, lmax, 4));
            // Same scale/round arithmetic as qv_quant_rows_sg (the verify GEMV
            // path the draft eh_proj used before compact staging): a zero group
            // stores scale 1, inv is 1/sc, not 127/max.
            const float sc = lmax > 0.f ? lmax / 127.0f : 1.0f;
            const float inv = 1.0f / sc;
            uint32_t packed = 0u;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int qi = (int)sycl::round(v[j] * inv);
                const int8_t q8 = (int8_t)sycl::max(-127, sycl::min(127, qi));
                packed |= (uint32_t)(uint8_t)q8 << (8 * j);
            }
            *reinterpret_cast<uint32_t *>(xq + (size_t)m * (size_t)K + (size_t)g * 32 + (size_t)l8 * 4) = packed;
            if (l8 == 0) {
                asa[(size_t)m * (size_t)ng + (size_t)g] = qv_f2h(sc);
            }
        }
    });
    return true;
}

// Shared-embedding NextN input batch with the exact q4_verify_i8_gemv
// (SG=16, C=2) arithmetic the 2-token-per-call draft path used, so the draft
// KV stays bit-identical while the activation crosses PCIe once per token.
// A 512-thread work-group (32 SG16) owns 64 output columns for one 8-row
// (2-token) row group, so T=8 tokens launch 128 work-groups (2048 warps, 50%
// occupancy) instead of the 32-work-group SG kernel's 512.  K is staged in
// four 32-group chunks (8 rows x 32 groups x 32 B = 8 KiB SLM) so the M=32/64
// compact rows fit; the chunk loop preserves the per-lane group order
// (lane_g, +8, +16, ...) and the SG16 reduce_over_group tree.
static void mtp_eh_batch_impl(queue & q, const int8_t * w8, const uint16_t * wsc, int N, int n_embd, int T,
                              const int8_t * xq_e, const uint16_t * asa_e, const int8_t * xq_h,
                              const uint16_t * asa_h, float * out, int out_stride) {
    constexpr int HC = 4;
    constexpr int K = 4096;
    constexpr int NGH = 64;
    constexpr int C = 2;
    constexpr int TX = 512;
    constexpr int SG = 16;
    constexpr int MROW = 8;
    const int M = T * HC;
    const int nrg = (M + MROW - 1) / MROW;
    const int ncol = (N + 63) / 64;
    q.submit([&](handler & h) {
        local_accessor<uint32_t, 1> xq_s((size_t)MROW * 32 * 8, h);
        local_accessor<uint16_t, 1> asa_s((size_t)MROW * 32, h);
        h.parallel_for(nd_range<1>((size_t)nrg * (size_t)ncol * TX, TX),
                       [=](nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int lid = (int)it.get_local_id(0);
            const int sg_id = lid / SG;
            const int lane = lid % SG;
            const sub_group sgg = it.get_sub_group();
            const int gid = (int)it.get_group(0);
            const int rg = gid % nrg;
            const int cb = gid / nrg;
            const int row_base = rg * MROW;
            const int m_rows = (M - row_base) < MROW ? (M - row_base) : MROW;
            const int t_start = row_base >> 2;
            const int ntok = (m_rows + HC - 1) / HC;
            uint32_t * sx = xq_s.get_multi_ptr<access::decorated::no>().get();
            uint16_t * sa = asa_s.get_multi_ptr<access::decorated::no>().get();
            const int col0 = cb * 64 + sg_id * C;
            bool ok[C];
#pragma unroll
            for (int c = 0; c < C; c++) {
                ok[c] = col0 + c < N;
            }
            float acc[MROW][C];
#pragma unroll
            for (int m = 0; m < MROW; m++) {
#pragma unroll
                for (int c = 0; c < C; c++) {
                    acc[m][c] = 0.f;
                }
            }
            const int lane_g = lane >> 1;
            const int part = lane & 1;
#pragma unroll 1
            for (int ch = 0; ch < 4; ch++) {
                const bool lo = ch < 2;
                const int gbase = (ch & 1) * 32;
                const int nrows_s = lo ? ntok : m_rows;
                const int ntasks = nrows_s * 32;
                for (int task = lid; task < ntasks; task += TX) {
                    const int row = task >> 5;
                    const int gl = task & 31;
                    const int ga = gbase + gl;
                    const int8_t * src = lo ? xq_e + (size_t)(t_start + row) * (size_t)n_embd + (size_t)ga * 32
                                            : xq_h + (size_t)(row_base + row) * (size_t)n_embd + (size_t)ga * 32;
                    uint32_t * dst = sx + ((size_t)row * 32 + (size_t)gl) * 8;
                    const uint4 v0 = *reinterpret_cast<const uint4 *>(src);
                    const uint4 v1 = *reinterpret_cast<const uint4 *>(src + 16);
                    dst[0] = v0.x();
                    dst[1] = v0.y();
                    dst[2] = v0.z();
                    dst[3] = v0.w();
                    dst[4] = v1.x();
                    dst[5] = v1.y();
                    dst[6] = v1.z();
                    dst[7] = v1.w();
                    sa[(size_t)row * 32 + (size_t)gl] = (lo ? asa_e : asa_h)[(size_t)(lo ? (t_start + row) : (row_base + row))
                                                                           * (size_t)NGH + (size_t)ga];
                }
                sycl::group_barrier(it.get_group());
                for (int base = 0; base < 32; base += 8) {
                    const int gl = base + lane_g;
                    const int g = ch * 32 + gl;
                    uint4 wv[C];
                    float scw[C];
#pragma unroll
                    for (int c = 0; c < C; c++) {
                        if (ok[c]) {
                            const int nv = col0 + c;
                            const int8_t * wr = w8 + (size_t)nv * (size_t)K + (size_t)g * 32 + (size_t)part * 16;
                            wv[c] = *reinterpret_cast<const uint4 *>(wr);
                            scw[c] = part == 0 ? qv_h2f(wsc[(size_t)g * (size_t)N + (size_t)nv]) : 0.f;
                        } else {
                            wv[c] = uint4(0, 0, 0, 0);
                            scw[c] = 0.f;
                        }
                    }
#pragma unroll
                    for (int m = 0; m < MROW; m++) {
                        if (m < m_rows) {
                            const int row_s = lo ? (m >> 2) : m;
                            const uint32_t * xp = sx + ((size_t)row_s * 32 + (size_t)gl) * 8 + (size_t)part * 4;
                            const uint4 xv(xp[0], xp[1], xp[2], xp[3]);
                            const float saf = qv_h2f(sa[(size_t)row_s * 32 + (size_t)gl]);
#pragma unroll
                            for (int c = 0; c < C; c++) {
                                if (ok[c]) {
                                    int32_t qd = 0;
                                    qd = dp4a_s8s8((int32_t)xv.x(), (int32_t)wv[c].x(), qd);
                                    qd = dp4a_s8s8((int32_t)xv.y(), (int32_t)wv[c].y(), qd);
                                    qd = dp4a_s8s8((int32_t)xv.z(), (int32_t)wv[c].z(), qd);
                                    qd = dp4a_s8s8((int32_t)xv.w(), (int32_t)wv[c].w(), qd);
                                    qd += sycl::permute_group_by_xor(sgg, qd, 1);
                                    if (part == 0) {
                                        acc[m][c] += saf * (scw[c] * (float)qd);
                                    }
                                }
                            }
                        }
                    }
                }
                sycl::group_barrier(it.get_group());
            }
#pragma unroll
            for (int c = 0; c < C; c++) {
                if (ok[c]) {
                    const int nv = col0 + c;
#pragma unroll
                    for (int m = 0; m < MROW; m++) {
                        if (m < m_rows) {
                            const float tot = reduce_over_group(sgg, acc[m][c], plus<float>());
                            if (lane == 0) {
                                out[(size_t)(row_base + m) * (size_t)out_stride + (size_t)nv] = tot;
                            }
                        }
                    }
                }
            }
        });
    });
}

bool q4_mtp_eh_batch_launch(queue & q, const int8_t * w8, const uint16_t * wsc, int N, int n_embd, int hc, int T,
                            const int8_t * xq_e, const uint16_t * asa_e, const int8_t * xq_h,
                            const uint16_t * asa_h, float * out, int out_stride) {
    if (!w8 || !wsc || !xq_e || !asa_e || !xq_h || !asa_h || !out || N <= 0 || n_embd != 2048 || hc != 4 || T < 1
        || T > 16 || out_stride <= 0) {
        return false;
    }
    const si::dev::profile & dp = si::dev::for_queue(q);
    if (si::dev::wg_clamped_for_queue(q, 512) < 512
        || (size_t)(8 * 32 * 8 * 4 + 8 * 32 * 2) > (size_t)dp.slm.budget_bytes) {
        return false;
    }
    mtp_eh_batch_impl(q, w8, wsc, N, n_embd, T, xq_e, asa_e, xq_h, asa_h, out, out_stride);
    return true;
}

} // namespace si
