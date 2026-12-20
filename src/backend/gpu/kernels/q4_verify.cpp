// qwen4exp MTP-verify (M = 2..9 rows) kernels for the 35B geometry.
//
// The verify forward is a small-M (k+1 row) dense pass over both cards.  OneDNN's
// batched native GEMM (nat_gemm) underfills the card on the narrow shared/HC
// shapes (N=512 gate/up: 16 WGs, 64 warps) and each call re-quantizes the
// activation, while the decode path's fused kernels are M == 1 only.  These are
// the M-row forms:
//
//   * shared gate/up: one launch quantizes x per 32-value group into SLM and
//     computes both gate and up (the activation is shared), applies
//     silu(gate)*up and writes the compact hidden h [M][n_ff].
//   * shared down: one launch quantizes h into SLM and runs the down GEMV.
//   * HC tail: one launch quantizes the post-silu low-rank vector, runs the
//     four-stream HC up GEMV (weights read once for all M rows), mixes the
//     streams and runs the F32 inject projection.
//
// The integer dp4a dots use the signed store directly (the 0x80 XOR and group
// sum plane of the M=1 unsigned-dot kernels are exact identities); activation
// scales/rounding/clamping are the same formula as act_quant_grp_launch, so
// the quantized activations are bit-identical and only the float accumulation
// order of the group terms moves.
#include "kernels.h"
#include "kernel_utils.h"
#include "dp4a.h"
#include "device/device_profile.h"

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
            it.barrier(access::fence_space::local_space);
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
            it.barrier(access::fence_space::local_space);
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
            it.barrier(access::fence_space::local_space);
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
                it.barrier(access::fence_space::local_space);
                const int cl = sgid;
                const int c = cbase + cl;
                const int lstr = lane >> 3;
                const int lgrp = lane & 7;
                const int8_t * wrow = upw8 + ((size_t)lstr * (size_t)NEMBD + (size_t)c) * K;
                const uint4 w0 = *reinterpret_cast<const uint4 *>(wrow + (size_t)lgrp * 32);
                const uint4 w1 = *reinterpret_cast<const uint4 *>(wrow + (size_t)lgrp * 32 + 16);
                const uint16_t wsv = sw_s[((size_t)lgrp * 4 + (size_t)lstr) * C_PER_WG + (size_t)cl];
                const int * xqb =
                        reinterpret_cast<const int *>(xq_s.get_multi_ptr<access::decorated::no>().get());
#pragma unroll
                for (int m = 0; m < M; m++) {
                    const int * xp = xqb + (size_t)m * (K / 4) + (size_t)lgrp * 8;
                    int32_t qd = 0;
                    qd = dp4a_s8s8(xp[0], (int32_t)w0.x(), qd);
                    qd = dp4a_s8s8(xp[1], (int32_t)w0.y(), qd);
                    qd = dp4a_s8s8(xp[2], (int32_t)w0.z(), qd);
                    qd = dp4a_s8s8(xp[3], (int32_t)w0.w(), qd);
                    qd = dp4a_s8s8(xp[4], (int32_t)w1.x(), qd);
                    qd = dp4a_s8s8(xp[5], (int32_t)w1.y(), qd);
                    qd = dp4a_s8s8(xp[6], (int32_t)w1.z(), qd);
                    qd = dp4a_s8s8(xp[7], (int32_t)w1.w(), qd);
                    float r = vfy_h2f(asa_s[(size_t)m * NG + lgrp]) * vfy_h2f(wsv) * (float)qd;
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
                it.barrier(access::fence_space::local_space);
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
        || iK != 8192 || iN != 4 || M < 2 || M > 9 || (((uintptr_t)iw_f32 & 15) != 0) || (((uintptr_t)xn & 15) != 0)) {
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
    default:
        return false;
    }
#undef VFY_HC
}

} // namespace si
