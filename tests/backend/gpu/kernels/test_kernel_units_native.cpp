// Model-free unit tests for the native-width weight stores (u4, 5-bit,
// codebook, 2-bit) and the narrow grouped-int8 GEMVs.
//
// The weights are synthetic GGUF blocks packed by the production packers, and
// the references decode the same store definition in scalar C++.  This is the
// numerical half of the u4/k5/cb4/int8 kernels: a packing or lane-mapping
// regression cannot hide behind "the model's logits moved".
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "dnnl_gemm.h"
#include "kernels.h"
#include "quant.h"
#include "w4.h"

using namespace si;
using namespace sycl;

static int g_fail = 0;
static void fail(const char * name, const char * what) {
    std::printf("%-32s FAIL (%s)\n", name, what);
    g_fail++;
}
static void check_f32(const char * name, const std::vector<float> & got, const std::vector<float> & exp, double tol,
                      double floor = 1.0) {
    if (got.size() != exp.size()) return fail(name, "size");
    double maxd = 0, maxv = 0;
    for (size_t i = 0; i < got.size(); i++) {
        maxd = std::max(maxd, (double)std::fabs(got[i] - exp[i]));
        maxv = std::max(maxv, (double)std::fabs(exp[i]));
    }
    const bool ok = maxd <= tol * std::max(floor, maxv);
    std::printf("%-32s n=%-6zu max|exp|=%.5f max|diff|=%.3e %s\n", name, got.size(), maxv, maxd, ok ? "OK" : "FAIL");
    if (!ok) g_fail++;
}
static void check_i8(const char * name, const std::vector<int8_t> & got, const std::vector<int8_t> & exp) {
    bool ok = got.size() == exp.size();
    for (size_t i = 0; ok && i < got.size(); i++) ok = got[i] == exp[i];
    std::printf("%-32s n=%-6zu %s\n", name, got.size(), ok ? "OK" : "FAIL");
    if (!ok) g_fail++;
}
static float rnd(int i, float scale = 2.0f) {
    const unsigned h = (unsigned)(i * 2654435761u + 1013904223u);
    return ((float)((h >> 8) & 0xffff) / 32768.0f - 1.0f) * scale;
}

static float silu_(float v) { return v / (1.0f + std::exp(-v)); }
template <typename T> static T * dev(queue & q, size_t n) { return malloc_device<T>(n, q); }
template <typename T> static void up(queue & q, T * d, const std::vector<T> & h) {
    q.memcpy(d, h.data(), h.size() * sizeof(T)).wait();
}

// Per-32-group symmetric int8 activation, in the layouts the kernels consume.
struct act {
    std::vector<int8_t> xq;      // [K]
    std::vector<int8_t> axe, axo; // [K/2] even/odd split
    std::vector<uint16_t> asa;   // [ng] f16 scale
    std::vector<float> xs;       // [ng] group sum of the int8 values
};
static act make_act(const std::vector<float> & x, int K) {
    const int ng = K / 32;
    act a;
    a.xq.resize((size_t)K);
    a.axe.resize((size_t)K / 2);
    a.axo.resize((size_t)K / 2);
    a.asa.resize((size_t)ng);
    a.xs.assign((size_t)ng, 0.f);
    for (int g = 0; g < ng; g++) {
        float mx = 0;
        for (int i = 0; i < 32; i++) mx = std::max(mx, std::fabs(x[(size_t)g * 32 + i]));
        const float sc = mx > 0 ? mx / 127.0f : 1.0f;
        a.asa[g] = ggml_float_to_half(sc);
        float sum = 0;
        for (int i = 0; i < 32; i++) {
            const int q = (int)std::max(-127.f, std::min(127.f, std::round(x[(size_t)g * 32 + i] / sc)));
            a.xq[(size_t)g * 32 + i] = (int8_t)q;
            sum += q;
        }
        a.xs[g] = sum;
    }
    for (int j = 0; j < K / 2; j++) {
        a.axe[j] = a.xq[2 * j];
        a.axo[j] = a.xq[2 * j + 1];
    }
    return a;
}

// A Q4_K tensor, N rows of one 256-value superblock each.
static std::vector<block_q4_K> make_q4k(int N, int K) {
    std::vector<block_q4_K> b((size_t)N * (K / 256));
    for (size_t n = 0; n < b.size(); n++) {
        b[n].d = ggml_float_to_half(0.004f * (float)((n % 5) + 1));
        b[n].dmin = ggml_float_to_half(0.001f * (float)((n % 3) + 1));
        for (int i = 0; i < K_SCALE_SIZE; i++) b[n].scales[i] = (uint8_t)(0x11 + 7 * i + n);
        for (int i = 0; i < QK_K / 2; i++) b[n].qs[i] = (uint8_t)((n * 37 + i * 11) & 0xFF);
    }
    return b;
}

// dequantized reference weight row
static void ref_row(const void * blocks, uint32_t type, int K, int row, std::vector<float> & w) {
    w.resize((size_t)K);
    dequantize_row(type, (const char *)blocks + (size_t)row * quant_row_bytes(type, K), w.data(), K);
}

static void test_w4(queue & q) {
    // 128 rows keeps the Q4_K superblocks and exercises the row-block tile;
    // N=3 output columns keeps the reference small.  K is a multiple of 256.
    const int K = 512, N = 3, M = 2;
    auto blocks = make_q4k(N, K);
    w4t w;
    if (!w4_pack(12, blocks.data(), K, N, w)) return fail("w4_pack", "false");
    std::vector<float> x((size_t)M * K);
    for (size_t i = 0; i < x.size(); i++) x[i] = rnd((int)i + 100);
    std::vector<act> a(M);
    for (int m = 0; m < M; m++) {
        std::vector<float> xr(x.begin() + (size_t)m * K, x.begin() + (size_t)(m + 1) * K);
        a[m] = make_act(xr, K);
    }

    uint8_t * d_vals = dev<uint8_t>(q, w.vals.size());
    uint16_t * d_scale = dev<uint16_t>(q, w.scale.size()), *d_off = dev<uint16_t>(q, w.off.size());
    up(q, d_vals, w.vals);
    up(q, d_scale, w.scale);
    up(q, d_off, w.off);

    // M = 1
    int8_t * d_axe = dev<int8_t>(q, a[0].axe.size()), *d_axo = dev<int8_t>(q, a[0].axo.size());
    uint16_t * d_asa = dev<uint16_t>(q, a[0].asa.size());
    float * d_xs = dev<float>(q, a[0].xs.size());
    float * d_out = dev<float>(q, (size_t)N);
    up(q, d_axe, a[0].axe); up(q, d_axo, a[0].axo); up(q, d_asa, a[0].asa); up(q, d_xs, a[0].xs);
    w4_gemv_launch(q, d_vals, d_scale, d_off, d_axe, d_axo, d_asa, d_xs, d_out, N, nullptr, 1.f, K, N);
    std::vector<float> got(N), exp(N);
    q.memcpy(got.data(), d_out, N * 4).wait();
    std::vector<float> wrow;
    for (int n = 0; n < N; n++) {
        ref_row(blocks.data(), 12, K, n, wrow);
        double s = 0;
        for (int k = 0; k < K; k++) s += (double)wrow[k] * ggml_half_to_float(a[0].asa[k / 32]) * a[0].xq[k];
        exp[n] = (float)s;
    }
    check_f32("w4_gemv_launch", got, exp, 2e-3, 1e-3);

    // fused quantizer + u4 GEMV: the same row, with the activation quantized
    // inside the launcher (sycl::half scale, one f16 ulp from the CPU form).
    float * d_xf = dev<float>(q, K);
    float * d_of = dev<float>(q, (size_t)N);
    up(q, d_xf, std::vector<float>(x.begin(), x.begin() + K));
    w4_grp_seg qseg{};
    qseg.vals = d_vals; qseg.scale = d_scale; qseg.off = d_off; qseg.n_rows = N;
    qseg.out = d_of; qseg.alpha = 1.f; qseg.residual = nullptr;
    const bool qok = w4_grp_quant_gemv_launch(q, &qseg, 1, N, d_xf, nullptr, K);
    if (!qok) {
        fail("w4_grp_quant_gemv", "declined");
    } else {
        std::vector<float> gq(N);
        q.memcpy(gq.data(), d_of, N * 4).wait();
        check_f32("w4_grp_quant_gemv", gq, exp, 1e-3, 1e-3);
    }

    // M = 2
    std::vector<int8_t> axe2((size_t)M * (K / 2)), axo2((size_t)M * (K / 2));
    std::vector<uint16_t> asa2;
    std::vector<float> xs2;
    for (int m = 0; m < M; m++) {
        std::memcpy(axe2.data() + (size_t)m * (K / 2), a[m].axe.data(), (size_t)K / 2);
        std::memcpy(axo2.data() + (size_t)m * (K / 2), a[m].axo.data(), (size_t)K / 2);
        asa2.insert(asa2.end(), a[m].asa.begin(), a[m].asa.end());
        xs2.insert(xs2.end(), a[m].xs.begin(), a[m].xs.end());
    }
    int8_t * d_axe2 = dev<int8_t>(q, axe2.size()), *d_axo2 = dev<int8_t>(q, axo2.size());
    uint16_t * d_asa2 = dev<uint16_t>(q, asa2.size());
    float * d_xs2 = dev<float>(q, xs2.size());
    float * d_out2 = dev<float>(q, (size_t)M * N), *d_outn = dev<float>(q, (size_t)M * N);
    up(q, d_axe2, axe2); up(q, d_axo2, axo2); up(q, d_asa2, asa2); up(q, d_xs2, xs2);
    w4_gemm_launch(q, d_vals, d_scale, d_off, d_axe2, d_axo2, d_asa2, d_xs2, d_out2, N, nullptr, 1.f, M, K, N);
    std::vector<float> got2((size_t)M * N), exp2((size_t)M * N);
    q.memcpy(got2.data(), d_out2, got2.size() * 4).wait();
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            ref_row(blocks.data(), 12, K, n, wrow);
            double s = 0;
            for (int k = 0; k < K; k++) s += (double)wrow[k] * ggml_half_to_float(a[m].asa[k / 32]) * a[m].xq[k];
            exp2[(size_t)m * N + n] = (float)s;
        }
    }
    check_f32("w4_gemm_launch", got2, exp2, 2e-3, 1e-3);

    const bool nat = nat_gemm_launch(q, 0, d_vals, nullptr, nullptr, d_scale, d_off, nullptr, nullptr, d_axe2,
                                     d_axo2, nullptr, d_asa2, d_xs2, d_outn, N, nullptr, 1.f, M, K, N);
    if (!nat) {
        fail("nat_gemm_launch", "declined fmt 0 M=2");
    } else {
        std::vector<float> gotn((size_t)M * N);
        q.memcpy(gotn.data(), d_outn, gotn.size() * 4).wait();
        check_f32("nat_gemm_launch fmt0", gotn, exp2, 2e-3, 1e-3);
    }

    free(d_vals, q); free(d_scale, q); free(d_off, q); free(d_axe, q); free(d_axo, q); free(d_asa, q);
    free(d_xs, q); free(d_out, q); free(d_axe2, q); free(d_axo2, q); free(d_asa2, q); free(d_xs2, q);
    free(d_out2, q); free(d_outn, q); free(d_xf, q); free(d_of, q);
}

static void test_k5_expand(queue & q) {
    const int K = 256, N = 3;
    std::vector<block_q5_K> src((size_t)N);
    for (int n = 0; n < N; n++) {
        src[n].d = ggml_float_to_half(0.003f * (n + 1));
        src[n].dmin = ggml_float_to_half(0.001f * (n + 1));
        for (int i = 0; i < K_SCALE_SIZE; i++) src[n].scales[i] = (uint8_t)(0x12 + 5 * i + n);
        for (int i = 0; i < QK_K / 8; i++) src[n].qh[i] = (uint8_t)((n * 17 + i * 31) & 0xFF);
        for (int i = 0; i < QK_K / 2; i++) src[n].qs[i] = (uint8_t)((n * 23 + i * 9) & 0xFF);
    }
    k5t w;
    if (!k5_pack(13, src.data(), K, N, w)) return fail("k5_pack", "false");
    std::vector<uint32_t> bl(16);
    for (int i = 0; i < 16; i++) {
        bl[i] = (uint32_t)(i & 1) | ((uint32_t)((i >> 1) & 1) << 8) | ((uint32_t)((i >> 2) & 1) << 16) |
                ((uint32_t)((i >> 3) & 1) << 24);
    }
    uint8_t * d_v = dev<uint8_t>(q, w.vals.size());
    uint8_t * d_h = dev<uint8_t>(q, w.hi.size());
    uint32_t * d_bl = dev<uint32_t>(q, bl.size());
    int8_t * d_o = dev<int8_t>(q, (size_t)N * K);
    up(q, d_v, w.vals); up(q, d_h, w.hi); up(q, d_bl, bl);
    k5_expand_launch(q, d_v, d_h, d_bl, d_o, K, N);
    std::vector<int8_t> got((size_t)N * K), exp((size_t)N * K);
    q.memcpy(got.data(), d_o, got.size()).wait();
    for (int n = 0; n < N; n++) {
        const block_q5_K & b = src[n];
        for (int i = 0; i < K; i++) {
            const int j64 = i / 64;
            const int l = i % 64;
            const int l32 = l & 31;
            const int lo = (l < 32) ? (b.qs[j64 * 32 + l32] & 0xF) : ((b.qs[j64 * 32 + l32] >> 4) & 0xF);
            const int bit = (l < 32) ? (2 * j64) : (2 * j64 + 1);
            const int hi = (b.qh[l32] >> bit) & 1;
            exp[(size_t)n * K + i] = (int8_t)(lo | (hi << 4));
        }
    }
    check_i8("k5_expand_launch", got, exp);
    free(d_v, q); free(d_h, q); free(d_bl, q); free(d_o, q);
}

static void test_w2(queue & q) {
    const int K = 256, N = 3;
    auto blocks = make_q4k(N, K);
    w2t w;
    if (!w2_pack_any(12, blocks.data(), K, N, w)) return fail("w2_pack_any", "false");
    std::vector<float> x((size_t)K);
    for (size_t i = 0; i < x.size(); i++) x[i] = rnd((int)i + 900);
    act a = make_act(x, K);
    uint8_t * d_vals = dev<uint8_t>(q, w.vals.size());
    uint16_t * d_scale = dev<uint16_t>(q, w.scale.size()), *d_off = dev<uint16_t>(q, w.off.size());
    int8_t * d_xq = dev<int8_t>(q, a.xq.size());
    uint16_t * d_asa = dev<uint16_t>(q, a.asa.size());
    float * d_xs = dev<float>(q, a.xs.size());
    float * d_out = dev<float>(q, (size_t)N);
    up(q, d_vals, w.vals); up(q, d_scale, w.scale); up(q, d_off, w.off);
    up(q, d_xq, a.xq); up(q, d_asa, a.asa); up(q, d_xs, a.xs);
    w2_gemv_launch(q, d_vals, d_scale, d_off, d_xq, d_asa, d_xs, d_out, N, nullptr, 1.f, K, N);
    std::vector<float> got(N), exp(N, 0.f);
    q.memcpy(got.data(), d_out, N * 4).wait();
    const int ng = K / 32;
    for (int n = 0; n < N; n++) {
        double s = 0;
        for (int g = 0; g < ng; g++) {
            int32_t qd = 0;
            for (int i = 0; i < 32; i++) {
                const int k = g * 32 + i;
                const int q = (w.vals[(size_t)n * (K / 4) + k / 4] >> (2 * (k & 3))) & 3;
                qd += q * a.xq[k];
            }
            const float step = ggml_half_to_float(w.scale[(size_t)g * N + n]);
            const float off = ggml_half_to_float(w.off[(size_t)g * N + n]);
            s += (double)ggml_half_to_float(a.asa[g]) * (step * (float)qd + off * a.xs[g]);
        }
        exp[n] = (float)s;
    }
    check_f32("w2_gemv_launch", got, exp, 1e-5, 1e-3);
    free(d_vals, q); free(d_scale, q); free(d_off, q); free(d_xq, q); free(d_asa, q); free(d_xs, q);
    free(d_out, q);
}

static void test_cb4(queue & q) {
    // One IQ4_NL block per 32 values: f16 d + 16 index bytes.
    const int K = 64, N = 3, ng = K / 32;
    std::vector<block_iq4_nl> src((size_t)N * ng);
    for (size_t j = 0; j < src.size(); j++) {
        src[j].d = ggml_float_to_half(0.003f * (float)((j % 5) + 1));
        for (int i = 0; i < 16; i++) src[j].qs[i] = (uint8_t)((j * 29 + i * 7) & 0xFF);
    }
    cb4t w;
    if (!cb4_pack(20, src.data(), K, N, w)) return fail("cb4_pack", "false");
    std::vector<float> x((size_t)K);
    for (size_t i = 0; i < x.size(); i++) x[i] = rnd((int)i + 1500);
    act a = make_act(x, K);
    uint8_t * d_idx = dev<uint8_t>(q, w.idx.size());
    uint16_t * d_scale = dev<uint16_t>(q, w.scale.size());
    int8_t * d_xq = dev<int8_t>(q, a.xq.size());
    uint16_t * d_asa = dev<uint16_t>(q, a.asa.size());
    float * d_xs = dev<float>(q, a.xs.size());
    float * d_out = dev<float>(q, (size_t)N);
    std::vector<uint16_t> lut16(256);
    for (int b = 0; b < 256; b++) {
        lut16[b] = (uint16_t)((uint8_t)kvalues_iq4nl[b & 0xF] | ((uint16_t)(uint8_t)kvalues_iq4nl[b >> 4] << 8));
    }
    uint16_t * d_lut = dev<uint16_t>(q, lut16.size());
    up(q, d_idx, w.idx); up(q, d_scale, w.scale); up(q, d_lut, lut16);
    up(q, d_xq, a.xq); up(q, d_asa, a.asa); up(q, d_xs, a.xs);
    cb4_gemv_launch(q, d_idx, d_lut, d_scale, d_xq, d_asa, d_xs, d_out, nullptr, 1.f, K, N);
    std::vector<float> got(N), exp(N, 0.f);
    q.memcpy(got.data(), d_out, N * 4).wait();
    for (int n = 0; n < N; n++) {
        double s = 0;
        for (int g = 0; g < ng; g++) {
            int32_t qd = 0;
            for (int i = 0; i < 32; i++) {
                const uint8_t b = w.idx[(size_t)n * (K / 2) + g * 16 + i / 2];
                const int idx = (i & 1) ? (b >> 4) : (b & 0xF);
                qd += (int32_t)kvalues_iq4nl[idx] * a.xq[g * 32 + i];
            }
            s += (double)ggml_half_to_float(a.asa[g]) * ggml_half_to_float(w.scale[(size_t)g * N + n]) * (float)qd;
        }
        exp[n] = (float)s;
    }
    check_f32("cb4_gemv_launch", got, exp, 1e-5, 1e-3);

    int8_t * d_e = dev<int8_t>(q, (size_t)N * K);
    cb4_expand_launch(q, d_idx, d_lut, d_e, K, N);
    std::vector<int8_t> ex((size_t)N * K);
    q.memcpy(ex.data(), d_e, ex.size()).wait();
    std::vector<int8_t> eexp(ex.size());
    for (int n = 0; n < N; n++) {
        for (int k = 0; k < K; k++) {
            const uint8_t b = w.idx[(size_t)n * (K / 2) + (k / 32) * 16 + (k % 32) / 2];
            const int idx = (k & 1) ? (b >> 4) : (b & 0xF);
            eexp[(size_t)n * K + k] = kvalues_iq4nl[idx];
        }
    }
    check_i8("cb4_expand_launch", ex, eexp);
    free(d_idx, q); free(d_scale, q); free(d_lut, q); free(d_xq, q); free(d_asa, q); free(d_xs, q);
    free(d_out, q); free(d_e, q);
}

static void test_i8grp(queue & q) {
    const int K = 512, N = 5, M = 2, ng = K / 32;
    std::vector<int8_t> w((size_t)N * K);
    std::vector<uint16_t> wsc((size_t)ng * N);
    for (size_t i = 0; i < w.size(); i++) w[i] = (int8_t)((int)(i * 13) % 255 - 127);
    for (int g = 0; g < ng; g++) {
        for (int n = 0; n < N; n++) wsc[(size_t)g * N + n] = ggml_float_to_half(0.002f * (float)((g + n) % 5 + 1));
    }
    std::vector<float> x((size_t)K);
    for (size_t i = 0; i < x.size(); i++) x[i] = rnd((int)i + 2100);
    act a = make_act(x, K);
    int8_t * d_w = dev<int8_t>(q, w.size());
    uint16_t * d_wsc = dev<uint16_t>(q, wsc.size());
    int8_t * d_xq = dev<int8_t>(q, a.xq.size());
    uint16_t * d_asa = dev<uint16_t>(q, a.asa.size());
    float * d_xs = dev<float>(q, a.xs.size());
    float * d_out = dev<float>(q, (size_t)N);
    up(q, d_w, w); up(q, d_wsc, wsc); up(q, d_xq, a.xq); up(q, d_asa, a.asa); up(q, d_xs, a.xs);

    auto ref = [&](int n) {
        double s = 0;
        for (int g = 0; g < ng; g++) {
            int32_t qd = 0;
            for (int i = 0; i < 32; i++) qd += (int32_t)w[(size_t)n * K + g * 32 + i] * a.xq[g * 32 + i];
            s += (double)ggml_half_to_float(a.asa[g]) * ggml_half_to_float(wsc[(size_t)g * N + n]) * qd;
        }
        return (float)s;
    };
    std::vector<float> exp(N);
    for (int n = 0; n < N; n++) exp[n] = ref(n);

    i8_grp_gemv_launch(q, d_w, d_wsc, d_xq, d_asa, d_xs, d_out, nullptr, 1.f, K, N);
    std::vector<float> got(N);
    q.memcpy(got.data(), d_out, N * 4).wait();
    check_f32("i8_grp_gemv_launch", got, exp, 1e-5, 1e-3);

    // M rows of activation, one segment.
    std::vector<int8_t> xq2((size_t)M * K);
    std::vector<uint16_t> asa2;
    std::vector<float> xs2;
    for (int m = 0; m < M; m++) {
        std::vector<float> xm((size_t)K);
        for (int i = 0; i < K; i++) xm[i] = x[i] * (1.0f + 0.1f * m);
        act am = make_act(xm, K);
        std::memcpy(xq2.data() + (size_t)m * K, am.xq.data(), K);
        asa2.insert(asa2.end(), am.asa.begin(), am.asa.end());
        xs2.insert(xs2.end(), am.xs.begin(), am.xs.end());
    }
    int8_t * d_xq2 = dev<int8_t>(q, xq2.size());
    uint16_t * d_asa2 = dev<uint16_t>(q, asa2.size());
    float * d_xs2 = dev<float>(q, xs2.size());
    float * d_out2 = dev<float>(q, (size_t)M * N);
    up(q, d_xq2, xq2); up(q, d_asa2, asa2); up(q, d_xs2, xs2);
    i8_grp_gemv_rows_launch(q, d_w, d_wsc, d_xq2, d_asa2, d_xs2, d_out2, N, nullptr, 1.f, M, K, N);
    std::vector<float> gotr((size_t)M * N), expr((size_t)M * N);
    q.memcpy(gotr.data(), d_out2, gotr.size() * 4).wait();
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            double s = 0;
            for (int g = 0; g < ng; g++) {
                int32_t qd = 0;
                for (int i = 0; i < 32; i++) qd += (int32_t)w[(size_t)n * K + g * 32 + i] * xq2[(size_t)m * K + g * 32 + i];
                s += (double)ggml_half_to_float(asa2[(size_t)m * ng + g]) * ggml_half_to_float(wsc[(size_t)g * N + n]) * qd;
            }
            expr[(size_t)m * N + n] = (float)s;
        }
    }
    check_f32("i8_grp_gemv_rows_launch", gotr, expr, 1e-5, 1e-3);

    // multi: one segment, the same rows as the single-segment form (the NS=1
    // instantiation of the multi path).
    i8_grp_seg segs[1] = {{d_w, d_wsc, N, d_out2, N, 1.f, nullptr}};
    std::vector<float> zero((size_t)M * N, 0.f);
    q.memcpy(d_out2, zero.data(), zero.size() * 4).wait();
    i8_grp_gemv_rows_multi_launch(q, segs, 1, N, d_xq2, d_asa2, d_xs2, M, K);
    std::vector<float> gotm((size_t)M * N);
    q.memcpy(gotm.data(), d_out2, gotm.size() * 4).wait();
    check_f32("i8_grp_gemv_rows_multi", gotm, expr, 1e-5, 1e-3);

    // fused quantizer + GEMV: use the contiguous float row.
    i8_grp_seg qs{d_w, d_wsc, N, d_out, N, 1.f, nullptr};
    float * d_xf = dev<float>(q, x.size());
    up(q, d_xf, x);
    i8_grp_quant_gemv_launch(q, &qs, 1, N, d_xf, nullptr, K);
    std::vector<float> gotq(N);
    q.memcpy(gotq.data(), d_out, N * 4).wait();
    // the fused quantizer stores the scale as sycl::half (round-to-nearest) while
    // this reference uses ggml_float_to_half (truncating): one f16 ulp per group.
    check_f32("i8_grp_quant_gemv", gotq, exp, 1e-3, 1e-3);

    i8_grp_quant_gemv_launch(q, &qs, 1, N, d_xf, nullptr, K, 0.37f);
    q.memcpy(gotq.data(), d_out, N * 4).wait();
    std::vector<float> exp_silu(N);
    for (int n = 0; n < N; n++) exp_silu[n] = silu_(exp[n] * 0.37f);
    check_f32("i8_grp_quant_gemv_silu", gotq, exp_silu, 1e-3, 1e-3);

    free(d_w, q); free(d_wsc, q); free(d_xq, q); free(d_asa, q); free(d_xs, q); free(d_out, q);
    free(d_xq2, q); free(d_asa2, q); free(d_xs2, q); free(d_out2, q); free(d_xf, q);
}

// M=12 is the only shape where nat_gemm's u4 activation stride leaves the
// profile base (48 instead of 32).  Pin it so the profile move cannot silently
// change that specialization.
static void test_nat_wide(queue & q) {
    const int K = 512, N = 3, M = 12;
    auto blocks = make_q4k(N, K);
    w4t w;
    if (!w4_pack(12, blocks.data(), K, N, w)) return fail("w4_pack(m12)", "false");
    std::vector<act> a(M);
    std::vector<int8_t> axe((size_t)M * (K / 2)), axo((size_t)M * (K / 2));
    std::vector<uint16_t> asa;
    std::vector<float> xs;
    for (int m = 0; m < M; m++) {
        std::vector<float> xr((size_t)K);
        for (int k = 0; k < K; k++) xr[k] = rnd(m * K + k + 700);
        a[m] = make_act(xr, K);
        std::memcpy(axe.data() + (size_t)m * (K / 2), a[m].axe.data(), (size_t)K / 2);
        std::memcpy(axo.data() + (size_t)m * (K / 2), a[m].axo.data(), (size_t)K / 2);
        asa.insert(asa.end(), a[m].asa.begin(), a[m].asa.end());
        xs.insert(xs.end(), a[m].xs.begin(), a[m].xs.end());
    }
    uint8_t * d_vals = dev<uint8_t>(q, w.vals.size());
    uint16_t * d_scale = dev<uint16_t>(q, w.scale.size()), *d_off = dev<uint16_t>(q, w.off.size());
    int8_t * d_axe = dev<int8_t>(q, axe.size()), *d_axo = dev<int8_t>(q, axo.size());
    uint16_t * d_asa = dev<uint16_t>(q, asa.size());
    float * d_xs = dev<float>(q, xs.size());
    float * d_out = dev<float>(q, (size_t)M * N);
    up(q, d_vals, w.vals); up(q, d_scale, w.scale); up(q, d_off, w.off);
    up(q, d_axe, axe); up(q, d_axo, axo); up(q, d_asa, asa); up(q, d_xs, xs);
    const bool ok = nat_gemm_launch(q, 0, d_vals, nullptr, nullptr, d_scale, d_off, nullptr, nullptr, d_axe, d_axo,
                                    nullptr, d_asa, d_xs, d_out, N, nullptr, 1.f, M, K, N);
    if (!ok) return fail("nat_gemm_launch fmt0 M=12", "declined");
    std::vector<float> got((size_t)M * N), exp((size_t)M * N);
    q.memcpy(got.data(), d_out, got.size() * 4).wait();
    std::vector<float> wrow;
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            ref_row(blocks.data(), 12, K, n, wrow);
            double s = 0;
            for (int k = 0; k < K; k++) s += (double)wrow[k] * ggml_half_to_float(a[m].asa[k / 32]) * a[m].xq[k];
            exp[(size_t)m * N + n] = (float)s;
        }
    }
    check_f32("nat_gemm_launch fmt0 M=12", got, exp, 2e-3, 1e-3);
    free(d_vals, q); free(d_scale, q); free(d_off, q); free(d_axe, q); free(d_axo, q);
    free(d_asa, q); free(d_xs, q); free(d_out, q);
}

// FNV-1a over the float bits.  The two modes must produce byte-identical
// output for FMT 0/3; the test binary is run twice (knob off/on) and these
// hashes are compared across the runs.
static uint64_t f32_hash(const std::vector<float> & v) {
    uint64_t h = 1469598103934665603ull;
    for (float f : v) {
        uint32_t b;
        std::memcpy(&b, &f, sizeof(b));
        for (int i = 0; i < 4; i++) {
            h ^= (uint32_t)((b >> (8 * i)) & 0xffu);
            h *= 1099511628211ull;
        }
    }
    return h;
}

static void test_nat_big_all(queue & q) {
    // M=16 is the first shape that used to decline k5/cb4.  K=1280 gives 40
    // groups (KT=32 -> an 8-group tail tile); N=20 is a partial RB tile for
    // both SG=8 (RB=16) and SG=16 (RB=8).  N is kept even: the VECST=1 scale
    // staging in nat_gemm_impl misreads odd N with more than one workgroup
    // (pre-existing, reproduces on FMT 0/3 with the knob off too).  Row 7's
    // activations are all zero (inactive row); the reference must be zero there.
    const int M = 16, K = 1280, N = 20, ng = K / 32, inactive = 7;
    // Mirror nat_gemm_launch: default-on, exact "1" enables, "0" opts out.
    // The launcher caches the knob once per process, so the two runs of this
    // binary (unset => big path, PF_NAT_BIG_ALL=0 => old path) cover both modes.
    const char * ev = std::getenv("PF_NAT_BIG_ALL");
    const bool big = !ev || std::atoi(ev) == 1;
    std::printf("%-32s %s\n", "nat_big_all mode", big ? "default-on" : "PF_NAT_BIG_ALL=0");

    std::vector<float> x((size_t)M * K);
    std::vector<act> aa(M);
    std::vector<int8_t> axe((size_t)M * (K / 2)), axo((size_t)M * (K / 2)), axg((size_t)M * K);
    std::vector<uint16_t> asa;
    std::vector<float> xs;
    for (int m = 0; m < M; m++) {
        std::vector<float> xr((size_t)K);
        for (int k = 0; k < K; k++) {
            xr[k] = (m == inactive) ? 0.f : rnd(m * K + k + 3000);
        }
        std::memcpy(x.data() + (size_t)m * K, xr.data(), (size_t)K * sizeof(float));
        aa[m] = make_act(xr, K);
        std::memcpy(axe.data() + (size_t)m * (K / 2), aa[m].axe.data(), (size_t)K / 2);
        std::memcpy(axo.data() + (size_t)m * (K / 2), aa[m].axo.data(), (size_t)K / 2);
        std::memcpy(axg.data() + (size_t)m * K, aa[m].xq.data(), (size_t)K);
        asa.insert(asa.end(), aa[m].asa.begin(), aa[m].asa.end());
        xs.insert(xs.end(), aa[m].xs.begin(), aa[m].xs.end());
    }

    int8_t * d_axe = dev<int8_t>(q, axe.size()), *d_axo = dev<int8_t>(q, axo.size()), *d_axg = dev<int8_t>(q, axg.size());
    uint16_t * d_asa = dev<uint16_t>(q, asa.size());
    float * d_xs = dev<float>(q, xs.size());
    float * d_out = dev<float>(q, (size_t)M * N);
    up(q, d_axe, axe); up(q, d_axo, axo); up(q, d_axg, axg); up(q, d_asa, asa); up(q, d_xs, xs);

    auto reset_out = [&]() {
        std::vector<float> sentinel((size_t)M * N, -777.f);
        q.memcpy(d_out, sentinel.data(), sentinel.size() * sizeof(float)).wait();
    };
    auto unchanged = [&]() {
        std::vector<float> got((size_t)M * N);
        q.memcpy(got.data(), d_out, got.size() * sizeof(float)).wait();
        for (float v : got) {
            if (v != -777.f) return false;
        }
        return true;
    };
    auto dump = [&]() {
        std::vector<float> got((size_t)M * N);
        q.memcpy(got.data(), d_out, got.size() * sizeof(float)).wait();
        return got;
    };
    auto ref_dot = [&](const std::vector<float> & wrow) {
        std::vector<float> exp((size_t)M * N, 0.f);
        for (int m = 0; m < M; m++) {
            for (int n = 0; n < N; n++) {
                double s = 0;
                for (int k = 0; k < K; k++) {
                    s += (double)wrow[(size_t)n * K + k] * ggml_half_to_float(asa[(size_t)m * ng + k / 32]) *
                         aa[m].xq[k];
                }
                exp[(size_t)m * N + n] = (float)s;
            }
        }
        return exp;
    };

    // ---- FMT 1: Q5_K, native 5-bit planes + identity high-bit LUT ----------
    {
        std::vector<block_q5_K> src((size_t)N * (K / QK_K));
        for (size_t j = 0; j < src.size(); j++) {
            src[j].d = ggml_float_to_half(0.003f * (float)((j % 5) + 1));
            src[j].dmin = ggml_float_to_half(0.001f * (float)((j % 3) + 1));
            for (int i = 0; i < K_SCALE_SIZE; i++) src[j].scales[i] = (uint8_t)(0x12 + 5 * i + j);
            for (int i = 0; i < QK_K / 8; i++) src[j].qh[i] = (uint8_t)((j * 17 + i * 31) & 0xFF);
            for (int i = 0; i < QK_K / 2; i++) src[j].qs[i] = (uint8_t)((j * 23 + i * 9) & 0xFF);
        }
        k5t w;
        if (!k5_pack(13, src.data(), K, N, w)) fail("k5_pack(big)", "false");
        std::vector<uint32_t> bit_lut(16);
        for (int i = 0; i < 16; i++) {
            bit_lut[i] = (uint32_t)(i & 1) | ((uint32_t)((i >> 1) & 1) << 8) | ((uint32_t)((i >> 2) & 1) << 16) |
                         ((uint32_t)((i >> 3) & 1) << 24);
        }
        uint8_t * d_v = dev<uint8_t>(q, w.vals.size()), * d_h = dev<uint8_t>(q, w.hi.size());
        uint16_t * d_sc = dev<uint16_t>(q, w.scale.size()), * d_of = dev<uint16_t>(q, w.off.size());
        uint32_t * d_bl = dev<uint32_t>(q, bit_lut.size());
        up(q, d_v, w.vals); up(q, d_h, w.hi); up(q, d_sc, w.scale); up(q, d_of, w.off); up(q, d_bl, bit_lut);
        reset_out();
        const bool ok = nat_gemm_launch(q, 1, d_v, d_h, nullptr, d_sc, d_of, nullptr, d_bl, d_axe, d_axo, d_axg, d_asa,
                                        d_xs, d_out, N, nullptr, 1.f, M, K, N);
        if (big) {
            if (!ok) {
                fail("nat_big fmt1 M=16", "declined");
            } else {
                std::vector<float> wrow((size_t)N * K), exp;
                dequantize_row(13, src.data(), wrow.data(), K * N);
                exp = ref_dot(wrow);
                check_f32("nat_big fmt1 M=16", dump(), exp, 2e-3, 1e-3);
            }
        } else if (ok || !unchanged()) {
            fail("nat_big fmt1 off", "must decline, output untouched");
        } else {
            std::printf("%-32s OK (declined, output untouched)\n", "nat_big fmt1 off");
        }
        free(d_v, q); free(d_h, q); free(d_sc, q); free(d_of, q); free(d_bl, q);
    }

    // ---- FMT 2: IQ4_NL codebook + 256-entry byte-pair LUT ------------------
    {
        std::vector<block_iq4_nl> src((size_t)N * ng);
        for (size_t j = 0; j < src.size(); j++) {
            src[j].d = ggml_float_to_half(0.003f * (float)((j % 5) + 1));
            for (int i = 0; i < 16; i++) src[j].qs[i] = (uint8_t)((j * 29 + i * 7) & 0xFF);
        }
        cb4t w;
        if (!cb4_pack(20, src.data(), K, N, w)) fail("cb4_pack(big)", "false");
        std::vector<uint16_t> lut16(256);
        for (int b = 0; b < 256; b++) {
            lut16[b] = (uint16_t)((uint8_t)kvalues_iq4nl[b & 0xF] | ((uint16_t)(uint8_t)kvalues_iq4nl[b >> 4] << 8));
        }
        uint8_t * d_idx = dev<uint8_t>(q, w.idx.size());
        uint16_t * d_sc = dev<uint16_t>(q, w.scale.size()), * d_lut = dev<uint16_t>(q, lut16.size());
        up(q, d_idx, w.idx); up(q, d_sc, w.scale); up(q, d_lut, lut16);
        reset_out();
        const bool ok = nat_gemm_launch(q, 2, d_idx, nullptr, nullptr, d_sc, nullptr, d_lut, nullptr, d_axe, d_axo,
                                        d_axg, d_asa, d_xs, d_out, N, nullptr, 1.f, M, K, N);
        if (big) {
            if (!ok) {
                fail("nat_big fmt2 M=16", "declined");
            } else {
                std::vector<float> wrow((size_t)N * K), exp;
                dequantize_row(20, src.data(), wrow.data(), K * N);
                exp = ref_dot(wrow);
                check_f32("nat_big fmt2 M=16", dump(), exp, 1e-4, 1e-3);
            }
        } else if (ok || !unchanged()) {
            fail("nat_big fmt2 off", "must decline, output untouched");
        } else {
            std::printf("%-32s OK (declined, output untouched)\n", "nat_big fmt2 off");
        }
        free(d_idx, q); free(d_sc, q); free(d_lut, q);
    }

    // ---- FMT 0/3: the default big path, hashed in both modes ---------------
    {
        auto blocks = make_q4k(N, K);
        w4t w;
        if (!w4_pack(12, blocks.data(), K, N, w)) fail("w4_pack(big)", "false");
        uint8_t * d_v = dev<uint8_t>(q, w.vals.size());
        uint16_t * d_sc = dev<uint16_t>(q, w.scale.size()), * d_of = dev<uint16_t>(q, w.off.size());
        up(q, d_v, w.vals); up(q, d_sc, w.scale); up(q, d_of, w.off);
        reset_out();
        const bool ok = nat_gemm_launch(q, 0, d_v, nullptr, nullptr, d_sc, d_of, nullptr, nullptr, d_axe, d_axo, nullptr,
                                        d_asa, d_xs, d_out, N, nullptr, 1.f, M, K, N);
        if (!ok) {
            fail("nat_big fmt0 M=16", "declined");
        } else {
            {
                std::vector<float> g0 = dump(), wrow((size_t)N * K), exp0;
                dequantize_row(12, blocks.data(), wrow.data(), K * N);
                exp0 = ref_dot(wrow);
                check_f32("nat_big fmt0 ref M=16", g0, exp0, 2e-3, 1e-3);
                std::printf("nat_big fmt0 M=16 hash=%016llx\n", (unsigned long long)f32_hash(g0));
            }
        }
        free(d_v, q); free(d_sc, q); free(d_of, q);
    }
    {
        std::vector<int8_t> wi((size_t)N * K);
        std::vector<uint16_t> wsc((size_t)ng * N);
        for (size_t i = 0; i < wi.size(); i++) wi[i] = (int8_t)((int)(i * 13) % 255 - 127);
        for (int g = 0; g < ng; g++) {
            for (int n = 0; n < N; n++) wsc[(size_t)g * N + n] = ggml_float_to_half(0.002f * (float)((g + n) % 5 + 1));
        }
        int8_t * d_w = dev<int8_t>(q, wi.size());
        uint16_t * d_wsc = dev<uint16_t>(q, wsc.size());
        up(q, d_w, wi); up(q, d_wsc, wsc);
        reset_out();
        const bool ok = nat_gemm_launch(q, 3, nullptr, nullptr, d_w, d_wsc, nullptr, nullptr, nullptr, nullptr, nullptr,
                                        d_axg, d_asa, d_xs, d_out, N, nullptr, 1.f, M, K, N);
        if (!ok) {
            fail("nat_big fmt3 M=16", "declined");
        } else {
            std::printf("nat_big fmt3 M=16 hash=%016llx\n", (unsigned long long)f32_hash(dump()));
        }
        free(d_w, q); free(d_wsc, q);
    }

    free(d_axe, q); free(d_axo, q); free(d_axg, q); free(d_asa, q); free(d_xs, q); free(d_out, q);
}

// The VECST=1 scale staging in nat_gemm_impl used a 16-byte vector load as
// soon as eight columns fit (n + 8 <= N), but &scale[s] is 16-byte aligned only
// when s is even.  With odd N and more than one K-scale row, s = group*N+n can
// be odd and the load read the wrong scales.  N=19 leaves a partial RB tile
// (RB=16 on SG=16, 32 on SG=8) and row 5 is inactive (all-zero activations).
static void test_nat_odd_n(queue & q) {
    const int M = 8, K = 1280, ng = K / 32, inactive = 5;
    // Filled from a pre-fix run; the even-N path is bit-identical across the
    // guard change, so these hashes must stay exactly the same.
    const uint64_t even_hash_fmt0 = 0x0440d1abc088cdf9ull;
    const uint64_t even_hash_fmt3 = 0x4cfbf5748b308daaull;

    std::vector<act> aa(M);
    std::vector<int8_t> axe((size_t)M * (K / 2)), axo((size_t)M * (K / 2)), axg((size_t)M * K);
    std::vector<uint16_t> asa;
    std::vector<float> xs;
    for (int m = 0; m < M; m++) {
        std::vector<float> xr((size_t)K);
        for (int k = 0; k < K; k++) xr[k] = (m == inactive) ? 0.f : rnd(m * K + k + 4100);
        aa[m] = make_act(xr, K);
        std::memcpy(axe.data() + (size_t)m * (K / 2), aa[m].axe.data(), (size_t)K / 2);
        std::memcpy(axo.data() + (size_t)m * (K / 2), aa[m].axo.data(), (size_t)K / 2);
        std::memcpy(axg.data() + (size_t)m * K, aa[m].xq.data(), (size_t)K);
        asa.insert(asa.end(), aa[m].asa.begin(), aa[m].asa.end());
        xs.insert(xs.end(), aa[m].xs.begin(), aa[m].xs.end());
    }
    int8_t * d_axe = dev<int8_t>(q, axe.size()), *d_axo = dev<int8_t>(q, axo.size()), *d_axg = dev<int8_t>(q, axg.size());
    uint16_t * d_asa = dev<uint16_t>(q, asa.size());
    float * d_xs = dev<float>(q, xs.size());
    up(q, d_axe, axe); up(q, d_axo, axo); up(q, d_axg, axg); up(q, d_asa, asa); up(q, d_xs, xs);

    auto ref_dot = [&](const std::vector<float> & wrow, int N) {
        std::vector<float> exp((size_t)M * N, 0.f);
        for (int m = 0; m < M; m++) {
            for (int n = 0; n < N; n++) {
                double s = 0;
                for (int k = 0; k < K; k++) {
                    s += (double)wrow[(size_t)n * K + k] * ggml_half_to_float(asa[(size_t)m * ng + k / 32]) *
                         aa[m].xq[k];
                }
                exp[(size_t)m * N + n] = (float)s;
            }
        }
        return exp;
    };
    auto ref_i8 = [&](const std::vector<int8_t> & w, const std::vector<uint16_t> & wsc, int N) {
        std::vector<float> exp((size_t)M * N, 0.f);
        for (int m = 0; m < M; m++) {
            for (int n = 0; n < N; n++) {
                double s = 0;
                for (int gi = 0; gi < ng; gi++) {
                    int32_t qd = 0;
                    for (int i = 0; i < 32; i++) {
                        qd += (int32_t)w[(size_t)n * K + (size_t)gi * 32 + i] * aa[m].xq[(size_t)gi * 32 + i];
                    }
                    s += (double)ggml_half_to_float(asa[(size_t)m * ng + gi]) *
                         ggml_half_to_float(wsc[(size_t)gi * N + n]) * qd;
                }
                exp[(size_t)m * N + n] = (float)s;
            }
        }
        return exp;
    };

    for (int ni = 0; ni < 2; ni++) {
        const int N = (ni == 0) ? 19 : 20;
        float * d_out = dev<float>(q, (size_t)M * N);

        // FMT 0: Q4_K packed onto the native u4 grid.
        {
            auto blocks = make_q4k(N, K);
            w4t w;
            if (!w4_pack(12, blocks.data(), K, N, w)) fail("w4_pack(odd)", "false");
            uint8_t * d_v = dev<uint8_t>(q, w.vals.size());
            uint16_t * d_sc = dev<uint16_t>(q, w.scale.size()), * d_of = dev<uint16_t>(q, w.off.size());
            up(q, d_v, w.vals); up(q, d_sc, w.scale); up(q, d_of, w.off);
            const bool ok = nat_gemm_launch(q, 0, d_v, nullptr, nullptr, d_sc, d_of, nullptr, nullptr, d_axe, d_axo,
                                            nullptr, d_asa, d_xs, d_out, N, nullptr, 1.f, M, K, N);
            char name[40];
            std::snprintf(name, sizeof(name), "nat_odd_n fmt0 N=%d", N);
            if (!ok) {
                fail(name, "declined");
            } else {
                std::vector<float> got((size_t)M * N);
                q.memcpy(got.data(), d_out, got.size() * sizeof(float)).wait();
                std::vector<float> wrow((size_t)N * K);
                dequantize_row(12, blocks.data(), wrow.data(), K * N);
                check_f32(name, got, ref_dot(wrow, N), 2e-3, 1e-3);
                if (ni == 1) {
                    const uint64_t h = f32_hash(got);
                    std::printf("nat_odd_n fmt0 N=20 hash=%016llx (expect %016llx)\n", (unsigned long long)h,
                                (unsigned long long)even_hash_fmt0);
                    if (h != even_hash_fmt0) fail("nat_odd_n fmt0 N=20 hash", "changed");
                }
            }
            free(d_v, q); free(d_sc, q); free(d_of, q);
        }

        // FMT 3: per-32 grouped int8 store.
        {
            std::vector<int8_t> wi((size_t)N * K);
            std::vector<uint16_t> wsc((size_t)ng * N);
            for (size_t i = 0; i < wi.size(); i++) wi[i] = (int8_t)((int)(i * 17) % 255 - 127);
            for (int gi = 0; gi < ng; gi++) {
                for (int n = 0; n < N; n++) wsc[(size_t)gi * N + n] = ggml_float_to_half(0.003f * (float)((gi + n) % 7 + 1));
            }
            int8_t * d_w = dev<int8_t>(q, wi.size());
            uint16_t * d_wsc = dev<uint16_t>(q, wsc.size());
            up(q, d_w, wi); up(q, d_wsc, wsc);
            const bool ok = nat_gemm_launch(q, 3, nullptr, nullptr, d_w, d_wsc, nullptr, nullptr, nullptr, nullptr,
                                            nullptr, d_axg, d_asa, d_xs, d_out, N, nullptr, 1.f, M, K, N);
            char name[40];
            std::snprintf(name, sizeof(name), "nat_odd_n fmt3 N=%d", N);
            if (!ok) {
                fail(name, "declined");
            } else {
                std::vector<float> got((size_t)M * N);
                q.memcpy(got.data(), d_out, got.size() * sizeof(float)).wait();
                check_f32(name, got, ref_i8(wi, wsc, N), 2e-3, 1e-3);
                if (ni == 1) {
                    const uint64_t h = f32_hash(got);
                    std::printf("nat_odd_n fmt3 N=20 hash=%016llx (expect %016llx)\n", (unsigned long long)h,
                                (unsigned long long)even_hash_fmt3);
                    if (h != even_hash_fmt3) fail("nat_odd_n fmt3 N=20 hash", "changed");
                }
            }
            free(d_w, q); free(d_wsc, q);
        }
        free(d_out, q);
    }
    free(d_axe, q); free(d_axo, q); free(d_axg, q); free(d_asa, q); free(d_xs, q);
}

// PF_DNNL_EXPAND_CACHE: build two dnnl_gemm instances over identical synthetic
// k5/cb4 tensors - knob off (shared scratch, expansion on every call) and knob
// on (one expansion per entry at load) - and require identical GEMM output and
// a byte-identical expanded int8 plane.  K is a non-power-of-two group tail,
// N a partial tile, and one activation row is all zero.
static void test_expand_cache(queue & q) {
    const int M = 16, inactive = 7;
    struct env_restore {
        const char * prev;
        std::string saved;
        env_restore() : prev(std::getenv("PF_DNNL_EXPAND_CACHE")), saved(prev ? prev : "") {}
        ~env_restore() {
            if (prev) {
                setenv("PF_DNNL_EXPAND_CACHE", saved.c_str(), 1);
            } else {
                unsetenv("PF_DNNL_EXPAND_CACHE");
            }
        }
    } guard;
    auto make_x = [&](int K) {
        std::vector<float> x((size_t)M * K);
        for (int m = 0; m < M; m++) {
            for (int k = 0; k < K; k++) {
                x[(size_t)m * K + k] = (m == inactive) ? 0.f : rnd(m * K + k + 4242);
            }
        }
        return x;
    };
    auto inactive_zero = [&](const std::vector<float> & out, int N) {
        for (int n = 0; n < N; n++) {
            if (out[(size_t)inactive * N + n] != 0.f) {
                return false;
            }
        }
        return true;
    };

    // ---- Q5_K (FMT 1): K = 5*256 is a tail tile, N = 5 a partial tile -------
    {
        const int K = 1280, N = 5;
        std::vector<block_q5_K> src((size_t)N * (K / QK_K));
        for (size_t j = 0; j < src.size(); j++) {
            src[j].d = ggml_float_to_half(0.003f * (float)((j % 5) + 1));
            src[j].dmin = ggml_float_to_half(0.001f * (float)((j % 3) + 1));
            for (int i = 0; i < K_SCALE_SIZE; i++) src[j].scales[i] = (uint8_t)(0x12 + 5 * i + j);
            for (int i = 0; i < QK_K / 8; i++) src[j].qh[i] = (uint8_t)((j * 17 + i * 31) & 0xFF);
            for (int i = 0; i < QK_K / 2; i++) src[j].qs[i] = (uint8_t)((j * 23 + i * 9) & 0xFF);
        }
        k5t w;
        if (!k5_pack(13, src.data(), K, N, w)) {
            return fail("expand_cache k5", "k5_pack false");
        }
        const std::vector<float> x = make_x(K);
        const void * key = src.data();
        std::vector<float> out_off, out_on;
        std::vector<int8_t> plane;
        size_t bytes_off = 0, bytes_on = 0;
        bool ok_off = false, ok_on = false, cached_off = true, cached_on = false;
        setenv("PF_DNNL_EXPAND_CACHE", "0", 1);
        {
            dnnl_gemm G(q);
            ok_off = G.add_weight_k5(key, src.data(), 13, K, N);
            float * dx = dev<float>(q, x.size()), * dout = dev<float>(q, (size_t)M * N);
            up(q, dx, x);
            act_view av = G.quantize(dx, nullptr, K, 0, M, K, false);
            if (ok_off && av.valid()) ok_off = G.gemm(av, key, nullptr, 1.f, M, K, dout, N);
            out_off.resize((size_t)M * N);
            q.memcpy(out_off.data(), dout, out_off.size() * sizeof(float)).wait();
            bytes_off = G.weight_bytes();
            cached_off = G.expand_data(key) != nullptr;
            free(dx, q); free(dout, q);
        }
        setenv("PF_DNNL_EXPAND_CACHE", "1", 1);
        {
            dnnl_gemm G(q);
            ok_on = G.add_weight_k5(key, src.data(), 13, K, N);
            float * dx = dev<float>(q, x.size()), * dout = dev<float>(q, (size_t)M * N);
            up(q, dx, x);
            act_view av = G.quantize(dx, nullptr, K, 0, M, K, false);
            if (ok_on && av.valid()) ok_on = G.gemm(av, key, nullptr, 1.f, M, K, dout, N);
            out_on.resize((size_t)M * N);
            q.memcpy(out_on.data(), dout, out_on.size() * sizeof(float)).wait();
            bytes_on = G.weight_bytes();
            const int8_t * dp = G.expand_data(key);
            cached_on = dp != nullptr;
            if (dp) {
                plane.resize((size_t)N * K);
                q.memcpy(plane.data(), dp, plane.size()).wait();
            }
            free(dx, q); free(dout, q);
        }
        if (!ok_off) fail("expand_cache k5 off", "gemm declined");
        if (!ok_on) fail("expand_cache k5 on", "gemm declined");
        if (cached_off || !cached_on) fail("expand_cache k5 knob", "wrong plane presence");
        if (bytes_on != bytes_off + (size_t)K * N) {
            fail("expand_cache k5 bytes", "VRAM accounting");
            std::printf("  k5 bytes off=%zu on=%zu delta=%zu want=%zu\n", bytes_off, bytes_on, bytes_on - bytes_off,
                        (size_t)K * N);
        } else {
            std::printf("%-32s OK (delta=%zu bytes)\n", "expand_cache k5 bytes", bytes_on - bytes_off);
        }
        check_f32("expand_cache k5 gemm", out_on, out_off, 1e-5, 1e-3);
        if (!inactive_zero(out_off, N) || !inactive_zero(out_on, N)) {
            fail("expand_cache k5 inactive row", "nonzero");
        } else {
            std::printf("%-32s OK\n", "expand_cache k5 inactive row");
        }
        std::vector<uint32_t> bl(16);
        for (int i = 0; i < 16; i++) {
            bl[i] = (uint32_t)(i & 1) | ((uint32_t)((i >> 1) & 1) << 8) | ((uint32_t)((i >> 2) & 1) << 16)
                    | ((uint32_t)((i >> 3) & 1) << 24);
        }
        uint8_t * dv = dev<uint8_t>(q, w.vals.size()), * dh = dev<uint8_t>(q, w.hi.size());
        uint32_t * dbl = dev<uint32_t>(q, bl.size());
        int8_t * dexp = dev<int8_t>(q, (size_t)N * K);
        up(q, dv, w.vals); up(q, dh, w.hi); up(q, dbl, bl);
        k5_expand_launch(q, dv, dh, dbl, dexp, K, N);
        std::vector<int8_t> expect((size_t)N * K);
        q.memcpy(expect.data(), dexp, expect.size()).wait();
        check_i8("expand_cache k5 plane", plane, expect);
        free(dv, q); free(dh, q); free(dbl, q); free(dexp, q);
    }

    // ---- IQ4_NL (FMT 2): K = 9*32 is a short tail, N = 5 a partial tile -----
    {
        const int K = 288, N = 5, ng = K / 32;
        std::vector<block_iq4_nl> src((size_t)N * ng);
        for (size_t j = 0; j < src.size(); j++) {
            src[j].d = ggml_float_to_half(0.003f * (float)((j % 5) + 1));
            for (int i = 0; i < 16; i++) src[j].qs[i] = (uint8_t)((j * 29 + i * 7) & 0xFF);
        }
        cb4t w;
        if (!cb4_pack(20, src.data(), K, N, w)) {
            return fail("expand_cache cb4", "cb4_pack false");
        }
        const std::vector<float> x = make_x(K);
        const void * key = src.data();
        std::vector<float> out_off, out_on;
        std::vector<int8_t> plane;
        size_t bytes_off = 0, bytes_on = 0;
        bool ok_off = false, ok_on = false, cached_off = true, cached_on = false;
        setenv("PF_DNNL_EXPAND_CACHE", "0", 1);
        {
            dnnl_gemm G(q);
            ok_off = G.add_weight_cb4(key, src.data(), 20, K, N);
            float * dx = dev<float>(q, x.size()), * dout = dev<float>(q, (size_t)M * N);
            up(q, dx, x);
            act_view av = G.quantize(dx, nullptr, K, 0, M, K, false);
            if (ok_off && av.valid()) ok_off = G.gemm(av, key, nullptr, 1.f, M, K, dout, N);
            out_off.resize((size_t)M * N);
            q.memcpy(out_off.data(), dout, out_off.size() * sizeof(float)).wait();
            bytes_off = G.weight_bytes();
            cached_off = G.expand_data(key) != nullptr;
            free(dx, q); free(dout, q);
        }
        setenv("PF_DNNL_EXPAND_CACHE", "1", 1);
        {
            dnnl_gemm G(q);
            ok_on = G.add_weight_cb4(key, src.data(), 20, K, N);
            float * dx = dev<float>(q, x.size()), * dout = dev<float>(q, (size_t)M * N);
            up(q, dx, x);
            act_view av = G.quantize(dx, nullptr, K, 0, M, K, false);
            if (ok_on && av.valid()) ok_on = G.gemm(av, key, nullptr, 1.f, M, K, dout, N);
            out_on.resize((size_t)M * N);
            q.memcpy(out_on.data(), dout, out_on.size() * sizeof(float)).wait();
            bytes_on = G.weight_bytes();
            const int8_t * dp = G.expand_data(key);
            cached_on = dp != nullptr;
            if (dp) {
                plane.resize((size_t)N * K);
                q.memcpy(plane.data(), dp, plane.size()).wait();
            }
            free(dx, q); free(dout, q);
        }
        if (!ok_off) fail("expand_cache cb4 off", "gemm declined");
        if (!ok_on) fail("expand_cache cb4 on", "gemm declined");
        if (cached_off || !cached_on) fail("expand_cache cb4 knob", "wrong plane presence");
        if (bytes_on != bytes_off + (size_t)K * N) {
            fail("expand_cache cb4 bytes", "VRAM accounting");
            std::printf("  cb4 bytes off=%zu on=%zu delta=%zu want=%zu\n", bytes_off, bytes_on, bytes_on - bytes_off,
                        (size_t)K * N);
        } else {
            std::printf("%-32s OK (delta=%zu bytes)\n", "expand_cache cb4 bytes", bytes_on - bytes_off);
        }
        check_f32("expand_cache cb4 gemm", out_on, out_off, 1e-5, 1e-3);
        if (!inactive_zero(out_off, N) || !inactive_zero(out_on, N)) {
            fail("expand_cache cb4 inactive row", "nonzero");
        } else {
            std::printf("%-32s OK\n", "expand_cache cb4 inactive row");
        }
        std::vector<uint16_t> lut16(256);
        for (int b = 0; b < 256; b++) {
            lut16[b] = (uint16_t)((uint8_t)kvalues_iq4nl[b & 0xF] | ((uint16_t)(uint8_t)kvalues_iq4nl[b >> 4] << 8));
        }
        uint8_t * didx = dev<uint8_t>(q, w.idx.size());
        uint16_t * dlut = dev<uint16_t>(q, lut16.size());
        int8_t * dexp = dev<int8_t>(q, (size_t)N * K);
        up(q, didx, w.idx); up(q, dlut, lut16);
        cb4_expand_launch(q, didx, dlut, dexp, K, N);
        std::vector<int8_t> expect((size_t)N * K);
        q.memcpy(expect.data(), dexp, expect.size()).wait();
        check_i8("expand_cache cb4 plane", plane, expect);
        free(didx, q); free(dlut, q); free(dexp, q);
    }
}


// qwen4exp token-mixer fusion: q4_gdn_norm_quant_gemv_launch must be
// bit-identical to the two-launch path it replaces (gated_norm +
// i8_grp_quant_gemv).  The reference path runs the production two-launch pair
// on the device, so any arithmetic-order drift fails here.
static void test_q4_mixer_gdn(queue & q) {
    struct shape {
        int n_heads, head_dim, N;
        bool sigmoid_gate;
    };
    const shape cases[3] = {{8, 128, 33, true}, {3, 64, 5, true}, {8, 128, 17, false}};
    const float eps = 1e-5f;
    for (const shape & c : cases) {
        const int K = c.n_heads * c.head_dim;
        const int ng = K / 32;
        std::vector<int8_t> w((size_t)c.N * K);
        for (size_t i = 0; i < w.size(); i++) {
            w[i] = (int8_t)((int)((i * 37 + (i >> 3) * 11 + 13) % 255) - 127);
        }
        std::vector<uint16_t> wsc((size_t)ng * c.N);
        for (int g = 0; g < ng; g++) {
            for (int n = 0; n < c.N; n++) {
                wsc[(size_t)g * c.N + n] = ggml_float_to_half(0.002f * (float)((g + n) % 5 + 1));
            }
        }
        std::vector<float> attn((size_t)K), z((size_t)K), norm((size_t)c.head_dim);
        for (int i = 0; i < K; i++) {
            attn[i] = rnd(i + 3100);
            z[i] = rnd(i + 4200);
        }
        // include an all-zero head so the eps-only RMS scale is exercised
        if (c.n_heads > 0) {
            for (int d = 0; d < c.head_dim; d++) attn[(size_t)d] = 0.f;
        }
        for (int d = 0; d < c.head_dim; d++) norm[d] = 0.5f + 0.1f * (float)(d % 7);

        int8_t * d_w = dev<int8_t>(q, w.size());
        uint16_t * d_wsc = dev<uint16_t>(q, wsc.size());
        float * d_attn = dev<float>(q, attn.size());
        float * d_z = dev<float>(q, z.size());
        float * d_norm = dev<float>(q, norm.size());
        float * d_merged = dev<float>(q, (size_t)K);
        float * d_ref = dev<float>(q, (size_t)c.N);
        float * d_got = dev<float>(q, (size_t)c.N);
        step_info * d_info = dev<step_info>(q, 1);
        step_info info{};
        info.n_rows = 1;
        info.n_real = 1;
        info.tpb = 1;
        info.active[0] = 1;
        info.slot[0] = 0;
        info.pos[0] = 0;
        up(q, d_w, w);
        up(q, d_wsc, wsc);
        up(q, d_attn, attn);
        up(q, d_z, z);
        up(q, d_norm, norm);
        up(q, d_info, {info});

        gated_norm_launch(q, d_attn, d_z, d_norm, d_merged, d_info, c.n_heads, c.head_dim, eps, 1, 1, 0,
                          c.sigmoid_gate);
        i8_grp_seg rs{d_w, d_wsc, c.N, d_ref, c.N, 1.0f, nullptr};
        i8_grp_quant_gemv_launch(q, &rs, 1, c.N, d_merged, nullptr, K);
        i8_grp_seg gs{d_w, d_wsc, c.N, d_got, c.N, 1.0f, nullptr};
        const bool launched = q4_gdn_norm_quant_gemv_launch(q, gs, d_attn, d_z, d_norm, c.n_heads, c.head_dim, eps,
                                                           c.sigmoid_gate, K);
        std::vector<float> ref((size_t)c.N), got((size_t)c.N);
        q.memcpy(ref.data(), d_ref, ref.size() * 4).wait();
        q.memcpy(got.data(), d_got, got.size() * 4).wait();
        double maxd = 0.0;
        size_t nbad = 0;
        for (int n = 0; n < c.N; n++) {
            if (got[(size_t)n] != ref[(size_t)n]) {
                nbad++;
            }
            maxd = std::max(maxd, (double)std::fabs(got[(size_t)n] - ref[(size_t)n]));
        }
        char name[64];
        std::snprintf(name, sizeof(name), "q4_gdn_mixer h%d d%d N%d", c.n_heads, c.head_dim, c.N);
        if (!launched || nbad != 0) {
            std::printf("%-32s FAIL (launched=%d bad=%zu max|diff|=%.3e)\n", name, (int)launched, nbad, maxd);
            g_fail++;
        } else {
            std::printf("%-32s n=%-4d max|diff|=%.3e OK\n", name, c.N, maxd);
        }
        free(d_w, q);
        free(d_wsc, q);
        free(d_attn, q);
        free(d_z, q);
        free(d_norm, q);
        free(d_merged, q);
        free(d_ref, q);
        free(d_got, q);
        free(d_info, q);
    }
    // Out-of-scope geometry declines without launching.
    {
        i8_grp_seg s{reinterpret_cast<const int8_t *>(1), reinterpret_cast<const uint16_t *>(1), 1,
                     reinterpret_cast<float *>(1), 1, 1.f, nullptr};
        const bool ok = q4_gdn_norm_quant_gemv_launch(
                q, s, reinterpret_cast<const float *>(1), reinterpret_cast<const float *>(1),
                reinterpret_cast<const float *>(1), 1, 48, eps, true, 48);
        if (ok) {
            fail("q4_gdn_mixer bad head_dim", "accepted");
        } else {
            std::printf("%-32s OK (declined)\n", "q4_gdn_mixer bad head_dim");
        }
    }
}

// Split-geometry quantized GEMV paths (W2 ng=64, W4 ng=256, DN ng=16):
// bit-exact against the baseline geometry toggled through the launcher's env
// switches, including segment crossings and partial row tiles.
static void test_i8grp_split(queue & q) {
    auto run_case = [&](const char * label, int K, const std::vector<int> & rows, bool post, float psc,
                        const char * toggle, const char * disp_label, bool with_up) {
        const int ns = (int)rows.size(), ng = K / 32;
        int total = 0;
        for (int r : rows) total += r;
        std::vector<float> x((size_t)K);
        for (int i = 0; i < K; i++) x[i] = rnd(i + 4400);
        float * d_x = dev<float>(q, x.size());
        up(q, d_x, x);
        std::vector<float> upv((size_t)K);
        if (with_up) {
            for (int i = 0; i < K; i++) upv[(size_t)i] = rnd(i + 9900);
        }
        float * d_up = with_up ? dev<float>(q, upv.size()) : nullptr;
        if (d_up) up(q, d_up, upv);
        std::vector<std::vector<int8_t>> ws(ns);
        std::vector<std::vector<uint16_t>> wscs(ns);
        std::vector<std::vector<float>> bases(ns), gots(ns);
        std::vector<int8_t *> dw(ns);
        std::vector<uint16_t *> dwsc(ns);
        std::vector<float *> dout(ns);
        i8_grp_seg segs[4];
        for (int i = 0; i < ns; i++) {
            const int N = rows[i];
            ws[i].resize((size_t)N * K);
            wscs[i].resize((size_t)ng * N);
            for (size_t j = 0; j < ws[i].size(); j++) ws[i][j] = (int8_t)((int)((j * 37 + i * 11) % 255) - 127);
            for (int g = 0; g < ng; g++)
                for (int n = 0; n < N; n++)
                    wscs[i][(size_t)g * N + n] = ggml_float_to_half(0.0015f + 0.0002f * (float)((g + n + i) % 7));
            dw[i] = dev<int8_t>(q, ws[i].size());
            dwsc[i] = dev<uint16_t>(q, wscs[i].size());
            up(q, dw[i], ws[i]);
            up(q, dwsc[i], wscs[i]);
            dout[i] = dev<float>(q, (size_t)N);
            segs[i] = {dw[i], dwsc[i], N, dout[i], N, 1.0f, nullptr};
        }
        setenv(toggle, "0", 1);
        i8_grp_quant_gemv_launch(q, segs, ns, total, d_x, d_up, K, post ? psc : 0.f);
        q.wait();
        for (int i = 0; i < ns; i++) {
            bases[i].resize((size_t)rows[i]);
            q.memcpy(bases[i].data(), dout[i], (size_t)rows[i] * 4).wait();
        }
        setenv(toggle, "1", 1);
        i8_grp_quant_gemv_launch(q, segs, ns, total, d_x, d_up, K, post ? psc : 0.f);
        q.wait();
        size_t bad = 0;
        double maxd = 0;
        for (int i = 0; i < ns; i++) {
            gots[i].resize((size_t)rows[i]);
            q.memcpy(gots[i].data(), dout[i], (size_t)rows[i] * 4).wait();
            for (int n = 0; n < rows[i]; n++) {
                if (std::memcmp(&gots[i][(size_t)n], &bases[i][(size_t)n], 4) != 0) bad++;
                maxd = std::max(maxd, (double)std::fabs(gots[i][(size_t)n] - bases[i][(size_t)n]));
            }
        }
        std::printf("%-32s n=%-5d bad=%zu max|diff|=%.3e %s\n", label, total, bad, maxd, bad == 0 ? "OK" : "FAIL");
        if (bad != 0) g_fail++;
        for (int i = 0; i < ns; i++) {
            free(dw[i], q);
            free(dwsc[i], q);
            free(dout[i], q);
        }
        free(d_x, q);
        if (d_up) free(d_up, q);
        setenv(toggle, "1", 1);
    };
    run_case("i8_grp_split w2 tail2seg", 2048, {280, 19}, false, 0.f, "PF_Q4_I8Q_W2", "", false);
    run_case("i8_grp_split w2 post", 2048, {280, 19}, true, 0.25f, "PF_Q4_I8Q_W2", "", false);
    run_case("i8_grp_split w2 512+512", 2048, {512, 512}, false, 0.f, "PF_Q4_I8Q_W2", "", false);
    run_case("i8_grp_split w2 512+512 up", 2048, {512, 512}, false, 0.f, "PF_Q4_I8Q_W2", "", true);
    run_case("i8_grp_split dn tail", 512, {37}, false, 0.f, "PF_Q4_I8Q_DN", "", false);
    run_case("i8_grp_split dn 2seg", 512, {20, 17}, false, 0.f, "PF_Q4_I8Q_DN", "", false);
    run_case("i8_grp_split dn 2048", 512, {2048}, false, 0.f, "PF_Q4_I8Q_DN", "", false);
    run_case("i8_grp_split dn 2048 up", 512, {2048}, false, 0.f, "PF_Q4_I8Q_DN", "", true);
    run_case("i8_grp_split w4 tail", 8192, {25}, true, 0.25f, "PF_Q4_I8Q_W4", "", false);
    run_case("i8_grp_split w4 tail no silu", 8192, {25}, false, 0.f, "PF_Q4_I8Q_W4", "", false);
    run_case("i8_grp_split w4 256", 8192, {256}, true, 0.25f, "PF_Q4_I8Q_W4", "", false);
    unsetenv("PF_Q4_I8Q_W2");
    unsetenv("PF_Q4_I8Q_W4");
    unsetenv("PF_Q4_I8Q_DN");
}

int main() {
    try {
        queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
        std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        test_w4(q);
        test_nat_wide(q);
        test_nat_big_all(q);
        test_nat_odd_n(q);
        test_k5_expand(q);
        test_w2(q);
        test_cb4(q);
        test_i8grp(q);
        test_i8grp_split(q);
        test_expand_cache(q);
        test_q4_mixer_gdn(q);
    } catch (const sycl::exception & e) {
        std::printf("SYCL exception: %s\n", e.what());
        return 1;
    }
    if (g_fail) {
        std::printf("test_kernel_units_native: FAILURES: %d\n", g_fail);
        return 1;
    }
    std::printf("test_kernel_units_native: all units OK\n");
    return 0;
}
