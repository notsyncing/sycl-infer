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
#include "kv_type.h"
#include "quant.h"
#include "w4.h"

using namespace si;
using namespace sycl;

// Project env overrides are cached process-wide for the A/B benchmarks; the
// kernel tests compare off/on arms in one process, so enable the test-only
// reload before main (the device registry reads this gate once).
namespace {
struct TestEnvReloadInit {
    TestEnvReloadInit() { setenv("PF_TEST_ENV_RELOAD", "1", 1); }
};
TestEnvReloadInit g_test_env_reload_init;
} // namespace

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
template <typename T> static void dn(queue & q, std::vector<T> & h, const T * d) {
    q.memcpy(h.data(), d, h.size() * sizeof(T)).wait();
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

    // Row slice of a wider scale plane (wsc_stride = 2N): the first N rows of a
    // full store borrowed through the full store's g-major scale stride (the
    // split LM head's lower half).
    {
        const int Nfull = 2 * N;
        std::vector<int8_t> wfull((size_t)Nfull * K, 0);
        std::vector<uint16_t> wscfull((size_t)ng * Nfull);
        std::memcpy(wfull.data(), w.data(), w.size());
        for (size_t i = 0; i < wscfull.size(); i++) wscfull[i] = ggml_float_to_half(3.0f);
        for (int g = 0; g < ng; g++) {
            for (int n = 0; n < N; n++) wscfull[(size_t)g * Nfull + n] = wsc[(size_t)g * N + n];
        }
        int8_t * d_wfull = dev<int8_t>(q, wfull.size());
        uint16_t * d_wscfull = dev<uint16_t>(q, wscfull.size());
        up(q, d_wfull, wfull); up(q, d_wscfull, wscfull);
        i8_grp_seg sslice = {d_wfull, d_wscfull, N, d_out2, N, 1.f, nullptr, Nfull};
        std::vector<float> zero2((size_t)M * N, 0.f);
        q.memcpy(d_out2, zero2.data(), zero2.size() * 4).wait();
        i8_grp_gemv_rows_multi_launch(q, &sslice, 1, N, d_xq2, d_asa2, d_xs2, M, K);
        std::vector<float> gots((size_t)M * N);
        q.memcpy(gots.data(), d_out2, gots.size() * 4).wait();
        check_f32("i8_grp_gemv_rows_multi wsc_stride", gots, expr, 1e-5, 1e-3);
        free(d_wfull, q); free(d_wscfull, q);
    }

    // multi: three segments with the first wider than the second (the q/k/v
    // shape): seg0 = N rows, seg1/seg2 = 8 rows each with a row-sliced scale
    // stride.  This is the NS=3 case where a scan that re-tests segment t
    // instead of the current segment maps q rows into segment 2.
    {
        const int ns = 2;
        float * d_o0 = dev<float>(q, (size_t)M * N);
        float * d_o1 = dev<float>(q, (size_t)M * ns);
        float * d_o2 = dev<float>(q, (size_t)M * ns);
        std::vector<float> z0((size_t)M * N, 0.f), z1((size_t)M * ns, 0.f);
        q.memcpy(d_o0, z0.data(), z0.size() * 4).wait();
        q.memcpy(d_o1, z1.data(), z1.size() * 4).wait();
        q.memcpy(d_o2, z1.data(), z1.size() * 4).wait();
        i8_grp_seg s3[3] = {{d_w, d_wsc, N, d_o0, N, 1.f, nullptr, N},
                            {d_w, d_wsc, ns, d_o1, ns, 1.f, nullptr, N},
                            {d_w + (size_t)ns * K, d_wsc + ns, ns, d_o2, ns, 1.f, nullptr, N}};
        i8_grp_gemv_rows_multi_launch(q, s3, 3, N + 2 * ns, d_xq2, d_asa2, d_xs2, M, K);
        std::vector<float> g0((size_t)M * N), g1((size_t)M * ns), g2((size_t)M * ns);
        q.memcpy(g0.data(), d_o0, g0.size() * 4).wait();
        q.memcpy(g1.data(), d_o1, g1.size() * 4).wait();
        q.memcpy(g2.data(), d_o2, g2.size() * 4).wait();
        check_f32("i8_grp_gemv_rows_multi NS=3 seg0", g0, expr, 1e-5, 1e-3);
        std::vector<float> e1((size_t)M * ns), e2((size_t)M * ns);
        for (int m = 0; m < M; m++) {
            for (int n = 0; n < ns; n++) {
                e1[(size_t)m * ns + n] = expr[(size_t)m * N + n];
                e2[(size_t)m * ns + n] = expr[(size_t)m * N + ns + n];
            }
        }
        check_f32("i8_grp_gemv_rows_multi NS=3 seg1", g1, e1, 1e-5, 1e-3);
        check_f32("i8_grp_gemv_rows_multi NS=3 seg2", g2, e2, 1e-5, 1e-3);
        free(d_o0, q); free(d_o1, q); free(d_o2, q);
    }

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
    // Fast form (signed dp4a, direct scale-plane reads, RB=32 on 1024-thread
    // work-groups) must be bit-identical to the original across segment counts,
    // residual, and each combination of up-silu and post-silu scale.
    {
        float * d_up = dev<float>(q, x.size());
        up(q, d_up, x);
        std::vector<float> resv(N);
        for (int n = 0; n < N; n++) resv[n] = rnd(n + 5150);
        float * d_res = dev<float>(q, N);
        up(q, d_res, resv);
        float * d_o0[4] = {}, *d_o1[4] = {};
        for (int i = 0; i < 4; i++) {
            d_o0[i] = dev<float>(q, N);
            d_o1[i] = dev<float>(q, N);
        }
        const float al[4] = {1.0f, 0.5f, 1.25f, 0.75f};
        for (int ns : {1, 2, 3, 4}) {
            i8_grp_seg a[4] = {}, b[4] = {};
            for (int i = 0; i < ns; i++) {
                const float * res = (ns >= 2 && i == 1) ? d_res : nullptr;
                a[i] = {d_w, d_wsc, N, d_o0[i], N, al[i], res};
                b[i] = {d_w, d_wsc, N, d_o1[i], N, al[i], res};
            }
            const int tot = N * ns;
            for (int mode = 0; mode < 4; mode++) {
                const bool use_up = (mode & 1) != 0;
                const bool use_post = (mode & 2) != 0;
                const float post = use_post ? 0.37f : 0.f;
                const float * upp = use_up ? d_up : nullptr;
                        setenv("PF_Q4_I8Q_FAST", "0", 1);
                i8_grp_quant_gemv_launch(q, a, ns, tot, d_xf, upp, K, post);
                unsetenv("PF_Q4_I8Q_FAST");
                        i8_grp_quant_gemv_fast_launch(q, b, ns, tot, d_xf, upp, K, post);
                std::vector<float> ga(tot), gb(tot);
                for (int i = 0; i < ns; i++) {
                    q.memcpy(ga.data() + (size_t)i * N, d_o0[i], (size_t)N * 4).wait();
                    q.memcpy(gb.data() + (size_t)i * N, d_o1[i], (size_t)N * 4).wait();
                }
                size_t bad = 0;
                for (int i = 0; i < tot; i++) {
                    if (std::memcmp(&ga[(size_t)i], &gb[(size_t)i], 4) != 0) bad++;
                }
                char nm[64];
                std::snprintf(nm, sizeof(nm), "i8_grp_quant_gemv_fast ns%d u%d p%d", ns, (int)use_up,
                              (int)use_post);
                if (bad != 0) fail(nm, "not bit-identical");
                else std::printf("%-32s n=%-4d bit-identical OK\n", nm, tot);
            }
        }
        free(d_up, q); free(d_res, q);
        for (int i = 0; i < 4; i++) { free(d_o0[i], q); free(d_o1[i], q); }
    }
    // Signed warp-split HC-down shape (K=8192, N=256, one segment): the
    // profile default selects the signed-dp4a vsplit kernel, which must be
    // bit-identical to the signed fast reference for both post-silu modes.
    {
        const int K2 = 8192, N2 = 256;
        std::vector<int8_t> w2((size_t)N2 * K2);
        std::vector<uint16_t> sc2((size_t)(K2 / 32) * N2);
        std::vector<float> x2(K2);
        for (size_t i = 0; i < w2.size(); i++) w2[i] = (int8_t)((int)((i * 37 + 11) % 251) - 125);
        for (size_t i = 0; i < sc2.size(); i++) sc2[i] = (uint16_t)(0x3800 + (i * 17) % 0x300);
        for (int i = 0; i < K2; i++) x2[i] = rnd(i + 9100);
        int8_t * dw2 = dev<int8_t>(q, w2.size());
        uint16_t * dsc2 = dev<uint16_t>(q, sc2.size());
        float * dx2 = dev<float>(q, K2);
        float * do0 = dev<float>(q, N2), *do1 = dev<float>(q, N2);
        up(q, dw2, w2); up(q, dsc2, sc2); up(q, dx2, x2);
        for (float post : {0.f, 0.25f}) {
            i8_grp_seg s0{dw2, dsc2, N2, do0, N2, 1.f, nullptr};
            i8_grp_seg s1{dw2, dsc2, N2, do1, N2, 1.f, nullptr};
            i8_grp_quant_gemv_launch(q, &s0, 1, N2, dx2, nullptr, K2, post);
            i8_grp_quant_gemv_fast_launch(q, &s1, 1, N2, dx2, nullptr, K2, post);
            std::vector<float> g0(N2), g1(N2);
            dn(q, g0, do0); dn(q, g1, do1);
            size_t bad = 0;
            for (int n = 0; n < N2; n++)
                if (std::memcmp(&g0[n], &g1[n], 4) != 0) bad++;
            if (bad != 0) fail("i8_grp_quant_gemv_signed_hcdn", "not bit-identical to fast");
            else std::printf("%-32s n=%-4d post=%.2f bit-identical OK\n", "i8_grp_quant_gemv_signed_hcdn", N2, post);
        }
        free(dw2, q); free(dsc2, q); free(dx2, q); free(do0, q); free(do1, q);
    }
    // Persistent-grid fast path: total_rows=4128 => 129 RB=32 tiles > 128
    // work-group slots, so the default profile takes the persistent form.  It
    // must be bit-identical to the original grid (PF_Q4_GEMV_PERSIST=0) and to
    // the generic non-fast kernel, with and without up-silu/post-silu.
    {
        const int Kp = 256, Np = 4128;
        std::vector<int8_t> wp((size_t)Np * Kp);
        std::vector<uint16_t> scp((size_t)(Kp / 32) * Np);
        std::vector<float> xp(Kp);
        for (size_t i = 0; i < wp.size(); i++) wp[i] = (int8_t)((int)((i * 29 + 7) % 251) - 125);
        for (size_t i = 0; i < scp.size(); i++) scp[i] = (uint16_t)(0x3800 + (i * 13) % 0x280);
        for (int i = 0; i < Kp; i++) xp[i] = rnd(i + 9600);
        int8_t * dwp = dev<int8_t>(q, wp.size());
        uint16_t * dscp = dev<uint16_t>(q, scp.size());
        float * dxp = dev<float>(q, xp.size());
        float * dup = dev<float>(q, xp.size());
        float * dref = dev<float>(q, Np), *dpers = dev<float>(q, Np), *dgrid = dev<float>(q, Np);
        up(q, dwp, wp); up(q, dscp, scp); up(q, dxp, xp); up(q, dup, xp);
        for (int mode = 0; mode < 4; mode++) {
            const bool use_up = (mode & 1) != 0;
            const bool use_post = (mode & 2) != 0;
            const float post = use_post ? 0.31f : 0.f;
            const float * upp = use_up ? dup : nullptr;
            i8_grp_seg sr{dwp, dscp, Np, dref, Np, 1.0f, nullptr};
            i8_grp_seg sp{dwp, dscp, Np, dpers, Np, 1.0f, nullptr};
            i8_grp_seg sg2{dwp, dscp, Np, dgrid, Np, 1.0f, nullptr};
            setenv("PF_Q4_I8Q_FAST", "0", 1);
            i8_grp_quant_gemv_launch(q, &sr, 1, Np, dxp, upp, Kp, post);
            unsetenv("PF_Q4_I8Q_FAST");
            setenv("PF_Q4_GEMV_PERSIST", "0", 1);
            i8_grp_quant_gemv_fast_launch(q, &sg2, 1, Np, dxp, upp, Kp, post);
            unsetenv("PF_Q4_GEMV_PERSIST");
            setenv("PF_Q4_GEMV_PERSIST", "1", 1);
            i8_grp_quant_gemv_fast_launch(q, &sp, 1, Np, dxp, upp, Kp, post);
            unsetenv("PF_Q4_GEMV_PERSIST");
            std::vector<float> hr(Np), hp(Np), hg(Np);
            dn(q, hr, dref); dn(q, hp, dpers); dn(q, hg, dgrid);
            size_t bad = 0;
            for (int n = 0; n < Np; n++) {
                if (std::memcmp(&hr[n], &hp[n], 4) != 0 || std::memcmp(&hg[n], &hp[n], 4) != 0) bad++;
            }
            char nm[64];
            std::snprintf(nm, sizeof(nm), "i8_grp_fast_persist u%d p%d", (int)use_up, (int)use_post);
            if (bad != 0) fail(nm, "not bit-identical");
            else std::printf("%-32s n=%-5d bit-identical OK\n", nm, Np);
        }
        free(dwp, q); free(dscp, q); free(dxp, q); free(dup, q); free(dref, q); free(dpers, q);
        free(dgrid, q);
    }

    // Row slice of a larger scale plane (split decode LM head): n_rows = half
    // with wsc_stride = full N must be bit-identical to the first half of the
    // full fast GEMV.
    {
        const int K3 = 512, N3 = 64, half = 32, ng3 = K3 / 32;
        std::vector<int8_t> w3((size_t)N3 * K3);
        std::vector<uint16_t> sc3((size_t)ng3 * N3);
        std::vector<float> x3(K3);
        for (size_t i = 0; i < w3.size(); i++) w3[i] = (int8_t)((int)((i * 29 + 7) % 253) - 126);
        for (int g = 0; g < ng3; g++)
            for (int n = 0; n < N3; n++) sc3[(size_t)g * N3 + n] = ggml_float_to_half(0.001f * (float)((g * 3 + n) % 7 + 1));
        for (int i = 0; i < K3; i++) x3[i] = rnd(i + 7300);
        int8_t * dw3 = dev<int8_t>(q, w3.size());
        uint16_t * dsc3 = dev<uint16_t>(q, sc3.size());
        float * dx3 = dev<float>(q, K3);
        float * df3 = dev<float>(q, N3);
        float * ds3 = dev<float>(q, half);
        up(q, dw3, w3); up(q, dsc3, sc3); up(q, dx3, x3);
        i8_grp_seg sf{dw3, dsc3, N3, df3, N3, 1.f, nullptr};
        i8_grp_seg ss{dw3, dsc3, half, ds3, half, 1.f, nullptr, N3};
        i8_grp_quant_gemv_fast_launch(q, &sf, 1, N3, dx3, nullptr, K3);
        i8_grp_quant_gemv_fast_launch(q, &ss, 1, half, dx3, nullptr, K3);
        std::vector<float> gf(N3), gs(half);
        q.memcpy(gf.data(), df3, (size_t)N3 * 4).wait();
        q.memcpy(gs.data(), ds3, (size_t)half * 4).wait();
        size_t bad = 0;
        for (int n = 0; n < half; n++) if (std::memcmp(&gf[n], &gs[n], 4) != 0) bad++;
        if (bad != 0) fail("i8_grp_quant_gemv_fast_slice", "not bit-identical to the full row");
        else std::printf("%-32s n=%-4d bit-identical OK\n", "i8_grp_quant_gemv_fast_slice", half);
        free(dw3, q); free(dsc3, q); free(dx3, q); free(df3, q); free(ds3, q);
    }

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
            const std::vector<float> g16 = dump();
            std::printf("nat_big fmt3 M=16 hash=%016llx\n", (unsigned long long)f32_hash(g16));
            // M=32 selects KT=16 in nat_gemm_big; duplicated rows must match the
            // M=16 output row for row (same lane/group mapping and accumulation
            // order, only the SLM tile size changed).
            std::vector<int8_t> axg32(axg.size() * 2);
            std::vector<uint16_t> asa32(asa.size() * 2);
            std::vector<float> xs32(xs.size() * 2);
            for (int rep = 0; rep < 2; rep++) {
                std::memcpy(axg32.data() + axg.size() * (size_t)rep, axg.data(), axg.size());
                std::memcpy(asa32.data() + asa.size() * (size_t)rep, asa.data(), asa.size() * sizeof(uint16_t));
                std::memcpy(xs32.data() + xs.size() * (size_t)rep, xs.data(), xs.size() * sizeof(float));
            }
            int8_t * d_axg32 = dev<int8_t>(q, axg32.size());
            uint16_t * d_asa32 = dev<uint16_t>(q, asa32.size());
            float * d_xs32 = dev<float>(q, xs32.size());
            float * d_out32 = dev<float>(q, (size_t)(2 * M) * N);
            up(q, d_axg32, axg32);
            up(q, d_asa32, asa32);
            up(q, d_xs32, xs32);
            const bool ok32 =
                    nat_gemm_launch(q, 3, nullptr, nullptr, d_w, d_wsc, nullptr, nullptr, nullptr, nullptr, nullptr,
                                    d_axg32, d_asa32, d_xs32, d_out32, N, nullptr, 1.f, 2 * M, K, N);
            if (!ok32) {
                fail("nat_big fmt3 M=32", "declined");
            } else {
                std::vector<float> got32((size_t)(2 * M) * N);
                dn(q, got32, d_out32);
                std::vector<float> exp32((size_t)(2 * M) * N);
                for (int rep = 0; rep < 2; rep++) {
                    std::memcpy(exp32.data() + (size_t)rep * (size_t)M * (size_t)N, g16.data(),
                                g16.size() * sizeof(float));
                }
                check_f32("nat_big fmt3 M=32", got32, exp32, 1e-5, 1e-3);
            }
            free(d_axg32, q);
            free(d_asa32, q);
            free(d_xs32, q);
            free(d_out32, q);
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
    const shape cases[4] = {{8, 128, 33, true}, {3, 64, 5, true}, {8, 128, 17, false}, {32, 128, 3, true}};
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
        // The specialised 32-head/128-dim geometry (35B) must be bit-identical
        // to the old generic dispatcher (PF_Q4_GN_SPEC=0).
        {
            float * d_ab = dev<float>(q, (size_t)c.N);
            setenv("PF_Q4_GN_SPEC", "0", 1);
            i8_grp_seg gs_ab{d_w, d_wsc, c.N, d_ab, c.N, 1.0f, nullptr};
            q4_gdn_norm_quant_gemv_launch(q, gs_ab, d_attn, d_z, d_norm, c.n_heads, c.head_dim, eps, c.sigmoid_gate, K);
            unsetenv("PF_Q4_GN_SPEC");
            std::vector<float> ab((size_t)c.N);
            q.memcpy(ab.data(), d_ab, ab.size() * 4).wait();
            for (int n = 0; n < c.N; n++) {
                if (got[(size_t)n] != ab[(size_t)n]) {
                    nbad++;
                    maxd = std::max(maxd, (double)std::fabs(got[(size_t)n] - ab[(size_t)n]));
                }
            }
            free(d_ab, q);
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
                        const char * toggle, const char * disp_label, bool with_up, int tiles, int dn_rb) {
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
        const char * tile_env = nullptr;
        if (std::strcmp(toggle, "PF_Q4_I8Q_W2") == 0) {
            tile_env = "PF_Q4_I8Q_W2_TILES";
        } else if (std::strcmp(toggle, "PF_Q4_I8Q_W4") == 0) {
            tile_env = "PF_Q4_I8Q_W4_TILES";
        } else if (std::strcmp(toggle, "PF_Q4_I8Q_DN") == 0) {
            tile_env = "PF_Q4_I8Q_DN_TILES";
        }
        // Reference arm: original non-fast generic kernel (both specialisations
        // and the signed-dp4a fast path off).  Target arm: profile fast path
        // with the warp split on and `tiles` rows per work-group.
        setenv("PF_Q4_I8Q_FAST", "0", 1);
        setenv(toggle, "0", 1);
        if (tile_env) {
            unsetenv(tile_env);
        }
        i8_grp_quant_gemv_launch(q, segs, ns, total, d_x, d_up, K, post ? psc : 0.f);
        q.wait();
        for (int i = 0; i < ns; i++) {
            bases[i].resize((size_t)rows[i]);
            q.memcpy(bases[i].data(), dout[i], (size_t)rows[i] * 4).wait();
        }
        setenv("PF_Q4_I8Q_FAST", "1", 1);
        setenv(toggle, "1", 1);
        if (tile_env) {
            char tb[16];
            std::snprintf(tb, sizeof(tb), "%d", tiles);
            setenv(tile_env, tb, 1);
        }
        if (std::strcmp(toggle, "PF_Q4_I8Q_DN") == 0) {
            char rb[16];
            std::snprintf(rb, sizeof(rb), "%d", dn_rb);
            setenv("PF_Q4_I8Q_DN_RB", rb, 1);
        }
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
        unsetenv("PF_Q4_I8Q_FAST");
        setenv(toggle, "1", 1);
        if (tile_env) {
            unsetenv(tile_env);
        }
        unsetenv("PF_Q4_I8Q_DN_RB");
    };
    run_case("i8_grp_split w2 tail2seg", 2048, {280, 19}, false, 0.f, "PF_Q4_I8Q_W2", "", false, 1, 16);
    run_case("i8_grp_split w2 post", 2048, {280, 19}, true, 0.25f, "PF_Q4_I8Q_W2", "", false, 1, 16);
    run_case("i8_grp_split w2 512+512", 2048, {512, 512}, false, 0.f, "PF_Q4_I8Q_W2", "", false, 1, 16);
    run_case("i8_grp_split w2 512+512 up", 2048, {512, 512}, false, 0.f, "PF_Q4_I8Q_W2", "", true, 1, 16);
    run_case("i8_grp_split w2 512+512 t2", 2048, {512, 512}, false, 0.f, "PF_Q4_I8Q_W2", "", true, 2, 16);
    run_case("i8_grp_split dn tail", 512, {37}, false, 0.f, "PF_Q4_I8Q_DN", "", false, 1, 16);
    run_case("i8_grp_split dn 2seg", 512, {20, 17}, false, 0.f, "PF_Q4_I8Q_DN", "", false, 1, 16);
    run_case("i8_grp_split dn 2048", 512, {2048}, false, 0.f, "PF_Q4_I8Q_DN", "", false, 1, 16);
    run_case("i8_grp_split dn 2048 up", 512, {2048}, false, 0.f, "PF_Q4_I8Q_DN", "", true, 1, 16);
    run_case("i8_grp_split dn 2048 up t4", 512, {2048}, false, 0.f, "PF_Q4_I8Q_DN", "", true, 4, 16);
    run_case("i8_grp_split dn tail t3", 512, {37}, false, 0.f, "PF_Q4_I8Q_DN", "", false, 3, 16);
    run_case("i8_grp_split w4 tail", 8192, {25}, true, 0.25f, "PF_Q4_I8Q_W4", "", false, 1, 16);
    run_case("i8_grp_split w4 tail no silu", 8192, {25}, false, 0.f, "PF_Q4_I8Q_W4", "", false, 1, 16);
    run_case("i8_grp_split w4 256", 8192, {256}, true, 0.25f, "PF_Q4_I8Q_W4", "", false, 1, 16);
    run_case("i8_grp_split w4 256 t2", 8192, {256}, true, 0.25f, "PF_Q4_I8Q_W4", "", false, 2, 16);
    run_case("i8_grp_split dn 2048 up rb32", 512, {2048}, false, 0.f, "PF_Q4_I8Q_DN", "", true, 1, 32);
    run_case("i8_grp_split dn tail rb32", 512, {37}, false, 0.f, "PF_Q4_I8Q_DN", "", false, 1, 32);
    run_case("i8_grp_split dn 2048 rb32 t2", 512, {2048}, false, 0.f, "PF_Q4_I8Q_DN", "", true, 2, 32);
    unsetenv("PF_Q4_I8Q_W2");
    unsetenv("PF_Q4_I8Q_W4");
    unsetenv("PF_Q4_I8Q_DN");
    unsetenv("PF_Q4_I8Q_FAST");
}

// Split-workgroup qk_norm_rope (PF_QK_NORM_SPLIT) must put every head's
// norm/RoPE/KV-store on the same head: exercise a compact f16 geometry with
// qgate=2 (q+gate layout) and compare q/k/V against a scalar reference.
static void test_qk_norm_split(queue & q) {
    kv_dtype_set_kv(kv_dtype_t::f16, kv_dtype_t::f16);
    const int nh = 2, nkv = 1, hd = 64, nrot = 32, maxb = 4, qgate = 2;
    const float eps = 1e-5f;
    const size_t qsz = (size_t)nh * qgate * hd, ksz = (size_t)nkv * hd;
    const size_t pool = (size_t)maxb * nkv * 32 * hd;
    std::vector<float> qb(qsz), kb(ksz), vb(ksz), qn(hd), kn(hd), rf(nrot / 2);
    for (size_t i = 0; i < qb.size(); i++) qb[i] = rnd((int)i + 7100);
    for (size_t i = 0; i < kb.size(); i++) kb[i] = rnd((int)i + 7200);
    for (size_t i = 0; i < vb.size(); i++) vb[i] = rnd((int)i + 7300);
    for (int i = 0; i < hd; i++) { qn[i] = 0.6f + 0.01f * (i % 7); kn[i] = 0.7f - 0.01f * (i % 5); }
    for (int i = 0; i < nrot / 2; i++) rf[i] = 0.5f / (float)(1 + (i % 3));
    std::vector<sycl::half> kp(pool), vp(pool);
    for (size_t i = 0; i < pool; i++) { kp[i] = sycl::half(0.f); vp[i] = sycl::half(0.f); }
    float * dq = dev<float>(q, qsz), *dk = dev<float>(q, ksz), *dv = dev<float>(q, ksz);
    float * dqn = dev<float>(q, hd), *dkn = dev<float>(q, hd), *drf = dev<float>(q, nrot / 2);
    sycl::half * dkp = dev<sycl::half>(q, pool), *dvp = dev<sycl::half>(q, pool);
    int32_t * dtab = dev<int32_t>(q, maxb);
    step_info hi{};
    hi.n_rows = 1; hi.n_real = 1; hi.tpb = 1; hi.pos[0] = 3; hi.slot[0] = 0; hi.active[0] = 1; hi.n_real_row[0] = 1;
    step_info * dinfo = dev<step_info>(q, 1);
    up(q, dq, qb); up(q, dk, kb); up(q, dv, vb); up(q, dqn, qn); up(q, dkn, kn); up(q, drf, rf);
    up(q, dkp, kp); up(q, dvp, vp); q.memcpy(dinfo, &hi, sizeof(hi)).wait();
    std::vector<int32_t> tab(maxb); for (int i = 0; i < maxb; i++) tab[i] = i;
    up(q, dtab, tab);
    qk_norm_rope_launch(q, dq, dk, dv, dqn, dkn, dkp, dvp, dtab, dinfo, nh, nkv, hd, nrot, 1e7f, drf, 1.0f, eps,
                        maxb, 1, 1, nullptr, nullptr, -1, nullptr, nullptr, nullptr, nullptr, qgate, false);
    std::vector<float> gq(qsz), gk(ksz), gv(ksz);
    std::vector<sycl::half> gkp(pool);
    dn(q, gq, dq); dn(q, gk, dk); dn(q, gv, dv); dn(q, gkp, dkp);
    std::vector<float> eq(qsz), ek(ksz), ev(ksz);
    std::vector<sycl::half> ekp(pool);
    for (int i = 0; i < nh; i++) {
        float * qv = &eq[(size_t)i * qgate * hd];
        for (int d = 0; d < hd; d++) qv[d] = qb[(size_t)i * qgate * hd + d];
        for (int d = 0; d < hd; d++) qv[hd + d] = qb[(size_t)i * qgate * hd + hd + d];
        float ss = 0.f;
        for (int d = 0; d < hd; d++) ss += qv[d] * qv[d];
        const float inv = 1.0f / std::sqrt(ss / hd + eps);
        for (int d = 0; d < hd; d++) qv[d] *= inv * qn[d];
        for (int d = 0; d < nrot / 2; d++) {
            const float ang = 3.f * rf[d];
            const float c = std::cos(ang), s = std::sin(ang);
            const float x0 = qv[d], x1 = qv[d + nrot / 2];
            qv[d] = x0 * c - x1 * s;
            qv[d + nrot / 2] = x0 * s + x1 * c;
        }
    }
    for (int h = 0; h < nkv; h++) {
        float * kv = &ek[(size_t)h * hd];
        for (int d = 0; d < hd; d++) kv[d] = kb[(size_t)h * hd + d];
        float ss = 0.f;
        for (int d = 0; d < hd; d++) ss += kv[d] * kv[d];
        const float inv = 1.0f / std::sqrt(ss / hd + eps);
        for (int d = 0; d < hd; d++) kv[d] *= inv * kn[d];
        for (int d = 0; d < nrot / 2; d++) {
            const float ang = 3.f * rf[d];
            const float c = std::cos(ang), s = std::sin(ang);
            const float x0 = kv[d], x1 = kv[d + nrot / 2];
            kv[d] = x0 * c - x1 * s;
            kv[d + nrot / 2] = x0 * s + x1 * c;
        }
        for (int d = 0; d < hd; d++) ekp[(size_t)h * 32 * hd + 3 * hd + d] = sycl::half(kv[d]);
        for (int d = 0; d < hd; d++) ev[(size_t)h * hd + d] = vb[(size_t)h * hd + d];
    }
    check_f32("qk_norm_split q", gq, eq, 1e-4, 1.0);
    check_f32("qk_norm_split k", gk, ek, 1e-4, 1.0);
    check_f32("qk_norm_split v", gv, ev, 0.0, 1.0);
    std::vector<float> hkp(gkp.size()), ekpf(ekp.size());
    for (size_t i = 0; i < gkp.size(); i++) { hkp[i] = (float)gkp[i]; ekpf[i] = (float)ekp[i]; }
    check_f32("qk_norm_split kpool", hkp, ekpf, 0.0, 1.0);
    free(dq, q); free(dk, q); free(dv, q); free(dqn, q); free(dkn, q); free(drf, q);
    free(dkp, q); free(dvp, q); free(dtab, q); free(dinfo, q);
}

// The staged and prefetch attn_combine_fast paths (PF_ATTN_COMBINE_FAST)
// against a scalar reference: nsp=13 covers the 4-way unroll tail and SLM
// staging, nsp=200 exceeds the SLM tile threshold and takes the direct-read
// path on the 48 KB A770 budget.
static void test_attn_combine_fast(queue & q) {
    const int nh = 2, hd = 64, pstride = 2 + hd, qgate = 2;
    for (int nsp : {13, 200}) {
        std::vector<float> part((size_t)nh * nsp * pstride), gate((size_t)nh * qgate * hd);
        for (int h = 0; h < nh; h++) {
            for (int s = 0; s < nsp; s++) {
                part[((size_t)h * nsp + s) * pstride] = rnd(h * 100 + s * 7 + 8100) * 0.5f;
                part[((size_t)h * nsp + s) * pstride + 1] = 1.f + std::fabs(rnd(h * 50 + s * 3 + 8200));
                for (int d = 0; d < hd; d++) {
                    part[((size_t)h * nsp + s) * pstride + 2 + d] = rnd(h * 1000 + s * 100 + d + 8300);
                }
            }
        }
        for (size_t i = 0; i < gate.size(); i++) gate[i] = rnd((int)i + 8400);
        float * dpart = dev<float>(q, part.size()), *dgate = dev<float>(q, gate.size());
        float * dout = dev<float>(q, (size_t)nh * hd);
        step_info hi{};
        hi.n_rows = 1; hi.n_real = 1; hi.tpb = 1; hi.pos[0] = 0; hi.slot[0] = 0; hi.active[0] = 1;
        hi.n_real_row[0] = 1;
        step_info * dinfo = dev<step_info>(q, 1);
        up(q, dpart, part); up(q, dgate, gate); q.memcpy(dinfo, &hi, sizeof(hi)).wait();
        attn_combine_launch(q, dpart, dgate, dout, dinfo, nh, hd, nsp, 1, 1);
        std::vector<float> got((size_t)nh * hd), exp((size_t)nh * hd);
        dn(q, got, dout);
        for (int h = 0; h < nh; h++) {
            float M = -INFINITY;
            for (int s = 0; s < nsp; s++) M = std::max(M, part[((size_t)h * nsp + s) * pstride]);
            for (int d = 0; d < hd; d++) {
                float sum = 0.f, acc = 0.f;
                for (int s = 0; s < nsp; s++) {
                    const float w = std::exp(part[((size_t)h * nsp + s) * pstride] - M);
                    sum += part[((size_t)h * nsp + s) * pstride + 1] * w;
                    acc += part[((size_t)h * nsp + s) * pstride + 2 + d] * w;
                }
                const float gv = 1.f / (1.f + std::exp(-gate[(size_t)h * qgate * hd + hd + d]));
                exp[(size_t)h * hd + d] = (sum > 0.f ? acc / sum : 0.f) * gv;
            }
        }
        char nm[64];
        std::snprintf(nm, sizeof(nm), "attn_combine_fast nsp=%d", nsp);
        check_f32(nm, got, exp, 2e-4, 1.0);
        free(dpart, q); free(dgate, q); free(dout, q); free(dinfo, q);
    }
}

// Shared-q/k float4 GDN decode path against a scalar reference.
static void test_gdn_shared_qk(queue & q) {
    const int hd = 128, n_heads = 2, n_k_heads = 1;
    const int conv_dim = 2 * n_k_heads * hd + n_heads * hd;
    const float scale = 1.0f / std::sqrt((float)hd);
    std::vector<float> cor(conv_dim), alpha(n_heads), beta(n_heads), dt(n_heads), sa(n_heads);
    std::vector<float> attn((size_t)n_heads * hd), st(n_heads * hd * hd);
    for (int i = 0; i < conv_dim; i++) cor[i] = rnd(i + 9100);
    for (int i = 0; i < n_heads; i++) {
        alpha[i] = rnd(i + 9200) * 0.1f; beta[i] = rnd(i + 9300) * 0.1f;
        dt[i] = rnd(i + 9400) * 0.1f; sa[i] = -0.1f - 0.02f * i;
    }
    for (size_t i = 0; i < st.size(); i++) st[i] = rnd((int)i + 9500) * 0.01f;
    float * dcor = dev<float>(q, conv_dim), *dala = dev<float>(q, n_heads), *dbe = dev<float>(q, n_heads);
    float * ddt = dev<float>(q, n_heads), *dsa = dev<float>(q, n_heads), *dst = dev<float>(q, st.size());
    float * dao = dev<float>(q, attn.size());
    step_info hi{};
    hi.n_rows = 1; hi.n_real = 1; hi.tpb = 1; hi.pos[0] = 0; hi.slot[0] = 0; hi.active[0] = 1; hi.n_real_row[0] = 1;
    step_info * dinfo = dev<step_info>(q, 1);
    up(q, dcor, cor); up(q, dala, alpha); up(q, dbe, beta); up(q, ddt, dt); up(q, dsa, sa);
    up(q, dst, st); q.memcpy(dinfo, &hi, sizeof(hi)).wait();
    gdn_launch(q, dcor, dala, ddt, dsa, dbe, dst, dao, dinfo, hd, n_k_heads, n_heads, conv_dim, scale, 1, 1, 0, 1, 1);
    std::vector<float> gatt(attn.size()), gst(st.size());
    dn(q, gatt, dao); dn(q, gst, dst);
    std::vector<float> eatt(attn.size()), est(st.size());
    const int koff = n_k_heads * hd, voff = 2 * n_k_heads * hd;
    for (int h = 0; h < n_heads; h++) {
        const int qkh = h % n_k_heads;
        const float bt = 1.f / (1.f + std::exp(-beta[h]));
        const float g = std::exp(sa[h] * std::log(1.f + std::exp(alpha[h] + dt[h])));
        for (int c = 0; c < hd; c++) {
            float kvv = 0.f;
            for (int j = 0; j < hd; j++) kvv += st[((size_t)h * hd + c) * hd + j] * cor[koff + qkh * hd + j];
            const float del = (cor[voff + h * hd + c] - g * kvv) * bt;
            float qd = 0.f;
            for (int j = 0; j < hd; j++) {
                const float nv = g * st[((size_t)h * hd + c) * hd + j] + del * cor[koff + qkh * hd + j];
                est[((size_t)h * hd + c) * hd + j] = nv;
                qd += nv * cor[qkh * hd + j];
            }
            eatt[(size_t)h * hd + c] = qd * scale;
        }
    }
    check_f32("gdn_shared_qk attn", gatt, eatt, 2e-4, 1.0);
    check_f32("gdn_shared_qk state", gst, est, 2e-4, 1.0);
    free(dcor, q); free(dala, q); free(dbe, q); free(ddt, q); free(dsa, q); free(dst, q); free(dao, q);
    free(dinfo, q);
}


// qwen4exp GDN decode fusion: q4_gdn_conv_gemv_launch + gdn_launch with
// qk_norm_pre must be bit-identical to the fast grouped-int8 GEMV followed by
// the WG4 conv + state update and the normal recurrence.
static void test_q4_gdn_conv_gemv(queue & q) {
    const int hd = 128, n_kv = 1, n_heads = 1, conv_dim = 2 * n_kv * hd + n_heads * hd;
    const int gate_rows = 128, dt_rank = 1, K = 256, ng = K / 32, tpb = 32, slot = 1, n_slots = 2;
    const float eps = 1e-6f, scale = 1.0f / std::sqrt((float)hd);
    auto make_w = [&](int N, int tag, std::vector<int8_t> & w, std::vector<uint16_t> & wsc) {
        w.resize((size_t)N * K);
        for (size_t i = 0; i < w.size(); i++) {
            w[i] = (int8_t)((int)((i * 37 + (i >> 3) * 11 + 13 + tag * 7) % 255) - 127);
        }
        wsc.resize((size_t)ng * N);
        for (int g = 0; g < ng; g++) {
            for (int n = 0; n < N; n++) {
                wsc[(size_t)g * N + n] = ggml_float_to_half(0.002f * (float)((g + n + tag) % 5 + 1));
            }
        }
    };
    std::vector<int8_t> w0, w1, w2, w3;
    std::vector<uint16_t> sc0, sc1, sc2, sc3;
    make_w(conv_dim, 0, w0, sc0);
    make_w(gate_rows, 1, w1, sc1);
    make_w(dt_rank, 2, w2, sc2);
    make_w(dt_rank, 3, w3, sc3);
    std::vector<float> x((size_t)K), cw((size_t)4 * conv_dim), cst((size_t)n_slots * 3 * conv_dim);
    for (int i = 0; i < K; i++) x[i] = rnd(i + 5100);
    for (size_t i = 0; i < cw.size(); i++) cw[i] = rnd((int)i + 5200) * 0.1f;
    for (size_t i = 0; i < cst.size(); i++) cst[i] = rnd((int)i + 5300) * 0.1f;
    std::vector<float> dt(n_heads), sa(n_heads);
    dt[0] = rnd(5400) * 0.1f;
    sa[0] = -0.1f;
    std::vector<float> st0((size_t)n_heads * hd * hd);
    for (size_t i = 0; i < st0.size(); i++) st0[i] = rnd((int)i + 5500) * 0.01f;
    step_info info{};
    info.n_rows = 1;
    info.n_real = 1;
    info.tpb = tpb;
    info.pos[0] = 5;
    info.slot[0] = slot;
    info.active[0] = 1;
    info.n_real_row[0] = 1;

    int8_t * dw0 = dev<int8_t>(q, w0.size()), *dw1 = dev<int8_t>(q, w1.size());
    int8_t * dw2 = dev<int8_t>(q, w2.size()), *dw3 = dev<int8_t>(q, w3.size());
    uint16_t * dsc0 = dev<uint16_t>(q, sc0.size()), *dsc1 = dev<uint16_t>(q, sc1.size());
    uint16_t * dsc2 = dev<uint16_t>(q, sc2.size()), *dsc3 = dev<uint16_t>(q, sc3.size());
    float * dx = dev<float>(q, x.size());
    float * dcw = dev<float>(q, cw.size()), *dcst = dev<float>(q, cst.size());
    float * ddt = dev<float>(q, dt.size()), *dsa = dev<float>(q, sa.size());
    // reference outputs
    float * rq = dev<float>(q, conv_dim), *rz = dev<float>(q, gate_rows);
    float * rb = dev<float>(q, dt_rank), *ra = dev<float>(q, dt_rank);
    float * rcor = dev<float>(q, conv_dim), * rcor_pre = dev<float>(q, conv_dim);
    float * rcst = dev<float>(q, cst.size());
    float * pbt_ref = dev<float>(q, dt_rank), *pg_ref = dev<float>(q, dt_rank);
    // fused outputs
    float * fq = dev<float>(q, conv_dim), *fz = dev<float>(q, gate_rows);
    float * fb = dev<float>(q, dt_rank), *fa = dev<float>(q, dt_rank);
    float * fcor = dev<float>(q, conv_dim), *fcst = dev<float>(q, cst.size());
    float * pbt_got = dev<float>(q, dt_rank), *pg_got = dev<float>(q, dt_rank);
    float * st_ref = dev<float>(q, st0.size()), *st_got = dev<float>(q, st0.size());
    float * att_ref = dev<float>(q, (size_t)hd), *att_got = dev<float>(q, (size_t)hd);
    step_info * dinfo = dev<step_info>(q, 1);
    up(q, dw0, w0); up(q, dw1, w1); up(q, dw2, w2); up(q, dw3, w3);
    up(q, dsc0, sc0); up(q, dsc1, sc1); up(q, dsc2, sc2); up(q, dsc3, sc3);
    up(q, dx, x); up(q, dcw, cw); up(q, dcst, cst); up(q, rcst, cst); up(q, fcst, cst);
    up(q, ddt, dt); up(q, dsa, sa);
    up(q, st_ref, st0); up(q, st_got, st0); up(q, dinfo, {info});

    // reference: fast GEMV + WG4 conv/state (pre-norm reference, n_k_heads=0)
    i8_grp_seg rs[4] = {{dw0, dsc0, conv_dim, rq, conv_dim, 1.f, nullptr},
                        {dw1, dsc1, gate_rows, rz, gate_rows, 1.f, nullptr},
                        {dw2, dsc2, dt_rank, rb, dt_rank, 1.f, nullptr},
                        {dw3, dsc3, dt_rank, ra, dt_rank, 1.f, nullptr}};
    i8_grp_quant_gemv_fast_launch(q, rs, 4, conv_dim + gate_rows + 2 * dt_rank, dx, nullptr, K);
    gdn_conv_launch(q, rq, rcst, dcw, rcor_pre, dinfo, conv_dim, 4, hd, 0, eps, 1, 1, 0, tpb, false, true, {});

    // reference recurrence path: normed conv + precomputed coeffs + recurrence
    {
        float * rcst2 = dev<float>(q, cst.size());
        up(q, rcst2, cst);
        gdn_conv_launch(q, rq, rcst2, dcw, rcor, dinfo, conv_dim, 4, hd, n_kv, eps, 1, 1, 0, tpb, false, true, {},
                        ra, rb, ddt, dsa, pbt_ref, pg_ref);
        gdn_launch(q, rcor, ra, ddt, dsa, rb, st_ref, att_ref, dinfo, hd, n_kv, n_heads, conv_dim, scale, n_slots, 1,
                   0, tpb, 1, {}, pbt_ref, pg_ref);
        free(rcst2, q);
    }

    // fused GEMV + conv epilogue + coefficient precompute
    i8_grp_seg fs[4] = {{dw0, dsc0, conv_dim, fq, conv_dim, 1.f, nullptr},
                        {dw1, dsc1, gate_rows, fz, gate_rows, 1.f, nullptr},
                        {dw2, dsc2, dt_rank, fb, dt_rank, 1.f, nullptr},
                        {dw3, dsc3, dt_rank, fa, dt_rank, 1.f, nullptr}};
    const bool launched = q4_gdn_conv_gemv_launch(q, fs, 4, dx, K, dinfo, fcst, dcw, fcor, conv_dim, {}, ddt, dsa,
                                                  pbt_got, pg_got);
    gdn_launch(q, fcor, fa, ddt, dsa, fb, st_got, att_got, dinfo, hd, n_kv, n_heads, conv_dim, scale, n_slots, 1, 0,
               tpb, 1, {}, pbt_got, pg_got, true, eps);
    auto fetch = [&](std::vector<float> & h, const float * d, size_t n) {
        h.resize(n);
        q.memcpy(h.data(), d, n * sizeof(float)).wait();
    };

    // PF_GDN_NORM_SPEC=0 (runtime norm_pre branch) must be bit-identical to the
    // profile-default compile-time branch for this same pre-norm recurrence.
    float * st_got2 = dev<float>(q, st0.size()), *att_got2 = dev<float>(q, (size_t)hd);
    {
        up(q, st_got2, st0);
        setenv("PF_GDN_NORM_SPEC", "0", 1);
        gdn_launch(q, fcor, fa, ddt, dsa, fb, st_got2, att_got2, dinfo, hd, n_kv, n_heads, conv_dim, scale, n_slots,
                   1, 0, tpb, 1, {}, pbt_got, pg_got, true, eps);
        unsetenv("PF_GDN_NORM_SPEC");
    }
    // PF_Q4_GDN_BETA_EARLY=0 (extra beta/alpha work-group) must be bit-identical
    // to the profile-default early distribution, including the conv epilogue.
    {
        float * e_q = dev<float>(q, conv_dim), *e_z = dev<float>(q, gate_rows);
        float * e_b = dev<float>(q, dt_rank), *e_a = dev<float>(q, dt_rank);
        float * e_co = dev<float>(q, conv_dim);
        float * e_cs = dev<float>(q, cst.size());
        float * e_bt = dev<float>(q, dt_rank), *e_pg = dev<float>(q, dt_rank);
        up(q, e_cs, cst);
        i8_grp_seg es[4] = {{dw0, dsc0, conv_dim, e_q, conv_dim, 1.f, nullptr},
                            {dw1, dsc1, gate_rows, e_z, gate_rows, 1.f, nullptr},
                            {dw2, dsc2, dt_rank, e_b, dt_rank, 1.f, nullptr},
                            {dw3, dsc3, dt_rank, e_a, dt_rank, 1.f, nullptr}};
        setenv("PF_Q4_GDN_BETA_EARLY", "0", 1);
        q4_gdn_conv_gemv_launch(q, es, 4, dx, K, dinfo, e_cs, dcw, e_co, conv_dim, {}, ddt, dsa, e_bt, e_pg);
        unsetenv("PF_Q4_GDN_BETA_EARLY");
        std::vector<float> vq, vz, vb, va, vco, vcs, vbt, vpg;
        fetch(vq, e_q, conv_dim); fetch(vz, e_z, gate_rows); fetch(vb, e_b, dt_rank); fetch(va, e_a, dt_rank);
        fetch(vco, e_co, conv_dim); fetch(vcs, e_cs, cst.size()); fetch(vbt, e_bt, dt_rank); fetch(vpg, e_pg, dt_rank);
        // exact() checks below compare the default path against the reference;
        // this one pins the two dispatch templates against each other.
        auto bitcmp = [&](const char * nm, const std::vector<float> & a, const std::vector<float> & b) {
            size_t bad = 0;
            for (size_t i = 0; i < a.size(); i++) if (std::memcmp(&a[i], &b[i], 4) != 0) bad++;
            if (bad != 0) { std::printf("%-40s FAIL (early A/B bad=%zu)\n", nm, bad); g_fail++; }
            else std::printf("%-40s early A/B bit-identical OK\n", nm);
        };
        std::vector<float> hq2, hz2, hb2, ha2, hco2, hcs2, hbt2, hpg2;
        fetch(hq2, fq, conv_dim); fetch(hz2, fz, gate_rows); fetch(hb2, fb, dt_rank); fetch(ha2, fa, dt_rank);
        fetch(hco2, fcor, conv_dim); fetch(hcs2, fcst, cst.size());
        fetch(hbt2, pbt_got, dt_rank); fetch(hpg2, pg_got, dt_rank);
        bitcmp("qkv", hq2, vq); bitcmp("gate", hz2, vz); bitcmp("beta", hb2, vb); bitcmp("alpha", ha2, va);
        bitcmp("conv_out", hco2, vco); bitcmp("conv_state", hcs2, vcs); bitcmp("pre_bt", hbt2, vbt);
        bitcmp("pre_g", hpg2, vpg);
        free(e_q, q); free(e_z, q); free(e_b, q); free(e_a, q); free(e_co, q); free(e_cs, q);
        free(e_bt, q); free(e_pg, q);
    }

    // Round-11 persistent GDN conv GEMV grid (4 WGs here, so the same rows are
    // walked in a different tile order than the default grid) must be
    // bit-identical to the non-persistent/default dispatch in every output.
    {
        float * p_q = dev<float>(q, conv_dim), *p_z = dev<float>(q, gate_rows);
        float * p_b = dev<float>(q, dt_rank), *p_a = dev<float>(q, dt_rank);
        float * p_co = dev<float>(q, conv_dim);
        float * p_cs = dev<float>(q, cst.size());
        float * p_bt = dev<float>(q, dt_rank), *p_pg = dev<float>(q, dt_rank);
        up(q, p_cs, cst);
        i8_grp_seg ps[4] = {{dw0, dsc0, conv_dim, p_q, conv_dim, 1.f, nullptr},
                            {dw1, dsc1, gate_rows, p_z, gate_rows, 1.f, nullptr},
                            {dw2, dsc2, dt_rank, p_b, dt_rank, 1.f, nullptr},
                            {dw3, dsc3, dt_rank, p_a, dt_rank, 1.f, nullptr}};
        setenv("PF_Q4_GDN_CONV_PERSIST", "1", 1);
        setenv("PF_Q4_GDN_CONV_SLOTS", "4", 1);
        q4_gdn_conv_gemv_launch(q, ps, 4, dx, K, dinfo, p_cs, dcw, p_co, conv_dim, {}, ddt, dsa, p_bt, p_pg);
        unsetenv("PF_Q4_GDN_CONV_PERSIST");
        unsetenv("PF_Q4_GDN_CONV_SLOTS");
        std::vector<float> aq, az, ab, aa, aco, acs, abt, apg, dq2, dz2, db2, da2, dco2, dcs2, dbt2, dpg2;
        fetch(aq, p_q, conv_dim); fetch(az, p_z, gate_rows); fetch(ab, p_b, dt_rank); fetch(aa, p_a, dt_rank);
        fetch(aco, p_co, conv_dim); fetch(acs, p_cs, cst.size()); fetch(abt, p_bt, dt_rank); fetch(apg, p_pg, dt_rank);
        fetch(dq2, fq, conv_dim); fetch(dz2, fz, gate_rows); fetch(db2, fb, dt_rank); fetch(da2, fa, dt_rank);
        fetch(dco2, fcor, conv_dim); fetch(dcs2, fcst, cst.size()); fetch(dbt2, pbt_got, dt_rank);
        fetch(dpg2, pg_got, dt_rank);
        auto bitcmp = [&](const char * nm, const std::vector<float> & a, const std::vector<float> & b) {
            size_t bad = 0;
            for (size_t i = 0; i < a.size(); i++) if (std::memcmp(&a[i], &b[i], 4) != 0) bad++;
            if (bad != 0) { std::printf("%-40s FAIL (persist A/B bad=%zu)\n", nm, bad); g_fail++; }
            else std::printf("%-40s persist A/B bit-identical OK\n", nm);
        };
        bitcmp("qkv", dq2, aq); bitcmp("gate", dz2, az); bitcmp("beta", db2, ab); bitcmp("alpha", da2, aa);
        bitcmp("conv_out", dco2, aco); bitcmp("conv_state", dcs2, acs); bitcmp("pre_bt", dbt2, abt);
        bitcmp("pre_g", dpg2, apg);
        free(p_q, q); free(p_z, q); free(p_b, q); free(p_a, q); free(p_co, q); free(p_cs, q);
        free(p_bt, q); free(p_pg, q);
    }

    std::vector<float> h_rq, h_fq, h_rz, h_fz, h_rb, h_fb, h_ra, h_fa, h_rcor, h_fcor, h_rcst, h_fcst;
    std::vector<float> h_pbtr, h_pbtg, h_pgr, h_pgg, h_aref, h_agot, h_sref, h_sgot;
    fetch(h_rq, rq, conv_dim); fetch(h_fq, fq, conv_dim);
    fetch(h_rz, rz, gate_rows); fetch(h_fz, fz, gate_rows);
    fetch(h_rb, rb, dt_rank); fetch(h_fb, fb, dt_rank);
    fetch(h_ra, ra, dt_rank); fetch(h_fa, fa, dt_rank);
    fetch(h_rcor, rcor_pre, conv_dim); fetch(h_fcor, fcor, conv_dim);
    fetch(h_rcst, rcst, cst.size()); fetch(h_fcst, fcst, cst.size());
    fetch(h_pbtr, pbt_ref, dt_rank); fetch(h_pbtg, pbt_got, dt_rank);
    fetch(h_pgr, pg_ref, dt_rank); fetch(h_pgg, pg_got, dt_rank);
    fetch(h_aref, att_ref, (size_t)hd); fetch(h_agot, att_got, (size_t)hd);
    fetch(h_sref, st_ref, st0.size()); fetch(h_sgot, st_got, st0.size());
    auto exact = [&](const char * name, const std::vector<float> & a, const std::vector<float> & b) {
        size_t bad = 0;
        double maxd = 0.0;
        for (size_t i = 0; i < a.size(); i++) {
            if (a[i] != b[i]) bad++;
            maxd = std::max(maxd, (double)std::fabs(a[i] - b[i]));
        }
        if (!launched || bad != 0) {
            char nm[96];
            std::snprintf(nm, sizeof(nm), "q4_gdn_conv_gemv %s", name);
            std::printf("%-40s FAIL (launch=%d bad=%zu max|diff|=%.3e)\n", nm, (int)launched, bad, maxd);
            g_fail++;
        } else {
            std::printf("%-40s n=%-5zu max|diff|=0 OK\n", name, a.size());
        }
    };
    exact("qkv", h_rq, h_fq);
    exact("gate", h_rz, h_fz);
    exact("beta", h_rb, h_fb);
    exact("alpha", h_ra, h_fa);
    exact("conv_out pre-norm", h_rcor, h_fcor);
    exact("conv_state", h_rcst, h_fcst);
    exact("pre_bt", h_pbtr, h_pbtg);
    exact("pre_g", h_pgr, h_pgg);
    exact("recurrence attn", h_aref, h_agot);
    exact("recurrence state", h_sref, h_sgot);
    {
        std::vector<float> h_agot2, h_sgot2;
        fetch(h_agot2, att_got2, (size_t)hd); fetch(h_sgot2, st_got2, st0.size());
        exact("norm_spec A/B attn", h_agot, h_agot2);
        exact("norm_spec A/B state", h_sgot, h_sgot2);
    }

    // Prefix-cache conv-window snapshot: pos 31 completes a 32-token block, so
    // both the fused epilogue and the reference conv kernel snapshot the old
    // window plus the new tap into snap.base[cap].
    {
        step_info si{};
        si.n_rows = 1;
        si.n_real = 1;
        si.tpb = tpb;
        si.pos[0] = 31;
        si.slot[0] = slot;
        si.active[0] = 1;
        si.n_real_row[0] = 1;
        si.pc_active = 1;
        si.pc_row_slot[1] = 1;
        up(q, dinfo, {si});
        up(q, rcst, cst);
        up(q, fcst, cst);
        const int64_t stride = 3 * conv_dim;
        pc_snap sp{};
        sp.base = nullptr;
        sp.stride = stride;
        sp.layer_off = 0;
        sp.gdn_per = 0;
        sp.conv_per = (int32_t)(3 * conv_dim);
        std::vector<float> s_init((size_t)(2 * stride), -99.f);
        float * sn_ref = dev<float>(q, s_init.size()), *sn_got = dev<float>(q, s_init.size());
        up(q, sn_ref, s_init);
        up(q, sn_got, s_init);
        pc_snap spr = sp, spg = sp;
        spr.base = sn_ref;
        spg.base = sn_got;
        gdn_conv_launch(q, rq, rcst, dcw, rcor_pre, dinfo, conv_dim, 4, hd, 0, eps, 1, 1, 0, tpb, false, true, spr);
        q4_gdn_conv_gemv_launch(q, fs, 4, dx, K, dinfo, fcst, dcw, fcor, conv_dim, spg, ddt, dsa, pbt_got, pg_got);
        std::vector<float> h_snref, h_sngot;
        fetch(h_snref, sn_ref, s_init.size());
        fetch(h_sngot, sn_got, s_init.size());
        exact("conv snapshot", h_snref, h_sngot);
        // restore the non-boundary info for any later use
        si.pc_active = 0;
        si.pos[0] = 5;
        up(q, dinfo, {si});
        free(sn_ref, q);
        free(sn_got, q);
    }

    free(dw0, q); free(dw1, q); free(dw2, q); free(dw3, q);
    free(dsc0, q); free(dsc1, q); free(dsc2, q); free(dsc3, q);
    free(dx, q); free(dcw, q); free(dcst, q); free(ddt, q); free(dsa, q);
    free(rq, q); free(rz, q); free(rb, q); free(ra, q); free(rcor, q); free(rcor_pre, q); free(rcst, q);
    free(pbt_ref, q); free(pg_ref, q);
    free(fq, q); free(fz, q); free(fb, q); free(fa, q); free(fcor, q); free(fcst, q);
    free(pbt_got, q); free(pg_got, q);
    free(st_ref, q); free(st_got, q); free(att_ref, q); free(att_got, q);
    free(st_got2, q); free(att_got2, q); free(dinfo, q);
}
// Shared-expert 35B decode shapes: the fast grouped-int8 launch must be
// bit-identical to the W2/DN16 production launch it replaces.
static void test_i8_shared_fast(queue & q) {
    {
        const int K = 2048, N = 512;
        std::vector<int8_t> w0((size_t)N * K), w1((size_t)N * K);
        std::vector<uint16_t> sc0((size_t)(K / 32) * N), sc1((size_t)(K / 32) * N);
        std::vector<float> x(K);
        for (size_t i = 0; i < w0.size(); i++) {
            w0[i] = (int8_t)((int)((i * 29 + 7) % 251) - 125);
            w1[i] = (int8_t)((int)((i * 13 + 3) % 251) - 125);
        }
        for (size_t i = 0; i < sc0.size(); i++) {
            sc0[i] = ggml_float_to_half(0.002f + 0.0001f * (float)(i % 17));
            sc1[i] = ggml_float_to_half(0.0015f + 0.0002f * (float)(i % 13));
        }
        for (int i = 0; i < K; i++) x[i] = rnd(i + 8200) * 1.5f;
        int8_t * dw0 = dev<int8_t>(q, w0.size()), *dw1 = dev<int8_t>(q, w1.size());
        uint16_t * dsc0 = dev<uint16_t>(q, sc0.size()), *dsc1 = dev<uint16_t>(q, sc1.size());
        float * dx = dev<float>(q, x.size());
        float * a0 = dev<float>(q, N), *a1 = dev<float>(q, N), *b0 = dev<float>(q, N), *b1 = dev<float>(q, N);
        up(q, dw0, w0); up(q, dw1, w1); up(q, dsc0, sc0); up(q, dsc1, sc1); up(q, dx, x);
        i8_grp_seg sa[2] = {{dw0, dsc0, N, a0, N, 1.f, nullptr}, {dw1, dsc1, N, a1, N, 1.f, nullptr}};
        i8_grp_seg sb[2] = {{dw0, dsc0, N, b0, N, 1.f, nullptr}, {dw1, dsc1, N, b1, N, 1.f, nullptr}};
        setenv("PF_Q4_I8Q_FAST", "1", 1);
        i8_grp_quant_gemv_launch(q, sa, 2, 2 * N, dx, nullptr, K);
        i8_grp_quant_gemv_fast_launch(q, sb, 2, 2 * N, dx, nullptr, K);
        q.wait();
        std::vector<float> ga((size_t)2 * N), gb((size_t)2 * N);
        q.memcpy(ga.data(), a0, (size_t)N * 4).wait();
        q.memcpy(ga.data() + N, a1, (size_t)N * 4).wait();
        q.memcpy(gb.data(), b0, (size_t)N * 4).wait();
        q.memcpy(gb.data() + N, b1, (size_t)N * 4).wait();
        size_t bad = 0;
        for (int i = 0; i < 2 * N; i++) bad += std::memcmp(&ga[(size_t)i], &gb[(size_t)i], 4) != 0;
        if (bad != 0) fail("i8_grp_shared_gu_fast", "not bit-identical");
        else std::printf("%-32s n=%-4d bit-identical OK\n", "i8_grp_shared_gu_fast", 2 * N);
        free(dw0, q); free(dw1, q); free(dsc0, q); free(dsc1, q); free(dx, q);
        free(a0, q); free(a1, q); free(b0, q); free(b1, q);
    }
    {
        const int K = 512, N = 2048;
        std::vector<int8_t> w((size_t)N * K);
        std::vector<uint16_t> sc((size_t)(K / 32) * N);
        std::vector<float> x(K), upv(K);
        for (size_t i = 0; i < w.size(); i++) w[i] = (int8_t)((int)((i * 31 + 5) % 251) - 125);
        for (size_t i = 0; i < sc.size(); i++) sc[i] = ggml_float_to_half(0.002f + 0.00013f * (float)(i % 19));
        for (int i = 0; i < K; i++) { x[i] = rnd(i + 8600) * 1.2f; upv[i] = rnd(i + 8700) * 0.8f; }
        int8_t * dw = dev<int8_t>(q, w.size());
        uint16_t * dsc = dev<uint16_t>(q, sc.size());
        float * dx = dev<float>(q, K), *du = dev<float>(q, K);
        float * a = dev<float>(q, N), *b = dev<float>(q, N);
        up(q, dw, w); up(q, dsc, sc); up(q, dx, x); up(q, du, upv);
        i8_grp_seg sa{dw, dsc, N, a, N, 1.f, nullptr}, sb{dw, dsc, N, b, N, 1.f, nullptr};
        i8_grp_quant_gemv_launch(q, &sa, 1, N, dx, du, K);
        i8_grp_quant_gemv_fast_launch(q, &sb, 1, N, dx, du, K);
        q.wait();
        std::vector<float> ga(N), gb(N);
        q.memcpy(ga.data(), a, (size_t)N * 4).wait();
        q.memcpy(gb.data(), b, (size_t)N * 4).wait();
        size_t bad = 0;
        for (int i = 0; i < N; i++) bad += std::memcmp(&ga[(size_t)i], &gb[(size_t)i], 4) != 0;
        if (bad != 0) fail("i8_grp_shared_down_fast", "not bit-identical");
        else std::printf("%-32s n=%-4d bit-identical OK\n", "i8_grp_shared_down_fast", N);
        free(dw, q); free(dsc, q); free(dx, q); free(du, q); free(a, q); free(b, q);
    }
}

// Round-12 GDN mega-kernel: one barrier launch must be bit-identical to the
// three-launch path (q4_gdn_conv_gemv_launch + gdn_launch +
// q4_gdn_norm_quant_gemv_launch) at the 35B geometry, including the conv/GDN
// prefix-cache snapshots; q4_gdn_recur_gn_launch (the recurrence + gated_norm/
// ssm_out pair) must match the same reference on the same stage-A outputs.
static void test_q4_gdn_mega(queue & q) {
    const int hd = 128, n_heads = 32, n_k = 16;
    const int conv_dim = 8192, K = 2048, outK = 4096, outN = 2048, gate_rows = 4096, dt_rank = 32;
    const int ng0 = K / 32, ng2 = outK / 32;
    const float eps = 1e-5f, scale = 1.0f / std::sqrt((float)hd);
    auto mk_w = [&](int N, int kk, int ng, int tag, std::vector<int8_t> & w, std::vector<uint16_t> & sc) {
        w.resize((size_t)N * (size_t)kk);
        for (size_t i = 0; i < w.size(); i++) {
            w[i] = (int8_t)((int)((i * 37 + (i >> 3) * 11 + 13 + tag * 7) % 255) - 127);
        }
        sc.resize((size_t)ng * (size_t)N);
        for (int g = 0; g < ng; g++) {
            for (int n = 0; n < N; n++) {
                sc[(size_t)g * N + n] = ggml_float_to_half(0.002f * (float)((g + n + tag) % 5 + 1));
            }
        }
    };
    std::vector<int8_t> wq, wg, wb, wa, wo;
    std::vector<uint16_t> sq, sg, sb, sa, so;
    mk_w(conv_dim, K, ng0, 0, wq, sq);
    mk_w(gate_rows, K, ng0, 1, wg, sg);
    mk_w(dt_rank, K, ng0, 2, wb, sb);
    mk_w(dt_rank, K, ng0, 3, wa, sa);
    mk_w(outN, outK, ng2, 4, wo, so);
    std::vector<float> x((size_t)K), cw(4 * (size_t)conv_dim), cst(2 * 3 * (size_t)conv_dim);
    for (int i = 0; i < K; i++) x[i] = rnd(i + 7100);
    for (size_t i = 0; i < cw.size(); i++) cw[i] = rnd((int)i + 7200) * 0.1f;
    for (size_t i = 0; i < cst.size(); i++) cst[i] = rnd((int)i + 7300) * 0.1f;
    std::vector<float> dt(dt_rank), ssm_a(dt_rank), z(outK), norm_w(hd);
    for (int i = 0; i < dt_rank; i++) {
        dt[i] = rnd(7400 + i) * 0.1f;
        ssm_a[i] = -0.1f - 0.02f * (float)(i % 4);
    }
    for (int i = 0; i < outK; i++) z[i] = rnd(i + 7500);
    for (int i = 0; i < hd; i++) norm_w[i] = 0.5f + 0.1f * (float)(i % 7);
    const size_t gdn_per = (size_t)n_heads * hd * hd;
    const size_t conv_per = 3 * (size_t)conv_dim;
    std::vector<float> st0(2 * gdn_per);
    for (size_t i = 0; i < st0.size(); i++) st0[i] = rnd((int)(i % 100000) + 7600) * 0.01f;
    step_info info{};
    info.n_rows = 1;
    info.n_real = 1;
    info.tpb = 1;
    info.pos[0] = 31;
    info.slot[0] = 1;
    info.active[0] = 1;
    info.n_real_row[0] = 1;
    info.pc_active = 1;
    info.pc_row_slot[1] = 1;
    const size_t stride = gdn_per + conv_per;
    std::vector<float> snap_init(2 * stride, -99.f);

    auto alloc_up = [&](auto && vec) {
        using T = typename std::decay_t<decltype(vec)>::value_type;
        T * d = dev<T>(q, vec.size());
        up(q, d, vec);
        return d;
    };
    int8_t * dwq = alloc_up(wq), *dwg = alloc_up(wg), *dwb = alloc_up(wb), *dwa = alloc_up(wa), *dwo = alloc_up(wo);
    uint16_t * dsq = alloc_up(sq), *dsg = alloc_up(sg), *dsb = alloc_up(sb), *dsa = alloc_up(sa), *dso = alloc_up(so);
    float * dx = alloc_up(x), *dcw = alloc_up(cw), *ddt = alloc_up(dt), *dssm_a = alloc_up(ssm_a);
    float * dz = alloc_up(z), *dnorm = alloc_up(norm_w);
    float * wb0 = dev<float>(q, 2 * dt_rank), *wb1 = dev<float>(q, 2 * dt_rank);
    float * pg0 = dev<float>(q, 2 * dt_rank), *pg1 = dev<float>(q, 2 * dt_rank);
    float * pbt_ref = wb0 + dt_rank, *pbt_got = wb1 + dt_rank;
    float * pg_ref = pg0 + dt_rank, *pg_got = pg1 + dt_rank;
    float * qkv_ref = dev<float>(q, conv_dim), *qkv_got = dev<float>(q, conv_dim);
    float * z_ref = dev<float>(q, gate_rows), *z_got = dev<float>(q, gate_rows);
    float * b_ref = dev<float>(q, dt_rank), *b_got = dev<float>(q, dt_rank);
    float * a_ref = dev<float>(q, dt_rank), *a_got = dev<float>(q, dt_rank);
    float * co_ref = dev<float>(q, conv_dim), *co_got = dev<float>(q, conv_dim);
    float * cst_ref = dev<float>(q, cst.size()), *cst_got = dev<float>(q, cst.size());
    float * st_ref = dev<float>(q, 2 * gdn_per), *st_got = dev<float>(q, 2 * gdn_per);
    float * att_ref = dev<float>(q, outK), *att_got = dev<float>(q, outK);
    float * out_ref = dev<float>(q, outN), *out_got = dev<float>(q, outN);
    float * snap_ref = dev<float>(q, snap_init.size()), *snap_got = dev<float>(q, snap_init.size());
    step_info * dinfo = alloc_up(std::vector<step_info>(1, info));
    uint32_t * bar = dev<uint32_t>(q, 2);
    up(q, cst_ref, cst); up(q, cst_got, cst);
    up(q, st_ref, st0); up(q, st_got, st0);
    up(q, snap_ref, snap_init); up(q, snap_got, snap_init);
    q.memset(bar, 0, 8).wait();

    pc_snap sp_ref{}, sp_got{};
    sp_ref.base = snap_ref; sp_ref.stride = (int64_t)stride; sp_ref.layer_off = 0;
    sp_ref.gdn_per = (int32_t)gdn_per; sp_ref.conv_per = (int32_t)conv_per;
    sp_got = sp_ref;
    sp_got.base = snap_got;
    i8_grp_seg rs[4] = {{dwq, dsq, conv_dim, qkv_ref, conv_dim, 1.f, nullptr},
                        {dwg, dsg, gate_rows, z_ref, gate_rows, 1.f, nullptr},
                        {dwb, dsb, dt_rank, b_ref, dt_rank, 1.f, nullptr},
                        {dwa, dsa, dt_rank, a_ref, dt_rank, 1.f, nullptr}};
    q4_gdn_conv_gemv_launch(q, rs, 4, dx, K, dinfo, cst_ref, dcw, co_ref, conv_dim, sp_ref, ddt, dssm_a, pbt_ref,
                            pg_ref);
    gdn_launch(q, co_ref, a_ref, ddt, dssm_a, b_ref, st_ref, att_ref, dinfo, hd, n_k, n_heads, conv_dim, scale, 2, 1,
               0, 1, 1, sp_ref, pbt_ref, pg_ref, true, eps);
    i8_grp_seg ref_out{dwo, dso, outN, out_ref, outN, 1.0f, nullptr};
    const bool ref_launched = q4_gdn_norm_quant_gemv_launch(q, ref_out, att_ref, dz, dnorm, n_heads, hd, eps, true,
                                                            outK);
    i8_grp_seg gs[5] = {{dwq, dsq, conv_dim, qkv_got, conv_dim, 1.f, nullptr},
                        {dwg, dsg, gate_rows, z_got, gate_rows, 1.f, nullptr},
                        {dwb, dsb, dt_rank, b_got, dt_rank, 1.f, nullptr},
                        {dwa, dsa, dt_rank, a_got, dt_rank, 1.f, nullptr},
                        {dwo, dso, outN, out_got, outN, 1.f, nullptr}};
    const bool mega_launched = q4_gdn_mega_launch(q, gs, dx, K, dinfo, cst_got, dcw, co_got, conv_dim, sp_got, ddt,
                                                  dssm_a, pbt_got, pg_got, st_got, att_got, scale, dz, dnorm, eps, true,
                                                  bar, 64);
    // Recurrence + gated_norm/ssm_out launcher on the reference stage-A output.
    float * st_rg = dev<float>(q, 2 * gdn_per), *att_rg = dev<float>(q, outK), *out_rg = dev<float>(q, outN);
    up(q, st_rg, st0);
    i8_grp_seg rg_out{dwo, dso, outN, out_rg, outN, 1.0f, nullptr};
    const bool rg_launched = q4_gdn_recur_gn_launch(q, rg_out, co_ref, conv_dim, dinfo, pbt_ref, pg_ref, st_rg,
                                                    att_rg, scale, dz, dnorm, eps, true, bar, 64);
    q.wait();
    // Out-of-scope geometry declines without launching.
    const bool declined = !q4_gdn_mega_launch(q, gs, dx, 256, dinfo, cst_got, dcw, co_got, conv_dim, sp_got, ddt,
                                              dssm_a, pbt_got, pg_got, st_got, att_got, scale, dz, dnorm, eps, true,
                                              bar, 64);
    auto fetch = [&](std::vector<float> & h, const float * d, size_t n) {
        h.resize(n);
        q.memcpy(h.data(), d, n * sizeof(float)).wait();
    };
    std::vector<float> r, g;
    auto exact = [&](const char * nm, const float * a, const float * b, size_t n) {
        fetch(r, a, n);
        fetch(g, b, n);
        size_t bad = 0;
        double maxd = 0.0;
        for (size_t i = 0; i < n; i++) {
            if (std::memcmp(&r[i], &g[i], 4) != 0) bad++;
            maxd = std::max(maxd, (double)std::fabs(r[i] - g[i]));
        }
        if (!mega_launched || !ref_launched || bad != 0) {
            std::printf("%-40s FAIL (bad=%zu max|diff|=%.3e)\n", nm, bad, maxd);
            g_fail++;
        } else {
            std::printf("%-40s n=%-6zu max|diff|=%.3e OK\n", nm, n, maxd);
        }
    };
    exact("q4_gdn_mega qkv", qkv_ref, qkv_got, conv_dim);
    exact("q4_gdn_mega gate", z_ref, z_got, gate_rows);
    exact("q4_gdn_mega beta", b_ref, b_got, dt_rank);
    exact("q4_gdn_mega alpha", a_ref, a_got, dt_rank);
    exact("q4_gdn_mega conv_out", co_ref, co_got, conv_dim);
    exact("q4_gdn_mega conv_state", cst_ref, cst_got, cst.size());
    exact("q4_gdn_mega pre_bt", pbt_ref, pbt_got, dt_rank);
    exact("q4_gdn_mega pre_g", pg_ref, pg_got, dt_rank);
    exact("q4_gdn_mega attn", att_ref, att_got, outK);
    exact("q4_gdn_mega state", st_ref, st_got, 2 * gdn_per);
    exact("q4_gdn_mega out", out_ref, out_got, outN);
    exact("q4_gdn_mega snapshot", snap_ref, snap_got, snap_init.size());
    // recur_gn: self-check against the same reference; its launcher flag is
    // folded into the mega_launched check above, so report it separately.
    {
        std::vector<float> a, b;
        auto cmp = [&](const char * nm, const float * x1, const float * x2, size_t n) {
            fetch(a, x1, n); fetch(b, x2, n);
            size_t bad = 0;
            double maxd = 0.0;
            for (size_t i = 0; i < n; i++) {
                if (std::memcmp(&a[i], &b[i], 4) != 0) bad++;
                maxd = std::max(maxd, (double)std::fabs(a[i] - b[i]));
            }
            if (!rg_launched || bad != 0) {
                std::printf("%-40s FAIL (bad=%zu max|diff|=%.3e)\n", nm, bad, maxd);
                g_fail++;
            } else {
                std::printf("%-40s n=%-6zu max|diff|=%.3e OK\n", nm, n, maxd);
            }
        };
        cmp("q4_gdn_recur_gn attn", att_ref, att_rg, outK);
        cmp("q4_gdn_recur_gn state", st_ref, st_rg, 2 * gdn_per);
        cmp("q4_gdn_recur_gn out", out_ref, out_rg, outN);
    }
    if (!declined) {
        std::printf("%-40s FAIL (accepted out-of-scope geometry)\n", "q4_gdn_mega decline");
        g_fail++;
    } else {
        std::printf("%-40s OK (declined)\n", "q4_gdn_mega decline");
    }
    free(dwq, q); free(dwg, q); free(dwb, q); free(dwa, q); free(dwo, q);
    free(dsq, q); free(dsg, q); free(dsb, q); free(dsa, q); free(dso, q);
    free(dx, q); free(dcw, q); free(ddt, q); free(dssm_a, q); free(dz, q); free(dnorm, q);
    free(wb0, q); free(wb1, q); free(pg0, q); free(pg1, q);
    free(qkv_ref, q); free(qkv_got, q); free(z_ref, q); free(z_got, q); free(b_ref, q); free(b_got, q);
    free(a_ref, q); free(a_got, q); free(co_ref, q); free(co_got, q); free(cst_ref, q); free(cst_got, q);
    free(st_ref, q); free(st_got, q); free(att_ref, q); free(att_got, q); free(out_ref, q); free(out_got, q);
    free(snap_ref, q); free(snap_got, q); free(dinfo, q); free(bar, q);
    free(st_rg, q); free(att_rg, q); free(out_rg, q);
}


// ---------------------------------------------------------------------------
// qwen4exp MTP verify (M = 2..9 rows) fused kernels.
//
// q4_verify_i8_gemv_launch / q4_gdn_norm_quant_gemv_rows_launch are compared
// against act_quant_grp_run + nat_gemm (fmt 3) and gated_norm_launch +
// act_quant_grp_run + nat_gemm respectively (the round-13 verify path); the
// reduction tree differs (SG=32 warp vs SG=8 subgroup), so the check is a
// value tolerance.  q4_gdn_verify_pre_launch + gdn_verify_recur_launch are
// compared against the per-row fast GEMV + conv_l2/conv_state_update +
// gdn_launch reference path, including the MTP rollback snapshots.
static void test_q4_verify_gemv(queue & q) {
    const int K = 256, ng = K / 32, M = 5;
    const int Ns[3] = {128, 64, 32};
    const int total = Ns[0] + Ns[1] + Ns[2];
    std::vector<int8_t> w[3];
    std::vector<uint16_t> sc[3];
    std::vector<float> x((size_t)M * K);
    for (int i = 0; i < M * K; i++) x[i] = rnd(i + 6100);
    for (int s = 0; s < 3; s++) {
        w[s].resize((size_t)Ns[s] * K);
        sc[s].resize((size_t)ng * Ns[s]);
        for (size_t i = 0; i < w[s].size(); i++) w[s][i] = (int8_t)((int)((i * 29 + s * 17) % 251) - 125);
        for (int g = 0; g < ng; g++)
            for (int n = 0; n < Ns[s]; n++)
                sc[s][(size_t)g * Ns[s] + n] = ggml_float_to_half(0.003f * (float)((g + n + s) % 7 + 1));
    }
    int8_t * dw[3];
    uint16_t * dsc[3];
    float * dout[3];
    for (int s = 0; s < 3; s++) {
        dw[s] = dev<int8_t>(q, w[s].size());
        dsc[s] = dev<uint16_t>(q, sc[s].size());
        dout[s] = dev<float>(q, (size_t)M * Ns[s]);
        up(q, dw[s], w[s]);
        up(q, dsc[s], sc[s]);
    }
    float * dx = dev<float>(q, x.size());
    up(q, dx, x);
    std::vector<int8_t> xq((size_t)M * K);
    std::vector<uint16_t> asa((size_t)M * ng);
    std::vector<float> xs((size_t)M * ng);
    int8_t * dxq = dev<int8_t>(q, xq.size());
    uint16_t * dasa = dev<uint16_t>(q, asa.size());
    float * dxs = dev<float>(q, xs.size());
    act_quant_grp_run(q, dx, K, M, K, dxq, dasa, dxs);
    std::vector<float> ref[3], got[3];
    for (int s = 0; s < 3; s++) {
        float * ro = dev<float>(q, (size_t)M * Ns[s]);
        nat_gemm_launch(q, 3, nullptr, nullptr, dw[s], dsc[s], nullptr, nullptr, nullptr, nullptr, nullptr, dxq,
                        dasa, dxs, ro, Ns[s], nullptr, 1.0f, M, K, Ns[s]);
        ref[s].resize((size_t)M * Ns[s]);
        got[s].resize((size_t)M * Ns[s]);
        q.memcpy(ref[s].data(), ro, ref[s].size() * sizeof(float)).wait();
        free(ro, q);
    }
    i8_grp_seg seg[3];
    for (int s = 0; s < 3; s++) seg[s] = {dw[s], dsc[s], Ns[s], dout[s], Ns[s], 1.0f, nullptr};
    // Dispatch arms: C2 SG=8, C2 SG=16 (the default) and SG=32 persistent.
    // SG=16 must be bit-identical to SG=8 (same per-group integer dot, same
    // group order per effective lane, same 8-lane reduction tree).
    std::vector<float> base[3];
    for (int arm = 0; arm < 3; arm++) {
        setenv("PF_Q4_VERIFY_C2_MIN_ROWS", arm < 2 ? "1" : "900000", 1);
        setenv("PF_Q4_VERIFY_SG", arm == 0 ? "8" : "16", 1);
        setenv("PF_Q4_VERIFY_GEMV_SLOTS", "3", 1);
        const bool ok = q4_verify_i8_gemv_launch(q, seg, 3, total, dx, K, M, K);
        unsetenv("PF_Q4_VERIFY_GEMV_SLOTS");
        unsetenv("PF_Q4_VERIFY_C2_MIN_ROWS");
        unsetenv("PF_Q4_VERIFY_SG");
        for (int s = 0; s < 3; s++) q.memcpy(got[s].data(), dout[s], got[s].size() * sizeof(float)).wait();
        if (!ok) {
            std::printf("%-40s FAIL (arm%d declined)\n", "q4_verify_gemv M5 3seg", arm);
            g_fail++;
        } else {
            for (int s = 0; s < 3; s++) {
                char nm[48];
                std::snprintf(nm, sizeof(nm), "q4_verify_gemv M5 arm%d seg%d", arm, s);
                check_f32(nm, got[s], ref[s], 5e-4, 1.0);
                if (arm == 0) {
                    base[s] = got[s];
                } else if (arm == 1) {
                    size_t bad = 0;
                    for (size_t i = 0; i < got[s].size(); i++) {
                        if (std::memcmp(&got[s][i], &base[s][i], 4) != 0) bad++;
                    }
                    char nm2[48];
                    std::snprintf(nm2, sizeof(nm2), "q4_verify_gemv SG16==SG8 seg%d", s);
                    std::printf("%-40s %s\n", nm2, bad == 0 ? "OK" : "FAIL");
                    if (bad != 0) g_fail++;
                }
            }
        }
    }
    const bool dec1 = !q4_verify_i8_gemv_launch(q, seg, 3, total, dx, K, 1, K);
    const bool dec2 = !q4_verify_i8_gemv_launch(q, seg, 3, total + 1, dx, K, M, K);
    std::printf("%-40s %s\n", "q4_verify_gemv decline", (dec1 && dec2) ? "OK" : "FAIL");
    if (!(dec1 && dec2)) g_fail++;
    // M=16 (the 16-position prompt staging batch): SG=16 must stay
    // bit-identical to SG=8 and match the nat_gemm reference.
    {
        const int M16 = 16;
        std::vector<float> x16((size_t)M16 * K);
        for (int i = 0; i < M16 * K; i++) x16[i] = rnd(i + 6700);
        float * dx16 = dev<float>(q, x16.size());
        up(q, dx16, x16);
        std::vector<int8_t> xq16((size_t)M16 * K);
        std::vector<uint16_t> asa16((size_t)M16 * ng);
        std::vector<float> xs16((size_t)M16 * ng);
        int8_t * dxq16 = dev<int8_t>(q, xq16.size());
        uint16_t * dasa16 = dev<uint16_t>(q, asa16.size());
        float * dxs16 = dev<float>(q, xs16.size());
        act_quant_grp_run(q, dx16, K, M16, K, dxq16, dasa16, dxs16);
        float * dout16[3];
        std::vector<float> ref16[3], got16[3];
        i8_grp_seg seg16[3];
        for (int s = 0; s < 3; s++) {
            dout16[s] = dev<float>(q, (size_t)M16 * Ns[s]);
            float * ro = dev<float>(q, (size_t)M16 * Ns[s]);
            nat_gemm_launch(q, 3, nullptr, nullptr, dw[s], dsc[s], nullptr, nullptr, nullptr, nullptr, nullptr, dxq16,
                            dasa16, dxs16, ro, Ns[s], nullptr, 1.0f, M16, K, Ns[s]);
            ref16[s].resize((size_t)M16 * Ns[s]);
            got16[s].resize((size_t)M16 * Ns[s]);
            q.memcpy(ref16[s].data(), ro, ref16[s].size() * sizeof(float)).wait();
            free(ro, q);
            seg16[s] = {dw[s], dsc[s], Ns[s], dout16[s], Ns[s], 1.0f, nullptr};
        }
        std::vector<float> base16[3];
        for (int arm = 0; arm < 2; arm++) {
            setenv("PF_Q4_VERIFY_SG", arm == 0 ? "8" : "16", 1);
            setenv("PF_Q4_VERIFY_C2_MIN_ROWS", "1", 1);
            const bool ok = q4_verify_i8_gemv_launch(q, seg16, 3, total, dx16, K, M16, K);
            unsetenv("PF_Q4_VERIFY_SG");
            unsetenv("PF_Q4_VERIFY_C2_MIN_ROWS");
            for (int s = 0; s < 3; s++) q.memcpy(got16[s].data(), dout16[s], got16[s].size() * sizeof(float)).wait();
            if (!ok) {
                fail("q4_verify_gemv M16", "declined");
                continue;
            }
            for (int s = 0; s < 3; s++) {
                char nm[48];
                std::snprintf(nm, sizeof(nm), "q4_verify_gemv M16 arm%d seg%d", arm, s);
                check_f32(nm, got16[s], ref16[s], 5e-4, 1.0);
                if (arm == 0) {
                    base16[s] = got16[s];
                } else {
                    size_t bad = 0;
                    for (size_t i = 0; i < got16[s].size(); i++) {
                        if (std::memcmp(&got16[s][i], &base16[s][i], 4) != 0) bad++;
                    }
                    char nm2[48];
                    std::snprintf(nm2, sizeof(nm2), "q4_verify_gemv M16 SG16==SG8 seg%d", s);
                    std::printf("%-40s %s\n", nm2, bad == 0 ? "OK" : "FAIL");
                    if (bad != 0) g_fail++;
                }
            }
        }
        for (int s = 0; s < 3; s++) free(dout16[s], q);
        free(dx16, q);
        free(dxq16, q);
        free(dasa16, q);
        free(dxs16, q);
    }
    for (int s = 0; s < 3; s++) {
        free(dw[s], q);
        free(dsc[s], q);
        free(dout[s], q);
    }
    free(dx, q);
    free(dxq, q);
    free(dasa, q);
    free(dxs, q);
}

// Shared-embedding NextN input batch (q4_mtp_eh_batch_launch): the compact
// [T][n_embd] enorm + [T*hc][n_embd] hnorm rows, quantized by
// q4_mtp_eh_quant_launch and projected by the compact kernel, must produce
// bit-identical output to the verify GEMV (SG=16, C=2) over the materialized
// [T*hc][2*n_embd] cat rows in 2-token groups (the draft committer's old path)
// for every supported T, including odd T and the M=64 T=16 ceiling.
static void test_q4_mtp_eh_batch(queue & q) {
    const int hc = 4, n_embd = 2048, K = 2 * n_embd, ng = K / 32, ngh = n_embd / 32, N = 16;
    std::vector<int8_t> w((size_t)N * K);
    std::vector<uint16_t> wsc((size_t)ng * N);
    for (size_t i = 0; i < w.size(); i++) w[i] = (int8_t)((int)((i * 37 + 11) % 251) - 125);
    for (int g = 0; g < ng; g++)
        for (int n = 0; n < N; n++) wsc[(size_t)g * N + n] = ggml_float_to_half(0.003f * (float)((g * 3 + n) % 7 + 1));
    int8_t * dw = dev<int8_t>(q, w.size());
    uint16_t * dwsc = dev<uint16_t>(q, wsc.size());
    up(q, dw, w);
    up(q, dwsc, wsc);
    for (int T : {1, 2, 5, 8, 16}) {
        const int M = T * hc;
        std::vector<float> emb((size_t)T * n_embd), hp((size_t)M * n_embd);
        for (size_t i = 0; i < emb.size(); i++) emb[i] = rnd((int)i + 7100 + T);
        for (size_t i = 0; i < hp.size(); i++) hp[i] = rnd((int)i + 7200 + T * 13);
        std::vector<float> cat((size_t)M * K);
        for (int t = 0; t < T; t++)
            for (int s = 0; s < hc; s++) {
                const int m = t * hc + s;
                std::memcpy(&cat[(size_t)m * K], &emb[(size_t)t * n_embd], (size_t)n_embd * sizeof(float));
                std::memcpy(&cat[(size_t)m * K + n_embd], &hp[(size_t)m * n_embd], (size_t)n_embd * sizeof(float));
            }
        float * dcat = dev<float>(q, cat.size());
        float * demb = dev<float>(q, emb.size());
        float * dhp = dev<float>(q, hp.size());
        up(q, dcat, cat);
        up(q, demb, emb);
        up(q, dhp, hp);
        std::vector<int8_t> xq_e((size_t)T * n_embd), xq_h((size_t)M * n_embd);
        std::vector<uint16_t> asa_e((size_t)T * ngh), asa_h((size_t)M * ngh);
        int8_t * dxq_e = dev<int8_t>(q, xq_e.size()), * dxq_h = dev<int8_t>(q, xq_h.size());
        uint16_t * dasa_e = dev<uint16_t>(q, asa_e.size()), * dasa_h = dev<uint16_t>(q, asa_h.size());
        const bool qok = q4_mtp_eh_quant_launch(q, demb, n_embd, T, n_embd, dxq_e, dasa_e)
                         && q4_mtp_eh_quant_launch(q, dhp, n_embd, M, n_embd, dxq_h, dasa_h);
        float * dref = dev<float>(q, (size_t)M * N);
        float * dgot = dev<float>(q, (size_t)M * N);
        setenv("PF_Q4_VERIFY_SG", "16", 1);
        setenv("PF_Q4_VERIFY_C2_MIN_ROWS", "1", 1);
        bool ref_ok = true;
        for (int t0 = 0; t0 < T; t0 += 2) {
            const int mrows = std::min(2, T - t0) * hc;
            i8_grp_seg seg{};
            seg.w8 = dw;
            seg.wsc = dwsc;
            seg.n_rows = N;
            seg.out = dref + (size_t)t0 * (size_t)hc * (size_t)N;
            seg.out_stride = N;
            seg.alpha = 1.0f;
            ref_ok = ref_ok
                     && q4_verify_i8_gemv_launch(q, &seg, 1, N, dcat + (size_t)t0 * (size_t)hc * (size_t)K, K, mrows,
                                                 K);
        }
        unsetenv("PF_Q4_VERIFY_SG");
        unsetenv("PF_Q4_VERIFY_C2_MIN_ROWS");
        const bool ok = qok && q4_mtp_eh_batch_launch(q, dw, dwsc, N, n_embd, hc, T, dxq_e, dasa_e, dxq_h, dasa_h,
                                                      dgot, N);
        std::vector<float> ref((size_t)M * N), got((size_t)M * N);
        dn(q, ref, dref);
        dn(q, got, dgot);
        size_t bad = 0;
        if (ok && ref_ok) {
            for (size_t i = 0; i < ref.size(); i++) {
                if (std::memcmp(&ref[i], &got[i], 4) != 0) bad++;
            }
        }
        char nm[64];
        std::snprintf(nm, sizeof(nm), "q4_mtp_eh_batch T=%d M=%d", T, M);
        std::printf("%-40s n=%-6zu %s\n", nm, ref.size(),
                    (!ok || !ref_ok) ? "FAIL (declined)" : (bad == 0 ? "OK (bit-exact interface)" : "FAIL"));
        if (!ok || !ref_ok || bad != 0) g_fail++;
        free(dcat, q); free(demb, q); free(dhp, q);
        free(dxq_e, q); free(dxq_h, q); free(dasa_e, q); free(dasa_h, q);
        free(dref, q); free(dgot, q);
    }
    float dummy = 0.f;
    const bool dec1 = !q4_mtp_eh_batch_launch(q, dw, dwsc, N, n_embd, 3, 2, nullptr, nullptr, nullptr, nullptr,
                                              &dummy, N);
    const bool dec2 = !q4_mtp_eh_batch_launch(q, dw, dwsc, N, n_embd, hc, 17, nullptr, nullptr, nullptr, nullptr,
                                              &dummy, N);
    const bool dec3 = !q4_mtp_eh_batch_launch(q, dw, dwsc, N, 1024, hc, 2, nullptr, nullptr, nullptr, nullptr,
                                              &dummy, N);
    const bool dec4 = !q4_mtp_eh_quant_launch(q, nullptr, 8, 1, 8, nullptr, nullptr);
    const bool dec5 = !q4_mtp_eh_quant_launch(q, &dummy, 8, 1, 7, nullptr, nullptr);
    std::printf("%-40s %s\n", "q4_mtp_eh_batch/quant decline",
                (dec1 && dec2 && dec3 && dec4 && dec5) ? "OK" : "FAIL");
    if (!(dec1 && dec2 && dec3 && dec4 && dec5)) g_fail++;
    free(dw, q);
    free(dwsc, q);
}

static void verify_gdn_run(queue & q, int M, const char * tag) {
    const int hd = 128, n_kv = 1, n_heads = 2, conv_dim = 2 * n_kv * hd + n_heads * hd;
    const int gate_rows = n_heads * hd, K = 256, ng = K / 32, tpb = 32, slot = 1, n_slots = 2;
    const float eps = 1e-6f, scale = 1.0f / std::sqrt((float)hd);
    const int dt_rows = n_heads;
    auto make_w = [&](int N, int tag, std::vector<int8_t> & w, std::vector<uint16_t> & sc) {
        w.resize((size_t)N * K);
        for (size_t i = 0; i < w.size(); i++) w[i] = (int8_t)((int)((i * 41 + (i >> 3) * 13 + 7 + tag * 11) % 255) - 127);
        sc.resize((size_t)ng * N);
        for (int g = 0; g < ng; g++)
            for (int n = 0; n < N; n++) sc[(size_t)g * N + n] = ggml_float_to_half(0.0025f * (float)((g + n + tag) % 5 + 1));
    };
    std::vector<int8_t> w0, w1, w2, w3;
    std::vector<uint16_t> sc0, sc1, sc2, sc3;
    make_w(conv_dim, 0, w0, sc0);
    make_w(gate_rows, 1, w1, sc1);
    make_w(dt_rows, 2, w2, sc2);
    make_w(dt_rows, 3, w3, sc3);
    const size_t xsz = (size_t)M * K;
    std::vector<float> x(xsz), cw((size_t)4 * conv_dim), cst0((size_t)n_slots * 3 * conv_dim);
    for (size_t i = 0; i < xsz; i++) x[i] = rnd((int)i + 6200);
    for (size_t i = 0; i < cw.size(); i++) cw[i] = rnd((int)i + 6300) * 0.1f;
    for (size_t i = 0; i < cst0.size(); i++) cst0[i] = rnd((int)i + 6400) * 0.1f;
    std::vector<float> dtb(n_heads), ssm_a(n_heads);
    for (int h = 0; h < n_heads; h++) {
        dtb[h] = rnd(6500 + h) * 0.1f;
        ssm_a[h] = -0.15f - 0.05f * h;
    }
    const size_t gdn_per = (size_t)n_heads * hd * hd;
    const size_t conv_per = (size_t)3 * conv_dim;
    const size_t per = gdn_per + conv_per;
    std::vector<float> st0((size_t)n_slots * gdn_per), hist0((size_t)M * per, -77.f);
    for (size_t i = 0; i < st0.size(); i++) st0[i] = rnd((int)i + 6600) * 0.01f;
    step_info info{};
    info.n_rows = 1;
    info.n_real = M;
    info.tpb = tpb;
    info.pos[0] = 11;
    info.slot[0] = slot;
    info.active[0] = 1;
    info.n_real_row[0] = M;
    info.pc_active = 1;
    info.mtp_dt = 1;
    info.mtp_dry = 0;
    for (int i = 0; i < kPcMapLen; i++) info.pc_row_slot[i] = -1;
    for (int t = 0; t < M - 1; t++) info.pc_row_slot[t] = t;

    int8_t * dw0 = dev<int8_t>(q, w0.size()), *dw1 = dev<int8_t>(q, w1.size());
    int8_t * dw2 = dev<int8_t>(q, w2.size()), *dw3 = dev<int8_t>(q, w3.size());
    uint16_t * dsc0 = dev<uint16_t>(q, sc0.size()), *dsc1 = dev<uint16_t>(q, sc1.size());
    uint16_t * dsc2 = dev<uint16_t>(q, sc2.size()), *dsc3 = dev<uint16_t>(q, sc3.size());
    float * dx = dev<float>(q, x.size());
    float * dcw = dev<float>(q, cw.size());
    float * dd = dev<float>(q, dtb.size()), * da = dev<float>(q, ssm_a.size());
    up(q, dw0, w0); up(q, dw1, w1); up(q, dw2, w2); up(q, dw3, w3);
    up(q, dsc0, sc0); up(q, dsc1, sc1); up(q, dsc2, sc2); up(q, dsc3, sc3);
    up(q, dx, x); up(q, dcw, cw); up(q, dd, dtb); up(q, da, ssm_a);
    step_info * dinfo = dev<step_info>(q, 1);
    up(q, dinfo, {info});

    const size_t qkv_sz = (size_t)M * conv_dim, z_sz = (size_t)M * gate_rows, ab_sz = (size_t)M * dt_rows;
    const size_t att_sz = (size_t)M * n_heads * hd;
    struct out {
        float * qkv, * z, * b, * a, * co, * cs, * pbt, * pgn, * qs, * st, * att, * hist;
    };
    auto mk = [&](out & o) {
        o.qkv = dev<float>(q, qkv_sz);
        o.z = dev<float>(q, z_sz);
        o.b = dev<float>(q, ab_sz);
        o.a = dev<float>(q, ab_sz);
        o.co = dev<float>(q, qkv_sz);
        o.cs = dev<float>(q, cst0.size());
        o.pbt = dev<float>(q, ab_sz);
        o.pgn = dev<float>(q, ab_sz);
        o.qs = dev<float>(q, qkv_sz);
        o.st = dev<float>(q, st0.size());
        o.att = dev<float>(q, att_sz);
        o.hist = dev<float>(q, hist0.size());
        up(q, o.cs, cst0);
        up(q, o.st, st0);
        up(q, o.hist, hist0);
    };
    out rf{}, gt{};
    mk(rf); mk(gt);

    // ---- reference path -------------------------------------------------
    for (int r = 0; r < M; r++) {
        i8_grp_seg rs[4] = {{dw0, dsc0, conv_dim, rf.qkv + (size_t)r * conv_dim, conv_dim, 1.f, nullptr},
                            {dw1, dsc1, gate_rows, rf.z + (size_t)r * gate_rows, gate_rows, 1.f, nullptr},
                            {dw2, dsc2, dt_rows, rf.b + (size_t)r * dt_rows, dt_rows, 1.f, nullptr},
                            {dw3, dsc3, dt_rows, rf.a + (size_t)r * dt_rows, dt_rows, 1.f, nullptr}};
        i8_grp_quant_gemv_fast_launch(q, rs, 4, conv_dim + gate_rows + 2 * dt_rows, dx + (size_t)r * K, nullptr, K);
    }
    float * rco_norm = dev<float>(q, qkv_sz);
    float * rco_pre = dev<float>(q, qkv_sz);
    float * rcs_pre = dev<float>(q, cst0.size());
    up(q, rcs_pre, cst0);
    gdn_conv_launch(q, rf.qkv, rcs_pre, dcw, rco_norm, dinfo, conv_dim, 4, hd, n_kv, eps, 1, M, 0, tpb, true, false,
                    {}, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    gdn_conv_launch(q, rf.qkv, rcs_pre, dcw, rco_pre, dinfo, conv_dim, 4, hd, 0, eps, 1, M, 0, tpb, true, false,
                    {}, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    conv_state_update_launch(q, rf.qkv, rf.cs, dinfo, conv_dim, 4, 1, 0, tpb, M, true, {});
    pc_snap sp_ref{};
    sp_ref.base = rf.hist;
    sp_ref.stride = (int64_t)per;
    sp_ref.layer_off = 0;
    sp_ref.gdn_per = (int32_t)gdn_per;
    sp_ref.conv_per = (int32_t)conv_per;
    sp_ref.cap_floats = (int64_t)M * (int64_t)per;
    up(q, rf.st, st0);
    up(q, rf.hist, hist0);
    gdn_launch(q, rco_norm, rf.a, dd, da, rf.b, rf.st, rf.att, dinfo, hd, n_kv, n_heads, conv_dim, scale, n_slots,
               1, 0, tpb, M, sp_ref, nullptr, nullptr, false, eps);
    // Reference coefficient precompute: the pre kernel computes bt/g from the
    // same formulas (gdn_head_coeffs); compare against a tiny recurrence result
    // rather than a separate kernel (the state/attn equality already pins it).

    // ---- fused path -----------------------------------------------------
    i8_grp_seg fs[4] = {{dw0, dsc0, conv_dim, gt.qkv, conv_dim, 1.f, nullptr},
                        {dw1, dsc1, gate_rows, gt.z, gate_rows, 1.f, nullptr},
                        {dw2, dsc2, dt_rows, gt.b, dt_rows, 1.f, nullptr},
                        {dw3, dsc3, dt_rows, gt.a, dt_rows, 1.f, nullptr}};
    pc_snap sp_got{};
    sp_got.base = gt.hist;
    sp_got.stride = (int64_t)per;
    sp_got.layer_off = 0;
    sp_got.gdn_per = (int32_t)gdn_per;
    sp_got.conv_per = (int32_t)conv_per;
    sp_got.cap_floats = (int64_t)M * (int64_t)per;
    setenv("PF_Q4_GDN_VERIFY_SLOTS", "4", 1);
    const bool pre_ok = q4_gdn_verify_pre_launch(q, fs, dx, M, K, dinfo, gt.cs, dcw, gt.co, conv_dim, sp_got, dd, da,
                                                 gt.pbt, gt.pgn, gt.qs, n_kv, eps);
    unsetenv("PF_Q4_GDN_VERIFY_SLOTS");
    const bool rec_ok = gdn_verify_recur_launch(q, gt.co, gt.pbt, gt.pgn, gt.st, gt.att, dinfo, hd, n_kv, n_heads,
                                                conv_dim, scale, 1, tpb, sp_got, false, eps, M);
    q.wait();

    auto fetch = [&](std::vector<float> & h, const float * d, size_t n) {
        h.resize(n);
        q.memcpy(h.data(), d, n * sizeof(float)).wait();
    };
    auto cmp = [&](const char * nm, std::vector<float> & a, std::vector<float> & b, double tol) {
        if (!pre_ok || !rec_ok) {
            std::printf("%-40s FAIL (pre=%d rec=%d)\n", nm, (int)pre_ok, (int)rec_ok);
            g_fail++;
            return;
        }
        double maxd = 0, maxv = 0;
        for (size_t i = 0; i < a.size(); i++) {
            maxd = std::max(maxd, (double)std::fabs(a[i] - b[i]));
            maxv = std::max(maxv, (double)std::fabs(b[i]));
        }
        const bool ok = maxd <= tol * std::max(1.0, maxv);
        std::printf("%-40s n=%-6zu max|exp|=%.4f max|diff|=%.3e %s\n", nm, a.size(), maxv, maxd, ok ? "OK" : "FAIL");
        if (!ok) g_fail++;
    };
    std::vector<float> hr, hg;
    fetch(hr, rf.qkv, qkv_sz); fetch(hg, gt.qkv, qkv_sz);
    {
        char nm[64]; std::snprintf(nm, sizeof(nm), "verify_gdn %s qkv", tag); cmp(nm, hg, hr, 5e-4);
    }
    fetch(hr, rf.z, z_sz); fetch(hg, gt.z, z_sz);
    { char nm[64]; std::snprintf(nm, sizeof(nm), "verify_gdn %s gate", tag); cmp(nm, hg, hr, 5e-4); }
    fetch(hr, rf.b, ab_sz); fetch(hg, gt.b, ab_sz);
    { char nm[64]; std::snprintf(nm, sizeof(nm), "verify_gdn %s beta", tag); cmp(nm, hg, hr, 5e-4); }
    fetch(hr, rf.a, ab_sz); fetch(hg, gt.a, ab_sz);
    { char nm[64]; std::snprintf(nm, sizeof(nm), "verify_gdn %s alpha", tag); cmp(nm, hg, hr, 5e-4); }
    fetch(hr, rco_norm, qkv_sz); fetch(hg, gt.co, qkv_sz);
    { char nm[64]; std::snprintf(nm, sizeof(nm), "verify_gdn %s convout", tag); cmp(nm, hg, hr, 5e-4); }
    fetch(hr, rf.cs, cst0.size()); fetch(hg, gt.cs, cst0.size());
    { char nm[64]; std::snprintf(nm, sizeof(nm), "verify_gdn %s conv_state", tag); cmp(nm, hg, hr, 5e-4); }
    fetch(hr, rf.st, st0.size()); fetch(hg, gt.st, st0.size());
    { char nm[64]; std::snprintf(nm, sizeof(nm), "verify_gdn %s recur state", tag); cmp(nm, hg, hr, 5e-4); }
    fetch(hr, rf.att, att_sz); fetch(hg, gt.att, att_sz);
    { char nm[64]; std::snprintf(nm, sizeof(nm), "verify_gdn %s recur attn", tag); cmp(nm, hg, hr, 5e-4); }
    fetch(hr, rf.hist, hist0.size()); fetch(hg, gt.hist, hist0.size());
    { char nm[64]; std::snprintf(nm, sizeof(nm), "verify_gdn %s snapshots", tag); cmp(nm, hg, hr, 5e-4); }
    fetch(hr, gt.qkv, qkv_sz); fetch(hg, gt.qs, qkv_sz);
    { char nm[64]; std::snprintf(nm, sizeof(nm), "verify_gdn %s qsave", tag); cmp(nm, hg, hr, 0.0); }
    // The rollback snapshot is written for t < M-1 only: its last token slot
    // stays at the sentinel.
    if (M >= 2) {
        std::vector<float> hh;
        fetch(hh, gt.hist, hist0.size());
        bool sentinel_ok = true;
        for (size_t i = (size_t)(M - 1) * per; i < (size_t)M * per; i++) {
            if (hh[i] != -77.f) sentinel_ok = false;
        }
        std::printf("%-40s %s\n", "verify_gdn last snapshot skipped", sentinel_ok ? "OK" : "FAIL");
        if (!sentinel_ok) g_fail++;
    }
    free(dw0, q); free(dw1, q); free(dw2, q); free(dw3, q);
    free(dsc0, q); free(dsc1, q); free(dsc2, q); free(dsc3, q);
    free(dx, q); free(dcw, q); free(dd, q); free(da, q); free(dinfo, q);
    free(rco_norm, q); free(rco_pre, q); free(rcs_pre, q);
    for (out * o : {&rf, &gt}) {
        free(o->qkv, q); free(o->z, q); free(o->b, q); free(o->a, q); free(o->co, q); free(o->cs, q);
        free(o->pbt, q); free(o->pgn, q); free(o->qs, q); free(o->st, q); free(o->att, q); free(o->hist, q);
    }
    (void)tag;
}

static void test_q4_gdn_verify(queue & q) {
    for (int sg : {8, 16}) {
        setenv("PF_Q4_VERIFY_SG", sg == 16 ? "16" : "8", 1);
        const char * t5 = sg == 16 ? "M5sg16" : "M5sg8";
        const char * t2 = sg == 16 ? "M2sg16" : "M2sg8";
        verify_gdn_run(q, 5, t5);
        verify_gdn_run(q, 2, t2);
    }
    unsetenv("PF_Q4_VERIFY_SG");
}

static void test_q4_gdn_norm_rows(queue & q) {
    const int n_heads = 2, head_dim = 64, K = n_heads * head_dim, ng = K / 32, M = 5, N = 64;
    const float eps = 1e-6f;
    std::vector<float> attn((size_t)M * K), z((size_t)M * K), wnorm(head_dim), merged((size_t)M * K);
    std::vector<int8_t> w((size_t)N * K);
    std::vector<uint16_t> sc((size_t)ng * N);
    for (int i = 0; i < M * K; i++) { attn[i] = rnd(i + 6700); z[i] = rnd(i + 6800); }
    for (int i = 0; i < head_dim; i++) wnorm[i] = 0.5f + 0.25f * (float)(i % 3);
    for (size_t i = 0; i < w.size(); i++) w[i] = (int8_t)((int)((i * 31 + 5) % 253) - 126);
    for (int g = 0; g < ng; g++)
        for (int n = 0; n < N; n++) sc[(size_t)g * N + n] = ggml_float_to_half(0.003f * (float)((g + n) % 4 + 1));
    float * da = dev<float>(q, attn.size()), *dz = dev<float>(q, z.size());
    float * dwn = dev<float>(q, wnorm.size()), *dm = dev<float>(q, merged.size());
    int8_t * dw = dev<int8_t>(q, w.size());
    uint16_t * dsc = dev<uint16_t>(q, sc.size());
    up(q, da, attn); up(q, dz, z); up(q, dwn, wnorm); up(q, dw, w); up(q, dsc, sc);
    step_info info{};
    info.n_rows = 1; info.n_real = M; info.tpb = 32; info.pos[0] = 0; info.active[0] = 1; info.n_real_row[0] = M;
    step_info * dinfo = dev<step_info>(q, 1);
    up(q, dinfo, {info});
    gated_norm_launch(q, da, dz, dwn, dm, dinfo, n_heads, head_dim, eps, 1, M, 0, true);
    int8_t * dxq = dev<int8_t>(q, (size_t)M * K);
    uint16_t * dasa = dev<uint16_t>(q, (size_t)M * ng);
    float * dxs = dev<float>(q, (size_t)M * ng);
    act_quant_grp_run(q, dm, K, M, K, dxq, dasa, dxs);
    float * dref = dev<float>(q, (size_t)M * N);
    nat_gemm_launch(q, 3, nullptr, nullptr, dw, dsc, nullptr, nullptr, nullptr, nullptr, nullptr, dxq, dasa, dxs,
                    dref, N, nullptr, 1.0f, M, K, N);
    float * dgot = dev<float>(q, (size_t)M * N);
    int8_t * dxq_tmp = dev<int8_t>(q, (size_t)M * K);
    uint16_t * dasa_tmp = dev<uint16_t>(q, (size_t)M * ng);
    i8_grp_seg seg{dw, dsc, N, dgot, N, 1.0f, nullptr};
    std::vector<float> hr, hg;
    hr.resize((size_t)M * N); hg.resize((size_t)M * N);
    q.memcpy(hr.data(), dref, hr.size() * sizeof(float)).wait();
    for (int arm = 0; arm < 2; arm++) {
        const bool ok = q4_gdn_norm_quant_gemv_rows_launch(q, seg, da, dz, dwn, n_heads, head_dim, eps, true, M, K,
                                                           arm == 0 ? nullptr : dxq_tmp,
                                                           arm == 0 ? nullptr : dasa_tmp);
        q.memcpy(hg.data(), dgot, hg.size() * sizeof(float)).wait();
        if (!ok) {
            std::printf("%-40s FAIL (arm%d declined)\n", "q4_gdn_norm_rows M5", arm);
            g_fail++;
        } else {
            char nm[48];
            std::snprintf(nm, sizeof(nm), "q4_gdn_norm_rows M5 arm%d", arm);
            check_f32(nm, hg, hr, 5e-4, 1.0);
        }
    }
    free(da, q); free(dz, q); free(dwn, q); free(dm, q); free(dw, q); free(dsc, q);
    free(dinfo, q); free(dxq, q); free(dasa, q); free(dxs, q); free(dref, q); free(dgot, q);
    free(dxq_tmp, q); free(dasa_tmp, q);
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
        test_i8_shared_fast(q);
        test_expand_cache(q);
        test_q4_mixer_gdn(q);
        test_q4_gdn_conv_gemv(q);
        test_q4_gdn_mega(q);
        test_q4_verify_gemv(q);
        test_q4_mtp_eh_batch(q);
        test_q4_gdn_verify(q);
        test_q4_gdn_norm_rows(q);
        test_qk_norm_split(q);
        test_attn_combine_fast(q);
        test_gdn_shared_qk(q);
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
