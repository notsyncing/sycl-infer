// Model-free GPU unit tests for the exact Q2_0 store (through gemm_w2 / the
// w2 GEMV) and the BF16 store's M=1 GEMV.  References use the library's own
// dequantize_row for types 42 and 30, so a packing or lane-mapping regression
// cannot hide behind a model-level logit comparison.
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>

#include "kernels.h"
#include "quant.h"
#include "w4.h"
#include "dnnl_gemm.h"

using namespace si;
using namespace sycl;

static int g_fail = 0;
static void fail(const char * name, const char * what) {
    std::printf("%-34s FAIL (%s)\n", name, what);
    g_fail++;
}
static void check(const char * name, const std::vector<float> & got, const std::vector<float> & exp, double tol) {
    if (got.size() != exp.size()) {
        fail(name, "size");
        return;
    }
    double maxd = 0, maxv = 0;
    for (size_t i = 0; i < got.size(); i++) {
        maxd = std::max(maxd, (double)std::fabs(got[i] - exp[i]));
        maxv = std::max(maxv, (double)std::fabs(exp[i]));
    }
    const bool ok = maxd <= tol * std::max(1.0, maxv);
    std::printf("%-34s n=%-5zu max|exp|=%.4f max|diff|=%.3e %s\n", name, got.size(), maxv, maxd, ok ? "OK" : "FAIL");
    if (!ok) {
        g_fail++;
    }
}
static float rnd(int i, float scale = 2.f) {
    const unsigned h = (unsigned)(i * 2654435761u + 1013904223u);
    return ((float)((h >> 8) & 0xffff) / 32768.f - 1.f) * scale;
}

static void make_q20(std::vector<uint8_t> & h, int K, int N) {
    const int nb = K / QK2_0;
    h.assign((size_t)N * nb * sizeof(block_q2_0), 0);
    for (int n = 0; n < N; n++) {
        for (int b = 0; b < nb; b++) {
            block_q2_0 blk;
            blk.d = (uint16_t)(0x3400 + ((n * 5 + b * 3) & 0x3ff));
            for (int i = 0; i < QK2_0 / 4; i++) {
                blk.qs[i] = (uint8_t)(n * 31 + b * 17 + i * 7);
            }
            std::memcpy(h.data() + ((size_t)n * nb + b) * sizeof(block_q2_0), &blk, sizeof(blk));
        }
    }
}

// xq is an exact int8 grid; asa = 1/16 (an exact power of two) so the kernel's
// dequantized activation is bit-identical to the reference's.
static void make_act(std::vector<int8_t> & xq, std::vector<uint16_t> & asa, std::vector<float> & xs, int K) {
    const int ng = K / kW4Group;
    xq.assign((size_t)K, 0);
    asa.assign((size_t)ng, ggml_float_to_half(1.f / 16.f));
    xs.assign((size_t)ng, 0.f);
    for (int g = 0; g < ng; g++) {
        float s = 0.f;
        for (int j = 0; j < kW4Group; j++) {
            const int v = (int)(rnd(g * 32 + j, 6.f) * 8.f);
            xq[(size_t)g * 32 + j] = (int8_t)v;
            s += (float)v;
        }
        xs[g] = s;
    }
}

static void q20_reference(const std::vector<uint8_t> & h, const std::vector<int8_t> & xq, int K, int N,
                          std::vector<float> & out) {
    std::vector<float> w((size_t)K);
    out.assign((size_t)N, 0.f);
    for (int n = 0; n < N; n++) {
        dequantize_row(42, h.data() + (size_t)n * quant_row_bytes(42, K), w.data(), K);
        double s = 0;
        for (int k = 0; k < K; k++) {
            s += (double)w[k] * (0.0625 * (double)xq[k]);
        }
        out[n] = (float)s;
    }
}

static void test_q20_w2(queue & q, int K, int N) {
    char name[64];
    std::snprintf(name, sizeof(name), "w2_gemv q20 K=%d N=%d", K, N);
    std::vector<uint8_t> h;
    make_q20(h, K, N);
    w2t w;
    if (!q20_pack(h.data(), K, N, w)) {
        fail(name, "q20_pack false");
        return;
    }
    std::vector<int8_t> xq;
    std::vector<uint16_t> asa;
    std::vector<float> xs;
    make_act(xq, asa, xs, K);
    uint8_t * dv = malloc_device<uint8_t>(w.vals.size(), q);
    uint16_t * ds = malloc_device<uint16_t>(w.scale.size(), q);
    uint16_t * doff = malloc_device<uint16_t>(w.off.size(), q);
    int8_t * dx = malloc_device<int8_t>(xq.size(), q);
    uint16_t * da = malloc_device<uint16_t>(asa.size(), q);
    float * dxs = malloc_device<float>(xs.size(), q);
    float * dy = malloc_device<float>((size_t)N, q);
    q.memcpy(dv, w.vals.data(), w.vals.size()).wait();
    q.memcpy(ds, w.scale.data(), w.scale.size() * 2).wait();
    q.memcpy(doff, w.off.data(), w.off.size() * 2).wait();
    q.memcpy(dx, xq.data(), xq.size()).wait();
    q.memcpy(da, asa.data(), asa.size() * 2).wait();
    q.memcpy(dxs, xs.data(), xs.size() * 4).wait();
    w2_gemv_launch(q, dv, ds, doff, dx, da, dxs, dy, N, nullptr, 1.f, K, N);
    std::vector<float> got((size_t)N), exp;
    q.memcpy(got.data(), dy, got.size() * 4).wait();
    q20_reference(h, xq, K, N, exp);
    check(name, got, exp, 2e-5);
    free(dv, q); free(ds, q); free(doff, q); free(dx, q); free(da, q); free(dxs, q); free(dy, q);
}

static void test_q20_gemm_w2(queue & q, int K, int N) {
    char name[64];
    std::snprintf(name, sizeof(name), "gemm_w2 q20 K=%d N=%d", K, N);
    std::vector<uint8_t> h;
    make_q20(h, K, N);
    dnnl_gemm g(q, 1, K);
    const void * key = h.data();
    if (!g.add_weight_w2(key, h.data(), 42, K, N) || !g.has_weight_q20(key)) {
        fail(name, "add_weight_w2/has_weight_q20 false");
        return;
    }
    std::vector<int8_t> xq;
    std::vector<uint16_t> asa;
    std::vector<float> xs;
    make_act(xq, asa, xs, K);
    int8_t * dx = malloc_device<int8_t>(xq.size(), q);
    uint16_t * da = malloc_device<uint16_t>(asa.size(), q);
    float * dxs = malloc_device<float>(xs.size(), q);
    float * dy = malloc_device<float>((size_t)N, q);
    q.memcpy(dx, xq.data(), xq.size()).wait();
    q.memcpy(da, asa.data(), asa.size() * 2).wait();
    q.memcpy(dxs, xs.data(), xs.size() * 4).wait();
    // quantize_gathered injects an exact int8 view (linear gather of one row).
    act_view v = g.quantize_gathered(dx, da, dxs, nullptr, 0, 1, 0, 1, K);
    if (!v.valid() || !g.gemm_w2(v, key, nullptr, 1.f, 1, K, dy, N)) {
        fail(name, "view/gemm_w2 false");
        free(dx, q); free(da, q); free(dxs, q); free(dy, q);
        return;
    }
    std::vector<float> got((size_t)N), exp;
    q.memcpy(got.data(), dy, got.size() * 4).wait();
    q20_reference(h, xq, K, N, exp);
    check(name, got, exp, 5e-5);
    free(dx, q); free(da, q); free(dxs, q); free(dy, q);
}

static void make_bf16(std::vector<uint16_t> & h, int K, int N) {
    const float vals[] = {1.f, -2.f, 0.5f, 3.f, 0.125f, -7.f, 1024.f, 0.00390625f, 256.f, -0.75f};
    const int nv = (int)(sizeof(vals) / sizeof(vals[0]));
    h.assign((size_t)K * N, 0);
    for (int n = 0; n < N; n++) {
        for (int k = 0; k < K; k++) {
            uint32_t fb;
            const float f = vals[(k + n * 3) % nv];
            std::memcpy(&fb, &f, 4);
            h[(size_t)n * K + k] = (uint16_t)(fb >> 16);
        }
    }
}

static void test_bf16_gemv(queue & q, int K, int N, bool act_up) {
    char name[64];
    std::snprintf(name, sizeof(name), "bf16_gemv K=%d N=%d up=%d", K, N, (int)act_up);
    std::vector<uint16_t> h;
    make_bf16(h, K, N);
    bf16t b;
    if (!bf16_pack(h.data(), K, N, b)) {
        fail(name, "bf16_pack false");
        return;
    }
    std::vector<float> x((size_t)K), up((size_t)K);
    for (int k = 0; k < K; k++) {
        x[k] = rnd(k, 1.f);
        up[k] = rnd(k + 777, 0.5f);
    }
    uint16_t * dw = malloc_device<uint16_t>(b.vals.size(), q);
    float * dx = malloc_device<float>(x.size(), q);
    float * du = act_up ? malloc_device<float>(up.size(), q) : nullptr;
    float * dy = malloc_device<float>((size_t)N, q);
    q.memcpy(dw, b.vals.data(), b.vals.size() * 2).wait();
    q.memcpy(dx, x.data(), x.size() * 4).wait();
    if (du) {
        q.memcpy(du, up.data(), up.size() * 4).wait();
    }
    gemv_seg s{};
    s.w = dw;
    s.type = 30;
    s.K = K;
    s.n_rows = N;
    s.x = dx;
    s.x_stride = K;
    s.act_up = du;
    s.out = dy;
    s.out_stride = N;
    s.alpha = 1.f;
    gemv_seg * dsegs = malloc_device<gemv_seg>(1, q);
    q.memcpy(dsegs, &s, sizeof(s)).wait();
    bf16_gemv_launch(q, dsegs, 1, N, 0);
    std::vector<float> got((size_t)N);
    q.memcpy(got.data(), dy, got.size() * 4).wait();
    std::vector<float> w((size_t)K), exp((size_t)N, 0.f);
    for (int n = 0; n < N; n++) {
        dequantize_row(30, h.data() + (size_t)n * K, w.data(), K);
        double acc = 0;
        for (int k = 0; k < K; k++) {
            const float xv = act_up ? (x[k] / (1.f + std::exp(-x[k]))) * up[k] : x[k];
            acc += (double)w[k] * xv;
        }
        exp[n] = (float)acc;
    }
    check(name, got, exp, 2e-5);
    free(dw, q); free(dx, q); if (du) free(du, q); free(dy, q); free(dsegs, q);
}

// The dnnl_gemm M=1 dispatch: add_weight_bf16 -> quantize -> gemm() rebuilds a
// one-segment descriptor from the retained float activation.
static void test_bf16_gemm(queue & q, int K, int N) {
    char name[64];
    std::snprintf(name, sizeof(name), "gemm bf16 K=%d N=%d", K, N);
    std::vector<uint16_t> h;
    make_bf16(h, K, N);
    dnnl_gemm g(q, 1, K);
    const void * key = h.data();
    if (!g.add_weight_bf16(key, h.data(), 30, K, N) || !g.has_weight_bf16(key)) {
        fail(name, "add_weight_bf16/has_weight_bf16 false (PF_BF16_NATIVE?)");
        return;
    }
    std::vector<float> x((size_t)K);
    for (int k = 0; k < K; k++) {
        x[k] = rnd(k, 1.f);
    }
    float * dx = malloc_device<float>(x.size(), q);
    float * dy = malloc_device<float>((size_t)N, q);
    q.memcpy(dx, x.data(), x.size() * 4).wait();
    act_view v = g.quantize(dx, nullptr, K, K, 1, K, false);
    if (!v.valid() || !g.gemm(v, key, nullptr, 1.f, 1, K, dy, N)) {
        fail(name, "view/gemm false");
        free(dx, q); free(dy, q);
        return;
    }
    g.sync();
    std::vector<float> got((size_t)N), w((size_t)K), exp((size_t)N);
    q.memcpy(got.data(), dy, got.size() * 4).wait();
    for (int n = 0; n < N; n++) {
        dequantize_row(30, h.data() + (size_t)n * K, w.data(), K);
        double acc = 0;
        for (int k = 0; k < K; k++) {
            acc += (double)w[k] * x[k];
        }
        exp[n] = (float)acc;
    }
    check(name, got, exp, 2e-5);
    free(dx, q); free(dy, q);
}

// Two segments of different K/N in one launch exercises the descriptor walk.
static void test_bf16_multi_seg(queue & q) {
    const int K0 = 256, N0 = 5, K1 = 640, N1 = 7; // K1 is a partial 256-superblock
    std::vector<uint16_t> h0, h1;
    make_bf16(h0, K0, N0);
    make_bf16(h1, K1, N1);
    bf16t b0, b1;
    if (!bf16_pack(h0.data(), K0, N0, b0) || !bf16_pack(h1.data(), K1, N1, b1)) {
        fail("bf16_gemv multi-seg", "pack false");
        return;
    }
    std::vector<float> x0((size_t)K0), x1((size_t)K1);
    for (int k = 0; k < K0; k++) x0[k] = rnd(k, 1.f);
    for (int k = 0; k < K1; k++) x1[k] = rnd(k + 101, 1.f);
    uint16_t * d0 = malloc_device<uint16_t>(b0.vals.size(), q);
    uint16_t * d1 = malloc_device<uint16_t>(b1.vals.size(), q);
    float * dx0 = malloc_device<float>(x0.size(), q);
    float * dx1 = malloc_device<float>(x1.size(), q);
    float * dy0 = malloc_device<float>((size_t)N0, q);
    float * dy1 = malloc_device<float>((size_t)N1, q);
    q.memcpy(d0, b0.vals.data(), b0.vals.size() * 2).wait();
    q.memcpy(d1, b1.vals.data(), b1.vals.size() * 2).wait();
    q.memcpy(dx0, x0.data(), x0.size() * 4).wait();
    q.memcpy(dx1, x1.data(), x1.size() * 4).wait();
    gemv_seg s[2]{};
    s[0].w = d0; s[0].type = 30; s[0].K = K0; s[0].n_rows = N0; s[0].x = dx0; s[0].x_stride = K0;
    s[0].out = dy0; s[0].out_stride = N0; s[0].alpha = 0.5f;
    s[1].w = d1; s[1].type = 30; s[1].K = K1; s[1].n_rows = N1; s[1].x = dx1; s[1].x_stride = K1;
    s[1].out = dy1; s[1].out_stride = N1; s[1].alpha = 2.f;
    gemv_seg * ds = malloc_device<gemv_seg>(2, q);
    q.memcpy(ds, s, sizeof(s)).wait();
    bf16_gemv_launch(q, ds, 2, N0 + N1, 0);
    std::vector<float> g0((size_t)N0), g1((size_t)N1);
    q.memcpy(g0.data(), dy0, g0.size() * 4).wait();
    q.memcpy(g1.data(), dy1, g1.size() * 4).wait();
    std::vector<float> w((size_t)std::max(K0, K1)), e0((size_t)N0), e1((size_t)N1);
    for (int n = 0; n < N0; n++) {
        dequantize_row(30, h0.data() + (size_t)n * K0, w.data(), K0);
        double acc = 0;
        for (int k = 0; k < K0; k++) acc += (double)w[k] * x0[k];
        e0[n] = (float)(0.5 * acc);
    }
    for (int n = 0; n < N1; n++) {
        dequantize_row(30, h1.data() + (size_t)n * K1, w.data(), K1);
        double acc = 0;
        for (int k = 0; k < K1; k++) acc += (double)w[k] * x1[k];
        e1[n] = (float)(2.0 * acc);
    }
    check("bf16_gemv multi-seg A", g0, e0, 2e-5);
    check("bf16_gemv multi-seg B", g1, e1, 2e-5);
    free(d0, q); free(d1, q); free(dx0, q); free(dx1, q); free(dy0, q); free(dy1, q); free(ds, q);
}

int main() {
    // The native-store gates are env-driven and read once; set them before any
    // add_weight*/enabled() call so the exact conversion path is the one under
    // test.  Both are OFF for the shipped default (current behavior unchanged).
    setenv("PF_Q20_NATIVE", "1", 1);
    setenv("PF_BF16_NATIVE", "1", 1);
    queue q(gpu_selector_v, property::queue::in_order{});
    test_q20_w2(q, 256, 7);
    test_q20_w2(q, 640, 9);  // partial 256-superblock: 10 Q2_0 blocks
    test_q20_w2(q, 2560, 16);
    test_q20_gemm_w2(q, 256, 3);
    test_q20_gemm_w2(q, 640, 5);
    test_bf16_gemv(q, 256, 7, false);
    test_bf16_gemv(q, 640, 9, false); // K not a multiple of 256: masked tail
    test_bf16_gemv(q, 2560, 16, true);
    test_bf16_gemm(q, 256, 7);
    test_bf16_gemm(q, 640, 5);
    test_bf16_multi_seg(q);
    if (g_fail) {
        std::printf("q20/bf16 gemv units FAILED (%d)\n", g_fail);
        return 1;
    }
    std::printf("q20/bf16 gemv units OK\n");
    return 0;
}
