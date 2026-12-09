// Model-free unit test for the qwen4exp PLE device epilogue: q4_ple_gate_launch
// against cpu_q4_ple_gate, and q4_ple_gated_norm_launch + q4_ple_conv_residual_launch
// against cpu_q4_ple_apply (gated, normed, and the in-place residual).  The
// reductions differ (AVX host vs device tree), so the tolerance is near-bit, not
// bit-exact: this pins the math and the conv/history addressing, not the
// fp32 summation order.
#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>
#include <vector>

#include "kernels.h"
#include "cpu_types.h"

using namespace sycl;

static int g_fail = 0;
static void fail(const char * n, const char * w) {
    std::printf("%-32s FAIL (%s)\n", n, w);
    g_fail++;
}
static float rnd(int i) {
    const unsigned h = (unsigned)(i * 2654435761u + 1013904223u);
    return ((float)((h >> 8) & 0xffff) / 32768.0f - 1.0f);
}
static void chk(const char * n, const float * got, const float * exp, int cnt, double tol) {
    double md = 0, mv = 0;
    for (int i = 0; i < cnt; i++) {
        md = std::max(md, (double)std::fabs(got[i] - exp[i]));
        mv = std::max(mv, (double)std::fabs(exp[i]));
    }
    const bool ok = md <= tol * std::max(1.0, mv);
    std::printf("%-32s n=%-5d max|exp|=%.5f max|diff|=%.3e %s\n", n, cnt, mv, md, ok ? "OK" : "FAIL");
    if (!ok) g_fail++;
}

int main() {
    queue q{gpu_selector_v, property::queue::in_order()};
    const int n_tok = 4, n_embd = 16, hc = 2, ngram = 2, kern = 4;
    const int hc_dim = hc * n_embd;
    const int hist_rows = (kern - 1) * ngram; // 6
    const int n_slots = 1;

    auto sh = [&](size_t n) { return malloc_shared<float>(n, q); };
    // gate
    float * key = sh((size_t)n_tok * hc * n_embd), *hid = sh((size_t)n_tok * hc * n_embd);
    float * wk = sh((size_t)hc * n_embd), *wq = sh((size_t)hc * n_embd);
    float * dgate = sh((size_t)n_tok * hc), *rgate = sh((size_t)n_tok * hc);
    for (int i = 0; i < n_tok * hc * n_embd; i++) { key[i] = rnd(i + 1); hid[i] = rnd(i + 900); }
    for (int i = 0; i < hc * n_embd; i++) { wk[i] = 0.5f + rnd(i + 7) * 0.1f; wq[i] = 0.5f + rnd(i + 70) * 0.1f; }
    const float eps = 1e-6f;
    si::cpu_q4_ple_gate(key, hid, wk, wq, rgate, nullptr, n_tok, n_embd, hc, eps);
    si::q4_ple_gate_launch(q, key, hid, wk, wq, dgate, nullptr, n_tok, n_embd, hc, eps);
    q.wait();
    chk("q4_ple_gate_launch", dgate, rgate, n_tok * hc, 1e-4);

    // apply: gated + normed + conv residual
    float * value = sh((size_t)n_tok * n_embd), *gate = sh((size_t)n_tok * hc);
    float * wconv = sh((size_t)hc * n_embd), *cw = sh((size_t)kern * hc_dim);
    float * rres = sh((size_t)n_tok * hc_dim), *dres = sh((size_t)n_tok * hc_dim);
    float * rged = sh((size_t)n_tok * hc_dim), *dged = sh((size_t)n_tok * hc_dim);
    float * rnorm = sh((size_t)n_tok * hc_dim), *dnorm = sh((size_t)n_tok * hc_dim);
    float * rhist = sh((size_t)n_slots * hist_rows * hc_dim), *dhist = sh((size_t)n_slots * hist_rows * hc_dim);
    auto si32 = [&](size_t n) { return malloc_shared<int32_t>(n, q); };
    int32_t * rn = si32(1), *dn = si32(1);
    int32_t * slots = si32(n_tok), *poss = si32(n_tok), *basepos = si32(n_tok);
    for (int i = 0; i < n_tok * n_embd; i++) value[i] = rnd(i + 300);
    for (int i = 0; i < n_tok * hc; i++) gate[i] = 0.3f + std::fabs(rnd(i + 500)) * 0.6f;
    for (int i = 0; i < hc * n_embd; i++) wconv[i] = 0.5f + rnd(i + 600) * 0.2f;
    for (int i = 0; i < kern * hc_dim; i++) cw[i] = rnd(i + 700) * 0.5f;
    for (int i = 0; i < n_tok * hc_dim; i++) { const float v = rnd(i + 800) * 0.1f; rres[i] = v; dres[i] = v; }
    for (int i = 0; i < n_slots * hist_rows * hc_dim; i++) { const float v = rnd(i + 1000) * 0.2f; rhist[i] = v; dhist[i] = v; }
    rn[0] = 2; dn[0] = 2; // two history rows valid
    int prev = 0;
    for (int i = 0; i < n_tok; i++) { slots[i] = 0; poss[i] = i; basepos[i] = i - prev; if (slots[i] == 0) prev++; }
    // host apply (loops 1-3 fill gated/normed/residual; loop 4 touches hist only)
    si::cpu_q4_ple_apply(value, gate, wconv, cw, rres, rged, rnorm, rhist, rn, nullptr, slots, poss, n_tok, n_embd, hc,
                         ngram, kern, eps);
    si::q4_ple_gated_norm_launch(q, value, gate, wconv, dged, dnorm, nullptr, n_tok, n_embd, hc, eps);
    si::q4_ple_conv_residual_launch(q, dged, dnorm, cw, dres, dhist, dn, nullptr, slots, poss, basepos, n_tok, n_embd,
                                    hc, ngram, kern, hist_rows);
    q.wait();
    chk("q4_ple_gated_norm gated", dged, rged, n_tok * hc_dim, 1e-4);
    chk("q4_ple_gated_norm normed", dnorm, rnorm, n_tok * hc_dim, 1e-4);
    chk("q4_ple_conv_residual", dres, rres, n_tok * hc_dim, 1e-4);

    if (g_fail) {
        std::printf("test_q4_ple: %d FAIL\n", g_fail);
        return 1;
    }
    std::printf("test_q4_ple: all OK\n");
    return 0;
}
