// Model-free unit test for the qwen4exp PLE device epilogue: q4_ple_gate_launch
// against cpu_q4_ple_gate, and q4_ple_gated_norm_launch + q4_ple_conv_residual_launch
// against cpu_q4_ple_apply (gated, normed, and the in-place residual).  The
// reductions differ (AVX host vs device tree), so the tolerance is near-bit, not
// bit-exact: this pins the math and the conv/history addressing, not the
// fp32 summation order.
#include <sycl/sycl.hpp>

#include <cmath>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include <cstdio>
#include <vector>

#include <cstring>

#include "kernels.h"
#include "cpu_types.h"
#include "quant.h"
#include "common/cpu_isa.h"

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

// Host reference for the bit-exact PLE BF16 GEMV: the AVX-512
// dequant_sb(type 30) + dot_f32_avx512 association order (16 sequential
// fma lanes over a 256-value superblock, _mm512_reduce_add_ps's emitted
// ((l0+l8)... tree), sequential superblock adds).
static float bf16_to_f32_ref(uint16_t v) {
    const uint32_t bits = (uint32_t)v << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx512f,avx512bw,avx512vl"))) static float dot512_ref(const float * a, const float * b, int n) {
    __m512 acc = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
    }
    float s = _mm512_reduce_add_ps(acc);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}
static float bf16_gemv_ref512(const uint16_t * wrow, const float * x, int K) {
    float outer = 0.0f;
    for (int sb = 0; sb < K / 256; sb++) {
        float tmp[256];
        for (int i = 0; i < 256; i++) tmp[i] = bf16_to_f32_ref(wrow[sb * 256 + i]);
        outer = outer + dot512_ref(tmp, x + sb * 256, 256);
    }
    return outer;
}
#endif

static float bf16_gemv_ref(const uint16_t * wrow, const float * x, int K) {
    const int nsb = K / 256;
    float outer = 0.0f;
    for (int sb = 0; sb < nsb; sb++) {
        float l[16] = {};
        const uint16_t * ws = wrow + sb * 256;
        const float * xs = x + sb * 256;
        for (int j = 0; j < 16; j++) {
            for (int r = 0; r < 16; r++) {
                const int idx = r * 16 + j;
                l[j] = std::fma(bf16_to_f32_ref(ws[idx]), xs[idx], l[j]);
            }
        }
        float h[8], g[4];
        for (int k = 0; k < 8; k++) h[k] = l[k] + l[k + 8];
        for (int k = 0; k < 4; k++) g[k] = h[k] + h[k + 4];
        const float s = (g[0] + g[2]) + (g[1] + g[3]);
        outer = outer + s;
    }
    return outer;
}

static void test_ple_bf16_gemv(queue & q) {
    const int K = 512;
    const int nk = 3, nv = 2;
    auto shf = [&](size_t n) { return malloc_shared<float>(n, q); };
    auto shu16 = [&](size_t n) { return malloc_shared<uint16_t>(n, q); };
    uint16_t * wk = shu16((size_t)K * nk);
    uint16_t * wv = shu16((size_t)K * nv);
    float * x = shf((size_t)K);
    float * ok = shf((size_t)nk);
    float * ov = shf((size_t)nv);
    // Generate the inputs by exact integer/power-of-two bit patterns so every
    // compiler builds the same data (no host FP contraction in the fixture).
    for (int i = 0; i < K; i++) {
        const int v = (int)((unsigned)(i * 2654435761u + 12345u) & 0xff) - 128;
        x[i] = (float)v * 0.00390625f;
    }
    auto fill = [&](uint16_t * w, int rows) {
        for (int r = 0; r < rows; r++) {
            for (int i = 0; i < K; i++) {
                const unsigned h = (unsigned)(r * 131 + i * 17 + 5) * 2654435761u + 99u;
                w[(size_t)r * K + i] = (uint16_t)(0x3e00u + (h & 0x7fu)); // positive normal bf16
            }
        }
    };
    fill(wk, nk);
    fill(wv, nv);
    setenv("PF_Q4_PLE_GEMV_WGS", "0", 1);
    si::q4_ple_bf16_gemv_launch(q, wk, wv, nk, nv, x, K, ok, ov);
    q.wait();
    float * okp = shf((size_t)nk), * ovp = shf((size_t)nv);
    setenv("PF_Q4_PLE_GEMV_WGS", "1", 1);
    si::q4_ple_bf16_gemv_launch(q, wk, wv, nk, nv, x, K, okp, ovp);
    q.wait();
    unsetenv("PF_Q4_PLE_GEMV_WGS");
    int pmis = 0;
    for (int r = 0; r < nk; r++) pmis += std::memcmp(&ok[r], &okp[r], 4) != 0;
    for (int r = 0; r < nv; r++) pmis += std::memcmp(&ov[r], &ovp[r], 4) != 0;
    free(okp, q); free(ovp, q);
    std::vector<float> rk(nk), rv(nv);
    for (int r = 0; r < nk; r++) rk[r] = bf16_gemv_ref(wk + (size_t)r * K, x, K);
    for (int r = 0; r < nv; r++) rv[r] = bf16_gemv_ref(wv + (size_t)r * K, x, K);
    // Also run the actual host path (cpu_gemv_group / dot_f32_avx512) when the
    // host has AVX-512: this is the true reference the device launch mirrors.
    std::vector<float> sk(nk), sv(nv);
#if defined(__x86_64__) || defined(_M_X64)
    for (int r = 0; r < nk; r++) sk[r] = bf16_gemv_ref512(wk + (size_t)r * K, x, K);
    for (int r = 0; r < nv; r++) sv[r] = bf16_gemv_ref512(wv + (size_t)r * K, x, K);
#endif
    std::vector<float> hk(nk), hv(nv);
    const bool host_avx512 = si::cpu_best_isa() == si::cpu_isa::avx512;
    if (host_avx512) {
        for (int which = 0; which < 2; which++) {
            si::cpu_gemv_seg seg{};
            seg.w = which ? (const void *)wv : (const void *)wk;
            seg.type = 30;
            seg.K = K;
            seg.n_rows = which ? nv : nk;
            seg.x = x;
            seg.x_stride = K;
            seg.out = which ? hv.data() : hk.data();
            seg.out_stride = seg.n_rows;
            seg.alpha = 1.0f;
            si::cpu_gemv_group(30, &seg, 1, seg.n_rows, 1, 0, 0, 0, 0);
        }
    }
    double md = 0, mh = 0, ms = 0;
    int mism = 0, mismh = 0, mismrefh = 0, mismrefs = 0, mismhs = 0;
    for (int r = 0; r < nk; r++) {
        if (std::memcmp(&ok[r], &rk[r], 4) != 0) mism++;
        md = std::max(md, (double)std::fabs(ok[r] - rk[r]));
#if defined(__x86_64__) || defined(_M_X64)
        if (std::memcmp(&ok[r], &sk[r], 4) != 0) mismrefs++;
        if (std::memcmp(&rk[r], &sk[r], 4) != 0) mismhs++;
        ms = std::max(ms, (double)std::fabs(ok[r] - sk[r]));
#endif
        if (host_avx512) {
            if (std::memcmp(&ok[r], &hk[r], 4) != 0) mismh++;
            if (std::memcmp(&rk[r], &hk[r], 4) != 0) mismrefh++;
            mh = std::max(mh, (double)std::fabs(ok[r] - hk[r]));
        }
    }
    for (int r = 0; r < nv; r++) {
        if (std::memcmp(&ov[r], &rv[r], 4) != 0) mism++;
        md = std::max(md, (double)std::fabs(ov[r] - rv[r]));
#if defined(__x86_64__) || defined(_M_X64)
        if (std::memcmp(&ov[r], &sv[r], 4) != 0) mismrefs++;
        if (std::memcmp(&rv[r], &sv[r], 4) != 0) mismhs++;
        ms = std::max(ms, (double)std::fabs(ov[r] - sv[r]));
#endif
        if (host_avx512) {
            if (std::memcmp(&ov[r], &hv[r], 4) != 0) mismh++;
            if (std::memcmp(&rv[r], &hv[r], 4) != 0) mismrefh++;
            mh = std::max(mh, (double)std::fabs(ov[r] - hv[r]));
        }
    }
    const bool okb = mism == 0 && pmis == 0 && (!host_avx512 || mismh == 0);
    std::printf("%-32s n=%-5d mism=%d pers=%d r512=%d h512=%d ref_host=%d max|diff|=%.3e d512=%.3e dhost=%.3e %s\n",
                "q4_ple_bf16_gemv (bit-exact)", nk + nv, mism, pmis, mismhs, mismrefs, mismrefh, md, ms, mh,
                okb ? "OK" : "FAIL");
    if (mism || pmis || mismhs) {
        for (int which = 0; which < 2; which++) {
            const int nrows = which ? nv : nk;
            for (int r = 0; r < nrows; r++) {
                const float kv = which ? ov[r] : ok[r];
                const float rfv = which ? rv[r] : rk[r];
                float svv = 0.f;
#if defined(__x86_64__) || defined(_M_X64)
                svv = which ? sv[r] : sk[r];
#endif
                if (std::memcmp(&kv, &rfv, 4) != 0 || std::memcmp(&kv, &svv, 4) != 0) {
                    std::printf("  row %d %s kernel=%.9g ref=%.9g s512=%.9g host=%.9g\n", r, which ? "v" : "k",
                                kv, rfv, svv, which ? hv[r] : hk[r]);
                }
            }
        }
    }
    if (!okb) g_fail++;
    free(wk, q); free(wv, q); free(x, q); free(ok, q); free(ov, q);
}

// The fused FFN tail+shared-down kernel must be bit-identical to running the
// shared down GEMV and the original reduce/gate/combine kernel separately.
static void test_tail_shdn_bit_exact(queue & q) {
    const int n_tok = 2, top_k = 8, n_embd = 300, hc = 2, sh_K = 64, sh_stride = 2 * sh_K;
    auto sh = [&](size_t n) { return malloc_shared<float>(n, q); };
    auto shu16 = [&](size_t n) { return malloc_shared<uint16_t>(n, q); };
    auto shi8 = [&](size_t n) { return malloc_shared<int8_t>(n, q); };
    float * acc = sh((size_t)n_tok * top_k * n_embd);
    float * wts = sh((size_t)n_tok * top_k);
    float * mixed = sh((size_t)n_tok * n_embd);
    float * inject = sh((size_t)n_tok * hc);
    float * sh_h = sh((size_t)n_tok * sh_stride);
    float * gate_f32 = sh((size_t)n_embd);
    for (size_t i = 0; i < (size_t)n_tok * top_k * n_embd; i++) acc[i] = rnd((int)i + 4100);
    for (size_t i = 0; i < (size_t)n_tok * top_k; i++) wts[i] = 0.05f + 0.03f * (float)(i % 9);
    for (size_t i = 0; i < (size_t)n_tok * n_embd; i++) mixed[i] = rnd((int)i + 4200);
    for (size_t i = 0; i < (size_t)n_tok * hc; i++) inject[i] = rnd((int)i + 4300);
    for (size_t i = 0; i < (size_t)n_tok * sh_stride; i++) sh_h[i] = rnd((int)i + 4400);
    for (int i = 0; i < n_embd; i++) gate_f32[i] = rnd(i + 4500);
    int8_t * w8 = shi8((size_t)n_embd * sh_K);
    uint16_t * wsc = shu16((size_t)(sh_K / 32) * n_embd);
    for (size_t i = 0; i < (size_t)n_embd * sh_K; i++) {
        int v = (int)(rnd((int)i + 4600) * 110.0f);
        if (v < -127) v = -127;
        if (v > 127) v = 127;
        w8[i] = (int8_t)v;
    }
    for (size_t i = 0; i < (size_t)(sh_K / 32) * n_embd; i++)
        wsc[i] = ggml_float_to_half(0.01f + 0.004f * (float)(i % 7));
    float * res0 = sh((size_t)n_tok * hc * n_embd);
    for (size_t i = 0; i < (size_t)n_tok * hc * n_embd; i++) res0[i] = rnd((int)i + 4700);

    float * shared_ref = sh((size_t)n_tok * n_embd);
    for (int t = 0; t < n_tok; t++) {
        si::i8_grp_seg seg{};
        seg.w8 = w8;
        seg.wsc = wsc;
        seg.n_rows = n_embd;
        seg.out = shared_ref + (size_t)t * n_embd;
        seg.out_stride = n_embd;
        seg.alpha = 1.0f;
        seg.residual = nullptr;
        si::i8_grp_quant_gemv_launch(q, &seg, 1, n_embd, sh_h + (size_t)t * sh_stride,
                                     sh_h + (size_t)t * sh_stride + sh_K, sh_K, 0.f);
    }
    float * blk_ref = sh((size_t)n_tok * n_embd), *res_ref = sh((size_t)n_tok * hc * n_embd);
    for (size_t i = 0; i < (size_t)n_tok * hc * n_embd; i++) res_ref[i] = res0[i];
    si::q4_moe_reduce_gate_combine_launch(q, acc, wts, top_k, n_tok, n_embd, gate_f32, GGML_TYPE_F32, mixed,
                                          n_embd, shared_ref, n_embd, inject, hc, res_ref, blk_ref, n_embd);
    float * blk_new = sh((size_t)n_tok * n_embd), *res_new = sh((size_t)n_tok * hc * n_embd);
    for (size_t i = 0; i < (size_t)n_tok * hc * n_embd; i++) res_new[i] = res0[i];
    si::q4_moe_reduce_gate_combine_shdn_launch(q, acc, wts, top_k, n_tok, n_embd, gate_f32, GGML_TYPE_F32, mixed,
                                               n_embd, sh_h, sh_h + sh_K, sh_stride, sh_K, n_embd, w8, wsc, inject, hc,
                                               res_new, blk_new, n_embd);
    q.wait();
    int bm = 0, rm = 0;
    double md = 0;
    for (size_t i = 0; i < (size_t)n_tok * n_embd; i++) {
        if (std::memcmp(&blk_ref[i], &blk_new[i], 4) != 0) bm++;
        md = std::max(md, (double)std::fabs(blk_ref[i] - blk_new[i]));
    }
    for (size_t i = 0; i < (size_t)n_tok * hc * n_embd; i++) {
        if (std::memcmp(&res_ref[i], &res_new[i], 4) != 0) rm++;
        md = std::max(md, (double)std::fabs(res_ref[i] - res_new[i]));
    }
    const bool okb = bm == 0 && rm == 0;
    std::printf("%-32s n=%-5d bm=%d rm=%d max|diff|=%.3e %s\n", "reduce_gate_combine_shdn", n_tok * n_embd, bm, rm,
                md, okb ? "OK" : "FAIL");
    if (!okb) g_fail++;
    free(acc, q); free(wts, q); free(mixed, q); free(inject, q); free(sh_h, q); free(gate_f32, q);
    free(w8, q); free(wsc, q); free(res0, q); free(shared_ref, q); free(blk_ref, q); free(res_ref, q);
    free(blk_new, q); free(res_new, q);
}

static void test_ple_apply_fused(queue & q) {
    // n_tok == 1 fused epilogue vs the three separate launches: every output
    // (gate, gated, normed, residual) must be bit-identical.
    const int n_embd = 256, hc = 4, ngram = 2, kern = 4, hist_rows = 6, n_slots = 1;
    const int hc_dim = hc * n_embd;
    const float eps = 1e-6f;
    auto rnd = [](int i) { return std::sin((float)i * 12.9898f + 1.234f) * 0.5f; };
    auto sh = [&](size_t n) { return malloc_shared<float>(n, q); };
    float * key = sh((size_t)hc * n_embd), *hid = sh((size_t)hc * n_embd);
    float * wk = sh((size_t)hc * n_embd), *wq = sh((size_t)hc * n_embd);
    float * value = sh((size_t)n_embd), *wconv = sh((size_t)hc * n_embd), *cw = sh((size_t)kern * hc_dim);
    float * hist = sh((size_t)n_slots * hist_rows * hc_dim);
    for (int i = 0; i < hc * n_embd; i++) {
        key[i] = rnd(i + 1);
        hid[i] = rnd(i + 900);
        wk[i] = 0.5f + rnd(i + 7) * 0.1f;
        wq[i] = 0.5f + rnd(i + 70) * 0.1f;
        wconv[i] = 0.5f + rnd(i + 600) * 0.2f;
    }
    for (int i = 0; i < n_embd; i++) value[i] = rnd(i + 300);
    for (int i = 0; i < kern * hc_dim; i++) cw[i] = rnd(i + 700) * 0.5f;
    for (int i = 0; i < n_slots * hist_rows * hc_dim; i++) hist[i] = rnd(i + 1000) * 0.2f;
    auto si32 = [&](size_t n) { return malloc_shared<int32_t>(n, q); };
    int32_t * nhist = si32(1), *slots = si32(1), *poss = si32(1), *base = si32(1);
    nhist[0] = 2; slots[0] = 0; poss[0] = 5; base[0] = 5;
    const size_t nres = (size_t)hc_dim;
    std::vector<float> res0(nres);
    for (size_t i = 0; i < nres; i++) res0[i] = rnd((int)i + 1100) * 0.1f;
    float * res_ref = sh(nres), * res_new = sh(nres);
    float * gate_ref = sh(hc), * gate_new = sh(hc);
    float * gated_ref = sh((size_t)hc_dim), * gated_new = sh((size_t)hc_dim);
    float * norm_ref = sh((size_t)hc_dim), * norm_new = sh((size_t)hc_dim);
    for (size_t i = 0; i < nres; i++) { res_ref[i] = res0[i]; res_new[i] = res0[i]; }
    si::q4_ple_gate_launch(q, key, hid, wk, wq, gate_ref, nullptr, 1, n_embd, hc, eps);
    si::q4_ple_gated_norm_launch(q, value, gate_ref, wconv, gated_ref, norm_ref, nullptr, 1, n_embd, hc, eps);
    si::q4_ple_conv_residual_launch(q, gated_ref, norm_ref, cw, res_ref, hist, nhist, nullptr, slots, poss, base, 1,
                                    n_embd, hc, ngram, kern, hist_rows);
    si::q4_ple_apply_fused_launch(q, key, hid, wk, wq, value, wconv, cw, res_new, gate_new, gated_new, norm_new, hist,
                                  nhist, nullptr, slots, poss, base, 1, n_embd, hc, eps, ngram, kern, hist_rows);
    q.wait();
    int bad = 0;
    double md = 0;
    auto cmp = [&](const float * a, const float * b, size_t n) {
        for (size_t i = 0; i < n; i++) {
            if (std::memcmp(&a[i], &b[i], 4) != 0) bad++;
            md = std::max(md, (double)std::fabs(a[i] - b[i]));
        }
    };
    cmp(gate_ref, gate_new, (size_t)hc);
    cmp(gated_ref, gated_new, (size_t)hc_dim);
    cmp(norm_ref, norm_new, (size_t)hc_dim);
    cmp(res_ref, res_new, nres);
    std::printf("%-32s n=%d bad=%d max|diff|=%.3e %s\n", "q4_ple_apply_fused", n_embd, bad, md,
                bad ? "FAIL" : "OK");
    if (bad) g_fail++;
    free(key, q); free(hid, q); free(wk, q); free(wq, q); free(value, q); free(wconv, q); free(cw, q);
    free(hist, q); free(nhist, q); free(slots, q); free(poss, q); free(base, q); free(res_ref, q);
    free(res_new, q); free(gate_ref, q); free(gate_new, q); free(gated_ref, q); free(gated_new, q);
    free(norm_ref, q); free(norm_new, q);
}

static void test_ple_fixed_geometry(queue & q) {
    // 35B prefill geometry: n_embd 2048, hc 4, n_tok >= 8 exercises the fixed
    // gate, G=2 grouped gated_norm and the fixed 4-tap conv kernel.
    const int n_tok = 12, n_embd = 2048, hc = 4, ngram = 2, kern = 4;
    const int hc_dim = hc * n_embd;
    const int hist_rows = (kern - 1) * ngram;
    const float eps = 1e-6f;
    auto sh = [&](size_t n) { return malloc_shared<float>(n, q); };
    auto si32 = [&](size_t n) { return malloc_shared<int32_t>(n, q); };
    float * key = sh((size_t)n_tok * hc * n_embd), * hid = sh((size_t)n_tok * hc * n_embd);
    float * wk = sh((size_t)hc * n_embd), * wq = sh((size_t)hc * n_embd);
    float * value = sh((size_t)n_tok * n_embd), * gate = sh((size_t)n_tok * hc);
    float * wconv = sh((size_t)hc * n_embd), * cw = sh((size_t)kern * hc_dim);
    for (int i = 0; i < n_tok * hc * n_embd; i++) { key[i] = rnd(i + 11); hid[i] = rnd(i + 21000); }
    for (int i = 0; i < hc * n_embd; i++) { wk[i] = 0.5f + rnd(i + 7) * 0.1f; wq[i] = 0.5f + rnd(i + 70) * 0.1f; }
    for (int i = 0; i < n_tok * n_embd; i++) value[i] = rnd(i + 300);
    for (int i = 0; i < hc * n_embd; i++) wconv[i] = 0.5f + rnd(i + 600) * 0.2f;
    for (int i = 0; i < kern * hc_dim; i++) cw[i] = rnd(i + 700) * 0.5f;
    float * dgate = sh((size_t)n_tok * hc), * rgate = sh((size_t)n_tok * hc);
    si::cpu_q4_ple_gate(key, hid, wk, wq, rgate, nullptr, n_tok, n_embd, hc, eps);
    si::q4_ple_gate_launch(q, key, hid, wk, wq, dgate, nullptr, n_tok, n_embd, hc, eps);
    q.wait();
    chk("ple_fixed gate", dgate, rgate, n_tok * hc, 1e-4);
    for (int i = 0; i < n_tok * hc; i++) gate[i] = 0.3f + std::fabs(rgate[i]) * 0.6f;
    float * rres = sh((size_t)n_tok * hc_dim), * dres = sh((size_t)n_tok * hc_dim);
    float * rged = sh((size_t)n_tok * hc_dim), * dged = sh((size_t)n_tok * hc_dim);
    float * rnorm = sh((size_t)n_tok * hc_dim), * dnorm = sh((size_t)n_tok * hc_dim);
    float * rhist = sh((size_t)hist_rows * hc_dim), * dhist = sh((size_t)hist_rows * hc_dim);
    for (int i = 0; i < n_tok * hc_dim; i++) { const float v = rnd(i + 800) * 0.1f; rres[i] = v; dres[i] = v; }
    for (int i = 0; i < hist_rows * hc_dim; i++) { const float v = rnd(i + 1000) * 0.2f; rhist[i] = v; dhist[i] = v; }
    int32_t * rn = si32(1), * dn = si32(1);
    int32_t * slots = si32(n_tok), * poss = si32(n_tok), * basepos = si32(n_tok);
    rn[0] = 4; dn[0] = 4;
    int prev = 0;
    for (int i = 0; i < n_tok; i++) { slots[i] = 0; poss[i] = i; basepos[i] = i - prev; prev++; }
    si::cpu_q4_ple_apply(value, gate, wconv, cw, rres, rged, rnorm, rhist, rn, nullptr, slots, poss, n_tok, n_embd,
                         hc, ngram, kern, eps);
    si::q4_ple_gated_norm_launch(q, value, gate, wconv, dged, dnorm, nullptr, n_tok, n_embd, hc, eps);
    si::q4_ple_conv_residual_launch(q, dged, dnorm, cw, dres, dhist, dn, nullptr, slots, poss, basepos, n_tok,
                                    n_embd, hc, ngram, kern, hist_rows);
    q.wait();
    chk("ple_fixed gated", dged, rged, n_tok * hc_dim, 1e-4);
    chk("ple_fixed normed", dnorm, rnorm, n_tok * hc_dim, 1e-4);
    chk("ple_fixed conv_residual", dres, rres, n_tok * hc_dim, 1e-4);
    free(key, q); free(hid, q); free(wk, q); free(wq, q); free(value, q); free(gate, q);
    free(wconv, q); free(cw, q); free(dgate, q); free(rgate, q); free(rres, q); free(dres, q);
    free(rged, q); free(dged, q); free(rnorm, q); free(dnorm, q); free(rhist, q); free(dhist, q);
    free(rn, q); free(dn, q); free(slots, q); free(poss, q); free(basepos, q);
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

    test_ple_apply_fused(q);
    test_ple_fixed_geometry(q);
    test_tail_shdn_bit_exact(q);
    test_ple_bf16_gemv(q);

    if (g_fail) {
        std::printf("test_q4_ple: %d FAIL\n", g_fail);
        return 1;
    }
    std::printf("test_q4_ple: all OK\n");
    return 0;
}
