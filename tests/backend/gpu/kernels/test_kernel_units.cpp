// Model-free unit tests for GPU kernels that have no stage-test snapshot.
//
// Every case builds synthetic inputs, runs one launcher, and compares against a
// scalar reference written here.  No GGUF, no engine: a regression is named by
// kernel, not by "the model's logits changed".
//
// GPU-only, but no model: registered under the gpu;kernel label.  The queue is
// explicit (gpu_selector_v, in order) because a default queue is
// implementation-defined and on a multi-GPU host is not the device this test
// reads back from.
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "kernels.h"
#include "gguf.h"
#include "quant.h"

using namespace si;
using namespace sycl;

namespace si {
bool q4_hc_prefill_siluq_launch(sycl::queue & q, const float * x, int8_t * xq, uint16_t * asa, int n_tok, int lowr,
                                float scale);
}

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
    if (got.size() != exp.size()) {
        fail(name, "size");
        return;
    }
    double maxd = 0, maxv = 0;
    for (size_t i = 0; i < got.size(); i++) {
        maxd = std::max(maxd, (double)std::fabs(got[i] - exp[i]));
        maxv = std::max(maxv, (double)std::fabs(exp[i]));
    }
    const bool ok = maxd <= tol * std::max(floor, maxv);
    std::printf("%-32s n=%-6zu max|exp|=%.5f max|diff|=%.3e %s\n", name, got.size(), maxv, maxd, ok ? "OK" : "FAIL");
    if (!ok) g_fail++;
}
static void check_i32(const char * name, const std::vector<int32_t> & got, const std::vector<int32_t> & exp) {
    bool ok = got.size() == exp.size();
    for (size_t i = 0; ok && i < got.size(); i++) ok = got[i] == exp[i];
    std::printf("%-32s n=%-6zu %s\n", name, got.size(), ok ? "OK" : "FAIL");
    if (!ok) g_fail++;
}
static void check_i8(const char * name, const std::vector<int8_t> & got, const std::vector<int8_t> & exp) {
    bool ok = got.size() == exp.size();
    for (size_t i = 0; ok && i < got.size(); i++) ok = got[i] == exp[i];
    std::printf("%-32s n=%-6zu %s\n", name, got.size(), ok ? "OK" : "FAIL");
    if (!ok) g_fail++;
}

static float q4_h2f_local(uint16_t h) {
    sycl::half v;
    __builtin_memcpy(&v, &h, sizeof(v));
    return (float)v;
}
static float rnd(int i, float scale = 2.0f) {
    const unsigned h = (unsigned)(i * 2654435761u + 1013904223u);
    return ((float)((h >> 8) & 0xffff) / 32768.0f - 1.0f) * scale;
}
static float silu_(float v) {
    return v / (1.0f + std::exp(-v));
}
static float sigmoid_(float v) {
    return 1.0f / (1.0f + std::exp(-v));
}

template <typename T> static T * dev(queue & q, size_t n) {
    return malloc_device<T>(n, q);
}
template <typename T> static void up(queue & q, T * d, const std::vector<T> & h) {
    q.memcpy(d, h.data(), h.size() * sizeof(T)).wait();
}
template <typename T> static void down(queue & q, std::vector<T> & h, const T * d) {
    q.memcpy(h.data(), d, h.size() * sizeof(T)).wait();
}

// ---------------------------------------------------------------------------
static void test_copy_row(queue & q) {
    const int n = 37, tpb = 32;
    std::vector<float> src((size_t)2 * tpb * n);
    for (size_t i = 0; i < src.size(); i++) src[i] = rnd((int)i);
    float * d_src = dev<float>(q, src.size());
    float * d_dst = dev<float>(q, n);
    step_info * d_info = dev<step_info>(q, 1);
    step_info info{};
    info.n_rows = 2;
    info.n_real = tpb;
    info.tpb = tpb;
    info.n_real_row[1] = 5;
    info.active[0] = info.active[1] = 1;
    up(q, d_src, src);
    up(q, d_info, {info});

    std::vector<float> got(n), exp(n);
    copy_row_launch(q, d_src, d_dst, d_info, n, -1);
    down(q, got, d_dst);
    std::memcpy(exp.data(), src.data() + ((size_t)1 * tpb + 4) * n, n * 4);
    check_f32("copy_row_launch last", got, exp, 0.0);

    copy_row_launch(q, d_src, d_dst, d_info, n, 3);
    down(q, got, d_dst);
    std::memcpy(exp.data(), src.data() + (size_t)3 * n, n * 4);
    check_f32("copy_row_launch row=3", got, exp, 0.0);
    free(d_src, q);
    free(d_dst, q);
    free(d_info, q);
}

// ---------------------------------------------------------------------------
static void test_gated_norm(queue & q) {
    const int n_heads = 3, head_dim = 64, n_real = 2, tpb = 32, per = n_heads * head_dim;
    const float eps = 1e-5f;
    std::vector<float> a((size_t)tpb * per), z((size_t)tpb * per), w(head_dim);
    for (size_t i = 0; i < a.size(); i++) a[i] = rnd((int)i);
    for (size_t i = 0; i < z.size(); i++) z[i] = rnd((int)i + 700);
    for (int i = 0; i < head_dim; i++) w[i] = 0.5f + 0.1f * i;
    float * d_a = dev<float>(q, a.size()), *d_z = dev<float>(q, z.size()), *d_w = dev<float>(q, w.size());
    float * d_o = dev<float>(q, a.size());
    step_info * d_info = dev<step_info>(q, 1);
    step_info info{};
    info.n_rows = 1;
    info.n_real = n_real;
    info.tpb = tpb;
    info.active[0] = 1;
    up(q, d_a, a);
    up(q, d_z, z);
    up(q, d_w, w);
    up(q, d_info, {info});
    std::vector<float> got(a.size(), -9.f), exp(a.size(), -9.f);
    up(q, d_o, got); // untouched slots stay at the sentinel on both sides
    gated_norm_launch(q, d_a, d_z, d_w, d_o, d_info, n_heads, head_dim, eps, 1, n_real, 0, false);
    down(q, got, d_o);
    for (int t = 0; t < n_real; t++) {
        for (int h = 0; h < n_heads; h++) {
            const size_t base = (size_t)t * per + (size_t)h * head_dim;
            double ss = 0;
            for (int d = 0; d < head_dim; d++) ss += (double)a[base + d] * a[base + d];
            const float inv = 1.0f / std::sqrt((float)(ss / head_dim) + eps);
            for (int d = 0; d < head_dim; d++) exp[base + d] = a[base + d] * inv * w[d] * silu_(z[base + d]);
        }
    }
    check_f32("gated_norm_launch", got, exp, 1e-6, 1e-3);
    free(d_a, q); free(d_z, q); free(d_w, q); free(d_o, q); free(d_info, q);
}

// ---------------------------------------------------------------------------
static void test_q4_hc(queue & q) {
    const int n_tok = 2, hc = 3, n_embd = 17;
    const float eps = 1e-6f;
    std::vector<float> x((size_t)n_tok * hc * n_embd), w((size_t)hc * n_embd);
    for (size_t i = 0; i < x.size(); i++) x[i] = rnd((int)i);
    for (size_t i = 0; i < w.size(); i++) w[i] = 0.4f + 0.1f * (float)(i % 5);
    float * d_x = dev<float>(q, x.size()), *d_w = dev<float>(q, w.size()), *d_o = dev<float>(q, x.size());
    up(q, d_x, x);
    up(q, d_w, w);
    q4_hc_norm_launch(q, d_x, d_w, d_o, n_tok, n_embd, hc, eps).wait();
    std::vector<float> got(x.size()), exp(x.size());
    down(q, got, d_o);
    for (int t = 0; t < n_tok; t++) {
        for (int s = 0; s < hc; s++) {
            const size_t base = ((size_t)t * hc + s) * n_embd;
            double ss = 0;
            for (int c = 0; c < n_embd; c++) ss += (double)x[base + c] * x[base + c];
            const float inv = 1.0f / std::sqrt((float)(ss / n_embd) + eps);
            for (int c = 0; c < n_embd; c++) exp[base + c] = x[base + c] * inv * w[(size_t)s * n_embd + c];
        }
    }
    check_f32("q4_hc_norm_launch", got, exp, 1e-5, 1e-3);

    std::vector<float> gate(x.size());
    for (size_t i = 0; i < gate.size(); i++) gate[i] = rnd((int)i + 400);
    float * d_g = dev<float>(q, gate.size()), *d_m = dev<float>(q, (size_t)n_tok * n_embd);
    up(q, d_g, gate);
    q4_hc_mix_launch(q, d_x, d_g, d_m, n_tok, n_embd, hc).wait();
    std::vector<float> mix((size_t)n_tok * n_embd), emix(mix.size());
    down(q, mix, d_m);
    for (int t = 0; t < n_tok; t++) {
        for (int c = 0; c < n_embd; c++) {
            float acc = 0;
            for (int s = 0; s < hc; s++) {
                const size_t o = ((size_t)t * hc + s) * n_embd + c;
                acc += x[o] * sigmoid_(gate[o]);
            }
            emix[(size_t)t * n_embd + c] = acc / (float)hc;
        }
    }
    check_f32("q4_hc_mix_launch", mix, emix, 1e-6, 1e-3);

    std::vector<float> block((size_t)n_tok * n_embd), inject((size_t)n_tok * hc), res = x, eres = x;
    for (size_t i = 0; i < block.size(); i++) block[i] = rnd((int)i + 900);
    for (size_t i = 0; i < inject.size(); i++) inject[i] = rnd((int)i + 1200);
    float * d_b = dev<float>(q, block.size()), *d_i = dev<float>(q, inject.size()), *d_r = dev<float>(q, res.size());
    up(q, d_b, block);
    up(q, d_i, inject);
    up(q, d_r, res);
    q4_hc_combine_launch(q, d_r, d_b, d_i, n_tok, n_embd, hc).wait();
    down(q, res, d_r);
    for (int t = 0; t < n_tok; t++) {
        for (int s = 0; s < hc; s++) {
            const float wgt = 2.0f * sigmoid_(inject[(size_t)t * hc + s] / (float)hc);
            for (int c = 0; c < n_embd; c++) {
                eres[((size_t)t * hc + s) * n_embd + c] += block[(size_t)t * n_embd + c] * wgt;
            }
        }
    }
    check_f32("q4_hc_combine_launch", res, eres, 1e-6, 1e-3);

    // combine + next-layer norm (bit-identical to combine then norm)
    std::vector<float> res2 = x, eres2 = x, normw((size_t)hc * n_embd), exn(x.size());
    for (size_t i = 0; i < normw.size(); i++) normw[i] = 0.3f + 0.05f * (float)(i % 7);
    for (int t = 0; t < n_tok; t++) {
        for (int s = 0; s < hc; s++) {
            const float wgt = 2.0f * sigmoid_(inject[(size_t)t * hc + s] / (float)hc);
            double ssq = 0;
            for (int c = 0; c < n_embd; c++) {
                const size_t idx = ((size_t)t * hc + s) * n_embd + c;
                eres2[idx] += block[(size_t)t * n_embd + c] * wgt;
                ssq += (double)eres2[idx] * eres2[idx];
            }
            const float inv = 1.0f / std::sqrt((float)(ssq / n_embd) + eps);
            for (int c = 0; c < n_embd; c++) {
                const size_t idx = ((size_t)t * hc + s) * n_embd + c;
                exn[idx] = eres2[idx] * inv * normw[(size_t)s * n_embd + c];
            }
        }
    }
    float * d_nw = dev<float>(q, normw.size()), *d_xn = dev<float>(q, exn.size());
    up(q, d_nw, normw);
    up(q, d_r, res2);
    q4_hc_combine_norm_launch(q, d_r, d_b, d_i, d_nw, d_xn, n_tok, n_embd, hc, eps).wait();
    down(q, res2, d_r);
    std::vector<float> xn_got(exn.size());
    down(q, xn_got, d_xn);
    check_f32("q4_hc_combine_norm res", res2, eres2, 1e-6, 1e-3);
    check_f32("q4_hc_combine_norm xn", xn_got, exn, 1e-5, 1e-3);
    free(d_nw, q); free(d_xn, q);

    // Fixed-geometry (n_embd=2048, hc=4) combine+norm is bit-identical to the
    // generic template at every profile-backed work-group width (256/512/1024,
    // the last two hard-coded in the fixed store loop's unroll count), and the
    // three widths agree with each other within fp reassociation tolerance.
    {
        const int nt = 64, ne = 2048, nhc = 4, res_sz = nt * nhc * ne;
        std::vector<float> r0((size_t)res_sz), blk0((size_t)nt * ne), inj0((size_t)nt * nhc),
                nwt((size_t)ne * nhc), r_ref, x_ref, r_got, x_got, r_base, x_base;
        for (int i = 0; i < res_sz; i++) r0[(size_t)i] = rnd(i + 3500);
        for (int i = 0; i < nt * ne; i++) blk0[(size_t)i] = rnd(i + 5000);
        for (int i = 0; i < nt * nhc; i++) inj0[(size_t)i] = rnd(i + 6000);
        for (int i = 0; i < (int)nwt.size(); i++) nwt[(size_t)i] = 0.4f + 0.02f * (float)(i % 11);
        float * dbl = dev<float>(q, blk0.size()), *din = dev<float>(q, inj0.size());
        float * dnw0 = dev<float>(q, nwt.size());
        float * drr = dev<float>(q, r0.size()), *dxr = dev<float>(q, (size_t)res_sz);
        float * drg = dev<float>(q, r0.size()), *dxg = dev<float>(q, (size_t)res_sz);
        up(q, dbl, blk0); up(q, din, inj0); up(q, dnw0, nwt);
        const int max_wg = (int)q.get_device().get_info<sycl::info::device::max_work_group_size>();
        for (int wg : {256, 512, 1024}) {
            if (wg > max_wg) {
                continue;
            }
            char wgb[16];
            std::snprintf(wgb, sizeof(wgb), "%d", wg);
            up(q, drr, r0); up(q, drg, r0);
            setenv("PF_Q4_HCN_WG", wgb, 1);
            setenv("PF_Q4_HCN_FAST", "0", 1);
            q4_hc_combine_norm_launch(q, drr, dbl, din, dnw0, dxr, nt, ne, nhc, eps);
            setenv("PF_Q4_HCN_FAST", "1", 1);
            q4_hc_combine_norm_launch(q, drg, dbl, din, dnw0, dxg, nt, ne, nhc, eps);
            q.wait();
            r_ref.resize((size_t)res_sz); x_ref.resize((size_t)res_sz);
            down(q, r_ref, drr); down(q, x_ref, dxr);
            r_got.resize((size_t)res_sz); x_got.resize((size_t)res_sz);
            down(q, r_got, drg); down(q, x_got, dxg);
            char nm[64];
            std::snprintf(nm, sizeof(nm), "q4_hc_norm_fixed wg%d res", wg);
            check_f32(nm, r_got, r_ref, 0.0);
            std::snprintf(nm, sizeof(nm), "q4_hc_norm_fixed wg%d xn", wg);
            check_f32(nm, x_got, x_ref, 0.0);
            if (wg == 256) {
                r_base = r_ref;
                x_base = x_ref;
            } else {
                char nb[64];
                std::snprintf(nb, sizeof(nb), "q4_hc_norm_wg%d_vs_256 res", wg);
                check_f32(nb, r_ref, r_base, 1e-5, 1e-3);
                std::snprintf(nb, sizeof(nb), "q4_hc_norm_wg%d_vs_256 xn", wg);
                check_f32(nb, x_ref, x_base, 1e-4, 1e-3);
            }
        }
        unsetenv("PF_Q4_HCN_WG");
        unsetenv("PF_Q4_HCN_FAST");
        free(dbl, q); free(din, q); free(dnw0, q);
        free(drr, q); free(dxr, q); free(drg, q); free(dxg, q);
    }

    std::vector<float> ss = x;
    float * d_s = dev<float>(q, ss.size());
    up(q, d_s, ss);
    q4_silu_scale_launch(q, d_s, (int)ss.size(), 0.37f).wait();
    down(q, ss, d_s);
    for (size_t i = 0; i < ss.size(); i++) exp[i] = silu_(x[i] * 0.37f);
    check_f32("q4_silu_scale_launch", ss, exp, 1e-6, 1e-3);

    // repeat
    std::vector<float> emb((size_t)n_tok * n_embd, 0.f);
    for (size_t i = 0; i < emb.size(); i++) emb[i] = rnd((int)i + 1500);
    std::vector<float> rep((size_t)n_tok * hc * n_embd, -1.f), erep(rep.size(), -1.f);
    float * d_e = dev<float>(q, emb.size()), *d_rep = dev<float>(q, rep.size());
    up(q, d_e, emb);
    up(q, d_rep, rep);
    q4_repeat_launch(q, d_e, d_rep, n_tok, n_embd, hc);
    down(q, rep, d_rep);
    for (int j = 0; j < n_tok * hc; j++) {
        for (int c = 0; c < n_embd; c++) erep[(size_t)j * n_embd + c] = emb[(size_t)(j / hc) * n_embd + c];
    }
    check_f32("q4_repeat_launch", rep, erep, 0.0);

    free(d_x, q); free(d_w, q); free(d_o, q); free(d_g, q); free(d_m, q); free(d_b, q); free(d_i, q);
    free(d_r, q); free(d_s, q); free(d_e, q); free(d_rep, q);
}

static void test_q4_mtp_cat(queue & q) {
    const int hc = 4, n_embd = 65; // tail width, not a multiple of 256
    const float eps = 1e-6f;
    std::vector<float> emb((size_t)n_embd), hn((size_t)hc * n_embd), hp((size_t)hc * n_embd);
    for (int i = 0; i < n_embd; i++) emb[(size_t)i] = rnd(i + 1);
    for (size_t i = 0; i < hn.size(); i++) hn[i] = 0.5f + 0.1f * (float)(i % 7);
    for (size_t i = 0; i < hp.size(); i++) hp[i] = rnd((int)i + 900);
    float * d_emb = dev<float>(q, emb.size()), *d_hn = dev<float>(q, hn.size()), *d_hp = dev<float>(q, hp.size());
    float * d_cat = dev<float>(q, (size_t)hc * 2 * n_embd);
    up(q, d_emb, emb);
    up(q, d_hn, hn);
    up(q, d_hp, hp);
    q4_mtp_cat_launch(q, d_emb, d_hp, d_hn, d_cat, hc, n_embd, eps);
    std::vector<float> got((size_t)hc * 2 * n_embd, -7.f);
    down(q, got, d_cat);
    double ss = 0.0;
    for (float v : hp) ss += (double)v * v;
    const float rms = (float)(1.0 / std::sqrt(ss / (double)(hc * n_embd) + (double)eps));
    std::vector<float> exp(got.size(), 0.f);
    for (int s = 0; s < hc; s++) {
        for (int i = 0; i < n_embd; i++) {
            const size_t base = (size_t)s * 2 * (size_t)n_embd;
            exp[base + (size_t)i] = emb[(size_t)i];
            exp[base + (size_t)n_embd + (size_t)i] = hp[(size_t)s * n_embd + (size_t)i] * rms *
                                                      hn[(size_t)s * n_embd + (size_t)i];
        }
    }
    check_f32("q4_mtp_cat_launch", got, exp, 1e-4, 1e-3);
    free(d_emb, q); free(d_hn, q); free(d_hp, q); free(d_cat, q);
}

// ---------------------------------------------------------------------------
static void test_q4_gemv(queue & q) {
    const int K = 40, N = 3, n_tok = 2;
    std::vector<float> x((size_t)n_tok * K), w((size_t)N * K);
    for (size_t i = 0; i < x.size(); i++) x[i] = rnd((int)i);
    for (size_t i = 0; i < w.size(); i++) w[i] = rnd((int)i + 300) * 0.1f;
    float * d_x = dev<float>(q, x.size()), *d_w = dev<float>(q, w.size()), *d_o = dev<float>(q, (size_t)n_tok * N);
    up(q, d_x, x);
    up(q, d_w, w);
    q4_up_gemv_launch(q, d_w, 0, d_x, K, d_o, N, n_tok, K, N);
    std::vector<float> got((size_t)n_tok * N), exp(got.size());
    down(q, got, d_o);
    for (int t = 0; t < n_tok; t++) {
        for (int n = 0; n < N; n++) {
            double a = 0;
            for (int k = 0; k < K; k++) a += (double)w[(size_t)n * K + k] * x[(size_t)t * K + k];
            exp[(size_t)t * N + n] = (float)a;
        }
    }
    check_f32("q4_up_gemv_launch", got, exp, 1e-5, 1e-3);

    // Q8_0 path (the HC `up` and QSA indexer): the warp-per-column kernel.  K is
    // a multiple of 32; build blocks with a fixed scale and int8 codes and check
    // against a host dequant dot (summation order differs, so a rel tolerance).
    {
        const int K8 = 256, N8 = 37, t8 = 1;
        std::vector<uint8_t> wq((size_t)N8 * (K8 / 32) * 34);
        std::vector<float> wdec((size_t)N8 * K8);
        for (int n = 0; n < N8; n++) {
            for (int b = 0; b < K8 / 32; b++) {
                uint8_t * blk = &wq[((size_t)n * (K8 / 32) + b) * 34];
                block_q8_0 * q8 = (block_q8_0 *)blk;
                q8->d = ggml_float_to_half(0.01f + 0.001f * (float)b);
                const float d = ggml_half_to_float(q8->d);
                for (int i = 0; i < 32; i++) {
                    int c = (int)(rnd(n * 1000 + b * 32 + i) * 100.f) - 100;
                    q8->qs[i] = (int8_t)std::max(-127, std::min(127, c));
                    wdec[((size_t)n * K8 + b * 32 + i)] = d * (float)q8->qs[i];
                }
            }
        }
        std::vector<float> x8((size_t)t8 * K8);
        for (size_t i = 0; i < x8.size(); i++) x8[i] = rnd((int)i + 7);
        float * d_wq = (float *)sycl::malloc_device(wq.size(), q);
        float * d_x8 = dev<float>(q, x8.size());
        float * d_o8 = dev<float>(q, (size_t)t8 * N8);
        q.memcpy(d_wq, wq.data(), wq.size()).wait();
        up(q, d_x8, x8);
        q4_up_gemv_launch(q, d_wq, 8, d_x8, K8, d_o8, N8, t8, K8, N8);
        std::vector<float> got8((size_t)t8 * N8), exp8(got8.size());
        down(q, got8, d_o8);
        for (int n = 0; n < N8; n++) {
            double a = 0;
            for (int k = 0; k < K8; k++) a += (double)wdec[(size_t)n * K8 + k] * x8[k];
            exp8[(size_t)n] = (float)a;
        }
        check_f32("q4_up_gemv_launch Q8_0", got8, exp8, 1e-4, 1e-3);
        sycl::free(d_wq, q);
        free(d_x8, q); free(d_o8, q);
    }
    // Small-N, large-K (the HC `inject`: N=4, K=8192) exercises the multi-warp
    // split-K + SLM-reduction branch (NSGw = 8).
    {
        const int K8 = 8192, N8 = 4, t8 = 1;
        std::vector<uint8_t> wq((size_t)N8 * (K8 / 32) * 34);
        std::vector<float> wdec((size_t)N8 * K8);
        for (int n = 0; n < N8; n++) {
            for (int b = 0; b < K8 / 32; b++) {
                block_q8_0 * q8 = (block_q8_0 *)&wq[((size_t)n * (K8 / 32) + b) * 34];
                q8->d = ggml_float_to_half(0.01f + 0.0005f * (float)b);
                const float d = ggml_half_to_float(q8->d);
                for (int i = 0; i < 32; i++) {
                    int c = (int)(rnd(n * 7000 + b * 32 + i) * 100.f) - 100;
                    q8->qs[i] = (int8_t)std::max(-127, std::min(127, c));
                    wdec[((size_t)n * K8 + b * 32 + i)] = d * (float)q8->qs[i];
                }
            }
        }
        std::vector<float> x8((size_t)K8);
        for (size_t i = 0; i < x8.size(); i++) x8[i] = rnd((int)i + 11);
        float * d_wq = (float *)sycl::malloc_device(wq.size(), q);
        float * d_x8 = dev<float>(q, x8.size());
        float * d_o8 = dev<float>(q, (size_t)N8);
        q.memcpy(d_wq, wq.data(), wq.size()).wait();
        up(q, d_x8, x8);
        q4_up_gemv_launch(q, d_wq, 8, d_x8, K8, d_o8, N8, t8, K8, N8);
        std::vector<float> got8((size_t)N8), exp8((size_t)N8);
        down(q, got8, d_o8);
        for (int n = 0; n < N8; n++) {
            double a = 0;
            for (int k = 0; k < K8; k++) a += (double)wdec[(size_t)n * K8 + k] * x8[k];
            exp8[(size_t)n] = (float)a;
        }
        check_f32("q4_up_gemv_launch Q8_0 split-K", got8, exp8, 1e-3, 1e-3);
        sycl::free(d_wq, q);
        free(d_x8, q); free(d_o8, q);
    }

    q4_inject_launch(q, d_w, 0, d_x, K, d_o, N, n_tok, K, N);
    down(q, got, d_o);
    check_f32("q4_inject_launch", got, exp, 1e-5, 1e-3);
    free(d_x, q); free(d_w, q); free(d_o, q);
}

// ---------------------------------------------------------------------------
static void test_q4_hc_fused(queue & q) {
    const int n_tok = 3, hc = 2, n_embd = 256, iK = 128, iN = 4;
    std::vector<float> ix((size_t)n_tok * iK), iw((size_t)iN * iK);
    std::vector<float> xn((size_t)n_tok * hc * n_embd), gate(xn.size());
    for (size_t i = 0; i < ix.size(); i++) ix[i] = rnd((int)i);
    for (size_t i = 0; i < iw.size(); i++) iw[i] = rnd((int)i + 300) * 0.1f;
    for (size_t i = 0; i < xn.size(); i++) xn[i] = rnd((int)i + 600);
    for (size_t i = 0; i < gate.size(); i++) gate[i] = rnd((int)i + 900);
    float * d_ix = dev<float>(q, ix.size()), *d_iw = dev<float>(q, iw.size());
    float * d_xn = dev<float>(q, xn.size()), *d_gate = dev<float>(q, gate.size());
    float * d_io = dev<float>(q, (size_t)n_tok * iN), *d_mix = dev<float>(q, (size_t)n_tok * n_embd);
    up(q, d_ix, ix); up(q, d_iw, iw); up(q, d_xn, xn); up(q, d_gate, gate);
    q4_hc_inject_mix_launch(q, d_iw, 0, d_ix, iK, d_io, iN, iK, iN, d_xn, d_gate, d_mix, n_tok, n_embd, hc).wait();
    std::vector<float> io((size_t)n_tok * iN), mix((size_t)n_tok * n_embd);
    down(q, io, d_io);
    down(q, mix, d_mix);
    std::vector<float> eio(io.size(), 0.f), emix(mix.size(), 0.f);
    for (int t = 0; t < n_tok; t++) {
        for (int n = 0; n < iN; n++) {
            double a = 0;
            for (int k = 0; k < iK; k++) a += (double)iw[(size_t)n * iK + k] * ix[(size_t)t * iK + k];
            eio[(size_t)t * iN + n] = (float)a;
        }
        for (int c = 0; c < n_embd; c++) {
            float a = 0;
            for (int s = 0; s < hc; s++) {
                const size_t o = ((size_t)t * hc + s) * n_embd + c;
                a += xn[o] * sigmoid_(gate[o]);
            }
            emix[(size_t)t * n_embd + c] = a / (float)hc;
        }
    }
    check_f32("q4_hc_inject_mix inject", io, eio, 1e-5, 1e-3);
    check_f32("q4_hc_inject_mix mix", mix, emix, 1e-6, 1e-3);
    free(d_ix, q); free(d_iw, q); free(d_xn, q); free(d_gate, q); free(d_io, q); free(d_mix, q);
}

// ---------------------------------------------------------------------------
static void test_q4_hc_nox(queue & q) {
    // 35B prefill geometry (hc 4, n_embd 2048, hc_dim 8192), 5 tokens so the
    // token-tiled inject/mix exercises a partial final tile.
    const int n_tok = 5, hc = 4, n_embd = 2048, hc_dim = hc * n_embd, iN = 4, K = hc_dim;
    const int ng = hc_dim / 32;
    const float eps = 1e-5f;
    std::vector<float> res0((size_t)n_tok * hc_dim), blk((size_t)n_tok * n_embd), inj_old((size_t)n_tok * hc);
    std::vector<float> nw((size_t)hc_dim), iw((size_t)iN * K), gate((size_t)n_tok * hc_dim);
    for (size_t i = 0; i < res0.size(); i++) res0[i] = rnd((int)i + 100) * 0.5f;
    for (size_t i = 0; i < blk.size(); i++) blk[i] = rnd((int)i + 200) * 0.5f;
    for (size_t i = 0; i < inj_old.size(); i++) inj_old[i] = rnd((int)i + 300);
    for (size_t i = 0; i < nw.size(); i++) nw[i] = 0.5f + 0.5f * rnd((int)i + 400);
    for (size_t i = 0; i < iw.size(); i++) iw[i] = rnd((int)i + 500) * 0.1f;
    for (size_t i = 0; i < gate.size(); i++) gate[i] = rnd((int)i + 600);

    float * d_b = dev<float>(q, blk.size()), *d_inj = dev<float>(q, inj_old.size());
    float * d_nw = dev<float>(q, nw.size()), *d_iw = dev<float>(q, iw.size());
    float * d_gate = dev<float>(q, gate.size());
    float * d_r_ref = dev<float>(q, res0.size()), *d_r_nox = dev<float>(q, res0.size());
    float * d_xn_ref = dev<float>(q, res0.size());
    int8_t * d_xq_ref = dev<int8_t>(q, res0.size()), *d_xq_nox = dev<int8_t>(q, res0.size());
    uint16_t * d_asa_ref = dev<uint16_t>(q, (size_t)n_tok * ng), * d_asa_nox = dev<uint16_t>(q, (size_t)n_tok * ng);
    float * d_scale = dev<float>(q, (size_t)n_tok * hc);
    float * d_io_ref = dev<float>(q, (size_t)n_tok * iN), *d_io_nox = dev<float>(q, (size_t)n_tok * iN);
    float * d_mx_ref = dev<float>(q, (size_t)n_tok * n_embd), *d_mx_nox = dev<float>(q, (size_t)n_tok * n_embd);
    up(q, d_b, blk); up(q, d_inj, inj_old); up(q, d_nw, nw); up(q, d_iw, iw); up(q, d_gate, gate);
    up(q, d_r_ref, res0); up(q, d_r_nox, res0);

    setenv("PF_Q4_HCN_WG", "1024", 1);
    setenv("PF_Q4_INJECT_TOKS", "4", 1);
    q4_hc_combine_norm_quant_launch(q, d_r_ref, d_b, d_inj, d_nw, d_xn_ref, d_xq_ref, d_asa_ref, n_tok, n_embd, hc,
                                    eps)
            .wait();
    q4_hc_inject_mix_launch(q, d_iw, 0, d_xn_ref, hc_dim, d_io_ref, iN, K, iN, d_xn_ref, d_gate, d_mx_ref, n_tok,
                            n_embd, hc)
            .wait();
    q4_hc_combine_norm_quant_nox_launch(q, d_r_nox, d_b, d_inj, d_nw, d_xq_nox, d_asa_nox, d_scale, n_tok, n_embd, hc,
                                        eps)
            .wait();
    const bool launched = q4_hc_inject_mix_nox_launch(q, d_iw, d_r_nox, d_scale, d_nw, d_io_nox, iN, K, iN, d_gate,
                                                      d_mx_nox, n_tok, n_embd, hc);
    q.wait();
    if (!launched) {
        fail("q4_hc_nox", "nox inject/mix launcher declined geometry");
        return;
    }
    std::vector<float> r_ref(res0.size()), r_nox(res0.size()), io_ref((size_t)n_tok * iN),
            io_nox((size_t)n_tok * iN), mx_ref((size_t)n_tok * n_embd), mx_nox((size_t)n_tok * n_embd);
    std::vector<int8_t> xq_ref(res0.size()), xq_nox(res0.size());
    std::vector<uint16_t> asa_ref((size_t)n_tok * ng), asa_nox((size_t)n_tok * ng);
    std::vector<float> scale((size_t)n_tok * hc);
    down(q, r_ref, d_r_ref); down(q, r_nox, d_r_nox);
    down(q, io_ref, d_io_ref); down(q, io_nox, d_io_nox);
    down(q, mx_ref, d_mx_ref); down(q, mx_nox, d_mx_nox);
    down(q, xq_ref, d_xq_ref); down(q, xq_nox, d_xq_nox);
    down(q, asa_ref, d_asa_ref); down(q, asa_nox, d_asa_nox);
    down(q, scale, d_scale);
    check_f32("q4_hc_nox res", r_nox, r_ref, 0.0, 0.0);
    check_i8("q4_hc_nox xq", xq_nox, xq_ref);
    bool asa_ok = true;
    for (size_t i = 0; i < asa_ref.size(); i++) asa_ok = asa_ok && asa_ref[i] == asa_nox[i];
    std::printf("%-32s n=%-6zu %s\n", "q4_hc_nox asa", asa_ref.size(), asa_ok ? "OK" : "FAIL");
    if (!asa_ok) g_fail++;
    check_f32("q4_hc_nox inject", io_nox, io_ref, 1e-5, 1e-3);
    check_f32("q4_hc_nox mix", mx_nox, mx_ref, 1e-6, 1e-3);
    bool scale_ok = true;
    for (size_t i = 0; i < scale.size(); i++) scale_ok = scale_ok && std::isfinite(scale[i]) && scale[i] > 0.f;
    std::printf("%-32s n=%-6zu %s\n", "q4_hc_nox scale", scale.size(), scale_ok ? "OK" : "FAIL");
    if (!scale_ok) g_fail++;

    // Combine-accumulated inject path: combine writes per-stream partial dots
    // and the mix-only kernel reduces them; must match the fused nox inject.
    std::vector<float> iwt((size_t)K * iN);
    for (int r = 0; r < iN; r++)
        for (int k = 0; k < K; k++) iwt[(size_t)k * iN + r] = iw[(size_t)r * K + k];
    float * d_iwt = dev<float>(q, iwt.size());
    float * d_r2 = dev<float>(q, res0.size());
    int8_t * d_xq2 = dev<int8_t>(q, res0.size());
    uint16_t * d_asa2 = dev<uint16_t>(q, (size_t)n_tok * ng);
    float * d_scale2 = dev<float>(q, (size_t)n_tok * hc);
    float * d_part = dev<float>(q, (size_t)n_tok * iN * hc);
    float * d_io2 = dev<float>(q, (size_t)n_tok * iN);
    float * d_mx2 = dev<float>(q, (size_t)n_tok * n_embd);
    up(q, d_iwt, iwt); up(q, d_r2, res0);
    q4_hc_combine_norm_quant_nox_launch(q, d_r2, d_b, d_inj, d_nw, d_xq2, d_asa2, d_scale2, n_tok, n_embd, hc, eps,
                                        d_iwt, d_part)
            .wait();
    const bool launched2 = q4_hc_inject_mix_nox_launch(q, d_iw, d_r2, d_scale2, d_nw, d_io2, iN, K, iN, d_gate,
                                                       d_mx2, n_tok, n_embd, hc, d_part);
    q.wait();
    if (!launched2) {
        fail("q4_hc_nox injcomb", "launcher declined");
    } else {
        std::vector<float> r2(res0.size()), io2((size_t)n_tok * iN), mx2((size_t)n_tok * n_embd);
        std::vector<int8_t> xq2(res0.size());
        std::vector<uint16_t> asa2((size_t)n_tok * ng);
        down(q, r2, d_r2); down(q, io2, d_io2); down(q, mx2, d_mx2); down(q, xq2, d_xq2); down(q, asa2, d_asa2);
        check_f32("q4_hc_nox injcomb res", r2, r_ref, 0.0, 0.0);
        check_i8("q4_hc_nox injcomb xq", xq2, xq_ref);
        bool asa2_ok = true;
        for (size_t i = 0; i < asa_ref.size(); i++) asa2_ok = asa2_ok && asa_ref[i] == asa2[i];
        std::printf("%-32s n=%-6zu %s\n", "q4_hc_nox injcomb asa", asa2.size(), asa2_ok ? "OK" : "FAIL");
        if (!asa2_ok) g_fail++;
        check_f32("q4_hc_nox injcomb inject", io2, io_ref, 1e-4, 1e-3);
        check_f32("q4_hc_nox injcomb mix", mx2, mx_ref, 1e-6, 1e-3);
        // Mix-from-quantized activation variant: same partial-inject reduction,
        // mix computed from xq/asa instead of residual/norm_w.
        float * d_io3 = dev<float>(q, (size_t)n_tok * iN);
        float * d_mx3 = dev<float>(q, (size_t)n_tok * n_embd);
        const bool launched3 = q4_hc_inject_mix_nox_launch(q, d_iw, d_r2, d_scale2, d_nw, d_io3, iN, K, iN, d_gate,
                                                           d_mx3, n_tok, n_embd, hc, d_part, d_xq2, d_asa2);
        q.wait();
        if (!launched3) {
            fail("q4_hc_nox mixq", "launcher declined");
        } else {
            std::vector<float> io3((size_t)n_tok * iN), mx3((size_t)n_tok * n_embd);
            down(q, io3, d_io3); down(q, mx3, d_mx3);
            check_f32("q4_hc_nox mixq inject", io3, io_ref, 1e-4, 1e-3);
            std::vector<float> mxq((size_t)n_tok * n_embd, 0.f);
            for (int i = 0; i < n_tok; i++) {
                for (int s = 0; s < hc; s++) {
                    for (int c = 0; c < n_embd; c++) {
                        const size_t o = ((size_t)i * hc + s) * n_embd + c;
                        const size_t ag = (size_t)i * ng + (size_t)s * (n_embd / 32) + (size_t)(c >> 5);
                        const float sc = q4_h2f_local(asa2[ag]);
                        const float xv = (float)xq2[o] * sc;
                        mxq[(size_t)i * n_embd + c] += xv * (1.0f / (1.0f + std::exp(-gate[o])));
                    }
                }
                for (int c = 0; c < n_embd; c++) mxq[(size_t)i * n_embd + c] /= (float)hc;
            }
            check_f32("q4_hc_nox mixq mix", mx3, mxq, 1e-5, 1e-3);
        }
        free(d_io3, q); free(d_mx3, q);
    }
    free(d_iwt, q); free(d_r2, q); free(d_xq2, q); free(d_asa2, q); free(d_scale2, q);
    free(d_part, q); free(d_io2, q); free(d_mx2, q);

    free(d_b, q); free(d_inj, q); free(d_nw, q); free(d_iw, q); free(d_gate, q);
    free(d_r_ref, q); free(d_r_nox, q); free(d_xn_ref, q);
    free(d_xq_ref, q); free(d_xq_nox, q); free(d_asa_ref, q); free(d_asa_nox, q);
    free(d_scale, q); free(d_io_ref, q); free(d_io_nox, q); free(d_mx_ref, q); free(d_mx_nox, q);
}

// ---------------------------------------------------------------------------
static void test_q4_hc_up_mix_inject(queue & q) {
    // 35B geometry: hc 4, low-rank K 256, n_embd 256 (n_embd % 16 == 0), one token.
    const int hc = 4, n_embd = 256, lowr = 256, hc_dim = hc * n_embd, iN = hc;
    const int K = lowr, N = hc_dim, ng = K / 32;
    std::vector<int8_t> w8((size_t)N * K);
    std::vector<uint16_t> wsc((size_t)ng * N);
    for (size_t i = 0; i < w8.size(); i++) {
        const int v = (int)(rnd((int)i + 1700) * 63.f);
        w8[i] = (int8_t)std::max(-127, std::min(127, v));
    }
    for (size_t i = 0; i < wsc.size(); i++) {
        wsc[i] = ggml_float_to_half(0.001f + 0.0001f * (float)(i % 13));
    }
    std::vector<float> lo((size_t)lowr), xn((size_t)hc_dim);
    for (size_t i = 0; i < lo.size(); i++) lo[i] = rnd((int)i + 1800);
    for (size_t i = 0; i < xn.size(); i++) xn[i] = rnd((int)i + 1900);

    int8_t * d_w8 = dev<int8_t>(q, w8.size());
    uint16_t * d_wsc = dev<uint16_t>(q, wsc.size());
    float * d_lo = dev<float>(q, lo.size());
    float * d_xn = dev<float>(q, xn.size());
    up(q, d_w8, w8);
    up(q, d_wsc, wsc);
    up(q, d_lo, lo);
    up(q, d_xn, xn);

    float * d_gate_old = dev<float>(q, N);
    float * d_gate_new = dev<float>(q, N);
    float * d_inj_old = dev<float>(q, iN);
    float * d_inj_new = dev<float>(q, iN);
    float * d_mix_old = dev<float>(q, n_embd);
    float * d_mix_new = dev<float>(q, n_embd);

    i8_grp_seg seg{};
    seg.w8 = d_w8;
    seg.wsc = d_wsc;
    seg.n_rows = N;
    seg.out = d_gate_old;
    seg.out_stride = N;
    seg.alpha = 1.0f;
    seg.residual = nullptr;
    i8_grp_quant_gemv_launch(q, &seg, 1, N, d_lo, nullptr, K, 0.f);

    std::vector<float> gate_old(N), gate_new(N), inj_old(iN), inj_new(iN), mix_old(n_embd), mix_new(n_embd);

    // Q8_0 inject (the 35B's merged down|inject tensor type).
    {
        const int nb = hc_dim / 32;
        std::vector<uint8_t> wq((size_t)iN * (size_t)nb * 34);
        for (int n = 0; n < iN; n++) {
            for (int b = 0; b < nb; b++) {
                block_q8_0 * q8 = (block_q8_0 *)&wq[((size_t)n * nb + b) * 34];
                q8->d = ggml_float_to_half(0.01f + 0.0005f * (float)b);
                for (int i = 0; i < 32; i++) {
                    int c = (int)(rnd(n * 3000 + b * 32 + i) * 100.f);
                    q8->qs[i] = (int8_t)std::max(-127, std::min(127, c));
                }
            }
        }
        void * d_wq = sycl::malloc_device(wq.size(), q);
        q.memcpy(d_wq, wq.data(), wq.size()).wait();
        down(q, gate_old, d_gate_old);
        q4_hc_inject_mix_launch(q, d_wq, 8, d_xn, hc_dim, d_inj_old, hc, hc_dim, iN, d_xn, d_gate_old,
                                d_mix_old, 1, n_embd, hc).wait();
        q4_hc_up_mix_inject_launch(q, d_w8, d_wsc, d_lo, d_gate_new, d_wq, 8, d_xn, hc_dim, d_inj_new, hc,
                                   hc_dim, iN, d_xn, d_mix_new, n_embd, hc).wait();
        down(q, gate_new, d_gate_new);
        down(q, inj_old, d_inj_old);
        down(q, inj_new, d_inj_new);
        down(q, mix_old, d_mix_old);
        down(q, mix_new, d_mix_new);
        check_f32("q4_hc_fuse_hcm Q8 gate", gate_new, gate_old, 0.0, 0.0);
        check_f32("q4_hc_fuse_hcm Q8 inject", inj_new, inj_old, 0.0, 0.0);
        check_f32("q4_hc_fuse_hcm Q8 mix", mix_new, mix_old, 0.0, 0.0);
        // The preconverted exact-order F32 inject path must reproduce the raw
        // Q8_0 path bit for bit (same fl(d*qs)*x sequence and reduction tree).
        std::vector<float> wf((size_t)iN * hc_dim);
        for (int n = 0; n < iN; n++) {
            for (int b = 0; b < nb; b++) {
                const block_q8_0 * q8 = (const block_q8_0 *)&wq[((size_t)n * nb + b) * 34];
                const float sc = ggml_half_to_float(q8->d);
                for (int i = 0; i < 32; i++) {
                    wf[(size_t)n * hc_dim + b * 32 + i] = sc * (float)q8->qs[i];
                }
            }
        }
        float * d_wf = dev<float>(q, wf.size());
        up(q, d_wf, wf);
        q4_hc_up_mix_inject_launch(q, d_w8, d_wsc, d_lo, d_gate_new, d_wq, 8, d_xn, hc_dim, d_inj_new, hc,
                                   hc_dim, iN, d_xn, d_mix_new, n_embd, hc, d_wf).wait();
        down(q, gate_new, d_gate_new);
        down(q, inj_new, d_inj_new);
        down(q, mix_new, d_mix_new);
        check_f32("q4_hc_fuse_hcm preconv gate", gate_new, gate_old, 0.0, 0.0);
        check_f32("q4_hc_fuse_hcm preconv inject", inj_new, inj_old, 0.0, 0.0);
        check_f32("q4_hc_fuse_hcm preconv mix", mix_new, mix_old, 0.0, 0.0);
        free(d_wf, q);
        sycl::free(d_wq, q);
    }

    // F32 inject (the F32 workgroup path, e.g. a split file with f32 inject).
    {
        std::vector<float> wi((size_t)iN * hc_dim);
        for (size_t i = 0; i < wi.size(); i++) wi[i] = rnd((int)i + 3300) * 0.1f;
        float * d_wi = dev<float>(q, wi.size());
        up(q, d_wi, wi);
        q4_hc_inject_mix_launch(q, d_wi, 0, d_xn, hc_dim, d_inj_old, hc, hc_dim, iN, d_xn, d_gate_old,
                                d_mix_old, 1, n_embd, hc).wait();
        q4_hc_up_mix_inject_launch(q, d_w8, d_wsc, d_lo, d_gate_new, d_wi, 0, d_xn, hc_dim, d_inj_new, hc,
                                   hc_dim, iN, d_xn, d_mix_new, n_embd, hc).wait();
        down(q, gate_new, d_gate_new);
        down(q, inj_old, d_inj_old);
        down(q, inj_new, d_inj_new);
        down(q, mix_old, d_mix_old);
        down(q, mix_new, d_mix_new);
        check_f32("q4_hc_fuse_hcm F32 gate", gate_new, gate_old, 0.0, 0.0);
        check_f32("q4_hc_fuse_hcm F32 inject", inj_new, inj_old, 0.0, 0.0);
        check_f32("q4_hc_fuse_hcm F32 mix", mix_new, mix_old, 0.0, 0.0);
        free(d_wi, q);
    }

    free(d_w8, q); free(d_wsc, q); free(d_lo, q); free(d_xn, q);
    free(d_gate_old, q); free(d_gate_new, q); free(d_inj_old, q); free(d_inj_new, q);
    free(d_mix_old, q); free(d_mix_new, q);
}

// ---------------------------------------------------------------------------
static void test_q4_hc_combine_down(queue & q) {
    // 35B geometry: hc 4, n_embd 2048, K = hc_dim = 8192, low-rank N = 256.
    const int hc = 4, n_embd = 2048, hc_dim = hc * n_embd, N = 256, K = hc_dim, ng = K / 32;
    std::vector<float> res_in((size_t)hc_dim), block((size_t)n_embd), inject((size_t)hc);
    std::vector<float> normw((size_t)hc_dim), xn_old((size_t)hc_dim);
    for (size_t i = 0; i < res_in.size(); i++) res_in[i] = rnd((int)i + 100) * 0.5f;
    for (size_t i = 0; i < block.size(); i++) block[i] = rnd((int)i + 200) * 0.5f;
    for (size_t i = 0; i < inject.size(); i++) inject[i] = rnd((int)i + 300);
    for (size_t i = 0; i < normw.size(); i++) normw[i] = 0.3f + 0.05f * (float)(i % 7);
    std::vector<int8_t> w8((size_t)N * K);
    std::vector<uint16_t> wsc((size_t)ng * N);
    for (size_t i = 0; i < w8.size(); i++) {
        const int v = (int)(rnd((int)i + 1700) * 63.f);
        w8[i] = (int8_t)std::max(-127, std::min(127, v));
    }
    for (size_t i = 0; i < wsc.size(); i++) {
        wsc[i] = ggml_float_to_half(0.001f + 0.0001f * (float)(i % 13));
    }
    const float eps = 1e-6f, post_silu_scale = 0.25f;

    float * d_rin = dev<float>(q, res_in.size());
    float * d_rold = dev<float>(q, res_in.size());
    float * d_rnew = dev<float>(q, res_in.size());
    float * d_blk = dev<float>(q, block.size());
    float * d_inj = dev<float>(q, inject.size());
    float * d_nw = dev<float>(q, normw.size());
    float * d_xn_old = dev<float>(q, xn_old.size());
    float * d_xn_new = dev<float>(q, xn_old.size());
    float * d_lo_old = dev<float>(q, N);
    float * d_lo_new = dev<float>(q, N);
    int8_t * d_w8 = dev<int8_t>(q, w8.size());
    uint16_t * d_wsc = dev<uint16_t>(q, wsc.size());
    up(q, d_rin, res_in);
    up(q, d_rold, res_in);
    up(q, d_rnew, res_in);
    up(q, d_blk, block);
    up(q, d_inj, inject);
    up(q, d_nw, normw);
    up(q, d_w8, w8);
    up(q, d_wsc, wsc);

    // reference: combine_norm, then the grouped-int8 down GEMV with post-silu.
    // The fused kernel owns the original WG256 reduction tree, so pin the
    // profile-backed width here to make the comparison exact.
    setenv("PF_Q4_HCN_WG", "256", 1);
    q4_hc_combine_norm_launch(q, d_rold, d_blk, d_inj, d_nw, d_xn_old, 1, n_embd, hc, eps).wait();
    unsetenv("PF_Q4_HCN_WG");
    i8_grp_seg seg{};
    seg.w8 = d_w8;
    seg.wsc = d_wsc;
    seg.n_rows = N;
    seg.out = d_lo_old;
    seg.out_stride = N;
    seg.alpha = 1.0f;
    seg.residual = nullptr;
    i8_grp_quant_gemv_launch(q, &seg, 1, N, d_xn_old, nullptr, K, post_silu_scale);
    q.wait();

    // fused: out-of-place residual + norm + down GEMV + post-silu
    q4_hc_combine_down_launch(q, d_rin, d_rnew, d_blk, d_inj, d_nw, d_xn_new, d_lo_new, d_w8, d_wsc, K, N, n_embd,
                              eps, post_silu_scale)
            .wait();

    std::vector<float> rold(res_in.size()), rnew(res_in.size()), xnold(xn_old.size()), xnnew(xn_old.size());
    std::vector<float> loold(N), lonew(N);
    down(q, rold, d_rold);
    down(q, rnew, d_rnew);
    down(q, xnold, d_xn_old);
    down(q, xnnew, d_xn_new);
    down(q, loold, d_lo_old);
    down(q, lonew, d_lo_new);
    check_f32("q4_hc_combine_down res", rnew, rold, 0.0, 0.0);
    check_f32("q4_hc_combine_down xn", xnnew, xnold, 0.0, 0.0);
    check_f32("q4_hc_combine_down lo", lonew, loold, 0.0, 0.0);

    free(d_rin, q); free(d_rold, q); free(d_rnew, q); free(d_blk, q); free(d_inj, q); free(d_nw, q);
    free(d_xn_old, q); free(d_xn_new, q); free(d_lo_old, q); free(d_lo_new, q); free(d_w8, q); free(d_wsc, q);
}

// ---------------------------------------------------------------------------
static void test_q4_hc_prequant(queue & q) {
    // Fused combine+norm+quant produces the activation for the prequantized
    // HC down: bit-identical to combine_norm + the grouped-int8 down GEMV.
    if ((int)q.get_device().get_info<sycl::info::device::max_work_group_size>() < 1024) {
        std::printf("%-32s SKIP (needs a 1024-thread work-group)\n", "q4_hc_combine_norm_quant");
        return;
    }
    const int hc = 4, n_embd = 2048, hc_dim = hc * n_embd, N = 256, K = hc_dim, ng = K / 32;
    std::vector<float> res_in((size_t)hc_dim), block((size_t)n_embd), inject((size_t)hc);
    std::vector<float> normw((size_t)hc_dim), xn_ref((size_t)hc_dim), xn_new((size_t)hc_dim);
    for (size_t i = 0; i < res_in.size(); i++) res_in[i] = rnd((int)i + 400) * 0.5f;
    for (size_t i = 0; i < block.size(); i++) block[i] = rnd((int)i + 500) * 0.5f;
    for (int i = 0; i < 32; i++) block[(size_t)i] = 0.f; // exercises the mx == 0 group scale
    for (size_t i = 0; i < inject.size(); i++) inject[i] = rnd((int)i + 600);
    for (size_t i = 0; i < normw.size(); i++) normw[i] = 0.3f + 0.05f * (float)(i % 7);
    std::vector<int8_t> w8((size_t)N * K);
    std::vector<uint16_t> wsc((size_t)ng * N);
    for (size_t i = 0; i < w8.size(); i++) {
        const int v = (int)(rnd((int)i + 2700) * 63.f);
        w8[i] = (int8_t)std::max(-127, std::min(127, v));
    }
    for (size_t i = 0; i < wsc.size(); i++) wsc[i] = ggml_float_to_half(0.001f + 0.0001f * (float)(i % 13));
    const float eps = 1e-6f, post_silu_scale = 0.25f;

    float * d_rold = dev<float>(q, res_in.size()), *d_rnew = dev<float>(q, res_in.size());
    float * d_blk = dev<float>(q, block.size()), *d_inj = dev<float>(q, inject.size());
    float * d_nw = dev<float>(q, normw.size());
    float * d_xn_old = dev<float>(q, xn_ref.size()), *d_xn_new = dev<float>(q, xn_ref.size());
    float * d_lo_old = dev<float>(q, N), *d_lo_new = dev<float>(q, N);
    int8_t * d_xq = dev<int8_t>(q, (size_t)hc_dim);
    uint16_t * d_asa = dev<uint16_t>(q, (size_t)hc_dim / 32);
    int8_t * d_w8 = dev<int8_t>(q, w8.size());
    uint16_t * d_wsc = dev<uint16_t>(q, wsc.size());
    std::vector<uint16_t> wsct((size_t)N * ng);
    for (int g = 0; g < ng; g++) {
        for (int row = 0; row < N; row++) wsct[(size_t)row * ng + g] = wsc[(size_t)g * N + row];
    }
    uint16_t * d_wsct = dev<uint16_t>(q, wsct.size());
    up(q, d_rold, res_in); up(q, d_rnew, res_in);
    up(q, d_blk, block); up(q, d_inj, inject); up(q, d_nw, normw);
    up(q, d_w8, w8); up(q, d_wsc, wsc); up(q, d_wsct, wsct);

    // Reference: combine+norm followed by the profile's signed-dp4a down GEMV
    // (post-silu), the path the fused launcher replaces.
    q4_hc_combine_norm_launch(q, d_rold, d_blk, d_inj, d_nw, d_xn_old, 1, n_embd, hc, eps).wait();
    i8_grp_seg seg{};
    seg.w8 = d_w8; seg.wsc = d_wsc; seg.n_rows = N; seg.out = d_lo_old; seg.out_stride = N;
    seg.alpha = 1.0f; seg.residual = nullptr;
    i8_grp_quant_gemv_launch(q, &seg, 1, N, d_xn_old, nullptr, K, post_silu_scale);
    q.wait();

    // New: combine+norm+quant, then down from the prequantized activation.
    q4_hc_combine_norm_quant_launch(q, d_rnew, d_blk, d_inj, d_nw, d_xn_new, d_xq, d_asa, 1, n_embd, hc, eps).wait();
    setenv("PF_Q4_HCDN_DIST", "0", 1);
    const bool launched = q4_hc_down_quant_launch(q, d_xq, d_asa, d_w8, d_wsc, d_lo_new, K, N, post_silu_scale,
                                                  d_wsct);
    q.wait();
    if (!launched) {
        std::printf("%-32s FAIL (down launcher declined geometry)\n", "q4_hc_combine_norm_quant");
        g_fail++;
        return;
    }
    std::vector<float> rold(res_in.size()), rnew(res_in.size()), xnold(xn_ref.size()), xnnew(xn_ref.size());
    std::vector<float> loold(N), lonew(N);
    down(q, rold, d_rold); down(q, rnew, d_rnew);
    down(q, xnold, d_xn_old); down(q, xnnew, d_xn_new);
    down(q, loold, d_lo_old); down(q, lonew, d_lo_new);
    check_f32("q4_hc_prequant res", rnew, rold, 0.0, 0.0);
    check_f32("q4_hc_prequant xn", xnnew, xnold, 0.0, 0.0);
    check_f32("q4_hc_prequant lo", lonew, loold, 0.0, 0.0);
    // Distributed-finalize arm (row-major scale table) must be bit-identical.
    setenv("PF_Q4_HCDN_DIST", "1", 1);
    q4_hc_down_quant_launch(q, d_xq, d_asa, d_w8, d_wsc, d_lo_new, K, N, post_silu_scale, d_wsct);
    q.wait();
    std::vector<float> lodist(N);
    down(q, lodist, d_lo_new);
    check_f32("q4_hcdn_dist lo", lodist, loold, 0.0, 0.0);
    // Without the transposed table the distributed arm falls back to the
    // baseline finalize even when enabled.
    q4_hc_down_quant_launch(q, d_xq, d_asa, d_w8, d_wsc, d_lo_new, K, N, post_silu_scale, nullptr);
    q.wait();
    std::vector<float> lonull(N);
    down(q, lonull, d_lo_new);
    check_f32("q4_hcdn_dist null table lo", lonull, loold, 0.0, 0.0);
    setenv("PF_Q4_HCDN_DIST", "0", 1);
    // env override off arm must be bit-identical (scale staging only reorders reads)
    setenv("PF_Q4_HCDN_META", "0", 1);
    q4_hc_down_quant_launch(q, d_xq, d_asa, d_w8, d_wsc, d_lo_new, K, N, post_silu_scale, d_wsct);
    q.wait();
    std::vector<float> looff(N);
    down(q, looff, d_lo_new);
    check_f32("q4_hcdn_meta off lo", looff, lonew, 0.0, 0.0);
    setenv("PF_Q4_HCDN_META", "1", 1);
    unsetenv("PF_Q4_HCDN_DIST");

    free(d_rold, q); free(d_rnew, q); free(d_blk, q); free(d_inj, q); free(d_nw, q);
    free(d_xn_old, q); free(d_xn_new, q); free(d_lo_old, q); free(d_lo_new, q);
    free(d_xq, q); free(d_asa, q); free(d_w8, q); free(d_wsc, q); free(d_wsct, q);
}

// ---------------------------------------------------------------------------
static void test_q4_hc_down_rows(queue & q) {
    // M-row (MTP verify) 35B HC down: K = 8192, N = 256, one 256-thread
    // work-group per output column, silu epilogue.  Scalar reference: the
    // integer dp4a tree per 32-value group, then the f16 scale product and a
    // sequential sum (the kernel reduces the same terms through warp trees, so
    // the tolerance is reshuffling error, not a different formula).
    const int K = 8192, N = 256, ng = K / 32;
    const float post_silu_scale = 0.25f;
    std::vector<int8_t> w8((size_t)N * K);
    std::vector<uint16_t> wsc_t((size_t)N * ng);
    for (size_t i = 0; i < w8.size(); i++) {
        const int v = (int)(rnd((int)i + 9100) * 96.f);
        w8[i] = (int8_t)std::max(-127, std::min(127, v));
    }
    for (size_t i = 0; i < wsc_t.size(); i++) {
        wsc_t[i] = ggml_float_to_half(0.0007f + 0.0001f * (float)(i % 11));
    }
    int8_t * d_w8 = dev<int8_t>(q, w8.size());
    uint16_t * d_wsct = dev<uint16_t>(q, wsc_t.size());
    up(q, d_w8, w8);
    up(q, d_wsct, wsc_t);
    for (int M : {2, 5, 9}) {
        std::vector<int8_t> xq((size_t)M * K);
        std::vector<uint16_t> asa((size_t)M * ng);
        for (size_t i = 0; i < xq.size(); i++) {
            const int v = (int)(rnd((int)i + 1234 + M * 17) * 110.f);
            xq[i] = (int8_t)std::max(-127, std::min(127, v));
        }
        for (size_t i = 0; i < asa.size(); i++) {
            asa[i] = ggml_float_to_half(0.0005f + 0.0002f * (float)(i % 7));
        }
        int8_t * d_xq = dev<int8_t>(q, xq.size());
        uint16_t * d_asa = dev<uint16_t>(q, asa.size());
        float * d_out = dev<float>(q, (size_t)M * N);
        up(q, d_xq, xq);
        up(q, d_asa, asa);
        const bool launched =
                q4_hc_down_quant_rows_launch(q, d_xq, d_asa, d_w8, d_wsct, d_out, M, K, N, post_silu_scale);
        q.wait();
        if (!launched) {
            char fn[32];
            std::snprintf(fn, sizeof(fn), "q4_hc_down_rows M%d", M);
            fail(fn, "launcher declined geometry");
            free(d_xq, q);
            free(d_asa, q);
            free(d_out, q);
            continue;
        }
        std::vector<float> got((size_t)M * N);
        down(q, got, d_out);
        std::vector<float> exp((size_t)M * N);
        for (int m = 0; m < M; m++) {
            for (int n = 0; n < N; n++) {
                float tot = 0.f;
                for (int g = 0; g < ng; g++) {
                    int32_t qd = 0;
                    for (int i = 0; i < 32; i++) {
                        qd += (int32_t)xq[(size_t)m * K + (size_t)g * 32 + i]
                              * (int32_t)w8[(size_t)n * K + (size_t)g * 32 + i];
                    }
                    tot += ggml_half_to_float(asa[(size_t)m * ng + g])
                           * ggml_half_to_float(wsc_t[(size_t)n * ng + g]) * (float)qd;
                }
                const float v = tot * post_silu_scale;
                exp[(size_t)m * N + n] = v / (1.0f + std::exp(-v));
            }
        }
        char name[32];
        std::snprintf(name, sizeof(name), "q4_hc_down_rows M%d", M);
        check_f32(name, got, exp, 5e-4, 1e-3);
        free(d_xq, q);
        free(d_asa, q);
        free(d_out, q);
    }
    // Outside the fixed 35B geometry the launcher must decline (no launch).
    int8_t * d_x = dev<int8_t>(q, (size_t)K);
    uint16_t * d_s = dev<uint16_t>(q, (size_t)ng);
    float * d_o = dev<float>(q, (size_t)N * 8);
    const bool bad_geom =
            q4_hc_down_quant_rows_launch(q, nullptr, d_s, d_w8, d_wsct, d_o, 5, K, N, post_silu_scale)
            || q4_hc_down_quant_rows_launch(q, d_x, d_s, d_w8, d_wsct, d_o, 5, K, 128, post_silu_scale)
            || q4_hc_down_quant_rows_launch(q, d_x, d_s, d_w8, d_wsct, d_o, 1, K, N, post_silu_scale);
    if (bad_geom) {
        fail("q4_hc_down_rows geom", "accepted unsupported shape");
    } else {
        std::printf("%-32s %s\n", "q4_hc_down_rows geom", "OK");
    }
    free(d_x, q);
    free(d_s, q);
    free(d_o, q);
    free(d_w8, q);
    free(d_wsct, q);
}

// ---------------------------------------------------------------------------
static void test_q4_hc_prefill_siluq(queue & q) {
    // Fused silu(lo*scale) + per-32 grouped-int8 quant must match
    // q4_silu_scale_launch followed by the act_quant_grp formula bit-for-bit.
    const int n_tok = 2, lowr = 256, ng = lowr / 32;
    const float scale = 0.25f;
    std::vector<float> lo((size_t)n_tok * lowr);
    for (size_t i = 0; i < lo.size(); i++) lo[i] = rnd((int)i + 36000) * 2.0f;
    for (int i = 0; i < 32; i++) lo[(size_t)i] = 0.f;
    float * d_ref = dev<float>(q, lo.size()), *d_lo = dev<float>(q, lo.size());
    int8_t * d_xq = dev<int8_t>(q, lo.size());
    uint16_t * d_asa = dev<uint16_t>(q, (size_t)n_tok * ng);
    up(q, d_ref, lo); up(q, d_lo, lo);
    q4_silu_scale_launch(q, d_ref, (int)lo.size(), scale);
    const bool ok = q4_hc_prefill_siluq_launch(q, d_lo, d_xq, d_asa, n_tok, lowr, scale);
    q.wait();
    if (!ok) {
        fail("q4_hc_prefill_siluq", "launcher declined geometry");
    } else {
        std::vector<float> sref(lo.size());
        std::vector<int8_t> xq(lo.size());
        std::vector<uint16_t> asa((size_t)n_tok * ng);
        down(q, sref, d_ref); down(q, xq, d_xq); down(q, asa, d_asa);
        int badq = 0, bada = 0;
        for (int m = 0; m < n_tok; m++) {
            for (int g = 0; g < ng; g++) {
                float mx = 0.f;
                for (int i = 0; i < 32; i++)
                    mx = std::max(mx, std::fabs(sref[(size_t)m * lowr + g * 32 + i]));
                const float sc = mx > 0.f ? mx / 127.0f : 1.0f;
                const float inv = 1.0f / sc;
                sycl::half hs(sc);
                uint16_t bits;
                std::memcpy(&bits, &hs, sizeof(bits));
                bada += (asa[(size_t)m * ng + g] != bits);
                for (int i = 0; i < 32; i++) {
                    const float v = sref[(size_t)m * lowr + g * 32 + i];
                    int qi = (int)std::round(v * inv);
                    qi = std::max(-127, std::min(127, qi));
                    badq += (xq[(size_t)m * lowr + g * 32 + i] != (int8_t)qi);
                }
            }
        }
        if (badq || bada) {
            std::printf("%-32s FAIL badq=%d bada=%d\n", "q4_hc_prefill_siluq", badq, bada);
            g_fail++;
        } else {
            std::printf("%-32s n=%d bit-identical OK\n", "q4_hc_prefill_siluq", (int)lo.size());
        }
    }
    free(d_ref, q); free(d_lo, q); free(d_xq, q); free(d_asa, q);
}

// ---------------------------------------------------------------------------
static void test_q4_hc_sublayer_coop(queue & q) {
    // Round-12 cooperative HC sublayer: one 32x1024 persistent grid executes
    // combine+norm+quant (optional), down+silu and up+mix+inject with grid
    // barriers.  Compare every output bit-exactly against the three existing
    // launchers, for do_combine on/off, Q8_0 (raw and preconverted) and F32
    // injects, and repeat on the same barrier slot (monotonic generation).
    if ((int)q.get_device().get_info<sycl::info::device::max_work_group_size>() < 1024) {
        std::printf("%-32s SKIP (needs a 1024-thread work-group)\n", "q4_hc_sublayer_coop");
        return;
    }
    const int hc = 4, n_embd = 2048, hc_dim = hc * n_embd, lowr = 256, iN = hc, iK = hc_dim;
    const int ngd = hc_dim / 32, NUP = hc * n_embd, ngup = lowr / 32;
    const float eps = 1e-6f, inv_hc = 1.0f / (float)hc;
    std::vector<float> res0((size_t)hc_dim), blk((size_t)n_embd), inj_old((size_t)hc);
    std::vector<float> nw((size_t)hc * n_embd);
    for (size_t i = 0; i < res0.size(); i++) res0[i] = rnd((int)i + 11000) * 0.5f;
    for (size_t i = 0; i < blk.size(); i++) blk[i] = rnd((int)i + 12000) * 0.5f;
    for (size_t i = 0; i < inj_old.size(); i++) inj_old[i] = rnd((int)i + 13000);
    for (size_t i = 0; i < nw.size(); i++) nw[i] = 0.4f + 0.03f * (float)(i % 9);
    std::vector<int8_t> dw8((size_t)lowr * hc_dim), uw8((size_t)NUP * lowr);
    for (size_t i = 0; i < dw8.size(); i++) {
        dw8[i] = (int8_t)std::max(-127, std::min(127, (int)(rnd((int)i + 14000) * 60.f)));
    }
    for (size_t i = 0; i < uw8.size(); i++) {
        uw8[i] = (int8_t)std::max(-127, std::min(127, (int)(rnd((int)i + 15000) * 60.f)));
    }
    std::vector<uint16_t> dwsc((size_t)ngd * lowr), dwsc_t((size_t)lowr * ngd), uwsc((size_t)ngup * NUP);
    for (size_t i = 0; i < dwsc.size(); i++) dwsc[i] = ggml_float_to_half(0.0005f + 0.0001f * (float)(i % 17));
    for (int row = 0; row < lowr; row++) {
        for (int g = 0; g < ngd; g++) dwsc_t[(size_t)row * ngd + g] = dwsc[(size_t)g * lowr + row];
    }
    for (size_t i = 0; i < uwsc.size(); i++) uwsc[i] = ggml_float_to_half(0.0004f + 0.00008f * (float)(i % 13));

    // Q8_0 inject weights (rows=hc, K=hc_dim, 34-byte blocks) and the exact
    // preconverted F32 store the forward's PF_Q4_HC_INJ_F32 path builds.
    const int nb = hc_dim / 32;
    std::vector<uint8_t> wq((size_t)iN * nb * 34);
    std::vector<float> wf((size_t)iN * hc_dim);
    for (int n = 0; n < iN; n++) {
        for (int b = 0; b < nb; b++) {
            block_q8_0 * q8 = (block_q8_0 *)&wq[((size_t)n * nb + b) * 34];
            q8->d = ggml_float_to_half(0.004f + 0.0002f * (float)(b % 23));
            const float sc = ggml_half_to_float(q8->d);
            for (int i = 0; i < 32; i++) {
                int c = (int)(rnd(n * 5000 + b * 32 + i + 16000) * 100.f);
                q8->qs[i] = (int8_t)std::max(-127, std::min(127, c));
                wf[(size_t)n * hc_dim + (size_t)b * 32 + i] = sc * (float)q8->qs[i];
            }
        }
    }
    std::vector<float> wi((size_t)iN * hc_dim);
    for (size_t i = 0; i < wi.size(); i++) wi[i] = rnd((int)i + 17000) * 0.2f;

    float * d_res0 = dev<float>(q, res0.size());
    float * d_res_ref = dev<float>(q, res0.size());
    float * d_res_got = dev<float>(q, res0.size());
    float * d_blk = dev<float>(q, blk.size());
    float * d_inj_old = dev<float>(q, inj_old.size());
    float * d_inj_ref = dev<float>(q, inj_old.size());
    float * d_inj_got = dev<float>(q, inj_old.size());
    float * d_nw = dev<float>(q, nw.size());
    int8_t * d_dw8 = dev<int8_t>(q, dw8.size());
    uint16_t * d_dwsc = dev<uint16_t>(q, dwsc.size());
    uint16_t * d_dwsct = dev<uint16_t>(q, dwsc_t.size());
    int8_t * d_uw8 = dev<int8_t>(q, uw8.size());
    uint16_t * d_uwsc = dev<uint16_t>(q, uwsc.size());
    void * d_wq = malloc_device(wq.size(), q);
    float * d_wf = dev<float>(q, wf.size());
    float * d_wi = dev<float>(q, wi.size());
    up(q, d_res0, res0);
    up(q, d_blk, blk);
    up(q, d_inj_old, inj_old);
    up(q, d_nw, nw);
    up(q, d_dw8, dw8);
    up(q, d_dwsc, dwsc);
    up(q, d_dwsct, dwsc_t);
    up(q, d_uw8, uw8);
    up(q, d_uwsc, uwsc);
    q.memcpy(d_wq, wq.data(), wq.size()).wait();
    up(q, d_wf, wf);
    up(q, d_wi, wi);

    float * d_xn_ref = dev<float>(q, hc_dim), * d_xn_got = dev<float>(q, hc_dim);
    float * d_lo_ref = dev<float>(q, lowr), * d_lo_got = dev<float>(q, lowr);
    float * d_mix_ref = dev<float>(q, n_embd), * d_mix_got = dev<float>(q, n_embd);
    float * d_gate_ref = dev<float>(q, NUP), * d_gate_got = dev<float>(q, NUP);
    int8_t * d_xq_ref = dev<int8_t>(q, hc_dim), * d_xq_got = dev<int8_t>(q, hc_dim);
    uint16_t * d_asa_ref = dev<uint16_t>(q, ngd), * d_asa_got = dev<uint16_t>(q, ngd);
    uint32_t * d_bar = dev<uint32_t>(q, 64);
    q.memset(d_bar, 0, 64 * sizeof(uint32_t)).wait();

    setenv("PF_Q4_HCN_WG", "1024", 1);
    setenv("PF_Q4_HCN_FAST", "1", 1);
    setenv("PF_Q4_HCDN_DIST", "1", 1);
    setenv("PF_Q4_HC_COOP", "1", 1);
    setenv("PF_Q4_HC_COOP_WGS", "32", 1);

    auto run_case = [&](const char * tag, const void * iw, const float * iw_f32, uint32_t type, int ixs) {
        // Reference: three separate launches.
        up(q, d_res_ref, res0);
        up(q, d_inj_ref, inj_old);
        q4_hc_combine_norm_quant_launch(q, d_res_ref, d_blk, d_inj_old, d_nw, d_xn_ref, d_xq_ref, d_asa_ref, 1,
                                        n_embd, hc, eps)
                .wait();
        const bool down_ok =
                q4_hc_down_quant_launch(q, d_xq_ref, d_asa_ref, d_dw8, d_dwsc, d_lo_ref, hc_dim, lowr, inv_hc,
                                        d_dwsct);
        q.wait();
        if (!down_ok) {
            fail(tag, "reference down launcher declined geometry");
            return;
        }
        q4_hc_up_mix_inject_launch(q, d_uw8, d_uwsc, d_lo_ref, d_gate_ref, iw, type, d_xn_ref, ixs, d_inj_ref, hc,
                                   iK, iN, d_xn_ref, d_mix_ref, n_embd, hc, iw_f32)
                .wait();
        std::vector<float> r_ref, xn_ref, lo_ref, mix_ref, gate_ref, inj_ref;
        r_ref.resize(res0.size());
        xn_ref.resize(hc_dim);
        lo_ref.resize(lowr);
        mix_ref.resize(n_embd);
        gate_ref.resize(NUP);
        inj_ref.resize(iN);
        down(q, r_ref, d_res_ref);
        down(q, xn_ref, d_xn_ref);
        down(q, lo_ref, d_lo_ref);
        down(q, mix_ref, d_mix_ref);
        down(q, gate_ref, d_gate_ref);
        down(q, inj_ref, d_inj_ref);
        std::vector<int8_t> xq_ref(hc_dim);
        std::vector<uint16_t> asa_ref(ngd);
        down(q, xq_ref, d_xq_ref);
        down(q, asa_ref, d_asa_ref);

        // Cooperative: combine + down + up in one kernel (alias inject old/new
        // as the forward does: phase A reads d_inj before phase C writes it).
        up(q, d_res_got, res0);
        up(q, d_inj_got, inj_old);
        const bool launched = q4_hc_sublayer_coop_launch(
                q, true, d_res_got, d_blk, d_inj_got, d_nw, d_xn_got, d_xq_got, d_asa_got, eps, d_dw8, d_dwsct,
                d_lo_got, d_uw8, d_uwsc, d_gate_got, iw, iw_f32, type, d_xn_got, ixs, d_inj_got, iK, iN, d_mix_got,
                hc, n_embd, lowr, inv_hc, d_bar);
        q.wait();
        if (!launched) {
            fail(tag, "coop launcher declined geometry");
            return;
        }
        std::vector<float> r_got(res0.size()), xn_got(hc_dim), lo_got(lowr), mix_got(n_embd), gate_got(NUP),
                inj_got(iN);
        down(q, r_got, d_res_got);
        down(q, xn_got, d_xn_got);
        down(q, lo_got, d_lo_got);
        down(q, mix_got, d_mix_got);
        down(q, gate_got, d_gate_got);
        down(q, inj_got, d_inj_got);
        std::vector<int8_t> xq_got(hc_dim);
        std::vector<uint16_t> asa_got(ngd);
        down(q, xq_got, d_xq_got);
        down(q, asa_got, d_asa_got);
        std::string pre(tag);
        check_f32((pre + " res").c_str(), r_got, r_ref, 0.0, 0.0);
        check_f32((pre + " xn").c_str(), xn_got, xn_ref, 0.0, 0.0);
        check_i8((pre + " xq").c_str(), xq_got, xq_ref);
        check_f32((pre + " lo").c_str(), lo_got, lo_ref, 0.0, 0.0);
        check_f32((pre + " mix").c_str(), mix_got, mix_ref, 0.0, 0.0);
        check_f32((pre + " gate").c_str(), gate_got, gate_ref, 0.0, 0.0);
        check_f32((pre + " inj").c_str(), inj_got, inj_ref, 0.0, 0.0);
        bool asa_ok = asa_got.size() == asa_ref.size();
        for (size_t i = 0; asa_ok && i < asa_got.size(); i++) asa_ok = asa_got[i] == asa_ref[i];
        std::printf("%-32s n=%-6zu %s\n", (pre + " asa").c_str(), asa_got.size(), asa_ok ? "OK" : "FAIL");
        if (!asa_ok) g_fail++;

        // Second launch on the same slot (and the down+up-only form from the
        // already prequantized activation): exercises the monotonic barrier
        // generation across launches and the do_combine=false phase layout.
        up(q, d_inj_got, inj_old);
        // d_xn_got/d_xq_got/d_asa_got already hold the reference-identical
        // combine outputs from the first launch; use them as the prepared
        // activation for do_combine=false.
        const bool launched2 = q4_hc_sublayer_coop_launch(
                q, false, nullptr, nullptr, nullptr, nullptr, d_xn_got, d_xq_got, d_asa_got, eps, d_dw8,
                d_dwsct, d_lo_got, d_uw8, d_uwsc, d_gate_got, iw, iw_f32, type, d_xn_got, ixs, d_inj_got, iK,
                iN, d_mix_got, hc, n_embd, lowr, inv_hc, d_bar);
        q.wait();
        if (!launched2) {
            fail(tag, "coop do_combine=false declined geometry");
            return;
        }
        std::vector<float> lo2(lowr), mix2(n_embd), inj2(iN);
        down(q, lo2, d_lo_got);
        down(q, mix2, d_mix_got);
        down(q, inj2, d_inj_got);
        check_f32((pre + " d2 lo").c_str(), lo2, lo_ref, 0.0, 0.0);
        check_f32((pre + " d2 mix").c_str(), mix2, mix_ref, 0.0, 0.0);
        check_f32((pre + " d2 inj").c_str(), inj2, inj_ref, 0.0, 0.0);
    };

    // Q8_0 with the exact-order preconverted F32 store (the A770 default).
    run_case("q4_coop_q8_f32", d_wq, d_wf, 8, hc_dim);
    // Raw Q8_0 inject (PF_Q4_HC_INJ_F32=0) and a second launch on the same slot.
    run_case("q4_coop_q8_raw", d_wq, nullptr, 8, hc_dim);
    // F32 inject: float4 path (aligned x/weights, ixs multiple of 4) and scalar.
    run_case("q4_coop_f32v4", d_wi, nullptr, 0, hc_dim);
    run_case("q4_coop_f32s", d_wi, nullptr, 0, 1);

    unsetenv("PF_Q4_HC_COOP_WGS");
    unsetenv("PF_Q4_HC_COOP");
    unsetenv("PF_Q4_HCDN_DIST");
    unsetenv("PF_Q4_HCN_FAST");
    unsetenv("PF_Q4_HCN_WG");
    free(d_res0, q); free(d_res_ref, q); free(d_res_got, q); free(d_blk, q);
    free(d_inj_old, q); free(d_inj_ref, q); free(d_inj_got, q); free(d_nw, q);
    free(d_dw8, q); free(d_dwsc, q); free(d_dwsct, q); free(d_uw8, q); free(d_uwsc, q);
    sycl::free(d_wq, q); free(d_wf, q); free(d_wi, q);
    free(d_xn_ref, q); free(d_xn_got, q); free(d_lo_ref, q); free(d_lo_got, q);
    free(d_mix_ref, q); free(d_mix_got, q); free(d_gate_ref, q); free(d_gate_got, q);
    free(d_xq_ref, q); free(d_xq_got, q); free(d_asa_ref, q); free(d_asa_got, q); free(d_bar, q);
}

// ---------------------------------------------------------------------------
static void test_embed_launch(queue & q) {
    // Persistent-grid embed: device-side row/partial-row limits, image-row
    // override, partial tail superblock (896 = 3 buffers of 256), and the
    // inactive-token slots left untouched.
    const int n_embd = 896, nv = 8;
    const int nblk = (n_embd + 31) / 32;
    const size_t row_bytes = (size_t)nblk * 34;
    std::vector<char> table((size_t)nv * row_bytes, 0);
    for (int r = 0; r < nv; r++) {
        char * rp = table.data() + (size_t)r * row_bytes;
        for (int b = 0; b < nblk; b++) {
            block_q8_0 * q8 = reinterpret_cast<block_q8_0 *>(rp + (size_t)b * 34);
            q8->d = ggml_float_to_half(0.01f * (float)(r + 1) * (float)(b % 3 + 1));
            for (int i = 0; i < 32; i++) {
                q8->qs[i] = (int8_t)(((r * 37 + b * 11 + i * 5) % 255) - 127);
            }
        }
    }
    char * d_table = (char *)dev<char>(q, table.size());
    q.memcpy(d_table, table.data(), table.size()).wait();

    std::vector<float> img((size_t)2 * n_embd);
    for (size_t i = 0; i < img.size(); i++) img[i] = 0.25f * (float)((int)i % 17) - 1.f;
    float * d_img = dev<float>(q, img.size());
    up(q, d_img, img);

    auto ref_elem = [&](int tok, int col) -> float {
        const char * rp = table.data() + (size_t)tok * row_bytes + (size_t)(col >> 5) * 34;
        const block_q8_0 * q8 = reinterpret_cast<const block_q8_0 *>(rp);
        return ggml_half_to_float(q8->d) * (float)q8->qs[col & 31];
    };

    // Case 1: two partial rows in a tpb=4 chunk (row 0 has 4 tokens, row 1 has
    // 2), token 1 of row 0 uses the image-row override, and slots 6/7 are
    // inactive and must stay sentinel.
    {
        step_info hi{};
        hi.n_rows = 2;
        hi.n_real = 4;
        hi.tpb = 4;
        hi.n_real_row[0] = 4;
        hi.n_real_row[1] = 2;
        for (int i = 0; i < kMaxB * kMaxT; i++) hi.img_row[i] = -1;
        for (int i = 0; i < 8; i++) hi.tokens[i] = (i + 1) % nv;
        hi.img_row[1] = 1;
        hi.img_embd = d_img;
        step_info * d_info = (step_info *)dev<char>(q, sizeof(step_info));
        q.memcpy(d_info, &hi, sizeof(step_info)).wait();
        std::vector<float> sentinel((size_t)8 * n_embd, -999.f), got((size_t)8 * n_embd, -999.f);
        float * d_out = dev<float>(q, sentinel.size());
        up(q, d_out, sentinel);
        embed_launch(q, d_table, 8, d_info, d_out, n_embd, row_bytes);
        down(q, got, d_out);
        int bad = 0;
        for (int t = 0; t < 8; t++) {
            const int row = t / hi.tpb;
            const int sub = t - row * hi.tpb;
            const bool active = row < hi.n_rows && sub < hi.n_real_row[row];
            for (int col = 0; col < n_embd; col++) {
                const float exp = active ? (hi.img_row[t] >= 0 ? img[(size_t)1 * n_embd + col] : ref_elem(hi.tokens[t], col))
                                         : -999.f;
                if (got[(size_t)t * n_embd + col] != exp) bad++;
            }
        }
        std::printf("%-32s bad=%d %s\n", "embed_launch partial/img rows", bad, bad ? "FAIL" : "OK");
        if (bad) g_fail++;
        sycl::free(d_out, q);
        sycl::free(d_info, q);
    }
    // Case 2: decode-like tpb=1 single row; only that row written.
    {
        step_info hi{};
        hi.n_rows = 1;
        hi.n_real = 1;
        hi.tpb = 1;
        for (int i = 0; i < kMaxB * kMaxT; i++) hi.img_row[i] = -1;
        hi.tokens[0] = 5;
        step_info * d_info = (step_info *)dev<char>(q, sizeof(step_info));
        q.memcpy(d_info, &hi, sizeof(step_info)).wait();
        std::vector<float> sentinel((size_t)4 * n_embd, -7.f), got((size_t)4 * n_embd, -7.f);
        float * d_out = dev<float>(q, sentinel.size());
        up(q, d_out, sentinel);
        embed_launch(q, d_table, 8, d_info, d_out, n_embd, row_bytes);
        down(q, got, d_out);
        int bad = 0;
        for (int col = 0; col < n_embd; col++) {
            if (got[col] != ref_elem(5, col)) bad++;
            for (int t = 1; t < 4; t++) {
                if (got[(size_t)t * n_embd + col] != -7.f) bad++;
            }
        }
        std::printf("%-32s bad=%d %s\n", "embed_launch decode row", bad, bad ? "FAIL" : "OK");
        if (bad) g_fail++;
        // PF_EMBED_PERSIST=0 (old fixed max grid) must produce the same row.
        setenv("PF_EMBED_PERSIST", "0", 1);
        std::vector<float> got_old((size_t)4 * n_embd, -7.f);
        up(q, d_out, sentinel);
        embed_launch(q, d_table, 8, d_info, d_out, n_embd, row_bytes);
        down(q, got_old, d_out);
        unsetenv("PF_EMBED_PERSIST");
        int bad_old = 0;
        for (int col = 0; col < n_embd; col++) {
            if (got_old[col] != got[col]) bad_old++;
            for (int t = 1; t < 4; t++) {
                if (got_old[(size_t)t * n_embd + col] != -7.f) bad_old++;
            }
        }
        std::printf("%-32s bad=%d %s\n", "embed_launch persist=0 arm", bad_old, bad_old ? "FAIL" : "OK");
        if (bad_old) g_fail++;
        sycl::free(d_out, q);
        sycl::free(d_info, q);
    }
    sycl::free(d_table, q);
    sycl::free(d_img, q);
}

// ---------------------------------------------------------------------------
static void test_mtp_capture_argmax(queue & q) {
    const int n_rows = 3, n = 41;
    std::vector<float> src((size_t)n_rows * n);
    for (size_t i = 0; i < src.size(); i++) src[i] = rnd((int)i);
    float * d_src = dev<float>(q, src.size()), *d_dst = dev<float>(q, src.size());
    up(q, d_src, src);
    mtp_capture_launch(q, d_src, d_dst, n_rows, n);
    std::vector<float> got(src.size());
    down(q, got, d_dst);
    check_f32("mtp_capture_launch", got, src, 0.0);

    // argmax: an exact tie goes to the lower index; a later value wins.
    const int M = 2, nv = 257;
    std::vector<float> logits((size_t)M * nv, -5.f);
    logits[(size_t)0 * nv + 200] = 4.0f;
    logits[(size_t)1 * nv + 17] = 3.0f;
    logits[(size_t)1 * nv + 200] = 3.0f; // tie: lower index wins
    float * d_l = dev<float>(q, logits.size());
    int32_t * d_i = dev<int32_t>(q, M);
    float * d_v = dev<float>(q, M);
    up(q, d_l, logits);
    mtp_argmax_launch(q, d_l, nv, d_i, d_v, M);
    std::vector<int32_t> ids(M);
    std::vector<float> vals(M);
    down(q, ids, d_i);
    down(q, vals, d_v);
    check_i32("mtp_argmax_launch ids", ids, {200, 17});
    // One-row wide scan: exercises the unrolled M==1 kernel with an exact tie
    // at the lowest index that must win.
    {
        const int nn = 20000;
        std::vector<float> big((size_t)nn, -3.f);
        big[0] = 2.5f;
        big[7000] = 9.0f;
        big[15000] = 9.0f;
        float * d_big = dev<float>(q, big.size());
        int32_t * d_bi = dev<int32_t>(q, 1);
        float * d_bv = dev<float>(q, 1);
        up(q, d_big, big);
        setenv("PF_Q4_ARGMAX_UNROLL", "0", 1);
        mtp_argmax_launch(q, d_big, nn, d_bi, d_bv, 1);
        int32_t gi0 = 0;
        float gv0 = 0;
        q.memcpy(&gi0, d_bi, 4).wait();
        q.memcpy(&gv0, d_bv, 4).wait();
        setenv("PF_Q4_ARGMAX_UNROLL", "1", 1);
        mtp_argmax_launch(q, d_big, nn, d_bi, d_bv, 1);
        int32_t gi = 0;
        float gv = 0;
        q.memcpy(&gi, d_bi, 4).wait();
        q.memcpy(&gv, d_bv, 4).wait();
        const bool ok = gi == 7000 && gv == 9.0f && gi == gi0 && std::memcmp(&gv, &gv0, 4) == 0;
        std::printf("%-32s idx=%d val=%g old=%d %s\n", "mtp_argmax_launch M1 tie", (int)gi, (double)gv, (int)gi0,
                    ok ? "OK" : "FAIL");
        if (!ok) g_fail++;
        unsetenv("PF_Q4_ARGMAX_UNROLL");
        free(d_big, q); free(d_bi, q); free(d_bv, q);
    }
    check_f32("mtp_argmax_launch vals", vals, {4.0f, 3.0f}, 0.0);
    free(d_src, q); free(d_dst, q); free(d_l, q); free(d_i, q); free(d_v, q);
}

// ---------------------------------------------------------------------------
static void test_w4_split(queue & q) {
    const int M = 2, K = 34; // K/2 = 17, an odd tail per row
    std::vector<int8_t> axg((size_t)M * K);
    for (size_t i = 0; i < axg.size(); i++) axg[i] = (int8_t)((int)(i * 7) % 200 - 100);
    int8_t * d_g = dev<int8_t>(q, axg.size()), *d_e = dev<int8_t>(q, (size_t)M * (K / 2)),
           *d_o = dev<int8_t>(q, (size_t)M * (K / 2));
    up(q, d_g, axg);
    w4_split_act_launch(q, d_g, d_e, d_o, M, K);
    std::vector<int8_t> e((size_t)M * (K / 2)), o((size_t)M * (K / 2));
    down(q, e, d_e);
    down(q, o, d_o);
    std::vector<int8_t> ee(e.size()), eo(o.size());
    for (int m = 0; m < M; m++) {
        for (int j = 0; j < K / 2; j++) {
            ee[(size_t)m * (K / 2) + j] = axg[(size_t)m * K + 2 * j];
            eo[(size_t)m * (K / 2) + j] = axg[(size_t)m * K + 2 * j + 1];
        }
    }
    check_i8("w4_split_act even", e, ee);
    check_i8("w4_split_act odd", o, eo);
    free(d_g, q); free(d_e, q); free(d_o, q);
}

// ---------------------------------------------------------------------------
static void test_vit_elementwise(queue & q) {
    const int rows = 3, cols = 11;
    std::vector<float> g((size_t)rows * cols), u((size_t)rows * cols), y((size_t)rows * cols), xv((size_t)rows * cols),
        bias(cols);
    for (size_t i = 0; i < g.size(); i++) g[i] = rnd((int)i);
    for (size_t i = 0; i < u.size(); i++) u[i] = rnd((int)i + 300);
    for (size_t i = 0; i < y.size(); i++) y[i] = rnd((int)i + 600);
    for (size_t i = 0; i < xv.size(); i++) xv[i] = rnd((int)i + 900);
    for (int i = 0; i < cols; i++) bias[i] = rnd(i + 1200) * 0.1f;

    // gelu / quick_gelu / erf gelu: compare all three against their formulas.
    for (int which = 0; which < 3; which++) {
        std::vector<float> v((size_t)rows * cols);
        for (size_t i = 0; i < v.size(); i++) v[i] = rnd((int)i + which * 1000);
        std::vector<float> ev = v;
        float * d_v = dev<float>(q, v.size());
        up(q, d_v, v);
        if (which == 0) {
            vit_gelu_launch(q, d_v, (int)v.size());
            for (auto & a : ev) {
                const float x3 = a * a * a;
                a = 0.5f * a * (1.0f + std::tanh(0.7978845608028654f * (a + 0.044715f * x3)));
            }
        } else if (which == 1) {
            vit_quick_gelu_launch(q, d_v, (int)v.size());
            for (auto & a : ev) a = a / (1.0f + std::exp(-1.702f * a));
        } else {
            vit_gelu_errf_launch(q, d_v, (int)v.size());
            for (auto & a : ev) a = 0.5f * a * (1.0f + std::erf(a / std::sqrt(2.0f)));
        }
        std::vector<float> gv(v.size());
        down(q, gv, d_v);
        check_f32(which == 0 ? "vit_gelu_launch" : (which == 1 ? "vit_quick_gelu_launch" : "vit_gelu_errf_launch"),
                  gv, ev, 1e-6, 1e-3);
        free(d_v, q);
    }

    // silu_mul
    float * d_g = dev<float>(q, g.size()), *d_u = dev<float>(q, u.size()), *d_o = dev<float>(q, g.size());
    up(q, d_g, g); up(q, d_u, u);
    vit_silu_mul_launch(q, d_g, d_u, cols, d_o, rows, cols);
    std::vector<float> got(g.size());
    down(q, got, d_o);
    std::vector<float> exp(g.size());
    for (size_t i = 0; i < g.size(); i++) exp[i] = silu_(g[i]) * u[i];
    check_f32("vit_silu_mul_launch", got, exp, 1e-6, 1e-3);

    // add_bias / add / copy
    float * d_y = dev<float>(q, y.size()), *d_b = dev<float>(q, bias.size()), *d_x = dev<float>(q, xv.size());
    up(q, d_y, y); up(q, d_b, bias); up(q, d_x, xv);
    vit_add_bias_launch(q, d_y, cols, d_b, rows, cols);
    down(q, got, d_y);
    for (int r = 0; r < rows; r++) for (int c = 0; c < cols; c++) exp[(size_t)r * cols + c] = y[(size_t)r * cols + c] + bias[c];
    check_f32("vit_add_bias_launch", got, exp, 0.0);
    vit_add_launch(q, d_y, cols, d_x, cols, rows, cols);
    down(q, got, d_y);
    for (size_t i = 0; i < y.size(); i++) exp[i] += xv[i];
    check_f32("vit_add_launch", got, exp, 0.0);
    vit_copy_launch(q, d_x, cols, d_o, cols, rows, cols);
    down(q, got, d_o);
    check_f32("vit_copy_launch", got, xv, 0.0);

    // layernorm
    float * d_lnw = dev<float>(q, cols), *d_lnb = dev<float>(q, cols);
    up(q, d_lnw, bias);
    std::vector<float> b2(cols);
    for (int i = 0; i < cols; i++) b2[i] = rnd(i + 1500) * 0.2f;
    float * d_lnb2 = dev<float>(q, cols);
    up(q, d_lnb2, b2);
    vit_layernorm_launch(q, d_x, cols, d_lnw, d_lnb2, d_o, cols, rows, cols, 1e-5f);
    down(q, got, d_o);
    for (int r = 0; r < rows; r++) {
        double mean = 0, var = 0;
        for (int c = 0; c < cols; c++) mean += xv[(size_t)r * cols + c];
        mean /= cols;
        for (int c = 0; c < cols; c++) {
            const double d0 = xv[(size_t)r * cols + c] - mean;
            var += d0 * d0;
        }
        var /= cols;
        const float inv = 1.0f / std::sqrt((float)var + 1e-5f);
        for (int c = 0; c < cols; c++) {
            exp[(size_t)r * cols + c] = (float)((xv[(size_t)r * cols + c] - mean) * inv) * bias[c] + b2[c];
        }
    }
    check_f32("vit_layernorm_launch", got, exp, 1e-5, 1e-3);

    free(d_g, q); free(d_u, q); free(d_o, q); free(d_y, q); free(d_b, q); free(d_x, q);
    free(d_lnw, q); free(d_lnb, q); free(d_lnb2, q);
}

// ---------------------------------------------------------------------------
static void test_at(queue & q) {
    // conv1d: x_frames 6, x_in 3, taps 3, stride 1, pad 1 -> y_frames 6
    const int xf = 6, xi = 3, taps = 3, stride = 1, pad = 1, yf = 6, wo = 4;
    std::vector<float> x((size_t)xf * xi), w((size_t)wo * taps * xi), b(wo);
    for (size_t i = 0; i < x.size(); i++) x[i] = rnd((int)i);
    for (size_t i = 0; i < w.size(); i++) w[i] = rnd((int)i + 300) * 0.1f;
    for (int i = 0; i < wo; i++) b[i] = rnd(i + 700) * 0.1f;
    float * d_x = dev<float>(q, x.size()), *d_w = dev<float>(q, w.size()), *d_b = dev<float>(q, b.size());
    float * d_o = dev<float>(q, (size_t)yf * wo);
    up(q, d_x, x); up(q, d_w, w); up(q, d_b, b);
    at_conv1d_launch(q, d_x, xf, xi, taps, stride, pad, d_w, d_b, d_o, yf, wo);
    std::vector<float> got((size_t)yf * wo), exp(got.size());
    down(q, got, d_o);
    for (int t = 0; t < yf; t++) {
        for (int o = 0; o < wo; o++) {
            double a = b[o];
            for (int tp = 0; tp < taps; tp++) {
                const int fr = t * stride + tp - pad;
                if (fr < 0 || fr >= xf) continue;
                for (int i = 0; i < xi; i++) a += (double)w[(size_t)o * (taps * xi) + (size_t)tp * xi + i] * x[(size_t)fr * xi + i];
            }
            exp[(size_t)t * wo + o] = (float)a;
        }
    }
    check_f32("at_conv1d_launch", got, exp, 1e-6, 1e-3);

    // rope1d on a fused qkv buffer
    const int n_tok = 3, n_head = 2, hd = 4;
    const int stride_qkv = 3 * n_head * hd;
    std::vector<float> qkv((size_t)n_tok * stride_qkv);
    for (size_t i = 0; i < qkv.size(); i++) qkv[i] = rnd((int)i + 900);
    std::vector<float> eq = qkv;
    float * d_qkv = dev<float>(q, qkv.size());
    up(q, d_qkv, qkv);
    at_rope1d_launch(q, d_qkv, stride_qkv, n_tok, n_head, hd, 10000.f);
    down(q, qkv, d_qkv);
    for (int t = 0; t < n_tok; t++) {
        for (int pass = 0; pass < 2; pass++) { // q and k
            for (int h = 0; h < n_head; h++) {
                float * v = &eq[(size_t)t * stride_qkv + (size_t)pass * n_head * hd + (size_t)h * hd];
                const int half = hd / 2;
                for (int i = 0; i < half; i++) {
                    const float ang = (float)t * std::exp2(-2.0f * i / hd * std::log2(10000.f));
                    const float c = std::cos(ang), s = std::sin(ang);
                    const float x0 = v[i], x1 = v[i + half];
                    v[i] = x0 * c - x1 * s;
                    v[i + half] = x0 * s + x1 * c;
                }
            }
        }
    }
    check_f32("at_rope1d_launch", qkv, eq, 1e-5, 1e-3);

    free(d_x, q); free(d_w, q); free(d_b, q); free(d_o, q); free(d_qkv, q);
}

// ---------------------------------------------------------------------------
static void test_df_simple(queue & q) {
    const int rows = 3, n = 17;
    std::vector<float> src((size_t)rows * n), a((size_t)rows * n), b((size_t)rows * n);
    for (size_t i = 0; i < src.size(); i++) src[i] = rnd((int)i);
    for (size_t i = 0; i < a.size(); i++) a[i] = rnd((int)i + 300);
    for (size_t i = 0; i < b.size(); i++) b[i] = rnd((int)i + 600);
    float * d_src = dev<float>(q, src.size()), *d_dst = dev<float>(q, src.size());
    float * d_a = dev<float>(q, a.size()), *d_b = dev<float>(q, b.size()), *d_o = dev<float>(q, a.size());
    up(q, d_src, src); up(q, d_a, a); up(q, d_b, b);
    df_capture_launch(q, d_src, d_dst, rows, n, n);
    std::vector<float> got(src.size());
    down(q, got, d_dst);
    check_f32("df_capture_launch", got, src, 0.0);
    df_add_launch(q, d_a, d_b, d_o, rows, n);
    down(q, got, d_o);
    std::vector<float> exp(a.size());
    for (size_t i = 0; i < a.size(); i++) exp[i] = a[i] + b[i];
    check_f32("df_add_launch", got, exp, 0.0);
    free(d_src, q); free(d_dst, q); free(d_a, q); free(d_b, q); free(d_o, q);
}

// ---------------------------------------------------------------------------
static void test_moe_csr_build(queue & q) {
    const int n_expert = 17, n_pairs = 15;
    std::vector<int32_t> ids{0, 16, 3, 3, 16, 0, 7, 7, 7, 16, 3, 1, 16, 7, 0};
    int32_t * d_ids = dev<int32_t>(q, n_pairs), *d_off = dev<int32_t>(q, n_expert + 1),
            *d_cur = dev<int32_t>(q, n_expert), *d_act = dev<int32_t>(q, n_expert + 1),
            *d_nact = dev<int32_t>(q, 1), *d_pair = dev<int32_t>(q, n_pairs);
    up(q, d_ids, ids);
    moe_csr_build_launch(q, d_ids, n_pairs, n_expert, d_off, d_cur, d_act, d_nact, d_pair);
    std::vector<int32_t> off(n_expert + 1), cur(n_expert), act(n_expert + 1), nact(1), pair(n_pairs);
    down(q, off, d_off); down(q, cur, d_cur); down(q, act, d_act); down(q, nact, d_nact); down(q, pair, d_pair);
    std::vector<int32_t> exp_off(n_expert + 1, 0), exp_act;
    for (int e = 0; e < n_expert; e++) exp_off[e + 1] = exp_off[e] + (int)std::count(ids.begin(), ids.end(), e);
    for (int e = 0; e < n_expert; e++) if (exp_off[e + 1] > exp_off[e]) exp_act.push_back(e);
    check_i32("moe_csr_build_off", off, exp_off);
    check_i32("moe_csr_build_cur", cur, std::vector<int32_t>(n_expert, 0));
    const bool na = nact[0] == (int)exp_act.size();
    std::printf("%-32s %s\n", "moe_csr_build_n_active", na ? "OK" : "FAIL");
    if (!na) g_fail++;
    bool act_ok = true;
    for (size_t i = 0; i < exp_act.size(); i++) act_ok = act_ok && act[i] == exp_act[i];
    act_ok = act_ok && act[exp_act.size()] == -1;
    std::printf("%-32s %s\n", "moe_csr_build_active", act_ok ? "OK" : "FAIL");
    if (!act_ok) g_fail++;
    bool pair_ok = true;
    for (int e = 0; e < n_expert; e++) {
        std::vector<int32_t> got(pair.begin() + exp_off[e], pair.begin() + exp_off[e + 1]), exp;
        for (int p = 0; p < n_pairs; p++) if (ids[p] == e) exp.push_back(p);
        std::sort(got.begin(), got.end());
        pair_ok = pair_ok && got == exp;
    }
    std::printf("%-32s %s\n", "moe_csr_build_pair", pair_ok ? "OK" : "FAIL");
    if (!pair_ok) g_fail++;
    free(d_ids, q); free(d_off, q); free(d_cur, q); free(d_act, q); free(d_nact, q); free(d_pair, q);
}

// ---------------------------------------------------------------------------
static void test_moe_csr_build_actq(queue & q) {
    const int n_expert = 17, n_pairs = 15, n_rows = 16, K = 512, ng = K / 32;
    std::vector<int32_t> ids{0, 16, 3, 3, 16, 0, 7, 7, 7, 16, 3, 1, 16, 7, 0};
    int32_t * d_ids = dev<int32_t>(q, n_pairs);
    up(q, d_ids, ids);
    int32_t * d_off = dev<int32_t>(q, n_expert + 1), *d_cur = dev<int32_t>(q, n_expert),
            *d_act = dev<int32_t>(q, n_expert + 1), *d_nact = dev<int32_t>(q, 1),
            *d_pair = dev<int32_t>(q, n_pairs);
    std::vector<float> x((size_t)n_rows * K);
    for (size_t i = 0; i < x.size(); i++) x[i] = rnd((int)i + 7, 3.0f);
    for (int k = 0; k < 32; k++) x[(size_t)(n_rows - 1) * K + (size_t)(K - 32 + k)] = 0.f;
    float * d_x = dev<float>(q, x.size());
    up(q, d_x, x);
    int8_t * d_xq1 = dev<int8_t>(q, x.size()), *d_xq2 = dev<int8_t>(q, x.size());
    uint16_t * d_asa1 = dev<uint16_t>(q, (size_t)n_rows * ng), *d_asa2 = dev<uint16_t>(q, (size_t)n_rows * ng);
    float * d_xs1 = dev<float>(q, (size_t)n_rows * ng), *d_xs2 = dev<float>(q, (size_t)n_rows * ng);
    moe_actq_launch(q, d_x, K, n_rows, K, d_xq1, d_asa1, d_xs1);
    moe_csr_build_launch(q, d_ids, n_pairs, n_expert, d_off, d_cur, d_act, d_nact, d_pair);
    std::vector<int32_t> off(n_expert + 1), cur(n_expert), act(n_expert + 1), nact(1), pair(n_pairs);
    down(q, off, d_off);
    down(q, cur, d_cur);
    down(q, act, d_act);
    down(q, nact, d_nact);
    down(q, pair, d_pair);
    std::vector<int32_t> exp_off(n_expert + 1, 0), exp_act;
    for (int e = 0; e < n_expert; e++) exp_off[e + 1] = exp_off[e] + (int)std::count(ids.begin(), ids.end(), e);
    for (int e = 0; e < n_expert; e++) if (exp_off[e + 1] > exp_off[e]) exp_act.push_back(e);
    // Fused path in a second set of buffers, then compare every output.
    int32_t * d_off2 = dev<int32_t>(q, n_expert + 1), *d_cur2 = dev<int32_t>(q, n_expert),
            *d_act2 = dev<int32_t>(q, n_expert + 1), *d_nact2 = dev<int32_t>(q, 1),
            *d_pair2 = dev<int32_t>(q, n_pairs);
    moe_csr_build_actq_launch(q, d_ids, n_pairs, n_expert, d_off2, d_cur2, d_act2, d_nact2, d_pair2, d_x, K,
                              n_rows, K, d_xq2, d_asa2, d_xs2);
    std::vector<int32_t> off2(n_expert + 1), cur2(n_expert), act2(n_expert + 1), nact2(1), pair2(n_pairs);
    down(q, off2, d_off2);
    down(q, cur2, d_cur2);
    down(q, act2, d_act2);
    down(q, nact2, d_nact2);
    down(q, pair2, d_pair2);
    check_i32("csr_actq_off", off2, exp_off);
    check_i32("csr_actq_cur", cur2, std::vector<int32_t>(n_expert, 0));
    const bool na = nact2[0] == (int)exp_act.size();
    std::printf("%-32s %s\\n", "csr_actq_n_active", na ? "OK" : "FAIL");
    if (!na) g_fail++;
    bool act_ok = true;
    for (size_t i = 0; i < exp_act.size(); i++) act_ok = act_ok && act2[i] == exp_act[i];
    act_ok = act_ok && act2[exp_act.size()] == -1;
    std::printf("%-32s %s\\n", "csr_actq_active", act_ok ? "OK" : "FAIL");
    if (!act_ok) g_fail++;
    bool pair_ok = true;
    for (int e = 0; e < n_expert; e++) {
        std::vector<int32_t> got(pair2.begin() + exp_off[e], pair2.begin() + exp_off[e + 1]), exp;
        for (int p = 0; p < n_pairs; p++) if (ids[p] == e) exp.push_back(p);
        std::sort(got.begin(), got.end());
        pair_ok = pair_ok && got == exp;
    }
    std::printf("%-32s %s\\n", "csr_actq_pair", pair_ok ? "OK" : "FAIL");
    if (!pair_ok) g_fail++;
    std::vector<int8_t> xq1(x.size()), xq2(x.size());
    down(q, xq1, d_xq1);
    down(q, xq2, d_xq2);
    check_i8("csr_actq_xq_bitwise", xq2, xq1);
    std::vector<uint16_t> asa1((size_t)n_rows * ng), asa2((size_t)n_rows * ng);
    std::vector<float> xs1((size_t)n_rows * ng), xs2((size_t)n_rows * ng);
    down(q, asa1, d_asa1);
    down(q, asa2, d_asa2);
    down(q, xs1, d_xs1);
    down(q, xs2, d_xs2);
    bool ab = true, xb = true;
    for (size_t i = 0; i < asa1.size(); i++) ab = ab && asa1[i] == asa2[i];
    for (size_t i = 0; i < xs1.size(); i++) xb = xb && (std::memcmp(&xs1[i], &xs2[i], sizeof(float)) == 0);
    std::printf("%-32s %s\\n", "csr_actq_asa_bitwise", ab ? "OK" : "FAIL");
    if (!ab) g_fail++;
    std::printf("%-32s %s\\n", "csr_actq_xs_bitwise", xb ? "OK" : "FAIL");
    if (!xb) g_fail++;
    free(d_ids, q); free(d_off, q); free(d_cur, q); free(d_act, q); free(d_nact, q); free(d_pair, q);
    free(d_off2, q); free(d_cur2, q); free(d_act2, q); free(d_nact2, q); free(d_pair2, q);
    free(d_x, q); free(d_xq1, q); free(d_xq2, q); free(d_asa1, q); free(d_asa2, q);
    free(d_xs1, q); free(d_xs2, q);
}

// ---------------------------------------------------------------------------
static void test_moe_small(queue & q) {
    const int n_expert = 5, n_pairs = 7;
    std::vector<int32_t> ids{0, 3, 1, 0, 4, 3, 2};
    int32_t * d_ids = dev<int32_t>(q, n_pairs), *d_off = dev<int32_t>(q, n_expert + 1),
            *d_cur = dev<int32_t>(q, n_expert), *d_act = dev<int32_t>(q, n_expert + 1),
            *d_nact = dev<int32_t>(q, 1), *d_pair = dev<int32_t>(q, n_pairs), *d_pos = dev<int32_t>(q, n_pairs);
    up(q, d_ids, ids);
    moe_csr_clear_launch(q, d_off, d_cur, d_act, d_nact, n_expert);
    moe_csr_count_launch(q, d_ids, n_pairs, d_off);
    moe_csr_prefix_launch(q, d_off, d_act, d_nact, n_expert);
    moe_csr_scatter_launch(q, d_ids, d_off, d_cur, d_pair, n_pairs);
    moe_csr_pos_launch(q, d_pair, d_pos, n_pairs);

    std::vector<int32_t> off(n_expert + 1), act(n_expert + 1), nact(1), pair(n_pairs), pos(n_pairs);
    down(q, off, d_off);
    down(q, act, d_act);
    down(q, nact, d_nact);
    down(q, pair, d_pair);
    down(q, pos, d_pos);
    // exclusive prefix over counts [2,1,1,2,1] -> off [0,2,3,4,6,7]
    check_i32("moe_csr_prefix", off, {0, 2, 3, 4, 6, 7});
    check_i32("moe_csr_active", std::vector<int32_t>(act.begin(), act.begin() + 5), {0, 1, 2, 3, 4});
    const bool na = nact[0] == 5;
    std::printf("%-32s %s\n", "moe_csr_n_active", na ? "OK" : "FAIL");
    if (!na) g_fail++;
    // pair list is CSR-ordered: expert e's pairs are its original positions
    std::vector<int32_t> epair{0, 3, 2, 6, 1, 5, 4};
    check_i32("moe_csr_scatter", pair, epair);
    // pos is the inverse
    std::vector<int32_t> epos(n_pairs);
    for (int i = 0; i < n_pairs; i++) epos[pair[i]] = i;
    check_i32("moe_csr_pos", pos, epos);

    // reduce_csr: out[t] += sum_j wts[t*top_k+j] * acc[pos[t*top_k+j]]
    const int top_k = 2, n_tok = 3, n_embd = 4;
    std::vector<float> acc((size_t)n_pairs * n_embd), wts(n_pairs), out((size_t)n_tok * n_embd, 1.f);
    for (size_t i = 0; i < acc.size(); i++) acc[i] = rnd((int)i + 200);
    for (size_t i = 0; i < wts.size(); i++) wts[i] = 0.1f * (float)(i + 1);
    float * d_acc = dev<float>(q, acc.size()), *d_wts = dev<float>(q, wts.size()), *d_out = dev<float>(q, out.size());
    up(q, d_acc, acc); up(q, d_wts, wts); up(q, d_out, out); up(q, d_pos, pos);
    moe_reduce_csr_launch(q, d_acc, d_wts, d_pos, top_k, n_tok, n_embd, n_embd, d_out, n_embd);
    std::vector<float> got(out.size());
    down(q, got, d_out);
    std::vector<float> exp(out.size());
    for (int t = 0; t < n_tok; t++) {
        for (int e = 0; e < n_embd; e++) {
            double a = 1.0;
            for (int j = 0; j < top_k; j++) {
                const int pr = t * top_k + j;
                a += (double)wts[pr] * acc[(size_t)pos[pr] * n_embd + e];
            }
            exp[(size_t)t * n_embd + e] = (float)a;
        }
    }
    check_f32("moe_reduce_csr_launch", got, exp, 1e-6, 1e-3);

    // scatter + silu helpers
    std::vector<float> s((size_t)n_pairs * n_embd);
    for (size_t i = 0; i < s.size(); i++) s[i] = rnd((int)i + 500);
    std::vector<float> dst((size_t)n_pairs * n_embd, -1.f), edst(dst.size(), -1.f);
    float * d_s = dev<float>(q, s.size()), *d_dst = dev<float>(q, dst.size());
    up(q, d_s, s); up(q, d_dst, dst);
    moe_scatter_launch(q, d_s, d_pair, 0, n_pairs, n_embd, d_dst, n_embd);
    down(q, dst, d_dst);
    for (int p = 0; p < n_pairs; p++) {
        for (int c = 0; c < n_embd; c++) edst[(size_t)pair[p] * n_embd + c] = s[(size_t)p * n_embd + c];
    }
    check_f32("moe_scatter_launch", dst, edst, 0.0);

    std::vector<float> g = s, u = s, eh = s;
    for (size_t i = 0; i < u.size(); i++) u[i] = rnd((int)i + 800);
    float * d_ug = dev<float>(q, g.size()), *d_uu = dev<float>(q, u.size()), *d_h = dev<float>(q, g.size());
    up(q, d_ug, g); up(q, d_uu, u);
    moe_u4_silu_mul_launch(q, d_ug, d_uu, (int)g.size());
    down(q, g, d_ug);
    for (size_t i = 0; i < g.size(); i++) eh[i] = silu_(s[i]) * u[i];
    check_f32("moe_u4_silu_mul_launch", g, eh, 1e-6, 1e-3);

    // gate add: out += sigmoid(gate.x) * shared
    const int nt = 2, ne = 5;
    std::vector<float> xx((size_t)nt * ne), gg(ne), sh((size_t)nt * ne), oo((size_t)nt * ne, 0.5f);
    for (size_t i = 0; i < xx.size(); i++) xx[i] = rnd((int)i + 1000);
    for (size_t i = 0; i < gg.size(); i++) gg[i] = rnd((int)i + 1300) * 0.1f;
    for (size_t i = 0; i < sh.size(); i++) sh[i] = rnd((int)i + 1600);
    float * d_xx = dev<float>(q, xx.size()), *d_gg = dev<float>(q, gg.size()), *d_sh = dev<float>(q, sh.size()),
           *d_oo = dev<float>(q, oo.size());
    up(q, d_xx, xx); up(q, d_gg, gg); up(q, d_sh, sh); up(q, d_oo, oo);
    moe_gate_add_launch(q, d_gg, 0 /* F32 */, d_xx, ne, nt, ne, d_sh, ne, d_oo, ne);
    std::vector<float> og(oo.size());
    down(q, og, d_oo);
    for (int t = 0; t < nt; t++) {
        double a = 0;
        for (int k = 0; k < ne; k++) a += (double)gg[k] * xx[(size_t)t * ne + k];
        const float f = sigmoid_((float)a);
        for (int e = 0; e < ne; e++) oo[(size_t)t * ne + e] += f * sh[(size_t)t * ne + e];
    }
    check_f32("moe_gate_add_launch", og, oo, 1e-6, 1e-3);

    free(d_ids, q); free(d_off, q); free(d_cur, q); free(d_act, q); free(d_nact, q); free(d_pair, q); free(d_pos, q);
    free(d_acc, q); free(d_wts, q); free(d_out, q); free(d_s, q); free(d_dst, q);
    free(d_ug, q); free(d_uu, q); free(d_h, q); free(d_xx, q); free(d_gg, q); free(d_sh, q); free(d_oo, q);
}


static void test_moe_reduce_gate_combine(queue & q) {
    const int n_tok = 2, top_k = 3, n_embd = 300, hc = 2, k = top_k;
    std::vector<float> acc((size_t)n_tok * k * n_embd), wts((size_t)n_tok * k);
    std::vector<float> mixed((size_t)n_tok * n_embd), shared((size_t)n_tok * n_embd);
    std::vector<float> inject((size_t)n_tok * hc);
    for (size_t i = 0; i < acc.size(); i++) acc[i] = rnd((int)i + 2100);
    for (size_t i = 0; i < wts.size(); i++) wts[i] = 0.1f + 0.05f * (float)(i % 7);
    for (size_t i = 0; i < mixed.size(); i++) mixed[i] = rnd((int)i + 2400);
    for (size_t i = 0; i < shared.size(); i++) shared[i] = rnd((int)i + 2700);
    for (size_t i = 0; i < inject.size(); i++) inject[i] = rnd((int)i + 3000);
    std::vector<float> gate_f32((size_t)n_embd), gate_bf16_f((size_t)n_embd);
    std::vector<uint16_t> gate_bf16((size_t)n_embd);
    for (int i = 0; i < n_embd; i++) {
        gate_f32[i] = rnd(i + 3300);
        const uint32_t b = (uint32_t)((uint32_t)0x3f800000u + (uint32_t)(i * 2654435761u % 4096));
        (void)b;
        float v = rnd(i + 3600) * 0.5f;
        uint32_t fb;
        std::memcpy(&fb, &v, 4);
        const uint16_t hb = (uint16_t)(fb >> 16);
        gate_bf16[i] = hb;
        const uint32_t rb = (uint32_t)hb << 16;
        float rf;
        std::memcpy(&rf, &rb, 4);
        gate_bf16_f[i] = rf;
    }
    float * d_acc = dev<float>(q, acc.size()), *d_wts = dev<float>(q, wts.size());
    float * d_mix = dev<float>(q, mixed.size()), *d_sh = dev<float>(q, shared.size());
    float * d_inj = dev<float>(q, inject.size()), *d_gf = dev<float>(q, gate_f32.size());
    uint16_t * d_gb = dev<uint16_t>(q, gate_bf16.size());
    float * d_res = dev<float>(q, (size_t)n_tok * hc * n_embd);
    float * d_blk = dev<float>(q, (size_t)n_tok * n_embd);
    up(q, d_acc, acc); up(q, d_wts, wts); up(q, d_mix, mixed); up(q, d_sh, shared);
    up(q, d_inj, inject); up(q, d_gf, gate_f32); up(q, d_gb, gate_bf16);

    auto exp_block = [&](const std::vector<float> & gate_v, std::vector<float> & eb, std::vector<float> & er,
                         std::vector<float> & res0) {
        eb.assign((size_t)n_tok * n_embd, 0.f);
        er = res0;
        for (int t = 0; t < n_tok; t++) {
            double dot = 0;
            for (int kk = 0; kk < n_embd; kk++) dot += (double)gate_v[(size_t)kk] * mixed[(size_t)t * n_embd + kk];
            const float gsc = 1.0f / (1.0f + std::exp(-(float)dot));
            for (int e = 0; e < n_embd; e++) {
                float a = 0.f;
                for (int j = 0; j < k; j++) a += wts[(size_t)t * k + j] * acc[(size_t)(t * k + j) * n_embd + e];
                const float v = a + gsc * shared[(size_t)t * n_embd + e];
                eb[(size_t)t * n_embd + e] = v;
                for (int s = 0; s < hc; s++) {
                    const float wgt = 2.0f * (1.0f / (1.0f + std::exp(-inject[(size_t)t * hc + s] / (float)hc)));
                    er[((size_t)t * hc + s) * n_embd + e] += v * wgt;
                }
            }
        }
    };
    std::vector<float> res0((size_t)n_tok * hc * n_embd), block((size_t)n_tok * n_embd);
    for (size_t i = 0; i < res0.size(); i++) res0[i] = rnd((int)i + 3900);
    float * d_r = dev<float>(q, res0.size());
    up(q, d_r, res0);
    up(q, d_blk, block);
    q4_moe_reduce_gate_combine_launch(q, d_acc, d_wts, k, n_tok, n_embd, d_gf, GGML_TYPE_F32, d_mix, n_embd,
                                      d_sh, n_embd, d_inj, hc, d_r, d_blk, n_embd);
    std::vector<float> eb, er, gotr(res0.size());
    exp_block(gate_f32, eb, er, res0);
    down(q, block, d_blk);
    down(q, gotr, d_r);
    check_f32("reduce_gate_combine block", block, eb, 1e-4, 1e-3);
    check_f32("reduce_gate_combine res", gotr, er, 1e-4, 1e-3);

    // BF16 gate, block-only path (no residual update).
    up(q, d_blk, std::vector<float>((size_t)n_tok * n_embd, -9.f));
    q4_moe_reduce_gate_combine_launch(q, d_acc, d_wts, k, n_tok, n_embd, d_gb, GGML_TYPE_BF16, d_mix, n_embd,
                                      d_sh, n_embd, nullptr, 0, nullptr, d_blk, n_embd);
    std::vector<float> erb;
    std::vector<float> erdummy;
    exp_block(gate_bf16_f, eb, erdummy, res0);
    down(q, block, d_blk);
    check_f32("reduce_gate_combine bf16", block, eb, 1e-4, 1e-3);
    free(d_acc, q); free(d_wts, q); free(d_mix, q); free(d_sh, q); free(d_inj, q);
    free(d_gf, q); free(d_gb, q); free(d_res, q); free(d_blk, q); free(d_r, q);
}

// gdn_launch single-token decode path (SINGLE template) vs scalar reference and
// vs the generic runtime-trip arm (bit-identical; same arithmetic order).
static void test_gdn_single(queue & q) {
    const int hd = 128, nkh = 2, nh = 4, conv_dim = 2 * nkh * hd + nh * hd; // 1024
    const int k_off = nkh * hd, v_off = 2 * nkh * hd;
    std::vector<float> conv(conv_dim), alpha(nh), beta(nh), dtb(nh), ssma(nh), state((size_t)nh * hd * hd);
    for (size_t i = 0; i < conv.size(); i++) conv[i] = rnd((int)i + 5000) * 1.5f;
    for (int i = 0; i < nh; i++) {
        alpha[i] = rnd(5100 + i) * 0.5f;
        beta[i] = rnd(5200 + i) * 0.5f;
        dtb[i] = rnd(5300 + i) * 0.2f;
        ssma[i] = -0.1f - 0.05f * i;
    }
    for (size_t i = 0; i < state.size(); i++) state[i] = rnd((int)i + 5400) * 0.2f;
    float * d_conv = dev<float>(q, conv.size());
    float * d_alpha = dev<float>(q, alpha.size()), *d_beta = dev<float>(q, beta.size());
    float * d_dtb = dev<float>(q, dtb.size()), *d_ssma = dev<float>(q, ssma.size());
    float * d_st = dev<float>(q, state.size());
    float * d_out = dev<float>(q, (size_t)nh * hd);
    step_info h{};
    h.n_rows = 1; h.n_real = 1; h.tpb = 1; h.active[0] = 1; h.slot[0] = 0; h.n_real_row[0] = 1;
    step_info * d_info = sycl::malloc_device<step_info>(1, q);
    const float scale = 1.0f / std::sqrt((float)hd);
    up(q, d_conv, conv); up(q, d_alpha, alpha); up(q, d_beta, beta); up(q, d_dtb, dtb); up(q, d_ssma, ssma);
    // scalar reference
    std::vector<float> ref((size_t)nh * hd), st_ref = state;
    for (int hh = 0; hh < nh; hh++) {
        const int qh = hh % nkh;
        const float bt = 1.0f / (1.0f + std::exp(-beta[hh]));
        const float sp = std::log(1.0f + std::exp(alpha[hh] + dtb[hh]));
        const float g = std::exp(ssma[hh] * sp);
        for (int c = 0; c < hd; c++) {
            const float * stp = &st_ref[((size_t)hh * hd + c) * hd];
            const float * kp = &conv[k_off + qh * hd];
            const float * qp = &conv[qh * hd];
            float kvv = 0.f;
            for (int j = 0; j < hd; j++) kvv += stp[j] * kp[j];
            const float del = (conv[v_off + hh * hd + c] - g * kvv) * bt;
            float at = 0.f;
            for (int j = 0; j < hd; j++) {
                const float sn = g * stp[j] + kp[j] * del;
                st_ref[((size_t)hh * hd + c) * hd + j] = sn;
                at += sn * qp[j];
            }
            ref[(size_t)hh * hd + c] = at * scale;
        }
    }
    // The state update is observed through a second token whose output depends
    // on the updated state; compare only the first-token output plus state.
    auto run = [&](const char * single_env, float * bout) {
        setenv("PF_GDN_SINGLE", single_env, 1);
        q.memcpy(d_st, state.data(), state.size() * 4);
        q.memcpy(d_info, &h, sizeof(h));
        q.wait();
        gdn_launch(q, d_conv, d_alpha, d_dtb, d_ssma, d_beta, d_st, d_out, d_info, hd, nkh, nh, conv_dim, scale,
                   kMaxB, 1, 0, 1, 1, pc_snap{}, nullptr, nullptr, false, 1e-6f);
        q.wait();
        std::vector<float> got((size_t)nh * hd);
        down(q, got, d_out);
        std::memcpy(bout, got.data(), got.size() * 4);
    };
    std::vector<float> on((size_t)nh * hd), off((size_t)nh * hd);
    run("1", on.data());
    std::vector<float> st_on(state.size()), st_off(state.size());
    down(q, st_on, d_st);
    check_f32("gdn_single vs ref", on, ref, 2e-4, 1e-3);
    check_f32("gdn_single state vs ref", st_on, st_ref, 2e-4, 1e-3);
    run("0", off.data());
    down(q, st_off, d_st);
    check_f32("gdn_single off vs ref", off, ref, 2e-4, 1e-3);
    check_f32("gdn_single on vs off", on, off, 0.0, 0.0);
    check_f32("gdn_single state on vs off", st_on, st_off, 0.0, 0.0);
    setenv("PF_GDN_SINGLE", "1", 1);
    sycl::free(d_info, q);
    free(d_conv, q); free(d_alpha, q); free(d_beta, q); free(d_dtb, q); free(d_ssma, q);
    free(d_st, q); free(d_out, q);
}


// ---------------------------------------------------------------------------
static void host_quant_grp(const std::vector<float> & x, int M, int K, std::vector<int8_t> & xq,
                           std::vector<uint16_t> & asa) {
    const int ng = K / 32;
    xq.assign((size_t)M * K, 0);
    asa.assign((size_t)M * ng, 0);
    for (int m = 0; m < M; m++) {
        for (int g = 0; g < ng; g++) {
            float mx = 0.f;
            for (int i = 0; i < 32; i++) {
                mx = std::fmax(mx, std::fabs(x[(size_t)m * K + (size_t)g * 32 + i]));
            }
            const float sc = mx > 0.f ? mx / 127.0f : 1.0f;
            for (int i = 0; i < 32; i++) {
                const int qi = (int)std::round(x[(size_t)m * K + (size_t)g * 32 + i] / sc);
                xq[(size_t)m * K + (size_t)g * 32 + i] =
                        (int8_t)std::max(-127, std::min(127, qi));
            }
            sycl::half hsc(sc);
            uint16_t bits;
            std::memcpy(&bits, &hsc, sizeof(bits));
            asa[(size_t)m * ng + g] = bits;
        }
    }
}

static void test_q4_vfy_shared(queue & q) {
    // MTP-verify M-row shared expert (35B: gate/up K=2048,N=512; down K=512,
    // N=2048): fused per-32 activation quantization + signed-dp4a GEMMs.
    const int Mlist[3] = {2, 5, 9};
    const int H = 2048, FF = 512;
    std::vector<int8_t> gw((size_t)FF * H), uw((size_t)FF * H), dw((size_t)H * FF);
    std::vector<uint16_t> gsc((size_t)(H / 32) * FF), usc((size_t)(H / 32) * FF), dsc((size_t)(FF / 32) * H);
    for (size_t i = 0; i < gw.size(); i++) gw[i] = (int8_t)(int)(rnd((int)i + 11, 96.f));
    for (size_t i = 0; i < uw.size(); i++) uw[i] = (int8_t)(int)(rnd((int)i + 1011, 96.f));
    for (size_t i = 0; i < dw.size(); i++) dw[i] = (int8_t)(int)(rnd((int)i + 2011, 96.f));
    for (size_t i = 0; i < gsc.size(); i++) gsc[i] = ggml_float_to_half(0.0010f + 0.0002f * (float)(i % 7));
    for (size_t i = 0; i < usc.size(); i++) usc[i] = ggml_float_to_half(0.0010f + 0.0002f * (float)(i % 5));
    for (size_t i = 0; i < dsc.size(); i++) dsc[i] = ggml_float_to_half(0.0010f + 0.0002f * (float)(i % 9));
    int8_t * d_gw = dev<int8_t>(q, gw.size());
    int8_t * d_uw = dev<int8_t>(q, uw.size());
    int8_t * d_dw = dev<int8_t>(q, dw.size());
    uint16_t * d_gsc = dev<uint16_t>(q, gsc.size());
    uint16_t * d_usc = dev<uint16_t>(q, usc.size());
    uint16_t * d_dsc = dev<uint16_t>(q, dsc.size());
    up(q, d_gw, gw); up(q, d_uw, uw); up(q, d_dw, dw);
    up(q, d_gsc, gsc); up(q, d_usc, usc); up(q, d_dsc, dsc);
    const int dnc = q.get_device().get_info<sycl::info::device::max_work_group_size>() >= 1024 ? 32 : 16;
    for (int mi = 0; mi < 3; mi++) {
        const int M = Mlist[mi];
        std::vector<float> x((size_t)M * H);
        for (size_t i = 0; i < x.size(); i++) x[i] = rnd((int)i + 700 + M * 13, 1.0f);
        std::vector<int8_t> xq_h;
        std::vector<uint16_t> asa_h;
        host_quant_grp(x, M, H, xq_h, asa_h);
        // reference gate/up from the same quantized activation
        std::vector<float> h_ref((size_t)M * FF);
        for (int m = 0; m < M; m++) {
            for (int n = 0; n < FF; n++) {
                float tg = 0.f, tu = 0.f;
                for (int g = 0; g < H / 32; g++) {
                    int32_t qg = 0, qu = 0;
                    for (int i = 0; i < 32; i++) {
                        const int k = g * 32 + i;
                        const int32_t xv = xq_h[(size_t)m * H + k];
                        qg += xv * (int32_t)gw[(size_t)n * H + k];
                        qu += xv * (int32_t)uw[(size_t)n * H + k];
                    }
                    const float asa = ggml_half_to_float(asa_h[(size_t)m * (H / 32) + g]);
                    tg += asa * ggml_half_to_float(gsc[(size_t)g * FF + n]) * (float)qg;
                    tu += asa * ggml_half_to_float(usc[(size_t)g * FF + n]) * (float)qu;
                }
                h_ref[(size_t)m * FF + n] = silu_(tg) * tu;
            }
        }
        float * d_x = dev<float>(q, x.size());
        float * d_h = dev<float>(q, (size_t)M * FF);
        float * d_out = dev<float>(q, (size_t)M * H);
        up(q, d_x, x);
        const bool gu = q4_shared_gateup_verify_launch(q, d_x, d_gw, d_gsc, d_uw, d_usc, d_h, M, 4, H, FF);
        std::vector<float> got_h((size_t)M * FF);
        q.wait();
        down(q, got_h, d_h);
        char name[48];
        std::snprintf(name, sizeof(name), "q4_vfy_shared h M%d", M);
        if (!gu) {
            fail(name, "launcher declined geometry");
        } else {
            check_f32(name, got_h, h_ref, 2e-4, 1e-3);
        }
        if (q.get_device().get_info<sycl::info::device::max_work_group_size>() >= 1024) {
            float * d_h8 = dev<float>(q, (size_t)M * FF);
            const bool gu8 = q4_shared_gateup_verify_launch(q, d_x, d_gw, d_gsc, d_uw, d_usc, d_h8, M, 8, H, FF);
            std::vector<float> got_h8((size_t)M * FF);
            q.wait();
            down(q, got_h8, d_h8);
            std::snprintf(name, sizeof(name), "q4_vfy_shared h8 M%d", M);
            if (!gu8) {
                fail(name, "launcher declined nc=8 geometry");
            } else {
                check_f32(name, got_h8, h_ref, 2e-4, 1e-3);
            }
            free(d_h8, q);
        }
        // down reference from the kernel's own h (isolates the down kernel)
        std::vector<int8_t> hq;
        std::vector<uint16_t> hasa;
        host_quant_grp(got_h, M, FF, hq, hasa);
        std::vector<float> out_ref((size_t)M * H);
        for (int m = 0; m < M; m++) {
            for (int n = 0; n < H; n++) {
                float tot = 0.f;
                for (int g = 0; g < FF / 32; g++) {
                    int32_t qd = 0;
                    for (int i = 0; i < 32; i++) {
                        const int k = g * 32 + i;
                        qd += (int32_t)hq[(size_t)m * FF + k] * (int32_t)dw[(size_t)n * FF + k];
                    }
                    tot += ggml_half_to_float(hasa[(size_t)m * (FF / 32) + g])
                           * ggml_half_to_float(dsc[(size_t)g * H + n]) * (float)qd;
                }
                out_ref[(size_t)m * H + n] = tot;
            }
        }
        const bool dn = q4_shared_down_verify_launch(q, d_h, d_dw, d_dsc, d_out, M, dnc, FF, H);
        std::vector<float> got_out((size_t)M * H);
        q.wait();
        down(q, got_out, d_out);
        std::snprintf(name, sizeof(name), "q4_vfy_shared down M%d", M);
        if (!dn) {
            fail(name, "launcher declined geometry");
        } else {
            check_f32(name, got_out, out_ref, 2e-4, 1e-3);
        }
        free(d_x, q); free(d_h, q); free(d_out, q);
    }
    // outside the geometry the launchers decline (no launch)
    float * d_f = dev<float>(q, (size_t)9 * H);
    bool bad = q4_shared_gateup_verify_launch(q, d_f, d_gw, d_gsc, d_uw, d_usc, d_f, 1, 4, H, FF)
               || q4_shared_gateup_verify_launch(q, d_f, d_gw, d_gsc, d_uw, d_usc, d_f, 5, 3, H, FF)
               || q4_shared_gateup_verify_launch(q, d_f, d_gw, d_gsc, d_uw, d_usc, d_f, 5, 4, 2560, FF)
               || q4_shared_down_verify_launch(q, d_f, d_dw, d_dsc, d_f, 10, dnc, FF, H)
               || q4_shared_down_verify_launch(q, d_f, d_dw, d_dsc, d_f, 5, 0, FF, H)
               || q4_shared_down_verify_launch(q, d_f, d_dw, d_dsc, d_f, 5, 8, 256, 512);
    if (bad) {
        fail("q4_vfy_shared geom", "accepted unsupported shape");
    } else {
        std::printf("%-32s %s\n", "q4_vfy_shared geom", "OK");
    }
    free(d_f, q);
    free(d_gw, q); free(d_uw, q); free(d_dw, q);
    free(d_gsc, q); free(d_usc, q); free(d_dsc, q);
}

static void test_q4_vfy_hc(queue & q) {
    // MTP-verify M-row HC tail: quantize lo (K=256) + 4-stream up (N=8192) +
    // stream mix + F32 inject (K=8192,N=4).
    const int Mlist[3] = {2, 5, 9};
    const int H = 2048, HC = 4, K = 256, D = H * HC;
    std::vector<int8_t> upw((size_t)D * K);
    std::vector<uint16_t> upsc((size_t)(K / 32) * D);
    for (size_t i = 0; i < upw.size(); i++) upw[i] = (int8_t)(int)(rnd((int)i + 31, 96.f));
    for (size_t i = 0; i < upsc.size(); i++) upsc[i] = ggml_float_to_half(0.0015f + 0.0002f * (float)(i % 7));
    std::vector<float> iw((size_t)HC * D), xn((size_t)9 * D);
    for (size_t i = 0; i < iw.size(); i++) iw[i] = rnd((int)i + 91, 0.5f);
    for (auto & v : xn) v = rnd((int)(&v - xn.data()) + 501, 1.0f);
    int8_t * d_upw = dev<int8_t>(q, upw.size());
    uint16_t * d_upsc = dev<uint16_t>(q, upsc.size());
    float * d_iw = dev<float>(q, iw.size());
    float * d_xn = dev<float>(q, xn.size());
    up(q, d_upw, upw); up(q, d_upsc, upsc); up(q, d_iw, iw); up(q, d_xn, xn);
    for (int mi = 0; mi < 3; mi++) {
        const int M = Mlist[mi];
        std::vector<float> lo((size_t)M * K);
        for (size_t i = 0; i < lo.size(); i++) lo[i] = rnd((int)i + 61 + M * 17, 1.0f);
        std::vector<int8_t> loq;
        std::vector<uint16_t> loasa;
        host_quant_grp(lo, M, K, loq, loasa);
        std::vector<float> mixed_ref((size_t)M * H), inj_ref((size_t)M * HC), gate_ref((size_t)M * D);
        for (int m = 0; m < M; m++) {
            for (int s = 0; s < HC; s++) {
                for (int c = 0; c < H; c++) {
                    const int row = s * H + c;
                    float tot = 0.f;
                    for (int g = 0; g < K / 32; g++) {
                        int32_t qd = 0;
                        for (int i = 0; i < 32; i++) {
                            qd += (int32_t)loq[(size_t)m * K + g * 32 + i]
                                  * (int32_t)upw[(size_t)row * K + g * 32 + i];
                        }
                        tot += ggml_half_to_float(loasa[(size_t)m * (K / 32) + g])
                               * ggml_half_to_float(upsc[(size_t)g * D + row]) * (float)qd;
                    }
                    gate_ref[((size_t)m * HC + s) * H + c] = tot;
                }
            }
            for (int c = 0; c < H; c++) {
                float a = 0.f;
                for (int s = 0; s < HC; s++) {
                    a += xn[((size_t)m * HC + s) * H + c]
                         * sigmoid_(gate_ref[((size_t)m * HC + s) * H + c]);
                }
                mixed_ref[(size_t)m * H + c] = a / (float)HC;
            }
            for (int r = 0; r < HC; r++) {
                float a = 0.f;
                for (int k = 0; k < D; k++) a += iw[(size_t)r * D + k] * xn[(size_t)m * D + k];
                inj_ref[(size_t)m * HC + r] = a;
            }
        }
        float * d_lo = dev<float>(q, lo.size());
        float * d_mixed = dev<float>(q, (size_t)M * H);
        float * d_inj = dev<float>(q, (size_t)M * HC);
        float * d_gate = dev<float>(q, (size_t)M * D);
        up(q, d_lo, lo);
        const bool ok = q4_hc_up_mix_verify_launch(q, d_lo, d_upw, d_upsc, D, d_iw, D, HC, d_xn, d_inj, d_mixed,
                                                   d_gate, M, H, HC);
        std::vector<float> got_mixed((size_t)M * H), got_inj((size_t)M * HC), got_gate((size_t)M * D);
        q.wait();
        down(q, got_mixed, d_mixed);
        down(q, got_inj, d_inj);
        down(q, got_gate, d_gate);
        char name[48];
        std::snprintf(name, sizeof(name), "q4_vfy_hc mixed M%d", M);
        if (!ok) {
            fail(name, "launcher declined geometry");
        } else {
            check_f32(name, got_mixed, mixed_ref, 3e-4, 1e-3);
            std::snprintf(name, sizeof(name), "q4_vfy_hc inject M%d", M);
            check_f32(name, got_inj, inj_ref, 2e-4, 1e-3);
            std::snprintf(name, sizeof(name), "q4_vfy_hc gate M%d", M);
            check_f32(name, got_gate, gate_ref, 2e-4, 1e-3);
        }
        free(d_lo, q); free(d_mixed, q); free(d_inj, q); free(d_gate, q);
    }
    bool bad = q4_hc_up_mix_verify_launch(q, d_iw, d_upw, d_upsc, D, d_iw, D, HC, d_xn, d_xn, d_xn, nullptr, 1, H, HC)
               || q4_hc_up_mix_verify_launch(q, d_iw, d_upw, d_upsc, D, d_iw, D, HC, d_xn, d_xn, d_xn, nullptr, 5,
                                             2560, HC)
               || q4_hc_up_mix_verify_launch(q, d_iw, d_upw, d_upsc, D, d_iw, 1024, HC, d_xn, d_xn, d_xn, nullptr, 5,
                                             H, HC)
               || q4_hc_up_mix_verify_launch(q, d_iw, nullptr, d_upsc, D, d_iw, D, HC, d_xn, d_xn, d_xn, nullptr, 5,
                                             H, HC);
    if (bad) {
        fail("q4_vfy_hc geom", "accepted unsupported shape");
    } else {
        std::printf("%-32s %s\n", "q4_vfy_hc geom", "OK");
    }
    free(d_upw, q); free(d_upsc, q); free(d_iw, q); free(d_xn, q);
}

int main() {
    try {
        queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
        std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        test_copy_row(q);
        test_gated_norm(q);
        test_q4_hc(q);
        test_q4_mtp_cat(q);
        test_q4_gemv(q);
        test_q4_hc_fused(q);
        test_q4_hc_nox(q);
        test_q4_hc_up_mix_inject(q);
        test_q4_hc_combine_down(q);
        test_q4_hc_prequant(q);
        test_q4_hc_prefill_siluq(q);
        test_q4_hc_down_rows(q);
        test_q4_vfy_shared(q);
        test_q4_vfy_hc(q);
        test_q4_hc_sublayer_coop(q);
        test_embed_launch(q);
        test_gdn_single(q);
        test_moe_reduce_gate_combine(q);
        test_mtp_capture_argmax(q);
        test_w4_split(q);
        test_vit_elementwise(q);
        test_at(q);
        test_df_simple(q);
        test_moe_small(q);
        test_moe_csr_build(q);
        test_moe_csr_build_actq(q);
        const int t_gate = moe_grp_tile_rows(q, false, false);
        const int t_down = moe_grp_tile_rows(q, true, false);
        const int t_dec = moe_grp_tile_rows(q, false, true);
        const bool tok = t_gate >= 1 && t_down >= 1 && t_dec >= 1;
        std::printf("%-32s %d/%d/%d %s\n", "moe_grp_tile_rows", t_gate, t_down, t_dec, tok ? "OK" : "FAIL");
        if (!tok) g_fail++;
    } catch (const sycl::exception & e) {
        std::printf("SYCL exception: %s\n", e.what());
        return 1;
    }
    if (g_fail) {
        std::printf("test_kernel_units: FAILURES: %d\n", g_fail);
        return 1;
    }
    std::printf("test_kernel_units: all units OK\n");
    return 0;
}
