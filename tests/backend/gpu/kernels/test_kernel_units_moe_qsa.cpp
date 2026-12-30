// Model-free unit tests for the MoE housekeeping/scatter kernels, the MTP
// candidate readout, the QSA scratch/gather/selector kernels, and the fused
// qwen4exp hyper-connection dispatch.
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "kernels.h"
#include "quant.h"

using namespace si;
using namespace sycl;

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

// ---------------------------------------------------------------------------
static void test_moe_scatter(queue & q) {
    const int n_pairs = 4, N = 5, K = 64, ng = K / 32;
    std::vector<int32_t> pair{3, 0, 2, 1};
    int32_t * d_pair = dev<int32_t>(q, pair.size());
    up(q, d_pair, pair);
    std::vector<float> x((size_t)4 * K);
    for (size_t i = 0; i < x.size(); i++) x[i] = rnd((int)i);

    // u4_gather: tile row j = x[pair[j]/top_k]; top_k = 1 -> pair[j]
    float * d_x = dev<float>(q, x.size());
    float * d_tile = dev<float>(q, (size_t)6 * K);
    up(q, d_x, x);
    moe_u4_gather_launch(q, d_x, d_pair, 0, n_pairs, 6, 1, K, d_tile);
    std::vector<float> tile((size_t)6 * K);
    q.memcpy(tile.data(), d_tile, tile.size() * 4).wait();
    std::vector<float> etile(tile.size(), 0.f);
    for (int j = 0; j < 6; j++) {
        if (j < n_pairs) {
            for (int k = 0; k < K; k++) etile[(size_t)j * K + k] = x[(size_t)pair[j] * K + k];
        }
    }
    check_f32("moe_u4_gather_launch", tile, etile, 0.0);

    // quantized tile gather (txe/txo/tcorr null; tq/tasa/txs populated)
    std::vector<int8_t> xq((size_t)4 * K);
    std::vector<uint16_t> asa((size_t)4 * ng);
    std::vector<float> xs((size_t)4 * ng);
    for (size_t i = 0; i < xq.size(); i++) xq[i] = (int8_t)((int)(i * 11) % 200 - 100);
    for (size_t i = 0; i < asa.size(); i++) asa[i] = ggml_float_to_half(0.01f * (float)(i % 5 + 1));
    for (size_t i = 0; i < xs.size(); i++) xs[i] = (float)((int)i % 17) - 8.f;
    int8_t * d_xq = dev<int8_t>(q, xq.size());
    uint16_t * d_asa = dev<uint16_t>(q, asa.size());
    float * d_xs = dev<float>(q, xs.size());
    int8_t * d_tq = dev<int8_t>(q, (size_t)6 * K);
    uint16_t * d_tasa = dev<uint16_t>(q, (size_t)6 * ng);
    float * d_txs = dev<float>(q, (size_t)6 * ng);
    uint16_t * d_tcorr = dev<uint16_t>(q, (size_t)6 * ng);
    up(q, d_xq, xq); up(q, d_asa, asa); up(q, d_xs, xs);
    moe_u4_gather_i8_launch(q, d_xq, d_asa, d_xs, d_pair, 0, n_pairs, 6, 1, K, d_tq, nullptr, nullptr, d_tasa, d_txs,
                            d_tcorr);
    std::vector<int8_t> tq((size_t)6 * K);
    std::vector<uint16_t> tasa((size_t)6 * ng), tcorr((size_t)6 * ng);
    std::vector<float> txs((size_t)6 * ng);
    q.memcpy(tq.data(), d_tq, tq.size()).wait();
    q.memcpy(tasa.data(), d_tasa, tasa.size() * 2).wait();
    q.memcpy(txs.data(), d_txs, txs.size() * 4).wait();
    q.memcpy(tcorr.data(), d_tcorr, tcorr.size() * 2).wait();
    bool gok = true;
    for (int j = 0; j < 6; j++) {
        for (int k = 0; k < K; k++) {
            const int8_t v = j < n_pairs ? xq[(size_t)pair[j] * K + k] : 0;
            gok = gok && tq[(size_t)j * K + k] == v;
        }
        for (int g = 0; g < ng; g++) {
            if (j < n_pairs) {
                gok = gok && tasa[(size_t)j * ng + g] == asa[(size_t)pair[j] * ng + g];
                gok = gok && txs[(size_t)j * ng + g] == xs[(size_t)pair[j] * ng + g];
                sycl::half h(xs[(size_t)pair[j] * ng + g] * ggml_half_to_float(asa[(size_t)pair[j] * ng + g]));
                uint16_t hb;
                std::memcpy(&hb, &h, 2);
                gok = gok && tcorr[(size_t)j * ng + g] == hb;
            }
        }
    }
    std::printf("%-32s %s\n", "moe_u4_gather_i8_launch", gok ? "OK" : "FAIL");
    if (!gok) g_fail++;

    // scatter+silu over pair rows
    std::vector<float> g((size_t)n_pairs * N), u((size_t)n_pairs * N), h((size_t)5 * N, -1.f), eh(h.size(), -1.f);
    for (size_t i = 0; i < g.size(); i++) g[i] = rnd((int)i + 400);
    for (size_t i = 0; i < u.size(); i++) u[i] = rnd((int)i + 700);
    float * d_g = dev<float>(q, g.size()), *d_u = dev<float>(q, u.size()), *d_h = dev<float>(q, h.size());
    up(q, d_g, g); up(q, d_u, u); up(q, d_h, h);
    moe_u4_scatter_silu_launch(q, d_g, d_u, d_pair, 0, n_pairs, N, d_h, N);
    q.memcpy(h.data(), d_h, h.size() * 4).wait();
    for (int j = 0; j < n_pairs; j++) {
        for (int c = 0; c < N; c++) eh[(size_t)pair[j] * N + c] = silu_(g[(size_t)j * N + c]) * u[(size_t)j * N + c];
    }
    check_f32("moe_u4_scatter_silu", h, eh, 1e-6, 1e-3);

    // fused gate+up silu, linear and scattered
    const int rows = 3;
    std::vector<float> gu((size_t)rows * 2 * N), hf((size_t)rows * N, -1.f), ehf(hf.size(), -1.f);
    for (size_t i = 0; i < gu.size(); i++) gu[i] = rnd((int)i + 1000);
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < N; c++) ehf[(size_t)r * N + c] = silu_(gu[(size_t)r * 2 * N + c]) * gu[(size_t)r * 2 * N + N + c];
    }
    float * d_gu = dev<float>(q, gu.size()), *d_hf = dev<float>(q, hf.size());
    up(q, d_gu, gu); up(q, d_hf, hf);
    moe_u4_silu_fused_launch(q, d_gu, rows, N, d_hf, N);
    q.memcpy(hf.data(), d_hf, hf.size() * 4).wait();
    check_f32("moe_u4_silu_fused", hf, ehf, 1e-6, 1e-3);

    std::vector<float> hs((size_t)5 * N, -1.f), ehs(hs.size(), -1.f);
    int32_t * d_rows = dev<int32_t>(q, rows);
    up(q, d_rows, std::vector<int32_t>{0, 2, 4});
    float * d_hs = dev<float>(q, hs.size());
    up(q, d_hs, hs);
    moe_u4_silu_fused_scatter_launch(q, d_gu, d_rows, rows, N, d_hs, N);
    q.memcpy(hs.data(), d_hs, hs.size() * 4).wait();
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < N; c++) ehs[(size_t)(r * 2) * N + c] = ehf[(size_t)r * N + c];
    }
    check_f32("moe_u4_silu_fused_scatter", hs, ehs, 1e-6, 1e-3);

    std::vector<float> hp((size_t)n_pairs * N), ehp(hp.size());
    float * d_hp = dev<float>(q, hp.size());
    moe_u4_silu_pair_launch(q, d_g, d_u, n_pairs, N, d_hp);
    q.memcpy(hp.data(), d_hp, hp.size() * 4).wait();
    for (size_t i = 0; i < hp.size(); i++) ehp[i] = silu_(g[i]) * u[i];
    check_f32("moe_u4_silu_pair", hp, ehp, 1e-6, 1e-3);

    // csr gather/corr: the pair->row map is the only difference.
    int8_t * d_cq = dev<int8_t>(q, (size_t)n_pairs * K);
    uint16_t * d_ca = dev<uint16_t>(q, (size_t)n_pairs * ng);
    float * d_cx = dev<float>(q, (size_t)n_pairs * ng);
    uint16_t * d_cc = dev<uint16_t>(q, (size_t)n_pairs * ng);
    moe_csr_gather_i8_launch(q, d_xq, d_asa, d_xs, d_pair, n_pairs, 1, K, d_cq, d_ca, d_cx, d_cc);
    std::vector<int8_t> cq((size_t)n_pairs * K);
    q.memcpy(cq.data(), d_cq, cq.size()).wait();
    bool cok = true;
    for (int p = 0; p < n_pairs; p++) {
        for (int k = 0; k < K; k++) cok = cok && cq[(size_t)p * K + k] == xq[(size_t)pair[p] * K + k];
    }
    std::printf("%-32s %s\n", "moe_csr_gather_i8", cok ? "OK" : "FAIL");
    if (!cok) g_fail++;

    std::vector<uint16_t> corr((size_t)4 * ng), ecorr((size_t)4 * ng);
    uint16_t * d_co = dev<uint16_t>(q, corr.size());
    moe_csr_corr_launch(q, d_asa, d_xs, d_co, 4, ng);
    q.memcpy(corr.data(), d_co, corr.size() * 2).wait();
    for (size_t i = 0; i < corr.size(); i++) {
        sycl::half h(xs[i] * ggml_half_to_float(asa[i]));
        std::memcpy(&ecorr[i], &h, 2);
    }
    bool rok = corr == ecorr;
    std::printf("%-32s %s\n", "moe_csr_corr", rok ? "OK" : "FAIL");
    if (!rok) g_fail++;

    free(d_pair, q); free(d_x, q); free(d_tile, q); free(d_xq, q); free(d_asa, q); free(d_xs, q);
    free(d_tq, q); free(d_tasa, q); free(d_txs, q); free(d_tcorr, q); free(d_g, q); free(d_u, q);
    free(d_h, q); free(d_gu, q); free(d_hf, q); free(d_rows, q); free(d_hs, q); free(d_hp, q);
    free(d_cq, q); free(d_ca, q); free(d_cx, q); free(d_cc, q); free(d_co, q);
}

// ---------------------------------------------------------------------------
static void test_moe_down_corr(queue & q) {
    const int K = 64, N = 5, ng = K / 32, E = 3;
    const size_t vb = (size_t)N * K, sb = (size_t)ng * N * 2, plane = vb + 2 * sb;
    std::vector<uint8_t> bank((size_t)E * plane);
    std::vector<int32_t> off{0, 2, 3, 4}, active{0, 1, 2};
    std::vector<uint16_t> asa((size_t)4 * ng);
    std::vector<float> xs((size_t)4 * ng);
    for (int e = 0; e < E; e++) {
        std::vector<uint16_t> op((size_t)ng * N);
        for (size_t i = 0; i < op.size(); i++) op[i] = ggml_float_to_half(0.01f * (float)((i + e) % 7 + 1));
        std::memcpy(bank.data() + (size_t)e * plane + vb + sb, op.data(), op.size() * 2);
    }
    for (size_t i = 0; i < asa.size(); i++) asa[i] = ggml_float_to_half(0.02f * (float)(i % 4 + 1));
    for (size_t i = 0; i < xs.size(); i++) xs[i] = (float)((int)i % 11) - 5.f;
    uint8_t * d_bank = dev<uint8_t>(q, bank.size());
    int32_t * d_off = dev<int32_t>(q, off.size()), *d_act = dev<int32_t>(q, active.size()),
            *d_nact = dev<int32_t>(q, 1);
    uint16_t * d_asa = dev<uint16_t>(q, asa.size());
    float * d_xs = dev<float>(q, xs.size()), *d_acc = dev<float>(q, (size_t)4 * N);
    up(q, d_bank, bank); up(q, d_off, off); up(q, d_act, active);
    up(q, d_nact, std::vector<int32_t>{3}); up(q, d_asa, asa); up(q, d_xs, xs);
    std::vector<float> acc((size_t)4 * N, 0.f);
    up(q, d_acc, acc);
    moe_down_corr_add_launch(q, d_bank, plane, K, N, d_off, d_act, d_nact, 3, d_asa, d_xs, d_acc, N);
    q.memcpy(acc.data(), d_acc, acc.size() * 4).wait();
    std::vector<float> exp(acc.size(), 0.f);
    for (int p = 0; p < 4; p++) {
        const int e = (p < 2) ? 0 : (p == 2 ? 1 : 2);
        for (int n = 0; n < N; n++) {
            float s = 0;
            for (int g = 0; g < ng; g++) {
                const uint16_t hb = *(const uint16_t *)(bank.data() + (size_t)e * plane + vb + sb +
                                                        ((size_t)g * N + n) * 2);
                const float offv = ggml_half_to_float(hb);
                const float cg = (float)(sycl::half)(ggml_half_to_float(asa[(size_t)p * ng + g]) * xs[(size_t)p * ng + g]);
                s = std::fma(offv, cg, s);
            }
            exp[(size_t)p * N + n] += s;
        }
    }
    check_f32("moe_down_corr_add", acc, exp, 1e-6, 1e-3);
    free(d_bank, q); free(d_off, q); free(d_act, q); free(d_nact, q); free(d_asa, q); free(d_xs, q); free(d_acc, q);
}

// ---------------------------------------------------------------------------
static void test_mtp(queue & q) {
    const int n_embd = 256, n_rows = 2, tpb = 32, n_real = 2;
    const float eps = 1e-6f;
    const int row_bytes = n_embd * 4;
    std::vector<float> table((size_t)8 * n_embd), enorm(n_embd), hnorm(n_embd), h((size_t)2 * tpb * n_embd),
        hprev((size_t)n_rows * n_embd);
    for (size_t i = 0; i < table.size(); i++) table[i] = rnd((int)i);
    for (int i = 0; i < n_embd; i++) {
        enorm[i] = 0.5f + 0.1f * (i % 3);
        hnorm[i] = 0.7f + 0.05f * (i % 5);
    }
    for (size_t i = 0; i < h.size(); i++) h[i] = rnd((int)i + 500);
    for (size_t i = 0; i < hprev.size(); i++) hprev[i] = rnd((int)i + 900);
    float * d_tab = dev<float>(q, table.size()), *d_en = dev<float>(q, n_embd), *d_hn = dev<float>(q, n_embd);
    float * d_h = dev<float>(q, h.size()), *d_hp = dev<float>(q, hprev.size());
    float * d_out = dev<float>(q, (size_t)n_rows * tpb * 2 * n_embd);
    up(q, d_tab, table); up(q, d_en, enorm); up(q, d_hn, hnorm); up(q, d_h, h); up(q, d_hp, hprev);
    step_info info{};
    info.n_rows = n_rows;
    info.tpb = tpb;
    info.n_real = n_real;
    for (int r = 0; r < n_rows; r++) {
        info.active[r] = 1;
        info.n_real_row[r] = n_real;
        info.pos[r] = 0;
        for (int t = 0; t < tpb; t++) info.tokens[r * tpb + t] = (r * 3 + t) % 8;
    }
    // step_info is host USM in the engine: mtp_concat reads info->tpb on the
    // host to size its grid, so a device-only allocation faults in the launcher.
    step_info * d_info = malloc_host<step_info>(1, q);
    *d_info = info;
    mtp_concat_launch(q, d_tab, 0 /* F32 */, (size_t)row_bytes, d_en, d_hn, d_h, d_hp, d_info, d_out, n_embd, eps,
                      nullptr);
    std::vector<float> out((size_t)n_rows * tpb * 2 * n_embd);
    q.memcpy(out.data(), d_out, out.size() * 4).wait();
    std::vector<float> eout(out.size(), 0.f);
    for (int r = 0; r < n_rows; r++) {
        for (int t = 0; t < n_real; t++) {
            const int slot = r * tpb + t;
            const int tok = info.tokens[slot];
            const float * ev = table.data() + (size_t)tok * n_embd;
            const float * hv = (slot == 0) ? hprev.data() + (size_t)r * n_embd : h.data() + (size_t)(slot - 1) * n_embd;
            double se = 0, sh = 0;
            for (int i = 0; i < n_embd; i++) {
                se += (double)ev[i] * ev[i];
                sh += (double)hv[i] * hv[i];
            }
            const float re = 1.0f / std::sqrt((float)(se / n_embd) + eps);
            const float rh = 1.0f / std::sqrt((float)(sh / n_embd) + eps);
            for (int i = 0; i < n_embd; i++) {
                eout[(size_t)slot * 2 * n_embd + i] = ev[i] * re * enorm[i];
                eout[(size_t)slot * 2 * n_embd + n_embd + i] = hv[i] * rh * hnorm[i];
            }
        }
    }
    check_f32("mtp_concat_launch", out, eout, 1e-5, 1e-3);

    // candidate set: the argmax plus every logit above (argmax - margin).
    const int n = 20, cap = 8;
    std::vector<float> logits(n);
    for (int i = 0; i < n; i++) logits[i] = -2.f - 0.1f * i;
    logits[7] = 3.0f;
    logits[11] = 2.4f;
    logits[3] = 2.2f;
    float * d_l = dev<float>(q, n);
    int32_t * d_am_i = dev<int32_t>(q, 1);
    float * d_am_v = dev<float>(q, 1);
    int32_t * d_ids = dev<int32_t>(q, cap);
    up(q, d_l, logits); up(q, d_am_i, std::vector<int32_t>{7}); up(q, d_am_v, std::vector<float>{3.0f});
    mtp_cand_launch(q, d_l, n, d_am_i, d_am_v, 0.5f, d_ids, cap);
    std::vector<int32_t> ids(cap);
    q.memcpy(ids.data(), d_ids, cap * 4).wait();
    bool cok = ids[0] == 7;
    // every emitted candidate must be above threshold (except the -1 pad)
    for (int i = 1; i < cap; i++) {
        if (ids[i] >= 0) cok = cok && logits[ids[i]] > 2.5f;
    }
    std::printf("%-32s %s\n", "mtp_cand_launch", cok ? "OK" : "FAIL");
    if (!cok) g_fail++;

    // gather: the same int8 dot for gathered rows, then its argmax.
    const int K = 256, N = 16, ng = K / 32;
    std::vector<int8_t> w8((size_t)N * K);
    std::vector<uint16_t> wsc((size_t)ng * N);
    std::vector<float> xx((size_t)K), candv(cap, 0.f);
    for (size_t i = 0; i < w8.size(); i++) w8[i] = (int8_t)((int)(i * 7) % 255 - 127);
    for (size_t i = 0; i < wsc.size(); i++) wsc[i] = ggml_float_to_half(0.002f * (float)(i % 5 + 1));
    for (size_t i = 0; i < xx.size(); i++) xx[i] = rnd((int)i + 1500);
    std::vector<int8_t> xq((size_t)K);
    std::vector<uint16_t> asa((size_t)ng);
    std::vector<float> xs((size_t)ng);
    for (int g = 0; g < ng; g++) {
        float mx = 0;
        for (int i = 0; i < 32; i++) mx = std::max(mx, std::fabs(xx[g * 32 + i]));
        const float sc = mx > 0 ? mx / 127.f : 1.f;
        asa[g] = ggml_float_to_half(sc);
        float sum = 0;
        for (int i = 0; i < 32; i++) {
            const int qv = (int)std::max(-127.f, std::min(127.f, std::round(xx[g * 32 + i] / sc)));
            xq[g * 32 + i] = (int8_t)qv;
            sum += qv;
        }
        xs[g] = sum;
    }
    std::vector<int32_t> gids{0, 5, 9, -1, 15, 3, 11, 2};
    int8_t * d_w8 = dev<int8_t>(q, w8.size());
    uint16_t * d_wsc = dev<uint16_t>(q, wsc.size());
    int8_t * d_xq = dev<int8_t>(q, K);
    uint16_t * d_asa = dev<uint16_t>(q, ng);
    float * d_xsg = dev<float>(q, ng);
    int32_t * d_gid = dev<int32_t>(q, cap);
    float * d_val = dev<float>(q, cap);
    up(q, d_w8, w8); up(q, d_wsc, wsc); up(q, d_xq, xq); up(q, d_asa, asa); up(q, d_xsg, xs); up(q, d_gid, gids);
    mtp_gather_launch(q, d_gid, cap, d_w8, d_wsc, d_xq, d_asa, d_xsg, K, N, d_val);
    std::vector<float> vals(cap);
    q.memcpy(vals.data(), d_val, cap * 4).wait();
    std::vector<float> ev(cap, 0.f);
    for (int c = 0; c < cap; c++) {
        if (gids[c] < 0) {
            ev[c] = -INFINITY;
            continue;
        }
        double s = 0;
        for (int g = 0; g < ng; g++) {
            int32_t qd = 0;
            for (int i = 0; i < 32; i++) qd += (int32_t)w8[(size_t)gids[c] * K + g * 32 + i] * xq[g * 32 + i];
            s += (double)ggml_half_to_float(asa[g]) * ggml_half_to_float(wsc[(size_t)g * N + gids[c]]) * qd;
        }
        ev[c] = (float)s;
    }
    // -inf compares equal; check the finite entries and the -1 entry
    bool vok = vals[3] < -1e30f;
    for (int c = 0; c < cap; c++) {
        if (gids[c] >= 0) vok = vok && std::fabs(vals[c] - ev[c]) < 1e-4f * std::max(1.f, std::fabs(ev[c]));
    }
    std::printf("%-32s %s\n", "mtp_gather_launch", vok ? "OK" : "FAIL");
    if (!vok) g_fail++;

    int32_t * d_aid = dev<int32_t>(q, 1);
    mtp_gather_argmax_launch(q, d_val, d_gid, cap, d_aid, nullptr);
    int32_t aidx = -1;
    q.memcpy(&aidx, d_aid, 4).wait();
    int best = -1;
    float bv = -INFINITY;
    for (int c = 0; c < cap; c++) {
        if (ev[c] > bv || (ev[c] == bv && gids[c] < best)) {
            bv = ev[c];
            best = gids[c];
        }
    }
    const bool aok = aidx == best;
    std::printf("%-32s got=%d exp=%d %s\n", "mtp_gather_argmax", aidx, best, aok ? "OK" : "FAIL");
    if (!aok) g_fail++;

    free(d_tab, q); free(d_en, q); free(d_hn, q); free(d_h, q); free(d_hp, q); free(d_out, q); free(d_info, q);
    free(d_l, q); free(d_am_i, q); free(d_am_v, q); free(d_ids, q); free(d_w8, q); free(d_wsc, q);
    free(d_xq, q); free(d_asa, q); free(d_xsg, q); free(d_gid, q); free(d_val, q); free(d_aid, q);
}

// ---------------------------------------------------------------------------
static void test_qsa_indexer(queue & q) {
    const int K = 64, id = 32, inh = 2, n_rot = 16;
    const int qrows = inh * id;
    std::vector<uint16_t> qw((size_t)qrows * K), kw((size_t)id * K);
    std::vector<float> x((size_t)K), qn(id), qout(qrows), kout(id);
    for (size_t i = 0; i < qw.size(); i++) {
        const float v = rnd((int)i + 3000) * 0.1f;
        uint32_t b;
        std::memcpy(&b, &v, 4);
        qw[i] = (uint16_t)(b >> 16);
    }
    for (size_t i = 0; i < kw.size(); i++) {
        const float v = rnd((int)i + 5000) * 0.1f;
        uint32_t b;
        std::memcpy(&b, &v, 4);
        kw[i] = (uint16_t)(b >> 16);
    }
    for (size_t i = 0; i < x.size(); i++) x[i] = rnd((int)i + 7000);
    for (int i = 0; i < id; i++) qn[i] = 0.5f + 0.1f * (i % 7);
    uint16_t * d_qw = dev<uint16_t>(q, qw.size()), *d_kw = dev<uint16_t>(q, kw.size());
    float * d_x = dev<float>(q, K), *d_qn = dev<float>(q, id);
    float * d_qo = dev<float>(q, qrows), *d_ko = dev<float>(q, id);
    up(q, d_qw, qw); up(q, d_kw, kw); up(q, d_x, x); up(q, d_qn, qn);
    const float base = 10000.f, eps = 1e-6f;
    qsa_indexer_launch(q, d_x, d_qw, d_kw, K, inh, id, n_rot, base, 3, d_qn, d_qo, d_ko, eps);
    dn(q, qout, d_qo);
    dn(q, kout, d_ko);

    auto dot = [&](const uint16_t * w, int row) {
        double s = 0;
        for (int k = 0; k < K; k++) s += (double)ggml_bf16_to_float(w[(size_t)row * K + k]) * x[k];
        return (float)s;
    };
    std::vector<float> ek(id), eq(qrows);
    for (int r = 0; r < id; r++) ek[r] = dot(kw.data(), r);
    for (int h = 0; h < inh; h++) {
        float * p = &eq[(size_t)h * id];
        for (int i = 0; i < id; i++) p[i] = dot(qw.data(), h * id + i);
        double ss = 0;
        for (int i = 0; i < id; i++) ss += (double)p[i] * p[i];
        const float inv = 1.0f / std::sqrt((float)(ss / id) + eps);
        for (int i = 0; i < id; i++) p[i] *= inv * qn[i];
        const int half = n_rot / 2;
        for (int i = 0; i < half; i++) {
            const float ang = 3.f * std::exp2(-2.f * i / (float)n_rot * std::log2(base));
            const float c = std::cos(ang), sn = std::sin(ang);
            const float x0 = p[i], x1 = p[i + half];
            p[i] = x0 * c - x1 * sn;
            p[i + half] = x0 * sn + x1 * c;
        }
    }
    check_f32("qsa_indexer q", qout, eq, 1e-5, 1e-3);
    check_f32("qsa_indexer k", kout, ek, 1e-5, 1e-3);
    free(d_qw, q); free(d_kw, q); free(d_x, q); free(d_qn, q); free(d_qo, q); free(d_ko, q);
}

static void test_qsa_idx_update(queue & q) {
    const int id = 32, kp = 2, n_rot = 16;
    const float base = 10000.f, eps = 1e-6f;
    std::vector<float> k0(id), k1(id), kn(id);
    for (int i = 0; i < id; i++) {
        k0[i] = rnd(i + 100);
        k1[i] = rnd(i + 300);
        kn[i] = 0.6f + 0.1f * (i % 5);
    }
    sycl::half * d_ring = dev<sycl::half>(q, (size_t)kp * id), *d_pool = dev<sycl::half>(q, id);
    float * d_k0 = dev<float>(q, id), *d_k1 = dev<float>(q, id), *d_kn = dev<float>(q, id);
    up(q, d_k0, k0); up(q, d_k1, k1); up(q, d_kn, kn);
    q.memset(d_ring, 0, (size_t)kp * id * sizeof(sycl::half));
    q.memset(d_pool, 0, (size_t)id * sizeof(sycl::half));
    qsa_idx_update_launch(q, d_k0, 0, d_ring, d_pool, d_kn, id, kp, n_rot, base, eps);
    qsa_idx_update_launch(q, d_k1, 1, d_ring, d_pool, d_kn, id, kp, n_rot, base, eps);
    std::vector<sycl::half> ringh((size_t)kp * id), poolh(id);
    dn(q, ringh, d_ring);
    dn(q, poolh, d_pool);
    std::vector<float> ring(ringh.begin(), ringh.end()), pool(poolh.begin(), poolh.end());
    std::vector<float> ering((size_t)kp * id), epool(id);
    for (int t = 0; t < kp; t++) {
        const std::vector<float> & src = t == 0 ? k0 : k1;
        for (int i = 0; i < id; i++) ering[(size_t)t * id + i] = ggml_half_to_float(ggml_float_to_half(src[i]));
    }
    for (int i = 0; i < id; i++) epool[i] = 0.5f * (ering[i] + ering[id + i]);
    double ss = 0;
    for (int i = 0; i < id; i++) ss += (double)epool[i] * epool[i];
    const float inv = 1.0f / std::sqrt((float)(ss / id) + eps);
    for (int i = 0; i < id; i++) epool[i] *= inv * kn[i];
    const int half = n_rot / 2;
    for (int i = 0; i < half; i++) {
        const float ang = 0.f; // pos - (kp-1) = 0
        const float c = std::cos(ang), sn = std::sin(ang);
        const float x0 = epool[i], x1 = epool[i + half];
        epool[i] = x0 * c - x1 * sn;
        epool[i + half] = x0 * sn + x1 * c;
    }
    for (int i = 0; i < id; i++) epool[i] = ggml_half_to_float(ggml_float_to_half(epool[i]));
    check_f32("qsa_idx_update ring", ring, ering, 0.0);
    check_f32("qsa_idx_update pool", pool, epool, 1e-6, 1e-3);
    free(d_ring, q); free(d_pool, q); free(d_k0, q); free(d_k1, q); free(d_kn, q);
}

// ---------------------------------------------------------------------------
static void test_qsa(queue & q) {
    // scratch step_info
    step_info * d_info = dev<step_info>(q, 1);
    step_info zi{};
    up(q, d_info, {zi});
    qsa_sinfo_launch(q, d_info, 9);
    step_info oi{};
    q.memcpy(&oi, d_info, sizeof(oi)).wait();
    bool sok = oi.n_rows == 1 && oi.n_real == 1 && oi.tpb == 1 && oi.pos[0] == 8 && oi.slot[0] == 0;
    std::printf("%-32s %s\n", "qsa_sinfo_launch", sok ? "OK" : "FAIL");
    if (!sok) g_fail++;
    std::vector<int32_t> counts{3, 5};
    int32_t * d_counts = dev<int32_t>(q, counts.size());
    up(q, d_counts, counts);
    up(q, d_info, {zi});
    qsa_sinfo_multi_launch(q, d_info, d_counts, 2);
    q.memcpy(&oi, d_info, sizeof(oi)).wait();
    bool mok = oi.n_rows == 2 && oi.pos[0] == 2 && oi.pos[1] == 4 && oi.slot[0] == 0 && oi.slot[1] == 1;
    std::printf("%-32s %s\n", "qsa_sinfo_multi_launch", mok ? "OK" : "FAIL");
    if (!mok) g_fail++;

    // gather one row of nsel keys from a paged f16 pool.
    const int n_kv = 2, hd = 8, bs = 32, nsel = 5;
    std::vector<uint16_t> kpool((size_t)2 * n_kv * bs * hd), vpool(kpool.size());
    for (size_t i = 0; i < kpool.size(); i++) {
        kpool[i] = ggml_float_to_half(rnd((int)i) * 0.1f);
        vpool[i] = ggml_float_to_half(rnd((int)i + 500) * 0.1f);
    }
    int32_t tables[2] = {0, 1};
    std::vector<int32_t> sel{0, 3, 31, 32, 40};
    uint16_t * d_kp = dev<uint16_t>(q, kpool.size()), *d_vp = dev<uint16_t>(q, vpool.size());
    int32_t * d_tab = dev<int32_t>(q, 2), *d_gather_sel = dev<int32_t>(q, nsel);
    // the compact destination is a paged pool: one block of `bs` keys per kv
    // head, not nsel keys packed tightly.
    const int nblk_g = (nsel + bs - 1) / bs;
    const size_t csize = (size_t)nblk_g * n_kv * bs * hd;
    uint16_t * d_ck = dev<uint16_t>(q, csize), *d_cv = dev<uint16_t>(q, csize);
    up(q, d_kp, kpool); up(q, d_vp, vpool); up(q, d_tab, std::vector<int32_t>{0, 1}); up(q, d_gather_sel, sel);
    qsa_gather_launch(q, d_kp, d_vp, d_tab, d_gather_sel, nsel, n_kv, hd, bs, d_ck, d_cv);
    std::vector<uint16_t> ck(csize), cv(ck.size());
    q.memcpy(ck.data(), d_ck, ck.size() * 2).wait();
    q.memcpy(cv.data(), d_cv, cv.size() * 2).wait();
    bool gok = true;
    for (int j = 0; j < nsel; j++) {
        const int sp = sel[j];
        const int sb = tables[sp / bs], so = sp % bs;
        for (int kh = 0; kh < n_kv; kh++) {
            for (int d = 0; d < hd; d++) {
                const size_t src = ((size_t)sb * n_kv + kh) * bs * hd + (size_t)so * hd + d;
                const size_t dst = ((size_t)(j / bs) * n_kv + kh) * bs * hd + (size_t)(j % bs) * hd + d;
                gok = gok && ck[dst] == kpool[src] && cv[dst] == vpool[src];
            }
        }
    }
    std::printf("%-32s %s\n", "qsa_gather_launch", gok ? "OK" : "FAIL");
    if (!gok) g_fail++;

    // gather_launch on an i8 pool: the values are raw bytes and the per-32
    // fp16 scale plane is copied alongside, so the compact pool is exactly the
    // paged pool the ordinary scale-aware attention kernel reads.  head_dim 64
    // gives two scales per row.
    {
        const int n_kv8 = 2, hd8 = 64, bs8 = 32, nsel8 = 5, nq8 = hd8 / 32;
        std::vector<int8_t> kp8((size_t)2 * n_kv8 * bs8 * hd8), vp8(kp8.size());
        for (size_t i = 0; i < kp8.size(); i++) {
            kp8[i] = (int8_t)((int)(rnd((int)i) * 100.0f));
            vp8[i] = (int8_t)((int)(rnd((int)i + 900) * 100.0f));
        }
        std::vector<uint16_t> ks8((size_t)2 * n_kv8 * bs8 * nq8), vs8(ks8.size());
        for (size_t i = 0; i < ks8.size(); i++) {
            ks8[i] = ggml_float_to_half(0.01f + std::fabs(rnd((int)i + 700)) * 0.001f);
            vs8[i] = ggml_float_to_half(0.02f + std::fabs(rnd((int)i + 800)) * 0.001f);
        }
        std::vector<int32_t> sel8{0, 3, 31, 32, 40};
        const int nblk8 = (nsel8 + bs8 - 1) / bs8;
        const size_t vsz8 = (size_t)nblk8 * n_kv8 * bs8 * hd8;
        const size_t ssz8 = (size_t)nblk8 * n_kv8 * bs8 * nq8;
        int8_t * d_kp8 = dev<int8_t>(q, kp8.size()), *d_vp8 = dev<int8_t>(q, vp8.size());
        uint16_t * d_ks8 = dev<uint16_t>(q, ks8.size()), *d_vs8 = dev<uint16_t>(q, vs8.size());
        int32_t * d_sel8 = dev<int32_t>(q, sel8.size());
        int8_t * d_ck8 = dev<int8_t>(q, vsz8), *d_cv8 = dev<int8_t>(q, vsz8);
        uint16_t * d_cks8 = dev<uint16_t>(q, ssz8), *d_cvs8 = dev<uint16_t>(q, ssz8);
        up(q, d_kp8, kp8); up(q, d_vp8, vp8); up(q, d_ks8, ks8); up(q, d_vs8, vs8); up(q, d_sel8, sel8);
        qsa_gather_launch(q, d_kp8, d_vp8, d_tab, d_sel8, nsel8, n_kv8, hd8, bs8, d_ck8, d_cv8, d_ks8, d_vs8,
                          d_cks8, d_cvs8, hd8, hd8, nq8);
        std::vector<int8_t> ck8(vsz8), cv8(vsz8);
        std::vector<uint16_t> cks8(ssz8), cvs8(ssz8);
        dn(q, ck8, d_ck8); dn(q, cv8, d_cv8); dn(q, cks8, d_cks8); dn(q, cvs8, d_cvs8);
        bool iok = true;
        for (int j = 0; j < nsel8; j++) {
            const int sp = sel8[(size_t)j];
            const int sb = tables[sp / bs8], so = sp % bs8;
            for (int kh = 0; kh < n_kv8; kh++) {
                for (int d = 0; d < hd8; d++) {
                    const size_t src = ((size_t)sb * n_kv8 + kh) * bs8 * hd8 + (size_t)so * hd8 + d;
                    const size_t dst = ((size_t)(j / bs8) * n_kv8 + kh) * bs8 * hd8 + (size_t)(j % bs8) * hd8 + d;
                    iok = iok && ck8[dst] == kp8[src] && cv8[dst] == vp8[src];
                }
                for (int s = 0; s < nq8; s++) {
                    const size_t src = ((size_t)sb * n_kv8 + kh) * bs8 * nq8 + (size_t)so * nq8 + s;
                    const size_t dst = ((size_t)(j / bs8) * n_kv8 + kh) * bs8 * nq8 + (size_t)(j % bs8) * nq8 + s;
                    iok = iok && cks8[dst] == ks8[src] && cvs8[dst] == vs8[src];
                }
            }
        }
        std::printf("%-32s %s\n", "qsa_gather_launch i8", iok ? "OK" : "FAIL");
        if (!iok) g_fail++;
    }

    // multi-row gather (this path asserts head_dim 256 and block 32).
    const int n_rows = 2, cap_blocks = 1, hd_r = 256, n_kv_r = 1;
    std::vector<uint16_t> kpool_r((size_t)2 * n_kv_r * bs * hd_r), vpool_r(kpool_r.size());
    for (size_t i = 0; i < kpool_r.size(); i++) {
        kpool_r[i] = ggml_float_to_half(rnd((int)i + 3000) * 0.1f);
        vpool_r[i] = ggml_float_to_half(rnd((int)i + 3500) * 0.1f);
    }
    std::vector<int32_t> gsel((size_t)n_rows * n_kv_r * bs), gcounts{3, 2};
    for (int r = 0; r < n_rows; r++) {
        for (int j = 0; j < n_kv_r * bs; j++) gsel[(size_t)r * n_kv_r * bs + j] = r * 3 + j;
    }
    uint16_t * d_kp_r = dev<uint16_t>(q, kpool_r.size()), *d_vp_r = dev<uint16_t>(q, vpool_r.size());
    int32_t * d_gsel = dev<int32_t>(q, gsel.size()), *d_gc = dev<int32_t>(q, 2);
    uint16_t * d_gck = dev<uint16_t>(q, (size_t)n_rows * cap_blocks * n_kv_r * bs * hd_r);
    uint16_t * d_gcv = dev<uint16_t>(q, (size_t)n_rows * cap_blocks * n_kv_r * bs * hd_r);
    up(q, d_kp_r, kpool_r); up(q, d_vp_r, vpool_r); up(q, d_gsel, gsel); up(q, d_gc, gcounts);
    qsa_gather_rows_launch(q, d_kp_r, d_vp_r, d_tab, d_gsel, d_gc, n_kv_r * bs, cap_blocks, n_rows, n_kv_r, hd_r, bs,
                           d_gck, d_gcv);
    std::vector<uint16_t> gck((size_t)n_rows * cap_blocks * n_kv_r * bs * hd_r);
    q.memcpy(gck.data(), d_gck, gck.size() * 2).wait();
    bool rok = true;
    for (int r = 0; r < n_rows; r++) {
        for (int j = 0; j < gcounts[r]; j++) {
            const int sp = gsel[(size_t)r * n_kv_r * bs + j];
            const int sb = tables[sp / bs], so = sp % bs;
            for (int kh = 0; kh < n_kv_r; kh++) {
                for (int d = 0; d < hd_r; d++) {
                    const size_t src = ((size_t)sb * n_kv_r + kh) * bs * hd_r + (size_t)so * hd_r + d;
                    const size_t dst = (((size_t)r * cap_blocks + j / bs) * n_kv_r + kh) * bs * hd_r +
                                       (size_t)(j % bs) * hd_r + d;
                    rok = rok && gck[dst] == kpool_r[src];
                }
            }
        }
    }
    std::printf("%-32s %s\n", "qsa_gather_rows_launch", rok ? "OK" : "FAIL");
    if (!rok) g_fail++;

    // selector scores: the same sum of positive head dots as the host kernel.
    const int id = 6, inh = 3, n_pool = 7;
    std::vector<float> qa((size_t)inh * id), pool((size_t)n_pool * id), sc(n_pool), esc(n_pool);
    for (size_t i = 0; i < qa.size(); i++) qa[i] = rnd((int)i + 2000);
    for (size_t i = 0; i < pool.size(); i++) pool[i] = rnd((int)i + 2300);
    std::vector<sycl::half> poolh(pool.size());
    for (size_t i = 0; i < pool.size(); i++) pool[i] = ggml_half_to_float(ggml_float_to_half(pool[i]));
    for (size_t i = 0; i < pool.size(); i++) poolh[i] = sycl::half(pool[i]);
    float * d_qa = dev<float>(q, qa.size());
    sycl::half * d_pool = dev<sycl::half>(q, pool.size());
    float * d_sc = dev<float>(q, n_pool);
    up(q, d_qa, qa); up(q, d_pool, poolh);
    qsa_score_launch(q, d_qa, d_pool, n_pool, id, inh, 0.7f, d_sc);
    q.memcpy(sc.data(), d_sc, n_pool * 4).wait();
    for (int p = 0; p < n_pool; p++) {
        double s = 0;
        for (int h = 0; h < inh; h++) {
            double d = 0;
            for (int k = 0; k < id; k++) d += (double)qa[(size_t)h * id + k] * pool[(size_t)p * id + k];
            s += d > 0 ? d : 0;
        }
        esc[p] = (float)s * 0.7f;
    }
    check_f32("qsa_score_launch", sc, esc, 1e-6, 1e-3);

    // top-k selection and the sel expansion.
    const int np = 12, ntop = 4, kp = 2, nvis = 17;
    std::vector<float> ss(np);
    for (int i = 0; i < np; i++) ss[i] = (i == 3 || i == 8 || i == 1 || i == 6) ? 5.f - 0.1f * i : (float)i * 0.1f;
    float * d_scores = dev<float>(q, np);
    int32_t * d_pools = dev<int32_t>(q, 512), *d_sel = dev<int32_t>(q, 512);
    up(q, d_scores, ss);
    qsa_topk_launch(q, d_scores, np, ntop, kp, nvis, d_pools, d_sel);
    std::vector<int32_t> pools(ntop), selout((size_t)ntop * kp + (nvis - (nvis / kp) * kp));
    q.memcpy(pools.data(), d_pools, ntop * 4).wait();
    q.memcpy(selout.data(), d_sel, selout.size() * 4).wait();
    std::vector<int> order(np);
    for (int i = 0; i < np; i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (ss[a] != ss[b]) return ss[a] > ss[b];
        return a < b;
    });
    std::vector<int32_t> epools(order.begin(), order.begin() + ntop);
    std::sort(epools.begin(), epools.end());
    if (pools == epools) {
        bool eok = true;
        const int npool = nvis / kp;
        for (size_t j = 0; j < selout.size(); j++) {
            const int32_t e = j < (size_t)ntop * kp ? epools[j / kp] * kp + (int)(j % kp)
                                                     : npool * kp + (int)(j - (size_t)ntop * kp);
            eok = eok && selout[j] == e;
        }
        std::printf("%-32s %s\n", "qsa_topk_launch", eok ? "OK" : "FAIL");
        if (!eok) g_fail++;
    } else {
        fail("qsa_topk_launch", "pool set");
    }

    free(d_info, q); free(d_counts, q); free(d_kp, q); free(d_vp, q); free(d_tab, q); free(d_gather_sel, q);
    free(d_ck, q); free(d_cv, q); free(d_kp_r, q); free(d_vp_r, q); free(d_gsel, q); free(d_gc, q);
    free(d_gck, q); free(d_gcv, q);
    free(d_qa, q); free(d_pool, q); free(d_sc, q); free(d_scores, q); free(d_pools, q);
}

// PF_QSA_TOPK_PAR: the multi-work-group exact radix select must be
// byte-identical to the single-work-group oracle at every n_pool, and must be
// materially faster at 1M depth.  `rnd` draws from a 16-bit hash, so the
// 262144-pool case is full of score ties - the index tie-break is exercised.
static void test_qsa_topk_par(queue & q) {
    const int n_top = 512, kp = 4;
    const int cases[] = {32768, 65536, 262144};
    bool all_ok = true;
    for (int ci = 0; ci < 3; ci++) {
        const int n_pool = cases[ci];
        const int n_vis = n_pool * kp;
        std::vector<float> s(n_pool);
        for (int i = 0; i < n_pool; i++) s[i] = rnd(i + 9000);
        float * d_scores = dev<float>(q, n_pool);
        up(q, d_scores, s);
        const int nsel = n_top * kp + (n_vis - (n_vis / kp) * kp);
        int32_t * dp_old = dev<int32_t>(q, 512), *ds_old = dev<int32_t>(q, nsel);
        int32_t * dp_par = dev<int32_t>(q, 512), *ds_par = dev<int32_t>(q, nsel);
        uint32_t * hist = dev<uint32_t>(q, 512);
        uint64_t * pref = dev<uint64_t>(q, 1);
        int32_t * rem = dev<int32_t>(q, 1), *cnt = dev<int32_t>(q, 1);

        qsa_topk_launch(q, d_scores, n_pool, n_top, kp, n_vis, dp_old, ds_old, 1);
        qsa_topk_par_launch(q, d_scores, n_pool, n_top, kp, n_vis, dp_par, ds_par, 1, hist, pref, rem, cnt);
        q.wait();
        std::vector<int32_t> po(512), pp(512), so(nsel), sp(nsel);
        dn(q, po, dp_old);
        dn(q, pp, dp_par);
        dn(q, so, ds_old);
        dn(q, sp, ds_par);

        // Host oracle.  The selector clamps negative scores to 0 (qsa_rank_key),
        // then ranks by (score desc, pool index asc).
        std::vector<int> order(n_pool);
        for (int i = 0; i < n_pool; i++) order[i] = i;
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            const float va = std::max(s[a], 0.f), vb = std::max(s[b], 0.f);
            if (va != vb) return va > vb;
            return a < b;
        });
        std::vector<int32_t> epools(order.begin(), order.begin() + n_top);
        std::sort(epools.begin(), epools.end());
        bool ok = true;
        const int npool = n_vis / kp;
        for (int i = 0; i < n_top; i++) {
            ok = ok && pp[i] == epools[i] && po[i] == epools[i];
        }
        for (int j = 0; j < nsel; j++) {
            const int32_t e = j < n_top * kp ? epools[j / kp] * kp + (j % kp)
                                             : npool * kp + (j - n_top * kp);
            ok = ok && sp[j] == e && so[j] == e;
        }
        std::printf("%-30s n_pool=%-6d %s", "qsa_topk_par_launch", n_pool, ok ? "OK" : "FAIL");
        // Timings at the 1M-relevant shape: warm, then best batch average.
        if (n_pool == 262144) {
            const int reps = 20;
            for (int r = 0; r < 3; r++) qsa_topk_launch(q, d_scores, n_pool, n_top, kp, n_vis, dp_old, ds_old, 1);
            q.wait();
            auto t0 = std::chrono::high_resolution_clock::now();
            for (int r = 0; r < reps; r++) qsa_topk_launch(q, d_scores, n_pool, n_top, kp, n_vis, dp_old, ds_old, 1);
            q.wait();
            auto t1 = std::chrono::high_resolution_clock::now();
            for (int r = 0; r < 3; r++)
                qsa_topk_par_launch(q, d_scores, n_pool, n_top, kp, n_vis, dp_par, ds_par, 1, hist, pref, rem, cnt);
            q.wait();
            auto t2 = std::chrono::high_resolution_clock::now();
            for (int r = 0; r < reps; r++)
                qsa_topk_par_launch(q, d_scores, n_pool, n_top, kp, n_vis, dp_par, ds_par, 1, hist, pref, rem, cnt);
            q.wait();
            auto t3 = std::chrono::high_resolution_clock::now();
            const double ms_old = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
            const double ms_par = std::chrono::duration<double, std::milli>(t3 - t2).count() / reps;
            std::printf("  single-WG=%.3f ms par=%.3f ms (%.2fx)", ms_old, ms_par, ms_par > 0 ? ms_old / ms_par : 0.0);
        }
        std::printf("\n");
        all_ok = all_ok && ok;
        if (!ok) g_fail++;
        free(d_scores, q); free(dp_old, q); free(ds_old, q); free(dp_par, q); free(ds_par, q);
        free(hist, q); free(pref, q); free(rem, q); free(cnt, q);
    }
    if (all_ok) {
        std::printf("%-30s all n_pool byte-identical\n", "qsa_topk_par_launch");
    }
}


// PF_QSA_PF_SEL_DEV batch/rows selectors: compared to the single-token forms
// (the oracle ladder - the single indexer/update/score/topk already have their
// own model-free tests above).
static void test_qsa_indexer_batch(queue & q) {
    const int K = 64, id = 32, inh = 2, n_rot = 16;
    const int qrows = inh * id;
    std::vector<uint16_t> qw((size_t)qrows * K), kw((size_t)id * K);
    for (size_t i = 0; i < qw.size(); i++) {
        const float v = rnd((int)i + 3000) * 0.1f;
        uint32_t b;
        std::memcpy(&b, &v, 4);
        qw[i] = (uint16_t)(b >> 16);
    }
    for (size_t i = 0; i < kw.size(); i++) {
        const float v = rnd((int)i + 5000) * 0.1f;
        uint32_t b;
        std::memcpy(&b, &v, 4);
        kw[i] = (uint16_t)(b >> 16);
    }
    std::vector<float> x((size_t)2 * K), qn(id);
    for (int t = 0; t < 2; t++) {
        for (int i = 0; i < K; i++) x[(size_t)t * K + i] = rnd(i + 7000 + t * 97);
    }
    for (int i = 0; i < id; i++) qn[i] = 0.5f + 0.1f * (i % 7);
    uint16_t * d_qw = dev<uint16_t>(q, qw.size()), *d_kw = dev<uint16_t>(q, kw.size());
    float * d_x = dev<float>(q, x.size()), *d_qn = dev<float>(q, id);
    float * d_qo = dev<float>(q, (size_t)2 * qrows), *d_ko = dev<float>(q, (size_t)2 * id);
    float * d_qo0 = dev<float>(q, qrows), *d_ko0 = dev<float>(q, id);
    float * d_qo1 = dev<float>(q, qrows), *d_ko1 = dev<float>(q, id);
    float * d_x0 = dev<float>(q, K), *d_x1 = dev<float>(q, K);
    up(q, d_qw, qw); up(q, d_kw, kw); up(q, d_x, x); up(q, d_qn, qn);
    up(q, d_x0, std::vector<float>(x.begin(), x.begin() + K));
    up(q, d_x1, std::vector<float>(x.begin() + K, x.end()));
    const float base = 10000.f, eps = 1e-6f;
    qsa_indexer_launch(q, d_x0, d_qw, d_kw, K, inh, id, n_rot, base, 5, d_qn, d_qo0, d_ko0, eps);
    qsa_indexer_launch(q, d_x1, d_qw, d_kw, K, inh, id, n_rot, base, 6, d_qn, d_qo1, d_ko1, eps);
    qsa_indexer_batch_launch(q, d_x, d_qw, d_kw, K, inh, id, n_rot, base, 5, d_qn, d_qo, d_ko, eps, 2);
    std::vector<float> qo((size_t)2 * qrows), ko((size_t)2 * id), q0(qrows), k0(id), q1(qrows), k1(id);
    dn(q, qo, d_qo);
    dn(q, ko, d_ko);
    dn(q, q0, d_qo0);
    dn(q, k0, d_ko0);
    dn(q, q1, d_qo1);
    dn(q, k1, d_ko1);
    check_f32("qsa_indexer_batch q0", std::vector<float>(qo.begin(), qo.begin() + qrows), q0, 1e-5, 1e-3);
    check_f32("qsa_indexer_batch q1", std::vector<float>(qo.begin() + qrows, qo.end()), q1, 1e-5, 1e-3);
    check_f32("qsa_indexer_batch k0", std::vector<float>(ko.begin(), ko.begin() + id), k0, 1e-5, 1e-3);
    check_f32("qsa_indexer_batch k1", std::vector<float>(ko.begin() + id, ko.end()), k1, 1e-5, 1e-3);
    // PF_QSA_IDX_PAR on the K=64 geometry (the GEMM path declines K % 128 != 0
    // and keeps the per-token kernel; both must still match).
    {
        float * dqo_p = dev<float>(q, (size_t)2 * qrows), *dko_p = dev<float>(q, (size_t)2 * id);
        setenv("PF_QSA_IDX_PAR", "1", 1);
        setenv("PF_QSA_IDX_GEMM", "1", 1);
        qsa_indexer_batch_launch(q, d_x, d_qw, d_kw, K, inh, id, n_rot, base, 5, d_qn, dqo_p, dko_p, eps, 2);
        unsetenv("PF_QSA_IDX_PAR");
        unsetenv("PF_QSA_IDX_GEMM");
        std::vector<float> qp((size_t)2 * qrows), kp((size_t)2 * id);
        dn(q, qp, dqo_p); dn(q, kp, dko_p);
        check_f32("qsa_indexer_batch par K64 q", qp, qo, 1e-5, 1e-3);
        check_f32("qsa_indexer_batch par K64 k", kp, ko, 1e-5, 1e-3);
        free(dqo_p, q); free(dko_p, q);
    }
    // K=256 (K % 128 == 0): the tiled PF_QSA_IDX_GEMM kernel, with and without
    // the parallel q_norm/RoPE, on 5 tokens (a partial TT=8 tile), plus the
    // inh==0 k-only deferred-indexer shape (qw null, n_rot 0).
    {
        const int K2 = 256, n_tok2 = 5;
        std::vector<uint16_t> qw2((size_t)qrows * K2), kw2((size_t)id * K2);
        for (size_t i = 0; i < qw2.size(); i++) {
            const float v = rnd((int)i + 33000) * 0.1f;
            uint32_t b;
            std::memcpy(&b, &v, 4);
            qw2[i] = (uint16_t)(b >> 16);
        }
        for (size_t i = 0; i < kw2.size(); i++) {
            const float v = rnd((int)i + 35000) * 0.1f;
            uint32_t b;
            std::memcpy(&b, &v, 4);
            kw2[i] = (uint16_t)(b >> 16);
        }
        std::vector<float> x2((size_t)n_tok2 * K2);
        for (int t = 0; t < n_tok2; t++) {
            for (int i = 0; i < K2; i++) x2[(size_t)t * K2 + i] = rnd(i + 37000 + t * 131);
        }
        uint16_t * dqw2 = dev<uint16_t>(q, qw2.size()), *dkw2 = dev<uint16_t>(q, kw2.size());
        float * dx2 = dev<float>(q, x2.size());
        float * dqr = dev<float>(q, (size_t)n_tok2 * qrows), *dkr = dev<float>(q, (size_t)n_tok2 * id);
        float * dqt = dev<float>(q, (size_t)n_tok2 * qrows), *dkt = dev<float>(q, (size_t)n_tok2 * id);
        float * dkr0 = dev<float>(q, (size_t)n_tok2 * id), *dkt0 = dev<float>(q, (size_t)n_tok2 * id);
        up(q, dqw2, qw2); up(q, dkw2, kw2); up(q, dx2, x2);
        qsa_indexer_batch_launch(q, dx2, dqw2, dkw2, K2, inh, id, n_rot, base, 7, d_qn, dqr, dkr, eps, n_tok2);
        setenv("PF_QSA_IDX_GEMM", "1", 1);
        qsa_indexer_batch_launch(q, dx2, dqw2, dkw2, K2, inh, id, n_rot, base, 7, d_qn, dqt, dkt, eps, n_tok2);
        unsetenv("PF_QSA_IDX_GEMM");
        std::vector<float> qr((size_t)n_tok2 * qrows), kr((size_t)n_tok2 * id);
        std::vector<float> qt(qr.size()), kt(kr.size());
        dn(q, qr, dqr); dn(q, kr, dkr); dn(q, qt, dqt); dn(q, kt, dkt);
        check_f32("qsa_indexer_batch gemm q", qt, qr, 1e-5, 1e-3);
        check_f32("qsa_indexer_batch gemm k", kt, kr, 1e-5, 1e-3);
        setenv("PF_QSA_IDX_GEMM", "1", 1);
        setenv("PF_QSA_IDX_PAR", "1", 1);
        qsa_indexer_batch_launch(q, dx2, dqw2, dkw2, K2, inh, id, n_rot, base, 7, d_qn, dqt, dkt, eps, n_tok2);
        unsetenv("PF_QSA_IDX_GEMM");
        unsetenv("PF_QSA_IDX_PAR");
        dn(q, qt, dqt); dn(q, kt, dkt);
        check_f32("qsa_indexer_batch gemm+par q", qt, qr, 1e-5, 1e-3);
        check_f32("qsa_indexer_batch gemm+par k", kt, kr, 1e-5, 1e-3);
        for (int wg_v : {512, 1024}) {
            char v[8];
            std::snprintf(v, sizeof(v), "%d", wg_v);
            setenv("PF_QSA_IDX_GEMM", "1", 1);
            setenv("PF_QSA_IDX_GEMM_WG", v, 1);
            qsa_indexer_batch_launch(q, dx2, dqw2, dkw2, K2, inh, id, n_rot, base, 7, d_qn, dqt, dkt, eps, n_tok2);
            unsetenv("PF_QSA_IDX_GEMM");
            unsetenv("PF_QSA_IDX_GEMM_WG");
            dn(q, qt, dqt); dn(q, kt, dkt);
            char lab[48];
            std::snprintf(lab, sizeof(lab), "qsa_indexer_batch gemm wg%d q", wg_v);
            check_f32(lab, qt, qr, 1e-5, 1e-3);
            std::snprintf(lab, sizeof(lab), "qsa_indexer_batch gemm wg%d k", wg_v);
            check_f32(lab, kt, kr, 1e-5, 1e-3);
        }
        // k-only deferred shape: rows = id, qw unused, no normalization/RoPE.
        qsa_indexer_batch_launch(q, dx2, nullptr, dkw2, K2, 0, id, 0, 0.f, 0, nullptr, nullptr, dkr0, eps, n_tok2);
        setenv("PF_QSA_IDX_GEMM", "1", 1);
        qsa_indexer_batch_launch(q, dx2, nullptr, dkw2, K2, 0, id, 0, 0.f, 0, nullptr, nullptr, dkt0, eps, n_tok2);
        unsetenv("PF_QSA_IDX_GEMM");
        std::vector<float> k0r((size_t)n_tok2 * id), k0t(k0r.size());
        dn(q, k0r, dkr0); dn(q, k0t, dkt0);
        check_f32("qsa_indexer_batch k-only gemm", k0t, k0r, 1e-5, 1e-3);
        free(dqw2, q); free(dkw2, q); free(dx2, q); free(dqr, q); free(dkr, q); free(dqt, q);
        free(dkt, q); free(dkr0, q); free(dkt0, q);
    }
    free(d_qw, q); free(d_kw, q); free(d_x, q); free(d_qn, q); free(d_qo, q); free(d_ko, q);
    free(d_qo0, q); free(d_ko0, q); free(d_qo1, q); free(d_ko1, q); free(d_x0, q); free(d_x1, q);
}

static void test_qsa_idx_update_batch(queue & q) {
    const int id = 32, kp = 2, n_rot = 16, n_tok = 4;
    const float base = 10000.f, eps = 1e-6f;
    std::vector<float> kraw((size_t)n_tok * id), kn(id);
    for (size_t i = 0; i < kraw.size(); i++) kraw[i] = rnd((int)i + 1000);
    for (int i = 0; i < id; i++) kn[i] = 0.6f + 0.1f * (i % 5);
    float * d_kraw = dev<float>(q, kraw.size()), *d_kn = dev<float>(q, id);
    sycl::half * d_ring_s = dev<sycl::half>(q, (size_t)kp * id), *d_pool_s = dev<sycl::half>(q, (size_t)4 * id);
    sycl::half * d_ring_b = dev<sycl::half>(q, (size_t)kp * id), *d_pool_b = dev<sycl::half>(q, (size_t)4 * id);
    float * d_poolf = dev<float>(q, (size_t)4 * id);
    up(q, d_kraw, kraw); up(q, d_kn, kn);
    q.memset(d_ring_s, 0, (size_t)kp * id * sizeof(sycl::half));
    q.memset(d_pool_s, 0, (size_t)4 * id * sizeof(sycl::half));
    for (int t = 0; t < n_tok; t++) {
        float * kt = dev<float>(q, id);
        q.memcpy(kt, d_kraw + (size_t)t * id, (size_t)id * 4).wait();
        qsa_idx_update_launch(q, kt, t, d_ring_s, d_pool_s, d_kn, id, kp, n_rot, base, eps);
        free(kt, q);
    }
    q.memset(d_ring_b, 0, (size_t)kp * id * sizeof(sycl::half));
    q.memset(d_pool_b, 0, (size_t)4 * id * sizeof(sycl::half));
    qsa_idx_update_batch_launch(q, d_kraw, 0, d_ring_b, d_pool_b, d_poolf, d_kn, id, kp, n_rot, base, eps, n_tok);
    std::vector<sycl::half> rsh((size_t)kp * id), rbh((size_t)kp * id);
    std::vector<sycl::half> psh((size_t)4 * id), pbh((size_t)4 * id);
    dn(q, rsh, d_ring_s);
    dn(q, rbh, d_ring_b);
    dn(q, psh, d_pool_s);
    dn(q, pbh, d_pool_b);
    std::vector<float> rs(rsh.begin(), rsh.end()), rb(rbh.begin(), rbh.end());
    std::vector<float> ps(psh.begin(), psh.end()), pb(pbh.begin(), pbh.end());
    check_f32("qsa_idx_update_batch ring", rb, rs, 0.0);
    check_f32("qsa_idx_update_batch pool", pb, ps, 1e-5, 1e-3);
    // PF_QSA_UPD_BATCH_PAR: parallel per-dim k_norm/RoPE must reproduce the
    // serial pool kernel.
    {
        sycl::half * d_pool_p = dev<sycl::half>(q, (size_t)4 * id);
        q.memset(d_ring_b, 0, (size_t)kp * id * sizeof(sycl::half));
        q.memset(d_pool_p, 0, (size_t)4 * id * sizeof(sycl::half));
        setenv("PF_QSA_UPD_BATCH_PAR", "1", 1);
        qsa_idx_update_batch_launch(q, d_kraw, 0, d_ring_b, d_pool_p, d_poolf, d_kn, id, kp, n_rot, base, eps, n_tok);
        unsetenv("PF_QSA_UPD_BATCH_PAR");
        std::vector<sycl::half> pph((size_t)4 * id);
        dn(q, pph, d_pool_p);
        std::vector<float> pp(pph.begin(), pph.end());
        check_f32("qsa_idx_update_batch par pool", pp, pb, 1e-6, 1e-3);
        free(d_pool_p, q);
    }
    free(d_kraw, q); free(d_kn, q); free(d_ring_s, q); free(d_pool_s, q); free(d_ring_b, q); free(d_pool_b, q);
    free(d_poolf, q);
}

static void test_qsa_score_rows(queue & q) {
    const int n_tok = 3, n_pool = 10, id = 32, inh = 2;
    std::vector<float> qa((size_t)n_tok * inh * id), pool((size_t)n_pool * id);
    for (size_t i = 0; i < qa.size(); i++) qa[i] = rnd((int)i + 200);
    for (size_t i = 0; i < pool.size(); i++) pool[i] = ggml_half_to_float(ggml_float_to_half(rnd((int)i + 900)));
    std::vector<sycl::half> poolh(pool.size());
    for (size_t i = 0; i < pool.size(); i++) poolh[i] = sycl::half(pool[i]);
    float * d_qa = dev<float>(q, qa.size());
    sycl::half * d_pool = dev<sycl::half>(q, pool.size());
    float * d_sc = dev<float>(q, (size_t)n_tok * n_pool), *d_one = dev<float>(q, n_pool);
    up(q, d_qa, qa); up(q, d_pool, poolh);
    qsa_score_rows_launch(q, d_qa, d_pool, n_pool, id, inh, 0.7f, d_sc, n_tok);
    std::vector<float> sc((size_t)n_tok * n_pool), exp((size_t)n_tok * n_pool);
    dn(q, sc, d_sc);
    for (int r = 0; r < n_tok; r++) {
        qsa_score_launch(q, d_qa + (size_t)r * inh * id, d_pool, n_pool, id, inh, 0.7f, d_one);
        std::vector<float> row(n_pool);
        dn(q, row, d_one);
        for (int p = 0; p < n_pool; p++) exp[(size_t)r * n_pool + p] = row[p];
    }
    check_f32("qsa_score_rows vs single", sc, exp, 1e-4, 1e-3);
    // dense_prefix: skipped dense-equivalent rows are not written; the suffix
    // rows match the full run exactly.
    {
        std::vector<float> sc2((size_t)n_tok * n_pool, -777.f);
        float * d_sc2 = dev<float>(q, sc2.size());
        up(q, d_sc2, sc2);
        qsa_score_rows_launch(q, d_qa, d_pool, n_pool, id, inh, 0.7f, d_sc2, n_tok, 1);
        dn(q, sc2, d_sc2);
        bool okp = true;
        for (int p = 0; p < n_pool; p++) {
            if (sc2[p] != -777.f) okp = false;
        }
        for (int r = 1; r < n_tok; r++) {
            for (int p = 0; p < n_pool; p++) {
                if (sc2[(size_t)r * n_pool + p] != sc[(size_t)r * n_pool + p]) okp = false;
            }
        }
        std::printf("%-32s %s\n", "qsa_score_rows dense_prefix", okp ? "OK" : "FAIL");
        if (!okp) g_fail++;
        free(d_sc2, q);
    }
    free(d_qa, q); free(d_pool, q); free(d_sc, q); free(d_one, q);
    // PF_QSA_SCORE_TILE on the qwen4exp geometry (id 128, inh 4): compare the
    // SLM-tiled kernel against the default at shapes with partial row/pool tiles.
    auto tiled_case = [&](const char * label, int nt, int np) {
        std::vector<float> qa2((size_t)nt * 4 * 128), pool2((size_t)np * 128);
        for (size_t i = 0; i < qa2.size(); i++) qa2[i] = rnd((int)i + 400);
        std::vector<sycl::half> ph2(pool2.size());
        for (size_t i = 0; i < pool2.size(); i++) {
            pool2[i] = ggml_half_to_float(ggml_float_to_half(rnd((int)i + 1400)));
            ph2[i] = sycl::half(pool2[i]);
        }
        float * dqa2 = dev<float>(q, qa2.size());
        sycl::half * dpl2 = dev<sycl::half>(q, ph2.size());
        float * dsc0 = dev<float>(q, (size_t)nt * np), *dsc1 = dev<float>(q, (size_t)nt * np);
        float * dsc2 = dev<float>(q, (size_t)nt * np), *dsc3 = dev<float>(q, (size_t)nt * np);
        up(q, dqa2, qa2); up(q, dpl2, ph2);
        setenv("PF_QSA_SCORE_TILE", "0", 1);
        qsa_score_rows_launch(q, dqa2, dpl2, np, 128, 4, 0.7f, dsc0, nt);
        setenv("PF_QSA_SCORE_TILE", "1", 1);
        qsa_score_rows_launch(q, dqa2, dpl2, np, 128, 4, 0.7f, dsc1, nt);
        setenv("PF_QSA_SCORE_TILE", "2", 1);
        qsa_score_rows_launch(q, dqa2, dpl2, np, 128, 4, 0.7f, dsc2, nt);
        unsetenv("PF_QSA_SCORE_TILE");
        qsa_score_rows_launch(q, dqa2, dpl2, np, 128, 4, 0.7f, dsc3, nt);
        std::vector<float> a((size_t)nt * np), b((size_t)nt * np), c((size_t)nt * np), d((size_t)nt * np);
        dn(q, a, dsc0); dn(q, b, dsc1); dn(q, c, dsc2); dn(q, d, dsc3);
        check_f32(label, b, a, 1e-5, 1e-3);
        char lab2[64];
        std::snprintf(lab2, sizeof(lab2), "%s rowfixed", label);
        check_f32(lab2, c, a, 1e-4, 2e-3);
        bool def_eq = true;
        for (size_t i = 0; i < c.size(); i++) {
            if (c[i] != d[i]) {
                def_eq = false;
                break;
            }
        }
        std::printf("%-32s %s\n", "qsa_score_tile default=2", def_eq ? "OK" : "FAIL");
        if (!def_eq) g_fail++;
        free(dqa2, q); free(dpl2, q); free(dsc0, q); free(dsc1, q); free(dsc2, q); free(dsc3, q);
    };
    tiled_case("qsa_score_tile 5x7", 5, 7);
    tiled_case("qsa_score_tile 17x130", 17, 130);
}

static void test_qsa_topk_rows(queue & q) {
    const int n_tok = 3, kp = 4, n_pool = 25, n_top_max = 8, pos0 = 100, stride = 64;
    std::vector<float> scores((size_t)n_tok * n_pool);
    for (size_t i = 0; i < scores.size(); i++) scores[i] = (float)((int)(i * 37) % 1000) / 1000.f;
    float * d_scores = dev<float>(q, scores.size());
    up(q, d_scores, scores);
    int32_t * d_pools = dev<int32_t>(q, (size_t)n_tok * 512);
    int32_t * d_counts = dev<int32_t>(q, n_tok);
    int32_t * d_sel = dev<int32_t>(q, (size_t)n_tok * stride);
    qsa_topk_rows_launch(q, d_scores, n_pool, n_top_max, kp, pos0, stride, d_pools, d_counts, d_sel, n_tok);
    std::vector<int32_t> cnt(n_tok), sel((size_t)n_tok * stride);
    dn(q, cnt, d_counts);
    dn(q, sel, d_sel);
    int bad = 0;
    for (int r = 0; r < n_tok; r++) {
        const int n_vis = pos0 + r + 1;
        const int npv = n_vis / kp;
        const int nt = std::min(npv, n_top_max);
        const int nsel = nt * kp + (n_vis - npv * kp);
        int32_t * pp = dev<int32_t>(q, 512), * ss = dev<int32_t>(q, (size_t)nsel);
        float * sr = dev<float>(q, n_pool);
        q.memcpy(sr, d_scores + (size_t)r * n_pool, (size_t)n_pool * 4).wait();
        qsa_topk_launch(q, sr, npv, nt, kp, n_vis, pp, ss);
        std::vector<int32_t> esel(nsel);
        dn(q, esel, ss);
        if (cnt[r] != nsel) bad++;
        for (int j = 0; j < nsel && j < nsel; j++) {
            if (sel[(size_t)r * stride + j] != esel[j]) bad++;
        }
        free(pp, q); free(ss, q); free(sr, q);
    }
    std::printf("%-32s %s\n", "qsa_topk_rows vs single", bad == 0 ? "OK" : "FAIL");
    if (bad) g_fail++;
    free(d_scores, q); free(d_pools, q); free(d_counts, q); free(d_sel, q);
    // PF_QSA_TOPK_ROWS_FAST: per-warp histograms + early exit must select the
    // same pools/sel/counts as the default single-histogram radix select,
    // including tie-heavy scores and the dense row branch.
    auto fast_case = [&](const char * label, int nt, int np, int ntmax, int p0, int stride_v, bool ties) {
        std::vector<float> sv((size_t)nt * np);
        for (size_t i = 0; i < sv.size(); i++) {
            sv[i] = ties ? (float)(((int)(i * 37) % 64) + 1) / 64.f : rnd((int)i + 2100) * 3.f;
        }
        float * ds = dev<float>(q, sv.size());
        up(q, ds, sv);
        int32_t * pp0 = dev<int32_t>(q, (size_t)nt * 512), *cc0 = dev<int32_t>(q, nt);
        int32_t * ss0 = dev<int32_t>(q, (size_t)nt * stride_v);
        int32_t * pp1 = dev<int32_t>(q, (size_t)nt * 512), *cc1 = dev<int32_t>(q, nt);
        int32_t * ss1 = dev<int32_t>(q, (size_t)nt * stride_v);
        unsetenv("PF_QSA_TOPK_ROWS_FAST");
        qsa_topk_rows_launch(q, ds, np, ntmax, 4, p0, stride_v, pp0, cc0, ss0, nt);
        setenv("PF_QSA_TOPK_ROWS_FAST", "1", 1);
        qsa_topk_rows_launch(q, ds, np, ntmax, 4, p0, stride_v, pp1, cc1, ss1, nt);
        unsetenv("PF_QSA_TOPK_ROWS_FAST");
        std::vector<int32_t> c0(nt), c1(nt), s0((size_t)nt * stride_v), s1((size_t)nt * stride_v);
        dn(q, c0, cc0); dn(q, c1, cc1); dn(q, s0, ss0); dn(q, s1, ss1);
        bool ok = c0 == c1;
        for (int r = 0; r < nt && ok; r++) {
            for (int j = 0; j < c0[r]; j++) {
                if (s0[(size_t)r * stride_v + j] != s1[(size_t)r * stride_v + j]) {
                    ok = false;
                    break;
                }
            }
        }
        std::printf("%-32s %s\n", label, ok ? "OK" : "FAIL");
        if (!ok) g_fail++;
        free(ds, q); free(pp0, q); free(cc0, q); free(ss0, q); free(pp1, q); free(cc1, q); free(ss1, q);
    };
    fast_case("qsa_topk_rows_fast small", 3, 25, 8, 100, 64, false);
    fast_case("qsa_topk_rows_fast 300p ties", 4, 300, 64, 600, 300, true);
    fast_case("qsa_topk_rows_fast dense", 4, 300, 64, 10, 32, true);
}


// Direct sparse-prefill attention must produce the exact partials the existing
// gather-into-compact-pool + classic attention produces for the same selected
// paged rows (f16, i8 and i4, non-identity source table, partial/ragged key
// counts and a block boundary inside a selection).  The classic compact-pool
// kernel is the oracle, so a match is bit-exactness of the arithmetic and the
// indexing.
static void test_qsa_direct(queue & q) {
    const int nh = 4, nkv = 2, hd = 256, nsp = 4, n_rows = 2;
    const int bs = kBlockSize;
    const int phys_blocks = 3;
    std::vector<int32_t> src_tab{2, 0, 1}; // logical block -> physical block
    const int row_stride = 96;
    const int max_keys = 88;
    const int cap_blocks = (max_keys + bs - 1) / bs;
    std::vector<int32_t> sel((size_t)n_rows * row_stride, 0);
    std::vector<int32_t> counts(n_rows);
    {
        int n = 0;
        for (int k = 0; k < 88; k++) sel[(size_t)0 * row_stride + n++] = k; // crosses 32 and 64
        counts[0] = n;
        n = 0;
        for (int k = 5; k < 91 && n < 70; k += 2) sel[(size_t)1 * row_stride + n++] = k;
        counts[1] = n;
    }
    const int qstride = nh * 2 * hd;
    const int pstride = 2 + hd;
    std::vector<float> hq((size_t)n_rows * qstride);
    for (size_t i = 0; i < hq.size(); i++) hq[i] = rnd((int)i + 100) * 0.5f;

    step_info si{};
    si.n_rows = n_rows;
    si.tpb = 1;
    si.n_real = 1;
    for (int r = 0; r < n_rows; r++) {
        si.n_real_row[r] = 1;
        si.active[r] = 1;
        si.pos[r] = counts[(size_t)r] - 1;
        si.slot[r] = r;
    }
    step_info * d_info = dev<step_info>(q, 1);
    up(q, d_info, {si});
    float * d_q = dev<float>(q, hq.size());
    up(q, d_q, hq);
    int32_t * d_sel = dev<int32_t>(q, sel.size()), *d_counts = dev<int32_t>(q, counts.size());
    int32_t * d_tab = dev<int32_t>(q, src_tab.size());
    up(q, d_sel, sel); up(q, d_counts, counts); up(q, d_tab, src_tab);
    float * d_part_ref = dev<float>(q, (size_t)n_rows * nh * nsp * pstride);
    float * d_part_dir = dev<float>(q, (size_t)n_rows * nh * nsp * pstride);

    auto run_dtype = [&](kv_dtype_t dt, const char * name) {
        kv_dtype_set_kv(dt, dt);
        const bool is_i8 = dt == kv_dtype_t::i8;
        const bool is_i4 = dt == kv_dtype_t::i4;
        const bool has_scales = kv_dtype_has_scales(dt);
        const char * tag = dt == kv_dtype_t::f16 ? "f16" : (is_i8 ? "i8" : "i4");
        const size_t row_bytes = kv_dtype_row_bytes(dt, hd);
        const size_t kv_bytes = (size_t)phys_blocks * nkv * bs * row_bytes;
        const size_t kv_elems = (size_t)phys_blocks * nkv * bs * hd;
        const size_t nq = hd / 32;
        const size_t sc_elems = (size_t)phys_blocks * nkv * bs * nq;
        std::vector<int8_t> ki(is_i8 ? kv_elems : 0), vi(is_i8 ? kv_elems : 0);
        std::vector<uint8_t> k4(is_i4 ? kv_bytes : 0), v4(is_i4 ? kv_bytes : 0);
        std::vector<sycl::half> kh(dt == kv_dtype_t::f16 ? kv_elems : 0);
        std::vector<sycl::half> vh(dt == kv_dtype_t::f16 ? kv_elems : 0);
        std::vector<uint16_t> ks(sc_elems), vs(sc_elems);
        if (is_i8) {
            for (size_t i = 0; i < kv_elems; i++) {
                const float a = rnd((int)i + 700, 1.0f);
                const float b = rnd((int)i + 900, 1.0f);
                ki[i] = (int8_t)(int)(a * 120.f);
                vi[i] = (int8_t)(int)(b * 120.f);
            }
        } else if (is_i4) {
            for (size_t i = 0; i < kv_bytes; i++) {
                const int kl = (int)std::floor(rnd((int)i * 2 + 250, 1.0f) * 8.f);
                const int kh4 = (int)std::floor(rnd((int)i * 2 + 251, 1.0f) * 8.f);
                const int vl = (int)std::floor(rnd((int)i * 2 + 450, 1.0f) * 8.f);
                const int vh4 = (int)std::floor(rnd((int)i * 2 + 451, 1.0f) * 8.f);
                k4[i] = (uint8_t)((kl & 0xF) | ((kh4 & 0xF) << 4));
                v4[i] = (uint8_t)((vl & 0xF) | ((vh4 & 0xF) << 4));
            }
        } else {
            for (size_t i = 0; i < kv_elems; i++) {
                const float a = rnd((int)i + 200, 1.0f);
                const float b = rnd((int)i + 400, 1.0f);
                kh[i] = sycl::half(a);
                vh[i] = sycl::half(b);
            }
        }
        for (size_t i = 0; i < sc_elems; i++) {
            ks[i] = ggml_float_to_half(0.01f + std::fabs(rnd((int)i + 1300)) * 0.002f);
            vs[i] = ggml_float_to_half(0.01f + std::fabs(rnd((int)i + 1500)) * 0.002f);
        }
        void * d_k = nullptr; void * d_v = nullptr;
        sycl::half * d_ks = nullptr, *d_vs = nullptr;
        if (is_i8) {
            int8_t * dk = dev<int8_t>(q, kv_bytes), *dv = dev<int8_t>(q, kv_bytes);
            up(q, dk, ki); up(q, dv, vi); d_k = dk; d_v = dv;
            d_ks = dev<sycl::half>(q, sc_elems); d_vs = dev<sycl::half>(q, sc_elems);
            q.memcpy(d_ks, ks.data(), sc_elems * 2).wait();
            q.memcpy(d_vs, vs.data(), sc_elems * 2).wait();
        } else if (is_i4) {
            uint8_t * dk = dev<uint8_t>(q, kv_bytes), *dv = dev<uint8_t>(q, kv_bytes);
            q.memcpy(dk, k4.data(), kv_bytes).wait();
            q.memcpy(dv, v4.data(), kv_bytes).wait();
            d_k = dk; d_v = dv;
            d_ks = dev<sycl::half>(q, sc_elems); d_vs = dev<sycl::half>(q, sc_elems);
            q.memcpy(d_ks, ks.data(), sc_elems * 2).wait();
            q.memcpy(d_vs, vs.data(), sc_elems * 2).wait();
        } else {
            sycl::half * dk = dev<sycl::half>(q, kv_elems), *dv = dev<sycl::half>(q, kv_elems);
            q.memcpy(dk, kh.data(), kv_elems * 2).wait();
            q.memcpy(dv, vh.data(), kv_elems * 2).wait();
            d_k = dk; d_v = dv;
        }
        // reference: gather into the compact pool, then the classic attention kernel
        const int id_rows = n_rows * cap_blocks; // compact pool blocks
        std::vector<int32_t> htab(id_rows);
        for (int i = 0; i < id_rows; i++) htab[(size_t)i] = i;
        int32_t * d_htab = dev<int32_t>(q, htab.size());
        up(q, d_htab, htab);
        void * d_ck = nullptr, * d_cv = nullptr;
        sycl::half * d_cks = nullptr, *d_cvs = nullptr;
        const size_t c_bytes = (size_t)n_rows * cap_blocks * nkv * bs * row_bytes;
        if (is_i8) {
            d_ck = dev<int8_t>(q, c_bytes); d_cv = dev<int8_t>(q, c_bytes);
            d_cks = dev<sycl::half>(q, (size_t)n_rows * cap_blocks * nkv * bs * nq);
            d_cvs = dev<sycl::half>(q, (size_t)n_rows * cap_blocks * nkv * bs * nq);
        } else if (is_i4) {
            d_ck = dev<uint8_t>(q, c_bytes); d_cv = dev<uint8_t>(q, c_bytes);
            d_cks = dev<sycl::half>(q, (size_t)n_rows * cap_blocks * nkv * bs * nq);
            d_cvs = dev<sycl::half>(q, (size_t)n_rows * cap_blocks * nkv * bs * nq);
        } else {
            d_ck = dev<sycl::half>(q, c_bytes / 2); d_cv = dev<sycl::half>(q, c_bytes / 2);
        }
        qsa_gather_rows_launch(q, d_k, d_v, d_tab, d_sel, d_counts, row_stride, cap_blocks, n_rows, nkv, hd, bs,
                               d_ck, d_cv, d_ks, d_vs, d_cks, d_cvs, (int)row_bytes, (int)row_bytes, (int)nq);
        // info for the compact pool: each row's keys start at compact row r
        step_info sc{};
        sc.n_rows = n_rows;
        sc.tpb = 1;
        sc.n_real = 1;
        for (int r = 0; r < n_rows; r++) {
            sc.n_real_row[r] = 1;
            sc.active[r] = 1;
            sc.pos[r] = counts[(size_t)r] - 1;
            sc.slot[r] = r;
        }
        step_info * d_sc = dev<step_info>(q, 1);
        up(q, d_sc, {sc});
        attn_launch(q, d_q, d_q, d_ck, d_cv, d_part_ref, d_htab, nh, nkv, hd, nsp, d_sc, 1.0f / std::sqrt((float)hd),
                    cap_blocks, n_rows, 1, nullptr, 0, has_scales ? (const void *)d_cks : nullptr,
                    has_scales ? (const void *)d_cvs : nullptr, &sc);
        // direct attention reading the same paged rows through src_tab
        // (classic arithmetic: PF_QSA_DIRECT_V2 defaults on now, so pin the
        // exact arm explicitly for the gather+attn oracle; the A770 profile
        // defaults PF_QSA_I8_DP4A on, so pin that off for the exact oracle)
        setenv("PF_QSA_DIRECT_V2", "0", 1);
        setenv("PF_QSA_I8_DP4A", "0", 1);
        setenv("PF_QSA_I4_HPT", "1", 1);
        setenv("PF_QSA_I4_DPAS", "0", 1);
        const bool ok = qsa_attn_direct_launch(q, d_q, d_k, d_v, d_ks, d_vs, d_part_dir, d_tab, d_sel, d_counts,
                                               row_stride, nh, nkv, hd, nsp, n_rows, 1.0f / std::sqrt((float)hd));
        std::vector<float> ref((size_t)n_rows * nh * nsp * pstride), dir(ref.size());
        q.memcpy(ref.data(), d_part_ref, ref.size() * 4).wait();
        q.memcpy(dir.data(), d_part_dir, dir.size() * 4).wait();
        double mx = 0;
        for (size_t i = 0; i < ref.size(); i++) mx = std::max(mx, (double)std::fabs(ref[i] - dir[i]));
        const bool pass = ok && mx == 0.0;
        std::printf("%-32s %s (max|diff|=%.3g)\n", name, pass ? "OK" : "FAIL", mx);
        if (!pass) g_fail++;
        // PF_QSA_DIRECT_ORDER=1: the GQA-head-adjacent grid permutation is
        // exact and must match the classic direct partials exactly.
        {
            setenv("PF_QSA_DIRECT_ORDER", "1", 1);
            const bool ok_o = qsa_attn_direct_launch(q, d_q, d_k, d_v, d_ks, d_vs, d_part_dir, d_tab, d_sel,
                                                     d_counts, row_stride, nh, nkv, hd, nsp, n_rows,
                                                     1.0f / std::sqrt((float)hd));
            unsetenv("PF_QSA_DIRECT_ORDER");
            std::vector<float> diro(ref.size());
            q.memcpy(diro.data(), d_part_dir, diro.size() * 4).wait();
            double mxo = 0;
            bool bado = !ok_o;
            for (size_t i = 0; i < ref.size(); i++) {
                if (ref[i] == diro[i]) continue;
                mxo = std::max(mxo, (double)std::fabs(ref[i] - diro[i]));
                bado = true;
            }
            char lab[64];
            std::snprintf(lab, sizeof(lab), "qsa_attn_direct order %s", tag);
            std::printf("%-32s %s (max|diff|=%.3g)\n", lab, bado ? "FAIL" : "OK", mxo);
            if (bado) g_fail++;
        }
        // PF_QSA_DIRECT_V2: classic dot/scale layout with hardware exp and
        // fma new-max against the classic gather+attn oracle; near-exact only
        // (exp rounding and the fma rescale differ).  Explicit =1 pins the
        // near-exact arm; the default (unset) is asserted equal to it below.
        {
            setenv("PF_QSA_DIRECT_V2", "1", 1);
            const bool ok_v2 = qsa_attn_direct_launch(q, d_q, d_k, d_v, d_ks, d_vs, d_part_dir, d_tab, d_sel, d_counts,
                                                      row_stride, nh, nkv, hd, nsp, n_rows,
                                                      1.0f / std::sqrt((float)hd));
            std::vector<float> dir2(ref.size());
            q.memcpy(dir2.data(), d_part_dir, dir2.size() * 4).wait();
            double mx2 = 0, mrel2 = 0;
            bool bad2 = !ok_v2;
            for (size_t i = 0; i < ref.size(); i++) {
                if (ref[i] == dir2[i]) continue;
                if (!std::isfinite(ref[i]) || !std::isfinite(dir2[i])) {
                    bad2 = true;
                    continue;
                }
                const double d = std::fabs((double)ref[i] - (double)dir2[i]);
                const double rel = d / std::max(1.0, (double)std::fabs(ref[i]));
                mx2 = std::max(mx2, d);
                mrel2 = std::max(mrel2, rel);
                if (d > 5e-4 * std::max(1.0, (double)std::fabs(ref[i]))) bad2 = true;
            }
            char lab[64];
            std::snprintf(lab, sizeof(lab), "qsa_attn_direct_v2 %s", tag);
            std::printf("%-32s %s (max|diff|=%.3g rel=%.3g)\n", lab, bad2 ? "FAIL" : "OK", mx2, mrel2);
            if (bad2) g_fail++;
            if (dt == kv_dtype_t::i8) {
                // i8 query-quantized dp4a K dot: approximate by construction
                // (32-dim q group absmax/127); assert the attention partials
                // stay close to the f32-scaled i8 oracle.
                setenv("PF_QSA_I8_DP4A", "1", 1);
                const bool ok_dp = qsa_attn_direct_launch(q, d_q, d_k, d_v, d_ks, d_vs, d_part_dir, d_tab, d_sel,
                                                          d_counts, row_stride, nh, nkv, hd, nsp, n_rows,
                                                          1.0f / std::sqrt((float)hd));
                std::vector<float> dirp(ref.size());
                q.memcpy(dirp.data(), d_part_dir, dirp.size() * 4).wait();
                double mxp = 0, mrelp = 0;
                bool badp = !ok_dp;
                for (size_t i = 0; i < ref.size(); i++) {
                    if (ref[i] == dirp[i]) continue;
                    if (!std::isfinite(ref[i]) || !std::isfinite(dirp[i])) {
                        badp = true;
                        continue;
                    }
                    const double d = std::fabs((double)ref[i] - (double)dirp[i]);
                    const double rel = d / std::max(1.0, (double)std::fabs(ref[i]));
                    mxp = std::max(mxp, d);
                    mrelp = std::max(mrelp, rel);
                    if (d > 1e-2 * std::max(1.0, (double)std::fabs(ref[i]))) badp = true;
                }
                std::snprintf(lab, sizeof(lab), "qsa_attn_direct_i8_dp4a");
                std::printf("%-32s %s (max|diff|=%.3g rel=%.3g)\n", lab, badp ? "FAIL" : "OK", mxp, mrelp);
                if (badp) g_fail++;
                setenv("PF_QSA_I8_DP4A", "0", 1);
            }
            unsetenv("PF_QSA_DIRECT_V2");
            if (!is_i4) {
                const bool ok_def = qsa_attn_direct_launch(q, d_q, d_k, d_v, d_ks, d_vs, d_part_dir, d_tab, d_sel,
                                                           d_counts, row_stride, nh, nkv, hd, nsp, n_rows,
                                                           1.0f / std::sqrt((float)hd));
                std::vector<float> dir3(ref.size());
                q.memcpy(dir3.data(), d_part_dir, dir3.size() * 4).wait();
                bool def_eq = ok_def;
                for (size_t i = 0; i < ref.size(); i++) {
                    if (dir3[i] != dir2[i]) {
                        def_eq = false;
                        break;
                    }
                }
                char labd[64];
                std::snprintf(labd, sizeof(labd), "qsa_attn_direct_v2 default %s", tag);
                std::printf("%-32s %s\n", labd, def_eq ? "OK" : "FAIL");
                if (!def_eq) g_fail++;
            } else {
                // i4 profile default V2 is off (classic order); unset V2 must
                // reproduce the pinned classic direct partials exactly.
                const bool ok_def = qsa_attn_direct_launch(q, d_q, d_k, d_v, d_ks, d_vs, d_part_dir, d_tab, d_sel,
                                                           d_counts, row_stride, nh, nkv, hd, nsp, n_rows,
                                                           1.0f / std::sqrt((float)hd));
                std::vector<float> dir3(ref.size());
                q.memcpy(dir3.data(), d_part_dir, dir3.size() * 4).wait();
                bool def_eq = ok_def;
                for (size_t i = 0; i < ref.size(); i++) {
                    if (dir3[i] != dir[i]) {
                        def_eq = false;
                        break;
                    }
                }
                char labd[64];
                std::snprintf(labd, sizeof(labd), "qsa_attn_direct_v2 default %s", tag);
                std::printf("%-32s %s\n", labd, def_eq ? "OK" : "FAIL");
                if (!def_eq) g_fail++;
            }
            setenv("PF_QSA_DIRECT_V2", "0", 1);
        }
        if (is_i4) {
            // Scalar HPT2 fallback (profile default on A770, explicit here):
            // shared K/V unpack across two query heads; same arithmetic per
            // head up to compiler fma contraction, near-exact vs classic.
            setenv("PF_QSA_I4_HPT", "2", 1);
            setenv("PF_QSA_DIRECT_V2", "0", 1);
            const bool ok_h = qsa_attn_direct_launch(q, d_q, d_k, d_v, d_ks, d_vs, d_part_dir, d_tab, d_sel,
                                                     d_counts, row_stride, nh, nkv, hd, nsp, n_rows,
                                                     1.0f / std::sqrt((float)hd));
            std::vector<float> dirh(ref.size());
            q.memcpy(dirh.data(), d_part_dir, dirh.size() * 4).wait();
            double mxh = 0, mrelh = 0;
            bool badh = !ok_h;
            for (size_t i = 0; i < ref.size(); i++) {
                if (ref[i] == dirh[i]) continue;
                if (!std::isfinite(ref[i]) || !std::isfinite(dirh[i])) {
                    badh = true;
                    continue;
                }
                const double d = std::fabs((double)ref[i] - (double)dirh[i]);
                const double rel = d / std::max(1.0, (double)std::fabs(ref[i]));
                mxh = std::max(mxh, d);
                mrelh = std::max(mrelh, rel);
                if (d > 5e-4 * std::max(1.0, (double)std::fabs(ref[i]))) badh = true;
            }
            char labh[64];
            std::snprintf(labh, sizeof(labh), "qsa_attn_direct_i4_hpt2");
            std::printf("%-32s %s (max|diff|=%.3g rel=%.3g)\n", labh, badh ? "FAIL" : "OK", mxh, mrelh);
            if (badh) g_fail++;
            unsetenv("PF_QSA_DIRECT_V2");
            const bool ok_hd = qsa_attn_direct_launch(q, d_q, d_k, d_v, d_ks, d_vs, d_part_dir, d_tab, d_sel,
                                                      d_counts, row_stride, nh, nkv, hd, nsp, n_rows,
                                                      1.0f / std::sqrt((float)hd));
            std::vector<float> dirhd(ref.size());
            q.memcpy(dirhd.data(), d_part_dir, dirhd.size() * 4).wait();
            bool hdeq = ok_hd;
            for (size_t i = 0; i < ref.size(); i++) {
                if (dirhd[i] != dirh[i]) {
                    hdeq = false;
                    break;
                }
            }
            std::snprintf(labh, sizeof(labh), "qsa_attn_direct_i4_hpt2 default");
            std::printf("%-32s %s\n", labh, hdeq ? "OK" : "FAIL");
            if (!hdeq) g_fail++;
            setenv("PF_QSA_DIRECT_V2", "0", 1);
            setenv("PF_QSA_I4_HPT", "1", 1);
        }
        // Single-row decode form: scalar key count + fill of the scratch
        // step_info, which the qwen4exp decode path uses instead of gather
        // (and its fused sinfo write).  Row 0 of the reference partials is
        // the same slice.  HPT1 keeps this arm exact against the oracle.
        setenv("PF_QSA_I4_HPT", "1", 1);
        setenv("PF_QSA_I4_DPAS", "0", 1);
        step_info * d_sd = dev<step_info>(q, 1);
        const int nsel0 = counts[0];
        const bool ok_dec = qsa_attn_direct_launch(q, d_q, d_k, d_v, d_ks, d_vs, d_part_dir, d_tab, d_sel, nullptr,
                                                   row_stride, nh, nkv, hd, nsp, 1, 1.0f / std::sqrt((float)hd),
                                                   nullptr, d_sd, nsel0);
        step_info sd{};
        q.memcpy(&sd, d_sd, sizeof(sd)).wait();
        const size_t dec_n = (size_t)nh * nsp * pstride;
        std::vector<float> dec(dec_n);
        q.memcpy(dec.data(), d_part_dir, dec_n * 4).wait();
        double mxd = 0;
        for (size_t i = 0; i < dec_n; i++) mxd = std::max(mxd, (double)std::fabs(ref[i] - dec[i]));
        const bool info_ok = sd.n_rows == 1 && sd.tpb == 1 && sd.n_real == 1 && sd.n_real_row[0] == 1
                             && sd.active[0] == 1 && sd.pos[0] == nsel0 - 1 && sd.slot[0] == 0;
        const bool pass_dec = ok_dec && mxd == 0.0 && info_ok;
        std::printf("%-32s %s (max|diff|=%.3g info=%d)\n", name, pass_dec ? "OK" : "FAIL", mxd, (int)info_ok);
        if (!pass_dec) g_fail++;
        free(d_sd, q);
        free(d_k, q); free(d_v, q); free(d_ck, q); free(d_cv, q);
        if (d_ks) free(d_ks, q); if (d_vs) free(d_vs, q);
        if (d_cks) free(d_cks, q); if (d_cvs) free(d_cvs, q);
        free(d_htab, q); free(d_sc, q);
        unsetenv("PF_QSA_DIRECT_V2");
        unsetenv("PF_QSA_I8_DP4A");
        unsetenv("PF_QSA_I4_HPT");
        unsetenv("PF_QSA_I4_DPAS");
    };
    run_dtype(kv_dtype_t::f16, "qsa_attn_direct_launch f16");
    run_dtype(kv_dtype_t::i8, "qsa_attn_direct_launch i8");
    run_dtype(kv_dtype_t::i4, "qsa_attn_direct_launch i4");
    // Mixed K:V is not a direct-kernel shape; it must fall back to gather.
    {
        kv_dtype_set_kv(kv_dtype_t::i4, kv_dtype_t::i8);
        const bool ok_mix = qsa_attn_direct_launch(q, d_q, d_tab, d_tab, d_tab, d_tab, d_part_dir, d_tab, d_sel,
                                                    d_counts, row_stride, nh, nkv, hd, nsp, n_rows,
                                                    1.0f / std::sqrt((float)hd));
        std::printf("%-32s %s\n", "qsa_attn_direct mixed fallback", ok_mix ? "FAIL" : "OK");
        if (ok_mix) g_fail++;
    }
    kv_dtype_set_kv(kv_dtype_t::f16, kv_dtype_t::f16);
    free(d_q, q); free(d_sel, q); free(d_counts, q); free(d_tab, q); free(d_part_ref, q); free(d_part_dir, q);
    free(d_info, q);
}


// A770 i4 DPAS direct path: 8 query heads per KV head so the mixed s8 x i4
// SG8 DPAS tile (M=8 heads, N=8 keys, K=32 scale group) is valid.  The DPAS
// K dot uses 32-dim int8 query quantization, so the partials are near-exact
// vs gather+classic attention (same contract as the i8 DP4A path); pin the
// oracle tolerance rather than bit identity.
static void test_qsa_direct_dpas(queue & q) {
    kv_dtype_set_kv(kv_dtype_t::i4, kv_dtype_t::i4);
    const int nh = 16, nkv = 2, hd = 256, bs = kBlockSize;
    const int n_rows = 2, nsp = 4, row_stride = 96;
    const int phys_blocks = 3;
    const int max_keys = 88;
    const int cap_blocks = (max_keys + bs - 1) / bs;
    std::vector<int32_t> src_tab{2, 0, 1};
    std::vector<int32_t> sel((size_t)n_rows * row_stride, 0), counts(n_rows);
    {
        int n = 0;
        for (int k = 0; k < max_keys; k++) sel[(size_t)0 * row_stride + n++] = k;
        counts[0] = n;
        n = 0;
        for (int k = 5; k < 91 && n < 70; k += 2) sel[(size_t)1 * row_stride + n++] = k;
        counts[1] = n;
    }
    const int qstride = nh * 2 * hd, pstride = 2 + hd;
    std::vector<float> hq((size_t)n_rows * qstride);
    for (size_t i = 0; i < hq.size(); i++) hq[i] = rnd((int)i + 3100) * 0.5f;
    const size_t row_bytes = kv_dtype_row_bytes(kv_dtype_t::i4, hd);
    const size_t kv_bytes = (size_t)phys_blocks * nkv * bs * row_bytes;
    const size_t nq = hd / 32;
    const size_t sc_elems = (size_t)phys_blocks * nkv * bs * nq;
    std::vector<uint8_t> k4(kv_bytes), v4(kv_bytes);
    for (size_t i = 0; i < kv_bytes; i++) {
        const int kl = (int)std::floor(rnd((int)i * 2 + 3250, 1.0f) * 8.f);
        const int kh = (int)std::floor(rnd((int)i * 2 + 3251, 1.0f) * 8.f);
        const int vl = (int)std::floor(rnd((int)i * 2 + 3450, 1.0f) * 8.f);
        const int vh = (int)std::floor(rnd((int)i * 2 + 3451, 1.0f) * 8.f);
        k4[i] = (uint8_t)((kl & 0xF) | ((kh & 0xF) << 4));
        v4[i] = (uint8_t)((vl & 0xF) | ((vh & 0xF) << 4));
    }
    std::vector<sycl::half> hks(sc_elems), hvs(sc_elems);
    for (size_t i = 0; i < sc_elems; i++) {
        uint16_t ha = ggml_float_to_half(0.01f + std::fabs(rnd((int)i + 3600)) * 0.002f);
        uint16_t hb = ggml_float_to_half(0.01f + std::fabs(rnd((int)i + 3700)) * 0.002f);
        __builtin_memcpy(&hks[i], &ha, 2);
        __builtin_memcpy(&hvs[i], &hb, 2);
    }
    float * d_q = dev<float>(q, hq.size());
    up(q, d_q, hq);
    uint8_t * d_k = dev<uint8_t>(q, kv_bytes), *d_v = dev<uint8_t>(q, kv_bytes);
    up(q, d_k, k4);
    up(q, d_v, v4);
    sycl::half * d_ks = dev<sycl::half>(q, sc_elems), *d_vs = dev<sycl::half>(q, sc_elems);
    up(q, d_ks, hks);
    up(q, d_vs, hvs);
    int32_t * d_sel = dev<int32_t>(q, sel.size()), *d_counts = dev<int32_t>(q, counts.size());
    int32_t * d_tab = dev<int32_t>(q, src_tab.size());
    up(q, d_sel, sel); up(q, d_counts, counts); up(q, d_tab, src_tab);
    float * d_ref = dev<float>(q, (size_t)n_rows * nh * nsp * pstride);
    float * d_dir = dev<float>(q, (size_t)n_rows * nh * nsp * pstride);

    // gather+classic attention oracle over the same selected rows
    std::vector<int32_t> htab((size_t)n_rows * cap_blocks);
    for (size_t i = 0; i < htab.size(); i++) htab[i] = (int32_t)i;
    int32_t * d_htab = dev<int32_t>(q, htab.size());
    up(q, d_htab, htab);
    const size_t c_bytes = (size_t)n_rows * cap_blocks * nkv * bs * row_bytes;
    const size_t c_sc = (size_t)n_rows * cap_blocks * nkv * bs * nq;
    uint8_t * d_ck = dev<uint8_t>(q, c_bytes), *d_cv = dev<uint8_t>(q, c_bytes);
    sycl::half * d_cks = dev<sycl::half>(q, c_sc), *d_cvs = dev<sycl::half>(q, c_sc);
    qsa_gather_rows_launch(q, d_k, d_v, d_tab, d_sel, d_counts, row_stride, cap_blocks, n_rows, nkv, hd, bs,
                           d_ck, d_cv, d_ks, d_vs, d_cks, d_cvs, (int)row_bytes, (int)row_bytes, (int)nq);
    step_info sc{};
    sc.n_rows = n_rows;
    sc.tpb = 1;
    sc.n_real = 1;
    for (int r = 0; r < n_rows; r++) {
        sc.n_real_row[r] = 1;
        sc.active[r] = 1;
        sc.pos[r] = counts[(size_t)r] - 1;
        sc.slot[r] = r;
    }
    step_info * d_sc = dev<step_info>(q, 1);
    up(q, d_sc, {sc});
    attn_launch(q, d_q, d_q, d_ck, d_cv, d_ref, d_htab, nh, nkv, hd, nsp, d_sc, 1.0f / std::sqrt((float)hd),
                cap_blocks, n_rows, 1, nullptr, 0, (const void *)d_cks, (const void *)d_cvs, &sc);

    setenv("PF_QSA_I4_DPAS", "1", 1);
    const bool ok = qsa_attn_direct_launch(q, d_q, d_k, d_v, d_ks, d_vs, d_dir, d_tab, d_sel, d_counts,
                                           row_stride, nh, nkv, hd, nsp, n_rows, 1.0f / std::sqrt((float)hd));
    const size_t n = (size_t)n_rows * nh * nsp * pstride;
    std::vector<float> ref(n), dir(n);
    q.memcpy(ref.data(), d_ref, n * 4).wait();
    q.memcpy(dir.data(), d_dir, n * 4).wait();
    double mx = 0, mrel = 0;
    bool bad = !ok;
    for (size_t i = 0; i < n; i++) {
        if (ref[i] == dir[i]) continue;
        if (!std::isfinite(ref[i]) || !std::isfinite(dir[i])) {
            bad = true;
            continue;
        }
        const double d = std::fabs((double)ref[i] - (double)dir[i]);
        const double rel = d / std::max(1.0, (double)std::fabs(ref[i]));
        mx = std::max(mx, d);
        mrel = std::max(mrel, rel);
        if (d > 1e-2 * std::max(1.0, (double)std::fabs(ref[i]))) bad = true;
    }
    std::printf("%-32s %s (max|diff|=%.3g rel=%.3g)\n", "qsa_attn_direct_i4_dpas", bad ? "FAIL" : "OK", mx,
                mrel);
    if (bad) g_fail++;

    // decode form via device dyn geometry + inline step_info write
    qsa_dyn_info hdyn{};
    hdyn.n_sel = counts[0];
    qsa_dyn_info * d_dyn = dev<qsa_dyn_info>(q, 1);
    up(q, d_dyn, {hdyn});
    step_info * d_sd = dev<step_info>(q, 1);
    const bool ok_dec = qsa_attn_direct_launch(q, d_q, d_k, d_v, d_ks, d_vs, d_dir, d_tab, d_sel, nullptr,
                                               row_stride, nh, nkv, hd, nsp, 1, 1.0f / std::sqrt((float)hd),
                                               d_dyn, d_sd, 0);
    step_info sd{};
    q.memcpy(&sd, d_sd, sizeof(sd)).wait();
    const size_t dec_n = (size_t)nh * nsp * pstride;
    std::vector<float> dec(dec_n);
    q.memcpy(dec.data(), d_dir, dec_n * 4).wait();
    double mxd = 0, mreld = 0;
    bool badd = !ok_dec;
    for (size_t i = 0; i < dec_n; i++) {
        if (ref[i] == dec[i]) continue;
        if (!std::isfinite(ref[i]) || !std::isfinite(dec[i])) {
            badd = true;
            continue;
        }
        const double d = std::fabs((double)ref[i] - (double)dec[i]);
        const double rel = d / std::max(1.0, (double)std::fabs(ref[i]));
        mxd = std::max(mxd, d);
        mreld = std::max(mreld, rel);
        if (d > 1e-2 * std::max(1.0, (double)std::fabs(ref[i]))) badd = true;
    }
    const bool info_ok = sd.n_rows == 1 && sd.tpb == 1 && sd.n_real == 1 && sd.n_real_row[0] == 1
                         && sd.active[0] == 1 && sd.pos[0] == counts[0] - 1 && sd.slot[0] == 0;
    std::printf("%-32s %s (max|diff|=%.3g rel=%.3g info=%d)\n", "qsa_attn_direct_i4_dpas decode",
                (badd || !info_ok) ? "FAIL" : "OK", mxd, mreld, (int)info_ok);
    if (badd || !info_ok) g_fail++;
    unsetenv("PF_QSA_I4_DPAS");
    kv_dtype_set_kv(kv_dtype_t::f16, kv_dtype_t::f16);
    free(d_q, q); free(d_k, q); free(d_v, q); free(d_ks, q); free(d_vs, q);
    free(d_sel, q); free(d_counts, q); free(d_tab, q); free(d_ref, q); free(d_dir, q);
    free(d_htab, q); free(d_ck, q); free(d_cv, q); free(d_cks, q); free(d_cvs, q);
    free(d_sc, q); free(d_dyn, q); free(d_sd, q);
}

static void qsa_dyn_set(queue & q, qsa_dyn_info * dy, int pos, int kp, int n_top_max) {
    qsa_dyn_info h{};
    h.pos = pos;
    h.n_vis = pos + 1;
    h.n_pool = h.n_vis / kp;
    h.n_top = std::min(h.n_pool, n_top_max);
    h.n_sel = h.n_top * kp + (h.n_vis - h.n_pool * kp);
    h.kp = kp;
    q.memcpy(dy, &h, sizeof(h)).wait();
}

static void test_qsa_dyn(queue & q) {
    qsa_dyn_info * dy = dev<qsa_dyn_info>(q, 1);
    // sinfo: dynamic n_sel
    {
        step_info * info = dev<step_info>(q, 1);
        step_info z{};
        up(q, info, {z});
        qsa_dyn_set(q, dy, 0, 4, 512);
        qsa_dyn_info h{};
        h.n_sel = 37;
        q.memcpy(dy, &h, sizeof(h)).wait();
        qsa_sinfo_launch(q, info, 0, dy);
        step_info o{};
        q.memcpy(&o, info, sizeof(o)).wait();
        const bool ok = o.pos[0] == 36 && o.slot[0] == 0 && o.n_rows == 1;
        std::printf("%-32s %s\n", "qsa_sinfo_launch dyn", ok ? "OK" : "FAIL");
        if (!ok) g_fail++;
        free(info, q);
    }
    // indexer: pos from dyn
    {
        const int K = 64, id = 32, inh = 2, n_rot = 16, qrows = inh * id;
        std::vector<uint16_t> qw((size_t)qrows * K), kw((size_t)id * K);
        std::vector<float> x(K), qn(id);
        for (size_t i = 0; i < qw.size(); i++) {
            const float v = rnd((int)i + 9100) * 0.1f;
            uint32_t b;
            std::memcpy(&b, &v, 4);
            qw[i] = (uint16_t)(b >> 16);
        }
        for (size_t i = 0; i < kw.size(); i++) {
            const float v = rnd((int)i + 9300) * 0.1f;
            uint32_t b;
            std::memcpy(&b, &v, 4);
            kw[i] = (uint16_t)(b >> 16);
        }
        for (int i = 0; i < K; i++) x[i] = rnd(i + 9400);
        for (int i = 0; i < id; i++) qn[i] = 0.5f + 0.1f * (i % 7);
        uint16_t * dqw = dev<uint16_t>(q, qw.size()), *dkw = dev<uint16_t>(q, kw.size());
        float * dx = dev<float>(q, K), *dqn = dev<float>(q, id);
        float * dqo0 = dev<float>(q, qrows), *dko0 = dev<float>(q, id);
        float * dqo1 = dev<float>(q, qrows), *dko1 = dev<float>(q, id);
        up(q, dqw, qw); up(q, dkw, kw); up(q, dx, x); up(q, dqn, qn);
        qsa_indexer_launch(q, dx, dqw, dkw, K, inh, id, n_rot, 10000.f, 13, dqn, dqo0, dko0, 1e-6f);
        qsa_dyn_set(q, dy, 13, 4, 512);
        qsa_indexer_launch(q, dx, dqw, dkw, K, inh, id, n_rot, 10000.f, 0, dqn, dqo1, dko1, 1e-6f, dy);
        std::vector<float> a(qrows), b(qrows), ka(id), kb(id);
        dn(q, a, dqo0); dn(q, b, dqo1); dn(q, ka, dko0); dn(q, kb, dko1);
        check_f32("qsa_indexer dyn q", b, a, 0.0);
        check_f32("qsa_indexer dyn k", kb, ka, 0.0);
        free(dqw, q); free(dkw, q); free(dx, q); free(dqn, q);
        free(dqo0, q); free(dko0, q); free(dqo1, q); free(dko1, q);
    }
    // idx_update: multi-token ring/pool evolution matches the scalar calls
    {
        const int id = 32, kp = 2, n_rot = 16;
        std::vector<std::vector<float>> ks(4, std::vector<float>(id));
        std::vector<float> kn(id);
        for (int t = 0; t < 4; t++) {
            for (int i = 0; i < id; i++) ks[t][i] = rnd(t * 100 + i + 9500);
        }
        for (int i = 0; i < id; i++) kn[i] = 0.6f + 0.1f * (i % 5);
        sycl::half * r0 = dev<sycl::half>(q, (size_t)kp * id), *p0 = dev<sycl::half>(q, id);
        sycl::half * r1 = dev<sycl::half>(q, (size_t)kp * id), *p1 = dev<sycl::half>(q, id);
        float * dkn = dev<float>(q, id);
        up(q, dkn, kn);
        q.memset(r0, 0, (size_t)kp * id * 2); q.memset(p0, 0, (size_t)id * 2);
        q.memset(r1, 0, (size_t)kp * id * 2); q.memset(p1, 0, (size_t)id * 2);
        float * dks[4];
        for (int t = 0; t < 4; t++) {
            dks[t] = dev<float>(q, id);
            up(q, dks[t], ks[t]);
        }
        for (int t = 0; t < 4; t++) {
            qsa_idx_update_launch(q, dks[t], t, r0, p0, dkn, id, kp, n_rot, 10000.f, 1e-6f);
            qsa_dyn_set(q, dy, t, kp, 512);
            qsa_idx_update_launch(q, dks[t], 0, r1, p1, dkn, id, kp, n_rot, 10000.f, 1e-6f, dy);
        }
        std::vector<sycl::half> hr0((size_t)kp * id), hp0(id), hr1((size_t)kp * id), hp1(id);
        dn(q, hr0, r0); dn(q, hp0, p0); dn(q, hr1, r1); dn(q, hp1, p1);
        bool ok = std::memcmp(hr0.data(), hr1.data(), hr0.size() * 2) == 0
                  && std::memcmp(hp0.data(), hp1.data(), hp0.size() * 2) == 0;
        std::printf("%-32s %s\n", "qsa_idx_update dyn", ok ? "OK" : "FAIL");
        if (!ok) g_fail++;
        for (int t = 0; t < 4; t++) free(dks[t], q);
        free(r0, q); free(p0, q); free(r1, q); free(p1, q); free(dkn, q);
    }
    // score: active pool bound from dyn, grid capacity larger
    {
        const int id = 32, inh = 4, np = 70, cap = 96;
        std::vector<float> qa((size_t)inh * id), ph((size_t)cap * id);
        for (size_t i = 0; i < qa.size(); i++) qa[i] = rnd((int)i + 9600);
        std::vector<sycl::half> pool((size_t)cap * id);
        for (size_t i = 0; i < pool.size(); i++) {
            pool[i] = sycl::half(rnd((int)i + 9700));
        }
        float * dqa = dev<float>(q, qa.size());
        sycl::half * dpl = dev<sycl::half>(q, pool.size());
        float * ds0 = dev<float>(q, cap), *ds1 = dev<float>(q, cap);
        up(q, dqa, qa); up(q, dpl, pool);
        for (int i = 0; i < cap; i++) {
            q.memset(ds1 + i, 0x5a, 4);
        }
        qsa_score_launch(q, dqa, dpl, np, id, inh, 0.7f, ds0);
        qsa_dyn_set(q, dy, np * 4 - 1, 4, 512);
        qsa_score_launch(q, dqa, dpl, cap, id, inh, 0.7f, ds1, dy);
        std::vector<float> a(np), b(cap);
        q.memcpy(a.data(), ds0, np * 4).wait();
        q.memcpy(b.data(), ds1, cap * 4).wait();
        bool ok = std::memcmp(a.data(), b.data(), np * 4) == 0;
        float sentinel = 0.f;
        std::memcpy(&sentinel, &b[np], 4);
        uint32_t sb;
        std::memcpy(&sb, &sentinel, 4);
        ok = ok && sb == 0x5a5a5a5aU;
        std::printf("%-32s %s\n", "qsa_score dyn", ok ? "OK" : "FAIL");
        if (!ok) g_fail++;
        free(dqa, q); free(dpl, q); free(ds0, q); free(ds1, q);
    }
    // topk single + par: dyn grid capacity vs host scalar, including the
    // dense-equivalent boundary and an active count smaller than the grid.
    {
        const int kp = 4, ntmax = 512;
        const int np_cap = 2048;
        std::vector<float> sc(np_cap);
        for (int i = 0; i < np_cap; i++) sc[i] = rnd(i + 10000) * 3.f;
        // a few exact ties to exercise the index tie-break
        for (int i = 0; i < 17; i++) sc[700 + i * 37] = 1.25f;
        float * dsc = dev<float>(q, np_cap);
        up(q, dsc, sc);
        int32_t * p0 = dev<int32_t>(q, 512), *s0 = dev<int32_t>(q, 2600);
        int32_t * p1 = dev<int32_t>(q, 512), *s1 = dev<int32_t>(q, 2600);
        int32_t * p2 = dev<int32_t>(q, 512), *s2 = dev<int32_t>(q, 2600);
        uint32_t * hist = dev<uint32_t>(q, 512);
        uint64_t * pref = dev<uint64_t>(q, 1);
        int32_t * rem = dev<int32_t>(q, 1), *cnt = dev<int32_t>(q, 1);
        const int pos_list[] = {4103, 2050};
        bool ok_s = true, ok_p = true;
        for (int ci = 0; ci < 2; ci++) {
            const int pos = pos_list[ci];
            const int nvis = pos + 1, npv = nvis / kp, ntv = std::min(npv, ntmax);
            const int nsel = ntv * kp + (nvis - npv * kp);
            qsa_dyn_set(q, dy, pos, kp, ntmax);
            qsa_topk_launch(q, dsc, npv, ntv, kp, nvis, p0, s0, 1);
            qsa_topk_launch(q, dsc, np_cap, ntmax, kp, nvis, p1, s1, 1, dy);
            qsa_topk_par_launch(q, dsc, npv, ntv, kp, nvis, p2, s2, 1, hist, pref, rem, cnt);
            std::vector<int32_t> a0(ntv), a1(ntv), e0(nsel), e1(nsel);
            q.memcpy(a0.data(), p0, ntv * 4).wait(); q.memcpy(a1.data(), p1, ntv * 4).wait();
            q.memcpy(e0.data(), s0, nsel * 4).wait(); q.memcpy(e1.data(), s1, nsel * 4).wait();
            ok_s = ok_s && a0 == a1 && e0 == e1;
            int32_t * p3 = dev<int32_t>(q, 512), *s3 = dev<int32_t>(q, 2600);
            qsa_topk_par_launch(q, dsc, np_cap, ntmax, kp, nvis, p3, s3, 1, hist, pref, rem, cnt, dy);
            std::vector<int32_t> a3(ntv), e3(nsel);
            q.memcpy(a3.data(), p3, ntv * 4).wait(); q.memcpy(e3.data(), s3, nsel * 4).wait();
            ok_p = ok_p && a0 == a3 && e0 == e3;
            free(p3, q); free(s3, q);
        }
        std::printf("%-32s %s\n", "qsa_topk_launch dyn", ok_s ? "OK" : "FAIL");
        std::printf("%-32s %s\n", "qsa_topk_par_launch dyn", ok_p ? "OK" : "FAIL");
        if (!ok_s) g_fail++;
        if (!ok_p) g_fail++;
        free(dsc, q); free(p0, q); free(s0, q); free(p1, q); free(s1, q); free(p2, q); free(s2, q);
        free(hist, q); free(pref, q); free(rem, q); free(cnt, q);
    }
    // gather: active n_sel from dyn, grid capacity larger than active
    {
        const int nkv = 1, hd = 32, bs = 32, cap_sel = 64, active = 21;
        const int rowb = hd * 2;
        std::vector<uint8_t> kp0((size_t)2 * bs * rowb), vp0((size_t)2 * bs * rowb);
        for (size_t i = 0; i < kp0.size(); i++) {
            kp0[i] = (uint8_t)((i * 37 + 11) & 0xff);
            vp0[i] = (uint8_t)((i * 53 + 7) & 0xff);
        }
        std::vector<int32_t> tab = {0, 1};
        std::vector<int32_t> sel(cap_sel);
        for (int i = 0; i < cap_sel; i++) sel[i] = (i * 7) % 64;
        uint8_t * dkp = dev<uint8_t>(q, kp0.size()), *dvp = dev<uint8_t>(q, vp0.size());
        up(q, dkp, kp0); up(q, dvp, vp0);
        int32_t * dtab = dev<int32_t>(q, 2), *dsel = dev<int32_t>(q, cap_sel);
        up(q, dtab, tab); up(q, dsel, sel);
        void * ck0 = dev<uint8_t>(q, (size_t)2 * bs * rowb), *cv0 = dev<uint8_t>(q, (size_t)2 * bs * rowb);
        void * ck1 = dev<uint8_t>(q, (size_t)2 * bs * rowb), *cv1 = dev<uint8_t>(q, (size_t)2 * bs * rowb);
        q.memset(ck0, 0, (size_t)2 * bs * rowb); q.memset(cv0, 0, (size_t)2 * bs * rowb);
        q.memset(ck1, 0, (size_t)2 * bs * rowb); q.memset(cv1, 0, (size_t)2 * bs * rowb);
        qsa_gather_launch(q, dkp, dvp, dtab, dsel, active, nkv, hd, bs, ck0, cv0, nullptr, nullptr, nullptr, nullptr,
                          rowb, rowb, 0);
        qsa_dyn_set(q, dy, 0, 4, 512);
        qsa_dyn_info h{};
        h.n_sel = active;
        q.memcpy(dy, &h, sizeof(h)).wait();
        step_info * ginfo = dev<step_info>(q, 1);
        step_info zinfo{};
        up(q, ginfo, {zinfo});
        qsa_gather_launch(q, dkp, dvp, dtab, dsel, cap_sel, nkv, hd, bs, ck1, cv1, nullptr, nullptr, nullptr, nullptr,
                          rowb, rowb, 0, dy, ginfo);
        step_info oinfo{};
        q.memcpy(&oinfo, ginfo, sizeof(oinfo)).wait();
        std::vector<uint8_t> a0((size_t)2 * bs * rowb), b0((size_t)2 * bs * rowb);
        std::vector<uint8_t> a1((size_t)2 * bs * rowb), b1((size_t)2 * bs * rowb);
        q.memcpy(a0.data(), ck0, a0.size()).wait(); q.memcpy(b0.data(), ck1, b0.size()).wait();
        q.memcpy(a1.data(), cv0, a1.size()).wait(); q.memcpy(b1.data(), cv1, b1.size()).wait();
        const bool ok = a0 == b0 && a1 == b1 && oinfo.n_rows == 1 && oinfo.pos[0] == active - 1
                        && oinfo.slot[0] == 0;
        std::printf("%-32s %s\n", "qsa_gather_launch dyn", ok ? "OK" : "FAIL");
        if (!ok) g_fail++;
        free(ginfo, q);
        free(dkp, q); free(dvp, q); free(dtab, q); free(dsel, q);
        free(ck0, q); free(cv0, q); free(ck1, q); free(cv1, q);
    }
    free(dy, q);
}

int main() {
    try {
        queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
        std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        test_moe_scatter(q);
        test_moe_down_corr(q);
        test_mtp(q);
        test_qsa(q);
        test_qsa_direct(q);
        test_qsa_direct_dpas(q);
        test_qsa_dyn(q);
        test_qsa_topk_par(q);
        test_qsa_indexer(q);
        test_qsa_idx_update(q);
        test_qsa_indexer_batch(q);
        test_qsa_idx_update_batch(q);
        test_qsa_score_rows(q);
        test_qsa_topk_rows(q);
    } catch (const sycl::exception & e) {
        std::printf("SYCL exception: %s\n", e.what());
        return 1;
    }
    if (g_fail) {
        std::printf("test_kernel_units_moe_qsa: FAILURES: %d\n", g_fail);
        return 1;
    }
    std::printf("test_kernel_units_moe_qsa: all units OK\n");
    return 0;
}
