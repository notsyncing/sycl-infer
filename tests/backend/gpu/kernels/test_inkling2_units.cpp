// Model-free unit tests for the Inkling-2-Mini kernels in
// src/backend/gpu/kernels/inkling2.cpp.  Each case builds synthetic data, runs
// one launcher and compares against a scalar reference written here.
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "kernels.h"
#include "quant.h"

using namespace si;
using namespace sycl;

static int g_fail = 0;

static void check(const char * name, const std::vector<float> & got, const std::vector<float> & exp, double tol,
                  double floor = 1.0) {
    bool ok = got.size() == exp.size();
    double maxd = 0, maxv = 0;
    for (size_t i = 0; ok && i < got.size(); i++) {
        maxd = std::max(maxd, (double)std::fabs(got[i] - exp[i]));
        maxv = std::max(maxv, (double)std::fabs(exp[i]));
    }
    ok = ok && maxd <= tol * std::max(floor, maxv);
    std::printf("%-32s n=%-5zu max|exp|=%.4f max|diff|=%.2e %s\n", name, got.size(), maxv, maxd, ok ? "OK" : "FAIL");
    if (!ok) g_fail++;
}

template <typename T> static T * dev(queue & q, size_t n) { return malloc_device<T>(n, q); }
template <typename T> static void up(queue & q, T * d, const std::vector<T> & h) {
    q.memcpy(d, h.data(), h.size() * sizeof(T)).wait();
}
template <typename T> static void down(queue & q, std::vector<T> & h, const T * d) {
    q.memcpy(h.data(), d, h.size() * sizeof(T)).wait();
}
static float rnd(int i) {
    const unsigned h = (unsigned)(i * 2654435761u + 1013904223u);
    return ((float)((h >> 8) & 0xffff) / 32768.0f - 1.0f);
}
static float sig_(float x) { return 1.f / (1.f + std::exp(-x)); }

static void test_nvfp4_moe(queue & q) {
    const int K = 128, N = 4, topk = 2;
    std::vector<block_nvfp4> w((size_t)topk * N * (K / 64));
    for (size_t i = 0; i < w.size(); i++) {
        for (int s = 0; s < 4; s++) {
            w[i].d[s] = 0x38; // UE4M3(1.0)
        }
        for (int j = 0; j < 32; j++) {
            w[i].qs[j] = (uint8_t)(((j * 7 + (int)i) & 0xF) | (((j * 3 + 2) & 0xF) << 4));
        }
    }
    std::vector<int32_t> ids = {1, 0};
    std::vector<float> scales = {0.5f, 2.0f}, wmul = {1.f, 0.25f};
    std::vector<float> x((size_t)K);
    for (int i = 0; i < K; i++) x[(size_t)i] = rnd(i + 11);
    std::vector<float> got((size_t)topk * N), exp((size_t)topk * N);
    for (int j = 0; j < topk; j++) {
        const int id = ids[(size_t)j];
        const float alpha = scales[(size_t)id] * wmul[(size_t)j];
        for (int r = 0; r < N; r++) {
            const block_nvfp4 * row = &w[((size_t)id * N + r) * (K / 64)];
            std::vector<float> rowf((size_t)K);
            for (int b = 0; b < K / 64; b++) dequantize_block_nvfp4(&row[b], &rowf[(size_t)b * 64]);
            float a = 0;
            for (int k = 0; k < K; k++) a += rowf[(size_t)k] * x[(size_t)k];
            exp[(size_t)j * N + r] = alpha * a;
        }
    }
    auto dw = dev<block_nvfp4>(q, w.size());
    auto di = dev<int32_t>(q, topk);
    auto ds = dev<float>(q, scales.size());
    auto dmu = dev<float>(q, wmul.size());
    auto dx = dev<float>(q, K);
    auto dout = dev<float>(q, got.size());
    up(q, dw, w);
    up(q, di, ids);
    up(q, ds, scales);
    up(q, dmu, wmul);
    up(q, dx, x);
    ink_nvfp4_moe_launch(q, dw, (size_t)N * (K / 64) * 36, di, ds, dmu, dx, dout, K, N, topk, 0, N);
    down(q, got, dout);
    check("ink_nvfp4_moe_launch", got, exp, 2e-3);
    free(dw, q); free(di, q); free(ds, q); free(dmu, q); free(dx, q); free(dout, q);
}

static void test_q8_0(queue & q) {
    const int K = 64, N = 2, topk = 2;
    std::vector<uint8_t> w((size_t)topk * N * (K / 32) * 34);
    for (size_t i = 0; i < w.size(); i += 34) {
        w[i] = 0x00; w[i + 1] = 0x3C; // f16 1.0
        for (int j = 0; j < 32; j++) w[i + 2 + (size_t)j] = (uint8_t)((int)((j * 5 + i) & 0x7F) - 32);
    }
    std::vector<ink_nvfp4_seg> segs(topk);
    std::vector<float> x((size_t)K), got((size_t)topk * N), exp((size_t)topk * N);
    for (int i = 0; i < K; i++) x[(size_t)i] = rnd(i + 3);
    auto dw = dev<uint8_t>(q, w.size());
    auto dx = dev<float>(q, K);
    auto dout = dev<float>(q, got.size());
    up(q, dw, w);
    up(q, dx, x);
    for (int j = 0; j < topk; j++) {
        segs[(size_t)j].w = dw + (size_t)j * N * (K / 32) * 34;
        segs[(size_t)j].x = dx;
        segs[(size_t)j].out = dout + (size_t)j * N;
        segs[(size_t)j].alpha = 0.5f + j;
        for (int r = 0; r < N; r++) {
            const uint8_t * row = w.data() + ((size_t)j * N + (size_t)r) * (K / 32) * 34;
            float a = 0;
            for (int k = 0; k < K; k++) {
                const uint8_t * blk = row + (size_t)(k / 32) * 34;
                const float d = ggml_half_to_float((uint16_t)(blk[0] | (blk[1] << 8)));
                a += d * (float)(int8_t)blk[2 + (k & 31)] * x[(size_t)k];
            }
            exp[(size_t)j * N + r] = segs[(size_t)j].alpha * a;
        }
    }
    auto dsegs = dev<ink_nvfp4_seg>(q, topk);
    up(q, dsegs, segs);
    ink_q8_0_gemv_launch(q, dsegs, topk, K, N, 1, K, N);
    down(q, got, dout);
    check("ink_q8_0_gemv_launch", got, exp, 1e-5, 1e-3);
    free(dw, q); free(dx, q); free(dout, q); free(dsegs, q);
}

static void test_router(queue & q) {
    const int ne = 8, topk = 2;
    std::vector<float> logits = {0.5f, -1.f, 2.f, 0.1f, 1.5f, -0.2f, 0.3f, -2.f};
    std::vector<float> bias = {0, 0, 0, 0, 0, 0, 0, 0};
    std::vector<int32_t> ids((size_t)topk), exp_ids;
    std::vector<float> wts((size_t)topk), exp_wts;
    auto dl = dev<float>(q, ne); auto db = dev<float>(q, ne);
    auto di = dev<int32_t>(q, topk); auto dwt = dev<float>(q, topk);
    up(q, dl, logits); up(q, db, bias);
    ink_router_launch(q, dl, db, di, dwt, 1, ne, topk, 8.f, 1e-20f);
    down(q, ids, di); down(q, wts, dwt);
    std::vector<int> order = {0, 1, 2, 3, 4, 5, 6, 7};
    std::sort(order.begin(), order.end(), [&](int a, int b) { return logits[(size_t)a] > logits[(size_t)b]; });
    float sum = 1e-20f;
    for (int j = 0; j < topk; j++) sum += sig_(logits[(size_t)order[(size_t)j]]);
    for (int j = 0; j < topk; j++) {
        exp_ids.push_back(order[(size_t)j]);
        exp_wts.push_back(sig_(logits[(size_t)order[(size_t)j]]) * 8.f / sum);
    }
    bool ok = true;
    for (int j = 0; j < topk; j++) ok = ok && ids[(size_t)j] == exp_ids[(size_t)j];
    check("ink_router ids", {ok ? 1.f : 0.f}, {1.f}, 0);
    check("ink_router weights", wts, exp_wts, 1e-5);
    free(dl, q); free(db, q); free(di, q); free(dwt, q);
}

static void test_situ(queue & q) {
    const int n = 3, ff = 4;
    std::vector<float> gu((size_t)n * 2 * ff);
    for (int i = 0; i < (int)gu.size(); i++) gu[(size_t)i] = rnd(i + 7) * 3.f;
    std::vector<float> got((size_t)n * ff), exp((size_t)n * ff);
    const float beta = 4.f, lb = 25.f;
    for (int t = 0; t < n; t++) {
        for (int j = 0; j < ff; j++) {
            const float g = gu[(size_t)t * 2 * ff + j];
            const float u = gu[(size_t)t * 2 * ff + ff + j];
            exp[(size_t)t * ff + j] = beta * std::tanh(g / beta) * sig_(g) * lb * std::tanh(u / lb);
        }
    }
    auto dg = dev<float>(q, gu.size()); auto dh = dev<float>(q, got.size());
    up(q, dg, gu);
    ink_situ_batch_launch(q, dg, dh, n, ff, beta, lb);
    down(q, got, dh);
    check("ink_situ_batch_launch", got, exp, 1e-5);
    free(dg, q); free(dh, q);
}

static void test_conv(queue & q) {
    const int C = 8, k = 4, hist = 3;
    std::vector<float> w((size_t)C * k), x((size_t)2 * C), state((size_t)hist * C, 0.f);
    for (int i = 0; i < C * k; i++) w[(size_t)i] = rnd(i + 5);
    for (int i = 0; i < 2 * C; i++) x[(size_t)i] = rnd(i + 17);
    std::vector<float> got((size_t)2 * C), exp((size_t)2 * C), st = state;
    auto dw = dev<float>(q, w.size()); auto dx = dev<float>(q, x.size());
    auto ds = dev<float>(q, state.size()); auto dout = dev<float>(q, got.size());
    up(q, dw, w); up(q, dx, x); up(q, ds, state);
    ink_conv_launch(q, dx, dw, nullptr, ds, dout, 2, C, C, k);
    down(q, got, dout);
    for (int t = 0; t < 2; t++) {
        float xw[4];
        for (int lag = 0; lag < k; lag++) xw[lag] = lag < k - 1 ? st[(size_t)lag * C + 0] : x[(size_t)t * C + 0];
        // scalar per channel
        for (int c = 0; c < C; c++) {
            float xc[4];
            for (int lag = 0; lag < k; lag++) xc[lag] = lag < k - 1 ? st[(size_t)lag * C + c] : x[(size_t)t * C + c];
            float s = 0;
            for (int lag = 0; lag < k; lag++) s += xc[lag] * w[(size_t)c * k + lag];
            exp[(size_t)t * C + c] = (x[(size_t)t * C + c] + s) / std::sqrt((float)k + 1.f);
            for (int lag = 0; lag < k - 1; lag++) st[(size_t)lag * C + c] = xc[lag + 1];
        }
        (void)xw;
    }
    check("ink_conv_launch", got, exp, 1e-5);
    std::vector<float> gs(state.size());
    down(q, gs, ds);
    check("ink_conv state", gs, st, 1e-5);
    free(dw, q); free(dx, q); free(ds, q); free(dout, q);
}


static void test_clip(queue & q) {
    const int nh = 2, nkv = 1, hd = 128, nrel = 4;
    std::vector<float> qb((size_t)nh * hd), kb((size_t)nkv * hd), rb((size_t)nh * nrel), vb((size_t)nkv * hd);
    std::vector<float> qc((size_t)hd * nh), rc((size_t)nrel * nh), tau = {1.5f};
    for (int i = 0; i < nh * hd; i++) qb[(size_t)i] = rnd(i + 1) * 3.f;
    for (int i = 0; i < nkv * hd; i++) { kb[(size_t)i] = rnd(i + 2) * 3.f; vb[(size_t)i] = rnd(i + 3) * 3.f; }
    for (int i = 0; i < nh * nrel; i++) rb[(size_t)i] = rnd(i + 4) * 3.f;
    for (int i = 0; i < hd * nh; i++) qc[(size_t)i] = 0.5f + 0.01f * (i % 7);
    for (int i = 0; i < nrel * nh; i++) rc[(size_t)i] = 0.5f + 0.01f * (i % 5);
    std::vector<float> got = qb, exp = qb, gk = kb, ek = kb, gr = rb, er = rb, gv = vb, ev = vb;
    auto dq = dev<float>(q, qb.size()); auto dk = dev<float>(q, kb.size()); auto dr = dev<float>(q, rb.size());
    auto dv = dev<float>(q, vb.size()); auto dqc = dev<float>(q, qc.size()); auto drc = dev<float>(q, rc.size());
    auto dt = dev<float>(q, 1);
    up(q, dq, qb); up(q, dk, kb); up(q, dr, rb); up(q, dv, vb); up(q, dqc, qc); up(q, drc, rc); up(q, dt, tau);
    ink_clip_launch(q, dq, dk, dr, dv, dqc, drc, dt, 1, nh, nkv, hd, nrel, 10.f, 8.f, 1e-6f);
    down(q, got, dq); down(q, gk, dk); down(q, gr, dr); down(q, gv, dv);
    auto l2 = [](std::vector<float> & v, int off, int n, float th) {
        float ss = 0;
        for (int i = 0; i < n; i++) ss += v[(size_t)off + i] * v[(size_t)off + i];
        const float nn = std::sqrt(ss);
        const float f = th / std::max(nn, th);
        for (int i = 0; i < n; i++) v[(size_t)off + i] *= f;
    };
    for (int h = 0; h < nh; h++) {
        for (int d = 0; d < hd; d++) exp[(size_t)h * hd + d] *= qc[(size_t)d + (size_t)h * hd];
        l2(exp, h * hd, hd, 10.f);
        for (int d = 0; d < hd; d++) exp[(size_t)h * hd + d] *= tau[0];
        for (int r = 0; r < nrel; r++) er[(size_t)h * nrel + r] *= rc[(size_t)r + (size_t)h * nrel];
        l2(er, h * nrel, nrel, 8.f);
        for (int r = 0; r < nrel; r++) er[(size_t)h * nrel + r] *= tau[0];
    }
    for (int h = 0; h < nkv; h++) {
        l2(ek, h * hd, hd, 10.f);
        float ss = 0;
        for (int d = 0; d < hd; d++) ss += ev[(size_t)h * hd + d] * ev[(size_t)h * hd + d];
        const float f = 1.f / std::sqrt(ss / hd + 1e-6f);
        for (int d = 0; d < hd; d++) ev[(size_t)h * hd + d] *= f;
    }
    check("ink_clip q", got, exp, 1e-4);
    check("ink_clip k", gk, ek, 1e-4);
    check("ink_clip r", gr, er, 1e-4);
    check("ink_clip v", gv, ev, 1e-4);
    free(dq, q); free(dk, q); free(dr, q); free(dv, q); free(dqc, q); free(drc, q); free(dt, q);
}

static void test_kv_store(queue & q) {
    const int ntok = 2, kv = 4, cap = 4, pos0 = 1;
    std::vector<float> k((size_t)ntok * kv), v((size_t)ntok * kv);
    for (int i = 0; i < ntok * kv; i++) { k[(size_t)i] = rnd(i + 1); v[(size_t)i] = rnd(i + 9); }
    std::vector<sycl::half> ks((size_t)cap * kv, sycl::half(0.f)), vs((size_t)cap * kv, sycl::half(0.f));
    auto dk = dev<float>(q, k.size()); auto dv = dev<float>(q, v.size());
    auto dks = dev<sycl::half>(q, ks.size()); auto dvs = dev<sycl::half>(q, vs.size());
    up(q, dk, k); up(q, dv, v); up(q, dks, ks); up(q, dvs, vs);
    ink_kv_store_launch(q, dk, dv, dks, dvs, cap, pos0, ntok, kv);
    std::vector<sycl::half> gks(ks.size()), gvs(vs.size());
    down(q, gks, dks); down(q, gvs, dvs);
    std::vector<float> got, exp;
    for (int t = 0; t < ntok; t++) {
        const int cell = (pos0 + t) % cap;
        for (int d = 0; d < kv; d++) {
            got.push_back((float)gks[(size_t)cell * kv + d]);
            exp.push_back((float)sycl::half(k[(size_t)t * kv + d]));
            got.push_back((float)gvs[(size_t)cell * kv + d]);
            exp.push_back((float)sycl::half(v[(size_t)t * kv + d]));
        }
    }
    check("ink_kv_store_launch", got, exp, 1e-6);
    free(dk, q); free(dv, q); free(dks, q); free(dvs, q);
}

static void test_attn(queue & q) {
    const int ntok = 2, nh = 2, nkv = 1, hd = 128, nrel = 4, extent = 8, win = 8, cap = 16, kv = 128;
    std::vector<float> qb((size_t)ntok * nh * hd), rb((size_t)ntok * nh * nrel), sink((size_t)ntok * nh, 0.f);
    std::vector<sycl::half> ks((size_t)cap * kv), vs((size_t)cap * kv);
    std::vector<float> bias((size_t)extent * nrel);
    for (int i = 0; i < ntok * nh * hd; i++) qb[(size_t)i] = rnd(i + 1);
    for (int i = 0; i < ntok * nh * nrel; i++) rb[(size_t)i] = rnd(i + 2) * 0.1f;
    for (int i = 0; i < cap * kv; i++) { ks[(size_t)i] = sycl::half(rnd(i + 3)); vs[(size_t)i] = sycl::half(rnd(i + 4)); }
    for (int i = 0; i < extent * nrel; i++) bias[(size_t)i] = rnd(i + 5) * 0.2f;
    std::vector<float> got((size_t)ntok * nh * hd), exp((size_t)ntok * nh * hd);
    auto dq = dev<float>(q, qb.size()); auto dr = dev<float>(q, rb.size()); auto dsk = dev<float>(q, sink.size());
    auto dk = dev<sycl::half>(q, ks.size()); auto dv = dev<sycl::half>(q, vs.size());
    auto db = dev<float>(q, bias.size()); auto dout = dev<float>(q, got.size());
    up(q, dq, qb); up(q, dr, rb); up(q, dsk, sink); up(q, dk, ks); up(q, dv, vs); up(q, db, bias);
    ink_attn_launch(q, dq, dk, dv, dr, db, dsk, dout, ntok, nh, nkv, hd, nrel, extent, win, 0, cap, 0);
    down(q, got, dout);
    for (int t = 0; t < ntok; t++) {
        for (int h = 0; h < nh; h++) {
            const int pos = t;
            std::vector<float> sc;
            for (int p = 0; p <= pos; p++) {
                float dot = 0;
                for (int d = 0; d < hd; d++) dot += qb[(size_t)(t * nh + h) * hd + d] * (float)ks[(size_t)p * kv + d];
                float b = 0;
                const int dist = pos - p;
                if (dist < extent) {
                    for (int r = 0; r < nrel; r++) b += bias[(size_t)dist * nrel + r] * rb[(size_t)(t * nh + h) * nrel + r];
                }
                sc.push_back(dot / std::sqrt((float)hd) + b - sink[(size_t)t * nh + h]);
            }
            const float mx = std::max(0.f, *std::max_element(sc.begin(), sc.end()));
            float sum = std::exp(-mx);
            for (float s : sc) sum += std::exp(s - mx);
            for (int d = 0; d < hd; d++) {
                float a = 0;
                for (int p = 0; p <= pos; p++) a += std::exp(sc[(size_t)p] - mx) * (float)vs[(size_t)p * kv + d];
                exp[(size_t)(t * nh + h) * hd + d] = a / sum;
            }
        }
    }
    check("ink_attn_launch", got, exp, 2e-3, 1e-2);
    free(dq, q); free(dr, q); free(dsk, q); free(dk, q); free(dv, q); free(db, q); free(dout, q);
}

static void test_kv_store_batch(queue & q) {
    // n_rows rows, distinct pos/slot per row, multi-slot ring.  Row r must land
    // in its own slot slice at cell pos[r]%cap and touch no other cell.
    const int nrows = 3, kv = 4, cap = 4, slots = 2;
    const int32_t pos[3] = {1, 4, 3};   // row1 pos%cap==0 (ring wrap), row2 cell 3
    const int32_t slot[3] = {0, 1, 0};
    const size_t stride = (size_t)cap * kv; // elements per slot
    std::vector<float> k((size_t)nrows * kv), v((size_t)nrows * kv);
    for (int i = 0; i < nrows * kv; i++) { k[(size_t)i] = rnd(i + 1); v[(size_t)i] = rnd(i + 9); }
    const size_t n = (size_t)slots * stride;
    std::vector<sycl::half> ks(n, sycl::half(0.f)), vs(n, sycl::half(0.f));
    // seed the ring with a marker so an accidental write shows up as a diff
    for (size_t i = 0; i < n; i++) { ks[i] = sycl::half(-7.f); vs[i] = sycl::half(-7.f); }
    auto dk = dev<float>(q, k.size()); auto dv = dev<float>(q, v.size());
    auto dks = dev<sycl::half>(q, n); auto dvs = dev<sycl::half>(q, n);
    auto dpos = dev<int32_t>(q, nrows); auto dslot = dev<int32_t>(q, nrows);
    up(q, dk, k); up(q, dv, v); up(q, dks, ks); up(q, dvs, vs);
    up(q, dpos, std::vector<int32_t>(pos, pos + nrows));
    up(q, dslot, std::vector<int32_t>(slot, slot + nrows));
    ink_kv_store_batch_launch(q, dk, dv, dks, dvs, cap, dpos, dslot, (int64_t)stride, nrows, kv);
    std::vector<sycl::half> gks(n), gvs(n);
    down(q, gks, dks); down(q, gvs, dvs);
    // expected: every cell marker except the (slot,cell) each row wrote.
    std::vector<float> got, exp;
    std::vector<int> owner(n, -1);
    for (int r = 0; r < nrows; r++) owner[(size_t)slot[r] * stride + (size_t)(pos[r] % cap) * kv] = r;
    for (size_t i = 0; i < n; i++) {
        got.push_back((float)gks[i]); exp.push_back(-7.f);
        got.push_back((float)gvs[i]); exp.push_back(-7.f);
    }
    // overwrite the written cells' expectations
    for (int r = 0; r < nrows; r++) {
        const size_t base = (size_t)slot[r] * stride + (size_t)(pos[r] % cap) * kv;
        for (int d = 0; d < kv; d++) {
            exp[2 * (base + d)] = (float)sycl::half(k[(size_t)r * kv + d]);
            exp[2 * (base + d) + 1] = (float)sycl::half(v[(size_t)r * kv + d]);
        }
    }
    check("ink_kv_store_batch_launch", got, exp, 1e-6);
    free(dk, q); free(dv, q); free(dks, q); free(dvs, q); free(dpos, q); free(dslot, q);
}

static void test_attn_batch(queue & q) {
    // Same math as test_attn, but two rows with different positions and slots in
    // one multi-slot ring; each row's output must match a single-sequence
    // reference over its own slot slice.
    const int nrows = 2, nh = 2, nkv = 1, hd = 128, nrel = 4, extent = 8, win = 8, cap = 16, kv = 128;
    const int slots = 2;
    const size_t stride = (size_t)cap * kv;
    const int32_t pos[2] = {3, 5};
    const int32_t slot[2] = {1, 0};
    std::vector<float> qb((size_t)nrows * nh * hd), rb((size_t)nrows * nh * nrel), sink((size_t)nrows * nh, 0.f);
    std::vector<sycl::half> ks((size_t)slots * stride), vs((size_t)slots * stride);
    std::vector<float> bias((size_t)extent * nrel);
    for (int i = 0; i < nrows * nh * hd; i++) qb[(size_t)i] = rnd(i + 1);
    for (int i = 0; i < nrows * nh * nrel; i++) rb[(size_t)i] = rnd(i + 2) * 0.1f;
    for (size_t i = 0; i < ks.size(); i++) { ks[i] = sycl::half(rnd((int)i + 3)); vs[i] = sycl::half(rnd((int)i + 4)); }
    for (int i = 0; i < extent * nrel; i++) bias[(size_t)i] = rnd(i + 5) * 0.2f;
    std::vector<float> got((size_t)nrows * nh * hd), exp((size_t)nrows * nh * hd);
    auto dq = dev<float>(q, qb.size()); auto dr = dev<float>(q, rb.size()); auto dsk = dev<float>(q, sink.size());
    auto dk = dev<sycl::half>(q, ks.size()); auto dv = dev<sycl::half>(q, vs.size());
    auto db = dev<float>(q, bias.size()); auto dout = dev<float>(q, got.size());
    auto dpos = dev<int32_t>(q, nrows); auto dslot = dev<int32_t>(q, nrows);
    up(q, dq, qb); up(q, dr, rb); up(q, dsk, sink); up(q, dk, ks); up(q, dv, vs); up(q, db, bias);
    up(q, dpos, std::vector<int32_t>(pos, pos + nrows));
    up(q, dslot, std::vector<int32_t>(slot, slot + nrows));
    ink_attn_batch_launch(q, dq, dk, dv, dr, db, dsk, dout, nrows, dpos, dslot, (int64_t)stride, nh, nkv, hd, nrel,
                          extent, win, 0, cap);
    down(q, got, dout);
    for (int t = 0; t < nrows; t++) {
        const sycl::half * rks = ks.data() + (size_t)slot[t] * stride;
        const sycl::half * rvs = vs.data() + (size_t)slot[t] * stride;
        for (int h = 0; h < nh; h++) {
            const int p0 = pos[t];
            std::vector<float> sc;
            for (int p = 0; p <= p0; p++) {
                float dot = 0;
                for (int d = 0; d < hd; d++) dot += qb[(size_t)(t * nh + h) * hd + d] * (float)rks[(size_t)p * kv + d];
                float b = 0;
                const int dist = p0 - p;
                if (dist < extent) {
                    for (int r = 0; r < nrel; r++) b += bias[(size_t)dist * nrel + r] * rb[(size_t)(t * nh + h) * nrel + r];
                }
                sc.push_back(dot / std::sqrt((float)hd) + b - sink[(size_t)t * nh + h]);
            }
            const float mx = std::max(0.f, *std::max_element(sc.begin(), sc.end()));
            float sum = std::exp(-mx);
            for (float s : sc) sum += std::exp(s - mx);
            for (int d = 0; d < hd; d++) {
                float a = 0;
                for (int p = 0; p <= p0; p++) a += std::exp(sc[(size_t)p] - mx) * (float)rvs[(size_t)p * kv + d];
                exp[(size_t)(t * nh + h) * hd + d] = a / sum;
            }
        }
    }
    check("ink_attn_batch_launch", got, exp, 2e-3, 1e-2);
    free(dq, q); free(dr, q); free(dsk, q); free(dk, q); free(dv, q); free(db, q); free(dout, q);
    free(dpos, q); free(dslot, q);
}

static void test_mix(queue & q) {
    const int E = 8, nblk = 2, nq = 2, ntok = 1;
    std::vector<float> blocks((size_t)nblk * E), cur((size_t)E), query((size_t)nq * E);
    for (int i = 0; i < nblk * E; i++) blocks[(size_t)i] = rnd(i + 1);
    for (int i = 0; i < E; i++) cur[(size_t)i] = rnd(i + 20);
    for (int i = 0; i < nq * E; i++) query[(size_t)i] = rnd(i + 30);
    std::vector<float> got((size_t)nq * E), exp((size_t)nq * E);
    std::vector<std::vector<float>> st;
    auto norm = [&](const float * v) {
        std::vector<float> o((size_t)E);
        float ss = 0;
        for (int d = 0; d < E; d++) ss += v[d] * v[d];
        const float f = 1.f / std::sqrt(ss / E + 1e-6f);
        for (int d = 0; d < E; d++) o[(size_t)d] = v[d] * f;
        return o;
    };
    st.push_back(norm(blocks.data() + E));
    st.push_back(norm(blocks.data()));
    st.push_back(norm(cur.data()));
    for (int qi = 0; qi < nq; qi++) {
        std::vector<float> sc;
        for (auto & v : st) {
            float dot = 0;
            for (int d = 0; d < E; d++) dot += v[(size_t)d] * query[(size_t)qi * E + d];
            sc.push_back(dot / std::sqrt((float)E));
        }
        const float mx = *std::max_element(sc.begin(), sc.end());
        float sum = 0;
        for (float & s : sc) { s = std::exp(s - mx); sum += s; }
        for (int d = 0; d < E; d++) {
            float a = 0;
            for (int s = 0; s < 3; s++) a += sc[(size_t)s] / sum * st[(size_t)s][(size_t)d];
            exp[(size_t)qi * ntok * E + d] = a;
        }
    }
    auto db = dev<float>(q, blocks.size()); auto dc = dev<float>(q, cur.size());
    auto dq = dev<float>(q, query.size()); auto dout = dev<float>(q, got.size());
    up(q, db, blocks); up(q, dc, cur); up(q, dq, query);
    ink_mix_launch(q, db, nblk, dc, dq, dout, ntok, E, nq);
    down(q, got, dout);
    check("ink_mix_launch", got, exp, 1e-5, 1e-3);
    {
        std::vector<float> row((size_t)E);
        auto drow = dev<float>(q, row.size());
        const int lt = ntok - 1;
        ink_mix_row_launch(q, db, nblk, dc, dq, drow, lt, E, ntok);
        down(q, row, drow);
        std::vector<float> ex((size_t)E);
        for (int d = 0; d < E; d++) ex[(size_t)d] = exp[(size_t)lt * E + d];
        check("ink_mix_row_launch", row, ex, 1e-5, 1e-3);
        free(drow, q);
    }
    free(db, q); free(dc, q); free(dq, q); free(dout, q);
}

static void test_small(queue & q) {
    const int E = 8, R = 2;
    std::vector<float> cur(E), msg(E), dwn((size_t)R * 2 * E), gain((size_t)E * R), forget((size_t)E * R);
    for (int i = 0; i < E; i++) { cur[(size_t)i] = rnd(i + 1); msg[(size_t)i] = rnd(i + 2); }
    for (size_t i = 0; i < dwn.size(); i++) dwn[i] = rnd((int)i + 3) * 0.1f;
    for (size_t i = 0; i < gain.size(); i++) gain[i] = rnd((int)i + 4) * 0.1f;
    for (size_t i = 0; i < forget.size(); i++) forget[i] = rnd((int)i + 5) * 0.1f;
    std::vector<float> got(E), expe(E);
    auto dc = dev<float>(q, E); auto dm = dev<float>(q, E); auto dd = dev<float>(q, dwn.size());
    auto dg = dev<float>(q, gain.size()); auto df = dev<float>(q, forget.size()); auto dout = dev<float>(q, E);
    up(q, dc, cur); up(q, dm, msg); up(q, dd, dwn); up(q, dg, gain); up(q, df, forget);
    // concat norm
    auto dgate = dev<float>(q, 2 * E);
    ink_concat_norm_launch(q, dc, dm, dgate, 1, E);
    std::vector<float> gate(2 * E), gate_exp(2 * E);
    down(q, gate, dgate);
    float ss = 0;
    for (int i = 0; i < E; i++) ss += cur[(size_t)i] * cur[(size_t)i] + msg[(size_t)i] * msg[(size_t)i];
    const float f = 1.f / std::sqrt(ss / (2 * E) + 1e-6f);
    for (int i = 0; i < E; i++) { gate_exp[(size_t)i] = cur[(size_t)i] * f; gate_exp[(size_t)E + i] = msg[(size_t)i] * f; }
    check("ink_concat_norm_launch", gate, gate_exp, 1e-5);
    // f32 gemv for g and the two 64-wide projections
    auto dgv = dev<float>(q, R); auto dgn = dev<float>(q, E); auto dfg = dev<float>(q, E);
    ink_f32_gemv_launch(q, dd, dgate, dgv, 2 * E, R, 1, 2 * E, R);
    ink_f32_gemv_launch(q, dg, dgv, dgn, R, E, 1, R, E);
    ink_f32_gemv_launch(q, df, dgv, dfg, R, E, 1, R, E);
    ink_control_apply_launch(q, dc, dm, dgn, dfg, dout, 1, E);
    down(q, got, dout);
    std::vector<float> g(R), gn(E), fn(E);
    for (int r = 0; r < R; r++) { float a = 0; for (int k = 0; k < 2 * E; k++) a += dwn[(size_t)r * 2 * E + k] * gate_exp[(size_t)k]; g[(size_t)r] = a; }
    for (int d = 0; d < E; d++) {
        float a = 0, b = 0;
        for (int r = 0; r < R; r++) { a += gain[(size_t)d * R + r] * g[(size_t)r]; b += forget[(size_t)d * R + r] * g[(size_t)r]; }
        gn[(size_t)d] = std::tanh(a); fn[(size_t)d] = std::tanh(b);
        expe[(size_t)d] = cur[(size_t)d] * (1 - fn[(size_t)d]) + gn[(size_t)d] * msg[(size_t)d];
    }
    check("ink_f32_gemv/control_apply", got, expe, 1e-5, 1e-3);
    // elementwise + reduce
    std::vector<float> a = {1, 2, 3, 4}, b = {4, 3, 2, 1}, out(4), exp2 = {5, 5, 5, 5};
    auto da = dev<float>(q, 4); auto db = dev<float>(q, 4); auto do_ = dev<float>(q, 4);
    up(q, da, a); up(q, db, b);
    ink_ew_launch(q, 1, da, db, do_, 4, 0);
    down(q, out, do_);
    check("ink_ew_launch", out, exp2, 1e-6);
    std::vector<float> dn = {1, 2, 3, 4, 10, 20, 30, 40}, racc(4), rexp = {11, 22, 33, 44};
    auto ddn = dev<float>(q, dn.size()); auto dra = dev<float>(q, 4);
    up(q, ddn, dn);
    ink_reduce_topk_launch(q, ddn, dra, 2, 4);
    down(q, racc, dra);
    check("ink_reduce_topk_launch", racc, rexp, 1e-6);
    {
        const int topk2 = 2, np = 4;
        std::vector<int32_t> pair = {1, 3, 0, 2};
        std::vector<float> wts = {10.f, 11.f, 12.f, 13.f};
        auto dp = dev<int32_t>(q, np); auto dw = dev<float>(q, np);
        auto dt = dev<int32_t>(q, np); auto dw2 = dev<float>(q, np); auto di = dev<int32_t>(q, np);
        up(q, dp, pair); up(q, dw, wts);
        ink_csr_prep_launch(q, dp, dw, dt, dw2, di, topk2, np);
        std::vector<int32_t> gt(np), gi(np); std::vector<float> gw(np);
        down(q, gt, dt); down(q, gw, dw2); down(q, gi, di);
        std::vector<int32_t> et = {0, 1, 0, 1}; std::vector<float> ew = {11.f, 13.f, 10.f, 12.f};
        std::vector<int32_t> ei = {0, 1, 2, 3};
        check("ink_csr_prep tok", {gt[0] == et[0] && gt[1] == et[1] && gt[2] == et[2] && gt[3] == et[3] ? 1.f : 0.f},
              {1.f}, 0);
        check("ink_csr_prep w", gw, ew, 0, 1e-6);
        check("ink_csr_prep id", {gi[0] == ei[0] && gi[1] == ei[1] && gi[2] == ei[2] && gi[3] == ei[3] ? 1.f : 0.f},
              {1.f}, 0);
        free(dp, q); free(dw, q); free(dt, q); free(dw2, q); free(di, q);
    }
    {
        const int T = 2, E2 = 4;
        std::vector<float> x = {1, 2, 3, 4, 5, 6, 7, 8};
        std::vector<float> img = {9, 8, 7, 6, 5, 4, 3, 2};
        std::vector<int32_t> rows = {1, -1};
        auto dx = dev<float>(q, x.size());
        auto di = dev<float>(q, img.size());
        auto dr = dev<int32_t>(q, rows.size());
        up(q, dx, x); up(q, di, img); up(q, dr, rows);
        ink_img_scatter_launch(q, dx, di, dr, T, E2);
        down(q, x, dx);
        std::vector<float> ex = {5, 4, 3, 2, 5, 6, 7, 8};
        check("ink_img_scatter_launch", x, ex, 0, 1e-6);
        free(dx, q); free(di, q); free(dr, q);
    }
    {
        const int ne = 2, np = 3, E2 = 2;
        std::vector<int32_t> off = {0, 2, 3}, pair = {1, 2, 0};
        std::vector<float> gsc = {2.f, 3.f}, dsc = {0.5f, 0.25f}, wts = {10.f, 20.f, 30.f};
        auto dof = dev<int32_t>(q, off.size()); auto dp = dev<int32_t>(q, pair.size());
        auto dgs = dev<float>(q, gsc.size()); auto dds = dev<float>(q, dsc.size()); auto dwt = dev<float>(q, wts.size());
        auto dgp = dev<float>(q, np); auto ddp = dev<float>(q, np);
        up(q, dof, off); up(q, dp, pair); up(q, dgs, gsc); up(q, dds, dsc); up(q, dwt, wts);
        ink_csr_pair_scales_launch(q, dof, dp, dgs, dds, dwt, dgp, ddp, ne, np);
        std::vector<float> gp(np), dpp(np); down(q, gp, dgp); down(q, dpp, ddp);
        std::vector<float> egp = {3.f, 2.f, 2.f}, edp = {2.5f, 10.f, 15.f};
        check("ink_csr_pair_scales g", gp, egp, 1e-6);
        check("ink_csr_pair_scales d", dpp, edp, 1e-6);
        {
            std::vector<int32_t> ids2 = {1, 0, 1};
            auto d_ids = dev<int32_t>(q, 3); auto d_g = dev<float>(q, 3), d_d = dev<float>(q, 3);
            up(q, d_ids, ids2);
            ink_pair_scales_launch(q, d_ids, dgs, dds, dwt, dgp, ddp, 3);
            down(q, gp, dgp); down(q, dpp, ddp);
            std::vector<float> e2g = {3.f, 2.f, 3.f}, e2d = {2.5f, 10.f, 7.5f};
            check("ink_pair_scales g", gp, e2g, 1e-6);
            check("ink_pair_scales d", dpp, e2d, 1e-6);
            free(d_ids, q); free(d_g, q); free(d_d, q);
        }

        std::vector<float> dn = {1, 2, 30, 40, 5, 6}, dpa = {2.5f, 10.f, 15.f}, acc(2), ea = {377.5f, 495.f};
        auto ddn = dev<float>(q, dn.size()); auto ddp2 = dev<float>(q, np); auto dacc = dev<float>(q, 2);
        up(q, ddn, dn); up(q, ddp2, dpa);
        ink_reduce_pair_launch(q, ddn, ddp2, 3, 1, 2, dacc);
        down(q, acc, dacc);
        check("ink_reduce_pair_launch", acc, ea, 1e-6);
        free(dof, q); free(dp, q); free(dgs, q); free(dds, q); free(dwt, q); free(dgp, q); free(ddp, q);
        free(ddn, q); free(ddp2, q); free(dacc, q);
    }
    {
        const int T = 2, E2 = 4, R2 = 2, nc = 1, c0 = 0;
        std::vector<float> cur(T * E2), msg(4 * T * E2), dwn((size_t)2 * E2 * R2, 0.f), gn((size_t)E2 * R2, 0.f),
            fg((size_t)E2 * R2, 0.f);
        for (int i = 0; i < T * E2; i++) { cur[(size_t)i] = rnd(i + 1); }
        for (int i = 0; i < 4 * T * E2; i++) msg[(size_t)i] = rnd(i + 50);
        for (size_t i = 0; i < dwn.size(); i++) dwn[i] = rnd((int)i + 200) * 0.1f;
        for (size_t i = 0; i < gn.size(); i++) { gn[i] = rnd((int)i + 300) * 0.1f; fg[i] = rnd((int)i + 400) * 0.1f; }
        auto dc = dev<float>(q, cur.size()); auto dm = dev<float>(q, msg.size()); auto dd = dev<float>(q, dwn.size());
        auto dgn = dev<float>(q, gn.size()); auto dfg = dev<float>(q, fg.size());
        auto dgate = dev<float>(q, (size_t)nc * T * 2 * E2), dg = dev<float>(q, (size_t)nc * T * R2);
        auto dout = dev<float>(q, (size_t)nc * T * E2);
        up(q, dc, cur); up(q, dm, msg); up(q, dd, dwn); up(q, dgn, gn); up(q, dfg, fg);
        ink_ctrl_batch_gate_launch(q, dc, dc, dc, dc, dm, dgate, T, E2, c0, nc);
        ink_ctrl_batch_down_launch(q, dgate, dd, dd, dd, dd, dg, T, E2, R2, c0, nc);
        ink_ctrl_batch_apply_launch(q, dc, dc, dc, dc, dm, dg, dgn, dgn, dgn, dgn, dfg, dfg, dfg, dfg, dout, T, E2, R2, c0, nc);
        std::vector<float> gate((size_t)nc * T * 2 * E2), gv((size_t)nc * T * R2), out((size_t)nc * T * E2);
        down(q, gate, dgate); down(q, gv, dg); down(q, out, dout);
        std::vector<float> eg((size_t)nc * T * 2 * E2), egv((size_t)nc * T * R2), eo((size_t)nc * T * E2);
        for (int t = 0; t < T; t++) {
            float ss = 0;
            for (int d = 0; d < E2; d++) ss += cur[(size_t)t * E2 + d] * cur[(size_t)t * E2 + d] + msg[(size_t)t * E2 + d] * msg[(size_t)t * E2 + d];
            const float f = 1.f / std::sqrt(ss / (2 * E2) + 1e-6f);
            for (int d = 0; d < E2; d++) { eg[(size_t)t * 2 * E2 + d] = cur[(size_t)t * E2 + d] * f; eg[(size_t)t * 2 * E2 + E2 + d] = msg[(size_t)t * E2 + d] * f; }
            for (int r = 0; r < R2; r++) {
                float a = 0;
                for (int k = 0; k < 2 * E2; k++) a += dwn[(size_t)r * 2 * E2 + k] * eg[(size_t)t * 2 * E2 + k];
                egv[(size_t)t * R2 + r] = a;
            }
            for (int d = 0; d < E2; d++) {
                float a = 0, b = 0;
                for (int r = 0; r < R2; r++) { a += gn[(size_t)d * R2 + r] * egv[(size_t)t * R2 + r]; b += fg[(size_t)d * R2 + r] * egv[(size_t)t * R2 + r]; }
                eo[(size_t)t * E2 + d] = cur[(size_t)t * E2 + d] * (1 - std::tanh(b)) + std::tanh(a) * msg[(size_t)t * E2 + d];
            }
        }
        check("ink_ctrl_batch_gate", gate, eg, 1e-5);
        check("ink_ctrl_batch_down", gv, egv, 1e-5, 1e-3);
        check("ink_ctrl_batch_apply", out, eo, 1e-5, 1e-3);
        {
            std::vector<float> fout((size_t)nc * T * E2);
            auto dfout = dev<float>(q, fout.size());
            ink_ctrl_fused_launch(q, dc, dc, dc, dc, dm, dd, dd, dd, dd, dgn, dgn, dgn, dgn, dfg, dfg, dfg, dfg,
                                  dfout, T, E2, R2, c0, nc);
            down(q, fout, dfout);
            check("ink_ctrl_fused_launch", fout, eo, 1e-5, 1e-3);
            free(dfout, q);
        }
        free(dc, q); free(dm, q); free(dd, q); free(dgn, q); free(dfg, q); free(dgate, q); free(dg, q); free(dout, q);
    }
    free(dc, q); free(dm, q); free(dd, q); free(dg, q); free(df, q); free(dout, q); free(dgate, q);
    free(dgv, q); free(dgn, q); free(dfg, q); free(da, q); free(db, q); free(do_, q); free(ddn, q); free(dra, q);
}

int main() {
    try {
        queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
        std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        std::fflush(stdout);
        test_nvfp4_moe(q);
        test_q8_0(q);
        test_router(q);
        test_situ(q);
        test_conv(q);
        test_clip(q);
        test_kv_store(q);
        test_attn(q);
        test_kv_store_batch(q);
        test_attn_batch(q);
        test_mix(q);
        test_small(q);
    } catch (const sycl::exception & e) {
        std::printf("SYCL exception: %s\n", e.what());
        return 1;
    }
    if (g_fail) {
        std::printf("test_inkling2_units: FAILURES: %d\n", g_fail);
        return 1;
    }
    std::printf("test_inkling2_units: all units OK\n");
    return 0;
}
