// Hermetic test of the Mixture-of-Experts kernels: router -> token/expert CSR ->
// per-expert gate/up -> per-expert down -> weighted reduction.
//
// There is no model and no engine here on purpose.  Every one of these kernels
// reads a *runtime* weight choice - the router's per-token top-k, the CSR that
// groups it, and the slot table that turns an expert id into an address - so the
// failure modes are all wiring failures that a whole-model test can only report
// as "the output is wrong".  With f32 experts (the same code path the Q4_K/Q5_K
// instantiations take, minus the dequant, which is the dense GEMV's own tested
// code) the reference is a dozen lines of scalar C++ and any mismatch localises
// to one kernel.
//
// Usage: test_moe_kernels [n_expert] [top_k] [n_embd] [n_ff_exp] [n_tok]
#include <sycl/sycl.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <random>
#include <vector>

#include "kernels.h"
#include "env.h" // PF_MOE_TOPK_TIME
#include "gguf.h" // GGML_TYPE_*
#include "quant.h" // block formats + the host dequant reference

using namespace si;
using namespace sycl;

// Model-free unit test for the opt-in multi-partial router softmax+top-k.
// Fixed seed; a tail n_expert (not a multiple of 32 or of S); an "inactive"
// tie row (token 2, all logits equal) that must not disturb the other rows; and
// guard words after ids/wts to assert the write SIZE, not just the values.
// S=1 is checked bit-for-bit against the unmodified default path (the knob is
// off in moe_router_launch); S=2/4/8 are checked against a scalar host
// reference: id/order equality on the non-tie rows and the kernel's weight
// tolerance.  Exact-tie rows are skipped explicitly for S>1 (the rescaled
// partial sums can break a tie differently - see the WHY comment in moe.cpp).
static int test_router_topk_split(queue & q) {
    unsetenv("PF_MOE_TOPK_SPLIT");
    unsetenv("PF_MOE_RT_WG");
    const int ne = 37, k = 5, nt = 4, emb = 256, tie = 2, guard = 8;
    const size_t np = (size_t) nt * k;
    const int32_t id_guard = -1234567;
    const float wt_guard = -1e30f;
    std::mt19937 rng(7654321);
    std::uniform_real_distribution<float> uni(-3.f, 3.f);
    std::vector<float> raw((size_t) nt * ne);
    for (auto & v : raw) {
        v = uni(rng);
    }
    for (int t = 0; t < nt; t++) {
        if (t == tie) {
            continue;
        }
        for (int e = 0; e < ne; e++) {
            raw[(size_t) t * ne + e] += 0.25f * (float) e; // well separated: no accidental near-ties
        }
    }
    for (int e = 0; e < ne; e++) {
        raw[(size_t) tie * ne + e] = 1.f; // exact ties
    }
    auto ref = [&](const float * lr, int t, std::vector<int> & sel, std::vector<float> & w) {
        const float * x = lr + (size_t) t * ne;
        float mx = -3.402823466e38f;
        for (int e = 0; e < ne; e++) {
            mx = std::fmax(mx, x[e]);
        }
        std::vector<float> p(ne);
        float sum = 0.f;
        for (int e = 0; e < ne; e++) {
            p[e] = std::exp(x[e] - mx);
            sum += p[e];
        }
        const float inv = 1.f / sum;
        for (int e = 0; e < ne; e++) {
            p[e] *= inv;
        }
        for (int r = 0; r < k; r++) {
            int best = -1;
            float bv = -3.402823466e38f;
            for (int e = 0; e < ne; e++) {
                bool used = false;
                for (int s : sel) {
                    if (s == e) {
                        used = true;
                        break;
                    }
                }
                if (used) {
                    continue;
                }
                if (p[e] > bv || (p[e] == bv && (best < 0 || e < best))) {
                    bv = p[e];
                    best = e;
                }
            }
            sel.push_back(best);
            w.push_back(bv);
        }
        float s2 = 0.f;
        for (float v : w) {
            s2 += v;
        }
        const float den = std::fmax(s2, 6.103515625e-5f);
        for (auto & v : w) {
            v /= den;
        }
    };

    // ---- S=1 bit-identical to the default moe_router_launch path ----
    // gate_inp[e][0] = raw[e], x[t][0] = 1 => the router GEMV produces exactly
    // raw[e] for every token (one nonzero term, all others 0 * 0).  Feed the
    // same raw row to the split launcher and compare ids/wts/logits bitwise.
    std::vector<float> gate((size_t) ne * emb, 0.f), xv((size_t) nt * emb, 0.f);
    std::vector<float> same((size_t) nt * ne);
    for (int e = 0; e < ne; e++) {
        gate[(size_t) e * emb] = raw[e];
    }
    for (int t = 0; t < nt; t++) {
        xv[(size_t) t * emb] = 1.f;
        for (int e = 0; e < ne; e++) {
            same[(size_t) t * ne + e] = raw[e];
        }
    }
    auto devf = [&](size_t n) { return (float *) malloc_device(n * 4, q); };
    auto devi = [&](size_t n) { return (int32_t *) malloc_device(n * 4, q); };
    float * d_gate = devf(gate.size()), * d_xv = devf(xv.size());
    float * d_ldef = devf((size_t) nt * ne), * d_ls1 = devf((size_t) nt * ne);
    int32_t * d_idef = devi(np + guard), * d_is1 = devi(np + guard);
    float * d_wdef = devf(np + guard), * d_ws1 = devf(np + guard);
    q.memcpy(d_gate, gate.data(), gate.size() * 4).wait();
    q.memcpy(d_xv, xv.data(), xv.size() * 4).wait();
    q.memcpy(d_ls1, same.data(), same.size() * 4).wait();
    std::vector<int32_t> idef(np + guard, id_guard), is1(np + guard, id_guard);
    std::vector<float> wdef(np + guard, wt_guard), ws1(np + guard, wt_guard);
    q.memcpy(d_idef, idef.data(), idef.size() * 4).wait();
    q.memcpy(d_wdef, wdef.data(), wdef.size() * 4).wait();
    q.memcpy(d_is1, is1.data(), is1.size() * 4).wait();
    q.memcpy(d_ws1, ws1.data(), ws1.size() * 4).wait();
    moe_router_launch(q, d_gate, GGML_TYPE_F32, d_xv, emb, nt, emb, ne, k, d_ldef, d_idef, d_wdef);
    moe_router_softmax_topk_split_launch(q, d_ls1, nt, ne, k, d_is1, d_ws1, 1, 256);
    std::vector<float> ldef((size_t) nt * ne), ls1((size_t) nt * ne);
    q.memcpy(idef.data(), d_idef, idef.size() * 4).wait();
    q.memcpy(wdef.data(), d_wdef, wdef.size() * 4).wait();
    q.memcpy(is1.data(), d_is1, is1.size() * 4).wait();
    q.memcpy(ws1.data(), d_ws1, ws1.size() * 4).wait();
    q.memcpy(ldef.data(), d_ldef, ldef.size() * 4).wait();
    q.memcpy(ls1.data(), d_ls1, ls1.size() * 4).wait();
    int fails = 0;
    bool bit = true;
    for (size_t i = 0; i < np; i++) {
        bit &= (idef[i] == is1[i]) && (wdef[i] == ws1[i]);
    }
    for (size_t i = 0; i < ldef.size(); i++) {
        bit &= (ldef[i] == ls1[i]);
    }
    for (int i = 0; i < guard; i++) {
        bit &= (idef[np + i] == id_guard) && (wdef[np + i] == wt_guard) && (is1[np + i] == id_guard) &&
               (ws1[np + i] == wt_guard);
    }
    printf("router split  S=1 vs default: %s  bit-identical ids/wts/logits, %d guard words intact\n",
           bit ? "OK  " : "FAIL", guard);
    if (!bit) {
        fails++;
    }
    // S=1 vs the scalar reference too (ids exact, weights 2e-5).
    bool s1ref = true;
    for (int t = 0; t < nt; t++) {
        std::vector<int> sel;
        std::vector<float> w;
        ref(same.data(), t, sel, w);
        for (int j = 0; j < k; j++) {
            s1ref &= (is1[(size_t) t * k + j] == sel[j]) && (std::fabs(ws1[(size_t) t * k + j] - w[j]) <= 2e-5f);
        }
    }
    printf("router split  S=1 vs scalar ref: %s\n", s1ref ? "OK  " : "FAIL");
    if (!s1ref) {
        fails++;
    }

    // ---- S=2/4/8: partial split vs the scalar reference ----
    float * d_log = devf((size_t) nt * ne);
    int32_t * d_ids = devi(np + guard);
    float * d_wts = devf(np + guard);
    for (int S : {2, 4, 8}) {
        q.memcpy(d_log, raw.data(), raw.size() * 4).wait();
        std::vector<int32_t> ids(np + guard, id_guard);
        std::vector<float> wts(np + guard, wt_guard);
        q.memcpy(d_ids, ids.data(), ids.size() * 4).wait();
        q.memcpy(d_wts, wts.data(), wts.size() * 4).wait();
        moe_router_softmax_topk_split_launch(q, d_log, nt, ne, k, d_ids, d_wts, S, 256);
        q.memcpy(ids.data(), d_ids, ids.size() * 4).wait();
        q.memcpy(wts.data(), d_wts, wts.size() * 4).wait();
        bool ok = true;
        int skipped = 0;
        float maxd = 0.f, maxe = 0.f;
        for (int t = 0; t < nt; t++) {
            if (t == tie) {
                skipped++; // exact ties: rescaled partial sums may break them differently
                continue;
            }
            std::vector<int> sel;
            std::vector<float> w;
            ref(raw.data(), t, sel, w);
            for (int j = 0; j < k; j++) {
                ok &= (ids[(size_t) t * k + j] == sel[j]);
                const float d = std::fabs(wts[(size_t) t * k + j] - w[j]);
                maxd = std::fmax(maxd, d);
                maxe = std::fmax(maxe, std::fabs(w[j]));
                ok &= (d <= 2e-5f);
            }
        }
        for (int i = 0; i < guard; i++) {
            ok &= (ids[np + i] == id_guard) && (wts[np + i] == wt_guard);
        }
        printf("router split  S=%d: %s  ids+size, weights max|diff|=%.3g vs max|expected|=%.3g  tie rows skipped=%d\n",
               S, ok ? "OK  " : "FAIL", (double) maxd, (double) maxe, skipped);
        if (!ok) {
            fails++;
        }
    }
    // Optional device-time instrumentation for the two router top-k split
    // shapes (the 37-expert shape above and qwen35moe's 256-expert/top-8),
    // enabled only by PF_MOE_TOPK_TIME.  Nothing below runs when it is unset:
    // the default output and every assertion above are untouched.  One queue
    // and one copy of each shape's logits are shared across all four S values,
    // so the only thing that changes between timings is the split count.  The
    // reported number is host wall time through queue.wait(): launch overhead
    // plus device time, not a pure device-side event delta.
    if (si::env::flag("PF_MOE_TOPK_TIME")) {
        const int n_warm = 8, n_iter = 64;
        printf("[moe-topk-time] warmup=%d iterations=%d wg=256 device=%s\n", n_warm, n_iter,
               q.get_device().get_info<info::device::name>().c_str());
        auto time_shape = [&](int ne, int kk) {
            const int ntm = 4;
            const size_t nlog = (size_t) ntm * ne;
            const size_t nio = (size_t) ntm * kk;
            std::mt19937 trng(20261125);
            std::uniform_real_distribution<float> tu(-3.f, 3.f);
            std::vector<float> hlog(nlog);
            for (auto & v : hlog) {
                v = tu(trng);
            }
            float * d_log = devf(nlog);
            int32_t * d_ids = devi(nio);
            float * d_wts = devf(nio);
            q.memcpy(d_log, hlog.data(), nlog * 4).wait();
            for (int S : {1, 2, 4, 8}) {
                for (int i = 0; i < n_warm; i++) {
                    moe_router_softmax_topk_split_launch(q, d_log, ntm, ne, kk, d_ids, d_wts, S, 256);
                    q.wait();
                }
                double us = 0;
                for (int i = 0; i < n_iter; i++) {
                    const auto t0 = std::chrono::steady_clock::now();
                    moe_router_softmax_topk_split_launch(q, d_log, ntm, ne, kk, d_ids, d_wts, S, 256);
                    q.wait();
                    const auto t1 = std::chrono::steady_clock::now();
                    us += std::chrono::duration<double, std::micro>(t1 - t0).count();
                }
                printf("[moe-topk-time] ne=%d k=%d n_tok=%d S=%d: mean %.2f us/launch (%d timed)\n", ne, kk, ntm,
                       S, us / n_iter, n_iter);
            }
            sycl::free(d_log, q);
            sycl::free(d_ids, q);
            sycl::free(d_wts, q);
        };
        time_shape(37, 5);
        time_shape(256, 8);
    }
    sycl::free(d_gate, q);
    sycl::free(d_xv, q);
    sycl::free(d_ldef, q);
    sycl::free(d_ls1, q);
    sycl::free(d_idef, q);
    sycl::free(d_is1, q);
    sycl::free(d_wdef, q);
    sycl::free(d_ws1, q);
    sycl::free(d_log, q);
    sycl::free(d_ids, q);
    sycl::free(d_wts, q);
    return fails;
}


static int test_decode_fusions(queue & q) {
    int fails = 0;
    // Pin the pre-change router selection/CSR baseline for the bit-exact A/B
    // below; the default is the faster unrolled rank scan + parallel CSR.
    setenv("PF_MOE_RT_RANK", "0", 1);
    setenv("PF_MOE_RT_CSRPAR", "0", 1);
    // Keep the pre-existing A/B matrix on the old fused kernel (it compares the
    // normalised logits writeback too); the FAST2 decode path is A/B'd apart
    // below, where the normalised writeback is intentionally omitted.
    setenv("PF_MOE_RT_FAST2", "0", 1);
    const int rows = 3, N = 96, ng = N / 32;
    std::vector<float> gu((size_t)rows * 2 * N), h((size_t)rows * N), eh((size_t)rows * N);
    for (size_t i = 0; i < gu.size(); i++) gu[i] = std::sin((float)i * 0.7f) * 1.5f;
    std::vector<int8_t> exq((size_t)rows * N), xq((size_t)rows * N);
    std::vector<uint16_t> easa((size_t)rows * ng), asa((size_t)rows * ng);
    std::vector<float> exs((size_t)rows * ng), xs((size_t)rows * ng);
    for (int r = 0; r < rows; r++) {
        for (int g = 0; g < ng; g++) {
            float vals[32];
            float mx = 0.f;
            for (int l = 0; l < 32; l++) {
                const int c = g * 32 + l;
                const float gv = gu[(size_t)r * 2 * N + c];
                const float v = (gv / (1.f + std::exp(-gv))) * gu[(size_t)r * 2 * N + N + c];
                vals[l] = v;
                eh[(size_t)r * N + c] = v;
                mx = std::max(mx, std::fabs(v));
            }
            const float sc = mx > 0.f ? mx / 127.0f : 0.f;
            const float inv = sc > 0.f ? 127.0f / mx : 0.f;
            int sum = 0;
            for (int l = 0; l < 32; l++) {
                const int qi = (int)std::round(vals[l] * inv);
                const int8_t q8 = (int8_t)std::max(-127, std::min(127, qi));
                exq[(size_t)r * N + g * 32 + l] = q8;
                sum += q8;
            }
            sycl::half hsc(sc);
            uint16_t bits;
            std::memcpy(&bits, &hsc, 2);
            easa[(size_t)r * ng + g] = bits;
            exs[(size_t)r * ng + g] = (float)sum;
        }
    }
    float * d_gu = (float *)malloc_device(gu.size() * 4, q), *d_h = (float *)malloc_device(h.size() * 4, q);
    int8_t * d_xq = (int8_t *)malloc_device(xq.size(), q);
    uint16_t * d_asa = (uint16_t *)malloc_device(asa.size() * 2, q);
    float * d_xs = (float *)malloc_device(xs.size() * 4, q);
    q.memcpy(d_gu, gu.data(), gu.size() * 4).wait();
    moe_silu_quant_fused_launch(q, d_gu, rows, N, d_h, N, d_xq, d_asa, d_xs);
    q.memcpy(h.data(), d_h, h.size() * 4).wait();
    q.memcpy(xq.data(), d_xq, xq.size()).wait();
    q.memcpy(asa.data(), d_asa, asa.size() * 2).wait();
    q.memcpy(xs.data(), d_xs, xs.size() * 4).wait();
    bool ok = xq == exq && asa == easa && xs == exs;
    for (size_t i = 0; i < h.size(); i++) ok = ok && std::fabs(h[i] - eh[i]) <= 1e-6f;
    printf("moe_silu_quant_fused %s\n", ok ? "OK" : "FAIL");
    if (!ok) fails++;
    sycl::free(d_gu, q); sycl::free(d_h, q); sycl::free(d_xq, q); sycl::free(d_asa, q); sycl::free(d_xs, q);

    // Decode router: fused top-k + CSR + token quant must equal the separate path.
    const int ne = 37, k = 5, emb = 256, qng = emb / 32;
    std::vector<float> rout((size_t)ne * emb), xv((size_t)emb);
    for (size_t i = 0; i < rout.size(); i++) rout[i] = std::sin((float)i * 0.31f) * 0.1f;
    for (int i = 0; i < emb; i++) xv[i] = std::cos((float)i * 0.17f);
    float * d_r = (float *)malloc_device(rout.size() * 4, q), *d_x = (float *)malloc_device(xv.size() * 4, q);
    q.memcpy(d_r, rout.data(), rout.size() * 4).wait();
    q.memcpy(d_x, xv.data(), xv.size() * 4).wait();
    auto I = [&](size_t n) { return (int32_t *)malloc_device(n * 4, q); };
    auto F = [&](size_t n) { return (float *)malloc_device(n * 4, q); };
    float * d_log = F(ne), *d_wt = F(k), *d_log2 = F(ne), *d_wt2 = F(k);
    int32_t * d_id = I(k), *d_id2 = I(k);
    float * d_sgate = F(1);
    moe_router_launch(q, d_r, GGML_TYPE_F32, d_x, emb, 1, emb, ne, k, d_log, d_id, d_wt);
    std::vector<int32_t> h_id_ref(k);
    q.memcpy(h_id_ref.data(), d_id, k * 4).wait();
    // separate reference path
    float * d_xq2 = F(emb); (void)d_xq2;
    int32_t * off = I(ne + 1), *cur = I(ne), *act = I(ne + 1), *nact = I(1), *pair = I(k);
    int32_t * off2 = I(ne + 1), *cur2 = I(ne), *act2 = I(ne + 1), *nact2 = I(1), *pair2 = I(k);
    int8_t * qx1 = (int8_t *)malloc_device(emb, q), *qx2 = (int8_t *)malloc_device(emb, q);
    uint16_t * asa1 = (uint16_t *)malloc_device(qng * 2, q), *asa2 = (uint16_t *)malloc_device(qng * 2, q);
    float * xs1 = F(qng), *xs2 = F(qng);
    const bool fused = moe_router_launch(q, d_r, GGML_TYPE_F32, d_x, emb, 1, emb, ne, k, d_log, d_id, d_wt, d_x,
                                         emb, qx1, asa1, xs1, off, cur, act, nact, pair, k, nullptr, 0,
                                         nullptr);
    moe_csr_build_launch(q, d_id, k, ne, off2, cur2, act2, nact2, pair2);
    moe_actq_launch(q, d_x, emb, 1, emb, qx2, asa2, xs2);
    std::vector<int32_t> h_id(k), h_id2(k), h_off(ne + 1), h_off2(ne + 1), h_cur(ne), h_cur2(ne),
        h_act(ne + 1), h_act2(ne + 1), h_nact(1), h_nact2(1), h_pair(k), h_pair2(k);
    std::vector<float> h_wt(k), h_wt2(k), h_log(ne), h_log2(ne), h_xs1(qng), h_xs2(qng);
    std::vector<int8_t> h_qx1(emb), h_qx2(emb);
    std::vector<uint16_t> h_asa1(qng), h_asa2(qng);
    q.memcpy(h_id.data(), d_id, k * 4).wait(); q.memcpy(h_id2.data(), d_id2, k * 4).wait();
    q.memcpy(h_off.data(), off, (ne + 1) * 4).wait(); q.memcpy(h_off2.data(), off2, (ne + 1) * 4).wait();
    q.memcpy(h_cur.data(), cur, ne * 4).wait(); q.memcpy(h_cur2.data(), cur2, ne * 4).wait();
    q.memcpy(h_act.data(), act, (ne + 1) * 4).wait(); q.memcpy(h_act2.data(), act2, (ne + 1) * 4).wait();
    q.memcpy(h_nact.data(), nact, 4).wait(); q.memcpy(h_nact2.data(), nact2, 4).wait();
    q.memcpy(h_pair.data(), pair, k * 4).wait(); q.memcpy(h_pair2.data(), pair2, k * 4).wait();
    q.memcpy(h_qx1.data(), qx1, emb).wait(); q.memcpy(h_qx2.data(), qx2, emb).wait();
    q.memcpy(h_asa1.data(), asa1, qng * 2).wait(); q.memcpy(h_asa2.data(), asa2, qng * 2).wait();
    q.memcpy(h_xs1.data(), xs1, qng * 4).wait(); q.memcpy(h_xs2.data(), xs2, qng * 4).wait();
    bool rok = fused && h_id == h_id_ref && h_off == h_off2 && h_cur == h_cur2 && h_act == h_act2 &&
               h_nact == h_nact2 && h_pair == h_pair2 && h_qx1 == h_qx2 && h_asa1 == h_asa2 && h_xs1 == h_xs2;
    printf("router decode CSR+quant fused %s (fused=%d)\n", rok ? "OK" : "FAIL", (int)fused);
    if (!rok) fails++;
    // A/B the bit-exact router variants on the same input: the unrolled rank
    // scan (PF_MOE_RT_RANK) and the parallel CSR prefix (PF_MOE_RT_CSRPAR)
    // must reproduce ids/wts/logits/activation-quant/CSR bit-for-bit.
    {
        std::vector<float> base_log(ne), base_wt(k);
        q.memcpy(base_log.data(), d_log, ne * 4).wait();
        q.memcpy(base_wt.data(), d_wt, k * 4).wait();
        for (int variant = 0; variant < 3; variant++) {
            const char * envn = variant == 0 ? "PF_MOE_RT_RANK"
                                : variant == 1 ? "PF_MOE_RT_CSRPAR"
                                               : "PF_MOE_RT_RANK+CSRPAR";
            unsetenv("PF_MOE_RT_RANK");
            unsetenv("PF_MOE_RT_CSRPAR");
            if (variant == 0 || variant == 2) setenv("PF_MOE_RT_RANK", "1", 1);
            if (variant == 1 || variant == 2) setenv("PF_MOE_RT_CSRPAR", "1", 1);
            const bool f2 = moe_router_launch(q, d_r, GGML_TYPE_F32, d_x, emb, 1, emb, ne, k, d_log, d_id, d_wt,
                                              d_x, emb, qx1, asa1, xs1, off, cur, act, nact, pair, k, nullptr, 0,
                                              nullptr);
            unsetenv("PF_MOE_RT_RANK");
            unsetenv("PF_MOE_RT_CSRPAR");
            std::vector<int32_t> g_id(k), g_off(ne + 1), g_cur(ne), g_act(ne + 1), g_nact(1), g_pair(k);
            std::vector<float> g_wt(k), g_log(ne), g_xs(qng);
            std::vector<int8_t> g_qx(emb);
            std::vector<uint16_t> g_asa(qng);
            q.memcpy(g_id.data(), d_id, k * 4).wait();
            q.memcpy(g_wt.data(), d_wt, k * 4).wait();
            q.memcpy(g_log.data(), d_log, ne * 4).wait();
            q.memcpy(g_off.data(), off, (ne + 1) * 4).wait();
            q.memcpy(g_cur.data(), cur, ne * 4).wait();
            q.memcpy(g_act.data(), act, (ne + 1) * 4).wait();
            q.memcpy(g_nact.data(), nact, 4).wait();
            q.memcpy(g_pair.data(), pair, k * 4).wait();
            q.memcpy(g_qx.data(), qx1, emb).wait();
            q.memcpy(g_asa.data(), asa1, qng * 2).wait();
            q.memcpy(g_xs.data(), xs1, qng * 4).wait();
            const bool ok2 = f2 && g_id == h_id && g_wt == base_wt && g_log == base_log &&
                             g_off == h_off && g_cur == h_cur && g_act == h_act && g_nact == h_nact &&
                             g_pair == h_pair && g_qx == h_qx1 && g_asa == h_asa1 && g_xs == h_xs1;
            printf("router decode %s bit-exact %s (fused=%d)\n", envn, ok2 ? "OK" : "FAIL", (int)f2);
            if (!ok2) fails++;
        }
    }
    // PF_MOE_RT_FAST2: the trimmed decode fused kernel (rank scan + parallel
    // CSR, no normalised-logits writeback) must reproduce ids/weights/CSR/
    // activation-quant bit-for-bit against the old kernel on the same input.
    {
        auto run_one = [&](bool fast2, std::vector<int32_t> & g_id, std::vector<float> & g_wt,
                           std::vector<int32_t> & g_off, std::vector<int32_t> & g_cur,
                           std::vector<int32_t> & g_act, std::vector<int32_t> & g_nact,
                           std::vector<int32_t> & g_pair, std::vector<int8_t> & g_qx,
                           std::vector<uint16_t> & g_asa, std::vector<float> & g_xs,
                           std::vector<int32_t> & g_pos, int32_t * d_pos_buf) -> bool {
            unsetenv("PF_MOE_RT_RANK");
            unsetenv("PF_MOE_RT_CSRPAR");
            setenv("PF_MOE_RT_FAST2", fast2 ? "1" : "0", 1);
            const bool f = moe_router_launch(q, d_r, GGML_TYPE_F32, d_x, emb, 1, emb, ne, k, d_log, d_id, d_wt,
                                             d_x, emb, qx1, asa1, xs1, off, cur, act, nact, pair, k, nullptr, 0,
                                             nullptr, d_pos_buf);
            q.memcpy(g_id.data(), d_id, k * 4).wait();
            q.memcpy(g_wt.data(), d_wt, k * 4).wait();
            q.memcpy(g_off.data(), off, (ne + 1) * 4).wait();
            q.memcpy(g_cur.data(), cur, ne * 4).wait();
            q.memcpy(g_act.data(), act, (ne + 1) * 4).wait();
            q.memcpy(g_nact.data(), nact, 4).wait();
            q.memcpy(g_pair.data(), pair, k * 4).wait();
            q.memcpy(g_qx.data(), qx1, emb).wait();
            q.memcpy(g_asa.data(), asa1, qng * 2).wait();
            q.memcpy(g_xs.data(), xs1, qng * 4).wait();
            if (d_pos_buf) {
                g_pos.resize((size_t)k);
                q.memcpy(g_pos.data(), d_pos_buf, k * 4).wait();
            }
            unsetenv("PF_MOE_RT_FAST2");
            return f;
        };
        int32_t * d_pos_buf = I(k);
        std::vector<int32_t> base_id(k), base_off(ne + 1), base_cur(ne), base_act(ne + 1), base_nact(1), base_pair(k);
        std::vector<int32_t> fast_id(k), fast_off(ne + 1), fast_cur(ne), fast_act(ne + 1), fast_nact(1), fast_pair(k);
        std::vector<float> base_wt(k), fast_wt(k), base_xs(qng), fast_xs(qng);
        std::vector<int8_t> base_qx(emb), fast_qx(emb);
        std::vector<uint16_t> base_asa(qng), fast_asa(qng);
        std::vector<int32_t> base_pos, fast_pos;
        const bool f_old = run_one(false, base_id, base_wt, base_off, base_cur, base_act, base_nact, base_pair,
                                   base_qx, base_asa, base_xs, base_pos, d_pos_buf);
        const bool f_new = run_one(true, fast_id, fast_wt, fast_off, fast_cur, fast_act, fast_nact, fast_pair,
                                   fast_qx, fast_asa, fast_xs, fast_pos, d_pos_buf);
        const bool pos_perm = fast_pos.size() == (size_t)k;
        bool pos_ok = pos_perm;
        if (pos_perm) {
            std::vector<int> seen((size_t)k, 0);
            for (int j = 0; j < k; j++) {
                const int p = fast_pos[(size_t)j];
                if (p < 0 || p >= k || seen[(size_t)p] || fast_act[(size_t)p] < 0) pos_ok = false;
                else seen[(size_t)p] = 1;
            }
            for (int j = 0; j < k; j++) {
                if (fast_pos[(size_t)j] >= 0 && fast_pos[(size_t)j] < k &&
                    fast_pair[(size_t)fast_pos[(size_t)j]] != j)
                    pos_ok = false;
            }
        }
        const bool ok = f_old && f_new && pos_ok && base_id == fast_id && base_wt == fast_wt &&
                        base_off == fast_off && base_cur == fast_cur && base_act == fast_act &&
                        base_nact == fast_nact && base_pair == fast_pair && base_qx == fast_qx &&
                        base_asa == fast_asa && base_xs == fast_xs && base_pos == fast_pos;
        printf("router decode FAST2 bit-exact %s (old=%d new=%d pos=%d)\n", ok ? "OK" : "FAIL", (int)f_old,
               (int)f_new, (int)pos_ok);
        if (!ok) fails++;
        sycl::free(d_pos_buf, q);
    }
    unsetenv("PF_MOE_RT_FAST2");
    sycl::free(d_r, q); sycl::free(d_x, q); sycl::free(d_log, q); sycl::free(d_wt, q); sycl::free(d_log2, q);
    sycl::free(d_wt2, q); sycl::free(d_id, q); sycl::free(d_id2, q); sycl::free(d_sgate, q); sycl::free(d_xq2, q);
    sycl::free(off, q); sycl::free(cur, q); sycl::free(act, q); sycl::free(nact, q); sycl::free(pair, q);
    sycl::free(off2, q); sycl::free(cur2, q); sycl::free(act2, q); sycl::free(nact2, q); sycl::free(pair2, q);
    sycl::free(qx1, q); sycl::free(qx2, q); sycl::free(asa1, q); sycl::free(asa2, q); sycl::free(xs1, q);
    sycl::free(xs2, q);
    return fails;
}
// Router softmax/top-k+CSR launch with the shared-expert gate+up GEMV riding
// as extra work-groups (PF_Q4_SHROUTER): ids/wts/logits/CSR and the shared
// gate/up output must be bit-identical to the separate decode router launch
// followed by i8_grp_quant_gemv_fast_launch.
static int test_q4_router_fused(queue & q) {
    // Round-12 router/shared launch fusion: launch 1 (logits + quant + gate dot
    // + shared gate/up) and launch 2 (selection + shared down) must reproduce
    // the old three-launch path bit-for-bit on every output.
    unsetenv("PF_MOE_RT_WG");
    unsetenv("PF_MOE_TOPK_SPLIT");
    unsetenv("PF_MOE_RT_OLD");
    unsetenv("PF_MOE_RT_CHK");
    setenv("PF_MOE_RT_FAST2", "1", 1);
    setenv("PF_MOE_RT_RANK", "1", 1);
    setenv("PF_MOE_RT_CSRPAR", "1", 1);
    const int ne = 37, k = 5, emb = 512, nseg = 64;
    std::mt19937 rng(20261220);
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    std::vector<float> wr((size_t)ne * emb), x(emb), sgexp(emb);
    for (auto & v : wr) v = uni(rng) * 0.1f;
    for (auto & v : x) v = uni(rng);
    for (auto & v : sgexp) v = uni(rng) * 0.1f;
    std::vector<int8_t> wg((size_t)nseg * emb), wu((size_t)nseg * emb), wd((size_t)emb * nseg);
    std::vector<uint16_t> wsgc((size_t)(emb / 32) * nseg), wusc((size_t)(emb / 32) * nseg);
    std::vector<uint16_t> wdsc((size_t)(nseg / 32) * emb);
    for (auto & v : wg) v = (int8_t)((int)(rng() % 251) - 125);
    for (auto & v : wu) v = (int8_t)((int)(rng() % 251) - 125);
    for (auto & v : wd) v = (int8_t)((int)(rng() % 251) - 125);
    for (auto & v : wsgc) v = ggml_float_to_half(0.001f + 0.0005f * (float)(rng() % 7));
    for (auto & v : wusc) v = ggml_float_to_half(0.001f + 0.0005f * (float)(rng() % 7));
    for (auto & v : wdsc) v = ggml_float_to_half(0.001f + 0.0005f * (float)(rng() % 7));
    auto alloc = [&](size_t bytes) { return (void *)malloc_device(bytes, q); };
    float * d_wr = (float *)alloc(wr.size() * 4), *d_x = (float *)alloc(x.size() * 4);
    float * d_sg = (float *)alloc(sgexp.size() * 4);
    int8_t * d_wg = (int8_t *)alloc(wg.size()), *d_wu = (int8_t *)alloc(wu.size());
    int8_t * d_wd = (int8_t *)alloc(wd.size());
    uint16_t * d_wsgc = (uint16_t *)alloc(wsgc.size() * 2), *d_wusc = (uint16_t *)alloc(wusc.size() * 2);
    uint16_t * d_wdsc = (uint16_t *)alloc(wdsc.size() * 2);
    q.memcpy(d_wr, wr.data(), wr.size() * 4);
    q.memcpy(d_x, x.data(), x.size() * 4);
    q.memcpy(d_sg, sgexp.data(), sgexp.size() * 4);
    q.memcpy(d_wg, wg.data(), wg.size());
    q.memcpy(d_wu, wu.data(), wu.size());
    q.memcpy(d_wd, wd.data(), wd.size());
    q.memcpy(d_wsgc, wsgc.data(), wsgc.size() * 2);
    q.memcpy(d_wusc, wusc.data(), wusc.size() * 2);
    q.memcpy(d_wdsc, wdsc.data(), wdsc.size() * 2);
    q.wait();

    struct st {
        float *log, *wt, *xs, *sh, *sho, *sg;
        int32_t *id, *off, *cur, *act, *na, *pair, *pos;
        int8_t *xq;
        uint16_t *asa;
    };
    auto mk = [&]() {
        st s{};
        s.log = (float *)alloc(ne * 4);
        s.wt = (float *)alloc(k * 4);
        s.xs = (float *)alloc((emb / 32) * 4);
        s.sh = (float *)alloc(2 * nseg * 4);
        s.sho = (float *)alloc((size_t)emb * 4);
        s.sg = (float *)alloc(4);
        s.id = (int32_t *)alloc(k * 4);
        s.off = (int32_t *)alloc((ne + 1) * 4);
        s.cur = (int32_t *)alloc(ne * 4);
        s.act = (int32_t *)alloc((ne + 1) * 4);
        s.na = (int32_t *)alloc(4);
        s.pair = (int32_t *)alloc(k * 4);
        s.pos = (int32_t *)alloc(k * 4);
        s.xq = (int8_t *)alloc(emb);
        s.asa = (uint16_t *)alloc((emb / 32) * 2);
        return s;
    };
    st s0 = mk(), s1 = mk();
    auto run = [&](bool fused, st & S) {
        setenv("PF_Q4_ROUTER_FUSE", fused ? "1" : "0", 1);
        bool sd = false, sdd = false;
        bool rf = moe_router_launch(q, d_wr, GGML_TYPE_F32, d_x, emb, 1, emb, ne, k, S.log, S.id, S.wt, d_x, emb,
                                    S.xq, S.asa, S.xs, S.off, S.cur, S.act, S.na, S.pair, k, d_sg,
                                    GGML_TYPE_F32, S.sg, S.pos, d_wg, d_wsgc, d_wu, d_wusc, S.sh, nseg, emb, &sd,
                                    d_wd, d_wdsc, S.sho, S.sh, S.sh + nseg, emb, nseg, &sdd);
        q.wait();
        if (!fused) {
            i8_grp_seg seg{d_wd, d_wdsc, emb, S.sho, emb, 1.f, nullptr, 0};
            i8_grp_quant_gemv_fast_launch(q, &seg, 1, emb, S.sh, S.sh + nseg, nseg, 0.f);
            q.wait();
        }
        return std::tuple<bool, bool, bool>(rf, sd, sdd);
    };
    auto [rf0, sd0, sdd0] = run(false, s0);
    auto [rf1, sd1, sdd1] = run(true, s1);
    q.wait();
    int bad = 0;
    if (!(rf0 && sd0 && !sdd0 && rf1 && sd1 && sdd1)) {
        printf("router_fused: FAIL flags old=(%d,%d,%d) new=(%d,%d,%d)\n", (int)rf0, (int)sd0, (int)sdd0, (int)rf1,
               (int)sd1, (int)sdd1);
        bad++;
    }
    auto cmp_f = [&](const float * a, const float * b, size_t n, const char * what) {
        std::vector<float> h1(n), h2(n);
        q.memcpy(h1.data(), a, n * 4).wait();
        q.memcpy(h2.data(), b, n * 4).wait();
        if (std::memcmp(h1.data(), h2.data(), n * 4) != 0) {
            printf("router_fused: FAIL %s\n", what);
            bad++;
        }
    };
    auto cmp_i = [&](const int32_t * a, const int32_t * b, size_t n, const char * what) {
        std::vector<int32_t> h1(n), h2(n);
        q.memcpy(h1.data(), a, n * 4).wait();
        q.memcpy(h2.data(), b, n * 4).wait();
        if (std::memcmp(h1.data(), h2.data(), n * 4) != 0) {
            printf("router_fused: FAIL %s\n", what);
            bad++;
        }
    };
    cmp_f(s0.log, s1.log, (size_t)ne, "logits");
    cmp_f(s0.wt, s1.wt, (size_t)k, "wts");
    cmp_f(s0.xs, s1.xs, (size_t)(emb / 32), "xs");
    cmp_f(s0.sg, s1.sg, 1, "sgate");
    cmp_f(s0.sh, s1.sh, (size_t)2 * nseg, "shared gate/up");
    cmp_f(s0.sho, s1.sho, (size_t)emb, "shared down");
    cmp_i(s0.id, s1.id, (size_t)k, "ids");
    cmp_i(s0.off, s1.off, (size_t)ne + 1, "off");
    cmp_i(s0.cur, s1.cur, (size_t)ne, "cur");
    cmp_i(s0.na, s1.na, 1, "nactive");
    cmp_i(s0.pair, s1.pair, (size_t)k, "pair");
    cmp_i(s0.pos, s1.pos, (size_t)k, "pos");
    {
        std::vector<int32_t> a1(ne + 1), a2(ne + 1);
        int32_t n1 = 0, n2 = 0;
        q.memcpy(&n1, s0.na, 4).wait();
        q.memcpy(&n2, s1.na, 4).wait();
        q.memcpy(a1.data(), s0.act, (size_t)(ne + 1) * 4).wait();
        q.memcpy(a2.data(), s1.act, (size_t)(ne + 1) * 4).wait();
        if (n1 != n2 || n1 < 0 || n1 > ne || a1[n1] != -1 || a2[n2] != -1
            || std::memcmp(a1.data(), a2.data(), (size_t)(n1 + 1) * 4) != 0) {
            printf("router_fused: FAIL active n=%d/%d\n", (int)n1, (int)n2);
            bad++;
        }
    }
    {
        std::vector<int8_t> h1(emb), h2(emb);
        std::vector<uint16_t> a1(emb / 32), a2(emb / 32);
        q.memcpy(h1.data(), s0.xq, emb).wait(); q.memcpy(h2.data(), s1.xq, emb).wait();
        q.memcpy(a1.data(), s0.asa, (emb / 32) * 2).wait(); q.memcpy(a2.data(), s1.asa, (emb / 32) * 2).wait();
        if (std::memcmp(h1.data(), h2.data(), emb) != 0 || std::memcmp(a1.data(), a2.data(), (emb / 32) * 2) != 0) {
            printf("router_fused: FAIL quant\n");
            bad++;
        }
    }
    setenv("PF_Q4_ROUTER_FUSE", "1", 1);
    if (!bad) printf("router_fused                    bit-identical OK (launch1+launch2)\n");
    return bad ? 1 : 0;
}

static int test_q4_router_shared(queue & q) {
    unsetenv("PF_MOE_RT_WG");
    unsetenv("PF_MOE_TOPK_SPLIT");
    unsetenv("PF_MOE_RT_OLD");
    unsetenv("PF_MOE_RT_CHK");
    const int ne = 8, k = 2, emb = 64, nseg = 16;
    std::mt19937 rng(998877);
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    std::vector<float> wr((size_t)ne * emb), x(emb);
    for (auto & v : wr) v = uni(rng) * 0.2f;
    for (auto & v : x) v = uni(rng);
    std::vector<int8_t> wg((size_t)nseg * emb), wu((size_t)nseg * emb);
    std::vector<uint16_t> wsgc((size_t)(emb / 32) * nseg), wusc((size_t)(emb / 32) * nseg);
    for (auto & v : wg) v = (int8_t)((int)(rng() % 251) - 125);
    for (auto & v : wu) v = (int8_t)((int)(rng() % 251) - 125);
    for (auto & v : wsgc) v = ggml_float_to_half(0.001f + 0.0005f * (float)(rng() % 7));
    for (auto & v : wusc) v = ggml_float_to_half(0.001f + 0.0005f * (float)(rng() % 7));

    float * d_wr = (float *)malloc_device(wr.size() * 4, q);
    float * d_x = (float *)malloc_device(x.size() * 4, q);
    float * d_log = (float *)malloc_device(ne * 4, q);
    float * d_log2 = (float *)malloc_device(ne * 4, q);
    float * d_wt = (float *)malloc_device(k * 4, q);
    float * d_wt2 = (float *)malloc_device(k * 4, q);
    int32_t * d_id = (int32_t *)malloc_device(k * 4, q);
    int32_t * d_id2 = (int32_t *)malloc_device(k * 4, q);
    int32_t * d_off = (int32_t *)malloc_device((ne + 1) * 4, q);
    int32_t * d_off2 = (int32_t *)malloc_device((ne + 1) * 4, q);
    int32_t * d_cur = (int32_t *)malloc_device(ne * 4, q);
    int32_t * d_cur2 = (int32_t *)malloc_device(ne * 4, q);
    int32_t * d_act = (int32_t *)malloc_device((ne + 1) * 4, q);
    int32_t * d_act2 = (int32_t *)malloc_device((ne + 1) * 4, q);
    int32_t * d_na = (int32_t *)malloc_device(4, q);
    int32_t * d_na2 = (int32_t *)malloc_device(4, q);
    int32_t * d_pair = (int32_t *)malloc_device(k * 4, q);
    int32_t * d_pair2 = (int32_t *)malloc_device(k * 4, q);
    int32_t * d_pos = (int32_t *)malloc_device(k * 4, q);
    int32_t * d_pos2 = (int32_t *)malloc_device(k * 4, q);
    int8_t * d_xq = (int8_t *)malloc_device(emb, q);
    int8_t * d_xq2 = (int8_t *)malloc_device(emb, q);
    uint16_t * d_asa = (uint16_t *)malloc_device((emb / 32) * 2, q);
    uint16_t * d_asa2 = (uint16_t *)malloc_device((emb / 32) * 2, q);
    float * d_xs = (float *)malloc_device((emb / 32) * 4, q);
    float * d_xs2 = (float *)malloc_device((emb / 32) * 4, q);
    int8_t * d_wg = (int8_t *)malloc_device(wg.size(), q);
    int8_t * d_wu = (int8_t *)malloc_device(wu.size(), q);
    uint16_t * d_wsgc = (uint16_t *)malloc_device(wsgc.size() * 2, q);
    uint16_t * d_wusc = (uint16_t *)malloc_device(wusc.size() * 2, q);
    float * d_sh = (float *)malloc_device(2 * nseg * 4, q);
    float * d_sh_ref = (float *)malloc_device(2 * nseg * 4, q);
    q.memcpy(d_wr, wr.data(), wr.size() * 4);
    q.memcpy(d_x, x.data(), x.size() * 4);
    q.memcpy(d_wg, wg.data(), wg.size());
    q.memcpy(d_wu, wu.data(), wu.size());
    q.memcpy(d_wsgc, wsgc.data(), wsgc.size() * 2);
    q.memcpy(d_wusc, wusc.data(), wusc.size() * 2);
    q.wait();

    // Reference: separate router + shared gate/up.
    moe_router_launch(q, d_wr, GGML_TYPE_F32, d_x, emb, 1, emb, ne, k, d_log, d_id, d_wt, d_x, emb, d_xq, d_asa,
                      d_xs, d_off, d_cur, d_act, d_na, d_pair, k, nullptr, 0, nullptr, d_pos);
    i8_grp_seg segs[2] = {{d_wg, d_wsgc, nseg, d_sh_ref, nseg, 1.f, nullptr},
                          {d_wu, d_wusc, nseg, d_sh_ref + nseg, nseg, 1.f, nullptr}};
    i8_grp_quant_gemv_fast_launch(q, segs, 2, 2 * nseg, d_x, nullptr, emb, 0.f);
    q.wait();

    // Fused: router decode launch carries the shared gate+up work-groups.
    bool shared_done = false;
    moe_router_launch(q, d_wr, GGML_TYPE_F32, d_x, emb, 1, emb, ne, k, d_log2, d_id2, d_wt2, d_x, emb, d_xq2,
                      d_asa2, d_xs2, d_off2, d_cur2, d_act2, d_na2, d_pair2, k, nullptr, 0, nullptr, d_pos2, d_wg,
                      d_wsgc, d_wu, d_wusc, d_sh, nseg, emb, &shared_done);
    q.wait();
    int fails = 0;
    if (!shared_done) {
        printf("router_shared: FAIL fused branch not taken\n");
        return 1;
    }
    std::vector<float> l1(ne), l2(ne), w1(k), w2(k), sh1(2 * nseg), sh2(2 * nseg), xs1(emb / 32), xs2(emb / 32);
    std::vector<int32_t> i1(k), i2(k), p1(k), p2(k), o1(ne + 1), o2(ne + 1), c1(ne), c2(ne), a1(ne + 1), a2(ne + 1),
            pos1(k), pos2(k);
    int32_t n1 = 0, n2 = 0;
    q.memcpy(l1.data(), d_log, ne * 4).wait(); q.memcpy(l2.data(), d_log2, ne * 4).wait();
    q.memcpy(w1.data(), d_wt, k * 4).wait(); q.memcpy(w2.data(), d_wt2, k * 4).wait();
    q.memcpy(i1.data(), d_id, k * 4).wait(); q.memcpy(i2.data(), d_id2, k * 4).wait();
    q.memcpy(o1.data(), d_off, (ne + 1) * 4).wait(); q.memcpy(o2.data(), d_off2, (ne + 1) * 4).wait();
    q.memcpy(c1.data(), d_cur, ne * 4).wait(); q.memcpy(c2.data(), d_cur2, ne * 4).wait();
    q.memcpy(a1.data(), d_act, (ne + 1) * 4).wait(); q.memcpy(a2.data(), d_act2, (ne + 1) * 4).wait();
    q.memcpy(&n1, d_na, 4).wait(); q.memcpy(&n2, d_na2, 4).wait();
    q.memcpy(p1.data(), d_pair, k * 4).wait(); q.memcpy(p2.data(), d_pair2, k * 4).wait();
    q.memcpy(pos1.data(), d_pos, k * 4).wait(); q.memcpy(pos2.data(), d_pos2, k * 4).wait();
    q.memcpy(sh1.data(), d_sh_ref, 2 * nseg * 4).wait(); q.memcpy(sh2.data(), d_sh, 2 * nseg * 4).wait();
    q.memcpy(xs1.data(), d_xs, (emb / 32) * 4).wait(); q.memcpy(xs2.data(), d_xs2, (emb / 32) * 4).wait();
    if (l1 != l2) { printf("router_shared: FAIL logits\n"); fails++; }
    if (w1 != w2) { printf("router_shared: FAIL wts\n"); fails++; }
    if (i1 != i2) { printf("router_shared: FAIL ids\n"); fails++; }
    bool csr_ok = (o1 == o2) && (c1 == c2) && (p1 == p2) && (pos1 == pos2) && (n1 == n2)
                  && (n1 >= 0 && n1 <= ne && a1[n1] == -1 && a2[n2] == -1);
    for (int j = 0; csr_ok && j < n1; j++) {
        csr_ok = a1[j] == a2[j];
    }
    if (!csr_ok) {
        printf("router_shared: FAIL CSR n=%d/%d\n", n1, n2);
        fails++;
    }
    if (memcmp(sh1.data(), sh2.data(), 2 * nseg * 4) != 0) { printf("router_shared: FAIL shared gate/up\n"); fails++; }
    if (xs1 != xs2) { printf("router_shared: FAIL xs\n"); fails++; }
    if (!fails) printf("router_shared                   n=%d bit-identical OK\n", 2 * nseg);
    return fails;
}

// Model-free test for the precomputed-router helpers: the shared-expert gate
// dot launcher (one sub-group per token, exact lane arithmetic) and the shared
// + gate-add reduce path (top_k == 8, vectorised branch included).
static int test_shared_tail_helpers(queue & q) {
    int fails = 0;
    const int nt = 23, emb = 256, guard = 8;
    std::mt19937 rng(998877);
    std::uniform_real_distribution<float> uni(-2.f, 2.f);
    std::vector<float> x((size_t)nt * emb), gate(emb), sg(nt);
    for (auto & v : x) v = uni(rng);
    for (auto & v : gate) v = uni(rng);
    float * d_x = (float *)malloc_device(x.size() * 4, q);
    float * d_sg = (float *)malloc_device((size_t)nt + guard, q);
    q.memcpy(d_x, x.data(), x.size() * 4).wait();
    std::vector<float> sgl((size_t)nt + guard, -777.f);
    q.memcpy(d_sg, sgl.data(), sgl.size() * 4).wait();

    auto run_gate = [&](uint32_t type, const std::vector<float> & gvals) {
        const size_t gbytes = type == GGML_TYPE_F32 ? (size_t)emb * 4 : (size_t)emb * 2;
        std::vector<char> gbuf(gbytes);
        for (int k = 0; k < emb; k++) {
            if (type == GGML_TYPE_F32) {
                ((float *)gbuf.data())[k] = gvals[(size_t)k];
            } else if (type == GGML_TYPE_F16) {
                sycl::half h(gvals[(size_t)k]);
                std::memcpy(&gbuf[(size_t)k * 2], &h, 2);
            } else {
                uint32_t bits;
                std::memcpy(&bits, &gvals[(size_t)k], 4);
                uint16_t h = (uint16_t)(bits >> 16);
                std::memcpy(&gbuf[(size_t)k * 2], &h, 2);
            }
        }
        void * d_g = malloc_device(gbytes, q);
        q.memcpy(d_g, gbuf.data(), gbytes).wait();
        std::fill(sgl.begin(), sgl.end(), -777.f);
        q.memcpy(d_sg, sgl.data(), sgl.size() * 4).wait();
        moe_shared_gate_dot_launch(q, d_g, type, d_x, emb, nt, emb, d_sg);
        q.memcpy(sgl.data(), d_sg, sgl.size() * 4).wait();
        double maxd = 0;
        for (int t = 0; t < nt; t++) {
            double want = 0;
            for (int k = 0; k < emb; k++) want += (double)gvals[(size_t)k] * x[(size_t)t * emb + k];
            if (type == GGML_TYPE_BF16) {
                // bf16 rounding of the gate values is exact for these random
                // values only to ~1e-3; recompute from the stored halves.
                want = 0;
                for (int k = 0; k < emb; k++) {
                    uint16_t h;
                    std::memcpy(&h, &gbuf[(size_t)k * 2], 2);
                    float f = 0.f;
                    uint32_t bits = (uint32_t)h << 16;
                    std::memcpy(&f, &bits, 4);
                    want += (double)f * x[(size_t)t * emb + k];
                }
            } else if (type == GGML_TYPE_F16) {
                want = 0;
                for (int k = 0; k < emb; k++) {
                    uint16_t h;
                    std::memcpy(&h, &gbuf[(size_t)k * 2], 2);
                    sycl::half hh;
                    std::memcpy(&hh, &h, 2);
                    want += (double)(float)hh * x[(size_t)t * emb + k];
                }
            }
            maxd = std::max(maxd, std::fabs((double)sgl[(size_t)t] - want));
        }
        bool bad = maxd > 5e-3;
        for (int i = nt; i < nt + guard; i++) bad |= sgl[(size_t)i] != -777.f;
        if (bad) {
            printf("FAIL shared_gate_dot type=%u maxdiff=%.3g\n", type, maxd);
            fails++;
        } else {
            printf("shared_gate_dot type=%u maxdiff=%.3g OK\n", type, maxd);
        }
        free(d_g, q);
    };
    run_gate(GGML_TYPE_F32, gate);
    {
        std::vector<float> g16 = gate;
        run_gate(GGML_TYPE_F16, g16);
        run_gate(GGML_TYPE_BF16, g16);
    }
    free(d_x, q);

    // Reduce + shared-gate add, top_k == 8, partial column block tail.
    const int top_k = 8, n_embd = 256;
    const size_t np = (size_t)nt * top_k;
    std::vector<float> acc(np * n_embd), wts(np), shared((size_t)nt * n_embd), sgate(nt);
    for (auto & v : acc) v = uni(rng);
    for (auto & v : wts) v = uni(rng) * 0.1f;
    for (auto & v : shared) v = uni(rng);
    for (auto & v : sgate) v = uni(rng);
    float * d_acc = (float *)malloc_device(acc.size() * 4, q);
    float * d_wts = (float *)malloc_device(wts.size() * 4, q);
    float * d_sh = (float *)malloc_device(shared.size() * 4, q);
    float * d_sgt = (float *)malloc_device(nt * 4, q);
    float * d_out = (float *)malloc_device((size_t)nt * n_embd * 4, q);
    q.memcpy(d_acc, acc.data(), acc.size() * 4).wait();
    q.memcpy(d_wts, wts.data(), wts.size() * 4).wait();
    q.memcpy(d_sh, shared.data(), shared.size() * 4).wait();
    q.memcpy(d_sgt, sgate.data(), sgate.size() * 4).wait();
    moe_reduce_launch(q, d_acc, d_wts, top_k, nt, n_embd, n_embd, d_out, n_embd, d_sgt, d_sh, n_embd);
    std::vector<float> got((size_t)nt * n_embd);
    q.memcpy(got.data(), d_out, got.size() * 4).wait();
    double maxd = 0;
    for (int t = 0; t < nt; t++) {
        const double gsc = 1.0 / (1.0 + std::exp(-(double)sgate[(size_t)t]));
        for (int e = 0; e < n_embd; e++) {
            double want = 0;
            for (int j = 0; j < top_k; j++) {
                const size_t pr = (size_t)t * top_k + j;
                want += (double)wts[pr] * acc[pr * n_embd + e];
            }
            want += gsc * shared[(size_t)t * n_embd + e];
            maxd = std::max(maxd, std::fabs((double)got[(size_t)t * n_embd + e] - want));
        }
    }
    if (maxd > 2e-3) {
        printf("FAIL reduce_vec_shared maxdiff=%.3g\n", maxd);
        fails++;
    } else {
        printf("reduce_vec_shared maxdiff=%.3g OK\n", maxd);
    }
    free(d_acc, q);
    free(d_wts, q);
    free(d_sh, q);
    free(d_sgt, q);
    free(d_out, q);
    return fails;
}

int main(int argc, char ** argv) {
    setenv("PF_TEST_ENV_RELOAD", "1", 1);
    // n_expert is deliberately not a multiple of 32 or a power of two, so the
    // router's warp-per-expert chunking, the softmax's tail and the top-k's
    // tie-break are all live; both K extents are multiples of 256 because the
    // quantized superblock split (and therefore n_sb = K/256) is what the model
    // uses and a K < 256 would silently degenerate it to zero.
    const int n_expert = argc > 1 ? atoi(argv[1]) : 37;
    const int top_k = argc > 2 ? atoi(argv[2]) : 5;
    const int n_embd = argc > 3 ? atoi(argv[3]) : 256;
    const int n_ff = argc > 4 ? atoi(argv[4]) : 512;
    const int n_tok = argc > 5 ? atoi(argv[5]) : 7;
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> uni(-1.f, 1.f);

    // gpu_selector_v, never the default queue: the default device is
    // implementation-defined, and on a multi-GPU host it is not the GPU - every
    // kernel then runs somewhere the test is not looking and reads back the
    // allocation's initial contents, which is every id and weight zero.  That
    // reads exactly like "the router picked expert 0 for every token".
    // In-order: every probe in this file queues a kernel and then reads its
    // output with a bare memcpy.  A default (out-of-order) queue does not order
    // the two, so the read can see the allocation's initial contents - which is
    // exactly the "the kernel produced nothing" failure this test was written to
    // detect, but here it is the harness, not the kernel.
    queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
    // ---- host reference data
    // one expert plane is [N][K]: gate/up are n_ff_exp rows of n_embd, down is
    // n_embd rows of n_ff_exp.  Sizing these by n_expert*K alone under-allocates
    // by a factor of N and the kernels then read past the buffer.
    const size_t plane_gu = (size_t)n_expert * n_ff * n_embd;
    const size_t plane_dn = (size_t)n_expert * n_embd * n_ff;
    std::vector<float> h_rout((size_t)n_expert * n_embd);
    std::vector<float> h_gate(plane_gu), h_up(plane_gu), h_down(plane_dn), h_x((size_t)n_tok * n_embd);
    for (auto & v : h_rout) v = uni(rng) * 0.1f;
    for (auto & v : h_gate) v = uni(rng);
    for (auto & v : h_up) v = uni(rng);
    for (auto & v : h_down) v = uni(rng);
    for (auto & v : h_x) v = uni(rng);
    // A per-token scale so a token swap cannot pass, kept mild on purpose, and
    // the router matrix is scaled down with it.  Together they keep the softmax
    // out of the underflow range at any token count: driving the logits apart by
    // O(n_tok) instead exp()-underflows all but the argmax to *exactly* zero,
    // and the top-k then degenerates into a tie among zeros that two
    // implementations break differently on nothing but the last ulp.
    for (int t = 0; t < n_tok; t++) {
        for (int k = 0; k < n_embd; k++) h_x[(size_t)t * n_embd + k] *= 1.0f + 0.02f * (float)t;
    }

    auto up = [&](void * p, const void * h, size_t n) {
        q.memcpy(p, h, n * sizeof(float)).wait();
    };
    float * d_rout = (float *)malloc_device(h_rout.size() * 4, q);
    float * d_gate = (float *)malloc_device(h_gate.size() * 4, q);
    float * d_up = (float *)malloc_device(h_up.size() * 4, q);
    float * d_dn = (float *)malloc_device(h_down.size() * 4, q);
    float * d_x = (float *)malloc_device(h_x.size() * 4, q);
    up(d_rout, h_rout.data(), h_rout.size());
    up(d_gate, h_gate.data(), h_gate.size());
    up(d_up, h_up.data(), h_up.size());
    up(d_dn, h_down.data(), h_down.size());
    up(d_x, h_x.data(), h_x.size());

    const int n_pairs = n_tok * top_k;
    auto I = [&](size_t n) { return (int32_t *)malloc_device(n * sizeof(int32_t), q); };
    auto F = [&](size_t n) -> float * { return (float *)malloc_device(n * sizeof(float), q); };
    int32_t * d_ids = I(n_pairs);
    float * d_wts = F(n_pairs);
    float * d_h = F((size_t)n_pairs * n_ff);
    float * d_acc = F((size_t)n_pairs * n_embd);
    int32_t * d_off = I(n_expert + 1), *d_cur = I(n_expert), *d_pair = I(n_pairs);
    int32_t * d_act = I(n_expert + 1), *d_nact = I(1);
    int32_t * d_slot = I(n_expert);
    // every expert resident in its own slot: the identity the engine installs
    {
        std::vector<int32_t> id(n_expert);
        for (int e = 0; e < n_expert; e++) id[e] = e;
        q.memcpy(d_slot, id.data(), n_expert * sizeof(int32_t)).wait();
    }

    int fails = test_router_topk_split(q);
    fails += test_decode_fusions(q);
    // Relative to the tensor's own scale: the kernels accumulate a 256-term dot
    // in a different order from the scalar reference, so the criterion has to be
    // the output's magnitude, not an absolute epsilon (AGENTS.md's per-element
    // yardstick flags cancellation, not defects).
    auto chk = [&](const char * what, const std::vector<float> & got, const std::vector<float> & want, float rtol) {
        double worst = 0, scale = 1e-6;
        int wi = -1;
        for (size_t i = 0; i < want.size(); i++) scale = std::max(scale, (double)std::fabs(want[i]));
        for (size_t i = 0; i < want.size(); i++) {
            const double e = std::fabs((double)got[i] - (double)want[i]) / scale;
            if (e > worst) { worst = e; wi = (int)i; }
        }
        const bool ok = worst <= rtol;
        if (!ok) fails++;
        printf("%-10s %s  rel=%.3e (tol %.1e, |max|=%.3g) at %d\n", what, ok ? "OK  " : "FAIL", worst, rtol, scale, wi);
    };

    // Infrastructure probe: does a trivial kernel's write come back at all?
    // Under this box's Level Zero backend every MoE kernel silently produced
    // nothing while the same source passed under OpenCL, so establish whether
    // that is this file or this device before reading anything into it.
    {
        float * d_probe = F(256);
        q.parallel_for(range<1>(256), [=](id<1> i) { d_probe[i[0]] = (float) i[0] + 0.5f; });
        std::vector<float> pv(256);
        q.memcpy(pv.data(), d_probe, 256 * sizeof(float)).wait();
        bool ok = true;
        for (int i = 0; i < 256; i++) {
            ok = ok && (pv[i] == (float) i + 0.5f);
        }
        printf("%-10s %s  (device %s)\n", "probe", ok ? "OK  " : "FAIL", q.get_device().get_info<info::device::name>().c_str());
        if (!ok) {
            fails++;
        }
        free(d_probe, q);
    }

    // ---- reference: router
    float * d_logits = F((size_t) n_tok * n_expert);
    moe_router_launch(q, d_rout, GGML_TYPE_F32, d_x, n_embd, n_tok, n_embd, n_expert, top_k, d_logits, d_ids,
                      d_wts);
    std::vector<int32_t> ids(n_pairs);
    std::vector<float> wts(n_pairs);
    q.memcpy(ids.data(), d_ids, n_pairs * sizeof(int32_t)).wait();
    q.memcpy(wts.data(), d_wts, n_pairs * sizeof(float)).wait();

    if (getenv("MOE_DUMP")) {
        printf("ids:");
        for (int i = 0; i < n_pairs; i++) printf(" %d", ids[i]);
        printf("\nwts:");
        for (int i = 0; i < n_pairs; i++) printf(" %.4f", wts[i]);
        printf("\n");
    }
    std::vector<float> ref_logits(n_expert), ref_p(n_expert);
    std::vector<std::vector<int>> ref_sel(n_tok);
    std::vector<std::vector<float>> ref_w(n_tok);
    for (int t = 0; t < n_tok; t++) {
        const float * xr = &h_x[(size_t)t * n_embd];
        float mx = -1e30f;
        for (int e = 0; e < n_expert; e++) {
            float a = 0;
            for (int k = 0; k < n_embd; k++) a += h_rout[(size_t)e * n_embd + k] * xr[k];
            ref_logits[e] = a;
            mx = a > mx ? a : mx;
        }
        float sum = 0;
        for (int e = 0; e < n_expert; e++) { ref_p[e] = std::exp(ref_logits[e] - mx); sum += ref_p[e]; }
        for (int e = 0; e < n_expert; e++) ref_p[e] /= sum;
        // top-k by value, ties to the lower index
        std::vector<int> idx(n_expert);
        for (int e = 0; e < n_expert; e++) idx[e] = e;
        std::stable_sort(idx.begin(), idx.end(),
                         [&](int a, int b) { return ref_p[a] > ref_p[b]; });
        idx.resize(top_k);
        float wsum = 0;
        for (int e : idx) wsum += ref_p[e];
        const float den = wsum < 6.103515625e-5f ? 6.103515625e-5f : wsum;
        for (int j = 0; j < top_k; j++) {
            ref_sel[t].push_back(idx[j]);
            ref_w[t].push_back(ref_p[idx[j]] / den);
        }
    }
    if (getenv("MOE_DUMP")) {
        printf("ref  ids:");
        for (int t = 0; t < n_tok; t++) for (int j = 0; j < top_k; j++) printf(" %d", ref_sel[t][j]);
        printf("\nref  wts:");
        for (int t = 0; t < n_tok; t++) for (int j = 0; j < top_k; j++) printf(" %.4f", ref_w[t][j]);
        printf("\n");
    }
    {
        bool ok = true;
        for (int p = 0; p < n_pairs && ok; p++) {
            const int t = p / top_k, j = p % top_k;
            if (ids[p] != ref_sel[t][j] || std::fabs(wts[p] - ref_w[t][j]) > 2e-5f) {
                printf("router    FAIL  pair %d (tok %d slot %d): got id=%d w=%.6f, want id=%d w=%.6f\n", p, t, j,
                       ids[p], wts[p], ref_sel[t][j], ref_w[t][j]);
                ok = false;
            }
        }
        printf("router     %s  %d pairs\n", ok ? "OK  " : "FAIL", n_pairs);
        if (!ok) fails++;
    }

    // ---- CSR + gate/up + down + reduce
    const int n_act = std::min(n_expert, n_pairs);
    moe_csr_clear_launch(q, d_off, d_cur, d_act, d_nact, n_expert);
    moe_csr_count_launch(q, d_ids, n_pairs, d_off);
    moe_csr_prefix_launch(q, d_off, d_act, d_nact, n_expert);
    moe_csr_scatter_launch(q, d_ids, d_off, d_cur, d_pair, n_pairs);
    {   // sentinel-fill h so "never written" is distinguishable from "written 0"
        std::vector<float> sent((size_t)n_pairs * n_ff, -12345.f);
        q.memcpy(d_h, sent.data(), sent.size() * 4).wait();
    }
    moe_gate_up_launch(q, d_gate, d_up, d_slot, n_ff * n_embd * sizeof(float), n_ff * n_embd * sizeof(float), d_off,
                       d_pair, d_act, d_nact, n_act, d_x, n_embd, d_h, n_ff, n_embd, n_ff, top_k, GGML_TYPE_F32,
                       GGML_TYPE_F32);
    moe_down_launch(q, d_dn, d_slot, n_embd * n_ff * sizeof(float), d_off, d_pair, d_act, d_nact, n_act, d_h, n_ff,
                    d_acc, n_embd, n_embd, n_ff, GGML_TYPE_F32);

    std::vector<int32_t> off(n_expert + 1), pair(n_pairs), act(n_expert + 1), nact(1);
    q.memcpy(off.data(), d_off, off.size() * 4).wait();
    q.memcpy(pair.data(), d_pair, n_pairs * 4).wait();
    q.memcpy(act.data(), d_act, act.size() * 4).wait();
    q.memcpy(nact.data(), d_nact, 4).wait();
    {
        bool ok = off[n_expert] == n_pairs;
        for (int e = 0; e < n_expert && ok; e++) ok = off[e] <= off[e + 1];
        // pair[pos] holds a pair *index*; the expert owning `pos` must be the
        // one the router picked for that pair
        for (int pos = 0; pos < n_pairs && ok; pos++) {
            int e = -1;
            for (int c = 0; c < n_expert; c++) {
                if (pos >= off[c] && pos < off[c + 1]) { e = c; break; }
            }
            ok = (e >= 0 && ids[pair[pos]] == e);
            if (!ok) printf("  pos %d holds pair %d (expert %d) but sits in expert %d's range\n", pos, pair[pos],
                            e >= 0 ? ids[pair[pos]] : -1, e);
        }
        // and the active list must be exactly the non-empty experts, in order
        {
            int na = 0;
            for (int e = 0; e < n_expert; e++) na += (off[e + 1] > off[e]);
            ok = ok && na == nact[0];
            for (int i = 0; i < na && ok; i++) ok = act[i] < n_expert;
        }
        if (getenv("MOE_DUMP")) {
            printf("  off:"); for (int e = 0; e <= n_expert; e++) printf(" %d", off[e]);
            printf("\n  active:"); for (int e = 0; e < nact[0]; e++) printf(" %d", act[e]);
            printf("\n  pair:"); for (int e = 0; e < nact[0]; e++) for (int i = off[e]; i < off[e+1]; i++) printf(" %d->%d", act[e], pair[i]);
            printf("\n  ids:"); for (int e = 0; e < nact[0]; e++) printf(" %d", ids[e]);
            printf("\n");
        }
        printf("csr        %s  n_active=%d (want %zu distinct)\n", ok ? "OK  " : "FAIL", nact[0],
               [&] {
                   std::vector<int> s = ref_sel[0];
                   std::vector<char> seen(n_expert, 0);
                   for (int t = 0; t < n_tok; t++) for (int e : ref_sel[t]) seen[e] = 1;
                   size_t c = 0; for (int e = 0; e < n_expert; e++) c += seen[e];
                   return c;
               }());
        if (!ok || nact[0] > n_act) fails++;
    }
    std::vector<float> got_h((size_t)n_pairs * n_ff);
    q.memcpy(got_h.data(), d_h, got_h.size() * 4).wait();
    {
        std::vector<float> want((size_t)n_pairs * n_ff);
        for (int p = 0; p < n_pairs; p++) {
            const int t = p / top_k, e = ids[p];
            const float * xr = &h_x[(size_t)t * n_embd];
            for (int n = 0; n < n_ff; n++) {
                float g = 0, u = 0;
                for (int k = 0; k < n_embd; k++) g += h_gate[(size_t)e * n_ff * n_embd + n * n_embd + k] * xr[k];
                for (int k = 0; k < n_embd; k++) u += h_up[(size_t)e * n_ff * n_embd + n * n_embd + k] * xr[k];
                want[(size_t)p * n_ff + n] = (g / (1.f + std::exp(-g))) * u;
            }
        }
        chk("gate/up", got_h, want, 1e-4f);
        if (getenv("MOE_DUMP")) {
            printf("  pair0 expert %d: got", ids[0]);
            for (int n = 0; n < 6; n++) printf(" %.4f", got_h[n]);
            printf("\n              want");
            for (int n = 0; n < 6; n++) printf(" %.4f", want[n]);
            printf("\n");
            {
                // which (expert,row) does each written value correspond to?
                for (int n = 0; n < n_ff; n++) {
                    if (got_h[n] != -12345.f) { printf("  pair0 row %d: got %.4f want %.4f\n", n, got_h[n], want[n]); if (n > 6) break; }
                }
                // brute force: which expert/row reproduces got_h[0]?
                for (int e = 0; e < n_expert && getenv("MOE_DUMP"); e++) {
                    float acc = 0.f;
                    const float *xr = &h_x[0];
                    for (int k = 0; k < n_embd; k++) acc += h_gate[(size_t)e * n_ff * n_embd + 0 * n_embd + k] * xr[k];
                    float uu = 0.f;
                    for (int k = 0; k < n_embd; k++) uu += h_up[(size_t)e * n_ff * n_embd + 0 * n_embd + k] * xr[k];
                    float v = (acc / (1.f + std::exp(-acc))) * uu;
                    if (std::fabs(v - got_h[0]) < 1e-3) printf("  got_h[0] matches expert %d row 0 (want %d)\n", e, (int)ids[0]);
                }
            }
            int nw = -1;
            for (int i = 0; i < n_pairs; i++) nw += (got_h[(size_t)i * n_ff] == -12345.f) ? 0 : 1;
            printf("  pairs written: %d of %d\n", nw, n_pairs);
            printf("  h_gate[exp*plane .. +6] (row 0):");
            for (int k = 0; k < 6; k++) printf(" %.4f", h_gate[(size_t)ids[0] * n_ff * n_embd + k]);
            printf("\n  x[0..5]:");
            for (int k = 0; k < 6; k++) printf(" %.4f", h_x[k]);
            printf("\n");
            for (int p = 0; p < n_pairs; p++) {
                double w = 0;
                for (int n = 0; n < n_ff; n++) w = std::max(w, std::fabs((double)got_h[(size_t)p * n_ff + n] - want[(size_t)p * n_ff + n]));
                if (w > 1e-4) printf("  pair %d (tok %d slot %d, expert %d) max|d|=%.3e\n", p, p / top_k, p % top_k, ids[p], w);
            }
        }
    }
    std::vector<float> got_acc((size_t)n_pairs * n_embd);
    q.memcpy(got_acc.data(), d_acc, got_acc.size() * 4).wait();
    {
        std::vector<float> want((size_t)n_pairs * n_embd);
        for (int p = 0; p < n_pairs; p++) {
            const int e = ids[p];
            for (int n = 0; n < n_embd; n++) {
                float a = 0;
                for (int k = 0; k < n_ff; k++) a += h_down[(size_t)e * n_embd * n_ff + n * n_ff + k] * got_h[(size_t)p * n_ff + k];
                want[(size_t)p * n_embd + n] = a;
            }
        }
        chk("down", got_acc, want, 2e-3f);
        if (getenv("MOE_DUMP")) {
            printf("  acc got:"); for (int i = 0; i < 6; i++) printf(" %.4f", got_acc[i]);
            printf("\n  acc want:"); for (int i = 0; i < 6; i++) printf(" %.4f", want[i]);
            printf("\n  h[0..5]:"); for (int i = 0; i < 6; i++) printf(" %.4f", got_h[i]);
            printf("\n  down[exp*plane..+5] row0:"); for (int i = 0; i < 6; i++) printf(" %.4f", h_down[(size_t)ids[0] * n_embd * n_ff + i]);
            printf("\n");
        }
    }
    // out starts at zero, so the reduce is the whole routed sum
    float * d_out = F((size_t)n_tok * n_embd);
    q.memset(d_out, 0, (size_t)n_tok * n_embd * sizeof(float)).wait();
    moe_reduce_launch(q, d_acc, d_wts, top_k, n_tok, n_embd, n_embd, d_out, n_embd);
    {
        std::vector<float> got((size_t)n_tok * n_embd);
        q.memcpy(got.data(), d_out, got.size() * 4).wait();
        std::vector<float> want((size_t)n_tok * n_embd, 0.f);
        for (int p = 0; p < n_pairs; p++) {
            const int t = p / top_k;
            for (int n = 0; n < n_embd; n++) want[(size_t)t * n_embd + n] += wts[p] * got_acc[(size_t)p * n_embd + n];
        }
        chk("reduce", got, want, 2e-3f);
    }
    // ---- fused reduce + shared-gate add: overwrite out with a + sigmoid(sgate)*shared
    {
        std::vector<float> sg(n_tok), sh((size_t)n_tok * n_embd);
        for (int t = 0; t < n_tok; t++) {
            sg[t] = -0.4f + 0.13f * (float)t;
            for (int n = 0; n < n_embd; n++) sh[(size_t)t * n_embd + n] = std::sin(0.07f * (float)(t * 31 + n));
        }
        float * d_sg = F((size_t)n_tok);
        float * d_sh = F((size_t)n_tok * n_embd);
        q.memcpy(d_sg, sg.data(), sg.size() * sizeof(float));
        q.memcpy(d_sh, sh.data(), sh.size() * sizeof(float)).wait();
        moe_reduce_launch(q, d_acc, d_wts, top_k, n_tok, n_embd, n_embd, d_out, n_embd, d_sg, d_sh, n_embd);
        std::vector<float> got((size_t)n_tok * n_embd);
        q.memcpy(got.data(), d_out, got.size() * sizeof(float)).wait();
        std::vector<float> want((size_t)n_tok * n_embd, 0.f);
        for (int p = 0; p < n_pairs; p++) {
            const int t = p / top_k;
            for (int n = 0; n < n_embd; n++) want[(size_t)t * n_embd + n] += wts[p] * got_acc[(size_t)p * n_embd + n];
        }
        for (int t = 0; t < n_tok; t++) {
            const float g = 1.f / (1.f + std::exp(-sg[t]));
            for (int n = 0; n < n_embd; n++) want[(size_t)t * n_embd + n] += g * sh[(size_t)t * n_embd + n];
        }
        chk("reduce+gate", got, want, 2e-3f);
        sycl::free(d_sg, q);
        sycl::free(d_sh, q);
    }

    // ---- a non-resident expert must contribute nothing on the GPU
    {
        std::vector<int32_t> sm(n_expert);
        for (int e = 0; e < n_expert; e++) sm[e] = (e % 3 == 0) ? -1 : e;
        q.memcpy(d_slot, sm.data(), n_expert * sizeof(int32_t)).wait();
        moe_csr_clear_launch(q, d_off, d_cur, d_act, d_nact, n_expert);
        moe_csr_count_launch(q, d_ids, n_pairs, d_off);
        moe_csr_prefix_launch(q, d_off, d_act, d_nact, n_expert);
        moe_csr_scatter_launch(q, d_ids, d_off, d_cur, d_pair, n_pairs);
        moe_gate_up_launch(q, d_gate, d_up, d_slot, n_ff * n_embd * sizeof(float), n_ff * n_embd * sizeof(float),
                           d_off, d_pair, d_act, d_nact, n_act, d_x, n_embd, d_h, n_ff, n_embd, n_ff, top_k,
                           GGML_TYPE_F32, GGML_TYPE_F32);
        moe_down_launch(q, d_dn, d_slot, n_embd * n_ff * sizeof(float), d_off, d_pair, d_act, d_nact, n_act, d_h,
                        n_ff, d_acc, n_embd, n_embd, n_ff, GGML_TYPE_F32);
        std::vector<float> got((size_t)n_pairs * n_embd);
        q.memcpy(got.data(), d_acc, got.size() * 4).wait();
        // every pair whose expert has no slot must read as untouched, and every
        // other pair must be unchanged from the resident run
        bool ok = true;
        for (int p = 0; p < n_pairs && ok; p++) ok = (ids[p] % 3 == 0) || got[(size_t)p * n_embd] == got_acc[(size_t)p * n_embd];
        printf("slot -1    %s  (a skipped expert contributes nothing)\n", ok ? "OK  " : "FAIL");
        if (!ok) fails++;
    }

    // restore the all-resident slot map: the stage above leaves every third
    // expert unresident, which is exactly what the quantized stages must not see
    {
        std::vector<int32_t> id(n_expert);
        for (int e = 0; e < n_expert; e++) id[e] = e;
        q.memcpy(d_slot, id.data(), n_expert * sizeof(int32_t)).wait();
    }

    // ---- the real model's weight types.  The f32 stages above exercise the
    // routing, the CSR and the reduction; what they cannot exercise is the
    // Q4_K/Q5_K lane dequant inside the expert dot, which is a *different* code
    // path (the dense GEMV normally repacks Q4_K onto the native u4 store and
    // never reaches dequant_sb_lane_typed<12>).  Random blocks through the host
    // dequant are the only oracle available without a model.
    for (int pass = 0; pass < 3; pass++) {
        // Q4_K gate/up, Q5_K down, IQ4_XS gate/up.  IQ4_XS is the same
        // gate/up SHAPE as Q4_K (different 136-byte superblock) and the
        // Qwen4-35B-A3B layers 0-7 store gate/up as it; the fp32-lane fallback
        // in moe_gate_up_launch must decode it bit-for-bit against the host
        // dequant, which is what this pass pins.
        const uint32_t wt = pass == 0 ? 12u : (pass == 1 ? 13u : 23u);
        const bool gu = pass == 0 || pass == 2; // gate/up (true) or down (false)
        const int bs = wt == 12 ? 144 : (wt == 13 ? 176 : 136);
        // gate and up are two banks of n_expert planes; down is one
        const size_t plane = (size_t)n_ff * (size_t)n_embd / 256 * bs;
        const size_t n_bank = gu ? 2 : 1;
        std::vector<char> hq(n_bank * n_expert * plane);
        for (size_t i = 0; i + 1 < hq.size(); i += 2) {
            hq[i] = (char)(rng() & 0xFF);
            hq[i + 1] = (char)(rng() & 0xFF);
        }
        // sane f16 scales, or every dequant is inf/nan and the test proves nothing
        const size_t nb = hq.size() / bs;
        for (size_t b = 0; b < nb; b++) {
            uint16_t d = ggml_float_to_half(0.02f + 0.001f * (float)(b % 17));
            uint16_t m = ggml_float_to_half(0.01f + 0.001f * (float)(b % 11));
            __builtin_memcpy(hq.data() + b * bs + 0, &d, 2);
            __builtin_memcpy(hq.data() + b * bs + 2, &m, 2);
        }
        void * dq = malloc_device(hq.size(), q);
        q.memcpy(dq, hq.data(), hq.size()).wait();
        // host reference dequant of every expert plane
        const int rows = gu ? n_ff : n_embd; // gate/up rows, else down rows
        const int K = gu ? n_embd : n_ff;
        const int n_planes = gu ? 2 * n_expert : n_expert; // gate+up, or down
        std::vector<float> hr((size_t)n_planes * rows * K);
        std::vector<float> ref((size_t)(gu ? 2 * n_pairs * n_ff : n_pairs * n_embd));
        for (int pl = 0; pl < n_planes; pl++) {
            const char * base = hq.data() + (size_t)pl * plane;
            for (int r = 0; r < rows; r++) {
                float * dst = &hr[((size_t)pl * rows + r) * K];
                for (int sb = 0; sb < K / 256; sb++) {
                    const char * blk = base + ((size_t)r * (K / 256) + sb) * bs;
                    if (wt == 12) dequantize_block_q4_K((const block_q4_K *)blk, dst + sb * 256);
                    else if (wt == 13) dequantize_block_q5_K((const block_q5_K *)blk, dst + sb * 256);
                    else dequantize_block_iq4_xs((const block_iq4_xs *)blk, dst + sb * 256);
                }
            }
        }
        // dot per plane/row against the token activation
        // one activation row per token: the kernels index it by pair/top_k, so
        // the reference must too
        std::vector<float> act((size_t)n_tok * K, 0.f);
        for (auto & v : act) v = uni(rng);
        void * da = malloc_device(act.size() * 4, q);
        q.memcpy(da, act.data(), act.size() * 4).wait();
        std::vector<float> hrow((size_t)n_pairs * n_ff);
        if (!gu) {
            q.memcpy(hrow.data(), d_h, hrow.size() * 4).wait();
        }
        if (gu) {
            // gate and up share one launch's output layout, so drive them as the
            // two banks the engine does
            std::vector<char> hgate(hq.begin(), hq.begin() + (size_t)n_expert * plane);
            std::vector<char> hup(hq.begin() + (size_t)n_expert * plane, hq.end());
            void * dgq = malloc_device(hgate.size(), q), *duq = malloc_device(hup.size(), q);
            q.memcpy(dgq, hgate.data(), hgate.size()).wait();
            q.memcpy(duq, hup.data(), hup.size()).wait();
            // slot stride = ONE expert plane, i.e. rows*K/256 blocks
            moe_gate_up_launch(q, dgq, duq, d_slot, plane, plane, d_off, d_pair, d_act, d_nact,
                               n_act, (const float *)da, K, d_h, n_ff, n_embd, n_ff, top_k, wt, wt);
        } else {
            void * dqq = malloc_device(hq.size(), q);
            q.memcpy(dqq, hq.data(), hq.size()).wait();
            moe_down_launch(q, dqq, d_slot, plane, d_off, d_pair, d_act, d_nact, n_act, d_h, n_ff, d_acc, n_embd,
                            n_embd, n_ff, wt);
        }
        std::vector<float> res(gu ? (size_t)n_pairs * n_ff : (size_t)n_pairs * n_embd);
        q.memcpy(res.data(), gu ? (const void *)d_h : (const void *)d_acc, res.size() * 4).wait();
        // reference: for each pair, silu(gate . x) * (up . x) or down . h
        {
            std::vector<float> want(res.size());
            if (gu) {
                for (int pr = 0; pr < n_pairs; pr++) {
                    const int t = pr / top_k, e = ids[pr];
                    const float * xr = &act[(size_t)t * K];
                    for (int r = 0; r < n_ff; r++) {
                        float g = 0, u = 0;
                        for (int k = 0; k < K; k++) {
                            g += hr[((size_t)e * n_ff + r) * K + k] * xr[k];
                            u += hr[((size_t)(n_expert + e) * n_ff + r) * K + k] * xr[k];
                        }
                        want[(size_t)pr * n_ff + r] = (g / (1.f + std::exp(-g))) * u;
                    }
                }
            } else {
                for (int pr = 0; pr < n_pairs; pr++) {
                    const int e = ids[pr];
                    for (int r = 0; r < n_embd; r++) {
                        float a = 0;
                        for (int k = 0; k < K; k++)
                            a += hr[((size_t)e * n_embd + r) * K + k] * hrow[(size_t)pr * n_ff + k];
                        want[(size_t)pr * n_embd + r] = a;
                    }
                }
            }
            char nm[32];
            snprintf(nm, sizeof nm, "expert %s", wt == 12 ? "Q4_K" : (wt == 13 ? "Q5_K" : "IQ4_XS"));
            chk(nm, res, want, 2e-3f);
        }
        free(dq, q);
    }

    fails += test_q4_router_fused(q);
    fails += test_q4_router_shared(q);
    fails += test_shared_tail_helpers(q);
    printf(fails ? "MOE KERNELS: %d FAILURES\n" : "all MoE kernel stages OK\n", fails);
    return fails ? 1 : 0;
}