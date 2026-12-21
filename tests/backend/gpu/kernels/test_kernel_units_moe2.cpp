// Model-free unit tests for the routed-expert bank GEMVs, the grouped expert
// GEMMs, the fused u4 quantize+GEMV, the mixed Q8_0/F32 dispatch, and the KV
// checksum accessors.
//
// The banks are synthetic and the references decode the same store definition
// in scalar C++; no GGUF and no engine are involved.
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "kernels.h"
#include "common/env.h"
#include "device/device_profile.h"
#include "quant.h"
#include "w4.h"
#include "cpu_types.h"

using namespace si;
using namespace sycl;

// Mid-process PF_* flips below compare kernel geometries in one binary; make
// the device-profile env cache reload per read (test binaries only).
namespace {
struct TestEnvReloadInit {
    TestEnvReloadInit() { setenv("PF_TEST_ENV_RELOAD", "1", 1); }
};
TestEnvReloadInit g_env_reload_init;
} // namespace

static int g_fail = 0;
static void fail(const char * name, const char * what) {
    std::printf("%-34s FAIL (%s)\n", name, what);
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
    std::printf("%-34s n=%-6zu max|exp|=%.5f max|diff|=%.3e %s\n", name, got.size(), maxv, maxd, ok ? "OK" : "FAIL");
    if (!ok) g_fail++;
}
static float rnd(int i, float scale = 2.0f) {
    const unsigned h = (unsigned)(i * 2654435761u + 1013904223u);
    return ((float)((h >> 8) & 0xffff) / 32768.0f - 1.0f) * scale;
}
static float silu_(float v) { return v / (1.0f + std::exp(-v)); }
template <typename T> static T * dalloc(queue & q, size_t n) { return malloc_device<T>(n, q); }
template <typename T> static void up(queue & q, T * d, const std::vector<T> & h) {
    q.memcpy(d, h.data(), h.size() * sizeof(T)).wait();
}
template <typename T> static void dn(queue & q, std::vector<T> & h, const T * d) {
    q.memcpy(h.data(), d, h.size() * sizeof(T)).wait();
}

struct act {
    std::vector<int8_t> xq;
    std::vector<uint16_t> asa;
    std::vector<float> xs;
};
static act make_act(const std::vector<float> & x, int K) {
    const int ng = K / 32;
    act a;
    a.xq.resize((size_t)K);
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
    return a;
}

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

// ---------------------------------------------------------------------------
static void test_i8_down(queue & q) {
    const int K = 256, N = 8, ng = K / 32;
    std::vector<int8_t> w((size_t)N * K);
    std::vector<uint16_t> step((size_t)ng * N), off((size_t)ng * N);
    for (size_t i = 0; i < w.size(); i++) w[i] = (int8_t)((int)(i * 13) % 255 - 127);
    for (int g = 0; g < ng; g++) {
        for (int n = 0; n < N; n++) {
            step[(size_t)g * N + n] = ggml_float_to_half(0.002f * (float)((g + n) % 5 + 1));
            off[(size_t)g * N + n] = ggml_float_to_half(-0.0005f * (float)((g + 2 * n) % 3));
        }
    }
    std::vector<uint8_t> bank((size_t)N * K + 2 * ng * N * 2);
    std::memcpy(bank.data(), w.data(), w.size());
    std::memcpy(bank.data() + (size_t)N * K, step.data(), step.size() * 2);
    std::memcpy(bank.data() + (size_t)N * K + (size_t)ng * N * 2, off.data(), off.size() * 2);
    std::vector<float> x((size_t)K);
    for (size_t i = 0; i < x.size(); i++) x[i] = rnd((int)i + 100);
    act a = make_act(x, K);
    uint8_t * d_bank = dalloc<uint8_t>(q, bank.size());
    int32_t * d_ids = dalloc<int32_t>(q, 1);
    int8_t * d_xq = dalloc<int8_t>(q, K);
    uint16_t * d_asa = dalloc<uint16_t>(q, ng);
    float * d_xs = dalloc<float>(q, ng), *d_out = dalloc<float>(q, (size_t)N);
    up(q, d_bank, bank); up(q, d_ids, std::vector<int32_t>{0}); up(q, d_xq, a.xq); up(q, d_asa, a.asa); up(q, d_xs, a.xs);
    moe_i8_gemv_down_launch(q, d_bank, bank.size(), d_ids, 1, d_xq, d_asa, d_xs, K, N, d_out, N);
    std::vector<float> got(N), exp(N, 0.f);
    dn(q, got, d_out);
    for (int n = 0; n < N; n++) {
        double s = 0;
        for (int g = 0; g < ng; g++) {
            int32_t qd = 0;
            for (int i = 0; i < 32; i++) qd += (int32_t)w[(size_t)n * K + g * 32 + i] * a.xq[g * 32 + i];
            s += (double)ggml_half_to_float(a.asa[g]) *
                 (ggml_half_to_float(step[(size_t)g * N + n]) * qd +
                  ggml_half_to_float(off[(size_t)g * N + n]) * a.xs[g]);
        }
        exp[n] = (float)s;
    }
    check_f32("moe_i8_gemv_down_launch", got, exp, 1e-5, 1e-3);
    free(d_bank, q); free(d_ids, q); free(d_xq, q); free(d_asa, q); free(d_xs, q); free(d_out, q);
}

// ---------------------------------------------------------------------------
static void test_u4_gemv_and_grouped(queue & q) {
    const int K = 256, N = 128, ng = K / 32;
    auto blocks = make_q4k(N, K);
    w4t w;
    if (!w4_pack(12, blocks.data(), K, N, w)) return fail("w4_pack", "false");
    const size_t vb = (size_t)N * (K / 2);
    const size_t plane = vb + 2 * (size_t)ng * N * 2;
    std::vector<uint8_t> bank(plane);
    std::memcpy(bank.data(), w.vals.data(), w.vals.size());
    std::memcpy(bank.data() + vb, w.scale.data(), w.scale.size() * 2);
    std::memcpy(bank.data() + vb + (size_t)ng * N * 2, w.off.data(), w.off.size() * 2);
    std::vector<float> x((size_t)K);
    for (size_t i = 0; i < x.size(); i++) x[i] = rnd((int)i + 400);
    act a = make_act(x, K);
    uint8_t * d_bank = dalloc<uint8_t>(q, bank.size());
    int32_t * d_ids = dalloc<int32_t>(q, 1), *d_slot = dalloc<int32_t>(q, 1);
    int8_t * d_xq = dalloc<int8_t>(q, K);
    uint16_t * d_asa = dalloc<uint16_t>(q, ng);
    float * d_xs = dalloc<float>(q, ng), *d_out = dalloc<float>(q, (size_t)N), *d_outg = dalloc<float>(q, (size_t)N);
    up(q, d_bank, bank); up(q, d_ids, std::vector<int32_t>{0}); up(q, d_slot, std::vector<int32_t>{0});
    up(q, d_xq, a.xq); up(q, d_asa, a.asa); up(q, d_xs, a.xs);
    moe_u4_gemv_launch(q, d_bank, plane, d_slot, d_ids, 1, d_xq, d_asa, d_xs, K, N, d_out, N, nullptr, 0);
    std::vector<float> got(N), exp(N, 0.f);
    dn(q, got, d_out);
    for (int n = 0; n < N; n++) {
        double s = 0;
        for (int g = 0; g < ng; g++) {
            int32_t qd = 0;
            for (int i = 0; i < 32; i++) {
                const int k = g * 32 + i;
                const uint8_t by = w.vals[(size_t)n * (K / 2) + k / 2];
                const int q = (k & 1) ? (by >> 4) : (by & 0xF);
                qd += q * a.xq[k];
            }
            s += (double)ggml_half_to_float(a.asa[g]) *
                 (ggml_half_to_float(w.scale[(size_t)g * N + n]) * qd +
                  ggml_half_to_float(w.off[(size_t)g * N + n]) * a.xs[g]);
        }
        exp[n] = (float)s;
    }
    check_f32("moe_u4_gemv_launch", got, exp, 1e-5, 1e-3);

    // grouped u4: the same bank, one expert, one pair, compared with the GEMV.
    int32_t * d_off = dalloc<int32_t>(q, 2), *d_pair = dalloc<int32_t>(q, 1), *d_active = dalloc<int32_t>(q, 1),
            *d_nact = dalloc<int32_t>(q, 1);
    up(q, d_off, std::vector<int32_t>{0, 1}); up(q, d_pair, std::vector<int32_t>{0});
    up(q, d_active, std::vector<int32_t>{0}); up(q, d_nact, std::vector<int32_t>{1});
    const bool ok = moe_grp_u4_launch(q, d_bank, plane, d_off, d_pair, d_active, d_nact, 1, d_xq, d_asa, d_xs, d_outg,
                                      N, K, N, 1, nullptr, 0, /*single=*/true);
    if (!ok) {
        fail("moe_grp_u4_launch", "declined");
    } else {
        std::vector<float> gotg(N);
        dn(q, gotg, d_outg);
        check_f32("moe_grp_u4_launch", gotg, exp, 1e-5, 1e-3);
    }
    free(d_bank, q); free(d_ids, q); free(d_slot, q); free(d_xq, q); free(d_asa, q); free(d_xs, q);
    free(d_out, q); free(d_outg, q); free(d_off, q); free(d_pair, q); free(d_active, q); free(d_nact, q);
}

// ---------------------------------------------------------------------------
// The FUSED u4 GEMV: the bank holds [gate | up] per expert (N is 2*n_ff in the
// launch), pairs carry a top_k, and the slot map is either identity (the
// per-expert bank) or a permutation (the hot bank's slots).  The single-expert
// case above only exercises one projection with top_k = 0, which is why the
// fused/top_k/slot paths had no oracle.
static void test_u4_gemv_fused(queue & q) {
    const int K = 256, Nf = 64, ng = K / 32, top_k = 4, nt = 2, np = nt * top_k;
    const int N = 2 * Nf; // the fused launch width
    std::vector<w4t> wg(2), wu(2);
    for (int e = 0; e < 2; e++) {
        auto bg = make_q4k(Nf, K), bu = make_q4k(Nf, K);
        for (auto & b : bg) b.d = ggml_float_to_half(ggml_half_to_float(b.d) * (1.0f + 0.1f * (float)e));
        for (auto & b : bu) b.d = ggml_float_to_half(ggml_half_to_float(b.d) * (0.8f + 0.2f * (float)e));
        if (!w4_pack(12, bg.data(), K, Nf, wg[(size_t)e]) || !w4_pack(12, bu.data(), K, Nf, wu[(size_t)e])) {
            return fail("test_u4_gemv_fused", "w4_pack");
        }
    }
    const size_t vb = (size_t)Nf * (size_t)(K / 2);
    const size_t pl = 2 * vb + 2 * (size_t)ng * (size_t)N * 2;
    std::vector<std::vector<uint8_t>> planes(2, std::vector<uint8_t>(pl));
    for (int e = 0; e < 2; e++) {
        uint8_t * d = planes[(size_t)e].data();
        std::memcpy(d, wg[(size_t)e].vals.data(), vb);
        std::memcpy(d + vb, wu[(size_t)e].vals.data(), vb);
        for (int g = 0; g < ng; g++) {
            std::memcpy(d + 2 * vb + (size_t)g * N * 2, wg[(size_t)e].scale.data() + (size_t)g * Nf, (size_t)Nf * 2);
            std::memcpy(d + 2 * vb + (size_t)g * N * 2 + Nf, wu[(size_t)e].scale.data() + (size_t)g * Nf, (size_t)Nf * 2);
            std::memcpy(d + 2 * vb + (size_t)ng * N * 2 + (size_t)g * N * 2, wg[(size_t)e].off.data() + (size_t)g * Nf,
                        (size_t)Nf * 2);
            std::memcpy(d + 2 * vb + (size_t)ng * N * 2 + (size_t)g * N * 2 + Nf,
                        wu[(size_t)e].off.data() + (size_t)g * Nf, (size_t)Nf * 2);
        }
    }
    // Two slots holding experts {1, 0}; the map below selects which.
    std::vector<uint8_t> bank(2 * pl);
    std::memcpy(bank.data(), planes[1].data(), pl);
    std::memcpy(bank.data() + pl, planes[0].data(), pl);
    std::vector<int32_t> ids((size_t)np);
    for (int t = 0; t < nt; t++) {
        for (int r = 0; r < top_k; r++) ids[(size_t)(t * top_k + r)] = (r % 2);
    }
    std::vector<float> x((size_t)nt * K);
    for (size_t i = 0; i < x.size(); i++) x[i] = rnd((int)i + 700 + (int)(i / K) * 13);
    std::vector<int8_t> xq((size_t)nt * K);
    std::vector<uint16_t> asa((size_t)nt * ng);
    std::vector<float> xs((size_t)nt * ng);
    for (int t = 0; t < nt; t++) {
        act a = make_act(std::vector<float>(x.begin() + t * K, x.begin() + (t + 1) * K), K);
        std::memcpy(xq.data() + (size_t)t * K, a.xq.data(), (size_t)K);
        std::memcpy(asa.data() + (size_t)t * ng, a.asa.data(), (size_t)ng * 2);
        std::memcpy(xs.data() + (size_t)t * ng, a.xs.data(), (size_t)ng * sizeof(float));
    }
    uint8_t * d_bank = dalloc<uint8_t>(q, bank.size());
    int32_t * d_ids = dalloc<int32_t>(q, np);
    int8_t * d_xq = dalloc<int8_t>(q, xq.size());
    uint16_t * d_asa = dalloc<uint16_t>(q, asa.size());
    float * d_xs = dalloc<float>(q, xs.size());
    float * d_out = dalloc<float>(q, (size_t)np * N);
    up(q, d_bank, bank); up(q, d_ids, ids); up(q, d_xq, xq); up(q, d_asa, asa); up(q, d_xs, xs);

    auto ref = [&](int p, int slot) {
        const int t = p / top_k;
        std::vector<float> o((size_t)N, 0.f);
        const uint8_t * d = planes[(size_t)(slot == 0 ? 1 : 0)].data(); // slot 0 = expert 1, slot 1 = expert 0
        for (int n = 0; n < N; n++) {
            double s = 0;
            for (int g = 0; g < ng; g++) {
                int32_t qd = 0;
                for (int i = 0; i < 32; i++) {
                    const int k = g * 32 + i;
                    const uint8_t by = (n < Nf ? d : d + vb)[(size_t)(n % Nf) * (K / 2) + k / 2];
                    const int qv = (k & 1) ? (by >> 4) : (by & 0xF);
                    qd += qv * xq[(size_t)t * K + k];
                }
                const uint16_t * sc = reinterpret_cast<const uint16_t *>(d + 2 * vb);
                const uint16_t * of = sc + (size_t)ng * N;
                s += (double)ggml_half_to_float(asa[(size_t)t * ng + g]) *
                     (ggml_half_to_float(sc[(size_t)g * N + n]) * qd +
                      ggml_half_to_float(of[(size_t)g * N + n]) * xs[(size_t)t * ng + g]);
            }
            o[(size_t)n] = (float)s;
        }
        return o;
    };

    for (int use_map = 0; use_map < 2; use_map++) {
        int32_t * d_sm = nullptr;
        std::vector<int32_t> sm{0, 1};
        if (use_map) {
            sm = {1, 0};
            d_sm = dalloc<int32_t>(q, 2);
            up(q, d_sm, sm);
        }
        moe_u4_gemv_launch(q, d_bank, pl, d_sm, d_ids, np, d_xq, d_asa, d_xs, K, N, d_out, N, nullptr, top_k);
        std::vector<float> got((size_t)np * N);
        dn(q, got, d_out);
        std::vector<float> exp;
        for (int p = 0; p < np; p++) {
            const int slot = use_map ? sm[(size_t)ids[(size_t)p]] : ids[(size_t)p];
            const auto o = ref(p, slot);
            exp.insert(exp.end(), o.begin(), o.end());
        }
        check_f32(use_map ? "moe_u4_gemv_launch fused+map" : "moe_u4_gemv_launch fused", got, exp, 1e-4);
        if (use_map) sycl::free(d_sm, q);
    }
    free(d_bank, q); free(d_ids, q); free(d_xq, q); free(d_asa, q); free(d_xs, q); free(d_out, q);
}

// ---------------------------------------------------------------------------
static void test_native_down(queue & q) {
    const int K = 128, N = 5, ng = K / 32; // K whole 128-value panel for the sb form
    std::vector<block_q5_1> q5((size_t)N * ng);
    std::vector<block_q8_0> q8((size_t)N * ng);
    for (size_t j = 0; j < q5.size(); j++) {
        q5[j].d = ggml_float_to_half(0.002f * (float)((j % 7) + 1));
        q5[j].m = ggml_float_to_half(-0.01f * (float)((j % 5) + 1));
        uint32_t qh = (uint32_t)(j * 2654435761u);
        std::memcpy(q5[j].qh, &qh, 4);
        for (int i = 0; i < 16; i++) q5[j].qs[i] = (uint8_t)((j * 37 + i * 19) & 0xFF);
        q8[j].d = ggml_float_to_half(0.004f * (float)((j % 9) + 1));
        for (int i = 0; i < 32; i++) q8[j].qs[i] = (int8_t)((int)((j * 29 + i * 7) % 255) - 127);
    }
    std::vector<float> x((size_t)K);
    for (size_t i = 0; i < x.size(); i++) x[i] = rnd((int)i + 900);
    act a = make_act(x, K);
    int32_t * d_off = dalloc<int32_t>(q, 2), *d_pair = dalloc<int32_t>(q, 1), *d_act = dalloc<int32_t>(q, 1),
            *d_nact = dalloc<int32_t>(q, 1), *d_smap = dalloc<int32_t>(q, 1);
    up(q, d_off, std::vector<int32_t>{0, 1}); up(q, d_pair, std::vector<int32_t>{0});
    up(q, d_act, std::vector<int32_t>{0}); up(q, d_nact, std::vector<int32_t>{1}); up(q, d_smap, std::vector<int32_t>{0});
    int8_t * d_xq = dalloc<int8_t>(q, K);
    uint16_t * d_asa = dalloc<uint16_t>(q, ng);
    float * d_xs = dalloc<float>(q, ng), *d_acc = dalloc<float>(q, (size_t)N);
    up(q, d_xq, a.xq); up(q, d_asa, a.asa); up(q, d_xs, a.xs);

    // raw Q5_1
    std::vector<uint8_t> bank5((size_t)N * ng * sizeof(block_q5_1));
    std::memcpy(bank5.data(), q5.data(), bank5.size());
    uint8_t * d_b5 = dalloc<uint8_t>(q, bank5.size());
    up(q, d_b5, bank5);
    moe_down_q5_1_launch(q, d_b5, d_smap, bank5.size(), d_off, d_pair, d_act, d_nact, 1, 1, 1, d_xq, d_asa, d_xs,
                         d_acc, N, N, K);
    std::vector<float> g5(N), e5(N, 0.f);
    dn(q, g5, d_acc);
    for (int n = 0; n < N; n++) {
        double s = 0;
        for (int g = 0; g < ng; g++) {
            const block_q5_1 & b = q5[(size_t)n * ng + g];
            int32_t qd = 0, xs = 0;
            for (int i = 0; i < 32; i++) {
                const int lo = (b.qs[i % 16] >> (4 * (i / 16))) & 0xF;
                const int hi = (b.qh[i / 8] >> (i % 8)) & 1;
                qd += (lo | (hi << 4)) * a.xq[g * 32 + i];
                xs += a.xq[g * 32 + i];
            }
            s += (double)ggml_half_to_float(a.asa[g]) *
                 (ggml_half_to_float(b.d) * qd + ggml_half_to_float(b.m) * xs);
        }
        e5[n] = (float)s;
    }
    check_f32("moe_down_q5_1_launch", g5, e5, 1e-5, 1e-3);

    // panel repack: same numbers by contract
    std::vector<uint8_t> packed((size_t)N * (ng / 4) * 96);
    q5_1_sb_pack(q5.data(), K, N, 1, packed.data());
    uint8_t * d_bp = dalloc<uint8_t>(q, packed.size());
    up(q, d_bp, packed);
    moe_down_q5_1_sb_launch(q, d_bp, d_smap, packed.size(), d_off, d_pair, d_act, d_nact, 1, 1, 1, d_xq, d_asa, d_xs,
                            d_acc, N, N, K);
    std::vector<float> gp(N);
    dn(q, gp, d_acc);
    check_f32("moe_down_q5_1_sb_launch", gp, e5, 1e-5, 1e-3);

    // Q8_0
    std::vector<uint8_t> bank8((size_t)N * ng * sizeof(block_q8_0));
    std::memcpy(bank8.data(), q8.data(), bank8.size());
    uint8_t * d_b8 = dalloc<uint8_t>(q, bank8.size());
    up(q, d_b8, bank8);
    moe_down_q8_0_launch(q, d_b8, d_smap, bank8.size(), d_off, d_pair, d_act, d_nact, 1, 1, 1, d_xq, d_asa, d_xs,
                         d_acc, N, N, K);
    std::vector<float> g8(N), e8(N, 0.f);
    dn(q, g8, d_acc);
    for (int n = 0; n < N; n++) {
        double s = 0;
        for (int g = 0; g < ng; g++) {
            const block_q8_0 & b = q8[(size_t)n * ng + g];
            int32_t qd = 0;
            for (int i = 0; i < 32; i++) qd += (int32_t)b.qs[i] * a.xq[g * 32 + i];
            s += (double)ggml_half_to_float(a.asa[g]) * ggml_half_to_float(b.d) * qd;
        }
        e8[n] = (float)s;
    }
    check_f32("moe_down_q8_0_launch", g8, e8, 1e-5, 1e-3);

    free(d_off, q); free(d_pair, q); free(d_act, q); free(d_nact, q); free(d_smap, q);
    free(d_xq, q); free(d_asa, q); free(d_xs, q); free(d_acc, q); free(d_b5, q); free(d_bp, q); free(d_b8, q);
}

// ---------------------------------------------------------------------------
// PF_MOE_DOWN_HOIST: the decode grouped-down fast path hoists the superblock
// qs/ql/qh words out of the eight-group loop.  It must be bit-identical to the
// baseline operands (same per-lane fma order) for both Q5_K and Q6_K down, and
// match the scalar dequant reference.
static void test_grouped_down_hoist(queue & q) {
    const int K = 256, N = 32, n_expert = 1, n_pairs = 1, ng = K / 32;
    const int nsb = K / 256;
    std::vector<float> x((size_t)K);
    for (size_t i = 0; i < x.size(); i++) x[i] = rnd((int)i + 1700);
    act a = make_act(x, K);
    int32_t * d_off = dalloc<int32_t>(q, 2), *d_pair = dalloc<int32_t>(q, 1), *d_act = dalloc<int32_t>(q, 1),
            *d_nact = dalloc<int32_t>(q, 1), *d_smap = dalloc<int32_t>(q, n_expert);
    up(q, d_off, std::vector<int32_t>{0, 1});
    up(q, d_pair, std::vector<int32_t>{0});
    up(q, d_act, std::vector<int32_t>{0});
    up(q, d_nact, std::vector<int32_t>{1});
    up(q, d_smap, std::vector<int32_t>{0});
    int8_t * d_xq = dalloc<int8_t>(q, K);
    uint16_t * d_asa = dalloc<uint16_t>(q, ng);
    float * d_xs = dalloc<float>(q, ng);
    up(q, d_xq, a.xq); up(q, d_asa, a.asa); up(q, d_xs, a.xs);
    float * d_acc0 = dalloc<float>(q, N), *d_acc1 = dalloc<float>(q, N);

    // Q5_K (type 13)
    {
        std::vector<block_q5_K> blk((size_t)N * nsb);
        for (size_t i = 0; i < blk.size(); i++) {
            blk[i].d = ggml_float_to_half(0.004f * (float)((i % 5) + 1));
            blk[i].dmin = ggml_float_to_half(0.001f * (float)((i % 3) + 1));
            for (int j = 0; j < K_SCALE_SIZE; j++) blk[i].scales[j] = (uint8_t)(0x11 + 7 * j + i);
            for (int j = 0; j < QK_K / 8; j++) blk[i].qh[j] = (uint8_t)((i * 29 + j * 7) & 0xFF);
            for (int j = 0; j < QK_K / 2; j++) blk[i].qs[j] = (uint8_t)((i * 37 + j * 11) & 0xFF);
        }
        const size_t plane = blk.size() * sizeof(block_q5_K);
        uint8_t * d_bank = dalloc<uint8_t>(q, plane);
        up(q, d_bank, std::vector<uint8_t>((const uint8_t *)blk.data(), (const uint8_t *)blk.data() + plane));
        setenv("PF_MOE_DOWN_HOIST", "0", 1);
        up(q, d_acc0, std::vector<float>(N, -7.f)); up(q, d_acc1, std::vector<float>(N, -7.f));
        const bool ok0 = moe_grp_down_launch(q, d_bank, d_smap, plane, d_off, d_pair, d_act, d_nact, 1, n_expert,
                                             n_pairs, d_xq, d_asa, d_xs, d_acc0, N, N, K, 13, true, 1);
        setenv("PF_MOE_DOWN_HOIST", "1", 1);
        const bool ok1 = moe_grp_down_launch(q, d_bank, d_smap, plane, d_off, d_pair, d_act, d_nact, 1, n_expert,
                                             n_pairs, d_xq, d_asa, d_xs, d_acc1, N, N, K, 13, true, 1);
        unsetenv("PF_MOE_DOWN_HOIST");
        std::vector<float> g0(N), g1(N);
        dn(q, g0, d_acc0); dn(q, g1, d_acc1);
        const bool eq = g0.size() == g1.size() && std::memcmp(g0.data(), g1.data(), N * 4) == 0;
        std::vector<float> w((size_t)N * K), exp(N, 0.f);
        for (int n = 0; n < N; n++) {
            dequantize_block_q5_K(&blk[(size_t)n * nsb], w.data() + (size_t)n * K);
            double s = 0;
            for (int k = 0; k < K; k++) {
                s += (double)w[(size_t)n * K + k] * (double)a.xq[k] *
                     (double)ggml_half_to_float(a.asa[(size_t)k / 32]);
            }
            exp[n] = (float)s;
        }
        bool orok = true;
        for (int n = 0; n < N; n++) orok = orok && std::fabs(g1[n] - exp[n]) <= 2e-3f * std::max(1.f, std::fabs(exp[n]));
        printf("grouped Q5_K down hoist %s (launch=%d/%d)\n", ok0 && ok1 && eq && orok ? "OK (bit-exact)" : "FAIL",
               (int)ok0, (int)ok1);
        if (!(ok0 && ok1 && eq && orok)) g_fail++;
        free(d_bank, q);
    }
    // Q6_K (type 14)
    {
        std::vector<block_q6_K> blk((size_t)N * nsb);
        for (size_t i = 0; i < blk.size(); i++) {
            blk[i].d = ggml_float_to_half(0.003f * (float)((i % 4) + 1));
            for (int j = 0; j < QK_K / 2; j++) blk[i].ql[j] = (uint8_t)((i * 41 + j * 13) & 0xFF);
            for (int j = 0; j < QK_K / 4; j++) blk[i].qh[j] = (uint8_t)((i * 17 + j * 5) & 0xFF);
            for (int j = 0; j < QK_K / 16; j++) blk[i].scales[j] = (int8_t)((int)((i + j) % 9) - 4);
        }
        const size_t plane = blk.size() * sizeof(block_q6_K);
        uint8_t * d_bank = dalloc<uint8_t>(q, plane);
        up(q, d_bank, std::vector<uint8_t>((const uint8_t *)blk.data(), (const uint8_t *)blk.data() + plane));
        setenv("PF_MOE_DOWN_HOIST", "0", 1);
        up(q, d_acc0, std::vector<float>(N, -7.f)); up(q, d_acc1, std::vector<float>(N, -7.f));
        const bool ok0 = moe_grp_down_launch(q, d_bank, d_smap, plane, d_off, d_pair, d_act, d_nact, 1, n_expert,
                                             n_pairs, d_xq, d_asa, d_xs, d_acc0, N, N, K, 14, true, 1);
        setenv("PF_MOE_DOWN_HOIST", "1", 1);
        const bool ok1 = moe_grp_down_launch(q, d_bank, d_smap, plane, d_off, d_pair, d_act, d_nact, 1, n_expert,
                                             n_pairs, d_xq, d_asa, d_xs, d_acc1, N, N, K, 14, true, 1);
        unsetenv("PF_MOE_DOWN_HOIST");
        std::vector<float> g0(N), g1(N);
        dn(q, g0, d_acc0); dn(q, g1, d_acc1);
        const bool eq = std::memcmp(g0.data(), g1.data(), N * 4) == 0;
        std::vector<float> w((size_t)N * K), exp(N, 0.f);
        for (int n = 0; n < N; n++) {
            dequantize_block_q6_K(&blk[(size_t)n * nsb], w.data() + (size_t)n * K);
            double s = 0;
            for (int k = 0; k < K; k++) {
                s += (double)w[(size_t)n * K + k] * (double)a.xq[k] *
                     (double)ggml_half_to_float(a.asa[(size_t)k / 32]);
            }
            exp[n] = (float)s;
        }
        bool orok = true;
        for (int n = 0; n < N; n++) orok = orok && std::fabs(g1[n] - exp[n]) <= 2e-3f * std::max(1.f, std::fabs(exp[n]));
        printf("grouped Q6_K down hoist %s (launch=%d/%d)\n", ok0 && ok1 && eq && orok ? "OK (bit-exact)" : "FAIL",
               (int)ok0, (int)ok1);
        if (!(ok0 && ok1 && eq && orok)) g_fail++;
        free(d_bank, q);
    }
    free(d_off, q); free(d_pair, q); free(d_act, q); free(d_nact, q); free(d_smap, q);
    free(d_xq, q); free(d_asa, q); free(d_xs, q); free(d_acc0, q); free(d_acc1, q);
}

// ---------------------------------------------------------------------------
static void test_grouped_gate_up(queue & q) {
    const int K = 256, N = 64; // one superblock per row, N a whole tile
    const size_t row_bytes = quant_row_bytes(12, K);
    auto g = make_q4k(N, K), u = make_q4k(N, K);
    for (size_t i = 0; i < u.size(); i++) u[i].d = ggml_float_to_half(0.006f * (float)((i % 4) + 1));
    std::vector<float> x((size_t)K);
    for (size_t i = 0; i < x.size(); i++) x[i] = rnd((int)i + 1200);
    act a = make_act(x, K);
    uint8_t * d_g = dalloc<uint8_t>(q, g.size() * sizeof(block_q4_K));
    uint8_t * d_u = dalloc<uint8_t>(q, u.size() * sizeof(block_q4_K));
    q.memcpy(d_g, g.data(), g.size() * sizeof(block_q4_K)).wait();
    q.memcpy(d_u, u.data(), u.size() * sizeof(block_q4_K)).wait();
    int32_t * d_off = dalloc<int32_t>(q, 2), *d_pair = dalloc<int32_t>(q, 1), *d_act = dalloc<int32_t>(q, 1),
            *d_nact = dalloc<int32_t>(q, 1), *d_smap = dalloc<int32_t>(q, 1);
    up(q, d_off, std::vector<int32_t>{0, 1}); up(q, d_pair, std::vector<int32_t>{0});
    up(q, d_act, std::vector<int32_t>{0}); up(q, d_nact, std::vector<int32_t>{1}); up(q, d_smap, std::vector<int32_t>{0});
    int8_t * d_xq = dalloc<int8_t>(q, K);
    uint16_t * d_asa = dalloc<uint16_t>(q, K / 32);
    float * d_xs = dalloc<float>(q, K / 32);
    up(q, d_xq, a.xq); up(q, d_asa, a.asa); up(q, d_xs, a.xs);
    const size_t plane = (size_t)N * row_bytes;
    float * d_h = dalloc<float>(q, (size_t)N);
    const bool ok = moe_grp_gate_up_launch(q, d_g, d_u, d_smap, plane, plane, d_off, d_pair, d_act, d_nact, 1, 1, 1,
                                           d_xq, d_asa, d_xs, d_h, N, K, N, 1, 12, 12, true);
    if (!ok) {
        fail("moe_grp_gate_up_launch", "declined (needs a profile/type it accepts)");
    } else {
        std::vector<float> gh(N), eh(N);
        dn(q, gh, d_h);
        std::vector<float> wr(K);
        for (int n = 0; n < N; n++) {
            dequantize_row(12, (const char *)g.data() + (size_t)n * row_bytes, wr.data(), K);
            double gd = 0;
            for (int k = 0; k < K; k++) gd += (double)wr[k] * ggml_half_to_float(a.asa[k / 32]) * a.xq[k];
            dequantize_row(12, (const char *)u.data() + (size_t)n * row_bytes, wr.data(), K);
            double ud = 0;
            for (int k = 0; k < K; k++) ud += (double)wr[k] * ggml_half_to_float(a.asa[k / 32]) * a.xq[k];
            eh[n] = silu_((float)gd) * (float)ud;
        }
        check_f32("moe_grp_gate_up_launch", gh, eh, 1e-4, 1e-3);
    }
    free(d_g, q); free(d_u, q); free(d_off, q); free(d_pair, q); free(d_act, q); free(d_nact, q); free(d_smap, q);
    free(d_xq, q); free(d_asa, q); free(d_xs, q); free(d_h, q);
}

// IQ4_XS gate/up: the grouped dp4a now handles the SIGNED kvalues_iq4nl codebook
// (dp4a_s8s8, dmin=0).  Qwen4-35B-A3B layers 0-7 store gate/up as IQ4_XS; before
// this path they used the fp32-lane fallback.  The oracle dequantizes with
// quant.h's own dequantize_block_iq4_xs and dots in double.
static std::vector<block_iq4_xs> make_iq4xs(int N, int K) {
    std::vector<block_iq4_xs> b((size_t)N * (K / 256));
    std::mt19937 rng(424242);
    for (size_t n = 0; n < b.size(); n++) {
        b[n].d = ggml_float_to_half(0.004f * (float)((n % 5) + 1));
        b[n].scales_h = (uint16_t)(rng() & 0xFFFF);
        for (int i = 0; i < QK_K / 64; i++) b[n].scales_l[i] = (uint8_t)(rng() & 0xFF);
        for (int i = 0; i < QK_K / 2; i++) b[n].qs[i] = (uint8_t)(rng() & 0xFF);
    }
    return b;
}

// ---------------------------------------------------------------------------
// Grouped cb4 (IQ4_XS) gate/up over the codebook bank: pack through cb4_pack,
// build the u4-style plane (idx + f16 scale + a zero off plane), run the kernel
// and compare to a scalar reference that dequantizes the codebook itself.
static void test_cb4_grouped(queue & q) {
    const int K = 256, N = 128, ng = K / 32;
    auto blocks = make_iq4xs(N, K);
    cb4t cb;
    if (!cb4_pack(23, blocks.data(), K, N, cb)) return fail("cb4_pack", "false");
    const size_t vb = (size_t)N * (K / 2);
    const size_t plane = vb + 2 * (size_t)ng * N * 2;
    std::vector<uint8_t> bank(plane, 0);
    std::memcpy(bank.data(), cb.idx.data(), cb.idx.size());
    std::memcpy(bank.data() + vb, cb.scale.data(), cb.scale.size() * 2);
    // off plane stays 0 (IQ4_XS has no additive constant - the codebook is signed).
    std::vector<float> x((size_t)K);
    for (size_t i = 0; i < x.size(); i++) x[i] = rnd((int)i + 900);
    act a = make_act(x, K);
    uint8_t * d_bank = dalloc<uint8_t>(q, bank.size());
    int8_t * d_xq = dalloc<int8_t>(q, K);
    uint16_t * d_asa = dalloc<uint16_t>(q, ng);
    float * d_xs = dalloc<float>(q, ng), * d_out = dalloc<float>(q, (size_t)N);
    up(q, d_bank, bank); up(q, d_xq, a.xq); up(q, d_asa, a.asa); up(q, d_xs, a.xs);
    int32_t * d_off = dalloc<int32_t>(q, 2), *d_pair = dalloc<int32_t>(q, 1), *d_active = dalloc<int32_t>(q, 1),
            *d_nact = dalloc<int32_t>(q, 1);
    up(q, d_off, std::vector<int32_t>{0, 1}); up(q, d_pair, std::vector<int32_t>{0});
    up(q, d_active, std::vector<int32_t>{0}); up(q, d_nact, std::vector<int32_t>{1});
    const bool ok = moe_grp_cb4_launch(q, d_bank, plane, d_off, d_pair, d_active, d_nact, 1, d_xq, d_asa, d_xs,
                                       d_out, N, K, N, 1, nullptr, 0, /*single=*/true);
    if (!ok) {
        fail("moe_grp_cb4_launch", "declined");
    } else {
        std::vector<float> got(N), exp(N, 0.f);
        dn(q, got, d_out);
        for (int n = 0; n < N; n++) {
            double s = 0;
            for (int g = 0; g < ng; g++) {
                int32_t qd = 0;
                for (int i = 0; i < 32; i++) {
                    const int k = g * 32 + i;
                    const uint8_t by = cb.idx[(size_t)n * (K / 2) + k / 2];
                    const int q = (k & 1) ? (by >> 4) : (by & 0xF);
                    qd += (int32_t)kvalues_iq4nl[q] * a.xq[k];
                }
                s += (double)ggml_half_to_float(a.asa[g]) * (ggml_half_to_float(cb.scale[(size_t)g * N + n]) *
                                                             (double)qd);
            }
            exp[n] = (float)s;
        }
        check_f32("moe_grp_cb4_launch", got, exp, 1e-5, 1e-3);
        // decode GEMV (M=1) over the same plane: ids={0}, top_k=1, no slot map.
        int32_t * d_ids = dalloc<int32_t>(q, 1);
        float * d_out2 = dalloc<float>(q, (size_t)N);
        up(q, d_ids, std::vector<int32_t>{0});
        moe_cb4_gemv_launch(q, d_bank, plane, nullptr, d_ids, 1, d_xq, d_asa, d_xs, K, N, d_out2, N, nullptr, 1);
        std::vector<float> got2(N);
        dn(q, got2, d_out2);
        check_f32("moe_cb4_gemv_launch", got2, exp, 1e-5, 1e-3);
        free(d_ids, q); free(d_out2, q);
    }
    free(d_bank, q); free(d_xq, q); free(d_asa, q); free(d_xs, q); free(d_out, q);
    free(d_off, q); free(d_pair, q); free(d_active, q); free(d_nact, q);
}

static void test_grouped_gate_up_iq4xs(queue & q) {
    const int K = 256, N = 64;
    const size_t row_bytes = quant_row_bytes(23, K);
    auto g = make_iq4xs(N, K), u = make_iq4xs(N, K);
    std::vector<float> x((size_t)K);
    for (size_t i = 0; i < x.size(); i++) x[i] = rnd((int)i + 3300);
    act a = make_act(x, K);
    uint8_t * d_g = dalloc<uint8_t>(q, g.size() * sizeof(block_iq4_xs));
    uint8_t * d_u = dalloc<uint8_t>(q, u.size() * sizeof(block_iq4_xs));
    q.memcpy(d_g, g.data(), g.size() * sizeof(block_iq4_xs)).wait();
    q.memcpy(d_u, u.data(), u.size() * sizeof(block_iq4_xs)).wait();
    int32_t * d_off = dalloc<int32_t>(q, 2), *d_pair = dalloc<int32_t>(q, 1), *d_act = dalloc<int32_t>(q, 1),
            *d_nact = dalloc<int32_t>(q, 1), *d_smap = dalloc<int32_t>(q, 1);
    up(q, d_off, std::vector<int32_t>{0, 1}); up(q, d_pair, std::vector<int32_t>{0});
    up(q, d_act, std::vector<int32_t>{0}); up(q, d_nact, std::vector<int32_t>{1}); up(q, d_smap, std::vector<int32_t>{0});
    int8_t * d_xq = dalloc<int8_t>(q, K);
    uint16_t * d_asa = dalloc<uint16_t>(q, K / 32);
    float * d_xs = dalloc<float>(q, K / 32);
    up(q, d_xq, a.xq); up(q, d_asa, a.asa); up(q, d_xs, a.xs);
    const size_t plane = (size_t)N * row_bytes;
    float * d_h = dalloc<float>(q, (size_t)N);
    const bool ok = moe_grp_gate_up_launch(q, d_g, d_u, d_smap, plane, plane, d_off, d_pair, d_act, d_nact, 1, 1, 1,
                                           d_xq, d_asa, d_xs, d_h, N, K, N, 1, 23, 23, false);
    if (!ok) {
        fail("moe_grp_gate_up_launch IQ4_XS", "declined (type 23 not dispatched)");
    } else {
        std::vector<float> gh(N), eh(N);
        dn(q, gh, d_h);
        std::vector<float> wr(K);
        for (int n = 0; n < N; n++) {
            dequantize_row(23, (const char *)g.data() + (size_t)n * row_bytes, wr.data(), K);
            double gd = 0;
            for (int k = 0; k < K; k++) gd += (double)wr[k] * ggml_half_to_float(a.asa[k / 32]) * a.xq[k];
            dequantize_row(23, (const char *)u.data() + (size_t)n * row_bytes, wr.data(), K);
            double ud = 0;
            for (int k = 0; k < K; k++) ud += (double)wr[k] * ggml_half_to_float(a.asa[k / 32]) * a.xq[k];
            eh[n] = silu_((float)gd) * (float)ud;
        }
        check_f32("moe_grp_gate_up_launch IQ4_XS", gh, eh, 1e-4, 1e-3);
    }
    free(d_g, q); free(d_u, q); free(d_off, q); free(d_pair, q); free(d_act, q); free(d_nact, q); free(d_smap, q);
    free(d_xq, q); free(d_asa, q); free(d_xs, q); free(d_h, q);
}

// ---------------------------------------------------------------------------
// Fused routed gate/up + silu + quantization (PF_Q4_FUSE_GUQ): compare the
// single launch against the two-launch path (moe_u4_gemv_launch /
// moe_cb4_gemv_launch followed by moe_silu_quant_fused_launch) bit for bit,
// including the slot-map / non-resident-slot cases and both the nibble and
// IQ4_XS codebook planes.
static void test_fused_gateup_siluq(queue & q) {
    const int K = 256, Nf = 64, ng = K / 32, top_k = 4, nt = 2, np = nt * top_k;
    const int N = 2 * Nf;
    const int ng_h = Nf / 32;
    std::vector<w4t> wg(2), wu(2);
    for (int e = 0; e < 2; e++) {
        auto bg = make_q4k(Nf, K), bu = make_q4k(Nf, K);
        for (auto & b : bg) b.d = ggml_float_to_half(ggml_half_to_float(b.d) * (1.0f + 0.1f * (float)e));
        for (auto & b : bu) b.d = ggml_float_to_half(ggml_half_to_float(b.d) * (0.8f + 0.2f * (float)e));
        if (!w4_pack(12, bg.data(), K, Nf, wg[(size_t)e]) || !w4_pack(12, bu.data(), K, Nf, wu[(size_t)e])) {
            return fail("test_fused_gateup_siluq", "w4_pack");
        }
    }
    const size_t vbh = (size_t)Nf * (size_t)(K / 2);
    const size_t pl = 2 * vbh + 2 * (size_t)ng * (size_t)N * 2;
    std::vector<std::vector<uint8_t>> planes(2, std::vector<uint8_t>(pl, 0));
    for (int e = 0; e < 2; e++) {
        uint8_t * d = planes[(size_t)e].data();
        std::memcpy(d, wg[(size_t)e].vals.data(), vbh);
        std::memcpy(d + vbh, wu[(size_t)e].vals.data(), vbh);
        uint16_t * sc = reinterpret_cast<uint16_t *>(d + 2 * vbh);
        uint16_t * of = sc + (size_t)ng * N;
        for (int g = 0; g < ng; g++) {
            std::memcpy(sc + (size_t)g * N, wg[(size_t)e].scale.data() + (size_t)g * Nf, (size_t)Nf * 2);
            std::memcpy(sc + (size_t)g * N + Nf, wu[(size_t)e].scale.data() + (size_t)g * Nf, (size_t)Nf * 2);
            std::memcpy(of + (size_t)g * N, wg[(size_t)e].off.data() + (size_t)g * Nf, (size_t)Nf * 2);
            std::memcpy(of + (size_t)g * N + Nf, wu[(size_t)e].off.data() + (size_t)g * Nf, (size_t)Nf * 2);
        }
    }
    std::vector<int32_t> ids((size_t)np);
    for (int t = 0; t < nt; t++) {
        for (int r = 0; r < top_k; r++) ids[(size_t)(t * top_k + r)] = (r % 2);
    }
    std::vector<float> x((size_t)nt * K);
    for (size_t i = 0; i < x.size(); i++) x[i] = rnd((int)i + 1700 + (int)(i / K) * 17);
    std::vector<int8_t> xq((size_t)nt * K);
    std::vector<uint16_t> asa((size_t)nt * ng);
    std::vector<float> xs((size_t)nt * ng);
    for (int t = 0; t < nt; t++) {
        act a = make_act(std::vector<float>(x.begin() + t * K, x.begin() + (t + 1) * K), K);
        std::memcpy(xq.data() + (size_t)t * K, a.xq.data(), (size_t)K);
        std::memcpy(asa.data() + (size_t)t * ng, a.asa.data(), (size_t)ng * 2);
        std::memcpy(xs.data() + (size_t)t * ng, a.xs.data(), (size_t)ng * sizeof(float));
    }
    uint8_t * d_bank = dalloc<uint8_t>(q, 2 * pl);
    int32_t * d_ids = dalloc<int32_t>(q, np);
    int32_t * d_pair = dalloc<int32_t>(q, np);
    up(q, d_pair, std::vector<int32_t>{0, 2, 4, 6, 1, 3, 5, 7});
    int8_t * d_xq = dalloc<int8_t>(q, xq.size());
    uint16_t * d_asa = dalloc<uint16_t>(q, asa.size());
    float * d_xs = dalloc<float>(q, xs.size());
    q.memcpy(d_bank, planes[0].data(), pl);
    q.memcpy(d_bank + pl, planes[1].data(), pl);
    up(q, d_ids, ids); up(q, d_xq, xq); up(q, d_asa, asa); up(q, d_xs, xs);
    float * d_gu = dalloc<float>(q, (size_t)np * N);
    float * d_rh = dalloc<float>(q, (size_t)np * Nf), *d_fh = dalloc<float>(q, (size_t)np * Nf);
    int8_t * d_rxq = dalloc<int8_t>(q, (size_t)np * Nf), *d_fxq = dalloc<int8_t>(q, (size_t)np * Nf);
    uint16_t * d_rasa = dalloc<uint16_t>(q, (size_t)np * ng_h), *d_fasa = dalloc<uint16_t>(q, (size_t)np * ng_h);
    float * d_rxs = dalloc<float>(q, (size_t)np * ng_h), *d_fxs = dalloc<float>(q, (size_t)np * ng_h);
    auto same_bytes = [](const auto & a, const auto & b) {
        return a.size() == b.size() &&
               std::memcmp((const void *)a.data(), (const void *)b.data(), a.size() * sizeof(a[0])) == 0;
    };
    for (int wg_sel = 0; wg_sel < 2; wg_sel++) {
        setenv("PF_Q4_GUQ_WG", wg_sel ? "1024" : "512", 1);
        for (int use_map = 0; use_map < 2; use_map++) {
        int32_t * d_sm = nullptr;
        if (use_map) {
            // slot 0 -> 1 and expert 1 non-resident: exercises the slot map
            // and the zero contribution for a skipped expert.
            d_sm = dalloc<int32_t>(q, 2);
            up(q, d_sm, std::vector<int32_t>{1, -1});
        }
        moe_u4_gemv_launch(q, d_bank, pl, d_sm, d_ids, np, d_xq, d_asa, d_xs, K, N, d_gu, N, nullptr, top_k);
        moe_silu_quant_fused_launch(q, d_gu, np, Nf, d_rh, Nf, d_rxq, d_rasa, d_rxs);
        const bool launched = moe_u4_gateup_siluq_launch(q, d_bank, pl, d_sm, d_ids, np, d_xq, d_asa, d_xs, K, Nf,
                                                         d_fxq, d_fasa, d_fxs, d_fh, Nf, top_k);
        std::vector<float> rh((size_t)np * Nf), fh((size_t)np * Nf);
        std::vector<int8_t> rxq((size_t)np * Nf), fxq((size_t)np * Nf);
        std::vector<uint16_t> rasa((size_t)np * ng_h), fasa((size_t)np * ng_h);
        std::vector<float> rxs((size_t)np * ng_h), fxs((size_t)np * ng_h);
        dn(q, rh, d_rh); dn(q, fh, d_fh);
        dn(q, rxq, d_rxq); dn(q, fxq, d_fxq);
        dn(q, rasa, d_rasa); dn(q, fasa, d_fasa);
        dn(q, rxs, d_rxs); dn(q, fxs, d_fxs);
        const bool ok = launched && same_bytes(rxq, fxq) && same_bytes(rasa, fasa) && same_bytes(rxs, fxs) &&
                        same_bytes(rh, fh);
        char glabel[64];
        std::snprintf(glabel, sizeof(glabel), "%s wg%d",
                      use_map ? "moe_u4_gateup_siluq_launch map" : "moe_u4_gateup_siluq_launch",
                      wg_sel ? 1024 : 512);
        std::printf("%-38s %s\n", glabel, ok ? "OK (bit-exact)" : "FAIL");
        if (!ok) g_fail++;
        // The f32 hidden destination is optional; null must leave the quantized
        // tile bit-identical (decode skips the A.h write).
        if (!use_map) {
            const std::vector<int8_t> zxq((size_t)np * Nf, 0x5a);
            const std::vector<uint16_t> zasa((size_t)np * ng_h, 0x5a5a);
            const std::vector<float> zxs((size_t)np * ng_h, -7.f);
            up(q, d_fxq, zxq); up(q, d_fasa, zasa); up(q, d_fxs, zxs);
            const bool launched_null = moe_u4_gateup_siluq_launch(
                    q, d_bank, pl, d_sm, d_ids, np, d_xq, d_asa, d_xs, K, Nf, d_fxq, d_fasa, d_fxs, nullptr,
                    Nf, top_k);
            dn(q, fxq, d_fxq); dn(q, fasa, d_fasa); dn(q, fxs, d_fxs);
            const bool okn = launched_null && same_bytes(rxq, fxq) && same_bytes(rasa, fasa) &&
                             same_bytes(rxs, fxs);
            std::snprintf(glabel, sizeof(glabel), "moe_u4_gateup_siluq_launch null-h wg%d",
                          wg_sel ? 1024 : 512);
            std::printf("%-38s %s\n", glabel, okn ? "OK (bit-exact)" : "FAIL");
            if (!okn) g_fail++;
        }
        // Ordered (CSR pair-order) launcher: same per-pair arithmetic, so the
        // quantized rows and hidden values must be bit-identical to the
        // token-major launch just checked.
        {
            const bool launched_ord = moe_u4_gateup_siluq_ord_launch(
                    q, d_bank, pl, d_sm, d_ids, d_pair, np, d_xq, d_asa, d_xs, K, Nf, d_fxq, d_fasa, d_fxs, d_fh,
                    Nf, top_k, false);
            std::vector<float> fh((size_t)np * Nf);
            std::vector<int8_t> fxq((size_t)np * Nf);
            std::vector<uint16_t> fasa((size_t)np * ng_h);
            std::vector<float> fxs((size_t)np * ng_h);
            dn(q, fh, d_fh); dn(q, fxq, d_fxq); dn(q, fasa, d_fasa); dn(q, fxs, d_fxs);
            const bool ok = launched_ord && same_bytes(rxq, fxq) && same_bytes(rasa, fasa) && same_bytes(rxs, fxs) &&
                            same_bytes(rh, fh);
            char glabel[64];
            std::snprintf(glabel, sizeof(glabel), "%s wg%d",
                          use_map ? "moe_u4_gateup_siluq_ord_launch map" : "moe_u4_gateup_siluq_ord_launch",
                          wg_sel ? 1024 : 512);
            std::printf("%-38s %s\n", glabel, ok ? "OK (bit-exact)" : "FAIL");
            if (!ok) g_fail++;
        }
        if (d_sm) sycl::free(d_sm, q);
    }
    unsetenv("PF_Q4_GUQ_WG");
    }

    // CB4 / IQ4_XS codebook plane (one expert, ids all zero).
    {
        auto bg = make_iq4xs(Nf, K), bu = make_iq4xs(Nf, K);
        cb4t cg, cu;
        if (!cb4_pack(23, bg.data(), K, Nf, cg) || !cb4_pack(23, bu.data(), K, Nf, cu)) {
            fail("moe_cb4_gateup_siluq_launch", "cb4_pack");
        } else {
            std::vector<uint8_t> plane(pl, 0);
            std::memcpy(plane.data(), cg.idx.data(), vbh);
            std::memcpy(plane.data() + vbh, cu.idx.data(), vbh);
            uint16_t * sc = reinterpret_cast<uint16_t *>(plane.data() + 2 * vbh);
            for (int g = 0; g < ng; g++) {
                std::memcpy(sc + (size_t)g * N, cg.scale.data() + (size_t)g * Nf, (size_t)Nf * 2);
                std::memcpy(sc + (size_t)g * N + Nf, cu.scale.data() + (size_t)g * Nf, (size_t)Nf * 2);
            }
            q.memcpy(d_bank, plane.data(), pl);
            std::vector<int32_t> ids0((size_t)np, 0);
            up(q, d_ids, ids0);
            moe_cb4_gemv_launch(q, d_bank, pl, nullptr, d_ids, np, d_xq, d_asa, d_xs, K, N, d_gu, N, nullptr,
                                top_k);
            moe_silu_quant_fused_launch(q, d_gu, np, Nf, d_rh, Nf, d_rxq, d_rasa, d_rxs);
            const bool launched = moe_cb4_gateup_siluq_launch(q, d_bank, pl, nullptr, d_ids, np, d_xq, d_asa, d_xs,
                                                              K, Nf, d_fxq, d_fasa, d_fxs, d_fh, Nf, top_k);
            std::vector<float> rh((size_t)np * Nf), fh((size_t)np * Nf);
            std::vector<int8_t> rxq((size_t)np * Nf), fxq((size_t)np * Nf);
            std::vector<uint16_t> rasa((size_t)np * ng_h), fasa((size_t)np * ng_h);
            std::vector<float> rxs((size_t)np * ng_h), fxs((size_t)np * ng_h);
            dn(q, rh, d_rh); dn(q, fh, d_fh);
            dn(q, rxq, d_rxq); dn(q, fxq, d_fxq);
            dn(q, rasa, d_rasa); dn(q, fasa, d_fasa);
            dn(q, rxs, d_rxs); dn(q, fxs, d_fxs);
            const bool ok = launched && same_bytes(rxq, fxq) && same_bytes(rasa, fasa) && same_bytes(rxs, fxs) &&
                            same_bytes(rh, fh);
            std::printf("%-34s %s\n", "moe_cb4_gateup_siluq_launch", ok ? "OK (bit-exact)" : "FAIL");
            if (!ok) g_fail++;
        }
    }
    free(d_bank, q); free(d_ids, q); free(d_pair, q); free(d_xq, q); free(d_asa, q); free(d_xs, q);
    free(d_gu, q); free(d_rh, q); free(d_fh, q); free(d_rxq, q); free(d_fxq, q);
    free(d_rasa, q); free(d_fasa, q); free(d_rxs, q); free(d_fxs, q);
}

// ---------------------------------------------------------------------------
// Fused Q5_K grouped gate/up + silu + quantize: compare one launch bit-for-bit
// against moe_grp_gate_up_launch (type 13, decode tile 61) + moe_actq_launch,
// with and without a resident slot (slot_map < 0) and with a null f32 hidden
// destination.
static std::vector<block_q5_K> make_q5k(int N, int K) {
    std::vector<block_q5_K> b((size_t)N * (K / 256));
    for (size_t i = 0; i < b.size(); i++) {
        b[i].d = ggml_float_to_half(0.004f * (float)((i % 5) + 1));
        b[i].dmin = ggml_float_to_half(0.001f * (float)((i % 3) + 1));
        for (int j = 0; j < K_SCALE_SIZE; j++) b[i].scales[j] = (uint8_t)(0x11 + 7 * j + i);
        for (int j = 0; j < QK_K / 8; j++) b[i].qh[j] = (uint8_t)((i * 29 + j * 7) & 0xFF);
        for (int j = 0; j < QK_K / 2; j++) b[i].qs[j] = (uint8_t)((i * 37 + j * 11) & 0xFF);
    }
    return b;
}

static void test_grp_q5_siluq(queue & q) {
    const int K = 256, Nf = 64, ng = K / 32, ng_h = Nf / 32, top_k = 2, np = 2, E = 2, n_expert = 2;
    auto bg0 = make_q5k(Nf, K), bu0 = make_q5k(Nf, K);
    std::vector<block_q5_K> g((size_t)E * bg0.size()), u((size_t)E * bu0.size());
    for (int e = 0; e < E; e++) {
        auto bg = make_q5k(Nf, K), bu = make_q5k(Nf, K);
        for (auto & b : bg) b.d = ggml_float_to_half(ggml_half_to_float(b.d) * (1.0f + 0.1f * (float)e));
        for (auto & b : bu) b.d = ggml_float_to_half(ggml_half_to_float(b.d) * (0.8f + 0.2f * (float)e));
        std::memcpy(g.data() + (size_t)e * bg.size(), bg.data(), bg.size() * sizeof(block_q5_K));
        std::memcpy(u.data() + (size_t)e * bu.size(), bu.data(), bu.size() * sizeof(block_q5_K));
    }
    const size_t plane = bg0.size() * sizeof(block_q5_K);
    std::vector<float> x((size_t)K);
    for (size_t i = 0; i < x.size(); i++) x[i] = rnd((int)i + 2100);
    act a = make_act(x, K);
    uint8_t * d_g = dalloc<uint8_t>(q, (size_t)E * plane);
    uint8_t * d_u = dalloc<uint8_t>(q, (size_t)E * plane);
    q.memcpy(d_g, g.data(), (size_t)E * plane).wait();
    q.memcpy(d_u, u.data(), (size_t)E * plane).wait();
    int32_t * d_off = dalloc<int32_t>(q, n_expert + 1), *d_pair = dalloc<int32_t>(q, np),
            *d_act = dalloc<int32_t>(q, n_expert), *d_nact = dalloc<int32_t>(q, 1);
    up(q, d_off, std::vector<int32_t>{0, 1, 2}); up(q, d_pair, std::vector<int32_t>{0, 1});
    up(q, d_act, std::vector<int32_t>{0, 1}); up(q, d_nact, std::vector<int32_t>{2});
    int8_t * d_xq = dalloc<int8_t>(q, K);
    uint16_t * d_asa = dalloc<uint16_t>(q, ng);
    float * d_xs = dalloc<float>(q, ng);
    up(q, d_xq, a.xq); up(q, d_asa, a.asa); up(q, d_xs, a.xs);
    float * d_rh = dalloc<float>(q, (size_t)np * Nf), *d_fh = dalloc<float>(q, (size_t)np * Nf);
    int8_t * d_rxq = dalloc<int8_t>(q, (size_t)np * Nf), *d_fxq = dalloc<int8_t>(q, (size_t)np * Nf);
    uint16_t * d_rasa = dalloc<uint16_t>(q, (size_t)np * ng_h), *d_fasa = dalloc<uint16_t>(q, (size_t)np * ng_h);
    float * d_rxs = dalloc<float>(q, (size_t)np * ng_h), *d_fxs = dalloc<float>(q, (size_t)np * ng_h);
    auto same_bytes = [](const auto & a_, const auto & b_) {
        return a_.size() == b_.size() &&
               std::memcmp((const void *)a_.data(), (const void *)b_.data(), a_.size() * sizeof(a_[0])) == 0;
    };
    const std::vector<std::vector<int32_t>> maps = {{0, 1}, {1, 0}, {1, -1}};
    for (size_t mi = 0; mi < maps.size(); mi++) {
        const std::vector<int32_t> & sm = maps[mi];
        // Expert 1 is non-resident in the last map: the grouped kernel skips
        // its work-group (leaving the row untouched) and the down tail
        // contributes zero for that pair; compare only the resident row and
        // assert the skipped row is not written.
        const bool skip_row1 = sm[1] < 0;
        const size_t cmp_nf = skip_row1 ? (size_t)Nf : (size_t)np * Nf;
        const size_t cmp_ng = skip_row1 ? (size_t)ng_h : (size_t)np * ng_h;
        int32_t * d_sm = dalloc<int32_t>(q, E);
        up(q, d_sm, sm);
        const std::vector<float> h0((size_t)np * Nf, -7.f);
        const std::vector<int8_t> x0((size_t)np * Nf, 0x5a);
        const std::vector<uint16_t> a0((size_t)np * ng_h, 0x5a5a);
        const std::vector<float> s0((size_t)np * ng_h, -7.f);
        up(q, d_rh, h0); up(q, d_rxq, x0); up(q, d_rasa, a0); up(q, d_rxs, s0);
        up(q, d_fh, h0); up(q, d_fxq, x0); up(q, d_fasa, a0); up(q, d_fxs, s0);
        const bool ref_ok = moe_grp_gate_up_launch(q, d_g, d_u, d_sm, plane, plane, d_off, d_pair, d_act, d_nact,
                                                   n_expert, n_expert, np, d_xq, d_asa, d_xs, d_rh, Nf, K, Nf,
                                                   top_k, 13, 13, true);
        if (!ref_ok) {
            fail("moe_grp_gate_up_launch Q5_K dec", "declined");
            sycl::free(d_sm, q);
            continue;
        }
        moe_actq_launch(q, d_rh, Nf, np, Nf, d_rxq, d_rasa, d_rxs);
        const bool declined = moe_grp_gate_up_q5_siluq_launch(q, d_g, d_u, d_sm, plane, plane, d_off, d_pair,
                                                              d_act, d_nact, n_expert, n_expert, np, d_xq,
                                                              d_asa, d_xs, d_fxq, d_fasa, d_fxs, d_fh, K, Nf,
                                                              top_k, 13, 13, false);
        if (declined) {
            fail("moe_grp_gate_up_q5_siluq_launch", "accepted prefill geometry");
        }
        const bool launched = moe_grp_gate_up_q5_siluq_launch(q, d_g, d_u, d_sm, plane, plane, d_off, d_pair,
                                                              d_act, d_nact, n_expert, n_expert, np, d_xq,
                                                              d_asa, d_xs, d_fxq, d_fasa, d_fxs, d_fh, K, Nf,
                                                              top_k, 13, 13, true);
        std::vector<float> rh((size_t)np * Nf), fh((size_t)np * Nf);
        std::vector<int8_t> rxq((size_t)np * Nf), fxq((size_t)np * Nf);
        std::vector<uint16_t> rasa((size_t)np * ng_h), fasa((size_t)np * ng_h);
        std::vector<float> rxs((size_t)np * ng_h), fxs((size_t)np * ng_h);
        dn(q, rh, d_rh); dn(q, fh, d_fh);
        dn(q, rxq, d_rxq); dn(q, fxq, d_fxq);
        dn(q, rasa, d_rasa); dn(q, fasa, d_fasa);
        dn(q, rxs, d_rxs); dn(q, fxs, d_fxs);
        bool ok = launched && same_bytes(rh, fh) && same_bytes(rxq, fxq) && same_bytes(rasa, fasa) &&
                  same_bytes(rxs, fxs);
        if (skip_row1) {
            ok = launched && std::memcmp(rh.data(), fh.data(), cmp_nf * sizeof(float)) == 0 &&
                 std::memcmp(rxq.data(), fxq.data(), cmp_nf) == 0 &&
                 std::memcmp(rasa.data(), fasa.data(), cmp_ng * sizeof(uint16_t)) == 0 &&
                 std::memcmp(rxs.data(), fxs.data(), cmp_ng * sizeof(float)) == 0 &&
                 std::memcmp(fxq.data() + Nf, x0.data() + Nf, (size_t)Nf) == 0 &&
                 std::memcmp(fasa.data() + ng_h, a0.data() + ng_h, (size_t)ng_h * sizeof(uint16_t)) == 0 &&
                 std::memcmp(fxs.data() + ng_h, s0.data() + ng_h, (size_t)ng_h * sizeof(float)) == 0;
        }
        std::printf("%-34s %s\n", mi == 0 ? "moe_grp_gate_up_q5_siluq_launch"
                                          : (mi == 1 ? "moe_grp_gate_up_q5_siluq map" : "moe_grp_gate_up_q5_siluq skip"),
                    ok ? "OK (bit-exact)" : "FAIL");
        if (!ok) g_fail++;
        // null f32 hidden destination: the quantized tile stays bit-exact.
        up(q, d_fxq, x0); up(q, d_fasa, a0); up(q, d_fxs, s0);
        const bool launched_null = moe_grp_gate_up_q5_siluq_launch(
                q, d_g, d_u, d_sm, plane, plane, d_off, d_pair, d_act, d_nact, n_expert, n_expert, np, d_xq,
                d_asa, d_xs, d_fxq, d_fasa, d_fxs, nullptr, K, Nf, top_k, 13, 13, true);
        dn(q, fxq, d_fxq); dn(q, fasa, d_fasa); dn(q, fxs, d_fxs);
        bool okn = launched_null && same_bytes(rxq, fxq) && same_bytes(rasa, fasa) && same_bytes(rxs, fxs);
        if (skip_row1) {
            okn = launched_null && std::memcmp(rxq.data(), fxq.data(), cmp_nf) == 0 &&
                  std::memcmp(rasa.data(), fasa.data(), cmp_ng * sizeof(uint16_t)) == 0 &&
                  std::memcmp(rxs.data(), fxs.data(), cmp_ng * sizeof(float)) == 0 &&
                  std::memcmp(fxq.data() + Nf, x0.data() + Nf, (size_t)Nf) == 0;
        }
        std::printf("%-34s %s\n", "moe_grp_gate_up_q5_siluq null-h", okn ? "OK (bit-exact)" : "FAIL");
        if (!okn) g_fail++;
        sycl::free(d_sm, q);
    }
    // HLOAD on/off comparison: the Q5_K FUSE=2 superblock-hoist branch is
    // bit-identical to the generic grouped path for every output.
    {
        int32_t * d_sm = dalloc<int32_t>(q, E);
        up(q, d_sm, std::vector<int32_t>{0, 1});
        float * h0 = dalloc<float>(q, (size_t)np * Nf), *h1 = dalloc<float>(q, (size_t)np * Nf);
        int8_t * q0 = dalloc<int8_t>(q, (size_t)np * Nf), *q1 = dalloc<int8_t>(q, (size_t)np * Nf);
        uint16_t * a0 = dalloc<uint16_t>(q, (size_t)np * ng_h), *a1 = dalloc<uint16_t>(q, (size_t)np * ng_h);
        float * s0 = dalloc<float>(q, (size_t)np * ng_h), *s1 = dalloc<float>(q, (size_t)np * ng_h);
        setenv("PF_Q4_GUQ5_HLOAD", "0", 1);
        const bool ok0 = moe_grp_gate_up_q5_siluq_launch(q, d_g, d_u, d_sm, plane, plane, d_off, d_pair, d_act,
                                                          d_nact, n_expert, n_expert, np, d_xq, d_asa, d_xs, q0,
                                                          a0, s0, h0, K, Nf, top_k, 13, 13, true);
        setenv("PF_Q4_GUQ5_HLOAD", "1", 1);
        const bool ok1 = moe_grp_gate_up_q5_siluq_launch(q, d_g, d_u, d_sm, plane, plane, d_off, d_pair, d_act,
                                                          d_nact, n_expert, n_expert, np, d_xq, d_asa, d_xs, q1,
                                                          a1, s1, h1, K, Nf, top_k, 13, 13, true);
        unsetenv("PF_Q4_GUQ5_HLOAD");
        std::vector<float> vh0((size_t)np * Nf), vh1((size_t)np * Nf), vs0((size_t)np * ng_h), vs1((size_t)np * ng_h);
        std::vector<int8_t> vq0((size_t)np * Nf), vq1((size_t)np * Nf);
        std::vector<uint16_t> va0((size_t)np * ng_h), va1((size_t)np * ng_h);
        dn(q, vh0, h0); dn(q, vh1, h1); dn(q, vq0, q0); dn(q, vq1, q1);
        dn(q, va0, a0); dn(q, va1, a1); dn(q, vs0, s0); dn(q, vs1, s1);
        const bool ok = ok0 && ok1 && same_bytes(vh0, vh1) && same_bytes(vq0, vq1) && same_bytes(va0, va1) &&
                        same_bytes(vs0, vs1);
        std::printf("%-34s %s\n", "moe_grp_gate_up_q5_siluq HLOAD", ok ? "OK (bit-exact)" : "FAIL");
        if (!ok) g_fail++;
        free(d_sm, q); free(h0, q); free(h1, q); free(q0, q); free(q1, q); free(a0, q); free(a1, q);
        free(s0, q); free(s1, q);
    }
    free(d_g, q); free(d_u, q); free(d_off, q); free(d_pair, q); free(d_act, q); free(d_nact, q);
    free(d_xq, q); free(d_asa, q); free(d_xs, q); free(d_rh, q); free(d_fh, q);
    free(d_rxq, q); free(d_fxq, q); free(d_rasa, q); free(d_fasa, q); free(d_rxs, q); free(d_fxs, q);
}

// Two-row HLOAD down tile (case 62): for a multi-pair decode (verify) tile,
// exact active rows (2 + trailing 1) must be bit-identical to the one-row
// HLOAD tile and match the scalar dequant for every pair.
static void test_grouped_down_hoist_m2(queue & q) {
    const int K = 512, N = 32, n_expert = 1, n_pairs = 3, ng = K / 32, nsb = K / 256;
    std::vector<float> x((size_t)n_pairs * K);
    for (size_t i = 0; i < x.size(); i++) x[i] = rnd((int)i + 3100);
    std::vector<int8_t> h_xq((size_t)n_pairs * K);
    std::vector<uint16_t> h_asa((size_t)n_pairs * ng);
    std::vector<float> h_xs((size_t)n_pairs * ng);
    for (int p = 0; p < n_pairs; p++) {
        std::vector<float> xr(x.begin() + (size_t)p * K, x.begin() + (size_t)(p + 1) * K);
        act a = make_act(xr, K);
        std::memcpy(h_xq.data() + (size_t)p * K, a.xq.data(), (size_t)K);
        std::memcpy(h_asa.data() + (size_t)p * ng, a.asa.data(), (size_t)ng * sizeof(uint16_t));
        std::memcpy(h_xs.data() + (size_t)p * ng, a.xs.data(), (size_t)ng * sizeof(float));
    }
    int32_t * d_off = dalloc<int32_t>(q, 2), *d_pair = dalloc<int32_t>(q, n_pairs),
            *d_act = dalloc<int32_t>(q, 1), *d_nact = dalloc<int32_t>(q, 1), *d_smap = dalloc<int32_t>(q, 1);
    up(q, d_off, std::vector<int32_t>{0, n_pairs});
    up(q, d_pair, std::vector<int32_t>{0, 1, 2});
    up(q, d_act, std::vector<int32_t>{0});
    up(q, d_nact, std::vector<int32_t>{1});
    up(q, d_smap, std::vector<int32_t>{0});
    int8_t * d_xq = dalloc<int8_t>(q, h_xq.size());
    uint16_t * d_asa = dalloc<uint16_t>(q, h_asa.size());
    float * d_xs = dalloc<float>(q, h_xs.size());
    up(q, d_xq, h_xq); up(q, d_asa, h_asa); up(q, d_xs, h_xs);
    float * d_m1 = dalloc<float>(q, (size_t)n_pairs * N), *d_m2 = dalloc<float>(q, (size_t)n_pairs * N);

    for (int dt = 13; dt <= 14; dt++) {
        std::vector<uint8_t> bank((size_t)N * nsb * (dt == 13 ? sizeof(block_q5_K) : sizeof(block_q6_K)));
        if (dt == 13) {
            auto * blk = (block_q5_K *)bank.data();
            for (size_t i = 0; i < (size_t)N * nsb; i++) {
                blk[i].d = ggml_float_to_half(0.004f * (float)((i % 5) + 1));
                blk[i].dmin = ggml_float_to_half(0.001f * (float)((i % 3) + 1));
                for (int j = 0; j < K_SCALE_SIZE; j++) blk[i].scales[j] = (uint8_t)(0x11 + 7 * j + i);
                for (int j = 0; j < QK_K / 8; j++) blk[i].qh[j] = (uint8_t)((i * 29 + j * 7) & 0xFF);
                for (int j = 0; j < QK_K / 2; j++) blk[i].qs[j] = (uint8_t)((i * 37 + j * 11) & 0xFF);
            }
        } else {
            auto * blk = (block_q6_K *)bank.data();
            for (size_t i = 0; i < (size_t)N * nsb; i++) {
                blk[i].d = ggml_float_to_half(0.003f * (float)((i % 4) + 1));
                for (int j = 0; j < QK_K / 2; j++) blk[i].ql[j] = (uint8_t)((i * 41 + j * 13) & 0xFF);
                for (int j = 0; j < QK_K / 4; j++) blk[i].qh[j] = (uint8_t)((i * 17 + j * 5) & 0xFF);
                for (int j = 0; j < QK_K / 16; j++) blk[i].scales[j] = (int8_t)((int)((i + j) % 9) - 4);
            }
        }
        const size_t plane = bank.size();
        uint8_t * d_bank = dalloc<uint8_t>(q, plane);
        up(q, d_bank, bank);
        up(q, d_m1, std::vector<float>((size_t)n_pairs * N, -7.f));
        up(q, d_m2, std::vector<float>((size_t)n_pairs * N, -7.f));
        // pair_top_k = n_pairs picks the one-row HLOAD tile (61); 1 picks
        // the two-row multi-pair tile (62) with a trailing one-row tile.
        const bool ok1 = moe_grp_down_launch(q, d_bank, d_smap, plane, d_off, d_pair, d_act, d_nact, 1, n_expert,
                                             n_pairs, d_xq, d_asa, d_xs, d_m1, N, N, K, (uint32_t)dt, true, n_pairs);
        const bool ok2 = moe_grp_down_launch(q, d_bank, d_smap, plane, d_off, d_pair, d_act, d_nact, 1, n_expert,
                                             n_pairs, d_xq, d_asa, d_xs, d_m2, N, N, K, (uint32_t)dt, true, 1);
        std::vector<float> g1((size_t)n_pairs * N), g2((size_t)n_pairs * N);
        dn(q, g1, d_m1); dn(q, g2, d_m2);
        bool eq = g1.size() == g2.size() && std::memcmp(g1.data(), g2.data(), g1.size() * 4) == 0;
        // Scalar dequant oracle for every pair/column (pair 2 is the trailing
        // M=2 remainder tile).
        std::vector<float> w((size_t)N * K);
        for (int n = 0; n < N; n++) {
            for (int sb = 0; sb < nsb; sb++) {
                if (dt == 13) {
                    dequantize_block_q5_K((const block_q5_K *)bank.data() + (size_t)n * nsb + (size_t)sb,
                                          w.data() + (size_t)n * K + (size_t)sb * 256);
                } else {
                    dequantize_block_q6_K((const block_q6_K *)bank.data() + (size_t)n * nsb + (size_t)sb,
                                          w.data() + (size_t)n * K + (size_t)sb * 256);
                }
            }
        }
        for (int p = 0; p < n_pairs && eq; p++) {
            for (int n = 0; n < N; n++) {
                double ref = 0.0, scale = 0.0;
                for (int k = 0; k < K; k++) {
                    const double a = (double)h_xq[(size_t)p * K + k] *
                                     (double)ggml_half_to_float(h_asa[(size_t)p * ng + k / 32]);
                    const double wv = (double)w[(size_t)n * K + k];
                    ref += a * wv;
                    scale += std::fabs(a * wv);
                }
                const double got = (double)g2[(size_t)p * N + n];
                const double qerr = std::fabs(got - ref) / std::max(scale, 1e-12);
                if (qerr > 5e-5) eq = false;
            }
        }
        std::printf("%-34s %s (type %d, %d pairs)\n", "grouped down hoist M=2", ok1 && ok2 && eq ? "OK (bit-exact)" : "FAIL", dt, n_pairs);
        if (!(ok1 && ok2 && eq)) g_fail++;
        free(d_bank, q);
    }
    free(d_off, q); free(d_pair, q); free(d_act, q); free(d_nact, q); free(d_smap, q);
    free(d_xq, q); free(d_asa, q); free(d_xs, q); free(d_m1, q); free(d_m2, q);
}

// ---------------------------------------------------------------------------
static void test_row_gemv(queue & q) {
    const int K = 256, N = 8;
    const size_t row_bytes = quant_row_bytes(12, K);
    auto dwn = make_q4k(N, K);
    std::vector<float> x((size_t)K);
    for (size_t i = 0; i < x.size(); i++) x[i] = rnd((int)i + 1500);
    act a = make_act(x, K);
    uint8_t * d_b = dalloc<uint8_t>(q, dwn.size() * sizeof(block_q4_K));
    q.memcpy(d_b, dwn.data(), dwn.size() * sizeof(block_q4_K)).wait();
    int32_t * d_ids = dalloc<int32_t>(q, 1), *d_smap = dalloc<int32_t>(q, 1);
    up(q, d_ids, std::vector<int32_t>{0}); up(q, d_smap, std::vector<int32_t>{0});
    int8_t * d_xq = dalloc<int8_t>(q, K);
    uint16_t * d_asa = dalloc<uint16_t>(q, K / 32);
    float * d_out = dalloc<float>(q, (size_t)N);
    up(q, d_xq, a.xq); up(q, d_asa, a.asa);
    const bool ok = moe_row_gemv_down_launch(q, d_b, d_smap, (size_t)N * row_bytes, d_ids, 1, d_xq, d_asa, d_out, N,
                                             N, K, 12);
    if (!ok) {
        fail("moe_row_gemv_down_launch", "declined (needs a profile/type it accepts)");
    } else {
        std::vector<float> got(N), exp(N);
        dn(q, got, d_out);
        std::vector<float> wr(K);
        for (int n = 0; n < N; n++) {
            dequantize_row(12, (const char *)dwn.data() + (size_t)n * row_bytes, wr.data(), K);
            double s = 0;
            for (int k = 0; k < K; k++) s += (double)wr[k] * ggml_half_to_float(a.asa[k / 32]) * a.xq[k];
            exp[n] = (float)s;
        }
        check_f32("moe_row_gemv_down_launch", got, exp, 1e-4, 1e-3);
    }
    free(d_b, q); free(d_ids, q); free(d_smap, q); free(d_xq, q); free(d_asa, q); free(d_out, q);
}

// ---------------------------------------------------------------------------
static void test_row_gate_up(queue & q) {
    const int K = 256, N = 8;
    const size_t row_bytes = quant_row_bytes(12, K);
    auto g = make_q4k(N, K), u = make_q4k(N, K);
    for (size_t i = 0; i < u.size(); i++) u[i].d = ggml_float_to_half(0.006f * (float)((i % 4) + 1));
    std::vector<float> x((size_t)K);
    for (size_t i = 0; i < x.size(); i++) x[i] = rnd((int)i + 1750);
    act a = make_act(x, K);
    uint8_t * d_g = dalloc<uint8_t>(q, g.size() * sizeof(block_q4_K));
    uint8_t * d_u = dalloc<uint8_t>(q, u.size() * sizeof(block_q4_K));
    q.memcpy(d_g, g.data(), g.size() * sizeof(block_q4_K)).wait();
    q.memcpy(d_u, u.data(), u.size() * sizeof(block_q4_K)).wait();
    int32_t * d_ids = dalloc<int32_t>(q, 1), *d_smap = dalloc<int32_t>(q, 1);
    up(q, d_ids, std::vector<int32_t>{0}); up(q, d_smap, std::vector<int32_t>{0});
    int8_t * d_xq = dalloc<int8_t>(q, K);
    uint16_t * d_asa = dalloc<uint16_t>(q, K / 32);
    float * d_h = dalloc<float>(q, (size_t)N);
    up(q, d_xq, a.xq); up(q, d_asa, a.asa);
    const bool ok = moe_row_gemv_gate_up_launch(q, d_g, d_u, d_smap, (size_t)N * row_bytes, (size_t)N * row_bytes,
                                                d_ids, 1, d_xq, d_asa, d_h, N, K, N, 12, 12);
    if (!ok) {
        fail("moe_row_gemv_gate_up_launch", "declined");
    } else {
        std::vector<float> got(N), exp(N);
        dn(q, got, d_h);
        std::vector<float> wr(K);
        for (int n = 0; n < N; n++) {
            dequantize_row(12, (const char *)g.data() + (size_t)n * row_bytes, wr.data(), K);
            double gd = 0;
            for (int k = 0; k < K; k++) gd += (double)wr[k] * ggml_half_to_float(a.asa[k / 32]) * a.xq[k];
            dequantize_row(12, (const char *)u.data() + (size_t)n * row_bytes, wr.data(), K);
            double ud = 0;
            for (int k = 0; k < K; k++) ud += (double)wr[k] * ggml_half_to_float(a.asa[k / 32]) * a.xq[k];
            exp[n] = silu_((float)gd) * (float)ud;
        }
        check_f32("moe_row_gemv_gate_up_launch", got, exp, 1e-4, 1e-3);
    }
    free(d_g, q); free(d_u, q); free(d_ids, q); free(d_smap, q); free(d_xq, q); free(d_asa, q); free(d_h, q);
}

// ---------------------------------------------------------------------------
static void test_gemv_mix_and_kv(queue & q) {
    // mixed Q8_0 + F32 in one dispatch: each output must be its segment's dot.
    const int K = 256, N8 = 3, N0 = 2;
    std::vector<block_q8_0> wq((size_t)N8 * (K / 32));
    std::vector<float> w0((size_t)N0 * K), x(K);
    for (size_t i = 0; i < wq.size(); i++) {
        wq[i].d = ggml_float_to_half(0.005f * (float)((i % 5) + 1));
        for (int j = 0; j < 32; j++) wq[i].qs[j] = (int8_t)((int)((i * 17 + j * 3) % 255) - 127);
    }
    for (size_t i = 0; i < w0.size(); i++) w0[i] = rnd((int)i + 2000) * 0.1f;
    for (size_t i = 0; i < x.size(); i++) x[i] = rnd((int)i + 2500);
    block_q8_0 * d_wq = dalloc<block_q8_0>(q, wq.size());
    float * d_w0 = dalloc<float>(q, w0.size()), *d_x = dalloc<float>(q, K);
    float * d_o8 = dalloc<float>(q, N8), *d_o0 = dalloc<float>(q, N0);
    up(q, d_wq, wq); up(q, d_w0, w0); up(q, d_x, x);

    gemv_seg hs[2] = {};
    hs[0].w = d_wq; hs[0].type = 8; hs[0].K = K; hs[0].n_rows = N8; hs[0].x = d_x; hs[0].x_stride = K;
    hs[0].out = d_o8; hs[0].out_stride = N8; hs[0].alpha = 1.f;
    hs[1].w = d_w0; hs[1].type = 0; hs[1].K = K; hs[1].n_rows = N0; hs[1].x = d_x; hs[1].x_stride = K;
    hs[1].out = d_o0; hs[1].out_stride = N0; hs[1].alpha = 1.f;
    int n8 = 0, n0 = 0, wgw = 0, wpr0 = 0;
    bool fs = false;
    const bool planned = gemv_mix_q8_f32_plan(q, hs, 2, 1, n8, n0, wgw, wpr0, fs);
    if (!planned) {
        fail("gemv_mix_q8_f32_plan", "declined an eligible mixed group");
    } else {
        gemv_seg * d_segs = dalloc<gemv_seg>(q, 2);
        q.memcpy(d_segs, hs, 2 * sizeof(gemv_seg)).wait();
        gemv_mix_q8_f32_launch(q, d_segs, 2, n8, n0, wgw, wpr0, fs);
        std::vector<float> g8(N8), g0(N0), e8(N8), e0(N0);
        dn(q, g8, d_o8); dn(q, g0, d_o0);
        std::vector<float> wrow(K);
        for (int n = 0; n < N8; n++) {
            dequantize_row(8, (const char *)wq.data() + (size_t)n * (K / 32) * sizeof(block_q8_0), wrow.data(), K);
            double s = 0;
            for (int k = 0; k < K; k++) s += (double)wrow[k] * x[k];
            e8[n] = (float)s;
        }
        for (int n = 0; n < N0; n++) {
            double s = 0;
            for (int k = 0; k < K; k++) s += (double)w0[(size_t)n * K + k] * x[k];
            e0[n] = (float)s;
        }
        check_f32("gemv_mix_q8_f32 Q8_0", g8, e8, 1e-5, 1e-3);
        check_f32("gemv_mix_q8_f32 F32", g0, e0, 1e-5, 1e-3);
        free(d_segs, q);
    }

    // KV checksum accessors: only live when PF_KVSTORE_SUM is set.
    if (std::getenv("PF_KVSTORE_SUM")) {
        const int s0 = kv_store_sum_slot(q, 1, 1);
        const int s1 = kv_store_sum_slot(q, 1, 1);
        int64_t * p0 = kv_store_sum_ptr(q); // allocates and consumes a slot too
        const bool ok = s0 == 0 && s1 == 1 && p0 != nullptr;
        std::printf("%-34s %s\n", "kv_store_sum accessors", ok ? "OK" : "FAIL");
        if (!ok) g_fail++;
    }
    free(d_wq, q); free(d_w0, q); free(d_x, q); free(d_o8, q); free(d_o0, q);
}


// Xe2 int8 DPAS expert gate/up over the fused u4 bank (moe_dpas.cpp): one
// expert, 16 pairs, K=64 (2 groups), N=32 per projection (fused 64 cols),
// compared against the scalar u4 + per-32 dequant reference.
static void test_dpas_gate_up(queue & q) {
    const int K = 64, N = 32, N2 = 2 * N, ng = K / 32, np = 16;
    std::vector<int8_t> hxq((size_t)np * K);
    std::vector<uint16_t> hasa((size_t)np * ng);
    std::vector<float> hxs((size_t)np * ng, 0.f);
    std::mt19937 rng(123);
    auto f2h = [](float v) -> uint16_t {
        sycl::half h(v);
        uint16_t b;
        std::memcpy(&b, &h, 2);
        return b;
    };
    auto h2f = [](uint16_t b) -> float {
        sycl::half h;
        std::memcpy(&h, &b, 2);
        return (float)h;
    };
    for (auto &v : hxq) v = (int8_t)((int)(rng() % 200) - 100);
    for (int m = 0; m < np; m++)
        for (int g = 0; g < ng; g++) {
            hasa[(size_t)m * ng + g] = f2h(0.01f + 0.002f * (float)(rng() % 20));
            int s = 0;
            for (int k = 0; k < 32; k++) s += hxq[(size_t)m * K + g * 32 + k];
            hxs[(size_t)m * ng + g] = (float)s;
        }
    const size_t vb = (size_t)N2 * (size_t)(K / 2);
    const size_t sb = (size_t)ng * (size_t)N2 * 2;
    std::vector<uint8_t> hplane(vb + 2 * sb, 0);
    std::vector<uint8_t> vals((size_t)N2 * (size_t)(K / 2));
    for (auto &v : vals) v = (uint8_t)(rng() & 0xff);
    std::memcpy(hplane.data(), vals.data(), vals.size());
    uint16_t *scp = (uint16_t *)(hplane.data() + vb);
    uint16_t *ofp = (uint16_t *)(hplane.data() + vb + sb);
    for (int g = 0; g < ng; g++)
        for (int n = 0; n < N2; n++) {
            scp[(size_t)g * N2 + n] = f2h(0.01f + 0.001f * (float)(rng() % 30));
            ofp[(size_t)g * N2 + n] = f2h(-0.004f + 0.0002f * (float)(rng() % 30));
        }
    int32_t off_h[2] = {0, np};
    int32_t act_h[1] = {0};
    std::vector<int32_t> hpair((size_t)np);
    for (int i = 0; i < np; i++) hpair[(size_t)i] = i;
    uint8_t *dplane = dalloc<uint8_t>(q, hplane.size());
    up(q, dplane, hplane);
    int8_t *dxq = dalloc<int8_t>(q, hxq.size());
    up(q, dxq, hxq);
    uint16_t *dasa = dalloc<uint16_t>(q, hasa.size());
    up(q, dasa, hasa);
    float *dxs = dalloc<float>(q, hxs.size());
    up(q, dxs, hxs);
    int32_t *dpair = dalloc<int32_t>(q, hpair.size());
    up(q, dpair, hpair);
    float *dh = dalloc<float>(q, (size_t)np * N);
    const bool ok = moe_dpas_gate_up_layer_launch(q, dplane, hplane.size(), act_h, off_h, 1, dpair, dxq,
                                                  dasa, dxs, dh, N, np + 512, K, N, np, 1);
    q.wait_and_throw();
    std::vector<float> got((size_t)np * N);
    dn(q, got, dh);
    std::vector<float> gu((size_t)np * N2, 0.f), exp((size_t)np * N, 0.f);
    for (int m = 0; m < np; m++)
        for (int n2 = 0; n2 < N2; n2++) {
            double acc = 0.0;
            for (int g = 0; g < ng; g++) {
                long dot = 0;
                for (int k = 0; k < 32; k++) {
                    const int idx = g * 32 + k;
                    const uint8_t byte = vals[(size_t)n2 * (size_t)(K / 2) + (size_t)(idx >> 1)];
                    const int qv = (idx & 1) ? (byte >> 4) : (byte & 15);
                    dot += (long)qv * (long)hxq[(size_t)m * K + idx];
                }
                const double asa = (double)h2f(hasa[(size_t)m * ng + g]);
                const double st = (double)h2f(scp[(size_t)g * N2 + n2]);
                const double of = (double)h2f(ofp[(size_t)g * N2 + n2]);
                acc += asa * (st * (double)dot + of * (double)hxs[(size_t)m * ng + g]);
            }
            gu[(size_t)m * N2 + n2] = (float)acc;
        }
    for (int m = 0; m < np; m++)
        for (int c = 0; c < N; c++)
            exp[(size_t)m * N + c] = silu_(gu[(size_t)m * N2 + c]) * gu[(size_t)m * N2 + N + c];
    if (!ok) fail("dpas_gate_up", "launch declined");
    check_f32("dpas_gate_up", got, exp, 2e-3, 1.0);
    free(dplane, q); free(dxq, q); free(dasa, q); free(dxs, q); free(dpair, q); free(dh, q);
}


// cb4 (IQ4_XS codebook) DPAS gate/up: same shape, weights expanded from the
// interleaved index plane through kvalues_iq4nl, scale = f16 step, off = 0.
static void test_dpas_gate_up_cb4(queue & q) {
    const int K = 64, N = 32, N2 = 2 * N, ng = K / 32, np = 16;
    static const int8_t lut[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                   1,    13,   25,  38,  53,  69,  89,  113};
    std::mt19937 rng(321);
    auto f2h = [](float v) -> uint16_t {
        sycl::half h(v);
        uint16_t b;
        std::memcpy(&b, &h, 2);
        return b;
    };
    auto h2f = [](uint16_t b) -> float {
        sycl::half h;
        std::memcpy(&h, &b, 2);
        return (float)h;
    };
    std::vector<int8_t> hxq((size_t)np * K);
    std::vector<uint16_t> hasa((size_t)np * ng);
    std::vector<float> hxs((size_t)np * ng, 0.f);
    for (auto &v : hxq) v = (int8_t)((int)(rng() % 200) - 100);
    for (int m = 0; m < np; m++)
        for (int g = 0; g < ng; g++) {
            hasa[(size_t)m * ng + g] = f2h(0.01f + 0.002f * (float)(rng() % 20));
            int sum = 0;
            for (int k = 0; k < 32; k++) sum += hxq[(size_t)m * K + g * 32 + k];
            hxs[(size_t)m * ng + g] = (float)sum;
        }
    const size_t vb = (size_t)N2 * (size_t)(K / 2);
    const size_t sb = (size_t)ng * (size_t)N2 * 2;
    std::vector<uint8_t> hplane(vb + 2 * sb, 0);
    std::vector<uint8_t> idx_elems((size_t)N2 * (size_t)K);
    for (auto &v : idx_elems) v = (uint8_t)(rng() & 15);
    for (int n2 = 0; n2 < N2; n2++)
        for (int k = 0; k < K; k += 2) {
            const uint8_t lo = idx_elems[(size_t)n2 * K + k];
            const uint8_t hi = idx_elems[(size_t)n2 * K + k + 1];
            hplane[(size_t)n2 * (K / 2) + k / 2] = (uint8_t)((lo & 15) | ((hi & 15) << 4));
        }
    uint16_t *scp = (uint16_t *)(hplane.data() + vb);
    for (int g = 0; g < ng; g++)
        for (int n = 0; n < N2; n++)
            scp[(size_t)g * N2 + n] = f2h(0.01f + 0.001f * (float)(rng() % 30));
    int32_t off_h[2] = {0, np}, act_h[1] = {0};
    std::vector<int32_t> hpair((size_t)np);
    for (int i = 0; i < np; i++) hpair[(size_t)i] = i;
    uint8_t *dplane = dalloc<uint8_t>(q, hplane.size());
    up(q, dplane, hplane);
    int8_t *dxq = dalloc<int8_t>(q, hxq.size());
    up(q, dxq, hxq);
    uint16_t *dasa = dalloc<uint16_t>(q, hasa.size());
    up(q, dasa, hasa);
    float *dxs = dalloc<float>(q, hxs.size());
    up(q, dxs, hxs);
    int32_t *dpair = dalloc<int32_t>(q, hpair.size());
    up(q, dpair, hpair);
    float *dh = dalloc<float>(q, (size_t)np * N);
    const bool ok = moe_dpas_gate_up_cb4_layer_launch(q, dplane, hplane.size(), act_h, off_h, 1, dpair, dxq,
                                                      dasa, dxs, dh, N, np + 512, K, N, np, 1);
    q.wait_and_throw();
    std::vector<float> got((size_t)np * N);
    dn(q, got, dh);
    std::vector<float> gu((size_t)np * N2, 0.f), exp((size_t)np * N, 0.f);
    for (int m = 0; m < np; m++)
        for (int n2 = 0; n2 < N2; n2++) {
            double acc = 0.0;
            for (int g = 0; g < ng; g++) {
                long dot = 0;
                for (int k = 0; k < 32; k++)
                    dot += (long)lut[idx_elems[(size_t)n2 * K + g * 32 + k]] *
                           (long)hxq[(size_t)m * K + g * 32 + k];
                acc += (double)h2f(hasa[(size_t)m * ng + g]) * (double)h2f(scp[(size_t)g * N2 + n2]) * (double)dot;
            }
            gu[(size_t)m * N2 + n2] = (float)acc;
        }
    for (int m = 0; m < np; m++)
        for (int c = 0; c < N; c++)
            exp[(size_t)m * N + c] = silu_(gu[(size_t)m * N2 + c]) * gu[(size_t)m * N2 + N + c];
    if (!ok) fail("dpas_gate_up_cb4", "launch declined");
    check_f32("dpas_gate_up_cb4", got, exp, 2e-3, 1.0);
    free(dplane, q); free(dxq, q); free(dasa, q); free(dxs, q); free(dpair, q); free(dh, q);
}


// Q6_K down fp16 DPAS: weights are raw 210-byte superblocks (ql[128], qh[64],
// int8 scales[16], f16 d), activation xq*asa rounded to f16, per-16-group
// scale applied to the 16-wide DPAS dot.  Two experts with a partial 16-row
// pair tile (5 and 11 pairs) exercise the padding and slot_map paths.
static void test_dpas_down_q6(queue & q) {
    const int K = 512, N = 32, ng = K / 32;
    const int rb = (K / 256) * 210;
    const int pairs[2] = {5, 11};
    const int np = pairs[0] + pairs[1];
    std::mt19937 rng(77);
    auto f2h = [](float v) -> uint16_t {
        sycl::half h(v);
        uint16_t b;
        std::memcpy(&b, &h, 2);
        return b;
    };
    auto h2f = [](uint16_t b) -> float {
        sycl::half h;
        std::memcpy(&h, &b, 2);
        return (float)h;
    };
    const int nslot = 3, n_exp = 2;
    std::vector<uint8_t> hbank((size_t)nslot * (size_t)N * (size_t)rb);
    for (auto &v : hbank) v = (uint8_t)(rng() & 0xff);
    // which slots: expert 0 -> slot 2, expert 1 -> slot 0 (skip slot 1)
    const int slot_of[2] = {2, 0};
    for (int e = 0; e < n_exp; e++) {
        uint8_t *base = hbank.data() + (size_t)slot_of[e] * (size_t)N * (size_t)rb;
        for (int n = 0; n < N; n++)
            for (int b = 0; b < K / 256; b++) {
                uint8_t *blk = base + (size_t)n * (size_t)rb + (size_t)b * 210;
                for (int j = 0; j < 16; j++) {
                    int8_t sc = (int8_t)((int)(rng() % 41) - 20);
                    std::memcpy(blk + 192 + j, &sc, 1);
                }
                uint16_t d = f2h(0.01f + 0.002f * (float)(rng() % 9));
                std::memcpy(blk + 208, &d, 2);
            }
    }
    std::vector<int8_t> hxq((size_t)np * K);
    std::vector<uint16_t> hasa((size_t)np * ng);
    for (auto &v : hxq) v = (int8_t)((int)(rng() % 200) - 100);
    for (auto &v : hasa) v = f2h(0.003f + 0.0002f * (float)(rng() % 20));
    std::vector<int32_t> hpair(np), hoff(n_exp + 1, 0), hact{0, 1}, hslot(nslot, -1), hna{1};
    for (int p = 0; p < np; p++) hpair[p] = p;
    hoff[0] = 0;
    hoff[1] = pairs[0];
    hoff[2] = np;
    hslot[slot_of[0]] = 0; // slot -> expert (unused)
    hslot[slot_of[1]] = 1;
    // slot_map is indexed by expert and holds the slot id.
    hslot[0] = slot_of[0];
    hslot[1] = slot_of[1];
    // active[ia] holds expert ids; n_active[0] = 0 still selects expert 0 via
    // active[0], so set n_active to 2.
    hact = {0, 1};
    hna[0] = 2;
    uint8_t *dbank = dalloc<uint8_t>(q, hbank.size());
    up(q, dbank, hbank);
    int8_t *dxq = dalloc<int8_t>(q, hxq.size());
    up(q, dxq, hxq);
    uint16_t *dasa = dalloc<uint16_t>(q, hasa.size());
    up(q, dasa, hasa);
    int32_t *dpair = dalloc<int32_t>(q, hpair.size());
    up(q, dpair, hpair);
    int32_t *dact = dalloc<int32_t>(q, hact.size());
    up(q, dact, hact);
    int32_t *doff = dalloc<int32_t>(q, hoff.size());
    up(q, doff, hoff);
    int32_t *dslot = dalloc<int32_t>(q, hslot.size());
    up(q, dslot, hslot);
    int32_t *dna = dalloc<int32_t>(q, 1);
    up(q, dna, hna);
    float *dout = dalloc<float>(q, (size_t)np * N);
    const bool ok = moe_dpas_down_q6_layer_launch(q, dbank, (size_t)N * (size_t)rb, dslot, doff, dpair,
                                                  dact, dna, n_exp, dxq, dasa, dout, N, K, N, np);
    q.wait_and_throw();
    std::vector<float> got((size_t)np * N);
    dn(q, got, dout);
    std::vector<float> exp((size_t)np * N, 0.f);
    for (int e = 0; e < n_exp; e++) {
        const uint8_t *base = hbank.data() + (size_t)slot_of[e] * (size_t)N * (size_t)rb;
        for (int pp = 0; pp < pairs[e]; pp++) {
            const int p = hoff[e] + pp;
            for (int n = 0; n < N; n++) {
                double acc = 0.0;
                for (int b = 0; b < K / 256; b++) {
                    const uint8_t *blk = base + (size_t)n * (size_t)rb + (size_t)b * 210;
                    const float d = h2f(((const uint16_t *)(blk + 208))[0]);
                    for (int hf = 0; hf < 2; hf++) {
                        const uint8_t *ql = blk + hf * 64;
                        const uint8_t *qh = blk + 128 + hf * 32;
                        const int8_t *sc = (const int8_t *)(blk + 192 + hf * 8);
                        for (int l = 0; l < 32; l++) {
                            const int is = l / 16;
                            const int q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                            const int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                            const int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                            const int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                            const int base_k = b * 256 + hf * 128;
                            auto xv = [&](int kk) {
                                return (double)((float)hxq[(size_t)p * K + kk] *
                                    h2f(hasa[(size_t)p * ng + (kk >> 5)]));
                            };
                            acc += (double)(d * (float)sc[is + 0] * (float)q1) * xv(base_k + l + 0);
                            acc += (double)(d * (float)sc[is + 2] * (float)q2) * xv(base_k + l + 32);
                            acc += (double)(d * (float)sc[is + 4] * (float)q3) * xv(base_k + l + 64);
                            acc += (double)(d * (float)sc[is + 6] * (float)q4) * xv(base_k + l + 96);
                        }
                    }
                }
                exp[(size_t)p * N + n] = (float)acc;
            }
        }
    }
    if (!ok) fail("dpas_down_q6", "launch declined");
    check_f32("dpas_down_q6", got, exp, 2e-3, 1.0);
    free(dbank, q); free(dxq, q); free(dasa, q); free(dpair, q); free(dact, q);
    free(doff, q); free(dslot, q); free(dna, q); free(dout, q);
}


// Q5_K down fp16 DPAS: raw 176-byte superblocks (d, dmin, 12B scales, qh[32],
// qs[128]); one 32-value group is two K=16 DPAS dots summed, epilogue applies
// step = d*sc and the offset term -dmin*mi*sum(xq*asa).  Two experts with a
// partial 16-row pair tile (5 and 11 pairs).
static void test_dpas_down_q5(queue & q) {
    const int K = 512, N = 32, ng = K / 32;
    const int rb = (K / 256) * 176;
    const int pairs[2] = {5, 11};
    const int np = pairs[0] + pairs[1];
    std::mt19937 rng(91);
    auto f2h = [](float v) -> uint16_t {
        sycl::half h(v);
        uint16_t b;
        std::memcpy(&b, &h, 2);
        return b;
    };
    auto h2f = [](uint16_t b) -> float {
        sycl::half h;
        std::memcpy(&h, &b, 2);
        return (float)h;
    };
    const int n_exp = 2;
    const int slot_of[2] = {2, 0};
    const int nslot = 3;
    std::vector<uint8_t> hbank((size_t)nslot * (size_t)N * (size_t)rb);
    for (auto &v : hbank) v = (uint8_t)(rng() & 0xff);
    for (int e = 0; e < n_exp; e++) {
        uint8_t *base = hbank.data() + (size_t)slot_of[e] * (size_t)N * (size_t)rb;
        for (int n = 0; n < N; n++)
            for (int b = 0; b < K / 256; b++) {
                uint8_t *blk = base + (size_t)n * (size_t)rb + (size_t)b * 176;
                uint16_t d = f2h(0.01f + 0.002f * (float)(rng() % 9));
                uint16_t dm = f2h(0.002f + 0.0005f * (float)(rng() % 7));
                std::memcpy(blk + 0, &d, 2);
                std::memcpy(blk + 2, &dm, 2);
            }
    }
    std::vector<int8_t> hxq((size_t)np * K);
    std::vector<uint16_t> hasa((size_t)np * ng);
    for (auto &v : hxq) v = (int8_t)((int)(rng() % 200) - 100);
    for (auto &v : hasa) v = f2h(0.003f + 0.0002f * (float)(rng() % 20));
    std::vector<int32_t> hpair(np), hoff(n_exp + 1, 0), hact{0, 1}, hslot(nslot, -1), hna{1};
    for (int p = 0; p < np; p++) hpair[p] = p;
    hoff[0] = 0;
    hoff[1] = pairs[0];
    hoff[2] = np;
    // slot_map[expert] = slot id; expert 0 -> slot 2, expert 1 -> slot 0.
    hslot[0] = slot_of[0];
    hslot[1] = slot_of[1];
    hact = {0, 1};
    hna[0] = 2;
    uint8_t *dbank = dalloc<uint8_t>(q, hbank.size());
    up(q, dbank, hbank);
    int8_t *dxq = dalloc<int8_t>(q, hxq.size());
    up(q, dxq, hxq);
    uint16_t *dasa = dalloc<uint16_t>(q, hasa.size());
    up(q, dasa, hasa);
    int32_t *dpair = dalloc<int32_t>(q, hpair.size());
    up(q, dpair, hpair);
    int32_t *dact = dalloc<int32_t>(q, hact.size());
    up(q, dact, hact);
    int32_t *doff = dalloc<int32_t>(q, hoff.size());
    up(q, doff, hoff);
    int32_t *dslot = dalloc<int32_t>(q, hslot.size());
    up(q, dslot, hslot);
    int32_t *dna = dalloc<int32_t>(q, 1);
    up(q, dna, hna);
    float *dout = dalloc<float>(q, (size_t)np * N);
    const bool ok = moe_dpas_down_q5_layer_launch(q, dbank, (size_t)N * (size_t)rb, dslot, doff, dpair,
                                                  dact, dna, n_exp, dxq, dasa, dout, N, K, N, np);
    q.wait_and_throw();
    std::vector<float> got((size_t)np * N);
    dn(q, got, dout);
    std::vector<float> exp((size_t)np * N, 0.f);
    for (int e = 0; e < n_exp; e++) {
        const uint8_t *base = hbank.data() + (size_t)slot_of[e] * (size_t)N * (size_t)rb;
        for (int pp = 0; pp < pairs[e]; pp++) {
            const int p = hoff[e] + pp;
            for (int n = 0; n < N; n++) {
                double acc = 0.0;
                for (int b = 0; b < K / 256; b++) {
                    const uint8_t *blk = base + (size_t)n * (size_t)rb + (size_t)b * 176;
                    const float d = h2f(((const uint16_t *)(blk + 0))[0]);
                    const float dm = h2f(((const uint16_t *)(blk + 2))[0]);
                    const uint8_t *scales = blk + 4;
                    const uint8_t *qh = blk + 16;
                    const uint8_t *qs = blk + 48;
                    for (int sb = 0; sb < 8; sb++) {
                        uint8_t sc8, mi8;
                        get_scale_min_k4(sb, scales, &sc8, &mi8);
                        const float step = d * (float)sc8;
                        const float mf = dm * (float)mi8;
                        for (int k = 0; k < 32; k++) {
                            const int kh = k / 16;
                            const int l = k % 16;
                            const uint8_t qs_b = qs[(sb / 2) * 32 + kh * 16 + l];
                            const int nib = (sb & 1) ? (qs_b >> 4) : (qs_b & 0xF);
                            const int hi = (qh[kh * 16 + l] >> sb) & 1;
                            const int q5 = nib | (hi << 4);
                            const int kk = b * 256 + sb * 32 + k;
                            const float xv = (float)hxq[(size_t)p * K + kk] *
                                h2f(hasa[(size_t)p * ng + (kk >> 5)]);
                            acc += (double)(step * (float)q5 - mf) * (double)xv;
                        }
                    }
                }
                exp[(size_t)p * N + n] = (float)acc;
            }
        }
    }
    if (!ok) fail("dpas_down_q5", "launch declined");
    check_f32("dpas_down_q5", got, exp, 2e-3, 1.0);
    free(dbank, q); free(dxq, q); free(dasa, q); free(dpair, q); free(dact, q);
    free(doff, q); free(dslot, q); free(dna, q); free(dout, q);
}


// Q5_K gate/up fp16 DPAS on separate raw gate/up planes: CSR activation rows
// map pair[p]/top_k, gate into temp, up into h, then silu(gate)*up.  Two
// experts with partial 16-row tiles (5 and 11 pairs).
static void test_dpas_gate_up_q5(queue & q) {
    const int K = 512, N = 16, ng = K / 32, top_k = 2;
    const int rb = (K / 256) * 176;
    const int pairs[2] = {5, 11};
    const int np = pairs[0] + pairs[1];
    const int n_tok = np / top_k;
    std::mt19937 rng(123);
    auto f2h = [](float v) -> uint16_t {
        sycl::half h(v);
        uint16_t b;
        std::memcpy(&b, &h, 2);
        return b;
    };
    auto h2f = [](uint16_t b) -> float {
        sycl::half h;
        std::memcpy(&h, &b, 2);
        return (float)h;
    };
    const int nslot = 3, n_exp = 2;
    const int slot_of[2] = {2, 0};
    std::vector<uint8_t> hg((size_t)nslot * N * rb), hu((size_t)nslot * N * rb);
    for (auto &v : hg) v = (uint8_t)(rng() & 0xff);
    for (auto &v : hu) v = (uint8_t)(rng() & 0xff);
    for (int e = 0; e < n_exp; e++) {
        for (int wh = 0; wh < 2; wh++) {
            std::vector<uint8_t> &hb = wh ? hu : hg;
            uint8_t *base = hb.data() + (size_t)slot_of[e] * N * rb;
            for (int n = 0; n < N; n++)
                for (int b = 0; b < K / 256; b++) {
                    uint8_t *blk = base + (size_t)n * rb + (size_t)b * 176;
                    uint16_t d = f2h(0.01f + 0.002f * (float)(rng() % 9));
                    uint16_t dm = f2h(0.002f + 0.0005f * (float)(rng() % 7));
                    std::memcpy(blk, &d, 2);
                    std::memcpy(blk + 2, &dm, 2);
                }
        }
    }
    std::vector<int8_t> hxq((size_t)n_tok * K);
    std::vector<uint16_t> hasa((size_t)n_tok * ng);
    for (auto &v : hxq) v = (int8_t)((int)(rng() % 200) - 100);
    for (auto &v : hasa) v = f2h(0.003f + 0.0002f * (float)(rng() % 20));
    // CSR pair ids: pair[p] is a pair id, token = pair[p]/top_k.  Use a
    // permutation so top_k mapping is exercised.
    std::vector<int32_t> hpair(np), hoff(n_exp + 1, 0), hact{0, 1}, hslot(nslot, -1), hna{1};
    for (int p = 0; p < np; p++) hpair[p] = (p * 7 + 1) % np;
    hoff[0] = 0;
    hoff[1] = pairs[0];
    hoff[2] = np;
    hslot[0] = slot_of[0];
    hslot[1] = slot_of[1];
    hna[0] = 2;
    uint8_t *dg = dalloc<uint8_t>(q, hg.size());
    up(q, dg, hg);
    uint8_t *du = dalloc<uint8_t>(q, hu.size());
    up(q, du, hu);
    int8_t *dxq = dalloc<int8_t>(q, hxq.size());
    up(q, dxq, hxq);
    uint16_t *dasa = dalloc<uint16_t>(q, hasa.size());
    up(q, dasa, hasa);
    int32_t *dpair = dalloc<int32_t>(q, hpair.size());
    up(q, dpair, hpair);
    int32_t *dact = dalloc<int32_t>(q, hact.size());
    up(q, dact, hact);
    int32_t *doff = dalloc<int32_t>(q, hoff.size());
    up(q, doff, hoff);
    int32_t *dslot = dalloc<int32_t>(q, hslot.size());
    up(q, dslot, hslot);
    int32_t *dna = dalloc<int32_t>(q, 1);
    up(q, dna, hna);
    float *dh = dalloc<float>(q, (size_t)np * N);
    const bool ok = moe_dpas_gate_up_q5_layer_launch(q, dg, (size_t)N * rb, du, (size_t)N * rb, dslot,
                                                     doff, dpair, dact, dna, n_exp, dxq, dasa, dh, N, K, N, np,
                                                     top_k);
    q.wait_and_throw();
    std::vector<float> got((size_t)np * N);
    dn(q, got, dh);
    std::vector<float> exp((size_t)np * N, 0.f);
    auto q5dot = [&](const std::vector<uint8_t> &hb, int e, int tok, int n) {
        const uint8_t *base = hb.data() + (size_t)slot_of[e] * N * rb;
        double acc = 0.0;
        for (int b = 0; b < K / 256; b++) {
            const uint8_t *blk = base + (size_t)n * rb + (size_t)b * 176;
            const float d = h2f(((const uint16_t *)(blk + 0))[0]);
            const float dm = h2f(((const uint16_t *)(blk + 2))[0]);
            const uint8_t *scales = blk + 4;
            const uint8_t *qh = blk + 16;
            const uint8_t *qs = blk + 48;
            for (int sb = 0; sb < 8; sb++) {
                uint8_t sc8, mi8;
                get_scale_min_k4(sb, scales, &sc8, &mi8);
                const float step = d * (float)sc8;
                const float mf = dm * (float)mi8;
                for (int k = 0; k < 32; k++) {
                    const int kh = k / 16, l = k % 16;
                    const uint8_t qs_b = qs[(sb / 2) * 32 + kh * 16 + l];
                    const int q5 = ((sb & 1) ? (qs_b >> 4) : (qs_b & 0xF)) |
                                   (((qh[kh * 16 + l] >> sb) & 1) << 4);
                    const int kk = b * 256 + sb * 32 + k;
                    const float xv = (float)hxq[(size_t)tok * K + kk] *
                                     h2f(hasa[(size_t)tok * ng + (kk >> 5)]);
                    acc += (double)(step * (float)q5 - mf) * (double)xv;
                }
            }
        }
        return (float)acc;
    };
    for (int e = 0; e < n_exp; e++) {
        for (int pp = 0; pp < pairs[e]; pp++) {
            const int p = hoff[e] + pp;
            const int pid = hpair[p];
            const int tok = pid / top_k;
            for (int n = 0; n < N; n++) {
                const float gv = q5dot(hg, e, tok, n);
                const float uv = q5dot(hu, e, tok, n);
                const float sg = gv / (1.f + std::exp(-gv));
                exp[(size_t)pid * N + n] = sg * uv;
            }
        }
    }
    if (!ok) fail("dpas_gate_up_q5", "launch declined");
    check_f32("dpas_gate_up_q5", got, exp, 3e-3, 1.0);
    free(dg, q); free(du, q); free(dxq, q); free(dasa, q); free(dpair, q);
    free(dact, q); free(doff, q); free(dslot, q); free(dna, q); free(dh, q);
}


// Q4_K gate/up int8 DPAS on separate raw 144-byte-superblock planes: CSR
// activation rows map pair[p]/top_k, gate into temp, up into h, then
// silu(gate)*up.  Two experts with partial 16-row tiles (5 and 11 pairs).
static void test_dpas_gate_up_q4(queue & q) {
    const int K = 512, N = 16, ng = K / 32, top_k = 2;
    const int rb = (K / 256) * 144;
    const int pairs[2] = {5, 11};
    const int np = pairs[0] + pairs[1];
    const int n_tok = np / top_k;
    std::mt19937 rng(321);
    auto f2h = [](float v) -> uint16_t {
        sycl::half h(v);
        uint16_t b;
        std::memcpy(&b, &h, 2);
        return b;
    };
    auto h2f = [](uint16_t b) -> float {
        sycl::half h;
        std::memcpy(&h, &b, 2);
        return (float)h;
    };
    const int nslot = 3, n_exp = 2;
    const int slot_of[2] = {2, 0};
    std::vector<uint8_t> hg((size_t)nslot * N * rb), hu((size_t)nslot * N * rb);
    for (auto &v : hg) v = (uint8_t)(rng() & 0xff);
    for (auto &v : hu) v = (uint8_t)(rng() & 0xff);
    for (int e = 0; e < n_exp; e++) {
        for (int wh = 0; wh < 2; wh++) {
            std::vector<uint8_t> &hb = wh ? hu : hg;
            uint8_t *base = hb.data() + (size_t)slot_of[e] * N * rb;
            for (int n = 0; n < N; n++)
                for (int b = 0; b < K / 256; b++) {
                    uint8_t *blk = base + (size_t)n * rb + (size_t)b * 144;
                    uint16_t d = f2h(0.01f + 0.002f * (float)(rng() % 9));
                    uint16_t dm = f2h(0.002f + 0.0005f * (float)(rng() % 7));
                    std::memcpy(blk, &d, 2);
                    std::memcpy(blk + 2, &dm, 2);
                }
        }
    }
    std::vector<int8_t> hxq((size_t)n_tok * K);
    std::vector<uint16_t> hasa((size_t)n_tok * ng);
    for (auto &v : hxq) v = (int8_t)((int)(rng() % 200) - 100);
    for (auto &v : hasa) v = f2h(0.003f + 0.0002f * (float)(rng() % 20));
    std::vector<int32_t> hpair(np), hoff(n_exp + 1, 0), hact{0, 1}, hslot(nslot, -1), hna{2};
    for (int p = 0; p < np; p++) hpair[p] = (p * 7 + 1) % np;
    hoff[0] = 0;
    hoff[1] = pairs[0];
    hoff[2] = np;
    hslot[0] = slot_of[0];
    hslot[1] = slot_of[1];
    uint8_t *dg = dalloc<uint8_t>(q, hg.size());
    up(q, dg, hg);
    uint8_t *du = dalloc<uint8_t>(q, hu.size());
    up(q, du, hu);
    int8_t *dxq = dalloc<int8_t>(q, hxq.size());
    up(q, dxq, hxq);
    uint16_t *dasa = dalloc<uint16_t>(q, hasa.size());
    up(q, dasa, hasa);
    int32_t *dpair = dalloc<int32_t>(q, hpair.size());
    up(q, dpair, hpair);
    int32_t *dact = dalloc<int32_t>(q, hact.size());
    up(q, dact, hact);
    int32_t *doff = dalloc<int32_t>(q, hoff.size());
    up(q, doff, hoff);
    int32_t *dslot = dalloc<int32_t>(q, hslot.size());
    up(q, dslot, hslot);
    int32_t *dna = dalloc<int32_t>(q, 1);
    up(q, dna, hna);
    float *dh = dalloc<float>(q, (size_t)np * N);
    const bool ok = moe_dpas_gate_up_q4_layer_launch(q, dg, (size_t)N * rb, du, (size_t)N * rb, dslot,
                                                     doff, dpair, dact, dna, n_exp, dxq, dasa, dh, N, K, N, np,
                                                     top_k);
    q.wait_and_throw();
    std::vector<float> got((size_t)np * N);
    dn(q, got, dh);
    std::vector<float> exp((size_t)np * N, 0.f);
    auto q4dot = [&](const std::vector<uint8_t> &hb, int e, int tok, int n) {
        const uint8_t *base = hb.data() + (size_t)slot_of[e] * N * rb;
        double acc = 0.0;
        for (int b = 0; b < K / 256; b++) {
            const uint8_t *blk = base + (size_t)n * rb + (size_t)b * 144;
            const float d = h2f(((const uint16_t *)(blk + 0))[0]);
            const float dm = h2f(((const uint16_t *)(blk + 2))[0]);
            const uint8_t *scales = blk + 4;
            const uint8_t *qs = blk + 16;
            for (int sb = 0; sb < 8; sb++) {
                uint8_t sc8, mi8;
                get_scale_min_k4(sb, scales, &sc8, &mi8);
                const float step = d * (float)sc8;
                const float mf = dm * (float)mi8;
                for (int k = 0; k < 32; k++) {
                    const uint8_t qs_b = qs[(sb / 2) * 32 + k];
                    const int q4 = (sb & 1) ? (qs_b >> 4) : (qs_b & 0xF);
                    const int kk = b * 256 + sb * 32 + k;
                    const float xv = (float)hxq[(size_t)tok * K + kk] *
                                     h2f(hasa[(size_t)tok * ng + (kk >> 5)]);
                    acc += (double)(step * (float)q4 - mf) * (double)xv;
                }
            }
        }
        return (float)acc;
    };
    for (int e = 0; e < n_exp; e++) {
        for (int pp = 0; pp < pairs[e]; pp++) {
            const int p = hoff[e] + pp;
            const int pid = hpair[p];
            const int tok = pid / top_k;
            for (int n = 0; n < N; n++) {
                const float gv = q4dot(hg, e, tok, n);
                const float uv = q4dot(hu, e, tok, n);
                const float sg = gv / (1.f + std::exp(-gv));
                exp[(size_t)pid * N + n] = sg * uv;
            }
        }
    }
    if (!ok) fail("dpas_gate_up_q4", "launch declined");
    check_f32("dpas_gate_up_q4", got, exp, 3e-3, 1.0);
    free(dg, q); free(du, q); free(dxq, q); free(dasa, q); free(dpair, q);
    free(dact, q); free(doff, q); free(dslot, q); free(dna, q); free(dh, q);
}


// Opt-in microbenchmark (PF_BENCH_U4_DPAS=1): the fused-u4 bank gate/up DPAS
// kernel (moe_dpas_gate_up_layer_launch) against the grouped-u4 fused DP4A
// kernel on the real 35B shape K=2048, N=512 (N2=1024), 256 experts, 4096
// pairs.  Bank is zero-filled (traffic/schedule only); PF_BENCH_SKEW=1 uses a
// 24/8-pair split across experts; PF_BENCH_SKEW=2 uses a routing-like split
// (eight 100-600-pair hot experts, the other 248 experts at 4-5 pairs).
static void bench_u4_dpas(queue & q) {
    const int K = 2048, N = 512, E = 256, top_k = 8, np = 4096;
    const int N2 = 2 * N, ng = K / 32;
    const size_t vb = (size_t)N2 * (size_t)(K / 2);
    const size_t sb = (size_t)ng * (size_t)N2 * 2;
    const size_t gp = vb + 2 * sb;
    const int n_tok = np / top_k;
    std::printf("bench_u4_dpas: K=%d N=%d E=%d np=%d gp=%zu bytes/bank=%.1f MiB\n", K, N, E, np,
                gp, (double)E * gp / (1024.0 * 1024.0));
    uint8_t *bank = dalloc<uint8_t>(q, (size_t)E * gp);
    q.memset(bank, 0, (size_t)E * gp).wait();
    const int skew = si::env::i32("PF_BENCH_SKEW", 0);
    const int hot[8] = {600, 512, 448, 384, 320, 256, 192, 160};
    std::vector<int32_t> hoff(E + 1), hact(E), hpair((size_t)np);
    int cur = 0;
    for (int e = 0; e < E; e++) {
        hoff[(size_t)e] = cur;
        hact[(size_t)e] = e;
        if (skew == 1) cur += (e < E / 2) ? 24 : 8;
        else if (skew == 2) cur += e < 8 ? hot[e] : (e < 8 + 232 ? 5 : 4);
        else cur += np / E;
    }
    hoff[(size_t)E] = cur;
    for (int i = 0; i < np; i++) hpair[(size_t)i] = i;
    std::vector<int8_t> hxq((size_t)n_tok * K, 1);
    std::vector<uint16_t> hasa((size_t)n_tok * ng, 0x3c00);
    std::vector<float> hxs((size_t)n_tok * ng, 32.f);
    int32_t *doff = dalloc<int32_t>(q, hoff.size()); up(q, doff, hoff);
    int32_t *dact = dalloc<int32_t>(q, hact.size()); up(q, dact, hact);
    int32_t *dpair = dalloc<int32_t>(q, hpair.size()); up(q, dpair, hpair);
    int32_t *dna = dalloc<int32_t>(q, 1); up(q, dna, std::vector<int32_t>{E});
    int8_t *dxq = dalloc<int8_t>(q, hxq.size()); up(q, dxq, hxq);
    uint16_t *dasa = dalloc<uint16_t>(q, hasa.size()); up(q, dasa, hasa);
    float *dxs = dalloc<float>(q, hxs.size()); up(q, dxs, hxs);
    float *dh = dalloc<float>(q, (size_t)np * N);
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    const double macs = (double)np * (double)K * (double)N2;
    bool ok = moe_dpas_gate_up_layer_launch(q, bank, gp, hact.data(), hoff.data(), E, dpair, dxq,
                                             dasa, dxs, dh, N, np + 512, K, N, np, top_k);
    q.wait();
    std::printf("u4 dpas launch %s\n", ok ? "ok" : "DECLINED");
    if (ok) {
        const int iters = 20;
        auto t0 = now();
        for (int it = 0; it < iters; it++)
            ok = ok && moe_dpas_gate_up_layer_launch(q, bank, gp, hact.data(), hoff.data(), E, dpair, dxq,
                                                      dasa, dxs, dh, N, np + 512, K, N, np, top_k);
        q.wait();
        auto t1 = now();
        const double layer_ms = ms(t0, t1) / iters;
        std::printf("u4 dpas gate/up total %.3f ms/layer (%d iters) %.2f T-MAC/s\n", layer_ms, iters,
                    macs / layer_ms / 1e9);
    }
    ok = moe_grp_u4_fused_launch(q, bank, gp, doff, dpair, dact, dna, E, dxq, dasa, dxs, dh, N, K,
                                 N, top_k, false);
    q.wait();
    std::printf("u4 grouped fused launch %s\n", ok ? "ok" : "DECLINED");
    if (ok) {
        const int iters = 5;
        auto t0 = now();
        for (int it = 0; it < iters; it++)
            ok = ok && moe_grp_u4_fused_launch(q, bank, gp, doff, dpair, dact, dna, E, dxq, dasa,
                                                dxs, dh, N, K, N, top_k, false);
        q.wait();
        auto t1 = now();
        const double layer_ms = ms(t0, t1) / iters;
        std::printf("u4 grouped fused gate/up total %.3f ms/layer (%d iters) %.2f T-MAC/s\n", layer_ms,
                    iters, macs / layer_ms / 1e9);
    }
    free(bank, q); free(doff, q); free(dact, q); free(dpair, q); free(dna, q); free(dxq, q);
    free(dasa, q); free(dxs, q); free(dh, q);
}

// Opt-in microbenchmark (PF_BENCH_Q4=1, or PF_BENCH_IQ4=1 for IQ4_XS): 35B
// prefill gate/up shape K=2048, N=512, 256 experts, 4096 pairs.  The bank is
// zero-filled because this measures traffic/schedule only; PF_BENCH_SKEW=1 uses
// a 24/8-pair split across experts instead of 16 uniform pairs.
static void bench_q4_dpas(queue & q) {
    const bool iq4 = si::env::flag("PF_BENCH_IQ4");
    const int K = 2048, N = 512, E = 256, top_k = 8, np = 4096;
    const int ng = K / 32, rb = (K / 256) * (iq4 ? 136 : 144), n_tok = np / top_k;
    const size_t slot_stride = (size_t)N * (size_t)rb;
    const uint32_t qt = iq4 ? 23 : 12;
    std::printf("bench_%s: K=%d N=%d E=%d np=%d rb=%d stride=%zu bytes/bank=%.1f MiB\n",
                iq4 ? "iq4xs" : "q4k", K, N, E, np, rb, slot_stride,
                (double)E * slot_stride / (1024.0 * 1024.0));
    uint8_t *dg = dalloc<uint8_t>(q, (size_t)E * slot_stride);
    uint8_t *du = dalloc<uint8_t>(q, (size_t)E * slot_stride);
    q.memset(dg, 0, (size_t)E * slot_stride).wait();
    q.memset(du, 0, (size_t)E * slot_stride).wait();
    std::vector<int32_t> hoff(E + 1), hact(E), hslot(E);
    const bool skew = si::env::flag("PF_BENCH_SKEW");
    int cur = 0;
    for (int e = 0; e < E; e++) {
        hoff[e] = cur;
        int pe = skew ? ((e < E / 2) ? 24 : 8) : (np / E);
        cur += pe;
        hact[e] = e; hslot[e] = e;
    }
    hoff[E] = cur;
    const int np_eff = skew ? cur : np;
    std::vector<int32_t> hpair((size_t)np_eff);
    for (int i = 0; i < np_eff; i++) hpair[(size_t)i] = i;
    std::vector<int8_t> hxq((size_t)n_tok * K, 1);
    std::vector<uint16_t> hasa((size_t)n_tok * ng, 0x3c00);
    std::vector<float> hxs((size_t)n_tok * ng, 32.f);
    int32_t *doff = dalloc<int32_t>(q, hoff.size()); up(q, doff, hoff);
    int32_t *dpair = dalloc<int32_t>(q, hpair.size()); up(q, dpair, hpair);
    int32_t *dact = dalloc<int32_t>(q, hact.size()); up(q, dact, hact);
    int32_t *dslot = dalloc<int32_t>(q, hslot.size()); up(q, dslot, hslot);
    int32_t *dna = dalloc<int32_t>(q, 1); int32_t na = E; up(q, dna, std::vector<int32_t>{na});
    int8_t *dxq = dalloc<int8_t>(q, hxq.size()); up(q, dxq, hxq);
    uint16_t *dasa = dalloc<uint16_t>(q, hasa.size()); up(q, dasa, hasa);
    float *dxs = dalloc<float>(q, hxs.size()); up(q, dxs, hxs);
    float *dh = dalloc<float>(q, (size_t)np * N);
    auto launch = [&]() -> bool {
        if (iq4)
            return moe_dpas_gate_up_iq4xs_layer_launch(q, dg, slot_stride, du, slot_stride, dslot, doff,
                                                       dpair, dact, dna, E, dxq, dasa, dh, N, K, N, np_eff, top_k);
        return moe_dpas_gate_up_q4_layer_launch(q, dg, slot_stride, du, slot_stride, dslot, doff,
                                                dpair, dact, dna, E, dxq, dasa, dh, N, K, N, np_eff, top_k);
    };
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    bool ok = launch();
    q.wait();
    std::printf("%s dpas launch %s\n", iq4 ? "iq4xs" : "q4k", ok ? "ok" : "DECLINED");
    const int iters = 20;
    auto t0 = now();
    for (int it = 0; it < iters; it++) ok = ok && launch();
    q.wait();
    auto t1 = now();
    std::printf("%s dpas gate/up total %.2f ms/layer (%d iters)\n", iq4 ? "iq4xs" : "q4k",
                ms(t0, t1) / iters, iters);
    ok = ok && moe_grp_gate_up_launch(q, dg, du, dslot, slot_stride, slot_stride, doff, dpair, dact,
                                      dna, E, E, np_eff, dxq, dasa, dxs, dh, N, K, N, top_k, qt, qt, false);
    q.wait();
    const int giters = 5;
    t0 = now();
    for (int it = 0; it < giters; it++)
        ok = ok && moe_grp_gate_up_launch(q, dg, du, dslot, slot_stride, slot_stride, doff, dpair, dact,
                                          dna, E, E, np_eff, dxq, dasa, dxs, dh, N, K, N, top_k, qt, qt, false);
    q.wait();
    t1 = now();
    std::printf("%s raw grouped gate/up total %.2f ms/layer (%d iters) ok=%d\n", iq4 ? "iq4xs" : "q4k",
                ms(t0, t1) / giters, giters, (int)ok);
    free(dg, q); free(du, q); free(doff, q); free(dpair, q); free(dact, q); free(dslot, q);
    free(dna, q); free(dxq, q); free(dasa, q); free(dxs, q); free(dh, q);
}


// IQ4_XS gate/up int8 DPAS on separate raw 136-byte blocks: signed codebook
// expansion, 6-bit sub-block scale (ls-32) and f16 d in the epilogue.  Same
// two-expert/partial-tile fixture as the Q4/Q5 gate/up tests.
static void test_dpas_gate_up_iq4xs(queue & q) {
    const int K = 512, N = 16, ng = K / 32, top_k = 2;
    const int rb = (K / 256) * 136;
    const int pairs[2] = {5, 11};
    const int np = pairs[0] + pairs[1];
    const int n_tok = np / top_k;
    std::mt19937 rng(654);
    auto f2h = [](float v) -> uint16_t {
        sycl::half h(v);
        uint16_t b;
        std::memcpy(&b, &h, 2);
        return b;
    };
    auto h2f = [](uint16_t b) -> float {
        sycl::half h;
        std::memcpy(&h, &b, 2);
        return (float)h;
    };
    const int nslot = 3, n_exp = 2;
    const int slot_of[2] = {2, 0};
    std::vector<uint8_t> hg((size_t)nslot * N * rb), hu((size_t)nslot * N * rb);
    for (auto &v : hg) v = (uint8_t)(rng() & 0xff);
    for (auto &v : hu) v = (uint8_t)(rng() & 0xff);
    for (int e = 0; e < n_exp; e++) {
        for (int wh = 0; wh < 2; wh++) {
            std::vector<uint8_t> &hb = wh ? hu : hg;
            uint8_t *base = hb.data() + (size_t)slot_of[e] * N * rb;
            for (int n = 0; n < N; n++)
                for (int b = 0; b < K / 256; b++) {
                    uint8_t *blk = base + (size_t)n * rb + (size_t)b * 136;
                    uint16_t d = f2h(0.01f + 0.002f * (float)(rng() % 9));
                    std::memcpy(blk, &d, 2);
                }
        }
    }
    std::vector<int8_t> hxq((size_t)n_tok * K);
    std::vector<uint16_t> hasa((size_t)n_tok * ng);
    for (auto &v : hxq) v = (int8_t)((int)(rng() % 200) - 100);
    for (auto &v : hasa) v = f2h(0.003f + 0.0002f * (float)(rng() % 20));
    std::vector<int32_t> hpair(np), hoff(n_exp + 1, 0), hact{0, 1}, hslot(nslot, -1), hna{2};
    for (int p = 0; p < np; p++) hpair[p] = (p * 7 + 1) % np;
    hoff[0] = 0;
    hoff[1] = pairs[0];
    hoff[2] = np;
    hslot[0] = slot_of[0];
    hslot[1] = slot_of[1];
    uint8_t *dg = dalloc<uint8_t>(q, hg.size());
    up(q, dg, hg);
    uint8_t *du = dalloc<uint8_t>(q, hu.size());
    up(q, du, hu);
    int8_t *dxq = dalloc<int8_t>(q, hxq.size());
    up(q, dxq, hxq);
    uint16_t *dasa = dalloc<uint16_t>(q, hasa.size());
    up(q, dasa, hasa);
    int32_t *dpair = dalloc<int32_t>(q, hpair.size());
    up(q, dpair, hpair);
    int32_t *dact = dalloc<int32_t>(q, hact.size());
    up(q, dact, hact);
    int32_t *doff = dalloc<int32_t>(q, hoff.size());
    up(q, doff, hoff);
    int32_t *dslot = dalloc<int32_t>(q, hslot.size());
    up(q, dslot, hslot);
    int32_t *dna = dalloc<int32_t>(q, 1);
    up(q, dna, hna);
    float *dh = dalloc<float>(q, (size_t)np * N);
    const bool ok = moe_dpas_gate_up_iq4xs_layer_launch(q, dg, (size_t)N * rb, du, (size_t)N * rb, dslot,
                                                        doff, dpair, dact, dna, n_exp, dxq, dasa, dh, N, K, N,
                                                        np, top_k);
    q.wait_and_throw();
    std::vector<float> got((size_t)np * N);
    dn(q, got, dh);
    std::vector<float> exp((size_t)np * N, 0.f);
    auto iq4dot = [&](const std::vector<uint8_t> &hb, int e, int tok, int n) {
        const uint8_t *base = hb.data() + (size_t)slot_of[e] * N * rb;
        double acc = 0.0;
        for (int b = 0; b < K / 256; b++) {
            const uint8_t *blk = base + (size_t)n * rb + (size_t)b * 136;
            const float d = h2f(((const uint16_t *)(blk + 0))[0]);
            uint16_t sh;
            std::memcpy(&sh, blk + 2, 2);
            const uint8_t *sl = blk + 4;
            const uint8_t *qs = blk + 8;
            for (int ib = 0; ib < 8; ib++) {
                const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xf) |
                               (((sh >> (2 * ib)) & 3) << 4);
                const float dl = d * (float)(ls - 32);
                const float asa = h2f(hasa[(size_t)tok * ng + (b * 8 + ib)]);
                for (int k = 0; k < 32; k++) {
                    const uint8_t qb = qs[ib * 16 + (k & 15)];
                    const int idx = (k < 16) ? (qb & 15) : (qb >> 4);
                    const int kk = b * 256 + ib * 32 + k;
                    const float xv = (float)hxq[(size_t)tok * K + kk] * asa;
                    acc += (double)dl * (double)kvalues_iq4nl[idx] * (double)xv;
                }
            }
        }
        return (float)acc;
    };
    for (int e = 0; e < n_exp; e++) {
        for (int pp = 0; pp < pairs[e]; pp++) {
            const int p = hoff[e] + pp;
            const int pid = hpair[p];
            const int tok = pid / top_k;
            for (int n = 0; n < N; n++) {
                const float gv = iq4dot(hg, e, tok, n);
                const float uv = iq4dot(hu, e, tok, n);
                const float sg = gv / (1.f + std::exp(-gv));
                exp[(size_t)pid * N + n] = sg * uv;
            }
        }
    }
    if (!ok) fail("dpas_gate_up_iq4xs", "launch declined");
    check_f32("dpas_gate_up_iq4xs", got, exp, 3e-3, 1.0);
    free(dg, q); free(du, q); free(dxq, q); free(dasa, q); free(dpair, q);
    free(dact, q); free(doff, q); free(dslot, q); free(dna, q); free(dh, q);
}

// ---------------------------------------------------------------------------
// PF_MOE_DOWN_TAIL: fused grouped/native routed down + weighted top-k reduce +
// shared-gate tail.  Bit-identical to the existing down kernel followed by
// q4_moe_reduce_gate_combine_launch for Q5_K/Q6_K (decode case 61), Q5_1,
// Q5_1 panel repack and Q8_0, including an unassigned (slot -1) expert whose
// pair contributes the zero row.
static void test_down_tail_fusion(queue & q) {
    const int K = 512, N = 128, ng = K / 32, top_k = 8, n_expert = 8;
    // Active experts are 0..7 in ascending order; pair rank is a permutation
    // so the pair->expert/SLOT mapping is exercised, not the identity.
    std::vector<int32_t> h_act(n_expert + 1), h_off(n_expert + 1), h_pair(top_k), h_nact(1);
    std::vector<int32_t> h_smap(n_expert);
    const int perm[8] = {3, 0, 7, 2, 5, 1, 6, 4};
    for (int e = 0; e < n_expert; e++) {
        h_act[e] = e;
        h_off[e] = e;
        h_pair[e] = perm[e];
        h_smap[e] = (e == 5) ? -1 : ((e * 3) % 8);
    }
    h_act[n_expert] = -1;
    h_off[n_expert] = n_expert;
    h_nact[0] = n_expert;
    // Eight activation rows (one per pair rank), quantized exactly as the
    // grouped kernel consumes them.
    std::vector<int8_t> h_xq((size_t)K * top_k);
    std::vector<uint16_t> h_asa((size_t)ng * top_k);
    std::vector<float> h_xs((size_t)ng * top_k);
    for (int p = 0; p < top_k; p++) {
        std::vector<float> xv((size_t)K);
        for (int i = 0; i < K; i++) xv[(size_t)i] = rnd(p * 5000 + i, 1.5f);
        act a = make_act(xv, K);
        std::memcpy(h_xq.data() + (size_t)p * K, a.xq.data(), (size_t)K);
        std::memcpy(h_asa.data() + (size_t)p * ng, a.asa.data(), (size_t)ng * sizeof(uint16_t));
        std::memcpy(h_xs.data() + (size_t)p * ng, a.xs.data(), (size_t)ng * sizeof(float));
    }
    std::vector<float> h_wts(top_k), h_shared(N), h_sg(1);
    for (int j = 0; j < top_k; j++) h_wts[(size_t)j] = 0.05f + 0.03f * (float)j;
    for (int i = 0; i < N; i++) h_shared[(size_t)i] = rnd(i + 9000, 1.0f);
    h_sg[0] = 0.73f;

    std::vector<int32_t> h_pos(top_k);
    for (int e = 0; e < n_expert; e++) h_pos[(size_t)perm[e]] = e; // rank -> active index (active[e] = e)
    auto ptr_i = [&](const std::vector<int32_t> & h) { return dalloc<int32_t>(q, h.size()); };
    int32_t *d_act = ptr_i(h_act), *d_off = ptr_i(h_off), *d_pair = ptr_i(h_pair), *d_nact = ptr_i(h_nact),
            *d_smap = ptr_i(h_smap), *d_pos = ptr_i(h_pos);
    up(q, d_act, h_act); up(q, d_off, h_off); up(q, d_pair, h_pair); up(q, d_nact, h_nact); up(q, d_smap, h_smap);
    up(q, d_pos, h_pos);
    int8_t *d_xq = dalloc<int8_t>(q, h_xq.size());
    uint16_t *d_asa = dalloc<uint16_t>(q, h_asa.size());
    float *d_xs = dalloc<float>(q, h_xs.size());
    float *d_wts = dalloc<float>(q, h_wts.size());
    float *d_shared = dalloc<float>(q, h_shared.size());
    float *d_sg = dalloc<float>(q, 1);
    float *d_acc = dalloc<float>(q, (size_t)top_k * N);
    float *d_ref = dalloc<float>(q, N);
    float *d_got = dalloc<float>(q, N);
    up(q, d_xq, h_xq); up(q, d_asa, h_asa); up(q, d_xs, h_xs); up(q, d_wts, h_wts); up(q, d_shared, h_shared);
    up(q, d_sg, h_sg);

    const int nsb = K / 256;
    const int q5sb_slots = 8;
    // Build a per-slot bank of random valid blocks.  One bank layout per type
    // is enough because the test is repeated per dtype with its own builder.
    std::vector<uint8_t> raw_bank;
    auto build_blocks = [&](uint32_t dtype, size_t & slot_bytes) -> std::vector<uint8_t> {
        if (dtype == 13) {
            const size_t rb = (size_t)nsb * sizeof(block_q5_K);
            slot_bytes = (size_t)N * rb;
            std::vector<uint8_t> b(slot_bytes * q5sb_slots);
            for (int sl = 0; sl < q5sb_slots; sl++) {
                for (int n = 0; n < N; n++) {
                    for (int sbi = 0; sbi < nsb; sbi++) {
                        const size_t idx = (size_t)sl * N * nsb + (size_t)n * nsb + sbi;
                        auto * blk = (block_q5_K *)(b.data() + idx * sizeof(block_q5_K));
                        blk->d = ggml_float_to_half(0.004f * (float)((idx % 5) + 1));
                        blk->dmin = ggml_float_to_half(0.001f * (float)((idx % 3) + 1));
                        for (int j = 0; j < K_SCALE_SIZE; j++) blk->scales[j] = (uint8_t)((idx * 29 + j * 7) & 0xFF);
                        for (int j = 0; j < QK_K / 8; j++) blk->qh[j] = (uint8_t)((idx * 13 + j * 5) & 0xFF);
                        for (int j = 0; j < QK_K / 2; j++) blk->qs[j] = (uint8_t)((idx * 37 + j * 11) & 0xFF);
                    }
                }
            }
            return b;
        }
        if (dtype == 14) {
            const size_t rb = (size_t)nsb * sizeof(block_q6_K);
            slot_bytes = (size_t)N * rb;
            std::vector<uint8_t> b(slot_bytes * q5sb_slots);
            for (int sl = 0; sl < q5sb_slots; sl++) {
                for (int n = 0; n < N; n++) {
                    for (int sbi = 0; sbi < nsb; sbi++) {
                        const size_t idx = (size_t)sl * N * nsb + (size_t)n * nsb + sbi;
                        auto * blk = (block_q6_K *)(b.data() + idx * sizeof(block_q6_K));
                        blk->d = ggml_float_to_half(0.003f * (float)((idx % 4) + 1));
                        for (int j = 0; j < QK_K / 2; j++) blk->ql[j] = (uint8_t)((idx * 41 + j * 13) & 0xFF);
                        for (int j = 0; j < QK_K / 4; j++) blk->qh[j] = (uint8_t)((idx * 17 + j * 5) & 0xFF);
                        for (int j = 0; j < QK_K / 16; j++)
                            blk->scales[j] = (int8_t)((int)((idx + j) % 9) - 4);
                    }
                }
            }
            return b;
        }
        if (dtype == 7) {
            const size_t rb = (size_t)ng * sizeof(block_q5_1);
            slot_bytes = (size_t)N * rb;
            std::vector<uint8_t> b(slot_bytes * q5sb_slots);
            for (int sl = 0; sl < q5sb_slots; sl++) {
                for (int n = 0; n < N; n++) {
                    for (int g = 0; g < ng; g++) {
                        const size_t idx = (size_t)sl * N * ng + (size_t)n * ng + g;
                        auto * blk = (block_q5_1 *)(b.data() + idx * sizeof(block_q5_1));
                        blk->d = ggml_float_to_half(0.004f * (float)((idx % 5) + 1));
                        blk->m = ggml_float_to_half(0.001f * (float)((idx % 3) + 1));
                        const uint32_t qh = (uint32_t)(idx * 2654435761u);
                        std::memcpy(blk->qh, &qh, 4);
                        for (int j = 0; j < 16; j++) blk->qs[j] = (uint8_t)((idx * 37 + j * 11) & 0xFF);
                    }
                }
            }
            return b;
        }
        // Q8_0
        {
            const size_t rb = (size_t)ng * sizeof(block_q8_0);
            slot_bytes = (size_t)N * rb;
            std::vector<uint8_t> b(slot_bytes * q5sb_slots);
            for (int sl = 0; sl < q5sb_slots; sl++) {
                for (int n = 0; n < N; n++) {
                    for (int g = 0; g < ng; g++) {
                        const size_t idx = (size_t)sl * N * ng + (size_t)n * ng + g;
                        auto * blk = (block_q8_0 *)(b.data() + idx * sizeof(block_q8_0));
                        blk->d = ggml_float_to_half(0.003f * (float)((idx % 4) + 1));
                        for (int j = 0; j < 32; j++) blk->qs[j] = (int8_t)((int)((idx * 53 + j * 7) % 251) - 125);
                    }
                }
            }
            return b;
        }
    };

    auto run_case = [&](const char * name, uint32_t dtype, bool q5sb, bool use_pos) {
        size_t slot_bytes = 0;
        std::vector<uint8_t> bank = build_blocks(dtype, slot_bytes);
        if (dtype == 7 && q5sb) {
            // Repack each slot's raw plane into the 128-value panel layout.
            std::vector<uint8_t> packed(slot_bytes * q5sb_slots);
            for (int sl = 0; sl < q5sb_slots; sl++) {
                q5_1_sb_pack(bank.data() + (size_t)sl * slot_bytes, K, N, 1, packed.data() + (size_t)sl * slot_bytes);
            }
            bank.swap(packed);
        }
        uint8_t *d_bank = dalloc<uint8_t>(q, bank.size());
        up(q, d_bank, bank);
        // Reference: zero the acc rows, run the existing down kernel, then the
        // existing tail kernel.
        std::vector<float> zero((size_t)top_k * N, 0.f);
        up(q, d_acc, zero);
        up(q, d_ref, std::vector<float>(N, -9.f));
        up(q, d_got, std::vector<float>(N, -9.f));
        if (dtype == 13 || dtype == 14) {
            const bool okd = moe_grp_down_launch(q, d_bank, d_smap, slot_bytes, d_off, d_pair, d_act, d_nact, n_expert,
                                                 n_expert, top_k, d_xq, d_asa, d_xs, d_acc, N, N, K, dtype, true, top_k);
            if (!okd) {
                fail(name, "old down declined");
                free(d_bank, q);
                return;
            }
        } else if (dtype == 7) {
            if (q5sb) {
                moe_down_q5_1_sb_launch(q, d_bank, d_smap, slot_bytes, d_off, d_pair, d_act, d_nact, n_expert, n_expert,
                                        top_k, d_xq, d_asa, d_xs, d_acc, N, N, K);
            } else {
                moe_down_q5_1_launch(q, d_bank, d_smap, slot_bytes, d_off, d_pair, d_act, d_nact, n_expert, n_expert,
                                     top_k, d_xq, d_asa, d_xs, d_acc, N, N, K);
            }
        } else {
            moe_down_q8_0_launch(q, d_bank, d_smap, slot_bytes, d_off, d_pair, d_act, d_nact, n_expert, n_expert,
                                 top_k, d_xq, d_asa, d_xs, d_acc, N, N, K);
        }
        q4_moe_reduce_gate_combine_launch(q, d_acc, d_wts, top_k, 1, N, nullptr, GGML_TYPE_F32, nullptr, N, d_shared,
                                          N, nullptr, 0, nullptr, d_ref, N, d_sg);
        const bool ok = moe_grp_down_tail_launch(q, d_bank, d_smap, slot_bytes, d_off, d_pair, d_act, d_nact, n_expert,
                                                 n_expert, top_k, d_xq, d_asa, d_xs, d_wts, d_shared, d_sg, d_got,
                                                 N, K, top_k, dtype, q5sb, use_pos ? d_pos : nullptr);
        std::vector<float> ref(N), got(N);
        dn(q, ref, d_ref);
        dn(q, got, d_got);
        int bad = 0;
        float maxd = 0.f;
        for (int i = 0; i < N; i++) {
            const uint32_t a = [&] { uint32_t u; std::memcpy(&u, &ref[(size_t)i], 4); return u; }();
            const uint32_t b = [&] { uint32_t u; std::memcpy(&u, &got[(size_t)i], 4); return u; }();
            if (a != b) bad++;
            maxd = std::max(maxd, std::fabs(ref[(size_t)i] - got[(size_t)i]));
        }
        printf("%-34s %s (launch=%d, bitdiff=%d/%d max|d|=%.3g)\n", name,
               ok && bad == 0 ? "OK (bit-exact)" : "FAIL", (int)ok, bad, N, (double)maxd);
        if (!(ok && bad == 0)) g_fail++;
        free(d_bank, q);
    };
    run_case("down_tail_fused Q5_K", 13, false, true);
    run_case("down_tail_fused Q5_K scan", 13, false, false);
    run_case("down_tail_fused Q6_K", 14, false, true);
    run_case("down_tail_fused Q5_1", 7, false, true);
    run_case("down_tail_fused Q5_1 panel", 7, true, true);
    run_case("down_tail_fused Q8_0", 8, false, true);

    free(d_act, q); free(d_off, q); free(d_pair, q); free(d_nact, q); free(d_smap, q); free(d_pos, q);
    free(d_xq, q); free(d_asa, q); free(d_xs, q); free(d_wts, q); free(d_shared, q); free(d_sg, q);
    free(d_acc, q); free(d_ref, q); free(d_got, q);
}

// Q8_0 grouped gate/up straight from the native blocks with the quantized
// activation tile (the MTP draft sidecar's expert path).  The reference does
// the same integer dp4a dot and per-group scale product in double.
static void test_moe_gate_up_q8_0(queue & q) {
    const int K = 512, N = 64, n_expert = 2, top_k = 2, n_pairs = 2, ng = K / 32;
    const size_t nb = (size_t)N * (size_t)ng;
    std::mt19937 rng(0x8a17u);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    auto rnd = [&](int i) { return u(rng) + (float)((i * 13) % 7) * 0.01f; };
    std::vector<block_q8_0> g((size_t)n_expert * nb), uq((size_t)n_expert * nb);
    for (int e = 0; e < n_expert; e++) {
        for (size_t j = 0; j < nb; j++) {
            block_q8_0 & a = g[(size_t)e * nb + j];
            block_q8_0 & b = uq[(size_t)e * nb + j];
            a.d = ggml_float_to_half(0.003f * (float)(((int)j % 9) + 1));
            b.d = ggml_float_to_half(0.004f * (float)(((int)j % 7) + 1));
            for (int i = 0; i < 32; i++) {
                a.qs[i] = (int8_t)((int)(((int)j * 31 + i * 5) % 255) - 127);
                b.qs[i] = (int8_t)((int)(((int)j * 17 + i * 11) % 255) - 127);
            }
        }
    }
    std::vector<float> x((size_t)K);
    for (size_t i = 0; i < x.size(); i++) x[i] = rnd((int)i + 3100);
    act a = make_act(x, K);
    int32_t * d_off = dalloc<int32_t>(q, 3), *d_pair = dalloc<int32_t>(q, 2), *d_act = dalloc<int32_t>(q, 2),
            *d_nact = dalloc<int32_t>(q, 1), *d_smap = dalloc<int32_t>(q, n_expert);
    // Expert 1 owns pair 0, expert 0 owns pair 1 (pair order is the scatter's).
    up(q, d_off, std::vector<int32_t>{0, 1, 2});
    up(q, d_pair, std::vector<int32_t>{0, 1});
    up(q, d_act, std::vector<int32_t>{1, 0});
    up(q, d_nact, std::vector<int32_t>{2});
    up(q, d_smap, std::vector<int32_t>{0, 1});
    int8_t * d_xq = dalloc<int8_t>(q, K);
    uint16_t * d_asa = dalloc<uint16_t>(q, ng);
    up(q, d_xq, a.xq);
    up(q, d_asa, a.asa);
    std::vector<uint8_t> gb(g.size() * sizeof(block_q8_0)), ub(uq.size() * sizeof(block_q8_0));
    std::memcpy(gb.data(), g.data(), gb.size());
    std::memcpy(ub.data(), uq.data(), ub.size());
    uint8_t * d_bg = dalloc<uint8_t>(q, gb.size());
    uint8_t * d_bu = dalloc<uint8_t>(q, ub.size());
    up(q, d_bg, gb);
    up(q, d_bu, ub);
    float * d_h = dalloc<float>(q, (size_t)n_pairs * N);
    moe_gate_up_q8_0_launch(q, d_bg, d_bu, d_smap, nb * sizeof(block_q8_0), nb * sizeof(block_q8_0), d_off, d_pair,
                            d_act, d_nact, 2, d_xq, d_asa, d_h, N, K, N, top_k);
    std::vector<float> got((size_t)n_pairs * N);
    dn(q, got, d_h);
    // pair 0 -> expert 1, pair 1 -> expert 0 (active[] order).
    const int pe[2] = {1, 0};
    std::vector<float> exp((size_t)n_pairs * N);
    for (int p = 0; p < n_pairs; p++) {
        const int e = pe[p];
        for (int n = 0; n < N; n++) {
            double sg = 0, su = 0;
            for (int gr = 0; gr < ng; gr++) {
                const block_q8_0 & bg = g[(size_t)e * nb + (size_t)n * ng + gr];
                const block_q8_0 & bu = uq[(size_t)e * nb + (size_t)n * ng + gr];
                int32_t qg = 0, qu = 0;
                for (int i = 0; i < 32; i++) {
                    qg += (int32_t)bg.qs[i] * a.xq[gr * 32 + i];
                    qu += (int32_t)bu.qs[i] * a.xq[gr * 32 + i];
                }
                const double A = ggml_half_to_float(a.asa[gr]);
                sg += A * ggml_half_to_float(bg.d) * qg;
                su += A * ggml_half_to_float(bu.d) * qu;
            }
            const double sil = sg / (1.0 + std::exp(-sg));
            exp[(size_t)p * N + n] = (float)(sil * su);
        }
    }
    check_f32("moe_gate_up_q8_0_launch", got, exp, 1e-5, 1e-3);
    free(d_off, q); free(d_pair, q); free(d_act, q); free(d_nact, q); free(d_smap, q);
    free(d_xq, q); free(d_asa, q); free(d_bg, q); free(d_bu, q); free(d_h, q);
}

// Fused gate+up prefill over the fused u4/cb4 bank: one launch must equal the
// two-launch gate-then-up path (same bank, same group arithmetic) on a CSR
// with a 40-pair (two-tile) expert plus 4-pair tails and scattered pair ids.
static void test_fused_gu_grouped(queue & q) {
    const int K = 256, N = 128, ng = K / 32, top_k = 2;
    const std::vector<int> sizes = {40, 4, 4};
    const int np = 48, n_tok = np / top_k;
    std::vector<int32_t> off = {0, sizes[0], sizes[0] + sizes[1], np};
    std::vector<int32_t> pair((size_t)np), active = {0, 1, 2};
    for (int i = 0; i < np; i++) pair[(size_t)i] = i;
    std::mt19937 prng(77);
    std::shuffle(pair.begin(), pair.end(), prng);
    int32_t * d_off = dalloc<int32_t>(q, 4), *d_pair = dalloc<int32_t>(q, np),
            *d_active = dalloc<int32_t>(q, 3), *d_nact = dalloc<int32_t>(q, 1);
    up(q, d_off, off); up(q, d_pair, pair); up(q, d_active, active);
    const int32_t na = 3;
    up(q, d_nact, std::vector<int32_t>{na});
    std::vector<float> xall((size_t)n_tok * K);
    for (int r = 0; r < n_tok; r++)
        for (int i = 0; i < K; i++) xall[(size_t)r * K + i] = rnd(r * 977 + i + 1600);
    std::vector<int8_t> hxq((size_t)n_tok * K);
    std::vector<uint16_t> hasa((size_t)n_tok * ng);
    std::vector<float> hxs((size_t)n_tok * ng);
    for (int r = 0; r < n_tok; r++) {
        std::vector<float> xr(xall.begin() + (size_t)r * K, xall.begin() + (size_t)(r + 1) * K);
        act a = make_act(xr, K);
        std::memcpy(&hxq[(size_t)r * K], a.xq.data(), (size_t)K);
        std::memcpy(&hasa[(size_t)r * ng], a.asa.data(), (size_t)ng * sizeof(uint16_t));
        std::memcpy(&hxs[(size_t)r * ng], a.xs.data(), (size_t)ng * sizeof(float));
    }
    int8_t * d_xq = dalloc<int8_t>(q, hxq.size());
    uint16_t * d_asa = dalloc<uint16_t>(q, hasa.size());
    float * d_xs = dalloc<float>(q, hxs.size());
    up(q, d_xq, hxq); up(q, d_asa, hasa); up(q, d_xs, hxs);

    auto run_pair = [&](const char * label, const std::vector<uint8_t> & bank, size_t plane, bool cb4) {
        uint8_t * d_bank = dalloc<uint8_t>(q, bank.size());
        up(q, d_bank, bank);
        float * d_ref = dalloc<float>(q, (size_t)np * N);
        float * d_fus = dalloc<float>(q, (size_t)np * N);
        float * d_seq = dalloc<float>(q, (size_t)np * N);
        std::vector<float> sent((size_t)np * N, -777.f);
        up(q, d_ref, sent); up(q, d_fus, sent); up(q, d_seq, sent);
        bool ok = cb4
                      ? moe_grp_cb4_launch(q, d_bank, plane, d_off, d_pair, d_active, d_nact, 3, d_xq, d_asa, d_xs,
                                           d_ref, N, K, N, top_k, nullptr, 0, false)
                      : moe_grp_u4_launch(q, d_bank, plane, d_off, d_pair, d_active, d_nact, 3, d_xq, d_asa, d_xs,
                                          d_ref, N, K, N, top_k, nullptr, 0, false);
        if (ok) {
            ok = cb4
                     ? moe_grp_cb4_launch(q, d_bank, plane, d_off, d_pair, d_active, d_nact, 3, d_xq, d_asa, d_xs,
                                          d_ref, N, K, N, top_k, d_ref, 1, false)
                     : moe_grp_u4_launch(q, d_bank, plane, d_off, d_pair, d_active, d_nact, 3, d_xq, d_asa, d_xs,
                                         d_ref, N, K, N, top_k, d_ref, 1, false);
        }
        const bool fus = ok && moe_grp_u4_fused_launch(q, d_bank, plane, d_off, d_pair, d_active, d_nact, 3,
                                                      d_xq, d_asa, d_xs, d_fus, N, K, N, top_k, cb4, nullptr);
        setenv("PF_MOE_U4_FUSE_SEQ", "1", 1);
        const bool seq = ok && moe_grp_u4_fused_launch(q, d_bank, plane, d_off, d_pair, d_active, d_nact, 3,
                                                      d_xq, d_asa, d_xs, d_seq, N, K, N, top_k, cb4, nullptr);
        unsetenv("PF_MOE_U4_FUSE_SEQ");
        q.wait();
        std::vector<float> ref((size_t)np * N), got((size_t)np * N), seqgot((size_t)np * N);
        dn(q, ref, d_ref); dn(q, got, d_fus); dn(q, seqgot, d_seq);
        if (!ok || !fus || !seq) {
            fail(label, !ok ? "two-launch declined" : (!fus ? "fused declined" : "fused-seq declined"));
        } else {
            auto cmp = [&](const char * tag, const std::vector<float> & val) {
                double maxd = 0, maxv = 0;
                int diff = 0;
                for (size_t i = 0; i < ref.size(); i++) {
                    maxd = std::max(maxd, (double)std::fabs(val[i] - ref[i]));
                    maxv = std::max(maxv, (double)std::fabs(ref[i]));
                    diff += val[i] != ref[i];
                }
                const bool same = maxd <= 1e-6 * std::max(1.0, maxv);
                std::printf("%-34s %-4s n=%zu max|d|=%.3e (%d elem-diff) %s\n", label, tag, ref.size(), maxd,
                            diff, same ? (diff ? "OK" : "OK (bit-exact)") : "FAIL");
                if (!same) g_fail++;
            };
            cmp("fused", got);
            cmp("fused-seq", seqgot);
        }
        free(d_bank, q); free(d_ref, q); free(d_fus, q); free(d_seq, q);
    };

    {
        auto bg = make_q4k(N, K);
        auto bu = make_q4k(N, K);
        for (size_t n = 0; n < bu.size(); n++)
            for (int i = 0; i < QK_K / 2; i++) bu[n].qs[i] ^= (uint8_t)(0x3C + n + 5 * i);
        w4t wg, wu;
        if (w4_pack(12, bg.data(), K, N, wg) && w4_pack(12, bu.data(), K, N, wu)) {
            const size_t vb = (size_t)N * (K / 2);
            const size_t plane = 2 * vb + 2 * (size_t)ng * (2 * N) * 2;
            std::vector<uint8_t> bank(plane, 0);
            std::memcpy(bank.data(), wg.vals.data(), wg.vals.size());
            std::memcpy(bank.data() + vb, wu.vals.data(), wu.vals.size());
            uint16_t * sc = reinterpret_cast<uint16_t *>(bank.data() + 2 * vb);
            uint16_t * of = sc + (size_t)ng * 2 * N;
            for (int g = 0; g < ng; g++) {
                std::memcpy(sc + (size_t)g * 2 * N, wg.scale.data() + (size_t)g * N, (size_t)N * 2);
                std::memcpy(sc + (size_t)g * 2 * N + N, wu.scale.data() + (size_t)g * N, (size_t)N * 2);
                std::memcpy(of + (size_t)g * 2 * N, wg.off.data() + (size_t)g * N, (size_t)N * 2);
                std::memcpy(of + (size_t)g * 2 * N + N, wu.off.data() + (size_t)g * N, (size_t)N * 2);
            }
            run_pair("moe_grp_u4_fused_launch", bank, plane, false);
        } else {
            fail("moe_grp_u4_fused_launch", "w4_pack");
        }
    }
    {
        auto bg = make_iq4xs(N, K);
        auto bu = make_iq4xs(N, K);
        for (size_t n = 0; n < bu.size(); n++)
            for (int i = 0; i < QK_K / 2; i++) bu[n].qs[i] ^= (uint8_t)(0x1D + n + 3 * i);
        cb4t cg, cu;
        if (cb4_pack(23, bg.data(), K, N, cg) && cb4_pack(23, bu.data(), K, N, cu)) {
            const size_t vb = (size_t)N * (K / 2);
            const size_t plane = 2 * vb + 2 * (size_t)ng * (2 * N) * 2;
            std::vector<uint8_t> bank(plane, 0);
            std::memcpy(bank.data(), cg.idx.data(), cg.idx.size());
            std::memcpy(bank.data() + vb, cu.idx.data(), cu.idx.size());
            uint16_t * sc = reinterpret_cast<uint16_t *>(bank.data() + 2 * vb);
            for (int g = 0; g < ng; g++) {
                std::memcpy(sc + (size_t)g * 2 * N, cg.scale.data() + (size_t)g * N, (size_t)N * 2);
                std::memcpy(sc + (size_t)g * 2 * N + N, cu.scale.data() + (size_t)g * N, (size_t)N * 2);
            }
            run_pair("moe_grp_u4_fused_launch cb4", bank, plane, true);
        } else {
            fail("moe_grp_u4_fused_launch cb4", "cb4_pack");
        }
    }
    free(d_off, q); free(d_pair, q); free(d_active, q); free(d_nact, q);
    free(d_xq, q); free(d_asa, q); free(d_xs, q);
}

int main() {
    setenv("PF_ATTN_XMX_MIN", "1", 1);
    setenv("PF_KVSTORE_SUM", "1", 1);
    // make the mixed Q8_0/F32 group eligible on any card (the planner's real
    // gates are per-card row thresholds)
    setenv("PF_Q4_GEMV8_SPLIT_ROWS", "1", 1);
    setenv("PF_Q4_F32_SPLIT", "1", 1);
    try {
        queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
        std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        // Run before test_grouped_down_hoist: both read the process-cached
        // PF_MOE_DOWN_HOIST profile_flag, and that test's mid-process setenv
        // arm would otherwise pin the cache to 0 for this later case.
        test_down_tail_fusion(q);
        test_i8_down(q);
        test_u4_gemv_and_grouped(q);
        test_u4_gemv_fused(q);
        test_cb4_grouped(q);
        test_fused_gu_grouped(q);
        test_fused_gateup_siluq(q);
        test_grp_q5_siluq(q);
        moe_dpas_release(q); // no scratch yet: must be a safe no-op
        // PF_SKIP_DPAS lets a host-side unit sweep isolate the non-DPAS
        // kernels without running the pre-existing DPAS cases on this link.
        if (!si::env::flag("PF_SKIP_DPAS") && si::dev::has_dpas_for_queue(q)) {
            if (si::env::flag("PF_BENCH_U4_DPAS")) bench_u4_dpas(q);
            if (si::env::flag("PF_BENCH_Q4") || si::env::flag("PF_BENCH_IQ4")) bench_q4_dpas(q);
            test_dpas_gate_up(q);
            test_dpas_gate_up_cb4(q);
            test_dpas_down_q6(q);
            test_dpas_down_q5(q);
            test_dpas_gate_up_q5(q);
            test_dpas_gate_up_q4(q);
            test_dpas_gate_up_iq4xs(q);
            test_dpas_gate_up_iq4xs(q);
        } else {
            std::printf("%-34s SKIP (no DPAS on this device)\n", "dpas_*");
        }
        moe_dpas_release(q); // frees the queue's DPAS scratch
        moe_dpas_release(q); // idempotent second release
        test_native_down(q);
        test_moe_gate_up_q8_0(q);
        test_grouped_gate_up(q);
        test_grouped_gate_up_iq4xs(q);
        test_grouped_down_hoist(q);
        test_grouped_down_hoist_m2(q);
        test_row_gemv(q);
        test_row_gate_up(q);
        test_gemv_mix_and_kv(q);
    } catch (const sycl::exception & e) {
        std::printf("SYCL exception: %s\n", e.what());
        return 1;
    }
    if (g_fail) {
        std::printf("test_kernel_units_moe2: FAILURES: %d\n", g_fail);
        return 1;
    }
    std::printf("test_kernel_units_moe2: all units OK\n");
    return 0;
}
