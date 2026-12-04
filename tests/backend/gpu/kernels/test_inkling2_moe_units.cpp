// Model-free unit tests for the CSR routed-expert kernels in
// src/backend/gpu/kernels/inkling2_moe.cpp.  Each case builds synthetic
// weights, a synthetic CSR grouping and activations, runs one launcher and
// compares against a scalar reference written here.  The references decode the
// GGUF block layouts independently of the device code (the NVFP4 one uses the
// shared quant.h dequantizer, the Q5_K/Q8_0 ones are copied below).
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "inkling2_moe.h"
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
    std::printf("%-36s n=%-5zu max|exp|=%.4f max|diff|=%.2e %s\n", name, got.size(), maxv, maxd, ok ? "OK" : "FAIL");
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

// pair-id -> expert assignment (n_pairs entries), then the CSR arrays the engine
// builds: off[] is the per-expert slot range, pair[slot] is the x row (token),
// pos[pair_id] is the slot.
struct CsrHost {
    int n_expert = 0;
    int n_pairs = 0;
    int topk = 1;
    std::vector<int32_t> off, pair, pos, pid; // pid[slot] = originating pair id
};

static CsrHost build_csr(int n_expert, const std::vector<int> & assign, int topk) {
    CsrHost c;
    c.n_expert = n_expert;
    c.n_pairs = (int)assign.size();
    c.topk = topk;
    c.off.assign((size_t)n_expert + 1, 0);
    for (int p = 0; p < c.n_pairs; p++) {
        c.off[(size_t)assign[(size_t)p] + 1]++;
    }
    for (int e = 0; e < n_expert; e++) {
        c.off[(size_t)e + 1] += c.off[(size_t)e];
    }
    std::vector<int32_t> cur(c.off.begin(), c.off.end() - 1);
    c.pair.resize((size_t)c.n_pairs);
    c.pos.resize((size_t)c.n_pairs);
    c.pid.resize((size_t)c.n_pairs);
    for (int p = 0; p < c.n_pairs; p++) {
        const int e = assign[(size_t)p];
        const int s = cur[(size_t)e]++;
        c.pid[(size_t)s] = p;
        c.pair[(size_t)s] = p / topk; // x row of this slot
        c.pos[(size_t)p] = s;
    }
    return c;
}

// ------------------------------------------------------- scalar Q5_K / Q8_0
static void scalar_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

static void scalar_q5k_row(const uint8_t * row, int K, std::vector<float> & y) {
    for (int sb = 0; sb < K / 256; sb++) {
        const block_q5_K * x = reinterpret_cast<const block_q5_K *>(row + (size_t)sb * 176);
        const float d = ggml_half_to_float(x->d);
        const float mn = ggml_half_to_float(x->dmin);
        const uint8_t * ql = x->qs;
        const uint8_t * qh = x->qh;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc0, m0, sc1, m1;
            scalar_scale_min_k4(is + 0, x->scales, &sc0, &m0);
            scalar_scale_min_k4(is + 1, x->scales, &sc1, &m1);
            const float d1 = d * sc0, m1f = mn * m0;
            const float d2 = d * sc1, m2f = mn * m1;
            const size_t base = (size_t)sb * 256 + (size_t)j;
            for (int l = 0; l < 32; l++) {
                y[base + (size_t)l] = d1 * (float)((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1f;
            }
            for (int l = 0; l < 32; l++) {
                y[base + 32 + (size_t)l] = d2 * (float)((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2f;
            }
            ql += 32;
            is += 2;
            u1 = (uint8_t)(u1 << 2);
            u2 = (uint8_t)(u2 << 2);
        }
    }
}

static void scalar_q8_row(const uint8_t * row, int K, std::vector<float> & y) {
    for (int b = 0; b < K / 32; b++) {
        const block_q8_0 * x = reinterpret_cast<const block_q8_0 *>(row + (size_t)b * 34);
        const float d = ggml_half_to_float(x->d);
        for (int i = 0; i < 32; i++) {
            y[(size_t)b * 32 + (size_t)i] = d * (float)x->qs[i];
        }
    }
}

static void scalar_nvfp4_row(const uint8_t * row, int K, std::vector<float> & y) {
    for (int b = 0; b < K / 64; b++) {
        dequantize_block_nvfp4(reinterpret_cast<const block_nvfp4 *>(row + (size_t)b * 36), &y[(size_t)b * 64]);
    }
}

static float dot(const std::vector<float> & w, const std::vector<float> & x, size_t xoff) {
    float a = 0.f;
    for (size_t i = 0; i < w.size(); i++) {
        a += w[i] * x[xoff + i];
    }
    return a;
}

// --------------------------------------------------------------- gate / up
static void test_nvfp4_gate_up(queue & q) {
    const int E = 5, n_ff = 3, N = 2 * n_ff, K = 2304, topk = 2, n_tok = 5, x_stride = K + 3;
    const int nb = K / 64;
    // Experts 1 and 3 have zero slots; expert 4 is the tail group.  The
    // assignment is shuffled so the CSR order differs from pair-id order.
    const std::vector<int> assign = {2, 0, 4, 2, 0, 4, 2, 4, 0, 4};
    const CsrHost c = build_csr(E, assign, topk);
    const size_t plane = (size_t)N * (size_t)nb * 36;

    std::vector<uint8_t> base((size_t)E * plane);
    for (int e = 0; e < E; e++) {
        for (int r = 0; r < N; r++) {
            uint8_t * row = base.data() + (size_t)e * plane + (size_t)r * (size_t)nb * 36;
            for (int b = 0; b < nb; b++) {
                uint8_t * blk = row + (size_t)b * 36;
                for (int s = 0; s < 4; s++) {
                    blk[s] = (uint8_t)(0x38 + ((e + r + b + s) % 3)); // ~1.0 UE4M3
                }
                for (int j = 0; j < 32; j++) {
                    const uint8_t lo = (uint8_t)((j * 7 + e * 3 + r + b) & 0xF);
                    const uint8_t hi = (uint8_t)((j * 5 + e + r * 2 + b) & 0xF);
                    blk[4 + j] = (uint8_t)(lo | (hi << 4));
                }
            }
        }
    }
    std::vector<float> scales((size_t)E);
    for (int e = 0; e < E; e++) scales[(size_t)e] = 0.5f + 0.25f * (float)e;
    std::vector<float> x((size_t)n_tok * (size_t)x_stride);
    for (size_t i = 0; i < x.size(); i++) x[i] = rnd((int)i + 17);

    std::vector<float> got((size_t)c.n_pairs * N), exp((size_t)c.n_pairs * N, 0.f);
    for (int e = 0; e < E; e++) {
        for (int r = 0; r < N; r++) {
            const uint8_t * row = base.data() + (size_t)e * plane + (size_t)r * (size_t)nb * 36;
            std::vector<float> wf((size_t)K);
            scalar_nvfp4_row(row, K, wf);
            for (int s = c.off[(size_t)e]; s < c.off[(size_t)e + 1]; s++) {
                const size_t xo = (size_t)c.pair[(size_t)s] * (size_t)x_stride;
                exp[(size_t)s * N + r] = scales[(size_t)e] * dot(wf, x, xo);
            }
        }
    }

    auto db = dev<uint8_t>(q, base.size());
    auto doff = dev<int32_t>(q, c.off.size());
    auto dpair = dev<int32_t>(q, c.pair.size());
    auto dsc = dev<float>(q, scales.size());
    auto dx = dev<float>(q, x.size());
    auto dgu = dev<float>(q, got.size());
    up(q, db, base);
    up(q, doff, c.off);
    up(q, dpair, c.pair);
    up(q, dsc, scales);
    up(q, dx, x);
    ink_nvfp4_csr_gate_up_launch(q, db, plane, doff, dpair, dsc, dx, dgu, K, N, c.n_pairs, x_stride, E);
    down(q, got, dgu);
    check("ink_nvfp4_csr_gate_up", got, exp, 2e-4);
    free(db, q);
    free(doff, q);
    free(dpair, q);
    free(dsc, q);
    free(dx, q);
    free(dgu, q);
}

static void test_q5k_gate_up(queue & q) {
    const int E = 5, n_ff = 3, N = 2 * n_ff, K = 2304, topk = 2, n_tok = 5, x_stride = K + 1;
    const int nsb = K / 256;
    const std::vector<int> assign = {3, 0, 4, 1, 0, 4, 3, 4, 0, 4};
    const CsrHost c = build_csr(E, assign, topk);
    const size_t plane = (size_t)N * (size_t)nsb * 176;

    std::vector<uint8_t> base((size_t)E * plane);
    for (int e = 0; e < E; e++) {
        for (int r = 0; r < N; r++) {
            uint8_t * row = base.data() + (size_t)e * plane + (size_t)r * (size_t)nsb * 176;
            for (int sb = 0; sb < nsb; sb++) {
                block_q5_K * blk = reinterpret_cast<block_q5_K *>(row + (size_t)sb * 176);
                blk->d = (uint16_t)(0x3C00 + (uint16_t)((e + r + sb) % 3) * 0x0100); // ~1.0..1.25
                blk->dmin = 0x3000;                                                 // 0.125
                for (int i = 0; i < 12; i++) blk->scales[i] = (uint8_t)((i * 13 + e * 7 + r * 3 + sb) & 0xFF);
                for (int i = 0; i < 32; i++) blk->qh[i] = (uint8_t)((i * 11 + e * 5 + r * 7 + sb * 9) & 0xFF);
                for (int i = 0; i < 128; i++) blk->qs[i] = (uint8_t)((i * 29 + e * 3 + r * 11 + sb * 17) & 0xFF);
            }
        }
    }
    std::vector<float> x((size_t)n_tok * (size_t)x_stride);
    for (size_t i = 0; i < x.size(); i++) x[i] = rnd((int)i + 41);

    std::vector<float> got((size_t)c.n_pairs * N), exp((size_t)c.n_pairs * N, 0.f);
    for (int e = 0; e < E; e++) {
        for (int r = 0; r < N; r++) {
            const uint8_t * row = base.data() + (size_t)e * plane + (size_t)r * (size_t)nsb * 176;
            std::vector<float> wf((size_t)K);
            scalar_q5k_row(row, K, wf);
            for (int s = c.off[(size_t)e]; s < c.off[(size_t)e + 1]; s++) {
                const size_t xo = (size_t)c.pair[(size_t)s] * (size_t)x_stride;
                exp[(size_t)s * N + r] = dot(wf, x, xo);
            }
        }
    }

    auto db = dev<uint8_t>(q, base.size());
    auto doff = dev<int32_t>(q, c.off.size());
    auto dpair = dev<int32_t>(q, c.pair.size());
    auto dx = dev<float>(q, x.size());
    auto dgu = dev<float>(q, got.size());
    up(q, db, base);
    up(q, doff, c.off);
    up(q, dpair, c.pair);
    up(q, dx, x);
    ink_q5k_csr_gate_up_launch(q, db, plane, doff, dpair, nullptr, dx, dgu, K, N, c.n_pairs, x_stride, E);
    down(q, got, dgu);
    check("ink_q5k_csr_gate_up", got, exp, 2e-4);
    free(db, q);
    free(doff, q);
    free(dpair, q);
    free(dx, q);
    free(dgu, q);
}

// ------------------------------------------------------------------ down
static void test_nvfp4_down(queue & q) {
    const int E = 5, N = 4, K = 1152, topk = 2;
    const int nb = K / 64;
    const std::vector<int> assign = {1, 0, 4, 2, 0, 4, 1, 4, 2, 4};
    const CsrHost c = build_csr(E, assign, topk);
    const size_t plane = (size_t)N * (size_t)nb * 36;

    std::vector<uint8_t> base((size_t)E * plane);
    for (int e = 0; e < E; e++) {
        for (int r = 0; r < N; r++) {
            uint8_t * row = base.data() + (size_t)e * plane + (size_t)r * (size_t)nb * 36;
            for (int b = 0; b < nb; b++) {
                uint8_t * blk = row + (size_t)b * 36;
                for (int s = 0; s < 4; s++) blk[s] = (uint8_t)(0x38 + ((e * 2 + r + b + s) % 3));
                for (int j = 0; j < 32; j++) {
                    const uint8_t lo = (uint8_t)((j * 3 + e + r * 5 + b) & 0xF);
                    const uint8_t hi = (uint8_t)((j * 9 + e * 2 + r + b) & 0xF);
                    blk[4 + j] = (uint8_t)(lo | (hi << 4));
                }
            }
        }
    }
    std::vector<float> scales((size_t)E), wts((size_t)c.n_pairs);
    for (int e = 0; e < E; e++) scales[(size_t)e] = 0.75f + 0.1f * (float)e;
    for (int p = 0; p < c.n_pairs; p++) wts[(size_t)p] = 0.2f + 0.05f * (float)p;
    std::vector<float> h((size_t)c.n_pairs * (size_t)K);
    for (size_t i = 0; i < h.size(); i++) h[i] = rnd((int)i + 71);

    std::vector<float> got((size_t)c.n_pairs * N), exp((size_t)c.n_pairs * N, 0.f);
    for (int e = 0; e < E; e++) {
        for (int r = 0; r < N; r++) {
            const uint8_t * row = base.data() + (size_t)e * plane + (size_t)r * (size_t)nb * 36;
            std::vector<float> wf((size_t)K);
            scalar_nvfp4_row(row, K, wf);
            for (int s = c.off[(size_t)e]; s < c.off[(size_t)e + 1]; s++) {
                const size_t xo = (size_t)s * (size_t)K;
                const float alpha = scales[(size_t)e] * wts[(size_t)c.pos[(size_t)s]];
                exp[(size_t)s * N + r] = alpha * dot(wf, h, xo);
            }
        }
    }

    auto db = dev<uint8_t>(q, base.size());
    auto doff = dev<int32_t>(q, c.off.size());
    auto dpair = dev<int32_t>(q, c.pair.size());
    auto dpos = dev<int32_t>(q, c.pos.size());
    auto dsc = dev<float>(q, scales.size());
    auto dwt = dev<float>(q, wts.size());
    auto dh = dev<float>(q, h.size());
    auto ddown = dev<float>(q, got.size());
    up(q, db, base);
    up(q, doff, c.off);
    up(q, dpair, c.pair);
    up(q, dpos, c.pos);
    up(q, dsc, scales);
    up(q, dwt, wts);
    up(q, dh, h);
    ink_nvfp4_csr_down_launch(q, db, plane, doff, dpair, dpos, dsc, dwt, dh, ddown, K, N, c.n_pairs, K, E);
    down(q, got, ddown);
    check("ink_nvfp4_csr_down", got, exp, 2e-4);
    free(db, q);
    free(doff, q);
    free(dpair, q);
    free(dpos, q);
    free(dsc, q);
    free(dwt, q);
    free(dh, q);
    free(ddown, q);
}

static void test_q8_down(queue & q) {
    const int E = 5, N = 4, K = 1152, topk = 2;
    const int nb = K / 32;
    const std::vector<int> assign = {0, 2, 4, 1, 2, 4, 0, 4, 2, 4};
    const CsrHost c = build_csr(E, assign, topk);
    const size_t plane = (size_t)N * (size_t)nb * 34;

    std::vector<uint8_t> base((size_t)E * plane);
    for (int e = 0; e < E; e++) {
        for (int r = 0; r < N; r++) {
            uint8_t * row = base.data() + (size_t)e * plane + (size_t)r * (size_t)nb * 34;
            for (int b = 0; b < nb; b++) {
                block_q8_0 * blk = reinterpret_cast<block_q8_0 *>(row + (size_t)b * 34);
                blk->d = (uint16_t)(0x3800 + (uint16_t)((e + r + b) % 4) * 0x0100); // 0.5..1.0
                for (int i = 0; i < 32; i++) {
                    blk->qs[i] = (int8_t)(int)(((i * 17 + e * 5 + r * 3 + b * 7) % 127) - 63);
                }
            }
        }
    }
    std::vector<float> wts((size_t)c.n_pairs);
    for (int p = 0; p < c.n_pairs; p++) wts[(size_t)p] = 0.15f + 0.07f * (float)p;
    std::vector<float> h((size_t)c.n_pairs * (size_t)K);
    for (size_t i = 0; i < h.size(); i++) h[i] = rnd((int)i + 91);

    std::vector<float> got((size_t)c.n_pairs * N), exp((size_t)c.n_pairs * N, 0.f);
    for (int e = 0; e < E; e++) {
        for (int r = 0; r < N; r++) {
            const uint8_t * row = base.data() + (size_t)e * plane + (size_t)r * (size_t)nb * 34;
            std::vector<float> wf((size_t)K);
            scalar_q8_row(row, K, wf);
            for (int s = c.off[(size_t)e]; s < c.off[(size_t)e + 1]; s++) {
                const size_t xo = (size_t)s * (size_t)K;
                exp[(size_t)s * N + r] = wts[(size_t)c.pos[(size_t)s]] * dot(wf, h, xo);
            }
        }
    }

    auto db = dev<uint8_t>(q, base.size());
    auto doff = dev<int32_t>(q, c.off.size());
    auto dpair = dev<int32_t>(q, c.pair.size());
    auto dpos = dev<int32_t>(q, c.pos.size());
    auto dwt = dev<float>(q, wts.size());
    auto dh = dev<float>(q, h.size());
    auto ddown = dev<float>(q, got.size());
    up(q, db, base);
    up(q, doff, c.off);
    up(q, dpair, c.pair);
    up(q, dpos, c.pos);
    up(q, dwt, wts);
    up(q, dh, h);
    ink_q8_csr_down_launch(q, db, plane, doff, dpair, dpos, nullptr, dwt, dh, ddown, K, N, c.n_pairs, K, E);
    down(q, got, ddown);
    check("ink_q8_csr_down", got, exp, 2e-4);
    free(db, q);
    free(doff, q);
    free(dpair, q);
    free(dpos, q);
    free(dwt, q);
    free(dh, q);
    free(ddown, q);
}

static void test_reduce(queue & q) {
    const int topk = 3, n_tok = 4, n_embd = 5;
    const int n_pairs = topk * n_tok;
    std::vector<int> assign = {2, 0, 1, 0, 1, 2, 1, 0, 2, 2, 0, 1};
    const CsrHost c = build_csr(3, assign, topk);
    std::vector<float> dvals((size_t)n_pairs * (size_t)n_embd);
    for (size_t i = 0; i < dvals.size(); i++) dvals[i] = rnd((int)i + 5);

    std::vector<float> exp((size_t)n_tok * (size_t)n_embd, 0.f), got(exp.size());
    for (int t = 0; t < n_tok; t++) {
        for (int d = 0; d < n_embd; d++) {
            float s = 0.f;
            for (int j = 0; j < topk; j++) {
                s += dvals[(size_t)c.pos[(size_t)t * topk + j] * (size_t)n_embd + d];
            }
            exp[(size_t)t * n_embd + d] = s;
        }
    }

    auto dd = dev<float>(q, dvals.size());
    auto dp = dev<int32_t>(q, c.pos.size());
    auto da = dev<float>(q, got.size());
    up(q, dd, dvals);
    up(q, dp, c.pos);
    ink_reduce_csr_launch(q, dd, dp, topk, n_tok, n_embd, da);
    down(q, got, da);
    check("ink_reduce_csr", got, exp, 1e-6);
    free(dd, q);
    free(dp, q);
    free(da, q);
}

// Empty CSR: every off[e] == off[e+1], so no slot is touched and the output
// buffers must keep their sentinels.
static void test_empty(queue & q) {
    const int E = 4, N = 2, K = 192; // NVFP4: 3 blocks; Q5_K not used here
    std::vector<int32_t> off((size_t)E + 1, 0);
    std::vector<int32_t> pair(1, 0), pos(1, 0);
    std::vector<float> x((size_t)K, 1.f), h((size_t)K, 1.f);
    std::vector<float> gu((size_t)N, 123.f), dn((size_t)N, 456.f);
    auto db = dev<uint8_t>(q, 1);
    auto doff = dev<int32_t>(q, off.size());
    auto dpair = dev<int32_t>(q, pair.size());
    auto dpos = dev<int32_t>(q, pos.size());
    auto dx = dev<float>(q, x.size());
    auto dh = dev<float>(q, h.size());
    auto dgu = dev<float>(q, gu.size());
    auto ddn = dev<float>(q, dn.size());
    up(q, doff, off);
    up(q, dpair, pair);
    up(q, dpos, pos);
    up(q, dx, x);
    up(q, dh, h);
    up(q, dgu, gu);
    up(q, ddn, dn);
    ink_nvfp4_csr_gate_up_launch(q, db, 0, doff, dpair, nullptr, dx, dgu, K, N, 0, 0, E);
    ink_nvfp4_csr_down_launch(q, db, 0, doff, dpair, dpos, nullptr, nullptr, dh, ddn, K, N, 0, 0, E);
    down(q, gu, dgu);
    down(q, dn, ddn);
    std::vector<float> sent_n((size_t)N, 123.f);
    check("ink_nvfp4_csr gate/up n_pairs=0", gu, sent_n, 0.0);
    sent_n.assign((size_t)N, 456.f);
    check("ink_nvfp4_csr down n_pairs=0", dn, sent_n, 0.0);
    free(db, q);
    free(doff, q);
    free(dpair, q);
    free(dpos, q);
    free(dx, q);
    free(dh, q);
    free(dgu, q);
    free(ddn, q);
}

int main() {
    try {
        queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
        std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        std::fflush(stdout);
        test_nvfp4_gate_up(q);
        test_q5k_gate_up(q);
        test_nvfp4_down(q);
        test_q8_down(q);
        test_reduce(q);
        test_empty(q);
    } catch (const sycl::exception & e) {
        std::printf("SYCL exception: %s\n", e.what());
        return 1;
    }
    if (g_fail) {
        std::printf("test_inkling2_moe_units: FAILURES: %d\n", g_fail);
        return 1;
    }
    std::printf("test_inkling2_moe_units: all units OK\n");
    return 0;
}
