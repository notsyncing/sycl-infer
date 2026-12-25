#include <sycl/sycl.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "common/env.h"
#include "device/device_profile.h"
#include "kernels.h"

static const int kIq4Lut[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                1,    13,   25,  38,  53,  69,  89,  113};

static uint16_t f2h(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xffu) - 127;
    uint32_t mant = x & 0x7fffffu;
    if (exp > 15) return (uint16_t)(sign | 0x7c00u);
    if (exp >= -14) {
        uint32_t h = sign | (uint32_t)((exp + 15) << 10) | (mant >> 13);
        uint32_t rem = mant & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++;
        return (uint16_t)h;
    }
    if (exp < -24) return (uint16_t)sign;
    mant |= 0x800000u;
    int shift = -exp - 14;
    return (uint16_t)(sign | (mant >> (shift + 13)));
}
static float h2f(uint16_t hb) {
    uint32_t sign = (uint32_t)(hb & 0x8000u) << 16;
    int exp = (hb >> 10) & 0x1f;
    uint32_t mant = hb & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (!mant) bits = sign;
        else {
            while (!(mant & 0x400u)) { mant <<= 1; exp--; }
            exp++;
            mant &= 0x3ffu;
            bits = sign | (uint32_t)((exp - 15 + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) bits = sign | 0x7f800000u | (mant << 13);
    else bits = sign | (uint32_t)((exp - 15 + 127) << 23) | (mant << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
static float siluf(float x) { return x / (1.f + std::exp(-x)); }

static bool run_case(sycl::queue &q, bool cb4) {
    const int E = 4, K = 128, N = 64, N2 = 2 * N, ng = K / 32, top_k = 8;
    const int counts[4] = {5, 8, 65, 2}; // cold MT2 + hot (>=32) MT4 tiles
    int np = 0;
    for (int i = 0; i < E; i++) np += counts[i]; // 80, divisible by top_k
    const int n_tok = np / top_k;
    const size_t vb = (size_t)N2 * (K / 2), sb = (size_t)ng * N2 * 2, gp = vb + 2 * sb;
    std::vector<uint8_t> bank((size_t)E * gp);
    for (size_t i = 0; i < bank.size(); i++) bank[i] = (uint8_t)((i * 37u + (i >> 5) * 13u + 5u) & 0xffu);
    for (int e = 0; e < E; e++) {
        uint16_t *scp = (uint16_t *)(bank.data() + (size_t)e * gp + vb);
        uint16_t *ofp = (uint16_t *)(bank.data() + (size_t)e * gp + vb + sb);
        for (int g = 0; g < ng; g++)
            for (int n = 0; n < N2; n++) {
                if (cb4) {
                    float sc = -0.004f + 0.001f * (float)((e * 3 + g * 5 + n * 7) % 11);
                    scp[(size_t)g * N2 + n] = f2h(sc);
                    ofp[(size_t)g * N2 + n] = 0;
                } else {
                    scp[(size_t)g * N2 + n] = f2h(0.01f + 0.002f * (float)((e * 3 + g * 5 + n * 7) % 23));
                    ofp[(size_t)g * N2 + n] = f2h(-0.004f + 0.0004f * (float)((e + g * 2 + n * 13) % 21));
                }
            }
    }
    std::vector<int8_t> xq((size_t)n_tok * K);
    uint32_t seed = 0x12345678u;
    auto rnd = [&]() { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; };
    for (size_t i = 0; i < xq.size(); i++) xq[i] = (int8_t)((int)(rnd() % 201) - 100);
    std::vector<uint16_t> asa((size_t)n_tok * ng);
    std::vector<float> xs((size_t)n_tok * ng), asa_f((size_t)n_tok * ng);
    for (int r = 0; r < n_tok; r++)
        for (int g = 0; g < ng; g++) {
            uint16_t ab = f2h(0.01f + 0.002f * (float)(rnd() % 20));
            asa[(size_t)r * ng + g] = ab;
            asa_f[(size_t)r * ng + g] = h2f(ab);
            int s = 0;
            for (int k = 0; k < 32; k++) s += xq[(size_t)r * K + g * 32 + k];
            xs[(size_t)r * ng + g] = (float)s;
        }
    std::vector<int32_t> off_h(E + 1, 0);
    for (int e = 0; e < E; e++) off_h[e + 1] = off_h[e] + counts[e];
    std::vector<int32_t> pair_dev(np);
    for (int p = 0; p < np; p++) pair_dev[p] = p;

    uint8_t *dbank = sycl::malloc_device<uint8_t>((size_t)E * gp, q);
    int32_t *doff = sycl::malloc_device<int32_t>(off_h.size(), q);
    int8_t *dxq = sycl::malloc_device<int8_t>(xq.size(), q);
    uint16_t *dasa = sycl::malloc_device<uint16_t>(asa.size(), q);
    float *dxs = sycl::malloc_device<float>(xs.size(), q);
    int32_t *dpair = sycl::malloc_device<int32_t>(pair_dev.size(), q);
    float *dgu = sycl::malloc_device<float>((size_t)np * N2, q);
    float *dh = sycl::malloc_device<float>((size_t)np * N, q);
    q.memcpy(dbank, bank.data(), bank.size());
    q.memcpy(doff, off_h.data(), off_h.size() * 4);
    q.memcpy(dxq, xq.data(), xq.size());
    q.memcpy(dasa, asa.data(), asa.size() * 2);
    q.memcpy(dxs, xs.data(), xs.size() * 4);
    q.memcpy(dpair, pair_dev.data(), pair_dev.size() * 4);
    q.wait();
    bool ok = si::moe_dpas_ocl_gate_up_layer_launch(
        q, dbank, gp, doff, E, dpair, dxq, dasa, dxs, dgu, dh, N, np + 512, K, N, np, top_k, cb4);
    q.wait();
    if (!ok) {
        std::printf("test_moe_dpas_ocl cb4=%d DECLINED\n", (int)cb4);
        return false;
    }
    std::vector<float> gh((size_t)np * N);
    q.memcpy(gh.data(), dh, gh.size() * 4).wait();

    auto expert_of = [&](int p) {
        for (int e = 0; e < E; e++)
            if (p >= off_h[e] && p < off_h[e + 1]) return e;
        return 0;
    };
    double max_abs = 0, max_ref = 0, max_rel = 0;
    for (int p = 0; p < np; p++) {
        const int e = expert_of(p);
        const int tok = pair_dev[p] / top_k;
        const uint8_t *ptr = bank.data() + (size_t)e * gp;
        const uint16_t *scp = (const uint16_t *)(ptr + vb);
        const uint16_t *ofp = (const uint16_t *)(ptr + vb + sb);
        std::vector<double> gu(N2, 0.0);
        for (int n = 0; n < N2; n++) {
            double acc = 0.0;
            for (int g = 0; g < ng; g++) {
                long dot = 0;
                for (int k = 0; k < 32; k++) {
                    int idx = g * 32 + k;
                    uint8_t byte = ptr[(size_t)n * (K / 2) + (idx >> 1)];
                    int qv = (idx & 1) ? (byte >> 4) : (byte & 15);
                    int wv = cb4 ? kIq4Lut[qv] : qv;
                    dot += (long)wv * (long)xq[(size_t)tok * K + idx];
                }
                double av = asa_f[(size_t)tok * ng + g];
                double st = h2f(scp[(size_t)g * N2 + n]);
                double of = h2f(ofp[(size_t)g * N2 + n]);
                acc += av * (st * (double)dot + of * (double)xs[(size_t)tok * ng + g]);
            }
            gu[(size_t)n] = acc;
        }
        for (int c = 0; c < N; c++) {
            double ref = (double)siluf((float)gu[(size_t)c]) * gu[(size_t)N + c];
            double got = (double)gh[(size_t)pair_dev[p] * N + c];
            double ad = std::fabs(got - ref);
            max_abs = std::fmax(max_abs, ad);
            max_ref = std::fmax(max_ref, std::fabs(ref));
            max_rel = std::fmax(max_rel, ad / std::fmax(1.0, std::fabs(ref)));
        }
    }
    bool pass = max_rel <= 2e-3 || max_abs <= 2e-3 * std::fmax(1.0, max_ref);
    std::printf("test_moe_dpas_ocl cb4=%d np=%d max|diff|=%.6g max|ref|=%.6g max_rel=%.3g %s\n",
                (int)cb4, np, max_abs, max_ref, max_rel, pass ? "OK" : "FAIL");
    sycl::free(dbank, q); sycl::free(doff, q); sycl::free(dxq, q); sycl::free(dasa, q); sycl::free(dxs, q);
    sycl::free(dpair, q); sycl::free(dgu, q); sycl::free(dh, q);
    return pass;
}

static bool bench_case(sycl::queue &q, const char *name, const std::vector<int> &counts,
                       int K, int N, bool cb4) {
    const int E = (int)counts.size(), N2 = 2 * N, ng = K / 32, top_k = 8;
    int np = 0;
    for (int c : counts) np += c;
    const int n_tok = np / top_k;
    const size_t vb = (size_t)N2 * (K / 2), sb = (size_t)ng * N2 * 2, gp = vb + 2 * sb;
    std::vector<uint8_t> bank((size_t)E * gp);
    for (size_t i = 0; i < bank.size(); i++) bank[i] = (uint8_t)((i * 37u + (i >> 8) * 11u + 7u) & 0xffu);
    for (int e = 0; e < E; e++) {
        uint16_t *scp = (uint16_t *)(bank.data() + (size_t)e * gp + vb);
        uint16_t *ofp = (uint16_t *)(bank.data() + (size_t)e * gp + vb + sb);
        for (int g = 0; g < ng; g++)
            for (int n = 0; n < N2; n++) {
                scp[(size_t)g * N2 + n] = f2h(0.01f + 0.002f * (float)((e * 3 + g * 5 + n * 7) % 23));
                ofp[(size_t)g * N2 + n] = cb4 ? 0 : f2h(-0.004f + 0.0004f * (float)((e + g * 2 + n * 13) % 21));
            }
    }
    std::vector<int8_t> xq((size_t)n_tok * K, 1);
    uint32_t seed = 0x12345678u;
    auto rnd = [&]() { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; };
    for (size_t i = 0; i < xq.size(); i++) xq[i] = (int8_t)((int)(rnd() % 201) - 100);
    std::vector<uint16_t> asa((size_t)n_tok * ng);
    std::vector<float> xs((size_t)n_tok * ng);
    for (int r = 0; r < n_tok; r++)
        for (int g = 0; g < ng; g++) {
            asa[(size_t)r * ng + g] = f2h(0.01f + 0.002f * (float)(rnd() % 20));
            int sum = 0;
            for (int k = 0; k < 32; k++) sum += xq[(size_t)r * K + g * 32 + k];
            xs[(size_t)r * ng + g] = (float)sum;
        }
    std::vector<int32_t> off_h(E + 1, 0), pair_dev(np);
    for (int e = 0; e < E; e++) off_h[e + 1] = off_h[e] + counts[e];
    for (int p = 0; p < np; p++) pair_dev[p] = (int32_t)(((long long)p * 17 + 3) % np);

    uint8_t *dbank = sycl::malloc_device<uint8_t>((size_t)E * gp, q);
    int32_t *doff = sycl::malloc_device<int32_t>(off_h.size(), q);
    int8_t *dxq = sycl::malloc_device<int8_t>(xq.size(), q);
    uint16_t *dasa = sycl::malloc_device<uint16_t>(asa.size(), q);
    float *dxs = sycl::malloc_device<float>(xs.size(), q);
    int32_t *dpair = sycl::malloc_device<int32_t>(pair_dev.size(), q);
    float *dgu = sycl::malloc_device<float>((size_t)np * N2, q);
    float *dh = sycl::malloc_device<float>((size_t)np * N, q);
    q.memcpy(dbank, bank.data(), bank.size());
    q.memcpy(doff, off_h.data(), off_h.size() * 4);
    q.memcpy(dxq, xq.data(), xq.size());
    q.memcpy(dasa, asa.data(), asa.size() * 2);
    q.memcpy(dxs, xs.data(), xs.size() * 4);
    q.memcpy(dpair, pair_dev.data(), pair_dev.size() * 4);
    q.wait();
    bool ok = si::moe_dpas_ocl_gate_up_layer_launch(
        q, dbank, gp, doff, E, dpair, dxq, dasa, dxs, dgu, dh, N, np + 512, K, N, np, top_k, cb4);
    q.wait();
    if (!ok) {
        std::printf("bench %s cb4=%d DECLINED\n", name, (int)cb4);
        return false;
    }
    for (int i = 0; i < 2; i++)
        si::moe_dpas_ocl_gate_up_layer_launch(q, dbank, gp, doff, E, dpair, dxq, dasa, dxs, dgu,
                                              dh, N, np + 512, K, N, np, top_k, cb4);
    q.wait();
    const int reps = 10;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; i++)
        si::moe_dpas_ocl_gate_up_layer_launch(q, dbank, gp, doff, E, dpair, dxq, dasa, dxs, dgu,
                                              dh, N, np + 512, K, N, np, top_k, cb4);
    q.wait();
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
    double macs = (double)np * (double)K * (double)N2;
    std::vector<float> hh((size_t)np * N);
    q.memcpy(hh.data(), dh, hh.size() * 4);
    q.wait();
    const uint8_t *bk = bank.data();
    auto wt = [&](int e, int n, int k) -> int {
        const uint8_t byte = bk[(size_t)e * gp + (size_t)n * (K / 2) + (size_t)(k >> 1)];
        const int qv = (k & 1) ? (byte >> 4) : (byte & 15);
        return cb4 ? kIq4Lut[qv] : qv;
    };
    double max_abs = 0, max_ref = 0;
    for (int si = 0; si < 24; si++) {
        const int p = (int)((rnd() + (uint32_t)si * 177u) % (uint32_t)np);
        const int c = (int)((rnd() + (uint32_t)si * 31u) % (uint32_t)N);
        int e = 0;
        while (e < E - 1 && p >= off_h[e + 1]) e++;
        const int srcrow = pair_dev[p] / top_k;
        double acc[2] = {0, 0};
        for (int g = 0; g < ng; g++) {
            const uint16_t ha = asa[(size_t)srcrow * ng + g];
            const double a = (double)h2f(ha);
            const double xsum = xs[(size_t)srcrow * ng + g];
            for (int j = 0; j < 2; j++) {
                const int col = j ? N + c : c;
                int dot = 0;
                for (int k = 0; k < 32; k++) {
                    const int x = xq[(size_t)srcrow * K + g * 32 + k];
                    dot += x * wt(e, col, g * 32 + k);
                }
                const uint16_t sbits = *(const uint16_t *)(bk + (size_t)e * gp + vb + ((size_t)g * N2 + col) * 2);
                const uint16_t obits = *(const uint16_t *)(bk + (size_t)e * gp + vb + sb + ((size_t)g * N2 + col) * 2);
                acc[j] += a * ((double)h2f(sbits) * (double)dot + (double)h2f(obits) * xsum);
            }
        }
        const double gvv = acc[0], uvv = acc[1];
        const float ref = (float)((gvv / (1.0 + std::exp(-gvv))) * uvv);
        const float got = hh[(size_t)pair_dev[p] * N + c];
        max_abs = std::max(max_abs, std::fabs((double)got - (double)ref));
        max_ref = std::max(max_ref, std::fabs((double)ref));
    }
    std::printf("bench %-8s cb4=%d np=%d: %.3f ms/layer, %.2f useful T-MAC/s sample max|d|=%.3g rel=%.3g\n", name, (int)cb4, np,
                ms, macs / (ms * 1e-3) / 1e12, max_abs, max_ref > 0 ? max_abs / max_ref : 0.0);
    sycl::free(dbank, q); sycl::free(doff, q); sycl::free(dxq, q); sycl::free(dasa, q); sycl::free(dxs, q);
    sycl::free(dpair, q); sycl::free(dgu, q); sycl::free(dh, q);
    return true;
}

static uint16_t rd16(const uint8_t * p) {
    uint16_t x;
    std::memcpy(&x, p, 2);
    return x;
}

static void raw_init_bank(std::vector<uint8_t> &bank, int qtype, int E, int N, int K, uint32_t seed) {
    const int rb = (K / 256) * (qtype == 5 ? 176 : 210);
    const int plane = N * rb;
    bank.resize((size_t)E * plane);
    for (size_t i = 0; i < bank.size(); i++) {
        seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
        bank[i] = (uint8_t)(seed & 0xffu);
    }
    for (int s = 0; s < E; s++)
        for (int n = 0; n < N; n++)
            for (int b = 0; b < K / 256; b++) {
                uint8_t * blk = bank.data() + (size_t)s * plane + (size_t)n * rb + (size_t)b * (qtype == 5 ? 176 : 210);
                if (qtype == 5) {
                    uint16_t d = f2h(0.01f + 0.0001f * (float)((s * 7 + n * 3 + b) % 23));
                    uint16_t dm = f2h(0.005f + 0.0001f * (float)((s * 5 + n * 11 + b) % 19));
                    std::memcpy(blk, &d, 2);
                    std::memcpy(blk + 2, &dm, 2);
                } else {
                    uint16_t d = f2h(0.01f + 0.0001f * (float)((s * 7 + n * 3 + b) % 23));
                    std::memcpy(blk + 208, &d, 2);
                }
            }
}

static double raw_ref_group(const uint8_t * row, int qtype, int g, int K,
                            const int8_t * xqrow, const uint16_t * asa, const float * xs) {
    const int ng = K / 32;
    const double a = (double)h2f(asa[g]);
    const int8_t * xg = xqrow + (size_t)g * 32;
    if (qtype == 5) {
        const int b = (g >> 3) * 176;
        const int sb = g & 7;
        const uint8_t * blk = row + b;
        const double d = (double)h2f(rd16(blk));
        const double dm = (double)h2f(rd16(blk + 2));
        int sc8 = 0, mi8 = 0;
        if (sb < 4) {
            sc8 = blk[4 + sb] & 63;
            mi8 = blk[8 + sb] & 63;
        } else {
            const uint8_t qsb = blk[4 + sb];
            const uint8_t qs4 = blk[12 + (sb - 4)];
            const uint8_t qm4 = blk[4 + (sb - 4)];
            sc8 = (int)((qs4 & 15u) | ((qm4 >> 6) << 4));
            mi8 = (int)((qs4 >> 4) | ((qsb >> 6) << 4));
        }
        long dot = 0;
        for (int k = 0; k < 32; k++) {
            const int kh = k / 16, l = k & 15;
            const uint8_t qsb = blk[48 + (sb >> 1) * 32 + kh * 16 + l];
            const uint8_t qhb = blk[16 + kh * 16 + l];
            int q = (qsb >> ((sb & 1) ? 4 : 0)) & 15;
            q |= ((qhb >> sb) & 1) << 4;
            dot += (long)q * (long)xg[k];
        }
        (void)ng;
        return a * (d * (double)sc8 * (double)dot - dm * (double)mi8 * (double)xs[g]);
    }
    const int b = (g >> 3) * 210;
    const int sb = g & 7;
    const int hb = sb >> 2, sub = sb & 3;
    const int nib = (sub >> 1) * 4, qhs = 2 * sub;
    const uint8_t * blk = row + b;
    const double d = (double)h2f(rd16(blk + 208));
    double res = 0.0;
    for (int kh = 0; kh < 2; kh++) {
        const int scb = (int)blk[192 + hb * 8 + 2 * sub + kh];
        const int sc = scb >= 128 ? scb - 256 : scb;
        const uint8_t * ql = blk + hb * 64 + ((sub & 1) ? 32 : 0) + kh * 16;
        const uint8_t * qh = blk + 128 + hb * 32 + kh * 16;
        long dot = 0;
        for (int l = 0; l < 16; l++) {
            int v = ((ql[l] >> nib) & 15) | (((qh[l] >> qhs) & 3) << 4);
            dot += (long)(v - 32) * (long)xg[kh * 16 + l];
        }
        res += a * (d * (double)sc * (double)dot);
    }
    return res;
}

static bool run_raw_case(sycl::queue & q, int qtype, bool gate_up) {
    const int E = 4, K = 512;
    const int N = gate_up ? 64 : 128;
    const int N2 = gate_up ? 2 * N : N;
    const int top_k = gate_up ? 8 : 0;
    const int counts[4] = {5, 8, 65, 2};
    int np = 0;
    for (int i = 0; i < E; i++) np += counts[i];
    const int n_tok = gate_up ? np / top_k : np;
    const int ng = K / 32;
    const int rb = (K / 256) * (qtype == 5 ? 176 : 210);
    const size_t plane = (size_t)N * (size_t)rb;
    std::vector<uint8_t> bank_a, bank_b;
    raw_init_bank(bank_a, qtype, E, N, K, gate_up ? 0x11111111u : 0x22222222u);
    if (gate_up) raw_init_bank(bank_b, qtype, E, N, K, 0x33333333u);
    std::vector<int32_t> smap(E), off_h(E + 1, 0), pair_dev(np);
    for (int e = 0; e < E; e++) { smap[e] = (e * 3 + 1) % E; off_h[e + 1] = off_h[e] + counts[e]; }
    for (int p = 0; p < np; p++) pair_dev[p] = (int32_t)(((long long)p * 17 + 3) % np);
    std::vector<int8_t> xq((size_t)n_tok * K);
    uint32_t seed = 0xabcdef01u;
    auto rnd = [&]() { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; };
    for (size_t i = 0; i < xq.size(); i++) xq[i] = (int8_t)((int)(rnd() % 201) - 100);
    std::vector<uint16_t> asa((size_t)n_tok * ng);
    std::vector<float> xs((size_t)n_tok * ng);
    for (int r = 0; r < n_tok; r++)
        for (int g = 0; g < ng; g++) {
            asa[(size_t)r * ng + g] = f2h(0.01f + 0.002f * (float)(rnd() % 20));
            int s = 0;
            for (int k = 0; k < 32; k++) s += xq[(size_t)r * K + g * 32 + k];
            xs[(size_t)r * ng + g] = (float)s;
        }
    uint8_t * da = sycl::malloc_device<uint8_t>((size_t)E * plane, q);
    uint8_t * db = sycl::malloc_device<uint8_t>((size_t)E * plane, q);
    int32_t * doff = sycl::malloc_device<int32_t>(off_h.size(), q);
    int32_t * dsm = sycl::malloc_device<int32_t>(smap.size(), q);
    int32_t * dpair = sycl::malloc_device<int32_t>(pair_dev.size(), q);
    int8_t * dxq = sycl::malloc_device<int8_t>(xq.size(), q);
    uint16_t * dasa = sycl::malloc_device<uint16_t>(asa.size(), q);
    float * dxs = sycl::malloc_device<float>(xs.size(), q);
    float * dout = sycl::malloc_device<float>((size_t)np * N2, q);
    float * dh = sycl::malloc_device<float>((size_t)np * N, q);
    q.memcpy(da, bank_a.data(), bank_a.size());
    if (gate_up) q.memcpy(db, bank_b.data(), bank_b.size());
    q.memcpy(doff, off_h.data(), off_h.size() * 4);
    q.memcpy(dsm, smap.data(), smap.size() * 4);
    q.memcpy(dpair, pair_dev.data(), pair_dev.size() * 4);
    q.memcpy(dxq, xq.data(), xq.size());
    q.memcpy(dasa, asa.data(), asa.size() * 2);
    q.memcpy(dxs, xs.data(), xs.size() * 4);
    q.wait();
    bool ok = false;
    if (gate_up) {
        ok = si::moe_dpas_ocl_gate_up_q5_layer_launch(
                q, da, plane, db, plane, dsm, doff, E, dpair, dxq, dasa, dxs, dout, dh, N,
                np + 512, K, N, np, top_k);
    } else if (qtype == 5) {
        ok = si::moe_dpas_ocl_down_q5_layer_launch(q, da, plane, dsm, doff, E, dpair, dxq, dasa,
                                                   dxs, dout, N, np + 512, K, N, np);
    } else {
        ok = si::moe_dpas_ocl_down_q6_layer_launch(q, da, plane, dsm, doff, E, dpair, dxq, dasa,
                                                   dxs, dout, N, np + 512, K, N, np);
    }
    q.wait();
    if (!ok) {
        std::printf("test_moe_dpas_ocl raw q%d %s DECLINED\n", qtype, gate_up ? "gateup" : "down");
        return false;
    }
    std::vector<float> got((size_t)np * N);
    q.memcpy(got.data(), gate_up ? dh : dout, got.size() * 4);
    q.wait();
    double max_abs = 0.0, max_ref = 0.0, max_rel = 0.0;
    for (int p = 0; p < np; p++) {
        int e = 0;
        while (e < E - 1 && p >= off_h[e + 1]) e++;
        const int slot = smap[e];
        const int pid = pair_dev[p];
        const int srcrow = gate_up ? (pid / top_k) : pid;
        const int8_t * xrow = xq.data() + (size_t)srcrow * K;
        const uint16_t * arow = asa.data() + (size_t)srcrow * ng;
        const float * xrow_s = xs.data() + (size_t)srcrow * ng;
        for (int c = 0; c < N; c++) {
            double gv = 0.0, uv = 0.0;
            const uint8_t * ga = bank_a.data() + (size_t)slot * plane + (size_t)c * rb;
            if (gate_up) {
                const uint8_t * ub = bank_b.data() + (size_t)slot * plane + (size_t)c * rb;
                for (int g = 0; g < ng; g++) {
                    gv += raw_ref_group(ga, qtype, g, K, xrow, arow, xrow_s);
                    uv += raw_ref_group(ub, qtype, g, K, xrow, arow, xrow_s);
                }
                const float ref = (float)((gv / (1.0 + std::exp(-gv))) * uv);
                const float g = got[(size_t)pid * N + c];
                const double ad = std::fabs((double)g - (double)ref);
                max_abs = std::max(max_abs, ad);
                max_ref = std::max(max_ref, std::fabs((double)ref));
                max_rel = std::max(max_rel, ad / std::max(1.0, std::fabs((double)ref)));
            } else {
                for (int g = 0; g < ng; g++) gv += raw_ref_group(ga, qtype, g, K, xrow, arow, xrow_s);
                const float g = got[(size_t)pid * N + c];
                const double ad = std::fabs((double)g - gv);
                max_abs = std::max(max_abs, ad);
                max_ref = std::max(max_ref, std::fabs(gv));
                max_rel = std::max(max_rel, ad / std::max(1.0, std::fabs(gv)));
            }
        }
    }
    bool pass = max_rel <= 2e-3 || max_abs <= 2e-3 * std::max(1.0, max_ref);
    std::printf("test_moe_dpas_ocl raw q%d %-6s max|diff|=%.6g max|ref|=%.6g max_rel=%.3g %s\n",
                qtype, gate_up ? "gateup" : "down", max_abs, max_ref, max_rel, pass ? "OK" : "FAIL");
    sycl::free(da, q); sycl::free(db, q); sycl::free(doff, q); sycl::free(dsm, q);
    sycl::free(dpair, q); sycl::free(dxq, q); sycl::free(dasa, q); sycl::free(dxs, q);
    sycl::free(dout, q); sycl::free(dh, q);
    return pass;
}

static bool run_down_i8_case(sycl::queue & q) {
    const int E = 4, K = 512, N = 64;
    const int ng = K / 32;
    const int counts[4] = {5, 8, 65, 2};
    int np = 0;
    for (int i = 0; i < E; i++) np += counts[i];
    const size_t vb = (size_t)N * (size_t)K;
    const size_t sb = (size_t)ng * (size_t)N * 2;
    const size_t plane = vb + sb;
    std::vector<uint8_t> bank((size_t)E * plane);
    uint32_t seed = 0x5a17c3d9u;
    auto rnd = [&]() { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; };
    for (int e = 0; e < E; e++) {
        uint8_t * bp = bank.data() + (size_t)e * plane;
        int8_t * w = (int8_t *)bp;
        for (size_t i = 0; i < vb; i++) w[i] = (int8_t)((int)(rnd() % 201) - 100);
        uint16_t * sc = (uint16_t *)(bp + vb);
        for (int g = 0; g < ng; g++)
            for (int n = 0; n < N; n++)
                sc[(size_t)g * N + n] = f2h(0.005f + 0.0005f * (float)(rnd() % 31));
    }
    std::vector<int32_t> off_h(E + 1, 0), pair_dev(np);
    for (int e = 0; e < E; e++) off_h[e + 1] = off_h[e] + counts[e];
    for (int p = 0; p < np; p++) pair_dev[p] = (int32_t)(((long long)p * 17 + 3) % np);
    std::vector<int8_t> xq((size_t)np * K);
    std::vector<uint16_t> asa((size_t)np * ng);
    std::vector<float> xs((size_t)np * ng, 0.f);
    std::vector<float> asa_f((size_t)np * ng);
    for (size_t i = 0; i < xq.size(); i++) xq[i] = (int8_t)((int)(rnd() % 201) - 100);
    for (int r = 0; r < np; r++)
        for (int g = 0; g < ng; g++) {
            asa[(size_t)r * ng + g] = f2h(0.01f + 0.002f * (float)(rnd() % 20));
            asa_f[(size_t)r * ng + g] = h2f(asa[(size_t)r * ng + g]);
        }
    uint8_t * dbank = sycl::malloc_device<uint8_t>(bank.size(), q);
    int32_t * doff = sycl::malloc_device<int32_t>(off_h.size(), q);
    int32_t * dpair = sycl::malloc_device<int32_t>(pair_dev.size(), q);
    int8_t * dxq = sycl::malloc_device<int8_t>(xq.size(), q);
    uint16_t * dasa = sycl::malloc_device<uint16_t>(asa.size(), q);
    float * dxs = sycl::malloc_device<float>(xs.size(), q);
    float * dout = sycl::malloc_device<float>((size_t)np * N, q);
    q.memcpy(dbank, bank.data(), bank.size());
    q.memcpy(doff, off_h.data(), off_h.size() * 4);
    q.memcpy(dpair, pair_dev.data(), pair_dev.size() * 4);
    q.memcpy(dxq, xq.data(), xq.size());
    q.memcpy(dasa, asa.data(), asa.size() * 2);
    q.memcpy(dxs, xs.data(), xs.size() * 4);
    q.wait();
    const bool ok = si::moe_dpas_ocl_down_i8_layer_launch(
            q, dbank, plane, doff, E, dpair, dxq, dasa, dxs, dout, N, np + 512, K, N, np);
    q.wait();
    if (!ok) {
        std::printf("test_moe_dpas_ocl down i8 DECLINED\n");
        sycl::free(dbank, q); sycl::free(doff, q); sycl::free(dpair, q);
        sycl::free(dxq, q); sycl::free(dasa, q); sycl::free(dxs, q); sycl::free(dout, q);
        return false;
    }
    std::vector<float> got((size_t)np * N);
    q.memcpy(got.data(), dout, got.size() * 4);
    q.wait();
    double max_abs = 0.0, max_ref = 0.0, max_rel = 0.0;
    for (int p = 0; p < np; p++) {
        int e = 0;
        while (e < E - 1 && p >= off_h[e + 1]) e++;
        const int pid = pair_dev[p];
        const int8_t * xrow = xq.data() + (size_t)pid * K;
        const float * arow = asa_f.data() + (size_t)pid * ng;
        const uint8_t * bp = bank.data() + (size_t)e * plane;
        const int8_t * w = (const int8_t *)bp;
        const uint16_t * sc = (const uint16_t *)(bp + vb);
        for (int c = 0; c < N; c++) {
            double ref = 0.0;
            for (int g = 0; g < ng; g++) {
                long dot = 0;
                for (int k = 0; k < 32; k++)
                    dot += (long)w[(size_t)c * K + (size_t)g * 32 + k] * (long)xrow[(size_t)g * 32 + k];
                ref += (double)arow[g] * (double)h2f(sc[(size_t)g * N + c]) * (double)dot;
            }
            const double gotv = got[(size_t)pid * N + c];
            const double ad = std::fabs(gotv - ref);
            max_abs = std::max(max_abs, ad);
            max_ref = std::max(max_ref, std::fabs(ref));
            max_rel = std::max(max_rel, ad / std::max(1.0, std::fabs(ref)));
        }
    }
    const bool pass = max_rel <= 2e-3 || max_abs <= 2e-3 * std::max(1.0, max_ref);
    std::printf("test_moe_dpas_ocl down i8 max|diff|=%.6g max|ref|=%.6g max_rel=%.3g %s\n",
                max_abs, max_ref, max_rel, pass ? "OK" : "FAIL");
    sycl::free(dbank, q); sycl::free(doff, q); sycl::free(dpair, q);
    sycl::free(dxq, q); sycl::free(dasa, q); sycl::free(dxs, q); sycl::free(dout, q);
    return pass;
}

static bool run_down_u4_case(sycl::queue & q) {
    const int E = 4, K = 512, N = 64;
    const int ng = K / 32;
    const int counts[4] = {5, 8, 65, 2};
    int np = 0;
    for (int i = 0; i < E; i++) np += counts[i];
    const size_t vb = (size_t)N * (size_t)(K / 2);
    const size_t sb = (size_t)ng * (size_t)N * 2;
    const size_t plane = vb + 2 * sb;
    std::vector<uint8_t> bank((size_t)E * plane);
    uint32_t seed = 0x7b1c4a55u;
    auto rnd = [&]() { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; };
    for (int e = 0; e < E; e++) {
        uint8_t * bp = bank.data() + (size_t)e * plane;
        for (size_t i = 0; i < vb; i++) bp[i] = (uint8_t)(rnd() & 0xffu);
        uint16_t * sc = (uint16_t *)(bp + vb);
        uint16_t * of = sc + (size_t)ng * N;
        for (int g = 0; g < ng; g++)
            for (int n = 0; n < N; n++) {
                sc[(size_t)g * N + n] = f2h(0.004f + 0.0007f * (float)(rnd() % 31));
                of[(size_t)g * N + n] = f2h(-0.006f + 0.0005f * (float)(rnd() % 25));
            }
    }
    std::vector<int32_t> off_h(E + 1, 0), pair_dev(np);
    for (int e = 0; e < E; e++) off_h[e + 1] = off_h[e] + counts[e];
    for (int p = 0; p < np; p++) pair_dev[p] = (int32_t)(((long long)p * 17 + 3) % np);
    std::vector<int8_t> xq((size_t)np * K);
    std::vector<uint16_t> asa((size_t)np * ng);
    std::vector<float> xs((size_t)np * ng, 0.f);
    for (size_t i = 0; i < xq.size(); i++) xq[i] = (int8_t)((int)(rnd() % 201) - 100);
    for (int r = 0; r < np; r++)
        for (int g = 0; g < ng; g++) {
            asa[(size_t)r * ng + g] = f2h(0.01f + 0.002f * (float)(rnd() % 20));
            int sum = 0;
            for (int k = 0; k < 32; k++) sum += xq[(size_t)r * K + g * 32 + k];
            xs[(size_t)r * ng + g] = (float)sum;
        }
    uint8_t * dbank = sycl::malloc_device<uint8_t>(bank.size(), q);
    int32_t * doff = sycl::malloc_device<int32_t>(off_h.size(), q);
    int32_t * dpair = sycl::malloc_device<int32_t>(pair_dev.size(), q);
    int8_t * dxq = sycl::malloc_device<int8_t>(xq.size(), q);
    uint16_t * dasa = sycl::malloc_device<uint16_t>(asa.size(), q);
    float * dxs = sycl::malloc_device<float>(xs.size(), q);
    float * dout = sycl::malloc_device<float>((size_t)np * N, q);
    q.memcpy(dbank, bank.data(), bank.size());
    q.memcpy(doff, off_h.data(), off_h.size() * 4);
    q.memcpy(dpair, pair_dev.data(), pair_dev.size() * 4);
    q.memcpy(dxq, xq.data(), xq.size());
    q.memcpy(dasa, asa.data(), asa.size() * 2);
    q.memcpy(dxs, xs.data(), xs.size() * 4);
    q.wait();
    const bool ok = si::moe_dpas_ocl_down_u4_layer_launch(
            q, dbank, plane, doff, E, dpair, dxq, dasa, dxs, dout, N, np + 512, K, N, np);
    q.wait();
    if (!ok) {
        std::printf("test_moe_dpas_ocl down u4 DECLINED\n");
        sycl::free(dbank, q); sycl::free(doff, q); sycl::free(dpair, q);
        sycl::free(dxq, q); sycl::free(dasa, q); sycl::free(dxs, q); sycl::free(dout, q);
        return false;
    }
    std::vector<float> got((size_t)np * N);
    q.memcpy(got.data(), dout, got.size() * 4);
    q.wait();
    double max_abs = 0.0, max_ref = 0.0, max_rel = 0.0;
    for (int p = 0; p < np; p++) {
        int e = 0;
        while (e < E - 1 && p >= off_h[e + 1]) e++;
        const int pid = pair_dev[p];
        const int8_t * xrow = xq.data() + (size_t)pid * K;
        const uint16_t * arow = asa.data() + (size_t)pid * ng;
        const float * xsr = xs.data() + (size_t)pid * ng;
        const uint8_t * bp = bank.data() + (size_t)e * plane;
        const uint16_t * sc = (const uint16_t *)(bp + vb);
        const uint16_t * of = sc + (size_t)ng * N;
        for (int c = 0; c < N; c++) {
            double ref = 0.0;
            for (int g = 0; g < ng; g++) {
                long dot = 0;
                const uint8_t * wr = bp + (size_t)c * (K / 2) + (size_t)g * 16;
                for (int k = 0; k < 32; k++) {
                    const int nib = (wr[k >> 1] >> ((k & 1) * 4)) & 0xF;
                    dot += (long)nib * (long)xrow[(size_t)g * 32 + k];
                }
                const double step = (double)h2f(sc[(size_t)g * N + c]);
                const double off = (double)h2f(of[(size_t)g * N + c]);
                ref += (double)h2f(arow[g]) * (step * (double)dot + off * (double)xsr[g]);
            }
            const double gotv = got[(size_t)pid * N + c];
            const double ad = std::fabs(gotv - ref);
            max_abs = std::max(max_abs, ad);
            max_ref = std::max(max_ref, std::fabs(ref));
            max_rel = std::max(max_rel, ad / std::max(1.0, std::fabs(ref)));
        }
    }
    const bool pass = max_rel <= 2e-3 || max_abs <= 2e-3 * std::max(1.0, max_ref);
    std::printf("test_moe_dpas_ocl down u4 max|diff|=%.6g max|ref|=%.6g max_rel=%.3g %s\n",
                max_abs, max_ref, max_rel, pass ? "OK" : "FAIL");
    sycl::free(dbank, q); sycl::free(doff, q); sycl::free(dpair, q);
    sycl::free(dxq, q); sycl::free(dasa, q); sycl::free(dxs, q); sycl::free(dout, q);
    return pass;
}

static bool bench_raw_case(sycl::queue & q, const char * name, int qtype, bool gate_up,
                           const std::vector<int> & counts, int K, int N) {
    const int E = (int)counts.size(), N2 = gate_up ? 2 * N : N;
    const int top_k = gate_up ? 8 : 0;
    int np = 0;
    for (int c : counts) np += c;
    const int n_tok = gate_up ? np / top_k : np;
    const int ng = K / 32;
    const int rb = (K / 256) * (qtype == 5 ? 176 : 210);
    const size_t plane = (size_t)N * (size_t)rb;
    std::vector<uint8_t> bank_a, bank_b;
    raw_init_bank(bank_a, qtype, E, N, K, gate_up ? 0x11111111u : 0x22222222u);
    if (gate_up) raw_init_bank(bank_b, qtype, E, N, K, 0x33333333u);
    std::vector<int32_t> smap(E), off_h(E + 1, 0), pair_dev(np);
    for (int e = 0; e < E; e++) { smap[e] = e; off_h[e + 1] = off_h[e] + counts[e]; }
    for (int p = 0; p < np; p++) pair_dev[p] = (int32_t)(((long long)p * 17 + 3) % np);
    std::vector<int8_t> xq((size_t)n_tok * K, 1);
    std::vector<uint16_t> asa((size_t)n_tok * ng);
    std::vector<float> xs((size_t)n_tok * ng);
    uint32_t seed = 0x12345678u;
    auto rnd = [&]() { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; };
    for (size_t i = 0; i < xq.size(); i++) xq[i] = (int8_t)((int)(rnd() % 201) - 100);
    for (int r = 0; r < n_tok; r++)
        for (int g = 0; g < ng; g++) {
            asa[(size_t)r * ng + g] = f2h(0.01f + 0.002f * (float)(rnd() % 20));
            int s = 0;
            for (int k = 0; k < 32; k++) s += xq[(size_t)r * K + g * 32 + k];
            xs[(size_t)r * ng + g] = (float)s;
        }
    uint8_t * da = sycl::malloc_device<uint8_t>((size_t)E * plane, q);
    uint8_t * db = sycl::malloc_device<uint8_t>((size_t)E * plane, q);
    int32_t * doff = sycl::malloc_device<int32_t>(off_h.size(), q);
    int32_t * dsm = sycl::malloc_device<int32_t>(smap.size(), q);
    int32_t * dpair = sycl::malloc_device<int32_t>(pair_dev.size(), q);
    int8_t * dxq = sycl::malloc_device<int8_t>(xq.size(), q);
    uint16_t * dasa = sycl::malloc_device<uint16_t>(asa.size(), q);
    float * dxs = sycl::malloc_device<float>(xs.size(), q);
    float * dout = sycl::malloc_device<float>((size_t)np * N2, q);
    float * dh = sycl::malloc_device<float>((size_t)np * N, q);
    q.memcpy(da, bank_a.data(), bank_a.size());
    if (gate_up) q.memcpy(db, bank_b.data(), bank_b.size());
    q.memcpy(doff, off_h.data(), off_h.size() * 4);
    q.memcpy(dsm, smap.data(), smap.size() * 4);
    q.memcpy(dpair, pair_dev.data(), pair_dev.size() * 4);
    q.memcpy(dxq, xq.data(), xq.size());
    q.memcpy(dasa, asa.data(), asa.size() * 2);
    q.memcpy(dxs, xs.data(), xs.size() * 4);
    q.wait();
    auto launch = [&]() -> bool {
        if (gate_up)
            return si::moe_dpas_ocl_gate_up_q5_layer_launch(
                    q, da, plane, db, plane, dsm, doff, E, dpair, dxq, dasa, dxs, dout, dh, N,
                    np + 512, K, N, np, top_k);
        if (qtype == 5)
            return si::moe_dpas_ocl_down_q5_layer_launch(q, da, plane, dsm, doff, E, dpair, dxq,
                                                         dasa, dxs, dout, N, np + 512, K, N, np);
        return si::moe_dpas_ocl_down_q6_layer_launch(q, da, plane, dsm, doff, E, dpair, dxq,
                                                     dasa, dxs, dout, N, np + 512, K, N, np);
    };
    bool ok = launch();
    q.wait();
    if (!ok) {
        std::printf("bench raw %s DECLINED\n", name);
        return false;
    }
    launch(); launch(); q.wait();
    const int reps = 8;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; i++) launch();
    q.wait();
    auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
    const double macs = (double)np * (double)K * (double)N2;
    std::printf("bench raw %-10s q%d np=%d: %.3f ms/layer, %.2f useful T-MAC/s\n", name, qtype,
                np, ms, macs / (ms * 1e-3) / 1e12);
    sycl::free(da, q); sycl::free(db, q); sycl::free(doff, q); sycl::free(dsm, q);
    sycl::free(dpair, q); sycl::free(dxq, q); sycl::free(dasa, q); sycl::free(dxs, q);
    sycl::free(dout, q); sycl::free(dh, q);
    return true;
}

static bool bench_raw_hist(sycl::queue & q, const char * name, int qtype, bool gate_up,
                           const std::vector<uint32_t> & hist, int l0, int l1, int K, int N) {
    const int E = 256, N2 = gate_up ? 2 * N : N;
    const int top_k = gate_up ? 8 : 0;
    const int ng = K / 32;
    const int rb = (K / 256) * (qtype == 5 ? 176 : 210);
    const size_t plane = (size_t)N * (size_t)rb;
    std::vector<uint8_t> bank_a, bank_b;
    raw_init_bank(bank_a, qtype, E, N, K, gate_up ? 0x11111111u : 0x22222222u);
    if (gate_up) raw_init_bank(bank_b, qtype, E, N, K, 0x33333333u);
    const int np_max = 7936;
    const int n_tok = gate_up ? np_max / top_k : np_max;
    std::vector<int32_t> smap(E), pair_dev(np_max);
    std::vector<int32_t> off_h(E + 1, 0);
    for (int e = 0; e < E; e++) smap[e] = e;
    for (int p = 0; p < np_max; p++) pair_dev[p] = (int32_t)(((long long)p * 17 + 3) % np_max);
    std::vector<int8_t> xq((size_t)n_tok * K, 1);
    std::vector<uint16_t> asa((size_t)n_tok * ng);
    std::vector<float> xs((size_t)n_tok * ng);
    uint32_t seed = 0x12345678u;
    auto rnd = [&]() { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; };
    for (size_t i = 0; i < xq.size(); i++) xq[i] = (int8_t)((int)(rnd() % 201) - 100);
    for (int r = 0; r < n_tok; r++)
        for (int g = 0; g < ng; g++) {
            asa[(size_t)r * ng + g] = f2h(0.01f + 0.002f * (float)(rnd() % 20));
            int s = 0;
            for (int k = 0; k < 32; k++) s += xq[(size_t)r * K + g * 32 + k];
            xs[(size_t)r * ng + g] = (float)s;
        }
    uint8_t * da = sycl::malloc_device<uint8_t>((size_t)E * plane, q);
    uint8_t * db = sycl::malloc_device<uint8_t>((size_t)E * plane, q);
    int32_t * doff = sycl::malloc_device<int32_t>(off_h.size(), q);
    int32_t * dsm = sycl::malloc_device<int32_t>(smap.size(), q);
    int32_t * dpair = sycl::malloc_device<int32_t>(pair_dev.size(), q);
    int8_t * dxq = sycl::malloc_device<int8_t>(xq.size(), q);
    uint16_t * dasa = sycl::malloc_device<uint16_t>(asa.size(), q);
    float * dxs = sycl::malloc_device<float>(xs.size(), q);
    float * dout = sycl::malloc_device<float>((size_t)np_max * N2, q);
    float * dh = sycl::malloc_device<float>((size_t)np_max * N, q);
    q.memcpy(da, bank_a.data(), bank_a.size());
    if (gate_up) q.memcpy(db, bank_b.data(), bank_b.size());
    q.memcpy(dsm, smap.data(), smap.size() * 4);
    q.memcpy(dpair, pair_dev.data(), pair_dev.size() * 4);
    q.memcpy(dxq, xq.data(), xq.size());
    q.memcpy(dasa, asa.data(), asa.size() * 2);
    q.memcpy(dxs, xs.data(), xs.size() * 4);
    q.wait();
    auto one_layer = [&](const uint32_t * row) -> bool {
        off_h[0] = 0;
        for (int e = 0; e < E; e++) off_h[e + 1] = off_h[e] + (int32_t)row[e];
        const int np = off_h[E];
        q.memcpy(doff, off_h.data(), off_h.size() * 4);
        if (gate_up)
            return si::moe_dpas_ocl_gate_up_q5_layer_launch(
                    q, da, plane, db, plane, dsm, doff, E, dpair, dxq, dasa, dxs, dout, dh, N,
                    np + 512, K, N, np, top_k);
        if (qtype == 5)
            return si::moe_dpas_ocl_down_q5_layer_launch(q, da, plane, dsm, doff, E, dpair, dxq,
                                                         dasa, dxs, dout, N, np + 512, K, N, np);
        return si::moe_dpas_ocl_down_q6_layer_launch(q, da, plane, dsm, doff, E, dpair, dxq,
                                                     dasa, dxs, dout, N, np + 512, K, N, np);
    };
    // One warm pass over all layers, then one timed pass.
    for (int il = l0; il < l1; il++) {
        if (!one_layer(&hist[(size_t)il * E])) { std::printf("hist %s DECLINED\n", name); return false; }
    }
    q.wait();
    auto t0 = std::chrono::steady_clock::now();
    for (int il = l0; il < l1; il++) {
        if (!one_layer(&hist[(size_t)il * E])) return false;
    }
    q.wait();
    auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double macs = 0.0;
    for (int il = l0; il < l1; il++) {
        int np = 0;
        for (int e = 0; e < E; e++) np += (int)hist[(size_t)il * E + e];
        macs += (double)np * (double)K * (double)N2;
    }
    std::printf("hist %-8s q%d L%d-%d: %7.2f ms total, %.2f ms/layer, %.2f T-MAC/s\n",
                name, qtype, l0, l1 - 1, ms, ms / (l1 - l0), macs / (ms * 1e-3) / 1e12);
    sycl::free(da, q); sycl::free(db, q); sycl::free(doff, q); sycl::free(dsm, q);
    sycl::free(dpair, q); sycl::free(dxq, q); sycl::free(dasa, q); sycl::free(dxs, q);
    sycl::free(dout, q); sycl::free(dh, q);
    return true;
}

static bool bench_u4_hist(sycl::queue & q, const char * name, bool cb4,
                           const std::vector<uint32_t> & hist, int l0, int l1) {
    const int E = 256, K = 2048, N = 512, N2 = 2 * N, ng = K / 32, top_k = 8;
    const int np_max = 7936, n_tok = np_max / top_k;
    const size_t vb = (size_t)N2 * (K / 2), sb = (size_t)ng * N2 * 2, gp = vb + 2 * sb;
    std::vector<uint8_t> bank((size_t)E * gp);
    for (size_t i = 0; i < bank.size(); i++) bank[i] = (uint8_t)((i * 37u + (i >> 8) * 11u + 7u) & 0xffu);
    for (int e = 0; e < E; e++) {
        uint16_t *scp = (uint16_t *)(bank.data() + (size_t)e * gp + vb);
        uint16_t *ofp = (uint16_t *)(bank.data() + (size_t)e * gp + vb + sb);
        for (int g = 0; g < ng; g++)
            for (int n = 0; n < N2; n++) {
                scp[(size_t)g * N2 + n] = f2h(0.01f + 0.002f * (float)((e * 3 + g * 5 + n * 7) % 23));
                ofp[(size_t)g * N2 + n] = cb4 ? 0 : f2h(-0.004f + 0.0004f * (float)((e + g * 2 + n * 13) % 21));
            }
    }
    std::vector<int8_t> xq((size_t)n_tok * K, 1);
    uint32_t seed = 0x12345678u;
    auto rnd = [&]() { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; };
    for (size_t i = 0; i < xq.size(); i++) xq[i] = (int8_t)((int)(rnd() % 201) - 100);
    std::vector<uint16_t> asa((size_t)n_tok * ng);
    std::vector<float> xs((size_t)n_tok * ng);
    for (int r = 0; r < n_tok; r++)
        for (int g = 0; g < ng; g++) {
            asa[(size_t)r * ng + g] = f2h(0.01f + 0.002f * (float)(rnd() % 20));
            int sum = 0;
            for (int k = 0; k < 32; k++) sum += xq[(size_t)r * K + g * 32 + k];
            xs[(size_t)r * ng + g] = (float)sum;
        }
    std::vector<int32_t> pair_dev(np_max), off_h(E + 1, 0);
    for (int p = 0; p < np_max; p++) pair_dev[p] = (int32_t)(((long long)p * 17 + 3) % np_max);
    uint8_t *dbank = sycl::malloc_device<uint8_t>((size_t)E * gp, q);
    int32_t *doff = sycl::malloc_device<int32_t>(off_h.size(), q);
    int8_t *dxq = sycl::malloc_device<int8_t>(xq.size(), q);
    uint16_t *dasa = sycl::malloc_device<uint16_t>(asa.size(), q);
    float *dxs = sycl::malloc_device<float>(xs.size(), q);
    int32_t *dpair = sycl::malloc_device<int32_t>(pair_dev.size(), q);
    float *dgu = sycl::malloc_device<float>((size_t)np_max * N2, q);
    float *dh = sycl::malloc_device<float>((size_t)np_max * N, q);
    q.memcpy(dbank, bank.data(), bank.size());
    q.memcpy(dxq, xq.data(), xq.size());
    q.memcpy(dasa, asa.data(), asa.size() * 2);
    q.memcpy(dxs, xs.data(), xs.size() * 4);
    q.memcpy(dpair, pair_dev.data(), pair_dev.size() * 4);
    q.wait();
    auto one_layer = [&](const uint32_t * row) -> bool {
        off_h[0] = 0;
        for (int e = 0; e < E; e++) off_h[e + 1] = off_h[e] + (int32_t)row[e];
        const int np = off_h[E];
        q.memcpy(doff, off_h.data(), off_h.size() * 4);
        return si::moe_dpas_ocl_gate_up_layer_launch(q, dbank, gp, doff, E, dpair, dxq, dasa, dxs,
                                                     dgu, dh, N, np + 512, K, N, np, top_k, cb4);
    };
    for (int il = l0; il < l1; il++) {
        if (!one_layer(&hist[(size_t)il * E])) { std::printf("hist %s DECLINED\n", name); return false; }
    }
    q.wait();
    auto t0 = std::chrono::steady_clock::now();
    for (int il = l0; il < l1; il++) if (!one_layer(&hist[(size_t)il * E])) return false;
    q.wait();
    auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double macs = 0.0;
    for (int il = l0; il < l1; il++) {
        int np = 0;
        for (int e = 0; e < E; e++) np += (int)hist[(size_t)il * E + e];
        macs += (double)np * (double)K * (double)N2;
    }
    std::printf("hist %-8s cb4=%d L%d-%d: %6.2f ms total, %.2f ms/layer, %.2f T-MAC/s\n", name,
                (int)cb4, l0, l1 - 1, ms, ms / (l1 - l0), macs / (ms * 1e-3) / 1e12);
    sycl::free(dbank, q); sycl::free(doff, q); sycl::free(dxq, q); sycl::free(dasa, q);
    sycl::free(dxs, q); sycl::free(dpair, q); sycl::free(dgu, q); sycl::free(dh, q);
    return true;
}

int main(int argc, char **argv) {
    sycl::queue q{sycl::gpu_selector_v};
    std::printf("test_moe_dpas_ocl dev=%s key=%s\n",
                q.get_device().get_info<sycl::info::device::name>().c_str(),
                si::dev::for_queue(q).key);
    if (std::strcmp(si::dev::for_queue(q).key, "arc_a770") != 0) {
        std::printf("not an A770 - skip\n");
        return 0;
    }
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    const char *hpath = si::env::str("PF_Q4_BENCH_HIST");
    if (bench && hpath) {
        FILE *f = std::fopen(hpath, "rb");
        if (!f) { std::printf("cannot open hist %s\n", hpath); return 2; }
        std::vector<uint32_t> hist(40 * 256);
        const size_t got = std::fread(hist.data(), 4, hist.size(), f);
        std::fclose(f);
        if (got != hist.size()) { std::printf("short hist\n"); return 2; }
        bool ok = true;
        ok = ok && bench_u4_hist(q, "u4_gu", false, hist, 8, 32);
        ok = ok && bench_u4_hist(q, "cb4_gu", true, hist, 0, 8);
        ok = ok && bench_raw_hist(q, "q5_gu", 5, true, hist, 32, 40, 2048, 512);
        ok = ok && bench_raw_hist(q, "q5_dn", 5, false, hist, 0, 32, 512, 2048);
        ok = ok && bench_raw_hist(q, "q6_dn", 6, false, hist, 32, 40, 512, 2048);
        si::moe_dpas_ocl_release(q);
        q.wait();
        return ok ? 0 : 2;
    }
    if (bench) {
        const int K = 2048, N = 512, E = 256;
        std::vector<int> u16(E, 16), u32(E, 32), route(E, 1);
        const int hot[20] = {900, 800, 700, 600, 500, 400, 300, 200, 150, 120,
                             110, 105, 100, 100, 100, 100, 100, 100, 100, 100};
        int used = 0;
        for (int i = 0; i < 20; i++) { route[i] = hot[i]; used += hot[i]; }
        int rem = 7936 - used;
        for (int e = 20; e < E; e++) { route[e] = 1; rem -= 1; } // 236 -> rem 1700
        for (int e = 20; e < E && rem > 0; e++) {
            int add = std::min(29, rem);
            route[e] += add; rem -= add;
        }
        bool ok = true;
        ok = ok && bench_case(q, "u16", u16, K, N, false);
        ok = ok && bench_case(q, "u32", u32, K, N, false);
        ok = ok && bench_case(q, "route", route, K, N, false);
        ok = ok && bench_case(q, "route_cb4", route, K, N, true);
        ok = ok && bench_raw_case(q, "q5_gu", 5, true, route, 2048, 512);
        ok = ok && bench_raw_case(q, "q5_dn", 5, false, route, 512, 2048);
        ok = ok && bench_raw_case(q, "q6_dn", 6, false, route, 512, 2048);
        si::moe_dpas_ocl_release(q);
        q.wait();
        return ok ? 0 : 2;
    }
    bool ok = run_case(q, false) && run_case(q, true);
    ok = ok && run_raw_case(q, 5, true);
    ok = ok && run_raw_case(q, 5, false);
    ok = ok && run_raw_case(q, 6, false);
    ok = ok && run_down_i8_case(q);
    ok = ok && run_down_u4_case(q);
    si::moe_dpas_ocl_release(q);
    q.wait();
    return ok ? 0 : 2;
}
