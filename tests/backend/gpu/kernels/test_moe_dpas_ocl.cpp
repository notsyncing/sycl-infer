#include <sycl/sycl.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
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
        si::moe_dpas_ocl_release(q);
        q.wait();
        return ok ? 0 : 2;
    }
    bool ok = run_case(q, false) && run_case(q, true);
    si::moe_dpas_ocl_release(q);
    q.wait();
    return ok ? 0 : 2;
}
