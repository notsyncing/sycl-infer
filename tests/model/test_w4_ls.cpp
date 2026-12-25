// Verifies the LS-affine generic u4 packer (w4_pack_any_ls, PF_Q4_U4_ALL_LS)
// against the historical min/max generic pack:
//   * same layout/bytes, valid nibbles and f16 step/off;
//   * lower aggregate reconstruction error on synthetic Q8_0 groups;
//   * the u4 prefill identity (step*qdot + off*xs) matches the stored grid.
#include "quant.h"
#include "w4.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

static float h16(uint16_t h) {
    return ggml_half_to_float(h);
}

static double rel_l2(const si::w4t & w, const std::vector<float> & ref, int K, int N, int row) {
    const int G = si::w4_group();
    const int ng = K / G;
    double num = 0.0, den = 0.0;
    for (int k = 0; k < K; k++) {
        const size_t idx = (size_t)row * (size_t)K + (size_t)k;
        const int q = (w.vals[idx >> 1] >> ((idx & 1) * 4)) & 0xF;
        const size_t gi = (size_t)(k / G) * (size_t)N + (size_t)row;
        const double got = (double)h16(w.off[gi]) + (double)h16(w.scale[gi]) * (double)q;
        const double d = got - (double)ref[(size_t)row * (size_t)K + (size_t)k];
        num += d * d;
        den += (double)ref[(size_t)row * (size_t)K + (size_t)k] *
               (double)ref[(size_t)row * (size_t)K + (size_t)k];
    }
    (void)ng;
    return den > 0.0 ? std::sqrt(num / den) : 0.0;
}

int main() {
    const int N = 64, K = 64;
    const int rb = (K / 32) * 34;
    std::vector<uint8_t> blocks((size_t)N * (size_t)rb);
    std::vector<float> ref((size_t)N * (size_t)K);
    std::mt19937 rng(0x51a7c3u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int n = 0; n < N; n++) {
        for (int g = 0; g < K / 32; g++) {
            float w[32];
            float mx = 0.f;
            for (int j = 0; j < 32; j++) {
                w[j] = nd(rng);
                mx = std::max(mx, std::fabs(w[j]));
            }
            const float d = mx > 0.f ? mx / 127.f : 1.f;
            uint8_t * bp = blocks.data() + (size_t)n * (size_t)rb + (size_t)g * 34;
            const uint16_t dh = ggml_float_to_half(d);
            bp[0] = (uint8_t)(dh & 0xff);
            bp[1] = (uint8_t)(dh >> 8);
            for (int j = 0; j < 32; j++) {
                int q = (int)std::lround(w[j] / d);
                q = std::max(-127, std::min(127, q));
                bp[2 + j] = (uint8_t)(int8_t)q;
                ref[(size_t)n * (size_t)K + (size_t)g * 32 + j] = h16(dh) * (float)q;
            }
        }
    }
    si::w4t mm, ls;
    if (!si::w4_pack_any(8, blocks.data(), K, N, mm) ||
        !si::w4_pack_any_ls(8, blocks.data(), K, N, ls)) {
        std::printf("pack failed\n");
        return 1;
    }
    if (mm.vals.size() != ls.vals.size() || mm.scale.size() != ls.scale.size() ||
        mm.off.size() != ls.off.size() || mm.K != ls.K || mm.N != ls.N || mm.G != ls.G) {
        std::printf("layout mismatch\n");
        return 1;
    }
    double sum_mm = 0.0, sum_ls = 0.0, worst_ls = 0.0;
    for (int n = 0; n < N; n++) {
        const double em = rel_l2(mm, ref, K, N, n);
        const double el = rel_l2(ls, ref, K, N, n);
        sum_mm += em;
        sum_ls += el;
        worst_ls = std::max(worst_ls, el);
    }
    const double avg_mm = sum_mm / N, avg_ls = sum_ls / N;
    // Check the prefill identity for the LS store on row 0 with a deterministic
    // int8 activation: sum step*qdot + off*xs equals sum_k reconstruct*x_k.
    const int G = si::w4_group();
    std::vector<int8_t> x((size_t)K);
    for (int k = 0; k < K; k++) x[(size_t)k] = (int8_t)((k * 37 + 11) % 255 - 127);
    double lhs = 0.0, rhs = 0.0;
    for (int k = 0; k < K; k++) {
        const size_t idx = (size_t)k;
        const int q = (ls.vals[idx >> 1] >> ((idx & 1) * 4)) & 0xF;
        const size_t gi = (size_t)(k / G);
        const double w = (double)h16(ls.off[gi]) + (double)h16(ls.scale[gi]) * (double)q;
        lhs += w * (double)x[(size_t)k];
    }
    for (int g = 0; g < K / G; g++) {
        const size_t gi = (size_t)g;
        double qdot = 0.0, xs = 0.0;
        for (int k = g * G; k < (g + 1) * G; k++) {
            const size_t idx = (size_t)k;
            const int q = (ls.vals[idx >> 1] >> ((idx & 1) * 4)) & 0xF;
            qdot += (double)q * (double)x[(size_t)k];
            xs += (double)x[(size_t)k];
        }
        rhs += (double)h16(ls.scale[gi]) * qdot + (double)h16(ls.off[gi]) * xs;
    }
    const double id_err = std::fabs(lhs - rhs);
    std::printf("w4 LS pack: avg relL2 minmax=%.6f ls=%.6f ratio=%.4f worst_ls=%.6f id_err=%.3g\n",
                avg_mm, avg_ls, avg_ls / avg_mm, worst_ls, id_err);
    const bool ok = avg_ls < avg_mm * 0.98 && id_err < 1e-4 && worst_ls < 0.25;
    std::printf("%s\n", ok ? "w4 LS pack OK" : "w4 LS pack FAILED");
    return ok ? 0 : 1;
}
