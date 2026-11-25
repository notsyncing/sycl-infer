// Model-free unit test for the dedicated Q2_0 (type 42) GEMV launcher.
// Synthetic blocks are built by hand, uploaded as-is, and compared against
// dequantize_row() + an f64 dot.  No GGUF and no engine is involved.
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

static float rnd(int i, float scale = 2.f) {
    const unsigned h = (unsigned)(i * 2654435761u + 1013904223u);
    return ((float)((h >> 8) & 0xffff) / 32768.f - 1.f) * scale;
}

static void make_row(uint8_t * row, int K, int seed) {
    const int nb = K / 64;
    for (int b = 0; b < nb; b++) {
        uint16_t d = (uint16_t)(0x3800 + ((seed + b) & 15));
        std::memcpy(row + (size_t)b * 18, &d, 2);
        for (int i = 0; i < 16; i++) {
            row[(size_t)b * 18 + 2 + i] = (uint8_t)((seed * 37 + b * 17 + i * 11) & 0xff);
        }
    }
}

static void run_case(queue & q, int K, int N, int TB, bool act_up) {
    const int nb = K / 64;
    std::vector<uint8_t> hw((size_t)N * nb * 18);
    for (int r = 0; r < N; r++) {
        make_row(hw.data() + (size_t)r * nb * 18, K, r + 1);
    }
    std::vector<float> hx((size_t)TB * K), hu((size_t)TB * K), hy((size_t)TB * N);
    for (size_t i = 0; i < hx.size(); i++) {
        hx[i] = rnd((int)i);
        hu[i] = rnd((int)i + 777, 1.f);
    }
    uint8_t * dw = sycl::malloc_device<uint8_t>(hw.size(), q);
    float * dx = sycl::malloc_device<float>(hx.size(), q);
    float * du = act_up ? sycl::malloc_device<float>(hu.size(), q) : nullptr;
    float * dy = sycl::malloc_device<float>(hy.size(), q);
    q.memcpy(dw, hw.data(), hw.size()).wait();
    q.memcpy(dx, hx.data(), hx.size() * 4).wait();
    if (du) {
        q.memcpy(du, hu.data(), hu.size() * 4).wait();
    }

    gemv_seg s{};
    s.w = dw;
    s.type = 42;
    s.K = K;
    s.n_rows = N;
    s.x = dx;
    s.x_stride = K;
    s.act_up = du;
    s.out = dy;
    s.out_stride = N;
    s.residual = nullptr;
    s.alpha = 1.f;
    gemv_seg * dsegs = sycl::malloc_device<gemv_seg>(1, q);
    q.memcpy(dsegs, &s, sizeof(s)).wait();
    q2_0_gemv_launch(q, dsegs, 1, N, TB, 0, 1);
    q.memcpy(hy.data(), dy, hy.size() * 4).wait();

    std::vector<float> w(K);
    double maxd = 0, maxv = 0;
    for (int t = 0; t < TB; t++) {
        for (int r = 0; r < N; r++) {
            dequantize_row(42, hw.data() + (size_t)r * nb * 18, w.data(), K);
            double ref = 0;
            for (int k = 0; k < K; k++) {
                const float xv = act_up ? (hx[(size_t)t * K + k] / (1.f + std::exp(-hx[(size_t)t * K + k]))) *
                                              hu[(size_t)t * K + k]
                                        : hx[(size_t)t * K + k];
                ref += (double)w[k] * xv;
            }
            const double got = hy[(size_t)t * N + r];
            maxd = std::max(maxd, std::fabs(ref - got));
            maxv = std::max(maxv, std::fabs(ref));
        }
    }
    const bool ok = maxd <= 2e-4 * std::max(1.0, maxv);
    std::printf("q2_0_gemv K=%-5d N=%-3d TB=%-2d up=%d n=%zu max|exp|=%.3f max|diff|=%.3e %s\n", K, N, TB,
                (int)act_up, hy.size(), maxv, maxd, ok ? "OK" : "FAIL");
    if (!ok) {
        g_fail++;
    }
    sycl::free(dw, q);
    sycl::free(dx, q);
    if (du) {
        sycl::free(du, q);
    }
    sycl::free(dy, q);
    sycl::free(dsegs, q);
}

int main() {
    queue q(gpu_selector_v, property::queue::in_order{});
    run_case(q, 256, 7, 1, false);
    run_case(q, 640, 9, 1, false); // partial superblock: 10 blocks of 64
    run_case(q, 2560, 16, 1, true);
    run_case(q, 640, 9, 8, false);
    run_case(q, 256, 7, 16, false);
    run_case(q, 256, 7, 32, false);
    if (g_fail) {
        std::printf("q2_0_gemv units FAILED (%d)\n", g_fail);
        return 1;
    }
    std::printf("q2_0_gemv units OK\n");
    return 0;
}
