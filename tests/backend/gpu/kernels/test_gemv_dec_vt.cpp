// Model-free GPU unit test for gemv_dec_vt_launch.  Synthetic blocks for each
// supported GGUF type are uploaded as-is and compared against
// dequantize_row() + an fp64 dot with the same alpha/residual/act_up epilogue.
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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

struct Spec {
    int type;
    int K;
    int N;
    bool act_up;
    float alpha;
    bool residual;
};

static size_t sb_bytes(int type) {
    switch (type) {
    case 1:
    case 30: return 512;
    case 11: return 110;
    case 23: return 136;
    }
    return 0;
}

static void make_row(int type, uint8_t * row, int seed) {
    switch (type) {
    case 1: {
        uint16_t * p = (uint16_t *)row;
        for (int i = 0; i < 256; i++) {
            const uint16_t h = ggml_float_to_half(rnd(seed * 1000 + i, 1.f));
            std::memcpy(p + i, &h, 2);
        }
    } break;
    case 30: {
        uint16_t * p = (uint16_t *)row;
        for (int i = 0; i < 256; i++) {
            const float v = rnd(seed * 1000 + i, 1.f);
            uint32_t bits;
            std::memcpy(&bits, &v, 4);
            const uint16_t b = (uint16_t)(bits >> 16);
            std::memcpy(p + i, &b, 2);
        }
    } break;
    case 11: {
        auto * x = (block_q3_K *)row;
        const uint16_t d = ggml_float_to_half(0.125f);
        std::memcpy(&x->d, &d, 2);
        for (int i = 0; i < 32; i++) {
            x->hmask[i] = (uint8_t)((seed * 31 + i * 7) & 0xff);
        }
        for (int i = 0; i < 64; i++) {
            x->qs[i] = (uint8_t)((seed * 17 + i * 13) & 0xff);
        }
        for (int i = 0; i < 12; i++) {
            x->scales[i] = (uint8_t)((seed * 11 + i * 23) & 0xff);
        }
    } break;
    case 23: {
        auto * x = (block_iq4_xs *)row;
        const uint16_t d = ggml_float_to_half(0.25f);
        std::memcpy(&x->d, &d, 2);
        x->scales_h = (uint16_t)((seed * 19 + 5) & 0xffff);
        for (int i = 0; i < 4; i++) {
            x->scales_l[i] = (uint8_t)((seed * 29 + i * 9) & 0xff);
        }
        for (int i = 0; i < 128; i++) {
            x->qs[i] = (uint8_t)((seed * 37 + i * 3) & 0xff);
        }
    } break;
    }
}

static void run_case(queue & q, const std::vector<Spec> & specs) {
    const int K = specs[0].K;
    const int nsb = (K + 255) / 256;
    std::vector<std::vector<uint8_t>> wh(specs.size());
    std::vector<std::vector<float>> hx(specs.size()), hu(specs.size()), hr(specs.size()), hy(specs.size());
    std::vector<uint8_t *> dw(specs.size());
    std::vector<float *> dx(specs.size()), du(specs.size()), dr(specs.size()), dy(specs.size());
    std::vector<gemv_seg> segs(specs.size());
    int total_rows = 0;

    for (size_t si = 0; si < specs.size(); si++) {
        const Spec & s = specs[si];
        const size_t rb = (size_t)nsb * sb_bytes(s.type);
        wh[si].resize((size_t)s.N * rb);
        for (int r = 0; r < s.N; r++) {
            for (int sb = 0; sb < nsb; sb++) {
                make_row(s.type, wh[si].data() + (size_t)r * rb + (size_t)sb * sb_bytes(s.type), r + (int)si + 1);
            }
        }
        hx[si].resize(s.K);
        hu[si].resize(s.act_up ? s.K : 0);
        hr[si].resize(s.residual ? s.N : 0);
        hy[si].assign(s.N, 0.f);
        for (int i = 0; i < s.K; i++) {
            hx[si][i] = rnd((int)si * 100000 + i);
            if (s.act_up) {
                hu[si][i] = rnd((int)si * 100000 + i + 777, 1.f);
            }
        }
        for (int r = 0; r < s.N && s.residual; r++) {
            hr[si][r] = rnd((int)si * 1000 + r + 55, 0.5f);
        }

        dw[si] = sycl::malloc_device<uint8_t>(wh[si].size(), q);
        dx[si] = sycl::malloc_device<float>(hx[si].size(), q);
        du[si] = s.act_up ? sycl::malloc_device<float>(hu[si].size(), q) : nullptr;
        dr[si] = s.residual ? sycl::malloc_device<float>(hr[si].size(), q) : nullptr;
        dy[si] = sycl::malloc_device<float>(hy[si].size(), q);
        q.memcpy(dw[si], wh[si].data(), wh[si].size()).wait();
        q.memcpy(dx[si], hx[si].data(), hx[si].size() * 4).wait();
        if (du[si]) {
            q.memcpy(du[si], hu[si].data(), hu[si].size() * 4).wait();
        }
        if (dr[si]) {
            q.memcpy(dr[si], hr[si].data(), hr[si].size() * 4).wait();
        }

        gemv_seg & g = segs[si];
        g = gemv_seg{};
        g.w = dw[si];
        g.type = s.type;
        g.K = s.K;
        g.n_rows = s.N;
        g.x = dx[si];
        g.x_stride = s.K;
        g.act_up = du[si];
        g.out = dy[si];
        g.out_stride = s.N;
        g.residual = dr[si];
        g.alpha = s.alpha;
        total_rows += s.N;
    }

    gemv_seg * dsegs = sycl::malloc_device<gemv_seg>(specs.size(), q);
    q.memcpy(dsegs, segs.data(), specs.size() * sizeof(gemv_seg)).wait();
    gemv_dec_vt_launch(q, dsegs, (int)specs.size(), total_rows, nsb);
    for (size_t si = 0; si < specs.size(); si++) {
        q.memcpy(hy[si].data(), dy[si], hy[si].size() * 4).wait();
    }

    double maxd = 0, maxv = 0;
    for (size_t si = 0; si < specs.size(); si++) {
        const Spec & s = specs[si];
        const int nval = nsb * 256;
        std::vector<float> w(nval);
        for (int r = 0; r < s.N; r++) {
            dequantize_row(s.type, wh[si].data() + (size_t)r * (size_t)nsb * sb_bytes(s.type), w.data(), nval);
            double ref = 0;
            for (int k = 0; k < s.K; k++) {
                const float xv =
                    s.act_up ? (hx[si][k] / (1.f + std::exp(-hx[si][k]))) * hu[si][k] : hx[si][k];
                ref += (double)w[k] * (double)xv;
            }
            double got = (double)s.alpha * ref;
            if (s.residual) {
                got += hr[si][r];
            }
            maxd = std::max(maxd, std::fabs(got - (double)hy[si][r]));
            maxv = std::max(maxv, std::fabs(got));
        }
    }
    const bool ok = maxd <= 2e-4 * std::max(1.0, maxv);
    std::printf("gemv_dec_vt n_segs=%zu K=%-4d rows=%-3d max|exp|=%.3f max|diff|=%.3e %s\n", specs.size(), K,
                total_rows, maxv, maxd, ok ? "OK" : "FAIL");
    for (const Spec & s : specs) {
        std::printf("  type=%-2d N=%-3d up=%d a=%.2f res=%d\n", s.type, s.N, (int)s.act_up, s.alpha,
                    (int)s.residual);
    }
    if (!ok) {
        g_fail++;
    }

    sycl::free(dsegs, q);
    for (size_t si = 0; si < specs.size(); si++) {
        sycl::free(dw[si], q);
        sycl::free(dx[si], q);
        if (du[si]) {
            sycl::free(du[si], q);
        }
        if (dr[si]) {
            sycl::free(dr[si], q);
        }
        sycl::free(dy[si], q);
    }
}

// Synthetic timing harness: not registered as a ctest.  Run with
//   ./build/test_gemv_dec_vt bench
// It sets PF_Q4_VT_GEMV=0 before the first gemv_group_launch so the third
// column is the generic scalar path; the two VT columns call the launcher
// directly and switch PF_Q4_VT_WPR in-process.
static void bench_case(queue & q, int type, int K, int N) {
    const int nsb = (K + 255) / 256;
    const size_t rb = (size_t)nsb * sb_bytes(type);
    std::vector<uint8_t> wh((size_t)N * rb);
    for (int r = 0; r < N; r++) {
        for (int sb = 0; sb < nsb; sb++) {
            make_row(type, wh.data() + (size_t)r * rb + (size_t)sb * sb_bytes(type), r + 1);
        }
    }
    std::vector<float> hx(K);
    for (int i = 0; i < K; i++) {
        hx[i] = rnd(i);
    }
    uint8_t * dw = sycl::malloc_device<uint8_t>(wh.size(), q);
    float * dx = sycl::malloc_device<float>(hx.size(), q);
    float * dy = sycl::malloc_device<float>(N, q);
    q.memcpy(dw, wh.data(), wh.size()).wait();
    q.memcpy(dx, hx.data(), hx.size() * 4).wait();

    gemv_seg seg{};
    seg.w = dw;
    seg.type = (uint32_t)type;
    seg.K = K;
    seg.n_rows = N;
    seg.x = dx;
    seg.x_stride = K;
    seg.out = dy;
    seg.out_stride = N;
    seg.alpha = 1.f;
    gemv_seg * dsegs = sycl::malloc_device<gemv_seg>(1, q);
    q.memcpy(dsegs, &seg, sizeof(seg)).wait();

    const double bytes = (double)N * (double)rb + (double)N * K * 4 + (double)N * 4;
    constexpr int kReps = 40;
    const char * names[3] = {"wpr1", "wpr8", "generic"};
    std::printf("bench type=%-2d K=%-5d N=%-5d bytes/call=%.3f MB\n", type, K, N, bytes * 1e-6);
    for (int mode = 0; mode < 3; mode++) {
        if (mode < 2) {
            setenv("PF_Q4_VT_WPR", mode == 0 ? "1" : "8", 1);
            // the row gate would keep the wide shapes unsplit; lift it so this
            // column really measures the WPR=8 kernel
            setenv("PF_Q4_VT_ROWS", mode == 0 ? "0" : "1073741824", 1);
        }
        double best = 1e30;
        for (int round = 0; round < 3; round++) {
            for (int i = 0; i < 4; i++) {
                if (mode < 2) {
                    gemv_dec_vt_launch(q, dsegs, 1, N, nsb);
                } else {
                    gemv_group_launch(q, (uint32_t)type, dsegs, 1, N, 1, nsb, 0);
                }
            }
            q.wait();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kReps; i++) {
                if (mode < 2) {
                    gemv_dec_vt_launch(q, dsegs, 1, N, nsb);
                } else {
                    gemv_group_launch(q, (uint32_t)type, dsegs, 1, N, 1, nsb, 0);
                }
            }
            q.wait();
            const auto t1 = std::chrono::steady_clock::now();
            best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count() / kReps);
        }
        // gemv_multi_kernel derives n_sb from K/256, so the generic path drops a
        // short K tail (K=640 -> 2 of 3 superblocks); count only bytes it reads.
        const int gen_nsb = K / 256;
        const double mode_bytes = mode == 2 && gen_nsb != nsb
                                      ? (double)N * gen_nsb * sb_bytes(type) + (double)N * gen_nsb * 256 * 4 + N * 4
                                      : bytes;
        std::printf("  %-7s %.4f ms  %.2f GB/s\n", names[mode], best, mode_bytes / (best * 1e-3) * 1e-9);
    }
    sycl::free(dsegs, q);
    sycl::free(dw, q);
    sycl::free(dx, q);
    sycl::free(dy, q);
}

int main(int argc, char ** argv) {
    queue q(gpu_selector_v, property::queue::in_order{});
    if (argc > 1 && std::strcmp(argv[1], "bench") == 0) {
        setenv("PF_Q4_VT_GEMV", "0", 1);
        for (int type : {11, 23, 30}) {
            bench_case(q, type, 2560, 512);
            bench_case(q, type, 640, 2560);
        }
        return 0;
    }
    const int types[] = {1, 30, 11, 23};
    for (int type : types) {
        run_case(q, {{type, 256, 7, false, 1.f, false}});
        run_case(q, {{type, 640, 9, false, 1.f, false}}); // partial third superblock
        run_case(q, {{type, 768, 7, true, 1.25f, true}});
    }
    // Two segments of different types: exercises device-side type dispatch and
    // the multi-segment row -> (segment, row-in-segment) discovery.
    run_case(q, {{1, 256, 7, false, 1.f, false}, {23, 256, 9, true, 0.75f, true}});
    if (g_fail) {
        std::printf("gemv_dec_vt units FAILED (%d)\n", g_fail);
        return 1;
    }
    std::printf("gemv_dec_vt units OK\n");
    return 0;
}
