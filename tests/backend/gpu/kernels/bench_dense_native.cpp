// Model-free A770 microbenchmark for the native dense stores/GEMMs.
// One weight tensor per GGUF type at K=2048, N=16384 (at least 14 MB of
// weights, beyond the 16 MB L2 for the 1-3 bit types) and M in {1,7,32,128,512}.
// Run with the default (dense_native=1) and PF_DENSE_NATIVE=0 (old oneDNN int8
// conversion path) in separate processes; PF_Q4_DENSE_DPAS=0 isolates the
// existing Q4_K u4 path at M>32, PF_NAT=0 forces the new mixed s8xu4 DPAS at
// M<=32.  Correctness is covered by test_dense_native / test_dense_stores.
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "backend/dnnl_gemm.h"
#include "device/device_profile.h"
#include "common/env.h"
#include "quant.h"

using namespace si;

static uint32_t lcg(uint32_t & s) {
    s = s * 1664525u + 1013904223u;
    return s;
}
static float rndf(uint32_t & s, float lo, float hi) {
    return lo + (hi - lo) * ((float)(lcg(s) >> 8) / 16777216.f);
}
static uint16_t hf(uint32_t & s, float lo, float hi) {
    return ggml_float_to_half(rndf(s, lo, hi));
}
static uint16_t f2bf16(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    return (uint16_t)((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}
static size_t row_bytes_for(uint32_t type, int K) {
    if (type == 2) return (size_t)(K / 32) * 18;
    if (type == 3) return (size_t)(K / 32) * 20;
    return quant_row_bytes(type, K);
}

static void fill_rows(uint32_t type, int K, int N, std::vector<uint8_t> & buf, uint32_t seed) {
    const size_t rb = row_bytes_for(type, K);
    buf.assign(rb * (size_t)N, 0);
    for (int n = 0; n < N; n++) {
        uint8_t * row = buf.data() + (size_t)n * rb;
        switch (type) {
        case 0: {
            float * p = (float *)row;
            for (int k = 0; k < K; k++) p[k] = rndf(seed, -0.5f, 0.5f);
        } break;
        case 1: {
            uint16_t * p = (uint16_t *)row;
            for (int k = 0; k < K; k++) p[k] = hf(seed, -0.5f, 0.5f);
        } break;
        case 30: {
            uint16_t * p = (uint16_t *)row;
            for (int k = 0; k < K; k++) p[k] = f2bf16(rndf(seed, -0.5f, 0.5f));
        } break;
        case 8: {
            block_q8_0 * b = (block_q8_0 *)row;
            for (int i = 0; i < K / 32; i++) {
                b[i].d = hf(seed, 0.002f, 0.006f);
                for (int k = 0; k < 32; k++) b[i].qs[k] = (int8_t)((int)(lcg(seed) % 255) - 127);
            }
        } break;
        case 2: case 3: {
            for (int i = 0; i < K / 32; i++) {
                uint8_t * blk = row + (size_t)i * (type == 2 ? 18 : 20);
                const uint16_t d = hf(seed, 0.002f, 0.006f);
                const uint16_t m = hf(seed, -0.005f, 0.005f);
                std::memcpy(blk, &d, 2);
                if (type == 3) std::memcpy(blk + 2, &m, 2);
                uint8_t * qs = blk + (type == 2 ? 2 : 4);
                for (int j = 0; j < 16; j++) qs[j] = (uint8_t)(lcg(seed) & 0xFF);
            }
        } break;
        case 6: {
            block_q5_0 * b = (block_q5_0 *)row;
            for (int i = 0; i < K / 32; i++) {
                b[i].d = hf(seed, 0.002f, 0.006f);
                for (int j = 0; j < 4; j++) b[i].qh[j] = (uint8_t)(lcg(seed) & 0xFF);
                for (int j = 0; j < 16; j++) b[i].qs[j] = (uint8_t)(lcg(seed) & 0xFF);
            }
        } break;
        case 7: {
            block_q5_1 * b = (block_q5_1 *)row;
            for (int i = 0; i < K / 32; i++) {
                b[i].d = hf(seed, 0.002f, 0.006f);
                b[i].m = hf(seed, -0.01f, 0.01f);
                for (int j = 0; j < 4; j++) b[i].qh[j] = (uint8_t)(lcg(seed) & 0xFF);
                for (int j = 0; j < 16; j++) b[i].qs[j] = (uint8_t)(lcg(seed) & 0xFF);
            }
        } break;
        case 12: {
            block_q4_K * b = (block_q4_K *)row;
            for (int i = 0; i < K / 256; i++) {
                b[i].d = hf(seed, 0.002f, 0.006f);
                b[i].dmin = hf(seed, 0.001f, 0.004f);
                for (int j = 0; j < K_SCALE_SIZE; j++) b[i].scales[j] = (uint8_t)(lcg(seed) & 0xFF);
                for (int j = 0; j < 128; j++) b[i].qs[j] = (uint8_t)(lcg(seed) & 0xFF);
            }
        } break;
        case 13: {
            block_q5_K * b = (block_q5_K *)row;
            for (int i = 0; i < K / 256; i++) {
                b[i].d = hf(seed, 0.002f, 0.006f);
                b[i].dmin = hf(seed, 0.001f, 0.004f);
                for (int j = 0; j < K_SCALE_SIZE; j++) b[i].scales[j] = (uint8_t)(lcg(seed) & 0xFF);
                for (int j = 0; j < 32; j++) b[i].qh[j] = (uint8_t)(lcg(seed) & 0xFF);
                for (int j = 0; j < 128; j++) b[i].qs[j] = (uint8_t)(lcg(seed) & 0xFF);
            }
        } break;
        case 14: {
            block_q6_K * b = (block_q6_K *)row;
            for (int i = 0; i < K / 256; i++) {
                for (int j = 0; j < 128; j++) b[i].ql[j] = (uint8_t)(lcg(seed) & 0xFF);
                for (int j = 0; j < 64; j++) b[i].qh[j] = (uint8_t)(lcg(seed) & 0xFF);
                for (int j = 0; j < 16; j++) b[i].scales[j] = (int8_t)((int)(lcg(seed) % 17) - 8);
                b[i].d = hf(seed, 0.002f, 0.006f);
            }
        } break;
        case 11: {
            block_q3_K * b = (block_q3_K *)row;
            for (int i = 0; i < K / 256; i++) {
                for (int j = 0; j < 32; j++) b[i].hmask[j] = (uint8_t)(lcg(seed) & 0xFF);
                for (int j = 0; j < 64; j++) b[i].qs[j] = (uint8_t)(lcg(seed) & 0xFF);
                for (int j = 0; j < 12; j++) b[i].scales[j] = (uint8_t)(lcg(seed) & 0xFF);
                b[i].d = hf(seed, 0.002f, 0.006f);
            }
        } break;
        case 20: {
            block_iq4_nl * b = (block_iq4_nl *)row;
            for (int i = 0; i < K / 32; i++) {
                b[i].d = hf(seed, 0.002f, 0.006f);
                for (int j = 0; j < 16; j++) b[i].qs[j] = (uint8_t)(lcg(seed) & 0xFF);
            }
        } break;
        case 23: {
            block_iq4_xs * b = (block_iq4_xs *)row;
            for (int i = 0; i < K / 256; i++) {
                b[i].d = hf(seed, 0.002f, 0.006f);
                b[i].scales_h = (uint16_t)(lcg(seed) & 0xFFFF);
                for (int j = 0; j < 4; j++) b[i].scales_l[j] = (uint8_t)(lcg(seed) & 0xFF);
                for (int j = 0; j < 128; j++) b[i].qs[j] = (uint8_t)(lcg(seed) & 0xFF);
            }
        } break;
        case 21: {
            block_iq3_s * b = (block_iq3_s *)row;
            for (int i = 0; i < K / 256; i++) {
                b[i].d = hf(seed, 0.002f, 0.006f);
                for (int j = 0; j < 64; j++) b[i].qs[j] = (uint8_t)(lcg(seed) & 0xFF);
                for (int j = 0; j < 8; j++) b[i].qh[j] = (uint8_t)(lcg(seed) & 0xFF);
                for (int j = 0; j < 32; j++) b[i].signs[j] = (uint8_t)(lcg(seed) & 0xFF);
                for (int j = 0; j < 4; j++) b[i].scales[j] = (uint8_t)(lcg(seed) & 0xFF);
            }
        } break;
        case 42: {
            block_q2_0 * b = (block_q2_0 *)row;
            for (int i = 0; i < K / 64; i++) {
                b[i].d = hf(seed, 0.002f, 0.006f);
                for (int j = 0; j < 16; j++) b[i].qs[j] = (uint8_t)(lcg(seed) & 0xFF);
            }
        } break;
        default: break;
        }
    }
}

int main(int argc, char ** argv) {
    int K = 2048, N = 16384;
    std::vector<int> types = {8, 30, 14, 6, 7, 2, 3, 12, 13, 11, 23, 20, 21, 42, 0, 1};
    std::vector<int> Ms = {1, 7, 32, 128, 512};
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--types") && i + 1 < argc) {
            types.clear();
            std::string s(argv[++i]);
            size_t pos = 0;
            while (pos < s.size()) {
                size_t c = s.find(',', pos);
                if (c == std::string::npos) c = s.size();
                types.push_back(atoi(s.substr(pos, c - pos).c_str()));
                pos = c + 1;
            }
        } else if (!strcmp(argv[i], "--Ms") && i + 1 < argc) {
            Ms.clear();
            std::string s(argv[++i]);
            size_t pos = 0;
            while (pos < s.size()) {
                size_t c = s.find(',', pos);
                if (c == std::string::npos) c = s.size();
                Ms.push_back(atoi(s.substr(pos, c - pos).c_str()));
                pos = c + 1;
            }
        }
    }
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    const auto & dp = si::dev::for_queue(q);
    printf("# device=%s dense_native_profile=%d PF_DENSE_NATIVE=%s K=%d N=%d\n",
           q.get_device().get_info<sycl::info::device::name>().c_str(), dp.wt.dense_native,
           si::env::str("PF_DENSE_NATIVE") ? si::env::str("PF_DENSE_NATIVE") : "unset", K, N);
    int maxM = 1;
    for (int m : Ms) maxM = std::max(maxM, m);
    dnnl_gemm D(q, maxM, K);
    float * x = sycl::malloc_device<float>((size_t)maxM * K, q);
    float * out = sycl::malloc_device<float>((size_t)maxM * N, q);
    printf("# out=%p align64=%d\n", (void *)out, (int)(((uintptr_t)out) % 64));
    std::vector<float> hx((size_t)maxM * K);
    uint32_t xseed = 0x12345678u;
    for (size_t i = 0; i < hx.size(); i++) hx[i] = rndf(xseed, -1.f, 1.f);
    q.memcpy(x, hx.data(), hx.size() * 4).wait();
    // kernel JIT warmup on the first type only
    for (int type : types) {
        const size_t rb = row_bytes_for((uint32_t)type, K);
        std::vector<uint8_t> rows;
        fill_rows((uint32_t)type, K, N, rows, 0x5eed0000u + (uint32_t)type);
        const void * key = (const void *)(uintptr_t)(0x900000u + (uintptr_t)type * 0x10000u);
        const size_t wb0 = D.weight_bytes();
        const bool added = D.add_weight(key, rows.data(), (uint32_t)type, K, N, /*eager=*/false, /*lazy=*/true);
        const size_t wb = D.weight_bytes() - wb0;
        if (!added || !D.has_weight(key)) {
            printf("type=%-2d SKIP add_weight=%d has_weight=%d\n", type, (int)added, (int)D.has_weight(key));
            continue;
        }
        printf("type=%-2d store_bytes=%zu B/weight=%.4f\n", type, wb, (double)wb / ((double)K * N));
        for (int M : Ms) {
            if (M > maxM) continue;
            act_view v = D.quantize(x, nullptr, K, 0, M, K, true, true);
            if (!v.valid()) {
                printf("type=%-2d M=%-4d quantize_invalid\n", type, M);
                continue;
            }
            const bool ok = D.gemm(v, key, nullptr, 1.f, M, K, out, N);
            q.wait();
            if (!ok) {
                printf("type=%-2d M=%-4d gemm_false\n", type, M);
                continue;
            }
            int reps = M <= 32 ? 30 : (M <= 128 ? 15 : 10);
            int warm = M <= 32 ? 5 : 4;
            auto tstart = std::chrono::high_resolution_clock::now();
            for (int r = 0; r < warm; r++) {
                act_view wv = D.quantize(x, nullptr, K, 0, M, K, true, true);
                D.gemm(wv, key, nullptr, 1.f, M, K, out, N);
                q.wait();
            }
            // Clock ramp: a ~1 ms GEMM warms the GPU to its boost clock in a
            // few ms, so short best-of-N loops otherwise report a low-clock
            // number.  Keep the card busy for ~300 ms before timing this cell.
            while (std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tstart).count() < 300.0) {
                act_view wv = D.quantize(x, nullptr, K, 0, M, K, true, true);
                D.gemm(wv, key, nullptr, 1.f, M, K, out, N);
                q.wait();
            }
            double best = 1e30, sum = 0.0;
            for (int r = 0; r < reps; r++) {
                auto t0 = std::chrono::high_resolution_clock::now();
                act_view wv = D.quantize(x, nullptr, K, 0, M, K, true, true);
                D.gemm(wv, key, nullptr, 1.f, M, K, out, N);
                q.wait();
                double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
                best = std::min(best, ms);
                sum += ms;
            }
            const double avg = sum / reps;
            // Quantize-only and GEMM-only (view computed once, reused) so the
            // GEMM kernel ceiling is visible next to the combined call cost.
            double qbest = 1e30, gbest = 1e30;
            for (int r = 0; r < reps; r++) {
                auto t0 = std::chrono::high_resolution_clock::now();
                act_view wv = D.quantize(x, nullptr, K, 0, M, K, true, true);
                q.wait();
                qbest = std::min(qbest, std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count());
            }
            for (int r = 0; r < reps; r++) {
                act_view wv = D.quantize(x, nullptr, K, 0, M, K, true, true);
                q.wait();
                auto t0 = std::chrono::high_resolution_clock::now();
                D.gemm(wv, key, nullptr, 1.f, M, K, out, N);
                q.wait();
                gbest = std::min(gbest, std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count());
            }
            const double gbs = ((double)wb / 1e9) / (best / 1e3);
            const double tmac = ((double)M * K * N / 1e12) / (best / 1e3);
            const double gtmac = ((double)M * K * N / 1e12) / (gbest / 1e3);
            printf("type=%-2d M=%-4d best_ms=%.4f avg_ms=%.4f q_ms=%.4f gemm_ms=%.4f GB/s=%.1f T-MAC/s=%.2f gemm_T-MAC/s=%.2f\n",
                   type, M, best, avg, qbest, gbest, gbs, tmac, gtmac);
            fflush(stdout);
        }
    }
    sycl::free(x, q);
    sycl::free(out, q);
    return 0;
}
