// Model-free GPU test of the native dense stores in dnnl_gemm (A770 default):
//   * every dense GGUF type is stored in its native representation (no int8
//     re-quantization copy added for non-Q8 types);
//   * gemm()/gemv dispatch (M=1 decode and M>1 batched/prefill) matches the
//     documented dequantization within the metadata/accumulation tolerance.
// Fixed seed; tails in M/N/K; all types the dense oneDNN path used to convert.
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#include "backend/dnnl_gemm.h"
// The native M>1 paths invoke dense_ocl_i8_gemm_launch / dense_ocl_bf16_gemm_launch /
// dense_ocl_u4_gemm_launch / dense_ocl_k5_gemm_launch / dense_ocl_cb4_gemm_launch /
// dense_ocl_q6_gemm_launch / dense_ocl_q3_gemm_launch / dense_ocl_iq3s_gemm_launch /
// dense_ocl_iq3s_gemv_launch / dense_ocl_q2_gemm_launch / dense_ocl_corr_f16_launch
// and dense_pack_bf16_launch through dnnl_gemm::gemm (or directly below for the
// f16 offset-correction kernel); ESIMD dense_* fallbacks are covered in
// test_dense_native.
#include "backend/gpu/kernels/kernels.h"
#include "device/device_profile.h"
#include "quant.h"

using namespace si;

static int g_fail = 0;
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
static float bf162f(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static size_t row_bytes_for(uint32_t type, int K) {
    switch (type) {
    case 2: return (size_t)(K / 32) * 18;
    case 3: return (size_t)(K / 32) * 20;
    default: return quant_row_bytes(type, K);
    }
}

static bool supported_ref_type(uint32_t t) {
    switch (t) {
    case 0: case 1: case 30: case 2: case 3: case 6: case 7: case 8: case 11: case 12: case 13: case 14:
    case 20: case 21: case 23: return true;
    default: return false;
    }
}

static void fill_row(uint32_t type, int K, uint8_t * row, uint32_t & seed) {
    const size_t rb = row_bytes_for(type, K);
    std::memset(row, 0, rb);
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
    default: break;
    }
}

static void dequant_ref(uint32_t type, const uint8_t * row, int K, std::vector<float> & w) {
    w.assign((size_t)K, 0.f);
    if (type == 2 || type == 3) {
        for (int i = 0; i < K / 32; i++) {
            const uint8_t * blk = row + (size_t)i * (type == 2 ? 18 : 20);
            const uint16_t db = (uint16_t)(blk[0] | (blk[1] << 8));
            const uint16_t mb = type == 3 ? (uint16_t)(blk[2] | (blk[3] << 8)) : 0;
            const float d = ggml_half_to_float(db);
            const float m = type == 3 ? ggml_half_to_float(mb) : 0.f;
            const uint8_t * qs = blk + (type == 2 ? 2 : 4);
            for (int j = 0; j < 16; j++) {
                const int q0 = qs[j] & 15, q1 = qs[j] >> 4;
                if (type == 2) {
                    w[(size_t)i * 32 + j] = d * (float)(q0 - 8);
                    w[(size_t)i * 32 + 16 + j] = d * (float)(q1 - 8);
                } else {
                    w[(size_t)i * 32 + j] = d * (float)q0 + m;
                    w[(size_t)i * 32 + 16 + j] = d * (float)q1 + m;
                }
            }
        }
        return;
    }
    dequantize_row(type, row, w.data(), K);
}

struct type_case {
    uint32_t type;
    int K;
    int N;
    double rtol;
    const char * name;
};

static bool run_type(dnnl_gemm & D, sycl::queue & q, const type_case & tc) {
    const int K = tc.K, N = tc.N;
    const size_t rb = row_bytes_for(tc.type, K);
    uint32_t seed = 0x5eed0000u + tc.type * 977u + (uint32_t)K;
    std::vector<uint8_t> rows(rb * (size_t)N);
    for (int n = 0; n < N; n++) {
        fill_row(tc.type, K, rows.data() + (size_t)n * rb, seed);
    }
    const uintptr_t key_id = 0x100000u + (uintptr_t)tc.type * 0x10000u + (uintptr_t)K * 256u + (uintptr_t)N;
    const void * key = (const void *)key_id;
    const size_t wb0 = D.weight_bytes();
    const bool added = D.add_weight(key, rows.data(), tc.type, K, N);
    if (!added) {
        printf("%-8s K=%d N=%d add_weight returned false\n", tc.name, K, N);
        return false;
    }
    const size_t wb = D.weight_bytes() - wb0;
    // native bytes: no extra int8 plane for non-Q8 types
    size_t expect = 0;
    switch (tc.type) {
    case 8: expect = (size_t)N * K + (size_t)(K / 32) * N * 2; break;
    case 30: expect = (size_t)N * K * 2; break;
    case 14: expect = (size_t)N * (K / 2) + (size_t)N * (K / 4) + (size_t)N * (K / 16)
                      + (size_t)(K / 256) * N * 2; break;
    case 0: expect = (size_t)N * K * 4; break;
    case 1: expect = (size_t)N * K * 2; break;
    case 2: case 3: case 12: expect = (size_t)N * (K / 2) + (size_t)(K / 32) * N * 4; break;
    case 6: case 7: case 13: expect = (size_t)N * (K / 2) + (size_t)N * (K / 8)
                                      + (size_t)(K / 32) * N * 4; break;
    case 11: expect = (size_t)N * (K / 4) + (size_t)N * (K / 8) + (size_t)(K / 16) * N * 4; break;
    case 20: case 23: expect = (size_t)N * (K / 2) + (size_t)(K / 32) * N * 2; break;
    case 21: expect = (size_t)(K / 256) * N * sizeof(block_iq3_s); break;
    case 42: expect = (size_t)(K / 64) * N * sizeof(block_q2_0); break;
    default: expect = wb; break;
    }
    const bool wb_ok = wb == expect;
    if (!wb_ok) {
        printf("%-8s K=%d N=%d weight_bytes=%zu expected=%zu (int8 copy-leak?)\n", tc.name, K, N, wb, expect);
    }
    bool ok = wb_ok && D.has_weight(key) && D.has_weight_native(key)
              && D.weight_kind(key) == dnnl_gemm::weight_store_kind::native_width;
    if (wb_ok && D.has_weight(key) && !D.has_weight_native(key)) {
        printf("%-8s K=%d N=%d has_weight_native false (store-kind regression)\n", tc.name, K, N);
    }
    std::vector<std::vector<float>> wref((size_t)N);
    if (tc.type != 30 && tc.type != 0 && tc.type != 1) {
        for (int n = 0; n < N; n++) {
            dequant_ref(tc.type, rows.data() + (size_t)n * rb, K, wref[(size_t)n]);
        }
    }
    if (tc.type == 2 || tc.type == 3) {
        const uint8_t * vals = nullptr;
        const uint16_t * scales = nullptr, * offs = nullptr;
        int sK = 0, sN = 0;
        if (D.w4_planes(key, &vals, &scales, &offs, &sK, &sN)) {
            std::vector<uint8_t> hv((size_t)N * (K / 2));
            std::vector<uint16_t> hs((size_t)(K / 32) * N), ho((size_t)(K / 32) * N);
            q.memcpy(hv.data(), vals, hv.size()).wait();
            q.memcpy(hs.data(), scales, hs.size() * 2).wait();
            q.memcpy(ho.data(), offs, ho.size() * 2).wait();
            double mx = 0.0;
            for (int n = 0; n < N; n++)
                for (int k = 0; k < K; k++) {
                    const uint8_t byte = hv[(size_t)n * (K / 2) + (size_t)(k >> 1)];
                    const int qv = (k & 1) ? (byte >> 4) : (byte & 15);
                    const double st = ggml_half_to_float(hs[(size_t)(k / 32) * N + n]);
                    const double of = ggml_half_to_float(ho[(size_t)(k / 32) * N + n]);
                    const double sw = st * qv + of;
                    mx = std::max(mx, std::fabs(sw - (double)wref[(size_t)n][(size_t)k]));
                }
            printf("%-8s store-vs-ref max|dw|=%.4g\n", tc.name, mx);
        }
    }
    const int Ms[] = {1, 7, 17, 65, 128, 256, 512};
    for (int M : Ms) {
        if (tc.type == 30 || tc.type == 0 || tc.type == 1) {
            std::vector<std::vector<float>> wq((size_t)N);
            for (int n = 0; n < N; n++) {
                if (tc.type == 30) {
                    wq[(size_t)n].resize(K);
                    for (int k = 0; k < K; k++) wq[(size_t)n][k] = bf162f((uint16_t)(rows[(size_t)n * rb + 2 * k] |
                                                                                      ((uint16_t)rows[(size_t)n * rb + 2 * k + 1] << 8)));
                } else if (tc.type == 0) {
                    wq[(size_t)n].resize(K);
                    std::memcpy(wq[(size_t)n].data(), rows.data() + (size_t)n * rb, (size_t)K * 4);
                } else {
                    wq[(size_t)n].resize(K);
                    for (int k = 0; k < K; k++) {
                        const uint16_t h = (uint16_t)(rows[(size_t)n * rb + 2 * k] |
                                                      ((uint16_t)rows[(size_t)n * rb + 2 * k + 1] << 8));
                        wq[(size_t)n][k] = ggml_half_to_float(h);
                    }
                }
            }
            std::vector<float> x((size_t)M * K);
            for (size_t i = 0; i < x.size(); i++) x[i] = rndf(seed, -1.f, 1.f);
            float * dx = sycl::malloc_device<float>(x.size(), q);
            q.memcpy(dx, x.data(), x.size() * 4).wait();
            act_view v = D.quantize(dx, nullptr, K, 0, M, K, true, true);
            if (!v.valid()) {
                printf("%-8s quantize failed M=%d\n", tc.name, M);
                ok = false;
                continue;
            }
            std::vector<float> out((size_t)M * N);
            float * dout = sycl::malloc_device<float>(out.size(), q);
            const bool ran = D.gemm(v, key, nullptr, 1.f, M, K, dout, N);
            if (!ran) {
                printf("%-8s M=%d gemm returned false\n", tc.name, M);
                ok = false;
                sycl::free(dx, q); sycl::free(dout, q);
                continue;
            }
            q.memcpy(out.data(), dout, out.size() * 4).wait();
            double mx = 0.0, mref = 0.0;
            for (int m = 0; m < M; m++) {
                std::vector<float> xr((size_t)K);
                for (int k = 0; k < K; k++) {
                    float xv = x[(size_t)m * K + k];
                    if (tc.type == 30 && (M > 1 || (K % 256) != 0)) xv = bf162f(f2bf16(xv));
                    xr[(size_t)k] = xv;
                }
                for (int n = 0; n < N; n++) {
                    double acc = 0.0;
                    for (int k = 0; k < K; k++) acc += (double)wq[(size_t)n][k] * xr[(size_t)k];
                    const double d = std::fabs((double)out[(size_t)m * N + (size_t)n] - acc);
                    mx = std::max(mx, d);
                    mref = std::max(mref, std::fabs(acc));
                }
            }
            const bool pass = mx <= tc.rtol * std::max(1.0, mref);
            if (!pass) {
                printf("%-8s M=%d max|diff|=%.3g max|ref|=%.3g FAIL\n", tc.name, M, mx, mref);
                ok = false;
            }
            sycl::free(dx, q); sycl::free(dout, q);
        } else {
            std::vector<float> x((size_t)M * K);
            for (size_t i = 0; i < x.size(); i++) x[i] = rndf(seed, -1.f, 1.f);
            float * dx = sycl::malloc_device<float>(x.size(), q);
            q.memcpy(dx, x.data(), x.size() * 4).wait();
            act_view v = D.quantize(dx, nullptr, K, 0, M, K, true, true);
            if (!v.valid()) {
                printf("%-8s quantize failed M=%d\n", tc.name, M);
                ok = false;
                continue;
            }
            q.wait();
            const int ng = K / 32;
            std::vector<int8_t> xq((size_t)M * K);
            std::vector<uint16_t> asa((size_t)M * ng);
            std::vector<float> xs((size_t)M * ng);
            q.memcpy(xq.data(), D.act_grp_data(v), xq.size()).wait();
            q.memcpy(asa.data(), D.act_grp_scales(v), asa.size() * 2).wait();
            q.memcpy(xs.data(), D.act_group_sums(v), xs.size() * 4).wait();
            std::vector<float> out((size_t)M * N);
            float * dout = sycl::malloc_device<float>(out.size(), q);
            const bool ran = D.gemm(v, key, nullptr, 1.f, M, K, dout, N);
            if (!ran) {
                printf("%-8s M=%d gemm returned false\n", tc.name, M);
                ok = false;
                sycl::free(dx, q); sycl::free(dout, q);
                continue;
            }
            q.memcpy(out.data(), dout, out.size() * 4).wait();
            double mx = 0.0, mref = 0.0;
            for (int m = 0; m < M; m++) {
                for (int n = 0; n < N; n++) {
                    double acc = 0.0;
                    for (int g = 0; g < ng; g++) {
                        const double av = ggml_half_to_float(asa[(size_t)m * ng + g]);
                        double s = 0.0;
                        for (int k = 0; k < 32; k++) {
                            s += (double)wref[(size_t)n][(size_t)g * 32 + k] *
                                 (double)xq[(size_t)m * K + (size_t)g * 32 + k];
                        }
                        acc += av * s;
                    }
                    const double d = std::fabs((double)out[(size_t)m * N + (size_t)n] - acc);
                    mx = std::max(mx, d);
                    mref = std::max(mref, std::fabs(acc));
                }
            }
            const bool pass = mx <= tc.rtol * std::max(1.0, mref);
            if (!pass) {
                printf("%-8s M=%d max|diff|=%.3g max|ref|=%.3g FAIL\n", tc.name, M, mx, mref);
                ok = false;
            }
            sycl::free(dx, q); sycl::free(dout, q);
        }
    }
    printf("%-8s K=%d N=%d: %s (B/weight=%.4f)\n", tc.name, K, N, ok ? "OK" : "FAIL",
           (double)wb / ((double)K * N));
    return ok;
}

static bool test_ocl_corr(sycl::queue & q) {
    if (!dense_ocl_enabled(q)) {
        printf("corr_f16: dense_ocl disabled, SKIP\n");
        return true;
    }
    struct shape { int M, N, ng; };
    const shape shapes[] = {{7, 17, 16}, {17, 33, 8}, {65, 17, 24}};
    uint32_t seed = 0x0f16c0deu;
    bool ok = true;
    for (const auto & sh : shapes) {
        const int M = sh.M, N = sh.N, ng = sh.ng;
        std::vector<uint16_t> cs((size_t)M * ng), off((size_t)ng * N);
        std::vector<float> mainv((size_t)M * N), res((size_t)M * N);
        for (auto & v : cs) v = hf(seed, -0.5f, 0.5f);
        for (auto & v : off) v = hf(seed, -0.5f, 0.5f);
        for (auto & v : mainv) v = rndf(seed, -1.f, 1.f);
        for (auto & v : res) v = rndf(seed, -1.f, 1.f);
        uint16_t * dcs = sycl::malloc_device<uint16_t>(cs.size(), q);
        uint16_t * doff = sycl::malloc_device<uint16_t>(off.size(), q);
        float * dmain = sycl::malloc_device<float>(mainv.size(), q);
        float * dres = sycl::malloc_device<float>(res.size(), q);
        float * dout = sycl::malloc_device<float>(mainv.size(), q);
        q.memcpy(dcs, cs.data(), cs.size() * 2).wait();
        q.memcpy(doff, off.data(), off.size() * 2).wait();
        q.memcpy(dmain, mainv.data(), mainv.size() * 4).wait();
        q.memcpy(dres, res.data(), res.size() * 4).wait();
        const float alpha = 0.75f;
        const bool launched = dense_ocl_corr_f16_launch(q, dcs, doff, dmain, dres, dout, N, M, ng, N, alpha);
        if (!launched) {
            printf("corr_f16 M=%d N=%d ng=%d launch declined\n", M, N, ng);
            ok = false;
        } else {
            q.wait();
            std::vector<float> out((size_t)M * N);
            q.memcpy(out.data(), dout, out.size() * 4).wait();
            double mx = 0.0, mref = 0.0;
            for (int m = 0; m < M; m++) {
                for (int n = 0; n < N; n++) {
                    double corr = 0.0;
                    for (int g = 0; g < ng; g++) {
                        corr += (double)ggml_half_to_float(cs[(size_t)m * ng + g]) *
                                (double)ggml_half_to_float(off[(size_t)g * N + n]);
                    }
                    const double r = alpha * ((double)mainv[(size_t)m * N + n] + corr) + res[(size_t)m * N + n];
                    const double d = std::fabs((double)out[(size_t)m * N + n] - r);
                    mx = std::max(mx, d);
                    mref = std::max(mref, std::fabs(r));
                }
            }
            if (mx > 2e-3 * std::max(1.0, mref)) {
                printf("corr_f16 M=%d N=%d ng=%d max|diff|=%.3g max|ref|=%.3g FAIL\n", M, N, ng, mx, mref);
                ok = false;
            }
        }
        sycl::free(dcs, q); sycl::free(doff, q); sycl::free(dmain, q); sycl::free(dres, q); sycl::free(dout, q);
    }
    printf("test_dense_stores corr_f16: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_ocl_u4_i4(sycl::queue & q) {
    if (!dense_ocl_enabled(q)) {
        printf("u4_i4: dense_ocl disabled, SKIP\n");
        return true;
    }
    const int M = 7, K = 64, N = 17;
    const int ng = K / 32;
    uint32_t seed = 0x4b1d2e3fu;
    std::vector<uint8_t> vals((size_t)N * (K / 2));
    std::vector<uint16_t> scale((size_t)ng * N), off((size_t)ng * N);
    for (auto & v : vals) v = (uint8_t)(lcg(seed) & 0xFF);
    for (int g = 0; g < ng; g++)
        for (int n = 0; n < N; n++) {
            scale[(size_t)g * N + n] = hf(seed, 0.002f, 0.006f);
            off[(size_t)g * N + n] = hf(seed, -0.01f, 0.01f);
        }
    std::vector<int8_t> xq((size_t)M * K);
    std::vector<uint16_t> asa((size_t)M * ng);
    std::vector<float> xs((size_t)M * ng);
    for (int m = 0; m < M; m++) {
        for (int k = 0; k < K; k++) xq[(size_t)m * K + k] = (int8_t)((int)(lcg(seed) % 207) - 103);
        for (int g = 0; g < ng; g++) {
            asa[(size_t)m * ng + g] = hf(seed, 0.005f, 0.01f);
            int s = 0;
            for (int k = 0; k < 32; k++) s += xq[(size_t)m * K + g * 32 + k];
            xs[(size_t)m * ng + g] = (float)s;
        }
    }
    std::vector<float> res((size_t)M * N);
    for (auto & v : res) v = rndf(seed, -1.f, 1.f);
    float * dout = sycl::malloc_device<float>((size_t)M * N, q);
    int8_t * dxq = sycl::malloc_device<int8_t>(xq.size(), q);
    uint16_t * dasa = sycl::malloc_device<uint16_t>(asa.size(), q);
    float * dxs = sycl::malloc_device<float>(xs.size(), q);
    uint8_t * dv = sycl::malloc_device<uint8_t>(vals.size(), q);
    uint16_t * ds = sycl::malloc_device<uint16_t>(scale.size(), q);
    uint16_t * dof = sycl::malloc_device<uint16_t>(off.size(), q);
    q.memcpy(dxq, xq.data(), xq.size()).wait();
    q.memcpy(dasa, asa.data(), asa.size() * 2).wait();
    q.memcpy(dxs, xs.data(), xs.size() * 4).wait();
    q.memcpy(dv, vals.data(), vals.size()).wait();
    q.memcpy(ds, scale.data(), scale.size() * 2).wait();
    q.memcpy(dof, off.data(), off.size() * 2).wait();
    const char * old = std::getenv("PF_DENSE_U4_I4");
    std::string oldv = old ? old : "";
    const bool had_old = old != nullptr;
    setenv("PF_DENSE_U4_I4", "1", 1);
    const float alpha = 0.75f;
    const bool launched = dense_ocl_u4_gemm_launch(q, dv, ds, dof, dxs, dxq, dasa, M, K, N, dout, N, nullptr, alpha);
    if (had_old) setenv("PF_DENSE_U4_I4", oldv.c_str(), 1);
    else unsetenv("PF_DENSE_U4_I4");
    bool ok = true;
    if (!launched) {
        printf("u4_i4 launch declined\n");
        ok = false;
    } else {
        q.wait();
        std::vector<float> out((size_t)M * N);
        q.memcpy(out.data(), dout, out.size() * 4).wait();
        double mx = 0.0, mref = 0.0;
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++) {
                double ref = 0.0;
                for (int g = 0; g < ng; g++) {
                    long dot = 0;
                    for (int k = 0; k < 32; k++) {
                        const int kk = g * 32 + k;
                        const uint8_t byte = vals[(size_t)n * (K / 2) + (size_t)(kk >> 1)];
                        const int qv = (kk & 1) ? (byte >> 4) : (byte & 15);
                        dot += (long)qv * (long)xq[(size_t)m * K + kk];
                    }
                    const double st = ggml_half_to_float(scale[(size_t)g * N + n]);
                    const double of = ggml_half_to_float(off[(size_t)g * N + n]);
                    const double av = ggml_half_to_float(asa[(size_t)m * ng + g]);
                    ref += av * (st * (double)dot + of * (double)xs[(size_t)m * ng + g]);
                }
                const double r = alpha * ref;
                const double d = std::fabs((double)out[(size_t)m * N + n] - r);
                mx = std::max(mx, d);
                mref = std::max(mref, std::fabs(r));
            }
        if (mx > 5e-3 * std::max(1.0, mref)) {
            printf("u4_i4 max|diff|=%.3g max|ref|=%.3g FAIL\n", mx, mref);
            ok = false;
        }
    }
    printf("test_dense_stores u4_i4: %s\n", ok ? "OK" : "FAIL");
    sycl::free(dout, q); sycl::free(dxq, q); sycl::free(dasa, q); sycl::free(dxs, q);
    sycl::free(dv, q); sycl::free(ds, q); sycl::free(dof, q);
    return ok;
}

static bool test_ocl_two_queues(sycl::queue & q0) {
    if (!dense_ocl_enabled(q0)) {
        printf("two_queues: dense_ocl disabled, SKIP\n");
        return true;
    }
    const int M = 17, K = 64, N = 17, ng = K / 32;
    uint32_t seed = 0x2a2a5afeu;
    std::vector<int8_t> w((size_t)N * K), xq((size_t)M * K);
    std::vector<uint16_t> sc((size_t)ng * N), asa((size_t)M * ng);
    for (auto & v : w) v = (int8_t)((int)(lcg(seed) % 201) - 100);
    for (auto & v : xq) v = (int8_t)((int)(lcg(seed) % 201) - 100);
    for (auto & v : sc) v = hf(seed, 0.002f, 0.006f);
    for (auto & v : asa) v = hf(seed, 0.005f, 0.01f);
    sycl::queue q1(q0.get_context(), q0.get_device(), sycl::property::queue::in_order{});
    int8_t * dw = sycl::malloc_device<int8_t>(w.size(), q0);
    int8_t * dx = sycl::malloc_device<int8_t>(xq.size(), q0);
    uint16_t * ds = sycl::malloc_device<uint16_t>(sc.size(), q0);
    uint16_t * da = sycl::malloc_device<uint16_t>(asa.size(), q0);
    float * dout0 = sycl::malloc_device<float>((size_t)M * N, q0);
    float * dout1 = sycl::malloc_device<float>((size_t)M * N, q0);
    q0.memcpy(dw, w.data(), w.size()).wait();
    q0.memcpy(dx, xq.data(), xq.size()).wait();
    q0.memcpy(ds, sc.data(), sc.size() * 2).wait();
    q0.memcpy(da, asa.data(), asa.size() * 2).wait();
    bool ok0 = true, ok1 = true;
    std::thread t0([&]() {
        bool a = dense_ocl_i8_gemm_launch(q0, dw, ds, dx, da, M, K, N, dout0, N, nullptr, 1.f);
        // second launch on the same (thread, queue) exercises the cached hot path
        if (a) a = dense_ocl_i8_gemm_launch(q0, dw, ds, dx, da, M, K, N, dout0, N, nullptr, 1.f);
        q0.wait();
        ok0 = a;
    });
    std::thread t1([&]() {
        bool a = dense_ocl_i8_gemm_launch(q1, dw, ds, dx, da, M, K, N, dout1, N, nullptr, 1.f);
        if (a) a = dense_ocl_i8_gemm_launch(q1, dw, ds, dx, da, M, K, N, dout1, N, nullptr, 1.f);
        q1.wait();
        ok1 = a;
    });
    t0.join();
    t1.join();
    bool ok = ok0 && ok1;
    if (ok) {
        std::vector<float> o0((size_t)M * N), o1((size_t)M * N);
        q0.memcpy(o0.data(), dout0, o0.size() * 4).wait();
        q0.memcpy(o1.data(), dout1, o1.size() * 4).wait();
        for (size_t i = 0; i < o0.size(); i++) {
            if (o0[i] != o1[i]) {
                printf("two_queues mismatch at %zu: %g vs %g\n", i, o0[i], o1[i]);
                ok = false;
                break;
            }
        }
    }
    printf("test_dense_stores two_queues: %s\n", ok ? "OK" : "FAIL");
    sycl::free(dw, q0); sycl::free(dx, q0); sycl::free(ds, q0); sycl::free(da, q0);
    sycl::free(dout0, q0); sycl::free(dout1, q0);
    return ok;
}

static bool test_weight_kind(dnnl_gemm & D, sycl::queue & q) {
    bool ok = true;
    const void * unknown = (const void *)(uintptr_t)0xdeadbeefull;
    if (D.weight_kind(unknown) != dnnl_gemm::weight_store_kind::none || D.has_weight_native(unknown)) {
        printf("weight_kind(unknown) not none\n");
        ok = false;
    }
    // A device-resident grouped-int8 store is explicitly classified as the
    // converted int8 store, not native width.
    const int K = 64, N = 17, ng = K / 32;
    int8_t * dv = sycl::malloc_device<int8_t>((size_t)N * K, q);
    uint16_t * ds = sycl::malloc_device<uint16_t>((size_t)ng * N, q);
    uint16_t * dof = sycl::malloc_device<uint16_t>((size_t)ng * N, q);
    q.memset(dv, 0, (size_t)N * K);
    q.memset(ds, 0, (size_t)ng * N * 2);
    q.memset(dof, 0, (size_t)ng * N * 2);
    const void * ik = (const void *)(uintptr_t)0xfeed0001ull;
    if (!D.add_weight_i8_dev(ik, dv, ds, dof, K, N)) {
        printf("add_weight_i8_dev failed in weight_kind test\n");
        ok = false;
    } else if (D.weight_kind(ik) != dnnl_gemm::weight_store_kind::int8_converted || D.has_weight_native(ik)) {
        printf("int8 dev store not classified as int8_converted\n");
        ok = false;
    }
    sycl::free(dv, q); sycl::free(ds, q); sycl::free(dof, q);
    printf("test_dense_stores weight_kind: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

int main() {
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    const auto & dp = si::dev::for_queue(q);
    printf("dense_native profile=%d\n", dp.wt.dense_native);
    if (dp.wt.dense_native == 0) {
        printf("SKIP: this test targets the A770 dense-native default\n");
        return 0;
    }
    dnnl_gemm D(q, 512, 1024);
    const type_case cases[] = {
        {8, 64, 17, 2e-4, "Q8_0"},
        {30, 64, 17, 4e-4, "BF16"},
        {14, 256, 17, 5e-3, "Q6_K"},
        {6, 64, 17, 5e-3, "Q5_0"},
        {7, 64, 33, 5e-3, "Q5_1"},
        {2, 64, 17, 5e-3, "Q4_0"},
        {3, 64, 17, 5e-3, "Q4_1"},
        {12, 256, 17, 5e-3, "Q4_K"},
        {13, 256, 17, 5e-3, "Q5_K"},
        {11, 256, 17, 5e-3, "Q3_K"},
        {23, 256, 17, 5e-3, "IQ4_XS"},
        {20, 64, 17, 5e-3, "IQ4_NL"},
        {21, 256, 17, 5e-3, "IQ3_S"},
        {42, 64, 17, 4e-4, "Q2_0"},
        {0, 64, 17, 4e-4, "F32"},
        {1, 64, 17, 4e-4, "F16"},
    };
    bool ok = true;
    for (const auto & tc : cases) ok = run_type(D, q, tc) && ok;
    ok = test_ocl_corr(q) && ok;
    ok = test_ocl_u4_i4(q) && ok;
    ok = test_weight_kind(D, q) && ok;
    ok = test_ocl_two_queues(q) && ok;
    // BF16 values outside the f16 range must still register (native raw BF16).
    {
        const int K = 16, N = 4;
        std::vector<uint16_t> vals((size_t)N * K);
        uint32_t seed = 0xabcdef01u;
        for (size_t i = 0; i < vals.size(); i++) {
            const float f = (i & 1) ? 1.5e30f : rndf(seed, -1.f, 1.f);
            vals[i] = f2bf16(f);
        }
        const bool a = D.add_weight(vals.data(), vals.data(), 30, K, N);
        if (!a || !D.has_weight(vals.data())) {
            printf("BF16 large-exponent add failed\n");
            ok = false;
        } else {
            printf("BF16 large-exponent native store: OK\n");
        }
    }
    return ok ? 0 : 1;
}
