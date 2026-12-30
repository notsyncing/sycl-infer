// Model-free GPU unit tests for the native dense GEMM kernels:
//   * dense_s8_gemm_launch (Q8_0 / grouped int8 values + f16 per-32 scale)
//   * dense_bf16_gemm_launch (raw BF16 weights, f32 accumulation)
// Fixed seed, tail M/N/K shapes, residual/alpha, and inactive tail rows.
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "kernels.h"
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
static float f2h2f(float v) {
    const uint16_t h = ggml_float_to_half(v);
    return ggml_half_to_float(h);
}
static uint16_t f2bf16(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    const uint32_t rounded = bits + 0x7FFFu + ((bits >> 16) & 1u);
    return (uint16_t)(rounded >> 16);
}
static float bf162f(uint16_t b) {
    return ggml_bf16_to_float(b);
}

static bool test_s8(sycl::queue & q) {
    const int Ms[] = {1, 7, 16, 17, 33};
    const int Ks[] = {32, 64, 96, 160};
    const int Ns[] = {7, 16, 17, 33, 64};
    uint32_t seed = 0x1234abcd;
    bool ok = true;
    for (int M : Ms) {
        for (int K : Ks) {
            for (int N : Ns) {
                for (int with_off = 0; with_off < 2; with_off++) {
                    const int ng = K / 32;
                    std::vector<int8_t> w((size_t)N * K);
                    std::vector<uint16_t> scale((size_t)ng * N);
                    std::vector<uint16_t> off((size_t)ng * N, 0);
                    std::vector<int8_t> xq((size_t)M * K);
                    std::vector<uint16_t> asa((size_t)M * ng);
                    std::vector<float> xs((size_t)M * ng, 0.f);
                    for (size_t i = 0; i < w.size(); i++) w[i] = (int8_t)((int)(lcg(seed) % 255) - 127);
                    for (int g = 0; g < ng; g++) {
                        for (int n = 0; n < N; n++) {
                            const float sc = f2h2f(0.002f + rndf(seed, 0.f, 0.004f));
                            scale[(size_t)g * N + n] = ggml_float_to_half(sc);
                            if (with_off) {
                                off[(size_t)g * N + n] = ggml_float_to_half(rndf(seed, -0.01f, 0.01f));
                            }
                        }
                    }
                    for (int m = 0; m < M; m++) {
                        for (int k = 0; k < K; k++) {
                            xq[(size_t)m * K + k] = (int8_t)((int)(lcg(seed) % 207) - 103);
                        }
                        for (int g = 0; g < ng; g++) {
                            asa[(size_t)m * ng + g] = ggml_float_to_half(0.005f + rndf(seed, 0.f, 0.005f));
                            int s = 0;
                            for (int k = 0; k < 32; k++) s += xq[(size_t)m * K + g * 32 + k];
                            xs[(size_t)m * ng + g] = (float)s;
                        }
                    }
                    std::vector<float> res((size_t)M * N);
                    for (size_t i = 0; i < res.size(); i++) res[i] = rndf(seed, -1.f, 1.f);
                    std::vector<double> ref((size_t)M * N, 0.0);
                    for (int m = 0; m < M; m++) {
                        for (int n = 0; n < N; n++) {
                            double acc = 0.0;
                            for (int g = 0; g < ng; g++) {
                                long dot = 0;
                                for (int k = 0; k < 32; k++) {
                                    dot += (long)w[(size_t)n * K + g * 32 + k] * (long)xq[(size_t)m * K + g * 32 + k];
                                }
                                const double st = f2h2f(ggml_half_to_float(scale[(size_t)g * N + n]));
                                const double of = with_off ? f2h2f(ggml_half_to_float(off[(size_t)g * N + n])) : 0.0;
                                const double av = f2h2f(ggml_half_to_float(asa[(size_t)m * ng + g]));
                                acc += av * (st * (double)dot + of * (double)xs[(size_t)m * ng + g]);
                            }
                            ref[(size_t)m * N + n] = acc;
                        }
                    }
                    const float alpha = 0.75f;
                    int8_t * dw = sycl::malloc_device<int8_t>(w.size(), q);
                    uint16_t * ds = sycl::malloc_device<uint16_t>(scale.size(), q);
                    uint16_t * dof = sycl::malloc_device<uint16_t>(off.size(), q);
                    int8_t * dxq = sycl::malloc_device<int8_t>(xq.size(), q);
                    uint16_t * dasa = sycl::malloc_device<uint16_t>(asa.size(), q);
                    float * dxs = sycl::malloc_device<float>(xs.size(), q);
                    float * dres = sycl::malloc_device<float>(res.size(), q);
                    float * dout = sycl::malloc_device<float>((size_t)M * N, q);
                    q.memcpy(dw, w.data(), w.size()).wait();
                    q.memcpy(ds, scale.data(), scale.size() * 2).wait();
                    q.memcpy(dof, off.data(), off.size() * 2).wait();
                    q.memcpy(dxq, xq.data(), xq.size()).wait();
                    q.memcpy(dasa, asa.data(), asa.size() * 2).wait();
                    q.memcpy(dxs, xs.data(), xs.size() * 4).wait();
                    q.memcpy(dres, res.data(), res.size() * 4).wait();
                    const bool launched = dense_s8_gemm_launch(q, dw, ds, with_off ? dof : nullptr,
                                                               with_off ? dxs : nullptr, dxq, dasa, M, K, N, dout, N,
                                                               dres, alpha);
                    if (!launched) {
                        printf("s8 M=%d K=%d N=%d off=%d launch declined\n", M, K, N, with_off);
                        ok = false;
                    } else {
                        q.wait();
                        std::vector<float> out((size_t)M * N);
                        q.memcpy(out.data(), dout, out.size() * 4).wait();
                        double mx = 0.0, mref = 0.0;
                        for (size_t i = 0; i < out.size(); i++) {
                            const double r = alpha * ref[i] + res[i];
                            const double d = std::fabs((double)out[i] - r);
                            mx = std::max(mx, d);
                            mref = std::max(mref, std::fabs(r));
                        }
                        const bool pass = mx <= 2e-3 * std::max(1.0, mref);
                        if (!pass) {
                            printf("s8 M=%d K=%d N=%d off=%d max|diff|=%.3g max|ref|=%.3g FAIL\n", M, K, N,
                                   with_off, mx, mref);
                            ok = false;
                        }
                    }
                    sycl::free(dw, q);
                    sycl::free(ds, q);
                    sycl::free(dof, q);
                    sycl::free(dxq, q);
                    sycl::free(dasa, q);
                    sycl::free(dxs, q);
                    sycl::free(dres, q);
                    sycl::free(dout, q);
                }
            }
        }
    }
    printf("test_dense_native s8: %s\n", ok ? "OK" : "FAIL");
    return ok;
}


static bool test_u4(sycl::queue & q) {
    const int Ms[] = {1, 7, 16, 17, 33};
    const int Ks[] = {32, 64, 96, 128};
    const int Ns[] = {7, 16, 17, 33, 64};
    uint32_t seed = 0x55aa1234;
    bool ok = true;
    for (int M : Ms) {
        for (int K : Ks) {
            for (int N : Ns) {
                const int ng = K / 32;
                std::vector<uint8_t> vals((size_t)N * (K / 2));
                std::vector<uint16_t> scale((size_t)ng * N), off((size_t)ng * N);
                for (size_t i = 0; i < vals.size(); i++) vals[i] = (uint8_t)(lcg(seed) & 0xff);
                for (int g = 0; g < ng; g++)
                    for (int n = 0; n < N; n++) {
                        scale[(size_t)g * N + n] = ggml_float_to_half(0.002f + rndf(seed, 0.f, 0.004f));
                        off[(size_t)g * N + n] = ggml_float_to_half(rndf(seed, -0.01f, 0.01f));
                    }
                std::vector<int8_t> xq((size_t)M * K);
                std::vector<uint16_t> asa((size_t)M * ng);
                std::vector<float> xs((size_t)M * ng);
                for (int m = 0; m < M; m++) {
                    for (int k = 0; k < K; k++) xq[(size_t)m * K + k] = (int8_t)((int)(lcg(seed) % 207) - 103);
                    for (int g = 0; g < ng; g++) {
                        asa[(size_t)m * ng + g] = ggml_float_to_half(0.005f + rndf(seed, 0.f, 0.005f));
                        int sacc = 0;
                        for (int k = 0; k < 32; k++) sacc += xq[(size_t)m * K + g * 32 + k];
                        xs[(size_t)m * ng + g] = (float)sacc;
                    }
                }
                std::vector<double> ref((size_t)M * N, 0.0);
                for (int m = 0; m < M; m++)
                    for (int n = 0; n < N; n++) {
                        double acc = 0.0;
                        for (int g = 0; g < ng; g++) {
                            long dot = 0;
                            for (int k = 0; k < 32; k++) {
                                const int idx = g * 32 + k;
                                const uint8_t byte = vals[(size_t)n * (K / 2) + (idx >> 1)];
                                const int qv = (idx & 1) ? (byte >> 4) : (byte & 15);
                                dot += (long)qv * (long)xq[(size_t)m * K + idx];
                            }
                            const double st = f2h2f(ggml_half_to_float(scale[(size_t)g * N + n]));
                            const double of = f2h2f(ggml_half_to_float(off[(size_t)g * N + n]));
                            const double av = f2h2f(ggml_half_to_float(asa[(size_t)m * ng + g]));
                            acc += av * (st * (double)dot + of * (double)xs[(size_t)m * ng + g]);
                        }
                        ref[(size_t)m * N + n] = acc;
                    }
                uint8_t * dv = sycl::malloc_device<uint8_t>(vals.size(), q);
                uint16_t * ds = sycl::malloc_device<uint16_t>(scale.size(), q);
                uint16_t * dof = sycl::malloc_device<uint16_t>(off.size(), q);
                int8_t * dxq = sycl::malloc_device<int8_t>(xq.size(), q);
                uint16_t * dasa = sycl::malloc_device<uint16_t>(asa.size(), q);
                float * dxs = sycl::malloc_device<float>(xs.size(), q);
                float * dout = sycl::malloc_device<float>((size_t)M * N, q);
                q.memcpy(dv, vals.data(), vals.size()).wait();
                q.memcpy(ds, scale.data(), scale.size() * 2).wait();
                q.memcpy(dof, off.data(), off.size() * 2).wait();
                q.memcpy(dxq, xq.data(), xq.size()).wait();
                q.memcpy(dasa, asa.data(), asa.size() * 2).wait();
                q.memcpy(dxs, xs.data(), xs.size() * 4).wait();
                const bool launched = dense_u4_gemm_launch(q, dv, ds, dof, dxs, dxq, dasa, M, K, N, dout, N, nullptr, 1.f);
                if (!launched) {
                    printf("u4 M=%d K=%d N=%d launch declined\n", M, K, N);
                    ok = false;
                } else {
                    q.wait();
                    std::vector<float> out((size_t)M * N);
                    q.memcpy(out.data(), dout, out.size() * 4).wait();
                    double mx = 0.0, mref = 0.0;
                    for (size_t i = 0; i < out.size(); i++) {
                        const double d = std::fabs((double)out[i] - ref[i]);
                        mx = std::max(mx, d);
                        mref = std::max(mref, std::fabs(ref[i]));
                    }
                    if (mx > 2e-3 * std::max(1.0, mref)) {
                        printf("u4 M=%d K=%d N=%d max|diff|=%.3g max|ref|=%.3g FAIL\n", M, K, N, mx, mref);
                        ok = false;
                    }
                }
                sycl::free(dv, q); sycl::free(ds, q); sycl::free(dof, q); sycl::free(dxq, q);
                sycl::free(dasa, q); sycl::free(dxs, q); sycl::free(dout, q);
            }
        }
    }
    printf("test_dense_native u4: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_k5(sycl::queue & q) {
    const int Ms[] = {1, 7, 16, 17, 33};
    const int Ks[] = {32, 64, 96, 128};
    const int Ns[] = {7, 16, 17, 33, 64};
    uint32_t seed = 0x7711abcd;
    bool ok = true;
    for (int M : Ms) {
        for (int K : Ks) {
            for (int N : Ns) {
                const int ng = K / 32;
                std::vector<uint8_t> vals((size_t)N * (K / 2));
                std::vector<uint8_t> hi((size_t)N * (K / 8));
                std::vector<uint16_t> scale((size_t)ng * N), off((size_t)ng * N);
                for (size_t i = 0; i < vals.size(); i++) vals[i] = (uint8_t)(lcg(seed) & 0xff);
                for (size_t i = 0; i < hi.size(); i++) hi[i] = (uint8_t)(lcg(seed) & 0xff);
                for (int g = 0; g < ng; g++)
                    for (int n = 0; n < N; n++) {
                        scale[(size_t)g * N + n] = ggml_float_to_half(0.002f + rndf(seed, 0.f, 0.004f));
                        off[(size_t)g * N + n] = ggml_float_to_half(rndf(seed, -0.02f, 0.02f));
                    }
                std::vector<int8_t> xq((size_t)M * K);
                std::vector<uint16_t> asa((size_t)M * ng);
                std::vector<float> xs((size_t)M * ng);
                for (int m = 0; m < M; m++) {
                    for (int k = 0; k < K; k++) xq[(size_t)m * K + k] = (int8_t)((int)(lcg(seed) % 207) - 103);
                    for (int g = 0; g < ng; g++) {
                        asa[(size_t)m * ng + g] = ggml_float_to_half(0.005f + rndf(seed, 0.f, 0.005f));
                        int sacc = 0;
                        for (int k = 0; k < 32; k++) sacc += xq[(size_t)m * K + g * 32 + k];
                        xs[(size_t)m * ng + g] = (float)sacc;
                    }
                }
                std::vector<double> ref((size_t)M * N, 0.0);
                for (int m = 0; m < M; m++)
                    for (int n = 0; n < N; n++) {
                        double acc = 0.0;
                        for (int g = 0; g < ng; g++) {
                            long dot = 0;
                            for (int k = 0; k < 32; k++) {
                                const int idx = g * 32 + k;
                                const uint8_t byte = vals[(size_t)n * (K / 2) + (idx >> 1)];
                                const int lo = (idx & 1) ? (byte >> 4) : (byte & 15);
                                const uint32_t hw = *reinterpret_cast<const uint32_t *>(hi.data() + (size_t)n * (K / 8) + (size_t)g * 4);
                                const int even = (k & 1) == 0;
                                const int i = k >> 1;
                                const int bit = even ? ((hw >> i) & 1) : ((hw >> (16 + i)) & 1);
                                dot += (long)(lo | (bit << 4)) * (long)xq[(size_t)m * K + idx];
                            }
                            const double st = f2h2f(ggml_half_to_float(scale[(size_t)g * N + n]));
                            const double of = f2h2f(ggml_half_to_float(off[(size_t)g * N + n]));
                            const double av = f2h2f(ggml_half_to_float(asa[(size_t)m * ng + g]));
                            acc += av * (st * (double)dot + of * (double)xs[(size_t)m * ng + g]);
                        }
                        ref[(size_t)m * N + n] = acc;
                    }
                uint8_t * dv = sycl::malloc_device<uint8_t>(vals.size(), q);
                uint8_t * dh = sycl::malloc_device<uint8_t>(hi.size(), q);
                uint16_t * ds = sycl::malloc_device<uint16_t>(scale.size(), q);
                uint16_t * dof = sycl::malloc_device<uint16_t>(off.size(), q);
                int8_t * dxq = sycl::malloc_device<int8_t>(xq.size(), q);
                uint16_t * dasa = sycl::malloc_device<uint16_t>(asa.size(), q);
                float * dxs = sycl::malloc_device<float>(xs.size(), q);
                float * dout = sycl::malloc_device<float>((size_t)M * N, q);
                q.memcpy(dv, vals.data(), vals.size()).wait();
                q.memcpy(dh, hi.data(), hi.size()).wait();
                q.memcpy(ds, scale.data(), scale.size() * 2).wait();
                q.memcpy(dof, off.data(), off.size() * 2).wait();
                q.memcpy(dxq, xq.data(), xq.size()).wait();
                q.memcpy(dasa, asa.data(), asa.size() * 2).wait();
                q.memcpy(dxs, xs.data(), xs.size() * 4).wait();
                const bool launched = dense_k5_gemm_launch(q, dv, dh, ds, dof, dxs, dxq, dasa, M, K, N, dout, N, nullptr, 1.f);
                if (!launched) {
                    printf("k5 M=%d K=%d N=%d launch declined\n", M, K, N);
                    ok = false;
                } else {
                    q.wait();
                    std::vector<float> out((size_t)M * N);
                    q.memcpy(out.data(), dout, out.size() * 4).wait();
                    double mx = 0.0, mref = 0.0;
                    for (size_t i = 0; i < out.size(); i++) {
                        const double d = std::fabs((double)out[i] - ref[i]);
                        mx = std::max(mx, d);
                        mref = std::max(mref, std::fabs(ref[i]));
                    }
                    if (mx > 2e-3 * std::max(1.0, mref)) {
                        printf("k5 M=%d K=%d N=%d max|diff|=%.3g max|ref|=%.3g FAIL\n", M, K, N, mx, mref);
                        ok = false;
                    }
                }
                sycl::free(dv, q); sycl::free(dh, q); sycl::free(ds, q); sycl::free(dof, q); sycl::free(dxq, q);
                sycl::free(dasa, q); sycl::free(dxs, q); sycl::free(dout, q);
            }
        }
    }
    printf("test_dense_native k5: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_cb4(sycl::queue & q) {
    const int Ms[] = {1, 7, 16, 17, 33};
    const int Ks[] = {32, 64, 96, 128};
    const int Ns[] = {7, 16, 17, 33, 64};
    uint32_t seed = 0x1234fedc;
    bool ok = true;
    for (int M : Ms) {
        for (int K : Ks) {
            for (int N : Ns) {
                const int ng = K / 32;
                std::vector<uint8_t> idx((size_t)N * (K / 2));
                std::vector<uint16_t> scale((size_t)ng * N);
                for (size_t i = 0; i < idx.size(); i++) idx[i] = (uint8_t)(lcg(seed) & 0xff);
                for (int g = 0; g < ng; g++)
                    for (int n = 0; n < N; n++)
                        scale[(size_t)g * N + n] = ggml_float_to_half(0.002f + rndf(seed, 0.f, 0.004f));
                std::vector<int8_t> xq((size_t)M * K);
                std::vector<uint16_t> asa((size_t)M * ng);
                for (int m = 0; m < M; m++) {
                    for (int k = 0; k < K; k++) xq[(size_t)m * K + k] = (int8_t)((int)(lcg(seed) % 207) - 103);
                    for (int g = 0; g < ng; g++)
                        asa[(size_t)m * ng + g] = ggml_float_to_half(0.005f + rndf(seed, 0.f, 0.005f));
                }
                std::vector<double> ref((size_t)M * N, 0.0);
                for (int m = 0; m < M; m++)
                    for (int n = 0; n < N; n++) {
                        double acc = 0.0;
                        for (int g = 0; g < ng; g++) {
                            long dot = 0;
                            for (int k = 0; k < 32; k++) {
                                const int kk = g * 32 + k;
                                const uint8_t byte = idx[(size_t)n * (K / 2) + (kk >> 1)];
                                const int qv = (kk & 1) ? (byte >> 4) : (byte & 15);
                                dot += (long)kvalues_iq4nl[qv] * (long)xq[(size_t)m * K + kk];
                            }
                            const double st = f2h2f(ggml_half_to_float(scale[(size_t)g * N + n]));
                            const double av = f2h2f(ggml_half_to_float(asa[(size_t)m * ng + g]));
                            acc += av * st * (double)dot;
                        }
                        ref[(size_t)m * N + n] = acc;
                    }
                uint8_t * di = sycl::malloc_device<uint8_t>(idx.size(), q);
                uint16_t * ds = sycl::malloc_device<uint16_t>(scale.size(), q);
                int8_t * dxq = sycl::malloc_device<int8_t>(xq.size(), q);
                uint16_t * dasa = sycl::malloc_device<uint16_t>(asa.size(), q);
                float * dout = sycl::malloc_device<float>((size_t)M * N, q);
                q.memcpy(di, idx.data(), idx.size()).wait();
                q.memcpy(ds, scale.data(), scale.size() * 2).wait();
                q.memcpy(dxq, xq.data(), xq.size()).wait();
                q.memcpy(dasa, asa.data(), asa.size() * 2).wait();
                const bool launched = dense_cb4_gemm_launch(q, di, ds, dxq, dasa, M, K, N, dout, N, nullptr, 1.f);
                if (!launched) {
                    printf("cb4 M=%d K=%d N=%d launch declined\n", M, K, N);
                    ok = false;
                } else {
                    q.wait();
                    std::vector<float> out((size_t)M * N);
                    q.memcpy(out.data(), dout, out.size() * 4).wait();
                    double mx = 0.0, mref = 0.0;
                    for (size_t i = 0; i < out.size(); i++) {
                        const double d = std::fabs((double)out[i] - ref[i]);
                        mx = std::max(mx, d);
                        mref = std::max(mref, std::fabs(ref[i]));
                    }
                    if (mx > 2e-3 * std::max(1.0, mref)) {
                        printf("cb4 M=%d K=%d N=%d max|diff|=%.3g max|ref|=%.3g FAIL\n", M, K, N, mx, mref);
                        ok = false;
                    }
                }
                sycl::free(di, q); sycl::free(ds, q); sycl::free(dxq, q); sycl::free(dasa, q); sycl::free(dout, q);
            }
        }
    }
    printf("test_dense_native cb4: %s\n", ok ? "OK" : "FAIL");
    return ok;
}


static bool test_q6(sycl::queue & q) {
    const int Ms[] = {1, 7, 16, 17};
    const int Ks[] = {256, 512};
    const int Ns[] = {7, 16, 17, 33};
    uint32_t seed = 0x6a6a55aa;
    bool ok = true;
    for (int M : Ms) {
        for (int K : Ks) {
            for (int N : Ns) {
                const int ng = K / 32;
                std::vector<uint8_t> lo4((size_t)N * (K / 2), 0), hi2((size_t)N * (K / 4), 0);
                std::vector<int8_t> sc((size_t)N * (K / 16));
                std::vector<uint16_t> d((size_t)N * (K / 256));
                std::vector<std::vector<int>> qs((size_t)N, std::vector<int>(K));
                for (int n = 0; n < N; n++) {
                    for (int k = 0; k < K; k++) {
                        const int qu = (int)(lcg(seed) & 63);
                        qs[n][k] = qu;
                        lo4[(size_t)n * (K / 2) + (k >> 1)] |= (uint8_t)((qu & 15) << ((k & 1) * 4));
                        hi2[(size_t)n * (K / 4) + (k >> 2)] |= (uint8_t)((qu >> 4) << (2 * (k & 3)));
                    }
                    for (int gg = 0; gg < K / 16; gg++) sc[(size_t)n * (K / 16) + gg] = (int8_t)((int)(lcg(seed) % 17) - 8);
                    for (int b = 0; b < K / 256; b++) d[(size_t)n * (K / 256) + b] = ggml_float_to_half(0.002f + rndf(seed, 0.f, 0.004f));
                }
                std::vector<int8_t> xq((size_t)M * K);
                std::vector<uint16_t> asa((size_t)M * ng);
                for (int m = 0; m < M; m++) {
                    for (int k = 0; k < K; k++) xq[(size_t)m * K + k] = (int8_t)((int)(lcg(seed) % 207) - 103);
                    for (int g = 0; g < ng; g++) asa[(size_t)m * ng + g] = ggml_float_to_half(0.005f + rndf(seed, 0.f, 0.005f));
                }
                std::vector<double> ref((size_t)M * N, 0.0);
                for (int m = 0; m < M; m++)
                    for (int n = 0; n < N; n++) {
                        double acc = 0.0;
                        for (int g = 0; g < ng; g++) {
                            const double av = f2h2f(ggml_half_to_float(asa[(size_t)m * ng + g]));
                            for (int half = 0; half < 2; half++) {
                                const int g16 = 2 * g + half;
                                const double df = f2h2f(ggml_half_to_float(d[(size_t)n * (K / 256) + g / 8]));
                                const double sv = (double)sc[(size_t)n * (K / 16) + g16];
                                long dot = 0;
                                for (int k = half * 16; k < half * 16 + 16; k++)
                                    dot += (long)(qs[n][g * 32 + k] - 32) * (long)xq[(size_t)m * K + g * 32 + k];
                                acc += av * df * sv * (double)dot;
                            }
                        }
                        ref[(size_t)m * N + n] = acc;
                    }
                uint8_t * dlo = sycl::malloc_device<uint8_t>(lo4.size(), q);
                uint8_t * dhi = sycl::malloc_device<uint8_t>(hi2.size(), q);
                int8_t * dsc = sycl::malloc_device<int8_t>(sc.size(), q);
                uint16_t * dd = sycl::malloc_device<uint16_t>(d.size(), q);
                int8_t * dxq = sycl::malloc_device<int8_t>(xq.size(), q);
                uint16_t * dasa = sycl::malloc_device<uint16_t>(asa.size(), q);
                float * dout = sycl::malloc_device<float>((size_t)M * N, q);
                q.memcpy(dlo, lo4.data(), lo4.size()).wait();
                q.memcpy(dhi, hi2.data(), hi2.size()).wait();
                q.memcpy(dsc, sc.data(), sc.size()).wait();
                q.memcpy(dd, d.data(), d.size() * 2).wait();
                q.memcpy(dxq, xq.data(), xq.size()).wait();
                q.memcpy(dasa, asa.data(), asa.size() * 2).wait();
                const bool launched = dense_q6_gemm_launch(q, dlo, dhi, dsc, dd, dxq, dasa, M, K, N, dout, N, nullptr, 1.f);
                if (!launched) { printf("q6 M=%d K=%d N=%d launch declined\n", M, K, N); ok = false; }
                else {
                    q.wait();
                    std::vector<float> out((size_t)M * N);
                    q.memcpy(out.data(), dout, out.size() * 4).wait();
                    double mx = 0.0, mref = 0.0;
                    for (size_t i = 0; i < out.size(); i++) { mx = std::max(mx, std::fabs((double)out[i] - ref[i])); mref = std::max(mref, std::fabs(ref[i])); }
                    if (mx > 2e-3 * std::max(1.0, mref)) { printf("q6 M=%d K=%d N=%d max|diff|=%.3g max|ref|=%.3g FAIL\n", M, K, N, mx, mref); ok = false; }
                }
                sycl::free(dlo, q); sycl::free(dhi, q); sycl::free(dsc, q); sycl::free(dd, q);
                sycl::free(dxq, q); sycl::free(dasa, q); sycl::free(dout, q);
            }
        }
    }
    // M=1 decode GEMV kernel (same planes, direct call)
    {
        const int M = 1, K = 256, N = 17;
        std::vector<uint8_t> lo4((size_t)N * (K / 2), 0), hi2((size_t)N * (K / 4), 0);
        std::vector<int8_t> sc((size_t)N * (K / 16));
        std::vector<uint16_t> d((size_t)N * (K / 256));
        std::vector<std::vector<int>> qs((size_t)N, std::vector<int>(K));
        for (int n = 0; n < N; n++) {
            for (int k = 0; k < K; k++) {
                const int qu = (int)(lcg(seed) & 63);
                qs[n][k] = qu;
                lo4[(size_t)n * (K / 2) + (k >> 1)] |= (uint8_t)((qu & 15) << ((k & 1) * 4));
                hi2[(size_t)n * (K / 4) + (k >> 2)] |= (uint8_t)((qu >> 4) << (2 * (k & 3)));
            }
            for (int gg = 0; gg < K / 16; gg++) sc[(size_t)n * (K / 16) + gg] = (int8_t)((int)(lcg(seed) % 17) - 8);
            d[(size_t)n] = ggml_float_to_half(0.002f + rndf(seed, 0.f, 0.004f));
        }
        std::vector<int8_t> xq((size_t)K);
        std::vector<uint16_t> asa((size_t)K / 32);
        for (int k = 0; k < K; k++) xq[k] = (int8_t)((int)(lcg(seed) % 207) - 103);
        for (int g = 0; g < K / 32; g++) asa[g] = ggml_float_to_half(0.005f + rndf(seed, 0.f, 0.005f));
        std::vector<double> ref((size_t)N, 0.0);
        for (int n = 0; n < N; n++)
            for (int g = 0; g < K / 32; g++) {
                const double av = f2h2f(ggml_half_to_float(asa[g]));
                for (int half = 0; half < 2; half++) {
                    const double sv = (double)sc[(size_t)n * (K / 16) + 2 * g + half];
                    long dot = 0;
                    for (int k = half * 16; k < half * 16 + 16; k++)
                        dot += (long)(qs[n][g * 32 + k] - 32) * (long)xq[g * 32 + k];
                    ref[n] += av * f2h2f(ggml_half_to_float(d[n])) * sv * (double)dot;
                }
            }
        uint8_t * dlo = sycl::malloc_device<uint8_t>(lo4.size(), q);
        uint8_t * dhi = sycl::malloc_device<uint8_t>(hi2.size(), q);
        int8_t * dsc = sycl::malloc_device<int8_t>(sc.size(), q);
        uint16_t * dd = sycl::malloc_device<uint16_t>(d.size(), q);
        int8_t * dxq = sycl::malloc_device<int8_t>(xq.size(), q);
        uint16_t * dasa = sycl::malloc_device<uint16_t>(asa.size(), q);
        float * dout = sycl::malloc_device<float>((size_t)N, q);
        q.memcpy(dlo, lo4.data(), lo4.size()).wait();
        q.memcpy(dhi, hi2.data(), hi2.size()).wait();
        q.memcpy(dsc, sc.data(), sc.size()).wait();
        q.memcpy(dd, d.data(), d.size() * 2).wait();
        q.memcpy(dxq, xq.data(), xq.size()).wait();
        q.memcpy(dasa, asa.data(), asa.size() * 2).wait();
        if (!dense_q6_gemv_launch(q, dlo, dhi, dsc, dd, dxq, dasa, dout, N, nullptr, 1.f, K, N)) {
            printf("q6 gemv launch declined\n");
            ok = false;
        } else {
            q.wait();
            std::vector<float> out((size_t)N);
            q.memcpy(out.data(), dout, out.size() * 4).wait();
            double mx = 0.0, mref = 0.0;
            for (int n = 0; n < N; n++) {
                mx = std::max(mx, std::fabs((double)out[n] - ref[n]));
                mref = std::max(mref, std::fabs(ref[n]));
            }
            if (mx > 2e-3 * std::max(1.0, mref)) {
                printf("q6 gemv max|diff|=%.3g max|ref|=%.3g FAIL\n", mx, mref);
                ok = false;
            }
        }
        sycl::free(dlo, q); sycl::free(dhi, q); sycl::free(dsc, q); sycl::free(dd, q);
        sycl::free(dxq, q); sycl::free(dasa, q); sycl::free(dout, q);
    }
    printf("test_dense_native q6: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_q3(sycl::queue & q) {
    const int Ms[] = {1, 7, 16, 17};
    const int Ks[] = {256, 512};
    const int Ns[] = {7, 16, 17, 33};
    uint32_t seed = 0x3a3a1122;
    bool ok = true;
    for (int M : Ms) {
        for (int K : Ks) {
            for (int N : Ns) {
                const int ng = K / 32;
                std::vector<uint8_t> vals((size_t)N * (K / 4), 0), hi((size_t)N * (K / 8), 0);
                std::vector<uint16_t> scale((size_t)N * (K / 16));
                std::vector<std::vector<int>> qs((size_t)N, std::vector<int>(K));
                for (int n = 0; n < N; n++) {
                    for (int k = 0; k < K; k++) {
                        const int qu = (int)(lcg(seed) & 7);
                        qs[n][k] = qu;
                        vals[(size_t)n * (K / 4) + (k >> 2)] |= (uint8_t)((qu & 3) << (2 * (k & 3)));
                        const int g = k / 32;
                        const int l = k % 32;
                        const int p = (l >> 1);
                        const size_t hb = (size_t)n * (K / 8) + (size_t)g * 4 + ((l & 1) ? 2 : 0) + (p >> 3);
                        if ((qu >> 2) & 1) hi[hb] |= (uint8_t)(1u << (p & 7));
                    }
                    for (int gg = 0; gg < K / 16; gg++) scale[(size_t)gg * N + n] = ggml_float_to_half(0.002f + rndf(seed, 0.f, 0.004f));
                }
                std::vector<int8_t> xq((size_t)M * K);
                std::vector<uint16_t> asa((size_t)M * ng);
                for (int m = 0; m < M; m++) {
                    for (int k = 0; k < K; k++) xq[(size_t)m * K + k] = (int8_t)((int)(lcg(seed) % 207) - 103);
                    for (int g = 0; g < ng; g++) asa[(size_t)m * ng + g] = ggml_float_to_half(0.005f + rndf(seed, 0.f, 0.005f));
                }
                std::vector<double> ref((size_t)M * N, 0.0);
                for (int m = 0; m < M; m++)
                    for (int n = 0; n < N; n++) {
                        double acc = 0.0;
                        for (int g = 0; g < ng; g++) {
                            const double av = f2h2f(ggml_half_to_float(asa[(size_t)m * ng + g]));
                            for (int half = 0; half < 2; half++) {
                                const double dl = f2h2f(ggml_half_to_float(scale[(size_t)(2 * g + half) * N + n]));
                                long dot = 0;
                                for (int k = half * 16; k < half * 16 + 16; k++)
                                    dot += (long)(qs[n][g * 32 + k] - 4) * (long)xq[(size_t)m * K + g * 32 + k];
                                acc += av * dl * (double)dot;
                            }
                        }
                        ref[(size_t)m * N + n] = acc;
                    }
                uint8_t * dv = sycl::malloc_device<uint8_t>(vals.size(), q);
                uint8_t * dh = sycl::malloc_device<uint8_t>(hi.size(), q);
                uint16_t * ds = sycl::malloc_device<uint16_t>(scale.size(), q);
                int8_t * dxq = sycl::malloc_device<int8_t>(xq.size(), q);
                uint16_t * dasa = sycl::malloc_device<uint16_t>(asa.size(), q);
                float * dout = sycl::malloc_device<float>((size_t)M * N, q);
                q.memcpy(dv, vals.data(), vals.size()).wait();
                q.memcpy(dh, hi.data(), hi.size()).wait();
                q.memcpy(ds, scale.data(), scale.size() * 2).wait();
                q.memcpy(dxq, xq.data(), xq.size()).wait();
                q.memcpy(dasa, asa.data(), asa.size() * 2).wait();
                const bool launched = dense_q3_gemm_launch(q, dv, dh, ds, dxq, dasa, M, K, N, dout, N, nullptr, 1.f);
                if (!launched) { printf("q3 M=%d K=%d N=%d launch declined\n", M, K, N); ok = false; }
                else {
                    q.wait();
                    std::vector<float> out((size_t)M * N);
                    q.memcpy(out.data(), dout, out.size() * 4).wait();
                    double mx = 0.0, mref = 0.0;
                    for (size_t i = 0; i < out.size(); i++) { mx = std::max(mx, std::fabs((double)out[i] - ref[i])); mref = std::max(mref, std::fabs(ref[i])); }
                    if (mx > 2e-3 * std::max(1.0, mref)) { printf("q3 M=%d K=%d N=%d max|diff|=%.3g max|ref|=%.3g FAIL\n", M, K, N, mx, mref); ok = false; }
                }
                sycl::free(dv, q); sycl::free(dh, q); sycl::free(ds, q); sycl::free(dxq, q); sycl::free(dasa, q); sycl::free(dout, q);
            }
        }
    }
    printf("test_dense_native q3: %s\n", ok ? "OK" : "FAIL");
    return ok;
}


static bool test_fp(sycl::queue & q) {
    const int types[] = {0, 1, 30};
    const int Ms[] = {1, 7, 17};
    const int Ks[] = {16, 40, 128};
    const int Ns[] = {7, 17};
    uint32_t seed = 0x0f0f1234;
    bool ok = true;
    for (int type : types) {
        for (int M : Ms) {
            for (int K : Ks) {
                for (int N : Ns) {
                    std::vector<uint8_t> wb((size_t)N * K * (type == 0 ? 4 : 2));
                    std::vector<float> wf((size_t)N * K);
                    for (size_t i = 0; i < wf.size(); i++) {
                        const float f = rndf(seed, -0.5f, 0.5f);
                        if (type == 0) {
                            wf[i] = f;
                            std::memcpy(wb.data() + i * 4, &f, 4);
                        } else if (type == 1) {
                            const uint16_t h = ggml_float_to_half(f);
                            std::memcpy(wb.data() + i * 2, &h, 2);
                            wf[i] = ggml_half_to_float(h);
                        } else {
                            const uint16_t b = f2bf16(f);
                            std::memcpy(wb.data() + i * 2, &b, 2);
                            wf[i] = bf162f(b);
                        }
                    }
                    std::vector<float> x((size_t)M * K);
                    for (size_t i = 0; i < x.size(); i++) x[i] = rndf(seed, -1.f, 1.f);
                    std::vector<float> res((size_t)M * N);
                    for (size_t i = 0; i < res.size(); i++) res[i] = rndf(seed, -1.f, 1.f);
                    std::vector<double> ref((size_t)M * N, 0.0);
                    for (int m = 0; m < M; m++)
                        for (int n = 0; n < N; n++) {
                            double acc = 0.0;
                            for (int k = 0; k < K; k++) acc += (double)wf[(size_t)n * K + k] * (double)x[(size_t)m * K + k];
                            ref[(size_t)m * N + n] = acc;
                        }
                    uint8_t * dw = sycl::malloc_device<uint8_t>(wb.size(), q);
                    float * dx = sycl::malloc_device<float>(x.size(), q);
                    float * dres = sycl::malloc_device<float>(res.size(), q);
                    float * dout = sycl::malloc_device<float>((size_t)M * N, q);
                    q.memcpy(dw, wb.data(), wb.size()).wait();
                    q.memcpy(dx, x.data(), x.size() * 4).wait();
                    q.memcpy(dres, res.data(), res.size() * 4).wait();
                    const float alpha = 0.5f;
                    const bool launched = dense_fp_gemm_launch(q, (uint32_t)type, dw, dx, K, nullptr, 0, M, K, N, dout, N,
                                                               dres, alpha);
                    if (!launched) {
                        printf("fp type=%d M=%d K=%d N=%d launch declined\n", type, M, K, N);
                        ok = false;
                    } else {
                        q.wait();
                        std::vector<float> out((size_t)M * N);
                        q.memcpy(out.data(), dout, out.size() * 4).wait();
                        double mx = 0.0, mref = 0.0;
                        for (size_t i = 0; i < out.size(); i++) {
                            const double r = alpha * ref[i] + res[i];
                            mx = std::max(mx, std::fabs((double)out[i] - r));
                            mref = std::max(mref, std::fabs(r));
                        }
                        if (mx > 3e-4 * std::max(1.0, mref)) {
                            printf("fp type=%d M=%d K=%d N=%d max|diff|=%.3g max|ref|=%.3g FAIL\n", type, M, K, N, mx,
                                   mref);
                            ok = false;
                        }
                    }
                    sycl::free(dw, q); sycl::free(dx, q); sycl::free(dres, q); sycl::free(dout, q);
                }
            }
        }
    }
    printf("test_dense_native fp: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_iq3s(sycl::queue & q) {
    const int Ms[] = {1, 7, 17};
    const int Ks[] = {256, 512};
    const int Ns[] = {7, 17, 33};
    uint32_t seed = 0x3c3c9876;
    bool ok = true;
    uint32_t * dlut = sycl::malloc_device<uint32_t>(512, q);
    q.memcpy(dlut, iq3s_grid, 512 * sizeof(uint32_t)).wait();
    for (int M : Ms) {
        for (int K : Ks) {
            for (int N : Ns) {
                const int ng = K / 32;
                const int nblk = K / 256;
                const size_t rb = (size_t)nblk * sizeof(block_iq3_s);
                std::vector<uint8_t> rows((size_t)N * rb);
                std::vector<std::vector<float>> wref((size_t)N);
                for (int n = 0; n < N; n++) {
                    for (int b = 0; b < nblk; b++) {
                        block_iq3_s * x = (block_iq3_s *)(rows.data() + (size_t)n * rb + (size_t)b * sizeof(block_iq3_s));
                        x->d = ggml_float_to_half(0.001f + rndf(seed, 0.f, 0.002f));
                        for (int j = 0; j < 64; j++) x->qs[j] = (uint8_t)(lcg(seed) & 0xFF);
                        for (int j = 0; j < 8; j++) x->qh[j] = (uint8_t)(lcg(seed) & 0xFF);
                        for (int j = 0; j < 32; j++) x->signs[j] = (uint8_t)(lcg(seed) & 0xFF);
                        for (int j = 0; j < 4; j++) x->scales[j] = (uint8_t)(lcg(seed) & 0xFF);
                    }
                    wref[(size_t)n].resize((size_t)K);
                    dequantize_row(21, rows.data() + (size_t)n * rb, wref[(size_t)n].data(), K);
                }
                std::vector<int8_t> xq((size_t)M * K);
                std::vector<uint16_t> asa((size_t)M * ng);
                for (int m = 0; m < M; m++) {
                    for (int k = 0; k < K; k++) xq[(size_t)m * K + k] = (int8_t)((int)(lcg(seed) % 207) - 103);
                    for (int g = 0; g < ng; g++)
                        asa[(size_t)m * ng + g] = ggml_float_to_half(0.005f + rndf(seed, 0.f, 0.005f));
                }
                std::vector<double> ref((size_t)M * N, 0.0);
                for (int m = 0; m < M; m++)
                    for (int n = 0; n < N; n++) {
                        double acc = 0.0;
                        for (int g = 0; g < ng; g++) {
                            const double av = f2h2f(ggml_half_to_float(asa[(size_t)m * ng + g]));
                            double s = 0.0;
                            for (int k = 0; k < 32; k++)
                                s += (double)wref[(size_t)n][(size_t)g * 32 + k] *
                                     (double)xq[(size_t)m * K + (size_t)g * 32 + k];
                            acc += av * s;
                        }
                        ref[(size_t)m * N + n] = acc;
                    }
                uint8_t * dr = sycl::malloc_device<uint8_t>(rows.size(), q);
                int8_t * dxq = sycl::malloc_device<int8_t>(xq.size(), q);
                uint16_t * dasa = sycl::malloc_device<uint16_t>(asa.size(), q);
                float * dout = sycl::malloc_device<float>((size_t)M * N, q);
                q.memcpy(dr, rows.data(), rows.size()).wait();
                q.memcpy(dxq, xq.data(), xq.size()).wait();
                q.memcpy(dasa, asa.data(), asa.size() * 2).wait();
                const bool launched = dense_iq3s_gemm_launch(q, dr, dlut, dxq, dasa, M, K, N, dout, N, nullptr, 1.f);
                if (!launched) {
                    printf("iq3s M=%d K=%d N=%d launch declined\n", M, K, N);
                    ok = false;
                } else {
                    q.wait();
                    std::vector<float> out((size_t)M * N);
                    q.memcpy(out.data(), dout, out.size() * 4).wait();
                    double mx = 0.0, mref = 0.0;
                    for (size_t i = 0; i < out.size(); i++) {
                        mx = std::max(mx, std::fabs((double)out[i] - ref[i]));
                        mref = std::max(mref, std::fabs(ref[i]));
                    }
                    if (mx > 2e-3 * std::max(1.0, mref)) {
                        printf("iq3s M=%d K=%d N=%d max|diff|=%.3g max|ref|=%.3g FAIL\n", M, K, N, mx, mref);
                        ok = false;
                    }
                }
                sycl::free(dr, q); sycl::free(dxq, q); sycl::free(dasa, q); sycl::free(dout, q);
            }
        }
    }
    sycl::free(dlut, q);
    printf("test_dense_native iq3s: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_bf16(sycl::queue & q) {
    const int Ms[] = {1, 7, 16, 17, 33};
    const int Ks[] = {16, 32, 48, 128};
    const int Ns[] = {7, 16, 17, 33, 64};
    uint32_t seed = 0x9e3779b9;
    bool ok = true;
    for (int M : Ms) {
        for (int K : Ks) {
            for (int N : Ns) {
                for (int with_up = 0; with_up < 2; with_up++) {
                    std::vector<uint16_t> wb((size_t)N * K);
                    std::vector<float> wf((size_t)N * K);
                    for (size_t i = 0; i < wb.size(); i++) {
                        const uint16_t b = f2bf16(rndf(seed, -0.5f, 0.5f));
                        wb[i] = b;
                        wf[i] = bf162f(b);
                    }
                    // activations are drawn bf16-exact so the reference isolates
                    // the GEMM accumulation (documented RTNE rounding on general
                    // f32 inputs is tested by the kernel itself).
                    std::vector<float> x((size_t)M * K);
                    std::vector<float> up((size_t)M * K);
                    std::vector<float> xb((size_t)M * K);
                    for (size_t i = 0; i < x.size(); i++) {
                        xb[i] = bf162f(f2bf16(rndf(seed, -1.f, 1.f)));
                        x[i] = xb[i];
                        up[i] = with_up ? bf162f(f2bf16(rndf(seed, 0.5f, 1.5f))) : 1.f;
                    }
                    std::vector<float> res((size_t)M * N);
                    for (size_t i = 0; i < res.size(); i++) res[i] = rndf(seed, -1.f, 1.f);
                    std::vector<double> ref((size_t)M * N, 0.0);
                    for (int m = 0; m < M; m++) {
                        for (int n = 0; n < N; n++) {
                            double acc = 0.0;
                            for (int k = 0; k < K; k++) {
                                // the fused silu(x)*up operand is rounded to BF16
                                // before the XMX DPAS, like the hardware BF16 path
                                double xv = (double)xb[(size_t)m * K + k];
                                if (with_up) {
                                    const float f = xb[(size_t)m * K + k];
                                    const float act = (f / (1.f + std::exp(-f))) * up[(size_t)m * K + k];
                                    xv = (double)bf162f(f2bf16(act));
                                }
                                acc += wf[(size_t)n * K + k] * xv;
                            }
                            ref[(size_t)m * N + n] = acc;
                        }
                    }
                    const float alpha = 0.5f;
                    uint16_t * dw = sycl::malloc_device<uint16_t>(wb.size(), q);
                    float * dx = sycl::malloc_device<float>(x.size(), q);
                    float * dup = sycl::malloc_device<float>(up.size(), q);
                    float * dres = sycl::malloc_device<float>(res.size(), q);
                    float * dout = sycl::malloc_device<float>((size_t)M * N, q);
                    q.memcpy(dw, wb.data(), wb.size() * 2).wait();
                    q.memcpy(dx, x.data(), x.size() * 4).wait();
                    q.memcpy(dup, up.data(), up.size() * 4).wait();
                    q.memcpy(dres, res.data(), res.size() * 4).wait();
                    const bool launched = dense_bf16_gemm_launch(q, dw, dx, K, with_up ? dup : nullptr, K, M, K, N,
                                                                 dout, N, dres, alpha);
                    if (!launched) {
                        printf("bf16 M=%d K=%d N=%d up=%d launch declined\n", M, K, N, with_up);
                        ok = false;
                    } else {
                        q.wait();
                        std::vector<float> out((size_t)M * N);
                        q.memcpy(out.data(), dout, out.size() * 4).wait();
                        double mx = 0.0, mref = 0.0;
                        for (size_t i = 0; i < out.size(); i++) {
                            const double r = alpha * ref[i] + res[i];
                            const double d = std::fabs((double)out[i] - r);
                            mx = std::max(mx, d);
                            mref = std::max(mref, std::fabs(r));
                        }
                        const bool pass = mx <= 3e-4 * std::max(1.0, mref);
                        if (!pass) {
                            printf("bf16 M=%d K=%d N=%d up=%d max|diff|=%.3g max|ref|=%.3g FAIL\n", M, K, N,
                                   with_up, mx, mref);
                            ok = false;
                        }
                    }
                    sycl::free(dw, q);
                    sycl::free(dx, q);
                    sycl::free(dup, q);
                    sycl::free(dres, q);
                    sycl::free(dout, q);
                }
            }
        }
    }
    printf("test_dense_native bf16: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

int main() {
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    const bool a = test_s8(q);
    const bool b = test_bf16(q);
    const bool c = test_u4(q);
    const bool d = test_k5(q);
    const bool e = test_cb4(q);
    const bool f = test_q6(q);
    const bool g = test_q3(q);
    const bool h = test_fp(q);
    const bool i = test_iq3s(q);
    return (a && b && c && d && e && f && g && h && i) ? 0 : 1;
}
