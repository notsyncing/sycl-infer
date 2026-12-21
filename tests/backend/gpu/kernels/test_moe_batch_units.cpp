#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "gpu/kernels/kernels.h"

using namespace si;

static int failures = 0;
static void check(bool ok, const char * what) {
    if (!ok) {
        printf("FAIL: %s\n", what);
        failures++;
    }
}

static uint16_t f16bits(float f) {
    sycl::half h(f);
    uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
}
static float f16val(uint16_t b) {
    sycl::half h;
    std::memcpy(&h, &b, 2);
    return (float)h;
}

int main() {
    const int E = 2, M = 4, K = 64, N = 8, N2 = 2 * N, G = 32, ng = K / G;
    const int n_tok = 5, top_k = 2;
    const size_t vb = (size_t)N2 * (K / 2);
    const size_t plane_bytes = 2 * vb + 4 * (size_t)ng * (size_t)N2;
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};

    std::vector<uint8_t> bank((size_t)E * plane_bytes);
    for (size_t i = 0; i < bank.size(); i++) bank[i] = (uint8_t)(i * 7 + 3);
    std::vector<uint16_t> bsc((size_t)E * ng * N2), bof((size_t)E * ng * N2);
    for (int e = 0; e < E; e++) {
        for (int g = 0; g < ng; g++) {
            for (int n = 0; n < N2; n++) {
                const uint16_t s = f16bits(0.5f + 0.01f * (float)(e * 100 + g * 10 + n));
                const uint16_t o = f16bits(-0.25f + 0.02f * (float)(e * 50 + g * 7 + n));
                bsc[(size_t)e * ng * N2 + g * N2 + n] = s;
                bof[(size_t)e * ng * N2 + g * N2 + n] = o;
                std::memcpy(bank.data() + (size_t)e * plane_bytes + 2 * vb + ((size_t)g * N2 + n) * 2, &s, 2);
                std::memcpy(bank.data() + (size_t)e * plane_bytes + 2 * vb + (size_t)ng * N2 * 2
                                + ((size_t)g * N2 + n) * 2,
                            &o, 2);
            }
        }
    }
    std::vector<int8_t> xq((size_t)n_tok * K);
    std::vector<uint16_t> asa((size_t)n_tok * ng);
    std::vector<float> xs((size_t)n_tok * ng);
    for (int t = 0; t < n_tok; t++) {
        for (int k = 0; k < K; k++) xq[(size_t)t * K + k] = (int8_t)((t * 3 + k * 5) % 41 - 20);
        for (int g = 0; g < ng; g++) {
            asa[(size_t)t * ng + g] = f16bits(0.1f + 0.03f * (float)(t + g));
            xs[(size_t)t * ng + g] = (float)(g == 0 ? 7 + t : -3 - t);
        }
    }
    std::vector<int32_t> off = {0, 2, 3};
    std::vector<int32_t> pair = {2, 0, 3}; // tokens 1, 0, 1 with top_k=2
    

    uint8_t * d_bank = sycl::malloc_device<uint8_t>((size_t)E * plane_bytes, q);
    int8_t * d_xq = sycl::malloc_device<int8_t>((size_t)n_tok * K, q);
    uint16_t * d_asa = sycl::malloc_device<uint16_t>((size_t)n_tok * ng, q);
    float * d_xs = sycl::malloc_device<float>((size_t)n_tok * ng, q);
    int32_t * d_off = sycl::malloc_device<int32_t>(3, q);
    int32_t * d_pair = sycl::malloc_device<int32_t>(3, q);
    int8_t * d_src = sycl::malloc_device<int8_t>((size_t)E * M * K, q);
    uint16_t * d_ssc = sycl::malloc_device<uint16_t>((size_t)E * M * ng, q);
    uint16_t * d_xsr = sycl::malloc_device<uint16_t>((size_t)E * M * ng, q);
    uint16_t * d_wsc = sycl::malloc_device<uint16_t>((size_t)E * ng * N2, q);
    uint16_t * d_woff = sycl::malloc_device<uint16_t>((size_t)E * ng * N2, q);
    q.memcpy(d_bank, bank.data(), bank.size()).wait();
    q.memcpy(d_xq, xq.data(), xq.size()).wait();
    q.memcpy(d_asa, asa.data(), asa.size() * 2).wait();
    q.memcpy(d_xs, xs.data(), xs.size() * 4).wait();
    q.memcpy(d_off, off.data(), 12).wait();
    q.memcpy(d_pair, pair.data(), 12).wait();
    q.memset(d_src, 0x7f, (size_t)E * M * K).wait();
    q.memset(d_ssc, 0x7f, (size_t)E * M * ng * 2).wait();
    q.memset(d_xsr, 0x7f, (size_t)E * M * ng * 2).wait();
    q.memset(d_wsc, 0, (size_t)E * ng * N2 * 2).wait();
    q.memset(d_woff, 0, (size_t)E * ng * N2 * 2).wait();

    check(!moe_batch_pack_launch(q, nullptr, plane_bytes, d_xq, d_asa, d_xs, d_off, d_pair, E, top_k, K, N, M,
                                 d_src, d_ssc, d_xsr, d_wsc, d_woff),
          "pack rejects null bank");
    const bool ok = moe_batch_pack_launch(q, d_bank, plane_bytes, d_xq, d_asa, d_xs, d_off, d_pair, E, top_k, K, N,
                                          M, d_src, d_ssc, d_xsr, d_wsc, d_woff);
    check(ok, "pack accepted");
    q.wait();

    std::vector<int8_t> got_src((size_t)E * M * K);
    std::vector<uint16_t> got_ssc((size_t)E * M * ng), got_xsr((size_t)E * M * ng);
    std::vector<uint16_t> got_wsc((size_t)E * ng * N2), got_woff((size_t)E * ng * N2);
    q.memcpy(got_src.data(), d_src, got_src.size()).wait();
    q.memcpy(got_ssc.data(), d_ssc, got_ssc.size() * 2).wait();
    q.memcpy(got_xsr.data(), d_xsr, got_xsr.size() * 2).wait();
    q.memcpy(got_wsc.data(), d_wsc, got_wsc.size() * 2).wait();
    q.memcpy(got_woff.data(), d_woff, got_woff.size() * 2).wait();
    for (int e = 0; e < E; e++) {
        for (int g = 0; g < ng; g++) {
            for (int n = 0; n < N2; n++) {
                const size_t idx = (size_t)e * ng * N2 + g * N2 + n;
                check(got_wsc[idx] == bsc[idx], "wsc copy");
                check(got_woff[idx] == bof[idx], "woff copy");
            }
        }
    }
    for (int e = 0; e < E; e++) {
        const int pe = off[e + 1] - off[e];
        for (int r = 0; r < M; r++) {
            const int row = e * M + r;
            if (r < pe) {
                const int pid = pair[off[e] + r];
                const int tok = pid / top_k;
                for (int k = 0; k < K; k++) {
                    check(got_src[(size_t)row * K + k] == xq[(size_t)tok * K + k], "src gather");
                }
                for (int g = 0; g < ng; g++) {
                    check(got_ssc[(size_t)row * ng + g] == asa[(size_t)tok * ng + g], "ssc gather");
                    const float scf = f16val(asa[(size_t)tok * ng + g]);
                    const uint16_t want = f16bits(xs[(size_t)tok * ng + g] * scf);
                    check(std::fabs(f16val(got_xsr[(size_t)row * ng + g]) - f16val(want)) <= 1e-4f, "xsr gather");
                }
            } else {
                for (int k = 0; k < K; k++) check(got_src[(size_t)row * K + k] == 0, "padded src zero");
                for (int g = 0; g < ng; g++) {
                    check(got_ssc[(size_t)row * ng + g] == 0, "padded ssc zero");
                    check(got_xsr[(size_t)row * ng + g] == 0, "padded xsr zero");
                }
            }
        }
    }

    std::vector<float> hdst((size_t)E * M * N2);
    for (size_t i = 0; i < hdst.size(); i++) hdst[i] = (float)((int)(i % 17) - 8) * 0.25f;
    float * d_dst = sycl::malloc_device<float>((size_t)E * M * N2, q);
    q.memcpy(d_dst, hdst.data(), hdst.size() * 4).wait();
    const int h_stride = N;
    std::vector<float> hsent = {-99.0f, 123.0f};
    // pair ids are 0..3 -> h has 6 rows (max pid 3)
    float * d_h = sycl::malloc_device<float>((size_t)6 * h_stride, q);
    std::vector<float> hinit((size_t)6 * h_stride, 77.0f);
    q.memcpy(d_h, hinit.data(), hinit.size() * 4).wait();
    moe_batch_scatter_launch(q, d_dst, d_off, d_pair, E, M, N, d_h, h_stride);
    q.wait();
    std::vector<float> got_h((size_t)6 * h_stride);
    q.memcpy(got_h.data(), d_h, got_h.size() * 4).wait();
    for (size_t i = 0; i < got_h.size(); i++) {
        const int pid = (int)(i / h_stride), c = (int)(i % h_stride);
        int row = -1;
        for (int e = 0; e < E; e++) {
            const int pe = off[e + 1] - off[e];
            for (int r = 0; r < M && r < pe; r++) {
                if (pair[off[e] + r] == pid) {
                    row = e * M + r;
                    break;
                }
            }
            if (row >= 0) break;
        }
        if (row >= 0) {
            const float g = hdst[(size_t)row * N2 + c];
            const float u = hdst[(size_t)row * N2 + N + c];
            const float want = (g / (1.0f + std::exp(-g))) * u;
            check(std::fabs(got_h[i] - want) < 1e-5f, "scatter silu(gate)*up");
        } else {
            check(got_h[i] == 77.0f, "scatter leaves other rows");
        }
    }
    (void)hsent;
    if (failures == 0) {
        printf("moe_batch_units: OK\n");
    } else {
        printf("moe_batch_units: %d failures\n", failures);
    }
    return failures ? 1 : 0;
}
