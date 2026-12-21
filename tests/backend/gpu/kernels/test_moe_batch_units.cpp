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
    const int K = 64, G = 32, ng = K / G, N = 10, N2 = 2 * N;
    const size_t vb = (size_t)N2 * (size_t)(K / 2);
    const size_t step_bytes = (size_t)ng * (size_t)N2 * 2;
    const size_t plane_bytes = vb + 2 * step_bytes;
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};

    // ---------------------------------------------------------------- copy --
    {
        const int E = 4, B = 4;
        std::vector<uint8_t> bank((size_t)E * plane_bytes);
        for (size_t i = 0; i < bank.size(); i++) bank[i] = (uint8_t)(i * 13 + 5);
        // Make the step planes recognizable too.
        for (int e = 0; e < E; e++) {
            for (size_t i = 0; i < step_bytes; i++) {
                bank[(size_t)e * plane_bytes + vb + i] = (uint8_t)(0x40 + e * 17 + (i & 31));
            }
        }
        uint8_t * d_bank = sycl::malloc_device<uint8_t>((size_t)E * plane_bytes, q);
        uint8_t * d_wvals = sycl::malloc_device<uint8_t>((size_t)B * vb, q);
        uint16_t * d_wsc = sycl::malloc_device<uint16_t>((size_t)B * ng * N2, q);
        q.memcpy(d_bank, bank.data(), bank.size()).wait();
        q.memset(d_wvals, 0xA5, (size_t)B * vb);
        q.memset(d_wsc, 0x5A, (size_t)B * ng * N2 * 2);
        q.wait();

        std::vector<int32_t> off = {0, 2, 2, 5, 7};
        int32_t * d_off = sycl::malloc_device<int32_t>(5, q);
        q.memcpy(d_off, off.data(), 5 * sizeof(int32_t)).wait();
        check(!moe_batch_copy_launch(q, nullptr, plane_bytes, nullptr, nullptr, nullptr, B, K, N2, d_wvals,
                                     d_wsc),
              "copy rejects missing bank");
        check(!moe_batch_copy_launch(q, d_bank, plane_bytes - 2, nullptr, nullptr, nullptr, B, K, N2,
                                     d_wvals, d_wsc),
              "copy rejects short plane");
        // Direct: expert 1 is inactive -> its step plane must stay sentinel.
        const bool ok = moe_batch_copy_launch(q, d_bank, plane_bytes, nullptr, nullptr, d_off, B, K, N2,
                                              nullptr, d_wsc);
        check(ok, "copy direct accepted");
        q.wait();
        std::vector<uint16_t> got_sc((size_t)B * ng * N2);
        q.memcpy(got_sc.data(), d_wsc, got_sc.size() * 2).wait();
        const uint8_t * got_scb = reinterpret_cast<const uint8_t *>(got_sc.data());
        for (int e = 0; e < B; e++) {
            const bool active = off[e + 1] != off[e];
            for (size_t i = 0; i < step_bytes; i++) {
                const uint8_t want = active ? bank[(size_t)e * plane_bytes + vb + i] : 0x5A;
                if (got_scb[(size_t)e * step_bytes + i] != want) {
                    check(false, "copy direct step plane");
                    break;
                }
            }
        }

        // Bucket metadata: e={3,1,-1,0}, counts={2,0,5,1}: slots 1 and 2 skipped.
        std::vector<int32_t> me = {3, 1, -1, 0}, mc = {2, 0, 5, 1};
        int32_t * d_me = sycl::malloc_device<int32_t>(B, q);
        int32_t * d_mc = sycl::malloc_device<int32_t>(B, q);
        q.memcpy(d_me, me.data(), B * sizeof(int32_t)).wait();
        q.memcpy(d_mc, mc.data(), B * sizeof(int32_t)).wait();
        q.memset(d_wvals, 0xA5, (size_t)B * vb);
        q.memset(d_wsc, 0x5A, (size_t)B * ng * N2 * 2);
        q.wait();
        check(moe_batch_copy_launch(q, d_bank, plane_bytes, d_me, d_mc, nullptr, B, K, N2, d_wvals,
                                    d_wsc),
              "copy bucket accepted");
        q.wait();
        std::vector<uint8_t> got_v((size_t)B * vb);
        q.memcpy(got_v.data(), d_wvals, got_v.size()).wait();
        q.memcpy(got_sc.data(), d_wsc, got_sc.size() * 2).wait();
        got_scb = reinterpret_cast<const uint8_t *>(got_sc.data());
        for (int j = 0; j < B; j++) {
            const bool active = me[j] >= 0 && mc[j] > 0;
            for (size_t i = 0; i < vb; i += 97) {
                const uint8_t want = active ? bank[(size_t)me[j] * plane_bytes + i] : 0xA5;
                if (got_v[(size_t)j * vb + i] != want) {
                    check(false, "copy bucket values");
                    break;
                }
            }
            for (size_t i = 0; i < step_bytes; i++) {
                const uint8_t want = active ? bank[(size_t)me[j] * plane_bytes + vb + i] : 0x5A;
                if (got_scb[(size_t)j * step_bytes + i] != want) {
                    check(false, "copy bucket step");
                    break;
                }
            }
        }
        sycl::free(d_bank, q);
        sycl::free(d_wvals, q);
        sycl::free(d_wsc, q);
        sycl::free(d_off, q);
        sycl::free(d_me, q);
        sycl::free(d_mc, q);
    }

    // ---------------------------------------------------------------- pack --
    {
        const int E = 3, M = 4, n_tok = 3, top_k = 2;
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
        std::vector<int32_t> off = {0, 2, 2, 5};
        std::vector<int32_t> pair = {2, 0, 4, 1, 3};
        std::vector<int32_t> mstart = {2, 0, 4}, mcount = {2, 3, 1};
        int8_t * d_xq = sycl::malloc_device<int8_t>((size_t)n_tok * K, q);
        uint16_t * d_asa = sycl::malloc_device<uint16_t>((size_t)n_tok * ng, q);
        float * d_xs = sycl::malloc_device<float>((size_t)n_tok * ng, q);
        int32_t * d_off = sycl::malloc_device<int32_t>(4, q);
        int32_t * d_pair = sycl::malloc_device<int32_t>(5, q);
        int32_t * d_ms = sycl::malloc_device<int32_t>(3, q);
        int32_t * d_mc = sycl::malloc_device<int32_t>(3, q);
        int8_t * d_src = sycl::malloc_device<int8_t>((size_t)E * M * K, q);
        uint16_t * d_ssc = sycl::malloc_device<uint16_t>((size_t)E * M * ng, q);
        uint16_t * d_xsr = sycl::malloc_device<uint16_t>((size_t)E * M * ng, q);
        int32_t * d_prow = sycl::malloc_device<int32_t>((size_t)E * M, q);
        q.memcpy(d_xq, xq.data(), xq.size()).wait();
        q.memcpy(d_asa, asa.data(), asa.size() * 2).wait();
        q.memcpy(d_xs, xs.data(), xs.size() * 4).wait();
        q.memcpy(d_off, off.data(), 4 * 4).wait();
        q.memcpy(d_pair, pair.data(), 5 * 4).wait();
        q.memcpy(d_ms, mstart.data(), 3 * 4).wait();
        q.memcpy(d_mc, mcount.data(), 3 * 4).wait();
        q.memset(d_src, 0x7f, (size_t)E * M * K).wait();
        q.memset(d_ssc, 0x7f, (size_t)E * M * ng * 2).wait();
        q.memset(d_xsr, 0x7f, (size_t)E * M * ng * 2).wait();
        q.memset(d_prow, 0x7f, (size_t)E * M * 4).wait();

        check(!moe_batch_pack_launch(q, nullptr, d_asa, d_xs, d_off, d_pair, nullptr, nullptr, E, M, K,
                                     top_k, d_src, d_ssc, d_xsr, d_prow),
              "pack rejects missing xq");
        auto verify = [&](const char * tag, const int32_t * startv, const int32_t * countv) {
            std::vector<int8_t> gsrc((size_t)E * M * K);
            std::vector<uint16_t> gssc((size_t)E * M * ng), gxsr((size_t)E * M * ng);
            std::vector<int32_t> gprow((size_t)E * M);
            q.memcpy(gsrc.data(), d_src, gsrc.size()).wait();
            q.memcpy(gssc.data(), d_ssc, gssc.size() * 2).wait();
            q.memcpy(gxsr.data(), d_xsr, gxsr.size() * 2).wait();
            q.memcpy(gprow.data(), d_prow, gprow.size() * 4).wait();
            for (int b = 0; b < E; b++) {
                const int start = startv ? startv[b] : off[b];
                const int count = countv ? countv[b] : (off[b + 1] - off[b] < M ? off[b + 1] - off[b] : M);
                for (int r = 0; r < M; r++) {
                    const int row = b * M + r;
                    if (r < count) {
                        const int pid = pair[start + r];
                        const int tok = pid / top_k;
                        check(gprow[row] == pid, tag);
                        for (int k = 0; k < K; k++) {
                            if (gsrc[(size_t)row * K + k] != xq[(size_t)tok * K + k]) {
                                check(false, tag);
                                break;
                            }
                        }
                        for (int g = 0; g < ng; g++) {
                            if (gssc[(size_t)row * ng + g] != asa[(size_t)tok * ng + g]) {
                                check(false, tag);
                            }
                            const float scf = f16val(asa[(size_t)tok * ng + g]);
                            const uint16_t want = f16bits(xs[(size_t)tok * ng + g] * scf);
                            if (std::fabs(f16val(gxsr[(size_t)row * ng + g]) - f16val(want)) > 1e-4f) {
                                check(false, tag);
                            }
                        }
                    } else {
                        check(gprow[row] == -1, tag);
                        // Padded rows are left untouched; the pool scratch is
                        // zero-initialised once at allocation (sentinel here).
                        for (int k = 0; k < K; k++) {
                            if ((uint8_t)gsrc[(size_t)row * K + k] != 0x7f) {
                                check(false, tag);
                                break;
                            }
                        }
                        for (int g = 0; g < ng; g++) {
                            if ((gssc[(size_t)row * ng + g] & 0xffu) != 0x7fu
                                || (gxsr[(size_t)row * ng + g] & 0xffu) != 0x7fu) {
                                check(false, tag);
                            }
                        }
                    }
                }
            }
        };
        check(moe_batch_pack_launch(q, d_xq, d_asa, d_xs, d_off, d_pair, nullptr, nullptr, E, M, K, top_k,
                                    d_src, d_ssc, d_xsr, d_prow),
              "pack direct accepted");
        q.wait();
        verify("pack direct", nullptr, nullptr);
        // The bucket pass reuses the scratch: reset the padding sentinel first.
        q.memset(d_src, 0x7f, (size_t)E * M * K);
        q.memset(d_ssc, 0x7f, (size_t)E * M * ng * 2);
        q.memset(d_xsr, 0x7f, (size_t)E * M * ng * 2);
        q.memset(d_prow, 0x7f, (size_t)E * M * 4);
        q.wait();
        check(moe_batch_pack_launch(q, d_xq, d_asa, d_xs, nullptr, d_pair, d_ms, d_mc, E, M, K, top_k,
                                    d_src, d_ssc, d_xsr, d_prow),
              "pack bucket accepted");
        q.wait();
        verify("pack bucket", mstart.data(), mcount.data());
        sycl::free(d_xq, q);
        sycl::free(d_asa, q);
        sycl::free(d_xs, q);
        sycl::free(d_off, q);
        sycl::free(d_pair, q);
        sycl::free(d_ms, q);
        sycl::free(d_mc, q);
        sycl::free(d_src, q);
        sycl::free(d_ssc, q);
        sycl::free(d_xsr, q);
        sycl::free(d_prow, q);
    }

    // ------------------------------------------------------------ epilogue --
    {
        const int E = 2, B = 3, M = 6, h_stride = N + 4;
        std::vector<uint8_t> bank((size_t)E * plane_bytes);
        for (size_t i = 0; i < bank.size(); i++) bank[i] = (uint8_t)(i * 7 + 3);
        std::vector<uint16_t> boff((size_t)E * ng * N2);
        for (int e = 0; e < E; e++) {
            for (int g = 0; g < ng; g++) {
                for (int n = 0; n < N2; n++) {
                    const uint16_t v = f16bits(-0.5f + 0.03f * (float)(e * 100 + g * 9 + n));
                    boff[(size_t)e * ng * N2 + g * N2 + n] = v;
                    std::memcpy(bank.data() + (size_t)e * plane_bytes + vb + step_bytes
                                    + ((size_t)g * N2 + n) * 2,
                                &v, 2);
                }
            }
        }
        std::vector<uint16_t> xsr((size_t)B * M * ng);
        for (size_t i = 0; i < xsr.size(); i++) xsr[i] = f16bits(-0.2f + 0.011f * (float)(i % 37));
        std::vector<float> dst((size_t)B * M * N2);
        for (size_t i = 0; i < dst.size(); i++) dst[i] = (float)((int)(i % 29) - 14) * 0.25f;
        std::vector<int32_t> prow((size_t)B * M, -1);
        const int pids[8] = {7, 0, 5, -1, 2, 6, -1, 1};
        for (int i = 0; i < 8; i++) prow[(size_t)i] = pids[i];
        std::vector<int32_t> me = {1, -1, 0};
        uint8_t * d_bank = sycl::malloc_device<uint8_t>((size_t)E * plane_bytes, q);
        uint16_t * d_xsr = sycl::malloc_device<uint16_t>((size_t)B * M * ng, q);
        float * d_dst = sycl::malloc_device<float>((size_t)B * M * N2, q);
        int32_t * d_prow = sycl::malloc_device<int32_t>((size_t)B * M, q);
        int32_t * d_me = sycl::malloc_device<int32_t>(B, q);
        float * d_h = sycl::malloc_device<float>((size_t)12 * h_stride, q);
        q.memcpy(d_bank, bank.data(), bank.size()).wait();
        q.memcpy(d_xsr, xsr.data(), xsr.size() * 2).wait();
        q.memcpy(d_dst, dst.data(), dst.size() * 4).wait();
        q.memcpy(d_prow, prow.data(), prow.size() * 4).wait();
        q.memcpy(d_me, me.data(), B * 4).wait();
        std::vector<float> hin((size_t)12 * h_stride, 77.0f);
        q.memcpy(d_h, hin.data(), hin.size() * 4).wait();

        check(!moe_batch_epilogue_launch(q, d_dst, d_xsr, d_bank, plane_bytes - 4, nullptr, d_prow, B, M, K,
                                         N, d_h, h_stride),
              "epilogue rejects short plane");
        check(moe_batch_epilogue_launch(q, d_dst, d_xsr, d_bank, plane_bytes, d_me, d_prow, B, M, K, N, d_h,
                                        h_stride),
              "epilogue bucket accepted");
        q.wait();
        std::vector<float> gh((size_t)12 * h_stride);
        q.memcpy(gh.data(), d_h, gh.size() * 4).wait();
        for (int b = 0; b < B; b++) {
            const int e = me[b];
            for (int m = 0; m < M; m++) {
                const int row = b * M + m;
                const int pid = prow[row];
                if (pid < 0 || e < 0) continue;
                for (int c = 0; c < N; c++) {
                    float gate = dst[(size_t)row * N2 + c];
                    float up = dst[(size_t)row * N2 + N + c];
                    for (int g = 0; g < ng; g++) {
                        const float x = f16val(xsr[(size_t)row * ng + g]);
                        gate += x * f16val(boff[(size_t)e * ng * N2 + g * N2 + c]);
                        up += x * f16val(boff[(size_t)e * ng * N2 + g * N2 + N + c]);
                    }
                    const float want = (gate / (1.0f + std::exp(-gate))) * up;
                    const float got = gh[(size_t)pid * h_stride + c];
                    if (std::fabs(got - want) > 2e-4f) {
                        printf("FAIL epilogue b=%d m=%d pid=%d c=%d got=%.6f want=%.6f\n", b, m, pid, c,
                               got, want);
                        failures++;
                    }
                }
                for (int c = N; c < h_stride; c++) {
                    check(gh[(size_t)pid * h_stride + c] == 77.0f, "epilogue leaves h tail");
                }
            }
        }
        // Direct mode (meta_e null): batch item 0 maps to expert 0; item 1 has
        // only -1 prow rows and must leave expert 1's old values untouched.
        std::vector<int32_t> prow2((size_t)2 * M, -1);
        const int pids2[6] = {3, 8, 4, 9, 1, 0};
        for (int i = 0; i < 6; i++) prow2[(size_t)i] = pids2[i];
        int32_t * d_prow2 = sycl::malloc_device<int32_t>((size_t)2 * M, q);
        q.memcpy(d_prow2, prow2.data(), prow2.size() * 4).wait();
        q.memcpy(d_h, hin.data(), hin.size() * 4).wait();
        check(moe_batch_epilogue_launch(q, d_dst, d_xsr, d_bank, plane_bytes, nullptr, d_prow2, 2, M, K, N,
                                        d_h, h_stride),
              "epilogue direct accepted");
        q.wait();
        q.memcpy(gh.data(), d_h, gh.size() * 4).wait();
        for (int b = 0; b < 2; b++) {
            for (int m = 0; m < M; m++) {
                const int row = b * M + m;
                const int pid = prow2[row];
                if (pid < 0) continue;
                for (int c = 0; c < N; c++) {
                    float gate = dst[(size_t)row * N2 + c];
                    float up = dst[(size_t)row * N2 + N + c];
                    for (int g = 0; g < ng; g++) {
                        const float x = f16val(xsr[(size_t)row * ng + g]);
                        gate += x * f16val(boff[(size_t)b * ng * N2 + g * N2 + c]);
                        up += x * f16val(boff[(size_t)b * ng * N2 + g * N2 + N + c]);
                    }
                    const float want = (gate / (1.0f + std::exp(-gate))) * up;
                    const float got = gh[(size_t)pid * h_stride + c];
                    if (std::fabs(got - want) > 2e-4f) {
                        printf("FAIL epilogue direct b=%d m=%d pid=%d c=%d got=%.6f want=%.6f\n", b, m, pid,
                               c, got, want);
                        failures++;
                    }
                }
            }
        }
        sycl::free(d_bank, q);
        sycl::free(d_xsr, q);
        sycl::free(d_dst, q);
        sycl::free(d_prow, q);
        sycl::free(d_prow2, q);
        sycl::free(d_me, q);
        sycl::free(d_h, q);
    }

    if (failures == 0) {
        printf("moe_batch_units: OK\n");
    } else {
        printf("moe_batch_units: %d failures\n", failures);
    }
    return failures ? 1 : 0;
}
