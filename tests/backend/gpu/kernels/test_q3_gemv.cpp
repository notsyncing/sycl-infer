// Model-free GPU check of the native-width 3-bit (Q3_K) store and GEMV.
//
// Synthetic Q3_K blocks are dequantized with quant.h's reference dequantizer,
// dotted against small int8 activations in fp64, and compared with
// q3_gemv_launch.  The only expected difference is the f16 rounding of the two
// metadata planes (dl = d*(s-32) and off = -4*dl): ~2^-11 of each group's
// contribution, i.e. up to a few 1e-3 in relative terms after summing groups.
// The integer level q_u = q2 | (hmask_bit<<2) is exact, and q3_expand_launch is
// checked bit-exactly against the same native block fields.
#include "kernels.h"
#include "quant.h"
#include "w4.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include <sycl/sycl.hpp>

static uint16_t h1(float f) {
    return ggml_float_to_half(f);
}

// pack 16 six-bit scales the way Q3_K's 12-byte scales[] does (the layout the
// reference dequantizer unpacks with its kmask1/kmask2 bit twiddling)
static void make_scales(const uint8_t s[16], uint8_t out[12]) {
    std::memset(out, 0, 12);
    for (int i = 0; i < 8; i++) {
        out[i] = (uint8_t)((s[i] & 0x0F) | ((s[i + 8] & 0x0F) << 4));
    }
    for (int i = 0; i < 4; i++) {
        // the high bits interleave s0/s4/s8/s12 into byte 8, s1/s5/... into
        // byte 9, etc. (the inverse of the dequantizer's kmask unpack)
        out[8 + i] = (uint8_t)(((s[i] >> 4) & 3) | (((s[i + 4] >> 4) & 3) << 2)
                               | (((s[i + 8] >> 4) & 3) << 4) | (((s[i + 12] >> 4) & 3) << 6));
    }
}

int main(int argc, char ** argv) {
    (void)argc;
    (void)argv;
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

    std::mt19937 rng(20261125);
    const int Ks[] = {256, 512};
    const int Ns[] = {7, 9};
    int checked = 0, failed = 0;
    double worst = 0, worst_abs = 0;

    for (int K : Ks) {
        for (int N : Ns) {
            const size_t row_bytes = quant_row_bytes(11, K);
            std::vector<char> src((size_t)N * row_bytes);
            for (int n = 0; n < N; n++) {
                char * row = src.data() + (size_t)n * row_bytes;
                for (int b = 0; b < K / QK_K; b++) {
                    block_q3_K * x = (block_q3_K *)row + b;
                    x->d = h1(0.01f + 0.04f * (float)(rng() % 97) / 96.f);
                    uint8_t s[16];
                    for (int i = 0; i < 16; i++) {
                        s[i] = (uint8_t)(16 + rng() % 32); // s-32 in [-16,15]
                    }
                    make_scales(s, x->scales);
                    for (int i = 0; i < QK_K / 4; i++) {
                        x->qs[i] = (uint8_t)(rng() & 0xFF);
                    }
                    for (int i = 0; i < QK_K / 8; i++) {
                        x->hmask[i] = (uint8_t)(rng() & 0xFF);
                    }
                }
            }
            si::q3t b;
            if (!si::q3_pack(11, src.data(), K, N, b)) {
                printf("K=%d N=%d: pack FAILED\n", K, N);
                failed++;
                continue;
            }
            if (!b.ok() || b.ng != K / 16 || b.vals.size() != (size_t)N * K / 4
                || b.hi.size() != (size_t)N * K / 8 || b.scale.size() != (size_t)b.ng * N
                || b.off.size() != (size_t)b.ng * N) {
                printf("K=%d N=%d: plane geometry FAILED\n", K, N);
                failed++;
                continue;
            }

            // activations: even/odd split plus the group sums, as quantize(do_split=true)
            // produces them; asa = 1.0 so the fp64 reference is a plain dot.
            std::vector<int8_t> axg((size_t)K), axe((size_t)K / 2), axo((size_t)K / 2);
            for (int k = 0; k < K; k++) {
                axg[(size_t)k] = (int8_t)((int)(rng() % 31) - 15);
            }
            for (int g = 0; g < K / 32; g++) {
                for (int j = 0; j < 16; j++) {
                    axe[(size_t)g * 16 + j] = axg[(size_t)g * 32 + 2 * j];
                    axo[(size_t)g * 16 + j] = axg[(size_t)g * 32 + 2 * j + 1];
                }
            }
            std::vector<uint16_t> asa((size_t)K / 32, h1(1.f));
            std::vector<float> xs((size_t)K / 32, 0.f);
            for (int g = 0; g < K / 32; g++) {
                int sum = 0;
                for (int j = 0; j < 32; j++) {
                    sum += axg[(size_t)g * 32 + j];
                }
                xs[(size_t)g] = (float)sum;
            }

            uint8_t * dv = sycl::malloc_device<uint8_t>(b.vals.size(), q);
            uint8_t * dh = sycl::malloc_device<uint8_t>(b.hi.size(), q);
            uint16_t * ds = sycl::malloc_device<uint16_t>(b.scale.size(), q);
            uint16_t * doff = sycl::malloc_device<uint16_t>(b.off.size(), q);
            int8_t * de = sycl::malloc_device<int8_t>(axe.size(), q);
            int8_t * dody = sycl::malloc_device<int8_t>(axo.size(), q);
            uint16_t * da = sycl::malloc_device<uint16_t>(asa.size(), q);
            float * dx = sycl::malloc_device<float>(xs.size(), q);
            float * dy = sycl::malloc_device<float>((size_t)N, q);
            q.memcpy(dv, b.vals.data(), b.vals.size());
            q.memcpy(dh, b.hi.data(), b.hi.size());
            q.memcpy(ds, b.scale.data(), b.scale.size() * 2);
            q.memcpy(doff, b.off.data(), b.off.size() * 2);
            q.memcpy(de, axe.data(), axe.size());
            q.memcpy(dody, axo.data(), axo.size());
            q.memcpy(da, asa.data(), asa.size() * 2);
            q.memcpy(dx, xs.data(), xs.size() * 4);
            si::q3_gemv_launch(q, dv, dh, ds, doff, de, dody, da, dx, dy, nullptr, 1.f, K, N);
            std::vector<float> got((size_t)N);
            q.memcpy(got.data(), dy, (size_t)N * 4).wait();

            // reference: the type's own dequantizer, fp64 dot
            std::vector<float> w((size_t)K);
            double rel = 0, abs_err = 0;
            for (int n = 0; n < N; n++) {
                dequantize_row(11, src.data() + (size_t)n * row_bytes, w.data(), K);
                double ref = 0, mag = 0;
                for (int k = 0; k < K; k++) {
                    const double term = (double)w[(size_t)k] * (double)axg[(size_t)k];
                    ref += term;
                    mag += std::fabs(term);
                }
                const double e = std::fabs((double)got[(size_t)n] - ref);
                abs_err = std::fmax(abs_err, e);
                // Judge against sum|w*x|, not |sum w*x|: a small true dot is
                // cancellation, not a defect (see AGENTS.md).
                rel = std::fmax(rel, e / std::fmax(1.0, mag));
            }
            // f16 metadata tolerance: dl/off rounding is <= 2^-11 of each group;
            // 3e-3 covers the worst-case accumulation over K/16 groups.
            if (!(rel < 3e-3)) {
                printf("K=%d N=%d GEMV FAIL: max rel=%.3g max abs=%.3g\n", K, N, rel, abs_err);
                failed++;
            }
            worst = std::fmax(worst, rel);
            worst_abs = std::fmax(worst_abs, abs_err);

            // expansion is a pure permutation + integer bit OR: bit exact.
            uint32_t host_lut[16];
            for (int i = 0; i < 16; i++) {
                host_lut[i] = (uint32_t)((i >> 0) & 1) | ((uint32_t)((i >> 1) & 1) << 8)
                              | ((uint32_t)((i >> 2) & 1) << 16) | ((uint32_t)((i >> 3) & 1) << 24);
            }
            uint32_t * dlut = sycl::malloc_device<uint32_t>(16, q);
            int8_t * dexp = sycl::malloc_device<int8_t>((size_t)N * K, q);
            q.memcpy(dlut, host_lut, sizeof(host_lut));
            si::q3_expand_launch(q, dv, dh, dlut, dexp, K, N);
            std::vector<int8_t> exp((size_t)N * K);
            q.memcpy(exp.data(), dexp, (size_t)N * K).wait();
            bool exp_ok = true;
            for (int n = 0; n < N && exp_ok; n++) {
                for (int blk = 0; blk < K / QK_K; blk++) {
                    const block_q3_K * x = (const block_q3_K *)(src.data() + (size_t)n * row_bytes) + blk;
                    const uint8_t * qs = x->qs;
                    uint8_t m = 1; // bit of hmask[] for this 32-group (carries across both chunks)
                    for (int chunk = 0; chunk < 2; chunk++) {
                        int shift = 0;
                        for (int j = 0; j < 4; j++) {
                            for (int e = 0; e < 32; e++) {
                                const int q2 = (qs[e] >> shift) & 3;
                                const int hi = (x->hmask[e] & m) ? 1 : 0;
                                const int want = q2 | (hi << 2);
                                const int k = blk * QK_K + chunk * 128 + j * 32 + e;
                                if (exp[(size_t)n * K + k] != (int8_t)want) {
                                    exp_ok = false;
                                    printf("K=%d N=%d expand n=%d k=%d got=%d want=%d\n", K, N, n, k,
                                           (int)exp[(size_t)n * K + k], want);
                                    break;
                                }
                            }
                            if (!exp_ok) {
                                break;
                            }
                            shift += 2;
                            m = (uint8_t)(m << 1);
                        }
                        if (!exp_ok) {
                            break;
                        }
                        qs += 32;
                    }
                }
            }
            if (!exp_ok) {
                failed++;
            }
            printf("K=%d N=%d: gemv rel=%.3g abs=%.3g expand=%s\n", K, N, rel, abs_err,
                   exp_ok ? "OK" : "FAIL");

            sycl::free(dv, q);
            sycl::free(dh, q);
            sycl::free(ds, q);
            sycl::free(doff, q);
            sycl::free(de, q);
            sycl::free(dody, q);
            sycl::free(da, q);
            sycl::free(dx, q);
            sycl::free(dy, q);
            sycl::free(dlut, q);
            sycl::free(dexp, q);
            checked++;
        }
    }
    printf("%d shapes, worst rel %.3g (max abs %.3g): %s\n", checked, worst, worst_abs,
           (failed == 0 && checked == 4) ? "q3 OK" : "q3 FAILED");
    return (failed == 0 && checked == 4) ? 0 : 1;
}
