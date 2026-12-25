// Raw MXFP4 GEMV for DeepSeek-V4.1-Flash routed experts.  See ds41_mxfp4.h.
#include "ds41_mxfp4.h"

#include <stdexcept>

namespace si {

using namespace sycl;

namespace {

constexpr int kRowsPerWg = 8; // 8 sub-groups x 32 lanes = 256 threads

// 2^(e-128): the E8M0 code is the half-step scale used by ggml's MXFP4
// dequantizer (kvalues_fp4 are the doubled E2M1 codebook entries).
inline float mxfp4_scale(uint8_t e) {
    uint32_t bits;
    if (e < 2) {
        bits = 0x00200000u << e;
    } else {
        bits = (uint32_t)(e - 1) << 23;
    }
    float f;
    __builtin_memcpy(&f, &bits, 4);
    return f;
}

inline float mxfp4_val(uint8_t code) {
    // E2M1 magnitude codes 0..7 map to 0, 0.5, 1, 1.5, 2, 3, 4, 6; bit 3 is
    // the sign.  Computed arithmetically rather than from a per-lane static
    // table, which a device compiler would place in constant memory.
    const int mag = code & 7;
    const float v = mag < 4 ? 0.5f * (float)mag
                            : (mag == 4 ? 2.f : (mag == 5 ? 3.f : (mag == 6 ? 4.f : 6.f)));
    return (code & 8) ? -v : v;
}

template <int MMAX>
void mxfp4_gemv_impl(queue & q, const char * wbase, int K, int N, int M, int x_stride, int y_stride,
                     const float * dx, float * dy) {
    const int nblocks = K / kDs41Mxfp4QK;
    const int row_bytes = nblocks * kDs41Mxfp4BlockBytes;
    const int n_wg = (N + kRowsPerWg - 1) / kRowsPerWg;
    constexpr int WG = kRowsPerWg * 32;
    q.submit([&](handler & h) {
        h.parallel_for(nd_range<1>((size_t)n_wg * WG, WG),
                       [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                           const int tid = (int)it.get_local_id(0);
                           const int lane = tid & 31;
                           const int sg = tid >> 5;
                           const int n = (int)it.get_group(0) * kRowsPerWg + sg;
                           if (n >= N) {
                               return;
                           }
                           const char * wrow = wbase + (size_t)n * (size_t)row_bytes;
                           const int half = lane >> 4; // 0: low nibbles, 1: high nibbles
                           const int qidx = lane & 15;

                           float acc[MMAX];
#pragma unroll
                           for (int m = 0; m < MMAX; ++m) {
                               acc[m] = 0.f;
                           }
                           for (int b = 0; b < nblocks; ++b) {
                               const uint8_t * bp = (const uint8_t *)wrow +
                                                    (size_t)b * (size_t)kDs41Mxfp4BlockBytes;
                               const float d = mxfp4_scale(bp[0]);
                               const uint8_t byte = bp[1 + qidx];
                               const uint8_t code = half ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 15u);
                               const float wv = mxfp4_val(code) * d;
                               const int k = b * kDs41Mxfp4QK + lane;
                               for (int m = 0; m < MMAX; ++m) {
                                   if (m < M) {
                                       acc[m] = sycl::fma(wv, dx[(size_t)m * x_stride + k], acc[m]);
                                   }
                               }
                           }
                           const sub_group sgg = it.get_sub_group();
                           for (int m = 0; m < MMAX; ++m) {
                               if (m >= M) {
                                   continue;
                               }
                               float v = acc[m];
                               for (int off = 16; off > 0; off >>= 1) {
                                   v += sycl::permute_group_by_xor(sgg, v, off);
                               }
                               if (lane == 0) {
                                   dy[(size_t)m * y_stride + n] = v;
                               }
                           }
                       });
    });
}

} // namespace

void ds41_mxfp4_gemv_launch(queue & q, const void * w_row_base, int K, int N_out, int expert,
                            size_t plane_bytes, const float * d_x, float * d_y, int M, int x_stride,
                            int y_stride) {
    if (!w_row_base || !d_x || !d_y || K <= 0 || N_out <= 0 || M <= 0) {
        return;
    }
    if (K % kDs41Mxfp4QK != 0) {
        throw std::runtime_error("ds41 mxfp4: K must be a multiple of 32");
    }
    const int xs = x_stride > 0 ? x_stride : K;
    const int ys = y_stride > 0 ? y_stride : N_out;
    const size_t row_bytes = (size_t)(K / kDs41Mxfp4QK) * (size_t)kDs41Mxfp4BlockBytes;
    const size_t plane = plane_bytes ? plane_bytes : (size_t)N_out * row_bytes;
    const char * wbase = (const char *)w_row_base + (size_t)expert * plane;
    x_stride = xs;
    y_stride = ys;
    for (int m0 = 0; m0 < M; m0 += 8) {
        const int rows = M - m0 > 8 ? 8 : M - m0;
        const float * xp = d_x + (size_t)m0 * (size_t)xs;
        float * yp = d_y + (size_t)m0 * (size_t)ys;
        if (rows <= 1) {
            mxfp4_gemv_impl<1>(q, wbase, K, N_out, 1, xs, ys, xp, yp);
        } else if (rows <= 2) {
            mxfp4_gemv_impl<2>(q, wbase, K, N_out, rows, xs, ys, xp, yp);
        } else if (rows <= 4) {
            mxfp4_gemv_impl<4>(q, wbase, K, N_out, rows, xs, ys, xp, yp);
        } else {
            mxfp4_gemv_impl<8>(q, wbase, K, N_out, rows, xs, ys, xp, yp);
        }
    }
}

} // namespace si
