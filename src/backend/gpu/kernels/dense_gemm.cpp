// Native-width dense GEMM kernels (A770 / Xe-HPG XMX).
//
// Why these exist: the dense-linears path used to convert every GGUF tensor to
// a oneDNN per-32-group int8 copy.  That is lossy for BF16 (and needlessly
// adds a second error term on architecture-native Q8_0), and oneDNN on DG2
// compiles no XMX GEMM kernel, so its grouped-scale matmul runs near the
// scalar reference speed.  The kernels here read the native store layouts:
//   * Q8_0: signed int8 values + the GGUF f16 scale per 32 values (no
//     re-quantization; byte-identical to the source rows).
//   * BF16: raw BF16 values, XMX bf16 DPAS with f32 accumulation (weights are
//     preserved bit-for-bit, activations are rounded to bf16 as the hardware
//     operand type).
//
// Every launch is a pure function of its device operands: there is no shared
// scratch buffer, so two prefill-stage threads on different queues/instances
// never race on kernel state (the only cross-call state is the caller's
// activation view, which is per-instance and ordered by the queue).
//
// Measured on A770 (K=2048, N=16384, M=512, JIT-warm): these ESIMD DPAS
// kernels reach ~6.5 T-MAC/s (mixed u4 / k5 / cb4 / s8) and ~1.1 T-MAC/s for
// Q6_K (two 16-value scale halves double the DPAS count).  The limiting factor
// is not DRAM: each 16x16 tile re-reads its A/B 32-value group tiles (~870 GB/s
// of L2 traffic at M=512) and the per-group int32->f32 scale epilogue runs in
// 8-lane DPAS width.  The SLM-tiled 64x128 OpenCL kernel in dense_ocl.cl
// removes the tile reload (Q8/BF16 reach ~6.5 T-MAC/s there too; the SG8
// 256-GRF occupancy leaves them ~4x below the oneDNN grouped int8 JIT at
// 24-28 T-MAC/s).  Q6_K/Q3_K/Q5_K/IQ4 codebook kernels decode native blocks in
// registers rather than expanding a dense int8 copy and remain A/B-tuned via
// PF_DENSE_OCL_WG / PF_Q4_DENSE_DPAS; see the campaign report for the table.
#include "kernels.h"

#include "kernel_utils.h"

#include <bit>

#ifndef SI_NO_DPAS
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>

namespace si {
using namespace sycl;
using namespace si::kd;
using namespace sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
namespace xesimd = sycl::ext::intel::experimental::esimd;

namespace {

constexpr auto kDenseCached = xesimd::cache_hint::cached;

// 8 activation rows x 32 int8 columns (the DPAS A operand for one 32-group).
// Rows past M are zero so a tail M tile never reads past the activation plane.
SYCL_ESIMD_FUNCTION static inline simd<int8_t, 8 * 32> dense_load_a_i8(const int8_t * xq, int K, int M, int mrow,
                                                                       int k0) {
    simd<uint32_t, 64> d(0u);
#pragma unroll
    for (int m = 0; m < 8; m++) {
        const int row = mrow + m;
        if (row < M) {
            const uint32_t * p = reinterpret_cast<const uint32_t *>(xq + (size_t)row * (size_t)K + (size_t)k0);
            d.template select<8, 1>(m * 8) = block_load<uint32_t, 8>(p);
        }
    }
    simd<int8_t, 8 * 32> t;
    t.template bit_cast_view<uint32_t>() = d;
    return t;
}

// 8 consecutive weight columns x 32 int8 values, in DPAS B layout
// [kblock 0..7][column 0..7] dwords.  Column indices are clamped to N-1 so a
// tail N tile reads valid memory; its outputs are discarded on store.
SYCL_ESIMD_FUNCTION static inline simd<int8_t, 8 * 32> dense_b_s8(const int8_t * w, int K, int N, int col0, int k0) {
    simd<uint32_t, 8> boff;
#pragma unroll
    for (int n = 0; n < 8; n++) {
        int col = col0 + n;
        if (col >= N) {
            col = N - 1;
        }
        boff[n] = (uint32_t)((size_t)col * (size_t)K + (size_t)k0);
    }
    simd<uint32_t, 64> raw = xesimd::lsc_gather<uint32_t, 8, xesimd::lsc_data_size::u32, kDenseCached,
                                                kDenseCached, 8, uint32_t>(reinterpret_cast<const uint32_t *>(w), boff);
    simd<int8_t, 8 * 32> t;
    t.template bit_cast_view<uint32_t>() = raw;
    return t;
}

SYCL_ESIMD_FUNCTION static inline void dense_gather_f16_16(const uint16_t * base, size_t row_stride, int cols, int g,
                                                           int col0, simd<float, 16> & out) {
    simd<uint32_t, 16> off;
#pragma unroll
    for (int n = 0; n < 16; n++) {
        int col = col0 + n;
        if (col >= cols) {
            col = cols - 1;
        }
        off[n] = (uint32_t)(((size_t)g * (size_t)row_stride + (size_t)col) * 2u);
    }
    simd<uint16_t, 16> v16 = xesimd::lsc_gather<uint16_t, 1, xesimd::lsc_data_size::u16, kDenseCached, kDenseCached,
                                                16, uint32_t>(reinterpret_cast<const uint16_t *>(base), off);
    simd<half, 16> h;
    h.template bit_cast_view<uint16_t>() = v16;
    out = convert<float>(h);
}

SYCL_ESIMD_FUNCTION static inline simd<float, 16> dense_gather_asa_16(const uint16_t * asa, int ng, int M, int mrow,
                                                                      int g) {
    simd<uint32_t, 16> off;
#pragma unroll
    for (int m = 0; m < 16; m++) {
        int row = mrow + m;
        if (row >= M) {
            row = M - 1;
        }
        off[m] = (uint32_t)(((size_t)row * (size_t)ng + (size_t)g) * 2u);
    }
    simd<uint16_t, 16> v16 = xesimd::lsc_gather<uint16_t, 1, xesimd::lsc_data_size::u16, kDenseCached, kDenseCached,
                                                16, uint32_t>(reinterpret_cast<const uint16_t *>(asa), off);
    simd<half, 16> h;
    h.template bit_cast_view<uint16_t>() = v16;
    return convert<float>(h);
}

SYCL_ESIMD_FUNCTION static inline simd<float, 16> dense_gather_xs_16(const float * xs, int ng, int M, int mrow, int g) {
    simd<uint32_t, 16> off;
#pragma unroll
    for (int m = 0; m < 16; m++) {
        int row = mrow + m;
        if (row >= M) {
            row = M - 1;
        }
        off[m] = (uint32_t)(((size_t)row * (size_t)ng + (size_t)g) * 4u);
    }
    simd<uint32_t, 16> raw = xesimd::lsc_gather<uint32_t, 1, xesimd::lsc_data_size::u32, kDenseCached, kDenseCached,
                                                16, uint32_t>(reinterpret_cast<const uint32_t *>(xs), off);
    simd<float, 16> out;
    out.template bit_cast_view<uint32_t>() = raw;
    return out;
}

// One 16x16 dense tile, grouped-int8 weights: out = sum_g asa * (step * dot + off * xs).
// `off`/`xs` may be null (Q8_0 has neither).
struct DenseS8Gemm {
    const int8_t * w;
    const uint16_t * scale;
    const uint16_t * off;
    const float * xs;
    const int8_t * xq;
    const uint16_t * asa;
    float * out;
    const float * residual;
    int M, K, N, out_stride, ng, nbn;
    float alpha;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int gid = (int)it.get_group(0);
        const int mt = gid / nbn;
        const int nb = gid - mt * nbn;
        const int mrow = mt * 16;
        const int col0 = nb * 16;
        simd<float, 8> acc[2][2][8];
#pragma unroll
        for (int ab = 0; ab < 2; ab++)
#pragma unroll
            for (int s = 0; s < 2; s++)
#pragma unroll
                for (int m = 0; m < 8; m++) acc[ab][s][m] = simd<float, 8>(0.f);
        for (int g = 0; g < ng; g++) {
            const int k0 = g * 32;
            simd<int8_t, 8 * 32> a0 = dense_load_a_i8(xq, K, M, mrow, k0);
            simd<int8_t, 8 * 32> a1 = dense_load_a_i8(xq, K, M, mrow + 8, k0);
            simd<int8_t, 8 * 32> b0 = dense_b_s8(w, K, N, col0, k0);
            simd<int8_t, 8 * 32> b1 = dense_b_s8(w, K, N, col0 + 8, k0);
            simd<int32_t, 64> d00 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 64>(0), b0, a0);
            simd<int32_t, 64> d01 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 64>(0), b1, a0);
            simd<int32_t, 64> d10 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 64>(0), b0, a1);
            simd<int32_t, 64> d11 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 64>(0), b1, a1);
            simd<float, 16> asa16 = dense_gather_asa_16(asa, ng, M, mrow, g);
            simd<float, 16> step16;
            dense_gather_f16_16(scale, (size_t)N, N, g, col0, step16);
            simd<float, 8> st0 = step16.template select<8, 1>(0);
            simd<float, 8> st1 = step16.template select<8, 1>(8);
            simd<float, 8> of0, of1;
            simd<float, 16> xs16;
            if (off) {
                simd<float, 16> of16;
                dense_gather_f16_16(off, (size_t)N, N, g, col0, of16);
                of0 = of16.template select<8, 1>(0);
                of1 = of16.template select<8, 1>(8);
            } else {
                of0 = simd<float, 8>(0.f);
                of1 = simd<float, 8>(0.f);
            }
            if (off && xs) {
                xs16 = dense_gather_xs_16(xs, ng, M, mrow, g);
            } else {
                xs16 = simd<float, 16>(0.f);
            }
#pragma unroll
            for (int m = 0; m < 8; m++) {
                const float av0 = asa16[m];
                const float av1 = asa16[8 + m];
                const float xv0 = xs16[m];
                const float xv1 = xs16[8 + m];
                simd<int32_t, 8> i00 = d00.template select<8, 1>(m * 8);
                simd<int32_t, 8> i01 = d01.template select<8, 1>(m * 8);
                simd<int32_t, 8> i10 = d10.template select<8, 1>(m * 8);
                simd<int32_t, 8> i11 = d11.template select<8, 1>(m * 8);
                simd<float, 8> f00 = convert<float>(i00);
                simd<float, 8> f01 = convert<float>(i01);
                simd<float, 8> f10 = convert<float>(i10);
                simd<float, 8> f11 = convert<float>(i11);
                acc[0][0][m] += av0 * (st0 * f00 + of0 * xv0);
                acc[0][1][m] += av0 * (st1 * f01 + of1 * xv0);
                acc[1][0][m] += av1 * (st0 * f10 + of0 * xv1);
                acc[1][1][m] += av1 * (st1 * f11 + of1 * xv1);
            }
        }
#pragma unroll
        for (int ab = 0; ab < 2; ab++) {
#pragma unroll
            for (int s = 0; s < 2; s++) {
                const int colbase = col0 + s * 8;
#pragma unroll
                for (int m = 0; m < 8; m++) {
                    const int row = mrow + ab * 8 + m;
                    if (row >= M) {
                        continue;
                    }
#pragma unroll
                    for (int c = 0; c < 8; c++) {
                        const int col = colbase + c;
                        if (col >= N) {
                            continue;
                        }
                        float v = alpha * acc[ab][s][m][c];
                        if (residual) {
                            v += residual[(size_t)row * (size_t)out_stride + (size_t)col];
                        }
                        out[(size_t)row * (size_t)out_stride + (size_t)col] = v;
                    }
                }
            }
        }
    }
};

// 8 activation rows x 16 bf16 values (DPAS K=16).  The activation row is
// rounded-to-nearest-even from f32 to bf16, the hardware operand format.
SYCL_ESIMD_FUNCTION static inline simd<sycl::ext::oneapi::bfloat16, 8 * 16> dense_load_a_bf16(
        const float * x, int x_stride, const float * up, int up_stride, int M, int mrow, int k0) {
    simd<uint32_t, 64> d(0u);
#pragma unroll
    for (int m = 0; m < 8; m++) {
        const int row = mrow + m;
        if (row < M) {
            const float * xp = x + (size_t)row * (size_t)x_stride + (size_t)k0;
            simd<float, 16> xv = block_load<float, 16>(xp);
            if (up) {
                const float * up_p = up + (size_t)row * (size_t)up_stride + (size_t)k0;
                simd<float, 16> uv = block_load<float, 16>(up_p);
#pragma unroll
                for (int i = 0; i < 16; i++) {
                    const float xi = xv[i];
                    xv[i] = (xi / (1.f + sycl::exp(-xi))) * uv[i];
                }
            }
            simd<uint32_t, 16> bits;
            bits.template bit_cast_view<float>() = xv;
            simd<uint32_t, 16> rounded = bits + 0x7FFFu + ((bits >> 16) & 1u);
            simd<uint32_t, 16> hi = rounded >> 16;
            simd<uint16_t, 32> hv;
            hv.template bit_cast_view<uint32_t>() = hi;
            simd<uint16_t, 16> lo = hv.template select<16, 2>(0);
            simd<uint32_t, 8> words;
            words.template bit_cast_view<uint16_t>() = lo;
            d.template select<8, 1>(m * 8) = words;
        }
    }
    simd<sycl::ext::oneapi::bfloat16, 8 * 16> t;
    t.template bit_cast_view<uint32_t>() = d;
    return t;
}

// 8 consecutive columns x 16 bf16 values in DPAS B layout [pair 0..7][column].
SYCL_ESIMD_FUNCTION static inline simd<sycl::ext::oneapi::bfloat16, 8 * 16> dense_b_bf16(
        const uint16_t * w, int K, int N, int col0, int k0) {
    simd<uint32_t, 8> boff;
#pragma unroll
    for (int n = 0; n < 8; n++) {
        int col = col0 + n;
        if (col >= N) {
            col = N - 1;
        }
        boff[n] = (uint32_t)(((size_t)col * (size_t)K + (size_t)k0) * 2u);
    }
    simd<uint32_t, 64> raw = xesimd::lsc_gather<uint32_t, 8, xesimd::lsc_data_size::u32, kDenseCached,
                                                kDenseCached, 8, uint32_t>(reinterpret_cast<const uint32_t *>(w), boff);
    simd<sycl::ext::oneapi::bfloat16, 8 * 16> t;
    t.template bit_cast_view<uint32_t>() = raw;
    return t;
}

struct DenseBf16Gemm {
    const uint16_t * w;
    const float * x;
    const float * up;
    float * out;
    const float * residual;
    int M, K, N, x_stride, up_stride, out_stride, nbn, kg;
    float alpha;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int gid = (int)it.get_group(0);
        const int mt = gid / nbn;
        const int nb = gid - mt * nbn;
        const int mrow = mt * 16;
        const int col0 = nb * 16;
        simd<float, 64> acc[2][2];
#pragma unroll
        for (int ab = 0; ab < 2; ab++)
#pragma unroll
            for (int s = 0; s < 2; s++) acc[ab][s] = simd<float, 64>(0.f);
        for (int g = 0; g < kg; g++) {
            const int k0 = g * 16;
            simd<sycl::ext::oneapi::bfloat16, 8 * 16> a0 =
                dense_load_a_bf16(x, x_stride, up, up_stride, M, mrow, k0);
            simd<sycl::ext::oneapi::bfloat16, 8 * 16> a1 =
                dense_load_a_bf16(x, x_stride, up, up_stride, M, mrow + 8, k0);
            simd<sycl::ext::oneapi::bfloat16, 8 * 16> b0 = dense_b_bf16(w, K, N, col0, k0);
            simd<sycl::ext::oneapi::bfloat16, 8 * 16> b1 = dense_b_bf16(w, K, N, col0 + 8, k0);
            acc[0][0] = xmx::dpas<8, 8, float, float, sycl::ext::oneapi::bfloat16,
                                  sycl::ext::oneapi::bfloat16>(acc[0][0], b0, a0);
            acc[0][1] = xmx::dpas<8, 8, float, float, sycl::ext::oneapi::bfloat16,
                                  sycl::ext::oneapi::bfloat16>(acc[0][1], b1, a0);
            acc[1][0] = xmx::dpas<8, 8, float, float, sycl::ext::oneapi::bfloat16,
                                  sycl::ext::oneapi::bfloat16>(acc[1][0], b0, a1);
            acc[1][1] = xmx::dpas<8, 8, float, float, sycl::ext::oneapi::bfloat16,
                                  sycl::ext::oneapi::bfloat16>(acc[1][1], b1, a1);
        }
#pragma unroll
        for (int ab = 0; ab < 2; ab++) {
#pragma unroll
            for (int s = 0; s < 2; s++) {
                const int colbase = col0 + s * 8;
#pragma unroll
                for (int m = 0; m < 8; m++) {
                    const int row = mrow + ab * 8 + m;
                    if (row >= M) {
                        continue;
                    }
                    simd<float, 8> vals = acc[ab][s].template select<8, 1>(m * 8);
#pragma unroll
                    for (int c = 0; c < 8; c++) {
                        const int col = colbase + c;
                        if (col >= N) {
                            continue;
                        }
                        float v = alpha * vals[c];
                        if (residual) {
                            v += residual[(size_t)row * (size_t)out_stride + (size_t)col];
                        }
                        out[(size_t)row * (size_t)out_stride + (size_t)col] = v;
                    }
                }
            }
        }
    }
};


// Expand the four low nibbles of each 16-bit lane half into four bytes: input
// bits [0..3] -> byte 0, [4..7] -> byte 1, [8..11] -> byte 2, [12..15] -> byte 3.
SYCL_ESIMD_FUNCTION static inline simd<uint32_t, 8> dense_expand_nibbles16(simd<uint32_t, 8> x) {
    simd<uint32_t, 8> xm = x & 0xFFFFu;
    simd<uint32_t, 8> v0 = xm & 0x000Fu;
    simd<uint32_t, 8> v1 = (xm >> 4) & 0x000Fu;
    simd<uint32_t, 8> v2 = (xm >> 8) & 0x000Fu;
    simd<uint32_t, 8> v3 = (xm >> 12) & 0x000Fu;
    return v0 | (v1 << 8) | (v2 << 16) | (v3 << 24);
}

SYCL_ESIMD_FUNCTION static inline simd<uint32_t, 8> dense_k5_himask(simd<uint32_t, 8> hw, int j) {
    simd<uint32_t, 8> m0 = ((hw >> (uint32_t)(2 * j)) & 1u) << 4;
    simd<uint32_t, 8> m1 = ((hw >> (uint32_t)(16 + 2 * j)) & 1u) << 12;
    simd<uint32_t, 8> m2 = ((hw >> (uint32_t)(2 * j + 1)) & 1u) << 20;
    simd<uint32_t, 8> m3 = ((hw >> (uint32_t)(16 + 2 * j + 1)) & 1u) << 28;
    return (m0 | m1) | (m2 | m3);
}

SYCL_ESIMD_FUNCTION static inline simd<uint8_t, 128> dense_b_u4(const uint8_t * vals, int K, int N, int col0, int g) {
    const int kh = K / 2;
    simd<uint32_t, 8> off;
#pragma unroll
    for (int n = 0; n < 8; n++) {
        int col = col0 + n;
        if (col >= N) {
            col = N - 1;
        }
        off[n] = (uint32_t)((size_t)col * (size_t)kh + (size_t)g * 16u);
    }
    simd<uint32_t, 32> raw = xesimd::lsc_gather<uint32_t, 4, xesimd::lsc_data_size::u32, kDenseCached,
                                                 kDenseCached, 8, uint32_t>(reinterpret_cast<const uint32_t *>(vals), off);
    simd<uint8_t, 128> t;
    t.template bit_cast_view<uint32_t>() = raw;
    return t;
}

SYCL_ESIMD_FUNCTION static inline simd<uint8_t, 256> dense_b_k5(const uint8_t * vals, const uint8_t * hi, int K, int N,
                                                               int col0, int g) {
    const int kh = K / 2, kh8 = K / 8;
    simd<uint32_t, 8> voff, hoff;
#pragma unroll
    for (int n = 0; n < 8; n++) {
        int col = col0 + n;
        if (col >= N) {
            col = N - 1;
        }
        voff[n] = (uint32_t)((size_t)col * (size_t)kh + (size_t)g * 16u);
        hoff[n] = (uint32_t)((size_t)col * (size_t)kh8 + (size_t)g * 4u);
    }
    simd<uint32_t, 32> rawv = xesimd::lsc_gather<uint32_t, 4, xesimd::lsc_data_size::u32, kDenseCached,
                                                 kDenseCached, 8, uint32_t>(reinterpret_cast<const uint32_t *>(vals), voff);
    simd<uint32_t, 8> hw = xesimd::lsc_gather<uint32_t, 1, xesimd::lsc_data_size::u32, kDenseCached, kDenseCached, 8,
                                              uint32_t>(reinterpret_cast<const uint32_t *>(hi), hoff);
    simd<uint32_t, 64> bt32;
#pragma unroll
    for (int s = 0; s < 4; s++) {
        simd<uint32_t, 8> src = rawv.template select<8, 1>(s * 8);
        simd<uint32_t, 8> lo = dense_expand_nibbles16(src & 0xFFFFu);
        simd<uint32_t, 8> hi_v = dense_expand_nibbles16(src >> 16);
        const int j0 = 2 * s, j1 = 2 * s + 1;
        bt32.template select<8, 1>(j0 * 8) = lo | dense_k5_himask(hw, j0);
        bt32.template select<8, 1>(j1 * 8) = hi_v | dense_k5_himask(hw, j1);
    }
    simd<uint8_t, 256> t;
    t.template bit_cast_view<uint32_t>() = bt32;
    return t;
}

SYCL_ESIMD_FUNCTION static inline simd<int8_t, 256> dense_b_cb4(const uint8_t * idx, int K, int N, int col0, int g) {
    const int kh = K / 2;
    simd<uint32_t, 8> off;
#pragma unroll
    for (int n = 0; n < 8; n++) {
        int col = col0 + n;
        if (col >= N) {
            col = N - 1;
        }
        off[n] = (uint32_t)((size_t)col * (size_t)kh + (size_t)g * 16u);
    }
    simd<uint32_t, 32> raw = xesimd::lsc_gather<uint32_t, 4, xesimd::lsc_data_size::u32, kDenseCached,
                                                 kDenseCached, 8, uint32_t>(reinterpret_cast<const uint32_t *>(idx), off);
    simd<int8_t, 16> lut;
#pragma unroll
    for (int i = 0; i < 16; i++) lut[i] = kvalues_iq4nl[i];
    simd<uint32_t, 64> bt32;
#pragma unroll
    for (int s = 0; s < 4; s++) {
        simd<uint32_t, 8> src = raw.template select<8, 1>(s * 8);
        simd<uint32_t, 8> lo_idx = dense_expand_nibbles16(src & 0xFFFFu);
        simd<uint32_t, 8> hi_idx = dense_expand_nibbles16(src >> 16);
        simd<uint8_t, 32> lv_bytes;
        lv_bytes.template bit_cast_view<uint32_t>() = lo_idx;
        simd<uint16_t, 32> li = convert<uint16_t>(lv_bytes);
        simd<int8_t, 32> ml = lut.template iselect<32>(li);
        simd<uint32_t, 8> wlo;
        wlo.template bit_cast_view<int8_t>() = ml;
        simd<uint8_t, 32> hv_bytes;
        hv_bytes.template bit_cast_view<uint32_t>() = hi_idx;
        simd<uint16_t, 32> hi16 = convert<uint16_t>(hv_bytes);
        simd<int8_t, 32> mh = lut.template iselect<32>(hi16);
        simd<uint32_t, 8> whi;
        whi.template bit_cast_view<int8_t>() = mh;
        bt32.template select<8, 1>((2 * s) * 8) = wlo;
        bt32.template select<8, 1>((2 * s + 1) * 8) = whi;
    }
    simd<int8_t, 256> t;
    t.template bit_cast_view<uint32_t>() = bt32;
    return t;
}


// 8 activation rows x 32 int8, zeroing one 16-element half so the per-16 scale
// formats (Q6_K, Q3_K) can run one DPAS per 16-element scale group.
SYCL_ESIMD_FUNCTION static inline simd<int8_t, 8 * 32> dense_load_a_i8_half(const int8_t * xq, int K, int M, int mrow,
                                                                           int k0, int half) {
    simd<uint32_t, 64> d(0u);
#pragma unroll
    for (int m = 0; m < 8; m++) {
        const int row = mrow + m;
        if (row < M) {
            const int8_t * p = xq + (size_t)row * (size_t)K + (size_t)k0 + (size_t)half * 16u;
            d.template select<4, 1>(m * 8 + half * 4) = block_load<uint32_t, 4>(reinterpret_cast<const uint32_t *>(p));
        }
    }
    simd<int8_t, 8 * 32> t;
    t.template bit_cast_view<uint32_t>() = d;
    return t;
}

// Q6_K planes: signed 6-bit values in element order (lo4 nibble plane + hi2
// packed 4-per-byte), per-16 native scales and f16 d per 256 block.
SYCL_ESIMD_FUNCTION static inline simd<int8_t, 256> dense_b_q6(const uint8_t * lo4, const uint8_t * hi2, int K, int N,
                                                               int col0, int g) {
    const int kh = K / 2, kh4 = K / 4;
    simd<uint32_t, 8> loff, hoff;
#pragma unroll
    for (int n = 0; n < 8; n++) {
        int col = col0 + n;
        if (col >= N) col = N - 1;
        loff[n] = (uint32_t)((size_t)col * (size_t)kh + (size_t)g * 16u);
        hoff[n] = (uint32_t)((size_t)col * (size_t)kh4 + (size_t)g * 8u);
    }
    simd<uint32_t, 32> raw = xesimd::lsc_gather<uint32_t, 4, xesimd::lsc_data_size::u32, kDenseCached,
                                                 kDenseCached, 8, uint32_t>(reinterpret_cast<const uint32_t *>(lo4), loff);
    simd<uint32_t, 16> rawh = xesimd::lsc_gather<uint32_t, 2, xesimd::lsc_data_size::u32, kDenseCached,
                                                  kDenseCached, 8, uint32_t>(reinterpret_cast<const uint32_t *>(hi2), hoff);
    simd<uint32_t, 64> bt32;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const int s = j / 2;
        simd<uint32_t, 8> src = raw.template select<8, 1>(s * 8);
        simd<uint32_t, 8> nib = dense_expand_nibbles16((j & 1) ? (src >> 16) : src);
        simd<uint32_t, 8> hword = rawh.template select<8, 1>((j / 4) * 8);
        simd<uint32_t, 8> hb = (hword >> (uint32_t)(8 * (j & 3))) & 0xFFu;
        simd<uint32_t, 8> h2 = (hb & 3u) | (((hb >> 2) & 3u) << 8) | (((hb >> 4) & 3u) << 16) |
                                (((hb >> 6) & 3u) << 24);
        simd<uint32_t, 8> u = nib | (h2 << 4);
        simd<uint32_t, 8> v = u ^ 0x20202020u;
        simd<uint32_t, 8> m = (v & 0x20202020u) >> 5;
        simd<uint32_t, 8> se = (m << 7) | (m << 6) | (m << 5);
        bt32.template select<8, 1>(j * 8) = (v & 0x1F1F1F1Fu) | se;
    }
    simd<int8_t, 256> t;
    t.template bit_cast_view<uint32_t>() = bt32;
    return t;
}

SYCL_ESIMD_FUNCTION static inline simd<float, 16> dense_q6_scale16(const uint16_t * d, const int8_t * sc, int K, int N,
                                                                   int g, int h, int col0) {
    simd<uint32_t, 16> doff, soff;
#pragma unroll
    for (int n = 0; n < 16; n++) {
        int col = col0 + n;
        if (col >= N) col = N - 1;
        doff[n] = (uint32_t)(((size_t)col * (size_t)(K / 256) + (size_t)(g / 8)) * 2u);
        soff[n] = (uint32_t)((size_t)col * (size_t)(K / 16) + (size_t)((2 * g) & ~3));
    }
    simd<uint16_t, 16> d16 = xesimd::lsc_gather<uint16_t, 1, xesimd::lsc_data_size::u16, kDenseCached, kDenseCached,
                                                16, uint32_t>(reinterpret_cast<const uint16_t *>(d), doff);
    simd<half, 16> dh;
    dh.template bit_cast_view<uint16_t>() = d16;
    simd<float, 16> df = convert<float>(dh);
    simd<uint32_t, 16> sw = xesimd::lsc_gather<uint32_t, 1, xesimd::lsc_data_size::u32, kDenseCached, kDenseCached,
                                               16, uint32_t>(reinterpret_cast<const uint32_t *>(sc), soff);
    const uint32_t sh = (uint32_t)(((2 * g) & 3) * 8 + (uint32_t)h * 8);
    simd<uint32_t, 16> b = (sw >> sh) & 0xFFu;
    simd<int32_t, 16> ui = convert<int32_t>(b);
    simd<int32_t, 16> sv = (ui ^ 128) - 128;
    return df * convert<float>(sv);
}

// Q3_K planes: 2-bit low plane (4 elements per byte) + k5t-order high bit.
SYCL_ESIMD_FUNCTION static inline simd<int8_t, 256> dense_b_q3(const uint8_t * vals, const uint8_t * hi, int K, int N,
                                                              int col0, int g) {
    const int k4 = K / 4, k8 = K / 8;
    simd<uint32_t, 8> v_off, h_off;
#pragma unroll
    for (int n = 0; n < 8; n++) {
        int col = col0 + n;
        if (col >= N) col = N - 1;
        v_off[n] = (uint32_t)((size_t)col * (size_t)k4 + (size_t)g * 8u);
        h_off[n] = (uint32_t)((size_t)col * (size_t)k8 + (size_t)g * 4u);
    }
    simd<uint32_t, 16> rawv = xesimd::lsc_gather<uint32_t, 2, xesimd::lsc_data_size::u32, kDenseCached,
                                                  kDenseCached, 8, uint32_t>(reinterpret_cast<const uint32_t *>(vals), v_off);
    simd<uint32_t, 8> hw = xesimd::lsc_gather<uint32_t, 1, xesimd::lsc_data_size::u32, kDenseCached, kDenseCached, 8,
                                              uint32_t>(reinterpret_cast<const uint32_t *>(hi), h_off);
    simd<uint32_t, 64> bt32;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        simd<uint32_t, 8> vword = rawv.template select<8, 1>((j / 4) * 8);
        simd<uint32_t, 8> byte = (vword >> (uint32_t)(8 * (j & 3))) & 0xFFu;
        simd<uint32_t, 8> q2 = (byte & 3u) | (((byte >> 2) & 3u) << 8) | (((byte >> 4) & 3u) << 16) |
                               (((byte >> 6) & 3u) << 24);
        simd<uint32_t, 8> hbit = dense_k5_himask(hw, j) >> 2;
        simd<uint32_t, 8> u = q2 | hbit;
        simd<uint32_t, 8> nb = (u & 0x04040404u) >> 2;
        simd<uint32_t, 8> neg = 0x01010101u - nb;
        simd<uint32_t, 8> m = (neg << 7) | (neg << 6) | (neg << 5) | (neg << 4) | (neg << 3) | (neg << 2);
        bt32.template select<8, 1>(j * 8) = (u & 0x03030303u) | m;
    }
    simd<int8_t, 256> t;
    t.template bit_cast_view<uint32_t>() = bt32;
    return t;
}

template <int FMT> // 0 = Q6_K, 1 = Q3_K
struct DenseHalfGemm {
    const uint8_t * w0;
    const uint8_t * w1;
    const int8_t * sc;
    const uint16_t * d;
    const uint16_t * scale;
    const int8_t * xq;
    const uint16_t * asa;
    float * out;
    const float * residual;
    int M, K, N, out_stride, ng, nbn;
    float alpha;
    SYCL_ESIMD_FUNCTION simd<int8_t, 256> b_tile(int col0, int g) const {
        if constexpr (FMT == 0) {
            return dense_b_q6(w0, w1, K, N, col0, g);
        } else {
            return dense_b_q3(w0, w1, K, N, col0, g);
        }
    }
    SYCL_ESIMD_FUNCTION simd<float, 16> scale16(int g, int h, int col0) const {
        if constexpr (FMT == 0) {
            return dense_q6_scale16(d, sc, K, N, g, h, col0);
        } else {
            simd<float, 16> s;
            dense_gather_f16_16(scale, (size_t)N, N, 2 * g + h, col0, s);
            return s;
        }
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int gid = (int)it.get_group(0);
        const int mt = gid / nbn;
        const int nb = gid - mt * nbn;
        const int mrow = mt * 16;
        const int col0 = nb * 16;
        simd<float, 8> acc[2][2][8];
#pragma unroll
        for (int ab = 0; ab < 2; ab++)
#pragma unroll
            for (int s = 0; s < 2; s++)
#pragma unroll
                for (int m = 0; m < 8; m++) acc[ab][s][m] = simd<float, 8>(0.f);
        for (int g = 0; g < ng; g++) {
            const int k0 = g * 32;
            simd<int8_t, 256> b0 = b_tile(col0, g);
            simd<int8_t, 256> b1 = b_tile(col0 + 8, g);
            simd<float, 16> asa16 = dense_gather_asa_16(asa, ng, M, mrow, g);
#pragma unroll
            for (int half = 0; half < 2; half++) {
                simd<int8_t, 8 * 32> a0 = dense_load_a_i8_half(xq, K, M, mrow, k0, half);
                simd<int8_t, 8 * 32> a1 = dense_load_a_i8_half(xq, K, M, mrow + 8, k0, half);
                simd<int32_t, 64> d00 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 64>(0), b0, a0);
                simd<int32_t, 64> d01 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 64>(0), b1, a0);
                simd<int32_t, 64> d10 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 64>(0), b0, a1);
                simd<int32_t, 64> d11 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 64>(0), b1, a1);
                simd<float, 16> sc16 = scale16(g, half, col0);
                simd<float, 8> st0 = sc16.template select<8, 1>(0);
                simd<float, 8> st1 = sc16.template select<8, 1>(8);
#pragma unroll
                for (int m = 0; m < 8; m++) {
                    const float av0 = asa16[m];
                    const float av1 = asa16[8 + m];
                    simd<int32_t, 8> i00 = d00.template select<8, 1>(m * 8);
                    simd<int32_t, 8> i01 = d01.template select<8, 1>(m * 8);
                    simd<int32_t, 8> i10 = d10.template select<8, 1>(m * 8);
                    simd<int32_t, 8> i11 = d11.template select<8, 1>(m * 8);
                    simd<float, 8> f00 = convert<float>(i00);
                    simd<float, 8> f01 = convert<float>(i01);
                    simd<float, 8> f10 = convert<float>(i10);
                    simd<float, 8> f11 = convert<float>(i11);
                    acc[0][0][m] += (av0 * st0) * f00;
                    acc[0][1][m] += (av0 * st1) * f01;
                    acc[1][0][m] += (av1 * st0) * f10;
                    acc[1][1][m] += (av1 * st1) * f11;
                }
            }
        }
#pragma unroll
        for (int ab = 0; ab < 2; ab++) {
            for (int s = 0; s < 2; s++) {
                const int colbase = col0 + s * 8;
#pragma unroll
                for (int m = 0; m < 8; m++) {
                    const int row = mrow + ab * 8 + m;
                    if (row >= M) continue;
#pragma unroll
                    for (int c = 0; c < 8; c++) {
                        const int col = colbase + c;
                        if (col >= N) continue;
                        float v = alpha * acc[ab][s][m][c];
                        if (residual) v += residual[(size_t)row * (size_t)out_stride + (size_t)col];
                        out[(size_t)row * (size_t)out_stride + (size_t)col] = v;
                    }
                }
            }
        }
    }
};


// IQ3_S raw blocks (110 B / 256 = 0.4297 B/weight) decoded in-kernel: the
// 3-bit grid index selects a 4-byte row from the native 512-entry codebook and
// the sign bits produce a signed int8 value (-63..63), with the per-32 scale
// d*(1+2*nibble).  One 32-value group is one DPAS K=32 tile.
SYCL_ESIMD_FUNCTION static inline float dense_f16_bits_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t)(h >> 15) & 1u;
    const uint32_t exp = (uint32_t)(h >> 10) & 0x1Fu;
    const uint32_t mant = (uint32_t)h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign << 31;
        } else {
            int e = -14;
            uint32_t m = mant;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                e--;
            }
            bits = (sign << 31) | ((uint32_t)(e + 127) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        bits = (sign << 31) | 0x7F800000u | (mant << 13);
    } else {
        bits = (sign << 31) | ((exp + 112u) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(bits);
}

SYCL_ESIMD_FUNCTION static inline simd<float, 16> dense_iq3s_scale16(const uint8_t * blocks, int K, int N, int g, int col0) {
    const int nblk = K / 256;
    const size_t rb = (size_t)nblk * 110u;
    simd<float, 16> out(0.f);
#pragma unroll
    for (int n = 0; n < 16; n++) {
        int col = col0 + n;
        if (col >= N) col = N - 1;
        const int gl = g & 7;
        const uint8_t * blk = blocks + (size_t)col * rb + (size_t)(g >> 3) * 110u;
        const uint16_t dbits = (uint16_t)(blk[0] | ((uint16_t)blk[1] << 8));
        const uint8_t sb = blk[106 + (gl >> 1)];
        const int nib = (gl & 1) ? (sb >> 4) : (sb & 0xF);
        out[n] = dense_f16_bits_to_float(dbits) * (float)(1 + 2 * nib);
    }
    return out;
}

SYCL_ESIMD_FUNCTION static inline simd<int8_t, 256> dense_b_iq3s(const uint8_t * blocks, const uint32_t * lut, int K,
                                                                 int N, int col0, int g) {
    const int nblk = K / 256;
    const size_t rb = (size_t)nblk * 110u;
    const int gl = g & 7, pair = gl / 2, half = gl & 1;
    simd<uint32_t, 64> bt32(0u);
#pragma unroll
    for (int n = 0; n < 8; n++) {
        int col = col0 + n;
        if (col >= N) col = N - 1;
        const uint8_t * blk = blocks + (size_t)col * rb + (size_t)(g >> 3) * 110u;
        const uint8_t * qs = blk + 2 + (size_t)pair * 16u + (size_t)half * 8u;
        const uint8_t qhb = blk[66 + (size_t)pair * 2u + (size_t)half];
        const uint8_t * sg = blk + 74 + (size_t)pair * 8u + (size_t)half * 4u;
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const int idx1 = (int)qs[2 * l] | ((int)((qhb >> (2 * l)) & 1u) << 8);
            const int idx2 = (int)qs[2 * l + 1] | ((int)((qhb >> (2 * l + 1)) & 1u) << 8);
            const uint32_t g1 = lut[idx1];
            const uint32_t g2 = lut[idx2];
            const uint8_t s = sg[l];
            uint32_t w1 = 0, w2 = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int v1 = (int)((g1 >> (8 * j)) & 0xFFu);
                int v2 = (int)((g2 >> (8 * j)) & 0xFFu);
                if (s & (1u << j)) v1 = -v1;
                if (s & (1u << (j + 4))) v2 = -v2;
                w1 |= ((uint32_t)(v1 & 0xFF) << (8 * j));
                w2 |= ((uint32_t)(v2 & 0xFF) << (8 * j));
            }
            bt32[(2 * l) * 8 + n] = w1;
            bt32[(2 * l + 1) * 8 + n] = w2;
        }
    }
    simd<int8_t, 256> t;
    t.template bit_cast_view<uint32_t>() = bt32;
    return t;
}

struct DenseIq3sGemm {
    const uint8_t * blocks;
    const uint32_t * lut;
    const int8_t * xq;
    const uint16_t * asa;
    float * out;
    const float * residual;
    int M, K, N, out_stride, ng, nbn;
    float alpha;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int gid = (int)it.get_group(0);
        const int mt = gid / nbn;
        const int nb = gid - mt * nbn;
        const int mrow = mt * 16;
        const int col0 = nb * 16;
        simd<float, 8> acc[2][2][8];
#pragma unroll
        for (int ab = 0; ab < 2; ab++)
#pragma unroll
            for (int s = 0; s < 2; s++)
#pragma unroll
                for (int m = 0; m < 8; m++) acc[ab][s][m] = simd<float, 8>(0.f);
        for (int g = 0; g < ng; g++) {
            const int k0 = g * 32;
            simd<int8_t, 8 * 32> a0 = dense_load_a_i8(xq, K, M, mrow, k0);
            simd<int8_t, 8 * 32> a1 = dense_load_a_i8(xq, K, M, mrow + 8, k0);
            simd<int8_t, 256> b0 = dense_b_iq3s(blocks, lut, K, N, col0, g);
            simd<int8_t, 256> b1 = dense_b_iq3s(blocks, lut, K, N, col0 + 8, g);
            simd<int32_t, 64> d00 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 64>(0), b0, a0);
            simd<int32_t, 64> d01 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 64>(0), b1, a0);
            simd<int32_t, 64> d10 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 64>(0), b0, a1);
            simd<int32_t, 64> d11 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 64>(0), b1, a1);
            simd<float, 16> asa16 = dense_gather_asa_16(asa, ng, M, mrow, g);
            simd<float, 16> step16 = dense_iq3s_scale16(blocks, K, N, g, col0);
            simd<float, 8> st0 = step16.template select<8, 1>(0);
            simd<float, 8> st1 = step16.template select<8, 1>(8);
#pragma unroll
            for (int m = 0; m < 8; m++) {
                const float av0 = asa16[m];
                const float av1 = asa16[8 + m];
                simd<int32_t, 8> i00 = d00.template select<8, 1>(m * 8);
                simd<int32_t, 8> i01 = d01.template select<8, 1>(m * 8);
                simd<int32_t, 8> i10 = d10.template select<8, 1>(m * 8);
                simd<int32_t, 8> i11 = d11.template select<8, 1>(m * 8);
                simd<float, 8> f00 = convert<float>(i00);
                simd<float, 8> f01 = convert<float>(i01);
                simd<float, 8> f10 = convert<float>(i10);
                simd<float, 8> f11 = convert<float>(i11);
                acc[0][0][m] += (av0 * st0) * f00;
                acc[0][1][m] += (av0 * st1) * f01;
                acc[1][0][m] += (av1 * st0) * f10;
                acc[1][1][m] += (av1 * st1) * f11;
            }
        }
#pragma unroll
        for (int ab = 0; ab < 2; ab++) {
#pragma unroll
            for (int s = 0; s < 2; s++) {
                const int colbase = col0 + s * 8;
#pragma unroll
                for (int m = 0; m < 8; m++) {
                    const int row = mrow + ab * 8 + m;
                    if (row >= M) continue;
#pragma unroll
                    for (int c = 0; c < 8; c++) {
                        const int col = colbase + c;
                        if (col >= N) continue;
                        float v = alpha * acc[ab][s][m][c];
                        if (residual) v += residual[(size_t)row * (size_t)out_stride + (size_t)col];
                        out[(size_t)row * (size_t)out_stride + (size_t)col] = v;
                    }
                }
            }
        }
    }
};

struct DenseU4Gemm {
    const uint8_t * vals;
    const uint16_t * scale;
    const uint16_t * off;
    const float * xs;
    const int8_t * xq;
    const uint16_t * asa;
    float * out;
    const float * residual;
    int M, K, N, out_stride, ng, nbn;
    float alpha;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int gid = (int)it.get_group(0);
        const int mt = gid / nbn;
        const int nb = gid - mt * nbn;
        const int mrow = mt * 16;
        const int col0 = nb * 16;
        simd<float, 8> acc[2][2][8];
#pragma unroll
        for (int ab = 0; ab < 2; ab++)
#pragma unroll
            for (int s = 0; s < 2; s++)
#pragma unroll
                for (int m = 0; m < 8; m++) acc[ab][s][m] = simd<float, 8>(0.f);
        for (int g = 0; g < ng; g++) {
            const int k0 = g * 32;
            simd<int8_t, 8 * 32> a0 = dense_load_a_i8(xq, K, M, mrow, k0);
            simd<int8_t, 8 * 32> a1 = dense_load_a_i8(xq, K, M, mrow + 8, k0);
            simd<uint8_t, 128> b0 = dense_b_u4(vals, K, N, col0, g);
            simd<uint8_t, 128> b1 = dense_b_u4(vals, K, N, col0 + 8, g);
            simd<int32_t, 64> d00 = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, int8_t,
                sycl::ext::intel::esimd::xmx::dpas_argument_type::u4,
                sycl::ext::intel::esimd::xmx::dpas_argument_type::s8>(simd<int32_t, 64>(0), b0, a0);
            simd<int32_t, 64> d01 = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, int8_t,
                sycl::ext::intel::esimd::xmx::dpas_argument_type::u4,
                sycl::ext::intel::esimd::xmx::dpas_argument_type::s8>(simd<int32_t, 64>(0), b1, a0);
            simd<int32_t, 64> d10 = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, int8_t,
                sycl::ext::intel::esimd::xmx::dpas_argument_type::u4,
                sycl::ext::intel::esimd::xmx::dpas_argument_type::s8>(simd<int32_t, 64>(0), b0, a1);
            simd<int32_t, 64> d11 = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, int8_t,
                sycl::ext::intel::esimd::xmx::dpas_argument_type::u4,
                sycl::ext::intel::esimd::xmx::dpas_argument_type::s8>(simd<int32_t, 64>(0), b1, a1);
            simd<float, 16> asa16 = dense_gather_asa_16(asa, ng, M, mrow, g);
            simd<float, 16> step16, off16, xs16;
            dense_gather_f16_16(scale, (size_t)N, N, g, col0, step16);
            dense_gather_f16_16(off, (size_t)N, N, g, col0, off16);
            xs16 = xs ? dense_gather_xs_16(xs, ng, M, mrow, g) : simd<float, 16>(0.f);
            simd<float, 8> st0 = step16.template select<8, 1>(0);
            simd<float, 8> st1 = step16.template select<8, 1>(8);
            simd<float, 8> of0 = off16.template select<8, 1>(0);
            simd<float, 8> of1 = off16.template select<8, 1>(8);
#pragma unroll
            for (int m = 0; m < 8; m++) {
                const float av0 = asa16[m];
                const float av1 = asa16[8 + m];
                const float xv0 = xs16[m];
                const float xv1 = xs16[8 + m];
                simd<int32_t, 8> i00 = d00.template select<8, 1>(m * 8);
                simd<int32_t, 8> i01 = d01.template select<8, 1>(m * 8);
                simd<int32_t, 8> i10 = d10.template select<8, 1>(m * 8);
                simd<int32_t, 8> i11 = d11.template select<8, 1>(m * 8);
                simd<float, 8> f00 = convert<float>(i00);
                simd<float, 8> f01 = convert<float>(i01);
                simd<float, 8> f10 = convert<float>(i10);
                simd<float, 8> f11 = convert<float>(i11);
                acc[0][0][m] += av0 * (st0 * f00 + of0 * xv0);
                acc[0][1][m] += av0 * (st1 * f01 + of1 * xv0);
                acc[1][0][m] += av1 * (st0 * f10 + of0 * xv1);
                acc[1][1][m] += av1 * (st1 * f11 + of1 * xv1);
            }
        }
#pragma unroll
        for (int ab = 0; ab < 2; ab++) {
#pragma unroll
            for (int s = 0; s < 2; s++) {
                const int colbase = col0 + s * 8;
#pragma unroll
                for (int m = 0; m < 8; m++) {
                    const int row = mrow + ab * 8 + m;
                    if (row >= M) continue;
#pragma unroll
                    for (int c = 0; c < 8; c++) {
                        const int col = colbase + c;
                        if (col >= N) continue;
                        float v = alpha * acc[ab][s][m][c];
                        if (residual) v += residual[(size_t)row * (size_t)out_stride + (size_t)col];
                        out[(size_t)row * (size_t)out_stride + (size_t)col] = v;
                    }
                }
            }
        }
    }
};

struct DenseK5Gemm {
    const uint8_t * vals;
    const uint8_t * hi;
    const uint16_t * scale;
    const uint16_t * off;
    const float * xs;
    const int8_t * xq;
    const uint16_t * asa;
    float * out;
    const float * residual;
    int M, K, N, out_stride, ng, nbn;
    float alpha;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int gid = (int)it.get_group(0);
        const int mt = gid / nbn;
        const int nb = gid - mt * nbn;
        const int mrow = mt * 16;
        const int col0 = nb * 16;
        simd<float, 8> acc[2][2][8];
#pragma unroll
        for (int ab = 0; ab < 2; ab++)
#pragma unroll
            for (int s = 0; s < 2; s++)
#pragma unroll
                for (int m = 0; m < 8; m++) acc[ab][s][m] = simd<float, 8>(0.f);
        for (int g = 0; g < ng; g++) {
            const int k0 = g * 32;
            simd<int8_t, 8 * 32> a0 = dense_load_a_i8(xq, K, M, mrow, k0);
            simd<int8_t, 8 * 32> a1 = dense_load_a_i8(xq, K, M, mrow + 8, k0);
            simd<uint8_t, 256> b0 = dense_b_k5(vals, hi, K, N, col0, g);
            simd<uint8_t, 256> b1 = dense_b_k5(vals, hi, K, N, col0 + 8, g);
            simd<int32_t, 64> d00 = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, int8_t,
                sycl::ext::intel::esimd::xmx::dpas_argument_type::u8,
                sycl::ext::intel::esimd::xmx::dpas_argument_type::s8>(simd<int32_t, 64>(0), b0, a0);
            simd<int32_t, 64> d01 = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, int8_t,
                sycl::ext::intel::esimd::xmx::dpas_argument_type::u8,
                sycl::ext::intel::esimd::xmx::dpas_argument_type::s8>(simd<int32_t, 64>(0), b1, a0);
            simd<int32_t, 64> d10 = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, int8_t,
                sycl::ext::intel::esimd::xmx::dpas_argument_type::u8,
                sycl::ext::intel::esimd::xmx::dpas_argument_type::s8>(simd<int32_t, 64>(0), b0, a1);
            simd<int32_t, 64> d11 = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, int8_t,
                sycl::ext::intel::esimd::xmx::dpas_argument_type::u8,
                sycl::ext::intel::esimd::xmx::dpas_argument_type::s8>(simd<int32_t, 64>(0), b1, a1);
            simd<float, 16> asa16 = dense_gather_asa_16(asa, ng, M, mrow, g);
            simd<float, 16> step16, off16, xs16;
            dense_gather_f16_16(scale, (size_t)N, N, g, col0, step16);
            dense_gather_f16_16(off, (size_t)N, N, g, col0, off16);
            xs16 = xs ? dense_gather_xs_16(xs, ng, M, mrow, g) : simd<float, 16>(0.f);
            simd<float, 8> st0 = step16.template select<8, 1>(0);
            simd<float, 8> st1 = step16.template select<8, 1>(8);
            simd<float, 8> of0 = off16.template select<8, 1>(0);
            simd<float, 8> of1 = off16.template select<8, 1>(8);
#pragma unroll
            for (int m = 0; m < 8; m++) {
                const float av0 = asa16[m];
                const float av1 = asa16[8 + m];
                const float xv0 = xs16[m];
                const float xv1 = xs16[8 + m];
                simd<int32_t, 8> i00 = d00.template select<8, 1>(m * 8);
                simd<int32_t, 8> i01 = d01.template select<8, 1>(m * 8);
                simd<int32_t, 8> i10 = d10.template select<8, 1>(m * 8);
                simd<int32_t, 8> i11 = d11.template select<8, 1>(m * 8);
                simd<float, 8> f00 = convert<float>(i00);
                simd<float, 8> f01 = convert<float>(i01);
                simd<float, 8> f10 = convert<float>(i10);
                simd<float, 8> f11 = convert<float>(i11);
                acc[0][0][m] += av0 * (st0 * f00 + of0 * xv0);
                acc[0][1][m] += av0 * (st1 * f01 + of1 * xv0);
                acc[1][0][m] += av1 * (st0 * f10 + of0 * xv1);
                acc[1][1][m] += av1 * (st1 * f11 + of1 * xv1);
            }
        }
#pragma unroll
        for (int ab = 0; ab < 2; ab++) {
#pragma unroll
            for (int s = 0; s < 2; s++) {
                const int colbase = col0 + s * 8;
#pragma unroll
                for (int m = 0; m < 8; m++) {
                    const int row = mrow + ab * 8 + m;
                    if (row >= M) continue;
#pragma unroll
                    for (int c = 0; c < 8; c++) {
                        const int col = colbase + c;
                        if (col >= N) continue;
                        float v = alpha * acc[ab][s][m][c];
                        if (residual) v += residual[(size_t)row * (size_t)out_stride + (size_t)col];
                        out[(size_t)row * (size_t)out_stride + (size_t)col] = v;
                    }
                }
            }
        }
    }
};

struct DenseCb4Gemm {
    const uint8_t * idx;
    const uint16_t * scale;
    const int8_t * xq;
    const uint16_t * asa;
    float * out;
    const float * residual;
    int M, K, N, out_stride, ng, nbn;
    float alpha;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int gid = (int)it.get_group(0);
        const int mt = gid / nbn;
        const int nb = gid - mt * nbn;
        const int mrow = mt * 16;
        const int col0 = nb * 16;
        simd<float, 8> acc[2][2][8];
#pragma unroll
        for (int ab = 0; ab < 2; ab++)
#pragma unroll
            for (int s = 0; s < 2; s++)
#pragma unroll
                for (int m = 0; m < 8; m++) acc[ab][s][m] = simd<float, 8>(0.f);
        for (int g = 0; g < ng; g++) {
            const int k0 = g * 32;
            simd<int8_t, 8 * 32> a0 = dense_load_a_i8(xq, K, M, mrow, k0);
            simd<int8_t, 8 * 32> a1 = dense_load_a_i8(xq, K, M, mrow + 8, k0);
            simd<int8_t, 256> b0 = dense_b_cb4(idx, K, N, col0, g);
            simd<int8_t, 256> b1 = dense_b_cb4(idx, K, N, col0 + 8, g);
            simd<int32_t, 64> d00 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 64>(0), b0, a0);
            simd<int32_t, 64> d01 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 64>(0), b1, a0);
            simd<int32_t, 64> d10 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 64>(0), b0, a1);
            simd<int32_t, 64> d11 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 64>(0), b1, a1);
            simd<float, 16> asa16 = dense_gather_asa_16(asa, ng, M, mrow, g);
            simd<float, 16> step16;
            dense_gather_f16_16(scale, (size_t)N, N, g, col0, step16);
            simd<float, 8> st0 = step16.template select<8, 1>(0);
            simd<float, 8> st1 = step16.template select<8, 1>(8);
#pragma unroll
            for (int m = 0; m < 8; m++) {
                const float av0 = asa16[m];
                const float av1 = asa16[8 + m];
                simd<int32_t, 8> i00 = d00.template select<8, 1>(m * 8);
                simd<int32_t, 8> i01 = d01.template select<8, 1>(m * 8);
                simd<int32_t, 8> i10 = d10.template select<8, 1>(m * 8);
                simd<int32_t, 8> i11 = d11.template select<8, 1>(m * 8);
                simd<float, 8> f00 = convert<float>(i00);
                simd<float, 8> f01 = convert<float>(i01);
                simd<float, 8> f10 = convert<float>(i10);
                simd<float, 8> f11 = convert<float>(i11);
                acc[0][0][m] += (av0 * st0) * f00;
                acc[0][1][m] += (av0 * st1) * f01;
                acc[1][0][m] += (av1 * st0) * f10;
                acc[1][1][m] += (av1 * st1) * f11;
            }
        }
#pragma unroll
        for (int ab = 0; ab < 2; ab++) {
#pragma unroll
            for (int s = 0; s < 2; s++) {
                const int colbase = col0 + s * 8;
#pragma unroll
                for (int m = 0; m < 8; m++) {
                    const int row = mrow + ab * 8 + m;
                    if (row >= M) continue;
#pragma unroll
                    for (int c = 0; c < 8; c++) {
                        const int col = colbase + c;
                        if (col >= N) continue;
                        float v = alpha * acc[ab][s][m][c];
                        if (residual) v += residual[(size_t)row * (size_t)out_stride + (size_t)col];
                        out[(size_t)row * (size_t)out_stride + (size_t)col] = v;
                    }
                }
            }
        }
    }
};

} // namespace

bool dense_s8_gemm_launch(sycl::queue & q, const int8_t * w, const uint16_t * scale, const uint16_t * off,
                          const float * xs, const int8_t * xq, const uint16_t * asa, int M, int K, int N, float * out,
                          int out_stride, const float * residual, float alpha) {
    if (!w || !scale || !xq || !asa || !out || M <= 0 || K <= 0 || N <= 0 || (K % 32) != 0) {
        return false;
    }
    const int nbn = (N + 15) / 16;
    const int nbm = (M + 15) / 16;
    const size_t nwg = (size_t)nbn * (size_t)nbm;
    q.parallel_for(nd_range<1>(nwg, 1), DenseS8Gemm{w, scale, off, xs, xq, asa, out, residual, M, K, N, out_stride,
                                                    K / 32, nbn, alpha});
    return true;
}

bool dense_q6_gemm_launch(sycl::queue & q, const uint8_t * lo4, const uint8_t * hi2, const int8_t * sc,
                           const uint16_t * d, const int8_t * xq, const uint16_t * asa, int M, int K, int N, float * out,
                           int out_stride, const float * residual, float alpha) {
    if (!lo4 || !hi2 || !sc || !d || !xq || !asa || !out || M <= 0 || K <= 0 || N <= 0 || (K % 256) != 0) {
        return false;
    }
    const int nbn = (N + 15) / 16;
    const int nbm = (M + 15) / 16;
    DenseHalfGemm<0> k;
    k.w0 = lo4; k.w1 = hi2; k.sc = sc; k.d = d; k.scale = nullptr; k.xq = xq; k.asa = asa; k.out = out;
    k.residual = residual; k.M = M; k.K = K; k.N = N; k.out_stride = out_stride; k.ng = K / 32; k.nbn = nbn;
    k.alpha = alpha;
    q.parallel_for(nd_range<1>((size_t)nbn * (size_t)nbm, 1), k);
    return true;
}

bool dense_q3_gemm_launch(sycl::queue & q, const uint8_t * vals, const uint8_t * hi, const uint16_t * scale,
                          const int8_t * xq, const uint16_t * asa, int M, int K, int N, float * out, int out_stride,
                          const float * residual, float alpha) {
    if (!vals || !hi || !scale || !xq || !asa || !out || M <= 0 || K <= 0 || N <= 0 || (K % 256) != 0) {
        return false;
    }
    const int nbn = (N + 15) / 16;
    const int nbm = (M + 15) / 16;
    DenseHalfGemm<1> k;
    k.w0 = vals; k.w1 = hi; k.sc = nullptr; k.d = nullptr; k.scale = scale; k.xq = xq; k.asa = asa; k.out = out;
    k.residual = residual; k.M = M; k.K = K; k.N = N; k.out_stride = out_stride; k.ng = K / 32; k.nbn = nbn;
    k.alpha = alpha;
    q.parallel_for(nd_range<1>((size_t)nbn * (size_t)nbm, 1), k);
    return true;
}

bool dense_u4_gemm_launch(sycl::queue & q, const uint8_t * vals, const uint16_t * scale, const uint16_t * off,
                          const float * xs, const int8_t * xq, const uint16_t * asa, int M, int K, int N, float * out,
                          int out_stride, const float * residual, float alpha) {
    if (!vals || !scale || !off || !xq || !asa || !out || M <= 0 || K <= 0 || N <= 0 || (K % 32) != 0) {
        return false;
    }
    const int nbn = (N + 15) / 16;
    const int nbm = (M + 15) / 16;
    q.parallel_for(nd_range<1>((size_t)nbn * (size_t)nbm, 1), DenseU4Gemm{vals, scale, off, xs, xq, asa, out, residual,
                                                                          M, K, N, out_stride, K / 32, nbn, alpha});
    return true;
}

bool dense_k5_gemm_launch(sycl::queue & q, const uint8_t * vals, const uint8_t * hi, const uint16_t * scale,
                          const uint16_t * off, const float * xs, const int8_t * xq, const uint16_t * asa, int M, int K,
                          int N, float * out, int out_stride, const float * residual, float alpha) {
    if (!vals || !hi || !scale || !off || !xq || !asa || !out || M <= 0 || K <= 0 || N <= 0 || (K % 32) != 0) {
        return false;
    }
    const int nbn = (N + 15) / 16;
    const int nbm = (M + 15) / 16;
    q.parallel_for(nd_range<1>((size_t)nbn * (size_t)nbm, 1),
                   DenseK5Gemm{vals, hi, scale, off, xs, xq, asa, out, residual, M, K, N, out_stride, K / 32, nbn, alpha});
    return true;
}

bool dense_cb4_gemm_launch(sycl::queue & q, const uint8_t * idx, const uint16_t * scale, const int8_t * xq,
                           const uint16_t * asa, int M, int K, int N, float * out, int out_stride,
                           const float * residual, float alpha) {
    if (!idx || !scale || !xq || !asa || !out || M <= 0 || K <= 0 || N <= 0 || (K % 32) != 0) {
        return false;
    }
    const int nbn = (N + 15) / 16;
    const int nbm = (M + 15) / 16;
    q.parallel_for(nd_range<1>((size_t)nbn * (size_t)nbm, 1),
                   DenseCb4Gemm{idx, scale, xq, asa, out, residual, M, K, N, out_stride, K / 32, nbn, alpha});
    return true;
}

bool dense_bf16_gemm_launch(sycl::queue & q, const uint16_t * w, const float * x, int x_stride, const float * up,
                            int up_stride, int M, int K, int N, float * out, int out_stride, const float * residual,
                            float alpha) {
    if (!w || !x || !out || M <= 0 || K <= 0 || N <= 0 || (K % 16) != 0 || (x_stride % 16) != 0 ||
        (up && (up_stride % 16) != 0)) {
        return false;
    }
    const int nbn = (N + 15) / 16;
    const int nbm = (M + 15) / 16;
    const size_t nwg = (size_t)nbn * (size_t)nbm;
    q.parallel_for(nd_range<1>(nwg, 1), DenseBf16Gemm{w, x, up, out, residual, M, K, N, x_stride, up_stride,
                                                      out_stride, nbn, K / 16, alpha});
    return true;
}

bool dense_iq3s_gemm_launch(sycl::queue & q, const uint8_t * blocks, const uint32_t * lut, const int8_t * xq,
                            const uint16_t * asa, int M, int K, int N, float * out, int out_stride,
                            const float * residual, float alpha) {
    if (!blocks || !lut || !xq || !asa || !out || M <= 0 || K <= 0 || N <= 0 || (K % 256) != 0) {
        return false;
    }
    const int nbn = (N + 15) / 16;
    const int nbm = (M + 15) / 16;
    q.parallel_for(nd_range<1>((size_t)nbn * (size_t)nbm, 1),
                   DenseIq3sGemm{blocks, lut, xq, asa, out, residual, M, K, N, out_stride, K / 32, nbn, alpha});
    return true;
}

} // namespace si

#else

namespace si {
bool dense_s8_gemm_launch(sycl::queue &, const int8_t *, const uint16_t *, const uint16_t *, const float *,
                          const int8_t *, const uint16_t *, int, int, int, float *, int, const float *, float) {
    return false;
}
bool dense_q6_gemm_launch(sycl::queue &, const uint8_t *, const uint8_t *, const int8_t *, const uint16_t *,
                           const int8_t *, const uint16_t *, int, int, int, float *, int, const float *, float) {
    return false;
}
bool dense_q3_gemm_launch(sycl::queue &, const uint8_t *, const uint8_t *, const uint16_t *, const int8_t *,
                          const uint16_t *, int, int, int, float *, int, const float *, float) {
    return false;
}
bool dense_u4_gemm_launch(sycl::queue &, const uint8_t *, const uint16_t *, const uint16_t *, const float *,
                          const int8_t *, const uint16_t *, int, int, int, float *, int, const float *, float) {
    return false;
}
bool dense_k5_gemm_launch(sycl::queue &, const uint8_t *, const uint8_t *, const uint16_t *, const uint16_t *,
                          const float *, const int8_t *, const uint16_t *, int, int, int, float *, int, const float *,
                          float) {
    return false;
}
bool dense_cb4_gemm_launch(sycl::queue &, const uint8_t *, const uint16_t *, const int8_t *, const uint16_t *, int, int,
                           int, float *, int, const float *, float) {
    return false;
}
bool dense_bf16_gemm_launch(sycl::queue &, const uint16_t *, const float *, int, const float *, int, int, int, int,
                            float *, int, const float *, float) {
    return false;
}
bool dense_iq3s_gemm_launch(sycl::queue &, const uint8_t *, const uint32_t *, const int8_t *, const uint16_t *, int,
                            int, int, float *, int, const float *, float) {
    return false;
}
} // namespace si
#endif

// Raw float F13/F16/BF16 dense fallback: pure SYCL, exact f32 accumulation and
// f32 activations (weights stay bit-exact in their native representation).
#include <sycl/sycl.hpp>

namespace si {
namespace {
template <int TYPE>
struct DenseFpKernel {
    const uint8_t * w;
    const float * x;
    const float * up;
    float * out;
    const float * residual;
    int M, K, N, x_stride, up_stride, out_stride;
    float alpha;
    void operator()(sycl::item<1> it) const {
        const size_t idx = it.get_id(0);
        const int m = (int)(idx / (size_t)N);
        const int n = (int)(idx - (size_t)m * (size_t)N);
        const float * xr = x + (size_t)m * (size_t)x_stride;
        const float * ur = up ? up + (size_t)m * (size_t)up_stride : nullptr;
        const uint8_t * wr = w + (size_t)n * (size_t)K * (TYPE == 0 ? 4u : 2u);
        float acc = 0.f;
        if constexpr (TYPE == 0) {
            const float * wf = (const float *)wr;
            for (int k = 0; k < K; k++) {
                float xv = xr[k];
                if (ur) xv = (xv / (1.f + sycl::exp(-xv))) * ur[k];
                acc += wf[k] * xv;
            }
        } else if constexpr (TYPE == 1) {
            const sycl::half * wh = (const sycl::half *)wr;
            for (int k = 0; k < K; k++) {
                float xv = xr[k];
                if (ur) xv = (xv / (1.f + sycl::exp(-xv))) * ur[k];
                acc += (float)wh[k] * xv;
            }
        } else {
            const uint16_t * wb = (const uint16_t *)wr;
            for (int k = 0; k < K; k++) {
                float xv = xr[k];
                if (ur) xv = (xv / (1.f + sycl::exp(-xv))) * ur[k];
                const uint32_t bits = (uint32_t)wb[k] << 16;
                float wv;
                std::memcpy(&wv, &bits, 4);
                acc += wv * xv;
            }
        }
        float v = alpha * acc;
        if (residual) {
            v += residual[(size_t)m * (size_t)out_stride + (size_t)n];
        }
        out[(size_t)m * (size_t)out_stride + (size_t)n] = v;
    }
};

// exact IEEE f16 -> f32 bit conversion for the f32-accumulation fallback
static inline float dense_fp_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) {
            bits = sign;
        } else {
            int exp = -14;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                exp--;
            }
            m &= 0x3FFu;
            bits = sign | ((uint32_t)(exp + 127) << 23) | (m << 13);
        }
    } else if (e == 31) {
        bits = sign | 0x7F800000u | (m << 13);
    } else {
        bits = sign | ((e + 112u) << 23) | (m << 13);
    }
    return sycl::bit_cast<float>(bits);
}

template <int TYPE>
static void dense_fp_tiled_launch(sycl::queue & q, const uint8_t * w, const float * x, const float * up, float * out,
                                  const float * residual, int M, int K, int N, int x_stride, int up_stride,
                                  int out_stride, float alpha) {
    // Exact f32-accumulation SGEMM (weights converted from their native F32 /
    // F16 / BF16 representation on load, activations kept f32).  Work-group 64
    // threads (8x8) each computing an 8x8 output tile -> 64x64 block tile,
    // BK=16 padded SLM tiles.  The previous shape did one FMA per SLM load and
    // ran at 0.42 T-MAC/s; this shape reuses each SLM value 8x in each
    // dimension and holds 64 accumulator registers per thread.
    constexpr int BK = 16, BS = BK + 1, BT = 64;
    const sycl::range<2> lr(8, 8);
    const sycl::range<2> gr((size_t)((M + BT - 1) / BT) * 8, (size_t)((N + BT - 1) / BT) * 8);
    const auto nd = sycl::nd_range<2>(gr, lr);
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> sA(BT * BS, h);
        sycl::local_accessor<float, 1> sB(BT * BS, h);
        h.parallel_for(nd, [=](sycl::nd_item<2> it) {
            const int bm = (int)it.get_group(0), bn = (int)it.get_group(1);
            const int lm = (int)it.get_local_id(0), ln = (int)it.get_local_id(1);
            const int tid = lm * 8 + ln;
            const int mbase = bm * BT, nbase = bn * BT;
            float acc[8][8];
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int j = 0; j < 8; j++) acc[i][j] = 0.f;
            for (int k0 = 0; k0 < K; k0 += BK) {
                // Load A and B tiles: 4 float4 vectors per thread per tile.
#pragma unroll
                for (int v = 0; v < 4; v++) {
                    const int idx = tid + v * 64;
                    const int r = idx >> 2, k4 = (idx & 3) * 4;
                    const int kk = k0 + k4;
                    const int mr = mbase + r;
                    float av[4] = {0.f, 0.f, 0.f, 0.f};
                    if (mr < M) {
                        const float * xr = x + (size_t)mr * (size_t)x_stride + (size_t)kk;
                        const float * ur = up ? up + (size_t)mr * (size_t)up_stride + (size_t)kk : nullptr;
                        if (kk + 4 <= K) {
                            const sycl::float4 x4 = *reinterpret_cast<const sycl::float4 *>(xr);
                            av[0] = x4.x(); av[1] = x4.y(); av[2] = x4.z(); av[3] = x4.w();
                            if (ur) {
                                const sycl::float4 u4 = *reinterpret_cast<const sycl::float4 *>(ur);
                                av[0] = (av[0] / (1.f + sycl::exp(-av[0]))) * u4.x();
                                av[1] = (av[1] / (1.f + sycl::exp(-av[1]))) * u4.y();
                                av[2] = (av[2] / (1.f + sycl::exp(-av[2]))) * u4.z();
                                av[3] = (av[3] / (1.f + sycl::exp(-av[3]))) * u4.w();
                            }
                        } else {
                            for (int t = 0; t < 4; t++) {
                                if (kk + t < K) {
                                    float val = xr[t];
                                    if (ur) val = (val / (1.f + sycl::exp(-val))) * ur[t];
                                    av[t] = val;
                                }
                            }
                        }
                    }
                    sA[r * BS + k4] = av[0];
                    sA[r * BS + k4 + 1] = av[1];
                    sA[r * BS + k4 + 2] = av[2];
                    sA[r * BS + k4 + 3] = av[3];
                    const int nc = nbase + r;
                    float bv[4] = {0.f, 0.f, 0.f, 0.f};
                    if (nc < N) {
                        const uint8_t * wr = w + (size_t)nc * (size_t)K * (TYPE == 0 ? 4u : 2u);
                        if constexpr (TYPE == 0) {
                            if (kk + 4 <= K) {
                                const sycl::float4 w4 = *reinterpret_cast<const sycl::float4 *>((const float *)wr + kk);
                                bv[0] = w4.x(); bv[1] = w4.y(); bv[2] = w4.z(); bv[3] = w4.w();
                            } else {
                                for (int t = 0; t < 4; t++) if (kk + t < K) bv[t] = ((const float *)wr)[kk + t];
                            }
                        } else if constexpr (TYPE == 1) {
                            const uint16_t * wh = (const uint16_t *)wr;
                            for (int t = 0; t < 4; t++) if (kk + t < K) bv[t] = dense_fp_f16_to_f32(wh[kk + t]);
                        } else {
                            const uint16_t * wb = (const uint16_t *)wr;
                            for (int t = 0; t < 4; t++) {
                                if (kk + t < K) {
                                    const uint32_t bits = (uint32_t)wb[kk + t] << 16;
                                    std::memcpy(&bv[t], &bits, 4);
                                }
                            }
                        }
                    }
                    sB[r * BS + k4] = bv[0];
                    sB[r * BS + k4 + 1] = bv[1];
                    sB[r * BS + k4 + 2] = bv[2];
                    sB[r * BS + k4 + 3] = bv[3];
                }
                sycl::group_barrier(it.get_group());
#pragma unroll
                for (int kk = 0; kk < BK; kk++) {
                    float av[8], bv[8];
#pragma unroll
                    for (int i = 0; i < 8; i++) av[i] = sA[(lm * 8 + i) * BS + kk];
#pragma unroll
                    for (int j = 0; j < 8; j++) bv[j] = sB[(ln * 8 + j) * BS + kk];
#pragma unroll
                    for (int i = 0; i < 8; i++)
#pragma unroll
                        for (int j = 0; j < 8; j++) acc[i][j] += av[i] * bv[j];
                }
                sycl::group_barrier(it.get_group());
            }
            const int mr0 = mbase + lm * 8, nc0 = nbase + ln * 8;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const int mr = mr0 + i;
                if (mr >= M) continue;
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const int nc = nc0 + j;
                    if (nc >= N) continue;
                    float v = alpha * acc[i][j];
                    const size_t o = (size_t)mr * (size_t)out_stride + (size_t)nc;
                    if (residual) v += residual[o];
                    out[o] = v;
                }
            }
        });
    });
}
} // namespace

// Compact f32 -> BF16 activation pack (RTNE) for the native BF16 path.  The
// weight tensor itself is never touched: its raw BF16 plane is read directly.
struct DensePackBf16Kernel {
    const float * x;
    const float * up;
    uint16_t * out;
    int x_stride, up_stride, K, k4;
    void operator()(sycl::item<2> it) const {
        const int m = (int)it.get_id(0);
        const int kg = (int)it.get_id(1);
        const int k0 = kg * 4;
        const float * xr = x + (size_t)m * (size_t)x_stride;
        const float * ur = up ? up + (size_t)m * (size_t)up_stride : nullptr;
        uint16_t * orow = out + (size_t)m * (size_t)K;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int k = k0 + j;
            if (k >= K) break;
            float v = xr[k];
            if (ur) v = (v / (1.f + sycl::exp(-v))) * ur[k];
            uint32_t bits;
            std::memcpy(&bits, &v, 4);
            const uint32_t rounded = bits + 0x7FFFu + ((bits >> 16) & 1u);
            orow[k] = (uint16_t)(rounded >> 16);
        }
    }
};

bool dense_fp_gemm_launch(sycl::queue & q, uint32_t type, const void * w, const float * x, int x_stride,
                          const float * up, int up_stride, int M, int K, int N, float * out, int out_stride,
                          const float * residual, float alpha) {
    if (!w || !x || !out || M <= 0 || K <= 0 || N <= 0) {
        return false;
    }
    if (M >= 2) {
        if (type == 0) {
            dense_fp_tiled_launch<0>(q, (const uint8_t *)w, x, up, out, residual, M, K, N, x_stride, up_stride,
                                     out_stride, alpha);
        } else if (type == 1) {
            dense_fp_tiled_launch<1>(q, (const uint8_t *)w, x, up, out, residual, M, K, N, x_stride, up_stride,
                                     out_stride, alpha);
        } else if (type == 30) {
            dense_fp_tiled_launch<30>(q, (const uint8_t *)w, x, up, out, residual, M, K, N, x_stride, up_stride,
                                      out_stride, alpha);
        } else {
            return false;
        }
        return true;
    }
    const auto r = sycl::range<1>((size_t)M * (size_t)N);
    if (type == 0) {
        q.parallel_for(r, DenseFpKernel<0>{(const uint8_t *)w, x, up, out, residual, M, K, N, x_stride, up_stride,
                                           out_stride, alpha});
    } else if (type == 1) {
        q.parallel_for(r, DenseFpKernel<1>{(const uint8_t *)w, x, up, out, residual, M, K, N, x_stride, up_stride,
                                           out_stride, alpha});
    } else if (type == 30) {
        q.parallel_for(r, DenseFpKernel<30>{(const uint8_t *)w, x, up, out, residual, M, K, N, x_stride, up_stride,
                                            out_stride, alpha});
    } else {
        return false;
    }
    return true;
}

void dense_pack_bf16_launch(sycl::queue & q, const float * x, int x_stride, const float * up, int up_stride,
                            uint16_t * out, int M, int K) {
    if (!x || !out || M <= 0 || K <= 0) {
        return;
    }
    const int k4 = (K + 3) / 4;
    q.parallel_for(sycl::range<2>((size_t)M, (size_t)k4),
                   DensePackBf16Kernel{x, up, out, x_stride, up_stride, K, k4});
}

// Native Q6_K M=1 decode GEMV: one 32-lane subgroup per output row, each lane
// owns one 32-value group; reads the 0.75 B/weight packed planes and applies
// the two native per-16 scales before a subgroup sum.
struct DenseQ6GemvKernel {
    const uint8_t * lo4;
    const uint8_t * hi2;
    const int8_t * sc;
    const uint16_t * d;
    const int8_t * xq;
    const uint16_t * asa;
    float * out;
    const float * residual;
    int K, N, out_stride, ng;
    float alpha;
    void operator()(sycl::nd_item<1> it) const {
        const int n = (int)it.get_group(0);
        const int lane = (int)it.get_local_linear_id();
        const size_t kh = (size_t)K / 2, kh4 = (size_t)K / 4;
        const uint8_t * lr = lo4 + (size_t)n * kh;
        const uint8_t * hr = hi2 + (size_t)n * kh4;
        const int8_t * sr = sc + (size_t)n * (size_t)(K / 16);
        const uint16_t * dr = d + (size_t)n * (size_t)(K / 256);
        const int nblk = K / 256;
        (void)nblk;
        float acc = 0.f;
        for (int g = lane; g < ng; g += 32) {
            const float ag = ggml_half_to_float(asa[g]);
            const float dg = ggml_half_to_float(dr[g >> 3]);
            const int base = g * 32;
            float hdot[2] = {0.f, 0.f};
            for (int k = 0; k < 32; k++) {
                const int kk = base + k;
                const uint8_t lo = (lr[kk >> 1] >> ((kk & 1) * 4)) & 0xF;
                const uint8_t hi = (hr[kk >> 2] >> (2 * (kk & 3))) & 3;
                const int q = (int)(lo | (hi << 4)) - 32;
                hdot[k >> 4] += (float)q * (float)xq[kk];
            }
            acc += ag * dg * ((float)sr[2 * g] * hdot[0] + (float)sr[2 * g + 1] * hdot[1]);
        }
        const float sum = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<float>());
        if (lane == 0) {
            float v = alpha * sum;
            if (residual) {
                v += residual[(size_t)n];
            }
            out[(size_t)n] = v;
        }
    }
};

bool dense_q6_gemv_launch(sycl::queue & q, const uint8_t * lo4, const uint8_t * hi2, const int8_t * sc,
                          const uint16_t * d, const int8_t * xq, const uint16_t * asa, float * out, int out_stride,
                          const float * residual, float alpha, int K, int N) {
    if (!lo4 || !hi2 || !sc || !d || !xq || !asa || !out || K <= 0 || N <= 0 || (K % 256) != 0) {
        return false;
    }
    q.parallel_for(sycl::nd_range<1>((size_t)N * 32, 32),
                   DenseQ6GemvKernel{lo4, hi2, sc, d, xq, asa, out, residual, K, N, out_stride, K / 32, alpha});
    return true;
}
} // namespace si
