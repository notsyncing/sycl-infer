// Int8 DPAS (XMX) expert gate/up GEMM with Q4 per-32-group dequant epilogue.
// Xe2 runs the 16-column DPAS + 2D-block-load/store path; Xe-HPG (DG2) uses
// the N=8-DPAS + plain block/gather path (the 2D ops hang and N=16 DPAS is
// unsupported there: see dpas_use_2d_ops / dpas_s8_tile_n8 below).
//
// Weights live in the fused u4 bank (one plane per expert: vals [2N][K/2]
// nibbles, f16 step [ng][2N], f16 offset [ng][2N]).  The kernel expands nibbles
// to s8 in registers (no int8 bank), runs one 8x16x32 int8 DPAS per 32-group
// (K == 32 == one Q4 scale group), and applies the per-group dequant:
//   out[m,n] += asa[m,g] * ( step[n,g] * dot_i32[m,n] + offset[n,g] * xs[m,g] )  (offset carries the sign)
// The weight gather loads a full 32-byte pair of groups per row (one 64-byte
// cacheline serves two of them) because the 16-byte single-group gather wasted
// 3/4 of every line and turned the 13 GB/chunk expert read into ~126 GB/chunk.
//
// One kernel launch per layer: the host builds a flat tile table (expert, csr
// row start, padded gu row); the padded gu buffer avoids cross-expert overlap
// races, and a small fused silu-scatter maps padded rows back to pair ids.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <algorithm>
#include <map>
#include <mutex>
#include <utility>
#include <type_traits>
#include <vector>
#include "kernels.h"
#include "kernel_utils.h"
#include "device/device_profile.h"
#include "env.h"
#include "log.h"

#ifndef SI_NO_DPAS
namespace si {
using namespace si::kd;
using namespace sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
namespace xesimd = sycl::ext::intel::experimental::esimd;
namespace {
// Scalar f16->f32 bit cast used inside ESIMD kernels for per-row scales.
static inline float bc_f16_to_f32(uint16_t b) {
    sycl::half h;
    __builtin_memcpy(&h, &b, 2);
    return (float)h;
}
constexpr auto kCached = xesimd::cache_hint::cached;
constexpr auto kWriteBack = xesimd::cache_hint::write_back;

// Xe-HPG (DG2) never completes a kernel containing the experimental 2D block
// loads/stores (`config_2d_mem_access` + lsc_load_2d/lsc_store_2d, which lower
// to load_block2d/store_block2d): measured on an A770, an isolated kernel that
// only does one lsc_load_2d or one lsc_store_2d hangs until timeout, while the
// same kernel with plain block_load/block_store/lsc_gather/lsc_scatter is
// exact.  Xe2 runs the 2D path (the measured default there).  Default follows
// the card's moe.dpas_expert profile field; PF_DPAS_2D=1/0 overrides either
// way (1 on an A770 deliberately reproduces the hang).
static bool dpas_use_2d_ops(const sycl::queue &q) {
    return si::dev::profile_flag(q, "PF_DPAS_2D", si::dev::for_queue(q).moe.dpas_expert != 0);
}

// Replace lsc_load_2d<..., 32, 8, 1> for an 8-row x 32-byte int8 activation
// tile: eight aligned 32-byte block loads, assembled row-major (the DPAS A
// operand order, verified against the scalar dot on the A770).
SYCL_ESIMD_FUNCTION static inline simd<int8_t, 8 * 32> dpas_load_a_i8(const int8_t *xq, int K, int mrow,
                                                                      int k0) {
    simd<uint32_t, 64> d;
#pragma unroll
    for (int m = 0; m < 8; m++) {
        const uint32_t *p =
            reinterpret_cast<const uint32_t *>(xq + (size_t)(mrow + m) * (size_t)K + (size_t)k0);
        d.template select<8, 1>(m * 8) = block_load<uint32_t, 8>(p);
    }
    simd<int8_t, 8 * 32> t;
    t.template bit_cast_view<uint32_t>() = d;
    return t;
}

// Replace lsc_load_2d<sycl::half, 16, 8, 1>: same 8 rows x 32 bytes as
// 16-half rows, row-major for the fp16 DPAS A operand.
SYCL_ESIMD_FUNCTION static inline simd<sycl::half, 8 * 16> dpas_load_a_half(const sycl::half *xh, int K,
                                                                            int mrow, int k0) {
    simd<uint32_t, 64> d;
#pragma unroll
    for (int m = 0; m < 8; m++) {
        const uint32_t *p =
            reinterpret_cast<const uint32_t *>(xh + (size_t)(mrow + m) * (size_t)K + (size_t)k0);
        d.template select<8, 1>(m * 8) = block_load<uint32_t, 8>(p);
    }
    simd<sycl::half, 8 * 16> t;
    t.template bit_cast_view<uint32_t>() = d;
    return t;
}

template <template <bool> class K, typename... Args>
static void dpas_launch_2d(sycl::queue &q, size_t nwk, bool use2d, Args &&...args) {
    if (use2d) {
        q.parallel_for(sycl::nd_range<1>(nwk, 1), K<true>{args...});
    } else {
        q.parallel_for(sycl::nd_range<1>(nwk, 1), K<false>{args...});
    }
}

// Split a 16-column int8 DPAS B tile (dword layout [kblock 0..7][col 0..15],
// the shape every raw-K unpack builds for the Xe2 N=16 dpas) into the two
// N=8 tiles Xe-HPG requires (dword layout [kblock][col 0..7]).  DG2 does not
// support dpas ExecutionSize=16: IGC emits a single 8-wide tile and leaves the
// upper half of C zero, so the no-2D kernels issue two N=8 DPAS calls.
template <int Tile>
SYCL_ESIMD_FUNCTION static inline simd<int8_t, 8 * 32> dpas_s8_tile_n8(
        simd<uint32_t, 128> b16) {
    simd<uint32_t, 64> o;
#pragma unroll
    for (int k = 0; k < 8; k++)
        o.template select<8, 1>(k * 8) = b16.template select<8, 1>(k * 16 + Tile * 8);
    simd<int8_t, 8 * 32> t;
    t.template bit_cast_view<uint32_t>() = o;
    return t;
}

// Same split for Q6_K's fp16 B tile (dword layout [j 0..3][pair 0..1][col 0..15]).
template <int Tile>
SYCL_ESIMD_FUNCTION static inline simd<sycl::half, 8 * 16> dpas_half_tile_n8(
        simd<uint32_t, 128> b16) {
    simd<uint32_t, 64> o;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        o.template select<8, 1>(j * 16) = b16.template select<8, 1>(j * 32 + Tile * 8);
        o.template select<8, 1>(j * 16 + 8) = b16.template select<8, 1>(j * 32 + 16 + Tile * 8);
    }
    simd<sycl::half, 8 * 16> t;
    t.template bit_cast_view<uint32_t>() = o;
    return t;
}

SYCL_ESIMD_FUNCTION static inline void dpas_scatter8(float *p, const simd<float, 8> &v) {
    xesimd::lsc_scatter<float, 8, xesimd::lsc_data_size::u32, xesimd::cache_hint::none,
        xesimd::cache_hint::none, 1, uint32_t>(p, 0u, v);
}

struct AsaToF32 {
    const uint16_t *src;
    float *dst;
    int n;
    void operator()(sycl::id<1> i) const {
        const size_t k = i[0];
        if ((int)k >= n) return;
        dst[k] = (float)reinterpret_cast<const sycl::half *>(src)[k];
    }
};

template <bool Use2D>
struct DpasLayer {
    const uint8_t *bank_g;
    const int32_t *tile_e;
    const int32_t *tile_csr;
    const int32_t *tile_gu;
    const int8_t *xq;
    const float *asa;
    const float *xs;
    float *gu_pad;
    size_t gp, vb, sb;
    int K, N2, ng, rows_total, gu_rows_total, nblocks;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
      if constexpr (Use2D) {
        const int gid = (int)it.get_group(0);
        const int tile = gid / nblocks, nb = gid % nblocks;
        const int e = tile_e[tile];
        const int mrow = tile_csr[tile];
        const int yrow = tile_gu[tile];
        const int nbase = nb * 32;
        const uint8_t *wplane = bank_g + (size_t)e * gp;
        const sycl::half *scp = reinterpret_cast<const sycl::half *>(wplane + vb);
        const sycl::half *ofp = reinterpret_cast<const sycl::half *>(wplane + vb + sb);
        simd<float, 16> acc[2][8];
        #pragma unroll
        for (int t = 0; t < 2; t++)
            #pragma unroll
            for (int m = 0; m < 8; m++) acc[t][m] = simd<float, 16>(0.f);
        for (int g = 0; g < ng;) {
            const int gp2 = g + 1;
            const bool pairg = gp2 < ng;
            // load asa/xs for 8 rows of group g (and gp2) ONCE, shared by both t
            simd<uint32_t, 8> off8;
            #pragma unroll
            for (int m = 0; m < 8; m++)
                off8[m] = (uint32_t)(((size_t)(mrow + m) * (size_t)ng + (size_t)g) * 4u);
            simd<uint32_t, 8> ag = xesimd::lsc_gather<uint32_t, 1, xesimd::lsc_data_size::u32,
                                                       kCached, kCached, 8, uint32_t>(
                (const uint32_t *)asa, off8);
            simd<uint32_t, 8> xg = xesimd::lsc_gather<uint32_t, 1, xesimd::lsc_data_size::u32,
                                                       kCached, kCached, 8, uint32_t>(
                (const uint32_t *)xs, off8);
            simd<float, 8> a8g, x8g;
            a8g.template bit_cast_view<uint32_t>() = ag;
            x8g.template bit_cast_view<uint32_t>() = xg;
            simd<float, 8> a8n, x8n;
            if (pairg) {
                simd<uint32_t, 8> off8b;
                #pragma unroll
                for (int m = 0; m < 8; m++)
                    off8b[m] = (uint32_t)(((size_t)(mrow + m) * (size_t)ng + (size_t)gp2) * 4u);
                simd<uint32_t, 8> agb = xesimd::lsc_gather<uint32_t, 1, xesimd::lsc_data_size::u32,
                                                            kCached, kCached, 8, uint32_t>(
                    (const uint32_t *)asa, off8b);
                simd<uint32_t, 8> xgb = xesimd::lsc_gather<uint32_t, 1, xesimd::lsc_data_size::u32,
                                                            kCached, kCached, 8, uint32_t>(
                    (const uint32_t *)xs, off8b);
                a8n.template bit_cast_view<uint32_t>() = agb;
                x8n.template bit_cast_view<uint32_t>() = xgb;
            }
            #pragma unroll
            for (int t = 0; t < 2; t++) {
                const int n0 = nbase + t * 16;
                simd<uint32_t, 8 * 16> raw8;
                simd<uint32_t, 16> boff;
                #pragma unroll
                for (int n = 0; n < 16; n++)
                    boff[n] = (uint32_t)(((size_t)(n0 + n) * (size_t)(K / 2)) + (size_t)g * 16u);
                if (pairg) {
                    raw8 = xesimd::lsc_gather<uint32_t, 8, xesimd::lsc_data_size::u32, kCached, kCached, 16,
                                              uint32_t>((const uint32_t *)wplane, boff);
                } else {
                    simd<uint32_t, 4 * 16> raw4 = xesimd::lsc_gather<uint32_t, 4, xesimd::lsc_data_size::u32,
                                                                      kCached, kCached, 16, uint32_t>(
                        (const uint32_t *)wplane, boff);
                    raw8.template select<4 * 16, 1>(0) = raw4;
                }
                // group g
                {
                    const int k0 = g * 32;
                    simd<int8_t, 8 * 32> a_tile;
                    if constexpr (Use2D) {
                        xesimd::config_2d_mem_access<int8_t, 32, 8, 1> payA(
                            xq, (uint32_t)K - 1u, (uint32_t)rows_total - 1u, (uint32_t)K - 1u, k0, mrow);
                        a_tile = xesimd::lsc_load_2d<
                            int8_t, 32, 8, 1, false, false, kCached, kCached>(payA);
                    } else {
                        a_tile = dpas_load_a_i8(xq, K, mrow, k0);
                    }
                    simd<uint32_t, 4 * 16> wg = raw8.template select<4 * 16, 1>(0);
                    simd<uint8_t, 4 * 16 * 4> b_tile;
                    b_tile.template bit_cast_view<uint32_t>() = wg;
                    simd<int32_t, 8 * 16> dot = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, int8_t,
                        sycl::ext::intel::esimd::xmx::dpas_argument_type::u4,
                        sycl::ext::intel::esimd::xmx::dpas_argument_type::s8>(
                        simd<int32_t, 8 * 16>(0), b_tile, a_tile);
                    simd<sycl::half, 16> sh = block_load<sycl::half, 16>(scp + (size_t)g * (size_t)N2 + (size_t)n0);
                    simd<sycl::half, 16> oh = block_load<sycl::half, 16>(ofp + (size_t)g * (size_t)N2 + (size_t)n0);
                    simd<float, 16> sv = convert<float>(sh);
                    simd<float, 16> ov = convert<float>(oh);
                    #pragma unroll
                    for (int m = 0; m < 8; m++) {
                        simd<int32_t, 16> dr = dot.template select<16, 1>(m * 16);
                        simd<float, 16> df = convert<float>(dr);
                        simd<float, 16> term = sv * df + ov * (float)x8g[m];
                        acc[t][m] += (float)a8g[m] * term;
                    }
                }
                if (pairg) {
                    const int k0 = gp2 * 32;
                    simd<int8_t, 8 * 32> a_tile;
                    if constexpr (Use2D) {
                        xesimd::config_2d_mem_access<int8_t, 32, 8, 1> payA(
                            xq, (uint32_t)K - 1u, (uint32_t)rows_total - 1u, (uint32_t)K - 1u, k0, mrow);
                        a_tile = xesimd::lsc_load_2d<
                            int8_t, 32, 8, 1, false, false, kCached, kCached>(payA);
                    } else {
                        a_tile = dpas_load_a_i8(xq, K, mrow, k0);
                    }
                    simd<uint32_t, 4 * 16> wg = raw8.template select<4 * 16, 1>(4 * 16);
                    simd<uint8_t, 4 * 16 * 4> b_tile;
                    b_tile.template bit_cast_view<uint32_t>() = wg;
                    simd<int32_t, 8 * 16> dot = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, int8_t,
                        sycl::ext::intel::esimd::xmx::dpas_argument_type::u4,
                        sycl::ext::intel::esimd::xmx::dpas_argument_type::s8>(
                        simd<int32_t, 8 * 16>(0), b_tile, a_tile);
                    simd<sycl::half, 16> sh = block_load<sycl::half, 16>(scp + (size_t)gp2 * (size_t)N2 + (size_t)n0);
                    simd<sycl::half, 16> oh = block_load<sycl::half, 16>(ofp + (size_t)gp2 * (size_t)N2 + (size_t)n0);
                    simd<float, 16> sv = convert<float>(sh);
                    simd<float, 16> ov = convert<float>(oh);
                    #pragma unroll
                    for (int m = 0; m < 8; m++) {
                        simd<int32_t, 16> dr = dot.template select<16, 1>(m * 16);
                        simd<float, 16> df = convert<float>(dr);
                        simd<float, 16> term = sv * df + ov * (float)x8n[m];
                        acc[t][m] += (float)a8n[m] * term;
                    }
                }
            }
            g += pairg ? 2 : 1;
        }
        #pragma unroll
        for (int t = 0; t < 2; t++) {
            const int n0 = nbase + t * 16;
            simd<float, 8 * 16> outv;
            #pragma unroll
            for (int m = 0; m < 8; m++) outv.template select<16, 1>(m * 16) = acc[t][m];
            xesimd::lsc_store_2d<float, 16, 8, kWriteBack, kWriteBack>(
                gu_pad, (uint32_t)N2 * 4u - 1u, (uint32_t)gu_rows_total - 1u, (uint32_t)N2 * 4u - 1u,
                (uint32_t)n0, (uint32_t)yrow, outv);
        }
      } else {
        const int gid = (int)it.get_group(0);
        const int tile = gid / nblocks, nb = gid % nblocks;
        const int e = tile_e[tile];
        const int mrow = tile_csr[tile];
        const int yrow = tile_gu[tile];
        const int nbase = nb * 32;
        const uint8_t *wplane = bank_g + (size_t)e * gp;
        const sycl::half *scp = reinterpret_cast<const sycl::half *>(wplane + vb);
        const sycl::half *ofp = reinterpret_cast<const sycl::half *>(wplane + vb + sb);
        simd<float, 8> acc[4][8];
#pragma unroll
        for (int q = 0; q < 4; q++)
#pragma unroll
            for (int m = 0; m < 8; m++) acc[q][m] = simd<float, 8>(0.f);
        int g = 0;
        for (; g + 1 < ng; g += 2) {
            const int g0 = g, g1 = g + 1;
            simd<int8_t, 8 * 32> a0 = dpas_load_a_i8(xq, K, mrow, g0 * 32);
            simd<int8_t, 8 * 32> a1 = dpas_load_a_i8(xq, K, mrow, g1 * 32);
            simd<float, 8> a8a, x8a, a8b, x8b;
            {
                simd<uint32_t, 8> off8;
#pragma unroll
                for (int m = 0; m < 8; m++)
                    off8[m] = (uint32_t)(((size_t)(mrow + m) * (size_t)ng + (size_t)g0) * 4u);
                simd<uint32_t, 8> ag = xesimd::lsc_gather<uint32_t, 1, xesimd::lsc_data_size::u32,
                    kCached, kCached, 8, uint32_t>((const uint32_t *)asa, off8);
                simd<uint32_t, 8> xg = xesimd::lsc_gather<uint32_t, 1, xesimd::lsc_data_size::u32,
                    kCached, kCached, 8, uint32_t>((const uint32_t *)xs, off8);
                a8a.template bit_cast_view<uint32_t>() = ag;
                x8a.template bit_cast_view<uint32_t>() = xg;
            }
            {
                simd<uint32_t, 8> off8;
#pragma unroll
                for (int m = 0; m < 8; m++)
                    off8[m] = (uint32_t)(((size_t)(mrow + m) * (size_t)ng + (size_t)g1) * 4u);
                simd<uint32_t, 8> ag = xesimd::lsc_gather<uint32_t, 1, xesimd::lsc_data_size::u32,
                    kCached, kCached, 8, uint32_t>((const uint32_t *)asa, off8);
                simd<uint32_t, 8> xg = xesimd::lsc_gather<uint32_t, 1, xesimd::lsc_data_size::u32,
                    kCached, kCached, 8, uint32_t>((const uint32_t *)xs, off8);
                a8b.template bit_cast_view<uint32_t>() = ag;
                x8b.template bit_cast_view<uint32_t>() = xg;
            }
#pragma unroll
            for (int t = 0; t < 2; t++) {
#pragma unroll
                for (int s = 0; s < 2; s++) {
                    const int n0 = nbase + t * 16 + s * 8;
                    simd<uint32_t, 8> boff;
#pragma unroll
                    for (int nn = 0; nn < 8; nn++)
                        boff[nn] = (uint32_t)(((size_t)(n0 + nn) * (size_t)(K / 2)) + (size_t)g0 * 16u);
                    simd<uint32_t, 64> raw = xesimd::lsc_gather<uint32_t, 8, xesimd::lsc_data_size::u32,
                        kCached, kCached, 8, uint32_t>((const uint32_t *)wplane, boff);
                    simd<uint32_t, 32> wgv = raw.template select<32, 1>(0);
                    simd<uint32_t, 32> wnv = raw.template select<32, 1>(32);
                    simd<uint8_t, 4 * 8 * 4> bg, bn;
                    bg.template bit_cast_view<uint32_t>() = wgv;
                    bn.template bit_cast_view<uint32_t>() = wnv;
                    {
                        simd<sycl::half, 8> sh = block_load<sycl::half, 8>(
                            scp + (size_t)g0 * (size_t)N2 + (size_t)n0);
                        simd<sycl::half, 8> oh = block_load<sycl::half, 8>(
                            ofp + (size_t)g0 * (size_t)N2 + (size_t)n0);
                        simd<float, 8> sv = convert<float>(sh);
                        simd<float, 8> ov = convert<float>(oh);
                        simd<int32_t, 8 * 8> dg = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, int8_t,
                            sycl::ext::intel::esimd::xmx::dpas_argument_type::u4,
                            sycl::ext::intel::esimd::xmx::dpas_argument_type::s8>(
                            simd<int32_t, 8 * 8>(0), bg, a0);
#pragma unroll
                        for (int m = 0; m < 8; m++) {
                            simd<int32_t, 8> i0 = dg.template select<8, 1>(m * 8);
                            simd<float, 8> term = sv * convert<float>(i0) + ov * (float)x8a[m];
                            acc[t * 2 + s][m] += (float)a8a[m] * term;
                        }
                    }
                    {
                        simd<sycl::half, 8> sh = block_load<sycl::half, 8>(
                            scp + (size_t)g1 * (size_t)N2 + (size_t)n0);
                        simd<sycl::half, 8> oh = block_load<sycl::half, 8>(
                            ofp + (size_t)g1 * (size_t)N2 + (size_t)n0);
                        simd<float, 8> sv = convert<float>(sh);
                        simd<float, 8> ov = convert<float>(oh);
                        simd<int32_t, 8 * 8> dn = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, int8_t,
                            sycl::ext::intel::esimd::xmx::dpas_argument_type::u4,
                            sycl::ext::intel::esimd::xmx::dpas_argument_type::s8>(
                            simd<int32_t, 8 * 8>(0), bn, a1);
#pragma unroll
                        for (int m = 0; m < 8; m++) {
                            simd<int32_t, 8> i1 = dn.template select<8, 1>(m * 8);
                            simd<float, 8> term = sv * convert<float>(i1) + ov * (float)x8b[m];
                            acc[t * 2 + s][m] += (float)a8b[m] * term;
                        }
                    }
                }
            }
        }
        if (g < ng) {
            const int g0 = g;
            simd<int8_t, 8 * 32> a0 = dpas_load_a_i8(xq, K, mrow, g0 * 32);
            simd<float, 8> a8a, x8a;
            {
                simd<uint32_t, 8> off8;
#pragma unroll
                for (int m = 0; m < 8; m++)
                    off8[m] = (uint32_t)(((size_t)(mrow + m) * (size_t)ng + (size_t)g0) * 4u);
                simd<uint32_t, 8> ag = xesimd::lsc_gather<uint32_t, 1, xesimd::lsc_data_size::u32,
                    kCached, kCached, 8, uint32_t>((const uint32_t *)asa, off8);
                simd<uint32_t, 8> xg = xesimd::lsc_gather<uint32_t, 1, xesimd::lsc_data_size::u32,
                    kCached, kCached, 8, uint32_t>((const uint32_t *)xs, off8);
                a8a.template bit_cast_view<uint32_t>() = ag;
                x8a.template bit_cast_view<uint32_t>() = xg;
            }
#pragma unroll
            for (int t = 0; t < 2; t++) {
#pragma unroll
                for (int s = 0; s < 2; s++) {
                    const int n0 = nbase + t * 16 + s * 8;
                    simd<uint32_t, 8> boff;
#pragma unroll
                    for (int nn = 0; nn < 8; nn++)
                        boff[nn] = (uint32_t)(((size_t)(n0 + nn) * (size_t)(K / 2)) + (size_t)g0 * 16u);
                    simd<uint32_t, 32> wgv = xesimd::lsc_gather<uint32_t, 4, xesimd::lsc_data_size::u32,
                        kCached, kCached, 8, uint32_t>((const uint32_t *)wplane, boff);
                    simd<uint8_t, 4 * 8 * 4> bg;
                    bg.template bit_cast_view<uint32_t>() = wgv;
                    simd<sycl::half, 8> sh = block_load<sycl::half, 8>(
                        scp + (size_t)g0 * (size_t)N2 + (size_t)n0);
                    simd<sycl::half, 8> oh = block_load<sycl::half, 8>(
                        ofp + (size_t)g0 * (size_t)N2 + (size_t)n0);
                    simd<float, 8> sv = convert<float>(sh);
                    simd<float, 8> ov = convert<float>(oh);
                    simd<int32_t, 8 * 8> dg = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, int8_t,
                        sycl::ext::intel::esimd::xmx::dpas_argument_type::u4,
                        sycl::ext::intel::esimd::xmx::dpas_argument_type::s8>(
                        simd<int32_t, 8 * 8>(0), bg, a0);
#pragma unroll
                    for (int m = 0; m < 8; m++) {
                        simd<int32_t, 8> i0 = dg.template select<8, 1>(m * 8);
                        simd<float, 8> term = sv * convert<float>(i0) + ov * (float)x8a[m];
                        acc[t * 2 + s][m] += (float)a8a[m] * term;
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < 2; t++)
#pragma unroll
            for (int s = 0; s < 2; s++) {
                const int n0 = nbase + t * 16 + s * 8;
#pragma unroll
                for (int m = 0; m < 8; m++)
                    block_store<float, 8>(
                        gu_pad + (size_t)(yrow + m) * (size_t)N2 + (size_t)n0, acc[t * 2 + s][m]);
            }
      }
    }
};

struct SiluScatterPad {
    const float *gu_pad;
    const int32_t *pad_csr;
    const int32_t *pair;
    float *h;
    int N, h_stride;
    void operator()(sycl::id<1> i) const {
        const size_t x = i[0];
        const int r = (int)(x / (size_t)N);
        const int c = (int)(x - (size_t)r * (size_t)N);
        const int csr = pad_csr[r];
        if (csr < 0) {
            return;
        }
        const int pid = pair[csr];
        const int n2 = 2 * N;
        h[(size_t)pid * (size_t)h_stride + (size_t)c] =
            silu_f(gu_pad[(size_t)r * (size_t)n2 + (size_t)c]) *
            gu_pad[(size_t)r * (size_t)n2 + (size_t)N + (size_t)c];
    }
};

struct dpas_buffer {
    void *p = nullptr;
    size_t bytes = 0;
    void *ensure(sycl::queue &q, size_t need) {
        if (bytes < need) {
            if (p) {
                sycl::free(p, q);
                p = nullptr;
            }
            p = sycl::malloc_device(need, q);
            bytes = p ? need : 0;
        }
        return p;
    }
    void release(sycl::queue &q) {
        if (p) {
            sycl::free(p, q);
        }
        p = nullptr;
        bytes = 0;
    }
};

struct LayerBufs {
    dpas_buffer tiles;
    dpas_buffer gu;
    dpas_buffer asa_f;
    dpas_buffer csr_xq;
    dpas_buffer csr_asa;
    dpas_buffer csr_xs;
    dpas_buffer csr_corr;
    dpas_buffer q6_xh;
    dpas_buffer dn_xs;
    dpas_buffer gu_tmp;
    dpas_buffer cb4_q8;
    dpas_buffer cb4_asa;

    void release(sycl::queue &q) {
        tiles.release(q);
        gu.release(q);
        asa_f.release(q);
        csr_xq.release(q);
        csr_asa.release(q);
        csr_xs.release(q);
        csr_corr.release(q);
        q6_xh.release(q);
        dn_xs.release(q);
        gu_tmp.release(q);
        cb4_q8.release(q);
        cb4_asa.release(q);
    }
};

// Per-queue scratch is keyed by the queue object's address and protected by a
// mutex because two engines can hold different queues in one process.  The
// entry is erased by moe_dpas_release(q) before that queue is destroyed so a
// later queue reusing the same address cannot alias stale allocations.
std::mutex &dpas_scratch_mutex() {
    static std::mutex m;
    return m;
}

std::map<const sycl::queue *, LayerBufs> &dpas_scratch_map() {
    static std::map<const sycl::queue *, LayerBufs> m;
    return m;
}

template <typename Prepare>
static bool dpas_scratch_acquire(sycl::queue &q, LayerBufs &out, Prepare &&prepare) {
    std::lock_guard<std::mutex> lk(dpas_scratch_mutex());
    LayerBufs &bufs = dpas_scratch_map()[&q];
    if (!prepare(bufs, q)) {
        return false;
    }
    out = bufs;
    return true;
}

// Shared gate/up tile table: one tile per row_tile CSR rows (8 for the int8
// u4 layer, 16 for cb4) of an active expert, sorted by CSR row start, plus the
// padded CSR row map the silu scatter reads back.
enum class dpas_tile_key { expert, plane_offset };

struct dpas_tile_plan {
    std::vector<int32_t> tile_e; // expert id, or bank plane offset for cb4
    std::vector<int32_t> tile_csr;
    std::vector<int32_t> tile_gu;
    std::vector<int32_t> pad_csr;
    int gu_rows = 0;
    size_t active_experts = 0;

    size_t ntiles() const { return tile_e.size(); }
    size_t ints() const { return 3 * tile_e.size() + (size_t)gu_rows; }
};

static bool dpas_build_tile_plan(const int32_t *active_h, const int32_t *off_h, int nact_h,
                                 int row_tile, dpas_tile_key key, size_t gp, dpas_tile_plan &plan) {
    plan = dpas_tile_plan{};
    std::vector<std::pair<int, int>> ex;
    ex.reserve((size_t)nact_h);
    for (int ia = 0; ia < nact_h; ia++) {
        const int e = active_h[ia];
        const int p0 = off_h[e];
        const int pe = off_h[e + 1] - p0;
        if (pe > 0) {
            ex.emplace_back(p0, e);
        }
    }
    if (ex.empty()) {
        return false;
    }
    std::sort(ex.begin(), ex.end());
    plan.active_experts = ex.size();
    for (auto &qe : ex) {
        const int p0 = qe.first;
        const int e = qe.second;
        const int pe = off_h[e + 1] - p0;
        const int rts = (pe + row_tile - 1) / row_tile;
        const int32_t key_val =
            key == dpas_tile_key::expert ? (int32_t)e : (int32_t)((size_t)e * gp);
        for (int rt = 0; rt < rts; rt++) {
            plan.tile_e.push_back(key_val);
            plan.tile_csr.push_back(p0 + rt * row_tile);
            plan.tile_gu.push_back(plan.gu_rows);
            for (int j = 0; j < row_tile; j++) {
                plan.pad_csr.push_back(j < pe - rt * row_tile ? p0 + rt * row_tile + j : -1);
            }
            plan.gu_rows += row_tile;
        }
    }
    return true;
}

static void dpas_upload_tile_plan(sycl::queue &q, const dpas_tile_plan &plan, int32_t *dt) {
    const size_t nt = plan.ntiles();
    std::vector<int32_t> host(plan.ints());
    std::copy(plan.tile_e.begin(), plan.tile_e.end(), host.begin());
    std::copy(plan.tile_csr.begin(), plan.tile_csr.end(), host.begin() + nt);
    std::copy(plan.tile_gu.begin(), plan.tile_gu.end(), host.begin() + 2 * nt);
    std::copy(plan.pad_csr.begin(), plan.pad_csr.end(), host.begin() + 3 * nt);
    q.memcpy(dt, host.data(), host.size() * sizeof(int32_t));
}

struct dpas_tile_bufs {
    int32_t *dt = nullptr;
    float *dgu = nullptr;
};

static bool dpas_acquire_tile_plan(sycl::queue &q, const dpas_tile_plan &plan, int N2,
                                   dpas_tile_bufs &out) {
    const size_t tbytes = plan.ints() * sizeof(int32_t);
    const size_t gu_bytes = (size_t)plan.gu_rows * (size_t)N2 * sizeof(float);
    LayerBufs snap;
    if (!dpas_scratch_acquire(q, snap, [&](LayerBufs &b, sycl::queue &qq) {
            if (!b.tiles.ensure(qq, tbytes)) {
                return false;
            }
            if (!b.gu.ensure(qq, gu_bytes)) {
                return false;
            }
            return true;
        })) {
        return false;
    }
    out.dt = (int32_t *)snap.tiles.p;
    out.dgu = (float *)snap.gu.p;
    return out.dt && out.dgu;
}

struct dpas_u4_csr_bufs {
    float *dasa = nullptr;
    int8_t *cq = nullptr;
    uint16_t *ca = nullptr;
    float *cx = nullptr;
    uint16_t *cc = nullptr;
};

// CSR-order activation buffers owned by the u4 gate/up launcher (the engine's
// moe_act buffers are not allocated on the full-u4 path).
static bool dpas_acquire_u4_csr(sycl::queue &q, size_t rows_total, int K, int ng,
                                dpas_u4_csr_bufs &out) {
    const size_t asa_elems = rows_total * (size_t)ng;
    LayerBufs snap;
    if (!dpas_scratch_acquire(q, snap, [&](LayerBufs &b, sycl::queue &qq) {
            if (!b.asa_f.ensure(qq, asa_elems * sizeof(float))) {
                return false;
            }
            if (!b.csr_xq.ensure(qq, rows_total * (size_t)K)) {
                return false;
            }
            if (!b.csr_asa.ensure(qq, rows_total * (size_t)ng * 2)) {
                return false;
            }
            if (!b.csr_xs.ensure(qq, rows_total * (size_t)ng * sizeof(float))) {
                return false;
            }
            if (!b.csr_corr.ensure(qq, rows_total * (size_t)ng * 2)) {
                return false;
            }
            return true;
        })) {
        return false;
    }
    out.dasa = (float *)snap.asa_f.p;
    out.cq = (int8_t *)snap.csr_xq.p;
    out.ca = (uint16_t *)snap.csr_asa.p;
    out.cx = (float *)snap.csr_xs.p;
    out.cc = (uint16_t *)snap.csr_corr.p;
    return out.dasa && out.cq && out.ca && out.cx && out.cc;
}

struct dpas_q6_act_bufs {
    sycl::half *xh = nullptr;
    float *xsum = nullptr;
};

static bool dpas_acquire_q6_act(sycl::queue &q, size_t rows_total, int K, int ng,
                                dpas_q6_act_bufs &out) {
    LayerBufs snap;
    if (!dpas_scratch_acquire(q, snap, [&](LayerBufs &b, sycl::queue &qq) {
            if (!b.q6_xh.ensure(qq, rows_total * (size_t)K * sizeof(sycl::half))) {
                return false;
            }
            if (!b.dn_xs.ensure(qq, rows_total * (size_t)ng * sizeof(float))) {
                return false;
            }
            return true;
        })) {
        return false;
    }
    out.xh = (sycl::half *)snap.q6_xh.p;
    out.xsum = (float *)snap.dn_xs.p;
    return out.xh && out.xsum;
}

struct dpas_csr_i8_view {
    int8_t *cq = nullptr;
    uint16_t *ca = nullptr;
    float *cx = nullptr;
};

static bool dpas_prepare_csr_i8(sycl::queue &q, size_t rows_total, int K, int ng, bool with_xsum,
                                dpas_csr_i8_view &out) {
    LayerBufs snap;
    if (!dpas_scratch_acquire(q, snap, [&](LayerBufs &b, sycl::queue &qq) {
            if (!b.cb4_q8.ensure(qq, rows_total * (size_t)K)) {
                return false;
            }
            if (!b.cb4_asa.ensure(qq, rows_total * (size_t)ng * sizeof(uint16_t))) {
                return false;
            }
            if (with_xsum && !b.dn_xs.ensure(qq, rows_total * (size_t)ng * sizeof(float))) {
                return false;
            }
            return true;
        })) {
        return false;
    }
    out.cq = (int8_t *)snap.cb4_q8.p;
    out.ca = (uint16_t *)snap.cb4_asa.p;
    out.cx = with_xsum ? (float *)snap.dn_xs.p : nullptr;
    return out.cq && out.ca && (!with_xsum || out.cx);
}

static bool dpas_acquire_gu_tmp(sycl::queue &q, size_t bytes, float *&out) {
    LayerBufs snap;
    if (!dpas_scratch_acquire(q, snap, [&](LayerBufs &b, sycl::queue &qq) {
            return b.gu_tmp.ensure(qq, bytes) != nullptr;
        })) {
        return false;
    }
    out = (float *)snap.gu_tmp.p;
    return out != nullptr;
}

inline constexpr int8_t kIq4Lut[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                       1,    13,   25,  38,  53,  69,  89,  113};

// Expand each active expert's cb4 index plane (interleaved nibbles) to an s8
// weight plane [N2][K] (row-major, k inner).  Scales/offs stay in the original
// bank planes (off = 0 for IQ4_XS).
struct ExpandCb4 {
    const uint8_t *bank;
    const int32_t *poff;
    int8_t *dst;
    int K, N2, per, chunk; // chunk divides k2 = K/2
    void operator()(sycl::id<1> id) const {
        const size_t idx = id[0];
        const size_t chunks = (size_t)per / (size_t)chunk;
        const size_t li = idx / chunks;
        const size_t rem0 = (idx - li * chunks) * (size_t)chunk;
        const size_t k2 = (size_t)K / 2;
        const size_t n2 = rem0 / k2;
        const size_t b20 = rem0 - n2 * k2;
        const uint8_t *src = bank + (size_t)poff[li] + rem0;
        int8_t *o = dst + li * (size_t)N2 * (size_t)K + n2 * (size_t)K + 2 * b20;
        for (int c = 0; c < chunk; c++) {
            const uint8_t byte = src[c];
            o[2 * c] = kIq4Lut[byte & 0xFu];
            o[2 * c + 1] = kIq4Lut[(byte >> 4) & 0xFu];
        }
    }
};

// cb4 DPAS layer: weights come from the expanded s8 buffer (row stride K);
// scale/off come from the original fused bank plane (off = 0).
template <bool Use2D>
struct DpasLayerCb4 {
    const uint8_t *bank_g;
    const int8_t *exp_w;
    const int32_t *tile_li;
    const int32_t *tile_poff;
    const int32_t *tile_csr;
    const int32_t *tile_gu;
    const int8_t *xq;
    const float *asa;
    const float *xs;
    float *gu_pad;
    size_t vb, sb;
    int K, N2, ng, rows_total, gu_rows_total, nblocks;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int gid = (int)it.get_group(0);
        const int tile = gid / nblocks, nb = gid % nblocks;
        const int li = tile_li[tile];
        const int poff = tile_poff[tile];
        const int mrow = tile_csr[tile];
        const int yrow = tile_gu[tile];
        const int nbase = nb * 32;
        const int8_t *wbase = exp_w + (size_t)li * (size_t)N2 * (size_t)K;
        const uint8_t *plane = bank_g + (size_t)poff;
        const sycl::half *scp = reinterpret_cast<const sycl::half *>(plane + vb);
        const sycl::half *ofp = reinterpret_cast<const sycl::half *>(plane + vb + sb);
        simd<float, 16> acc[2][8];
        #pragma unroll
        for (int t = 0; t < 2; t++)
            #pragma unroll
            for (int m = 0; m < 8; m++) acc[t][m] = simd<float, 16>(0.f);
        for (int g = 0; g < ng; g++) {
            const int k0 = g * 32;
            simd<int8_t, 8 * 32> a_tile;
            if constexpr (Use2D) {
                xesimd::config_2d_mem_access<int8_t, 32, 8, 1> payA(
                    xq, (uint32_t)K - 1u, (uint32_t)rows_total - 1u, (uint32_t)K - 1u, k0, mrow);
                a_tile = xesimd::lsc_load_2d<
                    int8_t, 32, 8, 1, false, false, kCached, kCached>(payA);
            } else {
                a_tile = dpas_load_a_i8(xq, K, mrow, k0);
            }
            simd<uint32_t, 8> off8;
            #pragma unroll
            for (int m = 0; m < 8; m++)
                off8[m] = (uint32_t)(((size_t)(mrow + m) * (size_t)ng + (size_t)g) * 4u);
            simd<uint32_t, 8> ag = xesimd::lsc_gather<uint32_t, 1, xesimd::lsc_data_size::u32, kCached, kCached,
                                                       8, uint32_t>((const uint32_t *)asa, off8);
            simd<uint32_t, 8> xg = xesimd::lsc_gather<uint32_t, 1, xesimd::lsc_data_size::u32, kCached, kCached,
                                                       8, uint32_t>((const uint32_t *)xs, off8);
            simd<float, 8> a8, x8;
            a8.template bit_cast_view<uint32_t>() = ag;
            x8.template bit_cast_view<uint32_t>() = xg;
            #pragma unroll
            for (int t = 0; t < 2; t++) {
                const int n0 = nbase + t * 16;
                simd<uint32_t, 16> boff;
                #pragma unroll
                for (int n = 0; n < 16; n++)
                    boff[n] = (uint32_t)(((size_t)(n0 + n) * (size_t)K) + (size_t)k0);
                simd<uint32_t, 8 * 16> raw = xesimd::lsc_gather<uint32_t, 8, xesimd::lsc_data_size::u32,
                                                                 kCached, kCached, 16, uint32_t>(
                    (const uint32_t *)wbase, boff);
                simd<int8_t, 8 * 16 * 4> b_tile;
                b_tile.template bit_cast_view<uint32_t>() = raw;
                simd<int32_t, 8 * 16> dot = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                    simd<int32_t, 8 * 16>(0), b_tile, a_tile);
                simd<sycl::half, 16> sh = block_load<sycl::half, 16>(scp + (size_t)g * (size_t)N2 + (size_t)n0);
                simd<sycl::half, 16> oh = block_load<sycl::half, 16>(ofp + (size_t)g * (size_t)N2 + (size_t)n0);
                simd<float, 16> sv = convert<float>(sh);
                simd<float, 16> ov = convert<float>(oh);
                #pragma unroll
                for (int m = 0; m < 8; m++) {
                    simd<int32_t, 16> dr = dot.template select<16, 1>(m * 16);
                    simd<float, 16> df = convert<float>(dr);
                    simd<float, 16> term = sv * df + ov * (float)x8[m];
                    acc[t][m] += (float)a8[m] * term;
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < 2; t++) {
            const int n0 = nbase + t * 16;
            if constexpr (Use2D) {
                simd<float, 8 * 16> outv;
                #pragma unroll
                for (int m = 0; m < 8; m++) outv.template select<16, 1>(m * 16) = acc[t][m];
                xesimd::lsc_store_2d<float, 16, 8, kWriteBack, kWriteBack>(
                    gu_pad, (uint32_t)N2 * 4u - 1u, (uint32_t)gu_rows_total - 1u, (uint32_t)N2 * 4u - 1u,
                    (uint32_t)n0, (uint32_t)yrow, outv);
            } else {
                #pragma unroll
                for (int m = 0; m < 8; m++)
                    block_store<float, 16>(
                        gu_pad + (size_t)(yrow + m) * (size_t)N2 + (size_t)n0, acc[t][m]);
            }
        }
    }
};

// Q6_K down (fp16 DPAS, Xe2).  The routed down projection's layers are Q6_K on
// qwen4exp-35B (layers 32..39), where the fp32-lane tiled GEMM reads 210-byte
// superblocks and runs ~15-41 ms/layer.  Q6_K's 16-value scale grain matches
// the fp16 DPAS K=16 exactly, so the kernel dequantizes in registers (no bank
// change, no expansion buffer): a 6-bit value is centered to int8 in bytes,
// converted to half, and the per-16-group scale is applied once to the DPAS
// dot in the epilogue:
//   out[pair, n] += sum_s ( d[n] * sc[n, s] * dot_half( xh[pair, s], q-32 ) )
// The four 16-byte ql chunks of a 128-value half-block serve two slices (low/
// high nibble) and the two qh chunks four slices, so the superblock read is
// the raw 210 B/256 values.  lsc_gather returns [word][channel], so the B tile
// is rebuilt into the DPAS [k-pair][column] order with a 16x2 deinterleave of
// each 32-dword plane.
struct DnCqToHalf {
    const int8_t *xq;
    const uint16_t *asa;
    const int32_t *pair;
    sycl::half *xh;
    float *xsum;
    int K, ng, n_pairs, top_k;
    void operator()(sycl::id<1> i) const {
        const int p = (int)((size_t)i[0] / (size_t)ng);
        const int g = (int)((size_t)i[0] - (size_t)p * (size_t)ng);
        sycl::half *dst = xh + (size_t)p * (size_t)K + (size_t)g * 32;
        float xs = 0.f;
        if (p >= n_pairs) {
#pragma unroll
            for (int k = 0; k < 32; k++) dst[k] = (sycl::half)0.f;
        } else {
            const int row = top_k > 0 ? pair[p] / top_k : pair[p];
            sycl::half h;
            __builtin_memcpy(&h, &asa[(size_t)row * (size_t)ng + (size_t)g], 2);
            const float sc = (float)h;
            const int8_t *src = xq + (size_t)row * (size_t)K + (size_t)g * 32;
#pragma unroll
            for (int k = 0; k < 32; k++) {
                const float v = (float)src[k] * sc;
                xs += v;
                dst[k] = (sycl::half)v;
            }
        }
        xsum[(size_t)p * (size_t)ng + (size_t)g] = xs;
    }
};

template <bool Use2D>
struct DpasQ6Down {
    const uint8_t *bank;
    const int32_t *slot_map;
    const int32_t *off;
    const int32_t *pair;
    const int32_t *active;
    const int32_t *n_active;
    const sycl::half *xh;
    float *out;
    size_t slot_stride;
    int K, N, out_stride, rb, nblk, rows_total;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int gid = (int)it.get_group(0);
        const int ia = gid / nblk;
        const int cb = gid - ia * nblk;
        if (ia >= n_active[0]) {
            return;
        }
        const int e = active[ia];
        const int slot = slot_map[e];
        if (slot < 0) {
            return;
        }
        const int p_first = off[e];
        const int pe = off[e + 1] - p_first;
        if (pe <= 0) {
            return;
        }
        const int col0 = cb * 16;
        const uint8_t *wbase = bank + (size_t)slot * slot_stride;
        simd<uint32_t, 16> woff;
#pragma unroll
        for (int n = 0; n < 16; n++) woff[n] = (uint32_t)((size_t)(col0 + n) * (size_t)rb);
        const int nb = K / 256;
        for (int pt = 0; pt * 16 < pe; pt++) {
            const int mrow = p_first + pt * 16;
            const bool has_hi = (pe - pt * 16) > 8;
            using acc_t = std::conditional_t<Use2D, simd<float, 16>, simd<float, 8>>;
            acc_t acc0[Use2D ? 1 : 2][8], acc1[Use2D ? 1 : 2][8];
            if constexpr (Use2D) {
#pragma unroll
                for (int m = 0; m < 8; m++) {
                    acc0[0][m] = 0.f;
                    acc1[0][m] = 0.f;
                }
            } else {
#pragma unroll
                for (int s = 0; s < 2; s++)
#pragma unroll
                    for (int m = 0; m < 8; m++) {
                        acc0[s][m] = 0.f;
                        acc1[s][m] = 0.f;
                    }
            }
            for (int b = 0; b < nb; b++) {
                const uint32_t blockoff = (uint32_t)(b * 210);
                simd<uint32_t, 16> od;
#pragma unroll
                for (int n = 0; n < 16; n++) od[n] = woff[n] + blockoff + 208u;
                simd<uint16_t, 16> d16 = xesimd::lsc_gather<uint16_t, 1, xesimd::lsc_data_size::u16,
                    kCached, kCached, 16, uint32_t>((const uint16_t *)wbase, od);
                simd<sycl::half, 16> dh;
                dh.template bit_cast_view<uint16_t>() = d16;
                simd<float, 16> df = convert<float>(dh);
                for (int half = 0; half < 2; half++) {
                    for (int lg = 0; lg < 2; lg++) {
                        const uint32_t qa_off = blockoff + (uint32_t)(half * 64 + lg * 16);
                        const uint32_t qb_off = qa_off + 32u;
                        const uint32_t qh_off = blockoff + 128u + (uint32_t)(half * 32 + lg * 16);
                        simd<uint8_t, 256> qlA, qlB, qhV;
                        // Gather 16 bytes/row (16 columns).  Even superblocks are
                        // 4-byte aligned; an odd superblock starts at +210 (2 mod 4)
                        // so it is loaded with two aligned gathers and shifted 16.
                        if ((qa_off & 3u) == 0u) {
                            simd<uint32_t, 16> og;
#pragma unroll
                            for (int n = 0; n < 16; n++) og[n] = woff[n] + qa_off;
                            simd<uint32_t, 64> raw = xesimd::lsc_gather<uint32_t, 4, xesimd::lsc_data_size::u32,
                                kCached, kCached, 16, uint32_t>((const uint32_t *)wbase, og);
                            qlA.template bit_cast_view<uint32_t>() = raw;
                        } else {
                            simd<uint32_t, 16> og0, og1;
#pragma unroll
                            for (int n = 0; n < 16; n++) {
                                og0[n] = woff[n] + qa_off - 2u;
                                og1[n] = woff[n] + qa_off + 2u;
                            }
                            simd<uint32_t, 64> r0 = xesimd::lsc_gather<uint32_t, 4, xesimd::lsc_data_size::u32,
                                kCached, kCached, 16, uint32_t>((const uint32_t *)wbase, og0);
                            simd<uint32_t, 64> r1 = xesimd::lsc_gather<uint32_t, 4, xesimd::lsc_data_size::u32,
                                kCached, kCached, 16, uint32_t>((const uint32_t *)wbase, og1);
                            // Compose the shifted dwords through the u16 view: the
                            // direct (r0>>16)|(r1<<16) folds into an llvm.fshl
                            // helper with exported linkage, which the AOT VLD
                            // rejects as a second entry point.
                            simd<uint16_t, 128> u0, u1;
                            u0.template bit_cast_view<uint32_t>() = r0;
                            u1.template bit_cast_view<uint32_t>() = r1;
                            simd<uint16_t, 64> lo = u0.template select<64, 2>(1);
                            simd<uint16_t, 64> hi = u1.template select<64, 2>(0);
                            simd<uint16_t, 128> out;
                            out.template select<64, 2>(0) = lo;
                            out.template select<64, 2>(1) = hi;
                            simd<uint32_t, 64> rs;
                            rs.template bit_cast_view<uint16_t>() = out;
                            qlA.template bit_cast_view<uint32_t>() = rs;
                        }
                        if ((qb_off & 3u) == 0u) {
                            simd<uint32_t, 16> og;
#pragma unroll
                            for (int n = 0; n < 16; n++) og[n] = woff[n] + qb_off;
                            simd<uint32_t, 64> raw = xesimd::lsc_gather<uint32_t, 4, xesimd::lsc_data_size::u32,
                                kCached, kCached, 16, uint32_t>((const uint32_t *)wbase, og);
                            qlB.template bit_cast_view<uint32_t>() = raw;
                        } else {
                            simd<uint32_t, 16> og0, og1;
#pragma unroll
                            for (int n = 0; n < 16; n++) {
                                og0[n] = woff[n] + qb_off - 2u;
                                og1[n] = woff[n] + qb_off + 2u;
                            }
                            simd<uint32_t, 64> r0 = xesimd::lsc_gather<uint32_t, 4, xesimd::lsc_data_size::u32,
                                kCached, kCached, 16, uint32_t>((const uint32_t *)wbase, og0);
                            simd<uint32_t, 64> r1 = xesimd::lsc_gather<uint32_t, 4, xesimd::lsc_data_size::u32,
                                kCached, kCached, 16, uint32_t>((const uint32_t *)wbase, og1);
                            simd<uint16_t, 128> u0, u1;
                            u0.template bit_cast_view<uint32_t>() = r0;
                            u1.template bit_cast_view<uint32_t>() = r1;
                            simd<uint16_t, 64> lo = u0.template select<64, 2>(1);
                            simd<uint16_t, 64> hi = u1.template select<64, 2>(0);
                            simd<uint16_t, 128> out;
                            out.template select<64, 2>(0) = lo;
                            out.template select<64, 2>(1) = hi;
                            simd<uint32_t, 64> rs;
                            rs.template bit_cast_view<uint16_t>() = out;
                            qlB.template bit_cast_view<uint32_t>() = rs;
                        }
                        if ((qh_off & 3u) == 0u) {
                            simd<uint32_t, 16> og;
#pragma unroll
                            for (int n = 0; n < 16; n++) og[n] = woff[n] + qh_off;
                            simd<uint32_t, 64> raw = xesimd::lsc_gather<uint32_t, 4, xesimd::lsc_data_size::u32,
                                kCached, kCached, 16, uint32_t>((const uint32_t *)wbase, og);
                            qhV.template bit_cast_view<uint32_t>() = raw;
                        } else {
                            simd<uint32_t, 16> og0, og1;
#pragma unroll
                            for (int n = 0; n < 16; n++) {
                                og0[n] = woff[n] + qh_off - 2u;
                                og1[n] = woff[n] + qh_off + 2u;
                            }
                            simd<uint32_t, 64> r0 = xesimd::lsc_gather<uint32_t, 4, xesimd::lsc_data_size::u32,
                                kCached, kCached, 16, uint32_t>((const uint32_t *)wbase, og0);
                            simd<uint32_t, 64> r1 = xesimd::lsc_gather<uint32_t, 4, xesimd::lsc_data_size::u32,
                                kCached, kCached, 16, uint32_t>((const uint32_t *)wbase, og1);
                            simd<uint16_t, 128> u0, u1;
                            u0.template bit_cast_view<uint32_t>() = r0;
                            u1.template bit_cast_view<uint32_t>() = r1;
                            simd<uint16_t, 64> lo = u0.template select<64, 2>(1);
                            simd<uint16_t, 64> hi = u1.template select<64, 2>(0);
                            simd<uint16_t, 128> out;
                            out.template select<64, 2>(0) = lo;
                            out.template select<64, 2>(1) = hi;
                            simd<uint32_t, 64> rs;
                            rs.template bit_cast_view<uint16_t>() = out;
                            qhV.template bit_cast_view<uint32_t>() = rs;
                        }
#pragma unroll
                        for (int q = 0; q < 4; q++) {
                            const uint32_t s = (uint32_t)(q * 2 + lg);
                            const int sc_rel = (int)blockoff + 192 + half * 8 + (int)s;
                            const int sc_al = sc_rel & ~3;
                            const int sc_sh = (sc_rel & 3) * 8;
                            simd<uint32_t, 16> os;
#pragma unroll
                            for (int n = 0; n < 16; n++) os[n] = woff[n] + (uint32_t)sc_al;
                            simd<uint32_t, 16> sw = xesimd::lsc_gather<uint32_t, 1, xesimd::lsc_data_size::u32,
                                kCached, kCached, 16, uint32_t>((const uint32_t *)wbase, os);
                            simd<int32_t, 16> sv;
                            sv.template bit_cast_view<uint32_t>() = (sw >> (uint32_t)sc_sh) & 0xFFu;
                            sv = (sv << 24) >> 24;
                            simd<float, 16> scol = df * convert<float>(sv);
                            simd<uint8_t, 256> qlv = (q & 1) ? qlB : qlA;
                            const uint32_t nsh = (q >= 2) ? 4u : 0u;
                            const uint32_t qsh = (uint32_t)(2 * q);
                            simd<uint8_t, 256> v = ((qlv >> nsh) & 0x0Fu) | (((qhV >> qsh) & 0x03u) << 4);
                            v = v - 0x20u;
                            simd<int8_t, 256> vi;
                            vi.template bit_cast_view<uint8_t>() = v;
                            simd<sycl::half, 256> bh = convert<sycl::half>(vi);
                            simd<uint32_t, 128> w;
                            w.template bit_cast_view<sycl::half>() = bh;
                            simd<uint32_t, 128> bt32;
#pragma unroll
                            for (int j = 0; j < 4; j++) {
                                simd<uint32_t, 16> ev = w.template select<16, 2>(j * 32);
                                simd<uint32_t, 16> od = w.template select<16, 2>(j * 32 + 1);
                                bt32.template select<16, 1>(j * 32) = ev;
                                bt32.template select<16, 1>(j * 32 + 16) = od;
                            }
                            simd<sycl::half, 256> bt;
                            bt.template bit_cast_view<uint32_t>() = bt32;
                            const int k0 = b * 256 + half * 128 + (int)s * 16;
                            if constexpr (Use2D) {
                                xesimd::config_2d_mem_access<sycl::half, 16, 8, 1> pay0(
                                    xh, (uint32_t)K * 2u - 1u, (uint32_t)rows_total - 1u, (uint32_t)K * 2u - 1u,
                                    k0, mrow);
                                simd<sycl::half, 8 * 16> a0 = xesimd::lsc_load_2d<sycl::half, 16, 8, 1, false,
                                    false, kCached, kCached>(pay0);
                                simd<float, 8 * 16> d0 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(
                                    simd<float, 8 * 16>(0.f), bt, a0);
                                simd<float, 8 * 16> d1(0.f);
                                if (has_hi) {
                                    xesimd::config_2d_mem_access<sycl::half, 16, 8, 1> pay1(
                                        xh, (uint32_t)K * 2u - 1u, (uint32_t)rows_total - 1u,
                                        (uint32_t)K * 2u - 1u, k0, mrow + 8);
                                    simd<sycl::half, 8 * 16> a1 = xesimd::lsc_load_2d<sycl::half, 16, 8, 1,
                                        false, false, kCached, kCached>(pay1);
                                    d1 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(
                                        simd<float, 8 * 16>(0.f), bt, a1);
                                }
#pragma unroll
                                for (int m = 0; m < 8; m++) {
                                    simd<float, 16> r0 = d0.template select<16, 1>(m * 16);
                                    acc0[0][m] += r0 * scol;
                                    if (has_hi) {
                                        simd<float, 16> r1 = d1.template select<16, 1>(m * 16);
                                        acc1[0][m] += r1 * scol;
                                    }
                                }
                            } else {
                                simd<sycl::half, 8 * 16> a0 = dpas_load_a_half(xh, K, mrow, k0);
                                simd<sycl::half, 8 * 16> a1;
                                if (has_hi) a1 = dpas_load_a_half(xh, K, mrow + 8, k0);
                                simd<sycl::half, 8 * 16> tb0 = dpas_half_tile_n8<0>(bt32);
                                simd<sycl::half, 8 * 16> tb1 = dpas_half_tile_n8<1>(bt32);
                                simd<float, 64> d00 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(
                                    simd<float, 64>(0.f), tb0, a0);
                                simd<float, 64> d01 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(
                                    simd<float, 64>(0.f), tb1, a0);
                                simd<float, 64> d10(0.f), d11(0.f);
                                if (has_hi) {
                                    d10 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(
                                        simd<float, 64>(0.f), tb0, a1);
                                    d11 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(
                                        simd<float, 64>(0.f), tb1, a1);
                                }
                                simd<float, 8> scol0 = scol.template select<8, 1>(0);
                                simd<float, 8> scol1 = scol.template select<8, 1>(8);
#pragma unroll
                                for (int m = 0; m < 8; m++) {
                                    simd<float, 8> r00 = d00.template select<8, 1>(m * 8);
                                    simd<float, 8> r01 = d01.template select<8, 1>(m * 8);
                                    acc0[0][m] += r00 * scol0;
                                    acc0[1][m] += r01 * scol1;
                                    if (has_hi) {
                                        simd<float, 8> r10 = d10.template select<8, 1>(m * 8);
                                        simd<float, 8> r11 = d11.template select<8, 1>(m * 8);
                                        acc1[0][m] += r10 * scol0;
                                        acc1[1][m] += r11 * scol1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if constexpr (Use2D) {
#pragma unroll
                for (int m = 0; m < 8; m++) {
                    const int pos = pt * 16 + m;
                    if (pos < pe) {
                        const int pid = pair[p_first + pos];
                        xesimd::lsc_scatter<float, 16, xesimd::lsc_data_size::u32, xesimd::cache_hint::none,
                            xesimd::cache_hint::none, 1, uint32_t>(
                            out + (size_t)pid * (size_t)out_stride + (size_t)col0, 0u, acc0[0][m]);
                    }
                    const int pos1 = pt * 16 + 8 + m;
                    if (pos1 < pe) {
                        const int pid = pair[p_first + pos1];
                        xesimd::lsc_scatter<float, 16, xesimd::lsc_data_size::u32, xesimd::cache_hint::none,
                            xesimd::cache_hint::none, 1, uint32_t>(
                            out + (size_t)pid * (size_t)out_stride + (size_t)col0, 0u, acc1[0][m]);
                    }
                }
            } else {
#pragma unroll
                for (int m = 0; m < 8; m++) {
                    const int pos = pt * 16 + m;
                    if (pos < pe) {
                        const int pid = pair[p_first + pos];
                        float *po = out + (size_t)pid * (size_t)out_stride + (size_t)col0;
                        dpas_scatter8(po, acc0[0][m]);
                        dpas_scatter8(po + 8, acc0[1][m]);
                    }
                    const int pos1 = pt * 16 + 8 + m;
                    if (pos1 < pe) {
                        const int pid = pair[p_first + pos1];
                        float *po = out + (size_t)pid * (size_t)out_stride + (size_t)col0;
                        dpas_scatter8(po, acc1[0][m]);
                        dpas_scatter8(po + 8, acc1[1][m]);
                    }
                }
            }
        }
    }
};

// IQ4_XS gate/up (int8 DPAS, Xe2) on the raw 136-byte block.  The codebook is
// a signed int8 table, so each 16-byte qs group expands through the 16-entry
// LUT in registers into the int8 DPAS B tile; the low nibbles are values
// k=0..15 and the high nibbles k=16..31.  The 6-bit sub-block scale
// (ls-32) and the f16 block d apply in the epilogue: out += asa * d*(ls-32)
// * dot(lut[idx], xq).  Keeping the raw bank leaves decode on its fast path.
template <bool Use2D>
struct DpasIq4Xs {
    const uint8_t *bank;
    const int32_t *slot_map;
    const int32_t *off;
    const int32_t *pair;
    const int32_t *active;
    const int32_t *n_active;
    const int8_t *cq;
    const uint16_t *ca;
    float *out;
    size_t slot_stride;
    int K, N, ng, out_stride, rb, nblk, rows_total;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int gid = (int)it.get_group(0);
        const int ia = gid / nblk;
        const int cb = gid - ia * nblk;
        if (ia >= n_active[0]) {
            return;
        }
        const int e = active[ia];
        const int slot = slot_map[e];
        if (slot < 0) {
            return;
        }
        const int p_first = off[e];
        const int pe = off[e + 1] - p_first;
        if (pe <= 0) {
            return;
        }
        const int col0 = cb * 16;
        const uint8_t *wbase = bank + (size_t)slot * slot_stride;
        simd<uint32_t, 16> woff;
#pragma unroll
        for (int n = 0; n < 16; n++) woff[n] = (uint32_t)((size_t)(col0 + n) * (size_t)rb);
        simd<int8_t, 16> lut;
#pragma unroll
        for (int i = 0; i < 16; i++) lut[i] = kIq4Lut[i];
        const int nb = K / 256;
        for (int pt = 0; pt * 16 < pe; pt++) {
            const int mrow = p_first + pt * 16;
            const bool has_hi = (pe - pt * 16) > 8;
            using acc_t = std::conditional_t<Use2D, simd<float, 16>, simd<float, 8>>;
            acc_t acc0[Use2D ? 1 : 2][8], acc1[Use2D ? 1 : 2][8];
            if constexpr (Use2D) {
#pragma unroll
                for (int m = 0; m < 8; m++) {
                    acc0[0][m] = 0.f;
                    acc1[0][m] = 0.f;
                }
            } else {
#pragma unroll
                for (int s = 0; s < 2; s++)
#pragma unroll
                    for (int m = 0; m < 8; m++) {
                        acc0[s][m] = 0.f;
                        acc1[s][m] = 0.f;
                    }
            }
            for (int b = 0; b < nb; b++) {
                const uint32_t blockoff = (uint32_t)(b * 136);
                simd<uint32_t, 16> od, osh, osl;
#pragma unroll
                for (int n = 0; n < 16; n++) {
                    od[n] = woff[n] + blockoff;
                    osh[n] = woff[n] + blockoff + 2u;
                    osl[n] = woff[n] + blockoff + 4u;
                }
                simd<uint16_t, 16> d16 = xesimd::lsc_gather<uint16_t, 1, xesimd::lsc_data_size::u16,
                    kCached, kCached, 16, uint32_t>((const uint16_t *)wbase, od);
                simd<uint16_t, 16> sh16 = xesimd::lsc_gather<uint16_t, 1, xesimd::lsc_data_size::u16,
                    kCached, kCached, 16, uint32_t>((const uint16_t *)wbase, osh);
                simd<uint32_t, 16> sl32 = xesimd::lsc_gather<uint32_t, 1, xesimd::lsc_data_size::u32,
                    kCached, kCached, 16, uint32_t>((const uint32_t *)wbase, osl);
                simd<sycl::half, 16> dh;
                dh.template bit_cast_view<uint16_t>() = d16;
                simd<float, 16> df = convert<float>(dh);
                simd<uint32_t, 16> shv = convert<uint32_t>(sh16);
                for (int ib = 0; ib < 8; ib++) {
                    simd<uint32_t, 16> slb = (sl32 >> (uint32_t)(8 * (ib / 2))) & 0xFFu;
                    simd<uint32_t, 16> low4 = (slb >> (uint32_t)(4 * (ib & 1))) & 0x0Fu;
                    simd<uint32_t, 16> hi2 = (shv >> (uint32_t)(2 * ib)) & 0x03u;
                    simd<uint32_t, 16> lsv = low4 | (hi2 << 4);
                    simd<int32_t, 16> lsi;
                    lsi.template bit_cast_view<uint32_t>() = lsv;
                    simd<float, 16> step = df * (convert<float>(lsi) - 32.f);
                    const uint32_t qs_off = blockoff + 8u + (uint32_t)(ib * 16);
                    simd<uint32_t, 16> oq;
#pragma unroll
                    for (int n = 0; n < 16; n++) oq[n] = woff[n] + qs_off;
                    simd<uint32_t, 64> qraw = xesimd::lsc_gather<uint32_t, 4, xesimd::lsc_data_size::u32,
                        kCached, kCached, 16, uint32_t>((const uint32_t *)wbase, oq);
                    simd<uint32_t, 128> bt32;
#pragma unroll
                    for (int js = 0; js < 4; js++) {
                        simd<uint32_t, 16> sv = qraw.template select<16, 1>(js * 16);
                        simd<uint8_t, 64> sb;
                        sb.template bit_cast_view<uint32_t>() = sv;
                        simd<uint8_t, 64> lo = sb & 0x0Fu;
                        simd<uint8_t, 64> hi = (sb >> 4u) & 0x0Fu;
                        simd<uint16_t, 64> loi = convert<uint16_t>(lo);
                        simd<uint16_t, 64> hii = convert<uint16_t>(hi);
                        simd<int8_t, 64> lov = lut.template iselect<64>(loi);
                        simd<int8_t, 64> hiv = lut.template iselect<64>(hii);
                        simd<uint32_t, 16> wlo, whi;
                        wlo.template bit_cast_view<int8_t>() = lov;
                        whi.template bit_cast_view<int8_t>() = hiv;
                        bt32.template select<16, 1>(js * 16) = wlo;
                        bt32.template select<16, 1>((js + 4) * 16) = whi;
                    }
                    simd<int8_t, 512> bt;
                    bt.template bit_cast_view<uint32_t>() = bt32;
                    if constexpr (Use2D) {
                        const int k0 = b * 256 + ib * 32;
                        xesimd::config_2d_mem_access<int8_t, 32, 8, 1> pay0(
                            cq, (uint32_t)K - 1u, (uint32_t)rows_total - 1u, (uint32_t)K - 1u, k0, mrow);
                        simd<int8_t, 8 * 32> a0 = xesimd::lsc_load_2d<int8_t, 32, 8, 1, false, false,
                            kCached, kCached>(pay0);
                        simd<int32_t, 8 * 16> dot0 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                            simd<int32_t, 8 * 16>(0), bt, a0);
                        simd<int32_t, 8 * 16> dot1(0);
                        if (has_hi) {
                            xesimd::config_2d_mem_access<int8_t, 32, 8, 1> pay1(
                                cq, (uint32_t)K - 1u, (uint32_t)rows_total - 1u, (uint32_t)K - 1u, k0, mrow + 8);
                            simd<int8_t, 8 * 32> a1 = xesimd::lsc_load_2d<int8_t, 32, 8, 1, false, false,
                                kCached, kCached>(pay1);
                            dot1 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                                simd<int32_t, 8 * 16>(0), bt, a1);
                        }
                        const int gidx = b * 8 + ib;
#pragma unroll
                        for (int m = 0; m < 8; m++) {
                            simd<int32_t, 16> i0 = dot0.template select<16, 1>(m * 16);
                            const float asa0 = bc_f16_to_f32(ca[(size_t)(mrow + m) * (size_t)ng + (size_t)gidx]);
                            acc0[0][m] += asa0 * (step * convert<float>(i0));
                            if (has_hi) {
                                simd<int32_t, 16> i1 = dot1.template select<16, 1>(m * 16);
                                const float asa1 = bc_f16_to_f32(ca[(size_t)(mrow + 8 + m) * (size_t)ng + (size_t)gidx]);
                                acc1[0][m] += asa1 * (step * convert<float>(i1));
                            }
                        }
                    } else {
                        const int k0 = b * 256 + ib * 32;
                        simd<int8_t, 8 * 32> a0 = dpas_load_a_i8(cq, K, mrow, k0);
                        simd<int8_t, 8 * 32> a1;
                        if (has_hi) a1 = dpas_load_a_i8(cq, K, mrow + 8, k0);
                        simd<int8_t, 8 * 32> tb0 = dpas_s8_tile_n8<0>(bt32);
                        simd<int8_t, 8 * 32> tb1 = dpas_s8_tile_n8<1>(bt32);
                        simd<int32_t, 64> d00 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                            simd<int32_t, 64>(0), tb0, a0);
                        simd<int32_t, 64> d01 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                            simd<int32_t, 64>(0), tb1, a0);
                        simd<int32_t, 64> d10(0), d11(0);
                        if (has_hi) {
                            d10 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                                simd<int32_t, 64>(0), tb0, a1);
                            d11 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                                simd<int32_t, 64>(0), tb1, a1);
                        }
                        const int gidx = b * 8 + ib;
                        simd<float, 8> step0 = step.template select<8, 1>(0);
                        simd<float, 8> step1 = step.template select<8, 1>(8);
#pragma unroll
                        for (int m = 0; m < 8; m++) {
                            const float asa0 = bc_f16_to_f32(ca[(size_t)(mrow + m) * (size_t)ng + (size_t)gidx]);
                            simd<int32_t, 8> i00 = d00.template select<8, 1>(m * 8);
                            simd<int32_t, 8> i01 = d01.template select<8, 1>(m * 8);
                            acc0[0][m] += asa0 * (step0 * convert<float>(i00));
                            acc0[1][m] += asa0 * (step1 * convert<float>(i01));
                            if (has_hi) {
                                const float asa1 = bc_f16_to_f32(ca[(size_t)(mrow + 8 + m) * (size_t)ng + (size_t)gidx]);
                                simd<int32_t, 8> i10 = d10.template select<8, 1>(m * 8);
                                simd<int32_t, 8> i11 = d11.template select<8, 1>(m * 8);
                                acc1[0][m] += asa1 * (step0 * convert<float>(i10));
                                acc1[1][m] += asa1 * (step1 * convert<float>(i11));
                            }
                        }
                    }
                }
            }
            if constexpr (Use2D) {
#pragma unroll
                for (int m = 0; m < 8; m++) {
                    const int pos = pt * 16 + m;
                    if (pos < pe) {
                        const int pid = pair[p_first + pos];
                        xesimd::lsc_scatter<float, 16, xesimd::lsc_data_size::u32, xesimd::cache_hint::none,
                            xesimd::cache_hint::none, 1, uint32_t>(
                            out + (size_t)pid * (size_t)out_stride + (size_t)col0, 0u, acc0[0][m]);
                    }
                    const int pos1 = pt * 16 + 8 + m;
                    if (pos1 < pe) {
                        const int pid = pair[p_first + pos1];
                        xesimd::lsc_scatter<float, 16, xesimd::lsc_data_size::u32, xesimd::cache_hint::none,
                            xesimd::cache_hint::none, 1, uint32_t>(
                            out + (size_t)pid * (size_t)out_stride + (size_t)col0, 0u, acc1[0][m]);
                    }
                }
            } else {
#pragma unroll
                for (int m = 0; m < 8; m++) {
                    const int pos = pt * 16 + m;
                    if (pos < pe) {
                        const int pid = pair[p_first + pos];
                        float *po = out + (size_t)pid * (size_t)out_stride + (size_t)col0;
                        dpas_scatter8(po, acc0[0][m]);
                        dpas_scatter8(po + 8, acc0[1][m]);
                    }
                    const int pos1 = pt * 16 + 8 + m;
                    if (pos1 < pe) {
                        const int pid = pair[p_first + pos1];
                        float *po = out + (size_t)pid * (size_t)out_stride + (size_t)col0;
                        dpas_scatter8(po, acc1[0][m]);
                        dpas_scatter8(po + 8, acc1[1][m]);
                    }
                }
            }
        }
    }
};

// Q4_K gate/up (int8 DPAS, Xe2).  Reads the raw 144-byte Q4_K superblock
// directly, so the fastest raw-bank decode path keeps its bank and no fused-u4
// repack is needed for the DPAS prefill.  The header (d, dmin, scales[12]) is
// the same 16-byte layout Q5_K shares; the 32-byte qs chunk holds 64 values
// (low nibbles = one 32-value group, high nibbles = the next).  Each chunk is
// loaded once per column and split in registers into the two int8 DPAS B
// tiles, keeping the weight stream at the raw 0.5625 B/value.  One int8
// DPAS K=32 per group; the epilogue applies step*dot - offn*xs, matching
// Q4_K's d*sc*q - dmin*m dequantization.
template <bool Use2D>
struct DpasQ4Down {
    const uint8_t *bank;
    const int32_t *slot_map;
    const int32_t *off;
    const int32_t *pair;
    const int32_t *active;
    const int32_t *n_active;
    const int8_t *cq;
    const uint16_t *ca;
    const float *cx;
    float *out;
    size_t slot_stride;
    int K, N, ng, out_stride, rb, nblk, rows_total;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int gid = (int)it.get_group(0);
        const int ia = gid / nblk;
        const int cb = gid - ia * nblk;
        if (ia >= n_active[0]) {
            return;
        }
        const int e = active[ia];
        const int slot = slot_map[e];
        if (slot < 0) {
            return;
        }
        const int p_first = off[e];
        const int pe = off[e + 1] - p_first;
        if (pe <= 0) {
            return;
        }
        const int col0 = cb * 16;
        const uint8_t *wbase = bank + (size_t)slot * slot_stride;
        simd<uint32_t, 16> woff;
#pragma unroll
        for (int n = 0; n < 16; n++) woff[n] = (uint32_t)((size_t)(col0 + n) * (size_t)rb);
        const int nb = K / 256;
        for (int pt = 0; pt * 16 < pe; pt++) {
            const int mrow = p_first + pt * 16;
            const bool has_hi = (pe - pt * 16) > 8;
            using acc_t = std::conditional_t<Use2D, simd<float, 16>, simd<float, 8>>;
            acc_t acc0[Use2D ? 1 : 2][8], acc1[Use2D ? 1 : 2][8];
            if constexpr (Use2D) {
#pragma unroll
                for (int m = 0; m < 8; m++) {
                    acc0[0][m] = 0.f;
                    acc1[0][m] = 0.f;
                }
            } else {
#pragma unroll
                for (int s = 0; s < 2; s++)
#pragma unroll
                    for (int m = 0; m < 8; m++) {
                        acc0[s][m] = 0.f;
                        acc1[s][m] = 0.f;
                    }
            }
            for (int b = 0; b < nb; b++) {
                const uint32_t blockoff = (uint32_t)(b * 144);
                simd<uint32_t, 16> od, odm, oh;
#pragma unroll
                for (int n = 0; n < 16; n++) {
                    od[n] = woff[n] + blockoff;
                    odm[n] = woff[n] + blockoff + 2u;
                    oh[n] = woff[n] + blockoff;
                }
                simd<uint16_t, 16> d16 = xesimd::lsc_gather<uint16_t, 1, xesimd::lsc_data_size::u16,
                    kCached, kCached, 16, uint32_t>((const uint16_t *)wbase, od);
                simd<uint16_t, 16> dm16 = xesimd::lsc_gather<uint16_t, 1, xesimd::lsc_data_size::u16,
                    kCached, kCached, 16, uint32_t>((const uint16_t *)wbase, odm);
                simd<sycl::half, 16> dh, dmh;
                dh.template bit_cast_view<uint16_t>() = d16;
                dmh.template bit_cast_view<uint16_t>() = dm16;
                simd<float, 16> df = convert<float>(dh);
                simd<float, 16> dmf = convert<float>(dmh);
                simd<uint32_t, 64> hraw = xesimd::lsc_gather<uint32_t, 4, xesimd::lsc_data_size::u32,
                    kCached, kCached, 16, uint32_t>((const uint32_t *)wbase, oh);
                simd<uint32_t, 16> h1 = hraw.template select<16, 1>(16);
                simd<uint32_t, 16> h2 = hraw.template select<16, 1>(32);
                simd<uint32_t, 16> h3 = hraw.template select<16, 1>(48);
                for (int c = 0; c < 4; c++) {
                    const uint32_t qs_off = blockoff + 16u + (uint32_t)(c * 32);
                    simd<uint32_t, 16> os;
#pragma unroll
                    for (int n = 0; n < 16; n++) os[n] = woff[n] + qs_off;
                    simd<uint32_t, 128> qsraw = xesimd::lsc_gather<uint32_t, 8, xesimd::lsc_data_size::u32,
                        kCached, kCached, 16, uint32_t>((const uint32_t *)wbase, os);
                    simd<uint8_t, 512> qsb;
                    qsb.template bit_cast_view<uint32_t>() = qsraw;
#pragma unroll
                    for (int half = 0; half < 2; half++) {
                        const int sb = 2 * c + half;
                        simd<uint32_t, 16> scv, miv;
                        if (sb < 4) {
                            const uint32_t sh = (uint32_t)(8 * sb);
                            simd<uint32_t, 16> qj = (h1 >> sh) & 0xFFu;
                            simd<uint32_t, 16> qj4 = (h2 >> sh) & 0xFFu;
                            scv = qj & 63u;
                            miv = qj4 & 63u;
                        } else {
                            const uint32_t sh = (uint32_t)(8 * (sb - 4));
                            simd<uint32_t, 16> qj = (h2 >> sh) & 0xFFu;
                            simd<uint32_t, 16> qj4 = (h3 >> sh) & 0xFFu;
                            simd<uint32_t, 16> qjm4 = (h1 >> sh) & 0xFFu;
                            scv = (qj4 & 0x0Fu) | ((qjm4 >> 6) << 4);
                            miv = (qj4 >> 4) | ((qj >> 6) << 4);
                        }
                        simd<int32_t, 16> sci, mii;
                        sci.template bit_cast_view<uint32_t>() = scv;
                        mii.template bit_cast_view<uint32_t>() = miv;
                        simd<float, 16> step = df * convert<float>(sci);
                        simd<float, 16> offn = dmf * convert<float>(mii);
                        const uint32_t nsh = half ? 4u : 0u;
                        simd<uint8_t, 512> v = (qsb >> nsh) & 0x0Fu;
                        simd<int8_t, 512> bt;
                        bt.template bit_cast_view<uint8_t>() = v;
                        simd<uint32_t, 128> bt32;
                        bt32.template bit_cast_view<int8_t>() = bt;
                        if constexpr (Use2D) {
                            const int k0 = b * 256 + sb * 32;
                            xesimd::config_2d_mem_access<int8_t, 32, 8, 1> pay0(
                                cq, (uint32_t)K - 1u, (uint32_t)rows_total - 1u, (uint32_t)K - 1u, k0, mrow);
                            simd<int8_t, 8 * 32> a0 = xesimd::lsc_load_2d<int8_t, 32, 8, 1, false, false,
                                kCached, kCached>(pay0);
                            simd<int32_t, 8 * 16> dot0 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                                simd<int32_t, 8 * 16>(0), bt, a0);
                            simd<int32_t, 8 * 16> dot1(0);
                            if (has_hi) {
                                xesimd::config_2d_mem_access<int8_t, 32, 8, 1> pay1(
                                    cq, (uint32_t)K - 1u, (uint32_t)rows_total - 1u, (uint32_t)K - 1u, k0, mrow + 8);
                                simd<int8_t, 8 * 32> a1 = xesimd::lsc_load_2d<int8_t, 32, 8, 1, false, false,
                                    kCached, kCached>(pay1);
                                dot1 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                                    simd<int32_t, 8 * 16>(0), bt, a1);
                            }
                            const int gidx = b * 8 + sb;
#pragma unroll
                            for (int m = 0; m < 8; m++) {
                                simd<int32_t, 16> i0 = dot0.template select<16, 1>(m * 16);
                                const float asa0 = bc_f16_to_f32(ca[(size_t)(mrow + m) * (size_t)ng + (size_t)gidx]);
                                const float xs0 = cx[(size_t)(mrow + m) * (size_t)ng + (size_t)gidx];
                                acc0[0][m] += asa0 * (step * convert<float>(i0) - offn * xs0);
                                if (has_hi) {
                                    simd<int32_t, 16> i1 = dot1.template select<16, 1>(m * 16);
                                    const float asa1 = bc_f16_to_f32(ca[(size_t)(mrow + 8 + m) * (size_t)ng + (size_t)gidx]);
                                    const float xs1 = cx[(size_t)(mrow + 8 + m) * (size_t)ng + (size_t)gidx];
                                    acc1[0][m] += asa1 * (step * convert<float>(i1) - offn * xs1);
                                }
                            }
                        } else {
                            const int k0 = b * 256 + sb * 32;
                            simd<int8_t, 8 * 32> a0 = dpas_load_a_i8(cq, K, mrow, k0);
                            simd<int8_t, 8 * 32> a1;
                            if (has_hi) a1 = dpas_load_a_i8(cq, K, mrow + 8, k0);
                            simd<int8_t, 8 * 32> tb0 = dpas_s8_tile_n8<0>(bt32);
                            simd<int8_t, 8 * 32> tb1 = dpas_s8_tile_n8<1>(bt32);
                            simd<int32_t, 64> d00 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                                simd<int32_t, 64>(0), tb0, a0);
                            simd<int32_t, 64> d01 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                                simd<int32_t, 64>(0), tb1, a0);
                            simd<int32_t, 64> d10(0), d11(0);
                            if (has_hi) {
                                d10 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                                    simd<int32_t, 64>(0), tb0, a1);
                                d11 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                                    simd<int32_t, 64>(0), tb1, a1);
                            }
                            const int gidx = b * 8 + sb;
                            simd<float, 8> step0 = step.template select<8, 1>(0);
                            simd<float, 8> step1 = step.template select<8, 1>(8);
                            simd<float, 8> off0 = offn.template select<8, 1>(0);
                            simd<float, 8> off1 = offn.template select<8, 1>(8);
#pragma unroll
                            for (int m = 0; m < 8; m++) {
                                const float asa0 = bc_f16_to_f32(ca[(size_t)(mrow + m) * (size_t)ng + (size_t)gidx]);
                                const float xs0 = cx[(size_t)(mrow + m) * (size_t)ng + (size_t)gidx];
                                simd<int32_t, 8> i00 = d00.template select<8, 1>(m * 8);
                                simd<int32_t, 8> i01 = d01.template select<8, 1>(m * 8);
                                acc0[0][m] += asa0 * (step0 * convert<float>(i00) - off0 * xs0);
                                acc0[1][m] += asa0 * (step1 * convert<float>(i01) - off1 * xs0);
                                if (has_hi) {
                                    const float asa1 = bc_f16_to_f32(ca[(size_t)(mrow + 8 + m) * (size_t)ng + (size_t)gidx]);
                                    const float xs1 = cx[(size_t)(mrow + 8 + m) * (size_t)ng + (size_t)gidx];
                                    simd<int32_t, 8> i10 = d10.template select<8, 1>(m * 8);
                                    simd<int32_t, 8> i11 = d11.template select<8, 1>(m * 8);
                                    acc1[0][m] += asa1 * (step0 * convert<float>(i10) - off0 * xs1);
                                    acc1[1][m] += asa1 * (step1 * convert<float>(i11) - off1 * xs1);
                                }
                            }
                        }
                    }
                }
            }
            if constexpr (Use2D) {
#pragma unroll
                for (int m = 0; m < 8; m++) {
                    const int pos = pt * 16 + m;
                    if (pos < pe) {
                        const int pid = pair[p_first + pos];
                        xesimd::lsc_scatter<float, 16, xesimd::lsc_data_size::u32, xesimd::cache_hint::none,
                            xesimd::cache_hint::none, 1, uint32_t>(
                            out + (size_t)pid * (size_t)out_stride + (size_t)col0, 0u, acc0[0][m]);
                    }
                    const int pos1 = pt * 16 + 8 + m;
                    if (pos1 < pe) {
                        const int pid = pair[p_first + pos1];
                        xesimd::lsc_scatter<float, 16, xesimd::lsc_data_size::u32, xesimd::cache_hint::none,
                            xesimd::cache_hint::none, 1, uint32_t>(
                            out + (size_t)pid * (size_t)out_stride + (size_t)col0, 0u, acc1[0][m]);
                    }
                }
            } else {
#pragma unroll
                for (int m = 0; m < 8; m++) {
                    const int pos = pt * 16 + m;
                    if (pos < pe) {
                        const int pid = pair[p_first + pos];
                        float *po = out + (size_t)pid * (size_t)out_stride + (size_t)col0;
                        dpas_scatter8(po, acc0[0][m]);
                        dpas_scatter8(po + 8, acc0[1][m]);
                    }
                    const int pos1 = pt * 16 + 8 + m;
                    if (pos1 < pe) {
                        const int pid = pair[p_first + pos1];
                        float *po = out + (size_t)pid * (size_t)out_stride + (size_t)col0;
                        dpas_scatter8(po, acc1[0][m]);
                        dpas_scatter8(po + 8, acc1[1][m]);
                    }
                }
            }
        }
    }
};

// Q5_K down (fp16 DPAS, Xe2).  Q5_K's 256-value superblock has the same
// d/dmin/scales header as Q4_K (d at +0, dmin at +2, 12-byte scales at +4)
// plus qh[32] at +16 and qs[128] at +48.  One 32-value group is two DPAS K=16
// slices that share the group's (d*sc, dmin*mi): the two K=16 DPAS calls
// accumulate into the same fp32 dot, and the epilogue applies the group scale
// and the activation group sum (xsum = sum xq*asa, from the conversion):
//   out += (d*sc) * sum(q5 * xh)  -  (dmin*mi) * xsum
// Every weight field is 16-byte aligned (row stride (K/256)*176, block 176),
// so a whole group loads as one 8-dword gather for qs and one for qh, and the
// header's three scale words load as one 4-dword gather (plane 0 is d/dmin).
template <bool Use2D>
struct DpasQ5Down {
    const uint8_t *bank;
    const int32_t *slot_map;
    const int32_t *off;
    const int32_t *pair;
    const int32_t *active;
    const int32_t *n_active;
    const int8_t *cq;
    const uint16_t *ca;
    const float *cx;
    float *out;
    size_t slot_stride;
    int K, N, ng, out_stride, rb, nblk, rows_total;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int gid = (int)it.get_group(0);
        const int ia = gid / nblk;
        const int cb = gid - ia * nblk;
        if (ia >= n_active[0]) {
            return;
        }
        const int e = active[ia];
        const int slot = slot_map[e];
        if (slot < 0) {
            return;
        }
        const int p_first = off[e];
        const int pe = off[e + 1] - p_first;
        if (pe <= 0) {
            return;
        }
        const int col0 = cb * 16;
        const uint8_t *wbase = bank + (size_t)slot * slot_stride;
        simd<uint32_t, 16> woff;
#pragma unroll
        for (int n = 0; n < 16; n++) woff[n] = (uint32_t)((size_t)(col0 + n) * (size_t)rb);
        const int nb = K / 256;
        for (int pt = 0; pt * 16 < pe; pt++) {
            const int mrow = p_first + pt * 16;
            const bool has_hi = (pe - pt * 16) > 8;
            using acc_t = std::conditional_t<Use2D, simd<float, 16>, simd<float, 8>>;
            acc_t acc0[Use2D ? 1 : 2][8], acc1[Use2D ? 1 : 2][8];
            if constexpr (Use2D) {
#pragma unroll
                for (int m = 0; m < 8; m++) {
                    acc0[0][m] = 0.f;
                    acc1[0][m] = 0.f;
                }
            } else {
#pragma unroll
                for (int s = 0; s < 2; s++)
#pragma unroll
                    for (int m = 0; m < 8; m++) {
                        acc0[s][m] = 0.f;
                        acc1[s][m] = 0.f;
                    }
            }
            for (int b = 0; b < nb; b++) {
                const uint32_t blockoff = (uint32_t)(b * 176);
                simd<uint32_t, 16> od, odm;
#pragma unroll
                for (int n = 0; n < 16; n++) {
                    od[n] = woff[n] + blockoff;
                    odm[n] = woff[n] + blockoff + 2u;
                }
                simd<uint16_t, 16> d16 = xesimd::lsc_gather<uint16_t, 1, xesimd::lsc_data_size::u16,
                    kCached, kCached, 16, uint32_t>((const uint16_t *)wbase, od);
                simd<uint16_t, 16> m16 = xesimd::lsc_gather<uint16_t, 1, xesimd::lsc_data_size::u16,
                    kCached, kCached, 16, uint32_t>((const uint16_t *)wbase, odm);
                simd<sycl::half, 16> dh, dmh;
                dh.template bit_cast_view<uint16_t>() = d16;
                dmh.template bit_cast_view<uint16_t>() = m16;
                simd<float, 16> df = convert<float>(dh);
                simd<float, 16> dmf = convert<float>(dmh);
                simd<uint32_t, 16> oh;
#pragma unroll
                for (int n = 0; n < 16; n++) oh[n] = woff[n] + blockoff;
                simd<uint32_t, 64> hraw = xesimd::lsc_gather<uint32_t, 4, xesimd::lsc_data_size::u32,
                    kCached, kCached, 16, uint32_t>((const uint32_t *)wbase, oh);
                simd<uint32_t, 16> h1 = hraw.template select<16, 1>(16);
                simd<uint32_t, 16> h2 = hraw.template select<16, 1>(32);
                simd<uint32_t, 16> h3 = hraw.template select<16, 1>(48);
                for (int sb = 0; sb < 8; sb++) {
                    simd<uint32_t, 16> scv, miv;
                    if (sb < 4) {
                        const uint32_t sh = (uint32_t)(8 * sb);
                        simd<uint32_t, 16> qj = (h1 >> sh) & 0xFFu;
                        simd<uint32_t, 16> qj4 = (h2 >> sh) & 0xFFu;
                        scv = qj & 63u;
                        miv = qj4 & 63u;
                    } else {
                        const uint32_t sh = (uint32_t)(8 * (sb - 4));
                        simd<uint32_t, 16> qj = (h2 >> sh) & 0xFFu;
                        simd<uint32_t, 16> qj4 = (h3 >> sh) & 0xFFu;
                        simd<uint32_t, 16> qjm4 = (h1 >> sh) & 0xFFu;
                        scv = (qj4 & 0x0Fu) | ((qjm4 >> 6) << 4);
                        miv = (qj4 >> 4) | ((qj >> 6) << 4);
                    }
                    simd<int32_t, 16> sci, mii;
                    sci.template bit_cast_view<uint32_t>() = scv;
                    mii.template bit_cast_view<uint32_t>() = miv;
                    simd<float, 16> step = df * convert<float>(sci);
                    simd<float, 16> offn = dmf * convert<float>(mii);
                    const uint32_t qs_off = blockoff + 48u + (uint32_t)((sb >> 1) * 32);
                    const uint32_t qh_off = blockoff + 16u;
                    simd<uint32_t, 16> oq, oqh;
#pragma unroll
                    for (int n = 0; n < 16; n++) {
                       oq[n] = woff[n] + qs_off;
                        oqh[n] = woff[n] + qh_off;
                    }
                    simd<uint32_t, 128> qsraw = xesimd::lsc_gather<uint32_t, 8, xesimd::lsc_data_size::u32,
                        kCached, kCached, 16, uint32_t>((const uint32_t *)wbase, oq);
                    simd<uint32_t, 128> qhraw = xesimd::lsc_gather<uint32_t, 8, xesimd::lsc_data_size::u32,
                        kCached, kCached, 16, uint32_t>((const uint32_t *)wbase, oqh);
                    simd<uint8_t, 512> qsb, qhb;
                    qsb.template bit_cast_view<uint32_t>() = qsraw;
                    qhb.template bit_cast_view<uint32_t>() = qhraw;
                    const uint32_t nsh = (sb & 1) ? 4u : 0u;
                    simd<uint8_t, 512> v = ((qsb >> nsh) & 0x0Fu) |
                                           (((qhb >> (uint32_t)sb) & 0x01u) << 4);
                    simd<int8_t, 512> bt;
                    bt.template bit_cast_view<uint8_t>() = v;
                    simd<uint32_t, 128> bt32;
                    bt32.template bit_cast_view<int8_t>() = bt;
                    if constexpr (Use2D) {
                        const int k0 = b * 256 + sb * 32;
                        xesimd::config_2d_mem_access<int8_t, 32, 8, 1> pay0(
                            cq, (uint32_t)K - 1u, (uint32_t)rows_total - 1u, (uint32_t)K - 1u, k0, mrow);
                        simd<int8_t, 8 * 32> a0 = xesimd::lsc_load_2d<int8_t, 32, 8, 1, false, false,
                            kCached, kCached>(pay0);
                        simd<int32_t, 8 * 16> dot0 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                            simd<int32_t, 8 * 16>(0), bt, a0);
                        simd<int32_t, 8 * 16> dot1(0);
                        if (has_hi) {
                            xesimd::config_2d_mem_access<int8_t, 32, 8, 1> pay1(
                                cq, (uint32_t)K - 1u, (uint32_t)rows_total - 1u, (uint32_t)K - 1u, k0, mrow + 8);
                            simd<int8_t, 8 * 32> a1 = xesimd::lsc_load_2d<int8_t, 32, 8, 1, false, false,
                                kCached, kCached>(pay1);
                            dot1 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                                simd<int32_t, 8 * 16>(0), bt, a1);
                        }
                        const int gidx = b * 8 + sb;
#pragma unroll
                        for (int m = 0; m < 8; m++) {
                            simd<int32_t, 16> i0 = dot0.template select<16, 1>(m * 16);
                            const float asa0 = bc_f16_to_f32(ca[(size_t)(mrow + m) * (size_t)ng + (size_t)gidx]);
                            const float xs0 = cx[(size_t)(mrow + m) * (size_t)ng + (size_t)gidx];
                            acc0[0][m] += asa0 * (step * convert<float>(i0) - offn * xs0);
                            if (has_hi) {
                                simd<int32_t, 16> i1 = dot1.template select<16, 1>(m * 16);
                                const float asa1 = bc_f16_to_f32(ca[(size_t)(mrow + 8 + m) * (size_t)ng + (size_t)gidx]);
                                const float xs1 = cx[(size_t)(mrow + 8 + m) * (size_t)ng + (size_t)gidx];
                                acc1[0][m] += asa1 * (step * convert<float>(i1) - offn * xs1);
                            }
                        }
                    } else {
                        const int k0 = b * 256 + sb * 32;
                        simd<int8_t, 8 * 32> a0 = dpas_load_a_i8(cq, K, mrow, k0);
                        simd<int8_t, 8 * 32> a1;
                        if (has_hi) a1 = dpas_load_a_i8(cq, K, mrow + 8, k0);
                        simd<int8_t, 8 * 32> tb0 = dpas_s8_tile_n8<0>(bt32);
                        simd<int8_t, 8 * 32> tb1 = dpas_s8_tile_n8<1>(bt32);
                        simd<int32_t, 64> d00 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                            simd<int32_t, 64>(0), tb0, a0);
                        simd<int32_t, 64> d01 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                            simd<int32_t, 64>(0), tb1, a0);
                        simd<int32_t, 64> d10(0), d11(0);
                        if (has_hi) {
                            d10 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                                simd<int32_t, 64>(0), tb0, a1);
                            d11 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                                simd<int32_t, 64>(0), tb1, a1);
                        }
                        const int gidx = b * 8 + sb;
                        simd<float, 8> step0 = step.template select<8, 1>(0);
                        simd<float, 8> step1 = step.template select<8, 1>(8);
                        simd<float, 8> off0 = offn.template select<8, 1>(0);
                        simd<float, 8> off1 = offn.template select<8, 1>(8);
#pragma unroll
                        for (int m = 0; m < 8; m++) {
                            const float asa0 = bc_f16_to_f32(ca[(size_t)(mrow + m) * (size_t)ng + (size_t)gidx]);
                            const float xs0 = cx[(size_t)(mrow + m) * (size_t)ng + (size_t)gidx];
                            simd<int32_t, 8> i00 = d00.template select<8, 1>(m * 8);
                            simd<int32_t, 8> i01 = d01.template select<8, 1>(m * 8);
                            acc0[0][m] += asa0 * (step0 * convert<float>(i00) - off0 * xs0);
                            acc0[1][m] += asa0 * (step1 * convert<float>(i01) - off1 * xs0);
                            if (has_hi) {
                                const float asa1 = bc_f16_to_f32(ca[(size_t)(mrow + 8 + m) * (size_t)ng + (size_t)gidx]);
                                const float xs1 = cx[(size_t)(mrow + 8 + m) * (size_t)ng + (size_t)gidx];
                                simd<int32_t, 8> i10 = d10.template select<8, 1>(m * 8);
                                simd<int32_t, 8> i11 = d11.template select<8, 1>(m * 8);
                                acc1[0][m] += asa1 * (step0 * convert<float>(i10) - off0 * xs1);
                                acc1[1][m] += asa1 * (step1 * convert<float>(i11) - off1 * xs1);
                            }
                        }
                    }
                }
            }
            if constexpr (Use2D) {
#pragma unroll
                for (int m = 0; m < 8; m++) {
                    const int pos = pt * 16 + m;
                    if (pos < pe) {
                        const int pid = pair[p_first + pos];
                        xesimd::lsc_scatter<float, 16, xesimd::lsc_data_size::u32, xesimd::cache_hint::none,
                            xesimd::cache_hint::none, 1, uint32_t>(
                            out + (size_t)pid * (size_t)out_stride + (size_t)col0, 0u, acc0[0][m]);
                    }
                    const int pos1 = pt * 16 + 8 + m;
                    if (pos1 < pe) {
                        const int pid = pair[p_first + pos1];
                        xesimd::lsc_scatter<float, 16, xesimd::lsc_data_size::u32, xesimd::cache_hint::none,
                            xesimd::cache_hint::none, 1, uint32_t>(
                            out + (size_t)pid * (size_t)out_stride + (size_t)col0, 0u, acc1[0][m]);
                    }
                }
            } else {
#pragma unroll
                for (int m = 0; m < 8; m++) {
                    const int pos = pt * 16 + m;
                    if (pos < pe) {
                        const int pid = pair[p_first + pos];
                        float *po = out + (size_t)pid * (size_t)out_stride + (size_t)col0;
                        dpas_scatter8(po, acc0[0][m]);
                        dpas_scatter8(po + 8, acc0[1][m]);
                    }
                    const int pos1 = pt * 16 + 8 + m;
                    if (pos1 < pe) {
                        const int pid = pair[p_first + pos1];
                        float *po = out + (size_t)pid * (size_t)out_stride + (size_t)col0;
                        dpas_scatter8(po, acc1[0][m]);
                        dpas_scatter8(po + 8, acc1[1][m]);
                    }
                }
            }
        }
    }
};


// Raw Q5_K/Q6_K down DPAS kernels used on Xe-HPG.  A work-item owns one
// 8-column strip (NC=8, 128-GRF; the NC=16 template is lower A-traffic on
// paper but spills 3.4-5.2 KiB in IGC AOT and is not launched); each processes
// up to 32 pair rows (four 8-row DPAS halves).
// Weights are gathered once per raw block/half into the 64/128-dword B layout,
// B-tile bytes are decoded with word-level SWAR masks, and activation scales
// are staged transposed ([group][row]) so each row group reads them with one
// contiguous block_load.  The gather helper composes a 32-byte/chunk 8/16-column
// plane for both 4-byte-aligned and 2-mod-4 odd Q6_K blocks.
template <int NC>
SYCL_ESIMD_FUNCTION static inline simd<uint32_t, 8 * NC> dpas_gather32_n(
        const uint8_t *base, const simd<uint32_t, NC> &woff, uint32_t off) {
    if ((off & 3u) == 0u) {
        simd<uint32_t, NC> og;
#pragma unroll
        for (int n = 0; n < NC; n++) og[n] = woff[n] + off;
        return xesimd::lsc_gather<uint32_t, 8, xesimd::lsc_data_size::u32, kCached, kCached, NC,
                                  uint32_t>((const uint32_t *)base, og);
    }
    simd<uint32_t, NC> og0, og1;
#pragma unroll
    for (int n = 0; n < NC; n++) {
        og0[n] = woff[n] + off - 2u;
        og1[n] = woff[n] + off + 2u;
    }
    simd<uint32_t, 8 * NC> r0 = xesimd::lsc_gather<uint32_t, 8, xesimd::lsc_data_size::u32, kCached,
                                                    kCached, NC, uint32_t>((const uint32_t *)base, og0);
    simd<uint32_t, 8 * NC> r1 = xesimd::lsc_gather<uint32_t, 8, xesimd::lsc_data_size::u32, kCached,
                                                    kCached, NC, uint32_t>((const uint32_t *)base, og1);
    simd<uint16_t, 16 * NC> u0, u1;
    u0.template bit_cast_view<uint32_t>() = r0;
    u1.template bit_cast_view<uint32_t>() = r1;
    simd<uint16_t, 8 * NC> lo = u0.template select<8 * NC, 2>(1);
    simd<uint16_t, 8 * NC> hi = u1.template select<8 * NC, 2>(0);
    simd<uint16_t, 16 * NC> out;
    out.template select<8 * NC, 2>(0) = lo;
    out.template select<8 * NC, 2>(1) = hi;
    simd<uint32_t, 8 * NC> rs;
    rs.template bit_cast_view<uint16_t>() = out;
    return rs;
}

template <template <bool, int> class K, int NC, typename... Args>
static void dpas_launch_n(sycl::queue &q, size_t nwk, bool use2d, Args &&...args) {
    if (use2d) {
        q.parallel_for(sycl::nd_range<1>(nwk, 1), K<true, NC>{args...});
    } else {
        q.parallel_for(sycl::nd_range<1>(nwk, 1), K<false, NC>{args...});
    }
}

template <bool Use2D, int NC>
struct DpasQ5DownN {
    const uint8_t *bank;
    const int32_t *slot_map;
    const int32_t *off;
    const int32_t *pair;
    const int32_t *active;
    const int32_t *n_active;
    const int8_t *cq;
    const float *asaT;
    const float *xsT;
    float *out;
    size_t slot_stride;
    int K, N, ng, out_stride, rb, nblk, rows_total;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int NT = NC / 8;
        const int gid = (int)it.get_group(0);
        const int ia = gid / nblk;
        const int cb = gid - ia * nblk;
        if (ia >= n_active[0]) return;
        const int e = active[ia];
        const int slot = slot_map[e];
        if (slot < 0) return;
        const int p_first = off[e];
        const int pe = off[e + 1] - p_first;
        if (pe <= 0) return;
        const int col0 = cb * NC;
        if (col0 + NC > N) return;
        const uint8_t *wbase = bank + (size_t)slot * slot_stride;
        simd<uint32_t, NC> woff;
#pragma unroll
        for (int n = 0; n < NC; n++) woff[n] = (uint32_t)((size_t)(col0 + n) * (size_t)rb);
        const int nb = K / 256;
        for (int pt = 0; pt * 32 < pe; pt++) {
            const int pbase = pt * 32;
            const int mrow = p_first + pbase;
            simd<float, 8> acc[4][NT][8];
#pragma unroll
            for (int h = 0; h < 4; h++)
#pragma unroll
                for (int gt = 0; gt < NT; gt++)
#pragma unroll
                    for (int m = 0; m < 8; m++) acc[h][gt][m] = 0.f;
            for (int b = 0; b < nb; b++) {
                const uint32_t blockoff = (uint32_t)(b * 176);
                simd<uint32_t, NC> od, odm;
#pragma unroll
                for (int n = 0; n < NC; n++) {
                    od[n] = woff[n] + blockoff;
                    odm[n] = woff[n] + blockoff + 2u;
                }
                simd<uint16_t, NC> d16 = xesimd::lsc_gather<uint16_t, 1, xesimd::lsc_data_size::u16,
                    kCached, kCached, NC, uint32_t>((const uint16_t *)wbase, od);
                simd<uint16_t, NC> m16 = xesimd::lsc_gather<uint16_t, 1, xesimd::lsc_data_size::u16,
                    kCached, kCached, NC, uint32_t>((const uint16_t *)wbase, odm);
                simd<sycl::half, NC> dh, dmh;
                dh.template bit_cast_view<uint16_t>() = d16;
                dmh.template bit_cast_view<uint16_t>() = m16;
                simd<float, NC> df = convert<float>(dh);
                simd<float, NC> dmf = convert<float>(dmh);
                simd<uint32_t, NC> oh;
#pragma unroll
                for (int n = 0; n < NC; n++) oh[n] = woff[n] + blockoff;
                simd<uint32_t, 4 * NC> hraw = xesimd::lsc_gather<uint32_t, 4, xesimd::lsc_data_size::u32,
                    kCached, kCached, NC, uint32_t>((const uint32_t *)wbase, oh);
                simd<uint32_t, NC> h1 = hraw.template select<NC, 1>(NC);
                simd<uint32_t, NC> h2 = hraw.template select<NC, 1>(2 * NC);
                simd<uint32_t, NC> h3 = hraw.template select<NC, 1>(3 * NC);
                simd<uint32_t, 8 * NC> qhraw = dpas_gather32_n<NC>(wbase, woff, blockoff + 16u);
                for (int c = 0; c < 4; c++) {
                    simd<uint32_t, 8 * NC> qsraw = dpas_gather32_n<NC>(wbase, woff, blockoff + 48u + (uint32_t)(c * 32));
                    for (int eo = 0; eo < 2; eo++) {
                        const int sb = 2 * c + eo;
                        const uint32_t nsh = eo ? 4u : 0u;
                        simd<uint32_t, 8 * NC> nib = (qsraw >> nsh) & 0x0F0F0F0Fu;
                        simd<uint32_t, 8 * NC> hi = ((qhraw >> (uint32_t)sb) & 0x01010101u) << 4;
                        simd<uint32_t, 8 * NC> vd = nib | hi;
                        simd<int8_t, 256> bt[NT];
                        if constexpr (NC == 8) {
                            bt[0].template bit_cast_view<uint32_t>() = vd;
                        } else {
                            simd<uint32_t, 128> b16 = vd;
                            bt[0] = dpas_s8_tile_n8<0>(b16);
                            bt[1] = dpas_s8_tile_n8<1>(b16);
                        }
                        simd<uint32_t, NC> scv, miv;
                        if (sb < 4) {
                            const uint32_t sh = (uint32_t)(8 * sb);
                            simd<uint32_t, NC> qj = (h1 >> sh) & 0xFFu;
                            simd<uint32_t, NC> qj4 = (h2 >> sh) & 0xFFu;
                            scv = qj & 63u;
                            miv = qj4 & 63u;
                        } else {
                            const uint32_t sh = (uint32_t)(8 * (sb - 4));
                            simd<uint32_t, NC> qj = (h2 >> sh) & 0xFFu;
                            simd<uint32_t, NC> qj4 = (h3 >> sh) & 0xFFu;
                            simd<uint32_t, NC> qjm4 = (h1 >> sh) & 0xFFu;
                            scv = (qj4 & 0x0Fu) | ((qjm4 >> 6) << 4);
                            miv = (qj4 >> 4) | ((qj >> 6) << 4);
                        }
                        simd<int32_t, NC> sci, mii;
                        sci.template bit_cast_view<uint32_t>() = scv;
                        mii.template bit_cast_view<uint32_t>() = miv;
                        simd<float, NC> step = df * convert<float>(sci);
                        simd<float, NC> offn = dmf * convert<float>(mii);
                        const int k0 = b * 256 + sb * 32;
                        const int gidx = b * 8 + sb;
#pragma unroll
                        for (int h = 0; h < 4; h++) {
                            if (pbase + h * 8 >= pe) continue;
                            const int r0 = mrow + h * 8;
                            simd<int8_t, 256> a_t;
                            if constexpr (Use2D) {
                                xesimd::config_2d_mem_access<int8_t, 32, 8, 1> pay(
                                    cq, (uint32_t)K - 1u, (uint32_t)rows_total - 1u, (uint32_t)K - 1u,
                                    k0, r0);
                                a_t = xesimd::lsc_load_2d<int8_t, 32, 8, 1, false, false, kCached,
                                    kCached>(pay);
                            } else {
                                a_t = dpas_load_a_i8(cq, K, r0, k0);
                            }
                            const size_t arow = (size_t)gidx * (size_t)rows_total + (size_t)r0;
                            simd<float, 8> a8 = block_load<float, 8>(asaT + arow);
                            simd<float, 8> x8 = block_load<float, 8>(xsT + arow);
#pragma unroll
                            for (int gt = 0; gt < NT; gt++) {
                                simd<int32_t, 64> d = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                                    simd<int32_t, 64>(0), bt[gt], a_t);
                                simd<float, 8> step_t, off_t;
                                if constexpr (NC == 8) {
                                    step_t = step;
                                    off_t = offn;
                                } else {
                                    step_t = step.template select<8, 1>(gt * 8);
                                    off_t = offn.template select<8, 1>(gt * 8);
                                }
#pragma unroll
                                for (int m = 0; m < 8; m++) {
                                    const float asa = (float)a8[m];
                                    const float xs = (float)x8[m];
                                    simd<int32_t, 8> iv = d.template select<8, 1>(m * 8);
                                    acc[h][gt][m] += asa * (step_t * convert<float>(iv) - off_t * xs);
                                }
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int h = 0; h < 4; h++) {
                if (pbase + h * 8 >= pe) continue;
#pragma unroll
                for (int m = 0; m < 8; m++) {
                    const int pos = pbase + h * 8 + m;
                    if (pos >= pe) continue;
                    const int pid = pair[p_first + pos];
                    float *po = out + (size_t)pid * (size_t)out_stride + (size_t)col0;
#pragma unroll
                    for (int gt = 0; gt < NT; gt++) dpas_scatter8(po + gt * 8, acc[h][gt][m]);
                }
            }
        }
    }
};

template <bool Use2D, int NC>
struct DpasQ6DownN {
    const uint8_t *bank;
    const int32_t *slot_map;
    const int32_t *off;
    const int32_t *pair;
    const int32_t *active;
    const int32_t *n_active;
    const int8_t *cq;
    const float *asaT;
    float *out;
    size_t slot_stride;
    int K, N, ng, out_stride, rb, nblk, rows_total;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int NT = NC / 8;
        const int gid = (int)it.get_group(0);
        const int ia = gid / nblk;
        const int cb = gid - ia * nblk;
        if (ia >= n_active[0]) return;
        const int e = active[ia];
        const int slot = slot_map[e];
        if (slot < 0) return;
        const int p_first = off[e];
        const int pe = off[e + 1] - p_first;
        if (pe <= 0) return;
        const int col0 = cb * NC;
        if (col0 + NC > N) return;
        const uint8_t *wbase = bank + (size_t)slot * slot_stride;
        simd<uint32_t, NC> woff;
#pragma unroll
        for (int n = 0; n < NC; n++) woff[n] = (uint32_t)((size_t)(col0 + n) * (size_t)rb);
        const int nb = K / 256;
        for (int pt = 0; pt * 32 < pe; pt++) {
            const int pbase = pt * 32;
            const int mrow = p_first + pbase;
            simd<float, 8> acc[4][NT][8];
#pragma unroll
            for (int h = 0; h < 4; h++)
#pragma unroll
                for (int gt = 0; gt < NT; gt++)
#pragma unroll
                    for (int m = 0; m < 8; m++) acc[h][gt][m] = 0.f;
            for (int b = 0; b < nb; b++) {
                const uint32_t blockoff = (uint32_t)(b * 210);
                simd<uint32_t, NC> od;
#pragma unroll
                for (int n = 0; n < NC; n++) od[n] = woff[n] + blockoff + 208u;
                simd<uint16_t, NC> d16 = xesimd::lsc_gather<uint16_t, 1, xesimd::lsc_data_size::u16,
                    kCached, kCached, NC, uint32_t>((const uint16_t *)wbase, od);
                simd<sycl::half, NC> dh;
                dh.template bit_cast_view<uint16_t>() = d16;
                simd<float, NC> df = convert<float>(dh);
                for (int hb = 0; hb < 2; hb++) {
                    simd<uint32_t, 8 * NC> qhraw = dpas_gather32_n<NC>(
                        wbase, woff, blockoff + 128u + (uint32_t)(hb * 32));
                    simd<uint32_t, 8 * NC> ql0raw = dpas_gather32_n<NC>(
                        wbase, woff, blockoff + (uint32_t)(hb * 64));
                    simd<uint32_t, 8 * NC> ql1raw = dpas_gather32_n<NC>(
                        wbase, woff, blockoff + (uint32_t)(hb * 64 + 32));
                    for (int j = 0; j < 4; j++) {
                        const uint32_t nib = (j >= 2) ? 4u : 0u;
                        const uint32_t qhs = (uint32_t)(2 * j);
                        const simd<uint32_t, 8 * NC> &qlv = (j & 1) ? ql1raw : ql0raw;
                        simd<uint32_t, 8 * NC> v = ((qlv >> nib) & 0x0F0F0F0Fu) |
                                                   (((qhraw >> qhs) & 0x03030303u) << 4);
                        simd<uint32_t, 8 * NC> b20;
                        b20 = 0x20202020u;
                        simd<uint32_t, 8 * NC> neg = (((b20 ^ (v & b20)) >> 5)) * 0xE0u;
                        simd<uint32_t, 8 * NC> sv = (v & 0x1F1F1F1Fu) | neg;
                        simd<uint32_t, 8 * NC> blo_dw, bhi_dw;
                        simd<uint32_t, 4 * NC> z4;
                        z4 = 0u;
                        blo_dw = sv;
                        blo_dw.template select<4 * NC, 1>(4 * NC) = z4;
                        bhi_dw = sv;
                        bhi_dw.template select<4 * NC, 1>(0) = z4;
                        simd<int8_t, 256> blo_t[NT], bhi_t[NT];
                        if constexpr (NC == 8) {
                            blo_t[0].template bit_cast_view<uint32_t>() = blo_dw;
                            bhi_t[0].template bit_cast_view<uint32_t>() = bhi_dw;
                        } else {
                            blo_t[0] = dpas_s8_tile_n8<0>(blo_dw);
                            blo_t[1] = dpas_s8_tile_n8<1>(blo_dw);
                            bhi_t[0] = dpas_s8_tile_n8<0>(bhi_dw);
                            bhi_t[1] = dpas_s8_tile_n8<1>(bhi_dw);
                        }
                        const int sc_rel = (int)blockoff + 192 + hb * 8 + 2 * j;
                        const int sc_al = sc_rel & ~3;
                        const int sc_sh = (sc_rel & 3) * 8;
                        simd<uint32_t, NC> osc;
#pragma unroll
                        for (int n = 0; n < NC; n++) osc[n] = woff[n] + (uint32_t)sc_al;
                        simd<uint32_t, NC> sw = xesimd::lsc_gather<uint32_t, 1, xesimd::lsc_data_size::u32,
                            kCached, kCached, NC, uint32_t>((const uint32_t *)wbase, osc);
                        simd<int32_t, NC> sv0, sv1;
                        sv0.template bit_cast_view<uint32_t>() = (sw >> (uint32_t)sc_sh) & 0xFFu;
                        sv1.template bit_cast_view<uint32_t>() =
                            (sw >> (uint32_t)(sc_sh + 8)) & 0xFFu;
                        sv0 = (sv0 << 24) >> 24;
                        sv1 = (sv1 << 24) >> 24;
                        simd<float, NC> st0 = df * convert<float>(sv0);
                        simd<float, NC> st1 = df * convert<float>(sv1);
                        const int k0 = b * 256 + hb * 128 + j * 32;
                        const int gidx = b * 8 + hb * 4 + j;
#pragma unroll
                        for (int h = 0; h < 4; h++) {
                            if (pbase + h * 8 >= pe) continue;
                            const int r0 = mrow + h * 8;
                            simd<int8_t, 256> a_t;
                            if constexpr (Use2D) {
                                xesimd::config_2d_mem_access<int8_t, 32, 8, 1> pay(
                                    cq, (uint32_t)K - 1u, (uint32_t)rows_total - 1u, (uint32_t)K - 1u,
                                    k0, r0);
                                a_t = xesimd::lsc_load_2d<int8_t, 32, 8, 1, false, false, kCached,
                                    kCached>(pay);
                            } else {
                                a_t = dpas_load_a_i8(cq, K, r0, k0);
                            }
                            const size_t arow = (size_t)gidx * (size_t)rows_total + (size_t)r0;
                            simd<float, 8> a8 = block_load<float, 8>(asaT + arow);
#pragma unroll
                            for (int gt = 0; gt < NT; gt++) {
                                simd<float, 8> st0_t, st1_t;
                                if constexpr (NC == 8) {
                                    st0_t = st0;
                                    st1_t = st1;
                                } else {
                                    st0_t = st0.template select<8, 1>(gt * 8);
                                    st1_t = st1.template select<8, 1>(gt * 8);
                                }
                                simd<int32_t, 64> d0 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                                    simd<int32_t, 64>(0), blo_t[gt], a_t);
#pragma unroll
                                for (int m = 0; m < 8; m++) {
                                    const float asa = (float)a8[m];
                                    simd<int32_t, 8> iv = d0.template select<8, 1>(m * 8);
                                    acc[h][gt][m] += asa * (st0_t * convert<float>(iv));
                                }
                                simd<int32_t, 64> d1 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                                    simd<int32_t, 64>(0), bhi_t[gt], a_t);
#pragma unroll
                                for (int m = 0; m < 8; m++) {
                                    const float asa = (float)a8[m];
                                    simd<int32_t, 8> iv = d1.template select<8, 1>(m * 8);
                                    acc[h][gt][m] += asa * (st1_t * convert<float>(iv));
                                }
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int h = 0; h < 4; h++) {
                if (pbase + h * 8 >= pe) continue;
#pragma unroll
                for (int m = 0; m < 8; m++) {
                    const int pos = pbase + h * 8 + m;
                    if (pos >= pe) continue;
                    const int pid = pair[p_first + pos];
                    float *po = out + (size_t)pid * (size_t)out_stride + (size_t)col0;
#pragma unroll
                    for (int gt = 0; gt < NT; gt++) dpas_scatter8(po + gt * 8, acc[h][gt][m]);
                }
            }
        }
    }
};

template <bool Use2D>
struct DpasGuCb4I8 {
    const uint8_t *bank_g;
    const int32_t *tile_poff;
    const int32_t *tile_csr;
    const int32_t *tile_gu;
    const int8_t *cq;
    const uint16_t *ca;
    float *gu_pad;
    size_t vb;
    int K, N2, ng, rows_total, gu_rows_total, nblocks;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int gid = (int)it.get_group(0);
        const int tile = gid / nblocks, nb = gid - tile * nblocks;
        const int poff = tile_poff[tile];
        const int mrow = tile_csr[tile];
        const int yrow = tile_gu[tile];
        const int col0 = nb * 16;
        const uint8_t *wplane = bank_g + (size_t)poff;
        const sycl::half *scp = reinterpret_cast<const sycl::half *>(wplane + vb);
        const uint32_t k2 = (uint32_t)(K / 2);
        simd<int8_t, 16> lut;
#pragma unroll
        for (int i = 0; i < 16; i++) lut[i] = kIq4Lut[i];
        using acc_t = std::conditional_t<Use2D, simd<float, 16>, simd<float, 8>>;
        acc_t acc0[Use2D ? 1 : 2][8], acc1[Use2D ? 1 : 2][8];
        if constexpr (Use2D) {
#pragma unroll
            for (int m = 0; m < 8; m++) {
                acc0[0][m] = 0.f;
                acc1[0][m] = 0.f;
            }
        } else {
#pragma unroll
            for (int s = 0; s < 2; s++)
#pragma unroll
                for (int m = 0; m < 8; m++) {
                    acc0[s][m] = 0.f;
                    acc1[s][m] = 0.f;
                }
        }
        for (int g = 0; g < ng; g++) {
            simd<uint32_t, 16> og;
#pragma unroll
            for (int n = 0; n < 16; n++)
                og[n] = (uint32_t)((size_t)(col0 + n) * (size_t)k2) + (uint32_t)(g * 16);
            simd<uint32_t, 64> raw = xesimd::lsc_gather<uint32_t, 4, xesimd::lsc_data_size::u32,
                kCached, kCached, 16, uint32_t>((const uint32_t *)wplane, og);
            simd<uint32_t, 128> bt32;
#pragma unroll
            for (int js = 0; js < 4; js++) {
                simd<uint32_t, 16> sv = raw.template select<16, 1>(js * 16);
                simd<uint8_t, 64> sb;
                sb.template bit_cast_view<uint32_t>() = sv;
                simd<uint8_t, 64> lo = sb & 0x0Fu;
                simd<uint8_t, 64> hi = sb >> 4u;
                simd<uint16_t, 64> loi = convert<uint16_t>(lo);
                simd<uint16_t, 64> hii = convert<uint16_t>(hi);
                simd<int8_t, 64> lov = lut.template iselect<64>(loi);
                simd<int8_t, 64> hiv = lut.template iselect<64>(hii);
                simd<int8_t, 64> tlo, thi;
                tlo.template select<16, 4>(0) = lov.template select<16, 4>(0);
                tlo.template select<16, 4>(1) = hiv.template select<16, 4>(0);
                tlo.template select<16, 4>(2) = lov.template select<16, 4>(1);
                tlo.template select<16, 4>(3) = hiv.template select<16, 4>(1);
                thi.template select<16, 4>(0) = lov.template select<16, 4>(2);
                thi.template select<16, 4>(1) = hiv.template select<16, 4>(2);
                thi.template select<16, 4>(2) = lov.template select<16, 4>(3);
                thi.template select<16, 4>(3) = hiv.template select<16, 4>(3);
                simd<uint32_t, 16> dlo, dhi;
                dlo.template bit_cast_view<int8_t>() = tlo;
                dhi.template bit_cast_view<int8_t>() = thi;
                bt32.template select<16, 1>((2 * js) * 16) = dlo;
                bt32.template select<16, 1>((2 * js + 1) * 16) = dhi;
            }
            simd<int8_t, 512> bt;
            bt.template bit_cast_view<uint32_t>() = bt32;
            const int k0 = g * 32;
            if constexpr (Use2D) {
                xesimd::config_2d_mem_access<int8_t, 32, 8, 1> pay0(
                    cq, (uint32_t)K - 1u, (uint32_t)rows_total - 1u, (uint32_t)K - 1u, k0, mrow);
                simd<int8_t, 8 * 32> a0 = xesimd::lsc_load_2d<int8_t, 32, 8, 1, false, false,
                    kCached, kCached>(pay0);
                xesimd::config_2d_mem_access<int8_t, 32, 8, 1> pay1(
                    cq, (uint32_t)K - 1u, (uint32_t)rows_total - 1u, (uint32_t)K - 1u, k0, mrow + 8);
                simd<int8_t, 8 * 32> a1 = xesimd::lsc_load_2d<int8_t, 32, 8, 1, false, false,
                    kCached, kCached>(pay1);
                simd<int32_t, 8 * 16> d0 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                    simd<int32_t, 8 * 16>(0), bt, a0);
                simd<int32_t, 8 * 16> d1 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                    simd<int32_t, 8 * 16>(0), bt, a1);
                simd<sycl::half, 16> sh = block_load<sycl::half, 16>(scp + (size_t)g * (size_t)N2 + (size_t)col0);
                simd<float, 16> sv = convert<float>(sh);
#pragma unroll
                for (int m = 0; m < 8; m++) {
                    simd<int32_t, 16> i0 = d0.template select<16, 1>(m * 16);
                    simd<int32_t, 16> i1 = d1.template select<16, 1>(m * 16);
                    const float asa0 = bc_f16_to_f32(ca[(size_t)(mrow + m) * (size_t)ng + (size_t)g]);
                    const float asa1 = bc_f16_to_f32(ca[(size_t)(mrow + 8 + m) * (size_t)ng + (size_t)g]);
                    acc0[0][m] += (sv * asa0) * convert<float>(i0);
                    acc1[0][m] += (sv * asa1) * convert<float>(i1);
                }
            } else {
                simd<int8_t, 8 * 32> a0 = dpas_load_a_i8(cq, K, mrow, k0);
                simd<int8_t, 8 * 32> a1 = dpas_load_a_i8(cq, K, mrow + 8, k0);
                simd<int8_t, 8 * 32> tb0 = dpas_s8_tile_n8<0>(bt32);
                simd<int8_t, 8 * 32> tb1 = dpas_s8_tile_n8<1>(bt32);
                simd<int32_t, 64> d00 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                    simd<int32_t, 64>(0), tb0, a0);
                simd<int32_t, 64> d01 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                    simd<int32_t, 64>(0), tb1, a0);
                simd<int32_t, 64> d10 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                    simd<int32_t, 64>(0), tb0, a1);
                simd<int32_t, 64> d11 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                    simd<int32_t, 64>(0), tb1, a1);
#pragma unroll
                for (int s = 0; s < 2; s++) {
                    const int colsub = col0 + s * 8;
                    simd<sycl::half, 8> sh = block_load<sycl::half, 8>(
                        scp + (size_t)g * (size_t)N2 + (size_t)colsub);
                    simd<float, 8> sv = convert<float>(sh);
                    simd<int32_t, 64> dt0 = s ? d01 : d00;
                    simd<int32_t, 64> dt1 = s ? d11 : d10;
#pragma unroll
                    for (int m = 0; m < 8; m++) {
                        simd<int32_t, 8> i0 = dt0.template select<8, 1>(m * 8);
                        simd<int32_t, 8> i1 = dt1.template select<8, 1>(m * 8);
                        const float asa0 = bc_f16_to_f32(ca[(size_t)(mrow + m) * (size_t)ng + (size_t)g]);
                        const float asa1 = bc_f16_to_f32(ca[(size_t)(mrow + 8 + m) * (size_t)ng + (size_t)g]);
                        acc0[s][m] += (sv * asa0) * convert<float>(i0);
                        acc1[s][m] += (sv * asa1) * convert<float>(i1);
                    }
                }
            }
        }
        if constexpr (Use2D) {
            simd<float, 8 * 16> outv0, outv1;
#pragma unroll
            for (int m = 0; m < 8; m++) {
                outv0.template select<16, 1>(m * 16) = acc0[0][m];
                outv1.template select<16, 1>(m * 16) = acc1[0][m];
            }
            xesimd::lsc_store_2d<float, 16, 8, kWriteBack, kWriteBack>(
                gu_pad, (uint32_t)N2 * 4u - 1u, (uint32_t)gu_rows_total - 1u, (uint32_t)N2 * 4u - 1u,
                (uint32_t)col0, (uint32_t)yrow, outv0);
            xesimd::lsc_store_2d<float, 16, 8, kWriteBack, kWriteBack>(
                gu_pad, (uint32_t)N2 * 4u - 1u, (uint32_t)gu_rows_total - 1u, (uint32_t)N2 * 4u - 1u,
                (uint32_t)col0, (uint32_t)(yrow + 8), outv1);
        } else {
#pragma unroll
            for (int s = 0; s < 2; s++) {
                const int colsub = col0 + s * 8;
#pragma unroll
                for (int m = 0; m < 8; m++) {
                    block_store<float, 8>(
                        gu_pad + (size_t)(yrow + m) * (size_t)N2 + (size_t)colsub, acc0[s][m]);
                    block_store<float, 8>(
                        gu_pad + (size_t)(yrow + 8 + m) * (size_t)N2 + (size_t)colsub, acc1[s][m]);
                }
            }
        }
    }
};

struct DnActI8 {
    const int8_t *xq;
    const uint16_t *asa;
    const int32_t *pair;
    int8_t *cq;
    uint16_t *ca;
    float *cx;
    int K, ng, n_pairs, top_k;
    void operator()(sycl::id<1> i) const {
        const int p = (int)((size_t)i[0] / (size_t)ng);
        const int g = (int)((size_t)i[0] - (size_t)p * (size_t)ng);
        int8_t *dst = cq + (size_t)p * (size_t)K + (size_t)g * 32;
        if (p >= n_pairs) {
#pragma unroll
            for (int k = 0; k < 32; k++) dst[k] = 0;
            ca[(size_t)p * (size_t)ng + (size_t)g] = 0;
            if (cx) cx[(size_t)p * (size_t)ng + (size_t)g] = 0.f;
            return;
        }
        const int pr = pair[p];
        const int row = top_k > 0 ? pr / top_k : pr;
        const int8_t *src = xq + (size_t)row * (size_t)K + (size_t)g * 32;
        int isum = 0;
#pragma unroll
        for (int k = 0; k < 32; k++) {
            dst[k] = src[k];
            isum += (int)src[k];
        }
        ca[(size_t)p * (size_t)ng + (size_t)g] = asa[(size_t)row * (size_t)ng + (size_t)g];
        if (cx) cx[(size_t)p * (size_t)ng + (size_t)g] = (float)isum;
    }
};

static void dpas_stage_csr_i8(sycl::queue &q, const dpas_csr_i8_view &v, int rows_total, int K,
                              int ng, const int8_t *xq, const uint16_t *asa, const int32_t *pair,
                              int n_pairs, int top_k) {
    q.parallel_for(sycl::range<1>((size_t)rows_total * (size_t)ng),
                   DnActI8{xq, asa, pair, v.cq, v.ca, v.cx, K, ng, n_pairs, top_k});
}

// Down-projection activation staging for the N8 DPAS kernels: CSR int8 xq
// plus transposed f32 asa/xs ([group][row]) so every 8-row group reads both
// with one contiguous 32-byte block load instead of eight strided rows.
struct DnActDownT {
    const int8_t *xq;
    const uint16_t *asa;
    const int32_t *pair;
    int8_t *cq;
    float *asaT;
    float *xsT;
    int K, ng, n_pairs, rows_total;
    void operator()(sycl::id<1> i) const {
        const int p = (int)((size_t)i[0] / (size_t)ng);
        const int g = (int)((size_t)i[0] - (size_t)p * (size_t)ng);
        int8_t *dst = cq + (size_t)p * (size_t)K + (size_t)g * 32;
        const size_t ti = (size_t)g * (size_t)rows_total + (size_t)p;
        if (p >= n_pairs) {
#pragma unroll
            for (int k = 0; k < 32; k++) dst[k] = 0;
            asaT[ti] = 0.f;
            if (xsT) xsT[ti] = 0.f;
            return;
        }
        const int row = pair[p];
        const int8_t *src = xq + (size_t)row * (size_t)K + (size_t)g * 32;
        int isum = 0;
#pragma unroll
        for (int k = 0; k < 32; k++) {
            dst[k] = src[k];
            isum += (int)src[k];
        }
        asaT[ti] = bc_f16_to_f32(asa[(size_t)row * (size_t)ng + (size_t)g]);
        if (xsT) xsT[ti] = (float)isum;
    }
};

// Down-projection activation staging directly from the f32 hidden tile
// (prefill down projection): quantizes each pair's 32-value group with the
// exact moe_actq_fast8 arithmetic (max/127 f16 scale, round+clamp, group sum)
// and writes the pair-major int8 tile plus transposed f32 scales/xsum in one
// launch, eliminating the separate moe_actq_launch and its xq round-trip.
struct DnActDownF32T {
    const float *h;
    const int32_t *pair;
    int8_t *cq;
    float *asaT;
    float *xsT;
    int K, ng, n_pairs, rows_total, h_stride;
    void operator()(sycl::id<1> i) const {
        const int p = (int)((size_t)i[0] / (size_t)ng);
        const int g = (int)((size_t)i[0] - (size_t)p * (size_t)ng);
        int8_t *dst = cq + (size_t)p * (size_t)K + (size_t)g * 32;
        const size_t ti = (size_t)g * (size_t)rows_total + (size_t)p;
        if (p >= n_pairs) {
#pragma unroll
            for (int k = 0; k < 32; k++) dst[k] = 0;
            asaT[ti] = 0.f;
            if (xsT) xsT[ti] = 0.f;
            return;
        }
        const int row = pair[p];
        const float *src = h + (size_t)row * (size_t)h_stride + (size_t)g * 32;
        float v[32];
#pragma unroll
        for (int c = 0; c < 8; c++) {
            const sycl::float4 x4 = *reinterpret_cast<const sycl::float4 *>(src + c * 4);
            v[c * 4 + 0] = x4.x();
            v[c * 4 + 1] = x4.y();
            v[c * 4 + 2] = x4.z();
            v[c * 4 + 3] = x4.w();
        }
        float mx = 0.f;
#pragma unroll
        for (int k = 0; k < 32; k++) mx = sycl::fmax(mx, sycl::fabs(v[k]));
        const float sc = mx > 0.f ? mx / 127.0f : 1.0f;
        const float inv = 1.0f / sc;
        uint32_t words[8];
        int isum = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            int qi[4];
#pragma unroll
            for (int c = 0; c < 4; c++) {
                int qv = (int)sycl::round(v[j * 4 + c] * inv);
                qi[c] = sycl::max(-127, sycl::min(127, qv));
                isum += qi[c];
            }
            words[j] = (uint32_t)(uint8_t)(int8_t)qi[0] | ((uint32_t)(uint8_t)(int8_t)qi[1] << 8)
                       | ((uint32_t)(uint8_t)(int8_t)qi[2] << 16)
                       | ((uint32_t)(uint8_t)(int8_t)qi[3] << 24);
        }
#pragma unroll
        for (int j = 0; j < 8; j++) *reinterpret_cast<uint32_t *>(dst + j * 4) = words[j];
        const float asaf = mx > 0.f ? (float)sycl::half(sc) : 0.f;
        asaT[ti] = asaf;
        if (xsT) xsT[ti] = (float)isum;
    }
};

struct dpas_down_act_bufs {
    int8_t *cq = nullptr;
    float *asaT = nullptr;
    float *xsT = nullptr;
};

static bool dpas_acquire_down_act(sycl::queue &q, size_t rows_total, int K, int ng, bool with_xsum,
                                  dpas_down_act_bufs &out) {
    LayerBufs snap;
    if (!dpas_scratch_acquire(q, snap, [&](LayerBufs &b, sycl::queue &qq) {
            if (!b.cb4_q8.ensure(qq, rows_total * (size_t)K)) return false;
            if (!b.asa_f.ensure(qq, rows_total * (size_t)ng * sizeof(float))) return false;
            if (with_xsum && !b.dn_xs.ensure(qq, rows_total * (size_t)ng * sizeof(float))) return false;
            return true;
        })) {
        return false;
    }
    out.cq = (int8_t *)snap.cb4_q8.p;
    out.asaT = (float *)snap.asa_f.p;
    out.xsT = with_xsum ? (float *)snap.dn_xs.p : nullptr;
    return out.cq && out.asaT && (!with_xsum || out.xsT);
}

static void dpas_stage_down_act(sycl::queue &q, const dpas_down_act_bufs &v, int rows_total, int K,
                                int ng, const int8_t *xq, const uint16_t *asa, const int32_t *pair,
                                int n_pairs) {
    q.parallel_for(sycl::range<1>((size_t)rows_total * (size_t)ng),
                   DnActDownT{xq, asa, pair, v.cq, v.asaT, v.xsT, K, ng, n_pairs, rows_total});
}

static void dpas_stage_down_act_f32(sycl::queue &q, const dpas_down_act_bufs &v, int rows_total, int K,
                                    int ng, const float *h, int h_stride, const int32_t *pair,
                                    int n_pairs) {
    q.parallel_for(sycl::range<1>((size_t)rows_total * (size_t)ng),
                   DnActDownF32T{h, pair, v.cq, v.asaT, v.xsT, K, ng, n_pairs, rows_total, h_stride});
}
} // namespace

void moe_dpas_release(sycl::queue &q) {
    std::lock_guard<std::mutex> lk(dpas_scratch_mutex());
    auto &bufs = dpas_scratch_map();
    auto it = bufs.find(&q);
    if (it == bufs.end()) {
        return;
    }
    it->second.release(q);
    bufs.erase(it);
}

bool moe_dpas_gate_up_layer_launch(sycl::queue & q, const uint8_t * bank_g, size_t gp,
                                   const int32_t * active_h, const int32_t * off_h, int nact_h,
                                   const int32_t * pair_dev, const int8_t * tok_xq, const uint16_t * tok_asa,
                                   const float * tok_xs, float * h, int h_stride, int rows_total, int K, int N,
                                   int np, int top_k) {
    if (!si::dev::has_dpas_for_queue(q)) {
        return false;
    }
    const int ng = K / 32;
    const int N2 = 2 * N;
    const int nblocks = N2 / 32;
    if (nblocks <= 0 || nact_h <= 0 || np <= 0) {
        return false;
    }
    dpas_tile_plan plan;
    if (!dpas_build_tile_plan(active_h, off_h, nact_h, 8, dpas_tile_key::expert, 0, plan)) {
        return false;
    }
    const size_t nt = plan.ntiles();
    const int gu_rows = plan.gu_rows;
    const size_t ngr = (size_t)gu_rows;
    if (si::env::flag("PF_Q4_DPAS_DBG")) {
        si::logf("[dpas] launch np=%d nact=%d ex=%zu ntiles=%zu gu_rows=%d ratio=%.2f nblocks=%d\n", np, nact_h,
                 plan.active_experts, nt, gu_rows, np > 0 ? (double)gu_rows / (double)np : 0.0, nblocks);
    }
    dpas_tile_bufs tiles;
    if (!dpas_acquire_tile_plan(q, plan, N2, tiles)) {
        return false;
    }
    dpas_u4_csr_bufs csr;
    if (!dpas_acquire_u4_csr(q, (size_t)rows_total, K, ng, csr)) {
        return false;
    }
    dpas_upload_tile_plan(q, plan, tiles.dt);
    moe_csr_gather_i8_launch(q, tok_xq, tok_asa, tok_xs, pair_dev, np, top_k, K, csr.cq, csr.ca, csr.cx,
                             csr.cc);
    const size_t asa_elems = (size_t)rows_total * (size_t)ng;
    q.parallel_for(sycl::range<1>(asa_elems), AsaToF32{csr.ca, csr.dasa, (int)asa_elems});
    const size_t vb = (size_t)N2 * (size_t)(K / 2);
    const size_t sb = (size_t)ng * (size_t)N2 * 2;
    dpas_launch_2d<DpasLayer>(q, nt * (size_t)nblocks, dpas_use_2d_ops(q), bank_g, tiles.dt,
                              tiles.dt + nt, tiles.dt + 2 * nt, csr.cq, csr.dasa, csr.cx, tiles.dgu,
                              gp, vb, sb, K, N2, ng, rows_total, gu_rows, nblocks);
    q.parallel_for(sycl::range<1>(ngr * (size_t)N),
                   SiluScatterPad{tiles.dgu, tiles.dt + 3 * nt, pair_dev, h, N, h_stride});
    return true;
}

bool moe_dpas_gate_up_cb4_layer_launch(sycl::queue & q, const uint8_t * bank_g, size_t gp,
                                       const int32_t * active_h, const int32_t * off_h, int nact_h,
                                       const int32_t * pair_dev, const int8_t * tok_xq,
                                       const uint16_t * tok_asa, const float * tok_xs, float * h, int h_stride,
                                       int rows_total, int K, int N, int np, int top_k) {
    (void)tok_xs;
    if (!si::dev::has_dpas_for_queue(q)) {
        return false;
    }
    const int ng = K / 32;
    const int N2 = 2 * N;
    const int nblocks = N2 / 16;
    if (nblocks <= 0 || nact_h <= 0 || np <= 0 || K % 32 != 0 || !bank_g || !tok_xq || !tok_asa ||
        !pair_dev || !h) {
        return false;
    }
    dpas_tile_plan plan;
    if (!dpas_build_tile_plan(active_h, off_h, nact_h, 16, dpas_tile_key::plane_offset, gp, plan)) {
        return false;
    }
    const size_t nt = plan.ntiles();
    const int gu_rows = plan.gu_rows;
    const size_t ngr = (size_t)gu_rows;
    dpas_tile_bufs tiles;
    if (!dpas_acquire_tile_plan(q, plan, N2, tiles)) {
        return false;
    }
    dpas_csr_i8_view csr;
    if (!dpas_prepare_csr_i8(q, (size_t)rows_total, K, ng, false, csr)) {
        return false;
    }
    dpas_upload_tile_plan(q, plan, tiles.dt);
    dpas_stage_csr_i8(q, csr, rows_total, K, ng, tok_xq, tok_asa, pair_dev, np, top_k);
    const size_t vb = (size_t)N2 * (size_t)(K / 2);
    dpas_launch_2d<DpasGuCb4I8>(q, nt * (size_t)nblocks, dpas_use_2d_ops(q), bank_g, tiles.dt,
                                tiles.dt + nt, tiles.dt + 2 * nt, csr.cq, csr.ca, tiles.dgu, vb, K,
                                N2, ng, rows_total, gu_rows, nblocks);
    q.parallel_for(sycl::range<1>(ngr * (size_t)N),
                   SiluScatterPad{tiles.dgu, tiles.dt + 3 * nt, pair_dev, h, N, h_stride});
    return true;
}

namespace {
bool dpas_down_q6_core(sycl::queue &q, const void *bank_d, size_t slot_stride,
                       const int32_t *slot_map, const int32_t *off, const int32_t *pair,
                       const int32_t *active, const int32_t *n_active, int n_act_max,
                       const int8_t *xq, const uint16_t *asa, const float *src_h, int h_stride,
                       float *out, int out_stride, int K, int N, int n_pairs) {
    if (!si::dev::has_dpas_for_queue(q)) return false;
    if (bank_d == nullptr || slot_map == nullptr || off == nullptr || pair == nullptr ||
        active == nullptr || n_active == nullptr || out == nullptr)
        return false;
    if ((xq == nullptr) == (src_h == nullptr)) return false;
    if (xq != nullptr && asa == nullptr) return false;
    if (src_h != nullptr && h_stride < K) return false;
    if (n_act_max <= 0 || n_pairs <= 0 || K < 256 || K % 256 != 0 || N <= 0 || N % 8 != 0 ||
        out_stride < N)
        return false;
    const int ng = K / 32;
    const int rb = (K / 256) * 210;
    const int rows_total = n_pairs + 512;
    dpas_down_act_bufs act;
    if (!dpas_acquire_down_act(q, (size_t)rows_total, K, ng, false, act)) return false;
    if (src_h != nullptr)
        dpas_stage_down_act_f32(q, act, rows_total, K, ng, src_h, h_stride, pair, n_pairs);
    else
        dpas_stage_down_act(q, act, rows_total, K, ng, xq, asa, pair, n_pairs);
    const bool use2d = dpas_use_2d_ops(q);
    const int nblk = N / 8;
    dpas_launch_n<DpasQ6DownN, 8>(q, (size_t)n_act_max * (size_t)nblk, use2d,
                                  (const uint8_t *)bank_d, slot_map, off, pair, active, n_active,
                                  act.cq, act.asaT, out, slot_stride, K, N, ng, out_stride, rb,
                                  nblk, rows_total);
    return true;
}
bool dpas_down_q5_core(sycl::queue &q, const void *bank_d, size_t slot_stride,
                       const int32_t *slot_map, const int32_t *off, const int32_t *pair,
                       const int32_t *active, const int32_t *n_active, int n_act_max,
                       const int8_t *xq, const uint16_t *asa, const float *src_h, int h_stride,
                       float *out, int out_stride, int K, int N, int n_pairs) {
    if (!si::dev::has_dpas_for_queue(q)) return false;
    if (bank_d == nullptr || slot_map == nullptr || off == nullptr || pair == nullptr ||
        active == nullptr || n_active == nullptr || out == nullptr)
        return false;
    if ((xq == nullptr) == (src_h == nullptr)) return false;
    if (xq != nullptr && asa == nullptr) return false;
    if (src_h != nullptr && h_stride < K) return false;
    if (n_act_max <= 0 || n_pairs <= 0 || K < 256 || K % 256 != 0 || N <= 0 || N % 8 != 0 ||
        out_stride < N)
        return false;
    const int ng = K / 32;
    const int rb = (K / 256) * 176;
    const int rows_total = n_pairs + 512;
    dpas_down_act_bufs act;
    if (!dpas_acquire_down_act(q, (size_t)rows_total, K, ng, true, act)) return false;
    if (src_h != nullptr)
        dpas_stage_down_act_f32(q, act, rows_total, K, ng, src_h, h_stride, pair, n_pairs);
    else
        dpas_stage_down_act(q, act, rows_total, K, ng, xq, asa, pair, n_pairs);
    const bool use2d = dpas_use_2d_ops(q);
    const int nblk = N / 8;
    dpas_launch_n<DpasQ5DownN, 8>(q, (size_t)n_act_max * (size_t)nblk, use2d,
                                  (const uint8_t *)bank_d, slot_map, off, pair, active, n_active,
                                  act.cq, act.asaT, act.xsT, out, slot_stride, K, N, ng,
                                  out_stride, rb, nblk, rows_total);
    return true;
}
} // namespace

bool moe_dpas_down_q6_layer_launch(sycl::queue & q, const void * bank_d, size_t slot_stride,
                                   const int32_t * slot_map, const int32_t * off, const int32_t * pair,
                                   const int32_t * active, const int32_t * n_active, int n_act_max,
                                   const int8_t * xq, const uint16_t * asa, float * out, int out_stride,
                                   int K, int N, int n_pairs) {
    return dpas_down_q6_core(q, bank_d, slot_stride, slot_map, off, pair, active, n_active,
                             n_act_max, xq, asa, nullptr, 0, out, out_stride, K, N, n_pairs);
}

bool moe_dpas_down_q5_layer_launch(sycl::queue & q, const void * bank_d, size_t slot_stride,
                                   const int32_t * slot_map, const int32_t * off, const int32_t * pair,
                                   const int32_t * active, const int32_t * n_active, int n_act_max,
                                   const int8_t * xq, const uint16_t * asa, float * out, int out_stride,
                                   int K, int N, int n_pairs) {
    return dpas_down_q5_core(q, bank_d, slot_stride, slot_map, off, pair, active, n_active,
                             n_act_max, xq, asa, nullptr, 0, out, out_stride, K, N, n_pairs);
}

bool moe_dpas_down_q6_f32_layer_launch(sycl::queue & q, const void * bank_d, size_t slot_stride,
                                       const int32_t * slot_map, const int32_t * off,
                                       const int32_t * pair, const int32_t * active,
                                       const int32_t * n_active, int n_act_max, const float * src_h,
                                       int h_stride, float * out, int out_stride, int K, int N,
                                       int n_pairs) {
    return dpas_down_q6_core(q, bank_d, slot_stride, slot_map, off, pair, active, n_active,
                             n_act_max, nullptr, nullptr, src_h, h_stride, out, out_stride, K, N,
                             n_pairs);
}

bool moe_dpas_down_q5_f32_layer_launch(sycl::queue & q, const void * bank_d, size_t slot_stride,
                                       const int32_t * slot_map, const int32_t * off,
                                       const int32_t * pair, const int32_t * active,
                                       const int32_t * n_active, int n_act_max, const float * src_h,
                                       int h_stride, float * out, int out_stride, int K, int N,
                                       int n_pairs) {
    return dpas_down_q5_core(q, bank_d, slot_stride, slot_map, off, pair, active, n_active,
                             n_act_max, nullptr, nullptr, src_h, h_stride, out, out_stride, K, N,
                             n_pairs);
}


namespace {
struct SiluMul {
    const float * gate;
    float * h;
    int n;
    void operator()(sycl::id<1> i) const {
        if ((int)i[0] >= n) return;
        h[i[0]] = silu_f(gate[i[0]]) * h[i[0]];
    }
};
} // namespace

bool moe_dpas_gate_up_q5_layer_launch(sycl::queue & q, const void * bank_g, size_t stride_g,
                                      const void * bank_u, size_t stride_u, const int32_t * slot_map,
                                      const int32_t * off, const int32_t * pair, const int32_t * active,
                                      const int32_t * n_active, int n_act_max, const int8_t * xq,
                                      const uint16_t * asa, float * h, int h_stride, int K, int N,
                                      int n_pairs, int top_k) {
    if (!si::dev::has_dpas_for_queue(q)) {
        return false;
    }
    if (!bank_g || !bank_u || !slot_map || !off || !pair || !active || !n_active || !xq || !asa || !h) {
        return false;
    }
    if (n_act_max <= 0 || n_pairs <= 0 || K < 256 || K % 256 != 0 || N <= 0 || N % 16 != 0 ||
        h_stride < N) {
        return false;
    }
    const int ng = K / 32;
    const int rb = (K / 256) * 176;
    const int nblk = N / 16;
    const int rows_total = n_pairs + 512;
    dpas_csr_i8_view csr;
    if (!dpas_prepare_csr_i8(q, (size_t)rows_total, K, ng, true, csr)) {
        return false;
    }
    float * gout = nullptr;
    if (!dpas_acquire_gu_tmp(q, (size_t)n_pairs * (size_t)N * sizeof(float), gout)) {
        return false;
    }
    dpas_stage_csr_i8(q, csr, rows_total, K, ng, xq, asa, pair, n_pairs, top_k);
    const bool use2d = dpas_use_2d_ops(q);
    const size_t nwk = (size_t)n_act_max * (size_t)nblk;
    dpas_launch_2d<DpasQ5Down>(q, nwk, use2d, (const uint8_t *)bank_g, slot_map, off, pair, active,
                               n_active, csr.cq, csr.ca, csr.cx, gout, stride_g, K, N, ng, N, rb,
                               nblk, rows_total);
    dpas_launch_2d<DpasQ5Down>(q, nwk, use2d, (const uint8_t *)bank_u, slot_map, off, pair, active,
                               n_active, csr.cq, csr.ca, csr.cx, h, stride_u, K, N, ng, h_stride, rb,
                               nblk, rows_total);
    q.parallel_for(sycl::range<1>((size_t)n_pairs * (size_t)N), SiluMul{gout, h, n_pairs * N});
    return true;
}
bool moe_dpas_gate_up_q4_layer_launch(sycl::queue & q, const void * bank_g, size_t stride_g,
                                      const void * bank_u, size_t stride_u, const int32_t * slot_map,
                                      const int32_t * off, const int32_t * pair, const int32_t * active,
                                      const int32_t * n_active, int n_act_max, const int8_t * xq,
                                      const uint16_t * asa, float * h, int h_stride, int K, int N,
                                      int n_pairs, int top_k) {
    if (!si::dev::has_dpas_for_queue(q)) {
        return false;
    }
    if (!bank_g || !bank_u || !slot_map || !off || !pair || !active || !n_active || !xq || !asa || !h) {
        return false;
    }
    if (n_act_max <= 0 || n_pairs <= 0 || K < 256 || K % 256 != 0 || N <= 0 || N % 16 != 0 ||
        h_stride < N) {
        return false;
    }
    const int ng = K / 32;
    const int rb = (K / 256) * 144;
    const int nblk = N / 16;
    const int rows_total = n_pairs + 512;
    dpas_csr_i8_view csr;
    if (!dpas_prepare_csr_i8(q, (size_t)rows_total, K, ng, true, csr)) {
        return false;
    }
    float * gout = nullptr;
    if (!dpas_acquire_gu_tmp(q, (size_t)n_pairs * (size_t)N * sizeof(float), gout)) {
        return false;
    }
    dpas_stage_csr_i8(q, csr, rows_total, K, ng, xq, asa, pair, n_pairs, top_k);
    const bool use2d = dpas_use_2d_ops(q);
    const size_t nwk = (size_t)n_act_max * (size_t)nblk;
    dpas_launch_2d<DpasQ4Down>(q, nwk, use2d, (const uint8_t *)bank_g, slot_map, off, pair, active,
                               n_active, csr.cq, csr.ca, csr.cx, gout, stride_g, K, N, ng, N, rb,
                               nblk, rows_total);
    dpas_launch_2d<DpasQ4Down>(q, nwk, use2d, (const uint8_t *)bank_u, slot_map, off, pair, active,
                               n_active, csr.cq, csr.ca, csr.cx, h, stride_u, K, N, ng, h_stride, rb,
                               nblk, rows_total);
    q.parallel_for(sycl::range<1>((size_t)n_pairs * (size_t)N), SiluMul{gout, h, n_pairs * N});
    return true;
}
bool moe_dpas_gate_up_iq4xs_layer_launch(sycl::queue & q, const void * bank_g, size_t stride_g,
                                         const void * bank_u, size_t stride_u, const int32_t * slot_map,
                                         const int32_t * off, const int32_t * pair, const int32_t * active,
                                         const int32_t * n_active, int n_act_max, const int8_t * xq,
                                         const uint16_t * asa, float * h, int h_stride, int K, int N,
                                         int n_pairs, int top_k) {
    if (!si::dev::has_dpas_for_queue(q)) {
        return false;
    }
    if (!bank_g || !bank_u || !slot_map || !off || !pair || !active || !n_active || !xq || !asa || !h) {
        return false;
    }
    if (n_act_max <= 0 || n_pairs <= 0 || K < 256 || K % 256 != 0 || N <= 0 || N % 16 != 0 ||
        h_stride < N) {
        return false;
    }
    const int ng = K / 32;
    const int rb = (K / 256) * 136;
    const int nblk = N / 16;
    const int rows_total = n_pairs + 512;
    dpas_csr_i8_view csr;
    if (!dpas_prepare_csr_i8(q, (size_t)rows_total, K, ng, false, csr)) {
        return false;
    }
    float * gout = nullptr;
    if (!dpas_acquire_gu_tmp(q, (size_t)n_pairs * (size_t)N * sizeof(float), gout)) {
        return false;
    }
    dpas_stage_csr_i8(q, csr, rows_total, K, ng, xq, asa, pair, n_pairs, top_k);
    const bool use2d = dpas_use_2d_ops(q);
    const size_t nwk = (size_t)n_act_max * (size_t)nblk;
    dpas_launch_2d<DpasIq4Xs>(q, nwk, use2d, (const uint8_t *)bank_g, slot_map, off, pair, active,
                              n_active, csr.cq, csr.ca, gout, stride_g, K, N, ng, N, rb, nblk,
                              rows_total);
    dpas_launch_2d<DpasIq4Xs>(q, nwk, use2d, (const uint8_t *)bank_u, slot_map, off, pair, active,
                              n_active, csr.cq, csr.ca, h, stride_u, K, N, ng, h_stride, rb, nblk,
                              rows_total);
    q.parallel_for(sycl::range<1>((size_t)n_pairs * (size_t)N), SiluMul{gout, h, n_pairs * N});
    return true;
}
} // namespace si
#else // SI_NO_DPAS
// AOT target without an XMX/DPAS unit (e.g. the default adl-p Xe-LP image):
// IGC refuses to lower the intrinsic, so the kernels must not be instantiated.
// The launchers keep their declarations and decline exactly as the runtime
// guard on a non-DPAS card does.
namespace si {
void moe_dpas_release(sycl::queue &) {}
bool moe_dpas_gate_up_layer_launch(sycl::queue &, const uint8_t *, size_t, const int32_t *, const int32_t *, int,
                                   const int32_t *, const int8_t *, const uint16_t *, const float *, float *, int,
                                   int, int, int, int, int) {
    return false;
}
bool moe_dpas_gate_up_cb4_layer_launch(sycl::queue &, const uint8_t *, size_t, const int32_t *, const int32_t *,
                                       int, const int32_t *, const int8_t *, const uint16_t *, const float *,
                                       float *, int, int, int, int, int, int) {
    return false;
}
bool moe_dpas_down_q6_layer_launch(sycl::queue &, const void *, size_t, const int32_t *, const int32_t *,
                                   const int32_t *, const int32_t *, const int32_t *, int, const int8_t *,
                                   const uint16_t *, float *, int, int, int, int) {
    return false;
}
bool moe_dpas_down_q5_layer_launch(sycl::queue &, const void *, size_t, const int32_t *, const int32_t *,
                                   const int32_t *, const int32_t *, const int32_t *, int, const int8_t *,
                                   const uint16_t *, float *, int, int, int, int) {
    return false;
}
bool moe_dpas_gate_up_q5_layer_launch(sycl::queue &, const void *, size_t, const void *, size_t,
                                      const int32_t *, const int32_t *, const int32_t *, const int32_t *,
                                      const int32_t *, int, const int8_t *, const uint16_t *, float *, int,
                                      int, int, int, int) {
    return false;
}
bool moe_dpas_gate_up_q4_layer_launch(sycl::queue &, const void *, size_t, const void *, size_t,
                                      const int32_t *, const int32_t *, const int32_t *, const int32_t *,
                                      const int32_t *, int, const int8_t *, const uint16_t *, float *, int,
                                      int, int, int, int) {
    return false;
}
bool moe_dpas_gate_up_iq4xs_layer_launch(sycl::queue &, const void *, size_t, const void *, size_t,
                                         const int32_t *, const int32_t *, const int32_t *, const int32_t *,
                                         const int32_t *, int, const int8_t *, const uint16_t *, float *, int,
                                         int, int, int, int) {
    return false;
}
} // namespace si
#endif // SI_NO_DPAS
