// Xe2 int8 DPAS (XMX) expert gate/up GEMM with Q4 per-32-group dequant epilogue.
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
#include <vector>
#include "kernels.h"
#include "kernel_utils.h"
#include "env.h"
#include "log.h"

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
                    xesimd::config_2d_mem_access<int8_t, 32, 8, 1> payA(
                        xq, (uint32_t)K - 1u, (uint32_t)rows_total - 1u, (uint32_t)K - 1u, k0, mrow);
                    simd<int8_t, 8 * 32> a_tile = xesimd::lsc_load_2d<
                        int8_t, 32, 8, 1, false, false, kCached, kCached>(payA);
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
                    xesimd::config_2d_mem_access<int8_t, 32, 8, 1> payA(
                        xq, (uint32_t)K - 1u, (uint32_t)rows_total - 1u, (uint32_t)K - 1u, k0, mrow);
                    simd<int8_t, 8 * 32> a_tile = xesimd::lsc_load_2d<
                        int8_t, 32, 8, 1, false, false, kCached, kCached>(payA);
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
            simd<float, 8 * 16> outv;
            #pragma unroll
            for (int m = 0; m < 8; m++) outv.template select<16, 1>(m * 16) = acc[t][m];
            const int n0 = nbase + t * 16;
            xesimd::lsc_store_2d<float, 16, 8, kWriteBack, kWriteBack>(
                gu_pad, (uint32_t)N2 * 4u - 1u, (uint32_t)gu_rows_total - 1u, (uint32_t)N2 * 4u - 1u,
                (uint32_t)n0, (uint32_t)yrow, outv);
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

struct LayerBufs {
    void *tiles = nullptr;
    void *gu = nullptr;
    void *asa_f = nullptr;
    void *csr_xq = nullptr;
    void *csr_asa = nullptr;
    void *csr_xs = nullptr;
    void *csr_corr = nullptr;
    size_t tiles_bytes = 0, gu_bytes = 0, asa_bytes = 0;
    size_t csr_xq_bytes = 0, csr_asa_bytes = 0, csr_xs_bytes = 0, csr_corr_bytes = 0;
    void *cb4_exp = nullptr;
    void *cb4_poff = nullptr;
    size_t cb4_exp_bytes = 0, cb4_poff_bytes = 0;
    void *q6_xh = nullptr;
    size_t q6_xh_bytes = 0;
    void *dn_xs = nullptr;
    size_t dn_xs_bytes = 0;
    void *gu_tmp = nullptr;
    size_t gu_tmp_bytes = 0;
    void *cb4_q8 = nullptr;
    size_t cb4_q8_bytes = 0;
    void *cb4_asa = nullptr;
    size_t cb4_asa_bytes = 0;
};
std::map<const void *, LayerBufs> g_bufs;

static void *ensure(void *&p, size_t &cap, size_t need, sycl::queue &q) {
    if (cap < need) {
        if (p) {
            sycl::free(p, q);
            p = nullptr;
        }
        p = sycl::malloc_device(need, q);
        cap = p ? need : 0;
    }
    return p;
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
            xesimd::config_2d_mem_access<int8_t, 32, 8, 1> payA(
                xq, (uint32_t)K - 1u, (uint32_t)rows_total - 1u, (uint32_t)K - 1u, k0, mrow);
            simd<int8_t, 8 * 32> a_tile = xesimd::lsc_load_2d<
                int8_t, 32, 8, 1, false, false, kCached, kCached>(payA);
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
            simd<float, 8 * 16> outv;
            #pragma unroll
            for (int m = 0; m < 8; m++) outv.template select<16, 1>(m * 16) = acc[t][m];
            const int n0 = nbase + t * 16;
            xesimd::lsc_store_2d<float, 16, 8, kWriteBack, kWriteBack>(
                gu_pad, (uint32_t)N2 * 4u - 1u, (uint32_t)gu_rows_total - 1u, (uint32_t)N2 * 4u - 1u,
                (uint32_t)n0, (uint32_t)yrow, outv);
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
            simd<float, 16> acc0[8], acc1[8];
#pragma unroll
            for (int m = 0; m < 8; m++) {
                acc0[m] = 0.f;
                acc1[m] = 0.f;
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
                                acc0[m] += r0 * scol;
                                if (has_hi) {
                                    simd<float, 16> r1 = d1.template select<16, 1>(m * 16);
                                    acc1[m] += r1 * scol;
                                }
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < 8; m++) {
                const int pos = pt * 16 + m;
                if (pos < pe) {
                    const int pid = pair[p_first + pos];
                    xesimd::lsc_scatter<float, 16, xesimd::lsc_data_size::u32, xesimd::cache_hint::none,
                        xesimd::cache_hint::none, 1, uint32_t>(
                        out + (size_t)pid * (size_t)out_stride + (size_t)col0, 0u, acc0[m]);
                }
                const int pos1 = pt * 16 + 8 + m;
                if (pos1 < pe) {
                    const int pid = pair[p_first + pos1];
                    xesimd::lsc_scatter<float, 16, xesimd::lsc_data_size::u32, xesimd::cache_hint::none,
                        xesimd::cache_hint::none, 1, uint32_t>(
                        out + (size_t)pid * (size_t)out_stride + (size_t)col0, 0u, acc1[m]);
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
            simd<float, 16> acc0[8], acc1[8];
#pragma unroll
            for (int m = 0; m < 8; m++) {
                acc0[m] = 0.f;
                acc1[m] = 0.f;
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
                        acc0[m] += asa0 * (step * convert<float>(i0) - offn * xs0);
                        if (has_hi) {
                            simd<int32_t, 16> i1 = dot1.template select<16, 1>(m * 16);
                            const float asa1 = bc_f16_to_f32(ca[(size_t)(mrow + 8 + m) * (size_t)ng + (size_t)gidx]);
                            const float xs1 = cx[(size_t)(mrow + 8 + m) * (size_t)ng + (size_t)gidx];
                            acc1[m] += asa1 * (step * convert<float>(i1) - offn * xs1);
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < 8; m++) {
                const int pos = pt * 16 + m;
                if (pos < pe) {
                    const int pid = pair[p_first + pos];
                    xesimd::lsc_scatter<float, 16, xesimd::lsc_data_size::u32, xesimd::cache_hint::none,
                        xesimd::cache_hint::none, 1, uint32_t>(
                        out + (size_t)pid * (size_t)out_stride + (size_t)col0, 0u, acc0[m]);
                }
                const int pos1 = pt * 16 + 8 + m;
                if (pos1 < pe) {
                    const int pid = pair[p_first + pos1];
                    xesimd::lsc_scatter<float, 16, xesimd::lsc_data_size::u32, xesimd::cache_hint::none,
                        xesimd::cache_hint::none, 1, uint32_t>(
                        out + (size_t)pid * (size_t)out_stride + (size_t)col0, 0u, acc1[m]);
                }
            }
        }
    }
};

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
        simd<float, 16> acc0[8], acc1[8];
#pragma unroll
        for (int m = 0; m < 8; m++) {
            acc0[m] = 0.f;
            acc1[m] = 0.f;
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
                acc0[m] += (sv * asa0) * convert<float>(i0);
                acc1[m] += (sv * asa1) * convert<float>(i1);
            }
        }
        simd<float, 8 * 16> outv0, outv1;
#pragma unroll
        for (int m = 0; m < 8; m++) {
            outv0.template select<16, 1>(m * 16) = acc0[m];
            outv1.template select<16, 1>(m * 16) = acc1[m];
        }
        xesimd::lsc_store_2d<float, 16, 8, kWriteBack, kWriteBack>(
            gu_pad, (uint32_t)N2 * 4u - 1u, (uint32_t)gu_rows_total - 1u, (uint32_t)N2 * 4u - 1u,
            (uint32_t)col0, (uint32_t)yrow, outv0);
        xesimd::lsc_store_2d<float, 16, 8, kWriteBack, kWriteBack>(
            gu_pad, (uint32_t)N2 * 4u - 1u, (uint32_t)gu_rows_total - 1u, (uint32_t)N2 * 4u - 1u,
            (uint32_t)col0, (uint32_t)(yrow + 8), outv1);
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
} // namespace

bool moe_dpas_gate_up_layer_launch(sycl::queue & q, const uint8_t * bank_g, size_t gp,
                                   const int32_t * active_h, const int32_t * off_h, int nact_h,
                                   const int32_t * pair_dev, const int8_t * tok_xq, const uint16_t * tok_asa,
                                   const float * tok_xs, float * h, int h_stride, int rows_total, int K, int N,
                                   int np, int top_k) {
    const int ng = K / 32;
    const int N2 = 2 * N;
    const int nblocks = N2 / 32;
    if (nblocks <= 0 || nact_h <= 0 || np <= 0) {
        return false;
    }
    std::vector<std::pair<int, int>> ex;
    ex.reserve((size_t)nact_h);
    for (int ia = 0; ia < nact_h; ia++) {
        const int e = active_h[ia];
        const int p0 = off_h[e];
        const int pe = off_h[e + 1] - p0;
        if (pe > 0) ex.emplace_back(p0, e);
    }
    if (ex.empty()) return false;
    std::sort(ex.begin(), ex.end());
    std::vector<int32_t> tile_e, tile_csr, tile_gu, pad_csr;
    int gu_rows = 0;
    for (auto & qe : ex) {
        const int p0 = qe.first, e = qe.second;
        const int pe = off_h[e + 1] - p0;
        const int rts = (pe + 7) / 8;
        for (int rt = 0; rt < rts; rt++) {
            tile_e.push_back(e);
            tile_csr.push_back(p0 + rt * 8);
            tile_gu.push_back(gu_rows);
            for (int j = 0; j < 8; j++)
                pad_csr.push_back(j < pe - rt * 8 ? p0 + rt * 8 + j : -1);
            gu_rows += 8;
        }
    }
    const size_t nt = tile_e.size();
    const size_t ngr = (size_t)gu_rows;
    if (si::env::flag("PF_Q4_DPAS_DBG")) {
        si::logf("[dpas] launch np=%d nact=%d ex=%zu ntiles=%zu gu_rows=%d ratio=%.2f nblocks=%d\n", np, nact_h,
                 ex.size(), nt, gu_rows, np > 0 ? (double)gu_rows / (double)np : 0.0, nblocks);
    }
    const size_t tiles_ints = 3 * nt + ngr;
    const size_t tbytes = tiles_ints * sizeof(int32_t);
    LayerBufs &b = g_bufs[(const void *)&q];
    int32_t *dt = (int32_t *)ensure(b.tiles, b.tiles_bytes, tbytes, q);
    if (!dt) return false;
    float *dgu = (float *)ensure(b.gu, b.gu_bytes, ngr * (size_t)N2 * sizeof(float), q);
    if (!dgu) return false;
    const size_t asa_elems = (size_t)rows_total * (size_t)ng;
    float *dasa = (float *)ensure(b.asa_f, b.asa_bytes, asa_elems * sizeof(float), q);
    if (!dasa) return false;
    // CSR-order activation buffers owned by this launcher (the engine's moe_act
    // buffers are not allocated on the full-u4 path).
    int8_t *cq = (int8_t *)ensure(b.csr_xq, b.csr_xq_bytes, (size_t)rows_total * (size_t)K, q);
    uint16_t *ca = (uint16_t *)ensure(b.csr_asa, b.csr_asa_bytes, (size_t)rows_total * (size_t)ng * 2, q);
    float *cx = (float *)ensure(b.csr_xs, b.csr_xs_bytes, (size_t)rows_total * (size_t)ng * sizeof(float), q);
    uint16_t *cc = (uint16_t *)ensure(b.csr_corr, b.csr_corr_bytes, (size_t)rows_total * (size_t)ng * 2, q);
    if (!cq || !ca || !cx || !cc) return false;
    {
        std::vector<int32_t> host(tiles_ints);
        std::copy(tile_e.begin(), tile_e.end(), host.begin());
        std::copy(tile_csr.begin(), tile_csr.end(), host.begin() + nt);
        std::copy(tile_gu.begin(), tile_gu.end(), host.begin() + 2 * nt);
        std::copy(pad_csr.begin(), pad_csr.end(), host.begin() + 3 * nt);
        q.memcpy(dt, host.data(), tbytes);
    }
    moe_csr_gather_i8_launch(q, tok_xq, tok_asa, tok_xs, pair_dev, np, top_k, K, cq, ca, cx, cc);
    q.parallel_for(sycl::range<1>(asa_elems), AsaToF32{ca, dasa, (int)asa_elems});
    const size_t vb = (size_t)N2 * (size_t)(K / 2);
    const size_t sb = (size_t)ng * (size_t)N2 * 2;
    q.parallel_for(sycl::nd_range<1>(nt * (size_t)nblocks, 1),
                   DpasLayer{bank_g, dt, dt + nt, dt + 2 * nt, cq, dasa, cx, dgu, gp, vb, sb, K, N2, ng,
                             rows_total, gu_rows, nblocks});
    q.parallel_for(sycl::range<1>(ngr * (size_t)N),
                   SiluScatterPad{dgu, dt + 3 * nt, pair_dev, h, N, h_stride});
    return true;
}

bool moe_dpas_gate_up_cb4_layer_launch(sycl::queue & q, const uint8_t * bank_g, size_t gp,
                                       const int32_t * active_h, const int32_t * off_h, int nact_h,
                                       const int32_t * pair_dev, const int8_t * tok_xq,
                                       const uint16_t * tok_asa, const float * tok_xs, float * h, int h_stride,
                                       int rows_total, int K, int N, int np, int top_k) {
    (void)tok_xs;
    const int ng = K / 32;
    const int N2 = 2 * N;
    const int nblocks = N2 / 16;
    if (nblocks <= 0 || nact_h <= 0 || np <= 0 || K % 32 != 0 || !bank_g || !tok_xq || !tok_asa ||
        !pair_dev || !h) {
        return false;
    }
    std::vector<std::pair<int, int>> ex;
    ex.reserve((size_t)nact_h);
    for (int ia = 0; ia < nact_h; ia++) {
        const int e = active_h[ia];
        const int p0 = off_h[e];
        const int pe = off_h[e + 1] - p0;
        if (pe > 0) ex.emplace_back(p0, e);
    }
    if (ex.empty()) return false;
    std::sort(ex.begin(), ex.end());
    std::vector<int32_t> tile_poff, tile_csr, tile_gu, pad_csr;
    int gu_rows = 0;
    for (auto & qe : ex) {
        const int p0 = qe.first, e = qe.second;
        const int pe = off_h[e + 1] - p0;
        const int rts = (pe + 15) / 16;
        for (int rt = 0; rt < rts; rt++) {
            tile_poff.push_back((int32_t)((size_t)e * gp));
            tile_csr.push_back(p0 + rt * 16);
            tile_gu.push_back(gu_rows);
            for (int j = 0; j < 16; j++)
                pad_csr.push_back(j < pe - rt * 16 ? p0 + rt * 16 + j : -1);
            gu_rows += 16;
        }
    }
    const size_t nt = tile_poff.size();
    const size_t ngr = (size_t)gu_rows;
    const size_t tiles_ints = 3 * nt + ngr;
    const size_t tbytes = tiles_ints * sizeof(int32_t);
    LayerBufs & b = g_bufs[(const void *)&q];
    int32_t * dt = (int32_t *)ensure(b.tiles, b.tiles_bytes, tbytes, q);
    if (!dt) return false;
    float * dgu = (float *)ensure(b.gu, b.gu_bytes, ngr * (size_t)N2 * sizeof(float), q);
    if (!dgu) return false;
    int8_t * cq = (int8_t *)ensure(b.cb4_q8, b.cb4_q8_bytes, (size_t)rows_total * (size_t)K, q);
    uint16_t * ca = (uint16_t *)ensure(b.cb4_asa, b.cb4_asa_bytes,
                                       (size_t)rows_total * (size_t)ng * sizeof(uint16_t), q);
    if (!cq || !ca) return false;
    {
        std::vector<int32_t> host(tiles_ints);
        std::copy(tile_poff.begin(), tile_poff.end(), host.begin());
        std::copy(tile_csr.begin(), tile_csr.end(), host.begin() + nt);
        std::copy(tile_gu.begin(), tile_gu.end(), host.begin() + 2 * nt);
        std::copy(pad_csr.begin(), pad_csr.end(), host.begin() + 3 * nt);
        q.memcpy(dt, host.data(), tbytes);
    }
    q.parallel_for(sycl::range<1>((size_t)rows_total * (size_t)ng),
                   DnActI8{tok_xq, tok_asa, pair_dev, cq, ca, nullptr, K, ng, np, top_k});
    const size_t vb = (size_t)N2 * (size_t)(K / 2);
    q.parallel_for(sycl::nd_range<1>(nt * (size_t)nblocks, 1),
                   DpasGuCb4I8{bank_g, dt, dt + nt, dt + 2 * nt, cq, ca, dgu, vb, K, N2, ng, rows_total,
                                gu_rows, nblocks});
    q.parallel_for(sycl::range<1>(ngr * (size_t)N),
                   SiluScatterPad{dgu, dt + 3 * nt, pair_dev, h, N, h_stride});
    return true;
}

bool moe_dpas_down_q6_layer_launch(sycl::queue & q, const void * bank_d, size_t slot_stride,
                                   const int32_t * slot_map, const int32_t * off, const int32_t * pair,
                                   const int32_t * active, const int32_t * n_active, int n_act_max,
                                   const int8_t * xq, const uint16_t * asa, float * out, int out_stride,
                                   int K, int N, int n_pairs) {
    if (bank_d == nullptr || slot_map == nullptr || off == nullptr || pair == nullptr ||
        active == nullptr || n_active == nullptr || xq == nullptr || asa == nullptr || out == nullptr) {
        return false;
    }
    if (n_act_max <= 0 || n_pairs <= 0 || K < 256 || K % 256 != 0 || N <= 0 || N % 16 != 0 ||
        out_stride < N) {
        return false;
    }
    const int ng = K / 32;
    const int rb = (K / 256) * 210;
    const int nblk = N / 16;
    const int rows_total = n_pairs + 512;
    LayerBufs & b = g_bufs[(const void *)&q];
    sycl::half * xh = (sycl::half *)ensure(b.q6_xh, b.q6_xh_bytes,
                                           (size_t)rows_total * (size_t)K * sizeof(sycl::half), q);
    float * xsum = (float *)ensure(b.dn_xs, b.dn_xs_bytes,
                                   (size_t)rows_total * (size_t)ng * sizeof(float), q);
    if (!xh || !xsum) {
        return false;
    }
    q.parallel_for(sycl::range<1>((size_t)rows_total * (size_t)ng),
                   DnCqToHalf{xq, asa, pair, xh, xsum, K, ng, n_pairs, 0});
    q.parallel_for(sycl::nd_range<1>((size_t)n_act_max * (size_t)nblk, 1),
                   DpasQ6Down{(const uint8_t *)bank_d, slot_map, off, pair, active, n_active, xh, out,
                              slot_stride, K, N, out_stride, rb, nblk, rows_total});
    return true;
}

bool moe_dpas_down_q5_layer_launch(sycl::queue & q, const void * bank_d, size_t slot_stride,
                                   const int32_t * slot_map, const int32_t * off, const int32_t * pair,
                                   const int32_t * active, const int32_t * n_active, int n_act_max,
                                   const int8_t * xq, const uint16_t * asa, float * out, int out_stride,
                                   int K, int N, int n_pairs) {
    if (bank_d == nullptr || slot_map == nullptr || off == nullptr || pair == nullptr ||
        active == nullptr || n_active == nullptr || xq == nullptr || asa == nullptr || out == nullptr) {
        return false;
    }
    if (n_act_max <= 0 || n_pairs <= 0 || K < 256 || K % 256 != 0 || N <= 0 || N % 16 != 0 ||
        out_stride < N) {
        return false;
    }
    const int ng = K / 32;
    const int rb = (K / 256) * 176;
    const int nblk = N / 16;
    const int rows_total = n_pairs + 512;
    LayerBufs & b = g_bufs[(const void *)&q];
    int8_t * cq = (int8_t *)ensure(b.cb4_q8, b.cb4_q8_bytes, (size_t)rows_total * (size_t)K, q);
    uint16_t * ca = (uint16_t *)ensure(b.cb4_asa, b.cb4_asa_bytes,
                                       (size_t)rows_total * (size_t)ng * sizeof(uint16_t), q);
    float * cx = (float *)ensure(b.dn_xs, b.dn_xs_bytes,
                                 (size_t)rows_total * (size_t)ng * sizeof(float), q);
    if (!cq || !ca || !cx) {
        return false;
    }
    q.parallel_for(sycl::range<1>((size_t)rows_total * (size_t)ng),
                   DnActI8{xq, asa, pair, cq, ca, cx, K, ng, n_pairs, 0});
    q.parallel_for(sycl::nd_range<1>((size_t)n_act_max * (size_t)nblk, 1),
                   DpasQ5Down{(const uint8_t *)bank_d, slot_map, off, pair, active, n_active, cq, ca, cx,
                              out, slot_stride, K, N, ng, out_stride, rb, nblk, rows_total});
    return true;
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
    LayerBufs & b = g_bufs[(const void *)&q];
    int8_t * cq = (int8_t *)ensure(b.cb4_q8, b.cb4_q8_bytes, (size_t)rows_total * (size_t)K, q);
    uint16_t * ca = (uint16_t *)ensure(b.cb4_asa, b.cb4_asa_bytes,
                                       (size_t)rows_total * (size_t)ng * sizeof(uint16_t), q);
    float * cx = (float *)ensure(b.dn_xs, b.dn_xs_bytes,
                                 (size_t)rows_total * (size_t)ng * sizeof(float), q);
    float * gout = (float *)ensure(b.gu_tmp, b.gu_tmp_bytes,
                                   (size_t)n_pairs * (size_t)N * sizeof(float), q);
    if (!cq || !ca || !cx || !gout) {
        return false;
    }
    q.parallel_for(sycl::range<1>((size_t)rows_total * (size_t)ng),
                   DnActI8{xq, asa, pair, cq, ca, cx, K, ng, n_pairs, top_k});
    q.parallel_for(sycl::nd_range<1>((size_t)n_act_max * (size_t)nblk, 1),
                   DpasQ5Down{(const uint8_t *)bank_g, slot_map, off, pair, active, n_active, cq, ca, cx,
                              gout, stride_g, K, N, ng, N, rb, nblk, rows_total});
    q.parallel_for(sycl::nd_range<1>((size_t)n_act_max * (size_t)nblk, 1),
                   DpasQ5Down{(const uint8_t *)bank_u, slot_map, off, pair, active, n_active, cq, ca, cx,
                              h, stride_u, K, N, ng, h_stride, rb, nblk, rows_total});
    q.parallel_for(sycl::range<1>((size_t)n_pairs * (size_t)N), SiluMul{gout, h, n_pairs * N});
    return true;
}
} // namespace si
