#include "log.h"

// 4-bit (u4) and grouped int8 decode GEMV kernels: the M==1 counterparts of
// dnnl_gemm::gemm_w4 / gemm.
//
// Weights are the native-width packing from common/w4.h: u4 values [N][K] with
// K inner and the low nibble first, plus per-(g,n) f16 step/offset planes where
// g = k/32.  A group's 32 nibbles are exactly 16 contiguous bytes, so one
// 32-byte (two uint4) load per lane per group covers the whole super-block.
//
//   y[n] = sum_g asa[g] * ( step[g][n]*QDOT_g[n] + off[g][n]*XS[g] )
//
// with QDOT the integer dot of the group's weights against the group's
// activations and XS its activation sum (produced by dnnl_gemm's
// activation quantizer, one sub-group reduction over the group).
// The nibble packing pairs k with k+1 in one byte, so the activations are
// pre-split into even/odd k planes (w4_split_act_launch): then the dp4a operands
// are plain 4-byte chunks of those planes.
//
// The step/off planes are (g,n) ordered (what oneDNN's grouped scales require),
// which is strided for a per-row GEMV, so each workgroup stages a tile of them
// into local memory.  The staging index is *g-major / row-inner* so consecutive
// lanes of a staging pass read consecutive n of the same g: that turns a
// cache-line-per-scale read into one contiguous line per (g, tile) and is worth
// 10-25% of the kernel's bandwidth (measured on the A770).  The tile is staged
// as f16 (the planes are f16) so
// RB can be 16 without exceeding the SLM budget.
#include "kernels.h"
#include "device/device_profile.h"
#include "kernel_utils.h"

#include "dp4a.h"
#include "w4.h" // PF_W4_GROUP (w4_group_shift)

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include "common/env.h"

namespace si {

using namespace sycl;
using namespace si::kd;

// f16 bits -> f32 (device side)
static inline float w4_h2f(uint16_t h) {
    sycl::half x;
    __builtin_memcpy((void *)&x, &h, sizeof(x));
    return (float)x;
}
void w4_split_act_launch(queue & q, const int8_t * axg, int8_t * axe, int8_t * axo, int M, int K) {
    const int kh = K / 2;
    q.parallel_for(range<1>((size_t)M * kh), [=](id<1> i) {
        const int m = (int)(i / (size_t)kh);
        const int j = (int)(i % (size_t)kh);
        const int8_t * s = axg + (size_t)m * K + 2 * (size_t)j;
        axe[(size_t)m * kh + j] = s[0];
        axo[(size_t)m * kh + j] = s[1];
    });
}

namespace {
// Rows per workgroup for the native-weight decode GEMVs (u4, and the i8-grouped
// and cb4 kernels that share the tile); two f16 planes must fit in SLM.  The
// default is this queue's card profile (shape.w4_rows_per_wg); PF_W4_RB
// overrides it for A/B (the tile trades staging coalescing against occupancy:
// 2*RB*ng*2 bytes must fit the 48 KB budget).
//
// Only 8/16/32 are instantiated - the fit check picks between them - so a
// profile that asks for another value is clamped to the nearest of the three
// rather than reaching a template the kernel library cannot launch.
int w4_rb_for(const queue & q) {
    static const int env_rb = si::env::i32("PF_W4_RB", 0);
    const int want = env_rb > 0 ? env_rb : si::dev::for_queue(q).shape.w4_rows_per_wg;
    return want <= 8 ? 8 : (want <= 16 ? 16 : 32);
}
} // namespace

template <int RB>
static void w4_gemv_impl(queue & q, const uint8_t * vals, const uint16_t * scale, const uint16_t * off,
                         const int8_t * axe, const int8_t * axo, const uint16_t * asa, const float * xs, float * out,
                         int out_stride, const float * residual, float alpha, int K, int N) {
    const int ng = K / 32;
    const int gs = si::w4_group_shift(); // PF_W4_GROUP: 32-groups per scale group
    constexpr int TX = RB * 32;
    const int nwg = (N + RB - 1) / RB;
    q.submit([&](handler & h) {
        // step + off for this tile's RB rows, f16 (halves the SLM vs f32)
        local_accessor<uint16_t, 1> meta((size_t)2 * RB * ng, h);
        h.parallel_for(nd_range<1>((size_t)nwg * TX, TX), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int lid = (int)it.get_local_id(0);
            const int sg = lid / 32;
            const int lane = lid % 32;
            const int n0 = (int)it.get_group(0) * RB;
            // g-major / row-inner: consecutive lanes read consecutive n (one
            // contiguous run per group) instead of striding by N
            for (int i = lid; i < RB * ng; i += TX) {
                const int g = i / RB;
                const int r = i % RB;
                const int n = n0 + r;
                const bool ok = n < N;
                const size_t src = (size_t)(g >> gs) * N + n;
                meta[i] = ok ? scale[src] : (uint16_t)0;
                meta[(size_t)RB * ng + i] = ok ? off[src] : (uint16_t)0;
            }
            sycl::group_barrier(it.get_group());
            const int n = n0 + sg;
            if (n >= N) {
                return;
            }
            const uint8_t * wrow = vals + (size_t)n * (size_t)(K / 2);
            const int8_t * xrow_e = axe;
            const int8_t * xrow_o = axo;
            float acc = 0.f;
            for (int g = lane; g < ng; g += 32) {
                // one group = 32 nibbles = 16 contiguous bytes
                const uint4 wv = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 16);
                const uint32_t l0 = wv.x() & 0x0F0F0F0Fu, l1 = wv.y() & 0x0F0F0F0Fu;
                const uint32_t l2 = wv.z() & 0x0F0F0F0Fu, l3 = wv.w() & 0x0F0F0F0Fu;
                const uint32_t h0 = (wv.x() >> 4) & 0x0F0F0F0Fu, h1 = (wv.y() >> 4) & 0x0F0F0F0Fu;
                const uint32_t h2 = (wv.z() >> 4) & 0x0F0F0F0Fu, h3 = (wv.w() >> 4) & 0x0F0F0F0Fu;
                const uint32_t * xe = reinterpret_cast<const uint32_t *>(xrow_e + (size_t)g * 16);
                const uint32_t * xo = reinterpret_cast<const uint32_t *>(xrow_o + (size_t)g * 16);
                // dp4a_s8u8(a, b, c) = c + sum (int8)a * (uint8)b:
                // activations are the signed operand, nibbles the unsigned one
                int32_t qd = 0;
                qd = dp4a_s8u8(xe[0], l0, qd);
                qd = dp4a_s8u8(xe[1], l1, qd);
                qd = dp4a_s8u8(xe[2], l2, qd);
                qd = dp4a_s8u8(xe[3], l3, qd);
                qd = dp4a_s8u8(xo[0], h0, qd);
                qd = dp4a_s8u8(xo[1], h1, qd);
                qd = dp4a_s8u8(xo[2], h2, qd);
                qd = dp4a_s8u8(xo[3], h3, qd);
                const float sa = w4_h2f(asa[g]);
                const size_t mo = (size_t)g * RB + sg;
                acc += sa * (w4_h2f(meta[mo]) * (float)qd + w4_h2f(meta[(size_t)RB * ng + mo]) * xs[g]);
            }
            const sub_group sgg = it.get_sub_group();
            const float tot = reduce_over_group(sgg, acc, plus<float>());
            if (lane == 0) {
                // M == 1: `n` is the output *column* of the single output row,
                // so both out and residual are indexed by n directly (the row
                // stride only matters for M > 1, which uses the matmul).
                (void)out_stride;
                float v = alpha * tot;
                if (residual) {
                    v += residual[n];
                }
                out[n] = v;
            }
        });
    });
}

void w4_gemv_launch(queue & q, const uint8_t * vals, const uint16_t * scale, const uint16_t * off,
                    const int8_t * axe, const int8_t * axo, const uint16_t * asa, const float * xs, float * out,
                    int out_stride, const float * residual, float alpha, int K, int N) {
    const int ng = K / 32;
    const int rb = w4_rb_for(q);
    const auto fits = [&](int n) { return (size_t)2 * (size_t)n * (size_t)ng * sizeof(uint16_t) <= (size_t)si::dev::for_queue(q).slm.budget_bytes; };
    if (rb == 8 && fits(8)) {
        w4_gemv_impl<8>(q, vals, scale, off, axe, axo, asa, xs, out, out_stride, residual, alpha, K, N);
    } else if (rb == 32 && fits(32)) {
        w4_gemv_impl<32>(q, vals, scale, off, axe, axo, asa, xs, out, out_stride, residual, alpha, K, N);
    } else if (fits(16)) {
        w4_gemv_impl<16>(q, vals, scale, off, axe, axo, asa, xs, out, out_stride, residual, alpha, K, N);
    } else {
        w4_gemv_impl<8>(q, vals, scale, off, axe, axo, asa, xs, out, out_stride, residual, alpha, K, N);
    }
}

// ---------------------------------------------------------------------------
// 2-bit draft store (w2t).  Same shape, loop order and epilogue as the u4 GEMV
// above, one difference per stage:
//   * the weight plane is 2 bits per weight in *element* order, so a byte holds
//     weights 4j..4j+3 and expands to exactly one dp4a word - no even/odd
//     activation deinterleave is needed and `xq` is the contiguous per-32-group
//     int8 activation the int8 path already produces;
//   * the levels are 0..3, which are valid *unsigned* dp4a operands as they
//     stand, so unlike the int8 path there is no 0x80 bias and no
//     128*sum(a) correction;
//   * one group is 8 bytes, so a lane reads 16 weights per 8-byte load instead
//     of u4's 8 weights per 16-byte load.
// 0.375 B/weight against u4's 0.625 is what the draft pays once per drafted
// token; the expansion is ~9 ALU ops per 4 weights, i.e. ~2e9 ops/s at the
// resulting byte rate, far under the issue budget, so the kernel stays
// bandwidth bound like the u4 one.
template <int RB, int PAIR = 1>
static void w2_gemv_impl(queue & q, const uint8_t * vals, const uint16_t * scale, const uint16_t * off,
                         const int8_t * xq, const uint16_t * asa, const float * xs, float * out, int out_stride,
                         const float * residual, float alpha, int K, int N) {
    const int ng = K / 32;
    constexpr int TX = RB * 32;
    const int nwg = (N + RB - 1) / RB;
    q.submit([&](handler & h) {
        local_accessor<uint16_t, 1> meta((size_t)2 * RB * ng, h);
        h.parallel_for(nd_range<1>((size_t)nwg * TX, TX), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int lid = (int)it.get_local_id(0);
            const int sg = lid / 32;
            const int lane = lid % 32;
            const int n0 = (int)it.get_group(0) * RB;
            for (int i = lid; i < RB * ng; i += TX) {
                const int g = i / RB;
                const int r = i % RB;
                const int n = n0 + r;
                const bool ok = n < N;
                const size_t src = (size_t)g * N + n;
                meta[i] = ok ? scale[src] : (uint16_t)0;
                meta[(size_t)RB * ng + i] = ok ? off[src] : (uint16_t)0;
            }
            sycl::group_barrier(it.get_group());
            const int n = n0 + sg;
            if (n >= N) {
                return;
            }
            const uint8_t * wrow = vals + (size_t)n * (size_t)(K / 4);
            float acc = 0.f;
            // byte -> the four weights it holds, one per dp4a byte lane
            auto expand = [](uint32_t b) {
                return (b & 3u) | (((b >> 2) & 3u) << 8) | (((b >> 4) & 3u) << 16) | (((b >> 6) & 3u) << 24);
            };
            auto byte = [](uint32_t v, int j) {
                return j == 0 ? v : (j == 1 ? (v >> 8) : (j == 2 ? (v >> 16) : (v >> 24)));
            };
            // PAIR: one 32-value group is 8 bytes, so the narrow form issues
            // 8-byte loads where the u4 path issues 16.  Widening it to two
            // groups per uint4 measured *worse* (0.517 ms / 243 GB/s against
            // 0.467 / 270 at the head shape, K=5120 N=65536) - fewer words live
            // beats a wider load here - so PAIR defaults to 0 and PF_W2_PAIR=1
            // is the A/B.
            const int ngp = PAIR ? (ng / 2) : ng;
            for (int gp = lane; gp < ngp; gp += 32) {
                const int g = PAIR ? gp * 2 : gp;
                const uint32_t * xw = reinterpret_cast<const uint32_t *>(xq + (size_t)g * 32);
                int32_t qd = 0;
                if constexpr (PAIR == 1) {
                    // wv.x()/wv.y() = group g, wv.z()/wv.w() = group g+1
                    const uint4 wv = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 8);
                    int32_t q1 = 0;
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        qd = dp4a_s8u8(xw[j], expand(byte(wv.x(), j)), qd);
                        qd = dp4a_s8u8(xw[4 + j], expand(byte(wv.y(), j)), qd);
                        q1 = dp4a_s8u8(xw[8 + j], expand(byte(wv.z(), j)), q1);
                        q1 = dp4a_s8u8(xw[12 + j], expand(byte(wv.w(), j)), q1);
                    }
                    const float sa1 = w4_h2f(asa[g + 1]);
                    const size_t mo1 = (size_t)(g + 1) * RB + sg;
                    acc += sa1 * (w4_h2f(meta[mo1]) * (float)q1
                                  + w4_h2f(meta[(size_t)RB * ng + mo1]) * xs[g + 1]);
                } else {
                    const sycl::uint2 wv = *reinterpret_cast<const sycl::uint2 *>(wrow + (size_t)g * 8);
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        qd = dp4a_s8u8(xw[j], expand(byte(wv.x(), j)), qd);
                        qd = dp4a_s8u8(xw[4 + j], expand(byte(wv.y(), j)), qd);
                    }
                }
                const float sa = w4_h2f(asa[g]);
                const size_t mo = (size_t)g * RB + sg;
                acc += sa * (w4_h2f(meta[mo]) * (float)qd + w4_h2f(meta[(size_t)RB * ng + mo]) * xs[g]);
            }
            const sub_group sgg = it.get_sub_group();
            const float tot = reduce_over_group(sgg, acc, plus<float>());
            if (lane == 0) {
                (void)out_stride;
                float v = alpha * tot;
                if (residual) {
                    v += residual[n];
                }
                out[n] = v;
            }
        });
    });
}

void w2_gemv_launch(queue & q, const uint8_t * vals, const uint16_t * scale, const uint16_t * off,
                    const int8_t * xq, const uint16_t * asa, const float * xs, float * out, int out_stride,
                    const float * residual, float alpha, int K, int N) {
    const int ng = K / 32;
    const auto fits = [&](int rb) {
        return (size_t)2 * (size_t)rb * (size_t)ng * sizeof(uint16_t) <= (size_t)si::dev::for_queue(q).slm.budget_bytes;
    };
    // Two groups per load (PAIR) measured *worse* at the head shape - 0.517 ms
    // against 0.467 ms for one group per 8-byte load, i.e. 243 vs 270 GB/s - so
    // the default is the narrow form and PF_W2_PAIR=1 is the A/B.  Both reach
    // the same 0.625 -> 0.375 B/weight byte count; the narrow one just keeps
    // fewer words live and issues more, smaller loads.
    static const bool pair = [] {
        const char * e = si::env::str("PF_W2_PAIR");
        return e && atoi(e) != 0;
    }();
    const bool p2 = pair && (K % 64) == 0;
    // same row-block ladder as the u4 GEMV: RB=16 is the tuned default and the
    // SLM (step+off for RB rows x ng groups) is what decides the fallback.
    if (fits(16)) {
        p2 ? w2_gemv_impl<16, 1>(q, vals, scale, off, xq, asa, xs, out, out_stride, residual, alpha, K, N)
           : w2_gemv_impl<16, 0>(q, vals, scale, off, xq, asa, xs, out, out_stride, residual, alpha, K, N);
    } else if (fits(8)) {
        p2 ? w2_gemv_impl<8, 1>(q, vals, scale, off, xq, asa, xs, out, out_stride, residual, alpha, K, N)
           : w2_gemv_impl<8, 0>(q, vals, scale, off, xq, asa, xs, out, out_stride, residual, alpha, K, N);
    } else {
        p2 ? w2_gemv_impl<4, 1>(q, vals, scale, off, xq, asa, xs, out, out_stride, residual, alpha, K, N)
           : w2_gemv_impl<4, 0>(q, vals, scale, off, xq, asa, xs, out, out_stride, residual, alpha, K, N);
    }
}

// i8_grp_gemv_rows_multi_impl: one launch for a whole call group's int8
// (per-32-group f16 scale) segments, which share the quantized activation and the
// K.  The per-row arithmetic is i8_grp_gemv_impl's, unchanged (same lane->group
// mapping, same sub-group tree reduction), so every row stays bit-identical to
// the M=1 decode GEMV.  See i8_grp_seg in kernels.h for why.
template <int M, int NS>
static void i8_grp_gemv_rows_multi_impl(queue & q, const i8_grp_seg * segs, const int8_t * xq,
                                        const uint16_t * asa, const float * xs, int K, int total_rows) {
    const int ng = K / 32;
    // The descriptors must reach the kernel *by value*: the caller keeps them in
    // host memory (a stack array), and a device dereference of that reads zeros -
    // which looks like a correct-looking, silently empty GEMV.  Copying them into
    // the lambda's closure puts them in the kernel argument blob.
    i8_grp_seg seg_v[NS];
#pragma unroll
    for (int i = 0; i < NS; i++) {
        seg_v[i] = segs[i];
    }
    // One work-group per output row, 32 threads = one sub-group, so the row ->
    // (segment, row) map is a scan over NS (<= 4) captured values and there is no
    // cross-work-group reduction: the sub-group tree below is the only one.
    // Measured no worse than 4 rows per work-group on the narrow shapes.
    constexpr int TX = 32;
    q.submit([&](handler & h) {
        local_accessor<uint16_t, 1> meta((size_t)ng, h);
        h.parallel_for(nd_range<1>((size_t)total_rows * TX, TX), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int lane = (int)it.get_local_id(0);
            const int fr = (int)it.get_group(0);
            int rem = fr;
            int si = 0;
#pragma unroll
            for (int t = 0; t < NS; t++) {
                // Compare against the CURRENT segment, not segment t: with
                // NS >= 3 the middle iteration used to re-test a row already
                // inside segment 0 against segment 1's width and fold it into
                // segment 2 (the 3-segment q/k/v call read the wrong weights
                // for every q row past seg1.n_rows).
                if (t + 1 < NS && rem >= seg_v[si].n_rows) {
                    rem -= seg_v[si].n_rows;
                    si = t + 1;
                }
            }
            const i8_grp_seg & S = seg_v[si];
            const int n = rem;
            // g-major scale staging for this row (the plane is [K/32][n_rows] of
            // its own segment, or a row slice of a larger store with wsc_stride),
            // then the same group loop as the M=1 GEMV.
            const int wsc_stride = S.wsc_stride > 0 ? S.wsc_stride : S.n_rows;
            for (int g = lane; g < ng; g += 32) {
                meta[g] = S.wsc[(size_t)g * wsc_stride + n];
            }
            sycl::group_barrier(it.get_group());
            const int8_t * wrow = S.w8 + (size_t)n * K;
            float acc[M];
#pragma unroll
            for (int m = 0; m < M; m++) {
                acc[m] = 0.f;
            }
            for (int g = lane; g < ng; g += 32) {
                const uint4 w0 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32);
                const uint4 w1 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32 + 16);
                const float scw = w4_h2f(meta[g]);
#pragma unroll
                for (int m = 0; m < M; m++) {
                    const uint4 x0 = *reinterpret_cast<const uint4 *>(xq + (size_t)m * K + (size_t)g * 32);
                    const uint4 x1 = *reinterpret_cast<const uint4 *>(xq + (size_t)m * K + (size_t)g * 32 + 16);
                    int32_t qd = 0;
                    qd = dp4a_s8u8((int32_t)x0.x(), w0.x() ^ 0x80808080u, qd);
                    qd = dp4a_s8u8((int32_t)x0.y(), w0.y() ^ 0x80808080u, qd);
                    qd = dp4a_s8u8((int32_t)x0.z(), w0.z() ^ 0x80808080u, qd);
                    qd = dp4a_s8u8((int32_t)x0.w(), w0.w() ^ 0x80808080u, qd);
                    qd = dp4a_s8u8((int32_t)x1.x(), w1.x() ^ 0x80808080u, qd);
                    qd = dp4a_s8u8((int32_t)x1.y(), w1.y() ^ 0x80808080u, qd);
                    qd = dp4a_s8u8((int32_t)x1.z(), w1.z() ^ 0x80808080u, qd);
                    qd = dp4a_s8u8((int32_t)x1.w(), w1.w() ^ 0x80808080u, qd);
                    qd -= 128 * (int32_t)xs[(size_t)m * ng + g]; // undo the XOR bias
                    acc[m] += w4_h2f(asa[(size_t)m * ng + g]) * scw * (float)qd;
                }
            }
            const sub_group sgg = it.get_sub_group();
#pragma unroll
            for (int m = 0; m < M; m++) {
                const float tot = reduce_over_group(sgg, acc[m], plus<float>());
                if (lane == 0) {
                    float v = S.alpha * tot;
                    if (S.residual) {
                        v += S.residual[(size_t)m * S.out_stride + n];
                    }
                    S.out[(size_t)m * S.out_stride + n] = v;
                }
            }
        });
    });
}

#define I8GM(mm, ns) i8_grp_gemv_rows_multi_impl<mm, ns>(q, segs, xq, asa, xs, K, total_rows)

template <int M>
static void i8_grp_gemv_rows_multi_pick(queue & q, const i8_grp_seg * segs, int n_segs, const int8_t * xq,
                                         const uint16_t * asa, const float * xs, int K, int total_rows) {
    switch (n_segs) {
    case 1: I8GM(M, 1); return;
    case 2: I8GM(M, 2); return;
    case 3: I8GM(M, 3); return;
    case 4: I8GM(M, 4); return;
    default: break;
    }
    throw std::runtime_error("i8_grp_gemv_rows_multi_launch: too many segments");
}

#undef I8GM

void i8_grp_gemv_rows_multi_launch(queue & q, const i8_grp_seg * segs, int n_segs, int total_rows,
                                    const int8_t * xq, const uint16_t * asa, const float * xs, int M, int K) {
#define I8GR(mm) i8_grp_gemv_rows_multi_pick<mm>(q, segs, n_segs, xq, asa, xs, K, total_rows)
    switch (M) {
    case 1: I8GR(1); return;
    case 2: I8GR(2); return;
    case 3: I8GR(3); return;
    case 4: I8GR(4); return;
    case 5: I8GR(5); return;
    case 6: I8GR(6); return;
    case 7: I8GR(7); return;
    case 8: I8GR(8); return;
    case 9: I8GR(9); return;
    case 10: I8GR(10); return;
    case 11: I8GR(11); return;
    case 12: I8GR(12); return;
    case 13: I8GR(13); return;
    default: break;
    }
#undef I8GR
    throw std::runtime_error("i8_grp_gemv_rows_multi_launch: unsupported M");
}

void i8_grp_gemv_rows_launch(queue & q, const int8_t * w8, const uint16_t * wsc, const int8_t * xq,
                             const uint16_t * asa, const float * xs, float * out, int out_stride,
                             const float * residual, float alpha, int M, int K, int N) {
    const i8_grp_seg s = {w8, wsc, N, out, out_stride, alpha, residual};
    i8_grp_gemv_rows_multi_launch(q, &s, 1, N, xq, asa, xs, M, K);
}


// int8 decode GEMV with per-32-group scales (M == 1), the int8 counterpart of
// w4_gemv_launch:
//   y[n] = sum_g asa[g] * step[g][n] * QDOT_g[n]
// with QDOT the signed dot of the group's int8 weights and activations.  The
// weights are signed, and dp4a_s8u8 takes (signed, unsigned), so the weight word
// is XORed with 0x80 (which adds 128 to each byte) and the resulting
// 128*sum(x) bias is removed with the group's activation sum.
template <int RB>
static void i8_grp_gemv_impl(queue & q, const int8_t * w8, const uint16_t * wsc, const int8_t * xq,
                             const uint16_t * asa, const float * xs, float * out, const float * residual,
                             float alpha, int K, int N) {
    const int ng = K / 32;
    constexpr int TX = RB * 32;
    const int nwg = (N + RB - 1) / RB;
    q.submit([&](handler & h) {
        local_accessor<uint16_t, 1> meta((size_t)RB * ng, h);
        h.parallel_for(nd_range<1>((size_t)nwg * TX, TX), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int lid = (int)it.get_local_id(0);
            const int sg = lid / 32;
            const int lane = lid % 32;
            const int n0 = (int)it.get_group(0) * RB;
            // g-major / row-inner staging (see the file header)
            for (int i = lid; i < RB * ng; i += TX) {
                const int g = i / RB;
                const int r = i % RB;
                const int n = n0 + r;
                meta[i] = (n < N) ? wsc[(size_t)g * N + n] : (uint16_t)0;
            }
            sycl::group_barrier(it.get_group());
            const int n = n0 + sg;
            if (n >= N) {
                return;
            }
            const int8_t * wrow = w8 + (size_t)n * K;
            float acc = 0.f;
            for (int g = lane; g < ng; g += 32) {
                const uint4 w0 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32);
                const uint4 w1 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32 + 16);
                const uint4 x0 = *reinterpret_cast<const uint4 *>(xq + (size_t)g * 32);
                const uint4 x1 = *reinterpret_cast<const uint4 *>(xq + (size_t)g * 32 + 16);
                int32_t qd = 0;
                qd = dp4a_s8u8((int32_t)x0.x(), w0.x() ^ 0x80808080u, qd);
                qd = dp4a_s8u8((int32_t)x0.y(), w0.y() ^ 0x80808080u, qd);
                qd = dp4a_s8u8((int32_t)x0.z(), w0.z() ^ 0x80808080u, qd);
                qd = dp4a_s8u8((int32_t)x0.w(), w0.w() ^ 0x80808080u, qd);
                qd = dp4a_s8u8((int32_t)x1.x(), w1.x() ^ 0x80808080u, qd);
                qd = dp4a_s8u8((int32_t)x1.y(), w1.y() ^ 0x80808080u, qd);
                qd = dp4a_s8u8((int32_t)x1.z(), w1.z() ^ 0x80808080u, qd);
                qd = dp4a_s8u8((int32_t)x1.w(), w1.w() ^ 0x80808080u, qd);
                qd -= 128 * (int32_t)xs[g]; // undo the XOR bias
                acc += w4_h2f(asa[g]) * w4_h2f(meta[(size_t)g * RB + sg]) * (float)qd;
            }
            const sub_group sgg = it.get_sub_group();
            const float tot = reduce_over_group(sgg, acc, plus<float>());
            if (lane == 0) {
                float v = alpha * tot;
                if (residual) {
                    v += residual[n];
                }
                out[n] = v;
            }
        });
    });
}

// Split-K int8 grouped GEMV: SK sub-groups share one output row, each summing
// a contiguous range of the row's 32-value groups.  Same per-group arithmetic
// as i8_grp_gemv_impl; only the final fold differs (sub-group partials summed
// in sub-group order).  This is for the shapes the decode's narrow projections
// have - N = n_embd/n_kv = 896/128 with K = 4864 - where one warp per row
// leaves most of the card idle because there are fewer rows than warp slots.
template <int SK>
static void i8_grp_gemv_sk_impl(queue & q, const int8_t * w8, const uint16_t * wsc, const int8_t * xq,
                                const uint16_t * asa, const float * xs, float * out, const float * residual,
                                float alpha, int K, int N) {
    const int ng = K / 32;
    const int chunk = (ng + SK - 1) / SK;
    constexpr int TX = SK * 32;
    q.submit([&](handler & h) {
        local_accessor<float, 1> part((size_t)SK, h);
        h.parallel_for(nd_range<1>((size_t)N * TX, TX), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int n = (int)it.get_group(0);
            const int sg = (int)it.get_local_id(0) / 32;
            const int lane = (int)it.get_local_id(0) % 32;
            const int g0 = sg * chunk;
            const int g1 = sycl::min(ng, g0 + chunk);
            const int8_t * wrow = w8 + (size_t)n * K;
            float acc = 0.f;
            for (int g = g0 + lane; g < g1; g += 32) {
                const uint4 w0 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32);
                const uint4 w1 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32 + 16);
                const uint4 x0 = *reinterpret_cast<const uint4 *>(xq + (size_t)g * 32);
                const uint4 x1 = *reinterpret_cast<const uint4 *>(xq + (size_t)g * 32 + 16);
                int32_t qd = 0;
                qd = dp4a_s8u8((int32_t)x0.x(), w0.x() ^ 0x80808080u, qd);
                qd = dp4a_s8u8((int32_t)x0.y(), w0.y() ^ 0x80808080u, qd);
                qd = dp4a_s8u8((int32_t)x0.z(), w0.z() ^ 0x80808080u, qd);
                qd = dp4a_s8u8((int32_t)x0.w(), w0.w() ^ 0x80808080u, qd);
                qd = dp4a_s8u8((int32_t)x1.x(), w1.x() ^ 0x80808080u, qd);
                qd = dp4a_s8u8((int32_t)x1.y(), w1.y() ^ 0x80808080u, qd);
                qd = dp4a_s8u8((int32_t)x1.z(), w1.z() ^ 0x80808080u, qd);
                qd = dp4a_s8u8((int32_t)x1.w(), w1.w() ^ 0x80808080u, qd);
                qd -= 128 * (int32_t)xs[g];
                acc += w4_h2f(asa[g]) * w4_h2f(wsc[(size_t)g * N + n]) * (float)qd;
            }
            const sub_group sgg = it.get_sub_group();
            const float tot = reduce_over_group(sgg, acc, plus<float>());
            if (lane == 0) {
                part[sg] = tot;
            }
            sycl::group_barrier(it.get_group());
            if (it.get_local_id(0) == 0) {
                float v = 0.f;
                for (int s = 0; s < SK; s++) {
                    v += part[s];
                }
                v *= alpha;
                if (residual) {
                    v += residual[n];
                }
                out[n] = v;
            }
        });
    });
}

void i8_grp_gemv_sk_launch(queue & q, const int8_t * w8, const uint16_t * wsc, const int8_t * xq,
                           const uint16_t * asa, const float * xs, float * out, const float * residual, float alpha,
                           int K, int N, int sk) {
    // round down to an instantiated sub-group count (the caller only passes >= 2)
    if (sk >= 8) {
        i8_grp_gemv_sk_impl<8>(q, w8, wsc, xq, asa, xs, out, residual, alpha, K, N);
    } else if (sk >= 6) {
        i8_grp_gemv_sk_impl<6>(q, w8, wsc, xq, asa, xs, out, residual, alpha, K, N);
    } else if (sk >= 4) {
        i8_grp_gemv_sk_impl<4>(q, w8, wsc, xq, asa, xs, out, residual, alpha, K, N);
    } else if (sk >= 3) {
        i8_grp_gemv_sk_impl<3>(q, w8, wsc, xq, asa, xs, out, residual, alpha, K, N);
    } else {
        i8_grp_gemv_sk_impl<2>(q, w8, wsc, xq, asa, xs, out, residual, alpha, K, N);
    }
}

// Fused activation quantize + grouped int8 GEMV for the M == 1 decode.
//
// The decode's per-call cost is dominated by the *number* of kernels, not their
// bytes: a decoder like Qwen2-VL is n_embd 896 / n_ff 4864, so most of its
// projections are 0.1-9 MB and a 5 us launch floor is a large share of each.
// This kernel merges the activation quantizer (one work-group per group) and a
// whole *call*'s segments (q|k|v, gate|up) into one launch:
//
//   * phase 1 quantizes the call's activation into SLM with the arithmetic of
//     `act_quant_grp_launch` - same 32-value group, same sub-group max, same
//     round/clamp, same integer group sum - so the int8 values and the f16
//     scales are bit-identical to the global-buffer kernel;
//   * phase 2 stages each row's per-group weight scales, from its own segment's
//     scale plane (`[ng][N_seg]`), which lets the segments differ in width and
//     output stride (q 896, k/v 128);
//   * phase 3 is `i8_grp_gemv_impl`'s row arithmetic unchanged (same lane ->
//     group map, same sub-group reduction), reading the quantized activation
//     from SLM.
//
// So the output is bit-identical to quantize + one launch per segment; only the
// launch count changes.  RB rows per work-group matches the per-segment GEMV's
// shape so the scale staging keeps its coalescing.
template <int RB, int NS, bool POST_SILU = false>
static void i8_grp_quant_gemv_impl(queue & q, const i8_grp_seg * segs, int total_rows, const float * x,
                                   const float * up, int K, float post_silu_scale = 0.f) {
    const int ng = K / 32;
    constexpr int TX = RB * 32;
    const int nwg = (total_rows + RB - 1) / RB;
    // The descriptors must reach the kernel by value (a host stack array would
    // be read as zeros on the device); see i8_grp_gemv_rows_multi_impl.
    i8_grp_seg sv[NS];
#pragma unroll
    for (int i = 0; i < NS; i++) {
        sv[i] = segs[i];
    }
    q.submit([&](handler & h) {
        local_accessor<int, 1> xq_s((size_t)K / 4, h);
        local_accessor<uint16_t, 1> asa_s((size_t)ng, h);
        local_accessor<float, 1> xs_s((size_t)ng, h);
        local_accessor<uint16_t, 1> meta((size_t)RB * (size_t)ng, h);
        h.parallel_for(nd_range<1>((size_t)nwg * TX, TX), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int lid = (int)it.get_local_id(0);
            const int sg = lid / 32;
            const int lane = lid % 32;
            int8_t * xq_b = reinterpret_cast<int8_t *>(xq_s.get_multi_ptr<sycl::access::decorated::no>().get());
            // ---- phase 1: the call's activation, bit-identical to
            // act_quant_grp_launch (M == 1, so the row offset is 0) ----
            for (int g = sg; g < ng; g += RB) {
                const int idx = g * 32 + lane;
                float v = x[idx];
                if (up) {
                    v = silu_f(v) * up[idx];
                }
                const float mx = reduce_over_group(it.get_sub_group(), sycl::fabs(v), sycl::maximum<float>());
                const float sc = mx > 0.f ? mx / 127.0f : 1.0f;
                const float inv = 1.0f / sc;
                const int qi = (int)sycl::round(v * inv);
                const int8_t qv = (int8_t)sycl::max(-127, sycl::min(127, qi));
                const int gsum = reduce_over_group(it.get_sub_group(), (int)qv, sycl::plus<int>());
                if (lane == 0) {
                    sycl::half hsc(sc);
                    uint16_t bits;
                    __builtin_memcpy((void *)&bits, &hsc, sizeof(bits));
                    asa_s[g] = bits;
                    xs_s[g] = (float)gsum;
                }
                xq_b[idx] = qv;
            }
            sycl::group_barrier(it.get_group());
            // ---- phase 2: each row's weight scales, from its own segment ----
            for (int i = lid; i < RB * ng; i += TX) {
                const int g = i / RB;
                const int row = (int)it.get_group(0) * RB + (i % RB);
                uint16_t bits = 0;
                if (row < total_rows) {
                    int b = 0, s = 0, nr = sv[0].n_rows;
                    while (row >= b + nr && s + 1 < NS) {
                        b += nr;
                        s++;
                        nr = sv[s].n_rows;
                    }
                    bits = sv[s].wsc[(size_t)g * sv[s].n_rows + (row - b)];
                }
                meta[i] = bits;
            }
            sycl::group_barrier(it.get_group());
            // ---- phase 3: one row per sub-group, i8_grp_gemv_impl's loop ----
            const int row = (int)it.get_group(0) * RB + sg;
            if (row >= total_rows) {
                return;
            }
            int b = 0, s = 0, nr = sv[0].n_rows;
            while (row >= b + nr && s + 1 < NS) {
                b += nr;
                s++;
                nr = sv[s].n_rows;
            }
            const i8_grp_seg & S = sv[s];
            const int n = row - b;
            const int8_t * wrow = S.w8 + (size_t)n * K;
            float acc = 0.f;
            for (int g = lane; g < ng; g += 32) {
                const uint4 w0 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32);
                const uint4 w1 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32 + 16);
                const int * xp = xq_s.get_multi_ptr<sycl::access::decorated::no>().get() + (size_t)g * 8;
                int32_t qd = 0;
                qd = dp4a_s8u8(xp[0], w0.x() ^ 0x80808080u, qd);
                qd = dp4a_s8u8(xp[1], w0.y() ^ 0x80808080u, qd);
                qd = dp4a_s8u8(xp[2], w0.z() ^ 0x80808080u, qd);
                qd = dp4a_s8u8(xp[3], w0.w() ^ 0x80808080u, qd);
                qd = dp4a_s8u8(xp[4], w1.x() ^ 0x80808080u, qd);
                qd = dp4a_s8u8(xp[5], w1.y() ^ 0x80808080u, qd);
                qd = dp4a_s8u8(xp[6], w1.z() ^ 0x80808080u, qd);
                qd = dp4a_s8u8(xp[7], w1.w() ^ 0x80808080u, qd);
                qd -= 128 * (int32_t)xs_s[g];
                acc += w4_h2f(asa_s[g]) * w4_h2f(meta[(size_t)g * RB + sg]) * (float)qd;
            }
            const sub_group sgg = it.get_sub_group();
            const float tot = reduce_over_group(sgg, acc, plus<float>());
            if (lane == 0) {
                float v = S.alpha * tot;
                if (S.residual) {
                    v += S.residual[n];
                }
                if constexpr (POST_SILU) {
                    v = silu_f(v * post_silu_scale);
                }
                S.out[n] = v;
            }
        });
    });
}

// Warp-split variant of i8_grp_quant_gemv_impl for shapes whose row grid
// underfills the card (K = 2048 shared gate/up: 1024 rows, 1 warp/row; K =
// 8192 HC down: 256 rows, 16 work-groups).  W warps share a row: every group's
// integer qd is computed by one of the row's W*32 lanes, staged in SLM, and
// the first warp then executes the baseline's accumulation loop and sub-group
// reduction unchanged, so the result is bit-identical (integers are exact;
// the floating accumulation order is the original one).
//
// FAST (round-7): signed dp4a_s8s8 (the 0x80 bias XOR, per-group activation
// sum reduction and xs plane are redundant integer identities), the f16 weight
// scale read straight from the g-major plane instead of staged in SLM, and an
// optional `tiles` row-tile loop per work-group so the activation quantizer is
// shared by several row tiles instead of re-run per tile.  Same integer qd,
// same float accumulation order and same reduction -> bit-identical.
template <int RB, int NS, int W, bool POST_SILU, bool FAST>
static void i8_grp_quant_gemv_vsplit_impl(queue & q, const i8_grp_seg * segs, int total_rows, const float * x,
                                           const float * up, int K, int tiles, float post_silu_scale = 0.f) {
    const int ng = K / 32;
    constexpr int TX = RB * W * 32;
    const int per_wg = RB * tiles;
    const int nwg = (total_rows + per_wg - 1) / per_wg;
    i8_grp_seg sv[NS];
#pragma unroll
    for (int i = 0; i < NS; i++) {
        sv[i] = segs[i];
    }
    q.submit([&](handler & h) {
        local_accessor<int, 1> xq_s((size_t)K / 4, h);
        local_accessor<uint16_t, 1> asa_s((size_t)ng, h);
        local_accessor<float, 1> xs_s((size_t)(FAST ? 1 : ng), h);
        local_accessor<uint16_t, 1> meta((size_t)(FAST ? 1 : RB * ng), h);
        local_accessor<int32_t, 1> exch((size_t)RB * (size_t)ng, h);
        h.parallel_for(nd_range<1>((size_t)nwg * TX, TX), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int lid = (int)it.get_local_id(0);
            const int warp = lid / 32;
            const int lane = lid % 32;
            const int rloc = warp / W;
            const int wi = warp % W;
            int8_t * xq_b = reinterpret_cast<int8_t *>(xq_s.get_multi_ptr<sycl::access::decorated::no>().get());
            for (int g = warp; g < ng; g += RB * W) {
                const int idx = g * 32 + lane;
                float v = x[idx];
                if (up) {
                    v = silu_f(v) * up[idx];
                }
                const float mx = reduce_over_group(it.get_sub_group(), sycl::fabs(v), sycl::maximum<float>());
                const float sc = mx > 0.f ? mx / 127.0f : 1.0f;
                const float inv = 1.0f / sc;
                const int qi = (int)sycl::round(v * inv);
                const int8_t qv = (int8_t)sycl::max(-127, sycl::min(127, qi));
                if constexpr (!FAST) {
                    const int gsum = reduce_over_group(it.get_sub_group(), (int)qv, sycl::plus<int>());
                    if (lane == 0) {
                        xs_s[g] = (float)gsum;
                    }
                }
                if (lane == 0) {
                    sycl::half hsc(sc);
                    uint16_t bits;
                    __builtin_memcpy((void *)&bits, &hsc, sizeof(bits));
                    asa_s[g] = bits;
                }
                xq_b[idx] = qv;
            }
            sycl::group_barrier(it.get_group());
            if constexpr (!FAST) {
                for (int i = lid; i < RB * ng; i += TX) {
                    const int g = i / RB;
                    const int row = (int)it.get_group(0) * RB + (i % RB);
                    uint16_t bits = 0;
                    if (row < total_rows) {
                        int b = 0, s = 0, nr = sv[0].n_rows;
                        while (row >= b + nr && s + 1 < NS) {
                            b += nr;
                            s++;
                            nr = sv[s].n_rows;
                        }
                        bits = sv[s].wsc[(size_t)g * sv[s].n_rows + (row - b)];
                    }
                    meta[i] = bits;
                }
                sycl::group_barrier(it.get_group());
            }
            for (int t = 0; t < tiles; t++) {
                const int rbase = (int)it.get_group(0) * per_wg + t * RB;
                const int row = rbase + rloc;
                if (row < total_rows) {
                    int b = 0, s = 0, nr = sv[0].n_rows;
                    while (row >= b + nr && s + 1 < NS) {
                        b += nr;
                        s++;
                        nr = sv[s].n_rows;
                    }
                    const i8_grp_seg & S = sv[s];
                    const int n = row - b;
                    const int8_t * wrow = S.w8 + (size_t)n * K;
                    const int * xqg = xq_s.get_multi_ptr<sycl::access::decorated::no>().get();
                    for (int g = wi * 32 + lane; g < ng; g += W * 32) {
                        const uint4 w0 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32);
                        const uint4 w1 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32 + 16);
                        const int * xp = xqg + (size_t)g * 8;
                        int32_t q0 = 0, q1 = 0, q2 = 0, q3 = 0;
                        if constexpr (FAST) {
                            q0 = dp4a_s8s8((int32_t)xp[0], w0.x(), q0);
                            q1 = dp4a_s8s8((int32_t)xp[1], w0.y(), q1);
                            q2 = dp4a_s8s8((int32_t)xp[2], w0.z(), q2);
                            q3 = dp4a_s8s8((int32_t)xp[3], w0.w(), q3);
                            q0 = dp4a_s8s8((int32_t)xp[4], w1.x(), q0);
                            q1 = dp4a_s8s8((int32_t)xp[5], w1.y(), q1);
                            q2 = dp4a_s8s8((int32_t)xp[6], w1.z(), q2);
                            q3 = dp4a_s8s8((int32_t)xp[7], w1.w(), q3);
                        } else {
                            q0 = dp4a_s8u8((int32_t)xp[0], w0.x() ^ 0x80808080u, q0);
                            q1 = dp4a_s8u8((int32_t)xp[1], w0.y() ^ 0x80808080u, q1);
                            q2 = dp4a_s8u8((int32_t)xp[2], w0.z() ^ 0x80808080u, q2);
                            q3 = dp4a_s8u8((int32_t)xp[3], w0.w() ^ 0x80808080u, q3);
                            q0 = dp4a_s8u8((int32_t)xp[4], w1.x() ^ 0x80808080u, q0);
                            q1 = dp4a_s8u8((int32_t)xp[5], w1.y() ^ 0x80808080u, q1);
                            q2 = dp4a_s8u8((int32_t)xp[6], w1.z() ^ 0x80808080u, q2);
                            q3 = dp4a_s8u8((int32_t)xp[7], w1.w() ^ 0x80808080u, q3);
                        }
                        exch[(size_t)rloc * ng + g] = (q0 + q1) + (q2 + q3);
                    }
                }
                sycl::group_barrier(it.get_group());
                if (row < total_rows && wi == 0) {
                    int b = 0, s = 0, nr = sv[0].n_rows;
                    while (row >= b + nr && s + 1 < NS) {
                        b += nr;
                        s++;
                        nr = sv[s].n_rows;
                    }
                    const i8_grp_seg & S = sv[s];
                    const int n = row - b;
                    const int32_t * qrow = exch.get_multi_ptr<sycl::access::decorated::no>().get() + (size_t)rloc * ng;
                    float acc = 0.f;
                    for (int g = lane; g < ng; g += 32) {
                        int32_t qd = qrow[g];
                        if constexpr (!FAST) {
                            qd -= 128 * (int32_t)xs_s[g];
                        }
                        const float ma = FAST ? w4_h2f(S.wsc[(size_t)g * S.n_rows + n])
                                              : w4_h2f(meta[(size_t)g * RB + rloc]);
                        acc += w4_h2f(asa_s[g]) * ma * (float)qd;
                    }
                    const sub_group sgg = it.get_sub_group();
                    const float tot = reduce_over_group(sgg, acc, plus<float>());
                    if (lane == 0) {
                        float v = S.alpha * tot;
                        if (S.residual) {
                            v += S.residual[n];
                        }
                        if constexpr (POST_SILU) {
                            v = silu_f(v * post_silu_scale);
                        }
                        S.out[n] = v;
                    }
                }
                if (t + 1 < tiles) {
                    sycl::group_barrier(it.get_group());
                }
            }
        });
    });
}

// Signed-dp4a variant of the warp-split kernel for the HC down shape (K 8192,
// N 256): same geometry/tiling/reduction order, but no 0x80 bias XOR, no
// per-group activation sum plane and no xs staging.  The stored int8 weights
// and quantized activations are multiplied directly; integers are exact and
// the float accumulation stays in the baseline's lane order.
template <int RB, int W, bool POST_SILU>
static void i8_grp_quant_gemv_vsplit_signed_impl(queue & q, const i8_grp_seg & S, int K, const float * x,
                                                  float post_silu_scale) {
    const int ng = K / 32;
    constexpr int TX = RB * W * 32;
    const int nwg = (S.n_rows + RB - 1) / RB;
    const int N = S.n_rows;
    q.submit([&](handler & h) {
        local_accessor<int, 1> xq_s((size_t)K / 4, h);
        local_accessor<uint16_t, 1> asa_s((size_t)ng, h);
        local_accessor<uint16_t, 1> meta((size_t)RB * ng, h);
        local_accessor<int32_t, 1> exch((size_t)RB * ng, h);
        h.parallel_for(nd_range<1>((size_t)nwg * TX, TX),
                       [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int lid = (int)it.get_local_id(0);
            const int warp = lid / 32;
            const int lane = lid % 32;
            const int rloc = warp / W;
            const int wi = warp % W;
            const sub_group sg = it.get_sub_group();
            int8_t * xq_b = reinterpret_cast<int8_t *>(xq_s.get_multi_ptr<sycl::access::decorated::no>().get());
            for (int g = warp; g < ng; g += RB * W) {
                const int idx = g * 32 + lane;
                const float v = x[idx];
                const float mx = reduce_over_group(sg, sycl::fabs(v), sycl::maximum<float>());
                const float sc = mx > 0.f ? mx / 127.0f : 1.0f;
                const float inv = 1.0f / sc;
                const int qi = (int)sycl::round(v * inv);
                const int8_t qv = (int8_t)sycl::max(-127, sycl::min(127, qi));
                if (lane == 0) {
                    sycl::half hsc(sc);
                    uint16_t bits;
                    __builtin_memcpy((void *)&bits, &hsc, sizeof(bits));
                    asa_s[g] = bits;
                }
                xq_b[idx] = qv;
            }
            sycl::group_barrier(it.get_group());
            for (int i = lid; i < RB * ng; i += TX) {
                const int g = i / RB;
                const int row = (int)it.get_group(0) * RB + (i % RB);
                meta[i] = row < N ? S.wsc[(size_t)g * N + row] : (uint16_t)0;
            }
            sycl::group_barrier(it.get_group());
            const int row = (int)it.get_group(0) * RB + rloc;
            if (row < N) {
                const int8_t * wrow = S.w8 + (size_t)row * K;
                const int * xqg = xq_s.get_multi_ptr<sycl::access::decorated::no>().get();
                for (int g = wi * 32 + lane; g < ng; g += W * 32) {
                    const uint4 w0 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32);
                    const uint4 w1 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32 + 16);
                    const int * xp = xqg + (size_t)g * 8;
                    int32_t q0 = 0, q1 = 0, q2 = 0, q3 = 0;
                    q0 = dp4a_s8s8((int32_t)xp[0], w0.x(), q0);
                    q1 = dp4a_s8s8((int32_t)xp[1], w0.y(), q1);
                    q2 = dp4a_s8s8((int32_t)xp[2], w0.z(), q2);
                    q3 = dp4a_s8s8((int32_t)xp[3], w0.w(), q3);
                    q0 = dp4a_s8s8((int32_t)xp[4], w1.x(), q0);
                    q1 = dp4a_s8s8((int32_t)xp[5], w1.y(), q1);
                    q2 = dp4a_s8s8((int32_t)xp[6], w1.z(), q2);
                    q3 = dp4a_s8s8((int32_t)xp[7], w1.w(), q3);
                    exch[(size_t)rloc * ng + g] = (q0 + q1) + (q2 + q3);
                }
            }
            sycl::group_barrier(it.get_group());
            if (row < N && wi == 0) {
                const int32_t * qrow = exch.get_multi_ptr<sycl::access::decorated::no>().get() + (size_t)rloc * ng;
                float acc = 0.f;
                for (int g = lane; g < ng; g += 32) {
                    acc += w4_h2f(asa_s[g]) * w4_h2f(meta[(size_t)g * RB + rloc]) * (float)qrow[g];
                }
                const float tot = reduce_over_group(sg, acc, plus<float>());
                if (lane == 0) {
                    float v = S.alpha * tot;
                    if (S.residual) {
                        v += S.residual[row];
                    }
                    if constexpr (POST_SILU) {
                        v = silu_f(v * post_silu_scale);
                    }
                    S.out[row] = v;
                }
            }
        });
    });
}

// K == 512 (ng == 16) down projection: one warp per row already, but only 16
// lanes hold a group.  Lanes 0..15 compute the first 16 bytes of group l and
// lanes 16..31 the second 16; the two integer partial dots are summed with a
// sub-group shift, so lane l's floating term and the 32-lane reduction input
// are the baseline's exact 32-element array.  FAST and `tiles` have the same
// meaning as in the warp-split variant (signed dp4a, direct scale reads, one
// activation quantizer per work-group over `tiles` row tiles; bit-identical).
template <int RB, int NS, bool POST_SILU, bool FAST>
static void i8_grp_quant_gemv_dn16_impl(queue & q, const i8_grp_seg * segs, int total_rows, const float * x,
                                         const float * up, int K, int tiles, float post_silu_scale = 0.f) {
    const int ng = K / 32;
    constexpr int TX = RB * 32;
    const int per_wg = RB * tiles;
    const int nwg = (total_rows + per_wg - 1) / per_wg;
    i8_grp_seg sv[NS];
#pragma unroll
    for (int i = 0; i < NS; i++) {
        sv[i] = segs[i];
    }
    q.submit([&](handler & h) {
        local_accessor<int, 1> xq_s((size_t)K / 4, h);
        local_accessor<uint16_t, 1> asa_s((size_t)ng, h);
        local_accessor<float, 1> xs_s((size_t)(FAST ? 1 : ng), h);
        local_accessor<uint16_t, 1> meta((size_t)(FAST ? 1 : RB * ng), h);
        h.parallel_for(nd_range<1>((size_t)nwg * TX, TX), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int lid = (int)it.get_local_id(0);
            const int sg = lid / 32;
            const int lane = lid % 32;
            int8_t * xq_b = reinterpret_cast<int8_t *>(xq_s.get_multi_ptr<sycl::access::decorated::no>().get());
            for (int g = sg; g < ng; g += RB) {
                const int idx = g * 32 + lane;
                float v = x[idx];
                if (up) {
                    v = silu_f(v) * up[idx];
                }
                const float mx = reduce_over_group(it.get_sub_group(), sycl::fabs(v), sycl::maximum<float>());
                const float sc = mx > 0.f ? mx / 127.0f : 1.0f;
                const float inv = 1.0f / sc;
                const int qi = (int)sycl::round(v * inv);
                const int8_t qv = (int8_t)sycl::max(-127, sycl::min(127, qi));
                if constexpr (!FAST) {
                    const int gsum = reduce_over_group(it.get_sub_group(), (int)qv, sycl::plus<int>());
                    if (lane == 0) {
                        xs_s[g] = (float)gsum;
                    }
                }
                if (lane == 0) {
                    sycl::half hsc(sc);
                    uint16_t bits;
                    __builtin_memcpy((void *)&bits, &hsc, sizeof(bits));
                    asa_s[g] = bits;
                }
                xq_b[idx] = qv;
            }
            sycl::group_barrier(it.get_group());
            if constexpr (!FAST) {
                for (int i = lid; i < RB * ng; i += TX) {
                    const int g = i / RB;
                    const int row = (int)it.get_group(0) * RB + (i % RB);
                    uint16_t bits = 0;
                    if (row < total_rows) {
                        int b = 0, s = 0, nr = sv[0].n_rows;
                        while (row >= b + nr && s + 1 < NS) {
                            b += nr;
                            s++;
                            nr = sv[s].n_rows;
                        }
                        bits = sv[s].wsc[(size_t)g * sv[s].n_rows + (row - b)];
                    }
                    meta[i] = bits;
                }
                sycl::group_barrier(it.get_group());
            }
            for (int t = 0; t < tiles; t++) {
                const int rbase = (int)it.get_group(0) * per_wg + t * RB;
                const int row = rbase + sg;
                if (row >= total_rows) {
                    continue;
                }
                int b = 0, s = 0, nr = sv[0].n_rows;
                while (row >= b + nr && s + 1 < NS) {
                    b += nr;
                    s++;
                    nr = sv[s].n_rows;
                }
                const i8_grp_seg & S = sv[s];
                const int n = row - b;
                const int8_t * wrow = S.w8 + (size_t)n * K;
                const int grp = lane & 15;
                const int part = lane >> 4;
                const uint4 wv = *reinterpret_cast<const uint4 *>(wrow + (size_t)grp * 32 + part * 16);
                const int * xp = xq_s.get_multi_ptr<sycl::access::decorated::no>().get() + (size_t)grp * 8 + part * 4;
                int32_t q0, q1, q2, q3;
                if constexpr (FAST) {
                    q0 = dp4a_s8s8((int32_t)xp[0], wv.x(), 0);
                    q1 = dp4a_s8s8((int32_t)xp[1], wv.y(), 0);
                    q2 = dp4a_s8s8((int32_t)xp[2], wv.z(), 0);
                    q3 = dp4a_s8s8((int32_t)xp[3], wv.w(), 0);
                } else {
                    q0 = dp4a_s8u8((int32_t)xp[0], wv.x() ^ 0x80808080u, 0);
                    q1 = dp4a_s8u8((int32_t)xp[1], wv.y() ^ 0x80808080u, 0);
                    q2 = dp4a_s8u8((int32_t)xp[2], wv.z() ^ 0x80808080u, 0);
                    q3 = dp4a_s8u8((int32_t)xp[3], wv.w() ^ 0x80808080u, 0);
                }
                int32_t qdpart = (q0 + q1) + (q2 + q3);
                const sub_group sgg = it.get_sub_group();
                int32_t qdhi = sycl::shift_group_left(sgg, qdpart, 16);
                float acc = 0.f;
                if (lane < 16) {
                    int32_t qd = qdpart + qdhi;
                    if constexpr (!FAST) {
                        qd -= 128 * (int32_t)xs_s[lane];
                    }
                    const float ma = FAST ? w4_h2f(S.wsc[(size_t)lane * S.n_rows + n])
                                          : w4_h2f(meta[(size_t)lane * RB + sg]);
                    acc += w4_h2f(asa_s[lane]) * ma * (float)qd;
                }
                const float tot = reduce_over_group(sgg, acc, plus<float>());
                if (lane == 0) {
                    float v = S.alpha * tot;
                    if (S.residual) {
                        v += S.residual[n];
                    }
                    if constexpr (POST_SILU) {
                        v = silu_f(v * post_silu_scale);
                    }
                    S.out[n] = v;
                }
            }
        });
    });
}

template <int RB, int W, bool POST_SILU>
static void i8_grp_quant_gemv_vsplit_ns(queue & q, const i8_grp_seg * segs, int n_segs, int total_rows,
                                        const float * x, const float * up, int K, int tiles, bool fast,
                                        float post_silu_scale) {
#define SI_I8V_NS(NSV)                                                                                                 \
    if (fast) {                                                                                                        \
        i8_grp_quant_gemv_vsplit_impl<RB, NSV, W, POST_SILU, true>(q, segs, total_rows, x, up, K, tiles,             \
                                                                   post_silu_scale);                                   \
    } else {                                                                                                           \
        i8_grp_quant_gemv_vsplit_impl<RB, NSV, W, POST_SILU, false>(q, segs, total_rows, x, up, K, tiles,            \
                                                                    post_silu_scale);                                  \
    }
    switch (n_segs) {
    case 1: SI_I8V_NS(1) return;
    case 2: SI_I8V_NS(2) return;
    case 3: SI_I8V_NS(3) return;
    default: SI_I8V_NS(4) return;
    }
#undef SI_I8V_NS
}

template <int RB, bool POST_SILU>
static void i8_grp_quant_gemv_dn16_ns(queue & q, const i8_grp_seg * segs, int n_segs, int total_rows,
                                       const float * x, const float * up, int K, int tiles, bool fast,
                                       float post_silu_scale) {
#define SI_I8D_NS(NSV)                                                                                                 \
    if (fast) {                                                                                                        \
        i8_grp_quant_gemv_dn16_impl<RB, NSV, POST_SILU, true>(q, segs, total_rows, x, up, K, tiles, post_silu_scale); \
    } else {                                                                                                           \
        i8_grp_quant_gemv_dn16_impl<RB, NSV, POST_SILU, false>(q, segs, total_rows, x, up, K, tiles,                  \
                                                               post_silu_scale);                                       \
    }
    switch (n_segs) {
    case 1: SI_I8D_NS(1) return;
    case 2: SI_I8D_NS(2) return;
    case 3: SI_I8D_NS(3) return;
    default: SI_I8D_NS(4) return;
    }
#undef SI_I8D_NS
}

// Fallback fast dispatch for shapes without a warp-split specialization: the
// same fast signed-dp4a/direct-scale/RB form as i8_grp_quant_gemv_fast_launch.
// Declared here, defined after that template.
static void i8_grp_quant_gemv_fast_dispatch(queue & q, const i8_grp_seg * segs, int n_segs, int total_rows,
                                            const float * x, const float * up, int K, float post_silu_scale);

void i8_grp_quant_gemv_launch(queue & q, const i8_grp_seg * segs, int n_segs, int total_rows, const float * x,
                              const float * up, int K, float post_silu_scale) {
    constexpr int RB = 16;
    const si::dev::profile & dp = si::dev::for_queue(q);
    const bool fastq = si::dev::profile_flag(q, "PF_Q4_I8Q_FAST", dp.decode.i8q_fast != 0);
    const bool w2_on = si::dev::profile_flag(q, "PF_Q4_I8Q_W2", dp.decode.i8q_w2 != 0) && dp.shape.i8q_w2_rb > 0;
    const bool w4_on = si::dev::profile_flag(q, "PF_Q4_I8Q_W4", dp.decode.i8q_w4 != 0) && dp.shape.i8q_w4_rb == 8;
    const bool dn_on = si::dev::profile_flag(q, "PF_Q4_I8Q_DN", dp.decode.i8q_dn != 0) && dp.shape.i8q_dn_rb > 0;
    const int dn_rb = si::dev::profile_int(q, "PF_Q4_I8Q_DN_RB", dp.shape.i8q_dn_rb);
    const auto tile_clamp = [](int t) { return t < 1 ? 1 : (t > 8 ? 8 : t); };
    const int w2_tiles = fastq ? tile_clamp(si::dev::profile_int(q, "PF_Q4_I8Q_W2_TILES", dp.shape.i8q_w2_tiles)) : 1;
    const int w4_tiles = fastq ? tile_clamp(si::dev::profile_int(q, "PF_Q4_I8Q_W4_TILES", dp.shape.i8q_w4_tiles)) : 1;
    const int dn_tiles = fastq ? tile_clamp(si::dev::profile_int(q, "PF_Q4_I8Q_DN_TILES", dp.shape.i8q_dn_tiles)) : 1;
    if (n_segs >= 1 && n_segs <= 4) {
        const int ng = K / 32;
        static const int hcdn_vs_env = [] {
            const char * e = si::env::str("PF_Q4_HCDN_VS");
            return e ? atoi(e) : -1;
        }();
        const bool hcdn_vs_on = hcdn_vs_env >= 0 ? hcdn_vs_env != 0 : (dp.decode.i8q_hcdn_vs != 0);
        const int hcdn_vs = hcdn_vs_on ? (hcdn_vs_env > 1 ? hcdn_vs_env : 1) : 0;
        if (ng == 256 && n_segs == 1 && total_rows <= 512 && up == nullptr && hcdn_vs > 0) {
            if (hcdn_vs == 2) {
                if (post_silu_scale != 0.f) {
                    i8_grp_quant_gemv_vsplit_signed_impl<4, 8, true>(q, segs[0], K, x, post_silu_scale);
                } else {
                    i8_grp_quant_gemv_vsplit_signed_impl<4, 8, false>(q, segs[0], K, x, 0.f);
                }
                return;
            }
            if (hcdn_vs == 3) {
                if (post_silu_scale != 0.f) {
                    i8_grp_quant_gemv_vsplit_signed_impl<8, 2, true>(q, segs[0], K, x, post_silu_scale);
                } else {
                    i8_grp_quant_gemv_vsplit_signed_impl<8, 2, false>(q, segs[0], K, x, 0.f);
                }
                return;
            }
            if (post_silu_scale != 0.f) {
                i8_grp_quant_gemv_vsplit_signed_impl<8, 4, true>(q, segs[0], K, x, post_silu_scale);
            } else {
                i8_grp_quant_gemv_vsplit_signed_impl<8, 4, false>(q, segs[0], K, x, 0.f);
            }
            return;
        }
        const size_t budget = (size_t)dp.slm.budget_bytes;
        const auto vsplit_slm = [&](int rb) -> size_t {
            return (size_t)K + (size_t)ng * 6 + (size_t)rb * ng * 6;
        };
        if (ng == 64 && total_rows >= dp.shape.i8q_w2_min_rows && total_rows <= dp.shape.i8q_w2_max_rows && w2_on) {
            const int w2_rb = dp.shape.i8q_w2_rb;
            const int wgl = si::dev::wg_clamped_for_queue(q, w2_rb * 2 * 32);
            auto go = [&](auto post_c) {
                constexpr bool P = decltype(post_c)::value;
                if (w2_rb >= 16 && wgl >= 1024 && vsplit_slm(16) <= budget / 2) {
                    i8_grp_quant_gemv_vsplit_ns<16, 2, P>(q, segs, n_segs, total_rows, x, up, K, w2_tiles, fastq,
                                                           post_silu_scale);
                    return true;
                }
                if (w2_rb >= 8 && wgl >= 512 && vsplit_slm(8) <= budget / 2) {
                    i8_grp_quant_gemv_vsplit_ns<8, 2, P>(q, segs, n_segs, total_rows, x, up, K, w2_tiles, fastq,
                                                           post_silu_scale);
                    return true;
                }
                return false;
            };
            bool done = post_silu_scale != 0.f ? go(std::true_type{}) : go(std::false_type{});
            if (done) {
                return;
            }
        }
        if (ng == 256 && total_rows >= dp.shape.i8q_w4_min_rows && total_rows <= dp.shape.i8q_w4_max_rows && w4_on) {
            const int wgl = si::dev::wg_clamped_for_queue(q, 1024);
            if (wgl >= 1024 && vsplit_slm(8) <= budget / 2) {
                if (post_silu_scale != 0.f) {
                    i8_grp_quant_gemv_vsplit_ns<8, 4, true>(q, segs, n_segs, total_rows, x, up, K, w4_tiles, fastq,
                                                             post_silu_scale);
                } else {
                    i8_grp_quant_gemv_vsplit_ns<8, 4, false>(q, segs, n_segs, total_rows, x, up, K, w4_tiles, fastq,
                                                              post_silu_scale);
                }
                return;
            }
        }
        if (ng == 16 && total_rows >= 1 && total_rows <= dp.shape.i8q_dn_max_rows && dn_on) {
            const int wgl16 = si::dev::wg_clamped_for_queue(q, 512);
            const int wgl = si::dev::wg_clamped_for_queue(q, 1024);
            const bool use32 = dn_rb >= 32 && wgl >= 1024;
            const int rb = use32 ? 32 : 16;
            if ((use32 || wgl16 >= 512)
                && (size_t)K + (size_t)ng * 6 + (size_t)rb * (size_t)ng * 2 <= budget / 2) {
                if (use32) {
                    if (post_silu_scale != 0.f) {
                        i8_grp_quant_gemv_dn16_ns<32, true>(q, segs, n_segs, total_rows, x, up, K, dn_tiles, fastq,
                                                             post_silu_scale);
                    } else {
                        i8_grp_quant_gemv_dn16_ns<32, false>(q, segs, n_segs, total_rows, x, up, K, dn_tiles, fastq,
                                                              post_silu_scale);
                    }
                } else if (post_silu_scale != 0.f) {
                    i8_grp_quant_gemv_dn16_ns<16, true>(q, segs, n_segs, total_rows, x, up, K, dn_tiles, fastq,
                                                         post_silu_scale);
                } else {
                    i8_grp_quant_gemv_dn16_ns<16, false>(q, segs, n_segs, total_rows, x, up, K, dn_tiles, fastq,
                                                          post_silu_scale);
                }
                return;
            }
        }
    }
    if (fastq) {
        i8_grp_quant_gemv_fast_dispatch(q, segs, n_segs, total_rows, x, up, K, post_silu_scale);
        return;
    }
    auto dispatch = [&](auto run) {
        switch (n_segs) {
        case 1: run(std::integral_constant<int, 1>{}); return;
        case 2: run(std::integral_constant<int, 2>{}); return;
        case 3: run(std::integral_constant<int, 3>{}); return;
        case 4: run(std::integral_constant<int, 4>{}); return;
        default: break;
        }
    };
    if (post_silu_scale != 0.f) {
        dispatch([&](auto ns) {
            i8_grp_quant_gemv_impl<RB, decltype(ns)::value, true>(q, segs, total_rows, x, up, K, post_silu_scale);
        });
        return;
    }
    dispatch([&](auto ns) {
        i8_grp_quant_gemv_impl<RB, decltype(ns)::value, false>(q, segs, total_rows, x, up, K);
    });
}

// Fast path of i8_grp_quant_gemv_impl (bit-identical integer qd and float
// accumulation order):
//   * dp4a_s8s8 on the signed int8 weights and activations - the 0x80 bias
//     XOR and the 128*sum(act) correction (hence the phase-1 group-sum
//     reduction and the xs plane) are mathematically redundant;
//   * the per-(g,n) f16 weight scale is read from the g-major plane directly:
//     a work-group's RB rows are consecutive n, and all warps walk the same
//     group index, so the cache lines are shared across warps instead of
//     staged into SLM (the staging pass + barrier measured ~5% of the call);
//   * RB=32 on a card that accepts 1024-thread work-groups halves the number
//     of work-groups, i.e. halves the redundant activation quantization.
template <int RB, int NS, bool POST_SILU = false>
static void i8_grp_quant_gemv_fast_impl(queue & q, const i8_grp_seg * segs, int total_rows, const float * x,
                                        const float * up, int K, float post_silu_scale = 0.f) {
    const int ng = K / 32;
    constexpr int TX = RB * 32;
    const int nwg = (total_rows + RB - 1) / RB;
    i8_grp_seg sv[NS];
#pragma unroll
    for (int i = 0; i < NS; i++) {
        sv[i] = segs[i];
    }
    q.submit([&](handler & h) {
        local_accessor<int, 1> xq_s((size_t)K / 4, h);
        local_accessor<uint16_t, 1> asa_s((size_t)ng, h);
        h.parallel_for(nd_range<1>((size_t)nwg * TX, TX), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int lid = (int)it.get_local_id(0);
            const int sg = lid / 32;
            const int lane = lid % 32;
            int8_t * xq_b = reinterpret_cast<int8_t *>(xq_s.get_multi_ptr<sycl::access::decorated::no>().get());
            const sub_group sgg = it.get_sub_group();
            for (int g = sg; g < ng; g += RB) {
                const int idx = g * 32 + lane;
                float v = x[idx];
                if (up) {
                    v = silu_f(v) * up[idx];
                }
                const float mx = reduce_over_group(sgg, sycl::fabs(v), sycl::maximum<float>());
                const float sc = mx > 0.f ? mx / 127.0f : 1.0f;
                const float inv = 1.0f / sc;
                const int qi = (int)sycl::round(v * inv);
                const int8_t qv = (int8_t)sycl::max(-127, sycl::min(127, qi));
                if (lane == 0) {
                    sycl::half hsc(sc);
                    uint16_t bits;
                    __builtin_memcpy((void *)&bits, &hsc, sizeof(bits));
                    asa_s[g] = bits;
                }
                xq_b[idx] = qv;
            }
            sycl::group_barrier(it.get_group());
            const int row = (int)it.get_group(0) * RB + sg;
            if (row >= total_rows) {
                return;
            }
            int b = 0, s = 0, nr = sv[0].n_rows;
            while (row >= b + nr && s + 1 < NS) {
                b += nr;
                s++;
                nr = sv[s].n_rows;
            }
            const i8_grp_seg & S = sv[s];
            const int n = row - b;
            const int8_t * wrow = S.w8 + (size_t)n * K;
            float acc = 0.f;
            const int wss = S.wsc_stride > 0 ? S.wsc_stride : S.n_rows;
            for (int g = lane; g < ng; g += 32) {
                const uint4 w0 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32);
                const uint4 w1 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32 + 16);
                const int * xp = xq_s.get_multi_ptr<sycl::access::decorated::no>().get() + (size_t)g * 8;
                int32_t qd = 0;
                qd = dp4a_s8s8(xp[0], w0.x(), qd);
                qd = dp4a_s8s8(xp[1], w0.y(), qd);
                qd = dp4a_s8s8(xp[2], w0.z(), qd);
                qd = dp4a_s8s8(xp[3], w0.w(), qd);
                qd = dp4a_s8s8(xp[4], w1.x(), qd);
                qd = dp4a_s8s8(xp[5], w1.y(), qd);
                qd = dp4a_s8s8(xp[6], w1.z(), qd);
                qd = dp4a_s8s8(xp[7], w1.w(), qd);
                const float ma = w4_h2f(S.wsc[(size_t)g * (size_t)wss + n]);
                acc += w4_h2f(asa_s[g]) * ma * (float)qd;
            }
            const float tot = reduce_over_group(sgg, acc, plus<float>());
            if (lane == 0) {
                float v = S.alpha * tot;
                if (S.residual) {
                    v += S.residual[n];
                }
                if constexpr (POST_SILU) {
                    v = silu_f(v * post_silu_scale);
                }
                S.out[n] = v;
            }
        });
    });
}

// Persistent-grid form of the fast grouped-int8 GEMV: launch at most `slots`
// work-groups and let each warp walk row tiles with stride `slots`.  The
// activation quantization then runs once per resident work-group instead of
// once per row tile, and the row grid no longer quantizes in waves (observed
// qkv 64-bit group: 76.7 -> 73.7 us, attention qkv 68.1 -> 64.0 us on the
// A770, both bit-identical per row).  Used only when the natural tile count
// exceeds the resident work-group slots and the row count is one dense
// projection's (<=16384); small or LM-head shapes keep the original grid.
template <int RB, int NS, bool POST_SILU = false, bool HAS_UP = false>
static void i8_grp_quant_gemv_fast_persist_impl(queue & q, const i8_grp_seg * segs, int total_rows, const float * x,
                                                const float * up, int K, int slots, float post_silu_scale = 0.f) {
    const int ng = K / 32;
    constexpr int TX = RB * 32;
    const int full_wgs = (total_rows + RB - 1) / RB;
    const int nwg = (slots > 0 && slots < full_wgs) ? slots : full_wgs;
    i8_grp_seg sv[NS];
#pragma unroll
    for (int i = 0; i < NS; i++) {
        sv[i] = segs[i];
    }
    q.submit([&](handler & h) {
        local_accessor<int, 1> xq_s((size_t)K / 4, h);
        local_accessor<uint16_t, 1> asa_s((size_t)ng, h);
        h.parallel_for(nd_range<1>((size_t)nwg * TX, TX), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int lid = (int)it.get_local_id(0);
            const int sg = lid / 32;
            const int lane = lid % 32;
            int8_t * xq_b = reinterpret_cast<int8_t *>(xq_s.get_multi_ptr<sycl::access::decorated::no>().get());
            const sub_group sgg = it.get_sub_group();
            for (int g = sg; g < ng; g += RB) {
                const int idx = g * 32 + lane;
                float v = x[idx];
                if constexpr (HAS_UP) {
                    if (up) {
                        v = silu_f(v) * up[idx];
                    }
                }
                const float mx = reduce_over_group(sgg, sycl::fabs(v), sycl::maximum<float>());
                const float sc = mx > 0.f ? mx / 127.0f : 1.0f;
                const float inv = 1.0f / sc;
                const int qi = (int)sycl::round(v * inv);
                const int8_t qv = (int8_t)sycl::max(-127, sycl::min(127, qi));
                if (lane == 0) {
                    sycl::half hsc(sc);
                    uint16_t bits;
                    __builtin_memcpy((void *)&bits, &hsc, sizeof(bits));
                    asa_s[g] = bits;
                }
                xq_b[idx] = qv;
            }
            sycl::group_barrier(it.get_group());
            const int grp = (int)it.get_group(0);
            for (int tile = grp; tile < full_wgs; tile += nwg) {
                const int row = tile * RB + sg;
                if (row >= total_rows) {
                    continue;
                }
                int b = 0, s = 0, nr = sv[0].n_rows;
                while (row >= b + nr && s + 1 < NS) {
                    b += nr;
                    s++;
                    nr = sv[s].n_rows;
                }
                const i8_grp_seg & S = sv[s];
                const int n = row - b;
                const int8_t * wrow = S.w8 + (size_t)n * K;
                float acc = 0.f;
                for (int g = lane; g < ng; g += 32) {
                    const uint4 w0 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32);
                    const uint4 w1 = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 32 + 16);
                    const int * xp = xq_s.get_multi_ptr<sycl::access::decorated::no>().get() + (size_t)g * 8;
                    int32_t qd = 0;
                    qd = dp4a_s8s8(xp[0], w0.x(), qd);
                    qd = dp4a_s8s8(xp[1], w0.y(), qd);
                    qd = dp4a_s8s8(xp[2], w0.z(), qd);
                    qd = dp4a_s8s8(xp[3], w0.w(), qd);
                    qd = dp4a_s8s8(xp[4], w1.x(), qd);
                    qd = dp4a_s8s8(xp[5], w1.y(), qd);
                    qd = dp4a_s8s8(xp[6], w1.z(), qd);
                    qd = dp4a_s8s8(xp[7], w1.w(), qd);
                    const float ma = w4_h2f(S.wsc[(size_t)g * S.n_rows + n]);
                    acc += w4_h2f(asa_s[g]) * ma * (float)qd;
                }
                const float tot = reduce_over_group(sgg, acc, plus<float>());
                if (lane == 0) {
                    float v = S.alpha * tot;
                    if (S.residual) {
                        v += S.residual[n];
                    }
                    if constexpr (POST_SILU) {
                        v = silu_f(v * post_silu_scale);
                    }
                    S.out[n] = v;
                }
            }
        });
    });
}

template <int RB, bool POST_SILU>
static void i8_grp_quant_gemv_fast_run(queue & q, const i8_grp_seg * segs, int n_segs, int total_rows, const float * x,
                                       const float * up, int K, float post_silu_scale) {
    const si::dev::profile & dp = si::dev::for_queue(q);
    const bool persist_on = si::dev::profile_flag(q, "PF_Q4_GEMV_PERSIST", dp.decode.gemv_persist != 0);
    // Round-11: one 1024-thread WG fills a 16-vector-engine Xe core, so the
    // persistent grid is one resident wave: 32 WGs on the A770 (attention qkv
    // 65.4 -> 57.9 us/layer).  Only 4096..16384-row shapes take it: the
    // 2048-row wo/shared-down GEMVs (64 WGs) and 1024-row shared gate/up do
    // not fill a 32-WG wave (end-to-end -0.1 ms when they were included).
    // profile_int keeps PF_Q4_GEMV_SLOTS for the A/B.
    const int slots_prof = dp.decode.gemv_persist_wgs > 0
                               ? (RB == 32 ? dp.decode.gemv_persist_wgs : dp.decode.gemv_persist_wgs * 2)
                               : ((RB == 32) ? (dp.hw.compute_units / 4) : (dp.hw.compute_units / 2));
    const int slots_raw = si::dev::profile_int(q, "PF_Q4_GEMV_SLOTS", slots_prof);
    const int slots = slots_raw > 0 ? slots_raw : 0;
    const int full_wgs = (total_rows + RB - 1) / RB;
    const bool persist = persist_on && slots > 0 && full_wgs > slots && total_rows >= 4096 && total_rows <= 16384;
    auto dispatch = [&](auto run) {
        switch (n_segs) {
        case 1: run(std::integral_constant<int, 1>{}); return;
        case 2: run(std::integral_constant<int, 2>{}); return;
        case 3: run(std::integral_constant<int, 3>{}); return;
        case 4: run(std::integral_constant<int, 4>{}); return;
        default: break;
        }
    };
    if (persist) {
        if (up) {
            if (post_silu_scale != 0.f) {
                dispatch([&](auto ns) {
                    i8_grp_quant_gemv_fast_persist_impl<RB, decltype(ns)::value, true, true>(q, segs, total_rows, x, up,
                                                                                             K, slots, post_silu_scale);
                });
            } else {
                dispatch([&](auto ns) {
                    i8_grp_quant_gemv_fast_persist_impl<RB, decltype(ns)::value, false, true>(q, segs, total_rows, x,
                                                                                              up, K, slots);
                });
            }
        } else if (post_silu_scale != 0.f) {
            dispatch([&](auto ns) {
                i8_grp_quant_gemv_fast_persist_impl<RB, decltype(ns)::value, true, false>(q, segs, total_rows, x, up,
                                                                                          K, slots, post_silu_scale);
            });
        } else {
            dispatch([&](auto ns) {
                i8_grp_quant_gemv_fast_persist_impl<RB, decltype(ns)::value, false, false>(q, segs, total_rows, x, up,
                                                                                           K, slots);
            });
        }
        return;
    }
    if (post_silu_scale != 0.f) {
        dispatch([&](auto ns) {
            i8_grp_quant_gemv_fast_impl<RB, decltype(ns)::value, true>(q, segs, total_rows, x, up, K, post_silu_scale);
        });
    } else {
        dispatch([&](auto ns) {
            i8_grp_quant_gemv_fast_impl<RB, decltype(ns)::value, false>(q, segs, total_rows, x, up, K);
        });
    }
}


void i8_grp_quant_gemv_fast_launch(queue & q, const i8_grp_seg * segs, int n_segs, int total_rows, const float * x,
                                   const float * up, int K, float post_silu_scale) {
    if (K <= 0 || (K % 32) != 0) {
        return;
    }
    const int ng = K / 32;
    if ((size_t)K + (size_t)ng * 2 > (size_t)si::dev::for_queue(q).slm.budget_bytes / 2) {
        i8_grp_quant_gemv_launch(q, segs, n_segs, total_rows, x, up, K, post_silu_scale);
        return;
    }
    const int rb_pref = si::dev::for_queue(q).shape.i8q_fast_rb;
    const int rb = (rb_pref == 32 && si::dev::wg_clamped_for_queue(q, 1024) >= 1024) ? 32 : 16;
    if (rb == 32) {
        i8_grp_quant_gemv_fast_run<32, false>(q, segs, n_segs, total_rows, x, up, K, post_silu_scale);
    } else {
        i8_grp_quant_gemv_fast_run<16, false>(q, segs, n_segs, total_rows, x, up, K, post_silu_scale);
    }
}

static void i8_grp_quant_gemv_fast_dispatch(queue & q, const i8_grp_seg * segs, int n_segs, int total_rows,
                                            const float * x, const float * up, int K, float post_silu_scale) {
    const int ng = K / 32;
    if ((size_t)K + (size_t)ng * 2 > (size_t)si::dev::for_queue(q).slm.budget_bytes / 2) {
        return;
    }
    const int rb_pref = si::dev::for_queue(q).shape.i8q_fast_rb;
    const int rb = (rb_pref == 32 && si::dev::wg_clamped_for_queue(q, 1024) >= 1024) ? 32 : 16;
    if (rb == 32) {
        i8_grp_quant_gemv_fast_run<32, false>(q, segs, n_segs, total_rows, x, up, K, post_silu_scale);
    } else {
        i8_grp_quant_gemv_fast_run<16, false>(q, segs, n_segs, total_rows, x, up, K, post_silu_scale);
    }
}

// M == 1 decode, native u4: one launch for the call's activation quantizer and
// all of its plain-u4 segments.  This is the u4 counterpart of
// i8_grp_quant_gemv_launch and reproduces, step for step,
//   act_quant_grp_launch(do_split=true)  +  w4_gemv_launch per segment
// so the output is bit-identical: phase 1 is the quantizer (same 32-value
// group, same sub-group max, same f16 scale bits, same group sum, same even/odd
// k split), phase 2 stages this tile's weight step/offset planes exactly as
// w4_gemv_impl does, and phase 3 is w4_gemv_impl's row arithmetic unchanged.
//
// Fusing is only worth it if the requantization is amortized: every work-group
// must read the whole activation to have it in SLM, so a single row tile per
// work-group re-reads it once per RB output rows and that redundancy measured
// +2 ms/token on the 35B (the launch savings are ~1.5 ms).  Each work-group
// therefore walks `tiles` row tiles after one quantize, and the launcher sizes
// `tiles` so the grid still fills the machine.  Callers keep a wide single
// segment - the LM head - on the separate quantizer either way.
template <int RB, int NS>
static void w4_grp_quant_gemv_impl(queue & q, const w4_grp_seg * segs, int total_rows, const float * x,
                                   const float * up, int K, int tiles) {
    const int ng = K / 32;
    const int gs = si::w4_group_shift();
    constexpr int TX = RB * 32;
    const int per_wg = RB * tiles;
    const int nwg = (total_rows + per_wg - 1) / per_wg;
    w4_grp_seg sv[NS];
#pragma unroll
    for (int i = 0; i < NS; i++) {
        sv[i] = segs[i];
    }
    q.submit([&](handler & h) {
        local_accessor<int8_t, 1> axe_s((size_t)K / 2, h);
        local_accessor<int8_t, 1> axo_s((size_t)K / 2, h);
        local_accessor<uint16_t, 1> asa_s((size_t)ng, h);
        local_accessor<float, 1> xs_s((size_t)ng, h);
        local_accessor<uint16_t, 1> meta((size_t)2 * RB * ng, h);
        h.parallel_for(nd_range<1>((size_t)nwg * TX, TX), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int lid = (int)it.get_local_id(0);
            const int sg = lid / 32;
            const int lane = lid % 32;
            // ---- phase 1: the call's activation, bit-identical to
            // act_quant_grp_launch (M == 1, so the row offset is 0) ----
            for (int g = sg; g < ng; g += RB) {
                const int idx = g * 32 + lane;
                float v = x[idx];
                if (up) {
                    v = silu_f(v) * up[idx];
                }
                const float mx = reduce_over_group(it.get_sub_group(), sycl::fabs(v), sycl::maximum<float>());
                const float sc = mx > 0.f ? mx / 127.0f : 1.0f;
                const float inv = 1.0f / sc;
                const int qi = (int)sycl::round(v * inv);
                const int8_t qv = (int8_t)sycl::max(-127, sycl::min(127, qi));
                const int gsum = reduce_over_group(it.get_sub_group(), (int)qv, sycl::plus<int>());
                if (lane == 0) {
                    sycl::half hsc(sc);
                    uint16_t bits;
                    __builtin_memcpy((void *)&bits, &hsc, sizeof(bits));
                    asa_s[g] = bits;
                    xs_s[g] = (float)gsum;
                }
                const int half = g * (32 / 2) + (lane >> 1);
                if ((lane & 1) == 0) {
                    axe_s[half] = qv;
                } else {
                    axo_s[half] = qv;
                }
            }
            sycl::group_barrier(it.get_group());
            for (int t = 0; t < tiles; t++) {
                const int rbase = (int)it.get_group(0) * per_wg + t * RB;
                // ---- phase 2: this tile's weight step/offset, from each row's
                // own segment (same g-major / row-inner staging as w4_gemv_impl) ----
                for (int i = lid; i < RB * ng; i += TX) {
                    const int g = i / RB;
                    const int r = i % RB;
                    const int row = rbase + r;
                    uint16_t st = 0, of = 0;
                    if (row < total_rows) {
                        int b = 0, s = 0, nr = sv[0].n_rows;
                        while (row >= b + nr && s + 1 < NS) {
                            b += nr;
                            s++;
                            nr = sv[s].n_rows;
                        }
                        const int n = row - b;
                        const size_t src = (size_t)(g >> gs) * (size_t)sv[s].n_rows + (size_t)n;
                        st = sv[s].scale[src];
                        of = sv[s].off[src];
                    }
                    meta[i] = st;
                    meta[(size_t)RB * ng + i] = of;
                }
                sycl::group_barrier(it.get_group());
                // ---- phase 3: one row per sub-group, w4_gemv_impl's loop ----
                const int row = rbase + sg;
                if (row < total_rows) {
                    int b = 0, s = 0, nr = sv[0].n_rows;
                    while (row >= b + nr && s + 1 < NS) {
                        b += nr;
                        s++;
                        nr = sv[s].n_rows;
                    }
                    const w4_grp_seg & S = sv[s];
                    const int n = row - b;
                    const uint8_t * wrow = S.vals + (size_t)n * (size_t)(K / 2);
                    const int8_t * xrow_e = axe_s.get_multi_ptr<sycl::access::decorated::no>().get();
                    const int8_t * xrow_o = axo_s.get_multi_ptr<sycl::access::decorated::no>().get();
                    float acc = 0.f;
                    for (int g = lane; g < ng; g += 32) {
                        const uint4 wv = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 16);
                        const uint32_t l0 = wv.x() & 0x0F0F0F0Fu, l1 = wv.y() & 0x0F0F0F0Fu;
                        const uint32_t l2 = wv.z() & 0x0F0F0F0Fu, l3 = wv.w() & 0x0F0F0F0Fu;
                        const uint32_t h0 = (wv.x() >> 4) & 0x0F0F0F0Fu, h1 = (wv.y() >> 4) & 0x0F0F0F0Fu;
                        const uint32_t h2 = (wv.z() >> 4) & 0x0F0F0F0Fu, h3 = (wv.w() >> 4) & 0x0F0F0F0Fu;
                        const uint32_t * xe = reinterpret_cast<const uint32_t *>(xrow_e + (size_t)g * 16);
                        const uint32_t * xo = reinterpret_cast<const uint32_t *>(xrow_o + (size_t)g * 16);
                        int32_t qd = 0;
                        qd = dp4a_s8u8(xe[0], l0, qd);
                        qd = dp4a_s8u8(xe[1], l1, qd);
                        qd = dp4a_s8u8(xe[2], l2, qd);
                        qd = dp4a_s8u8(xe[3], l3, qd);
                        qd = dp4a_s8u8(xo[0], h0, qd);
                        qd = dp4a_s8u8(xo[1], h1, qd);
                        qd = dp4a_s8u8(xo[2], h2, qd);
                        qd = dp4a_s8u8(xo[3], h3, qd);
                        const float sa = w4_h2f(asa_s[g]);
                        const size_t mo = (size_t)g * RB + sg;
                        acc += sa * (w4_h2f(meta[mo]) * (float)qd + w4_h2f(meta[(size_t)RB * ng + mo]) * xs_s[g]);
                    }
                    const sub_group sgg = it.get_sub_group();
                    const float tot = reduce_over_group(sgg, acc, plus<float>());
                    if (lane == 0) {
                        float v = S.alpha * tot;
                        if (S.residual) {
                            v += S.residual[n];
                        }
                        S.out[n] = v;
                    }
                }
                sycl::group_barrier(it.get_group());
            }
        });
    });
}

bool w4_grp_quant_gemv_launch(queue & q, const w4_grp_seg * segs, int n_segs, int total_rows, const float * x,
                              const float * up, int K) {
    const int ng = K / 32;
    const auto fits = [&](int rb) {
        // two split planes (K bytes in total) + asa/xs, on top of w4_gemv's
        // 2*RB*ng f16 staging
        const size_t bytes = (size_t)2 * (size_t)rb * (size_t)ng * sizeof(uint16_t) + (size_t)K +
                             (size_t)ng * (sizeof(uint16_t) + sizeof(float));
        return bytes <= (size_t)si::dev::for_queue(q).slm.budget_bytes;
    };
    const int want = w4_rb_for(q);
    int rb = 0;
    if (want == 8 && fits(8)) {
        rb = 8;
    } else if (want == 32 && fits(32)) {
        rb = 32;
    } else if (fits(16)) {
        rb = 16;
    } else if (fits(8)) {
        rb = 8;
    } else {
        return false;
    }
    if (n_segs < 1 || n_segs > 4) {
        return false;
    }
    // Reuse the quantized activation across row tiles until the grid would
    // stop filling the machine (about 32 work-groups of TX threads), capped at
    // 8 so a very wide call still spreads over the EUs.
    // Fill the machine: one work-group is TX = RB*32 threads (16 warps at the
    // default RB), and an EU holds ~8 warps.  Measured best at 32 on the 64-EU
    // part, which is exactly 64/2; a bigger card gets proportionally fewer row
    // tiles per work-group rather than a fixed count that under-fills it.
    const int cu = si::dev::for_queue(q).hw.compute_units;
    const int auto_wg = std::max(8, cu / 2);
    const int target_wg = si::env::i32("PF_W4_QFUSE_WG", auto_wg);
    int tiles = total_rows / (rb * (target_wg > 0 ? target_wg : auto_wg));
    if (tiles < 1) {
        tiles = 1;
    }
    if (tiles > 8) {
        tiles = 8;
    }
    static const int fixed_tiles = si::env::i32("PF_W4_QFUSE_TILES", 0);
    if (fixed_tiles > 0) {
        tiles = fixed_tiles;
    }
#define SI_W4Q_CASE(RBV)                                                                                              \
    switch (n_segs) {                                                                                                 \
    case 1: w4_grp_quant_gemv_impl<RBV, 1>(q, segs, total_rows, x, up, K, tiles); return true;                        \
    case 2: w4_grp_quant_gemv_impl<RBV, 2>(q, segs, total_rows, x, up, K, tiles); return true;                        \
    case 3: w4_grp_quant_gemv_impl<RBV, 3>(q, segs, total_rows, x, up, K, tiles); return true;                        \
    default: w4_grp_quant_gemv_impl<RBV, 4>(q, segs, total_rows, x, up, K, tiles); return true;                       \
    }
    if (rb == 8) {
        SI_W4Q_CASE(8)
    } else if (rb == 32) {
        SI_W4Q_CASE(32)
    }
    SI_W4Q_CASE(16)
#undef SI_W4Q_CASE
}

void i8_grp_gemv_launch(queue & q, const int8_t * w8, const uint16_t * wsc, const int8_t * xq,
                        const uint16_t * asa, const float * xs, float * out, const float * residual, float alpha,
                        int K, int N) {
    const int ng = K / 32;
    // Split-K: relevant only when a row has more groups than one warp has lanes
    // (K > 1024), because below that a split leaves lanes idle instead of
    // adding warps.  The row thresholds are the card profile's (the same ones
    // the dp4a decode GEMV uses): `gemv_rows` rows fill the machine, `max`
    // caps the split.  PF_I8_SPLITK: 0/unset = off, 1 = auto, >=2 = force SK.
    // Off by default: measured neutral-to-worse on the A770 (a K=4864 row
    // already has five independent group iterations per lane to hide latency).
    const si::dev::profile & dp = si::dev::for_queue(q);
    const int max_sk = std::min(dp.split.max, ng / 32);
    int sk = 1;
    if (max_sk >= 2) {
        const char * e = si::env::str("PF_I8_SPLITK");
        const int ev = e ? atoi(e) : 0; // off unless asked: measured neutral
        if (ev != 0) {
            if (N <= dp.split.gemv_rows * 2) {
                sk = (dp.split.gemv_rows + N - 1) / N;
                if (sk > max_sk) {
                    sk = max_sk;
                }
            }
            if (ev >= 2) {
                sk = std::min(max_sk, ev);
            }
        }
    }
    if (sk >= 2) {
        i8_grp_gemv_sk_launch(q, w8, wsc, xq, asa, xs, out, residual, alpha, K, N, sk);
        return;
    }
    const int rb = w4_rb_for(q);
    const auto fits = [&](int n) { return (size_t)n * (size_t)ng * sizeof(uint16_t) <= (size_t)si::dev::for_queue(q).slm.budget_bytes; };
    if (rb == 8 && fits(8)) {
        i8_grp_gemv_impl<8>(q, w8, wsc, xq, asa, xs, out, residual, alpha, K, N);
    } else if (rb == 32 && fits(32)) {
        i8_grp_gemv_impl<32>(q, w8, wsc, xq, asa, xs, out, residual, alpha, K, N);
    } else if (fits(16)) {
        i8_grp_gemv_impl<16>(q, w8, wsc, xq, asa, xs, out, residual, alpha, K, N);
    } else {
        i8_grp_gemv_impl<8>(q, w8, wsc, xq, asa, xs, out, residual, alpha, K, N);
    }
}


// ---- native-width 5-bit (Q5_K) ---------------------------------------------
// The weights are the u4 nibble plane (so the even/odd activation split above is
// reused unchanged) plus a 1-bit fifth-bit plane, recombined as lo4 | (bit << 4)
// - an OR, exact since lo4 < 16.  That is the whole extra cost over the u4
// kernel: 8 SLM LUT loads + 16 ALU per 32 values, against reading 0.75 B/weight
// instead of the int8 conversion's 1.125 and keeping the native values exactly.
// Measured at the card's ~405 GB/s read ceiling (the int8 GEMV reaches 92% of
// it), so the unpack is entirely hidden - see dev/bench_native56.cpp.
//
// The `hi` plane is 4 bytes per 32-group, laid out in the *split-plane* element
// order so that one nibble of an expanded mask covers exactly the four elements
// of one dp4a operand: bits 0-15 are the even elements (2i -> bit i), bits 16-31
// the odd ones (2i+1 -> bit i).  The 16-entry SLM table maps such a nibble to
// four bytes of 0/1 in one load.
static constexpr int kK5RB = 16;

template <int RB>
static void k5_gemv_impl(queue & q, const uint8_t * vals, const uint8_t * hi, const uint16_t * scale,
                         const uint16_t * off, const int8_t * axe, const int8_t * axo, const uint16_t * asa,
                         const float * xs, float * out, const float * residual, float alpha, int K, int N) {
    const int ng = K / 32;
    constexpr int TX = RB * 32;
    const int nwg = (N + RB - 1) / RB;
    q.submit([&](handler & h) {
        local_accessor<uint16_t, 1> meta((size_t)2 * RB * ng, h);
        local_accessor<uint32_t, 1> lt(16, h);
        h.parallel_for(nd_range<1>((size_t)nwg * TX, TX), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int lid = (int)it.get_local_id(0);
            const int sg = lid / 32;
            const int lane = lid % 32;
            const int n0 = (int)it.get_group(0) * RB;
            if (lid < 16) {
                lt[lid] = (uint32_t)((lid >> 0) & 1) | ((uint32_t)((lid >> 1) & 1) << 8)
                          | ((uint32_t)((lid >> 2) & 1) << 16) | ((uint32_t)((lid >> 3) & 1) << 24);
            }
            // g-major / row-inner scale staging (see the file header)
            for (int i = lid; i < RB * ng; i += TX) {
                const int g = i / RB;
                const int r = i % RB;
                const int n = n0 + r;
                const bool ok = n < N;
                const size_t src = (size_t)g * N + n;
                meta[i] = ok ? scale[src] : (uint16_t)0;
                meta[(size_t)RB * ng + i] = ok ? off[src] : (uint16_t)0;
            }
            sycl::group_barrier(it.get_group());
            const int n = n0 + sg;
            if (n >= N) {
                return;
            }
            const uint8_t * lrow = vals + (size_t)n * (size_t)(K / 2);
            const uint8_t * hrow = hi + (size_t)n * (size_t)(K / 8);
            float acc = 0.f;
            for (int g = lane; g < ng; g += 32) {
                const uint4 wv = *reinterpret_cast<const uint4 *>(lrow + (size_t)g * 16);
                uint32_t l0 = wv.x() & 0x0F0F0F0Fu, l1 = wv.y() & 0x0F0F0F0Fu;
                uint32_t l2 = wv.z() & 0x0F0F0F0Fu, l3 = wv.w() & 0x0F0F0F0Fu;
                uint32_t h0 = (wv.x() >> 4) & 0x0F0F0F0Fu, h1 = (wv.y() >> 4) & 0x0F0F0F0Fu;
                uint32_t h2 = (wv.z() >> 4) & 0x0F0F0F0Fu, h3 = (wv.w() >> 4) & 0x0F0F0F0Fu;
                const uint32_t hb = *reinterpret_cast<const uint32_t *>(hrow + (size_t)g * 4);
                l0 |= lt[(hb >> 0) & 0xFu] << 4;
                l1 |= lt[(hb >> 4) & 0xFu] << 4;
                l2 |= lt[(hb >> 8) & 0xFu] << 4;
                l3 |= lt[(hb >> 12) & 0xFu] << 4;
                h0 |= lt[(hb >> 16) & 0xFu] << 4;
                h1 |= lt[(hb >> 20) & 0xFu] << 4;
                h2 |= lt[(hb >> 24) & 0xFu] << 4;
                h3 |= lt[(hb >> 28) & 0xFu] << 4;
                const uint32_t * xe = reinterpret_cast<const uint32_t *>(axe + (size_t)g * 16);
                const uint32_t * xo = reinterpret_cast<const uint32_t *>(axo + (size_t)g * 16);
                // four independent accumulator chains: the serial one costs ~3%
                int32_t q0 = dp4a_s8u8(xe[0], l0, 0);
                q0 = dp4a_s8u8(xe[1], l1, q0);
                int32_t q1 = dp4a_s8u8(xe[2], l2, 0);
                q1 = dp4a_s8u8(xe[3], l3, q1);
                int32_t q2 = dp4a_s8u8(xo[0], h0, 0);
                q2 = dp4a_s8u8(xo[1], h1, q2);
                int32_t q3 = dp4a_s8u8(xo[2], h2, 0);
                q3 = dp4a_s8u8(xo[3], h3, q3);
                const int32_t qd = (q0 + q1) + (q2 + q3);
                const float sa = w4_h2f(asa[g]);
                const size_t mo = (size_t)g * RB + sg;
                acc += sa * (w4_h2f(meta[mo]) * (float)qd + w4_h2f(meta[(size_t)RB * ng + mo]) * xs[g]);
            }
            const sub_group sgg = it.get_sub_group();
            const float tot = reduce_over_group(sgg, acc, plus<float>());
            if (lane == 0) {
                float v = alpha * tot;
                if (residual) {
                    v += residual[n];
                }
                out[n] = v;
            }
        });
    });
}

void k5_gemv_launch(queue & q, const uint8_t * vals, const uint8_t * hi, const uint16_t * scale, const uint16_t * off,
                    const int8_t * axe, const int8_t * axo, const uint16_t * asa, const float * xs, float * out,
                    const float * residual, float alpha, int K, int N) {
    const int ng = K / 32;
    const auto fits = [&](int rb) { return (size_t)2 * (size_t)rb * (size_t)ng * sizeof(uint16_t) + 64 <= (size_t)si::dev::for_queue(q).slm.budget_bytes; };
    if (fits(kK5RB)) {
        k5_gemv_impl<kK5RB>(q, vals, hi, scale, off, axe, axo, asa, xs, out, residual, alpha, K, N);
    } else {
        k5_gemv_impl<8>(q, vals, hi, scale, off, axe, axo, asa, xs, out, residual, alpha, K, N);
    }
}

// Expand the (nibble, fifth-bit) planes into plain int8 q5 values in [0,31] for
// the prefill matmul:  out[n*K + k] = lo4 | (bit << 4).  Element order matters
// here (oneDNN's s8 weights are [N][K] row-major), while both source planes are
// stored in the split order, so the two halves are re-interleaved with a byte
// spread.  `bit_lut` is the 16-entry table the decode kernel builds in SLM
// (4 bits -> 4 bytes of 0/1), shared here through device memory.
void k5_expand_launch(queue & q, const uint8_t * vals, const uint8_t * hi, const uint32_t * bit_lut, int8_t * out, int K,
                      int N) {
    const int ng = K / 32;
    if (ng <= 0 || N <= 0) {
        return;
    }
    q.parallel_for(range<1>((size_t)N * ng), [=](id<1> i) {
        const int n = (int)(i / (size_t)ng);
        const int g = (int)(i % (size_t)ng);
        const uint8_t * vrow = vals + (size_t)n * (K / 2) + (size_t)g * 16;
        const uint32_t hb = *reinterpret_cast<const uint32_t *>(hi + (size_t)n * (K / 8) + (size_t)g * 4);
        uint32_t w[8];
        // Per 4 input bytes: the even and odd halves are rebuilt as 4-byte words,
        // then interleaved into element order.  A 64-bit byte-spread here costs
        // ~40 instructions per 8 values and capped this kernel at 200 GB/s (49%
        // of the read ceiling, instruction-bound); the 32-bit form below is ~12.
#pragma unroll
        for (int q4 = 0; q4 < 4; q4++) {
            const uint32_t v = *reinterpret_cast<const uint32_t *>(vrow + 4 * q4);
            const uint32_t ev = (v & 0x0F0F0F0Fu) | (bit_lut[(hb >> (4 * q4)) & 0xFu] << 4);
            const uint32_t od = ((v >> 4) & 0x0F0F0F0Fu) | (bit_lut[(hb >> (16 + 4 * q4)) & 0xFu] << 4);
            const uint32_t p = (ev & 0x00FF00FFu) | ((od & 0x00FF00FFu) << 8);
            const uint32_t t = ((ev >> 8) & 0x00FF00FFu) | (((od >> 8) & 0x00FF00FFu) << 8);
            w[2 * q4] = (p & 0xFFFFu) | (t << 16);
            w[2 * q4 + 1] = (p >> 16) | (t & 0xFFFF0000u);
        }
        uint32_t * dw = reinterpret_cast<uint32_t *>(out + (size_t)n * K + (size_t)g * 32);
        *reinterpret_cast<uint4 *>(dw) = uint4(w[0], w[1], w[2], w[3]);
        *reinterpret_cast<uint4 *>(dw + 4) = uint4(w[4], w[5], w[6], w[7]);
    });
}

// ---- native-width 3-bit (Q3_K) ---------------------------------------------
// q3t::vals stores four consecutive 2-bit values per byte (bits 0,2,4,6), so a
// 32-group is eight bytes.  One uint32 of those bytes gives two dp4a operands
// for the even elements and two for the odd ones:
//   even = v[0]&3, v[0]>>4&3, v[1]&3, v[1]>>4&3  (as four byte lanes)
//   odd  = v[0]>>2&3, v[0]>>6&3, v[1]>>2&3, v[1]>>6&3
// The high bit comes from q3t::hi in k5t's split-plane order: a 16-entry bit
// spread table turns one nibble (four high bits of one dp4a operand) into four
// 0/1 bytes, shifted <<2 because the low plane is 2 bits wide.  The resulting
// byte is q_u in [0,7]; the -4 of dl*(q_u-4) is applied once per group through
// the f16 `off` plane, so the integer dot needs no sign handling.
static inline uint32_t q3_even_word(uint32_t v) {
    return (v & 0x3u) | (((v >> 4) & 0x3u) << 8) | (((v >> 8) & 0x3u) << 16) | (((v >> 12) & 0x3u) << 24);
}
static inline uint32_t q3_odd_word(uint32_t v) {
    return ((v >> 2) & 0x3u) | (((v >> 6) & 0x3u) << 8) | (((v >> 10) & 0x3u) << 16) | (((v >> 14) & 0x3u) << 24);
}

template <int RB>
static void q3_gemv_impl(queue & q, const uint8_t * vals, const uint8_t * hi, const uint16_t * scale,
                         const uint16_t * off, const int8_t * axe, const int8_t * axo, const uint16_t * asa,
                         const float * xs, float * out, const float * residual, float alpha, int K, int N) {
    const int ng = K / 16;  // Q3_K has one scale per 16 elements
    const int nt = K / 32;  // 32-element tiles of the even/odd activation planes
    constexpr int TX = RB * 32;
    const int nwg = (N + RB - 1) / RB;
    q.submit([&](handler & h) {
        local_accessor<uint16_t, 1> meta((size_t)2 * RB * ng, h);
        local_accessor<uint32_t, 1> lt(16, h);
        h.parallel_for(nd_range<1>((size_t)nwg * TX, TX), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int lid = (int)it.get_local_id(0);
            const int sg = lid / 32;
            const int lane = lid % 32;
            const int n0 = (int)it.get_group(0) * RB;
            if (lid < 16) {
                lt[lid] = (uint32_t)((lid >> 0) & 1) | ((uint32_t)((lid >> 1) & 1) << 8)
                          | ((uint32_t)((lid >> 2) & 1) << 16) | ((uint32_t)((lid >> 3) & 1) << 24);
            }
            for (int i = lid; i < RB * ng; i += TX) {
                const int g = i / RB;
                const int r = i % RB;
                const int n = n0 + r;
                const bool ok = n < N;
                const size_t src = (size_t)g * N + n;
                meta[i] = ok ? scale[src] : (uint16_t)0;
                meta[(size_t)RB * ng + i] = ok ? off[src] : (uint16_t)0;
            }
            sycl::group_barrier(it.get_group());
            const int n = n0 + sg;
            if (n >= N) {
                return;
            }
            const uint8_t * vrow = vals + (size_t)n * (size_t)(K / 4);
            const uint8_t * hrow = hi + (size_t)n * (size_t)(K / 8);
            float acc = 0.f;
            for (int g = lane; g < nt; g += 32) {
                const uint32_t v0 = *reinterpret_cast<const uint32_t *>(vrow + (size_t)g * 8);
                const uint32_t v1 = *reinterpret_cast<const uint32_t *>(vrow + (size_t)g * 8 + 4);
                const uint32_t hb = *reinterpret_cast<const uint32_t *>(hrow + (size_t)g * 4);
                uint32_t e0 = q3_even_word(v0), e1 = q3_even_word(v0 >> 16);
                uint32_t e2 = q3_even_word(v1), e3 = q3_even_word(v1 >> 16);
                uint32_t o0 = q3_odd_word(v0), o1 = q3_odd_word(v0 >> 16);
                uint32_t o2 = q3_odd_word(v1), o3 = q3_odd_word(v1 >> 16);
                e0 |= lt[(hb >> 0) & 0xFu] << 2;
                e1 |= lt[(hb >> 4) & 0xFu] << 2;
                e2 |= lt[(hb >> 8) & 0xFu] << 2;
                e3 |= lt[(hb >> 12) & 0xFu] << 2;
                o0 |= lt[(hb >> 16) & 0xFu] << 2;
                o1 |= lt[(hb >> 20) & 0xFu] << 2;
                o2 |= lt[(hb >> 24) & 0xFu] << 2;
                o3 |= lt[(hb >> 28) & 0xFu] << 2;
                const uint32_t * xe = reinterpret_cast<const uint32_t *>(axe + (size_t)g * 16);
                const uint32_t * xo = reinterpret_cast<const uint32_t *>(axo + (size_t)g * 16);
                // The first/second 16 elements of the tile are two *distinct*
                // Q3_K scale groups.  Keep the two integer dots (and the two
                // activation sums the -4 correction needs) separate.  A dp4a
                // against 0x01010101 sums one operand's four signed bytes.
                const uint32_t one = 0x01010101u;
                int32_t d0 = dp4a_s8u8(xe[0], e0, 0);
                d0 = dp4a_s8u8(xe[1], e1, d0);
                d0 = dp4a_s8u8(xo[0], o0, d0);
                d0 = dp4a_s8u8(xo[1], o1, d0);
                int32_t d1 = dp4a_s8u8(xe[2], e2, 0);
                d1 = dp4a_s8u8(xe[3], e3, d1);
                d1 = dp4a_s8u8(xo[2], o2, d1);
                d1 = dp4a_s8u8(xo[3], o3, d1);
                int32_t s0 = dp4a_s8u8(xe[0], one, 0);
                s0 = dp4a_s8u8(xe[1], one, s0);
                s0 = dp4a_s8u8(xo[0], one, s0);
                s0 = dp4a_s8u8(xo[1], one, s0);
                int32_t s1 = dp4a_s8u8(xe[2], one, 0);
                s1 = dp4a_s8u8(xe[3], one, s1);
                s1 = dp4a_s8u8(xo[2], one, s1);
                s1 = dp4a_s8u8(xo[3], one, s1);
                const float sa = w4_h2f(asa[g]);
                const size_t m0 = (size_t)(2 * g) * RB + sg;
                const size_t m1 = m0 + RB;
                acc += sa * (w4_h2f(meta[m0]) * (float)d0 + w4_h2f(meta[(size_t)RB * ng + m0]) * (float)s0);
                acc += sa * (w4_h2f(meta[m1]) * (float)d1 + w4_h2f(meta[(size_t)RB * ng + m1]) * (float)s1);
            }
            const sub_group sgg = it.get_sub_group();
            const float tot = reduce_over_group(sgg, acc, plus<float>());
            if (lane == 0) {
                float v = alpha * tot;
                if (residual) {
                    v += residual[n];
                }
                out[n] = v;
            }
        });
    });
}

void q3_gemv_launch(queue & q, const uint8_t * vals, const uint8_t * hi, const uint16_t * scale, const uint16_t * off,
                    const int8_t * axe, const int8_t * axo, const uint16_t * asa, const float * xs, float * out,
                    const float * residual, float alpha, int K, int N) {
    const int ng = K / 16;
    const int rb = w4_rb_for(q); // this card's profile tile (PF_W4_RB overrides)
    const auto fits = [&](int n) {
        return (size_t)2 * (size_t)n * (size_t)ng * sizeof(uint16_t) + 64
               <= (size_t)si::dev::for_queue(q).slm.budget_bytes;
    };
    if (rb == 8 && fits(8)) {
        q3_gemv_impl<8>(q, vals, hi, scale, off, axe, axo, asa, xs, out, residual, alpha, K, N);
    } else if (rb == 32 && fits(32)) {
        q3_gemv_impl<32>(q, vals, hi, scale, off, axe, axo, asa, xs, out, residual, alpha, K, N);
    } else if (fits(16)) {
        q3_gemv_impl<16>(q, vals, hi, scale, off, axe, axo, asa, xs, out, residual, alpha, K, N);
    } else {
        q3_gemv_impl<8>(q, vals, hi, scale, off, axe, axo, asa, xs, out, residual, alpha, K, N);
    }
}

// Expand the 2-bit + high-bit planes into int8 q_u = q2 | (bit << 2), in [0,7]
// and element order, for the prefill matmul.  The per-(g,n) f16 `scale` is
// already in oneDNN's grouped-scale layout and the -4 goes through `off` via
// the offset-correction epilogue.  `bit_lut` is the 16-entry spread table the
// decode kernel builds in SLM; the byte-spread below re-interleaves the even
// and odd halves of each 16-element word (same as k5_expand_launch).
void q3_expand_launch(queue & q, const uint8_t * vals, const uint8_t * hi, const uint32_t * bit_lut, int8_t * out, int K,
                      int N) {
    const int ng = K / 32;
    if (ng <= 0 || N <= 0) {
        return;
    }
    q.parallel_for(range<1>((size_t)N * ng), [=](id<1> i) {
        const int n = (int)(i / (size_t)ng);
        const int g = (int)(i % (size_t)ng);
        const uint8_t * vrow = vals + (size_t)n * (K / 4) + (size_t)g * 8;
        const uint32_t hb = *reinterpret_cast<const uint32_t *>(hi + (size_t)n * (K / 8) + (size_t)g * 4);
        uint32_t w[8];
#pragma unroll
        for (int q4 = 0; q4 < 2; q4++) {
            // 4 vals bytes = 16 elements = 16 high bits (one byte of each
            // split plane).  The two 8-element halves are interleaved
            // separately below.
            const uint32_t v = *reinterpret_cast<const uint32_t *>(vrow + 4 * q4);
            const uint32_t he = (hb >> (8 * q4)) & 0xFFu;
            const uint32_t ho = (hb >> (16 + 8 * q4)) & 0xFFu;
#pragma unroll
            for (int half = 0; half < 2; half++) {
                const uint32_t vh = half ? (v >> 16) : v;
                const uint32_t ev = q3_even_word(vh) | (bit_lut[(he >> (4 * half)) & 0xFu] << 2);
                const uint32_t od = q3_odd_word(vh) | (bit_lut[(ho >> (4 * half)) & 0xFu] << 2);
                const uint32_t p = (ev & 0x00FF00FFu) | ((od & 0x00FF00FFu) << 8);
                const uint32_t t = ((ev >> 8) & 0x00FF00FFu) | (((od >> 8) & 0x00FF00FFu) << 8);
                w[4 * q4 + 2 * half] = (p & 0xFFFFu) | (t << 16);
                w[4 * q4 + 2 * half + 1] = (p >> 16) | (t & 0xFFFF0000u);
            }
        }
        uint32_t * dw = reinterpret_cast<uint32_t *>(out + (size_t)n * K + (size_t)g * 32);
        *reinterpret_cast<uint4 *>(dw) = uint4(w[0], w[1], w[2], w[3]);
        *reinterpret_cast<uint4 *>(dw + 4) = uint4(w[4], w[5], w[6], w[7]);
    });
}

// ---- codebook 4-bit (IQ4_XS / IQ4_NL) --------------------------------------
// The weights are 4-bit indices into the 16-entry int8 table `lut` plus a per-32
// f16 scale per row.  Expanding the indices through the table inside the kernel
// keeps the *native* values (nothing is re-quantized) while reading half the
// bytes the int8 conversion needed.
//
// The index plane is interleaved (byte k = elements 2k / 2k+1), so a *pair* of
// index bytes covers 4 consecutive elements = one dp4a operand, and a 256-entry
// uint16 table `lut16[b] = value(b & 0xF) | value(b >> 4) << 8` turns the pair
// into that operand with one shift and one OR.  That is the whole difference
// from the previous form, which needed four byte lookups plus three shifts and
// three ORs per operand (32 LUT loads + 24 ALU per 32 values, measured 49-67%
// of the card's read ceiling - i.e. instruction-bound).  `lut16` is built in
// SLM for the decode kernel and from a device copy for the prefill expansion.
//   y[n] = sum_g asa[g] * scale[g][n] * QDOT_g[n]
void cb4_expand_launch(queue & q, const uint8_t * idx, const uint16_t * lut16_dev, int8_t * out, int K, int N) {
    const int ng = K / 32;
    if (ng <= 0 || N <= 0) {
        return;
    }
    // one work-item per 32-value group: a 16-byte index load in, two 16-byte
    // int8 stores out (the scalar per-byte form made prefill ~1.5x slower, and
    // the 8 x 32-bit store form of the k5 expansion capped at half the ceiling)
    q.parallel_for(range<1>((size_t)N * ng), [=](id<1> i) {
        const int n = (int)(i / (size_t)ng);
        const int g = (int)(i % (size_t)ng);
        const uint8_t * src = idx + (size_t)n * (size_t)(K / 2) + (size_t)g * 16;
        const uint4 iv = *reinterpret_cast<const uint4 *>(src);
        const uint32_t raw[4] = {iv.x(), iv.y(), iv.z(), iv.w()};
        uint32_t w[8];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint32_t v = raw[j];
            w[2 * j] = (uint32_t)lut16_dev[(v >> 0) & 0xFF] | ((uint32_t)lut16_dev[(v >> 8) & 0xFF] << 16);
            w[2 * j + 1] = (uint32_t)lut16_dev[(v >> 16) & 0xFF] | ((uint32_t)lut16_dev[(v >> 24) & 0xFF] << 16);
        }
        int8_t * dst = out + (size_t)n * K + (size_t)g * 32;
        *reinterpret_cast<uint4 *>(dst) = uint4(w[0], w[1], w[2], w[3]);
        *reinterpret_cast<uint4 *>(dst + 16) = uint4(w[4], w[5], w[6], w[7]);
    });
}

template <int RB>
static void cb4_gemv_impl(queue & q, const uint8_t * idx, const uint16_t * lut16, const uint16_t * scale,
                          const int8_t * xq, const uint16_t * asa, const float * xs, float * out, const float * residual,
                          float alpha, int K, int N) {
    const int ng = K / 32;
    constexpr int TX = RB * 32;
    const int nwg = (N + RB - 1) / RB;
    q.submit([&](handler & h) {
        local_accessor<uint16_t, 1> meta((size_t)RB * ng, h);
        local_accessor<uint16_t, 1> lt(256, h);
        h.parallel_for(nd_range<1>((size_t)nwg * TX, TX), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int lid = (int)it.get_local_id(0);
            const int sg = lid / 32;
            const int lane = lid % 32;
            const int n0 = (int)it.get_group(0) * RB;
            // expand the 16-entry codebook into the 256-entry byte-pair table
            for (int i = lid; i < 256; i += TX) {
                lt[i] = lut16[i];
            }
            // g-major / row-inner scale staging (see the file header)
            for (int i = lid; i < RB * ng; i += TX) {
                const int g = i / RB;
                const int r = i % RB;
                const int n = n0 + r;
                meta[i] = (n < N) ? scale[(size_t)g * N + n] : (uint16_t)0;
            }
            sycl::group_barrier(it.get_group());
            const int n = n0 + sg;
            if (n >= N) {
                return;
            }
            const uint8_t * irow = idx + (size_t)n * (size_t)(K / 2);
            float acc = 0.f;
            for (int g = lane; g < ng; g += 32) {
                const uint4 nv = *reinterpret_cast<const uint4 *>(irow + (size_t)g * 16);
                const uint32_t raw[4] = {nv.x(), nv.y(), nv.z(), nv.w()};
                uint32_t w[8];
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const uint32_t v = raw[j];
                    // 2 index bytes -> 4 codebook bytes (elements in order)
                    w[2 * j] = (uint32_t)lt[(v >> 0) & 0xFF] | ((uint32_t)lt[(v >> 8) & 0xFF] << 16);
                    w[2 * j + 1] = (uint32_t)lt[(v >> 16) & 0xFF] | ((uint32_t)lt[(v >> 24) & 0xFF] << 16);
                }
                const uint4 x0 = *reinterpret_cast<const uint4 *>(xq + (size_t)g * 32);
                const uint4 x1 = *reinterpret_cast<const uint4 *>(xq + (size_t)g * 32 + 16);
                int32_t qd = 0;
                qd = dp4a_s8u8((int32_t)x0.x(), w[0] ^ 0x80808080u, qd);
                qd = dp4a_s8u8((int32_t)x0.y(), w[1] ^ 0x80808080u, qd);
                qd = dp4a_s8u8((int32_t)x0.z(), w[2] ^ 0x80808080u, qd);
                qd = dp4a_s8u8((int32_t)x0.w(), w[3] ^ 0x80808080u, qd);
                qd = dp4a_s8u8((int32_t)x1.x(), w[4] ^ 0x80808080u, qd);
                qd = dp4a_s8u8((int32_t)x1.y(), w[5] ^ 0x80808080u, qd);
                qd = dp4a_s8u8((int32_t)x1.z(), w[6] ^ 0x80808080u, qd);
                qd = dp4a_s8u8((int32_t)x1.w(), w[7] ^ 0x80808080u, qd);
                qd -= 128 * (int32_t)xs[g]; // undo the XOR bias
                acc += w4_h2f(asa[g]) * w4_h2f(meta[(size_t)g * RB + sg]) * (float)qd;
            }
            const sub_group sgg = it.get_sub_group();
            const float tot = reduce_over_group(sgg, acc, plus<float>());
            if (lane == 0) {
                float v = alpha * tot;
                if (residual) {
                    v += residual[n];
                }
                out[n] = v;
            }
        });
    });
}

void cb4_gemv_launch(queue & q, const uint8_t * idx, const uint16_t * lut16, const uint16_t * scale, const int8_t * xq,
                     const uint16_t * asa, const float * xs, float * out, const float * residual, float alpha, int K,
                     int N) {
    const int ng = K / 32;
    const int rb = w4_rb_for(q);
    const auto fits = [&](int n) { return (size_t)n * (size_t)ng * sizeof(uint16_t) + 256 * 2 <= (size_t)si::dev::for_queue(q).slm.budget_bytes; };
    if (fits(rb)) {
        if (rb == 32) {
            cb4_gemv_impl<32>(q, idx, lut16, scale, xq, asa, xs, out, residual, alpha, K, N);
        } else if (rb == 8) {
            cb4_gemv_impl<8>(q, idx, lut16, scale, xq, asa, xs, out, residual, alpha, K, N);
        } else {
            cb4_gemv_impl<16>(q, idx, lut16, scale, xq, asa, xs, out, residual, alpha, K, N);
        }
    } else {
        cb4_gemv_impl<8>(q, idx, lut16, scale, xq, asa, xs, out, residual, alpha, K, N);
    }
}


// ---------------------------------------------------------------------------
// Batched (M > 1) native-u4 GEMM: the M-row counterpart of w4_gemv_impl.
//
// Same lane mapping as the M=1 GEMV (one sub-group per output column, lane = one
// K-partition stepping g += 32, so the 32 lanes read 512 B of consecutive weight
// words) so the arithmetic is bit-identical to it and the weight stream stays
// coalesced.  Measured lessons that shaped this version:
//   * a runtime row index (float acc[MM] + for m<M) demoted the accumulators to
//     local memory: 20 GB/s;
//   * a compile-time M with array/vec accumulators still spilled via the row
//     loop: 38.8 GB/s at M=2 (a hand-written straight-line M=2 body: 119.6);
//   * so every row is expanded with `if constexpr` and accumulated into a
//     constant-index slot, which keeps them in registers.
// Formula, identical to w4_gemv_impl (verified bit-equal by test_w4_gemm):
//   out[m*out_stride + n] = alpha * sum_g sa[m][g] * ( scale[g][n]*qd[m][g]
//                                                      + off[g][n]*xs[m][g] )
#define W4_GEMM_ROW(m)                                                                                  \
    do {                                                                                                \
        const uint4 ev = *reinterpret_cast<const uint4 *>(axe + (size_t)(m) * kh + (size_t)g * 16);     \
        const uint4 ov = *reinterpret_cast<const uint4 *>(axo + (size_t)(m) * kh + (size_t)g * 16);     \
        int32_t qd = 0;                                                                                 \
        qd = dp4a_s8u8(ev.x(), l0, qd);                                                                 \
        qd = dp4a_s8u8(ev.y(), l1, qd);                                                                 \
        qd = dp4a_s8u8(ev.z(), l2, qd);                                                                 \
        qd = dp4a_s8u8(ev.w(), l3, qd);                                                                 \
        qd = dp4a_s8u8(ov.x(), h0, qd);                                                                 \
        qd = dp4a_s8u8(ov.y(), h1, qd);                                                                 \
        qd = dp4a_s8u8(ov.z(), h2, qd);                                                                 \
        qd = dp4a_s8u8(ov.w(), h3, qd);                                                                 \
        acc[u][(m)] += w4_h2f(asa[(size_t)(m) * ng + g]) *                                             \
                       (sc_w * (float)qd + of_w * xs[(size_t)(m) * ng + g]);                            \
    } while (0)

template <int M, int U = 2, int RB = 16>
static void w4_gemm_batched(queue & q, const uint8_t * vals, const uint16_t * scale, const uint16_t * off,
                            const int8_t * axe, const int8_t * axo, const uint16_t * asa, const float * xs,
                            float * out, int out_stride, const float * residual, float alpha, int K, int N) {
    const int ng = K / 32;
    const int gs = si::w4_group_shift(); // PF_W4_GROUP: 32-groups per scale group
    const int kh = K / 2;
    constexpr int TX = RB * 32;
    const int nwg = (N + RB - 1) / RB;
    q.submit([&](handler & h) {
        local_accessor<uint16_t, 1> meta((size_t)2 * RB * ng, h);
        h.parallel_for(nd_range<1>((size_t)nwg * TX, TX), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int lid = (int)it.get_local_id(0);
            const int sg = lid / 32;
            const int lane = lid % 32;
            const int n0 = (int)it.get_group(0) * RB;
            for (int i = lid; i < RB * ng; i += TX) {
                const int g = i / RB;
                const int r = i % RB;
                const int n = n0 + r;
                const bool ok = n < N;
                const size_t src = (size_t)(g >> gs) * N + n;
                meta[i] = ok ? scale[src] : (uint16_t)0;
                meta[(size_t)RB * ng + i] = ok ? off[src] : (uint16_t)0;
            }
            sycl::group_barrier(it.get_group());
            const int n = n0 + sg;
            if (n >= N) {
                return;
            }
            const uint8_t * wrow = vals + (size_t)n * (size_t)kh;
            float acc[U][M];
#pragma unroll
            for (int u = 0; u < U; u++) {
#pragma unroll
                for (int m = 0; m < M; m++) {
                    acc[u][m] = 0.f;
                }
            }
            for (int base = lane; base < ng; base += 32 * U) {
#pragma unroll
                for (int u = 0; u < U; u++) {
                    const int g = base + 32 * u;
                    if (g >= ng) {
                        continue;
                    }
                    const uint4 wv = *reinterpret_cast<const uint4 *>(wrow + (size_t)g * 16);
                    const uint32_t l0 = wv.x() & 0x0F0F0F0Fu, l1 = wv.y() & 0x0F0F0F0Fu;
                    const uint32_t l2 = wv.z() & 0x0F0F0F0Fu, l3 = wv.w() & 0x0F0F0F0Fu;
                    const uint32_t h0 = (wv.x() >> 4) & 0x0F0F0F0Fu, h1 = (wv.y() >> 4) & 0x0F0F0F0Fu;
                    const uint32_t h2 = (wv.z() >> 4) & 0x0F0F0F0Fu, h3 = (wv.w() >> 4) & 0x0F0F0F0Fu;
                    const float sc_w = w4_h2f(meta[(size_t)g * RB + sg]);
                    const float of_w = w4_h2f(meta[(size_t)RB * ng + (size_t)g * RB + sg]);
                    if constexpr (M >= 1) {
                        W4_GEMM_ROW(0);
                    }
                    if constexpr (M >= 2) {
                        W4_GEMM_ROW(1);
                    }
                    if constexpr (M >= 3) {
                        W4_GEMM_ROW(2);
                    }
                    if constexpr (M >= 4) {
                        W4_GEMM_ROW(3);
                    }
                    if constexpr (M >= 5) {
                        W4_GEMM_ROW(4);
                    }
                    if constexpr (M >= 6) {
                        W4_GEMM_ROW(5);
                    }
                    if constexpr (M >= 7) {
                        W4_GEMM_ROW(6);
                    }
                    if constexpr (M >= 8) {
                        W4_GEMM_ROW(7);
                    }
                }
            }
            const sub_group sgg = it.get_sub_group();
#pragma unroll
            for (int m = 0; m < M; m++) {
                float s = 0.f;
#pragma unroll
                for (int u = 0; u < U; u++) {
                    s += acc[u][m];
                }
                const float tot = reduce_over_group(sgg, s, plus<float>());
                if (lane == 0) {
                    float v = alpha * tot;
                    if (residual) {
                        v += residual[(size_t)m * out_stride + n];
                    }
                    out[(size_t)m * out_stride + n] = v;
                }
            }
        });
    });
}
#undef W4_GEMM_ROW

// Column-tiled variant: each sub-group covers TN output columns, so the per-row
// activations and per-(row,group) scales/sums (which dominate the traffic: the
// row-expanded kernel falls off as 1/M because they are re-read once per output
// column) are amortised over TN columns.  Everything is expanded with
// `if constexpr` so every accumulator index is a literal and stays in registers
// - a runtime index here cost 3x before.
#define W4_TN_ACC(c, m, u)                                                                              \
    do {                                                                                                \
        const uint4 ev = *reinterpret_cast<const uint4 *>(axe + (size_t)(m) * kh + (size_t)g * 16);     \
        const uint4 ov = *reinterpret_cast<const uint4 *>(axo + (size_t)(m) * kh + (size_t)g * 16);     \
        int32_t qd = 0;                                                                                 \
        qd = dp4a_s8u8(ev.x(), l0, qd);                                                                 \
        qd = dp4a_s8u8(ev.y(), l1, qd);                                                                 \
        qd = dp4a_s8u8(ev.z(), l2, qd);                                                                 \
        qd = dp4a_s8u8(ev.w(), l3, qd);                                                                 \
        qd = dp4a_s8u8(ov.x(), h0, qd);                                                                 \
        qd = dp4a_s8u8(ov.y(), h1, qd);                                                                 \
        qd = dp4a_s8u8(ov.z(), h2, qd);                                                                 \
        qd = dp4a_s8u8(ov.w(), h3, qd);                                                                 \
        acc[(u)][(m)][(c)] += w4_h2f(asa[(size_t)(m) * ng + g]) *                                       \
                              (sc_w[(c)] * (float)qd + of_w[(c)] * xs[(size_t)(m) * ng + g]);           \
    } while (0)

#define W4_TN_COL(c)                                                                                    \
    do {                                                                                                \
        const uint4 wv = wvv[(c)];                                                                      \
        const uint32_t l0 = wv.x() & 0x0F0F0F0Fu, l1 = wv.y() & 0x0F0F0F0Fu;                            \
        const uint32_t l2 = wv.z() & 0x0F0F0F0Fu, l3 = wv.w() & 0x0F0F0F0Fu;                            \
        const uint32_t h0 = (wv.x() >> 4) & 0x0F0F0F0Fu, h1 = (wv.y() >> 4) & 0x0F0F0F0Fu;              \
        const uint32_t h2 = (wv.z() >> 4) & 0x0F0F0F0Fu, h3 = (wv.w() >> 4) & 0x0F0F0F0Fu;              \
        if constexpr (M >= 1) {                                                                         \
            W4_TN_ACC(c, 0, u);                                                                         \
        }                                                                                               \
        if constexpr (M >= 2) {                                                                         \
            W4_TN_ACC(c, 1, u);                                                                         \
        }                                                                                               \
        if constexpr (M >= 3) {                                                                         \
            W4_TN_ACC(c, 2, u);                                                                         \
        }                                                                                               \
        if constexpr (M >= 4) {                                                                         \
            W4_TN_ACC(c, 3, u);                                                                         \
        }                                                                                               \
        if constexpr (M >= 5) {                                                                         \
            W4_TN_ACC(c, 4, u);                                                                         \
        }                                                                                               \
        if constexpr (M >= 6) {                                                                         \
            W4_TN_ACC(c, 5, u);                                                                         \
        }                                                                                               \
        if constexpr (M >= 7) {                                                                         \
            W4_TN_ACC(c, 6, u);                                                                         \
        }                                                                                               \
        if constexpr (M >= 8) {                                                                         \
            W4_TN_ACC(c, 7, u);                                                                         \
        }                                                                                               \
    } while (0)

template <int M, int TN, int RB = 16>
static void w4_gemm_tn(queue & q, const uint8_t * vals, const uint16_t * scale, const uint16_t * off,
                       const int8_t * axe, const int8_t * axo, const uint16_t * asa, const float * xs, float * out,
                       int out_stride, const float * residual, float alpha, int K, int N) {
    static_assert(RB % TN == 0, "RB must be a multiple of TN");
    constexpr int NG_SG = RB / TN;
    constexpr int TX = NG_SG * 32;
    const int ng = K / 32;
    const int gs = si::w4_group_shift(); // PF_W4_GROUP: 32-groups per scale group
    const int kh = K / 2;
    const int nwg = (N + RB - 1) / RB;
    q.submit([&](handler & h) {
        local_accessor<uint16_t, 1> meta((size_t)2 * RB * ng, h);
        h.parallel_for(nd_range<1>((size_t)nwg * TX, TX), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int lid = (int)it.get_local_id(0);
            const int sg = lid / 32;
            const int lane = lid % 32;
            const int nb = (int)it.get_group(0) * RB;
            for (int i = lid; i < RB * ng; i += TX) {
                const int g = i / RB;
                const int r = i % RB;
                const int n = nb + r;
                const bool ok = n < N;
                const size_t src = (size_t)(g >> gs) * N + n;
                meta[i] = ok ? scale[src] : (uint16_t)0;
                meta[(size_t)RB * ng + i] = ok ? off[src] : (uint16_t)0;
            }
            sycl::group_barrier(it.get_group());
            const int n0 = nb + sg * TN;
            float acc[1][M][TN];
#pragma unroll
            for (int m = 0; m < M; m++) {
#pragma unroll
                for (int c = 0; c < TN; c++) {
                    acc[0][m][c] = 0.f;
                }
            }
            for (int g = lane; g < ng; g += 32) {
                constexpr int u = 0;
                uint4 wvv[TN];
#pragma unroll
                for (int c = 0; c < TN; c++) {
                    const int n = n0 + c;
                    wvv[c] = (n < N) ? *reinterpret_cast<const uint4 *>(vals + (size_t)n * (size_t)kh
                                                                       + (size_t)g * 16)
                                     : uint4(0, 0, 0, 0);
                }
                float sc_w[TN], of_w[TN];
#pragma unroll
                for (int c = 0; c < TN; c++) {
                    sc_w[c] = w4_h2f(meta[(size_t)g * RB + (sg * TN + c)]);
                    of_w[c] = w4_h2f(meta[(size_t)RB * ng + (size_t)g * RB + (sg * TN + c)]);
                }
                if constexpr (TN >= 1) {
                    W4_TN_COL(0);
                }
                if constexpr (TN >= 2) {
                    W4_TN_COL(1);
                }
                if constexpr (TN >= 4) {
                    W4_TN_COL(2);
                    W4_TN_COL(3);
                }
            }
            const sub_group sgg = it.get_sub_group();
#pragma unroll
            for (int m = 0; m < M; m++) {
#pragma unroll
                for (int c = 0; c < TN; c++) {
                    const int n = n0 + c;
                    if (n >= N) {
                        continue;
                    }
                    const float tot = reduce_over_group(sgg, acc[0][m][c], plus<float>());
                    if (lane == 0) {
                        float v = alpha * tot;
                        if (residual) {
                            v += residual[(size_t)m * out_stride + n];
                        }
                        out[(size_t)m * out_stride + n] = v;
                    }
                }
            }
        });
    });
}
#undef W4_TN_COL
#undef W4_TN_ACC

// Two columns per sub-group, but *without* shrinking the grid: the work-group
// still holds 16 sub-groups (TX = 512, RB = 32 columns), each sub-group owning
// two adjacent columns.  The earlier tiled attempt kept RB = 16 and halved the
// sub-group count, which cost 10x.  Here the per-row activations and the
// per-(row,group) scales/sums are loaded once per (lane, group) and reused for
// both columns (that traffic is what made the row-expanded kernel fall off as
// 1/M); the masks are hoisted per column and all accumulators are literal-index.
#define W4C2_R(m, c0, c1)                                                                               \
    do {                                                                                                \
        const uint4 ev = *reinterpret_cast<const uint4 *>(axe + (size_t)(m) * kh + (size_t)g * 16);      \
        const uint4 ov = *reinterpret_cast<const uint4 *>(axo + (size_t)(m) * kh + (size_t)g * 16);      \
        const float sam = w4_h2f(asa[(size_t)(m) * ng + g]);                                             \
        const float xsm = xs[(size_t)(m) * ng + g];                                                      \
        {                                                                                               \
            int32_t qd = 0;                                                                             \
            qd = dp4a_s8u8(ev.x(), l0a, qd);                                                            \
            qd = dp4a_s8u8(ev.y(), l1a, qd);                                                            \
            qd = dp4a_s8u8(ev.z(), l2a, qd);                                                            \
            qd = dp4a_s8u8(ev.w(), l3a, qd);                                                            \
            qd = dp4a_s8u8(ov.x(), h0a, qd);                                                            \
            qd = dp4a_s8u8(ov.y(), h1a, qd);                                                            \
            qd = dp4a_s8u8(ov.z(), h2a, qd);                                                            \
            qd = dp4a_s8u8(ov.w(), h3a, qd);                                                            \
            acc[(m)][(c0)] += sam * (sca * (float)qd + ofa * xsm);                                       \
        }                                                                                               \
        {                                                                                               \
            int32_t qd = 0;                                                                             \
            qd = dp4a_s8u8(ev.x(), l0b, qd);                                                            \
            qd = dp4a_s8u8(ev.y(), l1b, qd);                                                            \
            qd = dp4a_s8u8(ev.z(), l2b, qd);                                                            \
            qd = dp4a_s8u8(ev.w(), l3b, qd);                                                            \
            qd = dp4a_s8u8(ov.x(), h0b, qd);                                                            \
            qd = dp4a_s8u8(ov.y(), h1b, qd);                                                            \
            qd = dp4a_s8u8(ov.z(), h2b, qd);                                                            \
            qd = dp4a_s8u8(ov.w(), h3b, qd);                                                            \
            acc[(m)][(c1)] += sam * (scb * (float)qd + ofb * xsm);                                       \
        }                                                                                               \
    } while (0)

template <int M, int RB = 32>
static void w4_gemm_c2(queue & q, const uint8_t * vals, const uint16_t * scale, const uint16_t * off,
                       const int8_t * axe, const int8_t * axo, const uint16_t * asa, const float * xs, float * out,
                       int out_stride, const float * residual, float alpha, int K, int N) {
    constexpr int TX = 16 * 32;
    const int ng = K / 32;
    const int gs = si::w4_group_shift(); // PF_W4_GROUP: 32-groups per scale group
    const int kh = K / 2;
    const int nwg = (N + RB - 1) / RB;
    q.submit([&](handler & h) {
        local_accessor<uint16_t, 1> meta((size_t)2 * RB * ng, h);
        h.parallel_for(nd_range<1>((size_t)nwg * TX, TX), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int lid = (int)it.get_local_id(0);
            const int sg = lid / 32;
            const int lane = lid % 32;
            const int nb = (int)it.get_group(0) * RB;
            for (int i = lid; i < RB * ng; i += TX) {
                const int g = i / RB;
                const int r = i % RB;
                const int n = nb + r;
                const bool ok = n < N;
                const size_t src = (size_t)(g >> gs) * N + n;
                meta[i] = ok ? scale[src] : (uint16_t)0;
                meta[(size_t)RB * ng + i] = ok ? off[src] : (uint16_t)0;
            }
            sycl::group_barrier(it.get_group());
            const int na = nb + sg * 2;
            const int nc = na + 1;
            float acc[M][2];
#pragma unroll
            for (int m = 0; m < M; m++) {
                acc[m][0] = 0.f;
                acc[m][1] = 0.f;
            }
            const uint8_t * wa = vals + (size_t)na * (size_t)kh;
            const uint8_t * wb = vals + (size_t)nc * (size_t)kh;
            for (int g = lane; g < ng; g += 32) {
                const uint4 va = *reinterpret_cast<const uint4 *>(wa + (size_t)g * 16);
                const uint4 vb = *reinterpret_cast<const uint4 *>(wb + (size_t)g * 16);
                const uint32_t l0a = va.x() & 0x0F0F0F0Fu, l1a = va.y() & 0x0F0F0F0Fu;
                const uint32_t l2a = va.z() & 0x0F0F0F0Fu, l3a = va.w() & 0x0F0F0F0Fu;
                const uint32_t h0a = (va.x() >> 4) & 0x0F0F0F0Fu, h1a = (va.y() >> 4) & 0x0F0F0F0Fu;
                const uint32_t h2a = (va.z() >> 4) & 0x0F0F0F0Fu, h3a = (va.w() >> 4) & 0x0F0F0F0Fu;
                const uint32_t l0b = vb.x() & 0x0F0F0F0Fu, l1b = vb.y() & 0x0F0F0F0Fu;
                const uint32_t l2b = vb.z() & 0x0F0F0F0Fu, l3b = vb.w() & 0x0F0F0F0Fu;
                const uint32_t h0b = (vb.x() >> 4) & 0x0F0F0F0Fu, h1b = (vb.y() >> 4) & 0x0F0F0F0Fu;
                const uint32_t h2b = (vb.z() >> 4) & 0x0F0F0F0Fu, h3b = (vb.w() >> 4) & 0x0F0F0F0Fu;
                const float sca = w4_h2f(meta[(size_t)g * RB + sg * 2]);
                const float ofa = w4_h2f(meta[(size_t)RB * ng + (size_t)g * RB + sg * 2]);
                const float scb = w4_h2f(meta[(size_t)g * RB + sg * 2 + 1]);
                const float ofb = w4_h2f(meta[(size_t)RB * ng + (size_t)g * RB + sg * 2 + 1]);
                if constexpr (M >= 1) {
                    W4C2_R(0, 0, 1);
                }
                if constexpr (M >= 2) {
                    W4C2_R(1, 0, 1);
                }
                if constexpr (M >= 3) {
                    W4C2_R(2, 0, 1);
                }
                if constexpr (M >= 4) {
                    W4C2_R(3, 0, 1);
                }
                if constexpr (M >= 5) {
                    W4C2_R(4, 0, 1);
                }
                if constexpr (M >= 6) {
                    W4C2_R(5, 0, 1);
                }
                if constexpr (M >= 7) {
                    W4C2_R(6, 0, 1);
                }
                if constexpr (M >= 8) {
                    W4C2_R(7, 0, 1);
                }
            }
            const sub_group sgg = it.get_sub_group();
#pragma unroll
            for (int m = 0; m < M; m++) {
#pragma unroll
                for (int c = 0; c < 2; c++) {
                    const int n = na + c;
                    if (n >= N) {
                        continue;
                    }
                    const float tot = reduce_over_group(sgg, acc[m][c], plus<float>());
                    if (lane == 0) {
                        float v = alpha * tot;
                        if (residual) {
                            v += residual[(size_t)m * out_stride + n];
                        }
                        out[(size_t)m * out_stride + n] = v;
                    }
                }
            }
        });
    });
}
#undef W4C2_R

void w4_gemm_launch(queue & q, const uint8_t * vals, const uint16_t * scale, const uint16_t * off,
                    const int8_t * axe, const int8_t * axo, const uint16_t * asa, const float * xs, float * out,
                    int out_stride, const float * residual, float alpha, int M, int K, int N) {
    // PF_W4_GEMM_U: independent accumulator sets (latency hiding).
    static const int u = [] {
        const char * e = si::env::str("PF_W4_GEMM_U");
        const int v = e ? atoi(e) : 1;
        return (v == 1 || v == 2 || v == 4) ? v : 1;
    }();
#define W4_GEMM_CASE(mm)                                                                                \
    case mm:                                                                                            \
        if (u == 2) {                                                                                   \
            w4_gemm_batched<mm, 2>(q, vals, scale, off, axe, axo, asa, xs, out, out_stride, residual,   \
                                   alpha, K, N);                                                        \
        } else if (u == 4) {                                                                            \
            w4_gemm_batched<mm, 4>(q, vals, scale, off, axe, axo, asa, xs, out, out_stride, residual,   \
                                   alpha, K, N);                                                        \
        } else {                                                                                        \
            w4_gemm_batched<mm, 1>(q, vals, scale, off, axe, axo, asa, xs, out, out_stride, residual,   \
                                   alpha, K, N);                                                        \
        }                                                                                               \
        return;
    // Default 0: use the row-expanded kernel (the column-tiled variants measured
    // 4-10x slower - the sub-group-covering-TN-columns mapping is a poor fit
    // here; PF_W4_GEMM_TN=2|4 selects them for further experiments).
    static const int tn_env = [] {
        const char * e = si::env::str("PF_W4_GEMM_TN");
        const int v = e ? atoi(e) : 0;
        return (v == 0 || v == 2 || v == 3 || v == 4) ? v : 0;
    }();
#define W4_GEMM_TN_CASE(mm)                                                                             \
    case mm:                                                                                            \
        if (tn_env == 4) {                                                                              \
            w4_gemm_tn<mm, 4>(q, vals, scale, off, axe, axo, asa, xs, out, out_stride, residual, alpha, \
                              K, N);                                                                    \
        } else if (tn_env == 2) {                                                                       \
            w4_gemm_tn<mm, 2>(q, vals, scale, off, axe, axo, asa, xs, out, out_stride, residual, alpha, \
                              K, N);                                                                    \
        } else {                                                                                        \
            w4_gemm_batched<mm, 1>(q, vals, scale, off, axe, axo, asa, xs, out, out_stride, residual,   \
                                   alpha, K, N);                                                        \
        }                                                                                               \
        return;
#define W4_GEMM_C2_CASE(mm)                                                                             \
    case mm:                                                                                            \
        w4_gemm_c2<mm>(q, vals, scale, off, axe, axo, asa, xs, out, out_stride, residual, alpha, K, N);  \
        return;
    static const int c2_env = [] {
        const char * e = si::env::str("PF_W4_GEMM_TN");
        return e ? atoi(e) : 0;
    }();
    if (c2_env == 3) {
        switch (M) {
            W4_GEMM_C2_CASE(2)
            W4_GEMM_C2_CASE(3)
            W4_GEMM_C2_CASE(4)
            W4_GEMM_C2_CASE(5)
            W4_GEMM_C2_CASE(6)
            W4_GEMM_C2_CASE(7)
            W4_GEMM_C2_CASE(8)
        default:
            break;
        }
    }
#undef W4_GEMM_C2_CASE
    if (tn_env != 0) {
        switch (M) {
            W4_GEMM_TN_CASE(2)
            W4_GEMM_TN_CASE(3)
            W4_GEMM_TN_CASE(4)
            W4_GEMM_TN_CASE(5)
            W4_GEMM_TN_CASE(6)
            W4_GEMM_TN_CASE(7)
            W4_GEMM_TN_CASE(8)
        default:
            break;
        }
    }
#undef W4_GEMM_TN_CASE
    switch (M) {
        W4_GEMM_CASE(2)
        W4_GEMM_CASE(3)
        W4_GEMM_CASE(4)
        W4_GEMM_CASE(5)
        W4_GEMM_CASE(6)
        W4_GEMM_CASE(7)
        W4_GEMM_CASE(8)
    default:
        break;
    }
#undef W4_GEMM_CASE
    w4_gemm_batched<5, 1>(q, vals, scale, off, axe, axo, asa, xs, out, out_stride, residual, alpha, K, N);
}

// ---------------------------------------------------------------------------
// Batched native-width GEMM for the MTP speculative verify (M = 2..13).
//
// The M=1 GEMVs above give one sub-group per output column, so each lane reads
// the whole activation row once per column: the activation traffic is ~N*K*M
// bytes, N/RB times the weight stream, which is why the row-expanded
// w4_gemm_batched falls off as 1/M (43 GB/s at M=5).  This kernel keeps the same
// lane = group / sub-group = column mapping but stages the K-tile's activations
// in SLM once per workgroup, so the weight stream is read exactly once for all
// M rows and the activation re-reads stay inside SLM.
//
// Measured on the 27B shapes (K=5120, N=17408, M=7, A770): the oneDNN
// grouped-scale matmul this replaces runs the int8 weight path at ~120 GB/s
// end to end (the 27B verify cost 196 ms); this kernel reaches ~106 GB/s (u4),
// 131 (k5), 115 (cb4) and 241 (int8) per tensor.  It is *instruction-issue*
// bound, not bandwidth bound: dp4a consumes 4 B of each operand per
// instruction, so the floor is ~0.5 instructions/MAC and the int8 variant (2x
// the weight bytes for the same MAC count) is the only one that reaches the
// card's ~300 GB/s read path.  The win over oneDNN is therefore mostly the
// fused scale/offset/residual epilogue and the removal of oneDNN's per-call
// execute + scratch traffic, not raw bandwidth.
//
// Details that matter:
//   * SG=16: a SIMD32 float costs 4 GRFs and the M*C accumulators must all stay
//     live; SIMD32 spilled the whole accumulator set (18-23 KB/thread) and ran
//     4-5x slower.  SG=16 halves the per-variable GRF cost.
//   * C=1: one column per sub-group.  C>1 reuses one activation load across
//     columns, but the extra accumulators cost more than the saved loads.
//   * the activation is read as two uint4 (16-byte) loads rather than eight
//     4-byte ones; the slot is padded to APAD=48 bytes so both are 16-byte
//     aligned (the 48-byte stride gives a 2-way SLM bank conflict, which is
//     cheaper than 8 extra issue slots).
//   * FMT: 0 = u4 (Q4_K), 1 = k5 (Q5_K), 2 = cb4 (IQ4_XS/NL), 3 = grouped int8.
//     u4/k5 read the even/odd activation split (axe/axo), cb4/int8 the grouped
//     activations (axg); all consume asa (per-group act scale) and xs (signed
//     group sum), which act_quant_grp_launch already produces for any M.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Batched native-width GEMM for the MTP verify (M = 2..13).  See the header
// comment above for the contract.  Template knobs for tuning:
//   C     output columns owned by one sub-group (activation reuse across them)
//   KT    K-tile (weight groups) staged per barrier
//   SG    sub-group size (16 keeps the accumulator set in registers)
//   ORDER 0 = c-outer/m-inner (one activation reload per column),
//         1 = m-outer/c-inner (activation loaded once per row, C columns reuse)
//   TX    work-group size
// All orders accumulate each (m,n) over groups in the same ascending order and
// reduce over the sub-group identically, so results are bit-identical.
// ---------------------------------------------------------------------------
// Split a packed u4 dword into its low/high nibble planes.  OPQ=1 repacks
// bit 3 of each nibble into bit 4 (an OR of shifted masks) instead of a plain
// mask; the value is unchanged, but the shape mirrors the k5 path that IGC
// recognises as a hardware dp4a.
template <int OPQ>
static inline void u4_split(uint32_t v, uint32_t & lo, uint32_t & hi) {
    if constexpr (OPQ == 1) {
        lo = (v & 0x07070707u) | ((v << 1) & 0x10101010u);
        hi = ((v >> 4) & 0x07070707u) | ((v >> 3) & 0x10101010u);
    } else {
        lo = v & 0x0F0F0F0Fu;
        hi = (v >> 4) & 0x0F0F0F0Fu;
    }
}

template <int FMT, int M, int C, int KT, int SG, int ORDER, int TX, int OPQ = 0, int TREE = 0, int ABL = 0,
          int VECST = 0, int VECA = 0, int NOX = 0, int DIRECT = 0, int APAD_BASE = 32>
static void nat_gemm_impl(queue & q, const uint8_t * w0, const uint8_t * w1, const int8_t * w8,
                          const uint16_t * scale, const uint16_t * off, const uint16_t * lut16,
                          const uint32_t * bit_lut, const int8_t * axe, const int8_t * axo, const int8_t * axg,
                          const uint16_t * asa, const float * xs, float * out, int out_stride, const float * residual,
                          float alpha, int K, int N) {
    constexpr int NSG = TX / SG;
    constexpr int RB = NSG * C;
    // APAD: 16-byte-aligned slot per staged activation group, so a group's 32
    // bytes read back as two uint4.  The base stride is a card measurement
    // (shape.nat_gemm_apad), read through for_queue(q) and passed in by the
    // launcher as a compile-time argument: SLM sizing is constexpr and must not
    // become a runtime variable.  MEASURED 32 on the A770 (48 -> 32: u4 M=8
    // 0.360 -> 0.240 ms, docs/design/03-kernels.md; 48 makes M>=8 spill).
    // Exception: at M>=12 the u4 kernel's larger accumulator set wants the
    // 48-byte stride back (u4 M=12: 0.572 -> 0.549 ms); u4 is the only format
    // that regresses there.  That is a shape rule, not a card default, so it
    // stays here while the base comes from the profile.
    constexpr int APAD = (FMT == 0 && M >= 12 && M <= 13) ? 48 : APAD_BASE;
    const int ng = K / 32;
    // PF_W4_GROUP: only the u4 (FMT 0) store has a widened scale group; k5,
    // cb4 and the int8-grouped store keep the per-32 planes.
    const int gs = (FMT == 0) ? si::w4_group_shift() : 0;
    const int kh = K / 2;
    const int nwg = (N + RB - 1) / RB;
    q.submit([&](handler & h) {
        local_accessor<int8_t, 1> act_s((size_t)M * KT * APAD, h);
        local_accessor<uint16_t, 1> asa_s((size_t)M * KT, h);
        local_accessor<float, 1> xs_s((size_t)M * KT, h);
        local_accessor<uint16_t, 1> sc_s((size_t)KT * RB, h);
        local_accessor<uint16_t, 1> of_s((size_t)KT * RB, h);
        local_accessor<uint16_t, 1> lt16_s(256, h);
        local_accessor<uint32_t, 1> lt_s(16, h);
        h.parallel_for(nd_range<1>((size_t)nwg * TX, TX), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int lid = (int)it.get_local_id(0);
            const int sg = lid / SG;
            const int lane = lid % SG;
            const int n0 = (int)it.get_group(0) * RB;
            int8_t * act_p = act_s.get_multi_ptr<sycl::access::decorated::no>().get();
            uint16_t * asa_p = asa_s.get_multi_ptr<sycl::access::decorated::no>().get();
            float * xs_p = xs_s.get_multi_ptr<sycl::access::decorated::no>().get();
            uint16_t * sc_p = sc_s.get_multi_ptr<sycl::access::decorated::no>().get();
            uint16_t * of_p = of_s.get_multi_ptr<sycl::access::decorated::no>().get();
            uint16_t * lt16_p = lt16_s.get_multi_ptr<sycl::access::decorated::no>().get();
            uint32_t * lt_p = lt_s.get_multi_ptr<sycl::access::decorated::no>().get();
            if constexpr (FMT == 1) {
                for (int i = lid; i < 16; i += TX) {
                    lt_p[i] = bit_lut[i];
                }
            } else if constexpr (FMT == 2) {
                for (int i = lid; i < 256; i += TX) {
                    lt16_p[i] = lut16[i];
                }
            }
            sycl::group_barrier(it.get_group());
            float acc[M * C];
#pragma unroll
            for (int i = 0; i < M * C; i++) {
                acc[i] = 0.f;
            }
            for (int g0 = 0; g0 < ng; g0 += KT) {
                const int kt = (ng - g0 < KT) ? (ng - g0) : KT;
                for (int i = lid; i < kt * M; i += TX) {
                    const int m = i / kt;
                    const int gt = i - m * kt;
                    int8_t * dst = act_p + ((size_t)m * KT + gt) * APAD;
                    if constexpr (DIRECT == 1) {
                        // The compute below reads asa_p[m * KT + gt], so the
                        // staging must use KT even when this chunk is short
                        // (kt < KT, i.e. ng % KT != 0).  Writing at
                        // m*kt+gt made every row but 0 read another row's
                        // scales; K=512/640 hit it, K%1024==0 did not.
                        asa_p[(size_t)m * KT + gt] = asa[(size_t)m * ng + (g0 + gt)];
                        xs_p[(size_t)m * KT + gt] = xs[(size_t)m * ng + (g0 + gt)];
                        continue;
                    }
                    if constexpr (FMT <= 1) {
                        const int8_t * e = axe + (size_t)m * kh + (size_t)(g0 + gt) * 16;
                        const int8_t * o = axo + (size_t)m * kh + (size_t)(g0 + gt) * 16;
                        if constexpr (VECA == 1) {
                            *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(e);
                            *reinterpret_cast<uint4 *>(dst + 16) = *reinterpret_cast<const uint4 *>(o);
                        } else {
                            for (int j = 0; j < 16; j++) {
                                dst[j] = e[j];
                                dst[16 + j] = o[j];
                            }
                        }
                    } else {
                        const int8_t * xg = axg + (size_t)m * K + (size_t)(g0 + gt) * 32;
                        if constexpr (VECA == 1) {
                            *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(xg);
                            *reinterpret_cast<uint4 *>(dst + 16) = *reinterpret_cast<const uint4 *>(xg + 16);
                        } else {
                            for (int j = 0; j < 32; j++) {
                                dst[j] = xg[j];
                            }
                        }
                    }
                    asa_p[(size_t)m * KT + gt] = asa[(size_t)m * ng + (g0 + gt)];
                    xs_p[(size_t)m * KT + gt] = xs[(size_t)m * ng + (g0 + gt)];
                }
                if constexpr (VECST == 1) {
                    for (int i = lid * 8; i < kt * RB; i += TX * 8) {
                        const int gt = i / RB;
                        const int r = i - gt * RB;
                        const int n = n0 + r;
                        const size_t s = (size_t)((g0 + gt) >> gs) * N + n;
                        if (((s & 1) == 0) && n + 8 <= N) {
                            *reinterpret_cast<uint4 *>(&sc_p[i]) =
                                *reinterpret_cast<const uint4 *>(&scale[s]);
                            if constexpr (FMT <= 1) {
                                *reinterpret_cast<uint4 *>(&of_p[i]) =
                                    *reinterpret_cast<const uint4 *>(&off[s]);
                            }
                        } else {
                            for (int j = 0; j < 8 && i + j < kt * RB; j++) {
                                const int nn = n + j;
                                sc_p[i + j] = nn < N ? scale[s + j] : (uint16_t)0;
                                if constexpr (FMT <= 1) {
                                    of_p[i + j] = nn < N ? off[s + j] : (uint16_t)0;
                                }
                            }
                        }
                    }
                } else {
                    for (int i = lid; i < kt * RB; i += TX) {
                        const int gt = i / RB;
                        const int r = i - gt * RB;
                        const int n = n0 + r;
                        const bool ok = n < N;
                        const size_t s = (size_t)((g0 + gt) >> gs) * N + n;
                        sc_p[i] = ok ? scale[s] : (uint16_t)0;
                        if constexpr (FMT <= 1) {
                            of_p[i] = ok ? off[s] : (uint16_t)0;
                        }
                    }
                }
                sycl::group_barrier(it.get_group());
                if constexpr (ORDER == 1) {
                    // Group-loop body; the per-format unroll is chosen below.
                    auto nat_gt = [&](int gt) {
                        const int g = g0 + gt;
                        const int8_t * ag = act_p + (size_t)gt * APAD;
                        uint32_t wl[C][4];
                        uint32_t wh[C][4];
                        float scw[C];
                        float ofw[C];
#pragma unroll
                        for (int c = 0; c < C; c++) {
                            const int n = n0 + sg * C + c;
                            const bool ok = n < N;
                            const int nn = ok ? n : 0;
                            scw[c] = w4_h2f(sc_p[gt * RB + sg * C + c]);
                            ofw[c] = 0.f;
                            if constexpr (FMT <= 1) {
                                ofw[c] = w4_h2f(of_p[gt * RB + sg * C + c]);
                            }
                            if constexpr (FMT <= 1) {
                                const uint4 wv = ok ? *reinterpret_cast<const uint4 *>(w0 + (size_t)nn * kh
                                                                                       + (size_t)g * 16)
                                                    : uint4(0, 0, 0, 0);
                                u4_split<FMT == 0 ? OPQ : 0>(wv.x(), wl[c][0], wh[c][0]);
                                u4_split<FMT == 0 ? OPQ : 0>(wv.y(), wl[c][1], wh[c][1]);
                                u4_split<FMT == 0 ? OPQ : 0>(wv.z(), wl[c][2], wh[c][2]);
                                u4_split<FMT == 0 ? OPQ : 0>(wv.w(), wl[c][3], wh[c][3]);
                                if constexpr (FMT == 1) {
                                    const uint32_t hb =
                                        ok ? *reinterpret_cast<const uint32_t *>(w1 + (size_t)nn * (K / 8)
                                                                                  + (size_t)g * 4)
                                           : 0u;
                                    wl[c][0] |= lt_p[(hb >> 0) & 0xF] << 4;
                                    wl[c][1] |= lt_p[(hb >> 4) & 0xF] << 4;
                                    wl[c][2] |= lt_p[(hb >> 8) & 0xF] << 4;
                                    wl[c][3] |= lt_p[(hb >> 12) & 0xF] << 4;
                                    wh[c][0] |= lt_p[(hb >> 16) & 0xF] << 4;
                                    wh[c][1] |= lt_p[(hb >> 20) & 0xF] << 4;
                                    wh[c][2] |= lt_p[(hb >> 24) & 0xF] << 4;
                                    wh[c][3] |= lt_p[(hb >> 28) & 0xF] << 4;
                                }
                            } else if constexpr (FMT == 2) {
                                const uint4 nv = ok ? *reinterpret_cast<const uint4 *>(w0 + (size_t)nn * kh
                                                                                       + (size_t)g * 16)
                                                    : uint4(0, 0, 0, 0);
                                const uint32_t rw[4] = {nv.x(), nv.y(), nv.z(), nv.w()};
                                uint32_t tmp[8];
#pragma unroll
                                for (int j = 0; j < 4; j++) {
                                    const uint32_t v = rw[j];
                                    tmp[2 * j] = (uint32_t)lt16_p[(v >> 0) & 0xFF]
                                                 | ((uint32_t)lt16_p[(v >> 8) & 0xFF] << 16);
                                    tmp[2 * j + 1] = (uint32_t)lt16_p[(v >> 16) & 0xFF]
                                                     | ((uint32_t)lt16_p[(v >> 24) & 0xFF] << 16);
                                }
                                wl[c][0] = tmp[0];
                                wl[c][1] = tmp[1];
                                wl[c][2] = tmp[2];
                                wl[c][3] = tmp[3];
                                wh[c][0] = tmp[4];
                                wh[c][1] = tmp[5];
                                wh[c][2] = tmp[6];
                                wh[c][3] = tmp[7];
                            } else {
                                const uint4 a0 = ok ? *reinterpret_cast<const uint4 *>(w8 + (size_t)nn * K
                                                                                       + (size_t)g * 32)
                                                    : uint4(0, 0, 0, 0);
                                const uint4 a1 = ok ? *reinterpret_cast<const uint4 *>(w8 + (size_t)nn * K
                                                                                       + (size_t)g * 32 + 16)
                                                    : uint4(0, 0, 0, 0);
                                wl[c][0] = a0.x();
                                wl[c][1] = a0.y();
                                wl[c][2] = a0.z();
                                wl[c][3] = a0.w();
                                wh[c][0] = a1.x();
                                wh[c][1] = a1.y();
                                wh[c][2] = a1.z();
                                wh[c][3] = a1.w();
                            }
#pragma unroll
                            for (int j = 0; j < 4; j++) {
                                if constexpr (FMT >= 2 || NOX == 0) {
                                    wl[c][j] ^= 0x80808080u;
                                    wh[c][j] ^= 0x80808080u;
                                }
                            }
                        }
#pragma unroll
                        for (int m = 0; m < M; m++) {
                            const int8_t * amp = ag + (size_t)m * KT * APAD;
                            uint4 xe, xo;
                            if constexpr (ABL == 2) {
                                xe = uint4(1, 2, 3, 4);
                                xo = uint4(5, 6, 7, 8);
                            } else if constexpr (DIRECT == 1) {
                                if constexpr (FMT <= 1) {
                                    const int8_t * e0 = axe + (size_t)m * kh + (size_t)g * 16;
                                    const int8_t * o0 = axo + (size_t)m * kh + (size_t)g * 16;
                                    xe = *reinterpret_cast<const uint4 *>(e0);
                                    xo = *reinterpret_cast<const uint4 *>(o0);
                                } else {
                                    const int8_t * xg0 = axg + (size_t)m * K + (size_t)g * 32;
                                    xe = *reinterpret_cast<const uint4 *>(xg0);
                                    xo = *reinterpret_cast<const uint4 *>(xg0 + 16);
                                }
                            } else {
                                xe = *reinterpret_cast<const uint4 *>(amp);
                                xo = *reinterpret_cast<const uint4 *>(amp + 16);
                            }
                            const float sa = w4_h2f(asa_p[m * KT + gt]);
                            const float xsm = xs_p[m * KT + gt];
                            const int32_t xcorr = -128 * (int32_t)xsm;
#pragma unroll
                            for (int c = 0; c < C; c++) {
                                uint32_t a0 = wl[c][0], a1 = wl[c][1], a2 = wl[c][2], a3 = wl[c][3];
                                uint32_t b0 = wh[c][0], b1 = wh[c][1], b2 = wh[c][2], b3 = wh[c][3];
                                if constexpr (ABL == 3) {
                                    a0 = a1 = a2 = a3 = b0 = b1 = b2 = b3 = 0x80808080u;
                                }
                                int32_t qd;
                                if constexpr (TREE == 1) {
                                    int32_t q = 0;
                                    q = dp4a_s8u8((int32_t)xe.x(), a0, q);
                                    q = dp4a_s8u8((int32_t)xe.y(), a1, q);
                                    q = dp4a_s8u8((int32_t)xe.z(), a2, q);
                                    q = dp4a_s8u8((int32_t)xe.w(), a3, q);
                                    q = dp4a_s8u8((int32_t)xo.x(), b0, q);
                                    q = dp4a_s8u8((int32_t)xo.y(), b1, q);
                                    q = dp4a_s8u8((int32_t)xo.z(), b2, q);
                                    q = dp4a_s8u8((int32_t)xo.w(), b3, q);
                                    qd = (FMT >= 2 || NOX == 0) ? q + xcorr : q;
                                } else {
                                    int32_t q0 = 0, q1 = 0, q2 = 0, q3 = 0;
                                    q0 = dp4a_s8u8((int32_t)xe.x(), a0, q0);
                                    q0 = dp4a_s8u8((int32_t)xe.y(), a1, q0);
                                    q1 = dp4a_s8u8((int32_t)xe.z(), a2, q1);
                                    q1 = dp4a_s8u8((int32_t)xe.w(), a3, q1);
                                    q2 = dp4a_s8u8((int32_t)xo.x(), b0, q2);
                                    q2 = dp4a_s8u8((int32_t)xo.y(), b1, q2);
                                    q3 = dp4a_s8u8((int32_t)xo.z(), b2, q3);
                                    q3 = dp4a_s8u8((int32_t)xo.w(), b3, q3);
                                    qd = (FMT >= 2 || NOX == 0) ? ((q0 + q1) + (q2 + q3)) + xcorr
                                                                 : ((q0 + q1) + (q2 + q3));
                                }
                                if constexpr (ABL == 1) {
                                    acc[m * C + c] += (float)qd;
                                } else {
                                    acc[m * C + c] += sa * (scw[c] * (float)qd + ofw[c] * xsm);
                                }
                            }
                        }
                    };
                    // Per-format group-loop unroll.  u4 keeps two iterations in
                    // flight: the second group's weight loads issue while the
                    // first group's dp4a chain runs, covering the load latency
                    // (u4's decode is only masks, so it has registers to spare).
                    // k5/cb4/i8 keep more decoded words live, and unrolling
                    // them once measured better (M=7: k5 0.248 -> 0.237, cb4
                    // 0.276 -> 0.259 ms) because the lower register pressure
                    // raises occupancy.
                    if constexpr (FMT == 0) {
#pragma unroll 2
                        for (int gt = lane; gt < kt; gt += SG) {
                            nat_gt(gt);
                        }
                    } else {
#pragma unroll 1
                        for (int gt = lane; gt < kt; gt += SG) {
                            nat_gt(gt);
                        }
                    }
                } else {
                    for (int gt = lane; gt < kt; gt += SG) {
                        const int g = g0 + gt;
                        const int8_t * ag = act_p + (size_t)gt * APAD;
#pragma unroll
                        for (int c = 0; c < C; c++) {
                            const int n = n0 + sg * C + c;
                            const bool ok = n < N;
                            const int nn = ok ? n : 0;
                            const float scw = w4_h2f(sc_p[gt * RB + sg * C + c]);
                            float ofw = 0.f;
                            if constexpr (FMT <= 1) {
                                ofw = w4_h2f(of_p[gt * RB + sg * C + c]);
                            }
                            uint32_t l0, l1, l2, l3, h0, h1, h2, h3;
                            if constexpr (FMT <= 1) {
                                const uint4 wv = ok ? *reinterpret_cast<const uint4 *>(w0 + (size_t)nn * kh
                                                                                       + (size_t)g * 16)
                                                    : uint4(0, 0, 0, 0);
                                u4_split<FMT == 0 ? OPQ : 0>(wv.x(), l0, h0);
                                u4_split<FMT == 0 ? OPQ : 0>(wv.y(), l1, h1);
                                u4_split<FMT == 0 ? OPQ : 0>(wv.z(), l2, h2);
                                u4_split<FMT == 0 ? OPQ : 0>(wv.w(), l3, h3);
                                if constexpr (FMT == 1) {
                                    const uint32_t hb =
                                        ok ? *reinterpret_cast<const uint32_t *>(w1 + (size_t)nn * (K / 8)
                                                                                  + (size_t)g * 4)
                                           : 0u;
                                    l0 |= lt_p[(hb >> 0) & 0xF] << 4;
                                    l1 |= lt_p[(hb >> 4) & 0xF] << 4;
                                    l2 |= lt_p[(hb >> 8) & 0xF] << 4;
                                    l3 |= lt_p[(hb >> 12) & 0xF] << 4;
                                    h0 |= lt_p[(hb >> 16) & 0xF] << 4;
                                    h1 |= lt_p[(hb >> 20) & 0xF] << 4;
                                    h2 |= lt_p[(hb >> 24) & 0xF] << 4;
                                    h3 |= lt_p[(hb >> 28) & 0xF] << 4;
                                }
                            } else if constexpr (FMT == 2) {
                                const uint4 nv = ok ? *reinterpret_cast<const uint4 *>(w0 + (size_t)nn * kh
                                                                                       + (size_t)g * 16)
                                                    : uint4(0, 0, 0, 0);
                                const uint32_t rw[4] = {nv.x(), nv.y(), nv.z(), nv.w()};
                                uint32_t tmp[8];
#pragma unroll
                                for (int j = 0; j < 4; j++) {
                                    const uint32_t v = rw[j];
                                    tmp[2 * j] = (uint32_t)lt16_p[(v >> 0) & 0xFF]
                                                 | ((uint32_t)lt16_p[(v >> 8) & 0xFF] << 16);
                                    tmp[2 * j + 1] = (uint32_t)lt16_p[(v >> 16) & 0xFF]
                                                     | ((uint32_t)lt16_p[(v >> 24) & 0xFF] << 16);
                                }
                                l0 = tmp[0];
                                l1 = tmp[1];
                                l2 = tmp[2];
                                l3 = tmp[3];
                                h0 = tmp[4];
                                h1 = tmp[5];
                                h2 = tmp[6];
                                h3 = tmp[7];
                            } else {
                                const uint4 a0 = ok ? *reinterpret_cast<const uint4 *>(w8 + (size_t)nn * K
                                                                                       + (size_t)g * 32)
                                                    : uint4(0, 0, 0, 0);
                                const uint4 a1 = ok ? *reinterpret_cast<const uint4 *>(w8 + (size_t)nn * K
                                                                                       + (size_t)g * 32 + 16)
                                                    : uint4(0, 0, 0, 0);
                                l0 = a0.x();
                                l1 = a0.y();
                                l2 = a0.z();
                                l3 = a0.w();
                                h0 = a1.x();
                                h1 = a1.y();
                                h2 = a1.z();
                                h3 = a1.w();
                            }
                            l0 ^= 0x80808080u; l1 ^= 0x80808080u;
                            l2 ^= 0x80808080u; l3 ^= 0x80808080u;
                            h0 ^= 0x80808080u; h1 ^= 0x80808080u;
                            h2 ^= 0x80808080u; h3 ^= 0x80808080u;
                            const int8_t * ap = ag;
                            const uint16_t * sap = asa_p + gt;
                            const float * xsp = xs_p + gt;
#pragma unroll
                            for (int m = 0; m < M; m++) {
                                const uint4 xe = *reinterpret_cast<const uint4 *>(ap);
                                const uint4 xo = *reinterpret_cast<const uint4 *>(ap + 16);
                                int32_t q0 = 0, q1 = 0, q2 = 0, q3 = 0;
                                q0 = dp4a_s8u8((int32_t)xe.x(), l0, q0);
                                q0 = dp4a_s8u8((int32_t)xe.y(), l1, q0);
                                q1 = dp4a_s8u8((int32_t)xe.z(), l2, q1);
                                q1 = dp4a_s8u8((int32_t)xe.w(), l3, q1);
                                q2 = dp4a_s8u8((int32_t)xo.x(), h0, q2);
                                q2 = dp4a_s8u8((int32_t)xo.y(), h1, q2);
                                q3 = dp4a_s8u8((int32_t)xo.z(), h2, q3);
                                q3 = dp4a_s8u8((int32_t)xo.w(), h3, q3);
                                const int32_t qd = ((q0 + q1) + (q2 + q3)) - 128 * (int32_t)(*xsp);
                                acc[m * C + c] += w4_h2f(*sap) * (scw * (float)qd + ofw * (*xsp));
                                ap += KT * APAD;
                                sap += KT;
                                xsp += KT;
                            }
                        }
                    }
                }
                sycl::group_barrier(it.get_group());
            }
            const sub_group sgg = it.get_sub_group();
#pragma unroll
            for (int m = 0; m < M; m++) {
#pragma unroll
                for (int c = 0; c < C; c++) {
                    const int n = n0 + sg * C + c;
                    if (n >= N) {
                        continue;
                    }
                    const float tot = reduce_over_group(sgg, acc[m * C + c], plus<float>());
                    if (lane == 0) {
                        float v = alpha * tot;
                        if (residual) {
                            v += residual[(size_t)m * out_stride + n];
                        }
                        out[(size_t)m * out_stride + n] = v;
                    }
                }
            }
        });
    });
}

// SG is a template parameter, not a constant: the lane = group mapping and the
// final sub-group reduction are correct for any sub-group width, but a card's
// driver only accepts the widths it advertises.  The Arc A770 / Iris Xe report
// {8, 16, 32} and keep the measured SG=8 form (TX=128 -> NSG=16, RB=32); Xe2
// (Arc 140V) reports {16, 32} only, so it runs SG=16 (NSG=8, RB=16) - without
// it the reqd_sub_group_size(8) kernel does not launch there at all and the
// batched decode fell back to oneDNN.  Both instantiations are built; which one
// runs is decided once per launch from the device profile's hw.sub_group8.
// The prefill's routed tiles are wider than the verify's: a 32-token batch has
// ~25 (token, expert) pairs per expert, so M = 32 is the shape that matters.
// Same kernel, C=1 (P = M * C = 32 accumulators, the register budget that
// measured best) and APAD from the card profile.  u4 and grouped int8 are the
// routed gate/up and down banks; k5/cb4 are enabled at this width by default
// after the 27B N=16 A/B (434.88 -> 333.23 ms/step).  PF_NAT_BIG_ALL=0 restores
// the old path (FMT 0/3 only with null LUT planes, FMT 1/2 declined) for A/B.
// An earlier *generic* M=32 extension measured 2-6x slower and stays reverted.
#ifndef NAT_TX
#define NAT_TX 128
#endif
template <int FMT, int SG, int APAD_BASE>
static void nat_gemm_big(queue & q, const uint8_t * w0, const uint8_t * w1, const int8_t * w8,
                         const uint16_t * scale, const uint16_t * off, const uint16_t * lut16,
                         const uint32_t * bit_lut, const int8_t * axe, const int8_t * axo, const int8_t * axg,
                         const uint16_t * asa, const float * xs, float * out, int out_stride, const float * residual,
                         float alpha, int M, int K, int N) {
// KT=16 for the 28/32-row decode tiles: the 32-group activation tile at
// M>=28 (32 KiB SLM) drops occupancy; halving KT lets two work-groups stay
// resident and measured N=28 172.0 -> 191.2, N=32 180.1 -> 192.3 tok/s
// aggregate (N<=24 unchanged).  The lane->group assignment and per-lane
// accumulation order are identical, so the output is bit-identical to KT=32.
#define NAT_MBIG(mm)                                                                                             \
    nat_gemm_impl<FMT, mm, 1, (mm >= 28 ? 16 : 32), SG, 1, NAT_TX, 0, 1, 0, 1, 1, 0, 0, APAD_BASE>(                \
            q, w0, w1, w8, scale, off, lut16, bit_lut, axe, axo, axg, asa, xs, out, out_stride, residual, alpha, K, N)
    switch (M) {
    case 14: NAT_MBIG(14); return;
    case 16: NAT_MBIG(16); return;
    case 20: NAT_MBIG(20); return;
    case 24: NAT_MBIG(24); return;
    case 28: NAT_MBIG(28); return;
    case 32: NAT_MBIG(32); return;
    default: return;
    }
#undef NAT_MBIG
}

template <int FMT, int SG, int APAD_BASE>
static void nat_gemm_pick(queue & q, const uint8_t * w0, const uint8_t * w1, const int8_t * w8,
                          const uint16_t * scale, const uint16_t * off, const uint16_t * lut16,
                          const uint32_t * bit_lut, const int8_t * axe, const int8_t * axo, const int8_t * axg,
                          const uint16_t * asa, const float * xs, float * out, int out_stride, const float * residual,
                          float alpha, int M, int K, int N) {
    // Tuned on the 27B MTP verify shape (M=7, K=5120, N=17408, A770).
    //   C=2      two output columns per sub-group, so an activation load is
    //            amortised over two columns
    //   ORDER=1  m-outer / c-inner: the activation group for (row m, group g)
    //            is loaded once and reused across the C columns.  This is the
    //            change that matters: it also lets IGC form the hardware dp4a
    //            for the u4 nibble decode (the c-outer form scalarises it).
    //   SG=8     SIMD8 sub-groups (a SIMD16 accumulator set costs 2 GRF/var)
    //   TX=128   NSG=16, RB=32
    //   TREE=1   one dp4a accumulator chain per column (no 4-way combine tree)
    //   VECST=1  scale/offset staged with 16-byte loads
    //   VECA=1   activation staged with 16-byte loads (K%32==0 guarantees the
    //            16-byte alignment of every row/group offset)
    //   NOX=0    keep the original u4/k5 arithmetic (no sign-flip, no in-loop
    //            correction); results are bit-identical to the old kernel
    // PF_NAT=0 (in nat_gemm_launch) still disables the whole path.
#ifndef NAT_TX
#define NAT_TX 128
#endif
#ifndef NAT_C
#define NAT_C 2
#endif
    // TX stays 128 for both sub-group widths: SG=8 -> NSG=16, RB=32 (the
    // measured A770 form); SG=16 -> NSG=8, RB=16.  TX=256 at SG=16 (the same
    // RB=32 tile as the A770) was tried and measured *identical* at N=2
    // (26.0-26.2 tok/s aggregate, nb=2), so the tile width is not what costs
    // here and the smaller work-group is kept.  TX does not change the
    // per-column arithmetic (one sub-group owns a column; the group loop and
    // the lane reduction are unchanged), so the two are numerically identical.
#define NAT_M(mm)                                                                                            \
    nat_gemm_impl<FMT, mm, NAT_C, 32, SG, 1, NAT_TX, 0, 1, 0, 1, 1, 0, 0, APAD_BASE>(q, w0, w1, w8, scale, off, \
                                                                                         lut16, bit_lut, axe, axo, \
                                                                                         axg, asa, xs, out,         \
                                                                                         out_stride, residual,      \
                                                                                         alpha, K, N)
    switch (M) {
    case 2: NAT_M(2); return;
    case 3: NAT_M(3); return;
    case 4: NAT_M(4); return;
    case 5: NAT_M(5); return;
    case 6: NAT_M(6); return;
    case 7: NAT_M(7); return;
    case 8: NAT_M(8); return;
    case 9: NAT_M(9); return;
    case 10: NAT_M(10); return;
    case 11: NAT_M(11); return;
    case 12: NAT_M(12); return;
    case 13: NAT_M(13); return;
    default: return;
    }
#undef NAT_M
}

// One format dispatch per sub-group width, so nat_gemm_launch has exactly one
// call site per SG and the two instantiations cannot drift apart.
template <int SG, int APAD_BASE>
static void nat_gemm_fmt(queue & q, int fmt, bool big_all, const uint8_t * b0, const uint8_t * b1, const int8_t * w8,
                         const uint16_t * scale, const uint16_t * off, const uint16_t * lut16,
                         const uint32_t * bit_lut, const int8_t * axe, const int8_t * axo, const int8_t * axg,
                         const uint16_t * asa, const float * xs, float * out, int out_stride, const float * residual,
                         float alpha, int M, int K, int N) {
    if (M > 13) {
        if (big_all) {
            switch (fmt) {
            case 0:
                nat_gemm_big<0, SG, APAD_BASE>(q, b0, b1, w8, scale, off, lut16, bit_lut, axe, axo, axg, asa, xs,
                                               out, out_stride, residual, alpha, M, K, N);
                return;
            case 1:
                nat_gemm_big<1, SG, APAD_BASE>(q, b0, b1, w8, scale, off, lut16, bit_lut, axe, axo, axg, asa, xs,
                                               out, out_stride, residual, alpha, M, K, N);
                return;
            case 2:
                nat_gemm_big<2, SG, APAD_BASE>(q, b0, b1, w8, scale, off, lut16, bit_lut, axe, axo, axg, asa, xs,
                                               out, out_stride, residual, alpha, M, K, N);
                return;
            case 3:
                nat_gemm_big<3, SG, APAD_BASE>(q, b0, b1, w8, scale, off, lut16, bit_lut, axe, axo, axg, asa, xs,
                                               out, out_stride, residual, alpha, M, K, N);
                return;
            default:
                return;
            }
        }
        // Default: u4 and grouped int8 only, with null LUT planes exactly as
        // before - FMT 0/3 never read w1/lut16/bit_lut in nat_gemm_impl.
        if (fmt == 0) {
            nat_gemm_big<0, SG, APAD_BASE>(q, b0, nullptr, w8, scale, off, nullptr, nullptr, axe, axo, axg, asa, xs,
                                           out, out_stride, residual, alpha, M, K, N);
        } else if (fmt == 3) {
            nat_gemm_big<3, SG, APAD_BASE>(q, b0, nullptr, w8, scale, off, nullptr, nullptr, axe, axo, axg, asa, xs,
                                           out, out_stride, residual, alpha, M, K, N);
        }
        return;
    }
    switch (fmt) {
    case 0:
        nat_gemm_pick<0, SG, APAD_BASE>(q, b0, b1, w8, scale, off, lut16, bit_lut, axe, axo, axg, asa, xs, out,
                                        out_stride, residual, alpha, M, K, N);
        return;
    case 1:
        nat_gemm_pick<1, SG, APAD_BASE>(q, b0, b1, w8, scale, off, lut16, bit_lut, axe, axo, axg, asa, xs, out,
                                        out_stride, residual, alpha, M, K, N);
        return;
    case 2:
        nat_gemm_pick<2, SG, APAD_BASE>(q, b0, b1, w8, scale, off, lut16, bit_lut, axe, axo, axg, asa, xs, out,
                                        out_stride, residual, alpha, M, K, N);
        return;
    case 3:
        nat_gemm_pick<3, SG, APAD_BASE>(q, b0, b1, w8, scale, off, lut16, bit_lut, axe, axo, axg, asa, xs, out,
                                        out_stride, residual, alpha, M, K, N);
        return;
    default:
        return;
    }
}

bool nat_gemm_launch(queue & q, int fmt, const void * w0, const void * w1, const int8_t * w8,
                     const uint16_t * scale, const uint16_t * off, const uint16_t * lut16, const uint32_t * bit_lut,
                     const int8_t * axe, const int8_t * axo, const int8_t * axg, const uint16_t * asa,
                     const float * xs, float * out, int out_stride, const float * residual, float alpha, int M, int K,
                     int N) {
    if (M < 2 || M > 32 || (K % 32) != 0) {
        return false;
    }
    // PF_NAT_BIG_ALL: k5/cb4 at M>13, on by default after the 27B N=16 A/B
    // (434.88 -> 333.23 ms/step, +30.5%).  Raw env with a 1 sentinel: unset
    // enables, "0" disables, and anything else (invalid/negative/other values)
    // disables too - only the exact value 1 turns it on.  env::flag cannot
    // express the "0 is a real value" rule.
    static const int big_all_env = [] {
        const char * e = si::env::str("PF_NAT_BIG_ALL");
        return e ? atoi(e) : 1;
    }();
    const bool big_all = big_all_env == 1;
    // nat_gemm_big only instantiates the tested M values {14,16,20,24,28,32};
    // any other M > 13 would return from the dispatch without launching, and
    // reporting success would skip the caller's fallback and leave the output
    // unwritten.  Decline those shapes instead (caller falls back to oneDNN).
    if (M > 13 && !(M == 14 || M == 16 || M == 20 || M == 24 || M == 28 || M == 32)) {
        return false;
    }
    // Without the knob, M > 13 has an instantiation only for u4 (fmt 0) and
    // grouped int8 (fmt 3): the big branch is a no-op for k5/cb4, so reporting
    // success would skip the caller's oneDNN fallback and leave the output
    // unwritten.  Decline those shapes instead.
    if (M > 13 && !big_all && fmt != 0 && fmt != 3) {
        return false;
    }
    // The new k5/cb4 instantiations read these planes unconditionally; a caller
    // that did not supply them must fall back instead of dereferencing null.
    if (big_all && M > 13 && ((fmt == 1 && (!w1 || !bit_lut)) || (fmt == 2 && !lut16))) {
        return false;
    }
    // Sub-group width: a kernel declared with a reqd_sub_group_size the device
    // does not advertise throws at launch, so the width is a capability, and it
    // is read from the queue's device profile (a cached handle compare, not a
    // driver query - an info::device query in a launcher is a ~3 ms round trip
    // once rmsnorm paid for that lesson).  SG=8 is the measured A770 form;
    // SG=16 is the Xe2 form and is numerically identical to it (dev/nat_repro).
    // An *unknown* card inherits kDevices[0]'s row (an A770 one), so its
    // sub_group8 says 1 even on a part that has no 8-wide sub-group - and an
    // unsupported reqd_sub_group_size is a launch failure, not a slowdown.  For
    // that one case take the wider width: SG=16 is correct on every card and
    // only costs the A770's RB=32 tile shape.  A card with a row of its own
    // says what it means (device_registry's unknown_profile() should carry
    // sub_group8 = 0; this is the in-launcher guard until it does).
    const si::dev::profile & dp = si::dev::for_queue(q);
    const bool sg8 = dp.hw.sub_group8 != 0;
    // The SLM activation stride is a card measurement.  SLM sizing is constexpr,
    // so the profile value must select an instantiation rather than become a
    // runtime variable.  Only 32 (every current card) and 48 (the u4 M=12/13
    // shape exception) are instantiated; an unrecognised profile value falls
    // back to the default 32 instead of lowering a new device image.
    const int apad_base = (dp.shape.nat_gemm_apad == 48) ? 48 : 32;
    // PF_NAT overrides the card's default.  The batched native GEMM beats
    // oneDNN's grouped-scale int8 matmul by a wide margin on Xe-LP/Xe-HPG
    // (oneDNN 3.11 there has no XMX GEMM kernel compiled in at all) and loses
    // to it on Xe2 (whose oneDNN does run DPAS, and the only tensors that reach
    // this path - the LM head and one dense FFN - are XMX's best shape).  So
    // "which GEMM" is a measured per-card default (wt.nat_gemm), and the env is
    // only the A/B: PF_NAT=0 forces the oneDNN fallback, PF_NAT=1 forces this
    // kernel (SG=16 on a card with no 8-wide sub-group).
    static const int nat_env = [] {
        const char * e = si::env::str("PF_NAT");
        return e ? atoi(e) : -1;
    }();
    const bool nat_on = nat_env < 0 ? (dp.wt.nat_gemm != 0) : (nat_env != 0);
    if (!nat_on) {
        return false;
    }
    if (fmt < 0 || fmt > 3) {
        return false;
    }
    // PF_NAT_DBG=1 names the path the batched GEMM actually took, once per
    // (format, M, SG) - the only way to tell "nat ran at SG=16" from "nat
    // declined and oneDNN answered", which otherwise look identical in the
    // token stream.  Default off.
    static const bool nat_dbg = [] {
        const char * e = si::env::str("PF_NAT_DBG");
        return e && atoi(e) != 0;
    }();
    if (nat_dbg) {
        static bool seen[4][14] = {};
        const int mi = M < 14 ? M : 0;
        if (!seen[fmt][mi]) {
            seen[fmt][mi] = true;
            si::logf("[nat] fmt=%d M=%d K=%d N=%d sg=%d\n", fmt, M, K, N, sg8 ? 8 : 16);
        }
    }
    const uint8_t * b0 = (const uint8_t *)w0;
    const uint8_t * b1 = (const uint8_t *)w1;
// The profile's activation stride selects the SLM specialization at launch.
#define NAT_DISPATCH(SG_)                                                                                          \
    do {                                                                                                           \
        if (apad_base == 48)                                                                                       \
            nat_gemm_fmt<SG_, 48>(q, fmt, big_all, b0, b1, w8, scale, off, lut16, bit_lut, axe, axo, axg, asa, xs, \
                                  out, out_stride, residual, alpha, M, K, N);                                       \
        else                                                                                                       \
            nat_gemm_fmt<SG_, 32>(q, fmt, big_all, b0, b1, w8, scale, off, lut16, bit_lut, axe, axo, axg, asa, xs, \
                                  out, out_stride, residual, alpha, M, K, N);                                       \
    } while (0)
#ifdef SI_NO_SG8
    // An AOT build for an Xe2 target must not instantiate the SG=8 image at
    // all: ocloc rejects reqd_sub_group_size(8) on Lunar Lake/Battlemage at
    // *link* time, even though the runtime profile (hw.sub_group8 = 0) would
    // never dispatch it.  A JIT build keeps both images because an unlaunched
    // kernel is not compiled.
    (void)sg8;
    NAT_DISPATCH(16);
#else
    if (sg8) {
        NAT_DISPATCH(8);
    } else {
        NAT_DISPATCH(16);
    }
#endif
#undef NAT_DISPATCH
    return true;
}

// ---- BF16 store M=1 GEMV ---------------------------------------------------
// The store is a plain f16 [N][K] plane, so a lane covers eight CONSECUTIVE
// values: one aligned 16-byte load (or eight scalar loads for a row whose K is
// not a multiple of 8), eight bit-shift f16->f32 conversions, and eight fmas
// against eight fp32 activations.  The grid/segment discipline is the same as
// gemv_dec_vt: one sub-group per output row, rows_per_wg rows per work-group.
void bf16_gemv_launch(queue & q, const gemv_seg * segs, int n_segs, int total_rows, int nsb) {
    (void)nsb; // the f16 plane is K-contiguous; no 256-value superblock stride
    const int rows_per_wg = si::dev::for_queue(q).shape.gemv_rows_per_wg;
    const int n_wg = (total_rows + rows_per_wg - 1) / rows_per_wg;
    constexpr int wg_threads = 256;
    q.submit([&](handler & h) {
        h.parallel_for(nd_range<1>((size_t)n_wg * wg_threads, (size_t)wg_threads),
                       [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                           const int sg = (int)it.get_local_id(0) / 32;
                           const int lane = (int)it.get_local_id(0) % 32;
                           const int row = (int)it.get_group(0) * rows_per_wg + sg;
                           if (row >= total_rows) {
                               return;
                           }
                           int seg_idx = -1, row_in_seg = 0, acc_rows = 0;
                           for (int s = 0; s < n_segs; s++) {
                               if (row < acc_rows + segs[s].n_rows) {
                                   seg_idx = s;
                                   row_in_seg = row - acc_rows;
                                   break;
                               }
                               acc_rows += segs[s].n_rows;
                           }
                           if (seg_idx < 0) {
                               return;
                           }
                           const gemv_seg sgd = segs[seg_idx];
                           const uint16_t * wrow = (const uint16_t *)sgd.w + (size_t)row_in_seg * (size_t)sgd.K;
                           const bool aligned16 = (((size_t)row_in_seg * (size_t)sgd.K) % 8) == 0;
                           float acc = 0.f;
                           for (int base = 0; base < sgd.K; base += 256) {
                               const int left = sgd.K - base;
                               const int vb = left > 256 ? 256 : left;
                               const int rem = vb - 8 * lane;
                               if (rem <= 0) {
                                   continue;
                               }
                               const uint16_t * p16 = wrow + base + 8 * lane;
                               uint16_t q[8];
                               if (aligned16) {
                                   const uint4 q4 = vload<uint4, uint16_t>(p16);
                                   q[0] = (uint16_t)(q4.x() & 0xffffu);
                                   q[1] = (uint16_t)(q4.x() >> 16);
                                   q[2] = (uint16_t)(q4.y() & 0xffffu);
                                   q[3] = (uint16_t)(q4.y() >> 16);
                                   q[4] = (uint16_t)(q4.z() & 0xffffu);
                                   q[5] = (uint16_t)(q4.z() >> 16);
                                   q[6] = (uint16_t)(q4.w() & 0xffffu);
                                   q[7] = (uint16_t)(q4.w() >> 16);
                               } else {
#pragma unroll
                                   for (int i = 0; i < 8; i++) {
                                       q[i] = p16[i];
                                   }
                               }
#pragma unroll
                               for (int i = 0; i < 8; i++) {
                                   const bool live = i < rem;
                                   const int k = base + 8 * lane + i;
                                   float x = live ? sgd.x[k] : 0.f;
                                   if (sgd.act_up && live) {
                                       x = silu_f(x) * sgd.act_up[k];
                                   }
                                   const float w = live ? fast_h2f(q[i]) : 0.f;
                                   acc = sycl::fma(w, x, acc);
                               }
                           }
                           acc = sg_sum(acc, it.get_sub_group());
                           if (lane == 0) {
                               float v = sgd.alpha * acc;
                               if (sgd.residual) {
                                   v += sgd.residual[row_in_seg];
                               }
                               sgd.out[row_in_seg] = v;
                           }
                       });
    });
}

} // namespace si
