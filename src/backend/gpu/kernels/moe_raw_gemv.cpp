// Native raw GGUF-layout routed-expert decode gate/up + silu + per-32-group
// activation quantization for Qwen4-35B (Q4_K / IQ4_XS), A770 tuned.
//
// One work-group per (pair, 32-channel block); 32 warps (1024 threads) each
// compute one gate and one up output row from the raw 144-byte Q4_K /
// 136-byte IQ4_XS superblocks.  The activation row is staged once in SLM in
// the transposed [8][ng] dp4a-word layout; subgroup 0 runs the silu/quant
// epilogue.  Bit-compatible contract with moe_u4_gateup_siluq_launch: writes
// the quantized hidden tile at the pair row (out_xq/out_asa/out_xs) and the
// optional f32 h row.  No expanded u4/int8 device copy is involved.
#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdint>

#include "kernels.h"
#include "device/device_profile.h"
#include "kernel_utils.h"

namespace si {

using namespace sycl;

namespace {

inline float raw_h2f(uint16_t h) {
    sycl::half x;
    __builtin_memcpy((void *)&x, &h, sizeof(x));
    return (float)x;
}

inline float raw_silu(float v) { return v / (1.0f + sycl::exp(-v)); }

// Q4_K / Q5_K 6-bit scale/min pair from the 12-byte packed scales header.
inline void raw_get_scale_min(const uint8_t * s, int j, uint8_t & sc, uint8_t & mn) {
    if (j < 4) {
        sc = (uint8_t)(s[j] & 63);
        mn = (uint8_t)(s[j + 4] & 63);
    } else {
        sc = (uint8_t)((s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4));
        mn = (uint8_t)((s[j + 4] >> 4) | ((s[j] >> 6) << 4));
    }
}

// IQ4_XS codebook (common/quant.h) and its 4-byte pack for dp4a_s8s8.
inline constexpr int8_t kRawCb[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                      1,    13,   25,  38,  53,  69,  89,  113};
inline uint32_t raw_cb_pack4(int a, int b, int c, int d) {
    return (uint32_t)(uint8_t)kRawCb[a] | ((uint32_t)(uint8_t)kRawCb[b] << 8) |
           ((uint32_t)(uint8_t)kRawCb[c] << 16) | ((uint32_t)(uint8_t)kRawCb[d] << 24);
}
// Low nibbles of the four bytes in w (elements 0..3 of an IQ4_XS group).
inline uint32_t raw_iq4_lo(uint32_t w) {
    return raw_cb_pack4(w & 0xF, (w >> 8) & 0xF, (w >> 16) & 0xF, (w >> 24) & 0xF);
}
// High nibbles of the four bytes in w (elements 16..19).
inline uint32_t raw_iq4_hi(uint32_t w) {
    return raw_cb_pack4((w >> 4) & 0xF, (w >> 12) & 0xF, (w >> 20) & 0xF, (w >> 28) & 0xF);
}

template <uint32_t QT, int TX, bool ORD>
static void raw_gateup_impl(queue & q, const uint8_t * gbank, const uint8_t * ubank, size_t slot_gb,
                            size_t slot_ub, const int32_t * slot_map, const int32_t * ids,
                            const int32_t * pair, int n_pairs, const int8_t * xq, const uint16_t * asa,
                            const float * xs, int K, int n_ff, int8_t * out_xq, uint16_t * out_asa,
                            float * out_xs, float * out_h, int out_h_stride, int top_k) {
    static_assert(TX == 512 || TX == 1024, "raw fused gate/up work-group is 512 or 1024 threads");
    const int ng = K / 32;
    const int ng_h = n_ff / 32;
    const int ncb = ng_h;
    const int row_bytes = (K / 256) * (QT == 12 ? 144 : 136);
    q.submit([&](handler & h) {
        local_accessor<uint32_t, 1> l_xw((size_t)(K / 4), h);
        local_accessor<uint16_t, 1> l_asa((size_t)ng, h);
        local_accessor<float, 1> l_xs((size_t)ng, h);
        local_accessor<float, 1> l_gate(32, h);
        local_accessor<float, 1> l_up(32, h);
        h.parallel_for(nd_range<1>((size_t)n_pairs * (size_t)ncb * TX, TX),
                       [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int lid = (int)it.get_local_id(0);
            const int lane = lid & 31;
            const int sg = lid >> 5;
            const int gid = (int)it.get_group(0);
            int p, cb;
            if constexpr (ORD) {
                const int qpos = gid / ncb;
                cb = gid - qpos * ncb;
                p = pair ? pair[qpos] : qpos;
            } else {
                p = gid / ncb;
                cb = gid - p * ncb;
            }
            const int n0 = cb * 32;
            const int e = ids[p];
            const int slot = slot_map ? slot_map[e] : e;
            const bool live = slot >= 0;
            const int arow = top_k > 0 ? p / top_k : p;
            const int8_t * xrow = xq + (size_t)arow * (size_t)K;
            const uint16_t * asr = asa + (size_t)arow * (size_t)ng;
            const float * xsr = xs + (size_t)arow * (size_t)ng;
#pragma clang loop unroll(disable)
            for (int g = lid; g < ng; g += TX) {
                const uint4 v0 = *reinterpret_cast<const uint4 *>(xrow + (size_t)g * 32);
                const uint4 v1 = *reinterpret_cast<const uint4 *>(xrow + (size_t)g * 32 + 16);
                l_xw[(size_t)0 * ng + g] = v0.x();
                l_xw[(size_t)1 * ng + g] = v0.y();
                l_xw[(size_t)2 * ng + g] = v0.z();
                l_xw[(size_t)3 * ng + g] = v0.w();
                l_xw[(size_t)4 * ng + g] = v1.x();
                l_xw[(size_t)5 * ng + g] = v1.y();
                l_xw[(size_t)6 * ng + g] = v1.z();
                l_xw[(size_t)7 * ng + g] = v1.w();
                l_asa[g] = asr[g];
                l_xs[g] = xsr[g];
            }
            sycl::group_barrier(it.get_group());
            const sub_group sgg = it.get_sub_group();
            const uint8_t * gbase = gbank + (size_t)(live ? slot : 0) * slot_gb;
            const uint8_t * ubase = ubank + (size_t)(live ? slot : 0) * slot_ub;
            // One output row per pass keeps the weight/accumulator footprint in
            // registers (the multi-row form spilled in the u4 decode kernel).
#define RAW_ROW_PASS(WPTR, RESULT)                                                                          \
    {                                                                                                       \
        float acc_ = 0.f;                                                                                   \
        _Pragma("clang loop unroll(disable)")                                                               \
        for (int g = lane; live && g < ng; g += 32) {                                                       \
            const float sa_ = raw_h2f(l_asa[g]);                                                            \
            const float xsv_ = l_xs[g];                                                                     \
            int32_t qd = 0;                                                                                 \
            if constexpr (QT == 12) {                                                                       \
                const int b = g >> 3;                                                                        \
                const int sb = g & 7;                                                                        \
                const uint8_t * blk = (WPTR) + (size_t)b * 144;                                              \
                const uint16_t * hd = reinterpret_cast<const uint16_t *>(blk);                              \
                const float d_ = raw_h2f(hd[0]);                                                            \
                const float dm_ = raw_h2f(hd[1]);                                                           \
                uint8_t sc8, mi8;                                                                           \
                raw_get_scale_min(blk + 4, sb, sc8, mi8);                                                   \
                const float dsc_ = d_ * (float)sc8;                                                         \
                const float dmn_ = dm_ * (float)mi8;                                                        \
                const uint8_t * qp = blk + 16 + ((sb >> 1) << 5);                                           \
                const uint4 q0 = *reinterpret_cast<const uint4 *>(qp);                                      \
                const uint4 q1 = *reinterpret_cast<const uint4 *>(qp + 16);                                 \
                const uint sh = (sb & 1) ? 4u : 0u;                                                         \
                const uint m = 0x0F0F0F0Fu;                                                                 \
                qd = dp4a_s8u8((int32_t)l_xw[(size_t)0 * ng + g], (q0.x() >> sh) & m, qd);                  \
                qd = dp4a_s8u8((int32_t)l_xw[(size_t)1 * ng + g], (q0.y() >> sh) & m, qd);                  \
                qd = dp4a_s8u8((int32_t)l_xw[(size_t)2 * ng + g], (q0.z() >> sh) & m, qd);                  \
                qd = dp4a_s8u8((int32_t)l_xw[(size_t)3 * ng + g], (q0.w() >> sh) & m, qd);                  \
                qd = dp4a_s8u8((int32_t)l_xw[(size_t)4 * ng + g], (q1.x() >> sh) & m, qd);                  \
                qd = dp4a_s8u8((int32_t)l_xw[(size_t)5 * ng + g], (q1.y() >> sh) & m, qd);                  \
                qd = dp4a_s8u8((int32_t)l_xw[(size_t)6 * ng + g], (q1.z() >> sh) & m, qd);                  \
                qd = dp4a_s8u8((int32_t)l_xw[(size_t)7 * ng + g], (q1.w() >> sh) & m, qd);                  \
                acc_ += sa_ * (dsc_ * (float)qd - dmn_ * xsv_);                                              \
            } else {                                                                                        \
                const int b = g >> 3;                                                                        \
                const int ib = g & 7;                                                                        \
                const uint8_t * blk = (WPTR) + (size_t)b * 136;                                              \
                const uint2 hd = *reinterpret_cast<const uint2 *>(blk);                                     \
                const float d_ = raw_h2f((uint16_t)(hd.x() & 0xFFFFu));                                     \
                const uint sh_ = hd.x() >> 16;                                                              \
                const uint ls = ((hd.y() >> (4 * ib)) & 0xFu) | (((sh_ >> (2 * ib)) & 3u) << 4);            \
                const float dsc_ = d_ * (float)((int)ls - 32);                                              \
                const uint8_t * qp = blk + 8 + ib * 16;                                                     \
                const uint2 a0 = *reinterpret_cast<const uint2 *>(qp);                                       \
                const uint2 a1 = *reinterpret_cast<const uint2 *>(qp + 8);                                   \
                qd = dp4a_s8s8((int32_t)l_xw[(size_t)0 * ng + g],                                           \
                               (int32_t)raw_iq4_lo(a0.x()), qd);                                             \
                qd = dp4a_s8s8((int32_t)l_xw[(size_t)1 * ng + g],                                           \
                               (int32_t)raw_iq4_lo(a0.y()), qd);                                             \
                qd = dp4a_s8s8((int32_t)l_xw[(size_t)2 * ng + g],                                           \
                               (int32_t)raw_iq4_lo(a1.x()), qd);                                             \
                qd = dp4a_s8s8((int32_t)l_xw[(size_t)3 * ng + g],                                           \
                               (int32_t)raw_iq4_lo(a1.y()), qd);                                             \
                qd = dp4a_s8s8((int32_t)l_xw[(size_t)4 * ng + g],                                           \
                               (int32_t)raw_iq4_hi(a0.x()), qd);                                             \
                qd = dp4a_s8s8((int32_t)l_xw[(size_t)5 * ng + g],                                           \
                               (int32_t)raw_iq4_hi(a0.y()), qd);                                             \
                qd = dp4a_s8s8((int32_t)l_xw[(size_t)6 * ng + g],                                           \
                               (int32_t)raw_iq4_hi(a1.x()), qd);                                             \
                qd = dp4a_s8s8((int32_t)l_xw[(size_t)7 * ng + g],                                           \
                               (int32_t)raw_iq4_hi(a1.y()), qd);                                             \
                acc_ += sa_ * dsc_ * (float)qd;                                                              \
            }                                                                                                \
        }                                                                                                    \
        RESULT = reduce_over_group(sgg, acc_, plus<float>());                                                \
    }
            if constexpr (TX == 1024) {
                const int c = sg;
                const uint8_t * wg = gbase + (size_t)(n0 + c) * row_bytes;
                const uint8_t * wu = ubase + (size_t)(n0 + c) * row_bytes;
                float tg, tu;
                RAW_ROW_PASS(wg, tg)
                RAW_ROW_PASS(wu, tu)
                if (lane == 0) {
                    l_gate[c] = tg;
                    l_up[c] = tu;
                }
            } else {
                const int c0 = sg * 2;
                const int c1 = c0 + 1;
                const uint8_t * wg0 = gbase + (size_t)(n0 + c0) * row_bytes;
                const uint8_t * wg1 = gbase + (size_t)(n0 + c1) * row_bytes;
                const uint8_t * wu0 = ubase + (size_t)(n0 + c0) * row_bytes;
                const uint8_t * wu1 = ubase + (size_t)(n0 + c1) * row_bytes;
                float tg0, tg1, tu0, tu1;
                RAW_ROW_PASS(wg0, tg0)
                RAW_ROW_PASS(wg1, tg1)
                RAW_ROW_PASS(wu0, tu0)
                RAW_ROW_PASS(wu1, tu1)
                if (lane == 0) {
                    l_gate[c0] = tg0;
                    l_gate[c1] = tg1;
                    l_up[c0] = tu0;
                    l_up[c1] = tu1;
                }
            }
#undef RAW_ROW_PASS
            sycl::group_barrier(it.get_group());
            if (sg != 0) {
                return;
            }
            const int c = lane;
            const float v = raw_silu(l_gate[c]) * l_up[c];
            if (out_h) {
                out_h[(size_t)p * (size_t)out_h_stride + (size_t)n0 + c] = v;
            }
            const float mx = sycl::reduce_over_group(sgg, sycl::fabs(v), sycl::maximum<float>());
            const float sc = mx > 0.f ? mx / 127.0f : 0.f;
            const float inv = (sc > 0.f) ? (127.0f / mx) : 0.f;
            const int qi = (int)sycl::round(v * inv);
            const int8_t q8 = (int8_t)sycl::max(-127, sycl::min(127, qi));
            out_xq[(size_t)p * (size_t)n_ff + (size_t)n0 + c] = q8;
            if (c == 0) {
                sycl::half hsc(sc);
                uint16_t bits;
                __builtin_memcpy((void *)&bits, &hsc, sizeof(bits));
                out_asa[(size_t)p * (size_t)ng_h + cb] = bits;
            }
            const int s = sycl::reduce_over_group(sgg, (int)q8, sycl::plus<int>());
            if (c == 0) {
                out_xs[(size_t)p * (size_t)ng_h + cb] = (float)s;
            }
        });
    });
}

template <uint32_t QT, bool ORD>
static bool raw_gateup_dispatch(queue & q, const uint8_t * gbank, const uint8_t * ubank, size_t slot_gb,
                                size_t slot_ub, const int32_t * slot_map, const int32_t * ids,
                                const int32_t * pair, int n_pairs, const int8_t * xq, const uint16_t * asa,
                                const float * xs, int K, int n_ff, int8_t * out_xq, uint16_t * out_asa,
                                float * out_xs, float * out_h, int out_h_stride, int top_k) {
    int want = si::dev::for_queue(q).moe.gu_siluq_wg > 0
                       ? si::dev::for_queue(q).moe.gu_siluq_wg
                       : 1024;
    want = si::dev::profile_int(q, "PF_Q4_RAW_GUQ_WG", want);
    if (want >= 1024 && si::dev::wg_clamped_for_queue(q, 1024) >= 1024) {
        raw_gateup_impl<QT, 1024, ORD>(q, gbank, ubank, slot_gb, slot_ub, slot_map, ids, pair, n_pairs, xq,
                                       asa, xs, K, n_ff, out_xq, out_asa, out_xs, out_h, out_h_stride, top_k);
    } else {
        raw_gateup_impl<QT, 512, ORD>(q, gbank, ubank, slot_gb, slot_ub, slot_map, ids, pair, n_pairs, xq, asa,
                                      xs, K, n_ff, out_xq, out_asa, out_xs, out_h, out_h_stride, top_k);
    }
    return true;
}

} // namespace

bool moe_raw_gateup_siluq_launch(sycl::queue & q, const uint8_t * gbank, const uint8_t * ubank,
                                 size_t slot_gb, size_t slot_ub, const int32_t * slot_map,
                                 const int32_t * ids, const int32_t * pair, int n_pairs, const int8_t * xq,
                                 const uint16_t * asa, const float * xs, int K, int n_ff, int8_t * out_xq,
                                 uint16_t * out_asa, float * out_xs, float * out_h, int out_h_stride,
                                 int top_k, uint32_t gtype) {
    if (!gbank || !ubank || !slot_gb || !slot_ub || !ids || !xq || !asa || !xs || !out_xq || !out_asa ||
        !out_xs || n_pairs <= 0 || n_ff <= 0 || (n_ff & 31) != 0 || K <= 0 || (K % 256) != 0 ||
        top_k <= 0 || (gtype != 12 && gtype != 23)) {
        return false;
    }
    if (gtype == 12) {
        if (pair)
            return raw_gateup_dispatch<12, true>(q, gbank, ubank, slot_gb, slot_ub, slot_map, ids, pair, n_pairs,
                                                 xq, asa, xs, K, n_ff, out_xq, out_asa, out_xs, out_h,
                                                 out_h_stride, top_k);
        return raw_gateup_dispatch<12, false>(q, gbank, ubank, slot_gb, slot_ub, slot_map, ids, nullptr, n_pairs,
                                              xq, asa, xs, K, n_ff, out_xq, out_asa, out_xs, out_h, out_h_stride,
                                              top_k);
    }
    if (pair)
        return raw_gateup_dispatch<23, true>(q, gbank, ubank, slot_gb, slot_ub, slot_map, ids, pair, n_pairs, xq,
                                             asa, xs, K, n_ff, out_xq, out_asa, out_xs, out_h, out_h_stride,
                                             top_k);
    return raw_gateup_dispatch<23, false>(q, gbank, ubank, slot_gb, slot_ub, slot_map, ids, nullptr, n_pairs, xq,
                                          asa, xs, K, n_ff, out_xq, out_asa, out_xs, out_h, out_h_stride, top_k);
}

} // namespace si
