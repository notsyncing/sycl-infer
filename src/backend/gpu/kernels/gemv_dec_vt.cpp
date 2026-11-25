// Dedicated M=1 decode GEMV for the dense-trunk GGUF types that otherwise fall
// through gemv_multi_kernel's scalar lane = k-position dequant path: F16 (1),
// BF16 (30), Q3_K (11) and IQ4_XS (23).  One warp owns one output row and a
// lane covers eight CONSECUTIVE values of one 32-value sub-block, so the
// activations are two float4 loads, the weight bytes one wide load and the
// sub-block scale one unpack per lane instead of eight of each.  The dequantized
// weights stay exact fp32 - only the summation order changes, as it does for
// the Q4_K/Q5_K and Q8_0 vectorized decode kernels.
//
// Narrow rows are split K-wise over WPR warps (one work-group per row, SLM
// partial reduction), mirroring gemv_dec_q8_split_kernel: without it the rows
// of a small group cannot fill the machine and the vectorized kernel is slower
// end to end than the generic scalar path.  PF_Q4_VT_WPR / PF_Q4_VT_ROWS are
// A/B knobs; defaults come from the device profile's split.max / split.gemv_rows.
#include "kernels.h"

#include "common/env.h"
#include "device/device_profile.h"
#include "kernel_utils.h"

namespace si {

using namespace sycl;
using namespace si::kd;

namespace {

static constexpr int kVTWgThreads = 256;

// lane l owns elements [8*l, 8*l+8) of a 256-value superblock: s = l/4 is the
// 32-value sub-block and m = l%4 the 8-value chunk inside it.
template <uint32_t QT> inline void dequant_sb_lane_vec(const char * sb, int lane, float w[8]);

template <> inline void dequant_sb_lane_vec<1>(const char * sb, int lane, float w[8]) {
    const uint4 q = vload<uint4, uint16_t>((const uint16_t *)sb + 8 * lane);
    w[0] = fast_h2f((uint16_t)(q.x() & 0xffffu));
    w[1] = fast_h2f((uint16_t)(q.x() >> 16));
    w[2] = fast_h2f((uint16_t)(q.y() & 0xffffu));
    w[3] = fast_h2f((uint16_t)(q.y() >> 16));
    w[4] = fast_h2f((uint16_t)(q.z() & 0xffffu));
    w[5] = fast_h2f((uint16_t)(q.z() >> 16));
    w[6] = fast_h2f((uint16_t)(q.w() & 0xffffu));
    w[7] = fast_h2f((uint16_t)(q.w() >> 16));
}

template <> inline void dequant_sb_lane_vec<30>(const char * sb, int lane, float w[8]) {
    const uint4 q = vload<uint4, uint16_t>((const uint16_t *)sb + 8 * lane);
    w[0] = sycl::bit_cast<float>(q.x() << 16);
    w[1] = sycl::bit_cast<float>(q.x() & 0xffff0000u);
    w[2] = sycl::bit_cast<float>(q.y() << 16);
    w[3] = sycl::bit_cast<float>(q.y() & 0xffff0000u);
    w[4] = sycl::bit_cast<float>(q.z() << 16);
    w[5] = sycl::bit_cast<float>(q.z() & 0xffff0000u);
    w[6] = sycl::bit_cast<float>(q.w() << 16);
    w[7] = sycl::bit_cast<float>(q.w() & 0xffff0000u);
}

template <> inline void dequant_sb_lane_vec<11>(const char * sb, int lane, float w[8]) {
    const auto * x = (const block_q3_K *)sb;
    int8_t scales[16];
    unpack_q3k_scales(x, scales);
    const float d = fast_h2f(x->d);
    const int s = lane >> 2, m = lane & 3;
    const int is = (s << 1) + (m >= 2 ? 1 : 0);
    const float sc = (float)(scales[is] - 32);
    // A Q3_K superblock is 110 bytes, so a row start is only 2-byte aligned.
    // 16-bit loads (not uint2) keep the wide path safe in an AOT lowering.
    const uint16_t * q16 = (const uint16_t *)(x->qs + (s >> 2) * 32 + 8 * m);
    const uint16_t * h16 = (const uint16_t *)(x->hmask + 8 * m);
    uint16_t qw[4], hw[4];
#pragma unroll
    for (int t = 0; t < 4; t++) {
        qw[t] = q16[t];
        hw[t] = h16[t];
    }
    const uint32_t hbit = 1u << s;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const uint32_t byte = (qw[i >> 1] >> (8 * (i & 1))) & 0xffu;
        const uint32_t hm = (hw[i >> 1] >> (8 * (i & 1))) & 0xffu;
        const int val = (int)((byte >> (2 * (s & 3))) & 3u) - ((hm & hbit) ? 0 : 4);
        w[i] = d * sc * (float)val;
    }
}

template <> inline void dequant_sb_lane_vec<23>(const char * sb, int lane, float w[8]) {
    const auto * x = (const block_iq4_xs *)sb;
    const float d = fast_h2f(x->d);
    const int s = lane >> 2, m = lane & 3;
    const int ls = ((x->scales_l[s >> 1] >> (4 * (s & 1))) & 0xf) | (((x->scales_h >> (2 * s)) & 3) << 4);
    const float sc = (float)(ls - 32);
    // IQ4_XS superblocks are 136 bytes and qs starts at offset 8, so the eight
    // code bytes of one lane are 8-byte aligned and one uint2 covers them.
    const uint2 q = vload<uint2, uint8_t>(x->qs + 16 * s + 8 * (m & 1));
    const bool hi = m >= 2;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const uint32_t byte = i < 4 ? ((q.x() >> (8 * i)) & 0xffu) : ((q.y() >> (8 * (i - 4))) & 0xffu);
        const int nib = hi ? (int)(byte >> 4) : (int)(byte & 0xf);
        w[i] = d * sc * (float)kvalues_iq4nl[nib];
    }
}

// One lane's superblock range.  QT is a template parameter so the dequant is
// specialized in the hot loop: a runtime switch there (the earlier version)
// kept the loads and scales indirect and measured 1.7-2.6x slower than the
// generic scalar GEMV.  Shared by the unsplit and the K-split kernels so the
// dequant, tail masking and per-lane fma order are bit-identical; only the
// order in which superblock partials are added changes in the split kernel.
template <uint32_t QT>
inline float vt_dot_range(const gemv_seg & sgd, const char * wrow, int sb0, int sb1, int lane, int sb_bytes) {
    float acc = 0.f;
    for (int sb = sb0; sb < sb1; sb++) {
        const int left = sgd.K - sb * 256;
        const int vb = left > 256 ? 256 : left;
        const int rem = vb - 8 * lane;
        if (rem <= 0) {
            continue;
        }
        float w[8];
        dequant_sb_lane_vec<QT>(wrow + (size_t)sb * sb_bytes, lane, w);
        if (rem < 8) {
            for (int i = rem; i < 8; i++) {
                w[i] = 0.f;
            }
        }
        const float * xb = sgd.x + (size_t)sb * 256 + 8 * lane;
        const float4 x0 = *reinterpret_cast<const float4 *>(xb);
        const float4 x1 = *reinterpret_cast<const float4 *>(xb + 4);
        float4 u0(0.f), u1(0.f);
        if (sgd.act_up) {
            const float * ub = sgd.act_up + (size_t)sb * 256 + 8 * lane;
            u0 = *reinterpret_cast<const float4 *>(ub);
            u1 = *reinterpret_cast<const float4 *>(ub + 4);
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float xv0 = sgd.act_up ? silu_f(x0[i]) * u0[i] : x0[i];
            const float xv1 = sgd.act_up ? silu_f(x1[i]) * u1[i] : x1[i];
            acc = sycl::fma(w[i], xv0, acc);
            acc = sycl::fma(w[i + 4], xv1, acc);
        }
    }
    return acc;
}

inline float vt_dot_range_typed(uint32_t type, const gemv_seg & sgd, const char * wrow, int sb0, int sb1, int lane,
                                int sb_bytes) {
    switch (type) {
    case 1: return vt_dot_range<1>(sgd, wrow, sb0, sb1, lane, sb_bytes);
    case 30: return vt_dot_range<30>(sgd, wrow, sb0, sb1, lane, sb_bytes);
    case 11: return vt_dot_range<11>(sgd, wrow, sb0, sb1, lane, sb_bytes);
    case 23: return vt_dot_range<23>(sgd, wrow, sb0, sb1, lane, sb_bytes);
    default: return 0.f;
    }
}

inline void vt_find_seg(const gemv_seg * segs, int n_segs, int row, int & seg_idx, int & row_in_seg) {
    int acc_rows = 0;
    seg_idx = -1;
    row_in_seg = 0;
    for (int s = 0; s < n_segs; s++) {
        if (row < acc_rows + segs[s].n_rows) {
            seg_idx = s;
            row_in_seg = row - acc_rows;
            return;
        }
        acc_rows += segs[s].n_rows;
    }
}

// One warp per row, rows_per_wg rows per work-group: the WPR=1 form.
void gemv_dec_vt_kernel(queue & q, const gemv_seg * segs, int n_segs, int total_rows, int nsb) {
    const int rows_per_wg = si::dev::for_queue(q).shape.gemv_rows_per_wg;
    const int n_wg = (total_rows + rows_per_wg - 1) / rows_per_wg;
    q.submit([&](handler & h) {
        h.parallel_for(nd_range<1>((size_t)n_wg * kVTWgThreads, (size_t)kVTWgThreads),
                       [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                           const int sg = (int)it.get_local_id(0) / 32;
                           const int lane = (int)it.get_local_id(0) % 32;
                           const int row_base = (int)it.get_group(0) * rows_per_wg + sg;
                           if (row_base >= total_rows) {
                               return;
                           }
                           int seg_idx = -1, row_in_seg = 0;
                           vt_find_seg(segs, n_segs, row_base, seg_idx, row_in_seg);
                           if (seg_idx < 0) {
                               return;
                           }
                           const gemv_seg sgd = segs[seg_idx];
                           const int sb_bytes = superblock_bytes(sgd.type);
                           const int n_sb = nsb ? nsb : (sgd.K / 256);
                           const char * wrow = (const char *)sgd.w + (size_t)row_in_seg * (size_t)n_sb * sb_bytes;
                           float acc = vt_dot_range_typed(sgd.type, sgd, wrow, 0, n_sb, lane, sb_bytes);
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

// WPR warps on ONE output row, each taking a contiguous superblock range, with
// an SLM reduction at the end.  Grid = one work-group per row.  Whole
// superblocks per warp keep the 8-values-per-lane mapping, so a K tail that is
// not a multiple of 256 is covered exactly as in the unsplit kernel.  A warp
// with an empty slice contributes zero and still reaches the barrier.
template <int WPR>
void gemv_dec_vt_split_kernel(queue & q, const gemv_seg * segs, int n_segs, int total_rows, int nsb) {
    q.submit([&](handler & h) {
        local_accessor<float, 1> part(WPR, h);
        h.parallel_for(nd_range<1>((size_t)total_rows * WPR * 32, (size_t)WPR * 32),
                       [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                           const int w = (int)it.get_local_id(0) / 32;
                           const int lane = (int)it.get_local_id(0) % 32;
                           const int row = (int)it.get_group(0);
                           int seg_idx = -1, row_in_seg = 0;
                           vt_find_seg(segs, n_segs, row, seg_idx, row_in_seg);
                           if (seg_idx < 0) {
                               return;
                           }
                           const gemv_seg sgd = segs[seg_idx];
                           const int sb_bytes = superblock_bytes(sgd.type);
                           const int n_sb = nsb ? nsb : (sgd.K / 256);
                           const char * wrow = (const char *)sgd.w + (size_t)row_in_seg * (size_t)n_sb * sb_bytes;
                           const int sb0 = (int)((int64_t)n_sb * w / WPR);
                           const int sb1 = (int)((int64_t)n_sb * (w + 1) / WPR);
                           float acc = vt_dot_range_typed(sgd.type, sgd, wrow, sb0, sb1, lane, sb_bytes);
                           acc = sg_sum(acc, it.get_sub_group());
                           if (lane == 0) {
                               part[w] = acc;
                           }
                           sycl::group_barrier(it.get_group());
                           if (it.get_local_id(0) == 0) {
                               float v = 0.f;
                               for (int i = 0; i < WPR; i++) {
                                   v += part[i];
                               }
                               v *= sgd.alpha;
                               if (sgd.residual) {
                                   v += sgd.residual[row_in_seg];
                               }
                               sgd.out[row_in_seg] = v;
                           }
                       });
    });
}

} // namespace

void gemv_dec_vt_launch(queue & q, const gemv_seg * segs, int n_segs, int total_rows, int nsb) {
    const si::dev::profile & dp = si::dev::for_queue(q);
    // -1 sentinel: 0 is a real WPR value here (stay on the unsplit kernel), and
    // profile_int would fold an explicit 0 into "unset".
    const int wpr_env = si::env::i32("PF_Q4_VT_WPR", -1);
    const int rows_env = si::env::i32("PF_Q4_VT_ROWS", -1);
    const int wpr = wpr_env >= 0 ? wpr_env : dp.split.max;
    const int rows = rows_env >= 0 ? rows_env : dp.split.gemv_rows;
    if (wpr > 1 && total_rows <= rows) {
        switch (wpr) {
        case 2: gemv_dec_vt_split_kernel<2>(q, segs, n_segs, total_rows, nsb); return;
        case 4: gemv_dec_vt_split_kernel<4>(q, segs, n_segs, total_rows, nsb); return;
        default: gemv_dec_vt_split_kernel<8>(q, segs, n_segs, total_rows, nsb); return;
        }
    }
    gemv_dec_vt_kernel(q, segs, n_segs, total_rows, nsb);
}

} // namespace si
