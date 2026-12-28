// Dedicated GEMV for mainline GGUF Q2_0 (type 42).  A 64-value block is one
// f16 scale and 16 bytes of 2-bit codes; value j is (code-1)*d.  The generic
// 256-value superblock path assigns lane l to elements 32*b+l, which costs
// eight byte gathers and four scale loads per lane.  Here a lane owns eight
// CONSECUTIVE values of ONE 64-value block: one 16-bit code word and one f16
// scale load, and the activations are two float4 loads.  The weight arithmetic
// is identical; only the f32 accumulation order changes (as it does for the
// vectorised Q4_K/Q8_0 paths).
#include "kernels.h"

#include "common/env.h"
#include "device/device_profile.h"
#include "kernel_utils.h"

namespace si {

using namespace sycl;
using namespace si::kd;

namespace {

template <int TB>
void q2_0_gemv_impl(queue & q, const gemv_seg * segs, int n_segs, int total_rows, int n_tb) {
    const int rows_per_wg = si::dev::for_queue(q).shape.gemv_rows_per_wg;
    const int n_wg = (total_rows + rows_per_wg - 1) / rows_per_wg;
    const int wg_threads = 256;
    q.submit([&](handler & h) {
        local_accessor<float, 1> xs(TB == 1 ? 1 : 256 * TB, h);
        h.parallel_for(nd_range<1>((size_t)n_wg * n_tb * wg_threads, wg_threads),
                       [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int tid = (int)it.get_local_id(0);
            const int sg = tid / 32;
            const int lane = tid % 32;
            const int tblk = TB == 1 ? 0 : (int)(it.get_group(0) / n_wg);
            const int row_base = (int)(it.get_group(0) % n_wg) * rows_per_wg + sg;

            int seg_idx = -1;
            int row_in_seg = 0;
            int acc_rows = 0;
            for (int s = 0; s < n_segs; s++) {
                if (row_base < acc_rows + segs[s].n_rows) {
                    seg_idx = s;
                    row_in_seg = row_base - acc_rows;
                    break;
                }
                acc_rows += segs[s].n_rows;
            }
            // Never return before a barrier: a work-group may contain an
            // inactive warp, and an early return there deadlocks the others.
            // Inactive warps use segment 0's descriptor for the loop count and
            // skip every memory operation, but still enter every barrier.
            const gemv_seg sgd = segs[seg_idx >= 0 ? seg_idx : 0];
            const bool active = seg_idx >= 0 && row_in_seg < sgd.n_rows;
            const int n_sb = (sgd.K + 255) / 256;
            const size_t row_bytes = (size_t)((sgd.K + 63) / 64) * 18;
            const char *__restrict__ W = (const char *)sgd.w + (size_t)row_in_seg * row_bytes;
            const float *__restrict__ X = sgd.x + (size_t)tblk * TB * sgd.x_stride;
            const float *__restrict__ UP =
                sgd.act_up ? sgd.act_up + (size_t)tblk * TB * sgd.x_stride : nullptr;
            const float *__restrict__ RES =
                sgd.residual ? sgd.residual + (size_t)tblk * TB * sgd.out_stride : nullptr;
            float *__restrict__ OUT = sgd.out + (size_t)tblk * TB * sgd.out_stride;
            const float ALPHA = sgd.alpha;

            float acc[TB];
#pragma unroll
            for (int t = 0; t < TB; t++) {
                acc[t] = 0.f;
            }
            (void)xs;

            for (int sb = 0; sb < n_sb; sb++) {
                const int vb = sgd.K - sb * 256 > 256 ? 256 : (sgd.K - sb * 256);
                if constexpr (TB > 1) {
                    for (int i = tid; i < 256; i += wg_threads) {
#pragma unroll
                        for (int t = 0; t < TB; t++) {
                            float v = i < vb ? X[(size_t)t * sgd.x_stride + sb * 256 + i] : 0.f;
                            if (UP && i < vb) {
                                v = silu_f(v) * UP[(size_t)t * sgd.x_stride + sb * 256 + i];
                            }
                            xs[t * 256 + i] = v;
                        }
                    }
                    sycl::group_barrier(it.get_group());
                }

                float w[8];
                const int bi = sb * 4 + (lane >> 3);
                if (active && (size_t)(bi + 1) * 18 <= row_bytes) {
                    const char * blk = W + (size_t)bi * 18;
                    const float d = fast_h2f(*(const uint16_t *)blk);
                    // Two aligned 16-bit loads: the block starts at an even
                    // offset (18*ib) and the code pair at blk+2+2*g.  Keep the
                    // loads 16-bit: widening them is only 4-byte aligned on
                    // odd blocks and broke the AOT image in the Q8_0 kernel.
                    const uint16_t word = *(const uint16_t *)(blk + 2 + 2 * (lane & 7));
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        const int code = (word >> (2 * (j & 3) + (j >= 4 ? 8 : 0))) & 3;
                        w[j] = d * (float)(code - 1);
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        w[j] = 0.f;
                    }
                }

                if constexpr (TB == 1) {
                    float4 x0(0.f), x1(0.f), u0(0.f), u1(0.f);
                    if (active && 8 * lane < vb) {
                        const float * xb = X + sb * 256 + 8 * lane;
                        x0 = *reinterpret_cast<const float4 *>(xb);
                        x1 = *reinterpret_cast<const float4 *>(xb + 4);
                        if (UP) {
                            const float * ub = UP + sb * 256 + 8 * lane;
                            u0 = *reinterpret_cast<const float4 *>(ub);
                            u1 = *reinterpret_cast<const float4 *>(ub + 4);
                        }
                    }
                    if (active) {
#pragma unroll
                        for (int j = 0; j < 4; j++) {
                            const float xv0 = UP ? silu_f(x0[j]) * u0[j] : x0[j];
                            const float xv1 = UP ? silu_f(x1[j]) * u1[j] : x1[j];
                            acc[0] = sycl::fma(w[j], xv0, acc[0]);
                            acc[0] = sycl::fma(w[j + 4], xv1, acc[0]);
                        }
                    }
                } else {
                    if (active) {
#pragma unroll
                        for (int j = 0; j < 8; j++) {
#pragma unroll
                            for (int t = 0; t < TB; t++) {
                                acc[t] = sycl::fma(w[j], xs[t * 256 + 8 * lane + j], acc[t]);
                            }
                        }
                    }
                    sycl::group_barrier(it.get_group());
                }
            }

            const sub_group sgg = it.get_sub_group();
#pragma unroll
            for (int t = 0; t < TB; t++) {
                const float v = sg_sum(acc[t], sgg);
                if (active && lane == 0) {
                    const size_t oidx = (size_t)t * sgd.out_stride + row_in_seg;
                    float o = v * ALPHA;
                    if (RES) {
                        o += RES[oidx];
                    }
                    OUT[oidx] = o;
                }
            }
        });
    });
}

} // namespace

void q2_0_gemv_launch(queue & q, const gemv_seg * segs, int n_segs, int total_rows, int TB, int nsb,
                      int n_tok_blocks) {
    (void)nsb; // Q2_0 rows are 64-value aligned; partial 256-superblocks are masked inside the kernel.
    const int n_tb = (TB > 1 && n_tok_blocks > 0) ? n_tok_blocks : 1;
    switch (TB) {
    case 1: q2_0_gemv_impl<1>(q, segs, n_segs, total_rows, n_tb); break;
    case 8: q2_0_gemv_impl<8>(q, segs, n_segs, total_rows, n_tb); break;
    case 16: q2_0_gemv_impl<16>(q, segs, n_segs, total_rows, n_tb); break;
    default: q2_0_gemv_impl<32>(q, segs, n_segs, total_rows, n_tb); break;
    }
}

} // namespace si
