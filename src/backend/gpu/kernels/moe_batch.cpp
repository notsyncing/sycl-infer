// Batched u4 expert gate/up support kernels for the skew-robust bucketed
// oneDNN path: copy the bank's per-expert value/step planes into the batched
// reordered layout, pack the padded [B][M] activation rows (int8, per-32
// scales, f16 correction source, pair-id map), and run the fused f16 offset
// correction + silu(gate)*up epilogue straight from the bank's off plane.
#include "kernels.h"

#include "kernel_utils.h"

namespace si {

using namespace sycl;
using namespace si::kd;

static inline float batch_f16(uint16_t b) {
    sycl::half h;
    __builtin_memcpy((void *)&h, &b, sizeof(h));
    return (float)h;
}

bool moe_batch_copy_launch(sycl::queue & q, const uint8_t * bank, size_t plane_bytes,
                           const int32_t * meta_e, const int32_t * meta_count, const int32_t * off,
                           int B, int K, int N2, uint8_t * wvals, uint16_t * wsc) {
    if (!bank || !wsc || B <= 0 || K <= 0 || N2 <= 0 || (K % 32) != 0 || plane_bytes == 0) {
        return false;
    }
    const int ng = K / 32;
    const size_t vb = (size_t)N2 * (size_t)(K / 2);
    const size_t step_bytes = (size_t)ng * (size_t)N2 * 2;
    if (plane_bytes < vb + 2 * step_bytes) {
        return false;
    }
    const bool fast = (vb & 15) == 0 && (step_bytes & 15) == 0 && (plane_bytes & 15) == 0
                      && ((reinterpret_cast<uintptr_t>(bank) | reinterpret_cast<uintptr_t>(wsc)
                           | reinterpret_cast<uintptr_t>(wvals)) & 15) == 0;
    if (fast) {
        // One work-item per 16-byte chunk across the whole batch item, so a
        // small heavy group (B=4..16) still fills the GPU.
        const size_t n4v = vb / 16;
        const size_t n4s = step_bytes / 16;
        const size_t chunks = wvals ? (n4v + n4s) : n4s;
        const size_t blocks = (chunks + 255) / 256;
        if (blocks > 0) {
            q.parallel_for(nd_range<2>(range<2>((size_t)B, blocks * 256), range<2>(1, 256)),
                           [=](nd_item<2> it) {
                const int j = (int)it.get_group(0);
                const int blk = (int)it.get_group(1);
                const int tid = (int)it.get_local_id(1);
                const int e = meta_e ? meta_e[j] : j;
                if (e < 0) return;
                if (meta_count && meta_count[j] <= 0) return;
                if (!meta_e && off && off[e + 1] == off[e]) return;
                const size_t idx = (size_t)blk * 256 + (size_t)tid;
                if (idx >= chunks) return;
                const uint8_t * sp = bank + (size_t)e * plane_bytes;
                if (wvals) {
                    if (idx < n4v) {
                        reinterpret_cast<uint4 *>(wvals + (size_t)j * vb)[idx] =
                            reinterpret_cast<const uint4 *>(sp)[idx];
                    } else {
                        reinterpret_cast<uint4 *>(reinterpret_cast<uint8_t *>(wsc) + (size_t)j * step_bytes)[idx - n4v] =
                            reinterpret_cast<const uint4 *>(sp + vb)[idx - n4v];
                    }
                } else {
                    reinterpret_cast<uint4 *>(reinterpret_cast<uint8_t *>(wsc) + (size_t)j * step_bytes)[idx] =
                        reinterpret_cast<const uint4 *>(sp + vb)[idx];
                }
            });
        }
        return true;
    }
    // Scalar fallback for unaligned/small unit-test geometries.
    q.parallel_for(nd_range<1>((size_t)B * 256, 256), [=](nd_item<1> it) {
        const int j = (int)it.get_group(0);
        const int tid = (int)it.get_local_id(0);
        const int e = meta_e ? meta_e[j] : j;
        if (e < 0) return;
        if (meta_count && meta_count[j] <= 0) return;
        if (!meta_e && off && off[e + 1] == off[e]) return;
        const uint8_t * sp = bank + (size_t)e * plane_bytes;
        if (wvals) {
            uint8_t * dp = wvals + (size_t)j * vb;
            for (size_t i = (size_t)tid; i < vb; i += 256) dp[i] = sp[i];
        }
        uint8_t * ds = reinterpret_cast<uint8_t *>(wsc) + (size_t)j * step_bytes;
        for (size_t i = (size_t)tid; i < step_bytes; i += 256) ds[i] = sp[vb + i];
    });
    return true;
}

bool moe_batch_pack_launch(sycl::queue & q, const int8_t * xq, const uint16_t * asa, const float * xs,
                           const int32_t * off, const int32_t * pair, const int32_t * meta_start,
                           const int32_t * meta_count, int B, int M, int K, int top_k, int8_t * src,
                           uint16_t * ssc, uint16_t * xsr, int32_t * prow) {
    if (!xq || !asa || !xs || !pair || !src || !ssc || !xsr || !prow || B <= 0 || M <= 0 || K <= 0
        || top_k <= 0 || (K % 32) != 0 || (!meta_start && !off)) {
        return false;
    }
    const int ng = K / 32;
    const bool k_vec = (K & 15) == 0 && ((reinterpret_cast<uintptr_t>(xq) | reinterpret_cast<uintptr_t>(src)) & 15) == 0;
    q.parallel_for(nd_range<1>((size_t)B * (size_t)M * 256, 256), [=](nd_item<1> it) {
        const int row = (int)it.get_group(0);
        const int b = row / M;
        const int r = row - b * M;
        const int tid = (int)it.get_local_id(0);
        int start = 0, count = 0;
        if (meta_start) {
            start = meta_start[b];
            count = meta_count ? meta_count[b] : 0;
        } else {
            start = off[b];
            const int pe = off[b + 1] - start;
            count = pe < M ? pe : M;
        }
        if (start < 0 || count < 0) {
            count = 0;
        }
        int8_t * drow = src + (size_t)row * (size_t)K;
        uint16_t * srow = ssc + (size_t)row * (size_t)ng;
        uint16_t * xrow = xsr + (size_t)row * (size_t)ng;
        if (r < count) {
            const int pid = pair[start + r];
            const int tok = pid / top_k;
            const int8_t * srcrow = xq + (size_t)tok * (size_t)K;
            if (k_vec) {
                const uint4 * s4 = reinterpret_cast<const uint4 *>(srcrow);
                uint4 * d4 = reinterpret_cast<uint4 *>(drow);
                const int n4 = K / 16;
                for (int i = tid; i < n4; i += 256) {
                    d4[i] = s4[i];
                }
            } else {
                for (int i = tid; i < K; i += 256) {
                    drow[i] = srcrow[i];
                }
            }
            for (int g = tid; g < ng; g += 256) {
                const uint16_t ab = asa[(size_t)tok * (size_t)ng + (size_t)g];
                srow[g] = ab;
                sycl::half h;
                __builtin_memcpy((void *)&h, &ab, sizeof(h));
                const float s = (float)h;
                const sycl::half o((float)xs[(size_t)tok * (size_t)ng + (size_t)g] * s);
                uint16_t ob;
                __builtin_memcpy((void *)&ob, &o, sizeof(ob));
                xrow[g] = ob;
            }
            if (tid == 0) {
                prow[row] = pid;
            }
        } else {
            // Padded rows are skipped by the epilogue and oneDNN rows are
            // independent: only the pair map must say -1.  The pool scratch is
            // zero-initialised once at allocation.
            if (tid == 0) {
                prow[row] = -1;
            }
        }
    });
    return true;
}

bool moe_batch_epilogue_launch(sycl::queue & q, const float * dst, const uint16_t * xsr,
                               const uint8_t * bank, size_t plane_bytes, const int32_t * meta_e,
                               const int32_t * prow, int B, int M, int K, int N, float * h,
                               int h_stride) {
    if (!dst || !xsr || !bank || !prow || !h || B <= 0 || M <= 0 || K <= 0 || N <= 0 || h_stride < N
        || (K % 32) != 0) {
        return false;
    }
    const int ng = K / 32;
    const int N2 = 2 * N;
    const size_t vb = (size_t)N2 * (size_t)(K / 2);
    const size_t step_bytes = (size_t)ng * (size_t)N2 * 2;
    const size_t off_offset = vb + step_bytes;
    if (plane_bytes < off_offset + step_bytes) {
        return false;
    }
    // One work-group per (batch item, column tile): stages the gate+up off
    // tile as f16 in SLM once, then walks active rows 16 at a time (8 warps x
    // 4 rows).  Each warp handles 4 rows x 64 columns (lane tx -> columns tx
    // and tx+32), so the 4 SLM weight loads per g are reused across 4 rows
    // (16 accumulators).
    constexpr int CB = 64;
    constexpr int RPER = 4;
    constexpr int RSTEP = 8 * RPER;
    constexpr int WG = 256;
    const size_t slm_words = (size_t)ng * 2 * (size_t)CB;
    if (slm_words * 2 > 49152) {
        return false;
    }
    const int ncol = (N + CB - 1) / CB;
    const size_t n_groups = (size_t)B * (size_t)ncol;
    q.submit([&](handler & hnd) {
        local_accessor<uint16_t, 1> sw((size_t)ng * 2 * (size_t)CB, hnd);
        hnd.parallel_for(nd_range<1>(n_groups * WG, WG), [=](nd_item<1> it) {
            const int gid = (int)it.get_group(0);
            const int b = gid / ncol;
            const int ct = gid - b * ncol;
            const int n0 = ct * CB;
            const int tid = (int)it.get_local_id(0);
            const int e = meta_e ? meta_e[b] : b;
            const size_t rowbase = (size_t)b * (size_t)M;
            if (e < 0 || prow[rowbase] < 0) {
                return;
            }
            const uint16_t * woff =
                reinterpret_cast<const uint16_t *>(bank + (size_t)e * plane_bytes + off_offset);
            const int tile = 2 * CB;
            for (int idx = tid; idx < ng * tile; idx += WG) {
                const int g = idx / tile;
                const int rem = idx - g * tile;
                const int side = rem / CB;
                const int c = rem - side * CB;
                uint16_t v = 0;
                if (n0 + c < N) {
                    v = woff[(size_t)g * (size_t)N2 + (size_t)(n0 + c + side * N)];
                }
                sw[idx] = v;
            }
            sycl::group_barrier(it.get_group());
            const int tx = tid % 32;
            const int ty = tid / 32;
            const int col0 = n0 + tx;
            const int col1 = n0 + tx + 32;
            const bool c0ok = col0 < N;
            const bool c1ok = col1 < N;
            for (int r0 = 0; r0 < M; r0 += RSTEP) {
                if (prow[rowbase + (size_t)r0] < 0) {
                    break;
                }
                int pids[RPER];
                int rows[RPER];
                bool any = false;
                for (int i = 0; i < RPER; i++) {
                    const int rr = r0 + ty * RPER + i;
                    rows[i] = rr;
                    pids[i] = (rr < M) ? prow[rowbase + (size_t)rr] : -1;
                    any = any || (pids[i] >= 0);
                }
                if (!any) continue;
                float g0[RPER], g1[RPER], u0[RPER], u1[RPER];
                for (int i = 0; i < RPER; i++) {
                    g0[i] = g1[i] = u0[i] = u1[i] = 0.f;
                    if (pids[i] >= 0) {
                        const size_t db = (rowbase + (size_t)rows[i]) * (size_t)N2;
                        if (c0ok) {
                            g0[i] = dst[db + (size_t)col0];
                            u0[i] = dst[db + (size_t)N + (size_t)col0];
                        }
                        if (c1ok) {
                            g1[i] = dst[db + (size_t)col1];
                            u1[i] = dst[db + (size_t)N + (size_t)col1];
                        }
                    }
                }
                for (int g = 0; g < ng; g++) {
                    const size_t wb = (size_t)g * (size_t)tile;
                    const float wg0 = batch_f16(sw[wb + (size_t)tx]);
                    const float wg1 = batch_f16(sw[wb + (size_t)tx + 32]);
                    const float wu0 = batch_f16(sw[wb + (size_t)CB + (size_t)tx]);
                    const float wu1 = batch_f16(sw[wb + (size_t)CB + (size_t)tx + 32]);
                    for (int i = 0; i < RPER; i++) {
                        const int rr = rows[i];
                        const int row = (rr < M) ? rr : 0;
                        const float x = batch_f16(xsr[(rowbase + (size_t)row) * (size_t)ng + (size_t)g]);
                        g0[i] += x * wg0;
                        g1[i] += x * wg1;
                        u0[i] += x * wu0;
                        u1[i] += x * wu1;
                    }
                }
                for (int i = 0; i < RPER; i++) {
                    if (pids[i] < 0) continue;
                    const size_t ob = (size_t)pids[i] * (size_t)h_stride + (size_t)col0;
                    if (c0ok) h[ob] = silu_f(g0[i]) * u0[i];
                    if (c1ok) h[ob + 32] = silu_f(g1[i]) * u1[i];
                }
            }
        });
    });
    return true;
}

} // namespace si
