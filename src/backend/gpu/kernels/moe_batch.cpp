// Batched u4 expert gate/up support kernels: pack the CSR pair rows into the
// padded [B][M] batched oneDNN layout (activation int8, per-32 scales and the
// f16 offset-correction source) and copy the bank's per-expert step/off planes
// into the contiguous batched scale layout; scatter the f32 [B][M][2N] GEMM
// output back to pair rows with silu(gate)*up.
#include "kernels.h"

#include "kernel_utils.h"

namespace si {

using namespace sycl;
using namespace si::kd;

bool moe_batch_pack_launch(sycl::queue & q, const uint8_t * bank, size_t plane_bytes, const int8_t * xq,
                           const uint16_t * asa, const float * xs, const int32_t * off, const int32_t * pair,
                           int n_expert, int top_k, int K, int N, int M, int8_t * src, uint16_t * ssc,
                           uint16_t * xsr, uint16_t * wsc, uint16_t * woff) {
    if (!bank || !xq || !asa || !xs || !off || !pair || !src || !ssc || !xsr || !wsc || !woff || n_expert <= 0
        || M <= 0 || K <= 0 || N <= 0 || K % 32 != 0) {
        return false;
    }
    const int N2 = 2 * N;
    const int ng = K / 32;
    // fused bank plane: [2N][K/2] = [N2][K/2] value bytes, then [ng][2N]
    // f16 step and off planes (2 bytes each).
    const size_t sc_bytes = (size_t)N2 * (size_t)(K / 2);
    const size_t off_bytes = sc_bytes + (size_t)ng * (size_t)N2 * 2;
    // copy bank's [ng][N2] step + off planes to contiguous [B][ng][N2]
    q.parallel_for(range<2>((size_t)n_expert, (size_t)ng * (size_t)N2), [=](sycl::id<2> i) {
        const int e = (int)i[0];
        const size_t idx = (size_t)i[1];
        const uint8_t * bp = bank + (size_t)e * plane_bytes;
        const uint16_t * scp = reinterpret_cast<const uint16_t *>(bp + sc_bytes);
        const uint16_t * ofp = reinterpret_cast<const uint16_t *>(bp + off_bytes);
        wsc[(size_t)e * (size_t)ng * (size_t)N2 + idx] = scp[idx];
        woff[(size_t)e * (size_t)ng * (size_t)N2 + idx] = ofp[idx];
    });
    q.parallel_for(nd_range<1>((size_t)n_expert * (size_t)M * 256, 256), [=](sycl::nd_item<1> it) {
        const int row = (int)it.get_group(0);
        const int e = row / M;
        const int r = row % M;
        const int tid = (int)it.get_local_id(0);
        const int p0 = off[e];
        const int pe = off[e + 1] - p0;
        int8_t * drow = src + (size_t)row * K;
        uint16_t * srow = ssc + (size_t)row * ng;
        uint16_t * xrow = xsr + (size_t)row * ng;
        if (r < pe) {
            const int pid = pair[p0 + r];
            const int tok = top_k > 0 ? pid / top_k : pid;
            const int8_t * srcrow = xq + (size_t)tok * K;
            for (int i = tid; i < K; i += 256) {
                drow[i] = srcrow[i];
            }
            for (int g = tid; g < ng; g += 256) {
                const uint16_t ab = asa[(size_t)tok * ng + g];
                srow[g] = ab;
                sycl::half h;
                __builtin_memcpy(&h, &ab, sizeof(h));
                const float scf = (float)h;
                const sycl::half o((float)xs[(size_t)tok * ng + g] * scf);
                uint16_t ob;
                __builtin_memcpy(&ob, &o, sizeof(ob));
                xrow[g] = ob;
            }
        } else {
            for (int i = tid; i < K; i += 256) {
                drow[i] = 0;
            }
            for (int g = tid; g < ng; g += 256) {
                srow[g] = 0;
                xrow[g] = 0;
            }
        }
    });
    return true;
}

void moe_batch_scatter_launch(sycl::queue & q, const float * dst, const int32_t * off, const int32_t * pair,
                              int n_expert, int M, int N, float * h, int h_stride) {
    if (!dst || !off || !pair || !h || n_expert <= 0 || M <= 0 || N <= 0 || h_stride < N) {
        return;
    }
    const int N2 = 2 * N;
    q.parallel_for(nd_range<1>((size_t)n_expert * (size_t)M * 256, 256), [=](sycl::nd_item<1> it) {
        const int row = (int)it.get_group(0);
        const int e = row / M;
        const int r = row % M;
        const int tid = (int)it.get_local_id(0);
        const int p0 = off[e];
        const int pe = off[e + 1] - p0;
        if (r >= pe) {
            return;
        }
        const int pid = pair[p0 + r];
        const float * g = dst + (size_t)row * (size_t)N2;
        const float * u = g + N;
        float * o = h + (size_t)pid * (size_t)h_stride;
        for (int c = tid; c < N; c += 256) {
            o[c] = silu_f(g[c]) * u[c];
        }
    });
}

} // namespace si
