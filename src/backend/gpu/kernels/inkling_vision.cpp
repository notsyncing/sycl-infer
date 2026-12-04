// ---------------------------------------------------------------------------
// Inkling-2-Vision ("inkling2v") helpers that no existing vision kernel can
// express: the axial 2D RoPE and the per-channel LayerScale residual add.
//
// Everything else in that tower reuses the shared vit_* kernels (the patch
// GEMM, LayerNorm, the fused q/k/v linear, erf GELU, bidirectional attention
// and the projector).  See src/mm/vision.cpp for the forward.
// ---------------------------------------------------------------------------
#include "kernels.h"

#include "common/rope.h"

namespace si {

using namespace sycl;

// Token 0 is the CLS (pos_w = pos_h = 0); token t >= 1 is a patch in the
// tower's merged order.  The first head_dim/2 dims use pos_w and the second
// half pos_h, each as a GPT-NeoX rope over n_dims = head_dim/2 (pairs
// (j, j+n_dims/2)), matching llama.cpp's two ggml_rope_ext calls with
// n_dims = n_dim/2 and the second call offset by n_dim/2.
void inkling2v_rope_launch(queue & q, float * qkv, int qkv_stride, int n_tok, int n_head, int head_dim, int out_w,
                           int merge, float rope_base) {
    if (n_tok <= 0 || n_head <= 0 || head_dim < 4) {
        return;
    }
    const int half = head_dim / 2; // dims per axis
    const int n_pair = half / 2;   // rotated pairs per axis
    const int m2 = merge * merge;
    const float log2b = sycl::log2(rope_base);
    const int total = n_tok * n_head * n_pair;
    const int e = n_head * head_dim;
    q.parallel_for(sycl::range<1>((size_t)total), [=](id<1> it) {
        const int pair = it[0] % n_pair;
        const int h = (it[0] / n_pair) % n_head;
        const int t = it[0] / (n_pair * n_head);
        int pos_w = 0, pos_h = 0;
        if (t > 0) {
            const int tt = t - 1;
            const int m = tt / m2;
            const int sub = tt % m2;
            const int my = out_w > 0 ? m / out_w : 0;
            const int mx = out_w > 0 ? m % out_w : 0;
            pos_w = mx * merge + sub % merge + 1;
            pos_h = my * merge + sub / merge + 1;
        }
        float * qrow = qkv + (size_t)t * qkv_stride + h * head_dim;
        float * krow = qrow + e;
        // first half: pos_w; second half: pos_h (offset by `half`)
        const float tw = rope_theta((float)pos_w, pair, half, log2b);
        const float th = rope_theta((float)pos_h, pair, half, log2b);
        const float cw = sycl::cos(tw), sw = sycl::sin(tw);
        const float ch = sycl::cos(th), sh = sycl::sin(th);
        {
            const float q0 = qrow[pair], q1 = qrow[pair + n_pair];
            qrow[pair] = q0 * cw - q1 * sw;
            qrow[pair + n_pair] = q0 * sw + q1 * cw;
            const float k0 = krow[pair], k1 = krow[pair + n_pair];
            krow[pair] = k0 * cw - k1 * sw;
            krow[pair + n_pair] = k0 * sw + k1 * cw;
        }
        {
            const int base = half;
            const float q0 = qrow[base + pair], q1 = qrow[base + pair + n_pair];
            qrow[base + pair] = q0 * ch - q1 * sh;
            qrow[base + pair + n_pair] = q0 * sh + q1 * ch;
            const float k0 = krow[base + pair], k1 = krow[base + pair + n_pair];
            krow[base + pair] = k0 * ch - k1 * sh;
            krow[base + pair + n_pair] = k0 * sh + k1 * ch;
        }
    });
}

void inkling2v_scale_add_launch(queue & q, float * x, int x_stride, const float * y, int y_stride,
                                const float * scale, int rows, int cols) {
    if (rows <= 0 || cols <= 0) {
        return;
    }
    q.parallel_for(sycl::range<2>((size_t)rows, (size_t)cols), [=](id<2> i) {
        const size_t xi = (size_t)i[0] * x_stride + i[1];
        x[xi] += scale[i[1]] * y[(size_t)i[0] * y_stride + i[1]];
    });
}

} // namespace si
