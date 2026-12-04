// CPU mirrors of the inkling2v vision helpers in
// src/backend/gpu/kernels/inkling_vision.cpp.  The host reference forward
// (vision.cpp's encode_host_inkling) calls these, so the scalar test in
// tests/backend/cpu/kernels/test_cpu_inkling_units.cpp covers the same math
// the device kernel runs.
#include "common.h"

#include <cmath>

namespace si {

void cpu_inkling2v_rope(float * qkv, int qkv_stride, int n_tok, int n_head, int head_dim, int out_w, int merge,
                        float rope_base) {
    if (n_tok <= 0 || n_head <= 0 || head_dim < 4) {
        return;
    }
    const int half = head_dim / 2;
    const int n_pair = half / 2;
    const int m2 = merge * merge;
    const int e = n_head * head_dim;
    par(n_tok, [&](int t) {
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
        for (int h = 0; h < n_head; h++) {
            float * qrow = qkv + (size_t)t * qkv_stride + h * head_dim;
            float * krow = qrow + e;
            for (int j = 0; j < n_pair; j++) {
                const float tw = (float)pos_w * std::pow(rope_base, -2.0f * j / (float)half);
                const float th = (float)pos_h * std::pow(rope_base, -2.0f * j / (float)half);
                const float cw = std::cos(tw), sw = std::sin(tw);
                const float ch = std::cos(th), sh = std::sin(th);
                const float q0 = qrow[j], q1 = qrow[j + n_pair];
                qrow[j] = q0 * cw - q1 * sw;
                qrow[j + n_pair] = q0 * sw + q1 * cw;
                const float k0 = krow[j], k1 = krow[j + n_pair];
                krow[j] = k0 * cw - k1 * sw;
                krow[j + n_pair] = k0 * sw + k1 * cw;

                const int b = half + j;
                const float q2 = qrow[b], q3 = qrow[b + n_pair];
                qrow[b] = q2 * ch - q3 * sh;
                qrow[b + n_pair] = q2 * sh + q3 * ch;
                const float k2 = krow[b], k3 = krow[b + n_pair];
                krow[b] = k2 * ch - k3 * sh;
                krow[b + n_pair] = k2 * sh + k3 * ch;
            }
        }
    });
}

void cpu_inkling2v_scale_add(float * x, int x_stride, const float * y, int y_stride, const float * scale, int rows,
                             int cols) {
    if (rows <= 0 || cols <= 0) {
        return;
    }
    par(rows, [&](int r) {
        for (int i = 0; i < cols; i++) {
            x[(size_t)r * x_stride + i] += scale[i] * y[(size_t)r * y_stride + i];
        }
    });
}

} // namespace si
