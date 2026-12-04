// Hermetic unit tests for the inkling2v CPU vision helpers
// (src/backend/cpu/kernels/inkling_vision.cpp).  These are the scalar twins of
// the GPU kernels in src/backend/gpu/kernels/inkling_vision.cpp; the host
// reference forward calls them, so a failure here is a real numeric bug and
// not a GPU-only drift.
//
// No GGUF and no GPU.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "cpu_types.h"

using namespace si;

static int g_fail = 0;

static void fail(const char * name, const char * what) {
    std::printf("%-28s FAIL (%s)\n", name, what);
    g_fail++;
}

static void check_f32(const char * name, const std::vector<float> & got, const std::vector<float> & exp, double tol) {
    if (got.size() != exp.size()) {
        fail(name, "size");
        return;
    }
    double maxd = 0, maxv = 0;
    for (size_t i = 0; i < got.size(); i++) {
        maxd = std::max(maxd, (double)std::fabs(got[i] - exp[i]));
        maxv = std::max(maxv, (double)std::fabs(exp[i]));
    }
    const bool ok = maxd <= tol * std::max(1.0, maxv);
    std::printf("%-28s n=%-6zu max|exp|=%.5f max|diff|=%.3e %s\n", name, got.size(), maxv, maxd, ok ? "OK" : "FAIL");
    if (!ok) {
        g_fail++;
    }
}

// Independent scalar reference for the axial rope: token 0 is CLS, patches are
// merged-order and 1-indexed, first head_dim/2 dims use pos_w and the second
// half pos_h, each with GPT-NeoX pairs.
static void ref_rope(float * qkv, int qkv_stride, int n_tok, int n_head, int head_dim, int out_w, int merge,
                     float rope_base) {
    const int half = head_dim / 2;
    const int npair = half / 2;
    const int e = n_head * head_dim;
    const int m2 = merge * merge;
    for (int t = 0; t < n_tok; t++) {
        int pw = 0, ph = 0;
        if (t > 0) {
            const int tt = t - 1;
            const int m = tt / m2;
            const int sub = tt % m2;
            pw = (m % out_w) * merge + sub % merge + 1;
            ph = (m / out_w) * merge + sub / merge + 1;
        }
        float * qbase = qkv + (size_t)t * qkv_stride;
        for (int h = 0; h < n_head; h++) {
            float * q = qbase + h * head_dim;
            float * k = q + e;
            for (int j = 0; j < npair; j++) {
                const double inv = std::pow((double)rope_base, -2.0 * j / (double)half);
                const double tw = pw * inv, th = ph * inv;
                const double cw = std::cos(tw), sw = std::sin(tw);
                const double ch = std::cos(th), sh = std::sin(th);
                float q0 = q[j], q1 = q[j + npair];
                q[j] = (float)(q0 * cw - q1 * sw);
                q[j + npair] = (float)(q0 * sw + q1 * cw);
                float k0 = k[j], k1 = k[j + npair];
                k[j] = (float)(k0 * cw - k1 * sw);
                k[j + npair] = (float)(k0 * sw + k1 * cw);
                q0 = q[half + j];
                q1 = q[half + j + npair];
                q[half + j] = (float)(q0 * ch - q1 * sh);
                q[half + j + npair] = (float)(q0 * sh + q1 * ch);
                k0 = k[half + j];
                k1 = k[half + j + npair];
                k[half + j] = (float)(k0 * ch - k1 * sh);
                k[half + j + npair] = (float)(k0 * sh + k1 * ch);
            }
        }
    }
}

int main() {
    // ---- rope: 1 CLS + 4 patches, 2x2 merge, 2 heads x 8 dims ---------------
    {
        const int n_tok = 5, n_head = 2, hd = 8, out_w = 2, merge = 2;
        const int stride = 3 * n_head * hd;
        std::vector<float> got((size_t)n_tok * stride), exp;
        for (size_t i = 0; i < got.size(); i++) {
            got[i] = (float)((int)(i * 37 % 100) - 50) * 0.01f;
        }
        exp = got;
        ref_rope(exp.data(), stride, n_tok, n_head, hd, out_w, merge, 10000.0f);
        cpu_inkling2v_rope(got.data(), stride, n_tok, n_head, hd, out_w, merge, 10000.0f);
        check_f32("inkling2v_rope", got, exp, 2e-5);

        // the CLS token (position 0) must be untouched
        bool cls_ok = true;
        for (int i = 0; i < stride; i++) {
            const float v = (float)((int)((size_t)i * 37 % 100) - 50) * 0.01f;
            if (got[(size_t)i] != v) {
                cls_ok = false;
            }
        }
        std::printf("%-28s %s\n", "inkling2v_rope CLS", cls_ok ? "OK" : "FAIL");
        if (!cls_ok) {
            g_fail++;
        }
    }

    // ---- scale_add ---------------------------------------------------------
    {
        const int rows = 3, cols = 5;
        std::vector<float> x((size_t)rows * 7), y((size_t)rows * 6), scale(cols), exp;
        for (size_t i = 0; i < x.size(); i++) {
            x[i] = (float)((int)i % 11) * 0.5f;
        }
        for (size_t i = 0; i < y.size(); i++) {
            y[i] = (float)((int)i % 7) * -0.25f;
        }
        for (int i = 0; i < cols; i++) {
            scale[i] = 0.1f * (float)(i + 1);
        }
        exp = x;
        for (int r = 0; r < rows; r++) {
            for (int i = 0; i < cols; i++) {
                exp[(size_t)r * 7 + i] += scale[i] * y[(size_t)r * 6 + i];
            }
        }
        cpu_inkling2v_scale_add(x.data(), 7, y.data(), 6, scale.data(), rows, cols);
        check_f32("inkling2v_scale_add", x, exp, 1e-6);
    }

    std::printf("\ninkling2v cpu helpers: %s\n", g_fail ? "FAIL" : "OK");
    return g_fail ? 1 : 0;
}
