// Device-vs-host validation for the inkling2v vision helpers
// (src/backend/gpu/kernels/inkling_vision.cpp): the axial 2D RoPE and the
// LayerScale residual add.  The host side is written here as a scalar oracle,
// independent of the CPU kernel tree.
//
// Needs a GPU (no model).  Registered with the other GPU kernel tests.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <sycl/sycl.hpp>

#include "kernels.h"

using namespace si;

static int g_checks = 0;
static int g_failures = 0;

static void ok(bool cond, const char * what) {
    g_checks++;
    if (!cond) {
        g_failures++;
        std::printf("  FAIL %s\n", what);
    }
}

static void ref_rope(float * qkv, int stride, int n_tok, int n_head, int hd, int out_w, int merge, float base) {
    const int half = hd / 2, npair = half / 2, e = n_head * hd, m2 = merge * merge;
    for (int t = 0; t < n_tok; t++) {
        int pw = 0, ph = 0;
        if (t > 0) {
            const int tt = t - 1, m = tt / m2, sub = tt % m2;
            pw = (m % out_w) * merge + sub % merge + 1;
            ph = (m / out_w) * merge + sub / merge + 1;
        }
        for (int h = 0; h < n_head; h++) {
            float * q = qkv + (size_t)t * stride + h * hd;
            float * k = q + e;
            for (int j = 0; j < npair; j++) {
                const double inv = std::pow((double)base, -2.0 * j / (double)half);
                const double tw = pw * inv, th = ph * inv;
                const double cw = std::cos(tw), sw = std::sin(tw), ch = std::cos(th), sh = std::sin(th);
                float a = q[j], b = q[j + npair];
                q[j] = (float)(a * cw - b * sw);
                q[j + npair] = (float)(a * sw + b * cw);
                a = k[j];
                b = k[j + npair];
                k[j] = (float)(a * cw - b * sw);
                k[j + npair] = (float)(a * sw + b * cw);
                a = q[half + j];
                b = q[half + j + npair];
                q[half + j] = (float)(a * ch - b * sh);
                q[half + j + npair] = (float)(a * sh + b * ch);
                a = k[half + j];
                b = k[half + j + npair];
                k[half + j] = (float)(a * ch - b * sh);
                k[half + j + npair] = (float)(a * sh + b * ch);
            }
        }
    }
}

static void test_rope(sycl::queue & q) {
    const int n_tok = 7, n_head = 2, hd = 8, out_w = 2, merge = 2;
    const int stride = 3 * n_head * hd;
    std::vector<float> h((size_t)n_tok * stride), exp;
    for (size_t i = 0; i < h.size(); i++) {
        h[i] = (float)((int)(i * 41 % 97) - 48) * 0.01f;
    }
    exp = h;
    ref_rope(exp.data(), stride, n_tok, n_head, hd, out_w, merge, 10000.0f);
    float * d = sycl::malloc_device<float>(h.size(), q);
    ok(d != nullptr, "rope malloc");
    q.memcpy(d, h.data(), h.size() * sizeof(float)).wait();
    inkling2v_rope_launch(q, d, stride, n_tok, n_head, hd, out_w, merge, 10000.0f);
    q.wait();
    std::vector<float> got(h.size());
    q.memcpy(got.data(), d, got.size() * sizeof(float)).wait();
    double maxd = 0, maxv = 0;
    for (size_t i = 0; i < got.size(); i++) {
        maxd = std::max(maxd, (double)std::fabs(got[i] - exp[i]));
        maxv = std::max(maxv, (double)std::fabs(exp[i]));
    }
    std::printf("  rope max|exp|=%.5f max|diff|=%.3e\n", maxv, maxd);
    ok(maxd <= 2e-5 * std::max(1.0, maxv), "rope matches scalar oracle");
    sycl::free(d, q);
}

static void test_scale_add(sycl::queue & q) {
    const int rows = 5, cols = 9;
    std::vector<float> hx((size_t)rows * 11), hy((size_t)rows * 7), scale(cols), exp;
    for (size_t i = 0; i < hx.size(); i++) {
        hx[i] = (float)((int)i % 13) * 0.5f;
    }
    for (size_t i = 0; i < hy.size(); i++) {
        hy[i] = (float)((int)i % 5) * -0.25f;
    }
    for (int i = 0; i < cols; i++) {
        scale[i] = 0.1f * (float)(i + 1);
    }
    exp = hx;
    for (int r = 0; r < rows; r++) {
        for (int i = 0; i < cols; i++) {
            exp[(size_t)r * 11 + i] += scale[i] * hy[(size_t)r * 7 + i];
        }
    }
    float * dx = sycl::malloc_device<float>(hx.size(), q);
    float * dy = sycl::malloc_device<float>(hy.size(), q);
    float * ds = sycl::malloc_device<float>(scale.size(), q);
    ok(dx && dy && ds, "scale malloc");
    q.memcpy(dx, hx.data(), hx.size() * sizeof(float));
    q.memcpy(dy, hy.data(), hy.size() * sizeof(float));
    q.memcpy(ds, scale.data(), scale.size() * sizeof(float));
    inkling2v_scale_add_launch(q, dx, 11, dy, 7, ds, rows, cols);
    q.wait();
    std::vector<float> got(hx.size());
    q.memcpy(got.data(), dx, got.size() * sizeof(float)).wait();
    double maxd = 0;
    for (size_t i = 0; i < got.size(); i++) {
        maxd = std::max(maxd, (double)std::fabs(got[i] - exp[i]));
    }
    std::printf("  scale_add max|diff|=%.3e\n", maxd);
    ok(maxd <= 1e-6, "scale_add matches scalar oracle");
    sycl::free(dx, q);
    sycl::free(dy, q);
    sycl::free(ds, q);
}

int main() {
    try {
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        test_rope(q);
        test_scale_add(q);
        std::printf("\ninkling2v ops: %d checks, %d failures\n", g_checks, g_failures);
        return g_failures ? 1 : 0;
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "fatal: %s\n", ex.what());
        return 2;
    }
}
