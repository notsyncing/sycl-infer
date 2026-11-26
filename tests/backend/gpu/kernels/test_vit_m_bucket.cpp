// Bit-exactness of the PF_VIT_M_BUCKET padding ladder for the vision oneDNN
// int8 linears.  The shipped path quantizes/gemms exactly M rows; the bucketed
// path pads to B rows with a zero tail, runs the same GEMM at M=B, and copies
// only the M real rows back.  If oneDNN's per-row result is invariant to M the
// two must agree bit-for-bit - no tolerance, no "close enough".
//
// Model-free: one synthetic f32 weight registered on a local dnnl_gemm, an
// in-order GPU queue, and a fixed hash seed.  GPU-only (no GGUF, no engine).
#include "dnnl_gemm.h"
#include "gguf.h"
#include "kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include <sycl/sycl.hpp>

using namespace si;
using namespace sycl;

static int g_fail = 0;

static void fail(const char * name, const char * what) {
    std::printf("%-46s FAIL (%s)\n", name, what);
    g_fail++;
}

static float rnd(int i) {
    const unsigned h = (unsigned)(i * 2654435761u + 1013904223u);
    return ((float)((h >> 8) & 0xffff) / 32768.0f - 1.0f);
}

static void check_exact(const char * name, const std::vector<float> & got, const std::vector<float> & exp) {
    if (got.size() != exp.size()) {
        fail(name, "size");
        return;
    }
    size_t mism = 0;
    double maxd = 0, maxv = 0;
    for (size_t i = 0; i < got.size(); i++) {
        if (got[i] != exp[i]) {
            mism++;
            maxd = std::max(maxd, (double)std::fabs(got[i] - exp[i]));
        }
        maxv = std::max(maxv, (double)std::fabs(exp[i]));
    }
    std::printf("%-46s n=%-6zu max|exp|=%.5f max|diff|=%.3e mismatch=%zu %s\n", name, got.size(), maxv, maxd, mism,
                mism ? "FAIL" : "OK");
    if (mism) {
        g_fail++;
    }
}

template <typename T> static T * dev(queue & q, size_t n) {
    return malloc_device<T>(n, q);
}
template <typename T> static void up(queue & q, T * d, const std::vector<T> & h) {
    q.memcpy(d, h.data(), h.size() * sizeof(T)).wait();
}
template <typename T> static void down(queue & q, std::vector<T> & h, const T * d) {
    q.memcpy(h.data(), d, h.size() * sizeof(T)).wait();
}

// One (T, residual, alpha, out_stride) cell.  `out` is sized to exactly T rows
// in both arms, exactly as in vision_model::linear_dnnl; the padded arm keeps
// its B rows in separate scratch.
static void run_case(queue & q, dnnl_gemm & G, const void * key, int K, int N, int B, int T, bool with_res,
                     float alpha, int out_stride, int seed) {
    char name[128];
    std::snprintf(name, sizeof(name), "T=%d res=%d alpha=%.1f stride=%d", T, with_res ? 1 : 0, alpha, out_stride);

    const size_t x_n = (size_t)T * K;
    const size_t o_n = (size_t)T * out_stride;
    std::vector<float> xh(x_n), rh(with_res ? o_n : 0);
    for (size_t i = 0; i < x_n; i++) {
        xh[i] = rnd((int)i + seed * 1000);
    }
    for (size_t i = 0; i < rh.size(); i++) {
        rh[i] = 0.5f * rnd((int)i + seed * 1000 + 50000);
    }
    const float guard = 12345.0f;
    std::vector<float> outb(o_n, guard), exp(o_n), got(o_n);

    float * dx = dev<float>(q, x_n);
    float * dr = with_res ? dev<float>(q, o_n) : nullptr;
    float * dob = dev<float>(q, o_n);
    float * dpx = dev<float>(q, (size_t)B * K);
    float * dpo = dev<float>(q, (size_t)B * out_stride);
    float * dpr = with_res ? dev<float>(q, (size_t)B * out_stride) : nullptr;
    if (!dx || !dob || !dpx || !dpo || (with_res && (!dr || !dpr))) {
        fail(name, "allocation");
        goto done;
    }
    up(q, dx, xh);
    if (dr) {
        up(q, dr, rh);
    }
    up(q, dob, outb);

    // Baseline, the current shipped path: M = T exactly.
    {
        const act_view v = G.quantize(dx, nullptr, K, K, T, K, false);
        if (!v.valid() || !G.gemm(v, key, dr, alpha, T, K, dob, out_stride)) {
            fail(name, "baseline quantize/gemm");
            goto done;
        }
        down(q, exp, dob);
    }

    // Bucketed path: zero-filled tail in scratch, M = B, copy back T rows only.
    up(q, dob, outb);
    vit_copy_launch(q, dx, K, dpx, K, T, K);
    for (int r = T; r < B; r++) {
        q.memset(dpx + (size_t)r * K, 0, (size_t)K * sizeof(float));
    }
    if (dr) {
        vit_copy_launch(q, dr, out_stride, dpr, out_stride, T, N);
        for (int r = T; r < B; r++) {
            q.memset(dpr + (size_t)r * out_stride, 0, (size_t)N * sizeof(float));
        }
    }
    {
        const act_view v = G.quantize(dpx, nullptr, K, K, B, K, false);
        if (!v.valid() || !G.gemm(v, key, dr ? dpr : nullptr, alpha, B, K, dpo, out_stride)) {
            fail(name, "padded quantize/gemm");
            goto done;
        }
    }
    vit_copy_launch(q, dpo, out_stride, dob, out_stride, T, N);
    down(q, got, dob);
    // The whole T*out_stride buffer is compared: value AND size, including the
    // guard rows past T and the guard columns past N that neither arm writes.
    check_exact(name, got, exp);

done:
    if (dx) {
        sycl::free(dx, q);
    }
    if (dr) {
        sycl::free(dr, q);
    }
    if (dob) {
        sycl::free(dob, q);
    }
    if (dpx) {
        sycl::free(dpx, q);
    }
    if (dpo) {
        sycl::free(dpo, q);
    }
    if (dpr) {
        sycl::free(dpr, q);
    }
}

int main() {
    queue q{gpu_selector_v, property::queue::in_order{}};
    std::printf("device: %s\n", q.get_device().get_info<info::device::name>().c_str());

    const int K = 1280, N = 1280, B = 64; // K % 32 == 0, one bucket above 37
    std::vector<float> w((size_t)N * K);
    for (size_t i = 0; i < w.size(); i++) {
        w[i] = 0.125f * rnd((int)i + 777);
    }
    dnnl_gemm G(q);
    const void * key = w.data();
    if (!G.add_weight(key, w.data(), GGML_TYPE_F32, K, N, /*eager=*/false)) {
        fail("f32 weight registration", "add_weight returned false");
        return 1;
    }

    int seed = 0;
    for (int T : {17, 19, 37}) {
        run_case(q, G, key, K, N, B, T, /*res=*/false, 1.f, N, seed++);
        run_case(q, G, key, K, N, B, T, /*res=*/true, 0.5f, N, seed++);
        run_case(q, G, key, K, N, B, T, /*res=*/true, 0.5f, N + 37, seed++);
    }
    std::printf("test_vit_m_bucket: %d failure(s)\n", g_fail);
    return g_fail ? 1 : 0;
}
