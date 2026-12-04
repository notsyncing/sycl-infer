#include <sycl/sycl.hpp>
#include <cmath>
#include <cstdio>
#include <vector>
#include "kernels.h"
#include "backend/dnnl_gemm.h"

using namespace si;

static float rnd(int i) {
    unsigned h = (unsigned)(i * 2654435761u + 1013904223u);
    return ((float)((h >> 8) & 0xffff) / 32768.0f - 1.0f) * 0.5f;
}

int main() {
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
    dnnl_gemm D(q);
    dnnl_register_queue(q, &D);
    const int T = 2, nh = 3, nkv = 1, hd = 128, nrel = 4, extent = 8, window = 8, full = 0, cap = 9, pos0 = 0,
              nvalid = 2;
    std::vector<float> qb(T * nh * hd), rel(T * nh * nrel), bias(extent * nrel), sink(T * nh);
    std::vector<sycl::half> ks(cap * nkv * hd), vs(cap * nkv * hd);
    for (int i = 0; i < T * nh * hd; i++) qb[i] = rnd(i + 1);
    for (int i = 0; i < T * nh * nrel; i++) rel[i] = rnd(i + 500);
    for (int i = 0; i < extent * nrel; i++) bias[i] = rnd(i + 900) * 0.1f;
    for (int i = 0; i < T * nh; i++) sink[i] = rnd(i + 1300) * 0.1f;
    for (int p = 0; p < 2; p++) {
        for (int d = 0; d < nkv * hd; d++) {
            ks[p * nkv * hd + d] = sycl::half(rnd(p * 1000 + d + 20));
            vs[p * nkv * hd + d] = sycl::half(rnd(p * 1000 + d + 40));
        }
    }
    auto dqb = sycl::malloc_device<float>(qb.size(), q);
    auto drel = sycl::malloc_device<float>(rel.size(), q);
    auto dbias = sycl::malloc_device<float>(bias.size(), q);
    auto dsink = sycl::malloc_device<float>(sink.size(), q);
    auto dks = sycl::malloc_device<sycl::half>(ks.size(), q);
    auto dvs = sycl::malloc_device<sycl::half>(vs.size(), q);
    auto douts = sycl::malloc_device<float>(qb.size() / (nh * hd) * nh * hd, q);
    q.memcpy(dqb, qb.data(), qb.size() * 4).wait();
    q.memcpy(drel, rel.data(), rel.size() * 4).wait();
    q.memcpy(dbias, bias.data(), bias.size() * 4).wait();
    q.memcpy(dsink, sink.data(), sink.size() * 4).wait();
    q.memcpy(dks, ks.data(), ks.size() * 2).wait();
    q.memcpy(dvs, vs.data(), vs.size() * 2).wait();
    ink_attn_launch(q, dqb, dks, dvs, drel, dbias, dsink, douts, T, nh, nkv, hd, nrel, extent, window, full, cap, pos0);
    std::vector<float> outs(T * nh * hd);
    q.memcpy(outs.data(), douts, outs.size() * 4).wait();

    const int M = 3 * T, MK = ((window + 32 - 1 + 31) / 32) * 32;
    auto q8 = sycl::malloc_device<int8_t>(M * hd, q);
    auto qs = sycl::malloc_device<float>(M, q);
    auto k8 = sycl::malloc_device<int8_t>(nkv * MK * hd, q);
    auto v8 = sycl::malloc_device<int8_t>(nkv * MK * hd, q);
    auto ksc = sycl::malloc_device<float>(nkv, q);
    auto vsc = sycl::malloc_device<float>(nkv, q);
    auto qk = sycl::malloc_device<int32_t>(M * MK, q);
    auto p8 = sycl::malloc_device<uint8_t>(M * MK, q);
    auto ps = sycl::malloc_device<float>(M, q);
    auto sc = sycl::malloc_device<float>(M * MK, q);
    auto pv = sycl::malloc_device<int32_t>(M * hd, q);
    auto doutx = sycl::malloc_device<float>(qb.size() / (nh * hd) * nh * hd, q);
    const bool ok = ink_attn_xmx_launch(q, dqb, dks, dvs, drel, dbias, dsink, doutx, T, nh, nkv, hd, nrel, extent,
                                        window, full, cap, pos0, nvalid, 32, q8, qs, k8, v8, ksc, vsc, qk, p8, ps, sc, pv);
    std::vector<float> outx(T * nh * hd);
    q.memcpy(outx.data(), doutx, outx.size() * 4).wait();
    std::printf("xmx ok=%d\n", (int)ok);
    double mx = 0, mv = 0;
    for (size_t i = 0; i < outs.size(); i++) {
        mx = std::max(mx, (double)std::fabs(outs[i] - outx[i]));
        mv = std::max(mv, (double)std::fabs(outs[i]));
    }
    std::printf("scalar %.5f %.5f %.5f  xmx %.5f %.5f %.5f max|d|=%.3e max|s|=%.3e\n", outs[0], outs[1], outs[2],
                outx[0], outx[1], outx[2], mx, mv);
    return 0;
}
