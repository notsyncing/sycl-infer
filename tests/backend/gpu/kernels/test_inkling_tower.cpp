// End-to-end device-vs-host check for the inkling2v vision tower, using a
// synthetic 1-layer model (no GGUF).  This exercises encode_device_inkling's
// plumbing - CLS prepend/drop, pre-LayerNorm, the strided q/k/v GEMMs, the
// axial RoPE, LayerScale, the 2x2 merge and the projector - against the host
// reference forward.
//
// The weights are laid out in one anonymous mmap and uploaded through the same
// whole-file path a real mmproj uses (PF_VISION_DNNL=0), so every device
// pointer resolves through weight_store::ptr like production.
#include <sys/mman.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <sycl/sycl.hpp>

#include "vision.h"

using namespace si;

static int g_fail = 0;

static void fail(const char * what) {
    std::printf("FAIL %s\n", what);
    g_fail++;
}

int main() {
    try {
        // The whole-file blob path has to hold the norms/biases; the synthetic
        // model has no gguf tensor table, so the compact route cannot exclude
        // anything and must not be used.
        setenv("PF_VISION_DNNL", "0", 1);

        const int E = 1024, ff = 4096, HD = 64, NH = 16, proj = 2304;
        const int patch = 20, merge = 2, n_side = 2;
        const int CW = patch * merge * n_side; // 80x80 -> pw=ph=2, one merged token
        const int CH = CW;

        auto nf = [](size_t n) { return (n + 15) & ~(size_t)15; };

        struct plan {
            size_t off;
            int K, N;
        };
        std::vector<plan> ps;
        size_t bytes = 0;
        auto slot = [&](int K, int N) {
            bytes = (bytes + 63) & ~(size_t)63;
            plan p{bytes, K, N};
            bytes += (size_t)K * N * sizeof(float);
            ps.push_back(p);
            return (int)ps.size() - 1;
        };
        // order matches the assignments below
        const int t_pre = slot(E, 1), t_preb = slot(E, 1);
        const int t_q = slot(E, E), t_k = slot(E, E), t_v = slot(E, E), t_o = slot(E, E);
        const int t_up = slot(E, ff), t_dn = slot(ff, E);
        const int t_qb = slot(E, 1), t_kb = slot(E, 1), t_vb = slot(E, 1), t_ob = slot(E, 1);
        const int t_upb = slot(ff, 1), t_dnb = slot(E, 1);
        const int t_ln1 = slot(E, 1), t_ln1b = slot(E, 1), t_ln2 = slot(E, 1), t_ln2b = slot(E, 1);
        const int t_ls1 = slot(E, 1), t_ls2 = slot(E, 1);
        const int t_mm0 = slot(merge * merge * E, ff), t_mm2 = slot(ff, proj);
        (void)nf;

        void * base = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (base == MAP_FAILED) {
            fail("mmap arena");
            return 2;
        }
        auto fp32 = [&](int id) { return (float *)((char *)base + ps[(size_t)id].off); };
        uint32_t st = 0x12345678u;
        auto rnd = [&]() {
            st = st * 1664525u + 1013904223u;
            return ((float)((int)(st >> 8) - (1 << 23))) / (float)(1 << 23);
        };
        auto fill = [&](int id, float scale, float add = 0.f) {
            float * p = fp32(id);
            const size_t n = (size_t)ps[(size_t)id].K * ps[(size_t)id].N;
            for (size_t i = 0; i < n; i++) {
                p[i] = add + scale * rnd();
            }
        };
        fill(t_pre, 0.05f, 1.f);
        fill(t_preb, 0.05f);
        fill(t_q, 0.02f);
        fill(t_k, 0.02f);
        fill(t_v, 0.02f);
        fill(t_o, 0.02f);
        fill(t_up, 0.02f);
        fill(t_dn, 0.02f);
        fill(t_qb, 0.02f);
        fill(t_kb, 0.02f);
        fill(t_vb, 0.02f);
        fill(t_ob, 0.02f);
        fill(t_upb, 0.02f);
        fill(t_dnb, 0.02f);
        fill(t_ln1, 0.05f, 1.f);
        fill(t_ln1b, 0.05f);
        fill(t_ln2, 0.05f, 1.f);
        fill(t_ln2b, 0.05f);
        fill(t_ls1, 0.05f, 1.f);
        fill(t_ls2, 0.05f, 1.f);
        fill(t_mm0, 0.02f);
        fill(t_mm2, 0.02f);

        vision_model vm;
        vm.kind = model_profile::vision_kind::inkling2v;
        vm.hp.image_size = patch * n_side;
        vm.hp.patch_size = patch;
        vm.hp.n_embd = E;
        vm.hp.n_ff = ff;
        vm.hp.n_layer = 1;
        vm.hp.n_head = NH;
        vm.hp.head_dim = HD;
        vm.hp.proj_dim = proj;
        vm.hp.merge = merge;
        vm.hp.n_pos_side = n_side;
        vm.hp.eps = 1e-5f;
        vm.hp.rope_base = 10000.0f;
        vm.hp.min_pixels = 0;
        vm.hp.max_n_token = 0;

        vm.gguf.map_base = base;
        vm.gguf.map_size = bytes;

        vm.patch_K = (3 * patch * patch + 7) & ~7;
        vm.patch_w.assign((size_t)E * vm.patch_K, 0.01f);

        vm.pos_embd_host.resize((size_t)n_side * n_side * E);
        for (auto & v : vm.pos_embd_host) {
            v = 0.01f * rnd();
        }
        vm.pos_embd = vm.pos_embd_host.data();

        std::vector<float> cls((size_t)E), clsp((size_t)E);
        for (int i = 0; i < E; i++) {
            cls[(size_t)i] = 0.01f * rnd();
            clsp[(size_t)i] = 0.01f * rnd();
        }
        vm.class_embd = cls.data();
        vm.class_pos_embd = clsp.data();
        vm.cls_host.resize((size_t)E);
        for (int i = 0; i < E; i++) {
            vm.cls_host[(size_t)i] = cls[(size_t)i] + clsp[(size_t)i];
        }
        vm.pre_ln = fp32(t_pre);
        vm.pre_ln_b = fp32(t_preb);

        vm.layers.resize(1);
        vision_layer & L = vm.layers[0];
        auto mk = [&](int id) {
            return vt{fp32(id), GGML_TYPE_F32, ps[(size_t)id].K, ps[(size_t)id].N};
        };
        L.q = mk(t_q);
        L.k = mk(t_k);
        L.v = mk(t_v);
        L.out = mk(t_o);
        L.up = mk(t_up);
        L.down = mk(t_dn);
        L.q_b = fp32(t_qb);
        L.k_b = fp32(t_kb);
        L.v_b = fp32(t_vb);
        L.out_b = fp32(t_ob);
        L.up_b = fp32(t_upb);
        L.down_b = fp32(t_dnb);
        L.ln1 = fp32(t_ln1);
        L.ln1_b = fp32(t_ln1b);
        L.ln2 = fp32(t_ln2);
        L.ln2_b = fp32(t_ln2b);
        L.ls1 = fp32(t_ls1);
        L.ls2 = fp32(t_ls2);
        vm.mm0 = mk(t_mm0);
        vm.mm2 = mk(t_mm2);

        if (!vm.runnable()) {
            std::string why;
            vm.runnable(&why);
            std::printf("FAIL runnable: %s\n", why.c_str());
            return 2;
        }

        // synthetic image: patch grid 2x2 -> one merged token
        std::vector<float> chw((size_t)CW * CH * 3);
        for (auto & v : chw) {
            v = 0.5f * rnd();
        }
        vision_input in;
        in.chw = chw.data();
        in.width = CW;
        in.height = CH;
        in.pw = CW / patch;
        in.ph = CH / patch;
        in.n_patches = in.pw * in.ph;
        in.out_w = in.pw / merge;
        in.out_h = in.ph / merge;
        in.n_out = in.out_w * in.out_h;
        in.n_pos = in.n_out;

        std::vector<float> host_out;
        vm.encode_host(in, host_out);

        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        float * d_out = sycl::malloc_device<float>((size_t)in.n_out * proj, q);
        vm.encode_device(q, in, d_out);
        q.wait();
        std::vector<float> dev_out((size_t)in.n_out * proj);
        q.memcpy(dev_out.data(), d_out, dev_out.size() * sizeof(float)).wait();
        sycl::free(d_out, q);

        double maxd = 0, l2n = 0, l2d = 0, maxv = 0;
        for (size_t i = 0; i < dev_out.size(); i++) {
            const double d = (double)dev_out[i] - host_out[i];
            maxd = std::max(maxd, std::fabs(d));
            maxv = std::max(maxv, (double)std::fabs(host_out[i]));
            l2n += d * d;
            l2d += (double)host_out[i] * host_out[i];
        }
        const double rel = std::sqrt(l2n / std::max(1e-30, l2d));
        std::printf("inkling2v tower: n=%zu max|exp|=%.5f max|diff|=%.3e rel-L2=%.3e\n", dev_out.size(), maxv, maxd,
                    rel);
        if (!(rel <= 2e-3)) {
            fail("device vs host relative L2");
        }
        std::printf("\ninkling2v tower: %s\n", g_fail ? "FAIL" : "OK");
        return g_fail ? 1 : 0;
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "fatal: %s\n", ex.what());
        return 2;
    }
}
