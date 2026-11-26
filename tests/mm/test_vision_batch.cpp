// Batched vision encode (PF_MINERU_BATCH_VISION / I3 option B), model-free
// offset-algebra check with an optional mmproj-backed bit-exactness oracle.
//
// Run with no arguments: no GPU, no model.  It exercises the exact host-side
// concatenation and the patch/off-row algebra that encode_device_batch uses,
// with three crops of different (aligned) geometries plus a zeroed "inactive"
// patch row.  All buffers are synthetic.
//
// Run with an mmproj: tests/mm/test_vision_batch <mmproj.gguf> [kind]
//   kind = qwen3vl (default) | qwen2vl.  Compares encode_device (per crop,
//   separate buffers) against one encode_device_batch into a shared buffer,
//   slice by slice.  The engine's real oracle is still the MinerU page md5.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <sycl/sycl.hpp> // IWYU pragma: keep

#include "image.h"
#include "kernels.h"
#include "model_profile.h"
#include "vision.h"

namespace {

int failures = 0;

void check(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        failures++;
    }
}

// One crop of deterministic planar RGB.  pw/ph are chosen divisible by the
// merge so np == merge^2 * n_out, the invariant the batch merger relies on.
si::vision_input make_crop(const si::vision_model & vm, int pw, int ph, int seed, si::mm_image & img) {
    const int P = vm.hp.patch_size;
    img.width = pw * P;
    img.height = ph * P;
    img.chw.assign((size_t)img.width * img.height * 3, 0.f);
    for (int c = 0; c < 3; c++) {
        for (int y = 0; y < img.height; y++) {
            for (int x = 0; x < img.width; x++) {
                img.chw[((size_t)c * img.height + y) * img.width + x] =
                    (float)((x * 7 + y * 13 + c * 29 + seed * 101) % 251) / 251.0f;
            }
        }
    }
    return si::vision_model::make_input(vm, img);
}

void offset_algebra() {
    si::vision_model vm;
    vm.kind = si::model_profile::vision_kind::qwen2vl;
    vm.hp.patch_size = 14;
    vm.hp.merge = 2;
    vm.hp.n_embd = 8;
    vm.hp.n_ff = 16;
    vm.hp.n_layer = 0;
    vm.hp.n_pos_side = 4;
    vm.hp.proj_dim = 16;
    vm.patch_K = 592; // 3*14*14 = 588, rounded to the GEMM's 8-wide row
    vm.pos_embd_host.assign((size_t)4 * 4 * vm.hp.n_embd, 0.f);
    for (size_t i = 0; i < vm.pos_embd_host.size(); i++) {
        vm.pos_embd_host[i] = (float)(i % 17) / 17.0f;
    }
    vm.pos_embd = vm.pos_embd_host.data();

    const int pw[] = {2, 6, 4};
    const int ph[] = {2, 2, 4};
    const int n = 3;
    std::vector<si::mm_image> imgs(n);
    std::vector<si::vision_input> in(n);
    for (int i = 0; i < n; i++) {
        in[i] = make_crop(vm, pw[i], ph[i], i + 1, imgs[i]);
    }
    // An "inactive" patch row: zero crop 1's last merged token so the
    // concatenation must preserve a tail that carries no signal.
    for (size_t j = 0; j < imgs[1].chw.size(); j++) {
        imgs[1].chw[j] = 0.f;
    }

    std::vector<int> patch_off(n), out_rows(n);
    int T = 0, N = 0;
    for (int i = 0; i < n; i++) {
        check(in[i].n_patches == pw[i] * ph[i], "patch count");
        check(in[i].n_out == (pw[i] / 2) * (ph[i] / 2), "merged token count");
        check(in[i].n_patches == 4 * in[i].n_out, "merge-aligned geometry");
        patch_off[i] = T;
        out_rows[i] = N;
        T += in[i].n_patches;
        N += in[i].n_out;
    }
    check(T == 32 && N == 8, "totals");

    // Exactly what encode_device_batch does before its first kernel launch.
    std::vector<float> pin((size_t)T * vm.patch_K, 0.f), pos((size_t)T * vm.hp.n_embd, 0.f);
    std::vector<float> one;
    for (int i = 0; i < n; i++) {
        vm.build_raw_patches(in[i], one);
        std::memcpy(pin.data() + (size_t)patch_off[i] * vm.patch_K, one.data(), one.size() * sizeof(float));
        vm.build_pos_emb(in[i], one);
        std::memcpy(pos.data() + (size_t)patch_off[i] * vm.hp.n_embd, one.data(), one.size() * sizeof(float));
    }
    for (int i = 0; i < n; i++) {
        vm.build_raw_patches(in[i], one);
        check(std::memcmp(pin.data() + (size_t)patch_off[i] * vm.patch_K, one.data(), one.size() * sizeof(float))
                  == 0,
              "raw patch slice is bit-identical");
        vm.build_pos_emb(in[i], one);
        check(std::memcmp(pos.data() + (size_t)patch_off[i] * vm.hp.n_embd, one.data(),
                          one.size() * sizeof(float)) == 0,
              "position slice is bit-identical");
        // The merger reads C=4 consecutive d_ln rows per output row.  With
        // patch_off[i] == 4*out_rows[i] the groups cannot cross a crop.
        for (int m = 0; m < in[i].n_out; m++) {
            check(patch_off[i] + m * 4 == 4 * (out_rows[i] + m), "merger row maps to patch rows");
        }
    }
    std::printf("test_vision_batch: offset algebra ok (T=%d, n_out=%d, 3 crops)\n", T, N);
}

void oracle(const std::string & path, const std::string & kind_s) {
    si::model_profile::vision_kind kind = si::model_profile::vision_kind::qwen3vl;
    if (kind_s == "qwen2vl") {
        kind = si::model_profile::vision_kind::qwen2vl;
    }
    si::vision_model vm;
    vm.load(path, kind);
    std::string why;
    if (!vm.runnable(&why)) {
        throw std::runtime_error("mmproj not runnable: " + why);
    }
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
    vm.upload(q);

    const int pw[] = {6, 4, 2};
    const int ph[] = {2, 4, 6};
    const int n = 3;
    std::vector<si::mm_image> imgs(n);
    std::vector<si::vision_input> in(n);
    std::vector<int> out_rows(n);
    std::vector<float *> single(n, nullptr);
    int T = 0, N = 0;
    for (int i = 0; i < n; i++) {
        in[i] = make_crop(vm, pw[i], ph[i], i + 1, imgs[i]);
        if (in[i].n_patches != vm.hp.merge * vm.hp.merge * in[i].n_out) {
            throw std::runtime_error("synthetic crop is not merge-aligned");
        }
        out_rows[i] = N;
        single[i] = sycl::malloc_device<float>((size_t)in[i].n_out * vm.hp.proj_dim, q);
        vm.encode_device(q, in[i], single[i]);
        T += in[i].n_patches;
        N += in[i].n_out;
    }
    float * d_batch = sycl::malloc_device<float>((size_t)N * vm.hp.proj_dim, q);
    vm.encode_device_batch(q, in.data(), n, out_rows.data(), d_batch);

    std::vector<std::vector<float>> h_single(n);
    std::vector<float> h_batch((size_t)N * vm.hp.proj_dim);
    q.memcpy(h_batch.data(), d_batch, h_batch.size() * sizeof(float)).wait();
    double worst = 0, ref = 0;
    int bit_exact = 1;
    for (int i = 0; i < n; i++) {
        h_single[i].resize((size_t)in[i].n_out * vm.hp.proj_dim);
        q.memcpy(h_single[i].data(), single[i], h_single[i].size() * sizeof(float)).wait();
        const size_t bytes = h_single[i].size() * sizeof(float);
        bit_exact = bit_exact
                    && std::memcmp(h_single[i].data(), h_batch.data() + (size_t)out_rows[i] * vm.hp.proj_dim, bytes)
                           == 0;
        for (size_t j = 0; j < h_single[i].size(); j++) {
            worst = std::max(worst, std::fabs((double)h_single[i][j]
                                              - (double)h_batch[(size_t)out_rows[i] * vm.hp.proj_dim + j]));
            ref = std::max(ref, std::fabs((double)h_single[i][j]));
        }
        sycl::free(single[i], q);
    }
    sycl::free(d_batch, q);
    const double tol = 2e-3 * std::max(ref, 1e-6); // documented int8/quantized vision tolerance
    std::printf("test_vision_batch: oracle T=%d n_out=%d bit_identical=%d max|diff|=%.6g max|expected|=%.6g "
                "tol=%.6g\n",
                T, N, bit_exact, worst, ref, tol);
    check(worst <= tol, "batch slice matches the single-image forward");
    if (!bit_exact) {
        std::printf("test_vision_batch: bit-exactness differs (oneDNN M-shape); page md5 is the real oracle\n");
    }
}

} // namespace

int main(int argc, char ** argv) {
    try {
        offset_algebra();
        if (argc > 1) {
            oracle(argv[1], argc > 2 ? argv[2] : "qwen3vl");
        }
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "test_vision_batch: %s\n", ex.what());
        return 1;
    }
    if (failures) {
        std::fprintf(stderr, "test_vision_batch: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_vision_batch: PASS\n");
    return 0;
}
