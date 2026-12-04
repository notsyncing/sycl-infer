// Hermetic coverage for the inkling2v tower's host-side geometry:
//   * preprocessing (pad-up-to-40, negative pad, mean*255/std*255 norm),
//   * bilinear resize of the learned position table,
//   * the 2x2 patch-merge token order reused by the merger.
//
// No GGUF and no GPU.  The forward itself needs a model and a device and is
// covered by test_multimodal; this pins the parts that can silently reorder
// tokens or shift the padding value.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "vision.h"

using namespace si;

static int g_fail = 0;

static void fail(const char * what) {
    std::printf("FAIL %s\n", what);
    g_fail++;
}

static void expect_near(const char * what, float got, float exp, float tol = 1e-6f) {
    if (std::fabs(got - exp) > tol) {
        std::printf("FAIL %-40s got %.6f exp %.6f\n", what, got, exp);
        g_fail++;
    }
}

static void test_preprocess() {
    // 3x2 image, 20x20 patches, merge 2 => align 40, canvas 40x40.
    const int w = 3, h = 2;
    std::vector<uint8_t> rgb((size_t)w * h * 3);
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            for (int c = 0; c < 3; c++) {
                rgb[((size_t)y * w + x) * 3 + c] = (uint8_t)(10 + x * 20 + y * 5 + c);
            }
        }
    }
    vision_hparams hp;
    hp.patch_size = 20;
    hp.merge = 2;
    for (int c = 0; c < 3; c++) {
        hp.mean[c] = 0.5f;
        hp.std[c] = 0.5f;
    }
    mm_image img = mm_image_preprocess_inkling2v(rgb.data(), w, h, hp);
    if (img.width != 40 || img.height != 40) {
        fail("preprocess canvas size is not 40x40");
        return;
    }
    const size_t npix = (size_t)40 * 40;
    if (img.chw.size() != npix * 3) {
        fail("preprocess plane size");
        return;
    }
    const float pad = (-1.0f - 0.5f * 255.0f) / (0.5f * 255.0f);
    for (int c = 0; c < 3; c++) {
        const float * plane = img.chw.data() + (size_t)c * npix;
        // padding to the right of row 0 and below the source
        expect_near("preprocess right pad", plane[3], pad, 1e-5f);
        expect_near("preprocess bottom pad", plane[(size_t)39 * 40 + 0], pad, 1e-5f);
        expect_near("preprocess corner pad", plane[npix - 1], pad, 1e-5f);
        // source pixel (0,0)
        const float v00 = (float)rgb[(0 * w + 0) * 3 + c];
        expect_near("preprocess src (0,0)", plane[0], (v00 - 127.5f) / 127.5f, 1e-5f);
        // source pixel (2,1)
        const float v21 = (float)rgb[((size_t)1 * w + 2) * 3 + c];
        expect_near("preprocess src (2,1)", plane[(size_t)1 * 40 + 2], (v21 - 127.5f) / 127.5f, 1e-5f);
        // first pixel past the source width on row 0 is padding
        expect_near("preprocess pad starts at x=w", plane[3], pad, 1e-5f);
    }

    // dispatch goes through the model kind
    vision_model vm;
    vm.kind = model_profile::vision_kind::inkling2v;
    vm.hp = hp;
    image_preproc_cfg cfg;
    mm_image d = mm_image_preprocess_vision(vm, rgb.data(), w, h, cfg);
    if (d.width != img.width || d.height != img.height || d.chw != img.chw) {
        fail("mm_image_preprocess_vision does not dispatch to inkling2v");
    }

    // 41x41 rounds up to 80x80
    std::vector<uint8_t> big((size_t)41 * 41 * 3, 128);
    mm_image b = mm_image_preprocess_inkling2v(big.data(), 41, 41, hp);
    if (b.width != 80 || b.height != 80) {
        fail("41x41 should pad to 80x80");
    }
}

static void test_position_resize() {
    vision_model vm;
    vm.hp.n_embd = 1;
    vm.hp.merge = 1;
    vm.hp.n_pos_side = 2;
    // 2x2 learned grid, raster order [y][x] = 0,1,2,3
    vm.pos_embd_host = {0.f, 1.f, 2.f, 3.f};
    vm.pos_embd = vm.pos_embd_host.data();

    vision_input in;
    in.pw = 3;
    in.ph = 3;
    in.n_patches = 9;
    in.out_w = 3;
    in.out_h = 3;

    std::vector<float> got;
    vm.build_pos_emb(in, got);
    // align-corners bilinear of the 2x2 grid to 3x3
    const float exp[9] = {0.f, 0.5f, 1.f, 1.f, 1.5f, 2.f, 2.f, 2.5f, 3.f};
    if (got.size() != 9) {
        fail("position resize size");
        return;
    }
    for (int i = 0; i < 9; i++) {
        expect_near("position resize", got[(size_t)i], exp[i], 1e-5f);
    }
}

static void test_patch_merge_order() {
    vision_model vm;
    vm.hp.patch_size = 1;
    vm.hp.merge = 2;
    vm.patch_K = 3; // 3 channels * 1 * 1
    const int W = 4, H = 4;
    std::vector<float> chw((size_t)W * H * 3);
    for (int c = 0; c < 3; c++) {
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                chw[(size_t)c * W * H + (size_t)y * W + x] = (float)(c * 100 + y * 10 + x);
            }
        }
    }
    vision_input in;
    in.chw = chw.data();
    in.width = W;
    in.height = H;
    in.pw = 4;
    in.ph = 4;
    in.n_patches = 16;
    in.out_w = 2;
    in.out_h = 2;

    std::vector<float> raw;
    vm.build_raw_patches(in, raw);
    if ((int)raw.size() != 16 * 3) {
        fail("patch order size");
        return;
    }
    // merged token m = my*out_w + mx; sub s = dy*2 + dx (dy major, dx minor)
    for (int my = 0; my < 2; my++) {
        for (int mx = 0; mx < 2; mx++) {
            for (int dy = 0; dy < 2; dy++) {
                for (int dx = 0; dx < 2; dx++) {
                    const int m = my * 2 + mx;
                    const int s = dy * 2 + dx;
                    const float * row = raw.data() + (size_t)(m * 4 + s) * 3;
                    for (int c = 0; c < 3; c++) {
                        const float expv = (float)(c * 100 + (my * 2 + dy) * 10 + (mx * 2 + dx));
                        if (row[c] != expv) {
                            std::printf("FAIL patch order m=%d s=%d c=%d got %.0f exp %.0f\n", m, s, c, row[c],
                                        expv);
                            g_fail++;
                        }
                    }
                }
            }
        }
    }
}

int main() {
    test_preprocess();
    test_position_resize();
    test_patch_merge_order();
    std::printf("\ninkling2v geometry: %s\n", g_fail ? "FAIL" : "OK");
    return g_fail ? 1 : 0;
}
