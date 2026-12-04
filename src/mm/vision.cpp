#include "log.h"

#include "vision.h"

#include "env.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "kernels.h"
#include "kernels/common.h"
#include "quant.h"
#include "enc_common.h"
#include "dnnl_gemm.h"
#include "cpu_types.h" // cpu_inkling2v_rope / cpu_inkling2v_scale_add (host reference)

#include <chrono>

namespace si {

// deepseek41v-only kernels (src/backend/gpu/kernels/ds41_vision.cpp).  They are
// not part of the shared vit_* API because only this tower uses them; keeping
// the declarations here avoids adding a tower-specific header.
void ds41_rmsnorm_launch(sycl::queue & q, const float * x, int x_stride, const float * w, float * out, int out_stride,
                         int rows, int n, float eps);
void ds41_unfold_launch(sycl::queue & q, const float * x, int pw, int ph, int nw, int nh, int E, float * fe);
void ds41_assemble_launch(sycl::queue & q, const float * grid, int nw, int nh, int P, const float * img_start,
                          const float * img_end, const float * img_newline, float * out);

namespace {

// PF_VIT_M_BUCKET (default off): pad each vision oneDNN linear's M to a bucket
// so a page's crop patch counts do not each build their own primitive.  Read raw
// (not a cached static) so an A/B can flip it between encodes.
inline bool vit_m_bucket_on() {
    return si::env::i32("PF_VIT_M_BUCKET", 0) == 1;
}

// PF_LOAD_TIME: the mmproj's load/upload phases.  The page's startup is a third
// of its wall clock, and the mmproj alone is about half of that - but "load"
// covers the GGUF parse, the qwen2vl qkv f32 re-layout, a 1.3 GB H2D and the
// host-side int8 conversion, which have completely different fixes.  Off by
// default; only clock reads.
struct vision_load_timer {
    bool on = si::env::flag("PF_LOAD_TIME");
    std::chrono::steady_clock::time_point first, last;
    vision_load_timer() : first(std::chrono::steady_clock::now()) {
        last = first;
    }
    void lap(const char * what) {
        if (!on) {
            return;
        }
        const auto now = std::chrono::steady_clock::now();
        si::logf("[load]   vision %-24s %8.1f ms\n", what,
                std::chrono::duration<double, std::milli>(now - last).count());
        last = now;
    }
    void total(const char * what) {
        if (!on) {
            return;
        }
        const auto now = std::chrono::steady_clock::now();
        si::logf("[load]   vision %-24s %8.1f ms\n", what,
                std::chrono::duration<double, std::milli>(now - first).count());
        last = now;
    }
};

// (the rest of the anonymous namespace)

// PF_VISION_TIME: wall-clock split of the vision forward.  The stamps are taken
// with q.wait() so the number is the device time of that stage (an in-order
// queue otherwise lets launches run ahead and every stamp reads ~0).  Only the
// diagnostic pays any cost; the default path never waits here.
struct vision_stage_timer {
    bool on = false;
    std::chrono::high_resolution_clock::time_point t;
    double patch = 0, ln1 = 0, qkv = 0, rope = 0, attn = 0, out = 0, ln2 = 0, up = 0, act = 0, down = 0,
           post_ln = 0, mm = 0, layers = 0;
    explicit vision_stage_timer(bool enabled) : on(enabled) {
        if (on) {
            t = std::chrono::high_resolution_clock::now();
        }
    }
    void lap(sycl::queue & q, double & acc) {
        if (!on) {
            return;
        }
        q.wait();
        auto now = std::chrono::high_resolution_clock::now();
        acc += std::chrono::duration<double, std::milli>(now - t).count();
        t = now;
    }
    void lap_layer(sycl::queue & q, double & acc) {
        if (!on) {
            return;
        }
        q.wait();
        auto now = std::chrono::high_resolution_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(now - t).count();
        acc += ms;
        layers += ms;
        t = now;
    }
};

// bilinear sample of the learned position grid (align_corners) for channel d
void pos_sample(const float * pos, int n_side, int n_embd, int d, int pw, int ph, int x, int y, float & out) {
    if (pw == n_side && ph == n_side) {
        out = pos[((size_t)y * n_side + x) * n_embd + d];
        return;
    }
    const float sx = pw > 1 ? (float)x * (n_side - 1) / (pw - 1) : 0.f;
    const float sy = ph > 1 ? (float)y * (n_side - 1) / (ph - 1) : 0.f;
    const int x0 = (int)sx, y0 = (int)sy;
    const int x1 = x0 + 1 < n_side ? x0 + 1 : x0;
    const int y1 = y0 + 1 < n_side ? y0 + 1 : y0;
    const float fx = sx - x0, fy = sy - y0;
    const float v00 = pos[((size_t)y0 * n_side + x0) * n_embd + d];
    const float v01 = pos[((size_t)y0 * n_side + x1) * n_embd + d];
    const float v10 = pos[((size_t)y1 * n_side + x0) * n_embd + d];
    const float v11 = pos[((size_t)y1 * n_side + x1) * n_embd + d];
    out = (v00 * (1 - fx) + v01 * fx) * (1 - fy) + (v10 * (1 - fx) + v11 * fx) * fy;
}

// ---------------------------------------------------------------------------
// DeepSeek-V4.1-Flash preprocessing helpers.  These mirror
// tools/mtmd/mtmd-image.cpp's mtmd_image_preprocessor_deepseek41v exactly:
// Pillow's bicubic a=-0.5, the fixed-point 22-bit separable resampler, the
// centered letterbox on RGB 127, and the final round-to-nearest-even to bf16.
// ---------------------------------------------------------------------------
inline uint16_t ds41_f32_to_bf16(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    if ((bits & 0x7fffffffu) > 0x7f800000u) { // NaN: force quiet
        return (uint16_t)((bits >> 16) | 64u);
    }
    return (uint16_t)((bits + (0x7fffu + ((bits >> 16) & 1u))) >> 16);
}

double ds41_bicubic(double x) {
    if (x < 0.0) {
        x = -x;
    }
    constexpr double a = -0.5;
    if (x < 1.0) {
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    }
    if (x < 2.0) {
        return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    }
    return 0.0;
}

uint8_t ds41_clip8(int32_t v) {
    return v < 0 ? 0 : (v > 255 ? 255 : (uint8_t)v);
}

// Pillow-compatible separable resampler (fixed point, 22 fractional bits),
// copied in behaviour from llama.cpp's img_tool::resize_pillow so the
// preprocessing matches the reference bit for bit.
struct ds41_ktab {
    int ksize = 0;
    std::vector<int> bounds;
    std::vector<int32_t> weights;
};

ds41_ktab ds41_precompute_weights(int in_size, int out_size) {
    constexpr int kBits = 22;
    ds41_ktab t;
    double scale = (double)in_size / out_size;
    double filterscale = scale < 1.0 ? 1.0 : scale;
    const double support = 2.0 * filterscale;
    t.ksize = (int)std::ceil(support) * 2 + 1;
    std::vector<double> pre((size_t)out_size * t.ksize);
    t.bounds.resize((size_t)out_size * 2);
    for (int xx = 0; xx < out_size; xx++) {
        const double center = (xx + 0.5) * scale;
        const double ss = 1.0 / filterscale;
        double ww = 0.0;
        int xmin = (int)(center - support + 0.5);
        if (xmin < 0) {
            xmin = 0;
        }
        int xmax = (int)(center + support + 0.5);
        if (xmax > in_size) {
            xmax = in_size;
        }
        xmax -= xmin;
        for (int x = 0; x < xmax; x++) {
            const double w = ds41_bicubic((x + xmin - center + 0.5) * ss);
            pre[(size_t)xx * t.ksize + x] = w;
            ww += w;
        }
        for (int x = 0; x < xmax; x++) {
            if (ww != 0.0) {
                pre[(size_t)xx * t.ksize + x] /= ww;
            }
        }
        for (int x = xmax; x < t.ksize; x++) {
            pre[(size_t)xx * t.ksize + x] = 0.0;
        }
        t.bounds[xx * 2 + 0] = xmin;
        t.bounds[xx * 2 + 1] = xmax;
    }
    const double fxp = std::ldexp(1.0, kBits);
    t.weights.resize((size_t)out_size * t.ksize);
    for (size_t i = 0; i < t.weights.size(); i++) {
        // Pillow adds +/- 0.5 then truncates toward zero.
        const double rounded = pre[i] * fxp + (pre[i] < 0 ? -0.5 : 0.5);
        t.weights[i] = (int32_t)rounded;
    }
    return t;
}

void ds41_resize_pillow(const uint8_t * src, int sw, int sh, uint8_t * dst, int dw, int dh) {
    constexpr int kBits = 22;
    constexpr int32_t kRound = 1 << (kBits - 1);
    const bool need_h = dw != sw, need_v = dh != sh;
    if (!need_h && !need_v) {
        std::memcpy(dst, src, (size_t)sw * sh * 3);
        return;
    }
    ds41_ktab th, tv;
    if (need_h) {
        th = ds41_precompute_weights(sw, dw);
    }
    if (need_v) {
        tv = ds41_precompute_weights(sh, dh);
    }
    std::vector<uint8_t> tmp;
    const uint8_t * mid = src;
    int mid_w = sw, mid_h = sh;
    if (need_h) {
        tmp.resize((size_t)sh * dw * 3);
        for (int y = 0; y < sh; y++) {
            const uint8_t * srow = src + (size_t)y * sw * 3;
            uint8_t * drow = tmp.data() + (size_t)y * dw * 3;
            for (int x = 0; x < dw; x++) {
                const int xmin = th.bounds[x * 2 + 0];
                const int xcnt = th.bounds[x * 2 + 1];
                const int32_t * k = &th.weights[(size_t)x * th.ksize];
                const uint8_t * p = srow + (size_t)xmin * 3;
                int32_t a0 = kRound, a1 = kRound, a2 = kRound;
                for (int i = 0; i < xcnt; i++, p += 3) {
                    a0 += p[0] * k[i];
                    a1 += p[1] * k[i];
                    a2 += p[2] * k[i];
                }
                drow[x * 3 + 0] = ds41_clip8(a0 >> kBits);
                drow[x * 3 + 1] = ds41_clip8(a1 >> kBits);
                drow[x * 3 + 2] = ds41_clip8(a2 >> kBits);
            }
        }
        mid = tmp.data();
        mid_w = dw;
        mid_h = sh;
    }
    if (!need_v) {
        std::memcpy(dst, mid, (size_t)mid_w * mid_h * 3);
        return;
    }
    const size_t row_elems = (size_t)mid_w * 3;
    std::vector<int32_t> acc(row_elems);
    for (int y = 0; y < dh; y++) {
        const int ymin = tv.bounds[y * 2 + 0];
        const int ycnt = tv.bounds[y * 2 + 1];
        const int32_t * k = &tv.weights[(size_t)y * tv.ksize];
        std::fill(acc.begin(), acc.end(), kRound);
        for (int i = 0; i < ycnt; i++) {
            const uint8_t * srow = mid + (size_t)(ymin + i) * row_elems;
            const int32_t w = k[i];
            for (size_t j = 0; j < row_elems; j++) {
                acc[j] += srow[j] * w;
            }
        }
        uint8_t * drow = dst + (size_t)y * row_elems;
        for (size_t j = 0; j < row_elems; j++) {
            drow[j] = ds41_clip8(acc[j] >> kBits);
        }
    }
}

struct ds41_grid_plan {
    int W = 0, H = 0, nw = 0, nh = 0, n_tok = 0;
};

// plan_grid from the reference: min-pixel upscale (truncating multiply), align
// UP to the patch size, then one closed-form solve when the block exceeds the
// token cap.  `width`/`height` are the *upscaled* values in the solver, which
// is why the ratio uses them; `n_tok` is the block length, sentinels included.
ds41_grid_plan ds41_plan_grid(int width, int height, int p, int r, int max_n_token, int min_pixels) {
    if (min_pixels > 0 && (int64_t)width * height > 0 && (int64_t)width * height < min_pixels) {
        const double ratio = std::sqrt((double)min_pixels / ((double)width * (double)height));
        width = (int)(width * ratio);
        height = (int)(height * ratio);
    }
    int W = ((width + p - 1) / p) * p;
    int H = ((height + p - 1) / p) * p;
    auto n_tok = [&](int bh, int bw) {
        const int nh = ((bh / p) + r - 1) / r;
        const int nw = ((bw / p) + r - 1) / r;
        return nh * (nw + 1) + 2;
    };
    if (n_tok(H, W) > max_n_token) {
        const double ratio = (double)height / (double)width;
        const double max_w_f = std::sqrt((max_n_token - 2) / ratio + 0.25) - 0.5;
        const double max_h_f = max_w_f * ratio;
        const int cell = p * r;
        if (max_w_f < 1.0) {
            H = (max_n_token - 2) / 2 * cell;
            W = cell;
        } else if (max_h_f < 1.0) {
            H = cell;
            W = (max_n_token - 3) * cell;
        } else {
            const double beta = std::min(std::floor(max_w_f) * cell / (double)width,
                                         std::floor(max_h_f) * cell / (double)height);
            H = (int)std::floor(height * beta / p) * p;
            W = (int)std::floor(width * beta / p) * p;
        }
    }
    ds41_grid_plan g;
    g.W = W;
    g.H = H;
    g.nw = ((W / p) + r - 1) / r;
    g.nh = ((H / p) + r - 1) / r;
    g.n_tok = n_tok(H, W);
    return g;
}

// RMSNorm (weight only) used by every deepseek41v block and the final `post_ln`.
inline void ds41_rms_norm(const float * x, const float * w, float * out, int n, float eps) {
    double ss = 0;
    for (int i = 0; i < n; i++) {
        ss += (double)x[i] * x[i];
    }
    const float inv = 1.0f / std::sqrt((float)(ss / n) + eps);
    for (int i = 0; i < n; i++) {
        out[i] = x[i] * inv * w[i];
    }
}

// Host reference matmul with the same per-output accumulation order as
// `matmul_all`, parallelised over output rows (the reference forward on a
// 1036x1036 page would otherwise be minutes of one-thread work).  Each row's
// dot is computed in index order, so the result is deterministic.
void ds41_matmul_all(const vt & w, const float * bias, const float * x, float * out, int ntok) {
    const int N = w.N, K = w.K;
    par(N, [&](int o) {
        std::vector<float> row((size_t)K);
        dequant_row(w, o, row.data());
        const float b = bias ? bias[o] : 0.f;
        const float * wr = row.data();
        for (int t = 0; t < ntok; t++) {
            const float * xt = x + (size_t)t * K;
            out[(size_t)t * N + o] = b + isa().dot_f32(wr, xt, K);
        }
    });
}

// Same, but with a destination row stride.  inkling2v projects q, k and v with
// three [E][E] matrices into one [3E] row, so the three calls share a stride.
void inkling_matmul(const vt & w, const float * bias, const float * x, float * out, int out_stride, int ntok) {
    const int N = w.N, K = w.K;
    par(N, [&](int o) {
        std::vector<float> row((size_t)K);
        dequant_row(w, o, row.data());
        const float b = bias ? bias[o] : 0.f;
        const float * wr = row.data();
        for (int t = 0; t < ntok; t++) {
            const float * xt = x + (size_t)t * K;
            out[(size_t)t * out_stride + o] = b + isa().dot_f32(wr, xt, K);
        }
    });
}

} // namespace

float vt_get(const vt & t, int row, int k) {
    const size_t idx = (size_t)row * t.K + k;
    switch (t.type) {
    case GGML_TYPE_F32: return ((const float *)t.data)[idx];
    case GGML_TYPE_F16: return ggml_half_to_float(((const uint16_t *)t.data)[idx]);
    case GGML_TYPE_BF16: return bf16_to_f32(((const uint16_t *)t.data)[idx]);
    default: throw std::runtime_error("mmproj: unsupported weight type " + std::to_string(t.type));
    }
}

mm_image mm_image_preprocess_deepseek41v(const uint8_t * rgb, int w, int h, const vision_hparams & hp) {
    mm_image out;
    if (!rgb || w <= 0 || h <= 0) {
        return out;
    }
    const int p = hp.patch_size > 0 ? hp.patch_size : 14;
    const int r = hp.merge > 0 ? hp.merge : 3;
    const int cap = hp.max_n_token > 0 ? hp.max_n_token : 1024;
    const ds41_grid_plan g = ds41_plan_grid(w, h, p, r, cap, hp.min_pixels);

    // PIL ImageOps.pad(color=127): contain-resize the ORIGINAL image, then
    // center-paste on the planned canvas.  Round half to even.
    auto round_half_even = [](double v) { return (int)std::nearbyint(v); };
    int new_w = g.W, new_h = g.H;
    const double im_ratio = (double)w / (double)h;
    const double dest_ratio = (double)g.W / (double)g.H;
    if (im_ratio != dest_ratio) {
        if (im_ratio > dest_ratio) {
            new_h = round_half_even((double)h / (double)w * g.W);
        } else {
            new_w = round_half_even((double)w / (double)h * g.H);
        }
    }
    std::vector<uint8_t> resized((size_t)new_w * new_h * 3);
    ds41_resize_pillow(rgb, w, h, resized.data(), new_w, new_h);

    std::vector<uint8_t> canvas((size_t)g.W * g.H * 3, 127);
    const int off_x = round_half_even((g.W - new_w) * 0.5);
    const int off_y = round_half_even((g.H - new_h) * 0.5);
    for (int y = 0; y < new_h; y++) {
        const int dy = y + off_y;
        if (dy < 0 || dy >= g.H) {
            continue;
        }
        std::memcpy(canvas.data() + ((size_t)dy * g.W + off_x) * 3, resized.data() + (size_t)y * new_w * 3,
                    (size_t)new_w * 3);
    }

    out.width = g.W;
    out.height = g.H;
    const size_t npix = (size_t)g.W * g.H;
    out.chw.resize(npix * 3);
    for (size_t i = 0; i < npix; i++) {
        for (int c = 0; c < 3; c++) {
            const float u = (float)canvas[i * 3 + c] / 255.0f;
            float v = (u - hp.mean[c]) / hp.std[c];
            const uint16_t b = ds41_f32_to_bf16(v);
            v = bf16_to_f32(b);
            out.chw[(size_t)c * npix + i] = v;
        }
    }
    return out;
}

// Inkling-2-Vision preprocessing: the reference does not resize the image.  It
// rounds both sides UP to patch_size*spatial_merge (40), fills the extra
// right/bottom columns with the raw sentinel -1.0f, copies the u8 source
// (0..255) into the top-left, then normalizes with mean*255 / std*255.  The
// padding is therefore about -1.0078, not the -1.0 a plain [-1,1] normalizer
// would give, and the u8 values are not divided by 255 before the subtract.
mm_image mm_image_preprocess_inkling2v(const uint8_t * rgb, int w, int h, const vision_hparams & hp) {
    mm_image out;
    if (!rgb || w <= 0 || h <= 0) {
        return out;
    }
    const int p = hp.patch_size > 0 ? hp.patch_size : 20;
    const int m = hp.merge > 0 ? hp.merge : 2;
    const int align = p * m;
    const int W = ((w + align - 1) / align) * align;
    const int H = ((h + align - 1) / align) * align;
    out.width = W;
    out.height = H;
    const size_t npix = (size_t)W * H;
    out.chw.resize(npix * 3);
    for (int c = 0; c < 3; c++) {
        const float scale = 1.0f / (hp.std[c] * 255.0f);
        const float pad = ((-1.0f) - hp.mean[c] * 255.0f) * scale;
        float * plane = out.chw.data() + (size_t)c * npix;
        std::fill(plane, plane + npix, pad);
        for (int y = 0; y < h; y++) {
            const uint8_t * srow = rgb + (size_t)y * w * 3 + c;
            float * drow = plane + (size_t)y * W;
            for (int x = 0; x < w; x++) {
                drow[x] = ((float)srow[(size_t)x * 3] - hp.mean[c] * 255.0f) * scale;
            }
        }
    }
    return out;
}

mm_image mm_image_preprocess_vision(const vision_model & vm, const uint8_t * rgb, int w, int h,
                                    const image_preproc_cfg & cfg) {
    if (vm.kind == model_profile::vision_kind::deepseek41v) {
        return mm_image_preprocess_deepseek41v(rgb, w, h, vm.hp);
    }
    if (vm.kind == model_profile::vision_kind::inkling2v) {
        return mm_image_preprocess_inkling2v(rgb, w, h, vm.hp);
    }
    return mm_image_preprocess(rgb, w, h, cfg);
}

void vision_model::load(const std::string & path, model_profile::vision_kind requested) {
    vision_load_timer lt;
    if (requested == model_profile::vision_kind::none) {
        throw std::runtime_error("mmproj: the model profile declares no vision tower");
    }
    kind = requested;
    gguf.load(path);
    lt.lap("gguf parse/mmap");
    const gguf_file & f = gguf;
    auto & hp = this->hp;

    // The mmproj states its own projector; it must agree with the text model's
    // profile, or a Qwen2-VL tower would run under Qwen3.5's layout rules.
    if (const std::string * pt = f.get_str("clip.projector_type")) {
        model_profile::vision_kind meta = model_profile::vision_kind::none;
        if (pt->find("deepseek41v") != std::string::npos || pt->find("deepseek4v") != std::string::npos) {
            meta = model_profile::vision_kind::deepseek41v;
        } else if (pt->find("inkling2v") != std::string::npos) {
            meta = model_profile::vision_kind::inkling2v;
        } else if (pt->find("qwen2vl") != std::string::npos) {
            meta = model_profile::vision_kind::qwen2vl;
        } else if (pt->find("qwen3vl") != std::string::npos || pt->find("qwen3") != std::string::npos) {
            meta = model_profile::vision_kind::qwen3vl;
        }
        if (meta != model_profile::vision_kind::none && meta != kind) {
            throw std::runtime_error("mmproj: projector type \"" + *pt +
                                     "\" disagrees with the model profile's vision tower");
        }
    }

    const bool q2 = kind == model_profile::vision_kind::qwen2vl;
    const bool ds = kind == model_profile::vision_kind::deepseek41v;
    const bool ink = kind == model_profile::vision_kind::inkling2v;
    hp.image_size = (int)f.get_u32("clip.vision.image_size");
    hp.patch_size =
        (int)f.get_u32("clip.vision.patch_size", (q2 || ds) ? 14u : (ink ? 20u : 16u));
    hp.n_embd = (int)f.get_u32("clip.vision.embedding_length");
    hp.n_ff = (int)f.get_u32("clip.vision.feed_forward_length");
    hp.n_layer = (int)f.get_u32("clip.vision.block_count");
    hp.n_head = (int)f.get_u32("clip.vision.attention.head_count");
    hp.head_dim = hp.n_head > 0 ? hp.n_embd / hp.n_head : 0;
    hp.proj_dim = (int)f.get_u32("clip.vision.projection_dim");
    // deepseek41v's merge factor is the projector's 3x3 scale; the qwen
    // towers use clip.vision.spatial_merge_size (2).
    hp.merge = ds ? (int)f.get_u32("clip.vision.projector.scale_factor", 3u)
                  : (int)f.get_u32("clip.vision.spatial_merge_size", 2);
    hp.eps = f.get_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
    // Qwen2-VL's vision RoPE is fixed at 1e4; its metadata may carry no theta.
    // deepseek41v's and inkling2v's graphs set rope_theta = 10000 explicitly.
    hp.rope_base = (q2 || ds || ink) ? 10000.0f : f.get_f32("clip.vision.rope_theta", 10000.0f);
    if (const gguf_kv * mean = f.meta("clip.vision.image_mean")) {
        for (int i = 0; i < 3 && i < (int)mean->arr.size(); i++) {
            hp.mean[i] = mean->arr[i].as_f32();
        }
    }
    if (const gguf_kv * std = f.meta("clip.vision.image_std")) {
        for (int i = 0; i < 3 && i < (int)std->arr.size(); i++) {
            hp.std[i] = std->arr[i].as_f32();
        }
    }

    const int P = hp.patch_size;
    const int patch_elems = 3 * P * P;

    // patch conv: the reference sums two convs over the same input (Qwen2-VL's
    // temporal pair).  The weight is a 4D conv tensor [kw, kh, in_ch, out_ch],
    // so the matmul view is out_ch rows of kw*kh*in_ch elements (row-major,
    // matching ggml's layout; the same order for both towers).
    auto conv_weight = [&](const char * name) {
        const gguf_tensor_info * ti = f.find(name);
        if (!ti) {
            throw std::runtime_error("mmproj: missing tensor: " + std::string(name));
        }
        if (ti->dims.size() != 4) {
            throw std::runtime_error("mmproj: expected a 4D conv weight");
        }
        vt t;
        t.data = ti->data;
        t.type = ti->type;
        t.K = (int)(ti->dims[0] * ti->dims[1] * ti->dims[2]);
        t.N = (int)ti->dims[3];
        return t;
    };
    vt pw0 = conv_weight("v.patch_embd.weight");
    vt pw1{};
    if (f.find("v.patch_embd.weight.1")) {
        pw1 = conv_weight("v.patch_embd.weight.1");
    }
    if (pw0.N != hp.n_embd || pw0.K != patch_elems) {
        throw std::runtime_error("mmproj: unexpected patch embedding shape");
    }
    // The vision GEMM loads eight weights at a time with a 16-byte load, so the
    // row length must be a multiple of 8 (and 8 floats is 32 bytes, keeping
    // every row base 16-byte aligned).
    patch_K = (patch_elems + 7) & ~7;
    patch_w.assign((size_t)hp.n_embd * patch_K, 0.f);
    for (int o = 0; o < hp.n_embd; o++) {
        for (int k = 0; k < patch_elems; k++) {
            float v = vt_get(pw0, o, k);
            if (pw1.data) {
                v += vt_get(pw1, o, k);
            }
            patch_w[(size_t)o * patch_K + k] = v;
        }
    }
    patch_b = bind_f32_opt(f, "v.patch_embd.bias");

    // learned absolute position embeddings (qwen3vl and inkling2v; the
    // qwen2vl/deepseek41v towers carry none)
    hp.n_pos_side = 0;
    if (!q2 && !ds) {
        vt pe = bind_vt(f, "v.position_embd.weight");
        const int n_side = (int)std::lround(std::sqrt((double)pe.N));
        hp.n_pos_side = n_side;
        if (n_side * n_side != pe.N) {
            throw std::runtime_error("mmproj: position embedding not square");
        }
        pos_embd_host.resize((size_t)pe.N * pe.K);
        for (int s = 0; s < pe.N; s++) {
            for (int d = 0; d < pe.K; d++) {
                pos_embd_host[(size_t)s * pe.K + d] = vt_get(pe, s, d);
            }
        }
        pos_embd = pos_embd_host.data();
    }

    {
        const int patch_area = hp.patch_size * hp.patch_size * hp.merge * hp.merge;
        if (ds) {
            // DeepSeek-V4.1: the floor is an absolute pixel area from the
            // mmproj, and the ceiling is a *token-block* cap (newlines and
            // both sentinels included), not a pixel count.
            hp.min_pixels = (int)f.get_u32("clip.vision.image_min_pixels", 295936u);
            hp.max_n_token = 1024;
        } else if (ink) {
            // inkling2v never resizes: it pads up to patch_size*merge, so the
            // smart-resize floor/cap have no meaning here.
            hp.min_pixels = 0;
            hp.max_n_token = 0;
        } else {
            // Qwen3-VL's preprocessor_config.json: shortest_edge = 65536.  The
            // Qwen2-VL reference (MinerU) uses a much smaller floor and its
            // verified page path never reaches it, so keep its existing
            // 8-token floor.
            hp.min_pixels = (kind == model_profile::vision_kind::qwen3vl ? 64 : 8) * patch_area;
            hp.max_n_token = 0;
        }
    }

    pre_ln = bind_f32_opt(f, "v.pre_ln.weight");
    pre_ln_b = bind_f32_opt(f, "v.pre_ln.bias");
    post_ln = bind_f32_opt(f, "v.post_ln.weight");
    post_ln_b = bind_f32_opt(f, "v.post_ln.bias");
    if (ink) {
        // inkling2v applies one pre-LayerNorm and no post-LayerNorm.
        if (!pre_ln) {
            throw std::runtime_error("mmproj: inkling2v is missing v.pre_ln.weight");
        }
    } else if (!post_ln) {
        throw std::runtime_error("mmproj: missing v.post_ln.weight");
    }

    // Bind the block tensors first: the qwen2vl file has separate q/k/v, the
    // qwen3vl file one fused qkv.  Both end up in the same vision_layer view.
    struct raw_layer {
        vt qkv, q, k, v, out, up, down, gate;
        const float * qkv_b = nullptr;
        const float * q_b = nullptr, * k_b = nullptr, * v_b = nullptr;
        const float * out_b = nullptr, * up_b = nullptr, * down_b = nullptr;
        const float * gate_b = nullptr;
        const float * ln1 = nullptr, * ln1_b = nullptr, * ln2 = nullptr, * ln2_b = nullptr;
        const float * ls1 = nullptr, * ls2 = nullptr;
    };
    std::vector<raw_layer> raw((size_t)hp.n_layer);
    for (int il = 0; il < hp.n_layer; il++) {
        const std::string pre = "v.blk." + std::to_string(il) + ".";
        raw_layer & R = raw[(size_t)il];
        if (q2) {
            R.q = bind_vt(f, pre + "attn_q.weight");
            R.k = bind_vt(f, pre + "attn_k.weight");
            R.v = bind_vt(f, pre + "attn_v.weight");
            R.q_b = bind_f32_opt(f, pre + "attn_q.bias");
            R.k_b = bind_f32_opt(f, pre + "attn_k.bias");
            R.v_b = bind_f32_opt(f, pre + "attn_v.bias");
        } else if (ink) {
            // Inkling-2-Vision keeps q/k/v separate and adds LayerScale.  Its
            // tensor names are `attn_out`, `ln1`/`ln2` (the upstream reference
            // uses ascending names, not the qwen-style attn_output/attn_ln).
            R.q = bind_vt(f, pre + "attn_q.weight");
            R.k = bind_vt(f, pre + "attn_k.weight");
            R.v = bind_vt(f, pre + "attn_v.weight");
            R.q_b = bind_f32_opt(f, pre + "attn_q.bias");
            R.k_b = bind_f32_opt(f, pre + "attn_k.bias");
            R.v_b = bind_f32_opt(f, pre + "attn_v.bias");
        } else {
            R.qkv = bind_vt(f, pre + "attn_qkv.weight");
            R.qkv_b = bind_f32_opt(f, pre + "attn_qkv.bias");
        }
        R.out = bind_vt(f, pre + "attn_out.weight");
        R.out_b = bind_f32_opt(f, pre + "attn_out.bias");
        R.up = bind_vt(f, pre + "ffn_up.weight");
        R.up_b = bind_f32_opt(f, pre + "ffn_up.bias");
        R.down = bind_vt(f, pre + "ffn_down.weight");
        R.down_b = bind_f32_opt(f, pre + "ffn_down.bias");
        if (ds) {
            // SwiGLU: silu(ffn_gate(x)) * ffn_up(x).  This file carries no FFN
            // biases, but bind them optionally so a sibling mmproj still runs.
            R.gate = bind_vt(f, pre + "ffn_gate.weight");
            R.gate_b = bind_f32_opt(f, pre + "ffn_gate.bias");
        }
        R.ln1 = bind_f32_opt(f, pre + "ln1.weight");
        R.ln1_b = bind_f32_opt(f, pre + "ln1.bias");
        R.ln2 = bind_f32_opt(f, pre + "ln2.weight");
        R.ln2_b = bind_f32_opt(f, pre + "ln2.bias");
        if (ink) {
            R.ls1 = bind_f32_opt(f, pre + "ls1.weight");
            R.ls2 = bind_f32_opt(f, pre + "ls2.weight");
        }
    }
    // The first projector layer is `mm.0` for the qwen towers and `mm.1` for
    // deepseek41v (the 3x3 unfold is the "mm.0") and inkling2v (whose
    // patch_merge is built into the token reorder, not a tensor).  Both are
    // stored in mm0.
    mm0 = bind_vt(f, (ds || ink) ? "mm.1.weight" : "mm.0.weight");
    mm0_b = bind_f32_opt(f, (ds || ink) ? "mm.1.bias" : "mm.0.bias");
    mm2 = bind_vt(f, "mm.2.weight");
    mm2_b = bind_f32_opt(f, "mm.2.bias");
    if (ink) {
        class_embd = bind_f32_opt(f, "v.class_embd");
        class_pos_embd = bind_f32_opt(f, "v.class_position_embd.weight");
        if (!class_embd || !class_pos_embd) {
            throw std::runtime_error("mmproj: inkling2v is missing its CLS embeddings");
        }
        cls_host.resize((size_t)hp.n_embd);
        for (int d = 0; d < hp.n_embd; d++) {
            cls_host[(size_t)d] = class_embd[d] + class_pos_embd[d];
        }
    }
    if (ds) {
        img_start = bind_f32_opt(f, "v.token_embd.img_start");
        img_end = bind_f32_opt(f, "v.token_embd.img_end");
        img_newline = bind_f32_opt(f, "v.image_newline");
    }

    // The Qwen2-VL mmproj's `clip.vision.feed_forward_length` says 896 (the text
    // hidden size) but ffn_up is [1280, 5120].  Trust the tensor for every
    // tower; a wrong width silently truncates the FFN.
    if (!raw.empty() && raw[0].up.N > 0) {
        hp.n_ff = raw[0].up.N;
    }

    lt.lap("hparams/tensor bind");
    const int E = hp.n_embd;
    const size_t kOffNone = (size_t)-1;
    const bool f32_all = si::env::flag("PF_VISION_F32");
    // PF_VISION_DEFER_QKV=0 builds the combined q|k|v f32 side blob at load, the
    // pre-optimisation behaviour (A/B only: it costs ~0.67 s and 0.63 GB).
    const bool defer_qkv = si::env::i32("PF_VISION_DEFER_QKV", 1) != 0;
    auto tsize = [](const vt & t) { return (size_t)t.N * (size_t)t.K; };
    auto wants_f32 = [&](const vt & t) { return f32_all && t.data && t.type != GGML_TYPE_F32; };

    // Reserve the exact side-blob size first; every converted tensor and the
    // qwen2vl combined qkv+bias is appended to it.
    size_t total = 0;
    for (const raw_layer & R : raw) {
        if (q2) {
            total += 3 * (size_t)E * (size_t)E; // the combined q/k/v matrix; the bias is separate
        } else if (ink) {
            for (const vt * t : {&R.q, &R.k, &R.v}) {
                if (wants_f32(*t)) {
                    total += tsize(*t);
                }
            }
        } else if (wants_f32(R.qkv)) {
            total += tsize(R.qkv);
        }
        for (const vt * t : {&R.out, &R.up, &R.down}) {
            if (wants_f32(*t)) {
                total += tsize(*t);
            }
        }
        if (wants_f32(R.gate)) {
            total += tsize(R.gate);
        }
    }
    for (const vt * t : {&mm0, &mm2}) {
        if (wants_f32(*t)) {
            total += tsize(*t);
        }
    }
    w32.reserve(total);
    w32_bytes = total * sizeof(float);
    if (q2) {
        qkv_b32.assign((size_t)hp.n_layer * 3 * (size_t)E, 0.f);
    }
    // Offsets are assigned against a cursor, not against w32.size(): the
    // qwen2vl q/k/v matrix is 3E*E floats per layer (~629 MB on MinerU's
    // tower) and is only needed by the host reference forward and the
    // vit_gemm fallback, so it is filled on demand (ensure_w32) unless the
    // PF_VISION_F32 diagnostic is on.
    size_t cursor = 0;
    auto append_vt = [&](const vt & t, bool fill) {
        const size_t off = cursor;
        cursor += tsize(t);
        if (fill) {
            if (w32.size() < cursor) {
                w32.resize(cursor);
            }
            for (int r = 0; r < t.N; r++) {
                for (int k = 0; k < t.K; k++) {
                    w32[off + (size_t)r * t.K + k] = vt_get(t, r, k);
                }
            }
        }
        return off;
    };

    std::vector<size_t> qkv_off((size_t)hp.n_layer, kOffNone), qkv_b_off((size_t)hp.n_layer, kOffNone);
    std::vector<size_t> q_off((size_t)hp.n_layer, kOffNone), k_off((size_t)hp.n_layer, kOffNone);
    std::vector<size_t> v_off((size_t)hp.n_layer, kOffNone);
    std::vector<size_t> out_off((size_t)hp.n_layer, kOffNone), up_off((size_t)hp.n_layer, kOffNone);
    std::vector<size_t> down_off((size_t)hp.n_layer, kOffNone);
    std::vector<size_t> gate_off((size_t)hp.n_layer, kOffNone);
    size_t mm0_off = kOffNone, mm2_off = kOffNone;

    for (int il = 0; il < hp.n_layer; il++) {
        const raw_layer & R = raw[(size_t)il];
        if (q2) {
            // One contiguous [3E][E] f32 qkv plus a [3E] bias: the decoder path
            // then runs one fused projection exactly like qwen3vl, and the
            // separate-tensor layout never reaches a kernel.  Only the bias is
            // filled here; the matrix is the deferred side blob.
            const size_t off = append_vt(vt{nullptr, GGML_TYPE_F32, E, 3 * E}, false);
            auto copy = [&](const vt & t, int dst0) {
                if (t.K != E || t.N != E) {
                    throw std::runtime_error("mmproj: qwen2vl q/k/v is not [E][E]");
                }
                for (int r = 0; r < E; r++) {
                    for (int k = 0; k < E; k++) {
                        w32[off + (size_t)(dst0 + r) * E + k] = vt_get(t, r, k);
                    }
                }
            };
            if (f32_all || !defer_qkv) {
                if (w32.size() < off + 3 * (size_t)E * (size_t)E) {
                    w32.resize(off + 3 * (size_t)E * (size_t)E);
                }
                copy(R.q, 0);
                copy(R.k, E);
                copy(R.v, 2 * E);
            }
            host_qkv.push_back(qkv_src{R.q, R.k, R.v, off});
            qkv_off[(size_t)il] = off;
            const size_t boff = (size_t)il * 3 * (size_t)E;
            for (int i = 0; i < E; i++) {
                qkv_b32[boff + i] = R.q_b ? R.q_b[i] : 0.f;
                qkv_b32[boff + E + i] = R.k_b ? R.k_b[i] : 0.f;
                qkv_b32[boff + 2 * E + i] = R.v_b ? R.v_b[i] : 0.f;
            }
            qkv_b_off[(size_t)il] = boff;
        } else if (ink) {
            // separate q/k/v; the device path runs three strided GEMMs, so no
            // fused f32 matrix is ever built (PF_VISION_F32 still converts
            // each tensor independently).
            if (wants_f32(R.q)) {
                q_off[(size_t)il] = append_vt(R.q, true);
            }
            if (wants_f32(R.k)) {
                k_off[(size_t)il] = append_vt(R.k, true);
            }
            if (wants_f32(R.v)) {
                v_off[(size_t)il] = append_vt(R.v, true);
            }
        } else if (wants_f32(R.qkv)) {
            qkv_off[(size_t)il] = append_vt(R.qkv, true);
        }
        if (wants_f32(R.out)) {
            out_off[(size_t)il] = append_vt(R.out, true);
        }
        if (wants_f32(R.up)) {
            up_off[(size_t)il] = append_vt(R.up, true);
        }
        if (wants_f32(R.down)) {
            down_off[(size_t)il] = append_vt(R.down, true);
        }
        if (wants_f32(R.gate)) {
            gate_off[(size_t)il] = append_vt(R.gate, true);
        }
    }
    if (wants_f32(mm0)) {
        mm0_off = append_vt(mm0, true);
    }
    if (wants_f32(mm2)) {
        mm2_off = append_vt(mm2, true);
    }
    if (cursor != total) {
        throw std::runtime_error("mmproj: internal f32 side-blob size mismatch");
    }
    w32_built = f32_all || !defer_qkv; // otherwise the deferred q/k/v matrix is filled on demand

    auto view = [&](size_t off, const vt & fallback) {
        return off == kOffNone ? fallback : vt{w32.data() + off, GGML_TYPE_F32, fallback.K, fallback.N};
    };

    lt.lap("f32 side blob (qkv relayout)");
    layers.resize((size_t)hp.n_layer);
    for (int il = 0; il < hp.n_layer; il++) {
        const raw_layer & R = raw[(size_t)il];
        vision_layer & L = layers[(size_t)il];
        if (q2) {
            L.qkv = vt{w32.data() + qkv_off[(size_t)il], GGML_TYPE_F32, E, 3 * E};
            L.qkv_b = qkv_b32.data() + qkv_b_off[(size_t)il];
        } else if (ink) {
            L.q = view(q_off[(size_t)il], R.q);
            L.k = view(k_off[(size_t)il], R.k);
            L.v = view(v_off[(size_t)il], R.v);
            L.q_b = R.q_b;
            L.k_b = R.k_b;
            L.v_b = R.v_b;
        } else {
            L.qkv = view(qkv_off[(size_t)il], R.qkv);
            L.qkv_b = R.qkv_b;
        }
        L.out = view(out_off[(size_t)il], R.out);
        L.out_b = R.out_b;
        L.up = view(up_off[(size_t)il], R.up);
        L.up_b = R.up_b;
        L.down = view(down_off[(size_t)il], R.down);
        L.down_b = R.down_b;
        L.gate = view(gate_off[(size_t)il], R.gate);
        L.gate_b = R.gate_b;
        L.ln1 = R.ln1;
        L.ln1_b = R.ln1_b;
        L.ln2 = R.ln2;
        L.ln2_b = R.ln2_b;
        L.ls1 = R.ls1;
        L.ls2 = R.ls2;
    }
    mm0 = view(mm0_off, mm0);
    mm2 = view(mm2_off, mm2);
    lt.total("load total");
}

// The deferred qwen2vl q|k|v f32 matrix: only the host reference forward and
// the vit_gemm fallback read it, and both are cold paths (the page's encoder
// runs every linear on the oneDNN int8 matmul, which converts q/k/v from the
// GGUF's own f16 tensors).
void vision_model::ensure_w32() const {
    if (w32_built) {
        return;
    }
    const int E = hp.n_embd;
    w32.resize(w32_bytes / sizeof(float));
    for (const qkv_src & S : host_qkv) {
        auto copy = [&](const vt & t, int dst0) {
            for (int r = 0; r < E; r++) {
                for (int k = 0; k < E; k++) {
                    w32[S.off + (size_t)(dst0 + r) * E + k] = vt_get(t, r, k);
                }
            }
        };
        copy(S.q, 0);
        copy(S.k, E);
        copy(S.v, 2 * E);
    }
    w32_built = true;
}

vision_model::~vision_model() {
    if (dev_q && weights.uploaded()) {
        weights.release(*dev_q);
    }
    free_dev_ptrs(dev_q, {d_w32, d_qkv_b32, d_patch_w, d_patch_in, d_pos, d_x, d_ln, d_qkv, d_attn, d_ffn, d_mm0,
                          d_merged, d_gate, d_grid, d_cls, d_pad_x, d_pad_out, d_pad_res});
    delete gemm;
    gemm = nullptr;
}

// One vision linear on the oneDNN int8 matmul, chunked to the activation
// scratch's row cap (the text model's largest batch, kMaxB*kMaxT).  Returns
// false when the weight is not registered on this instance, so the caller can
// run the old vit_gemm for it and stay correct.
bool vision_model::linear_dnnl(sycl::queue & q, const void * key, const float * x, int x_stride, int T, int K,
                               float * out, int out_stride, const float * residual, float alpha, int N) {
    (void)q;
    (void)N;
    if (!gemm || !key || T <= 0 || K <= 0) {
        return false;
    }
    if (!gemm->has_weight(key)) {
        return false;
    }
    const int kChunk = kMaxB * kMaxT;
    // 1 means "no padding" - m==1 takes dnnl_gemm's separate i8_grp_gemv_launch
    // and must never be routed through this ladder.
    static constexpr int kBuckets[] = {1, 64, 128, 256, 512, 1024};
    const bool bucket_on = vit_m_bucket_on();
    for (int t = 0; t < T; t += kChunk) {
        const int m = std::min(kChunk, T - t);
        int B = m;
        if (bucket_on && m > 1 && d_pad_x && d_pad_out && (!residual || d_pad_res) && pad_rows >= m) {
            for (int b : kBuckets) {
                if (b >= m && b <= pad_rows) {
                    B = b;
                    break;
                }
            }
        }
        // do_split=false: these are prefill-shaped calls (v.split must stay
        // false or gemm() would take the decode/verify nat_gemm branch, whose
        // activation form this quantizer did not produce).
        if (B != m) {
            // Rows are independent in the int8 GEMM, so a zero-filled tail
            // leaves every real row bit-identical.  All scratch is persistent
            // and sized for B rows; only the first m are copied back.
            vit_copy_launch(q, x + (size_t)t * x_stride, x_stride, d_pad_x, x_stride, m, K);
            for (int r = m; r < B; r++) {
                q.memset(d_pad_x + (size_t)r * x_stride, 0, (size_t)K * sizeof(float));
            }
            if (residual) {
                vit_copy_launch(q, residual + (size_t)t * out_stride, out_stride, d_pad_res, out_stride, m, N);
                for (int r = m; r < B; r++) {
                    q.memset(d_pad_res + (size_t)r * out_stride, 0, (size_t)N * sizeof(float));
                }
            }
            const act_view v = gemm->quantize(d_pad_x, nullptr, x_stride, x_stride, B, K, false);
            if (!v.valid()) {
                return false;
            }
            if (!gemm->gemm(v, key, residual ? d_pad_res : nullptr, alpha, B, K, d_pad_out, out_stride)) {
                return false;
            }
            vit_copy_launch(q, d_pad_out, out_stride, out + (size_t)t * out_stride, out_stride, m, N);
        } else {
            const act_view v = gemm->quantize(x + (size_t)t * x_stride, nullptr, x_stride, x_stride, m, K, false);
            if (!v.valid()) {
                return false;
            }
            if (!gemm->gemm(v, key, residual ? residual + (size_t)t * out_stride : nullptr, alpha, m, K,
                            out + (size_t)t * out_stride, out_stride)) {
                return false;
            }
        }
    }
    return true;
}

void vision_model::upload(sycl::queue & q) {
    vision_load_timer lt;
    pin_dev_queue(dev_q, q, "vision");
    if (weights.uploaded()) {
        return;
    }
    const int E = hp.n_embd;

    // The vision linears on the text model's oneDNN int8 path.  vit_gemm tiles
    // M in 32-token groups and re-reads each weight block per tile; at 5476
    // patches that is ~172 passes over every linear.  The oneDNN matmul reads
    // each weight once per <=1024-row chunk instead.  Registration is lazy:
    // only the M shapes actually asked for get a primitive (a page's content
    // crops all have different patch counts), so this does not create a ladder
    // of a thousand primitives per tensor.
    //
    // Registration runs *before* the blob copy because it decides what the
    // blob has to contain: once every linear is on the int8 path, the only
    // mmproj tensors a device kernel reads are the norms/biases (3.7 MB of the
    // 1.32 GB file), so the 1.28 GB of f16 linears is neither copied nor kept
    // resident.
    //
    // Per-tower default (all three are measured; docs/design/10-multimodal.md
    // and docs/PERFORMANCE.md carry the numbers and conditions):
    //  * qwen2vl: on.  Identical layout-page md5, self-check cos 0.9991, ~5x
    //    on the 1036x1036 page.
    //  * deepseek41v: on.  640x320 page 17.6 s -> ~1.7 s, cos 0.9996 vs clip
    //    (docs/PERFORMANCE.md §5.5); re-measured at the tower level 1305 ->
    //    146 ms on 324 patches with every linear registered.
    //  * qwen3vl: off.  Measured on the 27B / 2x A770 with a 1036x1036 page
    //    (5376 patches): 37915 -> 17490 ms (2.17x), but n_ff = 4304 is not a
    //    multiple of 32, so the `down` projection cannot register and the blob
    //    stays whole-file (326 MiB registered, "partial"; `down` alone is
    //    ~136 MiB).  The host/device probe moves to cos 0.9976 / rel-L2 7%
    //    (the exact path is 1.0 / 1.5e-5 and test_multimodal's 5e-3
    //    host/device check fails), and an OCR prompt on a newspaper page drops
    //    the masthead while the text
    //    body stays identical.  Opt-in (PF_VISION_DNNL=1) until `down` can join
    //    the int8 path and the deviation is re-checked, rather than moving the
    //    default of the reference (0.8B) tower on 27B-only evidence.
    bool all = false;
    // PF_VISION_COMPACT=0 restores the whole-file blob (fallback/debug A/B).
    const bool compact_ok = si::env::i32("PF_VISION_COMPACT", 1) != 0;
    const int dnnl_dflt =
        (kind == model_profile::vision_kind::qwen2vl || kind == model_profile::vision_kind::deepseek41v
         || kind == model_profile::vision_kind::inkling2v)
            ? 1
            : 0;
    const int dnnl_req = si::env::i32("PF_VISION_DNNL", dnnl_dflt);
    const bool m_bucket = vit_m_bucket_on();
    // The oneDNN instance is built on this queue.  A CPU queue (--device cpu)
    // would run the int8 matmul on oneDNN's CPU engine, which is both much
    // slower than vit_gemm for this tower and not the path the measurement was
    // taken on; keep the tower on vit_gemm there.  The GPU tower (a GPU queue)
    // gets the int8 path.
    if (dnnl_req != 0 && q.get_device().is_gpu()) {
        gemm = new dnnl_gemm(q);
        all = true;
        auto add = [&](const vt & w) {
            if (!w.data) {
                return;
            }
            if (!gemm->add_weight(w.data, w.data, w.type, w.K, w.N, /*eager=*/false)) {
                all = false;
            }
        };
        for (size_t il = 0; il < layers.size(); il++) {
            vision_layer & L = layers[il];
            bool qkv_ok = false;
            if (kind == model_profile::vision_kind::inkling2v) {
                // separate q/k/v projections (three strided GEMMs into the
                // shared [3E] row); register each independently.
                add(L.q);
                add(L.k);
                add(L.v);
                qkv_ok = true;
            } else if (kind == model_profile::vision_kind::qwen2vl && il < host_qkv.size()) {
                // q/k/v are three tensors and the kernel consumes one fused
                // [3E][E] projection.  Convert them straight from the GGUF
                // rather than from the 3E*E f32 copy that exists only for the
                // host path.
                const qkv_src & S = host_qkv[il];
                const void * srcs[3] = {S.q.data, S.k.data, S.v.data};
                const int rows[3] = {E, E, E};
                if (S.q.type == S.k.type && S.q.type == S.v.type && S.q.K == E && S.q.N == E
                    && S.k.K == E && S.k.N == E && S.v.K == E && S.v.N == E) {
                    // lazy: the tower's M values are per-crop patch counts (every
                    // content block differs), so a ladder cannot predict them -
                    // this is the same trade the other vision linears already
                    // make with eager=false.
                    qkv_ok = gemm->add_weight_blocks(L.qkv.data, srcs, rows, 3, S.q.type, E, 3 * E, /*lazy=*/true);
                }
                if (!qkv_ok) {
                    // mixed types/shapes: build the f32 copy and take the old route
                    ensure_w32();
                }
            }
            if (!qkv_ok) {
                add(L.qkv);
            }
            add(L.out);
            add(L.up);
            add(L.down);
            add(L.gate);
        }
        add(mm0);
        add(mm2);
        gemm->report_load("vision");
        lt.lap("int8 convert (add_weight)");
        if (si::env::flag("PF_VISION_TIME")) {
            si::logf("[vtime] dnnl vision: %s, %.1f MiB int8 weights\n", all ? "on" : "partial",
                    (double)gemm->weight_bytes() / 1048576.0);
        }
    } else if (dnnl_req != 0) {
        si::logf("[vision] PF_VISION_DNNL needs a GPU queue; using vit_gemm\n");
    }

    // PF_VIT_M_BUCKET scratch.  Every x/out/residual argument of linear_dnnl is
    // sized to exactly T rows, so padding needs separate USM; encode_device is
    // not in a graph, so allocate here (once per model) rather than per call.
    // Bound on cols: every linear's K and N is also its x/out row stride at all
    // call sites (qkv E->3E, out E->E, up E->ff, down ff->E, merger hidden->N,
    // proj N->proj_dim); the patch projection stays on vit_gemm and never calls
    // linear_dnnl.  max(K,N) over all registered weights therefore covers it.
    if (gemm && m_bucket) {
        int cols = std::max({1, patch_K, hp.n_embd, hp.n_ff, hp.proj_dim});
        for (const vision_layer & L : layers) {
            cols = std::max(cols, std::max({L.qkv.K, L.qkv.N, L.q.K, L.q.N, L.k.K, L.k.N, L.v.K, L.v.N, L.out.K,
                                            L.out.N, L.up.K, L.up.N, L.down.K, L.down.N, L.gate.K, L.gate.N}));
        }
        cols = std::max(cols, std::max({mm0.K, mm0.N, mm2.K, mm2.N}));
        pad_rows = kMaxB * kMaxT;
        pad_cols = cols;
        d_pad_x = sycl::malloc_device<float>((size_t)pad_rows * pad_cols, q);
        d_pad_out = sycl::malloc_device<float>((size_t)pad_rows * pad_cols, q);
        d_pad_res = sycl::malloc_device<float>((size_t)pad_rows * pad_cols, q);
        if (!d_pad_x || !d_pad_out || !d_pad_res) {
            throw std::runtime_error("vision: M-bucket scratch allocation failed");
        }
        lt.lap("m-bucket scratch");
    }

    // Weight blob.  Compact when every linear is on the int8 path; otherwise
    // the whole file is mapped 1:1 so a vit_gemm fallback can still read any
    // tensor at its GGUF offset.
    if (all && compact_ok) {
        // the host-side tensor each linear was converted from
        std::vector<const void *> linear;
        for (size_t il = 0; il < layers.size(); il++) {
            if (kind == model_profile::vision_kind::qwen2vl && il < host_qkv.size()) {
                linear.push_back(host_qkv[il].q.data);
                linear.push_back(host_qkv[il].k.data);
                linear.push_back(host_qkv[il].v.data);
            }
        }
        for (const vision_layer & L : layers) {
            for (const vt * t : {&L.out, &L.up, &L.down}) {
                linear.push_back(t->data);
            }
            if (L.gate.data) {
                linear.push_back(L.gate.data);
            }
            if (kind == model_profile::vision_kind::qwen2vl) {
                // q/k/v were pushed above from host_qkv
            } else if (kind == model_profile::vision_kind::inkling2v) {
                linear.push_back(L.q.data);
                linear.push_back(L.k.data);
                linear.push_back(L.v.data);
            } else {
                linear.push_back(L.qkv.data);
            }
        }
        linear.push_back(mm0.data);
        linear.push_back(mm2.data);
        auto is_linear = [&](const void * p) {
            for (const void * q2p : linear) {
                if (q2p == p) {
                    return true;
                }
            }
            return false;
        };
        size_t need = 0;
        std::vector<weight_span> spans;
        for (const gguf_tensor_info & t : gguf.tensors) {
            if (!t.data || t.nbytes() == 0 || is_linear(t.data)) {
                continue;
            }
            spans.push_back(weight_span{t.data, (size_t)t.nbytes(), need});
            need += (size_t)t.nbytes();
        }
        weights.upload_spans(std::move(spans), need, q, "mmproj ");
    } else {
        weights.upload_contiguous(gguf.map_base, gguf.map_size, q, "mmproj ");
        // a fallback reads the qwen2vl q/k/v through w32, so that copy must
        // exist and be resident
        if (!host_qkv.empty()) {
            ensure_w32();
        }
        if (!w32.empty()) {
            d_w32 = sycl::malloc_device<float>(w32.size(), q);
            if (!d_w32) {
                throw std::runtime_error("mmproj side-blob device allocation failed");
            }
            q.memcpy(d_w32, w32.data(), w32.size() * sizeof(float)).wait();
            lt.lap("f32 side blob H2D");
        }
    }
    lt.lap("blob H2D");
    // PF_VISION_F32 (or a mixed compact set) leaves device kernels reading the
    // f32 mirror; it must be resident whichever blob route was taken.
    if (!w32.empty() && !d_w32) {
        d_w32 = sycl::malloc_device<float>(w32.size(), q);
        if (!d_w32) {
            throw std::runtime_error("mmproj side-blob device allocation failed");
        }
        q.memcpy(d_w32, w32.data(), w32.size() * sizeof(float)).wait();
    }
    if (!qkv_b32.empty()) {
        d_qkv_b32 = sycl::malloc_device<float>(qkv_b32.size(), q);
        if (!d_qkv_b32) {
            throw std::runtime_error("mmproj qkv-bias allocation failed");
        }
        q.memcpy(d_qkv_b32, qkv_b32.data(), qkv_b32.size() * sizeof(float)).wait();
    }
    lt.total("upload total");
}

vision_input vision_model::make_input(const vision_model & vm, const mm_image & img) {
    vision_input in;
    in.chw = img.chw.data();
    in.width = img.width;
    in.height = img.height;
    in.pw = img.width / vm.hp.patch_size;
    in.ph = img.height / vm.hp.patch_size;
    in.n_patches = in.pw * in.ph;
    if (vm.kind == model_profile::vision_kind::deepseek41v) {
        // The 3x3 merge pads the patch grid UP to a multiple of 3, so the grid
        // is ceil(pw/3) x ceil(ph/3), and the emitted block is
        // n_llm_h*(n_llm_w+1)+2 rows with the start/newline/end sentinels.
        // `n_pos` is the whole block: DeepSeek consumes plain 1-D positions.
        const int r = vm.hp.merge > 0 ? vm.hp.merge : 3;
        in.n_llm_w = (in.pw + r - 1) / r;
        in.n_llm_h = (in.ph + r - 1) / r;
        in.n_grid = in.n_llm_w * in.n_llm_h;
        in.out_w = in.n_llm_w;
        in.out_h = in.n_llm_h;
        in.n_out = in.n_llm_h * (in.n_llm_w + 1) + 2;
        in.n_pos = in.n_out;
    } else {
        in.out_w = in.pw / vm.hp.merge;
        in.out_h = in.ph / vm.hp.merge;
        in.n_out = in.out_w * in.out_h;
        // The inkling2v text trunk carries no M-RoPE: its prompt positions are
        // plain 1-D token indices (the model-owned forward ignores `mrope`
        // entirely), so each emitted image token consumes one position.
        in.n_pos = vm.kind == model_profile::vision_kind::inkling2v ? in.n_out : std::max(in.out_w, in.out_h);
    }
    return in;
}

void vision_model::build_raw_patches(const vision_input & in, std::vector<float> & x) const {
    const int P = hp.patch_size;
    const int M = hp.merge;
    const int np = in.n_patches;
    x.assign((size_t)np * patch_K, 0.f);
    int tok = 0;
    for (int my = 0; my < in.out_h; my++) {
        for (int mx = 0; mx < in.out_w; mx++) {
            for (int dy = 0; dy < M; dy++) {
                for (int dx = 0; dx < M; dx++) {
                    const int py = my * M + dy;
                    const int px = mx * M + dx;
                    float * xt = x.data() + (size_t)tok * patch_K;
                    int i = 0;
                    for (int c = 0; c < 3; c++) {
                        const float * plane = in.chw + (size_t)c * in.width * in.height;
                        for (int kh = 0; kh < P; kh++) {
                            const float * row = plane + (size_t)(py * P + kh) * in.width + px * P;
                            for (int kw = 0; kw < P; kw++, i++) {
                                xt[i] = row[kw];
                            }
                        }
                    }
                    tok++;
                }
            }
        }
    }
}

void vision_model::build_pos_emb(const vision_input & in, std::vector<float> & out) const {
    const int E = hp.n_embd;
    const int M = hp.merge;
    const int n_side = hp.n_pos_side;
    const int np = in.n_patches;
    out.assign((size_t)np * E, 0.f);
    if (!pos_embd) {
        return;
    }
    int tok = 0;
    for (int my = 0; my < in.out_h; my++) {
        for (int mx = 0; mx < in.out_w; mx++) {
            for (int dy = 0; dy < M; dy++) {
                for (int dx = 0; dx < M; dx++) {
                    const int py = my * M + dy;
                    const int px = mx * M + dx;
                    float * xt = out.data() + (size_t)tok * E;
                    if (in.pw == n_side && in.ph == n_side) {
                        const float * pe = pos_embd + (size_t)(py * n_side + px) * E;
                        for (int d = 0; d < E; d++) {
                            xt[d] = pe[d];
                        }
                    } else {
                        for (int d = 0; d < E; d++) {
                            pos_sample(pos_embd, n_side, E, d, in.pw, in.ph, px, py, xt[d]);
                        }
                    }
                    tok++;
                }
            }
        }
    }
}

void vision_model::build_patch_input(const vision_input & in, std::vector<float> & x) const {
    const int P = hp.patch_size;
    const int E = hp.n_embd;
    const int M = hp.merge;
    const int n_side = hp.n_pos_side;
    const int np = in.n_patches;
    x.assign((size_t)np * E, 0.f);

    // patch embedding + learned position embeddings, in merged token order.
    // The row is `patch_K` wide (zero-padded past patch_elems), matching the
    // padded patch_w rows the device GEMM reads.
    std::vector<float> pv(patch_K, 0.f);
    int tok = 0;
    for (int my = 0; my < in.out_h; my++) {
        for (int mx = 0; mx < in.out_w; mx++) {
            for (int dy = 0; dy < M; dy++) {
                for (int dx = 0; dx < M; dx++) {
                    const int py = my * M + dy;
                    const int px = mx * M + dx;
                    int i = 0;
                    for (int c = 0; c < 3; c++) {
                        const float * plane = in.chw + (size_t)c * in.width * in.height;
                        for (int kh = 0; kh < P; kh++) {
                            const float * row = plane + (size_t)(py * P + kh) * in.width + px * P;
                            for (int kw = 0; kw < P; kw++, i++) {
                                pv[i] = row[kw];
                            }
                        }
                    }
                    float * xt = x.data() + (size_t)tok * E;
                    for (int o = 0; o < E; o++) {
                        const float * w = patch_w.data() + (size_t)o * patch_K;
                        float acc = patch_b ? patch_b[o] : 0.f;
                        for (int k = 0; k < patch_K; k++) {
                            acc += w[k] * pv[k];
                        }
                        xt[o] = acc;
                    }
                    // the position embedding is permuted with the same reorder,
                    // so sample it at the original (py, px) patch coordinate
                    if (pos_embd) {
                        if (in.pw == n_side && in.ph == n_side) {
                            const float * pe = pos_embd + (size_t)(py * n_side + px) * E;
                            for (int d = 0; d < E; d++) {
                                xt[d] += pe[d];
                            }
                        } else {
                            for (int d = 0; d < E; d++) {
                                float v = 0;
                                pos_sample(pos_embd, n_side, E, d, in.pw, in.ph, px, py, v);
                                xt[d] += v;
                            }
                        }
                    }
                    tok++;
                }
            }
        }
    }
}

bool vision_model::runnable(std::string * why) const {
    auto fail = [&](const std::string & m) {
        if (why) {
            *why = m;
        }
        return false;
    };
    if (hp.n_layer <= 0 || hp.n_embd <= 0 || hp.n_head <= 0 || hp.n_ff <= 0 || hp.patch_size <= 0) {
        return fail("vision: incomplete tower geometry");
    }
    // The attention kernel is instantiated per head width.  qwen3vl uses 64/72;
    // qwen2vl's 80-wide head has its own correct BQ=16 instantiation;
    // deepseek41v is 16x64.
    if (kind == model_profile::vision_kind::deepseek41v) {
        if (hp.n_embd != 1024 || hp.n_head != 16 || hp.head_dim != 64 || hp.n_ff != 2816) {
            return fail("vision: deepseek41v implements only 1024 embd / 16x64 heads / 2816 FFN (got "
                        + std::to_string(hp.n_embd) + " / " + std::to_string(hp.n_head) + "x"
                        + std::to_string(hp.head_dim) + " / " + std::to_string(hp.n_ff) + ")");
        }
        if (hp.patch_size != 14 || hp.merge != 3 || hp.proj_dim != 5120) {
            return fail("vision: deepseek41v implements only patch 14 / merge 3 / projection 5120");
        }
        if (!img_start || !img_end || !img_newline) {
            return fail("vision: deepseek41v is missing its sentinel embeddings");
        }
    } else if (kind == model_profile::vision_kind::inkling2v) {
        // The tower's 2-D RoPE splits head_dim in half (32 dims per axis), so
        // head_dim must be even and the half must be a power-of-two frequency
        // count; this file is 16x64 / 1024 embd / 4096 FFN, patch 20 merge 2.
        if (hp.n_embd != 1024 || hp.n_head != 16 || hp.head_dim != 64 || hp.n_ff != 4096) {
            return fail("vision: inkling2v implements only 1024 embd / 16x64 heads / 4096 FFN (got "
                        + std::to_string(hp.n_embd) + " / " + std::to_string(hp.n_head) + "x"
                        + std::to_string(hp.head_dim) + " / " + std::to_string(hp.n_ff) + ")");
        }
        if (hp.patch_size != 20 || hp.merge != 2 || hp.proj_dim != 2304) {
            return fail("vision: inkling2v implements only patch 20 / merge 2 / projection 2304");
        }
        if (!pos_embd || hp.n_pos_side <= 0 || !pre_ln || !class_embd || !class_pos_embd) {
            return fail("vision: inkling2v is missing its position/pre_ln/CLS tensors");
        }
    } else if (kind == model_profile::vision_kind::qwen2vl) {
        if (hp.head_dim != 80) {
            return fail("vision: qwen2vl implements only the 80-wide head (got " + std::to_string(hp.head_dim) + ")");
        }
        if (hp.patch_size != 14 || hp.merge != 2) {
            return fail("vision: qwen2vl implements only patch 14 / merge 2");
        }
    } else if (hp.head_dim != 64 && hp.head_dim != 72) {
        return fail("vision: unsupported head_dim " + std::to_string(hp.head_dim) + " (the encoder implements 64, 72 and 80)");
    }
    const int E = hp.n_embd;
    if ((int)layers.size() != hp.n_layer) {
        return fail("vision: missing block weights");
    }
    for (const vision_layer & L : layers) {
        if (kind == model_profile::vision_kind::inkling2v) {
            if (!L.q.data || !L.k.data || !L.v.data || L.q.K != E || L.q.N != E || L.k.K != E || L.k.N != E
                || L.v.K != E || L.v.N != E) {
                return fail("vision: an inkling2v block is missing a q/k/v projection");
            }
            if (!L.out.data || !L.up.data || !L.down.data || !L.ls1 || !L.ls2) {
                return fail("vision: an inkling2v block is missing a weight or its LayerScale");
            }
            if (L.up.K != E || L.up.N != hp.n_ff || L.down.K != hp.n_ff || L.down.N != E) {
                return fail("vision: an inkling2v FFN shape mismatch");
            }
            continue;
        }
        if (!L.qkv.data || L.qkv.N != 3 * E || L.qkv.K != E || !L.out.data || !L.up.data || !L.down.data) {
            return fail("vision: a block is missing a weight or its qkv is not [3E][E]");
        }
        if (kind == model_profile::vision_kind::deepseek41v && (!L.gate.data || L.gate.K != E || L.gate.N != hp.n_ff)) {
            return fail("vision: a deepseek41v block is missing its SwiGLU gate");
        }
    }
    if (mm0.K != hp.merge * hp.merge * E || mm2.K != mm0.N || mm2.N != hp.proj_dim) {
        return fail("vision: projector shape mismatch");
    }
    return true;
}

// Raw patch vectors in *raster* order (t = py*pw + px), which is the order
// the reference's reshape to [n_embd, nx, ny] and its 2D positions use.  The
// generic build_raw_patches walks the merged (2x2/3x3) order instead.  The row
// is `patch_K` wide (zero-padded past 3*P*P) for the device GEMM.
void ds41_build_raw_patches(const vision_model & vm, const vision_input & in, std::vector<float> & x) {
    const int P = vm.hp.patch_size;
    const int np = in.n_patches;
    x.assign((size_t)np * vm.patch_K, 0.f);
    par(np, [&](int t) {
        const int py = in.pw > 0 ? t / in.pw : 0;
        const int px = in.pw > 0 ? t % in.pw : 0;
        float * xt = x.data() + (size_t)t * vm.patch_K;
        int i = 0;
        for (int c = 0; c < 3; c++) {
            const float * plane = in.chw + (size_t)c * in.width * in.height;
            for (int kh = 0; kh < P; kh++) {
                const float * row = plane + (size_t)(py * P + kh) * in.width + px * P;
                for (int kw = 0; kw < P; kw++, i++) {
                    xt[i] = row[kw];
                }
            }
        }
    });
}

// Host reference forward for deepseek41v.  The qwen reference in encode_host
// below shares the layer skeleton, but the differences are structural:
// RMSNorm instead of LayerNorm, SwiGLU instead of GELU, raster patch order,
// the 3x3 unfold + 2-layer aligner, and the reading-order sentinel block.
void encode_host_ds(const vision_model & vm, const vision_input & in, std::vector<float> & out) {
    const vision_hparams & hp = vm.hp;
    const int E = hp.n_embd;
    const int ff = hp.n_ff;
    const int HD = hp.head_dim;
    const int NH = hp.n_head;
    const int np = in.n_patches;
    const int r = hp.merge;
    const int nw = in.n_llm_w, nh = in.n_llm_h, ngrid = in.n_grid;
    if (np <= 0 || ngrid <= 0) {
        throw std::runtime_error("vision: empty patch grid");
    }
    if (!vm.runnable()) {
        std::string why;
        vm.runnable(&why);
        throw std::runtime_error(why);
    }

    std::vector<float> raw;
    ds41_build_raw_patches(vm, in, raw);
    std::vector<float> x((size_t)np * E);
    par(np, [&](int t) {
        const float * src = raw.data() + (size_t)t * vm.patch_K;
        float * dst = x.data() + (size_t)t * E;
        for (int o = 0; o < E; o++) {
            dst[o] = (vm.patch_b ? vm.patch_b[o] : 0.f)
                     + isa().dot_f32(vm.patch_w.data() + (size_t)o * vm.patch_K, src, vm.patch_K);
        }
    });

    std::vector<float> tmp((size_t)np * E);
    std::vector<float> qkv((size_t)np * 3 * E);
    std::vector<float> attn((size_t)np * E);
    std::vector<float> gatebuf((size_t)np * ff);
    std::vector<float> upbuf((size_t)np * ff);
    std::vector<float> downbuf((size_t)np * E);

    const float rope_scale = std::pow(hp.rope_base, -2.0f / (float)(HD / 2));
    const float scale = 1.0f / std::sqrt((float)HD);

    for (int il = 0; il < hp.n_layer; il++) {
        const vision_layer & L = vm.layers[(size_t)il];
        for (int t = 0; t < np; t++) {
            ds41_rms_norm(x.data() + (size_t)t * E, L.ln1, tmp.data() + (size_t)t * E, E, hp.eps);
        }
        ds41_matmul_all(L.qkv, L.qkv_b, tmp.data(), qkv.data(), np);
        // 2D vision RoPE: 32 half-split pairs; 0-15 row, 16-31 column
        for (int t = 0; t < np; t++) {
            const int py = in.pw > 0 ? t / in.pw : 0;
            const int px = in.pw > 0 ? t % in.pw : 0;
            float * qt = qkv.data() + (size_t)t * 3 * E;
            for (int h = 0; h < NH; h++) {
                float * q = qt + h * HD;
                float * k = qt + E + h * HD;
                for (int ic = 0; ic < HD / 2; ic++) {
                    const int sec = ic / (HD / 4);
                    const int p = ic % (HD / 4);
                    const int pos = sec == 0 ? py : px;
                    const float theta = pos * std::pow(rope_scale, (float)p);
                    const float c = std::cos(theta), s = std::sin(theta);
                    const float q0 = q[ic], q1 = q[ic + HD / 2];
                    q[ic] = q0 * c - q1 * s;
                    q[ic + HD / 2] = q0 * s + q1 * c;
                    const float k0 = k[ic], k1 = k[ic + HD / 2];
                    k[ic] = k0 * c - k1 * s;
                    k[ic + HD / 2] = k0 * s + k1 * c;
                }
            }
        }
        // Bidirectional attention.  Parallelised over (head, query block): the
        // per-query score row is a local buffer, and each task writes disjoint
        // output rows.  A single-threaded loop here would dominate the host
        // path on a full page (np is 5476 for a 1036x1036 image).
        const int chunks = 8;
        par(NH * chunks, [&](int task) {
            const int h = task / chunks;
            const int cb = task % chunks;
            const int t_begin = np * cb / chunks;
            const int t_end = np * (cb + 1) / chunks;
            std::vector<float> sc((size_t)np);
            for (int t0 = t_begin; t0 < t_end; t0++) {
                const float * q = qkv.data() + (size_t)t0 * 3 * E + h * HD;
                float mx = -INFINITY;
                for (int t1 = 0; t1 < np; t1++) {
                    const float * k = qkv.data() + (size_t)t1 * 3 * E + E + h * HD;
                    float acc = 0;
                    for (int d = 0; d < HD; d++) {
                        acc += q[d] * k[d];
                    }
                    acc *= scale;
                    sc[(size_t)t1] = acc;
                    if (acc > mx) {
                        mx = acc;
                    }
                }
                double sum = 0;
                for (int t1 = 0; t1 < np; t1++) {
                    sc[(size_t)t1] = std::exp(sc[(size_t)t1] - mx);
                    sum += sc[(size_t)t1];
                }
                const float inv = (float)(1.0 / sum);
                float * o = attn.data() + (size_t)t0 * E + h * HD;
                for (int d = 0; d < HD; d++) {
                    o[d] = 0;
                }
                for (int t1 = 0; t1 < np; t1++) {
                    const float p = sc[(size_t)t1] * inv;
                    const float * v = qkv.data() + (size_t)t1 * 3 * E + 2 * E + h * HD;
                    for (int d = 0; d < HD; d++) {
                        o[d] += p * v[d];
                    }
                }
            }
        });
        ds41_matmul_all(L.out, L.out_b, attn.data(), tmp.data(), np);
        for (size_t i = 0; i < x.size(); i++) {
            x[i] += tmp[i];
        }
        for (int t = 0; t < np; t++) {
            ds41_rms_norm(x.data() + (size_t)t * E, L.ln2, tmp.data() + (size_t)t * E, E, hp.eps);
        }
        ds41_matmul_all(L.gate, L.gate_b, tmp.data(), gatebuf.data(), np);
        ds41_matmul_all(L.up, L.up_b, tmp.data(), upbuf.data(), np);
        for (size_t i = 0; i < upbuf.size(); i++) {
            const float g = gatebuf[i];
            upbuf[i] = (g / (1.0f + std::exp(-g))) * upbuf[i];
        }
        ds41_matmul_all(L.down, L.down_b, upbuf.data(), downbuf.data(), np);
        for (size_t i = 0; i < x.size(); i++) {
            x[i] += downbuf[i];
        }
    }
    for (int t = 0; t < np; t++) {
        ds41_rms_norm(x.data() + (size_t)t * E, vm.post_ln, tmp.data() + (size_t)t * E, E, hp.eps);
    }
    x.swap(tmp);

    // 3x3 unfold on the patch grid zero-padded to multiples of 3.  The k order
    // is the reference's im2col: k = channel*9 + kh*3 + kw.
    const int K9 = r * r * E;
    std::vector<float> fe((size_t)ngrid * K9, 0.f);
    for (int cy = 0; cy < nh; cy++) {
        for (int cx = 0; cx < nw; cx++) {
            float * dst = fe.data() + (size_t)(cy * nw + cx) * K9;
            for (int c = 0; c < E; c++) {
                for (int kh = 0; kh < r; kh++) {
                    const int py = cy * r + kh;
                    if (py >= in.ph) {
                        continue;
                    }
                    for (int kw = 0; kw < r; kw++) {
                        const int px = cx * r + kw;
                        if (px >= in.pw) {
                            continue;
                        }
                        dst[c * (r * r) + kh * r + kw] = x[((size_t)py * in.pw + px) * E + c];
                    }
                }
            }
        }
    }
    std::vector<float> h1((size_t)ngrid * vm.mm0.N);
    ds41_matmul_all(vm.mm0, vm.mm0_b, fe.data(), h1.data(), ngrid);
    for (size_t i = 0; i < h1.size(); i++) {
        const float v = h1[i];
        h1[i] = 0.5f * v * (1.0f + std::erf(v * 0.7071067811865476f));
    }
    std::vector<float> grid((size_t)ngrid * hp.proj_dim);
    ds41_matmul_all(vm.mm2, vm.mm2_b, h1.data(), grid.data(), ngrid);

    // Reading-order block: [start] then each row's cells + [newline], [end].
    const int P = hp.proj_dim;
    const int n_out = in.n_out;
    out.assign((size_t)n_out * P, 0.f);
    std::memcpy(out.data(), vm.img_start, sizeof(float) * P);
    int row = 1;
    for (int rr = 0; rr < nh; rr++) {
        for (int cc = 0; cc < nw; cc++) {
            std::memcpy(out.data() + (size_t)row * P, grid.data() + (size_t)(rr * nw + cc) * P, sizeof(float) * P);
            row++;
        }
        std::memcpy(out.data() + (size_t)row * P, vm.img_newline, sizeof(float) * P);
        row++;
    }
    std::memcpy(out.data() + (size_t)row * P, vm.img_end, sizeof(float) * P);
    row++;
    if (row != n_out) {
        throw std::runtime_error("vision: deepseek41v block length mismatch");
    }
}

// Host reference forward for inkling2v.  Mirrors mtmd_graph_inkling2v:
//   conv patch embed + resized position embedding -> prepend
//   cls = class_embd + class_position_embd -> pre_ln -> 23 blocks of
//   (LayerNorm -> q/k/v+biases -> axial 2D RoPE -> bidirectional attention ->
//   out -> *ls1 + residual) and (LayerNorm -> up+gelu_erf+down+biases -> *ls2
//   + residual) -> drop CLS -> 2x2 merge -> mm.1 -> gelu_erf -> mm.2.
// The patch tokens are laid out in the tower's merged order from the start;
// attention is permutation equivariant and the RoPE/position lookups follow the
// token, so the result equals the reference's raster-order ViT followed by its
// patch_merge_permute.
void encode_host_inkling(const vision_model & vm, const vision_input & in, std::vector<float> & out) {
    const vision_hparams & hp = vm.hp;
    const int E = hp.n_embd;
    const int ff = hp.n_ff;
    const int HD = hp.head_dim;
    const int NH = hp.n_head;
    const int np = in.n_patches;
    if (np <= 0 || in.n_out <= 0) {
        throw std::runtime_error("vision: empty patch grid");
    }
    if (!vm.runnable()) {
        std::string why;
        vm.runnable(&why);
        throw std::runtime_error(why);
    }
    const int n_tok = np + 1; // CLS first
    std::vector<float> patch;
    vm.build_patch_input(in, patch); // patch conv + learned position, merged order

    std::vector<float> x((size_t)n_tok * E);
    std::memcpy(x.data(), vm.cls_host.data(), (size_t)E * sizeof(float));
    std::memcpy(x.data() + E, patch.data(), patch.size() * sizeof(float));
    std::vector<float> xn((size_t)n_tok * E);
    std::vector<float> qkv((size_t)n_tok * 3 * E);
    std::vector<float> attn((size_t)n_tok * E);
    std::vector<float> up((size_t)n_tok * ff);
    std::vector<float> down((size_t)n_tok * E);
    std::vector<float> scores((size_t)n_tok);

    for (int t = 0; t < n_tok; t++) {
        layer_norm(x.data() + (size_t)t * E, vm.pre_ln, vm.pre_ln_b, xn.data() + (size_t)t * E, E, hp.eps);
    }
    x.swap(xn);

    const float scale = 1.0f / std::sqrt((float)HD);
    for (int il = 0; il < hp.n_layer; il++) {
        const vision_layer & L = vm.layers[(size_t)il];
        for (int t = 0; t < n_tok; t++) {
            layer_norm(x.data() + (size_t)t * E, L.ln1, L.ln1_b, xn.data() + (size_t)t * E, E, hp.eps);
        }
        inkling_matmul(L.q, L.q_b, xn.data(), qkv.data(), 3 * E, n_tok);
        inkling_matmul(L.k, L.k_b, xn.data(), qkv.data() + E, 3 * E, n_tok);
        inkling_matmul(L.v, L.v_b, xn.data(), qkv.data() + 2 * E, 3 * E, n_tok);
        cpu_inkling2v_rope(qkv.data(), 3 * E, n_tok, NH, HD, in.out_w, hp.merge, hp.rope_base);
        for (int h = 0; h < NH; h++) {
            for (int t0 = 0; t0 < n_tok; t0++) {
                const float * q = qkv.data() + (size_t)t0 * 3 * E + h * HD;
                float mx = -INFINITY;
                for (int t1 = 0; t1 < n_tok; t1++) {
                    const float * k = qkv.data() + (size_t)t1 * 3 * E + E + h * HD;
                    float acc = 0;
                    for (int d = 0; d < HD; d++) {
                        acc += q[d] * k[d];
                    }
                    acc *= scale;
                    scores[(size_t)t1] = acc;
                    if (acc > mx) {
                        mx = acc;
                    }
                }
                double sum = 0;
                for (int t1 = 0; t1 < n_tok; t1++) {
                    scores[(size_t)t1] = std::exp(scores[(size_t)t1] - mx);
                    sum += scores[(size_t)t1];
                }
                const float inv = (float)(1.0 / sum);
                float * o = attn.data() + (size_t)t0 * E + h * HD;
                for (int d = 0; d < HD; d++) {
                    o[d] = 0;
                }
                for (int t1 = 0; t1 < n_tok; t1++) {
                    const float p = scores[(size_t)t1] * inv;
                    const float * v = qkv.data() + (size_t)t1 * 3 * E + 2 * E + h * HD;
                    for (int d = 0; d < HD; d++) {
                        o[d] += p * v[d];
                    }
                }
            }
        }
        inkling_matmul(L.out, L.out_b, attn.data(), xn.data(), E, n_tok);
        cpu_inkling2v_scale_add(x.data(), E, xn.data(), E, L.ls1, n_tok, E);
        for (int t = 0; t < n_tok; t++) {
            layer_norm(x.data() + (size_t)t * E, L.ln2, L.ln2_b, xn.data() + (size_t)t * E, E, hp.eps);
        }
        inkling_matmul(L.up, L.up_b, xn.data(), up.data(), ff, n_tok);
        gelu_erf(up.data(), n_tok * ff);
        inkling_matmul(L.down, L.down_b, up.data(), down.data(), E, n_tok);
        cpu_inkling2v_scale_add(x.data(), E, down.data(), E, L.ls2, n_tok, E);
    }

    // Drop the CLS row: the patch block is already in 2x2-merge order, so the
    // merger's C contiguous rows per output token are exactly x + E.
    const float * fe = x.data() + E;
    std::vector<float> h1((size_t)in.n_out * vm.mm0.N);
    inkling_matmul(vm.mm0, vm.mm0_b, fe, h1.data(), vm.mm0.N, in.n_out);
    gelu_erf(h1.data(), (int)h1.size());
    out.assign((size_t)in.n_out * hp.proj_dim, 0.f);
    inkling_matmul(vm.mm2, vm.mm2_b, h1.data(), out.data(), hp.proj_dim, in.n_out);
}

void vision_model::encode_host(const vision_input & in, std::vector<float> & out) const {
    if (kind == model_profile::vision_kind::deepseek41v) {
        encode_host_ds(*this, in, out);
        return;
    }
    if (kind == model_profile::vision_kind::inkling2v) {
        encode_host_inkling(*this, in, out);
        return;
    }
    // the qwen2vl q|k|v f32 matrix is deferred; the host reference forward reads it
    ensure_w32();
    const int E = hp.n_embd;
    const int M = hp.merge;
    const int ff = hp.n_ff;
    const int np = in.n_patches;

    std::vector<float> x;
    build_patch_input(in, x);

    // ---- transformer layers ----
    const int HD = hp.head_dim;
    const int NH = hp.n_head;
    // the same base the device path hands vit_rope_launch (hp.rope_base, from
    // clip.vision.rope_theta): hardcoding 10000 here made the reference diverge
    // from the GPU for any mmproj that sets a different theta
    const float rope_scale = std::pow(hp.rope_base, -2.0f / (float)(HD / 2));
    std::vector<float> qkv((size_t)np * 3 * E);
    std::vector<float> attn((size_t)np * E);
    std::vector<float> tmp((size_t)np * E);
    std::vector<float> upbuf((size_t)np * ff);
    std::vector<float> downbuf((size_t)np * E);
    std::vector<float> scores((size_t)np);

    const bool dbg_mm = si::env::flag("PF_MM_DIAG");
    auto fph = [&](const char * tag, const std::vector<float> & v, size_t n) {
        if (!dbg_mm) {
            return;
        }
        double sm = 0, sq = 0, mx = 0;
        for (size_t i = 0; i < n; i++) {
            sm += v[i];
            sq += (double) v[i] * v[i];
            mx = std::max(mx, std::fabs((double) v[i]));
        }
        si::logf("[mm] host %-12s sum=%.5f sumsq=%.5f max=%.5f\n", tag, sm, sq, mx);
    };
    for (int il = 0; il < hp.n_layer; il++) {
        const vision_layer & L = layers[il];
        // ln1
        for (int t = 0; t < np; t++) {
            layer_norm(x.data() + (size_t)t * E, L.ln1, L.ln1_b, tmp.data() + (size_t)t * E, E, hp.eps);
        }
        if (il == 0) {
            fph("ln1", tmp, (size_t) np * E);
        }
        // fused qkv + rope on Q/K
        matmul_all(L.qkv, L.qkv_b, tmp.data(), qkv.data(), np);
        if (il == 0) {
            fph("qkv", qkv, (size_t) np * 3 * E);
        }
        // token -> patch coordinates in the original grid (merged order)
        auto patch_xy = [&](int t, int & px, int & py) {
            const int m = t / (M * M);
            const int sub = t % (M * M);
            const int my = m / in.out_w, mx = m % in.out_w;
            px = mx * M + sub % M;
            py = my * M + sub / M;
        };
        for (int t = 0; t < np; t++) {
            int px, py;
            patch_xy(t, px, py);
            float * qt = qkv.data() + (size_t)t * 3 * E;
            for (int h = 0; h < NH; h++) {
                float * q = qt + h * HD;
                float * k = qt + E + h * HD;
                for (int ic = 0; ic < HD / 2; ic++) {
                    // four sections of HD/4 pairs each (so {16,16,16,16} at
                    // HD=64): the exponent restarts at each section boundary.
                    // Hardcoding 16 made this agree with vit_rope_launch only at
                    // HD=64 - every projector with a different head dim put the
                    // section split in a different place on the two sides, and
                    // the device looked wrong instead.
                    const int sec = ic / (HD / 4);
                    const int p = ic % (HD / 4);
                    const int pos = sec == 0 ? py : px;
                    const float theta = pos * std::pow(rope_scale, (float)p);
                    const float c = std::cos(theta), s = std::sin(theta);
                    const float q0 = q[ic], q1 = q[ic + HD / 2];
                    q[ic] = q0 * c - q1 * s;
                    q[ic + HD / 2] = q0 * s + q1 * c;
                    const float k0 = k[ic], k1 = k[ic + HD / 2];
                    k[ic] = k0 * c - k1 * s;
                    k[ic + HD / 2] = k0 * s + k1 * c;
                }
            }
        }
        if (il == 0) {
            fph("qkv_rope", qkv, (size_t) np * 3 * E);
        }
        // bidirectional attention per head
        const float scale = 1.0f / std::sqrt((float)HD);
        for (int h = 0; h < NH; h++) {
            for (int t0 = 0; t0 < np; t0++) {
                const float * q = qkv.data() + (size_t)t0 * 3 * E + h * HD;
                float mx = -INFINITY;
                for (int t1 = 0; t1 < np; t1++) {
                    const float * k = qkv.data() + (size_t)t1 * 3 * E + E + h * HD;
                    float acc = 0;
                    for (int d = 0; d < HD; d++) {
                        acc += q[d] * k[d];
                    }
                    acc *= scale;
                    scores[t1] = acc;
                    if (acc > mx) {
                        mx = acc;
                    }
                }
                double sum = 0;
                for (int t1 = 0; t1 < np; t1++) {
                    scores[t1] = std::exp(scores[t1] - mx);
                    sum += scores[t1];
                }
                const float inv = (float)(1.0 / sum);
                float * o = attn.data() + (size_t)t0 * E + h * HD;
                for (int d = 0; d < HD; d++) {
                    o[d] = 0;
                }
                for (int t1 = 0; t1 < np; t1++) {
                    const float p = scores[t1] * inv;
                    const float * v = qkv.data() + (size_t)t1 * 3 * E + 2 * E + h * HD;
                    for (int d = 0; d < HD; d++) {
                        o[d] += p * v[d];
                    }
                }
            }
        }
        if (il == 0) {
            fph("attn", attn, (size_t) np * E);
        }
        // attn_out projection + residual
        matmul_all(L.out, L.out_b, attn.data(), tmp.data(), np);
        for (size_t i = 0; i < x.size(); i++) {
            x[i] += tmp[i];
        }
        if (il == 0) {
            fph("x_after_attn", x, (size_t) np * E);
        }
        // ln2 + ffn (up -> gelu -> down) + residual
        for (int t = 0; t < np; t++) {
            layer_norm(x.data() + (size_t)t * E, L.ln2, L.ln2_b, tmp.data() + (size_t)t * E, E, hp.eps);
        }
        if (il == 0) {
            fph("ln2", tmp, (size_t) np * E);
        }
        matmul_all(L.up, L.up_b, tmp.data(), upbuf.data(), np);
        for (int t = 0; t < np; t++) {
            if (kind == model_profile::vision_kind::qwen2vl) {
                float * v = upbuf.data() + (size_t)t * ff;
                for (int i = 0; i < ff; i++) {
                    v[i] = v[i] / (1.0f + std::exp(-1.702f * v[i]));
                }
            } else {
                gelu_tanh(upbuf.data() + (size_t)t * ff, ff);
            }
        }
        if (il == 0) {
            fph("ffn_up", upbuf, (size_t) np * ff);
        }
        matmul_all(L.down, L.down_b, upbuf.data(), downbuf.data(), np);
        for (size_t i = 0; i < x.size(); i++) {
            x[i] += downbuf[i];
        }
        if (il == 0) {
            fph("x_after_ffn", x, (size_t) np * E);
        }
    }

    if (post_ln) {
        for (int t = 0; t < np; t++) {
            layer_norm(x.data() + (size_t)t * E, post_ln, post_ln_b, tmp.data() + (size_t)t * E, E, hp.eps);
        }
        x.swap(tmp);
    }

    // ---- multimodal projector: concat 4 patches, mm.0 -> gelu -> mm.2 ----
    const int C = M * M;
    const int hidden = C * E;
    std::vector<float> fe((size_t)in.n_out * hidden);
    for (int m = 0; m < in.n_out; m++) {
        for (int i = 0; i < C; i++) {
            const float * src = x.data() + (size_t)(m * C + i) * E;
            std::memcpy(fe.data() + ((size_t)m * C + i) * E, src, sizeof(float) * E);
        }
    }
    std::vector<float> h1((size_t)in.n_out * mm0.N);
    matmul_all(mm0, mm0_b, fe.data(), h1.data(), in.n_out);
    for (int m = 0; m < in.n_out; m++) {
        float * h = h1.data() + (size_t)m * mm0.N;
        if (kind == model_profile::vision_kind::qwen2vl) {
            for (int i = 0; i < mm0.N; i++) {
                h[i] = 0.5f * h[i] * (1.0f + std::erf(h[i] * 0.7071067811865476f));
            }
        } else {
            gelu_tanh(h, mm0.N);
        }
    }
    out.assign((size_t)in.n_out * hp.proj_dim, 0.f);
    matmul_all(mm2, mm2_b, h1.data(), out.data(), in.n_out);
}

// ---------------------------------------------------------------------------
// Device forward.  Mirrors encode_host one-to-one: patch GEMM, then per layer
// LayerNorm -> fused QKV -> bias -> 2D RoPE -> attention -> output GEMM
// (residual) -> LayerNorm -> FFN up -> bias -> GELU -> FFN down (residual), then
// post LayerNorm and the 2x2 merger (concat is a stride reinterpretation).
// ---------------------------------------------------------------------------
// Device forward for deepseek41v.  Reuses the shared vit_* kernels for every
// linear, RoPE and attention, and the three ds41_* kernels for RMSNorm, the 3x3
// unfold and the sentinel assembly.
void encode_device_ds(vision_model & vm, sycl::queue & q, const vision_input & in, float * d_out) {
    pin_dev_queue(vm.dev_q, q, "vision");
    const vision_hparams & hp = vm.hp;
    const int E = hp.n_embd;
    const int ff = hp.n_ff;
    const int HD = hp.head_dim;
    const int NH = hp.n_head;
    const int np = in.n_patches;
    const int nw = in.n_llm_w, nh = in.n_llm_h, ngrid = in.n_grid;
    if (np <= 0 || ngrid <= 0 || in.n_out <= 0) {
        throw std::runtime_error("vision: empty patch grid");
    }
    if (np > kMaxImgPatches) {
        throw std::runtime_error("vision: image needs " + std::to_string(np) + " patch tokens (max "
                                 + std::to_string(kMaxImgPatches) + ")");
    }
    if (!vm.runnable()) {
        std::string why;
        vm.runnable(&why);
        throw std::runtime_error(why);
    }
    vm.upload(q);

    if (!vm.d_patch_w) {
        vm.d_patch_w = sycl::malloc_device((size_t)E * vm.patch_K * sizeof(float), q);
        if (!vm.d_patch_w) {
            throw std::runtime_error("vision: patch weight allocation failed");
        }
        q.memcpy(vm.d_patch_w, vm.patch_w.data(), (size_t)E * vm.patch_K * sizeof(float));
    }
    if (vm.scratch_patches < np || !vm.d_gate || !vm.d_grid) {
        auto fre = [&](void * p) {
            if (p) {
                sycl::free(p, q);
            }
        };
        fre(vm.d_patch_in);
        fre(vm.d_x);
        fre(vm.d_ln);
        fre(vm.d_qkv);
        fre(vm.d_attn);
        fre(vm.d_ffn);
        fre(vm.d_mm0);
        fre(vm.d_gate);
        fre(vm.d_grid);
        vm.d_patch_in = (float *)sycl::malloc_device((size_t)np * vm.patch_K * 4, q);
        vm.d_x = (float *)sycl::malloc_device((size_t)np * E * 4, q);
        vm.d_ln = (float *)sycl::malloc_device((size_t)np * E * 4, q);
        vm.d_qkv = (float *)sycl::malloc_device((size_t)np * 3 * E * 4, q);
        vm.d_attn = (float *)sycl::malloc_device((size_t)np * E * 4, q);
        vm.d_ffn = (float *)sycl::malloc_device((size_t)np * ff * 4, q);
        vm.d_gate = (float *)sycl::malloc_device((size_t)np * ff * 4, q);
        vm.d_mm0 = (float *)sycl::malloc_device((size_t)in.n_out * 9 * E * 4, q);
        vm.d_grid = (float *)sycl::malloc_device((size_t)in.n_out * hp.proj_dim * 4, q);
        if (!vm.d_patch_in || !vm.d_x || !vm.d_ln || !vm.d_qkv || !vm.d_attn || !vm.d_ffn || !vm.d_gate || !vm.d_mm0
            || !vm.d_grid) {
            throw std::runtime_error("vision: device scratch allocation failed");
        }
        vm.scratch_patches = np;
    }

    auto devf = [&](const float * p) { return (const float *)vm.dev_ptr(p); };
    auto linear = [&](const vt & W, const float * x, int x_stride, int T, float * out, int out_stride,
                      const float * residual, float alpha, int N) {
        if (!vm.linear_dnnl(q, W.data, x, x_stride, T, W.K, out, out_stride, residual, alpha, N)) {
            vit_gemm_launch(q, vm.dev_ptr(W.data), W.type, W.N, W.K, x, x_stride, out, out_stride, T, alpha, residual);
        }
    };

    vision_stage_timer vt(si::env::flag("PF_VISION_TIME"));
    const auto t_all0 = std::chrono::high_resolution_clock::now();

    std::vector<float> pin;
    ds41_build_raw_patches(vm, in, pin);
    q.memcpy(vm.d_patch_in, pin.data(), pin.size() * sizeof(float));

    // patch embedding (14x14 stride-14 conv) + bias
    vit_gemm_launch(q, vm.d_patch_w, GGML_TYPE_F32, E, vm.patch_K, vm.d_patch_in, vm.patch_K, vm.d_x, E, np, 1.f,
                    nullptr);
    if (vm.patch_b) {
        vit_add_bias_launch(q, vm.d_x, E, devf(vm.patch_b), np, E);
    }
    vt.lap(q, vt.patch);

    const float scale = 1.0f / std::sqrt((float)HD);
    for (int il = 0; il < hp.n_layer; il++) {
        const vision_layer & L = vm.layers[(size_t)il];
        ds41_rmsnorm_launch(q, vm.d_x, E, devf(L.ln1), vm.d_ln, E, np, E, hp.eps);
        vt.lap_layer(q, vt.ln1);
        linear(L.qkv, vm.d_ln, E, np, vm.d_qkv, 3 * E, nullptr, 1.f, 3 * E);
        if (L.qkv_b) {
            vit_add_bias_launch(q, vm.d_qkv, 3 * E, devf(L.qkv_b), np, 3 * E);
        }
        vt.lap_layer(q, vt.qkv);
        vit_rope_launch(q, vm.d_qkv, 3 * E, np, NH, HD, in.pw, 1, hp.rope_base);
        vt.lap_layer(q, vt.rope);
        vit_attn_launch(q, vm.d_qkv, 3 * E, vm.d_attn, E, np, NH, HD, scale);
        vt.lap_layer(q, vt.attn);
        if (L.out_b) {
            vit_add_bias_launch(q, vm.d_x, E, devf(L.out_b), np, E);
        }
        linear(L.out, vm.d_attn, E, np, vm.d_x, E, vm.d_x, 1.f, E);
        vt.lap_layer(q, vt.out);

        ds41_rmsnorm_launch(q, vm.d_x, E, devf(L.ln2), vm.d_ln, E, np, E, hp.eps);
        vt.lap_layer(q, vt.ln2);
        linear(L.gate, vm.d_ln, E, np, vm.d_gate, ff, nullptr, 1.f, ff);
        if (L.gate_b) {
            vit_add_bias_launch(q, vm.d_gate, ff, devf(L.gate_b), np, ff);
        }
        vt.lap_layer(q, vt.up);
        linear(L.up, vm.d_ln, E, np, vm.d_ffn, ff, nullptr, 1.f, ff);
        if (L.up_b) {
            vit_add_bias_launch(q, vm.d_ffn, ff, devf(L.up_b), np, ff);
        }
        vit_silu_mul_launch(q, vm.d_gate, vm.d_ffn, ff, vm.d_ffn, np, ff);
        vt.lap_layer(q, vt.act);
        if (L.down_b) {
            vit_add_bias_launch(q, vm.d_x, E, devf(L.down_b), np, E);
        }
        linear(L.down, vm.d_ffn, ff, np, vm.d_x, E, vm.d_x, 1.f, E);
        vt.lap_layer(q, vt.down);
    }

    ds41_rmsnorm_launch(q, vm.d_x, E, devf(vm.post_ln), vm.d_ln, E, np, E, hp.eps);
    vt.lap(q, vt.post_ln);

    // 3x3 unfold -> mm.1 (+ erf GELU) -> mm.2 -> reading-order sentinel block
    ds41_unfold_launch(q, vm.d_ln, in.pw, in.ph, nw, nh, E, vm.d_mm0);
    linear(vm.mm0, vm.d_mm0, 9 * E, ngrid, vm.d_grid, vm.mm0.N, nullptr, 1.f, vm.mm0.N);
    if (vm.mm0_b) {
        vit_add_bias_launch(q, vm.d_grid, vm.mm0.N, devf(vm.mm0_b), ngrid, vm.mm0.N);
    }
    vit_gelu_errf_launch(q, vm.d_grid, ngrid * vm.mm0.N);
    linear(vm.mm2, vm.d_grid, vm.mm0.N, ngrid, vm.d_mm0, hp.proj_dim, nullptr, 1.f, hp.proj_dim);
    if (vm.mm2_b) {
        vit_add_bias_launch(q, vm.d_mm0, hp.proj_dim, devf(vm.mm2_b), ngrid, hp.proj_dim);
    }
    vt.lap(q, vt.mm);
    ds41_assemble_launch(q, vm.d_mm0, nw, nh, hp.proj_dim, devf(vm.img_start), devf(vm.img_end),
                         devf(vm.img_newline), d_out);
    q.wait();
    if (vt.on) {
        const double total =
            std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t_all0).count();
        si::logf(
                "[vtime] ds41v np=%d n_out=%d L=%d: total=%.1f ms | patch=%.1f merger=%.1f post_ln=%.2f | "
                "layers=%.1f (ln1=%.1f qkv=%.1f rope=%.1f attn=%.1f out=%.1f ln2=%.1f gate_up=%.1f act=%.1f "
                "down=%.1f)\n",
                np, in.n_out, hp.n_layer, total, vt.patch, vt.mm, vt.post_ln, vt.layers, vt.ln1, vt.qkv, vt.rope,
                vt.attn, vt.out, vt.ln2, vt.up, vt.act, vt.down);
    }
}

// Device forward for inkling2v.  Reuses every shared vit_* kernel (patch GEMM,
// LayerNorm, GEMM, erf GELU, bidirectional attention, projector) plus the two
// inkling2v helpers.  The only structural difference from the qwen path is the
// CLS row (prepended before pre_ln, dropped before the merger) and LayerScale.
void encode_device_inkling(vision_model & vm, sycl::queue & q, const vision_input & in, float * d_out) {
    pin_dev_queue(vm.dev_q, q, "vision");
    const vision_hparams & hp = vm.hp;
    const int E = hp.n_embd;
    const int ff = hp.n_ff;
    const int HD = hp.head_dim;
    const int NH = hp.n_head;
    const int np = in.n_patches;
    const int n_tok = np + 1; // CLS + patches
    const int hidden = hp.merge * hp.merge * E;
    if (np <= 0 || in.n_out <= 0) {
        throw std::runtime_error("vision: empty patch grid");
    }
    if (np > kMaxImgPatches) {
        throw std::runtime_error("vision: image needs " + std::to_string(np) + " patch tokens (max "
                                 + std::to_string(kMaxImgPatches) + ")");
    }
    if (!vm.runnable()) {
        std::string why;
        vm.runnable(&why);
        throw std::runtime_error(why);
    }
    vm.upload(q);

    if (!vm.d_patch_w) {
        vm.d_patch_w = sycl::malloc_device((size_t)E * vm.patch_K * sizeof(float), q);
        if (!vm.d_patch_w) {
            throw std::runtime_error("vision: patch weight allocation failed");
        }
        q.memcpy(vm.d_patch_w, vm.patch_w.data(), (size_t)E * vm.patch_K * sizeof(float));
    }
    if (vm.scratch_patches < np || !vm.d_cls) {
        auto fre = [&](void * p) {
            if (p) {
                sycl::free(p, q);
            }
        };
        fre(vm.d_patch_in);
        fre(vm.d_pos);
        fre(vm.d_x);
        fre(vm.d_ln);
        fre(vm.d_qkv);
        fre(vm.d_attn);
        fre(vm.d_ffn);
        fre(vm.d_mm0);
        fre(vm.d_cls);
        vm.d_patch_in = (float *)sycl::malloc_device((size_t)np * vm.patch_K * 4, q);
        vm.d_pos = (float *)sycl::malloc_device((size_t)np * E * 4, q);
        vm.d_x = (float *)sycl::malloc_device((size_t)n_tok * E * 4, q);
        vm.d_ln = (float *)sycl::malloc_device((size_t)n_tok * E * 4, q);
        vm.d_qkv = (float *)sycl::malloc_device((size_t)n_tok * 3 * E * 4, q);
        vm.d_attn = (float *)sycl::malloc_device((size_t)n_tok * E * 4, q);
        vm.d_ffn = (float *)sycl::malloc_device((size_t)n_tok * ff * 4, q);
        vm.d_mm0 = (float *)sycl::malloc_device((size_t)in.n_out * vm.mm0.N * 4, q);
        vm.d_cls = (float *)sycl::malloc_device((size_t)E * 4, q);
        if (!vm.d_patch_in || !vm.d_pos || !vm.d_x || !vm.d_ln || !vm.d_qkv || !vm.d_attn || !vm.d_ffn || !vm.d_mm0
            || !vm.d_cls) {
            throw std::runtime_error("vision: device scratch allocation failed");
        }
        q.memcpy(vm.d_cls, vm.cls_host.data(), (size_t)E * sizeof(float));
        vm.scratch_patches = np;
    }

    auto devf = [&](const float * p) { return (const float *)vm.dev_ptr(p); };
    auto linear = [&](const vt & W, const float * x, int x_stride, int T, float * out, int out_stride,
                      const float * residual, float alpha, int N) {
        if (!vm.linear_dnnl(q, W.data, x, x_stride, T, W.K, out, out_stride, residual, alpha, N)) {
            vit_gemm_launch(q, vm.dev_ptr(W.data), W.type, W.N, W.K, x, x_stride, out, out_stride, T, alpha, residual);
        }
    };

    vision_stage_timer vt(si::env::flag("PF_VISION_TIME"));
    const auto t_all0 = std::chrono::high_resolution_clock::now();

    std::vector<float> pin, pos;
    vm.build_raw_patches(in, pin);
    vm.build_pos_emb(in, pos);
    q.memcpy(vm.d_patch_in, pin.data(), pin.size() * sizeof(float));
    q.memcpy(vm.d_pos, pos.data(), pos.size() * sizeof(float));

    // patch embedding into row 1, then bias + learned position (row 0 is CLS)
    vit_gemm_launch(q, vm.d_patch_w, GGML_TYPE_F32, E, vm.patch_K, vm.d_patch_in, vm.patch_K, vm.d_x + E, E, np, 1.f,
                    nullptr);
    if (vm.patch_b) {
        vit_add_bias_launch(q, vm.d_x + E, E, devf(vm.patch_b), np, E);
    }
    vit_add_launch(q, vm.d_x + E, E, vm.d_pos, E, np, E);
    vit_copy_launch(q, vm.d_cls, E, vm.d_x, E, 1, E);
    vt.lap(q, vt.patch);

    // pre-LayerNorm; the normalized stream becomes the residual (swap roles)
    vit_layernorm_launch(q, vm.d_x, E, devf(vm.pre_ln), devf(vm.pre_ln_b), vm.d_ln, E, n_tok, E, hp.eps);
    float * x = vm.d_ln;
    float * xn = vm.d_x;
    vt.lap(q, vt.ln1);

    const float scale = 1.0f / std::sqrt((float)HD);
    for (int il = 0; il < hp.n_layer; il++) {
        const vision_layer & L = vm.layers[(size_t)il];
        vit_layernorm_launch(q, x, E, devf(L.ln1), devf(L.ln1_b), xn, E, n_tok, E, hp.eps);
        vt.lap_layer(q, vt.ln1);
        linear(L.q, xn, E, n_tok, vm.d_qkv, 3 * E, nullptr, 1.f, E);
        linear(L.k, xn, E, n_tok, vm.d_qkv + E, 3 * E, nullptr, 1.f, E);
        linear(L.v, xn, E, n_tok, vm.d_qkv + 2 * E, 3 * E, nullptr, 1.f, E);
        if (L.q_b) {
            vit_add_bias_launch(q, vm.d_qkv, 3 * E, devf(L.q_b), n_tok, E);
        }
        if (L.k_b) {
            vit_add_bias_launch(q, vm.d_qkv + E, 3 * E, devf(L.k_b), n_tok, E);
        }
        if (L.v_b) {
            vit_add_bias_launch(q, vm.d_qkv + 2 * E, 3 * E, devf(L.v_b), n_tok, E);
        }
        vt.lap_layer(q, vt.qkv);
        inkling2v_rope_launch(q, vm.d_qkv, 3 * E, n_tok, NH, HD, in.out_w, hp.merge, hp.rope_base);
        vt.lap_layer(q, vt.rope);
        vit_attn_launch(q, vm.d_qkv, 3 * E, vm.d_attn, E, n_tok, NH, HD, scale);
        vt.lap_layer(q, vt.attn);
        linear(L.out, vm.d_attn, E, n_tok, xn, E, nullptr, 1.f, E);
        if (L.out_b) {
            vit_add_bias_launch(q, xn, E, devf(L.out_b), n_tok, E);
        }
        inkling2v_scale_add_launch(q, x, E, xn, E, devf(L.ls1), n_tok, E);
        vt.lap_layer(q, vt.out);

        vit_layernorm_launch(q, x, E, devf(L.ln2), devf(L.ln2_b), xn, E, n_tok, E, hp.eps);
        vt.lap_layer(q, vt.ln2);
        linear(L.up, xn, E, n_tok, vm.d_ffn, ff, nullptr, 1.f, ff);
        if (L.up_b) {
            vit_add_bias_launch(q, vm.d_ffn, ff, devf(L.up_b), n_tok, ff);
        }
        vit_gelu_errf_launch(q, vm.d_ffn, n_tok * ff);
        vt.lap_layer(q, vt.act);
        linear(L.down, vm.d_ffn, ff, n_tok, xn, E, nullptr, 1.f, E);
        if (L.down_b) {
            vit_add_bias_launch(q, xn, E, devf(L.down_b), n_tok, E);
        }
        inkling2v_scale_add_launch(q, x, E, xn, E, devf(L.ls2), n_tok, E);
        vt.lap_layer(q, vt.down);
    }

    // drop CLS: x + E is already in 2x2-merge order, C rows per output token
    linear(vm.mm0, x + E, hidden, in.n_out, vm.d_mm0, vm.mm0.N, nullptr, 1.f, vm.mm0.N);
    if (vm.mm0_b) {
        vit_add_bias_launch(q, vm.d_mm0, vm.mm0.N, devf(vm.mm0_b), in.n_out, vm.mm0.N);
    }
    vit_gelu_errf_launch(q, vm.d_mm0, in.n_out * vm.mm0.N);
    linear(vm.mm2, vm.d_mm0, vm.mm0.N, in.n_out, d_out, hp.proj_dim, nullptr, 1.f, hp.proj_dim);
    if (vm.mm2_b) {
        vit_add_bias_launch(q, d_out, hp.proj_dim, devf(vm.mm2_b), in.n_out, hp.proj_dim);
    }
    vt.lap(q, vt.mm);
    q.wait();
    if (vt.on) {
        const double total =
            std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t_all0).count();
        si::logf(
                "[vtime] inkling2v np=%d n_out=%d L=%d: total=%.1f ms | patch=%.1f merger=%.1f pre_ln=%.2f | "
                "layers=%.1f (ln1=%.1f qkv=%.1f rope=%.1f attn=%.1f out=%.1f ln2=%.1f up=%.1f act=%.1f "
                "down=%.1f)\n",
                np, in.n_out, hp.n_layer, total, vt.patch, vt.mm, vt.ln1, vt.layers, vt.ln1, vt.qkv, vt.rope, vt.attn,
                vt.out, vt.ln2, vt.up, vt.act, vt.down);
    }
}

void vision_model::encode_device(sycl::queue & q, const vision_input & in, float * d_out) {
    if (kind == model_profile::vision_kind::deepseek41v) {
        encode_device_ds(*this, q, in, d_out);
        return;
    }
    if (kind == model_profile::vision_kind::inkling2v) {
        encode_device_inkling(*this, q, in, d_out);
        return;
    }
    // The single-image entry point is now a special case of the batched one so
    // the two paths cannot drift: every kernel and guard lives in
    // encode_device_batch below.
    const int out_rows[1] = {0};
    encode_device_batch(q, &in, 1, out_rows, d_out);
}

void vision_model::encode_device_batch(sycl::queue & q, const vision_input * ins, int n_ins, const int * out_rows,
                                       float * d_out) {
    if (n_ins <= 0 || !ins || !out_rows || !d_out) {
        throw std::runtime_error("vision: bad batched encode arguments");
    }
    if (kind == model_profile::vision_kind::deepseek41v || kind == model_profile::vision_kind::inkling2v) {
        throw std::runtime_error("vision: batched encode is not supported for this tower");
    }
    pin_dev_queue(dev_q, q, "vision");
    const int E = hp.n_embd;
    const int ff = hp.n_ff;
    const int HD = hp.head_dim;
    const int NH = hp.n_head;
    const int M = hp.merge;
    const int C = M * M;
    const int hidden = C * E;

    // Every guard the single-image path applied is still applied per crop.  The
    // totals bound the scratch allocation and the caller's d_out capacity.
    std::vector<int> patch_off(n_ins), merge_off(n_ins);
    int T = 0, n_out_total = 0;
    for (int i = 0; i < n_ins; i++) {
        const vision_input & in = ins[i];
        if (in.n_patches <= 0 || in.n_out <= 0) {
            throw std::runtime_error("vision: empty patch grid");
        }
        if (in.n_patches > kMaxImgPatches) {
            throw std::runtime_error("vision: image needs " + std::to_string(in.n_patches) + " patch tokens (max "
                                     + std::to_string(kMaxImgPatches) + ")");
        }
        // ask runnable() rather than repeating HD != 64 here, so the query a
        // caller uses to decide "can I run this at all" and the throw cannot
        // disagree
        if (!runnable()) {
            std::string why;
            runnable(&why);
            throw std::runtime_error(why);
        }
        if (out_rows[i] < 0 || (size_t) out_rows[i] + in.n_out > (size_t) kMaxImgTokens) {
            throw std::runtime_error("vision: batch output rows exceed kMaxImgTokens");
        }
        // The merger reads d_ln in output order (C rows per merged token), so
        // a crop's patch rows must be exactly C*n_out for its slice to line up
        // with patch_off.  mm_image_preprocess aligns width/height to
        // patch_size*merge, so every real crop satisfies this; a non-aligned
        // crop is refused rather than silently reading another crop's rows.
        if (n_ins > 1 && in.n_patches != C * in.n_out) {
            throw std::runtime_error("vision: batched encode needs merge-aligned grids (np == merge^2*n_out)");
        }
        patch_off[i] = T;
        merge_off[i] = n_out_total;
        T += in.n_patches;
        n_out_total += in.n_out;
    }
    if (n_out_total > kMaxImgTokens || T > C * kMaxImgTokens) {
        throw std::runtime_error("vision: batched patch/token count outside the scratch budget");
    }

    // The single-image path (encode_device -> n_ins=1, out_rows[0]=0) writes
    // mm2 straight into the caller's buffer: no scratch scatter, no extra
    // allocation.  Keep it byte-for-byte the old path when the batch knob is
    // off.  Only a real multi-crop encode needs the contiguous merger buffer.
    const bool direct = n_ins == 1 && out_rows[0] == 0;

    if (!weights.uploaded()) {
        upload(q);
    }
    if (!d_patch_w) {
        d_patch_w = sycl::malloc_device((size_t)E * patch_K * sizeof(float), q);
        if (!d_patch_w) {
            throw std::runtime_error("vision: patch weight allocation failed");
        }
        q.memcpy(d_patch_w, patch_w.data(), (size_t)E * patch_K * sizeof(float));
    }

    // Scratch grows to the TOTAL rows, not to a single crop's np.  scratch_out
    // tracks the merger rows separately so a smaller-patch batch with more
    // output blocks still reallocates d_mm0 / d_merged.
    if (scratch_patches < T || scratch_out < n_out_total || (!direct && !d_merged)) {
        auto fre = [&](void * p) {
            if (p) {
                sycl::free(p, q);
            }
        };
        fre(d_patch_in);
        fre(d_x);
        fre(d_ln);
        fre(d_qkv);
        fre(d_attn);
        fre(d_ffn);
        fre(d_mm0);
        fre(d_pos);
        if (!direct) {
            fre(d_merged);
            d_merged = nullptr;
        }
        d_patch_in = (float *)sycl::malloc_device((size_t)T * patch_K * 4, q);
        d_pos = (float *)sycl::malloc_device((size_t)T * E * 4, q);
        d_x = (float *)sycl::malloc_device((size_t)T * E * 4, q);
        d_ln = (float *)sycl::malloc_device((size_t)T * E * 4, q);
        d_qkv = (float *)sycl::malloc_device((size_t)T * 3 * E * 4, q);
        d_attn = (float *)sycl::malloc_device((size_t)T * E * 4, q);
        d_ffn = (float *)sycl::malloc_device((size_t)T * ff * 4, q);
        d_mm0 = (float *)sycl::malloc_device((size_t)n_out_total * hidden * 4, q);
        if (!direct) {
            d_merged = (float *)sycl::malloc_device((size_t)n_out_total * hp.proj_dim * 4, q);
        }
        if (si::env::flag("PF_MM_DIAG")) {
            si::logf(
                    "[mm] scratch n=%d T=%d E=%d ff=%d hidden=%d n_out=%d patch_K=%d -> patch_in %.1f qkv %.1f "
                    "ffn %.1f mm0 %.1f MiB\n",
                    n_ins, T, E, ff, hidden, n_out_total, patch_K, T * (double) patch_K * 4 / 1048576.0,
                    T * 3.0 * E * 4 / 1048576.0, T * (double) ff * 4 / 1048576.0,
                    n_out_total * (double) hidden * 4 / 1048576.0);
        }
        if (!d_patch_in || !d_pos || !d_x || !d_ln || !d_qkv || !d_attn || !d_ffn || !d_mm0
            || (!direct && !d_merged)) {
            throw std::runtime_error("vision: device scratch allocation failed");
        }
        scratch_patches = T;
        scratch_out = n_out_total;
    }

    auto devf = [&](const float * p) { return (const float *)dev_ptr(p); };

    vision_stage_timer vt(si::env::flag("PF_VISION_TIME"));
    const auto t_all0 = std::chrono::high_resolution_clock::now();

    // Concatenate every crop's raw patches and position embedding into the
    // shared scratch.  build_raw_patches / build_pos_emb are unchanged; their
    // output is copied at the crop's patch offset.
    const bool has_pos = pos_embd != nullptr;
    std::vector<float> pin((size_t)T * patch_K, 0.f), pos;
    if (has_pos) {
        pos.assign((size_t)T * E, 0.f);
    }
    for (int i = 0; i < n_ins; i++) {
        std::vector<float> one;
        build_raw_patches(ins[i], one);
        std::memcpy(pin.data() + (size_t)patch_off[i] * patch_K, one.data(), one.size() * sizeof(float));
        if (has_pos) {
            build_pos_emb(ins[i], one);
            std::memcpy(pos.data() + (size_t)patch_off[i] * E, one.data(), one.size() * sizeof(float));
        }
    }
    q.memcpy(d_patch_in, pin.data(), pin.size() * sizeof(float));
    if (has_pos) {
        q.memcpy(d_pos, pos.data(), pos.size() * sizeof(float));
    }

    // patch embedding: out[N=E, K=patch_K], then patch bias + position embedding
    vit_gemm_launch(q, d_patch_w, GGML_TYPE_F32, E, patch_K, d_patch_in, patch_K, d_x, E, T, 1.f, nullptr);
    if (patch_b) {
        vit_add_bias_launch(q, d_x, E, devf(patch_b), T, E);
    }
    if (has_pos) {
        vit_add_launch(q, d_x, E, d_pos, E, T, E);
    }
    vt.lap(q, vt.patch);

    const float scale = 1.0f / std::sqrt((float)HD);
    const bool dbg_mm = si::env::flag("PF_MM_DIAG");
    auto fpd = [&](const char * tag, const void * p, size_t n) {
        if (!dbg_mm) {
            return;
        }
        std::vector<float> h(n);
        q.memcpy(h.data(), p, n * 4).wait();
        double sm = 0, sq = 0, mx = 0;
        for (float v : h) {
            sm += v;
            sq += (double) v * v;
            mx = std::max(mx, std::fabs((double) v));
        }
        si::logf("[mm] dev %-12s sum=%.5f sumsq=%.5f max=%.5f\n", tag, sm, sq, mx);
    };
    const int dump_np = ins[0].n_patches;
    for (int il = 0; il < hp.n_layer; il++) {
        const vision_layer & L = layers[il];
        vit_layernorm_launch(q, d_x, E, devf(L.ln1), devf(L.ln1_b), d_ln, E, T, E, hp.eps);
        vt.lap_layer(q, vt.ln1);
        if (il == 0) {
            fpd("ln1", d_ln, (size_t) dump_np * E);
        }
        if (!linear_dnnl(q, L.qkv.data, d_ln, E, T, E, d_qkv, 3 * E, nullptr, 1.f, 3 * E)) {
            vit_gemm_launch(q, dev_ptr(L.qkv.data), L.qkv.type, 3 * E, E, d_ln, E, d_qkv, 3 * E, T, 1.f,
                            nullptr);
        }
        if (L.qkv_b) {
            vit_add_bias_launch(q, d_qkv, 3 * E, devf(L.qkv_b), T, 3 * E);
        }
        vt.lap_layer(q, vt.qkv);
        if (il == 0) {
            fpd("qkv", d_qkv, (size_t) dump_np * 3 * E);
        }
        // RoPE and attention are the only geometry-dependent kernels: they are
        // kept per crop with pointers offset into the shared scratch.
        for (int i = 0; i < n_ins; i++) {
            float * dq = d_qkv + (size_t)patch_off[i] * 3 * E;
            vit_rope_launch(q, dq, 3 * E, ins[i].n_patches, NH, HD, ins[i].out_w, M, hp.rope_base);
            vt.lap_layer(q, vt.rope);
            vit_attn_launch(q, dq, 3 * E, d_attn + (size_t)patch_off[i] * E, E, ins[i].n_patches, NH, HD, scale);
            vt.lap_layer(q, vt.attn);
        }
        if (il == 0) {
            fpd("qkv_rope", d_qkv, (size_t) dump_np * 3 * E);
            fpd("attn", d_attn, (size_t) dump_np * E);
        }
        // x += out_b, then x += attn_out_proj (residual through the GEMM)
        if (L.out_b) {
            vit_add_bias_launch(q, d_x, E, devf(L.out_b), T, E);
        }
        if (!linear_dnnl(q, L.out.data, d_attn, E, T, E, d_x, E, d_x, 1.f, E)) {
            vit_gemm_launch(q, dev_ptr(L.out.data), L.out.type, E, E, d_attn, E, d_x, E, T, 1.f, d_x);
        }
        vt.lap_layer(q, vt.out);
        if (il == 0) {
            fpd("x_after_attn", d_x, (size_t) dump_np * E);
        }
        vit_layernorm_launch(q, d_x, E, devf(L.ln2), devf(L.ln2_b), d_ln, E, T, E, hp.eps);
        vt.lap_layer(q, vt.ln2);
        if (il == 0) {
            fpd("ln2", d_ln, (size_t) dump_np * E);
        }
        if (!linear_dnnl(q, L.up.data, d_ln, E, T, E, d_ffn, ff, nullptr, 1.f, ff)) {
            vit_gemm_launch(q, dev_ptr(L.up.data), L.up.type, ff, E, d_ln, E, d_ffn, ff, T, 1.f, nullptr);
        }
        if (L.up_b) {
            vit_add_bias_launch(q, d_ffn, ff, devf(L.up_b), T, ff);
        }
        vt.lap_layer(q, vt.up);
        if (kind == model_profile::vision_kind::qwen2vl) {
            vit_quick_gelu_launch(q, d_ffn, T * ff);
        } else {
            vit_gelu_launch(q, d_ffn, T * ff);
        }
        vt.lap_layer(q, vt.act);
        if (il == 0) {
            fpd("ffn_up", d_ffn, (size_t) dump_np * ff);
        }
        if (L.down_b) {
            vit_add_bias_launch(q, d_x, E, devf(L.down_b), T, E);
        }
        if (!linear_dnnl(q, L.down.data, d_ffn, ff, T, ff, d_x, E, d_x, 1.f, E)) {
            vit_gemm_launch(q, dev_ptr(L.down.data), L.down.type, E, ff, d_ffn, ff, d_x, E, T, 1.f, d_x);
        }
        vt.lap_layer(q, vt.down);
        if (il == 0) {
            fpd("x_after_ffn", d_x, (size_t) dump_np * E);
        }
    }

    vit_layernorm_launch(q, d_x, E, devf(post_ln), post_ln_b ? devf(post_ln_b) : nullptr, d_ln, E, T, E, hp.eps);
    vt.lap(q, vt.post_ln);

    // merger: the 2x2 concat is a stride reinterpretation of d_ln.  Each crop
    // contributes a whole multiple of C = M*M patch rows (np = C * n_out), so
    // the reinterpretation never crosses a crop boundary.
    if (!linear_dnnl(q, mm0.data, d_ln, hidden, n_out_total, hidden, d_mm0, mm0.N, nullptr, 1.f, mm0.N)) {
        vit_gemm_launch(q, dev_ptr(mm0.data), mm0.type, mm0.N, hidden, d_ln, hidden, d_mm0, mm0.N, n_out_total, 1.f,
                        nullptr);
    }
    if (mm0_b) {
        vit_add_bias_launch(q, d_mm0, mm0.N, devf(mm0_b), n_out_total, mm0.N);
    }
    if (kind == model_profile::vision_kind::qwen2vl) {
        vit_gelu_errf_launch(q, d_mm0, n_out_total * mm0.N);
    } else {
        vit_gelu_launch(q, d_mm0, n_out_total * mm0.N);
    }
    float * d_final = direct ? d_out : d_merged;
    if (!linear_dnnl(q, mm2.data, d_mm0, mm0.N, n_out_total, mm0.N, d_final, hp.proj_dim, nullptr, 1.f,
                     hp.proj_dim)) {
        vit_gemm_launch(q, dev_ptr(mm2.data), mm2.type, hp.proj_dim, mm0.N, d_mm0, mm0.N, d_final, hp.proj_dim,
                        n_out_total, 1.f, nullptr);
    }
    if (mm2_b) {
        vit_add_bias_launch(q, d_final, hp.proj_dim, devf(mm2_b), n_out_total, hp.proj_dim);
    }
    // Scatter each crop's contiguous slice into the caller's buffer at the
    // requested output row.  out_rows are usually cumulative (MinerU), but the
    // API allows holes, so this copy keeps the contract.  The single-image path
    // writes straight into d_out above and skips this.
    if (!direct) {
        for (int i = 0; i < n_ins; i++) {
            q.memcpy(d_out + (size_t)out_rows[i] * hp.proj_dim, d_merged + (size_t)merge_off[i] * hp.proj_dim,
                     (size_t)ins[i].n_out * hp.proj_dim * sizeof(float));
        }
    }
    vt.lap(q, vt.mm);
    q.wait();
    if (vt.on) {
        const double total =
            std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t_all0).count();
        si::logf(
                "[vtime] n=%d T=%d n_out=%d L=%d: total=%.1f ms | patch=%.1f merger=%.1f post_ln=%.2f | "
                "layers=%.1f (ln1=%.1f qkv=%.1f rope=%.1f attn=%.1f out=%.1f ln2=%.1f up=%.1f act=%.1f "
                "down=%.1f)\n",
                n_ins, T, n_out_total, hp.n_layer, total, vt.patch, vt.mm, vt.post_ln, vt.layers, vt.ln1, vt.qkv,
                vt.rope, vt.attn, vt.out, vt.ln2, vt.up, vt.act, vt.down);
    }
}

} // namespace si
