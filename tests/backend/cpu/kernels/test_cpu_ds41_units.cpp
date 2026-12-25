// Hermetic CPU test for the shared routed-MoE expert kernel used by the ds41
// hybrid cold-expert tier: one token / one expert with the one-sided SwiGLU
// clamp applied through the generic cpu_moe_experts entry point.
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "backend/cpu/cpu_types.h"
#include "backend/cpu/kernels/common.h"

using namespace si;

static int g_fail = 0;
static void chk(bool c, const char * m) {
    if (!c) {
        g_fail++;
        printf("FAIL: %s\n", m);
    }
}


// Fused AVX2 superblock dot for the shared IQ2/IQ3/MXFP4 formats must match the
// host quant.h dequantizer + scalar dot.
static void test_qgemv_blocks() {
    if (isa().qgemv_sb == nullptr) return;
    std::mt19937 rr(4411);
    const int K = 512;
    for (uint32_t ty : {16u, 17u, 18u, 21u, 22u, 39u}) {
        const int bb = sb_bytes(ty);
        std::vector<uint8_t> hw((size_t)(K / 256) * (size_t)bb);
        for (int b = 0; b < K / 256; b++) {
            uint8_t * bp = hw.data() + (size_t)b * (size_t)bb;
            uint16_t one = 0x3c00;
            std::memcpy(bp, &one, 2);
            for (int i = 2; i < bb; i++) bp[i] = (uint8_t)rr();
            if (ty == 39) {
                for (int m = 0; m < 8; m++) bp[(size_t)m * 17] = 127;
            }
        }
        std::vector<float> x(K), ref(256), wref(K);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (float & v : x) v = nd(rr);
        // one superblock at a time; sb_bytes type39 is 8 blocks.
        double maxd = 0, peak = 0;
        for (int b = 0; b < K / 256; b++) {
            const char * bp = (const char *)hw.data() + (size_t)b * (size_t)bb;
            const float got = isa().qgemv_sb(ty, bp, x.data() + b * 256);
            float tmp[256];
            const int n = dequant_sb(ty, bp, tmp);
            double want = 0;
            for (int i = 0; i < n; i++) want += (double)tmp[i] * (double)x[b * 256 + i];
            maxd = std::max(maxd, std::fabs(want - got));
            peak = std::max(peak, std::fabs(want));
            if (isa().qdequant_sb) {
                float gotw[256];
                const int nv = isa().qdequant_sb(ty, bp, gotw);
                if (nv != n) {
                    printf("FAIL qdequant_sb type=%u n=%d/%d\n", ty, nv, n);
                    g_fail++;
                } else {
                    for (int i = 0; i < n; i++) {
                        if (std::fabs(gotw[i] - tmp[i]) > 1e-6f * std::max(1.f, std::fabs(tmp[i]))) {
                            printf("FAIL qdequant_sb type=%u i=%d got=%g want=%g\n", ty, i, gotw[i], tmp[i]);
                            g_fail++;
                            break;
                        }
                    }
                }
            }
            (void)ref; (void)wref;
        }
        if (maxd > 2e-5 * std::max(1.0, peak)) {
            printf("FAIL qgemv_sb type=%u max|diff|=%.3g rel=%.3g\n", ty, maxd, maxd / std::max(1.0, peak));
            g_fail++;
        }
    }
}


// Multi-token grouped CPU path (used by the prefill cold-expert hybrid) must
// match the per-pair oracle, including the one-sided clamp and skipped slots.
static void test_grouped_multi_token(const cpu_moe & M, const std::vector<float> & x, int dim, float lim) {
    const int n_tok = 4, top_k = 2;
    std::vector<int32_t> ids((size_t)n_tok * top_k, 0);
    std::vector<float> got((size_t)n_tok * top_k * dim, 0.f), ref((size_t)n_tok * top_k * dim, 0.f);
    cpu_moe_experts(M, x.data(), dim, n_tok, top_k, ids.data(), nullptr, got.data(), dim, true, lim);
    cpu_moe_experts(M, x.data(), dim, n_tok, top_k, ids.data(), nullptr, ref.data(), dim, false, lim);
    double maxd = 0, peak = 0;
    for (size_t i = 0; i < got.size(); i++) {
        maxd = std::max(maxd, (double)std::fabs(got[i] - ref[i]));
        peak = std::max(peak, (double)std::fabs(ref[i]));
    }
    chk(maxd <= 2e-5 * std::max(1.0, peak), "grouped multi-token CPU experts match per-pair oracle");
    if (maxd > 2e-5 * std::max(1.0, peak)) {
        printf("grouped multi-token max|diff|=%.3g peak=%.3g\n", maxd, peak);
    }
    // slots mask: expert 0 active, expert 1 inactive; inactive pair must be zero.
    std::vector<int32_t> ids2((size_t)n_tok * top_k);
    for (int i = 0; i < n_tok * top_k; i++) ids2[(size_t)i] = i & 1;
    cpu_moe M2 = M;
    M2.n_expert = 2;
    const int slots[2] = {0, -1};
    std::vector<float> got2((size_t)n_tok * top_k * dim, 7.f);
    cpu_moe_experts(M2, x.data(), dim, n_tok, top_k, ids2.data(), slots, got2.data(), dim, true, lim);
    bool zeros = true;
    for (int pr = 0; pr < n_tok * top_k; pr++) {
        if (ids2[(size_t)pr] == 1) {
            for (int i = 0; i < dim; i++) {
                zeros = zeros && got2[(size_t)pr * dim + i] == 0.f;
            }
        }
    }
    chk(zeros, "grouped CPU experts zero skipped slots");
}


// Deterministic valid-plane fixture for the IQ2/IQ3/MXFP4 VNNI paths.
static std::vector<char> make_vnni_plane(uint32_t ty, int rows, int K) {
    const size_t rb = quant_row_bytes(ty, K);
    const size_t sb = rb * 256 / (size_t)K;
    std::vector<char> v((size_t)rows * rb);
    for (size_t off = 0; off < v.size(); off += sb) {
        for (size_t j = 0; j < sb; j++) {
            v[off + j] = (char)((off * 7 + j * 13 + 5) & 0x3f);
        }
        if (ty == 39) {
            for (int b = 0; b < 8; b++) {
                v[off + (size_t)b * 17] = (char)(125 + (b % 3));
            }
        } else {
            uint16_t d = 0x3c00;
            std::memcpy(v.data() + off, &d, 2);
            if (ty == 21) {
                for (int sb4 = 0; sb4 < 4; sb4++) {
                    v[off + 106 + sb4] = 0x11;
                }
            }
        }
    }
    return v;
}

// Direct oracle for the multi-token VNNI kernel: decode four weight rows into
// the compact cache, dot them against up to four token-major Q8 activations,
// and compare with the scalar dequantized-weight x quantized-activation dot.
static void test_vnni_rows4() {
    if (isa().qgemv_vnni_decode == nullptr || isa().qgemv_vnni_rows4 == nullptr) {
        return;
    }
    std::mt19937 rr(9917);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (uint32_t ty : {16u, 17u, 18u, 21u, 22u, 39u}) {
        for (int K : {512, 2304}) {
            const int W = 4;
            std::vector<char> plane = make_vnni_plane(ty, W, K);
            const size_t rb = quant_row_bytes(ty, K);
            const size_t stride = vnni_decoded_row_stride(K);
            std::vector<uint8_t> dec((size_t)W * stride, 0);
            const uint8_t * decp[4];
            for (int r = 0; r < W; r++) {
                isa().qgemv_vnni_decode(ty, plane.data() + (size_t)r * rb, K,
                                        dec.data() + (size_t)r * stride);
                decp[r] = dec.data() + (size_t)r * stride;
            }
            std::vector<float> x((size_t)W * K);
            for (float & v : x) v = nd(rr);
            std::vector<int8_t> x8((size_t)W * K);
            std::vector<float> xm((size_t)W * (K / 32));
            for (int t = 0; t < W; t++) {
                for (int g = 0; g < K / 32; g++) {
                    const float * src = x.data() + (size_t)t * K + (size_t)g * 32;
                    float mx = 0.f;
                    for (int i = 0; i < 32; i++) mx = std::max(mx, std::fabs(src[i]));
                    const float sc = mx > 0.f ? mx / 127.f : 1.f;
                    const float inv = mx > 0.f ? 127.f / mx : 0.f;
                    int8_t * d = x8.data() + (size_t)t * K + (size_t)g * 32;
                    for (int i = 0; i < 32; i++) {
                        d[i] = (int8_t)std::max(-127.f, std::min(127.f, std::round(src[i] * inv)));
                    }
                    xm[(size_t)t * (K / 32) + g] = ggml_half_to_float(ggml_float_to_half(mx > 0.f ? sc : 0.f));
                }
            }
            const int8_t * x8p[4];
            const float * xmp[4];
            for (int t = 0; t < W; t++) {
                x8p[t] = x8.data() + (size_t)t * K;
                xmp[t] = xm.data() + (size_t)t * (K / 32);
            }
            std::vector<float> wref((size_t)W * K);
            for (int r = 0; r < W; r++) {
                dequantize_row(ty, plane.data() + (size_t)r * rb, wref.data() + (size_t)r * K, K);
            }
            for (int nt = 1; nt <= 4; nt++) {
                float out[16] = {};
                isa().qgemv_vnni_rows4(decp, K, x8p, xmp, nt, out);
                double maxd = 0, peak = 0;
                for (int r = 0; r < W; r++) {
                    for (int t = 0; t < nt; t++) {
                        const int8_t * xr = x8p[t];
                        const float * xmr = xmp[t];
                        double ref = 0;
                        for (int k = 0; k < K; k++) {
                            ref += (double)wref[(size_t)r * K + k] * ((double)xr[k] * (double)xmr[k / 32]);
                        }
                        maxd = std::max(maxd, std::fabs(ref - out[r * 4 + t]));
                        peak = std::max(peak, std::fabs(ref));
                    }
                }
                const double tol = 5e-4 * std::max(1.0, peak);
                chk(maxd <= tol, "VNNI rows4 multi-token matches quantized dequant oracle");
                if (maxd > tol) {
                    printf("vnni rows4 type=%u K=%d nt=%d max|diff|=%.3g peak=%.3g\n", ty, K, nt, maxd, peak);
                }
            }
        }
    }
}

// Grouped tiled path over real IQ2/IQ3/MXFP4 blocks must match the scalar
// per-pair oracle for P=3/4/5 (4-row x NT microkernel plus tail).
static void test_tiled_quant_grouped() {
    const int dim = 512, ff = 256;
    const uint32_t types[] = {16, 17, 18, 21, 22, 39};
    for (uint32_t ty : types) {
        auto make_plane = [&](int rows, int K) {
            const size_t rb = quant_row_bytes(ty, K);
            const size_t sb = rb * 256 / (size_t)K; // bytes per 256-value block
            std::vector<char> v((size_t)rows * rb);
            for (size_t off = 0; off < v.size(); off += sb) {
                for (size_t j = 0; j < sb; j++) {
                    v[off + j] = (char)((off * 7 + j * 13 + 5) & 0x3f);
                }
                if (ty == 39) {
                    for (int b = 0; b < 8; b++) v[off + (size_t)b * 17] = (char)127;
                } else {
                    uint16_t d = 0x3c00;
                    std::memcpy(v.data() + off, &d, 2);
                    if (ty == 21) {
                        for (int sb4 = 0; sb4 < 4; sb4++) v[off + 106 + sb4] = 0x11;
                    }
                }
            }
            return v;
        };
        std::vector<char> g = make_plane(ff, dim);
        std::vector<char> u = make_plane(ff, dim);
        std::vector<char> d = make_plane(dim, ff);
        cpu_moe M{};
        const size_t pg = (size_t)ff * quant_row_bytes(ty, dim);
        const size_t pd = (size_t)dim * quant_row_bytes(ty, ff);
        M.gate_exps = {g.data(), ty, dim, ff, pg};
        M.up_exps = {u.data(), ty, dim, ff, pg};
        M.down_exps = {d.data(), ty, ff, dim, pd};
        M.n_expert = 1;
        M.top_k = 1;
        M.n_ff_exp = ff;
        M.n_embd = dim;
        for (int n_tok : {1, 2, 3, 4, 5, 9}) {
            std::vector<float> x((size_t)n_tok * dim);
            for (int t = 0; t < n_tok; t++) {
                for (int i = 0; i < dim; i++) x[(size_t)t * dim + i] = 0.03f * (float)((t + 1) * (i % 17) - 8);
            }
            std::vector<int32_t> ids(n_tok, 0);
            std::vector<float> got((size_t)n_tok * dim, 0.f), ref((size_t)n_tok * dim, 0.f);
            cpu_moe_experts(M, x.data(), dim, n_tok, 1, ids.data(), nullptr, got.data(), dim, true, 1.25f);
            cpu_moe_experts(M, x.data(), dim, n_tok, 1, ids.data(), nullptr, ref.data(), dim, false, 1.25f);
            double md = 0, pk = 0;
            for (size_t i = 0; i < got.size(); i++) {
                md = std::max(md, (double)std::fabs(got[i] - ref[i]));
                pk = std::max(pk, (double)std::fabs(ref[i]));
            }
            const bool vnni = isa().qgemv_vnni_rows4 != nullptr && isa().qgemv_vnni_decode != nullptr;
            const double tol = ((n_tok <= 2 || vnni) ? 6e-2 : 2e-3) * std::max(1.0, pk);
            chk(md <= tol, "tiled grouped quantized experts match scalar oracle");
            if (md > tol) {
                printf("tiled grouped type=%u n_tok=%d max|diff|=%.3g peak=%.3g\n", ty, n_tok, md, pk);
            }
        }
    }
}

// Multi-expert VNNI prefill integration: several active experts (P=4/5),
// a skipped slot, and the one-sided clamp through the same grouped path.
static void test_vnni_prefill_slots() {
    if (isa().qgemv_vnni_rows4 == nullptr || isa().qgemv_vnni_decode == nullptr) {
        return;
    }
    const int dim = 512, ff = 256, E = 3;
    for (uint32_t ty : {16u, 17u, 18u, 21u, 22u, 39u}) {
        std::vector<char> g = make_vnni_plane(ty, E * ff, dim);
        std::vector<char> u = make_vnni_plane(ty, E * ff, dim);
        std::vector<char> d = make_vnni_plane(ty, E * dim, ff);
        cpu_moe M{};
        const size_t pg = (size_t)ff * quant_row_bytes(ty, dim);
        const size_t pd = (size_t)dim * quant_row_bytes(ty, ff);
        M.gate_exps = {g.data(), ty, dim, ff, pg};
        M.up_exps = {u.data(), ty, dim, ff, pg};
        M.down_exps = {d.data(), ty, ff, dim, pd};
        M.n_expert = E;
        M.top_k = 2;
        M.n_ff_exp = ff;
        M.n_embd = dim;
        const int n_tok = 6;
        // expert 0: 5 pairs, expert 1: 3 pairs (slot skipped), expert 2: 4 pairs
        const int32_t ids[12] = {0, 2, 0, 2, 0, 2, 1, 2, 1, 0, 1, 0};
        const int slots[3] = {0, -1, 0};
        std::vector<float> x((size_t)n_tok * dim);
        for (int t = 0; t < n_tok; t++) {
            for (int i = 0; i < dim; i++) {
                x[(size_t)t * dim + i] = 0.04f * (float)(((t + 1) * (i % 19)) - 9);
            }
        }
        std::vector<float> got((size_t)n_tok * 2 * dim, 0.f), ref((size_t)n_tok * 2 * dim, 0.f);
        cpu_moe_experts(M, x.data(), dim, n_tok, 2, ids, slots, got.data(), dim, true, 1.25f);
        cpu_moe_experts(M, x.data(), dim, n_tok, 2, ids, slots, ref.data(), dim, false, 1.25f);
        double md = 0, pk = 0;
        bool zeros = true;
        for (int pr = 0; pr < n_tok * 2; pr++) {
            if (ids[pr] == 1) {
                for (int i = 0; i < dim; i++) zeros = zeros && got[(size_t)pr * dim + i] == 0.f;
                continue;
            }
            for (int i = 0; i < dim; i++) {
                md = std::max(md, (double)std::fabs(got[(size_t)pr * dim + i] - ref[(size_t)pr * dim + i]));
                pk = std::max(pk, (double)std::fabs(ref[(size_t)pr * dim + i]));
            }
        }
        const double tol = 6e-2 * std::max(1.0, pk);
        chk(md <= tol, "VNNI prefill multi-expert matches scalar oracle");
        chk(zeros, "VNNI prefill zeros skipped slots");
        if (md > tol) {
            printf("vnni prefill slots type=%u max|diff|=%.3g peak=%.3g\n", ty, md, pk);
        }
    }
}

int main() {
    const int dim = 8, ff = 6;
    std::vector<float> g((size_t)ff * dim), u((size_t)ff * dim), d((size_t)dim * ff);
    for (int i = 0; i < ff * dim; i++) {
        g[(size_t)i] = 0.05f * (float)((i % 11) - 5);
        u[(size_t)i] = 0.03f * (float)((i % 7) - 3);
    }
    for (int i = 0; i < dim * ff; i++) {
        d[(size_t)i] = 0.07f * (float)((i % 5) - 2);
    }
    cpu_moe M{};
    M.gate_exps = {(const char *)g.data(), GGML_TYPE_F32, dim, ff, (size_t)ff * dim * sizeof(float)};
    M.up_exps = {(const char *)u.data(), GGML_TYPE_F32, dim, ff, (size_t)ff * dim * sizeof(float)};
    M.down_exps = {(const char *)d.data(), GGML_TYPE_F32, ff, dim, (size_t)dim * ff * sizeof(float)};
    M.n_expert = 1;
    M.top_k = 1;
    M.n_ff_exp = ff;
    M.n_embd = dim;
    std::vector<float> x((size_t)dim), out((size_t)dim, 0.f);
    for (int i = 0; i < dim; i++) x[(size_t)i] = 0.1f * (float)(i - 3);
    int32_t id = 0;
    const float lim = 10.f;
    cpu_moe_experts(M, x.data(), dim, 1, 1, &id, nullptr, out.data(), dim, true, lim);
    // Independent scalar reference for one expert with the ds41 clamp rule.
    std::vector<float> h((size_t)ff);
    for (int n = 0; n < ff; n++) {
        float gv = 0.f, uv = 0.f;
        for (int k = 0; k < dim; k++) {
            gv += g[(size_t)n * dim + k] * x[(size_t)k];
            uv += u[(size_t)n * dim + k] * x[(size_t)k];
        }
        gv = std::min(gv, lim);
        uv = std::max(-lim, std::min(lim, uv));
        h[(size_t)n] = (gv / (1.f + std::exp(-gv))) * uv;
    }
    double maxd = 0;
    for (int n = 0; n < dim; n++) {
        float want = 0.f;
        for (int k = 0; k < ff; k++) want += d[(size_t)n * ff + k] * h[(size_t)k];
        maxd = std::max(maxd, (double)std::fabs(want - out[(size_t)n]));
    }
    test_qgemv_blocks();
    chk(maxd < 1e-5, "shared cpu_moe_experts clamp matches scalar reference");
    test_vnni_rows4();
    std::vector<float> x4((size_t)4 * (size_t)dim);
    for (int t = 0; t < 4; t++) {
        for (int i = 0; i < dim; i++) x4[(size_t)t * dim + i] = 0.07f * (float)((t + 2) * (i - 3));
    }
    test_grouped_multi_token(M, x4, dim, 1.25f);
    test_tiled_quant_grouped();
    test_vnni_prefill_slots();
    printf("cpu_ds41_units (shared cpu_moe_experts clamp + grouped): %s (max|diff|=%.3g)\n",
           g_fail ? "FAIL" : "ok", maxd);
    return g_fail ? 1 : 0;
}
