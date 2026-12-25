// Hermetic CPU test for the shared routed-MoE expert kernel used by the ds41
// hybrid cold-expert tier: one token / one expert with the one-sided SwiGLU
// clamp applied through the generic cpu_moe_experts entry point.
#include <cmath>
#include <cstdio>
#include <vector>

#include "backend/cpu/cpu_types.h"

using namespace si;

static int g_fail = 0;
static void chk(bool c, const char * m) {
    if (!c) {
        g_fail++;
        printf("FAIL: %s\n", m);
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
    chk(maxd < 1e-5, "shared cpu_moe_experts clamp matches scalar reference");
    printf("cpu_ds41_units (shared cpu_moe_experts clamp): %s (max|diff|=%.3g)\n", g_fail ? "FAIL" : "ok", maxd);
    return g_fail ? 1 : 0;
}
