// Model-free unit tests for the DSpark drafter kernels, against scalar host
// references.  DSpark's readout is a Markov RNN head (build_dspark_markov_head),
// not the DFlash2 selector, and the three properties that decide whether it
// emits the same stream as the reference are all local:
//
//   * the block input is [norm(anchor_embd); mask_embd rows] - NOT a mask token
//     id through the embedding table (the whole point of DSpark's variant);
//   * the ctx mix is a weighted sum with the softmax already folded into the
//     stored weight, so a kernel that softmaxes again silently renormalizes the
//     taps and moves every injected K/V;
//   * the RNN state/softcap ordering, softcap AFTER the bias (the Inkling path
//     sets softcap_after_bias=true because the rnn_state is fixed).
//
// Each case builds synthetic inputs, runs one launcher, and diffs against a
// scalar reference written here.  No GGUF, no engine.
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "kernels.h"

using namespace si;
using namespace sycl;

static int failures = 0;
static int checks = 0;

static void ok(bool cond, const char * what) {
    checks++;
    if (!cond) {
        failures++;
        printf("  FAIL %s\n", what);
    }
}

static void diff(const char * name, const std::vector<float> & got, const std::vector<float> & exp, double tol) {
    ok(got.size() == exp.size(), (std::string(name) + " size").c_str());
    if (got.size() != exp.size()) {
        return;
    }
    double maxd = 0, maxv = 0;
    for (size_t i = 0; i < got.size(); i++) {
        maxd = std::max(maxd, (double)std::fabs(got[i] - exp[i]));
        maxv = std::max(maxv, (double)std::fabs(exp[i]));
    }
    printf("  %-22s max|diff|=%.3e max|exp|=%.3e\n", name, maxd, maxv);
    ok(maxd <= tol * (maxv + 1e-3), name);
}

// ---------------------------------------------------------------------------
static void test_block_input(queue & q) {
    const int n_embd = 96;
    const int M = 5;
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> ud(-1.f, 1.f);
    std::vector<float> anchor((size_t)n_embd), mask((size_t)(M - 1) * n_embd), tnorm((size_t)n_embd);
    for (auto & v : anchor) v = ud(rng);
    for (auto & v : mask) v = ud(rng);
    for (auto & v : tnorm) v = 0.5f + 0.5f * std::fabs(ud(rng));
    const float eps = 1e-6f;

    float * d_a = malloc_device<float>(n_embd, q);
    float * d_m = malloc_device<float>((size_t)(M - 1) * n_embd, q);
    float * d_n = malloc_device<float>(n_embd, q);
    float * d_o = malloc_device<float>((size_t)M * n_embd, q);
    q.memcpy(d_a, anchor.data(), anchor.size() * 4);
    q.memcpy(d_m, mask.data(), mask.size() * 4);
    q.memcpy(d_n, tnorm.data(), tnorm.size() * 4);
    q.wait();
    dspark_block_input_launch(q, d_a, d_m, d_n, d_o, M, n_embd, eps);
    q.wait();
    std::vector<float> got((size_t)M * n_embd);
    q.memcpy(got.data(), d_o, got.size() * 4).wait();

    std::vector<float> exp((size_t)M * n_embd);
    double ss = 0;
    for (int i = 0; i < n_embd; i++) ss += (double)anchor[i] * anchor[i];
    const float inv = (float)(1.0 / std::sqrt(ss / n_embd + eps));
    for (int i = 0; i < n_embd; i++) exp[i] = anchor[i] * inv * tnorm[i];
    for (int r = 1; r < M; r++) {
        for (int i = 0; i < n_embd; i++) exp[(size_t)r * n_embd + i] = mask[(size_t)(r - 1) * n_embd + i];
    }
    diff("dspark_block_input", got, exp, 2e-5);

    sycl::free(d_a, q);
    sycl::free(d_m, q);
    sycl::free(d_n, q);
    sycl::free(d_o, q);
}

// ---------------------------------------------------------------------------
// Gather one table row by a device-side token id.  Covers F32 and BF16 (the
// markov_w1 type) and a K that is not a multiple of 256 (the tail superblock
// must not be dropped).
static void test_gather(queue & q) {
    const int n_tok = 4, K = 96, tok = 2;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> ud(-2.f, 2.f);
    std::vector<float> rows((size_t)n_tok * K);
    for (auto & v : rows) v = ud(rng);

    // F32 table
    float * d_t = malloc_device<float>(rows.size(), q);
    int32_t * d_tok = malloc_device<int32_t>(1, q);
    float * d_o = malloc_device<float>(K, q);
    q.memcpy(d_t, rows.data(), rows.size() * 4);
    q.memcpy(d_tok, &tok, 4).wait();
    dspark_gather_launch(q, d_t, 0, (size_t)K * 4, d_tok, d_o, K);
    q.wait();
    std::vector<float> got((size_t)K);
    q.memcpy(got.data(), d_o, got.size() * 4).wait();
    std::vector<float> exp(rows.begin() + (size_t)tok * K, rows.begin() + (size_t)(tok + 1) * K);
    diff("dspark_gather_f32", got, exp, 0.0);

    // BF16 table: GGUF type 30 stores the top 16 bits of the f32 value.
    std::vector<uint16_t> bf(rows.size());
    for (size_t i = 0; i < rows.size(); i++) {
        uint32_t bits;
        std::memcpy(&bits, &rows[i], 4);
        bf[i] = (uint16_t)(bits >> 16);
    }
    uint16_t * d_bf = malloc_device<uint16_t>(bf.size(), q);
    q.memcpy(d_bf, bf.data(), bf.size() * 2).wait();
    dspark_gather_launch(q, d_bf, 30, (size_t)K * 2, d_tok, d_o, K);
    q.wait();
    q.memcpy(got.data(), d_o, got.size() * 4).wait();
    for (int i = 0; i < K; i++) {
        const uint32_t bits = (uint32_t)bf[(size_t)tok * K + i] << 16;
        std::memcpy(&exp[(size_t)i], &bits, 4);
    }
    diff("dspark_gather_bf16", got, exp, 0.0);

    sycl::free(d_t, q);
    sycl::free(d_bf, q);
    sycl::free(d_tok, q);
    sycl::free(d_o, q);
}

// ---------------------------------------------------------------------------
static void test_ctx_mix(queue & q) {
    const int n_target = 4, n_embd = 96, feat_row = 2, n_rows = 3;
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> ud(-1.f, 1.f);
    std::vector<float> feat((size_t)n_rows * n_target * n_embd), mix((size_t)n_target);
    for (auto & v : feat) v = ud(rng);
    // a plausible softmax row (sums to 1)
    float s = 0;
    for (int i = 0; i < n_target; i++) {
        mix[(size_t)i] = std::exp(ud(rng));
        s += mix[(size_t)i];
    }
    for (int i = 0; i < n_target; i++) mix[(size_t)i] /= s;

    float * d_f = malloc_device<float>(feat.size(), q);
    float * d_x = malloc_device<float>(mix.size(), q);
    float * d_o = malloc_device<float>(n_embd, q);
    q.memcpy(d_f, feat.data(), feat.size() * 4);
    q.memcpy(d_x, mix.data(), mix.size() * 4);
    q.wait();
    dspark_ctx_mix_launch(q, d_f, feat_row, n_target, d_x, d_o, n_embd);
    q.wait();
    std::vector<float> got((size_t)n_embd);
    q.memcpy(got.data(), d_o, got.size() * 4).wait();

    std::vector<float> exp((size_t)n_embd, 0.f);
    for (int i = 0; i < n_embd; i++) {
        for (int st = 0; st < n_target; st++) {
            exp[(size_t)i] += mix[(size_t)st] * feat[(size_t)feat_row * n_target * n_embd + (size_t)st * n_embd + i];
        }
    }
    diff("dspark_ctx_mix", got, exp, 2e-6);

    sycl::free(d_f, q);
    sycl::free(d_x, q);
    sycl::free(d_o, q);
}

// ---------------------------------------------------------------------------
static void test_pack_joint(queue & q) {
    const int n_embd = 64, rank = 8;
    const bool has_f = true;
    const int jrow = 2 * rank + n_embd + n_embd;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> ud(-1.f, 1.f);
    std::vector<float> st((size_t)rank), w1((size_t)rank), hid((size_t)n_embd), fr((size_t)n_embd);
    for (auto & v : st) v = ud(rng);
    for (auto & v : w1) v = ud(rng);
    for (auto & v : hid) v = ud(rng);
    for (auto & v : fr) v = ud(rng);
    float * d_s = malloc_device<float>(rank, q);
    float * d_w = malloc_device<float>(rank, q);
    float * d_h = malloc_device<float>(n_embd, q);
    float * d_f = malloc_device<float>(n_embd, q);
    float * d_o = malloc_device<float>(jrow, q);
    q.memcpy(d_s, st.data(), rank * 4);
    q.memcpy(d_w, w1.data(), rank * 4);
    q.memcpy(d_h, hid.data(), n_embd * 4);
    q.memcpy(d_f, fr.data(), n_embd * 4);
    q.wait();
    dspark_pack_joint_launch(q, d_s, d_w, d_h, d_f, d_o, n_embd, rank, has_f);
    q.wait();
    std::vector<float> got((size_t)jrow);
    q.memcpy(got.data(), d_o, got.size() * 4).wait();
    std::vector<float> exp((size_t)jrow);
    std::memcpy(exp.data(), st.data(), rank * 4);
    std::memcpy(exp.data() + rank, w1.data(), rank * 4);
    std::memcpy(exp.data() + 2 * rank, hid.data(), n_embd * 4);
    std::memcpy(exp.data() + 2 * rank + n_embd, fr.data(), n_embd * 4);
    diff("dspark_pack_joint", got, exp, 0.0);
    sycl::free(d_s, q);
    sycl::free(d_w, q);
    sycl::free(d_h, q);
    sycl::free(d_f, q);
    sycl::free(d_o, q);
}

// ---------------------------------------------------------------------------
static void test_rnn_state(queue & q) {
    const int rank = 8, n_rows = 3;
    std::mt19937 rng(202);
    std::uniform_real_distribution<float> ud(-1.f, 1.f);
    std::vector<float> joint((size_t)n_rows * 3 * rank), state((size_t)n_rows * rank), markov0((size_t)n_rows * rank);
    for (auto & v : joint) v = ud(rng) * 3.f;
    for (auto & v : state) v = ud(rng);
    for (auto & v : markov0) v = ud(rng);

    float * d_j = malloc_device<float>(joint.size(), q);
    float * d_s = malloc_device<float>(state.size(), q);
    float * d_m = malloc_device<float>(markov0.size(), q);
    q.memcpy(d_j, joint.data(), joint.size() * 4);
    q.memcpy(d_s, state.data(), state.size() * 4);
    q.wait();
    dspark_rnn_state_launch(q, d_j, d_s, d_m, n_rows, rank);
    q.wait();
    std::vector<float> gs(state.size()), gm(markov0.size());
    q.memcpy(gs.data(), d_s, gs.size() * 4).wait();
    q.memcpy(gm.data(), d_m, gm.size() * 4).wait();

    std::vector<float> es(state.size()), em(markov0.size());
    for (int r = 0; r < n_rows; r++) {
        const float * j = &joint[(size_t)r * 3 * rank];
        for (int k = 0; k < rank; k++) {
            const float gate = 1.f / (1.f + std::exp(-j[k]));
            const float cand = std::tanh(j[rank + k]);
            es[(size_t)r * rank + k] = gate * state[(size_t)r * rank + k] + (1.f - gate) * cand;
            em[(size_t)r * rank + k] = std::tanh(j[2 * rank + k]);
        }
    }
    diff("dspark_rnn_state(state)", gs, es, 2e-5);
    diff("dspark_rnn_state(markov)", gm, em, 2e-5);

    sycl::free(d_j, q);
    sycl::free(d_s, q);
    sycl::free(d_m, q);
}

// ---------------------------------------------------------------------------
static void test_logit_fold(queue & q) {
    const int n_rows = 2, n_vocab = 200;
    const float softcap = 30.f;
    std::mt19937 rng(31);
    std::uniform_real_distribution<float> ud(-80.f, 80.f);
    std::vector<float> base((size_t)n_rows * n_vocab), bias((size_t)n_rows * n_vocab), w2b((size_t)n_vocab);
    for (auto & v : base) v = ud(rng);
    for (auto & v : bias) v = ud(rng) * 10.f;
    for (auto & v : w2b) v = ud(rng) * 3.f;
    float * d_b = malloc_device<float>(base.size(), q);
    float * d_x = malloc_device<float>(bias.size(), q);
    float * d_w = malloc_device<float>(w2b.size(), q);
    float * d_o = malloc_device<float>(base.size(), q);
    int32_t * d_am = malloc_device<int32_t>(n_rows, q);
    q.memcpy(d_b, base.data(), base.size() * 4);
    q.memcpy(d_x, bias.data(), bias.size() * 4);
    q.memcpy(d_w, w2b.data(), w2b.size() * 4);
    q.wait();
    dspark_logit_fold_launch(q, d_b, d_x, d_w, d_o, n_rows, n_vocab, softcap, d_am, true);
    q.wait();
    std::vector<float> got(base.size());
    std::vector<int32_t> am(n_rows);
    q.memcpy(got.data(), d_o, got.size() * 4).wait();
    q.memcpy(am.data(), d_am, am.size() * 4).wait();

    std::vector<float> exp(base.size());
    std::vector<int32_t> eam(n_rows);
    for (int r = 0; r < n_rows; r++) {
        float best = -INFINITY;
        int bi = 0;
        for (int v = 0; v < n_vocab; v++) {
            const size_t i = (size_t)r * n_vocab + v;
            // softcap AFTER bias
            float x = base[i] + bias[i] + w2b[(size_t)v];
            x = softcap * std::tanh(x / softcap);
            exp[i] = x;
            if (x > best) {
                best = x;
                bi = v;
            }
        }
        eam[r] = bi;
    }
    diff("dspark_logit_fold", got, exp, 2e-5);
    ok(std::memcmp(am.data(), eam.data(), (size_t)n_rows * 4) == 0, "dspark_logit_fold argmax");

    sycl::free(d_b, q);
    sycl::free(d_x, q);
    sycl::free(d_w, q);
    sycl::free(d_o, q);
    sycl::free(d_am, q);
}

int main() {
    try {
        queue q{gpu_selector_v, property::queue::in_order{}};
        printf("device: %s\n", q.get_device().get_info<info::device::name>().c_str());
        test_block_input(q);
        test_gather(q);
        test_ctx_mix(q);
        test_pack_joint(q);
        test_rnn_state(q);
        test_logit_fold(q);
        printf("dspark kernels: %d checks, %d failures\n", checks, failures);
        return failures ? 1 : 0;
    } catch (const std::exception & ex) {
        fprintf(stderr, "error: %s\n", ex.what());
        return 1;
    }
}
