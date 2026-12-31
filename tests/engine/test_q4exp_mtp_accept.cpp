// qwen4exp (Qwen4-35B-A3B) NextN draft head: teacher-forced acceptance.
//
// Phase 1 of MTP.  The loader binds the bundled blk.40 block + nextn.* tensors
// (see src/model/arch/qwen4exp/load.cpp); engine/arch/qwen4exp/mtp.cpp runs the
// block on the host through the shared CPU kernels.  This test measures the one
// number that decides whether the verify is worth building:
//
//   for each anchor position p, feed the draft step j with the trunk's ACTUAL
//   token t_{p+j} (teacher forcing) and the draft's own hidden chain, and
//   compare the draft head's argmax to the trunk's actual greedy t_{p+1+j}.
//
// The trunk is run one token at a time so every position's final HC residual
// (the hidden the NextN block consumes) is captured.  The draft K/V is primed
// over the whole prefix with teacher-forced commits, exactly like the commit
// pass a real MTP cycle performs; each anchor appends to a copy of that prefix.
//
// Usage: test_q4exp_mtp_accept <model.gguf> <layer-map> [context] [prompt]
// Env: MVMB, ENGR (engine).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "engine.h"
#include "arch/qwen4exp/hparams.h"
#include "arch/qwen4exp/mtp.h"
#include "arch/qwen4exp/accessors.h"

using namespace si;
using clk = std::chrono::steady_clock;
static int g_fail = 0;
#define CHECK(cond)                                                                                                    \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                            \
            g_fail++;                                                                                                  \
        }                                                                                                              \
    } while (0)
static double ms_since(clk::time_point a) {
    return std::chrono::duration<double, std::milli>(clk::now() - a).count();
}

static int argmax_f(const float * v, int n) {
    int b = 0;
    for (int i = 1; i < n; i++) {
        if (v[i] > v[b]) {
            b = i;
        }
    }
    return b;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <model.gguf> <layer-map> [context] [prompt]\n", argv[0]);
        return 2;
    }
    setenv("PF_Q4_MTP_DRAFT", "1", 0);
    setenv("PF_PREFIX_CACHE", "0", 0);
    const char * model = argv[1];
    const std::string lmap = argv[2];
    const int ctx = argc > 3 ? atoi(argv[3]) : 256;
    const char * prompt_arg = argc > 4 ? argv[4] : getenv("PF_PROMPT");
    const int tail = std::min(96, ctx - 8);
    const int nprompt = ctx - tail;

    engine_config cfg;
    cfg.model_path = model;
    cfg.layer_map = lmap;
    cfg.max_seq = ctx + 256;
    cfg.n_blocks = (ctx + 256 + kBlockSize - 1) / kBlockSize + 64;
    cfg.kv_cap_mb = -1;
    cfg.max_slots = 1;
    cfg.n_splits = 16;
    if (const char * v = getenv("MVMB")) {
        cfg.moe_vram_mb = (size_t)atoi(v);
    }
    if (const char * v = getenv("ENGR")) {
        cfg.engram_ram_mb = (size_t)atoi(v);
    }
    clk::time_point t0 = clk::now();
    engine e(cfg);
    const double load_s = ms_since(t0) / 1000.0;
    if (!q4_mtp_enabled(e)) {
        fprintf(stderr, "no bundled NextN draft block (or the loader did not bind it)\n");
        return 1;
    }

    const hparams & hp = e.m.hp;
    const int hc = q4_hp(hp).hc_mult;
    const int hc_dim = hc * hp.n_embd;
    const int nv = hp.n_vocab;
    printf("model %s ctx=%d prompt=%d tail=%d hc=%d hc_dim=%d load=%.1fs\n", model, ctx, nprompt, tail, hc, hc_dim,
           load_s);

    {
        const int need = std::min((ctx + 64 + kBlockSize - 1) / kBlockSize, e.kv_block_limit());
        std::vector<int> bl;
        for (int i = 0; i < need; i++) {
            bl.push_back(e.alloc_block());
        }
        e.set_table(0, bl);
    }

    static const char * kDefaultPrompt =
            "The capital of Japan is Tokyo, and the country's largest city sits on the plain of the Kanto region. "
            "A small C++ function that reverses a singly linked list looks like this: while (node) { next = node->next; "
            "node->next = prev; prev = node; node = next; } return prev; The old lighthouse keeper climbed the spiral "
            "stairs every evening, trimmed the wick, and watched the fishing boats return through the grey Atlantic "
            "swell. He had done this for forty years, and the names of the men in the boats were as familiar to him "
            "as the names of his own children. One night the fog came in earlier than usual, thick and white, and the "
            "bell of the buoy seemed to ring from every direction at once. He lit the lamp, and the beam turned slowly "
            "over the water, and somewhere out there a horn answered him. ";
    std::string ptext = prompt_arg ? prompt_arg : kDefaultPrompt;
    std::vector<int> base = e.tk.encode(ptext);
    if (base.empty()) {
        fprintf(stderr, "empty prompt\n");
        return 1;
    }
    std::vector<int32_t> prompt((size_t)nprompt);
    for (int i = 0; i < nprompt; i++) {
        prompt[(size_t)i] = base[(size_t)(i % base.size())];
    }

    // ---- trunk, one token at a time: greedy tokens + final HC residual ----
    std::vector<float> lg((size_t)nv);
    std::vector<int32_t> fed((size_t)ctx, 0), nxt((size_t)ctx, 0);
    std::vector<float> hid((size_t)ctx * (size_t)hc_dim, 0.0f);
    e.reset_state();
    int32_t next_tok = prompt[0];
    t0 = clk::now();
    for (int p = 0; p < ctx; p++) {
        const int32_t tok = (p < nprompt) ? prompt[(size_t)p] : next_tok;
        int32_t pos = p, slot = 0;
        e.decode_batch(&tok, &pos, &slot, 1);
        e.sync_all();
        e.fetch_logits(0, lg.data());
        const int am = argmax_f(lg.data(), nv);
        q4_mtp_capture_residual(e, hid.data() + (size_t)p * hc_dim);
        fed[(size_t)p] = tok;
        nxt[(size_t)p] = am;
        next_tok = am;
    }
    const double trunk_s = ms_since(t0) / 1000.0;

    // ---- validation: the trunk's own head on a captured residual ----
    // q4_normal_head(hid[p-1]) must reproduce the trunk's argmax at p-1; a low
    // rate here would mean the captured residual or the head arithmetic is
    // wrong, not the draft.
    {
        int ok = 0, n = 0;
        std::vector<float> hl((size_t)nv);
        for (int p = 1; p < ctx; p += 7) {
            q4_normal_head(e, hid.data() + (size_t)(p - 1) * hc_dim, hl.data());
            if (argmax_f(hl.data(), nv) == nxt[(size_t)(p - 1)]) {
                ok++;
            }
            n++;
        }
        printf("trunk-head check: %d/%d = %.1f%% (hid[p-1]+output_hc+output == argmax at p-1)\n", ok, n,
               n ? 100.0 * ok / n : 0.0);
    }

    // ---- draft head ----
    const bool gpu_mode = getenv("PF_Q4_MTP_GPU") != nullptr;
    q4_mtp_state st;
    q4_mtp_gpu_state gst;
    if (gpu_mode) {
        const int gdev = getenv("PF_Q4_MTP_GPU_DEV") ? atoi(getenv("PF_Q4_MTP_GPU_DEV")) : 1;
        clk::time_point gi = clk::now();
        if (!q4_mtp_gpu_init(e, gst, ctx + 8, gdev)) {
            fprintf(stderr, "GPU draft init failed\n");
            return 1;
        }
        printf("gpu draft init %.1fs (dev %d)\n", ms_since(gi) / 1000.0, gdev);
        // Native dense draft path: the Q8_0 sidecar keeps its lossless grouped
        // planes, while the bundled Q5_K block must take the native k5t planes
        // read by dense_k5_gemm_launch (no dense int8 conversion copy).  A
        // mis-selected path here would silently fall back to the raw GEMV or
        // feed the int8 kernels stale/null planes on the first draft step.
        const qwen4exp_model_extras & MX = q4_model(e.m);
        bool all_k5 = MX.draft_layer != nullptr;
        const layer_t * DL = MX.draft_layer.get();
        if (DL) {
            const wt * dw[] = {&DL->wq,        &DL->wk,        &DL->wv,          &DL->wo,
                               &DL->ffn_gate,  &DL->ffn_up,    &DL->ffn_down};
            for (const wt * w : dw) {
                if (w->type != 13) {
                    all_k5 = false;
                }
            }
        }
        CHECK(gst.i8_dense);
        CHECK(gst.k5_dense == all_k5);
        CHECK(gst.kv_k && gst.kv_v);
        CHECK(kv_dtype_has_scales(gst.kv_type) == (gst.kv_ksc != nullptr && gst.kv_vsc != nullptr));
        CHECK(gst.kv_type == kv_dtype_t::f16 || gst.kv_type == kv_dtype_t::i8 || gst.kv_type == kv_dtype_t::i4);
        if (all_k5) {
            CHECK(gst.k5_xq && gst.k5_asa && gst.k5_xs);
            CHECK(gst.i8_wq.is_k5() && !gst.i8_wq.is_q8());
        } else {
            CHECK(!gst.k5_dense && gst.i8_wq.is_q8());
        }
        printf("dense draft path: %s\n", gst.k5_dense ? "native Q5_K k5t planes" : "Q8_0 grouped verbatim");
    } else {
        q4_mtp_init(e, st, ctx + 8);
    }
    std::vector<float> dh((size_t)hc_dim, 0.0f);
    const float * hprev = nullptr;
    const int K = 4;
    int hit[K] = {0, 0, 0, 0};
    int tot[K] = {0, 0, 0, 0};
    int thit[K] = {0, 0, 0, 0}; // generated-tail subset
    int ttot[K] = {0, 0, 0, 0};
    // Alignment probe: how often the step-0 prediction is the trunk's argmax at
    // offsets -1, 0 (the training target), +1, +2 from the fed position.
    int off_hit[4] = {0, 0, 0, 0};
    int off_tot[4] = {0, 0, 0, 0};
    double step_ms = 0.0;
    double commit_ms = 0.0;
    long step_n = 0;
    int built = 0;
    auto commit_to = [&](int upto) {
        while (built < upto) {
            const float * h = built > 0 ? hid.data() + (size_t)(built - 1) * hc_dim : nullptr;
            if (gpu_mode) {
                const auto c0 = clk::now();
                q4_mtp_gpu_commit(e, gst, fed[(size_t)built], h, built);
                commit_ms += ms_since(c0);
            } else {
                q4_mtp_commit(e, st, fed[(size_t)built], h, built);
            }
            built++;
        }
    };
    t0 = clk::now();
    // Anchors over the whole stream, not just the generated tail: the prompt
    // region is natural text, and per-step teacher-forced accuracy there is the
    // head's own quality rather than a property of one greedy loop.
    for (int p = 16; p <= ctx - 2; p += K) {
        commit_to(p); // prefix 0..p-1, teacher-forced
        if (!gpu_mode) {
            q4_mtp_cycle_begin(e, st);
        }
        hprev = &hid[(size_t)(p - 1) * hc_dim];
        for (int j = 0; j < K; j++) {
            const int at = p + j;
            if (at > ctx - 2) {
                break;
            }
            const auto s0 = clk::now();
            int pred = 0;
            if (gpu_mode) {
                pred = q4_mtp_gpu_step(e, gst, fed[(size_t)at], hprev, at, dh.data());
            } else {
                q4_mtp_step(e, st, fed[(size_t)at], hprev, at, lg.data(), dh.data());
                pred = argmax_f(lg.data(), nv);
            }
            step_ms += ms_since(s0);
            step_n++;
            const int want = nxt[(size_t)at]; // == fed[at+1]
            if (getenv("PF_Q4_MTP_TRACE") && p < nprompt && p % 64 == 16) {
                printf("trace p=%d j=%d fed=%d(%s) pred=%d(%s) want=%d(%s) %s\n", p, j, fed[(size_t)at],
                       e.tk.decode({fed[(size_t)at]}).c_str(), pred, e.tk.decode({pred}).c_str(), want,
                       e.tk.decode({want}).c_str(), pred == want ? "OK" : "XX");
            }
            if (j == 0) {
                for (int o = -1; o <= 2; o++) {
                    const int q = at + o;
                    if (q >= 0 && q < ctx) {
                        if (pred == nxt[(size_t)q]) {
                            off_hit[o + 1]++;
                        }
                        off_tot[o + 1]++;
                    }
                }
            }
            if (pred == want) {
                hit[j]++;
            }
            tot[j]++;
            if (at >= nprompt) {
                if (pred == want) {
                    thit[j]++;
                }
                ttot[j]++;
            }
            hprev = dh.data();
        }
    }
    const double draft_s = ms_since(t0) / 1000.0;

    const int g0 = nprompt;
    printf("trunk greedy from %d:", g0);
    for (int i = g0; i < std::min(ctx, g0 + 16); i++) {
        printf(" %d", fed[(size_t)i]);
    }
    printf("\n");
    printf("text: %s\n", e.tk.decode(std::vector<int>(fed.begin() + g0, fed.end())).c_str());
    int th = 0, tt = 0;
    for (int j = 0; j < K; j++) {
        th += hit[j];
        tt += tot[j];
        printf("step %d: %4d/%4d = %.1f%%\n", j, hit[j], tot[j], tot[j] ? 100.0 * hit[j] / tot[j] : 0.0);
    }
    printf("all:  %4d/%4d = %.1f%%   (trunk %.1fs, draft %.1fs, %.2f ms/step over %ld steps%s)\n", th, tt,
           tt ? 100.0 * th / tt : 0.0, trunk_s, draft_s, step_n ? step_ms / step_n : 0.0, step_n,
           gpu_mode ? " GPU" : " host");
    if (gpu_mode) {
        printf("gpu commit: %.2f ms/step over %d commits (total %.1fs)\n", built ? commit_ms / built : 0.0, built,
               commit_ms / 1000.0);
        q4_mtp_gpu_free(e, gst);
    }
    printf("step0 offset probe: pred==nxt[at-1] %.1f%%  nxt[at] %.1f%%  nxt[at+1] %.1f%%  nxt[at+2] %.1f%%\n",
           off_tot[0] ? 100.0 * off_hit[0] / off_tot[0] : 0.0, off_tot[1] ? 100.0 * off_hit[1] / off_tot[1] : 0.0,
           off_tot[2] ? 100.0 * off_hit[2] / off_tot[2] : 0.0, off_tot[3] ? 100.0 * off_hit[3] / off_tot[3] : 0.0);
    int tth = 0, ttt = 0;
    for (int j = 0; j < K; j++) {
        tth += thit[j];
        ttt += ttot[j];
    }
    printf("tail: step0 %.1f%% step1 %.1f%% step2 %.1f%% step3 %.1f%% (all %.1f%%)\n",
           ttot[0] ? 100.0 * thit[0] / ttot[0] : 0.0, ttot[1] ? 100.0 * thit[1] / ttot[1] : 0.0,
           ttot[2] ? 100.0 * thit[2] / ttot[2] : 0.0, ttot[3] ? 100.0 * thit[3] / ttot[3] : 0.0,
           ttt ? 100.0 * tth / ttt : 0.0);
    if (g_fail) {
        fprintf(stderr, "test_q4exp_mtp_accept: %d check(s) failed\n", g_fail);
        return 1;
    }
    return 0;
}
