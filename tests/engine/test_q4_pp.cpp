// qwen4exp two-stage prefill pipeline (PF_Q4_PP) integration test.
//
// Default PF_Q4_PP is auto-on: eligible two-GPU/full-bank configurations run
// the pipeline; explicit 0 disables it and explicit 1 forces it past the
// auto-only short-prompt heuristic.  This test drives the engine directly with
// synthetic tokens (stable token ids, no tokenizer dependence) and checks:
//   - serial vs auto/forced PP logits on a 3508-token prompt
//   - short-prompt auto fallback and explicit force
//   - fallback gates (host router, hist, ffcmp, no-shgpu, pref-dev-ids,
//     ablation, prefix-cache chunk-grid mismatch)
//   - prefix-cache cold capture, warm hit (auto serial suffix + forced PP
//     suffix resume), slot reuse and mixed prompts with two slots
//   - cancellation/error cleanup: no active deferred QSA updates, pc_active
//     cleared, pending checkpoints released (a following prefill still works)
//   - QSA sparse decode step after a warm resume
//
// usage: test_q4_pp <model.gguf>
//
// Env:
//   TEST_LAYER_MAP      default 0-19:gpu.0,20-39:gpu.1
//   TEST_Q4_PP_EXPECT_SERIAL=1  construct with the ambient env and assert the
//                       PP gate falls back to serial (used for non-DNNL /
//                       wrong-map fallback checks).  A model-owned qwen4exp MTP
//                       prompt prefill is now allowed to run PP (the capture
//                       hook lives inside the pipeline); this mode asserts one
//                       PP run when the draft is enabled on two devices.
//   PF_PREFIX_CACHE     0 disables the prefix-cache sections of this test
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <sys/resource.h>
#include <thread>
#include <vector>

#include "engine.h"
#include "device/device_profile.h"
#include "engine/arch/qwen4exp/mtp.h"
#include "mm/multimodal.h"

using namespace si;

static int g_fail = 0;
#define CHECK(cond)                                                                                                    \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                            \
            g_fail++;                                                                                                  \
        }                                                                                                              \
    } while (0)

static void env_set(const char * k, const char * v) {
    if (v) {
        setenv(k, v, 1);
    } else {
        unsetenv(k);
    }
}

static std::vector<int> make_prompt(int n, int seed) {
    std::vector<int> t((size_t)n);
    for (int i = 0; i < n; i++) {
        t[(size_t)i] = 200 + seed * 500 + (i % 251);
    }
    return t;
}

struct run_result {
    std::vector<float> log;
    int matched = 0;
    int nblocks = 0;
};

static run_result run_prefill(engine & e, const std::vector<int> & prompt, int slot, bool track_pc, bool reset,
                              bool retire = true) {
    run_result r;
    if (reset) {
        e.reset_state();
    }
    std::vector<int> blocks;
    if (track_pc) {
        r.matched = e.pc_admit(slot, prompt, blocks);
    }
    if (r.matched <= 0) {
        e.zero_slot(slot);
    }
    const int need = (int)((prompt.size() + 31) / 32);
    while ((int)blocks.size() < need) {
        const int b = e.alloc_block();
        CHECK(b >= 0);
        if (b < 0) {
            break;
        }
        blocks.push_back(b);
    }
    r.nblocks = (int)blocks.size();
    e.set_table(slot, blocks);
    if (r.matched < (int)prompt.size()) {
        e.prefill_text(prompt, slot, (int)prompt.size() - r.matched, r.matched);
    }
    r.log.assign((size_t)e.m.hp.n_vocab, 0.0f);
    e.fetch_logits(0, r.log.data());
    if (track_pc) {
        e.pc_commit(slot, prompt, blocks, (int)prompt.size());
    }
    if (retire) {
        e.pc_retire(slot, blocks);
    }
    return r;
}

struct cmp_stat {
    bool finite = true;
    double max_abs = 0.0;
    double rms_ref = 0.0;
    double rms_diff = 0.0;
    int top1_ref = -1;
    int top1_got = -1;
    float margin_ref = 0.0f;
    float margin_got = 0.0f;
};

static cmp_stat compare_logits(const char * tag, const std::vector<float> & ref, const std::vector<float> & got,
                               bool strict = true) {
    cmp_stat s;
    if (ref.size() != got.size() || ref.empty()) {
        fprintf(stderr, "FAIL compare %s: size mismatch %zu/%zu\n", tag, ref.size(), got.size());
        g_fail++;
        s.finite = false;
        return s;
    }
    double ss_ref = 0.0, ss_d = 0.0;
    float m1 = -INFINITY, m2 = -INFINITY, n1 = -INFINITY, n2 = -INFINITY;
    int i1 = -1, j1 = -1;
    for (size_t i = 0; i < ref.size(); i++) {
        const float a = ref[i], b = got[i];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            s.finite = false;
        }
        const double d = std::fabs((double)a - (double)b);
        if (d > s.max_abs) {
            s.max_abs = d;
        }
        ss_ref += (double)a * (double)a;
        ss_d += d * d;
        if (a > m1) {
            m2 = m1;
            m1 = a;
            i1 = (int)i;
        } else if (a > m2) {
            m2 = a;
        }
        if (b > n1) {
            n2 = n1;
            n1 = b;
            j1 = (int)i;
        } else if (b > n2) {
            n2 = b;
        }
    }
    s.top1_ref = i1;
    s.top1_got = j1;
    s.margin_ref = m1 - m2;
    s.margin_got = n1 - n2;
    s.rms_ref = std::sqrt(ss_ref / (double)ref.size());
    s.rms_diff = std::sqrt(ss_d / (double)ref.size());
    const double tol = [] {
        const char * t = si::env::str("TEST_Q4_PP_TOL");
        return t ? std::atof(t) : 0.25;
    }();
    fprintf(stderr,
            "[q4pptest] %s: finite=%d max|d|=%.6g rms_ref=%.5g rms_d=%.5g top1=%d/%d margin=%.4g/%.4g\n", tag,
            (int)s.finite, s.max_abs, s.rms_ref, s.rms_diff, s.top1_ref, s.top1_got, s.margin_ref,
            s.margin_got);
    CHECK(s.finite);
    CHECK(s.top1_ref == s.top1_got || s.margin_ref < 2.0f || s.margin_got < 2.0f);
    if (strict) {
        CHECK(s.max_abs <= tol * (1.0 + 0.05 * s.rms_ref));
    }
    return s;
}

int main(int argc, char ** argv) {
    const char * model_path = argc > 1 ? argv[1] : "/path/to/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
    if (!si::env::str("PF_KV_TYPE")) {
        setenv("PF_KV_TYPE", "f16", 1);
    }
    // oneDNN's f32 router GEMM is not bit-repeatable across calls (serial
    // repeats too; it flips an expert at a near tie).  Use the router kernel
    // for the strict PP/PC equality checks, then exercise the default router in
    // a separate semantic check below.
    const bool test_default_router = si::env::flag("TEST_Q4_PP_DEFAULT_ROUTER");
    if (!test_default_router) {
        setenv("PF_MOE_ROUTER_F32DNNL", "0", 1);
    }
    const bool ple_host = si::env::flag("TEST_Q4_PP_PLE_HOST");
    if (ple_host) {
        setenv("PF_Q4_PLEGPU_PF", "0", 1);
        setenv("PF_Q4_PLE_DEV", "0", 1);
    }
    // Prefix-cache capture takes the same device QSA prefill selector and
    // device PLE epilogue as a no-PC run; checkpoints snapshot the device
    // pool/ring at retained boundaries.  Warm PC runs must still reproduce the
    // cold PC run exactly.  A non-default PP chunk changes the dense batch M
    // and thus near-tie logits even without the prefix cache; compare
    // semantically in that A/B mode.
    const char * chunk_env = si::env::str("PF_Q4_PP_CHUNK");
    const bool alt_chunk = chunk_env && std::atoi(chunk_env) > 0 && std::atoi(chunk_env) != 1024;
    const bool expect_serial = si::env::flag("TEST_Q4_PP_EXPECT_SERIAL");
    // Model-owned MTP repeat / KV-precision downgrade / block-cleanup mode.
    // Needs the MTP draft (sidecar auto-detected or PF_Q4_MTP_DRAFT_FILE) and
    // is separate from the PP matrix because it changes the ambient KV path.
    const bool mtp_kv = si::env::flag("TEST_Q4_PP_MTP_KV");
    if (mtp_kv) {
        setenv("PF_Q4_MTP_DRAFT", "1", 1);
        if (!si::env::str("PF_Q4_MTP_K")) {
            setenv("PF_Q4_MTP_K", "4", 1);
        }
    }
    try {
        const bool big = si::env::flag("TEST_Q4_PP_BIG");
        engine_config ec;
        ec.model_path = model_path;
        ec.max_seq = big ? 131072 : 4096;
        // MTP mode uses exactly the context block cap (128 blocks for 4096
        // tokens) so the near-context prompt (4060 tokens -> 127 blocks) really
        // exercises the old prompt+max_tokens+k+slack over-reservation (130
        // blocks) and the per-cycle ensure_block_headroom growth.
        ec.n_blocks = big ? 4096 : (mtp_kv ? 128 : 512);
        ec.max_slots = (expect_serial || big || mtp_kv) ? 1 : 2;
        ec.prefix_cache = -1; // PF_PREFIX_CACHE (default on)
        ec.engram_ram_mb = engine_config::kEngramRamAuto;
        if (const char * em = si::env::str("TEST_ENGRAM_RAM_MB")) {
            ec.engram_ram_mb = (size_t)strtoull(em, nullptr, 10);
        }
        const char * lm = si::env::str("TEST_LAYER_MAP");
        ec.layer_map = lm ? lm : "0-19:gpu.0,20-39:gpu.1";
        if (si::env::str("TEST_Q4_PP_ENGINE_MT")) {
            ec.mtp_k = 1;
        }
        if (mtp_kv) {
            ec.mtp_k = 4;
        }
        engine e(ec);

        const int nvoc = e.m.hp.n_vocab;
        const bool pc_on = e.pc_enabled;
        fprintf(stderr,
                "[q4pptest] loaded: layers=%d vocab=%d pc=%d max_slots=%d state_slots=%d q4_pp_runs=%llu "
                "mtp_on=%d mtp_enabled=%d\n",
                e.m.hp.n_layer, nvoc, (int)pc_on, ec.max_slots, e.state_slots(),
                (unsigned long long)e.q4x_.q4_pp_runs_, (int)e.mtp.mtp_on, (int)q4_mtp_enabled(e));
        {
            const char * dn_env = si::env::str("PF_DENSE_NATIVE");
            for (size_t d = 0; d < e.q4x_.q4_dense_native_.size(); d++) {
                const bool want =
                        dn_env ? std::atoi(dn_env) != 0 : si::dev::for_queue(e.dev_queue((int)d)).wt.dense_native != 0;
                CHECK((e.q4x_.q4_dense_native_[d] != 0) == want);
            }
            if (e.q4x_.q4_dense_native_.size() >= 2 && e.q4x_.q4_dense_native_[0] && e.q4x_.q4_dense_native_[1]) {
                fprintf(stderr, "[q4pptest] dense stores: native on both devices (PP dense-native gate)\n");
            }
        }

        if (mtp_kv) {
            // ---- model-owned MTP: repeat block cleanup + KV precision fallback ----
            CHECK(e.mtp.mtp_on);
            CHECK(q4_mtp_enabled(e));
            CHECK(!e.q4x_.q4_mtp_no_mem_);
            CHECK(e.q4x_.q4_mtp_gpu != nullptr);
            CHECK(e.pool_used_blocks() == 0);
            // A live block must block the rebuild: the downgrade helper may only
            // touch an unused pool, so it can never corrupt KV or checkpoint
            // state after a request has started.
            const int live = e.alloc_block();
            CHECK(live >= 0);
            CHECK(!e.kv_downgrade_for_mtp("test-live-block"));
            e.free_block(live);
            CHECK(e.pool_used_blocks() == 0);

            const kv_dtype_t ok0 = e.kv_k_, ov0 = e.kv_v_;
            const kv_dtype_t nk0 = kv_dtype_next_lower(ok0), nv0 = kv_dtype_next_lower(ov0);
            const size_t cap0 = e.kv_bytes_cap();
            const int pcap0 = e.pool_cap;
            if (nk0 != ok0 || nv0 != ov0) {
                CHECK(e.kv_downgrade_for_mtp("test-step-1"));
                CHECK(e.kv_k_ == nk0 && e.kv_v_ == nv0);
                CHECK(kv_k_dtype() == nk0 && kv_v_dtype() == nv0);
                CHECK(e.kv_bytes_cap() < cap0);
                CHECK(e.pool_cap == pcap0);
                CHECK(e.pool_used_blocks() == 0);
                const int b = e.alloc_block();
                CHECK(b >= 0);
                e.free_block(b);
                CHECK(e.pool_used_blocks() == 0);
            }
            // Repeat MTP prompt near the context cap: old upfront
            // prompt+max_tokens+k+slack block reservation exceeded the 128-block
            // pool for a 4060-token prompt at ctx 4096 and false-fell back to
            // plain decode; ensure_block_headroom grows on demand instead.
            std::vector<int> pm = make_prompt(4060, 77);
            gen_params gp{};
            gp.max_tokens = 32;
            gp.temperature = 0.f;
            gp.top_k = 1;
            auto cb_count = [](int) { return true; };
            const uint64_t runs0 = e.q4x_.q4_mtp_runs_;
            const std::vector<int> out1 = q4_mtp_generate(e, pm, gp, cb_count, nullptr);
            CHECK((int)out1.size() == gp.max_tokens);
            CHECK(e.q4x_.q4_mtp_runs_ == runs0 + 1);
            CHECK(!e.q4x_.q4_mtp_no_mem_);
            CHECK(e.pool_used_blocks() == 0);
            const std::vector<int> out2 = q4_mtp_generate(e, pm, gp, cb_count, nullptr);
            CHECK((int)out2.size() == gp.max_tokens);
            CHECK(e.q4x_.q4_mtp_runs_ == runs0 + 2);
            CHECK(e.pool_used_blocks() == 0);
            CHECK(out1 == out2);

            // Continue down to i4 and exercise MTP on the lowest KV tier.
            const kv_dtype_t ok1 = e.kv_k_, ov1 = e.kv_v_;
            const kv_dtype_t nk1 = kv_dtype_next_lower(ok1), nv1 = kv_dtype_next_lower(ov1);
            const size_t cap1 = e.kv_bytes_cap();
            if (nk1 != ok1 || nv1 != ov1) {
                CHECK(e.kv_downgrade_for_mtp("test-step-2"));
                CHECK(e.kv_k_ == nk1 && e.kv_v_ == nv1);
                CHECK(e.kv_bytes_cap() < cap1);
                CHECK(e.pool_used_blocks() == 0);
            }
            CHECK(!e.kv_downgrade_for_mtp("test-exhausted"));
            const std::vector<int> ps = make_prompt(384, 5);
            gen_params gs{};
            gs.max_tokens = 16;
            gs.temperature = 0.f;
            gs.top_k = 1;
            const uint64_t runs1 = e.q4x_.q4_mtp_runs_;
            const std::vector<int> outs = q4_mtp_generate(e, ps, gs, cb_count, nullptr);
            CHECK((int)outs.size() == gs.max_tokens);
            CHECK(e.q4x_.q4_mtp_runs_ == runs1 + 1);
            CHECK(e.pool_used_blocks() == 0);

            // Prefix-cache cold capture + warm suffix still works after the
            // KV rebuild and MTP block cleanup (PC is enabled in this engine).
            if (pc_on) {
                env_set("PF_Q4_PP", "0");
                const int nvoc2 = e.m.hp.n_vocab;
                std::vector<int> pA = make_prompt(3508, 0);
                std::vector<int> blocks;
                const int need = (int)((pA.size() + 31) / 32);
                e.reset_state();
                int matched = e.pc_admit(0, pA, blocks);
                CHECK(matched == 0);
                while ((int)blocks.size() < need) {
                    int b = e.alloc_block();
                    CHECK(b >= 0);
                    if (b < 0) {
                        break;
                    }
                    blocks.push_back(b);
                }
                e.set_table(0, blocks);
                e.prefill_text(pA, 0, (int)pA.size() - matched, matched);
                std::vector<float> cold((size_t)nvoc2);
                e.fetch_logits(0, cold.data());
                e.pc_commit(0, pA, blocks, (int)pA.size());
                e.pc_retire(0, blocks);
                // PC cache nodes keep their cached KV blocks resident (that is
                // the warm hit), so the pool is not empty after retire; no more
                // than the request's blocks may be held.
                CHECK(e.pool_used_blocks() <= need);
                CHECK(e.pc_nodes() > 0);
                std::vector<int> blocks2;
                e.reset_state();
                matched = e.pc_admit(0, pA, blocks2);
                CHECK(matched == 3072);
                while ((int)blocks2.size() < need) {
                    int b = e.alloc_block();
                    CHECK(b >= 0);
                    if (b < 0) {
                        break;
                    }
                    blocks2.push_back(b);
                }
                e.set_table(0, blocks2);
                e.prefill_text(pA, 0, (int)pA.size() - matched, matched);
                std::vector<float> warm((size_t)nvoc2);
                e.fetch_logits(0, warm.data());
                e.pc_retire(0, blocks2);
                CHECK(e.pool_used_blocks() <= need);
                double maxd = 0.0;
                for (int i = 0; i < nvoc2; i++) {
                    maxd = std::max(maxd, (double)std::fabs(cold[(size_t)i] - warm[(size_t)i]));
                }
                fprintf(stderr, "[q4pptest] MTP-mode PC suffix max|d|=%.6g\n", maxd);
                CHECK(maxd <= 0.25);
                env_set("PF_Q4_PP", nullptr);
            }
            if (g_fail) {
                fprintf(stderr, "test_q4_pp(mtp-kv): %d check(s) failed\n", g_fail);
                return 1;
            }
            printf("test_q4_pp: MTP repeat/KV downgrade/block cleanup OK (kv %s -> %s -> %s)\n",
                   kv_dtype_name(ok0), kv_dtype_name(ok1), kv_dtype_name(e.kv_k_));
            return 0;
        }

        if (big) {
            // Optional long-context acceptance mode: cold PC capture through
            // the 128k QSA path, then a forced-PP warm resume, both with the
            // deterministic router and device PLE.  Warm must reproduce cold
            // exactly; also reports host peak RSS.
            struct rusage rul;
            getrusage(RUSAGE_SELF, &rul);
            fprintf(stderr, "[q4pptest] big load maxrss=%.1f MB\n", (double)rul.ru_maxrss / 1024.0);
            const std::vector<int> pb = make_prompt(126288, 0);
            env_set("PF_Q4_PP", nullptr);
            const run_result cold = run_prefill(e, pb, 0, true, true);
            CHECK(cold.matched == 0);
            const run_result warm = run_prefill(e, pb, 0, true, true);
            CHECK(warm.matched == 125952);
            env_set("PF_Q4_PP", "1");
            const run_result warmpp = run_prefill(e, pb, 0, true, true);
            CHECK(warmpp.matched == 125952);
            compare_logits("big warm PP vs big cold PC", cold.log, warmpp.log);
            // Long prompts capture only the latest checkpoint-window boundaries:
            // earlier ones would be evicted before the prompt completes.
            CHECK(e.pc_stat_evict_states == 0);
            size_t extra_floats = 0;
            for (const auto & st : e.q4x_.q4_pc_qsa_) {
                for (const auto & v : st.pool) {
                    extra_floats += v.size();
                }
                for (const auto & v : st.ring) {
                    extra_floats += v.size();
                }
            }
            for (const auto & st : e.q4x_.q4_pc_ple_) {
                extra_floats += st.hist.size() + st.prev.size();
            }
            struct rusage ru;
            getrusage(RUSAGE_SELF, &ru);
            fprintf(stderr, "[q4pptest] big: maxrss=%.1f MB pc_extra_host=%.1f MB\n",
                    (double)ru.ru_maxrss / 1024.0,
                    (double)extra_floats * sizeof(float) / (1024.0 * 1024.0));
            if (g_fail) {
                fprintf(stderr, "test_q4_pp(big): %d check(s) failed\n", g_fail);
                return 1;
            }
            printf("test_q4_pp: big 128k PC resume OK\n");
            return 0;
        }
        if (expect_serial) {
            env_set("PF_Q4_PP", "1");
            std::vector<int> p = make_prompt(si::env::flag("TEST_Q4_PP_SHORT") ? 640 : 3508, 0);
            const uint64_t r0 = e.q4x_.q4_pp_runs_;
            const bool mt_pp = q4_mtp_enabled(e) && e.q4x_.q4b_.size() > 1;
            run_result r;
            if (si::env::flag("TEST_Q4_PP_MM")) {
                mm_prompt mp;
                mp.tokens = p;
                mp.mrope.resize(p.size() * 4);
                for (size_t i = 0; i < p.size(); i++) {
                    for (int ss = 0; ss < 4; ss++) {
                        mp.mrope[(size_t)ss * p.size() + i] = (int32_t)i;
                    }
                }
                mp.img_row.assign(p.size(), -1);
                e.reset_state();
                e.zero_slot(0);
                std::vector<int> blocks;
                const int need = (int)((p.size() + 31) / 32);
                while ((int)blocks.size() < need) {
                    const int b = e.alloc_block();
                    CHECK(b >= 0);
                    if (b < 0) {
                        break;
                    }
                    blocks.push_back(b);
                }
                e.set_table(0, blocks);
                e.q4_prefill_mm(mp, 0);
                r.log.assign((size_t)nvoc, 0.0f);
                e.fetch_logits(0, r.log.data());
                e.pc_retire(0, blocks);
            } else {
                r = run_prefill(e, p, 0, false, true);
            }
            CHECK(r.log.size() == (size_t)nvoc);
            bool finite = true;
            for (float v : r.log) {
                finite = finite && std::isfinite(v);
            }
            CHECK(finite);
            if (mt_pp) {
                CHECK(e.q4x_.q4_pp_runs_ == r0 + 1);
            } else {
                CHECK(e.q4x_.q4_pp_runs_ == r0);
            }
            if (g_fail) {
                fprintf(stderr, "test_q4_pp(expect_serial): %d check(s) failed\n", g_fail);
                return 1;
            }
            if (mt_pp) {
                printf("test_q4_pp: model-owned MTP prompt prefill used PP OK\n");
            } else {
                printf("test_q4_pp: expect_serial fallback OK (no PP run)\n");
            }
            return 0;
        }

        const std::vector<int> pA = make_prompt(3508, 0);
        const std::vector<int> pB = make_prompt(3508, 1);
        const std::vector<int> pC = make_prompt(3508, 2);
        const std::vector<int> pS = make_prompt(640, 3);

        // ---- serial baseline (PF_Q4_PP=0), tracking disabled ----
        env_set("PF_Q4_PP", "0");
        const uint64_t runs0 = e.q4x_.q4_pp_runs_;
        const run_result serA = run_prefill(e, pA, 0, false, true);
        CHECK(e.q4x_.q4_pp_runs_ == runs0);
        const run_result serA_repeat = run_prefill(e, pA, 0, false, true);
        compare_logits("serial repeat A", serA.log, serA_repeat.log);
        const run_result serS = run_prefill(e, pS, 0, false, true);
        CHECK(e.q4x_.q4_pp_runs_ == runs0);

        // ---- auto-on (unset) runs the pipeline and matches serial ----
        env_set("PF_Q4_PP", nullptr);
        const run_result autoA = run_prefill(e, pA, 0, false, true);
        CHECK(e.q4x_.q4_pp_runs_ == runs0 + 1);
        compare_logits("auto vs serial A", serA.log, autoA.log, !alt_chunk);

        // ---- short prompt: auto stays serial, explicit 1 forces PP ----
        const run_result autoS = run_prefill(e, pS, 0, false, true);
        CHECK(e.q4x_.q4_pp_runs_ == runs0 + 1);
        compare_logits("auto short vs serial short", serS.log, autoS.log);
        env_set("PF_Q4_PP", "1");
        const run_result forceS = run_prefill(e, pS, 0, false, true);
        CHECK(e.q4x_.q4_pp_runs_ == runs0 + 2);
        compare_logits("force short vs serial short", serS.log, forceS.log, !alt_chunk);

        // ---- hard gate matrix: every gate falls back serial even with force ----
        struct gate_case {
            const char * name;
            const char * key;
            const char * val;
            bool compare_serial;
        };
        const gate_case gates[] = {
            {"hostrouter", "PF_Q4_HOSTROUTER", "1", true},
            {"hist", "PF_Q4_HIST", "1", true},
            {"ffcmp", "PF_Q4_FFCMP", "1", true},
            {"noshgpu", "PF_Q4_NO_SHGPU", "1", false},
            {"prefdevids", "PF_Q4_PREF_DEV_IDS", "0", true},
            {"nople", "PF_Q4_NOPLE", "1", false},
        };
        for (const gate_case & gc : gates) {
            env_set("PF_Q4_PP", "1");
            env_set(gc.key, gc.val);
            const uint64_t before = e.q4x_.q4_pp_runs_;
            const run_result gr = run_prefill(e, pS, 0, false, true);
            CHECK(e.q4x_.q4_pp_runs_ == before);
            bool finite = true;
            for (float v : gr.log) {
                finite = finite && std::isfinite(v);
            }
            CHECK(finite);
            if (gc.compare_serial) {
                compare_logits(gc.name, serS.log, gr.log);
            }
            env_set(gc.key, nullptr);
            env_set("PF_Q4_PP", nullptr);
        }

        // ---- prefix-cache cold capture, warm hit, PP resume ----
        if (pc_on) {
            std::vector<int> blocks;
            const int need = (int)((pA.size() + 31) / 32);
            env_set("PF_Q4_PP", nullptr);
            const uint64_t hits0 = e.pc_stat_hits;
            const uint64_t miss0 = e.pc_stat_misses;
            // tracking is enabled through pc_admit; cold run captures checkpoints
            const run_result pcCold = run_prefill(e, pA, 0, true, true);
            CHECK(pcCold.matched == 0);
            // Prefix-cache capture now runs the same device QSA prefill
            // selector and device PLE epilogue as a no-PC run; warm PC runs
            // must reproduce the cold PC run exactly.
            compare_logits("pc cold auto vs serial A", serA.log, pcCold.log, !alt_chunk);
            CHECK(e.pc_stat_misses > miss0);
            CHECK(e.pc_stat_hits == hits0);

            // warm hit: auto suffix is below the auto threshold -> serial suffix
            const run_result pcWarmAuto = run_prefill(e, pA, 0, true, true);
            CHECK(pcWarmAuto.matched == 3072);
            CHECK(e.pc_stat_hits == hits0 + 1);
            compare_logits("pc warm auto vs cold PC A", pcCold.log, pcWarmAuto.log);

            // warm hit with forced PP suffix (single chunk + tail, PP resume path)
            env_set("PF_Q4_PP", "1");
            const uint64_t runs_before_warm = e.q4x_.q4_pp_runs_;
            const run_result pcWarmPP = run_prefill(e, pA, 0, true, true);
            CHECK(pcWarmPP.matched == 3072);
            CHECK(e.q4x_.q4_pp_runs_ == runs_before_warm + 1);
            compare_logits("pc warm PP vs cold PC A", pcCold.log, pcWarmPP.log);
            env_set("PF_Q4_PP", nullptr);

            // mixed prompts / slot reuse: B on slot 1 (cold), then A on slot 1
            // (warm, slot reuse), and B on slot 0 (cold then warm)
            env_set("PF_Q4_PP", "0");
            const run_result serB = run_prefill(e, pB, 1, false, true);
            env_set("PF_Q4_PP", nullptr);
            const run_result pcB = run_prefill(e, pB, 1, true, true);
            CHECK(pcB.matched == 0);
            compare_logits("pc cold B slot1 vs serial B", serB.log, pcB.log, false);
            const run_result pcBwarm = run_prefill(e, pB, 0, true, true);
            CHECK(pcBwarm.matched == 3072);
            compare_logits("pc warm B slot0 vs cold PC B", pcB.log, pcBwarm.log);
            const run_result pcAw = run_prefill(e, pA, 1, true, true);
            CHECK(pcAw.matched == 3072);
            compare_logits("pc warm A slot1 vs cold PC A", pcCold.log, pcAw.log);

            // prefix-cache chunk-grid fallback (chunk512) even with force
            env_set("PF_Q4_PP", "1");
            env_set("PF_Q4_PP_CHUNK", "512");
            const uint64_t before_chunk = e.q4x_.q4_pp_runs_;
            const run_result grid = run_prefill(e, pA, 0, false, true);
            CHECK(e.q4x_.q4_pp_runs_ == before_chunk);
            compare_logits("pc chunk512 fallback vs serial A", serA.log, grid.log);
            env_set("PF_Q4_PP_CHUNK", nullptr);
            env_set("PF_Q4_PP", nullptr);

            // ---- one sparse decode step after a warm PP resume ----
            env_set("PF_Q4_PP", "1");
            e.reset_state();
            blocks.clear();
            const int m2 = e.pc_admit(0, pA, blocks);
            CHECK(m2 == 3072);
            if (m2 <= 0) {
                e.zero_slot(0);
            }
            while ((int)blocks.size() < need) {
                const int b = e.alloc_block();
                CHECK(b >= 0);
                if (b < 0) {
                    break;
                }
                blocks.push_back(b);
            }
            e.set_table(0, blocks);
            e.prefill_text(pA, 0, (int)pA.size() - m2, m2);
            // Choose the prefill argmax as the decode token in both runs.
            std::vector<float> fl((size_t)nvoc);
            e.fetch_logits(0, fl.data());
            int arg = 0;
            for (int i = 1; i < nvoc; i++) {
                if (fl[(size_t)i] > fl[(size_t)arg]) {
                    arg = i;
                }
            }
            int32_t tok = arg, pos = (int32_t)pA.size(), sl = 0;
            e.decode_batch(&tok, &pos, &sl, 1);
            std::vector<float> decPP((size_t)nvoc), decSer((size_t)nvoc);
            e.fetch_logits(0, decPP.data());
            e.pc_commit(0, pA, blocks, (int)pA.size());
            e.pc_retire(0, blocks);

            env_set("PF_Q4_PP", "0");
            const run_result fullSer = run_prefill(e, pA, 0, false, true);
            tok = arg;
            pos = (int32_t)pA.size();
            sl = 0;
            e.decode_batch(&tok, &pos, &sl, 1);
            e.fetch_logits(0, decSer.data());
            compare_logits("sparse decode after warm PP resume", decSer, decPP, false);
            compare_logits("full serial vs serial prefill A", serA.log, fullSer.log);
            env_set("PF_Q4_PP", nullptr);
            // ---- cancellation: pending states/QSA deferred updates released ----
            env_set("PF_Q4_PP", "0");
            const run_result serC = run_prefill(e, pC, 1, false, true);
            env_set("PF_Q4_PP", "1");
            e.reset_state();
            blocks.clear();
            const int matched = e.pc_admit(1, pC, blocks);
            CHECK(matched >= 0);
            if (matched <= 0) {
                e.zero_slot(1);
            }
            while ((int)blocks.size() < need) {
                const int b = e.alloc_block();
                CHECK(b >= 0);
                if (b < 0) {
                    break;
                }
                blocks.push_back(b);
            }
            e.set_table(1, blocks);
            std::atomic<bool> cancel{false};
            prefill_watch w;
            w.cancel = &cancel;
            std::thread canceler([&] {
                for (int spin = 0; spin < 20000; spin++) {
                    if (w.done.load(std::memory_order_relaxed) >= 1024) {
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::microseconds(200));
                }
                cancel.store(true, std::memory_order_relaxed);
            });
            e.prefill_text(pC, 1, (int)pC.size() - matched, matched, &w);
            canceler.join();
            const int done_cancel = w.done.load(std::memory_order_relaxed);
            CHECK(done_cancel < (int)pC.size());
            e.pc_retire(1, blocks);
            CHECK(!e.q4x_.qsa.pp_mode);
            bool any_pending = false;
            for (const auto & pp : e.q4x_.qsa.pending) {
                if (pp.active) {
                    any_pending = true;
                }
            }
            CHECK(!any_pending);
            CHECK(e.d_info->pc_active == 0);
            CHECK(e.d_info2_->pc_active == 0);
            // The abort helper must also drop an active deferred update (the
            // event-free case is enough to pin the field reset).
            if (!e.q4x_.qsa.pending.empty()) {
                auto & p0 = e.q4x_.qsa.pending[0];
                p0.active = true;
                p0.ik_ready = true;
                p0.has_ev = false;
                p0.inf = e.d_info;
                e.qsa_discard_pending();
                CHECK(!p0.active && !p0.ik_ready && p0.inf == nullptr);
            }
            env_set("PF_Q4_PP", nullptr);
            // A following warm request must still produce the baseline output.
            const run_result after_cancel = run_prefill(e, pC, 1, true, true);
            compare_logits("after cancel vs serial C", serC.log, after_cancel.log, false);

            // Repeated cancel cycles must not leak pending checkpoint slots;
            // a fresh cold+warm pair afterwards still captures and hits 3072.
            for (int cyc = 0; cyc < 4; cyc++) {
                std::vector<int> q = make_prompt(3508, 4 + cyc);
                env_set("PF_Q4_PP", "1");
                e.reset_state();
                blocks.clear();
                const int m = e.pc_admit(1, q, blocks);
                CHECK(m == 0);
                if (m <= 0) {
                    e.zero_slot(1);
                }
                while ((int)blocks.size() < need) {
                    const int b = e.alloc_block();
                    CHECK(b >= 0);
                    if (b < 0) {
                        break;
                    }
                    blocks.push_back(b);
                }
                e.set_table(1, blocks);
                std::atomic<bool> c2{false};
                prefill_watch w2;
                w2.cancel = &c2;
                std::thread t2([&] {
                    for (int spin = 0; spin < 20000; spin++) {
                        if (w2.done.load(std::memory_order_relaxed) >= 1024) {
                            break;
                        }
                        std::this_thread::sleep_for(std::chrono::microseconds(200));
                    }
                    c2.store(true, std::memory_order_relaxed);
                });
                e.prefill_text(q, 1, (int)q.size() - m, m, &w2);
                t2.join();
                CHECK(w2.done.load(std::memory_order_relaxed) < (int)q.size());
                e.pc_retire(1, blocks);
                bool ap = false;
                for (const auto & pp : e.q4x_.qsa.pending) {
                    ap = ap || pp.active;
                }
                CHECK(!ap);
                CHECK(!e.q4x_.qsa.pp_mode);
                CHECK(e.d_info->pc_active == 0 && e.d_info2_->pc_active == 0);
            }
            env_set("PF_Q4_PP", nullptr);
            const std::vector<int> pE = make_prompt(3508, 8);
            const run_result coldE = run_prefill(e, pE, 0, true, true);
            CHECK(coldE.matched == 0);
            const run_result warmE = run_prefill(e, pE, 0, true, true);
            CHECK(warmE.matched == 3072);
            compare_logits("after repeated cancels warm vs cold", coldE.log, warmE.log);

        } else {
            fprintf(stderr, "[q4pptest] prefix cache disabled; skipping PC/cancel sections\n");
        }

        // ---- default oneDNN f32 router: PP still matches semantically ----
        if (!test_default_router) {
            env_set("PF_MOE_ROUTER_F32DNNL", nullptr);
            env_set("PF_Q4_PP", "0");
            const run_result ser_rt = run_prefill(e, pA, 0, false, true);
            env_set("PF_Q4_PP", nullptr);
            const run_result pp_rt = run_prefill(e, pA, 0, false, true);
            compare_logits("default router auto vs serial", ser_rt.log, pp_rt.log, false);
            setenv("PF_MOE_ROUTER_F32DNNL", "0", 1);
        }

        // ---- multi-slot: PP on slot 1 gives the same result as serial slot 1 ----
        env_set("PF_Q4_PP", "0");
        const run_result serB1 = run_prefill(e, pB, 1, false, true);
        env_set("PF_Q4_PP", nullptr);
        const run_result autoB1 = run_prefill(e, pB, 1, false, true);
        compare_logits("auto slot1 vs serial slot1", serB1.log, autoB1.log, !alt_chunk);

        if (g_fail) {
            fprintf(stderr, "test_q4_pp: %d check(s) failed\n", g_fail);
            return 1;
        }
        printf("test_q4_pp: all checks OK\n");
        return 0;
    } catch (const std::exception & ex) {
        fprintf(stderr, "error: %s\n", ex.what());
        return 1;
    }
}
