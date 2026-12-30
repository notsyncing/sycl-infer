// qwen4exp concurrent multi-row decode oracle.
//
// Feeds different sequences in different state slots / positions through
// engine::decode_batch as one N-row batch and compares each row's logits,
// step by step, against serial one-row decode of the same teacher-forced
// tokens.  Batching changes the floating-point accumulation order (and picks
// the native batched GEMM / device PLE projection), so the oracle is the
// near-tie contract from AGENTS.md: no confident top-1 flip (serial
// top1-top2 gap >= 2), finite logits, every row really moves, rows are not
// copies of one another, and slot state is reset / isolated across reuse.
//
// Covers:
//   * N rows in distinct slots with distinct prompt lengths/positions
//   * slot reuse after zero_slot() (PLE / GDN / conv / QSA slot state reset)
//   * multi-row decode after a prefix-cache warm resume (PC on)
//   * long context past QSA idx_top_k (multi-row sparse host path, 2 slots)
//   * max-slots up to 32 (TEST_Q4_MAX_SLOTS, TEST_Q4_BATCH_ROWS)
//
// usage: test_q4_concurrent <35B.gguf>
//
// Env:
//   TEST_LAYER_MAP      layer map (default 0-19:gpu.0,20-39:gpu.1)
//   TEST_MOE_VRAM_MB    expert bank budget (default 17500)
//   TEST_Q4_MAX_SLOTS   engine max_slots (default 8; 32 for the full row test)
//   TEST_Q4_BATCH_ROWS  rows in the different-slot phase (default 8, <=32)
//   TEST_Q4_STREAM_N    teacher-forced steps (default 8)
//   TEST_Q4_DEFAULT_ROUTER=1 keeps oneDNN f32 router (non-repeatable at ties)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "engine.h"
#include "device/device_profile.h"

using namespace si;

static int g_fail = 0;
#define CHECK(cond)                                                                                                    \
    do {                                                                                                               \
        if (!(cond)) {                                                                                             \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                        \
            g_fail++;                                                                                              \
        }                                                                                                              \
    } while (0)

static std::vector<int> syn_prompt(int n, int seed, int nvoc) {
    std::vector<int> t((size_t)n);
    const int span = std::max(1, nvoc - 2000);
    for (int i = 0; i < n; i++) {
        t[(size_t)i] = 1000 + (int)(((long long)seed * 7919 + (long long)i * 131 + (long long)(i * i) % 97) % span);
    }
    return t;
}

struct series_stats {
    int steps = 0;
    int top1_same = 0;
    int flips = 0;
    double max_flip_margin = 0.0;
    double kl_mean = 0.0;
    double max_abs = 0.0;
    int nonfinite = 0;
};

// Compare one row's [steps][nvoc] logits against the serial baseline.
static series_stats compare_series(const float * ref, const float * got, int nvoc, int steps) {
    series_stats st;
    st.steps = steps;
    for (int s = 0; s < steps; s++) {
        const float * x = ref + (size_t)s * (size_t)nvoc;
        const float * y = got + (size_t)s * (size_t)nvoc;
        int ai = 0, bi = 0;
        float m1 = -INFINITY, m2 = -INFINITY, n1 = -INFINITY, n2 = -INFINITY;
        double md = 0.0;
        for (int v = 0; v < nvoc; v++) {
            if (!std::isfinite(x[v]) || !std::isfinite(y[v])) {
                st.nonfinite++;
            }
            if (x[v] > m1) {
                m2 = m1;
                m1 = x[v];
                ai = v;
            } else if (x[v] > m2) {
                m2 = x[v];
            }
            if (y[v] > n1) {
                n2 = n1;
                n1 = y[v];
                bi = v;
            } else if (y[v] > n2) {
                n2 = y[v];
            }
            const double d = std::fabs((double)x[v] - (double)y[v]);
            if (d > md) {
                md = d;
            }
        }
        if (ai == bi) {
            st.top1_same++;
        } else {
            st.flips++;
            const double margin = (double)m1 - (double)m2;
            if (margin > st.max_flip_margin) {
                st.max_flip_margin = margin;
            }
        }
        if (md > st.max_abs) {
            st.max_abs = md;
        }
        // KL(ref || got) in double.
        double lse_x = 0.0, lse_y = 0.0;
        const double mx = (double)m1 > (double)n1 ? (double)m1 : (double)n1;
        for (int v = 0; v < nvoc; v++) {
            lse_x += std::exp((double)x[v] - mx);
            lse_y += std::exp((double)y[v] - mx);
        }
        const double lx = mx + std::log(lse_x);
        const double ly = mx + std::log(lse_y);
        double kl = 0.0;
        for (int v = 0; v < nvoc; v++) {
            const double px = std::exp((double)x[v] - lx);
            kl += px * (((double)x[v] - lx) - ((double)y[v] - ly));
        }
        st.kl_mean += kl;
    }
    if (steps > 0) {
        st.kl_mean /= (double)steps;
    }
    return st;
}

static bool series_moved(const float * lg, int nvoc, int steps) {
    for (int s = 0; s + 1 < steps; s++) {
        double d = 0.0;
        const float * a = lg + (size_t)s * (size_t)nvoc;
        const float * b = lg + (size_t)(s + 1) * (size_t)nvoc;
        for (int v = 0; v < nvoc; v++) {
            d += std::fabs((double)a[v] - (double)b[v]);
        }
        if (d > 0.0) {
            return true;
        }
    }
    return false;
}

static bool series_distinct(const float * a, const float * b, int nvoc, int steps) {
    for (int s = 0; s < steps; s++) {
        const float * x = a + (size_t)s * (size_t)nvoc;
        const float * y = b + (size_t)s * (size_t)nvoc;
        bool diff = false;
        for (int v = 0; v < nvoc && !diff; v++) {
            diff = x[v] != y[v];
        }
        if (diff) {
            return true;
        }
    }
    return false;
}

struct row_blocks {
    std::vector<std::vector<int>> b;
    std::vector<std::vector<int>> prompts;
};

static void alloc_row_blocks(engine & e, const std::vector<std::vector<int>> & prompts, int steps, row_blocks & rb) {
    rb.b.assign(prompts.size(), {});
    for (size_t r = 0; r < prompts.size(); r++) {
        const int need = ((int)prompts[r].size() + steps + 31) / 32 + 1;
        for (int i = 0; i < need; i++) {
            const int blk = e.alloc_block();
            CHECK(blk >= 0);
            if (blk >= 0) {
                rb.b[r].push_back(blk);
            }
        }
        e.set_table((int)r, rb.b[r]);
    }
}

static void free_row_blocks(engine & e, row_blocks & rb) {
    for (auto & v : rb.b) {
        for (int blk : v) {
            e.free_block(blk);
        }
        v.clear();
    }
}

static void prefill_rows(engine & e, const std::vector<std::vector<int>> & prompts, row_blocks & rb) {
    for (size_t r = 0; r < prompts.size(); r++) {
        e.set_table((int)r, rb.b[r]);
        e.prefill_text(prompts[r], (int)r, (int)prompts[r].size(), 0);
    }
}

// Serial baseline for one multi-row run: decode each row alone, one forward.
static void decode_series_serial(engine & e, const std::vector<std::vector<int>> & prompts,
                                 const std::vector<int> & stream, int steps, std::vector<float> & out, int nvoc) {
    const int nr = (int)prompts.size();
    out.assign((size_t)nr * (size_t)steps * (size_t)nvoc, 0.0f);
    std::vector<float> row((size_t)nvoc);
    for (int s = 0; s < steps; s++) {
        for (int r = 0; r < nr; r++) {
            int32_t tok = stream[(size_t)s];
            int32_t pos = (int32_t)prompts[(size_t)r].size() + s;
            int32_t slot = r;
            e.decode_batch(&tok, &pos, &slot, 1);
            e.fetch_logits(0, row.data());
            std::copy(row.begin(), row.end(),
                      out.begin() + (((size_t)r * (size_t)steps + (size_t)s) * (size_t)nvoc));
        }
    }
}

// Batched run: all rows in one multi-row forward per step.
static void decode_series_batch(engine & e, const std::vector<std::vector<int>> & prompts,
                                const std::vector<int> & stream, int steps, std::vector<float> & out, int nvoc) {
    const int nr = (int)prompts.size();
    out.assign((size_t)nr * (size_t)steps * (size_t)nvoc, 0.0f);
    std::vector<int32_t> toks((size_t)nr), poss((size_t)nr), slots((size_t)nr);
    std::vector<float> row((size_t)nvoc);
    for (int s = 0; s < steps; s++) {
        for (int r = 0; r < nr; r++) {
            toks[(size_t)r] = stream[(size_t)s];
            poss[(size_t)r] = (int32_t)prompts[(size_t)r].size() + s;
            slots[(size_t)r] = r;
        }
        e.decode_batch(toks.data(), poss.data(), slots.data(), nr);
        for (int r = 0; r < nr; r++) {
            e.fetch_logits(r, row.data());
            std::copy(row.begin(), row.end(),
                      out.begin() + (((size_t)r * (size_t)steps + (size_t)s) * (size_t)nvoc));
        }
    }
}

int main(int argc, char ** argv) {
    const char * model_path =
        argc > 1 ? argv[1] : "/data/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
    if (!si::env::str("PF_KV_TYPE")) {
        setenv("PF_KV_TYPE", "f16", 1);
    }
    if (!si::env::flag("TEST_Q4_DEFAULT_ROUTER")) {
        // The f32 oneDNN router is not repeatable across calls; the deterministic
        // router kernel isolates the multi-row state/logit contract here.  The
        // server default is exercised by the concurrency measurements.
        setenv("PF_MOE_ROUTER_F32DNNL", "0", 1);
    }
    const char * lm = si::env::str("TEST_LAYER_MAP");
    const char * mv = si::env::str("TEST_MOE_VRAM_MB");
    const int max_slots_env = si::env::str("TEST_Q4_MAX_SLOTS") ? std::atoi(si::env::str("TEST_Q4_MAX_SLOTS")) : 8;
    int rows_env = si::env::str("TEST_Q4_BATCH_ROWS") ? std::atoi(si::env::str("TEST_Q4_BATCH_ROWS")) : 8;
    const int steps = si::env::str("TEST_Q4_STREAM_N") ? std::atoi(si::env::str("TEST_Q4_STREAM_N")) : 8;
    try {
        engine_config ec;
        ec.model_path = model_path;
        ec.max_seq = 4096;
        ec.n_blocks = 512;
        ec.max_slots = std::max(1, std::min(kMaxB, max_slots_env));
        ec.prefix_cache = 1; // multi-row decode must work with PC (default) on
        ec.engram_ram_mb = engine_config::kEngramRamAuto;
        if (const char * em = si::env::str("TEST_ENGRAM_RAM_MB")) {
            ec.engram_ram_mb = (size_t)strtoull(em, nullptr, 10);
        }
        ec.layer_map = lm ? lm : "0-19:gpu.0,20-39:gpu.1";
        ec.moe_vram_mb = mv ? (size_t)strtoull(mv, nullptr, 10) : (size_t)17500;
        engine e(ec);
        const int nvoc = e.m.hp.n_vocab;
        const int nr = std::max(2, std::min({rows_env, ec.max_slots, kMaxB}));
        static const bool dbg = si::env::flag("TEST_Q4_CONC_DEBUG");
        fprintf(stderr,
                "[q4conc] loaded: layers=%d vocab=%d pc=%d max_slots=%d state_slots=%d rows=%d steps=%d\n",
                e.m.hp.n_layer, nvoc, (int)e.pc_enabled, ec.max_slots, e.state_slots(), nr, steps);
        CHECK(e.pc_enabled);
        CHECK(e.state_slots() >= std::min(ec.max_slots, kMaxB));
        {
            const char * dn_env = si::env::str("PF_DENSE_NATIVE");
            for (size_t d = 0; d < e.q4x_.q4_dense_native_.size(); d++) {
                const bool want =
                        dn_env ? std::atoi(dn_env) != 0 : si::dev::for_queue(e.dev_queue((int)d)).wt.dense_native != 0;
                CHECK((e.q4x_.q4_dense_native_[d] != 0) == want);
            }
            int ndn = 0;
            for (char v : e.q4x_.q4_dense_native_) {
                ndn += v ? 1 : 0;
            }
            fprintf(stderr, "[q4conc] dense stores: native devices=%d/%zu\n", ndn, e.q4x_.q4_dense_native_.size());
        }

        std::vector<int> stream((size_t)std::max(steps, 4));
        for (size_t i = 0; i < stream.size(); i++) {
            stream[i] = 10000 + (int)(i * 977);
        }

        // ---- 1. N rows, distinct slots, distinct prompt lengths / positions ----
        {
            std::vector<std::vector<int>> prompts((size_t)nr);
            for (int r = 0; r < nr; r++) {
                const int len = 5 + ((r * 3) % 17);
                prompts[(size_t)r] = syn_prompt(len, 100 + r, nvoc);
            }
            row_blocks rb;
            std::vector<float> base, bat;
            e.reset_state();
            alloc_row_blocks(e, prompts, steps, rb);
            prefill_rows(e, prompts, rb);
            decode_series_serial(e, prompts, stream, steps, base, nvoc);
            free_row_blocks(e, rb);

            e.reset_state();
            alloc_row_blocks(e, prompts, steps, rb);
            prefill_rows(e, prompts, rb);
            decode_series_batch(e, prompts, stream, steps, bat, nvoc);
            free_row_blocks(e, rb);

            int worst_flips = 0;
            double worst_kl = 0.0, worst_abs = 0.0, worst_margin = 0.0;
            int moved = 0, distinct_steps = 0;
            for (int r = 0; r < nr; r++) {
                const float * b0 = base.data() + (size_t)r * (size_t)steps * (size_t)nvoc;
                const float * b1 = bat.data() + (size_t)r * (size_t)steps * (size_t)nvoc;
                const series_stats st = compare_series(b0, b1, nvoc, steps);
                CHECK(st.nonfinite == 0);
                CHECK(st.max_flip_margin < 2.0); // confident top-1 flips are defects
                if (series_moved(b1, nvoc, steps)) {
                    moved++;
                }
                worst_flips = std::max(worst_flips, st.flips);
                worst_kl = std::max(worst_kl, st.kl_mean);
                worst_abs = std::max(worst_abs, st.max_abs);
                worst_margin = std::max(worst_margin, st.max_flip_margin);
                if (dbg || st.flips) {
                    fprintf(stderr,
                            "[q4conc] rows r=%d: top1 %d/%d flips=%d max_flip_margin=%.4g KLmean=%.4g max|d|=%.4g\n",
                            r, st.top1_same, st.steps, st.flips, st.max_flip_margin, st.kl_mean, st.max_abs);
                }
            }
            for (int s = 0; s < steps; s++) {
                int diff_rows = 0;
                for (int r = 0; r < nr; r++) {
                    const float * a = bat.data() + ((size_t)r * (size_t)steps + (size_t)s) * (size_t)nvoc;
                    const float * b = bat.data() + ((size_t)0 * (size_t)steps + (size_t)s) * (size_t)nvoc;
                    if (r == 0 || !series_distinct(a, b, nvoc, 1)) {
                        continue;
                    }
                    diff_rows++;
                }
                if (diff_rows > 0) {
                    distinct_steps++;
                }
            }
            printf("[q4conc] phase=rows n=%d steps=%d moved=%d/%d distinct_steps=%d/%d worst_flips=%d "
                   "max_flip_margin=%.4g KLmean<=%.4g max|d|<=%.4g\n",
                   nr, steps, moved, nr, distinct_steps, steps, worst_flips, worst_margin, worst_kl, worst_abs);
            CHECK(moved == nr);
            CHECK(distinct_steps == steps);
        }

        // ---- 2. slot reuse: dirty slot 0 -> zero_slot -> fresh sequence ----
        {
            std::vector<int> dirty = syn_prompt(11, 301, nvoc);
            std::vector<int> reused = syn_prompt(9, 302, nvoc);
            std::vector<int> blocks_dirty, blocks_reuse, blocks_fresh;
            auto alloc_for = [&](const std::vector<int> & p, std::vector<int> & bs) {
                const int need = ((int)p.size() + steps + 31) / 32 + 1;
                for (int i = 0; i < need; i++) {
                    const int b = e.alloc_block();
                    CHECK(b >= 0);
                    if (b >= 0) {
                        bs.push_back(b);
                    }
                }
            };
            e.reset_state();
            alloc_for(dirty, blocks_dirty);
            e.set_table(0, blocks_dirty);
            e.prefill_text(dirty, 0, (int)dirty.size(), 0);
            for (int s = 0; s < 3; s++) {
                int32_t tok = stream[(size_t)s];
                int32_t pos = (int32_t)dirty.size() + s;
                int32_t slot = 0;
                e.decode_batch(&tok, &pos, &slot, 1);
            }
            // Reuse slot 0 after zeroing only this slot's recurrent/PLE/QSA state.
            e.zero_slot(0);
            alloc_for(reused, blocks_reuse);
            e.set_table(0, blocks_reuse);
            e.prefill_text(reused, 0, (int)reused.size(), 0);
            std::vector<float> got((size_t)nvoc);
            int32_t tok = stream[0];
            int32_t pos = (int32_t)reused.size();
            int32_t slot = 0;
            e.decode_batch(&tok, &pos, &slot, 1);
            e.fetch_logits(0, got.data());

            // Fresh baseline for the same reuse prompt on a clean engine state.
            e.reset_state();
            alloc_for(reused, blocks_fresh);
            e.set_table(0, blocks_fresh);
            e.prefill_text(reused, 0, (int)reused.size(), 0);
            tok = stream[0];
            pos = (int32_t)reused.size();
            slot = 0;
            e.decode_batch(&tok, &pos, &slot, 1);
            std::vector<float> fresh((size_t)nvoc);
            e.fetch_logits(0, fresh.data());
            const series_stats st = compare_series(fresh.data(), got.data(), nvoc, 1);
            printf("[q4conc] phase=slot_reuse top1=%d/%d flips=%d max_flip_margin=%.4g KLmean=%.4g max|d|=%.4g\n",
                   st.top1_same, st.steps, st.flips, st.max_flip_margin, st.kl_mean, st.max_abs);
            CHECK(st.nonfinite == 0);
            CHECK(st.max_flip_margin < 2.0);
            CHECK(st.kl_mean < 0.05);
            for (int b : blocks_dirty) {
                e.free_block(b);
            }
            for (int b : blocks_reuse) {
                e.free_block(b);
            }
            for (int b : blocks_fresh) {
                e.free_block(b);
            }
        }

        // ---- 3. multi-row decode after prefix-cache warm resume ----
        if (ec.max_slots >= 2) {
            const int lenA = 1088, lenB = 1056;
            const int pc_steps = std::min(steps, 4);
            std::vector<std::vector<int>> prompts = {syn_prompt(lenA, 11, nvoc), syn_prompt(lenB, 12, nvoc)};
            row_blocks rb;
            std::vector<float> base, warm;
            // Cold baseline with no cache admission (tracking off).
            e.reset_state();
            alloc_row_blocks(e, prompts, pc_steps, rb);
            prefill_rows(e, prompts, rb);
            decode_series_serial(e, prompts, stream, pc_steps, base, nvoc);
            free_row_blocks(e, rb);

            // Cold capture for both slots, then retire their blocks (cache nodes
            // keep their checkpoint states).
            for (int r = 0; r < 2; r++) {
                e.reset_state();
                std::vector<int> bs;
                const int matched = e.pc_admit(r, prompts[(size_t)r], bs);
                CHECK(matched == 0);
                if (matched <= 0) {
                    e.zero_slot(r);
                }
                const int need = ((int)prompts[(size_t)r].size() + pc_steps + 31) / 32 + 1;
                while ((int)bs.size() < need) {
                    const int b = e.alloc_block();
                    CHECK(b >= 0);
                    if (b < 0) {
                        break;
                    }
                    bs.push_back(b);
                }
                e.set_table(r, bs);
                e.prefill_text(prompts[(size_t)r], r, (int)prompts[(size_t)r].size(), 0);
                e.pc_commit(r, prompts[(size_t)r], bs, (int)prompts[(size_t)r].size());
                e.pc_retire(r, bs);
            }
            CHECK(e.pc_stat_states > 0);

            // Warm resume both slots, then decode the pair together.
            e.reset_state();
            std::vector<std::vector<int>> blocks(2);
            int matched[2] = {0, 0};
            for (int r = 0; r < 2; r++) {
                matched[r] = e.pc_admit(r, prompts[(size_t)r], blocks[(size_t)r]);
                CHECK(matched[r] > 0);
                if (matched[r] <= 0) {
                    e.zero_slot(r);
                }
                const int need = ((int)prompts[(size_t)r].size() + pc_steps + 31) / 32 + 1;
                while ((int)blocks[(size_t)r].size() < need) {
                    const int b = e.alloc_block();
                    CHECK(b >= 0);
                    if (b < 0) {
                        break;
                    }
                    blocks[(size_t)r].push_back(b);
                }
                e.set_table(r, blocks[(size_t)r]);
                if (matched[r] < (int)prompts[(size_t)r].size()) {
                    e.prefill_text(prompts[(size_t)r], r, (int)prompts[(size_t)r].size() - matched[r], matched[r]);
                }
            }
            decode_series_batch(e, prompts, stream, pc_steps, warm, nvoc);
            int worst_flips = 0;
            double worst_margin = 0.0, worst_kl = 0.0, worst_abs = 0.0;
            for (int r = 0; r < 2; r++) {
                const float * b0 = base.data() + (size_t)r * (size_t)pc_steps * (size_t)nvoc;
                const float * b1 = warm.data() + (size_t)r * (size_t)pc_steps * (size_t)nvoc;
                const series_stats st = compare_series(b0, b1, nvoc, pc_steps);
                CHECK(st.nonfinite == 0);
                CHECK(st.max_flip_margin < 2.0);
                worst_flips = std::max(worst_flips, st.flips);
                worst_margin = std::max(worst_margin, st.max_flip_margin);
                worst_kl = std::max(worst_kl, st.kl_mean);
                worst_abs = std::max(worst_abs, st.max_abs);
                if (dbg || st.flips) {
                    fprintf(stderr,
                            "[q4conc] pc r=%d matched=%d: top1 %d/%d flips=%d max_flip_margin=%.4g "
                            "KLmean=%.4g max|d|=%.4g\n",
                            r, matched[r], st.top1_same, st.steps, st.flips, st.max_flip_margin, st.kl_mean,
                            st.max_abs);
                }
            }
            printf("[q4conc] phase=prefix_cache matched=[%d,%d] steps=%d worst_flips=%d max_flip_margin=%.4g "
                   "KLmean<=%.4g max|d|<=%.4g\n",
                   matched[0], matched[1], pc_steps, worst_flips, worst_margin, worst_kl, worst_abs);
            for (int r = 0; r < 2; r++) {
                e.pc_retire(r, blocks[(size_t)r]);
            }
        }

        // ---- 4. long context past QSA idx_top_k: multi-row sparse path ----
        if (ec.max_slots >= 2) {
            const int long_steps = std::min(steps, 3);
            const int lenA = 2060, lenB = 2084;
            std::vector<std::vector<int>> prompts = {syn_prompt(lenA, 21, nvoc), syn_prompt(lenB, 22, nvoc)};
            row_blocks rb;
            std::vector<float> base, bat;
            e.reset_state();
            alloc_row_blocks(e, prompts, long_steps, rb);
            prefill_rows(e, prompts, rb);
            decode_series_serial(e, prompts, stream, long_steps, base, nvoc);
            free_row_blocks(e, rb);

            e.reset_state();
            alloc_row_blocks(e, prompts, long_steps, rb);
            prefill_rows(e, prompts, rb);
            decode_series_batch(e, prompts, stream, long_steps, bat, nvoc);
            free_row_blocks(e, rb);
            int worst_flips = 0;
            double worst_margin = 0.0, worst_kl = 0.0, worst_abs = 0.0;
            for (int r = 0; r < 2; r++) {
                const float * b0 = base.data() + (size_t)r * (size_t)long_steps * (size_t)nvoc;
                const float * b1 = bat.data() + (size_t)r * (size_t)long_steps * (size_t)nvoc;
                const series_stats st = compare_series(b0, b1, nvoc, long_steps);
                CHECK(st.nonfinite == 0);
                CHECK(st.max_flip_margin < 2.0);
                worst_flips = std::max(worst_flips, st.flips);
                worst_margin = std::max(worst_margin, st.max_flip_margin);
                worst_kl = std::max(worst_kl, st.kl_mean);
                worst_abs = std::max(worst_abs, st.max_abs);
                if (dbg || st.flips) {
                    fprintf(stderr,
                            "[q4conc] long r=%d: top1 %d/%d flips=%d max_flip_margin=%.4g KLmean=%.4g max|d|=%.4g\n",
                            r, st.top1_same, st.steps, st.flips, st.max_flip_margin, st.kl_mean, st.max_abs);
                }
            }
            printf("[q4conc] phase=long_sparse steps=%d worst_flips=%d max_flip_margin=%.4g KLmean<=%.4g "
                   "max|d|<=%.4g\n",
                   long_steps, worst_flips, worst_margin, worst_kl, worst_abs);
        }

        // ---- 5. one-token prefill tail vs decode (32 + 1 tokens) ----
        // A single remaining token after a full 32-row chunk takes the mode-1
        // tail with M=1.  Its oneDNN gemv path must quantize activation group
        // sums for the grouped GEMV, otherwise the last hidden state is wrong
        // and the stream degenerates (Giraffe long-input load caught this).
        {
            const std::vector<int> p33 = syn_prompt(33, 7701, nvoc);
            const std::vector<int> p32(p33.begin(), p33.begin() + 32);
            row_blocks rb;
            e.reset_state();
            alloc_row_blocks(e, {p33}, 0, rb);
            prefill_rows(e, {p33}, rb);
            std::vector<float> pre_log((size_t)nvoc);
            e.fetch_logits(0, pre_log.data());
            free_row_blocks(e, rb);

            e.reset_state();
            alloc_row_blocks(e, {p33}, 1, rb);
            prefill_rows(e, {p32}, rb);
            int32_t tok = p33[32], pos = 32, slot = 0;
            e.decode_batch(&tok, &pos, &slot, 1);
            std::vector<float> dec_log((size_t)nvoc);
            e.fetch_logits(0, dec_log.data());
            free_row_blocks(e, rb);

            const series_stats st = compare_series(dec_log.data(), pre_log.data(), nvoc, 1);
            printf("[q4conc] phase=tail_one top1_same=%d/%d flips=%d max_flip_margin=%.4g KLmean=%.4g "
                   "max|d|=%.4g\n",
                   st.top1_same, st.steps, st.flips, st.max_flip_margin, st.kl_mean, st.max_abs);
            CHECK(st.nonfinite == 0);
            CHECK(st.max_flip_margin < 2.0);
            CHECK(st.max_abs < 4.0);
        }

        if (g_fail) {
            fprintf(stderr, "test_q4_concurrent: %d check(s) failed\n", g_fail);
            return 1;
        }
        printf("test_q4_concurrent: all checks OK\n");
        return 0;
    } catch (const std::exception & ex) {
        fprintf(stderr, "error: %s\n", ex.what());
        return 1;
    }
}
