// Speculative decoding must not change what the model says.
//
// Both drafters (MTP / NextN and the DFlash2 block drafter) exist only to make a
// greedy decode cheaper: they propose tokens and the TARGET model verifies them.
// What the target verifies against is its OWN argmax on the rows it kept, so the
// emitted stream is greedy-equivalent in INTENT - but the verify is a batched
// forward and a plain decode is a single-row one, so the two sum in a different
// order and can differ in the last bits.  Where the target's own top1-top2 gap
// is small, the argmax can legitimately flip.
//
// So the criterion is not "the streams are identical" but "every difference is a
// difference the model was already indifferent to", and that is MEASURED, not
// assumed: the engine records the target's top1-top2 margin at every emitted
// token (engine::spec_margins), and a difference at a step whose margin is
// below the near-tie threshold is benign while a difference at a confident step
// is a regression.  See tests/engine/spec_oracle.h for the gates and
// src/engine/spec/spec_quality.h for the margin itself.
//
// What this checks, per drafter:
//   1. GATING   - with the drafter disabled the speculative entry point must
//                 degrade to the plain decode.
//   2. QUALITY  - every difference from the plain greedy stream must be at a
//                 near-tie, the branch must stay as decisive as the baseline,
//                 the output must not be degenerate, and the answer must keep
//                 its content.
//   3. DETERMINISM - two runs of the same config must agree, because a verify
//                 that depends on host scheduling is not reproducible.  This is
//                 a self-consistency property, not a cross-path equality, and
//                 it stays a hard gate.
//   4. SANITY   - the stream is non-empty and the drafter is actually engaged
//                 (a silently-disabled drafter would pass 1-3 trivially).
//
// usage: test_spec <target.gguf> <draft.gguf> [n_tokens]
//   TEST_SPEC_K      comma-separated draft lengths (default 1,2,4)
//   TEST_SPEC_PROMPT "text"   (default a fixed prompt)
//   TEST_SPEC_LONG=1         also test a 545-token MTP prompt and cache reuse
#include <stdlib.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include "common/env.h"
#include "engine.h"
#include "sampler.h"  // gen_params
#include "spec_oracle.h"

using namespace si;

static int failures = 0;

static void check(bool cond, const char * what) {
    printf("  %-58s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) {
        failures++;
    }
}

static std::string join(const std::vector<int> & v) {
    std::string s;
    for (size_t i = 0; i < v.size(); i++) {
        if (i) {
            s += " ";
        }
        s += std::to_string(v[i]);
    }
    return s;
}

static void diff_at(const char * label, const std::vector<int> & a, const std::vector<int> & b) {
    size_t i = 0;
    while (i < a.size() && i < b.size() && a[i] == b[i]) {
        i++;
    }
    printf("    %s: len %zu vs %zu, first difference at token %zu of %zu\n", label, a.size(), b.size(), i,
           std::max(a.size(), b.size()));
    if (i < a.size() && i < b.size()) {
        printf("      spec=%d plain=%d\n", a[i], b[i]);
    }
}

// The plain greedy baseline of one comparison, with the target's own margin at
// every emitted token.  The margins come out of the engine's per-call margin
// record, so they are the same numbers the speculative run's own margin record
// holds - measured on the reference path, not inferred.
struct baseline {
    std::vector<int> toks;
    std::vector<float> margins;
    std::string text;
};

// Judge one speculative run against the baseline with the margin oracle and
// report every number the verdict rests on.
static void judge(const char * label, const baseline & b, const std::vector<int> & spec,
                  const std::vector<float> & spec_margins, const std::string & spec_text,
                  const char * ok_msg = "the speculative stream is equivalent to the plain greedy stream") {
    const spec_oracle::verdict v =
        spec_oracle::compare(spec, b.toks, b.margins, spec_margins, spec_text, b.text);
    printf("  %s: %zu tokens, %d differing from the plain stream (first at %d), agreement %.2f\n", label,
           spec.size(), v.n_div, v.first_div, v.agreement);
    printf("    margin: median plain %.3f / spec %.3f; at the first divergence: plain %.3f, spec %.3f; "
           "worst over all divergences: plain %.3f, spec %.3f; undecided steps: plain %.0f%%, spec %.0f%%; "
           "content: %.0f%% of the plain run's words kept, word overlap %.2f\n",
           (double)v.med_plain_margin, (double)v.med_spec_margin, (double)v.first_div_plain_margin,
           (double)v.first_div_spec_margin, (double)v.worst_plain_margin, (double)v.worst_spec_margin,
           100.0 * v.undecided_plain, 100.0 * v.undecided_spec, 100.0 * v.containment, v.dice);
    printf("    plain : \"%s\"\n", b.text.substr(0, 160).c_str());
    printf("    spec  : \"%s\"\n", spec_text.substr(0, 160).c_str());
    if (v.n_div) {
        diff_at(label, spec, b.toks);
    }
    check(v.ok, v.ok ? ok_msg : v.why.c_str());
}

// One engine, one prompt: bypass speculation for the independent greedy oracle,
// then run the requested drafter explicitly.  generate() would route right back
// to that same drafter and compare it against itself.
struct run_ctx {
    engine * e = nullptr;
    std::vector<int> toks;
    int n_tok = 32;
};

static gen_params greedy(int n) {
    gen_params gp;
    gp.max_tokens = n;
    gp.temperature = 0.f;
    gp.top_p = 1.f;
    gp.top_k = 1;
    gp.seed = 1;
    return gp;
}

static std::vector<int> gen(engine & e, const std::vector<int> & toks, int n, std::vector<float> * first = nullptr) {
    gen_params gp = greedy(n);
    std::vector<int> out;
    e.generate_plain(toks, gp, [&](int t) {
        out.push_back(t);
        return true;
    }, first);
    return out;
}

static baseline plain_baseline(engine & e, const std::vector<int> & toks, int n) {
    baseline b;
    b.toks = gen(e, toks, n);
    b.margins = e.spec_margins();
    b.text = e.tk.decode(b.toks);
    return b;
}

// A baseline built from a run that is already in hand (the determinism check
// compares two speculative runs against each other).
static baseline as_baseline(const std::vector<int> & toks, const std::vector<float> & margins,
                            const std::string & text) {
    baseline b;
    b.toks = toks;
    b.margins = margins;
    b.text = text;
    return b;
}

static std::vector<int> gen_mtp(engine & e, const std::vector<int> & toks, int n, std::vector<float> * first = nullptr) {
    gen_params gp = greedy(n);
    std::vector<int> out;
    e.generate_mtp(toks, gp, [&](int t) {
        out.push_back(t);
        return true;
    }, first);
    return out;
}

static int argmax(const std::vector<float> & v) {
    return v.empty() ? -1 : (int)(std::max_element(v.begin(), v.end()) - v.begin());
}

static std::vector<int> gen_dflash(engine & e, const std::vector<int> & toks, int n) {
    gen_params gp = greedy(n);
    std::vector<int> out;
    e.generate_dflash(toks, gp, [&](int t) {
        out.push_back(t);
        return true;
    }, nullptr);
    return out;
}

static void run_mtp(const char * label, engine & e, const std::vector<int> & toks, int n) {
    printf("%s (prompt=%zu tokens, n=%d)\n", label, toks.size(), n);
    const baseline b = plain_baseline(e, toks, n);
    printf("  plain greedy: %zu tokens: %s\n", b.toks.size(), join(b.toks).substr(0, 90).c_str());
    check(!b.toks.empty(), "plain greedy produced tokens");
    const std::vector<int> s1 = gen_mtp(e, toks, n);
    check(!s1.empty(), "generate_mtp produced tokens");
    const std::vector<float> m1 = e.spec_margins();
    judge("mtp", b, s1, m1, e.tk.decode(s1));
    // Determinism: two runs of the same config must agree.  "Agree" means the
    // same near-tie standard, not the same token ids: a draft that differs by
    // a hair (the prefix-cache restore is not bit-identical to a fresh
    // prefill) changes the batched verify's summation order, which can flip a
    // near-tie.  A verify that depends on host scheduling instead shows a
    // confident difference or a wild stream, and that still fails.
    const std::vector<int> s2 = gen_mtp(e, toks, n);
    judge("mtp (second run)", as_baseline(s1, m1, e.tk.decode(s1)), s2, e.spec_margins(), e.tk.decode(s2),
          "MTP is reproducible across two runs of one process (near-tie quality)");
}

static void run_dflash(const char * label, engine & e, const std::vector<int> & toks, int n) {
    printf("%s (prompt=%zu tokens, n=%d)\n", label, toks.size(), n);
    const baseline b = plain_baseline(e, toks, n);
    printf("  plain greedy: %zu tokens: %s\n", b.toks.size(), join(b.toks).substr(0, 90).c_str());
    check(!b.toks.empty(), "plain greedy produced tokens");
    const std::vector<int> d1 = gen_dflash(e, toks, n);
    check(!d1.empty(), "generate_dflash produced tokens");
    const std::vector<float> m1 = e.spec_margins();
    judge("dflash", b, d1, m1, e.tk.decode(d1));
    const std::vector<int> d2 = gen_dflash(e, toks, n);
    judge("dflash (second run)", as_baseline(d1, m1, e.tk.decode(d1)), d2, e.spec_margins(), e.tk.decode(d2),
          "DFlash2 is reproducible across two runs of one process (near-tie quality)");
}


static std::unique_ptr<engine> make_engine(const char * target, const char * draft, const char * lm, int mtp_k,
                                           int draft_k, int draft_dev, int ctx);

// Two engines, one process, one after the other.
//
// Every other configuration in this file gets a fresh process, and that isolation
// is itself a coverage gap: the MTP and DFlash2 drafters share exactly one piece of
// device state (the verify cycle's argmax staging pair, allocated lazily by
// verify_scratch::ensure), and a bug where one drafter ran before the other in the
// same process would be invisible here.  It was - see the verify_scratch commit,
// where "had DFlash run first in a process that then ran MTP, the write would have
// gone through null".
//
// So construct both, in both orders, and require each to reproduce the plain greedy
// stream.  If a second engine still inherits something from the first, this is
// where it shows up rather than as an intermittent wrong answer in production.
static void run_two_engines(const char * target, const char * draft, const char * lm, int n,
                            const std::string & text) {
    // The first engine is destroyed before the second is constructed, and that is
    // deliberate: what this covers is state that outlives an engine (globals and
    // function-local statics in the drafter paths), which survives destruction and
    // is exactly what a per-process re-exec hides.  Keeping both alive at once would
    // test something else and would not fit - two 27B models need ~2x17 GB against
    // 2x16 GB of card, and Level Zero reports that as UR_RESULT_ERROR_DEVICE_LOST
    // rather than as an out-of-memory message.
    //
    // order A: MTP first, then DFlash2
    {
        std::vector<int> toks;
        {
            auto e1 = make_engine(target, nullptr, lm, 4, 0, 0, 1024);
            engine & a = *e1;
            check(a.mtp.mtp_on, "first engine: MTP drafter enabled");
            toks = a.tk.encode(text, true);
            printf("engine 1 (MTP), then destroyed:\n");
            run_mtp("  MTP in the first engine", a, toks, n);
        }
        auto e2 = make_engine(target, draft, lm, 0, 4, 0, 1024);
        engine & b = *e2;
        printf("engine 2 (DFlash2) in the same process, after engine 1 was destroyed:\n");
        run_dflash("  DFlash2 after MTP", b, b.tk.encode(text, true), n);
    }
    // order B: the reverse - both must hold, or the property is order-dependent
    {
        {
            auto e1 = make_engine(target, draft, lm, 0, 4, 0, 1024);
            engine & a = *e1;
            printf("engine 1 (DFlash2), then destroyed:\n");
            run_dflash("  DFlash2 in the first engine", a, a.tk.encode(text, true), n);
        }
        auto e2 = make_engine(target, nullptr, lm, 4, 0, 0, 1024);
        engine & b = *e2;
        check(b.mtp.mtp_on, "second engine: MTP drafter enabled after a DFlash2 engine");
        printf("engine 2 (MTP) in the same process, after engine 1 was destroyed:\n");
        run_mtp("  MTP after DFlash2", b, b.tk.encode(text, true), n);
    }
}

// Build an engine the way main.cpp does, so a failure here is the engine's and
// not a ctor-argument difference.  main.cpp passes kv_cap_mb == -1 for "unset"
// and the layer map / device straight through.
static std::unique_ptr<engine> make_engine(const char * target, const char * draft, const char * lm, int mtp_k,
                                           int draft_k, int draft_dev, int ctx) {
    engine_config ec;
    ec.model_path = target;
    ec.max_seq = ctx;
    ec.n_blocks = 512;
    ec.kv_cap_mb = -1; // auto: size the pool for max_seq
    // env::str is getenv, so an unset TEST_LAYER_MAP hands back nullptr and
    // `std::string(nullptr)` is a strlen on null - a SIGSEGV before any check
    // runs.  `draft` right above already handles the same case; this was the
    // oversight, and it only hid because the 27B always needs the split, so every
    // earlier run had TEST_LAYER_MAP set.
    ec.layer_map = lm ? std::string(lm) : std::string();
    ec.mtp_k = mtp_k;
    ec.draft_path = draft ? std::string(draft) : std::string();
    ec.draft_k = draft_k;
    ec.draft_dev = draft_dev;
    // The margin oracle: the engine records the target's own top1-top2 gap at
    // every emitted token, which is what the near-tie verdict rests on.
    ec.spec_margins = true;
    return std::make_unique<engine>(ec);
}

// Gating: a disabled drafter must fall through to the plain decode rather than
// producing nothing or refusing.  This is a separate engine because the gate is
// decided in the constructor.
static void run_gating(const char * target, const char * draft, const char * lm, int n) {
    printf("gating\n");
    {
        // no draft model, mtp_k > 0: must degrade to plain decode
        auto ep = make_engine(target, nullptr, lm, 4, 0, 0, 512);
        engine & e = *ep;
        const std::string text = si::env::str("TEST_SPEC_PROMPT") ? si::env::str("TEST_SPEC_PROMPT")
                                                                 : "user\nHello\nassistant\n";
        std::vector<int> toks = e.tk.encode(text, true);
        gen_params gp = greedy(n);
        std::vector<int> out;
        e.generate_mtp(toks, gp, [&](int t) {
            out.push_back(t);
            return true;
        }, nullptr);
        check(!out.empty(), "generate_mtp with no draft model still generates (gate falls through)");
    }
}

static void run_gating_k0(const char * target, const char * draft, const char * lm, int n) {
    printf("gating: mtp_k=0 with a draft model loaded\n");
    {
        auto ep = make_engine(target, draft, lm, 0, 4, 0, 512);
        engine & e = *ep;
        const std::string text = si::env::str("TEST_SPEC_PROMPT") ? si::env::str("TEST_SPEC_PROMPT")
                                                                 : "user\nHello\nassistant\n";
        std::vector<int> toks = e.tk.encode(text, true);
        gen_params gp = greedy(n);
        std::vector<int> out;
        e.generate_mtp(toks, gp, [&](int t) {
            out.push_back(t);
            return true;
        }, nullptr);
        check(!out.empty(), "generate_mtp with mtp_k=0 still generates (gate falls through)");
    }
}

// One configuration per PROCESS.  A second engine in the same process inherits
// process-wide state from the first: constructing an MTP-enabled engine and then
// a DFlash one in one process fails with "multi-device: weight tensor not
// uploaded to this device's partition", while each alone works, and while the
// reverse order also works.  The CLI never hits it because it builds one engine,
// so the test re-execs itself per configuration rather than encoding that
// limitation as a test failure.
static int run_parent(const char * self, int argc, char ** argv) {
    static const char * kConfigs[] = {"gate_nodraft", "gate_k0", "mtp", "dflash", "two_engines"};
    int bad = 0;
    for (const char * cfg : kConfigs) {
        printf("\n================ configuration: %s ================\n", cfg);
        fflush(stdout);
        std::string cmd = std::string(self) + " --child " + cfg;
        for (int i = 1; i < argc; i++) {
            cmd += " ";
            cmd += argv[i];
        }
        setenv("TEST_SPEC_ONLY", cfg, 1);
        const int rc = system(cmd.c_str());
        const bool ok = (rc == 0);
        printf("---- configuration %s: %s\n", cfg, ok ? "OK" : "FAIL");
        if (!ok) {
            bad++;
        }
    }
    printf("\nspec (all configurations): %s\n", bad ? "FAIL" : "OK");
    return bad ? 1 : 0;
}

int main(int argc, char ** argv) {
    // --child <cfg> is what the re-exec passes; strip it before the real run.
    const char * child = nullptr;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--child") && i + 1 < argc) {
            child = argv[i + 1];
            for (int j = i; j + 2 < argc + 1; j++) {
                argv[j] = argv[j + 2];
            }
            argc -= 2;
            break;
        }
    }
    if (!child && !si::env::str("TEST_SPEC_ONLY")) {
        return run_parent(argv[0], argc, argv);
    }
    const char * target = argc > 1 ? argv[1] : "/data/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_M.gguf";
    const char * draft = argc > 2 ? argv[2] : "/data/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-DFlash2-Q4_K_M.gguf";
    const int n = argc > 3 ? atoi(argv[3]) : 32;
    const char * lm = si::env::str("TEST_LAYER_MAP");
    const bool have_draft = draft && *draft && access(draft, R_OK) == 0;
    const char * dftxt = si::env::str("TEST_SPEC_PROMPT");

    try {
        printf("speculative decoding: MTP + DFlash2 vs the plain greedy decode\n");
        printf("  target=%s\n  draft =%s (%s)\n  layer_map=%s\n", target, have_draft ? draft : "(none)",
               have_draft ? "present" : "absent", lm ? lm : "(single device)");

        // One engine per configuration, and several per process: select a subset so
        // a failure can be attributed to a configuration rather than to whatever ran
        // before it (two engines in one process share process-wide device state).
        const char * only = child ? child : si::env::str("TEST_SPEC_ONLY");
        auto want = [&](const char * w) { return !only || !strcmp(only, w); };

        if (want("gate_nodraft")) {
            run_gating(target, nullptr, lm, n);
        }
        if (want("gate_k0")) {
            run_gating_k0(target, have_draft ? draft : nullptr, lm, n);
        }

        const std::string text = dftxt ? dftxt : "user\nThe capital of France is Paris. The capital of Germany is\nassistant\n";

        // Two engines in one process: the per-configuration re-exec above means no
        // other case covers cross-drafter state inheritance.  Last, so a failure
        // here cannot be mistaken for one of the single-drafter results.
        if (want("two_engines")) {
            run_two_engines(target, have_draft ? draft : nullptr, lm, n, text);
        }
        const std::string text2 =
            "user\nExplain in detail how attention works in a transformer model, step by step.\nassistant\n";

        // --- MTP: the target's own NextN head, no draft GGUF ---
        if (want("mtp")) {
            auto ep = make_engine(target, nullptr, lm, 4, 0, 0, 1024);
            engine & e = *ep;
            check(e.mtp.mtp_on, "MTP drafter enabled for stream comparison");
            if (!e.mtp.mtp_on) {
                return 1;
            }
            const std::vector<int> toks = e.tk.encode(text, true);
            printf("\n");
            run_mtp("mtp short prompt", e, toks, n);
            printf("\n");
            run_mtp("mtp long prompt", e, e.tk.encode(text2, true), n);
            printf("\n");
            run_mtp("mtp n=1 (commit edge)", e, toks, 1);
            if (si::env::flag("TEST_SPEC_LONG")) {
                // Main-only mode-2 + cache first, on an empty cache: 100 tokens
                // fit one batch and all three boundaries keep states, so warm
                // must hit.  This runs before the 545-token MTP pair populates
                // the deep chain, avoiding pool pressure and state eviction.
                std::vector<int> long_toks = toks;
                long_toks.resize(545, 198);
                const std::vector<int> toks100(long_toks.begin(),
                                               long_toks.begin() + std::min<size_t>(100, long_toks.size()));
                auto manual_one = [&](const std::vector<int> & tt, bool use_cache, std::vector<float> & lg,
                                      int & matched_out) {
                    std::vector<int> blocks;
                    if (use_cache) {
                        matched_out = e.pc_admit(1, tt, blocks);
                        if (matched_out <= 0) {
                            e.zero_slot(1);
                        }
                    } else {
                        matched_out = 0;
                        e.zero_slot(1);
                    }
                    const int need = ((int)tt.size() + kBlockSize - 1) / kBlockSize + 2;
                    for (int i = (int)blocks.size(); i < need; i++) {
                        const int b = e.alloc_block();
                        if (b < 0) {
                            if (use_cache) {
                                e.pc_retire(1, blocks);
                            } else {
                                for (int x : blocks) {
                                    e.free_block(x);
                                }
                            }
                            return false;
                        }
                        blocks.push_back(b);
                    }
                    e.set_table(1, blocks);
                    int pos = matched_out;
                    while (pos < (int)tt.size()) {
                        const int rem = (int)tt.size() - pos;
                        const int fit = e.batched_prefill_fit(rem);
                        const int nb = (fit >= 1 && fit <= rem) ? fit : std::min(kMaxT, rem);
                        e.prefill_text(tt, 1, nb, pos);
                        e.prefill_flush();
                        pos += nb;
                        if (use_cache) {
                            e.pc_commit(1, tt, blocks, pos);
                        }
                    }
                    lg = e.run_head();
                    if (use_cache) {
                        e.pc_retire(1, blocks);
                    } else {
                        for (int x : blocks) {
                            e.free_block(x);
                        }
                    }
                    return true;
                };
                {
                    // Both through admit: cold misses and populates (tracking on,
                    // so checkpoints are captured), warm must then hit.  Bypassing
                    // admit for cold would leave nothing for warm to hit.
                    std::vector<float> mcold, mwarm;
                    int m0 = -1, m1 = -1;
                    const bool ok0 = manual_one(toks100, true, mcold, m0);
                    const bool ok1 = manual_one(toks100, true, mwarm, m1);
                    double md = 0;
                    for (size_t i = 0; ok0 && ok1 && i < mcold.size() && i < mwarm.size(); i++) {
                        md = std::max(md, (double)std::fabs(mcold[i] - mwarm[i]));
                    }
                    printf("  manual100 main-only: ok=%d/%d matched=%d/%d argmax=%d/%d max|diff|=%.6f nodes=%d\n",
                           (int)ok0, (int)ok1, m0, m1, argmax(mcold), argmax(mwarm), md, e.pc_nodes());
                    check(ok0 && ok1 && argmax(mcold) >= 0 && argmax(mcold) == argmax(mwarm),
                          "main-only 100-token mode-2 equals cold");
                    // A single 100-token mode-2 batch has no intermediate split
                    // prefix (prefixes are 0,100).  This test runs on a
                    // multi-partition layer map, which keeps the exact
                    // aligned-only rule, so admit misses rather than restoring a
                    // boundary captured under a different M.  A one-partition
                    // run falls back to the deepest complete block (96) and is
                    // covered by the 35B A3B record in design 06.
                }
                // Cross a whole 512-token prefill batch, then reuse its cached
                // prefix.  One token avoids conflating with long-stream drift.
                std::vector<float> plain_lg, cold_lg, warm_lg;
                gen(e, long_toks, 1, &plain_lg);
                gen_mtp(e, long_toks, 1, &cold_lg);
                {
                    const int pa = argmax(plain_lg), ca = argmax(cold_lg);
                    double md = 0;
                    for (size_t i = 0; i < plain_lg.size() && i < cold_lg.size(); i++) {
                        md = std::max(md, (double)std::fabs(plain_lg[i] - cold_lg[i]));
                    }
                    printf("  long cold: plain=%d cold=%d max|diff|=%.6f nodes=%d hits=%llu\n", pa, ca, md,
                           e.pc_nodes(), (unsigned long long)e.pc_stat_hits);
                }
                check(argmax(plain_lg) >= 0 && argmax(plain_lg) == argmax(cold_lg),
                      "MTP >512-token prefill equals plain first token");
                const uint64_t hits = e.pc_stat_hits;
                gen_mtp(e, long_toks, 1, &warm_lg);
                {
                    const int pa = argmax(plain_lg), wa = argmax(warm_lg);
                    double md = 0;
                    for (size_t i = 0; i < plain_lg.size() && i < warm_lg.size(); i++) {
                        md = std::max(md, (double)std::fabs(plain_lg[i] - warm_lg[i]));
                    }
                    printf("  long warm: plain=%d warm=%d max|diff|=%.6f nodes=%d hits=%llu\n", pa, wa, md,
                           e.pc_nodes(), (unsigned long long)e.pc_stat_hits);
                }
                check(argmax(plain_lg) >= 0 && argmax(plain_lg) == argmax(warm_lg),
                      "MTP cached long prompt equals plain first token");
                check(e.pc_stat_hits > hits, "MTP repeated long prompt reuses a prefix checkpoint");
            }
        }

        // --- DFlash2: a draft GGUF, MTP off ---
        if (have_draft && want("dflash")) {
            auto ep = make_engine(target, draft, lm, 0, 4, 0, 1024);
            engine & e = *ep;
            check(e.dfl.dflash_on_, "DFlash2 drafter enabled for stream comparison");
            if (!e.dfl.dflash_on_) {
                return 1;
            }
            const std::vector<int> toks = e.tk.encode(text, true);
            printf("\n");
            run_dflash("dflash short prompt", e, toks, n);
            printf("\n");
            run_dflash("dflash long prompt", e, e.tk.encode(text2, true), n);
            printf("\n");
            run_dflash("dflash n=1 (commit edge)", e, toks, 1);
        }

        printf("\nspec: %s\n", failures ? "FAIL" : "OK");
        return failures ? 1 : 0;
    } catch (const std::exception & ex) {
        fprintf(stderr, "error: %s\n", ex.what());
        return 1;
    }
}