// The Inkling-2 DSpark drafter, judged by the near-tie oracle.
//
// The capability contract says a claimed capability without its test is not a
// claim, and Inkling-2 claims a speculative path (model_profile::spec.dflash)
// whose drafter is the separate DSpark GGUF.  test_spec covers the generic
// MTP and DFlash2 paths, but the DSpark loop lives inside Inkling-2's own
// model-owned forward, so it needs its own oracle run.
//
// The criterion is the same one the generic path uses (tests/engine/
// spec_oracle.h): a difference from the plain greedy stream is a defect only
// when the target was CONFIDENT at that step.  The engine records the target's
// own top1-top2 margin at every emitted token, so "was the target confident
// there" is measured, not assumed.
//
// usage: test_inkling2_spec <model.gguf> <dspark.gguf> [n_tokens]
//   TEST_INK_PROMPT "text"   the prompt (default: a fox sentence)
//   TEST_LAYER_MAP           the two-card split (default 0-11:gpu.0,12-23:gpu.1)
#include <stdlib.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include "common/env.h"
#include "engine.h"
#include "sampler.h"
#include "spec_oracle.h"

using namespace si;

static int failures = 0;

static void check(bool cond, const char * what) {
    printf("  %-62s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) {
        failures++;
    }
}

static gen_params greedy(int n) {
    gen_params gp;
    gp.max_tokens = n;
    gp.temperature = 0.f;
    gp.top_p = 1.f;
    gp.top_k = 1;
    gp.seed = 1;
    return gp;
}

struct run {
    std::vector<int> toks;
    std::vector<float> margins;
    std::string text;
};

static run generate(engine & e, const std::vector<int> & prompt, int n) {
    run r;
    gen_params gp = greedy(n);
    e.generate(prompt, gp, [&](int t) {
        r.toks.push_back(t);
        return true;
    }, nullptr);
    r.margins = e.spec_margins();
    r.text = e.tk.decode(r.toks);
    return r;
}

static std::unique_ptr<engine> make_engine(const char * model, const char * draft, const char * lm, int ctx) {
    engine_config ec;
    ec.model_path = model;
    ec.max_seq = ctx;
    ec.max_slots = 1;
    ec.layer_map = lm ? std::string(lm) : std::string("0-11:gpu.0,12-23:gpu.1");
    ec.draft_path = draft ? std::string(draft) : std::string();
    // The margin oracle: the engine records the target's own top1-top2 gap at
    // every emitted token, which is what the near-tie verdict rests on.
    ec.spec_margins = true;
    return std::make_unique<engine>(ec);
}

int main(int argc, char ** argv) {
    const char * model = argc > 1 ? argv[1] : "/path/to/Inkling-2-Mini-UD-Q4_K_M.gguf";
    const char * draft = argc > 2 ? argv[2] : "/path/to/dspark-Inkling-2-Mini-Q8_0.gguf";
    const int n = argc > 3 ? atoi(argv[3]) : 96;
    const char * lm = si::env::str("TEST_LAYER_MAP");
    const char * ptext = si::env::str("TEST_INK_PROMPT");
    const std::string text = ptext ? ptext : "The quick brown fox jumps over the lazy dog.";

    try {
        printf("inkling2 DSpark speculation vs the plain greedy decode\n");
        printf("  model=%s\n  draft=%s\n  n=%d\n", model, draft, n);

        // The plain baseline first, in its own engine: the DSpark path needs the
        // GPU forward's tap capture, and the two configurations must not share
        // a process's device state.
        std::vector<int> prompt;
        run plain;
        {
            auto ep = make_engine(model, nullptr, lm, 4096);
            engine & e = *ep;
            check(e.ink2x_.gpu != nullptr, "the GPU forward is running");
            if (!e.ink2x_.gpu) {
                fprintf(stderr, "test_inkling2_spec: the GPU forward did not start "
                                "(need an all-GPU --layer-map)\n");
                return 1;
            }
            prompt = e.tk.encode(text, true);
            check(!prompt.empty(), "the prompt tokenized");
            plain = generate(e, prompt, n);
            check(!plain.toks.empty(), "the plain decode produced tokens");
            check((int)plain.margins.size() == (int)plain.toks.size(),
                  "the plain decode recorded a margin per emitted token");
            printf("  plain: %zu tokens: \"%s\"\n", plain.toks.size(), plain.text.substr(0, 140).c_str());

            // The arch-owned prefix cache is the model's own resume path: the
            // second run of the same prompt must reuse it and produce the same
            // answer.  The cache keeps the visit rings in f16 (the device
            // format), so a resumed run is not bit-identical to a fresh prefill;
            // the same near-tie standard decides whether that matters.
            run again = generate(e, prompt, n);
            const spec_oracle::verdict pv =
                spec_oracle::compare(again.toks, plain.toks, plain.margins, again.margins, again.text, plain.text);
            printf("  prefix cache: %zu tokens reused; %d differing (first at %d); margin at the first "
                   "divergence: %.3f; content: %.0f%% of the plain run's words kept\n",
                   e.last_cached_tokens(), pv.n_div, pv.first_div, (double)pv.first_div_plain_margin,
                   100.0 * pv.containment);
            check(pv.ok, pv.ok ? "a prefix-cache hit reproduces the plain answer (near-tie quality)"
                               : pv.why.c_str());
            check(e.last_cached_tokens() > 0, "the second run reused the arch-owned prefix cache");
        }

        // The speculative run, in a second engine.
        run spec;
        {
            auto ep = make_engine(model, draft, lm, 4096);
            engine & e = *ep;
            check(e.ink2x_.gpu != nullptr, "the GPU forward is running (drafter)");
            spec = generate(e, prompt, n);
            check(!spec.toks.empty(), "the speculative decode produced tokens");
            check((int)spec.margins.size() == (int)spec.toks.size(),
                  "the speculative decode recorded a margin per emitted token");
            printf("  spec : %zu tokens: \"%s\"\n", spec.toks.size(), spec.text.substr(0, 140).c_str());
        }

        const spec_oracle::verdict v = spec_oracle::compare(spec.toks, plain.toks, plain.margins, spec.margins,
                                                            spec.text, plain.text);
        printf("  differing tokens: %d (first at %d), agreement %.2f\n", v.n_div, v.first_div, v.agreement);
        printf("  margin: median plain %.3f / spec %.3f; at the first divergence: plain %.3f, spec %.3f; "
               "undecided steps: plain %.0f%%, spec %.0f%%; content: %.0f%% of the plain run's words kept, "
               "word overlap %.2f\n",
               (double)v.med_plain_margin, (double)v.med_spec_margin, (double)v.first_div_plain_margin,
               (double)v.first_div_spec_margin, 100.0 * v.undecided_plain, 100.0 * v.undecided_spec,
               100.0 * v.containment, v.dice);
        check(v.ok, v.ok ? "the DSpark stream is equivalent to the plain greedy stream (near-tie quality)"
                         : v.why.c_str());

        printf("inkling2 spec: %s\n", failures ? "FAIL" : "OK");
        return failures ? 1 : 0;
    } catch (const std::exception & ex) {
        fprintf(stderr, "error: %s\n", ex.what());
        return 1;
    }
}
