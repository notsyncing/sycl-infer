// DeepSeek-V4.1-Flash DSpark speculation vs the plain greedy decode.
//
// The near-tie oracle is the same one the generic and Inkling-2 DSpark paths
// use (tests/engine/spec_oracle.h): the target records its own top1-top2
// margin at every emitted token, so a divergence is a defect only where the
// target was confident.  The test also pins the prefix-cache path with the
// sidecar loaded: a warm hit must restore the drafter's main-KV rings and
// produce the same near-greedy stream with `cached_tokens > 0`.
//
// usage: test_ds41_spec <trunk-shard1.gguf> <dspark-sidecar.gguf> [n_tokens]
//   TEST_DS41_PROMPT   prompt text (default: fox sentence)
//   TEST_LAYER_MAP     default 0-19:gpu.0,20-39:gpu.1
//   TEST_MOE_VRAM_MB   trunk bank budget (default 16000; CPU draft experts leave the bank intact)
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
    printf("  %-68s %s\n", what, cond ? "OK" : "FAIL");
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
    size_t cached = 0;
};

static run generate(engine & e, const std::vector<int> & prompt, int n) {
    run r;
    gen_params gp = greedy(n);
    e.reset_single();
    e.generate(prompt, gp, [&](int t) {
        r.toks.push_back(t);
        return true;
    }, nullptr);
    r.margins = e.spec_margins();
    r.cached = e.last_cached_tokens();
    r.text = e.tk.decode(r.toks);
    return r;
}

static std::unique_ptr<engine> make_engine(const char * model, const char * draft, const char * lm, int ctx,
                                           size_t vram_mb) {
    engine_config ec;
    ec.model_path = model;
    ec.device = 0;
    ec.max_seq = ctx;
    ec.max_slots = 1;
    ec.moe_vram_mb = vram_mb;
    ec.layer_map = lm ? std::string(lm) : std::string("0-19:gpu.0,20-39:gpu.1");
    ec.draft_path = draft ? std::string(draft) : std::string();
    ec.spec_margins = true;
    return std::make_unique<engine>(ec);
}

int main(int argc, char ** argv) {
    const char * model = argc > 1 ? argv[1] : "/path/to/DeepSeek-V4.1-Flash-1214-00001-of-00007.gguf";
    const char * draft = argc > 2 ? argv[2] : "/path/to/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf";
    const int n = argc > 3 ? atoi(argv[3]) : 32;
    const char * lm = si::env::str("TEST_LAYER_MAP");
    const char * ptext = si::env::str("TEST_DS41_PROMPT");
    const size_t vram_mb = (size_t)std::max(0, si::env::i32("TEST_MOE_VRAM_MB", 16000));
    const std::string text = ptext ? ptext : "The quick brown fox jumps over the lazy";

    try {
        printf("deepseek41 DSpark speculation vs the plain greedy decode\n");
        printf("  model=%s\n  draft=%s\n  n=%d vram_mb=%zu\n", model, draft, n, vram_mb);

        std::vector<int> prompt;
        run plain;
        {
            auto ep = make_engine(model, nullptr, lm, 512, vram_mb);
            engine & e = *ep;
            check(e.ds41_gpu(), "the ds41 GPU forward is running");
            if (!e.ds41_gpu()) {
                fprintf(stderr, "test_ds41_spec: need an all-GPU --layer-map\n");
                return 1;
            }
            prompt = e.tk.encode(text, true);
            check(!prompt.empty(), "the prompt tokenized");
            plain = generate(e, prompt, n);
            check(!plain.toks.empty(), "the plain decode produced tokens");
            check((int)plain.margins.size() == (int)plain.toks.size(),
                  "the plain decode recorded a margin per emitted token");
            printf("  plain: %zu tokens: \"%s\"\n", plain.toks.size(), plain.text.substr(0, 160).c_str());
            run again = generate(e, prompt, n);
            const spec_oracle::verdict pv =
                spec_oracle::compare(again.toks, plain.toks, plain.margins, again.margins, again.text, plain.text);
            printf("  plain prefix cache: cached=%zu, diff=%d, first=%d margin=%.3f, keep=%.0f%%\n",
                   again.cached, pv.n_div, pv.first_div, (double)pv.first_div_plain_margin, 100.0 * pv.containment);
            check(again.cached > 0, "the plain second run reused the prefix cache");
            check(pv.ok, pv.ok ? "prefix-cache plain resume keeps the near-tie answer" : pv.why.c_str());
        }

        run spec, spec_hit;
        {
            auto ep = make_engine(model, draft, lm, 512, vram_mb);
            engine & e = *ep;
            check(e.ds41_gpu(), "the ds41 GPU forward is running (drafter)");
            spec = generate(e, prompt, n);
            check(!spec.toks.empty(), "the speculative decode produced tokens");
            check((int)spec.margins.size() == (int)spec.toks.size(),
                  "the speculative decode recorded a margin per emitted token");
            printf("  spec : %zu tokens: \"%s\"\n", spec.toks.size(), spec.text.substr(0, 160).c_str());
            // Warm prefix hit on the same engine: target caches + draft rings.
            spec_hit = generate(e, prompt, n);
            check(!spec_hit.toks.empty(), "the warm spec decode produced tokens");
            check((int)spec_hit.margins.size() == (int)spec_hit.toks.size(),
                  "the warm spec decode recorded a margin per emitted token");
            printf("  spec warm: %zu tokens (cached=%zu): \"%s\"\n", spec_hit.toks.size(), spec_hit.cached,
                   spec_hit.text.substr(0, 160).c_str());
        }

        const spec_oracle::verdict v = spec_oracle::compare(spec.toks, plain.toks, plain.margins, spec.margins,
                                                            spec.text, plain.text);
        printf("  spec vs plain: diff=%d first=%d agree=%.2f; margin med plain=%.3f spec=%.3f; "
               "first-div plain=%.3f spec=%.3f; undecided=%.0f%%/%.0f%%; keep=%.0f%% dice=%.2f\n",
               v.n_div, v.first_div, v.agreement, (double)v.med_plain_margin, (double)v.med_spec_margin,
               (double)v.first_div_plain_margin, (double)v.first_div_spec_margin, 100.0 * v.undecided_plain,
               100.0 * v.undecided_spec, 100.0 * v.containment, v.dice);
        check(v.ok, v.ok ? "the DSpark stream is equivalent to the plain greedy stream (near-tie quality)"
                         : v.why.c_str());

        const spec_oracle::verdict h = spec_oracle::compare(spec_hit.toks, spec.toks, spec.margins,
                                                            spec_hit.margins, spec_hit.text, spec.text);
        printf("  spec prefix-cache hit: cached=%zu diff=%d first=%d margin=%.3f keep=%.0f%%\n",
               spec_hit.cached, h.n_div, h.first_div, (double)h.first_div_spec_margin, 100.0 * h.containment);
        check(spec_hit.cached > 0, "the warm spec run reused the prefix cache");
        check(h.ok, h.ok ? "a prefix-cache hit with the sidecar restores the spec answer (near-tie quality)"
                         : h.why.c_str());

        printf("ds41 spec: %s\n", failures ? "FAIL" : "OK");
        return failures ? 1 : 0;
    } catch (const std::exception & ex) {
        fprintf(stderr, "error: %s\n", ex.what());
        return 1;
    }
}
