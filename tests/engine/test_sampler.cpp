// Unit tests for logit_bias, logprob reporting and the device argmax contract
// in the sampler.  PF_GREEDY_DEV_ARGMAX now defaults on; both that dispatch and
// the explicit "0" opt-out are exercised below.  Host-only by default; the real
// kernel comparison runs with PF_GREEDY_DEV_ARGMAX_TEST=1 on a machine with a GPU.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "env.h"
#include "guided.h"
#include "kernels.h"
#include "model_profile.h"
#include "sampler.h"

// The exact gate the scheduler uses, defined in src/server/scheduler.cpp.
namespace si {
bool greedy_dev_argmax_enabled(int knob, bool engine_ok, bool dump_dec_logits);
}

using namespace si;

static int g_fail = 0;

static void check(bool ok, const char * name) {
    if (ok) {
        printf("  [%s] OK\n", name);
        return;
    }
    g_fail++;
    printf("  [%s] FAILED\n", name);
}

// The exact greedy scan sample_token uses at temperature<=0 / top_k==1.
static void host_greedy(const std::vector<float> & lg, int & id, float & val) {
    int best = 0;
    for (int i = 1; i < (int)lg.size(); i++) {
        if (lg[i] > lg[best]) {
            best = i;
        }
    }
    id = best;
    val = lg[best];
}

// Optional real-kernel comparison.  Calls the shipped mtp_argmax_launch (no new
// kernel) and checks its id/value against host_greedy for four row shapes.
static void device_argmax_compare() {
    sycl::queue q{sycl::gpu_selector_v};
    struct tc {
        const char * name;
        std::vector<float> lg;
    };
    std::vector<tc> cases;
    {
        std::mt19937_64 rng(12345);
        std::uniform_real_distribution<float> d(-8.f, 8.f);
        std::vector<float> lg(4097);
        for (float & v : lg) {
            v = d(rng);
        }
        cases.push_back({"fixed seed", std::move(lg)});
    }
    cases.push_back({"tie", {1.f, 7.f, 7.f, 2.f, 7.f}});
    cases.push_back(
            {"non-finite", {std::numeric_limits<float>::quiet_NaN(), 1.f, 5.f, 3.f}});
    {
        std::mt19937_64 rng(777);
        std::uniform_real_distribution<float> d(-4.f, 4.f);
        std::vector<float> lg(248311); // 248320 - 9: an odd tail vocab size
        for (float & v : lg) {
            v = d(rng);
        }
        lg[lg.size() - 3] = 99.f; // the maximum sits in a partial work-group
        cases.push_back({"tail vocab", std::move(lg)});
    }

    for (const tc & c : cases) {
        const int n = (int)c.lg.size();
        int host_id = -1;
        float host_val = 0.f;
        host_greedy(c.lg, host_id, host_val);
        float * d_lg = sycl::malloc_device<float>((size_t)n, q);
        int32_t * d_id = sycl::malloc_device<int32_t>(1, q);
        float * d_val = sycl::malloc_device<float>(1, q);
        q.memcpy(d_lg, c.lg.data(), (size_t)n * sizeof(float));
        mtp_argmax_launch(q, d_lg, n, d_id, d_val, 1);
        int32_t dev_id = -1;
        float dev_val = 0.f;
        q.memcpy(&dev_id, d_id, sizeof(int32_t));
        q.memcpy(&dev_val, d_val, sizeof(float));
        q.wait();
        bool ok = false;
        if (std::isnan(c.lg[0])) {
            // sample_token seeds from logits[0] (NaN -> token 0), while the
            // device reduction starts at -inf and walks past it.  The guard
            // must reject this row so the caller falls back to the host scan.
            ok = accept_device_greedy((int)dev_id, n, c.lg[0]) == -1 && host_id == 0;
            printf("  [dev %s] raw dev=%d host=%d -> guard=fallback\n", c.name, (int)dev_id, host_id);
        } else {
            const int accepted = accept_device_greedy((int)dev_id, n, c.lg[0]);
            const float diff = std::fabs(dev_val - host_val);
            ok = accepted == host_id && dev_val == host_val && (int)c.lg.size() == n;
            printf("  [dev %s] id=%d/%d val=%.9g/%.9g max|diff|=%.3g max|expected|=%.3g size=%zu\n", c.name,
                   accepted, host_id, (double)dev_val, (double)host_val, (double)diff,
                   (double)std::fabs(host_val), c.lg.size());
        }
        check(ok, c.name);
        sycl::free(d_lg, q);
        sycl::free(d_id, q);
        sycl::free(d_val, q);
    }
}

// The model profile's sampling preset fills only the fields a request did not
// name, and the thinking / instruct presets switch on the mode.
static void profile_sampling() {
    printf("profile sampling\n");
    model_profile prof{};
    prof.sampling.declared = true;
    prof.sampling.thinking = {.temperature = 1.0f, .top_p = 0.95f, .top_k = 20, .min_p = 0.0f,
                              .presence_penalty = 1.5f, .frequency_penalty = 0.0f, .repeat_penalty = 1.0f};
    prof.sampling.instruct = {.temperature = 0.7f, .top_p = 0.8f, .top_k = 20, .min_p = 0.0f,
                              .presence_penalty = 1.5f, .frequency_penalty = 0.0f, .repeat_penalty = 1.0f};

    gen_params gt;
    apply_profile_sampling(gt, prof, /*thinking=*/true);
    check(gt.temperature == 1.0f && gt.top_p == 0.95f && gt.top_k == 20, "thinking preset fills unset fields");
    check(gt.presence_penalty == 1.5f, "thinking presence penalty");

    gen_params gi;
    apply_profile_sampling(gi, prof, /*thinking=*/false);
    check(gi.temperature == 0.7f && gi.top_p == 0.8f && gi.top_k == 20, "instruct preset fills unset fields");

    gen_params gx;
    gx.temperature = 0.2f;
    gx.sampling_set = kSampTemperature;
    apply_profile_sampling(gx, prof, /*thinking=*/true);
    check(gx.temperature == 0.2f, "an explicit field wins over the preset");
    check(gx.top_p == 0.95f && gx.top_k == 20, "the other fields still come from the preset");

    model_profile none{};
    gen_params gn;
    apply_profile_sampling(gn, none, /*thinking=*/true);
    check(gn.temperature == 1.0f && gn.top_p == 0.95f && gn.top_k == 40, "an undeclared profile is a no-op");
}

int main() {
    profile_sampling();
    {
        std::vector<float> lg = {5.f, 1.f, 1.f, 1.f};
        gen_params gp;
        gp.temperature = 0.f;
        gp.logit_bias[2] = 100.f;
        sampler_state ss;
        ss.seed(1);
        check(sample_token(lg.data(), 4, gp, {}, ss) == 2, "logit_bias forces token");
    }
    {
        std::vector<float> lg = {5.f, 1.f, 1.f, 1.f};
        gen_params gp;
        gp.temperature = 0.f;
        gp.logit_bias[0] = -100.f;
        sampler_state ss;
        ss.seed(1);
        check(sample_token(lg.data(), 4, gp, {}, ss) == 1, "logit_bias bans token");
    }
    {
        std::vector<float> lg = {0.f, 0.f, 0.f, 0.f};
        gen_params gp;
        gp.temperature = 1.f;
        gp.logprobs = true;
        gp.top_logprobs = 2;
        sampler_state ss;
        ss.seed(2);
        sample_logprobs lp;
        sample_token(lg.data(), 4, gp, {}, ss, &lp);
        const double want = -std::log(4.0);
        check(std::fabs(lp.logprob - want) < 1e-5, "chosen logprob uniform");
        check(lp.top.size() == 2, "top size honored");
        check(!lp.top.empty() && std::fabs(lp.top[0].second - want) < 1e-5, "top logprob uniform");
    }
    {
        std::vector<float> lg = {0.5f, -1.f, 2.f, 0.f, 0.3f};
        gen_params gp;
        gp.temperature = 1.f;
        gp.logprobs = true;
        gp.top_logprobs = 5;
        sampler_state ss;
        ss.seed(3);
        sample_logprobs lp;
        sample_token(lg.data(), 5, gp, {}, ss, &lp);
        double sum = 0.0;
        for (const auto & p : lp.top) {
            sum += std::exp((double)p.second);
        }
        check(std::fabs(sum - 1.0) < 1e-4, "top logprobs normalized");
    }
    {
        std::vector<float> lg = {0.f, 0.f};
        gen_params gp;
        gp.temperature = 0.f;
        gp.need_score = true;
        sampler_state ss;
        ss.seed(4);
        sample_logprobs lp;
        sample_token(lg.data(), 2, gp, {}, ss, &lp);
        check(std::fabs(lp.logprob - (-std::log(2.0))) < 1e-5, "need_score computes chosen logprob");
        check(lp.top.empty(), "need_score skips top alternatives");
    }

    {
        // A temperature-0 tie goes to the lowest index (strict `>`), which is
        // also the device argmax's rule on the qwen4exp path.
        std::vector<float> lg = {2.f, 2.f, 1.f};
        gen_params gp;
        gp.temperature = 0.f;
        sampler_state ss;
        ss.seed(5);
        check(sample_token(lg.data(), 3, gp, {}, ss) == 0, "greedy tie -> lowest index");
    }
    {
        std::vector<float> lg = {1.f, 5.f, 2.f};
        gen_params gp;
        gp.temperature = 1.f;
        gp.top_k = 1; // top_k == 1 is the greedy branch even above temperature 0
        sampler_state ss;
        ss.seed(6);
        check(sample_token(lg.data(), 3, gp, {}, ss) == 1, "top_k=1 is greedy argmax");
    }
    {
        // min_p is relative to the *maximum* probability, not to 1: p =
        // {0.667, 0.333}, threshold 0.9*0.667 = 0.6, so the second is dropped.
        std::vector<float> lg = {0.f, std::log(0.5f)};
        gen_params gp;
        gp.temperature = 1.f;
        gp.top_k = 0;
        gp.top_p = 1.f;
        gp.min_p = 0.9f;
        sampler_state ss;
        ss.seed(7);
        bool all_first = true;
        for (int i = 0; i < 64; i++) {
            all_first = all_first && sample_token(lg.data(), 2, gp, {}, ss) == 0;
            ss.seed(7u + (uint64_t)i);
        }
        check(all_first, "min_p drops the low-probability tail");
    }
    {
        // p = {0.6, 0.3, 0.1}: the cumulative mass is already past 0.5 after
        // the first token, so nucleus sampling keeps exactly it.
        std::vector<float> lg = {std::log(0.6f), std::log(0.3f), std::log(0.1f)};
        gen_params gp;
        gp.temperature = 1.f;
        gp.top_k = 0;
        gp.top_p = 0.5f;
        sampler_state ss;
        ss.seed(8);
        bool all_first = true;
        for (int i = 0; i < 64; i++) {
            all_first = all_first && sample_token(lg.data(), 3, gp, {}, ss) == 0;
            ss.seed(8u + (uint64_t)i);
        }
        check(all_first, "top_p keeps the nucleus");
    }
    {
        // repeat_penalty > 1 divides a positive logit, so a recently seen token
        // loses the argmax.
        std::vector<float> lg = {4.f, 4.f};
        gen_params gp;
        gp.temperature = 0.f;
        gp.repeat_penalty = 4.f;
        sampler_state ss;
        ss.seed(9);
        check(sample_token(lg.data(), 2, gp, {1}, ss) == 0, "repeat_penalty demotes a recent token");
    }
    {
        // A positive presence penalty must demote, not promote (OpenAI).
        std::vector<float> lg = {0.f, 0.f};
        gen_params gp;
        gp.temperature = 0.f;
        gp.presence_penalty = 5.f;
        sampler_state ss;
        ss.seed(10);
        check(sample_token(lg.data(), 2, gp, {1}, ss) == 0, "presence_penalty demotes a seen token");
    }
    {
        // The frequency term multiplies the occurrence count.
        std::vector<float> lg = {0.f, 0.f};
        gen_params gp;
        gp.temperature = 0.f;
        gp.frequency_penalty = 1.f;
        sampler_state ss;
        ss.seed(11);
        check(sample_token(lg.data(), 2, gp, {1, 1}, ss) == 0, "frequency_penalty counts repeats");
    }
    {
        // Same seed, same distribution -> same token (the scheduler relies on
        // this for a deterministic replay with a pinned seed).
        std::vector<float> lg = {1.f, 1.f, 1.f, 1.f};
        gen_params gp;
        gp.temperature = 1.f;
        gp.top_k = 0;
        gp.top_p = 1.f;
        sampler_state a, b;
        a.seed(1234);
        b.seed(1234);
        bool same = true;
        for (int i = 0; i < 32; i++) {
            same = same && sample_token(lg.data(), 4, gp, {}, a) == sample_token(lg.data(), 4, gp, {}, b);
        }
        check(same, "same seed -> same stream");
    }

    {
        gen_params gp;
        gp.temperature = 0.f;
        check(gp.speculative_greedy(), "plain greedy eligible for speculation");
        gp.logit_bias[1] = 10.f;
        check(!gp.speculative_greedy(), "greedy logit_bias bypasses speculation");
        gp.logit_bias.clear();
        gp.repeat_penalty = 1.1f;
        check(!gp.speculative_greedy(), "greedy repeat penalty bypasses speculation");
        gp.repeat_penalty = 1.f;
        gp.presence_penalty = 0.1f;
        check(!gp.speculative_greedy(), "greedy presence penalty bypasses speculation");
        gp.presence_penalty = 0.f;
        gp.frequency_penalty = 0.1f;
        check(!gp.speculative_greedy(), "greedy frequency penalty bypasses speculation");
        gp.frequency_penalty = 0.f;
        gp.temperature = 1.f;
        gp.top_k = 1;
        check(gp.speculative_greedy(), "top_k=1 remains greedy eligible");
        gp.top_k = 40;
        check(!gp.speculative_greedy(), "sampled decode bypasses speculation");
    }

    {
        gen_params gp;
        gp.temperature = 0.f;
        check(gp.device_argmax_ok(), "pure greedy eligible for device argmax");
        gp.logprobs = true;
        check(!gp.device_argmax_ok(), "logprobs bypasses device argmax");
        gp.logprobs = false;
        gp.need_score = true;
        check(!gp.device_argmax_ok(), "need_score bypasses device argmax");
        gp.need_score = false;
        gp.logit_bias[1] = 1.f;
        check(!gp.device_argmax_ok(), "logit_bias bypasses device argmax");
        gp.logit_bias.clear();
        gp.repeat_penalty = 1.1f;
        check(!gp.device_argmax_ok(), "penalty bypasses device argmax");
        gp.repeat_penalty = 1.f;
        gp.temperature = 1.f;
        gp.top_k = 40;
        check(!gp.device_argmax_ok(), "sampled decode bypasses device argmax");
    }
    {
        // The host greedy seed is logits[0]: a NaN there keeps token 0, which
        // a device reduction from -inf cannot reproduce.  accept_device_greedy
        // must reject that row so the caller takes the host fallback.
        std::vector<float> lg = {std::numeric_limits<float>::quiet_NaN(), 1.f, 5.f, 3.f};
        int host_id = -1;
        float host_val = 0.f;
        host_greedy(lg, host_id, host_val);
        check(host_id == 0 && std::isnan(host_val), "host greedy NaN seed keeps token 0");
        check(accept_device_greedy(2, 4, lg[0]) == -1, "NaN first logit falls back to host");
        check(accept_device_greedy(2, 4, 1.f) == 2, "finite row accepts device id");
        check(accept_device_greedy(4, 4, 1.f) == -1, "out-of-range device id falls back");
        check(accept_device_greedy(0, 1, std::numeric_limits<float>::infinity()) == 0,
              "+inf first logit keeps lowest id");
    }
    {
        // Fixed-seed row and an odd (tail) vocab size: the accepted token and
        // its value must equal the host scan exactly.
        std::mt19937_64 rng(12345);
        std::uniform_real_distribution<float> d(-8.f, 8.f);
        std::vector<float> lg(4097);
        for (float & v : lg) {
            v = d(rng);
        }
        int host_id = -1;
        float host_val = 0.f;
        host_greedy(lg, host_id, host_val);
        const int accepted = accept_device_greedy(host_id, (int)lg.size(), lg[0]);
        const float diff = std::fabs(lg[accepted] - host_val);
        printf("  [host tail] id=%d/%d val=%.9g/%.9g max|diff|=%.3g max|expected|=%.3g size=%zu\n", accepted,
               host_id, (double)lg[accepted], (double)host_val, (double)diff, (double)std::fabs(host_val),
               lg.size());
        check(accepted == host_id && diff == 0.f && lg.size() == 4097, "fixed-seed tail row matches host scan");
    }

    {
        // The scheduler reads PF_GREEDY_DEV_ARGMAX once at startup through
        // si::greedy_dev_argmax_enabled.  Drive that exact gate in both the new
        // default-on mode (unset) and the explicit "0" opt-out, re-running the
        // same host contract in each.  Every request that fails device_argmax_ok
        // must keep the host D2H path regardless of the knob.
        const char * prev = std::getenv("PF_GREEDY_DEV_ARGMAX");
        const std::string saved = prev ? prev : "";
        const bool had_prev = prev != nullptr;

        auto set_knob = [](const char * v) {
            if (v) {
                setenv("PF_GREEDY_DEV_ARGMAX", v, 1);
            } else {
                unsetenv("PF_GREEDY_DEV_ARGMAX");
            }
            return si::env::i32("PF_GREEDY_DEV_ARGMAX", 1);
        };

        auto host_contract = []() {
            std::vector<float> lg = {2.f, 7.f, 7.f, 1.f};
            int host_id = -1;
            float host_val = 0.f;
            host_greedy(lg, host_id, host_val);
            gen_params gp;
            gp.temperature = 0.f;
            sampler_state ss;
            ss.seed(31);
            check(sample_token(lg.data(), (int)lg.size(), gp, {}, ss) == host_id,
                  "host greedy tie -> lowest index");
            check(accept_device_greedy(host_id, (int)lg.size(), lg[0]) == host_id,
                  "accepted device id matches host greedy");

            auto ineligible = [](gen_params & p, const char * name) { check(!p.device_argmax_ok(), name); };
            gp.logprobs = true;
            ineligible(gp, "logprobs stays on host path");
            gp.logprobs = false;
            gp.need_score = true;
            ineligible(gp, "need_score stays on host path");
            gp.need_score = false;
            gp.logit_bias[1] = 1.f;
            ineligible(gp, "bias stays on host path");
            gp.logit_bias.clear();
            gp.repeat_penalty = 1.1f;
            ineligible(gp, "penalty stays on host path");
            gp.repeat_penalty = 1.f;
            std::vector<std::string> pieces(257);
            for (int i = 0; i < 256; i++) {
                pieces[(size_t)i].assign(1, (char)i);
            }
            pieces[256].clear();
            gp.guided = make_guided_constraint("{\"type\":\"object\"}", pieces, {256});
            ineligible(gp, "guided stays on host path");
            gp.guided.reset();
            gp.temperature = 1.f;
            gp.top_k = 40;
            ineligible(gp, "sampled decode stays on host path");

            std::vector<float> nan_lg = {std::numeric_limits<float>::quiet_NaN(), 1.f, 5.f, 3.f};
            check(accept_device_greedy(2, (int)nan_lg.size(), nan_lg[0]) == -1,
                  "NaN first logit stays on host path");
        };

        // Default-on dispatch: unset -> raw default 1 -> gate enabled.
        const int dflt = set_knob(nullptr);
        check(dflt == 1 && si::greedy_dev_argmax_enabled(dflt, true, false), "default-on dispatch");
        host_contract();

        // Explicit opt-out: "0" -> gate disabled, so every fetch/sample site
        // keeps the old host D2H path.
        const int off = set_knob("0");
        check(off == 0 && !si::greedy_dev_argmax_enabled(off, true, false), "PF_GREEDY_DEV_ARGMAX=0 opt-out");
        host_contract();

        // Safe fallbacks: negative, junk (atoi -> 0), CPU engine, logit dump.
        check(!si::greedy_dev_argmax_enabled(set_knob("-1"), true, false), "negative value disables dispatch");
        check(!si::greedy_dev_argmax_enabled(set_knob("junk"), true, false), "invalid value disables dispatch");
        check(!si::greedy_dev_argmax_enabled(set_knob("1"), false, false), "CPU engine disables dispatch");
        check(!si::greedy_dev_argmax_enabled(set_knob("1"), true, true), "PF_DUMP_DEC_LOGITS disables dispatch");

        if (had_prev) {
            setenv("PF_GREEDY_DEV_ARGMAX", saved.c_str(), 1);
        } else {
            unsetenv("PF_GREEDY_DEV_ARGMAX");
        }
    }

    if (si::env::flag("PF_GREEDY_DEV_ARGMAX_TEST")) {
        try {
            device_argmax_compare();
        } catch (const sycl::exception & ex) {
            printf("  [dev argmax] skipped: no GPU (%s)\n", ex.what());
        }
    } else {
        printf("  [dev argmax] skipped (set PF_GREEDY_DEV_ARGMAX_TEST=1 with a GPU)\n");
    }

    printf(g_fail ? "sampler test FAILED (%d)\n" : "sampler test OK\n", g_fail);
    return g_fail ? 1 : 0;
}
