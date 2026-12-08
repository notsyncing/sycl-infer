#include "log.h"

#include "sampler.h"

#include "common/env.h"
#include "guided.h"
#include "model_profile.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>

namespace si {

namespace {

// Log-softmax of the (penalty/bias adjusted, temperature scaled) logits.  Only
// called when the caller asked for logprobs, so the extra full-vocab pass and
// the partial sort never touch the default sampling path.
void fill_logprobs(const float * lg, int n_vocab, float inv_t, int chosen, int topn, sample_logprobs * out) {
    float mx = -INFINITY;
    for (int i = 0; i < n_vocab; i++) {
        const float v = lg[i] * inv_t;
        if (v > mx) {
            mx = v;
        }
    }
    double sum = 0.0;
    for (int i = 0; i < n_vocab; i++) {
        sum += std::exp((double)lg[i] * inv_t - (double)mx);
    }
    const double log_z = std::log(sum) + (double)mx;
    out->logprob = (float)((double)lg[chosen] * inv_t - log_z);
    out->top.clear();
    if (topn <= 0) {
        return;
    }
    const int k = std::min(topn, n_vocab);
    static thread_local std::vector<std::pair<float, int>> tv;
    tv.clear();
    tv.reserve(n_vocab);
    for (int i = 0; i < n_vocab; i++) {
        tv.emplace_back(lg[i] * inv_t, i);
    }
    std::partial_sort(tv.begin(), tv.begin() + k, tv.end(),
                      [](const std::pair<float, int> & a, const std::pair<float, int> & b) {
                          return a.first > b.first;
                      });
    out->top.reserve(k);
    for (int i = 0; i < k; i++) {
        out->top.push_back({tv[i].second, (float)((double)tv[i].first - log_z)});
    }
}

} // namespace

void apply_profile_sampling(gen_params & gp, const model_profile & prof, bool thinking) {
    if (!prof.sampling.declared) {
        return;
    }
    const model_profile::sampling_t::preset_t & p = thinking ? prof.sampling.thinking : prof.sampling.instruct;
    if (!(gp.sampling_set & kSampTemperature)) {
        gp.temperature = p.temperature;
    }
    if (!(gp.sampling_set & kSampTopP)) {
        gp.top_p = p.top_p;
    }
    if (!(gp.sampling_set & kSampTopK)) {
        gp.top_k = p.top_k;
    }
    if (!(gp.sampling_set & kSampMinP)) {
        gp.min_p = p.min_p;
    }
    if (!(gp.sampling_set & kSampRepeatPenalty)) {
        gp.repeat_penalty = p.repeat_penalty;
    }
    if (!(gp.sampling_set & kSampPresencePenalty)) {
        gp.presence_penalty = p.presence_penalty;
    }
    if (!(gp.sampling_set & kSampFrequencyPenalty)) {
        gp.frequency_penalty = p.frequency_penalty;
    }
    static const bool report = si::env::flag("PF_MODEL_INFO");
    if (report) {
        si::logf("[sampling] %s %s: T %.2f top_p %.2f top_k %d min_p %.2f presence %.2f frequency %.2f "
                 "repeat %.2f\n",
                 prof.key, thinking ? "thinking" : "instruct", gp.temperature, gp.top_p, gp.top_k, gp.min_p,
                 gp.presence_penalty, gp.frequency_penalty, gp.repeat_penalty);
    }
}

int sample_token(const float * logits, int n_vocab, const gen_params & gp, const std::vector<int> & recent,
                 sampler_state & ss, sample_logprobs * out) {
    // repetition / presence / frequency penalties, logit_bias and the guided
    // mask all operate on one mutable copy of the row.  The guided mask is
    // applied after the penalties so it is the final word: a token the schema
    // forbids must stay forbidden even if a penalty or bias would promote it.
    std::vector<float> scr;
    const float * lg = logits;
    const bool do_pen = gp.repeat_penalty != 1.0f || gp.presence_penalty != 0.f || gp.frequency_penalty != 0.f;
    const bool do_bias = !gp.logit_bias.empty();
    const bool do_guided = gp.guided != nullptr;
    if ((do_pen && !recent.empty()) || do_bias || do_guided) {
        scr.assign(logits, logits + n_vocab);
        if (do_pen && !recent.empty()) {
            const int n = (int)recent.size();
            const int from = std::max(0, n - gp.repeat_last_n);
            std::unordered_map<int, int> counts;
            for (int i = from; i < n; i++) {
                counts[recent[i]]++;
            }
            for (auto & kv : counts) {
                float & v = scr[kv.first];
                if (gp.repeat_penalty != 1.0f) {
                    v = v > 0 ? v / gp.repeat_penalty : v * gp.repeat_penalty;
                }
                // OpenAI semantics: a POSITIVE presence/frequency penalty
                // demotes a token that already appeared.  The old `+=` did the
                // opposite (a positive penalty promoted repetition), which is
                // the one direction no client would expect.
                v -= gp.presence_penalty + gp.frequency_penalty * kv.second;
            }
        }
        if (do_bias) {
            for (const auto & kv : gp.logit_bias) {
                if (kv.first >= 0 && kv.first < n_vocab) {
                    scr[kv.first] += kv.second;
                }
            }
        }
        lg = scr.data();
    }
    if (do_guided) {
        if (!ss.guided) {
            ss.guided = make_guided_state(*gp.guided);
        }
        if (!guided_apply(*gp.guided, *ss.guided, scr.data(), n_vocab)) {
            // The run state admits nothing (a dead end, e.g. a pattern that the
            // already-emitted prefix cannot satisfy).  guided_apply disables
            // itself; report once and continue unconstrained rather than
            // returning a token the schema rejects anyway.
            static std::atomic<bool> warned{false};
            bool expected = false;
            if (warned.compare_exchange_strong(expected, true)) {
                si::logf("[guided] constraint exhausted; continuing without it\n");
            }
        }
    }
    // Commit the chosen token into the guided state before returning; every
    // return path below goes through this so a token can never be sampled
    // without advancing the schema cursor.
    auto finish = [&](int tok) {
        if (gp.guided && ss.guided) {
            guided_commit(*gp.guided, *ss.guided, tok);
        }
        return tok;
    };

    const float inv_t = gp.temperature > 0.f ? 1.0f / gp.temperature : 1.0f;

    if (gp.temperature <= 0.f || gp.top_k == 1) {
        int best = 0;
        for (int i = 1; i < n_vocab; i++) {
            if (lg[i] > lg[best]) {
                best = i;
            }
        }
        if (out != nullptr) {
            fill_logprobs(lg, n_vocab, inv_t, best, gp.top_logprobs, out);
        }
        return finish(best);
    }

    float mx = -INFINITY;
    for (int i = 0; i < n_vocab; i++) {
        float v = lg[i] * inv_t;
        if (v > mx) {
            mx = v;
        }
    }
    // candidate set: everything within 20 nats of the max
    static thread_local std::vector<std::pair<float, int>> cand;
    cand.clear();
    const float thr = mx - 20.0f;
    for (int i = 0; i < n_vocab; i++) {
        const float v = lg[i] * inv_t;
        if (v >= thr) {
            cand.emplace_back(v, i);
        }
    }
    std::sort(cand.begin(), cand.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
    if (cand.empty()) {
        // all logits were non-finite (e.g. a broken model): fall back to argmax
        int best = 0;
        for (int i = 1; i < n_vocab; i++) {
            if (lg[i] > lg[best]) {
                best = i;
            }
        }
        return finish(best);
    }

    // softmax over candidates
    double sum = 0.0;
    for (auto & c : cand) {
        c.first = std::exp(c.first - mx);
        sum += c.first;
    }
    const float maxp = (float)(cand[0].first / sum);
    const float minp_thr = maxp * gp.min_p;

    int nmax = (int)cand.size();
    if (gp.top_k > 0) {
        nmax = std::min(nmax, gp.top_k);
    }
    double cum = 0.0;
    int keep = 0;
    for (int i = 0; i < nmax; i++) {
        const float p = (float)(cand[i].first / sum);
        if (i > 0 && gp.min_p > 0.f && p < minp_thr) {
            break;
        }
        cum += p;
        keep = i + 1;
        if (cum >= gp.top_p) {
            break;
        }
    }
    if (keep <= 0) {
        keep = 1;
    }
    // renormalize over kept
    double ksum = 0.0;
    for (int i = 0; i < keep; i++) {
        ksum += cand[i].first;
    }
    std::uniform_real_distribution<double> dist(0.0, ksum);
    double r = dist(ss.rng);
    double acc = 0.0;
    int chosen = cand[keep - 1].second;
    for (int i = 0; i < keep; i++) {
        acc += cand[i].first;
        if (r <= acc) {
            chosen = cand[i].second;
            break;
        }
    }
    if (out != nullptr) {
        fill_logprobs(lg, n_vocab, inv_t, chosen, gp.top_logprobs, out);
    }
    return finish(chosen);
}

int accept_device_greedy(int dev_id, int n_vocab, float first_logit) {
    if (dev_id < 0 || dev_id >= n_vocab || std::isnan(first_logit)) {
        return -1;
    }
    return dev_id;
}

} // namespace si
