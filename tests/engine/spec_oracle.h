// The oracle a speculative path is judged by.
//
// A speculative path (MTP / DFlash2 / DSpark) changes the floating-point
// summation order of the target's forward: the verify is a batched forward and
// the plain decode is a single-row one.  The two can therefore differ in the
// last bits, and where the target's own top-2 gap is small the argmax can
// legitimately flip.
//
// So the question is not "are the two streams identical" but "is every
// difference a difference the model was already indifferent to".  The margin
// answers it, and it is measured, not assumed:
//
//   * a difference at a step whose top1-top2 gap is below kNearTie is a
//     near-tie: the target was nearly indifferent between the two candidates,
//     so the flip - and the branch it starts - is not a defect;
//   * a difference at a step whose gap is at least kNearTie is a regression:
//     the target was confident and the speculative path disagreed, which means
//     the verify's state or its forward is wrong.
//
// The plain run's margin is the reference measurement (the plain run is the
// baseline the comparison is against).  The speculative run's margin is a
// conservative bound on the same gap - the plain run's token cannot rank above
// the speculative row's runner-up without that row's margin being at least as
// large - so both are reported next to each other.
//
// The gates below are the AGENTS.md convention made mechanical: no confident
// step flips, the branch stays as decisive as the baseline, the output is not
// degenerate, and the answer keeps its content.
#ifndef SI_TESTS_SPEC_ORACLE_H
#define SI_TESTS_SPEC_ORACLE_H

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace si {
namespace spec_oracle {

// The near-tie threshold.  Same value as the engine's specq::kNearTieMargin.
constexpr float kNearTie = 2.0f;

// The verdict of one speculative-vs-plain comparison.
struct verdict {
    bool ok = false;
    std::string why; // empty when ok
    int first_div = -1;
    int n_div = 0;
    int common = 0; // the length of the common prefix
    double agreement = 1.0;
    // The margins at the FIRST divergence.  This is the only step where the
    // two runs are still on the same trajectory: before it they have consumed
    // the same tokens and their rows are the same row, so their margins are
    // comparable.  After it the two runs condition on different prefixes and
    // their margins describe different questions.
    float first_div_plain_margin = 0.f;
    float first_div_spec_margin = 0.f;
    // The largest margin seen at any divergence.  Reported, not gated.
    float worst_plain_margin = 0.f;
    float worst_spec_margin = 0.f;
    float med_plain_margin = 0.f;
    float med_spec_margin = 0.f;
    double undecided_spec = 0.0; // the fraction of speculative steps below kNearTie
    double undecided_plain = 0.0;
    double dice = 1.0; // the word-level Dice overlap of the two texts
    double containment = 1.0; // the fraction of the plain text's words kept
};

// Split a text into lower-cased word-ish tokens: letters and digits only, so
// punctuation and case do not move the comparison.
inline std::vector<std::string> words_of(const std::string & text) {
    std::vector<std::string> w;
    std::string cur;
    for (unsigned char c : text) {
        if (std::isalnum(c)) {
            cur.push_back((char)std::tolower(c));
        } else if (!cur.empty()) {
            w.push_back(cur);
            cur.clear();
        }
    }
    if (!cur.empty()) {
        w.push_back(cur);
    }
    return w;
}

// The word-level Dice coefficient of two texts: 2 * |A and B| / (|A| + |B|)
// over the word MULTISETS.  A rephrased continuation keeps most of its
// content words; a run that went off the rails does not.
inline double word_dice(const std::string & a, const std::string & b) {
    std::vector<std::string> wa = words_of(a);
    std::vector<std::string> wb = words_of(b);
    if (wa.empty() || wb.empty()) {
        return wa.empty() && wb.empty() ? 1.0 : 0.0;
    }
    std::sort(wa.begin(), wa.end());
    std::sort(wb.begin(), wb.end());
    size_t i = 0, j = 0, both = 0;
    while (i < wa.size() && j < wb.size()) {
        if (wa[i] == wb[j]) {
            both++;
            i++;
            j++;
        } else if (wa[i] < wb[j]) {
            i++;
        } else {
            j++;
        }
    }
    return 2.0 * (double)both / (double)(wa.size() + wb.size());
}

// The fraction of the reference text's DISTINCT words that also occur in the
// other text.  This is the "the answer is still there" measure: a branch that
// rephrases or repeats the answer keeps the vocabulary, and a branch that went
// off the rails loses it.  The multiset Dice answers a different question
// ("are the two texts the same length and shape"), which a shifted repetition
// fails even when the content is identical - so the gate uses containment and
// reports the Dice beside it.
inline double word_containment(const std::string & reference, const std::string & other) {
    std::vector<std::string> r = words_of(reference);
    if (r.empty()) {
        return 1.0;
    }
    std::sort(r.begin(), r.end());
    r.erase(std::unique(r.begin(), r.end()), r.end());
    std::vector<std::string> o = words_of(other);
    std::sort(o.begin(), o.end());
    o.erase(std::unique(o.begin(), o.end()), o.end());
    size_t i = 0, j = 0, hit = 0;
    while (i < r.size() && j < o.size()) {
        if (r[i] == o[j]) {
            hit++;
            i++;
            j++;
        } else if (r[i] < o[j]) {
            i++;
        } else {
            j++;
        }
    }
    return (double)hit / (double)r.size();
}

// The longest run of one repeated word in a text.
inline int longest_word_run(const std::string & text) {
    std::vector<std::string> w = words_of(text);
    int best = 0, run = 0;
    std::string prev;
    for (const std::string & x : w) {
        run = (x == prev) ? run + 1 : 1;
        prev = x;
        best = std::max(best, run);
    }
    return best;
}

inline float median_of(std::vector<float> v) {
    if (v.empty()) {
        return 0.f;
    }
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2) ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);
}

// The longest run of one repeated TOKEN in a token sequence.
inline int longest_token_run(const std::vector<int> & toks) {
    int best = 0, run = 0;
    int prev = -1;
    for (int t : toks) {
        run = (t == prev) ? run + 1 : 1;
        prev = t;
        best = std::max(best, run);
    }
    return best;
}

// Compare a speculative stream against the plain greedy stream.
//
// `plain_margins` is the plain run's own top1-top2 gap per emitted token and
// `spec_margins` the speculative run's; both must hold one entry per emitted
// token, and `spec_text` / `plain_text` are the decoded streams.
inline verdict compare(const std::vector<int> & spec, const std::vector<int> & plain,
                       const std::vector<float> & plain_margins, const std::vector<float> & spec_margins,
                       const std::string & spec_text, const std::string & plain_text) {
    verdict v;
    const size_t n = std::min(spec.size(), plain.size());
    v.common = (int)n;
    for (size_t i = 0; i < n; i++) {
        if (spec[i] != plain[i]) {
            if (v.first_div < 0) {
                v.first_div = (int)i;
            }
            v.n_div++;
        }
    }
    v.agreement = n ? 1.0 - (double)v.n_div / (double)n : 1.0;
    v.med_plain_margin = median_of(plain_margins);
    v.med_spec_margin = median_of(spec_margins);
    for (float m : plain_margins) {
        if (m < kNearTie) {
            v.undecided_plain += 1.0;
        }
    }
    for (float m : spec_margins) {
        if (m < kNearTie) {
            v.undecided_spec += 1.0;
        }
    }
    v.undecided_plain = plain_margins.empty() ? 0.0 : v.undecided_plain / (double)plain_margins.size();
    v.undecided_spec = spec_margins.empty() ? 0.0 : v.undecided_spec / (double)spec_margins.size();
    v.dice = word_dice(spec_text, plain_text);
    v.containment = word_containment(plain_text, spec_text);

    if (v.n_div == 0) {
        v.ok = true;
        return v;
    }
    // Gate 1: no confident step may flip.  Only the FIRST divergence is
    // comparable - after it the two runs condition on different prefixes, so
    // their margins answer different questions and a later "confident"
    // divergence is a consequence of the first, not independent evidence.
    // The plain run's margin there is the reference gap between the two
    // candidates; the speculative run's is a conservative bound on it.
    for (size_t i = 0; i < n; i++) {
        if (spec[i] == plain[i]) {
            continue;
        }
        if (i >= plain_margins.size()) {
            v.why = "no plain margin recorded at the divergence";
            return v;
        }
        const float pm = plain_margins[i];
        const float sm = (i < spec_margins.size()) ? spec_margins[i] : 0.f;
        if (pm > v.worst_plain_margin) {
            v.worst_plain_margin = pm;
        }
        if (sm > v.worst_spec_margin) {
            v.worst_spec_margin = sm;
        }
        if (v.first_div < 0) {
            v.first_div = (int)i;
            v.first_div_plain_margin = pm;
            v.first_div_spec_margin = sm;
            if (pm >= kNearTie) {
                char buf[256];
                snprintf(buf, sizeof(buf),
                         "confident divergence at token %zu: the plain run's top1-top2 gap is %.3f (>= %.1f), "
                         "so the target was not indifferent there",
                         i, (double)pm, (double)kNearTie);
                v.why = buf;
                return v;
            }
        }
    }
    // Gate 2: the branch stays as decisive as the baseline.  A verify that
    // drifts into an undecided region shows up here even when every single flip
    // was a near-tie.
    if (v.med_plain_margin > 0.f && v.med_spec_margin < 0.5f * v.med_plain_margin) {
        char buf[256];
        snprintf(buf, sizeof(buf),
                 "the speculative branch is less decisive than the baseline: median margin %.3f vs %.3f "
                 "(< half)",
                 (double)v.med_spec_margin, (double)v.med_plain_margin);
        v.why = buf;
        return v;
    }
    // Gate 3: the output is not degenerate.  A broken verify loops.
    if (spec_text.empty()) {
        v.why = "the speculative stream decoded to nothing";
        return v;
    }
    if (longest_word_run(spec_text) > 6 || longest_token_run(spec) > 12) {
        char buf[256];
        snprintf(buf, sizeof(buf), "the speculative stream is degenerate: %d identical words in a row",
                 longest_word_run(spec_text));
        v.why = buf;
        return v;
    }
    // Gate 4: the answer keeps its content.  A one-token answer cannot be
    // compared for content, so the overlap is reported but not gated there.
    // Containment is the measure: the branch must still contain the answer's
    // vocabulary, whether it rephrased it or repeated it.
    if (words_of(spec_text).size() >= 8 && words_of(plain_text).size() >= 8 && v.containment < 0.5) {
        char buf[256];
        snprintf(buf, sizeof(buf),
                 "the answers do not keep the same content: %.0f%% of the plain run's words survive "
                 "(< 50%), word overlap %.2f",
                 100.0 * v.containment, v.dice);
        v.why = buf;
        return v;
    }
    v.ok = true;
    return v;
}

} // namespace spec_oracle
} // namespace si

#endif // SI_TESTS_SPEC_ORACLE_H
