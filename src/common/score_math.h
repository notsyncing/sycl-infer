#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace si {
namespace score {

struct top_entry {
    int id = -1;
    double logprob = 0.0;
};

struct row_stats {
    double target_logprob = 0.0;
    int target_rank = 0;
    int top1 = -1;
    double top1_logprob = 0.0;
    double top2_logprob = 0.0;
    double margin = 0.0;
    std::vector<top_entry> topk;
};

inline bool top_better(const top_entry & a, const top_entry & b) {
    if (a.logprob != b.logprob) {
        return a.logprob > b.logprob;
    }
    return a.id < b.id;
}

inline void sort_topk(std::vector<top_entry> & v) {
    std::sort(v.begin(), v.end(), [](const top_entry & a, const top_entry & b) { return top_better(a, b); });
}

// Per-row NLL inputs for one vocab row.  k is the number of top entries kept
// (0 keeps none); target_id must be in [0, vocab).
inline row_stats analyze_row(const float * logits, int vocab, int target_id, int k) {
    row_stats out;
    if (!logits || vocab <= 0) {
        return out;
    }
    double m = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < vocab; i++) {
        const double v = (double)logits[i];
        if (v > m) {
            m = v;
        }
    }
    if (!std::isfinite(m)) {
        // All -inf/NaN: keep finite placeholders so callers can reject them.
        out.top1 = 0;
        out.top1_logprob = -std::numeric_limits<double>::infinity();
        out.top2_logprob = -std::numeric_limits<double>::infinity();
        out.target_logprob = -std::numeric_limits<double>::infinity();
        out.target_rank = vocab;
        out.margin = -1.0;
        return out;
    }
    double sum = 0.0;
    for (int i = 0; i < vocab; i++) {
        const double v = (double)logits[i];
        if (std::isfinite(v)) {
            sum += std::exp(v - m);
        }
    }
    const double log_z = m + std::log(sum);
    const int K = std::max(0, std::min(k, 64));
    out.topk.reserve((size_t)K);
    int worst_pos = -1;
    double tgt_logit =
        (target_id >= 0 && target_id < vocab) ? (double)logits[target_id] : -std::numeric_limits<double>::infinity();
    int rank = 1;
    int top1 = 0;
    double top1_lp = -std::numeric_limits<double>::infinity();
    double top2_lp = -std::numeric_limits<double>::infinity();
    auto recompute_worst = [&]() {
        worst_pos = 0;
        for (int i = 1; i < (int)out.topk.size(); i++) {
            // The "worst" entry is the one that sorts last.
            if (top_better(out.topk[(size_t)worst_pos], out.topk[(size_t)i])) {
                worst_pos = i;
            }
        }
    };
    for (int id = 0; id < vocab; id++) {
        const double v = (double)logits[id];
        if (!std::isfinite(v)) {
            continue;
        }
        const double lp = v - log_z;
        if (target_id >= 0 && target_id < vocab && id != target_id) {
            if (v > tgt_logit || (v == tgt_logit && id < target_id)) {
                rank++;
            }
        }
        if (rank > vocab) {
            rank = vocab;
        }
        if (lp > top1_lp || (lp == top1_lp && (top1 < 0 || id < top1))) {
            top2_lp = top1_lp;
            top1_lp = lp;
            top1 = id;
        } else if (lp > top2_lp || (lp == top2_lp && id < top1)) {
            top2_lp = lp;
        }
        if (K > 0) {
            top_entry e{id, lp};
            if ((int)out.topk.size() < K) {
                out.topk.push_back(e);
                if ((int)out.topk.size() == K) {
                    recompute_worst();
                }
            } else if (worst_pos >= 0 && top_better(e, out.topk[(size_t)worst_pos])) {
                out.topk[(size_t)worst_pos] = e;
                recompute_worst();
            }
        }
    }
    sort_topk(out.topk);
    out.top1 = top1;
    out.top1_logprob = top1_lp;
    out.top2_logprob = (vocab > 1) ? top2_lp : top1_lp;
    out.margin = (vocab > 1) ? (top1_lp - out.top2_logprob) : 0.0;
    if (target_id >= 0 && target_id < vocab) {
        out.target_logprob = tgt_logit - log_z;
        out.target_rank = rank;
    } else {
        out.target_logprob = -std::numeric_limits<double>::infinity();
        out.target_rank = vocab;
    }
    return out;
}

// Top-k KL and JS (nats) over the intersection of the two top-k lists,
// renormalized so each distribution sums to one on that intersection.  Ids
// absent from either top-k list are outside both truncated supports and are
// not treated as zero-probability entries; if the intersection is empty (or
// its mass underflows) the position is skipped and false is returned.
inline bool topk_kl_js(const std::vector<top_entry> & a, const std::vector<top_entry> & b, double & kl_ab,
                       double & js) {
    struct pair_entry {
        double pa;
        double pb;
    };
    std::vector<pair_entry> p;
    for (const top_entry & ea : a) {
        for (const top_entry & eb : b) {
            if (ea.id != eb.id) {
                continue;
            }
            const double pa = std::exp(ea.logprob);
            const double pb = std::exp(eb.logprob);
            if (pa > 0.0 && pb > 0.0) {
                p.push_back({pa, pb});
            }
            break;
        }
    }
    if (p.empty()) {
        return false;
    }
    double sa = 0.0, sb = 0.0;
    for (const pair_entry & e : p) {
        sa += e.pa;
        sb += e.pb;
    }
    if (!(sa > 0.0) || !(sb > 0.0)) {
        return false;
    }
    kl_ab = 0.0;
    js = 0.0;
    for (const pair_entry & e : p) {
        const double pa = e.pa / sa;
        const double pb = e.pb / sb;
        const double pm = 0.5 * (pa + pb);
        if (pa > 0.0 && pb > 0.0) {
            kl_ab += pa * std::log(pa / pb);
        }
        if (pa > 0.0 && pm > 0.0) {
            js += 0.5 * pa * std::log(pa / pm);
        }
        if (pb > 0.0 && pm > 0.0) {
            js += 0.5 * pb * std::log(pb / pm);
        }
    }
    return std::isfinite(kl_ab) && std::isfinite(js);
}

struct window_span {
    int start = 0;
    int len = 0;
};

inline std::vector<window_span> split_windows(int n, int ctx) {
    std::vector<window_span> out;
    if (n <= 0 || ctx <= 0) {
        return out;
    }
    for (int off = 0; off < n; off += ctx) {
        out.push_back({off, std::min(ctx, n - off)});
    }
    return out;
}

inline int scored_tokens_in_window(int len) {
    return len > 1 ? len - 1 : 0;
}

inline double ppl_from_nll(double nll_nats, uint64_t scored_tokens) {
    if (scored_tokens == 0) {
        return 0.0;
    }
    return std::exp(nll_nats / (double)scored_tokens);
}

inline double bpb_from_nll(double nll_nats, uint64_t bytes) {
    if (bytes == 0) {
        return 0.0;
    }
    return nll_nats / (std::log(2.0) * (double)bytes);
}

inline bool is_near_tie_margin(double margin) {
    return margin < 2.0;
}

} // namespace score
} // namespace si
