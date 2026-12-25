#include "common/score_math.h"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace si::score;

static int g_fail = 0;

static void check(bool ok, const char * what) {
    if (!ok) {
        printf("  FAIL %s\n", what);
        g_fail++;
    }
}

static bool near(double a, double b, double tol = 1e-9) {
    return std::fabs(a - b) <= tol * (1.0 + std::fabs(b));
}

static void test_logprob_and_topk() {
    printf("row logprob / top-k\n");
    const float logits[] = {2.0f, 1.0f, -1.0f, 0.0f};
    const int V = 4;
    double log_z = 0.0;
    double m = 2.0;
    double sum = 0.0;
    for (int i = 0; i < V; i++) {
        sum += std::exp((double)logits[i] - m);
    }
    log_z = m + std::log(sum);
    const row_stats s = analyze_row(logits, V, 1, 3);
    check(near(s.target_logprob, 1.0 - log_z), "target logprob = logit - logZ");
    check(s.target_rank == 2, "target rank 2");
    check(s.top1 == 0 && near(s.top1_logprob, 2.0 - log_z), "top1 is the largest logit");
    check(near(s.margin, 1.0), "top1-top2 margin");
    check(s.topk.size() == 3, "top-k size");
    check(s.topk[0].id == 0 && s.topk[1].id == 1 && s.topk[2].id == 3, "top-k order deterministic");

    // Ties break by lowest id, for both top-k and target rank.
    const float tie_logits[] = {1.0f, 1.0f, 1.0f};
    const row_stats t = analyze_row(tie_logits, 3, 2, 2);
    check(t.topk.size() == 2 && t.topk[0].id == 0 && t.topk[1].id == 1, "tie order lowest id first");
    check(t.target_rank == 3, "target tie rank counts lower ids first");
    check(near(t.target_logprob, -std::log(3.0)), "tie target logprob");

    // Negative logits and very asymmetric rows stay finite.
    const float low[] = {-40.0f, -41.0f, -100.0f};
    const row_stats l = analyze_row(low, 3, 2, 3);
    check(std::isfinite(l.target_logprob) && l.target_logprob < -50.0, "low logprob finite");
    check(l.top1 == 0 && l.target_rank == 3, "low row top1/rank");
}

static void test_metrics() {
    printf("PPL / BPB\n");
    const double nll = 2.0 * std::log(2.0);
    check(near(ppl_from_nll(nll, 2), 2.0), "PPL = exp(mean NLL)");
    check(near(bpb_from_nll(std::log(2.0) * 8.0, 8), 1.0), "BPB = NLL / (ln2 * bytes)");
    check(ppl_from_nll(1.0, 0) == 0.0, "zero-token PPL defined as 0");
    check(bpb_from_nll(1.0, 0) == 0.0, "zero-byte BPB defined as 0");
}

static void test_kl_js() {
    printf("top-k KL / JS\n");
    const std::vector<top_entry> p = {{0, std::log(0.9)}, {1, std::log(0.1)}};
    const std::vector<top_entry> q = {{0, std::log(0.5)}, {1, std::log(0.5)}};
    double kl = 0.0, js = 0.0;
    check(topk_kl_js(p, q, kl, js), "intersection nonempty");
    const double kl_exp = 0.9 * std::log(0.9 / 0.5) + 0.1 * std::log(0.1 / 0.5);
    const double m0 = 0.7, m1 = 0.3;
    const double js_exp = 0.5 * (0.9 * std::log(0.9 / m0) + 0.1 * std::log(0.1 / m1))
                          + 0.5 * (0.5 * std::log(0.5 / m0) + 0.5 * std::log(0.5 / m1));
    check(near(kl, kl_exp, 1e-12), "KL two-point value");
    check(near(js, js_exp, 1e-12), "JS two-point value");
    check(kl >= 0.0 && js >= 0.0 && js <= std::log(2.0), "KL/JS bounds");

    // Identical top-k distributions give exactly zero.
    kl = 1.0;
    js = 1.0;
    check(topk_kl_js(p, p, kl, js), "identical has intersection");
    check(near(kl, 0.0, 1e-12), "identical KL = 0");
    check(near(js, 0.0, 1e-12), "identical JS = 0");

    // Disjoint top-k lists have no intersection to compare.
    const std::vector<top_entry> r = {{7, std::log(0.8)}, {8, std::log(0.2)}};
    kl = 123.0;
    js = 123.0;
    check(!topk_kl_js(p, r, kl, js), "disjoint top-k skipped");

    // A shared token outside one top-k list is not compared (intersection
    // renormalization), so the result depends only on shared ids.
    const std::vector<top_entry> p2 = {{0, std::log(0.6)}, {1, std::log(0.3)}, {2, std::log(0.1)}};
    const std::vector<top_entry> q2 = {{0, std::log(0.7)}, {3, std::log(0.3)}};
    check(topk_kl_js(p2, q2, kl, js), "partial intersection compares shared id");
    check(near(kl, 0.0, 1e-12) && near(js, 0.0, 1e-12), "single shared id renormalizes to delta");
}

static void test_windows_and_margin() {
    printf("windows / margin buckets\n");
    const auto w = split_windows(10, 4);
    check(w.size() == 3, "three windows");
    check(w[0].start == 0 && w[0].len == 4 && w[2].start == 8 && w[2].len == 2, "window bounds");
    check(scored_tokens_in_window(4) == 3, "first token of a window unscored");
    check(scored_tokens_in_window(1) == 0, "single-token window scores nothing");
    check(is_near_tie_margin(1.999) && !is_near_tie_margin(2.0) && !is_near_tie_margin(2.5),
          "near-tie margin < 2, confident >= 2");
}

int main() {
    test_logprob_and_topk();
    test_metrics();
    test_kl_js();
    test_windows_and_margin();
    if (g_fail) {
        printf("\n%d check(s) FAILED\n", g_fail);
        return 1;
    }
    printf("\nall score-math checks OK\n");
    return 0;
}
