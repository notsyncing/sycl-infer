// Hermetic tests for the DeepSeek-V4.1-Flash encoder/decoder prefill schedule
// and the memory-bounded cross-chunk routing/expert merge planner.
#include <cstdio>
#include <vector>

#include "arch/deepseek41/exec_plan.h"
#include "arch/deepseek41/exec_merge.h"

using namespace si;

static int g_fail = 0;
static void check(bool c, const char * what) {
    if (!c) {
        g_fail++;
        printf("FAIL: %s\n", what);
    }
}

static void test_merge_policy() {
    check(ds41_parse_merge_rows(nullptr, 1024) == 1024, "merge env unset defaults to auto rows");
    check(ds41_parse_merge_rows("", 1024) == 1024, "merge env empty defaults to auto rows");
    check(ds41_parse_merge_rows("0", 1024) == 0, "merge env 0 disables");
    check(ds41_parse_merge_rows("-4", 1024) == 0, "merge env negative disables");
    check(ds41_parse_merge_rows("junk", 1024) == 0, "merge env malformed disables");
    check(ds41_parse_merge_rows("1", 1024) == 1024, "merge env 1 selects auto rows");
    check(ds41_parse_merge_rows("auto", 768) == 768, "merge env auto token");
    check(ds41_parse_merge_rows("512", 1024) == 512, "merge env explicit rows");

    const size_t dev_row = 148114; // ~145 KiB/row/card at ctx 8k
    const size_t host_row = 220000;
    auto off = ds41_make_merge_policy(0, 128, dev_row, host_row, 192, 1024);
    check(off.rows == 0 && off.requested == 0, "merge policy off has no rows");

    auto fit = ds41_make_merge_policy(512, 128, dev_row, host_row, 192, 1024);
    check(fit.rows == 512 && !fit.limited, "merge policy accepts a budget-fitting request");
    check(fit.subchunk == 128, "merge policy keeps the batch subchunk");

    auto capped = ds41_make_merge_policy(4096, 128, dev_row, host_row, 192, 1024);
    check(capped.limited, "merge policy reports a memory-budget cap");
    check(capped.rows > 0 && capped.rows <= 192 * 1024 * 1024 / dev_row,
          "merge policy caps rows to the device budget");
    check(capped.rows % 128 == 0, "merge policy rounds groups to the subchunk grid");
    check(capped.rows < 4096, "merge policy bounds an oversized request");

    auto host_limited = ds41_make_merge_policy(4096, 128, 148114, 1000000, 192, 256);
    check(host_limited.limited && host_limited.rows <= 256, "merge policy also honors the host budget");

    auto tiny = ds41_make_merge_policy(128, 128, dev_row, host_row, 192, 1024);
    check(tiny.rows == 0, "merge policy disables a group no larger than one subchunk");
    auto tiny2 = ds41_make_merge_policy(4096, 128, 4000000, host_row, 192, 1024);
    check(tiny2.rows == 0, "merge policy disables when the device budget fits no merge group");
}

static void test_merge_groups() {
    auto g = ds41_make_merge_groups(201, 128);
    check(g.size() == 2 && g[0].offset == 0 && g[0].rows == 128 && g[1].offset == 128 && g[1].rows == 73,
          "merge groups split a prompt into bounded macro groups");
    auto g2 = ds41_make_merge_groups(4096, 1024);
    check(g2.size() == 4 && g2[3].offset == 3072 && g2[3].rows == 1024, "merge groups cover long prompts evenly");
    int covered = 0;
    for (const auto & x : g2) {
        check(x.offset == covered, "merge groups are contiguous");
        covered += x.rows;
    }
    check(covered == 4096, "merge groups cover every prompt row exactly once");
    auto one = ds41_make_merge_groups(84, 1024);
    check(one.size() == 1 && one[0].rows == 84, "a short prompt stays one macro group");
    check(ds41_make_merge_groups(0, 1024).empty() && ds41_make_merge_groups(10, 0).empty(),
          "merge groups empty on invalid inputs");

    check(ds41_merge_eligible(true, false, false, true, 4096, 128, 1024),
          "merge eligible for a long text prompt on the encoder/decoder plan");
    check(!ds41_merge_eligible(false, false, false, true, 4096, 128, 1024),
          "merge ineligible when the prefill plan is disabled");
    check(!ds41_merge_eligible(true, true, false, true, 4096, 128, 1024),
          "merge ineligible with multimodal rows");
    check(!ds41_merge_eligible(true, false, true, true, 4096, 128, 1024),
          "merge ineligible with cross-card expert split");
    check(!ds41_merge_eligible(true, false, false, false, 4096, 128, 1024),
          "merge ineligible when the candidate source is not the prune layer");
    check(!ds41_merge_eligible(true, false, false, true, 128, 128, 1024),
          "merge ineligible when the prompt fits one subchunk");
    check(!ds41_merge_eligible(true, false, false, true, 4096, 128, 128),
          "merge ineligible when the policy rows equal the subchunk");
}

static void test_route_merge() {
    const int top_k = 2, E = 5;
    // Two chunks of four tokens each; expert ids repeat across chunks.
    const int32_t c1[] = {0, 1, 0, 2, 1, 3, 0, 4}; // tokens 0..3
    const int32_t c2[] = {1, 0, 4, 0, 2, 1, 0, 3}; // tokens 4..7
    // Merged ids over 8 tokens (16 pairs).
    int32_t ids[16];
    std::copy(c1, c1 + 8, ids);
    std::copy(c2, c2 + 8, ids + 8);

    std::vector<int> cnt, off, tok, rank;
    ds41_aggregate_routes(ids, 8, top_k, E, cnt, off, tok, rank);
    check(off.size() == (size_t)E + 1 && off[(size_t)E] == 16, "merged route scan accounts for every pair");
    check(cnt[0] == 6 && cnt[1] == 4 && cnt[2] == 2 && cnt[3] == 2 && cnt[4] == 2,
          "merged route scan counts experts across chunks");
    // Every pair appears once, decoded by its stored expert group.
    std::vector<int> seen((size_t)16, 0);
    for (int e = 0; e < E; e++) {
        int prev_tok = -1, prev_rank = -1;
        for (int p = off[(size_t)e]; p < off[(size_t)e + 1]; p++) {
            const int tk = tok[(size_t)p], r = rank[(size_t)p];
            check(tk >= 0 && tk < 8 && r >= 0 && r < top_k, "route pair token/rank in range");
            check(ids[tk * top_k + r] == e, "route pair maps back to its expert id");
            check(seen[(size_t)(tk * top_k + r)] == 0, "route pair appears once across chunks");
            seen[(size_t)(tk * top_k + r)] = 1;
            // token-major, rank-minor order inside each expert group.
            if (tk == prev_tok) {
                check(r > prev_rank, "same-token ranks stay ordered inside an expert group");
            } else {
                check(tk > prev_tok, "expert group keeps token order across chunks");
            }
            prev_tok = tk;
            prev_rank = r;
        }
    }

    // Aggregating chunks separately then concatenating must be the same work
    // content (each expert's merged group is the union of its per-chunk groups),
    // while the merged scan runs one expert plane/task per layer group.
    std::vector<int> cnt_a, off_a, tok_a, rank_a, cnt_b, off_b, tok_b, rank_b;
    ds41_aggregate_routes(c1, 4, top_k, E, cnt_a, off_a, tok_a, rank_a);
    ds41_aggregate_routes(c2, 4, top_k, E, cnt_b, off_b, tok_b, rank_b);
    for (int e = 0; e < E; e++) {
        check(cnt[(size_t)e] == cnt_a[(size_t)e] + cnt_b[(size_t)e],
              "merged expert group size equals the sum of chunk groups");
    }
    // Expert 0: chunk A has token 0/rank0, token 1/rank0, token 3/rank0; chunk B
    // has token 4/rank1, token 5/rank0, token 7/rank0 in merged token order.
    const int b0 = off[0], e0 = off[1];
    check(e0 - b0 == 6 && tok[(size_t)b0] == 0 && tok[(size_t)b0 + 2] == 3 && tok[(size_t)b0 + 3] == 4
          && tok[(size_t)b0 + 4] == 5 && tok[(size_t)b0 + 5] == 7,
          "merged expert 0 group spans chunks in token order");

    std::vector<int> cnt_bad, off_bad, tok_bad, rank_bad;
    ds41_aggregate_routes(nullptr, 0, top_k, E, cnt_bad, off_bad, tok_bad, rank_bad);
    check(off_bad.size() == (size_t)E + 1 && off_bad[(size_t)E] == 0, "empty route scan is safe");
}

static void test_hybrid_split() {
    // cnt over a merged 8-token group; expert 0 is resident, experts 1..5 cold.
    // free_slots=1 fills expert 1; remaining cold sorted by (size, id): 5(1),
    // 4(2), 2(2) etc.
    std::vector<int> cnt = {5, 4, 3, 2, 2, 1};
    std::vector<uint8_t> res = {1, 0, 0, 0, 0, 0};
    auto sp = ds41_split_hybrid_cold(cnt, res, 1, 0.5f);
    // cold after free slot: experts 2(3),3(2),4(2),5(1) => sorted 5,3,4,2
    // ceil(0.5*4)=2 -> CPU takes 5 and 3 (one pair each total 1+2=3).
    check(sp.cpu_experts == 2 && sp.cpu_pairs == 3, "hybrid split sends the smallest cold groups to CPU");
    check(sp.gpu_cold_experts == 2, "hybrid split leaves the larger cold groups to the GPU bank");
    check(sp.mask[5] == 0 && sp.mask[3] == 0 && sp.mask[2] == -1 && sp.mask[4] == -1,
          "hybrid split CPU mask marks only selected cold experts");
    check(sp.mask[0] == -1 && sp.mask[1] == -1, "hybrid split leaves resident/free-slot experts to the GPU");
    check(sp.cold.size() == 4 && sp.cold[0] == 5 && sp.cold[1] == 3 && sp.cold[2] == 4 && sp.cold[3] == 2,
          "hybrid split cold ordering is deterministic by (count, id)");

    auto all_cpu = ds41_split_hybrid_cold(cnt, res, 0, 1.0f);
    check(all_cpu.cpu_experts == 5 && all_cpu.gpu_cold_experts == 0 && all_cpu.cpu_pairs == 12,
          "hybrid ratio 1 sends all cold experts to CPU");
    auto all_gpu = ds41_split_hybrid_cold(cnt, res, 0, 0.0f);
    check(all_gpu.cpu_experts == 0 && all_gpu.gpu_cold_experts == 5, "hybrid ratio 0 keeps cold experts on GPU");

    // Merging two chunks changes the group sizes fed to the split: an expert
    // selected once per chunk has one pair per chunk unmerged (CPU candidate),
    // but two pairs as a merged group.  Check the merged counts drive the split.
    std::vector<int> chunk_a = {0, 1};  // one pair for each cold expert
    std::vector<int> chunk_b = {0, 1};
    // Aggregate each chunk's counts separately, then sum the merged counts.
    std::vector<int> cnt_a(2, 0), cnt_b(2, 0);
    for (int e : chunk_a) cnt_a[(size_t)e]++;
    for (int e : chunk_b) cnt_b[(size_t)e]++;
    std::vector<int> merged(2, 0);
    for (int e = 0; e < 2; e++) merged[(size_t)e] = cnt_a[(size_t)e] + cnt_b[(size_t)e];
    std::vector<uint8_t> none = {0, 0};
    auto sp_merged = ds41_split_hybrid_cold(merged, none, 0, 1.0f);
    check(sp_merged.cpu_pairs == 4, "merged hybrid split accounts for both chunks' token pairs");
    check(sp_merged.mask[0] == 0 && sp_merged.mask[1] == 0, "merged hybrid split keeps both cold experts");
}

int main() {
    test_merge_policy();
    test_merge_groups();
    test_route_merge();
    test_hybrid_split();
    hparams hp{};
    hp.n_layer = 40;
    ds41_hparams d{};
    d.sliding_window = 128;
    d.cand_src = 20;
    for (int i = 0; i < 40; i++) {
        d.compress_ratio[i] = i < 2 ? 0 : (i < 20 ? 2 : 1);
        d.kv_src_of[i] = i;
        d.is_ple[i] = (i == 1 || i == 14);
    }
    for (int i : {2, 8, 14, 20}) {
        d.kv_src_of[i] = i;
    }
    for (int i = 0; i < 40; i++) {
        if (i != 2 && i != 8 && i != 14 && i != 20) {
            d.kv_src_of[i] = i < 2 ? -1 : (i < 8 ? 2 : (i < 14 ? 8 : (i < 20 ? 14 : 20)));
        }
    }

    auto p = ds41_make_prefill_plan(hp, d, /*has_outputs=*/true);
    check(p.enabled, "plan enabled for a 40-layer V4.1 stack with an output");
    check(p.prune_layer == 20, "last KV owner is layer 20");
    check(p.keep_rows == 128, "decoder keeps the 128-token sliding window");
    check(p.encoder_layer(0) && p.encoder_layer(20), "layers 0..20 are encoder");
    check(!p.encoder_layer(21) && p.decoder_layer(39), "layers 21..39 are decoder");
    check(p.rows_for_layer(20, 4096) == 4096, "layer 20 sees the full prompt");
    check(p.rows_for_layer(21, 4096) == 128, "layer 21 sees the trailing window");
    check(p.rows_for_layer(21, 32) == 32, "short prompt is not truncated");

    auto q = ds41_make_prefill_plan(hp, d, /*has_outputs=*/false);
    check(!q.enabled, "no output token disables pruning");

    ds41_hparams d2 = d;
    d2.is_ple[25] = true;
    auto r = ds41_make_prefill_plan(hp, d2, true);
    check(!r.enabled, "an Engram layer above the split disables pruning");

    ds41_hparams d3 = d;
    d3.cand_src = 24;
    auto s = ds41_make_prefill_plan(hp, d3, true);
    check(!s.enabled, "candidate source above the split disables pruning");

    hparams hp2 = hp;
    hp2.n_layer = 21;
    auto t = ds41_make_prefill_plan(hp2, d, true);
    check(!t.enabled, "no decoder layer above the split disables pruning");

    printf("ds41 plan: %s\n", g_fail ? "FAIL" : "ok");
    return g_fail ? 1 : 0;
}
