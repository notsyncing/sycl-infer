// Hermetic tests for the DeepSeek-V4.1-Flash encoder/decoder prefill schedule.
#include <cstdio>

#include "arch/deepseek41/exec_plan.h"

using namespace si;

static int g_fail = 0;
static void check(bool c, const char * what) {
    if (!c) {
        g_fail++;
        printf("FAIL: %s\n", what);
    }
}

int main() {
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
