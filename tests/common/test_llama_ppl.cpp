#include "common/llama_ppl.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace si::llama_ppl;

static int g_fail = 0;
static void check(bool ok, const char * what) {
    if (!ok) {
        printf("  FAIL %s\n", what);
        g_fail++;
    }
}

int main() {
    printf("llama-perplexity protocol selection / BOS / stride\n");
    std::string err;
    protocol_plan p;
    check(make_plan(100, 16, 0, -1, false, -1, p, err), "v1 plan");
    check(!p.stride_mode && p.eval_ctx == 16 && p.chunk_step == 16, "v1 eval ctx");
    check(p.first == 8 && p.count_per_chunk == 7, "v1 second half selection");
    check(p.n_chunk_max == 6 && p.n_chunk == 6, "v1 floor token/ctx chunk count");
    check(logit_row_selected(p, 8) && logit_row_selected(p, 14) && !logit_row_selected(p, 7)
              && !logit_row_selected(p, 15),
          "v1 logit rows first..ctx-2");

    check(make_plan(100, 16, 0, 2, false, -1, p, err) && p.n_chunk == 2, "v1 --chunks limit");
    check(make_plan(100, 16, 0, 99, false, -1, p, err) && p.n_chunk == 6, "v1 chunks clamped to max");
    check(!make_plan(31, 16, 0, -1, false, -1, p, err) && !err.empty(), "v1 needs at least 2*ctx tokens");
    check(!make_plan(100, 16, 0, 0, false, -1, p, err) && !err.empty(), "chunks=0 rejected");
    check(!make_plan(100, 16, 0, -2, false, -1, p, err) && !err.empty(), "chunks<-1 rejected");
    check(!make_plan(100, 2, 0, -1, false, -1, p, err) && !err.empty(), "ctx too small for scored rows");
    check(!make_plan(100, 16, -1, -1, false, -1, p, err) && !err.empty(), "negative stride rejected");
    check(!make_plan(100, 16, 0, -1, true, -1, p, err) && !err.empty(), "add_bos without BOS id rejected");

    check(make_plan(100, 16, 4, -1, false, -1, p, err), "v2 plan");
    check(p.stride_mode && p.eval_ctx == 18 && p.chunk_step == 4, "v2 adjusted ctx/step");
    check(p.first == 13 && p.count_per_chunk == 4, "v2 last stride rows");
    check(p.n_chunk_max == 21 && p.n_chunk == 21, "v2 ceil chunk count formula");
    check(logit_row_selected(p, 13) && logit_row_selected(p, 16) && !logit_row_selected(p, 12)
              && !logit_row_selected(p, 17),
          "v2 logit rows");
    check(make_plan(100, 16, 4, 3, false, -1, p, err) && p.n_chunk == 3, "v2 chunks limit");
    check(!make_plan(35, 16, 4, -1, false, -1, p, err) && !err.empty(), "v2 needs >= 2*adjusted ctx");
    check(!make_plan(100, 16, 35, -1, false, -1, p, err) && !err.empty(), "v2 stride >= eval ctx rejected");
    check(make_plan(100, 16, 30, -1, false, -1, p, err) && p.eval_ctx == 31 && p.first == 0,
          "v2 stride eval_ctx-1 keeps one context token");

    // BOS stream prepend and per-chunk forward input replacement (v1 only).
    const std::vector<int> base = {10, 11, 12, 13, 14, 15, 16, 17};
    std::vector<int> with_bos = prepend_stream_bos(base, true, 1);
    check(with_bos.size() == 9 && with_bos[0] == 1 && with_bos[1] == 10, "stream BOS prepended once");
    check(prepend_stream_bos(base, false, 1) == base, "no BOS when add_bos false");
    std::string txt = "abc\n";
    strip_llama_prompt_newline(txt);
    check(txt == "abc", "llama -f strips one trailing newline");
    std::string txt2 = "abc\n\n";
    strip_llama_prompt_newline(txt2);
    check(txt2 == "abc\n", "only one trailing newline is stripped");
    std::string txt3 = "abc";
    strip_llama_prompt_newline(txt3);
    check(txt3 == "abc", "no trailing newline unchanged");
    protocol_plan p1;
    make_plan(64, 8, 0, -1, true, 1, p1, err);
    std::vector<int> stream(64);
    for (int i = 0; i < 64; i++) {
        stream[(size_t)i] = 1000 + i;
    }
    const std::vector<int> in1 = chunk_input(p1, stream, 1);
    check(in1.size() == 8 && in1[0] == 1 && in1[1] == 1009, "v1 chunk 1 position 0 replaced by BOS");
    const std::vector<int> in0 = chunk_input(p1, stream, 0);
    check(in0.size() == 8 && in0[0] == 1 && in0[1] == 1001, "v1 chunk 0 position 0 replaced by BOS");
    protocol_plan p2;
    make_plan(100, 16, 4, -1, true, 1, p2, err);
    const std::vector<int> in2 = chunk_input(p2, stream, 2);
    check(in2.size() == 18 && in2[0] == stream[8], "v2 leaves tokenized chunk input unchanged");

    // Boundary check: every chunk window stays in the token stream.
    std::vector<int> stream2(100);
    for (int i = 0; i < 100; i++) {
        stream2[(size_t)i] = 2000 + i;
    }
    for (int c = 0; c < p2.n_chunk; c++) {
        const int st = chunk_start(p2, c);
        check(st >= 0 && st + p2.eval_ctx <= (int)stream2.size(), "v2 chunk window inside stream");
    }
    for (int c = 0; c < p1.n_chunk; c++) {
        const int st = chunk_start(p1, c);
        check(st >= 0 && st + p1.eval_ctx <= (int)stream.size(), "v1 chunk window inside stream");
    }

    // Uncertainty formula: v = [1, 3] -> mean 2, mean(v^2)=5, var=1, ppl e^2.
    const double nll = 4.0, nll2 = 10.0;
    const double unc = ppl_uncertainty(nll, nll2, 2);
    check(std::fabs(unc - std::exp(2.0)) < 1e-9, "uncertainty = ppl*sqrt((mean(v^2)-mean^2)/(n-1))");
    check(ppl_uncertainty(4.0, 8.0, 2) == 0.0, "zero variance uncertainty is 0");
    check(ppl_uncertainty(1.0, 1.0, 1) == 0.0, "single sample uncertainty is 0");

    if (g_fail) {
        printf("\n%d check(s) FAILED\n", g_fail);
        return 1;
    }
    printf("\nall llama-perplexity plan checks OK\n");
    return 0;
}
