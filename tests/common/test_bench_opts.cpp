#include "cli/bench.h"

#include <cstdio>
#include <string>
#include <vector>

using namespace si;

static int g_fail = 0;
static void check(bool ok, const char * what) {
    if (!ok) {
        printf("  FAIL %s\n", what);
        g_fail++;
    }
}

int main() {
    printf("bench option parsing / required sequence\n");
    std::string err;
    std::vector<int> v;
    check(parse_int_list("512", v, err) && v.size() == 1 && v[0] == 512, "single value");
    check(parse_int_list("512,4096, 16384", v, err) && v.size() == 3 && v[1] == 4096 && v[2] == 16384,
          "comma list with space");
    check(!parse_int_list("0", v, err), "zero rejected");
    check(!parse_int_list("-1", v, err), "negative rejected");
    check(!parse_int_list("12x", v, err), "trailing junk rejected");
    check(!parse_int_list("", v, err), "empty rejected");

    bench_options o;
    check(bench_required_seq(o, err) == 640 && err.empty(), "default pp512+tg128 concurrency needs 640");
    o = bench_options{};
    o.pp = {64};
    o.tg = {8};
    o.depths = {128, 1024};
    o.batch = {1};
    check(bench_required_seq(o, err) == 1024, "max over pp/depths/concurrency");
    o = bench_options{};
    o.depths = {64};
    o.tg = {64};
    check(bench_required_seq(o, err) < 0 && !err.empty(), "depth <= tg rejected");
    o = bench_options{};
    o.batch = {32};
    o.pp = {64};
    o.tg = {8};
    o.depths = {80};
    check(bench_required_seq(o, err) == 80, "concurrency only needs pp+tg when larger");
    o = bench_options{};
    o.reps = 0;
    check(bench_required_seq(o, err) < 0 && !err.empty(), "reps 0 rejected");
    o = bench_options{};
    o.warmup = -1;
    check(bench_required_seq(o, err) < 0 && !err.empty(), "negative warmup rejected");

    if (g_fail) {
        printf("\n%d check(s) FAILED\n", g_fail);
        return 1;
    }
    printf("\nall bench-option checks OK\n");
    return 0;
}
