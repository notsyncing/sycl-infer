#pragma once

#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>

namespace si {

struct engine;

struct bench_options {
    bool json = false;
    bool sweep = false;
    std::vector<int> pp{512};
    std::vector<int> tg{128};
    std::vector<int> depths{512};
    std::vector<int> batch{1};
    int warmup = 1;
    int reps = 3;
};

inline bool parse_int_list(const std::string & s, std::vector<int> & out, std::string & err) {
    out.clear();
    size_t i = 0;
    while (i <= s.size()) {
        const size_t comma = s.find(',', i);
        std::string tok = (comma == std::string::npos) ? s.substr(i) : s.substr(i, comma - i);
        size_t a = 0, b = tok.size();
        while (a < b && (tok[a] == ' ' || tok[a] == '\t')) {
            a++;
        }
        while (b > a && (tok[b - 1] == ' ' || tok[b - 1] == '\t')) {
            b--;
        }
        tok = tok.substr(a, b - a);
        if (tok.empty()) {
            err = "empty list element";
            return false;
        }
        char * end = nullptr;
        const long v = std::strtol(tok.c_str(), &end, 10);
        if (!end || *end != '\0' || v <= 0 || v > 100000000) {
            err = "expected a positive integer list, got '" + tok + "'";
            return false;
        }
        out.push_back((int)v);
        if (comma == std::string::npos) {
            break;
        }
        i = comma + 1;
    }
    if (out.empty()) {
        err = "empty list";
        return false;
    }
    return true;
}

// Largest sequence length the selected cells need (before the engine is built).
inline int bench_required_seq(const bench_options & opt, std::string & err) {
    err.clear();
    if (opt.pp.empty() || opt.tg.empty() || opt.depths.empty() || opt.batch.empty()) {
        err = "bench lists must not be empty";
        return -1;
    }
    int need = 1;
    for (int v : opt.pp) {
        if (v <= 0) {
            err = "--pp values must be positive";
            return -1;
        }
        need = std::max(need, v);
    }
    for (int v : opt.tg) {
        if (v <= 0) {
            err = "--tg values must be positive";
            return -1;
        }
        need = std::max(need, v);
    }
    for (int d : opt.depths) {
        if (d <= 0) {
            err = "--depths values must be positive";
            return -1;
        }
        for (int g : opt.tg) {
            if (d <= g) {
                err = "depth " + std::to_string(d) + " must be greater than tg " + std::to_string(g);
                return -1;
            }
        }
        need = std::max(need, d);
    }
    for (int n : opt.batch) {
        if (n <= 0) {
            err = "--batch values must be positive";
            return -1;
        }
        need = std::max(need, opt.pp.front() + opt.tg.front());
    }
    for (int w : {opt.warmup, opt.reps}) {
        if (w < 0) {
            err = "--warmup/--reps must be >= 0";
            return -1;
        }
    }
    if (opt.reps < 1) {
        err = "--reps must be >= 1";
        return -1;
    }
    return need;
}

struct bench_run_info {
    std::string model_path;
    std::string layer_map;
    int ctx = 0;
    int max_slots = 0;
    size_t engram_ram_mb = 0;
    bool prefix_cache_override = false;
    int prefix_cache_value = -1;
};

// Run the benchmark cells and print either the JSON document (--json) or the
// human table on stdout.  Logs stay on stderr.  Returns 0 on success, 1 on a
// configuration/runtime error (JSON error object on stdout when json is set).
int run_bench(engine & e, const bench_options & opt, const bench_run_info & info);

} // namespace si
