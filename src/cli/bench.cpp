#include "cli/bench.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <string>
#include <utility>
#include <vector>

#include "common/env.h"
#include "engine.h"
#include "json_util.h"
#include "response.h"

#ifndef SI_BENCH_GIT_REV
#define SI_BENCH_GIT_REV "0000001"
#endif
#ifndef SI_AOT_BUILD
#define SI_AOT_BUILD 0
#endif
#ifndef SI_BUILD_TYPE
#define SI_BUILD_TYPE "unknown"
#endif

extern char ** environ;

namespace si {

namespace {

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

const char * quant_name(uint32_t ft) {
    switch (ft) {
    case 0: return "F32";
    case 1: return "F16";
    case 2: return "Q4_0";
    case 3: return "Q4_1";
    case 7: return "Q8_0";
    case 8: return "Q5_0";
    case 9: return "Q5_1";
    case 10: return "Q2_K";
    case 11: return "Q3_K_S";
    case 12: return "Q3_K_M";
    case 13: return "Q3_K_L";
    case 14: return "Q4_K_S";
    case 15: return "Q4_K_M";
    case 16: return "Q5_K_S";
    case 17: return "Q5_K_M";
    case 18: return "Q6_K";
    case 19: return "IQ2_XXS";
    case 20: return "IQ2_XS";
    case 21: return "IQ3_XXS";
    case 22: return "IQ1_S";
    case 23: return "IQ4_NL";
    case 24: return "IQ3_S";
    case 25: return "IQ2_S";
    case 26: return "IQ4_XS";
    case 27: return "IQ1_M";
    case 28: return "BF16";
    case 29: return "Q4_0_4_4";
    case 30: return "Q4_0_4_8";
    case 31: return "Q4_0_8_8";
    case 32: return "TQ1_0";
    case 33: return "TQ2_0";
    case 36: return "IQ4_0";
    case 37: return "IQ4_1";
    default: return "file_type";
    }
}

std::string kv_type_name(const engine & e) {
    const char * k = kv_dtype_name(e.kv_k_);
    const char * v = kv_dtype_name(e.kv_v_);
    if (e.kv_k_ == e.kv_v_) {
        return k;
    }
    return std::string(k) + ":" + v;
}

std::string fnv_hex(const std::vector<int> & ids) {
    uint64_t h = 1469598103934665603ULL;
    for (int t : ids) {
        h ^= (uint64_t)(uint32_t)t;
        h *= 1099511628211ULL;
    }
    char b[32];
    snprintf(b, sizeof(b), "%016llx", (unsigned long long)h);
    return b;
}

std::vector<int> build_filler(const engine & e, int max_len) {
    static const char * kPassages[27] = {
        "A graphics processing unit executes a matrix multiplication by tiling it ",
        "into sub-blocks that fit in its on-chip memory. The arithmetic intensity of ",
        "a quantized neural network is the ratio of multiply-accumulates to bytes ",
        "moved, and on consumer hardware that ratio is usually below twenty. ",
        "Memory bandwidth therefore bounds the achievable rate long before the ",
        "arithmetic units saturate. Consider a four-bit weight store: each byte ",
        "carries two values, so a kernel reading weights once and reusing them ",
        "across many rows amortizes the transfer. ",
        "Attention adds a second stream. Every decode step reads the entire key ",
        "and value cache, which grows without bound as the context lengthens. ",
        "Splitting that scan across many small work groups exposes more memory ",
        "level parallelism, but only up to the occupancy the device allows. ",
        "Mixture of experts models route each token to a small subset of parameters, ",
        "so the weight traffic per token is proportional to the expert count ",
        "rather than to the total parameter count. ",
        "That is why a three-billion active parameter model can decode faster than ",
        "a dense model of the same total size: the router chooses, and the ",
        "hardware never touches what was not chosen. ",
        "The router itself is a small matrix multiplication whose output passes ",
        "through a softmax and a top-k selection, and whose cost grows with the ",
        "number of experts rather than with the width of the hidden state. ",
        "Quantization schemes differ in how they group values for a shared scale. ",
        "A group of thirty-two values sharing one scale admits a dot product that ",
        "a hardware integer multiplier can consume directly. ",
        "On an integrated graphics processor the same kernel behaves differently, ",
        "because the memory system is shared with the display and the cache ",
        "hierarchy is much smaller than a discrete card's. ",
    };
    std::vector<int> base;
    for (int i = 0; i < 27; i++) {
        for (int t : e.tk.encode(kPassages[i])) {
            base.push_back(t);
        }
    }
    if (base.empty()) {
        base.push_back(1);
    }
    std::vector<int> out;
    out.reserve((size_t)std::max(1, max_len));
    while ((int)out.size() < max_len) {
        for (int t : base) {
            if ((int)out.size() >= max_len) {
                break;
            }
            out.push_back(t);
        }
    }
    return out;
}

std::vector<int> build_normal_ids(const engine & e) {
    std::vector<int> ids;
    const int nv = e.tk.n_vocab;
    for (int i = 0; i < nv && (int)ids.size() < 8192; i++) {
        if (e.tk.token_type[(size_t)i] == 1 && !e.tk.token_text[(size_t)i].empty()) {
            ids.push_back(i);
        }
    }
    return ids;
}

std::vector<int> make_prompt(const std::vector<int> & filler, const std::vector<int> & normal_ids, int len, int nonce) {
    std::vector<int> p(filler.begin(), filler.begin() + len);
    if (nonce >= 0 && len > 0 && !normal_ids.empty()) {
        int id = normal_ids[(size_t)nonce % normal_ids.size()];
        if (id == p[0] && normal_ids.size() > 1) {
            id = normal_ids[((size_t)nonce + 1) % normal_ids.size()];
        }
        p[0] = id;
    }
    return p;
}

struct stats {
    double best = 0.0;
    double median = 0.0;
    double mean = 0.0;
    double worst = 0.0;
    std::vector<double> runs;
};

stats compute_stats(std::vector<double> runs) {
    stats s;
    s.runs = std::move(runs);
    if (s.runs.empty()) {
        return s;
    }
    std::vector<double> sorted = s.runs;
    std::sort(sorted.begin(), sorted.end());
    s.best = sorted.back();
    s.worst = sorted.front();
    const size_t n = sorted.size();
    s.median = (n % 2) ? sorted[n / 2] : 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]);
    double sum = 0.0;
    for (double v : s.runs) {
        sum += v;
    }
    s.mean = sum / (double)n;
    return s;
}

json stats_json(const stats & s) {
    return {{"best", s.best}, {"median", s.median}, {"mean", s.mean}, {"worst", s.worst}, {"runs", s.runs}};
}

struct active_seq {
    std::vector<int> blocks;
    int matched = 0;
    double prefill_s = 0.0;
    int prompt_len = 0;
};

active_seq prefill_sequence(engine & e, int slot, const std::vector<int> & prompt, int extra) {
    active_seq s;
    s.prompt_len = (int)prompt.size();
    s.matched = e.pc_admit(slot, prompt, s.blocks);
    if (s.matched == 0) {
        e.zero_slot(slot);
    }
    const int need = std::max(1, ((int)prompt.size() + extra + kBlockSize - 1) / kBlockSize);
    while ((int)s.blocks.size() < need) {
        const int b = e.alloc_block();
        if (b < 0) {
            for (int x : s.blocks) {
                e.free_block(x);
            }
            throw std::runtime_error("bench: out of KV blocks (try a larger --ctx or smaller cell)");
        }
        s.blocks.push_back(b);
    }
    e.set_table(slot, s.blocks);
    const double t0 = now_s();
    e.prefill_text(prompt, slot, (int)prompt.size() - s.matched, s.matched);
    e.prefill_flush();
    e.sync_all();
    s.prefill_s = now_s() - t0;
    e.pc_commit(slot, prompt, s.blocks, (int)prompt.size());
    return s;
}

void retire_sequence(engine & e, int slot, active_seq & s) {
    e.pc_retire(slot, s.blocks);
    s.blocks.clear();
}

int host_argmax(const float * logits, int n) {
    int am = 0;
    for (int i = 1; i < n; i++) {
        if (logits[i] > logits[am]) {
            am = i;
        }
    }
    return am;
}

json env_pf_json() {
    json j = json::object();
    if (!environ) {
        return j;
    }
    std::vector<std::pair<std::string, std::string>> rows;
    for (char ** p = environ; *p; p++) {
        const char * s = *p;
        if (strncmp(s, "PF_", 3) != 0) {
            continue;
        }
        const char * eq = strchr(s, '=');
        if (!eq) {
            continue;
        }
        rows.push_back({std::string(s, (size_t)(eq - s)), std::string(eq + 1)});
    }
    std::sort(rows.begin(), rows.end());
    for (const auto & kv : rows) {
        j[kv.first] = kv.second;
    }
    return j;
}

json gpu_memory_json(const engine & e) {
    json arr = json::array();
    for (const auto & d : e.device_memory()) {
        arr.push_back({{"index", d.index},
                       {"name", d.name},
                       {"total_bytes", d.total_vram_bytes},
                       {"free_bytes", d.free_vram_bytes},
                       {"driver_free_bytes", d.driver_free_vram_bytes},
                       {"used_bytes", d.used_bytes},
                       {"kv_bytes", d.kv_bytes}});
    }
    return arr;
}

json model_json(const engine & e, const bench_run_info & info) {
    json m = {{"path", info.model_path}};
    if (const std::string * name = e.m.gguf.get_str("general.name"); name && !name->empty()) {
        m["name"] = *name;
    }
    if (const std::string * arch = e.m.gguf.get_str("general.architecture"); arch) {
        m["architecture"] = *arch;
    }
    const uint32_t ft = e.m.gguf.get_u32("general.file_type", 0);
    m["file_type"] = ft;
    m["quant"] = quant_name(ft);
    if (const std::string * q = e.m.gguf.get_str("general.quantization_version"); q) {
        m["quantization_version"] = *q;
    }
    m["n_layer"] = e.m.hp.n_layer;
    m["n_embd"] = e.m.hp.n_embd;
    m["n_vocab"] = e.m.hp.n_vocab;
    return m;
}

json build_json(const bench_run_info & info) {
    return {{"git_rev", "b1-" SI_BENCH_GIT_REV},
            {"git_short", SI_BENCH_GIT_REV},
            {"build_type", SI_BUILD_TYPE},
            {"aot", (bool)(SI_AOT_BUILD != 0)}};
}

json base_doc(const engine & e, const bench_options & opt, const bench_run_info & info) {
    json doc = {{"schema", "sycl-infer-bench-v1"},
                {"command", "bench"},
                {"timestamp", (long long)time(nullptr)},
                {"model", model_json(e, info)},
                {"build", build_json(info)},
                {"config",
                 {{"ctx", e.max_seq},
                  {"max_slots", e.max_slots},
                  {"kv_type", kv_type_name(e)},
                  {"layer_map", info.layer_map},
                  {"engram_ram_mb", (long long)info.engram_ram_mb},
                  {"prefix_cache", e.pc_on()},
                  {"warmup", opt.warmup},
                  {"reps", opt.reps},
                  {"pp", opt.pp},
                  {"tg", opt.tg},
                  {"depths", opt.depths},
                  {"batch", opt.batch},
                  {"backend", e.cpu_mode ? "cpu" : "gpu"},
                  {"env", env_pf_json()}}},
                {"gpu_memory", gpu_memory_json(e)},
                {"prompt",
                 {{"source", "built-in deterministic 27-passage filler"},
                  {"first_token", "unique normal-vocab nonce per cold cell/rep; fixed per warm cell"}}},
                {"cells", json::array()}};
    return doc;
}

struct cell_row {
    json j;
    std::string mode;
    std::string kind;
    int n = 1;
    int depth = 0;
    int pp = 0;
    int tg = 0;
    double pp_best = 0.0, pp_med = 0.0;
    double tg_best = 0.0, tg_med = 0.0;
    double ms_per_tok = 0.0;
    int cached = 0;
    int prompt_tokens = 0;
};

json make_prefill_block(const std::vector<double> & secs, double tokens, int64_t matched_avg) {
    std::vector<double> tps;
    tps.reserve(secs.size());
    for (double s : secs) {
        if (s > 0.0) {
            tps.push_back(tokens / s);
        }
    }
    const stats st = compute_stats(tps);
    const double best_sec = st.best > 0.0 ? tokens / st.best : 0.0;
    json block = {{"tokens", tokens},
                  {"tok_per_s", st.best},
                  {"stats", stats_json(st)},
                  {"ms_per_token", best_sec > 0.0 ? best_sec * 1000.0 / tokens : 0.0}};
    if (matched_avg >= 0) {
        block["cached_tokens"] = matched_avg;
    }
    return block;
}

json make_decode_block(const std::vector<double> & secs, double tokens) {
    std::vector<double> tps;
    tps.reserve(secs.size());
    for (double s : secs) {
        if (s > 0.0) {
            tps.push_back(tokens / s);
        }
    }
    const stats st = compute_stats(tps);
    const double best_sec = st.best > 0.0 ? tokens / st.best : 0.0;
    return {{"tokens", tokens},
            {"tok_per_s", st.best},
            {"stats", stats_json(st)},
            {"ms_per_token", best_sec > 0.0 ? best_sec * 1000.0 / tokens : 0.0}};
}

cell_row run_pp_cell(engine & e, const std::vector<int> & filler, const std::vector<int> & normal_ids,
                     const bench_options & opt, int pp, bool warm, int & nonce_counter) {
    cell_row row;
    row.mode = "pp";
    row.kind = warm ? "warm" : "cold";
    row.n = 1;
    row.pp = pp;
    row.prompt_tokens = pp;
    std::vector<double> secs;
    int cached = 0;
    if (warm) {
        const int cell_nonce = nonce_counter++;
        const std::vector<int> prompt = make_prompt(filler, normal_ids, pp, cell_nonce);
        row.j["prompt_hash"] = fnv_hex(prompt);
        const int prime = std::max(1, opt.warmup);
        for (int w = 0; w < prime; w++) {
            active_seq s = prefill_sequence(e, 0, prompt, 0);
            cached = s.matched;
            retire_sequence(e, 0, s);
        }
        for (int r = 0; r < opt.reps; r++) {
            active_seq s = prefill_sequence(e, 0, prompt, 0);
            cached = s.matched;
            secs.push_back(s.prefill_s);
            retire_sequence(e, 0, s);
        }
    } else {
        for (int w = 0; w < opt.warmup; w++) {
            const std::vector<int> prompt = make_prompt(filler, normal_ids, pp, nonce_counter++);
            active_seq s = prefill_sequence(e, 0, prompt, 0);
            retire_sequence(e, 0, s);
        }
        for (int r = 0; r < opt.reps; r++) {
            const int n = nonce_counter++;
            const std::vector<int> prompt = make_prompt(filler, normal_ids, pp, n);
            if (r == 0) {
                row.j["prompt_hash"] = fnv_hex(prompt);
            }
            active_seq s = prefill_sequence(e, 0, prompt, 0);
            secs.push_back(s.prefill_s);
            cached = s.matched;
            retire_sequence(e, 0, s);
        }
    }
    row.cached = cached;
    std::vector<double> tps;
    for (double sec : secs) {
        if (sec > 0.0) {
            tps.push_back((double)pp / sec);
        }
    }
    const stats st = compute_stats(tps);
    row.pp_best = st.best;
    row.pp_med = st.median;
    row.ms_per_tok = st.best > 0.0 ? 1000.0 / st.best : 0.0;
    row.j["mode"] = "pp";
    row.j["kind"] = row.kind;
    row.j["n"] = 1;
    row.j["depth"] = 0;
    row.j["pp"] = pp;
    row.j["tg"] = 0;
    row.j["prompt_tokens"] = pp;
    row.j["gen_tokens"] = 0;
    row.j["prefix_cache"] = e.pc_on();
    row.j["cached_tokens"] = cached;
    row.j["suffix_tokens"] = pp - cached;
    row.j["tok_per_s"] = st.best;
    row.j["stats"] = stats_json(st);
    row.j["ms_per_token"] = row.ms_per_tok;
    row.j["prefill"] = {
        {"tokens", pp}, {"tok_per_s", st.best}, {"stats", stats_json(st)}, {"ms_per_token", row.ms_per_tok}};
    return row;
}

cell_row run_decode_cell(engine & e, const std::vector<int> & filler, const std::vector<int> & normal_ids,
                         const bench_options & opt, int depth, int tg, bool warm, int & nonce_counter) {
    cell_row row;
    row.mode = "decode";
    row.kind = warm ? "warm" : "cold";
    row.n = 1;
    row.depth = depth;
    row.tg = tg;
    const int prompt_len = depth - tg;
    if (prompt_len <= 0) {
        throw std::runtime_error("bench: depth " + std::to_string(depth) + " must be greater than tg "
                                 + std::to_string(tg));
    }
    row.pp = prompt_len;
    row.prompt_tokens = prompt_len;
    const int nvoc = e.m.hp.n_vocab;
    std::vector<float> lg((size_t)nvoc);
    std::vector<double> pp_secs, tg_secs;
    int cached = 0;
    int fixed_nonce = -2;
    if (warm) {
        fixed_nonce = nonce_counter++;
    }
    auto run_once = [&](int nonce, bool measured) {
        const std::vector<int> prompt = make_prompt(filler, normal_ids, prompt_len, nonce);
        if (measured && !row.j.contains("prompt_hash")) {
            row.j["prompt_hash"] = fnv_hex(prompt);
        }
        active_seq s = prefill_sequence(e, 0, prompt, tg);
        int32_t tok = 0, pos = (int32_t)prompt_len, slot = 0;
        e.fetch_logits(0, lg.data());
        tok = (int32_t)host_argmax(lg.data(), nvoc);
        const double t0 = now_s();
        for (int i = 0; i < tg; i++) {
            const int32_t pt = tok;
            const int32_t pp = pos;
            e.decode_batch(&pt, &pp, &slot, 1);
            e.sync_all();
            e.fetch_logits(0, lg.data());
            tok = (int32_t)host_argmax(lg.data(), nvoc);
            pos++;
        }
        const double dt = now_s() - t0;
        const double ps = s.prefill_s;
        const int matched = s.matched;
        retire_sequence(e, 0, s);
        return std::tuple<double, double, int>{ps, dt, matched};
    };
    if (warm) {
        const int prime = std::max(1, opt.warmup);
        for (int w = 0; w < prime; w++) {
            auto r = run_once(fixed_nonce, false);
            cached = std::get<2>(r);
        }
        for (int r = 0; r < opt.reps; r++) {
            auto res = run_once(fixed_nonce, true);
            pp_secs.push_back(std::get<0>(res));
            tg_secs.push_back(std::get<1>(res));
            cached = std::get<2>(res);
        }
    } else {
        for (int w = 0; w < opt.warmup; w++) {
            auto r = run_once(nonce_counter++, false);
            (void)r;
        }
        for (int r = 0; r < opt.reps; r++) {
            auto res = run_once(nonce_counter++, true);
            pp_secs.push_back(std::get<0>(res));
            tg_secs.push_back(std::get<1>(res));
            cached = std::get<2>(res);
        }
    }
    const json pblock = make_prefill_block(pp_secs, (double)prompt_len, cached);
    const json dblock = make_decode_block(tg_secs, (double)tg);
    const double pp_tok = pblock["tok_per_s"].get<double>();
    const double tg_tok = dblock["tok_per_s"].get<double>();
    row.pp_best = pp_tok;
    row.pp_med = pblock["stats"]["median"].get<double>();
    row.tg_best = tg_tok;
    row.tg_med = dblock["stats"]["median"].get<double>();
    row.ms_per_tok = dblock["ms_per_token"].get<double>();
    row.cached = cached;
    row.j["mode"] = "decode";
    row.j["kind"] = row.kind;
    row.j["n"] = 1;
    row.j["depth"] = depth;
    row.j["pp"] = prompt_len;
    row.j["tg"] = tg;
    row.j["prompt_tokens"] = prompt_len;
    row.j["gen_tokens"] = tg;
    row.j["prefix_cache"] = e.pc_on();
    row.j["cached_tokens"] = cached;
    row.j["suffix_tokens"] = prompt_len - cached;
    row.j["tok_per_s"] = tg_tok;
    row.j["prefill_tok_per_s"] = pp_tok;
    row.j["decode_tok_per_s"] = tg_tok;
    row.j["prefill"] = pblock;
    row.j["decode"] = dblock;
    row.j["ms_per_token"] = row.ms_per_tok;
    return row;
}

cell_row run_batch_cell(engine & e, const std::vector<int> & filler, const std::vector<int> & normal_ids,
                        const bench_options & opt, int N, bool warm, int & nonce_counter) {
    cell_row row;
    row.mode = "concurrency";
    row.kind = warm ? "warm" : "cold";
    row.n = N;
    row.depth = 0;
    const int prompt_len = opt.pp.empty() ? 512 : opt.pp.front();
    const int tg = opt.tg.empty() ? 128 : opt.tg.front();
    row.pp = prompt_len;
    row.tg = tg;
    row.prompt_tokens = prompt_len;
    if (N > e.max_slots) {
        throw std::runtime_error("bench: batch N=" + std::to_string(N) + " exceeds --max-slots "
                                 + std::to_string(e.max_slots));
    }
    if (N > kMaxB) {
        throw std::runtime_error("bench: batch N=" + std::to_string(N) + " exceeds the engine ceiling 32");
    }
    if (prompt_len + tg + 2 > e.max_seq) {
        throw std::runtime_error("bench: concurrency prompt+tg does not fit --ctx " + std::to_string(e.max_seq));
    }
    const int nvoc = e.m.hp.n_vocab;
    std::vector<float> lg((size_t)nvoc);
    std::vector<double> pp_secs, tg_secs;
    std::vector<int> matched_per_run;
    std::vector<int> fixed_nonces((size_t)N, -1);
    if (warm) {
        for (int r = 0; r < N; r++) {
            fixed_nonces[(size_t)r] = nonce_counter++;
        }
    }
    auto run_once = [&](const std::vector<int> & nonces, bool measure) {
        std::vector<active_seq> seqs((size_t)N);
        std::vector<int32_t> cur((size_t)N, 0);
        double pp_total = 0.0;
        int cached_total = 0;
        if (measure && !row.j.contains("prompt_hashes")) {
            json hs = json::array();
            for (int r = 0; r < N; r++) {
                hs.push_back(fnv_hex(make_prompt(filler, normal_ids, prompt_len, nonces[(size_t)r])));
            }
            row.j["prompt_hashes"] = std::move(hs);
        }
        for (int r = 0; r < N; r++) {
            const std::vector<int> prompt = make_prompt(filler, normal_ids, prompt_len, nonces[(size_t)r]);
            seqs[(size_t)r] = prefill_sequence(e, r, prompt, tg);
            pp_total += seqs[(size_t)r].prefill_s;
            cached_total += seqs[(size_t)r].matched;
            e.fetch_logits(0, lg.data());
            cur[(size_t)r] = host_argmax(lg.data(), nvoc);
        }
        std::vector<int32_t> toks((size_t)N), poss((size_t)N), slots((size_t)N);
        for (int r = 0; r < N; r++) {
            slots[(size_t)r] = r;
        }
        const double t0 = now_s();
        for (int step = 0; step < tg; step++) {
            for (int r = 0; r < N; r++) {
                toks[(size_t)r] = cur[(size_t)r];
                poss[(size_t)r] = (int32_t)(prompt_len + step);
            }
            e.decode_batch(toks.data(), poss.data(), slots.data(), N);
            e.sync_all();
            for (int r = 0; r < N; r++) {
                e.fetch_logits(r, lg.data());
                cur[(size_t)r] = host_argmax(lg.data(), nvoc);
            }
        }
        const double dt = now_s() - t0;
        for (int r = 0; r < N; r++) {
            retire_sequence(e, r, seqs[(size_t)r]);
        }
        if (measure) {
            pp_secs.push_back(pp_total);
            tg_secs.push_back(dt);
            matched_per_run.push_back(cached_total);
        }
    };
    if (warm) {
        const int prime = std::max(1, opt.warmup);
        for (int w = 0; w < prime; w++) {
            run_once(fixed_nonces, false);
        }
        for (int r = 0; r < opt.reps; r++) {
            run_once(fixed_nonces, true);
        }
    } else {
        for (int w = 0; w < opt.warmup; w++) {
            std::vector<int> ns((size_t)N);
            for (int r = 0; r < N; r++) {
                ns[(size_t)r] = nonce_counter++;
            }
            run_once(ns, false);
        }
        for (int r = 0; r < opt.reps; r++) {
            std::vector<int> ns((size_t)N);
            for (int j = 0; j < N; j++) {
                ns[(size_t)j] = nonce_counter++;
            }
            run_once(ns, true);
        }
    }
    const double pp_tokens = (double)N * (double)prompt_len;
    const double tg_tokens = (double)N * (double)tg;
    const json pblock_agg = make_prefill_block(pp_secs, pp_tokens, -1);
    const json dblock_agg = make_decode_block(tg_secs, tg_tokens);
    const double pp_agg = pblock_agg["tok_per_s"].get<double>();
    const double tg_agg = dblock_agg["tok_per_s"].get<double>();
    row.pp_best = pp_agg;
    row.pp_med = pblock_agg["stats"]["median"].get<double>();
    row.tg_best = tg_agg;
    row.tg_med = dblock_agg["stats"]["median"].get<double>();
    row.ms_per_tok = tg_agg > 0.0 ? 1000.0 / (tg_agg / (double)N) : 0.0;
    row.cached = matched_per_run.empty() ? 0 : matched_per_run.front();
    row.j["mode"] = "concurrency";
    row.j["kind"] = row.kind;
    row.j["n"] = N;
    row.j["depth"] = 0;
    row.j["pp"] = prompt_len;
    row.j["tg"] = tg;
    row.j["prompt_tokens"] = prompt_len;
    row.j["gen_tokens"] = tg;
    row.j["prefix_cache"] = e.pc_on();
    row.j["cached_tokens_total"] = row.cached;
    row.j["cached_tokens_per_stream"] = (double)row.cached / (double)N;
    row.j["suffix_tokens_per_stream"] = (double)prompt_len - (double)row.cached / (double)N;
    row.j["tok_per_s"] = tg_agg;
    row.j["prefill_aggregate"] = pblock_agg;
    row.j["prefill_per_stream"] = {{"tok_per_s", pp_agg / (double)N},
                                   {"stats",
                                    {{"best", pblock_agg["stats"]["best"].get<double>() / (double)N},
                                     {"median", pblock_agg["stats"]["median"].get<double>() / (double)N},
                                     {"mean", pblock_agg["stats"]["mean"].get<double>() / (double)N},
                                     {"worst", pblock_agg["stats"]["worst"].get<double>() / (double)N},
                                     {"runs", [&] {
                                          json a = json::array();
                                          for (double v : pblock_agg["stats"]["runs"]) {
                                              a.push_back(v / (double)N);
                                          }
                                          return a;
                                      }()}}}};
    row.j["decode_aggregate"] = dblock_agg;
    row.j["decode_per_stream"] = {{"tok_per_s", tg_agg / (double)N},
                                  {"stats",
                                   {{"best", dblock_agg["stats"]["best"].get<double>() / (double)N},
                                    {"median", dblock_agg["stats"]["median"].get<double>() / (double)N},
                                    {"mean", dblock_agg["stats"]["mean"].get<double>() / (double)N},
                                    {"worst", dblock_agg["stats"]["worst"].get<double>() / (double)N},
                                    {"runs", [&] {
                                         json a = json::array();
                                         for (double v : dblock_agg["stats"]["runs"]) {
                                             a.push_back(v / (double)N);
                                         }
                                         return a;
                                     }()}}}};
    row.j["decode_ms_per_step"] = tg_agg > 0.0 ? 1000.0 * (double)N / tg_agg : 0.0;
    row.j["ms_per_token_per_stream"] = row.ms_per_tok;
    return row;
}

void print_table(FILE * out, const json & doc, const std::vector<cell_row> & rows) {
    const json & m = doc["model"];
    const json & c = doc["config"];
    fprintf(out, "sycl-infer bench (schema %s)\n", doc["schema"].get<std::string>().c_str());
    fprintf(out, "model=%s arch=%s quant=%s n_layer=%d n_embd=%d n_vocab=%d\n", m.value("path", std::string()).c_str(),
            m.value("architecture", std::string("?")).c_str(), m.value("quant", std::string("?")).c_str(),
            m.value("n_layer", 0), m.value("n_embd", 0), m.value("n_vocab", 0));
    fprintf(out, "build=%s (%s, aot=%s) git=%s\n", doc["build"].value("build_type", std::string()).c_str(),
            c.value("backend", std::string()).c_str(), doc["build"]["aot"].get<bool>() ? "on" : "off",
            doc["build"].value("git_short", std::string()).c_str());
    fprintf(out, "ctx=%d max_slots=%d kv=%s layer_map=%s prefix_cache=%s engram_ram_mb=%lld warmup=%d reps=%d\n",
            c.value("ctx", 0), c.value("max_slots", 0), c.value("kv_type", std::string()).c_str(),
            c.value("layer_map", std::string()).c_str(), c["prefix_cache"].get<bool>() ? "on" : "off",
            c.value("engram_ram_mb", (long long)0), c.value("warmup", 0), c.value("reps", 0));
    fprintf(out, "\n");
    fprintf(out, "%-11s %-5s %4s %7s %7s %7s | %14s | %14s | %10s | %7s | %s\n", "mode", "kind", "n", "depth", "pp",
            "tg", "pp tok/s best/med", "tg tok/s best/med", "ms/tok", "cached", "prompt_tok");
    for (const cell_row & r : rows) {
        if (r.mode == "pp") {
            fprintf(out, "%-11s %-5s %4d %7d %7d %7d | %7.1f/%7.1f | %14s | %10.2f | %7d | %d\n", "pp", r.kind.c_str(),
                    r.n, r.depth, r.pp, r.tg, r.pp_best, r.pp_med, "-", r.ms_per_tok, r.cached, r.prompt_tokens);
        } else if (r.mode == "decode") {
            fprintf(out, "%-11s %-5s %4d %7d %7d %7d | %7.1f/%7.1f | %7.1f/%7.1f | %10.2f | %7d | %d\n", "decode",
                    r.kind.c_str(), r.n, r.depth, r.pp, r.tg, r.pp_best, r.pp_med, r.tg_best, r.tg_med, r.ms_per_tok,
                    r.cached, r.prompt_tokens);
        } else {
            fprintf(out, "%-11s %-5s %4d %7d %7d %7d | %7.1f/%7.1f | %7.1f/%7.1f | %10.2f | %7d | %d\n", "concurrency",
                    r.kind.c_str(), r.n, r.depth, r.pp, r.tg, r.pp_best, r.pp_med, r.tg_best, r.tg_med, r.ms_per_tok,
                    r.cached, r.prompt_tokens);
        }
    }
    fprintf(out, "\n(pp/tg columns are tok/s; concurrency rows are aggregate over N rows; ms/tok is per-stream; "
                 "statistic=best, median shown)\n");
    fprintf(out, "gpu_memory:\n");
    for (const json & d : doc["gpu_memory"]) {
        fprintf(out, "  gpu.%d %s total=%.0f MiB free=%.0f MiB used=%.0f MiB kv=%.0f MiB\n", d.value("index", 0),
                d.value("name", std::string()).c_str(), d.value("total_bytes", (uint64_t)0) / 1048576.0,
                d.value("free_bytes", (uint64_t)0) / 1048576.0, d.value("used_bytes", (uint64_t)0) / 1048576.0,
                d.value("kv_bytes", (uint64_t)0) / 1048576.0);
    }
}

} // namespace

int run_bench(engine & e, const bench_options & opt, const bench_run_info & info) {
    std::string err;
    const int required = bench_required_seq(opt, err);
    if (!err.empty()) {
        if (opt.json) {
            printf("%s\n", dump_json({{"schema", "sycl-infer-bench-v1"},
                                      {"error", {{"message", err}, {"type", "invalid_config"}}}})
                               .c_str());
        }
        si::logf("error: bench: %s\n", err.c_str());
        return 1;
    }
    auto fail = [&](const std::string & msg) {
        if (opt.json) {
            printf("%s\n", dump_json({{"schema", "sycl-infer-bench-v1"},
                                      {"error", {{"message", msg}, {"type", "unsupported_config"}}}})
                               .c_str());
            fflush(stdout);
        }
        si::logf("error: bench: %s\n", msg.c_str());
        return 1;
    };
    if (required > e.max_seq) {
        return fail("requested cells need sequence length " + std::to_string(required) + " but --ctx is "
                    + std::to_string(e.max_seq));
    }
    const int max_batch = *std::max_element(opt.batch.begin(), opt.batch.end());
    if (max_batch > e.max_slots) {
        return fail("batch N=" + std::to_string(max_batch) + " exceeds --max-slots " + std::to_string(e.max_slots));
    }
    if (max_batch > kMaxB) {
        return fail("batch N=" + std::to_string(max_batch) + " exceeds the engine ceiling " + std::to_string(kMaxB));
    }
    try {
        int max_len = 1;
        for (int v : opt.pp) {
            max_len = std::max(max_len, v);
        }
        for (int d : opt.depths) {
            max_len = std::max(max_len, d);
        }
        max_len = std::max(max_len, opt.pp.front() + opt.tg.front());
        const std::vector<int> filler = build_filler(e, max_len);
        const std::vector<int> normal_ids = build_normal_ids(e);
        int nonce_counter = 0;
        json doc = base_doc(e, opt, info);
        std::vector<cell_row> rows;
        for (int pp : opt.pp) {
            rows.push_back(run_pp_cell(e, filler, normal_ids, opt, pp, /*warm=*/false, nonce_counter));
            if (e.pc_on()) {
                rows.push_back(run_pp_cell(e, filler, normal_ids, opt, pp, /*warm=*/true, nonce_counter));
            }
        }
        for (int depth : opt.depths) {
            for (int tg : opt.tg) {
                rows.push_back(run_decode_cell(e, filler, normal_ids, opt, depth, tg, /*warm=*/false, nonce_counter));
                if (e.pc_on()) {
                    rows.push_back(
                        run_decode_cell(e, filler, normal_ids, opt, depth, tg, /*warm=*/true, nonce_counter));
                }
            }
        }
        for (int n : opt.batch) {
            if (n == 1 && opt.batch.size() == 1 && opt.pp == std::vector<int>{512} && opt.tg == std::vector<int>{128}) {
                // still emit a concurrency cell: the batch row is a required mode
            }
            rows.push_back(run_batch_cell(e, filler, normal_ids, opt, n, /*warm=*/false, nonce_counter));
            if (e.pc_on()) {
                rows.push_back(run_batch_cell(e, filler, normal_ids, opt, n, /*warm=*/true, nonce_counter));
            }
        }
        for (const cell_row & r : rows) {
            doc["cells"].push_back(r.j);
        }
        if (opt.json) {
            printf("%s\n", dump_json(doc).c_str());
            fflush(stdout);
        } else {
            print_table(stdout, doc, rows);
            fflush(stdout);
        }
        return 0;
    } catch (const std::exception & ex) {
        return fail(ex.what());
    }
}

} // namespace si
