#include "cli/perplexity.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/env.h"
#include "common/score_math.h"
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

struct score_doc {
    int index = 0;
    std::string id;
    std::string category = "default";
    std::string text;
    std::vector<int> tokens;
    uint64_t bytes = 0;
};

struct ref_row {
    int doc = 0;
    std::string category;
    int position = 0;
    int token = -1;
    double logprob = 0.0;
    int top1 = -1;
    double top1_logprob = 0.0;
    double margin = 0.0;
    bool has_margin = false;
    std::vector<score::top_entry> topk;
};

struct ref_data {
    bool loaded = false;
    std::string path;
    uint64_t bytes = 0;
    long long scored = 0;
    double nll = 0.0;
    bool has_nll = false;
    double ppl = 0.0;
    double bpb = 0.0;
    bool has_meta_bytes = false;
    std::vector<ref_row> rows;
};

struct accum {
    long long documents = 0;
    uint64_t tokens = 0;
    uint64_t scored = 0;
    uint64_t bytes = 0;
    double nll = 0.0;
    double ppl() const {
        return score::ppl_from_nll(nll, (uint64_t)scored);
    }
    double bpb() const {
        return score::bpb_from_nll(nll, bytes);
    }
};

bool ends_with(const std::string & s, const std::string & suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

std::string read_text_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("cannot read corpus file '" + path + "'");
    }
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

void add_plain_docs(const std::string & path, const std::string & text, std::vector<score_doc> & docs) {
    std::string cur;
    int line_no = 0;
    size_t pos = 0;
    auto flush = [&]() {
        size_t a = 0, b = cur.size();
        while (b > a && (cur[b - 1] == '\n' || cur[b - 1] == '\r' || cur[b - 1] == ' ' || cur[b - 1] == '\t')) {
            b--;
        }
        while (a < b && (cur[a] == ' ' || cur[a] == '\t')) {
            a++;
        }
        if (b > a) {
            score_doc d;
            d.text = cur.substr(a, b - a);
            d.id = path + ":" + std::to_string(line_no);
            d.category = "default";
            docs.push_back(std::move(d));
        }
        cur.clear();
    };
    while (pos <= text.size()) {
        const size_t nl = text.find('\n', pos);
        const std::string line = (nl == std::string::npos) ? text.substr(pos) : text.substr(pos, nl - pos);
        line_no++;
        bool blank = true;
        for (char c : line) {
            if (c != ' ' && c != '\t' && c != '\r') {
                blank = false;
                break;
            }
        }
        if (blank) {
            flush();
        } else {
            if (!cur.empty()) {
                cur.push_back('\n');
            }
            cur += line;
        }
        if (nl == std::string::npos) {
            break;
        }
        pos = nl + 1;
    }
    flush();
}

void add_jsonl_docs(const std::string & path, const std::string & text, std::vector<score_doc> & docs) {
    std::string cur;
    size_t pos = 0;
    int line_no = 0;
    auto handle_line = [&]() {
        line_no++;
        if (cur.find_first_not_of(" \t\r") == std::string::npos) {
            cur.clear();
            return;
        }
        json j;
        try {
            j = json::parse(cur);
        } catch (const std::exception & ex) {
            throw std::runtime_error(path + ":" + std::to_string(line_no) + ": invalid JSON line: " + ex.what());
        }
        if (!j.is_object()) {
            throw std::runtime_error(path + ":" + std::to_string(line_no) + ": JSONL document must be an object");
        }
        std::string body;
        if (j.contains("text") && j["text"].is_string()) {
            body = j["text"].get<std::string>();
        } else if (j.contains("prompt") && j["prompt"].is_string()) {
            body = j["prompt"].get<std::string>();
        } else {
            throw std::runtime_error(path + ":" + std::to_string(line_no) + ": missing string 'text' field");
        }
        score_doc d;
        d.text = std::move(body);
        d.category = j.contains("category") && j["category"].is_string() ? j["category"].get<std::string>()
                                                                         : std::string("default");
        if (j.contains("id")) {
            if (j["id"].is_string()) {
                d.id = j["id"].get<std::string>();
            } else {
                d.id = j["id"].dump();
            }
        } else {
            d.id = path + ":" + std::to_string(line_no);
        }
        docs.push_back(std::move(d));
        cur.clear();
    };
    while (pos <= text.size()) {
        const size_t nl = text.find('\n', pos);
        cur = (nl == std::string::npos) ? text.substr(pos) : text.substr(pos, nl - pos);
        handle_line();
        if (nl == std::string::npos) {
            break;
        }
        pos = nl + 1;
    }
}

std::vector<score_doc> load_corpus(const std::vector<std::string> & files) {
    std::vector<score_doc> docs;
    if (files.empty()) {
        throw std::runtime_error("perplexity needs at least one --corpus <file>");
    }
    for (const std::string & path : files) {
        const std::string text = read_text_file(path);
        if (ends_with(path, ".jsonl") || ends_with(path, ".ndjson")) {
            add_jsonl_docs(path, text, docs);
        } else {
            add_plain_docs(path, text, docs);
        }
    }
    for (size_t i = 0; i < docs.size(); i++) {
        docs[i].index = (int)i;
    }
    if (docs.empty()) {
        throw std::runtime_error("corpus has no documents");
    }
    return docs;
}

ref_data load_reference(const std::string & path) {
    ref_data R;
    R.loaded = true;
    R.path = path;
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("cannot read reference dump '" + path + "'");
    }
    std::string line;
    int line_no = 0;
    while (std::getline(f, line)) {
        line_no++;
        if (line.find_first_not_of(" \t\r") == std::string::npos) {
            continue;
        }
        json j;
        try {
            j = json::parse(line);
        } catch (const std::exception & ex) {
            throw std::runtime_error(path + ":" + std::to_string(line_no) + ": invalid JSON: " + ex.what());
        }
        if (!j.is_object()) {
            throw std::runtime_error(path + ":" + std::to_string(line_no) + ": row must be an object");
        }
        const std::string type = j.value("type", std::string());
        if (type == "meta") {
            if (j.contains("total_bytes") && j["total_bytes"].is_number_unsigned()) {
                R.bytes = j["total_bytes"].get<uint64_t>();
                R.has_meta_bytes = true;
            } else if (j.contains("bytes") && j["bytes"].is_number_unsigned()) {
                R.bytes = j["bytes"].get<uint64_t>();
                R.has_meta_bytes = true;
            }
            if (j.contains("scored_tokens") && j["scored_tokens"].is_number_integer()) {
                R.scored = j["scored_tokens"].get<long long>();
            }
            if (j.contains("nll") && j["nll"].is_number()) {
                R.nll = j["nll"].get<double>();
                R.has_nll = true;
            }
            if (j.contains("ppl") && j["ppl"].is_number()) {
                R.ppl = j["ppl"].get<double>();
            }
            if (j.contains("bpb") && j["bpb"].is_number()) {
                R.bpb = j["bpb"].get<double>();
            }
            continue;
        }
        ref_row r;
        if (j.contains("doc") && j["doc"].is_number_integer()) {
            r.doc = j["doc"].get<int>();
        }
        if (j.contains("category") && j["category"].is_string()) {
            r.category = j["category"].get<std::string>();
        }
        if (j.contains("position") && j["position"].is_number_integer()) {
            r.position = j["position"].get<int>();
        } else if (j.contains("pos") && j["pos"].is_number_integer()) {
            r.position = j["pos"].get<int>();
        }
        if (!j.contains("token") || !j.contains("logprob") || (j.contains("token") && !j["token"].is_number_integer())
            || (j.contains("logprob") && !j["logprob"].is_number())) {
            throw std::runtime_error(path + ":" + std::to_string(line_no) + ": missing token/logprob row fields");
        }
        r.token = j["token"].get<int>();
        r.logprob = j["logprob"].get<double>();
        if (j.contains("top1") && j["top1"].is_number_integer()) {
            r.top1 = j["top1"].get<int>();
        }
        if (j.contains("top1_logprob") && j["top1_logprob"].is_number()) {
            r.top1_logprob = j["top1_logprob"].get<double>();
        }
        if (j.contains("margin") && j["margin"].is_number()) {
            r.margin = j["margin"].get<double>();
            r.has_margin = true;
        }
        if (j.contains("top2_logprob") && j["top2_logprob"].is_number() && !r.has_margin) {
            r.margin = r.top1_logprob - j["top2_logprob"].get<double>();
            r.has_margin = true;
        }
        if (j.contains("topk") && j["topk"].is_array()) {
            for (const json & e : j["topk"]) {
                if (!e.is_object() || !e.contains("id") || !e.contains("logprob")) {
                    continue;
                }
                r.topk.push_back({e["id"].get<int>(), e["logprob"].get<double>()});
            }
        }
        if (!r.has_margin && r.topk.size() >= 2) {
            r.margin = r.topk[0].logprob - r.topk[1].logprob;
            r.has_margin = true;
        }
        if (r.top1 < 0 && !r.topk.empty()) {
            r.top1 = r.topk[0].id;
        }
        R.rows.push_back(std::move(r));
    }
    if (R.rows.empty() && !R.has_nll) {
        throw std::runtime_error("reference dump '" + path + "' has no position rows");
    }
    return R;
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

const char * quant_name(uint32_t ft) {
    switch (ft) {
    case 0: return "F32";
    case 1: return "F16";
    case 2: return "Q4_0";
    case 7: return "Q8_0";
    case 8: return "Q5_0";
    case 10: return "Q2_K";
    case 14: return "Q4_K_S";
    case 15: return "Q4_K_M";
    case 16: return "Q5_K_S";
    case 17: return "Q5_K_M";
    case 18: return "Q6_K";
    case 23: return "IQ4_NL";
    case 26: return "IQ4_XS";
    case 28: return "BF16";
    default: return "file_type";
    }
}

json model_json(const engine & e, const std::string & path) {
    json m = {{"path", path}};
    if (const std::string * name = e.m.gguf.get_str("general.name"); name && !name->empty()) {
        m["name"] = *name;
    }
    if (const std::string * arch = e.m.gguf.get_str("general.architecture"); arch) {
        m["architecture"] = *arch;
    }
    const uint32_t ft = e.m.gguf.get_u32("general.file_type", 0);
    m["file_type"] = ft;
    m["quant"] = quant_name(ft);
    m["n_layer"] = e.m.hp.n_layer;
    m["n_embd"] = e.m.hp.n_embd;
    m["n_vocab"] = e.m.hp.n_vocab;
    return m;
}

json build_json() {
    return {{"git_rev", "b1-" SI_BENCH_GIT_REV},
            {"git_short", SI_BENCH_GIT_REV},
            {"build_type", SI_BUILD_TYPE},
            {"aot", (bool)(SI_AOT_BUILD != 0)}};
}

json topk_json(const std::vector<score::top_entry> & top) {
    json a = json::array();
    for (const score::top_entry & e : top) {
        a.push_back({{"id", e.id}, {"logprob", e.logprob}});
    }
    return a;
}

void print_table(FILE * out, const json & doc) {
    const json & o = doc["overall"];
    const json & c = doc["config"];
    fprintf(out, "sycl-infer perplexity (schema %s)\n", doc["schema"].get<std::string>().c_str());
    const json & m = doc["model"];
    fprintf(out, "model=%s arch=%s quant=%s ctx=%d window=%d chunk_rows=%d topk=%d max_tokens=%d\n",
            m.value("path", std::string()).c_str(), m.value("architecture", std::string("?")).c_str(),
            m.value("quant", std::string("?")).c_str(), c.value("ctx", 0), c.value("window", 0),
            c.value("chunk_rows", 0), c.value("topk", 0), c.value("max_tokens", 0));
    fprintf(out, "overall: documents=%lld tokens=%lld scored_tokens=%lld bytes=%lld nll=%.6f ppl=%.6f bpb=%.6f\n",
            o.value("documents", (long long)0), o.value("tokens", (long long)0), o.value("scored_tokens", (long long)0),
            o.value("bytes", (long long)0), o.value("nll", 0.0), o.value("ppl", 0.0), o.value("bpb", 0.0));
    fprintf(out, "\n%-24s %6s %9s %9s %6s %12s %12s %12s\n", "category", "docs", "tokens", "scored", "bytes", "nll",
            "ppl", "bpb");
    for (const json & g : doc["categories"]) {
        fprintf(out, "%-24s %6d %9lld %9lld %6lld %12.4f %12.4f %12.6f\n", g.value("category", std::string()).c_str(),
                g.value("documents", 0), g.value("tokens", (long long)0), g.value("scored_tokens", (long long)0),
                g.value("bytes", (long long)0), g.value("nll", 0.0), g.value("ppl", 0.0), g.value("bpb", 0.0));
    }
    fprintf(out, "\n%-4s %-30s %-16s %8s %8s %12s %12s %12s\n", "doc", "id", "category", "tokens", "scored", "nll",
            "ppl", "bpb");
    for (const json & d : doc["documents"]) {
        fprintf(out, "%-4d %-30.30s %-16.16s %8lld %8lld %12.4f %12.4f %12.6f\n", d.value("index", 0),
                d.value("id", std::string()).c_str(), d.value("category", std::string()).c_str(),
                d.value("tokens", (long long)0), d.value("scored_tokens", (long long)0), d.value("nll", 0.0),
                d.value("ppl", 0.0), d.value("bpb", 0.0));
    }
    if (doc.contains("reference") && !doc["reference"].is_null()) {
        const json & r = doc["reference"];
        fprintf(out, "\nreference: %s\n", r.value("path", std::string()).c_str());
        fprintf(out, "  matched=%lld token_mismatch=%lld top1_agreement=%.6f flips=%lld (near=%lld confident=%lld)\n",
                r.value("matched", (long long)0), r.value("token_mismatch", (long long)0),
                r.value("top1_agreement", 0.0), r.value("flips", (long long)0), r.value("flips_near_tie", (long long)0),
                r.value("flips_confident", (long long)0));
        fprintf(out, "  mean|dlogp|=%.6g max|dlogp|=%.6g mean_dlogp=%.6g\n", r.value("mean_abs_dlogp", 0.0),
                r.value("max_abs_dlogp", 0.0), r.value("mean_dlogp", 0.0));
        fprintf(out, "  nll_delta=%.6g ppl_delta=%.6g bpb_delta=%.6g\n", r.value("nll_delta", 0.0),
                r.value("ppl_delta", 0.0), r.value("bpb_delta", 0.0));
        if (!r["topk_kl"].is_null()) {
            fprintf(out, "  topk KL mean=%.6g max=%.6g  JS mean=%.6g max=%.6g (positions=%lld)\n",
                    r["topk_kl"].value("mean", 0.0), r["topk_kl"].value("max", 0.0), r["topk_js"].value("mean", 0.0),
                    r["topk_js"].value("max", 0.0), r["topk_kl"].value("positions", (long long)0));
        } else {
            fprintf(out, "  topk KL/JS: unavailable (reference has no top-k rows)\n");
        }
        if (r["first_divergence"].is_null()) {
            fprintf(out, "  first_divergence: none\n");
        } else {
            const json & f = r["first_divergence"];
            fprintf(out, "  first_divergence: doc=%d position=%d ref_top1=%d candidate_top1=%d\n", f.value("doc", 0),
                    f.value("position", 0), f.value("reference_top1", -1), f.value("candidate_top1", -1));
        }
    }
}

struct cmp_accum {
    long long matched = 0;
    long long token_mismatch = 0;
    long long top1_agree = 0;
    long long flips = 0;
    long long flips_near = 0;
    long long flips_conf = 0;
    long long near_positions = 0;
    long long conf_positions = 0;
    double sum_abs = 0.0;
    double sum_signed = 0.0;
    double max_abs = 0.0;
    double kl_sum = 0.0;
    double kl_max = 0.0;
    double js_sum = 0.0;
    double js_max = 0.0;
    long long kl_positions = 0;
    bool have_div = false;
    int div_doc = 0;
    int div_pos = 0;
    int div_ref_top1 = -1;
    int div_cand_top1 = -1;
    long long ref_nll_rows = 0;
    double ref_nll = 0.0;
};

} // namespace

int run_perplexity(engine & e, const perplexity_options & opt, const std::string & model_path) {
    auto fail = [&](const std::string & msg) {
        if (opt.json) {
            printf("%s\n", dump_json({{"schema", "sycl-infer-score-v1"},
                                      {"command", "perplexity"},
                                      {"error", {{"message", msg}, {"type", "invalid_config"}}}})
                               .c_str());
            fflush(stdout);
        }
        si::logf("error: perplexity: %s\n", msg.c_str());
        return 1;
    };
    try {
        if (opt.corpora.empty()) {
            return fail("at least one --corpus <file> is required");
        }
        if (opt.chunk_rows < 1 || opt.chunk_rows > 64) {
            return fail("--chunk-rows (LM-head band rows) must be between 1 and 64");
        }
        if (opt.topk < 0 || opt.topk > 64) {
            return fail("--topk must be between 0 and 64");
        }
        if (opt.max_tokens < 0) {
            return fail("--max-tokens must be >= 0");
        }
        if (!opt.dump_logp.empty() && !opt.dump_topk.empty() && opt.dump_logp == opt.dump_topk) {
            return fail("--dump-logp and --dump-topk must be different files");
        }
        ref_data ref;
        if (!opt.reference.empty()) {
            ref = load_reference(opt.reference);
        }
        std::vector<score_doc> docs = load_corpus(opt.corpora);
        const int ctx = e.max_seq;
        for (score_doc & d : docs) {
            d.tokens = e.tk.encode(d.text, /*parse_special=*/true);
            if (opt.max_tokens > 0 && (int)d.tokens.size() > opt.max_tokens) {
                d.tokens.resize((size_t)opt.max_tokens);
                uint64_t b = 0;
                for (int id : d.tokens) {
                    b += e.tk.token_piece(id).size();
                }
                d.bytes = b;
            } else {
                d.bytes = d.text.size();
            }
        }
        std::ofstream flog, ftop;
        auto open_dump = [](std::ofstream & f, const std::string & path) {
            if (path.empty()) {
                return;
            }
            f.open(path, std::ios::binary | std::ios::trunc);
            if (!f) {
                throw std::runtime_error("cannot open dump file '" + path + "'");
            }
        };
        open_dump(flog, opt.dump_logp);
        open_dump(ftop, opt.dump_topk);
        auto write_dump_line = [&](const json & j) {
            if (!j.is_null()) {
                const std::string line = dump_json(j) + "\n";
                if (flog.is_open()) {
                    flog << line;
                }
                if (ftop.is_open()) {
                    ftop << line;
                }
            }
        };
        json initial_meta = {{"schema", "sycl-infer-score-v1"},
                             {"type", "meta"},
                             {"final", false},
                             {"command", "perplexity"},
                             {"timestamp", (long long)time(nullptr)},
                             {"model", model_json(e, model_path)},
                             {"build", build_json()},
                             {"ctx", ctx},
                             {"window", ctx},
                             {"chunk_rows", opt.chunk_rows},
                             {"topk", opt.topk},
                             {"max_tokens", opt.max_tokens},
                             {"corpus", opt.corpora},
                             {"documents", (int)docs.size()}};
        write_dump_line(initial_meta);

        cmp_accum cmp;
        size_t ref_cursor = 0;
        accum overall;
        std::map<std::string, accum> cat_acc;
        json doc_rows = json::array();
        std::vector<json> dump_rows_per_doc;
        for (score_doc & d : docs) {
            accum da;
            da.documents = 1;
            da.tokens = d.tokens.size();
            da.bytes = d.bytes;
            const int n = (int)d.tokens.size();
            if (n > 0) {
                const std::vector<score::window_span> wins = score::split_windows(n, ctx);
                for (size_t wi = 0; wi < wins.size(); wi++) {
                    const int start = wins[wi].start;
                    const int len = wins[wi].len;
                    std::vector<int> wtokens(d.tokens.begin() + start, d.tokens.begin() + start + len);
                    e.score_tokens(wtokens, opt.chunk_rows, [&](int pos0, int nrows, const float * logits, int vocab) {
                        for (int r = 0; r < nrows; r++) {
                            const int p = pos0 + r;
                            if (p + 1 >= len) {
                                continue;
                            }
                            const int target = wtokens[(size_t)p + 1];
                            const int abs_pos = start + p + 1;
                            const score::row_stats st =
                                score::analyze_row(logits + (size_t)r * (size_t)vocab, vocab, target, opt.topk);
                            if (!std::isfinite(st.target_logprob)) {
                                throw std::runtime_error("perplexity: non-finite logprob at doc "
                                                         + std::to_string(d.index) + " position "
                                                         + std::to_string(abs_pos));
                            }
                            da.scored++;
                            da.nll += -st.target_logprob;
                            json row = {{"schema", "sycl-infer-score-v1"},
                                        {"type", "position"},
                                        {"doc", d.index},
                                        {"id", d.id},
                                        {"category", d.category},
                                        {"window", (int)wi},
                                        {"position", abs_pos},
                                        {"token", target},
                                        {"logprob", st.target_logprob},
                                        {"top1", st.top1},
                                        {"top1_logprob", st.top1_logprob},
                                        {"top2_logprob", st.top2_logprob},
                                        {"margin", st.margin},
                                        {"topk", topk_json(st.topk)}};
                            write_dump_line(row);
                            if (ref.loaded) {
                                if (ref_cursor >= ref.rows.size()) {
                                    cmp.token_mismatch++;
                                    continue;
                                }
                                ref_row & rr = ref.rows[ref_cursor++];
                                cmp.matched++;
                                if (rr.token != target) {
                                    cmp.token_mismatch++;
                                }
                                const double dlogp = st.target_logprob - rr.logprob;
                                cmp.sum_abs += std::fabs(dlogp);
                                cmp.sum_signed += dlogp;
                                cmp.max_abs = std::max(cmp.max_abs, std::fabs(dlogp));
                                if (rr.top1 < 0) {
                                    rr.top1 = rr.topk.empty() ? -1 : rr.topk[0].id;
                                }
                                const bool flipped = st.top1 != rr.top1;
                                if (!flipped) {
                                    cmp.top1_agree++;
                                } else {
                                    cmp.flips++;
                                    if (rr.has_margin && score::is_near_tie_margin(rr.margin)) {
                                        cmp.flips_near++;
                                    } else {
                                        cmp.flips_conf++;
                                    }
                                    if (!cmp.have_div) {
                                        cmp.have_div = true;
                                        cmp.div_doc = d.index;
                                        cmp.div_pos = abs_pos;
                                        cmp.div_ref_top1 = rr.top1;
                                        cmp.div_cand_top1 = st.top1;
                                    }
                                }
                                if (rr.has_margin) {
                                    if (score::is_near_tie_margin(rr.margin)) {
                                        cmp.near_positions++;
                                    } else {
                                        cmp.conf_positions++;
                                    }
                                }
                                if (!rr.topk.empty() && !st.topk.empty()) {
                                    double kl = 0.0, js = 0.0;
                                    if (score::topk_kl_js(st.topk, rr.topk, kl, js)) {
                                        cmp.kl_sum += kl;
                                        cmp.kl_max = std::max(cmp.kl_max, kl);
                                        cmp.js_sum += js;
                                        cmp.js_max = std::max(cmp.js_max, js);
                                        cmp.kl_positions++;
                                    }
                                }
                                cmp.ref_nll += -rr.logprob;
                                cmp.ref_nll_rows++;
                            }
                        }
                    });
                }
            }
            cat_acc[d.category].documents++;
            cat_acc[d.category].tokens += da.tokens;
            cat_acc[d.category].scored += da.scored;
            cat_acc[d.category].bytes += da.bytes;
            cat_acc[d.category].nll += da.nll;
            overall.documents++;
            overall.tokens += da.tokens;
            overall.scored += da.scored;
            overall.bytes += da.bytes;
            overall.nll += da.nll;
            doc_rows.push_back({{"index", d.index},
                                {"id", d.id},
                                {"category", d.category},
                                {"tokens", (long long)da.tokens},
                                {"scored_tokens", (long long)da.scored},
                                {"bytes", (long long)da.bytes},
                                {"nll", da.nll},
                                {"ppl", da.ppl()},
                                {"bpb", da.bpb()}});
        }
        if (overall.scored == 0) {
            throw std::runtime_error("perplexity: corpus produced no scored tokens");
        }
        json cat_rows = json::array();
        for (const auto & kv : cat_acc) {
            const accum & a = kv.second;
            cat_rows.push_back({{"category", kv.first},
                                {"documents", (long long)a.documents},
                                {"tokens", (long long)a.tokens},
                                {"scored_tokens", (long long)a.scored},
                                {"bytes", (long long)a.bytes},
                                {"nll", a.nll},
                                {"ppl", a.ppl()},
                                {"bpb", a.bpb()}});
        }
        json final_meta = {{"schema", "sycl-infer-score-v1"},
                           {"type", "meta"},
                           {"final", true},
                           {"command", "perplexity"},
                           {"timestamp", (long long)time(nullptr)},
                           {"model", model_json(e, model_path)},
                           {"build", build_json()},
                           {"ctx", ctx},
                           {"window", ctx},
                           {"chunk_rows", opt.chunk_rows},
                           {"topk", opt.topk},
                           {"max_tokens", opt.max_tokens},
                           {"documents", (long long)overall.documents},
                           {"tokens", (long long)overall.tokens},
                           {"scored_tokens", (long long)overall.scored},
                           {"nll", overall.nll},
                           {"ppl", overall.ppl()},
                           {"bpb", overall.bpb()}};
        if (!opt.corpora.empty()) {
            final_meta["corpus_files"] = opt.corpora;
        }
        if (opt.max_tokens > 0) {
            final_meta["bytes"] = (long long)overall.bytes;
        }
        final_meta["total_bytes"] = (long long)overall.bytes;
        write_dump_line(final_meta);
        if (flog.is_open()) {
            flog.close();
        }
        if (ftop.is_open()) {
            ftop.close();
        }

        json ref_json = nullptr;
        if (ref.loaded) {
            long long unused = (long long)(ref.rows.size() - std::min(ref.rows.size(), ref_cursor));
            const double ref_nll = cmp.ref_nll_rows > 0 ? cmp.ref_nll : ref.nll;
            const long long ref_scored = cmp.ref_nll_rows > 0 ? cmp.ref_nll_rows : ref.scored;
            const double cand_nll = overall.nll;
            const double ref_ppl = ref_scored > 0 ? score::ppl_from_nll(ref_nll, (uint64_t)ref_scored) : 0.0;
            const uint64_t ref_bytes = ref.has_meta_bytes ? ref.bytes : overall.bytes;
            const double ref_bpb = score::bpb_from_nll(ref_nll, ref_bytes);
            const double cand_bpb = overall.bpb();
            const double matched_d = cmp.matched > 0 ? (double)cmp.matched : 1.0;
            json j = {
                {"path", ref.path},
                {"matched", cmp.matched},
                {"token_mismatch", cmp.token_mismatch},
                {"reference_unused_rows", unused},
                {"mean_abs_dlogp", cmp.matched ? cmp.sum_abs / matched_d : 0.0},
                {"max_abs_dlogp", cmp.max_abs},
                {"mean_dlogp", cmp.matched ? cmp.sum_signed / matched_d : 0.0},
                {"top1_agreement", cmp.matched ? (double)cmp.top1_agree / matched_d : 0.0},
                {"flips", cmp.flips},
                {"flips_near_tie", cmp.flips_near},
                {"flips_confident", cmp.flips_conf},
                {"near_tie_positions", cmp.near_positions},
                {"confident_positions", cmp.conf_positions},
                {"near_tie_flip_rate", cmp.near_positions ? (double)cmp.flips_near / (double)cmp.near_positions : 0.0},
                {"confident_flip_rate", cmp.conf_positions ? (double)cmp.flips_conf / (double)cmp.conf_positions : 0.0},
                {"candidate",
                 {{"nll", cand_nll},
                  {"ppl", overall.ppl()},
                  {"bpb", cand_bpb},
                  {"scored_tokens", (long long)overall.scored},
                  {"bytes", (long long)overall.bytes}}},
                {"reference",
                 {{"nll", ref_nll},
                  {"ppl", ref_ppl},
                  {"bpb", ref_bpb},
                  {"scored_tokens", ref_scored},
                  {"bytes", (long long)ref_bytes}}}};
            j["nll_delta"] = cand_nll - ref_nll;
            j["ppl_delta"] = overall.ppl() - ref_ppl;
            j["bpb_delta"] = cand_bpb - ref_bpb;
            if (ref.has_meta_bytes && ref.bytes != overall.bytes) {
                j["bytes_mismatch"] = true;
            }
            if (cmp.kl_positions > 0) {
                j["topk_kl"] = {{"mean", cmp.kl_sum / (double)cmp.kl_positions},
                                {"max", cmp.kl_max},
                                {"positions", cmp.kl_positions}};
                j["topk_js"] = {{"mean", cmp.js_sum / (double)cmp.kl_positions},
                                {"max", cmp.js_max},
                                {"positions", cmp.kl_positions}};
            } else {
                j["topk_kl"] = nullptr;
                j["topk_js"] = nullptr;
            }
            if (cmp.have_div) {
                j["first_divergence"] = {{"doc", cmp.div_doc},
                                         {"position", cmp.div_pos},
                                         {"reference_top1", cmp.div_ref_top1},
                                         {"candidate_top1", cmp.div_cand_top1}};
            } else {
                j["first_divergence"] = nullptr;
            }
            ref_json = std::move(j);
        }
        json doc = {{"schema", "sycl-infer-score-v1"},
                    {"command", "perplexity"},
                    {"timestamp", (long long)time(nullptr)},
                    {"model", model_json(e, model_path)},
                    {"build", build_json()},
                    {"config",
                     {{"ctx", ctx},
                      {"window", ctx},
                      {"chunk_rows", opt.chunk_rows},
                      {"topk", opt.topk},
                      {"max_tokens", opt.max_tokens},
                      {"bos_rule", "no automatic BOS; the first token of every window is context-only and unscored"},
                      {"window_rule", "non-overlapping ctx-token windows; fresh engine state reset per window"},
                      {"env", env_pf_json()}}},
                    {"corpus",
                     {{"files", opt.corpora},
                      {"documents", (long long)overall.documents},
                      {"tokens", (long long)overall.tokens},
                      {"scored_tokens", (long long)overall.scored},
                      {"bytes", (long long)overall.bytes}}},
                    {"overall",
                     {{"documents", (long long)overall.documents},
                      {"tokens", (long long)overall.tokens},
                      {"scored_tokens", (long long)overall.scored},
                      {"bytes", (long long)overall.bytes},
                      {"nll", overall.nll},
                      {"ppl", overall.ppl()},
                      {"bpb", overall.bpb()}}},
                    {"documents", doc_rows},
                    {"categories", cat_rows},
                    {"dumps",
                     {{"logp", opt.dump_logp.empty() ? json(nullptr) : json(opt.dump_logp)},
                      {"topk", opt.dump_topk.empty() ? json(nullptr) : json(opt.dump_topk)},
                      {"topk_n", opt.topk}}},
                    {"reference", ref_json}};
        if (opt.json) {
            printf("%s\n", dump_json(doc).c_str());
            fflush(stdout);
        } else {
            print_table(stdout, doc);
            fflush(stdout);
        }
        return 0;
    } catch (const std::exception & ex) {
        return fail(ex.what());
    }
}

} // namespace si
