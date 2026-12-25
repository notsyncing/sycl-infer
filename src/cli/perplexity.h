#pragma once

#include <string>
#include <vector>

namespace si {

struct engine;

struct perplexity_options {
    bool json = false;
    std::vector<std::string> corpora;
    int chunk_rows = 32;
    int topk = 20;
    int max_tokens = 0; // 0 = unlimited; >0 truncates each document
    std::string dump_logp;
    std::string dump_topk;
    std::string reference;
};

// Score a corpus (plain text paragraphs or JSONL docs) and print JSON or a
// human table on stdout.  Returns 0 on success, 1 on error.
int run_perplexity(engine & e, const perplexity_options & opt, const std::string & model_path);

} // namespace si
