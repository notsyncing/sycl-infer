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
    // "document" = existing paragraph/JSONL per-window scoring (default);
    // "llama-perplexity" = llama.cpp llama-perplexity v1/v2 protocol.
    std::string protocol = "document";
    int ppl_stride = 0;
    int chunks = -1;  // -1 = all chunks
    int user_ctx = 0; // user --ctx (before v2 stride adjustment)
    int ctx = 0;      // effective engine/scoring context window
};

// Score a corpus (plain text paragraphs or JSONL docs) and print JSON or a
// human table on stdout.  Returns 0 on success, 1 on error.
int run_perplexity(engine & e, const perplexity_options & opt, const std::string & model_path);

} // namespace si
