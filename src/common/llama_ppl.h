#pragma once

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace si {
namespace llama_ppl {

struct protocol_plan {
    bool stride_mode = false;
    int user_ctx = 0;
    int eval_ctx = 0;
    int stride = 0;
    int first = 0;
    int count_per_chunk = 0;
    int n_chunk_max = 0;
    int n_chunk = 0;
    int chunks_limit = -1;
    int chunk_step = 0;
    bool add_bos = false;
    int bos_id = -1;
    int token_count = 0;
};

// llama-perplexity main() adjusts the context to user_ctx + stride/2 when
// --ppl-stride > 0; the v2 path uses that adjusted context as calc_chunk.
inline int adjusted_ctx(int user_ctx, int stride) {
    return stride > 0 ? user_ctx + stride / 2 : user_ctx;
}

// Pure selection/chunking plan for llama.cpp's perplexity v1 (stride == 0) and
// v2 (stride > 0) protocols.  Returns false with `err` for llama.cpp's error
// cases (not enough tokens for 2*ctx, invalid chunks/stride, zero scored rows).
inline bool make_plan(int token_count, int user_ctx, int stride, int chunks_limit, bool add_bos, int bos_id,
                      protocol_plan & out, std::string & err) {
    out = protocol_plan{};
    err.clear();
    if (user_ctx <= 0) {
        err = "context size must be > 0";
        return false;
    }
    if (stride < 0) {
        err = "stride must be >= 0";
        return false;
    }
    if (chunks_limit == 0 || chunks_limit < -1) {
        err = "chunks must be >= 1 or -1 (all)";
        return false;
    }
    if (add_bos && (bos_id < 0)) {
        err = "tokenizer metadata says add_bos but no valid BOS token id";
        return false;
    }
    out.user_ctx = user_ctx;
    out.stride = stride;
    out.stride_mode = stride > 0;
    out.chunks_limit = chunks_limit;
    out.add_bos = add_bos;
    out.bos_id = bos_id;
    out.token_count = token_count;

    if (stride <= 0) {
        out.eval_ctx = user_ctx;
        out.chunk_step = user_ctx;
        if (token_count < 2 * user_ctx) {
            err = "need at least " + std::to_string(2 * user_ctx) + " tokens for ctx " + std::to_string(user_ctx);
            return false;
        }
        out.first = user_ctx / 2;
        out.count_per_chunk = user_ctx - out.first - 1;
        if (out.count_per_chunk <= 0) {
            err = "ctx is too small to score any token";
            return false;
        }
        out.n_chunk_max = token_count / user_ctx;
    } else {
        out.eval_ctx = adjusted_ctx(user_ctx, stride);
        out.chunk_step = stride;
        if (token_count < 2 * out.eval_ctx) {
            err =
                "need at least " + std::to_string(2 * out.eval_ctx) + " tokens for ctx " + std::to_string(out.eval_ctx);
            return false;
        }
        if (token_count <= out.eval_ctx) {
            err = "not enough tokens for context size " + std::to_string(out.eval_ctx);
            return false;
        }
        if (stride >= out.eval_ctx) {
            err = "stride must be smaller than the evaluation context " + std::to_string(out.eval_ctx);
            return false;
        }
        out.first = out.eval_ctx - stride - 1;
        out.count_per_chunk = stride;
        out.n_chunk_max = (token_count - out.eval_ctx + stride - 1) / stride;
    }
    out.n_chunk = chunks_limit < 0 ? out.n_chunk_max : std::min(chunks_limit, out.n_chunk_max);
    if (out.n_chunk <= 0) {
        err = "no chunks to evaluate";
        return false;
    }
    return true;
}

inline int chunk_start(const protocol_plan & p, int chunk_index) {
    return chunk_index * p.chunk_step;
}

inline bool logit_row_selected(const protocol_plan & p, int j) {
    return j >= p.first && j < p.first + p.count_per_chunk;
}

// Forward tokens for chunk `chunk_index`.  v1 replaces position 0 with BOS when
// add_bos (llama.cpp); v2's llama.cpp branch runs the tokenized stream unchanged
// in the forward pass (its post-decode host replacement does not affect logits).
inline std::vector<int> chunk_input(const protocol_plan & p, const std::vector<int> & stream, int chunk_index) {
    const int start = chunk_start(p, chunk_index);
    std::vector<int> input(stream.begin() + start, stream.begin() + start + p.eval_ctx);
    if (!p.stride_mode && p.add_bos && p.bos_id >= 0 && !input.empty()) {
        input[0] = p.bos_id;
    }
    return input;
}

inline std::vector<int> prepend_stream_bos(std::vector<int> toks, bool add_bos, int bos_id) {
    if (add_bos && bos_id >= 0) {
        toks.insert(toks.begin(), bos_id);
    }
    return toks;
}

// llama.cpp common args `-f/--file` removes one trailing '\n' from the prompt
// text before tokenization; llama-perplexity uses that prompt.
inline void strip_llama_prompt_newline(std::string & text) {
    if (!text.empty() && text.back() == '\n') {
        text.pop_back();
    }
}

// llama.cpp v1 final estimate: ppl = exp(mean(v)), uncertainty = ppl *
// sqrt((mean(v^2) - mean(v)^2) / (count - 1)).
inline double ppl_uncertainty(double nll_sum, double nll2_sum, long long count) {
    if (count <= 1) {
        return 0.0;
    }
    const double mean = nll_sum / (double)count;
    const double second = nll2_sum / (double)count;
    const double var = second - mean * mean;
    if (!(var > 0.0)) {
        return 0.0;
    }
    const double ppl = std::exp(mean);
    return ppl * std::sqrt(var / (double)(count - 1));
}

} // namespace llama_ppl
} // namespace si
