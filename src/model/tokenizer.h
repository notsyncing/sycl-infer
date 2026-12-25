#pragma once
#include <cstddef>
#include <functional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gguf.h"

struct pair_hash {
    size_t operator()(const std::pair<std::string, std::string> & p) const {
        return std::hash<std::string>()(p.first) * 1000003u ^ std::hash<std::string>()(p.second);
    }
};

struct tokenizer {
    std::vector<std::string> token_text; // raw text as stored in gguf
    std::vector<int> token_type;         // gguf token type
    std::unordered_map<std::string, int> token_to_id;
    std::unordered_map<std::pair<std::string, std::string>, int, pair_hash> bpe_rank;
    std::vector<int> special_ids; // sorted by text length desc
    // `tokenizer.ggml.pre`: the pre-tokenizer regex family.  Two models can
    // share one BPE vocabulary and still split text differently (DeepSeek's
    // `joyai-llm` vs Qwen's default), so this is an architecture/file fact, not
    // a constant.
    std::string pre;
    // GPT-4o style vocabularies are used with `ignore_merges`: a pre-token that
    // is already a complete token is emitted directly.  Inkling-2-Mini sets
    // tokenizer.ggml.pre = "inkling2" (llama.cpp's GPT4O family).
    bool ignore_merges = false;
    int n_vocab = 0;
    int eos_id = -1; // <|im_end|>
    int eot_id = -1; // <|endoftext|>
    int pad_id = -1;
    int bos_id = -1;
    bool add_bos = false;
    bool add_eos = false;
    int im_start_id = -1, im_end_id = -1, think_id = -1, endthink_id = -1;

    void load(const gguf_file & f);

    // Tokenize with optional special-token parsing and BOS handling
    std::vector<int> encode(const std::string & text, bool parse_special = true) const;

    // Decode id -> raw bytes
    std::string decode(const std::vector<int> & ids) const;
    std::string token_piece(int id) const;
};
