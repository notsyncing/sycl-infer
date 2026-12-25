#include "engine.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace si {

namespace {

struct score_state_guard {
    engine & e;
    std::vector<int> & blocks;
    ~score_state_guard() {
        e.score_active_ = false;
        e.score_cb_ = nullptr;
        e.prefill_flush();
        for (int b : blocks) {
            e.free_block(b);
        }
    }
};

} // namespace

void engine::score_head_hidden(const float * hidden, int nrows, int base_pos) {
    if (!hidden || nrows <= 0) {
        return;
    }
    if (!score_cb_) {
        throw std::runtime_error("score_head_hidden: no scoring callback");
    }
    const int vocab = m.hp.n_vocab;
    const int n_embd = m.hp.n_embd;
    const int band = std::max(1, std::min(score_band_rows_ <= 0 ? 32 : score_band_rows_, 64));
    float * logits_dev = nullptr;
    float * logits_host = nullptr;
    if (band <= kMaxB) {
        logits_dev = d_logits;
        logits_host = h_logits;
    } else {
        if (d_score_logits_rows_ < band) {
            if (d_score_logits_) {
                sync_all();
                sycl::free(d_score_logits_, dev_queue(0));
                d_score_logits_ = nullptr;
            }
            if (h_score_logits_) {
                sycl::free(h_score_logits_, q);
                h_score_logits_ = nullptr;
            }
            d_score_logits_ = (float *)dev_alloc_on(0, (size_t)band * (size_t)vocab * sizeof(float));
            h_score_logits_ = sycl::malloc_host<float>((size_t)band * (size_t)vocab, q);
            d_score_logits_rows_ = band;
        }
        logits_dev = d_score_logits_;
        logits_host = h_score_logits_;
    }
    if (!logits_dev || !logits_host) {
        throw std::runtime_error("score: logits scratch allocation failed");
    }
    dnnl_gemm * D = cpu_mode ? nullptr : dnnl_for(0);
    const void * head_keys[2] = {m.output.data, wkey(0, m.output.data)};
    for (int b0 = 0; b0 < nrows; b0 += band) {
        const int n = std::min(band, nrows - b0);
        const float * x = hidden + (size_t)b0 * (size_t)n_embd;
        bool done = false;
        if (D) {
            for (int ki = 0; ki < 2 && !done; ki++) {
                const void * key = head_keys[ki];
                if (!key || (ki == 1 && key == head_keys[0])) {
                    continue;
                }
                const bool has_i8 = D->has_weight(key);
                const bool has_w4 = !has_i8 && D->has_weight_w4(key);
                if (!has_i8 && !has_w4) {
                    continue;
                }
                const act_view av =
                    D->quantize(x, nullptr, n_embd, 0, n, n_embd, /*do_split=*/has_w4, /*need_sums=*/has_i8);
                if (!av.valid()) {
                    continue;
                }
                if (D->gemm(av, key, nullptr, 1.0f, n, n_embd, logits_dev, vocab)) {
                    done = true;
                } else if (has_w4 && D->gemm_w4(av, key, nullptr, 1.0f, n, n_embd, logits_dev, vocab)) {
                    done = true;
                }
                if (done) {
                    D->sync();
                }
            }
        }
        if (!done) {
            const void * w = wptr(0, m.output.data);
            const int nsb = std::max(1, n_embd / 256);
            for (int r = 0; r < n; r++) {
                gemv_seg s{};
                s.w = w;
                s.type = m.output.type;
                s.K = n_embd;
                s.n_rows = vocab;
                s.x = x + (size_t)r * (size_t)n_embd;
                s.x_stride = n_embd;
                s.out = logits_dev + (size_t)r * (size_t)vocab;
                s.out_stride = vocab;
                s.alpha = 1.0f;
                q.memcpy(d_segs_aux, &s, sizeof(s)).wait();
                backend().gemv_group(s.type, d_segs_aux, 1, vocab, 1, nsb, 0);
            }
            backend().synchronize();
        }
        q.memcpy(logits_host, logits_dev, (size_t)n * (size_t)vocab * sizeof(float)).wait();
        score_cb_(base_pos + b0, n, logits_host, vocab);
    }
}

void engine::score_tokens(const std::vector<int> & tokens, int band_rows, const score_logits_fn & cb) {
    std::lock_guard<std::mutex> lk(mtx);
    if (tokens.empty()) {
        return;
    }
    if (!cb) {
        throw std::runtime_error("score_tokens: null callback");
    }
    const int n = (int)tokens.size();
    if (n > max_seq) {
        throw std::runtime_error("score_tokens: prompt length " + std::to_string(n) + " exceeds max_seq "
                                 + std::to_string(max_seq));
    }
    if (aops_ && !aops_->score_prefill) {
        throw std::runtime_error("scoring is not supported for this model's forward pass");
    }
    reset_single();
    std::vector<int> blocks;
    const int need = (n + kBlockSize - 1) / kBlockSize;
    if (need > max_blocks) {
        throw std::runtime_error("score_tokens: prompt does not fit the KV block table");
    }
    for (int i = 0; i < need; i++) {
        const int b = alloc_block();
        if (b < 0) {
            for (int x : blocks) {
                free_block(x);
            }
            throw std::runtime_error("score_tokens: out of KV blocks");
        }
        blocks.push_back(b);
    }
    set_table(0, blocks);
    score_active_ = true;
    score_band_rows_ = band_rows <= 0 ? 32 : std::min(64, band_rows);
    score_cb_ = cb;
    score_state_guard guard{*this, blocks};
    if (aops_ && aops_->score_prefill) {
        aops_->score_prefill(*this, tokens);
        prefill_flush();
        sync_all();
        return;
    }
    int pos = 0;
    while (pos < n) {
        const int rem = n - pos;
        const int fit = batched_prefill_fit(rem);
        int cnt = 0;
        if (fit >= 1 && fit <= rem) {
            prefill_batch(tokens, pos, fit, 0, pos);
            cnt = fit;
        } else {
            cnt = std::min(kMaxT, rem);
            prefill_chunk(tokens, pos, cnt, 0, /*with_head=*/false);
            sync_all();
        }
        score_head_hidden(d_xnorm, cnt, pos);
        pos += cnt;
    }
}

} // namespace si
