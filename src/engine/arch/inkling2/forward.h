#pragma once
// Inkling-2-Mini's model-owned forward entry points.  The host forward is the
// oracle; the GPU forward reuses the same visit order and math.
#include "engine.h"

namespace si {

std::vector<int> inkling2_generate(model & m, tokenizer & tk, const std::vector<int> & prompt, const mm_prompt * mm,
                                   const gen_params & gp, const std::function<bool(int)> & cb,
                                   std::vector<float> * first_logits = nullptr, size_t * cached_tokens = nullptr,
                                   inkling2_cache * cache = nullptr);

inkling2_gpu_state * inkling2_gpu_create(engine & e);
void inkling2_gpu_destroy(inkling2_gpu_state * st);
std::vector<int> inkling2_gpu_generate(model & m, tokenizer & tk, const std::vector<int> & prompt, const mm_prompt * mm,
                                      const gen_params & gp, const std::function<bool(int)> & cb,
                                      std::vector<float> * first_logits, size_t * cached_tokens,
                                      inkling2_gpu_state & st, inkling2_cache * cache = nullptr);

// Batched decode: n_rows independent sequences, one token each, in one forward.
// tokens/poss/slots are host arrays [n_rows]; per-row logits land in the
// engine's d_logits ([n_rows][vocab]) and are fetched with engine::fetch_logits.
void inkling2_gpu_decode_batch(inkling2_gpu_state & st, const int32_t * tokens, const int32_t * poss,
                               const int32_t * slots, int n_rows);

// Prefill a prompt into one slot's KV/conv ring; final logits land in d_logits
// row 0.  Zero one slot's KV/conv state (a fresh sequence on that slot).
void inkling2_gpu_prefill_slot(inkling2_gpu_state & st, const std::vector<int> & prompt, int slot);
void inkling2_gpu_reset_slot(inkling2_gpu_state & st, int slot);

} // namespace si
