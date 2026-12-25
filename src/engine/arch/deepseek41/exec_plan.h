// DeepSeek-V4.1-Flash prefill execution plan.
//
// The architecture is not a flat 40-layer decoder for prompt processing:
// layers 0..prune_layer (the last KV-source owner, layer 20) build the
// sliding-window and group-shared compressed caches for every prompt token,
// while layers above the last owner only read:
//   * their own 128-token sliding window, and
//   * the compressed cache owned by layer 20 (ratio 1).
// A token that is more than `sliding_window` positions before the last output
// position can therefore never be observed by those upper layers.  A prompt
// prefill runs the encoder half over all tokens and the decoder half only over
// the trailing window; decode tokens still run the whole stack.
//
// The reference (llama.cpp src/models/deepseek41.cpp, build_graph) derives the
// same split from `prune_layer_id` = the last kv_source layer, keeps
// `n_swa + n_rs_seq` trailing rows, and disables pruning when an Engram layer
// (or the candidate source) lies above the split.  Keep this a pure header so
// the schedule is hermetic-testable without a GGUF or a GPU.
#pragma once

#include <algorithm>

#include "model/arch/deepseek41/hparams.h"

namespace si {

struct ds41_prefill_plan {
    // Last layer that must process the full prompt; -1 disables pruning.
    int prune_layer = -1;
    // Number of trailing rows the decoder half processes.
    int keep_rows = 0;
    bool enabled = false;

    bool encoder_layer(int li) const { return !enabled || li <= prune_layer; }
    bool decoder_layer(int li) const { return enabled && li > prune_layer; }
    int rows_for_layer(int li, int n_rows) const {
        return decoder_layer(li) ? std::min(n_rows, keep_rows) : n_rows;
    }
};

inline ds41_prefill_plan ds41_make_prefill_plan(const hparams & hp, const ds41_hparams & d,
                                                bool has_outputs) {
    ds41_prefill_plan p;
    int prune = -1;
    for (int il = 0; il < hp.n_layer; il++) {
        if (d.kv_src_of[il] == il && d.compress_ratio[il] > 0) {
            prune = il;
        }
    }
    bool ok = has_outputs && prune >= 0 && prune + 1 < hp.n_layer && d.cand_src <= prune
              && d.sliding_window > 0;
    if (ok) {
        // An Engram layer above the split needs the full-prompt hidden state
        // (its n-gram history is per token and it contributes to every token).
        for (int il = prune + 1; il < hp.n_layer; il++) {
            if (d.is_ple[il]) {
                ok = false;
                break;
            }
        }
    }
    p.enabled = ok;
    p.prune_layer = ok ? prune : -1;
    p.keep_rows = ok ? d.sliding_window : 0;
    return p;
}

} // namespace si
