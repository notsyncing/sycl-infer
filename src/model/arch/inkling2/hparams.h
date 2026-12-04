#pragma once
// Inkling-2-Mini ("inkling2_loop") architecture-specific hyper-parameters.
// Attached to the generic `hparams` through `hparams::arch`; the generic struct
// carries only the facts every architecture shares.
//
// The model is a 24-physical-layer MoE transformer whose middle 12 layers run
// three times (a "loop").  Each loop pass owns its own KV and short-convolution
// state, so the forward walks 48 *visits* while the weight tensors are shared.
// There is no RoPE: positions are carried by a learned relative-position bias
// table (extent 1024) and by a log-scaled query multiplier on the full-attention
// layers.
#include <cassert>
#include <cstdint>

#include "model.h"

namespace si {

struct inkling2_hparams : arch_hparams {
    inkling2_hparams() {
        k = kind::inkling2;
    }

    void validate(const hparams & hp, const std::string & prefix) const override;
    void validate_profile(const hparams & hp, const model_profile & prof) const override;

    // ---- geometry ------------------------------------------------------
    int n_phys = 0;   // hp.n_layer: physical (weight-bearing) layers
    int n_visit = 0;  // cache/state slots the forward walks (24 + 2*12 = 48)
    int core_start = 0;
    int core_end = 0;
    int loop_passes = 0;
    int loop_gate_rank = 0;
    bool loop_varying = false;

    // Visit -> physical layer / block-position / pass.  `ip` is the position
    // that drives the attention-residual block boundary (ip % block_size), so
    // every loop pass starts a fresh group of blocks exactly like pass 0.
    int visit_phys[128] = {0};
    int visit_ip[128] = {0};
    int visit_pass[128] = {0};

    bool is_swa[128] = {false};     // per physical layer
    int sliding_window = 0;         // 1024 (includes self)
    int relative_extent = 0;        // 1024
    int n_relative = 0;             // 16
    float relative_clip = 0.f;      // 8
    float qk_clip = 0.f;            // 22.627
    int log_scale_floor = 0;        // 8192
    float log_scale_alpha = 0.f;    // 0.1
    int attn_res_block = 0;         // 6

    // ---- short convolutions -------------------------------------------
    int conv_k = 0;      // 4 (l_cache)
    int conv_hist = 0;   // 3
    int conv_channels = 0; // 2*kv_dim + 2*n_embd = 6656
    int kv_dim = 0;      // n_head_kv * head_dim = 1024

    // ---- activations / output -----------------------------------------
    float situ_beta = 0.f;
    float situ_linear_beta = 0.f;
    float final_softcap = 0.f;
    int vocab_padded = 0;
    int vocab_unpadded = 0;

    // Per-visit KV capacity: a sliding-window visit needs only its window, a
    // full-attention visit the whole context.  Filled by the loader.
    int kv_cap[128] = {0};
    bool visit_full_attn[128] = {false};

    // Physical layer of each visit (convenience for the forward).
    int visit_count_of_phys[128] = {0};
};

inline inkling2_hparams & inkling2_hp(hparams & hp) {
    assert(hp.arch && hp.arch->k == arch_hparams::kind::inkling2);
    return static_cast<inkling2_hparams &>(*hp.arch);
}

inline const inkling2_hparams & inkling2_hp(const hparams & hp) {
    assert(hp.arch && hp.arch->k == arch_hparams::kind::inkling2);
    return static_cast<const inkling2_hparams &>(*hp.arch);
}

} // namespace si
