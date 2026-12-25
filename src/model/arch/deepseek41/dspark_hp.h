#pragma once
// DeepSeek-V4.1-Flash's DSpark draft sidecar geometry.
//
// The sidecar is a `dflash` GGUF (the generic DFlash/DSpark loader covers the
// base, Inkling-2 and Mistral-Large-4 layouts) but its three draft layers are
// full DeepSeek-V4.1 blocks: single-pass 4-stream hyper-connections, an MLA
// sliding-window attention (window 128, no compressed caches) and a 128-expert
// sqrt-softplus MoE with one shared expert.  The target taps at layers 37..39
// go through `fc`/`enc.output_norm` into each stage's main-KV ring; the output
// stage adds the Markov head (`markov_w1`/`markov_w2`) and the confidence head
// (`conf_proj`).
//
// This header is pure (no GGUF, no SYCL) so the geometry validation and the
// device placement plan are hermetic-testable.
#include <string>

namespace si {

struct ds41_dspark_hp {
    int n_layer = 0;
    int n_embd = 0;
    int n_ff = 0;       // dflash.feed_forward_length
    int n_ff_exp = 0;   // dflash.expert_feed_forward_length
    int n_ff_shexp = 0; // shared expert width
    int n_head = 0, n_head_kv = 0, head_dim = 0, n_rot = 0, rot_off = 0;
    int q_lora_rank = 0, out_group_count = 0, out_lora_rank = 0;
    int sliding_window = 0, n_ctx = 0;
    float rope_base = 0.f, rms_eps = 0.f;
    int n_expert = 0, n_expert_used = 0, n_expert_shared = 0;
    float expert_scale = 1.f;
    bool expert_norm = true;
    int gating_func = 0;
    float swiglu_clamp_exp[16] = {0.f};
    float swiglu_clamp_shexp[16] = {0.f};
    int hc_mult = 0, hc_sinkhorn = 0;
    float hc_eps = 0.f;
    bool single_pass = false;
    int block_size = 0;
    int n_target = 0;
    int target_layers[16] = {0};
    int noise_token_id = 0;
    int markov_rank = 0;
    int n_vocab = 0;
    bool sample_from_anchor = false;
    bool has_conf = false;
    bool has_f_rnn = false; // dflash.has_markov_context / joint_proj (unsupported here)
    bool has_mask_embd = false;
    bool has_markov_w2_bias = false;
    bool has_conf_bias = false;
};

// Internal geometry checks that do not need the target model.  Returns false
// and writes the first blocker to `why` (when non-null) instead of throwing.
bool ds41_dspark_validate_geometry(const ds41_dspark_hp & hp, int target_n_embd, int target_n_vocab,
                                   std::string * why);

} // namespace si
