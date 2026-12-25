#pragma once
// Loader/bindings for DeepSeek-V4.1-Flash's DSpark draft sidecar.
//
// The sidecar (`dflash` architecture, three DSV4.1 layers) is not the generic
// DFlash/DSpark layout: it keeps `fc` + `enc.output_norm` for the target taps,
// has full mHC/MLA/MoE stages, and its Markov head is `markov_w1`/`markov_w2`
// (BF16) plus the optional `conf_proj`.  The generic `dflash_model` loader
// still serves the base/Inkling/Mistral DSpark variants; this loader validates
// the DSV4.1 geometry against the target and exposes raw tensor views that the
// model-owned GPU forward uploads onto the draft devices.
#include <cstddef>
#include <string>
#include <vector>

#include "gguf.h"
#include "model_types.h"
#include "arch/deepseek41/dspark_hp.h"
#include "arch/deepseek41/draft_plan.h"

namespace si {

struct ds41_dspark_layer {
    wt wq_a, wq_b, wkv, wo_a, wo_b;
    const float * attn_norm = nullptr;
    const float * q_a_norm = nullptr;
    const float * kv_norm = nullptr;
    const float * attn_sinks = nullptr;
    wt hc_attn_fn, hc_ffn_fn;
    const float * hc_attn_base = nullptr;
    const float * hc_attn_scale = nullptr;
    const float * hc_ffn_base = nullptr;
    const float * hc_ffn_scale = nullptr;
    wt ffn_gate, ffn_up, ffn_down; // shared expert (gate/up/down)
    const float * ffn_norm = nullptr;
    wt gate_inp;                  // router logits [n_embd, n_expert]
    uint32_t gate_inp_type = 0;
    const float * exp_probs_b = nullptr; // router selection bias
    moe_wt gate_exps, up_exps, down_exps;
    float clamp_exp = 10.f;
    float clamp_shexp = 10.f;
};

struct ds41_dspark_model {
    std::string path;
    gguf_file gguf;
    ds41_dspark_hp hp;
    wt fc;                            // [n_target * n_embd, n_embd]
    const float * enc_norm = nullptr; // enc.output_norm.weight
    const float * output_norm = nullptr;
    wt markov_w1;                     // [R, n_vocab]
    wt markov_w2;                     // [R, n_vocab]
    const float * markov_w2_bias = nullptr;
    const float * conf_proj = nullptr; // [n_embd + R, 1] F32
    const float * conf_bias = nullptr;
    std::vector<ds41_dspark_layer> layers;
    size_t layer_bytes[16] = {0};
    size_t global_bytes = 0;

    ds41_dspark_model() = default;
    ds41_dspark_model(const ds41_dspark_model &) = delete;
    ds41_dspark_model & operator=(const ds41_dspark_model &) = delete;

    // Loads the GGUF header/tensors in place (the mmap stays alive for the
    // lifetime of this object).  Throws std::runtime_error naming the first
    // metadata/tensor geometry violation.
    void load(const std::string & path, int target_n_embd, int target_n_vocab);
};

} // namespace si
