#pragma once
// Inkling-2-Mini per-layer and model-level tensor views.  They live in
// `layer_t::extras` / `model::extras`; the generic upload/keep loops enumerate
// them through `visit_weights` / `visit_device_weights`.
#include <functional>

#include "model_types.h"

namespace si {

// Per-physical-layer tensors.  A looped physical layer also carries the four
// low-rank controllers, but it keeps ONE set of weights: every visit shares it.
struct inkling2_layer : arch_layer {
    inkling2_layer() {
        k = kind::inkling2;
    }

    wt wq, wk, wv, wo, wgate;
    // SWA layers have one input norm; full-attention layers have three.
    const float * attn_norm = nullptr;
    const float * q_inp_norm = nullptr;
    const float * k_inp_norm = nullptr;
    const float * v_inp_norm = nullptr;

    // relative-position bias / sink / clipping
    wt attn_rel;                    // [n_embd, n_relative*n_head]
    const float * attn_rel_bias = nullptr; // [n_relative][extent]
    const float * attn_rel_clip = nullptr; // [n_relative][n_head]
    const float * attn_q_clip = nullptr;   // [head_dim][n_head]
    wt attn_sink_proj;              // [n_embd, n_head]

    // causal short convolutions
    wt attn_k_conv;                 // [conv_k, kv_dim]
    wt attn_v_conv;
    wt attn_post_conv;              // [conv_k, n_embd]
    wt ffn_post_conv;
    wt attn_k_conv_proj;            // full-attention layers only: [n_embd, conv_k*n_head_kv]
    wt attn_v_conv_proj;

    // block attention-residual queries
    const float * attn_res_query = nullptr; // [n_embd][1 or 3]; null on layer 0
    int attn_res_query_count = 0;
    const float * ffn_res_query = nullptr;  // [n_embd]

    // MoE
    const float * ffn_norm = nullptr;
    wt ffn_gate_inp;                 // [n_embd, n_expert], F32
    const float * ffn_exp_probs_b = nullptr; // [n_expert], optional
    const void * gate_up_data = nullptr;     // fused [K][2*n_ff_exp][E]
    const void * down_data = nullptr;        // [n_ff_exp][n_embd][E]
    uint32_t gate_up_type = 0, down_type = 0;
    const float * gate_up_scale = nullptr;   // NVFP4 per-expert F32 scale [E]
    const float * down_scale = nullptr;

    // loop controllers (physical layers core_start..core_end-1 only)
    wt loop_msg_query;               // [n_embd, 4]
    wt loop_ctrl_down[4];            // [2*n_embd, gate_rank]
    wt loop_ctrl_gain[4];            // [gate_rank, n_embd]
    wt loop_ctrl_forget[4];          // [gate_rank, n_embd]

    void visit_weights(const hparams & hp, int il, const std::function<void(const void *)> &cb) const override;
};

struct inkling2_model_extras : arch_model_extras {
    inkling2_model_extras() {
        k = kind::inkling2;
    }
    const float * tok_norm = nullptr;        // token_embd_norm.weight
    const float * output_res_query = nullptr; // output_res_query.weight

    void visit_device_weights(const std::function<void(const void *)> &cb) const override {
        cb(tok_norm);
        cb(output_res_query);
    }
    void visit_host_keep(bool, const std::function<void(const void *)> &cb) const override {
        cb(tok_norm);
        cb(output_res_query);
    }
};

} // namespace si
