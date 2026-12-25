#include "arch/deepseek41/draft_model.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "arch_util.h"

namespace si {

namespace {

int arr_i32(const gguf_kv * v, size_t i) {
    return (int)v->arr[i].i64;
}

float arr_f32(const gguf_kv * v, size_t i) {
    return v->arr[i].as_f32();
}

std::string fail(const std::string & msg) {
    return "dspark sidecar: " + msg;
}

void expect_wt(const wt & w, const char * name, int K, int N) {
    if (w.data == nullptr) {
        throw std::runtime_error(fail(std::string("missing tensor ") + name));
    }
    if (w.K != K || w.N != N) {
        throw std::runtime_error(fail(std::string(name) + " shape [" + std::to_string(w.K) + "," +
                                     std::to_string(w.N) + "] != expected [" + std::to_string(K) + "," +
                                     std::to_string(N) + "]"));
    }
}

void expect_f32(const float * p, const char * name, int n) {
    (void)name;
    (void)n;
    if (!p) {
        throw std::runtime_error(fail(std::string("missing F32 tensor ") + name));
    }
}

void expect_moe(const moe_wt & m, const char * name, int K, int N, int E) {
    if (!m.ok()) {
        throw std::runtime_error(fail(std::string("missing expert tensor ") + name));
    }
    if (m.K != K || m.N != N || m.E != E) {
        throw std::runtime_error(fail(std::string(name) + " expert geometry mismatch"));
    }
    // The GPU forward feeds MXFP4 through ds41_mxfp4_gemv_launch and the raw
    // fp32-dequant GEMV handles BF16/F16/F32/Q8_0.  Reject unsupported formats
    // here instead of falling through the generic type-0 path.
    if (!(m.type == 39 || m.type == 30 || m.type == 1 || m.type == 0 || m.type == 8)) {
        throw std::runtime_error(fail(std::string(name) + " has unsupported expert type " + std::to_string(m.type)));
    }
}

} // namespace

void ds41_dspark_model::load(const std::string & p, int target_n_embd, int target_n_vocab) {
    path = p;
    gguf.load(p);
    const std::string * arch_name = gguf.get_str("general.architecture");
    if (!arch_name || *arch_name != "dflash") {
        throw std::runtime_error(fail("general.architecture is not \"dflash\""));
    }
    ds41_dspark_hp & h = hp;
    h.n_layer = (int)gguf.get_u32("dflash.block_count", 0);
    h.n_embd = (int)gguf.get_u32("dflash.embedding_length", 0);
    h.n_ff = (int)gguf.get_u32("dflash.feed_forward_length", 0);
    h.n_ff_exp = (int)gguf.get_u32("dflash.expert_feed_forward_length", h.n_ff);
    h.n_ff_shexp = h.n_ff_exp;
    h.n_head = (int)gguf.get_u32("dflash.attention.head_count", 0);
    h.n_head_kv = (int)gguf.get_u32("dflash.attention.head_count_kv", 0);
    h.head_dim = (int)gguf.get_u32("dflash.attention.key_length", 0);
    const int vlen = (int)gguf.get_u32("dflash.attention.value_length", h.head_dim);
    h.n_rot = (int)gguf.get_u32("dflash.rope.dimension_count", 0);
    h.rot_off = h.head_dim - h.n_rot;
    h.rope_base = gguf.get_f32("dflash.rope.freq_base", 0.f);
    h.rms_eps = gguf.get_f32("dflash.attention.layer_norm_rms_epsilon", 0.f);
    h.n_ctx = (int)gguf.get_u32("dflash.context_length", 0);
    h.q_lora_rank = (int)gguf.get_u32("dflash.attention.q_lora_rank", 0);
    h.sliding_window = (int)gguf.get_u32("dflash.attention.sliding_window", 0);
    h.out_group_count = (int)gguf.get_u32("dflash.attention.output_group_count", 0);
    h.out_lora_rank = (int)gguf.get_u32("dflash.attention.output_lora_rank", 0);
    h.n_expert = (int)gguf.get_u32("dflash.expert_count", 0);
    h.n_expert_used = (int)gguf.get_u32("dflash.expert_used_count", 0);
    h.n_expert_shared = (int)gguf.get_u32("dflash.expert_shared_count", 0);
    h.expert_scale = gguf.get_f32("dflash.expert_weights_scale", 0.f);
    h.expert_norm = gguf.get_u32("dflash.expert_weights_norm", 0) != 0;
    h.gating_func = (int)gguf.get_u32("dflash.expert_gating_func", 0);
    h.hc_mult = (int)gguf.get_u32("dflash.hyper_connection.count", 0);
    h.hc_sinkhorn = (int)gguf.get_u32("dflash.hyper_connection.sinkhorn_iterations", 0);
    h.hc_eps = gguf.get_f32("dflash.hyper_connection.epsilon", 0.f);
    h.single_pass = gguf.get_u32("dflash.hyper_connection.single_pass", 0) != 0;
    h.block_size = (int)gguf.get_u32("dflash.block_size", 0);
    h.sample_from_anchor = gguf.get_u32("dflash.sample_from_anchor", 0) != 0;
    h.has_conf = gguf.get_u32("dflash.has_confidence_head", 0) != 0;
    h.has_f_rnn = gguf.get_u32("dflash.has_markov_context", 0) != 0 || gguf.find("joint_proj.weight") != nullptr;
    h.has_mask_embd = gguf.find("mask_embd.weight") != nullptr;
    h.n_target = 0;
    if (const gguf_kv * tl = gguf.meta("dflash.target_layers")) {
        if (!tl->is_arr()) {
            throw std::runtime_error(fail("dflash.target_layers is not an array"));
        }
        h.n_target = std::min<int>((int)tl->arr.size(), 16);
        for (int i = 0; i < h.n_target; i++) {
            h.target_layers[i] = arr_i32(tl, i);
        }
    }
    if (const gguf_kv * ce = gguf.meta("dflash.swiglu_clamp_exp")) {
        if (ce->is_arr()) {
            for (int i = 0; i < h.n_layer && i < (int)ce->arr.size() && i < 16; i++) {
                h.swiglu_clamp_exp[i] = arr_f32(ce, i);
            }
        } else if (h.n_layer > 0) {
            const float v = ce->as_f32();
            for (int i = 0; i < h.n_layer && i < 16; i++) {
                h.swiglu_clamp_exp[i] = v;
            }
        }
    }
    if (const gguf_kv * cs = gguf.meta("dflash.swiglu_clamp_shexp")) {
        if (cs->is_arr()) {
            for (int i = 0; i < h.n_layer && i < (int)cs->arr.size() && i < 16; i++) {
                h.swiglu_clamp_shexp[i] = arr_f32(cs, i);
            }
        } else if (h.n_layer > 0) {
            const float v = cs->as_f32();
            for (int i = 0; i < h.n_layer && i < 16; i++) {
                h.swiglu_clamp_shexp[i] = v;
            }
        }
    } else {
        for (int i = 0; i < h.n_layer && i < 16; i++) {
            h.swiglu_clamp_shexp[i] = h.swiglu_clamp_exp[i];
        }
    }
    if (const gguf_kv * cr = gguf.meta("dflash.attention.compress_ratios")) {
        if (!cr->is_arr()) {
            throw std::runtime_error(fail("dflash.attention.compress_ratios is not an array"));
        }
        for (int i = 0; i < (int)cr->arr.size(); i++) {
            if (arr_i32(cr, i) != 0) {
                throw std::runtime_error(fail("DSpark DSV4.1 stages must have compress ratio 0"));
            }
        }
    }
    // Vocab size is the sidecar tokenizer's (it carries the 129280-entry
    // tokenizer; the 1214 trunk has the same table).  Fall back to the Markov
    // head width if a minimal test/no-tokenizer sidecar omits the array.
    int svocab = 0;
    if (const gguf_kv * tv = gguf.meta("tokenizer.ggml.tokens")) {
        if (tv->is_arr()) {
            svocab = (int)tv->arr.size();
        }
    }
    const gguf_tensor_info * w1 = gguf.find("markov_w1.weight");
    if (!w1 || w1->dims.size() != 2) {
        throw std::runtime_error(fail("markov_w1.weight is not [R, n_vocab]"));
    }
    if (svocab <= 0) {
        svocab = (int)w1->dims[1];
    }
    h.n_vocab = svocab;
    // The DSV4.1 sidecar has no token embedding of its own; block rows 1.. are
    // the target vocabulary's noise/mask token embedding.  The trunk declares
    // the same id in deepseek41.dspark.noise_token_id; the sidecar carries the
    // tokenizer mask id (128799 in the 1214 package).
    h.noise_token_id = (int)gguf.get_u32("tokenizer.ggml.mask_token_id", 0);
    if (h.noise_token_id == 0) {
        h.noise_token_id = (int)gguf.get_u32("dflash.noise_token_id", 0);
    }
    if (vlen != h.head_dim) {
        throw std::runtime_error(fail("attention key_length != value_length (MLA K==V)"));
    }
    h.markov_rank = (int)w1->dims[0];
    if (h.markov_rank <= 0) {
        throw std::runtime_error(fail("markov rank must be positive"));
    }
    if (target_n_embd <= 0 || target_n_vocab <= 0) {
        throw std::runtime_error(fail("target geometry not provided"));
    }
    std::string werr;
    if (!ds41_dspark_validate_geometry(h, target_n_embd, target_n_vocab, &werr)) {
        throw std::runtime_error(fail(werr));
    }

    fc = arch::bind_tensor(gguf, "fc.weight");
    expect_wt(fc, "fc.weight", h.n_target * target_n_embd, h.n_embd);
    enc_norm = arch::bind_f32(gguf, "enc.output_norm.weight");
    expect_f32(enc_norm, "enc.output_norm.weight", h.n_embd);
    output_norm = arch::bind_f32(gguf, "output_norm.weight");
    expect_f32(output_norm, "output_norm.weight", h.n_embd);
    markov_w1 = arch::bind_tensor(gguf, "markov_w1.weight");
    markov_w2 = arch::bind_tensor(gguf, "markov_w2.weight");
    expect_wt(markov_w1, "markov_w1.weight", h.markov_rank, h.n_vocab);
    expect_wt(markov_w2, "markov_w2.weight", h.markov_rank, h.n_vocab);
    if (!(markov_w1.type == 30 || markov_w1.type == 1 || markov_w1.type == 0 || markov_w1.type == 8)) {
        throw std::runtime_error(fail("markov_w1.weight has unsupported type"));
    }
    if (markov_w1.type != markov_w2.type) {
        throw std::runtime_error(fail("markov_w1/markov_w2 types differ"));
    }
    if (gguf.find("markov_w2.bias")) {
        h.has_markov_w2_bias = true;
        markov_w2_bias = arch::bind_f32(gguf, "markov_w2.bias");
        expect_f32(markov_w2_bias, "markov_w2.bias", target_n_vocab);
    }
    if (h.has_conf) {
        const gguf_tensor_info * cp = gguf.find("conf_proj.weight");
        if (!cp || cp->type != GGML_TYPE_F32 || cp->n_elements() != (uint64_t)(h.n_embd + h.markov_rank)) {
            throw std::runtime_error(fail("conf_proj.weight is not F32 [n_embd + markov_rank, 1]"));
        }
        conf_proj = arch::bind_f32(gguf, "conf_proj.weight");
        if (gguf.find("conf_proj.bias")) {
            h.has_conf_bias = true;
            conf_bias = arch::bind_f32(gguf, "conf_proj.bias");
        }
    }

    layers.resize((size_t)h.n_layer);
    for (int il = 0; il < h.n_layer; il++) {
        const std::string pre = "blk." + std::to_string(il) + ".";
        ds41_dspark_layer & L = layers[(size_t)il];
        L.attn_norm = arch::bind_f32(gguf, pre + "attn_norm.weight");
        expect_f32(L.attn_norm, (pre + "attn_norm.weight").c_str(), h.n_embd);
        L.wq_a = arch::bind_tensor(gguf, pre + "attn_q_a.weight");
        expect_wt(L.wq_a, (pre + "attn_q_a.weight").c_str(), h.n_embd, h.q_lora_rank);
        L.q_a_norm = arch::bind_f32(gguf, pre + "attn_q_a_norm.weight");
        expect_f32(L.q_a_norm, (pre + "attn_q_a_norm.weight").c_str(), h.q_lora_rank);
        L.wq_b = arch::bind_tensor(gguf, pre + "attn_q_b.weight");
        expect_wt(L.wq_b, (pre + "attn_q_b.weight").c_str(), h.q_lora_rank, h.n_head * h.head_dim);
        L.wkv = arch::bind_tensor(gguf, pre + "attn_kv.weight");
        expect_wt(L.wkv, (pre + "attn_kv.weight").c_str(), h.n_embd, h.head_dim);
        L.kv_norm = arch::bind_f32(gguf, pre + "attn_kv_a_norm.weight");
        expect_f32(L.kv_norm, (pre + "attn_kv_a_norm.weight").c_str(), h.head_dim);
        L.attn_sinks = arch::bind_f32(gguf, pre + "attn_sinks.weight");
        expect_f32(L.attn_sinks, (pre + "attn_sinks.weight").c_str(), h.n_head);
        const int gdim = (h.n_head / h.out_group_count) * h.head_dim;
        L.wo_a = arch::bind_tensor(gguf, pre + "attn_output_a.weight");
        expect_wt(L.wo_a, (pre + "attn_output_a.weight").c_str(), gdim, h.out_group_count * h.out_lora_rank);
        L.wo_b = arch::bind_tensor(gguf, pre + "attn_output_b.weight");
        expect_wt(L.wo_b, (pre + "attn_output_b.weight").c_str(), h.out_group_count * h.out_lora_rank, h.n_embd);

        L.ffn_norm = arch::bind_f32(gguf, pre + "ffn_norm.weight");
        expect_f32(L.ffn_norm, (pre + "ffn_norm.weight").c_str(), h.n_embd);
        L.ffn_gate = arch::bind_tensor(gguf, pre + "ffn_gate_shexp.weight");
        expect_wt(L.ffn_gate, (pre + "ffn_gate_shexp.weight").c_str(), h.n_embd, h.n_ff_shexp);
        L.ffn_up = arch::bind_tensor(gguf, pre + "ffn_up_shexp.weight");
        expect_wt(L.ffn_up, (pre + "ffn_up_shexp.weight").c_str(), h.n_embd, h.n_ff_shexp);
        L.ffn_down = arch::bind_tensor(gguf, pre + "ffn_down_shexp.weight");
        expect_wt(L.ffn_down, (pre + "ffn_down_shexp.weight").c_str(), h.n_ff_shexp, h.n_embd);
        const gguf_tensor_info * gi = gguf.find(pre + "ffn_gate_inp.weight");
        if (!gi || gi->dims.size() != 2 || (int)gi->dims[0] != h.n_embd || (int)gi->dims[1] != h.n_expert) {
            throw std::runtime_error(fail(pre + "ffn_gate_inp.weight is not [n_embd, n_expert]"));
        }
        L.gate_inp.data = gi->data;
        L.gate_inp.type = gi->type;
        L.gate_inp.K = h.n_embd;
        L.gate_inp.N = h.n_expert;
        L.gate_inp_type = gi->type;
        L.exp_probs_b = arch::bind_f32(gguf, pre + "exp_probs_b.bias");
        expect_f32(L.exp_probs_b, (pre + "exp_probs_b.bias").c_str(), h.n_expert);
        L.gate_exps = arch::bind_moe(gguf, pre + "ffn_gate_exps.weight");
        L.up_exps = arch::bind_moe(gguf, pre + "ffn_up_exps.weight");
        L.down_exps = arch::bind_moe(gguf, pre + "ffn_down_exps.weight");
        expect_moe(L.gate_exps, (pre + "ffn_gate_exps.weight").c_str(), h.n_embd, h.n_ff_exp, h.n_expert);
        expect_moe(L.up_exps, (pre + "ffn_up_exps.weight").c_str(), h.n_embd, h.n_ff_exp, h.n_expert);
        expect_moe(L.down_exps, (pre + "ffn_down_exps.weight").c_str(), h.n_ff_exp, h.n_embd, h.n_expert);
        L.clamp_exp = h.swiglu_clamp_exp[il];
        L.clamp_shexp = h.swiglu_clamp_shexp[il];

        const gguf_tensor_info * hf = gguf.find(pre + "hc_attn_fn.weight");
        if (!hf || hf->dims.size() != 2 || (int)hf->dims[0] != h.n_embd * h.hc_mult ||
            (int)hf->dims[1] != (2 + h.hc_mult) * h.hc_mult) {
            throw std::runtime_error(fail(pre + "hc_attn_fn.weight geometry mismatch"));
        }
        L.hc_attn_fn = arch::bind_tensor(gguf, pre + "hc_attn_fn.weight");
        L.hc_attn_base = arch::bind_f32(gguf, pre + "hc_attn_base.weight");
        expect_f32(L.hc_attn_base, (pre + "hc_attn_base.weight").c_str(), (2 + h.hc_mult) * h.hc_mult);
        L.hc_attn_scale = arch::bind_f32(gguf, pre + "hc_attn_scale.weight");
        expect_f32(L.hc_attn_scale, (pre + "hc_attn_scale.weight").c_str(), 3);
        L.hc_ffn_fn = arch::bind_tensor(gguf, pre + "hc_ffn_fn.weight");
        if (L.hc_ffn_fn.K != h.n_embd * h.hc_mult || L.hc_ffn_fn.N != (2 + h.hc_mult) * h.hc_mult) {
            throw std::runtime_error(fail(pre + "hc_ffn_fn.weight geometry mismatch"));
        }
        L.hc_ffn_base = arch::bind_f32(gguf, pre + "hc_ffn_base.weight");
        expect_f32(L.hc_ffn_base, (pre + "hc_ffn_base.weight").c_str(), (2 + h.hc_mult) * h.hc_mult);
        L.hc_ffn_scale = arch::bind_f32(gguf, pre + "hc_ffn_scale.weight");
        expect_f32(L.hc_ffn_scale, (pre + "hc_ffn_scale.weight").c_str(), 3);
    }

    // Device-plan bytes: every tensor in the sidecar is uploaded except the
    // host-only markov_w1/conf tensors; counting all of them is a small and
    // safe over-reservation.
    global_bytes = 0;
    for (int i = 0; i < 16; i++) {
        layer_bytes[i] = 0;
    }
    for (const gguf_tensor_info & ti : gguf.tensors) {
        if (ti.name.rfind("blk.", 0) == 0) {
            const size_t dot = ti.name.find('.', 4);
            const int il = (dot == std::string::npos) ? -1 : std::atoi(ti.name.substr(4, dot - 4).c_str());
            if (il >= 0 && il < h.n_layer) {
                layer_bytes[il] += ti.nbytes();
                continue;
            }
        }
        global_bytes += ti.nbytes();
    }
}

} // namespace si
