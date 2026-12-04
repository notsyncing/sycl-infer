// Inkling-2-Mini ("inkling2_loop") loader.
//
// 24 physical layers; layers [6,18) are visited three times.  The forward walks
// 48 visits, each with its own KV and short-convolution state, while the tensor
// pointers stay on the 24 physical layers.  There is no RoPE: a learned
// relative-position bias table carries the positions.
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "arch_util.h"
#include "common/env.h"
#include "arch/inkling2/accessors.h"
#include "arch/inkling2/hparams.h"
#include "arch/inkling2/tensors.h"
#include "load.h"
#include "model.h"

namespace si {
namespace arch {

namespace {

const std::vector<gguf_kv> * arr_of(const gguf_file & f, const std::string & key) {
    const gguf_kv * v = f.meta(key);
    return (v && v->is_arr()) ? &v->arr : nullptr;
}

int arr_u32(const std::vector<gguf_kv> & a, size_t i, int def = 0) {
    return i < a.size() ? (int)a[i].as_u32() : def;
}

void bind_loop(inkling2_layer & L, const gguf_file & f, int il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    L.loop_msg_query = bind_tensor(f, p + "loop_msg_query.weight", GGML_TYPE_F32);
    static const char * ctrl[4] = {"q", "k", "v", "ffn"};
    for (int c = 0; c < 4; c++) {
        const std::string q = p + "loop_" + ctrl[c] + "_ctrl_";
        L.loop_ctrl_down[c] = bind_tensor(f, q + "down.weight", GGML_TYPE_F32);
        L.loop_ctrl_gain[c] = bind_tensor(f, q + "gain.weight", GGML_TYPE_F32);
        L.loop_ctrl_forget[c] = bind_tensor(f, q + "forget.weight", GGML_TYPE_F32);
        if (L.loop_ctrl_down[c].K != 2 * 2304 || L.loop_ctrl_gain[c].K != 64) {
            throw std::runtime_error("inkling2: unexpected loop controller shape at layer " + std::to_string(il));
        }
    }
}

} // namespace

void load_inkling2(model & m) {
    const gguf_file & f = m.gguf;
    auto key = [](const char * k) { return std::string("inkling2_loop.") + k; };

    hparams & hp = m.hp;
    auto ip = std::make_shared<inkling2_hparams>();
    hp.arch = ip;
    inkling2_hparams & ink = *ip;

    hp.n_layer = (int)f.get_u32(key("block_count"));
    hp.n_embd = (int)f.get_u32(key("embedding_length"));
    hp.n_ctx = (int)f.get_u32(key("context_length"), 0);
    hp.n_rot = (int)f.get_u32(key("rope.dimension_count"), 0);
    hp.rope_base = 0.f;
    hp.rms_eps = f.get_f32(key("attention.layer_norm_rms_epsilon"), 1e-6f);
    hp.head_dim = (int)f.get_u32(key("attention.key_length"));
    hp.n_vocab = (int)f.get_u32(key("vocab_size_unpadded"));
    hp.n_ff = (int)f.get_u32(key("expert_feed_forward_length"));
    hp.n_ff_exp = hp.n_ff;
    hp.n_ff_shexp = 0;
    hp.n_expert = (int)f.get_u32(key("expert_count"));
    hp.n_expert_used = (int)f.get_u32(key("expert_used_count"));
    hp.expert_weights_scale = f.get_f32(key("expert_weights_scale"), 1.f);
    hp.full_attn_interval = 1; // every layer is attention; no GDN blocks
    hp.attn_scale = 1.0f / std::sqrt((float)hp.head_dim);
    hp.attn_gate = false;
    hp.mrope_interleaved = 0;
    hp.n_mtp = 0;

    if (const auto * a = arr_of(f, key("attention.head_count"))) {
        hp.n_head = arr_u32(*a, 0, 0);
    } else {
        hp.n_head = (int)f.get_u32(key("attention.head_count"));
    }
    if (const auto * a = arr_of(f, key("attention.head_count_kv"))) {
        hp.n_head_kv = arr_u32(*a, 0, 0);
    } else {
        hp.n_head_kv = (int)f.get_u32(key("attention.head_count_kv"));
    }

    ink.n_phys = hp.n_layer;
    ink.core_start = (int)f.get_u32(key("loop.start"));
    ink.core_end = (int)f.get_u32(key("loop.end"));
    ink.loop_passes = (int)f.get_u32(key("loop.count"));
    ink.loop_gate_rank = (int)f.get_u32(key("loop.gate_rank"));
    ink.loop_varying = f.get_u32(key("loop.varying"), 0) != 0;
    ink.sliding_window = (int)f.get_u32(key("attention.sliding_window"));
    ink.relative_extent = (int)f.get_u32(key("attention.relative_extent"));
    ink.n_relative = (int)f.get_u32(key("attention.relative_length"));
    ink.relative_clip = f.get_f32(key("attention.relative_clip"));
    ink.qk_clip = f.get_f32(key("attention.qk_clip"));
    ink.log_scale_floor = (int)f.get_u32(key("attention.log_scale_floor"));
    ink.log_scale_alpha = f.get_f32(key("attention.log_scale_alpha"));
    ink.attn_res_block = (int)f.get_u32(key("attn_res.block_size"));
    ink.conv_k = (int)f.get_u32(key("shortconv.l_cache"));
    ink.conv_hist = ink.conv_k - 1;
    ink.kv_dim = hp.n_head_kv * hp.head_dim;
    ink.conv_channels = 2 * ink.kv_dim + 2 * hp.n_embd;
    ink.situ_beta = f.get_f32(key("activation.situ_beta"));
    ink.situ_linear_beta = f.get_f32(key("activation.situ_linear_beta"));
    ink.final_softcap = f.get_f32(key("final_logit_softcapping"), 0.f);
    ink.vocab_padded = (int)f.get_u32(key("vocab_size"));
    ink.vocab_unpadded = (int)f.get_u32(key("vocab_size_unpadded"));

    if (ink.n_phys <= 0 || ink.n_phys > 64 || hp.n_embd <= 0 || hp.n_head <= 0 || hp.n_head_kv <= 0 ||
        hp.head_dim <= 0 || hp.n_expert <= 0 || hp.n_expert_used <= 0 || hp.n_ff_exp <= 0) {
        throw std::runtime_error("inkling2: incomplete or unsupported geometry");
    }
    if (ink.core_start <= 0 || ink.core_start >= ink.core_end || ink.core_end > ink.n_phys ||
        ink.loop_passes < 2 || ink.core_start % ink.attn_res_block || ink.core_end % ink.attn_res_block) {
        throw std::runtime_error("inkling2: invalid loop core");
    }
    if (ink.sliding_window <= 0 || ink.relative_extent <= 0 || ink.n_relative <= 0 || ink.conv_k < 2 ||
        ink.conv_k > 64) {
        throw std::runtime_error("inkling2: invalid relative/convolution geometry");
    }
    if (ink.vocab_unpadded <= 0 || ink.vocab_unpadded > ink.vocab_padded) {
        throw std::runtime_error("inkling2: invalid vocabulary");
    }

    const auto * swa = arr_of(f, key("attention.sliding_window_pattern"));
    if (!swa || swa->size() != (size_t)ink.n_phys) {
        throw std::runtime_error("inkling2: sliding_window_pattern must have one entry per layer");
    }
    for (int il = 0; il < ink.n_phys; il++) {
        ink.is_swa[il] = (*swa)[(size_t)il].as_u32() != 0;
    }

    // Visit sequence: prelude, every loop pass over the core, then the postlude.
    int v = 0;
    auto add_visit = [&](int phys, int ip, int pass) {
        if (v >= 128) {
            throw std::runtime_error("inkling2: too many visits");
        }
        ink.visit_phys[v] = phys;
        ink.visit_ip[v] = ip;
        ink.visit_pass[v] = pass;
        ink.visit_full_attn[v] = !ink.is_swa[phys];
        ink.visit_count_of_phys[phys]++;
        v++;
    };
    for (int il = 0; il < ink.core_start; il++) {
        add_visit(il, il, 0);
    }
    for (int pass = 0; pass < ink.loop_passes; pass++) {
        for (int ip = ink.core_start; ip < ink.core_end; ip++) {
            add_visit(ip, ip, pass);
        }
    }
    for (int il = ink.core_end; il < ink.n_phys; il++) {
        add_visit(il, il, 0);
    }
    ink.n_visit = v;
    for (int i = 0; i < ink.n_visit; i++) {
        ink.kv_cap[i] = ink.visit_full_attn[i] ? 0 : ink.sliding_window;
    }

    // ---- tensors -------------------------------------------------------
    m.tok_embd = bind_tensor(f, "token_embd.weight");
    m.output = bind_tensor(f, "output.weight");
    m.output_norm = bind_f32(f, "output_norm.weight");
    auto ex = std::make_unique<inkling2_model_extras>();
    ex->tok_norm = bind_f32(f, "token_embd_norm.weight");
    ex->output_res_query = bind_f32(f, "output_res_query.weight");
    m.extras = std::move(ex);

    m.layers.clear();
    m.layers.resize((size_t)ink.n_phys);
    for (int il = 0; il < ink.n_phys; il++) {
        layer_t & L = m.layers[(size_t)il];
        auto lp = std::make_unique<inkling2_layer>();
        inkling2_layer & X = *lp;
        const std::string p = "blk." + std::to_string(il) + ".";

        X.wq = bind_tensor(f, p + "attn_q.weight");
        X.wk = bind_tensor(f, p + "attn_k.weight");
        X.wv = bind_tensor(f, p + "attn_v.weight");
        X.wo = bind_tensor(f, p + "attn_output.weight");
        X.wgate = bind_tensor(f, p + "attn_gate.weight");
        X.attn_q_clip = bind_f32(f, p + "attn_q_clip.weight");
        X.attn_sink_proj = bind_tensor(f, p + "attn_sink_proj.weight");
        X.attn_rel = bind_tensor(f, p + "attn_rel.weight");
        X.attn_rel_bias = bind_f32(f, p + "attn_rel_bias.weight");
        X.attn_rel_clip = bind_f32(f, p + "attn_rel_clip.weight");

        X.attn_k_conv = bind_tensor(f, p + "attn_k_conv.weight", GGML_TYPE_F32);
        X.attn_v_conv = bind_tensor(f, p + "attn_v_conv.weight", GGML_TYPE_F32);
        X.attn_post_conv = bind_tensor(f, p + "attn_post_conv.weight", GGML_TYPE_F32);
        X.ffn_post_conv = bind_tensor(f, p + "ffn_post_conv.weight", GGML_TYPE_F32);

        if (ink.is_swa[il]) {
            X.attn_norm = bind_f32(f, p + "attn_norm.weight");
        } else {
            X.q_inp_norm = bind_f32(f, p + "attn_q_inp_norm.weight");
            X.k_inp_norm = bind_f32(f, p + "attn_k_inp_norm.weight");
            X.v_inp_norm = bind_f32(f, p + "attn_v_inp_norm.weight");
            X.attn_k_conv_proj = bind_tensor(f, p + "attn_k_conv_proj.weight");
            X.attn_v_conv_proj = bind_tensor(f, p + "attn_v_conv_proj.weight");
        }

        if (il > 0) {
            X.attn_res_query_count = ink.is_swa[il] ? 1 : 3;
            X.attn_res_query = bind_f32(f, p + "attn_res_query.weight");
        }
        X.ffn_res_query = bind_f32(f, p + "ffn_res_query.weight");

        X.ffn_norm = bind_f32(f, p + "ffn_norm.weight");
        X.ffn_gate_inp = bind_tensor(f, p + "ffn_gate_inp.weight", GGML_TYPE_F32);
        X.ffn_exp_probs_b = bind_f32(f, p + "exp_probs_b.bias");

        L.moe.gate_exps = bind_moe(f, p + "ffn_gate_up_exps.weight");
        L.moe.down_exps = bind_moe(f, p + "ffn_down_exps.weight");
        L.moe.gate_inp = X.ffn_gate_inp.data;
        L.moe.gate_inp_type = X.ffn_gate_inp.type;
        L.moe.up_exps = moe_wt{};
        L.moe.gate_exps.K = hp.n_embd;
        L.moe.gate_exps.N = 2 * hp.n_ff_exp;
        L.moe.down_exps.K = hp.n_ff_exp;
        L.moe.down_exps.N = hp.n_embd;
        X.gate_up_data = L.moe.gate_exps.data;
        X.down_data = L.moe.down_exps.data;
        X.gate_up_type = L.moe.gate_exps.type;
        X.down_type = L.moe.down_exps.type;
        X.gate_up_scale = L.moe.gate_exps.scale;
        X.down_scale = L.moe.down_exps.scale;
        // The generic engine's MoE helpers assume separate gate/up tensors and
        // this file fuses them, so the forward owns the expert math.  Leaving
        // L.moe empty keeps the generic cache and slot maps out of the way; the
        // raw planes are uploaded through this layer's visit_weights.
        L.moe = moe_t{};

        if (il >= ink.core_start && il < ink.core_end) {
            bind_loop(X, f, il);
        }

        L.extras = std::move(lp);
    }
}

} // namespace arch

void inkling2_hparams::validate(const hparams & hp, const std::string & prefix) const {
    if (hp.is_recr(0)) {
        throw std::runtime_error(prefix + "inkling2 has no recurrent (GDN) layers");
    }
    if (n_visit <= 0 || n_visit > 128) {
        throw std::runtime_error(prefix + "invalid visit count");
    }
    if (hp.n_head % hp.n_head_kv != 0) {
        throw std::runtime_error(prefix + "n_head must be a multiple of n_head_kv");
    }
    if (hp.n_rot != 0) {
        throw std::runtime_error(prefix + "inkling2 has no RoPE (rope.dimension_count must be 0)");
    }
    if (kv_dim != hp.n_head_kv * hp.head_dim) {
        throw std::runtime_error(prefix + "kv_dim does not match n_head_kv * head_dim");
    }
    if (conv_channels < kv_dim * 2 + hp.n_embd * 2) {
        throw std::runtime_error(prefix + "short-convolution state is too small");
    }
    if (attn_res_block <= 0 || loop_passes < 2 || loop_gate_rank <= 0) {
        throw std::runtime_error(prefix + "invalid loop / attention-residual geometry");
    }
}

void inkling2_hparams::validate_profile(const hparams & hp, const model_profile & prof) const {
    (void)hp;
    if (prof.fwd != model_profile::fwd_kind::inkling2) {
        throw std::runtime_error("inkling2: profile forward kind is not inkling2");
    }
    if (prof.vision != model_profile::vision_kind::inkling2v) {
        throw std::runtime_error("inkling2: profile vision kind is not inkling2v");
    }
    if (!prof.spec.multimodal || prof.spec.mtp) {
        throw std::runtime_error("inkling2: profile capabilities do not match the architecture");
    }
}


void inkling2_layer::visit_weights(const hparams & hp, int il,
                                   const std::function<void(const void *)> &cb) const {
    (void)hp;
    (void)il;
    auto wtp = [&](const wt & w) { cb(w.data); };
    wtp(wq);
    wtp(wk);
    wtp(wv);
    wtp(wo);
    wtp(wgate);
    wtp(attn_rel);
    wtp(attn_sink_proj);
    wtp(attn_k_conv);
    wtp(attn_v_conv);
    wtp(attn_post_conv);
    wtp(ffn_post_conv);
    wtp(attn_k_conv_proj);
    wtp(attn_v_conv_proj);
    cb(attn_norm);
    cb(q_inp_norm);
    cb(k_inp_norm);
    cb(v_inp_norm);
    cb(attn_rel_bias);
    cb(attn_rel_clip);
    cb(attn_q_clip);
    cb(attn_res_query);
    cb(ffn_res_query);
    cb(ffn_norm);
    cb(ffn_exp_probs_b);
    // PF_INK_EXPERT_U4 keeps the raw expert planes off the device and packs
    // them into the native u4 store; the default scalar/CSR kernels read the
    // raw upload.
    const char * eu = si::env::str("PF_INK_EXPERT_U4");
    if (eu && atoi(eu) == 0) {
        cb(gate_up_data);
        cb(down_data);
    }
    cb(gate_up_scale);
    cb(down_scale);
    wtp(ffn_gate_inp);
    wtp(loop_msg_query);
    for (int c = 0; c < 4; c++) {
        wtp(loop_ctrl_down[c]);
        wtp(loop_ctrl_gain[c]);
        wtp(loop_ctrl_forget[c]);
    }
}

} // namespace si
