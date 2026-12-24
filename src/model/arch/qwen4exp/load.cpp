// Qwen3.8-Flash-Next ("qwen4exp"): the Qwen3.5 hybrid GDN/full-attention trunk
// with three additions:
//
//  * hyper-connections: there is no per-layer residual norm.  The residual is
//    `hc` parallel streams [n_embd, hc]; each block mixes them through a
//    grouped RMSNorm, a low-rank gate and a per-stream scatter projection.
//  * PLE: one layer gathers 16 n-gram-hash rows from a huge shared embedding
//    table and adds a gated, depthwise-convolved value into the residual.
//  * QSA: the full-attention layers keep a 128-wide indexer key per token and
//    attend only to the top `indexer_top_k` keys, pooled in blocks of
//    `compress_ratio`, plus the incomplete tail.
//
// The token mixer and the MoE FFN are the same shapes as qwen35moe's; only the
// gated normalization of the GDN differs (sigmoid, not silu).
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "log.h"

#include "arch_util.h"
#include "arch/qwen4exp/accessors.h"
#include "arch/qwen4exp/hparams.h"
#include "common/env.h"
#include "load.h"
#include "model.h"

namespace si {
namespace arch {

void load_qwen4exp(model & m) {
    const gguf_file & f = m.gguf;
    const std::string arch = "qwen4exp";
    auto key = [&](const char * k) { return arch + "." + k; };

    hparams & hp = m.hp;
    auto qh_p = std::make_shared<qwen4exp_hparams>();
    qwen4exp_hparams & qh = *qh_p;
    hp.arch = qh_p;
    const uint32_t block_count = f.get_u32(key("block_count"));
    // A trunk file carries only the main blocks; a variant that bundles the
    // NextN draft block (Qwen4-35B-A3B: block_count 41, nextn_predict_layers 1)
    // stores one extra `blk.<n_layer>.nextn.*` block after the trunk.  The
    // model-owned forward has no draft/verify hooks here (spec.mtp is false in
    // the profile), so the trunk stops before the NextN block: it is bound by
    // neither this loader nor the generic MTP head, and block_count alone would
    // make the walk treat the draft block as a 41st trunk layer with no
    // attn_qkv/hc tensors.
    const uint32_t n_layer_nextn = f.get_u32(key("nextn_predict_layers"), 0);
    hp.n_layer = (int)(block_count - n_layer_nextn);
    hp.n_mtp = 0;
    hp.n_embd = (int)f.get_u32(key("embedding_length"));
    hp.n_head = (int)f.get_u32(key("attention.head_count"));
    hp.n_head_kv = (int)f.get_u32(key("attention.head_count_kv"));
    hp.head_dim = (int)f.get_u32(key("attention.key_length"));
    hp.n_rot = (int)f.get_u32(key("rope.dimension_count"));
    hp.n_ctx = (int)f.get_u32(key("context_length"), 0);
    hp.rope_base = f.get_f32(key("rope.freq_base"), 10000.f);
    hp.rms_eps = f.get_f32(key("attention.layer_norm_rms_epsilon"), 1e-6f);
    hp.d_state = (int)f.get_u32(key("ssm.state_size"));
    hp.n_group = (int)f.get_u32(key("ssm.group_count"));
    hp.dt_rank = (int)f.get_u32(key("ssm.time_step_rank"));
    hp.d_inner = (int)f.get_u32(key("ssm.inner_size"));
    hp.conv_k = (int)f.get_u32(key("ssm.conv_kernel"));
    hp.full_attn_interval = (int)f.get_u32(key("full_attention_interval"), 4);
    hp.attn_scale = 1.0f / std::sqrt((float)hp.head_dim);
    qh.gdn_sigmoid_gate = true;
    if (const gguf_kv * sec = f.meta(key("rope.dimension_sections"))) {
        for (int i = 0; i < 4 && i < (int)sec->arr.size(); i++) {
            hp.rope_sections[i] = sec->arr[i].as_i32();
        }
    }
    // Qwen3.5/3.6's text model is Qwen3-VL-style: interleaved M-RoPE.
    hp.mrope_interleaved = 1;

    hp.n_expert = (int)f.get_u32(key("expert_count"));
    hp.n_expert_used = (int)f.get_u32(key("expert_used_count"));
    hp.n_ff_exp = (int)f.get_u32(key("expert_feed_forward_length"));
    hp.n_ff_shexp = (int)f.get_u32(key("expert_shared_feed_forward_length"));
    hp.expert_weights_scale = f.get_f32(key("expert_weights_scale"), 1.0f);
    hp.n_ff = hp.n_ff_shexp ? hp.n_ff_shexp : (int)f.get_u32(key("feed_forward_length"), 0);

    qh.hc_mult = (int)f.get_u32(key("hyper_connection.count"));
    qh.hc_low_rank = (int)f.get_u32(key("hyper_connection.low_rank"));
    qh.idx_n_head = (int)f.get_u32(key("attention.indexer.head_count"));
    qh.idx_head_dim = (int)f.get_u32(key("attention.indexer.key_length"));
    qh.idx_top_k = (int)f.get_u32(key("attention.indexer.top_k"));
    // The QSA layers must share one compress ratio; the reference requires the
    // budget to be an exact multiple of it.
    qh.idx_kpool = 0;
    if (const gguf_kv * cr = f.meta(key("attention.compress_ratios"))) {
        for (const gguf_kv & e : cr->arr) {
            const uint32_t r = e.as_u32();
            if (r == 0) {
                continue;
            }
            if (qh.idx_kpool != 0 && (uint32_t)qh.idx_kpool != r) {
                throw std::runtime_error("qwen4exp: QSA layers use different compress ratios");
            }
            qh.idx_kpool = (int)r;
        }
    }
    if (qh.idx_kpool > 1 && qh.idx_top_k % qh.idx_kpool != 0) {
        throw std::runtime_error("qwen4exp: indexer top_k is not a multiple of the compress ratio");
    }

    qh.ple_layer = -1;
    if (const gguf_kv * pl = f.meta(key("ple.layers"))) {
        if (!pl->arr.empty()) {
            qh.ple_layer = pl->arr[0].as_i32();
        }
    }
    if (qh.ple_layer >= 0) {
        qh.ple_ngram = (int)f.get_u32(key("ple.ngram_size"));
        qh.ple_heads_per_ngram = (int)f.get_u32(key("ple.heads_per_ngram"));
        qh.ple_conv = (int)f.get_u32(key("ple.conv_kernel"));
        qh.ple_eos = (int)f.get_u32(key("ple.eos_token_id"));
        qh.ple_image = (int)f.get_u32(key("ple.image_token_id"), qh.ple_eos);
        qh.ple_head_dim = (int)f.get_u32(key("embedding_length_per_layer_input"));
        qh.ple_n_heads = (qh.ple_ngram - 1) * qh.ple_heads_per_ngram;
        if (qh.ple_n_heads <= 0 || qh.ple_n_heads > 64 || qh.ple_head_dim <= 0) {
            throw std::runtime_error("qwen4exp: unsupported PLE head geometry");
        }
        const gguf_kv * mult = require_meta(f, key("ple.layer_multipliers"));
        const gguf_kv * off = require_meta(f, key("ple.head_offsets"));
        const gguf_kv * voc = require_meta(f, key("ple.head_vocab_sizes"));
        if ((int)mult->arr.size() < qh.ple_ngram || (int)off->arr.size() < qh.ple_n_heads
            || (int)voc->arr.size() < qh.ple_n_heads) {
            throw std::runtime_error("qwen4exp: PLE hash constant arrays are too short");
        }
        for (int i = 0; i < qh.ple_ngram; i++) {
            qh.ple_mult[i] = (int64_t)mult->arr[(size_t)i].u64;
        }
        for (int i = 0; i < qh.ple_n_heads; i++) {
            qh.ple_off[i] = off->arr[(size_t)i].as_u32();
            qh.ple_vocab[i] = voc->arr[(size_t)i].as_u32();
        }
    }

    const auto * toks = f.meta("tokenizer.ggml.tokens");
    hp.n_vocab = toks ? (int)toks->arr.size() : 0;

    m.tok_embd = bind_tensor(f, "token_embd.weight");
    if (f.find("output.weight")) {
        m.output = bind_tensor(f, "output.weight");
    } else {
        m.output = m.tok_embd;
    }
    m.output_norm = nullptr; // the final hyper-connection mixer carries the norm
    m.tok_embd_row_bytes = ggml_row_bytes(m.tok_embd.type, hp.n_embd);

    m.extras = std::make_unique<qwen4exp_model_extras>();
    qwen4exp_model_extras & MX = q4_model(m);
    MX.hc_head.norm = bind_f32(f, "output_hc_norm.weight");
    MX.hc_head.down = bind_tensor(f, "output_hc_down.weight");
    MX.hc_head.up = bind_tensor(f, "output_hc_up.weight");
    if (qh.ple_layer >= 0) {
        MX.ple_table = bind_tensor(f, "per_layer_token_embd.weight");
    }

    m.layers.resize(hp.n_layer);
    m.gdn_layer_index.assign(hp.n_layer, -1);
    int gdn_count = 0;
    // One qwen4exp block's tensor slots.  Shared by the 40 trunk layers and the
    // bundled NextN block (`blk.<n_layer>`, which is full attention even though
    // the periodic formula would call it recurrent).  The draft is bound into a
    // layer_t held outside `m.layers`, so `hp.n_layer` and every main-forward /
    // upload loop stay at 40.
    auto bind_layer = [&](const gguf_file & src, int il, layer_t & L, bool recurrent) {
        const std::string pre = "blk." + std::to_string(il) + ".";
        L.recurrent = recurrent;
        L.extras = std::make_unique<qwen4exp_layer>();
        qwen4exp_layer & X = q4_layer(L);
        X.hc_attn.norm = bind_f32(src, pre + "hc_attn_norm.weight");
        // The converter may fuse each pair of matmuls that read the same input
        // into one [a | b] tensor: hc_attn_down|hc_attn_inject ->
        // hc_*_down_inject, and (below) attn_qkv|attn_gate -> attn_qkv_gate and
        // ssm_beta|ssm_alpha -> ssm_beta_alpha.  A row slice of the merged
        // tensor is the same weight the separate file stores (ggml rows are
        // contiguous), so bind it as an interior-pointer `wt`; the split files
        // and the merged files then load through the same slots.
        auto bind_pair = [&](const char * merged, const char * a, const char * b, int64_t n_a, int64_t n_b,
                             wt & wa, wt & wb) {
            if (src.find(pre + merged)) {
                wa = bind_tensor_rows(src, pre + merged, 0, n_a);
                wb = bind_tensor_rows(src, pre + merged, n_a, n_b);
            } else {
                wa = bind_tensor(src, pre + a);
                wb = bind_tensor(src, pre + b);
            }
        };
        bind_pair("hc_attn_down_inject.weight", "hc_attn_down.weight", "hc_attn_inject.weight", qh.hc_low_rank,
                  qh.hc_mult, X.hc_attn.down, X.hc_attn.inject);
        X.hc_attn.up = bind_tensor(src, pre + "hc_attn_up.weight");
        X.hc_ffn.norm = bind_f32(src, pre + "hc_ffn_norm.weight");
        bind_pair("hc_ffn_down_inject.weight", "hc_ffn_down.weight", "hc_ffn_inject.weight", qh.hc_low_rank,
                  qh.hc_mult, X.hc_ffn.down, X.hc_ffn.inject);
        X.hc_ffn.up = bind_tensor(src, pre + "hc_ffn_up.weight");

        if (recurrent) {
            if (il < (int)m.gdn_layer_index.size()) {
                m.gdn_layer_index[(size_t)il] = gdn_count++;
            }
            if (src.find(pre + "attn_qkv_gate.weight")) {
                // [qkv | z] merged: qkv rows are 2*d_state*n_group + dt_rank*d_state,
                // the z (gate) rows are d_inner.
                const int64_t n_qkv = 2LL * hp.d_state * hp.n_group + (int64_t)hp.dt_rank * hp.d_state;
                L.wqkv = bind_tensor_rows(src, pre + "attn_qkv_gate.weight", 0, n_qkv);
                L.wgate = bind_tensor_rows(src, pre + "attn_qkv_gate.weight", n_qkv, hp.d_inner);
            } else {
                L.wqkv = bind_tensor(src, pre + "attn_qkv.weight");
                L.wgate = bind_tensor(src, pre + "attn_gate.weight");
            }
            bind_pair("ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight", hp.dt_rank, hp.dt_rank,
                      L.ssm_beta, L.ssm_alpha);
            L.ssm_out = bind_tensor(src, pre + "ssm_out.weight");
            L.ssm_a = bind_f32(src, pre + "ssm_a");
            L.ssm_dt = bind_f32(src, pre + "ssm_dt.bias");
            L.ssm_norm = bind_f32(src, pre + "ssm_norm.weight");
            L.ssm_conv1d = bind_f32(src, pre + "ssm_conv1d.weight");
        } else {
            L.wq = bind_tensor(src, pre + "attn_q.weight");
            L.wk = bind_tensor(src, pre + "attn_k.weight");
            L.wv = bind_tensor(src, pre + "attn_v.weight");
            L.wo = bind_tensor(src, pre + "attn_output.weight");
            L.q_norm = bind_f32(src, pre + "attn_q_norm.weight");
            L.k_norm = bind_f32(src, pre + "attn_k_norm.weight");
            X.idx.q_proj = bind_tensor(src, pre + "indexer.q_proj.weight");
            X.idx.k_proj = bind_tensor(src, pre + "indexer.k_proj.weight");
            X.idx.q_norm = bind_f32(src, pre + "indexer.q_norm.weight");
            X.idx.k_norm = bind_f32(src, pre + "indexer.k_norm.weight");
        }

        if (il == qh.ple_layer) {
            X.ple.key = bind_tensor(src, pre + "ple_key.weight");
            X.ple.value = bind_tensor(src, pre + "ple_value.weight");
            X.ple.norm_key = bind_f32(src, pre + "ple_norm_key.weight");
            X.ple.norm_query = bind_f32(src, pre + "ple_norm_query.weight");
            X.ple.norm_conv = bind_f32(src, pre + "ple_norm_conv.weight");
            X.ple.conv = bind_float(src, pre + "ple_conv1d.weight");
        }

        // shared expert -> the ordinary dense FFN slots, as in qwen35moe
        L.ffn_gate = bind_tensor(src, pre + "ffn_gate_shexp.weight");
        L.ffn_up = bind_tensor(src, pre + "ffn_up_shexp.weight");
        L.ffn_down = bind_tensor(src, pre + "ffn_down_shexp.weight");
        L.moe.gate_exps = bind_moe(src, pre + "ffn_gate_exps.weight");
        L.moe.up_exps = bind_moe(src, pre + "ffn_up_exps.weight");
        L.moe.down_exps = bind_moe(src, pre + "ffn_down_exps.weight");
        const gguf_tensor_info * gi = src.find(pre + "ffn_gate_inp.weight");
        if (!gi) {
            throw std::runtime_error("missing tensor: " + pre + "ffn_gate_inp.weight");
        }
        L.moe.gate_inp = gi->data;
        L.moe.gate_inp_type = gi->type;
        const gguf_tensor_info * gs = src.find(pre + "ffn_gate_inp_shexp.weight");
        if (!gs) {
            throw std::runtime_error("missing tensor: " + pre + "ffn_gate_inp_shexp.weight");
        }
        L.moe.gate_inp_shexp = gs->data;
        L.moe.gate_inp_shexp_type = gs->type;
    };
    for (int il = 0; il < hp.n_layer; il++) {
        bind_layer(f, il, m.layers[(size_t)il], hp.is_recr(il));
    }

    // Bundled NextN draft block.  Present in Qwen4-35B-A3B (block_count 41,
    // nextn_predict_layers 1); a file whose NextN head ships as a separate GGUF
    // (the 104 GiB reference) has no blk.<n_layer>.nextn.* tensors and leaves
    // `has_draft` false, exactly like a file with nextn_predict_layers 0.  The
    // block is full attention (the file's recurrent_layers[40] is 0 and its
    // compress ratio is 4), NOT the periodic formula's recurrent.
    // Optional sidecar: the same NextN block in a sharper quantisation
    // (`mtp-Qwen4-35B-A3B-Q8_0.gguf`).  It owns its mmap; the extras hold it
    // alive.  The trunk's token_embd/output are still used, so only the draft
    // block's own quantisation changes.
    const gguf_file * dsrc = &f;
    bool sidecar = false;
    const char * fenv = si::env::str("PF_Q4_MTP_DRAFT_FILE");
    std::string dpath_s = (fenv && fenv[0]) ? std::string(fenv) : std::string();
    const bool explicit_file = !dpath_s.empty();
    const bool want_draft = si::env::flag("PF_Q4_MTP_DRAFT") || explicit_file;
    // A requested MTP run prefers the sharper Q8_0 sidecar when it is present
    // next to the trunk, even if PF_Q4_MTP_DRAFT_FILE was not spelled out.
    // Explicit PF_Q4_MTP_DRAFT_FILE always wins (and a geometry mismatch is an
    // error); an auto-detected candidate that fails to load or match falls back
    // to the bundled blk.<n_layer> block.
    std::string auto_sidecar_err;
    if (want_draft && dpath_s.empty() && !f.source_path.empty()) {
        std::error_code ec;
        const std::filesystem::path tp(f.source_path);
        std::filesystem::path dir = tp.parent_path();
        if (dir.empty()) {
            dir = ".";
        }
        if (std::filesystem::is_directory(dir, ec)) {
            std::vector<std::string> cands;
            for (const auto & de : std::filesystem::directory_iterator(dir, ec)) {
                if (!de.is_regular_file(ec)) {
                    continue;
                }
                const std::string name = de.path().filename().string();
                std::string low = name;
                for (char & c : low) {
                    c = (char)std::tolower((unsigned char)c);
                }
                if (low.rfind("mtp", 0) != 0 || low.size() < 8 || low.compare(low.size() - 5, 5, ".gguf") != 0) {
                    continue;
                }
                cands.push_back(de.path().string());
            }
            auto score = [](const std::string & name) {
                std::string low = name;
                for (char & c : low) {
                    c = (char)std::tolower((unsigned char)c);
                }
                const bool q8 = low.find("q8_0") != std::string::npos || low.find("q8") != std::string::npos;
                return q8 ? 0 : 1;
            };
            std::sort(cands.begin(), cands.end(), [&](const std::string & a, const std::string & b) {
                const int sa = score(a), sb = score(b);
                if (sa != sb) {
                    return sa < sb;
                }
                return a < b;
            });
            if (!cands.empty()) {
                dpath_s = cands.front();
            }
        }
    }
    if (want_draft && !dpath_s.empty()) {
        bool ok = true;
        std::string err;
        std::shared_ptr<gguf_file> sf;
        try {
            sf = std::make_shared<gguf_file>();
            sf->load(dpath_s);
            if (sf->get_u32("qwen4exp.embedding_length") != (uint32_t)hp.n_embd
                || sf->get_u32("qwen4exp.hyper_connection.count") != (uint32_t)qh.hc_mult
                || sf->get_u32("qwen4exp.hyper_connection.low_rank") != (uint32_t)qh.hc_low_rank) {
                err = "draft geometry does not match the trunk";
                ok = false;
            }
        } catch (const std::exception & ex) {
            err = ex.what();
            ok = false;
        }
        if (!ok) {
            if (explicit_file) {
                throw std::runtime_error("PF_Q4_MTP_DRAFT_FILE: " + err);
            }
            auto_sidecar_err = err;
            si::logf("[q4mtp] sidecar candidate %s ignored (%s) - using bundled draft\n", dpath_s.c_str(),
                     err.c_str());
            dpath_s.clear();
        } else {
            MX.draft_file = sf;
            MX.draft_path = dpath_s;
            dsrc = sf.get();
            sidecar = true;
            si::logf("[q4mtp] draft sidecar: %s\n", dpath_s.c_str());
        }
    }
    (void)auto_sidecar_err;
    if (want_draft && (sidecar || n_layer_nextn > 0)) {
        const std::string dpre = "blk." + std::to_string(hp.n_layer) + ".";
        if (dsrc->find(dpre + "nextn.eh_proj.weight")) {
            MX.draft_layer = std::make_unique<layer_t>();
            bind_layer(*dsrc, hp.n_layer, *MX.draft_layer, /*recurrent=*/false);
            MX.draft_eh_proj = bind_tensor(*dsrc, dpre + "nextn.eh_proj.weight");
            MX.draft_enorm = bind_f32(*dsrc, dpre + "nextn.enorm.weight");
            MX.draft_hnorm = bind_f32(*dsrc, dpre + "nextn.hnorm.weight");
            // The NextN block's own HC head (the analogue of output_hc_*): the
            // draft's final HC residual collapses through this before the shared
            // LM head.
            MX.draft_head.norm = bind_f32(*dsrc, dpre + "nextn.hc_head_norm.weight");
            MX.draft_head.down = bind_tensor(*dsrc, dpre + "nextn.hc_head_down.weight");
            MX.draft_head.up = bind_tensor(*dsrc, dpre + "nextn.hc_head_up.weight");
            MX.draft_head.inject = wt{}; // hc_wt::ok() requires inject; the head has none
            MX.has_draft = true;
            // The model-owned MTP path binds its draft in the extras, not in
            // model::mtp; advertise it to the generic MTP gates so a requested
            // --mtp does not print "model has no NextN layer - MTP disabled".
            m.has_mtp = true;
        }
    }
}


} // namespace arch

// Loader geometry vs the declarative profile (the generic validate_model_profile
// used to carry this inline for qwen4exp).
void qwen4exp_hparams::validate_profile(const hparams & hp, const model_profile & prof) const {
    (void)hp;
    const qwen4exp_hparams & qh = *this;
    auto expect = [&](const char * what, long got, long want) {
        if (got != want) {
            throw std::runtime_error("model profile " + std::string(prof.key) + ": " + what + " is " +
                                     std::to_string(got) + " in the GGUF but " + std::to_string(want) + " in the profile");
        }
    };
    expect("hyper-connection streams", qh.hc_mult, prof.residual.streams);
    // low_rank is a per-FILE geometry fact (the 104 GiB Qwen3.8-Flash-Next uses
    // 320, Qwen4-35B-A3B uses 256), so the profile leaves it 0 = "whatever the
    // file says" and it never gates the load.  It is read at run time from
    // q4_hp(hp).hc_low_rank, never from the profile.
    if (prof.residual.low_rank != 0) {
        expect("hyper-connection low rank", qh.hc_low_rank, prof.residual.low_rank);
    }
    expect("QSA top-k", qh.idx_top_k, prof.extras.qsa_top_k);
    expect("QSA pool", qh.idx_kpool, prof.extras.qsa_pool);
    expect("QSA indexer heads", qh.idx_n_head, prof.extras.idx_heads);
    expect("QSA indexer head_dim", qh.idx_head_dim, prof.extras.idx_head_dim);
}

} // namespace si
