// Qwen4-35B-A3B NextN draft head, phase 1.
//
// The loader binds the bundled `blk.<n_layer>` (a full-attention qwen4exp
// block) and its `nextn.*` projection/head tensors into the model extras.  This
// file runs that block on the host with the same kernels the `--device cpu`
// qwen4exp path uses:
//
//   cat_s = [ RMSNorm(enorm, emb(t_p)) ;
//             RMSNorm_global(hnorm, h_{p-1})_s ]        (h = trunk HC residual)
//   res[s] = eh_proj(cat_s)                            (one row per stream)
//   res = hc_combine(res, attn(hc_mix(res)), inject)
//   res = hc_combine(res, moe(hc_mix(res)),  inject)
//   out = hc_mix(nextn.hc_head, res)           // n_embd
//   logits = output(out)
//
// `hnorm` uses ONE RMS statistic over the whole hc*n_embd residual (as the
// reference MTP does) while the gamma is per stream; mean-pooling the streams
// before the projection is the documented way to destroy acceptance.  The
// embedding norm is its own RMS over n_embd and is shared by every stream.
//
// No math is reimplemented: the HC norm/mix/combine, attention/RoPE, the routed
// and shared MoE and the GEMVs all come from src/backend/cpu/kernels.  The only
// new code is the orchestration of one qwen4exp layer and its NextN input/head.
//
// The draft's K/V is a private f32 paged pool (identity block table, one slot)
// that the CPU attention kernels consume unchanged.  At the contexts measured
// here QSA selects every key, so the dense path is the block's own arithmetic.
#include "arch/qwen4exp/mtp.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "engine.h"
#include "model/arch/qwen4exp/accessors.h"
#include "model/arch/qwen4exp/hparams.h"
#include "backend/cpu/cpu_types.h"
#include "common/quant.h"

namespace si {

namespace {

constexpr int kDraftBlk = 32; // = kCpuBlk in backend/cpu/kernels/common.h

const qwen4exp_model_extras & mx_of(const engine & e) {
    return q4_model(e.m);
}

void gemv1(const wt & w, const float * x, int xs, float * out, int os, const float * act_up = nullptr) {
    cpu_gemv_seg s{};
    s.w = w.data;
    s.type = w.type;
    s.K = w.K;
    s.n_rows = w.N;
    s.x = x;
    s.x_stride = xs;
    s.act_up = act_up;
    s.out = out;
    s.out_stride = os;
    s.alpha = 1.0f;
    cpu_gemv_group(w.type, &s, 1, w.N, 1, 0, 0, 0);
}

// The HC block mixer (norm -> low-rank gate -> silu -> up -> inject+mix), the
// same sequence q4_forward's hc_mix lambda runs on the CPU backend.
void hc_mix(const hparams & hp, q4_mtp_state & st, const hc_wt & H, float * inj, float * mixed) {
    const int hc = st.hc;
    const int n_embd = st.n_embd;
    const int hc_dim = st.hc_dim;
    const int lr = st.low_rank;
    cpu_q4_hc_norm(st.res.data(), H.norm, st.xn.data(), nullptr, 1, n_embd, hc, hp.rms_eps);
    gemv1(H.down, st.xn.data(), hc_dim, st.lo.data(), lr);
    cpu_q4_silu_scaled(st.lo.data(), lr, 1.0f / (float)hc);
    cpu_q4_up_gemv(H.up.data, H.up.type, st.lo.data(), lr, st.gate.data(), hc_dim, 1, lr, hc_dim);
    gemv1(H.inject, st.xn.data(), hc_dim, inj, hc);
    cpu_q4_hc_mix(st.xn.data(), st.gate.data(), mixed, nullptr, 1, n_embd, hc);
}

// One draft block row.  `with_head` adds nextn.hc_head + the shared LM head.
void run_block(engine & e, q4_mtp_state & st, int32_t tok, const float * h_prev, int pos, bool with_head,
               float * out_logits, float * out_h) {
    const hparams & hp = e.m.hp;
    const qwen4exp_model_extras & MX = mx_of(e);
    const layer_t & L = *MX.draft_layer;
    const int n_embd = st.n_embd;
    const int hc = st.hc;
    const int hc_dim = st.hc_dim;

    // 1. NextN input: per stream, [ enorm(emb(t_p)) ; hnorm_s(h_{p-1}) ], where
    // the hidden norm is one RMS statistic over the whole hc*n_embd residual
    // and the gammas are per stream (nextn.hnorm is [hc*n_embd]).
    {
        const wt & te = e.m.tok_embd;
        const uint8_t * row = (const uint8_t *)te.data + (size_t)tok * (size_t)e.m.tok_embd_row_bytes;
        dequantize_row(te.type, row, st.emb.data(), n_embd);
        cpu_q4_hc_norm(st.emb.data(), MX.draft_enorm, st.cat.data(), nullptr, 1, n_embd, 1, hp.rms_eps);
        float rms = 0.0f;
        if (h_prev) {
            double ss = 0.0;
            for (int i = 0; i < hc_dim; i++) {
                ss += (double)h_prev[i] * h_prev[i];
            }
            rms = (float)(1.0 / std::sqrt(ss / (double)hc_dim + (double)hp.rms_eps));
        }
        for (int s = 0; s < hc; s++) {
            float * half = st.cat.data() + n_embd;
            if (h_prev) {
                for (int c = 0; c < n_embd; c++) {
                    const size_t i = (size_t)s * n_embd + c;
                    half[c] = h_prev[i] * rms * MX.draft_hnorm[i];
                }
            } else {
                std::memset(half, 0, (size_t)n_embd * sizeof(float));
            }
            gemv1(MX.draft_eh_proj, st.cat.data(), 2 * n_embd, st.res.data() + (size_t)s * n_embd, n_embd);
        }
    }

    // 2. The HC residual is the per-stream projection just computed.

    // 3. HC attention mix + full attention + HC combine.
    hc_mix(hp, st, q4_layer(L).hc_attn, st.inj.data(), st.mixed.data());
    gemv1(L.wq, st.mixed.data(), n_embd, st.qbuf.data(), st.n_head * 2 * st.head_dim);
    gemv1(L.wk, st.mixed.data(), n_embd, st.kbuf.data(), st.n_head_kv * st.head_dim);
    gemv1(L.wv, st.mixed.data(), n_embd, st.vbuf.data(), st.n_head_kv * st.head_dim);

    float * kpool = (st.use_cycle ? st.cyc_k : st.kv_k).data();
    float * vpool = (st.use_cycle ? st.cyc_v : st.kv_v).data();
    cpu_step_info info{};
    info.n_rows = 1;
    info.n_real = 1;
    info.tpb = kDraftBlk;
    info.pos[0] = pos;
    info.slot[0] = 0;
    info.active[0] = 1;
    info.mrope_on = 0;
    cpu_qk_norm_rope(st.qbuf.data(), st.kbuf.data(), st.vbuf.data(), L.q_norm, L.k_norm, kpool, vpool,
                     st.tables.data(), &info, st.n_head, st.n_head_kv, st.head_dim, st.n_rot, hp.rope_base, nullptr,
                     1.0f, hp.rms_eps, st.max_blocks, 1, 1, cpu_kv_dtype::f32, cpu_kv_dtype::f32, nullptr, nullptr);
    cpu_attn(st.qbuf.data(), st.qbuf.data(), kpool, vpool, nullptr, st.tables.data(), st.n_head, st.n_head_kv,
             st.head_dim, 1, &info, hp.attn_scale, st.max_blocks, 1, 1, st.attn.data(), cpu_kv_dtype::f32,
             cpu_kv_dtype::f32, nullptr, nullptr);
    gemv1(L.wo, st.attn.data(), st.n_head * st.head_dim, st.block.data(), n_embd);
    cpu_q4_hc_combine(st.res.data(), st.block.data(), st.inj.data(), nullptr, 1, n_embd, hc);

    // 4. HC FFN mix + routed/shared MoE + HC combine.
    hc_mix(hp, st, q4_layer(L).hc_ffn, st.inj.data(), st.mixed.data());
    {
        cpu_moe CM{};
        CM.gate_exps = {(const char *)L.moe.gate_exps.data, L.moe.gate_exps.type, L.moe.gate_exps.K, L.moe.gate_exps.N,
                        L.moe.gate_exps.plane_bytes};
        CM.up_exps = {(const char *)L.moe.up_exps.data, L.moe.up_exps.type, L.moe.up_exps.K, L.moe.up_exps.N,
                      L.moe.up_exps.plane_bytes};
        CM.down_exps = {(const char *)L.moe.down_exps.data, L.moe.down_exps.type, L.moe.down_exps.K,
                        L.moe.down_exps.N, L.moe.down_exps.plane_bytes};
        CM.gate_inp = L.moe.gate_inp;
        CM.gate_inp_type = L.moe.gate_inp_type;
        CM.gate_inp_shexp = L.moe.gate_inp_shexp;
        CM.gate_inp_shexp_type = L.moe.gate_inp_shexp_type;
        CM.n_expert = st.n_expert;
        CM.top_k = st.top_k;
        CM.n_ff_exp = hp.n_ff_exp;
        CM.n_embd = n_embd;
        cpu_moe_route(st.mixed.data(), n_embd, CM.gate_inp, CM.gate_inp_type, 1, n_embd, st.n_expert, st.top_k,
                      st.logits_moe.data(), st.ids.data(), st.wts.data(), true);
        cpu_moe_experts(CM, st.mixed.data(), n_embd, 1, st.top_k, st.ids.data(), nullptr, st.acc.data(), n_embd, true);
        std::memset(st.block.data(), 0, (size_t)n_embd * sizeof(float));
        cpu_moe_reduce(st.acc.data(), st.wts.data(), st.top_k, 1, n_embd, n_embd, st.block.data(), n_embd);
        // shared expert (dense): gate/up, then a silu-gated down, then the
        // per-token sigmoid gate added to the routed result.
        gemv1(L.ffn_gate, st.mixed.data(), n_embd, st.sh.data(), 2 * st.n_ff);
        gemv1(L.ffn_up, st.mixed.data(), n_embd, st.sh.data() + st.n_ff, 2 * st.n_ff);
        gemv1(L.ffn_down, st.sh.data(), 2 * st.n_ff, st.shout.data(), n_embd, st.sh.data() + st.n_ff);
        cpu_moe_epilogue(st.mixed.data(), n_embd, L.moe.gate_inp_shexp, L.moe.gate_inp_shexp_type, 1, n_embd,
                         st.shout.data(), n_embd, st.block.data(), n_embd);
    }
    cpu_q4_hc_combine(st.res.data(), st.block.data(), st.inj.data(), nullptr, 1, n_embd, hc);

    if (out_h) {
        std::memcpy(out_h, st.res.data(), (size_t)hc_dim * sizeof(float));
    }
    if (!with_head) {
        return;
    }

    // 5. nextn.hc_head (the draft's own output mixer) + the shared LM head.
    {
        const hc_wt & H = MX.draft_head;
        cpu_q4_hc_norm(st.res.data(), H.norm, st.xn.data(), nullptr, 1, n_embd, hc, hp.rms_eps);
        gemv1(H.down, st.xn.data(), hc_dim, st.lo.data(), st.low_rank);
        cpu_q4_silu_scaled(st.lo.data(), st.low_rank, 1.0f / (float)hc);
        cpu_q4_up_gemv(H.up.data, H.up.type, st.lo.data(), st.low_rank, st.gate.data(), hc_dim, 1, st.low_rank, hc_dim);
        cpu_q4_hc_mix(st.xn.data(), st.gate.data(), st.hout.data(), nullptr, 1, n_embd, hc);
        gemv1(e.m.output, st.hout.data(), n_embd, out_logits, st.n_vocab);
    }
}

} // namespace

bool q4_mtp_enabled(const engine & e) {
    return e.m.extras && e.m.extras->k == arch_model_extras::kind::qwen4exp && mx_of(e).has_draft
           && qwen4exp_model_extras::draft_requested();
}

void q4_mtp_init(engine & e, q4_mtp_state & st, int cap) {
    const hparams & hp = e.m.hp;
    if (!q4_mtp_enabled(e)) {
        throw std::runtime_error("q4_mtp_init: no NextN draft block (or PF_Q4_MTP_DRAFT is off)");
    }
    const qwen4exp_hparams & qh = q4_hp(hp);
    st.cap = cap;
    st.hc = qh.hc_mult;
    st.hc_dim = st.hc * hp.n_embd;
    st.low_rank = qh.hc_low_rank;
    st.n_embd = hp.n_embd;
    st.n_head = hp.n_head;
    st.n_head_kv = hp.n_head_kv;
    st.head_dim = hp.head_dim;
    st.n_vocab = hp.n_vocab;
    st.n_rot = hp.n_rot;
    st.n_ff = hp.n_ff;
    st.n_expert = hp.n_expert;
    st.top_k = hp.n_expert_used;
    st.max_blocks = (cap + kDraftBlk - 1) / kDraftBlk + 1;
    const size_t kv_n = (size_t)st.max_blocks * (size_t)st.n_head_kv * (size_t)kDraftBlk * (size_t)st.head_dim;
    st.kv_k.assign(kv_n, 0.0f);
    st.kv_v.assign(kv_n, 0.0f);
    st.cyc_k.assign(kv_n, 0.0f);
    st.cyc_v.assign(kv_n, 0.0f);
    st.tables.resize((size_t)st.max_blocks);
    for (int i = 0; i < st.max_blocks; i++) {
        st.tables[(size_t)i] = i;
    }
    st.emb.assign((size_t)st.n_embd, 0.0f);
    st.cat.assign((size_t)2 * st.n_embd, 0.0f);
    st.res.assign((size_t)st.hc_dim, 0.0f);
    st.xn.assign((size_t)st.hc_dim, 0.0f);
    st.lo.assign((size_t)st.low_rank, 0.0f);
    st.gate.assign((size_t)st.hc_dim, 0.0f);
    st.inj.assign((size_t)st.hc, 0.0f);
    st.mixed.assign((size_t)st.n_embd, 0.0f);
    st.qbuf.assign((size_t)st.n_head * 2 * st.head_dim, 0.0f);
    st.kbuf.assign((size_t)st.n_head_kv * st.head_dim, 0.0f);
    st.vbuf.assign((size_t)st.n_head_kv * st.head_dim, 0.0f);
    st.attn.assign((size_t)st.n_head * st.head_dim, 0.0f);
    st.block.assign((size_t)st.n_embd, 0.0f);
    st.sh.assign((size_t)2 * st.n_ff, 0.0f);
    st.shout.assign((size_t)st.n_embd, 0.0f);
    st.logits_moe.assign((size_t)st.n_expert, 0.0f);
    st.acc.assign((size_t)st.top_k * st.n_embd, 0.0f);
    st.hout.assign((size_t)st.n_embd, 0.0f);
    st.logits.assign((size_t)st.n_vocab, 0.0f);
    st.ids.assign((size_t)st.top_k, 0);
    st.wts.assign((size_t)st.top_k, 0.0f);
    st.use_cycle = false;
}

void q4_mtp_capture_residual(engine & e, float * out) {
    const float * src = e.q4x_.q4b_[0].res;
    const size_t bytes = (size_t)q4_hp(e.m.hp).hc_mult * (size_t)e.m.hp.n_embd * sizeof(float);
    if (e.multi_dev && !e.dev_kind_.empty() && e.dev_kind_[0] == 1) {
        std::memcpy(out, src, bytes);
    } else {
        e.dev_queue(0).memcpy(out, src, bytes).wait();
    }
}

void q4_mtp_commit(engine & e, q4_mtp_state & st, int32_t tok, const float * h_prev, int pos) {
    st.use_cycle = false;
    run_block(e, st, tok, h_prev, pos, /*with_head=*/false, nullptr, nullptr);
}

void q4_mtp_cycle_begin(engine & e, q4_mtp_state & st) {
    (void)e;
    st.cyc_k = st.kv_k;
    st.cyc_v = st.kv_v;
    st.use_cycle = true;
}

void q4_mtp_step(engine & e, q4_mtp_state & st, int32_t tok, const float * h_prev, int pos, float * logits,
                 float * h_out) {
    run_block(e, st, tok, h_prev, pos, /*with_head=*/true, logits ? logits : st.logits.data(), h_out);
}

void q4_normal_head(engine & e, const float * h_res, float * logits) {
    const hparams & hp = e.m.hp;
    const qwen4exp_model_extras & MX = mx_of(e);
    const int hc = q4_hp(hp).hc_mult;
    const int n_embd = hp.n_embd;
    const int hc_dim = hc * n_embd;
    const int lr = q4_hp(hp).hc_low_rank;
    std::vector<float> xn((size_t)hc_dim), lo((size_t)lr), gate((size_t)hc_dim), out((size_t)n_embd);
    const hc_wt & H = MX.hc_head;
    cpu_q4_hc_norm(h_res, H.norm, xn.data(), nullptr, 1, n_embd, hc, hp.rms_eps);
    gemv1(H.down, xn.data(), hc_dim, lo.data(), lr);
    cpu_q4_silu_scaled(lo.data(), lr, 1.0f / (float)hc);
    cpu_q4_up_gemv(H.up.data, H.up.type, lo.data(), lr, gate.data(), hc_dim, 1, lr, hc_dim);
    cpu_q4_hc_mix(xn.data(), gate.data(), out.data(), nullptr, 1, n_embd, hc);
    gemv1(e.m.output, out.data(), n_embd, logits, hp.n_vocab);
}

} // namespace si
