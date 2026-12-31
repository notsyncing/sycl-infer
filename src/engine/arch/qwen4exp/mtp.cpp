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
#include "engine/tg_progress.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <cstddef>
#include <stdexcept>

#include "engine.h"
#include "device/device_profile.h"
#include "model/arch/qwen4exp/accessors.h"
#include "model/arch/qwen4exp/hparams.h"
#include "backend/cpu/cpu_types.h"
#include "backend/gpu/kernels/kv_type.h"
#include "common/quant.h"
#include "common/w4.h"
#include "sampler.h"

namespace si {

// Draft-step dense attention split count.  The draft block has the same
// 16-head / head_dim-256 f16 geometry as the trunk decode attention, so use
// the device profile's decode split schedule (A770: min 16, 16*sqrt(depth/50),
// capped 64).  The old (nkv+511)/512 schedule gave 2 splits at 1k keys, far
// below the profile's 64-split occupancy optimum and the verify path's
// one-split-per-32-keys schedule.
static int mtp_draft_attn_nsp(const engine & e, int dev, int nkv) {
    int nsp = std::min(std::max((nkv + 511) / 512, 1), 64);
    const si::dev::profile & adp = si::dev::for_queue(e.dev_queue(dev));
    if (adp.decode.attn_nsp_depth != 0 && adp.attn.dec_nsp_depth_base > 0 && adp.attn.dec_nsp_depth_div > 0) {
        const int ddiv = std::max(1, adp.attn.dec_nsp_depth_div);
        int kk = (int)std::lround(std::sqrt(std::max(1, nkv) / (double)ddiv));
        if (kk < 1) {
            kk = 1;
        }
        nsp = std::max(std::max(1, adp.attn.dec_nsp_min), adp.attn.dec_nsp_depth_base * kk);
    }
    return std::max(1, std::min(nsp, 64));
}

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
    return e.mp_ && e.mp_->spec.mtp_owned && e.m.extras && e.m.extras->k == arch_model_extras::kind::qwen4exp
           && mx_of(e).has_draft && qwen4exp_model_extras::draft_requested();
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

// ---------------------------------------------------------------------------
// Phase 2: the GPU draft step (see mtp.h).
namespace {

constexpr int kDraftBlkGpu = 32;

void *gpu_alloc(sycl::queue & q, size_t bytes) {
    if (bytes == 0) {
        bytes = 1;
    }
    void * p = sycl::malloc_device(bytes, q);
    if (!p) {
        throw std::runtime_error("q4 mtp gpu: device alloc failed");
    }
    return p;
}

void *mtp_alloc(engine & e, q4_mtp_gpu_state & st, int dev, size_t bytes) {
    if (bytes == 0) {
        bytes = 1;
    }
    void * p = gpu_alloc(e.dev_queue(dev), bytes);
    if ((size_t)dev >= st.alloc_dev.size()) {
        st.alloc_dev.resize((size_t)dev + 1, 0);
    }
    if ((size_t)dev >= e.dev_used_bytes_.size()) {
        e.dev_used_bytes_.resize((size_t)dev + 1, 0);
    }
    st.alloc_dev[(size_t)dev] += bytes;
    e.dev_used_bytes_[(size_t)dev] += bytes;
    return p;
}
float *mtp_f32(engine & e, q4_mtp_gpu_state & st, int dev, size_t n) {
    return (float *)mtp_alloc(e, st, dev, n * sizeof(float));
}
int32_t *mtp_i32(engine & e, q4_mtp_gpu_state & st, int dev, size_t n) {
    return (int32_t *)mtp_alloc(e, st, dev, n * sizeof(int32_t));
}

compute_backend &mtp_be(engine & e, int dev) { return e.multi_dev ? *e.backends_[(size_t)dev] : e.backend(); }

// Draft KV ring storage type.  PF_Q4_MTP_DRAFT_KV=f16|i8|i4 forces the type
// for A/B; unset (or "auto") picks i4 when the device profile has the i4 QSA
// DPAS fast path and the draft head geometry is its 256-wide 8:1 GQA shape,
// otherwise i8.  f16 restores the historical ring byte-for-byte.
static kv_dtype_t mtp_draft_kv_type(engine & e, int dev) {
    const si::dev::profile & dp = si::dev::for_queue(e.dev_queue(dev));
    static const char * spec = si::env::str("PF_Q4_MTP_DRAFT_KV");
    if (spec && *spec && std::strcmp(spec, "auto") != 0) {
        kv_dtype_t t;
        if (kv_dtype_parse(spec, t) && (t == kv_dtype_t::f16 || t == kv_dtype_t::i8 || t == kv_dtype_t::i4)) {
            return t;
        }
        static bool warned = false;
        if (!warned) {
            warned = true;
            si::logf("[q4mtp] unknown PF_Q4_MTP_DRAFT_KV='%s' (f16|i8|i4) - using auto\n", spec);
        }
    }
    // Auto: i8 preserves f16-level draft acceptance (measured teacher-forced
    // 85.1% vs 84.8% at 512 tokens) while halving the ring; switch to i4 only
    // when the configured context exceeds 256k, where the i8 ring at 512k /
    // 1M crowds out full-residency MTP (measured 512k/1 slot: i8 ring 502.8
    // MiB fits with 176 MiB free, f16 ring 919.9 MiB fails; i4 ring 280.3
    // MiB leaves ~397 MiB free).
    const bool i4_geom = dp.attn.qsa_i4_dpas != 0 && e.m.hp.head_dim == 256
                         && e.m.hp.n_head == 8 * e.m.hp.n_head_kv;
    if (i4_geom && e.max_seq > 262144) {
        return kv_dtype_t::i4;
    }
    return kv_dtype_t::i8;
}

// Bytes of the KV value pool (K or V) for `blocks` 32-token blocks.  i4 packs
// two dimensions per byte; i8 one; f16 two.
static size_t mtp_kv_pool_bytes(size_t blocks, int n_head_kv, int head_dim, kv_dtype_t t) {
    const size_t elems = blocks * (size_t)n_head_kv * (size_t)kDraftBlkGpu * (size_t)head_dim;
    if (t == kv_dtype_t::i4) {
        return elems / 2;
    }
    if (t == kv_dtype_t::i8) {
        return elems;
    }
    return elems * sizeof(sycl::half);
}

// Elements (fp16 halves) of one scale plane: one scale per 32 head dims per
// (block, kv head, row), matching kv_row_scales()'s layout.
static size_t mtp_kv_scale_elems(size_t blocks, int n_head_kv, int head_dim) {
    return blocks * (size_t)n_head_kv * (size_t)kDraftBlkGpu * (size_t)(head_dim / 32);
}

// Draft QSA selector state updates.  The draft block is itself a qwen4exp
// attention layer with an indexer (the sidecar ships blk.40.indexer.*), so its
// intended sparse attention selects the same `top_k` pooled keys as the trunk.
// The indexer pool/ring must be fed every committed prompt token and every
// draft token in order; the draft KV ring uses the same overwrite-on-accept
// semantics, so a partial accept needs no separate rollback (positions past the
// accepted prefix are rewritten before they are ever visible).
static bool mtp_draft_qsa_enabled() {
    static const bool on = si::env::i32("PF_Q4_MTP_DRAFT_QSA", 1) != 0;
    return on;
}

static int mtp_draft_qsa_min_keys(const q4_mtp_gpu_state & st) {
    static const int env_min = si::env::i32("PF_Q4_MTP_DRAFT_QSA_MIN", -1);
    if (env_min >= 0) {
        return env_min;
    }
    const int top = st.idx_top_k > 0 ? st.idx_top_k : 2048;
    return std::max(4096, top);
}

static bool mtp_draft_qsa_sparse_at(const q4_mtp_gpu_state & st, int pos) {
    if (!st.idx_ok || !st.idx_used || !mtp_draft_qsa_enabled() || pos < 0) {
        return false;
    }
    return pos + 1 > mtp_draft_qsa_min_keys(st);
}

static void mtp_idx_commit_rows(q4_mtp_gpu_state & st, sycl::queue & q, const float * mixed, int pos0, int T) {
    if (!st.idx_ok || !st.idx_used || !mtp_draft_qsa_enabled() || T <= 0 || T > st.idx_kraw_cap) {
        return;
    }
    qsa_indexer_batch_launch(q, mixed, nullptr, st.idx_k_proj, st.n_embd, 0, st.idx_id, 0, 0.f, 0, nullptr,
                             nullptr, st.idx_kraw, st.eps, T);
    qsa_idx_update_batch_launch(q, st.idx_kraw, pos0, st.idx_ring, st.idx_pool, st.idx_poolf, st.idx_k_norm,
                                st.idx_id, st.idx_kp, st.n_rot, st.rope_base, st.eps, T);
}

// One draft-row indexer update when the dense attention path is still active:
// only the raw key is required so the pool is ready when the depth crosses the
// selector budget.  Uses the batched k-only projection (no q rows, no RoPE).
static void mtp_idx_step_update(q4_mtp_gpu_state & st, sycl::queue & q, int pos) {
    if (!st.idx_ok || !st.idx_used || !mtp_draft_qsa_enabled()) {
        return;
    }
    qsa_indexer_batch_launch(q, st.mixed, nullptr, st.idx_k_proj, st.n_embd, 0, st.idx_id, 0, 0.f, 0, nullptr,
                             nullptr, st.idx_kraw, st.eps, 1);
    qsa_idx_update_batch_launch(q, st.idx_kraw, pos, st.idx_ring, st.idx_pool, st.idx_poolf, st.idx_k_norm,
                                st.idx_id, st.idx_kp, st.n_rot, st.rope_base, st.eps, 1);
}

// Draft sparse attention at `pos`.  Returns true when it launched the direct
// selected-key attention + flat combine (caller skips dense attention);
// returns false when dense attention must run (still keeping the indexer state
// current when `update_idx` is true).  `update_idx` is false only while a dense
// draft command graph is being recorded: the graph cannot carry the per-step
// host position into the indexer kernel, so the caller enqueues the update after
// each replay instead.
static bool mtp_draft_try_qsa(engine & e, q4_mtp_gpu_state & st, int pos, bool update_idx) {
    if (!st.idx_ok || !mtp_draft_qsa_enabled()) {
        return false;
    }
    sycl::queue & q = e.dev_queue(st.dev);
    if (!mtp_draft_qsa_sparse_at(st, pos)) {
        if (update_idx) {
            mtp_idx_step_update(st, q, pos);
        }
        return false;
    }
    if (!update_idx) {
        return false;
    }
    qsa_indexer_launch(q, st.mixed, st.idx_q_proj, st.idx_k_proj, st.n_embd, st.idx_inh, st.idx_id, st.n_rot,
                       st.rope_base, pos, st.idx_q_norm, st.idx_qact, st.idx_kraw, st.eps, nullptr);
    qsa_idx_update_launch(q, st.idx_kraw, pos, st.idx_ring, st.idx_pool, st.idx_k_norm, st.idx_id, st.idx_kp,
                          st.n_rot, st.rope_base, st.eps, nullptr);
    const int n_vis = pos + 1;
    const int n_pool_vis = n_vis / st.idx_kp;
    const int n_top = std::min(n_pool_vis, st.idx_n_pool_max);
    if (n_pool_vis <= 0 || n_top <= 0) {
        return false;
    }
    const float inv = 1.0f / std::sqrt((float)st.idx_id);
    qsa_score_launch(q, st.idx_qact, st.idx_pool, n_pool_vis, st.idx_id, st.idx_inh, inv, st.idx_scores, nullptr);
    static const int par_env = si::env::i32("PF_QSA_TOPK_PAR", 1);
    static const int single_env = si::env::i32("PF_QSA_TOPK_SINGLE_MAX", -1);
    const int single_max = single_env >= 0 ? single_env : si::dev::for_queue(q).attn.qsa_topk_single_max_pools;
    const bool par = par_env != 0 && st.idx_hist && st.idx_pref && st.idx_rem && st.idx_cnt
                     && (single_max <= 0 || n_pool_vis > single_max);
    if (par) {
        qsa_topk_par_launch(q, st.idx_scores, n_pool_vis, n_top, st.idx_kp, n_vis, st.idx_pools, st.idx_sel, 1,
                            st.idx_hist, st.idx_pref, st.idx_rem, st.idx_cnt, nullptr);
    } else {
        qsa_topk_launch(q, st.idx_scores, n_pool_vis, n_top, st.idx_kp, n_vis, st.idx_pools, st.idx_sel, 1,
                        nullptr);
    }
    const int nsel = n_top * st.idx_kp + (n_vis - n_pool_vis * st.idx_kp);
    static const int nsp_env = si::env::i32("PF_Q4_MTP_DRAFT_QSA_NSP", 0);
    int nsp = nsp_env > 0 ? nsp_env : std::max(1, std::min(32, (nsel + 63) / 64));
    nsp = std::max(1, std::min(nsp, 64));
    if (!qsa_attn_direct_launch(q, st.qbuf, st.kv_k, st.kv_v, st.kv_ksc, st.kv_vsc, st.partials, st.tables, st.idx_sel,
                                nullptr, st.idx_sel_cap, st.n_head, st.n_head_kv, st.head_dim, nsp, 1, st.attn_scale,
                                nullptr, nullptr, nsel)) {
        return false;
    }
    attn_combine_flat_launch(q, st.partials, st.qbuf, st.attn_out, st.n_head, st.head_dim, nsp, 1);
    return true;
}

// Pinned-staged weight upload.  The old path allocated and did a blocking
// pageable->device copy under a wait per tensor: 28 serialized copies of ~0.9 GB
// took ~0.4-0.95 s (the pageable path blocks the host until the in-order queue
// drains, so every tensor paid its own full transfer).  Two pinned USM staging
// slots overlap the host memcpy with the device copy; the final wait is once at
// the end of init.  Used only while staging the draft block.
struct mtp_uploader {
    engine & e;
    q4_mtp_gpu_state & st;
    int dev;
    sycl::queue & q;
    unsigned char * stage[2] = {nullptr, nullptr};
    size_t cap = 0;
    sycl::event ev[2];
    bool live[2] = {false, false};
    int next = 0;

    mtp_uploader(engine & e_, q4_mtp_gpu_state & st_, int dev_) : e(e_), st(st_), dev(dev_), q(e_.dev_queue(dev_)) {
        cap = 8u << 20;
        for (int i = 0; i < 2; i++) {
            stage[i] = (unsigned char *)sycl::malloc_host(cap, q);
            if (!stage[i]) {
                cap = 0;
                break;
            }
        }
        if (!stage[0] || !stage[1]) {
            for (int i = 0; i < 2; i++) {
                if (stage[i]) {
                    sycl::free(stage[i], q);
                    stage[i] = nullptr;
                }
            }
            cap = 0;
        }
    }
    ~mtp_uploader() {
        for (int i = 0; i < 2; i++) {
            if (live[i]) {
                ev[i].wait();
                live[i] = false;
            }
        }
        q.wait();
        for (int i = 0; i < 2; i++) {
            if (stage[i]) {
                sycl::free(stage[i], q);
                stage[i] = nullptr;
            }
        }
    }
    void * up(const void * host, size_t bytes) {
        if (!host || bytes == 0) {
            return nullptr;
        }
        void * d = mtp_alloc(e, st, dev, bytes);
        st.owned.push_back(d);
        if (cap == 0) {
            q.memcpy(d, host, bytes);
            return d;
        }
        size_t off = 0;
        while (off < bytes) {
            const size_t n = std::min(cap, bytes - off);
            const int sl = next;
            next ^= 1;
            if (live[sl]) {
                ev[sl].wait();
                live[sl] = false;
            }
            std::memcpy(stage[sl], (const char *)host + off, n);
            ev[sl] = q.memcpy((char *)d + off, stage[sl], n);
            live[sl] = true;
            off += n;
        }
        return d;
    }
    const void * wt(const wt & w) {
        if (!w.data) {
            return nullptr;
        }
        return up(w.data, quant_row_bytes(w.type, w.K) * (size_t)w.N);
    }
};

// One raw GEMV through the shared device kernel.  `dsegs`/`hsegs` is the
// per-device descriptor ring; the copy is enqueued before the kernel on the
// same in-order queue so the host never waits for it.
void mtp_gemv(engine & e, q4_mtp_gpu_state & st, int dev, gemv_seg * dsegs, gemv_seg * hsegs, const void * w,
              uint32_t type, int K, int N, const float * x, int xs, float * out, int os,
              const float * act_up = nullptr, int tb = 1) {
    if (!w || N <= 0) {
        return;
    }
    gemv_seg s{};
    s.dev = dev;
    s.w = w;
    s.type = type;
    s.K = K;
    s.n_rows = N;
    s.x = x;
    s.x_stride = xs;
    s.act_up = act_up;
    s.out = out;
    s.out_stride = os;
    s.alpha = 1.0f;
    const int si = st.seg_used;
    st.seg_used = (si + 1) % st.seg_cap;
    std::memcpy(hsegs + si, &s, sizeof(s));
    sycl::queue & q = e.dev_queue(dev);
    q.memcpy(dsegs + si, hsegs + si, sizeof(s));
    mtp_be(e, dev).gemv_group(type, dsegs + si, 1, N, tb, 0, tb > 1 ? 1 : 0);
}

// Multi-segment launch: several rows groups sharing the kernel launch (same
// type/K) with their own x/out pointers and weights.  The ring slots are
// contiguous; wrapping starts at 0, which is safe on the in-order queue because
// the existing descriptors are only read by previously launched kernels.
void mtp_gemv_segs(engine & e, q4_mtp_gpu_state & st, int dev, gemv_seg * dsegs, gemv_seg * hsegs,
                   const gemv_seg * src, int nsegs, int total_rows) {
    if (nsegs <= 0 || total_rows <= 0) {
        return;
    }
    int si = st.seg_used;
    if (si + nsegs > st.seg_cap) {
        si = 0;
    }
    st.seg_used = (si + nsegs) % st.seg_cap;
    std::memcpy(hsegs + si, src, (size_t)nsegs * sizeof(gemv_seg));
    sycl::queue & q = e.dev_queue(dev);
    q.memcpy(dsegs + si, hsegs + si, (size_t)nsegs * sizeof(gemv_seg));
    mtp_be(e, dev).gemv_group(src[0].type, dsegs + si, nsegs, total_rows, 1, 0, 0);
}

// Draft/verify readout through the shared LM head.  The trunk's oneDNN int8
// store replaces the raw head upload when the profile declares dnnl_int8 (the
// raw device copy no longer exists), so prefer that store and keep the raw
// GEMV only as the fallback for a model whose head has no converted store.
static void mtp_head_gemv(engine & e, q4_mtp_gpu_state & st, const float * x, int xs, float * out, int os) {
    const int n_embd = e.m.hp.n_embd;
    const int n_vocab = st.n_vocab;
    if (dnnl_gemm * D = e.dnnl_for(0)) {
        if (D->has_weight(e.m.output.data)) {
            act_view v = D->quantize(x, nullptr, xs, 0, 1, n_embd, false);
            if (v.valid() && D->gemm(v, e.m.output.data, nullptr, 1.0f, 1, n_embd, out, os)) {
                return;
            }
        }
    }
    mtp_gemv(e, st, 0, st.segs0, st.hsegs0, st.out_head, e.m.output.type, n_embd, n_vocab, x, xs, out, os);
}

// Grouped-int8 dense weights (PF_Q4_MTP_I8GEMV).  A Q8_0 block is
// {f16 d; int8 qs[32]}, so that conversion is lossless: qs -> w8 row-major int8
// and d -> the g-major f16 scale plane the shared i8 GEMV kernels read.  The
// bundled draft block's dense weights are Q5_K (the sidecar is all Q8_0); Q5_K
// keeps its native k5t planes (4-bit nibble + fifth-bit + f16 step/off) read by
// dense_k5_gemm_launch, with no dense int8 conversion copy.
static bool mtp_copy_q8_verbatim(const wt & w, std::vector<int8_t> & w8, std::vector<uint16_t> & wsc) {
    if (w.type != 8) {
        return false;
    }
    const int ng = w.K / 32;
    w8.resize((size_t)w.N * (size_t)w.K);
    wsc.resize((size_t)ng * (size_t)w.N);
    const char * src = (const char *)w.data;
    const size_t rb = (size_t)ng * 34;
    for (int n = 0; n < w.N; n++) {
        const char * row = src + (size_t)n * rb;
        int8_t * dst = w8.data() + (size_t)n * (size_t)w.K;
        for (int g = 0; g < ng; g++) {
            const char * blk = row + (size_t)g * 34;
            std::memcpy(dst + (size_t)g * 32, blk + 2, 32);
            uint16_t dbits;
            std::memcpy(&dbits, blk, 2);
            wsc[(size_t)g * (size_t)w.N + (size_t)n] = dbits;
        }
    }
    return true;
}

static i8_grp_seg mtp_i8seg(const q4_mtp_i8w & w, float * out) {
    i8_grp_seg s{};
    s.w8 = w.w8;
    s.wsc = w.wsc;
    s.n_rows = w.N;
    s.out = out;
    s.out_stride = w.N;
    s.alpha = 1.0f;
    s.residual = nullptr;
    s.wsc_stride = 0;
    return s;
}

// Native Q5_K dense draft path (bundled blk.40): per-32-group activation
// quantization into the state's preallocated scratch, then dense_k5_gemm_launch
// over the packed k5t planes.  Pure kernel launches, so the draft command graph
// records them.
static bool mtp_k5_quant(q4_mtp_gpu_state & st, sycl::queue & q, const float * x, int x_stride, int M, int K) {
    if (!st.k5_xq || !st.k5_asa || !st.k5_xs || M <= 0 || K <= 0 || (K % 32) != 0 || M > st.k5_rows_cap
        || K > st.k5_k_cap) {
        return false;
    }
    moe_actq_launch(q, x, x_stride, M, K, st.k5_xq, st.k5_asa, st.k5_xs);
    return true;
}

static bool mtp_k5_apply(const q4_mtp_gpu_state & st, sycl::queue & q, const q4_mtp_i8w & w, int M, int K,
                         float * out, int out_stride, const float * residual = nullptr, float alpha = 1.0f) {
    if (!w.is_k5() || w.K != K || !st.k5_xq || !st.k5_asa || !st.k5_xs || M <= 0 || M > st.k5_rows_cap
        || K > st.k5_k_cap) {
        return false;
    }
    return dense_k5_gemm_launch(q, w.k5_vals, w.k5_hi, w.k5_scales, w.k5_off, st.k5_xs, st.k5_xq, st.k5_asa, M, K,
                                w.N, out, out_stride, residual, alpha);
}

// NextN input projection on the grouped-int8 planes: quantize the [hc] cat rows
// once and let rows_multi read the shared weight rows once for all hc streams.
static void mtp_i8_eh(q4_mtp_gpu_state & st, sycl::queue & q, const float * cat_dev) {
    const int n_embd = st.n_embd;
    const int K = 2 * n_embd;
    if (st.k5_dense) {
        if (mtp_k5_quant(st, q, cat_dev, K, st.hc, K)) {
            mtp_k5_apply(st, q, st.i8_eh, st.hc, K, st.res, n_embd);
        }
        return;
    }
    moe_actq_launch(q, cat_dev, K, st.hc, K, st.eh_xq, st.eh_asa, st.eh_xs);
    i8_grp_seg s = mtp_i8seg(st.i8_eh, st.res);
    s.out_stride = n_embd;
    i8_grp_gemv_rows_multi_launch(q, &s, 1, n_embd, st.eh_xq, st.eh_asa, st.eh_xs, st.hc, K);
}

// One draft HC sublayer on the dense planes: norm -> down (silu fused
// via post_silu_scale) -> up -> [inject] -> mix.  `inj == nullptr` skips the
// inject projection (the NextN head has none, and a prefix commit never uses
// its inject output).  The native Q5_K path uses the packed k5 planes and
// separate silu/mix launches; the Q8_0 sidecar keeps the grouped-int8 kernels.
static void mtp_i8_hc(q4_mtp_gpu_state & st, sycl::queue & q, const float * norm, const q4_mtp_i8w & down,
                      const q4_mtp_i8w & up, const void * inj, uint32_t inj_type, float * mixed_out, float eps,
                      const q4_mtp_i8w * injW = nullptr) {
    const int n_embd = st.n_embd, hc = st.hc, hc_dim = st.hc_dim;
    q4_hc_norm_launch(q, st.res, norm, st.xn, 1, n_embd, hc, eps);
    if (st.k5_dense) {
        if (!mtp_k5_quant(st, q, st.xn, hc_dim, 1, hc_dim) || !mtp_k5_apply(st, q, down, 1, hc_dim, st.lo, down.N)) {
            return;
        }
        if (inj && injW && injW->is_k5()) {
            mtp_k5_apply(st, q, *injW, 1, hc_dim, st.inj, hc);
        }
        q4_silu_scale_launch(q, st.lo, down.N, 1.0f / (float)hc);
        if (!mtp_k5_quant(st, q, st.lo, up.K, 1, up.K) || !mtp_k5_apply(st, q, up, 1, up.K, st.gate, hc_dim)) {
            return;
        }
        q4_hc_mix_launch(q, st.xn, st.gate, mixed_out, 1, n_embd, hc);
        return;
    }
    i8_grp_seg sd = mtp_i8seg(down, st.lo);
    i8_grp_quant_gemv_launch(q, &sd, 1, down.N, st.xn, nullptr, down.K, 1.0f / (float)hc);
    i8_grp_seg su = mtp_i8seg(up, st.gate);
    i8_grp_quant_gemv_fast_launch(q, &su, 1, up.N, st.lo, nullptr, up.K, 0.f);
    if (inj) {
        q4_up_gemv_launch(q, inj, inj_type, st.xn, hc_dim, st.inj, hc, 1, hc_dim, hc);
    }
    q4_hc_mix_launch(q, st.xn, st.gate, mixed_out, 1, n_embd, hc);
}

// Fused HC path for the 35B draft geometry (PF_Q4_MTP_HC_FUSE): the shared
// grouped-int8 combine+norm+down(+silu) and up+mix+inject kernels require
// hc 4, n_embd 2048, low-rank 256 and a raw Q8_0 inject (the two NextN inject
// slices are Q8_0 in the sidecar).
static bool mtp_hc_fuse_ok(const q4_mtp_gpu_state & st) {
    static const bool on = si::env::i32("PF_Q4_MTP_HC_FUSE", 1) != 0;
    return st.i8_dense && !st.k5_dense && on && st.hc == 4 && st.n_embd == 2048 && st.low_rank == 256
           && st.hc_dim == 8192 && st.hca_inject_wt.type == 8 && st.hcf_inject_wt.type == 8 && st.res2;
}

static void mtp_hc_combine_down(q4_mtp_gpu_state & st, sycl::queue & q, const float * residual_in,
                                float * residual_out, const float * block, const float * inject,
                                const float * norm_w, const q4_mtp_i8w & down, float eps) {
    q4_hc_combine_down_launch(q, residual_in, residual_out, block, inject, norm_w, st.xn, st.lo, down.w8, down.wsc,
                              down.K, down.N, st.n_embd, eps, 1.0f / (float)st.hc);
}

// up GEMV + [inject] + mix in one launch (inject_n == 0 skips the inject rows:
// the NextN head has no inject and the prefix commit never uses its output).
static void mtp_hc_up_mix(q4_mtp_gpu_state & st, sycl::queue & q, const q4_mtp_i8w & up, const void * inject,
                          uint32_t inject_type, float * mixed_out, int inject_n) {
    q4_hc_up_mix_inject_launch(q, up.w8, up.wsc, st.lo, nullptr, inject, inject_type, st.xn, st.hc_dim, st.inj,
                               st.hc, st.hc_dim, inject_n, st.xn, mixed_out, st.n_embd, st.hc, nullptr);
}

// Attention-mixer prefix of a staged prompt token: norm + down + up+mix in
// three launches on the fused geometry (no inject: a commit only needs
// `mixed` for q/k/v).
static void mtp_i8_hc_upmix(q4_mtp_gpu_state & st, sycl::queue & q, const float * norm, const q4_mtp_i8w & down,
                            const q4_mtp_i8w & up, float * mixed_out, float eps) {
    if (mtp_hc_fuse_ok(st)) {
        q4_hc_norm_launch(q, st.res, norm, st.xn, 1, st.n_embd, st.hc, eps);
        i8_grp_seg sd = mtp_i8seg(down, st.lo);
        i8_grp_quant_gemv_launch(q, &sd, 1, down.N, st.xn, nullptr, down.K, 1.0f / (float)st.hc);
        mtp_hc_up_mix(st, q, up, nullptr, 8, mixed_out, 0);
    } else {
        mtp_i8_hc(st, q, norm, down, up, nullptr, 0, mixed_out, eps);
    }
}

// Draft MoE router + CSR + activation quant + shared expert.  With the
// grouped-int8 dense planes present, pass every optional group to the shared
// router: on the A770 profile it folds router logits + mixed quant + shared
// gate dot + shared gate/up into one launch and selection/CSR + shared down
// into a second, bit-identical to the separate int8 kernels (the old raw path
// passes nothing and stays unchanged).  Returns true when CSR + mixed quant
// were folded; the two by-reference flags say which shared stages ran.
static bool mtp_router_call(q4_mtp_gpu_state & st, sycl::queue & q, bool & sh_gateup_done, bool & sh_down_done) {
    sh_gateup_done = false;
    sh_down_done = false;
    static const bool rtfuse = si::env::i32("PF_Q4_MTP_ROUTER_FUSE", 1) != 0;
    if (st.i8_dense && !st.k5_dense && rtfuse) {
        return moe_router_launch(q, st.gate_inp, st.gate_inp_type, st.mixed, st.n_embd, 1, st.n_embd, st.n_expert,
                                 st.top_k, st.moe_logits, st.ids, st.wts, st.mixed, st.n_embd, st.moe_xq,
                                 st.moe_asa, st.moe_xs, st.csr_off, st.csr_cur, st.csr_active, st.csr_nact,
                                 st.csr_pair, st.top_k, st.gate_inp_shexp, st.gate_inp_shexp_type, st.lo, nullptr,
                                 st.i8_ffn_gate.w8, st.i8_ffn_gate.wsc, st.i8_ffn_up.w8, st.i8_ffn_up.wsc, st.sh,
                                 st.n_ff, st.n_embd, &sh_gateup_done, st.i8_ffn_down.w8, st.i8_ffn_down.wsc,
                                 st.shout, st.sh, st.sh + st.n_ff, st.n_embd, st.n_ff, &sh_down_done);
    }
    moe_router_launch(q, st.gate_inp, st.gate_inp_type, st.mixed, st.n_embd, 1, st.n_embd, st.n_expert, st.top_k,
                      st.moe_logits, st.ids, st.wts);
    return false;
}

struct gpu_hc {
    const float * norm = nullptr;
    const void * down = nullptr;
    uint32_t dt = 0;
    int dK = 0, dN = 0;
    const void * up = nullptr;
    uint32_t ut = 0;
    int uK = 0, uN = 0;
    const void * inj = nullptr;
    uint32_t it = 0;
    int iK = 0, iN = 0;
};

int mtp_run_block(engine & e, q4_mtp_gpu_state & st, int32_t tok, const float * h_prev_host, int pos, bool with_head,
                  float * h_next_host) {
    const hparams & hp = e.m.hp;
    const int dev = st.dev;
    const int n_embd = st.n_embd, hc = st.hc, hc_dim = st.hc_dim, lr = st.low_rank;
    sycl::queue & q = e.dev_queue(dev);
    compute_backend & be = mtp_be(e, dev);
    static const bool gdbg = si::env::flag("PF_Q4_MTP_GPU_DBG");
    const bool gprof = si::env::flag("PF_Q4_MTP_GPU_PROF");
    using clk_t = std::chrono::steady_clock;
    auto pms = [](clk_t::time_point a, clk_t::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    clk_t::time_point p_t0 = clk_t::now();
    double p_in = 0, p_eh = 0, p_hca = 0, p_attn = 0, p_hcf = 0, p_moe = 0, p_hc = 0, p_head = 0;
    double p_rt = 0, p_csr = 0, p_gu = 0, p_dn = 0, p_sh = 0;
    auto pmark = [&](double &dst) {
        if (gprof) {
            q.wait();
            if (dev != 0) {
                e.dev_queue(0).wait();
            }
            const auto now = clk_t::now();
            dst = pms(p_t0, now);
            p_t0 = now;
        }
    };
    auto dbg_rms = [&](const char * tag, const float * p, int n) {
        if (!gdbg || pos > 17) {
            return;
        }
        std::vector<float> h((size_t)n);
        q.memcpy(h.data(), p, (size_t)n * sizeof(float)).wait();
        double ss = 0;
        int nan = 0;
        for (int i = 0; i < n; i++) {
            if (!std::isfinite(h[(size_t)i])) {
                nan++;
            } else {
                ss += (double)h[(size_t)i] * h[(size_t)i];
            }
        }
        si::logf("[q4mtps] pos=%d %-8s rms=%.4f nan=%d v=%.3f %.3f %.3f\n", pos, tag, std::sqrt(ss / n), nan, h[0],
                 h[1], h[2]);
    };

    // 1. NextN input: [enorm(emb(tok)) ; hnorm_s * h_{p-1}/rms(h_{p-1})] with
    // one global RMS statistic over the whole hc*n_embd residual.
    st.h_emb.resize((size_t)n_embd);
    {
        const wt & te = e.m.tok_embd;
        const uint8_t * row = (const uint8_t *)te.data + (size_t)tok * (size_t)e.m.tok_embd_row_bytes;
        dequantize_row(te.type, row, st.h_emb.data(), n_embd);
    }
    st.h_enorm.resize((size_t)n_embd);
    cpu_q4_hc_norm(st.h_emb.data(), st.enorm_host, st.h_enorm.data(), nullptr, 1, n_embd, 1, hp.rms_eps);
    double ss = 0.0;
    if (h_prev_host) {
        for (int i = 0; i < hc_dim; i++) {
            ss += (double)h_prev_host[i] * h_prev_host[i];
        }
    }
    const float rms = (float)(1.0 / std::sqrt(ss / (double)hc_dim + (double)hp.rms_eps));
    st.h_cat.assign((size_t)hc * (size_t)2 * (size_t)n_embd, 0.0f);
    for (int s = 0; s < hc; s++) {
        float * c = st.h_cat.data() + (size_t)s * 2 * (size_t)n_embd;
        std::memcpy(c, st.h_enorm.data(), (size_t)n_embd * sizeof(float));
        if (h_prev_host) {
            for (int j = 0; j < n_embd; j++) {
                const size_t i = (size_t)s * n_embd + (size_t)j;
                c[n_embd + j] = h_prev_host[i] * rms * st.hnorm_host[i];
            }
        }
    }
    q.memcpy(st.cat, st.h_cat.data(), st.h_cat.size() * sizeof(float));
    pmark(p_in);
    if (st.i8_dense) {
        mtp_i8_eh(st, q, st.cat);
    } else {
        static const bool eh_fuse = si::env::i32("PF_Q4_MTP_EH_FUSE", 1) != 0;
        if (eh_fuse && hc <= 4) {
            gemv_seg ss[4];
            for (int s = 0; s < hc; s++) {
                gemv_seg & g = ss[s];
                g = gemv_seg{};
                g.dev = dev;
                g.w = st.eh_proj;
                g.type = st.eh_proj_wt.type;
                g.K = st.eh_proj_wt.K;
                g.n_rows = st.eh_proj_wt.N;
                g.x = st.cat + (size_t)s * 2 * (size_t)n_embd;
                g.x_stride = 2 * n_embd;
                g.out = st.res + (size_t)s * n_embd;
                g.out_stride = n_embd;
                g.alpha = 1.0f;
            }
            mtp_gemv_segs(e, st, dev, st.segs, st.hsegs, ss, hc, hc * st.eh_proj_wt.N);
        } else {
            for (int s = 0; s < hc; s++) {
                mtp_gemv(e, st, dev, st.segs, st.hsegs, st.eh_proj, st.eh_proj_wt.type, st.eh_proj_wt.K,
                         st.eh_proj_wt.N, st.cat + (size_t)s * 2 * (size_t)n_embd, 2 * n_embd,
                         st.res + (size_t)s * n_embd, n_embd);
            }
        }
    }
    dbg_rms("eh_proj", st.res, hc_dim);
    pmark(p_eh);

    auto run_hc = [&](const gpu_hc & H, const q4_mtp_i8w & dW, const q4_mtp_i8w & uW, const q4_mtp_i8w * injW) {
        if (st.i8_dense) {
            mtp_i8_hc(st, q, H.norm, dW, uW, H.inj, H.it, st.mixed, hp.rms_eps, injW);
            return;
        }
        q4_hc_norm_launch(q, st.res, H.norm, st.xn, 1, n_embd, hc, hp.rms_eps);
        mtp_gemv(e, st, dev, st.segs, st.hsegs, H.down, H.dt, H.dK, H.dN, st.xn, hc_dim, st.lo, lr);
        q4_silu_scale_launch(q, st.lo, lr, 1.0f / (float)hc);
        mtp_gemv(e, st, dev, st.segs, st.hsegs, H.up, H.ut, lr, hc_dim, st.lo, lr, st.gate, hc_dim);
        if (H.inj) {
            mtp_gemv(e, st, dev, st.segs, st.hsegs, H.inj, H.it, H.iK, H.iN, st.xn, hc_dim, st.inj, hc);
        }
        q4_hc_mix_launch(q, st.xn, st.gate, st.mixed, 1, n_embd, hc);
    };
    const bool hcfuse = mtp_hc_fuse_ok(st);

    // 2. HC attention mixer + full attention + HC combine.
    const gpu_hc hca{st.hca_norm, st.hca_down, st.gt, hc_dim, lr, st.hca_up, st.gt, lr, hc_dim,
                     st.hca_inject, st.gt, hc_dim, hc};
    // (the HC up/inject share the layer's quant type; use the inject's own type
    // below - the merged tensor is Q8_0 for the sidecar, Q5_K for the trunk.)
    gpu_hc hca2 = hca;
    hca2.ut = st.hca_inject_wt.type;
    hca2.it = st.hca_inject_wt.type;
    if (hcfuse) {
        q4_hc_norm_launch(q, st.res, st.hca_norm, st.xn, 1, n_embd, hc, hp.rms_eps);
        i8_grp_seg sd = mtp_i8seg(st.i8_hca_down, st.lo);
        i8_grp_quant_gemv_launch(q, &sd, 1, st.i8_hca_down.N, st.xn, nullptr, st.i8_hca_down.K, 1.0f / (float)hc);
        mtp_hc_up_mix(st, q, st.i8_hca_up, st.hca_inject, st.hca_inject_wt.type, st.mixed, hc);
    } else {
        run_hc(hca2, st.i8_hca_down, st.i8_hca_up, &st.i8_hca_inject);
    }
    pmark(p_hca);
    dbg_rms("hc_mix", st.mixed, n_embd);
    float * inj_attn = st.inj;
    const int qdim = st.n_head * 2 * st.head_dim;
    const int odim = st.n_head * st.head_dim;
    const int kdim = st.n_head_kv * st.head_dim;
    if (st.k5_dense) {
        if (mtp_k5_quant(st, q, st.mixed, n_embd, 1, n_embd)) {
            mtp_k5_apply(st, q, st.i8_wq, 1, n_embd, st.qbuf, qdim);
            mtp_k5_apply(st, q, st.i8_wk, 1, n_embd, st.kbuf, kdim);
            mtp_k5_apply(st, q, st.i8_wv, 1, n_embd, st.vbuf, kdim);
        }
    } else if (st.i8_dense) {
        i8_grp_seg sv[3] = {mtp_i8seg(st.i8_wq, st.qbuf), mtp_i8seg(st.i8_wk, st.kbuf),
                            mtp_i8seg(st.i8_wv, st.vbuf)};
        i8_grp_quant_gemv_fast_launch(q, sv, 3, qdim + 2 * kdim, st.mixed, nullptr, n_embd, 0.f);
    } else {
        mtp_gemv(e, st, dev, st.segs, st.hsegs, st.wq, st.gt, n_embd, qdim, st.mixed, n_embd, st.qbuf, qdim);
        mtp_gemv(e, st, dev, st.segs, st.hsegs, st.wk, st.gt, n_embd, kdim, st.mixed, n_embd, st.kbuf, kdim);
        mtp_gemv(e, st, dev, st.segs, st.hsegs, st.wv, st.gt, n_embd, kdim, st.mixed, n_embd, st.vbuf, kdim);
    }
    dbg_rms("qbuf", st.qbuf, qdim);
    dbg_rms("vbuf", st.vbuf, kdim);
    {
        e.reset_step_info(st.info);
        st.info->n_rows = 1;
        st.info->n_real = 1;
        st.info->tpb = kDraftBlkGpu;
        st.info->pos[0] = pos;
        st.info->slot[0] = 0;
        st.info->active[0] = 1;
        st.info->pc_active = 0;
        st.info->mrope_on = 0;
        kv_scope ks(st.kv_type, st.kv_type);
        be.qk_norm_rope(st.qbuf, st.kbuf, st.vbuf, st.q_norm, st.k_norm, st.kv_k, st.kv_v, st.tables, st.info,
                        st.n_head, st.n_head_kv, st.head_dim, st.n_rot, st.rope_base, e.rope_freqs_for(dev), 1.0f,
                        hp.rms_eps, st.max_blocks, 1, 1, st.kv_ksc, st.kv_vsc);
        if (!mtp_draft_try_qsa(e, st, pos, true)) {
            const int nkv = pos + 1;
            const int nsp = mtp_draft_attn_nsp(e, dev, nkv);
            be.attn(st.qbuf, st.qbuf, st.kv_k, st.kv_v, st.partials, st.tables, st.n_head, st.n_head_kv,
                    st.head_dim, nsp, st.info, st.attn_scale, st.max_blocks, 1, 1,
                    nsp == 1 ? st.attn_out : nullptr, -1, st.kv_ksc, st.kv_vsc);
            if (nsp > 1) {
                be.attn_combine(st.partials, st.qbuf, st.attn_out, st.info, st.n_head, st.head_dim, nsp, 1, 1);
            }
        }
    }
    dbg_rms("attn_out", st.attn_out, odim);
    if (st.k5_dense) {
        if (mtp_k5_quant(st, q, st.attn_out, odim, 1, odim)) {
            mtp_k5_apply(st, q, st.i8_wo, 1, odim, st.block, n_embd);
        }
    } else if (st.i8_dense) {
        i8_grp_seg sw = mtp_i8seg(st.i8_wo, st.block);
        i8_grp_quant_gemv_fast_launch(q, &sw, 1, n_embd, st.attn_out, nullptr, odim, 0.f);
    } else {
        mtp_gemv(e, st, dev, st.segs, st.hsegs, st.wo, st.gt, odim, n_embd, st.attn_out, odim, st.block, n_embd);
    }
    dbg_rms("wo", st.block, n_embd);
    if (hcfuse) {
        mtp_hc_combine_down(st, q, st.res, st.res2, st.block, inj_attn, st.hcf_norm, st.i8_hcf_down, hp.rms_eps);
    } else {
        q4_hc_combine_launch(q, st.res, st.block, inj_attn, 1, n_embd, hc);
    }
    dbg_rms("res_a", st.res, hc_dim);
    pmark(p_attn);

    // 3. HC FFN mixer + routed/shared MoE + HC combine.
    gpu_hc hcf{st.hcf_norm, st.hcf_down, st.gt, hc_dim, lr, st.hcf_up, st.gt, lr, hc_dim,
               st.hcf_inject, st.gt, hc_dim, hc};
    hcf.ut = st.hcf_inject_wt.type;
    hcf.it = st.hcf_inject_wt.type;
    if (hcfuse) {
        mtp_hc_up_mix(st, q, st.i8_hcf_up, st.hcf_inject, st.hcf_inject_wt.type, st.mixed, hc);
    } else {
        run_hc(hcf, st.i8_hcf_down, st.i8_hcf_up, &st.i8_hcf_inject);
    }
    pmark(p_hcf);
    float * inj_ffn = st.inj;
    const int npairs = st.top_k;
    const int n_act = std::min(st.n_expert, npairs);
    bool sh_gu_done = false, sh_dn_done = false;
    const bool rt_folded = mtp_router_call(st, q, sh_gu_done, sh_dn_done);
    pmark(p_rt);
    if (!rt_folded) {
        moe_csr_build_launch(q, st.ids, npairs, st.n_expert, st.csr_off, st.csr_cur, st.csr_active, st.csr_nact,
                             st.csr_pair);
    }
    pmark(p_csr);
    const bool q8moe = si::env::i32("PF_Q4_MTP_Q8MOE", 1) != 0 && st.gt == 8 && st.ut == 8 && st.dt == 8;
    if (q8moe) {
        // Q8_0 sidecar experts: signed int8 activation tile + native-block
        // dp4a gate/up/down (no per-weight float dequant in the inner loop).
        if (!rt_folded) {
            moe_actq_launch(q, st.mixed, n_embd, 1, n_embd, st.moe_xq, st.moe_asa, st.moe_xs);
        }
        moe_gate_up_q8_0_launch(q, st.expert_g, st.expert_u, st.slot_map, st.pg, st.pu, st.csr_off, st.csr_pair,
                                st.csr_active, st.csr_nact, n_act, st.moe_xq, st.moe_asa, st.moe_h, st.n_ff_exp,
                                n_embd, st.n_ff_exp, st.top_k);
    } else {
        moe_gate_up_launch(q, st.expert_g, st.expert_u, st.slot_map, st.pg, st.pu, st.csr_off, st.csr_pair,
                           st.csr_active, st.csr_nact, n_act, st.mixed, n_embd, st.moe_h, st.n_ff_exp, n_embd,
                           st.n_ff_exp, st.top_k, st.gt, st.ut);
    }
    pmark(p_gu);
    if (q8moe) {
        moe_actq_launch(q, st.moe_h, st.n_ff_exp, npairs, st.n_ff_exp, st.moe_xq, st.moe_asa, st.moe_xs);
        moe_down_q8_0_launch(q, st.expert_d, st.slot_map, st.pd, st.csr_off, st.csr_pair, st.csr_active, st.csr_nact,
                             n_act, st.n_expert, npairs, st.moe_xq, st.moe_asa, st.moe_xs, st.moe_acc, n_embd, n_embd,
                             st.n_ff_exp);
    } else {
        moe_down_launch(q, st.expert_d, st.slot_map, st.pd, st.csr_off, st.csr_pair, st.csr_active, st.csr_nact,
                        n_act, st.moe_h, st.n_ff_exp, st.moe_acc, n_embd, n_embd, st.n_ff_exp, st.dt);
    }
    pmark(p_dn);
    dbg_rms("moe_h", st.moe_h, npairs * st.n_ff_exp);
    dbg_rms("moe_acc", st.moe_acc, npairs * n_embd);
    q.memset(st.block, 0, (size_t)n_embd * sizeof(float));
    moe_reduce_launch(q, st.moe_acc, st.wts, st.top_k, 1, n_embd, n_embd, st.block, n_embd);
    pmark(p_sh);
    // shared expert: gate/up, silu-gated down, sigmoid gate added to the routed
    // result by the epilogue.
    if (st.k5_dense) {
        if (!sh_gu_done && mtp_k5_quant(st, q, st.mixed, n_embd, 1, n_embd)) {
            mtp_k5_apply(st, q, st.i8_ffn_gate, 1, n_embd, st.sh, 2 * st.n_ff);
            mtp_k5_apply(st, q, st.i8_ffn_up, 1, n_embd, st.sh + st.n_ff, 2 * st.n_ff);
            sh_gu_done = true;
        }
        if (!sh_dn_done && sh_gu_done) {
            vit_silu_mul_launch(q, st.sh, st.sh + st.n_ff, 2 * st.n_ff, st.gate, 1, st.n_ff);
            if (mtp_k5_quant(st, q, st.gate, st.n_ff, 1, st.n_ff)) {
                mtp_k5_apply(st, q, st.i8_ffn_down, 1, st.n_ff, st.shout, n_embd);
            }
        }
    } else if (st.i8_dense) {
        if (!sh_gu_done) {
            i8_grp_seg sg2[2] = {mtp_i8seg(st.i8_ffn_gate, st.sh), mtp_i8seg(st.i8_ffn_up, st.sh + st.n_ff)};
            i8_grp_quant_gemv_launch(q, sg2, 2, 2 * st.n_ff, st.mixed, nullptr, n_embd, 0.f);
        }
        if (!sh_dn_done) {
            i8_grp_seg sdn = mtp_i8seg(st.i8_ffn_down, st.shout);
            i8_grp_quant_gemv_launch(q, &sdn, 1, sdn.n_rows, st.sh, st.sh + st.n_ff, st.n_ff, 0.f);
        }
    } else {
        mtp_gemv(e, st, dev, st.segs, st.hsegs, st.ffn_gate, st.gt, n_embd, st.n_ff, st.mixed, n_embd, st.sh,
                 2 * st.n_ff);
        mtp_gemv(e, st, dev, st.segs, st.hsegs, st.ffn_up, st.gt, n_embd, st.n_ff, st.mixed, n_embd, st.sh + st.n_ff,
                 2 * st.n_ff);
        mtp_gemv(e, st, dev, st.segs, st.hsegs, st.ffn_down, st.gt, st.n_ff, n_embd, st.sh, 2 * st.n_ff, st.shout,
                 n_embd, st.sh + st.n_ff);
    }
    dbg_rms("sh", st.sh, 2 * st.n_ff);
    dbg_rms("shout", st.shout, n_embd);
    moe_gate_add_launch(q, st.gate_inp_shexp, st.gate_inp_shexp_type, st.mixed, n_embd, 1, n_embd, st.shout, n_embd,
                        st.block, n_embd);
    if (hcfuse) {
        mtp_hc_combine_down(st, q, st.res2, st.res, st.block, inj_ffn, st.hc_head_norm, st.i8_hc_head_down,
                            hp.rms_eps);
    } else {
        q4_hc_combine_launch(q, st.res, st.block, inj_ffn, 1, n_embd, hc);
    }
    dbg_rms("res_moe", st.res, hc_dim);
    pmark(p_moe);

    // The residual for the next draft step (if any) goes to pinned host
    // asynchronously: a blocking pageable copy here was on the critical path
    // once per draft step.  The caller only reads it at its own next step.
    sycl::event ev_hnext;
    bool hnext_pending = false;
    if (h_next_host) {
        if (st.hnext_host) {
            ev_hnext = q.memcpy(st.hnext_host, st.res, (size_t)hc_dim * sizeof(float));
            hnext_pending = true;
        } else {
            q.memcpy(h_next_host, st.res, (size_t)hc_dim * sizeof(float)).wait();
        }
    }
    if (!with_head) {
        if (hnext_pending) {
            ev_hnext.wait();
            std::memcpy(h_next_host, st.hnext_host, (size_t)hc_dim * sizeof(float));
        }
        return 0;
    }

    // 4. nextn.hc_head + the shared LM head (on the primary device).
    if (st.i8_dense) {
        if (hcfuse) {
            mtp_hc_up_mix(st, q, st.i8_hc_head_up, nullptr, 8, st.hout, 0);
        } else {
            mtp_i8_hc(st, q, st.hc_head_norm, st.i8_hc_head_down, st.i8_hc_head_up, nullptr, 0, st.hout, hp.rms_eps);
        }
    } else {
        q4_hc_norm_launch(q, st.res, st.hc_head_norm, st.xn, 1, n_embd, hc, hp.rms_eps);
        mtp_gemv(e, st, dev, st.segs, st.hsegs, st.hc_head_down, st.gt, hc_dim, lr, st.xn, hc_dim, st.lo, lr);
        q4_silu_scale_launch(q, st.lo, lr, 1.0f / (float)hc);
        mtp_gemv(e, st, dev, st.segs, st.hsegs, st.hc_head_up, st.gt, lr, hc_dim, st.lo, lr, st.gate, hc_dim);
        q4_hc_mix_launch(q, st.xn, st.gate, st.hout, 1, n_embd, hc);
    }
    if (dev == 0) {
        dbg_rms("hout", st.hout, n_embd);
    }
    pmark(p_hc);
    // Head readout.  The draft only needs the argmax, and the shared LM head
    // (248320 rows of grouped int8, ~540 MB) is the largest weight stream of a
    // draft step.  When the trunk decode head split is set up, reuse its two
    // halves: device 0 reads rows [0, half), device 1 reads [half, N), each
    // runs the partial argmax on its own device, and only the two (idx, val)
    // pairs cross to the host.  This is the same bit-identical row split as the
    // trunk decode head (i8_grp_quant_gemv_fast_launch + mtp_argmax_launch).
    static const bool mtp_head_split_on = si::env::i32("PF_Q4_MTP_HEAD_SPLIT", 1) != 0;
    const bool split_head = !gdbg && dev >= 0 && e.multi_dev && e.backends_.size() >= 2 && st.hstage_host
                            && e.q4x_.q4_head_split_ready_ && mtp_head_split_on;
    int am = 0;
    if (split_head) {
        int N = (int)e.m.output.N;
        const int half = e.q4x_.q4_head_half_;
        const int n_hi = N - half;
        sycl::queue & q0 = e.dev_queue(0);
        sycl::queue & q1 = e.dev_queue(1);
        const size_t hbytes = (size_t)n_embd * sizeof(float);
        const float * hd0 = nullptr;
        const float * hd1 = nullptr;
        if (dev == 0) {
            // hout lives on device 0; stage it to device 1's half input.
            q0.memcpy(st.hstage_host, st.hout, hbytes).wait();
            q1.memcpy(e.q4x_.q4_head_mixed_hi_, st.hstage_host, hbytes);
            hd0 = st.hout;
            hd1 = e.q4x_.q4_head_mixed_hi_;
        } else {
            // hout lives on the draft device (1); stage it to device 0.
            q.memcpy(st.hstage_host, st.hout, hbytes).wait();
            q0.memcpy(st.hout0, st.hstage_host, hbytes);
            hd0 = st.hout0;
            hd1 = st.hout;
        }
        i8_grp_seg slo{e.q4x_.q4_head_lo_w8_, e.q4x_.q4_head_lo_wsc_, half, e.q4x_.q4_head_logits_lo_, half,
                       1.0f, nullptr, N};
        i8_grp_seg shi{e.q4x_.q4_head_hi_w8_, e.q4x_.q4_head_hi_wsc_, n_hi, e.q4x_.q4_head_logits_hi_, n_hi,
                       1.0f, nullptr, 0};
        i8_grp_quant_gemv_fast_launch(q0, &slo, 1, half, hd0, nullptr, n_embd, 0.f);
        i8_grp_quant_gemv_fast_launch(q1, &shi, 1, n_hi, hd1, nullptr, n_embd, 0.f);
        mtp_argmax_launch(q0, e.q4x_.q4_head_logits_lo_, half, e.q4x_.q4_head_am_idx_lo_,
                          e.q4x_.q4_head_am_val_lo_, 1);
        mtp_argmax_launch(q1, e.q4x_.q4_head_logits_hi_, n_hi, e.q4x_.q4_head_am_idx_hi_,
                          e.q4x_.q4_head_am_val_hi_, 1);
        q0.memcpy(e.q4x_.q4_head_am_host_lo_, e.q4x_.q4_head_am_idx_lo_, sizeof(int32_t));
        q0.memcpy(e.q4x_.q4_head_amv_host_lo_, e.q4x_.q4_head_am_val_lo_, sizeof(float));
        q1.memcpy(e.q4x_.q4_head_am_host_hi_, e.q4x_.q4_head_am_idx_hi_, sizeof(int32_t));
        q1.memcpy(e.q4x_.q4_head_amv_host_hi_, e.q4x_.q4_head_am_val_hi_, sizeof(float));
        q0.wait();
        q1.wait();
        const int i0 = *e.q4x_.q4_head_am_host_lo_;
        const float v0 = *e.q4x_.q4_head_amv_host_lo_;
        const int i1 = *e.q4x_.q4_head_am_host_hi_ + half;
        const float v1 = *e.q4x_.q4_head_amv_host_hi_;
        am = (v1 > v0) ? i1 : i0;
    } else {
        // The hidden has to cross to the primary device: device USM is not
        // shared between the partitions, so stage through pinned host (8 KB).
        if (dev != 0) {
            if (st.hstage_host) {
                q.memcpy(st.hstage_host, st.hout, (size_t)n_embd * sizeof(float)).wait();
                e.dev_queue(0).memcpy(st.hout0, st.hstage_host, (size_t)n_embd * sizeof(float));
            } else {
                static thread_local std::vector<float> hstage;
                hstage.resize((size_t)n_embd);
                q.memcpy(hstage.data(), st.hout, (size_t)n_embd * sizeof(float)).wait();
                e.dev_queue(0).memcpy(st.hout0, hstage.data(), (size_t)n_embd * sizeof(float));
            }
        }
        const float * hx = (dev == 0) ? st.hout : st.hout0;
        mtp_head_gemv(e, st, hx, n_embd, st.logits, st.n_vocab);
        mtp_argmax_launch(e.dev_queue(0), st.logits, st.n_vocab, st.argmax, nullptr, 1);
        e.dev_queue(0).memcpy(&am, st.argmax, sizeof(int)).wait();
    }
    if (hnext_pending) {
        ev_hnext.wait();
        std::memcpy(h_next_host, st.hnext_host, (size_t)hc_dim * sizeof(float));
    }
    pmark(p_head);
    if (gprof && (pos < 4 || (pos >= 20 && pos < 28) || pos % 32 == 0)) {
        const double moe_total = p_rt + p_csr + p_gu + p_dn + p_sh + p_moe;
        si::logf("[q4mtpp] pos=%d in=%.3f eh=%.3f hca=%.3f attn=%.3f hcf=%.3f moe=%.3f (rt=%.3f csr=%.3f gu=%.3f dn=%.3f red=%.3f shared=%.3f) hc=%.3f head=%.3f total=%.3f ms\n",
                 pos, p_in, p_eh, p_hca, p_attn, p_hcf, moe_total, p_rt, p_csr, p_gu, p_dn, p_sh, p_moe, p_hc,
                 p_head, p_in + p_eh + p_hca + p_attn + p_hcf + moe_total + p_hc + p_head);
    }
    if (gdbg) {
        static int seen = 0;
        if (seen < 6 || pos % 64 == 0) {
            seen++;
            std::vector<float> hs((size_t)hc_dim), la((size_t)st.n_vocab);
            q.memcpy(hs.data(), st.res, (size_t)hc_dim * sizeof(float)).wait();
            e.dev_queue(0).memcpy(la.data(), st.logits, (size_t)st.n_vocab * sizeof(float)).wait();
            double sr = 0, sl = 0;
            float mx = -1e30f, mn = 1e30f;
            int nan = 0;
            for (int i = 0; i < hc_dim; i++) {
                sr += (double)hs[(size_t)i] * hs[(size_t)i];
            }
            for (int i = 0; i < st.n_vocab; i++) {
                const float v = la[(size_t)i];
                if (!std::isfinite(v)) {
                    nan++;
                    continue;
                }
                mx = std::max(mx, v);
                mn = std::min(mn, v);
                sl += (double)v * v;
            }
            si::logf("[q4mtpg] pos=%d am=%d ||res||=%.4f logit max=%.4f min=%.4f rms=%.4f nan=%d\n", pos, am,
                     std::sqrt(sr), mx, mn, std::sqrt(sl / st.n_vocab), nan);
        }
    }
    return am;
}


// ---------------------------------------------------------------------------
// Device-resident draft chain (draft step + head readout).
//
// The draft block runs on one device (`st.dev`).  Instead of rebuilding the
// NextN input on the host from a residual D2H copy every step, the residual
// stays on the device: a small kernel assembles cat from pinned enorm(emb(tok))
// and the previous draft residual in `st.res`, and the whole fixed-shape draft
// block (input prep -> NextN eh_proj -> HC attn/attn -> HC ffn/MoE -> nextn
// hc_head) is recorded once per attention split count as a SYCL command graph.
// Per replay the graph copies the pinned step fields (pos/token) and the 8 KiB
// enorm row into device buffers, then runs the block.  The split LM-head readout
// stays a direct host-merged two-card step (the weights live on both cards).

struct mtp_draft_graph_entry {
    int nsp = 0;
    std::unique_ptr<sx::command_graph<sx::graph_state::modifiable>> g;
    std::unique_ptr<sx::command_graph<sx::graph_state::executable>> e;
};
struct q4_mtp_draft_graphs {
    std::vector<mtp_draft_graph_entry> entries;
    bool disabled = false;
};

static void mtp_gemv_g(engine & e, q4_mtp_gpu_state & st, int dev, const void * w, uint32_t type, int K, int N,
                       const float * x, int xs, float * out, int os, const float * act_up = nullptr, int tb = 1) {
    if (!w || N <= 0) {
        return;
    }
    gemv_seg s{};
    s.dev = dev;
    s.w = w;
    s.type = type;
    s.K = K;
    s.n_rows = N;
    s.x = x;
    s.x_stride = xs;
    s.act_up = act_up;
    s.out = out;
    s.out_stride = os;
    s.alpha = 1.0f;
    const int si = st.gseg_used;
    st.gseg_used = (si + 1) % st.gseg_cap;
    std::memcpy(st.hgsegs + si, &s, sizeof(s));
    sycl::queue & q = e.dev_queue(dev);
    q.memcpy(st.gsegs + si, st.hgsegs + si, sizeof(s));
    mtp_be(e, dev).gemv_group(type, st.gsegs + si, 1, N, tb, 0, tb > 1 ? 1 : 0);
}

static void mtp_gemv_segs_g(engine & e, q4_mtp_gpu_state & st, int dev, const gemv_seg * src, int nsegs,
                            int total_rows) {
    if (nsegs <= 0 || total_rows <= 0) {
        return;
    }
    int si = st.gseg_used;
    if (si + nsegs > st.gseg_cap) {
        si = 0;
    }
    st.gseg_used = (si + nsegs) % st.gseg_cap;
    std::memcpy(st.hgsegs + si, src, (size_t)nsegs * sizeof(gemv_seg));
    sycl::queue & q = e.dev_queue(dev);
    q.memcpy(st.gsegs + si, st.hgsegs + si, (size_t)nsegs * sizeof(gemv_seg));
    mtp_be(e, dev).gemv_group(src[0].type, st.gsegs + si, nsegs, total_rows, 1, 0, 0);
}

static void mtp_chain_body(engine & e, q4_mtp_gpu_state & st, int nsp, int pos_host, bool update_idx) {
    const hparams & hp = e.m.hp;
    const int dev = st.dev;
    const int n_embd = st.n_embd, hc = st.hc, hc_dim = st.hc_dim, lr = st.low_rank;
    sycl::queue & q = e.dev_queue(dev);
    compute_backend & be = mtp_be(e, dev);

    q4_mtp_cat_launch(q, st.emb_norm_dev, st.res, st.hnorm, st.cat, hc, n_embd, hp.rms_eps);
    if (st.i8_dense) {
        mtp_i8_eh(st, q, st.cat);
    } else {
        static const bool eh_fuse = si::env::i32("PF_Q4_MTP_EH_FUSE", 1) != 0;
        if (eh_fuse && hc <= 4) {
            gemv_seg ss[4];
            for (int s = 0; s < hc; s++) {
                gemv_seg & g = ss[s];
                g = gemv_seg{};
                g.dev = dev;
                g.w = st.eh_proj;
                g.type = st.eh_proj_wt.type;
                g.K = st.eh_proj_wt.K;
                g.n_rows = st.eh_proj_wt.N;
                g.x = st.cat + (size_t)s * 2 * (size_t)n_embd;
                g.x_stride = 2 * n_embd;
                g.out = st.res + (size_t)s * n_embd;
                g.out_stride = n_embd;
                g.alpha = 1.0f;
            }
            mtp_gemv_segs_g(e, st, dev, ss, hc, hc * st.eh_proj_wt.N);
        } else {
            for (int s = 0; s < hc; s++) {
                mtp_gemv_g(e, st, dev, st.eh_proj, st.eh_proj_wt.type, st.eh_proj_wt.K, st.eh_proj_wt.N,
                           st.cat + (size_t)s * 2 * (size_t)n_embd, 2 * n_embd, st.res + (size_t)s * n_embd, n_embd);
            }
        }
    }

    auto run_hc = [&](const gpu_hc & H, const q4_mtp_i8w & dW, const q4_mtp_i8w & uW, const q4_mtp_i8w * injW) {
        if (st.i8_dense) {
            mtp_i8_hc(st, q, H.norm, dW, uW, H.inj, H.it, st.mixed, hp.rms_eps, injW);
            return;
        }
        q4_hc_norm_launch(q, st.res, H.norm, st.xn, 1, n_embd, hc, hp.rms_eps);
        mtp_gemv_g(e, st, dev, H.down, H.dt, H.dK, H.dN, st.xn, hc_dim, st.lo, lr);
        q4_silu_scale_launch(q, st.lo, lr, 1.0f / (float)hc);
        mtp_gemv_g(e, st, dev, H.up, H.ut, lr, hc_dim, st.lo, lr, st.gate, hc_dim);
        if (H.inj) {
            mtp_gemv_g(e, st, dev, H.inj, H.it, H.iK, H.iN, st.xn, hc_dim, st.inj, hc);
        }
        q4_hc_mix_launch(q, st.xn, st.gate, st.mixed, 1, n_embd, hc);
    };
    const bool hcfuse = mtp_hc_fuse_ok(st);

    const gpu_hc hca{st.hca_norm, st.hca_down, st.gt, hc_dim, lr, st.hca_up, st.gt, lr, hc_dim,
                     st.hca_inject, st.gt, hc_dim, hc};
    gpu_hc hca2 = hca;
    hca2.ut = st.hca_inject_wt.type;
    hca2.it = st.hca_inject_wt.type;
    if (hcfuse) {
        q4_hc_norm_launch(q, st.res, st.hca_norm, st.xn, 1, n_embd, hc, hp.rms_eps);
        i8_grp_seg sd = mtp_i8seg(st.i8_hca_down, st.lo);
        i8_grp_quant_gemv_launch(q, &sd, 1, st.i8_hca_down.N, st.xn, nullptr, st.i8_hca_down.K, 1.0f / (float)hc);
        mtp_hc_up_mix(st, q, st.i8_hca_up, st.hca_inject, st.hca_inject_wt.type, st.mixed, hc);
    } else {
        run_hc(hca2, st.i8_hca_down, st.i8_hca_up, &st.i8_hca_inject);
    }

    float * inj_attn = st.inj;
    const int qdim = st.n_head * 2 * st.head_dim;
    const int odim = st.n_head * st.head_dim;
    const int kdim = st.n_head_kv * st.head_dim;
    if (st.k5_dense) {
        if (mtp_k5_quant(st, q, st.mixed, n_embd, 1, n_embd)) {
            mtp_k5_apply(st, q, st.i8_wq, 1, n_embd, st.qbuf, qdim);
            mtp_k5_apply(st, q, st.i8_wk, 1, n_embd, st.kbuf, kdim);
            mtp_k5_apply(st, q, st.i8_wv, 1, n_embd, st.vbuf, kdim);
        }
    } else if (st.i8_dense) {
        i8_grp_seg sv[3] = {mtp_i8seg(st.i8_wq, st.qbuf), mtp_i8seg(st.i8_wk, st.kbuf),
                            mtp_i8seg(st.i8_wv, st.vbuf)};
        i8_grp_quant_gemv_fast_launch(q, sv, 3, qdim + 2 * kdim, st.mixed, nullptr, n_embd, 0.f);
    } else {
        mtp_gemv_g(e, st, dev, st.wq, st.gt, n_embd, qdim, st.mixed, n_embd, st.qbuf, qdim);
        mtp_gemv_g(e, st, dev, st.wk, st.gt, n_embd, kdim, st.mixed, n_embd, st.kbuf, kdim);
        mtp_gemv_g(e, st, dev, st.wv, st.gt, n_embd, kdim, st.mixed, n_embd, st.vbuf, kdim);
    }
    {
        kv_scope ks(st.kv_type, st.kv_type);
        be.qk_norm_rope(st.qbuf, st.kbuf, st.vbuf, st.q_norm, st.k_norm, st.kv_k, st.kv_v, st.tables, st.info_dev,
                        st.n_head, st.n_head_kv, st.head_dim, st.n_rot, st.rope_base, e.rope_freqs_for(dev), 1.0f,
                        hp.rms_eps, st.max_blocks, 1, 1, st.kv_ksc, st.kv_vsc);
        if (!mtp_draft_try_qsa(e, st, pos_host, update_idx)) {
            be.attn(st.qbuf, st.qbuf, st.kv_k, st.kv_v, st.partials, st.tables, st.n_head, st.n_head_kv,
                    st.head_dim, nsp, st.info_dev, st.attn_scale, st.max_blocks, 1, 1,
                    nsp == 1 ? st.attn_out : nullptr, -1, st.kv_ksc, st.kv_vsc);
            if (nsp > 1) {
                be.attn_combine(st.partials, st.qbuf, st.attn_out, st.info_dev, st.n_head, st.head_dim, nsp, 1,
                                1);
            }
        }
    }
    if (st.k5_dense) {
        if (mtp_k5_quant(st, q, st.attn_out, odim, 1, odim)) {
            mtp_k5_apply(st, q, st.i8_wo, 1, odim, st.block, n_embd);
        }
    } else if (st.i8_dense) {
        i8_grp_seg sw = mtp_i8seg(st.i8_wo, st.block);
        i8_grp_quant_gemv_fast_launch(q, &sw, 1, n_embd, st.attn_out, nullptr, odim, 0.f);
    } else {
        mtp_gemv_g(e, st, dev, st.wo, st.gt, odim, n_embd, st.attn_out, odim, st.block, n_embd);
    }
    if (hcfuse) {
        mtp_hc_combine_down(st, q, st.res, st.res2, st.block, inj_attn, st.hcf_norm, st.i8_hcf_down, hp.rms_eps);
    } else {
        q4_hc_combine_launch(q, st.res, st.block, inj_attn, 1, n_embd, hc);
    }

    gpu_hc hcf{st.hcf_norm, st.hcf_down, st.gt, hc_dim, lr, st.hcf_up, st.gt, lr, hc_dim,
               st.hcf_inject, st.gt, hc_dim, hc};
    hcf.ut = st.hcf_inject_wt.type;
    hcf.it = st.hcf_inject_wt.type;
    if (hcfuse) {
        mtp_hc_up_mix(st, q, st.i8_hcf_up, st.hcf_inject, st.hcf_inject_wt.type, st.mixed, hc);
    } else {
        run_hc(hcf, st.i8_hcf_down, st.i8_hcf_up, &st.i8_hcf_inject);
    }
    float * inj_ffn = st.inj;
    const int npairs = st.top_k;
    const int n_act = std::min(st.n_expert, npairs);
    bool sh_gu_done = false, sh_dn_done = false;
    const bool rt_folded = mtp_router_call(st, q, sh_gu_done, sh_dn_done);
    if (!rt_folded) {
        moe_csr_build_launch(q, st.ids, npairs, st.n_expert, st.csr_off, st.csr_cur, st.csr_active, st.csr_nact,
                             st.csr_pair);
    }
    const bool q8moe = si::env::i32("PF_Q4_MTP_Q8MOE", 1) != 0 && st.gt == 8 && st.ut == 8 && st.dt == 8;
    if (q8moe) {
        if (!rt_folded) {
            moe_actq_launch(q, st.mixed, n_embd, 1, n_embd, st.moe_xq, st.moe_asa, st.moe_xs);
        }
        moe_gate_up_q8_0_launch(q, st.expert_g, st.expert_u, st.slot_map, st.pg, st.pu, st.csr_off, st.csr_pair,
                                st.csr_active, st.csr_nact, n_act, st.moe_xq, st.moe_asa, st.moe_h, st.n_ff_exp,
                                n_embd, st.n_ff_exp, st.top_k);
        moe_actq_launch(q, st.moe_h, st.n_ff_exp, npairs, st.n_ff_exp, st.moe_xq, st.moe_asa, st.moe_xs);
        moe_down_q8_0_launch(q, st.expert_d, st.slot_map, st.pd, st.csr_off, st.csr_pair, st.csr_active, st.csr_nact,
                             n_act, st.n_expert, npairs, st.moe_xq, st.moe_asa, st.moe_xs, st.moe_acc, n_embd, n_embd,
                             st.n_ff_exp);
    } else {
        moe_gate_up_launch(q, st.expert_g, st.expert_u, st.slot_map, st.pg, st.pu, st.csr_off, st.csr_pair,
                           st.csr_active, st.csr_nact, n_act, st.mixed, n_embd, st.moe_h, st.n_ff_exp, n_embd,
                           st.n_ff_exp, st.top_k, st.gt, st.ut);
        moe_down_launch(q, st.expert_d, st.slot_map, st.pd, st.csr_off, st.csr_pair, st.csr_active, st.csr_nact,
                        n_act, st.moe_h, st.n_ff_exp, st.moe_acc, n_embd, n_embd, st.n_ff_exp, st.dt);
    }
    q.memset(st.block, 0, (size_t)n_embd * sizeof(float));
    moe_reduce_launch(q, st.moe_acc, st.wts, st.top_k, 1, n_embd, n_embd, st.block, n_embd);
    if (st.k5_dense) {
        if (!sh_gu_done && mtp_k5_quant(st, q, st.mixed, n_embd, 1, n_embd)) {
            mtp_k5_apply(st, q, st.i8_ffn_gate, 1, n_embd, st.sh, 2 * st.n_ff);
            mtp_k5_apply(st, q, st.i8_ffn_up, 1, n_embd, st.sh + st.n_ff, 2 * st.n_ff);
            sh_gu_done = true;
        }
        if (!sh_dn_done && sh_gu_done) {
            vit_silu_mul_launch(q, st.sh, st.sh + st.n_ff, 2 * st.n_ff, st.gate, 1, st.n_ff);
            if (mtp_k5_quant(st, q, st.gate, st.n_ff, 1, st.n_ff)) {
                mtp_k5_apply(st, q, st.i8_ffn_down, 1, st.n_ff, st.shout, n_embd);
            }
        }
    } else if (st.i8_dense) {
        if (!sh_gu_done) {
            i8_grp_seg sg2[2] = {mtp_i8seg(st.i8_ffn_gate, st.sh), mtp_i8seg(st.i8_ffn_up, st.sh + st.n_ff)};
            i8_grp_quant_gemv_launch(q, sg2, 2, 2 * st.n_ff, st.mixed, nullptr, n_embd, 0.f);
        }
        if (!sh_dn_done) {
            i8_grp_seg sdn = mtp_i8seg(st.i8_ffn_down, st.shout);
            i8_grp_quant_gemv_launch(q, &sdn, 1, sdn.n_rows, st.sh, st.sh + st.n_ff, st.n_ff, 0.f);
        }
    } else {
        mtp_gemv_g(e, st, dev, st.ffn_gate, st.gt, n_embd, st.n_ff, st.mixed, n_embd, st.sh, 2 * st.n_ff);
        mtp_gemv_g(e, st, dev, st.ffn_up, st.gt, n_embd, st.n_ff, st.mixed, n_embd, st.sh + st.n_ff, 2 * st.n_ff);
        mtp_gemv_g(e, st, dev, st.ffn_down, st.gt, st.n_ff, n_embd, st.sh, 2 * st.n_ff, st.shout, n_embd,
                   st.sh + st.n_ff);
    }
    moe_gate_add_launch(q, st.gate_inp_shexp, st.gate_inp_shexp_type, st.mixed, n_embd, 1, n_embd, st.shout, n_embd,
                        st.block, n_embd);
    if (hcfuse) {
        mtp_hc_combine_down(st, q, st.res2, st.res, st.block, inj_ffn, st.hc_head_norm, st.i8_hc_head_down,
                            hp.rms_eps);
        mtp_hc_up_mix(st, q, st.i8_hc_head_up, nullptr, 8, st.hout, 0);
    } else {
        q4_hc_combine_launch(q, st.res, st.block, inj_ffn, 1, n_embd, hc);
        if (st.i8_dense) {
            mtp_i8_hc(st, q, st.hc_head_norm, st.i8_hc_head_down, st.i8_hc_head_up, nullptr, 0, st.hout, hp.rms_eps);
        } else {
            q4_hc_norm_launch(q, st.res, st.hc_head_norm, st.xn, 1, n_embd, hc, hp.rms_eps);
            mtp_gemv_g(e, st, dev, st.hc_head_down, st.gt, hc_dim, lr, st.xn, hc_dim, st.lo, lr);
            q4_silu_scale_launch(q, st.lo, lr, 1.0f / (float)hc);
            mtp_gemv_g(e, st, dev, st.hc_head_up, st.gt, lr, hc_dim, st.lo, lr, st.gate, hc_dim);
            q4_hc_mix_launch(q, st.xn, st.gate, st.hout, 1, n_embd, hc);
        }
    }
}

static mtp_draft_graph_entry * mtp_chain_get_graph(engine & e, q4_mtp_gpu_state & st, int nsp) {
    auto * G = static_cast<q4_mtp_draft_graphs *>(st.graphs);
    if (!G || G->disabled) {
        return nullptr;
    }
    for (auto & en : G->entries) {
        if (en.nsp == nsp) {
            return &en;
        }
    }
    sycl::queue & q = e.dev_queue(st.dev);
    try {
        q.wait();
        mtp_draft_graph_entry en;
        en.nsp = nsp;
        en.g = std::make_unique<sx::command_graph<sx::graph_state::modifiable>>(q.get_context(), q.get_device());
        en.g->begin_recording(q);
        q.memcpy((char *)st.info_dev + offsetof(step_info, pos), &st.h_fields[0], sizeof(int32_t));
        q.memcpy((char *)st.info_dev + offsetof(step_info, tokens), &st.h_fields[1], sizeof(int32_t));
        q.memcpy(st.emb_norm_dev, st.h_emb_norm, (size_t)st.n_embd * sizeof(float));
        st.gseg_used = 0;
        mtp_chain_body(e, st, nsp, 0, false);
        en.g->end_recording();
        en.e = std::make_unique<sx::command_graph<sx::graph_state::executable>>(en.g->finalize());
        G->entries.push_back(std::move(en));
        if (si::env::flag("PF_Q4_MTP_TIME")) {
            si::logf("[q4mtp] draft chain graph nsp=%d captured\n", nsp);
        }
        return &G->entries.back();
    } catch (const std::exception & ex) {
        si::logf("[q4mtp] draft chain graph nsp=%d capture failed: %s - direct launches\n", nsp, ex.what());
        G->disabled = true;
        return nullptr;
    }
}

static int mtp_chain_head_readout(engine & e, q4_mtp_gpu_state & st, int pos) {
    const hparams & hp = e.m.hp;
    const int dev = st.dev;
    const int n_embd = st.n_embd;
    static const bool mtp_head_split_on = si::env::i32("PF_Q4_MTP_HEAD_SPLIT", 1) != 0;
    const bool split_head = dev >= 0 && e.multi_dev && e.backends_.size() >= 2 && st.hstage_host
                            && e.q4x_.q4_head_split_ready_ && mtp_head_split_on;
    int am = 0;
    if (split_head) {
        int N = (int)e.m.output.N;
        const int half = e.q4x_.q4_head_half_;
        const int n_hi = N - half;
        sycl::queue & q0 = e.dev_queue(0);
        sycl::queue & qd = e.dev_queue(dev);
        const size_t hbytes = (size_t)n_embd * sizeof(float);
        i8_grp_seg shi{e.q4x_.q4_head_hi_w8_, e.q4x_.q4_head_hi_wsc_, n_hi, e.q4x_.q4_head_logits_hi_, n_hi, 1.0f,
                       nullptr, 0};
        i8_grp_seg slo{e.q4x_.q4_head_lo_w8_, e.q4x_.q4_head_lo_wsc_, half, e.q4x_.q4_head_logits_lo_, half, 1.0f,
                       nullptr, N};
        using hclk = std::chrono::steady_clock;
        const bool hct = si::env::flag("PF_Q4_MTP_CHAIN_TIME");
        const auto h0 = hclk::now();
        if (dev == 1) {
            // Stage hout to device 0 while device 1 starts its upper half.
            auto ev_h = qd.memcpy(st.hstage_host, st.hout, hbytes);
            i8_grp_quant_gemv_fast_launch(qd, &shi, 1, n_hi, st.hout, nullptr, n_embd, 0.f);
            mtp_argmax_launch(qd, e.q4x_.q4_head_logits_hi_, n_hi, e.q4x_.q4_head_am_idx_hi_,
                             e.q4x_.q4_head_am_val_hi_, 1);
            qd.memcpy(e.q4x_.q4_head_am_host_hi_, e.q4x_.q4_head_am_idx_hi_, sizeof(int32_t));
            auto ev_hi = qd.memcpy(e.q4x_.q4_head_amv_host_hi_, e.q4x_.q4_head_am_val_hi_, sizeof(float));
            const auto h1 = hclk::now();
            ev_h.wait();
            const auto h2 = hclk::now();
            q0.memcpy(st.hout0, st.hstage_host, hbytes);
            i8_grp_quant_gemv_fast_launch(q0, &slo, 1, half, st.hout0, nullptr, n_embd, 0.f);
            mtp_argmax_launch(q0, e.q4x_.q4_head_logits_lo_, half, e.q4x_.q4_head_am_idx_lo_,
                             e.q4x_.q4_head_am_val_lo_, 1);
            q0.memcpy(e.q4x_.q4_head_am_host_lo_, e.q4x_.q4_head_am_idx_lo_, sizeof(int32_t));
            auto ev_lo = q0.memcpy(e.q4x_.q4_head_amv_host_lo_, e.q4x_.q4_head_am_val_lo_, sizeof(float));
            const auto h3 = hclk::now();
            ev_lo.wait();
            ev_hi.wait();
            const auto h4 = hclk::now();
            if (hct && (pos < 36 || pos % 64 == 0)) {
                auto hm = [](hclk::time_point a, hclk::time_point b) {
                    return std::chrono::duration<double, std::milli>(b - a).count();
                };
                si::logf("[q4mtph] pos=%d enq=%.3f wait_hout=%.3f lo=%.3f wait=%.3f ms\n", pos, hm(h0, h1),
                         hm(h1, h2), hm(h2, h3), hm(h3, h4));
            }
        } else {
            auto ev_h = q0.memcpy(st.hstage_host, st.hout, hbytes);
            i8_grp_quant_gemv_fast_launch(q0, &slo, 1, half, st.hout, nullptr, n_embd, 0.f);
            mtp_argmax_launch(q0, e.q4x_.q4_head_logits_lo_, half, e.q4x_.q4_head_am_idx_lo_,
                             e.q4x_.q4_head_am_val_lo_, 1);
            q0.memcpy(e.q4x_.q4_head_am_host_lo_, e.q4x_.q4_head_am_idx_lo_, sizeof(int32_t));
            q0.memcpy(e.q4x_.q4_head_amv_host_lo_, e.q4x_.q4_head_am_val_lo_, sizeof(float));
            ev_h.wait();
            sycl::queue & q1 = e.dev_queue(1);
            q1.memcpy(e.q4x_.q4_head_mixed_hi_, st.hstage_host, hbytes);
            i8_grp_quant_gemv_fast_launch(q1, &shi, 1, n_hi, e.q4x_.q4_head_mixed_hi_, nullptr, n_embd, 0.f);
            mtp_argmax_launch(q1, e.q4x_.q4_head_logits_hi_, n_hi, e.q4x_.q4_head_am_idx_hi_,
                             e.q4x_.q4_head_am_val_hi_, 1);
            q1.memcpy(e.q4x_.q4_head_am_host_hi_, e.q4x_.q4_head_am_idx_hi_, sizeof(int32_t));
            q1.memcpy(e.q4x_.q4_head_amv_host_hi_, e.q4x_.q4_head_am_val_hi_, sizeof(float));
        }
        if (dev != 1) {
            q0.wait();
            e.dev_queue(1).wait();
        }
        const int i0 = *e.q4x_.q4_head_am_host_lo_;
        const float v0 = *e.q4x_.q4_head_amv_host_lo_;
        const int i1 = *e.q4x_.q4_head_am_host_hi_ + half;
        const float v1 = *e.q4x_.q4_head_amv_host_hi_;
        am = (v1 > v0) ? i1 : i0;
    } else {
        sycl::queue & q = e.dev_queue(dev);
        if (dev != 0) {
            if (st.hstage_host) {
                q.memcpy(st.hstage_host, st.hout, (size_t)n_embd * sizeof(float)).wait();
                e.dev_queue(0).memcpy(st.hout0, st.hstage_host, (size_t)n_embd * sizeof(float));
            } else {
                static thread_local std::vector<float> hstage;
                hstage.resize((size_t)n_embd);
                q.memcpy(hstage.data(), st.hout, (size_t)n_embd * sizeof(float)).wait();
                e.dev_queue(0).memcpy(st.hout0, hstage.data(), (size_t)n_embd * sizeof(float));
            }
        }
        const float * hx = (dev == 0) ? st.hout : st.hout0;
        mtp_head_gemv(e, st, hx, n_embd, st.logits, st.n_vocab);
        mtp_argmax_launch(e.dev_queue(0), st.logits, st.n_vocab, st.argmax, nullptr, 1);
        e.dev_queue(0).memcpy(&am, st.argmax, sizeof(int)).wait();
    }
    return am;
}

static void mtp_chain_embed_host(engine & e, q4_mtp_gpu_state & st, int32_t tok) {
    const int n_embd = st.n_embd;
    const wt & te = e.m.tok_embd;
    const uint8_t * row = (const uint8_t *)te.data + (size_t)tok * (size_t)e.m.tok_embd_row_bytes;
    if ((int)st.h_emb.size() < n_embd) {
        st.h_emb.resize((size_t)n_embd);
    }
    dequantize_row(te.type, row, st.h_emb.data(), n_embd);
    cpu_q4_hc_norm(st.h_emb.data(), st.enorm_host, st.h_emb_norm, nullptr, 1, n_embd, 1, e.m.hp.rms_eps);
}

static int mtp_chain_step(engine & e, q4_mtp_gpu_state & st, int32_t tok, int pos) {
    static const bool ctime = si::env::flag("PF_Q4_MTP_CHAIN_TIME");
    using clk_t = std::chrono::steady_clock;
    auto ms = [](clk_t::time_point a, clk_t::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto t0 = clk_t::now();
    mtp_chain_embed_host(e, st, tok);
    const auto t1 = clk_t::now();
    st.h_fields[0] = pos;
    st.h_fields[1] = tok;
    const int nkv = pos + 1;
    const int nsp = mtp_draft_attn_nsp(e, st.dev, nkv);
    sycl::queue & q = e.dev_queue(st.dev);
    const bool sparse_step = mtp_draft_qsa_sparse_at(st, pos);
    mtp_draft_graph_entry * en = (!sparse_step && si::env::i32("PF_Q4_MTP_CHAIN_GRAPH", 1) != 0)
                                     ? mtp_chain_get_graph(e, st, nsp)
                                     : nullptr;
    if (en) {
        q.ext_oneapi_graph(*en->e);
        if (st.idx_ok && mtp_draft_qsa_enabled()) {
            mtp_idx_step_update(st, q, pos);
        }
    } else {
        q.memcpy((char *)st.info_dev + offsetof(step_info, pos), &st.h_fields[0], sizeof(int32_t));
        q.memcpy((char *)st.info_dev + offsetof(step_info, tokens), &st.h_fields[1], sizeof(int32_t));
        q.memcpy(st.emb_norm_dev, st.h_emb_norm, (size_t)st.n_embd * sizeof(float));
        st.gseg_used = 0;
        mtp_chain_body(e, st, nsp, pos, true);
    }
    const auto t2 = clk_t::now();
    const int am = mtp_chain_head_readout(e, st, pos);
    const auto t3 = clk_t::now();
    if (ctime && (pos < 36 || pos % 64 == 0)) {
        si::logf("[q4mtpc] pos=%d tok=%d graph=%d embed=%.3f launch=%.3f head=%.3f total=%.3f ms\n", pos, tok,
                 en ? 1 : 0, ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t0, t3));
    }
    return am;
}

} // namespace

size_t q4_mtp_gpu_state_bytes(const q4_mtp_gpu_state & st) {
    size_t n = 0;
    for (size_t v : st.alloc_dev) {
        n += v;
    }
    return n;
}

bool q4_mtp_gpu_init(engine & e, q4_mtp_gpu_state & st, int cap, int dev) {
    const qwen4exp_model_extras & MX = q4_model(e.m);
    if (!q4_mtp_enabled(e) || !MX.draft_layer) {
        si::logf("[q4mtp] GPU draft unavailable (no NextN block or PF_Q4_MTP_DRAFT is off)\n");
        return false;
    }
    const hparams & hp = e.m.hp;
    const qwen4exp_hparams & qh = q4_hp(hp);
    const layer_t & L = *MX.draft_layer;
    const qwen4exp_layer & X = q4_layer(L);
    st = q4_mtp_gpu_state{};
    st.dev = e.multi_dev ? dev : 0;
    if (e.multi_dev && (st.dev < 0 || (size_t)st.dev >= e.backends_.size() || e.dev_kind_[(size_t)st.dev] == 1)) {
        si::logf("[q4mtp] GPU draft: device %d is not a GPU partition\n", dev);
        return false;
    }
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
    st.n_ff_exp = hp.n_ff_exp;
    st.n_expert = hp.n_expert;
    st.top_k = hp.n_expert_used;
    st.attn_scale = hp.attn_scale;
    st.eps = hp.rms_eps;
    st.rope_base = hp.rope_base;
    st.max_blocks = (cap + kDraftBlkGpu - 1) / kDraftBlkGpu + 1;

    const int devi = st.dev;
    sycl::queue & q = e.dev_queue(devi);
    sycl::queue & q0 = e.dev_queue(0);
    size_t kv_bytes = 0, kv_sc_elems = 0;
    try {
        mtp_uploader up(e, st, devi);
        st.hstage_host = (float *)sycl::malloc_host((size_t)st.n_embd * sizeof(float), q0);
        st.hnext_host = (float *)sycl::malloc_host((size_t)st.hc_dim * sizeof(float), q0);

        // KV ring (PF_Q4_MTP_DRAFT_KV), identity block table, host-USM step_info.
        {
        st.kv_type = mtp_draft_kv_type(e, devi);
        kv_bytes = mtp_kv_pool_bytes((size_t)st.max_blocks, st.n_head_kv, st.head_dim, st.kv_type);
        kv_sc_elems = kv_dtype_has_scales(st.kv_type)
                              ? mtp_kv_scale_elems((size_t)st.max_blocks, st.n_head_kv, st.head_dim)
                              : 0;
        st.kv_k = mtp_alloc(e, st, devi, kv_bytes);
        st.kv_v = mtp_alloc(e, st, devi, kv_bytes);
        q.memset(st.kv_k, 0, kv_bytes);
        q.memset(st.kv_v, 0, kv_bytes);
        if (kv_sc_elems) {
            st.kv_ksc = (sycl::half *)mtp_alloc(e, st, devi, kv_sc_elems * sizeof(sycl::half));
            st.kv_vsc = (sycl::half *)mtp_alloc(e, st, devi, kv_sc_elems * sizeof(sycl::half));
            q.memset(st.kv_ksc, 0, kv_sc_elems * sizeof(sycl::half));
            q.memset(st.kv_vsc, 0, kv_sc_elems * sizeof(sycl::half));
        }
        st.tables = mtp_i32(e, st, devi, (size_t)kMaxB * (size_t)st.max_blocks);
        std::vector<int32_t> tab((size_t)kMaxB * (size_t)st.max_blocks, 0);
        for (int i = 0; i < st.max_blocks; i++) {
            tab[(size_t)i] = i;
        }
        q.memcpy(st.tables, tab.data(), tab.size() * sizeof(int32_t)).wait();
        st.info = (step_info *)sycl::malloc_host(sizeof(step_info), q);
        // Device-resident draft chain state: device step_info mirror, the
        // pinned enorm(emb) row / step fields / residual staging, and the
        // stable descriptor ring the recorded draft graph reads.
        st.info_dev = (step_info *)mtp_alloc(e, st, devi, sizeof(step_info));
        step_info init{};
        init.n_rows = 1;
        init.n_real = 1;
        init.tpb = kDraftBlkGpu;
        init.pos[0] = 0;
        init.slot[0] = 0;
        init.active[0] = 1;
        init.n_real_row[0] = 1;
        init.mrope_on = 0;
        init.img_embd = nullptr;
        init.tokens[0] = 0;
        for (int i = 0; i < kMaxB * kMaxT; i++) {
            init.img_row[i] = -1;
        }
        q.memcpy(st.info_dev, &init, sizeof(init)).wait();
        st.h_fields = (int32_t *)sycl::malloc_host(2 * sizeof(int32_t), q);
        st.h_emb_norm = (float *)sycl::malloc_host((size_t)st.n_embd * sizeof(float), q);
        st.h_prev_stage = (float *)sycl::malloc_host((size_t)st.hc_dim * sizeof(float), q);
        st.emb_norm_dev = mtp_f32(e, st, devi, (size_t)st.n_embd);
        st.gseg_cap = 128;
        st.hgsegs = (gemv_seg *)sycl::malloc_host((size_t)st.gseg_cap * sizeof(gemv_seg), q);
        st.gsegs = (gemv_seg *)mtp_alloc(e, st, devi, (size_t)st.gseg_cap * sizeof(gemv_seg));
        st.chain_ok = st.h_fields && st.h_emb_norm && st.h_prev_stage && st.hgsegs && st.gsegs && st.emb_norm_dev
                      && st.info_dev;
        if (st.chain_ok) {
            auto * G = new q4_mtp_draft_graphs();
            G->entries.reserve(64);
            st.graphs = G;
        }
    }

    // Scratch.
    st.cat = mtp_f32(e, st, devi, (size_t)st.hc * 2 * (size_t)st.n_embd);
    st.res = mtp_f32(e, st, devi, (size_t)st.hc_dim);
    st.res2 = mtp_f32(e, st, devi, (size_t)st.hc_dim);
    st.xn = mtp_f32(e, st, devi, (size_t)st.hc_dim);
    st.lo = mtp_f32(e, st, devi, (size_t)st.low_rank);
    st.gate = mtp_f32(e, st, devi, (size_t)st.hc_dim);
    st.inj = mtp_f32(e, st, devi, (size_t)st.hc);
    st.mixed = mtp_f32(e, st, devi, (size_t)st.n_embd);
    st.qbuf = mtp_f32(e, st, devi, (size_t)st.n_head * 2 * (size_t)st.head_dim);
    st.kbuf = mtp_f32(e, st, devi, (size_t)st.n_head_kv * (size_t)st.head_dim);
    st.vbuf = mtp_f32(e, st, devi, (size_t)st.n_head_kv * (size_t)st.head_dim);
    st.attn_out = mtp_f32(e, st, devi, (size_t)st.n_head * (size_t)st.head_dim);
    st.partials = mtp_f32(e, st, devi, (size_t)st.n_head * 64 * (2 + (size_t)st.head_dim));
    st.block = mtp_f32(e, st, devi, (size_t)st.n_embd);
    st.sh = mtp_f32(e, st, devi, (size_t)2 * st.n_ff);
    st.shout = mtp_f32(e, st, devi, (size_t)st.n_embd);
    st.hout = mtp_f32(e, st, devi, (size_t)st.n_embd);
    st.hout0 = mtp_f32(e, st, 0, (size_t)st.n_embd);
    st.logits = mtp_f32(e, st, 0, (size_t)st.n_vocab);
    st.argmax = mtp_i32(e, st, 0, 1);
    st.moe_logits = mtp_f32(e, st, devi, (size_t)st.n_expert);
    const int npairs = st.top_k;
    st.ids = mtp_i32(e, st, devi, (size_t)npairs);
    st.wts = mtp_f32(e, st, devi, (size_t)npairs);
    st.moe_h = mtp_f32(e, st, devi, (size_t)npairs * (size_t)st.n_ff_exp);
    st.moe_acc = mtp_f32(e, st, devi, (size_t)npairs * (size_t)st.n_embd);
    {
        const size_t xq_n = std::max((size_t)npairs * (size_t)st.n_ff_exp, (size_t)st.n_embd);
        const size_t xg_n = std::max((size_t)npairs * (size_t)(st.n_ff_exp / 32), (size_t)(st.n_embd / 32));
        st.moe_xq = (int8_t *)mtp_alloc(e, st, devi, xq_n);
        st.moe_asa = (uint16_t *)mtp_alloc(e, st, devi, xg_n * sizeof(uint16_t));
        st.moe_xs = mtp_f32(e, st, devi, xg_n);
    }
    st.csr_off = mtp_i32(e, st, devi, (size_t)st.n_expert + 1);
    st.csr_cur = mtp_i32(e, st, devi, (size_t)st.n_expert);
    st.csr_active = mtp_i32(e, st, devi, (size_t)st.n_expert);
    st.csr_pair = mtp_i32(e, st, devi, (size_t)npairs);
    st.csr_nact = mtp_i32(e, st, devi, 1);
    st.slot_map = mtp_i32(e, st, devi, (size_t)st.n_expert);
    {
        std::vector<int32_t> sm((size_t)st.n_expert);
        for (int i = 0; i < st.n_expert; i++) {
            sm[(size_t)i] = i;
        }
        q.memcpy(st.slot_map, sm.data(), sm.size() * sizeof(int32_t)).wait();
    }
    st.seg_cap = 512;
    st.hsegs = (gemv_seg *)sycl::malloc_host((size_t)st.seg_cap * sizeof(gemv_seg), q);
    st.segs = (gemv_seg *)mtp_alloc(e, st, devi, (size_t)st.seg_cap * sizeof(gemv_seg));
    if (devi != 0) {
        st.hsegs0 = (gemv_seg *)sycl::malloc_host((size_t)st.seg_cap * sizeof(gemv_seg), q0);
        st.segs0 = (gemv_seg *)mtp_alloc(e, st, 0, (size_t)st.seg_cap * sizeof(gemv_seg));
    } else {
        st.hsegs0 = st.hsegs;
        st.segs0 = st.segs;
    }

    // Verify/rollback buffers: per-token GDN snapshots, conv taps and the
    // pre-verify conv window per device, plus the verify head.  They are sized
    // for the request's actual k+1 rows in mtp_verify_ensure() (kMaxVerifyRows
    // is only the compile-time ceiling: at k=4 the 9-row layout kept 4/9 of
    // the history region dead, and those snapshots dominate draft VRAM).
    {
        const int nd = e.multi_dev ? (int)e.backends_.size() : 1;
        e.q4x_.q4_verify_hist_.assign((size_t)nd, nullptr);
        e.q4x_.q4_verify_qsave_.assign((size_t)nd, nullptr);
        e.q4x_.q4_verify_convsave_.assign((size_t)nd, nullptr);
    }

    // Weights (the draft block lives outside model::layers, so nothing else
    // has uploaded them).
    const auto dense_ok = [](const wt & w) {
        return w.data && w.K > 0 && w.N > 0 && (w.K % 32) == 0 && quant_row_bytes(w.type, w.K) > 0;
    };
    const wt * dense_wts[] = {&L.wq,          &L.wk,          &L.wv,          &L.wo,
                              &L.ffn_gate,    &L.ffn_up,      &L.ffn_down,    &X.hc_attn.down,
                              &X.hc_attn.up,  &X.hc_attn.inject, &X.hc_ffn.down, &X.hc_ffn.up,
                              &X.hc_ffn.inject, &MX.draft_eh_proj, &MX.draft_head.down, &MX.draft_head.up};
    const bool want_dense = si::env::i32("PF_Q4_MTP_I8GEMV", 1) != 0 && st.hc == 4 && (st.n_embd % 32) == 0
                            && (st.low_rank % 32) == 0 && (st.n_ff % 32) == 0 && L.wq.K == st.n_embd
                            && L.wk.K == st.n_embd && L.wv.K == st.n_embd && L.wo.K == st.n_head * st.head_dim
                            && L.ffn_gate.K == st.n_embd && L.ffn_up.K == st.n_embd
                            && L.ffn_down.K == st.n_ff && X.hc_attn.down.K == st.hc_dim
                            && X.hc_attn.up.K == st.low_rank && X.hc_attn.inject.K == st.hc_dim
                            && X.hc_attn.inject.N == st.hc && X.hc_ffn.down.K == st.hc_dim
                            && X.hc_ffn.up.K == st.low_rank && X.hc_ffn.inject.K == st.hc_dim
                            && X.hc_ffn.inject.N == st.hc && MX.draft_eh_proj.K == 2 * st.n_embd
                            && MX.draft_head.down.K == st.hc_dim && MX.draft_head.up.K == st.low_rank;
    bool dense_all_ok = want_dense;
    bool all_q8 = true, all_k5 = true;
    for (const wt * w : dense_wts) {
        if (!dense_ok(*w)) {
            dense_all_ok = false;
            break;
        }
        if (w->type != 8) {
            all_q8 = false;
        }
        if (w->type != 13) {
            all_k5 = false;
        }
    }
    st.i8_dense = dense_all_ok && (all_q8 || all_k5);
    st.k5_dense = st.i8_dense && all_k5;
    const int cb_req = si::env::i32("PF_Q4_MTP_COMMIT_BATCH", 16);
    const bool cb_geom = st.i8_dense && cb_req > 1 && st.hc == 4 && st.n_embd == 2048 && st.low_rank == 256
                         && st.hc_dim == 8192 && X.hc_attn.inject.data && X.hc_attn.inject.K == st.hc_dim
                         && X.hc_attn.inject.N == st.hc && si::dev::wg_clamped_for_queue(q, 512) >= 512;
    const bool cb_eh_shared = cb_geom && !st.k5_dense && si::env::i32("PF_Q4_MTP_EH_SHARED", 1) != 0
                              && (st.n_embd % 32) == 0;
    const bool cb_big = cb_geom && si::env::i32("PF_Q4_MTP_BIG_BATCH", 1) != 0 && cb_req > 8;
    const int cb_max = cb_geom ? std::min(cb_big ? 16 : 8, cb_req) : 1;
    st.cb_eh_shared = cb_eh_shared;
    st.commit_big_cap = cb_big ? cb_max : 0;
    if (st.i8_dense) {
        const size_t K = (size_t)2 * (size_t)st.n_embd;
        const size_t ng = K / 32;
        st.eh_xq = (int8_t *)mtp_alloc(e, st, devi, (size_t)st.hc * K);
        st.eh_asa = (uint16_t *)mtp_alloc(e, st, devi, (size_t)st.hc * ng * sizeof(uint16_t));
        st.eh_xs = mtp_f32(e, st, devi, (size_t)st.hc * ng);
        if (st.k5_dense) {
            st.k5_rows_cap = std::max(16, 16 * st.hc);
            st.k5_k_cap = std::max({2 * st.n_embd, st.hc_dim, st.n_embd, st.low_rank, st.n_ff});
            st.k5_xq = (int8_t *)mtp_alloc(e, st, devi, (size_t)st.k5_rows_cap * (size_t)st.k5_k_cap);
            st.k5_asa = (uint16_t *)mtp_alloc(e, st, devi,
                                              (size_t)st.k5_rows_cap * (size_t)(st.k5_k_cap / 32) * sizeof(uint16_t));
            st.k5_xs = mtp_f32(e, st, devi, (size_t)st.k5_rows_cap * (size_t)(st.k5_k_cap / 32));
        }
        for (int ci = 0; ci < 2; ci++) {
            st.commit_cat_dev[ci] = mtp_f32(e, st, devi, (size_t)cb_max * st.hc * 2 * (size_t)st.n_embd);
            st.commit_cat_host[ci] = (float *)sycl::malloc_host(
                    (size_t)cb_max * st.hc * 2 * (size_t)st.n_embd * sizeof(float), q);
            st.commit_info[ci] = (step_info *)sycl::malloc_host(sizeof(step_info), q);
            if (!st.commit_cat_host[ci] || !st.commit_info[ci]) {
                throw std::runtime_error("q4 mtp gpu: commit staging allocation failed");
            }
            e.reset_step_info(st.commit_info[ci]);
            st.commit_info[ci]->n_rows = 1;
            st.commit_info[ci]->n_real = 1;
            st.commit_info[ci]->tpb = kDraftBlkGpu;
            st.commit_info[ci]->pos[0] = 0;
            st.commit_info[ci]->slot[0] = 0;
            st.commit_info[ci]->active[0] = 1;
            st.commit_info[ci]->pc_active = 0;
            st.commit_info[ci]->mrope_on = 0;
        }
    }
    auto up_i8 = [&](const wt & w, q4_mtp_i8w & dst) {
        if (w.type == 8) {
            std::vector<int8_t> w8;
            std::vector<uint16_t> wsc;
            if (!mtp_copy_q8_verbatim(w, w8, wsc)) {
                throw std::runtime_error("q4 mtp gpu: Q8_0 dense plane copy failed");
            }
            dst.w8 = (const int8_t *)up.up(w8.data(), w8.size());
            dst.wsc = (const uint16_t *)up.up(wsc.data(), wsc.size() * sizeof(uint16_t));
        } else {
            si::k5t kt;
            if (!si::k5_pack(w.type, w.data, w.K, w.N, kt)) {
                throw std::runtime_error("q4 mtp gpu: native Q5_K dense plane pack failed");
            }
            dst.k5_vals = (const uint8_t *)up.up(kt.vals.data(), kt.vals.size());
            dst.k5_hi = (const uint8_t *)up.up(kt.hi.data(), kt.hi.size());
            dst.k5_scales = (const uint16_t *)up.up(kt.scale.data(), kt.scale.size() * sizeof(uint16_t));
            dst.k5_off = (const uint16_t *)up.up(kt.off.data(), kt.off.size() * sizeof(uint16_t));
        }
        dst.K = w.K;
        dst.N = w.N;
    };
    if (st.i8_dense) {
        up_i8(L.wq, st.i8_wq);
        up_i8(L.wk, st.i8_wk);
        up_i8(L.wv, st.i8_wv);
        up_i8(L.wo, st.i8_wo);
        up_i8(L.ffn_gate, st.i8_ffn_gate);
        up_i8(L.ffn_up, st.i8_ffn_up);
        up_i8(L.ffn_down, st.i8_ffn_down);
        up_i8(X.hc_attn.down, st.i8_hca_down);
        up_i8(X.hc_attn.up, st.i8_hca_up);
        up_i8(X.hc_attn.inject, st.i8_hca_inject);
        up_i8(X.hc_ffn.down, st.i8_hcf_down);
        up_i8(X.hc_ffn.up, st.i8_hcf_up);
        up_i8(X.hc_ffn.inject, st.i8_hcf_inject);
        up_i8(MX.draft_eh_proj, st.i8_eh);
        up_i8(MX.draft_head.down, st.i8_hc_head_down);
        up_i8(MX.draft_head.up, st.i8_hc_head_up);
    } else {
        st.wq = up.wt(L.wq);
        st.wk = up.wt(L.wk);
        st.wv = up.wt(L.wv);
        st.wo = up.wt(L.wo);
        st.ffn_gate = up.wt(L.ffn_gate);
        st.ffn_up = up.wt(L.ffn_up);
        st.ffn_down = up.wt(L.ffn_down);
        st.hca_down = up.wt(X.hc_attn.down);
        st.hca_up = up.wt(X.hc_attn.up);
        st.hcf_down = up.wt(X.hc_ffn.down);
        st.hcf_up = up.wt(X.hc_ffn.up);
        st.eh_proj = up.wt(MX.draft_eh_proj);
        st.hc_head_down = up.wt(MX.draft_head.down);
        st.hc_head_up = up.wt(MX.draft_head.up);
    }
    st.q_norm = (const float *)up.up(L.q_norm, (size_t)st.head_dim * sizeof(float));
    st.k_norm = (const float *)up.up(L.k_norm, (size_t)st.head_dim * sizeof(float));
    st.hca_norm = (const float *)up.up(X.hc_attn.norm, (size_t)st.hc_dim * sizeof(float));
    st.hcf_norm = (const float *)up.up(X.hc_ffn.norm, (size_t)st.hc_dim * sizeof(float));
    st.hca_inject = up.wt(X.hc_attn.inject);
    st.hcf_inject = up.wt(X.hc_ffn.inject);
    st.hca_inject_wt = X.hc_attn.inject;
    st.hcf_inject_wt = X.hc_ffn.inject;
    if (st.i8_dense && !st.k5_dense) {
        // q4_up_gemv only understands Q8_0(8)/bf16(30)/Q5_1(7)/F32; the bundled
        // draft's HC inject slice is Q5_K, which now keeps its native k5 planes
        // instead of being re-quantized.  The sidecar Q8_0 inject already has a
        // native raw copy for q4_up_gemv.
        auto inj_f32 = [&](const wt & w, const float *& dst) {
            if (w.type == 8 || w.type == 30 || w.type == 7) {
                return;
            }
            std::vector<float> f((size_t)w.N * (size_t)w.K);
            const size_t rb = quant_row_bytes(w.type, w.K);
            for (int n = 0; n < w.N; n++) {
                dequantize_row(w.type, (const char *)w.data + (size_t)n * rb,
                               f.data() + (size_t)n * (size_t)w.K, w.K);
            }
            dst = (const float *)up.up(f.data(), f.size() * sizeof(float));
        };
        inj_f32(X.hc_attn.inject, st.hca_inject_f32);
        inj_f32(X.hc_ffn.inject, st.hcf_inject_f32);
        if (st.hca_inject_f32) {
            st.hca_inject = st.hca_inject_f32;
            st.hca_inject_wt.type = 0;
        }
        if (st.hcf_inject_f32) {
            st.hcf_inject = st.hcf_inject_f32;
            st.hcf_inject_wt.type = 0;
        }
    }
    st.eh_proj_wt = MX.draft_eh_proj;
    // Draft QSA indexer: the NextN block is a QSA attention layer (the sidecar
    // ships blk.40.indexer.*), so above the dense-equivalence budget its
    // attention should select the top_k pooled keys instead of scanning the
    // entire KV ring.  The indexer pool/ring live beside the draft KV ring and
    // grow with it; the weights are tiny compared with the draft block.
    {
        const int inh = qh.idx_n_head, id = qh.idx_head_dim, topk = qh.idx_top_k;
        const int kp = qh.idx_kpool > 1 ? qh.idx_kpool : 4;
        const bool geom_ok = X.idx.ok() && X.idx.q_proj.data && X.idx.k_proj.data && X.idx.q_proj.type == 30
                             && X.idx.k_proj.type == 30 && X.idx.q_proj.K == st.n_embd && X.idx.k_proj.K == st.n_embd
                             && X.idx.q_proj.N == inh * id && X.idx.k_proj.N == id && inh > 0 && id > 0
                             && id <= 256 && topk > 0 && kp > 1 && st.head_dim == 256 && st.n_head_kv > 0
                             && st.n_head % st.n_head_kv == 0 && mtp_draft_qsa_enabled();
        if (geom_ok) {
            st.idx_inh = inh;
            st.idx_id = id;
            st.idx_top_k = topk;
            st.idx_kp = kp;
            st.idx_n_pool_max = topk / kp;
            st.idx_kraw_cap = 32;
            const size_t qbytes = quant_row_bytes(X.idx.q_proj.type, X.idx.q_proj.K) * (size_t)X.idx.q_proj.N;
            const size_t kbytes = quant_row_bytes(X.idx.k_proj.type, X.idx.k_proj.K) * (size_t)X.idx.k_proj.N;
            st.idx_q_proj = up.up(X.idx.q_proj.data, qbytes);
            st.idx_k_proj = up.up(X.idx.k_proj.data, kbytes);
            st.idx_q_norm = (const float *)up.up(X.idx.q_norm, (size_t)id * sizeof(float));
            st.idx_k_norm = (const float *)up.up(X.idx.k_norm, (size_t)id * sizeof(float));
            if (st.idx_q_proj && st.idx_k_proj && st.idx_q_norm && st.idx_k_norm) {
                const int npool = std::max(2, cap / kp + 2);
                st.idx_qact = mtp_f32(e, st, devi, (size_t)inh * (size_t)id);
                st.idx_kraw = mtp_f32(e, st, devi, (size_t)st.idx_kraw_cap * (size_t)id);
                st.idx_poolf = mtp_f32(e, st, devi, (size_t)st.idx_kraw_cap * (size_t)id);
                st.idx_scores = mtp_f32(e, st, devi, (size_t)npool);
                st.idx_pool = (sycl::half *)mtp_alloc(e, st, devi, (size_t)npool * (size_t)id * sizeof(sycl::half));
                st.idx_ring = (sycl::half *)mtp_alloc(e, st, devi, (size_t)kp * (size_t)id * sizeof(sycl::half));
                st.idx_pools = mtp_i32(e, st, devi, 512);
                st.idx_sel_cap = topk + kp + 4;
                st.idx_sel = mtp_i32(e, st, devi, (size_t)st.idx_sel_cap);
                st.idx_hist = (uint32_t *)mtp_alloc(e, st, devi, 512 * sizeof(uint32_t));
                st.idx_pref = (uint64_t *)mtp_alloc(e, st, devi, sizeof(uint64_t));
                st.idx_rem = mtp_i32(e, st, devi, 1);
                st.idx_cnt = mtp_i32(e, st, devi, 1);
                q.memset(st.idx_pool, 0, (size_t)npool * (size_t)id * sizeof(sycl::half));
                q.memset(st.idx_ring, 0, (size_t)kp * (size_t)id * sizeof(sycl::half));
                st.idx_ok = st.idx_qact && st.idx_kraw && st.idx_poolf && st.idx_scores && st.idx_pool && st.idx_ring
                            && st.idx_pools && st.idx_sel && st.idx_hist && st.idx_pref && st.idx_rem && st.idx_cnt;
            }
        }
    }
    if (cb_max > 1) {
        // Batched prompt staging scratch: the draft attention prefix runs as
        // M-row verify-shaped kernels over up to cb_max positions at once, so
        // the ~30 MB of dense weight streams per token are read once per batch.
        // With the shared-embedding compact path the M=16 kernels also accept
        // a 16-position batch (the compact eh kernel's row-group grid scales
        // its row groups with T); the buffers are sized for the larger batch.
        const int T = cb_max;
        const int qdim = st.n_head * 2 * st.head_dim;
        const int kdim = st.n_head_kv * st.head_dim;
        const int eh_rows = std::min(T, 3) * st.hc;
        const size_t ng_cat = (size_t)(2 * st.n_embd) / 32;
        const size_t ng_dn = (size_t)st.hc_dim / 32;
        const size_t ng_emb = (size_t)st.n_embd / 32;
        st.cb_res = mtp_f32(e, st, devi, (size_t)T * (size_t)st.hc_dim);
        st.cb_xn = mtp_f32(e, st, devi, (size_t)T * (size_t)st.hc_dim);
        st.cb_lo = mtp_f32(e, st, devi, (size_t)T * (size_t)st.low_rank);
        st.cb_inj = mtp_f32(e, st, devi, (size_t)T * (size_t)st.hc);
        st.cb_mixed = mtp_f32(e, st, devi, (size_t)T * (size_t)st.n_embd);
        st.cb_q = mtp_f32(e, st, devi, (size_t)T * (size_t)qdim);
        st.cb_k = mtp_f32(e, st, devi, (size_t)T * (size_t)kdim);
        st.cb_v = mtp_f32(e, st, devi, (size_t)T * (size_t)kdim);
        st.cb_gate = mtp_f32(e, st, devi, (size_t)T * (size_t)st.hc_dim);
        st.cb_eh_xq = (int8_t *)mtp_alloc(e, st, devi, (size_t)eh_rows * (size_t)(2 * st.n_embd));
        st.cb_eh_asa = (uint16_t *)mtp_alloc(e, st, devi, (size_t)eh_rows * ng_cat * sizeof(uint16_t));
        st.cb_eh_xs = mtp_f32(e, st, devi, (size_t)eh_rows * ng_cat);
        st.cb_dn_xq = (int8_t *)mtp_alloc(e, st, devi, (size_t)T * (size_t)st.hc_dim);
        st.cb_dn_asa = (uint16_t *)mtp_alloc(e, st, devi, (size_t)T * ng_dn * sizeof(uint16_t));
        st.cb_dn_xs = mtp_f32(e, st, devi, (size_t)T * ng_dn);
        st.cb_qkv_xq = (int8_t *)mtp_alloc(e, st, devi, (size_t)T * (size_t)st.n_embd);
        st.cb_qkv_asa = (uint16_t *)mtp_alloc(e, st, devi, (size_t)T * ng_emb * sizeof(uint16_t));
        st.cb_qkv_xs = mtp_f32(e, st, devi, (size_t)T * ng_emb);
        std::vector<uint16_t> wst((size_t)st.low_rank * ng_dn);
        if (!st.k5_dense) {
            // Row-major [N][ng] weight scales for the M-row HC down kernel; the
            // grouped-int8 planes store the transposed g-major plane, so derive
            // the scales from the same conversion instead of assuming Q8_0.
            std::vector<int8_t> dummy8;
            std::vector<uint16_t> gsc;
            if (!mtp_copy_q8_verbatim(X.hc_attn.down, dummy8, gsc)) {
                throw std::runtime_error("q4 mtp gpu: HC down Q8_0 scale plane failed");
            }
            for (int n = 0; n < st.low_rank; n++) {
                for (size_t g = 0; g < ng_dn; g++) {
                    wst[(size_t)n * ng_dn + g] = gsc[g * (size_t)st.low_rank + (size_t)n];
                }
            }
            st.cb_dn_wsc_t = (uint16_t *)up.up(wst.data(), wst.size() * sizeof(uint16_t));
        }
        if (!st.k5_dense && st.hca_inject_f32) {
            st.cb_inj_f32 = const_cast<float *>(st.hca_inject_f32);
        } else if (!st.k5_dense) {
            std::vector<float> if32((size_t)st.hc * (size_t)st.hc_dim);
            const wt & iw = X.hc_attn.inject;
            const size_t rb = quant_row_bytes(iw.type, st.hc_dim);
            for (int n = 0; n < st.hc; n++) {
                const char * row = (const char *)iw.data + (size_t)n * rb;
                dequantize_row(iw.type, (const char *)row, if32.data() + (size_t)n * (size_t)st.hc_dim,
                               st.hc_dim);
            }
            st.cb_inj_f32 = (float *)up.up(if32.data(), if32.size() * sizeof(float));
        }
        if (st.cb_eh_shared) {
            const size_t ng_emb = (size_t)st.n_embd / 32;
            st.cb_emb_xq = (int8_t *)mtp_alloc(e, st, devi, (size_t)T * (size_t)st.n_embd);
            st.cb_emb_asa = (uint16_t *)mtp_alloc(e, st, devi, (size_t)T * ng_emb * sizeof(uint16_t));
            st.cb_hp_xq = (int8_t *)mtp_alloc(e, st, devi, (size_t)T * (size_t)st.hc * (size_t)st.n_embd);
            st.cb_hp_asa = (uint16_t *)mtp_alloc(e, st, devi, (size_t)T * (size_t)st.hc * ng_emb * sizeof(uint16_t));
        }
        st.commit_batch_cap = std::min(8, cb_max);
    }
    st.enorm_host = MX.draft_enorm;
    st.hnorm_host = MX.draft_hnorm;
    st.enorm = (const float *)up.up(MX.draft_enorm, (size_t)st.n_embd * sizeof(float));
    st.hnorm = (const float *)up.up(MX.draft_hnorm, (size_t)st.hc_dim * sizeof(float));
    st.hc_head_norm = (const float *)up.up(MX.draft_head.norm, (size_t)st.hc_dim * sizeof(float));
    st.gate_inp_type = L.moe.gate_inp_type;
    st.gate_inp_shexp_type = L.moe.gate_inp_shexp_type;
    st.gate_inp = up.up(L.moe.gate_inp,
                         quant_row_bytes(st.gate_inp_type, st.n_embd) * (size_t)st.n_expert);
    st.gate_inp_shexp = up.up(L.moe.gate_inp_shexp, quant_row_bytes(st.gate_inp_shexp_type, st.n_embd));
    st.gt = L.moe.gate_exps.type;
    st.ut = L.moe.up_exps.type;
    st.dt = L.moe.down_exps.type;
    st.pg = L.moe.gate_exps.plane_bytes;
    st.pu = L.moe.up_exps.plane_bytes;
    st.pd = L.moe.down_exps.plane_bytes;
    st.expert_g = up.up(L.moe.gate_exps.data, (size_t)L.moe.gate_exps.E * st.pg);
    st.expert_u = up.up(L.moe.up_exps.data, (size_t)L.moe.up_exps.E * st.pu);
    st.expert_d = up.up(L.moe.down_exps.data, (size_t)L.moe.down_exps.E * st.pd);
    // The shared LM head stays where the trunk uploaded it (device 0).  With
    // the oneDNN dense store replacing the raw upload the raw device pointer is
    // absent; mtp_head_gemv reads the converted store then.
    st.out_head = nullptr;
    try {
        st.out_head = e.wptr(0, e.m.output.data);
    } catch (...) {
    }
    bool head_in_store = false;
    if (dnnl_gemm * D = e.dnnl_for(0)) {
        head_in_store = D->has_weight(e.m.output.data);
        const int8_t * w8 = nullptr;
        const uint16_t * wsc = nullptr;
        int wk = 0, wn = 0;
        if (D->weight_i8_group_planes(e.m.output.data, &w8, &wsc, &wk, &wn) && w8 && wsc && wk == st.n_embd
            && wn == st.n_vocab) {
            st.head_w8 = w8;
            st.head_wsc = wsc;
            st.head_i8_ok = true;
        }
    }
        if (!st.out_head && !head_in_store) {
            si::logf("[q4mtp] GPU draft: the LM head has no device copy\n");
            q4_mtp_gpu_free(e, st);
            return false;
        }
        // Split verify head: device 0's lower half of the full int8 store and
        // device 1's upper half store, each writing device-local logits and a
        // per-row partial argmax.  The buffers are allocated by
        // mtp_verify_ensure() for the request's row count.
        if (e.multi_dev && e.q4x_.q4_head_split_ready_ && e.q4x_.q4_head_lo_w8_ && e.q4x_.q4_head_hi_w8_
            && st.head_i8_ok && e.dnnl_for(0) && e.dnnl_for(1) && e.backends_.size() >= 2) {
            const int half = e.q4x_.q4_head_half_;
            if (half > 0 && half < st.n_vocab) {
                st.vhead_half = half;
                st.vhead_split_ok = true;
            }
        }
        q.wait();
        if (devi != 0) {
            q0.wait();
        }
        si::logf("[q4mtp] GPU draft on device %d: %d positions, kv=%s ring %.1f MiB, %zu weight allocations, %.1f MiB device\n",
                 devi, cap, kv_dtype_name(st.kv_type),
                 (double)(2.0 * kv_bytes + 2.0 * kv_sc_elems * sizeof(sycl::half)) / 1048576.0, st.owned.size(),
                 (double)q4_mtp_gpu_state_bytes(st) / 1048576.0);
        return true;
    } catch (const std::exception & ex) {
        e.q4x_.q4_mtp_mem_fail_ = true;
        si::logf("[q4mtp] GPU draft init failed on device %d: %s - falling back to plain decode\n", devi, ex.what());
        try {
            q4_mtp_gpu_free(e, st);
        } catch (const std::exception & ex2) {
            // The queue can already be in an error state after an OOM
            // (UR_RESULT_ERROR_DEVICE_LOST); keep the original failure so the
            // startup KV fallback or plain decode can still report it cleanly.
            si::logf("[q4mtp] GPU draft cleanup after failure also raised: %s\n", ex2.what());
            st = q4_mtp_gpu_state{};
        }
        return false;
    }
}

void q4_mtp_gpu_free(engine & e, q4_mtp_gpu_state & st) {
    if (st.owned.empty() && !st.kv_k && !st.info && st.alloc_dev.empty() && !st.hstage_host && !st.hnext_host
        && !st.info_dev && !st.emb_norm_dev && !st.gsegs && !st.graphs && !st.h_fields && !st.h_emb_norm
        && !st.h_prev_stage && !st.hgsegs && !st.eh_xq && !st.eh_asa && !st.eh_xs && !st.commit_cat_dev[0]
        && !st.commit_cat_dev[1] && !st.commit_cat_host[0] && !st.commit_cat_host[1] && !st.commit_info[0]
        && !st.commit_info[1] && !st.vxn0 && !st.vlogits && !st.vhout1 && !st.h_arg_buf0 && !st.h_vhout_stage
        && st.verify_rows == 0) {
        return;
    }
    sycl::queue & q = e.dev_queue(st.dev);
    sycl::queue & q0 = e.dev_queue(0);
    q.wait();
    if (st.dev != 0) {
        q0.wait();
    }
    auto fr = [](void * p, sycl::queue & qq) {
        if (p) {
            sycl::free(p, qq);
        }
    };
    if (st.graphs) {
        delete static_cast<q4_mtp_draft_graphs *>(st.graphs);
        st.graphs = nullptr;
    }
    fr(st.hstage_host, q0);
    fr(st.hnext_host, q0);
    fr(st.info_dev, q);
    fr(st.emb_norm_dev, q);
    fr(st.gsegs, q);
    fr(st.h_fields, q);
    fr(st.h_emb_norm, q);
    fr(st.h_prev_stage, q);
    fr(st.hgsegs, q);
    fr(st.kv_k, q);
    fr(st.kv_v, q);
    fr(st.kv_ksc, q);
    fr(st.kv_vsc, q);
    fr(st.tables, q);
    fr(st.idx_qact, q);
    fr(st.idx_kraw, q);
    fr(st.idx_poolf, q);
    fr(st.idx_scores, q);
    fr(st.idx_pool, q);
    fr(st.idx_ring, q);
    fr(st.idx_pools, q);
    fr(st.idx_sel, q);
    fr(st.idx_hist, q);
    fr(st.idx_pref, q);
    fr(st.idx_rem, q);
    fr(st.idx_cnt, q);
    fr(st.info, q);
    fr(st.cat, q);
    fr(st.res, q);
    fr(st.res2, q);
    fr(st.xn, q);
    fr(st.lo, q);
    fr(st.gate, q);
    fr(st.inj, q);
    fr(st.mixed, q);
    fr(st.qbuf, q);
    fr(st.kbuf, q);
    fr(st.vbuf, q);
    fr(st.attn_out, q);
    fr(st.partials, q);
    fr(st.block, q);
    fr(st.sh, q);
    fr(st.shout, q);
    fr(st.hout, q);
    fr(st.moe_logits, q);
    fr(st.moe_xq, q);
    fr(st.moe_asa, q);
    fr(st.moe_xs, q);
    fr(st.eh_xq, q);
    fr(st.eh_asa, q);
    fr(st.eh_xs, q);
    fr(st.cb_res, q);
    fr(st.cb_xn, q);
    fr(st.cb_lo, q);
    fr(st.cb_inj, q);
    fr(st.cb_mixed, q);
    fr(st.cb_q, q);
    fr(st.cb_k, q);
    fr(st.cb_v, q);
    fr(st.cb_gate, q);
    fr(st.k5_xq, q);
    fr(st.k5_asa, q);
    fr(st.k5_xs, q);
    fr(st.cb_eh_xq, q);
    fr(st.cb_eh_asa, q);
    fr(st.cb_eh_xs, q);
    fr(st.cb_dn_xq, q);
    fr(st.cb_dn_asa, q);
    fr(st.cb_dn_xs, q);
    fr(st.cb_qkv_xq, q);
    fr(st.cb_qkv_asa, q);
    fr(st.cb_qkv_xs, q);
    fr(st.cb_emb_xq, q);
    fr(st.cb_emb_asa, q);
    fr(st.cb_hp_xq, q);
    fr(st.cb_hp_asa, q);
    for (int ci = 0; ci < 2; ci++) {
        fr(st.commit_cat_dev[ci], q);
        fr(st.commit_cat_host[ci], q);
        fr(st.commit_info[ci], q);
    }
    fr(st.ids, q);
    fr(st.wts, q);
    fr(st.moe_h, q);
    fr(st.moe_acc, q);
    fr(st.csr_off, q);
    fr(st.csr_cur, q);
    fr(st.csr_active, q);
    fr(st.csr_pair, q);
    fr(st.csr_nact, q);
    fr(st.slot_map, q);
    fr(st.hout0, q0);
    fr(st.vxn0, q0);
    fr(st.vlo0, q0);
    fr(st.vgate0, q0);
    fr(st.vhout0, q0);
    fr(st.vlogits, q0);
    fr(st.varg_buf0, q0);
    fr(st.h_arg_buf0, q0);
    fr(st.h_vhout_stage, q0);
    if (e.multi_dev && e.backends_.size() >= 2) {
        sycl::queue & q1 = e.dev_queue(1);
        fr(st.vhout1, q1);
        fr(st.vlogits_hi, q1);
        fr(st.varg_buf1, q1);
        fr(st.h_arg_buf1, q1);
    } else {
        fr(st.vhout1, q0);
        fr(st.vlogits_hi, q0);
        fr(st.varg_buf1, q0);
        fr(st.h_arg_buf1, q0);
    }
    fr(st.logits, q0);
    fr(st.argmax, q0);
    for (size_t d = 0; d < e.q4x_.q4_verify_hist_.size(); d++) {
        sycl::queue & qd = e.dev_queue((int)d);
        fr(e.q4x_.q4_verify_hist_[d], qd);
        fr(e.q4x_.q4_verify_qsave_[d], qd);
        fr(e.q4x_.q4_verify_convsave_[d], qd);
    }
    e.q4x_.q4_verify_hist_.clear();
    e.q4x_.q4_verify_qsave_.clear();
    e.q4x_.q4_verify_convsave_.clear();
    fr(st.segs, q);
    fr(st.hsegs, q);
    if (st.dev != 0) {
        fr(st.segs0, q0);
        fr(st.hsegs0, q0);
    }
    for (void * p : st.owned) {
        sycl::free(p, q);
    }
    st.owned.clear();
    if (si::env::flag("PF_Q4_MTP_TIME")) {
        si::logf("[q4mtp] freeing GPU draft state on device %d: %.1f MiB\n", st.dev,
                 (double)q4_mtp_gpu_state_bytes(st) / 1048576.0);
    }
    for (size_t d = 0; d < st.alloc_dev.size() && d < e.dev_used_bytes_.size(); d++) {
        e.dev_used_bytes_[d] = e.dev_used_bytes_[d] > st.alloc_dev[d] ? e.dev_used_bytes_[d] - st.alloc_dev[d] : 0;
    }
    st = q4_mtp_gpu_state{};
}

// Frees the verify/snapshot buffers and undoes their device-memory accounting.
// (q4_mtp_gpu_free has its own full teardown; this is for resizing only.)
static void mtp_verify_free_buffers(engine & e, q4_mtp_gpu_state & st) {
    sycl::queue & q0 = e.dev_queue(0);
    auto fr = [](void * p, sycl::queue & qq) {
        if (p) {
            sycl::free(p, qq);
        }
    };
    for (size_t d = 0; d < e.q4x_.q4_verify_hist_.size(); d++) {
        sycl::queue & qd = e.dev_queue((int)d);
        fr(e.q4x_.q4_verify_hist_[d], qd);
        fr(e.q4x_.q4_verify_qsave_[d], qd);
        fr(e.q4x_.q4_verify_convsave_[d], qd);
        e.q4x_.q4_verify_hist_[d] = nullptr;
        e.q4x_.q4_verify_qsave_[d] = nullptr;
        e.q4x_.q4_verify_convsave_[d] = nullptr;
    }
    fr(st.vxn0, q0);
    fr(st.vlo0, q0);
    fr(st.vgate0, q0);
    fr(st.vhout0, q0);
    fr(st.vlogits, q0);
    fr(st.varg_buf0, q0);
    fr(st.h_arg_buf0, q0);
    fr(st.h_vhout_stage, q0);
    st.vxn0 = nullptr;
    st.vlo0 = nullptr;
    st.vgate0 = nullptr;
    st.vhout0 = nullptr;
    st.vlogits = nullptr;
    st.varg_buf0 = nullptr;
    st.h_arg_buf0 = nullptr;
    st.h_vhout_stage = nullptr;
    if (e.multi_dev && e.backends_.size() >= 2) {
        sycl::queue & q1 = e.dev_queue(1);
        fr(st.vhout1, q1);
        fr(st.vlogits_hi, q1);
        fr(st.varg_buf1, q1);
        fr(st.h_arg_buf1, q1);
    } else {
        fr(st.vhout1, q0);
        fr(st.vlogits_hi, q0);
        fr(st.varg_buf1, q0);
        fr(st.h_arg_buf1, q0);
    }
    st.vhout1 = nullptr;
    st.vlogits_hi = nullptr;
    st.varg_buf1 = nullptr;
    st.h_arg_buf1 = nullptr;
    for (size_t d = 0; d < st.verify_alloc.size(); d++) {
        const size_t b = st.verify_alloc[d];
        if (d < st.alloc_dev.size()) {
            st.alloc_dev[d] = st.alloc_dev[d] > b ? st.alloc_dev[d] - b : 0;
        }
        if (d < e.dev_used_bytes_.size()) {
            e.dev_used_bytes_[d] = e.dev_used_bytes_[d] > b ? e.dev_used_bytes_[d] - b : 0;
        }
    }
    st.verify_alloc.clear();
    st.verify_rows = 0;
}

// Ensure the verify/rollback buffers hold `rows` (the request's k+1).  They are
// the largest draft allocation (per-token GDN snapshots); growing on demand
// keeps k<8 from paying the compile-time 9-row ceiling.  Idempotent when the
// capacity already fits; allocating a larger request frees only these buffers,
// not the cached weights/KV.
static bool mtp_verify_ensure(engine & e, q4_mtp_gpu_state & st, int rows) {
    rows = std::max(1, std::min(rows, q4_mtp_gpu_state::kMaxVerifyRows));
    if (st.verify_rows >= rows) {
        return true;
    }
    mtp_verify_free_buffers(e, st);
    const hparams & hp = e.m.hp;
    const size_t gdn_per = (size_t)hp.dt_rank * (size_t)hp.d_state * (size_t)hp.d_state;
    const size_t conv_per = (size_t)(hp.conv_k - 1) * (size_t)hp.qkv_dim();
    const int nd = e.multi_dev ? (int)e.backends_.size() : 1;
    if ((int)e.q4x_.q4_verify_hist_.size() < nd) {
        e.q4x_.q4_verify_hist_.resize((size_t)nd, nullptr);
        e.q4x_.q4_verify_qsave_.resize((size_t)nd, nullptr);
        e.q4x_.q4_verify_convsave_.resize((size_t)nd, nullptr);
    }
    sycl::queue & q0 = e.dev_queue(0);
    const int mv = rows;
    const auto before = st.alloc_dev;
    auto cleanup_failed = [&]() {
        e.q4x_.q4_mtp_mem_fail_ = true;
        sycl::queue & qq0 = e.dev_queue(0);
        auto fr = [](void * p, sycl::queue & qq) {
            if (p) {
                sycl::free(p, qq);
            }
        };
        for (size_t d = 0; d < e.q4x_.q4_verify_hist_.size(); d++) {
            sycl::queue & qd = e.dev_queue((int)d);
            fr(e.q4x_.q4_verify_hist_[d], qd);
            fr(e.q4x_.q4_verify_qsave_[d], qd);
            fr(e.q4x_.q4_verify_convsave_[d], qd);
            e.q4x_.q4_verify_hist_[d] = nullptr;
            e.q4x_.q4_verify_qsave_[d] = nullptr;
            e.q4x_.q4_verify_convsave_[d] = nullptr;
        }
        fr(st.vxn0, qq0);
        fr(st.vlo0, qq0);
        fr(st.vgate0, qq0);
        fr(st.vhout0, qq0);
        fr(st.vlogits, qq0);
        fr(st.varg_buf0, qq0);
        fr(st.h_arg_buf0, qq0);
        fr(st.h_vhout_stage, qq0);
        st.vxn0 = nullptr;
        st.vlo0 = nullptr;
        st.vgate0 = nullptr;
        st.vhout0 = nullptr;
        st.vlogits = nullptr;
        st.varg_buf0 = nullptr;
        st.h_arg_buf0 = nullptr;
        st.h_vhout_stage = nullptr;
        if (e.multi_dev && e.backends_.size() >= 2) {
            sycl::queue & q1 = e.dev_queue(1);
            fr(st.vhout1, q1);
            fr(st.vlogits_hi, q1);
            fr(st.varg_buf1, q1);
            fr(st.h_arg_buf1, q1);
        } else {
            fr(st.vhout1, qq0);
            fr(st.vlogits_hi, qq0);
            fr(st.varg_buf1, qq0);
            fr(st.h_arg_buf1, qq0);
        }
        st.vhout1 = nullptr;
        st.vlogits_hi = nullptr;
        st.varg_buf1 = nullptr;
        st.h_arg_buf1 = nullptr;
        for (size_t d = 0; d < st.alloc_dev.size(); d++) {
            const size_t prev = d < before.size() ? before[d] : 0;
            const size_t delta = st.alloc_dev[d] > prev ? st.alloc_dev[d] - prev : 0;
            st.alloc_dev[d] -= delta;
            if (d < e.dev_used_bytes_.size()) {
                e.dev_used_bytes_[d] = e.dev_used_bytes_[d] > delta ? e.dev_used_bytes_[d] - delta : 0;
            }
        }
        st.verify_alloc.clear();
        st.verify_rows = 0;
    };
    try {
        for (int d = 0; d < nd; d++) {
            if ((e.multi_dev ? e.dev_kind_[(size_t)d] : (e.cpu_mode ? 1 : 0)) == 1) {
                continue;
            }
            const int ng = d < (int)e.n_gdn_dev_.size() ? e.n_gdn_dev_[(size_t)d] : 0;
            if (ng <= 0) {
                continue;
            }
            // n rows = k+1: qsave writes n tokens per layer at stride n; the
            // per-token GDN snapshots need only the n-1 non-final rows
            // (pc_row_slot[t]=t for t+1<n; rollback reads j<k<=n-1), so one
            // fewer row avoids ~33 MB/card on the 35B split.
            e.q4x_.q4_verify_hist_[(size_t)d] = (float *)mtp_alloc(
                    e, st, d, (size_t)std::max(1, mv - 1) * (size_t)ng * (gdn_per + conv_per) * sizeof(float));
            e.q4x_.q4_verify_qsave_[(size_t)d] = (float *)mtp_alloc(
                    e, st, d, (size_t)ng * (size_t)mv * (size_t)hp.qkv_dim() * sizeof(float));
            e.q4x_.q4_verify_convsave_[(size_t)d] = (float *)mtp_alloc(
                    e, st, d, (size_t)ng * 2 * (size_t)hp.qkv_dim() * sizeof(float));
        }
        st.vxn0 = mtp_f32(e, st, 0, (size_t)mv * (size_t)st.hc_dim);
        st.vlo0 = mtp_f32(e, st, 0, (size_t)mv * (size_t)st.low_rank);
        st.vgate0 = mtp_f32(e, st, 0, (size_t)mv * (size_t)st.hc_dim);
        st.vhout0 = mtp_f32(e, st, 0, (size_t)mv * (size_t)st.n_embd);
        st.vlogits = mtp_f32(e, st, 0, (size_t)mv * (size_t)st.n_vocab);
        st.varg_buf0 = mtp_i32(e, st, 0, 2 * (size_t)q4_mtp_gpu_state::kMaxVerifyRows);
        st.h_arg_buf0 = (int32_t *)sycl::malloc_host(2 * (size_t)q4_mtp_gpu_state::kMaxVerifyRows * sizeof(int32_t), q0);
        st.h_vhout_stage = (float *)sycl::malloc_host((size_t)mv * (size_t)st.n_embd * sizeof(float), q0);
        if (!st.h_arg_buf0 || !st.h_vhout_stage) {
            cleanup_failed();
            return false;
        }
        if (st.vhead_split_ok) {
            sycl::queue & q1 = e.dev_queue(1);
            st.vhout1 = mtp_f32(e, st, 1, (size_t)mv * (size_t)st.n_embd);
            st.vlogits_hi = mtp_f32(e, st, 1, (size_t)mv * (size_t)(st.n_vocab - st.vhead_half));
            st.varg_buf1 = mtp_i32(e, st, 1, 2 * (size_t)q4_mtp_gpu_state::kMaxVerifyRows);
            st.h_arg_buf1 =
                (int32_t *)sycl::malloc_host(2 * (size_t)q4_mtp_gpu_state::kMaxVerifyRows * sizeof(int32_t), q1);
            if (!st.h_arg_buf1) {
                cleanup_failed();
                return false;
            }
        }
        st.verify_rows = mv;
        st.verify_alloc.assign(st.alloc_dev.size(), 0);
        for (size_t d = 0; d < st.alloc_dev.size(); d++) {
            st.verify_alloc[d] = st.alloc_dev[d] - (d < before.size() ? before[d] : 0);
        }
        if (si::env::flag("PF_Q4_MTP_TIME") || si::env::flag("PF_MEM_REPORT")) {
            size_t vb = 0;
            for (size_t b : st.verify_alloc) {
                vb += b;
            }
            si::logf("[q4mtp] verify buffers: rows=%d, %.1f MiB draft device (%.1f MiB verify)\n", rows,
                     (double)q4_mtp_gpu_state_bytes(st) / 1048576.0, (double)vb / 1048576.0);
        }
        return true;
    } catch (const std::exception & ex) {
        si::logf("[q4mtp] verify buffer allocation failed (%d rows): %s\n", rows, ex.what());
        cleanup_failed();
        return false;
    }
}

static std::string mtp_cache_key(engine & e, int dev) {
    const qwen4exp_model_extras & MX = q4_model(e.m);
    const char * path = MX.draft_path.empty() ? si::env::str("PF_Q4_MTP_DRAFT_FILE") : MX.draft_path.c_str();
    char buf[256];
    std::snprintf(buf, sizeof(buf), "|dev=%d|embd=%d|hc=%d|lr=%d|layer=%p|i8=%d|dkv=%s", dev, e.m.hp.n_embd,
                  q4_hp(e.m.hp).hc_mult, q4_hp(e.m.hp).hc_low_rank, (const void *)MX.draft_layer.get(),
                  si::env::i32("PF_Q4_MTP_I8GEMV", 1), kv_dtype_name(mtp_draft_kv_type(e, dev)));
    return std::string(path ? path : "") + buf;
}

// Grow the draft's private quantized/f16 KV ring to hold at least `cap` positions.  The
// ring is the only part of the cached draft state that scales with the request
// length: keeping the weights resident and reallocating just K/V + the identity
// block table (and invalidating the recorded draft graphs, whose kernels carry
// the old pointers) lets a long request run MTP without paying the sidecar
// upload again, and lets short requests hold a small ring.  Returns false on
// allocation failure; the caller keeps its existing state and falls back to
// plain decode for this request.
static bool mtp_ring_ensure(engine & e, q4_mtp_gpu_state & st, int cap) {
    if (cap <= st.cap) {
        return true;
    }
    const int dev = st.dev;
    const int new_mb = (cap + kDraftBlkGpu - 1) / kDraftBlkGpu + 1;
    sycl::queue & q = e.dev_queue(dev);
    q.wait();
    if (st.graphs) {
        static_cast<q4_mtp_draft_graphs *>(st.graphs)->entries.clear();
    }
    const size_t kv_bytes = mtp_kv_pool_bytes((size_t)new_mb, st.n_head_kv, st.head_dim, st.kv_type);
    const size_t sc_elems =
            kv_dtype_has_scales(st.kv_type) ? mtp_kv_scale_elems((size_t)new_mb, st.n_head_kv, st.head_dim) : 0;
    const size_t sc_bytes = sc_elems * sizeof(sycl::half);
    const size_t tab_elems = (size_t)kMaxB * (size_t)new_mb;
    const size_t tab_bytes = tab_elems * sizeof(int32_t);
    const int old_npool = st.idx_ok ? std::max(2, st.cap / st.idx_kp + 2) : 0;
    const int new_npool = st.idx_ok ? std::max(2, cap / st.idx_kp + 2) : 0;
    const bool grow_idx = st.idx_ok && new_npool > old_npool;
    const size_t old_idx_bytes =
            st.idx_ok ? ((size_t)old_npool * (size_t)st.idx_id * sizeof(sycl::half)
                         + (size_t)old_npool * sizeof(float))
                      : 0;
    const size_t new_idx_bytes =
            st.idx_ok ? ((size_t)new_npool * (size_t)st.idx_id * sizeof(sycl::half)
                         + (size_t)new_npool * sizeof(float))
                      : 0;
    unsigned char * nk = nullptr, * nv = nullptr;
    sycl::half * nksc = nullptr, * nvsc = nullptr, * nidxp = nullptr;
    int32_t * nt = nullptr;
    float * nidxs = nullptr;
    try {
        nk = sycl::malloc_device<unsigned char>(kv_bytes, q);
        nv = sycl::malloc_device<unsigned char>(kv_bytes, q);
        if (sc_bytes) {
            nksc = sycl::malloc_device<sycl::half>(sc_elems, q);
            nvsc = sycl::malloc_device<sycl::half>(sc_elems, q);
        }
        nt = sycl::malloc_device<int32_t>(tab_elems, q);
        if (grow_idx) {
            nidxp = sycl::malloc_device<sycl::half>((size_t)new_npool * (size_t)st.idx_id, q);
            nidxs = sycl::malloc_device<float>((size_t)new_npool, q);
        }
    } catch (const std::exception &) {
    }
    if (!nk || !nv || (sc_bytes && (!nksc || !nvsc)) || !nt || (grow_idx && (!nidxp || !nidxs))) {
        if (nk) {
            sycl::free(nk, q);
        }
        if (nv) {
            sycl::free(nv, q);
        }
        if (nksc) {
            sycl::free(nksc, q);
        }
        if (nvsc) {
            sycl::free(nvsc, q);
        }
        if (nt) {
            sycl::free(nt, q);
        }
        if (nidxp) {
            sycl::free(nidxp, q);
        }
        if (nidxs) {
            sycl::free(nidxs, q);
        }
        e.q4x_.q4_mtp_mem_fail_ = true;
        si::logf("[q4mtp] draft %s ring grow to %d positions failed (%.1f MiB) - keeping %d positions\n",
                 kv_dtype_name(st.kv_type), cap,
                 (double)(2 * kv_bytes + 2 * sc_bytes + tab_bytes + new_idx_bytes) / 1048576.0, st.cap);
        return false;
    }
    q.memset(nk, 0, kv_bytes);
    q.memset(nv, 0, kv_bytes);
    if (sc_bytes) {
        q.memset(nksc, 0, sc_bytes);
        q.memset(nvsc, 0, sc_bytes);
    }
    if (grow_idx) {
        q.memset(nidxp, 0, (size_t)new_npool * (size_t)st.idx_id * sizeof(sycl::half));
    }
    std::vector<int32_t> tab((size_t)tab_elems, 0);
    for (int i = 0; i < new_mb; i++) {
        tab[(size_t)i] = i;
    }
    q.memcpy(nt, tab.data(), tab_bytes).wait();
    const size_t old_kv_bytes =
            st.kv_k ? mtp_kv_pool_bytes((size_t)st.max_blocks, st.n_head_kv, st.head_dim, st.kv_type) : 0;
    const size_t old_sc_bytes = (st.kv_k && sc_bytes)
                                        ? mtp_kv_scale_elems((size_t)st.max_blocks, st.n_head_kv, st.head_dim)
                                                  * sizeof(sycl::half)
                                        : 0;
    const size_t old_tab_bytes = st.tables ? (size_t)kMaxB * (size_t)st.max_blocks * sizeof(int32_t) : 0;
    if (st.kv_k) {
        sycl::free(st.kv_k, q);
    }
    if (st.kv_v) {
        sycl::free(st.kv_v, q);
    }
    if (st.kv_ksc) {
        sycl::free(st.kv_ksc, q);
    }
    if (st.kv_vsc) {
        sycl::free(st.kv_vsc, q);
    }
    if (st.tables) {
        sycl::free(st.tables, q);
    }
    if (grow_idx) {
        if (st.idx_pool) {
            sycl::free(st.idx_pool, q);
        }
        if (st.idx_scores) {
            sycl::free(st.idx_scores, q);
        }
    }
    const size_t old_total = 2 * old_kv_bytes + 2 * old_sc_bytes + old_tab_bytes + old_idx_bytes;
    const size_t new_total = 2 * kv_bytes + 2 * sc_bytes + tab_bytes + new_idx_bytes;
    if ((size_t)dev >= st.alloc_dev.size()) {
        st.alloc_dev.resize((size_t)dev + 1, 0);
    }
    if ((size_t)dev >= e.dev_used_bytes_.size()) {
        e.dev_used_bytes_.resize((size_t)dev + 1, 0);
    }
    st.alloc_dev[(size_t)dev] = st.alloc_dev[(size_t)dev] > old_total ? st.alloc_dev[(size_t)dev] - old_total : 0;
    e.dev_used_bytes_[(size_t)dev] =
            e.dev_used_bytes_[(size_t)dev] > old_total ? e.dev_used_bytes_[(size_t)dev] - old_total : 0;
    st.alloc_dev[(size_t)dev] += new_total;
    e.dev_used_bytes_[(size_t)dev] += new_total;
    st.kv_k = nk;
    st.kv_v = nv;
    st.kv_ksc = nksc;
    st.kv_vsc = nvsc;
    st.tables = nt;
    if (grow_idx) {
        st.idx_pool = nidxp;
        st.idx_scores = nidxs;
    }
    st.cap = cap;
    st.max_blocks = new_mb;
    if (si::env::flag("PF_Q4_MTP_TIME")) {
        si::logf("[q4mtp] draft %s ring grown to %d positions (%.1f MiB), %.1f MiB draft total\n",
                 kv_dtype_name(st.kv_type), cap,
                 (double)(2 * kv_bytes + 2 * sc_bytes + tab_bytes + (grow_idx ? new_idx_bytes : 0)) / 1048576.0,
                 (double)q4_mtp_gpu_state_bytes(st) / 1048576.0);
    }
    return true;
}

static void mtp_gpu_reset_mutable(engine & e, q4_mtp_gpu_state & st) {
    sycl::queue & q = e.dev_queue(st.dev);
    const size_t kv_bytes = mtp_kv_pool_bytes((size_t)st.max_blocks, st.n_head_kv, st.head_dim, st.kv_type);
    if (st.kv_k && st.kv_v) {
        q.memset(st.kv_k, 0, kv_bytes);
        q.memset(st.kv_v, 0, kv_bytes);
    }
    if (st.kv_ksc && st.kv_vsc) {
        const size_t sc_bytes =
                mtp_kv_scale_elems((size_t)st.max_blocks, st.n_head_kv, st.head_dim) * sizeof(sycl::half);
        q.memset(st.kv_ksc, 0, sc_bytes);
        q.memset(st.kv_vsc, 0, sc_bytes);
    }
    if (st.idx_ok && st.idx_pool && st.idx_ring) {
        const int npool = std::max(2, st.cap / st.idx_kp + 2);
        q.memset(st.idx_pool, 0, (size_t)npool * (size_t)st.idx_id * sizeof(sycl::half));
        q.memset(st.idx_ring, 0, (size_t)st.idx_kp * (size_t)st.idx_id * sizeof(sycl::half));
    }
    st.seg_used = 0;
    st.gseg_used = 0;
    st.commit_slot = 0;
    for (int ci = 0; ci < 2; ci++) {
        if (st.commit_ev_v[ci]) {
            st.commit_ev[ci].wait();
            st.commit_ev_v[ci] = false;
        }
    }
    st.vn = 0;
    st.sv_gdn.clear();
    st.sv_conv.clear();
    st.sv_ple_hist.clear();
    st.sv_ple_prev.clear();
    st.sv_ple_nhist = 0;
}

bool q4_mtp_gpu_cache_acquire(engine & e, q4_mtp_gpu_state *& out, int cap, int dev, int verify_rows) {
    e.q4x_.q4_mtp_mem_fail_ = false;
    auto & slot = e.q4x_.q4_mtp_gpu;
    const std::string key = mtp_cache_key(e, dev);
    if (slot && slot->cache_key == key) {
        mtp_gpu_reset_mutable(e, *slot);
        if (!mtp_ring_ensure(e, *slot, cap)) {
            return false;
        }
        if (verify_rows > 0 && !mtp_verify_ensure(e, *slot, verify_rows)) {
            return false;
        }
        if (si::env::flag("PF_Q4_MTP_TIME")) {
            si::logf("[q4mtp] reusing cached GPU draft on device %d: %d positions, %.1f MiB\n", slot->dev, cap,
                     (double)q4_mtp_gpu_state_bytes(*slot) / 1048576.0);
        }
        out = slot.get();
        return true;
    }
    if (slot) {
        q4_mtp_gpu_free(e, *slot);
        slot.reset();
    }
    auto ns = std::make_unique<q4_mtp_gpu_state>();
    if (!q4_mtp_gpu_init(e, *ns, cap, dev)) {
        return false;
    }
    if (verify_rows > 0 && !mtp_verify_ensure(e, *ns, verify_rows)) {
        q4_mtp_gpu_free(e, *ns);
        return false;
    }
    ns->cache_key = key;
    out = ns.get();
    slot = std::move(ns);
    return true;
}

bool q4_mtp_gpu_cache_prewarm(engine & e, int cap, int dev, int verify_rows) {
    // The prewarm pass is only a memory-footprint probe before the expert-bank
    // governor sizes its layers; it must not materialise the full maximum
    // context ring (2 GiB at 1M, ~1.9 GiB at 512k) when a request will only use
    // a smaller prefix or when many slots share the card.  Clamp it to the
    // configured MTP ceiling (PF_Q4_MTP_CAP) or a sensible 32k ring and let
    // mtp_ring_ensure grow on demand.
    const int env_pre = si::env::i32("PF_Q4_MTP_PREWARM_CAP", 0);
    const int env_cap = si::env::i32("PF_Q4_MTP_CAP", 0);
    const int limit = env_pre > 0 ? env_pre : (env_cap > 0 ? env_cap : 32768);
    const int pc = std::max(1, std::min(cap, limit));
    if (pc < cap && si::env::flag("PF_Q4_MTP_TIME")) {
        si::logf("[q4mtp] prewarm ring clamped to %d positions (ctx %d, limit %d)\n", pc, cap, limit);
    }
    q4_mtp_gpu_state * st = nullptr;
    return q4_mtp_gpu_cache_acquire(e, st, pc, dev, verify_rows);
}

void q4_mtp_gpu_cache_free(engine & e) {
    if (e.q4x_.q4_mtp_gpu) {
        q4_mtp_gpu_free(e, *e.q4x_.q4_mtp_gpu);
        e.q4x_.q4_mtp_gpu.reset();
    }
}

int q4_mtp_gpu_step(engine & e, q4_mtp_gpu_state & st, int32_t tok, const float * h_prev_host, int pos,
                    float * h_next_host) {
    return mtp_run_block(e, st, tok, h_prev_host, pos, /*with_head=*/true, h_next_host);
}

// Batched prefix commit: write the draft attention K/V for T consecutive prompt
// positions in one pass.  The per-token commit streams ~30 MB of dense weights
// per prompt position (eh_proj 8 MB + HC down/up 4 MB + q/k/v 18 MB); the M-row
// verify kernels read each weight row once for all T rows, so T=8 staging reads
// ~7 MB/token instead of 30 MB/token (q/k/v one launch, HC down/up one launch,
// eh_proj in 2-token groups because its 4-stream rows cap M at 9).  Host prep
// (embedding dequant + HC norm + cat) is still per token; only the weight
// streams are shared.  The draft KV is a draft-only input (the target verify
// is unchanged).
struct mtp_stage_prof_t {
    int level = 0, batches = 0;
    double wait = 0, host = 0, enq = 0, drain = 0, eh = 0, hc = 0, qkv = 0, rope = 0;
    double host_deq = 0, host_norm = 0, host_rms = 0, host_fill = 0;
};
static thread_local mtp_stage_prof_t g_mtp_stage_prof;

static void q4_mtp_gpu_commit_batch(engine & e, q4_mtp_gpu_state & st, const int32_t * prompt,
                                    const float * hres, int pos0, int T, int hc_dim) {
    const hparams & hp = e.m.hp;
    const int dev = st.dev;
    const int n_embd = st.n_embd, hc = st.hc, lr = st.low_rank;
    sycl::queue & q = e.dev_queue(dev);
    compute_backend & be = mtp_be(e, dev);
    const int qdim = st.n_head * 2 * st.head_dim;
    const int kdim = st.n_head_kv * st.head_dim;
    const int sl = st.commit_slot;
    const int pl = g_mtp_stage_prof.level;
    auto pnow = []() { return std::chrono::steady_clock::now(); };
    auto pms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    auto tp0 = pnow();
    if (st.commit_ev_v[sl]) {
        st.commit_ev[sl].wait();
        st.commit_ev_v[sl] = false;
    }
    auto tp1 = pnow();
    if (pl >= 1) {
        g_mtp_stage_prof.wait += pms(tp0, tp1);
    }
    float * cbuf = st.commit_cat_host[sl];
    const size_t one_cat = (size_t)hc * 2 * (size_t)n_embd;
    const bool eh_compact = st.cb_eh_shared && st.cb_emb_xq && st.cb_hp_xq && T >= 1 && T <= 16 && hc == 4
                            && (n_embd % 32) == 0;
    const size_t compact_stride = (size_t)(1 + hc) * (size_t)n_embd;
    st.h_emb.resize((size_t)n_embd);
    if (!eh_compact) {
        st.h_enorm.resize((size_t)n_embd);
    }
    const bool hp_prof = pl >= 1;
    for (int t = 0; t < T; t++) {
        const int32_t tok = prompt[pos0 + t];
        const wt & te = e.m.tok_embd;
        const uint8_t * row = (const uint8_t *)te.data + (size_t)tok * (size_t)e.m.tok_embd_row_bytes;
        const auto ph0 = hp_prof ? pnow() : tp0;
        dequantize_row(te.type, row, st.h_emb.data(), n_embd);
        const auto ph1 = hp_prof ? pnow() : tp0;
        float * emb_dst = eh_compact ? (cbuf + (size_t)t * (size_t)n_embd) : st.h_enorm.data();
        cpu_q4_hc_norm(st.h_emb.data(), st.enorm_host, emb_dst, nullptr, 1, n_embd, 1, hp.rms_eps);
        const auto ph2 = hp_prof ? pnow() : tp0;
        const float * h_prev = (pos0 + t > 0) ? (hres + (size_t)(pos0 + t - 1) * (size_t)hc_dim) : nullptr;
        double ss = 0.0;
        if (h_prev) {
            if (eh_compact) {
                // Four independent double accumulators: the serial chain was
                // latency-bound (~10 us/token over 8192 values); the order
                // change is in the last double ulp and the float rms matches.
                double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                int i = 0;
                for (; i + 4 <= hc_dim; i += 4) {
                    const double v0 = h_prev[i], v1 = h_prev[i + 1], v2 = h_prev[i + 2], v3 = h_prev[i + 3];
                    s0 += v0 * v0;
                    s1 += v1 * v1;
                    s2 += v2 * v2;
                    s3 += v3 * v3;
                }
                for (; i < hc_dim; i++) {
                    s0 += (double)h_prev[i] * h_prev[i];
                }
                ss = (s0 + s1) + (s2 + s3);
            } else {
                for (int i = 0; i < hc_dim; i++) {
                    ss += (double)h_prev[i] * h_prev[i];
                }
            }
        }
        const float rms = (float)(1.0 / std::sqrt(ss / (double)hc_dim + (double)hp.rms_eps));
        const auto ph3 = hp_prof ? pnow() : tp0;
        if (eh_compact) {
            // Compact activation: enorm rows for every token first (written
            // straight into the pinned staging buffer), then the hnorm*hprev
            // rows [T][hc]; the shared enorm half is stored once.
            float * hp_row = cbuf + (size_t)T * (size_t)n_embd + (size_t)t * (size_t)hc * (size_t)n_embd;
            if (h_prev) {
                cpu_q4_scale_mul(h_prev, rms, st.hnorm_host, hp_row, hc_dim);
            } else {
                std::memset(hp_row, 0, (size_t)hc_dim * sizeof(float));
            }
        } else {
            float * cb = cbuf + (size_t)t * one_cat;
            for (int s = 0; s < hc; s++) {
                float * c = cb + (size_t)s * 2 * (size_t)n_embd;
                std::memcpy(c, st.h_enorm.data(), (size_t)n_embd * sizeof(float));
                if (h_prev) {
                    for (int j = 0; j < n_embd; j++) {
                        const size_t i = (size_t)s * n_embd + (size_t)j;
                        c[n_embd + j] = h_prev[i] * rms * st.hnorm_host[i];
                    }
                } else {
                    std::memset(c + n_embd, 0, (size_t)n_embd * sizeof(float));
                }
            }
        }
        if (hp_prof) {
            const auto ph4 = pnow();
            g_mtp_stage_prof.host_deq += pms(ph0, ph1);
            g_mtp_stage_prof.host_norm += pms(ph1, ph2);
            g_mtp_stage_prof.host_rms += pms(ph2, ph3);
            g_mtp_stage_prof.host_fill += pms(ph3, ph4);
        }
    }
    auto tp2 = pnow();
    if (pl >= 1) {
        g_mtp_stage_prof.host += pms(tp1, tp2);
    }
    auto tgroup = [&](std::chrono::steady_clock::time_point & prev, double & acc) {
        if (pl >= 2) {
            q.wait();
            const auto tn = pnow();
            acc += pms(prev, tn);
            prev = tn;
        }
    };
    auto tp_ph = tp2;
    if (eh_compact) {
        q.memcpy(st.commit_cat_dev[sl], cbuf, (size_t)T * compact_stride * sizeof(float));
        step_info * inf = st.commit_info[sl];
        inf->n_rows = 1;
        inf->n_real = T;
        inf->tpb = kDraftBlkGpu;
        inf->pos[0] = pos0;
        inf->slot[0] = 0;
        inf->active[0] = 1;
        inf->mrope_on = 0;
        // Quantize with the verify GEMV's own scale/rounding (qv_quant_rows_sg)
        // and project with its SG16 accumulation/reduction order, so the draft
        // KV is bit-identical to the per-2-token verify-GEMV path.
        if (!q4_mtp_eh_quant_launch(q, st.commit_cat_dev[sl], n_embd, T, n_embd, st.cb_emb_xq, st.cb_emb_asa)
            || !q4_mtp_eh_quant_launch(q, st.commit_cat_dev[sl] + (size_t)T * (size_t)n_embd, n_embd, T * hc, n_embd,
                                       st.cb_hp_xq, st.cb_hp_asa)) {
            si::logf("[q4mtp] eh compact quant rejected at T=%d\n", T);
            q.wait();
            for (int t = 0; t < T; t++) {
                const float * h = (pos0 + t > 0) ? (hres + (size_t)(pos0 + t - 1) * (size_t)hc_dim) : nullptr;
                q4_mtp_gpu_commit(e, st, prompt[pos0 + t], h, pos0 + t);
            }
            return;
        }
        const bool eh_ok = q4_mtp_eh_batch_launch(q, st.i8_eh.w8, st.i8_eh.wsc, n_embd, n_embd, hc, T, st.cb_emb_xq,
                                                  st.cb_emb_asa, st.cb_hp_xq, st.cb_hp_asa, st.cb_res, n_embd);
        if (!eh_ok) {
            si::logf("[q4mtp] eh batch launch rejected at T=%d\n", T);
            q.wait();
            for (int t = 0; t < T; t++) {
                const float * h = (pos0 + t > 0) ? (hres + (size_t)(pos0 + t - 1) * (size_t)hc_dim) : nullptr;
                q4_mtp_gpu_commit(e, st, prompt[pos0 + t], h, pos0 + t);
            }
            return;
        }
        tgroup(tp_ph, g_mtp_stage_prof.eh);
    } else {
        q.memcpy(st.commit_cat_dev[sl], cbuf, (size_t)T * one_cat * sizeof(float));
        step_info * inf = st.commit_info[sl];
        inf->n_rows = 1;
        inf->n_real = T;
        inf->tpb = kDraftBlkGpu;
        inf->pos[0] = pos0;
        inf->slot[0] = 0;
        inf->active[0] = 1;
        inf->mrope_on = 0;
        if (st.k5_dense) {
            const int rows = T * hc;
            if (!mtp_k5_quant(st, q, st.commit_cat_dev[sl], 2 * n_embd, rows, 2 * n_embd)
                || !mtp_k5_apply(st, q, st.i8_eh, rows, 2 * n_embd, st.cb_res, n_embd)) {
                q.wait();
                for (int t = 0; t < T; t++) {
                    const float * h = (pos0 + t > 0) ? (hres + (size_t)(pos0 + t - 1) * (size_t)hc_dim) : nullptr;
                    q4_mtp_gpu_commit(e, st, prompt[pos0 + t], h, pos0 + t);
                }
                return;
            }
        } else {
            for (int t0 = 0; t0 < T; t0 += 2) {
                const int m_tok = std::min(2, T - t0);
                const int rows = m_tok * hc;
                const float * catp = st.commit_cat_dev[sl] + (size_t)t0 * one_cat;
                i8_grp_seg s = mtp_i8seg(st.i8_eh, st.cb_res + (size_t)t0 * (size_t)hc_dim);
                s.out_stride = n_embd;
                // The verify multi-row GEMV stages the M activation rows in SLM once
                // per work-group and reuses them across RB output rows; rows_multi
                // re-read the whole activation for every output row (L2-bound).
                if (!q4_verify_i8_gemv_launch(q, &s, 1, n_embd, catp, 2 * n_embd, rows, 2 * n_embd)) {
                    moe_actq_launch(q, catp, 2 * n_embd, rows, 2 * n_embd, st.cb_eh_xq, st.cb_eh_asa, st.cb_eh_xs);
                    i8_grp_gemv_rows_multi_launch(q, &s, 1, n_embd, st.cb_eh_xq, st.cb_eh_asa, st.cb_eh_xs, rows,
                                                  2 * n_embd);
                }
            }
        }
        tgroup(tp_ph, g_mtp_stage_prof.eh);
    }
    step_info * inf = st.commit_info[sl];
    q4_hc_norm_launch(q, st.cb_res, st.hca_norm, st.cb_xn, T, n_embd, hc, hp.rms_eps);
    if (st.k5_dense) {
        bool hc_ok = mtp_k5_quant(st, q, st.cb_xn, hc_dim, T, hc_dim)
                     && mtp_k5_apply(st, q, st.i8_hca_down, T, hc_dim, st.cb_lo, lr)
                     && mtp_k5_apply(st, q, st.i8_hca_inject, T, hc_dim, st.cb_inj, hc);
        if (hc_ok) {
            q4_silu_scale_launch(q, st.cb_lo, T * lr, 1.0f / (float)hc);
            hc_ok = mtp_k5_quant(st, q, st.cb_lo, lr, T, lr)
                    && mtp_k5_apply(st, q, st.i8_hca_up, T, lr, st.cb_gate, hc_dim);
            if (hc_ok) {
                q4_hc_mix_launch(q, st.cb_xn, st.cb_gate, st.cb_mixed, T, n_embd, hc);
            }
        }
        if (!hc_ok) {
            q.wait();
            for (int t = 0; t < T; t++) {
                const float * h = (pos0 + t > 0) ? (hres + (size_t)(pos0 + t - 1) * (size_t)hc_dim) : nullptr;
                q4_mtp_gpu_commit(e, st, prompt[pos0 + t], h, pos0 + t);
            }
            return;
        }
    } else {
        moe_actq_launch(q, st.cb_xn, hc_dim, T, hc_dim, st.cb_dn_xq, st.cb_dn_asa, st.cb_dn_xs);
        if (!q4_hc_down_quant_rows_launch(q, st.cb_dn_xq, st.cb_dn_asa, st.i8_hca_down.w8, st.cb_dn_wsc_t, st.cb_lo,
                                          T, hc_dim, lr, 1.0f / (float)hc)
            || !q4_hc_up_mix_verify_launch(q, st.cb_lo, st.i8_hca_up.w8, st.i8_hca_up.wsc, hc_dim, st.cb_inj_f32,
                                           hc_dim, hc, st.cb_xn, st.cb_inj, st.cb_mixed, nullptr, T, n_embd, hc)) {
            // Geometry rejected by the M-row HC kernels on this card: fall back
            // to the per-token commit for these positions (it overwrites the
            // same KV).  Drain the queue first: the fallback rewrites the pinned
            // cat slot that the batch's async memcpy may still be reading.
            q.wait();
            for (int t = 0; t < T; t++) {
                const float * h = (pos0 + t > 0) ? (hres + (size_t)(pos0 + t - 1) * (size_t)hc_dim) : nullptr;
                q4_mtp_gpu_commit(e, st, prompt[pos0 + t], h, pos0 + t);
            }
            return;
        }
    }
    tgroup(tp_ph, g_mtp_stage_prof.hc);
    if (st.k5_dense) {
        if (!mtp_k5_quant(st, q, st.cb_mixed, n_embd, T, n_embd)
            || !mtp_k5_apply(st, q, st.i8_wq, T, n_embd, st.cb_q, qdim)
            || !mtp_k5_apply(st, q, st.i8_wk, T, n_embd, st.cb_k, kdim)
            || !mtp_k5_apply(st, q, st.i8_wv, T, n_embd, st.cb_v, kdim)) {
            q.wait();
            for (int t = 0; t < T; t++) {
                const float * h = (pos0 + t > 0) ? (hres + (size_t)(pos0 + t - 1) * (size_t)hc_dim) : nullptr;
                q4_mtp_gpu_commit(e, st, prompt[pos0 + t], h, pos0 + t);
            }
            return;
        }
    } else {
        i8_grp_seg sv[3] = {mtp_i8seg(st.i8_wq, st.cb_q), mtp_i8seg(st.i8_wk, st.cb_k),
                            mtp_i8seg(st.i8_wv, st.cb_v)};
        if (!q4_verify_i8_gemv_launch(q, sv, 3, qdim + 2 * kdim, st.cb_mixed, n_embd, T, n_embd)) {
            if (T > 9) {
                q.wait();
                for (int t = 0; t < T; t++) {
                    const float * h = (pos0 + t > 0) ? (hres + (size_t)(pos0 + t - 1) * (size_t)hc_dim) : nullptr;
                    q4_mtp_gpu_commit(e, st, prompt[pos0 + t], h, pos0 + t);
                }
                return;
            }
            moe_actq_launch(q, st.cb_mixed, n_embd, T, n_embd, st.cb_qkv_xq, st.cb_qkv_asa, st.cb_qkv_xs);
            i8_grp_gemv_rows_multi_launch(q, sv, 3, qdim + 2 * kdim, st.cb_qkv_xq, st.cb_qkv_asa, st.cb_qkv_xs, T,
                                          n_embd);
        }
    }
    tgroup(tp_ph, g_mtp_stage_prof.qkv);
    kv_scope ks(st.kv_type, st.kv_type);
    be.qk_norm_rope(st.cb_q, st.cb_k, st.cb_v, st.q_norm, st.k_norm, st.kv_k, st.kv_v, st.tables, inf, st.n_head,
                    st.n_head_kv, st.head_dim, st.n_rot, st.rope_base, e.rope_freqs_for(dev), 1.0f, hp.rms_eps,
                    st.max_blocks, 1, T, st.kv_ksc, st.kv_vsc);
    mtp_idx_commit_rows(st, q, st.cb_mixed, pos0, T);
    tgroup(tp_ph, g_mtp_stage_prof.rope);
    st.commit_ev[sl] = q.ext_oneapi_submit_barrier();
    st.commit_ev_v[sl] = true;
    st.commit_slot = sl ^ 1;
    if (pl >= 1) {
        if (pl == 1) {
            g_mtp_stage_prof.enq += pms(tp2, pnow());
        }
        g_mtp_stage_prof.batches++;
    }
}

void q4_mtp_gpu_commit(engine & e, q4_mtp_gpu_state & st, int32_t tok, const float * h_prev_host, int pos) {
    // A prefix commit only has to write the draft block's attention K/V at
    // `pos` for the later draft steps to attend to.  K/V depend only on the
    // NextN input (emb(tok), h_prev), the HC attention mixer and q/k/v; the
    // attention output, FFN/MoE and the draft head are dead for a commit.  Run
    // exactly the producer prefix (bit-identical K/V) instead of the whole
    // block: prompt staging drops the routed/shared MoE and FFN per token.
    const hparams & hp = e.m.hp;
    const int dev = st.dev;
    const int n_embd = st.n_embd, hc = st.hc, hc_dim = st.hc_dim, lr = st.low_rank;
    sycl::queue & q = e.dev_queue(dev);
    compute_backend & be = mtp_be(e, dev);

    st.h_emb.resize((size_t)n_embd);
    {
        const wt & te = e.m.tok_embd;
        const uint8_t * row = (const uint8_t *)te.data + (size_t)tok * (size_t)e.m.tok_embd_row_bytes;
        dequantize_row(te.type, row, st.h_emb.data(), n_embd);
    }
    st.h_enorm.resize((size_t)n_embd);
    cpu_q4_hc_norm(st.h_emb.data(), st.enorm_host, st.h_enorm.data(), nullptr, 1, n_embd, 1, hp.rms_eps);
    double ss = 0.0;
    if (h_prev_host) {
        for (int i = 0; i < hc_dim; i++) {
            ss += (double)h_prev_host[i] * h_prev_host[i];
        }
    }
    const float rms = (float)(1.0 / std::sqrt(ss / (double)hc_dim + (double)hp.rms_eps));
    const int qdim = st.n_head * 2 * st.head_dim;
    const int kdim = st.n_head_kv * st.head_dim;
    // Pipelined staging: ping-pong pinned cat/info slots so the host never
    // drains the queue per prompt token; the commit kernels of token t+1 read
    // their own slot and are ordered after token t on the in-order queue.
    static const bool commit_pipe = si::env::i32("PF_Q4_MTP_COMMIT_PIPE", 1) != 0;
    if (st.i8_dense && commit_pipe && st.commit_cat_dev[0] && st.commit_cat_host[0] && st.commit_info[0]) {
        const int sl = st.commit_slot;
        if (st.commit_ev_v[sl]) {
            st.commit_ev[sl].wait();
            st.commit_ev_v[sl] = false;
        }
        float * cbuf = st.commit_cat_host[sl];
        for (int s = 0; s < hc; s++) {
            float * c = cbuf + (size_t)s * 2 * (size_t)n_embd;
            std::memcpy(c, st.h_enorm.data(), (size_t)n_embd * sizeof(float));
            if (h_prev_host) {
                for (int j = 0; j < n_embd; j++) {
                    const size_t i = (size_t)s * n_embd + (size_t)j;
                    c[n_embd + j] = h_prev_host[i] * rms * st.hnorm_host[i];
                }
            } else {
                std::memset(c + n_embd, 0, (size_t)n_embd * sizeof(float));
            }
        }
        const size_t cat_bytes = (size_t)hc * 2 * (size_t)n_embd * sizeof(float);
        q.memcpy(st.commit_cat_dev[sl], cbuf, cat_bytes);
        step_info * inf = st.commit_info[sl];
        inf->pos[0] = pos;
        mtp_i8_eh(st, q, st.commit_cat_dev[sl]);
        mtp_i8_hc_upmix(st, q, st.hca_norm, st.i8_hca_down, st.i8_hca_up, st.mixed, hp.rms_eps);
        if (st.k5_dense) {
            if (mtp_k5_quant(st, q, st.mixed, n_embd, 1, n_embd)) {
                mtp_k5_apply(st, q, st.i8_wq, 1, n_embd, st.qbuf, qdim);
                mtp_k5_apply(st, q, st.i8_wk, 1, n_embd, st.kbuf, kdim);
                mtp_k5_apply(st, q, st.i8_wv, 1, n_embd, st.vbuf, kdim);
            }
        } else {
            i8_grp_seg sv[3] = {mtp_i8seg(st.i8_wq, st.qbuf), mtp_i8seg(st.i8_wk, st.kbuf),
                                mtp_i8seg(st.i8_wv, st.vbuf)};
            i8_grp_quant_gemv_fast_launch(q, sv, 3, qdim + 2 * kdim, st.mixed, nullptr, n_embd, 0.f);
        }
        kv_scope ks(st.kv_type, st.kv_type);
        be.qk_norm_rope(st.qbuf, st.kbuf, st.vbuf, st.q_norm, st.k_norm, st.kv_k, st.kv_v, st.tables, inf,
                        st.n_head, st.n_head_kv, st.head_dim, st.n_rot, st.rope_base, e.rope_freqs_for(dev), 1.0f,
                        hp.rms_eps, st.max_blocks, 1, 1, st.kv_ksc, st.kv_vsc);
        mtp_idx_commit_rows(st, q, st.mixed, pos, 1);
        st.commit_ev[sl] = q.ext_oneapi_submit_barrier();
        st.commit_ev_v[sl] = true;
        st.commit_slot = sl ^ 1;
        return;
    }
    st.h_cat.assign((size_t)hc * (size_t)2 * (size_t)n_embd, 0.0f);
    for (int s = 0; s < hc; s++) {
        float * c = st.h_cat.data() + (size_t)s * 2 * (size_t)n_embd;
        std::memcpy(c, st.h_enorm.data(), (size_t)n_embd * sizeof(float));
        if (h_prev_host) {
            for (int j = 0; j < n_embd; j++) {
                const size_t i = (size_t)s * n_embd + (size_t)j;
                c[n_embd + j] = h_prev_host[i] * rms * st.hnorm_host[i];
            }
        }
    }
    q.memcpy(st.cat, st.h_cat.data(), st.h_cat.size() * sizeof(float));
    const gpu_hc hca{st.hca_norm, st.hca_down, st.gt, hc_dim, lr, st.hca_up, st.gt, lr, hc_dim,
                     st.hca_inject, st.gt, hc_dim, hc};
    gpu_hc hca2 = hca;
    hca2.ut = st.hca_inject_wt.type;
    hca2.it = st.hca_inject_wt.type;
    const int odim = st.n_head * st.head_dim;
    (void)odim;
    if (st.i8_dense) {
        mtp_i8_eh(st, q, st.cat);
        // The inject output is dead for a commit; only the attention mixer's
        // `mixed` feeds q/k/v.
        mtp_i8_hc_upmix(st, q, st.hca_norm, st.i8_hca_down, st.i8_hca_up, st.mixed, hp.rms_eps);
        if (st.k5_dense) {
            if (mtp_k5_quant(st, q, st.mixed, n_embd, 1, n_embd)) {
                mtp_k5_apply(st, q, st.i8_wq, 1, n_embd, st.qbuf, qdim);
                mtp_k5_apply(st, q, st.i8_wk, 1, n_embd, st.kbuf, kdim);
                mtp_k5_apply(st, q, st.i8_wv, 1, n_embd, st.vbuf, kdim);
            }
        } else {
            i8_grp_seg sv[3] = {mtp_i8seg(st.i8_wq, st.qbuf), mtp_i8seg(st.i8_wk, st.kbuf),
                                mtp_i8seg(st.i8_wv, st.vbuf)};
            i8_grp_quant_gemv_fast_launch(q, sv, 3, qdim + 2 * kdim, st.mixed, nullptr, n_embd, 0.f);
        }
    } else {
        static const bool eh_fuse = si::env::i32("PF_Q4_MTP_EH_FUSE", 1) != 0;
        if (eh_fuse && hc <= 4) {
            gemv_seg segs[4];
            for (int s = 0; s < hc; s++) {
                gemv_seg & g = segs[s];
                g = gemv_seg{};
                g.dev = dev;
                g.w = st.eh_proj;
                g.type = st.eh_proj_wt.type;
                g.K = st.eh_proj_wt.K;
                g.n_rows = st.eh_proj_wt.N;
                g.x = st.cat + (size_t)s * 2 * (size_t)n_embd;
                g.x_stride = 2 * n_embd;
                g.out = st.res + (size_t)s * n_embd;
                g.out_stride = n_embd;
                g.alpha = 1.0f;
            }
            mtp_gemv_segs(e, st, dev, st.segs, st.hsegs, segs, hc, hc * st.eh_proj_wt.N);
        } else {
            for (int s = 0; s < hc; s++) {
                mtp_gemv(e, st, dev, st.segs, st.hsegs, st.eh_proj, st.eh_proj_wt.type, st.eh_proj_wt.K,
                         st.eh_proj_wt.N, st.cat + (size_t)s * 2 * (size_t)n_embd, 2 * n_embd,
                         st.res + (size_t)s * n_embd, n_embd);
            }
        }
        q4_hc_norm_launch(q, st.res, hca2.norm, st.xn, 1, n_embd, hc, hp.rms_eps);
        mtp_gemv(e, st, dev, st.segs, st.hsegs, hca2.down, hca2.dt, hca2.dK, hca2.dN, st.xn, hc_dim, st.lo, lr);
        q4_silu_scale_launch(q, st.lo, lr, 1.0f / (float)hc);
        mtp_gemv(e, st, dev, st.segs, st.hsegs, hca2.up, hca2.ut, lr, hc_dim, st.lo, lr, st.gate, hc_dim);
        if (hca2.inj) {
            mtp_gemv(e, st, dev, st.segs, st.hsegs, hca2.inj, hca2.it, hca2.iK, hca2.iN, st.xn, hc_dim, st.inj, hc);
        }
        q4_hc_mix_launch(q, st.xn, st.gate, st.mixed, 1, n_embd, hc);
        mtp_gemv(e, st, dev, st.segs, st.hsegs, st.wq, st.gt, n_embd, qdim, st.mixed, n_embd, st.qbuf, qdim);
        mtp_gemv(e, st, dev, st.segs, st.hsegs, st.wk, st.gt, n_embd, kdim, st.mixed, n_embd, st.kbuf, kdim);
        mtp_gemv(e, st, dev, st.segs, st.hsegs, st.wv, st.gt, n_embd, kdim, st.mixed, n_embd, st.vbuf, kdim);
    }
    e.reset_step_info(st.info);
    st.info->n_rows = 1;
    st.info->n_real = 1;
    st.info->tpb = kDraftBlkGpu;
    st.info->pos[0] = pos;
    st.info->slot[0] = 0;
    st.info->active[0] = 1;
    st.info->pc_active = 0;
    st.info->mrope_on = 0;
    kv_scope ks(st.kv_type, st.kv_type);
    be.qk_norm_rope(st.qbuf, st.kbuf, st.vbuf, st.q_norm, st.k_norm, st.kv_k, st.kv_v, st.tables, st.info,
                    st.n_head, st.n_head_kv, st.head_dim, st.n_rot, st.rope_base, e.rope_freqs_for(dev), 1.0f,
                    hp.rms_eps, st.max_blocks, 1, 1, st.kv_ksc, st.kv_vsc);
    mtp_idx_commit_rows(st, q, st.mixed, pos, 1);
    // A commit shares the host step_info and gemv descriptor ring with the next
    // commit; drain so a later host write cannot tear an in-flight pos/descriptor.
    q.wait();
}

double q4_mtp_gpu_step_timed(engine & e, q4_mtp_gpu_state & st, int32_t tok, const float * h_prev_host, int pos,
                             float * h_next_host, int * tok_out) {
    const auto t0 = std::chrono::steady_clock::now();
    const int am = mtp_run_block(e, st, tok, h_prev_host, pos, /*with_head=*/true, h_next_host);
    const auto t1 = std::chrono::steady_clock::now();
    if (tok_out) {
        *tok_out = am;
    }
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}


// ---------------------------------------------------------------------------
// Phase 2: verify + rollback + the CLI speculative loop.
void q4_mtp_verify(engine & e, q4_mtp_gpu_state & st, const std::vector<int> & toks, int pos) {
    const hparams & hp = e.m.hp;
    const int n = (int)toks.size();
    st.vn = n;
    if (!mtp_verify_ensure(e, st, n)) {
        throw std::runtime_error("q4 mtp verify buffer allocation failed");
    }
    const int vtm = si::env::i32("PF_Q4_MTP_VTIME", 0);
    const bool vt = vtm != 0;
    const auto tv0 = std::chrono::steady_clock::now();
    const size_t conv_dim = (size_t)hp.qkv_dim();
    const size_t conv_per = (size_t)(hp.conv_k - 1) * conv_dim;

    // Pre-verify conv window (rows 1,2 of the 3-row window) of every conv layer.
    const int nd = e.multi_dev ? (int)e.backends_.size() : 1;
    for (int d = 0; d < nd; d++) {
        if ((size_t)d >= e.q4x_.q4_verify_convsave_.size() || !e.q4x_.q4_verify_convsave_[(size_t)d]) {
            continue;
        }
        sycl::queue & qd = e.dev_queue(d);
        float * cst = e.multi_dev ? e.as_[(size_t)d].conv_state : e.d_conv_state;
        if (!cst) {
            continue;
        }
        for (int il = 0; il < hp.n_layer; il++) {
            if (!hp.is_recr(il) || (e.multi_dev && e.layer_dev_[(size_t)il] != d)) {
                continue;
            }
            const int gl = e.multi_dev ? e.layer_gdn_local_[(size_t)il] : e.m.gdn_layer_index[(size_t)il];
            // Rows 1 and 2 of the 3-row window are contiguous in conv_state and
            // land in csave[gl][0..1] contiguously: one copy instead of two.
            float * src = cst + (size_t)gl * (size_t)e.state_slots_ * conv_per + conv_dim;
            qd.memcpy(e.q4x_.q4_verify_convsave_[(size_t)d] + (size_t)gl * 2 * conv_dim, src,
                      2 * conv_dim * sizeof(float));
        }
    }
    // PLE history snapshot (host state).
    if (e.q4x_.q4_ple_hist_) {
        const qwen4exp_hparams & qh = q4_hp(hp);
        const int hr = (qh.ple_conv - 1) * qh.ple_ngram;
        const int hcd = qh.hc_mult * hp.n_embd;
        e.q4x_.q4_verify_ple_hist_.assign(e.q4x_.q4_ple_hist_, e.q4x_.q4_ple_hist_ + (size_t)hr * hcd);
        e.q4x_.q4_verify_ple_nhist_ = e.q4x_.q4_ple_nhist_[0];
        e.q4x_.q4_verify_ple_prev_.assign(e.q4x_.q4_ple_prev_, e.q4x_.q4_ple_prev_ + 8);
    }

    // Direct mode-2 forward over the k+1 consecutive positions (the task's
    // "q4_forward(mode=2, n_tok, last)"): a single row of n real tokens at
    // `pos`.  The GPU kernels honour n_real_row, so a partial row is exact
    // (the CPU backend is why the prompt path uses mode 1 for its tail).
    {
        step_info * inf = e.d_info;
        inf->n_rows = 1;
        inf->tpb = kMaxT;
        inf->n_real = n;
        inf->mrope_on = 0;
        inf->img_embd = nullptr;
        inf->n_real_row[0] = n;
        inf->pos[0] = pos;
        inf->slot[0] = 0;
        inf->active[0] = 1;
        for (int t = 0; t < n; t++) {
            inf->tokens[t] = toks[(size_t)t];
        }
        for (int t = n; t < kMaxT; t++) {
            inf->tokens[t] = 0;
        }
        for (int r = 1; r < kMaxB; r++) {
            inf->n_real_row[r] = 0;
            inf->active[r] = 0;
            inf->pos[r] = 0;
            inf->slot[r] = 0;
        }
    }
    const auto tv1 = std::chrono::steady_clock::now();
    e.q4x_.q4_verify_n_ = n;
    e.q4x_.q4_verify_on_ = true;
    // with_head=false: the per-row head below runs the HC head + LM head for
    // all n rows itself; the forward's final last-row head was dead work.
    e.q4_forward(2, n, false);
    e.sync_all();
    const auto tv2 = std::chrono::steady_clock::now();
    if (si::env::flag("PF_Q4_MTP_STATECMP") && n >= 3) {
        const hparams & hp2 = e.m.hp;
        const size_t cdim = (size_t)hp2.qkv_dim();
        const size_t cper = (size_t)(hp2.conv_k - 1) * cdim;
        const int nd2 = e.multi_dev ? (int)e.backends_.size() : 1;
        for (int d = 0; d < nd2; d++) {
            if ((size_t)d >= e.q4x_.q4_verify_qsave_.size() || !e.q4x_.q4_verify_qsave_[(size_t)d]) {
                continue;
            }
            const float * cst = e.multi_dev ? e.as_[(size_t)d].conv_state : e.d_conv_state;
            const float * qs = e.q4x_.q4_verify_qsave_[(size_t)d];
            for (int il = 0; il < hp2.n_layer; il++) {
                if (!hp2.is_recr(il) || (e.multi_dev && e.layer_dev_[(size_t)il] != d)) {
                    continue;
                }
                const int gl = e.multi_dev ? e.layer_gdn_local_[(size_t)il] : e.m.gdn_layer_index[(size_t)il];
                std::vector<float> live(cper), tap((size_t)n * cdim);
                e.dev_queue(d).memcpy(live.data(), cst + (size_t)gl * (size_t)e.state_slots_ * cper, cper * sizeof(float)).wait();
                e.dev_queue(d).memcpy(tap.data(), qs + (size_t)gl * (size_t)n * cdim, (size_t)n * cdim * sizeof(float)).wait();
                double d0 = 0, d1 = 0, d2 = 0;
                for (size_t z = 0; z < cdim; z++) {
                    d0 = std::max(d0, (double)std::fabs(live[z] - tap[(size_t)(n - 3) * cdim + z]));
                    d1 = std::max(d1, (double)std::fabs(live[cdim + z] - tap[(size_t)(n - 2) * cdim + z]));
                    d2 = std::max(d2, (double)std::fabs(live[2 * cdim + z] - tap[(size_t)(n - 1) * cdim + z]));
                }
                si::logf("[q4mtp] verifconv dev%d gl%d: live-vs-tap v0=%.4g v1=%.4g v2=%.4g\n", d, gl, d0, d1, d2);
                break;
            }
            break;
        }
    }
    e.q4x_.q4_verify_on_ = false;

    // Head on the primary device: the trunk HC head + shared LM head.
    const qwen4exp_model_extras & MX = q4_model(e.m);
    const int n_embd = st.n_embd, hc = st.hc, hc_dim = st.hc_dim, lr = st.low_rank;
    sycl::queue & q0 = e.dev_queue(0);
    const float * hcn = e.wf32(0, MX.hc_head.norm);
    const void * hcd = e.wptr(0, MX.hc_head.down.data);
    const void * hcu = e.wptr(0, MX.hc_head.up.data);
    const float * res0 = e.q4x_.q4b_[0].res;
    const bool head_batch = si::env::i32("PF_Q4_MTP_HEAD_BATCH", 1) != 0;
    const bool argmax_batch = si::env::i32("PF_Q4_MTP_ARGMAX_BATCH", 1) != 0;
    const int kMaxRows = q4_mtp_gpu_state::kMaxVerifyRows;
    const bool can_split = head_batch && argmax_batch && st.vhead_split_ok && n <= kMaxRows
                           && si::env::i32("PF_Q4_MTP_HEAD_SPLIT", 1) != 0;
    st.vhead_split = false;
    st.vargmax_valid = false;
    dnnl_gemm * D0 = e.dnnl_for(0);
    if (head_batch && st.head_i8_ok && D0 && n <= kMaxRows) {
        // Batched HC head: norm/silu/mix are per-row independent, the down GEMV
        // keeps the per-row raw path (bit-identical), the up GEMV's n_tok grid
        // has unchanged per-(token,row) arithmetic, so every row's hout is
        // bit-identical to the per-row loop.
        q4_hc_norm_launch(q0, res0, hcn, st.vxn0, n, n_embd, hc, hp.rms_eps);
        for (int t = 0; t < n; t++) {
            mtp_gemv(e, st, 0, st.segs0, st.hsegs0, hcd, MX.hc_head.down.type, MX.hc_head.down.K,
                     MX.hc_head.down.N, st.vxn0 + (size_t)t * hc_dim, hc_dim, st.vlo0 + (size_t)t * lr, lr);
        }
        q4_silu_scale_launch(q0, st.vlo0, n * lr, 1.0f / (float)hc);
        if (MX.hc_head.up.type == 8) {
            q4_up_gemv_launch(q0, hcu, MX.hc_head.up.type, st.vlo0, lr, st.vgate0, hc_dim, n, lr, hc_dim);
        } else {
            for (int t = 0; t < n; t++) {
                q4_up_gemv_launch(q0, hcu, MX.hc_head.up.type, st.vlo0 + (size_t)t * lr, lr,
                                  st.vgate0 + (size_t)t * hc_dim, hc_dim, 1, lr, hc_dim);
            }
        }
        q4_hc_mix_launch(q0, st.vxn0, st.vgate0, st.vhout0, n, n_embd, hc);
        const auto thc0 = std::chrono::steady_clock::now();
        if (vtm >= 2) {
            q0.wait();
        }
        const auto thc1 = std::chrono::steady_clock::now();

        // Batched LM head: the grouped-int8 rows_multi kernel reads the 508 MB
        // head once for all n rows and is bit-identical per row to the M=1
        // grouped GEMV.  The split form runs device 0's lower half and device
        // 1's upper half store in parallel and merges per-row partial argmaxes
        // on the host (lowest-index tie rule: hi only wins if strictly larger).
        bool split_done = false;
        auto tgemm0 = thc1;
        auto tgemm1 = thc1;
        if (can_split) {
            const int half = st.vhead_half;
            const int n_hi = st.n_vocab - half;
            const size_t hbytes = (size_t)n * (size_t)n_embd * sizeof(float);
            dnnl_gemm * D1 = e.dnnl_for(1);
            if (D1) {
                // Queue device 0's half immediately (stage copy -> quantize ->
                // lower-half rows_multi -> argmax -> host copy), then wait the
                // staged hout copy to feed device 1's upper half.  The lower
                // half runs while the rows cross to device 1.
                auto ev_copy = q0.memcpy(st.h_vhout_stage, st.vhout0, hbytes);
                act_view v0 = D0->quantize(st.vhout0, nullptr, n_embd, 0, n, n_embd, false);
                const int8_t * xq0 = D0->act_grp_data(v0);
                const uint16_t * asa0 = D0->act_grp_scales(v0);
                const float * xs0 = D0->act_group_sums(v0);
                sycl::event ev0;
                const bool lo_ok = xq0 && asa0 && xs0;
                if (lo_ok) {
                    i8_grp_seg slo{e.q4x_.q4_head_lo_w8_, e.q4x_.q4_head_lo_wsc_, half, st.vlogits, half, 1.0f,
                                   nullptr, st.n_vocab};
                    i8_grp_gemv_rows_multi_launch(q0, &slo, 1, half, xq0, asa0, xs0, n, n_embd);
                    mtp_argmax_launch(q0, st.vlogits, half, st.varg_buf0, (float *)(st.varg_buf0 + kMaxRows), n);
                    ev0 = q0.memcpy(st.h_arg_buf0, st.varg_buf0, 2 * (size_t)kMaxRows * sizeof(int32_t));
                }
                ev_copy.wait();
                sycl::queue & q1 = e.dev_queue(1);
                q1.memcpy(st.vhout1, st.h_vhout_stage, hbytes);
                act_view v1 = D1->quantize(st.vhout1, nullptr, n_embd, 0, n, n_embd, false);
                const int8_t * xq1 = D1->act_grp_data(v1);
                const uint16_t * asa1 = D1->act_grp_scales(v1);
                const float * xs1 = D1->act_group_sums(v1);
                sycl::event ev1;
                const bool hi_ok = xq1 && asa1 && xs1;
                if (hi_ok) {
                    i8_grp_seg shi{e.q4x_.q4_head_hi_w8_, e.q4x_.q4_head_hi_wsc_, n_hi, st.vlogits_hi, n_hi, 1.0f,
                                   nullptr, 0};
                    i8_grp_gemv_rows_multi_launch(q1, &shi, 1, n_hi, xq1, asa1, xs1, n, n_embd);
                    mtp_argmax_launch(q1, st.vlogits_hi, n_hi, st.varg_buf1, (float *)(st.varg_buf1 + kMaxRows),
                                      n);
                    ev1 = q1.memcpy(st.h_arg_buf1, st.varg_buf1, 2 * (size_t)kMaxRows * sizeof(int32_t));
                }
                tgemm0 = std::chrono::steady_clock::now();
                if (vtm >= 2) {
                    q0.wait();
                    q1.wait();
                }
                tgemm1 = std::chrono::steady_clock::now();
                if (lo_ok && hi_ok) {
                    ev0.wait();
                    ev1.wait();
                    for (int r = 0; r < n; r++) {
                        const int i0 = st.h_arg_buf0[r];
                        const int i1 = st.h_arg_buf1[r];
                        float f0 = 0.f, f1 = 0.f;
                        std::memcpy(&f0, (const char *)st.h_arg_buf0 + (size_t)(kMaxRows + r) * sizeof(float),
                                    sizeof(float));
                        std::memcpy(&f1, (const char *)st.h_arg_buf1 + (size_t)(kMaxRows + r) * sizeof(float),
                                    sizeof(float));
                        st.vargmax[r] = (f1 > f0) ? (i1 + half) : i0;
                    }
                    st.vargmax_valid = true;
                    st.vhead_split = true;
                    split_done = true;
                }
            }
        }
        if (!split_done) {
            act_view v = D0->quantize(st.vhout0, nullptr, n_embd, 0, n, n_embd, false);
            const int8_t * xq = D0->act_grp_data(v);
            const uint16_t * asa = D0->act_grp_scales(v);
            const float * xs = D0->act_group_sums(v);
            bool gemm_ok = false;
            if (xq && asa && xs) {
                i8_grp_seg seg{st.head_w8, st.head_wsc, st.n_vocab, st.vlogits, st.n_vocab, 1.0f, nullptr, 0};
                i8_grp_gemv_rows_multi_launch(q0, &seg, 1, st.n_vocab, xq, asa, xs, n, n_embd);
                gemm_ok = true;
            }
            if (!gemm_ok) {
                for (int t = 0; t < n; t++) {
                    mtp_head_gemv(e, st, st.vhout0 + (size_t)t * n_embd, n_embd,
                                  st.vlogits + (size_t)t * st.n_vocab, st.n_vocab);
                }
            }
            tgemm0 = std::chrono::steady_clock::now();
            if (vtm >= 2) {
                q0.wait();
            }
            tgemm1 = std::chrono::steady_clock::now();
            if (argmax_batch) {
                mtp_argmax_launch(q0, st.vlogits, st.n_vocab, st.varg_buf0, nullptr, n);
                auto ev = q0.memcpy(st.h_arg_buf0, st.varg_buf0, (size_t)n * sizeof(int32_t));
                ev.wait();
                for (int r = 0; r < n; r++) {
                    st.vargmax[r] = st.h_arg_buf0[r];
                }
                st.vargmax_valid = true;
            } else {
                q0.wait();
            }
        }
        if (vtm >= 2) {
            const auto te = std::chrono::steady_clock::now();
            auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
                return std::chrono::duration<double, std::milli>(b - a).count();
            };
            si::logf("[q4mtp] VHEAD n=%d hc=%.2f gemm=%.2f argmax=%.2f%s\n", n, ms(thc0, thc1), ms(tgemm0, tgemm1),
                     ms(tgemm1, te), st.vhead_split ? " (split)" : "");
        }
    } else {
        // Per-row head (the pre-batch path; PF_Q4_MTP_HEAD_BATCH=0 A/B).
        for (int t = 0; t < n; t++) {
            q4_hc_norm_launch(q0, res0 + (size_t)t * hc_dim, hcn, st.vxn0, 1, n_embd, hc, hp.rms_eps);
            mtp_gemv(e, st, 0, st.segs0, st.hsegs0, hcd, MX.hc_head.down.type, MX.hc_head.down.K,
                     MX.hc_head.down.N, st.vxn0, hc_dim, st.vlo0, lr);
            q4_silu_scale_launch(q0, st.vlo0, lr, 1.0f / (float)hc);
            q4_up_gemv_launch(q0, hcu, MX.hc_head.up.type, st.vlo0, lr, st.vgate0, hc_dim, 1, lr, hc_dim);
            q4_hc_mix_launch(q0, st.vxn0, st.vgate0, st.hout0, 1, n_embd, hc);
            mtp_head_gemv(e, st, st.hout0, n_embd, st.vlogits + (size_t)t * st.n_vocab, st.n_vocab);
        }
        if (argmax_batch && n <= kMaxRows) {
            mtp_argmax_launch(q0, st.vlogits, st.n_vocab, st.varg_buf0, nullptr, n);
            auto ev = q0.memcpy(st.h_arg_buf0, st.varg_buf0, (size_t)n * sizeof(int32_t));
            ev.wait();
            for (int r = 0; r < n; r++) {
                st.vargmax[r] = st.h_arg_buf0[r];
            }
            st.vargmax_valid = true;
        } else {
            q0.wait();
        }
    }
    const auto tv3 = std::chrono::steady_clock::now();
    if (vt) {
        auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        si::logf("[q4mtp] VTIME n=%d save=%.2f fwd=%.2f head=%.2f%s\n", n, ms(tv0, tv1), ms(tv1, tv2), ms(tv2, tv3),
                 st.vhead_split ? " (split)" : "");
    }
    if (si::env::flag("PF_Q4_MTP_DBG")) {
        std::vector<float> hr((size_t)hc_dim), lg((size_t)st.n_vocab);
        q0.memcpy(hr.data(), res0, (size_t)hc_dim * sizeof(float)).wait();
        q4_normal_head(e, hr.data(), lg.data());
        int am = 0;
        for (int i = 1; i < st.n_vocab; i++) {
            if (lg[(size_t)i] > lg[(size_t)am]) {
                am = i;
            }
        }
        int dv = 0;
        if (st.vargmax_valid) {
            dv = st.vargmax[0];
        } else {
            mtp_argmax_launch(q0, st.vlogits, st.n_vocab, st.argmax, nullptr, 1);
            q0.memcpy(&dv, st.argmax, sizeof(int)).wait();
        }
        si::logf("[q4mtp] verify row0: device_head=%d host_head=%d (n=%d pos=%d)\n", dv, am, n, pos);
    }
}

static void mtp_verify_fetch_logits(engine & e, q4_mtp_gpu_state & st, int row, float * out) {
    if (st.vhead_split && st.vlogits_hi) {
        const int half = st.vhead_half;
        const int n_hi = st.n_vocab - half;
        e.dev_queue(0).memcpy(out, st.vlogits + (size_t)row * (size_t)half, (size_t)half * sizeof(float)).wait();
        e.dev_queue(1).memcpy(out + half, st.vlogits_hi + (size_t)row * (size_t)n_hi, (size_t)n_hi * sizeof(float)).wait();
    } else {
        e.dev_queue(0).memcpy(out, st.vlogits + (size_t)row * (size_t)st.n_vocab,
                              (size_t)st.n_vocab * sizeof(float)).wait();
    }
}

int q4_mtp_verify_argmax(engine & e, q4_mtp_gpu_state & st, int row) {
    if (st.vargmax_valid && row >= 0 && row < q4_mtp_gpu_state::kMaxVerifyRows) {
        return st.vargmax[row];
    }
    sycl::queue & q0 = e.dev_queue(0);
    mtp_argmax_launch(q0, st.vlogits + (size_t)row * st.n_vocab, st.n_vocab, st.argmax, nullptr, 1);
    int a = 0;
    q0.memcpy(&a, st.argmax, sizeof(int)).wait();
    return a;
}

void q4_mtp_rollback(engine & e, q4_mtp_gpu_state & st, int j, const std::vector<int> & toks) {
    const hparams & hp = e.m.hp;
    const size_t gdn_per = (size_t)hp.dt_rank * hp.d_state * hp.d_state;
    const size_t conv_dim = (size_t)hp.qkv_dim();
    const size_t conv_per = (size_t)(hp.conv_k - 1) * conv_dim;
    const int nd = e.multi_dev ? (int)e.backends_.size() : 1;
    for (int d = 0; d < nd; d++) {
        if ((size_t)d >= e.q4x_.q4_verify_hist_.size() || !e.q4x_.q4_verify_hist_[(size_t)d]) {
            continue;
        }
        sycl::queue & qd = e.dev_queue(d);
        const int ng = e.n_gdn_dev_[(size_t)d];
        const size_t per = gdn_per + conv_per;
        const float * hist = e.q4x_.q4_verify_hist_[(size_t)d];
        const float * qsave = e.q4x_.q4_verify_qsave_[(size_t)d];
        const float * csave = e.q4x_.q4_verify_convsave_[(size_t)d];
        float * gst = e.multi_dev ? e.as_[(size_t)d].gdn_state : e.d_gdn_state;
        float * cst = e.multi_dev ? e.as_[(size_t)d].conv_state : e.d_conv_state;
        for (int il = 0; il < hp.n_layer; il++) {
            if (!hp.is_recr(il) || (e.multi_dev && e.layer_dev_[(size_t)il] != d)) {
                continue;
            }
            const int gl = e.multi_dev ? e.layer_gdn_local_[(size_t)il] : e.m.gdn_layer_index[(size_t)il];
            qd.memcpy(gst + (size_t)gl * (size_t)e.state_slots_ * gdn_per,
                      hist + (size_t)j * (size_t)ng * per + (size_t)gl * per, gdn_per * sizeof(float));
            float * cs = cst + (size_t)gl * (size_t)e.state_slots_ * conv_per;
            const float * qs = qsave + (size_t)gl * (size_t)st.vn * conv_dim;
            const float * cbase = csave + (size_t)gl * 2 * conv_dim;
            if (j >= 2) {
                // [j-2, j-1, j] are contiguous tap rows.
                qd.memcpy(cs, qs + (size_t)(j - 2) * conv_dim, 3 * conv_dim * sizeof(float));
            } else if (j == 1) {
                qd.memcpy(cs, cbase + conv_dim, conv_dim * sizeof(float));
                qd.memcpy(cs + conv_dim, qs, 2 * conv_dim * sizeof(float));
            } else {
                qd.memcpy(cs, cbase, 2 * conv_dim * sizeof(float));
                qd.memcpy(cs + 2 * conv_dim, qs, conv_dim * sizeof(float));
            }
        }
    }
    // PLE: restore the pre-verify history, then append the accepted rows.
    if (e.q4x_.q4_ple_hist_ && !e.q4x_.q4_verify_ple_hist_.empty()) {
        const qwen4exp_hparams & qh = q4_hp(hp);
        const int hr = (qh.ple_conv - 1) * qh.ple_ngram;
        const int hcd = qh.hc_mult * hp.n_embd;
        float * h = e.q4x_.q4_ple_hist_;
        std::memcpy(h, e.q4x_.q4_verify_ple_hist_.data(), e.q4x_.q4_verify_ple_hist_.size() * sizeof(float));
        const int valid = e.q4x_.q4_verify_ple_nhist_;
        std::memcpy(e.q4x_.q4_ple_prev_, e.q4x_.q4_verify_ple_prev_.data(), 8 * sizeof(int32_t));
        const int cnt = j + 1;
        const int keep = cnt < hr ? cnt : hr;
        const int keep_old = valid < (hr - keep) ? valid : (hr - keep);
        const int old_dst = hr - keep - keep_old;
        const int old_src = hr - valid;
        if (keep_old > 0 && old_dst != old_src) {
            std::memmove(h + (size_t)old_dst * hcd, h + (size_t)old_src * hcd,
                         (size_t)keep_old * hcd * sizeof(float));
        }
        for (int t = 0; t < keep; t++) {
            std::memcpy(h + (size_t)(hr - keep + t) * hcd,
                        e.q4x_.q4_ple_b_ + (size_t)(cnt - keep + t) * hcd, (size_t)hcd * sizeof(float));
        }
        e.q4x_.q4_ple_nhist_[0] = keep_old + keep;
        for (int t = 0; t < cnt; t++) {
            int32_t * p = e.q4x_.q4_ple_prev_;
            for (int z = 0; z + 1 < qh.ple_ngram; z++) {
                p[z] = p[z + 1];
            }
            p[qh.ple_ngram - 2] = toks[(size_t)t];
        }
    }
    // No host wait here: the state copies are enqueued on each device's
    // in-order queue ahead of the next cycle's draft/verify kernels, and the
    // one host-side dependency in the loop (the residual row copy on device 0)
    // is a blocking copy queued after them.  A sync_all drained both queues
    // for nothing.
}

void q4_mtp_state_save(engine & e, q4_mtp_gpu_state & st) {
    const hparams & hp = e.m.hp;
    const size_t gdn_per = (size_t)hp.dt_rank * hp.d_state * hp.d_state;
    const size_t conv_dim = (size_t)hp.qkv_dim();
    const size_t conv_per = (size_t)(hp.conv_k - 1) * conv_dim;
    const int nd = e.multi_dev ? (int)e.backends_.size() : 1;
    st.sv_gdn.assign((size_t)nd, {});
    st.sv_conv.assign((size_t)nd, {});
    for (int d = 0; d < nd; d++) {
        const int ng = d < (int)e.n_gdn_dev_.size() ? e.n_gdn_dev_[(size_t)d] : 0;
        if (ng <= 0) {
            continue;
        }
        st.sv_gdn[(size_t)d].resize((size_t)ng * gdn_per);
        st.sv_conv[(size_t)d].resize((size_t)ng * conv_per);
        sycl::queue & qd = e.dev_queue(d);
        const float * gst = e.multi_dev ? e.as_[(size_t)d].gdn_state : e.d_gdn_state;
        const float * cst = e.multi_dev ? e.as_[(size_t)d].conv_state : e.d_conv_state;
        for (int il = 0; il < hp.n_layer; il++) {
            if (!hp.is_recr(il) || (e.multi_dev && e.layer_dev_[(size_t)il] != d)) {
                continue;
            }
            const int gl = e.multi_dev ? e.layer_gdn_local_[(size_t)il] : e.m.gdn_layer_index[(size_t)il];
            qd.memcpy(st.sv_gdn[(size_t)d].data() + (size_t)gl * gdn_per,
                      gst + (size_t)gl * (size_t)e.state_slots_ * gdn_per, gdn_per * sizeof(float));
            qd.memcpy(st.sv_conv[(size_t)d].data() + (size_t)gl * conv_per,
                      cst + (size_t)gl * (size_t)e.state_slots_ * conv_per, conv_per * sizeof(float));
        }
        qd.wait();
    }
    if (e.q4x_.q4_ple_hist_) {
        const qwen4exp_hparams & qh = q4_hp(hp);
        const int hr = (qh.ple_conv - 1) * qh.ple_ngram;
        const int hcd = qh.hc_mult * hp.n_embd;
        st.sv_ple_hist.assign(e.q4x_.q4_ple_hist_, e.q4x_.q4_ple_hist_ + (size_t)hr * hcd);
        st.sv_ple_prev.assign(e.q4x_.q4_ple_prev_, e.q4x_.q4_ple_prev_ + 8);
        st.sv_ple_nhist = e.q4x_.q4_ple_nhist_[0];
    }
}

void q4_mtp_state_load(engine & e, q4_mtp_gpu_state & st) {
    const hparams & hp = e.m.hp;
    const size_t gdn_per = (size_t)hp.dt_rank * hp.d_state * hp.d_state;
    const size_t conv_dim = (size_t)hp.qkv_dim();
    const size_t conv_per = (size_t)(hp.conv_k - 1) * conv_dim;
    const int nd = e.multi_dev ? (int)e.backends_.size() : 1;
    for (int d = 0; d < nd && (size_t)d < st.sv_gdn.size(); d++) {
        if (st.sv_gdn[(size_t)d].empty()) {
            continue;
        }
        sycl::queue & qd = e.dev_queue(d);
        float * gst = e.multi_dev ? e.as_[(size_t)d].gdn_state : e.d_gdn_state;
        float * cst = e.multi_dev ? e.as_[(size_t)d].conv_state : e.d_conv_state;
        for (int il = 0; il < hp.n_layer; il++) {
            if (!hp.is_recr(il) || (e.multi_dev && e.layer_dev_[(size_t)il] != d)) {
                continue;
            }
            const int gl = e.multi_dev ? e.layer_gdn_local_[(size_t)il] : e.m.gdn_layer_index[(size_t)il];
            qd.memcpy(gst + (size_t)gl * (size_t)e.state_slots_ * gdn_per,
                      st.sv_gdn[(size_t)d].data() + (size_t)gl * gdn_per, gdn_per * sizeof(float));
            qd.memcpy(cst + (size_t)gl * (size_t)e.state_slots_ * conv_per,
                      st.sv_conv[(size_t)d].data() + (size_t)gl * conv_per, conv_per * sizeof(float));
        }
        qd.wait();
    }
    if (e.q4x_.q4_ple_hist_ && !st.sv_ple_hist.empty()) {
        const qwen4exp_hparams & qh = q4_hp(hp);
        const int hr = (qh.ple_conv - 1) * qh.ple_ngram;
        const int hcd = qh.hc_mult * hp.n_embd;
        std::memcpy(e.q4x_.q4_ple_hist_, st.sv_ple_hist.data(), (size_t)hr * hcd * sizeof(float));
        std::memcpy(e.q4x_.q4_ple_prev_, st.sv_ple_prev.data(), 8 * sizeof(int32_t));
        e.q4x_.q4_ple_nhist_[0] = st.sv_ple_nhist;
    }
    e.sync_all();
}

std::vector<int> q4_mtp_generate(engine & e, const std::vector<int> & prompt, const gen_params & gp,
                                 const std::function<bool(int)> & cb, std::vector<float> * first_logits) {
    if (!q4_mtp_enabled(e) || e.cpu_mode || gp.guided || e.q4x_.q4_mtp_no_mem_) {
        return e.generate(prompt, gp, cb, first_logits);
    }
    // --mtp is a greedy speculative path (the accept test is an argmax
    // equality).  The model profile's sampling preset may have filled a
    // penalty the caller did not name; force the greedy fields the acceptance
    // test requires rather than silently falling back to plain decode.
    gen_params g = gp;
    g.temperature = 0.f;
    g.top_k = 1;
    g.repeat_penalty = 1.f;
    g.presence_penalty = 0.f;
    g.frequency_penalty = 0.f;
    g.logit_bias.clear();
    const bool selftest = si::env::flag("PF_Q4_MTP_SELFTEST");
    const bool force_reject = si::env::flag("PF_Q4_MTP_FORCE_REJECT");
    std::vector<int> ref;
    const hparams & hp = e.m.hp;
    const int nv = hp.n_vocab;
    const int hc_dim = q4_hp(hp).hc_mult * hp.n_embd;
    const int nprompt = (int)prompt.size();
    if (nprompt <= 0) {
        return {};
    }
    // The draft's private KV ring scales with the request length (~2 KB per
    // position for f16 K+V, ~1.1 KB i8, ~0.6 KB i4 with scales).  It is grown
    // on demand (mtp_ring_ensure) while the
    // weights stay cached, so a long request pays only the ring allocation and
    // an allocation failure still falls back to plain decode.  An explicit
    // PF_Q4_MTP_CAP keeps the old hard ceiling; the default has none.
    if (const int env_cap = si::env::i32("PF_Q4_MTP_CAP", 0); env_cap > 0) {
        if (nprompt + std::max(0, gp.max_tokens) > env_cap) {
            si::logf("[q4mtp] sequence %d+%d exceeds the MTP ring (%d positions) - plain decode\n", nprompt,
                     std::max(0, gp.max_tokens), env_cap);
            return e.generate(prompt, gp, cb, first_logits);
        }
    }
    // Adaptive entry gate: prompt residual capture plus draft prefix staging
    // costs ~115 us per prompt token (measured at 16k..110k), paid before the
    // first cycle.  At long context a short generation cannot amortise that
    // even under optimistic k=4 acceptance, so fall back to plain decode before
    // the capture/prefill+temperature work.  `PF_Q4_MTP_AUTO=0` forces the
    // speculative path for profiling/A-B; `PF_Q4_MTP_STAGE_US` and
    // `PF_Q4_MTP_EXPECT_ACC` tune the break-even estimate.
    if (!selftest && !force_reject && si::env::i32("PF_Q4_MTP_AUTO", 1) != 0 && gp.max_tokens > 0) {
        const double us = si::env::f32("PF_Q4_MTP_STAGE_US", 115.f);
        const double exp_acc = si::env::f32("PF_Q4_MTP_EXPECT_ACC", 2.5f);
        const double plain_ms = si::env::f32("PF_Q4_MTP_PLAIN_MS", 20.0f);
        const double cycle_ms = si::env::f32("PF_Q4_MTP_CYCLE_MS", 47.0f);
        const double save = plain_ms - cycle_ms / (1.0 + std::max(0.0, exp_acc));
        if (save > 0.05) {
            const double need = (double)nprompt * us / 1000.0 / save;
            if ((double)g.max_tokens < need) {
                si::logf("[q4mtp] auto gate: prompt=%d x %.0f us overhead vs max_tokens=%d (need ~%.0f at "
                         "expected acc %.1f) - plain decode\n",
                         nprompt, us, g.max_tokens, need, exp_acc);
                e.q4x_.q4_mtp_runs_++;
                return e.generate(prompt, gp, cb, first_logits);
            }
        }
    }

    q4_mtp_gpu_state st;
    const int gdev = si::env::i32("PF_Q4_MTP_GPU_DEV", 1);
    const auto t_gen0 = std::chrono::steady_clock::now();
    auto gen_ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    double t_prefill_ms = 0, t_runhead_ms = 0, t_init_ms = 0, t_stage_ms = 0;
    double t_pre_fwd = 0, t_pre_cap = 0;
    e.reset_state();
    const int prof_k = (e.mp_ && e.mp_->policy.mtp_k > 0) ? e.mp_->policy.mtp_k : 4;
    const int k = std::max(1, std::min(8, si::env::i32("PF_Q4_MTP_K", e.mtp.mtp_k > 0 ? e.mtp.mtp_k : prof_k)));
    // QSA + MTP: below the QSA dense-equivalence budget (idx_top_k keys) dense
    // attention is exactly the reference selector and the dense MTP path is
    // faster (no indexer state to maintain).  Above it the verify uses the QSA
    // sparse path (device indexer/selector, with the ring rolled back to the
    // accepted prefix on a partial accept).  PF_Q4_MTP_QSA=1 forces QSA,
    // PF_Q4_MTP_QSA=0 or PF_Q4_NOQSA=1 forces dense.
    const bool qsa_was_on = e.q4x_.qsa.on;
    const char * mq = si::env::str("PF_Q4_MTP_QSA");
    const bool qsa_force = mq && atoi(mq) != 0;
    const bool qsa_force_dense = mq && atoi(mq) == 0;
    const int idx_top = q4_hp(hp).idx_top_k;
    const bool dense_budget = idx_top > 0 && (nprompt + std::max(0, gp.max_tokens) + k + 4 <= idx_top);
    const bool want_qsa = qsa_was_on && !qsa_force_dense && (qsa_force || !dense_budget);
    const kv_dtype_t kvk = kv_k_dtype(), kvv = kv_v_dtype();
    const bool qsa_dev_ok = e.q4x_.qsa.pf_sel_dev && !e.q4x_.qsa.pf_staged && hp.head_dim == 256
                            && kvk == kvv
                            && (kvk == kv_dtype_t::f16 || kvk == kv_dtype_t::i8 || kvk == kv_dtype_t::i4);
    if (want_qsa && !qsa_dev_ok) {
        si::logf("[q4mtp] QSA device selector unavailable for the MTP verify (%s) - plain decode\n",
                 e.q4x_.qsa.pf_staged ? "staged pool" : "device selector off or unsupported KV type");
        return e.generate(prompt, gp, cb, first_logits);
    }
    struct qsa_restore_guard {
        engine & e;
        bool saved;
        ~qsa_restore_guard() { e.q4x_.qsa.on = saved; }
        void restore() { e.q4x_.qsa.on = saved; }
    } qsa_guard{e, qsa_was_on};
    e.q4x_.qsa.on = want_qsa;
    const int want = std::min(g.max_tokens, std::max(1, e.max_seq - nprompt - k - 3));
    std::vector<int> blocks;
    // Only the prompt blocks are needed up front; verify rows grow the table
    // on demand (ensure_block_headroom) instead of reserving prompt+max_tokens
    // +slack blocks.  The old upfront estimate could exceed the context block
    // cap by k+4+1 blocks for prompts near max_seq, false-failing q4_mtp_generate
    // into plain decode (or, after a leak, into "out of KV blocks").
    const int block_limit = (e.max_seq + kBlockSize - 1) / kBlockSize;
    const int prompt_blocks = (nprompt + kBlockSize - 1) / kBlockSize;
    if (prompt_blocks > block_limit) {
        si::logf("[q4mtp] prompt needs %d blocks > KV pool limit %d - plain decode\n", prompt_blocks, block_limit);
        qsa_guard.restore();
        return e.generate(prompt, gp, cb, first_logits);
    }
    // Block-pool exhaustion retry: if the pool cannot hold the prompt (for
    // example an explicit --kv-cap-mb byte budget), release the partial
    // allocation and step the KV type down, which raises the block capacity of
    // a byte-capped pool, then retry.  Refuses once PC nodes/active blocks
    // exist, so it cannot corrupt a live cache.
    for (;;) {
        blocks.clear();
        bool alloc_ok = true;
        for (int i = 0; i < prompt_blocks; i++) {
            int b = e.alloc_block();
            if (b < 0) {
                e.pc_retire(0, blocks);
                blocks.clear();
                alloc_ok = false;
                break;
            }
            blocks.push_back(b);
        }
        if (alloc_ok) {
            break;
        }
        if (si::env::i32("PF_KV_MTP_ADAPT", 1) != 0 &&
            e.kv_downgrade_for_mtp("MTP prompt block allocation")) {
            continue;
        }
        qsa_guard.restore();
        return e.generate(prompt, gp, cb, first_logits);
    }
    e.set_table(0, blocks);
    // Every return/exception after the block allocation must release the block
    // table: q4_mtp_generate owns its blocks for the whole call, and leaking
    // them filled the 2048-block 64k pool after one repeat ("out of KV
    // blocks" on the second).  release() is called before a plain fallback so
    // generate() can allocate its own blocks.
    struct block_guard {
        engine & e;
        std::vector<int> & blocks;
        bool live = true;
        void release() {
            if (live) {
                e.pc_retire(0, blocks);
                live = false;
            }
        }
        ~block_guard() { release(); }
    } bguard{e, blocks};

    // Prompt prefill: capture every position's raw HC residual and teach the
    // draft block the prefix.  The default path is the model's own chunked
    // prefill (mode-2 kMaxT multiples + a mode-1 tail), split so that each
    // call's `b.res` holds exactly its own rows; `PF_Q4_MTP_CHUNKED_PREFILL=0`
    // restores the old token-by-token decode capture for A/B (which differs
    // from the plain path's prefill at near-ties and costs ~19 ms/token).
    std::unique_ptr<float[]> hres_buf(new float[(size_t)nprompt * hc_dim]);
    float * hres = hres_buf.get();
    bool pref_ok = true;
    const int CH = 1024; // matches the model's internal prefill chunk
    const bool token_prefill = si::env::i32("PF_Q4_MTP_CHUNKED_PREFILL", 1) == 0;
    if (token_prefill) {
        // Token-by-token decode is the validated path for the draft's inputs:
        // each step's residual is the model's own single-token hidden, exactly
        // what the NextN head was checked against (phase 1, 78.6% at ctx 512).
        // Capture every position's residual BEFORE the draft's ~2 GB is
        // allocated: the phase-1 acceptance test decodes the trunk first and
        // initialises the draft afterwards, and the expert bank's residency (a
        // VRAM-dependent host/device split) otherwise changes the trunk hidden
        // the draft is conditioned on.
        for (int t = 0; t < nprompt; t++) {
            int32_t tk = prompt[(size_t)t], ps = t, sl = 0;
            e.decode_batch(&tk, &ps, &sl, 1);
            q4_mtp_capture_residual(e, hres + (size_t)t * hc_dim);
        }
    } else {
        // Whole-prompt chunked prefill through the model's own forward, with
        // every chunk's final HC residual captured as it completes.  Passing
        // the whole prompt (not 1024-token slices) is what lets the two-stage
        // PP pipeline overlap chunks at long context; the capture hook reads
        // the final layer device buffer instead of q4b_[0].res (which only has
        // the last row after the head-single prefill optimization).
        const auto tp0 = std::chrono::steady_clock::now();
        e.q4_prefill_text_capture(prompt, nprompt, hres, hc_dim);
        e.prefill_flush();
        e.sync_all();
        const auto tp1 = std::chrono::steady_clock::now();
        t_pre_fwd += gen_ms(tp0, tp1);
    }
    for (int t = 1; t < nprompt && pref_ok; t++) {
        if (!cpu_q4_all_finite(hres + (size_t)(t - 1) * hc_dim, hc_dim)) {
            si::logf("[q4mtp] non-finite trunk residual at %d: falling back to plain decode\n", t - 1);
            pref_ok = false;
        }
    }
    if (!pref_ok) {
        bguard.release();
        qsa_guard.restore();
        return e.generate(prompt, g, cb, first_logits);
    }
    std::vector<float> prev_row((size_t)hc_dim, 0.0f);
    if (si::env::flag("PF_Q4_MTP_PROGRESS")) {
        e.q.wait();
    }
    t_prefill_ms = gen_ms(t_gen0, std::chrono::steady_clock::now());
    const auto t_rh0 = std::chrono::steady_clock::now();
    std::vector<float> logits;
    std::vector<int> out;
    si::tg_progress tgp(si::env::i32("PF_TG_PROGRESS", 1) != 0);
    sampler_state ss;
    ss.seed(g.seed ? g.seed : 1234);
    int tok = -1;
    // Greedy first token: a device argmax on the logits row avoids the ~1 MB
    // D2H fetch (0.4-1 ms per request) that run_head does just to pick one id.
    if (first_logits == nullptr && si::env::str("PF_DUMP_Q4LOG") == nullptr) {
        tok = e.fetch_greedy_argmax(0);
    }
    if (tok < 0) {
        logits = e.run_head();
        tok = sample_token(logits.data(), nv, g, out, ss);
    }
    t_runhead_ms = gen_ms(t_rh0, std::chrono::steady_clock::now());
    if (si::env::flag("PF_Q4_MTP_DBG") && nprompt > 0) {
        // The captured residual at position t must predict the token at t+1
        // through the trunk output head (phase-1's 37/37 check).
        std::vector<float> lg((size_t)nv);
        const int last_chunk = std::min(CH, nprompt);
        for (int t = 0; t < last_chunk; t++) {
            if (t != 0 && t != 1 && t != 7 && t != last_chunk - 2 && t != last_chunk - 1) {
                continue;
            }
            q4_normal_head(e, hres + (size_t)t * hc_dim, lg.data());
            int am = 0;
            for (int i = 1; i < nv; i++) {
                if (lg[(size_t)i] > lg[(size_t)am]) {
                    am = i;
                }
            }
            const int base = nprompt - last_chunk;
            const int want = (t + 1 < last_chunk) ? prompt[(size_t)(base + t + 1)] : -1;
            si::logf("[q4mtp] res[%d] head->%d want_next_prompt=%d (tok_t=%d tok_t1=%d tok_t2=%d)\n", t, am, want,
                     prompt[(size_t)(base + t)], want,
                     (t + 2 < last_chunk) ? prompt[(size_t)(base + t + 2)] : -1);
        }
    }
    if (first_logits) {
        *first_logits = logits;
    }
    out.push_back(tok);
    tgp.report((int)out.size(), false);
    if (e.is_eos(tok) || !cb(tok)) {
        tgp.report((int)out.size(), true);
        return out;
    }
    if (si::env::flag("PF_Q4_MTP_DBG2")) {
        // Host draft reference on the same prefill residuals: run the phase-1
        // host block for the prefix and one step, and compare to the first GPU
        // step.  Isolates "GPU draft wrong" from "prefill residual differs".
        q4_mtp_state hst;
        q4_mtp_init(e, hst, e.max_seq);
        std::vector<float> hh((size_t)hc_dim);
        const int base = nprompt > CH ? nprompt - CH : 0;
        for (int t = 0; t < nprompt; t++) {
            const float * h = t > 0 ? hres + (size_t)(t - 1 - base) * hc_dim : nullptr;
            if (t > 0 && t - 1 - base < 0) {
                h = prev_row.data(); // only meaningful for the last chunk
            }
            q4_mtp_commit(e, hst, prompt[(size_t)t], h, t);
        }
        q4_mtp_cycle_begin(e, hst);
        std::vector<float> hlg((size_t)nv);
        q4_mtp_step(e, hst, tok, hres + (size_t)(nprompt - 1 - base) * hc_dim, nprompt, hlg.data(), hh.data());
        int ham = 0;
        for (int i = 1; i < nv; i++) {
            if (hlg[(size_t)i] > hlg[(size_t)ham]) {
                ham = i;
            }
        }
        si::logf("[q4mtp] host draft step0 -> %d (gpu follows)\n", ham);
    }
    if (selftest) {
        // Same-state plain reference: save the post-prefill recurrent state,
        // greedy-decode T tokens on the ordinary decode path (mode 0), then
        // restore.  This isolates the verify/rollback from any prefill-to-
        // prefill near-tie (the LRU expert bank is not deterministic across two
        // separate prefills).  The reference KV at >=nprompt is overwritten by
        // the MTP as it advances.  The reference also advances the QSA indexer
        // state, so save/restore that too (no-op when QSA is off).
        q4_mtp_state_save(e, st);
        e.qsa_selftest_save(0);
        ref.push_back(tok);
        int t = tok;
        const int T = std::min(g.max_tokens, std::max(1, si::env::i32("PF_Q4_MTP_SELFTEST_N", 32)));
        for (int i = 0; i + 1 < T; i++) {
            step_info * inf = e.d_info;
            inf->n_rows = 1;
            inf->tpb = kMaxT;
            inf->n_real = 1;
            inf->mrope_on = 0;
            inf->img_embd = nullptr;
            inf->n_real_row[0] = 1;
            inf->pos[0] = nprompt + i;
            inf->slot[0] = 0;
            inf->active[0] = 1;
            inf->tokens[0] = t;
            for (int r = 1; r < kMaxB; r++) {
                inf->n_real_row[r] = 0;
                inf->active[r] = 0;
            }
            e.q4_forward(0, 1, true);
            e.sync_all();
            std::vector<float> lg = e.run_head();
            int a = 0;
            for (int z = 1; z < nv; z++) {
                if (lg[(size_t)z] > lg[(size_t)a]) {
                    a = z;
                }
            }
            ref.push_back(a);
            t = a;
        }
        q4_mtp_state_load(e, st);
        e.qsa_selftest_restore();
    }
    // Plain continuation from the state the chunked prefill capture just left
    // (prompt KV/QSA at nprompt, `tok` already emitted).  Used when the draft
    // cannot be staged for this request's ring (e.g. a long-context drain that
    // exceeds free device memory): `e.generate` would reset and re-prefill the
    // whole prompt, measured at ~150 s for 455k tokens.  The greedy stream and
    // sampling path match the plain CLI/fallback loop below.
    int emitted = 1;
    auto plain_continue = [&](int &tok_r, int &pos_r) {
        while ((int)out.size() < g.max_tokens && pos_r < e.max_seq) {
            if (!e.ensure_block_headroom(blocks, pos_r, 1)) {
                break;
            }
            int32_t tk = tok_r, ps = pos_r, sl = 0;
            e.decode_batch(&tk, &ps, &sl, 1);
            pos_r++;
            int nt = e.fetch_greedy_argmax(0);
            if (nt < 0) {
                std::vector<float> lg = e.run_head();
                int a = 0;
                for (int z = 1; z < nv; z++) {
                    if (lg[(size_t)z] > lg[(size_t)a]) {
                        a = z;
                    }
                }
                nt = a;
            }
            out.push_back(nt);
            emitted++;
            tgp.report((int)out.size(), false);
            if (e.is_eos(nt) || !cb(nt)) {
                break;
            }
            tok_r = nt;
        }
    };
    // The trunk prefill is complete; now stage the draft block and teach it
    // the committed prefix (token t: (emb(t), residual(t-1))).
    const auto t_init0 = std::chrono::steady_clock::now();
    const bool mtp_cache_on = si::env::i32("PF_Q4_MTP_CACHE", 1) != 0;
    const int ring_need = std::min(e.max_seq, std::max(1, nprompt + want + k + 8));
    q4_mtp_gpu_state * st_cached = nullptr;
    if (mtp_cache_on ? !q4_mtp_gpu_cache_acquire(e, st_cached, ring_need, gdev, k + 1)
                     : !q4_mtp_gpu_init(e, st, ring_need, gdev)) {
        si::logf("[q4mtp] draft init for %d positions failed - plain decode\n", ring_need);
        int ppos = nprompt;
        plain_continue(tok, ppos);
        tgp.report((int)out.size(), true);
        qsa_guard.restore();
        return out;
    }
    if (!mtp_cache_on && !mtp_verify_ensure(e, st, k + 1)) {
        q4_mtp_gpu_free(e, st);
        qsa_guard.restore();
        int ppos = nprompt;
        // q4_mtp_gpu_free cleared q4_verify buffers; engine prefill state and
        // blocks are still live, so continue plain from here too.
        plain_continue(tok, ppos);
        tgp.report((int)out.size(), true);
        return out;
    }
    const auto t_init1 = std::chrono::steady_clock::now();
    t_init_ms = gen_ms(t_init0, t_init1);
    if (si::env::flag("PF_Q4_MTP_TIME")) {
        si::logf("[q4mtp] init %.2f ms\n", t_init_ms);
    }
    struct guard {
        engine * e;
        q4_mtp_gpu_state * st;
        bool own;
        ~guard() {
            if (own) {
                q4_mtp_gpu_free(*e, *st);
            }
        }
    } gd{&e, mtp_cache_on ? st_cached : &st, !mtp_cache_on};
    (void)gd;
    q4_mtp_gpu_state & stc = mtp_cache_on ? *st_cached : st;
    stc.idx_used = stc.idx_ok && mtp_draft_qsa_enabled() && ring_need > mtp_draft_qsa_min_keys(stc);
    {
    q4_mtp_gpu_state & st = stc;
    const auto t_stage0 = std::chrono::steady_clock::now();
    {
        const int sp_level = si::env::i32("PF_Q4_MTP_STAGE_PROF", 0);
        g_mtp_stage_prof = mtp_stage_prof_t{};
        g_mtp_stage_prof.level = sp_level;
        const bool batch_on = st.commit_batch_cap > 1 && si::env::i32("PF_Q4_MTP_COMMIT_PIPE", 1) != 0;
        int t = 0;
        if (batch_on) {
            const int BB = st.commit_big_cap;
            if (BB > st.commit_batch_cap) {
                while (nprompt - t >= BB) {
                    q4_mtp_gpu_commit_batch(e, st, prompt.data(), hres, t, BB, hc_dim);
                    t += BB;
                }
            }
            const int B = st.commit_batch_cap;
            while (nprompt - t >= 2) {
                const int T = std::min(B, nprompt - t);
                q4_mtp_gpu_commit_batch(e, st, prompt.data(), hres, t, T, hc_dim);
                t += T;
            }
        }
        for (; t < nprompt; t++) {
            const float * h = t > 0 ? hres + (size_t)(t - 1) * hc_dim : nullptr;
            q4_mtp_gpu_commit(e, st, prompt[(size_t)t], h, t);
        }
        if (sp_level >= 1) {
            const auto td0 = std::chrono::steady_clock::now();
            e.dev_queue(st.dev).wait();
            const auto td1 = std::chrono::steady_clock::now();
            g_mtp_stage_prof.drain += std::chrono::duration<double, std::milli>(td1 - td0).count();
            si::logf("[q4mtp] stageprof n=%d batches=%d wait=%.1f host=%.1f (deq=%.1f norm=%.1f rms=%.1f fill=%.1f) "
                     "enq/drain=%.1f drain=%.1f | eh=%.1f hc=%.1f qkv=%.1f rope=%.1f ms\n",
                     nprompt, g_mtp_stage_prof.batches, g_mtp_stage_prof.wait, g_mtp_stage_prof.host,
                     g_mtp_stage_prof.host_deq, g_mtp_stage_prof.host_norm, g_mtp_stage_prof.host_rms,
                     g_mtp_stage_prof.host_fill, g_mtp_stage_prof.enq, g_mtp_stage_prof.drain,
                     g_mtp_stage_prof.eh, g_mtp_stage_prof.hc, g_mtp_stage_prof.qkv, g_mtp_stage_prof.rope);
        }
    }
    t_stage_ms = gen_ms(t_stage0, std::chrono::steady_clock::now());
    if (nprompt > 0) {
        std::memcpy(prev_row.data(), hres + (size_t)(nprompt - 1) * hc_dim, (size_t)hc_dim * sizeof(float));
    }
    if (const char * vb = si::env::str("PF_Q4_MTP_VBENCH")) {
        int vn = 3, vr = 100;
        if (sscanf(vb, "%d,%d", &vn, &vr) < 1) {
            vn = 3;
        }
        vr = std::max(1, vr);
        std::vector<int> pt((size_t)vn);
        for (int i = 0; i < vn; i++) {
            pt[(size_t)i] = prompt[(size_t)(i % nprompt)];
        }
        if (!mtp_verify_ensure(e, st, vn)) {
            si::logf("[q4mtp] VBENCH: verify buffer allocation failed\n");
            bguard.release();
            return {};
        }
        auto run_v = [&]() {
            step_info * inf = e.d_info;
            inf->n_rows = 1;
            inf->tpb = kMaxT;
            inf->n_real = vn;
            inf->mrope_on = 0;
            inf->img_embd = nullptr;
            inf->n_real_row[0] = vn;
            inf->pos[0] = nprompt;
            inf->slot[0] = 0;
            inf->active[0] = 1;
            for (int t = 0; t < vn; t++) {
                inf->tokens[t] = pt[(size_t)t];
            }
            for (int r = 1; r < kMaxB; r++) {
                inf->n_real_row[r] = 0;
                inf->active[r] = 0;
            }
            e.q4x_.q4_verify_n_ = vn;
            e.q4x_.q4_verify_on_ = true;
            e.q4_forward(2, vn, false);
            e.q4x_.q4_verify_on_ = false;
            e.sync_all();
        };
        run_v(); // warm
        const auto b0 = std::chrono::steady_clock::now();
        for (int r = 0; r < vr; r++) {
            run_v();
        }
        const auto b1 = std::chrono::steady_clock::now();
        si::logf("[q4mtp] VBENCH n=%d reps=%d: %.2f ms/forward\n", vn, vr,
                 std::chrono::duration<double, std::milli>(b1 - b0).count() / vr);
        return {};
    }
    int pos = nprompt;
    e.q4x_.q4_mtp_runs_++;
    const bool chain_on = st.chain_ok && si::env::i32("PF_Q4_MTP_CHAIN", 1) != 0;
    if (chain_on) {
        // Seed the draft device's residual with the trunk residual at the
        // last prompt position (draft step 0's h_prev).
        const size_t bytes = (size_t)hc_dim * sizeof(float);
        std::memcpy(st.h_prev_stage, prev_row.data(), bytes);
        e.dev_queue(st.dev).memcpy(st.res, st.h_prev_stage, bytes).wait();
    }
    std::vector<float> hprev((size_t)hc_dim);
    std::memcpy(hprev.data(), prev_row.data(), (size_t)hc_dim * sizeof(float));
    std::vector<int> cand((size_t)k + 1);
    int cyc = 0, acc = 0;
    int k_cur = k;
    const bool adapt_k = si::env::i32("PF_Q4_MTP_ADAPT_K", 1) != 0;
    const bool auto_fb = si::env::i32("PF_Q4_MTP_FALLBACK", 1) != 0;
    const int warm_cycles = std::max(4, si::env::i32("PF_Q4_MTP_ADAPT_WARM", 16));
    const int win_cycles = std::max(4, si::env::i32("PF_Q4_MTP_ADAPT_WIN", 8));
    const double min_acc_env = si::env::f32("PF_Q4_MTP_MIN_ACC", -1.0f);
    int win_acc = 0, win_cyc = 0;
    bool fallback_plain = false;
    long st_row_ok = 0, st_row_bad = 0, st_row_neartie = 0;
    float st_row_margin = 0.f;
    const int tmode = si::env::i32("PF_Q4_MTP_TIME", 0);
    const bool tstat = tmode != 0;
    double t_draft = 0, t_verify = 0, t_roll = 0, t_resid = 0, t_cyc = 0;
    int n_roll = 0;
    auto tms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    std::vector<float> dh((size_t)hc_dim), rr((size_t)hc_dim);
    while ((int)out.size() < g.max_tokens && pos + k_cur < e.max_seq) {
        if (!e.ensure_block_headroom(blocks, pos, k_cur + 1)) {
            si::logf("[q4mtp] KV pool exhausted at pos=%d (%d blocks, cap %d) - stopping generation\n", pos,
                     (int)blocks.size(), block_limit);
            break;
        }
        const auto c0 = std::chrono::steady_clock::now();
        cand.resize((size_t)k_cur + 1);
        cand[0] = tok;
        if (chain_on) {
            for (int i = 0; i < k_cur; i++) {
                const int t = (i == 0) ? tok : cand[(size_t)i];
                cand[(size_t)i + 1] = mtp_chain_step(e, st, t, pos + i);
            }
        } else {
            const float * hp_chain = hprev.data();
            for (int i = 0; i < k_cur; i++) {
                const int t = (i == 0) ? tok : cand[(size_t)i];
                cand[(size_t)i + 1] = q4_mtp_gpu_step(e, st, t, hp_chain, pos + i, dh.data());
                hp_chain = dh.data();
            }
        }
        std::vector<std::vector<float>> p0_g, p0_c;
        std::vector<float> p0_h;
        std::vector<int32_t> p0_p;
        int p0_nh = 0;
        const bool statecmp = si::env::flag("PF_Q4_MTP_STATECMP") && cyc == 0;
        if (statecmp) {
            q4_mtp_state_save(e, st);
            e.qsa_selftest_save(0);
            p0_g = st.sv_gdn;
            p0_c = st.sv_conv;
            p0_h = st.sv_ple_hist;
            p0_p = st.sv_ple_prev;
            p0_nh = st.sv_ple_nhist;
        }
        const auto c1 = std::chrono::steady_clock::now();
        q4_mtp_verify(e, st, cand, pos);
        const auto c2 = std::chrono::steady_clock::now();
        int j = 0;
        if (!force_reject) {
            while (j < k_cur && q4_mtp_verify_argmax(e, st, j) == cand[(size_t)j + 1]) {
                j++;
            }
        }
        if (si::env::flag("PF_Q4_MTP_DBG")) {
            si::logf("[q4mtp] pos=%d drafts:", pos);
            for (int i = 1; i <= k_cur; i++) {
                si::logf(" %d", cand[(size_t)i]);
            }
            si::logf("  target:");
            for (int t = 0; t <= k_cur; t++) {
                si::logf(" %d", q4_mtp_verify_argmax(e, st, t));
            }
            si::logf("  j=%d\n", j);
        }
        const auto r0 = std::chrono::steady_clock::now();
        if (j < k_cur) {
            q4_mtp_rollback(e, st, j, cand);
            e.qsa_mtp_verify_rollback(j + 1);
            n_roll++;
            if (tmode >= 2) {
                e.sync_all();
            }
        }
        const auto r1 = std::chrono::steady_clock::now();
        if (statecmp) {
            q4_mtp_state_save(e, st);
            auto mg = st.sv_gdn;
            auto mc = st.sv_conv;
            auto mh = st.sv_ple_hist;
            auto mp = st.sv_ple_prev;
            const int mnh = st.sv_ple_nhist;
            st.sv_gdn = p0_g;
            st.sv_conv = p0_c;
            st.sv_ple_hist = p0_h;
            st.sv_ple_prev = p0_p;
            st.sv_ple_nhist = p0_nh;
            q4_mtp_state_load(e, st);
            for (int a = 0; a <= j; a++) {
                step_info * inf = e.d_info;
                inf->n_rows = 1;
                inf->tpb = kMaxT;
                inf->n_real = 1;
                inf->mrope_on = 0;
                inf->img_embd = nullptr;
                inf->n_real_row[0] = 1;
                inf->pos[0] = pos + a;
                inf->slot[0] = 0;
                inf->active[0] = 1;
                inf->tokens[0] = cand[(size_t)a];
                for (int r = 1; r < kMaxB; r++) {
                    inf->n_real_row[r] = 0;
                    inf->active[r] = 0;
                }
                e.q4_forward(0, 1, true);
                e.sync_all();
            }
            q4_mtp_state_save(e, st);
            double dg = 0, dc = 0, dp = 0;
            for (size_t d = 0; d < mg.size() && d < st.sv_gdn.size(); d++) {
                for (size_t z = 0; z < mg[d].size() && z < st.sv_gdn[d].size(); z++) {
                    dg = std::max(dg, (double)std::fabs(mg[d][z] - st.sv_gdn[d][z]));
                }
                for (size_t z = 0; z < mc[d].size() && z < st.sv_conv[d].size(); z++) {
                    dc = std::max(dc, (double)std::fabs(mc[d][z] - st.sv_conv[d][z]));
                }
            }
            for (size_t z = 0; z < mh.size() && z < st.sv_ple_hist.size(); z++) {
                dp = std::max(dp, (double)std::fabs(mh[z] - st.sv_ple_hist[z]));
            }
            const size_t cdim = (size_t)hp.qkv_dim();
            for (size_t d = 0; d < mc.size() && d < st.sv_conv.size(); d++) {
                if (mc[d].size() < 3 * cdim || st.sv_conv[d].size() < 3 * cdim) {
                    continue;
                }
                double dr[3] = {0, 0, 0};
                for (int r = 0; r < 3; r++) {
                    for (size_t z = 0; z < cdim; z++) {
                        dr[r] = std::max(dr[r], (double)std::fabs(mc[d][(size_t)r * cdim + z] -
                                                                  st.sv_conv[d][(size_t)r * cdim + z]));
                    }
                }
                si::logf("[q4mtp] statecmp conv row d%zu: v0=%.6g v1=%.6g v2=%.6g\n", d, dr[0], dr[1], dr[2]);
            }
            si::logf("[q4mtp] statecmp j=%d: gdn=%.6g conv=%.6g ple=%.6g (nhist %d vs %d)\n", j, dg, dc, dp, mnh,
                     st.sv_ple_nhist);
            st.sv_gdn = mg;
            st.sv_conv = mc;
            st.sv_ple_hist = mh;
            st.sv_ple_prev = mp;
            st.sv_ple_nhist = mnh;
            q4_mtp_state_load(e, st);
            e.qsa_selftest_restore();
        }
        const int bonus = q4_mtp_verify_argmax(e, st, j);
        if (selftest) {
            // Proof 3 / oracle: every emitted token (accepted draft row or the
            // bonus row) must match the plain stream, or the target margin at
            // that row must be a near tie.
            const int base_idx = (int)out.size();
            for (int r = 0; r <= j; r++) {
                const int tok_r = (r < j) ? cand[(size_t)r + 1] : bonus;
                const int idx = base_idx + r;
                if (idx >= (int)ref.size()) {
                    continue;
                }
                if (tok_r == ref[(size_t)idx]) {
                    st_row_ok++;
                } else {
                    st_row_bad++;
                    std::vector<float> lr((size_t)st.n_vocab);
                    mtp_verify_fetch_logits(e, st, r, lr.data());
                    int b1 = 0, b2 = -1;
                    for (int i = 1; i < st.n_vocab; i++) {
                        if (lr[(size_t)i] > lr[(size_t)b1]) {
                            b2 = b1;
                            b1 = i;
                        } else if (b2 < 0 || lr[(size_t)i] > lr[(size_t)b2]) {
                            b2 = i;
                        }
                    }
                    const float mg = (b2 >= 0) ? lr[(size_t)b1] - lr[(size_t)b2] : 1e9f;
                    if (mg > st_row_margin) {
                        st_row_margin = mg;
                    }
                    if (mg < 2.f) {
                        st_row_neartie++;
                    }
                    if (st_row_bad == 1) {
                        si::logf("[q4mtp] SELFTEST first diverging emitted token idx=%d: got %d want %d margin=%.3f\n", idx,
                                 tok_r, ref[(size_t)idx], mg);
                    }
                }
            }
        }
        // The next cycle's draft step 0 needs the trunk residual at pos+j.
        const auto s0 = std::chrono::steady_clock::now();
        if (chain_on) {
            const size_t bytes = (size_t)hc_dim * sizeof(float);
            auto ev0 = e.dev_queue(0).memcpy(st.h_prev_stage, e.q4x_.q4b_[0].res + (size_t)j * hc_dim, bytes);
            ev0.wait();
            // The graph replay does not inherit the queue's prior H2D copy as a
            // dependency (and the seed is read by the graph's first node), so
            // wait the seed copy: without it graph and direct launches diverge
            // at a near tie after ~300 tokens.
            auto ev1 = e.dev_queue(st.dev).memcpy(st.res, st.h_prev_stage, bytes);
            ev1.wait();
        } else {
            e.dev_queue(0).memcpy(rr.data(), e.q4x_.q4b_[0].res + (size_t)j * hc_dim, (size_t)hc_dim * sizeof(float)).wait();
            std::memcpy(hprev.data(), rr.data(), (size_t)hc_dim * sizeof(float));
        }
        const auto s1 = std::chrono::steady_clock::now();
        acc += j;
        cyc++;
        bool stop = false;
        for (int i = 1; i <= j && !stop; i++) {
            if ((int)out.size() >= g.max_tokens) {
                stop = true;
                break;
            }
            out.push_back(cand[(size_t)i]);
            emitted++;
            tgp.report((int)out.size(), false);
            if (e.is_eos(cand[(size_t)i]) || !cb(cand[(size_t)i])) {
                stop = true;
            }
        }
        pos += j + 1;
        tok = bonus;
        const auto cend = std::chrono::steady_clock::now();
        {
            const double md = tms(c0, c1), mv = tms(c1, c2), mr = tms(r0, r1), ms = tms(s0, s1);
            const double mc = tms(c0, cend);
            t_draft += md;
            t_verify += mv;
            t_roll += mr;
            t_resid += ms;
            t_cyc += mc;
            if (tstat && cyc % 8 == 0) {
                const int tok_after = (stop || (int)out.size() >= g.max_tokens) ? emitted : emitted + 1;
                si::logf("[q4mtp] cycles=%d tok=%d acc=%.2f draft=%.1f verify=%.1f roll=%.1f resid=%.1f cyc=%.1f ms | %.1f ms/token\n",
                         cyc, tok_after, (double)acc / cyc, md, mv, mr, ms, mc, mc / (double)(j + 1));
            }
        }
        if (stop || (int)out.size() >= g.max_tokens) {
            break;
        }
        out.push_back(tok);
        emitted++;
        tgp.report((int)out.size(), false);
        if (e.is_eos(tok) || !cb(tok)) {
            break;
        }
        // Adaptive k/fallback: judge on accepted drafts per cycle (deterministic
        // token behaviour, not wall-clock flakiness).  A k=4 cycle that accepts
        // only ~1.5 drafts pays the 5-row verify for no gain; k=2 halves draft
        // work and trims the verify to 3 rows at equal effective throughput
        // when acceptance is moderate.  Below the plain-decode break-even
        // acceptance the loop hands the rest of the request to plain decode
        // instead of limping at ~0.5x.
        if ((adapt_k || auto_fb) && !stop) {
            win_acc += j;
            win_cyc++;
            if (cyc >= warm_cycles && win_cyc >= win_cycles) {
                const double mean = (double)win_acc / (double)win_cyc;
                if (adapt_k) {
                    int nk = k_cur;
                    if (k_cur > 2 && mean < 1.5) {
                        nk = 2;
                    } else if (k_cur == 2 && mean < 0.75) {
                        nk = 1;
                    }
                    if (nk != k_cur) {
                        si::logf("[q4mtp] adaptive k %d -> %d at cycle=%d pos=%d (mean acc %.2f)\n", k_cur, nk,
                                 cyc, pos, mean);
                        k_cur = nk;
                    }
                }
                if (auto_fb) {
                    const double plain_ms = si::env::f32("PF_Q4_MTP_PLAIN_MS", 21.0f);
                    const double req = min_acc_env >= 0.0
                                               ? min_acc_env
                                               : std::max(0.45, (29.0 + 4.0 * (double)k_cur) / plain_ms - 1.0);
                    if (mean < req) {
                        si::logf("[q4mtp] adaptive fallback to plain decode at cycle=%d pos=%d (mean acc %.2f "
                                 "< %.2f)\n",
                                 cyc, pos, mean, req);
                        fallback_plain = true;
                    }
                }
                win_acc = 0;
                win_cyc = 0;
            }
        }
        if (fallback_plain) {
            break;
        }
    }
    if (fallback_plain && (int)out.size() < g.max_tokens && pos < e.max_seq) {
        const auto tf0 = std::chrono::steady_clock::now();
        int nfb = 0;
        while ((int)out.size() < g.max_tokens && pos < e.max_seq) {
            if (!e.ensure_block_headroom(blocks, pos, 1)) {
                break;
            }
            int32_t tk = tok, ps = pos, sl = 0;
            e.decode_batch(&tk, &ps, &sl, 1);
            pos++;
            int nt = e.fetch_greedy_argmax(0);
            if (nt < 0) {
                std::vector<float> lg = e.run_head();
                int a = 0;
                for (int z = 1; z < nv; z++) {
                    if (lg[(size_t)z] > lg[(size_t)a]) {
                        a = z;
                    }
                }
                nt = a;
            }
            out.push_back(nt);
            emitted++;
            nfb++;
            tgp.report((int)out.size(), false);
            if (e.is_eos(nt) || !cb(nt)) {
                break;
            }
            tok = nt;
        }
        if (tstat) {
            si::logf("[q4mtp] fallback plain tokens=%d %.1f ms\n", nfb,
                     tms(tf0, std::chrono::steady_clock::now()));
        }
    }
    if (tstat) {
        const double c = std::max(cyc, 1);
        const double total_ms = gen_ms(t_gen0, std::chrono::steady_clock::now());
        si::logf("[q4mtp] done cycles=%d emitted=%d mean_acc=%.2f draft=%.2f verify=%.2f roll=%.2f resid=%.2f cyc=%.2f ms/cycle roll_ms/cycle=%.2f (n_roll=%d)\n",
                 cyc, emitted, cyc ? (double)acc / cyc : 0.0, t_draft / c, t_verify / c, t_roll / c, t_resid / c,
                 t_cyc / c, t_roll / c, n_roll);
        si::logf("[q4mtp] breakdown: prompt=%d prefill=%.1f (fwd=%.1f cap=%.1f) head=%.1f init=%.1f stage=%.1f cycles=%.1f total=%.1f ms\n",
                 nprompt, t_prefill_ms, t_pre_fwd, t_pre_cap, t_runhead_ms, t_init_ms, t_stage_ms, t_cyc, total_ms);
    }
    tgp.report((int)out.size(), true);
    if (selftest) {
        const int n = (int)std::min(out.size(), ref.size());
        int sm = 0;
        int first = -1;
        for (int i = 0; i < n; i++) {
            if (out[(size_t)i] == ref[(size_t)i]) {
                sm++;
            } else if (first < 0) {
                first = i;
            }
        }
        si::logf("[q4mtp] selftest rows: ok=%ld bad=%ld (near-tie<2: %ld, max|margin|=%.2f) | stream %d/%d, first_diff=%d\n",
                 st_row_ok, st_row_bad, st_row_neartie, st_row_margin, sm, n, first);
    }
    return out;
    }
}

} // namespace si
