#include "log.h"

// qwen4exp routed-expert dispatch.
//
// The gate/up and down projections run against the layer's resident expert
// bank.  The per-layer policy is resolved once into a q4_moe_plan and the
// explicit q4_expert_ctx carries the pointers/dimensions the dispatch needs,
// so the forward walk reads as "resolve plan -> try kernels in priority order".
#include "engine.h"
#include "arch/qwen4exp/expert.h"
#include "backend/gpu/kernels/moe_tiled.h"
#include "common/env.h"
#include "device/device_profile.h"

#include <chrono>
#include <vector>

namespace si {

q4_moe_plan q4_resolve_moe_plan(bool dec, const moe_t & moe, const qwen4exp_state::q4_bank_t & bank,
                                const sycl::queue & qd) {
    q4_moe_plan p;
    p.dec = dec;
    p.gate_type = moe.gate_exps.type;
    p.up_type = moe.up_exps.type;
    p.down_type = moe.down_exps.type;
    p.q5_gate_up = p.gate_type == 13 && p.up_type == 13;
    if (bank.u4) {
        p.bank_kind = q4_moe_bank_kind::u4_full;
    } else if (bank.u4_slots) {
        p.bank_kind = q4_moe_bank_kind::u4_slots;
    }
    p.bank_cb4 = bank.cb4;
    p.bank_q5sb = bank.q5sb;
    // XMX/DPAS routed-expert path: per-queue env/profile default, and
    // hard-gated on the device actually having DPAS (Xe-LP cannot even
    // build the kernel).  Resolved once per layer so the inner gate/up
    // and down branches reuse it.  The sub-option envs keep their
    // existing defaults.
    static const bool no_grp = si::env::flag("PF_Q4_NOGRP");
    static const bool no_grp_down = si::env::flag("PF_Q4_NOGRP_DOWN");
    static const bool no_grp_up = si::env::flag("PF_Q4_NOGRP_UP");
    p.grp_off = no_grp || no_grp_down;
    p.grp_up_ok = !no_grp && !no_grp_up;
    p.dpas_cap = si::dev::has_dpas_for_queue(qd);
    p.dpas_on = p.dpas_cap && si::dev::profile_flag(qd, "PF_Q4_DPAS",
                                                     si::dev::for_queue(qd).moe.dpas_expert != 0);
    p.dpas_down = p.dpas_on;
    static const bool dpas_cb4 = si::env::i32("PF_Q4_DPAS_CB4", 1) != 0;
    static const bool dpas_guq5 = si::env::i32("PF_Q4_DPAS_GUQ5", 0) != 0;
    static const bool dpas_dn_on = si::env::i32("PF_Q4_DPAS_DN", 1) != 0;
    static const bool dpas_dnq5 = si::env::i32("PF_Q4_DPAS_DNQ5", 1) != 0;
    p.dpas_cb4 = dpas_cb4;
    p.dpas_guq5 = dpas_guq5;
    p.dpas_dn_on = dpas_dn_on;
    p.dpas_dnq5 = dpas_dnq5;
    // The panel repack is a per-layer property (bank->q5sb); PF_Q4_Q5SB=0
    // selects the raw Q5_1 kernel for the A/B in the same binary.
    // Default off (see the startup gate): the repack does not pay for
    // itself on this shape.
    static const bool q5sb_kernel = si::env::i32("PF_Q4_Q5SB", 0) != 0;
    p.q5sb_kernel = q5sb_kernel;
    // PF_Q4_U4_DECG is an A/B switch, not a capability: =1 forces the grouped
    // (prefill-shaped) u4 GEMM path for a decode instead of the M=1 fused
    // GEMV.  Default 0 uses the fused decode GEMV; the all-zero accumulator
    // that once made it look broken was the late qwen4exp bank's missing
    // A.gu/A.csr scratch (now allocated by moe_bank_scratch_alloc()).
    static const bool u4_decg = si::env::i32("PF_Q4_U4_DECG", 0) != 0;
    p.u4_decg = u4_decg;
    static const int xmx = si::env::i32("PF_Q4_XMX", 0);
    p.xmx = xmx;
    static const int xmx_tile = si::env::i32("PF_Q4_XMX_TILE", 0);
    p.xmx_tile = xmx_tile;
    static const bool tiled_dn = si::env::i32("PF_Q4_TILED_DN", 1) != 0;
    p.tiled_dn = tiled_dn;
    static const bool tiled_gu = si::env::i32("PF_MOE_TILED_GU", 1) != 0;
    p.tiled_gu = tiled_gu;
    return p;
}

// Xe2 XMX: int8 DPAS expert gate/up host preparation and launch.  The
// launcher's tile table is built on the host from the device CSR arrays, so
// this drains the queue, downloads nact/active/off into vectors and launches
// the fused-u4 DPAS kernel (see moe_dpas.cpp).
static bool q4_dpas_gate_up_dispatch(const q4_expert_ctx & c, const uint8_t * ubank, size_t gp, bool cb4) {
    sycl::queue & qd = *c.q;
    const int il = c.il;
    const int np = c.np;
    const int k = c.k;
    const int n_embd = c.n_embd;
    const int n_ff_exp = c.n_ff_exp;
    const int n_expert = c.n_expert;
    const auto & A = c.A;
    (void)n_expert;
    // Xe2 XMX: int8 DPAS expert gate/up with Q4
    // per-32-group dequant in the epilogue (moe_dpas.cpp).
    // The launcher owns the CSR-order activation buffers
    // and the padded gu buffer, and runs the silu scatter
    // into A.h (pair-id rows).
    int32_t nact_h = 0;
    qd.wait();
    qd.memcpy(&nact_h, A.nact, sizeof(int32_t));
    std::vector<int32_t> actv((size_t)(nact_h > 0 ? nact_h : 0));
    std::vector<int32_t> offv((size_t)n_expert + 1, 0);
    if (nact_h > 0) {
        qd.memcpy(actv.data(), A.active, (size_t)nact_h * sizeof(int32_t));
        qd.memcpy(offv.data(), A.off, ((size_t)n_expert + 1) * sizeof(int32_t));
    }
    qd.wait();
    bool dp_launched = false;
    if (nact_h > 0) {
        if (!cb4) {
            dp_launched = moe_dpas_gate_up_layer_launch(
                qd, ubank, gp, actv.data(), offv.data(), nact_h, A.pair, A.xq,
                A.asa, A.xs, A.h, n_ff_exp, np + 512, n_embd, n_ff_exp, np, k);
        } else {
            dp_launched = moe_dpas_gate_up_cb4_layer_launch(
                qd, ubank, gp, actv.data(), offv.data(), nact_h, A.pair, A.xq,
                A.asa, A.xs, A.h, n_ff_exp, np + 512, n_embd, n_ff_exp, np, k);
        }
    }
    if (dp_launched) {
        if (si::env::flag("PF_Q4_DPAS_TIME")) {
            const auto t0 = std::chrono::steady_clock::now();
            qd.wait();
            const double ms =
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0)
                    .count();
            si::logf("[dpas] time il=%d nact=%d np=%d ms=%.2f\n", il, nact_h, np, ms);
        }
    }
    return dp_launched;
}

void engine::q4_moe_gate_up(const q4_expert_ctx & c, const q4_moe_plan & p, const int32_t * smap,
                            bool * h_quantized, bool * h_in_csr) {
    if (h_quantized) {
        *h_quantized = false;
    }
    if (h_in_csr) {
        *h_in_csr = false;
    }
    static const bool fuse_siluq = si::env::i32("PF_Q4_FUSE_SILUQ", 1) != 0;
    // All-in-one decode routed gate/up + silu + quantize.  Measured on 2x A770:
    // the fused kernel is 36.7 us/layer vs 38.7 us/layer for the two-kernel
    // sequence (and 39.0 us with the old unstaged GEMV) at the 35B decode shape,
    // bit-identical token stream; PF_Q4_FUSE_GUQ=0 restores the old path.
    static const bool fuse_guq = si::env::i32("PF_Q4_FUSE_GUQ", 1) != 0;
    static const bool q5_fuse = si::env::i32("PF_Q4_FUSE_GUQ5", 1) != 0;
    sycl::queue & qd = *c.q;
    const int il = c.il;
    const int dev = c.dev;
    const int np = c.np;
    const int n_tok = c.n_tok;
    const int k = c.k;
    const int n_act = c.n_act;
    const int n_embd = c.n_embd;
    const int n_ff_exp = c.n_ff_exp;
    const int n_expert = c.n_expert;
    const bool dec = p.dec;
    const qwen4exp_state::q4_bank_t * bank = c.bank;
    const auto & A = c.A;
    // A fused gate/up+silu+quant launch writes only the quantized hidden tile
    // (in the disjoint CSR activation buffer); the down projections that run
    // off it never read the f32 A.h.  Keep A.h only when a fallback path can
    // consume it (grp_off / a down dtype the grouped or tail kernel declines)
    // or the host diagnostic reads it.
    const bool dn32 = (n_ff_exp % 32) == 0;
    const bool dn256 = (n_ff_exp % 256) == 0 && (n_embd % 32) == 0;
    const bool down_quant_only =
            !p.grp_off && ((p.down_type == 7 && dn32) || (p.down_type == 8 && dn32) ||
                           ((p.down_type == 12 || p.down_type == 13 || p.down_type == 14) && dn256));
    const bool keep_h = si::env::str("PF_Q4_FFCMP") || si::env::flag("PF_Q4_FFCMP_H") || !down_quant_only;
    float * const guq_h = keep_h ? A.h : nullptr;
    bool ok = false;
    bool used_fused_guq = false;
    const bool gu_time = si::env::flag("PF_Q4_GU_TIME");
    auto gu_t0 = std::chrono::steady_clock::now();
    if (si::env::flag("PF_Q4_DPAS_DBG")) {
        si::logf("[dpas] gu il=%d dec=%d u4=%d cb4=%d slots=%d np=%d n_tok=%d\n", il, (int)dec,
                 (int)(p.bank_kind == q4_moe_bank_kind::u4_full), (int)p.bank_cb4, (int)(p.bank_kind == q4_moe_bank_kind::u4_slots), np, n_tok);
    }
    // u4-banked layer: gate/up come from the fused u4 bank, read by
    // the grouped u4 GEMM ~5x faster than the raw grouped dp4a at
    // this density (1.35 vs 7.0 ms/layer, 2048x512 Q4_K, 256
    // experts, measured).  The bank is at the layer's weight_maps_
    // slot; gate into A.h, up reads it back and writes silu*up in
    // place.  Decode uses the same GEMM (the path is size-agnostic).
    if ((p.bank_kind == q4_moe_bank_kind::u4_full)) {
        const uint8_t * ubank = (const uint8_t *)wptr(dev, c.moe->gate_exps.data);
        const size_t gp = moe_u4_gplane_[(size_t)il];
        if (ubank && gp) {
            // The fused-GEMV decode path produced all zeros because A.gu
            // was never allocated (the bank scratch was sized before the
            // late qwen4exp u4 bank build); moe_u4_setup_all() now allocates
            // it, and the path matches the grouped kernel (FFCMP cos 0.99994
            // at il 5) for ~10% faster decode.  =1 restores the grouped A/B.
            if (dec && !p.u4_decg) {
                // Decode: the M=1 fused GEMV (one launch over the
                // [2N] bank) beats the BM=32-padded GEMM, then a
                // silu combine.  A.id's per-pair expert id addresses
                // the bank inside the kernel.
                bool fused_guq = false;
                if (fuse_guq && fuse_siluq && A.csr_xq && A.csr_asa && A.csr_xs) {
                    // Fused gate/up + silu + quantize.  The quantized hidden tile
                    // goes to the disjoint CSR activation buffer so the still-
                    // reading activation tile in A.xq cannot race it; the down
                    // dispatch receives those pointers through the forward's
                    // h_in_csr flag.
                    // MTP verify: launch the same per-pair kernel in the
                    // router's CSR pair order (column block outer) so the
                    // pairs of one expert and block run on adjacent
                    // work-groups and share the weight block in L2/L1.
                    // Identical arithmetic per pair (bit-exact); the
                    // PF_Q4_VERIFY_GU_ORD=0 A/B restores token-major order.
                    const bool gu_ord = dec && np > k && A.pair
                                        && si::dev::profile_flag(qd, "PF_Q4_VERIFY_GU_ORD",
                                                                 si::dev::for_queue(qd).moe.vfy_gu_ord != 0);
                    if (gu_ord
                        && moe_u4_gateup_siluq_ord_launch(qd, ubank, gp, nullptr, c.ids_out, A.pair, np, A.xq,
                                                          A.asa, A.xs, n_embd, n_ff_exp, A.csr_xq, A.csr_asa,
                                                          A.csr_xs, guq_h, n_ff_exp, k, p.bank_cb4)) {
                        fused_guq = true;
                    } else if (p.bank_cb4) {
                        fused_guq = moe_cb4_gateup_siluq_launch(
                            qd, ubank, gp, nullptr, c.ids_out, np, A.xq, A.asa, A.xs, n_embd, n_ff_exp,
                            A.csr_xq, A.csr_asa, A.csr_xs, guq_h, n_ff_exp, k);
                    } else {
                        fused_guq = moe_u4_gateup_siluq_launch(
                            qd, ubank, gp, nullptr, c.ids_out, np, A.xq, A.asa, A.xs, n_embd, n_ff_exp,
                            A.csr_xq, A.csr_asa, A.csr_xs, guq_h, n_ff_exp, k);
                    }
                }
                if (fused_guq) {
                    used_fused_guq = true;
                    if (h_quantized) {
                        *h_quantized = true;
                    }
                    if (h_in_csr) {
                        *h_in_csr = true;
                    }
                } else {
                    if (p.bank_cb4) {
                        moe_cb4_gemv_launch(qd, ubank, gp, nullptr, c.ids_out, np, A.xq, A.asa, A.xs, n_embd,
                                            2 * n_ff_exp, A.gu, 2 * n_ff_exp, nullptr, k);
                    } else {
                        // Identity addressing: the fused u4 gate/up bank is one
                        // plane PER EXPERT (sized 2*pl*E), unlike the down plane,
                        // which goes through the hot bank's slot map.
                        moe_u4_gemv_launch(qd, ubank, gp, nullptr, c.ids_out, np, A.xq, A.asa, A.xs, n_embd,
                                           2 * n_ff_exp, A.gu, 2 * n_ff_exp, nullptr, k);
                    }
                    if (fuse_siluq) {
                        moe_silu_quant_fused_launch(qd, A.gu, np, n_ff_exp, A.h, n_ff_exp, A.xq, A.asa, A.xs);
                        if (h_quantized) {
                            *h_quantized = true;
                        }
                    } else {
                        moe_u4_silu_fused_launch(qd, A.gu, np, n_ff_exp, A.h, n_ff_exp);
                    }
                }
                ok = true;
            } else {
                // Batched u4 gate/up: one oneDNN batched [B][M] u4 matmul (plus
                // the f16 offset correction) over all experts instead of 256
                // per-expert calls.  The bank is [2N][K/2] + [ng][2N] step/off
                // per expert; rows are padded to M (64 for <=1024 tokens, 128
                // for <=2048, 256 above) and packed/scattered on device.  A
                // layer whose routing has an expert with more than M pairs
                // falls back to the grouped DP4A path for that layer.
                static const bool batch_u4 = si::env::i32("PF_MOE_BATCH_U4", 0) != 0;
                if (!ok && batch_u4 && !p.bank_cb4 && !dec && A.h && A.xq && A.asa && A.xs && A.off && A.pair
                    && n_expert > 0 && n_tok > 0 && n_tok <= kMaxB * kMaxT) {
                    dnnl_gemm * DB = dnnl_for(dev);
                    if (DB) {
                        const int M = n_tok <= 1024 ? 64 : (n_tok <= 2048 ? 128 : 256);
                        qd.wait();
                        std::vector<int32_t> offv((size_t)n_expert + 1, 0);
                        qd.memcpy(offv.data(), A.off, (size_t)(n_expert + 1) * sizeof(int32_t));
                        qd.wait();
                        bool sane = offv[(size_t)n_expert] <= np;
                        int maxpe = 0;
                        for (int e = 0; e < n_expert && sane; e++) {
                            const int pe = offv[(size_t)e + 1] - offv[(size_t)e];
                            if (pe > maxpe) maxpe = pe;
                            if (pe < 0) sane = false;
                        }
                        if (sane) {
                            dnnl_gemm::u4_batch_bufs bb;
                            const bool scok = DB->u4_batch_scratch(n_expert, M, n_embd, 2 * n_ff_exp, bb);
                            const bool pk = scok && moe_batch_pack_launch(qd, ubank, gp, A.xq, A.asa, A.xs, A.off,
                                                                         A.pair, n_expert, k, n_embd, n_ff_exp, M,
                                                                         bb.src, bb.ssc, bb.xsr, bb.wsc, bb.woff);
                            const bool gm = pk && DB->gemm_w4_batch(ubank, gp, bb);
                            if (gm) {
                                moe_batch_scatter_launch(qd, bb.dst, A.off, A.pair, n_expert, M, n_ff_exp, A.h,
                                                         n_ff_exp);
                                // Skewed routing (a few hot experts): the first M pairs of every expert
                                // are in the batched call; any overflow pairs run through the
                                // per-expert oneDNN u4 GEMM in 32/64/128/256-row buckets (efficient at
                                // large M, few calls; no weight copy).
                                bool over_ok = true;
                                int n_hot = 0, n_over = 0;
                                for (int e = 0; e < n_expert && over_ok; e++) {
                                    const int pe = offv[(size_t)e + 1] - offv[(size_t)e];
                                    const int rem = pe - M;
                                    if (rem <= 0) {
                                        continue;
                                    }
                                    n_hot++;
                                    n_over += rem;
                                    const uint8_t * eb = ubank + (size_t)e * gp;
                                    for (int c = 0; c < rem && over_ok;) {
                                        const int rrem = rem - c;
                                        const int chunk = rrem > 256 ? 256 : rrem;
                                        const int Mt = chunk <= 32 ? 32 : (chunk <= 64 ? 64 : (chunk <= 128 ? 128 : 256));
                                        const int p0 = offv[(size_t)e] + M + c;
                                        act_view v = DB->quantize_gathered(A.xq, A.asa, A.xs, A.pair, p0, chunk, k,
                                                                           Mt, n_embd);
                                        if (!v.valid()
                                            || !DB->gemm_w4(v, eb, nullptr, 1.0f, Mt, n_embd, A.gu,
                                                            2 * n_ff_exp)) {
                                            over_ok = false;
                                            break;
                                        }
                                        moe_u4_silu_fused_scatter_launch(qd, A.gu, A.pair + p0, chunk,
                                                                         n_ff_exp, A.h, n_ff_exp);
                                        c += chunk;
                                    }
                                }
                                if (over_ok) {
                                    ok = true;
                                }
                                if (si::env::flag("PF_MOE_BATCH_DBG")) {
                                    si::logf("[moe_batch] il=%d dev=%d M=%d np=%d maxpe=%d hot=%d over=%d ok=%d gp=%zu\n",
                                             il, dev, M, np, maxpe, n_hot, n_over, (int)ok, gp);
                                }
                            } else if (si::env::flag("PF_MOE_BATCH_DBG")) {
                                si::logf("[moe_batch] il=%d dev=%d M=%d np=%d maxpe=%d sc=%d pk=%d gm=%d\n", il,
                                         dev, M, np, maxpe, (int)scok, (int)pk, (int)gm);
                            }
                        }
                    }
                }
                if (si::env::flag("PF_Q4_DPAS_DBG") && (p.bank_kind == q4_moe_bank_kind::u4_full) && !dec) {
                    si::logf("[dpas] cond il=%d cb4=%d on=%d xq=%d asa=%d xs=%d h=%d\n", il,
                             (int)p.bank_cb4, (int)p.dpas_on, A.xq != nullptr, A.asa != nullptr,
                             A.xs != nullptr, A.h != nullptr);
                }
                if (!ok && p.dpas_on && !p.dec && (!p.bank_cb4 || p.dpas_cb4) && A.xq && A.asa && A.xs &&
                    A.h) {
                    if (q4_dpas_gate_up_dispatch(c, ubank, gp, p.bank_cb4)) {
                        ok = true;
                    }
                }
                if (si::env::flag("PF_Q4_XMX_DBG")) {
                    si::logf("[xmx] branch il=%d dec=%d cb4=%d xmx=%d\n", il, (int)dec, (int)p.bank_cb4,
                             p.xmx);
                }
                if (!ok && p.xmx == 2 && !dec && !p.bank_cb4) {
                    // Reuse the engine's tested oneDNN u4 expert path
                    // (moe_gate_up_u4), feeding it forward's quantized
                    // input b.mixed via d_xnorm.
                    d_xnorm = (float *)c.mixed;
                    if (moe_gate_up_u4(dev, il, *c.moe, n_tok, np, 2)) {
                        ok = true;
                    }
                }
                dnnl_gemm *DX = (!ok && p.xmx == 1 && !dec && !p.bank_cb4 && A.gu && A.xq && A.asa && A.xs)
                                    ? dnnl_for(dev)
                                    : nullptr;
                if (!ok && p.xmx == 3 && !dec && !p.bank_cb4 && A.gu && A.csr_xq && A.csr_asa && A.csr_xs &&
                    A.csr_corr) {
                    // XMX CSR: one gather per layer, each expert's pairs
                    // bind straight into oneDNN (gemm_w4_csr), no per-tile
                    // gather/scatter.  Then silu over the CSR rows.
                    dnnl_gemm *D3 = dnnl_for(dev);
                    if (D3) {
                        const int ng = n_embd / 32;
                        moe_csr_gather_i8_launch(qd, A.xq, A.asa, A.xs, A.pair, np, k, n_embd,
                                                 A.csr_xq, A.csr_asa, A.csr_xs, A.csr_corr);
                        int32_t nact_h = 0;
                        qd.wait();
                        qd.memcpy(&nact_h, A.nact, sizeof(int32_t));
                        std::vector<int32_t> actv((size_t)(nact_h > 0 ? nact_h : 0));
                        std::vector<int32_t> offv((size_t)n_expert + 1, 0);
                        if (nact_h > 0) {
                            qd.memcpy(actv.data(), A.active, (size_t)nact_h * sizeof(int32_t));
                            qd.memcpy(offv.data(), A.off, ((size_t)n_expert + 1) * sizeof(int32_t));
                        }
                        qd.wait();
                        const int Mt = p.xmx_tile > 0 ? p.xmx_tile : 32;
                        bool all_ok = nact_h > 0;
                        for (int ia = 0; ia < nact_h && all_ok; ia++) {
                            const int e = actv[(size_t)ia];
                            const int p0 = offv[(size_t)e];
                            const int pe = offv[(size_t)e + 1] - p0;
                            for (int c = 0; c < pe; c += Mt) {
                                if (!D3->gemm_w4_csr(
                                        ubank + (size_t)e * gp,
                                        A.csr_xq + (size_t)(p0 + c) * (size_t)n_embd,
                                        A.csr_asa + (size_t)(p0 + c) * (size_t)ng,
                                        A.csr_xs + (size_t)(p0 + c) * (size_t)ng,
                                        A.csr_corr + (size_t)(p0 + c) * (size_t)ng, Mt, n_embd,
                                        A.gu + (size_t)(p0 + c) * (size_t)(2 * n_ff_exp),
                                        2 * n_ff_exp)) {
                                    all_ok = false;
                                    break;
                                }
                            }
                        }
                        if (all_ok) {
                            moe_u4_silu_fused_launch(qd, A.gu, np, n_ff_exp, A.h, n_ff_exp);
                            ok = true;
                        }
                    }
                }
                if (DX) {
                    // XMX: per-expert oneDNN u4 GEMM, non-CSR tile
                    // gather (mirrors moe_gate_up_u4's !csr path:
                    // quantize_gathered -> gemm_w4 -> scatter silu).
                    // A.xq is already the quantized b.mixed.
                    if (si::env::flag("PF_Q4_XMX_DBG")) {
                        si::logf("[xmx] enter il=%d dev=%d np=%d k=%d\n", il, dev, np, k);
                    }
                    int32_t nact_h = 0;
                    qd.wait();
                    if (si::env::flag("PF_Q4_XMX_DBG")) {
                        si::logf("[xmx] waited1 il=%d\n", il);
                    }
                    qd.memcpy(&nact_h, A.nact, sizeof(int32_t));
                    if (si::env::flag("PF_Q4_XMX_DBG")) {
                        si::logf("[xmx] nact_h=%d il=%d\n", nact_h, il);
                    }
                    std::vector<int32_t> actv((size_t)(nact_h > 0 ? nact_h : 0));
                    std::vector<int32_t> offv((size_t)n_expert + 1, 0);
                    if (nact_h > 0) {
                        qd.memcpy(actv.data(), A.active, (size_t)nact_h * sizeof(int32_t));
                        qd.memcpy(offv.data(), A.off, ((size_t)n_expert + 1) * sizeof(int32_t));
                    }
                    qd.wait();
                    if (si::env::flag("PF_Q4_XMX_DBG")) {
                        long sum = 0;
                        for (int ia = 0; ia < nact_h; ia++) sum += offv[(size_t)actv[(size_t)ia] + 1] - offv[(size_t)actv[(size_t)ia]];
                        si::logf("[xmx] il=%d dev=%d nact=%d np=%d sumpe=%ld\n", il, dev, nact_h, np, sum);
                    }
                    const int Mt = p.xmx_tile > 0 ? p.xmx_tile : 32;
                    bool all_ok = nact_h > 0;
                    for (int ia = 0; ia < nact_h && all_ok; ia++) {
                        const int e = actv[(size_t)ia];
                        const int p0 = offv[(size_t)e];
                        const int pe = offv[(size_t)e + 1] - p0;
                        for (int c = 0; c < pe; c += Mt) {
                            const int n = (pe - c) < Mt ? (pe - c) : Mt;
                            static long xmx_tiles = 0;
                            if (si::env::flag("PF_Q4_XMX_DBG") && (xmx_tiles % 200) == 0) {
                                si::logf("[xmx] tile %ld il=%d e=%d p0=%d n=%d\n", xmx_tiles, il, e,
                                         p0 + c, n);
                            }
                            act_view v = DX->quantize_gathered(A.xq, A.asa, A.xs, A.pair, p0 + c, n, k,
                                                               Mt, n_embd);
                            if (!v.valid() ||
                                !DX->gemm_w4(v, ubank + (size_t)e * gp, nullptr, 1.0f, Mt, n_embd, A.gu,
                                             2 * n_ff_exp)) {
                                all_ok = false;
                                break;
                            }
                            moe_u4_silu_fused_scatter_launch(qd, A.gu, A.pair + (p0 + c), n,
                                                             n_ff_exp, A.h, n_ff_exp);
                            xmx_tiles++;
                        }
                    }
                    if (all_ok) {
                        ok = true;
                    }
                }
                const bool u4_fuse_on = !dec &&
                    si::dev::profile_flag(qd, "PF_MOE_U4_FUSE", si::dev::for_queue(qd).moe.u4_fuse != 0);
                if (!ok && u4_fuse_on &&
                    moe_grp_u4_fused_launch(qd, ubank, gp, A.off, A.pair, A.active, A.nact, n_act, A.xq,
                                            A.asa, A.xs, A.h, n_ff_exp, n_embd, n_ff_exp, k, p.bank_cb4,
                                            nullptr)) {
                    ok = true;
                }
                if (ok) {
                    // handled by the oneDNN XMX loop above or the fused u4 launch
                } else if (p.bank_cb4) {
                    ok = moe_grp_cb4_launch(qd, ubank, gp, A.off, A.pair, A.active, A.nact, n_act, A.xq,
                                            A.asa, A.xs, A.h, n_ff_exp, n_embd, n_ff_exp, k, nullptr);
                    if (ok) {
                        ok = moe_grp_cb4_launch(qd, ubank, gp, A.off, A.pair, A.active, A.nact, n_act,
                                                A.xq, A.asa, A.xs, A.h, n_ff_exp, n_embd, n_ff_exp,
                                                k, A.h, 1);
                    }
                } else {
                    ok = moe_grp_u4_launch(qd, ubank, gp, A.off, A.pair, A.active, A.nact, n_act, A.xq,
                                           A.asa, A.xs, A.h, n_ff_exp, n_embd, n_ff_exp, k, nullptr);
                    if (ok) {
                        ok = moe_grp_u4_launch(qd, ubank, gp, A.off, A.pair, A.active, A.nact, n_act,
                                               A.xq, A.asa, A.xs, A.h, n_ff_exp, n_embd, n_ff_exp,
                                               k, A.h, 1);
                    }
                }
            }
        }
    } else if ((p.bank_kind == q4_moe_bank_kind::u4_slots)) {
        // On-demand u4 slot bank: same fused layout as the
        // full-resident bank, but addressed by the LRU slot map
        // (`smap`) instead of the expert id.
        const uint8_t * ub = (const uint8_t *)bank->g;
        const size_t gp = bank->sg;
        if (ub && gp) {
            if (dec) {
                bool fused_guq = false;
                if (fuse_guq && fuse_siluq && A.csr_xq && A.csr_asa && A.csr_xs) {
                    const bool gu_ord = dec && np > k && A.pair
                                        && si::dev::profile_flag(qd, "PF_Q4_VERIFY_GU_ORD",
                                                                 si::dev::for_queue(qd).moe.vfy_gu_ord != 0);
                    if (gu_ord
                        && moe_u4_gateup_siluq_ord_launch(qd, ub, gp, smap, c.ids_out, A.pair, np, A.xq, A.asa,
                                                          A.xs, n_embd, n_ff_exp, A.csr_xq, A.csr_asa, A.csr_xs,
                                                          guq_h, n_ff_exp, k, p.bank_cb4)) {
                        fused_guq = true;
                    } else if (p.bank_cb4) {
                        // Same id source as the non-cb4 sibling: ids_out is the
                        // pinned host buffer the router wrote when PF_Q4_IDS_HOST
                        // is on (default), and A.ids is stale there.
                        fused_guq = moe_cb4_gateup_siluq_launch(
                            qd, ub, gp, smap, c.ids_out, np, A.xq, A.asa, A.xs, n_embd, n_ff_exp, A.csr_xq,
                            A.csr_asa, A.csr_xs, guq_h, n_ff_exp, k);
                    } else {
                        fused_guq = moe_u4_gateup_siluq_launch(
                            qd, ub, gp, smap, c.ids_out, np, A.xq, A.asa, A.xs, n_embd, n_ff_exp, A.csr_xq,
                            A.csr_asa, A.csr_xs, guq_h, n_ff_exp, k);
                    }
                }
                if (fused_guq) {
                    used_fused_guq = true;
                    if (h_quantized) {
                        *h_quantized = true;
                    }
                    if (h_in_csr) {
                        *h_in_csr = true;
                    }
                } else {
                    if (p.bank_cb4) {
                        moe_cb4_gemv_launch(qd, ub, gp, smap, c.ids_out, np, A.xq, A.asa, A.xs, n_embd,
                                            2 * n_ff_exp, A.gu, 2 * n_ff_exp, nullptr, k);
                    } else {
                        moe_u4_gemv_launch(qd, ub, gp, smap, c.ids_out, np, A.xq, A.asa, A.xs, n_embd,
                                           2 * n_ff_exp, A.gu, 2 * n_ff_exp, nullptr, k);
                    }
                    if (fuse_siluq) {
                        moe_silu_quant_fused_launch(qd, A.gu, np, n_ff_exp, A.h, n_ff_exp, A.xq, A.asa, A.xs);
                        if (h_quantized) {
                            *h_quantized = true;
                        }
                    } else {
                        moe_u4_silu_fused_launch(qd, A.gu, np, n_ff_exp, A.h, n_ff_exp);
                    }
                }
                ok = true;
            } else {
                if (p.bank_cb4) {
                    ok = moe_grp_cb4_launch(qd, ub, gp, A.off, A.pair, A.active, A.nact, n_act, A.xq,
                                            A.asa, A.xs, A.h, n_ff_exp, n_embd, n_ff_exp, k, nullptr,
                                            0, false, smap);
                    if (ok) {
                        ok = moe_grp_cb4_launch(qd, ub, gp, A.off, A.pair, A.active, A.nact, n_act,
                                                A.xq, A.asa, A.xs, A.h, n_ff_exp, n_embd, n_ff_exp,
                                                k, A.h, 1, false, smap);
                    }
                } else {
                    ok = moe_grp_u4_launch(qd, ub, gp, A.off, A.pair, A.active, A.nact, n_act, A.xq,
                                           A.asa, A.xs, A.h, n_ff_exp, n_embd, n_ff_exp, k, nullptr,
                                           0, false, smap);
                    if (ok) {
                        ok = moe_grp_u4_launch(qd, ub, gp, A.off, A.pair, A.active, A.nact, n_act,
                                               A.xq, A.asa, A.xs, A.h, n_ff_exp, n_embd, n_ff_exp,
                                               k, A.h, 1, false, smap);
                    }
                }
            }
        }
    }
    // Raw Q4_K gate/up: prefill reads the raw 144-byte superblocks with int8
    // DPAS directly.  Keeping the raw bank is what preserves the fast raw decode
    // bank, unlike the fused-u4 DPAS path which needs the u4 repack.  Decode
    // keeps its raw grouped path.
    if (!ok && !dec && p.bank_kind == q4_moe_bank_kind::raw && p.dpas_on &&
        p.gate_type == 12 && p.up_type == 12 && A.xq && A.asa && A.h) {
        ok = moe_dpas_gate_up_q4_layer_launch(qd, bank->g, bank->sg, bank->u, bank->su, smap,
                                              A.off, A.pair, A.active, A.nact, n_act, A.xq, A.asa,
                                              A.h, n_ff_exp, n_embd, n_ff_exp, np, k);
    }
    // Raw IQ4_XS gate/up: layers 0-7 store the signed IQ4_XS codebook, so
    // prefill expands the 136-byte blocks through the LUT into int8 DPAS B
    // tiles on the raw bank (keeping the raw decode bank).
    if (!ok && !dec && p.bank_kind == q4_moe_bank_kind::raw && p.dpas_on &&
        p.gate_type == 23 && p.up_type == 23 && A.xq && A.asa && A.h) {
        ok = moe_dpas_gate_up_iq4xs_layer_launch(qd, bank->g, bank->sg, bank->u, bank->su, smap,
                                                 A.off, A.pair, A.active, A.nact, n_act, A.xq,
                                                 A.asa, A.h, n_ff_exp, n_embd, n_ff_exp, np, k);
    }
    // Q5_K gate/up: the tiled BM-row GEMM reads the raw Q5_K plane
    // directly (no repack, no extra VRAM) and is ~23% faster than
    // the raw grouped dp4a.  Prefill only (the tiled kernel is a
    // mode-2 shape); decode keeps the grouped kernel.
    if (!ok && !dec && p.q5_gate_up && p.dpas_on &&
        p.dpas_guq5 && A.xq && A.asa && A.h) {
        ok = moe_dpas_gate_up_q5_layer_launch(qd, bank->g, bank->sg, bank->u, bank->su, smap,
                                              A.off, A.pair, A.active, A.nact, n_act, A.xq, A.asa,
                                              A.h, n_ff_exp, n_embd, n_ff_exp, np, k);
    }
    if (!ok && !dec && p.q5_gate_up &&
        moe_tiled_supported(n_embd, n_ff_exp, 13)) {
        const bool q5dp4a = si::dev::profile_flag(qd, "PF_MOE_Q5_DP4A",
                                                   si::dev::for_queue(qd).moe.q5_dp4a != 0);
        if (p.tiled_gu && q5dp4a && A.xs &&
            moe_q5_dp4a_launch(qd, bank->g, bank->sg, smap, A.off, A.pair, A.active, A.nact, n_act,
                               A.xq, A.asa, A.xs, A.h, n_ff_exp, n_embd, n_ff_exp, k, nullptr, 0) &&
            moe_q5_dp4a_launch(qd, bank->u, bank->su, smap, A.off, A.pair, A.active, A.nact, n_act,
                               A.xq, A.asa, A.xs, A.h, n_ff_exp, n_embd, n_ff_exp, k, A.h, 0)) {
            ok = true;
        } else if (p.tiled_gu && moe_tiled_gemm_launch(qd, bank->g, bank->sg, smap, A.off, A.pair,
                                                       A.active, A.nact, n_act, A.xq, A.asa, A.h,
                                                       n_ff_exp, n_embd, n_ff_exp, k, 13, nullptr, np)) {
            ok = moe_tiled_gemm_launch(qd, bank->u, bank->su, smap, A.off, A.pair, A.active, A.nact,
                                       n_act, A.xq, A.asa, A.h, n_ff_exp, n_embd, n_ff_exp, k, 13,
                                       A.h, np);
        }
    }
    // Raw Q5_K decode gate/up + silu + quantize in one grouped launch: the same
    // flat/looped grouped kernel and bit-identical reduction, with the
    // per-32-group activation quantizer folded into its epilogue (it used to
    // write A.h and launch moe_actq_launch for the down's xq/asa/xs).  The
    // quantized hidden tile goes to the disjoint CSR buffer, like the fused u4
    // decode path.
    if (!ok && dec && p.q5_gate_up && q5_fuse && fuse_guq && fuse_siluq && bank->g && bank->u &&
        A.csr_xq && A.csr_asa && A.csr_xs && A.xq && A.asa && A.xs && A.off && A.pair && A.active &&
        A.nact) {
        if (moe_grp_gate_up_q5_siluq_launch(qd, bank->g, bank->u, smap, bank->sg, bank->su, A.off, A.pair,
                                            A.active, A.nact, n_act, n_expert, np, A.xq, A.asa, A.xs,
                                            A.csr_xq, A.csr_asa, A.csr_xs, guq_h, n_embd, n_ff_exp, k,
                                            13, 13, dec)) {
            ok = true;
            used_fused_guq = true;
            if (h_quantized) {
                *h_quantized = true;
            }
            if (h_in_csr) {
                *h_in_csr = true;
            }
        }
    }
    if (!ok && p.grp_up_ok) {
        ok = moe_grp_gate_up_launch(qd, bank->g, bank->u, smap, bank->sg, bank->su, A.off, A.pair,
                                    A.active, A.nact, n_act, n_expert, np, A.xq, A.asa, A.xs, A.h,
                                    n_ff_exp, n_embd, n_ff_exp, k, p.gate_type,
                                    p.up_type, dec);
    }
    if (!ok) {
        moe_gate_up_launch(qd, bank->g, bank->u, smap, bank->sg, bank->su, A.off, A.pair, A.active,
                           A.nact, n_act, c.mixed, n_embd, A.h, n_ff_exp, n_embd, n_ff_exp, k,
                           p.gate_type, p.up_type);
    }
    if (gu_time) {
        qd.wait();
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - gu_t0)
                              .count();
        si::logf("[gu] il=%d dec=%d ms=%.2f u4=%d cb4=%d q5=%d fused=%d ok=%d\n", il, (int)dec, ms,
                 (int)(p.bank_kind == q4_moe_bank_kind::u4_full), (int)p.bank_cb4, (int)p.q5_gate_up,
                 (int)used_fused_guq, (int)ok);
    }
}

bool engine::q4_moe_down(const q4_expert_ctx & c, const q4_moe_plan & p, const int32_t * smap) {
    sycl::queue & qd = *c.q;
    const int il = c.il;
    const int dev = c.dev;
    const int np = c.np;
    const int n_tok = c.n_tok;
    const int k = c.k;
    const int n_act = c.n_act;
    const int n_embd = c.n_embd;
    const int n_ff_exp = c.n_ff_exp;
    const int n_expert = c.n_expert;
    const bool dec = p.dec;
    const qwen4exp_state::q4_bank_t * bank = c.bank;
    const auto & A = c.A;
    (void)il;
    (void)dev;
    (void)n_tok;
    (void)k;
    (void)n_expert;
    if (c.fuse_tail && dec && c.wts && c.shared && c.sgate_pre && c.block_out) {
        bool called = false;
        if (p.down_type == 7 && !p.grp_off) {
            const bool q5sb = p.q5sb_kernel && p.bank_q5sb;
            called = moe_grp_down_tail_launch(qd, bank->d, smap, bank->sd, A.off, A.pair, A.active, A.nact,
                                              n_act, n_expert, np, A.xq, A.asa, A.xs, c.wts, c.shared,
                                              c.sgate_pre, c.block_out, n_embd, n_ff_exp, k, 7, q5sb, c.pos);
        } else if (p.down_type == 8 && !p.grp_off) {
            called = moe_grp_down_tail_launch(qd, bank->d, smap, bank->sd, A.off, A.pair, A.active, A.nact,
                                              n_act, n_expert, np, A.xq, A.asa, A.xs, c.wts, c.shared,
                                              c.sgate_pre, c.block_out, n_embd, n_ff_exp, k, 8, false, c.pos);
        } else if (!p.grp_off) {
            called = moe_grp_down_tail_launch(qd, bank->d, smap, bank->sd, A.off, A.pair, A.active, A.nact,
                                              n_act, n_expert, np, A.xq, A.asa, A.xs, c.wts, c.shared,
                                              c.sgate_pre, c.block_out, n_embd, n_ff_exp, k, p.down_type, false,
                                              c.pos);
        }
        if (called) {
            return true;
        }
        if (!c.acc_zeroed && A.acc) {
            qd.memset(A.acc, 0, (size_t)np * (size_t)n_embd * sizeof(float));
        }
    }
    bool okd = false;
    if (p.down_type == 7 && !p.grp_off && np > 0 && n_embd > 0 && (n_ff_exp % 32) == 0) {
        // Q5_1 is one 32-value group per block, not a 256-value
        // superblock, so `moe_grp_down_launch` declines the bank's
        // K = n_ff_exp = 640 and the down used to fall through to
        // the fp32-lane dequant kernel - the one projection of the
        // bank that was not on dp4a.  `PF_Q4_NOGRP_DOWN=1` is the
        // A/B back to that path.  A layer whose pinned source was
        // repacked into the 128-value panel format takes the same
        // kernel on that layout; the arithmetic is identical.
        if (p.q5sb_kernel && p.bank_q5sb && (n_ff_exp % 128) == 0) {
            moe_down_q5_1_sb_launch(qd, bank->d, smap, bank->sd, A.off, A.pair, A.active, A.nact, n_act,
                                    n_expert, np, A.xq, A.asa, A.xs, A.acc, n_embd, n_embd,
                                    n_ff_exp);
        } else {
            moe_down_q5_1_launch(qd, bank->d, smap, bank->sd, A.off, A.pair, A.active, A.nact, n_act,
                                 n_expert, np, A.xq, A.asa, A.xs, A.acc, n_embd, n_embd,
                                 n_ff_exp);
        }
        okd = true;
    } else if (p.down_type == 8 && !p.grp_off && np > 0 && n_embd > 0 && (n_ff_exp % 32) == 0) {
        // Q8_0's 34-byte block is one 32-value group, like Q5_1 but
        // with signed weights and no minimum; this is the kernel
        // that makes layers 4, 30, 46 and 47 bankable.
        moe_down_q8_0_launch(qd, bank->d, smap, bank->sd, A.off, A.pair, A.active, A.nact, n_act,
                             n_expert, np, A.xq, A.asa, A.xs, A.acc, n_embd, n_embd, n_ff_exp);
        okd = true;
    } else if (!p.grp_off) {
        // Tiled down for Q5_K/Q4_K (N=n_embd, K=n_ff_exp, top_k=0).
        // The down is K=512 (2 superblocks) x N=2048 - the wide-N
        // shape the tiled BM-row GEMM amortizes best.
        if (p.dpas_down && p.dpas_dn_on && !dec && A.xq && A.asa && A.acc) {
            if (p.down_type == 14) {
                okd = moe_dpas_down_q6_layer_launch(qd, bank->d, bank->sd, smap, A.off,
                                                    A.pair, A.active, A.nact, n_act, A.xq, A.asa,
                                                    A.acc, n_embd, n_ff_exp, n_embd, np);
            } else if (p.down_type == 13 && p.dpas_dnq5) {
                okd = moe_dpas_down_q5_layer_launch(qd, bank->d, bank->sd, smap, A.off,
                                                    A.pair, A.active, A.nact, n_act, A.xq, A.asa,
                                                    A.acc, n_embd, n_ff_exp, n_embd, np);
            }
        }
        if (!okd && p.tiled_dn && !dec && (p.down_type == 12 || p.down_type == 13 ||
                                  p.down_type == 14) &&
            moe_tiled_supported(n_ff_exp, n_embd, p.down_type)) {
            const bool q5dp4a = p.down_type == 13 && A.xs &&
                                si::dev::profile_flag(qd, "PF_MOE_Q5_DP4A",
                                                      si::dev::for_queue(qd).moe.q5_dp4a != 0);
            if (q5dp4a) {
                okd = moe_q5_dp4a_launch(qd, bank->d, bank->sd, smap, A.off, A.pair, A.active, A.nact,
                                         n_act, A.xq, A.asa, A.xs, A.acc, n_embd, n_ff_exp, n_embd, 0,
                                         nullptr, 0);
            }
            if (!okd && p.down_type == 14 &&
                si::dev::profile_flag(qd, "PF_MOE_Q6_DP4A",
                                      si::dev::for_queue(qd).moe.q6_dp4a != 0)) {
                okd = moe_q6_dp4a_launch(qd, bank->d, bank->sd, smap, A.off, A.pair, A.active, A.nact,
                                         n_act, A.xq, A.asa, A.acc, n_embd, n_ff_exp, n_embd, 0);
            }
            if (!okd) {
                okd = moe_tiled_gemm_launch(qd, bank->d, bank->sd, smap, A.off, A.pair, A.active, A.nact,
                                            n_act, A.xq, A.asa, A.acc, n_embd, n_ff_exp, n_embd, 0,
                                            p.down_type, nullptr, np);
            }
        }
        if (!okd) {
        okd = moe_grp_down_launch(qd, bank->d, smap, bank->sd, A.off, A.pair, A.active, A.nact, n_act,
                                  n_expert, np, A.xq, A.asa, A.xs, A.acc, n_embd, n_embd, n_ff_exp,
                                  p.down_type, dec, k);
        }
    }
    if (!okd) {
        moe_down_launch(qd, bank->d, smap, bank->sd, A.off, A.pair, A.active, A.nact, n_act, A.h,
                        n_ff_exp, A.acc, n_embd, n_embd, n_ff_exp, p.down_type);
    }
    return false;
}

} // namespace si
