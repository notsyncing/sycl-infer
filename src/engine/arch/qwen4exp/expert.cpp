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
#include "w4.h"
#include "device/device_profile.h"

#include <algorithm>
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
    p.u4_down = bank.u4_down;
    p.cb4_down = bank.cb4_down;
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

// Skew-robust batched u4 gate/up (PF_MOE_BATCH_U4=1).  A direct batched call
// runs the first D pairs of every expert in bank order (no weight-value copy)
// and is enqueued before the host reads the routing counts, so it hides under
// the layer's pre-GEMM work.  Only experts whose remaining pairs overflow D are
// reordered into heavy bucket groups (M=16..2048, fixed Bcap per bucket) and
// copied in; the planner picks the assignment minimizing padded-GEMM rows plus
// call/launch overhead.  The fused epilogue adds the bank's own f16 off-plane
// correction and writes silu(gate)*up.  Math is the bank's per-32 affine
// formula (same f16 step/off and int8 activation scales; only fp32 accumulation
// association differs).  Overflow beyond the largest bucket falls back to
// grouped DP4A in the caller.
static bool q4_batch_u4_dispatch(const q4_expert_ctx & c, dnnl_gemm * DB, const uint8_t * ubank, size_t gp) {
    if (!DB || !ubank || !gp) {
        return false;
    }
    if (!si::env::i32("PF_MOE_BATCH_U4", 0)) {
        return false;
    }
    const q4_expert_ctx::act_view & A = c.A;
    sycl::queue & qd = *c.q;
    const int n_expert = c.n_expert;
    const int K = c.n_embd;
    const int N = c.n_ff_exp;
    const int N2 = 2 * N;
    const int np = c.np;
    const int top_k = c.k;
    if (n_expert <= 0 || n_expert > 1024 || K <= 0 || N <= 0 || np <= 0 || top_k <= 0
        || (K % 32) != 0 || !A.xq || !A.asa || !A.xs || !A.off || !A.pair || !A.h) {
        return false;
    }
    if (si::w4_group() != 32) {
        return false;
    }
    // A direct batched call pays ~1.45 ms reading all 256 experts' weights
    // even at M=16, plus pack/epilogue/host (~0.6 ms): no routing can beat
    // grouped DP4A on a short chunk.  This also skips the per-layer off read
    // on short/tail prefill chunks.
    if ((double)np * 0.62 * 0.98 < 2200.0) {
        return false;
    }
    static const int env_dm = si::env::i32("PF_MOE_BATCH_DIRECT_M", 0);
    const int D = env_dm > 0 ? env_dm : dnnl_gemm::kU4BatchDirectMaxM;
    if (D <= 0 || D > dnnl_gemm::kU4BatchDirectMaxM) {
        return false;
    }
    const int G = 32;
    const int ng = K / G;
    const size_t V = (size_t)N2 * (size_t)(K / 2);
    const size_t step_bytes = (size_t)ng * (size_t)N2 * 2;
    if (gp != V + 2 * step_bytes) {
        return false;
    }
    if (!DB->u4_batch_prepare(n_expert, K, N2)) {
        return false;
    }
    dnnl_gemm::u4_batch_bufs dbuf;
    if (!DB->u4_batch_acquire(n_expert, D, K, N2, gp, dbuf)) {
        return false;
    }
    // Queue the routing-count D2H copy first (after CSR/quant already queued),
    // then enqueue the direct pass; the host wait on the copy overlaps the
    // direct GEMM, and the heavy planning/launch hides under the direct pass.
    std::vector<int32_t> offv((size_t)n_expert + 1, 0);
    auto off_ev = qd.memcpy(offv.data(), A.off, offv.size() * sizeof(int32_t));
    // Direct pass: first min(pe, D) pairs of every expert, weights and step
    // planes read in place from the bank; no routing counts needed on host.
    if (!moe_batch_copy_launch(qd, ubank, gp, nullptr, nullptr, A.off, n_expert, K, N2, nullptr,
                               dbuf.wsc)) {
        return false;
    }
    if (!moe_batch_pack_launch(qd, A.xq, A.asa, A.xs, A.off, A.pair, nullptr, nullptr, n_expert, D, K,
                               top_k, dbuf.src, dbuf.ssc, dbuf.xsr, dbuf.prow)) {
        return false;
    }
    if (!DB->gemm_w4_batch(ubank, dbuf)) {
        return false;
    }
    if (!moe_batch_epilogue_launch(qd, dbuf.dst, dbuf.xsr, ubank, gp, nullptr, dbuf.prow, n_expert, D, K,
                                   N, A.h, N)) {
        return false;
    }
    off_ev.wait();
    bool sane = offv[0] >= 0 && offv[(size_t)n_expert] <= np;
    std::vector<int> cnt((size_t)n_expert, 0);
    for (int e = 0; e < n_expert && sane; e++) {
        const int pe = offv[(size_t)e + 1] - offv[(size_t)e];
        if (pe < 0) {
            sane = false;
        } else {
            cnt[(size_t)e] = pe;
        }
    }
    if (!sane) {
        return false;
    }
    // Measured A770 cost model for the heavy plan (microbench of the cached
    // oneDNN shapes and the copy kernel): ~25 us/call, ~0.05 us/padded row,
    // ~1 us/padded batch slot.  Direct shape: ~1.4 ms + 3 us/M.  Copy rate
    // 433 GB/s.  Pack/epilogue rates from the kernel microbenches.
    const double direct_floor_us = 1400.0;
    const double direct_m_us = 3.0;
    const double heavy_call_us = 25.0;
    const double heavy_row_us = 0.050;
    const double heavy_batch_us = 1.0;
    const double epi_group_us = 20.0;
    const int nbuckets = dnnl_gemm::kU4BatchHeavyBucketCount;
    // Heavy overflow assignment: per-rem, single bucket, and every threshold
    // merge; stack fixed arrays (no per-layer heap churn).
    auto plan_heavy = [&](std::vector<int> * out_assign, double * out_us, int * out_groups,
                          int * out_slots, int * out_rows) -> bool {
        int rems[1024];
        int heavy = 0, maxrem = 0;
        for (int e = 0; e < n_expert; e++) {
            const int rem = cnt[(size_t)e] - D;
            rems[e] = rem > 0 ? rem : 0;
            if (rem > 0) {
                heavy++;
                if (rem > maxrem) maxrem = rem;
            }
        }
        *out_us = 0.0;
        *out_groups = 0;
        *out_slots = 0;
        *out_rows = 0;
        if (heavy == 0) {
            if (out_assign) out_assign->assign((size_t)n_expert, -1);
            return true;
        }
        auto first_bucket = [&](int rem) {
            for (int b = 0; b < nbuckets; b++) {
                if (rem <= dnnl_gemm::kU4BatchHeavyBuckets[b].M) return b;
            }
            return -1;
        };
        const int maxbi = first_bucket(maxrem);
        if (maxbi < 0) {
            return false;
        }
        int bcount[16];
        auto eval_counts = [&](const int * bc, double & cost, int & groups, int & slots, int & rows) {
            cost = 0.0;
            groups = slots = rows = 0;
            for (int b = 0; b < nbuckets; b++) {
                if (!bc[b]) continue;
                const int Bcap = dnnl_gemm::kU4BatchHeavyBuckets[b].Bcap;
                const int M = dnnl_gemm::kU4BatchHeavyBuckets[b].M;
                const int g = (bc[b] + Bcap - 1) / Bcap;
                groups += g;
                slots += g * Bcap;
                const int r = g * Bcap * M;
                rows += r;
                cost += (double)g * (heavy_call_us + epi_group_us) + (double)r * heavy_row_us
                        + (double)g * Bcap * heavy_batch_us;
            }
        };
        double bestc = 1e30;
        int bestg = 0, bestslots = 0, bestrows = 0, best_kind = -1, best_k = -1;
        auto try_counts = [&](int kind, int kk, const int * bc) {
            double c;
            int g, sl, r;
            eval_counts(bc, c, g, sl, r);
            if (c < bestc) {
                bestc = c;
                bestg = g;
                bestslots = sl;
                bestrows = r;
                best_kind = kind;
                best_k = kk;
            }
        };
        for (int b = 0; b < nbuckets; b++) bcount[b] = 0;
        for (int e = 0; e < n_expert; e++) {
            if (rems[e] > 0) bcount[first_bucket(rems[e])]++;
        }
        try_counts(0, 0, bcount);
        for (int k = maxbi; k < nbuckets; k++) {
            for (int b = 0; b < nbuckets; b++) bcount[b] = 0;
            bcount[k] = heavy;
            try_counts(1, k, bcount);
        }
        for (int k = 0; k < nbuckets; k++) {
            for (int b = 0; b < nbuckets; b++) bcount[b] = 0;
            const int Mk = dnnl_gemm::kU4BatchHeavyBuckets[k].M;
            for (int e = 0; e < n_expert; e++) {
                if (rems[e] <= 0) continue;
                bcount[rems[e] <= Mk ? k : first_bucket(rems[e])]++;
            }
            try_counts(2, k, bcount);
        }
        if (best_kind < 0) return false;
        if (out_assign) {
            out_assign->assign((size_t)n_expert, -1);
            const int Mk = best_k >= 0 ? dnnl_gemm::kU4BatchHeavyBuckets[best_k].M : 0;
            for (int e = 0; e < n_expert; e++) {
                if (rems[e] <= 0) continue;
                int b;
                if (best_kind == 0) b = first_bucket(rems[e]);
                else if (best_kind == 1) b = best_k;
                else b = rems[e] <= Mk ? best_k : first_bucket(rems[e]);
                (*out_assign)[(size_t)e] = b;
            }
        }
        *out_us = bestc;
        *out_groups = bestg;
        *out_slots = bestslots;
        *out_rows = bestrows;
        return true;
    };
    std::vector<int> assign_desc;
    double hplan_us = 0.0;
    int hplan_groups = 0, hplan_slots = 0, hplan_rows = 0;
    if (!plan_heavy(&assign_desc, &hplan_us, &hplan_groups, &hplan_slots, &hplan_rows)) {
        return false;
    }
    std::vector<std::vector<int>> bvec((size_t)nbuckets);
    for (int e = 0; e < n_expert; e++) {
        if (cnt[(size_t)e] > D) {
            const int bi = assign_desc[(size_t)e];
            if (bi < 0 || bi >= nbuckets) return false;
            bvec[(size_t)bi].push_back(e);
        }
    }
    (void)hplan_slots;
    (void)hplan_rows;
    struct batch_grp {
        int bi, pos, n, slot, B, M;
    };
    std::vector<batch_grp> groups;
    int slot = 0;
    for (int bi = 0; bi < nbuckets; bi++) {
        const auto & v = bvec[(size_t)bi];
        const int Bcap = dnnl_gemm::kU4BatchHeavyBuckets[bi].Bcap;
        const int M = dnnl_gemm::kU4BatchHeavyBuckets[bi].M;
        for (int pos = 0; pos < (int)v.size(); pos += Bcap) {
            const int n = std::min(Bcap, (int)v.size() - pos);
            groups.push_back({bi, pos, n, slot, Bcap, M});
            slot += Bcap;
        }
    }
    if (slot > dbuf.meta_cap) {
        return false;
    }
    for (const batch_grp & g : groups) {
        dnnl_gemm::u4_batch_bufs tmp;
        if (!DB->u4_batch_acquire(g.B, g.M, K, N2, V, tmp)) {
            return false;
        }
    }
    if (slot > 0) {
        for (int i = 0; i < slot; i++) {
            dbuf.h_meta_e[i] = -1;
            dbuf.h_meta_start[i] = 0;
            dbuf.h_meta_count[i] = 0;
        }
        for (const batch_grp & g : groups) {
            const auto & v = bvec[(size_t)g.bi];
            for (int j = 0; j < g.n; j++) {
                const int e = v[(size_t)g.pos + j];
                const size_t idx = (size_t)g.slot + (size_t)j;
                dbuf.h_meta_e[idx] = e;
                dbuf.h_meta_start[idx] = offv[(size_t)e] + D;
                dbuf.h_meta_count[idx] = cnt[(size_t)e] - D;
            }
        }
        qd.memcpy(dbuf.meta_e, dbuf.h_meta_e, (size_t)slot * sizeof(int32_t));
        qd.memcpy(dbuf.meta_start, dbuf.h_meta_start, (size_t)slot * sizeof(int32_t));
        qd.memcpy(dbuf.meta_count, dbuf.h_meta_count, (size_t)slot * sizeof(int32_t));
    }
    for (const batch_grp & g : groups) {
        dnnl_gemm::u4_batch_bufs hb;
        if (!DB->u4_batch_acquire(g.B, g.M, K, N2, V, hb)) {
            return false;
        }
        const int32_t * ge = hb.meta_e + g.slot;
        const int32_t * gs = hb.meta_start + g.slot;
        const int32_t * gc = hb.meta_count + g.slot;
        if (!moe_batch_copy_launch(qd, ubank, gp, ge, gc, nullptr, g.B, K, N2, hb.wvals, hb.wsc)) {
            return false;
        }
        if (!moe_batch_pack_launch(qd, A.xq, A.asa, A.xs, nullptr, A.pair, gs, gc, g.B, g.M, K, top_k,
                                   hb.src, hb.ssc, hb.xsr, hb.prow)) {
            return false;
        }
        if (!DB->gemm_w4_batch(hb.wvals, hb)) {
            return false;
        }
        if (!moe_batch_epilogue_launch(qd, hb.dst, hb.xsr, ubank, gp, ge, hb.prow, g.B, g.M, K, N, A.h,
                                       N)) {
            return false;
        }
    }
    if (si::env::flag("PF_MOE_BATCH_DBG")) {
        int maxpe = 0, nheavy = 0, heavy_pairs = 0;
        for (int e = 0; e < n_expert; e++) {
            if (cnt[(size_t)e] > maxpe) maxpe = cnt[(size_t)e];
            if (cnt[(size_t)e] > D) {
                nheavy++;
                heavy_pairs += cnt[(size_t)e] - D;
            }
        }
        const double direct_us = direct_floor_us + direct_m_us * (double)D;
        si::logf("[moe_batch] il=%d dev=%d np=%d D=%d groups=%zu heavy=%d heavy_pairs=%d maxpe=%d "
                 "est=%.0fus grouped=%.0fus\n",
                 c.il, c.dev, np, D, groups.size(), nheavy, heavy_pairs, maxpe,
                 direct_us + hplan_us + 100.0, (double)np * 0.62);
    }
    return true;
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
                // Skew-robust bucketed batched u4 gate/up (PF_MOE_BATCH_U4=1).
                if (!ok && !dec && !p.bank_cb4 && A.h && A.xq && A.asa && A.xs && A.off && A.pair
                    && n_expert > 0 && n_tok > 0 && n_tok <= kMaxB * kMaxT
                    && si::env::i32("PF_MOE_BATCH_U4", 0)) {
                    dnnl_gemm * DB = dnnl_for(dev);
                    if (DB && q4_batch_u4_dispatch(c, DB, ubank, gp)) {
                        ok = true;
                    }
                }
                // A770 256-GRF OpenCL/L0 DPAS grouped-u4 gate/up (opt-in).
                // Handles both u4 and cb4 banks; falls through unchanged when
                // the module/device/shape is unsupported.
                if (!ok && !dec && A.gu && A.h && A.xq && A.asa && A.xs && A.off && A.pair &&
                    si::w4_group() == 32 &&
                    si::dev::profile_flag(qd, "PF_Q4_DPAS_OCL", si::dev::for_queue(qd).moe.dpas_ocl != 0)) {
                    ok = moe_dpas_ocl_gate_up_layer_launch(
                        qd, ubank, gp, A.off, n_expert, A.pair, A.xq, A.asa, A.xs, A.gu, A.h,
                        n_ff_exp, np + 512, n_embd, n_ff_exp, np, k, p.bank_cb4);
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
    // Raw Q4_K / IQ4_XS gate/up through the native 256-GRF OpenCL/L0 DPAS
    // module (moe_dpas_raw4_ocl.cl): reads the raw GGUF superblocks directly
    // with no fused-u4 expansion copy, gate/up fused into silu*up at the pair
    // rows.  Same bank layout as the raw decode path, so u4 can be dropped
    // when capacity is tight.
    if (!ok && !dec && p.bank_kind == q4_moe_bank_kind::raw &&
        (p.gate_type == 12 || p.gate_type == 23) && p.up_type == p.gate_type &&
        bank->g && bank->u && bank->sg && bank->su && A.h && A.xq && A.asa && A.xs &&
        A.off && A.pair &&
        si::dev::profile_flag(qd, "PF_Q4_DPAS_OCL", si::dev::for_queue(qd).moe.dpas_ocl != 0)) {
        // The fused kernel writes h directly; the launcher's validation only
        // needs a non-null gu slot, so use A.h when the u4 scratch was never
        // allocated (raw-native default path).
        float * gu_arg = A.gu ? A.gu : A.h;
        if (p.gate_type == 12)
            ok = moe_dpas_ocl_gate_up_q4_layer_launch(
                    qd, (const uint8_t *)bank->g, bank->sg, (const uint8_t *)bank->u, bank->su,
                    smap, A.off, n_expert, A.pair, A.xq, A.asa, A.xs, gu_arg, A.h, n_ff_exp,
                    np + 512, n_embd, n_ff_exp, np, k);
        else
            ok = moe_dpas_ocl_gate_up_iq4xs_layer_launch(
                    qd, (const uint8_t *)bank->g, bank->sg, (const uint8_t *)bank->u, bank->su,
                    smap, A.off, n_expert, A.pair, A.xq, A.asa, A.xs, gu_arg, A.h, n_ff_exp,
                    np + 512, n_embd, n_ff_exp, np, k);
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
    // Raw Q5_K gate/up through the 256-GRF OpenCL/L0 DPAS module: both raw
    // Q5_K planes are read directly and silu-scattered like the u4 bank path.
    // Only when the profile/env enables PF_Q4_DPAS_OCL and the module accepts
    // the shape; otherwise the existing Q5_K DPAS/DP4A paths below run.
    if (!ok && !dec && p.q5_gate_up && bank->g && bank->u && bank->sg && bank->su && A.gu &&
        A.h && A.xq && A.asa && A.xs && A.off && A.pair &&
        si::dev::profile_flag(qd, "PF_Q4_DPAS_OCL", si::dev::for_queue(qd).moe.dpas_ocl != 0)) {
        ok = moe_dpas_ocl_gate_up_q5_layer_launch(
                qd, (const uint8_t *)bank->g, bank->sg, (const uint8_t *)bank->u, bank->su, smap,
                A.off, n_expert, A.pair, A.xq, A.asa, A.xs, A.gu, A.h, n_ff_exp, np + 512,
                n_embd, n_ff_exp, np, k);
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
                                                       n_ff_exp, n_embd, n_ff_exp, k, 13, nullptr, np,
                                                       c.tile_prefix, c.tile_n)) {
            ok = moe_tiled_gemm_launch(qd, bank->u, bank->su, smap, A.off, A.pair, A.active, A.nact,
                                       n_act, A.xq, A.asa, A.h, n_ff_exp, n_embd, n_ff_exp, k, 13,
                                       A.h, np, c.tile_prefix, c.tile_n);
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
    // Native raw Q4_K / IQ4_XS decode gate/up + silu + quantize in one launch
    // (moe_raw_gemv.cpp): reads separate raw gate/up planes directly, same
    // quantized-hidden CSR contract as the u4 fused decode kernel.  Default on
    // for the A770 DPAS-OCL profile; PF_Q4_RAW_DEC=0 / PF_Q4_FUSE_GUQ=0 restore
    // the grouped raw path.
    if (!ok && dec && p.bank_kind == q4_moe_bank_kind::raw &&
        (p.gate_type == 12 || p.gate_type == 23) && p.up_type == p.gate_type &&
        fuse_guq && fuse_siluq && bank->g && bank->u && bank->sg && bank->su && A.csr_xq &&
        A.csr_asa && A.csr_xs && A.xq && A.asa && A.xs && A.off && A.pair && A.active && A.nact &&
        c.ids_out &&
        si::dev::profile_flag(qd, "PF_Q4_RAW_DEC",
                              si::dev::profile_flag(qd, "PF_Q4_DPAS_OCL",
                                                    si::dev::for_queue(qd).moe.dpas_ocl != 0)) &&
        si::dev::profile_flag(qd, "PF_Q4_DPAS_OCL", si::dev::for_queue(qd).moe.dpas_ocl != 0)) {
        const bool gu_ord = dec && np > k && A.pair &&
                            si::dev::profile_flag(qd, "PF_Q4_VERIFY_GU_ORD",
                                                  si::dev::for_queue(qd).moe.vfy_gu_ord != 0);
        if (moe_raw_gateup_siluq_launch(qd, (const uint8_t *)bank->g, (const uint8_t *)bank->u,
                                        bank->sg, bank->su, smap, c.ids_out, gu_ord ? A.pair : nullptr,
                                        np, A.xq, A.asa, A.xs, n_embd, n_ff_exp, A.csr_xq, A.csr_asa,
                                        A.csr_xs, guq_h, n_ff_exp, k, p.gate_type)) {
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
    // Raw Q4_K gate/up via the tiled BM-row GEMM (tail column block clamped
    // for n_ff_exp=640); bit-identical per-pair output to the grouped path.
    if (!ok && !dec && p.tiled_gu && !p.grp_off && p.gate_type == 12 && p.up_type == 12 &&
        A.xq && A.asa && A.h && moe_tiled_supported(n_embd, n_ff_exp, 12)) {
        if (moe_tiled_gemm_launch(qd, bank->g, bank->sg, smap, A.off, A.pair, A.active, A.nact,
                                  n_act, A.xq, A.asa, A.h, n_ff_exp, n_embd, n_ff_exp, k, 12,
                                  nullptr, np, c.tile_prefix, c.tile_n)) {
            if (moe_tiled_gemm_launch(qd, bank->u, bank->su, smap, A.off, A.pair, A.active, A.nact,
                                      n_act, A.xq, A.asa, A.h, n_ff_exp, n_embd, n_ff_exp, k, 12,
                                      A.h, np, c.tile_prefix, c.tile_n)) {
                ok = true;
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
    auto A = c.A;
    (void)il;
    (void)dev;
    (void)n_tok;
    (void)k;
    (void)n_expert;
    if (p.u4_down) {
        // Uniform 4-bit down store (PF_Q4_U4_ALL): one single-plane 4-bit store
        // per expert, addressed by expert id (full residency).  Decode uses the
        // M-row u4/cb4 GEMV with top_k=1 so the pair-id activation/logit rows
        // match the down contract; prefill/verify use the direct-pair DPAS
        // kernel when available and the grouped single-plane kernel
        // (single=true, top_k=1, gate=null) otherwise.  No raw down plane exists
        // in this mode, so the fused raw tail is skipped and the caller's normal
        // reduce/gate tail consumes A.acc.
        if (c.fuse_tail && !c.acc_zeroed && A.acc && np > 0) {
            qd.memset(A.acc, 0, (size_t)np * (size_t)n_embd * sizeof(float));
        }
        const uint8_t * dbank = (const uint8_t *)wptr(dev, c.moe->down_exps.data);
        const size_t dp = bank->sd;
        if (!dbank || !dp || !A.acc || np <= 0 || n_embd <= 0 || n_ff_exp <= 0) {
            si::logf("[q4] uniform down bank unavailable (il=%d dev=%d)\n", il, dev);
            return false;
        }
        bool okd = false;
        if (dec) {
            if (!A.xq || !A.asa || !A.xs) {
                si::logf("[q4] uniform down decode missing activations (il=%d dev=%d)\n", il, dev);
                return false;
            }
            if (p.cb4_down) {
                moe_cb4_gemv_launch(qd, dbank, dp, nullptr, c.ids_out, np, A.xq, A.asa, A.xs, n_ff_exp,
                                    n_embd, A.acc, n_embd, nullptr, 1);
            } else {
                moe_u4_gemv_launch(qd, dbank, dp, nullptr, c.ids_out, np, A.xq, A.asa, A.xs, n_ff_exp,
                                   n_embd, A.acc, n_embd, nullptr, 1);
            }
            okd = true;
        } else if (A.off && A.pair && A.active && A.nact && n_act > 0) {
            // Prefill prefers the A770 direct-pair DPAS u4-down kernel when
            // available: same single-plane layout, reads weights once per tile,
            // and can quantize the f32 hidden tile in the AP pack when
            // down_from_h skipped quant_h.  Fall back to the grouped u4 kernel.
            if (!p.cb4_down && si::w4_group() == 32 &&
                si::dev::profile_flag(qd, "PF_Q4_DPAS_OCL",
                                      si::dev::for_queue(qd).moe.dpas_ocl != 0)) {
                const float * src_f32 = (c.down_from_h && A.h) ? A.h : nullptr;
                okd = moe_dpas_ocl_down_u4_layer_launch(
                        qd, dbank, dp, A.off, n_expert, A.pair, A.xq, A.asa, A.xs, A.acc, n_embd,
                        np + 512, n_ff_exp, n_embd, np, src_f32, n_ff_exp);
                if (okd) {
                    return false;
                }
            }
            if (c.down_from_h && A.h && !p.grp_off) {
                if (A.csr_xq && A.csr_asa && A.csr_xs) {
                    moe_actq_launch(qd, A.h, n_ff_exp, np, n_ff_exp, A.csr_xq, A.csr_asa, A.csr_xs);
                    A.xq = A.csr_xq;
                    A.asa = A.csr_asa;
                    A.xs = A.csr_xs;
                } else {
                    si::logf("[q4] uniform down prefill cannot quantize h (il=%d dev=%d)\n", il, dev);
                    return false;
                }
            }
            if (!A.xq || !A.asa || !A.xs) {
                si::logf("[q4] uniform down prefill missing quantized activations (il=%d dev=%d)\n",
                         il, dev);
                return false;
            }
            if (p.cb4_down) {
                okd = moe_grp_cb4_launch(qd, dbank, dp, A.off, A.pair, A.active, A.nact, n_act, A.xq,
                                         A.asa, A.xs, A.acc, n_embd, n_ff_exp, n_embd, 1, nullptr, 0,
                                         true, nullptr);
            } else {
                okd = moe_grp_u4_launch(qd, dbank, dp, A.off, A.pair, A.active, A.nact, n_act, A.xq,
                                        A.asa, A.xs, A.acc, n_embd, n_ff_exp, n_embd, 1, nullptr, 0,
                                        true, nullptr);
            }
        }
        if (!okd) {
            si::logf("[q4] uniform down dispatch failed (il=%d dec=%d cb4=%d)\n", il, (int)dec,
                     (int)p.cb4_down);
        }
        return false;
    }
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
    if (c.down_from_h && !dec && A.h && np > 0 && n_embd > 0 && n_ff_exp > 0 && !p.grp_off
        && (n_ff_exp % 32) == 0) {
        bool f32_ok = false;
        const bool dpas_ocl = si::dev::profile_flag(qd, "PF_Q4_DPAS_OCL",
                                                    si::dev::for_queue(qd).moe.dpas_ocl != 0);
        if (dpas_ocl && A.acc && A.off && A.pair) {
            if ((p.down_type == 13 || p.down_type == 14) && bank->d_i8 && bank->sd_i8) {
                f32_ok = moe_dpas_ocl_down_i8_layer_launch(
                        qd, (const uint8_t *)bank->d_i8, bank->sd_i8, A.off, n_expert, A.pair, A.xq,
                        A.asa, A.xs, A.acc, n_embd, np + 512, n_ff_exp, n_embd, np, A.h, n_ff_exp);
            }
            // Native SYCL N8 DPAS down with fused f32 activation quant/AP pack.
            // Measured on the A770 (isolated + full-model 512k): Q6_K N8 DPAS is
            // 0.24-0.40 ms/layer faster than the raw OCL DPAS kernel while Q5_K
            // is 0.16-0.58 ms/layer slower, so the default (PF_Q4_DN_NATIVE
            // unset/1) selects the fused path for Q6_K only and keeps raw OCL
            // Q5_K; =2 forces both for A/B, =0 restores raw OCL for both.
            static const int dn_native = si::env::i32("PF_Q4_DN_NATIVE", 1);
            if (!f32_ok && bank->d && bank->sd && smap && A.active && A.nact &&
                dn_native != 0 && (p.down_type == 14 || dn_native >= 2)) {
                if (p.down_type == 13) {
                    f32_ok = moe_dpas_down_q5_f32_layer_launch(
                            qd, bank->d, bank->sd, smap, A.off, A.pair, A.active, A.nact, n_act,
                            A.h, n_ff_exp, A.acc, n_embd, n_ff_exp, n_embd, np);
                } else if (p.down_type == 14) {
                    f32_ok = moe_dpas_down_q6_f32_layer_launch(
                            qd, bank->d, bank->sd, smap, A.off, A.pair, A.active, A.nact, n_act,
                            A.h, n_ff_exp, A.acc, n_embd, n_ff_exp, n_embd, np);
                }
            }
            if (!f32_ok && bank->d && bank->sd && smap &&
                !(p.down_type == 13 && dn_native >= 2)) {
                if (p.down_type == 13) {
                    f32_ok = moe_dpas_ocl_down_q5_layer_launch(
                            qd, (const uint8_t *)bank->d, bank->sd, smap, A.off, n_expert, A.pair,
                            A.xq, A.asa, A.xs, A.acc, n_embd, np + 512, n_ff_exp, n_embd, np, A.h,
                            n_ff_exp);
                } else if (p.down_type == 14) {
                    f32_ok = moe_dpas_ocl_down_q6_layer_launch(
                            qd, (const uint8_t *)bank->d, bank->sd, smap, A.off, n_expert, A.pair,
                            A.xq, A.asa, A.xs, A.acc, n_embd, np + 512, n_ff_exp, n_embd, np, A.h,
                            n_ff_exp);
                }
            }
        }
        if (f32_ok) {
            return false;
        }
        if (A.csr_xq && A.csr_asa && A.csr_xs) {
            moe_actq_launch(qd, A.h, n_ff_exp, np, n_ff_exp, A.csr_xq, A.csr_asa, A.csr_xs);
            A.xq = A.csr_xq;
            A.asa = A.csr_asa;
            A.xs = A.csr_xs;
        } else {
            return false;
        }
    }
    bool okd = false;
    // Raw Q5_1/Q8_0 down via the tiled BM-row GEMM (32-value group blocks,
    // BN=256 column blocks): reuses the activation tile across columns instead
    // of one warp re-reading it per output column.  Near-tie reordering vs the
    // grouped dp4a down, same as the Q4_K/Q5_K tiled gate/up path.
    if (!okd && !dec && p.tiled_dn && (p.down_type == 7 || p.down_type == 8) && A.xq && A.asa &&
        A.acc && A.off && A.pair && A.active && A.nact &&
        moe_tiled_supported(n_ff_exp, n_embd, p.down_type)) {
        okd = moe_tiled_gemm_launch(qd, bank->d, bank->sd, smap, A.off, A.pair, A.active, A.nact,
                                    n_act, A.xq, A.asa, A.acc, n_embd, n_ff_exp, n_embd, 0,
                                    p.down_type, nullptr, np, c.tile_prefix, c.tile_n);
    }
    if (!okd && p.down_type == 7 && !p.grp_off && np > 0 && n_embd > 0 && (n_ff_exp % 32) == 0) {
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
    } else if (!okd && p.down_type == 8 && !p.grp_off && np > 0 && n_embd > 0 && (n_ff_exp % 32) == 0) {
        // Q8_0's 34-byte block is one 32-value group, like Q5_1 but
        // with signed weights and no minimum; this is the kernel
        // that makes layers 4, 30, 46 and 47 bankable.
        moe_down_q8_0_launch(qd, bank->d, smap, bank->sd, A.off, A.pair, A.active, A.nact, n_act,
                             n_expert, np, A.xq, A.asa, A.xs, A.acc, n_embd, n_embd, n_ff_exp);
        okd = true;
    } else if (!p.grp_off) {
        // Prefill-only K-quant int8 down store: values are signed int8 with one
        // f16 scale per 32-value group (converted at setup beside the raw bank,
        // so decode keeps the raw layout).  One int8 DPAS per group instead of
        // Q6_K's two half-zero DPAS calls or Q5_K's raw block decode.
        if (!okd && !dec && bank->d_i8 && bank->sd_i8 && (p.down_type == 13 || p.down_type == 14) && A.xq && A.asa &&
            A.xs && A.acc && A.off && A.pair &&
            si::dev::profile_flag(qd, "PF_Q4_DPAS_OCL", si::dev::for_queue(qd).moe.dpas_ocl != 0)) {
            okd = moe_dpas_ocl_down_i8_layer_launch(
                    qd, (const uint8_t *)bank->d_i8, bank->sd_i8, A.off, n_expert, A.pair,
                    A.xq, A.asa, A.xs, A.acc, n_embd, np + 512, n_ff_exp, n_embd, np);
        }
        // Raw Q5_K/Q6_K down through the 256-GRF OpenCL/L0 DPAS module: the
        // CSR pair plan/AP pack is built on device, weights stay raw, and the
        // output goes straight to acc[pair][N] (top_k=0).
        if (!okd && !dec && bank->d && bank->sd && smap && A.xq && A.asa && A.xs && A.acc &&
            A.off && A.pair &&
            si::dev::profile_flag(qd, "PF_Q4_DPAS_OCL", si::dev::for_queue(qd).moe.dpas_ocl != 0)) {
            if (p.down_type == 13) {
                okd = moe_dpas_ocl_down_q5_layer_launch(
                        qd, (const uint8_t *)bank->d, bank->sd, smap, A.off, n_expert, A.pair,
                        A.xq, A.asa, A.xs, A.acc, n_embd, np + 512, n_ff_exp, n_embd, np);
            } else if (p.down_type == 14) {
                okd = moe_dpas_ocl_down_q6_layer_launch(
                        qd, (const uint8_t *)bank->d, bank->sd, smap, A.off, n_expert, A.pair,
                        A.xq, A.asa, A.xs, A.acc, n_embd, np + 512, n_ff_exp, n_embd, np);
            }
        }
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
                                            p.down_type, nullptr, np, c.tile_prefix, c.tile_n);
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
