#include "log.h"

// Qwen3.8-Flash-Next forward path.
//
// The architecture replaces every layer norm with hyper-connections, adds an
// n-gram PLE module on one layer and a sparse indexer on the full-attention
// layers.  Those do not fit the generic seg_plan (one GEMV list per layer plus
// a fixed set of epilogues), so this file walks the layer stack itself.  It
// reuses the engine's buffers, the paged KV pool and every existing GDN /
// attention / GEMV launcher.
//
// Placement: the dense trunk lives on the GPUs named by --layer-map; the routed
// expert bank (70 GiB) and the PLE table (27 GiB) stay in host RAM.  The host
// MoE half therefore runs for every layer - the same split the ncmoe path uses,
// just with no resident set at all - and the PLE module runs on the host too.
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <cstdlib>
#include <fcntl.h>
#include <thread>
#include <cstring>
#include <stdexcept>
#include <sys/resource.h>
#include <sys/mman.h>
#include <unistd.h>
#include <utility>

#include "engine.h"
#include "engine/prefill_progress.h"
#include "arch/qwen4exp/accessors.h"
#include "arch/qwen4exp/hparams.h"
#include "arch/qwen4exp/pp.h"
#include "arch/qwen4exp/expert.h"
#include "device/device_profile.h"
#include "common/quant.h"
#include "common/w4.h"
#include "common/cpu_isa.h"
#include "backend/cpu/cpu_types.h"

namespace si {

// Prefill HC fused silu+quant for the up activation (q4exp.cpp).
bool q4_hc_prefill_siluq_launch(sycl::queue & q, const float * x, int8_t * xq, uint16_t * asa, int n_tok, int lowr,
                                float scale);

namespace {

int q4_gemv_tb(int mode, int n_tok) {
    if (mode == 2) {
        return kMaxT; // full rows only
    }
    if (n_tok <= 1) {
        return 1;
    }
    return n_tok <= 8 ? 8 : (n_tok <= 16 ? 16 : 32);
}

// Rows per pool job for the PLE projections (PF_Q4_PLE_CHUNK = 1).  A decode
// call is 12 800 rows over 28 threads, so one pool job per row spends more time
// in the shared `next_` atomic than in the row's 2 560-value dot.
constexpr int kPleChunkRows = 16;


} // namespace

void engine::q4_alloc() {
    const hparams & hp = m.hp;
    const int R = kMaxB * kMaxT;
    const int hc_dim = q4_hp(hp).hc_mult * hp.n_embd;
    const size_t nb = multi_dev ? backends_.size() : 1;
    q4x_.q4b_.assign(nb, {});
    for (size_t d = 0; d < nb; d++) {
        qwen4exp_state::q4_bufs & b = q4x_.q4b_[d];
        auto F = [&](size_t n) { return (float *)dev_alloc_on((int)d, n * sizeof(float)); };
        b.res = F((size_t)R * hc_dim);
        b.res_alt = F((size_t)hc_dim);
        // For qwen4exp the GDN and attention mixer scratch sets are disjoint,
        // and b.xn/b.gate are dead during the mixer: xn is recomputed by the
        // next HC norm and gate by the next HC up.  Size xn/gate to cover the
        // shared QKV/QBUF and CONVOUT/PART/PARTD roles so the act_set copies
        // can be reclaimed below.
        size_t work_elems = (size_t)R * (size_t)hc_dim;
        size_t xn_elems = (size_t)R * (size_t)hc_dim;
        if (mp_ && mp_->policy.prefill_attn_splits > 0) {
            const int pfs = std::min(n_splits, mp_->policy.prefill_attn_splits);
            const size_t pdec_rows = (size_t)std::max(state_slots_, 8);
            xn_elems = std::max({xn_elems, (size_t)R * (size_t)hp.qkv_dim(),
                                 (size_t)R * (size_t)hp.n_head * 2 * (size_t)hp.head_dim});
            work_elems = std::max({xn_elems,
                                   (size_t)R * (size_t)hp.n_head * (size_t)pfs * (size_t)(2 + hp.head_dim),
                                   pdec_rows * (size_t)hp.n_head * (size_t)dec_splits *
                                       (size_t)(2 + hp.head_dim)});
        } else {
            work_elems = xn_elems;
        }
        b.xn = F(xn_elems);
        b.gate = F(work_elems);
        b.mixed = F((size_t)R * hp.n_embd);
        b.block = F((size_t)R * hp.n_embd);
        b.lo = F((size_t)R * q4_hp(hp).hc_low_rank);
        b.inj = F((size_t)R * q4_hp(hp).hc_mult);
        // One slot per GEMV call in a forward (48 layers x ~16 calls), so a
        // slot is never reused while its enqueued copy is in flight.
        b.segs_cap = 4096;
        b.segs = (gemv_seg *)dev_alloc_on((int)d, (size_t)b.segs_cap * sizeof(gemv_seg));
        b.host_segs = (gemv_seg *)sycl::malloc_host((size_t)b.segs_cap * sizeof(gemv_seg), q);
        // Device router outputs are allocated lazily in the non-bank fallback;
        // a full-residency bank path routes into A.* and never reads them.
        // That saves R*n_expert + 2*R*k scratch per card on the default path.
        b.router_logits = nullptr;
        b.router_ids = nullptr;
        b.router_wts = nullptr;
        b.info_dev = (step_info *)dev_alloc_on((int)d, sizeof(step_info));
        // The decode conv/gdn precompute writes pre_bt/pre_g (one per dt_rank
        // head for the single token, pre_g offset by dt_rank).  The MTP verify
        // precompute needs the same two planes for up to kMaxT consecutive
        // tokens (pre_g offset by kMaxT*dt_rank); size both layouts.
        // Verify-only coefficient/scratch planes need at most kMaxVerifyRows (9)
        // rows, not kMaxT (32): 0.21 MB/card on the 35B.  Single-token decode
        // uses row 0; prefill never arms the verify tail or hc_q_ready.
        const size_t vfy_rows = (size_t)std::max(1, q4_mtp_gpu_state::kMaxVerifyRows);
        // After the two verify coefficient planes, the chunked-prefill
        // recurrence keeps one [R][n_heads] beta/g pair per device so the
        // conv launch can precompute them once per token/head (PF_GDN_PF_SHARED).
        b.gdn_bg = F((size_t)2 * (size_t)std::max(1, hp.dt_rank) * (vfy_rows + (size_t)R));
        const int dpas_nh = hp.d_state > 0 ? hp.qkv_dim() / hp.d_state - 2 * hp.n_group : 0;
        const int dpas_nkh = hp.n_group;
        const size_t dpas_nch = (size_t)((R + kMaxT - 1) / kMaxT);
        const bool dpas_alloc = si::env::i32("PF_GDN_DPAS", 1) != 0 && hp.d_state == 128 && hp.n_group > 0
                                && dpas_nh == 2 * dpas_nkh;
        const size_t dpas_ws_bytes = dpas_alloc
            ? (((size_t)dpas_nkh * dpas_nch * (8 * 8 * 128) + (size_t)dpas_nkh * dpas_nch * (16 * 2 * 128)
                + (size_t)dpas_nh * dpas_nch * (2 * 8 * 128)) * sizeof(uint16_t)
               + (size_t)dpas_nh * dpas_nch * 128 * sizeof(float))
            : 0;
        b.gdn_dpas = dpas_alloc ? F((dpas_ws_bytes + sizeof(float) - 1) / sizeof(float)) : nullptr;
        b.vfy_xq = (int8_t *)dev_alloc_on((int)d, vfy_rows * (size_t)std::max(1, hp.d_inner));
        b.vfy_asa = (uint16_t *)dev_alloc_on(
                (int)d, vfy_rows * (size_t)std::max(1, hp.d_inner / 32) * sizeof(uint16_t));
        // MTP verify (2..9 rows) runs combine_norm_quant into these for the
        // following M-row HC down; single-token decode uses row 0.  Prefill
        // uses the same prequantized form for a full mode-2 chunk (R rows).
        const size_t hc_qrows = (size_t)R > vfy_rows ? (size_t)R : vfy_rows;
        b.hc_xq = (int8_t *)dev_alloc_on((int)d, hc_qrows * hc_dim);
        b.hc_asa = (uint16_t *)dev_alloc_on((int)d, hc_qrows * (hc_dim / 32) * sizeof(uint16_t));
        const int hc_lowr = std::max(1, q4_hp(hp).hc_low_rank);
        b.hc_xq_up = (int8_t *)dev_alloc_on((int)d, hc_qrows * (size_t)hc_lowr);
        b.hc_asa_up = (uint16_t *)dev_alloc_on((int)d, hc_qrows * (size_t)(hc_lowr / 32) * sizeof(uint16_t));
        b.hc_scale = F((size_t)R * (size_t)q4_hp(hp).hc_mult);
        b.hc_inj_part = F((size_t)R * (size_t)q4_hp(hp).hc_mult * (size_t)q4_hp(hp).hc_mult);
        // One barrier/scratch slot per (layer, sublayer): 64 uint32 each.
        b.hc_coop_bar = (uint32_t *)dev_alloc_on((int)d, (size_t)hp.n_layer * 2 * 64 * sizeof(uint32_t));
        const bool cpu_part = multi_dev ? (dev_kind_[(size_t)d] == 1) : cpu_mode;
        if (!cpu_part) {
            b.gdn_bar = (uint32_t *)dev_alloc_on((int)d, 2 * sizeof(uint32_t));
            if (b.gdn_bar) {
                // Zero the barrier counter/generation before any graph capture;
                // the kernel self-resets afterwards.
                dev_queue((int)d).memset(b.gdn_bar, 0, 2 * sizeof(uint32_t));
            }
        }
        if (!b.res || !b.res_alt || !b.xn || !b.gate || !b.segs || !b.info_dev || !b.gdn_bg
            || (dpas_alloc && !b.gdn_dpas) || !b.hc_xq || !b.hc_asa || !b.hc_xq_up || !b.hc_asa_up
            || !b.hc_scale || !b.hc_inj_part || !b.hc_coop_bar || !b.vfy_xq || !b.vfy_asa) {
            throw std::runtime_error("qwen4exp: q4 activation allocation failed");
        }
    }
    // Resolve the per-device profile/env defaults once: the layer loop used to
    // lock the env-cache mutex and walk its table dozens of times per token.
    const int nd0 = (int)q4x_.q4b_.size();
    q4x_.q4_dense_native_.assign((size_t)nd0, 0);
    q4x_.q4_gs_on_.assign((size_t)nd0, 0);
    q4x_.q4_info_on_.assign((size_t)nd0, 0);
    q4x_.q4_gdnpre_on_.assign((size_t)nd0, 0);
    q4x_.q4_hcq_on_.assign((size_t)nd0, 0);
    q4x_.q4_mixer_fast_.assign((size_t)nd0, 0);
    q4x_.q4_shfast_.assign((size_t)nd0, 0);
    q4x_.q4_gdn_fuse_.assign((size_t)nd0, 0);
    q4x_.q4_gdn_mega_.assign((size_t)nd0, 0);
    q4x_.q4_gdn_mega_wgs_.assign((size_t)nd0, 0);
    q4x_.q4_nsp_depth_.assign((size_t)nd0, 0);
    q4x_.q4_ple_dev_.assign((size_t)nd0, 0);
    q4x_.q4_down_tail_.assign((size_t)nd0, 0);
    q4x_.q4_nsp_min_.assign((size_t)nd0, 0);
    q4x_.q4_nsp_pf_.assign((size_t)nd0, 0);
    q4x_.q4_attn_dec_ns_.assign((size_t)nd0, 0);
    q4x_.q4_hc_q_ready_.assign((size_t)nd0, 0);
    q4x_.q4_hc_injf32_on_.assign((size_t)nd0, 0);
    q4x_.q4_hc_coop_wgs_.assign((size_t)nd0, 0);
    q4x_.q4_hc_coop_on_.assign((size_t)nd0, 0);
    q4x_.q4_hc_coop_comb_on_.assign((size_t)nd0, 0);
    q4x_.q4_vfy_hc_up_.assign((size_t)nd0, 0);
    q4x_.q4_vfy_shared_gu_nc_.assign((size_t)nd0, 0);
    q4x_.q4_vfy_shared_dn_nc_.assign((size_t)nd0, 0);
    for (int d = 0; d < nd0; d++) {
        sycl::queue & qs = dev_queue(d);
        const si::dev::profile & dpr = si::dev::for_queue(qs);
        q4x_.q4_dense_native_[(size_t)d] =
                si::dev::profile_flag(qs, "PF_DENSE_NATIVE", dpr.wt.dense_native != 0) ? 1 : 0;
        q4x_.q4_gs_on_[(size_t)d] =
                si::dev::profile_flag(qs, "PF_Q4_GEMVSEG", dpr.caps.desc_ring != 0) ? 1 : 0;
        q4x_.q4_info_on_[(size_t)d] =
                si::dev::profile_flag(qs, "PF_Q4_DINFO", dpr.decode.device_info != 0) ? 1 : 0;
        q4x_.q4_gdnpre_on_[(size_t)d] =
                si::dev::profile_flag(qs, "PF_Q4_GDN_PRE", dpr.decode.gdn_precomp != 0) ? 1 : 0;
        q4x_.q4_hcq_on_[(size_t)d] =
                (si::dev::profile_flag(qs, "PF_Q4_HC_PREQ", dpr.decode.hc_combine_quant != 0)
                 && si::dev::wg_clamped_for_queue(qs, 1024) >= 1024) ? 1 : 0;
        q4x_.q4_hc_injf32_on_[(size_t)d] =
                si::dev::profile_flag(qs, "PF_Q4_HC_INJ_F32", dpr.decode.hc_inj_f32 != 0) ? 1 : 0;
        {
            const int cwgs = si::dev::profile_int(qs, "PF_Q4_HC_COOP_WGS", dpr.shape.hc_coop_wgs);
            const bool coop_ok =
                    si::dev::profile_flag(qs, "PF_Q4_HC_COOP", dpr.decode.hc_coop != 0) && cwgs == 32
                    && si::dev::wg_clamped_for_queue(qs, 1024) >= 1024
                    && si::dev::profile_flag(qs, "PF_Q4_HCDN_DIST", dpr.decode.hcdn_dist != 0)
                    && si::dev::profile_flag(qs, "PF_Q4_HC_PREQ", dpr.decode.hc_combine_quant != 0)
                    && si::dev::profile_int(qs, "PF_Q4_HCN_WG", dpr.shape.hc_combine_wg) == 1024;
            q4x_.q4_hc_coop_wgs_[(size_t)d] = cwgs;
            q4x_.q4_hc_coop_on_[(size_t)d] = coop_ok ? 1 : 0;
            q4x_.q4_hc_coop_comb_on_[(size_t)d] =
                    (coop_ok
                     && si::dev::profile_flag(qs, "PF_Q4_HC_COOP_COMBINE", dpr.decode.hc_coop_combine != 0))
                            ? 1
                            : 0;
            if (q4x_.q4b_[(size_t)d].hc_coop_bar) {
                qs.memset(q4x_.q4b_[(size_t)d].hc_coop_bar, 0, (size_t)hp.n_layer * 2 * 64 * sizeof(uint32_t))
                        .wait();
            }
        }
        q4x_.q4_mixer_fast_[(size_t)d] =
                si::dev::profile_flag(qs, "PF_MIXER_GEMV_FAST", dpr.decode.mixer_gemv_fast != 0) ? 1 : 0;
        q4x_.q4_shfast_[(size_t)d] =
                si::dev::profile_flag(qs, "PF_Q4_SHFUSE_FAST", dpr.decode.i8q_fast != 0) ? 1 : 0;
        q4x_.q4_gdn_fuse_[(size_t)d] =
                si::dev::profile_flag(qs, "PF_Q4_GDN_CONV_FUSE", dpr.decode.gdn_conv_gemv_fuse != 0) ? 1 : 0;
        q4x_.q4_gdn_mega_[(size_t)d] =
                (si::dev::profile_flag(qs, "PF_Q4_GDN_MEGA", dpr.decode.gdn_mega != 0)
                 && q4x_.q4b_[(size_t)d].gdn_bar != nullptr) ? 1 : 0;
        const int mega_wgs = si::env::i32("PF_Q4_GDN_MEGA_WGS", dpr.decode.gdn_mega_wgs);
        q4x_.q4_gdn_mega_wgs_[(size_t)d] = (mega_wgs == 128 || mega_wgs == 129) ? mega_wgs : 64;
        q4x_.q4_nsp_depth_[(size_t)d] =
                si::dev::profile_flag(qs, "PF_Q4_ATTN_NSP_DEPTH", dpr.decode.attn_nsp_depth != 0) ? 1 : 0;
        q4x_.q4_ple_dev_[(size_t)d] =
                si::dev::profile_flag(qs, "PF_Q4_PLE_DEV",
                                      (mp_ && mp_->policy.ple_device) && dpr.caps.ple_device != 0) ? 1 : 0;
        q4x_.q4_down_tail_[(size_t)d] =
                si::dev::profile_flag(qs, "PF_MOE_DOWN_TAIL", dpr.moe.down_tail != 0) ? 1 : 0;
        q4x_.q4_nsp_min_[(size_t)d] = si::env::i32("PF_Q4_ATTN_NSP_MIN", dpr.attn.dec_nsp_min);
        q4x_.q4_nsp_pf_[(size_t)d] = si::env::i32("PF_Q4_ATTN_NSP_PF", 1);
        q4x_.q4_attn_dec_ns_[(size_t)d] = si::env::i32("PF_Q4_ATTN_DEC_NS", 0);
        {
            const char * egu = si::env::str("PF_Q4_VFY_SHARED_GU_NC");
            const char * edn = si::env::str("PF_Q4_VFY_SHARED_DN_NC");
            q4x_.q4_vfy_shared_gu_nc_[(size_t)d] =
                    egu ? std::atoi(egu) : dpr.shape.vfy_shared_gu_nc;
            q4x_.q4_vfy_shared_dn_nc_[(size_t)d] =
                    edn ? std::atoi(edn) : dpr.shape.vfy_shared_dn_nc;
            q4x_.q4_vfy_hc_up_[(size_t)d] =
                    si::dev::profile_flag(qs, "PF_Q4_VFY_HC_UP", dpr.decode.vfy_hc_up != 0) ? 1 : 0;
        }
    }
    // Preconvert each Q8_0 HC inject weight ([hc][hc_dim], 4x8192 on the 35B)
    // to an F32 device store once.  The decode fused HC tail then runs the
    // exact Q8_0 lane/warp/reduction order without the per-block f16 decode
    // and byte loads that made the two inject work-groups the kernel's
    // latency tail (~28 us vs ~13 us for the mix work-groups on A770).  The
    // multiply fl(cl(d)*qs) is formed on the host exactly as the kernel did,
    // so the result is bit-identical.
    for (int d = 0; d < nd0; d++) {
        qwen4exp_state::q4_bufs & b = q4x_.q4b_[(size_t)d];
        b.hc_inject_f32.assign((size_t)hp.n_layer * 2, nullptr);
        b.hc_inject_f32_t.assign((size_t)hp.n_layer * 2, nullptr);
        if (!q4x_.q4_hc_injf32_on_[(size_t)d]) {
            continue;
        }
        if ((multi_dev ? dev_kind_[(size_t)d] == 1 : cpu_mode) || q4_hp(hp).hc_mult != 4
            || q4_hp(hp).hc_low_rank != 256) {
            continue;
        }
        sycl::queue & qd = dev_queue(d);
        for (int il = 0; il < hp.n_layer; il++) {
            const int ldev = multi_dev ? layer_dev_[(size_t)il] : 0;
            if (ldev != d) {
                continue;
            }
            const layer_t & L = m.layers[(size_t)il];
            const hc_wt * mods[2] = {&q4_layer(L).hc_attn, &q4_layer(L).hc_ffn};
            for (int wh = 0; wh < 2; wh++) {
                const wt & w = mods[wh]->inject;
                const int K = (int)w.K, N = (int)w.N;
                if (w.type != 8 || !w.data || K != hc_dim || N != q4_hp(hp).hc_mult || (K % 32) != 0
                    || K <= 0) {
                    continue;
                }
                float * dst = (float *)dev_alloc_on(d, (size_t)N * (size_t)K * sizeof(float));
                if (!dst) {
                    continue;
                }
                std::vector<float> hf((size_t)N * (size_t)K);
                const int nblk = K / 32;
                for (int n = 0; n < N; n++) {
                    const char * rp = (const char *)w.data + (size_t)n * (size_t)nblk * 34;
                    for (int blk = 0; blk < nblk; blk++) {
                        const block_q8_0 * q8 = (const block_q8_0 *)(rp + (size_t)blk * 34);
                        const float sc = ggml_half_to_float(q8->d);
                        for (int i = 0; i < 32; i++) {
                            hf[(size_t)n * (size_t)K + (size_t)blk * 32 + i] = sc * (float)q8->qs[i];
                        }
                    }
                }
                qd.memcpy(dst, hf.data(), hf.size() * sizeof(float)).wait();
                b.hc_inject_f32[(size_t)il * 2 + (size_t)wh] = dst;
                float * dst_t = (float *)dev_alloc_on(d, (size_t)N * (size_t)K * sizeof(float));
                if (dst_t) {
                    std::vector<float> hft((size_t)N * (size_t)K);
                    for (int k = 0; k < K; k++) {
                        for (int n = 0; n < N; n++) {
                            hft[(size_t)k * (size_t)N + (size_t)n] = hf[(size_t)n * (size_t)K + (size_t)k];
                        }
                    }
                    qd.memcpy(dst_t, hft.data(), hft.size() * sizeof(float)).wait();
                    b.hc_inject_f32_t[(size_t)il * 2 + (size_t)wh] = dst_t;
                }
            }
        }
    }
    // Row-major transpose of the HC-down f16 group scales for the distributed
    // finalize kernel (dist mode only): 128 KiB per sublayer (5 MiB/card on
    // the 35B).  The oneDNN store keeps them g-major [ng][N]; the kernel reads
    // [row][g] coalesced across its 32 lanes.
    for (int d = 0; d < nd0; d++) {
        qwen4exp_state::q4_bufs & b = q4x_.q4b_[(size_t)d];
        b.hc_down_sc_t.assign((size_t)hp.n_layer * 2, nullptr);
        if ((multi_dev ? dev_kind_[(size_t)d] == 1 : cpu_mode) || q4_hp(hp).hc_mult != 4
            || q4_hp(hp).hc_low_rank != 256 || hc_dim != 8192) {
            continue;
        }
        sycl::queue & qd = dev_queue(d);
        const si::dev::profile & dpr = si::dev::for_queue(qd);
        if (!si::dev::profile_flag(qd, "PF_Q4_HCDN_DIST", dpr.decode.hcdn_dist != 0)
            || si::dev::wg_clamped_for_queue(qd, 1024) < 1024) {
            continue;
        }
        dnnl_gemm * D = dnnl_for(d);
        if (!D) {
            continue;
        }
        qd.wait();
        for (int il = 0; il < hp.n_layer; il++) {
            const int ldev = multi_dev ? layer_dev_[(size_t)il] : 0;
            if (ldev != d) {
                continue;
            }
            const layer_t & L = m.layers[(size_t)il];
            const hc_wt * mods[2] = {&q4_layer(L).hc_attn, &q4_layer(L).hc_ffn};
            for (int wh = 0; wh < 2; wh++) {
                const wt & w = mods[wh]->down;
                if (!w.data) {
                    continue;
                }
                const void * key = nullptr;
                if (D->has_weight(w.data)) {
                    key = w.data;
                } else {
                    const void * k1 = wkey(d, w.data);
                    if (k1 && k1 != w.data && D->has_weight(k1)) {
                        key = k1;
                    }
                }
                const int8_t * w8 = nullptr;
                const uint16_t * wsc = nullptr;
                int wk = 0, wn = 0;
                if (!key || !D->weight_i8_group_planes(key, &w8, &wsc, &wk, &wn) || !wsc || wk != hc_dim
                    || wn != q4_hp(hp).hc_low_rank) {
                    continue;
                }
                const int ng = hc_dim / 32;
                std::vector<uint16_t> hsc((size_t)ng * (size_t)wn);
                qd.memcpy(hsc.data(), wsc, hsc.size() * sizeof(uint16_t)).wait();
                std::vector<uint16_t> hst(hsc.size());
                for (int g = 0; g < ng; g++) {
                    for (int row = 0; row < wn; row++) {
                        hst[(size_t)row * (size_t)ng + (size_t)g] = hsc[(size_t)g * (size_t)wn + (size_t)row];
                    }
                }
                uint16_t * dst = (uint16_t *)dev_alloc_on(d, hst.size() * sizeof(uint16_t));
                if (!dst) {
                    continue;
                }
                qd.memcpy(dst, hst.data(), hst.size() * sizeof(uint16_t)).wait();
                b.hc_down_sc_t[(size_t)il * 2 + (size_t)wh] = dst;
            }
        }
    }
    {
        const char * ddec = si::env::str("PF_Q4_DNNL_DEC");
        bool any_native = false;
        for (char v : q4x_.q4_dense_native_) {
            any_native = any_native || v != 0;
        }
        q4x_.q4_dense_dnnl_dec_ = ddec ? si::env::i32("PF_Q4_DNNL_DEC", 0) != 0
                                       : (((mp_ && mp_->rep.dnnl_int8) || any_native) ? 1 : 0);
    }
    q4x_.q4_host_res_ = (float *)sycl::malloc_host((size_t)R * hc_dim * sizeof(float), q);
    q4x_.q4_host_mix_ = (float *)sycl::malloc_host((size_t)R * hp.n_embd * sizeof(float), q);
    q4x_.q4_host_out_ = (float *)sycl::malloc_host((size_t)R * hp.n_embd * sizeof(float), q);
    q4x_.q4_moe_logits_ = (float *)sycl::malloc_host((size_t)R * hp.n_expert * sizeof(float), q);
    q4x_.q4_moe_wts_ = (float *)sycl::malloc_host((size_t)R * hp.n_expert_used * sizeof(float), q);
    q4x_.q4_moe_acc_ = nullptr; // lazily allocated by the non-bank CPU path
    // Only the decode CPU-miss path uses this, and its pair count is bounded
    // by kMaxB rows x top-k (not by the kMaxT-token prefill rows).
    q4x_.q4_miss_acc_ = (float *)sycl::malloc_host((size_t)kMaxB * hp.n_expert_used * hp.n_embd * sizeof(float), q);
    q4x_.q4_moe_sh_ = (float *)sycl::malloc_host((size_t)R * 2 * hp.n_ff * sizeof(float), q);
    q4x_.q4_moe_shout_ = (float *)sycl::malloc_host((size_t)R * hp.n_embd * sizeof(float), q);
    q4x_.q4_moe_ids_ = (int32_t *)sycl::malloc_host((size_t)R * hp.n_expert_used * sizeof(int32_t), q);
    // Persistent PLE gather/conv staging (see state.h): the decode graph's conv
    // kernel reads these by pointer across replays, so they must not be a
    // per-call stack vector.
    q4x_.ple_slots_.assign((size_t)R, 0);
    q4x_.ple_poss_.assign((size_t)R, 0);
    q4x_.ple_basepos_.assign((size_t)R, 0);
    if (q4_hp(hp).ple_layer >= 0) {
        q4x_.q4_ple_idx_.assign((size_t)R * (size_t)q4_hp(hp).ple_n_heads, 0);
    }
    if (!q4x_.q4_host_res_ || !q4x_.q4_moe_logits_ || !q4x_.q4_moe_ids_ || !q4x_.q4_miss_acc_) {
        throw std::runtime_error("qwen4exp: host scratch allocation failed");
    }
    if (multi_dev) {
        // qwen4exp's model-owned forward and QSA use as_[d]'s qkv/z/beta/alpha/
        // conv/attention/partials buffers, but never the generic plan's
        // x/xnorm/ffn/x8/xmeta/xsumq.  Reclaim those before the expert bank is
        // sized (28 MiB/card at R=1024).
        const int R0 = kMaxB * kMaxT;
        const int maxK = std::max({hp.n_embd, hp.qkv_dim() / 16 * 16, hp.d_inner, hp.n_head * hp.head_dim, hp.n_ff});
        const size_t bytes_x = (size_t)R0 * (size_t)hp.n_embd * sizeof(float);
        const size_t bytes_ffn = (size_t)R0 * (size_t)ffn_stride * sizeof(float);
        const size_t bytes_x8 = (size_t)R0 * (size_t)maxK;
        const size_t bytes_xmeta = (size_t)R0 * (size_t)(maxK / 32) * sizeof(sycl::float2);
        const size_t bytes_xsumq = (size_t)R0 * (size_t)(maxK / 16) * sizeof(int32_t);
        for (size_t d = 0; d < as_.size() && d < dev_used_bytes_.size(); d++) {
            act_set & a = as_[d];
            sycl::queue & qd = (d < dev_queues_.size() && dev_queues_[d] && dev_kind_[d] == 0) ? *dev_queues_[d] : q;
            auto drop = [&](auto *& p, size_t nb) {
                if (p) {
                    sycl::free(p, qd);
                    p = nullptr;
                    dev_used_bytes_[d] = dev_used_bytes_[d] > nb ? dev_used_bytes_[d] - nb : 0;
                }
            };
            drop(a.x, bytes_x);
            drop(a.xnorm, bytes_x);
            drop(a.ffn, bytes_ffn);
            drop(a.x8, bytes_x8);
            drop(a.xmeta, bytes_xmeta);
            drop(a.xsumq, bytes_xsumq);
            if (d < moe_as_.size() && moe_as_[d].gather) {
                sycl::free(moe_as_[d].gather, qd);
                moe_as_[d].gather = nullptr;
                const size_t nb = 256 * (size_t)hp.n_embd * sizeof(float);
                dev_used_bytes_[d] = dev_used_bytes_[d] > nb ? dev_used_bytes_[d] - nb : 0;
            }
            if (mp_ && mp_->policy.prefill_attn_splits > 0) {
                qwen4exp_state::q4_bufs & b = q4x_.q4b_[d];
                const int pfs = std::min(n_splits, mp_->policy.prefill_attn_splits);
                const size_t qkv_e = (size_t)R0 * (size_t)hp.qkv_dim();
                const size_t qbuf_e = (size_t)R0 * (size_t)hp.n_head * 2 * (size_t)hp.head_dim;
                const size_t part_e = (size_t)R0 * (size_t)hp.n_head * (size_t)pfs * (size_t)(2 + hp.head_dim);
                const size_t pdec_e = (size_t)std::max(state_slots_, 8) * (size_t)hp.n_head *
                                      (size_t)dec_splits * (size_t)(2 + hp.head_dim);
                const size_t conv_e = std::max({qkv_e, part_e, pdec_e});
                drop(a.qkv, std::max(qkv_e, qbuf_e) * sizeof(float));
                drop(a.conv_out, conv_e * sizeof(float));
                a.qbuf = a.qkv = b.xn;
                a.partials = a.partials_dec = a.conv_out = b.gate;
            }
        }
    }
    q4x_.qsa.on = q4_hp(hp).idx_kpool > 1 && q4_hp(hp).idx_top_k > 0 && max_seq > q4_hp(hp).idx_top_k
                  && q4_hp(hp).idx_n_head > 0 && !si::env::flag("PF_Q4_NOQSA");
    if (q4x_.qsa.on) {
        q4x_.qsa.max_seq = max_seq;
        // Default on where the f16 read is a hardware conversion; the scalar
        // fallback keeps the f32 mirror unless F16MIR is set explicitly.
        // Stage 2: on by default for the f16 GPU sparse path; it is 6.6%
        // faster on the 2412-token cell with the same 32-token stream and
        // byte-identical selector.  PF_QSA_DEVATTN=0 keeps the host Stage 1.
        q4x_.qsa.devattn = SI_ENV_I32("PF_QSA_DEVATTN", 1) != 0;
        // Early `mixed` D2H + non-blocking `sel` H2D (scheduling only; see
        // qsa_early_mixed).  Default on after validation; =0 restores the old
        // placement and waits so one binary measures both arms.
        q4x_.qsa.early = SI_ENV_I32("PF_QSA_EARLY", 1) != 0;
        // Device indexer projection (step 2): the BF16 GEMV + q norm/RoPE run
        // on the card and only iq/ik come back.  PF_QSA_IDX_DEV=0 restores the
        // host projection (and the `mixed` D2H it reads).
        q4x_.qsa.idx_dev = SI_ENV_I32("PF_QSA_IDX_DEV", 1) != 0;
        // Step 3: device ring/pool + selector.  It needs the device indexer and
        // the device attention the selection feeds, and the canonical selector
        // caps at 512 pools (the shipped model's top_k 2048 / pool 4).
        //
        // The host selector is O(depth): it rescores and top-k's every visible
        // pool per attention layer per decode token, which is the 1M-context
        // decode wall.  The device selector is O(1) host-side but its chain
        // competes with the MoE, so it only wins once the host scan is the
        // larger cost.  Default: host below the threshold, device at/above it.
        //   PF_QSA_SEL_DEV=1        force the device selector at every position
        //   PF_QSA_SEL_DEV=0        force the host selector (pre-change default)
        //   PF_QSA_SEL_DEV_DEPTH=N  auto switch depth; 0/negative disables auto
        //                           (host always).  Unset uses the model
        //                           profile's qsa_sel_dev_depth (qwen4exp 8192).
        // Measured on 2x A770, Qwen4-35B, quiet same-session A/B after the
        // decode round (score/update/top-k fixes + the recorded sparse decode
        // graph): bench 4096 host 21.8 vs device+graph ~21-23 (host still wins),
        // 8192 host 22.1 vs device+graph 20.8 ms/tok (steady 20.5 -> 19.4);
        // 16384 direct 24.6 vs graph 21.1; 16k KV i8 direct 26.5 vs graph 25.0
        // (ntok16; hashes identical).  The crossover moved from 16k (pre-round
        // 1.8/0.8 ms slower at 3.6k/4k) down to ~8k; the device selector is
        // also what the recorded sparse decode graph captures.
        const int kp_cfg = q4_hp(hp).idx_kpool > 1 ? q4_hp(hp).idx_kpool : 4;
        const bool sel_cap = q4_hp(hp).idx_top_k / kp_cfg <= 512 && q4_hp(hp).idx_head_dim <= 256;
        const int sel_env = SI_ENV_I32("PF_QSA_SEL_DEV", -1);
        int sel_depth = 0x7fffffff; // INT_MAX: never switch to the device
        bool sel_want = false;
        if (sel_env < 0) {
            const int d = si::env::i32("PF_QSA_SEL_DEV_DEPTH",
                                       mp_ && mp_->policy.qsa_sel_dev_depth > 0 ? mp_->policy.qsa_sel_dev_depth : 0);
            sel_want = d > 0;
            sel_depth = d > 0 ? d : 0x7fffffff;
        } else if (sel_env != 0) {
            sel_want = true;
            sel_depth = 0; // forced: every decode position
        }
        q4x_.qsa.sel_dev = sel_want && q4x_.qsa.idx_dev && q4x_.qsa.devattn && sel_cap;
        q4x_.qsa.sel_dev_depth = q4x_.qsa.sel_dev ? sel_depth : 0x7fffffff;
        if (sel_want && !q4x_.qsa.sel_dev) {
            si::logf("[q4] QSA: device selector disabled (needs PF_QSA_IDX_DEV, PF_QSA_DEVATTN, "
                            "%d pools <= 512, idx_head_dim %d <= 256)\n",
                    q4_hp(hp).idx_top_k / kp_cfg, q4_hp(hp).idx_head_dim);
        } else if (q4x_.qsa.sel_dev) {
            si::logf("[q4] QSA: device decode selector %s (depth %d)\n",
                    sel_depth == 0 ? "on" : "auto above", sel_depth == 0 ? 0 : sel_depth);
        }
        // PF_QSA_PF_SEL_DEV (default on after validation): the whole sparse-
        // prefill selector on the device.  It is independent of the decode
        // device selector: the device pool is synced back to the host before the
        // host path consumes it (see qsa_idx_sync_host), so decode keeps the
        // proven host selector.  =0 restores the host selector/indexer/update.
        const int pf_sel_env = SI_ENV_I32("PF_QSA_PF_SEL_DEV", 1);
        q4x_.qsa.pf_sel_dev = pf_sel_env != 0 && q4x_.qsa.devattn && sel_cap;
        if (pf_sel_env != 0 && !q4x_.qsa.pf_sel_dev) {
            si::logf("[q4] QSA: device prefill selector disabled (needs PF_QSA_DEVATTN and the same caps)\n");
        }
        // Sparse prefill on the device (the selector stays on the host).  The
        // wave is bounded by kMaxB because the scratch step_info is kMaxB rows.
        q4x_.qsa.pf_dev = SI_ENV_I32("PF_QSA_PF_DEV", 1) != 0;
        // The staged long-context path uses 4 rows/wave: its per-device QSA
        // budget is ~20 MB, so wave 8's 17 MB compact pool plus the staged
        // selector pool did not fit.  The per-layer path keeps e757018's 8.
        // Wave 8 (occupancy-matched split count 32) halves the per-wave
        // selector/gather/combine launches vs wave 4 and measured ~3% faster
        // prefill; the compact pool is only ~10 MiB/card at 1M with i4 KV.
        // Measured on 2x A770 (3099-token prompt, ctx 4096): wave 32 recovered
        // ~2.5% on the sparse chunk (1467 -> 1504 tok/s) with byte-identical
        // output; moderate contexts default to kMaxB, long 1M contexts keep 8.
        const int wave_default = max_seq <= 8192 ? kMaxB : 8;
        q4x_.qsa.pf_wave = std::max(1, std::min(kMaxB, si::env::i32("PF_QSA_PF_WAVE", wave_default)));
        q4x_.qsa.cache.resize((size_t)attn_layers());
        for (auto & v : q4x_.qsa.cache) {
            v.resize((size_t)state_slots_);
        }
        q4x_.qsa.pending.resize((size_t)attn_layers());
        q4x_.qsa.early_ev.resize((size_t)attn_layers());
        q4x_.qsa.idx_slot.resize((size_t)attn_layers());
        // PF_Q4_PP runs two prefill stages on two threads; pre-size every
        // outer QSA vector these per-layer/per-device paths lazily touch so a
        // concurrent first use never reallocates the vector under the other
        // thread.  Inner entries are disjoint by layer/device.
        q4x_.qsa.stage.resize((size_t)attn_layers());
        q4x_.qsa.aux.resize((size_t)attn_layers());
        q4x_.qsa.host_stage.resize(nb);
        q4x_.qsa.idx_dev_buf.resize(nb);
        q4x_.qsa.dev.resize(nb);
        q4x_.qsa.handoff.resize(nb);
        q4x_.qsa.pc_cap.resize((size_t)attn_layers());
        si::logf("[q4] QSA: host indexer, top-%d of %d-key pools (ctx %d > %d)\n", q4_hp(hp).idx_top_k, q4_hp(hp).idx_kpool,
                max_seq, q4_hp(hp).idx_top_k);
        // Choose the selector-state layout from the actual per-device free
        // memory after KV/dense/activation allocations, not a fixed context
        // threshold.  The per-layer layout avoids the host-authoritative pool
        // copies but holds the whole chunk's score scratch (R rows x all
        // pools); the staged layout tiles at kQsaSelRows and keeps only a
        // host mirror.  Only take the per-layer layout when every GPU with
        // attention layers can still hold the full raw expert bank plus the
        // decode head-split half and the bank reserve; otherwise keep staged.
        // PF_QSA_PF_STAGED=0/1 still forces either path for A/B.
        {
            const int per = q4_hp(hp).idx_kpool > 1 ? q4_hp(hp).idx_kpool : 4;
            const size_t ndv = nb;
            std::vector<int> na(ndv, 0);
            for (int al = 0; al < attn_layers(); al++) {
                int dv = attn_dev(al);
                if (dv < 0) {
                    dv = 0;
                }
                if ((size_t)dv < na.size()) {
                    na[(size_t)dv]++;
                }
            }
            int maxna = 0;
            for (int n : na) {
                maxna = std::max(maxna, n);
            }
            const long long npool_ll = (long long)max_seq / (long long)per + 2;
            const size_t npool = (size_t)std::max(1LL, npool_ll);
            const size_t id = (size_t)std::max(1, q4_hp(hp).idx_head_dim);
            const size_t one_pool = npool * id * sizeof(sycl::half);
            const size_t pool_bytes = (size_t)maxna * one_pool;
            const size_t need_keys = (size_t)q4_hp(hp).idx_top_k + (size_t)per + 1;
            const size_t cap_keys = ((need_keys + (size_t)kBlockSize - 1) / (size_t)kBlockSize) * (size_t)kBlockSize;
            const int wave = std::max(1, std::min(kMaxB, q4x_.qsa.pf_wave));
            auto qsa_dev_bytes = [&](size_t dv, bool staged, bool seldev) -> size_t {
                const size_t maxna_d = dv < na.size() ? (size_t)na[dv] : 0;
                size_t bytes = 0;
                if (q4x_.qsa.devattn) {
                    if (seldev) {
                        // Every state slot gets a per-layer f16 selector pool;
                        // slot0 is preallocated and the rest are lazy on first
                        // use, so reserve all of them before sizing the bank.
                        bytes += (size_t)std::max(1, state_slots_) * maxna_d * one_pool;
                    } else if (staged) {
                        bytes += one_pool;
                    } else {
                        bytes += maxna_d * one_pool;
                    }
                }
                if (q4x_.qsa.pf_sel_dev) {
                    const size_t rows = staged ? (size_t)std::min(R, kQsaSelRows) : (size_t)R;
                    bytes += rows * npool * sizeof(float);
                    bytes += rows * 512ull * sizeof(int32_t);
                }
                const size_t dsel_rows = (size_t)std::max(staged ? kQsaSelRows : R, wave);
                bytes += dsel_rows * cap_keys * (size_t)sizeof(int32_t);
                return bytes;
            };
            // Full raw expert bank bytes per device: the baseline the bank
            // will try to retain after QSA/u4/draft/head-split are sized.
            std::vector<size_t> bank_need(ndv, 0), head_need(ndv, 0);
            for (int il = 0; il < hp.n_layer; il++) {
                const int dv = (multi_dev && il < (int)layer_dev_.size()) ? layer_dev_[(size_t)il] : 0;
                if (dv < 0 || (size_t)dv >= ndv) {
                    continue;
                }
                if (multi_dev && (size_t)dv < dev_kind_.size() && dev_kind_[(size_t)dv] == 1) {
                    continue;
                }
                const layer_t & L = m.layers[(size_t)il];
                if (L.moe.ok()) {
                    bank_need[(size_t)dv] += L.moe.bytes();
                }
            }
            if (multi_dev && ndv >= 2 && dev_kind_.size() >= 2 && dev_kind_[0] == 0 && dev_kind_[1] == 0
                && m.output.data && m.output.K == hp.n_embd && m.output.K > 0 && (m.output.K % 32) == 0
                && m.output.N > 1) {
                const bool split_want =
                        si::env::i32("PF_Q4_HEAD_SPLIT", (mp_ && mp_->policy.head_split) ? 1 : 0) != 0;
                if (split_want) {
                    const size_t n_hi = (size_t)m.output.N - (size_t)m.output.N / 2;
                    const size_t K = (size_t)hp.n_embd;
                    // oneDNN grouped int8 plane: int8 values + f16 scale / 32
                    head_need[1] += n_hi * K + (K / 32) * n_hi * sizeof(uint16_t);
                }
            }
            size_t reserve_mb = (size_t)std::max(0, si::env::i32("PF_Q4_BANK_RESERVE_MB", 128));
            const size_t reserve = reserve_mb * 1048576ull;
            auto dev_avail = [&](int dv) -> size_t {
                sycl::queue & qd = dev_queue(dv);
                try {
                    const sycl::device d = qd.get_device();
                    const uint64_t total = d.get_info<sycl::info::device::global_mem_size>();
                    uint64_t freeb = 0;
                    if (d.has(sycl::aspect::ext_intel_free_memory)) {
                        freeb = d.get_info<sycl::ext::intel::info::device::free_memory>();
                    }
                    const size_t own = (size_t)dv < dev_used_bytes_.size() ? dev_used_bytes_[(size_t)dv] : 0;
                    const size_t own_avail = total > own ? (size_t)(total - own) : 0;
                    const bool clamp_on = si::dev::profile_flag(
                            qd, "PF_Q4_BANK_CLAMP", si::dev::for_queue(qd).caps.trust_free_mem != 0);
                    return (freeb && clamp_on) ? (size_t)std::min<uint64_t>(freeb, own_avail) : own_avail;
                } catch (...) {
                    return (size_t)0;
                }
            };
            // The device decode selector needs one per-layer f16 selector pool
            // per state slot.  At 1M/4 slots those lazy slot pools would exceed
            // the VRAM left beside the full expert bank and previously failed
            // mid-request after prefill; gate the auto selector on the same
            // full-bank+reserve headroom and fall back to the host selector
            // (and shared staged prefill pool) when the slots cannot fit.
            // PF_QSA_SEL_DEV=0/1 still forces off/on.
            if (q4x_.qsa.sel_dev && sel_env < 0) {
                bool sel_fit = true;
                bool sel_checked = false;
                for (size_t dv = 0; dv < ndv; dv++) {
                    if (na[dv] <= 0) {
                        continue;
                    }
                    if (multi_dev && dv < dev_kind_.size() && dev_kind_[dv] == 1) {
                        continue;
                    }
                    sel_checked = true;
                    const size_t avail = dev_avail((int)dv);
                    const size_t need = qsa_dev_bytes(dv, true, true) + bank_need[dv] + head_need[dv] + reserve;
                    const bool fit = avail != 0 && avail >= need;
                    sel_fit = sel_fit && fit;
                    si::logf("[q4] QSA: sel_dev check dev %zu: avail %.0f MB, slot pools+qsa %.0f MB, "
                             "full bank %.0f MB, head %.0f MB, reserve %.0f MB -> %s (margin %.0f MB)\n",
                            dv, (double)avail / 1048576.0, (double)qsa_dev_bytes(dv, true, true) / 1048576.0,
                            (double)bank_need[dv] / 1048576.0, (double)head_need[dv] / 1048576.0,
                            (double)reserve / 1048576.0, fit ? "fits" : "host",
                            ((double)avail - (double)need) / 1048576.0);
                }
                if (!(sel_fit && sel_checked)) {
                    q4x_.qsa.sel_dev = false;
                    q4x_.qsa.sel_dev_depth = 0x7fffffff;
                    si::logf("[q4] QSA: device decode selector disabled (PF_QSA_SEL_DEV auto; "
                             "per-slot pools for %d slots do not fit beside full bank) - using host selector\n",
                            state_slots_);
                }
            }
            const int forced = si::env::i32("PF_QSA_PF_STAGED", -1);
            bool use_staged = true;
            if (forced >= 0) {
                use_staged = forced != 0;
            } else {
                bool per_layer_ok = true;
                bool checked = false;
                for (size_t dv = 0; dv < ndv; dv++) {
                    if (na[dv] <= 0) {
                        continue;
                    }
                    if (multi_dev && dv < dev_kind_.size() && dev_kind_[dv] == 1) {
                        continue;
                    }
                    checked = true;
                    const size_t avail = dev_avail((int)dv);
                    const size_t qsa_b = qsa_dev_bytes(dv, false, q4x_.qsa.sel_dev);
                    const size_t need = qsa_b + bank_need[dv] + head_need[dv] + reserve;
                    const bool fit = avail != 0 && avail >= need;
                    per_layer_ok = per_layer_ok && fit;
                    si::logf("[q4] QSA: layout check dev %zu: avail %.0f MB, per-layer qsa %.0f MB, full bank %.0f MB, "
                             "head %.0f MB, reserve %.0f MB -> %s (margin %.0f MB)\n",
                            dv, (double)avail / 1048576.0, (double)qsa_b / 1048576.0,
                            (double)bank_need[dv] / 1048576.0, (double)head_need[dv] / 1048576.0,
                            (double)reserve / 1048576.0, fit ? "fits" : "staged",
                            ((double)avail - (double)need) / 1048576.0);
                }
                use_staged = !(per_layer_ok && checked);
            }
            q4x_.qsa.pf_staged = use_staged;
            si::logf("[q4] QSA: selector pool %s (per-layer pool %.1f MB/card, %s)\n",
                    q4x_.qsa.pf_staged ? "staged per device (long context)" : "per layer",
                    (double)pool_bytes / 1048576.0,
                    forced >= 0 ? "forced by PF_QSA_PF_STAGED" : "dynamic from free memory");
        }
   }

    if (q4x_.qsa.on) {
        // Preallocate the QSA device scratch and the first slot's per-layer
        // selector pools BEFORE the expert bank is sized.  They are compulsory
        // for any long-context sparse prefill/decode, but used to be allocated
        // lazily on the first sparse chunk/token, after q4_alloc_banks had
        // already handed every free byte to the full-residency bank (OOM at
        // depth, or a bank that silently lost slots).  With this order the
        // clamp sees the real footprint.  The remaining slots (max_slots > 1)
        // stay lazy; the deployment uses --max-slots 1.
        const int ndev = multi_dev ? (int)backends_.size() : 1;
        const int kp_cfg = q4_hp(hp).idx_kpool > 1 ? q4_hp(hp).idx_kpool : 4;
        const int npool_all = (int)std::min<long long>((long long)max_seq / kp_cfg + 2, 0x7fffffff);
        for (int dv = 0; dv < ndev; dv++) {
            if (multi_dev && dev_kind_[(size_t)dv] == 1) {
                continue;
            }
            bool has_al = false;
            for (int al = 0; al < attn_layers(); al++) {
                if (attn_dev(al) == dv) {
                    has_al = true;
                    break;
                }
            }
            if (!has_al) {
                continue;
            }
            if (q4x_.qsa.devattn) {
                qsa_devattn_ensure(dv);
            }
            if (q4x_.qsa.pf_sel_dev) {
                qsa_pf_sel_ensure(dv, R, std::max(1, npool_all));
            }
            if (q4x_.qsa.idx_dev) {
                qsa_idx_dev_ensure(dv, R);
            }
            if (q4x_.qsa.devattn && (!q4x_.qsa.pf_staged || q4x_.qsa.sel_dev)) {
                for (int al = 0; al < attn_layers(); al++) {
                    if (attn_dev(al) == dv) {
                        qsa_idx_slot_ensure(al, 0, dv);
                    }
                }
            }
        }
        si::logf("[q4] QSA: preallocated device scratch and slot-0 selector pools\n");
    }
    // PF_Q4_U4_ALL: build the uniform 4-bit gate/up+down device store first;
    // when it covers a device, moe_u4_setup_all() skips those layers.
    q4_setup_uniform_all();
    // Native raw Q4_K/IQ4_XS gate/up kernels supersede the fused u4 gate/up
    // bank on the A770: 512k cold prefill 3775 vs 3704 tok/s, ~1.1 GiB less
    // device memory, and the 1M raw bank now reaches 40/40 full residency with
    // PP (kv-cap 5184).  Default raw on devices with the DPAS OCL profile;
    // PF_Q4_U4BANK=1 forces the fused u4 bank for A/B, =0 stays raw.  Other
    // profiles (or PF_Q4_DPAS_OCL=0) keep the old u4-capability default.
    bool prior_u4_default = false;
    {
        const int nd = multi_dev ? (int)backends_.size() : 1;
        prior_u4_default = true;
        for (int d = 0; d < nd; d++) {
            if (d >= (int)dev_kind_.size() || dev_kind_[(size_t)d] != 0) {
                continue;
            }
            if (!dev_queues_[(size_t)d]) {
                prior_u4_default = false;
                break;
            }
            const sycl::queue & qd = *dev_queues_[(size_t)d];
            if (!si::dev::profile_flag(qd, "PF_Q4_DPAS_OCL",
                                       si::dev::for_queue(qd).moe.dpas_ocl != 0)) {
                prior_u4_default = false;
                break;
            }
        }
    }
    if (si::env::str("PF_Q4_U4BANK") != nullptr || !prior_u4_default) {
        moe_u4_setup_all();
    }
    // Allocate the split LM-head half and prewarm the model-owned MTP draft
    // state (weights + ring + verify buffers) BEFORE the expert bank is sized.
    // The bank uses the remaining free memory, so prewarming first lets it see
    // the real permanent footprint; if the full-resident bank would not fit
    // beside the draft, the KV precision is stepped down before any bank
    // allocation instead of failing later (a failed device allocation during
    // the bank upload can surface as an async UR_RESULT_ERROR_DEVICE_LOST).
    q4_head_split_setup();
    const bool allow_kv_adapt = si::env::i32("PF_KV_MTP_ADAPT", 1) != 0;
    bool mtp_prewarmed = false;
    if (q4_mtp_enabled(*this)) {
        const int prof_k = (mp_ && mp_->policy.mtp_k > 0) ? mp_->policy.mtp_k : 4;
        const int k = std::max(1, std::min(8, si::env::i32("PF_Q4_MTP_K", mtp.mtp_k > 0 ? mtp.mtp_k : prof_k)));
        const int gdev = si::env::i32("PF_Q4_MTP_GPU_DEV", 1);
        q4x_.q4_mtp_no_mem_ = false;
        for (;;) {
            if (q4_mtp_gpu_cache_prewarm(*this, max_seq, gdev, k + 1)) {
                mtp_prewarmed = true;
                break;
            }
            if (!q4x_.q4_mtp_mem_fail_) {
                si::logf("[q4mtp] draft prewarm failed at ctx %d (non-memory error)\n", max_seq);
                break;
            }
            if (!allow_kv_adapt) {
                si::logf("[q4mtp] draft prewarm OOM at ctx %d (PF_KV_MTP_ADAPT=0: keeping KV type %s/%s)\n", max_seq,
                         kv_dtype_name(kv_k_dtype()), kv_dtype_name(kv_v_dtype()));
                break;
            }
            if (!kv_downgrade_for_mtp("MTP draft prewarm")) {
                si::logf("[q4mtp] draft prewarm OOM at ctx %d: no lower KV precision available (at %s/%s)\n", max_seq,
                         kv_dtype_name(kv_k_dtype()), kv_dtype_name(kv_v_dtype()));
                break;
            }
        }
        if (!mtp_prewarmed) {
            si::logf("[q4mtp] draft prewarm failed at ctx %d - MTP requests will fall back to plain decode\n",
                     max_seq);
            q4x_.q4_mtp_no_mem_ = true;
        }
    }
    // PF_Q4_PF_SUPER: allocate the layer-major super-chunk staging buffers
    // before the expert bank is sized, so the bank's free-memory clamp sees
    // them.  Default off: the flag allocates nothing and the existing path is
    // untouched byte-for-byte.
    {
        const int sup_cfg = si::env::i32("PF_Q4_PF_SUPER", 0);
        if (sup_cfg >= 2 * kMaxT && !cpu_mode) {
            const int nd = multi_dev ? (int)backends_.size() : 1;
            q4x_.q4_super_.assign((size_t)nd, {});
            bool ok = true;
            for (int d = 0; d < nd && ok; d++) {
                if (multi_dev && d < (int)dev_kind_.size() && dev_kind_[(size_t)d] == 1) {
                    continue;
                }
                auto & sb = q4x_.q4_super_[(size_t)d];
                try {
                    sb.res = (float *)dev_alloc_on(d, (size_t)sup_cfg * (size_t)hc_dim * sizeof(float));
                    sb.mixed = (float *)dev_alloc_on(d, (size_t)sup_cfg * (size_t)hp.n_embd * sizeof(float));
                    sb.routed = (float *)dev_alloc_on(d, (size_t)sup_cfg * (size_t)hp.n_embd * sizeof(float));
                    sb.wts = (float *)dev_alloc_on(d, (size_t)sup_cfg * (size_t)hp.n_expert_used * sizeof(float));
                    sb.inj = (float *)dev_alloc_on(d, (size_t)sup_cfg * (size_t)q4_hp(hp).hc_mult * sizeof(float));
                    sb.ids = (int32_t *)dev_alloc_on(d, (size_t)sup_cfg * (size_t)hp.n_expert_used * sizeof(int32_t));
                    sb.batch_active = (int32_t *)dev_alloc_on(d, 2 * (size_t)(hp.n_expert + 2) * sizeof(int32_t));
                    sb.batch_nact = (int32_t *)dev_alloc_on(d, 2 * sizeof(int32_t));
                    sb.tile_prefix = (int32_t *)dev_alloc_on(d, 2 * (size_t)(hp.n_expert + 2) * sizeof(int32_t));
                    const int R_rows = kMaxB * kMaxT;
                    const int max_sub = (sup_cfg + R_rows - 1) / R_rows + 1;
                    const int off_stride = ((hp.n_expert + 1 + 3) / 4) * 4;
                    sb.max_sub = max_sub;
                    sb.sub_tok_xq = (int8_t *)dev_alloc_on(
                        d, (size_t)max_sub * (size_t)R_rows * (size_t)hp.n_embd * sizeof(int8_t));
                    sb.sub_tok_asa = (uint16_t *)dev_alloc_on(
                        d, (size_t)max_sub * (size_t)R_rows * (size_t)(hp.n_embd / 32) * sizeof(uint16_t));
                    sb.sub_tok_xs = (float *)dev_alloc_on(
                        d, (size_t)max_sub * (size_t)R_rows * (size_t)(hp.n_embd / 32) * sizeof(float));
                    sb.sub_off = (int32_t *)dev_alloc_on(d, (size_t)max_sub * (size_t)off_stride * sizeof(int32_t));
                    sb.sub_pair = (int32_t *)dev_alloc_on(
                        d, (size_t)max_sub * (size_t)R_rows * (size_t)hp.n_expert_used * sizeof(int32_t));
                } catch (...) {
                    ok = false;
                }
            }
            if (ok) {
                q4x_.q4_super_ids_ =
                        (int32_t *)sycl::malloc_host((size_t)sup_cfg * (size_t)hp.n_expert_used * sizeof(int32_t), q);
                if (!q4x_.q4_super_ids_) {
                    ok = false;
                }
            }
            if (ok) {
                q4x_.q4_super_S_ = sup_cfg;
                const double mb =
                        (double)((size_t)sup_cfg * ((size_t)hc_dim + 2 * (size_t)hp.n_embd + (size_t)hp.n_expert_used
                                                    + (size_t)q4_hp(hp).hc_mult)
                                  * sizeof(float))
                        / (1024.0 * 1024.0);
                si::logf("[q4pfs] super-chunk staging: S=%d %.1f MiB/card + %.0f KiB ids\n", sup_cfg, mb,
                        (double)(size_t)sup_cfg * (size_t)hp.n_expert_used * 4.0 / 1024.0);
            } else {
                si::logf("[q4pfs] super-chunk staging allocation failed - PF_Q4_PF_SUPER disabled\n");
                for (int d = 0; d < nd; d++) {
                    auto & sb = q4x_.q4_super_[(size_t)d];
                    sycl::queue & qd = dev_queue(d);
                    if (sb.res) sycl::free(sb.res, qd);
                    if (sb.mixed) sycl::free(sb.mixed, qd);
                    if (sb.routed) sycl::free(sb.routed, qd);
                    if (sb.wts) sycl::free(sb.wts, qd);
                    if (sb.inj) sycl::free(sb.inj, qd);
                    if (sb.ids) sycl::free(sb.ids, qd);
                    if (sb.batch_active) sycl::free(sb.batch_active, qd);
                    if (sb.batch_nact) sycl::free(sb.batch_nact, qd);
                    if (sb.tile_prefix) sycl::free(sb.tile_prefix, qd);
                    if (sb.sub_tok_xq) sycl::free(sb.sub_tok_xq, qd);
                    if (sb.sub_tok_asa) sycl::free(sb.sub_tok_asa, qd);
                    if (sb.sub_tok_xs) sycl::free(sb.sub_tok_xs, qd);
                    if (sb.sub_off) sycl::free(sb.sub_off, qd);
                    if (sb.sub_pair) sycl::free(sb.sub_pair, qd);
                }
                if (q4x_.q4_super_ids_) {
                    sycl::free(q4x_.q4_super_ids_, q);
                    q4x_.q4_super_ids_ = nullptr;
                }
                q4x_.q4_super_.clear();
                q4x_.q4_super_S_ = 0;
            }
        }
    }
    // Size the expert bank.  When MTP is prewarmed (and in the auto full-bank
    // configuration), q4_alloc_banks() returns before allocating anything if
    // the full-resident bank does not fit; step the KV precision down and
    // retry, which frees exactly the memory needed without importing partial
    // expert coverage or touching the already-built MTP state.
    q4x_.q4_bank_require_full_ = mtp_prewarmed;
    for (;;) {
        q4x_.q4_bank_short_ = false;
        q4_alloc_banks();
        if (!q4x_.q4_bank_short_) {
            break;
        }
        if (allow_kv_adapt && kv_downgrade_for_mtp("MTP/full expert bank memory")) {
            continue;
        }
        if (mtp_prewarmed) {
            q4_mtp_gpu_cache_free(*this);
            mtp_prewarmed = false;
            q4x_.q4_mtp_no_mem_ = true;
            q4x_.q4_bank_require_full_ = false;
            si::logf("[q4mtp] MTP draft disabled: full expert bank does not fit beside it at ctx %d - plain decode\n",
                     max_seq);
            continue;
        }
        // No MTP allocation left to release and no lower KV precision: accept
        // the normal auto bank (may be partial on a card that cannot hold it).
        q4x_.q4_bank_require_full_ = false;
        q4x_.q4_bank_short_ = false;
        q4_alloc_banks();
        break;
    }
    q4x_.q4_bank_require_full_ = false;
    {
        // On-demand u4 slot banks are built inside q4_alloc_banks(), after
        // moe_u4_setup_all() has already run; they run the same fused
        // gate/up+silu+quant and GEMV fallbacks and need the same scratch.
        const int nd = multi_dev ? (int)backends_.size() : 1;
        std::vector<bool> need((size_t)nd, false);
        for (size_t il = 0; il < q4x_.q4_bank_layer_.size(); il++) {
            const bool slots = q4x_.q4_bank_layer_[il].u4_slots;
            const int dev = multi_dev ? layer_dev_[(size_t)il] : 0;
            if (dev < 0 || (size_t)dev >= need.size()) {
                continue;
            }
            if (slots) {
                need[(size_t)dev] = true;
                continue;
            }
            // Native raw gate/up (Q4_K/IQ4_XS OCL DPAS + raw decode fused
            // gate/up+silu+quant, plus the existing raw Q5_K paths) consumes
            // the same CSR scratch; allocate it for any raw-banked layer on a
            // device with the DPAS OCL profile so a raw-only configuration
            // does not silently fall back to the tiled/grouped paths.
            const qwen4exp_state::q4_bank_t & bl = q4x_.q4_bank_layer_[il];
            const uint32_t gt = (size_t)il < m.layers.size() ? m.layers[(size_t)il].moe.gate_exps.type : 0;
            const bool raw_gu = bl.g && bl.u && !bl.u4 && (gt == 12 || gt == 13 || gt == 23);
            if (!raw_gu) {
                continue;
            }
            sycl::queue & qd = dev_queue(dev);
            if (si::dev::profile_flag(qd, "PF_Q4_DPAS_OCL", si::dev::for_queue(qd).moe.dpas_ocl != 0)) {
                need[(size_t)dev] = true;
            }
        }
        const bool xmx3 = si::env::i32("PF_Q4_XMX", 0) == 3;
        for (int d = 0; d < nd; d++) {
            if (need[(size_t)d]) {
                moe_bank_scratch_alloc(d, /*need_u4=*/true, /*need_gather=*/false,
                                       xmx3 ? hp.n_embd : hp.n_ff_exp, /*need_corr=*/xmx3);
            }
        }
    }
    q4_build_down_i8();
    if (q4_hp(hp).ple_layer >= 0 && q4_hp(hp).ple_head_dim > 0) {
        q4x_.engram_cache_.init(m, q4_model(m).ple_table, q4_hp(hp).ple_head_dim, q4x_.engram_ram_mb_,
                               q4_ple_engram_options(q4x_.engram_ram_mb_));
    }
    if (q4_hp(hp).ple_layer >= 0) {
        const int hist_rows = (q4_hp(hp).ple_conv - 1) * q4_hp(hp).ple_ngram;
        q4x_.q4_ple_hist_ = (float *)sycl::malloc_host((size_t)state_slots_ * hist_rows * hc_dim * sizeof(float), q);
        q4x_.q4_ple_nhist_ = (int32_t *)sycl::malloc_host((size_t)state_slots_ * sizeof(int32_t), q);
        q4x_.q4_ple_emb_ = (float *)sycl::malloc_host((size_t)R * hp.n_embd * sizeof(float), q);
        q4x_.q4_ple_key_ = (float *)sycl::malloc_host((size_t)R * hc_dim * sizeof(float), q);
        q4x_.q4_ple_val_ = (float *)sycl::malloc_host((size_t)R * hp.n_embd * sizeof(float), q);
        q4x_.q4_ple_gate_ = (float *)sycl::malloc_host((size_t)R * q4_hp(hp).hc_mult * sizeof(float), q);
        q4x_.q4_ple_a_ = (float *)sycl::malloc_host((size_t)R * hc_dim * sizeof(float), q);
        q4x_.q4_ple_b_ = (float *)sycl::malloc_host((size_t)R * hc_dim * sizeof(float), q);
        q4x_.q4_ple_prev_ = (int32_t *)sycl::malloc_host((size_t)state_slots_ * 8 * sizeof(int32_t), q);
        q4x_.q4_ple_wdev_ = (float *)sycl::malloc_device((size_t)(3 + q4_hp(hp).ple_conv) * hc_dim * sizeof(float), q);
        q4x_.q4_ple_present_ = true;
        std::memset(q4x_.q4_ple_hist_, 0, (size_t)state_slots_ * hist_rows * hc_dim * sizeof(float));
        std::memset(q4x_.q4_ple_nhist_, 0, (size_t)state_slots_ * sizeof(int32_t));
        for (int i = 0; i < state_slots_ * 8; i++) {
            q4x_.q4_ple_prev_[i] = q4_hp(hp).ple_eos;
        }
        if (si::env::i32("PF_Q4_PLE_XACT", 1) != 0) {
            const int pl = q4_hp(hp).ple_layer;
            qwen4exp_layer & PL = q4_layer(m.layers[(size_t)pl]);
            const int pdev = multi_dev ? (int)layer_dev_[(size_t)pl] : 0;
            const bool dev_ok = !cpu_mode && pdev >= 0 && (!multi_dev || dev_kind_[(size_t)pdev] == 0);
            if (dev_ok && si::cpu_best_isa() == si::cpu_isa::avx512 && PL.ple.key.type == 30
                && PL.ple.value.type == 30 && PL.ple.key.K == hp.n_embd && PL.ple.value.K == hp.n_embd
                && (hp.n_embd % 256) == 0 && PL.ple.key.N > 0 && PL.ple.value.N > 0) {
                const size_t kb = (size_t)hp.n_embd * 2 * (size_t)PL.ple.key.N;
                const size_t vb = (size_t)hp.n_embd * 2 * (size_t)PL.ple.value.N;
                sycl::queue & pq = dev_queue(pdev);
                void * raw = sycl::malloc_device(kb + vb, pq);
                if (raw) {
                    pq.memcpy(raw, PL.ple.key.data, kb);
                    pq.memcpy((char *)raw + kb, PL.ple.value.data, vb);
                    pq.wait();
                    q4x_.q4_ple_raw_ = raw;
                    q4x_.q4_ple_raw_dev_ = pdev;
                    q4x_.q4_ple_key_bytes_ = kb;
                    if ((size_t)pdev >= dev_used_bytes_.size()) {
                        dev_used_bytes_.resize((size_t)pdev + 1, 0);
                    }
                    dev_used_bytes_[(size_t)pdev] += kb + vb;
                }
            }
        }
    }
    // Prefix-cache extras (PLE history + QSA pool/ring) live in host vectors
    // indexed by the generic checkpoint slot.
    q4_pc_alloc();
}

// Decode LM head split across two GPUs (model_profile::policy.head_split).
// The head's logits are row-independent, so device 1 keeps the upper half of
// the int8 store (add_weight_blocks from the GGUF rows) and device 0 reuses the
// lower half of its existing full store through i8_grp_seg::wsc_stride.  Each
// card runs the same M=1 grouped-int8 GEMV and (pure-greedy) its own partial
// argmax, writing device-local logits so neither the head write nor the argmax
// crosses PCIe.  Bit-identical to the single-card head per row; only the two
// (idx, val) pairs cross back and are combined with the same lowest-index tie
// rule as mtp_argmax_launch.
void engine::q4_head_split_setup() {
    q4x_.q4_head_split_ = false;
    q4x_.q4_head_split_ready_ = false;
    const bool want = si::env::i32("PF_Q4_HEAD_SPLIT", (mp_ && mp_->policy.head_split) ? 1 : 0) != 0;
    if (!want || !multi_dev || backends_.size() < 2 || cpu_mode) {
        return;
    }
    if ((int)dev_kind_.size() < 2 || dev_kind_[0] != 0 || dev_kind_[1] != 0 || !dev_queues_[0] || !dev_queues_[1]) {
        return;
    }
    const hparams & hp = m.hp;
    if (!m.output.data || m.output.data == m.tok_embd.data || m.output.K != hp.n_embd || m.output.K <= 0
        || (m.output.K % 32) != 0 || m.output.N <= 1) {
        return;
    }
    dnnl_gemm * D0 = dnnl_for(0);
    dnnl_gemm * D1 = dnnl_for(1);
    if (!D0 || !D1) {
        return;
    }
    // Only when the int8 head is the active decode head: a native u4/k5/cb4
    // head store (PF_HEAD_U4 default) has its own decode GEMV and is left
    // untouched (the split would change the head's precision class).
    if (D0->has_weight_w4(m.output.data) || D0->has_weight_k5(m.output.data)
        || D0->has_weight_cb4(m.output.data)) {
        return;
    }
    const int8_t * lo_w8 = nullptr;
    const uint16_t * lo_wsc = nullptr;
    int wk = 0, wn = 0;
    if (!D0->weight_i8_group_planes(m.output.data, &lo_w8, &lo_wsc, &wk, &wn) || !lo_w8 || !lo_wsc
        || wk != hp.n_embd || wn != (int)m.output.N) {
        return;
    }
    const int N = (int)m.output.N;
    const int half = N / 2;
    const int n_hi = N - half;
    const size_t rb = quant_row_bytes(m.output.type, m.output.K);
    const void * srcs[1] = {(const char *)m.output.data + (size_t)half * rb};
    const int rows[1] = {n_hi};
    const size_t before = D1->weight_bytes();
    bool ok = false;
    try {
        ok = D1->add_weight_blocks(&q4x_.q4_head_hi_key_, srcs, rows, 1, m.output.type, m.output.K, n_hi,
                                   /*lazy=*/true);
    } catch (...) {
        ok = false;
    }
    if (!ok) {
        si::logf("[q4] head split: device 1 half store registration failed - keeping the single-card head\n");
        return;
    }
    const int8_t * hi_w8 = nullptr;
    const uint16_t * hi_wsc = nullptr;
    int hk = 0, hn = 0;
    if (!D1->weight_i8_group_planes(&q4x_.q4_head_hi_key_, &hi_w8, &hi_wsc, &hk, &hn) || !hi_w8 || !hi_wsc
        || hk != hp.n_embd || hn != n_hi) {
        si::logf("[q4] head split: device 1 half store plane lookup failed - keeping the single-card head\n");
        return;
    }
    const int n_embd = hp.n_embd;
    void * mhi = dev_alloc_on(1, (size_t)n_embd * sizeof(float));
    void * llo = dev_alloc_on(0, (size_t)half * sizeof(float));
    void * lhi = dev_alloc_on(1, (size_t)n_hi * sizeof(float));
    void * ail = dev_alloc_on(0, sizeof(int32_t));
    void * aih = dev_alloc_on(1, sizeof(int32_t));
    void * avl = dev_alloc_on(0, sizeof(float));
    void * avh = dev_alloc_on(1, sizeof(float));
    float * mhost = sycl::malloc_host<float>((size_t)n_embd, q);
    int32_t * hl = sycl::malloc_host<int32_t>(1, q);
    int32_t * hh = sycl::malloc_host<int32_t>(1, q);
    float * hvl = sycl::malloc_host<float>(1, q);
    float * hvh = sycl::malloc_host<float>(1, q);
    if (!mhi || !llo || !lhi || !ail || !aih || !avl || !avh || !mhost || !hl || !hh || !hvl || !hvh) {
        return;
    }
    q4x_.q4_head_mixed_hi_ = (float *)mhi;
    q4x_.q4_head_logits_lo_ = (float *)llo;
    q4x_.q4_head_logits_hi_ = (float *)lhi;
    q4x_.q4_head_am_idx_lo_ = (int32_t *)ail;
    q4x_.q4_head_am_idx_hi_ = (int32_t *)aih;
    q4x_.q4_head_am_val_lo_ = (float *)avl;
    q4x_.q4_head_am_val_hi_ = (float *)avh;
    q4x_.q4_head_mixed_host_ = mhost;
    q4x_.q4_head_am_host_lo_ = hl;
    q4x_.q4_head_am_host_hi_ = hh;
    q4x_.q4_head_amv_host_lo_ = hvl;
    q4x_.q4_head_amv_host_hi_ = hvh;
    q4x_.q4_head_lo_w8_ = lo_w8;
    q4x_.q4_head_lo_wsc_ = lo_wsc;
    q4x_.q4_head_hi_w8_ = hi_w8;
    q4x_.q4_head_hi_wsc_ = hi_wsc;
    q4x_.q4_head_half_ = half;
    if ((size_t)1 >= dev_used_bytes_.size()) {
        dev_used_bytes_.resize(2, 0);
    }
    dev_used_bytes_[1] += D1->weight_bytes() - before;
    q4x_.q4_head_split_ = true;
    q4x_.q4_head_split_ready_ = true;
    si::logf("[q4] decode LM head split across 2 GPUs: %d + %d rows (%.0f MiB extra on dev 1)\n", half, n_hi,
            (D1->weight_bytes() - before) / (1024.0 * 1024.0));
}

void engine::q4_head_split_submit(int n_tok) {
    if (!q4x_.q4_head_split_ready_ || n_tok != 1 || !multi_dev || backends_.size() < 2) {
        return;
    }
    const hparams & hp = m.hp;
    const int n_embd = hp.n_embd;
    const int N = (int)m.output.N;
    const int half = q4x_.q4_head_half_;
    const int n_hi = N - half;
    sycl::queue & q0 = dev_queue(0);
    sycl::queue & q1 = dev_queue(1);
    qwen4exp_state::q4_bufs & b0 = q4x_.q4b_[0];
    // mixed lives on device 0 after the final HC mixer; one 8 KiB host hop
    // hands it to device 1.  The blocking D2H copy also waits for the mixer.
    q0.memcpy(q4x_.q4_head_mixed_host_, b0.mixed, (size_t)n_embd * sizeof(float)).wait();
    q1.memcpy(q4x_.q4_head_mixed_hi_, q4x_.q4_head_mixed_host_, (size_t)n_embd * sizeof(float));
    // Pure greedy takes the two partial argmaxes into device-local logits.
    // Any path that later fetches logits (sampling, logprobs, tests) has each
    // card write its half straight into the host-USM d_logits row, so no
    // post-sync gather runs; the 500 KiB halves overlap with the GEMV.
    const bool greedy = dec_argmax_dev_;
    float * out_lo = greedy ? q4x_.q4_head_logits_lo_ : d_logits;
    float * out_hi = greedy ? q4x_.q4_head_logits_hi_ : d_logits + half;
    i8_grp_seg sho{q4x_.q4_head_hi_w8_, q4x_.q4_head_hi_wsc_, n_hi, out_hi, n_hi, 1.0f, nullptr, 0};
    i8_grp_quant_gemv_fast_launch(q1, &sho, 1, n_hi, q4x_.q4_head_mixed_hi_, nullptr, n_embd, 0.f);
    i8_grp_seg slo{q4x_.q4_head_lo_w8_, q4x_.q4_head_lo_wsc_, half, out_lo, half, 1.0f, nullptr, N};
    i8_grp_quant_gemv_fast_launch(q0, &slo, 1, half, b0.mixed, nullptr, n_embd, 0.f);
    if (greedy) {
        mtp_argmax_launch(q0, q4x_.q4_head_logits_lo_, half, q4x_.q4_head_am_idx_lo_, q4x_.q4_head_am_val_lo_, 1);
        mtp_argmax_launch(q1, q4x_.q4_head_logits_hi_, n_hi, q4x_.q4_head_am_idx_hi_, q4x_.q4_head_am_val_hi_, 1);
        q0.memcpy(q4x_.q4_head_am_host_lo_, q4x_.q4_head_am_idx_lo_, sizeof(int32_t));
        q0.memcpy(q4x_.q4_head_amv_host_lo_, q4x_.q4_head_am_val_lo_, sizeof(float));
        q1.memcpy(q4x_.q4_head_am_host_hi_, q4x_.q4_head_am_idx_hi_, sizeof(int32_t));
        q1.memcpy(q4x_.q4_head_amv_host_hi_, q4x_.q4_head_am_val_hi_, sizeof(float));
    }
    q4x_.q4_head_split_step_ = true;
    q4x_.q4_head_split_step_greedy_ = greedy;
}

void engine::q4_head_split_finish() {
    if (!q4x_.q4_head_split_step_) {
        return;
    }
    if (q4x_.q4_head_split_step_greedy_) {
        const int half = q4x_.q4_head_half_;
        const int i0 = *q4x_.q4_head_am_host_lo_;
        const float v0 = *q4x_.q4_head_amv_host_lo_;
        const int i1 = *q4x_.q4_head_am_host_hi_ + half;
        const float v1 = *q4x_.q4_head_amv_host_hi_;
        const int best = (v1 > v0) ? i1 : i0;
        std::memcpy(h_logits, &best, sizeof(int32_t));
    }
    q4x_.q4_head_split_step_ = false;
}

// The routed bank, the routers and the shared expert are read from the host
// mmap on every token.  A cold 4 KB fault per page costs ~2 us, and at 1.4 GB
// of expert traffic per token that is hundreds of ms even when the file is in
// the page cache; page_out_host deliberately leaves these pages mapped but
// says nothing about *populating* them.  Touch one byte per page once, in
// parallel, after the page release has decided which tensors are host-side.
void engine::q4_prefault() {
    if (const char * e = si::env::str("PF_Q4_PREFAULT")) {
        if (e[0] == '0' && e[1] == '\0') {
            return; // default on; PF_Q4_PREFAULT=0 disables
        }
    }
    std::vector<std::pair<const char *, size_t>> ranges;
    // The tensor sizes are not stored on layer_t, so map each data pointer to
    // its GGUF record once.  Resolving the size at `add` time (rather than in a
    // second pass) lets the skip path account for what it avoids.
    std::unordered_map<const void *, size_t> sz;
    for (const auto & t : m.gguf.tensors) {
        sz[t.data] = t.nbytes();
    }
    size_t total = 0, skipped = 0;
    auto bytes_of = [&](const void * p) -> size_t {
        if (!p) {
            return 0;
        }
        auto it = sz.find(p);
        return it == sz.end() ? 0 : it->second;
    };
    auto add = [&](const void * p) {
        const size_t n = bytes_of(p);
        if (n) {
            ranges.push_back({(const char *)p, n});
            total += n;
        }
    };
    auto skip = [&](const void * p) { skipped += bytes_of(p); };
    // PF_Q4_PREFAULT_ALL=1 restores the pre-skip behaviour (every range
    // touched) for the A/B.
    const bool prefaul_all = si::env::flag("PF_Q4_PREFAULT_ALL");
    const bool have_pin = !q4x_.q4_pin_src_.empty();
    const bool host_router = si::env::flag("PF_Q4_HOSTROUTER");
    // PF_Q4_PLE_PREFAULT: the 26.8 GiB PLE table is NOT in the ranges below (it
    // is gathered 16 rows/token from a 320M-row namespace, so every row is a
    // first touch).  Without this every decode token takes ~16 MAJOR faults,
    // i.e. 16 random 4 KiB disk reads; touching the table once turns them into
    // page-cache hits.  Costs 26.8 GiB of (reclaimable, file-backed) RSS at
    // startup; off by default.
    if (q4_model(m).ple_table.data && si::env::flag("PF_Q4_PLE_PREFAULT")) {
        add(q4_model(m).ple_table.data);
    }
    for (int il = 0; il < m.hp.n_layer; il++) {
        const layer_t & L = m.layers[(size_t)il];
        const bool host_layer =
            !multi_dev || layer_dev_[(size_t)il] < 0 || dev_kind_[(size_t)layer_dev_[(size_t)il]] == 1;
        // A banked layer's expert planes are in the pinned source (read by the
        // H2D copies and the calibration), so its mmap pages are not a host
        // consumer: touching them here just re-reads what the pinned copy has
        // already pulled from disk.  A non-banked layer still runs its routed
        // experts on the host out of the mmap, so it keeps the prefault.
        const qwen4exp_state::q4_bank_t & b = q4x_.q4_bank_layer_[(size_t)il];
        const bool pinned_layer = have_pin && b.hg && b.hu && b.hd;
        // A full-residency layer owns every expert on the card even after its
        // init-only pinned source has been released (q4_alloc_banks).
        const bool full_layer = b.g && il < (int)q4x_.q4_full_.size() && q4x_.q4_full_[(size_t)il] != 0;
        if ((pinned_layer || full_layer) && !prefaul_all) {
            skip(L.moe.gate_exps.data);
            skip(L.moe.up_exps.data);
            skip(L.moe.down_exps.data);
        } else {
            add(L.moe.gate_exps.data);
            add(L.moe.up_exps.data);
            add(L.moe.down_exps.data);
        }
        // The router is a device tensor on a GPU layer (wptr(dev, gate_inp));
        // only a CPU partition or the PF_Q4_HOSTROUTER fallback reads it here.
        if (host_layer || host_router || prefaul_all) {
            add(L.moe.gate_inp);
        } else {
            skip(L.moe.gate_inp);
        }
        // The shared expert is a normal device tensor on a GPU layer.
        if (host_layer || prefaul_all) {
            add(L.ffn_gate.data);
            add(L.ffn_up.data);
            add(L.ffn_down.data);
        } else {
            skip(L.ffn_gate.data);
            skip(L.ffn_up.data);
            skip(L.ffn_down.data);
        }
        if (q4_layer(L).ple.ok()) {
            // key/value are the GPU GEMVs' weights on a GPU layer; the conv and
            // the norms are read by the host PLE epilogue on every step.
            if (host_layer || prefaul_all) {
                add(q4_layer(L).ple.key.data);
                add(q4_layer(L).ple.value.data);
            } else {
                skip(q4_layer(L).ple.key.data);
                skip(q4_layer(L).ple.value.data);
            }
            add(q4_layer(L).ple.conv);
        }
        if (q4_layer(L).idx.ok()) {
            // the host QSA indexer projects from these on every step, whatever
            // the layer's device
            add(q4_layer(L).idx.q_proj.data);
            add(q4_layer(L).idx.k_proj.data);
            add(q4_layer(L).idx.q_norm);
            add(q4_layer(L).idx.k_norm);
        }
        if (!host_layer) {
            continue; // dense trunk is on a device and already uploaded
        }
        add(q4_layer(L).hc_attn.norm);
        add(q4_layer(L).hc_attn.down.data);
        add(q4_layer(L).hc_attn.up.data);
        add(q4_layer(L).hc_attn.inject.data);
        add(q4_layer(L).hc_ffn.norm);
        add(q4_layer(L).hc_ffn.down.data);
        add(q4_layer(L).hc_ffn.up.data);
        add(q4_layer(L).hc_ffn.inject.data);
        if (L.recurrent) {
            add(L.wqkv.data);
            add(L.wgate.data);
            add(L.ssm_beta.data);
            add(L.ssm_alpha.data);
            add(L.ssm_out.data);
            add(L.ssm_a);
            add(L.ssm_dt);
            add(L.ssm_norm);
            add(L.ssm_conv1d);
        } else {
            add(L.wq.data);
            add(L.wk.data);
            add(L.wv.data);
            add(L.wo.data);
            add(L.q_norm);
            add(L.k_norm);
        }
    }
    const double t0 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    std::atomic<size_t> next{0};
    std::atomic<unsigned long long> acc{0};
    const int nt = std::max(1, std::min(16, (int)std::thread::hardware_concurrency()));
    std::vector<std::thread> th;
    for (int w = 0; w < nt; w++) {
        th.emplace_back([&] {
            unsigned long long a = 0;
            for (;;) {
                const size_t i = next.fetch_add(1);
                if (i >= ranges.size()) {
                    break;
                }
                const char * p = ranges[i].first;
                const size_t n = ranges[i].second;
                for (size_t off = 0; off < n; off += 4096) {
                    a += (unsigned char)p[off];
                }
            }
            acc.fetch_add(a);
        });
    }
    for (auto & t : th) {
        t.join();
    }
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() - t0;
    si::logf(
            "[q4] prefaulted %.1f GiB of host-side weights in %.1f s (%llu) [skipped %.1f GiB already pinned/device]\n",
            (double)total / (1024.0 * 1024.0 * 1024.0), dt, acc.load(), (double)skipped / (1024.0 * 1024.0 * 1024.0));
}

void engine::q4_zero_state(int slot) {
    const hparams & hp = m.hp;
    if (slot < 0 || slot >= state_slots_) {
        return;
    }
    if (q4x_.q4_ple_hist_) {
        const int hist_rows = (q4_hp(hp).ple_conv - 1) * q4_hp(hp).ple_ngram;
        const int hc_dim = q4_hp(hp).hc_mult * hp.n_embd;
        std::memset(q4x_.q4_ple_hist_ + (size_t)slot * hist_rows * hc_dim, 0, (size_t)hist_rows * hc_dim * sizeof(float));
        q4x_.q4_ple_nhist_[slot] = 0;
        for (int j = 0; j < 8; j++) {
            q4x_.q4_ple_prev_[(size_t)slot * 8 + j] = q4_hp(hp).ple_eos;
        }
    }
}

// ---- qwen4exp prefix-cache extras -----------------------------------------
//
// See the declaration in engine.h.  The generic checkpoint pool only carries the
// GDN/conv state; a qwen4exp resume also needs the PLE rolling history and the
// QSA indexer pool/ring.  Both are host state and are indexed by the same
// checkpoint slot, so the RAM/disk tiers simply append them to the serialized
// blob (pc_serialize_state).
void engine::q4_pc_alloc() {
    if (!hc_fwd() || !pc_enabled) {
        return;
    }
    q4x_.q4_pc_ple_.resize((size_t)std::max(pc_max_states, 0));
    q4x_.q4_pc_qsa_.resize((size_t)std::max(pc_max_states, 0));
    // Pre-size the per-attention-layer outer vectors so the two PF_Q4_PP stage
    // threads can fill disjoint layers of one checkpoint without reallocating
    // (or resizing) the shared vector under each other.
    for (auto & s : q4x_.q4_pc_qsa_) {
        s.pool.resize((size_t)attn_layers());
        s.ring.resize((size_t)attn_layers());
    }
}

void engine::q4_pc_clear(int st) {
    if (st < 0) {
        return;
    }
    if ((size_t)st < q4x_.q4_pc_ple_.size()) {
        q4x_.q4_pc_ple_[(size_t)st].valid = false;
    }
    if ((size_t)st < q4x_.q4_pc_qsa_.size()) {
        qwen4exp_state::q4_pc_qsa_state & s = q4x_.q4_pc_qsa_[(size_t)st];
        s.valid = false;
        // Clear the inner rows (keeping the outer layer vectors allocated) so a
        // later finalize can tell that every attention layer really wrote this
        // checkpoint, rather than accepting a stale row from the slot's previous
        // use.
        for (auto & v : s.pool) {
            v.clear();
        }
        for (auto & v : s.ring) {
            v.clear();
        }
    }
}

size_t engine::q4_pc_extra_floats(int depth_blocks) const {
    if (!hc_fwd()) {
        return 0;
    }
    const hparams & hp = m.hp;
    size_t n = 0;
    if (q4x_.q4_ple_present_) {
        const int hist_rows = (q4_hp(hp).ple_conv - 1) * q4_hp(hp).ple_ngram;
        n += (size_t)hist_rows * (size_t)(q4_hp(hp).hc_mult * hp.n_embd);
        n += 8 + 1; // previous-token ring + nhist
    }
    if (q4x_.qsa.on && depth_blocks > 0) {
        const int kp = q4_hp(hp).idx_kpool > 1 ? q4_hp(hp).idx_kpool : 4;
        const size_t np = (size_t)(depth_blocks * kBlockSize) / (size_t)kp;
        n += (size_t)attn_layers() * (np * (size_t)q4_hp(hp).idx_head_dim + (size_t)kp * (size_t)q4_hp(hp).idx_head_dim);
    }
    return n;
}

void engine::q4_pc_ple_store(const step_info & info, int slot, int base_pos, int n_tok, const int32_t * toks,
                             const float * hist_before, int nhist_before, const int32_t * prev_before,
                             const float * normed) {
    const hparams & hp = m.hp;
    if (!q4x_.q4_ple_hist_ || !normed || slot < 0 || slot >= state_slots_) {
        return;
    }
    const int hr = (q4_hp(hp).ple_conv - 1) * q4_hp(hp).ple_ngram;
    const int hc_dim = q4_hp(hp).hc_mult * hp.n_embd;
    const int ng = q4_hp(hp).ple_ngram;
    // Boundaries completed by this chunk: positions base_pos+kBlockSize ..
    // base_pos+n_tok (inclusive), all multiples of kBlockSize.
    for (int p = base_pos + kBlockSize; p <= base_pos + n_tok; p += kBlockSize) {
        const int st = info.pc_row_slot[(p / kBlockSize) % kPcMapLen];
        if (st < 0 || (size_t)st >= q4x_.q4_pc_ple_.size()) {
            continue;
        }
        qwen4exp_state::q4_pc_ple_state & s = q4x_.q4_pc_ple_[(size_t)st];
        s.hist.assign((size_t)hr * (size_t)hc_dim, 0.f);
        s.prev.assign((size_t)std::max(0, ng - 1), q4_hp(hp).ple_eos);
        // The history at a boundary is the last min(p, hist_rows) normalised
        // rows ending at p-1 (the right-aligned invariant cpu_q4_ple_apply
        // maintains).  Rows in this chunk come from `normed`; older ones from
        // the pre-call copy of the slot's history.
        const int valid = std::min(p, hr);
        for (int k = 0; k < valid; k++) {
            const int tp = p - valid + k;
            const float * src = nullptr;
            if (tp >= base_pos) {
                src = normed + (size_t)(tp - base_pos) * (size_t)hc_dim;
            } else {
                const int idx = hr - nhist_before + (tp - (base_pos - nhist_before));
                if (idx >= 0 && idx < hr && hist_before) {
                    src = hist_before + (size_t)idx * (size_t)hc_dim;
                }
            }
            float * dst = s.hist.data() + (size_t)(hr - valid + k) * (size_t)hc_dim;
            if (src) {
                std::memcpy(dst, src, (size_t)hc_dim * sizeof(float));
            }
        }
        s.nhist = valid;
        // Previous-token ring at the boundary: the last ngram-1 token ids.
        for (int j = 0; j < ng - 1; j++) {
            const int tp = p - (ng - 1) + j;
            int32_t v = q4_hp(hp).ple_eos;
            if (tp >= base_pos) {
                v = (tp - base_pos < n_tok && toks) ? toks[tp - base_pos] : q4_hp(hp).ple_eos;
            } else {
                const int idx = tp - (base_pos - (ng - 1));
                if (idx >= 0 && idx < ng - 1 && prev_before) {
                    v = prev_before[idx];
                }
            }
            s.prev[(size_t)j] = v;
        }
        s.valid = true;
    }
}

void engine::q4_pc_qsa_store(int st, int a, const float * pool, int n_pool, const float * ring) {
    if (st < 0 || (size_t)st >= q4x_.q4_pc_qsa_.size() || a < 0) {
        return;
    }
    const hparams & hp = m.hp;
    const int id = q4_hp(hp).idx_head_dim;
    const int kp = q4_hp(hp).idx_kpool > 1 ? q4_hp(hp).idx_kpool : 4;
    qwen4exp_state::q4_pc_qsa_state & s = q4x_.q4_pc_qsa_[(size_t)st];
    if (a >= (int)s.pool.size() || a >= (int)s.ring.size()) {
        return;
    }
    s.pool[(size_t)a].assign(pool, pool + (size_t)std::max(n_pool, 0) * (size_t)id);
    s.ring[(size_t)a].assign(ring, ring + (size_t)kp * (size_t)id);
    // The validity bit is set by q4_pc_finalize after both pipeline stages
    // (or the serial forward) have finished; writing it here would race.
}

void engine::q4_pc_finalize(const step_info & info, int end_pos) {
    if (!pc_enabled || !q4x_.qsa.on || !info.pc_active || end_pos <= 0 || (end_pos % kBlockSize) != 0) {
        return;
    }
    const int st = info.pc_row_slot[(end_pos / kBlockSize) % kPcMapLen];
    if (st < 0 || (size_t)st >= q4x_.q4_pc_qsa_.size()) {
        return;
    }
    const bool pcdbg = si::env::flag("PF_Q4_PCDBG");
    auto dsum = [](const float * p, size_t n) {
        double s = 0.0;
        for (size_t i = 0; i < n; i += 17) {
            s += (double)p[i];
        }
        return s;
    };
    if (q4x_.q4_ple_hist_ && (size_t)st < q4x_.q4_pc_ple_.size() && !q4x_.q4_pc_ple_[(size_t)st].valid) {
        if (pcdbg) si::logf("[q4pcd] finalize st=%d end=%d PLE INVALID\n", st, end_pos);
        return;
    }
    qwen4exp_state::q4_pc_qsa_state & s = q4x_.q4_pc_qsa_[(size_t)st];
    int nempty = 0;
    for (int a = 0; a < attn_layers(); a++) {
        if (a >= (int)s.pool.size() || a >= (int)s.ring.size() || s.pool[(size_t)a].empty()
            || s.ring[(size_t)a].empty()) {
            nempty++;
        }
    }
    if (nempty || (int)s.pool.size() < attn_layers() || (int)s.ring.size() < attn_layers()) {
        if (pcdbg) si::logf("[q4pcd] finalize st=%d end=%d QSA INVALID nempty=%d sizes=%zu/%zu\n", st, end_pos,
                             nempty, s.pool.size(), s.ring.size());
        return;
    }
    if (pcdbg) {
        const float * gs = d_pc_states + (size_t)st * pc_state_floats;
        const qwen4exp_state::q4_pc_ple_state & pl = q4x_.q4_pc_ple_[(size_t)st];
        double psum = 0, qs = 0, qr = 0;
        if (pl.valid) for (size_t i = 0; i < pl.hist.size(); i += 17) psum += pl.hist[i];
        for (int a = 0; a < attn_layers(); a++) {
            qs += dsum(s.pool[(size_t)a].data(), s.pool[(size_t)a].size());
            qr += dsum(s.ring[(size_t)a].data(), s.ring[(size_t)a].size());
        }
        si::logf("[q4pcd] finalize st=%d end=%d PLE valid=%d nhist=%d psum=%.6g first=%.6g | QSA poolsum=%.6g ringsum=%.6g npo0=%zu | GDN sum=%.6g\n",
                st, end_pos, (int)pl.valid, pl.nhist, psum, pl.valid && !pl.hist.empty() ? pl.hist[0] : 0.f, qs, qr,
                s.pool[0].size(), dsum(gs, std::min(pc_state_floats, (size_t)4096)));
    }
    s.valid = true;
}

void engine::q4_pc_restore(int slot, int st, int depth_blocks) {
    if (!hc_fwd() || slot < 0 || slot >= state_slots_) {
        return;
    }
    if (q4x_.q4_ple_hist_ && st >= 0 && (size_t)st < q4x_.q4_pc_ple_.size()) {
        const qwen4exp_state::q4_pc_ple_state & s = q4x_.q4_pc_ple_[(size_t)st];
        if (s.valid) {
            const int hr = (q4_hp(m.hp).ple_conv - 1) * q4_hp(m.hp).ple_ngram;
            const int hc_dim = q4_hp(m.hp).hc_mult * m.hp.n_embd;
            std::memcpy(q4x_.q4_ple_hist_ + (size_t)slot * hr * hc_dim, s.hist.data(),
                        (size_t)hr * hc_dim * sizeof(float));
            q4x_.q4_ple_nhist_[slot] = s.nhist;
            for (int j = 0; j < 8; j++) {
                q4x_.q4_ple_prev_[(size_t)slot * 8 + j] = j < (int)s.prev.size() ? s.prev[(size_t)j] : q4_hp(m.hp).ple_eos;
            }
        } else {
            // A checkpoint without PLE state cannot carry a previous
            // sequence's history into the resumed suffix: start clean.
            const int hr = (q4_hp(m.hp).ple_conv - 1) * q4_hp(m.hp).ple_ngram;
            const int hc_dim = q4_hp(m.hp).hc_mult * m.hp.n_embd;
            std::memset(q4x_.q4_ple_hist_ + (size_t)slot * hr * hc_dim, 0,
                        (size_t)hr * hc_dim * sizeof(float));
            q4x_.q4_ple_nhist_[slot] = 0;
            for (int j = 0; j < 8; j++) {
                q4x_.q4_ple_prev_[(size_t)slot * 8 + j] = q4_hp(m.hp).ple_eos;
            }
        }
    }
    const bool pcdbg = si::env::flag("PF_Q4_PCDBG");
    if (pcdbg) {
        double ps = 0.0;
        if (st >= 0 && (size_t)st < q4x_.q4_pc_ple_.size() && q4x_.q4_pc_ple_[(size_t)st].valid) {
            const auto & hv = q4x_.q4_pc_ple_[(size_t)st].hist;
            for (size_t i = 0; i < hv.size(); i += 17) ps += (double)hv[i];
        }
        const float * gs = st >= 0 ? d_pc_states + (size_t)st * pc_state_floats : nullptr;
        double gsum = 0.0;
        if (gs) for (size_t i = 0; i < std::min(pc_state_floats, (size_t)4096); i += 17) gsum += gs[i];
        si::logf("[q4pcd] restore st=%d depth=%d PLE psum=%.6g first=%.6g | GDN sum=%.6g\n", st, depth_blocks, ps,
                (st >= 0 && q4x_.q4_pc_ple_[(size_t)st].valid && !q4x_.q4_pc_ple_[(size_t)st].hist.empty())
                        ? q4x_.q4_pc_ple_[(size_t)st].hist[0]
                        : 0.f,
                gsum);
    }
    if (!q4x_.qsa.on) {
        return;
    }
    // Drop whatever this slot held for a previous sequence (pool, ring, device
    // copies, deferred updates) before installing the checkpoint.
    qsa_reset_slot(slot);
    const hparams & hp = m.hp;
    const int id = q4_hp(hp).idx_head_dim;
    const int kp = q4_hp(hp).idx_kpool > 1 ? q4_hp(hp).idx_kpool : 4;
    const int np_restore = depth_blocks * kBlockSize / kp;
    if (st >= 0 && (size_t)st < q4x_.q4_pc_qsa_.size() && q4x_.q4_pc_qsa_[(size_t)st].valid) {
        const qwen4exp_state::q4_pc_qsa_state & s = q4x_.q4_pc_qsa_[(size_t)st];
        for (int a = 0; a < attn_layers() && a < (int)s.pool.size(); a++) {
            if (s.pool[(size_t)a].empty()) {
                continue;
            }
            auto & layers = q4x_.qsa.cache[(size_t)a];
            if (slot >= (int)layers.size()) {
                continue;
            }
            auto & sp = layers[(size_t)slot];
            if (!sp) {
                sp = std::make_unique<qsa_state::slot_state>();
            }
            sp->pool.assign(((size_t)q4x_.qsa.max_seq / (size_t)kp + 1) * (size_t)id, 0.f);
            sp->ring.assign((size_t)kp * (size_t)id, 0.f);
            const size_t np = std::min<size_t>((size_t)np_restore, s.pool[(size_t)a].size() / (size_t)id);
            std::memcpy(sp->pool.data(), s.pool[(size_t)a].data(), np * (size_t)id * sizeof(float));
            if (s.ring[(size_t)a].size() >= (size_t)kp * (size_t)id) {
                std::memcpy(sp->ring.data(), s.ring[(size_t)a].data(), (size_t)kp * (size_t)id * sizeof(float));
            } else {
                std::memset(sp->ring.data(), 0, (size_t)kp * (size_t)id * sizeof(float));
            }
            sp->n_pool = (int)np;
        }
    } else {
        // A checkpoint from a run without QSA state cannot be resumed with the
        // selector: the pool for the prefix would be all zeros.  q4x_.qsa.on is a
        // process-level decision, so this should be unreachable; keep the slot
        // empty rather than resurrect stale rows from an earlier sequence.
        for (int a = 0; a < attn_layers(); a++) {
            if (slot < (int)q4x_.qsa.cache[(size_t)a].size()) {
                q4x_.qsa.cache[(size_t)a][(size_t)slot].reset();
            }
        }
    }
    if (pcdbg && st >= 0 && (size_t)st < q4x_.q4_pc_qsa_.size() && q4x_.q4_pc_qsa_[(size_t)st].valid) {
        const auto & qs = q4x_.q4_pc_qsa_[(size_t)st];
        double ps = 0, rs = 0;
        for (int a = 0; a < (int)qs.pool.size(); a++) {
            for (size_t i = 0; i < qs.pool[(size_t)a].size(); i += 17) ps += (double)qs.pool[(size_t)a][i];
            for (size_t i = 0; i < qs.ring[(size_t)a].size(); i += 17) rs += (double)qs.ring[(size_t)a][i];
        }
        si::logf("[q4pcd] restore QSA valid=1 poolsum=%.6g ringsum=%.6g npo0=%zu\n", ps, rs,
                qs.pool.empty() ? (size_t)0 : qs.pool[0].size());
    }
    // The main K/V needs no restore: the host attention reads the restored
    // paged blocks and the device attention gathers from them.  Only the
    // selector's pool/ring above is host state.
}

void engine::q4_prefill_common(const std::vector<int> & toks, int slot, int n, int start, const mm_prompt * mm,
                               prefill_watch * watch) {
    const hparams & hp = m.hp;
    const int hc_dim = q4_hp(hp).hc_mult * hp.n_embd;
    const bool cap_res_on = q4x_.q4_cap_res_ != nullptr && q4x_.q4_cap_hc_dim_ == hc_dim;
    // Pinned staging for the MTP residual capture: a device->pageable D2H runs
    // at ~1 GB/s and stalled the PP stage-1 worker for ~1.9 s over a 64k prompt;
    // device->pinned + host memcpy cuts that to the PCIe rate.
    float * cap_pin = nullptr;
    if (cap_res_on) {
        cap_pin = (float *)sycl::malloc_host((size_t)kMaxB * (size_t)kMaxT * (size_t)hc_dim * sizeof(float), q);
    }
    struct cap_pin_guard {
        float * p;
        sycl::queue & qq;
        ~cap_pin_guard() {
            if (p) {
                sycl::free(p, qq);
            }
        }
    } cap_pin_raii{cap_pin, q};
    auto cap_residual = [&](int rows, int abs_pos) {
        if (!cap_res_on || rows <= 0) {
            return;
        }
        const int fd = multi_dev ? (int)layer_dev_[(size_t)hp.n_layer - 1] : 0;
        const float * src = q4x_.q4b_[(size_t)fd].res;
        float * dst = q4x_.q4_cap_res_ + (size_t)abs_pos * (size_t)hc_dim;
        const size_t bytes = (size_t)rows * (size_t)hc_dim * sizeof(float);
        if (multi_dev && fd >= 0 && (size_t)fd < dev_kind_.size() && dev_kind_[(size_t)fd] == 1) {
            std::memcpy(dst, src, bytes);
        } else if (cap_pin && bytes <= (size_t)kMaxB * (size_t)kMaxT * (size_t)hc_dim * sizeof(float)) {
            sycl::queue & qc = multi_dev ? dev_queue(fd) : q;
            qc.memcpy(cap_pin, src, bytes).wait();
            std::memcpy(dst, cap_pin, bytes);
        } else {
            sycl::queue & qc = multi_dev ? dev_queue(fd) : q;
            qc.memcpy(dst, src, bytes).wait();
        }
    };
    // The CPU kernels do not bound their loops by row_nr, so a partial last row
    // in the mode-2 layout would process padding tokens (and pollute the KV and
    // the GDN state).  Full kMaxT rows go through mode 2; the < kMaxT tail goes
    // through mode 1, which is a single row of exactly `rem` tokens.
    //
    // Multimodal: the M-RoPE / image-row arrays are flat per token (`row*kMaxT
    // + t` is the token index within the chunk), so the same row layout carries
    // an image block that spans rows.  The position budget is already baked
    // into mm->mrope by mm_expand_prompt; this only slices it per chunk.
    const float * mm_embd = nullptr;
    if (mm) {
        mm_embd = mm->d_embd ? mm->d_embd : (mm->embd.empty() ? nullptr : d_img_embd);
        if (!mm_embd && mm->n_img > 0) {
            throw std::runtime_error("multimodal: prompt has media rows but no encoder output "
                                     "(image/video need --mmproj, audio needs --audio-mmproj)");
        }
    }
    const char * pfc = si::env::str("PF_Q4_PF_CHUNK");
    // The per-expert bank used to need small chunks because a chunk's active
    // set had to fit its slots; the two-pass batching in q4_forward removes
    // that constraint, and with it the reason to shrink the chunk.  Measured
    // on a 480-token prompt, all-GPU map, --moe-vram-mb 16000 (R=124), steady
    // repeat: 64-token chunks 25.5 s, 128 20.3, 256 16.8, 512/1024 (one
    // forward) 14.0 - because every extra chunk boundary re-uploads the
    // experts its first batch does not find resident.  So the bank keeps the
    // large batch the whole-layer bank and the host path already use, and
    // PF_Q4_PF_CHUNK stays as the A/B override.
    int CH = (mp_ && mp_->policy.prefill_chunk > 0) ? mp_->policy.prefill_chunk : (kMaxB * kMaxT);
    if (q4x_.q4_hot_ && pfc) {
        CH = std::max(kMaxT, atoi(pfc));
    }
    CH = std::max(kMaxT, (CH / kMaxT) * kMaxT);
    const int R = std::min(kMaxB * kMaxT, CH);
    // The generic prefix-cache capture targets pf_info_ when a multi-device
    // pipeline owns the chunk; the q4 path always fills d_info directly.
    pf_info_ = nullptr;
    // Prefix-cache capture is per internal chunk, and each chunk is *committed*
    // before the next one starts.  Waiting for the scheduler's commit after the
    // whole prompt would leave every chunk's checkpoint pending (owner -1), so
    // the state pool could not recycle its slots and only the first chunk would
    // ever be checkpointed.  Committing here also advances the hash chain so the
    // next chunk's capture sees the preceding blocks as registered.
    auto pc_capture = [&](int cpos, int cn, bool aligned, step_info * inf, int tag) {
        if (!pc_enabled || slot < 0 || slot >= state_slots_ || !pc_slot_[slot].tracking) {
            return;
        }
        // A resume is only exact at a cold chunk boundary, so checkpoint the
        // chunk's *last* boundary and nothing narrower.  Capturing the deepest
        // eight boundaries of every chunk would steal the previous chunk's
        // end checkpoint (the only resumable one) as the prompt advances.
        if (!aligned) {
            return;
        }
        // Keep only the boundaries that survive the fixed checkpoint-slot
        // budget (the latest pc_max_states grid boundaries of this prompt).
        // Earlier boundaries would be evicted by later ones before the prompt
        // finishes, so capturing them only repeats full QSA/PLE/GDN state
        // snapshots for nothing on a long prompt.
        if (pc_max_states > 0) {
            const int grid = pc_chunk_tokens();
            const int end_pos = cpos + cn;
            if (grid > 0 && (end_pos % grid) == 0) {
                const int total_b = (start + n) / grid;
                const int b = end_pos / grid;
                if (total_b - b >= pc_max_states) {
                    return;
                }
            }
        }
        pc_capture_begin(slot, toks, cpos, cpos, cn, /*single_boundary=*/true, tag, inf);
    };
    auto pc_commit_chunk = [&](int done_abs, step_info * inf, int tag) {
        if (!pc_enabled || slot < 0 || slot >= state_slots_ || !pc_slot_[slot].tracking) {
            return;
        }
        // Both PF_Q4_PP stage threads (or the single serial thread) have
        // finished writing this chunk's state when commit runs: publish the
        // QSA checkpoint and clear the per-forward active flag before reusing
        // the parity step_info.
        if (inf) {
            q4_pc_finalize(*inf, done_abs);
            inf->pc_active = 0;
        }
        const int need_blocks = (done_abs + kBlockSize - 1) / kBlockSize;
        std::vector<int> blocks((size_t)std::max(need_blocks, 1));
        for (int i = 0; i < need_blocks; i++) {
            blocks[(size_t)i] = h_tables[(size_t)slot * (size_t)max_blocks + (size_t)i];
        }
        pc_commit(slot, toks, blocks, done_abs, tag);
    };
    int done = 0;
    if (watch) {
        watch->total.store(start + n, std::memory_order_relaxed);
        watch->done.store(start, std::memory_order_relaxed);
    }
    si::prefill_progress pfp(n, si::env::i32("PF_PF_PROGRESS", 1) != 0);
    // ---- PF_Q4_PF_SUPER: layer-major super-chunk (experimental) ----------
    // Off by default.  When enabled and the configuration matches the gated
    // 104 GiB qwen4exp partial-bank geometry, run up to PF_Q4_PF_SUPER tokens
    // per layer-major super-chunk: each layer walks all sub-batches through
    // the existing R-row kernels and uploads each active expert once for the
    // whole super chunk.  Anything outside the gates falls back to the
    // existing chunk/PP path with no state changes.
    if (q4x_.q4_super_S_ > 0) {
        bool super_ok = true;
        const char * why = "";
        const int sup_S = q4x_.q4_super_S_;
        if (mm) { super_ok = false; why = "multimodal"; }
        else if (pc_enabled) {
            const int grid = pc_chunk_tokens();
            const bool tracking = slot >= 0 && slot < state_slots_ && pc_slot_[slot].tracking;
            if (tracking && (!d_pc_states || grid <= 0 || grid != R || (start % grid) != 0)) {
                super_ok = false; why = "prefix-cache grid";
            }
        }
        else if (cap_res_on) { super_ok = false; why = "residual-capture"; }
        else if (q4x_.q4_verify_on_ || (mtp.mtp_on && !(mp_ && mp_->spec.mtp_owned)) || draft_requested_
                 || q4_mtp_enabled(*this)) { super_ok = false; why = "mtp/verify"; }
        else if (cpu_mode) { super_ok = false; why = "cpu"; }
        else if (si::env::flag("PF_Q4_HOSTROUTER") || si::env::i32("PF_Q4_IDS_HOST", 1) == 0
                 || si::env::flag("PF_Q4_HIST") || si::env::i32("PF_Q4_CAL", 0) != 0
                 || si::env::str("PF_Q4_FFCMP") != nullptr || si::env::flag("PF_Q4_NO_SHGPU")
                 || si::env::flag("PF_Q4_ABL_NOGEMV") || si::env::flag("PF_Q4_ABL_NOMIX")
                 || si::env::flag("PF_Q4_ABL_NOEXP") || si::env::flag("PF_Q4_ABL_NOSH")
                 || si::env::flag("PF_Q4_NOPLE")) { super_ok = false; why = "diagnostic/ablation env"; }
        else if (hp.n_embd != 2560 || q4_hp(hp).hc_mult != 4 || q4_hp(hp).hc_low_rank != 320) {
            super_ok = false; why = "geometry"; }
        else if (!q4x_.q4_hot_ || q4x_.q4_sm_host_.size() < (size_t)hp.n_layer * (size_t)hp.n_expert) {
            super_ok = false; why = "no hot bank"; }
        else if (layer_dev_.size() < (size_t)hp.n_layer || layer_dev_[0] != 0) {
            super_ok = false; why = "layer map";
        }
        else {
            for (int il = 0; il < hp.n_layer && super_ok; il++) {
                const int dv = multi_dev ? layer_dev_[(size_t)il] : 0;
                if (dv < 0 || (multi_dev && (size_t)dv < dev_kind_.size() && dev_kind_[(size_t)dv] == 1)) {
                    super_ok = false; why = "cpu layer";
                    break;
                }
                if ((size_t)il >= q4x_.q4_bank_layer_.size() || (size_t)il >= q4x_.q4_full_.size()) {
                    super_ok = false; why = "no bank";
                    break;
                }
                const qwen4exp_state::q4_bank_t & bk = q4x_.q4_bank_layer_[(size_t)il];
                if (q4x_.q4_full_[(size_t)il] || !bk.g || !bk.u || !bk.d || bk.r <= 0 || !bk.sm || bk.u4
                    || bk.u4_slots || bk.d_i8) {
                    super_ok = false; why = "unsupported bank";
                    break;
                }
                if (dv >= (int)q4x_.q4_super_.size() || !q4x_.q4_super_[(size_t)dv].res) {
                    super_ok = false; why = "no staging";
                    break;
                }
            }
        }
        if (!super_ok) {
            static bool warned = false;
            if (!warned) {
                warned = true;
                si::logf("[q4pfs] super-chunk disabled (%s) - using existing prefill path\n", why);
            }
        } else {
            const int R_sup = std::min(kMaxB * kMaxT, CH);
            while (done < n) {
                if (watch && watch->cancel && watch->cancel->load(std::memory_order_relaxed)) {
                    break;
                }
                int total = std::min(sup_S, n - done);
                // Leave the < kMaxT remainder to the normal tail path: it
                // keeps the super chunk on the canonical mode-2 sub-batch grid
                // (PC cold/warm stream parity) and avoids a mode-1 sub-batch.
                // Folding a 16..31 token tail is blocked on a canonical
                // arithmetic difference between the super-tail post path and
                // the chunked single-pass tail (see design 4.2.2).
                const int tmod = total % kMaxT;
                if (tmod > 0) {
                    total -= tmod;
                }
                if (total <= R_sup) {
                    break; // one sub-batch: no upload amortization; existing path handles it
                }
                // PC-on: capture the 1024-grid sub-batch boundaries inside this
                // super chunk (the layer-major pass snapshots state exactly when
                // each layer finishes the sub-batch ending at that boundary).
                bool sup_pc = false;
                std::vector<int> pc_targets;
                if (pc_enabled && slot >= 0 && slot < state_slots_ && pc_slot_[slot].tracking) {
                    const int grid = pc_chunk_tokens();
                    if (d_pc_states && grid > 0 && grid == R && ((start + done) % grid) == 0) {
                        const int chunk_start = start + done;
                        const int last_b = ((chunk_start + total) / grid);
                        const int first_b = chunk_start / grid + 1;
                        const int total_b = (start + n) / grid;
                        int keep_from = first_b;
                        if (pc_max_states > 0) {
                            const int min_b = total_b - pc_max_states + 1;
                            if (min_b > keep_from) {
                                keep_from = min_b;
                            }
                        }
                        if (last_b >= keep_from && keep_from >= first_b) {
                            const int pos0 = (keep_from - 1) * grid;
                            pc_capture_begin(slot, toks, pos0, pos0, last_b * grid - pos0, /*single_boundary=*/true,
                                             -1, d_info, grid);
                            if (d_info->pc_active) {
                                sup_pc = true;
                                for (int b = keep_from; b <= last_b; b++) {
                                    pc_targets.push_back(b * grid);
                                }
                                // pc_capture_begin clears only the boundary span
                                // up to the last grid target; clear the rest of
                                // this super chunk's span so later sub-batches
                                // cannot snapshot into a target slot through a
                                // stale pc_row_slot entry.
                                std::vector<int> tst;
                                tst.reserve(pc_targets.size());
                                for (int B : pc_targets) {
                                    tst.push_back(d_info->pc_row_slot[(B / kBlockSize) % kPcMapLen]);
                                }
                                for (int b = chunk_start / kBlockSize; b <= (chunk_start + total) / kBlockSize; b++) {
                                    d_info->pc_row_slot[b % kPcMapLen] = -1;
                                }
                                for (size_t j = 0; j < pc_targets.size(); j++) {
                                    d_info->pc_row_slot[(pc_targets[j] / kBlockSize) % kPcMapLen] = tst[j];
                                }
                            }
                        }
                    }
                }
                q4x_.q4_super_pc_active_ = sup_pc;
                q4_super_run(toks, slot, n, start + done, total, watch);
                if (q4x_.q4_super_cancelled_) {
                    q4x_.q4_super_pc_active_ = false;
                    if (sup_pc) {
                        pc_release_pending(-1);
                    }
                    if (watch) {
                        watch->done.store(start + done, std::memory_order_relaxed);
                    }
                    return;
                }
                if (sup_pc) {
                    step_info pc_inf = *d_info;
                    pc_inf.pc_active = 1;
                    std::vector<int> tst;
                    tst.reserve(pc_targets.size());
                    for (int B : pc_targets) {
                        tst.push_back(pc_inf.pc_row_slot[(B / kBlockSize) % kPcMapLen]);
                    }
                    for (int i = 0; i < kPcMapLen; i++) {
                        pc_inf.pc_row_slot[i] = -1;
                    }
                    for (size_t j = 0; j < pc_targets.size(); j++) {
                        pc_inf.pc_row_slot[(pc_targets[j] / kBlockSize) % kPcMapLen] = tst[j];
                    }
                    for (int B : pc_targets) {
                        q4_pc_finalize(pc_inf, B);
                    }
                    pc_commit_chunk(start + done + total, &pc_inf, -1);
                    d_info->pc_active = 0;
                }
                q4x_.q4_super_pc_active_ = false;
                done += total;
                if (watch) {
                    watch->done.store(start + done, std::memory_order_relaxed);
                }
                pfp.report(done, done == n);
            }
        }
    }
    // ---- PF_Q4_PP: two-stage micro-batch prefill pipeline ----------------
    // The layer map 0-19:gpu.0,20-39:gpu.1 makes the serial forward run the
    // two halves one after the other (one card idle in each half).  Here
    // gpu.0 runs chunk k+1's embed + layers [0,split) while gpu.1 runs chunk
    // k's layers [split,n_layer) (+ the head on the last chunk).  At most two
    // chunks are in flight: each stage drains its own queue before releasing
    // its parity slot (step_info + pinned boundary residual), and the two
    // stage threads synchronise only on the boundary handoff.
    if (done == 0) {
        // Default is auto-on for eligible configurations; PF_Q4_PP=0 disables
        // it and PF_Q4_PP=1 forces it past the auto-only short-prompt
        // heuristic.  Every hard safety gate still falls back to the serial
        // loop below.
        const q4pp::policy pp_pol = q4pp::parse_policy(si::env::str("PF_Q4_PP"));
        q4pp::gate_input pp_g;
        pp_g.multi_dev = multi_dev;
        pp_g.cpu_mode = cpu_mode;
        pp_g.mm = mm != nullptr;
        pp_g.slot = slot;
        pp_g.state_slots = state_slots_;
        pp_g.mtp_active = mtp.mtp_on && !(mp_ && mp_->spec.mtp_owned);
        pp_g.draft_requested = draft_requested_;
        pp_g.q4_mtp_enabled = q4_mtp_enabled(*this);
        pp_g.verify_on = q4x_.q4_verify_on_;
        pp_g.scoring = score_active_;
        pp_g.two_gpu = backends_.size() == 2 && dev_kind_.size() >= 2 && dev_kind_[0] == 0
                       && dev_kind_[1] == 0;
        auto dense_key = [&](int dv, const wt & t) -> const void * {
            if (!t.data || !dnnl_for(dv)) {
                return nullptr;
            }
            dnnl_gemm * D = dnnl_for(dv);
            if (D->has_weight(t.data)) {
                return t.data;
            }
            const void * kd = wkey(dv, t.data);
            if (kd && kd != t.data && D->has_weight(kd)) {
                return kd;
            }
            return nullptr;
        };
        pp_g.split = layer_dev_.size() >= (size_t)hp.n_layer
                         ? q4pp::split_index(layer_dev_.data(), hp.n_layer)
                         : -1;
        if (q4_hp(hp).ple_layer >= 0 && pp_g.split > 0 && q4_hp(hp).ple_layer >= pp_g.split) {
            pp_g.ple_split_ok = false;
        }
        pp_g.host_router = si::env::flag("PF_Q4_HOSTROUTER");
        pp_g.hist = si::env::flag("PF_Q4_HIST");
        pp_g.ffcmp = si::env::str("PF_Q4_FFCMP") != nullptr;
        pp_g.no_shgpu = si::env::flag("PF_Q4_NO_SHGPU");
        pp_g.pref_dev_ids = si::env::i32("PF_Q4_PREF_DEV_IDS", 1) != 0;
        pp_g.ablation = si::env::flag("PF_Q4_ABL_NOGEMV") || si::env::flag("PF_Q4_ABL_NOMIX")
                        || si::env::flag("PF_Q4_ABL_NOEXP") || si::env::flag("PF_Q4_ABL_NOSH")
                        || si::env::flag("PF_Q4_NOPLE");
        pp_g.all_full_bank = q4x_.q4_bank_layer_.size() >= (size_t)hp.n_layer;
        for (int il = 0; il < hp.n_layer && pp_g.all_full_bank; il++) {
            if ((size_t)il >= q4x_.q4_full_.size() || !q4x_.q4_full_[(size_t)il]) {
                pp_g.all_full_bank = false;
            }
        }
        // Native dense stores (Q8_0 lossless grouped planes, BF16, Q5_K/...)
        // and the legacy oneDNN int8 fallback store are both per-device GPU
        // stores, so either satisfies the gate.  Every dense tensor a stage
        // thread can consume must be backed by one of them; otherwise a fallback
        // raw GEMV would read a weight whose host pages were released, or a host
        // shared-expert fallback would use the engine's single q4_host_mix_/
        // q4_moe_sh_/q4_moe_shout_ scratch (not stage-safe).
        bool dense_ok = (dnnl_for(0) != nullptr) && (dnnl_for(1) != nullptr)
                        && layer_dev_.size() >= (size_t)hp.n_layer;
        bool native_ok = dense_ok && q4x_.q4_dense_native_.size() >= 2 && q4x_.q4_dense_native_[0]
                         && q4x_.q4_dense_native_[1];
        bool shared_ok = dense_ok;
        auto check_dense = [&](int dv, const wt & t) {
            if (!t.data) {
                return;
            }
            const void * k = dense_key(dv, t);
            if (!k) {
                dense_ok = false;
                native_ok = false;
                return;
            }
            if (!dnnl_for(dv)->has_weight_native(k)) {
                native_ok = false;
            }
        };
        for (int il = 0; il < hp.n_layer; il++) {
            const int dv = layer_dev_.size() > (size_t)il ? layer_dev_[(size_t)il] : 0;
            layer_t & L = m.layers[(size_t)il];
            layer_t::wl wls[7];
            const int nw = L.lay_wts(wls, /*with_w8t=*/false);
            for (int i = 0; i < nw; i++) {
                check_dense(dv, *wls[i].w);
            }
            if (L.recurrent) {
                check_dense(dv, L.ssm_beta);
                check_dense(dv, L.ssm_alpha);
            }
            if (L.extras) {
                L.extras->visit_dense_wts([&](const wt & t) { check_dense(dv, t); });
            }
            if (!dense_key(dv, L.ffn_gate) || !dense_key(dv, L.ffn_up) || !dense_key(dv, L.ffn_down)) {
                shared_ok = false;
            }
        }
        pp_g.has_dense_store = dense_ok;
        pp_g.all_shared_dense = shared_ok;
        pp_g.dense_native = dense_ok && native_ok;
        int pp_chunk = si::env::i32("PF_Q4_PP_CHUNK", 1024);
        pp_chunk = (pp_chunk / kMaxT) * kMaxT;
        if (pp_chunk < kMaxT) {
            pp_chunk = kMaxT;
        }
        if (pp_chunk > R) {
            pp_chunk = R;
        }
        // Prefix-cache checkpoints live on the cold chunk grid and a resume
        // replays the suffix with the same chunk M as the cold run.  Keep the
        // default chunk (== R == the policy prefill grid); a different PP
        // chunk falls back to the serial path rather than capturing states on
        // a grid the cache cannot resume.
        pp_g.pc_enabled = pc_enabled;
        pp_g.pc_grid = pc_chunk_tokens();
        pp_g.pp_chunk = pp_chunk;
        pp_g.R = R;
        const q4pp::gate_result pp_dec = q4pp::evaluate(pp_pol, pp_g, n, kMaxT);
        if (pp_dec.why == q4pp::reason::pc_grid) {
            si::logf("[q4pp] prefix cache requires the cold chunk grid (chunk=%d R=%d grid=%d) - serial fallback\n",
                    pp_chunk, R, pc_chunk_tokens());
        }
        if (pp_dec.run) {
            const int pp_split = pp_g.split;
            std::vector<q4pp::chunk> pchunks = q4pp::make_chunks(n, pp_chunk, kMaxT);
            int pp_off = pchunks.empty() ? 0 : pchunks.back().off + pchunks.back().len;
            if (!pchunks.empty()) {
                const size_t pp_needed = (size_t)pp_chunk * (size_t)hc_dim;
                if (q4x_.q4_pp_res_elems_ < pp_needed) {
                    float * nb[2] = {nullptr, nullptr};
                    for (int i = 0; i < 2; i++) {
                        nb[i] = (float *)sycl::malloc_host(pp_needed * sizeof(float), q);
                        if (!nb[i]) {
                            for (int j = 0; j < i; j++) {
                                sycl::free(nb[j], q);
                            }
                            throw std::runtime_error("qwen4exp: PP boundary buffer allocation failed");
                        }
                    }
                    for (int i = 0; i < 2; i++) {
                        if (q4x_.q4_pp_res_[i]) {
                            sycl::free(q4x_.q4_pp_res_[i], q);
                        }
                        q4x_.q4_pp_res_[i] = nb[i];
                    }
                    q4x_.q4_pp_res_elems_ = pp_needed;
                }
                q4x_.q4_pp_runs_++;
                q4x_.q4_pp_chunks_ += pchunks.size();
                struct pp_mode_guard {
                    bool & flag;
                    explicit pp_mode_guard(bool & f) : flag(f) {
                        flag = true;
                    }
                    ~pp_mode_guard() {
                        flag = false;
                    }
                } pp_mode_scope(q4x_.qsa.pp_mode);
                struct pp_chan {
                    std::mutex mu;
                    std::condition_variable cv;
                    bool stop = false;
                    std::exception_ptr err;
                    int produced[2] = {-1, -1};
                    int consumed[2] = {-1, -1};
                };
                pp_chan chan;
                const auto pp_now = [] {
                    return std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                            .count();
                };
                const double pp_wall0 = pp_now();
                std::vector<double> pp_s0(pchunks.size(), 0.0), pp_s1(pchunks.size(), 0.0);
                auto fill_pp_inf = [&](step_info * inf, int coff, int len) {
                    const int nch = len / kMaxT;
                    inf->n_rows = nch;
                    inf->tpb = kMaxT;
                    inf->n_real = kMaxT;
                    inf->pc_active = 0;
                    inf->mtp_dt = 0;
                    inf->mtp_dry = 0;
                    inf->mrope_on = 0;
                    inf->img_embd = nullptr;
                    for (int r = 0; r < nch; r++) {
                        inf->n_real_row[r] = kMaxT;
                        inf->pos[r] = start + coff + r * kMaxT;
                        inf->slot[r] = slot;
                        inf->active[r] = 1;
                        for (int t = 0; t < kMaxT; t++) {
                            inf->tokens[r * kMaxT + t] = toks[(size_t)start + coff + r * kMaxT + t];
                        }
                    }
                    for (int r = nch; r < kMaxB; r++) {
                        inf->n_real_row[r] = 0;
                        inf->active[r] = 0;
                        inf->pos[r] = 0;
                        inf->slot[r] = slot;
                    }
                };
                bool pp_cancel = false;
                std::exception_ptr main_err;
                size_t pp_committed = 0;
                auto pp_commit_chunk = [&](size_t ci) {
                    const int par = (int)(ci & 1);
                    step_info * tinf = par ? d_info2_ : d_info;
                    const int done_abs = start + pchunks[ci].off + pchunks[ci].len;
                    pc_commit_chunk(done_abs, tinf, par);
                };
                std::thread worker([&]() {
                    try {
                        for (size_t k = 0; k < pchunks.size(); k++) {
                            const int par = (int)(k & 1);
                            {
                                std::unique_lock<std::mutex> lk(chan.mu);
                                chan.cv.wait(lk, [&]() { return chan.stop || chan.produced[par] >= (int)k; });
                                if (chan.stop) {
                                    return;
                                }
                            }
                            const int coff = pchunks[k].off;
                            const int len = pchunks[k].len;
                            step_info * inf = par ? d_info2_ : d_info;
                            const bool last = (coff + len == n);
                            const double ts1 = pp_now();
                            dev_queue(1).memcpy(q4x_.q4b_[1].res, q4x_.q4_pp_res_[par],
                                                (size_t)len * (size_t)hc_dim * sizeof(float));
                            q4_forward_impl(2, len, last, 1, pp_split, inf);
                            cap_residual(len, start + coff);
                            const double te1 = pp_now();
                            if (watch) {
                                watch->done.store(start + coff + len, std::memory_order_relaxed);
                            }
                            pfp.report(coff + len, last);
                            {
                                std::lock_guard<std::mutex> lk(chan.mu);
                                pp_s1[k] = te1 - ts1;
                                chan.consumed[par] = (int)k;
                            }
                            chan.cv.notify_all();
                        }
                    } catch (...) {
                        {
                            std::lock_guard<std::mutex> lk(chan.mu);
                            chan.err = std::current_exception();
                            chan.stop = true;
                        }
                        chan.cv.notify_all();
                    }
                });
                try {
                    for (size_t k = 0; k < pchunks.size(); k++) {
                        if (watch && watch->cancel && watch->cancel->load(std::memory_order_relaxed)) {
                            pp_cancel = true;
                            break;
                        }
                        const int par = (int)(k & 1);
                        {
                            std::unique_lock<std::mutex> lk(chan.mu);
                            chan.cv.wait(lk, [&]() {
                                return chan.stop || chan.consumed[par] >= (int)k - 2;
                            });
                            if (chan.stop) {
                                break;
                            }
                        }
                        // Chunk k-2 has completed on this parity: both its stages
                        // are drained, so commit its checkpoint before reusing
                        // the parity step_info for chunk k.
                        if (k >= 2) {
                            pp_commit_chunk(k - 2);
                            pp_committed = k - 1;
                        }
                        const int coff = pchunks[k].off;
                        const int len = pchunks[k].len;
                        step_info * inf = par ? d_info2_ : d_info;
                        fill_pp_inf(inf, coff, len);
                        pc_capture(start + coff, len, ((start + coff) % CH) == 0, inf, par);
                        const double ts0 = pp_now();
                        q4_forward_impl(2, len, false, 0, pp_split, inf);
                        dev_queue(0).memcpy(q4x_.q4_pp_res_[par], q4x_.q4b_[0].res,
                                            (size_t)len * (size_t)hc_dim * sizeof(float)).wait();
                        const double te0 = pp_now();
                        {
                            std::lock_guard<std::mutex> lk(chan.mu);
                            pp_s0[k] = te0 - ts0;
                            chan.produced[par] = (int)k;
                        }
                        chan.cv.notify_all();
                    }
                } catch (...) {
                    main_err = std::current_exception();
                }
                if (main_err || pp_cancel) {
                    {
                        std::lock_guard<std::mutex> lk(chan.mu);
                        chan.stop = true;
                    }
                    chan.cv.notify_all();
                }
                worker.join();
                if (main_err || chan.err || pp_cancel) {
                    // Release reservations of chunks that never reached commit;
                    // committed chunks keep their cache nodes.  Also drop any
                    // deferred QSA update an aborted stage left behind and the
                    // parity step_info pc_active tags, or a later decode/prefill
                    // could write into a released checkpoint slot.
                    qsa_discard_pending();
                    pc_release_pending(0);
                    pc_release_pending(1);
                    d_info->pc_active = 0;
                    d_info2_->pc_active = 0;
                } else {
                    // Both stages of the last in-flight chunks are complete now.
                    for (size_t ci = pp_committed; ci < pchunks.size(); ci++) {
                        pp_commit_chunk(ci);
                    }
                    pp_committed = pchunks.size();
                }
                if (main_err) {
                    std::rethrow_exception(main_err);
                }
                if (chan.err) {
                    std::rethrow_exception(chan.err);
                }
                if (pp_cancel) {
                    const int cdone = watch
                                          ? std::max(0, std::min(n, watch->done.load(std::memory_order_relaxed) - start))
                                          : 0;
                    si::logf("[q4] prefill cancelled at %d/%d tokens (pipeline)\n", cdone, n);
                    return;
                }
                q4x_.q4_hotchk_done_ = true;
                done = pp_off;
                const double pp_wall = pp_now() - pp_wall0;
                double pp_s0_sum = 0.0, pp_s1_sum = 0.0, pp_s0_max = 0.0, pp_s1_max = 0.0;
                for (size_t k = 0; k < pchunks.size(); k++) {
                    pp_s0_sum += pp_s0[k];
                    pp_s1_sum += pp_s1[k];
                    pp_s0_max = std::max(pp_s0_max, pp_s0[k]);
                    pp_s1_max = std::max(pp_s1_max, pp_s1[k]);
                }
                const double pp_n = (double)std::max<size_t>(1, pchunks.size());
                si::logf("[q4pp] split=%d+%d chunks=%zu chunk=%d inflight=2 wall=%.3f s "
                         "sum0=%.3f sum1=%.3f avg0=%.2f avg1=%.2f max0=%.2f max1=%.2f "
                         "last0=%.2f last1=%.2f ms boundary=2x%.1f MiB\n",
                        pp_split, hp.n_layer - pp_split, pchunks.size(), pp_chunk, pp_wall / 1000.0,
                        pp_s0_sum / 1000.0, pp_s1_sum / 1000.0, pp_s0_sum / pp_n, pp_s1_sum / pp_n,
                        pp_s0_max, pp_s1_max, pp_s0.back(), pp_s1.back(),
                        (double)q4x_.q4_pp_res_elems_ * 4.0 / (1024.0 * 1024.0));
            }
        }
    }
    while (done < n) {
        if (watch && watch->cancel && watch->cancel->load(std::memory_order_relaxed)) {
            si::logf("[q4] prefill cancelled at %d/%d tokens (chunk boundary)\n", done, n);
            return;
        }
        const int c = std::min(R, n - done);
        const int full = (c / kMaxT) * kMaxT;
        if (full > 0) {
            const int NCH = full / kMaxT;
            step_info * inf = d_info;
            inf->n_rows = NCH;
            inf->tpb = kMaxT;
            inf->n_real = kMaxT;
            inf->pc_active = 0;
            inf->mtp_dt = 0;
            inf->mtp_dry = 0;
            inf->mrope_on = mm ? 1 : 0;
            inf->img_embd = mm ? mm_embd : nullptr;
            for (int r = 0; r < NCH; r++) {
                inf->n_real_row[r] = kMaxT;
                inf->pos[r] = start + done + r * kMaxT;
                inf->slot[r] = slot;
                inf->active[r] = 1;
                for (int t = 0; t < kMaxT; t++) {
                    inf->tokens[r * kMaxT + t] = toks[(size_t)start + done + r * kMaxT + t];
                }
            }
            if (mm) {
                // flat token order: [0, full) maps one-to-one onto the rows above
                mm_write_step(*mm, start + done, full, kMaxB * kMaxT, inf->mrope, inf->img_row);
            }
            for (int r = NCH; r < kMaxB; r++) {
                inf->n_real_row[r] = 0;
                inf->active[r] = 0;
                inf->pos[r] = 0;
                inf->slot[r] = slot;
            }
            // Capture at the end of every full-width mode-2 batch that starts at
            // a cold chunk boundary.  The batch always ends on a row boundary
            // (full is a multiple of kMaxT), the recurrent state is snapshotted
            // at the end of exactly this batch, and on resume the suffix starts
            // with the same M the cold run used for it - so the checkpoint is
            // exact.  The old `full % CH == 0` rule only captured whole
            // CH-sized chunks, which made the cache miss almost every real
            // prompt (a 381-token prompt captured nothing at all).
            pc_capture(start + done, full, ((start + done) % CH) == 0, inf, -1);
            const bool last = (done + full == n) || score_active_;
            q4_forward(2, full, last);
            cap_residual(full, start + done);
            done += full;
            pc_commit_chunk(start + done, inf, -1);
            pfp.report(done, last);
            if (watch) {
                watch->done.store(start + done, std::memory_order_relaxed);
            }
            // Do not fall through with the rest of the prompt as a "tail": the
            // tail path is a single mode-1 row of at most kMaxT tokens, and a
            // 1038-token remainder here wrote past step_info::tokens and then
            // crashed the Level Zero driver in the next USM copy.
            continue;
        }
        const int rem = n - done;
        if (rem > 0) {
            step_info * inf = d_info;
            inf->n_rows = 1;
            inf->tpb = kMaxT;
            inf->n_real = rem;
            inf->pc_active = 0;
            inf->mtp_dt = 0;
            inf->mtp_dry = 0;
            inf->mrope_on = mm ? 1 : 0;
            inf->img_embd = mm ? mm_embd : nullptr;
            inf->n_real_row[0] = rem;
            inf->pos[0] = start + done;
            inf->slot[0] = slot;
            inf->active[0] = 1;
            for (int t = 0; t < rem; t++) {
                inf->tokens[t] = toks[(size_t)start + done + t];
            }
            if (mm) {
                // mode-1 row 0: the kernel's flat index is `t`, so this slice
                // starts at 0 even though the chunk starts mid-prompt.
                mm_write_step(*mm, start + done, rem, kMaxB * kMaxT, inf->mrope, inf->img_row);
            }
            for (int t = rem; t < kMaxT; t++) {
                inf->tokens[t] = 0;
            }
            for (int r = 1; r < kMaxB; r++) {
                inf->n_real_row[r] = 0;
                inf->active[r] = 0;
                inf->pos[r] = 0;
                inf->slot[r] = slot;
            }
            pc_capture(start + done, rem, ((start + done) % CH) == 0, inf, -1);
            q4_forward(1, rem, true);
            cap_residual(rem, start + done);
            done += rem;
            pc_commit_chunk(start + done, inf, -1);
            pfp.report(done, true);
            if (watch) {
                watch->done.store(start + done, std::memory_order_relaxed);
            }
        }
    }
    // Shared-memory iGPU (Arc 140V): the bank fill faulted each full-residency
    // layer's expert mmap pages in on top of the device copies, so host+device
    // were doubled (~37 GiB for the 35B) and thrashed swap.  The load-time
    // release_host_weight_pages() runs before the fill and cannot drop them (the
    // generic !moe_resident keep set holds every expert tensor), so drop them
    // here once the prefill has filled the bank.  Only full-residency layers
    // (static identity map, reads served by the device) and only the mmap source
    // (PIN_SRC=0) are dropped; a host-streamed layer keeps its pages.
    if (si::env::i32("PF_Q4_FREE_FILLED", 1) != 0 && q4x_.q4_pin_src_.empty() && !m.keep_file_cache) {
        const size_t pg = 4096;
        auto drop = [&](const void * p, size_t n) {
            if (!p || !n) {
                return;
            }
            const size_t a0 = (size_t)p & ~(pg - 1);
            const size_t a1 = ((size_t)p + n + pg - 1) & ~(pg - 1);
            madvise((void *)a0, a1 - a0, MADV_DONTNEED);
        };
        for (int il = 0; il < m.hp.n_layer; il++) {
            if ((size_t)il >= q4x_.q4_full_.size() || !q4x_.q4_full_[(size_t)il]) {
                continue;
            }
            const layer_t & L = m.layers[(size_t)il];
            drop(L.moe.gate_exps.data, (size_t)L.moe.gate_exps.E * (size_t)L.moe.gate_exps.plane_bytes);
            drop(L.moe.up_exps.data, (size_t)L.moe.up_exps.E * (size_t)L.moe.up_exps.plane_bytes);
            drop(L.moe.down_exps.data, (size_t)L.moe.down_exps.E * (size_t)L.moe.down_exps.plane_bytes);
        }
    }
    // The per-expert bank's LRU starts empty and only learns from the decode
    // steps.  The obvious fix is to seed it from the prefill's routing, which
    // is what q4_hot_calibrate does; measured, it is a loss on this engine:
    // the prefill's own two-pass schedule already fills the bank (the first
    // decode token after a 96-token prefill misses 55-56 pairs and uploads
    // ~166 MiB, not 470 pairs and an empty bank), so seeding the frequency set
    // re-copies 46% of the 16.5 GiB bank at the end of the first prefill to save
    // ~8% of a ~1.6 GiB first-six-token LRU bill: 0.9-1.25 s slower wall on the
    // 96-token cell, with no decode-rate change beyond the box's +-2.5% drift.
    // Default off; PF_Q4_CAL=1 is the A/B for a bank that really starts cold
    // (and PF_Q4_CAL_LOAD still calibrates from a saved table).
    static const bool cal_on = si::env::i32("PF_Q4_CAL", 0) != 0;
    if (cal_on && !q4x_.q4_cal_done_ && q4x_.q4_cal_pairs_ > 0) {
        q4_hot_calibrate();
    }
}

void engine::q4_prefill_text(const std::vector<int> & toks, int slot, int n, int start, prefill_watch * watch) {
    kv_scope kv_scope_(kv_k_, kv_v_);
    q4_prefill_common(toks, slot, n, start, nullptr, watch);
}

void engine::q4_prefill_text_capture(const std::vector<int> & toks, int n, float * res_out, int hc_dim) {
    kv_scope kv_scope_(kv_k_, kv_v_);
    struct cap_guard {
        qwen4exp_state & s;
        ~cap_guard() {
            s.q4_cap_res_ = nullptr;
            s.q4_cap_hc_dim_ = 0;
        }
    } guard{q4x_};
    q4x_.q4_cap_res_ = res_out;
    q4x_.q4_cap_hc_dim_ = hc_dim;
    q4_prefill_common(toks, 0, n, 0, nullptr, nullptr);
}

void engine::q4_prefill_mm(const mm_prompt & p, int slot) {
    // A host-built prompt (mm_build_prompt / mm_build_prompt_audio) carries its
    // rows in `embd`; upload them once, exactly as generate_impl does for the
    // generic path.  A device-built prompt already points at d_img_embd.
    if (!p.d_embd && !p.embd.empty()) {
        q.memcpy(d_img_embd, p.embd.data(), p.embd.size() * sizeof(float)).wait();
    }
    q4_prefill_common(p.tokens, slot, (int)p.tokens.size(), 0, &p);
}

void engine::q4_super_moe_layer(int il, int dev, int n_sub, size_t & pf_upb, int & pf_batches, int & pf_act) {
    const hparams & hp = m.hp;
    const layer_t & L = m.layers[(size_t)il];
    qwen4exp_state::q4_bank_t * bank = &q4x_.q4_bank_layer_[(size_t)il];
    sycl::queue & qd = dev_queue(dev);
    const int E = hp.n_expert;
    const int k = hp.n_expert_used;
    const int n_embd = hp.n_embd;
    const int n_ff_exp = hp.n_ff_exp;
    const int R = bank->r;
    if (R <= 0) {
        return;
    }
    auto & sd = q4x_.q4_super_[(size_t)dev];
    const bool use_sacc = si::env::i32("PF_Q4_PF_SUPER_SACC", 1) != 0 && sd.sacc != nullptr;
    const int S_take = q4x_.q4_super_S_take_;
    if (!use_sacc) {
        qd.memset(sd.routed, 0, (size_t)S_take * (size_t)n_embd * sizeof(float));
    }

    // Union of experts selected by any token in the super chunk; each is
    // uploaded once for the whole chunk.
    const int np_tot = S_take * k;
    std::vector<uint32_t> freq((size_t)E, 0);
    for (int p = 0; p < np_tot; p++) {
        const int e = q4x_.q4_super_ids_[p];
        if (e >= 0 && e < E) {
            freq[(size_t)e]++;
        }
    }
    std::vector<int> act;
    for (int e = 0; e < E; e++) {
        if (freq[(size_t)e]) {
            act.push_back(e);
        }
    }
    std::sort(act.begin(), act.end(), [&](int a, int b) {
        return freq[(size_t)a] != freq[(size_t)b] ? freq[(size_t)a] > freq[(size_t)b] : a < b;
    });
    // Process cold experts first and save the two hottest batches for the end:
    // the double-buffered bank slots left mapped after the layer are then the
    // best predictor for a following decode or short tail chunk.
    std::reverse(act.begin(), act.end());
    pf_act += (int)act.size();
    const bool pin = bank->hg && bank->hu && bank->hd;
    const char * gsrc = pin ? (const char *)bank->hg : (const char *)L.moe.gate_exps.data;
    const char * usrc = pin ? (const char *)bank->hu : (const char *)L.moe.up_exps.data;
    const char * dsrc = pin ? (const char *)bank->hd : (const char *)L.moe.down_exps.data;
    const size_t rgb = L.moe.gate_exps.plane_bytes;
    const size_t rub = L.moe.up_exps.plane_bytes;
    const size_t rdb = L.moe.down_exps.plane_bytes;
    const q4_moe_plan plan = q4_resolve_moe_plan(false, L.moe, *bank, qd);
    int32_t * const sm_host = q4x_.q4_sm_host_.data() + (size_t)il * (size_t)E;
    std::vector<int32_t> row((size_t)E, -1);
    // Upload the layer's routing ids once; each batch builds its CSR from this
    // device array and the slot map selects the batch (the kernels skip
    // slot_map < 0), so there is no per-batch host staging hazard.
    qd.memcpy(sd.ids, q4x_.q4_super_ids_, (size_t)S_take * (size_t)k * sizeof(int32_t));
    const int R_rows = kMaxB * kMaxT;
    const int off_stride = ((E + 1 + 3) / 4) * 4;
    const int ne32 = n_embd / 32;
    if (n_sub > sd.max_sub) {
        si::logf("[q4pfs] super n_sub=%d exceeds cached buffers max_sub=%d\n", n_sub, sd.max_sub);
        return;
    }
    const int W2 = std::max(1, R / 2);
    const int cap0 = W2, cap1 = R - W2;
    static const bool coalesce_on = si::env::i32("PF_Q4_PF_COALESCE", 1) != 0;
    std::vector<std::vector<int>> bids;
    std::vector<int> bbase;
    if (coalesce_on) {
        // Adjacent expert ids make each plane (or contiguous run of planes) one
        // H2D copy: the pinned host mirror and the bank slot range share the
        // same expert order.  Groups are sized to fit either bank half, then
        // ordered cold-to-hot by total pair weight so the two hottest batches
        // still end up mapped in the bank for the following tail/decode.
        std::vector<int> rem = act;
        std::sort(rem.begin(), rem.end());
        std::vector<std::vector<int>> groups;
        std::vector<long long> gweight;
        for (int pos = 0; pos < (int)rem.size();) {
            const int n = std::min(W2, (int)rem.size() - pos);
            std::vector<int> ids((size_t)n);
            long long w = 0;
            for (int j = 0; j < n; j++) {
                ids[(size_t)j] = rem[(size_t)(pos + j)];
                w += (long long)freq[(size_t)ids[(size_t)j]];
            }
            groups.push_back(std::move(ids));
            gweight.push_back(w);
            pos += n;
        }
        std::vector<int> gorder(groups.size());
        for (size_t i = 0; i < gorder.size(); i++) gorder[i] = (int)i;
        std::stable_sort(gorder.begin(), gorder.end(), [&](int a, int b) {
            if (gweight[(size_t)a] != gweight[(size_t)b]) return gweight[(size_t)a] < gweight[(size_t)b];
            return groups[(size_t)a][0] < groups[(size_t)b][0];
        });
        bids.reserve(gorder.size());
        bbase.reserve(gorder.size());
        int bi = 0;
        for (int gi : gorder) {
            bids.push_back(std::move(groups[(size_t)gi]));
            bbase.push_back((bi & 1) ? W2 : 0);
            bi++;
        }
    } else {
        // Pre-coalescing order: frequency-sorted active list split over the
        // two bank halves and uploaded expert by expert (A/B fallback).
        int pos = 0, bi = 0;
        while (pos < (int)act.size()) {
            const int set = bi & 1;
            const int cap = set ? cap1 : cap0;
            const int n = std::min(cap, (int)act.size() - pos);
            std::vector<int> ids((size_t)n);
            for (int j = 0; j < n; j++) ids[(size_t)j] = act[(size_t)(pos + j)];
            bids.push_back(std::move(ids));
            bbase.push_back(set ? W2 : 0);
            pos += n;
            bi++;
        }
    }
    const size_t nb = bids.size();
    if (nb == 0) {
        return;
    }
    static const bool split_tiles = si::env::i32("PF_MOE_TILED_SPLIT", 1) != 0
                                    && si::env::i32("PF_MOE_TILED_BM", 0) == 0;
    std::vector<int> batch_tile_n(nb, 0);
    const bool have_upq = dev >= 0 && (size_t)dev < q4x_.q4_up_last_ev_.size()
                          && (size_t)dev < q4x_.q4_up_last_live_.size();
    std::vector<int32_t> active_h((size_t)E + 2, -1);
    int32_t nact_h = 0;
    auto enqueue_upload = [&](size_t bi) -> sycl::event {
        const int set = (int)(bi & 1);
        const int base = bbase[bi];
        const std::vector<int> & ids = bids[bi];
        std::fill(row.begin(), row.end(), -1);
        for (size_t j = 0; j < ids.size(); j++) {
            row[(size_t)ids[j]] = base + (int)j;
        }
        size_t upb = 0;
        {
            const bool can_bulk = coalesce_on && pin && bank->sg == rgb && bank->su == rub && bank->sd == rdb;
            if (can_bulk) {
                for (size_t j = 0; j < ids.size();) {
                    size_t run = 1;
                    while (j + run < ids.size() && ids[j + run] == ids[j + run - 1] + 1) {
                        run++;
                    }
                    const int e0 = ids[j];
                    const int sl0 = base + (int)j;
                    q4_upload_async(dev, (char *)bank->g + (size_t)sl0 * bank->sg, gsrc + (size_t)e0 * rgb,
                                    run * bank->sg, pin);
                    q4_upload_async(dev, (char *)bank->u + (size_t)sl0 * bank->su, usrc + (size_t)e0 * rub,
                                    run * bank->su, pin);
                    q4_upload_async(dev, (char *)bank->d + (size_t)sl0 * bank->sd, dsrc + (size_t)e0 * rdb,
                                    run * bank->sd, pin);
                    upb += run * (bank->sg + bank->su + bank->sd);
                    j += run;
                }
            } else {
                for (size_t j = 0; j < ids.size(); j++) {
                    const int e = ids[j];
                    const int sl = base + (int)j;
                    q4_upload_async(dev, (char *)bank->g + (size_t)sl * bank->sg, gsrc + (size_t)e * rgb,
                                    bank->sg, pin);
                    q4_upload_async(dev, (char *)bank->u + (size_t)sl * bank->su, usrc + (size_t)e * rub,
                                    bank->su, pin);
                    q4_upload_async(dev, (char *)bank->d + (size_t)sl * bank->sd, dsrc + (size_t)e * rdb,
                                    bank->sd, pin);
                    upb += bank->sg + bank->su + bank->sd;
                }
            }
            pf_upb += upb;
        }
        int32_t * smp = set ? bank->sm2 : bank->sm;
        q4_upload_async(dev, smp, row.data(), (size_t)E * sizeof(int32_t), false);
        const int an = (int)ids.size();
        for (int j = 0; j < an; j++) {
            active_h[(size_t)j] = ids[j];
        }
        active_h[(size_t)an] = -1;
        nact_h = an;
        q4_upload_async(dev, sd.batch_active + (set ? (E + 2) : 0), active_h.data(),
                        (size_t)(an + 1) * sizeof(int32_t), false);
        q4_upload_async(dev, sd.batch_nact + set, &nact_h, sizeof(int32_t), false);
        if (split_tiles) {
            std::vector<int32_t> tpref(ids.size() + 1, 0);
            for (size_t j = 0; j < ids.size(); j++) {
                const int pe = (int)freq[(size_t)ids[j]];
                tpref[j + 1] = tpref[j] + (pe + 63) / 64;
            }
            batch_tile_n[bi] = (int)tpref.back();
            q4_upload_async(dev, sd.tile_prefix + (set ? (E + 2) : 0), tpref.data(),
                            tpref.size() * sizeof(int32_t), false);
        }
        if (have_upq) {
            sycl::event ev = q4x_.q4_up_last_live_[(size_t)dev] ? q4x_.q4_up_last_ev_[(size_t)dev] : sycl::event();
            if (q4x_.q4_up_last_live_[(size_t)dev]) {
                q4x_.q4_up_last_live_[(size_t)dev] = 0;
            }
            return ev;
        }
        return sycl::event();
    };

    sycl::event uev = enqueue_upload(0);
    pf_batches += (int)nb;
    moe_act & A = moe_as_[(size_t)dev];
    // One whole-chunk CSR + token-activation quantization per layer: every
    // expert batch then runs over all tokens at once, so gate/up/down weight
    // tiles are read once per batch instead of once per (batch, sub-batch).
    moe_csr_build_actq_launch(qd, sd.ids, np_tot, E, sd.sub_off, A.cur, A.active, A.nact, sd.sub_pair, sd.mixed,
                              n_embd, S_take, n_embd, sd.sub_tok_xq, sd.sub_tok_asa, sd.sub_tok_xs);
    std::vector<sycl::event> cdone(nb);
    for (size_t bi = 0; bi < nb; bi++) {
        if (have_upq) {
            uev.wait();
        } else {
            qd.wait();
        }
        const int set = (int)(bi & 1);
        int32_t * smp = set ? bank->sm2 : bank->sm;
        {
            const int32_t * ids = sd.ids;
            const int np = np_tot;
            const int len = S_take;
            const float * mixed = sd.mixed;
            int8_t * tq = sd.sub_tok_xq;
            uint16_t * ta = sd.sub_tok_asa;
            float * tx = sd.sub_tok_xs;
            const int32_t * toff = sd.sub_off;
            const int32_t * tpair = sd.sub_pair;

            q4_expert_ctx ectx;
            ectx.q = &qd;
            ectx.il = il;
            ectx.dev = dev;
            ectx.np = np;
            ectx.n_tok = len;
            ectx.k = k;
            ectx.n_act = (int)bids[bi].size();
            ectx.n_embd = n_embd;
            ectx.n_ff_exp = n_ff_exp;
            ectx.n_expert = E;
            ectx.bank = bank;
            ectx.moe = &L.moe;
            ectx.mixed = mixed;
            ectx.ids_out = ids;
            ectx.A.xq = tq;
            ectx.A.asa = ta;
            ectx.A.xs = tx;
            ectx.A.h = sd.g_h;
            ectx.A.gu = A.gu;
            if (use_sacc) {
                ectx.A.acc = sd.sacc;
                ectx.acc_zeroed = true;
            } else {
                ectx.A.acc = A.acc;
                qd.memset(A.acc, 0, (size_t)np * (size_t)n_embd * sizeof(float));
            }
            ectx.A.ids = A.ids;
            ectx.A.off = toff;
            ectx.A.pair = tpair;
            ectx.A.active = sd.batch_active + (set ? (E + 2) : 0);
            ectx.A.nact = sd.batch_nact + set;
            ectx.tile_prefix = split_tiles ? (sd.tile_prefix + (set ? (E + 2) : 0)) : nullptr;
            ectx.tile_n = split_tiles ? batch_tile_n[bi] : 0;
            ectx.A.csr_xq = A.csr_xq;
            ectx.A.csr_asa = A.csr_asa;
            ectx.A.csr_xs = A.csr_xs;
            ectx.A.csr_corr = A.csr_corr;

            bool gate_up_quantized = false;
            bool gate_up_in_csr = false;
            q4_moe_gate_up(ectx, plan, smp, &gate_up_quantized, &gate_up_in_csr);
            if (gate_up_in_csr) {
                ectx.A.xq = A.csr_xq;
                ectx.A.asa = A.csr_asa;
                ectx.A.xs = A.csr_xs;
            }
            static const bool down_f32_env = si::env::i32("PF_Q4_DOWN_F32", 1) != 0;
            const bool down_f32 = down_f32_env && !gate_up_quantized && !gate_up_in_csr && len >= 16 && A.csr_xq
                                  && A.csr_asa && A.csr_xs && !plan.grp_off
                                  && (plan.down_type == 13 || plan.down_type == 14)
                                  && si::dev::profile_flag(qd, "PF_Q4_DPAS_OCL",
                                                           si::dev::for_queue(qd).moe.dpas_ocl != 0);
            ectx.down_from_h = down_f32;
            if (!gate_up_quantized && !down_f32) {
                // Quantize only active pairs of this batch via the compact
                // (expert, group) warp grid; bit-identical to the dense-row
                // quantizer on active rows.
                moe_actq_launch(qd, sd.g_h, n_ff_exp, np, n_ff_exp, sd.g_pxq, sd.g_pasa, sd.g_pxs, ids, smp,
                                toff, tpair, sd.batch_active + (set ? (E + 2) : 0), sd.batch_nact + set,
                                ectx.n_act);
                ectx.A.xq = sd.g_pxq;
                ectx.A.asa = sd.g_pasa;
                ectx.A.xs = sd.g_pxs;
            } else if (!gate_up_in_csr && !gate_up_quantized) {
                ectx.A.xq = A.xq;
                ectx.A.asa = A.asa;
                ectx.A.xs = A.xs;
            }
            q4_moe_down(ectx, plan, smp);
        }
        cdone[bi] = qd.ext_oneapi_submit_barrier();
        if (bi + 1 < nb) {
            if (bi >= 1) {
                cdone[bi - 1].wait();
            }
            uev = enqueue_upload(bi + 1);
        }
    }
    // The per-sub-batch accumulator is reduced in the post-FFN phase
    // together with the shared expert (same fused launch as the chunk path),
    // so routed+shared arithmetic is identical there.
    qd.wait();
    // Leave both halves of the bank mapped: the last two batches occupy
    // disjoint slot ranges, so merge their maps into one for a following
    // decode/tail chunk.  This keeps ~R experts resident per layer, and since
    // the hottest batches are processed last they are the likely next hits.
    std::vector<int32_t> final_row((size_t)E, -1);
    for (size_t bi = (nb >= 2 ? nb - 2 : 0); bi < nb; bi++) {
        const int base = bbase[bi];
        const std::vector<int> & ids = bids[bi];
        for (size_t j = 0; j < ids.size(); j++) {
            final_row[(size_t)ids[j]] = base + (int)j;
        }
    }
    std::memcpy(sm_host, final_row.data(), (size_t)E * sizeof(int32_t));
    if (have_upq) {
        q4_upload_async(dev, bank->sm, final_row.data(), (size_t)E * sizeof(int32_t), false);
        sycl::event ev = q4x_.q4_up_last_live_[(size_t)dev] ? q4x_.q4_up_last_ev_[(size_t)dev] : sycl::event();
        if (q4x_.q4_up_last_live_[(size_t)dev]) {
            q4x_.q4_up_last_live_[(size_t)dev] = 0;
        }
        ev.wait();
    } else {
        q4_upload(dev, bank->sm, final_row.data(), (size_t)E * sizeof(int32_t), false);
    }
    q4x_.q4_super_layers_done_++;
}

void engine::q4_super_run(const std::vector<int> & toks, int slot, int n, int start, int total,
                          prefill_watch * watch) {
    const hparams & hp = m.hp;
    const int hc = q4_hp(hp).hc_mult;
    const int hc_dim = hc * hp.n_embd;
    const int n_embd = hp.n_embd;
    const int k = hp.n_expert_used;
    const int R_rows = kMaxB * kMaxT;
    q4x_.q4_super_off_.clear();
    q4x_.q4_super_len_.clear();
    int rem = total;
    int off = 0;
    while (rem > 0) {
        int len;
        if (rem >= kMaxT) {
            const int full = (rem / kMaxT) * kMaxT;
            len = std::min(R_rows, full);
            if (len <= 0) {
                len = rem;
            }
        } else {
            len = rem; // mode-1 tail sub-batch (< kMaxT)
        }
        q4x_.q4_super_off_.push_back(off);
        q4x_.q4_super_len_.push_back(len);
        off += len;
        rem -= len;
    }
    const int nsub = (int)q4x_.q4_super_off_.size();
    q4x_.q4_super_S_take_ = total;
    q4x_.q4_super_cancelled_ = false;
    q4x_.q4_super_runs_++;
    q4x_.q4_super_subbatches_ += (uint64_t)nsub;
    q4x_.q4_super_on_ = true;
    struct super_guard {
        qwen4exp_state & s;
        ~super_guard() {
            s.q4_super_on_ = false;
            s.q4_super_phase_ = 0;
            s.q4_super_il_ = -1;
        }
    } guard{q4x_};

    auto fill_inf = [&](int b, bool for_pre = false) {
        step_info * inf = d_info;
        const int o = q4x_.q4_super_off_[(size_t)b];
        const int len = q4x_.q4_super_len_[(size_t)b];
        inf->pc_active = (for_pre && q4x_.q4_super_pc_active_) ? 1 : 0;
        inf->mtp_dt = 0;
        inf->mtp_dry = 0;
        inf->mrope_on = 0;
        inf->img_embd = nullptr;
        if (len < kMaxT) {
            // mode-1 tail: one row of len (< kMaxT) real tokens.
            inf->n_rows = 1;
            inf->tpb = kMaxT;
            inf->n_real = len;
            inf->n_real_row[0] = len;
            inf->pos[0] = start + o;
            inf->slot[0] = slot;
            inf->active[0] = 1;
            for (int t = 0; t < kMaxT; t++) {
                inf->tokens[t] = t < len ? toks[(size_t)start + o + t] : 0;
            }
            for (int r = 1; r < kMaxB; r++) {
                inf->n_real_row[r] = 0;
                inf->active[r] = 0;
                inf->pos[r] = 0;
                inf->slot[r] = slot;
            }
        } else {
            const int nrows = len / kMaxT;
            inf->n_rows = nrows;
            inf->tpb = kMaxT;
            inf->n_real = kMaxT;
            for (int r = 0; r < nrows; r++) {
                inf->n_real_row[r] = kMaxT;
                inf->pos[r] = start + o + r * kMaxT;
                inf->slot[r] = slot;
                inf->active[r] = 1;
                for (int t = 0; t < kMaxT; t++) {
                    inf->tokens[r * kMaxT + t] = toks[(size_t)start + o + r * kMaxT + t];
                }
            }
            for (int r = nrows; r < kMaxB; r++) {
                inf->n_real_row[r] = 0;
                inf->active[r] = 0;
                inf->pos[r] = 0;
                inf->slot[r] = slot;
            }
        }
    };

    // Allocate the per-sub-batch accumulator for this chunk size lazily (so
    // the bank sizing at startup does not see it and a short prompt does not
    // pay for an 8K buffer).
    const bool use_sacc = si::env::i32("PF_Q4_PF_SUPER_SACC", 1) != 0;
    const size_t sacc_need = use_sacc ? (size_t)total * (size_t)k * (size_t)n_embd : 0;
    for (int d = 0; d < (int)q4x_.q4_super_.size(); d++) {
        auto & sb = q4x_.q4_super_[(size_t)d];
        if (!sb.res || !use_sacc) {
            continue;
        }
        if (sb.sacc && sb.sacc_n >= sacc_need) {
            continue;
        }
        if (sb.sacc) {
            sycl::free(sb.sacc, dev_queue(d));
            sb.sacc = nullptr;
            sb.sacc_n = 0;
        }
        try {
            sb.sacc = (float *)dev_alloc_on(d, sacc_need * sizeof(float));
            sb.sacc_n = sb.sacc ? sacc_need : 0;
        } catch (...) {
            sb.sacc = nullptr;
            sb.sacc_n = 0;
        }
        if (!sb.sacc) {
            si::logf("[q4pfs] super sacc allocation failed for %zu rows on dev %d\n", (size_t)total * (size_t)k, d);
            q4x_.q4_super_cancelled_ = true;
            return;
        }
    }
    // Whole-chunk routed pair buffers for the expert-major phase.
    {
        const int n_ff_exp = hp.n_ff_exp;
        const int ngff = n_ff_exp / 32;
        const size_t np_tot = (size_t)total * (size_t)k;
        const size_t h_need = np_tot * (size_t)n_ff_exp;
        const size_t xq_need = h_need;
        const size_t meta_need = np_tot * (size_t)ngff;
        for (int d = 0; d < (int)q4x_.q4_super_.size(); d++) {
            auto & sb = q4x_.q4_super_[(size_t)d];
            if (!sb.res) {
                continue;
            }
            bool ok = true;
            if (!sb.g_h || sb.g_h_n < h_need) {
                if (sb.g_h) sycl::free(sb.g_h, dev_queue(d));
                sb.g_h = nullptr;
                sb.g_h_n = 0;
                try {
                    sb.g_h = (float *)dev_alloc_on(d, h_need * sizeof(float));
                    sb.g_h_n = sb.g_h ? h_need : 0;
                } catch (...) {
                    ok = false;
                }
            }
            if (ok && (!sb.g_pxq || sb.g_pxq_n < xq_need)) {
                if (sb.g_pxq) sycl::free(sb.g_pxq, dev_queue(d));
                sb.g_pxq = nullptr;
                sb.g_pxq_n = 0;
                try {
                    sb.g_pxq = (int8_t *)dev_alloc_on(d, xq_need * sizeof(int8_t));
                    sb.g_pxq_n = sb.g_pxq ? xq_need : 0;
                } catch (...) {
                    ok = false;
                }
            }
            if (ok && (!sb.g_pasa || sb.g_pasa_n < meta_need)) {
                if (sb.g_pasa) sycl::free(sb.g_pasa, dev_queue(d));
                sb.g_pasa = nullptr;
                sb.g_pasa_n = 0;
                try {
                    sb.g_pasa = (uint16_t *)dev_alloc_on(d, meta_need * sizeof(uint16_t));
                    sb.g_pasa_n = sb.g_pasa ? meta_need : 0;
                } catch (...) {
                    ok = false;
                }
            }
            if (ok && (!sb.g_pxs || sb.g_pxs_n < meta_need)) {
                if (sb.g_pxs) sycl::free(sb.g_pxs, dev_queue(d));
                sb.g_pxs = nullptr;
                sb.g_pxs_n = 0;
                try {
                    sb.g_pxs = (float *)dev_alloc_on(d, meta_need * sizeof(float));
                    sb.g_pxs_n = sb.g_pxs ? meta_need : 0;
                } catch (...) {
                    ok = false;
                }
            }
            if (!ok || !sb.g_h || !sb.g_pxq || !sb.g_pasa || !sb.g_pxs) {
                si::logf("[q4pfs] super global pair allocation failed on dev %d\n", d);
                q4x_.q4_super_cancelled_ = true;
                return;
            }
        }
    }
    const bool upstat = si::env::flag("PF_Q4_UPSTAT");
    const double up_c0 = upstat ? q4x_.q4_up_copy_ms_ : 0.0;
    const double up_e0 = upstat ? q4x_.q4_up_enq_ms_ : 0.0;
    const double up_w0 = upstat ? q4x_.q4_up_wait_ms_ : 0.0;
    const size_t up_b0 = upstat ? q4x_.q4_up_bytes_ : 0;
    const size_t up_n0 = upstat ? q4x_.q4_up_calls_ : 0;
    const double wall0 = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now().time_since_epoch())
                                 .count();
    size_t pf_upb = 0;
    int pf_batches = 0, pf_act = 0;

    // Embed every sub-batch into its super-chunk residual slice.
    for (int b = 0; b < nsub; b++) {
        fill_inf(b);
        q4x_.q4_super_phase_ = 0;
        q4x_.q4_super_sub_ = b;
        const int slen = q4x_.q4_super_len_[(size_t)b];
        q4_forward_impl(slen < kMaxT ? 1 : 2, slen, false, -1, 0, d_info);
        const int o = q4x_.q4_super_off_[(size_t)b];
        const int len = q4x_.q4_super_len_[(size_t)b];
        dev_queue(0).memcpy(q4x_.q4_super_[0].res + (size_t)o * (size_t)hc_dim, q4x_.q4b_[0].res,
                            (size_t)len * (size_t)hc_dim * sizeof(float));
        dev_queue(0).wait();
    }

    const bool pftime = si::env::flag("PF_Q4_PF_TIME");
    auto now_ms_f = []() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch())
                .count();
    };
    double t_pre = 0.0, t_moe = 0.0, t_post = 0.0;
    int prev_dev = -1;
    for (int il = 0; il < hp.n_layer; il++) {
        if (watch && watch->cancel && watch->cancel->load(std::memory_order_relaxed)) {
            si::logf("[q4pfs] cancelled at layer %d/%d\n", il, hp.n_layer);
            q4x_.q4_super_cancelled_ = true;
            return;
        }
        const int dev = multi_dev ? layer_dev_[(size_t)il] : 0;
        auto & sd = q4x_.q4_super_[(size_t)dev];
        if (prev_dev >= 0 && prev_dev != dev) {
            auto & sp = q4x_.q4_super_[(size_t)prev_dev];
            dev_queue(prev_dev).wait();
            const size_t elems = (size_t)total * (size_t)hc_dim;
            const size_t chunk = (size_t)R_rows * (size_t)hc_dim;
            for (size_t e0 = 0; e0 < elems; e0 += chunk) {
                const size_t ne = std::min(chunk, elems - e0);
                dev_queue(prev_dev).memcpy(q4x_.q4_host_res_, sp.res + e0, ne * sizeof(float)).wait();
                dev_queue(dev).memcpy(sd.res + e0, q4x_.q4_host_res_, ne * sizeof(float)).wait();
            }
        }
        prev_dev = dev;
        q4x_.q4_super_il_ = il;

        const double t_l0 = pftime ? now_ms_f() : 0.0;
        // Pre-FFN/router for every sub-batch (in token order).
        for (int b = 0; b < nsub; b++) {
            fill_inf(b, true);
            q4x_.q4_super_sub_ = b;
            const int o = q4x_.q4_super_off_[(size_t)b];
            const int len = q4x_.q4_super_len_[(size_t)b];
            dev_queue(dev).memcpy(q4x_.q4b_[(size_t)dev].res, sd.res + (size_t)o * (size_t)hc_dim,
                                  (size_t)len * (size_t)hc_dim * sizeof(float));
            q4x_.q4_super_phase_ = 1;
            q4_forward_impl(len < kMaxT ? 1 : 2, len, false, -1, 0, d_info);
        }
        if (pftime) {
            t_pre += now_ms_f() - t_l0;
        }
        const double t_l1 = pftime ? now_ms_f() : 0.0;
        // Expert-major routed MoE over all sub-batches: upload each active
        // expert once for this layer, accumulate weighted contributions into
        // the super-chunk routed-output buffer.
        const size_t lay_up0 = pf_upb;
        const int lay_b0 = pf_batches, lay_act0 = pf_act;
        q4_super_moe_layer(il, dev, nsub, pf_upb, pf_batches, pf_act);
        dev_queue(dev).wait();
        if (pftime) {
            t_moe += now_ms_f() - t_l1;
        }
        const double t_l2 = pftime ? now_ms_f() : 0.0;

        // Post-FFN (shared expert + HC combine) for every sub-batch.  The last
        // sub-batch of the last super chunk runs the LM head as usual.
        const bool last_chunk = (start + total == n);
        for (int b = 0; b < nsub; b++) {
            fill_inf(b);
            q4x_.q4_super_sub_ = b;
            const int o = q4x_.q4_super_off_[(size_t)b];
            const int len = q4x_.q4_super_len_[(size_t)b];
            auto & bb = q4x_.q4b_[(size_t)dev];
            const bool use_sacc = si::env::i32("PF_Q4_PF_SUPER_SACC", 1) != 0 && sd.sacc != nullptr;
            dev_queue(dev).memcpy(bb.res, sd.res + (size_t)o * (size_t)hc_dim,
                                  (size_t)len * (size_t)hc_dim * sizeof(float));
            dev_queue(dev).memcpy(bb.mixed, sd.mixed + (size_t)o * (size_t)n_embd,
                                  (size_t)len * (size_t)n_embd * sizeof(float));
            dev_queue(dev).memcpy(bb.inj, sd.inj + (size_t)o * (size_t)hc,
                                  (size_t)len * (size_t)hc * sizeof(float));
            if (!use_sacc) {
                dev_queue(dev).memcpy(bb.block, sd.routed + (size_t)o * (size_t)n_embd,
                                      (size_t)len * (size_t)n_embd * sizeof(float));
            }
            q4x_.q4_super_phase_ = 2;
            const bool last = last_chunk && (b == nsub - 1) && (q4x_.q4_super_il_ == hp.n_layer - 1);
            q4_forward_impl(len < kMaxT ? 1 : 2, len, last, -1, 0, d_info);
            dev_queue(dev).memcpy(sd.res + (size_t)o * (size_t)hc_dim, bb.res,
                                  (size_t)len * (size_t)hc_dim * sizeof(float));
        }
        if (pftime) {
            t_post += now_ms_f() - t_l2;
        }
        if (si::env::flag("PF_Q4_PF_STATS")) {
            si::logf("[q4pfs] il=%d dev=%d sub=%d tokens=%d act=%d batches=%d up=%.1f MiB\n", il, dev, nsub,
                    total, pf_act - lay_act0, pf_batches - lay_b0,
                    (double)(pf_upb - lay_up0) / (1024.0 * 1024.0));
        }
    }
    // Wait for the final residual copies, but only if no tail chunk will run
    // (the tail re-embeds and does not read this buffer); keeping it drained
    // makes the super-chunk boundary deterministic anyway.
    if (prev_dev >= 0) {
        dev_queue(prev_dev).wait();
    }
    const double wall = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count()
                        - wall0;
    if (pftime) {
        si::logf("[q4pfs] time pre=%.2f moe=%.2f post=%.2f s tal=%.2f s\n", t_pre / 1000.0, t_moe / 1000.0,
                t_post / 1000.0, wall / 1000.0);
    }
    if (si::env::flag("PF_Q4_PF_STATS")) {
        si::logf("[q4pfs] super S=%d sub=%d layers=%d act=%d batches=%d upload=%.1f MiB wall=%.2f s\n", total, nsub,
                hp.n_layer, pf_act, pf_batches, (double)pf_upb / (1024.0 * 1024.0), wall / 1000.0);
    }
    if (upstat) {
        const double cms = q4x_.q4_up_copy_ms_ - up_c0;
        const double mib = (double)(q4x_.q4_up_bytes_ - up_b0) / (1024.0 * 1024.0);
        double dma = 0.0;
        for (auto & ev : q4x_.q4_up_prof_) {
            try {
                ev.wait();
                const auto s0 = ev.get_profiling_info<sycl::info::event_profiling::command_start>();
                const auto s1 = ev.get_profiling_info<sycl::info::event_profiling::command_end>();
                dma += (double)(s1 - s0) / 1.0e6;
            } catch (...) {
                dma = 0.0;
                break;
            }
        }
        q4x_.q4_up_prof_.clear();
        const double rate = dma > 0.01 ? mib * 1.048576 / dma : 0.0;
        si::logf("[q4up] n=%d calls=%zu bytes=%.1f MiB copy=%.2f enq=%.2f wait=%.2f dma=%.2f ms (%.2f GB/s)\n", total,
                q4x_.q4_up_calls_ - up_n0, mib, cms, q4x_.q4_up_enq_ms_ - up_e0, q4x_.q4_up_wait_ms_ - up_w0, dma,
                rate);
    }
}

void engine::q4_forward(int mode, int n_tok, bool with_head) {
    q4_forward_impl(mode, n_tok, with_head, -1, 0, nullptr);
}

// nat_gemm_big instantiates M in {14,16,20,24,28,32}; pad an unsupported
// multi-row M up to the next supported width for the dense batched GEMM (rows
// beyond n_tok are discarded by every caller).  Keeps mode-0 decode off the
// oneDNN small-M matmul fallback, whose accumulation differs more at ties.
static int q4_nat_m_pad(int m) {
    if (m < 2 || m <= 13) {
        return m;
    }
    if (m == 14 || m == 16 || m == 20 || m == 24 || m == 28 || m == 32) {
        return m;
    }
    if (m < 16) {
        return 16;
    }
    if (m < 20) {
        return 20;
    }
    if (m < 24) {
        return 24;
    }
    if (m < 28) {
        return 28;
    }
    return 32;
}

void engine::q4_forward_impl(int mode, int n_tok, bool with_head, int pp_stage, int pp_split,
                             const step_info * inf_arg) {
    kv_scope kv_scope_(kv_k_, kv_v_);
    const bool pp = pp_stage >= 0;
    const int pp_my_dev = pp ? (pp_stage == 0 ? 0 : 1) : -1;
    if (mode == 0) {
        q4x_.q4_dec_step_++;
    }
    const hparams & hp = m.hp;
    // MTP phase-2 verify: per-token GDN snapshots + a batched head.  The flags
    // live in step_info so the kernels read them on the device; QSA is off for
    // an MTP run (dense attention), so no indexer state is advanced.
    if (q4x_.q4_verify_on_ && mode != 0) {
        d_info->pc_active = 1;
        d_info->mtp_dt = 1;
        d_info->mtp_dry = 0;
        for (int i = 0; i < kPcMapLen; i++) {
            d_info->pc_row_slot[i] = -1;
        }
        for (int t = 0; t < q4x_.q4_verify_n_ && t < kPcMapLen; t++) {
            // Rollback never restores the last token's post-state (an all-accept
            // leaves it live), so skip its per-token GDN snapshot write.
            d_info->pc_row_slot[t] = (t + 1 < q4x_.q4_verify_n_) ? t : -1;
        }
    }
    const step_info * inf = inf_arg ? inf_arg : d_info;
    const int hc = q4_hp(hp).hc_mult;
    const int hc_dim = hc * hp.n_embd;
    const int n_embd = hp.n_embd;
    // The verify is a 3-4 token chunk.  `q4_gemv_tb` returns kMaxT for mode 2
    // (the prompt's full-width rows), which pads every dense GEMV to 32 rows --
    // 8-10x the useful work for a 3-token verify.  Use the same bucket a
    // prefill tail of n tokens gets; the rows above n_real are padding the
    // downstream state updates already mask.
    const int tb = q4x_.q4_verify_on_ ? q4_gemv_tb(1, n_tok) : q4_gemv_tb(mode, n_tok);
    const int nblocks = (mode == 2 && n_tok > kMaxT) ? (n_tok + kMaxT - 1) / kMaxT : 1;
    const float inv_hc = 1.0f / (float)hc;
    const bool multi = multi_dev;
    // Decode command-graph phase recording.  When `cap` is set, this call
    // records one contiguous device run of a decode forward: it runs only the
    // phase's embed/layers/head, skips the host prologue/epilogue (the 16-gram
    // PLE gather, its rolling-history update, the QSA dense update) and skips
    // every drain, so what it enqueues is exactly what the replayed graph must
    // contain.  The per-step host work runs in q4_dec_prologue/epilogue around
    // the replays instead.
    const bool cap = q4_dec_band_;
    const md_phase * cap_ph = cap ? &q4_dec_phases_[(size_t)q4_dec_phase_] : nullptr;
    const bool sup = q4x_.q4_super_on_;
    const bool sup_embed = sup && q4x_.q4_super_phase_ == 0;
    const bool sup_pre = sup && q4x_.q4_super_phase_ == 1;
    const bool sup_post = sup && q4x_.q4_super_phase_ == 2;
    const bool cap_embed = (!cap || cap_ph->embed) && !(pp && pp_stage != 0)
                           && (!sup || q4x_.q4_super_phase_ == 0);
    const int il_begin = sup ? (sup_embed ? 0 : q4x_.q4_super_il_)
                             : (cap ? cap_ph->l0 : (pp ? (pp_stage == 0 ? 0 : pp_split) : 0));
    const int il_end = sup ? (sup_embed ? 0 : q4x_.q4_super_il_ + 1)
                           : (cap ? cap_ph->l1 : (pp ? (pp_stage == 0 ? pp_split : hp.n_layer) : hp.n_layer));
    auto is_cpu = [&](int d) { return multi ? (dev_kind_[(size_t)d] == 1) : cpu_mode; };
    auto DQ = [&](int d) -> sycl::queue & { return dev_queue(d); };
    auto BE = [&](int d) -> compute_backend & { return multi ? *backends_[(size_t)d] : *be; };
    auto buf = [&](int d) -> qwen4exp_state::q4_bufs & { return q4x_.q4b_[(size_t)d]; };
    auto restore_res_ptrs = [&]() {
        for (size_t di = 0; di < q4x_.q4b_.size(); di++) {
            if (pp && (int)di != pp_my_dev) {
                continue;
            }
            auto & bb = q4x_.q4b_[di];
            if (bb.res_swapped) {
                std::swap(bb.res, bb.res_alt);
                bb.res_swapped = false;
            }
        }
    };
    restore_res_ptrs();
    // Per-device default for the persistent GEMV descriptor ring: resolved
    // once per forward from each queue's profile (caps.desc_ring, 0 on Xe2
    // where the ring races on multi-step decode), with PF_Q4_GEMVSEG=0/1 as
    // the A/B override.  Resolved per device so a heterogeneous layer map
    // keeps each card's workaround.
    const int q4_gs_nd = multi ? (int)backends_.size() : 1;
    const std::vector<char> & q4_gs_on = q4x_.q4_gs_on_;
    if (pp) {
        if (pp_my_dev >= 0 && (size_t)pp_my_dev < q4x_.q4_hc_q_ready_.size()) {
            q4x_.q4_hc_q_ready_[(size_t)pp_my_dev] = 0;
        }
    } else {
        std::fill(q4x_.q4_hc_q_ready_.begin(), q4x_.q4_hc_q_ready_.end(), 0);
    }
    auto gs_on_for = [&](int d) { return d >= 0 && d < q4_gs_nd && q4_gs_on[(size_t)d] != 0; };
    // Device mirror of the step_info: the mixer/GDN/attention kernels read
    // their per-token metadata (pos/slot/tpb/active) once per work-group;
    // reading it from host USM puts a PCIe read on every work-group, while a
    // single small H2D copy per device per forward removes that cost.  Under a
    // recorded phase the copy is itself a graph node (source host USM, read at
    // replay time) for that phase's device only; the other device's queue is
    // not recording and must not be touched here.
    const std::vector<char> & q4_info_on = q4x_.q4_info_on_;
    const std::vector<char> & q4_gdnpre_on = q4x_.q4_gdnpre_on_;
    const std::vector<char> & q4_hcq_on = q4x_.q4_hcq_on_;
    for (int d = 0; d < q4_gs_nd; d++) {
        if (pp && d != pp_my_dev) {
            continue;
        }
        if (q4_info_on[(size_t)d] && !is_cpu(d) && (!cap || (cap_ph && cap_ph->dev == d))
            && (size_t)d < q4x_.q4b_.size() && q4x_.q4b_[(size_t)d].info_dev) {
            dev_queue(d).memcpy(q4x_.q4b_[(size_t)d].info_dev, inf, sizeof(step_info));
        }
    }
    // Sparse decode graph: the recorded QSA kernels read the token's pos/pool/
    // select counts from the device copy of `h_dyn`; the H2D copy is a graph
    // node whose source host buffer the replay prologue refreshes.
    if (cap && q4x_.qsa.on && q4x_.qsa.dyn_cap && cap_ph) {
        qsa_dyn_fill(inf->pos[0]);
        const int dd = cap_ph->dev;
        if (dd >= 0 && (size_t)dd < q4x_.qsa.dev.size() && q4x_.qsa.dev[(size_t)dd].dyn) {
            dev_queue(dd).memcpy(q4x_.qsa.dev[(size_t)dd].dyn, &q4x_.qsa.h_dyn, sizeof(qsa_dyn_info));
        }
    }
    auto ginf = [&](int d) -> const step_info * {
        if (d >= 0 && d < q4_gs_nd && q4_info_on[(size_t)d] && !is_cpu(d)
            && (size_t)d < q4x_.q4b_.size() && q4x_.q4b_[(size_t)d].info_dev) {
            return q4x_.q4b_[(size_t)d].info_dev;
        }
        return inf;
    };
    auto gdnpre_on_for = [&](int d) {
        return d >= 0 && d < q4_gs_nd && q4_gdnpre_on[(size_t)d] != 0;
    };
    static const bool q4trace = std::getenv("PF_Q4_QSADBG") != nullptr;
    auto to_host = [&](int d, void * dst, const void * src, size_t bytes) {
        if (q4trace) {
            si::logf("[q4] to_host d=%d bytes=%zu\n", d, bytes);
        }
        if (is_cpu(d)) {
            std::memcpy(dst, src, bytes);
        } else {
            DQ(d).memcpy(dst, src, bytes).wait();
        }
    };
    auto from_host = [&](int d, void * dst, const void * src, size_t bytes) {
        if (q4trace) {
            si::logf("[q4] from_host d=%d bytes=%zu\n", d, bytes);
        }
        if (is_cpu(d)) {
            std::memcpy(dst, src, bytes);
        } else {
            DQ(d).memcpy(dst, src, bytes).wait();
        }
    };
    auto handoff_res = [&](int from, int to, void * dst, const void * src, size_t bytes) {
        char * const hres = (char *)q4x_.q4_host_res_;
        if (is_cpu(from) || is_cpu(to) || bytes == 0 || si::env::i32("PF_Q4_HANDOFF_PIPE", 1) == 0) {
            to_host(from, hres, src, bytes);
            from_host(to, dst, hres, bytes);
            return;
        }
        // The two hops cross different devices and can run full-duplex: issue
        // all D2H chunks on the source queue, then enqueue each H2D chunk on
        // the destination queue as its D2H event completes.  The destination
        // queue is in-order, so the next layer waits on the H2D without a host
        // wait here.
        sycl::queue & qf = DQ(from);
        sycl::queue & qt = DQ(to);
        const size_t chunk = (size_t)4 * 1024 * 1024;
        const size_t nch = (bytes + chunk - 1) / chunk;
        std::vector<sycl::event> evs;
        evs.reserve(nch);
        for (size_t k = 0; k < nch; k++) {
            const size_t off = k * chunk;
            const size_t n = std::min(chunk, bytes - off);
            evs.push_back(qf.memcpy(hres + off, (const char *)src + off, n));
        }
        for (size_t k = 0; k < nch; k++) {
            const size_t off = k * chunk;
            const size_t n = std::min(chunk, bytes - off);
            evs[k].wait();
            (void)qt.memcpy((char *)dst + off, hres + off, n);
        }
    };
    static const bool q4dbg = si::env::flag("PF_Q4_DUMP");
    int q4_il = -1;
    auto dbg_stats = [&](const char * tag, int d, const float * p, size_t n, int streams) {
        if (!q4dbg) {
            return;
        }
        std::vector<float> h(n);
        to_host(d, h.data(), p, n * 4);
        double ss = 0;
        float mx = 0;
        for (float v : h) {
            ss += (double)v * v;
            mx = std::max(mx, std::fabs(v));
        }
        if (const char * bp = si::env::str("PF_Q4_BIN")) {
            static bool q4_bin_done = false;
            if (!q4_bin_done && std::string(tag) == "moe_routed" && q4_il == 0) {
                q4_bin_done = true;
                if (FILE * f = fopen(bp, "wb")) {
                    fwrite(h.data(), sizeof(float), n, f);
                    fclose(f);
                }
            }
        }
        si::logf("[q4] L%-2d %-22s rms=%.6g max=%.6g first=%.6g %.6g %.6g %.6g\n", q4_il, tag,
                std::sqrt(ss / (double)n), mx, h[0], h[1], h[2], h[3]);
        if (streams == 0 && n % (size_t)n_tok == 0 && n_tok > 1) {
            const size_t per = n / (size_t)n_tok;
            for (int t = 0; t < n_tok; t++) {
                double q = 0;
                for (size_t i = 0; i < per; i++) {
                    q += (double)h[(size_t)t * per + i] * h[(size_t)t * per + i];
                }
                si::logf("[q4] L%-2d   tok%d rms=%.6g\n", q4_il, t, std::sqrt(q / (double)per));
            }
        }
        if (streams > 0 && h.size() % (size_t)streams == 0) {
            const size_t per = h.size() / (size_t)streams;
            for (int s = 0; s < streams; s++) {
                double q = 0;
                for (size_t i = 0; i < per; i++) {
                    q += (double)h[(size_t)s * per + i] * h[(size_t)s * per + i];
                }
                si::logf("[q4] L%-2d   stream%d rms=%.6g\n", q4_il, s, std::sqrt(q / (double)per));
            }
        }
    };
    auto sdbg1 = [&](const char * tag, int d, const float * p, size_t n) {
        if (!si::env::flag("PF_Q4_SDBG")) return;
        std::vector<float> h(n);
        to_host(d, h.data(), p, n * sizeof(float));
        double ss = 0, sm = 0;
        for (size_t i = 0; i < n; i++) { ss += (double)h[i] * h[i]; sm += (double)h[i] * (double)((int)(i & 4095) - 2048); }
        si::logf("[q4s] L%-2d n=%-4d %-8s rms=%.7g sum=%.7g first=%.6g\n", q4_il, n_tok, tag,
                std::sqrt(ss / (double)n), sm, h[0]);
    };
    auto tok_of = [&](int i) -> int32_t {
        // step_info::tokens is flat for a prefill (row*kMaxT + t) and one entry
        // per sequence for a decode (the engine's own convention)
        return inf->tokens[i];
    };
    auto pos_of = [&](int i) -> int {
        if (mode == 2) {
            return inf->pos[i / kMaxT] + (i % kMaxT);
        }
        if (mode == 1) {
            // Mode 1 is one row of n_tok consecutive tokens and
            // q4_prefill_text writes only pos[0] (rows 1.. are zeroed for the
            // unused sequences), so pos[i] made every token after the first
            // read absolute position 0.  The PLE derives its conv history index
            // from the token's position (cpu_q4_ple_apply's base_pos/hi), so
            // the whole <kMaxT tail used token 0's taps.
            return inf->pos[0] + i;
        }
        return inf->pos[i];
    };
    auto slot_of = [&](int i) -> int {
        return inf->slot[mode == 2 ? i / kMaxT : i];
    };
    // PF_Q4_PHASE lives up here because the GEMV launcher splits its own cost
    // into the segment-descriptor copy and the kernel.  Decode only.
    const bool q4phase = si::env::flag("PF_Q4_PHASE") &&
                         (mode == 0 || (mode == 2 && si::env::flag("PF_Q4_PHASE_PF")));
    auto now_ms = [] {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    double t_segc = 0, t_gemvk = 0, tc_last = 0;
    int n_gemv_calls = 0;
    // PF_Q4_SEGTIME: device-side segment timing for the decode forward.  A
    // submit_barrier orders with everything already queued on an in-order
    // queue, so consecutive barriers' command_start deltas are the device time
    // of whatever was submitted between them - the only attribution that is not
    // host-wait smeared (see the DFlash2 "A/B subtraction is not attribution"
    // note in AGENTS.md).  Needs enable_profiling on the queue (it is set).
    // NOT `static const bool x = flag(...) && mode == 0`: a function-local
    // static initialises on the FIRST call, which is the prefill (mode 1/2),
    // so the knob would be permanently false in this process.
    static const bool q4seg_on = si::env::flag("PF_Q4_SEGTIME");
    const bool q4seg = q4seg_on &&
                       (mode == 0 || q4x_.q4_verify_on_ ||
                        (mode == 2 && si::env::flag("PF_Q4_SEGTIME_PF")));
    struct q4seg_ev {
        int stage;
        int dev;
        sycl::event ev;
    };
    std::vector<q4seg_ev> q4seg_evs;
    if (q4seg) {
        q4seg_evs.reserve((size_t)(hp.n_layer + 2) * 14);
    }
    auto seg_mark = [&](int stage, int d) {
        if (!q4seg || is_cpu(d)) {
            return;
        }
        q4seg_evs.push_back({stage, d, DQ(d).ext_oneapi_submit_barrier()});
    };
    // Timing ablations (WRONG RESULTS BY DESIGN, decode timing only).  They
    // exist to attribute `pre` without a barrier per phase: PF_Q4_ABL_NOGEMV
    // drops the dense GEMV launches, PF_Q4_ABL_NOMIX drops the GDN / attention
    // core kernels.  Difference two runs of the same cell.
    static const bool abl_nogemv = si::env::flag("PF_Q4_ABL_NOGEMV");
    static const bool abl_nomix = si::env::flag("PF_Q4_ABL_NOMIX");
    // PF_Q4_ABL_NOEXP drops the routed-expert FFN (gate/up, down, reduce) so the
    // expert share of a decode step can be attributed the same way NOGEMV
    // attributes the dense stream.  The activation quantisers and the router
    // still run, so what it removes is exactly the grouped expert GEMMs and the
    // per-pair reduction.
    static const bool abl_noexp = si::env::flag("PF_Q4_ABL_NOEXP");
    // PF_Q4_ABL_NOSH drops the shared expert (its three oneDNN GEMVs and
    // the gate add) so its per-layer cost is attributed like the routed FFN.
    static const bool abl_nosh = si::env::flag("PF_Q4_ABL_NOSH");
    static const bool hcdn_rows = si::env::i32("PF_Q4_HCDN_ROWS", 1) != 0;
    static const bool ple_verify = si::env::i32("PF_Q4_PLE_VERIFY", 1) != 0;

    // Segment-descriptor ring.  Each GEMV call writes its descriptor into a
    // pinned host slot and enqueues the 184-byte H2D copy on the same in-order
    // queue as the kernel that reads it, so the host never waits for the copy.
    // The cursor is persistent across forwards: a slot is reused only after a
    // full ring (4096 calls, ~17 decode tokens), and the queue is drained
    // before that reuse.  Resetting the cursor per forward is what once
    // overwrote a descriptor while its kernel was still reading it (the
    // prefill-chunk crash); the ring is sized so a forward never wraps.
    //
    // PF_Q4_GEMVSEG=0 keeps the blocking copy for A/B; the default is the
    // queue's caps.desc_ring from q4_gs_on above.  Measured on the
    // qwen4exp all-GPU decode (64-token request, 3 pairs, byte-identical):
    // 122.5 -> 120.9 ms/token.  The old copy's 19.9 ms/token of wait was
    // mostly device work still queued in front of it (the wait *is* the
    // pipeline), so what this removes is the per-call launch/wake-up gap,
    // not the 19.9 ms.
    auto seg_alloc = [&](qwen4exp_state::q4_bufs & b, int d, int n) -> int {
        // A recorded phase uses a monotonically increasing per-device cursor
        // into the persistent descriptor array, so the graph's memcpy source
        // (q4x_.dec_host_segs_[d][si]) is never rewritten by a later direct
        // forward.  Throwing aborts the whole build (caught by the caller).
        if (cap) {
            if ((size_t)d >= q4x_.dec_seg_cursor_.size()) {
                throw std::runtime_error("q4 graph: no descriptor cursor for device");
            }
            int & cur = q4x_.dec_seg_cursor_[(size_t)d];
            if (cur + n > b.segs_cap) {
                throw std::runtime_error("q4 graph: segment ring overflow");
            }
            const int si = cur;
            cur += n;
            return si;
        }
        if (b.seg_alloc + n > b.segs_cap) {
            if (!is_cpu(d)) {
                DQ(d).wait();
            }
            b.seg_alloc = 0;
            b.seg_used = 0;
        }
        const int si = b.seg_used;
        b.seg_used = (si + n) % b.segs_cap;
        b.seg_alloc += n;
        return si;
    };
    // Host staging slot the GEMV descriptor is written to and copied from.
    auto seg_host = [&](qwen4exp_state::q4_bufs & b, int d, int si) -> gemv_seg * {
        return cap ? &q4x_.dec_host_segs_[(size_t)d][(size_t)si] : b.host_segs + si;
    };

    // True when `w` was converted into this device's oneDNN int8 store, keyed
    // by either the host pointer or the uploaded device pointer (the q4exp
    // store is keyed by the host pointer; an interior upload by the device
    // one).  The M>1 gemv() path is only valid for such a weight.
    auto hc_up_in_store = [&](int d, const wt & w) {
        dnnl_gemm * D = dnnl_for(d);
        if (!D || !w.data) {
            return false;
        }
        return D->has_weight(w.data) || D->has_weight(wkey(d, w.data));
    };
    const bool dense_dnnl_dec = q4x_.q4_dense_dnnl_dec_;
    static const bool i8_nogemv_c = si::env::flag("PF_I8_NOGEMV");
    // PF_Q4_PREFILL_K32: route the 104 GiB HC up (K=320, which oneDNN's
    // grouped int8 store supports as K%32==0) through the M>1 oneDNN int8
    // GEMM instead of the decode q4_up_gemv kernel (which runs one
    // work-group per token*column).  Near-tie activation quantisation like
    // the already-shipped K=256 (35B) HC up path; =0 restores q4_up_gemv.
    static const bool prefill_k32_c = si::env::i32("PF_Q4_PREFILL_K32", 1) != 0;
    const int R = kMaxB * kMaxT;

    auto dense_weight_key = [&](int d, const wt & w) -> const void * {
        dnnl_gemm * D = dnnl_for(d);
        if (!D || !w.data) {
            return nullptr;
        }
        if (D->has_weight(w.data)) {
            return w.data;
        }
        const void * k1 = wkey(d, w.data);
        if (k1 && k1 != w.data && D->has_weight(k1)) {
            return k1;
        }
        return nullptr;
    };
    // PF_Q4_GEMV_FUSE_MAXN: only use the fused quantize+GEMV launch for
    // matrices with at most this many rows (0 = no cap).  A very wide matrix
    // (the LM head) re-quantizes the activation once per workgroup; above the
    // cap the separate quantize + i8_grp_gemv store path can be cheaper.  A/B
    // knob, default off.
    static const int gemv_fuse_maxn = si::env::i32("PF_Q4_GEMV_FUSE_MAXN", 0);
    // PF_MIXER_GEMV_FAST: route the token-mixer decode GEMVs (gemv_many group
    // and the attention wo projection) through the bit-identical fast grouped
    // int8 kernel (signed dp4a, direct scale planes, rows/WG from the device
    // profile).  Default is profile.decode.mixer_gemv_fast; =0/1 overrides.
    struct actq_cache_t {
        const float * x = nullptr;
        int xs = 0, m = 0, k = 0;
        act_view v;
    };
    auto gemv = [&](int d, const wt & w, const float * x, int xs, float * out, int os, int tb_use, int nb_use,
                    bool fast = false, int rows_use = 0, actq_cache_t * ac = nullptr) {
        if (!w.data || abl_nogemv) {
            return;
        }
        const int nr = rows_use > 0 ? rows_use : n_tok;
        // Decode M=1: one kernel quantizes x and runs the GEMV (the shared
        // int8 store's gemm_i8_quant_group), replacing the separate
        // activation-quantizer and i8_grp_gemv launches per projection.
        if (mode == 0 && n_tok == 1 && dense_dnnl_dec && !is_cpu(d) && w.K > 0 && (w.K % 32) == 0
            && w.N > 0 && os == w.N && (gemv_fuse_maxn <= 0 || w.N <= gemv_fuse_maxn)) {
            dnnl_gemm * DF = dnnl_for(d);
            const void * kf = dense_weight_key(d, w);
            if (DF && kf) {
                const void * keys1[1] = {kf};
                const int n1[1] = {w.N};
                const float * o1[1] = {out};
                const float * r1[1] = {nullptr};
                const float a1[1] = {1.0f};
                const bool fast_ok = fast && d >= 0 && d < (int)q4x_.q4_mixer_fast_.size()
                                     && q4x_.q4_mixer_fast_[(size_t)d] != 0
                                     && DF->gemm_i8_quant_group_fast(x, nullptr, keys1, n1, o1, r1, a1, 1, w.K);
                if (fast_ok || DF->gemm_i8_quant_group(x, nullptr, keys1, n1, o1, r1, a1, 1, w.K)) {
                    return;
                }
            }
        }
        // Prefill: oneDNN's int8 matmul reads the weights once per M-token
        // batch.  The GEMV below reads them once per 32-token block, which is
        // the prefill's dominant cost for the dense trunk.  The head's single
        // row (nb_use == 0) and the odd shapes (HC up K=320, inject N=4) stay
        // on their own paths.
        // PF_Q4_Q2_0_PREFILL=1 is the A/B that routes Q2_0's dense prefill
        // through the dedicated raw kernel instead of the converted int8 store.
        static const bool q2_0_prefill = si::env::flag("PF_Q4_Q2_0_PREFILL");
        // PF_Q4_DEC_NATIVE=1 is the decode A/B: use the native-width stores
        // (u4/k5/cb4) that setup_md_dnnl already registered, instead of the
        // raw GGUF-block fp32 GEMV.  Their decode kernels avoid the per-value
        // bit-plane unpack that dominates Q3_K/IQ4_XS/BF16 dequantization.
        static const bool dec_native = si::env::flag("PF_Q4_DEC_NATIVE");
        if (dec_native && mode == 0 && !is_cpu(d) && (w.K % 32) == 0) {
            dnnl_gemm * DN = dnnl_for(d);
            const void * keys[2] = {w.data, wkey(d, w.data)};
            if (DN) {
                act_view av = DN->quantize(x, nullptr, xs, 0, nr, w.K, /*do_split=*/true);
                static int dbg = 0;
                if (!av.valid() && si::env::flag("PF_Q4_DEC_NATIVE_DEBUG") && dbg++ < 5) {
                    si::logf("[decnat] K=%d N=%d av=invalid\n", w.K, w.N);
                }
                if (av.valid()) {
                    for (const void * key : keys) {
                        const bool w4 = DN->gemm_w4(av, key, nullptr, 1.0f, nr, w.K, out, os);
                        const bool i8 = !w4 && DN->gemm(av, key, nullptr, 1.0f, nr, w.K, out, os);
                        if (w4 || i8) {
                            return;
                        }
                        if (si::env::flag("PF_Q4_DEC_NATIVE_DEBUG") && dbg++ < 5) {
                            si::logf("[decnat] K=%d N=%d key=%p w4=%d i8=%d has=%d/%d/%d\n", w.K, w.N, key,
                                     (int)w4, (int)i8, (int)DN->has_weight_w4(key), (int)DN->has_weight_k5(key),
                                     (int)DN->has_weight_cb4(key));
                        }
                    }
                }
            }
        }
        // Decode reads the oneDNN int8 store when the profile declares the
        // dense weights dnnl-converted (qwen4exp): the raw copy is not uploaded
        // then, so falling through to the raw GEMV would throw.  PF_Q4_DNNL_DEC
        // still overrides for the A/B.
        if (dense_dnnl_dec && mode == 0 && !is_cpu(d) && (w.K % 32) == 0) {
            dnnl_gemm * DD = dnnl_for(d);
            const void * k1 = wkey(d, w.data);
            const void * keys[2] = {w.data, k1};
            for (int kz = 0; kz < 2; kz++) {
                const void * key = keys[kz];
                if (!key || (kz == 1 && key == keys[0])) {
                    continue;
                }
                if (DD && DD->has_weight(key)) {
                    // M>1 (multi-row decode / verify): do_split=true writes the
                    // grouped activation form nat_gemm consumes, and also feeds
                    // the native u4/k5/q3 M=1 GEMVs; on A770 the native batched
                    // GEMM beats oneDNN small-M matmul and has no interop-stream
                    // round trip.  Q8_0's grouped GEMV ignores the split planes.
                    const bool split = true;
                    const int nr_m = nr > 1 ? q4_nat_m_pad(nr) : nr;
                    act_view v = DD->quantize(x, nullptr, xs, 0, nr_m, w.K, split, /*need_sums=*/true);
                    if (v.valid() && DD->gemm(v, key, nullptr, 1.0f, nr_m, w.K, out, os)) {
                        return;
                    }
                }
            }
        }
        const bool prefill_k_ok = (w.K % 256) == 0 || (prefill_k32_c && w.K == 320);
        if (mode != 0 && nb_use > 0 && !is_cpu(d) && prefill_k_ok && w.N >= 8 &&
            (!q2_0_prefill || w.type != 42)) {
            dnnl_gemm * D = dnnl_for(d);
            // q4exp keeps a raw device copy only for non-converted tensors;
            // resolve the store key through dense_weight_key (host pointer
            // first, then the uploaded device key).
            const void * key = dense_weight_key(d, w);
            if (D && key) {
                // MTP verify: do_split=true makes the grouped activation view
                // splittable so gemm() can take the batched nat_gemm kernel
                // (M >= 2 reads the weights once; oneDNN's small-M matmul is
                // ~2-3x slower per byte).  A one-row prefill tail also needs
                // the even/odd planes for the native u4/k5/q3 GEMVs.
                act_view v;
                bool reused = false;
                static const bool reuse_env = si::env::i32("PF_Q4_ACTQ_REUSE", 1) != 0;
                if (reuse_env && ac && !cap && ac->x == x && ac->xs == xs && ac->m == nr && ac->k == w.K
                    && ac->v.valid() && D->view_is_current(ac->v)) {
                    v = ac->v;
                    reused = true;
                }
                if (!reused) {
                    // A single prefill tail row goes through gemm's M==1 grouped
                    // GEMV, which consumes the activation group sums.  Prefill
                    // otherwise quantizes without them, so include M==1 or the
                    // tail token reads stale/zero sums and the stream degenerates.
                    const bool need_sums = q4x_.q4_verify_on_ || nr == 1;
                    v = D->quantize(x, nullptr, xs, 0, nr, w.K, q4x_.q4_verify_on_ || nr == 1, need_sums);
                    if (ac && !cap && v.valid()) {
                        ac->x = x;
                        ac->xs = xs;
                        ac->m = nr;
                        ac->k = w.K;
                        ac->v = v;
                    }
                }
                if (v.valid() && D->gemm(v, key, nullptr, 1.0f, nr, w.K, out, os)) {
                    return;
                }
            }
        }
        gemv_seg s{};
        s.dev = d;
        s.w = wptr(d, w.data);
        s.type = w.type;
        s.K = w.K;
        s.n_rows = w.N;
        s.x = x;
        s.x_stride = xs;
        s.out = out;
        s.out_stride = os;
        s.alpha = 1.0f;
        qwen4exp_state::q4_bufs & b = buf(d);
        const int si = seg_alloc(b, d, 1);
        gemv_seg * sp = b.segs + si;
        if (is_cpu(d)) {
            std::memcpy(sp, &s, sizeof(s));
        } else {
            // The copy source is the pinned ring slot, not a stack temporary,
            // so an async copy stays valid; the kernel is enqueued after it on
            // the same in-order queue and therefore reads the new descriptor.
            if (q4trace) {
                si::logf("[q4] seg copy d=%d K=%d N=%d\n", d, w.K, w.N);
            }
            gemv_seg * hseg = seg_host(b, d, si);
            std::memcpy(hseg, &s, sizeof(s));
            if (gs_on_for(d)) {
                DQ(d).memcpy(sp, hseg, sizeof(s));
            } else if (q4phase) {
                const double tc0 = now_ms();
                DQ(d).memcpy(sp, hseg, sizeof(s)).wait();
                tc_last = now_ms() - tc0;
                t_segc += tc_last;
            } else {
                DQ(d).memcpy(sp, hseg, sizeof(s)).wait();
            }
        }
        if (q4phase) {
            const double tk0 = now_ms();
            BE(d).gemv_group(w.type, sp, 1, w.N, tb_use, 0, nb_use);
            const double te = now_ms();
            if (!is_cpu(d)) {
                DQ(d).wait();
            }
            const double tk = now_ms() - tk0;
            t_gemvk += tk;
            n_gemv_calls++;
            if (si::env::flag("PF_Q4_GEMVDET")) {
                si::logf("[q4gemv] d=%d K=%d N=%d type=%u segc=%.3f enq=%.3f wait=%.3f ms\n", d, w.K, w.N,
                        w.type, tc_last, te - tk0, tk - (te - tk0));
            }
        } else {
            BE(d).gemv_group(w.type, sp, 1, w.N, tb_use, 0, nb_use);
        }
    };

    // One launch for several weights that read the same activation: a single
    // descriptor write and a single dispatch instead of one of each per tensor.
    // The arithmetic is per output row and unchanged, so this is bit-exact; the
    // win is that a 48-row tail (ssm_beta/alpha) stops paying a launch of its
    // own and the matrices overlap each other.  Decode only - the prefill's
    // in-GEMV oneDNN fast path is per tensor.
    struct gemv_item {
        const wt * w;
        float * out;
        int os;
    };
    auto gemv_many = [&](int d, const gemv_item * it, int n, const float * x, int xs, int tb_use, int nb_use) {
        if (abl_nogemv) {
            return;
        }
        dnnl_gemm * DM = !is_cpu(d) ? dnnl_for(d) : nullptr;
        const bool dec_dnnl = ((mode == 0) || q4x_.q4_verify_on_) && !is_cpu(d) && dense_dnnl_dec && DM;
        // Decode M=1: one fused kernel quantizes x and runs all eligible
        // projections sharing it (QKV, GDN qkv+gate, ...).
        if (dec_dnnl && n_tok == 1 && n >= 1 && n <= 4) {
            const void * fk[4];
            int fn[4];
            const float * fo[4];
            const float * fr[4] = {nullptr, nullptr, nullptr, nullptr};
            float fa[4];
            int fe = 0, fK = -1;
            bool ok = true;
            for (int i = 0; i < n; i++) {
                const wt & w = *it[i].w;
                if (!w.data || w.K <= 0 || (w.K % 32) != 0 || w.N <= 0 || it[i].os != w.N) {
                    ok = false;
                    break;
                }
                if (fK < 0) {
                    fK = w.K;
                } else if (fK != w.K) {
                    ok = false;
                    break;
                }
                const void * kh = dense_weight_key(d, w);
                if (!kh) {
                    ok = false;
                    break;
                }
                fk[fe] = kh;
                fn[fe] = w.N;
                fo[fe] = it[i].out;
                fa[fe] = 1.0f;
                fe++;
            }
            if (ok && fe > 0) {
                const bool fast_ok = d >= 0 && d < (int)q4x_.q4_mixer_fast_.size()
                                     && q4x_.q4_mixer_fast_[(size_t)d] != 0
                                     && DM->gemm_i8_quant_group_fast(x, nullptr, fk, fn, fo, fr, fa, fe, fK);
                if (fast_ok || DM->gemm_i8_quant_group(x, nullptr, fk, fn, fo, fr, fa, fe, fK)) {
                    return;
                }
            }
        }
        std::vector<int> raw_idx;
        raw_idx.reserve((size_t)n);
        act_view mv{};
        int mv_k = 0;
        for (int i = 0; i < n; i++) {
            const wt & w = *it[i].w;
            if (!w.data) {
                continue;
            }
            if (dec_dnnl && (w.K % 32) == 0) {
                const void * k1 = wkey(d, w.data);
                const void * keys[2] = {w.data, k1};
                const void * kh = nullptr;
                for (int kz = 0; kz < 2; kz++) {
                    if (keys[kz] && (kz == 0 || keys[kz] != keys[0]) && DM->has_weight(keys[kz])) {
                        kh = keys[kz];
                        break;
                    }
                }
                if (kh) {
                    const int m_g = n_tok > 1 ? q4_nat_m_pad(n_tok) : n_tok;
                    if (!mv.valid() || mv_k != w.K) {
                        mv = DM->quantize(x, nullptr, xs, 0, m_g, w.K, /*do_split=*/true,
                                          /*need_sums=*/true);
                        mv_k = w.K;
                    }
                    if (mv.valid() && DM->gemm(mv, kh, nullptr, 1.0f, m_g, w.K, it[i].out, it[i].os)) {
                        continue;
                    }
                }
            }
            raw_idx.push_back(i);
        }
        const int m = (int)raw_idx.size();
        if (m == 0) {
            return;
        }
        qwen4exp_state::q4_bufs & b = buf(d);
        const int base = seg_alloc(b, d, m);
        gemv_seg * dst = seg_host(b, d, base);
        int total = 0;
        int j = 0;
        for (int qi = 0; qi < m; qi++) {
            const int i = raw_idx[(size_t)qi];
            const wt & w = *it[i].w;
            gemv_seg & s = dst[j];
            s.dev = d;
            s.w = wptr(d, w.data);
            s.type = w.type;
            s.K = w.K;
            s.n_rows = w.N;
            s.x = x;
            s.x_stride = xs;
            s.out = it[i].out;
            s.out_stride = it[i].os;
            s.alpha = 1.0f;
            total += w.N;
            j++;
        }
        // A group used to take its type from segment 0, so a mixed group ran
        // every row through the first segment's kernel.  Dispatch per segment's
        // actual type: the qwen4exp GDN group (Q8_0 wqkv/wgate + F32 beta/alpha)
        // is one fused launch when that is bit-identical, otherwise one launch
        // per consecutive type run.
        bool mixed = false;
        int n8 = 0, n0 = 0, wg_warps = 0, wpr0 = 0;
        bool force_scalar = false;
        // PF_Q4_GEMV_SEGTYPE=0 keeps the per-type runs (the latent mixed-type
        // fix) but does not take the fused Q8_0+F32 launch.  Either way the
        // dispatch follows each segment's actual type.
        static const bool segtype = si::env::i32("PF_Q4_GEMV_SEGTYPE", 1) != 0;
        if (!is_cpu(d) && segtype && m > 1) {
            bool differ = false;
            for (int i = 1; i < m && !differ; i++) {
                differ = dst[i].type != dst[0].type;
            }
            if (differ && gemv_mix_q8_f32_plan(DQ(d), dst, m, tb_use, n8, n0, wg_warps, wpr0, force_scalar)) {
                mixed = true;
            }
        }
        const double tk0 = q4phase ? now_ms() : 0.0;
        gemv_seg * hbase = seg_host(b, d, base);
        if (is_cpu(d)) {
            std::memcpy(b.segs + base, hbase, (size_t)m * sizeof(gemv_seg));
        } else if (gs_on_for(d)) {
            // Async, ordered before the kernel on the same in-order queue; the
            // source slot is not reusable until the ring wraps (see seg_alloc).
            DQ(d).memcpy(b.segs + base, hbase, (size_t)m * sizeof(gemv_seg));
        } else {
            DQ(d).memcpy(b.segs + base, hbase, (size_t)m * sizeof(gemv_seg)).wait();
        }
        if (mixed) {
            BE(d).gemv_mix_q8_f32(b.segs + base, m, n8, n0, wg_warps, wpr0, force_scalar);
        } else {
            int start = 0;
            while (start < m) {
                const uint32_t rt = dst[start].type;
                int rows = dst[start].n_rows;
                int end = start + 1;
                while (end < m && dst[end].type == rt) {
                    rows += dst[end].n_rows;
                    end++;
                }
                BE(d).gemv_group(rt, b.segs + base + start, end - start, rows, tb_use, 0, nb_use);
                start = end;
            }
        }
        if (q4phase) {
            const double te = now_ms();
            if (!is_cpu(d)) {
                DQ(d).wait();
            }
            const double tk = now_ms() - tk0;
            t_gemvk += tk;
            n_gemv_calls++;
            if (si::env::flag("PF_Q4_GEMVDET")) {
                si::logf("[q4gemv] group d=%d n=%d total=%d mixed=%d enq=%.3f wait=%.3f ms:", d, m, total,
                        (int)mixed, te - tk0, tk - (te - tk0));
                for (int i = 0; i < n; i++) {
                    if (it[i].w->data) {
                        si::logf(" [type=%u K=%d N=%d]", it[i].w->type, it[i].w->K, it[i].w->N);
                    }
                }
                si::logf("\n");
            }
        }
    };
    // host GEMV helpers (the shared expert and PLE); TB is the token count.
    // PF_Q4_PLE_CHUNK: 0 = the old one-job-per-row dispatch, 1 = the default
    // chunk, N > 1 = N rows per pool job.  Every row still goes through
    // gemv_row with the same arguments, so the output is bit-identical.
    static const int ple_chunk_env = si::env::i32("PF_Q4_PLE_CHUNK", 1);
    const int ple_chunk = ple_chunk_env <= 0 ? 0 : (ple_chunk_env == 1 ? kPleChunkRows : ple_chunk_env);
    auto hgemv1 = [&](const wt & w, const float * x, int xs, float * out, int os) {
        cpu_gemv_seg s{};
        s.w = w.data;
        s.type = w.type;
        s.K = w.K;
        s.n_rows = w.N;
        s.x = x;
        s.x_stride = xs;
        s.out = out;
        s.out_stride = os;
        s.alpha = 1.0f;
        cpu_gemv_group(w.type, &s, 1, w.N, n_tok, 0, 0, 0, ple_chunk);
    };
    // The PLE's key and value projections read the same activation and are both
    // Q8_0 in the shipped files, so they can share one pool region (two
    // segments, one dispatch).  The row arithmetic is per segment and per row,
    // unchanged; a type mismatch falls back to the two calls.
    auto hgemv2 = [&](const wt & a, const wt & b, const float * x, int xs, float * oa, int osa, float * ob, int osb) {
        if (a.type != b.type) {
            hgemv1(a, x, xs, oa, osa);
            hgemv1(b, x, xs, ob, osb);
            return;
        }
        cpu_gemv_seg s[2]{};
        const wt * ws[2] = {&a, &b};
        float * outs[2] = {oa, ob};
        const int strides[2] = {osa, osb};
        for (int i = 0; i < 2; i++) {
            s[i].w = ws[i]->data;
            s[i].type = ws[i]->type;
            s[i].K = ws[i]->K;
            s[i].n_rows = ws[i]->N;
            s[i].x = x;
            s[i].x_stride = xs;
            s[i].out = outs[i];
            s[i].out_stride = strides[i];
            s[i].alpha = 1.0f;
        }
        cpu_gemv_group(a.type, s, 2, a.N + b.N, n_tok, 0, 0, 0, ple_chunk);
    };
    auto hgate_up = [&](const wt & g, const wt & u, const float * x, int xs, float * sh, int sh_stride) {
        for (int which = 0; which < 2; which++) {
            const wt & w = which ? u : g;
            cpu_gemv_seg s{};
            s.w = w.data;
            s.type = w.type;
            s.K = w.K;
            s.n_rows = w.N;
            s.x = x;
            s.x_stride = xs;
            s.out = sh + (which ? g.N : 0);
            s.out_stride = sh_stride;
            s.alpha = 1.0f;
            cpu_gemv_group(w.type, &s, 1, w.N, n_tok, 0, 0, 0);
        }
    };
    auto hdown = [&](const wt & w, float * sh, int sh_stride, float * out, int os, bool act) {
        if (w.K % 256 != 0) {
            // the generic host GEMV works in 256-value superblocks and would
            // truncate this row; the shared expert's down projection is K=640
            cpu_q4_arb_gemv(w.data, w.type, sh, sh_stride, act ? sh + hp.n_ff : nullptr, out, os, n_tok, w.K, w.N);
            return;
        }
        cpu_gemv_seg s{};
        s.w = w.data;
        s.type = w.type;
        s.K = w.K;
        s.n_rows = w.N;
        s.x = sh;
        s.x_stride = sh_stride;
        s.act_up = act ? sh + hp.n_ff : nullptr;
        s.out = out;
        s.out_stride = os;
        s.alpha = 1.0f;
        cpu_gemv_group(w.type, &s, 1, w.N, n_tok, 0, 0, 0);
    };

    // Fusion A/B switches (all default on): PF_Q4_FUSE_HCN combines the HC
    // residual update with the next HC norm; PF_Q4_FUSE_SILU folds the HC
    // silu_scale into the down GEMV epilogue; PF_Q4_FUSE_FFN folds the routed
    // reduce + shared gate add into one launch.  =0 restores the old kernel pair.
    static const bool fuse_hcn_c = si::env::i32("PF_Q4_FUSE_HCN", 1) != 0;
    static const bool fuse_silu_c = si::env::i32("PF_Q4_FUSE_SILU", 1) != 0;
    static const bool fuse_ffn_c = si::env::i32("PF_Q4_FUSE_FFN", 1) != 0;
    static const bool fuse_rtq_c = si::env::i32("PF_Q4_FUSE_RTQ", 1) != 0;
    static const bool fuse_hcm_c = si::env::i32("PF_Q4_FUSE_HCM", 1) != 0;
    static const bool fuse_hcd_c = si::env::i32("PF_Q4_FUSE_HCD", 0) != 0;
    // Token-mixer fusion (q4_mixer.cpp): PF_Q4_FUSE_GN folds gated_norm into
    // the ssm_out GEMV's quant phase (bit-identical, M==1 decode only).
    static const bool fuse_gn_c = si::env::i32("PF_Q4_FUSE_GN", 1) != 0;
    const bool fuse_hcn = fuse_hcn_c;
    const bool fuse_silu = fuse_silu_c;
    const bool fuse_ffn = fuse_ffn_c;
    const bool fuse_rtq = fuse_rtq_c;
    const bool fuse_hcm = fuse_hcm_c;
    // ---- phase attribution (PF_Q4_PHASE, decode only) ---------------------
    // On an in-order queue a phase boundary without a wait charges its work to
    // whoever blocks next, so every boundary here waits.  Diagnostic only: the
    // waits cost a few ms over a token and are gated off in production.
    struct hc_ph {
        double norm = 0, lo = 0, silu = 0, up = 0, inj = 0, mix = 0, comb = 0;
        bool rest = true; // false: the FFN group, which is inside the moe timing
    };
    hc_ph ph_ha, ph_hf;
    ph_hf.rest = false;
    // PF_Q4_HCTIME: device time of the four small HC elementwise kernels from
    // their event profiling info, so the split is measured without a wait (on
    // an in-order queue a wait charges the next kernel's stall to them).
    static const bool hctime_flag = si::env::flag("PF_Q4_HCTIME");
    const bool hctime = hctime_flag && mode == 0;
    std::vector<std::pair<int, sycl::event>> hc_evs; // 0 norm, 1 silu, 2 mix, 3 combine
    if (hctime) {
        hc_evs.reserve(8 * (size_t)hp.n_layer + 8);
    }
    double t_ple = 0, t_gg = 0, t_gc = 0, t_gn = 0, t_go = 0;
    double t_ag = 0, t_ar = 0, t_ac = 0, t_ao = 0;
    double t_xc = 0, t_head = 0, t_emb = 0, t_cpu_rest = 0;
    int n_gdn_l = 0, n_attn_l = 0;
    static const bool q4time = si::env::flag("PF_Q4_TIME");
    static const bool qsatime_env = si::env::flag("PF_QSA_TIME");
    const bool qsatime = qsatime_env && !pp;
    // PF_Q4_STEP_TIME: split the decode wall into host submission (from the
    // forward entry to the last enqueue, before the QSA-flush wait and the final
    // drain) and total.  A graph can only recover the submission half, so this
    // decides whether capture is worth it for a given shape.
    static const bool steptime = si::env::flag("PF_Q4_STEP_TIME");
    const double t_step0 = steptime ? now_ms() : 0.0;
    struct rusage step_ru0 {};
    if (steptime) {
        getrusage(RUSAGE_THREAD, &step_ru0);
    }
    double t_submit = 0.0;
    const double t_start = (q4time || q4seg) ? now_ms() : 0.0;
    // Wall clock of the whole forward, printed with PF_QSA_TIME.  The `[q4]`
    // line above is emitted before the LM head and the deferred QSA flush, so
    // its moe+rest sum is not a token time when the QSA update is deferred;
    // this one is taken after the final synchronise.
    const double t_wall0 = qsatime ? now_ms() : 0.0;
    double t_qsa = 0.0;
    if (!pp) {
        q4x_.qsa.copy_ms = q4x_.qsa.gemv_ms = q4x_.qsa.upd_ms = q4x_.qsa.sel_ms = q4x_.qsa.attn_ms = 0.0;
        q4x_.qsa.rows = q4x_.qsa.nsel = 0;
    }
    // PF_Q4_UPSTAT: the upload split for this forward (host copy into the
    // staging ring, device-copy enqueues, ring-slot waits, bytes).
    const bool upstat = si::env::flag("PF_Q4_UPSTAT") && !q4x_.q4_super_on_;
    const double up_c0 = upstat ? q4x_.q4_up_copy_ms_ : 0.0;
    const double up_e0 = upstat ? q4x_.q4_up_enq_ms_ : 0.0;
    const double up_w0 = upstat ? q4x_.q4_up_wait_ms_ : 0.0;
    const double up_d0 = upstat ? q4x_.q4_up_dma_ms_ : 0.0;
    const size_t up_b0 = upstat ? q4x_.q4_up_bytes_ : 0;
    const size_t up_n0 = upstat ? q4x_.q4_up_calls_ : 0;
    double t_moe = 0.0, t_route = 0.0, t_exp = 0.0, t_shared = 0.0, t_cp = 0.0;
    // PF_Q4_PF_STATS: what the prefill's two-pass batching costs in upload
    // traffic and kernel launches (one line per forward).  Diagnostic only.
    size_t pf_upb = 0;
    int pf_layers = 0, pf_batches = 0, pf_act = 0;
    auto ph0 = [&](int d) {
        if (!q4phase) {
            return 0.0;
        }
        if (!is_cpu(d)) {
            DQ(d).wait();
        }
        return now_ms();
    };
    auto ph1 = [&](int d, double t0, double & acc, bool rest) {
        if (!q4phase) {
            return;
        }
        if (!is_cpu(d)) {
            DQ(d).wait();
        }
        const double dt = now_ms() - t0;
        acc += dt;
        if (rest && is_cpu(d)) {
            t_cpu_rest += dt;
        }
    };

    // PF_Q4_FUSE_HCD: the residual combine + next HC norm + the down GEMV +
    // silu run as one decode launch (q4_hc_combine_down_launch).  The combine
    // is deferred from hc_combine to the next hc_mix, which validates the down
    // geometry and falls back to the unfused combine_norm when it cannot fuse.
    // Off by default: bit-identical, but measured ~0.1-0.2 ms/token slower at
    // depth 512 (each of the 16 down work-groups repeats the combine work).
    struct hc_combine_pending {
        bool pending = false;
        int dev = 0;
        const float * block = nullptr;
        const float * inject = nullptr;
        const float * norm = nullptr;
    };
    hc_combine_pending hc_pend;
    // Round-12 cooperative HC sublayer (PF_Q4_HC_COOP / profile decode.hc_coop):
    // hc_combine defers the combine+norm+quant to the following hc_mix, which
    // runs combine+norm+quant + down+silu + up+mix+inject as ONE persistent
    // 32x1024 grid kernel (q4_hc_sublayer_coop_launch).  If the next hc_mix
    // cannot use the cooperative kernel, the deferred combine is flushed with
    // the existing separate launcher (same arithmetic, bit-identical).  With
    // PF_Q4_HC_COOP_COMBINE=0 only down+silu + up+mix+inject are merged (the
    // combine+norm+quant stays the separate launch at hc_combine).
    struct hc_coop_pending {
        bool pending = false;
        int dev = 0;
        const float * block = nullptr;
        const float * inject = nullptr;
        const float * norm = nullptr;
        const wt * down = nullptr;
    };
    hc_coop_pending hc_cpend;
    // Per-device flag: the last hc_combine produced the prequantized activation
    // in b.hc_xq/b.hc_asa for the immediately following hc_mix down GEMV.
    std::vector<char> & hc_q_ready = q4x_.q4_hc_q_ready_;
    static const bool hcfuse = si::env::i32("PF_Q4_HCFUSE", 1) != 0;
    // Prefill HC fast path (qwen4exp 35B geometry): combine+norm writes the
    // per-32 grouped-int8 activation alongside xn, then the oneDNN grouped
    // int8 down GEMM binds it directly (no separate activation quantizer).
    // Falls back to the original gemv path when the geometry/store does not
    // match or the flag is off.
    static const bool hc_pf_c = si::env::i32("PF_Q4_HC_PF", 1) != 0;
    static const bool hc_pf_q_c = si::env::i32("PF_Q4_HC_PF_Q", 1) != 0;
    // Fuse the HC up input silu with its activation quantizer (and bind the
    // quantized activation directly to the oneDNN up GEMM).
    static const bool hc_pf_siluq_c = si::env::i32("PF_Q4_HC_SILUQ", 1) != 0;
    // Prefill combine skips the 32 KiB/token xn write and stores the RMS scale;
    // inject/mix reconstructs (residual * scale) * norm_w on the fly.
    static const bool hc_nox_c = si::env::i32("PF_Q4_HC_NOXN", 1) != 0;
    static const bool hc_injcomb_c = si::env::i32("PF_Q4_HC_INJCOMB", 1) != 0;
    static const bool hc_mixq_c = si::env::i32("PF_Q4_HC_MIXQ", 0) != 0;
    auto hc_pf_geom = [&](int d) {
        return hc_pf_c && !is_cpu(d) && (mode == 2 || (mode == 1 && n_tok > 1)) && n_tok > 1
               && !q4x_.q4_verify_on_ && !cap && hc == 4 && n_embd == 2048 && q4_hp(hp).hc_low_rank == 256
               && hc_dim == 8192;
    };
    auto hc_nox_ok = [&](int d, const hc_wt & H, const float * inj_f32) {
        return hc_nox_c && hc_pf_geom(d) && hcfuse && !is_cpu(d) && H.inject.type == 8 && H.inject.K == hc_dim
               && H.inject.N == hc && inj_f32 && H.norm && d >= 0 && d < (int)q4x_.q4b_.size()
               && q4x_.q4b_[(size_t)d].hc_scale;
    };
    auto hc_mix = [&](int d, const hc_wt & H, float *& inject, hc_ph & ph, bool xn_ready, bool nox_ready,
                      const float * inj_f32, const uint16_t * down_sc_t, int wslot, bool inj_ready = false) {
        qwen4exp_state::q4_bufs & b = buf(d);
        const int lowr = q4_hp(hp).hc_low_rank;
        bool nox = nox_ready && hc_nox_c && hc_pf_geom(d);
        // Cooperative HC sublayer attempt (shared by the deferred-combine and
        // the down+up-only arms).  All geometry/store gates live in the
        // launcher too; this mirrors the existing fused-path predicates so a
        // disabled component leaves the old path untouched.
        auto hc_coop_try = [&](bool do_combine, const float * c_block, const float * c_inject, const float * c_norm,
                               float c_eps) -> bool {
            if (is_cpu(d) || d < 0 || d >= (int)q4x_.q4_hc_coop_on_.size()
                || q4x_.q4_hc_coop_on_[(size_t)d] == 0 || !fuse_hcn || !fuse_silu || !fuse_hcm || !hcfuse
                || fuse_hcd_c || mode != 0 || n_tok != 1 || !dense_dnnl_dec || abl_nogemv || hc != 4 || lowr != 256
                || n_embd != 2048 || (hc_dim % 32) != 0 || H.down.K != hc_dim || H.down.N != lowr
                || H.up.K != lowr || H.up.N != hc_dim || H.inject.K != hc_dim || H.inject.N != hc
                || !b.hc_xq || !b.hc_asa || !down_sc_t || !b.hc_coop_bar || wslot < 0
                || wslot >= hp.n_layer * 2) {
                return false;
            }
            const bool inj_f32_type = H.inject.type != 8 && H.inject.type != 30 && H.inject.type != 7;
            static const bool inj_par = si::env::i32("PF_Q4_INJECT", 1) != 0;
            const bool inj_ok = H.inject.type == 8 || (inj_f32_type && inj_par && (n_embd % 256) == 0);
            dnnl_gemm * DF = dnnl_for(d);
            const void * kd = DF ? dense_weight_key(d, H.down) : nullptr;
            const void * ku = DF ? dense_weight_key(d, H.up) : nullptr;
            const void * iw = wptr(d, H.inject.data);
            const int8_t * dw8 = nullptr;
            const uint16_t * dwsc = nullptr;
            const int8_t * uw8 = nullptr;
            const uint16_t * uwsc = nullptr;
            int dwk = 0, dwn = 0, uwk = 0, uwn = 0;
            if (!inj_ok || !DF || !kd || !ku || !iw || !down_sc_t) {
                return false;
            }
            if (!DF->weight_i8_group_planes(kd, &dw8, &dwsc, &dwk, &dwn) || !dw8 || !dwsc || dwk != hc_dim
                || dwn != lowr) {
                return false;
            }
            if (!DF->weight_i8_group_planes(ku, &uw8, &uwsc, &uwk, &uwn) || !uw8 || !uwsc || uwk != lowr
                || uwn != hc_dim || (((uintptr_t)uw8 & 15) != 0)) {
                return false;
            }
            const float * iw_f32 = (H.inject.type == 8 && inj_f32) ? inj_f32 : nullptr;
            float * gate_dst = q4dbg ? b.gate : nullptr;
            uint32_t * bar = b.hc_coop_bar + (size_t)wslot * 64;
            const double tp = ph0(d);
            sycl::event cev;
            const bool ok = q4_hc_sublayer_coop_launch(
                    DQ(d), do_combine, do_combine ? b.res : nullptr, c_block, c_inject, c_norm, b.xn, b.hc_xq,
                    b.hc_asa, c_eps, dw8, down_sc_t, b.lo, uw8, uwsc, gate_dst, iw, iw_f32, H.inject.type, b.xn,
                    hc_dim, b.inj, hc_dim, hc, b.mixed, hc, n_embd, lowr, inv_hc, bar,
                    hctime ? &cev : nullptr);
            if (!ok) {
                return false;
            }
            if (hctime) {
                hc_evs.emplace_back(4, cev);
            }
            if (hc_q_ready.size() > (size_t)d) {
                hc_q_ready[(size_t)d] = 0;
            }
            ph1(d, tp, ph.up, ph.rest);
            return true;
        };
        // A deferred combine runs first: either folded into the cooperative
        // kernel (do_combine=true) or flushed with the existing launcher.
        if (hc_cpend.pending) {
            hc_coop_pending p = hc_cpend;
            hc_cpend.pending = false;
            if (p.dev == d && hc_coop_try(true, p.block, p.inject, p.norm, hp.rms_eps)) {
                dbg_stats("hc_lo_pre", d, b.lo, (size_t)n_tok * lowr, 0);
                dbg_stats("hc_gate", d, b.gate, (size_t)n_tok * hc_dim, hc);
                dbg_stats("hc_inject", d, b.inj, (size_t)n_tok * hc, 0);
                inject = b.inj;
                return;
            }
            qwen4exp_state::q4_bufs & pb = buf(p.dev);
            const double tc0 = ph0(p.dev);
            bool hcq_done = false;
            if (!is_cpu(p.dev)) {
                if (q4_hcq_on.size() > (size_t)p.dev && q4_hcq_on[(size_t)p.dev] && p.down && mode == 0
                    && n_tok == 1 && dense_dnnl_dec && !abl_nogemv && hc == 4 && n_embd == 2048
                    && (hc_dim % 32) == 0 && pb.hc_xq && pb.hc_asa) {
                    dnnl_gemm * DF = dnnl_for(p.dev);
                    const void * kf = dense_weight_key(p.dev, *p.down);
                    const int8_t * w8 = nullptr;
                    const uint16_t * wsc = nullptr;
                    int wk = 0, wn = 0;
                    if (DF && kf && DF->weight_i8_group_planes(kf, &w8, &wsc, &wk, &wn) && wk == hc_dim
                        && wn == lowr && w8 && wsc) {
                        sycl::event e = q4_hc_combine_norm_quant_launch(
                                DQ(p.dev), pb.res, p.block, p.inject, p.norm, pb.xn, pb.hc_xq, pb.hc_asa, n_tok,
                                n_embd, hc, hp.rms_eps);
                        if (hctime) {
                            hc_evs.emplace_back(3, e);
                        }
                        if (hc_q_ready.size() > (size_t)p.dev) {
                            hc_q_ready[(size_t)p.dev] = 1;
                        }
                        hcq_done = true;
                    }
                }
                if (!hcq_done) {
                    sycl::event e = q4_hc_combine_norm_launch(DQ(p.dev), pb.res, p.block, p.inject, p.norm, pb.xn,
                                                              n_tok, n_embd, hc, hp.rms_eps);
                    if (hctime) {
                        hc_evs.emplace_back(3, e);
                    }
                    if (hc_q_ready.size() > (size_t)p.dev) {
                        hc_q_ready[(size_t)p.dev] = 0;
                    }
                }
            } else {
                cpu_q4_hc_combine(pb.res, p.block, p.inject, nullptr, n_tok, n_embd, hc);
            }
            if (p.dev == d) {
                xn_ready = true;
                nox = false;
                ph1(d, tc0, ph.comb, ph.rest);
            }
        }
        bool hcd_done = false;
        if (hc_pend.pending) {
            const hc_combine_pending p = hc_pend;
            hc_pend.pending = false;
            bool fused = false;
            if (!cap && p.dev == d && fuse_hcd_c && fuse_hcn && fuse_silu && mode == 0 && n_tok == 1
                && dense_dnnl_dec && !is_cpu(d) && !abl_nogemv && hc == 4 && lowr == 256
                && n_embd == 2048 && H.down.K == hc_dim && H.down.N == lowr
                && p.norm == wf32(d, H.norm) && si::dev::wg_clamped_for_queue(DQ(d), 512) >= 512) {
                dnnl_gemm * DF = dnnl_for(d);
                const void * kf = dense_weight_key(d, H.down);
                const int8_t * w8 = nullptr;
                const uint16_t * wsc = nullptr;
                int wk = 0, wn = 0;
                const int ngd = hc_dim / 32;
                const size_t slm =
                        (size_t)hc_dim + (size_t)ngd * 6 + (size_t)16 * (size_t)ngd * 2 + (size_t)4 * 8 * 4;
                if (DF && kf && DF->weight_i8_group_planes(kf, &w8, &wsc, &wk, &wn) && wk == hc_dim && wn == lowr
                    && w8 && wsc && (((uintptr_t)w8 & 15) == 0)
                    && slm <= (size_t)si::dev::for_queue(DQ(d)).slm.budget_bytes / 2) {
                    const double tp = ph0(d);
                    sycl::event e = q4_hc_combine_down_launch(DQ(d), b.res, b.res_alt, p.block, p.inject, p.norm,
                                                              b.xn, b.lo, w8, wsc, hc_dim, lowr, n_embd, hp.rms_eps,
                                                              inv_hc);
                    if (hctime) {
                        hc_evs.emplace_back(1, e);
                    }
                    std::swap(b.res, b.res_alt);
                    b.res_swapped = !b.res_swapped;
                    ph1(d, tp, ph.lo, ph.rest);
                    dbg_stats("hc_lo_pre", d, b.lo, (size_t)n_tok * lowr, 0);
                    fused = true;
                    hcd_done = true;
                    xn_ready = true;
                }
            }
            if (!fused && p.dev == d) {
                // Same combine+norm the old path would have run; keeps the
                // output identical when the down geometry cannot fuse.
                const double tp = ph0(d);
                sycl::event e = q4_hc_combine_norm_launch(DQ(d), b.res, p.block, p.inject, p.norm, b.xn, n_tok,
                                                          n_embd, hc, hp.rms_eps);
                if (hctime) {
                    hc_evs.emplace_back(3, e);
                }
                ph1(d, tp, ph.comb, ph.rest);
                xn_ready = true;
            } else if (!fused) {
                qwen4exp_state::q4_bufs & pb = buf(p.dev);
                q4_hc_combine_norm_launch(DQ(p.dev), pb.res, p.block, p.inject, p.norm, pb.xn, n_tok, n_embd, hc,
                                          hp.rms_eps);
                xn_ready = false;
            }
        }
        if (!xn_ready) {
            double t0 = ph0(d);
            nox = false;
            if (is_cpu(d)) {
                cpu_q4_hc_norm(b.res, H.norm, b.xn, nullptr, n_tok, n_embd, hc, hp.rms_eps);
            } else {
                // PF_Q4_PF_SUPER splits the layer so the previous layer's
                // combine does not precompute this norm.  Match the exact
                // path the chunked forward would take for this layer: a fused
                // combine_norm (profile WG) only when the previous layer could
                // precompute the next layer's attention norm (same device, not
                // crossing into the PLE layer); standalone default WG
                // otherwise (layer 0, device split, PLE layer, fuse_hcn=0).
                int wg_ov = 0;
                if (q4x_.q4_super_on_ && fuse_hcn) {
                    const int cur_il = q4x_.q4_super_il_;
                    if (cur_il > 0) {
                        const layer_t & LC = m.layers[(size_t)cur_il];
                        const int pdev = multi ? layer_dev_[(size_t)(cur_il - 1)] : 0;
                        const bool ple_next = (cur_il == q4_hp(hp).ple_layer) && q4_layer(LC).ple.ok()
                                              && !si::env::flag("PF_Q4_NOPLE");
                        const bool pre_fused = (pdev == d) && !ple_next && q4_layer(LC).hc_attn.ok()
                                               && q4_layer(LC).hc_attn.norm;
                        if (pre_fused) {
                            sycl::queue & qn = DQ(d);
                            wg_ov = si::dev::profile_int(qn, "PF_Q4_HCN_WG",
                                                         si::dev::for_queue(qn).shape.hc_combine_wg);
                        }
                    }
                }
                sycl::event e = q4_hc_norm_launch(DQ(d), b.res, wf32(d, H.norm), b.xn, n_tok, n_embd, hc, hp.rms_eps,
                                                  wg_ov);
                if (hctime) {
                    hc_evs.emplace_back(0, e);
                }
            }
            ph1(d, t0, ph.norm, ph.rest);
            dbg_stats("hc_norm", d, b.xn, (size_t)n_tok * hc_dim, hc);
        }
        double t0 = 0.0;
        bool hc_up_csr = false;
        if (!hcd_done) {
            const int dqc = (d >= 0 && d < (int)hc_q_ready.size()) ? d : 0;
            const bool hcq_armed = (d >= 0 && d < (int)hc_q_ready.size()) ? (hc_q_ready[(size_t)d] != 0) : false;
            // Round-12 cooperative down+silu + up+mix+inject from the already
            // prequantized activation (combine ran as a separate launch).
            if (hcq_armed && q4_hcq_on.size() > (size_t)d && d >= 0
                && q4_hcq_on[(size_t)d] && down_sc_t && hc_coop_try(false, nullptr, nullptr, nullptr, hp.rms_eps)) {
                dbg_stats("hc_lo_pre", d, b.lo, (size_t)n_tok * lowr, 0);
                dbg_stats("hc_gate", d, b.gate, (size_t)n_tok * hc_dim, hc);
                dbg_stats("hc_inject", d, b.inj, (size_t)n_tok * hc, 0);
                inject = b.inj;
                return;
            }
            t0 = ph0(d);
            bool down_silu_fused = false;
            bool down_raw = false;
            if (hc_pf_geom(d) && hc_pf_q_c && hcq_armed && H.down.type == 8 && !abl_nogemv && b.hc_xq && b.hc_asa
                && H.down.K == hc_dim && H.down.N == lowr) {
                dnnl_gemm * DF = dnnl_for(d);
                const void * kf = DF ? dense_weight_key(d, H.down) : nullptr;
                if (DF && kf && DF->gemm_i8_csr_nocorr(kf, b.hc_xq, b.hc_asa, n_tok, hc_dim, b.lo, lowr)) {
                    down_raw = true;
                }
                if (d >= 0 && d < (int)hc_q_ready.size()) {
                    hc_q_ready[(size_t)d] = 0;
                }
            }
            if (nox && !down_raw) {
                // The down GEMM declined the prequantized activation; rebuild
                // xn so the generic down/up/inject fallback has valid input.
                q4_hc_norm_launch(DQ(d), b.res, wf32(d, H.norm), b.xn, n_tok, n_embd, hc, hp.rms_eps);
                nox = false;
            }
            if (hcdn_rows && q4x_.q4_verify_on_ && dense_dnnl_dec && !is_cpu(d) && !abl_nogemv && hc == 4
                && lowr == 256 && n_embd == 2048 && hc_dim == 8192 && H.down.K == hc_dim && H.down.N == lowr
                && down_sc_t) {
                // MTP verify: the M-row (2..9) split over output columns gives
                // N=256 work-groups instead of the nat M-row GEMM's 8.
                dnnl_gemm * DF = dnnl_for(d);
                const void * kf = dense_weight_key(d, H.down);
                const int8_t * w8 = nullptr;
                const uint16_t * wsc = nullptr;
                int wk = 0, wn = 0;
                if (DF && kf && DF->weight_i8_group_planes(kf, &w8, &wsc, &wk, &wn) && wk == hc_dim && wn == lowr
                    && w8 && wsc) {
                    const int8_t * xq = nullptr;
                    const uint16_t * asa = nullptr;
                    if (hcq_armed && b.hc_xq && b.hc_asa) {
                        // combine_norm_quant already produced this sublayer's
                        // activation in b.hc_xq/asa (M rows contiguous).
                        xq = b.hc_xq;
                        asa = b.hc_asa;
                        if (d < (int)hc_q_ready.size()) hc_q_ready[(size_t)d] = 0;
                    } else {
                        act_view v = DF->quantize(b.xn, nullptr, hc_dim, 0, n_tok, hc_dim, false);
                        xq = DF->act_grp_data(v);
                        asa = DF->act_grp_scales(v);
                    }
                    if (xq && asa
                        && q4_hc_down_quant_rows_launch(DQ(d), xq, asa, w8, down_sc_t, b.lo, n_tok, hc_dim, lowr,
                                                        inv_hc)) {
                        down_silu_fused = true;
                    }
                }
            }
            if (fuse_silu && mode == 0 && n_tok == 1 && dense_dnnl_dec && !is_cpu(d) && !abl_nogemv && lowr > 0
                && H.down.K == hc_dim && H.down.N == lowr && (hc_dim % 32) == 0) {
                dnnl_gemm * DF = dnnl_for(d);
                const void * kf = dense_weight_key(d, H.down);
                if (DF && kf) {
                    if (hcq_armed && q4_hcq_on.size() > (size_t)dqc && q4_hcq_on[(size_t)dqc] != 0) {
                        const int8_t * w8 = nullptr;
                        const uint16_t * wsc = nullptr;
                        int wk = 0, wn = 0;
                        if (DF->weight_i8_group_planes(kf, &w8, &wsc, &wk, &wn) && wk == hc_dim && wn == lowr
                            && b.hc_xq && b.hc_asa
                            && q4_hc_down_quant_launch(DQ(d), b.hc_xq, b.hc_asa, w8, wsc, b.lo, hc_dim, lowr, inv_hc,
                                                      down_sc_t)) {
                            down_silu_fused = true;
                        }
                    }
                    if (hcq_armed && d >= 0 && d < (int)hc_q_ready.size()) {
                        hc_q_ready[(size_t)d] = 0;
                    }
                    if (!down_silu_fused) {
                        const void * keys1[1] = {kf};
                        const int n1[1] = {lowr};
                        const float * o1[1] = {b.lo};
                        const float * r1[1] = {nullptr};
                        const float a1[1] = {1.0f};
                        down_silu_fused =
                                DF->gemm_i8_quant_group(b.xn, nullptr, keys1, n1, o1, r1, a1, 1, hc_dim, inv_hc);
                    }
                } else if (hcq_armed && d >= 0 && d < (int)hc_q_ready.size()) {
                    hc_q_ready[(size_t)d] = 0;
                }
            } else if (hcq_armed && d >= 0 && d < (int)hc_q_ready.size()) {
                hc_q_ready[(size_t)d] = 0;
            }
            if (q4x_.q4_verify_on_ && mode != 0 && d >= 0 && d < (int)hc_q_ready.size()) {
                // The prequantized activation (if any) belongs to this sublayer
                // only; a fallback down must not leave it armed for the next.
                hc_q_ready[(size_t)d] = 0;
            }
            if (!down_silu_fused && !down_raw) {
                gemv(d, H.down, b.xn, hc_dim, b.lo, lowr, tb, nblocks);
            }
            ph1(d, t0, ph.lo, ph.rest);
            dbg_stats("hc_lo_pre", d, b.lo, (size_t)n_tok * lowr, 0);
            if (!down_silu_fused) {
                t0 = ph0(d);
                if (hc_pf_geom(d) && hc_pf_siluq_c && !is_cpu(d) && lowr == 256 && H.up.K == lowr
                    && H.up.N == hc_dim && hc_up_in_store(d, H.up) && b.hc_xq_up && b.hc_asa_up && !q4dbg
                    && !abl_nogemv
                    && q4_hc_prefill_siluq_launch(DQ(d), b.lo, b.hc_xq_up, b.hc_asa_up, n_tok, lowr, inv_hc)) {
                    hc_up_csr = true;
                } else if (is_cpu(d)) {
                    cpu_q4_silu_scaled(b.lo, n_tok * lowr, inv_hc);
                } else {
                    sycl::event e = q4_silu_scale_launch(DQ(d), b.lo, n_tok * lowr, inv_hc);
                    if (hctime) {
                        hc_evs.emplace_back(1, e);
                    }
                }
                ph1(d, t0, ph.silu, ph.rest);
            }
        }
        // K = hc_low_rank (256 here, 320 in the 104 GiB file) is not always a
        // 256 multiple, and the HC up is a dense 256->8192 matmul run twice a
        // layer.  A prefill chunk (M = hundreds of tokens) must use the shared
        // oneDNN int8 GEMM (the weight is in that store via visit_dense_wts), so
        // route M>1 through gemv(); the single-token decode keeps the warp-per-
        // column Q8_0 kernel (`q4_up_gemv_launch`), which is the faster shape at
        // M=1.  The old direct call ran the decode kernel at prefill M and cost
        // ~0.8 s of a 512-token prefill.
        t0 = ph0(d);
        // PF_Q4_FUSE_HCM: one decode launch for the up GEMV + inject + mix
        // (q4_hc_up_mix_inject_launch), specialized for the 35B geometry
        // (hc 4, low-rank 256).  =0 restores the old up + inject/mix launches.
        bool hc_up_fused = false;
        if (!is_cpu(d) && q4x_.q4_verify_on_ && mode != 0 && n_tok >= 2 && n_tok <= 9 && hcfuse && dense_dnnl_dec
            && !abl_nogemv && hc == 4 && lowr == 256 && n_embd == 2048 && hc_dim == 8192 && H.up.K == lowr
            && H.up.N == hc_dim && H.inject.type == 8 && H.inject.K == hc_dim && H.inject.N == hc && inj_f32
            && d >= 0 && d < (int)q4x_.q4_vfy_hc_up_.size() && q4x_.q4_vfy_hc_up_[(size_t)d] != 0) {
            // M-row verify tail: quantize lo + up + mix + inject in one launch
            // (the 4-stream up weight is read once for all M rows).
            dnnl_gemm * DF = dnnl_for(d);
            const void * key = dense_weight_key(d, H.up);
            const int8_t * w8 = nullptr;
            const uint16_t * wsc = nullptr;
            int wk = 0, wn = 0;
            float * gate_dst = q4dbg ? b.gate : nullptr;
            if (DF && key && (((uintptr_t)inj_f32 & 15) == 0) && (((uintptr_t)b.xn & 15) == 0)
                && DF->weight_i8_group_planes(key, &w8, &wsc, &wk, &wn) && wk == lowr && wn == hc_dim && w8 && wsc
                && q4_hc_up_mix_verify_launch(DQ(d), b.lo, w8, wsc, hc_dim, inj_f32, H.inject.K, H.inject.N, b.xn,
                                              b.inj, b.mixed, gate_dst, n_tok, n_embd, hc)) {
                hc_up_fused = true;
            }
        }
        if (!hc_up_fused && !is_cpu(d) && fuse_hcm && mode == 0 && n_tok == 1 && dense_dnnl_dec && !abl_nogemv && hcfuse
            && hc == 4 && lowr == 256 && (n_embd % 16) == 0 && H.up.K == lowr && H.up.N == hc_dim
            && H.inject.K == hc_dim && H.inject.N == hc
            && si::dev::wg_clamped_for_queue(DQ(d), 512) >= 512) {
            const bool inj_f32_type = H.inject.type != 8 && H.inject.type != 30 && H.inject.type != 7;
            static const bool inj_par = si::env::i32("PF_Q4_INJECT", 1) != 0;
            const bool inj_ok = H.inject.type == 8 || (inj_f32_type && inj_par && (n_embd % 256) == 0);
            dnnl_gemm * DF = dnnl_for(d);
            const void * key = dense_weight_key(d, H.up);
            const void * iw = wptr(d, H.inject.data);
            const int8_t * w8 = nullptr;
            const uint16_t * wsc = nullptr;
            int wk = 0, wn = 0;
            if (inj_ok && DF && key && iw
                && DF->weight_i8_group_planes(key, &w8, &wsc, &wk, &wn)
                && wk == lowr && wn == hc_dim && w8 && wsc && (((uintptr_t)w8 & 15) == 0)) {
                const float * inj_f32_use = (H.inject.type == 8 && inj_f32) ? inj_f32 : nullptr;
                // b.gate is dead after the mixer (only PF_Q4_DUMP reads it), so a
                // normal decode step skips the 8192-float scattered gate stores.
                float * gate_dst = q4dbg ? b.gate : nullptr;
                sycl::event e = q4_hc_up_mix_inject_launch(DQ(d), w8, wsc, b.lo, gate_dst, iw, H.inject.type, b.xn,
                                                           hc_dim, b.inj, hc, H.inject.K, H.inject.N, b.xn,
                                                           b.mixed, n_embd, hc, inj_f32_use);
                if (hctime) {
                    hc_evs.emplace_back(2, e);
                }
                hc_up_fused = true;
            }
        }
        if (!hc_up_fused) {
            if (!is_cpu(d) && hc_up_csr) {
                dnnl_gemm * DF = dnnl_for(d);
                const void * kf = DF ? dense_weight_key(d, H.up) : nullptr;
                if (!(DF && kf
                      && DF->gemm_i8_csr_nocorr(kf, b.hc_xq_up, b.hc_asa_up, n_tok, lowr, b.gate, hc_dim))) {
                    // Emergency fallback if the oneDNN store lookup declined:
                    // reproduce the unfused silu + gemv path (lo is untouched).
                    q4_silu_scale_launch(DQ(d), b.lo, n_tok * lowr, inv_hc);
                    gemv(d, H.up, b.lo, lowr, b.gate, hc_dim, tb, nblocks);
                }
            } else if (is_cpu(d)) {
                cpu_q4_up_gemv(H.up.data, H.up.type, b.lo, q4_hp(hp).hc_low_rank, b.gate, hc_dim, n_tok, q4_hp(hp).hc_low_rank, hc_dim);
            } else if (hc_up_in_store(d, H.up) &&
                       (q4_hp(hp).hc_low_rank % 256 == 0 ||
                        (prefill_k32_c && q4_hp(hp).hc_low_rank == 320))) {
                // The M>1 oneDNN int8 path (gemv) is only correct when the low-rank
                // K is a 256 multiple AND the weight is in the store.  K=320 (the
                // 104 GiB file) is not: gemv falls through to a raw per-segment
                // GEMV that corrupted the whole forward at M>1 (garbage, greedy and
                // sampled alike - verified against HEAD, which always ran
                // q4_up_gemv_launch).  K=256 (Qwen4-35B-A3B) is, and gemv takes the
                // oneDNN int8 GEMM there.  q4_up_gemv_launch is correct at every M.
                gemv(d, H.up, b.lo, q4_hp(hp).hc_low_rank, b.gate, hc_dim, tb, nblocks);
            } else {
                q4_up_gemv_launch(DQ(d), wptr(d, H.up.data), H.up.type, b.lo, q4_hp(hp).hc_low_rank, b.gate, hc_dim, n_tok,
                                  q4_hp(hp).hc_low_rank, hc_dim);
            }
            ph1(d, t0, ph.up, ph.rest);
            dbg_stats("hc_gate", d, b.gate, (size_t)n_tok * hc_dim, hc);
            t0 = ph0(d);
            if (is_cpu(d)) {
                cpu_gemv_seg s{};
                s.w = H.inject.data;
                s.type = H.inject.type;
                s.K = H.inject.K;
                s.n_rows = H.inject.N;
                s.x = b.xn;
                s.x_stride = hc_dim;
                s.out = b.inj;
                s.out_stride = hc;
                s.alpha = 1.0f;
                cpu_gemv_group(H.inject.type, &s, 1, H.inject.N, n_tok, 0, 0, 0);
                ph1(d, t0, ph.inj, ph.rest);
                dbg_stats("hc_inject", d, b.inj, (size_t)n_tok * hc, 0);
                t0 = ph0(d);
                cpu_q4_hc_mix(b.xn, b.gate, b.mixed, nullptr, n_tok, n_embd, hc);
                ph1(d, t0, ph.mix, ph.rest);
            } else if (hcfuse) {
                // Inject and mix read the same `xn` and neither consumes the other's
                // output, so one dispatch carries both (inject groups first).  The
                // inject's arithmetic is unchanged; see q4exp.cpp.  Attribute the
                // fused kernel's time to `mix` (the inject phase then reads 0 under
                // PF_Q4_PHASE; the sum is unaffected).
                const bool use_inj_f32 = inj_f32 && H.inject.type == 8 && H.inject.K == hc_dim
                                         && H.inject.N == hc;
                sycl::event e;
                const float * inj_part =
                        (hc_injcomb_c && inj_ready && b.hc_inj_part) ? b.hc_inj_part : nullptr;
                const int8_t * mix_xq = (hc_mixq_c && inj_part && b.hc_xq) ? b.hc_xq : nullptr;
                const uint16_t * mix_asa = (hc_mixq_c && inj_part && b.hc_asa) ? b.hc_asa : nullptr;
                if (nox && use_inj_f32
                    && q4_hc_inject_mix_nox_launch(DQ(d), inj_f32, b.res, b.hc_scale, wf32(d, H.norm), b.inj, hc,
                                                   H.inject.K, H.inject.N, b.gate, b.mixed, n_tok, n_embd, hc,
                                                   inj_part, mix_xq, mix_asa)) {
                    // xn was not written by combine; the kernel reconstructs it.
                } else {
                    if (nox) {
                        q4_hc_norm_launch(DQ(d), b.res, wf32(d, H.norm), b.xn, n_tok, n_embd, hc, hp.rms_eps);
                    }
                    e = q4_hc_inject_mix_launch(
                            DQ(d), use_inj_f32 ? (const void *)inj_f32 : wptr(d, H.inject.data),
                            use_inj_f32 ? 0u : H.inject.type, b.xn, hc_dim, b.inj, hc, H.inject.K, H.inject.N, b.xn,
                            b.gate, b.mixed, n_tok, n_embd, hc);
                }
                if (hctime) {
                    hc_evs.emplace_back(2, e);
                }
                ph1(d, t0, ph.mix, ph.rest);
                dbg_stats("hc_inject", d, b.inj, (size_t)n_tok * hc, 0);
            } else {
                q4_inject_launch(DQ(d), wptr(d, H.inject.data), H.inject.type, b.xn, hc_dim, b.inj, hc, n_tok,
                                 H.inject.K, H.inject.N);
                ph1(d, t0, ph.inj, ph.rest);
                dbg_stats("hc_inject", d, b.inj, (size_t)n_tok * hc, 0);
                t0 = ph0(d);
                sycl::event e = q4_hc_mix_launch(DQ(d), b.xn, b.gate, b.mixed, n_tok, n_embd, hc);
                if (hctime) {
                    hc_evs.emplace_back(2, e);
                }
                ph1(d, t0, ph.mix, ph.rest);
            }
        } else {
            // The fused launch also wrote gate/inject and mixed; attribute its
            // whole time to `up` (inj/mix stay 0 under PF_Q4_PHASE).
            ph1(d, t0, ph.up, ph.rest);
            dbg_stats("hc_gate", d, b.gate, (size_t)n_tok * hc_dim, hc);
            dbg_stats("hc_inject", d, b.inj, (size_t)n_tok * hc, 0);
        }
        inject = b.inj;
    };
    auto hc_combine = [&](int d, const float * inject, hc_ph & ph, const float * next_norm_w = nullptr,
                          bool * xn_ready = nullptr, const wt * next_down = nullptr, bool * nox_ready = nullptr,
                          bool allow_nox = false, const float * next_inject = nullptr,
                          bool * next_inj_ready = nullptr) {
        qwen4exp_state::q4_bufs & b = buf(d);
        const double t0 = ph0(d);
        if (nox_ready) {
            *nox_ready = false;
        }
        if (next_inj_ready) {
            *next_inj_ready = false;
        }
        if (!is_cpu(d) && d >= 0 && d < (int)q4x_.q4_hc_coop_comb_on_.size()
            && q4x_.q4_hc_coop_comb_on_[(size_t)d] != 0 && fuse_hcn && fuse_silu && fuse_hcm && hcfuse
            && !fuse_hcd_c && next_norm_w && xn_ready && mode == 0 && n_tok == 1 && dense_dnnl_dec && !abl_nogemv && hc == 4
            && q4_hp(hp).hc_low_rank == 256 && n_embd == 2048 && (hc_dim % 32) == 0 && !hc_cpend.pending) {
            // Defer the combine+norm+quant to the following hc_mix, where its
            // cooperative kernel folds it with down+silu and up+mix+inject.
            // If the next sublayer cannot use the cooperative kernel (store
            // miss, geometry, flags), hc_mix flushes the identical separate
            // combine launcher before proceeding.
            hc_cpend.pending = true;
            hc_cpend.dev = d;
            hc_cpend.block = b.block;
            hc_cpend.inject = inject;
            hc_cpend.norm = wf32(d, next_norm_w);
            hc_cpend.down = next_down;
            if (hc_q_ready.size() > (size_t)d) {
                hc_q_ready[(size_t)d] = 0;
            }
            *xn_ready = true;
            ph1(d, t0, ph.comb, ph.rest);
            return;
        }
        if (!is_cpu(d) && fuse_hcd_c && fuse_hcn && fuse_silu && next_norm_w && xn_ready && !cap && mode == 0
            && n_tok == 1 && dense_dnnl_dec && !abl_nogemv && hc == 4 && q4_hp(hp).hc_low_rank == 256
            && n_embd == 2048 && (hc_dim % 32) == 0
            && si::dev::wg_clamped_for_queue(DQ(d), 512) >= 512) {
            // Defer the combine+norm to the next hc_mix so its down GEMV can
            // run the fused launch (same device and norm; the next hc_mix
            // falls back to q4_hc_combine_norm_launch if the down store cannot
            // fuse).  b.res is updated out of place there, hence no swap here.
            hc_pend.pending = true;
            hc_pend.dev = d;
            hc_pend.block = b.block;
            hc_pend.inject = inject;
            hc_pend.norm = wf32(d, next_norm_w);
            *xn_ready = true;
            ph1(d, t0, ph.comb, ph.rest);
            return;
        }
        if (is_cpu(d)) {
            cpu_q4_hc_combine(b.res, b.block, inject, nullptr, n_tok, n_embd, hc);
        } else if (fuse_hcn && next_norm_w && xn_ready) {
            bool hcq_done = false;
            // Prefill: combine+norm+quant in one pass, so the next sublayer's
            // oneDNN HC down binds the prequantized xq/asa directly instead of
            // running a separate activation quantizer over xn.
            if (hc_pf_geom(d) && hc_pf_q_c && next_down && next_down->type == 8 && b.hc_xq && b.hc_asa
                && d >= 0 && d < (int)hc_q_ready.size()) {
                dnnl_gemm * DF = dnnl_for(d);
                const void * kf = DF ? dense_weight_key(d, *next_down) : nullptr;
                if (DF && kf && DF->has_weight(kf)) {
                    sycl::event e;
                    if (allow_nox && b.hc_scale) {
                        const bool do_inj = hc_injcomb_c && next_inject && b.hc_inj_part && next_inj_ready
                                            && q4_hc_combine_norm_quant_nox_inj_ok(DQ(d));
                        e = q4_hc_combine_norm_quant_nox_launch(
                                DQ(d), b.res, b.block, inject, wf32(d, next_norm_w), b.hc_xq, b.hc_asa,
                                b.hc_scale, n_tok, n_embd, hc, hp.rms_eps,
                                do_inj ? next_inject : nullptr, do_inj ? b.hc_inj_part : nullptr);
                        if (nox_ready) {
                            *nox_ready = true;
                        }
                        if (next_inj_ready) {
                            *next_inj_ready = do_inj;
                        }
                    } else {
                        e = q4_hc_combine_norm_quant_launch(
                                DQ(d), b.res, b.block, inject, wf32(d, next_norm_w), b.xn, b.hc_xq, b.hc_asa, n_tok,
                                n_embd, hc, hp.rms_eps);
                    }
                    if (hctime) {
                        hc_evs.emplace_back(3, e);
                    }
                    hc_q_ready[(size_t)d] = 1;
                    hcq_done = true;
                }
            }
            // MTP verify: produce both the normalized xn and its per-32 group
            // quantization in one launch for the M-row HC down that follows
            // (same output as the later D->quantize of b.xn, one launch less).
            if (!is_cpu(d) && q4x_.q4_verify_on_ && mode != 0 && n_tok >= 2 && n_tok <= 9 && hc == 4 && n_embd == 2048
                && (hc_dim % 32) == 0 && b.hc_xq && b.hc_asa && d >= 0 && d < (int)q4x_.q4_vfy_hc_up_.size()
                && q4x_.q4_vfy_hc_up_[(size_t)d] != 0) {
                sycl::event e = q4_hc_combine_norm_quant_launch(DQ(d), b.res, b.block, inject, wf32(d, next_norm_w),
                                                                b.xn, b.hc_xq, b.hc_asa, n_tok, n_embd, hc,
                                                                hp.rms_eps);
                if (hctime) {
                    hc_evs.emplace_back(3, e);
                }
                if (hc_q_ready.size() > (size_t)d) {
                    hc_q_ready[(size_t)d] = 1;
                }
                hcq_done = true;
            }
            if (q4_hcq_on.size() > (size_t)d && q4_hcq_on[(size_t)d] && next_down && mode == 0 && n_tok == 1
                && dense_dnnl_dec && !abl_nogemv && hc == 4 && n_embd == 2048 && (hc_dim % 32) == 0 && b.hc_xq
                && b.hc_asa) {
                dnnl_gemm * DF = dnnl_for(d);
                const void * kf = dense_weight_key(d, *next_down);
                const int8_t * w8 = nullptr;
                const uint16_t * wsc = nullptr;
                int wk = 0, wn = 0;
                if (DF && kf && DF->weight_i8_group_planes(kf, &w8, &wsc, &wk, &wn) && wk == hc_dim
                    && wn == q4_hp(hp).hc_low_rank && w8 && wsc) {
                    sycl::event e = q4_hc_combine_norm_quant_launch(DQ(d), b.res, b.block, inject,
                                                                    wf32(d, next_norm_w), b.xn, b.hc_xq, b.hc_asa,
                                                                    n_tok, n_embd, hc, hp.rms_eps);
                    if (hctime) {
                        hc_evs.emplace_back(3, e);
                    }
                    hc_q_ready[(size_t)d] = 1;
                    hcq_done = true;
                }
            }
            if (!hcq_done) {
                sycl::event e = q4_hc_combine_norm_launch(DQ(d), b.res, b.block, inject, wf32(d, next_norm_w), b.xn,
                                                          n_tok, n_embd, hc, hp.rms_eps);
                if (hctime) {
                    hc_evs.emplace_back(3, e);
                }
                if (hc_q_ready.size() > (size_t)d) {
                    hc_q_ready[(size_t)d] = 0;
                }
            }
            *xn_ready = true;
        } else {
            sycl::event e = q4_hc_combine_launch(DQ(d), b.res, b.block, inject, n_tok, n_embd, hc);
            if (hctime) {
                hc_evs.emplace_back(3, e);
            }
        }
        ph1(d, t0, ph.comb, ph.rest);
    };
    // ---- embedding + hc copies on device 0 --------------------------------
    const int d0 = 0;
    if (cap_embed) {
        qwen4exp_state::q4_bufs & b = buf(d0);
        const double t0 = ph0(d0);
        BE(d0).embed(wptr(d0, m.tok_embd.data), m.tok_embd.type, ginf(d0), b.mixed, n_embd, m.tok_embd_row_bytes,
                     n_tok);
        if (is_cpu(d0)) {
            for (int i = 0; i < n_tok; i++) {
                for (int s = 0; s < hc; s++) {
                    std::memcpy(b.res + ((size_t)i * hc + s) * n_embd, b.mixed + (size_t)i * n_embd,
                                (size_t)n_embd * sizeof(float));
                }
            }
        } else {
            q4_repeat_launch(DQ(d0), b.mixed, b.res, n_tok, n_embd, hc);
        }
        ph1(d0, t0, t_emb, true);
        dbg_stats("embed", d0, b.mixed, (size_t)n_tok * n_embd, 0);
    }

    const bool hist_on = si::env::flag("PF_Q4_HIST");
    // A short tail prefill (the scheduler's 12-token chat suffix) is not a
    // calibration sample: its routing is not representative and it would
    // overwrite the 512-token set.  Only real prefill chunks calibrate, and
    // only until the hot set is frozen (q4_prefill_text calls
    // q4_hot_calibrate at the end of the first prefill that produced one).
    const bool hot_cal = q4x_.q4_hot_ && !q4x_.q4_cal_done_ && mode != 0 && n_tok >= 64;
    auto cal_add = [&](int il) {
        if (!hot_cal) {
            return;
        }
        if (q4x_.q4_cal_.empty()) {
            q4x_.q4_cal_.assign((size_t)hp.n_layer * (size_t)hp.n_expert, 0);
        }
        for (int t = 0; t < n_tok; t++) {
            for (int j = 0; j < hp.n_expert_used; j++) {
                const int e = q4x_.q4_moe_ids_[t * hp.n_expert_used + j];
                q4x_.q4_cal_pairs_++;
                if (e >= 0 && e < hp.n_expert) {
                    q4x_.q4_cal_[(size_t)il * (size_t)hp.n_expert + (size_t)e]++;
                }
            }
        }
    };
    auto hist_add = [&](int il) {
        if (!hist_on) {
            return;
        }
        std::vector<uint64_t> & H = (mode == 0) ? q4x_.q4_hist_dec_ : q4x_.q4_hist_pre_;
        if (H.empty()) {
            H.assign((size_t)hp.n_layer * (size_t)hp.n_expert, 0);
        }
        size_t & pairs = (mode == 0) ? q4x_.q4_hist_dec_pairs_ : q4x_.q4_hist_pre_pairs_;
        for (int t = 0; t < n_tok; t++) {
            for (int j = 0; j < hp.n_expert_used; j++) {
                const int e = q4x_.q4_moe_ids_[t * hp.n_expert_used + j];
                pairs++;
                if (e >= 0 && e < hp.n_expert) {
                    H[(size_t)il * (size_t)hp.n_expert + e]++;
                }
            }
        }
    };

    // PF_Q4_SHTIME: the shared block's device time, split into its three (or
    // two fused) GEMVs and moe_gate_add.  Barrier pairs are the only
    // attribution that is not host-wait smeared (see the DFlash2 "A/B
    // subtraction is not attribution" note in AGENTS.md); the events are read
    // once after the final synchronise, so the probe never waits mid-forward.
    // Each entry is {device, kind, start barrier, end barrier}; kind 0 = the
    // shared GEMVs, 1 = moe_gate_add.
    struct sh_ev {
        int dev;
        int kind;
        sycl::event a;
        sycl::event b;
    };
    static const bool shtime_flag = si::env::flag("PF_Q4_SHTIME");
    const bool shtime = shtime_flag && mode == 0;
    std::vector<sh_ev> sh_evs;
    if (shtime) {
        sh_evs.reserve((size_t)hp.n_layer * 2);
    }
    // The shared expert's three linears (gate, up, down) on this device.
    // Fused path (PF_Q4_SHFUSE, default on), M == 1 only:
    // gemm_i8_quant_group quantizes the activation inside the launch and runs
    // the whole call's int8 segments in one kernel, so gate+up is one launch
    // and down is one instead of quantize + GEMV per segment.  The kernel
    // reproduces act_quant_grp_launch and i8_grp_gemv_impl's arithmetic
    // exactly, so the output is bit-identical; it is used only when every
    // weight is a plain grouped-int8 store and the ordinary GEMV path is
    // active, which is what the old code would have run.  PF_Q4_SHFUSE=0
    // restores quantize + one gemm per segment in the same binary.
    static const bool shfuse = si::env::i32("PF_Q4_SHFUSE", 1) != 0;
    // PF_Q4_SHROUTER: fold the shared expert's gate+up GEMV into the router's
    // decode softmax/top-k+CSR launch as extra work-groups, hiding it under
    // the single-work-group serial selection (bit-identical fast grouped-int8
    // math).  =0 restores the separate shared gate+up launch.
    static const bool shrou_c = si::env::i32("PF_Q4_SHROUTER", 1) != 0;
    // PF_Q4_FUSE_SHDN: fuse the shared expert's down projection into the FFN
    // tail kernel when PF_Q4_SHOVER deferred it (decode M=1).  Bit-identical;
    // default off until measured.
    static const bool fuse_shdn_c = si::env::i32("PF_Q4_FUSE_SHDN", 0) != 0;
    auto shared_gemms = [&](int d, const layer_t & L, int ntok, float * mixed, moe_act & A,
                            std::vector<sh_ev> * evs, bool allow_defer, bool * deferred,
                            bool gateup_done = false, bool down_done = false) -> bool {
        if (deferred) {
            *deferred = false;
        }
        if (down_done) {
            return true;
        }
        dnnl_gemm * D = dnnl_for(d);
        if (!D || !D->has_weight(L.ffn_gate.data) || !D->has_weight(L.ffn_up.data)
            || !D->has_weight(L.ffn_down.data)) {
            return false;
        }
        sycl::event ev_a;
        if (evs) {
            ev_a = DQ(d).ext_oneapi_submit_barrier();
        }
        bool ok = false;
        // PF_Q4_SHFUSE_FAST: route the shared expert's gate+up and down through
        // the bit-identical fast grouped-int8 launch (signed dp4a, direct scale
        // reads, RB=32 on 1024-thread cards: 35B A770 probe gate+up 14.2 -> 12.5
        // us, down 9.3 -> 9.0 us, pair 23.2 -> 21.2 us/layer, outputs bit-identical).
        // Default from decode.i8q_fast; =0 restores the W2/DN16 launch forms.
        const bool shfast = d >= 0 && d < (int)q4x_.q4_shfast_.size() && q4x_.q4_shfast_[(size_t)d] != 0;
        const bool plain = !D->has_weight_w4(L.ffn_gate.data) && !D->has_weight_k5(L.ffn_gate.data)
                           && !D->has_weight_cb4(L.ffn_gate.data) && !D->has_weight_w4(L.ffn_up.data)
                           && !D->has_weight_k5(L.ffn_up.data) && !D->has_weight_cb4(L.ffn_up.data)
                           && !D->has_weight_w4(L.ffn_down.data) && !D->has_weight_k5(L.ffn_down.data)
                           && !D->has_weight_cb4(L.ffn_down.data);
        // MTP verify (M = 2..9 rows): the M-row fused shared kernels quantize
        // the activation once, run gate+up (silu*up -> compact h) and down in
        // two launches instead of 3 nat GEMMs + 2 quantizers.  Disabled per
        // card by shape.vfy_shared_gu_nc/dn_nc (0) or PF_Q4_VFY_SHARED_*_NC=0.
        if (!ok && !gateup_done && q4x_.q4_verify_on_ && ntok >= 2 && ntok <= 9 && plain && !i8_nogemv_c && d >= 0
            && d < (int)q4x_.q4_vfy_shared_gu_nc_.size() && q4x_.q4_vfy_shared_gu_nc_[(size_t)d] > 0
            && q4x_.q4_vfy_shared_dn_nc_[(size_t)d] > 0 && hp.n_embd == 2048 && hp.n_ff == 512) {
            const int8_t * gw8 = nullptr;
            const uint16_t * gwsc = nullptr;
            const int8_t * uw8 = nullptr;
            const uint16_t * uwsc = nullptr;
            const int8_t * dw8 = nullptr;
            const uint16_t * dwsc = nullptr;
            int gK = 0, gN = 0, uK = 0, uN = 0, dK = 0, dN = 0;
            if (D->weight_i8_group_planes(L.ffn_gate.data, &gw8, &gwsc, &gK, &gN)
                && D->weight_i8_group_planes(L.ffn_up.data, &uw8, &uwsc, &uK, &uN)
                && D->weight_i8_group_planes(L.ffn_down.data, &dw8, &dwsc, &dK, &dN) && gw8 && gwsc && uw8
                && uwsc && dw8 && dwsc && gK == 2048 && uK == 2048 && dK == 512 && gN == 512 && uN == 512
                && dN == 2048
                && q4_shared_gateup_verify_launch(DQ(d), mixed, gw8, gwsc, uw8, uwsc, A.sh, ntok,
                                                  q4x_.q4_vfy_shared_gu_nc_[(size_t)d], hp.n_embd, hp.n_ff)) {
                ok = q4_shared_down_verify_launch(DQ(d), A.sh, dw8, dwsc, A.shout, ntok,
                                                  q4x_.q4_vfy_shared_dn_nc_[(size_t)d], hp.n_ff, hp.n_embd);
            }
        }
        if (shfuse && ntok == 1 && plain && !i8_nogemv_c) {            bool gu_ok = gateup_done;
            if (!gu_ok) {
                const void * k2[2] = {L.ffn_gate.data, L.ffn_up.data};
                const int n2[2] = {hp.n_ff, hp.n_ff};
                const float * o2[2] = {A.sh, A.sh + hp.n_ff};
                const float * r2[2] = {nullptr, nullptr};
                const float a2[2] = {1.0f, 1.0f};
                if (shfast) {
                    gu_ok = D->gemm_i8_quant_group_fast(mixed, nullptr, k2, n2, o2, r2, a2, 2, n_embd);
                }
                if (!gu_ok) {
                    gu_ok = D->gemm_i8_quant_group(mixed, nullptr, k2, n2, o2, r2, a2, 2, n_embd);
                }
            }
            if (gu_ok) {
                const int8_t * dw8 = nullptr;
                const uint16_t * dwsc = nullptr;
                int dK = 0, dN = 0;
                const bool can_defer = allow_defer && deferred && fuse_shdn_c
                                       && D->weight_i8_group_planes(L.ffn_down.data, &dw8, &dwsc, &dK, &dN)
                                       && dK == hp.n_ff && dN == n_embd && dw8 && dwsc;
                if (can_defer) {
                    *deferred = true;
                    ok = true;
                } else {
                    const void * k1[1] = {L.ffn_down.data};
                    const int n1[1] = {n_embd};
                    const float * o1[1] = {A.shout};
                    const float * r1[1] = {nullptr};
                    const float a1[1] = {1.0f};
                    bool dn_ok = false;
                    if (shfast) {
                        dn_ok = D->gemm_i8_quant_group_fast(A.sh, A.sh + hp.n_ff, k1, n1, o1, r1, a1, 1, hp.n_ff);
                    }
                    if (!dn_ok) {
                        dn_ok = D->gemm_i8_quant_group(A.sh, A.sh + hp.n_ff, k1, n1, o1, r1, a1, 1, hp.n_ff);
                    }
                    ok = dn_ok;
                }
            }
            // A failed fused call may have written A.sh; the unfused path
            // below rewrites it from scratch, so falling through is safe.
        }
        if (!ok) {
            // Multi-row decode: same grouped activation form as verify so the
            // batched shared gate/up/down take nat_gemm instead of oneDNN.
            const bool vsplit = q4x_.q4_verify_on_ || ntok == 1 || (mode == 0 && ntok > 1);
            const bool i8_dense = D->has_weight(L.ffn_gate.data) && D->has_weight(L.ffn_up.data)
                                  && D->has_weight(L.ffn_down.data);
            // M==1 (a one-token prefill tail) takes gemm's grouped GEMV, which
            // reads the activation group sums; M>1 prefill does not need them.
            const bool nsums = !i8_dense || vsplit || ntok == 1;
            static const bool sh_concat = si::env::i32("PF_Q4_SH_CONCAT", 1) != 0;
            const void * ckey = nullptr;
            if (sh_concat && ntok >= 16 && i8_dense && !pp && !cap) {
                ckey = D->weight_concat_token(L.ffn_gate.data, L.ffn_up.data, n_embd, hp.n_ff, hp.n_ff);
            }
            const int m_pad = vsplit && ntok > 1 ? q4_nat_m_pad(ntok) : ntok;
            act_view v = D->quantize(mixed, nullptr, n_embd, 0, m_pad, n_embd, vsplit, nsums);
            if (ckey) {
                ok = v.valid() && D->gemm(v, ckey, nullptr, 1.0f, m_pad, n_embd, A.sh, 2 * hp.n_ff);
            } else {
                ok = v.valid() && D->gemm(v, L.ffn_gate.data, nullptr, 1.0f, m_pad, n_embd, A.sh, 2 * hp.n_ff)
                     && D->gemm(v, L.ffn_up.data, nullptr, 1.0f, m_pad, n_embd, A.sh + hp.n_ff, 2 * hp.n_ff);
            }
            if (ok) {
                act_view vd =
                    D->quantize(A.sh, A.sh + hp.n_ff, 2 * hp.n_ff, 2 * hp.n_ff, m_pad, hp.n_ff, vsplit, nsums);
                ok = vd.valid()
                     && D->gemm(vd, L.ffn_down.data, nullptr, 1.0f, m_pad, hp.n_ff, A.shout, n_embd);
            }
        }
        if (evs) {
            evs->push_back({d, 0, ev_a, DQ(d).ext_oneapi_submit_barrier()});
        }
        return ok;
    };

    // Prefill shared expert, reusing the routed path's activation tile.
    // `moe_actq_launch` produces A.xq/A.asa from b.mixed with the same
    // arithmetic as D->quantize(mixed), so gate/up bind that tile directly in
    // oneDNN instead of quantizing b.mixed twice.  Gate/up runs after the
    // routed gate/up (which consumes A.xq while hot) and before quant_h
    // overwrites A.xq; down stays after the routed chain so A.shout is still
    // hot for the fused reduce+gate-add.  Fallback is shared_gemms() when the
    // shape/weights or PF_Q4_SH_REUSE=0 do not take this path.
    auto shared_prefill_gu = [&](int d, const layer_t & L, int ntok, const float * mixed, moe_act & A,
                                 const int8_t * xq, const uint16_t * asa, const float * xs) -> bool {
        dnnl_gemm * D = dnnl_for(d);
        if (!D || !xq || !asa || !xs || (hp.n_embd % 256) != 0 || !D->has_weight(L.ffn_gate.data)
            || !D->has_weight(L.ffn_up.data) || !D->has_weight(L.ffn_down.data)) {
            return false;
        }
        static const bool sh_concat = si::env::i32("PF_Q4_SH_CONCAT", 1) != 0;
        // Grouped-int8/Q8 native stores can bind the routed activation tile
        // directly through gemm_i8_csr.  A non-Q8 native store (Q5_K/BF16/...)
        // is not in that map, so quantize into the per-device dnnl instance
        // scratch and run the native gemm path; this keeps PP stages isolated
        // on their own dnnl_gemm (no engine-global host or device scratch).
        const void * kg = dense_weight_key(d, L.ffn_gate);
        const void * ku = dense_weight_key(d, L.ffn_up);
        if (!kg || !ku) {
            return false;
        }
        const void * ckey = nullptr;
        if (sh_concat && ntok >= 16 && !pp && !cap) {
            ckey = D->weight_concat_token(L.ffn_gate.data, L.ffn_up.data, hp.n_embd, hp.n_ff, hp.n_ff);
        }
        if (ckey && D->gemm_i8_csr(ckey, xq, asa, xs, nullptr, ntok, hp.n_embd, A.sh, 2 * hp.n_ff)) {
            return true;
        }
        if (D->gemm_i8_csr(kg, xq, asa, xs, nullptr, ntok, hp.n_embd, A.sh, 2 * hp.n_ff)
            && D->gemm_i8_csr(ku, xq, asa, xs, nullptr, ntok, hp.n_embd, A.sh + hp.n_ff, 2 * hp.n_ff)) {
            return true;
        }
        if (!mixed) {
            return false;
        }
        const bool vsplit = q4x_.q4_verify_on_ || ntok == 1;
        const bool nsums = vsplit || ntok == 1;
        act_view v = D->quantize(mixed, nullptr, hp.n_embd, 0, ntok, hp.n_embd, vsplit, nsums);
        return v.valid()
               && D->gemm(v, kg, nullptr, 1.0f, ntok, hp.n_embd, A.sh, 2 * hp.n_ff)
               && D->gemm(v, ku, nullptr, 1.0f, ntok, hp.n_embd, A.sh + hp.n_ff, 2 * hp.n_ff);
    };
    auto shared_prefill_down = [&](int d, const layer_t & L, int ntok, moe_act & A) -> bool {
        dnnl_gemm * D = dnnl_for(d);
        if (!D || !D->has_weight(L.ffn_gate.data) || !D->has_weight(L.ffn_up.data)
            || !D->has_weight(L.ffn_down.data)) {
            return false;
        }
        const void * kd = dense_weight_key(d, L.ffn_down);
        if (!kd) {
            return false;
        }
        const bool vsplit = q4x_.q4_verify_on_ || ntok == 1;
        const bool nsums = vsplit || ntok == 1;
        act_view vd =
            D->quantize(A.sh, A.sh + hp.n_ff, 2 * hp.n_ff, 2 * hp.n_ff, ntok, hp.n_ff, vsplit, nsums);
        return vd.valid()
               && D->gemm(vd, kd, nullptr, 1.0f, ntok, hp.n_ff, A.shout, hp.n_embd);
    };

    // In a recorded phase the layer loop is one contiguous device run, so
    // start `cur_dev` at that run's device and the in-loop handoff never fires
    // (the replay path performs it between graphs).
    int cur_dev = ((cap || pp || sup) && il_begin < hp.n_layer) ? (multi ? layer_dev_[(size_t)il_begin] : 0)
                                                                    : d0;
    // Global attention-layer index of the first layer this call walks.  A
    // recorded phase or a pipeline stage that starts mid-stack must address
    // its own KV slices and QSA cache entries: leaving it at 0 sent dev1's
    // attention layers to dev0's KV pointers (wrong output, slow read).
    int attn_idx = 0;
    if (cap || pp || sup) {
        for (int il = 0; il < il_begin; il++) {
            attn_idx += hp.is_recr(il) ? 0 : 1;
        }
    }
    const int attn_lo = attn_idx;
    int attn_hi = attn_lo;
    if (cap || pp || sup) {
        for (int il = il_begin; il < il_end; il++) {
            attn_hi += hp.is_recr(il) ? 0 : 1;
        }
    }
    bool carry_xn = false;
    bool carry_nox = false;
    bool carry_inj = false;
    static bool warned_qsa = false;
    static const int gdn_conv_fast_env = si::env::i32("PF_GDN_CONV_FAST", 1);
    // PF_Q4_GDN_MEGA_MODE: 1 = full three-stage GDN mega-kernel (default),
    // 2 = recurrence + gated_norm/ssm_out only (stage A stays its own launch),
    // 0 = disabled.  The per-card on/off and grid default live in the device
    // profile (decode.gdn_mega / decode.gdn_mega_wgs) and PF_Q4_GDN_MEGA.
    static const int gdn_mega_mode = si::env::i32("PF_Q4_GDN_MEGA_MODE", 1);
    // MTP verify fused kernels (q4_verify.cpp): M-row grouped-int8 GEMVs,
    // fused GDN pre/conv/coeffs, verify recurrence and gated_norm+ssm_out.
    // 0 restores the round-13 gemv_many/nat_gemm + generic GDN/attention path.
    static const bool vfy_fuse_on = si::env::i32("PF_Q4_VERIFY_FUSE", 1) != 0;
    static const bool nople_flag = si::env::flag("PF_Q4_NOPLE");
    static const bool no_shgpu_flag = si::env::flag("PF_Q4_NO_SHGPU");
    static const bool host_router_flag = si::env::flag("PF_Q4_HOSTROUTER");
    static const bool shover_flag = si::env::i32("PF_Q4_SHOVER", 1) != 0;
    static const bool down_native_flag = si::env::flag("PF_Q4_DOWN_NATIVE");
    static const bool htt_flag = si::env::flag("PF_Q4_HOT_TIME");
    const char * const ffcmp_env = si::env::str("PF_Q4_FFCMP");
    const bool ffcmp_on = ffcmp_env != nullptr;
    const int ffcmp_layer = ffcmp_env ? std::atoi(ffcmp_env) : -1;
    const char * const qsa_attn_dump = si::env::str("PF_QSA_ATTN_DUMP");
    for (int il = il_begin; il < il_end; il++) {
        q4_il = il;
        const layer_t & L = m.layers[(size_t)il];
        const int dev = multi ? layer_dev_[(size_t)il] : 0;
        if (dev != cur_dev) {
            const double tx0 = ph0(dev);
            handoff_res(cur_dev, dev, buf(dev).res, buf(cur_dev).res, (size_t)n_tok * hc_dim * sizeof(float));
            cur_dev = dev;
            ph1(dev, tx0, t_xc, true);
        }
        qwen4exp_state::q4_bufs & b = buf(dev);
        if (sup_post) {
            // PF_Q4_PF_SUPER post-FFN phase: b.res/b.mixed/b.inj/b.block were
            // loaded by the driver.  b.block already holds the routed-expert
            // sum accumulated across the layer's expert-major batches; run the
            // shared expert the same way the two-pass path does, then the FFN
            // HC combine.  The next layer's norm is recomputed at its hc_mix.
            moe_act & A = moe_as_[(size_t)dev];
            sycl::queue & qd = DQ(dev);
            auto & sd = q4x_.q4_super_[(size_t)dev];
            const int sub = q4x_.q4_super_sub_;
            const int soff = q4x_.q4_super_off_[(size_t)sub];
            const int k = hp.n_expert_used;
            const bool use_sacc =
                    si::env::i32("PF_Q4_PF_SUPER_SACC", 1) != 0 && sd.sacc != nullptr;
            const bool sgate_fused = n_tok >= 16; // mirrors pf_tail_ok's n_tok >= 16 gate
            const float * sacc_ptr =
                    use_sacc ? sd.sacc + (size_t)soff * (size_t)k * (size_t)n_embd : nullptr;
            const float * wts_ptr = sd.wts + (size_t)soff * (size_t)k;
            bool routed_done = !use_sacc; // non-sacc path loaded routed b.block in the driver
            bool sh_gpu = false;
            if (use_sacc && !sgate_fused) {
                moe_reduce_launch(qd, sacc_ptr, wts_ptr, k, n_tok, n_embd, n_embd, b.block, n_embd);
                routed_done = true;
            }
            // Mirror the chunked forward's shared-expert choice: sub-batches
            // whose own active-expert count fits the bank are single-pass
            // (shared_prefill_gu/down reusing the cached token activation);
            // larger sub-batches are two-pass (shared_gemms).
            bool single_pass_sub = false;
            if (use_sacc && sgate_fused && n_tok >= 16 && si::env::i32("PF_Q4_SH_REUSE", 1) != 0
                && !no_shgpu_flag && !abl_nosh && !is_cpu(dev) && !q4x_.q4_verify_on_) {
                const int E = hp.n_expert;
                const int Rlay = (size_t)il < q4x_.q4_bank_layer_.size()
                                         ? q4x_.q4_bank_layer_[(size_t)il].r
                                         : 0;
                std::vector<char> seen((size_t)E, 0);
                const int32_t * idsh = q4x_.q4_super_ids_ + (size_t)soff * (size_t)k;
                int act_sub = 0;
                for (int p = 0; p < n_tok * k; p++) {
                    const int e = idsh[p];
                    if (e >= 0 && e < E && !seen[(size_t)e]) {
                        seen[(size_t)e] = 1;
                        act_sub++;
                    }
                }
                single_pass_sub = act_sub <= Rlay;
            }
            static const bool fused_sacc_env = si::env::i32("PF_Q4_PF_SACC_FUSED", 1) != 0;
            const bool fused_sacc = use_sacc && sgate_fused && fused_sacc_env;
            if (use_sacc && !fused_sacc && !routed_done) {
                qd.memset(b.block, 0, (size_t)n_tok * (size_t)n_embd * sizeof(float));
                moe_reduce_launch(qd, sacc_ptr, wts_ptr, k, n_tok, n_embd, n_embd, b.block, n_embd);
                routed_done = true;
            }
            bool sh_ok = false;
            if (single_pass_sub) {
                const int ne32 = n_embd / 32;
                int8_t * tq = sd.sub_tok_xq + (size_t)soff * (size_t)n_embd;
                uint16_t * ta = sd.sub_tok_asa + (size_t)soff * (size_t)ne32;
                float * tx = sd.sub_tok_xs + (size_t)soff * (size_t)ne32;
                if (shared_prefill_gu(dev, L, n_tok, b.mixed, A, tq, ta, tx)) {
                    sh_ok = shared_prefill_down(dev, L, n_tok, A);
                }
            }
            if (!sh_ok && !no_shgpu_flag) {
                sh_ok = shared_gemms(dev, L, n_tok, b.mixed, A, nullptr, false, nullptr);
            }
            if (sh_ok) {
                if (fused_sacc) {
                    moe_reduce_launch(qd, sacc_ptr, wts_ptr, k, n_tok, n_embd, n_embd, b.block, n_embd,
                                      sd.routed + soff, A.shout, n_embd);
                    routed_done = true;
                } else {
                    moe_gate_add_launch(qd, wptr(dev, L.moe.gate_inp_shexp), L.moe.gate_inp_shexp_type, b.mixed,
                                        n_embd, n_tok, n_embd, A.shout, n_embd, b.block, n_embd);
                }
                sh_gpu = true;
            }
            if (!sh_gpu) {
                if (!routed_done) {
                    qd.memset(b.block, 0, (size_t)n_tok * (size_t)n_embd * sizeof(float));
                    moe_reduce_launch(qd, sacc_ptr, wts_ptr, k, n_tok, n_embd, n_embd, b.block, n_embd);
                }
                to_host(dev, q4x_.q4_host_mix_, b.mixed, (size_t)n_tok * n_embd * sizeof(float));
                to_host(dev, q4x_.q4_host_out_, b.block, (size_t)n_tok * n_embd * sizeof(float));
                hgate_up(L.ffn_gate, L.ffn_up, q4x_.q4_host_mix_, n_embd, q4x_.q4_moe_sh_, 2 * hp.n_ff);
                hdown(L.ffn_down, q4x_.q4_moe_sh_, 2 * hp.n_ff, q4x_.q4_moe_shout_, n_embd, true);
                cpu_moe_epilogue(q4x_.q4_host_mix_, n_embd, L.moe.gate_inp_shexp, L.moe.gate_inp_shexp_type, n_tok,
                                 n_embd, q4x_.q4_moe_shout_, n_embd, q4x_.q4_host_out_, n_embd);
                from_host(dev, b.block, q4x_.q4_host_out_, (size_t)n_tok * n_embd * sizeof(float));
            }
            dbg_stats("ffn_out", dev, b.block, (size_t)n_tok * n_embd, 0);
            sdbg1("precomb", dev, b.block, (size_t)n_tok * (size_t)n_embd);
            sdbg1("precomb_m", dev, b.mixed, (size_t)n_tok * (size_t)n_embd);
            sdbg1("prein", dev, b.inj, (size_t)n_tok * (size_t)hc);
            sdbg1("preres", dev, b.res, (size_t)n_tok * (size_t)hc_dim);
            hc_combine(dev, b.inj, ph_hf, nullptr, nullptr);
            dbg_stats("l_last", dev, b.res, (size_t)n_tok * hc_dim, hc);
            sdbg1("postres", dev, b.res, (size_t)n_tok * (size_t)hc_dim);
            continue;
        }
        const float * hc_inj_f32_a =
                b.hc_inject_f32.size() > (size_t)il * 2 ? b.hc_inject_f32[(size_t)il * 2] : nullptr;
        const float * hc_inj_f32_f =
                b.hc_inject_f32.size() > (size_t)il * 2 + 1 ? b.hc_inject_f32[(size_t)il * 2 + 1] : nullptr;
        const float * hc_inj_f32_t_f =
                b.hc_inject_f32_t.size() > (size_t)il * 2 + 1 ? b.hc_inject_f32_t[(size_t)il * 2 + 1] : nullptr;
        seg_mark(0, dev); // handoff/embedding since the previous layer's end

        // ---- PLE: host gather + projections + gate + conv -----------------
        if (il == q4_hp(hp).ple_layer && q4_layer(L).ple.ok() && !nople_flag) {
            const double tp0 = ph0(dev);
            // PF_Q4_PLEFAULT: page-fault cost of the 16-row gather, split out of
            // the host PLE time.  A major fault here means the 26.8 GiB table is
            // not in page cache (it is NOT part of q4_prefault's ranges).
            static const bool plef = si::env::flag("PF_Q4_PLEFAULT");
            const double pl_wall0 = plef ? now_ms() : 0.0;
            struct rusage ple_ru0, ple_ru1;
            const size_t ple_h0 = q4x_.engram_cache_.hits(), ple_m0 = q4x_.engram_cache_.misses();
            if (plef) {
                getrusage(RUSAGE_SELF, &ple_ru0);
            }
            double pl_g0 = 0.0;
            // The 16-gram gather is host work; a recorded phase skips it and
            // the per-step prologue fills q4_ple_emb_ before the replay.
            if (!cap) {
                q4_ple_gather(dev, n_tok, mode, inf);
                pl_g0 = plef ? now_ms() : 0.0;
            }
            dbg_stats("ple_emb", dev, q4x_.q4_ple_emb_, (size_t)n_tok * n_embd, 0);
            const double pl_g1 = plef ? now_ms() : 0.0;
            const double pl_k1 = plef ? now_ms() : 0.0;
            // PF_Q4_PLEGPU: run the PLE's two projections (ple_key 10240x2560
            // Q8_0 + ple_value 2560x2560 Q8_0, 34.8 MB) on the layer's device
            // instead of on the host.  Decode only: the gather produces ONE
            // 2560-float row per token (M=1), which is the shape the device
            // decode GEMV already owns, while the prefill's n_tok*n_embd row
            // batch keeps the host path.  The weights are already in that
            // device's VRAM (upload_device_weights covers q4_layer(L).ple.key/value for
            // every qwen4exp partition), so this costs no extra device memory.
            // The outputs stay in the host USM the existing gate/apply already
            // reads - the GPU writes them directly and the `to_host` below is
            // the (already required) wait, so there is no extra D2H copy.
            // Measured: proj 1.611 -> 0.052 ms of host time, the GEMVs 0.190 ms
            // of device time for 34.81 MB = 183 GB/s (host was 21 GB/s),
            // -1.60 ms/token.  Not byte-identical: the device GEMV reassociates
            // the dot, and the stream diverges at token 38 on a genuine near-tie
            // (the top two logits are 0.031 apart in both configs).
            // PF_Q4_PLEGPU: opt-in for decode (M=1 was not byte-identical - the
            // device GEMV reassociates the dot and diverges at a genuine near
            // tie), DEFAULT ON for prefill.  At prefill the host hgemv2 is the
            // single largest non-expert phase (298 ms of a 1.30 s, 512-token
            // prefill at ~21 GB/s); the PLE key/value are Q8_0 with K=2560 (a 256
            // multiple), so gemv() takes the batched oneDNN int8 GEMM at M>1
            // (~183 GB/s) instead of the raw per-segment GEMV that corrupts
            // K=320.  Measured prefill 371 -> 535 tok/s; test_forward's argmax
            // and test_decode_vs_prefill are unchanged with it on.  PF_Q4_PLEGPU=0
            // (decode) and PF_Q4_PLEGPU_PF=0 (prefill) restore the host path.
            static const bool plegpu = si::env::i32("PF_Q4_PLEGPU", 0) != 0;
            static const bool plegpu_pf = si::env::i32("PF_Q4_PLEGPU_PF", 1) != 0;
            static const bool plegpu_t = si::env::flag("PF_Q4_PLEGPU_TIME");
            // The decode graph records the device PLE projections only when the
            // user enabled PF_Q4_PLEGPU; otherwise the host hgemv2 runs (it is
            // not a kernel) and the per-step prologue reproduces it, so the
            // recorded gate/apply read the same key/value the direct path does.
            // Multi-row decode: one device GEMM batch replaces n_tok host
            // hgemv2 passes (the host projection was the per-row growth term).
            // Distinct from the M=1 opt-in so PF_Q4_PLEGPU_DEC_ROWS=0 restores
            // the host path for the near-tie A/B.
            static const bool plegpu_dec_rows = si::env::i32("PF_Q4_PLEGPU_DEC_ROWS", 1) != 0;
            const bool ple_dev = !is_cpu(dev) && !abl_nogemv &&
                                 (mode == 0 ? ((plegpu && n_tok == 1) || (plegpu_dec_rows && n_tok > 1))
                                            : (plegpu_pf && n_tok > 1));
            const bool ple_adev_on = dev >= 0 && dev < (int)q4x_.q4_ple_dev_.size()
                                     && q4x_.q4_ple_dev_[(size_t)dev] != 0;
            const int ple_hr = (q4_hp(hp).ple_conv - 1) * q4_hp(hp).ple_ngram;
            static const bool ple_xact_env = si::env::i32("PF_Q4_PLE_XACT", 1) != 0;
            const bool ple_xact = ple_xact_env && si::cpu_best_isa() == si::cpu_isa::avx512 && !is_cpu(dev)
                                  && mode == 0 && n_tok == 1 && !abl_nogemv && q4x_.q4_ple_raw_
                                  && q4x_.q4_ple_raw_dev_ == dev && q4_layer(L).ple.key.type == 30
                                  && q4_layer(L).ple.value.type == 30;
            static const bool ple_devbuf_on = si::env::i32("PF_Q4_PLE_DEVBUF", 1) != 0;
            int ple_slot0 = n_tok > 0 ? slot_of(0) : 0;
            bool ple_single_slot = n_tok > 0;
            for (int i = 1; i < n_tok; i++) {
                if (slot_of(i) != ple_slot0) {
                    ple_single_slot = false;
                    break;
                }
            }
            const bool ple_devbuf = ple_devbuf_on && ple_dev && !ple_xact && !is_cpu(dev) && ple_adev_on
                                    && mode != 0 && n_tok > 1 && !q4x_.q4_verify_on_ && !q4dbg && ple_single_slot
                                    && n_tok <= R && ple_hr > 0 && b.xn && b.gate && b.mixed && b.block && b.inj
                                    && q4x_.q4_ple_b_
                                    && (size_t)ple_hr * (size_t)hc_dim <= (size_t)R * (size_t)n_embd;
            const float * ple_x = q4x_.q4_ple_emb_;
            float * ple_key_out = q4x_.q4_ple_key_;
            float * ple_val_out = q4x_.q4_ple_val_;
            float * ple_gate_out = q4x_.q4_ple_gate_;
            if (ple_devbuf) {
                DQ(dev).memcpy(b.gate, q4x_.q4_ple_emb_, (size_t)n_tok * n_embd * sizeof(float));
                ple_x = b.gate;
                ple_key_out = b.xn;
                ple_val_out = b.mixed;
                ple_gate_out = b.inj;
            }
            sycl::event plev[3];
            if (ple_xact) {
                q4_ple_bf16_gemv_launch(DQ(dev), q4x_.q4_ple_raw_,
                                        (const char *)q4x_.q4_ple_raw_ + q4x_.q4_ple_key_bytes_,
                                        q4_layer(L).ple.key.N, q4_layer(L).ple.value.N, q4x_.q4_ple_emb_, n_embd,
                                        q4x_.q4_ple_key_, q4x_.q4_ple_val_);
            } else if (ple_dev) {
                if (plegpu_t) {
                    plev[0] = DQ(dev).ext_oneapi_submit_barrier();
                }
                actq_cache_t pac;
                gemv(dev, q4_layer(L).ple.key, ple_x, n_embd, ple_key_out, hc_dim, tb, nblocks, false, 0, &pac);
                if (plegpu_t) {
                    plev[1] = DQ(dev).ext_oneapi_submit_barrier();
                }
                gemv(dev, q4_layer(L).ple.value, ple_x, n_embd, ple_val_out, n_embd, tb, nblocks, false, 0, &pac);
                if (plegpu_t) {
                    plev[2] = DQ(dev).ext_oneapi_submit_barrier();
                }
            } else {
                hgemv2(q4_layer(L).ple.key, q4_layer(L).ple.value, q4x_.q4_ple_emb_, n_embd, q4x_.q4_ple_key_, hc_dim, q4x_.q4_ple_val_, n_embd);
            }
            const double pl_g2 = plef ? now_ms() : 0.0;
            // Device PLE epilogue: gate reads the residual (b.res) in place and
            // the apply writes it in place, so neither the to_host below nor the
            // from_host at the end is needed.  Host USM val/key/gate/normed/hist
            // are read/written by the device over PCIe.  Near-tie vs the host AVX
            // reductions (same contract as the device PLE projection).
            // Model declares the capability, the card says whether the device
            // PLE apply is safe here (Xe2 faults); PF_Q4_PLE_DEV overrides.
            // Verify uses the same device epilogue as decode/prefill (the
            // per-token window arithmetic it shares with the host path is
            // identical; the earlier near-tie divergence came from the
            // projection path and is covered by PF_Q4_MTP_SELFTEST).  It skips
            // the b.res D2H/H2D round trip (~1 ms).  PF_Q4_PLE_VERIFY=0 is the
            // host-path A/B.
            const bool ple_adev = ple_devbuf || (ple_adev_on && !is_cpu(dev)
                                  && (!q4x_.q4_verify_on_ || ple_verify));
            if (!ple_adev) {
                to_host(dev, q4x_.q4_host_res_, b.res, (size_t)n_tok * hc_dim * sizeof(float));
            }
            const double pl_c1 = plef ? now_ms() : 0.0;
            if (ple_dev && plegpu_t) {
                // Device time of the two GEMV launches, from barrier pairs (the
                // queue has enable_profiling).  The pair brackets the descriptor
                // H2D + kernel, i.e. exactly what gemv() enqueues; `to_host`
                // above has already drained them.
                auto kdur = [&](int a, int e) {
                    return (double)(plev[e].get_profiling_info<sycl::info::event_profiling::command_start>() -
                                    plev[a].get_profiling_info<sycl::info::event_profiling::command_end>()) /
                           1.0e6;
                };
                si::logf("[q4pleg] dev=%d key=%.4f val=%.4f total=%.4f ms\n", dev, kdur(0, 1), kdur(1, 2),
                        kdur(0, 2));
            }
            // Persistent staging arrays (sized R in q4_alloc): the recorded
            // conv kernel reads them by pointer, and the direct path no longer
            // allocates two vectors per token.  Filled before the epilogue so
            // the fused gate/norm/conv launch and the history save share them.
            int32_t * const cslots = q4x_.ple_slots_.data();
            int32_t * const cposs = q4x_.ple_poss_.data();
            for (int i = 0; i < n_tok; i++) {
                cslots[i] = slot_of(i);
                cposs[i] = pos_of(i);
            }
            const float * wyk = nullptr, *wyq = nullptr, *wyc = nullptr, *wcv = nullptr;
            bool ple_fused = false;
            int32_t * const cbase = q4x_.ple_basepos_.data();
            if (ple_adev) {
                if (!q4x_.q4_ple_wdev_ready_) {
                    const size_t cd = (size_t)hc_dim;
                    float * wd = q4x_.q4_ple_wdev_;
                    DQ(dev).memcpy(wd, q4_layer(L).ple.norm_key, cd * sizeof(float));
                    DQ(dev).memcpy(wd + cd, q4_layer(L).ple.norm_query, cd * sizeof(float));
                    DQ(dev).memcpy(wd + 2 * cd, q4_layer(L).ple.norm_conv, cd * sizeof(float));
                    DQ(dev).memcpy(wd + 3 * cd, q4_layer(L).ple.conv,
                                   (size_t)q4_hp(hp).ple_conv * cd * sizeof(float));
                    q4x_.q4_ple_wdev_ready_ = true;
                }
                wyk = q4x_.q4_ple_wdev_;
                wyq = wyk + hc_dim;
                wyc = wyq + hc_dim;
                wcv = wyc + hc_dim;
                {
                    // O(n * distinct slots) instead of the old O(n^2) scan: g is
                    // the number of earlier tokens in the same slot.
                    std::vector<std::pair<int, int>> seen;
                    seen.reserve(8);
                    for (int i = 0; i < n_tok; i++) {
                        const int sl = cslots[i];
                        int g = 0;
                        bool found = false;
                        for (auto & kv : seen) {
                            if (kv.first == sl) {
                                g = kv.second++;
                                found = true;
                                break;
                            }
                        }
                        if (!found) {
                            seen.emplace_back(sl, 1);
                        }
                        cbase[i] = cposs[i] - g;
                    }
                }
                const si::dev::profile & ple_dp = si::dev::for_queue(DQ(dev));
                const bool ple_fuse_on = si::dev::profile_flag(
                        DQ(dev), "PF_Q4_PLE_FUSE", ple_dp.decode.ple_fuse != 0);
                if (ple_fuse_on && n_tok == 1
                    && (size_t)n_embd * 8 + 256 <= (size_t)ple_dp.slm.budget_bytes / 2) {
                    q4_ple_apply_fused_launch(DQ(dev), q4x_.q4_ple_key_, b.res, wyk, wyq, q4x_.q4_ple_val_, wyc, wcv,
                                              b.res, q4x_.q4_ple_gate_, q4x_.q4_ple_a_, q4x_.q4_ple_b_,
                                              q4x_.q4_ple_hist_, q4x_.q4_ple_nhist_, nullptr, cslots, cposs,
                                              cbase, n_tok, n_embd, hc, hp.rms_eps, q4_hp(hp).ple_ngram,
                                              q4_hp(hp).ple_conv, ple_hr);
                    ple_fused = true;
                } else {
                    q4_ple_gate_launch(DQ(dev), ple_key_out, b.res, wyk, wyq, ple_gate_out, nullptr, n_tok,
                                       n_embd, hc, hp.rms_eps);
                }
            } else {
                cpu_q4_ple_gate(q4x_.q4_ple_key_, q4x_.q4_host_res_, q4_layer(L).ple.norm_key,
                                q4_layer(L).ple.norm_query, q4x_.q4_ple_gate_, nullptr, n_tok, n_embd, hc, hp.rms_eps);
            }
            const double pl_ga = plef ? now_ms() : 0.0;
            dbg_stats("ple_gate", dev, q4x_.q4_ple_gate_, (size_t)n_tok * hc, 0);
            // Prefix cache: the PLE history is host state the device checkpoint
            // pool cannot hold.  Keep the pre-call copy so q4_pc_ple_store can
            // rebuild the history at every block boundary this chunk completes
            // (the caller's normed rows are still in q4x_.q4_ple_b_ afterwards).
            std::vector<float> ple_hist_before;
            std::vector<int32_t> ple_prev_before;
            int ple_nhist_before = 0;
            const bool ple_pc = inf->pc_active && !q4x_.q4_verify_on_ && q4x_.q4_ple_hist_ != nullptr;
            if (ple_pc) {
                const int hr = (q4_hp(hp).ple_conv - 1) * q4_hp(hp).ple_ngram;
                const int hcd = q4_hp(hp).hc_mult * hp.n_embd;
                const int slot0 = cslots[0];
                ple_hist_before.assign(q4x_.q4_ple_hist_ + (size_t)slot0 * hr * hcd,
                                       q4x_.q4_ple_hist_ + (size_t)(slot0 + 1) * hr * hcd);
                ple_nhist_before = q4x_.q4_ple_nhist_[slot0];
                ple_prev_before.assign(q4x_.q4_ple_prev_ + (size_t)slot0 * 8,
                                       q4x_.q4_ple_prev_ + (size_t)slot0 * 8 + (q4_hp(hp).ple_ngram - 1));
            }
            if (ple_adev && ple_devbuf) {
                const int hr = ple_hr;
                q4_ple_gated_norm_launch(DQ(dev), ple_val_out, b.inj, wyc, b.xn, b.gate, nullptr, n_tok, n_embd, hc,
                                         hp.rms_eps);
                DQ(dev).memcpy(b.block, q4x_.q4_ple_hist_ + (size_t)ple_slot0 * (size_t)hr * (size_t)hc_dim,
                               (size_t)hr * (size_t)hc_dim * sizeof(float));
                const int keep = n_tok < hr ? n_tok : hr;
                int need_from = n_tok - keep;
                if (ple_pc && inf) {
                    // Only the rows a captured boundary's history window reads
                    // need to cross back to the host: the chunk's end boundary
                    // needs the last `hr` normed rows, not the whole chunk.
                    const int base_pos = cposs[0];
                    for (int p = base_pos + kBlockSize; p <= base_pos + n_tok; p += kBlockSize) {
                        const int st = inf->pc_row_slot[(p / kBlockSize) % kPcMapLen];
                        if (st >= 0) {
                            const int cand = p - hr - base_pos;
                            if (cand < need_from) {
                                need_from = cand;
                            }
                            break;
                        }
                    }
                    if (need_from < 0) {
                        need_from = 0;
                    }
                }
                const size_t rows = (size_t)(n_tok - need_from);
                const size_t off = (size_t)need_from;
                sycl::event cev = DQ(dev).memcpy(q4x_.q4_ple_b_ + off * (size_t)hc_dim,
                                                 b.gate + off * (size_t)hc_dim,
                                                 rows * (size_t)hc_dim * sizeof(float));
                for (int i = 0; i < n_tok; i++) {
                    cslots[i] = 0;
                }
                int32_t * nh_arg = reinterpret_cast<int32_t *>(q4x_.q4_ple_gate_);
                nh_arg[0] = q4x_.q4_ple_nhist_[ple_slot0];
                q4_ple_conv_residual_launch(DQ(dev), b.xn, b.gate, wcv, b.res, b.block, nh_arg, nullptr, cslots,
                                            cposs, cbase, n_tok, n_embd, hc, q4_hp(hp).ple_ngram,
                                            q4_hp(hp).ple_conv, hr);
                if (!cap) {
                    cev.wait();
                    const int valid = q4x_.q4_ple_nhist_[ple_slot0];
                    const int keep_old = valid < (hr - keep) ? valid : (hr - keep);
                    const int old_dst = hr - keep - keep_old;
                    const int old_src = hr - valid;
                    float * h = q4x_.q4_ple_hist_ + (size_t)ple_slot0 * (size_t)hr * (size_t)hc_dim;
                    if (keep_old > 0 && old_dst != old_src) {
                        std::memmove(h + (size_t)old_dst * hc_dim, h + (size_t)old_src * hc_dim,
                                     (size_t)keep_old * hc_dim * sizeof(float));
                    }
                    for (int t = 0; t < keep; t++) {
                        std::memcpy(h + (size_t)(hr - keep + t) * hc_dim,
                                    q4x_.q4_ple_b_ + (size_t)(n_tok - keep + t) * hc_dim,
                                    (size_t)hc_dim * sizeof(float));
                    }
                    q4x_.q4_ple_nhist_[ple_slot0] = keep_old + keep;
                }
            } else if (ple_adev) {
                const int hr = ple_hr;
                if (!ple_fused) {
                    q4_ple_gated_norm_launch(DQ(dev), q4x_.q4_ple_val_, q4x_.q4_ple_gate_, wyc,
                                             q4x_.q4_ple_a_, q4x_.q4_ple_b_, nullptr, n_tok, n_embd, hc, hp.rms_eps);
                    q4_ple_conv_residual_launch(DQ(dev), q4x_.q4_ple_a_, q4x_.q4_ple_b_, wcv, b.res,
                                                q4x_.q4_ple_hist_, q4x_.q4_ple_nhist_, nullptr, cslots, cposs,
                                                cbase, n_tok, n_embd, hc, q4_hp(hp).ple_ngram, q4_hp(hp).ple_conv, hr);
                }
                // the host hist update (loop 4) reads normed (q4_ple_b_) on the
                // host, so the conv must have completed first.  A recorded
                // phase defers it to the per-step epilogue (q4_ple_commit).
                if (!cap) {
                DQ(dev).wait();
                // loop 4 from cpu_q4_ple_apply: right-aligned per-slot history
                // append of the normed rows.  The device path runs loops 1-3 in
                // the kernels, so this must run here or a later chunk's conv
                // reads stale history.
                for (int i = 0; i < n_tok;) {
                    const int slot = cslots[i];
                    int end = i;
                    while (end < n_tok && cslots[end] == slot) {
                        end++;
                    }
                    const int cnt = end - i;
                    float * h = q4x_.q4_ple_hist_ + (size_t)slot * hr * hc_dim;
                    const int valid = q4x_.q4_ple_nhist_[slot];
                    const int keep = cnt < hr ? cnt : hr;
                    const int keep_old = valid < (hr - keep) ? valid : (hr - keep);
                    const int old_dst = hr - keep - keep_old;
                    const int old_src = hr - valid;
                    if (keep_old > 0 && old_dst != old_src) {
                        std::memmove(h + (size_t)old_dst * hc_dim, h + (size_t)old_src * hc_dim,
                                     (size_t)keep_old * hc_dim * sizeof(float));
                    }
                    for (int t = 0; t < keep; t++) {
                        std::memcpy(h + (size_t)(hr - keep + t) * hc_dim,
                                    q4x_.q4_ple_b_ + (size_t)(i + cnt - keep + t) * hc_dim,
                                    (size_t)hc_dim * sizeof(float));
                    }
                    q4x_.q4_ple_nhist_[slot] = keep_old + keep;
                    i = end;
                }
                }
            } else {
                cpu_q4_ple_apply(q4x_.q4_ple_val_, q4x_.q4_ple_gate_, q4_layer(L).ple.norm_conv, q4_layer(L).ple.conv,
                                 q4x_.q4_host_res_, q4x_.q4_ple_a_, q4x_.q4_ple_b_, q4x_.q4_ple_hist_, q4x_.q4_ple_nhist_,
                                 nullptr, cslots, cposs, n_tok, n_embd, hc, q4_hp(hp).ple_ngram,
                                 q4_hp(hp).ple_conv, hp.rms_eps);
            }
            if (ple_pc) {
                q4_pc_ple_store(*inf, ple_devbuf ? ple_slot0 : cslots[0], cposs[0], n_tok, inf->tokens,
                                ple_hist_before.data(), ple_nhist_before, ple_prev_before.data(), q4x_.q4_ple_b_);
            }
            const double pl_ap = plef ? now_ms() : 0.0;
            dbg_stats("ple_gated", dev, q4x_.q4_ple_a_, (size_t)n_tok * hc_dim, 0);
            if (!ple_adev) {
                from_host(dev, b.res, q4x_.q4_host_res_, (size_t)n_tok * hc_dim * sizeof(float));
            }
            const double pl_c2 = plef ? now_ms() : 0.0;
            // advance the per-slot token history.  A recorded phase defers this
            // to the per-step prologue, which advances it after the gather.
            if (!cap) {
            for (int i = 0; i < n_tok; i++) {
                const int slot = slot_of(i);
                int32_t * p = q4x_.q4_ple_prev_ + (size_t)slot * 8;
                for (int j = 0; j + 1 < q4_hp(hp).ple_ngram; j++) {
                    p[j] = p[j + 1];
                }
                p[q4_hp(hp).ple_ngram - 2] = tok_of(i);
            }
            }
            ph1(dev, tp0, t_ple, true);
            seg_mark(1, dev); // PLE (host gather/projections/conv)
            if (plef) {
                getrusage(RUSAGE_SELF, &ple_ru1);
                // idx = hash loop, gather = 16 table rows, proj = the two host
                // GEMVs, d2h = blocking to_host, gate/apply = the host epilogues,
                // h2d = blocking from_host, misc = everything else in the block.
                const double pl_e = now_ms();
                const double idx_ms = pl_g0 - pl_wall0;
                const double d2h = pl_c1 - pl_g2, gate_ms = pl_ga - pl_c1;
                const double apply_ms = pl_ap - pl_ga, h2d = pl_c2 - pl_ap;
                si::logf(
                        "[q4ple] n=%d faults=%ld/%ld hits=%zu miss=%zu | idx=%.3f gather=%.3f proj=%.3f d2h=%.3f "
                        "gate=%.3f apply=%.3f h2d=%.3f misc=%.3f block=%.3f ms\n",
                        n_tok, ple_ru1.ru_minflt - ple_ru0.ru_minflt, ple_ru1.ru_majflt - ple_ru0.ru_majflt,
                        q4x_.engram_cache_.hits() - ple_h0, q4x_.engram_cache_.misses() - ple_m0, idx_ms, pl_g1 - pl_g0, pl_g2 - pl_k1, d2h,
                        gate_ms, apply_ms, h2d, pl_e - pl_c2, pl_e - pl_wall0);
            }
        }

        dbg_stats("res_in", dev, b.res, (size_t)n_tok * hc_dim, hc);
        // ---- token mixer ---------------------------------------------------
        float * inj1 = nullptr;
        hc_mix(dev, q4_layer(L).hc_attn, inj1, ph_ha, carry_xn, carry_nox, hc_inj_f32_a,
               b.hc_down_sc_t.size() > (size_t)il * 2 ? b.hc_down_sc_t[(size_t)il * 2] : nullptr, il * 2,
               carry_inj);
        carry_xn = false;
        carry_nox = false;
        carry_inj = false;
        seg_mark(2, dev); // HC attn norm/down/up/inject/mix
        dbg_stats("hc_mixed_attn", dev, b.mixed, (size_t)n_tok * n_embd, 0);
        compute_backend & be = BE(dev);
        if (L.recurrent) {
            n_gdn_l++;
            float * QKV = multi ? as_[(size_t)dev].qkv : d_qkv;
            float * Z = multi ? as_[(size_t)dev].z : d_z;
            float * BETA = multi ? as_[(size_t)dev].beta : d_beta;
            float * ALPHA = multi ? as_[(size_t)dev].alpha : d_alpha;
            float * CONVOUT = multi ? as_[(size_t)dev].conv_out : d_conv_out;
            float * ATTNPRE = multi ? as_[(size_t)dev].attn_pre : d_attn_pre;
            float * ATTMERGED = multi ? as_[(size_t)dev].attn_merged : d_attn_merged;
            const int gi = m.gdn_layer_index[(size_t)il];
            const int gl = multi ? layer_gdn_local_[(size_t)il] : gi;
            const size_t conv_per = (size_t)(hp.conv_k - 1) * hp.qkv_dim();
            const size_t gdn_per = (size_t)hp.dt_rank * hp.d_state * hp.d_state;
            float * cs = (multi ? as_[(size_t)dev].conv_state : d_conv_state) + (size_t)gl * state_slots_ * conv_per;
            float * gs = (multi ? as_[(size_t)dev].gdn_state : d_gdn_state) + (size_t)gl * state_slots_ * gdn_per;
            // Prefix cache: the kernels snapshot the GDN state and conv window
            // at every completed 32-token block into the checkpoint pool that
            // pc_capture_begin filled.  The checkpoint is global (layer `gi`,
            // not the partition-local `gl`) and d_pc_states is host USM on the
            // multi-device path (host_act), so every partition can write it.
            pc_snap snap{};
            const bool vfy = q4x_.q4_verify_on_ && (int)dev < (int)q4x_.q4_verify_hist_.size()
                             && q4x_.q4_verify_hist_[(size_t)dev] != nullptr;
            if (vfy) {
                const int ngv = n_gdn_dev_[(size_t)dev];
                const size_t perv = gdn_per + conv_per;
                snap.base = q4x_.q4_verify_hist_[(size_t)dev];
                snap.stride = (int64_t)ngv * (int64_t)perv;
                snap.layer_off = (int64_t)gl * (int64_t)perv;
                snap.gdn_per = (int32_t)gdn_per;
                snap.conv_per = (int32_t)conv_per;
                snap.cap_floats = (int64_t)(q4_mtp_gpu_state::kMaxVerifyRows - 1) * snap.stride;
            } else if (pc_enabled && d_pc_states) {
                snap.base = d_pc_states;
                snap.stride = (int64_t)pc_state_floats;
                snap.layer_off = (int64_t)gi * ((int64_t)gdn_per + (int64_t)conv_per);
                snap.gdn_per = (int32_t)gdn_per;
                snap.conv_per = (int32_t)conv_per;
                snap.cap_floats = (int64_t)pc_max_states * (int64_t)pc_state_floats;
            }
            const int nrows = inf->n_rows;
            const int nreal_call = (mode == 1) ? n_tok : 1;
            const bool fast_conv = !is_cpu(dev) && gdn_conv_fast_env != 0 && hp.conv_k == 4 && hp.d_state == 128;
            const bool fused_conv_state = fast_conv && nreal_call == 1;
            const bool gdn_pre = fast_conv && fused_conv_state && mode == 0 && n_tok == 1 && inf->n_rows == 1
                                 && hp.dt_rank > 0 && buf(dev).gdn_bg != nullptr && gdnpre_on_for(dev);
            const size_t gdn_bg_rows = (size_t)std::max(1, hp.dt_rank);
            float * pre_bt = gdn_pre ? buf(dev).gdn_bg : nullptr;
            float * pre_g = gdn_pre ? pre_bt + gdn_bg_rows : nullptr;
            // Verify coefficient buffers: [M][dt_rank] each, pre_g after the
            // full kMaxVerifyRows-row pre_bt region so the decode two-row
            // layout above stays untouched.
            float * pre_bt_v = nullptr;
            float * pre_g_v = nullptr;
            if (q4x_.q4_verify_on_ && mode == 2 && buf(dev).gdn_bg != nullptr && hp.dt_rank > 0) {
                pre_bt_v = buf(dev).gdn_bg;
                pre_g_v = pre_bt_v + (size_t)q4_mtp_gpu_state::kMaxVerifyRows * (size_t)hp.dt_rank;
            }
            // Chunked-prefill shared-SLM recurrence (A770 measured: row kernel
            // leaves 7/8 warp slots idle; shared q/k + precomputed coeffs).
            const int gdn_pre_heads = hp.d_state > 0 ? hp.qkv_dim() / hp.d_state - 2 * hp.n_group : 0;
            const bool gdn_pf_shared = !is_cpu(dev) && mode == 2 && !q4x_.q4_verify_on_ && hp.d_state == 128
                                       && n_tok >= 8 && buf(dev).gdn_bg != nullptr
                                       && si::dev::profile_flag(DQ(dev), "PF_GDN_PF_SHARED",
                                                                si::dev::for_queue(DQ(dev)).decode.gdn_pf_shared != 0);
            float * pre_bt_pf = nullptr;
            float * pre_g_pf = nullptr;
            if (gdn_pf_shared && gdn_pre_heads == hp.dt_rank && hp.dt_rank > 0 && gdnpre_on_for(dev)) {
                pre_bt_pf = buf(dev).gdn_bg
                            + (size_t)2 * (size_t)std::max(1, q4_mtp_gpu_state::kMaxVerifyRows) * (size_t)hp.dt_rank;
                pre_g_pf = pre_bt_pf + (size_t)(kMaxB * kMaxT) * (size_t)hp.dt_rank;
            }
            bool conv_gemv_fused = false;
            bool gdn_vfy_pre_done = false;
            bool gdn_mega_done = false;
            bool gdn_recur_gn_done = false;
            const bool mega_dev_ok = !is_cpu(dev) && dev >= 0 && dev < (int)q4x_.q4_gdn_mega_.size()
                                     && q4x_.q4_gdn_mega_[(size_t)dev] != 0
                                     && (size_t)dev < q4x_.q4_gdn_mega_wgs_.size() && buf(dev).gdn_bar != nullptr;
            const bool mega_geom_ok = mega_dev_ok && mode == 0 && n_tok == 1 && inf->n_rows == 1 && inf->active[0]
                                      && inf->tpb == 1 && !q4x_.q4_verify_on_ && !abl_nomix && !abl_nogemv
                                      && dense_dnnl_dec && fuse_gn_c && gdn_pre && gdn_mega_mode != 0
                                      && hp.qkv_dim() == 8192 && hp.d_inner == 4096 && hp.dt_rank == 32
                                      && hp.n_group == 16 && hp.d_state == 128 && hp.n_embd == 2048 && hp.conv_k == 4
                                      && hp.d_inner == hp.dt_rank * hp.d_state;
            const int mega_wgs = (size_t)dev < q4x_.q4_gdn_mega_wgs_.size()
                                         ? q4x_.q4_gdn_mega_wgs_[(size_t)dev] : 64;
            double ph_t = ph0(dev);
            if (mode == 0) {
                // Decode: one dispatch per weight type instead of one per
                // tensor (bit-exact; see gemv_many).  wqkv/wgate are Q8_0 and
                // ssm_beta/ssm_alpha are F32, so this group is the mixed-type
                // case gemv_many dispatches per segment (one launch when the
                // fused Q8_0+F32 kernel is bit-identical).  The prefill keeps
                // the per-tensor calls because its oneDNN fast path is per
                // tensor.
                const bool conv_fuse_on = !is_cpu(dev) && dev >= 0 && dev < (int)q4x_.q4_gdn_fuse_.size()
                                          && q4x_.q4_gdn_fuse_[(size_t)dev] != 0;
                const bool mixer_fast = !is_cpu(dev) && dev >= 0 && dev < (int)q4x_.q4_mixer_fast_.size()
                                        && q4x_.q4_mixer_fast_[(size_t)dev] != 0;
                const bool conv_fuse_geom =
                        !is_cpu(dev) && !abl_nomix && !abl_nogemv && conv_fuse_on && fast_conv && gdn_pre
                        && !q4x_.q4_verify_on_ && dense_dnnl_dec && mixer_fast && n_tok == 1 && inf->n_rows == 1
                        && inf->active[0] && hp.d_state > 0 && hp.qkv_dim() % hp.d_state == 0
                        && hp.qkv_dim() / hp.d_state - 2 * hp.n_group == hp.dt_rank && (int)dev >= 0
                        && (int)dev < q4_gs_nd && q4_info_on[(size_t)dev] != 0;
                dnnl_gemm * DM = conv_fuse_geom ? dnnl_for(dev) : nullptr;
                if (DM) {
                    const wt * ws4[4] = {&L.wqkv, &L.wgate, &L.ssm_beta, &L.ssm_alpha};
                    const int nr4[4] = {hp.qkv_dim(), hp.d_inner, hp.dt_rank, hp.dt_rank};
                    const float * outs4[4] = {QKV, Z, BETA, ALPHA};
                    const float alphas4[4] = {1.f, 1.f, 1.f, 1.f};
                    const void * keys4[4] = {nullptr, nullptr, nullptr, nullptr};
                    bool ok4 = true;
                    for (int qi = 0; qi < 4 && ok4; qi++) {
                        const wt & w = *ws4[qi];
                        if (!w.data || w.K != n_embd || (w.K % 32) != 0 || w.N != nr4[qi] || w.N <= 0) {
                            ok4 = false;
                            break;
                        }
                        keys4[qi] = dense_weight_key(dev, w);
                        if (!keys4[qi]) {
                            ok4 = false;
                        }
                    }
                    if (ok4 && mega_geom_ok && gdn_mega_mode == 1) {
                        // Round-12 full GDN mega-kernel: all five int8 group
                        // planes -> one persistent launch instead of three.
                        const void * key_out = dense_weight_key(dev, L.ssm_out);
                        i8_grp_seg ms[5];
                        bool ok5 = key_out != nullptr;
                        for (int qi = 0; qi < 4 && ok5; qi++) {
                            const int8_t * p8 = nullptr;
                            const uint16_t * psc = nullptr;
                            int pK = 0, pN = 0;
                            if (!DM->weight_i8_group_planes(keys4[qi], &p8, &psc, &pK, &pN) || pK != n_embd
                                || pN != nr4[qi]) {
                                ok5 = false;
                                break;
                            }
                            ms[qi] = {p8, psc, nr4[qi], const_cast<float *>(outs4[qi]), nr4[qi], 1.0f, nullptr};
                        }
                        if (ok5) {
                            const int8_t * p8 = nullptr;
                            const uint16_t * psc = nullptr;
                            int pK = 0, pN = 0;
                            if (!DM->weight_i8_group_planes(key_out, &p8, &psc, &pK, &pN)
                                || pK != hp.d_inner || pN != hp.n_embd) {
                                ok5 = false;
                            } else {
                                ms[4] = {p8, psc, pN, b.block, pN, 1.0f, nullptr};
                            }
                        }
                        if (ok5) {
                            const float gdn_scale = 1.0f / std::sqrt((float)hp.d_state);
                            gdn_mega_done = q4_gdn_mega_launch(
                                    DQ(dev), ms, b.mixed, n_embd, ginf(dev), cs, wf32(dev, L.ssm_conv1d),
                                    CONVOUT, hp.qkv_dim(), snap, wf32(dev, L.ssm_dt), wf32(dev, L.ssm_a), pre_bt,
                                    pre_g, gs, ATTNPRE, gdn_scale, Z, wf32(dev, L.ssm_norm), hp.rms_eps, true,
                                    buf(dev).gdn_bar, mega_wgs);
                        }
                    }
                    if (gdn_mega_done) {
                        conv_gemv_fused = true;
                    } else if (ok4) {
                        conv_gemv_fused = DM->gemm_i8_conv_group(
                                b.mixed, keys4, nr4, outs4, alphas4, 4, n_embd, ginf(dev), cs,
                                wf32(dev, L.ssm_conv1d), CONVOUT, hp.qkv_dim(), snap, wf32(dev, L.ssm_dt),
                                wf32(dev, L.ssm_a), pre_bt, pre_g);
                    }
                }
                if (!conv_gemv_fused) {
                    gemv_item gq[4] = {{&L.wqkv, QKV, hp.qkv_dim()},
                                       {&L.wgate, Z, hp.d_inner},
                                       {&L.ssm_beta, BETA, hp.dt_rank},
                                       {&L.ssm_alpha, ALPHA, hp.dt_rank}};
                    gemv_many(dev, gq, 4, b.mixed, n_embd, tb, nblocks);
                }
            } else if (q4x_.q4_verify_on_) {
                // Verify: fused M-row GEMV + conv/state/qsave/coeffs (one
                // persistent launch) when enabled; else the shared gemv_many.
                if (vfy_fuse_on && mode == 2 && !is_cpu(dev) && !abl_nomix && !abl_nogemv && dense_dnnl_dec
                    && inf->n_rows == 1 && n_tok >= 2 && n_tok <= 9 && hp.conv_k == 4 && hp.d_state == 128
                    && inf->active[0] && pre_bt_v && pre_g_v && hp.qkv_dim() == hp.n_embd * 4) {
                    dnnl_gemm * DMF = dnnl_for(dev);
                    const wt * ws4[4] = {&L.wqkv, &L.wgate, &L.ssm_beta, &L.ssm_alpha};
                    const int nr4[4] = {hp.qkv_dim(), hp.d_inner, hp.dt_rank, hp.dt_rank};
                    float * const outs4[4] = {QKV, Z, BETA, ALPHA};
                    const void * keys4[4] = {nullptr, nullptr, nullptr, nullptr};
                    bool ok4 = DMF != nullptr && n_embd == 2048 && hp.d_inner == 4096 && hp.dt_rank == 32;
                    for (int qi = 0; qi < 4 && ok4; qi++) {
                        const wt & w = *ws4[qi];
                        if (!w.data || w.K != n_embd || (w.K % 32) != 0 || w.N != nr4[qi] || w.N <= 0) {
                            ok4 = false;
                            break;
                        }
                        keys4[qi] = dense_weight_key(dev, w);
                        if (!keys4[qi]) {
                            ok4 = false;
                        }
                    }
                    i8_grp_seg fs[4];
                    for (int qi = 0; qi < 4 && ok4; qi++) {
                        const int8_t * p8 = nullptr;
                        const uint16_t * psc = nullptr;
                        int pK = 0, pN = 0;
                        if (!DMF->weight_i8_group_planes(keys4[qi], &p8, &psc, &pK, &pN) || pK != n_embd
                            || pN != nr4[qi]) {
                            ok4 = false;
                            break;
                        }
                        fs[qi] = {p8, psc, nr4[qi], outs4[qi], nr4[qi], 1.0f, nullptr};
                    }
                    if (ok4) {
                        float * qs = nullptr;
                        if ((int)dev < (int)q4x_.q4_verify_qsave_.size()
                            && q4x_.q4_verify_qsave_[(size_t)dev] != nullptr) {
                            qs = q4x_.q4_verify_qsave_[(size_t)dev]
                                 + (size_t)gl * (size_t)q4x_.q4_verify_n_ * (size_t)hp.qkv_dim();
                        }
                        gdn_vfy_pre_done = q4_gdn_verify_pre_launch(
                                DQ(dev), fs, b.mixed, n_tok, n_embd, ginf(dev), cs, wf32(dev, L.ssm_conv1d),
                                CONVOUT, hp.qkv_dim(), snap, wf32(dev, L.ssm_dt), wf32(dev, L.ssm_a), pre_bt_v,
                                pre_g_v, qs, hp.n_group, hp.rms_eps);
                    }
                }
                if (!gdn_vfy_pre_done) {
                    gemv_item gq[4] = {{&L.wqkv, QKV, hp.qkv_dim()},
                                       {&L.wgate, Z, hp.d_inner},
                                       {&L.ssm_beta, BETA, hp.dt_rank},
                                       {&L.ssm_alpha, ALPHA, hp.dt_rank}};
                    gemv_many(dev, gq, 4, b.mixed, n_embd, tb, nblocks);
                }
            } else {
                actq_cache_t mac;
                gemv(dev, L.wqkv, b.mixed, n_embd, QKV, hp.qkv_dim(), tb, nblocks, false, 0, &mac);
                gemv(dev, L.wgate, b.mixed, n_embd, Z, hp.d_inner, tb, nblocks, false, 0, &mac);
                gemv(dev, L.ssm_beta, b.mixed, n_embd, BETA, hp.dt_rank, tb, nblocks, false, 0, &mac);
                gemv(dev, L.ssm_alpha, b.mixed, n_embd, ALPHA, hp.dt_rank, tb, nblocks, false, 0, &mac);
            }
            if (gdn_mega_done) {
                ph1(dev, ph_t, t_gc, true);
            } else {
                ph1(dev, ph_t, t_gg, true);
            }
            dbg_stats("qkv", dev, QKV, (size_t)n_tok * hp.qkv_dim(), 0);
            dbg_stats("z", dev, Z, (size_t)n_tok * hp.d_inner, 0);
            // MTP verify: keep this layer's raw conv taps for the k+1 rows so a
            // partial accept can rebuild the 3-token conv window exactly.
            if (!gdn_vfy_pre_done && q4x_.q4_verify_on_ && (int)dev < (int)q4x_.q4_verify_qsave_.size()
                && q4x_.q4_verify_qsave_[(size_t)dev] != nullptr) {
                const int cdim = hp.qkv_dim();
                float * dst = q4x_.q4_verify_qsave_[(size_t)dev]
                              + (size_t)gl * (size_t)q4x_.q4_verify_n_ * (size_t)cdim;
                if (!is_cpu(dev)) {
                    DQ(dev).memcpy(dst, QKV, (size_t)n_tok * (size_t)cdim * sizeof(float));
                } else {
                    std::memcpy(dst, QKV, (size_t)n_tok * (size_t)cdim * sizeof(float));
                }
            }
            ph_t = ph0(dev);
            if (mode == 2) {
                if (gdn_vfy_pre_done) {
                    // The fused pre kernel already wrote the q/k-normalized
                    // conv_out, updated the conv window and precomputed bt/g;
                    // the recurrence only reads them (no deferred norm).
                    const float gdn_scale = 1.0f / std::sqrt((float)hp.d_state);
                    const bool rec_ok = gdn_verify_recur_launch(
                            DQ(dev), CONVOUT, pre_bt_v, pre_g_v, gs, ATTNPRE, ginf(dev), hp.d_state, hp.n_group,
                            hp.dt_rank, hp.qkv_dim(), gdn_scale, 1, 0, snap, false, hp.rms_eps, n_tok);
                    if (!rec_ok) {
                        gdn_launch(DQ(dev), CONVOUT, ALPHA, wf32(dev, L.ssm_dt), wf32(dev, L.ssm_a), BETA, gs,
                                   ATTNPRE, ginf(dev), hp.d_state, hp.n_group, hp.dt_rank, hp.qkv_dim(), gdn_scale,
                                   state_slots_, 1, 0, kMaxT, n_tok, snap, nullptr, nullptr, false, hp.rms_eps);
                    }
                } else {
                    const int NCH = (n_tok + kMaxT - 1) / kMaxT;
                    if (gdn_pf_shared) {
                        gdn_conv_launch(DQ(dev), QKV, cs, wf32(dev, L.ssm_conv1d), CONVOUT, ginf(dev),
                                        hp.qkv_dim(), hp.conv_k, hp.d_state, hp.n_group, hp.rms_eps, NCH, kMaxT, 0,
                                        kMaxT, true, false, snap, pre_bt_pf ? ALPHA : nullptr,
                                        pre_bt_pf ? BETA : nullptr, wf32(dev, L.ssm_dt), wf32(dev, L.ssm_a),
                                        pre_bt_pf, pre_g_pf);
                        be.conv_state_update(QKV, cs, ginf(dev), hp.qkv_dim(), hp.conv_k, NCH, 0, kMaxT, kMaxT, true,
                                             snap);
                        gdn_launch(DQ(dev), CONVOUT, ALPHA, wf32(dev, L.ssm_dt), wf32(dev, L.ssm_a), BETA, gs,
                                   ATTNPRE, ginf(dev), hp.d_state, hp.n_group, hp.dt_rank, hp.qkv_dim(),
                                   1.0f / std::sqrt((float)hp.d_state), state_slots_, 1, 0, n_tok, n_tok, snap,
                                   pre_bt_pf, pre_g_pf, false, hp.rms_eps,
                                   (pre_bt_pf && !inf->mtp_dry
                                    && (!inf->pc_active
                                        || (inf->pos[0] % kBlockSize == 0 && snap.base != nullptr)))
                                           ? buf(dev).gdn_dpas
                                           : nullptr);
                    } else {
                        be.conv_l2(QKV, cs, wf32(dev, L.ssm_conv1d), CONVOUT, ginf(dev), hp.qkv_dim(), hp.conv_k,
                                   hp.d_state, hp.n_group, hp.rms_eps, NCH, q4x_.q4_verify_on_ ? n_tok : kMaxT, 0,
                                   kMaxT, true);
                        be.conv_state_update(QKV, cs, ginf(dev), hp.qkv_dim(), hp.conv_k, NCH, 0, kMaxT, kMaxT,
                                             true, snap);
                        be.gdn(CONVOUT, ALPHA, wf32(dev, L.ssm_dt), wf32(dev, L.ssm_a), BETA, gs, ATTNPRE,
                               ginf(dev), hp.d_state, hp.n_group, hp.dt_rank, hp.qkv_dim(),
                               1.0f / std::sqrt((float)hp.d_state), state_slots_, 1, 0, n_tok, n_tok, snap);
                    }
                }
            } else if (!abl_nomix && !gdn_mega_done) {
                if (!conv_gemv_fused) {
                    if (fast_conv) {
                        gdn_conv_launch(DQ(dev), QKV, cs, wf32(dev, L.ssm_conv1d), CONVOUT, ginf(dev), hp.qkv_dim(),
                                        hp.conv_k, hp.d_state, hp.n_group, hp.rms_eps, nrows, nreal_call, 0, inf->tpb,
                                        false, fused_conv_state, snap, gdn_pre ? ALPHA : nullptr,
                                        gdn_pre ? BETA : nullptr, wf32(dev, L.ssm_dt), wf32(dev, L.ssm_a), pre_bt,
                                        pre_g);
                    } else {
                        be.conv_l2(QKV, cs, wf32(dev, L.ssm_conv1d), CONVOUT, ginf(dev), hp.qkv_dim(), hp.conv_k,
                                   hp.d_state, hp.n_group, hp.rms_eps, nrows, nreal_call, 0, inf->tpb, false);
                    }
                    if (!fused_conv_state) {
                        be.conv_state_update(QKV, cs, ginf(dev), hp.qkv_dim(), hp.conv_k, nrows, 0, inf->tpb,
                                             nreal_call, false, snap);
                    }
                }
                bool ran_gn = false;
                if (!is_cpu(dev) && mega_geom_ok && pre_bt && pre_g) {
                    // Recurrence + gated_norm/ssm_out fused into one barrier
                    // kernel (the conv GEMV above already ran the stage A).
                    dnnl_gemm * DGm = dnnl_for(dev);
                    const void * kgm = dense_weight_key(dev, L.ssm_out);
                    const int8_t * w8 = nullptr;
                    const uint16_t * wsc = nullptr;
                    int wk = 0, wn = 0;
                    if (DGm && kgm && DGm->weight_i8_group_planes(kgm, &w8, &wsc, &wk, &wn)
                        && wk == hp.d_inner && wn == hp.n_embd && wk == 4096 && wn == 2048) {
                        i8_grp_seg sg{w8, wsc, wn, b.block, wn, 1.0f, nullptr};
                        ran_gn = q4_gdn_recur_gn_launch(
                                DQ(dev), sg, CONVOUT, hp.qkv_dim(), ginf(dev), pre_bt, pre_g, gs, ATTNPRE,
                                1.0f / std::sqrt((float)hp.d_state), Z, wf32(dev, L.ssm_norm), hp.rms_eps, true,
                                buf(dev).gdn_bar, mega_wgs);
                    }
                }
                gdn_recur_gn_done = ran_gn;
                if (!ran_gn) {
                    if (!is_cpu(dev)) {
                        gdn_launch(DQ(dev), CONVOUT, ALPHA, wf32(dev, L.ssm_dt), wf32(dev, L.ssm_a), BETA, gs,
                                   ATTNPRE, ginf(dev), hp.d_state, hp.n_group, hp.dt_rank, hp.qkv_dim(),
                                   1.0f / std::sqrt((float)hp.d_state), state_slots_, nrows, 0, inf->tpb, nreal_call,
                                   snap, pre_bt, pre_g, conv_gemv_fused, hp.rms_eps);
                    } else {
                        be.gdn(CONVOUT, ALPHA, wf32(dev, L.ssm_dt), wf32(dev, L.ssm_a), BETA, gs, ATTNPRE,
                               ginf(dev), hp.d_state, hp.n_group, hp.dt_rank, hp.qkv_dim(),
                               1.0f / std::sqrt((float)hp.d_state), state_slots_, nrows, 0, inf->tpb, nreal_call,
                               snap);
                    }
                }
            }
            if (!gdn_mega_done) {
                ph1(dev, ph_t, t_gc, true);
            }
            dbg_stats("conv_out", dev, CONVOUT, (size_t)n_tok * hp.qkv_dim(), 0);
            dbg_stats("attn_pre_gdn", dev, ATTNPRE, (size_t)n_tok * hp.d_inner, 0);
            ph_t = ph0(dev);
            bool gn_fused = gdn_mega_done || gdn_recur_gn_done;
            if (!gn_fused && vfy_fuse_on && q4x_.q4_verify_on_ && mode == 2 && !is_cpu(dev) && dense_dnnl_dec
                && !abl_nogemv && !abl_nomix && n_tok >= 2 && n_tok <= 9 && inf->n_rows == 1 && inf->active[0]
                && hp.d_inner == hp.dt_rank * hp.d_state) {
                dnnl_gemm * DGV = dnnl_for(dev);
                const void * kgv = dense_weight_key(dev, L.ssm_out);
                const int8_t * w8 = nullptr;
                const uint16_t * wsc = nullptr;
                int wk = 0, wn = 0;
                if (DGV && kgv && DGV->weight_i8_group_planes(kgv, &w8, &wsc, &wk, &wn) && wk == hp.d_inner
                    && wn == hp.n_embd) {
                    i8_grp_seg sgv{w8, wsc, wn, b.block, wn, 1.0f, nullptr};
                    gn_fused = q4_gdn_norm_quant_gemv_rows_launch(
                            DQ(dev), sgv, ATTNPRE, Z, wf32(dev, L.ssm_norm), hp.dt_rank, hp.d_state, hp.rms_eps,
                            true, n_tok, hp.d_inner, buf(dev).vfy_xq, buf(dev).vfy_asa);
                }
            }
            if (!gn_fused && fuse_gn_c && mode == 0 && n_tok == 1 && !is_cpu(dev) && dense_dnnl_dec && !abl_nogemv
                && inf->n_rows == 1 && inf->active[0] && hp.d_inner == hp.dt_rank * hp.d_state) {
                dnnl_gemm * DG = dnnl_for(dev);
                const void * kg = dense_weight_key(dev, L.ssm_out);
                const int8_t * w8 = nullptr;
                const uint16_t * wsc = nullptr;
                int wk = 0, wn = 0;
                if (DG && kg && DG->weight_i8_group_planes(kg, &w8, &wsc, &wk, &wn)
                    && wk == hp.d_inner && wn == hp.n_embd) {
                    i8_grp_seg sg{w8, wsc, wn, b.block, wn, 1.0f, nullptr};
                    gn_fused = q4_gdn_norm_quant_gemv_launch(DQ(dev), sg, ATTNPRE, Z, wf32(dev, L.ssm_norm),
                                                             hp.dt_rank, hp.d_state, hp.rms_eps, true, wk);
                }
            }
            if (!gn_fused) {
                be.gated_norm(ATTNPRE, Z, wf32(dev, L.ssm_norm), ATTMERGED, ginf(dev), hp.dt_rank, hp.d_state, hp.rms_eps,
                              inf->n_rows,
                              mode == 2 ? (q4x_.q4_verify_on_ ? n_tok : kMaxT) : ((mode == 1) ? n_tok : 1),
                              0, true);
            }
            ph1(dev, ph_t, t_gn, true);
            if (!gn_fused) {
                dbg_stats("gdn_normed", dev, ATTMERGED, (size_t)n_tok * hp.d_inner, 0);
                ph_t = ph0(dev);
                gemv(dev, L.ssm_out, ATTMERGED, hp.d_inner, b.block, n_embd, tb, nblocks);
                ph1(dev, ph_t, t_go, true);
            }
        } else {
            n_attn_l++;
            // Enqueue this layer's `mixed` D2H before the QKV GEMVs.  `mixed`
            // is already final after hc_mix and the QKV/rope chain does not
            // touch it, so the host indexer/selector can start as soon as the
            // copy lands instead of after the whole chain is drained in
            // qsa_attention.  `PF_QSA_EARLY=0` disables it (old placement).
            if (!abl_nomix) {
                qsa_early_indexer(attn_idx, L, dev, mode, n_tok, inf, b.mixed);
            }
            float * QBUF = multi ? as_[(size_t)dev].qbuf : d_qbuf;
            float * KBUF = multi ? as_[(size_t)dev].kbuf : d_kbuf;
            float * VBUF = multi ? as_[(size_t)dev].vbuf : d_vbuf;
            float * ATTN_OUT = multi ? as_[(size_t)dev].attn_out : d_attn_out;
            float * PART = multi ? as_[(size_t)dev].partials : d_partials;
            float * PARTD = multi ? as_[(size_t)dev].partials_dec : d_partials_dec;
            double ph_t = ph0(dev);
            if (mode == 0 || q4x_.q4_verify_on_) {
                bool attn_gemv_done = false;
                if (vfy_fuse_on && q4x_.q4_verify_on_ && mode == 2 && !is_cpu(dev) && !abl_nomix && !abl_nogemv
                    && dense_dnnl_dec && inf->n_rows == 1 && n_tok >= 2 && n_tok <= 9 && inf->active[0]) {
                    dnnl_gemm * DA = dnnl_for(dev);
                    const wt * ws3[3] = {&L.wq, &L.wk, &L.wv};
                    float * outs3[3] = {QBUF, KBUF, VBUF};
                    const int os3[3] = {hp.n_head * 2 * hp.head_dim, hp.n_head_kv * hp.head_dim,
                                        hp.n_head_kv * hp.head_dim};
                    bool ok3 = DA != nullptr;
                    i8_grp_seg as3[3];
                    int total3 = 0;
                    for (int i = 0; i < 3 && ok3; i++) {
                        const wt & w = *ws3[i];
                        if (!w.data || w.K != n_embd || (w.K % 32) != 0 || w.N != os3[i] || w.N <= 0) {
                            ok3 = false;
                            break;
                        }
                        const void * kk = dense_weight_key(dev, w);
                        const int8_t * p8 = nullptr;
                        const uint16_t * psc = nullptr;
                        int pK = 0, pN = 0;
                        if (!kk || !DA->weight_i8_group_planes(kk, &p8, &psc, &pK, &pN) || pK != n_embd
                            || pN != w.N) {
                            ok3 = false;
                            break;
                        }
                        as3[i] = {p8, psc, w.N, outs3[i], w.N, 1.0f, nullptr};
                        total3 += w.N;
                    }
                    if (ok3) {
                        attn_gemv_done =
                                q4_verify_i8_gemv_launch(DQ(dev), as3, 3, total3, b.mixed, n_embd, n_tok, n_embd);
                    }
                }
                if (!attn_gemv_done) {
                    gemv_item ga[3] = {{&L.wq, QBUF, hp.n_head * 2 * hp.head_dim},
                                       {&L.wk, KBUF, hp.n_head_kv * hp.head_dim},
                                       {&L.wv, VBUF, hp.n_head_kv * hp.head_dim}};
                    gemv_many(dev, ga, 3, b.mixed, n_embd, tb, nblocks);
                }
            } else {
                actq_cache_t mac;
                gemv(dev, L.wq, b.mixed, n_embd, QBUF, hp.n_head * 2 * hp.head_dim, tb, nblocks, false, 0, &mac);
                gemv(dev, L.wk, b.mixed, n_embd, KBUF, hp.n_head_kv * hp.head_dim, tb, nblocks, false, 0, &mac);
                gemv(dev, L.wv, b.mixed, n_embd, VBUF, hp.n_head_kv * hp.head_dim, tb, nblocks, false, 0, &mac);
            }
            ph1(dev, ph_t, t_ag, true);
            dbg_stats("Qraw", dev, QBUF, (size_t)n_tok * hp.n_head * 2 * hp.head_dim, 0);
            dbg_stats("Kraw", dev, KBUF, (size_t)n_tok * hp.n_head_kv * hp.head_dim, 0);
            dbg_stats("Vraw", dev, VBUF, (size_t)n_tok * hp.n_head_kv * hp.head_dim, 0);
            void * kp = nullptr;
            void * vp = nullptr;
            const void * ksc = nullptr;
            const void * vsc = nullptr;
            kv_layer_ptrs(attn_idx, (const char *&)kp, (const char *&)vp, (const char *&)ksc, (const char *&)vsc);
            const int nreal_call = (mode == 2) ? (q4x_.q4_verify_on_ ? n_tok : kMaxT) : ((mode == 1) ? n_tok : 1);
            ph_t = ph0(dev);
            be.qk_norm_rope(QBUF, KBUF, VBUF, wf32(dev, L.q_norm), wf32(dev, L.k_norm), kp, vp, d_tables, ginf(dev),
                            hp.n_head, hp.n_head_kv, hp.head_dim, hp.n_rot, hp.rope_base, rope_freqs_for(dev),
                            d_rope_mscale_, hp.rms_eps, max_blocks, inf->n_rows, nreal_call, ksc, vsc);
            ph1(dev, ph_t, t_ar, true);
            dbg_stats("Qrope", dev, QBUF, (size_t)n_tok * hp.n_head * 2 * hp.head_dim, 0);
            dbg_stats("Krope", dev, KBUF, (size_t)n_tok * hp.n_head_kv * hp.head_dim, 0);
            ph_t = ph0(dev);
            const double q_c0 = qsatime ? now_ms() : 0.0;
            const bool qsa_done = !abl_nomix && q4x_.qsa.on && qsa_attention(attn_idx, L, dev, n_tok, inf, b.mixed, QBUF,
                                                                       KBUF, VBUF, ATTN_OUT);
            if (qsatime) {
                t_qsa += now_ms() - q_c0;
            }
            if (qsa_done) {
                ph1(dev, ph_t, t_ac, true);
            } else if (abl_nomix) {
                ph1(dev, ph_t, t_ac, true);
            } else {
            // Split count keyed on depth, floor 16 so a single-token decode
            // fills the EUs (n_head*nsp warps; nsp=4 measured 0.18-0.23 ms/layer
            // on A770 at depth 512 against 0.052 at 16 and 0.68 at 1).  Prefill
            // is capped at n_splits (4, its partials ceiling), while decode's
            // partials_dec is sized at dec_splits (160 on A770): capping decode
            // at the prefill ceiling was a 4-split regression (-1.6 ms/token at
            // depth 512, -3.4 at 1024; greedy streams identical).  PF_Q4_ATTN_DEC_NS
            // overrides the decode cap (4 restores the old count).
            int max_nkv = 0;
            for (int r = 0; r < inf->n_rows; r++) {
                max_nkv = std::max(max_nkv, inf->pos[r] + nreal_call);
            }
            if (mode != 0 && max_nkv > q4_hp(hp).idx_top_k && !warned_qsa && q4_hp(hp).idx_kpool > 1) {
                warned_qsa = true;
                si::logf("[q4] WARNING: context %d exceeds the QSA budget %d; dense attention is used and the "
                         "result will diverge from the reference at this depth.\n", max_nkv, q4_hp(hp).idx_top_k);
            }
            const si::dev::profile & adp = si::dev::for_queue(DQ(dev));
            const int nsp_occ = (mode == 0) ? (dev >= 0 && dev < (int)q4x_.q4_nsp_min_.size()
                                                       ? q4x_.q4_nsp_min_[(size_t)dev]
                                                       : adp.attn.dec_nsp_min)
                                              : (dev >= 0 && dev < (int)q4x_.q4_nsp_pf_.size()
                                                         ? q4x_.q4_nsp_pf_[(size_t)dev]
                                                         : 1);
            // PF_Q4_ATTN_NSP_DEPTH: scale the decode split count with depth
            // (profile geometry: base=16, div=64 on A770 -> 48 at 513 keys, 64
            // at 1025; the core-time win exceeds the extra partials/combine).
            // 0 restores the old (max_nkv+511)/512 schedule.
            const bool nsp_depth = dev >= 0 && dev < (int)q4x_.q4_nsp_depth_.size()
                                   && q4x_.q4_nsp_depth_[(size_t)dev] != 0;
            int nsp;
            if (nsp_depth && mode == 0 && !is_cpu(dev)) {
                // Optimum of core (A/nsp + C) + combine (B*nsp) scales as
                // sqrt(depth): base 16, divisor 64 measured on A770.
                const int ddiv = std::max(1, adp.attn.dec_nsp_depth_div);
                int k = (int)std::lround(std::sqrt(std::max(1, max_nkv) / (double)ddiv));
                if (k < 1) k = 1;
                nsp = std::max(nsp_occ, adp.attn.dec_nsp_depth_base * k);
            } else {
                nsp = std::max(nsp_occ, (max_nkv + 511) / 512);
            }
            int ns_cap = std::max(1, n_splits);
            if (mode != 0 && mp_ && mp_->policy.prefill_attn_splits > 0) {
                ns_cap = std::min(ns_cap, mp_->policy.prefill_attn_splits);
            }
            const bool vfy_parts = q4x_.q4_verify_on_ && mp_ && mp_->policy.prefill_attn_splits > 0;
            if (vfy_parts) {
                // Verify reuses the decode partials ring (partials_dec has
                // pdec_rows * dec_splits slices, enough for n_tok * nsp when nsp
                // <= pdec_rows * dec_splits / n_tok), so a k+1-row chunk is not
                // capped at the 2-split prefill ceiling.
                const int pdec_rows = std::max(state_slots_, 8);
                if (dec_splits > 0) {
                    const int cap_rows = pdec_rows * dec_splits / std::max(1, n_tok);
                    ns_cap = std::min(std::max(1, cap_rows), std::max(1, dec_splits));
                }
                const int ensp = si::env::i32("PF_Q4_MTP_ATTN_NSP", 0);
                if (ensp > 0) {
                    nsp = ensp;
                } else {
                    // One split per 32 keys, floor 4 so the 5-row batch fills
                    // the card at short depth (measured 41.9 -> 36.2 ms at
                    // depth 520, 0.4 ms at depth 40).
                    nsp = std::max(nsp, std::max(4, (max_nkv + 31) / 32));
                }
            }
            if (mode == 0 && !is_cpu(dev)) {
                if (dec_splits > 0) {
                    ns_cap = std::max(1, dec_splits);
                }
                const int dns = dev >= 0 && dev < (int)q4x_.q4_attn_dec_ns_.size()
                                ? q4x_.q4_attn_dec_ns_[(size_t)dev] : 0;
                if (dns > 0) {
                    ns_cap = std::min(dns, std::max(1, dec_splits));
                }
            }
            nsp = std::min(std::max(nsp, 1), ns_cap);
            if (mode != 0 && !vfy_parts) {
                const int pn = si::env::i32("PF_Q4_PREFILL_ATTN_NSP", 0);
                if (pn > 0) {
                    nsp = std::min(pn, std::max(1, ns_cap));
                }
            }
            float * part = (mode == 0 || vfy_parts) ? PARTD : PART;
            // Dense f16 prefill with a single split writes ATTN_OUT directly
            // (the fuse path skips partials traffic and the combine kernel;
            // identical math since combine of one split is acc/l*gate).
            bool fuse_xmx = false;
            if (mode != 0 && !vfy_parts && hp.head_dim == 256 && kv_k_dtype() == kv_dtype_t::f16
                && kv_v_dtype() == kv_dtype_t::f16 && !is_cpu(dev)
                && si::env::i32("PF_ATTN_XMX_F16_FUSE", 1) != 0) {
                fuse_xmx = attn_xmx_f16_eligible(dev_queue(dev), kp, vp, d_tables, hp.n_head, hp.n_head_kv,
                                                 hp.head_dim, ginf(dev), max_blocks, inf->n_rows, nreal_call, inf);
            }
            const bool fused_prefill = fuse_xmx || (mode != 0 && !vfy_parts && nsp == 1 && hp.head_dim == 256
                                                    && kv_k_dtype() == kv_dtype_t::f16
                                                    && kv_v_dtype() == kv_dtype_t::f16);
            be.attn(QBUF, QBUF, kp, vp, part, d_tables, hp.n_head, hp.n_head_kv, hp.head_dim, nsp, ginf(dev), hp.attn_scale,
                    max_blocks, inf->n_rows, nreal_call, fused_prefill ? ATTN_OUT : nullptr, -1, ksc, vsc, inf);
            if (!fused_prefill) {
                be.attn_combine(part, QBUF, ATTN_OUT, ginf(dev), hp.n_head, hp.head_dim, nsp, inf->n_rows, nreal_call);
            }
            ph1(dev, ph_t, t_ac, true);
            dbg_stats("attn_gated", dev, ATTN_OUT, (size_t)n_tok * hp.n_head * hp.head_dim, 0);
            }
            ph_t = ph0(dev);
            bool wo_done = false;
            if (vfy_fuse_on && q4x_.q4_verify_on_ && mode == 2 && !is_cpu(dev) && !abl_nogemv && dense_dnnl_dec
                && inf->n_rows == 1 && n_tok >= 2 && n_tok <= 9 && inf->active[0] && L.wo.data
                && L.wo.K == hp.n_head * hp.head_dim && (L.wo.K % 32) == 0 && L.wo.N == n_embd) {
                dnnl_gemm * DW = dnnl_for(dev);
                const void * kk = dense_weight_key(dev, L.wo);
                const int8_t * p8 = nullptr;
                const uint16_t * psc = nullptr;
                int pK = 0, pN = 0;
                if (DW && kk && DW->weight_i8_group_planes(kk, &p8, &psc, &pK, &pN) && pK == L.wo.K
                    && pN == L.wo.N) {
                    i8_grp_seg sw{p8, psc, L.wo.N, b.block, L.wo.N, 1.0f, nullptr};
                    wo_done = q4_verify_i8_gemv_launch(DQ(dev), &sw, 1, L.wo.N, ATTN_OUT, L.wo.K, n_tok, L.wo.K);
                }
            }
            if (!wo_done) {
                gemv(dev, L.wo, ATTN_OUT, hp.n_head * hp.head_dim, b.block, n_embd, tb, nblocks, true);
            }
            ph1(dev, ph_t, t_ao, true);
            if (qsa_attn_dump) {
                static const int dl = si::env::i32("PF_QSA_ATTN_LAYER", 0);
                if (n_tok == 1 && attn_idx == dl) {
                    std::vector<float> h((size_t)n_embd);
                    sycl::queue & qd = dev_queue(dev);
                    qd.memcpy(h.data(), b.block, h.size() * sizeof(float));
                    qd.wait();
                    char path[1024];
                    snprintf(path, sizeof(path), "%s.wo.%d.%d.bin", qsa_attn_dump, attn_idx, inf->pos[0]);
                    if (FILE * fp = fopen(path, "wb")) {
                        fwrite(h.data(), sizeof(float), h.size(), fp);
                        fclose(fp);
                    }
                }
            }
            attn_idx++;
        }
        seg_mark(3, dev); // token mixer: GDN (qkv/conv/gdn/out) or attn (qkv/rope/attn/wo)
        dbg_stats("block_attn", dev, b.block, (size_t)n_tok * n_embd, 0);
        const hc_wt & Hffn = q4_layer(L).hc_ffn;
        bool ffn_xn_ready = false;
        bool ffn_nox_ready = false;
        bool ffn_inj_ready = false;
        hc_combine(dev, inj1, ph_ha, (!is_cpu(dev) && fuse_hcn) ? Hffn.norm : nullptr, &ffn_xn_ready, &Hffn.down,
                   &ffn_nox_ready, hc_nox_ok(dev, Hffn, hc_inj_f32_f), hc_inj_f32_t_f, &ffn_inj_ready);
        seg_mark(4, dev); // HC combine (attention residual)
        dbg_stats("hc_combine1", dev, b.res, (size_t)n_tok * hc_dim, hc);

        // ---- FFN: routed bank + shared expert on the host ------------------
        const double tm0 = q4time ? now_ms() : 0.0;
        float * inj2 = nullptr;
        hc_mix(dev, Hffn, inj2, ph_hf, ffn_xn_ready, ffn_nox_ready, hc_inj_f32_f,
               b.hc_down_sc_t.size() > (size_t)il * 2 + 1 ? b.hc_down_sc_t[(size_t)il * 2 + 1] : nullptr,
               il * 2 + 1, ffn_inj_ready);
        seg_mark(5, dev); // HC ffn norm/down/up/inject/mix
        dbg_stats("hc_mixed_ffn", dev, b.mixed, (size_t)n_tok * n_embd, 0);
        const double tc0 = q4time ? now_ms() : 0.0;
        const int k = hp.n_expert_used;
        const qwen4exp_state::q4_bank_t * bank = nullptr;
        // PF_Q4_BANK_Q5K: the same gate as q4_alloc_banks(), so a bank that
        // exists is always used and a layer without one always falls through
        // to the host path.  Read once per process (the env cannot change).
        static const bool bank_q5k_fwd = si::env::i32("PF_Q4_BANK_Q5K", mp_ && mp_->policy.bank_q5k ? 1 : 0) != 0;
        // Keep this predicate in step with q4_alloc_banks()'s `bankable`: a
        // layer the allocator banked must be reachable here, and vice versa.
        // Qwen4-35B-A3B adds IQ4_XS(23)/Q4_K(12) gate-up with Q5_K/Q6_K/IQ4_XS
        // down, and Q5_K(13) gate-up with Q6_K down.  Q5_K gate-up is opt-in
        // (PF_Q4_BANK_Q5K); it used to be decode-only, but on this file a
        // prefill that does not bank it runs the host expert path for those
        // layers - 512 tokens of CPU MoE, ~250 ms/token - which dwarfs the 6 %
        // prefill regression that gated it on the older model.  Bank it in both
        // modes.
        auto down_bankable_fwd = [](uint32_t t) { return t == 7 || t == 8 || t == 13 || t == 14 || t == 23; };
        const uint32_t gt_ = L.moe.gate_exps.type, ut_ = L.moe.up_exps.type;
        const bool gate_ok =
            (gt_ == ut_ && (gt_ == 12 || gt_ == 23) && down_bankable_fwd(L.moe.down_exps.type))
            || (bank_q5k_fwd && gt_ == 13 && ut_ == 13 && down_bankable_fwd(L.moe.down_exps.type))
            || (gt_ == 42 && ut_ == 42 && L.moe.down_exps.type == 42);
        if (!is_cpu(dev) && il < (int)q4x_.q4_bank_layer_.size() && q4x_.q4_bank_layer_[(size_t)il].g
            && (!q4x_.q4_hot_ || q4x_.q4_hot_ready_) && gate_ok) {
            bank = &q4x_.q4_bank_layer_[(size_t)il];
        }
        if (bank) {
            // Whole layer resident: router, CSR, both expert GEMMs and the
            // reduction all run on the card; the mixed/ids/wts round trip is gone.
            moe_act & A = moe_as_[(size_t)dev];
            sycl::queue & qd = DQ(dev);
            const int np = n_tok * k;
            // PF_Q4_CPU_MISS: Strata's CUDA "kind = -1" expert split, for the
            // decode.  The calibrated resident set stays in the bank and is
            // computed by the grouped dp4a kernels; a non-resident pair is NOT
            // uploaded - the host computes it from the pinned source into a
            // pinned row buffer, enqueues that row into A.acc (ordered before
            // the reduction) and returns.  The GPU's resident chain is
            // submitted first so the host arithmetic runs under it.  The
            // resident set is deliberately not churned by the LRU here, so no
            // miss is uploaded.  Measured: this loses (the frozen set misses
            // 3.2x more and a host miss is not cheaper than the H2D), see
            // AGENTS.md and docs/design/18-qwen4exp.md §6.1 - the flag is a
            // probe, not a recommendation.
            static const int cmiss_mode = si::env::i32("PF_Q4_CPU_MISS", 0);
            static const int cmiss_layer = si::env::i32("PF_Q4_CPU_MISS_LAYER", -1);
            // A short prompt leaves the bank calibrated on the *prefill's*
            // routing, which is a poor predictor of the decode's (18.2% top-10
            // overlap measured).  The warm-up keeps the LRU admitting for the
            // first N decode steps - the same cost the baseline pays - and
            // freezes the set it reached; the last-32 cells then compare two
            // steady states.  Send 0 to freeze the post-prefill set instead.
            static const int cmiss_warm = si::env::i32("PF_Q4_CPU_MISS_WARM", 16);
            const bool cmiss = cmiss_mode != 0 && mode == 0 && n_tok == 1 && q4x_.q4_hot_ && q4x_.q4_hot_ready_
                               && (int)q4x_.q4_dec_step_ > cmiss_warm && (cmiss_layer < 0 || cmiss_layer == il);
            static const bool cmiss_time_flag = si::env::flag("PF_Q4_CPU_MISS_TIME");
            const bool cmiss_time = cmiss && cmiss_time_flag;
            std::vector<int> cmiss_pr; // pair indices the host computes
            int cmiss_tail = 0;        // of the misses, the tail-skipped ones
            double t_cmiss_submit = 0.0, t_cmiss_host = 0.0;
            // The router writes its ids straight into the pinned host buffer
            // the LRU reads, instead of a device buffer plus a D2H memcpy per
            // layer.  The memcpy is a queue round trip (a 40-byte copy pays the
            // whole enqueue -> device -> completion latency) and the host needs
            // the ids before it can do anything else in the layer, so removing
            // it removes one command from the critical path.  The values and
            // every consumer are unchanged: the CSR kernels and the reduce read
            // the same ids from host USM, which is device-accessible because
            // all GPU partitions share the context.  PF_Q4_IDS_HOST=0 restores
            // the device buffer + copy: measured 166.3 vs 169.3 ms/token over
            // two alternating pairs on the 64-token TCP prompt (164.4 vs 165.4
            // on a 48-token one), with byte-identical output.  PF_Q4_ROUTIME
            // prices the two halves against a drained queue: router 13.0 and
            // copy 6.2 ms/token, i.e. most of what the HOT_TIME `ids` column
            // shows is the router itself, not the copy.
            static const bool ids_host = si::env::i32("PF_Q4_IDS_HOST", 1) != 0;
            // A full-residency prefill layer has no host reader for the ids:
            // keep them in the device buffer the CSR/quant kernel consumes
            // instead of round-tripping through host USM (measured ~0.5 ms per
            // 992-token chunk).  Every host-routing path keeps the host buffer.
            static const bool pref_dev_ids = si::env::i32("PF_Q4_PREF_DEV_IDS", 1) != 0;
            const bool layer_full_ids = (size_t)il < q4x_.q4_full_.size() && q4x_.q4_full_[(size_t)il];
            const bool host_ids_needed = !pref_dev_ids || mode == 0 || !layer_full_ids || host_router_flag
                                         || q4x_.q4_verify_on_ || hist_on || hot_cal || ffcmp_on || cmiss;
            const bool ids_host_eff = ids_host && host_ids_needed;
            int32_t * ids_out = ids_host_eff ? q4x_.q4_moe_ids_ : A.ids;
            const bool htt = htt_flag;
            double thl = htt ? now_ms() : 0.0;
            const double th0 = thl;
            const double q4_up_wait_snap = q4x_.q4_up_wait_ms_;
            int upmiss = 0;
            size_t upbytes = 0;
            // The down plane is not read until after gate_up + quant_h, so it is
            // issued last and waited for late: its ~1.2 MB rides the copy queue
            // underneath the gate/up GEMM instead of in front of it.
            // PF_Q4_DOWN_PREF=0 restores the single-wait order.
            static const bool down_pref = si::env::i32("PF_Q4_DOWN_PREF", 1) != 0;
            sycl::event pre_ev;
            sycl::event d_ev;
            bool have_pre = false, have_d = false;
            if (htt && mode == 0) {
                // Drain the attention/GDN work enqueued before this section so
                // the per-stage numbers below are this layer's FFN and not the
                // token mixer's queue behind it.  Diagnostic only.
                qd.wait();
                si::logf("[q4hot] il=%d pre=%.1f", il, now_ms() - thl);
                thl = now_ms();
            }
            double ts0 = 0.0;
            // PF_Q4_ROUTIME: split the router kernel from the ids D2H.  Both
            // halves are timed with a drain, so the numbers are host-observed
            // latencies, not pure device time - diagnostic only.
            static const bool q4rt = si::env::flag("PF_Q4_ROUTIME");
            double trt = 0.0;
            if (q4rt) {
                qd.wait();
                trt = now_ms();
            }
            static const bool pf_tail_env = si::env::i32("PF_Q4_PF_TAIL", 1) != 0;
            bool pf_tail_ok = false;
            if (pf_tail_env && mode != 0 && n_tok >= 16 && n_tok <= kMaxB * kMaxT && !q4x_.q4_verify_on_
                && !abl_nosh && !abl_noexp && !is_cpu(dev) && !no_shgpu_flag && !host_router_flag
                && si::env::i32("PF_MOE_ROUTER", 1) != 0 && (n_embd % 32) == 0 && A.acc && A.sh && A.shout && A.wts
                && L.ffn_gate.data && L.ffn_up.data && L.ffn_down.data
                && wptr(dev, L.moe.gate_inp_shexp) != nullptr) {
                int reb = si::env::i32("PF_MOE_ROUTER_EB", 0);
                if (reb <= 0) {
                    reb = 8;
                }
                if (reb > hp.n_expert) {
                    reb = hp.n_expert;
                }
                while (reb > 1 && (hp.n_expert % reb) != 0) {
                    reb >>= 1;
                }
                if (reb >= 4 && (hp.n_expert % reb) == 0) {
                    dnnl_gemm * Dsh = dnnl_for(dev);
                    pf_tail_ok = Dsh && Dsh->has_weight(L.ffn_gate.data) && Dsh->has_weight(L.ffn_up.data)
                                 && Dsh->has_weight(L.ffn_down.data);
                }
            }
            bool router_fused = false;
            bool quant_done = false;
            bool sgate_ready = false;
            bool down_tail_fused = false;
            bool sh_gateup_done = false;
            bool sh_down_done = false;
            if (host_router_flag) {
                to_host(dev, q4x_.q4_host_mix_, b.mixed, (size_t)n_tok * n_embd * sizeof(float));
                cpu_moe_route(q4x_.q4_host_mix_, n_embd, L.moe.gate_inp, L.moe.gate_inp_type, n_tok, n_embd, hp.n_expert, k,
                              q4x_.q4_moe_logits_, q4x_.q4_moe_ids_, q4x_.q4_moe_wts_, true);
                qd.memcpy(A.ids, q4x_.q4_moe_ids_, (size_t)np * sizeof(int32_t));
                qd.memcpy(A.wts, q4x_.q4_moe_wts_, (size_t)np * sizeof(float)).wait();
            } else {
                const void * sgw = (fuse_ffn && mode == 0 && n_tok == 1 && !abl_nosh)
                                           ? wptr(dev, L.moe.gate_inp_shexp)
                                           : (pf_tail_ok ? wptr(dev, L.moe.gate_inp_shexp) : nullptr);
                // Shared expert gate+up can ride as extra work-groups in the
                // router's decode softmax/top-k+CSR launch (PF_Q4_SHROUTER).
                // Only arm it under exactly the same conditions the separate
                // shared_gemms path would accept; shared_done reports whether
                // the decode-fused branch actually consumed it.
                bool want_rsh = false;
                bool want_rd = false;
                const int8_t * rsh_wg = nullptr, * rsh_wu = nullptr;
                const int8_t * rsh_dw8 = nullptr;
                const uint16_t * rsh_wgsc = nullptr, * rsh_wusc = nullptr, * rsh_dwsc = nullptr;
                if (shrou_c && shfuse && mode == 0 && n_tok == 1 && !abl_nosh
                    && !no_shgpu_flag && shover_flag && !i8_nogemv_c && !is_cpu(dev) && fuse_rtq
                    && !host_router_flag && hp.n_ff > 0 && (n_embd % 32) == 0) {
                    dnnl_gemm * RD = dnnl_for(dev);
                    const bool rplain =
                            RD && !RD->has_weight_w4(L.ffn_gate.data) && !RD->has_weight_k5(L.ffn_gate.data)
                            && !RD->has_weight_cb4(L.ffn_gate.data) && !RD->has_weight_w4(L.ffn_up.data)
                            && !RD->has_weight_k5(L.ffn_up.data) && !RD->has_weight_cb4(L.ffn_up.data)
                            && !RD->has_weight_w4(L.ffn_down.data) && !RD->has_weight_k5(L.ffn_down.data)
                            && !RD->has_weight_cb4(L.ffn_down.data);
                    if (rplain && RD->has_weight(L.ffn_gate.data) && RD->has_weight(L.ffn_up.data)
                        && RD->has_weight(L.ffn_down.data)) {
                        int gK = 0, gN = 0, uK = 0, uN = 0;
                        if (RD->weight_i8_group_planes(dense_weight_key(dev, L.ffn_gate), &rsh_wg, &rsh_wgsc,
                                                       &gK, &gN)
                            && RD->weight_i8_group_planes(dense_weight_key(dev, L.ffn_up), &rsh_wu, &rsh_wusc,
                                                          &uK, &uN)
                            && gK == n_embd && uK == n_embd && gN == hp.n_ff && uN == hp.n_ff && rsh_wg
                            && rsh_wu && rsh_wgsc && rsh_wusc) {
                            want_rsh = true;
                            int dK = 0, dN = 0;
                            if (RD->weight_i8_group_planes(L.ffn_down.data, &rsh_dw8, &rsh_dwsc, &dK, &dN)
                                && dK == hp.n_ff && dN == n_embd && rsh_dw8 && rsh_dwsc) {
                                want_rd = true;
                            }
                        }
                    }
                }
                bool pre_router_logits = false;
                if (!host_router_flag && mode != 0 && n_tok >= 16 && L.moe.gate_inp_type == GGML_TYPE_F32
                    && !q4x_.q4_verify_on_ && !is_cpu(dev)
                    && si::env::i32("PF_MOE_ROUTER_F32DNNL", 1) != 0
                    && si::env::str("PF_MOE_RT_CHK") == nullptr
                    && si::env::str("PF_MOE_RT_OLD") == nullptr) {
                    dnnl_gemm * DR = dnnl_for(dev);
                    if (DR) {
                        pre_router_logits = DR->gemm_f32_router(b.mixed, wptr(dev, L.moe.gate_inp), n_tok, n_embd,
                                                                hp.n_expert, A.logits);
                    }
                }
                if (fuse_rtq) {
                    router_fused = moe_router_launch(
                            qd, wptr(dev, L.moe.gate_inp), L.moe.gate_inp_type, b.mixed, n_embd, n_tok, n_embd,
                            hp.n_expert, k, A.logits, ids_out, A.wts, b.mixed, n_embd, A.xq, A.asa, A.xs, A.off,
                            A.cur, A.active, A.nact, A.pair, np, sgw, L.moe.gate_inp_shexp_type, b.lo, A.pos,
                            want_rsh ? rsh_wg : nullptr, want_rsh ? rsh_wgsc : nullptr,
                            want_rsh ? rsh_wu : nullptr, want_rsh ? rsh_wusc : nullptr,
                            want_rsh ? A.sh : nullptr, want_rsh ? hp.n_ff : 0, want_rsh ? n_embd : 0,
                            &sh_gateup_done, want_rd ? rsh_dw8 : nullptr, want_rd ? rsh_dwsc : nullptr,
                            want_rd ? A.shout : nullptr, want_rd ? A.sh : nullptr,
                            want_rd ? (A.sh + hp.n_ff) : nullptr, want_rd ? n_embd : 0, want_rd ? hp.n_ff : 0,
                            &sh_down_done, pre_router_logits);
                    // The verify's multi-token logits GEMV quantizes all token
                    // rows in the same launch (PF_Q4_VERIFY_RTQ, default on):
                    // skip the separate moe_actq_launch.  A decode keeps the
                    // original rule (router_fused means its row was quantized).
                    quant_done = (n_tok == 1)
                                         ? router_fused
                                         : (n_tok > 1 && n_tok < 16 && A.xq && A.asa && A.xs &&
                                            si::env::i32("PF_Q4_VERIFY_RTQ", 1) != 0);
                } else {
                    moe_router_launch(qd, wptr(dev, L.moe.gate_inp), L.moe.gate_inp_type, b.mixed, n_embd, n_tok,
                                      n_embd, hp.n_expert, k, A.logits, ids_out, A.wts, nullptr, 0, nullptr, nullptr,
                                      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, sgw,
                                      L.moe.gate_inp_shexp_type, b.lo);
                }
                if (pre_router_logits && sgw != nullptr) {
                    bool gate_done = false;
                    if (L.moe.gate_inp_shexp_type == GGML_TYPE_F32) {
                        dnnl_gemm * DR = dnnl_for(dev);
                        gate_done = DR && DR->gemm_f32_router(b.mixed, wptr(dev, L.moe.gate_inp_shexp), n_tok,
                                                              n_embd, 1, b.lo);
                    }
                    if (!gate_done) {
                        moe_shared_gate_dot_launch(qd, sgw, L.moe.gate_inp_shexp_type, b.mixed, n_embd, n_tok,
                                                   n_embd, b.lo);
                    }
                }
                sgate_ready = sgw != nullptr;
            }
            seg_mark(6, dev); // router (softmax+top-k)
            if (q4rt) {
                const double ts = now_ms();
                qd.wait();
                const double t = now_ms();
                si::logf("[q4rt] il=%d router=%.3f sub=%.3f drain=%.3f", il, t - trt, ts - trt, t - ts);
                trt = t;
            }
            const bool layer_full_h = (size_t)il < q4x_.q4_full_.size() && q4x_.q4_full_[(size_t)il];
            if (hist_on || hot_cal || (q4x_.q4_hot_ && mode != 0 && !layer_full_h)) {
                if (!host_router_flag) {
                    if (ids_host) {
                        // The ids are written straight to host USM; the queue
                        // wait is the fence the D2H copy used to provide.
                        qd.wait();
                    } else {
                        qd.memcpy(q4x_.q4_moe_ids_, A.ids, (size_t)np * sizeof(int32_t)).wait();
                    }
                }
                if (hist_on) {
                    hist_add(il);
                }
                cal_add(il);
            }
            // A prefill chunk can select more distinct experts than the bank
            // has slots (a 64-token chunk selects 155-212 in some layers
            // against the all-GPU bank's 124).  One pass with an LRU cannot
            // represent that: evicting an ACTIVE expert sets its slot to -1
            // and the grouped kernels skip it, so its pairs were silently
            // dropped (the 23.2 s prefill was wrong).  The fix keeps the slot
            // map, the uploads and both GEMMs identical but runs the layer's
            // active set in batches of at most R.  Each pair's expert is in
            // exactly one batch, so every pair is still computed once and the
            // arithmetic is unchanged.  PF_Q4_PF_ONEPASS=1 restores the old
            // single pass for the A/B (it drops pairs when act > R).
            if (sup_pre) {
                // PF_Q4_PF_SUPER pre-FFN phase: everything through the router
                // and hc_mix FFN has run for this sub-batch.  Persist the FFN
                // input, router ids/weights, HC inject vector and the pre-FFN
                // residual into the super-chunk staging and leave this forward
                // (the driver runs the expert-major phase after all sub-batches).
                sycl::queue & qd0 = DQ(dev);
                if (!ids_host_eff) {
                    qd0.memcpy(q4x_.q4_moe_ids_, A.ids, (size_t)np * sizeof(int32_t));
                }
                qd0.wait();
                const int sub = q4x_.q4_super_sub_;
                const int soff = q4x_.q4_super_off_[(size_t)sub];
                auto & sd = q4x_.q4_super_[(size_t)dev];
                std::memcpy(q4x_.q4_super_ids_ + (size_t)soff * (size_t)k, q4x_.q4_moe_ids_,
                            (size_t)n_tok * (size_t)k * sizeof(int32_t));
                qd0.memcpy(sd.mixed + (size_t)soff * (size_t)n_embd, b.mixed,
                           (size_t)n_tok * (size_t)n_embd * sizeof(float));
                qd0.memcpy(sd.wts + (size_t)soff * (size_t)k, A.wts, (size_t)np * sizeof(float));
                qd0.memcpy(sd.inj + (size_t)soff * (size_t)hc, b.inj, (size_t)n_tok * (size_t)hc * sizeof(float));
                qd0.memcpy(sd.res + (size_t)soff * (size_t)hc_dim, b.res,
                           (size_t)n_tok * (size_t)hc_dim * sizeof(float));
                // Reuse the routed-output buffer for the precomputed shared
                // gate pre-activations (only used in the sacc path, where the
                // routed buffer is otherwise idle until the fused reduce).
                qd0.memcpy(sd.routed + (size_t)soff, b.lo, (size_t)n_tok * sizeof(float));
                if (si::env::flag("PF_Q4_SDBG")) {
                    std::vector<float> hlo((size_t)n_tok);
                    qd0.memcpy(hlo.data(), b.lo, (size_t)n_tok * sizeof(float)).wait();
                    si::logf("[q4s] L%-2d sub=%d lo=%.6g %.6g %.6g\n", q4_il, sub, hlo[0], n_tok > 1 ? hlo[1] : 0.f,
                            n_tok > 2 ? hlo[2] : 0.f);
                }
                break;
            }
            int32_t * sm = nullptr;
            // A full-residency layer holds every expert in a static identity
            // map (bank->sm), so both host LRU blocks below are skipped for it:
            // no router-ids D2H, no per-chunk expert re-upload.  Applies to
            // prefill and decode alike.
            const bool layer_full = (size_t)il < q4x_.q4_full_.size() && q4x_.q4_full_[(size_t)il];
            std::vector<int> act;
            // The two-pass schedule: a flat list of (expert, slot, copy) batch
            // entries with batch boundaries.  Built from the layer's routing
            // and the bank's current residency.
            std::vector<int> pf_e;
            std::vector<int32_t> pf_slot;
            std::vector<char> pf_copy;
            std::vector<int> pf_bstart;
            std::vector<int> pf_bset; // 0/1 = workspace set for the reuse fence, -1 = kept/final
            bool two_pass = false;
            // PF_Q4_TAIL_SKIP / --q4-tail-skip (Strata's CUDA path) - an
            // expert that every token routes at rank >= T is not admitted when
            // it is a miss.  It is declared here because both the two-pass
            // schedule and the single-pass decode need it; rank_min is filled
            // after the ids are available.
            // Resolved once by the engine constructor (CLI > env > 0); the
            // default 0 keeps the exact expert set.  1..9 are meaningful.
            const int tail_skip = q4x_.q4_tail_skip_;
            std::vector<int> rank_min;
            if (q4x_.q4_hot_ && q4x_.q4_hot_ready_ && !layer_full) {
                // All-GPU LRU: every expert the step selects is uploaded into a
                // slot before the kernels run, so resident and newly uploaded
                // experts use the same arithmetic and the next step's routing
                // does not depend on where an expert happened to live.
                const double ti0 = htt ? now_ms() : 0.0;
                if (cmiss) {
                    // The host needs this token's mixed activation for its
                    // miss pairs.  Enqueue the 10 KB D2H BEFORE the ids wait so
                    // the existing drain covers it; putting it after the
                    // resident GEMMs would make it wait for them on the
                    // in-order queue, which is exactly the overlap this split
                    // exists for.
                    qd.memcpy(q4x_.q4_host_mix_, b.mixed, (size_t)n_embd * sizeof(float));
                }
                if (ids_host) {
                    // The ids are already in this buffer: wait for the router
                    // itself rather than for a copy queued behind it.
                    qd.wait();
                } else {
                    qd.memcpy(q4x_.q4_moe_ids_, A.ids, (size_t)np * sizeof(int32_t)).wait();
                }
                if (q4rt) {
                    si::logf(" copy=%.3f\n", now_ms() - trt);
                }
                if (htt) {
                    const double t = now_ms();
                    si::logf(" ids=%.1f", t - ti0);
                    thl = t;
                }
                const int E = hp.n_expert;
                const int R = bank->r > 0 ? bank->r : q4x_.q4_hot_r_;
                sm = &q4x_.q4_sm_host_[(size_t)il * (size_t)E];
                std::vector<char> seen((size_t)E, 0);
                const int k_used = hp.n_expert_used;
                // Resident experts still run; a skipped pair keeps sm[e] = -1,
                // so the grouped kernels write nothing into A.acc (zeroed
                // before the down) and it contributes zero.
                if (tail_skip > 0) {
                    rank_min.assign((size_t)E, k_used);
                    for (int pr = 0; pr < np; pr++) {
                        const int e = q4x_.q4_moe_ids_[pr];
                        if (e >= 0 && e < E) {
                            const int j = pr % k_used;
                            if (j < rank_min[(size_t)e]) {
                                rank_min[(size_t)e] = j;
                            }
                        }
                    }
                }
                for (int pr = 0; pr < np; pr++) {
                    const int e = q4x_.q4_moe_ids_[pr];
                    if (e >= 0 && e < E && !seen[(size_t)e]) {
                        seen[(size_t)e] = 1;
                        act.push_back(e);
                    }
                }
                if ((int)act.size() > R) {
                    static const bool pf_onepass = si::env::flag("PF_Q4_PF_ONEPASS");
                    if (pf_onepass) {
                        si::logf(
                                "[q4] hot bank: layer %d selects %zu experts against %d slots "
                                "(PF_Q4_PF_ONEPASS=1: pairs whose expert did not fit are dropped)\n",
                                il, act.size(), R);
                    } else {
                        // Schedule, not just a split.  The bank's resident set
                        // is the best predictor of the next chunk's hot set, so
                        // the LAST batch keeps as many resident experts as it
                        // can in their existing slots, and fills the rest with
                        // the most frequently routed newcomers.  Everything
                        // else runs in earlier batches through slots that hold
                        // no kept expert (dead residents and the few resident
                        // experts deliberately given up to keep the workspace
                        // wide enough that this stays a handful of batches).
                        two_pass = true;
                        std::vector<uint32_t> freq((size_t)E, 0);
                        for (int pr = 0; pr < np; pr++) {
                            const int e = q4x_.q4_moe_ids_[pr];
                            if (e >= 0 && e < E) {
                                freq[(size_t)e]++;
                            }
                        }
                        std::vector<int32_t> old_e((size_t)R, -1);
                        for (int e = 0; e < E; e++) {
                            const int s = sm[e];
                            if (s >= 0 && s < R) {
                                old_e[(size_t)s] = e;
                            }
                        }
                        auto by_freq = [&](int a, int b) {
                            return freq[(size_t)a] != freq[(size_t)b] ? freq[(size_t)a] > freq[(size_t)b] : a < b;
                        };
                        std::vector<int> hot, rest;
                        for (int e : act) {
                            const bool resident = sm[e] >= 0 && sm[e] < R;
                            // A slot outside [0,R) cannot be kept (and must not
                            // be handed to a kernel), so treat it as cold.
                            // A tail miss (rank >= T for every token) is not
                            // worth a slot or a copy; it stays sm[e] = -1.
                            if (!resident && tail_skip > 0 && rank_min[(size_t)e] >= tail_skip) {
                                continue;
                            }
                            (resident ? hot : rest).push_back(e);
                        }
                        std::sort(hot.begin(), hot.end(), by_freq);
                        const int h = (int)hot.size();
                        // A minimum workspace keeps the number of rounds
                        // bounded when the bank is nearly all resident; giving
                        // up k residents costs k copies and saves a batch.
                        // The default is the card's measured value; the env is
                        // a -1 sentinel so an explicit 0 still means "the
                        // smallest workspace" (clamped to 1), the way the
                        // plain env read this replaced behaved.
                        static const int wmin_env = si::env::i32("PF_Q4_PF_WMIN", -1);
                        const int wmin_cfg = wmin_env >= 0 ? wmin_env
                                                          : si::dev::for_queue(DQ(dev)).moe.pf_wmin;
                        const int wmin = std::max(1, std::min(R - 1, wmin_cfg));
                        const int k = (R - h < wmin) ? std::min(h, wmin - (R - h)) : 0;
                        const int kept_n = h - k;
                        std::vector<char> keep_e((size_t)E, 0);
                        for (int i = 0; i < kept_n; i++) {
                            keep_e[(size_t)hot[(size_t)i]] = 1;
                        }
                        for (int i = kept_n; i < h; i++) {
                            rest.push_back(hot[(size_t)i]);
                        }
                        std::sort(rest.begin(), rest.end(), by_freq);
                        std::vector<int> ws;
                        for (int s = 0; s < R; s++) {
                            const int e = old_e[(size_t)s];
                            if (e >= 0 && keep_e[(size_t)e]) {
                                continue;
                            }
                            ws.push_back(s);
                        }
                        const int W = (int)ws.size();
                        const int fill_n = std::min((int)rest.size(), R - kept_n);
                        pf_bstart.push_back(0);
                        // Double-buffer the workspace so batch i+1's upload can
                        // run while batch i's expert GEMMs read the bank: the
                        // two halves never alias.  The final fill (the hottest
                        // newcomers) still uses the whole workspace after the
                        // kept batch; its copy waits for the last early batch's
                        // compute, while the kept batch does not use `ws`.
                        const int W2 = std::max(1, W / 2);
                        int set = 0;
                        for (size_t i = (size_t)fill_n; i < rest.size(); i += (size_t)W2) {
                            const size_t j1 = std::min(rest.size(), i + (size_t)W2);
                            const int base = set ? W2 : 0;
                            for (size_t j = i; j < j1; j++) {
                                pf_e.push_back(rest[j]);
                                pf_slot.push_back(ws[(size_t)base + (j - i)]);
                                pf_copy.push_back(1);
                            }
                            pf_bset.push_back(set);
                            set ^= 1;
                            pf_bstart.push_back((int)pf_e.size());
                        }
                        for (int i = 0; i < kept_n; i++) {
                            const int e = hot[(size_t)i];
                            pf_e.push_back(e);
                            pf_slot.push_back(sm[e]);
                            pf_copy.push_back(0);
                        }
                        pf_bset.push_back(-1);
                        for (int i = 0; i < fill_n; i++) {
                            pf_e.push_back(rest[(size_t)i]);
                            pf_slot.push_back(ws[(size_t)i]);
                            pf_copy.push_back(1);
                        }
                        pf_bset.push_back(-1);
                        pf_bstart.push_back((int)pf_e.size());
                        int ncopy = 0;
                        for (char c : pf_copy) {
                            ncopy += c;
                        }
                        pf_layers++;
                        pf_batches += (int)pf_bstart.size() - 1;
                        pf_act += (int)act.size();
                        pf_upb += (size_t)ncopy * (bank->sg + bank->su + bank->sd);
                        if (si::env::flag("PF_Q4_PF_STATS")) {
                            si::logf("[q4pf2] il=%d act=%zu hot=%d kept=%d batches=%zu copies=%d\n", il,
                                    act.size(), h, kept_n, pf_bstart.size() - 1, ncopy);
                        }
                    }
                }
            }
            if (q4x_.q4_hot_ && q4x_.q4_hot_ready_ && !two_pass && !layer_full) {
                // The single-pass LRU is the decode fast path (act <= R) and
                // the A/B path above; everything it uploads is resident when
                // the kernels below run.
                const int E = hp.n_expert;
                const int R = bank->r > 0 ? bank->r : q4x_.q4_hot_r_;
                uint32_t * age = &q4x_.q4_lru_age_[q4x_.q4_r_off_[(size_t)il]];
                float * heat = &q4x_.q4_lru_heat_[q4x_.q4_r_off_[(size_t)il]];
                static const bool use_heat = si::env::flag("PF_Q4_HEAT");
                std::vector<std::pair<int, int>> dpend;
                dpend.reserve((size_t)hp.n_expert_used);
                std::vector<int> slot_e((size_t)R, -1);
                std::vector<char> slot_act((size_t)R, 0);
                for (int e = 0; e < E; e++) {
                    const int sl = sm[e];
                    if (sl >= 0 && sl < R) {
                        slot_e[(size_t)sl] = e;
                    }
                }
                ++q4x_.q4_lru_tick_;
                // Strata decays once per 4 windows.  Here the tick advances
                // once per layer, so four tokens is 4*n_layer ticks; decay
                // every layer's heat at that boundary, not once per layer.
                if (use_heat && il == 0 && (q4x_.q4_lru_tick_ % (4u * (uint32_t)hp.n_layer)) == 0) {
                    for (float & h : q4x_.q4_lru_heat_) {
                        h *= 0.7f;
                    }
                }
                for (int e : act) {
                    const int sl = sm[e];
                    if (sl >= 0 && sl < R) {
                        slot_act[(size_t)sl] = 1;
                        age[(size_t)sl] = q4x_.q4_lru_tick_;
                        if (use_heat) {
                            heat[(size_t)sl] += 1.f;
                        }
                    }
                }
                // Slot selection.  The old loops carried `victim < 0` in their
                // own condition, so they stopped at the FIRST non-active slot
                // instead of the least-recently-used one: slots 0..~10 were the
                // only ones ever reused and every other slot kept the expert it
                // was filled with in the first ~12 decode tokens.  Measured on
                // the 72-token TCP prompt (tokens 33..64): 95 misses/token and
                // 280 MB of uploads before, 58 and 169 MB after, and the wall
                // 179 -> 166 ms/token.  PF_Q4_LRU_OLD restores the old loops for
                // the A/B; it is not an LRU and must stay off.
                static const bool old_lru = si::env::flag("PF_Q4_LRU_OLD"); // A/B only
                auto pick_victim = [&](bool include_active) -> int {
                    if (old_lru) {
                        // The pre-fix behaviour, kept for the A/B: the first
                        // vacant non-active slot, else the first non-active
                        // slot, else slot 0.  This is not an LRU.
                        if (!include_active) {
                            for (int sl = 0; sl < R; sl++) {
                                if (slot_e[(size_t)sl] < 0 && !slot_act[(size_t)sl]) {
                                    return sl;
                                }
                            }
                            for (int sl = 0; sl < R; sl++) {
                                if (!slot_act[(size_t)sl]) {
                                    return sl;
                                }
                            }
                        }
                        return 0;
                    }
                    int vic = -1;
                    for (int sl = 0; sl < R; sl++) {
                        if (!include_active && slot_act[(size_t)sl]) {
                            continue;
                        }
                        if (vic < 0) {
                            vic = sl;
                            continue;
                        }
                        if (use_heat ? heat[(size_t)sl] < heat[(size_t)vic] : age[(size_t)sl] < age[(size_t)vic]) {
                            vic = sl;
                        }
                    }
                    return vic;
                };
                bool changed = false;
                const bool pin = bank->hg && bank->hu && bank->hd;
                const char * gsrc = pin ? (const char *)bank->hg : (const char *)L.moe.gate_exps.data;
                const char * usrc = pin ? (const char *)bank->hu : (const char *)L.moe.up_exps.data;
                const char * dsrc = pin ? (const char *)bank->hd : (const char *)L.moe.down_exps.data;
                const double l_ev0 = htt ? now_ms() : 0.0;
                for (int e : act) {
                    if (sm[e] >= 0) {
                        continue;
                    }
                    if (tail_skip > 0 && rank_min[(size_t)e] >= tail_skip) {
                        continue; // tail miss: no slot, no copy, zero contribution
                    }
                    if (cmiss) {
                        continue; // CPU miss: no slot, no copy, no eviction
                    }
                    int victim = pick_victim(false);
                    if (victim < 0) {
                        victim = pick_victim(true);
                    }
                    if (victim < 0) {
                        break;
                    }
                    if (slot_e[(size_t)victim] >= 0) {
                        sm[slot_e[(size_t)victim]] = -1;
                    }
                    sm[e] = victim;
                    slot_e[(size_t)victim] = e;
                    slot_act[(size_t)victim] = 1;
                    age[(size_t)victim] = q4x_.q4_lru_tick_;
                    if (use_heat) {
                        heat[(size_t)victim] = 1.f;
                    }
                    const size_t rgb = L.moe.gate_exps.plane_bytes, rub = L.moe.up_exps.plane_bytes,
                                 db = bank->sd;
                    // The per-device copy queue, not the compute queue: the
                    // copies then run on the copy engine while the CSR and
                    // activation-quantisation kernels below run on the compute
                    // engine, instead of the in-order compute queue inserting a
                    // serial DMA stage between them and gate_up.  Safe because
                    // the ids wait drained the compute queue first, so the
                    // previous layer's kernels are done and cannot still be
                    // reading the slots this overwrites.
                    if (bank->u4) {
                        upbytes += db; // fused bank holds gate/up; only down uploads
                    } else if (bank->u4_slots) {
                        // On-demand u4: pack raw gate+up into the fused u4 slot
                        // while staging the H2D; only the packed bytes cross PCIe.
                        q4_upload_u4(dev, (char *)bank->g + (size_t)victim * bank->sg,
                                     gsrc + (size_t)e * rgb, usrc + (size_t)e * rub, L.moe.gate_exps.type,
                                     (int)hp.n_embd, (int)hp.n_ff_exp, bank->cb4, true);
                        upbytes += bank->sg + db;
                    } else {
                        q4_upload_async(dev, (char *)bank->g + (size_t)victim * bank->sg,
                                        gsrc + (size_t)e * rgb, bank->sg, pin);
                        q4_upload_async(dev, (char *)bank->u + (size_t)victim * bank->su,
                                        usrc + (size_t)e * rub, bank->su, pin);
                        upbytes += bank->sg + bank->su + db;
                    }
                    dpend.push_back({e, victim});
                    upmiss++;
                    changed = true;
                }
                const double l_ev1 = htt ? now_ms() : 0.0;
                if (cmiss) {
                    // The host's pairs are exactly the selected pairs whose
                    // expert has no slot, minus the tail-skipped ones (they
                    // contribute zero, as they do on the GPU path).
                    cmiss_pr.reserve((size_t)np);
                    for (int pr = 0; pr < np; pr++) {
                        const int e = q4x_.q4_moe_ids_[pr];
                        if (e < 0 || e >= E || sm[e] >= 0) {
                            continue;
                        }
                        if (tail_skip > 0 && rank_min[(size_t)e] >= tail_skip) {
                            cmiss_tail++;
                            continue;
                        }
                        cmiss_pr.push_back(pr);
                    }
                }
                if (changed) {
                    q4_upload_async(dev, bank->sm, sm, (size_t)E * sizeof(int32_t));
                    // q4x_.q4_up_last_ev_/live_ are sized only when the pinned ring
                    // and its copy queue exist (q4_upload_init returns early on
                    // PF_Q4_STAGE=0 / ring 0 / an allocation failure), so this
                    // is guarded exactly like the generic path below.
                    const bool have_q = dev >= 0 && dev < (int)q4x_.q4_up_last_ev_.size()
                                        && (int)q4x_.q4_up_last_live_.size() == (int)q4x_.q4_up_last_ev_.size();
                    const size_t db = bank->sd;
                    if (have_q && down_pref) {
                        // Split wait: everything issued so far (gate, up, slot
                        // map) is waited for before gate_up, and the down plane
                        // is issued after it and waited for only just before
                        // `down`, so its ~1.2 MB rides under the gate/up GEMM.
                        pre_ev = q4x_.q4_up_last_ev_[(size_t)dev];
                        have_pre = true;
                        if (!dpend.empty()) {
                            for (const auto & pr : dpend) {
                                q4_upload_async(dev, (char *)bank->d + (size_t)pr.second * db,
                                                dsrc + (size_t)pr.first * db, db, pin);
                            }
                            d_ev = q4x_.q4_up_last_ev_[(size_t)dev];
                            have_d = true;
                        }
                        // The waits are taken explicitly below; do not let the
                        // generic last-event path wait a second time.
                        q4x_.q4_up_last_live_[(size_t)dev] = 0;
                    } else if (have_q) {
                        // PF_Q4_DOWN_PREF=0: same copy queue, one wait for all
                        // three planes (the generic last-event path below).
                        for (const auto & pr : dpend) {
                            q4_upload_async(dev, (char *)bank->d + (size_t)pr.second * db, dsrc + (size_t)pr.first * db,
                                            db, pin);
                        }
                    } else {
                        // No pinned ring / copy queue (PF_Q4_STAGE=0, a profile
                        // with moe.upload_ring 0, or a failed allocation): the
                        // down plane still has to be uploaded, and here it goes
                        // on the in-order compute queue, which orders it for us.
                        for (const auto & pr : dpend) {
                            q4_upload(dev, (char *)bank->d + (size_t)pr.second * db, dsrc + (size_t)pr.first * db, db,
                                      pin);
                        }
                    }
                    static const bool updma = si::env::flag("PF_Q4_UPDMA");
                    if (updma) {
                        // Diagnostic: these copies are the only work between the
                        // ids wait and the layer's first GEMM, and the queue is
                        // in order, so this drain is the H2D time those GEMMs
                        // would have stalled on.  It removes the host's
                        // run-ahead, so this is an attribution run, not a cell.
                        // The copies ride the per-device copy queue now, so a
                        // compute-queue drain measures nothing; drain the copy
                        // queue (and drop the pending event) to price the H2D.
                        const auto t0 = std::chrono::steady_clock::now();
                        if (dev >= 0 && dev < (int)q4x_.q4_up_q_.size() && q4x_.q4_up_q_[(size_t)dev]) {
                            q4x_.q4_up_q_[(size_t)dev]->wait();
                        } else {
                            qd.wait();
                        }
                        if (dev >= 0 && dev < (int)q4x_.q4_up_last_live_.size()) {
                            q4x_.q4_up_last_live_[(size_t)dev] = 0;
                        }
                        have_pre = false;
                        have_d = false;
                        q4x_.q4_up_dma_ms_ +=
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    }
                }
                const double l_sm1 = htt ? now_ms() : 0.0;
                if (!q4x_.q4_hotchk_done_ && si::env::flag("PF_Q4_HOTCHK")) {
                    // The bank planes are being written by the copy queue; the
                    // check reads them with a compute-queue copy, which used to
                    // be ordered against them when they rode that queue.  Drain
                    // the copy queue first or the verifier races its subject.
                    if (have_pre) {
                        pre_ev.wait();
                        have_pre = false;
                    }
                    if (have_d) {
                        d_ev.wait();
                        have_d = false;
                    }
                    int bg = 0, bu = 0, bd = 0;
                    std::vector<uint8_t> got(256), want(256);
                    for (int e : act) {
                        const int sl = sm[e];
                        if (sl < 0) {
                            continue;
                        }
                        auto one = [&](int & bad, const char * dst, const char * src, size_t plane) {
                            const size_t off = plane > 256 ? (plane - 256) / 2 : 0;
                            qd.memcpy(got.data(), dst + (size_t)sl * plane + off, 256).wait();
                            std::memcpy(want.data(), src + (size_t)e * plane + off, 256);
                            for (int i = 0; i < 256; i++) {
                                bad += got[(size_t)i] != want[(size_t)i];
                            }
                        };
                        if (!bank->u4 && !bank->u4_slots) {
                            one(bg, (const char *)bank->g, (const char *)L.moe.gate_exps.data, bank->sg);
                            one(bu, (const char *)bank->u, (const char *)L.moe.up_exps.data, bank->su);
                        }
                        // The down source is the pinned plane when it exists:
                        // a repacked layer's device run is the repack, not the
                        // mmap's raw Q5_1 blocks, and the verifier has to
                        // compare against what was uploaded.
                        one(bd, (const char *)bank->d, dsrc, bank->sd);
                    }
                    si::logf("[q4hotchk] il=%d act=%zu bad=%d/%d/%d\n", il, act.size(), bg, bu, bd);
                }
                if (htt) {
                    const double tl = now_ms();
                    qd.wait();
                    const double t = now_ms();
                    si::logf(" lru=%.1f sel=%.2f ev=%.2f sm=%.2f up=%.1f lwait=%.1f miss=%d upmb=%.2f",
                            tl - thl, (tl - thl) - (l_ev1 - l_ev0) - (l_sm1 - l_ev1), l_ev1 - l_ev0, l_sm1 - l_ev1,
                            t - tl, q4x_.q4_up_wait_ms_ - q4_up_wait_snap, upmiss,
                            (double)upbytes / (1024.0 * 1024.0));
                    thl = t;
                }
            }
            static const bool pf_csr_env = si::env::i32("PF_Q4_PF_CSR", 1) != 0;
            const bool pf_csr = pf_csr_env && mode != 0 && !is_cpu(dev);
            static const bool csr_actq_env = si::env::i32("PF_Q4_CSR_ACTQ_FUSE", 1) != 0;
            const bool csr_actq_fuse = csr_actq_env && pf_csr && !router_fused && !quant_done && !two_pass
                                       && mode != 0 && !is_cpu(dev) && n_tok >= 16;
            if ((mode == 0 && n_tok == 1) || q4x_.q4_verify_on_ || pf_csr) {
                if (!router_fused) {
                    if (csr_actq_fuse) {
                        moe_csr_build_actq_launch(qd, ids_out, np, hp.n_expert, A.off, A.cur, A.active, A.nact,
                                                  A.pair, b.mixed, n_embd, n_tok, n_embd, A.xq, A.asa, A.xs);
                        quant_done = true;
                    } else {
                        moe_csr_build_launch(qd, ids_out, np, hp.n_expert, A.off, A.cur, A.active, A.nact, A.pair);
                    }
                }
            } else {
                moe_csr_clear_launch(qd, A.off, A.cur, A.active, A.nact, hp.n_expert);
                moe_csr_count_launch(qd, ids_out, np, A.off);
                moe_csr_prefix_launch(qd, A.off, A.active, A.nact, hp.n_expert);
                moe_csr_scatter_launch(qd, ids_out, A.off, A.cur, A.pair, np);
            }
            // The token-row quantisation and the pair-row one (`quant_h`, for
            // the down) share A.xq/A.asa/A.xs.  One-pass runs them once each in
            // that order; a two-pass layer must redo the token rows before
            // every batch, because the previous batch's down overwrote them.
            auto quant_x = [&]() {
                moe_actq_launch(qd, b.mixed, n_embd, n_tok, n_embd, A.xq, A.asa, A.xs);
            };
            // `active` can never hold more experts than there are pairs: for a
            // decode that is 10, not 512.  The grid is n_act_max * column
            // blocks, so launching n_expert made 502 of 512 workgroups return
            // immediately on every decode step.  The two-pass path knows the
            // exact active count on the host; the one-pass path keeps the
            // decode's shape exactly as it was.
            const int n_act = two_pass ? std::min(hp.n_expert, (int)act.size()) : std::min(hp.n_expert, np);
            // The verify is a 3-4 token chunk.  `mode 2` would select the
            // prefill expert GEMMs (BM-tiled / grouped with a wide padded M),
            // which pay a full tile for 3 real rows.  Run the few real rows
            // through the decode-shaped expert kernels instead (M=1 per
            // (token,expert) pair, np = n*top_k): same weight union, no tile
            // padding.  `dec` otherwise only picks the expert kernels.
            // Resolved once per layer; the dispatch below reads the plan.
            // Batched decode (n_tok >= 20): the prefill-shaped grouped expert
            // path reads each expert's weights once for all of its pairs and
            // beats the per-pair decode kernels at this density (measured N=20
            // +2%, N=24 +5%, N=28 +11%, N=32 +20% aggregate with the KT16 nat
            // dense GEMM; PASSES test_q4_concurrent margins at 32 rows).
            // PF_Q4_DEC_MROW_MIN overrides the row threshold for A/B (0 or 33
            // restores the decode-shaped expert kernels for every batch).
            static const int dec_mrow_min = si::env::i32("PF_Q4_DEC_MROW_MIN", 20);
            const bool dec = ((mode == 0) && !(dec_mrow_min > 0 && n_tok >= dec_mrow_min))
                             || q4x_.q4_verify_on_;
            const q4_moe_plan moe_plan = q4_resolve_moe_plan(dec, L.moe, *bank, qd);
            q4_expert_ctx ectx;
            ectx.q = &qd;
            ectx.il = il;
            ectx.dev = dev;
            ectx.np = np;
            ectx.n_tok = n_tok;
            ectx.k = k;
            ectx.n_act = n_act;
            ectx.n_embd = n_embd;
            ectx.n_ff_exp = hp.n_ff_exp;
            ectx.n_expert = hp.n_expert;
            ectx.bank = bank;
            ectx.moe = &L.moe;
            ectx.mixed = b.mixed;
            ectx.ids_out = ids_out;
            ectx.A.xq = A.xq;
            ectx.A.asa = A.asa;
            ectx.A.xs = A.xs;
            ectx.A.h = A.h;
            ectx.A.gu = A.gu;
            ectx.A.acc = A.acc;
            ectx.A.ids = A.ids;
            ectx.A.off = A.off;
            ectx.A.pair = A.pair;
            ectx.A.active = A.active;
            ectx.A.nact = A.nact;
            ectx.A.csr_xq = A.csr_xq;
            ectx.A.csr_asa = A.csr_asa;
            ectx.A.csr_xs = A.csr_xs;
            ectx.A.csr_corr = A.csr_corr;
            auto quant_h = [&]() {
                moe_actq_launch(qd, A.h, hp.n_ff_exp, np, hp.n_ff_exp, A.xq, A.asa, A.xs);
            };
            // Set when the shared expert's GEMVs were submitted early
            // (PF_Q4_SHOVER).  Declared out here because the gate add that
            // consumes them runs after the routed chain.
            bool sh_pre = false;
            bool sh_dn_deferred = false;
            bool sh_pf_gu_done = false;
            static const bool sh_reuse_env = si::env::i32("PF_Q4_SH_REUSE", 1) != 0;
            if (!two_pass) {
                // PF_Q4_KTIME: the routed gate/up and down KERNELS alone, in
                // device time.  The existing PF_Q4_HOT_TIME `gu`/`dn` columns are
                // host-drained phases: `dn` also contains quant_h, the A.acc
                // memset and the down-plane DMA wait, so it cannot price the
                // kernel.  A barrier pair around each launch is the same method
                // for both projections, and the commands between the barriers
                // are exactly the launcher's kernel(s).  Diagnostic only: the
                // extra barrier and the wait are env-gated.
                // static: env::flag is a getenv, and this is inside the layer loop.
                static const bool ktime = si::env::flag("PF_Q4_KTIME");
                sycl::event kt[4];
                const double tcg0 = cmiss_time ? now_ms() : 0.0;
                if (!quant_done) {
                    quant_x();
                }
                if (htt) {
                    qd.wait();
                    const double t = now_ms();
                    si::logf(" aq=%.1f", t - thl);
                    thl = t;
                }
                // PF_Q4_SHOVER (default on): submit the shared expert's three
                // linears here, before the host blocks on the routed expert's
                // H2D.  The shared expert is dense Q8_0 with its own weights
                // and buffers (b.mixed is read-only, A.sh/A.shout belong to no
                // routed kernel), so it is independent of the expert copies
                // and of the routed GEMMs, and its device work runs under the
                // pre_ev wait.  Only moe_gate_add stays after moe_reduce,
                // because it accumulates into the routed b.block.
                // PF_Q4_SHOVER=0 restores the old order (shared expert after
                // the reduce).  Decode M == 1 only; prefill keeps its order.
                static const bool shover = si::env::i32("PF_Q4_SHOVER", 1) != 0;
                if (shover && mode == 0 && n_tok == 1 && !no_shgpu_flag && !abl_nosh) {
                    const bool allow_defer =
                            fuse_shdn_c && fuse_ffn && !abl_noexp && mode == 0 && n_tok == 1;
                    sh_pre = shared_gemms(dev, L, n_tok, b.mixed, A, shtime ? &sh_evs : nullptr, allow_defer,
                                          &sh_dn_deferred, sh_gateup_done, sh_down_done);
                }
                // Wait for the gate/up (+ slot map) H2D here, not before
                // quant_x: the CSR + activation-quantisation kernels were
                // enqueued on the compute queue while the copy queue was already
                // transferring, so the DMA overlaps them.  The down plane stays
                // in flight across gate_up and is waited for just before `down`.
                if (have_pre) {
                    pre_ev.wait();
                    have_pre = false;
                } else if (dev >= 0 && dev < (int)q4x_.q4_up_last_live_.size() && q4x_.q4_up_last_live_[(size_t)dev]) {
                    q4x_.q4_up_last_ev_[(size_t)dev].wait();
                    q4x_.q4_up_last_live_[(size_t)dev] = 0;
                }
                seg_mark(7, dev); // ids wait + LRU select + expert H2D wait + act-quant
                if (ktime) {
                    kt[0] = qd.ext_oneapi_submit_barrier();
                }
                bool gate_up_quantized = false;
                bool gate_up_in_csr = false;
                if (!abl_noexp) {
                    q4_moe_gate_up(ectx, moe_plan, bank->sm, &gate_up_quantized, &gate_up_in_csr);
                }
                if (gate_up_in_csr) {
                    // PF_Q4_FUSE_GUQ: the fused gate/up/silu/quant kernel wrote
                    // the quantized hidden tile into the CSR activation buffer;
                    // the down projection consumes it there.
                    ectx.A.xq = A.csr_xq;
                    ectx.A.asa = A.csr_asa;
                    ectx.A.xs = A.csr_xs;
                }
                if (ktime) {
                    kt[1] = qd.ext_oneapi_submit_barrier();
                }
                seg_mark(8, dev); // gate/up expert GEMM
                if (htt) {
                    qd.wait();
                    const double t = now_ms();
                    si::logf(" gu=%.1f", t - thl);
                    thl = t;
                }
                if (sh_reuse_env && mode != 0 && n_tok >= 16 && !abl_nosh && !no_shgpu_flag
                    && !q4x_.q4_verify_on_ && !is_cpu(dev) && !gate_up_quantized && !gate_up_in_csr && A.xq
                    && A.asa && A.xs) {
                    if (shared_prefill_gu(dev, L, n_tok, b.mixed, A, A.xq, A.asa, A.xs)) {
                        sh_pf_gu_done = true;
                    }
                }
                static const bool down_f32_env = si::env::i32("PF_Q4_DOWN_F32", 1) != 0;
                const bool down_f32 = down_f32_env && mode != 0 && !dec && !gate_up_quantized
                                      && !gate_up_in_csr && !two_pass && n_tok >= 16 && !abl_noexp && A.h
                                      && A.csr_xq && A.csr_asa && A.csr_xs && !moe_plan.grp_off
                                      && (!moe_plan.u4_down ||
                                          (!moe_plan.cb4_down && si::w4_group() == 32))
                                      && (moe_plan.down_type == 13 || moe_plan.down_type == 14)
                                      && si::dev::profile_flag(qd, "PF_Q4_DPAS_OCL",
                                                               si::dev::for_queue(qd).moe.dpas_ocl != 0);
                ectx.down_from_h = down_f32;
                if (!gate_up_quantized && !down_f32) {
                    quant_h();
                }
                bool try_fuse_down_tail = false;
                if (fuse_ffn && sh_pre && !sh_dn_deferred && !abl_noexp && !abl_nosh && mode == 0 && n_tok == 1 &&
                    sgate_ready && !cmiss && !ffcmp_on && A.acc
                    && dev >= 0 && dev < (int)q4x_.q4_down_tail_.size() && q4x_.q4_down_tail_[(size_t)dev] != 0) {
                    try_fuse_down_tail = true;
                    ectx.fuse_tail = true;
                    ectx.wts = A.wts;
                    ectx.shared = A.shout;
                    ectx.sgate_pre = b.lo;
                    ectx.block_out = b.block;
                    ectx.pos = (router_fused && A.pos) ? A.pos : nullptr;
                }
                static const bool pf_no_acc_zero = si::env::i32("PF_Q4_PF_NO_ACC_MEMSET", 1) != 0;
                const bool acc_all_written = pf_no_acc_zero && mode != 0 && layer_full && tail_skip == 0 && !abl_noexp;
                if (q4x_.q4_hot_ && !try_fuse_down_tail && !acc_all_written) {
                    // Every pair the layer selects is resident by now (the LRU
                    // uploaded it above); zero so a slot skipped for an inactive
                    // expert cannot carry the previous layer's value.
                    qd.memset(A.acc, 0, (size_t)np * (size_t)n_embd * sizeof(float));
                }
                if (have_d) {
                    d_ev.wait();
                    have_d = false;
                }
                if (ktime) {
                    kt[2] = qd.ext_oneapi_submit_barrier();
                }
                if (!abl_noexp) {
                    down_tail_fused = q4_moe_down(ectx, moe_plan, bank->sm);
                }
                if (ktime) {
                    kt[3] = qd.ext_oneapi_submit_barrier();
                    qd.wait();
                    auto kdur = [&](int a, int b) {
                        return (double)(kt[b].get_profiling_info<sycl::info::event_profiling::command_start>() -
                                        kt[a].get_profiling_info<sycl::info::event_profiling::command_end>()) /
                               1.0e6;
                    };
                    si::logf("[q4kt] il=%d dev=%d nact=%d np=%d gtype=%u dtype=%u gu=%.4f dn=%.4f\n", il, dev,
                            n_act, np, (unsigned)L.moe.gate_exps.type, (unsigned)L.moe.down_exps.type, kdur(0, 1),
                            kdur(2, 3));
                }
                seg_mark(9, dev); // down expert GEMM
                t_cmiss_submit = cmiss_time ? now_ms() - tcg0 : 0.0;
                if (cmiss && !cmiss_pr.empty()) {
                    // The resident chain (CSR, quantize, gate/up, quantize,
                    // down) is already submitted; the host now computes the
                    // missing pairs from the pinned source while it runs.  The
                    // contribution is staged in pinned memory and enqueued
                    // into A.acc, which the (not yet launched) reduction
                    // reads - the same rows the grouped kernels wrote for the
                    // residents, once each.
                    const bool pin = bank->hg && bank->hu && bank->hd;
                    cpu_moe CM;
                    CM.gate_exps = {pin ? (const char *)bank->hg : (const char *)L.moe.gate_exps.data,
                                    L.moe.gate_exps.type, L.moe.gate_exps.K, L.moe.gate_exps.N,
                                    pin ? bank->sg : L.moe.gate_exps.plane_bytes};
                    CM.up_exps = {pin ? (const char *)bank->hu : (const char *)L.moe.up_exps.data,
                                  L.moe.up_exps.type, L.moe.up_exps.K, L.moe.up_exps.N,
                                  pin ? bank->su : L.moe.up_exps.plane_bytes};
                    CM.down_exps = {pin ? (const char *)bank->hd : (const char *)L.moe.down_exps.data,
                                    L.moe.down_exps.type, L.moe.down_exps.K, L.moe.down_exps.N,
                                    pin ? bank->sd : L.moe.down_exps.plane_bytes};
                    CM.n_expert = hp.n_expert;
                    CM.n_ff_exp = hp.n_ff_exp;
                    CM.n_embd = n_embd;
                    const qwen4exp_layer & X = q4_layer(L);
                    CM.down_i8 = X.down_i8;
                    CM.down_sc = X.down_sc;
                    CM.down_K = X.down_i8_K;
                    CM.down_N = X.down_i8_N;
                    CM.down_E = X.down_i8_E;
                    // The native down kernel reads `down_raw`; it must be the
                    // pinned plane, not the mmap (that layer's GGUF pages are
                    // released after the bank upload, so a host read would
                    // re-fault every row from disk).
                    CM.down_raw = pin ? (const void *)bank->hd : L.moe.down_exps.data;
                    CM.down_row_bytes = quant_row_bytes(L.moe.down_exps.type, L.moe.down_exps.K);
                    CM.down_type = L.moe.down_exps.type;
                    const double h0 = cmiss_time ? now_ms() : 0.0;
                    std::vector<int32_t> mids(cmiss_pr.size());
                    for (size_t m = 0; m < cmiss_pr.size(); m++) {
                        mids[m] = q4x_.q4_moe_ids_[cmiss_pr[m]];
                    }
                    if (cmiss_mode == 2) {
                        // A/B arm: the f32 dequant+dot per-pair path, for the
                        // quality reference against the int8 host path.
                        cpu_moe_experts(CM, q4x_.q4_host_mix_, n_embd, 1, (int)cmiss_pr.size(), mids.data(), nullptr,
                                        q4x_.q4_miss_acc_, n_embd, true);
                    } else {
                        cpu_moe_experts_i8(CM, q4x_.q4_host_mix_, n_embd, (int)cmiss_pr.size(), mids.data(), q4x_.q4_miss_acc_,
                                           n_embd);
                    }
                    t_cmiss_host = cmiss_time ? now_ms() - h0 : 0.0;
                    for (size_t m = 0; m < cmiss_pr.size(); m++) {
                        const int pr = cmiss_pr[m];
                        // Queued after the resident down and before the
                        // reduction; the source is pinned and is not rewritten
                        // until this layer's queue has drained (the next
                        // layer's ids wait).
                        qd.memcpy(A.acc + (size_t)pr * (size_t)n_embd, q4x_.q4_miss_acc_ + m * (size_t)n_embd,
                                  (size_t)n_embd * sizeof(float));
                    }
                }
                if (cmiss_time) {
                    qd.wait();
                    si::logf(
                            "[q4cm] il=%d np=%d gpu=%d cpu=%zu tail=%d submit=%.3f host=%.3f wall=%.3f\n", il, np,
                            np - (int)cmiss_pr.size() - cmiss_tail, cmiss_pr.size(), cmiss_tail, t_cmiss_submit,
                            t_cmiss_host, now_ms() - tcg0);
                }
                if (htt) {
                    qd.wait();
                    const double t = now_ms();
                    si::logf(" dn=%.1f", t - thl);
                    thl = t;
                }
            } else {
                // Two-pass: the CSR, the token-row activation quantisation and
                // A.acc are shared, and each batch only rewrites the slot map
                // and the slots it owns.  A pair's expert is in exactly one
                // batch, so the down writes each acc row exactly once - zero it
                // once here, not between batches.
                qd.memset(A.acc, 0, (size_t)np * (size_t)n_embd * sizeof(float));
                const int E = hp.n_expert;
                std::vector<int32_t> row((size_t)E, -1);
                // PF_Q4_PF_PIPE=0 restores the old serial copies (the A/B for
                // the copy/compute overlap); the schedule itself stays the
                // same so the two cells compute identical maps.
                static const bool pipe = si::env::i32("PF_Q4_PF_PIPE", 1) != 0;
                sycl::event ev_ws[2];
                bool ev_ws_live[2] = {false, false};
                sycl::event ev_last;
                bool ev_last_live = false;
                int32_t * last_smap = nullptr;
                for (size_t bi = 0; bi + 1 < pf_bstart.size(); bi++) {
                    const int i0 = pf_bstart[bi], i1 = pf_bstart[bi + 1];
                    const int set = bi < pf_bset.size() ? pf_bset[bi] : -1;
                    bool has_copy = false;
                    for (int i = i0; i < i1; i++) {
                        has_copy = has_copy || pf_copy[(size_t)i];
                    }
                    const bool is_last = (bi + 2 == pf_bstart.size());
                    // Reusing a workspace half requires the batch that last
                    // read it to have finished.  The kept/final batch has no
                    // set, but the final fill overwrites the whole workspace,
                    // so it waits for the last early batch; the kept batch does
                    // not touch `ws` and may run under the final upload.
                    if (pipe && set >= 0 && ev_ws_live[set]) {
                        ev_ws[set].wait();
                        ev_ws_live[set] = false;
                    }
                    if (pipe && set < 0 && has_copy && is_last && ev_last_live) {
                        ev_last.wait();
                        ev_last_live = false;
                    }
                    // Only this batch's experts are mapped; every other expert
                    // is -1, which the bank kernels skip without computing it.
                    // The kept residents keep their old slot, so their planes
                    // are already there and are not copied.
                    std::fill(row.begin(), row.end(), -1);
                    for (int i = i0; i < i1; i++) {
                        row[(size_t)pf_e[(size_t)i]] = pf_slot[(size_t)i];
                    }
                    // Alternate the device map so batch i+1's map copy cannot
                    // land on the map batch i's kernels are still reading.
                    int32_t * smap = ((bi & 1) && bank->sm2) ? bank->sm2 : bank->sm;
                    last_smap = smap;
                    const bool pin = bank->hg && bank->hu && bank->hd;
                    const char * gsrc = pin ? (const char *)bank->hg : (const char *)L.moe.gate_exps.data;
                    const char * usrc = pin ? (const char *)bank->hu : (const char *)L.moe.up_exps.data;
                    const char * dsrc = pin ? (const char *)bank->hd : (const char *)L.moe.down_exps.data;
                    const size_t rgb = L.moe.gate_exps.plane_bytes, rub = L.moe.up_exps.plane_bytes,
                                 rdb = L.moe.down_exps.plane_bytes;
                    for (int i = i0; i < i1; i++) {
                        if (!pf_copy[(size_t)i]) {
                            continue;
                        }
                        const int e = pf_e[(size_t)i];
                        const int sl = pf_slot[(size_t)i];
                        auto up = [&](void * dst, const void * src, size_t n) {
                            if (pipe) {
                                q4_upload_async(dev, dst, src, n, pin);
                            } else {
                                q4_upload(dev, dst, src, n, pin);
                            }
                        };
                        if (bank->u4_slots) {
                            q4_upload_u4(dev, (char *)bank->g + (size_t)sl * bank->sg, gsrc + (size_t)e * rgb,
                                         usrc + (size_t)e * rub, L.moe.gate_exps.type, (int)hp.n_embd,
                                         (int)hp.n_ff_exp, bank->cb4, pipe);
                        } else if (!bank->u4) {
                            up((char *)bank->g + (size_t)sl * bank->sg, gsrc + (size_t)e * rgb, bank->sg);
                            up((char *)bank->u + (size_t)sl * bank->su, usrc + (size_t)e * rub, bank->su);
                        }
                        up((char *)bank->d + (size_t)sl * bank->sd, dsrc + (size_t)e * rdb, bank->sd);
                    }
                    std::memcpy(sm, row.data(), (size_t)E * sizeof(int32_t));
                    if (pipe) {
                        q4_upload_async(dev, smap, row.data(), (size_t)E * sizeof(int32_t));
                        if (dev >= 0 && dev < (int)q4x_.q4_up_last_live_.size() && q4x_.q4_up_last_live_[(size_t)dev]) {
                            q4x_.q4_up_last_ev_[(size_t)dev].wait();
                            q4x_.q4_up_last_live_[(size_t)dev] = 0;
                        }
                    } else {
                        q4_upload(dev, smap, row.data(), (size_t)E * sizeof(int32_t));
                    }
                    if (!router_fused) {
                        quant_x();
                    }
                    if (!abl_noexp) {
                        q4_moe_gate_up(ectx, moe_plan, smap);
                    }
                    quant_h();
                    if (!abl_noexp) {
                        q4_moe_down(ectx, moe_plan, smap);
                    }
                    if (pipe && set >= 0) {
                        ev_ws[set] = qd.ext_oneapi_submit_barrier();
                        ev_ws_live[set] = true;
                        ev_last = ev_ws[set];
                        ev_last_live = true;
                    }
                }
                // The one-pass decode uses bank->sm; the last batch may have
                // written the alternate map (the prefetch alternates them).
                // Leave the final map in bank->sm so the next decode's resident
                // experts are read through the map the prefill ended with.
                if (two_pass && last_smap && last_smap != bank->sm) {
                    q4_upload(dev, bank->sm, sm, (size_t)E * sizeof(int32_t));
                }
                if (htt) {
                    qd.wait();
                    const double t = now_ms();
                    si::logf(" 2pass=%.1f act=%zu batches=%zu", t - thl, act.size(), pf_bstart.size() - 1);
                    thl = t;
                }
            }
            // moe_reduce ACCUMULATES (`out +=`), and b.block still holds the
            // residual stream's routed slot from the previous layer: zero it
            // first or every banked layer adds onto the last one (cos 0.27
            // against the host for one layer, garbage for seven).
            const bool fuse_ffn_tail = fuse_ffn && sh_pre && !abl_noexp && !abl_nosh && mode == 0 && n_tok == 1;
            if (!fuse_ffn_tail && !pf_tail_ok) {
                qd.memset(b.block, 0, (size_t)n_tok * n_embd * sizeof(float));
            }
            if (ffcmp_on && ffcmp_layer == il) {
                if (!ids_host) {
                    qd.memcpy(q4x_.q4_moe_ids_, A.ids, (size_t)np * sizeof(int32_t)).wait();
                }
                std::vector<float> gacc((size_t)np * (size_t)n_embd);
                qd.memcpy(gacc.data(), A.acc, gacc.size() * sizeof(float)).wait();
                to_host(dev, q4x_.q4_host_mix_, b.mixed, (size_t)n_tok * n_embd * sizeof(float));
                std::vector<float> xs((size_t)np * (size_t)n_embd);
                for (int pr = 0; pr < np; pr++) {
                    std::memcpy(xs.data() + (size_t)pr * n_embd,
                                q4x_.q4_host_mix_ + (size_t)(pr / k) * n_embd, (size_t)n_embd * sizeof(float));
                }
                std::vector<int32_t> ids(q4x_.q4_moe_ids_, q4x_.q4_moe_ids_ + np);
                cpu_moe CM;
                CM.gate_exps = {(const char *)L.moe.gate_exps.data, L.moe.gate_exps.type, L.moe.gate_exps.K,
                                L.moe.gate_exps.N, L.moe.gate_exps.plane_bytes};
                CM.up_exps = {(const char *)L.moe.up_exps.data, L.moe.up_exps.type, L.moe.up_exps.K, L.moe.up_exps.N,
                              L.moe.up_exps.plane_bytes};
                CM.down_exps = {(const char *)L.moe.down_exps.data, L.moe.down_exps.type, L.moe.down_exps.K,
                                L.moe.down_exps.N, L.moe.down_exps.plane_bytes};
                CM.n_expert = hp.n_expert;
                CM.top_k = 1;
                CM.n_ff_exp = hp.n_ff_exp;
                CM.n_embd = n_embd;
                const qwen4exp_layer & X = q4_layer(L);
                CM.down_i8 = X.down_i8;
                CM.down_sc = X.down_sc;
                CM.down_K = X.down_i8_K;
                CM.down_N = X.down_i8_N;
                CM.down_E = X.down_i8_E;
                if (si::env::flag("PF_Q4_FFCMP_NATIVE") && L.moe.down_exps.type == 7) {
                    CM.down_raw = L.moe.down_exps.data;
                    CM.down_row_bytes = quant_row_bytes(L.moe.down_exps.type, L.moe.down_exps.K);
                    CM.down_type = L.moe.down_exps.type;
                }
                std::vector<float> hacc((size_t)np * (size_t)n_embd);
                cpu_moe_experts(CM, xs.data(), n_embd, np, 1, ids.data(), nullptr, hacc.data(), n_embd, true);
                double dot = 0, na = 0, nb = 0, mx = 0;
                double worst = 1.0;
                int wpr = -1;
                for (int pr = 0; pr < np; pr++) {
                    double d = 0, a = 0, c = 0;
                    for (int r = 0; r < n_embd; r++) {
                        const double g = gacc[(size_t)pr * n_embd + r], h = hacc[(size_t)pr * n_embd + r];
                        d += g * h;
                        a += g * g;
                        c += h * h;
                        mx = std::max(mx, std::fabs(g - h));
                    }
                    dot += d;
                    na += a;
                    nb += c;
                    const double cs = d / (std::sqrt(a * c) + 1e-30);
                    if (cs < worst) {
                        worst = cs;
                        wpr = pr;
                    }
                }
                si::logf("[q4ffcmp] il=%d np=%d cos=%.6f rms=%.4f max=%.4f worst=%.4f pr=%d\n", il, np,
                        dot / (std::sqrt(na * nb) + 1e-30), std::sqrt(na / (nb + 1e-30)), mx, worst, wpr);
                if (si::env::flag("PF_Q4_FFCMP_H")) {
                    std::vector<float> gh((size_t)np * (size_t)hp.n_ff_exp);
                    qd.memcpy(gh.data(), A.h, gh.size() * sizeof(float)).wait();
                    const int F = hp.n_ff_exp;
                    std::vector<float> rowbuf((size_t)L.moe.gate_exps.K);
                    double d2 = 0, a2 = 0, c2 = 0;
                    const int e0 = ids[0];
                    const char * gp = (const char *)L.moe.gate_exps.data + (size_t)e0 * L.moe.gate_exps.plane_bytes;
                    const char * up = (const char *)L.moe.up_exps.data + (size_t)e0 * L.moe.up_exps.plane_bytes;
                    const size_t rg = quant_row_bytes(L.moe.gate_exps.type, L.moe.gate_exps.K);
                    const size_t ru = quant_row_bytes(L.moe.up_exps.type, L.moe.up_exps.K);
                    for (int i = 0; i < F; i++) {
                        dequantize_row(L.moe.gate_exps.type, gp + (size_t)i * rg, rowbuf.data(), L.moe.gate_exps.K);
                        double ag = 0;
                        for (int kk = 0; kk < L.moe.gate_exps.K; kk++) {
                            ag += (double)rowbuf[(size_t)kk] * xs[(size_t)kk];
                        }
                        dequantize_row(L.moe.up_exps.type, up + (size_t)i * ru, rowbuf.data(), L.moe.up_exps.K);
                        double au = 0;
                        for (int kk = 0; kk < L.moe.up_exps.K; kk++) {
                            au += (double)rowbuf[(size_t)kk] * xs[(size_t)kk];
                        }
                        const double hh = (ag / (1.0 + std::exp(-ag))) * au;
                        const double gg = gh[(size_t)i];
                        d2 += gg * hh;
                        a2 += gg * gg;
                        c2 += hh * hh;
                    }
                    si::logf("[q4ffcmp]   h pair0 e=%d cos=%.5f rms=%.4f\n", e0,
                            d2 / (std::sqrt(a2 * c2) + 1e-30), std::sqrt(a2 / (c2 + 1e-30)));
                }
                if (si::env::flag("PF_Q4_FFCMP_MAP")) {
                    for (int pr = 0; pr < std::min(np, 4); pr++) {
                        double best = -2;
                        int bi = -1;
                        for (int q = 0; q < np; q++) {
                            double d = 0, a = 0, c = 0;
                            for (int r = 0; r < n_embd; r++) {
                                const double g = gacc[(size_t)pr * n_embd + r], h = hacc[(size_t)q * n_embd + r];
                                d += g * h;
                                a += g * g;
                                c += h * h;
                            }
                            const double cs = d / (std::sqrt(a * c) + 1e-30);
                            if (cs > best) {
                                best = cs;
                                bi = q;
                            }
                        }
                        si::logf("[q4ffcmp]   pr=%d best=%d cos=%.4f\n", pr, bi, best);
                    }
                }
            }
            seg_mark(10, dev); // (between down and reduce: acc memset / cmiss staging)
            if (!abl_noexp && !fuse_ffn_tail && !pf_tail_ok) {
                moe_reduce_launch(qd, A.acc, A.wts, k, n_tok, n_embd, n_embd, b.block, n_embd);
            }
            seg_mark(11, dev); // reduce
            if (htt) {
                qd.wait();
                const double t = now_ms();
                si::logf(" red=%.1f", t - thl);
                thl = t;
            }
            const double tsh0 = htt ? now_ms() : 0.0;
            // Shared expert: its GEMVs were submitted before the routed H2D
            // wait when PF_Q4_SHOVER is on (sh_pre), so only the gate add -
            // which accumulates into the routed b.block - is left here.
            // Otherwise run the whole block now, as before.  The host fallback
            // needs the routed b.block too and is unchanged.
            bool sh_gpu = false;
            if (fuse_ffn_tail) {
                sh_gpu = true; // reduce+gate in the fused FFN-tail launch below
            } else if (abl_nosh) {
                sh_gpu = true;
            } else if (pf_tail_ok) {
                bool sh_ok = sh_pf_gu_done && shared_prefill_down(dev, L, n_tok, A);
                if (!sh_ok && !no_shgpu_flag) {
                    sh_ok = shared_gemms(dev, L, n_tok, b.mixed, A, shtime ? &sh_evs : nullptr, false, nullptr);
                }
                if (sh_ok) {
                    if (shtime) {
                        const sycl::event ga = qd.ext_oneapi_submit_barrier();
                        moe_reduce_launch(qd, A.acc, A.wts, k, n_tok, n_embd, n_embd, b.block, n_embd,
                                          sgate_ready ? b.lo : nullptr, A.shout, n_embd);
                        sh_evs.push_back({dev, 1, ga, qd.ext_oneapi_submit_barrier()});
                    } else {
                        moe_reduce_launch(qd, A.acc, A.wts, k, n_tok, n_embd, n_embd, b.block, n_embd,
                                          sgate_ready ? b.lo : nullptr, A.shout, n_embd);
                    }
                    sh_gpu = true;
                }
            } else if (sh_pf_gu_done) {
                bool sh_ok = shared_prefill_down(dev, L, n_tok, A);
                if (!sh_ok && !no_shgpu_flag) {
                    sh_ok = shared_gemms(dev, L, n_tok, b.mixed, A, shtime ? &sh_evs : nullptr, false, nullptr);
                }
                if (sh_ok) {
                    if (shtime) {
                        const sycl::event ga = qd.ext_oneapi_submit_barrier();
                        moe_gate_add_launch(qd, wptr(dev, L.moe.gate_inp_shexp), L.moe.gate_inp_shexp_type, b.mixed,
                                            n_embd, n_tok, n_embd, A.shout, n_embd, b.block, n_embd);
                        sh_evs.push_back({dev, 1, ga, qd.ext_oneapi_submit_barrier()});
                    } else {
                        moe_gate_add_launch(qd, wptr(dev, L.moe.gate_inp_shexp), L.moe.gate_inp_shexp_type, b.mixed,
                                            n_embd, n_tok, n_embd, A.shout, n_embd, b.block, n_embd);
                    }
                    sh_gpu = true;
                }
            } else if (sh_pre) {
                if (shtime) {
                    const sycl::event ga = qd.ext_oneapi_submit_barrier();
                    moe_gate_add_launch(qd, wptr(dev, L.moe.gate_inp_shexp), L.moe.gate_inp_shexp_type, b.mixed,
                                        n_embd, n_tok, n_embd, A.shout, n_embd, b.block, n_embd);
                    sh_evs.push_back({dev, 1, ga, qd.ext_oneapi_submit_barrier()});
                } else {
                    moe_gate_add_launch(qd, wptr(dev, L.moe.gate_inp_shexp), L.moe.gate_inp_shexp_type, b.mixed,
                                        n_embd, n_tok, n_embd, A.shout, n_embd, b.block, n_embd);
                }
                sh_gpu = true;
            } else if (!no_shgpu_flag
                       && shared_gemms(dev, L, n_tok, b.mixed, A, shtime ? &sh_evs : nullptr, false, nullptr)) {
                if (shtime) {
                    const sycl::event ga = qd.ext_oneapi_submit_barrier();
                    moe_gate_add_launch(qd, wptr(dev, L.moe.gate_inp_shexp), L.moe.gate_inp_shexp_type, b.mixed,
                                        n_embd, n_tok, n_embd, A.shout, n_embd, b.block, n_embd);
                    sh_evs.push_back({dev, 1, ga, qd.ext_oneapi_submit_barrier()});
                } else {
                    moe_gate_add_launch(qd, wptr(dev, L.moe.gate_inp_shexp), L.moe.gate_inp_shexp_type, b.mixed,
                                        n_embd, n_tok, n_embd, A.shout, n_embd, b.block, n_embd);
                }
                sh_gpu = true;
            }
            if (!sh_gpu) {
                if (pf_tail_ok && !abl_noexp) {
                    qd.memset(b.block, 0, (size_t)n_tok * n_embd * sizeof(float));
                    moe_reduce_launch(qd, A.acc, A.wts, k, n_tok, n_embd, n_embd, b.block, n_embd);
                }
                to_host(dev, q4x_.q4_host_mix_, b.mixed, (size_t)n_tok * n_embd * sizeof(float));
                to_host(dev, q4x_.q4_host_out_, b.block, (size_t)n_tok * n_embd * sizeof(float));
                hgate_up(L.ffn_gate, L.ffn_up, q4x_.q4_host_mix_, n_embd, q4x_.q4_moe_sh_, 2 * hp.n_ff);
                hdown(L.ffn_down, q4x_.q4_moe_sh_, 2 * hp.n_ff, q4x_.q4_moe_shout_, n_embd, true);
                cpu_moe_epilogue(q4x_.q4_host_mix_, n_embd, L.moe.gate_inp_shexp, L.moe.gate_inp_shexp_type, n_tok, n_embd,
                                 q4x_.q4_moe_shout_, n_embd, q4x_.q4_host_out_, n_embd);
                from_host(dev, b.block, q4x_.q4_host_out_, (size_t)n_tok * n_embd * sizeof(float));
            }
            if (htt) {
                qd.wait();
                const double t = now_ms();
                si::logf(" sh=%.1f tot=%.1f\n", t - tsh0, t - th0);
                thl = t;
            }
            if (q4time) {
                t_moe += now_ms() - tm0;
            }
            if (fuse_ffn_tail && !down_tail_fused) {
                bool shdn_fused = false;
                if (fuse_shdn_c && sh_dn_deferred) {
                    dnnl_gemm * D = dnnl_for(dev);
                    const int8_t * dw8 = nullptr;
                    const uint16_t * dwsc = nullptr;
                    int dK = 0, dN = 0;
                    if (D && D->weight_i8_group_planes(L.ffn_down.data, &dw8, &dwsc, &dK, &dN) && dK == hp.n_ff
                        && dN == n_embd && dw8 && dwsc) {
                        q4_moe_reduce_gate_combine_shdn_launch(
                                qd, A.acc, A.wts, k, n_tok, n_embd, wptr(dev, L.moe.gate_inp_shexp),
                                L.moe.gate_inp_shexp_type, b.mixed, n_embd, A.sh, A.sh + hp.n_ff, 2 * hp.n_ff, hp.n_ff,
                                n_embd, dw8, dwsc, nullptr, 0, nullptr, b.block, n_embd,
                                sgate_ready ? b.lo : nullptr);
                        shdn_fused = true;
                    }
                }
                if (!shdn_fused) {
                    if (sh_dn_deferred) {
                        // Should be unreachable (the defer test and this one use
                        // the same store probe); run the down GEMV here rather
                        // than leave A.shout stale.
                        dnnl_gemm * D = dnnl_for(dev);
                        const void * k1[1] = {L.ffn_down.data};
                        const int n1[1] = {n_embd};
                        const float * o1[1] = {A.shout};
                        const float * r1[1] = {nullptr};
                        const float a1[1] = {1.0f};
                        if (D) {
                            D->gemm_i8_quant_group(A.sh, A.sh + hp.n_ff, k1, n1, o1, r1, a1, 1, hp.n_ff);
                        }
                    }
                    q4_moe_reduce_gate_combine_launch(qd, A.acc, A.wts, k, n_tok, n_embd,
                                                      wptr(dev, L.moe.gate_inp_shexp), L.moe.gate_inp_shexp_type,
                                                      b.mixed, n_embd, A.shout, n_embd, nullptr, 0, nullptr, b.block,
                                                      n_embd, sgate_ready ? b.lo : nullptr);
                }
            }
            seg_mark(12, dev); // shared expert (oneDNN M=1 + gate add)
            const hc_wt * next_hc = nullptr;
            if (fuse_hcn && il + 1 < il_end && il + 1 < hp.n_layer && !is_cpu(dev)) {
                const layer_t & LN = m.layers[(size_t)(il + 1)];
                const int ndev = multi ? layer_dev_[(size_t)(il + 1)] : 0;
                const bool ple_next = (il + 1 == q4_hp(hp).ple_layer) && q4_layer(LN).ple.ok()
                                      && !nople_flag;
                if (ndev == dev && !ple_next && q4_layer(LN).hc_attn.ok() && q4_layer(LN).hc_attn.norm) {
                    next_hc = &q4_layer(LN).hc_attn;
                }
            }
            bool next_xn = false;
            bool next_nox = false;
            bool next_inj_ready = false;
            const float * next_inj_f32 =
                    (next_hc && b.hc_inject_f32.size() > (size_t)(il + 1) * 2)
                            ? b.hc_inject_f32[(size_t)(il + 1) * 2]
                            : nullptr;
            const float * next_inj_f32_t =
                    (next_hc && b.hc_inject_f32_t.size() > (size_t)(il + 1) * 2)
                            ? b.hc_inject_f32_t[(size_t)(il + 1) * 2]
                            : nullptr;
            hc_combine(dev, inj2, ph_hf, next_hc ? next_hc->norm : nullptr, &next_xn,
                       next_hc ? &next_hc->down : nullptr, &next_nox,
                       next_hc ? hc_nox_ok(dev, *next_hc, next_inj_f32) : false, next_inj_f32_t, &next_inj_ready);
            carry_xn = next_xn;
            carry_nox = next_nox;
            carry_inj = next_inj_ready;
            seg_mark(13, dev); // HC combine (ffn residual)
            dbg_stats("l_last", dev, b.res, (size_t)n_tok * hc_dim, hc);
            continue;
        }
        if (is_cpu(dev)) {
            to_host(dev, q4x_.q4_host_mix_, b.mixed, (size_t)n_tok * n_embd * sizeof(float));
        } else {
            // The router and its weights live on the device already; running it
            // there avoids streaming 5 MB of router per layer from host RAM.
            if (!b.router_logits) {
                b.router_logits = (float *)dev_alloc_on((int)dev, (size_t)R * hp.n_expert * sizeof(float));
                b.router_ids =
                        (int32_t *)dev_alloc_on((int)dev, (size_t)R * hp.n_expert_used * sizeof(int32_t));
                b.router_wts = (float *)dev_alloc_on((int)dev, (size_t)R * hp.n_expert_used * sizeof(float));
                if (!b.router_logits || !b.router_ids || !b.router_wts) {
                    throw std::runtime_error("qwen4exp: router scratch allocation failed");
                }
            }
            moe_router_launch(DQ(dev), wptr(dev, L.moe.gate_inp), L.moe.gate_inp_type, b.mixed, n_embd, n_tok, n_embd,
                              hp.n_expert, k, b.router_logits, b.router_ids, b.router_wts);
            sycl::queue & qd = DQ(dev);
            if (q4trace) {
                si::logf("[q4] router copies d=%d n=%d\n", dev, n_tok);
            }
            qd.memcpy(q4x_.q4_host_mix_, b.mixed, (size_t)n_tok * n_embd * sizeof(float));
            qd.memcpy(q4x_.q4_moe_ids_, b.router_ids, (size_t)n_tok * k * sizeof(int32_t));
            qd.memcpy(q4x_.q4_moe_wts_, b.router_wts, (size_t)n_tok * k * sizeof(float)).wait();
        }
        if (q4time) { t_cp += now_ms() - tc0; }
        cpu_moe CM;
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
        CM.n_expert = hp.n_expert;
        CM.top_k = k;
        CM.n_ff_exp = hp.n_ff_exp;
        CM.n_embd = n_embd;
        const qwen4exp_layer & X = q4_layer(L);
        CM.down_i8 = X.down_i8;
        CM.down_sc = X.down_sc;
        CM.down_K = X.down_i8_K;
        CM.down_N = X.down_i8_N;
        CM.down_E = X.down_i8_E;
        if (L.moe.down_exps.type == 7 && down_native_flag) {
            CM.down_raw = L.moe.down_exps.data;
            CM.down_row_bytes = quant_row_bytes(L.moe.down_exps.type, L.moe.down_exps.K);
            CM.down_type = L.moe.down_exps.type;
        }
        const double tr0 = q4time ? now_ms() : 0.0;
        if (is_cpu(dev)) {
            cpu_moe_route(q4x_.q4_host_mix_, n_embd, CM.gate_inp, CM.gate_inp_type, n_tok, n_embd, hp.n_expert, k,
                          q4x_.q4_moe_logits_, q4x_.q4_moe_ids_, q4x_.q4_moe_wts_, true);
        }
        if (q4time) { t_route += now_ms() - tr0; }
        hist_add(il);
        cal_add(il);
        if (q4dbg && il == 0 && is_cpu(dev)) {
            for (int t = 0; t < n_tok; t++) {
                int bi[5] = {-1, -1, -1, -1, -1};
                for (int e = 0; e < hp.n_expert; e++) {
                    for (int j = 0; j < 5; j++) {
                        if (bi[j] < 0 || q4x_.q4_moe_logits_[t * hp.n_expert + e] > q4x_.q4_moe_logits_[t * hp.n_expert + bi[j]]) {
                            for (int z = 4; z > j; z--) {
                                bi[z] = bi[z - 1];
                            }
                            bi[j] = e;
                            break;
                        }
                    }
                }
                si::logf("[q4] L0 moe_logits tok%d:", t);
                for (int j = 0; j < 5; j++) {
                    si::logf(" %d(%.4f)", bi[j], q4x_.q4_moe_logits_[t * hp.n_expert + bi[j]]);
                }
                si::logf("\n");
                si::logf("[q4] L0 moe_ids tok%d:", t);
                for (int j = 0; j < k; j++) {
                    si::logf(" %d(%.3f)", q4x_.q4_moe_ids_[t * k + j], q4x_.q4_moe_wts_[t * k + j]);
                }
                si::logf("\n");
            }
        }
        const double te0 = q4time ? now_ms() : 0.0;
        if (!q4x_.q4_moe_acc_) {
            q4x_.q4_moe_acc_ =
                    (float *)sycl::malloc_host((size_t)R * hp.n_expert_used * hp.n_embd * sizeof(float), q);
            if (!q4x_.q4_moe_acc_) {
                throw std::runtime_error("qwen4exp: host MoE accumulator allocation failed");
            }
        }
        cpu_moe_experts(CM, q4x_.q4_host_mix_, n_embd, n_tok, k, q4x_.q4_moe_ids_, nullptr, q4x_.q4_moe_acc_, n_embd, true);
        std::memset(q4x_.q4_host_out_, 0, (size_t)n_tok * n_embd * sizeof(float));
        cpu_moe_reduce(q4x_.q4_moe_acc_, q4x_.q4_moe_wts_, k, n_tok, n_embd, n_embd, q4x_.q4_host_out_, n_embd);
        if (q4time) { t_exp += now_ms() - te0; }
        dbg_stats("moe_routed", dev, q4x_.q4_host_out_, (size_t)n_tok * n_embd, 0);
        const double ts0 = q4time ? now_ms() : 0.0;
        // The shared expert is dense (Q8_0) and oneDNN has its int8 copy on the
        // card.  Running it on the device is M-token amortised; the per-token
        // host GEMV read 3.4 MB/token/layer (5.8 s of a 512-token prefill).
        bool sh_gpu = false;
        if (!is_cpu(dev)) {
            moe_act & A = moe_as_[(size_t)dev];
            if (!no_shgpu_flag
                && shared_gemms(dev, L, n_tok, b.mixed, A, shtime ? &sh_evs : nullptr, false, nullptr)) {
                from_host(dev, b.block, q4x_.q4_host_out_, (size_t)n_tok * n_embd * sizeof(float));
                if (shtime) {
                    const sycl::event ga = DQ(dev).ext_oneapi_submit_barrier();
                    moe_gate_add_launch(DQ(dev), wptr(dev, L.moe.gate_inp_shexp), L.moe.gate_inp_shexp_type,
                                        b.mixed, n_embd, n_tok, n_embd, A.shout, n_embd, b.block, n_embd);
                    sh_evs.push_back({dev, 1, ga, DQ(dev).ext_oneapi_submit_barrier()});
                } else {
                    moe_gate_add_launch(DQ(dev), wptr(dev, L.moe.gate_inp_shexp), L.moe.gate_inp_shexp_type,
                                        b.mixed, n_embd, n_tok, n_embd, A.shout, n_embd, b.block, n_embd);
                }
                sh_gpu = true;
            }
        }
        if (!sh_gpu) {
            // q4x_.q4_host_out_ already holds this layer's routed residual (the
            // host computed it above, unlike the bank path where it lives on
            // the card), and cpu_moe_epilogue accumulates the shared expert
            // into it in place.
            hgate_up(L.ffn_gate, L.ffn_up, q4x_.q4_host_mix_, n_embd, q4x_.q4_moe_sh_, 2 * hp.n_ff);
            dbg_stats("moe_sh_up", dev, q4x_.q4_moe_sh_, (size_t)n_tok * 2 * hp.n_ff, 0);
            hdown(L.ffn_down, q4x_.q4_moe_sh_, 2 * hp.n_ff, q4x_.q4_moe_shout_, n_embd, true);
            dbg_stats("moe_shared", dev, q4x_.q4_moe_shout_, (size_t)n_tok * n_embd, 0);
            cpu_moe_epilogue(q4x_.q4_host_mix_, n_embd, L.moe.gate_inp_shexp, L.moe.gate_inp_shexp_type, n_tok, n_embd,
                             q4x_.q4_moe_shout_, n_embd, q4x_.q4_host_out_, n_embd);
            dbg_stats("moe_epi", dev, q4x_.q4_host_out_, (size_t)n_tok * n_embd, 0);
            from_host(dev, b.block, q4x_.q4_host_out_, (size_t)n_tok * n_embd * sizeof(float));
        }
        if (q4time) { t_shared += now_ms() - ts0; }
        // There used to be an unconditional `from_host(dev, b.block,
        // q4x_.q4_host_out_, ...)` here.  On the `sh_gpu` path that is a
        // host->device copy of a stale scratch buffer over the result
        // moe_gate_add_launch just wrote, i.e. the layer's shared expert was
        // silently discarded on every GPU run (PF_Q4_DUMP=1 showed layer 2's
        // ffn_out bit-identical to its moe_routed).  The `!sh_gpu` branch above
        // already performs its own copy, so the only thing this line ever did
        // correctly was duplicate it.
        dbg_stats("ffn_out", dev, b.block, (size_t)n_tok * n_embd, 0);
        sdbg1("precomb", dev, b.block, (size_t)n_tok * (size_t)n_embd);
        sdbg1("precomb_m", dev, b.mixed, (size_t)n_tok * (size_t)n_embd);
        sdbg1("preres", dev, b.res, (size_t)n_tok * (size_t)hc_dim);
        hc_combine(dev, inj2, ph_hf, nullptr, nullptr);
        dbg_stats("l_last", dev, b.res, (size_t)n_tok * hc_dim, hc);
        sdbg1("postres", dev, b.res, (size_t)n_tok * (size_t)hc_dim);
        if (q4time) {
            t_moe += now_ms() - tm0;
        }
    }

    // Prefix-cache QSA device snapshots: each attention layer enqueued its
    // pool/ring D2H copy into its own pinned buffer during the layer loop.
    // Only the layers in this call's attention range belong to this thread, so
    // the two PP stages never touch each other's pending state.  Wait every
    // pending copy before converting: on a single stage all events are on one
    // in-order queue, and waiting each is needed when a serial forward spans
    // both devices.
    if (q4x_.qsa.on && pc_enabled && !q4x_.qsa.pc_cap.empty()) {
        const int fin_lo = (cap || pp) ? attn_lo : 0;
        const int fin_hi = (cap || pp) ? attn_hi : attn_layers();
        bool any_pending = false;
        for (int a = fin_lo; a < fin_hi && a < (int)q4x_.qsa.pc_cap.size(); a++) {
            qsa_state::pc_cap_t & pc = q4x_.qsa.pc_cap[(size_t)a];
            if (pc.pending) {
                pc.ev.wait();
                any_pending = true;
            }
        }
        if (any_pending) {
            for (int a = fin_lo; a < fin_hi && a < (int)q4x_.qsa.pc_cap.size(); a++) {
                qsa_state::pc_cap_t & pc = q4x_.qsa.pc_cap[(size_t)a];
                if (!pc.pending) {
                    continue;
                }
                if (pc.st >= 0 && (size_t)pc.st < q4x_.q4_pc_qsa_.size()) {
                    qwen4exp_state::q4_pc_qsa_state & stt = q4x_.q4_pc_qsa_[(size_t)pc.st];
                    if (a < (int)stt.pool.size() && a < (int)stt.ring.size()) {
                        const uint16_t * h16 = reinterpret_cast<const uint16_t *>(pc.buf);
                        stt.pool[(size_t)a].resize(pc.npo);
                        for (size_t i = 0; i < pc.npo; i++) {
                            stt.pool[(size_t)a][i] = ggml_half_to_float(h16[i]);
                        }
                        stt.ring[(size_t)a].resize(pc.nr);
                        for (size_t i = 0; i < pc.nr; i++) {
                            stt.ring[(size_t)a][i] = ggml_half_to_float(h16[pc.npo + i]);
                        }
                    }
                }
                pc.pending = false;
            }
        }
    }
    if (hc_pend.pending) {
        // Defensive: a deferred combine that never reached its hc_mix still
        // updates the residual/norm the old path would have written.
        qwen4exp_state::q4_bufs & pb = buf(hc_pend.dev);
        q4_hc_combine_norm_launch(DQ(hc_pend.dev), pb.res, hc_pend.block, hc_pend.inject, hc_pend.norm, pb.xn,
                                  n_tok, n_embd, hc, hp.rms_eps);
        hc_pend.pending = false;
    }
    if (hc_cpend.pending) {
        // Defensive: same for a cooperative deferral that never reached its
        // hc_mix (not expected: deferral only when a next sublayer exists).
        const hc_coop_pending p = hc_cpend;
        hc_cpend.pending = false;
        qwen4exp_state::q4_bufs & pb = buf(p.dev);
        q4_hc_combine_norm_launch(DQ(p.dev), pb.res, p.block, p.inject, p.norm, pb.xn, n_tok, n_embd, hc,
                                  hp.rms_eps);
    }
    if (!pp) {
        q4x_.q4_hotchk_done_ = true;
    }
    if (pf_layers && si::env::flag("PF_Q4_PF_STATS")) {
        si::logf(
                "[q4pf] mode=%d n=%d layers=%d act=%d batches=%d upload=%.1f MiB (%.2f s at 2 GB/s)\n", mode, n_tok,
                pf_layers, pf_act, pf_batches, (double)pf_upb / (1024.0 * 1024.0),
                (double)pf_upb / (2.0e9));
    }
    if (q4time) {
        const double total = now_ms() - t_start;
        si::logf(
                "[q4] fwd n=%d moe_host=%.1f rest=%.1f | route=%.1f experts=%.1f shared=%.1f copies=%.1f ms\n", n_tok,
                t_moe, total - t_moe, t_route, t_exp, t_shared, t_cp);
    }
    auto print_qsa = [&] {
        if (!qsatime) {
            return;
        }
        si::logf(
                "[qsa] fwd mode=%d n=%d total=%.2f wall=%.2f | copy=%.2f gemv=%.2f upd=%.2f sel=%.2f attn=%.2f "
                "ms (rows=%ld nsel=%ld)\n",
                mode, n_tok, t_qsa, now_ms() - t_wall0, q4x_.qsa.copy_ms, q4x_.qsa.gemv_ms, q4x_.qsa.upd_ms, q4x_.qsa.sel_ms,
                q4x_.qsa.attn_ms, q4x_.qsa.rows, q4x_.qsa.nsel);
    };
    if (upstat) {
        const double cms = q4x_.q4_up_copy_ms_ - up_c0;
        const double mib = (double)(q4x_.q4_up_bytes_ - up_b0) / (1024.0 * 1024.0);
        // The real H2D rate is the device copies' own intervals.  A host timer
        // around q.memcpy measures the enqueue and, on the pageable path, the
        // driver's blocking rendezvous - which is how this line used to report
        // 17389 GB/s (it divided bytes by a ~0 host memcpy time).
        double dma = 0.0;
        for (auto & ev : q4x_.q4_up_prof_) {
            try {
                ev.wait();
                const auto s0 = ev.get_profiling_info<sycl::info::event_profiling::command_start>();
                const auto s1 = ev.get_profiling_info<sycl::info::event_profiling::command_end>();
                dma += (double)(s1 - s0) / 1.0e6;
            } catch (...) {
                dma = 0.0;
                break;
            }
        }
        q4x_.q4_up_prof_.clear();
        const double rate = dma > 0.01 ? mib * 1.048576 / dma : 0.0;
        si::logf(
                "[q4up] n=%d calls=%zu bytes=%.1f MiB copy=%.2f enq=%.2f wait=%.2f dma=%.2f ms (%.2f GB/s)\n", n_tok,
                q4x_.q4_up_calls_ - up_n0, mib, cms, q4x_.q4_up_enq_ms_ - up_e0, q4x_.q4_up_wait_ms_ - up_w0, dma, rate);
    }
    auto report_q4ph = [&]() {
        if (!q4phase) {
            return;
        }
        // The phase sum covers `rest` only; print it next to the independently
        // measured total - t_moe so a mis-differenced timer cannot look
        // authoritative (see the DFlash2 devspan note in AGENTS.md).
        const double total = now_ms() - t_start;
        const double ha = ph_ha.norm + ph_ha.lo + ph_ha.silu + ph_ha.up + ph_ha.inj + ph_ha.mix + ph_ha.comb;
        const double hf = ph_hf.norm + ph_hf.lo + ph_hf.silu + ph_hf.up + ph_hf.inj + ph_hf.mix + ph_hf.comb;
        const double sum = t_emb + t_ple + t_xc + t_head + ha + hf + t_gg + t_gc + t_gn + t_go + t_ag + t_ar + t_ac
                           + t_ao;
        const double nl = std::max(1, hp.n_layer);
        si::logf(
                "[q4ph] n=%d total=%.1f rest=%.1f sum=%.1f | emb=%.1f ple=%.1f xc=%.1f head=%.1f cpurest=%.1f"
                " | hact norm=%.1f(%.2f) gemv=%.1f(%.2f) [lo=%.1f up=%.1f inj=%.1f] silu=%.1f mix=%.1f comb=%.1f"
                " | hffn norm=%.1f(%.2f) gemv=%.1f(%.2f) [lo=%.1f up=%.1f inj=%.1f] silu=%.1f mix=%.1f comb=%.1f"
                " | gdn%d g=%.1f(%.2f) core=%.1f(%.2f) gn=%.1f(%.2f) o=%.1f(%.2f)"
                " | attn%d g=%.1f(%.2f) rope=%.1f(%.2f) core=%.1f(%.2f) o=%.1f(%.2f)"
                " | gemv%d segcopy=%.1f kern=%.1f ms\n",
                n_tok, total, total - t_moe, sum, t_emb, t_ple, t_xc, t_head, t_cpu_rest, ph_ha.norm,
                ph_ha.norm / nl, ph_ha.lo + ph_ha.up + ph_ha.inj, (ph_ha.lo + ph_ha.up + ph_ha.inj) / nl, ph_ha.lo,
                ph_ha.up, ph_ha.inj, ph_ha.silu, ph_ha.mix, ph_ha.comb, ph_hf.norm, ph_hf.norm / nl,
                ph_hf.lo + ph_hf.up + ph_hf.inj, (ph_hf.lo + ph_hf.up + ph_hf.inj) / nl, ph_hf.lo, ph_hf.up, ph_hf.inj,
                ph_hf.silu, ph_hf.mix, ph_hf.comb, n_gdn_l, t_gg, t_gg / std::max(1, n_gdn_l), t_gc,
                t_gc / std::max(1, n_gdn_l), t_gn, t_gn / std::max(1, n_gdn_l), t_go, t_go / std::max(1, n_gdn_l),
                n_attn_l, t_ag, t_ag / std::max(1, n_attn_l), t_ar, t_ar / std::max(1, n_attn_l), t_ac,
                t_ac / std::max(1, n_attn_l), t_ao, t_ao / std::max(1, n_attn_l), n_gemv_calls, t_segc, t_gemvk);
    };
    auto report_q4seg = [&]() {
        if (!q4seg || q4seg_evs.empty()) {
            return;
        }
            static const char * kSegName[15] = {"handoff/emb", "ple",       "hc_attn",   "mixer",    "hc_comb1",
                                                "hc_ffn",      "router",    "select/aq", "gu",       "down",
                                                "pre-reduce",  "reduce",    "shared",    "hc_comb2", "head"};
            double acc[15] = {0};
            int cnt[15] = {0};
            double devspan = 0;
            for (int d = 0; d < (multi ? (int)dev_kind_.size() : 1); d++) {
                // This device's events in submission order.
                std::vector<int> idx;
                for (size_t i = 0; i < q4seg_evs.size(); i++) {
                    if (q4seg_evs[i].dev == d) {
                        idx.push_back((int)i);
                    }
                }
                double last_start = 0;
                double last_end = 0;
                bool have = false;
                for (size_t j = 0; j < idx.size(); j++) {
                    const q4seg_ev & e = q4seg_evs[(size_t)idx[j]];
                    double st, en;
                    try {
                        st = (double)e.ev.get_profiling_info<sycl::info::event_profiling::command_start>() / 1.0e6;
                        en = (double)e.ev.get_profiling_info<sycl::info::event_profiling::command_end>() / 1.0e6;
                    } catch (...) {
                        continue;
                    }
                    if (have) {
                        // Barrier k is submitted *after* stage k, so its command_start
                        // is when stage k finished; the span from barrier j-1 to
                        // barrier j is therefore stage j's work (the later barrier's
                        // stage), not stage j-1's.
                        const int stg = q4seg_evs[(size_t)idx[j]].stage;
                        acc[stg] += st - last_start;
                        cnt[stg]++;
                    }
                    last_start = st;
                    last_end = en;
                    have = true;
                }
                if (have) {
                    double d0s = 0;
                    try {
                        d0s = (double)q4seg_evs[(size_t)idx[0]].ev.get_profiling_info<
                                  sycl::info::event_profiling::command_start>()
                              / 1.0e6;
                    } catch (...) {
                    }
                    devspan += last_end - d0s;
                    si::logf("[q4seg] device %d span=%.2f ms (%zu barriers)\n", d, last_end - d0s, idx.size());
                }
            }
            double sum = 0;
            si::logf("[q4seg] n=%d device segments (ms):", n_tok);
            for (int i = 0; i < 15; i++) {
                sum += acc[i];
                if (cnt[i] || acc[i] != 0) {
                    si::logf(" %s=%.2f(%d)", kSegName[i], acc[i], cnt[i]);
                }
            }
            const double total = now_ms() - t_start;
            si::logf(" | sum=%.2f devspan=%.2f total=%.2f ms\n", sum, devspan, total);
    
    };
    if (!with_head) {
        // The per-row MTP verify head reads device 0's residual stream, so a
        // split map must hand the final layer's residual over even when the
        // forward's own last-row head is skipped.  A recorded phase leaves the
        // handoff to q4_handoff_res between graphs (cap).  A plain prefill
        // chunk ignores the residual after its last layer (the next chunk
        // re-embeds its tokens), so skip the full 32 MiB copy there.
        if (!cap && cur_dev != d0 && (mode == 0 || q4x_.q4_verify_on_)) {
            to_host(cur_dev, q4x_.q4_host_res_, buf(cur_dev).res, (size_t)n_tok * hc_dim * sizeof(float));
            from_host(d0, buf(d0).res, q4x_.q4_host_res_, (size_t)n_tok * hc_dim * sizeof(float));
            cur_dev = d0;
        }
        // A recorded phase must contain only the kernels to replay: the QSA
        // flush is host work and the drain would wait on recorded (not
        // executing) commands, so both are skipped here and run per step.
        if (!cap) {
            // Apply any deferred QSA update before the chunk's device work is
            // drained: the copies were enqueued inside the layer loop, so their
            // event waits return without waiting for the tail of the chunk.
            if (pp) {
                qsa_flush_range(attn_lo, attn_hi);
            } else if (qsatime) {
                t_qsa += qsa_flush();
            } else {
                qsa_flush();
            }
            // A partial chunk returns while its kernels and seg-ring copies may
            // still be in flight; the next chunk reuses the host staging ring
            // and the same USM buffers.  Wait, or the driver sees an overwritten
            // copy source (and the second prefill chunk dies inside
            // urEnqueueUSMMemcpy).  A pipeline stage only drains its own card:
            // the other card is running the other stage concurrently.
            if (pp) {
                DQ(pp_my_dev).wait();
            } else if (multi) {
                sync_all();
            } else {
                be_of(0).synchronize();
            }
        }
        report_q4seg();
        report_q4ph();
        print_qsa();
        restore_res_ptrs();
        return;
    }
    // ---- final hyper-connection mixer + LM head ---------------------------
    // Prefill only reads the last token's LM-head logits, so the final HC
    // mixer can process that single row instead of all n_tok rows (the head
    // weights output_hc_down/up are globals outside the per-layer int8 store;
    // running their raw GEMV over ~1000 rows cost ~65 ms of a 992-token chunk).
    const bool head_single = !score_active_ && !is_cpu(d0) && mode != 0 && n_tok > 1 && !q4x_.q4_verify_on_;
    if (cur_dev != d0) {
        if (head_single) {
            const size_t off = (size_t)(n_tok - 1) * (size_t)hc_dim;
            to_host(cur_dev, q4x_.q4_host_res_, buf(cur_dev).res + off, (size_t)hc_dim * sizeof(float));
            from_host(d0, buf(d0).res + off, q4x_.q4_host_res_, (size_t)hc_dim * sizeof(float));
        } else {
            to_host(cur_dev, q4x_.q4_host_res_, buf(cur_dev).res, (size_t)n_tok * hc_dim * sizeof(float));
            from_host(d0, buf(d0).res, q4x_.q4_host_res_, (size_t)n_tok * hc_dim * sizeof(float));
        }
    }
    qwen4exp_state::q4_bufs & b0 = buf(d0);
    const double thd0 = ph0(d0);
    const hc_wt & H = q4_model(m).hc_head;
    if (head_single) {
        const float * res_last = b0.res + (size_t)(n_tok - 1) * hc_dim;
        const bool hdbg = si::env::flag("PF_Q4_HEAD_DBG");
        double h0 = now_ms();
        q4_hc_norm_launch(DQ(d0), res_last, wf32(d0, H.norm), b0.xn, 1, n_embd, hc, hp.rms_eps);
        if (hdbg) { DQ(d0).wait(); double t1 = now_ms(); si::logf("[q4hdbg] norm=%.3f\n", t1 - h0); h0 = t1; }
        if (H.down.type == 8 && H.up.type == 8) {
            // Q8_0 weight dequantized per block, f32 activation: exact f32
            // accumulation, one warp per output column (no int8 activation
            // quantization).  The generic gemv M=1 oneDNN path for these
            // unregistered head globals is ~20 ms per matrix on A770.
            q4_up_gemv_launch(DQ(d0), wptr(d0, H.down.data), H.down.type, b0.xn, hc_dim, b0.lo,
                              q4_hp(hp).hc_low_rank, 1, hc_dim, q4_hp(hp).hc_low_rank);
            if (hdbg) { DQ(d0).wait(); double t1 = now_ms(); si::logf("[q4hdbg] down=%.3f\n", t1 - h0); h0 = t1; }
            q4_silu_scale_launch(DQ(d0), b0.lo, q4_hp(hp).hc_low_rank, inv_hc);
            if (hdbg) { DQ(d0).wait(); double t1 = now_ms(); si::logf("[q4hdbg] silu=%.3f\n", t1 - h0); h0 = t1; }
            q4_up_gemv_launch(DQ(d0), wptr(d0, H.up.data), H.up.type, b0.lo, q4_hp(hp).hc_low_rank, b0.gate,
                              hc_dim, 1, q4_hp(hp).hc_low_rank, hc_dim);
            if (hdbg) { DQ(d0).wait(); double t1 = now_ms(); si::logf("[q4hdbg] up=%.3f\n", t1 - h0); h0 = t1; }
        } else {
            gemv(d0, H.down, b0.xn, hc_dim, b0.lo, q4_hp(hp).hc_low_rank, 1, 1, false, 1);
            q4_silu_scale_launch(DQ(d0), b0.lo, q4_hp(hp).hc_low_rank, inv_hc);
            gemv(d0, H.up, b0.lo, q4_hp(hp).hc_low_rank, b0.gate, hc_dim, 1, 1, false, 1);
        }
        q4_hc_mix_launch(DQ(d0), b0.xn, b0.gate, b0.mixed, 1, n_embd, hc);
        if (hdbg) { DQ(d0).wait(); double t1 = now_ms(); si::logf("[q4hdbg] mix=%.3f\n", t1 - h0); }
    } else {
    if (is_cpu(d0)) {
        cpu_q4_hc_norm(b0.res, H.norm, b0.xn, nullptr, n_tok, n_embd, hc, hp.rms_eps);
    } else {
        q4_hc_norm_launch(DQ(d0), b0.res, wf32(d0, H.norm), b0.xn, n_tok, n_embd, hc, hp.rms_eps);
    }
    gemv(d0, H.down, b0.xn, hc_dim, b0.lo, q4_hp(hp).hc_low_rank, tb, nblocks);
    if (is_cpu(d0)) {
        cpu_q4_silu_scaled(b0.lo, n_tok * q4_hp(hp).hc_low_rank, inv_hc);
    } else {
        q4_silu_scale_launch(DQ(d0), b0.lo, n_tok * q4_hp(hp).hc_low_rank, inv_hc);
    }
    if (is_cpu(d0)) {
        cpu_q4_up_gemv(H.up.data, H.up.type, b0.lo, q4_hp(hp).hc_low_rank, b0.gate, hc_dim, n_tok, q4_hp(hp).hc_low_rank, hc_dim);
    } else if (q4_hp(hp).hc_low_rank % 256 == 0 && hc_up_in_store(d0, H.up)) {
        gemv(d0, H.up, b0.lo, q4_hp(hp).hc_low_rank, b0.gate, hc_dim, tb, nblocks);
    } else {
        q4_up_gemv_launch(DQ(d0), wptr(d0, H.up.data), H.up.type, b0.lo, q4_hp(hp).hc_low_rank, b0.gate, hc_dim, n_tok,
                          q4_hp(hp).hc_low_rank, hc_dim);
    }
    if (is_cpu(d0)) {
        cpu_q4_hc_mix(b0.xn, b0.gate, b0.mixed, nullptr, n_tok, n_embd, hc);
    } else {
        q4_hc_mix_launch(DQ(d0), b0.xn, b0.gate, b0.mixed, n_tok, n_embd, hc);
    }
    }
    dbg_stats("result_norm", d0, b0.mixed, (size_t)(head_single ? 1 : n_tok) * n_embd, 0);
    // PF_Q4_HEAD_TIME: device span of the LM-head call alone (a barrier pair on
    // device 0, read after the forward's sync).  The `head` line in
    // PF_Q4_SEGTIME is *not* head-only: it starts from device 0's last layer
    // barrier, so on a split map it also spans device 1's tail and the handoff.
    static const bool head_time = si::env::flag("PF_Q4_HEAD_TIME");
    sycl::event htime0, htime1;
    bool head_w4_done = false;
    bool head_split_direct = false;
    if (score_active_) {
        // Per-position scoring needs every row's mixed output; the bounded
        // banded head streams them without materializing the full vocab matrix.
        score_head_hidden(b0.mixed, n_tok, inf->pos[0]);
    } else if (mode != 0) {
        // a prefill (mode 1 tail or mode 2 rows) only needs the last token's
        // head; a decode (mode 0) needs one row per sequence below.  The
        // single-row HC head writes its result at b0.mixed row 0.
        const float * head_row = head_single ? b0.mixed : b0.mixed + (size_t)(n_tok - 1) * n_embd;
        if (is_cpu(d0)) {
            std::memcpy(d_last_hidden, head_row, (size_t)n_embd * sizeof(float));
        } else {
            // No .wait(): d_last_hidden is only read by the MTP draft head, and
            // the qwen4exp profile forbids MTP (no NextN block, and this walk
            // does not produce the per-token GDN/conv snapshots).  Waiting here
            // drained the in-order queue in front of the LM head on every token.
            DQ(d0).memcpy(d_last_hidden, head_row, (size_t)n_embd * sizeof(float));
        }
        // The prefill head needs only the last row (M=1).  gemv(..., nb_use=0)
        // drops to the legacy fp32 gemv_group (65 ms); the oneDNN branch of
        // gemv() uses the global n_tok as M, which would be 512 here.  Call
        // the registered int8 store explicitly with M=1 (the same path the
        // decode head uses), falling back to gemv if unavailable.
        bool pre_head_done = false;
        if (head_time && !is_cpu(d0)) {
            htime0 = DQ(d0).ext_oneapi_submit_barrier();
        }
        if (!is_cpu(d0)) {
            dnnl_gemm * DD = dnnl_for(d0);
            const void * hkey = m.output.data;
            // The registered int8 store is lossless Q8_0 -> per-32 int8 planes
            // and already exists on device 0.  The shared M=1 grouped-int8
            // GEMV is the same kernel the decode head uses (exact same row
            // arithmetic/scale layout); the generic oneDNN gemm is ~65 ms for
            // this M=1 shape, so use the dedicated GEMV for the last row.
            const int8_t * hw8 = nullptr;
            const uint16_t * hwsc = nullptr;
            int hwk = 0, hwn = 0;
            if (DD && DD->weight_i8_group_planes(hkey, &hw8, &hwsc, &hwk, &hwn) && hw8 && hwsc
                && hwk == n_embd && hwn == (int)hp.n_vocab) {
                const float * last = head_row;
                i8_grp_seg hs{hw8, hwsc, hwn, d_logits, hwn, 1.0f, nullptr, 0};
                i8_grp_quant_gemv_fast_launch(DQ(d0), &hs, 1, hwn, last, nullptr, n_embd, 0.f);
                pre_head_done = true;
                static const bool hdbg = si::env::flag("PF_Q4_HEAD_DBG");
                if (hdbg) {
                    si::logf("[q4head] i8grp n=%d N=%d K=%d w8=%p wsc=%p\n", n_tok, hwn, hwk, (const void *)hw8,
                            (const void *)hwsc);
                }
            } else if (DD && DD->has_weight(hkey)) {
                act_view av = DD->quantize(head_row, nullptr, n_embd, 0, 1,
                                           n_embd, false);
                if (av.valid() && DD->gemm(av, hkey, nullptr, 1.0f, 1, n_embd, d_logits, hp.n_vocab)) {
                    pre_head_done = true;
                    static const bool hdbg = si::env::flag("PF_Q4_HEAD_DBG");
                    if (hdbg) {
                        si::logf("[q4head] dnnl gemm n=%d\n", n_tok);
                    }
                }
            } else {
                static const bool hdbg = si::env::flag("PF_Q4_HEAD_DBG");
                if (hdbg) {
                    si::logf("[q4head] fallback DD=%d planes=(%p,%p,%d,%d) vocab=%d\n", DD != nullptr, (const void *)hw8,
                            (const void *)hwsc, hwk, hwn, (int)hp.n_vocab);
                }
            }
        }
        if (!pre_head_done) {
            gemv(d0, m.output, head_row, n_embd, d_logits, hp.n_vocab, 1, 0, false, head_single ? 1 : 0);
        }
        if (si::env::flag("PF_Q4_HEAD_LOGITS") && !is_cpu(d0)) {
            std::vector<float> lg((size_t)hp.n_vocab);
            to_host(d0, lg.data(), d_logits, (size_t)hp.n_vocab * sizeof(float));
            int bi[5] = {-1, -1, -1, -1, -1};
            for (int e = 0; e < hp.n_vocab; e++) {
                for (int j = 0; j < 5; j++) {
                    if (bi[j] < 0 || lg[(size_t)e] > lg[(size_t)bi[j]]) {
                        for (int z = 4; z > j; z--) {
                            bi[z] = bi[z - 1];
                        }
                        bi[j] = e;
                        break;
                    }
                }
            }
            si::logf("[q4head] prefill logits:");
            for (int j = 0; j < 5; j++) {
                si::logf(" %d(%.4f)", bi[j], lg[(size_t)bi[j]]);
            }
            si::logf("\n");
        }
        if (head_time && !is_cpu(d0)) {
            htime1 = DQ(d0).ext_oneapi_submit_barrier();
        }
    } else {
        if (is_cpu(d0)) {
            std::memcpy(d_last_hidden, b0.mixed, (size_t)n_embd * sizeof(float));
        } else {
            DQ(d0).memcpy(d_last_hidden, b0.mixed, (size_t)n_embd * sizeof(float));
        }
        const bool head_split_step = q4x_.q4_head_split_ && q4x_.q4_head_split_ready_ && !q4x_.q4_verify_on_
                                     && n_tok == 1 && !is_cpu(d0) && !q4dbg;
        if (head_split_step) {
            // The head's row-independent GEMVs run on both GPUs after the mixer;
            // a recorded head phase keeps only the mixer (the split runs in
            // q4_replay_decode_graphs / after the direct mixer).
            if (!cap) {
                q4_head_split_submit(n_tok);
                head_split_direct = true;
            }
            seg_mark(14, d0); // final HC mixer + split LM head
        } else {
        // PF_Q4_HEAD_W4 (default 0): read the LM head from the native u4 store
        // that setup_md_dnnl already registers (PF_HEAD_U4, default on) instead
        // of the raw Q8_0 device copy.  Q8_0 -> per-32 u4 is 1.0625 -> 0.625
        // B/weight, i.e. ~675 -> ~397 MB of head traffic per decode step, but
        // it is LOSSY: the head is re-quantized, and the in-tree analogue is
        // the Q5_K -> u4 store at 4.60 % mean rel-L2 (coherent, but the greedy
        // stream can flip at a near-tie).  Hence opt-in, and the default path
        // below is untouched when the flag is 0.
        //
        // The key is the *host* pointer: add_weight_w4() was called with
        // m.output.data in setup_md_dnnl.  wkey() cannot be used here because
        // qwen4exp keeps the raw head upload (its forward skips the page-out
        // and the upload's converted-tensor skip), so wkey resolves to the device
        // copy that is not in the u4 table.
        //
        // The M == 1 u4 GEMV reads the even/odd activation planes, so this call
        // must quantize in the split form exactly as run_head does.  That
        // scratch is the existing dnnl activation buffer (the head u4 store
        // already makes the instance allocate it); the flag adds no allocation.
        static const bool q4_head_w4 = si::env::flag("PF_Q4_HEAD_W4");
        if (head_time && !is_cpu(d0)) {
            htime0 = DQ(d0).ext_oneapi_submit_barrier();
        }
        if (q4_head_w4 && n_tok == 1 && !is_cpu(d0)) {
            if (dnnl_gemm * D = dnnl_for(d0)) {
                const void * hk = m.output.data;
                if (D->has_weight_w4(hk)) {
                    const act_view av =
                        D->quantize(b0.mixed, nullptr, n_embd, n_embd, 1, n_embd, /*do_split=*/true);
                    head_w4_done = av.valid()
                                   && D->gemm_w4(av, hk, nullptr, 1.0f, 1, n_embd, d_logits, hp.n_vocab);
                }
            }
            static bool reported = false;
            if (!reported) {
                reported = true;
                si::logf("[q4] PF_Q4_HEAD_W4=%s (u4 LM head, opt-in/lossy)\n",
                        head_w4_done ? "on"
                                     : "requested but unavailable (no u4 store or M>1) - using the raw head");
            }
        }
        if (!head_w4_done) {
            gemv(d0, m.output, b0.mixed, n_embd, d_logits, hp.n_vocab, tb, 1);
        }
        if (head_time && !is_cpu(d0)) {
            htime1 = DQ(d0).ext_oneapi_submit_barrier();
        }
        // Greedy decode's readout: enqueue the argmax and its 4-byte copy here,
        // under the same submission as the head, so the per-step round trip is
        // one kernel on an already-active queue instead of a separate launch
        // after the forward's sync (fetch_argmax then just reads h_logits).
        if (dec_argmax_dev_ && !is_cpu(d0)) {
            if (d_dec_argmax_ == nullptr) {
                d_dec_argmax_ = sycl::malloc_device<int32_t>(1, DQ(d0));
            }
            mtp_argmax_launch(DQ(d0), d_logits, hp.n_vocab, d_dec_argmax_, nullptr, 1);
            DQ(d0).memcpy(h_logits, d_dec_argmax_, sizeof(int32_t));
        }
        seg_mark(14, d0); // final HC mixer + LM head
        if (q4dbg) {
            std::vector<float> lg((size_t)hp.n_vocab);
            to_host(d0, lg.data(), d_logits, (size_t)hp.n_vocab * sizeof(float));
            int bi[5] = {-1, -1, -1, -1, -1};
            for (int e = 0; e < hp.n_vocab; e++) {
                for (int j = 0; j < 5; j++) {
                    if (bi[j] < 0 || lg[(size_t)e] > lg[(size_t)bi[j]]) {
                        for (int z = 4; z > j; z--) {
                            bi[z] = bi[z - 1];
                        }
                        bi[j] = e;
                        break;
                    }
                }
            }
            si::logf("[q4] decode logits:");
            for (int j = 0; j < 5; j++) {
                si::logf(" %d(%.4f)", bi[j], lg[(size_t)bi[j]]);
            }
            si::logf("\n");
        }
        }
    }
    if (steptime) {
        t_submit = now_ms() - t_step0;
    }
    // A recorded head phase must contain only the kernels to replay: skip the
    // host QSA flush and the drain (both run in the per-step epilogue).
    if (!cap) {
        // The deferred QSA update's copies precede the head in the in-order
        // queue, so its event wait returns while the head still runs; the
        // indexer projection and the mirror update then overlap the head.
        if (pp) {
            qsa_flush_range(attn_lo, attn_hi);
        } else if (qsatime) {
            t_qsa += qsa_flush();
        } else {
            qsa_flush();
        }
        ph1(d0, thd0, t_head, true);
        if (multi) {
            sync_all();
        } else {
            BE(0).synchronize();
        }
        if (head_split_direct) {
            q4_head_split_finish();
        }
    }
    if (steptime && mode == 0) {
        struct rusage ru1 {};
        getrusage(RUSAGE_THREAD, &ru1);
        const double cpu_ms = ((double)(ru1.ru_utime.tv_sec - step_ru0.ru_utime.tv_sec) * 1e3
                               + (double)(ru1.ru_utime.tv_usec - step_ru0.ru_utime.tv_usec) * 1e-3)
                              + ((double)(ru1.ru_stime.tv_sec - step_ru0.ru_stime.tv_sec) * 1e3
                                 + (double)(ru1.ru_stime.tv_usec - step_ru0.ru_stime.tv_usec) * 1e-3);
        si::logf("[q4step] n=%d submit=%.2f flush+drain=%.2f total=%.2f cpu=%.2f ms\n", n_tok, t_submit,
                now_ms() - t_step0 - t_submit, now_ms() - t_step0, cpu_ms);
    }
    if (head_time && !is_cpu(d0) && !score_active_) {
        try {
            const double hms =
                (double)(htime1.get_profiling_info<sycl::info::event_profiling::command_end>()
                         - htime0.get_profiling_info<sycl::info::event_profiling::command_start>())
                / 1.0e6;
            si::logf("[q4head] n=%d head=%.3f ms w4=%d\n", n_tok, hms, (int)head_w4_done);
        } catch (...) {
        }
    }
    if (shtime && !sh_evs.empty()) {
        // Barrier a is submitted before the shared work and b after it, so
        // b.command_start - a.command_start is that work's device span.  The
        // events were queued, never waited on inside the forward, so this
        // measurement does not change its schedule.
        double gemv = 0.0, gadd = 0.0;
        int ngemv = 0, ngadd = 0;
        for (const sh_ev & e : sh_evs) {
            try {
                const double a =
                    (double)e.a.get_profiling_info<sycl::info::event_profiling::command_start>() / 1.0e6;
                const double b =
                    (double)e.b.get_profiling_info<sycl::info::event_profiling::command_start>() / 1.0e6;
                if (e.kind == 0) {
                    gemv += b - a;
                    ngemv++;
                } else {
                    gadd += b - a;
                    ngadd++;
                }
            } catch (...) {
            }
        }
        static const bool shover_flag = si::env::i32("PF_Q4_SHOVER", 1) != 0;
        static const bool shpref_flag = si::env::i32("PF_Q4_SHPREF", 1) != 0;
        si::logf(
                "[q4sh] n=%d shared gemv=%.3f ms (%d) gate_add=%.3f ms (%d) total=%.3f ms"
                " | fuse=%d over=%d pref=%d\n",
                n_tok, gemv, ngemv, gadd, ngadd, gemv + gadd, (int)shfuse, (int)shover_flag, (int)shpref_flag);
    }
    report_q4seg();
    print_qsa();
    if (hctime) {
        double hc_ms[5] = {0, 0, 0, 0, 0};
        int hc_n[5] = {0, 0, 0, 0, 0};
        for (auto & p : hc_evs) {
            hc_ms[p.first] +=
                (double)(p.second.get_profiling_info<sycl::info::event_profiling::command_end>()
                         - p.second.get_profiling_info<sycl::info::event_profiling::command_start>())
                / 1.0e6;
            hc_n[p.first]++;
        }
        si::logf("[q4hc] n=%d norm=%.3f(%d) silu=%.3f(%d) mix=%.3f(%d) comb=%.3f(%d) coop=%.3f(%d) total=%.3f ms\n",
                n_tok, hc_ms[0], hc_n[0], hc_ms[1], hc_n[1], hc_ms[2], hc_n[2], hc_ms[3], hc_n[3], hc_ms[4],
                hc_n[4], hc_ms[0] + hc_ms[1] + hc_ms[2] + hc_ms[3] + hc_ms[4]);
    }
    report_q4ph();
    restore_res_ptrs();
}

// ---- qwen4exp decode command graph ----------------------------------------
//
// A decode step is ~900 kernel launches whose host code is almost entirely
// step-invariant (full-residency experts, a static slot map, no router-ids
// D2H).  Record one command graph per contiguous device run (split_md_phases)
// and replay them, with the residual handoff between graphs.  The two pieces
// of genuine per-step host state - the 16-gram PLE gather and the deferred QSA
// dense update - run in q4_dec_prologue/epilogue around the replays.

// The residual handoff between two recorded phases: mirror what q4_forward's
// in-loop `to_host`/`from_host` did across a device boundary.
void engine::q4_handoff_res(int from, int to, int n_tok) {
    if (from == to) {
        return;
    }
    const hparams & hp = m.hp;
    const int hc_dim = q4_hp(hp).hc_mult * hp.n_embd;
    const size_t bytes = (size_t)n_tok * hc_dim * sizeof(float);
    sycl::queue & qf = dev_queue(from);
    // Every queue here is in-order: the D2H copy is ordered after the source
    // device's work, so waiting on its event is the only wait needed.  The D2H
    // wait makes the bytes visible to the host; the H2D copy is then ordered
    // before the next work on the destination queue (the next layer/graph), and
    // q4_host_res_ is only rewritten by a later D2H on that same destination
    // queue, so a host wait on the H2D event is redundant.
    qf.memcpy(q4x_.q4_host_res_, q4x_.q4b_[(size_t)from].res, bytes).wait();
    dev_queue(to).memcpy(q4x_.q4b_[(size_t)to].res, q4x_.q4_host_res_, bytes);
}

bool engine::q4_decode_graph_usable(int n_rows, int pos0, int slot0) {
    // Default ON: the recorded decode graph is correct (test_q4_graph max|diff|=0
    // on the 35B with the device step_info mirror and the fused GDN conv path)
    // and cuts host submission from ~19 ms to ~3 graph submits per step.  It is
    // wall-neutral on an idle box (the decode is device bound), but the host
    // saving matters when the CPU is the constraint (server under load).  Falls
    // back to the direct forward when not usable (diagnostics that read host
    // state inside the layer loop are excluded too).
    if (si::env::i32("PF_Q4_DEC_GRAPH", mp_ && mp_->policy.decode_graph ? 1 : 0) == 0) {
        return false;
    }
    if (n_rows != 1 || cpu_mode || q4_dec_band_) {
        return false;
    }
    const hparams & hp = m.hp;
    if (!q4x_.q4_hot_ || !q4x_.q4_hot_ready_) {
        return false;
    }
    const int n_layer = hp.n_layer;
    if ((int)q4x_.q4_full_.size() < n_layer || (int)q4x_.q4_bank_layer_.size() < n_layer) {
        return false;
    }
    // Full residency is what makes the layer loop host-free: no router-ids
    // D2H, no LRU upload, no host expert path.
    for (int il = 0; il < n_layer; il++) {
        if (!q4x_.q4_full_[(size_t)il] || !q4x_.q4_bank_layer_[(size_t)il].g) {
            return false;
        }
    }
    if (multi_dev) {
        for (int k : dev_kind_) {
            if (k != 0) {
                return false; // a CPU partition runs host code, not kernels
            }
        }
    }
    // QSA: below idx_top_k the fixed dense attention is deferred to the epilogue;
    // above it the sparse device-selector path can be recorded once its per-token
    // geometry comes from device memory (qsa_dyn_info).  The host selector path
    // is not graphable (it runs host state inline per layer).
    const bool sparse = q4x_.qsa.on && q4_hp(hp).idx_top_k > 0 && pos0 + 1 > q4_hp(hp).idx_top_k;
    if (q4x_.qsa.on) {
        if (sparse) {
            if (!q4x_.qsa.devattn || !q4x_.qsa.sel_dev || !q4x_.qsa.idx_dev || pos0 < q4x_.qsa.sel_dev_depth) {
                return false;
            }
            const int kp = q4_hp(hp).idx_kpool;
            if (kp <= 1 || q4_hp(hp).idx_top_k % kp != 0 || hp.head_dim != 256) {
                return false;
            }
            const kv_dtype_t dk = kv_k_dtype(), dv = kv_v_dtype();
            if (!(dk == dv
                  && (dk == kv_dtype_t::f16 || dk == kv_dtype_t::i8 || dk == kv_dtype_t::i4))) {
                return false;
            }
            if (si::env::i32("PF_Q4_DEC_GRAPH_SPARSE", 1) == 0 || si::env::flag("PF_QSA_SEL_TIME")) {
                return false;
            }
        } else if (si::env::i32("PF_QSA_DEFER", 1) == 0) {
            return false;
        }
    }
    if (q4_hp(hp).ple_layer >= 0) {
        const int ple_l = q4_hp(hp).ple_layer;
        const int ple_d = multi_dev && ple_l < (int)layer_dev_.size() ? layer_dev_[(size_t)ple_l] : 0;
        const bool ple_dev_on = ple_d >= 0 && ple_d < (int)q4x_.q4_ple_dev_.size()
                                && q4x_.q4_ple_dev_[(size_t)ple_d] != 0;
        if (!ple_dev_on) {
            return false; // PLE apply would be host code
        }
    }
    if (si::env::flag("PF_Q4_HOSTROUTER") || si::env::i32("PF_Q4_CPU_MISS", 0) != 0
        || si::env::flag("PF_Q4_HIST") || si::env::flag("PF_Q4_NO_SHGPU")
        || si::env::str("PF_Q4_FFCMP") != nullptr || si::env::str("PF_QSA_ATTN_DUMP") != nullptr
        || si::env::flag("PF_Q4_PHASE")) {
        return false;
    }
    // The recorded graph's QSA path (sparse device pools vs dense deferred) and
    // the sparse graph's slot-specific pool/ring pointers cannot be replayed
    // across a regime or slot change; drop the graph so the next decode step
    // records it again for the new one.
    if (q4_dec_state_ == 1) {
        bool drop = false;
        if (sparse) {
            if (!q4_dec_sparse_ || slot0 != q4_dec_slot_) {
                drop = true;
            } else {
                const int kp = q4_hp(hp).idx_kpool;
                if ((pos0 + 1) / kp > q4_dec_pool_cap_) {
                    drop = true;
                }
            }
        } else if (q4_dec_sparse_) {
            drop = true;
        }
        if (drop) {
            q4_drop_decode_graphs();
            return false;
        }
    }
    return true;
}

void engine::q4_build_decode_graphs() {
    if (q4_dec_state_ != 0) {
        return;
    }
    q4_dec_state_ = 2; // disabled unless the whole build succeeds
    q4_dec_sparse_ = false;
    q4_dec_phases_ = split_md_phases();
    if (q4_dec_phases_.empty()) {
        return;
    }
    const hparams & hp = m.hp;
    const bool sparse_build =
            q4x_.qsa.on && q4_hp(hp).idx_top_k > 0 && d_info->pos[0] + 1 > q4_hp(hp).idx_top_k;
    if (sparse_build) {
        if (!q4_prepare_sparse_decode(d_info->pos[0], d_info->slot[0])) {
            si::logf("[q4g] sparse decode graph unavailable: QSA device state not handoff-ready\n");
            return;
        }
        const int kp = q4_hp(hp).idx_kpool > 1 ? q4_hp(hp).idx_kpool : 4;
        const int n_pool = (d_info->pos[0] + 1) / kp;
        int cap_pool = 0;
        for (auto & dv : q4x_.qsa.dev) {
            if (dv.cap_pool > 0) {
                cap_pool = dv.cap_pool;
                break;
            }
        }
        const int want = std::max(1024, n_pool + std::max(n_pool / 16, 64));
        q4x_.qsa.dyn_pool_cap = cap_pool > 0 ? std::min(cap_pool, want) : want;
        q4_dec_pool_cap_ = q4x_.qsa.dyn_pool_cap;
        q4_dec_slot_ = d_info->slot[0];
    }
    q4_dec_sparse_ = sparse_build;
    q4x_.qsa.dyn_cap = sparse_build;
    for (const md_phase & ph : q4_dec_phases_) {
        dev_queue(ph.dev).wait();
    }
    // Persistent descriptor arrays + monotonic cursors: the captured memcpy
    // reads these, and they must not be reused by later direct forwards.
    const size_t nd = multi_dev ? backends_.size() : 1;
    if (q4x_.q4b_.size() < nd) {
        return;
    }
    q4x_.dec_host_segs_.assign(nd, {});
    for (size_t d = 0; d < nd; d++) {
        q4x_.dec_host_segs_[d].assign((size_t)q4x_.q4b_[d].segs_cap, gemv_seg{});
    }
    q4x_.dec_seg_cursor_.assign(nd, 0);
    const bool old_g = g_capturing_;
    std::vector<md_cmd_graph> built;
    bool ok = true;
    g_capturing_ = true;
    dnnl_set_capturing(true);
    for (size_t i = 0; i < q4_dec_phases_.size() && ok; i++) {
        const md_phase & ph = q4_dec_phases_[i];
        sycl::queue & qd = dev_queue(ph.dev);
        md_cmd_graph mg;
        mg.ph = ph;
        try {
            mg.g = std::make_unique<sx::command_graph<sx::graph_state::modifiable>>(qd.get_context(), qd.get_device());
            mg.g->begin_recording(qd);
            q4_dec_band_ = true;
            q4_dec_phase_ = (int)i;
            q4_forward(0, 1, ph.head);
            q4_dec_band_ = false;
            mg.g->end_recording();
            mg.e = std::make_unique<sx::command_graph<sx::graph_state::executable>>(mg.g->finalize());
        } catch (const std::exception & e) {
            q4_dec_band_ = false;
            si::logf("[q4g] decode command graph disabled at phase %zu: %s\n", i, e.what());
            ok = false;
            break;
        }
        built.push_back(std::move(mg));
    }
    q4x_.qsa.dyn_cap = false;
    dnnl_set_capturing(false);
    g_capturing_ = old_g;
    if (ok) {
        q4_dec_ = std::move(built);
        q4_dec_ready_ = true;
        q4_dec_state_ = 1;
        si::logf("[q4g] decode command graphs: %zu phase(s) over %zu backend(s)%s\n", q4_dec_.size(),
                 multi_dev ? backends_.size() : (size_t)1, sparse_build ? " [sparse QSA]" : "");
    } else {
        q4_dec_.clear();
        q4_dec_ready_ = false;
        q4_dec_state_ = 2;
        q4_dec_sparse_ = false;
    }
}

void engine::q4_drop_decode_graphs() {
    for (auto & mg : q4_dec_) {
        if (mg.ph.dev >= 0) {
            dev_queue(mg.ph.dev).wait();
        }
    }
    q4_dec_.clear();
    q4_dec_ready_ = false;
    q4_dec_state_ = 0;
    q4_dec_sparse_ = false;
    q4_dec_pool_cap_ = 0;
    q4_dec_slot_ = -1;
}

void engine::q4_invalidate_decode_graph() {
    if (q4_dec_state_ != 1) {
        return;
    }
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    if (q4_dec_state_ == 1) {
        q4_drop_decode_graphs();
    }
}

void engine::q4_dec_prologue(int n_tok) {
    const hparams & hp = m.hp;
    const step_info * inf = d_info;
    const int n_embd = hp.n_embd;
    if (q4_hp(hp).ple_layer >= 0 && q4_hp(hp).ple_layer < hp.n_layer) {
        static const bool pro_time = si::env::flag("PF_Q4_STEP_TIME");
        auto pro_now = [] {
            return std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now().time_since_epoch())
                    .count();
        };
        const double tg0 = pro_time ? pro_now() : 0.0;
        const size_t hit0 = q4x_.engram_cache_.hits(), miss0 = q4x_.engram_cache_.misses();
        q4_ple_gather(0, n_tok, 0);
        const double tg1 = pro_time ? pro_now() : 0.0;
        // Host PLE projections (default PF_Q4_PLEGPU=0 for decode): these are
        // not kernels, so the graph cannot carry them; reproduce hgemv2 here so
        // the recorded gate kernel reads the same key/value the direct path
        // produces.  With PF_Q4_PLEGPU=1 the projections are inside the graph.
        // PF_Q4_PLE_XACT (default on, AVX-512 host) is the bit-exact device
        // projection the direct path takes, and it is recorded in the graph as
        // well; running the host hgemv2 as well would only overwrite the same
        // key/value buffers with the same numbers at ~1 ms/token.
        static const bool plegpu_dec = si::env::i32("PF_Q4_PLEGPU", 0) != 0;
        const layer_t & pL = m.layers[(size_t)q4_hp(hp).ple_layer];
        const int pdev = multi_dev && q4_hp(hp).ple_layer < (int)layer_dev_.size()
                                 ? layer_dev_[(size_t)q4_hp(hp).ple_layer]
                                 : 0;
        const bool pxact_cpu = !multi_dev ? cpu_mode : (dev_kind_[(size_t)pdev] == 1);
        const bool ple_xact_dev =
                si::env::i32("PF_Q4_PLE_XACT", 1) != 0 && si::cpu_best_isa() == si::cpu_isa::avx512
                && !pxact_cpu && !si::env::flag("PF_Q4_ABL_NOGEMV") && q4x_.q4_ple_raw_
                && q4x_.q4_ple_raw_dev_ == pdev && q4_layer(pL).ple.key.type == 30
                && q4_layer(pL).ple.value.type == 30;
        static const bool plegpu_dec_rows = si::env::i32("PF_Q4_PLEGPU_DEC_ROWS", 1) != 0;
        const bool ple_dev_rows = n_tok > 1 && plegpu_dec_rows;
        if (!plegpu_dec && !ple_xact_dev && !ple_dev_rows) {
            const layer_t & L = pL;
            const wt & a = q4_layer(L).ple.key;
            const wt & b = q4_layer(L).ple.value;
            static const int ple_chunk_env = si::env::i32("PF_Q4_PLE_CHUNK", 1);
            const int ple_chunk = ple_chunk_env <= 0 ? 0 : (ple_chunk_env == 1 ? kPleChunkRows : ple_chunk_env);
            float * oa = q4x_.q4_ple_key_;
            float * ob = q4x_.q4_ple_val_;
            if (a.type != b.type) {
                cpu_gemv_seg s{};
                s.w = a.data;
                s.type = a.type;
                s.K = a.K;
                s.n_rows = a.N;
                s.x = q4x_.q4_ple_emb_;
                s.x_stride = n_embd;
                s.out = oa;
                s.out_stride = q4_hp(hp).hc_mult * hp.n_embd;
                s.alpha = 1.0f;
                cpu_gemv_group(a.type, &s, 1, a.N, n_tok, 0, 0, 0, ple_chunk);
                s.w = b.data;
                s.type = b.type;
                s.K = b.K;
                s.n_rows = b.N;
                s.out = ob;
                s.out_stride = n_embd;
                cpu_gemv_group(b.type, &s, 1, b.N, n_tok, 0, 0, 0, ple_chunk);
            } else {
                cpu_gemv_seg s[2]{};
                const wt * ws[2] = {&a, &b};
                float * outs[2] = {oa, ob};
                const int strides[2] = {q4_hp(hp).hc_mult * hp.n_embd, n_embd};
                for (int i = 0; i < 2; i++) {
                    s[i].w = ws[i]->data;
                    s[i].type = ws[i]->type;
                    s[i].K = ws[i]->K;
                    s[i].n_rows = ws[i]->N;
                    s[i].x = q4x_.q4_ple_emb_;
                    s[i].x_stride = n_embd;
                    s[i].out = outs[i];
                    s[i].out_stride = strides[i];
                    s[i].alpha = 1.0f;
                }
                cpu_gemv_group(a.type, s, 2, a.N + b.N, n_tok, 0, 0, 0, ple_chunk);
            }
        }
        if (pro_time) {
            si::logf("[q4pro] n=%d gather=%.2f proj=%.2f hits=%zu miss=%zu ms\n", n_tok, tg1 - tg0,
                     pro_now() - tg1, q4x_.engram_cache_.hits() - hit0, q4x_.engram_cache_.misses() - miss0);
        }
        // The recorded conv reads these persistent staging arrays, not a
        // per-call vector (decode: one token per slot).
        for (int i = 0; i < n_tok; i++) {
            q4x_.ple_slots_[(size_t)i] = inf->slot[i];
            q4x_.ple_poss_[(size_t)i] = inf->pos[i];
            q4x_.ple_basepos_[(size_t)i] = inf->pos[i];
        }
        // Advance the per-slot token history after the gather so the next
        // step's 16-gram context sees this token as "previous".
        for (int i = 0; i < n_tok; i++) {
            const int slot = inf->slot[i];
            int32_t * p = q4x_.q4_ple_prev_ + (size_t)slot * 8;
            for (int j = 0; j + 1 < q4_hp(hp).ple_ngram; j++) {
                p[j] = p[j + 1];
            }
            p[q4_hp(hp).ple_ngram - 2] = inf->tokens[i];
        }
    }
    // Sparse decode graph: refresh the per-token QSA geometry the recorded
    // kernels read (the graph's H2D copy node carries it to each device).
    if (q4x_.qsa.on && q4_dec_sparse_) {
        qsa_dyn_fill(inf->pos[0]);
    }
    // The deferred QSA update captured each layer's `mixed` D2H; refresh its
    // host-side pos/slot (the graph cannot) and clear the record-time event.
    // A recorded dense decode graph does not contain the host indexer update:
    // qsa_flush() applies it once and clears `active`, so reactivate the
    // record-time pending entries on every dense replay.  Without this the
    // pool stops advancing after the first token and the selector sees a stale
    // ring/pool when a short prompt later crosses idx_top_k.
    if (q4x_.qsa.on) {
        const bool dense_replay = q4_dec_ready_ && !q4_dec_sparse_;
        for (auto & p : q4x_.qsa.pending) {
            if (dense_replay && p.L && !p.active) {
                p.active = true;
                p.n_tok = n_tok;
                p.inf = inf;
                // The recorded graph's copy node already carries the device
                // k-only projection when that was the capture path; do not fall
                // back to a host k_proj over the raw-key staging.
                p.ik_ready = p.dev_kpf;
            }
            if (p.active) {
                p.pos[0] = inf->pos[0];
                p.slot[0] = inf->slot[0];
                p.has_ev = false;
            }
        }
    }
}

void engine::q4_dec_epilogue(int n_tok) {
    q4_ple_commit(n_tok);
    qsa_flush();
}

void engine::q4_replay_decode_graphs(int n_tok) {
    static const bool st = si::env::flag("PF_Q4_STEP_TIME");
    auto now = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    const double t0 = st ? now() : 0.0;
    struct rusage g_ru0 {};
    if (st) {
        getrusage(RUSAGE_THREAD, &g_ru0);
    }
    q4_dec_prologue(n_tok);
    const double t1 = st ? now() : 0.0;
    for (size_t i = 0; i < q4_dec_.size(); i++) {
        md_cmd_graph & mg = q4_dec_[i];
        const double p0 = st ? now() : 0.0;
        dev_queue(mg.ph.dev).ext_oneapi_graph(*mg.e);
        if (i + 1 < q4_dec_.size()) {
            const int nd = q4_dec_[i + 1].ph.dev;
            if (nd != mg.ph.dev) {
                q4_handoff_res(mg.ph.dev, nd, n_tok);
            }
        }
        if (st) {
            si::logf("[q4step] graph phase %zu dev=%d layers=%d..%d embed=%d head=%d span=%.2f ms\n", i, mg.ph.dev,
                    mg.ph.l0, mg.ph.l1, (int)mg.ph.embed, (int)mg.ph.head, now() - p0);
        }
    }
    const double t2 = st ? now() : 0.0;
    const bool head_split_replay = q4x_.q4_head_split_ && q4x_.q4_head_split_ready_ && !q4x_.q4_verify_on_
                                   && n_tok == 1 && !cpu_mode && !si::env::flag("PF_Q4_DUMP");
    // The head-split submit blocks on the final mixer D2H, so all phase graphs
    // have completed when it returns.  The host PLE commit and deferred QSA
    // flush can then run while the two head GEMVs are in flight, instead of
    // serializing after sync_all (the direct path already overlaps them).
    static const bool epi_overlap = si::env::i32("PF_Q4_EPI_OVERLAP", 1) != 0;
    const bool overlap_epi = head_split_replay && epi_overlap;
    if (head_split_replay) {
        q4_head_split_submit(n_tok);
        if (overlap_epi) {
            q4_dec_epilogue(n_tok);
        }
    }
    if (multi_dev) {
        sync_all();
    } else {
        be_of(0).synchronize();
    }
    if (head_split_replay) {
        q4_head_split_finish();
    }
    const double t3 = st ? now() : 0.0;
    if (!overlap_epi) {
        q4_dec_epilogue(n_tok);
    }
    if (st) {
        struct rusage ru1 {};
        getrusage(RUSAGE_THREAD, &ru1);
        const double cpu_ms = ((double)(ru1.ru_utime.tv_sec - g_ru0.ru_utime.tv_sec) * 1e3
                               + (double)(ru1.ru_utime.tv_usec - g_ru0.ru_utime.tv_usec) * 1e-3)
                              + ((double)(ru1.ru_stime.tv_sec - g_ru0.ru_stime.tv_sec) * 1e3
                                 + (double)(ru1.ru_stime.tv_usec - g_ru0.ru_stime.tv_usec) * 1e-3);
        si::logf("[q4step] graph n=%d prologue=%.2f enqueue=%.2f drain=%.2f epilogue=%.2f total=%.2f cpu=%.2f ms\n",
                n_tok, t1 - t0, t2 - t1, t3 - t2, now() - t3, now() - t0, cpu_ms);
    }
}

void engine::q4_hist_report() const {
    auto go = [&](const char * tag, const std::vector<uint64_t> & H, size_t pairs) {
        if (H.empty()) {
            return;
        }
        const int n_layer = m.hp.n_layer, n_expert = m.hp.n_expert;
        std::vector<std::pair<uint64_t, int>> v;
        uint64_t tot = 0;
        for (size_t i = 0; i < H.size(); i++) {
            if (H[i]) {
                v.push_back({H[i], (int)i});
                tot += H[i];
            }
        }
        if (tot == 0) {
            return;
        }
        std::sort(v.begin(), v.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
        si::logf("[q4hist] %s: %zu pairs, %zu/%d slots used, total=%llu\n", tag, pairs, v.size(),
                n_layer * n_expert, (unsigned long long)tot);
        uint64_t cum = 0;
        size_t vi = 0;
        const size_t budgets[] = {1000, 2000, 4000, 6200, 8000, 12000, 16000};
        for (size_t B : budgets) {
            while (vi < v.size() && vi < B) {
                cum += v[vi++].first;
            }
            si::logf("[q4hist]   top-%-5zu %6.2f%%\n", B, 100.0 * (double)cum / (double)tot);
        }
        std::vector<uint64_t> per((size_t)n_layer, 0);
        for (size_t i = 0; i < H.size(); i++) {
            per[i / (size_t)n_expert] += H[i];
        }
        std::sort(per.begin(), per.end(), [](uint64_t a, uint64_t b) { return a > b; });
        auto share = [&](int n) {
            uint64_t c = 0;
            for (int i = 0; i < n && i < n_layer; i++) {
                c += per[(size_t)i];
            }
            return 100.0 * (double)c / (double)tot;
        };
        si::logf("[q4hist]   whole layers: top-8 %.1f%%, top-10 %.1f%%, top-12 %.1f%%\n", share(8),
                share(10), share(12));
        // uniform per-layer slot allocation: R experts kept in every layer
        const int Rs[] = {64, 96, 129, 155, 192, 256};
        for (int R : Rs) {
            uint64_t c = 0;
            for (int il = 0; il < n_layer; il++) {
                std::vector<uint64_t> row(H.begin() + (size_t)il * n_expert,
                                          H.begin() + (size_t)(il + 1) * n_expert);
                std::sort(row.begin(), row.end(), [](uint64_t a, uint64_t b) { return a > b; });
                for (int i = 0; i < R && i < n_expert; i++) {
                    c += row[(size_t)i];
                }
            }
            si::logf("[q4hist]   per-layer R=%-3d %6.2f%%\n", R, 100.0 * (double)c / (double)tot);
        }
    };
    go("prefill", q4x_.q4_hist_pre_, q4x_.q4_hist_pre_pairs_);
    go("decode", q4x_.q4_hist_dec_, q4x_.q4_hist_dec_pairs_);
    const char * cf = si::env::str("PF_Q4_CAL_SAVE");
    if (cf && !q4x_.q4_hist_pre_.empty()) {
        FILE * f = fopen(cf, "wb");
        if (f) {
            std::vector<uint32_t> out(q4x_.q4_hist_pre_.size());
            for (size_t i = 0; i < out.size(); i++) {
                out[i] = (uint32_t)std::min<uint64_t>(q4x_.q4_hist_pre_[i], 0xFFFFFFFFu);
            }
            fwrite(out.data(), sizeof(uint32_t), out.size(), f);
            fclose(f);
            si::logf("[q4hist] saved calibration to %s\n", cf);
        }
    }
}

} // namespace si
