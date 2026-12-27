#include "log.h"

// qwen4exp's arch_ops hooks (see arch/arch_ops.h).  The forward itself stays in
// arch/qwen4exp/forward.cpp and qsa.cpp; these are the entry points the generic
// engine calls from its constructor/destructor and from the forward and
// prefix-cache dispatch sites.
#include "engine.h"
#include "arch/qwen4exp/hparams.h"
#include "arch/qwen4exp/mtp.h"
#include "arch/registry_internal.h"
#include "common/env.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_set>

namespace si {

void arch_ops_registry::q4_setup(engine & e) {
    e.q4_alloc();
}

void arch_ops_registry::q4_prefault(engine & e) {
    e.q4_prefault();
}

void arch_ops_registry::q4_slot_zero(engine & e, int slot) {
    e.q4_zero_state(slot);
}

void arch_ops_registry::q4_hist_report(engine & e) {
    if (!e.q4x_.q4_hist_pre_.empty() || !e.q4x_.q4_hist_dec_.empty()) {
        e.q4_hist_report();
    }
}

// ---- constructor config / teardown / per-slot reset ------------------------

void arch_ops_registry::q4_configure(engine & e, const engine_config & cfg) {
    // The PLE engram budget is a model-profile default (qwen4exp 4096 MB); an
    // explicit --engram-ram-mb / engine_config value still wins.  Resolved after
    // the load, because the profile is selected by the GGUF's architecture.
    e.q4x_.engram_ram_mb_ =
        cfg.engram_ram_mb == engine_config::kEngramRamAuto ? e.mp_->policy.engram_ram_mb_default : cfg.engram_ram_mb;
    // Tail-skip precedence: an explicit --q4-tail-skip / engine_config value
    // wins, else PF_Q4_TAIL_SKIP, else 0 (the exact expert set).  Resolved once
    // here so the forward has no second default at its use site.
    e.q4x_.q4_tail_skip_ = cfg.q4_tail_skip >= 0 ? cfg.q4_tail_skip : si::env::i32("PF_Q4_TAIL_SKIP", 0);
    // Dense prefill attention only runs up to the QSA top-k depth (2048), where
    // the split count (max_nkv+511)/512 caps at 4.  The generic 16-split ceiling
    // sized partials at R*n_head*16*(2+head_dim) = 258 MiB/card, 4x the
    // 64.5 MiB actually reachable, and that wasted memory was blocking full
    // expert residency at 1M context.  QSA's sparse paths use dec_splits (and
    // partials_dec), not this ceiling.
    e.n_splits = std::min(e.n_splits, 4);
}

void arch_ops_registry::q4_destroy(engine & e) {
    // The routing diagnostic used to run before this block (the destructor's
    // generic hist_report call); keep that order here so the print sequence is
    // unchanged.  The row sets hist_report to null so it is not printed twice.
    q4_hist_report(e);
    const size_t engram_hits = e.q4x_.engram_cache_.hits();
    const size_t engram_misses = e.q4x_.engram_cache_.misses();
    if (engram_hits + engram_misses > 0) {
        si::logf("[q4] engram cache: %zu hits / %zu misses (%.1f%% hit rate)\n", engram_hits, engram_misses,
                100.0 * (double)engram_hits / (double)(engram_hits + engram_misses));
    }
    e.q4x_.engram_cache_.release();
    if (e.q4x_.q4_head_split_ready_) {
        auto fh = [&](auto * p) {
            if (p) {
                sycl::free(p, e.q);
            }
        };
        fh(e.q4x_.q4_head_mixed_host_);
        fh(e.q4x_.q4_head_am_host_lo_);
        fh(e.q4x_.q4_head_am_host_hi_);
        fh(e.q4x_.q4_head_amv_host_lo_);
        fh(e.q4x_.q4_head_amv_host_hi_);
        e.q4x_.q4_head_mixed_host_ = nullptr;
        e.q4x_.q4_head_am_host_lo_ = nullptr;
        e.q4x_.q4_head_am_host_hi_ = nullptr;
        e.q4x_.q4_head_amv_host_lo_ = nullptr;
        e.q4x_.q4_head_amv_host_hi_ = nullptr;
        if (e.multi_dev && e.dev_queues_.size() >= 2 && e.dev_queues_[0] && e.dev_queues_[1]) {
            auto fd = [&](auto * p, int d) {
                if (p) {
                    sycl::free(p, *e.dev_queues_[(size_t)d]);
                }
            };
            fd(e.q4x_.q4_head_mixed_hi_, 1);
            fd(e.q4x_.q4_head_logits_lo_, 0);
            fd(e.q4x_.q4_head_logits_hi_, 1);
            fd(e.q4x_.q4_head_am_idx_lo_, 0);
            fd(e.q4x_.q4_head_am_idx_hi_, 1);
            fd(e.q4x_.q4_head_am_val_lo_, 0);
            fd(e.q4x_.q4_head_am_val_hi_, 1);
        }
        e.q4x_.q4_head_mixed_hi_ = nullptr;
        e.q4x_.q4_head_logits_lo_ = nullptr;
        e.q4x_.q4_head_logits_hi_ = nullptr;
        e.q4x_.q4_head_am_idx_lo_ = nullptr;
        e.q4x_.q4_head_am_idx_hi_ = nullptr;
        e.q4x_.q4_head_am_val_lo_ = nullptr;
        e.q4x_.q4_head_am_val_hi_ = nullptr;
        e.q4x_.q4_head_split_ready_ = false;
        e.q4x_.q4_head_split_ = false;
    }
    if (e.q4x_.q4_ple_raw_) {
        const int rd = e.q4x_.q4_ple_raw_dev_ < 0 ? 0 : e.q4x_.q4_ple_raw_dev_;
        sycl::free(e.q4x_.q4_ple_raw_, e.dev_queue(rd));
        e.q4x_.q4_ple_raw_ = nullptr;
        e.q4x_.q4_ple_raw_dev_ = -1;
        e.q4x_.q4_ple_key_bytes_ = 0;
    }
    // Drain any deferred prefill / queued copies before releasing the buffers
    // they read.  The generic destructor runs after this hook, so complete the
    // prefilling here or it could submit against freed q4 buffers.
    e.prefill_flush();
    e.sync_all();
    q4_mtp_gpu_cache_free(e);
    for (auto & uq : e.q4x_.q4_up_q_) {
        if (uq) {
            uq->wait();
        }
    }
    // Recorded command graphs hold pointers into q4x_ buffers; drop them
    // before those buffers are freed.
    e.q4_dec_.clear();
    e.q4_dec_ready_ = false;
    e.q4_dec_state_ = 2;
    e.q4_dec_phases_.clear();
    e.md_dec_.clear();
    e.vf_dec_.clear();
    std::vector<const void *> host_freed;
    for (void * p : e.q4x_.q4_owned_) {
        std::free(p);
    }
    e.q4x_.q4_owned_.clear();
    for (void * p : e.q4x_.q4_host_usm_) {
        host_freed.push_back(p);
        sycl::free(p, e.q);
    }
    e.q4x_.q4_host_usm_.clear();
    for (float *& p : e.q4x_.q4_pp_res_) {
        if (p) {
            sycl::free(p, e.q);
            p = nullptr;
        }
    }
    e.q4x_.q4_pp_res_elems_ = 0;
    for (auto & pr : e.q4x_.q4_pin_src_) {
        sycl::free(pr.first, e.dev_queue(pr.second));
    }
    e.q4x_.q4_pin_src_.clear();
    for (auto & st : e.q4x_.qsa.stage) {
        sycl::queue & qd = e.dev_queue(st.dev < 0 ? 0 : st.dev);
        auto fq = [&](float * p) {
            if (p) {
                sycl::free(p, qd);
            }
        };
        fq(st.mixed);
        fq(st.iq);
        fq(st.ik);
        for (uint8_t * p : {st.sbk, st.sbv, st.sbsk, st.sbsv}) {
            if (p) {
                sycl::free(p, qd);
            }
        }
    }
    e.q4x_.qsa.stage.clear();
    for (auto & hs : e.q4x_.qsa.host_stage) {
        sycl::queue & qd = e.dev_queue(hs.dev < 0 ? 0 : hs.dev);
        if (hs.out_pending) {
            hs.out_ev.wait();
            hs.out_pending = false;
        }
        if (hs.q) {
            sycl::free(hs.q, qd);
        }
        if (hs.out) {
            sycl::free(hs.out, qd);
        }
    }
    e.q4x_.qsa.host_stage.clear();
    for (auto & b : e.q4x_.qsa.idx_dev_buf) {
        if (b.q) {
            sycl::free(b.q, e.dev_queue(b.dev < 0 ? 0 : b.dev));
        }
        if (b.k) {
            sycl::free(b.k, e.dev_queue(b.dev < 0 ? 0 : b.dev));
        }
    }
    e.q4x_.qsa.idx_dev_buf.clear();
    e.qsa_idx_slot_release_all();
    for (auto & sn : e.q4x_.qsa.mtp_snap) {
        sycl::queue & qd = e.dev_queue(sn.dev < 0 ? 0 : sn.dev);
        if (sn.pre_ring) {
            sycl::free(sn.pre_ring, qd);
        }
        if (sn.kraw) {
            sycl::free(sn.kraw, qd);
        }
    }
    e.q4x_.qsa.mtp_snap.clear();
    e.q4x_.qsa.selftest_save.layers.clear();
    e.q4x_.qsa.selftest_save.active = false;
    for (auto & h : e.q4x_.qsa.handoff) {
        if (h.stage) {
            sycl::free(h.stage, e.dev_queue(h.dev < 0 ? 0 : h.dev));
        }
    }
    e.q4x_.qsa.handoff.clear();
    for (auto & d : e.q4x_.qsa.dev) {
        sycl::queue & qd = e.dev_queue(d.dev < 0 ? 0 : d.dev);
        if (d.ck) {
            sycl::free(d.ck, qd);
        }
        if (d.cv) {
            sycl::free(d.cv, qd);
        }
        if (d.cks) {
            sycl::free(d.cks, qd);
        }
        if (d.cvs) {
            sycl::free(d.cvs, qd);
        }
        if (d.pool_stage) {
            sycl::free(d.pool_stage, qd);
        }
        if (d.poolf) {
            sycl::free(d.poolf, qd);
        }
        if (d.dsel) {
            sycl::free(d.dsel, qd);
        }
        if (d.dcounts) {
            sycl::free(d.dcounts, qd);
        }
        if (d.tab) {
            sycl::free(d.tab, qd);
        }
        if (d.htab) {
            sycl::free(d.htab, qd);
        }
        if (d.scores) {
            sycl::free(d.scores, qd);
        }
        if (d.dpools) {
            sycl::free(d.dpools, qd);
        }
        if (d.thist) {
            sycl::free(d.thist, qd);
        }
        if (d.tpref) {
            sycl::free(d.tpref, qd);
        }
        if (d.trem) {
            sycl::free(d.trem, qd);
        }
        if (d.tcnt) {
            sycl::free(d.tcnt, qd);
        }
        if (d.r_scores) {
            sycl::free(d.r_scores, qd);
        }
        if (d.r_pools) {
            sycl::free(d.r_pools, qd);
        }
    }
    e.q4x_.qsa.dev.clear();
    for (auto & x : e.q4x_.qsa.aux) {
        sycl::queue & qd = e.dev_queue(x.dev < 0 ? 0 : x.dev);
        if (x.hsel) {
            sycl::free(x.hsel, qd);
        }
        if (x.hcnt) {
            sycl::free(x.hcnt, qd);
        }
        if (x.sinfo) {
            sycl::free(x.sinfo, qd);
        }
        for (int k = 0; k < 2; k++) {
            if (x.dsel_stage[k]) {
                sycl::free(x.dsel_stage[k], qd);
            }
        }
    }
    e.q4x_.qsa.aux.clear();
    // ---- qwen4exp trunk/scratch allocations ---------------------------------
    // These used to be left to process exit: an engine destroyed and rebuilt
    // leaked ~119 MB of device scratch per card, the PLE host buffers
    // (~118 MB pinned), the host fallback scratch and the bank's device
    // planes.  Release them while the queues are
    // alive and leave the generic act_set aliases null so ~engine's own loop
    // does not double-free b.xn/b.gate.
    auto qfree_for = [&](int d) -> sycl::queue & {
        if (!e.multi_dev || d < 0 || d >= (int)e.dev_kind_.size() || e.dev_kind_[(size_t)d] == 1) {
            return e.q;
        }
        return e.dev_queue(d);
    };
    for (size_t d = 0; d < e.q4x_.q4b_.size(); d++) {
        qwen4exp_state::q4_bufs & b = e.q4x_.q4b_[d];
        if (d < e.as_.size()) {
            engine::act_set & a = e.as_[d];
            if (a.qkv == b.xn) a.qkv = nullptr;
            if (a.qbuf == b.xn) a.qbuf = nullptr;
            if (a.partials == b.gate) a.partials = nullptr;
            if (a.partials_dec == b.gate) a.partials_dec = nullptr;
            if (a.conv_out == b.gate) a.conv_out = nullptr;
        }
        sycl::queue & qd = qfree_for((int)d);
        auto fd = [&](auto * p) {
            if (p) {
                sycl::free(p, qd);
            }
        };
        fd(b.res);
        fd(b.res_alt);
        fd(b.xn);
        fd(b.gate);
        fd(b.mixed);
        fd(b.block);
        fd(b.lo);
        fd(b.inj);
        fd(b.segs);
        if (b.host_segs) {
            sycl::free(b.host_segs, e.q);
        }
        fd(b.router_logits);
        fd(b.router_ids);
        fd(b.router_wts);
        fd(b.info_dev);
        fd(b.gdn_bg);
        fd(b.gdn_dpas);
        fd(b.vfy_xq);
        fd(b.vfy_asa);
        fd(b.gdn_bar);
        fd(b.hc_xq);
        fd(b.hc_asa);
        fd(b.hc_xq_up);
        fd(b.hc_asa_up);
        fd(b.hc_scale);
        fd(b.hc_inj_part);
        fd(b.hc_coop_bar);
        for (float * p : b.hc_inject_f32) {
            if (p) {
                sycl::free(p, qd);
            }
        }
        for (float * p : b.hc_inject_f32_t) {
            if (p) {
                sycl::free(p, qd);
            }
        }
        for (uint16_t * p : b.hc_down_sc_t) {
            if (p) {
                sycl::free(p, qd);
            }
        }
        b = {};
    }
    e.q4x_.q4b_.clear();
    for (size_t d = 0; d < e.q4x_.q4_up_stage_.size(); d++) {
        if (e.q4x_.q4_up_stage_[d]) {
            sycl::free(e.q4x_.q4_up_stage_[d], qfree_for((int)d));
        }
    }
    e.q4x_.q4_up_stage_.clear();
    // Bank layer planes are per device; a mirror layer's pointers are in
    // q4_host_usm_ (already freed) and shared sm maps appear once per device.
    {
        std::vector<std::unordered_set<const void *>> seen(1 + e.q4x_.q4b_.size());
        if (e.multi_dev && e.dev_kind_.size() + 1 > seen.size()) {
            seen.resize(e.dev_kind_.size() + 1);
        }
        for (int il = 0; il < e.m.hp.n_layer && il < (int)e.q4x_.q4_bank_layer_.size(); il++) {
            qwen4exp_state::q4_bank_t & b = e.q4x_.q4_bank_layer_[(size_t)il];
            int d = e.multi_dev && il < (int)e.layer_dev_.size() ? e.layer_dev_[(size_t)il] : 0;
            if (d < 0) d = 0;
            if ((size_t)d + 1 > seen.size()) {
                seen.resize((size_t)d + 1);
            }
            sycl::queue & qd = qfree_for(d);
            auto release = [&](void * p) {
                if (!p) {
                    return;
                }
                for (const void * h : host_freed) {
                    if (h == p) {
                        return;
                    }
                }
                if (seen[(size_t)d].insert(p).second) {
                    sycl::free(p, qd);
                }
            };
            release(b.g);
            release(b.u);
            release(b.d);
            release(b.d_i8);
            release(b.sm);
            release(b.sm2);
        }
    }
    e.q4x_.q4_bank_layer_.clear();
    auto fh = [&](auto * p) {
        if (p) {
            sycl::free(p, e.q);
        }
    };
    fh(e.q4x_.q4_host_res_);
    fh(e.q4x_.q4_host_mix_);
    fh(e.q4x_.q4_host_out_);
    fh(e.q4x_.q4_moe_logits_);
    fh(e.q4x_.q4_moe_wts_);
    fh(e.q4x_.q4_moe_acc_);
    fh(e.q4x_.q4_miss_acc_);
    fh(e.q4x_.q4_moe_sh_);
    fh(e.q4x_.q4_moe_shout_);
    fh(e.q4x_.q4_moe_ids_);
    e.q4x_.q4_host_res_ = e.q4x_.q4_host_mix_ = e.q4x_.q4_host_out_ = nullptr;
    e.q4x_.q4_moe_logits_ = e.q4x_.q4_moe_wts_ = e.q4x_.q4_moe_acc_ = nullptr;
    e.q4x_.q4_miss_acc_ = e.q4x_.q4_moe_sh_ = e.q4x_.q4_moe_shout_ = nullptr;
    e.q4x_.q4_moe_ids_ = nullptr;
    fh(e.q4x_.q4_ple_hist_);
    fh(e.q4x_.q4_ple_nhist_);
    fh(e.q4x_.q4_ple_emb_);
    fh(e.q4x_.q4_ple_key_);
    fh(e.q4x_.q4_ple_val_);
    fh(e.q4x_.q4_ple_gate_);
    fh(e.q4x_.q4_ple_a_);
    fh(e.q4x_.q4_ple_b_);
    fh(e.q4x_.q4_ple_prev_);
    fh(e.q4x_.q4_ple_wdev_);
    e.q4x_.q4_ple_hist_ = nullptr;
    e.q4x_.q4_ple_nhist_ = nullptr;
    e.q4x_.q4_ple_emb_ = e.q4x_.q4_ple_key_ = e.q4x_.q4_ple_val_ = nullptr;
    e.q4x_.q4_ple_gate_ = e.q4x_.q4_ple_a_ = e.q4x_.q4_ple_b_ = nullptr;
    e.q4x_.q4_ple_prev_ = nullptr;
    e.q4x_.q4_ple_wdev_ = nullptr;
    e.q4x_.q4_ple_wdev_ready_ = false;
    // moe_dpas.cpp keeps per-queue scratch keyed by the queue address; free it
    // while the queues are still alive (duplicates are safe - release is
    // idempotent).
    moe_dpas_release(e.q);
    moe_dpas_ocl_release(e.q);
    for (sycl::queue * pq : e.dev_queues_) {
        if (pq) {
            moe_dpas_release(*pq);
            moe_dpas_ocl_release(*pq);
        }
    }
}

void arch_ops_registry::q4_reset_extra(engine & e) {
    if (e.q4x_.q4_ple_hist_) {
        const int hist_rows = (q4_hp(e.m.hp).ple_conv - 1) * q4_hp(e.m.hp).ple_ngram;
        const int hc_dim = q4_hp(e.m.hp).hc_mult * e.m.hp.n_embd;
        std::memset(e.q4x_.q4_ple_hist_, 0, (size_t)e.state_slots_ * hist_rows * hc_dim * sizeof(float));
        std::memset(e.q4x_.q4_ple_nhist_, 0, (size_t)e.state_slots_ * sizeof(int32_t));
        for (int i = 0; i < e.state_slots_ * 8; i++) {
            e.q4x_.q4_ple_prev_[i] = q4_hp(e.m.hp).ple_eos;
        }
    }
}

// ---- forward dispatch ------------------------------------------------------

std::vector<int> arch_ops_registry::q4_mtp_generate_op(engine & e, const std::vector<int> & prompt,
                                                     const gen_params & gp, const std::function<bool(int)> & cb) {
    return q4_mtp_generate(e, prompt, gp, cb, nullptr);
}

void arch_ops_registry::q4_prefill_text(engine & e, const std::vector<int> & toks, int slot, int n, int start,
                                        prefill_watch * watch) {
    e.q4_prefill_text(toks, slot, n, start, watch);
}

void arch_ops_registry::q4_score_prefill(engine & e, const std::vector<int> & toks) {
    e.q4_prefill_text(toks, 0, (int)toks.size(), 0, nullptr);
}

void arch_ops_registry::q4_prefill_mm(engine & e, const mm_prompt & p, int slot) {
    e.q4_prefill_mm(p, slot);
}

void arch_ops_registry::q4_decode_batch(engine & e, const int32_t * tokens, const int32_t * poss,
                                        const int32_t * slots, int n_rows) {
    e.prefill_flush();
    e.pf_info_ = nullptr;
    e.d_info->pc_active = 0;
    e.d_info->n_rows = n_rows;
    e.d_info->tpb = 1;
    e.d_info->n_real = 1;
    // generate_mm writes the single decode row's M-RoPE position just before
    // this call (an image's RoPE position is not the token index).  Keep it
    // for that loop; every text-only caller resets step_info or prefills
    // through q4_prefill_text, which clears mrope_on.
    e.d_info->mrope_on = e.mm_decode_rope_ ? 1 : 0;
    e.d_info->img_embd = nullptr;
    for (int r = 0; r < kMaxB; r++) {
        e.d_info->pos[r] = (r < n_rows) ? poss[r] : 0;
        e.d_info->slot[r] = (r < n_rows) ? slots[r] : (r % kMaxB);
        e.d_info->active[r] = (r < n_rows) ? 1 : 0;
        e.d_info->tokens[r] = (r < n_rows) ? tokens[r] : 0;
        e.d_info->n_real_row[r] = 1;
    }
    // PF_Q4_DEC_GRAPH: replay the recorded per-device decode graphs instead of
    // the direct forward.  The graph is only usable while the shape stays in
    // the recorded regime (one row, dense-equivalent QSA); a build failure or a
    // later crossing falls back to the direct path.
    if (e.q4_decode_graph_usable(n_rows, poss[0], slots[0])) {
        if (e.q4_dec_state_ == 0) {
            e.q4_build_decode_graphs();
        }
        if (e.q4_dec_state_ == 1) {
            e.q4_replay_decode_graphs(n_rows);
            return;
        }
    }
    e.q4_forward(0, n_rows, true);
}

std::vector<float> arch_ops_registry::q4_run_head(engine & e) {
    e.q.memcpy(e.h_logits, e.d_logits, (size_t)e.m.hp.n_vocab * 4).wait();
    if (const char * dp = si::env::str("PF_DUMP_Q4LOG")) {
        if (FILE * fp = fopen(dp, "wb")) {
            fwrite(e.h_logits, sizeof(float), (size_t)e.m.hp.n_vocab, fp);
            fclose(fp);
        }
        int top[5] = {0};
        for (int i = 0; i < e.m.hp.n_vocab; i++) {
            for (int j = 0; j < 5; j++) {
                if (e.h_logits[i] > e.h_logits[top[j]] || (j == 0 && i == 0)) {
                    for (int k = 4; k > j; k--) {
                        top[k] = top[k - 1];
                    }
                    top[j] = i;
                    break;
                }
            }
        }
        si::logf("[q4] top5:");
        for (int j = 0; j < 5; j++) {
            si::logf(" %d(%.4f)", top[j], e.h_logits[top[j]]);
        }
        si::logf("\n");
    }
    return std::vector<float>(e.h_logits, e.h_logits + e.m.hp.n_vocab);
}

// ---- prefix-cache checkpoint extras ---------------------------------------

size_t arch_ops_registry::q4_pc_extra_floats(engine & e, int depth_blocks) {
    return e.q4_pc_extra_floats(depth_blocks);
}

void arch_ops_registry::q4_pc_serialize(engine & e, float * out, int st, int depth) {
    const hparams & hp = e.m.hp;
    const qwen4exp_hparams & qh = q4_hp(hp);
    float * w = out;
    if (e.q4x_.q4_ple_present_ && st >= 0 && (size_t)st < e.q4x_.q4_pc_ple_.size()) {
        const int hist_rows = (qh.ple_conv - 1) * qh.ple_ngram;
        const int hc_dim = qh.hc_mult * hp.n_embd;
        const qwen4exp_state::q4_pc_ple_state & p = e.q4x_.q4_pc_ple_[(size_t)st];
        if (p.valid && p.hist.size() == (size_t)hist_rows * (size_t)hc_dim) {
            std::memcpy(w, p.hist.data(), p.hist.size() * sizeof(float));
        } else {
            std::memset(w, 0, (size_t)hist_rows * (size_t)hc_dim * sizeof(float));
        }
        w += (size_t)hist_rows * (size_t)hc_dim;
        for (int j = 0; j < 8; j++) {
            w[j] = (size_t)j < p.prev.size() ? (float)p.prev[(size_t)j] : (float)qh.ple_eos;
        }
        w += 8;
        *w++ = (float)(p.valid ? p.nhist : 0);
    }
    if (e.q4x_.qsa.on && depth > 0) {
        const int id = qh.idx_head_dim;
        const int kp = qh.idx_kpool > 1 ? qh.idx_kpool : 4;
        const size_t np = (size_t)(depth * kBlockSize) / (size_t)kp;
        for (int a = 0; a < e.attn_layers(); a++) {
            const qwen4exp_state::q4_pc_qsa_state * q =
                st >= 0 && (size_t)st < e.q4x_.q4_pc_qsa_.size() ? &e.q4x_.q4_pc_qsa_[(size_t)st] : nullptr;
            if (q && a < (int)q->pool.size() && q->pool[(size_t)a].size() >= np * (size_t)id) {
                std::memcpy(w, q->pool[(size_t)a].data(), np * (size_t)id * sizeof(float));
            } else {
                std::memset(w, 0, np * (size_t)id * sizeof(float));
            }
            w += np * (size_t)id;
            if (q && a < (int)q->ring.size() && q->ring[(size_t)a].size() >= (size_t)kp * (size_t)id) {
                std::memcpy(w, q->ring[(size_t)a].data(), (size_t)kp * (size_t)id * sizeof(float));
            } else {
                std::memset(w, 0, (size_t)kp * (size_t)id * sizeof(float));
            }
            w += (size_t)kp * (size_t)id;
        }
    }
}

void arch_ops_registry::q4_pc_deserialize(engine & e, const float * in, int st, int depth_blocks) {
    if ((size_t)st >= e.q4x_.q4_pc_ple_.size()) {
        return;
    }
    const hparams & hp = e.m.hp;
    const qwen4exp_hparams & qh = q4_hp(hp);
    const float * r = in;
    if (e.q4x_.q4_ple_present_) {
        const int hist_rows = (qh.ple_conv - 1) * qh.ple_ngram;
        const int hc_dim = qh.hc_mult * hp.n_embd;
        qwen4exp_state::q4_pc_ple_state & p = e.q4x_.q4_pc_ple_[(size_t)st];
        p.hist.assign(r, r + (size_t)hist_rows * (size_t)hc_dim);
        r += (size_t)hist_rows * (size_t)hc_dim;
        p.prev.resize(8);
        for (int j = 0; j < 8; j++) {
            p.prev[(size_t)j] = (int32_t)r[j];
        }
        r += 8;
        p.nhist = (int32_t)(*r++);
        p.valid = true;
    }
    if (e.q4x_.qsa.on && depth_blocks > 0) {
        const int id = qh.idx_head_dim;
        const int kp = qh.idx_kpool > 1 ? qh.idx_kpool : 4;
        const size_t np = (size_t)(depth_blocks * kBlockSize) / (size_t)kp;
        qwen4exp_state::q4_pc_qsa_state & q = e.q4x_.q4_pc_qsa_[(size_t)st];
        q.pool.resize((size_t)e.attn_layers());
        q.ring.resize((size_t)e.attn_layers());
        for (int a = 0; a < e.attn_layers(); a++) {
            q.pool[(size_t)a].assign(r, r + np * (size_t)id);
            r += np * (size_t)id;
            q.ring[(size_t)a].assign(r, r + (size_t)kp * (size_t)id);
            r += (size_t)kp * (size_t)id;
        }
        q.valid = true;
    }
}

void arch_ops_registry::q4_pc_restore(engine & e, int slot, int st, int depth_blocks) {
    e.q4_pc_restore(slot, st, depth_blocks);
}

void arch_ops_registry::q4_pc_clear(engine & e, int st) {
    e.q4_pc_clear(st);
}

void arch_ops_registry::q4_pc_resume_prefixes(engine & e, std::vector<int> & prefixes, int L) {
    prefixes.push_back(0);
    // Only the model's cold chunk grid is resumable: resuming inside a chunk
    // (for example at the complete-block end of the final partial chunk) would
    // replay the suffix with a different batch M than a cold run.
    const int ch = e.pc_chunk_tokens() > 0 ? e.pc_chunk_tokens() : (kMaxB * kMaxT);
    for (int ppos = 0; ppos < L; ppos += ch) {
        if (ppos + ch < L) {
            prefixes.push_back(ppos + ch);
        } else {
            break;
        }
    }
    prefixes.push_back(L);
}

bool arch_ops_registry::q4_pc_block_aligned_capture(engine & e) {
    (void)e;
    // qwen4exp's own chunker only resumes exactly at a cold chunk
    // boundary, so it keeps the old "the batch must end on a block
    // boundary" rule; its final partial chunk captures nothing.
    return true;
}

} // namespace si
