#include "log.h"

#include "engine.h"
#include "prefill_progress.h"
#include "tg_progress.h"
#include "device/device_profile.h"
#include "device/h2d_probe.h"
#include "device/device_select.h"
#include "model_profile.h"
#include "quant.h"
#include "common/w4.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <sys/mman.h>
#include <unordered_map>
#include <unordered_set>
#include "common/env.h"
#include "common/yarn.h"
#include "cpu_types.h"

namespace si {

// PF_DP4A is a per-card default with an explicit env override in BOTH
// directions.  si::dev::profile_flag only lets env=0 beat a true default
// (it cannot force a card whose profile measured 0 back on), so read the env
// directly here and fall back to the queue's profile.
static bool dp4a_enabled(const sycl::queue & q) {
    if (const char * e = si::env::str("PF_DP4A")) {
        return atoi(e) != 0;
    }
    return si::dev::for_queue(q).wt.dp4a != 0;
}

// Fixed (non-routed-expert) weight bytes of one layer, used only to price the
// dense part when the auto layer split is tilted by the measured H2D bandwidth.
// The model's standard linear weights plus the architecture extras' dense
// matmuls; norms/tables are small and do not change the layer-vs-slot trade.
static size_t layer_fixed_weight_bytes(layer_t & L) {
    size_t b = 0;
    auto add = [&](const wt & t) {
        if (t.data) {
            b += model::tensor_bytes(t);
        }
    };
    layer_t::wl out[7];
    const int nw = L.lay_wts(out, false);
    for (int i = 0; i < nw; i++) {
        if (out[i].w) {
            add(*out[i].w);
        }
    }
    if (L.recurrent) {
        add(L.ssm_beta);
        add(L.ssm_alpha);
    }
    if (L.extras) {
        L.extras->visit_dense_wts([&](const wt & w) { add(w); });
    }
    return b;
}

static double device_mem_bytes(const sycl::device & d) {
    try {
        return (double)d.get_info<sycl::info::device::global_mem_size>();
    } catch (...) {
        return 0.0;
    }
}

static std::string h2d_probe_desc(const si::dev::h2d_probe_result & p) {
    // The sysfs link width/speed is intentionally not logged as a link fact: an
    // idle A770 reports x1 / 2.5 GT/s even after the copy probe, while the
    // measured H2D rate is the quantity the split actually uses.
    if (p.pci_address.empty()) {
        return {};
    }
    return "pci " + p.pci_address;
}

// PF_LOAD_TIME: a one-line-per-phase wall-clock breakdown of engine startup.
// The engine constructor is the whole startup (GGUF parse/bind, the int8
// conversion + primitive creation, H2D, plans and graph capture), so without
// this the only observable is the CLI's total and every optimisation is a guess
// at which phase moved.  Off by default; the stamps are just clock reads.
struct load_timer {
    bool on = si::env::flag("PF_LOAD_TIME");
    std::chrono::steady_clock::time_point first, last;
    load_timer() : first(std::chrono::steady_clock::now()) {
        last = first;
    }
    void lap(const char * what) {
        if (!on) {
            return;
        }
        const auto now = std::chrono::steady_clock::now();
        si::logf("[load] %-30s %8.1f ms\n", what,
                std::chrono::duration<double, std::milli>(now - last).count());
        last = now;
    }
    void total(const char * what) {
        if (!on) {
            return;
        }
        const auto now = std::chrono::steady_clock::now();
        si::logf("[load] %-30s %8.1f ms\n", what,
                std::chrono::duration<double, std::milli>(now - first).count());
        last = now;
    }
};

// Resolve the requested device: -1 = auto from PF_DEVICE (default gpu),
// 0/1 = gpu/cpu.  Kept independent of the queue so a CPU build on a machine
// without a SYCL CPU device still reports cpu while using a GPU context purely
// for host-USM allocation.
static int resolve_device(int device, const std::string & layer_map) {
    // an all-cpu --layer-map is just the CPU backend: without this the primary
    // queue would be a GPU queue while every layer (and the head/embed) runs on
    // the CPU backend, which corrupts the decode path (the prefill happened to
    // survive, the single-token decode did not)
    if (!layer_map.empty() && layer_map.find("gpu") == std::string::npos) {
        return 1;
    }
    if (device >= 0) {
        return device ? 1 : 0;
    }
    if (const char * e = si::env::str("PF_DEVICE")) {
        if (strcmp(e, "cpu") == 0 || strcmp(e, "host") == 0 || strcmp(e, "1") == 0) {
            return 1;
        }
    }
    return 0;
}

// enable_profiling so an event's command_start / command_end carry real device
// timestamps.  Without it every query returns 0, which is why the DFlash2 draft
// block forward had no valid per-op attribution: on an in-order queue a launch
// only blocks when the queue is full, so host-side timers charge an op with
// whichever one happens to wait next, and no-op A/B cannot repair it (removing
// the heavy kernels just lets the queue drain with nothing blocking).  A barrier
// pair's interval is the sound measurement there - submit a barrier at each
// boundary and read the interval after one wait.
//
// On oneAPI 2026.2 this property is NOT free: a launch on a profiling-enabled
// in-order queue costs 0.133 ms instead of 0.0055 ms (24x), and the mode-2
// prefill submits ~1e5 kernels individually, which measured a 6.5x prefill
// regression (700 tok/s -> 108 tok/s on the 35B / 2x A770).  Decode replays a
// recorded command graph and is unaffected, which is why only prefill paid.
// The device-timeline diagnostics therefore enable it for their own run; a
// plain run leaves it off.  PF_QUEUE_PROF=1 forces it on (a new probe),
// PF_QUEUE_PROF=0 forces it off (the diagnostics cannot run).
static bool queue_profiling_enabled() {
    static const bool on = [] {
        if (const char * e = si::env::str("PF_QUEUE_PROF")) {
            return !(e[0] == '0' && e[1] == '\0');
        }
        return si::env::flag("PF_DFLASH_SEGTIME") || si::env::flag("PF_Q4_SEGTIME") ||
               si::env::flag("PF_Q4_SHTIME") || si::env::flag("PF_Q4_PLEGPU_TIME") ||
               si::env::flag("PF_Q4_KTIME") || si::env::flag("PF_Q4_HEAD_TIME");
    }();
    return on;
}

static const sycl::property_list in_order_prof =
    queue_profiling_enabled()
        ? sycl::property_list{sycl::property::queue::in_order(),
                              sycl::property::queue::enable_profiling{}}
        : sycl::property_list{sycl::property::queue::in_order()};

static sycl::queue make_queue(int device_req, sycl::context * ctx) {
    if (device_req == 1) {
        try {
            return sycl::queue(sycl::cpu_selector_v, in_order_prof);
        } catch (...) {
            // no SYCL CPU device available: the queue is only used for
            // host-USM allocation / copies, compute runs on the CPU backend
        }
    }
    if (ctx) {
        // shared multi-GPU context: the primary queue is its first device
        return sycl::queue(*ctx, ctx->get_devices().front(), in_order_prof);
    }
    // Prefer Level Zero when the same card is also visible through OpenCL:
    // the decode command graph is Level Zero only.  See device_select.h.
    return sycl::queue(si::dev::gpu_device(), in_order_prof);
}

// A --layer-map that places layers on two or more distinct GPUs shares one
// context across all enumerated GPUs (USM host allocations are context-scoped).
static std::shared_ptr<sycl::context> make_md_context(const std::string & layer_map) {
    if (layer_map.empty()) {
        return nullptr;
    }
    std::vector<sycl::device> gpus = si::dev::gpu_devices();
    if (gpus.empty()) {
        return nullptr;
    }
    if (gpus.size() < 2) {
        return nullptr;
    }
    // parse "gpu.N" / "gpu" targets and count distinct device indices
    std::vector<int> idx;
    for (size_t p = 0; (p = layer_map.find("gpu", p)) != std::string::npos;) {
        int id = 0;
        if (p + 3 < layer_map.size() && layer_map[p + 3] == '.') {
            id = atoi(layer_map.c_str() + p + 4);
        }
        if (std::find(idx.begin(), idx.end(), id) == idx.end()) {
            idx.push_back(id);
        }
        p += 3;
    }
    if (idx.size() < 2) {
        return nullptr;
    }
    try {
        return std::make_shared<sycl::context>(gpus);
    } catch (...) {
        return nullptr;
    }
}

engine::engine(const engine_config & cfg)
    : device_req(resolve_device(cfg.device, cfg.layer_map)),
      md_ctx_(make_md_context(cfg.layer_map)),
      q(make_queue(device_req, md_ctx_.get())),
      max_seq(cfg.max_seq), max_slots(cfg.max_slots), n_splits(cfg.n_splits), n_blocks(cfg.n_blocks) {
    load_timer lt;
    lt.lap("queue + config init");
    // Resolve this engine's KV storage types before any buffer is sized, and
    // install them as a thread-local scope for the constructor's duration.
    // The process-wide value stays the fallback for the CLI and for code that
    // is not inside an engine.
    {
        const int kk = cfg.kv_k >= 0 ? cfg.kv_k : (int)kv_k_dtype();
        const int vv = cfg.kv_v >= 0 ? cfg.kv_v : (cfg.kv_k >= 0 ? cfg.kv_k : (int)kv_v_dtype());
        if (kk < (int)kv_dtype_t::f32 || kk > (int)kv_dtype_t::i4 || vv < (int)kv_dtype_t::f32 ||
            vv > (int)kv_dtype_t::i4) {
            throw std::runtime_error("engine: invalid KV type");
        }
        kv_k_ = (kv_dtype_t)kk;
        kv_v_ = (kv_dtype_t)vv;
        if (!kv_dtype_mix_ok(kv_k_, kv_v_)) {
            throw std::runtime_error("engine: the K/V storage types cannot be mixed");
        }
    }
    if (cfg.cpu_threads > 0) {
        cpu_set_thread_count(cfg.cpu_threads);
    }
    {
        moe_cache_cfg mc = moe_cache_cfg::from_env(cfg.moe_resident);
        mc.vram_mb = cfg.moe_vram_mb ? cfg.moe_vram_mb : mc.vram_mb;
        mc.ram_mb = cfg.moe_ram_mb ? cfg.moe_ram_mb : mc.ram_mb;
        mc.ram_tier = mc.ram_tier || mc.ram_mb > 0;
        moe_cfg_ = mc;
    }
    // clamp before anything sizes an array: every per-slot stride is built from this
    state_slots_ = std::max(1, std::min(max_slots, kMaxB));
    // YaRN config, resolved now and consumed by build_rope_freqs() once the
    // model's n_rot / rope_base are known.  The env overrides exist so a run can
    // be A/B'd without changing the command line.
    yarn_on_ = cfg.yarn || si::env::flag("PF_YARN");
    yarn_orig_ctx_ = cfg.yarn_orig_ctx > 0 ? cfg.yarn_orig_ctx : si::env::i32("PF_YARN_ORIG_CTX", 0);
    yarn_factor_ = cfg.yarn_factor > 0.0f ? cfg.yarn_factor : si::env::f32("PF_YARN_FACTOR", 0.0f);
    yarn_beta_fast_ = si::env::f32("PF_YARN_BETA_FAST", cfg.yarn_beta_fast);
    yarn_beta_slow_ = si::env::f32("PF_YARN_BETA_SLOW", cfg.yarn_beta_slow);
    yarn_attn_factor_ = si::env::f32("PF_YARN_ATTN_FACTOR", cfg.yarn_attn_factor);
    const std::string & model_path = cfg.model_path;
    std::string layer_map = cfg.layer_map;
    draft_requested_ = !cfg.draft_path.empty();
    // Keep the path on the drafter state: a model-owned forward (inkling2) loads
    // its DSpark drafter from arch setup, where the per-device oneDNN stores and
    // the visit rings already exist.
    dfl.dflash_path_ = cfg.draft_path;
    dev_kind = device_req == 1 ? device_kind::cpu : device_kind::gpu;
    cpu_mode = dev_kind == device_kind::cpu;
    m.load(model_path);
    lt.lap("model::load (gguf+bind)");
    // The profile is selected by the GGUF's exact architecture, so it is valid
    // as soon as load returns.  Resolve it before any policy branch reads it.
    mp_ = m.prof;
    if (!mp_) {
        throw std::runtime_error("model loaded without a model profile");
    }
    aops_ = arch_ops_for(mp_->fwd);
    // A model whose ungraphed attention dequantizes i8 KV per key (qwen4exp)
    // defaults to f16 KV - ~2x on deep decode and prefill, and it makes the
    // depth curve flat instead of decaying (i8 dequant is the decay).  An
    // explicit --kv-type / PF_KV_TYPE always wins.
    if (!(cfg.kv_k >= 0) && !si::env::str("PF_KV_TYPE") && aops_ && aops_->prefer_f16_kv) {
        kv_k_ = kv_dtype_t::f16;
        kv_v_ = kv_dtype_t::f16;
    }
    // Auto KV precision by context, per model size (model profile policy): the
    // tier with the largest min_embd <= n_embd is selected, then the default KV
    // is kept up to its i8_above tokens, i8 above, i4 above i4_above.  So one
    // architecture can scale the 35B (n_embd 2048) to i8/i4 at long context
    // while the 104 GiB model (n_embd 2560) keeps f16.  Explicit --kv-type /
    // PF_KV_TYPE still wins (checked above).
    if (!(cfg.kv_k >= 0) && !si::env::str("PF_KV_TYPE") && mp_) {
        const model_profile::policy_t::kv_ctx_tier * tier = nullptr;
        for (const auto & t : mp_->policy.kv_tiers) {
            if (m.hp.n_embd >= t.min_embd && (tier == nullptr || t.min_embd > tier->min_embd)) {
                tier = &t;
            }
        }
        if (tier) {
            if (tier->i4_above > 0 && max_seq > tier->i4_above) {
                kv_k_ = kv_v_ = kv_dtype_t::i4;
            } else if (tier->i8_above > 0 && max_seq > tier->i8_above) {
                kv_k_ = kv_v_ = kv_dtype_t::i8;
            }
        }
    }
    // Installed only now (after the model profile resolves) so a model that
    // prefers f16 KV can override the shared default, but it must live for the
    // whole engine: kv_block_bytes()/kv_bytes_cap() and the prefix-cache
    // sizing read the thread-local through kv_k_dtype() on this (the
    // constructing) thread, and those are called after the constructor too.
    kv_scope_.emplace(kv_k_, kv_v_);
    // A model whose startup copies tens of GiB into a pinned expert source
    // reads the file more than once; the explicit POSIX_FADV_DONTNEED in
    // page_out_host would evict every byte from the page cache right after it
    // was read, so the next start pays the disk pass again.  The profile says
    // whether to keep the cache; the PTEs are still dropped, so RSS is
    // unchanged.  The env is the A/B.
    m.keep_file_cache = si::env::i32("PF_Q4_KEEPCACHE", mp_->policy.keep_file_cache ? 1 : 0) != 0;
    {
        const char * e = si::env::str("PF_F32");
        f32_path_ = e && atoi(e) != 0 ? true : (e && atoi(e) == 0 ? false : mp_->rep.f32_gemm);
    }
    // Architecture-owned construction config (qwen4exp resolves its PLE engram
    // budget and tail-skip here, once the profile is known).  The exact
    // precedence lives in arch/<arch>/runtime.cpp.
    if (aops_ && aops_->configure) {
        aops_->configure(*this, cfg);
    }
    tk.load(m.gguf);
    lt.lap("tokenizer load");
    // The model profile owns the expert placement.  qwen4exp's per-expert LRU
    // bank is not the generic three-tier moe_cache, so that cache must stay
    // inactive (host_only computes total = 0 and the forward's own bank decides
    // every slot); a future host_only model uses the same switch.
    if (mp_->moe != model_profile::moe_owner::engine_cache) {
        moe_host_only_ = true;
        moe_cfg_.host_only = true;
        mtp.mtp_k = 0;
        mtp.mtp_on = false;
        // The qwen4exp text GGUF carries no vision/audio tensors: the towers are
        // separate mmproj GGUFs, exactly as for every other architecture.  If the
        // tokenizer has no pad token at all, say so here rather than letting the
        // first media request fail at prompt expansion with a tokenizer message.
        const bool has_img_pad = tk.token_to_id.count("<|image_pad|>") != 0
                                 || tk.token_to_id.count("<｜deepseek_image｜>") != 0;
        const bool has_vid_pad = tk.token_to_id.count("<|video_pad|>") != 0;
        const bool has_aud_pad = tk.token_to_id.count("<|audio_pad|>") != 0;
        if (!has_img_pad && !has_vid_pad && !has_aud_pad) {
            si::logf(
                    "[mm] %s: this GGUF has no image/video/audio pad token, so multimodal input is "
                    "unavailable (the text path is unaffected)\n",
                    mp_->key);
        }
    }
    // YaRN: build the per-pair frequency table here, before *anything* allocates a
    // buffer that embeds it.  alloc_act_set() (reached from setup_multi_device)
    // copies the table onto each partition, so building it later would leave the
    // per-device pointers null while d_rope_mscale_ was still set - i.e. YaRN's
    // attention scaling applied without the frequency stretch, which is a silent
    // wrong answer rather than a disabled feature.
    build_rope_freqs(m.hp.n_rot, m.hp.rope_base);
    lt.lap("rope table");
    // Margin recording: the target's own top1-top2 gap at every emitted token.
    // It is the oracle the speculative paths are judged by (a difference from
    // the plain greedy stream is benign exactly when the margin at that step
    // is below specq::kNearTieMargin), so it is what turns "the streams must
    // be identical" into a measured statement.  Off by default: the plain path
    // already holds the row on the host, but a speculative path has to download
    // the verify's rows.
    spec_margin_on_ = cfg.spec_margins || si::env::flag("PF_SPEC_MARGIN");
    // MTP draft length: --mtp N / --spec-type mtp (0 = off), PF_MTP as an env
    // override; -1 means the CLI asked for the profile's measured optimum.
    mtp.mtp_k = cfg.mtp_k;
    if (mtp.mtp_k < 0) {
        mtp.mtp_k = mp_ ? mp_->policy.mtp_k : 4;
    }
    if (const char * em = si::env::str("PF_MTP")) {
        const int v = atoi(em);
        if (v >= 0) {
            mtp.mtp_k = v;
        }
    }
    // Profile auto-on: only for the generic NextN path (spec.mtp), only when the
    // file actually bundles the head, and only when nothing asked for MTP yet.
    // A model-owned MTP (spec.mtp_owned) is not auto-enabled here - it is a
    // near-greedy, short-context, single-stream win that the server disables.
    if (mtp.mtp_k <= 0 && mp_->policy.auto_mtp && mp_->spec.mtp && m.has_mtp) {
        mtp.mtp_k = mp_->policy.mtp_k;
        si::logf("[mtp] %s: auto-enabled k=%d (auto_mtp, NextN head present)\n", mp_->key, mtp.mtp_k);
    }
    // A model-owned NextN path (spec.mtp_owned) is a declared capability too:
    // its draft/verify lives in the architecture's own forward, so the generic
    // gate must not switch it off just because the GENERIC path (spec.mtp) is
    // false.  The server's direct path reaches the arch loop through
    // generate_spec().
    const bool mtp_capable = mp_->spec.mtp || mp_->spec.mtp_owned;
    if (mtp.mtp_k > 0 && !mtp_capable) {
        // A declared capability, not a fallback: say why once and stay off.
        // The has_mtp check below would also catch this file, but the profile
        // gate is what keeps a model without the verify state from being
        // enabled by a future file that happens to bundle a NextN block.
        si::logf("[mtp] %s: %s - MTP disabled\n", mp_->key, mp_->spec.why ? mp_->spec.why : "unsupported");
        mtp.mtp_k = 0;
    }
    // The head may come from the trunk's own blk.N.nextn.* block or, for a
    // model-owned path, from a separate sidecar file.
    const bool mtp_sidecar = si::env::str("PF_Q4_MTP_DRAFT_FILE") != nullptr;
    if (mtp.mtp_k > 0 && !m.has_mtp && !(mp_->spec.mtp_owned && mtp_sidecar)) {
        si::logf("[mtp] model has no NextN (blk.%d.nextn.*) layer - MTP disabled\n", m.hp.n_layer);
        mtp.mtp_k = 0;
    }
    if (mtp.mtp_k > 12) {
        mtp.mtp_k = 12; // d_logits / step_info bounds: n = mtp.mtp_k+1 <= kMaxB
    }
    mtp.mtp_on = mtp.mtp_k > 0;
    // The expert split is verified bit-exact against the CPU reference on the
    // prefill/decode path, and the verify's *anchor row* (the only row a
    // PF_MTP_NOACCEPT run needs) is exact too.  The later verify rows - the ones
    // that decide whether a drafted token is accepted - are not: at k >= 2 they
    // accept tokens a fully-resident run would not.  Rather than emit a stream
    // that is wrong in a way only a reference can see, the split holds MTP at the
    // depth it is measured correct at.
    if (mtp.mtp_on && moe_cfg_.resident_per_layer > 0 && mtp.mtp_k > 1) {
        si::logf(
                "[mtp] note: the expert split is verified at k=1 only, so --mtp %d is held at 1 while "
                "--moe-resident/--moe-vram-mb is set (use --mtp with a fully-resident expert bank for k>1)\n",
                mtp.mtp_k);
        mtp.mtp_k = 1;
    }
    {
        const char * e = si::env::str("PF_MTP_SPLITS");
        if (e) {
            mtp.mtp_splits = atoi(e);
        }
        mtp.mtp_splits = std::min(std::max(mtp.mtp_splits, 1), kMaxDecSplits);
    }
    if (mtp.mtp_on && si::env::flag("PF_MTP_FORCE_INT8")) {
        // Historical: the native q5/cb4 stores used to prefill the tensor back to
        // int8 in a per-pass scratch, which a multi-token verify paid every cycle.
        // The batched native GEMM (nat_gemm_launch) now consumes the k5/cb4/u4
        // planes directly for M <= 13, so the verify keeps the smaller native
        // stores; PF_MTP_FORCE_INT8=1 restores the old int8-only behaviour for A/B.
        setenv("PF_CB4", "0", 1);
        setenv("PF_K5", "0", 1);
    }
    if (const char * ed = si::env::str("PF_MTP_DEV")) {
        mtp.mtp_dev = atoi(ed);
    }
    if (mp_->policy.auto_layer_map && layer_map.empty() && !cpu_mode) {
        // A split GGUF cannot use the single-blob upload, so even one GPU goes
        // through the per-tensor (multi-device) path.  With two cards, split the
        // trunk evenly; --layer-map overrides this and may place layers on cpu.
        std::vector<sycl::device> auto_gpus;
        try {
            auto_gpus = si::dev::gpu_devices();
        } catch (...) {
        }
        int ngpu = auto_gpus.empty() ? 1 : (int)auto_gpus.size();
        if (mp_->policy.auto_layer_map_one_gpu) {
            ngpu = 1;
        }
        const int n = m.hp.n_layer;
        if (ngpu >= 2) {
            // Recommended split for this model size (largest tier with
            // min_embd <= n_embd wins); 0 / no tier = an even split.  The
            // profile carries a measured per-size default (same shape as
            // kv_tiers) because a naive half put the wrong layers on the busy
            // card for the 35B.
            int first = (n + 1) / 2;
            int best = -1;
            for (const auto & tier : mp_->policy.md_split_tiers) {
                if (tier.min_embd > m.hp.n_embd || tier.min_embd < 0) {
                    continue;
                }
                if (tier.min_embd >= best) {
                    best = tier.min_embd;
                    if (tier.first_gpu0_layers > 0) {
                        first = tier.first_gpu0_layers;
                    }
                }
            }
            // Link-aware expert-slot tilt: when the routed expert bank cannot
            // fit on the cards, its misses cross PCIe.  Measure each used GPU's
            // real pinned H2D rate (the sysfs link width is at x1/2.5 GT/s while
            // idle and cannot be trusted) and give the slower card fewer layers,
            // so its per-layer expert bank gets more slots and the faster card
            // carries more of the host miss traffic.  The arch profile declares
            // the capability; --no-expert-link-skew wins for an A/B.
            if (mp_->policy.link_aware_bank && ngpu >= 2 && !cfg.expert_link_skew) {
                si::logf("[link] expert-slot skew disabled by --no-expert-link-skew\n");
            } else if (mp_->policy.link_aware_bank && ngpu >= 2 && auto_gpus.size() >= 2) {
                size_t routed_bytes = 0;
                double dense_total = 0.0;
                int moe_layers = 0;
                for (int il = 0; il < n; il++) {
                    layer_t & L = m.layers[(size_t)il];
                    dense_total += (double)layer_fixed_weight_bytes(L);
                    if (L.moe.ok()) {
                        routed_bytes += L.moe.bytes();
                        moe_layers++;
                    }
                }
                const double mem0 = device_mem_bytes(auto_gpus[0]);
                const double mem1 = device_mem_bytes(auto_gpus[1]);
                if (routed_bytes > 0 && moe_layers > 0 && m.hp.n_expert > 0 && mem0 > 0.0 && mem1 > 0.0
                    && (double)routed_bytes > mem0 + mem1) {
                    const si::dev::h2d_probe_result p0 = si::dev::probe_h2d(auto_gpus[0]);
                    const si::dev::h2d_probe_result p1 = si::dev::probe_h2d(auto_gpus[1]);
                    const std::string d0 = h2d_probe_desc(p0);
                    const std::string d1 = h2d_probe_desc(p1);
                    const std::string s0 = d0.empty() ? std::string() : " (" + d0 + ")";
                    const std::string s1 = d1.empty() ? std::string() : " (" + d1 + ")";
                    si::logf("[link] pinned H2D probe: gpu.0 %.2f GB/s%s; gpu.1 %.2f GB/s%s\n", p0.gbps,
                            s0.c_str(), p1.gbps, s1.c_str());
                    if (p0.gbps > 0.0 && p1.gbps > 0.0) {
                        gpu_h2d_gbps_.assign(auto_gpus.size(), 0.0);
                        gpu_h2d_gbps_[0] = p0.gbps;
                        gpu_h2d_gbps_[1] = p1.gbps;
                        const double dense_pl = dense_total / (double)n;
                        const double slot_pl = (double)routed_bytes / (double)moe_layers / (double)m.hp.n_expert;
                        const int before = first;
                        const int skew = si::dev::link_skew_layer_split(n, first, p0.gbps, p1.gbps, dense_pl,
                                slot_pl, mem0, mem1);
                        const double rat = std::max(p0.gbps, p1.gbps) / std::min(p0.gbps, p1.gbps);
                        if (skew != first) {
                            si::logf(
                                    "[link] expert-slot skew: gpu.0=%d layers, gpu.1=%d layers (was %d/%d; "
                                    "measured H2D %.2fx -> slower link gets more expert slots/layer)\n",
                                    skew, n - skew, before, n - before, rat);
                            first = skew;
                        } else {
                            si::logf("[link] expert-slot skew: measured H2D %.2fx, split stays %d/%d\n", rat, first,
                                    n - first);
                        }
                    } else {
                        si::logf("[link] H2D probe unavailable (gpu.0=%.2f, gpu.1=%.2f GB/s); keeping the base split\n",
                                p0.gbps, p1.gbps);
                    }
                }
            }
            first = std::max(1, std::min(n - 1, first));
            layer_map = "0-" + std::to_string(first - 1) + ":gpu.0," + std::to_string(first) + "-"
                        + std::to_string(n - 1) + ":gpu.1";
        } else {
            layer_map = "0-" + std::to_string(n - 1) + ":gpu.0";
        }
        si::logf("[%s] no --layer-map: using %s\n", mp_->key, layer_map.c_str());
    }
    if (!layer_map.empty()) {
        setup_multi_device(layer_map);
        lt.lap("setup_multi_device");
    } else if (moe_u4bank_wanted()) {
        // The u4 gate/up bank replaces the raw expert upload, and only the
        // per-tensor (multi-device) upload can express that: the whole-blob
        // single-device path copies every tensor verbatim.  Say so instead of
        // silently paying 12 GB of raw gate/up and then not using it.
        si::logf(
                "[moe] PF_MOE_U4BANK needs the per-tensor upload path - pass --layer-map 0-%d:gpu.0 (or "
                "PF_MOE_U4BANK=0); keeping the raw routed experts\n",
                m.hp.n_layer - 1);
    }
    // A heterogeneous split is supported: every kernel launcher asks for the
    // profile of the queue it is launching on (si::dev::for_queue) and clamps
    // the work-group width against that same device, so each card gets its own
    // tuning and its own hardware limit.  Report the split so it is visible - a
    // mixed box is worth knowing about, since the tuned values now differ per
    // partition and PF_DEVICE_INFO prints each one.
    {
        std::vector<std::string> gpu_names;
        for (size_t d = 0; d < backends_.size(); d++) {
            if (dev_kind_[d] == 0 && dev_queues_[d]) {
                gpu_names.push_back(dev_queues_[d]->get_device().get_info<sycl::info::device::name>());
            }
        }
        const si::dev::profile_split sp = si::dev::check_profiles_homogeneous(gpu_names);
        if (!sp.homogeneous) {
            si::logf(
                    "[dev] WARNING: the layer map spans GPUs with different device profiles: '%s' is '%s' but "
                    "'%s' is '%s'.  Each partition now runs its own card's tuning, which is correct, but the "
                    "two sides are measured on different hardware.\n",
                    sp.first_name.c_str(), sp.first_key.c_str(), sp.other_name.c_str(), sp.other_key.c_str());
        }
        if (si::env::flag("PF_DEVICE_INFO")) {
            for (const std::string & n : gpu_names) {
                si::dev::report(si::dev::for_name(n), ("device in use: " + n).c_str());
            }
        }
    }
    if (!multi_dev) {
        be = cpu_mode ? make_cpu_backend([this] { q.wait(); }) : make_gpu_backend(q);
    }
    if (mtp.mtp_on && !(multi_dev && md_xmx)) {
        // The draft head needs the oneDNN int8 row-major weight path (the same
        // one the multi-device decode uses); everything else would fall back to
        // a much slower per-call GEMM chain.
        si::logf("[mtp] MTP needs a multi-device oneDNN int8 partition (%s) - disabled\n",
                multi_dev ? (md_xmx ? "ok" : "no XMX") : "single device");
        mtp.mtp_on = false;
        mtp.mtp_k = 0;
    }
    if (mtp.mtp_on && (mtp.mtp_dev < 0 || mtp.mtp_dev >= (int)backends_.size())) {
        si::logf("[mtp] --mtp-device %d out of range (%zu device(s)) - using 0\n", mtp.mtp_dev, backends_.size());
        mtp.mtp_dev = 0;
    }
    // DFlash / DFlash2 drafter (--spec-type dflash2): its own GGUF, its own K/V
    // ring, and the feature-capture hook record_forward bakes into the graphs.
    dfl.df_kmax_ = cfg.draft_k;
    if (const char * e = si::env::str("PF_DFLASH_NMAX")) {
        const int v = atoi(e);
        if (v > 0) {
            dfl.df_kmax_ = v;
        }
    }
    if (const char * e = si::env::str("PF_DFLASH_DEV")) {
        dfl.df_dev_ = atoi(e);
    }
    if (cfg.draft_dev > 0) {
        dfl.df_dev_ = cfg.draft_dev;
    }
    if (!cfg.draft_path.empty() && !mp_->spec.dflash) {
        // A declared capability, not a silent fallback: a model whose forward
        // does not produce the draft/verify state says so once and stays on the
        // plain decode, exactly as the MTP gate above does.  Probe the drafter's
        // variant so a DSpark GGUF gets a specific line: it loads (the loader
        // binds it), but a model-owned forward with no keyed feature capture and
        // no batched verify cannot drive its markov block, so this is a wiring
        // gap, not a loader rejection.
        std::string why;
        const std::string variant = dflash_model::probe_variant(cfg.draft_path, &why);
        if (variant == "dspark") {
            si::logf("[dspark] %s: %s\n", mp_->key, why.c_str());
        } else {
            si::logf("[dflash] %s: %s - DFlash disabled\n", mp_->key,
                    mp_->spec.why && *mp_->spec.why ? mp_->spec.why : "unsupported");
        }
        draft_requested_ = false;
    } else if (!cfg.draft_path.empty()) {
        if (mtp.mtp_on) {
            si::logf("[dflash] --spec-draft-model and --mtp are exclusive; MTP off\n");
            mtp.mtp_on = false;
            mtp.mtp_k = 0;
        }
        if (aops_ && aops_->draft_setup) {
            // A model-owned forward owns its drafter: it captures its own
            // target taps and sizes its own device stores, so nothing generic
            // can load the drafter for it.  The arch announces it here and
            // loads it in its own setup.
            aops_->draft_setup(*this, cfg.draft_path);
        } else {
            setup_dflash(cfg.draft_path);
            if (!dfl.dflash_on_) {
                si::logf("[dflash] speculative decoding unavailable - plain decode\n");
            }
        }
    }
    if (cpu_mode) {
        n_splits = 1;
        dec_splits = 1;
    } else if (multi_dev) {
        // The layer-split path historically disabled the attention K-split
        // (n_splits = dec_splits = 1), which caps a multi-device prefill at one
        // warp per (token, head) looping over the whole key range, and a decode
        // at one warp per token with no key parallelism.  PF_MD_SPLITS=1 opts
        // back into the split path for A/B (it verifies clean now, and buys
        // ~10% prefill, but it stays opt-in until it is measured end to end).
        // The MTP draft does not depend on this gate: it has its own mtp.mtp_splits
        // cap (PF_MTP_SPLITS), because a single-token attention over a long KV
        // is the worst case for a fixed 1-split grid (13x at 128k).  A model
        // whose forward is not the generic plan declares policy.md_splits (the
        // qwen4exp walk derives its own split count), which keeps the split on
        // exactly as PF_MD_SPLITS=1 used to for it.
        const char * emd = si::env::str("PF_MD_SPLITS");
        if (!(emd && atoi(emd) != 0) && !mp_->policy.md_splits) {
            n_splits = 1;
            dec_splits = 1;
        }
    }
    // upload weights after setup_multi_device so multi-device can skip the
    // full-blob device copy and instead upload only each partition's tensors
    ws_.upload(m, q, /*host=*/cpu_mode || multi_dev);
    lt.lap("model upload (H2D/raw)");
    if (f32_path_) {
        build_f32_weights();
    }
    if (ws_.device_bytes()) {
        // The single-device path keeps the whole GGUF blob on the device.
        dev_used_bytes_.assign(1, 0);
        dev_used_bytes_[0] += ws_.device_bytes();
    }
    {
        // fp32 scale side arrays: measured as a net loss on this GPU (the packed
        // scales share cache lines with the weights; a separate array adds a
        // memory stream) -> opt-in only (PF_META=1, ~260 MB)
        const char * envm = si::env::str("PF_META");
        use_meta32 = !cpu_mode && !multi_dev && envm && atoi(envm) != 0;
        if (use_meta32) {
            build_meta32(q);
        }
        // int8 GEMM is on by default on both backends.  The GPU packs the SIn
        // w8 copies; the CPU's integer kernel reads the GGUF blocks directly,
        // so it does not build (or pay for) the w8 copies.
        const bool dp4a_on = dp4a_enabled(q);
        pf8 = !multi_dev && dp4a_on;
        // PF_DP4A_DEC=0 forces the fp32 decode (both backends)
        const char * envd = si::env::str("PF_DP4A_DEC");
        pf8_dec = pf8 && !(envd && atoi(envd) == 0);
        if (pf8 && !cpu_mode) {
            ws_.build_w8(m, q); // SI8 copies cost ~700 MB; only the GPU needs them
        }
    }
    // prefix cache: ON by default (a hash lookup per request plus bounded
    // PF_PC_STATES * ~19 MB of state checkpoints; a cold pass captures the
    // conv/GDN state at every block boundary it crosses).  PF_PREFIX_CACHE=0
    // disables it; PF_PC_STATES=N bounds the checkpoint pool.
    {
        // Decode attention K-split.  The single-token shape has only n_head
        // workgroups, so the split is what keeps the GPU busy, and the kernel is
        // latency bound (not bandwidth bound - the 6x GQA K/V re-read is served
        // from L2 for free), so more splits = more warps to hide the serial
        // (load, sg_sum, exp) chain.
        //
        // The useful range is set by an occupancy wave.  The kernel launches
        // n_head * n_splits 32-thread warps per layer, and a DG2/Xe-LP EU holds
        // 8 of them; past 8 warps/EU the excess cannot be co-resident and the
        // time steps up instead of improving.  Measured one A770 (512 EUs), i8
        // KV, 27B shape (n_head 24), `dev/bench_attn27 <depth> --dec-only
        // --splits N` (attn + combine, ms, best of 10, reproducible to +-0.5%):
        //
        //   depth   nsp=128  nsp=144  nsp=160  nsp=168  nsp=176
        //     4096    0.390    0.351      -        -        -
        //    16384    0.799    0.653    0.621      -        -
        //    32768    1.071    0.946    0.944    0.963      -
        //    65536    2.177    1.748    1.699    1.744    2.678
        //
        // nsp=176 is 24*176 = 4224 warps = 8.25/EU and falls off the cliff;
        // 160 is 3840 = 7.5/EU and is the optimum at every depth.  The 0.8B
        // shape (n_head 8) puts its optimum at the same 6.5-7.5 warps/EU, so
        // the default is derived from the query-head count and the device's
        // compute-unit count rather than hardcoded:
        //
        //     dec_splits = warps_per_eu * compute_units / n_head
        //
        // where warps_per_eu comes from the device profile
        // (src/device/profiles/<card>.cpp) because it is a property of the
        // GPU's sub-group lattice.  The old default was kMaxSplits (64); 128
        // (an earlier change) measured 2.177 ms at 64k depth against 160's
        // 1.699.
        const char * e = si::env::str("PF_DEC_SPLIT");
        if (cfg.dec_splits > 0) {
            dec_splits = cfg.dec_splits;
        } else if (e) {
            dec_splits = atoi(e);
        } else {
            const dev::profile & dp = dev::for_queue(q);
            uint32_t eus = q.get_device().get_info<sycl::info::device::max_compute_units>();
            if (!eus) {
                eus = (uint32_t)dp.hw.compute_units; // unknown card: the profile's fallback
            }
            // warps_per_eu is stored doubled (15 = 7.5), so this is
            // (wpe/2) * eus / n_head with no lossy integer 7 anywhere.
            const int want = (int)(((uint64_t)dp.occ.warps_per_eu_x2 * eus) /
                                   (2ull * (unsigned)std::max(1, m.hp.n_head)));
            dec_splits = std::max(8, (want / 8) * 8);
        }
        if (dec_splits < 1) {
            dec_splits = 1;
        }
        if (dec_splits > kMaxDecSplits) {
            dec_splits = kMaxDecSplits;
        }
        const char * ep = si::env::str("PF_PREFIX_CACHE");
        // The profile declares whether the checkpoint blob can represent this
        // model's per-slot state (qwen4exp's PLE history and QSA mirror are not
        // in it, so it must stay off rather than resume without them).  An
        // explicit engine_config value (C API) wins over the environment.
        const bool pc_requested = cfg.prefix_cache >= 0 ? cfg.prefix_cache != 0 : !(ep && atoi(ep) == 0);
        pc_enabled = mp_->policy.prefix_cache && pc_requested;
        // multi-device note: block ids and recurrent-state checkpoints are global
        // (host-USM shared buffers), so the three-tier cache works here too; only
        // the block serialize/deserialize must resolve each attention layer to its
        // device's pool - see kv_layer_ptrs()
        if (pc_enabled) {
            const hparams & hp = m.hp;
            int n_gdn = 0;
            for (int il = 0; il < hp.n_layer; il++) {
                n_gdn += hp.is_recr(il);
            }
            pc_state_floats = (size_t)n_gdn * (gdn_per_slot() + conv_per_slot());
        }
        // VRAM budget: cache nodes resident in device memory are bounded by the
        // checkpoint pool (a stateful node also holds one KV block, and the KV
        // pool bounds the state-less ones).  An explicit PF_PC_STATES wins;
        // otherwise --pc-vram-mb / PF_PC_VRAM_MB (or its --pc-mem-mb /
        // PF_PC_MEM_MB alias) is divided by the per-node bytes; default 8.
        const size_t per_node = (pc_state_floats ? pc_state_floats * 4 : 0) + pc_block_blob_bytes();
        int vram_mb = -1;
        if (cfg.pc_vram_mb >= 0) {
            vram_mb = cfg.pc_vram_mb;
        } else if (cfg.pc_mem_mb >= 0) {
            vram_mb = cfg.pc_mem_mb;
        }
        int states = -1;
        if (vram_mb < 0) {
            if (const char * en = si::env::str("PF_PC_STATES")) {
                states = atoi(en);
            } else if (const char * ev = si::env::str("PF_PC_VRAM_MB")) {
                vram_mb = atoi(ev);
            } else if (const char * em = si::env::str("PF_PC_MEM_MB")) {
                vram_mb = atoi(em);
            }
        }
        if (states < 0 && vram_mb >= 0) {
            if (vram_mb == 0) {
                states = 0;
            } else if (per_node > 0) {
                states = (int)std::max<int64_t>(1, (int64_t)vram_mb * 1024 * 1024 / (int64_t)per_node);
            }
        }
        if (states < 0) {
            states = 8; // historical default
        }
        const int ram_mb = cfg.pc_ram_mb >= 0 ? cfg.pc_ram_mb : (si::env::str("PF_PC_RAM_MB") ? atoi(si::env::str("PF_PC_RAM_MB")) : 512);
        const int disk_mb =
            cfg.pc_disk_mb >= 0 ? cfg.pc_disk_mb : (si::env::str("PF_PC_DISK_MB") ? atoi(si::env::str("PF_PC_DISK_MB")) : 1024);
        size_t ram_bytes = (size_t)std::max(ram_mb, 0) * 1024 * 1024;
        size_t disk_bytes = (size_t)std::max(disk_mb, 0) * 1024 * 1024;
        size_t vram_bytes = (size_t)std::max(states, 0) * per_node;
        // The three tiers are one KV budget: an explicit device-pool ceiling
        // (--kv-cap-mb / PF_KV_CAP_MB) bounds their sum, shrinking disk first,
        // then RAM, then the VRAM checkpoint count.  Without one the three
        // configured tiers define the budget themselves.
        bool tiers_clamped = false;
        if (pc_enabled && cfg.kv_cap_mb > 0) {
            const size_t cap = (size_t)cfg.kv_cap_mb * 1024 * 1024;
            const size_t total = vram_bytes + ram_bytes + disk_bytes;
            if (total > cap) {
                tiers_clamped = true;
                size_t over = total - cap;
                const size_t cut_disk = std::min(over, disk_bytes);
                disk_bytes -= cut_disk;
                over -= cut_disk;
                const size_t cut_ram = std::min(over, ram_bytes);
                ram_bytes -= cut_ram;
                over -= cut_ram;
                if (over > 0) {
                    vram_bytes = vram_bytes > over ? vram_bytes - over : 0;
                    states = per_node > 0 ? (int)(vram_bytes / per_node) : 0;
                    vram_bytes = (size_t)std::max(states, 0) * per_node;
                }
                si::logf(
                        "[pc] tiers clamped to --kv-cap-mb %d: vram=%d checkpoints, ram=%.0f MB, disk=%.0f MB\n",
                        cfg.kv_cap_mb, states, (double)ram_bytes / (1024.0 * 1024.0), (double)disk_bytes / (1024.0 * 1024.0));
            }
        }
        pc_max_states = states;
        pc_vram_bytes = vram_bytes;
        pc_ram_bytes = ram_bytes;
        pc_disk_bytes = disk_bytes;
        // no checkpoints -> nothing to resume from, so the whole cache is off
        if (pc_max_states == 0) {
            pc_enabled = false;
        }
        // RAM tier: on by default with the cache (a cheap staging tier between
        // the small VRAM pool and disk); --pc-ram-mb / PF_PC_RAM_MB, 0 = off.
        if (pc_enabled && pc_ram_bytes > 0) {
            pc_ram_init();
        }
        // disk tier: directory from the flag, else PF_PC_DIR.  A disk budget
        // clamped to zero by the KV cap disables the tier (instead of the usual
        // "0 = unbounded" meaning).
        if (!cfg.pc_dir.empty()) {
            pc_dir = cfg.pc_dir;
        } else if (const char * ed = si::env::str("PF_PC_DIR")) {
            pc_dir = ed;
        }
        if (tiers_clamped && pc_disk_bytes == 0) {
            pc_dir.clear();
        }
        if (pc_enabled && !pc_dir.empty()) {
            pc_disk_init();
        }
    }
    // multi-device: md_int8 (set in setup_multi_device) builds per-device SIn
    // copies and skips the raw upload; oneDNN is then not needed (the dp4a
    // GEMMs run on the w8 views) and would duplicate the int8 weights.
    // oneDNN int8 matmul for the prefill GEMMs (PF_GEMM_DNNL, default on).
    // The converted weights live in device USM and are built once here;
    // PF_GEMM_DNNL=0 keeps the dp4a/fp32 path bit-identical to before.
    use_dnnl = !cpu_mode && !multi_dev && pf8 && dnnl_gemm_enabled(q);
    if (use_dnnl) {
        dnnl = std::make_unique<dnnl_gemm>(q);
        dnnl_register_queue(q, dnnl.get());
        auto add = [&](const wt & t, const w8t & w8) {
            if (w8.vals) {
                dnnl->add_weight(w8.vals, t.data, t.type, t.K, t.N);
            }
        };
        for (auto & L : m.layers) {
            layer_t::wl wls[7];
            const int nw = L.lay_wts(wls);
            for (int i = 0; i < nw; i++) {
                add(*wls[i].w, *wls[i].w8);
            }
        }
        // the LM head runs on the single-token dp4a GEMV in mode 2 (no conversion)
        // pre-execute every cached primitive once so the first real request does
        // not pay the one-time kernel load (measured as first-vs-later ttfr)
        const char * envw = si::env::str("PF_DNNL_NOWARM");
        if (!(envw && atoi(envw) != 0)) {
            dnnl->warmup();
        }
    } else if (multi_dev && !md_int8 && !md_xmx && !arch_dense_store() && dnnl_gemm_enabled(q) &&
               dp4a_enabled(q)) {
        // one dnnl_gemm per GPU backend, holding only the layers that device
        // computes (the CPU partitions keep the fp32/i8 host path).  Every
        // prefill GEMM tensor of a GPU layer is converted - including the
        // small ssm_beta/ssm_alpha, which ride in the wqkv call.
        // ds41 is excluded: its stores were built by setup_ds41_dense_store
        // with its own decode-only scratch, and its layer_t has no wq/wk/wv -
        // reusing this branch would replace the instances and wptr() the
        // registered shared-expert tensors (whose raw upload was skipped).
        const char * envw = si::env::str("PF_DNNL_NOWARM");
        const bool nowarm = envw && atoi(envw) != 0;
        dnnl_dev_.resize(backends_.size());
        for (size_t d = 0; d < backends_.size(); d++) {
            if (dev_kind_[d] != 0) {
                continue; // CPU backend: no oneDNN
            }
            auto D = std::make_unique<dnnl_gemm>(*dev_queues_[d]);
            auto add = [&](const wt & t) {
                if (!t.data) {
                    return; // attention layers have no ssm_beta/ssm_alpha
                }
                // key the conversion on the per-device SIn copy when the decode
                // path builds one - the plan segments then carry the same
                // w8.vals, so oneDNN and dp4a agree on the key.  Tensors without
                // a w8 view (ssm_beta/ssm_alpha) key on the fp32 device pointer.
                const void * key = nullptr;
                if (const w8t * w = ws_.w8_for((int)d, t.data)) {
                    key = w->vals;
                }
                if (!key) {
                    key = wptr((int)d, t.data); // == the segments' sj.w
                }
                if (key) {
                    D->add_weight(key, t.data, t.type, t.K, t.N);
                }
            };
            for (int il = 0; il < m.hp.n_layer; il++) {
                if (layer_dev_[(size_t)il] != (int)d) {
                    continue;
                }
                layer_t & L = m.layers[il];
                layer_t::wl wls[7];
                const int nw = L.lay_wts(wls, /*with_w8t=*/false);
                for (int i = 0; i < nw; i++) {
                    add(*wls[i].w);
                }
                add(L.ssm_beta);
                add(L.ssm_alpha);
            }
            if (!nowarm) {
                D->warmup();
            }
            dnnl_dev_[d] = std::move(D);
            dnnl_register_queue(*dev_queues_[d], dnnl_dev_[d].get());
        }
    }
    ffn_stride = 2 * m.hp.n_ff;
    max_blocks = (max_seq + kBlockSize - 1) / kBlockSize;
    // dynamic pool: `cfg.n_blocks` is the initial committed size, the cap is the
    // virtual address reservation (--kv-cap-mb / PF_KV_CAP_MB, default: no
    // growth).  kv_layer_stride is built from the *reservation*, so the
    // per-layer base pointers recorded in the graphs stay valid when the pool
    // grows.
    {
        int n_attn = 0;
        for (int il = 0; il < m.hp.n_layer; il++) {
            n_attn += !m.hp.is_recr(il);
        }
        // Only the GENERIC MTP layer (trunk NextN) uses a paged KV slice in the
        // pool; model-owned MTP (qwen4exp) keeps its draft KV in a private f16
        // ring, so adding a slice there inflated KV bytes/token 20 -> 22 KB.
        n_attn += (mtp.mtp_on && mp_ && mp_->spec.mtp) ? 1 : 0;
        const size_t block_bytes = kv_block_bytes();
        // a block holds a K block and a V block, which may differ (--kv-type K:V)
        const size_t blk_pair = block_bytes + kv_v_block_bytes();
        // kv_cap_mb < 0 = auto: reserve exactly what max_seq needs (the pool
        // still commits memory lazily in extents, so the extra range is only
        // virtual address space)
        kv_cap_mb_cfg_ = cfg.kv_cap_mb;
        kv_blocks_cfg_ = cfg.n_blocks;
        const int cap_blocks = cfg.kv_cap_mb > 0
                                   ? (int)(((int64_t)cfg.kv_cap_mb * 1024 * 1024) / ((int64_t)blk_pair * n_attn))
                                   : (cfg.kv_cap_mb < 0 ? max_blocks : 0);
        pool_cap = std::max(cfg.n_blocks, cap_blocks);
        // the VRAM cache tier lives in this pool: the reservation must be able
        // to hold at least one KV block per cached checkpoint (the pool still
        // commits memory lazily, so this is address space, not committed RAM)
        if (pc_enabled) {
            pool_cap = std::max(pool_cap, pc_max_states);
        }
        pool_initial = cfg.n_blocks;
    }
    {
        const char * eg = si::env::str("PF_KV_GROW");
        if (eg) {
            pool_chunk = atoi(eg);
        }
        if (pool_chunk < 1) {
            pool_chunk = 1;
        }
    }
    n_blocks = pool_cap;
    if (owns_kv_pool() && !cpu_mode) {
        // ds41 keeps its own window/compressed caches; the paged pool is unused
        // (and its default 640 MB is a real loss on a 15.5 GiB card).
        n_blocks = 1;
    }
    alloc_buffers();
    lt.lap("alloc_buffers (KV/act)");
    if (aops_ && aops_->setup) {
        // qwen4exp: bank/pin allocation; ds41: the GPU forward's caches, bank
        // and scratch (the generic plan is not built for either - neither fits
        // the seg_plan layout).
        aops_->setup(*this);
        lt.lap("arch_ops setup");
    } else {
        build_graphs();
        lt.lap("build_graphs (plans+capture)");
    }

    // PF_MEM_REPORT: the engine's own device-allocation accounting against the
    // device's reported total, so a capacity study does not have to infer the
    // footprint from driver free-memory (which is unreliable on a shared-memory
    // iGPU).  own = every dev_alloc_on + the oneDNN weight stores; the gap to
    // total - driver_free is oneDNN scratch + driver overhead.
    if (si::env::flag("PF_MEM_REPORT") && !cpu_mode && !dev_used_bytes_.empty()) {
        for (size_t d = 0; d < dev_used_bytes_.size(); d++) {
            uint64_t total = 0, dfree = 0;
            try {
                sycl::device dv = (multi_dev && d < dev_queues_.size() && dev_queues_[d]) ? dev_queues_[d]->get_device()
                                                                                          : q.get_device();
                total = dv.get_info<sycl::info::device::global_mem_size>();
                if (dv.has(sycl::aspect::ext_intel_free_memory)) {
                    dfree = dv.get_info<sycl::ext::intel::info::device::free_memory>();
                }
            } catch (...) {
            }
            const double own = (double)dev_used_bytes_[d];
            const double kv = d == 0 ? (double)kv_bytes_total() : 0.0;
            si::logf(
                    "[mem] dev %zu own=%.0f MB (kv=%.0f + rest=%.0f) total=%.0f driver_free=%.0f unaccounted=%.0f MB\n",
                    d, own / 1048576.0, kv / 1048576.0, (own - kv) / 1048576.0, (double)total / 1048576.0,
                    (double)dfree / 1048576.0, ((double)total - own - (double)dfree) / 1048576.0);
        }
    }
    // all weights are on their devices now: release the host pages of the GGUF
    // so the process does not carry the whole file in its RSS.  This cannot run
    // earlier: the release's keep-set includes the expert tensors whenever the
    // ncmoe host half is live, and that decision is made in setup_moe_slots(),
    // which runs from alloc_buffers() above.
    if (!moe_host_weights_deferred_) {
        release_host_weight_pages();
        lt.lap("release host pages");
    }
    lt.total("engine ctor total");
    if (aops_ && aops_->hist_report) {
        aops_->hist_report(*this);
    }
    if (aops_ && aops_->prefault) {
        aops_->prefault(*this);
    }
}

engine::~engine() {
    if (aops_ && aops_->destroy) {
        aops_->destroy(*this);
    }
    if (aops_ && aops_->hist_report) {
        aops_->hist_report(*this);
    }
    if (moe_cache_.active()) {
        // The three tiers in one line, so a run says what it used rather than
        // only what it was configured with: the VRAM bank's size is a *measured*
        // residency set (calibrated from this request's own routing), and the RAM
        // tier's hit rate is what tells you whether the disk tier is still being
        // touched.
        const size_t ram_h = moe_cache_.ram_hits(), ram_m = moe_cache_.ram_misses();
        si::logf(
                "[moe] expert cache: bank %d/%d resident per layer (calibrated %zu pairs), RAM tier %.1f MB "
                "hits=%zu misses=%zu (%.1f%%)\n",
                moe_cache_.resident(), moe_cache_.n_expert(), moe_cache_.resident_pairs(),
                (double) moe_cache_.ram_bytes() / (1024.0 * 1024.0), ram_h, ram_m,
                (ram_h + ram_m) ? 100.0 * (double) ram_h / (double) (ram_h + ram_m) : 0.0);
    }
    // complete a pending pipelined prefill chunk and drain the device queues
    // before freeing their buffers
    if (multi_dev) {
        prefill_flush();
        sync_all();
    }
    // graceful shutdown: persist the VRAM/RAM tiers to disk (runs while the
    // device pools and checkpoint slots are still alive)
    pc_flush_to_disk();
    // release device/USM allocations (tests construct engines in loops)
    auto f = [&](auto * p) {
        if (p) {
            sycl::free(p, q);
        }
    };
    // per-device activation sets own their allocations; clear the members first
    // so the single-device frees below do not double-free
    if (!as_.empty()) {
        for (size_t d = 0; d < as_.size(); d++) {
            sycl::queue & qd = (d < dev_queues_.size() && dev_queues_[d] && dev_kind_[d] == 0) ? *dev_queues_[d] : q;
            auto fa = [&](auto * p) {
                if (p) {
                    sycl::free(p, qd);
                }
            };
            const act_set & a = as_[d];
            std::vector<const void *> seen;
            auto fu = [&](auto * p) {
                if (!p) {
                    return;
                }
                const void * v = (const void *)p;
                for (const void * q : seen) {
                    if (q == v) {
                        return;
                    }
                }
                seen.push_back(v);
                fa(p);
            };
            fu(a.x);
            fu(a.xnorm);
            fu(a.qkv);
            fu(a.z);
            fu(a.beta);
            fu(a.alpha);
            fu(a.conv_out);
            fu(a.attn_pre);
            fu(a.attn_merged);
            fu(a.qbuf);
            // kbuf/vbuf may be interior pointers into z; z owns the allocation.
            const bool kv_in_z = mp_ && mp_->policy.prefill_attn_splits > 0 && a.z && a.kbuf &&
                                 a.kbuf >= a.z &&
                                 a.kbuf < a.z + (size_t)kMaxB * kMaxT *
                                                     std::max((size_t)m.hp.d_inner,
                                                              2 * (size_t)m.hp.n_head_kv * (size_t)m.hp.head_dim);
            if (!kv_in_z) {
                fu(a.kbuf);
                fu(a.vbuf);
            }
            fu(a.attn_out);
            fu(a.ffn);
            fu(a.partials);
            fu(a.partials_dec);
            sycl::free(a.x8, qd);
            sycl::free(a.xmeta, qd);
            sycl::free(a.xsumq, qd);
            fa(a.gdn_state);
            fa(a.conv_state);
            fa(a.rope_freqs);
        }
        as_.clear();
        d_x = d_xnorm = d_qkv = d_z = d_beta = d_alpha = d_conv_out = nullptr;
        d_attn_pre = d_attn_merged = d_qbuf = d_kbuf = d_vbuf = d_attn_out = nullptr;
        d_ffn = d_partials = d_partials_dec = nullptr;
        d_x8 = nullptr;
        d_xmeta = nullptr;
        d_xsumq = nullptr;
        d_gdn_state = nullptr;
        d_conv_state = nullptr;
    }
    if (h_handoff) {
        sycl::free(h_handoff, q);
        h_handoff = nullptr;
    }
    if (h_handoff2_) {
        sycl::free(h_handoff2_, q);
        h_handoff2_ = nullptr;
    }
    if (d_info2_) {
        sycl::free(d_info2_, q);
        d_info2_ = nullptr;
    }
    f(d_tables);
    f(d_info);
    f(d_segs_dec8);
    f(d_segs_pf);
    f(d_segs_pf8);
    f(d_segs_pf8_nh);
    // MTP / DFlash speculative-decoding buffers (both are pure device/USM
    // allocations; the drafts share the verify machinery)
    {
        // The drafter's f32 copies are a backend weight_store blob; release it
        // here, while the device queues are alive.  `release()` clears dev_q so
        // the dflash_model destructor (member teardown after this body) is a
        // no-op rather than a second free.
        if (dfl.dfm_) {
            dfl.dfm_->release();
        }
        sycl::queue & qm = dev_queue(mtp.mtp_dev);
        sycl::queue & qf0 = dev_queue(0);
        sycl::queue & qd0 = dev_queue(dfl.df_dev_);
        auto fm = [&](auto * p) {
            if (p) {
                sycl::free(p, qm);
            }
        };
        auto f0 = [&](auto * p) {
            if (p) {
                sycl::free(p, qf0);
            }
        };
        auto fd = [&](auto * p) {
            if (p) {
                sycl::free(p, qd0);
            }
        };
        fm(mtp.d_mtp_cat);
        fm(mtp.d_mtp_x);
        fm(mtp.d_mtp_xnorm);
        fm(mtp.d_mtp_qbuf);
        fm(mtp.d_mtp_kbuf);
        fm(mtp.d_mtp_vbuf);
        fm(mtp.d_mtp_attn_out);
        fm(mtp.d_mtp_ffn);
        fm(mtp.d_mtp_hnorm);
        fm(mtp.d_mtp_raw);
        fm(mtp.d_mtp_partials);
        fm(mtp.d_mtp_hprev);
        // mtp.d_mtp_hnorm0 aliases mtp.d_mtp_hnorm whenever mtp.mtp_dev == 0
        if (mtp.d_mtp_hnorm0 != mtp.d_mtp_hnorm) {
            f0(mtp.d_mtp_hnorm0);
        }
        if (mtp.d_mtp_hnorm1) {
            sycl::free(mtp.d_mtp_hnorm1, dev_queue(1));
        }
        f(mtp.d_mtp_main_h);
        f0(mtp.d_mtp_tok_);
        f0(mtp.d_mtp_cand_);
        f0(mtp.d_mtp_cvals_);
        f0(mtp.d_mtp_cval1_);
        f0(mtp.d_mtp_amv_);
        f0(mtp.verify.d_argmax);
        f0(mtp.verify.d_argval);
        f0(d_dec_argmax_);
        f0(d_greedy_argmax_);
        f0(mtp.d_am2_);
        if (mtp.d_mtp_rinfo) {
            sycl::free(mtp.d_mtp_rinfo, q);
        }
        if (mtp.d_mtp_info) {
            sycl::free(mtp.d_mtp_info, q);
        }
        f(mtp.d_segs_vf);
        f(mtp.d_segs_mtp);
        f(mtp.d_segs_mtp_exact);
        f(mtp.h_head_stage);
        for (size_t d = 0; d < mtp.d_mtp_hist_.size(); d++) {
            sycl::queue & qd = dev_queue((int)d);
            auto fz = [&](auto * p) {
                if (p) {
                    sycl::free(p, qd);
                }
            };
            fz(mtp.d_mtp_hist_[d]);
            fz(mtp.d_mtp_convsave_[d]);
            fz(mtp.d_mtp_rin_[d]);
            fz(mtp.d_mtp_qsave_[d]);
            fz(mtp.d_mtp_ssave_[d]);
        }
        mtp.d_mtp_hist_.clear();
        mtp.d_mtp_convsave_.clear();
        mtp.d_mtp_rin_.clear();
        mtp.d_mtp_qsave_.clear();
        mtp.d_mtp_ssave_.clear();
        f(dfl.d_df_h);
        f(dfl.d_df_b);
        f(dfl.d_df_c);
        f(dfl.d_df_qkv);
        f(dfl.d_df_gu);
        f(dfl.d_df_dyn);
        f(dfl.d_df_gate);
        f(dfl.d_df_partials);
        f(dfl.d_df_feat);
        f(dfl.d_df_feat_dev);
        fd(dfl.d_df_kring);
        fd(dfl.d_df_vring);
        f(dfl.d_df_pos);
        f(dfl.d_df_ids);
        f(dfl.d_df_vals);
        f(dfl.d_df_pids);
        f(dfl.d_df_pvals);
        f(dfl.d_df_lattice);
        if (dfl.d_df_info) {
            sycl::free(dfl.d_df_info, q);
        }
        mtp.d_mtp_cat = mtp.d_mtp_x = mtp.d_mtp_xnorm = mtp.d_mtp_qbuf = mtp.d_mtp_kbuf = mtp.d_mtp_vbuf = nullptr;
        mtp.d_mtp_attn_out = mtp.d_mtp_ffn = mtp.d_mtp_hnorm = mtp.d_mtp_raw = nullptr;
        mtp.d_mtp_partials = mtp.d_mtp_hprev = mtp.d_mtp_main_h = mtp.d_mtp_hnorm0 = nullptr;
        mtp.d_mtp_rinfo = mtp.d_mtp_info = nullptr;
        mtp.d_segs_vf = mtp.d_segs_mtp = mtp.d_segs_mtp_exact = nullptr;
        mtp.d_mtp_tok_ = mtp.d_mtp_cand_ = nullptr;
        mtp.d_mtp_cvals_ = mtp.d_mtp_cval1_ = mtp.d_mtp_amv_ = nullptr;
        mtp.d_mtp_hnorm1 = nullptr;
        mtp.d_am2_ = nullptr;
        mtp.verify.d_argmax = nullptr;
        mtp.verify.d_argval = nullptr;
        d_dec_argmax_ = nullptr;
        d_greedy_argmax_ = nullptr;
        mtp.h_head_stage = nullptr;
        dfl.d_df_h = dfl.d_df_b = dfl.d_df_c = dfl.d_df_qkv = dfl.d_df_gu = dfl.d_df_dyn = dfl.d_df_gate = nullptr;
        dfl.d_df_partials = dfl.d_df_feat = dfl.d_df_feat_dev = nullptr;
        dfl.d_df_kring = dfl.d_df_vring = nullptr;
        dfl.d_df_pos = nullptr;
        dfl.d_df_ids = dfl.d_df_pids = nullptr;
        dfl.d_df_vals = dfl.d_df_pvals = dfl.d_df_lattice = nullptr;
        dfl.d_df_info = nullptr;
    }
    for (int i = 0; i < kPfSlots; i++) {
        f(d_segs_pf_slot[i]);
        f(d_segs_pf_nh_slot[i]);
    }
    f(d_segs_aux);
    f(d_segs_pfb);
    for (auto & b : buckets_) {
        f(b.d_segs);
    }
    f(d_x8);
    f(d_xmeta);
    f(d_xsumq);
    f(d_x);
    f(d_xnorm);
    f(d_qkv);
    f(d_z);
    f(d_beta);
    f(d_alpha);
    f(d_conv_out);
    f(d_attn_pre);
    f(d_attn_merged);
    f(d_qbuf);
    f(d_kbuf);
    f(d_vbuf);
    f(d_attn_out);
    f(d_ffn);
    f(d_partials);
    f(d_partials_dec);
    f(d_logits);
    f(d_last_hidden);
    if (d_score_logits_) {
        sycl::free(d_score_logits_, dev_queue(0));
        d_score_logits_ = nullptr;
    }
    if (h_score_logits_) {
        sycl::free(h_score_logits_, q);
        h_score_logits_ = nullptr;
    }
    f(d_gdn_state);
    f(d_conv_state);
    f(d_rope_freqs);
    f(d_pc_states);
    pool_print("exit");
    pc_print_stats("exit");
    if (pcd) {
        pcd->print_stats("exit");
    }
    if (pcr) {
        pcr->print_stats("exit");
    }
    kv_release_pool();
    // single-device SIn copies + the whole-blob device weights, then the
    // multi-device per-device SIn copies on each device's own queue
    ws_.release(m, q);
    ws_.free_devices(dev_queues_);
    // A fused gate/up bank is registered under both tensors' keys and owns one
    // allocation, so free each pointer once.
    std::unordered_set<const void *> freed;
    for (size_t d = 0; d < weight_maps_.size(); d++) {
        // the partition was allocated on the owning device's queue
        sycl::queue & qd = (multi_dev && d < dev_queues_.size() && dev_queues_[d]) ? *dev_queues_[d] : q;
        for (auto & kv : weight_maps_[d]) {
            if (weight_map_aliases_.count(kv.first)) {
                continue; // an interior slice, not an allocation base
            }
            if (freed.insert(kv.second).second) {
                sycl::free(kv.second, qd);
            }
        }
    }
    weight_maps_.clear();
    if (h_logits) {
        if (h_logits_pinned_) {
            sycl::free(h_logits, q);
        } else {
            free(h_logits);
        }
        h_logits = nullptr;
    }
}

// Pre-extract the per-32-value (scale, min) pairs of Q4_K/Q5_K tensors into an
// fp32 side array.  The generic GEMV decodes the packed 6-bit scales on every
// pass (a large part of its instruction count); the side array turns that into
// one float2 load.
void engine::build_meta32(sycl::queue & q) {
    auto add = [&](const wt & t) {
        if (t.type != 12 && t.type != 13) {
            return; // Q4_K / Q5_K only
        }
        const int K = t.K, N = t.N;
        const int nsb = K / 32;
        sycl::float2 * dev = sycl::malloc_device<sycl::float2>((size_t)N * nsb, q);
        const int slab = 4096;
        std::vector<sycl::float2> h((size_t)slab * nsb);
        const size_t row_bytes = quant_row_bytes(t.type, K);
        const size_t blk_bytes = (t.type == 12) ? 144 : 176;
        for (int r0 = 0; r0 < N; r0 += slab) {
            const int nr = std::min(slab, N - r0);
            for (int r = 0; r < nr; r++) {
                const char * row = (const char *)t.data + (size_t)(r0 + r) * row_bytes;
                for (int xb = 0; xb < K / 256; xb++) {
                    const auto * blk = (const block_q4_K *)(row + (size_t)xb * blk_bytes);
                    const float d = ggml_half_to_float(blk->d);
                    const float dmin = ggml_half_to_float(blk->dmin);
                    for (int sb = 0; sb < 8; sb++) {
                        uint8_t sc, mm;
                        get_scale_min_k4(sb, blk->scales, &sc, &mm);
                        h[(size_t)r * nsb + xb * 8 + sb] = sycl::float2(d * (float)sc, dmin * (float)mm);
                    }
                }
            }
            q.memcpy(dev + (size_t)r0 * nsb, h.data(), (size_t)nr * nsb * sizeof(sycl::float2)).wait();
        }
        meta32_[t.data] = dev;
    };
    add(m.tok_embd);
    for (auto & L : m.layers) {
        layer_t::wl wls[7];
        const int nw = L.lay_wts(wls, /*with_w8t=*/false);
        for (int i = 0; i < nw; i++) {
            add(*wls[i].w);
        }
    }
}

std::vector<engine::md_phase> engine::split_md_phases() const {
    std::vector<md_phase> phs;
    md_phase p{};
    p.dev = 0;
    p.embed = true;
    int il = 0;
    while (il < m.hp.n_layer) {
        const int d = layer_dev_[(size_t)il];
        int j = il;
        while (j < m.hp.n_layer && layer_dev_[(size_t)j] == d) {
            j++;
        }
        if (p.l0 == p.l1 && p.dev == d) {
            p.l1 = j; // the embedding-only phase continues into this run
        } else {
            phs.push_back(p);
            md_phase q{};
            q.dev = d;
            q.l0 = il;
            q.l1 = j;
            p = q;
        }
        il = j;
    }
    if (p.dev == 0) {
        p.head = true;
        phs.push_back(p);
    } else {
        phs.push_back(p);
        md_phase h{};
        h.dev = 0;
        h.head = true;
        phs.push_back(h);
    }
    return phs;
}

void * engine::alloc_bytes(size_t bytes) {
    const bool host = cpu_mode || host_act;
    // A dense model with no GDN layers asks for zero-byte state buffers; the
    // USM allocators return null for size 0, which used to read as OOM.
    if (bytes == 0) {
        bytes = 1;
    }
    void * p = host ? sycl::malloc_host(bytes, q) : sycl::malloc_device(bytes, q);
    if (!p) {
        throw std::runtime_error("device alloc failed");
    }
    return p;
}

void * engine::dev_alloc_on(int dev, size_t bytes) {
    if (!multi_dev) {
        void * p = alloc_bytes(bytes);
        // The single-device path allocates on the primary queue, so the
        // footprint belongs to device 0.
        if (dev_used_bytes_.empty()) {
            dev_used_bytes_.assign(1, 0);
        }
        dev_used_bytes_[0] += bytes;
        return p;
    }
    if (bytes == 0) {
        bytes = 1; // see alloc_bytes: a dense model's GDN state is empty
    }
    void * p = dev_kind_[(size_t)dev] == 1 ? sycl::malloc_host(bytes, q)
                                           : sycl::malloc_device(bytes, *dev_queues_[(size_t)dev]);
    if (!p) {
        throw std::runtime_error("device alloc failed");
    }
    if ((size_t)dev >= dev_used_bytes_.size()) {
        dev_used_bytes_.resize((size_t)dev + 1, 0);
    }
    dev_used_bytes_[(size_t)dev] += bytes;
    return p;
}

engine::act_set engine::alloc_act_set(int dev) {
    const hparams & hp = m.hp;
    const int R = kMaxB * kMaxT;
    auto A = [&](size_t n) { return (float *)dev_alloc_on(dev, n * sizeof(float)); };
    act_set a;
    const bool shared_mixer_scratch = mp_ && mp_->policy.prefill_attn_splits > 0;
    a.x = A((size_t)R * hp.n_embd);
    a.xnorm = A((size_t)R * hp.n_embd);
    const size_t qkv_elems = (size_t)R * hp.qkv_dim();
    const size_t qbuf_elems = (size_t)R * hp.n_head * 2 * hp.head_dim;
    const size_t z_elems = (size_t)R * hp.d_inner;
    const size_t kvb_elems = (size_t)R * hp.n_head_kv * hp.head_dim;
    a.z = A(shared_mixer_scratch ? std::max(z_elems, 2 * kvb_elems) : z_elems);
    a.beta = A((size_t)R * hp.dt_rank);
    a.alpha = A((size_t)R * hp.dt_rank);
    int pf_splits = n_splits;
    if (shared_mixer_scratch) {
        pf_splits = std::min(pf_splits, mp_->policy.prefill_attn_splits);
    }
    const size_t part_elems = (size_t)R * hp.n_head * (size_t)pf_splits * (2 + hp.head_dim);
    // Decode batches never exceed max_slots (state_slots_), and qwen4exp's
    // QSA sparse-prefill waves use at most 8 rows.  Sizing this for the kMaxB
    // ceiling wasted up to 91 MiB/card at --max-slots 1.
    const int pdec_rows = std::max(state_slots_, 8);
    const size_t pdec_elems = (size_t)pdec_rows * hp.n_head * dec_splits * (2 + hp.head_dim);
    const size_t conv_elems = qkv_elems;
    const size_t attnpre_elems = z_elems;
    const size_t attnout_elems = (size_t)R * hp.n_head * hp.head_dim;
    const size_t merged_elems = z_elems;
    if (shared_mixer_scratch) {
        // qwen4exp layers are either a GDN mixer or a full-attention mixer, so
        // their scratch sets are disjoint; and dense prefill (PART) vs decode /
        // sparse QSA prefill (PARTD) are never live together.  Overlap them to
        // reclaim ~84 MiB/card of the 1M footprint without changing any math.
        a.qkv = A(std::max(qkv_elems, qbuf_elems));
        a.qbuf = a.qkv;
        a.conv_out = A(std::max({conv_elems, part_elems, pdec_elems}));
        a.partials = a.conv_out;
        a.partials_dec = a.conv_out;
        a.attn_pre = A(std::max(std::max(attnpre_elems, attnout_elems), merged_elems));
        a.attn_out = a.attn_pre;
        // gated_norm reads each (lane,idx) value then writes the same element;
        // out == attn is in-place-safe, so ATTMERGED shares the same buffer.
        a.attn_merged = a.attn_pre;
        // kbuf/vbuf are attention-only; z is GDN-only and sized for both.
        a.kbuf = a.z;
        a.vbuf = a.z + kvb_elems;
    } else {
        a.qkv = A(qkv_elems);
        a.qbuf = A(qbuf_elems);
        a.conv_out = A(conv_elems);
        a.partials = A(part_elems);
        a.partials_dec = A(pdec_elems);
        a.attn_pre = A(attnpre_elems);
        a.attn_out = A(attnout_elems);
        a.kbuf = A(kvb_elems);
        a.vbuf = A(kvb_elems);
        a.attn_merged = A(merged_elems);
    }
    a.ffn = A((size_t)R * ffn_stride);
    const int maxK = std::max({hp.n_embd, hp.qkv_dim() / 16 * 16, hp.d_inner, hp.n_head * hp.head_dim, hp.n_ff});
    const size_t xrows = (size_t)kMaxB * kMaxT;
    a.x8 = (int8_t *)dev_alloc_on(dev, xrows * maxK);
    a.xmeta = (sycl::float2 *)dev_alloc_on(dev, xrows * (maxK / 32) * sizeof(sycl::float2));
    a.xsumq = (int32_t *)dev_alloc_on(dev, xrows * (maxK / 16) * sizeof(int32_t));
    // recurrent state for this partition's own GDN layers (local indexing)
    const size_t gdn_per = (size_t)hp.dt_rank * hp.d_state * hp.d_state;
    const size_t conv_per = (size_t)(hp.conv_k - 1) * hp.qkv_dim();
    const int ng = n_gdn_dev_[(size_t)dev];
    a.gdn_state = (float *)dev_alloc_on(dev, (size_t)state_slots_ * ng * gdn_per * sizeof(float));
    a.conv_state = (float *)dev_alloc_on(dev, (size_t)state_slots_ * ng * conv_per * sizeof(float));
    if (!h_rope_freqs_.empty()) {
        a.rope_freqs = (float *)dev_alloc_on(dev, h_rope_freqs_.size() * sizeof(float));
        if (!a.rope_freqs) {
            throw std::runtime_error("YaRN frequency table allocation failed");
        }
        dev_queue(dev).memcpy(a.rope_freqs, h_rope_freqs_.data(), h_rope_freqs_.size() * sizeof(float)).wait();
    }
    return a;
}

void engine::moe_bank_scratch_alloc(int dev, bool need_u4, bool need_gather, int csr_width, bool need_corr) {
    const hparams & hp = m.hp;
    const size_t R = (size_t)kMaxB * kMaxT;
    const size_t P = R * (size_t)hp.n_expert_used;
    auto I = [&](size_t n) { return (int32_t *)dev_alloc_on(dev, n * sizeof(int32_t)); };
    auto F = [&](size_t n) { return (float *)dev_alloc_on(dev, n * sizeof(float)); };
    if ((size_t)dev >= moe_as_.size()) {
        return;
    }
    moe_act & a = moe_as_[(size_t)dev];
    if (!a.gu) {
        // +512 rows of slack: the CSR-order prefill writes each tile's padded
        // rows past its real pair count, and the next tile (or expert) owns
        // that range and overwrites it.  The last tile must still land inside
        // the allocation.
        // gu holds the fused gate+up GEMM output ([2*n_ff_exp] per pair row);
        // g2 is the old separate-up destination, kept for the non-banked paths.
        a.gu = F((P + 512) * (size_t)hp.n_ff_exp * 2);
    }
    if (!a.g2) {
        // g2 is the prefill grouped path's gate scratch; it is disjoint from
        // the decode/oneDNN use of gu (which is 2x wider), so share gu.
        a.g2 = a.gu;
    }
    if (!a.pos) {
        a.pos = I(P + 512);
    }
    if (need_u4) {
        if (need_gather && !a.gather) {
            a.gather = F(256 * (size_t)hp.n_embd);
        }
        // CSR-order activation staging for the oneDNN expert GEMMs and the
        // fused gate/up+silu+quant kernel (see moe_gate_up_u4 /
        // moe_down_i8 / moe_u4_gateup_siluq_launch).  +512 rows covers the
        // last tile's padding.  The caller sizes the row width to its largest
        // consumer (generic MoE: n_embd; qwen4exp's fused decode: n_ff_exp,
        // unless the XMX=3 prefill path also wants n_embd and csr_corr).
        const size_t cp = P + 512;
        const size_t cg = (size_t)(csr_width > 0 ? csr_width : hp.n_embd) / 32;
        const size_t cw = (size_t)(csr_width > 0 ? csr_width : hp.n_embd);
        if (!a.csr_xq) {
            a.csr_xq = (int8_t *)dev_alloc_on(dev, cp * cw);
        }
        if (!a.csr_asa) {
            a.csr_asa = (uint16_t *)dev_alloc_on(dev, cp * cg * 2);
        }
        if (!a.csr_xs) {
            a.csr_xs = F(cp * cg);
        }
        if (need_corr && !a.csr_corr) {
            a.csr_corr = (uint16_t *)dev_alloc_on(dev, cp * cg * 2);
        }
    }
    if (!a.gu || !a.g2 || !a.pos) {
        throw std::runtime_error("expert bank scratch allocation failed");
    }
    if (need_u4 && ((need_gather && !a.gather) || !a.csr_xq || !a.csr_asa || !a.csr_xs ||
                    (need_corr && !a.csr_corr))) {
        throw std::runtime_error("u4 expert bank scratch allocation failed");
    }
}

void engine::moe_acts_alloc(int dev) {
    const hparams & hp = m.hp;
    if (!hp.is_moe()) {
        return;
    }
    const size_t R = (size_t)kMaxB * kMaxT;
    const int k = hp.n_expert_used;
    const size_t P = R * (size_t)k; // (token, expert-slot) pairs
    auto I = [&](size_t n) { return (int32_t *)dev_alloc_on(dev, n * sizeof(int32_t)); };
    auto F = [&](size_t n) { return (float *)dev_alloc_on(dev, n * sizeof(float)); };
    moe_act & a = moe_as_[(size_t)dev];
    a.logits = F(R * (size_t)hp.n_expert);
    a.ids = I(P);
    a.wts = F(P);
    a.h = F(P * (size_t)hp.n_ff_exp);
    // +512 rows: the expert GEMMs write whole M buckets (32..256), so the last
    // tile's padded rows land past the real pair count.  They are overwritten
    // by the next expert (tiles are issued in ascending CSR order) and the
    // final tile's are discarded - but they must stay inside the allocation.
    a.acc = F((P + 512) * (size_t)hp.n_embd);
    a.sh = F(R * (size_t)ffn_stride);
    a.shout = F(R * (size_t)hp.n_embd);
    a.sg = F(R);
    a.off = I((size_t)hp.n_expert + 1);
    a.cur = I((size_t)hp.n_expert);
    a.pair = I(P);
    a.active = I((size_t)hp.n_expert + 1);
    a.nact = I(1);
    // +1 row for the NextN block: the MTP layer is a full MoE layer, so the
    // expert slot table has to cover it too (and it is the row the expert
    // cache will evict into, alongside the trunk layers)
    a.slotmap = I(R > 0 ? ((size_t)hp.n_layer + 1) * (size_t)hp.n_expert : 0);
    // Grouped dp4a activation tile.  Two shapes use it and they are not live at
    // once: gate/up quantize the token rows (R x n_embd), then down quantizes
    // the pair rows (R*k x n_ff_exp) over the `h` they produced.  One buffer
    // sized for the larger of the two is therefore enough, and both are
    // multiples of 32 so the quantizer's 32-lane groups are uniform.
    {
        // +512*ff for the down half: the last expert's M bucket reads rows past
        // the real pair count (see a.acc).
        const size_t bytes = R * (size_t)hp.n_embd + (P + 512) * (size_t)hp.n_ff_exp;
        a.xq = (int8_t *)dev_alloc_on(dev, bytes);
        a.asa = (uint16_t *)dev_alloc_on(dev, bytes / 32 * 2);
        a.xs = F(bytes / 32);
    }
    // u4 gate/up bank scratch.  The decode writes the up projection at pair rows
    // into `gu` (P*n_ff_exp), while the prefill uses the first two 64-row
    // tiles as the GEMM destinations; one buffer sized for the decode covers
    // both.  `gather` is the prefill's [256][n_embd] activation tile.  Only
    // allocated when a bank was actually built (the memory-tight qwen4exp path
    // and an unbaked MoE run do not pay 17 MB per device for nothing).
    const bool bank_scratch = moe_bank_auto() && (moe_u4bank_wanted() || moe_down_i8_wanted());
    const bool u4_scratch = (moe_bank_auto() && moe_u4bank_wanted()) || moe_u4_any_;
    if (moe_u4_any_ || moe_i8_any_ || bank_scratch || u4_scratch) {
        moe_bank_scratch_alloc(dev, u4_scratch, u4_scratch, hp.n_embd, /*need_corr=*/u4_scratch);
    }
    if (!a.ids || !a.h || !a.acc || !a.slotmap) {
        throw std::runtime_error("MoE scratch allocation failed");
    }
}

// Fill the expert slot tables.  In the default "resident" configuration every
// expert sits in its device's copy of the GGUF expert tensor, so a slot is the
// expert's own index and the MoE kernels address them with one extra indirection
// they would not otherwise need.  With a cache budget the tables are -1 (nothing
// resident) and the host refills them per step - see moe_cache.cpp.
void engine::setup_moe_slots() {
    const hparams & hp = m.hp;
    moe_banks_.resize(moe_as_.size());
    // the cache owns which experts are resident and in which device slot; with
    // no policy configured it hands back the identity map, which is the mode the
    // engine has always run in.
    moe_all_.clear();
    moe_all_.reserve((size_t) hp.n_layer + 1);
    for (int il = 0; il < hp.n_layer; il++) {
        moe_all_.push_back(m.layers[(size_t) il].moe);
    }
    if (m.mtp.moe.ok()) {
        moe_all_.push_back(m.mtp.moe);
    }
    std::vector<int32_t> host;
    moe_cache_.slotmap(moe_all_, host);
    moe_slotmap_host_ = host;
    for (size_t d = 0; d < moe_as_.size(); d++) {
        dev_queue((int)d).memcpy(moe_as_[d].slotmap, host.data(), host.size() * sizeof(int32_t)).wait();
    }
    // Per-layer strides, and a note when they differ: a shared slot bank has to
    // reserve the largest of each (that is what moe_slot_*_max is for), so the
    // difference is worth saying out loud at startup rather than discovering as
    // silently-wrong weights three dozen layers in.
    const size_t nL = (size_t)hp.n_layer;
    const size_t nRows = m.mtp.moe.ok() ? nL + 1 : nL;
    moe_slot_gb.assign(nRows, 0);
    moe_slot_ub.assign(nRows, 0);
    moe_slot_db.assign(nRows, 0);
    if (moe_u4_bank_.size() < nRows) {
        moe_u4_bank_.resize(nRows, 0);
        moe_u4_gplane_.resize(nRows, 0);
        moe_u4_uplane_.resize(nRows, 0);
    }
    for (size_t il = 0; il < nL; il++) {
        const moe_t & M = m.layers[il].moe;
        moe_slot_gb[il] = M.gate_exps.plane_bytes;
        moe_slot_ub[il] = M.up_exps.plane_bytes;
        moe_slot_db[il] = M.down_exps.plane_bytes;
        if (moe_u4_bank_[il]) {
            // the bank replaces the raw plane; the raw kernels never see this
            // layer (the u4 path owns gate/up), but a diagnostic reading the
            // strides should report the bank's.
            moe_slot_gb[il] = moe_u4_gplane_[il];
            moe_slot_ub[il] = moe_u4_uplane_[il];
        }
        if ((size_t)il < moe_u4_down_bank_.size() && moe_u4_down_bank_[il]) {
            moe_slot_db[il] = moe_u4_dplane_[(size_t)il];
        }
    }
    if (nRows > nL) {
        moe_slot_gb[nL] = m.mtp.moe.gate_exps.plane_bytes;
        moe_slot_ub[nL] = m.mtp.moe.up_exps.plane_bytes;
        moe_slot_db[nL] = m.mtp.moe.down_exps.plane_bytes;
    }
    moe_slot_gb_max = *std::max_element(moe_slot_gb.begin(), moe_slot_gb.end());
    moe_slot_ub_max = *std::max_element(moe_slot_ub.begin(), moe_slot_ub.end());
    moe_slot_db_max = *std::max_element(moe_slot_db.begin(), moe_slot_db.end());
    // false when the expert cache splits experts between the device and the host
    moe_resident = moe_cache_.all_resident();
    size_t mixed = 0;
    for (size_t il = 0; il < nL; il++) {
        const moe_t & M = m.layers[il].moe;
        if (M.gate_exps.type != m.layers[0].moe.gate_exps.type || M.up_exps.type != m.layers[0].moe.up_exps.type ||
            M.down_exps.type != m.layers[0].moe.down_exps.type) {
            mixed++;
        }
    }
    if (mixed) {
        si::logf("[moe] %zu of %zu layers use a different expert quant type than layer 0 "
                        "(down plane %zu vs %zu bytes) - strides are per-layer\n", mixed, nL, moe_slot_db_max,
                moe_slot_db[0]);
    }
    size_t per_layer = 0;
    for (int il = 0; il < hp.n_layer; il++) {
        per_layer += m.layers[(size_t)il].moe.bytes();
    }
    si::logf("[moe] %d experts, top-%d, expert_ff %d, shared_ff %d: %.2f GiB of routed experts (%.1f MiB/layer)\n",
            hp.n_expert, hp.n_expert_used, hp.n_ff_exp, hp.n_ff_shexp, (double)per_layer / (1024.0 * 1024.0 * 1024.0),
            (double)(per_layer / (size_t)std::max(1, hp.n_layer)) / (1024.0 * 1024.0));
}

// ---------------------------------------------------------------------------
// Routed-expert u4 gate/up bank (PF_MOE_U4BANK).
//
// The routed experts are 18 GiB of native Q4_K/Q5_K blocks and a 3213-token
// prefill reads almost all of them once per projection.  The prefill used to do
// that through the grouped dp4a kernel (~0.2 T-MAC/s) or the tiled fp32-SLM
// kernel (0.85 T-MAC/s here); oneDNN's u4 matmul over the same values (Q4_K is
// already a per-32 linear grid, so the u4 store is lossless within its f16
// metadata) measures 2.2 T-MAC/s at M=32 on this card.
// The catch is the *store*: the primitive needs one stable, aligned device
// address per expert, so the bank is packed once at load into `E * plane` bytes
// per tensor and the raw upload is skipped (wptr then returns the bank).
//
// Only gate/up is banked.  Down stays on the raw Q5_K/Q6_K blocks: a u4 store of
// a Q5_K down plane is a *re-quantization* (~10% weight error), not a lossless
// repack, and the measured end-to-end error is unacceptable.
// ---------------------------------------------------------------------------

bool engine::moe_u4bank_wanted() const {
    static const bool env_on = [] {
        const char * e = si::env::str("PF_MOE_U4BANK");
        return !(e && atoi(e) == 0);
    }();
    if (!env_on || cpu_mode || !m.hp.is_moe() || moe_host_only_) {
        return false;
    }
    // The three-tier expert cache (and its host split) owns residency; the bank
    // is the fully-resident path only.  A recorded graph over a host-decided
    // residency set cannot coexist with it.
    if (moe_cfg_.host_only || moe_cfg_.resident_per_layer > 0 || moe_cfg_.vram_mb > 0 || moe_cfg_.ram_mb > 0 ||
        moe_cfg_.ram_tier) {
        return false;
    }
    return true;
}

// The u4 plane of one expert (common/w4.h): vals [N][K/2] at +0, then the f16
// step plane [K/G][N] and the f16 offset plane, G = PF_W4_GROUP (32 default).
static void u4_plane_of(int K, int N, size_t & vals_b, size_t & scale_b, size_t & plane) {
    vals_b = (size_t)N * (size_t)(K / 2);
    scale_b = (size_t)(K / si::w4_group()) * (size_t)N * 2;
    plane = vals_b + 2 * scale_b;
}

static bool u4_can_bank(const moe_wt & t) {
    return t.ok() && t.type == 12 /* Q4_K */ && t.K > 0 && t.N > 0 && (t.K % 256) == 0 &&
           (t.K % si::w4_group()) == 0 && si::w4_supported(t.type);
}

// Bank encoding for a gate/up tensor: 1 = u4 (Q4_K nibbles), 2 = cb4 (IQ4_XS
// codebook indices), 0 = not bankable (stays on the raw grouped path).  cb4 is
// kept lossless by storing the native 4-bit IQ4_XS index and applying the
// kvalues_iq4nl codebook in the kernel; it needs the native per-32 scale, so it
// is only offered at PF_W4_GROUP=32 (the default).
static int moe_bank_type(const moe_wt & t) {
    if (u4_can_bank(t)) {
        return 1;
    }
    if (t.ok() && t.type == 23 /* IQ4_XS */ && t.K > 0 && t.N > 0 && (t.K % 256) == 0 &&
        (t.K % 128) == 0 && (t.N % 128) == 0 && si::w4_group() == 32) {
        return 2;
    }
    return 0;
}

bool engine::setup_moe_u4_bank(int dev, dnnl_gemm & D, sycl::queue & qd, bool force) {
    if (!moe_u4bank_wanted() && !force) {
        return false;
    }
    const int nL = m.hp.n_layer;
    const size_t nRows = (size_t)nL + (m.mtp.moe.ok() ? 1 : 0);
    if (moe_u4_bank_.size() < nRows) {
        moe_u4_bank_.resize(nRows, 0);
        moe_u4_gplane_.resize(nRows, 0);
        moe_u4_uplane_.resize(nRows, 0);
    }
    // One pinned staging buffer, sized for the largest tensor this device owns.
    // `need_bytes` is the full fused u4 store this device's layers would occupy.
    size_t stage_bytes = 0, need_bytes = 0;
    for (int il = 0; il < nL; il++) {
        if (layer_dev_[(size_t)il] != dev) {
            continue;
        }
        const moe_t & M = m.layers[(size_t)il].moe;
        if ((size_t)il < moe_u4_bank_.size() && moe_u4_bank_[(size_t)il]) {
            continue; // already served by the uniform PF_Q4_U4_ALL store
        }
        if (!moe_bank_type(M.gate_exps) || !moe_bank_type(M.up_exps) ||
            M.gate_exps.K != M.up_exps.K || M.gate_exps.N != M.up_exps.N) {
            continue;
        }
        size_t vb, sb, pl;
        u4_plane_of(M.gate_exps.K, M.gate_exps.N, vb, sb, pl);
        stage_bytes = std::max(stage_bytes, 2 * pl * (size_t)M.gate_exps.E);
        need_bytes += 2 * pl * (size_t)M.gate_exps.E;
    }
    if (!stage_bytes) {
        return false;
    }
    // Capacity check.  The u4 gate/up bank is a DEVICE store (oneDNN registers
    // each expert at a stable address), so it must live beside the dense
    // weights, the KV pool and the activation scratch that are already
    // allocated.  A smaller model whose whole expert set fits in u4 (the 35B)
    // packs it; a model whose set does not (the 104 GiB Qwen3.8-Flash-Next on
    // 2x16GB) keeps the raw routed experts rather than over-committing the card
    // - the previous behaviour faulted the copy with DEVICE_LOST.  Whether it
    // fits is a device fact (card count, free memory after KV), not a model
    // fact, so it is decided here and not as a profile default: the same 104 GiB
    // model *can* use the bank on a box with enough per-device memory.
    {
        size_t avail = 0;
        try {
            const sycl::device dv = qd.get_device();
            const uint64_t total = dv.get_info<sycl::info::device::global_mem_size>();
            uint64_t freeb = 0;
            if (dv.has(sycl::aspect::ext_intel_free_memory)) {
                freeb = dv.get_info<sycl::ext::intel::info::device::free_memory>();
            }
            const size_t own = dev < (int)dev_used_bytes_.size() ? dev_used_bytes_[(size_t)dev] : 0;
            const size_t own_avail = total > own ? (size_t)(total - own) : 0;
            // free_memory is the accurate figure when present; own_avail is the
            // engine-accounting fallback.  Take the smaller so a stale free
            // aspect cannot let the copy run past the card.  On an iGPU the
            // Level-Zero free_memory aspect reports a small fixed figure while
            // the unified pool is nearly empty, which would reject a u4 bank
            // that fits; the queue's caps.trust_free_mem (0 on Xe2, 1 on the
            // A770/Xe-LP) and PF_Q4_BANK_CLAMP=0 (the same switch the hot bank
            // uses) make this gate trust the engine's own accounting instead.
            const bool clamp_on = si::dev::profile_flag(qd, "PF_Q4_BANK_CLAMP",
                                                        si::dev::for_queue(qd).caps.trust_free_mem != 0);
            const bool trust_own = !clamp_on;
            avail = (freeb && !trust_own) ? (size_t)std::min<uint64_t>(freeb, own_avail) : own_avail;
        } catch (...) {
            avail = 0; // query unsupported: preserve the old "try it" behaviour
        }
        // The KV pool and activation scratch are already allocated when this
        // runs; this is only the driver/primitive margin.  Keep it modest so a
        // model can actually use the memory it fits in (the old 1 GiB per card
        // cost >300k tokens of i4 KV headroom on 2x16GB).
        const size_t reserve =
                (size_t)std::max(0, si::env::i32("PF_Q4_BANK_RESERVE_MB", 128)) * 1048576ull;
        // The hot bank is what makes a u4 layer CORRECT: its down plane is
        // the per-layer slot array, and a pair whose expert has no slot
        // contributes zero.  A u4 bank that fits but
        // leaves the hot bank starved is therefore not a win - it silently
        // drops most experts (measured on 2x A770: 65 of 256 slots on the
        // busier card, and the model emitted `# 1000...` / prompt echoes).  A
        // layer reaches full residency - and only then gets the static
        // identity map - when its slots cover all experts, so reserve the
        // hot bank's full-residency bytes here and let u4 yield to it.  The
        // hot bank holds only the down plane for a u4 layer, and the down
        // int8 bank (if the governor keeps it) replaces the down plane, so
        // price the smallest configuration that still reaches full residency.
        // Price a full-residency hot bank for this device: for the layers the u4
        // bank takes, the hot slot holds the down plane; the layers the u4 bank
        // does not take (Q5_K gate/up) keep raw gate+up+down in the hot bank.
        // Each slot is one expert plane per layer, so the full 256-expert set is
        // E times the per-slot sum - multiplying by E was missing here and made
        // the check think a full hot bank cost ~36 MiB instead of several GiB.
        size_t hot_slot = 0;
        for (int il = 0; il < nL; il++) {
            if (layer_dev_[(size_t)il] != dev) {
                continue;
            }
            const moe_t & M = m.layers[(size_t)il].moe;
            if (!M.ok()) {
                continue;
            }
            const bool u4l = moe_bank_type(M.gate_exps) && moe_bank_type(M.up_exps)
                             && M.gate_exps.K == M.up_exps.K && M.gate_exps.N == M.up_exps.N;
            if (u4l) {
                hot_slot += M.down_exps.plane_bytes;
            } else {
                hot_slot += M.gate_exps.plane_bytes + M.up_exps.plane_bytes + M.down_exps.plane_bytes;
            }
        }
        const size_t hot_full = hot_slot * (size_t)m.hp.n_expert;
        if (avail && need_bytes + hot_full + reserve > avail) {
            si::logf(
                    "[moe] u4 gate/up bank (dev %d): needs %.0f MiB, only %.0f MiB free after the hot bank's "
                    "full residency (%.0f MiB) and a %zu MiB reserve - keeping the raw routed experts\n",
                    dev, (double)need_bytes / 1048576.0, (double)avail / 1048576.0, (double)hot_full / 1048576.0,
                    reserve / 1048576);
            return false;
        }
    }
    uint8_t * stage = sycl::malloc_host<uint8_t>(stage_bytes, qd);
    if (!stage) {
        si::logf("[moe] u4 gate/up bank: pinned staging allocation failed - keeping the raw experts\n");
        return false;
    }
    auto now = [] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    const double t_start = now();
    double pack_s = 0, copy_s = 0;
    size_t bank_bytes = 0;
    int banked_layers = 0;
    std::vector<const void *> registered;

    // Pack gate and up into ONE per-expert plane so a single N=2N GEMM computes
    // both: vals [2N][K/2] (gate rows then up rows), then the f16 scale plane
    // [K/G][2N] and the f16 off plane [K/G][2N], with each group's N gate
    // entries followed by its N up entries.  One primitive + one correction
    // matmul per expert instead of two of each is the whole point: at this
    // shape oneDNN's per-execute cost is comparable to its compute.
    auto pack_fused = [&](const moe_wt & tg, const moe_wt & tu, uint8_t ** out, bool cb4) -> size_t {
        size_t vbg, sbg, plg, vbu, sbu, plu;
        u4_plane_of(tg.K, tg.N, vbg, sbg, plg);
        u4_plane_of(tu.K, tu.N, vbu, sbu, plu);
        if (plg != plu || vbg != vbu || tg.N != tu.N || tg.K != tu.K) {
            return 0;
        }
        const int N = tg.N, K = tg.K, G = si::w4_group();
        const int ng = K / G;
        const size_t vb2 = 2 * vbg;                     // vals bytes
        const size_t sb2 = (size_t)ng * (size_t)(2 * N) * 2; // one scale/off plane
        const size_t pl2 = vb2 + 2 * sb2;
        const size_t bytes = pl2 * (size_t)tg.E;
        const double p0 = now();
        std::atomic<int> bad{0};
        std::vector<std::thread> th;
        const int NT = 8;
        for (int w = 0; w < NT; w++) {
            th.emplace_back([&, w] {
                si::w4t sg, su;
                si::cb4t cg, cu;
                for (int e = w; e < tg.E; e += NT) {
                    uint8_t * d = stage + (size_t)e * pl2;
                    uint16_t * sc = reinterpret_cast<uint16_t *>(d + vb2);
                    uint16_t * of = sc + (size_t)ng * (size_t)(2 * N);
                    if (cb4) {
                        if (!si::cb4_pack(tg.type, tg.plane(e), K, N, cg) ||
                            !si::cb4_pack(tu.type, tu.plane(e), K, N, cu)) {
                            bad = 1;
                            return;
                        }
                        std::memcpy(d, cg.idx.data(), vbg);
                        std::memcpy(d + vbg, cu.idx.data(), vbu);
                        for (int g = 0; g < ng; g++) {
                            std::memcpy(sc + (size_t)g * (2 * N), cg.scale.data() + (size_t)g * N, (size_t)N * 2);
                            std::memcpy(sc + (size_t)g * (2 * N) + N, cu.scale.data() + (size_t)g * N, (size_t)N * 2);
                            // IQ4_XS carries the sign in the codebook: off = 0.
                            std::memset(of + (size_t)g * (2 * N), 0, (size_t)(2 * N) * 2);
                        }
                    } else {
                        if (!si::w4_pack(tg.type, tg.plane(e), K, N, sg) ||
                            !si::w4_pack(tu.type, tu.plane(e), K, N, su)) {
                            bad = 1;
                            return;
                        }
                        std::memcpy(d, sg.vals.data(), vbg);
                        std::memcpy(d + vbg, su.vals.data(), vbu);
                        for (int g = 0; g < ng; g++) {
                            std::memcpy(sc + (size_t)g * (2 * N), sg.scale.data() + (size_t)g * N, (size_t)N * 2);
                            std::memcpy(sc + (size_t)g * (2 * N) + N, su.scale.data() + (size_t)g * N,
                                        (size_t)N * 2);
                            std::memcpy(of + (size_t)g * (2 * N), sg.off.data() + (size_t)g * N, (size_t)N * 2);
                            std::memcpy(of + (size_t)g * (2 * N) + N, su.off.data() + (size_t)g * N, (size_t)N * 2);
                        }
                    }
                }
            });
        }
        for (auto & x : th) {
            x.join();
        }
        pack_s += now() - p0;
        if (bad) {
            return 0;
        }
        uint8_t * bank = sycl::malloc_device<uint8_t>(bytes, qd);
        if (!bank) {
            return 0;
        }
        const double c0 = now();
        qd.memcpy(bank, stage, bytes).wait();
        copy_s += now() - c0;
        if (!cb4) {
            // u4 registers with oneDNN (dense/M=1 path); a cb4 plane holds
            // codebook indices, not u4 values, so it is NOT a oneDNN store - the
            // decode reads it through moe_cb4_gemv_launch instead.
            for (int e = 0; e < tg.E; e++) {
                uint8_t * b = bank + (size_t)e * pl2;
                if (!D.add_weight_w4_dev((const void *)b, b, b + vb2, b + vb2 + sb2, K, 2 * N)) {
                    si::logf("[moe] u4 bank: oneDNN rejected the fused store (K=%d N=%d e=%d)\n", K, 2 * N, e);
                    return 0;
                }
                registered.push_back((const void *)b);
            }
        }
        *out = bank;
        return bytes;
    };

    for (int il = 0; il < nL; il++) {
        if (layer_dev_[(size_t)il] != dev) {
            continue;
        }
        const moe_t & M = m.layers[(size_t)il].moe;
        if ((size_t)il < moe_u4_bank_.size() && moe_u4_bank_[(size_t)il]) {
            continue; // already served by the uniform PF_Q4_U4_ALL store
        }
        const int btype = moe_bank_type(M.gate_exps);
        if (!btype || moe_bank_type(M.up_exps) != btype) {
            continue;
        }
        // The prefill dispatch reads K/N from the model's hparams, so a tensor
        // with a different geometry must stay on the raw path.
        if (M.gate_exps.K != m.hp.n_embd || M.gate_exps.N != m.hp.n_ff_exp ||
            M.up_exps.K != M.gate_exps.K || M.up_exps.N != M.gate_exps.N) {
            continue;
        }
        uint8_t * bg = nullptr;
        const size_t gb = pack_fused(M.gate_exps, M.up_exps, &bg, btype == 2);
        if (!gb) {
            if (bg) {
                sycl::free(bg, qd);
            }
            continue;
        }
        m.page_out_host(M.gate_exps.data, M.gate_exps.total_bytes());
        m.page_out_host(M.up_exps.data, M.up_exps.total_bytes());
        if (weight_maps_.size() <= (size_t)dev) {
            weight_maps_.resize((size_t)dev + 1);
        }
        weight_maps_[(size_t)dev][M.gate_exps.data] = bg;
        weight_maps_[(size_t)dev][M.up_exps.data] = bg;
        if (dev_used_bytes_.size() <= (size_t)dev) {
            dev_used_bytes_.resize((size_t)dev + 1, 0);
        }
        dev_used_bytes_[(size_t)dev] += gb;
        size_t vb, sb, pl;
        u4_plane_of(M.gate_exps.K, M.gate_exps.N, vb, sb, pl);
        moe_u4_bank_[(size_t)il] = btype;
        moe_u4_gplane_[(size_t)il] = 2 * pl;
        moe_u4_uplane_[(size_t)il] = 2 * pl;
        bank_bytes += gb;
        banked_layers++;
    }
    sycl::free(stage, qd);
    if (banked_layers) {
        moe_u4_any_ = true;
        si::logf(
                "[moe] u4 gate/up bank (dev %d): %d layers, %.1f MiB on device, packed %.2f s in %.2f s of copies "
                "(%.2f s total, %zu experts)\n",
                dev, banked_layers, (double)bank_bytes / (1024.0 * 1024.0), pack_s, copy_s, now() - t_start,
                registered.size());
        return true;
    }
    return false;
}

void engine::moe_u4_setup_all() {
    // Opt-in on-demand u4 (PF_Q4_U4_STAGE): the hot bank packs each selected
    // expert's gate/up into a u4 slot bank during upload instead of building a
    // full-resident device bank, so the whole set does not need to fit.  Skip
    // the full-resident build; q4_alloc_banks() owns the staged allocation.
    if (si::env::i32("PF_Q4_U4_STAGE", 0) != 0) {
        return;
    }
    // qwen4exp forward mechanism: the default is the model profile's declared
    // capability AND the queue's device capability (caps.u4_bank: 0 on Xe2,
    // where the bank is slower and hangs under SYCL-graph replay), so a generic
    // MoE (which never calls this) is unaffected.  PF_Q4_U4BANK still overrides
    // either way for an A/B (=1 forces it on for a device-profile measurement,
    // =0 disables it).  Resolved per device because a heterogeneous --layer-map
    // may mix cards.
    const bool decl_model = mp_ && mp_->policy.u4_expert_bank;
    const int nd = multi_dev ? (int)backends_.size() : 1;
    for (int dev = 0; dev < nd; dev++) {
        if (!dnnl_for(dev) || dev >= (int)dnnl_dev_.size() || !dnnl_dev_[(size_t)dev]) {
            continue;
        }
        sycl::queue & qd = dev_queue(dev);
        const bool want = si::dev::profile_flag(qd, "PF_Q4_U4BANK",
                                                decl_model && si::dev::for_queue(qd).caps.u4_bank != 0);
        if (!want) {
            continue;
        }
        setup_moe_u4_bank(dev, *dnnl_dev_[(size_t)dev], qd, /*force=*/true);
    }
    if (moe_u4_any_) {
        // qwen4exp builds its u4 bank here, after alloc_buffers()/moe_acts_alloc()
        // already ran, so the pre-bank predicate missed the bank scratch: the
        // fused gate/up GEMV wrote through a null `gu`, and the fused
        // gate/up+silu+quant kernel's `A.csr_xq/asa/xs` test failed so it never
        // ran (32 launches/token left on the two-kernel path).  Allocate the
        // per-device scratch for the devices that actually hold a bank layer.
        const int nL = m.hp.n_layer;
        for (int d = 0; d < nd && (size_t)d < moe_as_.size(); d++) {
            bool has_bank = false;
            for (int il = 0; il < nL; il++) {
                const int ldev = multi_dev ? layer_dev_[(size_t)il] : 0;
                if (ldev == d && (size_t)il < moe_u4_bank_.size() && moe_u4_bank_[(size_t)il]) {
                    has_bank = true;
                    break;
                }
            }
            if (!has_bank) {
                continue;
            }
            // qwen4exp's forward has no generic A.gather consumer; skip it.
            // Its fused decode consumes pair rows at n_ff_exp width; only the
            // opt-in PF_Q4_XMX=3 prefill path needs n_embd + csr_corr.
            const bool xmx3 = si::env::i32("PF_Q4_XMX", 0) == 3;
            moe_bank_scratch_alloc(d, /*need_u4=*/true, /*need_gather=*/false,
                                   xmx3 ? m.hp.n_embd : m.hp.n_ff_exp, /*need_corr=*/xmx3);
        }
    }
}

bool engine::moe_u4_bank_ok(int dev, int moe_il) const {
    if (!moe_u4_any_ || moe_il < 0 || (size_t)moe_il >= moe_u4_bank_.size() || !moe_u4_bank_[(size_t)moe_il]) {
        return false;
    }
    if (dev < 0 || (size_t)dev >= dnnl_dev_.size() || !dnnl_dev_[(size_t)dev]) {
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Routed-expert int8 down bank (PF_MOE_DOWN_I8).
//
// The down projection is 1.08 T-MAC of the 3213-token prefill and the fp32
// tiled kernel runs it at 0.51 T-MAC/s, which is this card's fp32 FMA peak
// (64 EU).  The same values in int8 let oneDNN's int8 matmul run it at ~2.5x;
// Q5_K/Q6_K have no native int8 store, so the bank re-quantizes each expert
// plane once at load exactly as dnnl_gemm::add_weight() would (per-32-group
// amax/127, f16 step) - the same accuracy class as the engine's dense int8
// conversion (0.5-1% weight error), not a 4-bit re-quantization.  Q6_K's
// per-16 source scales are folded into the same per-32 grid.
//
// The bank replaces the raw upload: `weight_maps_` is pre-registered so
// upload_device_weights skips the raw planes, and the mmap pages are released.
// plane = N*K int8 + (K/32)*N f16 step.
// ---------------------------------------------------------------------------

bool engine::moe_down_i8_wanted() const {
    static const bool env_on = [] {
        const char * e = si::env::str("PF_MOE_DOWN_I8");
        return !(e && atoi(e) == 0);
    }();
    if (!env_on || cpu_mode || !m.hp.is_moe() || moe_host_only_) {
        return false;
    }
    if (moe_cfg_.host_only || moe_cfg_.resident_per_layer > 0 || moe_cfg_.vram_mb > 0 || moe_cfg_.ram_mb > 0 ||
        moe_cfg_.ram_tier) {
        return false;
    }
    return true;
}

bool engine::moe_down_i8_bank_ok(int dev, int moe_il) const {
    if (!moe_i8_any_ || moe_il < 0 || (size_t)moe_il >= moe_i8_bank_.size() || !moe_i8_bank_[(size_t)moe_il]) {
        return false;
    }
    if (dev < 0 || (size_t)dev >= dnnl_dev_.size() || !dnnl_dev_[(size_t)dev]) {
        return false;
    }
    return true;
}

bool engine::setup_moe_down_i8_bank(int dev, dnnl_gemm & D, sycl::queue & qd) {
    if (!moe_down_i8_wanted()) {
        return false;
    }
    const int nL = m.hp.n_layer;
    const size_t nRows = (size_t)nL + (m.mtp.moe.ok() ? 1 : 0);
    if (moe_i8_bank_.size() < nRows) {
        moe_i8_bank_.resize(nRows, 0);
        moe_i8_plane_.resize(nRows, 0);
    }
    const long cap_bytes = (long)si::env::i32("PF_MOE_DOWN_I8_MB", 0) * 1024L * 1024L;
    size_t used = 0;
    int banked = 0;
    const double t0 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    for (int il = 0; il < nL; il++) {
        if (layer_dev_[(size_t)il] != dev) {
            continue;
        }
        const moe_t & M = m.layers[(size_t)il].moe;
        const moe_wt & T = M.down_exps;
        // Q5_K / Q6_K only; the dispatch needs the model's geometry.
        if (!T.ok() || (T.type != 13 && T.type != 14) || T.K != m.hp.n_ff_exp || T.N != m.hp.n_embd ||
            (T.K % 32) != 0 || T.E <= 0) {
            continue;
        }
        if (T.type != 13) {
            continue; // Q6_K has per-16 scales; the tiled path keeps it exact
        }
        const int K = T.K, N = T.N, E = T.E;
        const size_t ng = (size_t)K / 32;
        const size_t vb = (size_t)N * (size_t)K;
        // vals [N][K] int8 + step [ng][N] f16 + off [ng][N] f16
        const size_t plane = vb + ng * (size_t)N * 4;
        const size_t bytes = plane * (size_t)E;
        if (cap_bytes > 0 && used + bytes > (size_t)cap_bytes) {
            continue;
        }
        uint8_t * stage = sycl::malloc_host<uint8_t>(bytes, qd);
        if (!stage) {
            si::logf("[moe] down int8 bank: %.1f MiB staging failed\n", (double)bytes / (1024.0 * 1024.0));
            break;
        }
        const size_t row_bytes = (size_t)quant_row_bytes(T.type, K);
        std::vector<std::thread> th;
        const int NT = 8;
        for (int w = 0; w < NT; w++) {
            th.emplace_back([&, w] {
                std::vector<float> fr((size_t)K);
                for (int e = w; e < E; e += NT) {
                    const uint8_t * src = (const uint8_t *)T.plane(e);
                    uint8_t * dst = stage + (size_t)e * plane;
                    int8_t * q8 = (int8_t *)dst;
                    uint16_t * sc = (uint16_t *)(dst + vb);
                    uint16_t * of = sc + ng * (size_t)N;
                    for (int n = 0; n < N; n++) {
                        const uint8_t * rowp = src + (size_t)n * row_bytes;
                        dequantize_row(T.type, rowp, fr.data(), K);
                        int8_t * qr = q8 + (size_t)n * K;
                        for (size_t g = 0; g < ng; g++) {
                            const block_q5_K * blk = (const block_q5_K *)rowp + (g / 8);
                            const int sb = (int)(g % 8);
                            uint8_t sci = 0, mii = 0;
                            get_scale_min_k4(sb, blk->scales, &sci, &mii);
                            const float d = ggml_half_to_float(blk->d);
                            const float dmin = ggml_half_to_float(blk->dmin);
                            const float st = d * (float)sci;
                            const float ofv = -(dmin * (float)mii);
                            sc[g * (size_t)N + (size_t)n] = ggml_float_to_half(st);
                            of[g * (size_t)N + (size_t)n] = ggml_float_to_half(ofv);
                            // Preserve the native 5-bit q: round((v - off)/step)
                            // recovers the integer the block encoded, so the only
                            // loss is the f16 rounding of step/off (the same
                            // error class the u4 gate/up bank already has).
                            const float inv = st != 0.f ? 1.0f / st : 0.f;
                            for (int k = 0; k < 32; k++) {
                                int qv = 0;
                                if (st != 0.f) {
                                    qv = (int)std::lround((fr[g * 32 + (size_t)k] - ofv) * inv);
                                }
                                qr[g * 32 + (size_t)k] = (int8_t)std::max(0, std::min(31, qv));
                            }
                        }
                    }
                }
            });
        }
        for (auto & x : th) {
            x.join();
        }
        uint8_t * bank = sycl::malloc_device<uint8_t>(bytes, qd);
        if (!bank) {
            sycl::free(stage, qd);
            si::logf("[moe] down int8 bank: %.1f MiB device allocation failed\n",
                    (double)bytes / (1024.0 * 1024.0));
            break;
        }
        qd.memcpy(bank, stage, bytes).wait();
        sycl::free(stage, qd);
        bool all_ok = true;
        for (int e = 0; e < E && all_ok; e++) {
            uint8_t * b = bank + (size_t)e * plane;
            all_ok = D.add_weight_i8_dev((const void *)b, b, b + vb, b + vb + ng * (size_t)N * 2, K, N);
        }
        if (!all_ok) {
            sycl::free(bank, qd);
            si::logf("[moe] down int8 bank: oneDNN rejected layer %d\n", il);
            continue;
        }
        m.page_out_host(T.data, T.total_bytes());
        if (weight_maps_.size() <= (size_t)dev) {
            weight_maps_.resize((size_t)dev + 1);
        }
        weight_maps_[(size_t)dev][T.data] = bank;
        if (dev_used_bytes_.size() <= (size_t)dev) {
            dev_used_bytes_.resize((size_t)dev + 1, 0);
        }
        dev_used_bytes_[(size_t)dev] += bytes;
        moe_i8_bank_[(size_t)il] = 1;
        moe_i8_plane_[(size_t)il] = plane;
        used += bytes;
        banked++;
    }
    if (banked) {
        // Compile every bucket's primitive now: creating one between queued
        // expert GEMMs was measurably non-deterministic (same routing, different
        // logits) when the per-expert M bucket mixed shapes inside a layer.
        int Ms[] = {32, 64, 96, 128, 256};
        D.warm_i8(m.hp.n_ff_exp, m.hp.n_embd, Ms, 5);
        moe_i8_any_ = true;
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() - t0;
        si::logf("[moe] down int8 bank (dev %d): %d layers, %.1f MiB on device (%.2f s)\n", dev, banked,
                (double)used / (1024.0 * 1024.0), dt);
        return true;
    }
    return false;
}


// ---------------------------------------------------------------------------
// Deferred expert-bank governor (PF_MOE_BANK_AUTO).
//
// The two routed-expert banks are load-time caches that replace the raw GGUF
// planes, and both cost MORE device bytes than the planes they replace on this
// card: u4 gate/up is 0.625 B/w against Q4_K's 0.5625, and the int8 down store
// is 1.125 B/w against Q5_K's 0.6875.  On a shared-memory iGPU (Lunar Lake:
// 28.12 GiB "device" memory out of a 30 GB host) those bytes come straight out
// of the host's RAM, so committing both banks and then sizing the KV pool for a
// long context is what leaves the host with ~1 GiB and can kill it.
//
// The decision cannot be made where the banks used to be built: at that point
// the KV pool and the activation/state buffers do not exist yet.  So the raw
// gate/up/down planes are deferred out of upload_device_weights(), and
// finalize_moe_banks() runs at the end of alloc_buffers(), when the real
// remaining memory is known.  It keeps the banks that fit above a reserve and
// uploads the rest raw.
//
// Shed order is down-first, by measured value per byte: the down bank is 4.1 GiB
// for ~4% of the prefill, the u4 gate/up bank is 1.3 GiB for ~21% of it.
// ---------------------------------------------------------------------------

bool engine::moe_bank_auto() const {
    static const bool on = [] {
        const char * e = si::env::str("PF_MOE_BANK_AUTO");
        return !(e && atoi(e) == 0);
    }();
    return on && multi_dev && !cpu_mode && m.hp.is_moe() && !moe_host_only_;
}

bool engine::moe_u4bank_eligible(const moe_t & M) const {
    if (!moe_u4bank_wanted()) {
        return false;
    }
    if (!moe_bank_type(M.gate_exps) || moe_bank_type(M.up_exps) != moe_bank_type(M.gate_exps)) {
        return false;
    }
    // The prefill dispatch reads K/N from the model's hparams, so a tensor with
    // a different geometry must stay on the raw path (setup_moe_u4_bank applies
    // the same test).
    return M.gate_exps.K == m.hp.n_embd && M.gate_exps.N == m.hp.n_ff_exp && M.up_exps.K == M.gate_exps.K &&
           M.up_exps.N == M.gate_exps.N;
}

bool engine::moe_down_i8_eligible(const moe_wt & T) const {
    if (!moe_down_i8_wanted()) {
        return false;
    }
    return T.ok() && T.type == 13 && T.K == m.hp.n_ff_exp && T.N == m.hp.n_embd && (T.K % 32) == 0 && T.E > 0;
}

void engine::upload_raw_tensor(int dev, const moe_wt & t, const char * why) {
    if (!t.data || t.total_bytes() == 0) {
        return;
    }
    if (weight_maps_.size() <= (size_t)dev) {
        weight_maps_.resize((size_t)dev + 1);
    }
    if (weight_maps_[(size_t)dev].count(t.data)) {
        return;
    }
    sycl::queue & qd = (dev < (int)dev_queues_.size() && dev_queues_[(size_t)dev]) ? *dev_queues_[(size_t)dev] : q;
    void * g = sycl::malloc_device(t.total_bytes(), qd);
    if (!g) {
        throw std::runtime_error(std::string("expert raw upload failed (out of device memory): ") + why);
    }
    qd.memcpy(g, t.data, t.total_bytes()).wait();
    weight_maps_[(size_t)dev][t.data] = g;
    if (dev_used_bytes_.size() <= (size_t)dev) {
        dev_used_bytes_.resize((size_t)dev + 1, 0);
    }
    dev_used_bytes_[(size_t)dev] += t.total_bytes();
    m.page_out_host(t.data, t.total_bytes());
}

void engine::finalize_moe_banks() {
    if (!moe_bank_auto()) {
        return;
    }
    long reserve_mb = 2048;
    if (const char * e = si::env::str("PF_MOE_BANK_RESERVE_MB")) {
        reserve_mb = atol(e);
    }
    if (reserve_mb < 0) {
        reserve_mb = 0;
    }
    const int nL = m.hp.n_layer;
    for (int dev = 0; dev < (int)dev_queues_.size(); dev++) {
        if (dev_kind_[(size_t)dev] != 0 || !dev_queues_[(size_t)dev] || (size_t)dev >= dnnl_dev_.size() ||
            !dnnl_dev_[(size_t)dev]) {
            continue;
        }
        size_t gu_bank = 0, gu_raw = 0, dn_bank = 0, dn_raw = 0;
        int gu_layers = 0, dn_layers = 0;
        for (int il = 0; il < nL; il++) {
            if (layer_dev_[(size_t)il] != dev) {
                continue;
            }
            const moe_t & M = m.layers[(size_t)il].moe;
            if (!M.ok()) {
                continue;
            }
            if (moe_u4bank_eligible(M)) {
                size_t vb = 0, sb = 0, pl = 0;
                u4_plane_of(M.gate_exps.K, M.gate_exps.N, vb, sb, pl);
                gu_bank += 2 * pl * (size_t)M.gate_exps.E;
                gu_raw += M.gate_exps.total_bytes() + M.up_exps.total_bytes();
                gu_layers++;
            }
            if (moe_down_i8_eligible(M.down_exps)) {
                const size_t ng = (size_t)M.down_exps.K / 32;
                dn_bank += ((size_t)M.down_exps.N * (size_t)M.down_exps.K + ng * (size_t)M.down_exps.N * 4) *
                           (size_t)M.down_exps.E;
                dn_raw += M.down_exps.total_bytes();
                dn_layers++;
            }
        }
        if (!gu_layers && !dn_layers) {
            continue;
        }
        uint64_t total = 0;
        try {
            total = dev_queues_[(size_t)dev]->get_device().get_info<sycl::info::device::global_mem_size>();
        } catch (...) {
        }
        const int64_t reserve = (int64_t)reserve_mb * 1024 * 1024;
        const int64_t room = (int64_t)total - reserve - (int64_t)dev_used_bytes_[(size_t)dev];
        bool keep_gu = false;
        bool keep_dn = false;
        const bool opt_both = room >= (int64_t)(gu_bank + dn_bank);
        const bool opt_nodn = room >= (int64_t)(gu_bank + dn_raw);
        const bool opt_none = room >= (int64_t)(gu_raw + dn_raw);
        if (gu_layers && dn_layers) {
            // Preference by measured value per byte: both > gate/up only (the
            // down bank is 4.1 GiB for ~4% of the prefill) > both raw.
            keep_gu = opt_both || opt_nodn;
            keep_dn = opt_both;
            if (!opt_nodn && !opt_none) {
                // Not even the raw planes fit next to the KV pool; take the
                // cheapest and let the upload say what failed.
                keep_gu = false;
            }
            // The u4 gate/up bank makes the hot bank the correctness-critical
            // structure: a pair whose expert has no slot contributes zero.  Its
            // slots hold only the down plane, and the down int8 bank is a
            // LARGER store for the same plane (int8 is 1.06 B/weight against
            // Q4_K/Q5_K's 0.56-0.75), so keeping it can starve the hot bank
            // below a usable coverage while buying ~4% of the prefill.  When the
            // two conflict, the down bank yields (measured on 2x A770: the
            // 17/23 map held 108 of 256 experts with it and ~216 without, and
            // 108 emitted prompt echoes).
            if (keep_dn && keep_gu) {
                int dn_dev_layers = 0;
                for (int il = 0; il < nL; il++) {
                    if (layer_dev_[(size_t)il] == dev && m.layers[(size_t)il].moe.ok() &&
                        moe_down_i8_eligible(m.layers[(size_t)il].moe.down_exps)) {
                        dn_dev_layers++;
                    }
                }
                if (dn_dev_layers > 0) {
                    // What the hot bank's down plane costs over all this card's
                    // layers, at one slot per layer, in each store: the int8
                    // bank (kept) or the raw plane (dropped).
                    const int64_t hot_down_i8 = (int64_t)dn_bank;
                    const int64_t hot_down_raw = (int64_t)dn_raw;
                    // Keep the down int8 bank only if the hot bank still reaches
                    // ~3/4 of the experts with it.
                    const int64_t need = hot_down_i8 + hot_down_raw * 3 / 4;
                    if (room < need) {
                        keep_dn = false;
                        si::logf(
                                "[moe] down int8 bank (dev %d): dropped so the hot bank keeps its residency "
                                "(%lld MiB free, %lld MiB for a 3/4-resident bank)\n",
                                dev, (long long)(room / 1048576), (long long)(need / 1048576));
                    }
                }
            }
        } else if (gu_layers) {
            keep_gu = room >= (int64_t)gu_bank;
        } else if (dn_layers) {
            keep_dn = room >= (int64_t)dn_bank;
        }
        dnnl_gemm & D = *dnnl_dev_[(size_t)dev];
        sycl::queue & qd = *dev_queues_[(size_t)dev];
        if (keep_gu) {
            setup_moe_u4_bank(dev, D, qd);
        }
        if (keep_dn) {
            setup_moe_down_i8_bank(dev, D, qd);
        }
        // Whatever did not get a bank is uploaded raw, before the host pages are
        // released and before build_graphs() resolves the tensor pointers.
        for (int il = 0; il < nL; il++) {
            if (layer_dev_[(size_t)il] != dev) {
                continue;
            }
            const moe_t & M = m.layers[(size_t)il].moe;
            if (!M.ok()) {
                continue;
            }
            if (moe_u4bank_eligible(M) && ((size_t)il >= moe_u4_bank_.size() || !moe_u4_bank_[(size_t)il])) {
                upload_raw_tensor(dev, M.gate_exps, "gate_exps");
                upload_raw_tensor(dev, M.up_exps, "up_exps");
            }
            if (moe_down_i8_eligible(M.down_exps) &&
                ((size_t)il >= moe_i8_bank_.size() || !moe_i8_bank_[(size_t)il])) {
                upload_raw_tensor(dev, M.down_exps, "down_exps");
            }
        }
        si::logf(
                "[moe] expert banks (dev %d): %s; room %.0f MB above a %ld MB reserve, "
                "gate/up u4 %.0f MB vs raw %.0f MB, down int8 %.0f MB vs raw %.0f MB\n",
                dev,
                (keep_gu && keep_dn) ? "keep both"
                : keep_gu            ? "keep gate/up u4, down raw"
                : keep_dn            ? "keep down int8, gate/up raw"
                                     : "both raw (context budget)",
                (double)room / 1048576.0, reserve_mb, (double)gu_bank / 1048576.0, (double)gu_raw / 1048576.0,
                (double)dn_bank / 1048576.0, (double)dn_raw / 1048576.0);
    }
}

// The down projection through the int8 bank: one oneDNN int8 GEMM per
// (expert, 64-pair tile) over the already-quantized pair-row activations.
bool engine::moe_down_i8(int dev, int moe_il, const moe_t & M, int n_pairs, int n_act) {
    if (!moe_down_i8_bank_ok(dev, moe_il) || moe_host_split()) {
        return false;
    }
    dnnl_gemm * D = dnnl_for(dev);
    if (!D) {
        return false;
    }
    const int K = m.hp.n_ff_exp;
    const int N = m.hp.n_embd;
    sycl::queue & qq = dev_queue(dev);
    const auto & A = moe_as_[(size_t)(dev >= 0 ? dev : 0)];
    const uint8_t * bank = (const uint8_t *)wptr(dev, M.down_exps.data);
    const size_t plane = moe_i8_plane_[(size_t)moe_il];
    (void)n_act;
    std::vector<int32_t> active((size_t)m.hp.n_expert + 1), off((size_t)m.hp.n_expert + 1);
    int32_t nact = 0;
    qq.memcpy(&nact, d_moe_nact, sizeof(int32_t));
    qq.memcpy(active.data(), d_moe_active, active.size() * sizeof(int32_t));
    qq.memcpy(off.data(), d_moe_off, off.size() * sizeof(int32_t));
    qq.wait();
    if (nact <= 0) {
        return true;
    }
    // The down activation is already in pair (CSR) order, so only its f16
    // correction plane has to be built; the int8 values and scales are bound
    // directly by gemm_i8_csr.
    static const bool csr_on_d = !si::env::str("PF_MOE_CSR") || si::env::i32("PF_MOE_CSR", 1) != 0;
    static const bool group_corr = si::env::str("PF_MOE_DN_CORR") && si::env::i32("PF_MOE_DN_CORR", 0) != 0;
    const bool use_csr_d = csr_on_d;
    if (use_csr_d && !group_corr) {
        moe_csr_corr_launch(qq, A.asa, A.xs, A.csr_corr, n_pairs, K / 32);
    }
    // ONE M for the whole layer, chosen to minimise padded MAC / oneDNN's
    // measured M-rate ({32,64,96,128,256}: 2.2/3.8/4.5/5.4/4.8 T-MAC/s on this
    // card).  A per-expert M is cheaper in theory but mixes GEMM shapes inside
    // a layer, which measured NON-deterministic here (same routing, different
    // logits between two passes); a uniform M with a multi-tile loop for the
    // few experts wider than it is bit-reproducible, and still avoids the old
    // fixed-128 padding (a chunk's mean is ~40 pairs/expert).
    // Measured: one M of 128 for the whole layer beats the per-expert bucket
    // *and* the cost model that picks 64 (a chunk's mean is ~40 pairs/expert,
    // so 128 does ~2x the MACs, but oneDNN's in-situ rate at 128 is better than
    // 2x its rate at 64; the model's {32,64,96,128} rates were isolated-GEMM
    // numbers and over-value the small shapes).  A single M also keeps the
    // result bit-reproducible - mixing shapes inside a layer measured
    // non-deterministic here.
    const int fixed_tile = std::max(0, si::env::i32("PF_MOE_DN_TILE", si::env::i32("PF_MOE_TILE", 0)));
    // The card profile's measured down tile (arc_a770/iris_xe 128, arc_140v 96)
    // unless the A/B env forces one.  A per-card value because the padding
    // trade scales with the EU count and with oneDNN's M-rate on that part.
    const int prof_dn = si::dev::for_queue(qq).moe.dn_tile;
    const int layer_M = fixed_tile > 0 ? std::min(256, fixed_tile) : (prof_dn > 0 ? prof_dn : 128);
    for (int ia = 0; ia < nact; ia++) {
        const int e = active[(size_t)ia];
        const int p0 = off[(size_t)e];
        const int pe = off[(size_t)e + 1] - p0;
        for (int c = 0; c < pe;) {
            const int rem = pe - c;
            const int Mt = layer_M;
            const int n = std::min(rem, Mt);
            // The down activation is the layer's CSR-ordered d_moe_h, so the
            // tile's rows are contiguous and both the int8 values and the
            // scales are bound directly; the output goes straight into
            // d_moe_acc at the same position (the weighted reduction indexes it
            // through the pair-position map).
            const size_t ng = (size_t)K / 32;
            if (use_csr_d) {
                float * dst = d_moe_acc + (size_t)(p0 + c) * (size_t)N;
                const bool ok = group_corr
                                    ? D->gemm_i8_csr_nocorr(bank + (size_t)e * plane,
                                                            A.xq + (size_t)(p0 + c) * (size_t)K,
                                                            A.asa + (size_t)(p0 + c) * ng, Mt, K, dst, N)
                                    : D->gemm_i8_csr(bank + (size_t)e * plane, A.xq + (size_t)(p0 + c) * (size_t)K,
                                                     A.asa + (size_t)(p0 + c) * ng, A.xs + (size_t)(p0 + c) * ng,
                                                     A.csr_corr + (size_t)(p0 + c) * ng, Mt, K, dst, N);
                if (!ok) {
                    return false;
                }
            } else {
                act_view v = D->quantize_gathered(A.xq, A.asa, A.xs, nullptr, p0 + c, n, 0, Mt, K);
                if (!v.valid() ||
                    !D->gemm(v, bank + (size_t)e * plane, nullptr, 1.0f, Mt, K,
                             d_moe_acc + (size_t)(p0 + c) * (size_t)N, N)) {
                    return false;
                }
            }
            c += n;
        }
    }
    if (use_csr_d && group_corr) {
        // Optional A/B (PF_MOE_DN_CORR=1): one correction pass over the layer
        // instead of one oneDNN correction matmul per expert.  It measured
        // SLOWER than the in-GEMM correction (it writes and re-reads the whole
        // [pairs][N] accumulator), so it is off by default.  The GEMMs run on
        // the oneDNN stream and this is a SYCL queue kernel, so wait for that
        // stream before reading its output.
        D->sync();
        moe_down_corr_add_launch(qq, bank, plane, K, N, d_moe_off, d_moe_active, d_moe_nact, m.hp.n_expert, A.asa,
                                 A.xs, d_moe_acc, N);
    }
    return true;
}

// gate/up through the bank.  Prefill (mode 1/2) runs one oneDNN u4 GEMM per
// active expert over the pairs it owns, in 64-row tiles padded up to the 32/64
// M bucket; a decode runs the M=1 u4 GEMV once per pair.  Both write
// silu(gate)*up into d_moe_h at the *pair* rows, which is the layout the down
// kernel and the weighted reduction already use.
bool engine::moe_gate_up_u4(int dev, int moe_il, const moe_t & M, int n_tok, int n_pairs, int mode) {
    if (!moe_u4_bank_ok(dev, moe_il) || moe_host_split()) {
        return false;
    }
    dnnl_gemm * D = dnnl_for(dev);
    if (!D) {
        return false;
    }
    const int K = m.hp.n_embd;
    const int N = m.hp.n_ff_exp;
    const int k = m.hp.n_expert_used;
    sycl::queue & qq = dev_queue(dev);
    const auto & A = moe_as_[(size_t)(dev >= 0 ? dev : 0)];
    const size_t gp = moe_u4_gplane_[(size_t)moe_il];
    const size_t up = moe_u4_uplane_[(size_t)moe_il];
    const uint8_t * bank_g = (const uint8_t *)wptr(dev, M.gate_exps.data);
    size_t vb, sb, pl;
    u4_plane_of(K, N, vb, sb, pl);
    if (gp != 2 * pl || up != 2 * pl) {
        // The bank was packed for a different geometry than the dispatch would
        // read.  The raw planes are not uploaded, so a silent fallback would be
        // a wrong answer; fail loudly instead.
        throw std::runtime_error("u4 expert bank: layer geometry mismatch");
    }

    if (mode == 0) {
        // ---- decode: one grouped u4 GEMV for gate+up, then the silu ----
        // The router ids stay on the device (the expert is addressed inside the
        // kernel) and the activation is the plain per-32-group int8 tile, so
        // this is two kernels on the queue and records into the decode command
        // graph.  The store is fused ([2N] columns), so one GEMV produces both
        // projections and the silu kernel combines them.
        act_quant_grp_run(qq, d_xnorm, K, n_tok, K, A.xq, A.asa, A.xs);
        // The fused u4 bank is one plane PER EXPERT (setup_moe_u4_bank sizes
        // it 2*pl*E), so this kernel addresses it by expert id: no slot map.
        moe_u4_gemv_launch(qq, bank_g, gp, nullptr, d_moe_ids, n_pairs, A.xq, A.asa, A.xs, K, 2 * N, A.gu, 2 * N,
                           nullptr, k);
        moe_u4_silu_fused_launch(qq, A.gu, n_pairs, N, d_moe_h, N);
        return true;
    }

    // Whether the down bank is present decides the *order* of d_moe_h (CSR
    // pair position for the int8 bank, pair id for the tiled path), not
    // whether the fused gate/up store can be used.
    const bool csr = moe_down_i8_bank_ok(dev, moe_il) && !moe_host_split();

    // ---- prefill grouped u4 GEMM (default on; PF_MOE_GRP_U4_PF=0 restores the per-expert oneDNN loop) ----
    // One launch per projection over every (active expert, column block) of
    // the layer, with the CSR schedule read on the device: no host D2H, no
    // qq.wait(), no per-expert oneDNN dispatch and no per-tile quantize.  It
    // computes the bank's own u4 expression (a different accumulation order),
    // so PF_MOE_GRP_U4_PF=0 restores the oneDNN path below.  The
    // kernel writes pair-id rows; when the int8 down bank consumes CSR rows a
    // single scatter through the pos map restores that layout.  Any missing
    // prerequisite (shape, SLM, scratch) declines and falls through.
    if (mode != 0 && si::env::i32("PF_MOE_GRP_U4_PF", 1) != 0 && A.g2 && A.xq && A.asa && A.xs && (!csr || A.pos)) {
        act_quant_grp_run(qq, d_xnorm, K, n_tok, K, A.xq, A.asa, A.xs);
        // gate into A.g2 at pair-id rows (stride N); the up launch reads that
        // gate back and writes silu(gate)*up either straight to d_moe_h (when
        // down keeps pair-id order) or back into A.g2 for the CSR scatter.
        float * up_out = csr ? A.g2 : d_moe_h;
        if (moe_grp_u4_launch(qq, bank_g, gp, d_moe_off, d_moe_pair, d_moe_active, d_moe_nact, m.hp.n_expert, A.xq,
                              A.asa, A.xs, A.g2, N, K, N, k, nullptr) &&
            moe_grp_u4_launch(qq, bank_g, gp, d_moe_off, d_moe_pair, d_moe_active, d_moe_nact, m.hp.n_expert, A.xq,
                              A.asa, A.xs, up_out, N, K, N, k, A.g2, 1)) {
            if (csr) {
                // d_moe_pos[pair id] = CSR position: permute the kernel's
                // pair-id rows into the layout moe_down_i8 and the weighted
                // reduction consume.
                moe_scatter_launch(qq, A.g2, d_moe_pos, 0, n_pairs, N, d_moe_h, N);
            }
            return true;
        }
        // Declined by the launcher: fall through to the exact oneDNN path.
        // The extra quantize above is benign (it is per row and deterministic).
    }

    // ---- prefill default: per-expert oneDNN u4 GEMM over 64-row tiles ----
    std::vector<int32_t> active((size_t)m.hp.n_expert + 1), off((size_t)m.hp.n_expert + 1);
    int32_t nact = 0;
    qq.memcpy(&nact, d_moe_nact, sizeof(int32_t));
    qq.memcpy(active.data(), d_moe_active, active.size() * sizeof(int32_t));
    qq.memcpy(off.data(), d_moe_off, off.size() * sizeof(int32_t));
    qq.wait(); // the prefill is a direct replay: a per-layer schedule read is legal
    if (nact <= 0) {
        return true;
    }
    // Quantize the activation ONCE per layer; every tile below gathers rows
    // that are already quantized.  The per-tile form gathered 64 f32 rows and
    // re-ran the per-32-group max pass for each tile, ~35 us of the ~70 us a
    // tile cost at 190 tiles/layer.  These are the same bytes (the quantizer is
    // per row), so the GEMM result is unchanged.
    act_quant_grp_run(qq, d_xnorm, K, n_tok, K, A.xq, A.asa, A.xs);
    // One CSR gather for the whole layer instead of one per (expert, tile):
    // the pairs of an expert are contiguous after this, so the GEMM binds the
    // rows directly (gemm_w4_csr) and no per-tile gather kernel runs.
    static const bool csr_on = !si::env::str("PF_MOE_CSR") || si::env::i32("PF_MOE_CSR", 1) != 0;
    const bool use_csr = A.csr_xq && csr_on;
    if (use_csr) {
        moe_csr_gather_i8_launch(qq, A.xq, A.asa, A.xs, d_moe_pair, n_pairs, k, K, A.csr_xq, A.csr_asa, A.csr_xs,
                                 A.csr_corr);
    }
    // Per-expert M bucket: the same trade as the down projection's.  The
    // prefill ladder is {32, 64, 96, 128, 256}; PF_MOE_TILE forces one width.
    const int fixed_tile = std::max(0, si::env::i32("PF_MOE_GU_TILE", si::env::i32("PF_MOE_TILE", 0)));
    // ONE M for the whole layer, chosen to minimise the padded MAC divided by
    // oneDNN's measured M-rate ({32,64,96,128,256}: 2.2/3.8/4.5/5.4/4.8
    // T-MAC/s on this card).  A per-expert M is faster in theory but mixes GEMM
    // shapes inside a layer, which measured NON-deterministic here (same
    // routing, different logits between two passes); a uniform M with a
    // multi-tile loop for the few experts wider than it is bit-reproducible
    // and still avoids the old fixed-128 padding (a chunk's mean is ~40
    // pairs/expert, so 128 spent 3x the MACs of real work).
    // The card profile's measured gate/up tile; 0 keeps the cost model below.
    // arc_140v sets 32: forcing it measures 5.46 s against the cost model's
    // 5.65 s on the 35B (the model's rate table is isolated-GEMM numbers and
    // over-values 96/128 in situ).
    const int prof_gu = si::dev::for_queue(qq).moe.gu_tile;
    int layer_M = prof_gu > 0 ? prof_gu : 32;
    if (fixed_tile > 0) {
        layer_M = std::min(256, fixed_tile);
    } else if (prof_gu <= 0) {
        static const int cand[] = {32, 64, 96, 128, 256};
        static const double rate[] = {2.2, 3.8, 4.5, 5.4, 4.8};
        double best = 1e30;
        for (int ci = 0; ci < 5; ci++) {
            const int Mc = cand[ci];
            long long padded = 0;
            for (int ia = 0; ia < nact; ia++) {
                const int e = active[(size_t)ia];
                const int pe = off[(size_t)e + 1] - off[(size_t)e];
                padded += (long long)((pe + Mc - 1) / Mc) * Mc;
            }
            const double cost = (double)padded / rate[ci];
            if (cost < best) {
                best = cost;
                layer_M = Mc;
            }
        }
    }
    for (int ia = 0; ia < nact; ia++) {
        const int e = active[(size_t)ia];
        const int p0 = off[(size_t)e];
        const int pe = off[(size_t)e + 1] - p0;
        for (int c = 0; c < pe;) {
            const int rem = pe - c;
            const int Mt = layer_M;
            const int n = std::min(rem, Mt);
            // No raw fallback exists once a layer is banked (its Q4_K planes were
            // never uploaded), so a failure here must be an error, not a silent
            // switch to a kernel that would read the u4 bank as Q4_K.
            if (use_csr) {
                // CSR order: the pair range [p0, p0+pe) is contiguous, so the
                // GEMM writes straight into the layer's activation plane and the
                // per-tile scattered silu disappears.  A padded row lands on the
                // next tile's (not yet computed) range, which overwrites it; the
                // tiles are issued in ascending p0 because `active` is the CSR
                // prefix order.  The activation slices are bound directly - no
                // per-tile gather.
                const size_t ng = (size_t)K / 32;
                const int8_t * xa = A.csr_xq + (size_t)(p0 + c) * (size_t)K;
                const uint16_t * sa = A.csr_asa + (size_t)(p0 + c) * ng;
                const float * xsa = A.csr_xs + (size_t)(p0 + c) * ng;
                const uint16_t * co = A.csr_corr + (size_t)(p0 + c) * ng;
                float * go = A.gu + (size_t)(p0 + c) * (size_t)(2 * N);
                if (!D->gemm_w4_csr(bank_g + (size_t)e * gp, xa, sa, xsa, co, Mt, K, go, 2 * N)) {
                    throw std::runtime_error("u4 expert bank: prefill gate/up GEMM failed");
                }
            } else {
                act_view v = D->quantize_gathered(A.xq, A.asa, A.xs, d_moe_pair, p0 + c, n, k, Mt, K);
                if (!v.valid() || !D->gemm_w4(v, bank_g + (size_t)e * gp, nullptr, 1.0f, Mt, K, A.gu, 2 * N)) {
                    throw std::runtime_error("u4 expert bank: prefill gate/up GEMM failed");
                }
                moe_u4_silu_fused_scatter_launch(qq, A.gu, d_moe_pair + (p0 + c), n, N, d_moe_h, N);
            }
            c += n;
        }
    }
    if (csr) {
        moe_u4_silu_fused_launch(qq, A.gu, n_pairs, N, d_moe_h, N);
    } else {
        moe_u4_silu_fused_scatter_launch(qq, A.gu, d_moe_pair, n_pairs, N, d_moe_h, N);
    }
    return true;
}

void engine::bind_moe_acts(int dev) {
    if (moe_as_.empty() || (size_t)dev >= moe_as_.size()) {
        return;
    }
    const moe_act & a = moe_as_[(size_t)dev];
    d_moe_logits = a.logits;
    d_moe_ids = a.ids;
    d_moe_wts = a.wts;
    d_moe_h = a.h;
    d_moe_acc = a.acc;
    d_moe_sh = a.sh;
    d_moe_shout = a.shout;
    d_moe_sg = a.sg;
    d_moe_off = a.off;
    d_moe_cur = a.cur;
    d_moe_pair = a.pair;
    d_moe_pos = a.pos;
    d_moe_active = a.active;
    d_moe_nact = a.nact;
    d_moe_slotmap = a.slotmap;
}

void engine::bind_acts(int dev) {
    if (as_.empty()) {
        return;
    }
    const act_set & a = as_[(size_t)dev];
    d_x = a.x;
    d_xnorm = a.xnorm;
    d_qkv = a.qkv;
    d_z = a.z;
    d_beta = a.beta;
    d_alpha = a.alpha;
    d_conv_out = a.conv_out;
    d_attn_pre = a.attn_pre;
    d_attn_merged = a.attn_merged;
    d_qbuf = a.qbuf;
    d_kbuf = a.kbuf;
    d_vbuf = a.vbuf;
    d_attn_out = a.attn_out;
    d_ffn = a.ffn;
    d_partials = a.partials;
    d_partials_dec = a.partials_dec;
    d_x8 = a.x8;
    d_xmeta = a.xmeta;
    d_xsumq = a.xsumq;
    d_gdn_state = a.gdn_state;
    d_conv_state = a.conv_state;
    bind_moe_acts(dev);
}

void engine::handoff_x(int from, int to, size_t rows, void * staging) {
    if (from == to) {
        return;
    }
    const size_t cap = (size_t)kMaxB * kMaxT;
    if (rows > cap) {
        rows = cap;
    }
    if (rows == 0) {
        return;
    }
    const size_t bytes = rows * m.hp.n_embd * sizeof(float);
    void * buf = staging;
    if (!buf) {
        if (!h_handoff) {
            h_handoff = sycl::malloc_host(cap * m.hp.n_embd * sizeof(float), q);
        }
        buf = h_handoff;
    } else if (buf == (void *)1) {
        // the pipelined prefill's second staging buffer
        if (!h_handoff2_) {
            h_handoff2_ = sycl::malloc_host(cap * m.hp.n_embd * sizeof(float), q);
        }
        buf = h_handoff2_;
    }
    if (!buf) {
        throw std::runtime_error("handoff staging allocation failed");
    }
    sycl::queue & qf = dev_queue(from);
    // wait for the producing device's enqueued layers, then stage through host
    qf.wait();
    qf.memcpy(buf, as_[(size_t)from].x, bytes).wait();
    // the destination copies before its own kernels (in-order queue)
    auto dst = dev_queue(to).memcpy(as_[(size_t)to].x, buf, bytes);
    // ... unless the destination partition is the CPU one, whose kernels are host
    // `par()` workers rather than submissions on that queue.  There is nothing
    // to order them against, so an unwaited copy here races the first host read
    // of as_[to].x: the handoff itself is right, and the receiving layers see a
    // stale or half-written row.  It only shows up on a *decode* handoff (the
    // prefill's phases are pipelined with explicit flushes), which is why the
    // prompt prefill matches and the first generated token is already wrong.
    if (to >= 0 && (size_t) to < dev_kind_.size() && dev_kind_[(size_t) to] == 1) {
        dst.wait();
    }
}

void engine::sync_all() {
    if (multi_dev) {
        for (auto & b : backends_) {
            b->synchronize();
        }
        return;
    }
    backend().synchronize();
}

const void * engine::wptr(int dev, const void * host) const {
    if (!multi_dev) {
        return ws_.ptr(host);
    }
    // Decide by backend kind, not by an empty weight map: a GPU partition's map
    // is never empty (every layer has f32 norms that are uploaded raw), and
    // treating an empty map as "CPU" could silently hand a GPU kernel a host
    // pointer.  A CPU partition reads the mmap directly.
    if (dev >= 0 && dev < (int)dev_kind_.size() && dev_kind_[(size_t)dev] == 1) {
        return host;
    }
    const auto & mp = weight_maps_[(size_t)dev];
    const auto it = mp.find(host);
    if (it == mp.end()) {
        throw std::runtime_error("multi-device: weight tensor " + std::to_string((uintptr_t)host)
                                 + " not uploaded to device " + std::to_string(dev) + "'s partition");
    }
    return it->second;
}

// Upload only the tensors of the layers placed on `dev` (plus the global
// tok_embd / output_norm, which always run on the primary device) so the GPU
// holds just its partition of the weights instead of a whole-file copy.  Each
// tensor gets its own device allocation; wptr() resolves host -> device through
// this map, so the CPU-side layers' weights never occupy GPU memory.
void engine::build_f32_weights() {
    if (!f32_path_ || cpu_mode) {
        return;
    }
    auto add = [&](const wt & w) {
        if (!w.data || w.K <= 0 || w.N <= 0) {
            return;
        }
        const void * key = wptr(0, w.data);
        if (!key || f32_weights_.count(key)) {
            return;
        }
        std::vector<float> buf((size_t)w.K * (size_t)w.N);
        std::vector<float> row((size_t)w.K);
        const char * base = (const char *)w.data;
        const size_t rb = quant_row_bytes(w.type, (size_t)w.K);
        for (int r = 0; r < w.N; r++) {
            dequantize_row(w.type, base + (size_t)r * rb, row.data(), (int64_t)w.K);
            std::memcpy(buf.data() + (size_t)r * w.K, row.data(), (size_t)w.K * sizeof(float));
        }
        float * d = (float *)dev_alloc_on(0, buf.size() * sizeof(float));
        q.memcpy(d, buf.data(), buf.size() * sizeof(float)).wait();
        f32_weights_[key] = f32wt{d, w.K, w.N};
    };
    for (auto & L : m.layers) {
        layer_t::wl wls[7];
        const int nw = L.lay_wts(wls);
        for (int i = 0; i < nw; i++) {
            add(*wls[i].w);
        }
    }
    add(m.output);
    const int maxk = std::max(m.hp.n_embd, m.hp.n_ff);
    const size_t act = (size_t)kMaxB * kMaxT * (size_t)maxk;
    d_f32act = (float *)dev_alloc_on(0, act * sizeof(float));
    si::logf("[dev] f32 GEMM path: %zu tensors\n", f32_weights_.size());
}

void engine::upload_device_weights(int dev) {
    auto & mp = weight_maps_[(size_t)dev];
    std::unordered_set<const void *> need;
    auto addp = [&need](const void * p) {
        if (p) {
            need.insert(p);
        }
    };
    // global tensors (embedding, LM head, output norm) always run on the
    // primary device: only device 0 carries them, which matters because
    // tok_embd + output are ~10 GB for a large-vocab model
    if (dev == (multi_dev ? mtp.mtp_dev : 0) && mtp.mtp_on && mp_ && mp_->spec.mtp) {
        // the MTP layer's F32 norms ride on its own device; tok_embd stays on
        // device 0 (host USM, reachable from every backend in the context)
        const mtp_layer_t & M = m.mtp;
        addp(M.attn_norm);
        addp(M.post_attn_norm);
        addp(M.q_norm);
        addp(M.k_norm);
        addp(M.enorm);
        addp(M.hnorm);
        addp(M.shared_head_norm);
        // the NextN block is a full MoE layer, so its routed experts must be on
        // the draft's device too: mtp_layer_t is not layer_t, so the per-layer
        // upload loop cannot reach them, and without them the draft computes the
        // shared expert only
        addp(M.moe.gate_exps.data);
        addp(M.moe.up_exps.data);
        addp(M.moe.down_exps.data);
        addp(M.moe.gate_inp);
        addp(M.moe.gate_inp_shexp);
    }
    if (dev == 0) {
        addp(m.tok_embd.data);
        addp(m.output.data);
        addp(m.output_norm);
        if (m.extras) {
            m.extras->visit_device_weights(addp);
        }
        if (mtp.mtp_on && mp_ && mp_->spec.mtp) {
            const mtp_layer_t & M = m.mtp;
            addp(M.attn_norm);
            addp(M.post_attn_norm);
            addp(M.q_norm);
            addp(M.k_norm);
            addp(M.enorm);
            addp(M.hnorm);
            addp(M.shared_head_norm);
            addp(M.eh_proj.data);
            addp(M.wq.data);
            addp(M.wk.data);
            addp(M.wv.data);
            addp(M.wo.data);
            addp(M.ffn_gate.data);
            addp(M.ffn_up.data);
            addp(M.ffn_down.data);
            addp(M.shared_head.data);
        }
    }
    int needed_by_layer = 0;
    for (int il = 0; il < m.hp.n_layer; il++) {
        if (layer_dev_[(size_t)il] != dev) {
            continue;
        }
        needed_by_layer++;
        const layer_t & L = m.layers[(size_t)il];
        addp(L.attn_norm);
        addp(L.post_attn_norm);
        addp(L.ffn_gate.data);
        addp(L.ffn_up.data);
        addp(L.ffn_down.data);
        if (L.recurrent) {
            addp(L.wqkv.data);
            addp(L.wgate.data);
            addp(L.ssm_beta.data);
            addp(L.ssm_alpha.data);
            addp(L.ssm_out.data);
            addp(L.ssm_a);
            addp(L.ssm_dt);
            addp(L.ssm_norm);
            addp(L.ssm_conv1d);
        } else {
            addp(L.wq.data);
            addp(L.wk.data);
            addp(L.wv.data);
            addp(L.wo.data);
            addp(L.q_norm);
            addp(L.k_norm);
            addp(L.q_bias);
            addp(L.k_bias);
            addp(L.v_bias);
        }
        if (L.extras) {
            // This layer's architecture-specific weights (raw, like the dense
            // tensors: no SIn/oneDNN conversion for a model-owned forward).
            L.extras->visit_weights(m.hp, il, addp);
            // the router and the shared-expert gate stay on the device even
            // when every routed expert is computed on the host
            addp(L.moe.gate_inp);
            addp(L.moe.gate_inp_shexp);
        }
        if (L.moe.ok() && !moe_host_only_) {
            // the routed experts.  They are the bulk of a MoE model's file, so
            // they ride the same per-device upload as the dense tensors: a
            // `--layer-map` partition then holds exactly its own layers'
            // experts, which is what makes the model fit on two 16 GB cards.
            // A tensor whose bank is still a candidate is deferred to
            // finalize_moe_banks(), which decides with the KV-pool size known.
            const bool defer_gu = moe_bank_auto() && moe_u4bank_eligible(L.moe);
            const bool defer_dn = moe_bank_auto() && moe_down_i8_eligible(L.moe.down_exps);
            if (!defer_gu) {
                addp(L.moe.gate_exps.data);
                addp(L.moe.up_exps.data);
            }
            if (!defer_dn) {
                addp(L.moe.down_exps.data);
            }
            addp(L.moe.gate_inp);
            addp(L.moe.gate_inp_shexp);
        }
    }
    size_t bytes = 0;
    size_t n = 0;
    // Deferred page release: the copies are enqueued asynchronously (one wait
    // for the whole partition), and MADV_DONTNEED on a source page the copy is
    // still reading would corrupt the upload.
    std::vector<std::pair<const void *, size_t>> page_out_later;
    // A/B knob for the per-tensor wait (PF_UPLOAD_SYNC=1 restores it).
    const bool upload_sync = si::env::flag("PF_UPLOAD_SYNC");
    const bool ldtime = si::env::flag("PF_LOAD_TIME");
    auto tick = [] { return std::chrono::steady_clock::now(); };
    auto ms_since = [](const std::chrono::steady_clock::time_point & a) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
    };
    double t_malloc = 0, t_enq = 0, t_tokemb = 0, t_pageout = 0, t_wait = 0;
    sycl::queue & qd = multi_dev ? *dev_queues_[(size_t)dev] : q;
    for (const auto & t : m.gguf.tensors) {
        if (!need.count(t.data)) {
            continue; // a CPU-side layer's weight: stays in the host mmap only
        }
        if (mp.count(t.data)) {
            // Already materialized on this device by another path - today the
            // routed experts' u4 gate/up bank (setup_moe_u4_bank pre-registers
            // the bank pointer under the tensor's host key, which is what makes
            // wptr(dev, gate_exps.data) return the bank).  The raw Q4_K upload is
            // exactly what the bank replaces, so it must not happen.
            continue;
        }
        if (ws_.has_w8(dev, t.data)) {
            // the int8 (SIn) view replaces the raw device copy
            continue;
        }
        // deepseek41 registers only k5/int8 stores and has no seg_plan, so its
        // gate is its own flag rather than rep.dnnl_int8.
        const bool dnnl_replaces_raw = mp_->rep.dnnl_int8 || arch_dense_store();
        if (dnnl_replaces_raw && dev < (int)dnnl_dev_.size() && dnnl_dev_[(size_t)dev] && t.dims.size() >= 2
            && t.dims[0] >= 8 && t.dims[1] >= 8) {
            dnnl_gemm * DR = dnnl_dev_[(size_t)dev].get();
            auto converted_host = [&](const void * h) {
                return DR->has_weight(h) || DR->has_weight_w4(h) || DR->has_weight_k5(h) || DR->has_weight_cb4(h)
                       || DR->has_weight_q6(h) || DR->has_weight_fp(h);
            };
            // The whole tensor may be a merge of several bound views (an
            // interior slice for the second half); only skip the raw copy when
            // every needed view is converted.  hc_*_down_inject keeps its raw
            // merge because `inject` (4 rows) has no store and is read by the
            // raw HC mixer kernel.
            bool all_needed_converted = converted_host(t.data);
            if (all_needed_converted) {
                const char * b = (const char *)t.data;
                const char * e = b + t.nbytes();
                for (const void * h : need) {
                    if (h > b && h < e && !converted_host(h)) {
                        all_needed_converted = false;
                        break;
                    }
                }
            }
            if (all_needed_converted) {
                // the oneDNN int8 (XMX) copy - or the u4 (4-bit) copy - replaces
                // the raw device copy.  This must cover the 4-bit path too:
                // otherwise the raw fp32 weight gets uploaded, wkey() starts
                // returning the device pointer, has_weight_w4(key) no longer
                // matches and the plan silently drops the call to the fp32
                // gemv_group path.
                continue;
            }
        }
        // The embedding table is only ever read as a few rows per step (one row
        // per token, 20 KB for this model), so it lives in *host* USM instead of
        // device memory: host USM is device-accessible through the shared
        // multi-device context, the PCIe traffic is ~3.5 us/token, and it frees
        // ~0.7 GB of device memory per card for the KV cache.
        void * g = nullptr;
        if (dev == 0 && t.data == m.tok_embd.data) {
            g = sycl::malloc_host(t.nbytes(), qd);
        } else {
            g = sycl::malloc_device(t.nbytes(), qd);
        }
        if (!g) {
            throw std::runtime_error("multi-device weight upload failed (out of device memory)");
        }
        // The uploaded weights are this model's footprint on that card.
        if ((size_t)dev >= dev_used_bytes_.size()) {
            dev_used_bytes_.resize((size_t)dev + 1, 0);
        }
        dev_used_bytes_[(size_t)dev] += t.nbytes();
        // a tied LM head keeps the embedding's host rows for its oneDNN
        // conversion after this loop, so its pages are not dropped here
        const bool keep_pages = md_xmx && m.output.data == m.tok_embd.data && t.data == m.tok_embd.data;
        bool pages_dropped = false;
        if (dev == 0 && t.data == m.tok_embd.data) {
            // Host USM destination: copy on the CPU.  A queue memcpy whose
            // destination is host USM goes through the GPU's copy engine and
            // reads the *pageable* mmap source at ~0.3 GB/s (measured: 510 ms
            // for the 144 MB tied embedding of the MinerU text model).  The
            // destination is CPU-accessible by construction, the source is the
            // mmap, and nothing has been submitted that could read it yet, so a
            // plain memcpy is both correct and ~10 GB/s.
            auto t_c = tick();
            std::memcpy(g, t.data, t.nbytes());
            t_tokemb += ms_since(t_c);
            if (!keep_pages) {
                m.page_out_host(t.data, t.nbytes());
                pages_dropped = true;
            }
        } else {
            auto t_b = tick();
            qd.memcpy(g, t.data, t.nbytes());
            t_enq += ms_since(t_b);
            // Large tensors wait and release their pages immediately: a MoE
            // model's expert bank is uploaded through this loop, and deferring
            // every page-out to the end would hold the whole bank resident.
            // The small tensors (norms/biases, ~200 of them) batch instead: a
            // per-tensor wait drains the in-order queue at ~1-2 ms each.
            if (upload_sync || t.nbytes() >= (8u << 20)) {
                qd.wait();
                t_wait += ms_since(t_b);
                if (!keep_pages) {
                    m.page_out_host(t.data, t.nbytes());
                    pages_dropped = true;
                }
            }
        }
        // PF_MOE_VERIFY: byte-compare the freshly uploaded copy against the host
        // mmap for the routed expert tensors.  A partial or clobbered expert
        // plane shows up as a 1e9-scale activation (a Q5_K scale read from
        // garbage is ~65504), which is indistinguishable from a kernel bug once
        // it reaches the hidden state.
        if (si::env::flag("PF_MOE_VERIFY") && t.nbytes() > (1u << 20) &&
            (t.name.find(".ffn_down_exps.") != std::string::npos || t.name.find(".ffn_gate_exps.") != std::string::npos)) {
            std::vector<char> back(t.nbytes());
            qd.memcpy(back.data(), g, t.nbytes()).wait();
            size_t bad = 0, first = 0;
            bool have_first = false;
            const char * h0 = (const char *)t.data;
            for (size_t i = 0; i < back.size(); i++) {
                if (back[i] != h0[i]) {
                    if (!have_first) { first = i; have_first = true; }
                    bad++;
                }
            }
            si::logf("[moe] verify dev=%d %-34s bytes=%zu mismatched=%zu%s\n", dev, t.name.c_str(),
                    t.nbytes(), bad, bad ? "" : "  OK");
            if (bad && have_first) {
                si::logf("[moe]   first mismatch at %zu (%.4f%% into the tensor)\n", first,
                        100.0 * (double)first / (double)back.size());
            }
        }
        mp[t.data] = g;
        // A merged weight tensor (qwen4exp's attn_qkv|attn_gate, ssm_beta|ssm_alpha,
        // hc_*_down|hc_*_inject) is bound as row-slices: the second half's `wt`
        // points INSIDE this tensor, not at its base.  wptr/wkey do an exact-key
        // lookup, so register each interior slice at its byte offset into the
        // uploaded copy; otherwise the whole tensor is uploaded under its base
        // pointer and every slice past row 0 misses the map ("not uploaded").
        for (const void * h : need) {
            if (h != t.data && h > t.data && h < (const char *)t.data + t.nbytes()) {
                mp[h] = (char *)g + ((const char *)h - (const char *)t.data);
                weight_map_aliases_.insert(h);
            }
        }
        bytes += t.nbytes();
        n++;
        // the raw device copy is complete and this is a GPU partition's tensor,
        // so the host pages are dead: drop them now to keep the load peak low
        // (the final release_host_weight_pages() covers anything left over).  A
        // tied LM head still needs the embedding's host rows to build its oneDNN
        // conversion after the upload, so keep those pages for now.
        if (!keep_pages && !pages_dropped) {
            page_out_later.emplace_back(t.data, (size_t)t.nbytes());
        }

    }
    auto t_w = tick();
    qd.wait();
    t_wait += ms_since(t_w);
    auto t_p = tick();
    for (const auto & po : page_out_later) {
        m.page_out_host(po.first, po.second);
    }
    t_pageout = ms_since(t_p);
    if (ldtime) {
        si::logf(
                "[load]   upload dev %d: %zu tensors %.0f MB | malloc %.1f, enqueue %.1f, tokemb %.1f, wait %.1f, "
                "pageout %.1f ms\n",
                dev, n, (double)bytes / (1024.0 * 1024.0), t_malloc, t_enq, t_tokemb, t_wait, t_pageout);
    }
    si::logf("[dev] device %d: uploaded %zu tensors (%d layers), %.1f MB\n", dev, n, needed_by_layer,
            (double)bytes / (1024.0 * 1024.0));
}

// YaRN frequency table (src/common/yarn.h).  Called once from the constructor
// before any device buffer that embeds it exists; leaves h_rope_freqs_ empty
// when the feature is off, which is what makes every rope call take the plain
// exp2 path.
void engine::build_rope_freqs(int n_rot, float base) {
    const int n_pairs = n_rot / 2;
    if (yarn_orig_ctx_ <= 0) {
        // The GGUF's declared context length is the trained window, and it is
        // what the factor is measured against.  Read it here, not in the
        // constructor: this runs after m.load(), which is what fills hparams.
        yarn_orig_ctx_ = m.hp.n_ctx;
        if (yarn_on_ && yarn_orig_ctx_ <= 0) {
            const std::string * arch = m.gguf.get_str("general.architecture");
            si::logf("[yarn] model declares no %s.context_length - pass --yarn-orig-ctx, disabling\n",
                    arch ? arch->c_str() : "?");
            yarn_on_ = false;
        }
    }
    h_rope_freqs_.clear();
    d_rope_mscale_ = 1.0f;
    d_rope_freqs = nullptr;
    yarn_params yp;
    yp.on = yarn_on_;
    yp.orig_ctx = yarn_orig_ctx_;
    yp.factor = yarn_factor_;
    yp.beta_fast = yarn_beta_fast_;
    yp.beta_slow = yarn_beta_slow_;
    yp.attn_factor = yarn_attn_factor_;
    if (n_pairs <= 0) {
        if (yp.on) {
            si::logf("[yarn] model has n_rot=%d, nothing to scale - disabled\n", n_rot);
        }
        yarn_on_ = false;
        return;
    }
    // Derive the factor from the context we were asked to serve: that is the
    // whole point of the flag (a 1M --ctx on a 32k-trained model is factor 32).
    float factor = yp.factor > 0.0f ? yp.factor
                                    : (yp.orig_ctx > 0 ? (float)max_seq / (float)yp.orig_ctx : 1.0f);
    if (yp.on && factor <= 1.0f) {
        si::logf(
                "[yarn] factor %.3f <= 1 (max_seq=%d, trained ctx=%d) - nothing to extend, disabled\n", factor, max_seq,
                yp.orig_ctx);
        yarn_on_ = false;
        return;
    }
    yp.factor = factor;
    // n_rot, not n_pairs: yarn_build derives the pair count from it, and passing
    // the half-count silently builds a table of the wrong length - the kernels
    // index it by `lane < n_rot/2`, so that reads past the end of the upload.
    h_rope_freqs_ = yarn_build(yp, n_rot, base, &d_rope_mscale_);
    if (!yp.on) {
        // keep the *identity* table out of the hot path when off
        h_rope_freqs_.clear();
        d_rope_mscale_ = 1.0f;
        return;
    }
    // The kernels index the table by pair index, so its length is not a detail:
    // assert it here rather than let a kernel read past the upload.
    if ((int)h_rope_freqs_.size() != n_pairs) {
        si::logf("[yarn] internal error: table has %zu entries, kernels will read %d - disabled\n",
                h_rope_freqs_.size(), n_pairs);
        h_rope_freqs_.clear();
        d_rope_mscale_ = 1.0f;
        yarn_on_ = false;
        return;
    }
    // Report what the ramp actually did, because "factor 32" hides *which* pairs
    // moved.  Three states, and the classification has to be exact: an untouched
    // pair is bit-identical to the plain frequency, so any "is it smaller?"
    // threshold counts it as ramped and the line then claims zero untouched
    // pairs, which reads like the ramp covered everything.
    // Classify by the analytic ramp mask, not by comparing magnitudes: a
    // magnitude threshold makes the middle bucket factor-dependent (at factor 32
    // a half-way pair is already 45% down, so it reads as "stretched" and the
    // line reports 0 ramped), which is exactly the wrong thing to print when
    // someone is trying to see how wide the ramp is.
    int n_stretched = 0, n_ramped = 0, n_untouched = 0;
    {
        const float dim = (float)n_rot;
        float lo = yarn_correction_dim(yp.beta_fast, dim, base, (float)yp.orig_ctx);
        float hi = yarn_correction_dim(yp.beta_slow, dim, base, (float)yp.orig_ctx);
        if (lo > hi) {
            std::swap(lo, hi);
        }
        const float d = (hi - lo) / dim;
        lo += d;
        hi += d;
        for (int i = 0; i < n_pairs; i++) {
            const float mask_low = 1.0f - yarn_ramp(lo, hi, (float)i);
            if (mask_low >= 1.0f) {
                n_untouched++;
            } else if (mask_low <= 0.0f) {
                n_stretched++;
            } else {
                n_ramped++;
            }
        }
    }
    si::logf(
            "[yarn] on: factor=%.3f (max_seq=%d, trained ctx=%d) base=%.0f n_rot=%d beta=%.0f/%.0f "
            "mscale=%.4f pairs: %d stretched, %d ramped, %d untouched\n",
            factor, max_seq, yp.orig_ctx, base, n_rot, yp.beta_fast, yp.beta_slow, d_rope_mscale_, n_stretched,
            n_ramped, n_untouched);
}

void engine::free_rope_freqs() {
    h_rope_freqs_.clear();
    d_rope_freqs = nullptr;
    d_rope_mscale_ = 1.0f;
}

const float * engine::wf32(int dev, const float * host) const {
    return (const float *)wptr(dev, host);
}

// Once every weight tensor has been copied (or converted) onto its device, the
// host mmap is dead weight for a GPU-only run: the 27B keeps 15.7 GB of file
// pages resident in the process RSS forever even though no kernel reads them
// from the host.  Drop those pages with MADV_DONTNEED.  The mapping stays valid
// (plain device-pointer arithmetic still uses gguf.map_base), so a stray host
// read just re-faults from the file.  CPU partitions are the exception: their
// host kernels read the mmap on every token, so their tensors' pages stay.
void engine::release_host_weight_pages() {
    if (!m.gguf.map_base || cpu_mode) {
        return;
    }
    std::unordered_set<const void *> keep;
    if (multi_dev) {
        // The global tensors (embedding, LM head, output norm) are pinned to
        // backend 0.  When that backend is a CPU partition (an all-`cpu`
        // --layer-map) their host kernels read the mmap directly, so they must
        // be kept like the CPU layers below.
        if (!dev_kind_.empty() && dev_kind_[0] == 1) {
            keep.insert(m.tok_embd.data);
            keep.insert(m.output.data);
            keep.insert(m.output_norm);
            if (m.extras) {
                m.extras->visit_host_keep(true, [&](const void * p) {
                    if (p) {
                        keep.insert(p);
                    }
                });
            }
        }
        for (int il = 0; il < m.hp.n_layer; il++) {
            const int d = layer_dev_[(size_t)il];
            if (d < 0 || d >= (int)dev_kind_.size() || dev_kind_[(size_t)d] != 1) {
                continue; // GPU (or unassigned) layer: device-only
            }
            const layer_t & L = m.layers[(size_t)il];
            auto kp = [&](const void * p) {
                if (p) {
                    keep.insert(p);
                }
            };
            kp(L.attn_norm);
            kp(L.post_attn_norm);
            if (L.extras) {
                L.extras->visit_weights(m.hp, il, kp);
            }
            kp(L.ffn_gate.data);
            kp(L.ffn_up.data);
            kp(L.ffn_down.data);
            if (L.recurrent) {
                kp(L.wqkv.data);
                kp(L.wgate.data);
                kp(L.ssm_beta.data);
                kp(L.ssm_alpha.data);
                kp(L.ssm_out.data);
                kp(L.ssm_a);
                kp(L.ssm_dt);
                kp(L.ssm_norm);
                kp(L.ssm_conv1d);
            } else {
                kp(L.wq.data);
                kp(L.wk.data);
                kp(L.wv.data);
                kp(L.wo.data);
                kp(L.q_norm);
                kp(L.k_norm);
            }
        }
    }
    if (m.extras) {
        // qwen4exp's PLE / deepseek41's Engram table is gathered by the host on
        // every step: keep it out of page-out.
        m.extras->visit_host_keep(false, [&](const void * p) {
            if (p) {
                keep.insert(p);
            }
        });
    }
    if (!moe_resident) {
        // The ncmoe host half evaluates the non-resident experts straight out of
        // the mmap, so every expert tensor has to stay resident.  Keyed on the
        // config rather than moe_host_split(): release_host_weight_pages() runs
        // before setup_moe_slots(), so the cache is not active yet here and
        // testing it would always say "fully resident".  Without this the
        // MTP/NextN experts in particular are uploaded, released, and then read
        // back as zeros - which is not a slow path but a wrong one, and only
        // shows up as "fine with one expert spilled, garbage with fifty".
        for (int il = 0; il < m.hp.n_layer; il++) {
            const moe_t & M = m.layers[(size_t) il].moe;
            keep.insert(M.gate_exps.data);
            keep.insert(M.up_exps.data);
            keep.insert(M.down_exps.data);
            keep.insert(M.gate_inp);
        }
        if (m.mtp.moe.ok()) {
            const moe_t & M = m.mtp.moe;
            keep.insert(M.gate_exps.data);
            keep.insert(M.up_exps.data);
            keep.insert(M.down_exps.data);
            keep.insert(M.gate_inp);
        }
    }
    if (aops_ && aops_->host_keep_routed_experts) {
        // The ds41 GPU path streams the routed experts from the mmap and
        // gathers the 24 Engram rows per token on the host, so those pages are
        // live even though they are never uploaded.  Everything else (the
        // dense MLA/mHC/compressor/indexer tensors) is on the cards.
        for (int il = 0; il < m.hp.n_layer; il++) {
            const moe_t & M = m.layers[(size_t)il].moe;
            keep.insert(M.gate_exps.data);
            keep.insert(M.up_exps.data);
            keep.insert(M.down_exps.data);
        }
    }
    size_t dropped = 0;
    for (const auto & t : m.gguf.tensors) {
        if (keep.count(t.data)) {
            continue;
        }
        m.page_out_host(t.data, t.nbytes());
        dropped += t.nbytes();
    }
    if (keep.empty()) {
        // no host consumer at all: the header (already parsed into the kv map /
        // token strings) is dead too
        m.page_out_host(m.gguf.map_base, m.gguf.data_offset);
    }
    si::logf("[mem] released %.1f MB of host-resident GGUF pages (RSS)%s\n",
            (double)dropped / (1024.0 * 1024.0), m.keep_file_cache ? ", page cache kept" : "");
}

// Build the per-device oneDNN int8 weights for the XMX prefill/decode path.
// Keyed by the host weight pointer: upload_device_weights then skips the raw
// device copy of a converted tensor, so the partition's linears live once as
// int8.  Returns false if no device can run the int8 matmul (caller falls back
// to the SIn/dp4a path).
bool engine::head_u4_enabled() const {
    const char * e = si::env::str("PF_HEAD_U4");
    if (e) {
        return atoi(e) != 0;
    }
    // The two-GPU split reads the int8 head on both cards; the native-u4 store
    // is single-card and q4_head_split_setup refuses to split beside it.  When
    // the profile declares head_split and the partition can run it, prefer the
    // split.  Explicit PF_HEAD_U4=1 still selects the u4 store.
    const char * es = si::env::str("PF_Q4_HEAD_SPLIT");
    const bool split_env_on = !(es && atoi(es) == 0);
    if (mp_ && mp_->policy.head_split && split_env_on && multi_dev && backends_.size() >= 2 && !cpu_mode
        && dev_kind_.size() >= 2 && dev_kind_[0] == 0 && dev_kind_[1] == 0 && dev_queues_[0] && dev_queues_[1]) {
        const hparams & hp = m.hp;
        if (m.output.data && m.output.data != m.tok_embd.data && m.output.K == hp.n_embd && m.output.K > 0
            && (m.output.K % 32) == 0 && m.output.N > 1) {
            return false;
        }
    }
    return true;
}

bool engine::setup_md_dnnl() {
    if (aops_ && !aops_->md_dnnl) {
        // The ds41 GPU forward has no seg_plan; its dense linears get their own
        // per-device, decode-only stores in setup_ds41_dense_store(), and the
        // routed experts stay on ds41_iq2 / the raw GEMV.  Converting the
        // generic layer tensors here would also be wrong: ds41's layer_t has no
        // wq/wk/wv to convert.
        return false;
    }
    if (!dnnl_gemm_enabled(q)) {
        return false;
    }
    if (!dp4a_enabled(q)) {
        return false; // PF_DP4A=0 / the card's default forces the fp32 path
    }
    load_timer lt;
    dnnl_dev_.clear();
    dnnl_dev_.resize(backends_.size());
    // Split draft-head readout state, filled by device 0's iteration (the pack)
    // and consumed by device 1's (the second half lands on that queue).
    // Measured a wash, so off by default: the split halves the 795 MB stream's
    // wall time (-4.1 ms/cycle) but the u4 GEMV's decomposition depends on the
    // row count, so the draft's argmax flips on a near-tie now and then and the
    // acceptance moves with it (p1 unchanged, p0 -6%, p2 -8%; net -0.3%
    // end-to-end over three prompts).  PF_MTP_HEAD_SPLIT=1 turns it on.
    const bool head_split = [] {
        const char * e = si::env::str("PF_MTP_HEAD_SPLIT");
        return e && atoi(e) != 0;
    }();
    bool head_split_pending_ = false;
    int head_split_K_ = 0, head_split_N_ = 0;
    // PF_DNNL_LAZY: skip the per-tensor primitive ladder and build each M on
    // first use, except M=1 (the row count the recorded decode graph uses).
    // The eager ladder is 7 shapes for a native store and 32 for int8, per
    // tensor; a page asks for M=1 plus one prefill M, so almost all of it is
    // unused - and each primitive is a oneDNN JIT kernel creation.
    // Default on for a multi-device partition without a speculative drafter: it
    // saves ~150 ms of oneDNN primitive creation on MinerU's page (measured,
    // md5 unchanged) and the only recorded graph there is the 1-row decode,
    // whose M=1 primitives are still built eagerly.  MTP/DFlash record a
    // multi-row verify, so they keep the eager ladder (PF_DNNL_LAZY=1 opts in).
    const char * lazy_env = si::env::str("PF_DNNL_LAZY");
    const bool lazy_dnnl = lazy_env ? atoi(lazy_env) != 0 : (!mtp.mtp_on && !draft_requested_);
    bool any = false;
    for (size_t d = 0; d < backends_.size(); d++) {
        if (dev_kind_[d] != 0 || !dev_queues_[d]) {
            continue; // CPU partitions stay on the host
        }
        auto D = std::make_unique<dnnl_gemm>(*dev_queues_[d]);
        const sycl::queue & dq = *dev_queues_[d]; // this card's profile decides its stores
        bool dev_ok = false;
        // PF_W4: represent the types that have a native-width 4-bit packing
        // (Q4_K) as u4 + per-group f16 step/offset instead of int8.  Measured
        // lossless within the f16 metadata (0.039% GEMM error vs int8's 0.98%)
        // and 0.625 B/weight instead of 1.0.  Unsupported types keep int8.
        // Default on: the u4 path is verified against an fp32 reference (0.037%
        // vs the int8 conversion's ~0.5-1%, test_w4_gemm) and is exact in the
        // sense that it keeps Q4_K's native per-32 grid instead of re-quantizing
        // onto a per-row one.  It saves 1.4 GB/card of weight memory for ~5%
        // decode and ~3% prefill throughput.  PF_W4=0 restores pure int8.
        // the native 4/5-bit stores are a decode-BANDWIDTH trade (they cut bytes
        // per weight), so whether they are worth it depends on how much read
        // bandwidth the card has relative to its compute -- a per-device
        // measurement, hence the profile default.  PF_W4=0 restores pure int8.
        const bool w4_on = si::dev::profile_flag(dq, "PF_W4", si::dev::for_queue(dq).wt.w4 != 0);
        int n_w4 = 0, n_i8 = 0, n_cb = 0, n_k5 = 0, n_q3 = 0, n_q20 = 0, n_bf16 = 0;
        int n_q6 = 0, n_q8 = 0, n_fp = 0, n_iq3s = 0;
        // PF_DENSE_NATIVE (profile default 1 on A770, PF_DENSE_NATIVE=0 A/B):
        // dense linears use their native-width/block representation and the
        // XMX DPAS dense GEMMs; no lossy per-tensor int8 copy is built.
        const bool dense_native = si::dev::profile_flag(dq, "PF_DENSE_NATIVE", si::dev::for_queue(dq).wt.dense_native != 0);
        // PF_K5=0 keeps Q5_K on the int8 conversion (A/B knob)
        const bool add_k5 = si::dev::profile_flag(dq, "PF_K5", si::dev::for_queue(dq).wt.k5 != 0);
        // PF_CB4=0 keeps IQ4_XS/IQ4_NL on the int8 conversion (A/B knob)
        const bool add_cb = si::dev::profile_flag(dq, "PF_CB4", si::dev::for_queue(dq).wt.cb4 != 0);
        // PF_Q3=0 keeps Q3_K on the int8 conversion; the native q3 store keeps
        // the 16-wide ggml grid (2-bit + high bit with f16 step/offset).
        const bool add_q3 = si::dev::profile_flag(dq, "PF_Q3", dense_native);
        // The Q2_0 and BF16 native stores are exact-when-possible A/B paths;
        // BF16 becomes the dense native default with dense_native.
        const bool add_q20 = si::q20_enabled();
        const bool add_bf16 = si::dev::profile_flag(dq, "PF_BF16_NATIVE", dense_native);
        const bool rep_dense_bf16_int8_ = mp_ && mp_->rep.dense_bf16_int8;
        // PF_W4_ALL_LAYER=<il>[,PF_W4_ALL_SLOT=<i>]: convert only that layer's
        // tensors through PF_W4_ALL (slot = lay_wts index).  Diagnostic
        // bisection; both unset = convert every eligible tensor (the flag's
        // documented behaviour).
        static const int sel_l = [] {
            const char * e = si::env::str("PF_W4_ALL_LAYER");
            return e ? atoi(e) : -1;
        }();
        static const int sel_s = [] {
            const char * e = si::env::str("PF_W4_ALL_SLOT");
            return e ? atoi(e) : -1;
        }();
        // PF_W4_ALL_ONLY: the class-based allow-list (see si::w4_only_allows).
        // It can enable the generic pack by itself, so it also satisfies the
        // w4_on gate; unset leaves both flags' behaviour untouched.
        const bool w4_only = si::w4_only_set();
        auto add = [&](const wt & t, int il = -1, int slot = -1, const char * cls = nullptr) {
            if (!t.data) {
                return;
            }
            const bool sel = (sel_l < 0 || sel_l == il) && (sel_s < 0 || sel_s == slot);
            bool converted = false;
            if (sel && (w4_on || w4_only) &&
                D->add_weight_w4(t.data, t.data, t.type, t.K, t.N, /*any_type=*/false, /*gemv_only=*/false,
                                 /*scale_mul=*/1.0f, cls, il, lazy_dnnl)) {
                dev_ok = true;
                n_w4++;
                converted = true;
            }
            // PF_K5=0 keeps Q5_K on the int8 conversion (A/B knob)
            else if (add_k5 && D->add_weight_k5(t.data, t.data, t.type, t.K, t.N)) {
                dev_ok = true;
                n_k5++;
                converted = true;
            } else if (add_cb && D->add_weight_cb4(t.data, t.data, t.type, t.K, t.N)) {
                dev_ok = true;
                n_cb++;
                converted = true;
            } else if (add_q3 && D->add_weight_q3(t.data, t.data, t.type, t.K, t.N)) {
                dev_ok = true;
                n_q3++;
                converted = true;
            } else if (dense_native && D->add_weight_q6(t.data, t.data, t.type, t.K, t.N)) {
                dev_ok = true;
                n_q6++;
                converted = true;
            } else if (add_q20 && D->add_weight_w2(t.data, t.data, t.type, t.K, t.N)) {
                dev_ok = true;
                n_q20++;
                converted = true;
            } else if (add_bf16 && D->add_weight_bf16(t.data, t.data, t.type, t.K, t.N)) {
                dev_ok = true;
                n_bf16++;
                converted = true;
            } else if (slot == -3 && t.type == 30 && rep_dense_bf16_int8_ &&
                       D->add_weight(t.data, t.data, t.type, t.K, t.N, /*eager=*/true, lazy_dnnl)) {
                dev_ok = true;
                converted = true;
            } else if (t.type != 0 && t.type != 1 && t.type != 30 &&
                       D->add_weight(t.data, t.data, t.type, t.K, t.N, /*eager=*/true, lazy_dnnl)) {
                // add_weight() accepts f16/f32/bf16 for the *vision* tower's
                // linears (registered on its own dnnl_gemm).  A *text* layer's
                // float tensor must stay on the fp32 path: build_plan gives
                // GDN's F32 ssm_beta/ssm_alpha their own call with no xq entry,
                // so that call never takes the oneDNN branch - converting the
                // weight here pages its host copy out and skips the raw upload,
                // leaving the fp32 fallback to read a released mmap on the
                // device (DEVICE_LOST).
                dev_ok = true;
                converted = true;
                if (dense_native && t.type == 8) {
                    n_q8++;
                } else if (dense_native && (t.type == 2 || t.type == 3)) {
                    n_w4++;
                } else if (dense_native && (t.type == 6 || t.type == 7)) {
                    n_k5++;
                } else if (dense_native && t.type == 21) {
                    n_iq3s++;
                } else if (dense_native && (t.type == 0 || t.type == 1)) {
                    n_fp++;
                } else {
                    n_i8++;
                }
            }
            if (converted && !mp_->rep.raw_gemv_decode) {
                // the host read is done and the tensor lives on the device now,
                // so drop its file pages immediately: this keeps the load-time
                // peak at one tensor's worth instead of the whole GGUF (the
                // upload pass below skips converted tensors, so nothing re-reads
                // them from the host).  qwen4exp keeps the raw copy as well (its
                // decode path is the fp32 GEMV), so its pages are needed by the
                // upload right after this.
                m.page_out_tensor(t);
            }
        };
        if ((int)d == mtp.mtp_dev && mtp.mtp_on && mp_ && mp_->spec.mtp) {
            // The MTP draft layer runs on --mtp-device, so its linears (and the
            // eh_proj input projection) are converted into that partition's
            // oneDNN table, keyed by their host pointers.
            //
            // NOTE: the MTP layer's own linears are deliberately NOT taken to
            // 4 bits.  They are Q6_K/Q8_0 (338 MB), and the generic per-32 u4
            // pack costs 2.6% relative L2 on Q6_K (measured: cos 0.9949,
            // max|diff| 0.031 on blk.64.nextn.eh_proj) - 8x the error PF_W4_ALL
            // is documented at.  The layer is read once per drafted token and a
            // wrong draft token costs the whole verify, so the bytes saved are
            // not worth it: with a u4 layer the acceptance collapsed to 0.11
            // (draft 5.4 vs 16.9 ms, but 83 vs 36 ms/token net).
            // PF_MTP_LAYER_W4 exists only to reproduce/measure that.
            // Default ON (PF_MTP_LAYER_W4=0 restores int8).  The Q6_K/Q8_0
            // tensors re-quantized onto the per-32 4-bit grid cost *no* acceptance:
            // acc 2.14 with int8, with u4, and on the exact fp32 dequant path
            // (PF_MTP_LAYER_EXACT), while the draft drops 14.2 -> 12.8 ms/cycle.
            // 2-bit is a step too far (PF_MTP_LAYER_W2): acc 2.14 -> 1.75 for
            // 0.5 ms/cycle more, because the layer's error compounds down the
            // draft chain (the head's single readout does not).
            static const bool layer_w4 = [] {
                const char * e = si::env::str("PF_MTP_LAYER_W4");
                return !(e && atoi(e) == 0);
            }();
            const mtp_layer_t & M = m.mtp;
            bool layer_w4_ok = false;
            // PF_MTP_LAYER_W4_CALL=<ci>: put only call ci's tensors on the u4
            // grid (0 = qkv, 1 = wo, 2 = ffn gate/up, 3 = ffn down, -1 = eh_proj).
            // A bisection knob: the u4 store of the MTP layer produces a *wrong*
            // draft (acc 2.14 -> 0.08), which is not a precision effect - the
            // same layer on the exact fp32 dequant path is bit-comparable to
            // int8 (acc 2.14 either way, PF_MTP_LAYER_EXACT) - so this localises
            // which tensor's u4 store is the problem.
            static const int w4_call = [] {
                const char * e = si::env::str("PF_MTP_LAYER_W4_CALL");
                return e ? atoi(e) : -99;
            }();
            // PF_MTP_LAYER_W2=1: the 2-bit draft store (0.375 B/weight) for the
            // MTP layer.  The exact-fp32 probe (PF_MTP_LAYER_EXACT) measures the
            // layer's int8 re-quantization error at *zero* acceptance cost, so the
            // cheapest correct store is the right one - and unlike the u4 store
            // this one does not need the even/odd activation planes.
            static const bool layer_w2 = [] {
                const char * e = si::env::str("PF_MTP_LAYER_W2");
                return e && atoi(e) != 0;
            }();
            static const int w2_call = [] {
                const char * e = si::env::str("PF_MTP_LAYER_W2_CALL");
                return e ? atoi(e) : -99;
            }();
            auto add_mtp = [&](const wt & t, int ci) {
                // Both native copies are *added* to the int8 store, never instead
                // of it: the MTP layer's own prefill (M up to kMaxT) and any shape
                // the M=1 GEMVs cannot serve still read the int8 store, and only
                // the draft's single row dispatches to the native planes.
                // Skipping `add(t)` is what made the layer's u4 store unusable:
                // the prefill then threw "oneDNN GEMM failed for a layer tensor".
                if (layer_w2 && t.data && (w2_call == -99 || w2_call == ci)) {
                    if (D->add_weight_w2(t.data, t.data, t.type, t.K, t.N)) {
                        mtp.mtp_layer_w2_ = true;
                    }
                }
                if (layer_w4 && t.data && (w4_call == -99 || w4_call == ci)) {
                    if (D->add_weight_w4(t.data, t.data, t.type, t.K, t.N, /*any_type=*/true, /*gemv_only=*/true)) {
                        layer_w4_ok = true;
                    }
                }
                add(t);
            };
            add_mtp(M.eh_proj, -1);
            add_mtp(M.wq, 0);
            add_mtp(M.wk, 0);
            add_mtp(M.wv, 0);
            add_mtp(M.wo, 1);
            add_mtp(M.ffn_gate, 2);
            add_mtp(M.ffn_up, 2);
            add_mtp(M.ffn_down, 3);
            mtp.mtp_layer_w4_ = layer_w4_ok;
        }
        if (d == 0 && m.output.data != m.tok_embd.data) {
            // The LM head is a global pinned to backend 0.  Convert it here -
            // *before* upload_device_weights - keyed by its host pointer, which
            // makes the upload skip its raw 1.0 GB device copy exactly like the
            // converted layer tensors.  gemv_at then needs its oneDNN branch for
            // the head in *both* phases (build_plan keys the segment through
            // wkey(), which returns this host key); see the single-token
            // relaxation in record_forward.
            //
            // A *tied* head (no `output.weight`, e.g. the 0.8B) shares
            // token_embd's storage, so it cannot replace the raw embedding: the
            // embed kernel reads the GGUF-quantized rows.  It is converted
            // after the upload, keyed by the uploaded device pointer - see
            // setup_multi_device.
            // PF_HEAD_U4 (default on unless a profile-declared two-GPU head split is
            // available): an *extra* native 4-bit store for the LM
            // head, read by the M == 1 decode/prefill GEMV and by the native
            // batched GEMM (M <= 32).  The head is Q6_K in the file (0.82 B/w)
            // and the int8 conversion is 1.0625 B/w - on this model that is 29%
            // of the decode's weight stream - so the u4 grid's 0.531-0.625 B/w
            // roughly halves the head read.  The int8 store is kept as well
            // because gemm_w4 only has native instantiations for some row
            // counts: a batched decode with tb = 15 (or 17..19, 21..23, 25..27,
            // 29..31) has none and must fall through to the int8 GEMM rather
            // than the fp32 gemv_group (which would dereference the host key).
            // The int8 store is registered *explicitly*: the branch above would
            // see the u4 key already present and skip it.  PF_HEAD_U4=0
            // restores the int8-only head exactly.
            const bool head_u4 = head_u4_enabled();
            if (head_u4) {
                if (D->add_weight(m.output.data, m.output.data, m.output.type, m.output.K, m.output.N)) {
                    dev_ok = true;
                    n_i8++;
                }
                const bool ok = D->add_weight_w4(m.output.data, m.output.data, m.output.type, m.output.K, m.output.N,
                                                 /*any_type=*/true, /*gemv_only=*/true);
                if (ok) {
                    dev_ok = true;
                    n_w4++;
                }
                if (!mp_->rep.raw_gemv_decode) {
                    m.page_out_tensor(m.output);
                }
                si::logf("[w4] LM head u4 store: %s (K=%d N=%d G=%d, %.4f B/weight; int8 fallback kept)\n",
                        ok ? "registered" : "failed - keeping the int8 head", (int)m.output.K, (int)m.output.N,
                        si::w4_group(), 0.5 + 4.0 / (double)si::w4_group());
            } else {
                add(m.output, -1, -1, "head");
            }
            // PF_MTP_HEAD_W4 (default on): one extra draft-only u4 copy of the
            // LM head.  The draft reads the head once per drafted token (k times
            // per cycle, 1.35 GB each at int8) and only needs its argmax, so
            // 0.625 vs 1.0625 B/weight cuts the draft by ~20% (measured 38.4 ->
            // 30.4 ms/cycle at k=6) with the acceptance unchanged to two
            // decimals on every prompt tried.  It is registered under its own
            // key - a second store for the head's key would also switch the
            // *target* decode onto u4.  PF_MTP_HEAD_W4=0 keeps the exact int8
            // head for the draft (the emitted stream is identical either way:
            // the verify always uses the int8 head).
            // A model-owned MTP (qwen4exp) runs its draft readout through the
            // shared int8 head in mtp_head_gemv; the extra draft-only u4 head
            // copy was 303 MiB on device 0 and is never consulted there.
            if (mtp.mtp_on && !mp_->spec.mtp_owned) {
                static const bool head_w4 = [] {
                    const char * e = si::env::str("PF_MTP_HEAD_W4");
                    return !e || atoi(e) != 0;
                }();
                if (head_w4) {
                    mtp.mtp_head_w4_ = D->add_weight_w4(mtp.mtp_head_w4_key_, m.output.data, m.output.type, m.output.K,
                                                    m.output.N, /*any_type=*/true);
                    // PF_MTP_HEAD_W2=1: also keep the 2-bit copy.  Measured
                    // default OFF: it is exact arithmetic and 40% fewer head
                    // bytes (draft 18.9 -> 17.4 ms/cycle at k=4), but the 2-bit
                    // fit costs 39.8% relative L2 on this Q6_K head and takes
                    // ~2% of the acceptance with it, which cancels the saving
                    // end to end (32.4 vs 32.0 ms/token on a code prompt).
                    static const bool head_w2 = [] {
                        const char * e = si::env::str("PF_MTP_HEAD_W2");
                        return e && atoi(e) != 0;
                    }();
                    if (head_w2 && mtp.mtp_head_w4_) {
                        const wt & hd = draft_head();
                        mtp.mtp_head_w2_ = D->add_weight_w2(mtp.mtp_head_w2_key_, hd.data, hd.type, hd.K, hd.N);
                        if (si::env::flag("PF_MTP_MEM")) {
                            si::logf("[mtp] draft LM head: %d rows x %d K, %s\n", (int)hd.N, (int)hd.K,
                                    mtp.mtp_head_w2_ ? "2-bit copy ok" : "2-bit copy failed");
                        }
                    }
                    if (si::env::flag("PF_MTP_MEM")) {
                        const wt & hd = draft_head();
                        auto pr = [&](const char * nm, const wt & t) {
                            si::logf("[mtp] layer %-12s K=%d N=%d type=%d\n", nm, (int)t.K, (int)t.N,
                                    (int)t.type);
                        };
                        const mtp_layer_t & M = m.mtp;
                        pr("eh_proj", M.eh_proj);
                        pr("wq", M.wq);
                        pr("wk", M.wk);
                        pr("wv", M.wv);
                        pr("wo", M.wo);
                        pr("ffn_gate", M.ffn_gate);
                        pr("ffn_up", M.ffn_up);
                        pr("ffn_down", M.ffn_down);
                        pr("head", hd);
                    }
                    // The draft's head readout is split across both cards; the
                    // two halves are registered in device 1's iteration below (its
                    // dnnl_gemm owns the allocations).  PF_MTP_HEAD_SPLIT=0 keeps
                    // the whole readout on device 0.
                    if (head_split && mtp.mtp_head_w4_) {
                        const wt & hd = draft_head();
                        head_split_N_ = hd.N;
                        head_split_K_ = hd.K;
                        head_split_pending_ = hd.N / 2 > 0;
                    }
                    si::logf("[mtp] draft LM head: %s%s\n",
                            mtp.mtp_head_w4_ ? "u4 copy registered" : "u4 conversion failed - keeping int8",
                            mtp.mtp_head_w2_ ? " + 2-bit copy (0.375 B/w)" : "");
                }
            }
        }
        for (int il = 0; il < m.hp.n_layer; il++) {
            if (layer_dev_[(size_t)il] != (int)d) {
                continue;
            }
            layer_t & L = m.layers[(size_t)il];
            layer_t::wl wls[7];
            const int nw = L.lay_wts(wls, /*with_w8t=*/false);
            // Canonical class names for PF_W4_ALL_ONLY.  On a MoE layer the
            // ffn_* slots are the *shared expert*, and the routed experts are
            // not converted here at all.
            static const char * const rec_cls[] = {"ffn_gate", "ffn_up", "ffn_down", "qkv", "z", "ssm_out"};
            static const char * const att_cls[] = {"ffn_gate", "ffn_up", "ffn_down", "q", "k", "v", "o"};
            const char * const * cls = L.recurrent ? rec_cls : att_cls;
            for (int i = 0; i < nw; i++) {
                add(*wls[i].w, il, i, cls[i]);
            }
            add(L.ssm_beta, il, -2, "ssm_beta");
            add(L.ssm_alpha, il, -2, "ssm_alpha");
            // Arch extras that are dense 2-D matmuls (qwen4exp's hyper-connection
            // down/up): convert them to the oneDNN int8 store too, or a prefill
            // runs them on the fp32 GEMV at M=chunk and they dominate it.
            if (L.extras) {
                L.extras->visit_dense_wts([&](const wt & t) { add(t, il, -3, "hc"); });
            }
        }
        // The routed-expert banks are built by finalize_moe_banks() at the end
        // of alloc_buffers(), because whether they fit depends on the KV pool
        // the requested context needs (see the comment there).  A device whose
        // only weights were a bank still keeps its oneDNN instance, which is
        // what gemm_w4 / the int8 expert GEMM run on.
        if (moe_bank_auto()) {
            if (moe_u4bank_wanted() || moe_down_i8_wanted()) {
                dev_ok = true;
            }
        } else {
            // PF_MOE_BANK_AUTO=0: the pre-governor behaviour - build both banks
            // unconditionally, before the KV pool is sized.
            if (setup_moe_u4_bank((int)d, *D, *dev_queues_[d])) {
                dev_ok = true;
            }
            if (setup_moe_down_i8_bank((int)d, *D, *dev_queues_[d])) {
                dev_ok = true;
            }
        }
        {
            char lb[64];
            snprintf(lb, sizeof(lb), "dev %zu weights (conv+prims)", d);
            lt.lap(lb);
        }
        if (dev_ok) {
            si::logf("[dev] device %zu weights: %d u4, %d k5, %d codebook, %d q3, %d q6, %d q8, %d bf16, %d fp, "
                     "%d q20, %d int8, %.1f MiB on device\n",
                     d, n_w4, n_k5, n_cb, n_q3, n_q6, n_q8, n_bf16, n_fp, n_q20, n_i8,
                     (double)D->weight_bytes() / (1024.0 * 1024.0));
            // The stores live in the oneDNN partition, which allocates them
            // itself, so the engine's own allocation counter does not see
            // them.  Add them here: they are this model's footprint on that
            // card, and the control plane reports it (the router's VRAM
            // admission is measured against it).
            if ((size_t)d >= dev_used_bytes_.size()) {
                dev_used_bytes_.resize((size_t)d + 1, 0);
            }
            dev_used_bytes_[(size_t)d] += D->weight_bytes();
            // Upper (and lower, for device 0) halves of the split draft head:
            // out[n] = w[n].h is independent per row, so each card can hold one
            // range and the readout costs half the wall time.  Each side runs the
            // identical GEMV over disjoint rows, so every logit is bit-identical
            // to the single-device readout and only the argmax pair crosses.
            if (d == 1 && head_split_pending_ && mtp.mtp_head_w4_) {
                const wt & hd = draft_head();
                const int half = head_split_N_ / 2;
                const size_t rb = (size_t)quant_row_bytes(hd.type, hd.K);
                // device 0's low half replaces its full-tensor entry so it does
                // not stream the rows device 1 owns
                const bool lo = dnnl_for(0)->add_weight_w4(mtp.mtp_head_w4lo_key_, hd.data, hd.type, hd.K, half,
                                                            /*any_type=*/true, /*gemv_only=*/true);
                const bool hi = D->add_weight_w4(mtp.mtp_head_w4b_key_, (const char *)hd.data + (size_t)half * rb, hd.type,
                                                 hd.K, head_split_N_ - half, /*any_type=*/true, /*gemv_only=*/true);
                if (lo && hi) {
                    mtp.mtp_head_split_ = true;
                    mtp.mtp_head_half_ = half;
                    mtp.d_mtp_hnorm1 = (float *)dev_alloc_on(1, (size_t)m.hp.n_embd * 4);
                    mtp.h_head_stage = (float *)alloc_bytes((size_t)m.hp.n_embd * 4);
                    si::logf("[mtp] draft LM head: split across 2 GPUs, %d rows each (%.0f MB extra)\n", half,
                            (double)head_split_K_ * head_split_N_ * 0.625 / (1024.0 * 1024.0));
                }
                head_split_pending_ = false;
            }
            const char * envw = si::env::str("PF_DNNL_NOWARM");
            if (!(envw && atoi(envw) != 0)) {
                D->warmup();
                char lb[64];
                snprintf(lb, sizeof(lb), "dev %zu warmup", d);
                lt.lap(lb);
            }
            dnnl_dev_[d] = std::move(D);
            dnnl_register_queue(*dev_queues_[d], dnnl_dev_[d].get());
            any = true;
        } else {
            si::logf("[dev] oneDNN: device %zu has no convertible layer weights\n", d);
        }
    }
    si::logf("[dev] oneDNN multi-device: %s\n", any ? "enabled" : "unavailable (dp4a fallback)");
    if (!any) {
        dnnl_dev_.clear();
    }
    return any;
}

// ---------------------------------------------------------------------------
// Multi-device layer placement (pipeline parallel).  `layer_map` is a
// comma-separated list of `begin-end:device` ranges covering [0, n_layer);
// `device` is `gpu[.N]` (N = SYCL GPU index, default 0) or `cpu`.  The ranges
// execute in order, each device computing its contiguous layer range and handing
// the hidden state to the next at the partition boundary; each device gets its
// own weights and its own paged KV pool (same global block ids), so every
// attention layer's KV is stored on the device that computes it.
void engine::setup_multi_device(const std::string & layer_map) {
    load_timer lt;
    struct ent {
        int l0, l1, kind, dev_idx;
    };
    std::vector<ent> ents;
    size_t pos = 0;
    while (pos < layer_map.size()) {
        size_t comma = layer_map.find(',', pos);
        std::string tok = layer_map.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        pos = comma == std::string::npos ? layer_map.size() : comma + 1;
        if (tok.empty()) {
            continue;
        }
        size_t colon = tok.find(':');
        if (colon == std::string::npos) {
            throw std::runtime_error("bad --layer-map entry (expect begin-end:device): " + tok);
        }
        const std::string rng = tok.substr(0, colon);
        const std::string dev = tok.substr(colon + 1);
        size_t dash = rng.find('-');
        if (dash == std::string::npos) {
            throw std::runtime_error("bad --layer-map range: " + rng);
        }
        ent e;
        e.l0 = atoi(rng.substr(0, dash).c_str());
        // `begin-end` is an inclusive layer range
        e.l1 = atoi(rng.substr(dash + 1).c_str()) + 1;
        if (dev == "cpu" || dev == "host" || dev == "1") {
            e.kind = 1;
            e.dev_idx = -1;
        } else if (dev.rfind("gpu.", 0) == 0) {
            e.kind = 0;
            e.dev_idx = atoi(dev.substr(4).c_str());
        } else if (dev == "gpu") {
            e.kind = 0;
            e.dev_idx = 0;
        } else {
            throw std::runtime_error("bad --layer-map device (expect gpu[.N] or cpu): " + dev);
        }
        if (e.l0 < 0 || e.l1 <= e.l0) {
            throw std::runtime_error("bad --layer-map range: " + rng);
        }
        ents.push_back(e);
    }
    if (ents.empty()) {
        throw std::runtime_error("empty --layer-map");
    }
    // require a contiguous cover of [0, n_layer) in order
    int expect = 0;
    for (const ent & e : ents) {
        if (e.l0 != expect) {
            throw std::runtime_error("--layer-map must cover every layer without gaps");
        }
        expect = e.l1;
    }
    if (expect != m.hp.n_layer) {
        throw std::runtime_error("--layer-map must end at the model's layer count");
    }

    // collect unique GPU device indices used, in sorted order
    std::vector<int> gpu_indices;
    for (const ent & e : ents) {
        if (e.kind == 0 && e.dev_idx >= 0) {
            if (std::find(gpu_indices.begin(), gpu_indices.end(), e.dev_idx) == gpu_indices.end()) {
                gpu_indices.push_back(e.dev_idx);
            }
        }
    }
    std::sort(gpu_indices.begin(), gpu_indices.end());
    const bool has_gpu = !gpu_indices.empty();
    const bool has_cpu = std::any_of(ents.begin(), ents.end(), [](const ent & e) { return e.kind == 1; });

    // map from physical gpu index -> backend index
    std::unordered_map<int, int> gpu_backend_idx;
    for (size_t i = 0; i < gpu_indices.size(); i++) {
        gpu_backend_idx[gpu_indices[(size_t)i]] = (int)i;
    }
    const int cpu_backend_idx = has_cpu ? (int)gpu_indices.size() : -1;
    const int ndev = (int)gpu_indices.size() + (has_cpu ? 1 : 0);
    backends_.resize((size_t)ndev);
    dev_kind_.assign((size_t)ndev, 0);
    dev_h2d_gbps_.assign((size_t)ndev, 0.0);
    for (size_t i = 0; i < gpu_indices.size(); i++) {
        const int phys = gpu_indices[i];
        if (phys >= 0 && (size_t)phys < gpu_h2d_gbps_.size()) {
            dev_h2d_gbps_[i] = gpu_h2d_gbps_[(size_t)phys];
        }
    }
    weight_maps_.assign((size_t)ndev, {});
    dev_queues_.assign((size_t)ndev, nullptr);
    owned_queues_.clear();
    owned_queues_.reserve((size_t)gpu_indices.size());

    {
        std::vector<sycl::device> all_gpus = si::dev::gpu_devices();
        for (size_t i = 0; i < gpu_indices.size(); i++) {
            const int phys = gpu_indices[(size_t)i];
            const int bidx = (int)i;
            dev_kind_[(size_t)bidx] = 0;
            sycl::device target;
            if ((size_t)phys < all_gpus.size()) {
                target = all_gpus[(size_t)phys];
            } else {
                target = si::dev::gpu_device();
            }
            // Carry the queue properties (including enable_profiling when a
            // device-timeline diagnostic asked for it) on the per-partition
            // queues too, not just the primary one: this is the queue the
            // DFlash2 draft runs on, and without it a barrier-based device
            // timer throws "Profiling information is unavailable" rather than
            // silently reading zero.
            if (md_ctx_) {
                // all GPU partitions share the primary context
                owned_queues_.push_back(std::make_unique<sycl::queue>(*md_ctx_, target, in_order_prof));
            } else {
                owned_queues_.push_back(std::make_unique<sycl::queue>(target, in_order_prof));
            }
            dev_queues_[(size_t)bidx] = owned_queues_.back().get();
            backends_[(size_t)bidx] = make_gpu_backend(*dev_queues_[(size_t)bidx]);
            si::logf("[dev] backend %d -> gpu.%d (%s)\n", bidx, phys,
                    target.get_info<sycl::info::device::name>().c_str());
        }
    }
    lt.lap("md queues/backends");
    if (cpu_backend_idx >= 0) {
        dev_kind_[(size_t)cpu_backend_idx] = 1;
        // Go through dev_queue(): a CPU partition has no queue of its own (only GPU
        // backends get an entry in dev_queues_ - see the same fallback in
        // dev_queue and the device-memory frees), so naming dev_queues_ directly
        // dereferenced null.  A CPU partition's work is submitted on the primary q.
        backends_[(size_t)cpu_backend_idx] =
            make_cpu_backend([this, cpu_backend_idx] { dev_queue(cpu_backend_idx).wait(); });
    }

    layer_dev_.assign((size_t)m.hp.n_layer, has_gpu ? 0 : 0);
    layer_attn_local_.assign((size_t)m.hp.n_layer, -1);
    layer_gdn_local_.assign((size_t)m.hp.n_layer, -1);
    n_gdn_dev_.assign((size_t)ndev, 0);
    std::vector<int> attn_local((size_t)ndev, 0);
    for (const ent & e : ents) {
        const int dev = e.kind == 1 ? cpu_backend_idx : gpu_backend_idx[e.dev_idx];
        for (int il = e.l0; il < e.l1; il++) {
            layer_dev_[(size_t)il] = dev;
            if (m.hp.is_recr(il)) {
                layer_gdn_local_[(size_t)il] = n_gdn_dev_[(size_t)dev]++;
            } else {
                layer_attn_local_[(size_t)il] = attn_local[(size_t)dev]++;
            }
        }
    }
    // Multi-device state must be set before the upload: upload_device_weights
    // chooses the owning device's queue from `multi_dev`, and wptr()/the plan
    // builders consult the flags.  (Previously this was set after the upload,
    // so every partition was allocated on the primary GPU.)
    lt.lap("md placement");
    // A tied LM head keeps its raw GGUF rows on the host and is uploaded to
    // host USM later (the embed kernel reads it).  A previous process's
    // page-out has usually evicted those pages, and the copy would then read
    // 136 MB from disk synchronously; start the kernel's readahead now so the
    // weight conversion (~1 s) covers it.
    if (!m.gguf.is_split() && m.output.data == m.tok_embd.data) {
        const uintptr_t pg = 4096;
        const uintptr_t a = (uintptr_t)m.tok_embd.data & ~(pg - 1);
        uintptr_t b = ((uintptr_t)m.tok_embd.data + m.tensor_bytes(m.tok_embd) + pg - 1) & ~(pg - 1);
        const uintptr_t end = (uintptr_t)m.gguf.map_base + m.gguf.map_size;
        if (b > end) {
            b = end;
        }
        if (b > a) {
            madvise((void *)a, (size_t)(b - a), MADV_WILLNEED);
        }
    }
    multi_dev = true;
    host_act = true;
    pf8 = false;
    use_dnnl = false;
    cpu_mode = false;

    // ---- multi-device prefill pipeline phases ----
    // The layer loop split into contiguous device runs, exactly like the decode
    // graphs.  The prefill pipeline is only enabled for the plain two-GPU-
    // partition split (device 0 with the embedding, device 1, device 0 with the
    // head); anything else keeps the synchronous path.
    {
        std::vector<md_phase> phs = split_md_phases();
        bool gpu_only = true;
        for (const md_phase & ph : phs) {
            if (ph.dev < 0 || (size_t)ph.dev >= dev_kind_.size() || dev_kind_[(size_t)ph.dev] != 0) {
                gpu_only = false;
            }
        }
        const bool two_phase = phs.size() == 3 && phs[0].dev == 0 && phs[0].embed && !phs[0].head
                               && phs[1].dev == 1 && !phs[1].head && phs[2].dev == 0 && phs[2].head;
        const char * epp = si::env::str("PF_PF_PIPE");
        const bool pipe_env = !(epp && atoi(epp) == 0);
        md_pf_phases_ = phs;
        pf_pipe_ok_ = two_phase && gpu_only && pipe_env;
        si::logf("[md] prefill pipeline: %s (%zu phases)\n", pf_pipe_ok_ ? "on" : "off", phs.size());
    }

    // Per-device weight representation.  Preference order, gated by device
    // support: oneDNN int8 (XMX, both prefill and decode) -> SIn/w8 dp4a (when
    // oneDNN is unavailable or PF_GEMM_DNNL=0) -> raw fp32 (PF_DP4A=0).
    {
        const bool dp4a_on = dp4a_enabled(q);
        const bool dp4a_env_off = !dp4a_on;
        // qwen4exp keeps the raw GGUF weights: its file mixes Q8_0/Q5_1/BF16,
        // which neither the oneDNN grouped-scale converter nor the SIn packer
        // accepts, and the fp32 dequant GEMV handles them all.  The profile says
        // whether the file can take the SIn store at all (rep.sin_w8); oneDNN
        // eligibility is decided by setup_md_dnnl() itself.
        md_xmx = has_gpu && !dp4a_env_off && !f32_path_ && setup_md_dnnl();
        // deepseek41 has no seg_plan, so setup_md_dnnl() declines; its dense
        // GEMVs still take the same stores (see setup_ds41_dense_store).
        if (aops_ && aops_->setup_weights) {
            aops_->setup_weights(*this, has_gpu);
        }
        lt.lap("setup_md_dnnl (all)");
        md_int8 = has_gpu && !dp4a_env_off && mp_->rep.sin_w8 && !md_xmx;
        // md_xmx means "oneDNN int8 weights are available", not that the XMX
        // arrays are used: for the grouped-scale shapes here oneDNN selects
        // jit:gemm:any (and ocl:ref:any with a blocked layout), so name the
        // path for what it is.
        si::logf("[dev] multi-device weight path: %s\n",
                md_xmx       ? "oneDNN int8 matmul (jit:gemm:any)"
                : arch_dense_store() ? "ds41 dense oneDNN k5/int8 stores"
                : md_int8    ? "SIn int8 (dp4a)"
                             : "fp32");
    }
    // Per-device oneDNN int8 weights (XMX) were built above before the upload;
    // converted tensors skip their raw device copy.  The SIn/w8 fallback built
    // its copies just above.  Comment retained for the fallback path:
    if (md_int8) {
        ws_.begin_devices(ndev);
        for (int il = 0; il < m.hp.n_layer; il++) {
            const int d = layer_dev_[(size_t)il];
            if (d < 0 || dev_kind_[(size_t)d] != 0 || !dev_queues_[(size_t)d]) {
                continue;
            }
            const layer_t & L = m.layers[il];
            auto add = [&](const wt & t) { ws_.build_w8_device(d, *dev_queues_[(size_t)d], t); };
            add(L.ffn_gate);
            add(L.ffn_up);
            add(L.ffn_down);
            if (L.recurrent) {
                add(L.wqkv);
                add(L.wgate);
                add(L.ssm_out);
            } else {
                add(L.wq);
                add(L.wk);
                add(L.wv);
                add(L.wo);
            }
        }
        // the LM head's int8 copy lives on the primary device (decode head)
        ws_.build_w8_one(*dev_queues_[0], m.output, m.output8);
    }
    lt.lap("md_int8 fallback");
    for (size_t i = 0; i < gpu_indices.size(); i++) {
        upload_device_weights((int)i);
    }
    lt.lap("upload raw weights");
    // PF_MOE_DIAG: why a call can miss every GEMM path.  The plan keys a segment
    // on wkey(dev, host) - the *host* pointer for a tensor the upload skipped
    // because oneDNN holds a converted copy, the *device* pointer otherwise -
    // while has_weight() only ever knows the host pointer.  So a converted
    // weight that also got uploaded resolves to a device pointer that no
    // registry has, the call falls off the oneDNN path, and on the mode-2
    // prefill the fp32 gemv_group it lands on writes nothing: an all-zero
    // activation that is indistinguishable from a kernel bug.
    if (si::env::flag("PF_MOE_DIAG") && multi_dev) {
        const layer_t & L0 = m.layers[0];
        for (size_t d = 0; d < dnnl_dev_.size(); d++) {
            if (dev_kind_[d] != 0 || !dnnl_dev_[d]) {
                continue;
            }
            const bool in_map = weight_maps_[d].count(L0.wqkv.data) != 0;
            si::logf("[diag] dev=%zu wqkv host=%p in_map=%d has_w=%d w4=%d k5=%d cb4=%d w8=%d\n", d,
                    L0.wqkv.data, (int)in_map, (int)dnnl_dev_[d]->has_weight(L0.wqkv.data),
                    (int)dnnl_dev_[d]->has_weight_w4(L0.wqkv.data), (int)dnnl_dev_[d]->has_weight_k5(L0.wqkv.data),
                    (int)dnnl_dev_[d]->has_weight_cb4(L0.wqkv.data),
                    (int)(ws_.has_w8((int)d, L0.wqkv.data)));
        }
        {
            const moe_t & M = m.layers[0].moe;
            const struct {
                const char * nm;
                const moe_wt * w;
            } ts[] = {{"gate", &M.gate_exps}, {"up", &M.up_exps}, {"down", &M.down_exps}};
            for (const auto & e : ts) {
                si::logf("[diag] %-5s type=%2d K=%5d N=%5d E=%d plane_bytes=%9zu rows*N=%9zu total=%9zu\n", e.nm,
                        (int) e.w->type, e.w->K, e.w->N, e.w->E, e.w->plane_bytes,
                        quant_row_bytes(e.w->type, e.w->K) * (size_t) e.w->N, e.w->total_bytes());
            }
        }
        si::logf("[diag] weight_maps sizes:");
        for (size_t d = 0; d < weight_maps_.size(); d++) {
            si::logf(" dev%zu=%zu", d, weight_maps_[d].size());
        }
        si::logf("\n");
        // the group that carries wqkv also carries ssm_beta/ssm_alpha (K=n_embd,
        // N=dt_rank = 32 rows), and dnnl_call is all-or-nothing per call - so if
        // oneDNN cannot take those two, the qkv GEMV loses the fast path with them
        for (size_t d = 0; d < dnnl_dev_.size(); d++) {
            if (dev_kind_[d] != 0 || !dnnl_dev_[d]) {
                continue;
            }
            const struct {
                const char * nm;
                const wt * t;
            } ts[] = {{"wqkv", &L0.wqkv}, {"wgate", &L0.wgate}, {"ssm_out", &L0.ssm_out},
                      {"ssm_beta", &L0.ssm_beta}, {"ssm_alpha", &L0.ssm_alpha}};
            for (const auto & e : ts) {
                si::logf("[diag] dev=%zu %-10s type=%d K=%d N=%d has_w=%d\n", d, e.nm, (int)e.t->type, e.t->K,
                        e.t->N, (int)dnnl_dev_[d]->has_weight(e.t->data));
            }
            break;
        }
    }
    // A tied LM head shares token_embd's storage, so the raw embedding had to be
    // uploaded for the embed kernel and cannot be replaced by the int8 head
    // copy.  Build the head's oneDNN conversion here and key it by the *uploaded
    // device pointer*: wkey(0, output.data) then resolves to that pointer (the
    // raw copy is in weight_maps_), so gemv_at / run_head find the int8 weights
    // while the embed kernel keeps reading the GGUF rows.
    if (md_xmx && !dnnl_dev_.empty() && dnnl_dev_[0] && m.output.data == m.tok_embd.data) {
        const void * dkey = wptr(0, m.output.data);
        if (dnnl_dev_[0]->add_weight(dkey, m.output.data, m.output.type, m.output.K, m.output.N, true,
                                     si::env::flag("PF_DNNL_LAZY"))) {
            si::logf("[dev] tied LM head: oneDNN int8 conversion keyed by its device copy\n");
        }
        dnnl_dev_[0]->report_load("tied head");
    }
    // CPU partitions keep weight_maps_ empty: wptr() then returns the host mmap
    // pointer directly (their weights are never copied to a device)
    lt.total("setup_multi_device total");
    si::logf("[dev] multi-device layer map: %s (%d backends)\n", layer_map.c_str(), ndev);
}

void engine::alloc_buffers() {
    const hparams & hp = m.hp;
    // per-token buffers must cover every (row, token) cell: chunk-batched
    // prefill (mode 2) lays tokens out flat, one row per chunk, so it needs
    // kMaxB*kMaxT rows rather than kMaxRows (the old chunk-local value)
    const int R = kMaxB * kMaxT;
    if (!multi_dev) {
    d_x = alloc_elems<float>((size_t)R * hp.n_embd);
    d_xnorm = alloc_elems<float>((size_t)R * hp.n_embd);
    d_qkv = alloc_elems<float>((size_t)R * hp.qkv_dim());
    d_z = alloc_elems<float>((size_t)R * hp.d_inner);
    d_beta = alloc_elems<float>((size_t)R * hp.dt_rank);
    d_alpha = alloc_elems<float>((size_t)R * hp.dt_rank);
    d_conv_out = alloc_elems<float>((size_t)R * hp.qkv_dim());
    d_attn_pre = alloc_elems<float>((size_t)R * hp.d_inner);
    d_attn_merged = alloc_elems<float>((size_t)R * hp.d_inner);
    d_qbuf = alloc_elems<float>((size_t)R * hp.n_head * 2 * hp.head_dim);
    d_kbuf = alloc_elems<float>((size_t)R * hp.n_head_kv * hp.head_dim);
    d_vbuf = alloc_elems<float>((size_t)R * hp.n_head_kv * hp.head_dim);
    d_attn_out = alloc_elems<float>((size_t)R * hp.n_head * hp.head_dim);
    d_ffn = alloc_elems<float>((size_t)R * ffn_stride);
    d_partials = alloc_elems<float>((size_t)R * hp.n_head * n_splits * (2 + hp.head_dim));
    const int pdec_rows = std::max(state_slots_, 8);
    d_partials_dec = alloc_elems<float>((size_t)pdec_rows * hp.n_head * dec_splits * (2 + hp.head_dim));
    }
    d_logits = alloc_elems<float>((size_t)kMaxB * hp.n_vocab);
    d_last_hidden = alloc_elems<float>((size_t)hp.n_embd);
    // merged vision-token embeddings of the current multimodal prompt
    d_img_embd = alloc_elems<float>((size_t)kMaxImgTokens * hp.n_embd);

    int n_gdn = 0, n_attn = 0;
    for (int il = 0; il < hp.n_layer; il++) {
        if (hp.is_recr(il)) {
            n_gdn++;
        } else {
            n_attn++;
        }
    }
    // byte stride of one attention layer in the pool (the int8 layout adds a
    // per-unit scale plane, so this is not an element count any more)
    kv_layer_stride = (size_t)n_blocks * kv_block_bytes();
    kv_setup(n_attn, pool_initial);
    if (!multi_dev) {
        // single-device: one global recurrent-state array.  Multi-device keeps
        // each partition's slice in act_set (device USM, local indexing).
        d_gdn_state = alloc_elems<float>((size_t)state_slots_ * n_gdn * hp.dt_rank * hp.d_state * hp.d_state);
        d_conv_state = alloc_elems<float>((size_t)state_slots_ * n_gdn * (hp.conv_k - 1) * hp.qkv_dim());
        if (!h_rope_freqs_.empty()) {
            d_rope_freqs = alloc_elems<float>(h_rope_freqs_.size());
            q.memcpy(d_rope_freqs, h_rope_freqs_.data(), h_rope_freqs_.size() * sizeof(float)).wait();
        }
    }
    h_tables.assign((size_t)kMaxB * max_blocks, 0);
    d_tables = alloc_elems<int32_t>((size_t)kMaxB * max_blocks);
    q.memcpy(d_tables, h_tables.data(), h_tables.size() * 4).wait();

    // Pinned: a pageable destination makes this backend block the host until
    // the in-order queue drains - measured 238 us of enqueue for a 1 MB copy
    // against 9 us pinned - and this runs once per generated token.
    h_logits = sycl::malloc_host<float>((size_t)kMaxB * hp.n_vocab, q);
    h_logits_pinned_ = h_logits != nullptr;
    if (!h_logits) {
        h_logits = (float *)malloc((size_t)kMaxB * hp.n_vocab * 4);
    }
    d_info = sycl::malloc_host<step_info>(1, q);
    std::memset(d_info, 0, sizeof(step_info));
    // second step_info for the multi-device prefill pipeline (two chunks in
    // flight on the two devices at once)
    d_info2_ = sycl::malloc_host<step_info>(1, q);
    std::memset(d_info2_, 0, sizeof(step_info));
    d_segs_pf = alloc_elems<gemv_seg>(4096);
    d_segs_pf8 = alloc_elems<gemv_seg>(4096);
    {
        // SI8 activation scratch: max K is ffn_down's (n_ff) unless a bigger
        // projection shows up; use the max over the plan-relevant dims
        const int maxK = std::max({hp.n_embd, hp.qkv_dim() / 16 * 16, hp.d_inner, hp.n_head * hp.head_dim, hp.n_ff});
        // chunk-batched prefill quantizes one chunk row per tpb slot, so the
        // activation buffers must cover all rows (kMaxB * kMaxT)
        if (multi_dev) {
            // one activation set per partition, resident in its own device USM
            as_.resize(backends_.size());
            for (size_t d = 0; d < backends_.size(); d++) {
                as_[d] = alloc_act_set((int)d);
            }
            bind_acts(0);
        } else {
            const size_t xrows = (size_t)kMaxB * kMaxT;
            d_x8 = alloc_elems<int8_t>(xrows * maxK);
            d_xmeta = alloc_elems<sycl::float2>(xrows * (maxK / 32));
            d_xsumq = alloc_elems<int32_t>(xrows * (maxK / 16));
        }
    }
    d_segs_aux = alloc_elems<gemv_seg>(8);
    // MoE scratch: per-device like the activation sets, because the expert
    // weights a partition uses live in that partition's device USM.  Sized from
    // kMaxB*kMaxT tokens x n_expert_used pairs, which is the widest batch the
    // engine can present.
    if (m.hp.is_moe()) {
        moe_topk = m.hp.n_expert_used;
        moe_as_.resize(multi_dev ? backends_.size() : 1);
        for (size_t d = 0; d < moe_as_.size(); d++) {
            moe_acts_alloc((int)d);
        }
        // Decide and build the expert banks now: the KV pool and the activation
        // sets above are the only device allocations that depend on the context,
        // and setup_moe_slots() below reads moe_u4_bank_ to report the strides.
        // Before the host pages are released and before build_graphs() resolves
        // the tensors through weight_maps_.
        finalize_moe_banks();
        moe_cache_.init(m, moe_cfg_, (int) m.hp.n_expert);
        if (!moe_cache_.all_resident() && moe_cache_.active()) {
            si::logf("[moe] expert cache: host expert split active, the decode graph is disabled\n");
        }
        setup_moe_slots();
        if (!moe_as_.empty()) {
            bind_moe_acts(0);
        }
        moe_host_weights_deferred_ = true;
        // unconditional: with a fully-resident expert set the keep-set is empty
        // and this is exactly the sweep the constructor used to do
        release_host_weight_pages();
    }
    // The DFlash drafter runs on the *target's* speculative machinery (the same
    // dry verify, per-token recurrent-state snapshots and rollback the MTP uses),
    // so it needs the same buffers even though it has no MTP layer of its own.
    // A model-owned MTP path (qwen4exp's q4_mtp_generate) has its own draft
    // state and never touches these generic MTP/verify buffers; allocating them
    // on --mtp cost ~180 MB of device memory for nothing and pushed the 1M
    // full-residency bank into clamping.
    if ((mtp.mtp_on && mp_->spec.mtp) || dfl.dflash_on_) {
        // MTP draft-head activations live on the primary device (the MTP layer
        // always runs there); the per-token recurrent-state history is split
        // per partition so the GDN kernels snapshot into their own device USM.
        mtp.mtp_nsnap = std::max(mtp.mtp_on ? mtp.mtp_k : 0, dfl.dflash_on_ ? dfl.df_k_ : 0) + 1;
        auto ab = [&](size_t n) -> float * {
            return (float *)(multi_dev ? dev_alloc_on(mtp.mtp_dev, n * 4) : alloc_bytes(n * 4));
        };
        const int R = kMaxB * kMaxT;
        mtp.d_mtp_cat = ab((size_t)R * 2 * hp.n_embd);
        mtp.d_mtp_x = ab((size_t)R * hp.n_embd);
        mtp.d_mtp_xnorm = ab((size_t)R * hp.n_embd);
        mtp.d_mtp_qbuf = ab((size_t)R * hp.n_head * 2 * hp.head_dim);
        mtp.d_mtp_kbuf = ab((size_t)R * hp.n_head_kv * hp.head_dim);
        mtp.d_mtp_vbuf = ab((size_t)R * hp.n_head_kv * hp.head_dim);
        mtp.d_mtp_attn_out = ab((size_t)R * hp.n_head * hp.head_dim);
        mtp.d_mtp_ffn = ab((size_t)R * ffn_stride);
        mtp.d_mtp_hnorm = ab((size_t)R * hp.n_embd);
        // The MTP's own attention partials.  Its layout is
        // ((row*tpb + t)*n_head + h)*nsp + s, so the two shapes it uses need
        // max(mtp.mtp_splits, kMaxT*n_head) entries - a few hundred KB, not the
        // R*n_head*n_splits prefill buffer (scaling that one by mtp.mtp_splits would
        // be 2.7 GB and loses the device).
        mtp.d_mtp_partials = ab((size_t)std::max(mtp.mtp_splits, kMaxT * hp.n_head) * (2 + hp.head_dim));
        mtp.d_mtp_hprev = ab((size_t)kMaxB * hp.n_embd);
        // host USM: written by the primary device's capture and read by the
        // MTP layer wherever --mtp-device put it
        mtp.d_mtp_main_h = alloc_elems<float>((size_t)kMaxB * kMaxT * hp.n_embd);
        mtp.d_mtp_hnorm0 = (mtp.mtp_dev == 0) ? mtp.d_mtp_hnorm : (float *)dev_alloc_on(0, (size_t)kMaxB * hp.n_embd * 4);
        mtp.d_mtp_raw = (float *)dev_alloc_on(mtp.mtp_dev, (size_t)kMaxT * hp.n_embd * 4);
        mtp.d_mtp_rin_.assign(as_.size(), nullptr);
        mtp.d_mtp_qsave_.assign(as_.size(), nullptr);
        mtp.d_mtp_ssave_.assign(as_.size(), nullptr);
        const int dtr = hp.dt_rank;
        const int cvd = hp.qkv_dim();
        for (size_t d = 0; d < as_.size(); d++) {
            const int ng = n_gdn_dev_.empty() ? 0 : n_gdn_dev_[d];
            if (ng <= 0) {
                continue;
            }
            mtp.d_mtp_rin_[d] = (float *)dev_alloc_on((int)d, (size_t)ng * mtp.mtp_nsnap * (cvd + 2 * dtr) * 4);
            mtp.d_mtp_qsave_[d] = (float *)dev_alloc_on((int)d, (size_t)ng * mtp.mtp_nsnap * (size_t)cvd * 4);
            mtp.d_mtp_ssave_[d] =
                (float *)dev_alloc_on((int)d, (size_t)ng * (size_t)hp.dt_rank * hp.d_state * hp.d_state * 4);
        }
        // Candidate-restricted draft head (PF_MTP_CAND): the draft needs one token
        // per step, so the head is evaluated on `cap` candidate rows instead of all
        // n_vocab.  *Measured a net loss* - the candidate set (the top-N of the
        // draft's own previous step) only contains the next step's argmax 80% of
        // the time even at 16384 rows, and losing drafts costs more than the head
        // bytes save, so the default is off.  See the report.
        {
            const char * ce = si::env::str("PF_MTP_CAND");
            // default OFF: measured a net loss (the candidate set only catches ~80% of the
            // next argmax even at 16384 rows, and lost drafts cost more than the head bytes save)
            const int cap = ce ? atoi(ce) : 0;
            const char * me = si::env::str("PF_MTP_CANDM");
            mtp.mtp_cand_margin_ = me ? (float)atof(me) : 20.0f;
            // the device-resident draft chain's per-step token buffer (the head's
            // argmax -> the next step's concat); needed whether or not the
            // candidate head is on
            mtp.d_mtp_tok_ = (int32_t *)dev_alloc_on(0, (size_t)kMaxT * 4);
            if (cap > 1) {
                mtp.mtp_cand_cap_ = std::min(cap, hp.n_vocab);
                mtp.d_mtp_cand_ = (int32_t *)dev_alloc_on(0, (size_t)mtp.mtp_cand_cap_ * 4);
                mtp.d_mtp_cvals_ = (float *)dev_alloc_on(0, (size_t)mtp.mtp_cand_cap_ * 4);
                mtp.d_mtp_cval1_ = (float *)dev_alloc_on(0, 64);
                mtp.d_mtp_amv_ = (float *)dev_alloc_on(0, 64);
                {
                    const char * se = si::env::str("PF_MTP_CANDSRC");
                    mtp.mtp_cand_src_ = se ? atoi(se) : 1;
                }
                // the head's grouped int8 view (the gather reads it directly; the
                // u4 draft copy is not needed for a 256-row readout)
                const wt & head = draft_head();
                dnnl_gemm * D0 = dnnl_for(0);
                if (D0 != nullptr) {
                    const void * hk = wkey(0, head.data);
                    mtp.mtp_head_w8_ = D0->weight_data(hk);
                    mtp.mtp_head_wsc_ = D0->weight_group_scales(hk);
                    mtp.mtp_head_rows_ = head.N;
                    mtp.mtp_cand_ok_ = mtp.mtp_head_w8_ != nullptr && mtp.mtp_head_wsc_ != nullptr;
                }
                if (!mtp.mtp_cand_ok_) {
                    si::logf("[mtp] candidate head: no grouped int8 head on device 0, using the full readout\n");
                    mtp.mtp_cand_cap_ = 0;
                } else {
                    si::logf("[mtp] candidate head: cap=%d margin=%.2f rows=%d\n", mtp.mtp_cand_cap_,
                            mtp.mtp_cand_margin_, mtp.mtp_head_rows_);
                }
            }
        }
        mtp.d_mtp_rinfo = sycl::malloc_host<step_info>(1, q);
        std::memset(mtp.d_mtp_rinfo, 0, sizeof(step_info));
        mtp.d_mtp_info = sycl::malloc_host<step_info>(1, q);
        reset_step_info(mtp.d_mtp_info);
        mtp.d_mtp_hist_.assign(as_.size(), nullptr);
        mtp.d_mtp_convsave_.assign(as_.size(), nullptr);
        const size_t gdn_per = (size_t)hp.dt_rank * hp.d_state * hp.d_state;
        const size_t conv_per = (size_t)(hp.conv_k - 1) * hp.qkv_dim();
        for (size_t d = 0; d < as_.size(); d++) {
            const int ng = n_gdn_dev_.empty() ? 0 : n_gdn_dev_[d];
            if (ng <= 0) {
                continue;
            }
            if (si::env::flag("PF_MTP_MEM")) {
                auto ty = [&](void * p) {
                    switch (sycl::get_pointer_type(p, q.get_context())) {
                        case sycl::usm::alloc::host: return "host";
                        case sycl::usm::alloc::device: return "device";
                        case sycl::usm::alloc::shared: return "shared";
                        default: return "unknown";
                    }
                };
                si::logf("[mtp] mem: q_dev=%s dev0=%s mtp.mtp_dev=%d\n",
                        q.get_device().get_info<sycl::info::device::name>().c_str(),
                        dev_queues_.empty() || !dev_queues_[0] ? "-"
                                                              : dev_queues_[0]->get_device().get_info<sycl::info::device::name>().c_str(),
                        mtp.mtp_dev);
                si::logf("[mtp] mem: main_h=%s last_hidden=%s xnorm0=%s hprev=%s hist=%s\n", ty(mtp.d_mtp_main_h),
                        ty(d_last_hidden), ty(as_[0].xnorm), ty(mtp.d_mtp_hprev), ty(mtp.d_mtp_hist_[d]));
            }
            mtp.d_mtp_hist_[d] =
                (float *)dev_alloc_on((int)d, (size_t)mtp.mtp_nsnap * (size_t)ng * (gdn_per + conv_per) * 4);
            // zero it so a missing per-token snapshot shows up as zeros, not as
            // whatever the allocator handed back
            dev_queue((int)d).memset(mtp.d_mtp_hist_[d], 0, (size_t)mtp.mtp_nsnap * (size_t)ng * (gdn_per + conv_per) * 4);
            mtp.d_mtp_convsave_[d] = (float *)dev_alloc_on((int)d, (size_t)ng * 2 * conv_per * 4);
        }
    }
    // One bucket per row count: the decode runs EXACTLY n_rows rows, so the
    // bucket set has to contain every count the scheduler can ask for.
    //
    // The old set {1,2,4,8,16} rounded the batch UP to the next power of two,
    // which was two bugs at once.  Nine concurrent sequences ran a sixteen-row
    // forward: seven rows of dead work, a 38 ms cliff on the 35B A3B / 2x A770
    // (125.6 ms/step against 87.8 at eight rows) and a waste that grows with
    // the batch.  And MORE THAN SIXTEEN SEQUENCES WERE NEVER COMPUTED AT ALL:
    // `buckets_.back()` is tb=16, so rows 16.. of d_logits kept the previous
    // step's values and the sampler read them.
    //
    // A bucket is one plan plus one device copy of its segments, and both are
    // sized from the plan below (build_plans / build_graphs), so the extra
    // buckets cost a few hundred KB each.  On the multi-device / CPU path the
    // decode is a direct replay, so a bucket is cheap and every row count gets
    // one.  The single-device path records a command graph per bucket, which
    // costs a whole forward recording at startup, so only the coarse counts
    // get a graph there (graph.cpp) and the rest replay directly.
    for (int tb = 1; tb <= kMaxB; tb++) {
        dec_bucket b;
        b.tb = tb;
        buckets_.push_back(std::move(b));
    }
    if (pc_enabled && pc_max_states > 0) {
        // bounded checkpoint store: one full conv+GDN state per slot
        d_pc_states = alloc_elems<float>((size_t)pc_max_states * pc_state_floats);
        pc_state_owner.assign(pc_max_states, -1);
        pc_state_stamp.assign(pc_max_states, 0);
        pc_state_free.resize(pc_max_states);
        for (int i = 0; i < pc_max_states; i++) {
            pc_state_free[i] = pc_max_states - 1 - i;
        }
    }
    reset_state();
}

void engine::zero_slot(int slot) {
    const hparams & hp = m.hp;
    const size_t gdn_per = (size_t)hp.dt_rank * hp.d_state * hp.d_state;
    const size_t conv_per = (size_t)(hp.conv_k - 1) * hp.qkv_dim();
    // `slot` indexes the slot axis of both recurrent-state arrays, and the
    // address is computed as (layer*state_slots_ + slot) below, so an out-of-range
    // value memsets past the end of a USM pool - a silent heap overwrite rather
    // than a no-op.  Every other per-slot entry point (pc_admit, pc_capture_begin,
    // pc_commit) checks the same bound; this one did not.  The bound is
    // state_slots_, not kMaxB: --max-slots sizes those arrays (engine.h).
    if (slot < 0 || slot >= state_slots_) {
        return;
    }
    if (aops_ && aops_->slot_zero) {
        aops_->slot_zero(*this, slot);
    }
    // The QSA host mirror is per (attention layer, slot) and is not part of the
    // device recurrent state below; clear it before the next sequence uses the
    // slot (no-op for non-q4exp and when QSA is off).
    qsa_reset_slot(slot);
    for (int il = 0; il < hp.n_layer; il++) {
        if (!hp.is_recr(il)) {
            continue;
        }
        if (multi_dev) {
            // device-resident per-partition recurrent state: zero via its queue
            const int dev = layer_dev_[(size_t)il];
            const int gl = layer_gdn_local_[(size_t)il];
            sycl::queue & qd = dev_queue(dev);
            qd.memset(as_[(size_t)dev].gdn_state + ((size_t)gl * state_slots_ + slot) * gdn_per, 0, gdn_per * 4);
            qd.memset(as_[(size_t)dev].conv_state + ((size_t)gl * state_slots_ + slot) * conv_per, 0, conv_per * 4);
            continue;
        }
        const int gi = m.gdn_layer_index[il];
        q.memset(d_gdn_state + ((size_t)gi * state_slots_ + slot) * gdn_per, 0, gdn_per * 4);
        q.memset(d_conv_state + ((size_t)gi * state_slots_ + slot) * conv_per, 0, conv_per * 4);
    }
    if (multi_dev) {
        sync_all();
    }
}
void engine::reset_state() {
    const hparams & hp = m.hp;
    const size_t gdn_per = (size_t)hp.dt_rank * hp.d_state * hp.d_state;
    const size_t conv_per = (size_t)(hp.conv_k - 1) * hp.qkv_dim();
    if (multi_dev) {
        for (size_t d = 0; d < as_.size(); d++) {
            sycl::queue & qd = dev_queue((int)d);
            if (n_gdn_dev_[d] > 0) {
                qd.memset(as_[d].gdn_state, 0, (size_t)state_slots_ * n_gdn_dev_[d] * gdn_per * 4);
                qd.memset(as_[d].conv_state, 0, (size_t)state_slots_ * n_gdn_dev_[d] * conv_per * 4);
            }
        }
        sync_all();
    } else {
        int n_gdn = 0;
        for (int il = 0; il < hp.n_layer; il++) {
            n_gdn += hp.is_recr(il);
        }
        q.memset(d_gdn_state, 0, (size_t)state_slots_ * n_gdn * gdn_per * 4);
        q.memset(d_conv_state, 0, (size_t)state_slots_ * n_gdn * conv_per * 4);
        q.wait();
    }
    if (aops_ && aops_->reset_extra) {
        aops_->reset_extra(*this);
    }
    // A model-owned forward keeps per-slot KV/conv state outside the engine's
    // recurrent buffers; a full reset must zero every slot or a re-primed
    // sequence reads the previous run's history (a rerun then diverges from the
    // first run at the same positions - a determinism bug, not numerics).
    if (aops_ && aops_->slot_zero) {
        for (int sl = 0; sl < state_slots_; sl++) {
            aops_->slot_zero(*this, sl);
        }
    }
    // the QSA host mirror/pool is per slot too: a full engine reset clears all
    // of it (no-op when QSA is off)
    qsa_reset_slot(-1);
    reset_step_info(d_info);
    // a fresh sequence never inherits a multimodal decode's M-RoPE state
    mm_decode_rope_ = false;
    // the single-sequence entry points (eval/generate) do not run the prefix
    // cache: never let a stale tracking flag capture snapshots for them
    for (auto & s : pc_slot_) {
        s = {};
    }
    pc_release_pending(-1);
    pc_release_pending(0);
    pc_release_pending(1);
}

void engine::reset_single() {
    reset_state();
    d_info->n_rows = 1;
    d_info->tpb = kMaxT;
    d_info->n_real = 1;
    for (int r = 0; r < kMaxB; r++) {
        d_info->n_real_row[r] = 1;
    }
    d_info->pos[0] = 0;
    d_info->slot[0] = 0;
    d_info->active[0] = 1;
    d_info->tokens[0] = 0;
}
// ---------------------------------------------------------------------------
void engine::prefill_chunk(const std::vector<int> & toks, int start, int n, int slot, bool with_head) {
    kv_scope kv_scope_(kv_k_, kv_v_);
    if (aops_ && aops_->prefill_text) {
        aops_->prefill_text(*this, toks, slot, n, start, nullptr);
        return;
    }
    // a pending pipelined mode-2 chunk must complete (and its device-1 phase be
    // done) before a mode-1 chunk reuses the shared step_info
    if (pf_pipe_pending_) {
        pf_pipe_finish(false);
        sync_all();
    }
    pf_info_ = nullptr;
    pc_capture_begin(slot, toks, start, start, n, /*single_boundary=*/true);
    d_info->n_rows = 1;
    d_info->tpb = kMaxT;
    d_info->n_real = n;
    for (int r = 0; r < kMaxB; r++) {
        d_info->n_real_row[r] = n;
    }
    d_info->pos[0] = start;
    d_info->slot[0] = slot;
    d_info->active[0] = 1;
    for (int i = 0; i < n; i++) {
        d_info->tokens[i] = toks[start + i];
    }
    // PF_NOGRAPH=1: run the recorded sequence directly (diagnostics/PF_PROF).
    // The ncmoe host half is also a reason to skip the graph: it is a host pass
    // with blocking transfers, and a recorded command graph cannot contain one -
    // and if it were recorded *around*, every decode step would silently drop
    // the experts the device kernels skipped for lack of a slot.
    const bool nog = si::env::flag("PF_NOGRAPH") || moe_host_split() || capture_mode;
    if (cpu_mode || multi_dev) {
        if (pf8 || multi_dev) {
            // full-chunk path: SI8 on single-device CPU, per-device oneDNN/w8
            // on the multi-device GPU layers (the CPU partitions run i8)
            const seg_plan & pl = with_head ? plan_pf8_ : plan_pf8_nh_;
            gemv_seg * ds = with_head ? d_segs_pf8 : d_segs_pf8_nh;
            record_forward(1, pl, ds, kMaxT);
        } else {
            // pick the smallest plan that still covers the n active tokens
            int si = (n + kPfSlice - 1) / kPfSlice - 1;
            if (si < 0) {
                si = 0;
            }
            if (si >= kPfSlots) {
                si = kPfSlots - 1;
            }
            const seg_plan & pl = with_head ? plan_pf_slot[si] : plan_pf_nh_slot[si];
            gemv_seg * ds = with_head ? d_segs_pf_slot[si] : d_segs_pf_nh_slot[si];
            record_forward(1, pl, ds, (si + 1) * kPfSlice);
        }
        sync_all();
        d_info->pc_active = 0;
        return;
    }
    if (nog && pf8) {
        record_forward(1, plan_pf8_, d_segs_pf8, kMaxT);
        q.wait();
        d_info->pc_active = 0;
        return;
    }
    if (capture_mode) {
        // Research hook (see research/): capture_mode forces direct replay on
        // single-device GPU too, but the non-pf8 plan needs its own direct
        // branch: a graph replay would not run the layer loop that copies into
        // ffn_cap_out.
        record_forward(1, plan_pf_, d_segs_pf, kMaxT);
        q.wait();
        d_info->pc_active = 0;
        return;
    }
    q.ext_oneapi_graph(pf8 ? (with_head ? *e_pf8 : *e_pf8_nh) : *e_pf);
    q.wait();
    d_info->pc_active = 0;
}

// Chunk-batched prefill: `n` tokens (multiple of kMaxT) in one forward pass with
// one row per kMaxT-token chunk.  The batch size must be one of the recorded
// variants (see build_graphs); callers pick it with batched_prefill_fit().
// mode 2 (chunk-batched) for every full kMaxT multiple it supports, mode 1
// (chunked) only for the tail: mode 2 reads each weight once per forward, so it
// is ~2x the chunked throughput for the same tokens
void engine::prefill_text(const std::vector<int> & toks, int slot, int n, int start, prefill_watch * watch) {
    kv_scope kv_scope_(kv_k_, kv_v_);
    if (watch) {
        watch->total.store(start + n, std::memory_order_relaxed);
        watch->done.store(start, std::memory_order_relaxed);
    }
    if (aops_ && aops_->prefill_text) {
        aops_->prefill_text(*this, toks, slot, n, start, watch);
        return;
    }
    int pos = start;
    const int end = start + n;
    // Split the prompt into EQUAL mode-2 batches instead of greedy
    // min(rem, 1024).  3213 tokens used to become 1024/1024/1024/141, and a
    // 141-token batch still touches almost every expert - it pays one full
    // expert-bank pass for 1/7 of the pairs (measured 0.122 T-MAC/s against
    // 0.477 for the full batch).  Only the direct-replay backends can take a
    // partial last row, so the recorded-variant / md_int8 paths keep the old
    // rule.
    const bool direct_pf = use_dnnl || (multi_dev && dnnl_any_dev());
    const int maxfit = kMaxB * kMaxT;
    int nb_left = direct_pf ? (n + maxfit - 1) / maxfit : 0;
    si::prefill_progress pfp(n, si::env::i32("PF_PF_PROGRESS", 1) != 0);
    while (pos < end) {
        const int rem = end - pos;
        int fit = cpu_mode ? 0 : batched_prefill_fit(rem);
        if (direct_pf && nb_left > 0) {
            int even = (rem + nb_left - 1) / nb_left;
            if (even > maxfit) {
                even = maxfit;
            }
            fit = even;
        }
        if (fit >= 1 && fit <= rem) {
            prefill_batch(toks, pos, fit, slot, pos);
            pos += fit;
            if (nb_left > 0) {
                nb_left--;
            }
        } else {
            const int c = std::min<int>(kMaxT, rem);
            prefill_chunk(toks, pos, c, slot);
            pos += c;
        }
        pfp.report(pos - start, pos >= end);
        if (watch) {
            watch->done.store(pos, std::memory_order_relaxed);
        }
    }
}

// Fill one chunk's step_info (mode-2 layout).  The multi-device prefill
// pipeline keeps two of these live at once (d_info / d_info2_), because chunk i
// on device 1 runs concurrently with chunk i+1 on device 0.
void engine::setup_pf_info(step_info * inf, const std::vector<int> & toks, int start, int n, int slot, int pos0) {
    const int NCH = (n + kMaxT - 1) / kMaxT;
    inf->n_rows = NCH;
    inf->tpb = kMaxT;
    inf->n_real = kMaxT; // grid extent; the per-row count refines it
    for (int r = 0; r < NCH; r++) {
        const int rem = std::min(kMaxT, n - r * kMaxT);
        inf->n_real_row[r] = rem;
        inf->pos[r] = pos0 + r * kMaxT;
        inf->slot[r] = slot;
        inf->active[r] = 1;
        for (int t = 0; t < rem; t++) {
            inf->tokens[r * kMaxT + t] = toks[start + r * kMaxT + t];
        }
        for (int t = rem; t < kMaxT; t++) {
            inf->tokens[r * kMaxT + t] = 0; // padding, never processed
        }
    }
    for (int r = NCH; r < kMaxB; r++) {
        inf->n_real_row[r] = 0;
        inf->pos[r] = 0;
        inf->slot[r] = slot;
        inf->active[r] = 0;
    }
    inf->pc_active = 0;
}

// Finish the chunk whose device-0 phase is already enqueued: hand the activation
// to device 1 and enqueue its layer phase (and, for the final chunk, hand back
// and run the output norm + LM head).  The handoff's host copy waits only on
// device 0, and its H2D lands on q1 behind the previous chunk's device-1 phase,
// so the two devices overlap.
void engine::pf_pipe_finish(bool head) {
    if (!pf_pipe_pending_) {
        return;
    }
    const int rows = pf_pipe_rows_;
    step_info * inf = pf_pipe_parity_ ? d_info2_ : d_info;
    const int NCH = (rows + kMaxT - 1) / kMaxT;
    void * stage = pf_pipe_parity_ ? (void *)1 : nullptr;
    handoff_x(0, 1, (size_t)NCH * kMaxT, stage);
    record_forward(2, plan_pfb_, d_segs_pfb, rows, d_segs_pfb, 0, &md_pf_phases_[1], inf);
    if (head) {
        handoff_x(1, 0, (size_t)NCH * kMaxT, stage);
        record_forward(2, plan_pfb_, d_segs_pfb, rows, d_segs_pfb, 0, &md_pf_phases_[2], inf);
        sync_all();
    }
    pf_pipe_pending_ = false;
}

void engine::prefill_flush() {
    pf_pipe_finish(true);
}

void engine::prefill_batch(const std::vector<int> & toks, int start, int n, int slot, int pos0) {
    kv_scope kv_scope_(kv_k_, kv_v_);
    // ceil: the last row may be partial (any n up to kMaxB*kMaxT), encoded in
    // n_real_row so the kernels process only its real tokens
    const int NCH = (n + kMaxT - 1) / kMaxT;
    if (cpu_mode) {
        throw std::runtime_error("prefill_batch: not supported on the CPU backend");
    }
    static const bool dbg_pfb = si::env::flag("PF_DBG_PFB");
    if (multi_dev && pf_pipe_ok_ && !score_active_) {
        // Pipelined: finish the previous chunk's device-1 phase, then enqueue
        // this chunk's device-0 phase, so the two devices run different chunks
        // at the same time.  The chunk-to-chunk dependency is device-local
        // (GDN/conv state and the append-only KV/block table), so device 0's
        // chunk i+1 does not depend on device 1's chunk i.
        pf_pipe_finish(false);
        const int parity = pf_pipe_count_++ & 1;
        step_info * inf = parity ? d_info2_ : d_info;
        setup_pf_info(inf, toks, start, n, slot, pos0);
        // pc_capture_begin/pc_commit must target this chunk's step_info; it stays
        // set until the scheduler commits the chunk (device 1 has not run yet).
        pf_info_ = inf;
        pc_capture_begin(slot, toks, start, pos0, n, /*single_boundary=*/true);
        if (dbg_pfb) {
            si::logf("[pfb] pipe n=%d NCH=%d parity=%d\n", n, NCH, parity);
        }
        record_forward(2, plan_pfb_, d_segs_pfb, n, d_segs_pfb, 0, &md_pf_phases_[0], inf);
        pf_pipe_pending_ = true;
        pf_pipe_parity_ = parity;
        pf_pipe_rows_ = n;
        return;
    }
    pf_info_ = nullptr;
    setup_pf_info(d_info, toks, start, n, slot, pos0);
    pc_capture_begin(slot, toks, start, pos0, n, /*single_boundary=*/true);
    if (dbg_pfb) {
        si::logf("[pfb] n=%d NCH=%d segs=%zu x8=%p\n", n, NCH, plan_pfb_.segs.size(), (void *)d_x8);
    }
    const bool nog = si::env::flag("PF_NOGRAPH") || capture_mode;
    // oneDNN primitives cannot be recorded into a SYCL command graph, so the
    // PF_GEMM_DNNL path always uses the direct (non-graph) replay of mode 2.
    // Multi-device has no recorded graphs at all, so it also always goes direct:
    // the GPU partition runs oneDNN int8 at the batch M (add_weight pre-builds
    // every M in 32..512 and acc_cap covers the widest N), the CPU partition
    // i8_gemm, and the small non-convertible tensors one fp32 grid dispatch.
    if ((nog || use_dnnl || multi_dev) && !plan_pfb_.segs.empty()) {
        const auto tp0 = std::chrono::steady_clock::now();
        if (dbg_pfb) {
            si::logf("[pfb] direct record_forward(2)\n");
        }
        record_forward(2, plan_pfb_, d_segs_pfb, n, d_segs_pfb);
        if (multi_dev) {
            sync_all();
        } else {
            q.wait();
        }
        if (dbg_pfb) {
            si::logf("[pfb] n=%d wall %.3f s\n", n,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count());
        }
        d_info->pc_active = 0;
        // The expert cache measures its residency from real traffic, and this is
        // the first place the traffic exists: one prefill has every layer's
        // router output in moe_calib_ids_.  Freezing the bank here, rather than
        // picking an index range, makes the VRAM tier a cache of *measured* hot
        // experts (and the set then cannot change under a command graph).
        moe_calibrate(0);
        return;
    }
    const pfb_variant * v = nullptr;
    for (const auto & pv : pfb_vars_) {
        if (pv.ntok == n) {
            v = &pv;
            break;
        }
    }
    if (!v) {
        throw std::runtime_error("prefill_batch: no recorded variant for this size");
    }
    if (dbg_pfb) {
        si::logf("[pfb] graph replay ntok=%d\n", v->ntok);
    }
    q.ext_oneapi_graph(*v->e);
    q.wait();
    d_info->pc_active = 0;
}

void engine::decode_batch(const int32_t * tokens, const int32_t * poss, const int32_t * slots, int n_rows) {
    kv_scope kv_scope_(kv_k_, kv_v_);
    if (aops_ && aops_->decode_batch) {
        aops_->decode_batch(*this, tokens, poss, slots, n_rows);
        return;
    }
    // One-shot freeze of the expert bank.  By now every layer's router output of
    // the prefill is in moe_calib_ids_ and the forward that produced it has ended,
    // so the bank is being decided between steps rather than under one.  (The
    // multi-device prefill runs pipelined and returns before its own tail, which
    // is why this cannot live only there.)
    moe_calibrate(0);
    // any pending pipelined prefill chunk must be finished before decode
    prefill_flush();
    pf_info_ = nullptr;
    d_info->pc_active = 0; // decode never captures checkpoints
    d_info->n_rows = n_rows;
    d_info->tpb = 1;
    d_info->n_real = 1;
    for (int r = 0; r < kMaxB; r++) {
        d_info->pos[r] = (r < n_rows) ? poss[r] : 0;
        d_info->slot[r] = (r < n_rows) ? slots[r] : (r % kMaxB);
        d_info->active[r] = (r < n_rows) ? 1 : 0;
        d_info->tokens[r] = (r < n_rows) ? tokens[r] : 0;
        d_info->n_real_row[r] = 1;
    }
    if (pf8_dec && n_rows == 1 && e_dec8) {
        q.ext_oneapi_graph(*e_dec8);
        q.wait();
        return;
    }
    if (cpu_mode && pf8_dec && n_rows == 1 && d_segs_dec8) {
        record_forward(0, plan_dec8_, d_segs_dec8, 1);
        sync_all();
        return;
    }
    if (multi_dev && (md_int8 || md_xmx) && n_rows == 1 && d_segs_dec8) {
        // single-token decode on the per-device weight copies: the GPU layers
        // run dp4a_gemv (SIn) or the oneDNN int8 GEMM (XMX).  With the
        // per-partition command graphs each partition's ~350 kernels go out in
        // one submission instead of one per kernel.
        // A recorded decode graph cannot contain the ncmoe host pass (blocking
        // transfers, and its expert choice is made per step), so replaying one
        // would silently drop every expert without a device slot.  Fall back to
        // the direct replay whenever the split is live.
        if (md_dec_ok && !moe_host_split()) {
            replay_md_dec_graphs();
        } else {
            record_forward(0, plan_dec8_, d_segs_dec8, 1);
        }
        sync_all();
        return;
    }
    // The decode runs EXACTLY n_rows rows: there is a bucket per row count, so
    // there is no rounding and no dead work.  (The old "smallest bucket that
    // fits" rule ran a sixteen-row forward for nine sequences, and for more
    // than sixteen sequences it ran a sixteen-row forward that could not even
    // hold them - rows 16.. of d_logits kept the previous step's values.)
    dec_bucket * b = nullptr;
    for (auto & bk : buckets_) {
        if (bk.tb == n_rows) {
            b = &bk;
            break;
        }
    }
    if (!b) {
        if (n_rows < 1) {
            b = &buckets_.front(); // tb == 1: an empty batch still runs the shape
        } else {
            throw std::runtime_error("decode batch exceeds the row ceiling (" + std::to_string(n_rows) + " > "
                                     + std::to_string(kMaxB) + ")");
        }
    }
    if (cpu_mode || multi_dev || !b->e) {
        // no recorded graph for this row count (the single-device path records
        // one only for the coarse counts): replay the plan directly.
        record_forward(0, b->plan, b->d_segs, b->tb);
        sync_all();
        return;
    }
    q.ext_oneapi_graph(*b->e);
    q.wait();
}

void engine::fetch_logits(int row, float * out) {
    const hparams & hp = m.hp;
    q.memcpy(h_logits, d_logits + (size_t)row * hp.n_vocab, (size_t)hp.n_vocab * 4).wait();
    std::memcpy(out, h_logits, (size_t)hp.n_vocab * 4);
}

// Greedy decode's argmax without the logits download: mtp_argmax_launch scans
// the row on the device with the same strict-`>` / lowest-index tie rule as the
// host loop in sample_token, so the token is identical.  Only used when the
// request is a plain greedy one (see generate_impl); a logprobs request still
// needs the full vector.
int engine::fetch_argmax(int row) {
    // The common path: the model-owned decode forward enqueued the argmax right
    // after the LM head and its final sync already waited for the 4-byte copy
    // into h_logits, so this is a host read with no submission round trip.
    if (dec_argmax_dev_ && row == 0 && d_dec_argmax_ != nullptr) {
        int32_t id = 0;
        std::memcpy(&id, h_logits, sizeof(int32_t));
        return (int)id;
    }
    // Fallback (a caller outside generate_impl's flagged loop): launch it now.
    const int n = m.hp.n_vocab;
    if (d_dec_argmax_ == nullptr) {
        d_dec_argmax_ = sycl::malloc_device<int32_t>(1, dev_queue(0));
    }
    backend().mtp_argmax(d_logits + (size_t)row * n, n, d_dec_argmax_, nullptr, 1);
    dev_queue(0).memcpy(h_logits, d_dec_argmax_, sizeof(int32_t)).wait();
    int32_t id = 0;
    std::memcpy(&id, h_logits, sizeof(int32_t));
    return (int)id;
}

bool engine::can_greedy_dev_argmax() const {
    if (cpu_mode) {
        return false;
    }
    if (multi_dev) {
        return !dev_kind_.empty() && dev_kind_[(size_t)0] == static_cast<int>(device_kind::gpu);
    }
    return dev_kind == device_kind::gpu;
}

int engine::fetch_greedy_argmax(int row) {
    if (!can_greedy_dev_argmax() || row < 0 || row >= kMaxB || m.hp.n_vocab <= 0) {
        return -1;
    }
    const int n = m.hp.n_vocab;
    sycl::queue & dq = dev_queue(0);
    if (!d_greedy_argmax_) {
        d_greedy_argmax_ = sycl::malloc_device<int32_t>(1, dq);
        if (!d_greedy_argmax_) {
            return -1;
        }
    }
    // decode_batch/prefill_flush already synced the forward, so the row is
    // complete.  backend().mtp_argmax uses the primary backend's queue, which is
    // `dq` in both the single- and multi-device paths.
    backend().mtp_argmax(d_logits + (size_t)row * n, n, d_greedy_argmax_, nullptr, 1);
    // Two 4-byte copies in one in-order submission: logits[0] (sample_token's
    // seed value, to catch the NaN case the device reduction cannot see) and the
    // device id.  Waiting on the second event orders the first as well.
    auto ev_first = dq.memcpy(h_logits, d_logits + (size_t)row * n, sizeof(float));
    auto ev_id = dq.memcpy(h_logits + 1, d_greedy_argmax_, sizeof(int32_t));
    ev_id.wait();
    ev_first.wait();
    int32_t id = 0;
    std::memcpy(&id, h_logits + 1, sizeof(int32_t));
    return accept_device_greedy((int)id, n, h_logits[0]);
}

std::vector<float> engine::run_head() {
    if (aops_ && aops_->run_head) {
        return aops_->run_head(*this);
    }
    // the pipelined multi-device prefill may still owe the last chunk's device-1
    // phase (and the head, which writes d_last_hidden)
    prefill_flush();
    // d_last_hidden already holds the post-output_norm hidden state of the last
    // token (the prefill graph writes it via copy_row).
    const hparams & hp = m.hp;
    // Prefer the primary device's int8 head.  The raw Q6_K device copy is *not*
    // uploaded when the head was converted (upload_device_weights consults
    // has_weight(host)), so wptr() would throw here; also, the fp32 gemv_group
    // this used to run is the same slow path the decode head had.  Fall back to
    // the fp32 group only when there is no oneDNN head at all.
    bool head_done = false;
    if (dnnl_gemm * D = dnnl_for(0)) {
        // wkey: the host (oneDNN) key when the head was converted, the uploaded
        // device pointer otherwise
        const void * hk = wkey(0, m.output.data);
        // PF_HEAD_U4: the M == 1 u4 GEMV reads the even/odd activation planes,
        // so this call must quantize in the split form - otherwise it consumes
        // whatever the last layer's quantize left there.  (Measured: with
        // do_split false the post-prefill logits came out at rel-L2 0.93, which
        // is the *stale planes*, not the 4-bit weight error.)  The wider form
        // costs one extra 2048-value kernel and leaves the int8 path's
        // arithmetic untouched.
        const bool head_u4 = head_u4_enabled();
        const act_view av = D->quantize(d_last_hidden, nullptr, hp.n_embd, hp.n_embd, 1, hp.n_embd,
                                        /*do_split=*/head_u4);
        if (hk && av.valid()) {
            head_done = D->gemm_w4(av, hk, nullptr, 1.0f, 1, hp.n_embd, d_logits, hp.n_vocab)
                        || D->gemm(av, hk, nullptr, 1.0f, 1, hp.n_embd, d_logits, hp.n_vocab);
        }
    }
    if (head_done) {
        q.memcpy(h_logits, d_logits, (size_t)hp.n_vocab * 4).wait();
        return std::vector<float>(h_logits, h_logits + hp.n_vocab);
    }
    gemv_seg s{};
    s.w = wptr(0, m.output.data);
    s.type = m.output.type;
    s.K = hp.n_embd;
    s.n_rows = hp.n_vocab;
    s.x = d_last_hidden;
    s.x_stride = hp.n_embd;
    s.act_up = nullptr;
    s.out = d_logits;
    s.out_stride = hp.n_vocab;
    s.residual = nullptr;
    s.alpha = 1.0f;
    q.memcpy(d_segs_aux, &s, sizeof(s)).wait();
    backend().gemv_group(s.type, d_segs_aux, 1, hp.n_vocab, 1, hp.n_embd / 256, 0);
    backend().synchronize();
    q.memcpy(h_logits, d_logits, (size_t)hp.n_vocab * 4).wait();
    return std::vector<float>(h_logits, h_logits + hp.n_vocab);
}

std::vector<float> engine::eval(const std::vector<int> & tokens) {
    std::lock_guard<std::mutex> lk(mtx);
    reset_single();
    if (tokens.empty()) {
        return {};
    }
    // assign blocks for the whole prompt
    std::vector<int> blocks;
    const int need = std::min(((int)tokens.size() + kBlockSize - 1) / kBlockSize, kv_block_limit());
    for (int i = 0; i < need; i++) {
        int b = alloc_block();
        if (b < 0) {
            throw std::runtime_error("out of KV blocks");
        }
        blocks.push_back(b);
    }
    set_table(0, blocks);
    prefill_text(tokens, 0, (int)tokens.size());
    auto out = run_head();
    for (int b : blocks) {
        free_block(b);
    }
    return out;
}

std::vector<int> engine::generate(const std::vector<int> & prompt, const gen_params & gp,
                                  const std::function<bool(int)> & cb, std::vector<float> * first_logits) {
    std::lock_guard<std::mutex> lk(mtx);
    return generate_impl(prompt, nullptr, gp, cb, first_logits);
}

std::vector<int> engine::generate_spec(const std::vector<int> & prompt, const gen_params & gp,
                                       const std::function<bool(int)> & cb) {
    // The architecture's own speculative loop when it has one, else the plain
    // path.  Deliberately NOT routed through generate_impl: the arch loop falls
    // back to generate() internally, and dispatching back into the arch loop
    // there would recurse.
    if (aops_ && aops_->mtp_generate) {
        return aops_->mtp_generate(*this, prompt, gp, cb);
    }
    return generate(prompt, gp, cb);
}

std::vector<int> engine::generate_plain(const std::vector<int> & prompt, const gen_params & gp,
                                        const std::function<bool(int)> & cb, std::vector<float> * first_logits) {
    std::lock_guard<std::mutex> lk(mtx);
    return generate_impl(prompt, nullptr, gp, cb, first_logits, false);
}

std::vector<int> engine::generate_mm(const mm_prompt & p, const gen_params & gp, const std::function<bool(int)> & cb,
                                     std::vector<float> * first_logits) {
    std::lock_guard<std::mutex> lk(mtx);
    return generate_impl(p.tokens, (p.has_images() ? &p : nullptr), gp, cb, first_logits);
}

std::vector<int> engine::generate_impl(const std::vector<int> & prompt, const mm_prompt * mm, const gen_params & gp,
                                       const std::function<bool(int)> & cb, std::vector<float> * first_logits,
                                       bool allow_spec) {
    kv_scope kv_scope_(kv_k_, kv_v_);
    last_cached_tokens_.store(0, std::memory_order_relaxed);
    // The margin oracle describes THIS call, so it starts empty on every one.
    spec_margins_.clear();
    // DeepSeek-V4.1-Flash: a model-owned forward with no paged KV and no
    // seg_plan.  It carries its own per-sequence window/compressed caches and
    // Engram history, so the whole request is handed to its arch_ops row
    // (arch/deepseek41/runtime.cpp -> forward_host.cpp / forward_gpu.cpp).
    if (aops_ && aops_->generate) {
        size_t cached = 0;
        auto out = aops_->generate(*this, prompt, mm, gp, cb, first_logits, &cached);
        last_cached_tokens_.store(cached, std::memory_order_relaxed);
        return out;
    }
    // MTP speculative decoding: greedy requests only (the acceptance test is an
    // equality against the target's own next token; a sampled target would need
    // rejection sampling to stay exact).  Multimodal prompts bypass it too.
    if (allow_spec && dfl.dflash_on_ && mm == nullptr && gp.speculative_greedy()) {
        return generate_dflash(prompt, gp, cb, first_logits);
    }
    // The GENERIC MTP loop needs the trunk NextN block and a seg_plan; a
    // model-owned MTP (spec.mtp_owned) has its own loop, reached through
    // generate_spec() on the server's direct path.
    if (allow_spec && mtp.mtp_on && mp_->spec.mtp && mm == nullptr && gp.speculative_greedy()) {
        return generate_mtp(prompt, gp, cb, first_logits);
    }
    reset_single();
    const hparams & hp = m.hp;
    sampler_state ss;
    ss.seed(gp.seed ? gp.seed : std::random_device{}());

    std::vector<int> out;
    std::vector<float> logits;
    int pos = 0;
    const int nprompt = (int)prompt.size();
    if (nprompt == 0) {
        return out;
    }

    if (mm) {
        if (!mp_->spec.multimodal) {
            // A declared capability, not a silent fallback.  The server refuses
            // a media request earlier (there is no tower to load); this is the
            // in-process API's clear answer for the same mistake.
            throw std::runtime_error("model profile " + std::string(mp_->key) + " declares no multimodal path" +
                                     (mp_->spec.why && *mp_->spec.why ? std::string(": ") + mp_->spec.why : ""));
        }
        // A prompt with media rows must carry the rows the tower produced.  The
        // planners hand out row offsets before anything is encoded, so a caller
        // that skipped phase 2 (the usual cause: no --mmproj / --audio-mmproj)
        // would otherwise run the forward on uninitialised embeddings.
        if (!mm->has_encoded_embd()) {
            throw std::runtime_error("multimodal: the prompt has media rows but no encoder output "
                                     "(image/video need --mmproj, audio needs --audio-mmproj)");
        }
        const size_t rows = (size_t)mm->embd.size() / std::max(1, hp.n_embd);
        if (rows > (size_t)kMaxImgTokens) {
            throw std::runtime_error("multimodal: too many image tokens");
        }
        // The device path already produced the embeddings in the caller's
        // buffer.  A model-owned prefill uploads a host-built prompt itself,
        // so do not copy it twice.
        if (!mm->d_embd && !mm->embd.empty() && !(mp_ && mp_->spec.mm_owned_prefill)) {
            q.memcpy(d_img_embd, mm->embd.data(), mm->embd.size() * sizeof(float)).wait();
        }
    }

    std::vector<int> blocks;
    const int need = std::min((std::max(nprompt, 1) + kBlockSize - 1) / kBlockSize, kv_block_limit());
    for (int i = 0; i < need; i++) {
        int b = alloc_block();
        if (b < 0) {
            throw std::runtime_error("out of KV blocks");
        }
        blocks.push_back(b);
    }
    set_table(0, blocks);

    if (mm) {
        if (mp_ && mp_->spec.mm_owned_prefill) {
            // The model owns its forward (qwen4exp): feed the whole expanded
            // prompt to its chunker, which carries the M-RoPE/image-row slices
            // per chunk and keeps the expert bank, PLE history and QSA on the
            // same path as a text prefill.  The generic loop below would call
            // prefill_chunk one kMaxT row at a time and re-upload experts at
            // every 32-token boundary.
            aops_->prefill_mm(*this, *mm, 0);
            pos = nprompt;
        } else {
            // Chunk-batched (mode 2) prefill, the same path prefill_text uses.
            // The image prompt's M-RoPE positions and img_row map are written
            // per token and indexed as [row*kMaxT + t], which is exactly the
            // contiguous layout mm_write_step produces for n tokens, so a
            // multi-row batch is valid here.  Mode 1 (32-token chunks) re-reads
            // every weight per chunk: on the 5476-patch layout page that is 44
            // forwards instead of two, and it was the largest remaining text
            // cost of a page.  PF_MM_BATCH_PREFILL=0 restores the old loop.
            //
            // Not on the pipelined two-GPU path: it alternates between d_info and
            // d_info2_, and the M-RoPE/img_row arrays are written into d_info only
            // (mm_write_step above), so its second chunk would read stale
            // per-token positions.  Every other layout (single GPU - which
            // qwen2vl always takes, the per-tensor upload still sets multi_dev -
            // and the non-pipelined multi-GPU phases) uses d_info and is safe.
            const bool batch_pf = si::env::i32("PF_MM_BATCH_PREFILL", 1) != 0 && !pf_pipe_ok_;
            while (pos < nprompt) {
                const int rem = nprompt - pos;
                const int fit = batch_pf && !cpu_mode ? batched_prefill_fit(rem) : 0;
                const bool batched = fit >= 1 && fit <= rem;
                const int n = batched ? fit : std::min<int>(kMaxT, rem);
                // per-chunk M-RoPE positions (section-major) and image row mapping
                d_info->mrope_on = 1;
                d_info->img_embd = mm->d_embd ? mm->d_embd : (mm->embd.empty() ? nullptr : d_img_embd);
                mm_write_step(*mm, pos, n, kMaxB * kMaxT, d_info->mrope, d_info->img_row);
                if (batched) {
                    prefill_batch(prompt, pos, n, 0, pos);
                } else {
                    prefill_chunk(prompt, pos, n, 0);
                }
                pos += n;
            }
        }
    } else {
        // text-only: use the fastest path (mode 2 for the bulk, mode 1 tail)
        prefill_text(prompt, 0, nprompt);
        pos = nprompt;
    }
    logits = run_head();
    if (first_logits) {
        *first_logits = logits;
    }

    // decode positions: an image shifts the position counter away from the
    // token count, so continue from the prompt's final position.  The KV slot
    // index stays the *token* count (`pos`); the RoPE position is carried
    // separately through the M-RoPE array.
    int next_pos = mm ? mm->pos_after : nprompt;
    d_info->img_embd = nullptr;

    int32_t tok_buf[kMaxB] = {0}, pos_buf[kMaxB] = {0}, slot_buf[kMaxB] = {0};
    // PF_DUMP_GEN: log the decode loop's decisions (the sampled id, whether it
    // is an EOS, why the loop stopped) - a token that is never emitted (because
    // the EOS check runs before `cb`) is otherwise invisible from the CLI.
    static const bool dbg_gen = si::env::flag("PF_DUMP_GEN");
    // PF_DUMP_DEC_LOGITS=<prefix>: write the logits the sampler sees at every
    // step (prefix.0.bin = the prompt prefill, prefix.1.bin = the first decode)
    // so a decode step can be diffed against a prefill of the same sequence.
    const char * dbg_lg = si::env::str("PF_DUMP_DEC_LOGITS");
    // a model-owned decode entry point (qwen4exp) resets step_info; tell it the
    // per-step M-RoPE row below is live for this loop
    mm_decode_rope_ = (mm != nullptr);
    // Greedy qwen4exp decode can take its token from a device argmax instead of
    // downloading the 993 KB row and scanning it on the host.  mtp_argmax_launch
    // uses the same strict-`>` / lowest-index tie rule as sample_token, so the
    // token stream is identical.  Anything that needs the full vector keeps the
    // host path: logprobs/need_score, penalties or logit_bias (they are folded
    // into the host scan and are not in speculative_greedy), and the
    // PF_DUMP_DEC_LOGITS diagnostic.  The helper's staging lives on device 0 and
    // the q4 forward synchronises before it returns, so a GPU partition is
    // required (CPU falls back).
    // A/B at 993 dense tokens: device argmax removes the ~1.2-1.6 ms/step host
    // logits fetch + 248320-way scan (sample 0.01 vs 0.7-0.9 ms, fetch 0 vs
    // 0.5-0.8 ms); the in-forward argmax runs on device-local logits halves.
    // PF_Q4_ARGMAX_DEV=0 restores the host readout (same token tie rule).
    static const bool argmax_dev = si::env::i32("PF_Q4_ARGMAX_DEV", 1) != 0;
    const bool use_dev_argmax = argmax_dev && aops_ && aops_->device_argmax && !cpu_mode
                                && !(multi_dev && dev_kind_[(size_t)0] == static_cast<int>(device_kind::cpu))
                                && dbg_lg == nullptr && gp.speculative_greedy() && !gp.wants_logprobs()
                                // Margin recording needs the row on the host.  The
                                // device argmax picks the same token (same tie
                                // rule), so this costs time, not correctness.
                                && !spec_margin_on_;
    // The model-owned decode forward reads this to enqueue the argmax into the
    // same submission as the rest of the mode-0 forward (see fetch_argmax).
    // The guard clears it on every exit, including an exception from the emit
    // callback.
    dec_argmax_dev_ = use_dev_argmax;
    struct dec_argmax_guard {
        bool & f;
        ~dec_argmax_guard() {
            f = false;
        }
    } dec_argmax_guard_{dec_argmax_dev_};
    // Allocate the staging now so fetch_argmax takes the host-read path from
    // step 1 on.  The first token (step 0) samples the prefill `logits` row
    // already fetched by run_head(); the in-forward argmax only runs inside a
    // decode batch and h_logits would otherwise hold a prefill float bit
    // pattern (repeated generate() calls and max_tokens==1 hit this).
    if (use_dev_argmax && d_dec_argmax_ == nullptr) {
        d_dec_argmax_ = sycl::malloc_device<int32_t>(1, dev_queue(0));
    }
    // PF_Q4_ARGMAX_TIME: split the per-step logits acquisition (sample/fetch on
    // the host vs the device argmax, plus the host logits download) so the A/B
    // is measured inside the engine rather than inferred from wall clock.
    static const bool arg_time = aops_ && aops_->device_argmax && si::env::flag("PF_Q4_ARGMAX_TIME");
    double arg_ms = 0.0, fetch_ms = 0.0;
    int arg_n = 0;
    const auto t_loop = arg_time ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    si::tg_progress tgp(si::env::i32("PF_TG_PROGRESS", 1) != 0);
    for (int step = 0; step < gp.max_tokens; step++) {
        if (dbg_lg) {
            char path[512];
            snprintf(path, sizeof(path), "%s.%d.bin", dbg_lg, step);
            if (FILE * fp = fopen(path, "wb")) {
                fwrite(logits.data(), sizeof(float), logits.size(), fp);
                fclose(fp);
            }
        }
        const auto t_arg = arg_time ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        // The margin of the row that is about to pick the token.  Taken before
        // sample_token, which may fold a penalty or a bias into the row.
        note_margin_of(logits.data(), hp.n_vocab);
        const int tok = (use_dev_argmax && step > 0)
                                ? fetch_argmax(0)
                                : sample_token(logits.data(), hp.n_vocab, gp, out, ss);
        if (arg_time) {
            arg_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_arg).count();
            arg_n++;
        }
        out.push_back(tok);
        tgp.report((int)out.size(), false);
        if (dbg_gen) {
            si::logf("[gen] step=%d pos=%d id=%d eos=%d\n", step, pos, tok, (int)is_eos(tok));
        }
        if (!gp.ignore_eos && is_eos(tok)) {
            break;
        }
        if (!cb(tok)) {
            break;
        }
        if (step + 1 >= gp.max_tokens) {
            break;
        }
        if (pos >= max_seq - 1) {
            break;
        }
        // grow the block table if needed (KV slots advance one per token)
        if (!ensure_block_headroom(blocks, pos, 1)) {
            break; // out of KV blocks
        }
        tok_buf[0] = tok;
        pos_buf[0] = pos;
        slot_buf[0] = 0;
        if (mm) {
            // single decode row: every section uses the running position
            d_info->mrope_on = 1;
            for (int s = 0; s < 4; s++) {
                d_info->mrope[s * (kMaxB * kMaxT)] = next_pos;
            }
        }
        decode_batch(tok_buf, pos_buf, slot_buf, 1);
        pos++;
        next_pos++;
        if (!use_dev_argmax) {
            const auto t_f = arg_time ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            fetch_logits(0, logits.data());
            if (arg_time) {
                fetch_ms +=
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_f).count();
            }
        }
    }
    tgp.report((int)out.size(), true);
    if (arg_time) {
        const double loop_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_loop).count();
        si::logf(
                "[q4arg] dev_argmax=%d steps=%d sample=%.3f fetch=%.3f total=%.3f loop=%.3f ms/step\n",
                (int)use_dev_argmax, arg_n, arg_n ? arg_ms / arg_n : 0.0, arg_n ? fetch_ms / arg_n : 0.0,
                arg_n ? (arg_ms + fetch_ms) / arg_n : 0.0, arg_n ? loop_ms / arg_n : 0.0);
    }
    mm_decode_rope_ = false;
    // Do not leave a multimodal prompt's M-RoPE state live for whatever runs
    // next on this engine (a scheduler sequence resumes through decode_batch).
    d_info->mrope_on = 0;
    d_info->img_embd = nullptr;
    for (int b : blocks) {
        free_block(b);
    }
    return out;
}

} // namespace si
