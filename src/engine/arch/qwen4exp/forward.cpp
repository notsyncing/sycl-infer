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
#include <fcntl.h>
#include <thread>
#include <cstring>
#include <stdexcept>
#include <sys/resource.h>
#include <sys/mman.h>
#include <unistd.h>

#include "engine.h"
#include "engine/prefill_progress.h"
#include "arch/qwen4exp/accessors.h"
#include "arch/qwen4exp/hparams.h"
#include "device/device_profile.h"
#include "common/quant.h"
#include "common/w4.h"
#include "backend/cpu/cpu_types.h"
#include "backend/gpu/kernels/moe_tiled.h"

namespace si {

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

// ---- pinned expert source: direct, parallel file reads -------------------
//
// q4_alloc_banks copies 69.8 GiB out of the GGUF mmap into pinned host USM
// with one std::memcpy per expert plane (one host thread, ~141 serial copies).
// On a cold page cache that memcpy *is* the whole disk pass and it dominates
// startup.  The split GGUF knows each tensor's shard fd and file offset
// (tensor.data minus that shard's base), so the same bytes can be pread()ed
// straight into the pinned destination, divided over a few workers.  A range
// that is not wholly inside one shard is never read from the reservation's
// PROT_NONE gaps: the caller falls back to memcpy for it.
bool gguf_shard_range(const gguf_file & g, const void * p, size_t n, int & fd, off_t & off) {
    const uintptr_t s = (uintptr_t)p;
    if (!p || n == 0) {
        return false;
    }
    for (const gguf_file::shard_t & sh : g.shards) {
        const uintptr_t b = (uintptr_t)sh.base;
        if (!sh.base) {
            continue;
        }
        if (s >= b && s - b <= sh.size && n <= sh.size - (s - b)) {
            fd = sh.fd;
            off = (off_t)(s - b);
            return fd >= 0;
        }
    }
    return false;
}

// pread [off, off+n) from one fd into dst over `nw` disjoint slices.  Returns
// false on any short/error read so the caller can fall back to a full memcpy
// (the destination is simply overwritten again).  Pinned USM is ordinary
// memory to pread; the pages are already locked, so there are no faults.
bool parallel_pread(int fd, off_t off, void * dst, size_t n, int nw) {
    if (!dst || n == 0) {
        return true;
    }
    if (fd < 0) {
        return false;
    }
    // SEQUENTIAL widens the kernel's readahead window so the workers' disjoint
    // slices become large requests rather than 4 KiB probes.
    const off_t pg = 4096;
    const off_t aoff = off & ~(pg - 1);
    const size_t alen = n + (size_t)(off - aoff);
    posix_fadvise(fd, aoff, (off_t)alen, POSIX_FADV_SEQUENTIAL);
    auto run = [&](int w, std::atomic<int> * fail) {
        const size_t chunk = (n + (size_t)nw - 1) / (size_t)nw;
        size_t a = chunk * (size_t)w;
        size_t b = std::min(n, a + chunk);
        uint8_t * d = (uint8_t *)dst;
        while (a < b) {
            if (fail->load(std::memory_order_relaxed)) {
                return;
            }
            const ssize_t r = pread(fd, d + a, b - a, off + (off_t)a);
            if (r < 0) {
                if (errno == EINTR) {
                    continue;
                }
                fail->store(1, std::memory_order_relaxed);
                return;
            }
            if (r == 0) {
                fail->store(1, std::memory_order_relaxed); // short file
                return;
            }
            a += (size_t)r;
        }
    };
    std::atomic<int> fail{0};
    if (nw <= 1 || n < (8u << 20)) {
        run(0, &fail);
        return fail.load() == 0;
    }
    std::vector<std::thread> th;
    th.reserve((size_t)nw - 1);
    for (int w = 0; w < nw - 1; w++) {
        th.emplace_back(run, w, &fail);
    }
    run(nw - 1, &fail);
    for (auto & t : th) {
        t.join();
    }
    return fail.load() == 0;
}

} // namespace

// The routed down bank's symmetric int8 store (per-32 scale).  Q5_1's block is
// not a K-quant superblock and K=640 is not a 256 multiple, so the K-quant int8
// GEMM cannot consume it; the host FFN path and the PF_Q4_CPU_MISS / PF_Q4_FFCMP
// diagnostics read this instead.
//
// It used to be built for EVERY layer at startup, unconditionally: 42.2 GiB and
// 112.8 s on the 2x A770 box, for a store only the layers that do NOT run in the
// VRAM bank ever read (one layer - layer 2 - in the recommended all-GPU config).
// The per-layer cost is 943.7 MB and ~2.3 s, so the selective build below is the
// difference between a 2 minute and a 2 second startup.
void engine::q4_build_down_i8() {
    const hparams & hp = m.hp;
    if (hp.n_expert <= 0) {
        return;
    }
    const char * em0 = si::env::str("PF_Q4_MIRROR");
    const bool mirror_mode = (em0 && em0[0] == '1') && moe_cfg_.vram_mb == 0;
    // PF_Q4_FFCMP is the banked layer's output oracle and its reference reads
    // this store, so an oracle run needs it for every layer.  A/B:
    // PF_Q4_DOWN_I8_ALL=1.
    const bool eager = si::env::flag("PF_Q4_DOWN_I8_ALL") || si::env::str("PF_Q4_FFCMP") != nullptr
                       // i32, not str: the consumer at the decode's CPU-miss
                       // path is `i32("PF_Q4_CPU_MISS", 0)`, so an explicit
                       // `PF_Q4_CPU_MISS=0` must not force the full store.
                       || si::env::i32("PF_Q4_CPU_MISS", 0) != 0;
    // Default ON: without it the Q5_K gate/up layers (32-39 on the 35B) are
    // not banked and their prefill runs the host expert path - 71 vs 828 tok/s
    // at 1024 (measured).  PF_Q4_BANK_Q5K=0 restores the old opt-in default.
    static const bool bank_q5k_gen = si::env::i32("PF_Q4_BANK_Q5K", mp_ && mp_->policy.bank_q5k ? 1 : 0) != 0;
    const double c0 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    size_t bytes = 0;
    int nlayers = 0;
    for (int il = 0; il < hp.n_layer; il++) {
        layer_t & L = m.layers[(size_t)il];
        qwen4exp_layer & X = q4_layer(L);
        if (X.down_i8 || L.moe.down_exps.E <= 0) {
            continue;
        }
        const int d = multi_dev ? layer_dev_[(size_t)il] : 0;
        const bool host_layer = !multi_dev || d < 0 || dev_kind_[(size_t)d] == 1;
        if (mirror_mode && !host_layer) {
            continue; // GPU layers read the pinned mirror; no int8 down store
        }
        // A banked layer computes its routed FFN on the card and never reads
        // this store - except that a PF_Q4_BANK_Q5K bank is decode-only (the
        // forward's gate uses it only when mode == 0), so that layer still runs
        // its prefill through the host path and needs the store.
        const bool decode_only_bank = bank_q5k_gen && L.moe.gate_exps.type == 13;
        if (!eager && !decode_only_bank && il < (int)q4x_.q4_bank_layer_.size() && q4x_.q4_bank_layer_[(size_t)il].g) {
            continue;
        }
        const int E = L.moe.down_exps.E, N = L.moe.down_exps.N, K = L.moe.down_exps.K;
        const size_t nb = (size_t)E * N * K;
        uint8_t * d8 = (uint8_t *)std::malloc(nb);
        float * ds = (float *)std::malloc((size_t)E * N * (K / 32) * sizeof(float));
        if (!d8 || !ds) {
            throw std::runtime_error("qwen4exp: down int8 conversion allocation failed");
        }
        cpu_q4_convert_down(L.moe.down_exps.data, L.moe.down_exps.type, K, N, E, L.moe.down_exps.plane_bytes, d8, ds);
        X.down_i8 = d8;
        X.down_sc = ds;
        X.down_i8_K = K;
        X.down_i8_N = N;
        X.down_i8_E = E;
        q4x_.q4_owned_.push_back(d8);
        q4x_.q4_owned_.push_back(ds);
        bytes += nb + (size_t)E * N * (K / 32) * sizeof(float);
        nlayers++;
    }
    const double c1 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    si::logf("[q4] down int8 store: %d layer(s), %.1f GiB in %.1f s\n", nlayers,
            (double)bytes / (1024.0 * 1024.0 * 1024.0), c1 - c0);
}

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
        b.xn = F((size_t)R * hc_dim);
        b.gate = F((size_t)R * hc_dim);
        b.mixed = F((size_t)R * hp.n_embd);
        b.block = F((size_t)R * hp.n_embd);
        b.lo = F((size_t)R * q4_hp(hp).hc_low_rank);
        b.inj = F((size_t)R * q4_hp(hp).hc_mult);
        // One slot per GEMV call in a forward (48 layers x ~16 calls), so a
        // slot is never reused while its enqueued copy is in flight.
        b.segs_cap = 4096;
        b.segs = (gemv_seg *)dev_alloc_on((int)d, (size_t)b.segs_cap * sizeof(gemv_seg));
        b.host_segs = (gemv_seg *)sycl::malloc_host((size_t)b.segs_cap * sizeof(gemv_seg), q);
        b.router_logits = F((size_t)R * hp.n_expert);
        b.router_ids = (int32_t *)dev_alloc_on((int)d, (size_t)R * hp.n_expert_used * sizeof(int32_t));
        b.router_wts = F((size_t)R * hp.n_expert_used);
        if (!b.res || !b.xn || !b.gate || !b.segs) {
            throw std::runtime_error("qwen4exp: q4 activation allocation failed");
        }
    }
    q4x_.q4_host_res_ = (float *)sycl::malloc_host((size_t)R * hc_dim * sizeof(float), q);
    q4x_.q4_host_mix_ = (float *)sycl::malloc_host((size_t)R * hp.n_embd * sizeof(float), q);
    q4x_.q4_host_out_ = (float *)sycl::malloc_host((size_t)R * hp.n_embd * sizeof(float), q);
    q4x_.q4_moe_logits_ = (float *)sycl::malloc_host((size_t)R * hp.n_expert * sizeof(float), q);
    q4x_.q4_moe_wts_ = (float *)sycl::malloc_host((size_t)R * hp.n_expert_used * sizeof(float), q);
    q4x_.q4_moe_acc_ = (float *)sycl::malloc_host((size_t)R * hp.n_expert_used * hp.n_embd * sizeof(float), q);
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
    if (!q4x_.q4_host_res_ || !q4x_.q4_moe_logits_ || !q4x_.q4_moe_acc_ || !q4x_.q4_moe_ids_ || !q4x_.q4_miss_acc_) {
        throw std::runtime_error("qwen4exp: host scratch allocation failed");
    }
    if (multi_dev) {
        // qwen4exp's model-owned forward and QSA use as_[d]'s qkv/z/beta/alpha/
        // conv/attention/partials buffers, but never the generic plan's
        // x/xnorm/ffn/x8/xmeta/xsumq.  Reclaim those before the expert bank is
        // sized (28 MiB/card at R=1024).
        const int R0 = kMaxB * kMaxT;
        const int maxK = std::max({hp.n_embd, hp.qkv_dim() / 16 * 16, hp.d_inner, hp.n_head * hp.head_dim, hp.n_ff});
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
            drop(a.ffn, bytes_ffn);
            drop(a.x8, bytes_x8);
            drop(a.xmeta, bytes_xmeta);
            drop(a.xsumq, bytes_xsumq);
        }
    }
    q4x_.qsa.on = q4_hp(hp).idx_kpool > 1 && q4_hp(hp).idx_top_k > 0 && max_seq > q4_hp(hp).idx_top_k
                  && q4_hp(hp).idx_n_head > 0 && !si::env::flag("PF_Q4_NOQSA");
    if (q4x_.qsa.on) {
        q4x_.qsa.max_seq = max_seq;
        // Choose the selector-state layout by context depth.  The per-(layer,
        // slot) f16 pools are the fast path but their size grows with ctx; at
        // 128k they are ~42 MB/card and do not fit beside the committed i8 KV
        // and the full-residency expert bank.  The staged form keeps one pool
        // per device (host-authoritative) for ~8 MB.  Measured on 2x A770:
        // 64k per-layer (21 MB/card) is 602 tok/s, 128k needs staged.
        {
            const int per = q4_hp(hp).idx_kpool > 1 ? q4_hp(hp).idx_kpool : 4;
            std::vector<int> na;
            for (int al = 0; al < attn_layers(); al++) {
                int dv = attn_dev(al);
                if (dv < 0) {
                    dv = 0;
                }
                if ((int)na.size() <= dv) {
                    na.resize((size_t)dv + 1, 0);
                }
                na[(size_t)dv]++;
            }
            int maxna = 0;
            for (int n : na) {
                maxna = std::max(maxna, n);
            }
            const size_t pool_bytes = (size_t)maxna * ((size_t)max_seq / (size_t)per + 2)
                                      * (size_t)q4_hp(hp).idx_head_dim * sizeof(sycl::half);
            const int forced = si::env::i32("PF_QSA_PF_STAGED", -1);
            q4x_.qsa.pf_staged = forced >= 0 ? (forced != 0) : (pool_bytes > (28ull << 20));
            si::logf("[q4] QSA: selector pool %s (per-layer pool %.1f MB/card)\n",
                    q4x_.qsa.pf_staged ? "staged per device (long context)" : "per layer", (double)pool_bytes / 1048576.0);
        }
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
        //                           profile's qsa_sel_dev_depth (qwen4exp 16384).
        // Measured on 2x A770, Qwen4-35B, pooled KV, best-of: the device chain
        // is 1.8 ms/token slower at 3.6k and 0.8 ms at 4k, neutral to ~12k, and
        // 3.0 / 5.6 / 16.2 ms/token faster at 16k / 32k / 64k (f16 KV); at
        // 128k (i8 KV, which masks part of the win) it is 10.8 ms faster.  16k
        // is the measured crossover (the host selector scan only becomes the
        // dominant term there), so that is the default depth rather than 0
        // (all decode).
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
        const int wave_default = 8;
        q4x_.qsa.pf_wave = std::max(1, std::min(8, si::env::i32("PF_QSA_PF_WAVE", wave_default)));
        q4x_.qsa.cache.resize((size_t)attn_layers());
        for (auto & v : q4x_.qsa.cache) {
            v.resize((size_t)state_slots_);
        }
        q4x_.qsa.pending.resize((size_t)attn_layers());
        q4x_.qsa.early_ev.resize((size_t)attn_layers());
        q4x_.qsa.idx_slot.resize((size_t)attn_layers());
        si::logf("[q4] QSA: host indexer, top-%d of %d-key pools (ctx %d > %d)\n", q4_hp(hp).idx_top_k, q4_hp(hp).idx_kpool,
                max_seq, q4_hp(hp).idx_top_k);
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
    moe_u4_setup_all();
    q4_alloc_banks();
    q4_build_down_i8();
    if (q4_hp(hp).ple_layer >= 0 && q4x_.engram_ram_mb_ > 0 && q4_hp(hp).ple_head_dim > 0) {
        const size_t row_bytes = (size_t)q4_hp(hp).ple_head_dim * sizeof(float) + sizeof(int32_t);
        size_t cap = (q4x_.engram_ram_mb_ * 1024ull * 1024ull) / row_bytes;
        if (cap < 1024) {
            cap = 1024;
        }
        size_t p2 = 1;
        while (p2 * 2 <= cap) {
            p2 *= 2;
        }
        q4x_.engram_cap_ = p2;
        q4x_.engram_tag_.assign(q4x_.engram_cap_, -1);
        q4x_.engram_row_.assign(q4x_.engram_cap_ * (size_t)q4_hp(hp).ple_head_dim, 0.f);
        si::logf("[q4] engram RAM tier: %zu rows (%.0f MiB) + mmap disk tier\n", q4x_.engram_cap_,
                (double)(q4x_.engram_cap_ * row_bytes) / (1024.0 * 1024.0));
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
        std::memset(q4x_.q4_ple_hist_, 0, (size_t)state_slots_ * hist_rows * hc_dim * sizeof(float));
        std::memset(q4x_.q4_ple_nhist_, 0, (size_t)state_slots_ * sizeof(int32_t));
        for (int i = 0; i < state_slots_ * 8; i++) {
            q4x_.q4_ple_prev_[i] = q4_hp(hp).ple_eos;
        }
    }
    // Prefix-cache extras (PLE history + QSA pool/ring) live in host vectors
    // indexed by the generic checkpoint slot.
    q4_pc_alloc();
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
        if (pinned_layer && !prefaul_all) {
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

// ---------------------------------------------------------------------------
// LRU expert upload through a pinned staging ring.
//
// WHY.  A q.memcpy whose source is not USM makes this backend block the calling
// thread until the whole in-order queue drains: measured on the A770, a 1 MB
// copy behind a kernel costs 1.7 ms of host time against 0.016 ms when the
// source is pinned.  The LRU's source is the GGUF mmap, so each of an expert's
// three planes paid that rendezvous on top of a ~2 GB/s copy - PF_Q4_HOT_TIME
// prices it at 1.43 ms per expert, i.e. 225 MB and 112 ms of a decode token at
// --moe-vram-mb 20000 (the largest single item in the FFN section, larger than
// gate/up and down together).
//
// The ring keeps the ordering exactly as it was: the device copy is still
// enqueued on the layer's own in-order queue, before the kernels that read the
// bank, and the slot map copy that follows it is ordered the same way.  What
// changes is only that a plain host memcpy into pinned memory happens instead
// of a pageable device copy, so the host can go on enqueuing (measured 39 ms
// of host time for a token's 223 MB against 112 ms before).  A ring slot is
// reused only after its copy has completed, which paces the host against the
// device instead of idling it.
//
// PF_Q4_STAGE=0 restores the direct pageable copies for the A/B.
// ---------------------------------------------------------------------------
void engine::q4_upload_init(int nd, size_t max_plane) {
    static const bool stage_off = si::env::i32("PF_Q4_STAGE", 1) == 0;
    if (stage_off || nd <= 0 || max_plane == 0) {
        return;
    }
    // 32 slots is ~5 decode layers of misses at the measured 6.3 copies/layer,
    // so the host can stay that far ahead of the device without ever stalling
    // on a copy it issued for a layer that is still queued.  The count is the
    // card's measured default (profile.moe.upload_ring); a profile that says 0
    // disables the ring and leaves the direct pageable copies.
    const int ring = si::dev::for_queue(dev_queue(0)).moe.upload_ring;
    if (ring <= 0) {
        return;
    }
    q4x_.q4_up_slots_ = ring;
    q4x_.q4_up_stride_ = ((max_plane + 4095) / 4096) * 4096;
    const size_t bytes = (size_t)q4x_.q4_up_slots_ * q4x_.q4_up_stride_;
    q4x_.q4_up_stage_.assign((size_t)nd, nullptr);
    q4x_.q4_up_next_.assign((size_t)nd, 0);
    q4x_.q4_up_ev_.assign((size_t)nd * (size_t)q4x_.q4_up_slots_, sycl::event());
    q4x_.q4_up_live_.assign((size_t)nd * (size_t)q4x_.q4_up_slots_, 0);
    for (int d = 0; d < nd; d++) {
        if (multi_dev && d < (int)dev_kind_.size() && dev_kind_[(size_t)d] == 1) {
            continue; // a cpu partition owns no bank
        }
        char * p = (char *)sycl::malloc_host(bytes, dev_queue(d));
        if (!p) {
            si::logf("[q4] upload staging: %.1f MB pinned allocation failed; using direct copies\n",
                    (double)bytes / (1024.0 * 1024.0));
            for (int e = 0; e < d; e++) {
                if (q4x_.q4_up_stage_[(size_t)e]) {
                    sycl::free(q4x_.q4_up_stage_[(size_t)e], dev_queue(e));
                }
            }
            q4x_.q4_up_stage_.clear();
            q4x_.q4_up_ev_.clear();
            q4x_.q4_up_live_.clear();
            q4x_.q4_up_slots_ = 0;
            return;
        }
        q4x_.q4_up_stage_[(size_t)d] = p;
    }
    q4x_.q4_up_q_.resize((size_t)nd);
    q4x_.q4_up_last_ev_.assign((size_t)nd, sycl::event());
    q4x_.q4_up_last_live_.assign((size_t)nd, 0);
    for (int d = 0; d < nd; d++) {
        if (multi_dev && d < (int)dev_kind_.size() && dev_kind_[(size_t)d] == 1) {
            continue;
        }
        // Same context as the compute queue: the pinned staging USM belongs
        // to it, and the bank pointers the copy writes are allocated from it.
        sycl::queue & qd = dev_queue(d);
        // Profiling only for the PF_Q4_UPSTAT diagnostic: this is the queue every
        // expert-plane copy in the decode rides, and timestamps on it buy
        // nothing when nobody reads them.
        static const bool upstat_prof = si::env::flag("PF_Q4_UPSTAT");
        const sycl::property_list upq_props =
            upstat_prof ? sycl::property_list{sycl::property::queue::in_order(),
                                              sycl::property::queue::enable_profiling{}}
                        : sycl::property_list{sycl::property::queue::in_order()};
        q4x_.q4_up_q_[(size_t)d] =
            std::make_unique<sycl::queue>(qd.get_context(), qd.get_device(), upq_props);
    }
    si::logf("[q4] upload staging: %d x %.2f MB pinned per device (async copy queue)\n", q4x_.q4_up_slots_,
            (double)q4x_.q4_up_stride_ / (1024.0 * 1024.0));
}

void engine::q4_upload_impl(int dev, sycl::queue & q, void * dst, const void * src, size_t n, bool async,
                            bool pinned) {
    static const bool upstat = si::env::flag("PF_Q4_UPSTAT");
    if (pinned) {
        // The source is a pinned host mirror: the device copy can read it
        // directly, so there is no staging memcpy at all.  This is the whole
        // point of PF_Q4_PIN_SRC - the 4.6 s of per-prefill host memcpy was
        // the largest single cost after the five host-expert layers.
        const auto c0 = upstat ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
        const sycl::event ev = q.memcpy(dst, src, n);
        if (async && dev >= 0 && dev < (int)q4x_.q4_up_last_ev_.size()) {
            q4x_.q4_up_last_ev_[(size_t)dev] = ev;
            q4x_.q4_up_last_live_[(size_t)dev] = 1;
        }
        if (upstat) {
            const auto c1 = std::chrono::steady_clock::now();
            q4x_.q4_up_enq_ms_ += std::chrono::duration<double, std::milli>(c1 - c0).count();
            q4x_.q4_up_bytes_ += n;
            q4x_.q4_up_calls_++;
            q4x_.q4_up_prof_.push_back(ev);
        }
        return;
    }
    if (q4x_.q4_up_slots_ <= 0 || dev < 0 || dev >= (int)q4x_.q4_up_stage_.size() || !q4x_.q4_up_stage_[(size_t)dev]
        || n > q4x_.q4_up_stride_) {
        const sycl::event ev = q.memcpy(dst, src, n);
        if (async && dev >= 0 && dev < (int)q4x_.q4_up_last_ev_.size()) {
            q4x_.q4_up_last_ev_[(size_t)dev] = ev;
            q4x_.q4_up_last_live_[(size_t)dev] = 1;
        }
        return;
    }
    int & nx = q4x_.q4_up_next_[(size_t)dev];
    const int slot = nx;
    nx = (nx + 1) % q4x_.q4_up_slots_;
    const size_t idx = (size_t)dev * (size_t)q4x_.q4_up_slots_ + (size_t)slot;
    if (q4x_.q4_up_live_[idx]) {
        const auto t0 = std::chrono::steady_clock::now();
        q4x_.q4_up_ev_[idx].wait();
        q4x_.q4_up_wait_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        q4x_.q4_up_live_[idx] = 0;
    }
    char * st = q4x_.q4_up_stage_[(size_t)dev] + (size_t)slot * q4x_.q4_up_stride_;
    const auto c0 = upstat ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
    std::memcpy(st, src, n);
    // Streamed fill on a shared-memory iGPU (Arc 140V): the source is the GGUF
    // mmap; reading it here faults its pages in, and across the bank fill that
    // would hold every expert plane twice (mmap page cache + the device copy)
    // in the one RAM pool, so the full-residency fill OOMs.  The pinned ring
    // slot now holds the bytes and the H2D reads the ring, not src, so drop the
    // mmap source page(s) immediately: the fill stays ~ring-sized.  Range-checked
    // to the GGUF reservation so a non-mmap source is never DONTNEED'd.
    if (si::env::i32("PF_Q4_STREAM_SRC", 1) != 0 && m.gguf.map_base) {
        const size_t sb = (size_t)src, mb = (size_t)m.gguf.map_base, me = mb + m.gguf.map_size;
        if (sb >= mb && sb + n <= me) {
            const size_t pg = 4096;
            const size_t a0 = sb & ~(pg - 1);
            const size_t a1 = (sb + n + pg - 1) & ~(pg - 1);
            madvise((void *)a0, a1 - a0, MADV_DONTNEED);
        }
    }
    const auto c1 = upstat ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
    q4x_.q4_up_ev_[idx] = q.memcpy(dst, st, n);
    if (async && dev >= 0 && dev < (int)q4x_.q4_up_last_ev_.size()) {
        q4x_.q4_up_last_ev_[(size_t)dev] = q4x_.q4_up_ev_[idx];
        q4x_.q4_up_last_live_[(size_t)dev] = 1;
    }
    if (upstat) {
        const auto c2 = std::chrono::steady_clock::now();
        q4x_.q4_up_copy_ms_ += std::chrono::duration<double, std::milli>(c1 - c0).count();
        q4x_.q4_up_enq_ms_ += std::chrono::duration<double, std::milli>(c2 - c1).count();
        q4x_.q4_up_bytes_ += n;
        q4x_.q4_up_calls_++;
        q4x_.q4_up_prof_.push_back(q4x_.q4_up_ev_[idx]);
    }
    q4x_.q4_up_live_[idx] = 1;
}

void engine::q4_upload(int dev, void * dst, const void * src, size_t n, bool pinned) {
    q4_upload_impl(dev, dev_queue(dev), dst, src, n, false, pinned);
}

void engine::q4_upload_async(int dev, void * dst, const void * src, size_t n, bool pinned) {
    sycl::queue * qc = (dev >= 0 && dev < (int)q4x_.q4_up_q_.size()) ? q4x_.q4_up_q_[(size_t)dev].get() : nullptr;
    q4_upload_impl(dev, qc ? *qc : dev_queue(dev), dst, src, n, true, pinned);
}

// Move whole layers' routed banks into VRAM, up to --moe-vram-mb per device.
// A banked layer runs its entire MoE on the card (all experts resident), so it
// needs no host expert traffic and no mixed/ids round trip; the layers that do
// not fit stay on the host.  Unlike the ncmoe slot map, this is a real bank:
// the kernels read `bank + slot*plane_bytes` from device memory.
// Fused gate+up u4/cb4 plane (one expert), matching the full-resident bank's
// layout (setup_moe_u4_bank's pack_fused): vals [2N][K/2] with gate rows then up
// rows, then one f16 scale plane [K/G][2N] and one f16 off plane of the same
// shape, each group's N gate entries followed by its N up entries.  The grouped
// u4 GEMM and the u4 GEMV read exactly this layout.
static size_t q4_fused_plane_bytes(int K, int N) {
    const size_t G = (size_t)si::w4_group();
    const size_t vb = (size_t)N * (size_t)(K / 2);
    const size_t ng = G ? (size_t)K / G : 0;
    return 2 * vb + 8 * ng * (size_t)N;
}

static bool q4_pack_fused(uint32_t type, const void * gsrc, const void * usrc, int K, int N, bool cb4, void * dst) {
    const int G = si::w4_group();
    if (G <= 0 || (K % G) != 0) {
        return false;
    }
    const int ng = K / G;
    const size_t vb = (size_t)N * (size_t)(K / 2);
    uint8_t * d = (uint8_t *)dst;
    uint16_t * sc = reinterpret_cast<uint16_t *>(d + 2 * vb);
    uint16_t * of = sc + (size_t)ng * (size_t)(2 * N);
    if (cb4) {
        si::cb4t cg, cu;
        if (!si::cb4_pack(type, gsrc, K, N, cg) || !si::cb4_pack(type, usrc, K, N, cu)) {
            return false;
        }
        std::memcpy(d, cg.idx.data(), vb);
        std::memcpy(d + vb, cu.idx.data(), vb);
        for (int g = 0; g < ng; g++) {
            std::memcpy(sc + (size_t)g * (2 * N), cg.scale.data() + (size_t)g * N, (size_t)N * 2);
            std::memcpy(sc + (size_t)g * (2 * N) + N, cu.scale.data() + (size_t)g * N, (size_t)N * 2);
            std::memset(of + (size_t)g * (2 * N), 0, (size_t)(2 * N) * 2); // IQ4_XS sign is in the codebook
        }
    } else {
        si::w4t sg, su;
        if (!si::w4_pack(type, gsrc, K, N, sg) || !si::w4_pack(type, usrc, K, N, su)) {
            return false;
        }
        std::memcpy(d, sg.vals.data(), vb);
        std::memcpy(d + vb, su.vals.data(), vb);
        for (int g = 0; g < ng; g++) {
            std::memcpy(sc + (size_t)g * (2 * N), sg.scale.data() + (size_t)g * N, (size_t)N * 2);
            std::memcpy(sc + (size_t)g * (2 * N) + N, su.scale.data() + (size_t)g * N, (size_t)N * 2);
            std::memcpy(of + (size_t)g * (2 * N), sg.off.data() + (size_t)g * N, (size_t)N * 2);
            std::memcpy(of + (size_t)g * (2 * N) + N, su.off.data() + (size_t)g * N, (size_t)N * 2);
        }
    }
    return true;
}

// On-demand u4 gate/up: pack the raw pinned gate+up planes into the fused u4
// slot layout on the host while staging the H2D, so the device slot holds u4
// and only the packed bytes cross PCIe.  This is the path that scales with link
// bandwidth (the fused plane is ~11% larger than the raw Q4_K gate+up for the
// 104 GiB model, so it only wins once PCIe is fast enough that the ~5x cheaper
// grouped-u4 GEMM dominates the upload).
void engine::q4_upload_u4(int dev, void * dst, const void * g, const void * u, uint32_t type, int K, int N, bool cb4,
                          bool async) {
    const size_t pl2 = q4_fused_plane_bytes(K, N);
    if (!async) {
        std::vector<uint8_t> tmp(pl2);
        if (!q4_pack_fused(type, g, u, K, N, cb4, tmp.data())) {
            return;
        }
        dev_queue(dev).memcpy(dst, tmp.data(), pl2).wait();
        return;
    }
    sycl::queue * qc = (dev >= 0 && dev < (int)q4x_.q4_up_q_.size()) ? q4x_.q4_up_q_[(size_t)dev].get() : nullptr;
    sycl::queue & q = qc ? *qc : dev_queue(dev);
    const bool have_ring = q4x_.q4_up_slots_ > 0 && dev >= 0 && dev < (int)q4x_.q4_up_stage_.size()
                           && q4x_.q4_up_stage_[(size_t)dev] && pl2 <= q4x_.q4_up_stride_;
    if (!have_ring) {
        std::vector<uint8_t> tmp(pl2);
        if (!q4_pack_fused(type, g, u, K, N, cb4, tmp.data())) {
            return;
        }
        dev_queue(dev).memcpy(dst, tmp.data(), pl2).wait();
        return;
    }
    int & nx = q4x_.q4_up_next_[(size_t)dev];
    const int slot = nx;
    nx = (nx + 1) % q4x_.q4_up_slots_;
    const size_t idx = (size_t)dev * (size_t)q4x_.q4_up_slots_ + (size_t)slot;
    if (q4x_.q4_up_live_[idx]) {
        q4x_.q4_up_ev_[idx].wait();
        q4x_.q4_up_live_[idx] = 0;
    }
    char * st = q4x_.q4_up_stage_[(size_t)dev] + (size_t)slot * q4x_.q4_up_stride_;
    if (!q4_pack_fused(type, g, u, K, N, cb4, st)) {
        return;
    }
    q4x_.q4_up_ev_[idx] = q.memcpy(dst, st, pl2);
    if (dev >= 0 && dev < (int)q4x_.q4_up_last_ev_.size()) {
        q4x_.q4_up_last_ev_[(size_t)dev] = q4x_.q4_up_ev_[idx];
        q4x_.q4_up_last_live_[(size_t)dev] = 1;
    }
    q4x_.q4_up_live_[idx] = 1;
}

void engine::q4_alloc_banks() {
    const hparams & hp = m.hp;
    q4x_.q4_bank_layer_.assign((size_t)hp.n_layer, {});
    // Strata's --stream-experts, in its simplest form: every expert lives in a
    // pinned host mirror and the GPU expert kernels read it over PCIe.  A single
    // sycl::malloc_host fails above ~2 GiB on this driver, but one allocation per
    // expert tensor (each < 2 GiB) works; 48 layers x 3 tensors = 72 GiB total
    // (measured 72 GiB pinned and 4.28 GB/s device read on the A770).
    const char * em = si::env::str("PF_Q4_MIRROR");
    // Opt-in: on this box the GPU reads a pinned host mirror at 4.28 GB/s and
    // the two cards' layer pipelines are serial, so the CPU i8 expert path is
    // faster.  PF_Q4_MIRROR=1 enables the Strata-style stream for A/B.
    q4x_.q4_mirror_ = (em && em[0] == '1') && moe_cfg_.vram_mb == 0;
    if (q4x_.q4_mirror_) {
        const int nd = multi_dev ? (int)backends_.size() : 1;
        std::vector<int32_t *> sm((size_t)nd, nullptr);
        std::vector<size_t> used((size_t)nd, 0);
        int nbank = 0;
        size_t total = 0;
        const char * hl = si::env::str("PF_Q4_HOT_LAYERS");
        const int hmax = hl ? std::max(0, atoi(hl)) : 1 << 30;
        for (int il = 0; il < hp.n_layer && nbank < hmax; il++) {
            const int dev = multi_dev ? layer_dev_[(size_t)il] : 0;
            if (dev < 0 || dev >= nd || (multi_dev ? dev_kind_[(size_t)dev] : (cpu_mode ? 1 : 0)) == 1) {
                continue;
            }
            layer_t & L = m.layers[(size_t)il];
            const size_t bg = (size_t)L.moe.gate_exps.E * L.moe.gate_exps.plane_bytes;
            const size_t bu = (size_t)L.moe.up_exps.E * L.moe.up_exps.plane_bytes;
            const size_t bd = (size_t)L.moe.down_exps.E * L.moe.down_exps.plane_bytes;
            if (bg >= (2ull << 30) || bu >= (2ull << 30) || bd >= (2ull << 30)) {
                si::logf("[q4] mirror: layer %d tensor >= 2 GiB, leaving it on the host\n", il);
                continue;
            }
            if (!sm[(size_t)dev]) {
                int32_t * mdev = (int32_t *)dev_alloc_on(dev, (size_t)L.moe.gate_exps.E * sizeof(int32_t));
                std::vector<int32_t> mh((size_t)L.moe.gate_exps.E);
                for (int e = 0; e < L.moe.gate_exps.E; e++) {
                    mh[(size_t)e] = e;
                }
                dev_queue(dev).memcpy(mdev, mh.data(), mh.size() * sizeof(int32_t));
                sm[(size_t)dev] = mdev;
            }
            qwen4exp_state::q4_bank_t b;
            b.g = sycl::malloc_host(bg, q);
            b.u = sycl::malloc_host(bu, q);
            b.d = sycl::malloc_host(bd + 256, q);
            if (!b.g || !b.u || !b.d) {
                if (b.g) sycl::free(b.g, q);
                if (b.u) sycl::free(b.u, q);
                if (b.d) sycl::free(b.d, q);
                si::logf("[q4] mirror: pinned allocation failed at layer %d\n", il);
                continue;
            }
            std::memcpy(b.g, L.moe.gate_exps.data, bg);
            std::memcpy(b.u, L.moe.up_exps.data, bu);
            std::memcpy(b.d, L.moe.down_exps.data, bd);
            b.sg = L.moe.gate_exps.plane_bytes;
            b.su = L.moe.up_exps.plane_bytes;
            b.sd = L.moe.down_exps.plane_bytes;
            b.sm = sm[(size_t)dev];
            q4x_.q4_bank_layer_[(size_t)il] = b;
            q4x_.q4_host_usm_.push_back(b.g);
            q4x_.q4_host_usm_.push_back(b.u);
            q4x_.q4_host_usm_.push_back(b.d);
            used[(size_t)dev] += bg + bu + bd;
            total += bg + bu + bd;
            nbank++;
        }
        si::logf("[q4] pinned expert mirror: %d layers, %.1f GiB (GPU reads over PCIe)\n", nbank,
                (double)total / (1024.0 * 1024.0 * 1024.0));
        if (nbank) {
            return;
        }
    }
    // --moe-vram-mb unset + profile auto_capacity: fill each card.  The
    // capacity clamp below turns an effectively unbounded budget into the
    // largest bank that fits, so residency adapts to the GPUs present instead
    // of defaulting to none.  PF_Q4_AUTO_BANK=0 disables for the A/B.
    static const bool auto_cap =
            si::env::i32("PF_Q4_AUTO_BANK", (mp_ && mp_->policy.auto_capacity) ? 1 : 0) != 0;
    const size_t budget = moe_cfg_.vram_mb ? moe_cfg_.vram_mb * 1024ull * 1024ull
                                           : (auto_cap ? (size_t)-1 : 0);
    if (budget == 0) {
        return;
    }
    // The banked GPU MoE path IS the default and it is output-correct.  The
    // early "the model emits garbage with 7-10 layers resident" reading was
    // two bugs, both fixed and both recorded in AGENTS.md: the banked branch
    // fed moe_reduce_launch an accumulator (b.block) that still held the
    // previous layer (the reduce accumulates, so it must be zeroed first), and
    // the generic expert down read its rows at n_ff/256 instead of ceil(K/256),
    // so every row after the first used the wrong weights.  PF_Q4_FFCMP gives
    // cosine 0.999999 against the host FFN for a banked layer.  PF_Q4_BANK=0
    // disables the bank and PF_Q4_BANK_LAYER=1 restores the old whole-layer
    // allocation, both for the A/B.
    const char * bk = si::env::str("PF_Q4_BANK");
    if (bk && bk[0] == '0') {
        si::logf("[q4] VRAM expert bank disabled by PF_Q4_BANK=0\n");
        return;
    }
    const int nd = multi_dev ? (int)backends_.size() : 1;
    // The per-expert LRU is the default: with the dedicated Q5_1 dp4a down it
    // is correct (GPU-vs-host acc cosine 0.99998) and faster than the
    // whole-layer bank (39.6 s against 45.5 on the 512-token prefill).
    // PF_Q4_BANK_LAYER=1 selects the whole-layer bank for A/B.
    // (The *CPU-miss* spill, PF_Q4_CPU_MISS, is the experimental path that does
    // not converge: it changes the arithmetic, which changes the next prefill's
    // routing, so the calibrated set never settles - see AGENTS.md.)
    const bool layer_mode = si::env::flag("PF_Q4_BANK_LAYER");
    if (!layer_mode) {
        // Per-expert hot bank: R slots in every eligible GPU layer, chosen from
        // the first prefill's routing (q4_hot_calibrate).  The budget is split
        // evenly per card and R is one uniform count, which the histogram says
        // costs almost nothing against a global oracle set (per-layer R=155
        // covers 97.5% of the pairs, global top-6200 95.8%).
        //
        // PF_Q4_BANK_Q5K=1 also banks a layer whose routed gate/up are Q5_K
        // (type 13) - qwen4exp's layer 2.  The grouped gate/up has a Q5_K
        // instantiation, but it had not been output-validated on this model, so
        // the gate is opt-in and PF_Q4_FFCMP=<layer> is the oracle.  The Q8_0
        // down has its own dp4a kernel (`moe_down_q8_0_launch`), which is what
        // lets the four Q4_K-gate/Q8_0-down layers 4, 30, 46 and 47 bank too;
        // before it they ran their routed experts on the host.
        static const bool bank_q5k = si::env::i32("PF_Q4_BANK_Q5K", mp_ && mp_->policy.bank_q5k ? 1 : 0) != 0;
        // The down type must be one the bank's down dispatch covers: Q5_1(7)/
        // Q8_0(8) have dedicated dp4a kernels, Q5_K(13)/Q6_K(14) take the
        // grouped down, IQ4_XS(23) the fp32-lane fallback (all on the device
        // bank).  Qwen4-35B-A3B: gate/up IQ4_XS(0-7)/Q4_K(8-31)/Q5_K(32-39),
        // down Q5_1/Q8_0, Q5_K(13), Q6_K(14).
        auto down_bankable = [](uint32_t t) { return t == 7 || t == 8 || t == 13 || t == 14 || t == 23; };
        auto bankable = [&](const layer_t & L) {
            const uint32_t gt = L.moe.gate_exps.type, ut = L.moe.up_exps.type;
            if (gt != ut) {
                return false;
            }
            if ((gt == 12 || gt == 23) && down_bankable(L.moe.down_exps.type)) {
                return true;
            }
            if (gt == 42 && L.moe.down_exps.type == 42) {
                return true;
            }
            // Q5_K gate/up (13) is opt-in: the grouped gate/up has a Q5_K
            // instantiation but decode-only tuning; PF_Q4_FFCMP is its oracle.
            return bank_q5k && gt == 13 && down_bankable(L.moe.down_exps.type);
        };
        const int E = hp.n_expert;
        // On-demand u4 gate/up (PF_Q4_U4_STAGE): eligible layers pack into a u4
        // slot bank on upload instead of holding raw gate/up.
        static const bool stage_u4 = si::env::i32("PF_Q4_U4_STAGE", 0) != 0;
        auto stage_layer = [&](const layer_t & L, bool is_u4l) {
            const uint32_t gt = L.moe.gate_exps.type;
            return stage_u4 && !is_u4l && (gt == 12 || gt == 23) && gt == L.moe.up_exps.type &&
                   L.moe.gate_exps.K == hp.n_embd && L.moe.gate_exps.N == hp.n_ff_exp &&
                   L.moe.up_exps.K == L.moe.gate_exps.K && L.moe.up_exps.N == L.moe.gate_exps.N;
        };
        int nd_gpu = 0;
        std::vector<size_t> sum_e((size_t)nd, 0);   // nominal per-slot bytes (budget divisor)
        std::vector<size_t> sum_act((size_t)nd, 0); // bytes a slot ACTUALLY allocates
        for (int il = 0; il < hp.n_layer; il++) {
            const int dev = multi_dev ? layer_dev_[(size_t)il] : 0;
            if (dev < 0 || dev >= nd || (multi_dev ? dev_kind_[(size_t)dev] : (cpu_mode ? 1 : 0)) == 1) {
                continue;
            }
            const layer_t & L = m.layers[(size_t)il];
            if (!bankable(L)) {
                continue;
            }
            const size_t gbl = L.moe.gate_exps.plane_bytes, ubl = L.moe.up_exps.plane_bytes,
                         dbl = L.moe.down_exps.plane_bytes;
            sum_e[(size_t)dev] += gbl + ubl + dbl;
            // A u4-banked layer keeps only its down plane in the hot bank (the
            // gate/up come from the fused u4 device store), so its real VRAM
            // cost per slot is `dbl`, not gbl+ubl+dbl.  A staged-u4 layer holds
            // the fused u4 gate/up plane plus the raw down.
            const bool is_u4l = (size_t)il < moe_u4_bank_.size() && moe_u4_bank_[(size_t)il];
            if (is_u4l) {
                sum_act[(size_t)dev] += dbl;
            } else if (stage_layer(L, is_u4l)) {
                sum_act[(size_t)dev] += q4_fused_plane_bytes(L.moe.gate_exps.K, L.moe.gate_exps.N) + dbl;
            } else {
                sum_act[(size_t)dev] += gbl + ubl + dbl;
            }
        }
        for (int d = 0; d < nd; d++) {
            if (sum_e[(size_t)d] > 0) {
                nd_gpu++;
            }
        }
        if (nd_gpu == 0) {
            return;
        }
        // Slots per layer, PER DEVICE.  The budget is split evenly, but the
        // devices do not carry the same number of layers: on the recommended
        // 0-19 / 20-47 map device 0 owns 20 layers and device 1 owns 28, so a
        // single R (the minimum of the two) leaves ~2.8 GiB of device 0's VRAM
        // unallocated.  Measured on the box: a single R gave 104 slots/layer
        // for both cards; per-device gives device 0 152 and device 1 104, i.e.
        // ~30% fewer misses on the SLOW (x8, 5.17 GB/s) card at no cost on the
        // fast one.  PF_Q4_PERDEV_R=0 restores the single-R behaviour.
        static const bool perdev_r = si::env::i32("PF_Q4_PERDEV_R", 1) != 0;
        // The budget is shared by the cards IN PROPORTION to what a slot costs
        // on each, not evenly.  An even split starves the card that owns more
        // layers: on the profile's own 17/23 map of the 35B it left device 0
        // with 108 of 256 experts and device 1 with 178, and the starved card
        // silently dropped three of every four routed experts (the model then
        // emitted prompt echoes).  Weighting by the per-slot bytes gives both
        // cards the same number of slots when they have the same free space,
        // which is what a "slots per layer" budget means.  PF_Q4_PERDEV_R=0
        // keeps the old even split (and its single-R behaviour below).
        size_t sum_e_all = 0;
        for (int d = 0; d < nd; d++) {
            sum_e_all += sum_e[(size_t)d];
        }
        auto dev_budget = [&](int d) -> size_t {
            if (!perdev_r || sum_e_all == 0) {
                return budget / (size_t)nd_gpu;
            }
            return (size_t)((double)budget * (double)sum_e[(size_t)d] / (double)sum_e_all);
        };
        // The budget is a target, not a guarantee: the KV pool, the activation
        // sets and the dense/u4 weights are already allocated when this runs, so
        // an oversized --moe-vram-mb (e.g. the pre-pooled-QSA 17500 on a 16 GB
        // card) used to over-commit and fault the first upload with DEVICE_LOST.
        // Clamp each card to what is actually free after a reserve.  This only
        // shrinks a bank that would not fit; a budget the card can hold is left
        // exactly as given.  On the 35B it trims the slow card's slots (245->190)
        // but the full-residency layers and the measured decode are unchanged.
        auto clamp_budget = [&](int d, int rd) {
            static const bool clamp_on = si::env::i32("PF_Q4_BANK_CLAMP", 1) != 0;
            if (!clamp_on || rd <= 0 || sum_act[(size_t)d] == 0) {
                return rd;
            }
            size_t avail = 0;
            try {
                sycl::queue & qd = dev_queue(d);
                const sycl::device dv = qd.get_device();
                const uint64_t total = dv.get_info<sycl::info::device::global_mem_size>();
                uint64_t freeb = 0;
                if (dv.has(sycl::aspect::ext_intel_free_memory)) {
                    freeb = dv.get_info<sycl::ext::intel::info::device::free_memory>();
                }
                const size_t own = (size_t)d < dev_used_bytes_.size() ? dev_used_bytes_[(size_t)d] : 0;
                const size_t own_avail = total > own ? (size_t)(total - own) : 0;
                avail = freeb ? (size_t)std::min<uint64_t>(freeb, own_avail) : own_avail;
            } catch (...) {
                avail = 0;
            }
            // alloc_buffers() ran kv_setup() before aops_->setup(), so the KV
            // pool and the activation scratch are already allocated and already
            // reflected in both free_memory and dev_used_bytes_.  Subtracting a
            // planned KV share here double-counted it (the old 1 GiB reserve on
            // top of that starved the bank as soon as --ctx was large).
            const size_t reserve =
                    (size_t)std::max(0, si::env::i32("PF_Q4_BANK_RESERVE_MB", 128)) * 1048576ull;
            if (!avail) {
                return rd;
            }
            const size_t cap = avail > reserve ? (avail - reserve) / sum_act[(size_t)d] : 0;
            const int cap_rd = (int)std::min<size_t>(cap, 512);
            if (cap_rd < rd) {
                si::logf(
                        "[q4] hot bank dev %d: --moe-vram-mb asks %d slots/layer, only %d fit in %.0f MiB free "
                        "- clamping (raise nothing; the budget is already the ceiling)\n",
                        d, rd, cap_rd, (double)avail / 1048576.0);
                // A partial bank is a cache: a pair whose expert has no slot
                // contributes ZERO (the kernels skip sm[e] = -1), so the layer
                // computes with fewer experts and no renormalisation.  That is
                // fine at a high coverage and silently destroys the output at a
                // low one (measured on 2x A770: 65/256 slots -> `# 1000...`).
                // Say it out loud instead of leaving it to the reader of this
                // one line.
                if (cap_rd * 4 < E * 3) {
                    si::logf(
                            "[q4] WARNING: dev %d holds %d of %d experts (%.0f%%): the rest are dropped from "
                            "every routing, which degrades the output.  Lower the bank budgets (u4 gate/up, "
                            "down int8) or the KV pool, or raise --moe-vram-mb.\n",
                            d, cap_rd, E, 100.0 * (double)cap_rd / (double)E);
                }
                return cap_rd;
            }
            return rd;
        };
        q4x_.R_cur_.assign((size_t)nd, 0);
        int R = 512;
        for (int d = 0; d < nd; d++) {
            if (sum_e[(size_t)d] > 0) {
                const size_t slots = dev_budget(d) / sum_e[(size_t)d];
                int rd = (int)std::min<size_t>(512, slots);
                if (auto_cap) {
                    rd = std::min(rd, E); // no point holding more slots than experts
                }
                rd = clamp_budget(d, rd);
                q4x_.R_cur_[(size_t)d] = rd;
                R = std::min(R, rd);
            }
        }
        if (!perdev_r) {
            for (int d = 0; d < nd; d++) {
                if (q4x_.R_cur_[(size_t)d] > 0) {
                    q4x_.R_cur_[(size_t)d] = R;
                }
            }
        }
        if (R < 8) {
            si::logf("[q4] hot bank: budget too small for 8 slots/layer, all experts stay on the host\n");
            return;
        }
        int nbank = 0;
        size_t total = 0;
        // Pinned host source for the banked experts.  The GGUF mmap is
        // pageable, so every upload used to pay a host memcpy into the staging
        // ring first (4.6 s of the 544-token prefill).  A one-time copy into
        // pinned host memory lets the copy engine read the expert plane
        // directly; PF_Q4_PIN_SRC=0 restores the staging path for the A/B.
        static const bool pin_src = si::env::i32("PF_Q4_PIN_SRC", 1) != 0;
        // Byte-neutral Q5_1 -> 128-value panel repack of the down plane.  The
        // pinned host source is the only place the bytes exist before the H2D,
        // so the pack replaces that memcpy in place; it needs the pinned source
        // (the staging path copies straight from the mmap) and must be off
        // while PF_Q4_CPU_MISS reads the raw plane.  PF_Q4_Q5SB=0 keeps the
        // mmap bytes and the old kernel (the A/B in one binary).  Default OFF:
        // the repack is byte-neutral and bit-identical, but it does not move the
        // kernel's rate (see docs/design/18-qwen4exp.md §9.1), so it stays an
        // opt-in experiment rather than paying its startup cost by default.
        static const bool q5sb_on = si::env::i32("PF_Q4_Q5SB", 0) != 0;
        static const int q5sb_cmiss = si::env::i32("PF_Q4_CPU_MISS", 0);
        const bool q5sb_ok = q5sb_on && pin_src && q5sb_cmiss == 0;
        int q5sb_layers = 0;
        size_t q5sb_bytes = 0;
        double q5sb_s = 0.0;
        if (q5sb_on && !q5sb_ok) {
            si::logf("[q4] q5_1 down repack: disabled (needs PF_Q4_PIN_SRC=1 and PF_Q4_CPU_MISS=0)\n");
        }
        size_t pin_bytes = 0;
        int pin_layers = 0;
        // PF_Q4_PREAD (default on) reads each expert plane straight from its
        // shard fd into the pinned source, split over a few workers; =0 restores
        // the serial std::memcpy from the mmap for the A/B.  The typical plane is
        // 0.5-0.6 GiB, so a single reader leaves most of the disk queue idle.
        static const bool pread_on = si::env::i32("PF_Q4_PREAD", 1) != 0;
        static const int pread_w = std::max(1, std::min(16, si::env::i32("PF_Q4_PREAD_WORKERS", 8)));
        double pin_read_s = 0.0;
        auto pin_read = [&](void * dst, const void * src, size_t n) {
            const auto t0 = std::chrono::steady_clock::now();
            bool done = false;
            if (pread_on) {
                int fd = -1;
                off_t off = 0;
                if (gguf_shard_range(m.gguf, src, n, fd, off)) {
                    done = parallel_pread(fd, off, dst, n, pread_w);
                }
            }
            if (!done) {
                std::memcpy(dst, src, n);
            }
            pin_read_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        };
        sycl::queue & pin_q = q;
        const char * hln = si::env::str("PF_Q4_HOT_LAYERS");
        const int hn = hln ? std::max(0, atoi(hln)) : 1 << 30;
        const char * hon = si::env::str("PF_Q4_HOT_ONLY");
        const int honly = hon ? atoi(hon) : -1;
        for (int il = 0; il < hp.n_layer && nbank < hn; il++) {
            if (honly >= 0 && il != honly) {
                continue;
            }
            const int dev = multi_dev ? layer_dev_[(size_t)il] : 0;
            if (dev < 0 || dev >= nd || (multi_dev ? dev_kind_[(size_t)dev] : (cpu_mode ? 1 : 0)) == 1) {
                continue;
            }
            layer_t & L = m.layers[(size_t)il];
            if (!bankable(L)) {
                continue;
            }
            qwen4exp_state::q4_bank_t b;
            const int Rl = q4x_.R_cur_[(size_t)dev] > 0 ? q4x_.R_cur_[(size_t)dev] : R;
            b.r = Rl;
            const size_t gb = L.moe.gate_exps.plane_bytes, ub = L.moe.up_exps.plane_bytes,
                         db = L.moe.down_exps.plane_bytes;
            const bool is_u4 = (size_t)il < moe_u4_bank_.size() && moe_u4_bank_[(size_t)il];
            const bool stage_l = stage_layer(L, is_u4);
            const size_t pl2 = stage_l ? q4_fused_plane_bytes(L.moe.gate_exps.K, L.moe.gate_exps.N) : 0;
            // A u4-banked layer reads gate/up from the fused u4 bank (wptr); the
            // raw .g/.u slots here are a 1-element sentinel so the resident
            // guard accepts the layer and the down still uploads into .d.  A
            // staged-u4 layer allocates its fused u4 slot bank in .g and a
            // sentinel .u, and packs raw gate+up into .g on each upload.
            b.g = dev_alloc_on(dev, is_u4 ? 256 : (stage_l ? (size_t)Rl * pl2 : (size_t)Rl * gb));
            b.u = dev_alloc_on(dev, is_u4 ? 256 : (stage_l ? 256 : (size_t)Rl * ub));
            b.d = dev_alloc_on(dev, (size_t)Rl * db + 256);
            b.sm = (int32_t *)dev_alloc_on(dev, (size_t)E * sizeof(int32_t));
            b.sm2 = (int32_t *)dev_alloc_on(dev, (size_t)E * sizeof(int32_t));
            if (!b.g || !b.u || !b.d || !b.sm || !b.sm2) {
                throw std::runtime_error("qwen4exp: hot expert bank allocation failed (lower --moe-vram-mb)");
            }
            b.sg = gb;
            b.su = ub;
            b.sd = db;
            // A u4-banked layer's gate/up are the fused u4 bank (wptr); its raw
            // .g/.u here are only sentinels so the "whole layer resident" guard
            // passes and the down still uploads into .d.  The gate/up upload
            // sites below skip it (b.u4), and no VRAM is spent on raw gate/up.
            if (is_u4) {
                b.u4 = true;
                b.cb4 = (moe_u4_bank_[(size_t)il] == 2);
                b.sg = 0;
                b.su = 0;
            } else if (stage_l) {
                // .g is a [Rl] fused u4 gate+up slot bank; .u is a sentinel.
                b.u4_slots = true;
                b.cb4 = (L.moe.gate_exps.type == 23);
                b.sg = pl2;
                b.su = 0;
            }
            std::vector<int32_t> mh((size_t)E, -1);
            dev_queue(dev).memcpy(b.sm, mh.data(), mh.size() * sizeof(int32_t));
            dev_queue(dev).memcpy(b.sm2, mh.data(), mh.size() * sizeof(int32_t));
            if (pin_src) {
                b.hg = sycl::malloc_host((size_t)E * gb, pin_q);
                b.hu = sycl::malloc_host((size_t)E * ub, pin_q);
                b.hd = sycl::malloc_host((size_t)E * db, pin_q);
                if (b.hg && b.hu && b.hd) {
                    pin_read(b.hg, L.moe.gate_exps.data, (size_t)E * gb);
                    pin_read(b.hu, L.moe.up_exps.data, (size_t)E * ub);
                    if (q5sb_ok && L.moe.down_exps.type == 7 && (L.moe.down_exps.K % 128) == 0) {
                        // The panel repack reads and writes overlapping rows, so
                        // it needs the raw plane first (it is opt-in and off).
                        std::memcpy(b.hd, L.moe.down_exps.data, (size_t)E * db);
                        const auto t0 = std::chrono::steady_clock::now();
                        q5_1_sb_pack(L.moe.down_exps.data, L.moe.down_exps.K, L.moe.down_exps.N, E, b.hd);
                        q5sb_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        b.q5sb = true;
                        q5sb_layers++;
                        q5sb_bytes += (size_t)E * db;
                    } else {
                        pin_read(b.hd, L.moe.down_exps.data, (size_t)E * db);
                    }
                    q4x_.q4_pin_src_.push_back({b.hg, dev});
                    q4x_.q4_pin_src_.push_back({b.hu, dev});
                    q4x_.q4_pin_src_.push_back({b.hd, dev});
                    pin_bytes += (size_t)E * (gb + ub + db);
                    pin_layers++;
                } else {
                    if (b.hg) sycl::free(b.hg, pin_q);
                    if (b.hu) sycl::free(b.hu, pin_q);
                    if (b.hd) sycl::free(b.hd, pin_q);
                    b.hg = b.hu = b.hd = nullptr;
                    si::logf("[q4] pinned expert source: allocation failed at layer %d; using staging\n", il);
                }
            }
            q4x_.q4_bank_layer_[(size_t)il] = b;
            total += is_u4 ? (size_t)Rl * db : (stage_l ? (size_t)Rl * (pl2 + db) : (size_t)Rl * (gb + ub + db));
            nbank++;
        }
        q4x_.q4_hot_ = true;
        q4x_.q4_hot_ready_ = true;
        q4x_.q4_hot_r_ = R;
        q4x_.q4_sm_host_.assign((size_t)hp.n_layer * (size_t)E, -1);
        // [layer][R_l], with R_l from that layer's device (0 for a layer with
        // no bank, which never indexes these).
        q4x_.q4_r_off_.assign((size_t)hp.n_layer + 1, 0);
        for (int il = 0; il < hp.n_layer; il++) {
            const int rl = q4x_.q4_bank_layer_[(size_t)il].g ? q4x_.q4_bank_layer_[(size_t)il].r : 0;
            q4x_.q4_r_off_[(size_t)il + 1] = q4x_.q4_r_off_[(size_t)il] + (size_t)rl;
        }
        q4x_.q4_lru_age_.assign(q4x_.q4_r_off_.back(), 0);
        q4x_.q4_lru_heat_.assign(q4x_.q4_r_off_.back(), 0.f);
        // FULL RESIDENCY.  A layer whose slot count reaches the expert count can
        // hold every expert, so make its resident set STATIC and dense: upload
        // expert e into slot e once and mark the layer full.  Prefill then never
        // re-slots an expert it already holds - without this a 512-token chunk
        // selects all 256 experts, the two-pass schedule re-uploads them every
        // batch, and a prefill does ~7 GiB of PCIe copies (measured
        // enq 2.4 s + dma 1.4 s) for experts it could keep.  Decode likewise
        // reads the identity map with no per-layer ids D2H / host select.
        int nfull = 0;
        if (si::env::i32("PF_Q4_FULLRES", mp_ && mp_->policy.full_residency_slotmap ? 1 : 0) != 0) {
            q4x_.q4_full_.assign((size_t)hp.n_layer, 0);
            for (int il = 0; il < hp.n_layer; il++) {
                qwen4exp_state::q4_bank_t & b = q4x_.q4_bank_layer_[(size_t)il];
                // A staged-u4 layer packs into its slot bank on demand; it must
                // not take the static raw identity upload below (which copies
                // raw gate/up at the u4 slot stride).  Keep it on the pack path.
                if (!b.g || b.r < E || b.u4_slots) {
                    continue;
                }
                const layer_t & L = m.layers[(size_t)il];
                const int dev = multi_dev ? layer_dev_[(size_t)il] : 0;
                sycl::queue & qd = dev_queue(dev);
                const bool pin = b.hg && b.hu && b.hd;
                const char * gsrc = pin ? (const char *)b.hg : (const char *)L.moe.gate_exps.data;
                const char * usrc = pin ? (const char *)b.hu : (const char *)L.moe.up_exps.data;
                const char * dsrc = pin ? (const char *)b.hd : (const char *)L.moe.down_exps.data;
                int32_t * row = &q4x_.q4_sm_host_[(size_t)il * (size_t)E];
                for (int e = 0; e < E; e++) {
                    row[(size_t)e] = e;
                    q4_upload(dev, (char *)b.g + (size_t)e * b.sg, gsrc + (size_t)e * b.sg, b.sg, pin);
                    q4_upload(dev, (char *)b.u + (size_t)e * b.su, usrc + (size_t)e * b.su, b.su, pin);
                    q4_upload(dev, (char *)b.d + (size_t)e * b.sd, dsrc + (size_t)e * b.sd, b.sd, pin);
                }
                qd.memcpy(b.sm, row, (size_t)E * sizeof(int32_t)).wait();
                q4x_.q4_full_[(size_t)il] = 1;
                nfull++;
            }
            if (nfull) {
                q4x_.q4_cal_done_ = true;
                si::logf("[q4] full-residency bank: %d/%d layer(s) hold all %d experts (static identity map)\n",
                        nfull, hp.n_layer, E);
            }
        }
        si::logf("[q4] hot expert bank: %d slots/layer, %d layers, %.1f GiB (calibrating on first prefill)\n", R,
                nbank, (double)total / (1024.0 * 1024.0 * 1024.0));
        {
            int nstage = 0;
            for (int il = 0; il < hp.n_layer; il++) {
                if (q4x_.q4_bank_layer_[(size_t)il].u4_slots) {
                    nstage++;
                }
            }
            if (nstage) {
                si::logf("[q4] staged u4 gate/up: %d layer(s), packed on upload (PF_Q4_U4_STAGE)\n", nstage);
            }
        }
        if (pin_src) {
            const double gbps = pin_read_s > 0.0 ? (double)pin_bytes / 1e9 / pin_read_s : 0.0;
            si::logf(
                    "[q4] pinned expert source: %d layers, %.1f GiB in %.1f s (%.2f GB/s, %s, %d workers)\n", pin_layers,
                    (double)pin_bytes / (1024.0 * 1024.0 * 1024.0), pin_read_s, gbps, pread_on ? "pread" : "memcpy",
                    pread_on ? pread_w : 1);
        }
        if (q5sb_layers > 0) {
            si::logf("[q4] q5_1 down repack: %d layers, %.1f GiB in %.2f s\n", q5sb_layers,
                    (double)q5sb_bytes / (1024.0 * 1024.0 * 1024.0), q5sb_s);
        }
        size_t max_plane = 0;
        for (int il = 0; il < hp.n_layer; il++) {
            const qwen4exp_state::q4_bank_t & b = q4x_.q4_bank_layer_[(size_t)il];
            if (!b.g) {
                continue;
            }
            max_plane = std::max(max_plane, std::max(b.sg, std::max(b.su, b.sd)));
        }
        q4_upload_init(nd, max_plane);
        const char * sf = si::env::str("PF_Q4_SM_LOAD");
        if (sf) {
            FILE * f = fopen(sf, "rb");
            if (f) {
                q4x_.q4_sm_host_.resize((size_t)hp.n_layer * (size_t)E);
                const size_t n = fread(q4x_.q4_sm_host_.data(), sizeof(int32_t), q4x_.q4_sm_host_.size(), f);
                fclose(f);
                if (n == q4x_.q4_sm_host_.size()) {
                    for (int il = 0; il < hp.n_layer; il++) {
                        qwen4exp_state::q4_bank_t & b = q4x_.q4_bank_layer_[(size_t)il];
                        if (!b.g) {
                            continue;
                        }
                        const layer_t & L = m.layers[(size_t)il];
                        int32_t * row = &q4x_.q4_sm_host_[(size_t)il * (size_t)E];
                        const int dev = multi_dev ? layer_dev_[(size_t)il] : 0;
                        sycl::queue & qd = dev_queue(dev);
                        const bool pin = b.hg && b.hu && b.hd;
                        const char * gsrc = pin ? (const char *)b.hg : (const char *)L.moe.gate_exps.data;
                        const char * usrc = pin ? (const char *)b.hu : (const char *)L.moe.up_exps.data;
                        const char * dsrc = pin ? (const char *)b.hd : (const char *)L.moe.down_exps.data;
                        // A saved map may have been written at a larger R (the
                        // slot count is per device now, and --moe-vram-mb is a
                        // runtime knob).  Clamp the map itself to -1, not just
                        // the plane copies: an out-of-range entry left in b.sm
                        // would make the forward treat a never-uploaded slot as
                        // resident and index past this layer's b.r slots.
                        const int rmax = b.r > 0 ? b.r : R;
                        for (int e = 0; e < E; e++) {
                            const int i = row[(size_t)e];
                            if (i < 0 || i >= rmax) {
                                row[(size_t)e] = -1;
                                continue;
                            }
                            if (b.u4_slots) {
                                q4_upload_u4(dev, (char *)b.g + (size_t)i * b.sg,
                                             gsrc + (size_t)e * L.moe.gate_exps.plane_bytes,
                                             usrc + (size_t)e * L.moe.up_exps.plane_bytes, L.moe.gate_exps.type,
                                             (int)m.hp.n_embd, (int)m.hp.n_ff_exp, b.cb4, false);
                            } else if (!b.u4) {
                                q4_upload(dev, (char *)b.g + (size_t)i * b.sg,
                                          gsrc + (size_t)e * L.moe.gate_exps.plane_bytes, b.sg, pin);
                                q4_upload(dev, (char *)b.u + (size_t)i * b.su,
                                          usrc + (size_t)e * L.moe.up_exps.plane_bytes, b.su, pin);
                            }
                            q4_upload(dev, (char *)b.d + (size_t)i * b.sd,
                                      dsrc + (size_t)e * L.moe.down_exps.plane_bytes, b.sd, pin);
                        }
                        // Upload the validated map, not the raw file row.
                        qd.memcpy(b.sm, row, (size_t)E * sizeof(int32_t));
                    }
                    q4x_.q4_hot_ready_ = true;
                    q4x_.q4_cal_done_ = true; // a static slot map is authoritative
                    si::logf("[q4] hot bank: slot map loaded from %s (static calibration)\n", sf);
                } else {
                    si::logf("[q4] slot map %s is short (%zu/%zu); ignored\n", sf, n, q4x_.q4_sm_host_.size());
                }
            } else {
                si::logf("[q4] slot map %s not readable\n", sf);
            }
        }
        const char * cf = si::env::str("PF_Q4_CAL_LOAD");
        if (cf) {
            FILE * f = fopen(cf, "rb");
            if (!f) {
                si::logf("[q4] calibration file %s not readable; will calibrate on the first prefill\n", cf);
            } else {
                q4x_.q4_cal_.resize((size_t)hp.n_layer * (size_t)E);
                const size_t n = fread(q4x_.q4_cal_.data(), sizeof(uint32_t), q4x_.q4_cal_.size(), f);
                fclose(f);
                if (n == q4x_.q4_cal_.size()) {
                    q4x_.q4_cal_pairs_ = 1;
                    q4_hot_calibrate();
                } else {
                    si::logf("[q4] calibration file %s is short (%zu/%zu); ignored\n", cf, n, q4x_.q4_cal_.size());
                    q4x_.q4_cal_.clear();
                }
            }
        }
        return;
    }
    if (si::env::flag("PF_Q4_BANK_TYPES")) {
        for (int il = 0; il < hp.n_layer; il++) {
            const int dev = multi_dev ? layer_dev_[(size_t)il] : 0;
            if (dev < 0 || dev >= nd || (multi_dev ? dev_kind_[(size_t)dev] : cpu_mode) == 1) {
                continue;
            }
            const layer_t & L = m.layers[(size_t)il];
            si::logf("[q4bank] cand il=%d dev=%d g=%u u=%u d=%u\n", il, dev, L.moe.gate_exps.type,
                    L.moe.up_exps.type, L.moe.down_exps.type);
        }
        return;
    }
    int nd_gpu = 0;
    for (int d = 0; d < nd; d++) {
        if ((multi_dev ? dev_kind_[(size_t)d] : (cpu_mode ? 1 : 0)) == 0) {
            nd_gpu++;
        }
    }
    if (nd_gpu == 0) {
        return;
    }
    const size_t per_dev = budget / (size_t)nd_gpu;
    std::vector<size_t> used((size_t)nd, 0);
    std::vector<int32_t *> sm((size_t)nd, nullptr);
    int nbank = 0;
    size_t total = 0;
    const char * bm = si::env::str("PF_Q4_BANK_MAX");
    const int bmax = bm ? std::max(0, atoi(bm)) : 1 << 30;
    const char * bs = si::env::str("PF_Q4_BANK_SKIP");
    const int bskip = bs ? std::max(0, atoi(bs)) : 0;
    for (int il = 0; il < hp.n_layer && nbank < bmax; il++) {
        if (il < bskip) {
            continue;
        }
        const int dev = multi_dev ? layer_dev_[(size_t)il] : 0;
        if (dev < 0 || dev >= nd || (multi_dev ? dev_kind_[(size_t)dev] : cpu_mode) == 1) {
            continue;
        }
        layer_t & L = m.layers[(size_t)il];
        // The GPU Q5_K gate/up (layer 2) and Q8_0 down (layers 4, 30) are not
        // output-validated; leave those layers on the host path.
        if (L.moe.gate_exps.type != 12 || L.moe.up_exps.type != 12 || L.moe.down_exps.type != 7) {
            continue;
        }
        const size_t bg = (size_t)L.moe.gate_exps.E * L.moe.gate_exps.plane_bytes;
        const size_t bu = (size_t)L.moe.up_exps.E * L.moe.up_exps.plane_bytes;
        const size_t bd = (size_t)L.moe.down_exps.E * L.moe.down_exps.plane_bytes;
        const size_t need = bg + bu + bd;
        if (used[(size_t)dev] + need > per_dev) {
            continue;
        }
        if (!sm[(size_t)dev]) {
            int32_t * mdev = (int32_t *)dev_alloc_on(dev, (size_t)L.moe.gate_exps.E * sizeof(int32_t));
            std::vector<int32_t> mh((size_t)L.moe.gate_exps.E);
            for (int e = 0; e < L.moe.gate_exps.E; e++) {
                mh[(size_t)e] = e;
            }
            dev_queue(dev).memcpy(mdev, mh.data(), mh.size() * sizeof(int32_t));
            sm[(size_t)dev] = mdev;
        }
        qwen4exp_state::q4_bank_t b;
        b.g = dev_alloc_on(dev, bg);
        b.u = dev_alloc_on(dev, bu);
        b.d = dev_alloc_on(dev, bd + 256);
        if (!b.g || !b.u || !b.d) {
            throw std::runtime_error("qwen4exp: VRAM expert bank allocation failed (lower --moe-vram-mb)");
        }
        b.sg = L.moe.gate_exps.plane_bytes;
        b.su = L.moe.up_exps.plane_bytes;
        b.sd = L.moe.down_exps.plane_bytes;
        b.sm = sm[(size_t)dev];
        sycl::queue & qd = dev_queue(dev);
        qd.memcpy(b.g, L.moe.gate_exps.data, bg);
        qd.memcpy(b.u, L.moe.up_exps.data, bu);
        qd.memcpy(b.d, L.moe.down_exps.data, bd);
        q4x_.q4_bank_layer_[(size_t)il] = b;
        if (si::env::flag("PF_Q4_BANKCHK")) {
            auto chk = [&](const char * nm, void * dp, const void * sp, size_t bytes) {
                std::vector<uint8_t> got(256), want(256);
                const size_t off = std::min(bytes > 256 ? bytes - 256 : 0, (size_t)5 * 4096);
                qd.memcpy(got.data(), (const char *)dp + off, 256).wait();
                memcpy(want.data(), (const char *)sp + off, 256);
                int bad = 0;
                for (int i = 0; i < 256; i++) {
                    bad += got[(size_t)i] != want[(size_t)i];
                }
                si::logf("[q4bank] il=%d %s dev=%p host=%p bad=%d\n", il, nm, dp, sp, bad);
            };
            si::logf("[q4bank] il=%d g=%p u=%p d=%p types g=%u u=%u d=%u\n", il, b.g, b.u, b.d,
                    L.moe.gate_exps.type, L.moe.up_exps.type, L.moe.down_exps.type);
            chk("g", b.g, L.moe.gate_exps.data, bg);
            chk("u", b.u, L.moe.up_exps.data, bu);
            // A repacked layer's device down plane is the panel layout, not the
            // mmap's raw Q5_1 blocks; this bank path does not repack today, so
            // b.hd is null and the mmap is the source, but keep the comparison
            // honest if that changes.
            chk("d", b.d, b.q5sb ? (const void *)b.hd : (const void *)L.moe.down_exps.data, bd);
        }
        used[(size_t)dev] += need;
        total += need;
        nbank++;
    }
    if (nbank) {
        si::logf("[q4] VRAM expert bank: %d of %d layers (%.1f MiB total, %zu MiB/device budget)\n", nbank,
                hp.n_layer, (double)total / (1024.0 * 1024.0), per_dev / (1024ull * 1024ull));
    }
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
}

void engine::q4_pc_clear(int st) {
    if (st < 0) {
        return;
    }
    if ((size_t)st < q4x_.q4_pc_ple_.size()) {
        q4x_.q4_pc_ple_[(size_t)st].valid = false;
    }
    if ((size_t)st < q4x_.q4_pc_qsa_.size()) {
        q4x_.q4_pc_qsa_[(size_t)st].valid = false;
    }
}

size_t engine::q4_pc_extra_floats(int depth_blocks) const {
    if (!hc_fwd()) {
        return 0;
    }
    const hparams & hp = m.hp;
    size_t n = 0;
    if (q4x_.q4_ple_hist_) {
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
    if ((int)s.pool.size() < attn_layers()) {
        s.pool.resize((size_t)attn_layers());
        s.ring.resize((size_t)attn_layers());
    }
    if (a >= (int)s.pool.size()) {
        return;
    }
    s.pool[(size_t)a].assign(pool, pool + (size_t)std::max(n_pool, 0) * (size_t)id);
    s.ring[(size_t)a].assign(ring, ring + (size_t)kp * (size_t)id);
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
        }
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
            std::memcpy(sp->ring.data(), s.ring[(size_t)a].data(), (size_t)kp * (size_t)id * sizeof(float));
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
    // The main K/V needs no restore: the host attention reads the restored
    // paged blocks and the device attention gathers from them.  Only the
    // selector's pool/ring above is host state.
}

void engine::q4_prefill_common(const std::vector<int> & toks, int slot, int n, int start, const mm_prompt * mm,
                               prefill_watch * watch) {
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
    auto pc_capture = [&](int cpos, int cn, bool aligned) {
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
        pc_capture_begin(slot, toks, cpos, cpos, cn, /*single_boundary=*/true);
    };
    auto pc_commit_chunk = [&](int done_abs) {
        if (!pc_enabled || slot < 0 || slot >= state_slots_ || !pc_slot_[slot].tracking) {
            return;
        }
        const int need_blocks = (done_abs + kBlockSize - 1) / kBlockSize;
        std::vector<int> blocks((size_t)std::max(need_blocks, 1));
        for (int i = 0; i < need_blocks; i++) {
            blocks[(size_t)i] = h_tables[(size_t)slot * (size_t)max_blocks + (size_t)i];
        }
        pc_commit(slot, toks, blocks, done_abs);
    };
    int done = 0;
    if (watch) {
        watch->total.store(start + n, std::memory_order_relaxed);
        watch->done.store(start, std::memory_order_relaxed);
    }
    si::prefill_progress pfp(n, si::env::i32("PF_PF_PROGRESS", 1) != 0);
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
            pc_capture(start + done, full, ((start + done) % CH) == 0);
            const bool last = (done + full == n);
            q4_forward(2, full, last);
            inf->pc_active = 0;
            done += full;
            pc_commit_chunk(start + done);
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
            pc_capture(start + done, rem, ((start + done) % CH) == 0);
            q4_forward(1, rem, true);
            inf->pc_active = 0;
            done += rem;
            pc_commit_chunk(start + done);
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

void engine::q4_prefill_mm(const mm_prompt & p, int slot) {
    // A host-built prompt (mm_build_prompt / mm_build_prompt_audio) carries its
    // rows in `embd`; upload them once, exactly as generate_impl does for the
    // generic path.  A device-built prompt already points at d_img_embd.
    if (!p.d_embd && !p.embd.empty()) {
        q.memcpy(d_img_embd, p.embd.data(), p.embd.size() * sizeof(float)).wait();
    }
    q4_prefill_common(p.tokens, slot, (int)p.tokens.size(), 0, &p);
}

void engine::q4_hot_calibrate() {
    const int E = m.hp.n_expert;
    if (q4x_.q4_hot_r_ <= 0 || q4x_.q4_cal_.empty()) {
        return;
    }
    // One-shot: the bank is a cache of the first prefill's frequency set and
    // the LRU owns it from the first decode step on.  Re-running this would
    // shuffle every slot (one upload per moved expert) for no new information.
    q4x_.q4_cal_done_ = true;
    size_t bytes = 0;
    int layers = 0;
    size_t copied = 0;
    std::vector<int> order((size_t)E);
    for (int il = 0; il < m.hp.n_layer; il++) {
        qwen4exp_state::q4_bank_t & b = q4x_.q4_bank_layer_[(size_t)il];
        if (!b.g) {
            continue;
        }
        const int R = b.r > 0 ? b.r : q4x_.q4_hot_r_;
        const layer_t & L = m.layers[(size_t)il];
        const uint32_t * c = &q4x_.q4_cal_[(size_t)il * (size_t)E];
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int bb) {
            if (c[a] != c[bb]) {
                return c[a] > c[bb];
            }
            return a < bb;
        });
        std::vector<int32_t> sm((size_t)E, -1);
        for (int i = 0; i < R; i++) {
            sm[(size_t)order[(size_t)i]] = i;
        }
        const int dev = multi_dev ? layer_dev_[(size_t)il] : 0;
        sycl::queue & qd = dev_queue(dev);
        // Read the H2D source from the pinned mirror when it exists: the GGUF
        // mmap is pageable (a blocking copy) and its expert pages may have
        // been dropped after the prefill, while the mirror is the same bytes
        // already resident for the LRU uploads.
        const bool pin = b.hg && b.hu && b.hd;
        const char * gsrc = pin ? (const char *)b.hg : (const char *)L.moe.gate_exps.data;
        const char * usrc = pin ? (const char *)b.hu : (const char *)L.moe.up_exps.data;
        const char * dsrc = pin ? (const char *)b.hd : (const char *)L.moe.down_exps.data;
        qd.memcpy(b.sm, sm.data(), (size_t)E * sizeof(int32_t));
        int32_t * old = &q4x_.q4_sm_host_[(size_t)il * (size_t)E];
        const size_t rgb = L.moe.gate_exps.plane_bytes, rub = L.moe.up_exps.plane_bytes,
                     rdb = L.moe.down_exps.plane_bytes;
        for (int i = 0; i < R; i++) {
            const int e = order[(size_t)i];
            if (old[(size_t)e] == i) {
                continue; // already in this slot from the previous calibration
            }
            if (b.u4_slots) {
                q4_upload_u4(dev, (char *)b.g + (size_t)i * b.sg, gsrc + (size_t)e * rgb, usrc + (size_t)e * rub,
                             L.moe.gate_exps.type, (int)m.hp.n_embd, (int)m.hp.n_ff_exp, b.cb4, false);
            } else if (!b.u4) {
                qd.memcpy((char *)b.g + (size_t)i * b.sg, gsrc + (size_t)e * rgb, b.sg);
                qd.memcpy((char *)b.u + (size_t)i * b.su, usrc + (size_t)e * rub, b.su);
            }
            qd.memcpy((char *)b.d + (size_t)i * b.sd, dsrc + (size_t)e * rdb, b.sd);
            copied++;
        }
        std::memcpy(old, sm.data(), (size_t)E * sizeof(int32_t));
        bytes += (size_t)R * (b.sg + b.su + b.sd);
        layers++;
    }
    q4x_.q4_hot_ready_ = true;
    const size_t pairs = q4x_.q4_cal_pairs_;
    std::fill(q4x_.q4_cal_.begin(), q4x_.q4_cal_.end(), 0);
    q4x_.q4_cal_pairs_ = 0;
    si::logf("[q4] hot calibration: %d..%d slots/layer on %d layers, %zu experts copied, %.1f GiB, %zu pairs\n",
            q4x_.q4_hot_r_, q4x_.q4_hot_r_ == 0 ? 0 : q4x_.R_cur_.empty() ? 0 : q4x_.R_cur_[0], layers, copied,
            (double)bytes / (1024.0 * 1024.0 * 1024.0), pairs);
    const char * sf = si::env::str("PF_Q4_SM_SAVE");
    if (sf) {
        FILE * f = fopen(sf, "wb");
        if (f) {
            fwrite(q4x_.q4_sm_host_.data(), sizeof(int32_t), q4x_.q4_sm_host_.size(), f);
            fclose(f);
            si::logf("[q4] hot calibration: slot map saved to %s\n", sf);
        }
    }
}

void engine::q4_forward(int mode, int n_tok, bool with_head) {
    kv_scope kv_scope_(kv_k_, kv_v_);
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
            d_info->pc_row_slot[t] = t;
        }
    }
    const step_info * inf = d_info;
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
    const bool cap_embed = !cap || cap_ph->embed;
    const int il_begin = cap ? cap_ph->l0 : 0;
    const int il_end = cap ? cap_ph->l1 : hp.n_layer;
    auto is_cpu = [&](int d) { return multi ? (dev_kind_[(size_t)d] == 1) : cpu_mode; };
    auto DQ = [&](int d) -> sycl::queue & { return dev_queue(d); };
    auto BE = [&](int d) -> compute_backend & { return multi ? *backends_[(size_t)d] : *be; };
    auto buf = [&](int d) -> qwen4exp_state::q4_bufs & { return q4x_.q4b_[(size_t)d]; };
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

    // Segment-descriptor ring.  Each GEMV call writes its descriptor into a
    // pinned host slot and enqueues the 184-byte H2D copy on the same in-order
    // queue as the kernel that reads it, so the host never waits for the copy.
    // The cursor is persistent across forwards: a slot is reused only after a
    // full ring (4096 calls, ~17 decode tokens), and the queue is drained
    // before that reuse.  Resetting the cursor per forward is what once
    // overwrote a descriptor while its kernel was still reading it (the
    // prefill-chunk crash); the ring is sized so a forward never wraps.
    //
    // PF_Q4_GEMVSEG=0 keeps the blocking copy for A/B.  Measured on the
    // qwen4exp all-GPU decode (64-token request, 3 pairs, byte-identical):
    // 122.5 -> 120.9 ms/token.  The old copy's 19.9 ms/token of wait was
    // mostly device work still queued in front of it (the wait *is* the
    // pipeline), so what this removes is the per-call launch/wake-up gap,
    // not the 19.9 ms.
    static const int gs_on = si::env::i32("PF_Q4_GEMVSEG", 1);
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
    const bool dense_dnnl_dec =
            si::env::i32("PF_Q4_DNNL_DEC", (mp_ && mp_->rep.dnnl_int8) ? 1 : 0) != 0;

    auto gemv = [&](int d, const wt & w, const float * x, int xs, float * out, int os, int tb_use, int nb_use) {
        if (!w.data || abl_nogemv) {
            return;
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
                act_view av = DN->quantize(x, nullptr, xs, 0, n_tok, w.K, /*do_split=*/true);
                static int dbg = 0;
                if (!av.valid() && si::env::flag("PF_Q4_DEC_NATIVE_DEBUG") && dbg++ < 5) {
                    si::logf("[decnat] K=%d N=%d av=invalid\n", w.K, w.N);
                }
                if (av.valid()) {
                    for (const void * key : keys) {
                        const bool w4 = DN->gemm_w4(av, key, nullptr, 1.0f, n_tok, w.K, out, os);
                        const bool i8 = !w4 && DN->gemm(av, key, nullptr, 1.0f, n_tok, w.K, out, os);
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
                    act_view v = DD->quantize(x, nullptr, xs, 0, n_tok, w.K, false);
                    if (v.valid() && DD->gemm(v, key, nullptr, 1.0f, n_tok, w.K, out, os)) {
                        return;
                    }
                }
            }
        }
        if (mode != 0 && nb_use > 0 && !is_cpu(d) && (w.K % 256) == 0 && w.N >= 8 &&
            (!q2_0_prefill || w.type != 42)) {
            dnnl_gemm * D = dnnl_for(d);
            // q4exp keeps the raw device copy as well as the oneDNN conversion,
            // so wkey() resolves to the device pointer while the conversion was
            // keyed by the host pointer.  Address the oneDNN table by the host
            // pointer explicitly.
            const void * key = w.data;
            if (D && D->has_weight(key)) {
                act_view v = D->quantize(x, nullptr, xs, 0, n_tok, w.K, false);
                if (v.valid() && D->gemm(v, key, nullptr, 1.0f, n_tok, w.K, out, os)) {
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
            if (gs_on) {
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
        const bool dec_dnnl = (mode == 0) && !is_cpu(d) && dense_dnnl_dec && DM;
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
                    if (!mv.valid() || mv_k != w.K) {
                        mv = DM->quantize(x, nullptr, xs, 0, n_tok, w.K, false);
                        mv_k = w.K;
                    }
                    if (mv.valid() && DM->gemm(mv, kh, nullptr, 1.0f, n_tok, w.K, it[i].out, it[i].os)) {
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
        } else if (gs_on) {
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
    static const bool qsatime = si::env::flag("PF_QSA_TIME");
    // PF_Q4_STEP_TIME: split the decode wall into host submission (from the
    // forward entry to the last enqueue, before the QSA-flush wait and the final
    // drain) and total.  A graph can only recover the submission half, so this
    // decides whether capture is worth it for a given shape.
    static const bool steptime = si::env::flag("PF_Q4_STEP_TIME");
    const double t_step0 = steptime ? now_ms() : 0.0;
    double t_submit = 0.0;
    const double t_start = (q4time || q4seg) ? now_ms() : 0.0;
    // Wall clock of the whole forward, printed with PF_QSA_TIME.  The `[q4]`
    // line above is emitted before the LM head and the deferred QSA flush, so
    // its moe+rest sum is not a token time when the QSA update is deferred;
    // this one is taken after the final synchronise.
    const double t_wall0 = qsatime ? now_ms() : 0.0;
    double t_qsa = 0.0;
    q4x_.qsa.copy_ms = q4x_.qsa.gemv_ms = q4x_.qsa.upd_ms = q4x_.qsa.sel_ms = q4x_.qsa.attn_ms = 0.0;
    q4x_.qsa.rows = q4x_.qsa.nsel = 0;
    // PF_Q4_UPSTAT: the upload split for this forward (host copy into the
    // staging ring, device-copy enqueues, ring-slot waits, bytes).
    const bool upstat = si::env::flag("PF_Q4_UPSTAT");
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

    auto hc_mix = [&](int d, const hc_wt & H, float *& inject, hc_ph & ph) {
        qwen4exp_state::q4_bufs & b = buf(d);
        double t0 = ph0(d);
        if (is_cpu(d)) {
            cpu_q4_hc_norm(b.res, H.norm, b.xn, nullptr, n_tok, n_embd, hc, hp.rms_eps);
        } else {
            sycl::event e = q4_hc_norm_launch(DQ(d), b.res, wf32(d, H.norm), b.xn, n_tok, n_embd, hc, hp.rms_eps);
            if (hctime) {
                hc_evs.emplace_back(0, e);
            }
        }
        ph1(d, t0, ph.norm, ph.rest);
        dbg_stats("hc_norm", d, b.xn, (size_t)n_tok * hc_dim, hc);
        t0 = ph0(d);
        gemv(d, H.down, b.xn, hc_dim, b.lo, q4_hp(hp).hc_low_rank, tb, nblocks);
        ph1(d, t0, ph.lo, ph.rest);
        dbg_stats("hc_lo_pre", d, b.lo, (size_t)n_tok * q4_hp(hp).hc_low_rank, 0);
        t0 = ph0(d);
        if (is_cpu(d)) {
            cpu_q4_silu_scaled(b.lo, n_tok * q4_hp(hp).hc_low_rank, inv_hc);
        } else {
            sycl::event e = q4_silu_scale_launch(DQ(d), b.lo, n_tok * q4_hp(hp).hc_low_rank, inv_hc);
            if (hctime) {
                hc_evs.emplace_back(1, e);
            }
        }
        ph1(d, t0, ph.silu, ph.rest);
        // K = hc_low_rank (256 here, 320 in the 104 GiB file) is not always a
        // 256 multiple, and the HC up is a dense 256->8192 matmul run twice a
        // layer.  A prefill chunk (M = hundreds of tokens) must use the shared
        // oneDNN int8 GEMM (the weight is in that store via visit_dense_wts), so
        // route M>1 through gemv(); the single-token decode keeps the warp-per-
        // column Q8_0 kernel (`q4_up_gemv_launch`), which is the faster shape at
        // M=1.  The old direct call ran the decode kernel at prefill M and cost
        // ~0.8 s of a 512-token prefill.
        t0 = ph0(d);
        if (is_cpu(d)) {
            cpu_q4_up_gemv(H.up.data, H.up.type, b.lo, q4_hp(hp).hc_low_rank, b.gate, hc_dim, n_tok, q4_hp(hp).hc_low_rank, hc_dim);
        } else if (q4_hp(hp).hc_low_rank % 256 == 0 && hc_up_in_store(d, H.up)) {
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
        static const bool hcfuse = si::env::i32("PF_Q4_HCFUSE", 1) != 0;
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
            sycl::event e = q4_hc_inject_mix_launch(DQ(d), wptr(d, H.inject.data), H.inject.type, b.xn, hc_dim, b.inj,
                                                    hc, H.inject.K, H.inject.N, b.xn, b.gate, b.mixed, n_tok,
                                                    n_embd, hc);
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
        inject = b.inj;
    };
    auto hc_combine = [&](int d, const float * inject, hc_ph & ph) {
        qwen4exp_state::q4_bufs & b = buf(d);
        const double t0 = ph0(d);
        if (is_cpu(d)) {
            cpu_q4_hc_combine(b.res, b.block, inject, nullptr, n_tok, n_embd, hc);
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
        BE(d0).embed(wptr(d0, m.tok_embd.data), m.tok_embd.type, inf, b.mixed, n_embd, m.tok_embd_row_bytes);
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
    auto shared_gemms = [&](int d, const layer_t & L, int ntok, float * mixed, moe_act & A,
                            std::vector<sh_ev> * evs) -> bool {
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
        const bool plain = !D->has_weight_w4(L.ffn_gate.data) && !D->has_weight_k5(L.ffn_gate.data)
                           && !D->has_weight_cb4(L.ffn_gate.data) && !D->has_weight_w4(L.ffn_up.data)
                           && !D->has_weight_k5(L.ffn_up.data) && !D->has_weight_cb4(L.ffn_up.data)
                           && !D->has_weight_w4(L.ffn_down.data) && !D->has_weight_k5(L.ffn_down.data)
                           && !D->has_weight_cb4(L.ffn_down.data);
        if (shfuse && ntok == 1 && plain && !si::env::flag("PF_I8_NOGEMV")) {
            const void * k2[2] = {L.ffn_gate.data, L.ffn_up.data};
            const int n2[2] = {hp.n_ff, hp.n_ff};
            const float * o2[2] = {A.sh, A.sh + hp.n_ff};
            const float * r2[2] = {nullptr, nullptr};
            const float a2[2] = {1.0f, 1.0f};
            if (D->gemm_i8_quant_group(mixed, nullptr, k2, n2, o2, r2, a2, 2, n_embd)) {
                const void * k1[1] = {L.ffn_down.data};
                const int n1[1] = {n_embd};
                const float * o1[1] = {A.shout};
                const float * r1[1] = {nullptr};
                const float a1[1] = {1.0f};
                ok = D->gemm_i8_quant_group(A.sh, A.sh + hp.n_ff, k1, n1, o1, r1, a1, 1, hp.n_ff);
            }
            // A failed fused call may have written A.sh; the unfused path
            // below rewrites it from scratch, so falling through is safe.
        }
        if (!ok) {
            act_view v = D->quantize(mixed, nullptr, n_embd, 0, ntok, n_embd, false);
            ok = v.valid() && D->gemm(v, L.ffn_gate.data, nullptr, 1.0f, ntok, n_embd, A.sh, 2 * hp.n_ff)
                 && D->gemm(v, L.ffn_up.data, nullptr, 1.0f, ntok, n_embd, A.sh + hp.n_ff, 2 * hp.n_ff);
            if (ok) {
                act_view vd =
                    D->quantize(A.sh, A.sh + hp.n_ff, 2 * hp.n_ff, 2 * hp.n_ff, ntok, hp.n_ff, false);
                ok = vd.valid()
                     && D->gemm(vd, L.ffn_down.data, nullptr, 1.0f, ntok, hp.n_ff, A.shout, n_embd);
            }
        }
        if (evs) {
            evs->push_back({d, 0, ev_a, DQ(d).ext_oneapi_submit_barrier()});
        }
        return ok;
    };

    // In a recorded phase the layer loop is one contiguous device run, so
    // start `cur_dev` at that run's device and the in-loop handoff never fires
    // (the replay path performs it between graphs).
    int cur_dev = (cap && il_begin < hp.n_layer) ? (multi ? layer_dev_[(size_t)il_begin] : 0) : d0;
    int attn_idx = 0;
    static bool warned_qsa = false;
    for (int il = il_begin; il < il_end; il++) {
        q4_il = il;
        const layer_t & L = m.layers[(size_t)il];
        const int dev = multi ? layer_dev_[(size_t)il] : 0;
        if (dev != cur_dev) {
            const double tx0 = ph0(dev);
            to_host(cur_dev, q4x_.q4_host_res_, buf(cur_dev).res, (size_t)n_tok * hc_dim * sizeof(float));
            from_host(dev, buf(dev).res, q4x_.q4_host_res_, (size_t)n_tok * hc_dim * sizeof(float));
            cur_dev = dev;
            ph1(dev, tx0, t_xc, true);
        }
        qwen4exp_state::q4_bufs & b = buf(dev);
        seg_mark(0, dev); // handoff/embedding since the previous layer's end

        // ---- PLE: host gather + projections + gate + conv -----------------
        if (il == q4_hp(hp).ple_layer && q4_layer(L).ple.ok() && !si::env::flag("PF_Q4_NOPLE")) {
            const double tp0 = ph0(dev);
            // PF_Q4_PLEFAULT: page-fault cost of the 16-row gather, split out of
            // the host PLE time.  A major fault here means the 26.8 GiB table is
            // not in page cache (it is NOT part of q4_prefault's ranges).
            static const bool plef = si::env::flag("PF_Q4_PLEFAULT");
            const double pl_wall0 = plef ? now_ms() : 0.0;
            struct rusage ple_ru0, ple_ru1;
            const size_t ple_h0 = q4x_.engram_hits_, ple_m0 = q4x_.engram_misses_;
            if (plef) {
                getrusage(RUSAGE_SELF, &ple_ru0);
            }
            double pl_g0 = 0.0;
            // The 16-gram gather is host work; a recorded phase skips it and
            // the per-step prologue fills q4_ple_emb_ before the replay.
            if (!cap) {
                q4_ple_gather(dev, n_tok, mode);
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
            const bool ple_dev = !is_cpu(dev) && !abl_nogemv &&
                                 (mode == 0 ? (plegpu && n_tok == 1) : (plegpu_pf && n_tok > 1));
            sycl::event plev[3];
            if (ple_dev) {
                if (plegpu_t) {
                    plev[0] = DQ(dev).ext_oneapi_submit_barrier();
                }
                gemv(dev, q4_layer(L).ple.key, q4x_.q4_ple_emb_, n_embd, q4x_.q4_ple_key_, hc_dim, tb, nblocks);
                if (plegpu_t) {
                    plev[1] = DQ(dev).ext_oneapi_submit_barrier();
                }
                gemv(dev, q4_layer(L).ple.value, q4x_.q4_ple_emb_, n_embd, q4x_.q4_ple_val_, n_embd, tb, nblocks);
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
            static const bool ple_adev_on =
                    si::env::i32("PF_Q4_PLE_DEV", mp_ && mp_->policy.ple_device ? 1 : 0) != 0;
            // The verify uses the host PLE path: the device chunk kernel's
            // per-token window for a k+1 row differs from a single-token decode
            // at row 0, which showed up as a QKV/conv difference at the layers
            // after PLE.  The host path is the validated one and the verify is
            // only k+1 tokens.
            // Host PLE for the verify: it reproduced the plain decode exactly
            // over 16 tokens (the device chunk kernel diverged a token later,
            // at a near tie).  Cost is the same (the batched forward dominates).
            const bool ple_adev = ple_adev_on && !is_cpu(dev) && (!inf->pc_active || inf->mtp_dt)
                                  && !q4x_.q4_verify_on_;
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
            const float * wyk = nullptr, *wyq = nullptr, *wyc = nullptr, *wcv = nullptr;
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
                q4_ple_gate_launch(DQ(dev), q4x_.q4_ple_key_, b.res, wyk, wyq, q4x_.q4_ple_gate_, nullptr, n_tok,
                                   n_embd, hc, hp.rms_eps);
            } else {
                cpu_q4_ple_gate(q4x_.q4_ple_key_, q4x_.q4_host_res_, q4_layer(L).ple.norm_key,
                                q4_layer(L).ple.norm_query, q4x_.q4_ple_gate_, nullptr, n_tok, n_embd, hc, hp.rms_eps);
            }
            const double pl_ga = plef ? now_ms() : 0.0;
            dbg_stats("ple_gate", dev, q4x_.q4_ple_gate_, (size_t)n_tok * hc, 0);
            std::vector<int32_t> slots((size_t)n_tok), poss((size_t)n_tok);
            for (int i = 0; i < n_tok; i++) {
                slots[(size_t)i] = slot_of(i);
                poss[(size_t)i] = pos_of(i);
            }
            // A recorded phase cannot pass a stack vector to a kernel it will
            // replay, so the conv reads these persistent arrays instead (the
            // per-step prologue refreshes them on the replay path).
            int32_t * cslots = cap ? q4x_.ple_slots_.data() : slots.data();
            int32_t * cposs = cap ? q4x_.ple_poss_.data() : poss.data();
            if (cap) {
                for (int i = 0; i < n_tok; i++) {
                    cslots[i] = slots[(size_t)i];
                    cposs[i] = poss[(size_t)i];
                }
            }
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
                const int slot0 = slots[0];
                ple_hist_before.assign(q4x_.q4_ple_hist_ + (size_t)slot0 * hr * hcd,
                                       q4x_.q4_ple_hist_ + (size_t)(slot0 + 1) * hr * hcd);
                ple_nhist_before = q4x_.q4_ple_nhist_[slot0];
                ple_prev_before.assign(q4x_.q4_ple_prev_ + (size_t)slot0 * 8,
                                       q4x_.q4_ple_prev_ + (size_t)slot0 * 8 + (q4_hp(hp).ple_ngram - 1));
            }
            if (ple_adev) {
                const int hr = (q4_hp(hp).ple_conv - 1) * q4_hp(hp).ple_ngram;
                std::vector<int32_t> base_pos((size_t)n_tok, 0);
                for (int i = 0; i < n_tok; i++) {
                    int g = 0;
                    for (int jj = 0; jj < i; jj++) {
                        if (slots[(size_t)jj] == slots[(size_t)i]) {
                            g++;
                        }
                    }
                    base_pos[(size_t)i] = poss[(size_t)i] - g;
                }
                int32_t * cbase = cap ? q4x_.ple_basepos_.data() : base_pos.data();
                if (cap) {
                    for (int i = 0; i < n_tok; i++) {
                        cbase[i] = base_pos[(size_t)i];
                    }
                }
                q4_ple_gated_norm_launch(DQ(dev), q4x_.q4_ple_val_, q4x_.q4_ple_gate_, wyc,
                                         q4x_.q4_ple_a_, q4x_.q4_ple_b_, nullptr, n_tok, n_embd, hc, hp.rms_eps);
                q4_ple_conv_residual_launch(DQ(dev), q4x_.q4_ple_a_, q4x_.q4_ple_b_, wcv, b.res,
                                            q4x_.q4_ple_hist_, q4x_.q4_ple_nhist_, nullptr, cslots, cposs,
                                            cbase, n_tok, n_embd, hc, q4_hp(hp).ple_ngram, q4_hp(hp).ple_conv, hr);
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
                    const int slot = slots[(size_t)i];
                    int end = i;
                    while (end < n_tok && slots[(size_t)end] == slot) {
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
                                 nullptr, slots.data(), poss.data(), n_tok, n_embd, hc, q4_hp(hp).ple_ngram,
                                 q4_hp(hp).ple_conv, hp.rms_eps);
            }
            if (ple_pc) {
                q4_pc_ple_store(*inf, slots[0], poss[0], n_tok, inf->tokens, ple_hist_before.data(),
                                ple_nhist_before, ple_prev_before.data(), q4x_.q4_ple_b_);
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
                        q4x_.engram_hits_ - ple_h0, q4x_.engram_misses_ - ple_m0, idx_ms, pl_g1 - pl_g0, pl_g2 - pl_k1, d2h,
                        gate_ms, apply_ms, h2d, pl_e - pl_c2, pl_e - pl_wall0);
            }
        }

        dbg_stats("res_in", dev, b.res, (size_t)n_tok * hc_dim, hc);
        // ---- token mixer ---------------------------------------------------
        float * inj1 = nullptr;
        hc_mix(dev, q4_layer(L).hc_attn, inj1, ph_ha);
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
            double ph_t = ph0(dev);
            if (mode == 0) {
                // Decode: one dispatch per weight type instead of one per
                // tensor (bit-exact; see gemv_many).  wqkv/wgate are Q8_0 and
                // ssm_beta/ssm_alpha are F32, so this group is the mixed-type
                // case gemv_many dispatches per segment (one launch when the
                // fused Q8_0+F32 kernel is bit-identical).  The prefill keeps
                // the per-tensor calls because its oneDNN fast path is per
                // tensor.
                gemv_item gq[4] = {{&L.wqkv, QKV, hp.qkv_dim()},
                                   {&L.wgate, Z, hp.d_inner},
                                   {&L.ssm_beta, BETA, hp.dt_rank},
                                   {&L.ssm_alpha, ALPHA, hp.dt_rank}};
                gemv_many(dev, gq, 4, b.mixed, n_embd, tb, nblocks);
            } else {
                gemv(dev, L.wqkv, b.mixed, n_embd, QKV, hp.qkv_dim(), tb, nblocks);
                gemv(dev, L.wgate, b.mixed, n_embd, Z, hp.d_inner, tb, nblocks);
                gemv(dev, L.ssm_beta, b.mixed, n_embd, BETA, hp.dt_rank, tb, nblocks);
                gemv(dev, L.ssm_alpha, b.mixed, n_embd, ALPHA, hp.dt_rank, tb, nblocks);
            }
            ph1(dev, ph_t, t_gg, true);
            dbg_stats("qkv", dev, QKV, (size_t)n_tok * hp.qkv_dim(), 0);
            dbg_stats("z", dev, Z, (size_t)n_tok * hp.d_inner, 0);
            const int gi = m.gdn_layer_index[(size_t)il];
            const int gl = multi ? layer_gdn_local_[(size_t)il] : gi;
            const size_t conv_per = (size_t)(hp.conv_k - 1) * hp.qkv_dim();
            const size_t gdn_per = (size_t)hp.dt_rank * hp.d_state * hp.d_state;
            float * cs = (multi ? as_[(size_t)dev].conv_state : d_conv_state) + (size_t)gl * state_slots_ * conv_per;
            float * gs = (multi ? as_[(size_t)dev].gdn_state : d_gdn_state) + (size_t)gl * state_slots_ * gdn_per;
            // MTP verify: keep this layer's raw conv taps for the k+1 rows so a
            // partial accept can rebuild the 3-token conv window exactly.
            if (q4x_.q4_verify_on_ && (int)dev < (int)q4x_.q4_verify_qsave_.size()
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
                snap.cap_floats = (int64_t)q4x_.q4_verify_n_ * snap.stride + (int64_t)perv;
            } else if (pc_enabled && d_pc_states) {
                snap.base = d_pc_states;
                snap.stride = (int64_t)pc_state_floats;
                snap.layer_off = (int64_t)gi * ((int64_t)gdn_per + (int64_t)conv_per);
                snap.gdn_per = (int32_t)gdn_per;
                snap.conv_per = (int32_t)conv_per;
                snap.cap_floats = (int64_t)pc_max_states * (int64_t)pc_state_floats;
            }
            ph_t = ph0(dev);
            if (mode == 2) {
                const int NCH = (n_tok + kMaxT - 1) / kMaxT;
                be.conv_l2(QKV, cs, wf32(dev, L.ssm_conv1d), CONVOUT, inf, hp.qkv_dim(), hp.conv_k, hp.d_state,
                           hp.n_group, hp.rms_eps, NCH, kMaxT, 0, kMaxT, true);
                be.conv_state_update(QKV, cs, inf, hp.qkv_dim(), hp.conv_k, NCH, 0, kMaxT, kMaxT, true, snap);
                be.gdn(CONVOUT, ALPHA, wf32(dev, L.ssm_dt), wf32(dev, L.ssm_a), BETA, gs, ATTNPRE, inf, hp.d_state,
                       hp.n_group, hp.dt_rank, hp.qkv_dim(), 1.0f / std::sqrt((float)hp.d_state), state_slots_, 1, 0,
                       n_tok, n_tok, snap);
            } else if (!abl_nomix) {
                const int nrows = inf->n_rows;
                const int nreal_call = (mode == 1) ? n_tok : 1;
                be.conv_l2(QKV, cs, wf32(dev, L.ssm_conv1d), CONVOUT, inf, hp.qkv_dim(), hp.conv_k, hp.d_state,
                           hp.n_group, hp.rms_eps, nrows, nreal_call, 0, -1, false);
                be.conv_state_update(QKV, cs, inf, hp.qkv_dim(), hp.conv_k, nrows, 0, -1, nreal_call, false, snap);
                be.gdn(CONVOUT, ALPHA, wf32(dev, L.ssm_dt), wf32(dev, L.ssm_a), BETA, gs, ATTNPRE, inf, hp.d_state,
                       hp.n_group, hp.dt_rank, hp.qkv_dim(), 1.0f / std::sqrt((float)hp.d_state), state_slots_, nrows,
                       0, -1, nreal_call, snap);
            }
            ph1(dev, ph_t, t_gc, true);
            dbg_stats("conv_out", dev, CONVOUT, (size_t)n_tok * hp.qkv_dim(), 0);
            dbg_stats("attn_pre_gdn", dev, ATTNPRE, (size_t)n_tok * hp.d_inner, 0);
            ph_t = ph0(dev);
            be.gated_norm(ATTNPRE, Z, wf32(dev, L.ssm_norm), ATTMERGED, inf, hp.dt_rank, hp.d_state, hp.rms_eps,
                          inf->n_rows, mode == 2 ? kMaxT : ((mode == 1) ? n_tok : 1), 0, true);
            ph1(dev, ph_t, t_gn, true);
            dbg_stats("gdn_normed", dev, ATTMERGED, (size_t)n_tok * hp.d_inner, 0);
            ph_t = ph0(dev);
            gemv(dev, L.ssm_out, ATTMERGED, hp.d_inner, b.block, n_embd, tb, nblocks);
            ph1(dev, ph_t, t_go, true);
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
            if (mode == 0) {
                gemv_item ga[3] = {{&L.wq, QBUF, hp.n_head * 2 * hp.head_dim},
                                   {&L.wk, KBUF, hp.n_head_kv * hp.head_dim},
                                   {&L.wv, VBUF, hp.n_head_kv * hp.head_dim}};
                gemv_many(dev, ga, 3, b.mixed, n_embd, tb, nblocks);
            } else {
                gemv(dev, L.wq, b.mixed, n_embd, QBUF, hp.n_head * 2 * hp.head_dim, tb, nblocks);
                gemv(dev, L.wk, b.mixed, n_embd, KBUF, hp.n_head_kv * hp.head_dim, tb, nblocks);
                gemv(dev, L.wv, b.mixed, n_embd, VBUF, hp.n_head_kv * hp.head_dim, tb, nblocks);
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
            be.qk_norm_rope(QBUF, KBUF, VBUF, wf32(dev, L.q_norm), wf32(dev, L.k_norm), kp, vp, d_tables, inf,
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
            // One deterministic split count for BOTH decode and prefill, keyed
            // on the depth: floor 16 so a single-token decode fills the EUs
            // (n_head*nsp warps; nsp=1 left 16 warps on 512 EUs = 0.53 ms/layer,
            // the decode's largest non-expert cost), growing with depth and
            // capped at n_splits.  Decode and prefill agree at every length, so
            // test_decode_vs_prefill stays consistent.
            int max_nkv = 0;
            for (int r = 0; r < inf->n_rows; r++) {
                max_nkv = std::max(max_nkv, inf->pos[r] + nreal_call);
            }
            if (mode != 0 && max_nkv > q4_hp(hp).idx_top_k && !warned_qsa && q4_hp(hp).idx_kpool > 1) {
                warned_qsa = true;
                si::logf("[q4] WARNING: context %d exceeds the QSA budget %d; dense attention is used and the "
                         "result will diverge from the reference at this depth.\n", max_nkv, q4_hp(hp).idx_top_k);
            }
            const int nsp_occ = (mode == 0) ? si::env::i32("PF_Q4_ATTN_NSP_MIN", 16)
                                              : si::env::i32("PF_Q4_ATTN_NSP_PF", 1);
            int nsp = std::max(nsp_occ, (max_nkv + 511) / 512);
            nsp = std::min(std::max(nsp, 1), std::max(1, n_splits));
            float * part = (mode == 0) ? PARTD : PART;
            be.attn(QBUF, QBUF, kp, vp, part, d_tables, hp.n_head, hp.n_head_kv, hp.head_dim, nsp, inf, hp.attn_scale,
                    max_blocks, inf->n_rows, nreal_call, nullptr, -1, ksc, vsc);
            be.attn_combine(part, QBUF, ATTN_OUT, inf, hp.n_head, hp.head_dim, nsp, inf->n_rows, nreal_call);
            ph1(dev, ph_t, t_ac, true);
            dbg_stats("attn_gated", dev, ATTN_OUT, (size_t)n_tok * hp.n_head * hp.head_dim, 0);
            }
            ph_t = ph0(dev);
            gemv(dev, L.wo, ATTN_OUT, hp.n_head * hp.head_dim, b.block, n_embd, tb, nblocks);
            ph1(dev, ph_t, t_ao, true);
            if (const char * dp = si::env::str("PF_QSA_ATTN_DUMP")) {
                static const int dl = si::env::i32("PF_QSA_ATTN_LAYER", 0);
                if (n_tok == 1 && attn_idx == dl) {
                    std::vector<float> h((size_t)n_embd);
                    sycl::queue & qd = dev_queue(dev);
                    qd.memcpy(h.data(), b.block, h.size() * sizeof(float));
                    qd.wait();
                    char path[1024];
                    snprintf(path, sizeof(path), "%s.wo.%d.%d.bin", dp, attn_idx, inf->pos[0]);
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
        hc_combine(dev, inj1, ph_ha);
        seg_mark(4, dev); // HC combine (attention residual)
        dbg_stats("hc_combine1", dev, b.res, (size_t)n_tok * hc_dim, hc);

        // ---- FFN: routed bank + shared expert on the host ------------------
        const double tm0 = q4time ? now_ms() : 0.0;
        float * inj2 = nullptr;
        hc_mix(dev, q4_layer(L).hc_ffn, inj2, ph_hf);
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
            int32_t * ids_out = ids_host ? q4x_.q4_moe_ids_ : A.ids;
            const bool htt = si::env::flag("PF_Q4_HOT_TIME");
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
            std::vector<std::pair<int, int>> dpend;
            dpend.reserve((size_t)hp.n_expert_used);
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
            if (si::env::flag("PF_Q4_HOSTROUTER")) {
                to_host(dev, q4x_.q4_host_mix_, b.mixed, (size_t)n_tok * n_embd * sizeof(float));
                cpu_moe_route(q4x_.q4_host_mix_, n_embd, L.moe.gate_inp, L.moe.gate_inp_type, n_tok, n_embd, hp.n_expert, k,
                              q4x_.q4_moe_logits_, q4x_.q4_moe_ids_, q4x_.q4_moe_wts_, true);
                qd.memcpy(A.ids, q4x_.q4_moe_ids_, (size_t)np * sizeof(int32_t));
                qd.memcpy(A.wts, q4x_.q4_moe_wts_, (size_t)np * sizeof(float)).wait();
            } else {
                moe_router_launch(qd, wptr(dev, L.moe.gate_inp), L.moe.gate_inp_type, b.mixed, n_embd, n_tok, n_embd,
                                  hp.n_expert, k, A.logits, ids_out, A.wts);
            }
            seg_mark(6, dev); // router (softmax+top-k)
            if (q4rt) {
                const double ts = now_ms();
                qd.wait();
                const double t = now_ms();
                si::logf("[q4rt] il=%d router=%.3f sub=%.3f drain=%.3f", il, t - trt, ts - trt, t - ts);
                trt = t;
            }
            if (hist_on || (q4x_.q4_hot_ && mode != 0)) {
                if (!si::env::flag("PF_Q4_HOSTROUTER")) {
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
                    if (si::env::flag("PF_Q4_PF_ONEPASS")) {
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
            moe_csr_clear_launch(qd, A.off, A.cur, A.active, A.nact, hp.n_expert);
            moe_csr_count_launch(qd, ids_out, np, A.off);
            moe_csr_prefix_launch(qd, A.off, A.active, A.nact, hp.n_expert);
            moe_csr_scatter_launch(qd, ids_out, A.off, A.cur, A.pair, np);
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
            const bool dec = (mode == 0) || q4x_.q4_verify_on_;
            const bool grp_off = si::env::flag("PF_Q4_NOGRP") || si::env::flag("PF_Q4_NOGRP_DOWN");
            // The panel repack is a per-layer property (bank->q5sb); PF_Q4_Q5SB=0
            // selects the raw Q5_1 kernel for the A/B in the same binary.
            // Default off (see the startup gate): the repack does not pay for
            // itself on this shape.
            static const bool q5sb_kernel = si::env::i32("PF_Q4_Q5SB", 0) != 0;
            auto gate_up = [&](const int32_t *smap) {
                bool ok = false;
                const bool gu_time = si::env::flag("PF_Q4_GU_TIME");
                auto gu_t0 = std::chrono::steady_clock::now();
                if (si::env::flag("PF_Q4_DPAS_DBG")) {
                    si::logf("[dpas] gu il=%d dec=%d u4=%d cb4=%d slots=%d np=%d n_tok=%d\n", il, (int)dec,
                             (int)bank->u4, (int)bank->cb4, (int)bank->u4_slots, np, n_tok);
                }
                // u4-banked layer: gate/up come from the fused u4 bank, read by
                // the grouped u4 GEMM ~5x faster than the raw grouped dp4a at
                // this density (1.35 vs 7.0 ms/layer, 2048x512 Q4_K, 256
                // experts, measured).  The bank is at the layer's weight_maps_
                // slot; gate into A.h, up reads it back and writes silu*up in
                // place.  Decode uses the same GEMM (the path is size-agnostic).
                if (bank->u4) {
                    const uint8_t * ubank = (const uint8_t *)wptr(dev, L.moe.gate_exps.data);
                    const size_t gp = moe_u4_gplane_[(size_t)il];
                    if (ubank && gp) {
                        // The fused-GEMV decode path is measurably WRONG for this
                        // bank: with it the layer's accumulator is all zeros against
                        // the host reference (FFCMP cos 0.000 at il 5 and 20, cb4 and
                        // u4 alike) and the model repeats itself; the same grouped
                        // kernel that the prefill uses is 0.99998 and coherent, for
                        // ~9% more decode time (40 tokens: 2.12 s vs 1.95 s).  Keep
                        // the grouped kernel until the GEMV is fixed; =1 re-enables
                        // the GEMV for the A/B.
                        static const bool u4_decg = si::env::i32("PF_Q4_U4_DECG", 1) != 0;
                        if (dec && !u4_decg) {
                            // Decode: the M=1 fused GEMV (one launch over the
                            // [2N] bank) beats the BM=32-padded GEMM, then a
                            // silu combine.  A.id's per-pair expert id addresses
                            // the bank inside the kernel.
                            if (bank->cb4) {
                                moe_cb4_gemv_launch(qd, ubank, gp, nullptr, ids_out, np, A.xq, A.asa, A.xs, n_embd,
                                                    2 * hp.n_ff_exp, A.gu, 2 * hp.n_ff_exp, nullptr, k);
                            } else {
                                // Identity addressing: the fused u4 gate/up bank is one
                                // plane PER EXPERT (sized 2*pl*E), unlike the down plane,
                                // which goes through the hot bank's slot map.
                                moe_u4_gemv_launch(qd, ubank, gp, nullptr, ids_out, np, A.xq, A.asa, A.xs, n_embd,
                                                   2 * hp.n_ff_exp, A.gu, 2 * hp.n_ff_exp, nullptr, k);
                            }
                            moe_u4_silu_fused_launch(qd, A.gu, np, hp.n_ff_exp, A.h, hp.n_ff_exp);
                            ok = true;
                        } else {
                            static const bool dpas_on = si::env::flag("PF_Q4_DPAS");
                            if (si::env::flag("PF_Q4_DPAS_DBG") && bank->u4 && !dec) {
                                si::logf("[dpas] cond il=%d cb4=%d on=%d xq=%d asa=%d xs=%d h=%d\n", il,
                                         (int)bank->cb4, (int)dpas_on, A.xq != nullptr, A.asa != nullptr,
                                         A.xs != nullptr, A.h != nullptr);
                            }
                            static const bool dpas_cb4 = si::env::i32("PF_Q4_DPAS_CB4", 1) != 0;
                            if (dpas_on && !dec && (!bank->cb4 || dpas_cb4) && A.xq && A.asa && A.xs &&
                                A.h) {
                                // Xe2 XMX: int8 DPAS expert gate/up with Q4
                                // per-32-group dequant in the epilogue (moe_dpas.cpp).
                                // The launcher owns the CSR-order activation buffers
                                // and the padded gu buffer, and runs the silu scatter
                                // into A.h (pair-id rows).
                                int32_t nact_h = 0;
                                qd.wait();
                                qd.memcpy(&nact_h, A.nact, sizeof(int32_t));
                                std::vector<int32_t> actv((size_t)(nact_h > 0 ? nact_h : 0));
                                std::vector<int32_t> offv((size_t)hp.n_expert + 1, 0);
                                if (nact_h > 0) {
                                    qd.memcpy(actv.data(), A.active, (size_t)nact_h * sizeof(int32_t));
                                    qd.memcpy(offv.data(), A.off, ((size_t)hp.n_expert + 1) * sizeof(int32_t));
                                }
                                qd.wait();
                                bool dp_launched = false;
                                if (nact_h > 0) {
                                    if (!bank->cb4) {
                                        dp_launched = moe_dpas_gate_up_layer_launch(
                                            qd, ubank, gp, actv.data(), offv.data(), nact_h, A.pair, A.xq,
                                            A.asa, A.xs, A.h, hp.n_ff_exp, np + 512, n_embd, hp.n_ff_exp, np, k);
                                    } else {
                                        dp_launched = moe_dpas_gate_up_cb4_layer_launch(
                                            qd, ubank, gp, actv.data(), offv.data(), nact_h, A.pair, A.xq,
                                            A.asa, A.xs, A.h, hp.n_ff_exp, np + 512, n_embd, hp.n_ff_exp, np, k);
                                    }
                                }
                                if (dp_launched) {
                                    ok = true;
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
                            }
                            static const int xmx = si::env::i32("PF_Q4_XMX", 0);
                            if (si::env::flag("PF_Q4_XMX_DBG")) {
                                si::logf("[xmx] branch il=%d dec=%d cb4=%d xmx=%d\n", il, (int)dec, (int)bank->cb4,
                                         xmx);
                            }
                            if (xmx == 2 && !dec && !bank->cb4) {
                                // Reuse the engine's tested oneDNN u4 expert path
                                // (moe_gate_up_u4), feeding it forward's quantized
                                // input b.mixed via d_xnorm.
                                d_xnorm = (float *)b.mixed;
                                if (moe_gate_up_u4(dev, il, L.moe, n_tok, np, 2)) {
                                    ok = true;
                                }
                            }
                            dnnl_gemm *DX = (xmx == 1 && !dec && !bank->cb4 && A.gu && A.xq && A.asa && A.xs)
                                                ? dnnl_for(dev)
                                                : nullptr;
                            if (xmx == 3 && !dec && !bank->cb4 && A.gu && A.csr_xq && A.csr_asa && A.csr_xs &&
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
                                    std::vector<int32_t> offv((size_t)hp.n_expert + 1, 0);
                                    if (nact_h > 0) {
                                        qd.memcpy(actv.data(), A.active, (size_t)nact_h * sizeof(int32_t));
                                        qd.memcpy(offv.data(), A.off, ((size_t)hp.n_expert + 1) * sizeof(int32_t));
                                    }
                                    qd.wait();
                                    static const int xmx_tile3 = si::env::i32("PF_Q4_XMX_TILE", 0);
                                    const int Mt = xmx_tile3 > 0 ? xmx_tile3 : 32;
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
                                                    A.gu + (size_t)(p0 + c) * (size_t)(2 * hp.n_ff_exp),
                                                    2 * hp.n_ff_exp)) {
                                                all_ok = false;
                                                break;
                                            }
                                        }
                                    }
                                    if (all_ok) {
                                        moe_u4_silu_fused_launch(qd, A.gu, np, hp.n_ff_exp, A.h, hp.n_ff_exp);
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
                                std::vector<int32_t> offv((size_t)hp.n_expert + 1, 0);
                                if (nact_h > 0) {
                                    qd.memcpy(actv.data(), A.active, (size_t)nact_h * sizeof(int32_t));
                                    qd.memcpy(offv.data(), A.off, ((size_t)hp.n_expert + 1) * sizeof(int32_t));
                                }
                                qd.wait();
                                if (si::env::flag("PF_Q4_XMX_DBG")) {
                                    long sum = 0;
                                    for (int ia = 0; ia < nact_h; ia++) sum += offv[(size_t)actv[(size_t)ia] + 1] - offv[(size_t)actv[(size_t)ia]];
                                    si::logf("[xmx] il=%d dev=%d nact=%d np=%d sumpe=%ld\n", il, dev, nact_h, np, sum);
                                }
                                static const int xmx_tile = si::env::i32("PF_Q4_XMX_TILE", 0);
                                const int Mt = xmx_tile > 0 ? xmx_tile : 32;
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
                                                         2 * hp.n_ff_exp)) {
                                            all_ok = false;
                                            break;
                                        }
                                        moe_u4_silu_fused_scatter_launch(qd, A.gu, A.pair + (p0 + c), n,
                                                                         hp.n_ff_exp, A.h, hp.n_ff_exp);
                                        xmx_tiles++;
                                    }
                                }
                                if (all_ok) {
                                    ok = true;
                                }
                            }
                            if (ok) {
                                // handled by the oneDNN XMX loop above
                            } else if (bank->cb4) {
                                ok = moe_grp_cb4_launch(qd, ubank, gp, A.off, A.pair, A.active, A.nact, n_act, A.xq,
                                                        A.asa, A.xs, A.h, hp.n_ff_exp, n_embd, hp.n_ff_exp, k, nullptr);
                                if (ok) {
                                    ok = moe_grp_cb4_launch(qd, ubank, gp, A.off, A.pair, A.active, A.nact, n_act,
                                                            A.xq, A.asa, A.xs, A.h, hp.n_ff_exp, n_embd, hp.n_ff_exp,
                                                            k, A.h, 1);
                                }
                            } else {
                                ok = moe_grp_u4_launch(qd, ubank, gp, A.off, A.pair, A.active, A.nact, n_act, A.xq,
                                                       A.asa, A.xs, A.h, hp.n_ff_exp, n_embd, hp.n_ff_exp, k, nullptr);
                                if (ok) {
                                    ok = moe_grp_u4_launch(qd, ubank, gp, A.off, A.pair, A.active, A.nact, n_act,
                                                           A.xq, A.asa, A.xs, A.h, hp.n_ff_exp, n_embd, hp.n_ff_exp,
                                                           k, A.h, 1);
                                }
                            }
                        }
                    }
                } else if (bank->u4_slots) {
                    // On-demand u4 slot bank: same fused layout as the
                    // full-resident bank, but addressed by the LRU slot map
                    // (`smap`) instead of the expert id.
                    const uint8_t * ub = (const uint8_t *)bank->g;
                    const size_t gp = bank->sg;
                    if (ub && gp) {
                        if (dec) {
                            if (bank->cb4) {
                                moe_cb4_gemv_launch(qd, ub, gp, smap, A.ids, np, A.xq, A.asa, A.xs, n_embd,
                                                    2 * hp.n_ff_exp, A.gu, 2 * hp.n_ff_exp, nullptr, k);
                            } else {
                                moe_u4_gemv_launch(qd, ub, gp, smap, ids_out, np, A.xq, A.asa, A.xs, n_embd,
                                                   2 * hp.n_ff_exp, A.gu, 2 * hp.n_ff_exp, nullptr, k);
                            }
                            moe_u4_silu_fused_launch(qd, A.gu, np, hp.n_ff_exp, A.h, hp.n_ff_exp);
                            ok = true;
                        } else {
                            if (bank->cb4) {
                                ok = moe_grp_cb4_launch(qd, ub, gp, A.off, A.pair, A.active, A.nact, n_act, A.xq,
                                                        A.asa, A.xs, A.h, hp.n_ff_exp, n_embd, hp.n_ff_exp, k, nullptr,
                                                        0, false, smap);
                                if (ok) {
                                    ok = moe_grp_cb4_launch(qd, ub, gp, A.off, A.pair, A.active, A.nact, n_act,
                                                            A.xq, A.asa, A.xs, A.h, hp.n_ff_exp, n_embd, hp.n_ff_exp,
                                                            k, A.h, 1, false, smap);
                                }
                            } else {
                                ok = moe_grp_u4_launch(qd, ub, gp, A.off, A.pair, A.active, A.nact, n_act, A.xq,
                                                       A.asa, A.xs, A.h, hp.n_ff_exp, n_embd, hp.n_ff_exp, k, nullptr,
                                                       0, false, smap);
                                if (ok) {
                                    ok = moe_grp_u4_launch(qd, ub, gp, A.off, A.pair, A.active, A.nact, n_act,
                                                           A.xq, A.asa, A.xs, A.h, hp.n_ff_exp, n_embd, hp.n_ff_exp,
                                                           k, A.h, 1, false, smap);
                                }
                            }
                        }
                    }
                }
                // Q5_K gate/up: the tiled BM-row GEMM reads the raw Q5_K plane
                // directly (no repack, no extra VRAM) and is ~23% faster than
                // the raw grouped dp4a.  Prefill only (the tiled kernel is a
                // mode-2 shape); decode keeps the grouped kernel.
                if (!ok && !dec && L.moe.gate_exps.type == 13 && L.moe.up_exps.type == 13 &&
                    si::env::flag("PF_Q4_DPAS") && si::env::i32("PF_Q4_DPAS_GUQ5", 0) != 0 && A.xq &&
                    A.asa && A.h) {
                    ok = moe_dpas_gate_up_q5_layer_launch(qd, bank->g, bank->sg, bank->u, bank->su, smap,
                                                          A.off, A.pair, A.active, A.nact, n_act, A.xq, A.asa,
                                                          A.h, hp.n_ff_exp, hp.n_embd, hp.n_ff_exp, np, k);
                }
                if (!ok && !dec && L.moe.gate_exps.type == 13 && L.moe.up_exps.type == 13 &&
                    moe_tiled_supported(hp.n_embd, hp.n_ff_exp, 13)) {
                    static const bool tiled_gu = si::env::i32("PF_MOE_TILED_GU", 1) != 0;
                    if (tiled_gu && moe_tiled_gemm_launch(qd, bank->g, bank->sg, smap, A.off, A.pair, A.active,
                                                          A.nact, n_act, A.xq, A.asa, A.h, hp.n_ff_exp, n_embd,
                                                          hp.n_ff_exp, k, 13, nullptr, np)) {
                        ok = moe_tiled_gemm_launch(qd, bank->u, bank->su, smap, A.off, A.pair, A.active, A.nact,
                                                   n_act, A.xq, A.asa, A.h, hp.n_ff_exp, n_embd, hp.n_ff_exp, k, 13,
                                                   A.h, np);
                    }
                }
                if (!ok && !si::env::flag("PF_Q4_NOGRP") && !si::env::flag("PF_Q4_NOGRP_UP")) {
                    ok = moe_grp_gate_up_launch(qd, bank->g, bank->u, smap, bank->sg, bank->su, A.off, A.pair,
                                                A.active, A.nact, n_act, hp.n_expert, np, A.xq, A.asa, A.xs, A.h,
                                                hp.n_ff_exp, n_embd, hp.n_ff_exp, k, L.moe.gate_exps.type,
                                                L.moe.up_exps.type, dec);
                }
                if (!ok) {
                    moe_gate_up_launch(qd, bank->g, bank->u, smap, bank->sg, bank->su, A.off, A.pair, A.active,
                                       A.nact, n_act, b.mixed, n_embd, A.h, hp.n_ff_exp, n_embd, hp.n_ff_exp, k,
                                       L.moe.gate_exps.type, L.moe.up_exps.type);
                }
                if (gu_time) {
                    qd.wait();
                    const double ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - gu_t0)
                                          .count();
                    si::logf("[gu] il=%d dec=%d ms=%.2f u4=%d cb4=%d ok=%d\n", il, (int)dec, ms,
                             (int)bank->u4, (int)bank->cb4, (int)ok);
                }
            };
            auto quant_h = [&]() {
                moe_actq_launch(qd, A.h, hp.n_ff_exp, np, hp.n_ff_exp, A.xq, A.asa, A.xs);
            };
            auto down = [&](const int32_t *smap) {
                bool okd = false;
                if (L.moe.down_exps.type == 7 && !grp_off) {
                    // Q5_1 is one 32-value group per block, not a 256-value
                    // superblock, so `moe_grp_down_launch` declines the bank's
                    // K = n_ff_exp = 640 and the down used to fall through to
                    // the fp32-lane dequant kernel - the one projection of the
                    // bank that was not on dp4a.  `PF_Q4_NOGRP_DOWN=1` is the
                    // A/B back to that path.  A layer whose pinned source was
                    // repacked into the 128-value panel format takes the same
                    // kernel on that layout; the arithmetic is identical.
                    if (q5sb_kernel && bank->q5sb) {
                        moe_down_q5_1_sb_launch(qd, bank->d, smap, bank->sd, A.off, A.pair, A.active, A.nact, n_act,
                                                hp.n_expert, np, A.xq, A.asa, A.xs, A.acc, n_embd, n_embd,
                                                hp.n_ff_exp);
                    } else {
                        moe_down_q5_1_launch(qd, bank->d, smap, bank->sd, A.off, A.pair, A.active, A.nact, n_act,
                                             hp.n_expert, np, A.xq, A.asa, A.xs, A.acc, n_embd, n_embd,
                                             hp.n_ff_exp);
                    }
                    okd = true;
                } else if (L.moe.down_exps.type == 8 && !grp_off) {
                    // Q8_0's 34-byte block is one 32-value group, like Q5_1 but
                    // with signed weights and no minimum; this is the kernel
                    // that makes layers 4, 30, 46 and 47 bankable.
                    moe_down_q8_0_launch(qd, bank->d, smap, bank->sd, A.off, A.pair, A.active, A.nact, n_act,
                                         hp.n_expert, np, A.xq, A.asa, A.xs, A.acc, n_embd, n_embd, hp.n_ff_exp);
                    okd = true;
                } else if (!grp_off) {
                    // Tiled down for Q5_K/Q4_K (N=n_embd, K=n_ff_exp, top_k=0).
                    // The down is K=512 (2 superblocks) x N=2048 - the wide-N
                    // shape the tiled BM-row GEMM amortizes best.
                    static const bool dpas_dn = si::env::flag("PF_Q4_DPAS");
                    static const bool dpas_dn_on = si::env::i32("PF_Q4_DPAS_DN", 1) != 0;
                    if (dpas_dn && dpas_dn_on && !dec && A.xq && A.asa && A.acc) {
                        if (L.moe.down_exps.type == 14) {
                            okd = moe_dpas_down_q6_layer_launch(qd, bank->d, bank->sd, smap, A.off,
                                                                A.pair, A.active, A.nact, n_act, A.xq, A.asa,
                                                                A.acc, n_embd, hp.n_ff_exp, n_embd, np);
                        } else if (L.moe.down_exps.type == 13 &&
                                   si::env::i32("PF_Q4_DPAS_DNQ5", 1) != 0) {
                            okd = moe_dpas_down_q5_layer_launch(qd, bank->d, bank->sd, smap, A.off,
                                                                A.pair, A.active, A.nact, n_act, A.xq, A.asa,
                                                                A.acc, n_embd, hp.n_ff_exp, n_embd, np);
                        }
                    }
                    static const bool tiled_dn = si::env::i32("PF_Q4_TILED_DN", 1) != 0;
                    if (!okd && tiled_dn && !dec && (L.moe.down_exps.type == 12 || L.moe.down_exps.type == 13 ||
                                              L.moe.down_exps.type == 14) &&
                        moe_tiled_supported(hp.n_ff_exp, n_embd, L.moe.down_exps.type)) {
                        okd = moe_tiled_gemm_launch(qd, bank->d, bank->sd, smap, A.off, A.pair, A.active, A.nact,
                                                    n_act, A.xq, A.asa, A.acc, n_embd, hp.n_ff_exp, n_embd, 0,
                                                    L.moe.down_exps.type, nullptr, np);
                    }
                    if (!okd) {
                    okd = moe_grp_down_launch(qd, bank->d, smap, bank->sd, A.off, A.pair, A.active, A.nact, n_act,
                                              hp.n_expert, np, A.xq, A.asa, A.xs, A.acc, n_embd, n_embd, hp.n_ff_exp,
                                              L.moe.down_exps.type, dec);
                    }
                }
                if (!okd) {
                    moe_down_launch(qd, bank->d, smap, bank->sd, A.off, A.pair, A.active, A.nact, n_act, A.h,
                                    hp.n_ff_exp, A.acc, n_embd, n_embd, hp.n_ff_exp, L.moe.down_exps.type);
                }
            };
            // Set when the shared expert's GEMVs were submitted early
            // (PF_Q4_SHOVER).  Declared out here because the gate add that
            // consumes them runs after the routed chain.
            bool sh_pre = false;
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
                quant_x();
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
                if (shover && mode == 0 && n_tok == 1 && !si::env::flag("PF_Q4_NO_SHGPU") && !abl_nosh) {
                    sh_pre = shared_gemms(dev, L, n_tok, b.mixed, A, shtime ? &sh_evs : nullptr);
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
                if (!abl_noexp) {
                    gate_up(bank->sm);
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
                quant_h();
                if (q4x_.q4_hot_) {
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
                    down(bank->sm);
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
                    quant_x();
                    if (!abl_noexp) {
                        gate_up(smap);
                    }
                    quant_h();
                    if (!abl_noexp) {
                        down(smap);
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
            qd.memset(b.block, 0, (size_t)n_tok * n_embd * sizeof(float));
            const char * ffs = si::env::str("PF_Q4_FFCMP");
            if (ffs && atoi(ffs) == il) {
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
            if (!abl_noexp) {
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
            if (abl_nosh) {
                sh_gpu = true;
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
            } else if (!si::env::flag("PF_Q4_NO_SHGPU")
                       && shared_gemms(dev, L, n_tok, b.mixed, A, shtime ? &sh_evs : nullptr)) {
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
            seg_mark(12, dev); // shared expert (oneDNN M=1 + gate add)
            hc_combine(dev, inj2, ph_hf);
            seg_mark(13, dev); // HC combine (ffn residual)
            dbg_stats("l_last", dev, b.res, (size_t)n_tok * hc_dim, hc);
            continue;
        }
        if (is_cpu(dev)) {
            to_host(dev, q4x_.q4_host_mix_, b.mixed, (size_t)n_tok * n_embd * sizeof(float));
        } else {
            // The router and its weights live on the device already; running it
            // there avoids streaming 5 MB of router per layer from host RAM.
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
        if (L.moe.down_exps.type == 7 && si::env::flag("PF_Q4_DOWN_NATIVE")) {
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
            if (!si::env::flag("PF_Q4_NO_SHGPU")
                && shared_gemms(dev, L, n_tok, b.mixed, A, shtime ? &sh_evs : nullptr)) {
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
        hc_combine(dev, inj2, ph_hf);
        dbg_stats("l_last", dev, b.res, (size_t)n_tok * hc_dim, hc);
        if (q4time) {
            t_moe += now_ms() - tm0;
        }
    }

    q4x_.q4_hotchk_done_ = true;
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
    if (!with_head) {
        // A recorded phase must contain only the kernels to replay: the QSA
        // flush is host work and the drain would wait on recorded (not
        // executing) commands, so both are skipped here and run per step.
        if (!cap) {
            // Apply any deferred QSA update before the chunk's device work is
            // drained: the copies were enqueued inside the layer loop, so their
            // event waits return without waiting for the tail of the chunk.
            if (qsatime) {
                t_qsa += qsa_flush();
            } else {
                qsa_flush();
            }
            // A partial chunk returns while its kernels and seg-ring copies may
            // still be in flight; the next chunk reuses the host staging ring
            // and the same USM buffers.  Wait, or the driver sees an overwritten
            // copy source (and the second prefill chunk dies inside
            // urEnqueueUSMMemcpy).
            if (multi) {
                sync_all();
            } else {
                be_of(0).synchronize();
            }
        }
        print_qsa();
        return;
    }
    // ---- final hyper-connection mixer + LM head ---------------------------
    if (cur_dev != d0) {
        to_host(cur_dev, q4x_.q4_host_res_, buf(cur_dev).res, (size_t)n_tok * hc_dim * sizeof(float));
        from_host(d0, buf(d0).res, q4x_.q4_host_res_, (size_t)n_tok * hc_dim * sizeof(float));
    }
    qwen4exp_state::q4_bufs & b0 = buf(d0);
    const double thd0 = ph0(d0);
    const hc_wt & H = q4_model(m).hc_head;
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
    dbg_stats("result_norm", d0, b0.mixed, (size_t)n_tok * n_embd, 0);
    // PF_Q4_HEAD_TIME: device span of the LM-head call alone (a barrier pair on
    // device 0, read after the forward's sync).  The `head` line in
    // PF_Q4_SEGTIME is *not* head-only: it starts from device 0's last layer
    // barrier, so on a split map it also spans device 1's tail and the handoff.
    static const bool head_time = si::env::flag("PF_Q4_HEAD_TIME");
    sycl::event htime0, htime1;
    bool head_w4_done = false;
    if (mode != 0) {
        // a prefill (mode 1 tail or mode 2 rows) only needs the last token's
        // head; a decode (mode 0) needs one row per sequence below
        if (is_cpu(d0)) {
            std::memcpy(d_last_hidden, b0.mixed + (size_t)(n_tok - 1) * n_embd, (size_t)n_embd * sizeof(float));
        } else {
            // No .wait(): d_last_hidden is only read by the MTP draft head, and
            // the qwen4exp profile forbids MTP (no NextN block, and this walk
            // does not produce the per-token GDN/conv snapshots).  Waiting here
            // drained the in-order queue in front of the LM head on every token.
            DQ(d0).memcpy(d_last_hidden, b0.mixed + (size_t)(n_tok - 1) * n_embd, (size_t)n_embd * sizeof(float));
        }
        // The prefill head needs only the last row (M=1).  gemv(..., nb_use=0)
        // drops to the legacy fp32 gemv_group (65 ms); the oneDNN branch of
        // gemv() uses the global n_tok as M, which would be 512 here.  Call
        // the registered int8 store explicitly with M=1 (the same path the
        // decode head uses), falling back to gemv if unavailable.
        bool pre_head_done = false;
        if (!is_cpu(d0)) {
            dnnl_gemm * DD = dnnl_for(d0);
            const void * hkey = m.output.data;
            if (DD && DD->has_weight(hkey)) {
                act_view av = DD->quantize(b0.mixed + (size_t)(n_tok - 1) * n_embd, nullptr, n_embd, 0, 1,
                                           n_embd, false);
                if (av.valid() && DD->gemm(av, hkey, nullptr, 1.0f, 1, n_embd, d_logits, hp.n_vocab)) {
                    pre_head_done = true;
                }
            }
        }
        if (!pre_head_done) {
            gemv(d0, m.output, b0.mixed + (size_t)(n_tok - 1) * n_embd, n_embd, d_logits, hp.n_vocab, 1, 0);
        }
    } else {
        if (is_cpu(d0)) {
            std::memcpy(d_last_hidden, b0.mixed, (size_t)n_embd * sizeof(float));
        } else {
            DQ(d0).memcpy(d_last_hidden, b0.mixed, (size_t)n_embd * sizeof(float));
        }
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
    if (steptime) {
        t_submit = now_ms() - t_step0;
    }
    // A recorded head phase must contain only the kernels to replay: skip the
    // host QSA flush and the drain (both run in the per-step epilogue).
    if (!cap) {
        // The deferred QSA update's copies precede the head in the in-order
        // queue, so its event wait returns while the head still runs; the
        // indexer projection and the mirror update then overlap the head.
        if (qsatime) {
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
    }
    if (steptime && mode == 0) {
        si::logf("[q4step] n=%d submit=%.2f flush+drain=%.2f total=%.2f ms\n", n_tok, t_submit,
                now_ms() - t_step0 - t_submit, now_ms() - t_step0);
    }
    if (head_time && mode == 0 && !is_cpu(d0)) {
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
    if (q4seg && !q4seg_evs.empty()) {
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
    }
    print_qsa();
    if (hctime) {
        double hc_ms[4] = {0, 0, 0, 0};
        int hc_n[4] = {0, 0, 0, 0};
        for (auto & p : hc_evs) {
            hc_ms[p.first] +=
                (double)(p.second.get_profiling_info<sycl::info::event_profiling::command_end>()
                         - p.second.get_profiling_info<sycl::info::event_profiling::command_start>())
                / 1.0e6;
            hc_n[p.first]++;
        }
        si::logf("[q4hc] n=%d norm=%.3f(%d) silu=%.3f(%d) mix=%.3f(%d) comb=%.3f(%d) total=%.3f ms\n", n_tok,
                hc_ms[0], hc_n[0], hc_ms[1], hc_n[1], hc_ms[2], hc_n[2], hc_ms[3], hc_n[3],
                hc_ms[0] + hc_ms[1] + hc_ms[2] + hc_ms[3]);
    }
    if (q4phase) {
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
    }
}

// ---- qwen4exp decode command graph ----------------------------------------
//
// A decode step is ~900 kernel launches whose host code is almost entirely
// step-invariant (full-residency experts, a static slot map, no router-ids
// D2H).  Record one command graph per contiguous device run (split_md_phases)
// and replay them, with the residual handoff between graphs.  The two pieces
// of genuine per-step host state - the 16-gram PLE gather and the deferred QSA
// dense update - run in q4_dec_prologue/epilogue around the replays.

// The 16-gram gather used to be inline in the layer loop, but a replayed
// command graph cannot carry host work: the conv kernel is recorded reading
// q4_ple_emb_ by pointer, so the host refreshes it before each replay.
void engine::q4_ple_gather(int dev, int n_tok, int mode) {
    (void)dev;
    const hparams & hp = m.hp;
    const step_info * inf = d_info;
    const int n_embd = hp.n_embd;
    auto tok_of = [&](int i) { return inf->tokens[i]; };
    auto slot_of = [&](int i) { return inf->slot[mode == 2 ? i / kMaxT : i]; };
    std::vector<int32_t> idx((size_t)q4_hp(hp).ple_n_heads * n_tok);
    for (int i = 0; i < n_tok; i++) {
        const int32_t tok = tok_of(i);
        const int slot = slot_of(i);
        int64_t ctx[8];
        ctx[0] = tok;
        bool cut = false;
        for (int s = 1; s < q4_hp(hp).ple_ngram; s++) {
            int32_t prev;
            if (mode != 0 && i - s >= 0) {
                prev = inf->tokens[i - s];
            } else {
                prev = q4x_.q4_ple_prev_[(size_t)slot * 8 + (q4_hp(hp).ple_ngram - 1 - s)];
            }
            cut = cut || prev == q4_hp(hp).ple_eos;
            ctx[s] = cut ? q4_hp(hp).ple_eos : prev;
        }
        for (int ng = 2; ng <= q4_hp(hp).ple_ngram; ng++) {
            uint64_t mixed = (uint64_t)ctx[0] * (uint64_t)q4_hp(hp).ple_mult[0];
            for (int j = 1; j < ng; j++) {
                mixed ^= (uint64_t)ctx[j] * (uint64_t)q4_hp(hp).ple_mult[j];
            }
            const int base = (ng - 2) * q4_hp(hp).ple_heads_per_ngram;
            for (int g = 0; g < q4_hp(hp).ple_heads_per_ngram; g++) {
                const int hi = base + g;
                idx[(size_t)i * q4_hp(hp).ple_n_heads + hi] =
                    (int32_t)(mixed % q4_hp(hp).ple_vocab[hi] + q4_hp(hp).ple_off[hi]);
            }
        }
    }
    const int n_heads = q4_hp(hp).ple_n_heads;
    const int hd = q4_hp(hp).ple_head_dim;
    const char * base = (const char *)q4_model(m).ple_table.data;
    if (q4x_.engram_cap_ == 0) {
        // Disk-tier engram: each row is a random 4 KB page fault from the SSD.
        // Overlap the faults across host threads instead of faulting one at a
        // time (serial: 8192 x ~75 us = ~610 ms on the 512-token prefill).
        int nthr = si::env::i32("PF_Q4_PLE_THREADS", 16);
        if (nthr < 1) nthr = 1;
        if (nthr > 16) nthr = 16;
        const size_t rb = quant_row_bytes(q4_model(m).ple_table.type, hd);
        const bool dont = si::env::i32("PF_Q4_PLE_DONTNEED", q4x_.engram_ram_mb_ == 0 ? 1 : 0) != 0;
        const size_t total = (size_t)n_tok * (size_t)n_heads;
        // The table is an mmap of one shard; resolve its fd and file offset so
        // the gather can use pread instead of mapping pages in.  A page fault
        // takes the process mmap_lock, and 8 faulting threads collapse to the
        // serial SSD latency; pread has no page-table/mmap_lock path and each
        // thread keeps its own request in flight.
        int pfd = -1;
        off_t pbase_file = 0;
        for (const auto & sh : m.gguf.shards) {
            const uintptr_t sb = (uintptr_t)sh.base, se = sb + sh.size;
            const uintptr_t bp = (uintptr_t)base;
            if (bp >= sb && bp < se) {
                pfd = sh.fd;
                pbase_file = (off_t)(bp - sb);
                break;
            }
        }
        auto work = [&](int tid) {
            std::vector<uint8_t> rbuf(pfd >= 0 ? rb : 0);
            for (size_t e = (size_t)tid; e < total; e += (size_t)nthr) {
                const int i = (int)(e / (size_t)n_heads);
                const int h = (int)(e - (size_t)i * (size_t)n_heads);
                const int32_t row = idx[(size_t)i * n_heads + h];
                const char * src = base + (size_t)row * rb;
                float * dst = q4x_.q4_ple_emb_ + (size_t)i * n_embd + (size_t)h * (size_t)hd;
                if (pfd >= 0 &&
                    pread(pfd, rbuf.data(), rb, pbase_file + (off_t)((size_t)row * rb)) == (ssize_t)rb) {
                    dequantize_row(q4_model(m).ple_table.type, (const char *)rbuf.data(), dst, hd);
                } else {
                    dequantize_row(q4_model(m).ple_table.type, src, dst, hd);
                }
            }
        };
        if (nthr == 1) {
            work(0);
        } else {
            std::vector<std::thread> th;
            th.reserve((size_t)nthr);
            for (int t = 1; t < nthr; t++) th.emplace_back(work, t);
            work(0);
            for (auto & x : th) x.join();
        }
        // Drop the table's cached pages after all reads so the engram stays on
        // disk and does not evict the resident weights (shared-memory iGPU).
        // One page-aligned fadvise over the file offset range replaces 8192
        // per-row madvise calls (each an mmap_lock write + TLB shootdown) and
        // never faults the table into this process's page tables.
        if (dont) {
            const size_t pg = 4096;
            const size_t tab_rb = quant_row_bytes(q4_model(m).ple_table.type, q4_model(m).ple_table.K);
            const size_t tab_bytes = tab_rb * (size_t)q4_model(m).ple_table.N;
            if (pfd >= 0) {
                const off_t f0 = (pbase_file + (off_t)pg - 1) & ~(off_t)(pg - 1);
                const off_t f1 = (pbase_file + (off_t)tab_bytes) & ~(off_t)(pg - 1);
                if (f1 > f0) {
                    posix_fadvise(pfd, f0, f1 - f0, POSIX_FADV_DONTNEED);
                }
            } else {
                const uintptr_t a0 = (uintptr_t)base & ~(uintptr_t)(pg - 1);
                const uintptr_t a1 = ((uintptr_t)base + tab_bytes + pg - 1) & ~(uintptr_t)(pg - 1);
                if (a1 > a0) {
                    madvise((void *)a0, a1 - a0, MADV_DONTNEED);
                }
            }
        }
        q4x_.engram_misses_ += total;
    } else {
        for (int i = 0; i < n_tok; i++) {
            for (int h = 0; h < n_heads; h++) {
                const int32_t row = idx[(size_t)i * n_heads + h];
                const size_t rb = quant_row_bytes(q4_model(m).ple_table.type, hd);
                const char * src = base + (size_t)row * rb;
                float * dst = q4x_.q4_ple_emb_ + (size_t)i * n_embd + (size_t)h * (size_t)hd;
                const uint32_t slot = (uint32_t)row & (uint32_t)(q4x_.engram_cap_ - 1);
                if (q4x_.engram_tag_[slot] == row) {
                    std::memcpy(dst, q4x_.engram_row_.data() + (size_t)slot * (size_t)hd,
                                (size_t)hd * sizeof(float));
                    q4x_.engram_hits_++;
                } else {
                    dequantize_row(q4_model(m).ple_table.type, src, dst, hd);
                    if (si::env::i32("PF_Q4_PLE_DONTNEED", q4x_.engram_ram_mb_ == 0 ? 1 : 0) != 0) {
                        const size_t pg = 4096;
                        const size_t a0 = (size_t)src & ~(pg - 1);
                        const size_t a1 = ((size_t)src + rb + pg - 1) & ~(pg - 1);
                        madvise((void *)a0, a1 - a0, MADV_DONTNEED);
                    }
                    std::memcpy(q4x_.engram_row_.data() + (size_t)slot * (size_t)hd, dst,
                                (size_t)hd * sizeof(float));
                    q4x_.engram_tag_[slot] = row;
                    q4x_.engram_misses_++;
                }
            }
        }
    }
}

// The device PLE epilogue writes the normed rows into q4_ple_b_; the host's
// rolling history append (loop 4 of cpu_q4_ple_apply) must run after the
// replayed graph has drained.
void engine::q4_ple_commit(int n_tok) {
    const hparams & hp = m.hp;
    if (q4_hp(hp).ple_layer < 0 || !q4x_.q4_ple_hist_ || !q4x_.q4_ple_b_) {
        return;
    }
    const step_info * inf = d_info;
    const int hc_dim = q4_hp(hp).hc_mult * hp.n_embd;
    const int hr = (q4_hp(hp).ple_conv - 1) * q4_hp(hp).ple_ngram;
    for (int i = 0; i < n_tok;) {
        const int slot = inf->slot[i];
        int end = i;
        while (end < n_tok && inf->slot[end] == slot) {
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
                        q4x_.q4_ple_b_ + (size_t)(i + cnt - keep + t) * hc_dim, (size_t)hc_dim * sizeof(float));
        }
        q4x_.q4_ple_nhist_[slot] = keep_old + keep;
        i = end;
    }
}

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
    qf.wait();
    qf.memcpy(q4x_.q4_host_res_, q4x_.q4b_[(size_t)from].res, bytes).wait();
    dev_queue(to).memcpy(q4x_.q4b_[(size_t)to].res, q4x_.q4_host_res_, bytes).wait();
}

bool engine::q4_decode_graph_usable(int n_rows, int pos0) const {
    // Default ON: the recorded decode graph is correct (test_decode_vs_prefill
    // 8/8, test_forward 248068, real text Tokyo) and cuts host CPU from ~48 to
    // ~28 ms/step.  It is wall-neutral on an idle box (the decode is device
    // bound), but the host saving matters when the CPU is the constraint (server
    // under load).  Falls back to the direct forward when not usable.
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
    // QSA must be in its dense-equivalent, deferred mode: the fixed dense
    // attention covers every visible key, so the only QSA state is the host
    // pool update the epilogue runs.
    if (q4x_.qsa.on) {
        if (q4_hp(hp).idx_top_k > 0 && pos0 + 1 > q4_hp(hp).idx_top_k) {
            return false;
        }
        if (si::env::i32("PF_QSA_DEFER", 1) == 0) {
            return false;
        }
    }
    if (q4_hp(hp).ple_layer >= 0 && si::env::i32("PF_Q4_PLE_DEV", mp_ && mp_->policy.ple_device ? 1 : 0) == 0) {
        return false; // PLE apply would be host code
    }
    if (si::env::flag("PF_Q4_HOSTROUTER") || si::env::i32("PF_Q4_CPU_MISS", 0) != 0
        || si::env::flag("PF_Q4_HIST") || si::env::flag("PF_Q4_NO_SHGPU")) {
        return false;
    }
    return true;
}

void engine::q4_build_decode_graphs() {
    if (q4_dec_state_ != 0) {
        return;
    }
    q4_dec_state_ = 2; // disabled unless the whole build succeeds
    q4_dec_phases_ = split_md_phases();
    if (q4_dec_phases_.empty()) {
        return;
    }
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
    dnnl_set_capturing(false);
    g_capturing_ = old_g;
    if (ok) {
        q4_dec_ = std::move(built);
        q4_dec_ready_ = true;
        q4_dec_state_ = 1;
        si::logf("[q4g] decode command graphs: %zu phase(s) over %zu backend(s)\n", q4_dec_.size(),
                 multi_dev ? backends_.size() : (size_t)1);
    } else {
        q4_dec_.clear();
        q4_dec_ready_ = false;
        q4_dec_state_ = 2;
    }
}

void engine::q4_dec_prologue(int n_tok) {
    const hparams & hp = m.hp;
    const step_info * inf = d_info;
    const int n_embd = hp.n_embd;
    if (q4_hp(hp).ple_layer >= 0 && q4_hp(hp).ple_layer < hp.n_layer) {
        q4_ple_gather(0, n_tok, 0);
        // Host PLE projections (default PF_Q4_PLEGPU=0 for decode): these are
        // not kernels, so the graph cannot carry them; reproduce hgemv2 here so
        // the recorded gate kernel reads the same key/value the direct path
        // produces.  With PF_Q4_PLEGPU=1 the projections are inside the graph.
        static const bool plegpu_dec = si::env::i32("PF_Q4_PLEGPU", 0) != 0;
        if (!plegpu_dec) {
            const layer_t & L = m.layers[(size_t)q4_hp(hp).ple_layer];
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
    // The deferred QSA update captured each layer's `mixed` D2H; refresh its
    // host-side pos/slot (the graph cannot) and clear the record-time event.
    if (q4x_.qsa.on) {
        for (auto & p : q4x_.qsa.pending) {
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
    if (multi_dev) {
        sync_all();
    } else {
        be_of(0).synchronize();
    }
    const double t3 = st ? now() : 0.0;
    q4_dec_epilogue(n_tok);
    if (st) {
        si::logf("[q4step] graph n=%d prologue=%.2f enqueue=%.2f drain=%.2f epilogue=%.2f total=%.2f ms\n", n_tok, t1 - t0,
                t2 - t1, t3 - t2, now() - t3, now() - t0);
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
