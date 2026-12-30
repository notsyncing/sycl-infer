#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include "engine/engram_cache.h"
#include "kernels.h"
#include "qsa_state.h"
#include "arch/qwen4exp/mtp.h"

namespace si {

// Resolve the PF_Q4_PLE_* environment into shared engram cache options (and set
// the disk-tier DONTNEED default from the configured RAM budget).
engram_options q4_ple_engram_options(size_t ram_mb);

// qwen4exp (hyper-connections + PLE) state: everything the model's own forward
// owns.  The engine composes one of these (`engine::q4x_`); the member
// functions that drive it stay on `engine`.
struct qwen4exp_state {
    // Per-device scratch for the trunk.  The residual is [token][hc][n_embd];
    // `xn`, `gate`, `mixed`, `block` are the per-layer temporaries.  The PLE
    // module and the routed MoE run on the host (their tables and expert bank
    // are host-resident), so their buffers are engine-wide, not per device.
    struct q4_bufs {
        float * res = nullptr;
        // Second (decode-only) residual buffer, hc_dim floats, used by the
        // fused combine+norm+down GEMV so the update is not in place.  b.res
        // and b.res_alt are swapped per fused combine and restored when the
        // forward returns (the residual is recomputed each forward).
        float * res_alt = nullptr;
        bool res_swapped = false;
        float * xn = nullptr;
        float * gate = nullptr;
        float * mixed = nullptr;
        float * block = nullptr;
        float * lo = nullptr;
        float * inj = nullptr;
        gemv_seg * segs = nullptr;      // device (or host, for a cpu partition)
        gemv_seg * host_segs = nullptr; // staging ring for the async copy
        int segs_cap = 0;
        int seg_used = 0;  // next ring slot
        int seg_alloc = 0; // allocations since the ring last wrapped (drained reset)
        float * router_logits = nullptr;
        int32_t * router_ids = nullptr;
        float * router_wts = nullptr;
        // Device copy of the per-step step_info (see q4_forward): every kernel
        // in the mixer/attention chain reads pos/slot/active from it, and a
        // host-USM pointer costs a PCIe read per work-group.
        step_info * info_dev = nullptr;
        float * gdn_bg = nullptr; // [2][R][n_heads] precomputed GDN beta*sigmoid and gate
        float * gdn_dpas = nullptr; // PF_GDN_DPAS prefill workspace (B1/B2/LM/meta)
        // MTP verify gated_norm+quantize scratch: [kMaxT][d_inner] int8 values
        // and [kMaxT][d_inner/32] f16 scales, filled once per layer and staged
        // into SLM by each ssm_out work-group (replaces per-WG norm/silu/quant).
        int8_t * vfy_xq = nullptr;
        uint16_t * vfy_asa = nullptr;
        // Persistent {count, generation} grid-barrier word for the GDN decode
        // mega-kernel (q4_gdn_mega_launch / q4_gdn_recur_gn_launch).  Self-
        // resetting across launches and command-graph replays; zeroed at alloc.
        uint32_t * gdn_bar = nullptr;
        // HC combine+norm -> prequantized down: the normalized activation's
        // int8 values and f16 per-32-group scales for one token's hc*n_embd.
        int8_t * hc_xq = nullptr;
        uint16_t * hc_asa = nullptr;
        // Separate quantized up-input (K = hc_low_rank) so the down activation
        // xq/asa stays intact for the mix-from-xq experiment (PF_Q4_HC_MIXQ).
        int8_t * hc_xq_up = nullptr;
        uint16_t * hc_asa_up = nullptr;
        // Per-(token, stream) RMSNorm scale for the no-xn prefill path: the
        // combine kernel skips writing xn and the inject/mix kernels recompute
        // it as (residual * scale) * norm_w.
        float * hc_scale = nullptr;
        // Per-(token, next-inject-row, owner-stream) partial dot sums computed by
        // the combine of the preceding sublayer, so the next hc_mix only runs
        // the mix (and reduces these four partials into the inject row).
        float * hc_inj_part = nullptr;
        // Per-(layer, sublayer) F32 copy of the Q8_0 HC inject weights
        // ([hc][hc_dim], row-major), indexed il*2 + 0 (attn) / 1 (ffn).
        // Preconverted at setup so the decode fused HC tail can run the exact
        // Q8_0 lane/warp reduction order without the per-block decode.
        std::vector<float *> hc_inject_f32;
        // Same inject weights transposed to [k][hc] (float4 per k) for the
        // combine-accumulated inject dot: one float4 load for all four rows.
        std::vector<float *> hc_inject_f32_t;
        // Per-(layer, sublayer) row-major [N][NG] transpose of the f16
        // per-32-group scale plane of the HC down weight in the oneDNN int8
        // store, indexed il*2 + 0/1.  Built once at setup; the distributed-
        // finalize HC down reads its two scales per lane coalesced.
        std::vector<uint16_t *> hc_down_sc_t;
        // Per-(layer, sublayer) cooperative HC sublayer barrier slot: 64 uint32
        // per slot, [0] arrival count and [32] monotonic generation on separate
        // cache lines.  Zeroed once in q4_alloc; the kernel owns it across
        // launches and graph replay.
        uint32_t * hc_coop_bar = nullptr;
    };
    std::vector<q4_bufs> q4b_;
    float * q4_host_res_ = nullptr; // host staging for a partition handoff
    // PF_Q4_PP: two pinned boundary-residual staging buffers (ping-pong)
    // for the two-stage single-sequence prefill pipeline.
    float * q4_pp_res_[2] = {nullptr, nullptr};
    size_t q4_pp_res_elems_ = 0;
    // PF_Q4_PF_SUPER (experimental): layer-major super-chunk over up to
    // q4_super_S_ tokens.  Per-device residual/FFN-input/routed-output/wts/inj
    // buffers keep the super-chunk state across layers while each layer runs
    // all its sub-batches through the existing R-row kernels.  Allocated only
    // when the env flag is set, so the default path never sees these bytes.
    struct q4_super_bufs {
        float * res = nullptr;
        float * mixed = nullptr;
        float * routed = nullptr;
        float * wts = nullptr;
        float * inj = nullptr;
        int32_t * ids = nullptr; // device mirror of the layer's routing ids
        int32_t * batch_active = nullptr; // compact per-batch expert list
        int32_t * batch_nact = nullptr;
        int32_t * tile_prefix = nullptr; // cumulative BM=64 pair-tile counts per batch
        // Per-sub-batch CSR + token-activation cache, built once per layer and
        // reused across all expert batches (np row scale stays at 1024 tokens).
        int max_sub = 0;
        int8_t * sub_tok_xq = nullptr;
        uint16_t * sub_tok_asa = nullptr;
        float * sub_tok_xs = nullptr;
        int32_t * sub_off = nullptr;
        int32_t * sub_pair = nullptr;
        // Lazy per-sub-batch expert output accumulator (total_tokens * k rows),
        // so each sub-batch is reduced once in the same j order as the chunk
        // path: exact baseline arithmetic and PC cold/warm parity.
        float * sacc = nullptr;
        size_t sacc_n = 0;
        // Whole super-chunk routed pair buffers (S*k rows): gate/up f32
        // hidden tile and active-pair quantized hidden for the down channel.
        float * g_h = nullptr;
        size_t g_h_n = 0;
        int8_t * g_pxq = nullptr;
        size_t g_pxq_n = 0;
        uint16_t * g_pasa = nullptr;
        size_t g_pasa_n = 0;
        float * g_pxs = nullptr;
        size_t g_pxs_n = 0;
    };
    std::vector<q4_super_bufs> q4_super_;
    int32_t * q4_super_ids_ = nullptr; // host pinned [S * n_expert_used]
    int q4_super_S_ = 0;
    bool q4_super_on_ = false;       // true only while a super-chunk driver runs
    int q4_super_phase_ = 0;         // 0 embed, 1 pre-FFN/router, 2 post-FFN
    int q4_super_il_ = -1;           // current layer
    int q4_super_sub_ = 0;           // current sub-batch index
    int q4_super_S_take_ = 0;        // tokens in this super chunk
    std::vector<int> q4_super_off_;  // sub-batch starting token offsets
    std::vector<int> q4_super_len_;  // sub-batch lengths (mode-2 multiples of kMaxT)
    uint64_t q4_super_runs_ = 0;
    uint64_t q4_super_subbatches_ = 0;
    uint64_t q4_super_layers_done_ = 0;
    bool q4_super_cancelled_ = false;
    bool q4_super_pc_active_ = false;
    // MTP prompt prefill residual capture (q4_prefill_text_capture): when set,
    // every chunk copies its final HC residual rows to this host buffer at
    // [absolute token][hc_dim].  The old chunked path read q4b_[0].res, which
    // after the head-single optimization only held the final row (the rest was
    // the layer-19 boundary residual), collapsing draft-prefix acceptance.
    float * q4_cap_res_ = nullptr;
    int q4_cap_hc_dim_ = 0;
    // Diagnostics / test oracle: how many prefill calls actually took the
    // two-stage pipeline and how many chunks they ran.
    uint64_t q4_pp_runs_ = 0;
    uint64_t q4_pp_chunks_ = 0;
    float * q4_host_mix_ = nullptr;
    float * q4_host_out_ = nullptr;
    float * q4_moe_logits_ = nullptr;
    float * q4_moe_wts_ = nullptr;
    float * q4_moe_acc_ = nullptr;
    // PF_Q4_CPU_MISS: the host-computed miss pair rows, pinned so the H2D into
    // the device A.acc is an enqueue rather than a pageable blocking copy.
    float * q4_miss_acc_ = nullptr;
    float * q4_moe_sh_ = nullptr;
    float * q4_moe_shout_ = nullptr;
    int32_t * q4_moe_ids_ = nullptr;
    // routing histogram (PF_Q4_HIST): (layer, expert) pair counts, prefill and
    // decode kept apart.  Diagnostic only - it is never read by a kernel.
    // Per-expert hot bank: R slots per GPU layer, calibrated from the first
    // prefill's routing (PF_Q4_HOT, the default when --moe-vram-mb > 0).
    // PF_Q4_BANK_LAYER=1 keeps the older whole-layer bank for A/B.
    bool q4_hot_ = false;
    bool q4_hot_ready_ = false;
    // [n_layer] per-layer "all experts resident" flag: the decode AND prefill
    // skip the host LRU for that layer and read the static identity slot map
    // (bank->sm) uploaded once at bank init, so no router ids reach the host and
    // no expert is re-uploaded for a chunk it is already resident for.
    std::vector<char> q4_full_;
    bool q4_cal_done_ = false; // the first prefill's hot set has been frozen
    int q4_hot_r_ = 0;
    std::vector<uint32_t> q4_cal_;
    size_t q4_cal_pairs_ = 0;
    std::vector<int32_t> q4_sm_host_;
    // Pinned staging ring for the LRU expert uploads.  A q.memcpy whose source
    // is pageable blocks the host until the in-order queue drains (measured
    // 1.7 ms for 1 MB behind a kernel against 0.016 ms from pinned USM), and
    // the LRU's source is the GGUF mmap: PF_Q4_HOT_TIME priced the uploads at
    // 1.43 ms/expert, 112 ms of a decode token.  Staging keeps the ordering
    // (the device copy is still enqueued before the kernels that read the
    // bank) and takes the host out of the wait.
    std::vector<char *> q4_up_stage_;    // per device: pinned ring base
    std::vector<sycl::event> q4_up_ev_;  // [dev * q4_up_slots_ + slot]
    std::vector<unsigned char> q4_up_live_;
    std::vector<int> q4_up_next_;        // per device: next ring slot
    size_t q4_up_stride_ = 0;            // bytes per ring slot (max plane)
    int q4_up_slots_ = 0;
    // PF_Q4_UPSTAT: the upload split.  `copy` is the host memcpy into the ring,
    // `enq` the device-copy enqueues, `wait` the ring-slot event waits, and
    // `bytes` what went through the ring, so a `copy` that does not scale with
    // threads can be told from one that is already at the DMA floor.
    double q4_up_wait_ms_ = 0.0;
    double q4_up_copy_ms_ = 0.0;
    double q4_up_enq_ms_ = 0.0;
    double q4_up_dma_ms_ = 0.0;          // PF_Q4_UPDMA: the H2D floor, measured
    size_t q4_up_bytes_ = 0;
    size_t q4_up_calls_ = 0;
    // PF_Q4_UPSTAT: the device copies' own event intervals, so the printed rate
    // is the DMA rate and not the host memcpy's.  Before this the line divided
    // bytes by the pageable->pinned host memcpy time, which is zero on the
    // shipped pinned path and printed either 0.00 or absurd values (17389 GB/s)
    // depending on whether a ring slot happened to be reused in that step.
    std::vector<sycl::event> q4_up_prof_;
    std::vector<std::unique_ptr<sycl::queue>> q4_up_q_; // per device, in-order copy queue
    std::vector<sycl::event> q4_up_last_ev_;            // last async copy this batch
    std::vector<unsigned char> q4_up_last_live_;
    std::vector<int> R_cur_;           // per device: slots per layer
    std::vector<size_t> q4_r_off_;     // [n_layer+1] offsets into the LRU arrays
    // [layer][R_l] with R_l from that layer's device; q4_r_off_ gives the
    // per-layer offset, so index these through it and never as il * R.
    std::vector<uint32_t> q4_lru_age_; // the per-slot LRU clock
    std::vector<float> q4_lru_heat_;   // decayed routing heat (PF_Q4_HEAT)
    uint32_t q4_lru_tick_ = 0;
    bool q4_hotchk_done_ = false;
    // Decode forwards seen by the q4 path (PF_Q4_CPU_MISS's warm-up gate).
    uint32_t q4_dec_step_ = 0;
    std::vector<uint64_t> q4_hist_pre_, q4_hist_dec_;
    size_t q4_hist_pre_pairs_ = 0, q4_hist_dec_pairs_ = 0;
    // Per-device forward defaults resolved once in q4_alloc: profile_flag /
    // profile_int take the env cache mutex and walk its table, and the layer
    // loop used to re-resolve them for every layer, every token.
    std::vector<char> q4_gs_on_, q4_info_on_, q4_gdnpre_on_, q4_hcq_on_, q4_hc_injf32_on_;
    std::vector<char> q4_mixer_fast_, q4_shfast_, q4_gdn_fuse_, q4_nsp_depth_, q4_ple_dev_, q4_down_tail_;
    // Resolved once per device in q4_alloc: the dense-store representation is
    // native-width (PF_DENSE_NATIVE / profile wt.dense_native).
    std::vector<char> q4_dense_native_;
    std::vector<char> q4_gdn_mega_;
    std::vector<int> q4_gdn_mega_wgs_;
    std::vector<char> q4_hc_q_ready_; // scratch per forward (prequantized HC down)
    // Per-device cooperative HC sublayer resolution (round-12).
    std::vector<int> q4_hc_coop_wgs_;
    std::vector<char> q4_hc_coop_on_, q4_hc_coop_comb_on_;
    std::vector<char> q4_vfy_hc_up_;
    std::vector<int> q4_vfy_shared_gu_nc_, q4_vfy_shared_dn_nc_;
    std::vector<int> q4_nsp_min_, q4_nsp_pf_, q4_attn_dec_ns_;
    bool q4_dense_dnnl_dec_ = false;
    std::vector<int32_t> q4_ple_idx_; // gather hash rows [R][ple_n_heads]
    bool q4_ple_present_ = false; // PLE host state allocated; survives q4_destroy
    // for the destructor's prefix-cache disk flush (sizes, not buffers, remain)
    float * q4_ple_hist_ = nullptr;
    int32_t * q4_ple_nhist_ = nullptr;
    float * q4_ple_emb_ = nullptr;
    float * q4_ple_key_ = nullptr;
    float * q4_ple_val_ = nullptr;
    float * q4_ple_gate_ = nullptr;
    float * q4_ple_a_ = nullptr;
    float * q4_ple_b_ = nullptr;
    int32_t * q4_ple_prev_ = nullptr; // [slot][ple_ngram-1] last tokens before the batch
    // PLE gather/conv staging used by the decode command graph.  The 16-gram
    // gather is host work, so the recorded conv kernel cannot depend on a
    // per-call stack vector: the per-step prologue refreshes these persistent
    // arrays instead and the recorded kernel reads them.  Sized R so the direct
    // prefill path keeps passing them unchanged.
    std::vector<int32_t> ple_slots_, ple_poss_, ple_basepos_;
    // Decode command graph: each recorded phase's GEMV segment descriptors are
    // copied from a persistent per-device host array.  The normal ring is
    // reused by later direct forwards, which would silently overwrite the
    // descriptors a recorded graph's memcpy reads.  Frozen when the graphs are
    // built and never resized afterwards.
    std::vector<std::vector<gemv_seg>> dec_host_segs_;
    std::vector<int> dec_seg_cursor_;
    // Device copy of the F32 PLE epilogue weights (norm_key|norm_query|norm_conv|conv);
    // the weight store does not upload them, so the device gate/apply read this.
    float * q4_ple_wdev_ = nullptr;
    bool q4_ple_wdev_ready_ = false;
    // Raw BF16 copies of the PLE key/value weights when PF_Q4_PLE_XACT is on:
    // the GGUF tensors are bf16 and the host projection reads them directly, so
    // the bit-exact device projection keeps the raw blocks on the card.
    void * q4_ple_raw_ = nullptr;
    int q4_ple_raw_dev_ = -1;
    size_t q4_ple_key_bytes_ = 0;
    // Decode LM head split across two GPUs (policy.head_split, PF_Q4_HEAD_SPLIT).
    // Device 0 owns the lower `q4_head_half_` rows of its existing full int8
    // head store (read with wsc_stride = full N); device 1 owns a separate
    // half store built at setup.  Each card runs its GEMV and partial argmax
    // on a device-local logits buffer; only the two argmax pairs cross back.
    bool q4_head_split_ = false;
    bool q4_head_split_ready_ = false;
    int q4_head_half_ = 0;
    bool q4_head_split_step_ = false;      // a split decode head was submitted
    bool q4_head_split_step_greedy_ = false;
    const int8_t * q4_head_lo_w8_ = nullptr;
    const uint16_t * q4_head_lo_wsc_ = nullptr;
    const int8_t * q4_head_hi_w8_ = nullptr;
    const uint16_t * q4_head_hi_wsc_ = nullptr;
    char q4_head_hi_key_ = 0;              // stable unique key for device 1's store
    float * q4_head_mixed_hi_ = nullptr;   // [n_embd] on device 1
    float * q4_head_mixed_host_ = nullptr; // pinned host staging
    float * q4_head_logits_lo_ = nullptr;  // [half] on device 0
    float * q4_head_logits_hi_ = nullptr;  // [N-half] on device 1
    int32_t * q4_head_am_idx_lo_ = nullptr;
    int32_t * q4_head_am_idx_hi_ = nullptr;
    float * q4_head_am_val_lo_ = nullptr;
    float * q4_head_am_val_hi_ = nullptr;
    int32_t * q4_head_am_host_lo_ = nullptr;
    int32_t * q4_head_am_host_hi_ = nullptr;
    float * q4_head_amv_host_lo_ = nullptr;
    float * q4_head_amv_host_hi_ = nullptr;
    std::vector<void *> q4_owned_; // host buffers freed in ~engine
    // full-layer VRAM expert banks (all 512 experts of a layer); `--moe-vram-mb`
    // is the per-device byte budget.  A layer with a bank runs its whole MoE on
    // the GPU instead of the host.
    struct q4_bank_t {
        void * g = nullptr;
        void * u = nullptr;
        void * d = nullptr;
        void * d_i8 = nullptr;   // prefill-only Q6_K down: signed int8 values + per-32 f16 scale
        size_t sd_i8 = 0;
        size_t sg = 0, su = 0, sd = 0;
        int r = 0; // slots this layer's device could afford
        int32_t * sm = nullptr;  // slot map (decode / first prefill batch)
        int32_t * sm2 = nullptr; // alternate map for the two-pass prefetch
        void * hg = nullptr;     // pinned host copy of this layer's expert planes
        void * hu = nullptr;
        void * hd = nullptr;
        bool q5sb = false;       // hd holds the 128-value Q5_1 down panel repack
        bool u4 = false;         // gate/up come from the u4 bank; .g/.u are sentinels, only .d is real
        bool u4_slots = false;   // gate/up are an on-demand u4 slot bank in .g (packed from raw on upload)
        bool cb4 = false;        // the u4 bank plane is IQ4_XS codebook indices (IQ4_XS layers), not nibbles
        bool u4_down = false;    // down comes from the uniform per-expert 4-bit bank (PF_Q4_U4_ALL)
        bool cb4_down = false;   // that down plane is IQ4 codebook indices, not u4 nibbles
    };
    std::vector<q4_bank_t> q4_bank_layer_;
    std::vector<void *> q4_host_usm_; // pinned expert mirrors, freed with sycl::free
    std::vector<std::pair<void *, int>> q4_pin_src_; // pinned expert source + device, freed with sycl::free
    bool q4_mirror_ = false;
    // Resolved once in the constructor: CLI/engine_config > PF_Q4_TAIL_SKIP >
    // 0 (exact expert set).  0 means no tail-skip.
    int q4_tail_skip_ = 0;
    size_t engram_ram_mb_ = 0;
    // Shared direct-mapped RAM/disk-tier cache for the PLE table rows.  The
    // PLE hash/apply stays in ple.cpp; prefix-cache snapshots only serialize the
    // per-sequence PLE history/previous-token ring, never this process cache.
    engram_cache engram_cache_;
    // ---- qwen4exp prefix-cache extras -----------------------------------
    // The generic checkpoint pool (`d_pc_states`) holds only the GDN/conv
    // state, which a kernel can snapshot at a block boundary.  qwen4exp also
    // needs two pieces of *host* state:
    //   * the PLE rolling history (the last (conv_k-1)*ngram normalised rows)
    //     plus the previous-token ring; and
    //   * the QSA indexer pool/ring (the raw indexer keys, which are not in the
    //     paged KV and cannot be recomputed without the prefix hidden states).
    // Both are indexed by the same checkpoint slot as `d_pc_states`; the QSA
    // host mirror is *not* stored - it is the same K/V the paged pool holds and
    // is rebuilt from the restored blocks when the host path needs it.
    struct q4_pc_ple_state {
        std::vector<float> hist;   // hist_rows*hc_dim, right-aligned
        std::vector<int32_t> prev; // ngram-1 previous token ids
        int32_t nhist = 0;
        bool valid = false;
    };
    std::vector<q4_pc_ple_state> q4_pc_ple_;
    struct q4_pc_qsa_state {
        std::vector<std::vector<float>> pool; // [attn layer][n_pool*idx_head_dim]
        std::vector<std::vector<float>> ring; // [attn layer][kp*idx_head_dim]
        bool valid = false;
    };
    std::vector<q4_pc_qsa_state> q4_pc_qsa_;
    // QSA runtime state (host indexer cache, deferred update, device scratch).
    // The member functions that drive it stay on `engine`; the data lives here
    // because it is qwen4exp-only (see arch/qwen4exp/qsa_state.h).
    qsa_state qsa;

    // Cached GPU draft block: one sidecar/layer's device weights + private KV
    // ring + verify snapshots survive across generate_spec calls on this engine
    // (keyed by sidecar path/device/cap), so a second request only zeroes the
    // mutable ring instead of re-uploading ~0.9 GB over PCIe.  Freed by
    // q4_destroy (before the queues) via q4_mtp_gpu_cache_free.
    std::unique_ptr<q4_mtp_gpu_state> q4_mtp_gpu;
    // Startup MTP draft allocation failed (even after any KV precision
    // downgrade); MTP requests fall back to plain decode without retrying the
    // same doomed allocation on every request.
    bool q4_mtp_no_mem_ = false;
    // Last MTP allocation attempt failed because of device memory, so the
    // caller may retry after lowering the KV storage precision.
    bool q4_mtp_mem_fail_ = false;
    // MTP executions that reached the decode phase (tests/diagnostics).
    uint64_t q4_mtp_runs_ = 0;
    // q4_alloc_banks() handshake: when MTP is prewarmed, require a full-resident
    // bank and avoid allocating a partial one before the KV precision has been
    // stepped down to fit.
    bool q4_bank_require_full_ = false;
    bool q4_bank_short_ = false;

    // ---- MTP phase 2: verify/rollback state -------------------------------
    // The verify is a short batched forward (k+1 consecutive positions).  It
    // snapshots the recurrent state per token (GDN via step_info::mtp_dt, conv
    // via the raw QKV taps) so a partial accept can be rolled back exactly, and
    // it writes every row's logits (padded to 8) for the accept test.  QSA is
    // disabled for an MTP run (dense attention), so there is no indexer pool to
    // roll back.
    bool q4_verify_on_ = false;
    int q4_verify_n_ = 0;
    std::vector<float *> q4_verify_hist_;  // [dev] [n][ng][gdn_per+conv_per]
    std::vector<float *> q4_verify_qsave_; // [dev] [ng][n][qkv_dim]
    std::vector<float *> q4_verify_convsave_; // [dev] [ng][2][qkv_dim] pre-verify window
    // pre-verify PLE history (host state): snapshot + restore for a partial accept
    std::vector<float> q4_verify_ple_hist_;
    std::vector<int32_t> q4_verify_ple_prev_;
    int q4_verify_ple_nhist_ = 0;
};

} // namespace si
