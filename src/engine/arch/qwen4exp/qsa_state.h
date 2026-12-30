#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <sycl/sycl.hpp>

#include "kernels.h"

namespace si {

// PF_QSA_PF_SEL_DEV processes per-row scores/top-k in tiles of this many
// rows.  The score scratch is rows x pools and the score kernel's grid is
// rows * ceil(pools/8) * 256; 8 rows keeps the tiled selector within a few
// extra launches while bounding that scratch.  The per-layer path keeps the
// whole chunk (R rows) instead.
inline constexpr int kQsaSelRows = 8;

struct layer_t; // model.h; only a pointer is held here

// QSA runtime state: the host-side indexer cache, the deferred per-layer
// update, and the Stage-1/2/3 device scratch.  The engine's QSA member
// functions drive it; the data lives here so the model-owned forward owns it.
struct qsa_state {
    // Allocated lazily per (attention layer, slot).
    struct slot_state {
        // Only the selector's indexer pool/ring is per-sequence host state.  The
        // main K/V is read straight from the paged pool (and dequantized) by the
        // host sparse attention, so there is no host K/V mirror: it used to cost
        // max_seq*n_head_kv*head_dim*2 bytes per attention layer per slot (48 MB
        // at 4k, 3.2 GB at 256k) and made a prefix-cache resume impossible for a
        // quantized KV type (the mirror holds pre-quantization values).
        std::vector<float> pool; // [(max_seq/kp+1)][idx_head_dim]
        std::vector<float> ring; // [kp][idx_head_dim]
        int n_pool = 0;
    };
    std::vector<std::vector<std::unique_ptr<slot_state>>> cache;
    bool on = false;
    // PF_Q4_PP: two prefill stages run concurrently on the two cards.  The
    // timing counters are process-global diagnostics and would race, so
    // they are suppressed while the pipeline runs.
    bool pp_mode = false;
    int max_seq = 0;
    // Deferred QSA update (decode while the selector is dense-equivalent).
    // The D2H copies are enqueued per layer and waited once at the end of the
    // forward, so the host MoE and the device no longer serialise 12 times per
    // token; the indexer projection and the mirror/pool update then run while
    // the LM head is on the device.  Only the per-token update is deferred -
    // the selector and the sparse attention must stay inline before `wo`.
    struct pending_t {
        const layer_t * L = nullptr;
        int a = -1;
        int n_tok = 0;
        int dev = -1;
        bool active = false;
        bool has_ev = false;
        sycl::event ev;
        std::vector<int> pos, slot;
        // The forward's step_info, for the prefix cache's per-block checkpoints
        // (the deferred update runs after the head, inside the same forward).
        const step_info * inf = nullptr;
        float * mixed = nullptr; // per-layer pinned staging
        // Dense-equivalent prefill/decode with BF16 indexer weights: `mixed`
        // holds the device k-only projection's raw keys (n_tok*id floats) and
        // qsa_flush passes it as ik_pre, skipping the host BF16 GEMV.
        bool ik_ready = false;
        // Whether the deferred projection took the device k-only path.  A
        // recorded dense decode graph replays that kernel + copy node, so the
        // prologue must restore ik_ready (not the host k_proj) on reactivation.
        bool dev_kpf = false;
    };
    std::vector<pending_t> pending;
    // PF_QSA_EARLY (default on): enqueue the per-layer `mixed` D2H right after
    // hc_mix, i.e. before the QKV GEMVs, and consume its event in
    // qsa_attention instead of draining the in-order queue there.  `mixed` is
    // produced by hc_mix and the QKV/rope chain never touches it, so this is a
    // scheduling change only: the copy source/destination and the host update
    // read the same bytes.  `PF_QSA_EARLY=0` restores the old placement (copy
    // inside qsa_attention) and the blocking `sel` H2D wait for the A/B.
    bool early = true;
    struct early_copy {
        bool valid = false;
        int dev = -1;
        int kind = 0; // 0 = `mixed` D2H, 1 = device-indexer iq/ik D2H
        sycl::event ev;
    };
    std::vector<early_copy> early_ev;
    // PF_QSA_IDX_DEV (default on after validation): project the indexer on the
    // device from the live `mixed` activation and D2H only the 2.5 KB the host
    // selector/pool update reads.  Falls back to qsa_early_mixed() for every
    // shape it does not serve (non-BF16 indexer, CPU, dense-equivalent token).
    bool idx_dev = true;
    struct idx_dev_buf_t {
        int dev = -1;
        float * q = nullptr; // [cap][idx_n_head*idx_head_dim]
        float * k = nullptr; // [cap][idx_head_dim]
        int cap = 0;
    };
    std::vector<idx_dev_buf_t> idx_dev_buf;
    // PF_QSA_SEL_DEV (step 3): the raw-key ring and pool live on the card per
    // (attention layer, slot), the selector runs there, and Stage 3's gather
    // consumes the device selection directly.  Enabled by default but only at
    // and above `sel_dev_depth` (decoder position), because the device chain
    // competes with the MoE and is slower while the host O(depth) scan is
    // still cheap.  `PF_QSA_SEL_DEV=0`/`PF_QSA_SEL_DEV_DEPTH=0` keep the host
    // ring/pool/selector at every position (the pre-change behavior);
    // `PF_QSA_SEL_DEV=1` forces the device selector everywhere.
    bool sel_dev = false;
    // First decoder position at which the device selector is used.  INT_MAX
    // means the device selector is never selected; 0 means every position.
    int sel_dev_depth = 0x7fffffff;
    // Sparse decode graph (PF_Q4_DEC_GRAPH at a long-context position): the QSA
    // selector/attention kernels take their per-token geometry (pos, pool and
    // select counts) from a device copy of `h_dyn`, and their grids are fixed
    // to `dyn_pool_cap`, so the recorded command graph replays across tokens.
    bool dyn_cap = false;
    int dyn_pool_cap = 0;
    qsa_dyn_info h_dyn{};
    // PF_QSA_PF_SEL_DEV (opt-in): the whole QSA selector for a *prefill chunk*
    // runs on the device, so the host no longer drains the in-order queue
    // between the layer's rope and `wo` to run the indexer GEMV, the per-row
    // score and the host top-k.  Requires sel_dev (the device owns the pool
    // across prefill and decode) and no prefix-cache checkpoints (the host pool
    // is not advanced while the device path owns the state).
    bool pf_sel_dev = false;
    // PF_QSA_PF_STAGED: the prefill selector keeps ONE staged pool per device
    // (host-authoritative, f16, copied per layer) instead of the per-(layer,
    // slot) f16 pools.  The per-layer form is faster (no host round-trip) but
    // its footprint grows with ctx (42 MB/card at 128k); the staged form is
    // ~8 MB.  Auto-selected by context depth; PF_QSA_PF_STAGED=0/1 forces it.
    bool pf_staged = false;
    struct idx_slot_dev {
        int dev = -1;
        // f16: the pool values are already f16-rounded (the host stores
        // ggml_half_to_float(ggml_float_to_half(...))), so f16 storage is
        // bit-identical and halves the VRAM the device selector needs.  At 128k
        // the 128k KV + expert bank leave no room for the f32 form.
        sycl::half * pool = nullptr; // [(max_seq/kp)+1][idx_head_dim]
        sycl::half * ring = nullptr; // [kp][idx_head_dim]
        bool ready = false;          // host pool/ring handed off
        // Staged sparse prefill (pf_staged) already wrote the whole host pool
        // into this slot's f16 device pool after the last chunk (`stage_dst`);
        // the first decode handoff can skip the O(pos) host->f16 conversion and
        // H2D copy and only send the kp-token ring.  Cleared by sync_host.
        bool pool_synced = false;
        size_t pool_synced_np = 0;
    };
    std::vector<std::vector<std::unique_ptr<idx_slot_dev>>> idx_slot;
    // Prefix-cache device-pool snapshot staging, one pinned buffer per
    // attention layer so the per-layer D2H copies can be enqueued without
    // stalling the prefill pipeline.  q4_forward_impl waits the pending
    // copies at the end of the forward and converts them into the checkpoint
    // slot.
    struct pc_cap_t {
        sycl::half * buf = nullptr;
        size_t cap = 0;
        int dev = -1;
        bool pending = false;
        int st = -1;
        size_t npo = 0;
        size_t nr = 0;
        sycl::event ev;
    };
    std::vector<pc_cap_t> pc_cap;
    // Per-device pinned handoff staging for the host -> device pool/ring copy
    // that happens once per (layer, slot) at the first sparse decode token.
    struct handoff_t {
        int dev = -1;
        float * stage = nullptr;
        size_t cap = 0;
        sycl::event ev;
        bool ev_valid = false;
    };
    std::vector<handoff_t> handoff;
    // Per-attention-layer pinned staging for the D2H inputs (mixed/q/k/v) and
    // the sparse attention's H2D output.  Allocated lazily and grown to the
    // largest chunk seen; a pageable std::vector makes the copy synchronous
    // and the q4 box's in-order queue drain was the cost.
    struct stage_t {
        float * mixed = nullptr;
        float * iq = nullptr; // PF_QSA_IDX_DEV: normed+RoPEd q, [cap_i][inh*id]
        float * ik = nullptr; // PF_QSA_IDX_DEV: raw indexer key, [cap_i][id]
        size_t cap = 0;     // tokens: mixed
        size_t cap_i = 0;   // tokens: iq/ik
        int dev = -1;
        // Host sparse attention's scratch.  The selected rows are gathered from
        // the paged pool (dequantized) into a compact f32 buffer; a prefill chunk
        // gathers the union of its rows' selections once per layer.
        std::vector<float> gk, gv; // compact rows: [npos][n_head_kv*head_dim]
        // Pinned per-block staging for the gather's D2H copies (K/V data and,
        // for i8/i4, their scale planes).  Grown on demand; freed with the
        // rest of the per-layer staging in ~engine.
        uint8_t * sbk = nullptr, * sbv = nullptr, * sbsk = nullptr, * sbsv = nullptr;
        size_t cap_sbk = 0, cap_sbv = 0, cap_sbsk = 0, cap_sbsv = 0;
        std::vector<int32_t> gpos;  // union of selected positions (ascending)
        std::vector<uint8_t> gused; // per-position membership bitmap
        std::vector<int32_t> gmap;  // position -> compact row (-1 = absent)
        std::vector<int32_t> gblk;  // unique blocks in gpos
        std::vector<int32_t> grange; // [start,end) in gpos per gblk entry
        std::vector<int32_t> gstage; // staging block index per gblk entry
        std::vector<int32_t> grun_start, grun_len; // coalesced block runs
        std::vector<int32_t> gsel;  // one row's mapped selection
        std::vector<int32_t> gsel_all, goff, gcnt; // every row's selection
    };
    std::vector<stage_t> stage;
    // The host sparse path's Q and output staging is shared across the
    // attention layers of one device: only one layer runs inline at a time, and
    // per-layer copies cost ~30 MB x 12 of pinned USM (which the Level Zero
    // driver charges against the card) at a 1024-token chunk.
    struct host_stage_t {
        float * q = nullptr;
        float * out = nullptr;
        size_t cap_q = 0, cap_out = 0;
        int dev = -1;
        // The H2D of the host attention output is asynchronous; the buffer is
        // shared by the device's attention layers, so the next layer's memset
        // must not overwrite it before the copy has read it.
        sycl::event out_ev;
        bool out_pending = false;
    };
    std::vector<host_stage_t> host_stage;
    bool devattn = true; // PF_QSA_DEVATTN (default on, Stage 2; =0 keeps host)
    bool pf_dev = true;  // PF_QSA_PF_DEV: device sparse *prefill* (see docs 18 §4)
    int pf_wave = 8;     // PF_QSA_PF_WAVE: prefill rows per compact pool
    // PF_QSA_DEVATTN scratch.  Per device: the compact f16 K/V pool (the same
    // [block][kv head][kBlockSize token][head_dim] layout as the paged pool)
    // and its sequential table + selected-index buffer.  Per attention layer:
    // a device step_info (filled by qsa_sinfo_launch) and the pinned host
    // `sel` staging, which is per layer so a later layer's selector cannot
    // overwrite it before its H2D copy has completed.
    struct dev_buf {
        int dev = -1;
        sycl::half * ck = nullptr;
        sycl::half * cv = nullptr;
        // i8/i4 KV: the compact pool carries the same per-32 fp16 scale plane
        // as the paged pool, so the ordinary (scale-aware) attention kernel can
        // read it; f16/bf16/f32 leave these null.
        sycl::half * cks = nullptr;
        sycl::half * cvs = nullptr;
        int32_t * dsel = nullptr;  // [id_rows][cap_keys] (whole chunk per-layer, one tile staged)
        int32_t * dcounts = nullptr; // [id_rows] selected-key count per row
        int32_t * tab = nullptr; // identity compact block table (device)
        int32_t * htab = nullptr; // pinned staging for the one-time table copy
        float * scores = nullptr; // PF_QSA_SEL_DEV: per-pool selector scores [max_seq/kp+1]
        int32_t * dpools = nullptr; // PF_QSA_SEL_DEV: selected pool ids
        qsa_dyn_info * dyn = nullptr; // sparse decode graph: device per-token QSA geometry
        // PF_QSA_TOPK_PAR scratch for the multi-work-group exact radix select:
        // two global 256-bin histograms (double-buffered so each pass's finalize
        // zeroes the next buffer and no separate memset launch is needed), the
        // radix prefix/remaining counters, and the gather's global slot counter.
        // One set per device; the decode selector and the prefix are enqueued in
        // order.
        uint32_t * thist = nullptr; // [2][256]
        uint64_t * tpref = nullptr; // [1]
        int32_t * trem = nullptr;   // [1]
        int32_t * tcnt = nullptr;   // [1]
        // PF_QSA_PF_SEL_DEV: the *current* layer's selector pool, staged to the
        // device for the score kernel and overwritten per layer.  The host pool
        // is authoritative (the host update runs every chunk), so this is one
        // buffer per device, not one per (layer, slot); at 128k the 128k KV +
        // full expert residency leave only ~20 MB of device headroom and the
        // per-layer pools did not fit.
        sycl::half * pool_stage = nullptr; // [max_seq/kp + 2][idx_head_dim]
        int cap_pool_stage = 0;
        // f32 scratch for the per-layer device update's completed-pool average
        // (the norm/RoPE stage reads it back in f32).  One per device.
        float * poolf = nullptr; // [kMaxB*kMaxT/kp + 2][idx_head_dim]
        // PF_QSA_PF_SEL_DEV: per-row scores/pools for a prefill chunk.
        float * r_scores = nullptr; // [cap_rows][cap_sc_pool]
        int32_t * r_pools = nullptr; // [cap_rows][512]
        int cap_rows = 0;
        int cap_sc_pool = 0;
        int cap_keys = 0;
        int cap_blocks = 0;
        int cap_wave = 0; // prefill rows per compact pool
        int cap_pool = 0; // scores/dpools capacity
    };
    std::vector<dev_buf> dev;
    struct dev_aux {
        int dev = -1;
        // Multi-row prefill staging, [kMaxB*kMaxT][cap_keys]; allocated lazily
        // by qsa_devattn_hsel_ensure() only on the host-selector prefill
        // fallback (the default device-selector prefill and every decode path
        // never use it, saving ~80 MiB of pinned host memory on the 35B).
        int32_t * hsel = nullptr;
        int32_t * hcnt = nullptr;
        step_info * sinfo = nullptr; // device, one wave of rows
        // PF_QSA_EARLY decode path: the `sel` H2D is issued without waiting, so
        // its pinned source must not be overwritten while the copy is in
        // flight.  Two cap_keys-wide buffers are round-robined; before writing
        // one, the copy that last read it (two calls ago) is waited for.  The
        // prefill staging above is separate, so the two paths cannot collide.
        int32_t * dsel_stage[2] = {nullptr, nullptr};
        sycl::event dsel_ev[2];
        bool dsel_ev_valid[2] = {false, false};
        int dsel_par = 0;
    };
    std::vector<dev_aux> aux;

    // PF_QSA_TIME: the host QSA split, accumulated over one forward.  `copy`
    // is the D2H waits, `gemv` the indexer projections (q is skipped when no
    // selector runs), `upd` the per-token norm/RoPE/pool/mirror update, `sel`
    // the selector and `attn` the sparse attention.  `rows`/`nsel` size the
    // selector and the attention.
    double copy_ms = 0.0;
    double gemv_ms = 0.0;
    double upd_ms = 0.0;
    double sel_ms = 0.0;
    double attn_ms = 0.0;
    long rows = 0;
    long nsel = 0;
    // Per-call scratch hoisted out of qsa_attention/qsa_apply_update: the dense
    // decode defer path runs for every attention layer every token, and fresh
    // pos/slot/iq/ik vectors there were four heap allocations per layer.
    std::vector<int> pos_scratch_, slot_scratch_;
    std::vector<float> iq_scratch_, ik_scratch_;

    // MTP verify rollback (mode-2 verify with n_tok = k+1 rows): per attention
    // layer, the device ring before the verify and the raw indexer keys of its
    // rows.  A partial accept rolls the ring back to the accepted prefix before
    // the next verify updates it; without this the speculative rows overwrite
    // the ring cells the next batch reads for the incomplete pool (kp = 4,
    // n_tok = 5 means the last kp rows overwrite every ring slot including the
    // first accepted row's).  The pools completed only by rejected rows are
    // recomputed by the next verify before the selector reads them; the accepted
    // pools are recomputed by the rollback's accepted-prefix update.
    struct mtp_snap_t {
        bool valid = false;
        int dev = -1;
        int slot = 0;
        int pos0 = 0;
        int rows = 0;
        int cap_rows = 0;
        int kp = 0, id = 0, n_rot = 0;
        float rope_base = 0.f, eps = 0.f;
        const float * k_norm = nullptr;
        sycl::half * pre_ring = nullptr;
        float * kraw = nullptr;
    };
    std::vector<mtp_snap_t> mtp_snap;
    // PF_Q4_MTP_SELFTEST: full save/restore of the QSA state (host cache and
    // device ring/pool) around the same-state plain reference, which otherwise
    // advances the indexer state past the prompt before the MTP cycles start.
    struct selftest_save_t {
        bool active = false;
        int slot = 0;
        struct layer_t {
            bool has_host = false;
            std::vector<float> pool, ring;
            int n_pool = 0;
            bool has_dev = false;
            int dev = -1;
            bool ready = false;
            std::vector<sycl::half> dpool, dring;
        };
        std::vector<layer_t> layers;
    };
    selftest_save_t selftest_save;
};

} // namespace si
