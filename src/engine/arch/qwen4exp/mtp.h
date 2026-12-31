#pragma once
// Qwen4-35B-A3B NextN draft head, phase 1: bind the bundled blk.<n_layer>
// block + nextn.* projection/head and measure the teacher-forced acceptance
// of its argmax against the trunk's own greedy token.
//
// The draft is NOT part of the shipped forward.  It runs on the host through
// the same CPU kernels the `--device cpu` qwen4exp path uses, so the acceptance
// number is a property of the block's weights/geometry, not of a new GPU path.
// `PF_Q4_MTP_DRAFT=1` is the opt-in (default off; a normal run never touches
// any of this).
//
// Shapes/alignment (see docs/design/18-qwen4exp.md and the qwen35 MTP
// alignment in spec/mtp.cpp):
//   row at token position p:  (emb(t_p), h_{p-1}) -> t_{p+1}
// where h is the trunk's *raw* final HC residual (hc*n_embd wide, before the
// output HC mixer) at position p-1 -- the qwen4exp analogue of qwen35's
// pre-output-norm hidden.  The draft's own next-step h is its raw final HC
// residual at the row it just ran.
//
// Input projection (tensor shapes are authoritative):
//   enorm  [n_embd]          RMSNorm of emb(t_p) (one norm, shared per stream)
//   hnorm  [hc*n_embd]       per-stream gammas; the RMS statistic is one over
//                            the whole hc*n_embd residual (not per stream)
//   eh_proj [2*n_embd -> n_embd] applied once per stream to
//   [enorm(emb); rms_global(h)*hnorm_stream]
// The draft block is a full-attention qwen4exp layer (HC attn/ffn + dense
// attention + routed/shared MoE).  At the contexts measured here QSA selects
// every key, so the reference uses the dense paged-attention kernel.  Its
// output head is nextn.hc_head_{norm,down,up}, the analogue of the trunk's
// output_hc_*; the collapsed n_embd hidden then reads the shared LM head.
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include <sycl/sycl.hpp>

#include "kernels.h"
#include "model_types.h"

namespace si {

struct engine;

struct q4_mtp_state {
    int cap = 0;
    int hc = 0, hc_dim = 0, low_rank = 0, n_embd = 0, n_head = 0, n_head_kv = 0, head_dim = 0;
    int n_vocab = 0, n_rot = 0, n_ff = 0, n_expert = 0, top_k = 0;
    int max_blocks = 0;

    // Draft paged KV (f32).  `tables` is the identity block table of one slot;
    // the CPU attention kernels take the same layout as the engine's pool.
    std::vector<float> kv_k, kv_v;
    std::vector<float> cyc_k, cyc_v;
    std::vector<int32_t> tables;

    // Scratch, one row.
    std::vector<float> emb, cat, x, res, xn, lo, gate, inj, mixed;
    std::vector<float> qbuf, kbuf, vbuf, attn, block;
    std::vector<float> sh, shout, logits_moe, acc, hout, logits;
    std::vector<int32_t> ids;
    std::vector<float> wts;

    bool use_cycle = false;
};

// ---------------------------------------------------------------------------
// Phase 2: the draft step on the device.  It runs the same one-block arithmetic
// as the host reference above through the shared GPU kernels (HC norm/mix/
// combine, the raw GEMV, dense paged attention, the router/CSR/grouped expert
// GEMMs and the shared expert), with a private f16/i8/i4 KV ring, and reads the shared
// LM head on the primary device.  The draft block's tensors are uploaded once
// (they live outside `model::layers`, so the generic upload never sees them).
//
// Draft dense weight stores.  Two native forms are kept:
//   * Q8_0 sidecar: the GGUF Q8_0 blocks are copied verbatim into the grouped
//     layout the shared `i8_grp_*` GEMV kernels consume (`w8` row-major int8,
//     `wsc` the g-major f16 per-32-group scales).  No re-quantization.
//   * Q5_K bundled block: the native Q5_K grid is packed into the `k5t` planes
//     (4-bit nibble + 5th-bit planes + per-32 f16 step/off) and consumed by
//     dense_k5_gemm_launch / the native k5 kernels; no int8 conversion copy.
// The routed experts stay in their raw GGUF block layout.
struct q4_mtp_i8w {
    const int8_t * w8 = nullptr;
    const uint16_t * wsc = nullptr;
    const uint8_t * k5_vals = nullptr;
    const uint8_t * k5_hi = nullptr;
    const uint16_t * k5_scales = nullptr;
    const uint16_t * k5_off = nullptr;
    int K = 0, N = 0;
    bool is_k5() const {
        return k5_vals != nullptr;
    }
    bool is_q8() const {
        return w8 != nullptr;
    }
};

struct q4_mtp_gpu_state {
    int dev = 1; // backend the draft block runs on (the LM head stays on 0)
    int cap = 0, max_blocks = 0;
    int hc = 0, hc_dim = 0, low_rank = 0, n_embd = 0, n_head = 0, n_head_kv = 0, head_dim = 0;
    int n_vocab = 0, n_rot = 0, n_ff = 0, n_expert = 0, top_k = 0, n_ff_exp = 0;
    float attn_scale = 0, eps = 0, rope_base = 0;

    // Private KV ring + identity block table.  Storage type is selected by
    // PF_Q4_MTP_DRAFT_KV (f16|i8|i4; unset = auto: i8, or i4 above a 256k
    // configured context on a profile with the QSA i4 DPAS path).  f16 stores half rows; i8 stores int8 rows
    // and i4 packed nibble rows (head_dim/2 bytes), both with one fp16 scale per
    // 32 head dims in the separate ksc/vsc planes (same layout as the shared
    // paged KV).  The k/v pointers hold whichever row width kv_type selects.
    kv_dtype_t kv_type = kv_dtype_t::f16;
    void * kv_k = nullptr, * kv_v = nullptr;
    sycl::half * kv_ksc = nullptr, * kv_vsc = nullptr;
    int32_t * tables = nullptr;
    // Draft QSA indexer state (the draft block is itself a QSA layer above the
    // dense-equivalence budget): private f16 pool/ring for the draft layer's
    // indexer, selector scratch, and the uploaded BF16 indexer projections.  The
    // draft attention falls back to dense when the indexer weights are absent or
    // pos+1 is within the dense budget.
    bool idx_ok = false;
    int idx_inh = 0, idx_id = 0, idx_top_k = 0, idx_kp = 0, idx_n_pool_max = 0;
    const void *idx_q_proj = nullptr, *idx_k_proj = nullptr;
    const float *idx_q_norm = nullptr, *idx_k_norm = nullptr;
    float *idx_qact = nullptr;    // [inh*id]
    float *idx_kraw = nullptr;    // [commit_max*id]
    float *idx_poolf = nullptr;   // [commit_max*id]
    float *idx_scores = nullptr;  // [cap/kp+2]
    sycl::half *idx_pool = nullptr;
    sycl::half *idx_ring = nullptr;
    int32_t *idx_pools = nullptr; // [512]
    int32_t *idx_sel = nullptr;   // [top_k+kp]
    uint32_t *idx_hist = nullptr; // [512]
    uint64_t *idx_pref = nullptr;
    int32_t *idx_rem = nullptr, *idx_cnt = nullptr;
    int idx_sel_cap = 0;
    int idx_kraw_cap = 0;
    // Set by q4_mtp_generate when the request can actually reach the sparse
    // draft selector budget; otherwise the indexer state is never maintained
    // (the dense short-context path pays nothing extra).
    bool idx_used = false;
    // host USM step_info (kernels read it)
    step_info * info = nullptr;

    // device scratch (one row)
    float * cat = nullptr;    // [hc][2*n_embd]
    float * res = nullptr;    // [hc*n_embd]
    float * res2 = nullptr;   // [hc*n_embd] second residual buffer (fused combine+down)
    float * xn = nullptr;     // [hc*n_embd]
    float * lo = nullptr;     // [low_rank]
    float * gate = nullptr;   // [hc*n_embd]
    float * inj = nullptr;    // [hc]
    float * mixed = nullptr;  // [n_embd]
    float * qbuf = nullptr;   // [n_head*2*head_dim]
    float * kbuf = nullptr;   // [n_head_kv*head_dim]
    float * vbuf = nullptr;
    float * attn_out = nullptr; // [n_head*head_dim]
    float * partials = nullptr; // [n_head*nsp*(2+head_dim)]
    float * block = nullptr;    // [n_embd]
    float * sh = nullptr;       // [2*n_ff]
    float * shout = nullptr;    // [n_embd]
    float * hout = nullptr;     // [n_embd] on `dev`
    float * hout0 = nullptr;    // [n_embd] on device 0
    float * logits = nullptr;   // [n_vocab] on device 0
    int32_t * argmax = nullptr; // [1] on device 0
    float * moe_logits = nullptr;
    int32_t * ids = nullptr, *csr_off = nullptr, *csr_cur = nullptr, *csr_active = nullptr, *csr_pair = nullptr,
              *csr_nact = nullptr, *slot_map = nullptr;
    float * wts = nullptr, *moe_h = nullptr, *moe_acc = nullptr;
    // Q8_0 routed-experts dp4a path: activation quant tile for gate/up (1
    // row of n_embd) and down (top_k rows of n_ff_exp).
    int8_t *moe_xq = nullptr;
    uint16_t *moe_asa = nullptr;
    float *moe_xs = nullptr;
    // verify-head scratch on the primary device (the trunk HC head + LM head).
    // The batched head reads the LM head once for all n verify rows; the split
    // form runs the lower/upper vocab halves on devices 0/1 and merges the two
    // per-row partial argmaxes on the host.  kMaxVerifyRows = max MTP k + 1.
    static constexpr int kMaxVerifyRows = 9;
    float * vxn0 = nullptr, *vlo0 = nullptr, *vgate0 = nullptr;
    float * vhout0 = nullptr;   // [kMaxVerifyRows][n_embd] on dev 0
    float * vlogits = nullptr;  // [kMaxVerifyRows][n_vocab] full, or [kMaxVerifyRows][half] when split
    int vn = 0;                 // rows in the current verify
    // Batch-head planes on the primary device (full grouped-int8 head store).
    const int8_t * head_w8 = nullptr;
    const uint16_t * head_wsc = nullptr;
    bool head_i8_ok = false;
    // Split verify head (device 1 half store + device-local logits/argmax).
    float * vhout1 = nullptr;      // [kMaxVerifyRows][n_embd] on dev 1
    float * vlogits_hi = nullptr;  // [kMaxVerifyRows][n_hi] on dev 1
    int32_t * varg_buf0 = nullptr; // [2*kMaxVerifyRows] on dev 0: idx then val
    int32_t * varg_buf1 = nullptr; // [2*kMaxVerifyRows] on dev 1
    float * h_vhout_stage = nullptr; // host-USM staging for the split activation rows
    int32_t * h_arg_buf0 = nullptr, *h_arg_buf1 = nullptr;
    int vhead_half = 0;
    bool vhead_split = false; // the last verify used the split head
    bool vhead_split_ok = false;
    int vargmax[kMaxVerifyRows] = {};
    // Verify-row capacity actually allocated (k+1 for the request's k, grown on
    // demand; the verify history/snapshot buffers dominate device memory).
    int verify_rows = 0;
    std::vector<size_t> verify_alloc; // per-device bytes of the verify buffers
    bool vargmax_valid = false;

    // device weights
    std::vector<void *> owned;
    const void *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr;
    const void *ffn_gate = nullptr, *ffn_up = nullptr, *ffn_down = nullptr;
    const void *eh_proj = nullptr, *out_head = nullptr;
    const float *enorm = nullptr, *hnorm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    const float *enorm_host = nullptr, *hnorm_host = nullptr;
    const float *hca_norm = nullptr, *hcf_norm = nullptr, *hc_head_norm = nullptr;
    const void *hca_down = nullptr, *hca_up = nullptr, *hca_inject = nullptr;
    const void *hcf_down = nullptr, *hcf_up = nullptr, *hcf_inject = nullptr;
    // F32 inject planes when the bundled draft's inject is not in a native
    // q4_up_gemv layout (Q5_K); the i8 dense draft path consumes these and the
    // batch staging kernel uses hca_inject_f32 directly.
    const float *hca_inject_f32 = nullptr, *hcf_inject_f32 = nullptr;
    const void *hc_head_down = nullptr, *hc_head_up = nullptr;
    const void *expert_g = nullptr, *expert_u = nullptr, *expert_d = nullptr;
    size_t pg = 0, pu = 0, pd = 0;
    uint32_t gt = 0, ut = 0, dt = 0;
    const void *gate_inp = nullptr, *gate_inp_shexp = nullptr;
    uint32_t gate_inp_type = 0, gate_inp_shexp_type = 0;
    wt hca_inject_wt{}, hcf_inject_wt{}, eh_proj_wt{};
    // Native dense weight planes (PF_Q4_MTP_I8GEMV): Q8_0 sidecar (verbatim
    // grouped planes, i8_dense) or bundled Q5_K (native k5t planes, k5_dense).
    bool i8_dense = false;
    bool k5_dense = false;
    q4_mtp_i8w i8_wq, i8_wk, i8_wv, i8_wo;
    q4_mtp_i8w i8_ffn_gate, i8_ffn_up, i8_ffn_down;
    q4_mtp_i8w i8_hca_down, i8_hca_up, i8_hca_inject, i8_hcf_down, i8_hcf_up, i8_hcf_inject;
    q4_mtp_i8w i8_hc_head_down, i8_hc_head_up;
    q4_mtp_i8w i8_eh;
    // Native 5-bit (Q5_K) dense path scratch: grouped activation tile for
    // dense_k5_gemm_launch (xq [rows][K], asa [rows][K/32], xs [rows][K/32]).
    int8_t * k5_xq = nullptr;
    uint16_t * k5_asa = nullptr;
    float * k5_xs = nullptr;
    int k5_rows_cap = 0;
    int k5_k_cap = 0;
    int8_t * eh_xq = nullptr;   // [hc][2*n_embd] quantized NextN input tile
    uint16_t * eh_asa = nullptr; // [hc][2*n_embd/32]
    float * eh_xs = nullptr;    // [hc][2*n_embd/32]
    // Batched prompt staging (PF_Q4_MTP_COMMIT_BATCH, default 8): up to
    // commit_batch_cap positions share the draft attention prefix's weight
    // streams through the M-row verify kernels.  The per-token path remains for
    // the tail and for non-35B / non-i8 geometries.
    int commit_batch_cap = 0;
    int commit_big_cap = 0;
    float * cb_res = nullptr, * cb_xn = nullptr, * cb_lo = nullptr, * cb_inj = nullptr, * cb_mixed = nullptr;
    float * cb_q = nullptr, * cb_k = nullptr, * cb_v = nullptr;
    float * cb_gate = nullptr; // [T][hc_per_token] for the native k5 M-row HC mixer
    int8_t * cb_eh_xq = nullptr;
    uint16_t * cb_eh_asa = nullptr;
    float * cb_eh_xs = nullptr;
    int8_t * cb_dn_xq = nullptr;
    uint16_t * cb_dn_asa = nullptr;
    float * cb_dn_xs = nullptr;
    int8_t * cb_qkv_xq = nullptr;
    uint16_t * cb_qkv_asa = nullptr;
    float * cb_qkv_xs = nullptr;
    float * cb_inj_f32 = nullptr;
    uint16_t * cb_dn_wsc_t = nullptr;
    // Shared-embedding NextN-input staging (PF_Q4_MTP_EH_SHARED): compact
    // activation rows quantized as enorm [T][n_embd] and hnorm*hprev
    // [T*hc][n_embd] instead of T*hc duplicated [2*n_embd] cat rows.
    int8_t * cb_emb_xq = nullptr, * cb_hp_xq = nullptr;
    uint16_t * cb_emb_asa = nullptr, * cb_hp_asa = nullptr;
    bool cb_eh_shared = false;

    // Pipelined prompt staging (PF_Q4_MTP_COMMIT_PIPE): ping-pong pinned cat
    // and step_info slots so commits can enqueue without a per-token drain.
    float * commit_cat_dev[2] = {nullptr, nullptr};
    float * commit_cat_host[2] = {nullptr, nullptr};
    step_info * commit_info[2] = {nullptr, nullptr};
    sycl::event commit_ev[2];
    bool commit_ev_v[2] = {false, false};
    int commit_slot = 0;

    // gemv segment rings (the draft device and the primary device)
    gemv_seg * segs = nullptr, *hsegs = nullptr;
    gemv_seg * segs0 = nullptr, *hsegs0 = nullptr;
    int seg_cap = 0, seg_used = 0;

    // Pinned host staging for the draft step: the 8 KiB hidden crossing to
    // the primary device (and, with the split head, back from it) and the
    // 32 KiB residual handed to the next draft step.
    float *hstage_host = nullptr;
    float *hnext_host = nullptr;
    // Device bytes owned by this state, per device (added to the engine's
    // dev_used_bytes_ accounting and subtracted on free).
    std::vector<size_t> alloc_dev;
    // Cache key (sidecar path | geometry | device | cap); empty on a fresh state.
    std::string cache_key;

    std::vector<float> h_emb, h_enorm, h_cat, h_hprev;
    // Device-resident draft chain: the draft's NextN input is assembled on
    // `dev` from a pinned enorm(emb(tok)) row and hprev = the previous draft
    // residual already resident in `res` (no per-step residual D2H/H2D and no
    // host cat copy).  What the captured draft command graph reads at replay:
    // info_dev (pos/tokens updated through pinned h_fields), emb_norm_dev and
    // the dedicated stable descriptor ring gsegs/hgsegs.
    step_info * info_dev = nullptr;
    int32_t * h_fields = nullptr;    // pinned host: [0]=pos, [1]=token id
    float * emb_norm_dev = nullptr;  // [n_embd] on `dev`
    float * h_emb_norm = nullptr;    // pinned host [n_embd]
    float * h_prev_stage = nullptr;  // pinned host [hc_dim] residual crossing
    gemv_seg * gsegs = nullptr;      // device descriptor array for the chain
    gemv_seg * hgsegs = nullptr;     // pinned host mirror (stable after capture)
    int gseg_cap = 0, gseg_used = 0;
    void * graphs = nullptr;         // opaque q4_mtp_draft_graphs
    bool chain_ok = false;
    // same-state reference snapshots (selftest / proofs)
    std::vector<std::vector<float>> sv_gdn, sv_conv;
    std::vector<float> sv_ple_hist;
    std::vector<int32_t> sv_ple_prev;
    int sv_ple_nhist = 0;
};

// Upload the draft block's weights and allocate the private KV/scratch.  `cap`
// is the deepest position the ring must hold.  Returns false (and prints one
// line) when the draft cannot be staged on `dev`.  Pinned-staged upload; all
// device allocations are accounted in dev_used_bytes_.
bool q4_mtp_gpu_init(engine & e, q4_mtp_gpu_state & st, int cap, int dev);
void q4_mtp_gpu_free(engine & e, q4_mtp_gpu_state & st);
// Engine-cached form used by q4_mtp_generate: reuse the resident draft state
// when (sidecar path, geometry, device, cap) matches, zeroing only the
// mutable KV ring/step state; otherwise build it.  `out` is owned by
// e.q4x_.q4_mtp_gpu and survives until q4_mtp_gpu_cache_free.
bool q4_mtp_gpu_cache_acquire(engine & e, q4_mtp_gpu_state *& out, int cap, int dev, int verify_rows = 0);
// Prewarm the cached draft state at engine setup (before q4_build_down_i8) so
// the down-int8 allocator sees its real footprint instead of a fixed reserve.
bool q4_mtp_gpu_cache_prewarm(engine & e, int cap, int dev, int verify_rows);
void q4_mtp_gpu_cache_free(engine & e);
size_t q4_mtp_gpu_state_bytes(const q4_mtp_gpu_state & st);

// Teacher-forced commit of one prefix position (writes the private KV, no head).
void q4_mtp_gpu_commit(engine & e, q4_mtp_gpu_state & st, int32_t tok, const float * h_prev_host, int pos);

// One draft step at `pos`: the block + the NextN head + the shared LM head.
// `h_prev_host` is the raw HC residual of the previous position (null = zeros).
// The draft's own residual for the next step is written to h_next_host.
// Returns the argmax token.
int q4_mtp_gpu_step(engine & e, q4_mtp_gpu_state & st, int32_t tok, const float * h_prev_host, int pos,
                    float * h_next_host);

// Time one draft step's device span (a barrier pair around step), for the gate
// measurement.  Returns milliseconds of device time.
double q4_mtp_gpu_step_timed(engine & e, q4_mtp_gpu_state & st, int32_t tok, const float * h_prev_host, int pos,
                             float * h_next_host, int * tok_out);

// Verify/rollback (phase 2).  The verify is a batched forward of n consecutive
// positions at `pos`; it leaves each row's logits in `st.vlogits` (device 0) and
// snapshots the per-token recurrent state.  On a partial accept, roll back to
// `j` (0-based last accepted row).
void q4_mtp_verify(engine & e, q4_mtp_gpu_state & st, const std::vector<int> & toks, int pos);
void q4_mtp_rollback(engine & e, q4_mtp_gpu_state & st, int j, const std::vector<int> & toks);
// Whole pre-verify recurrent state (GDN slot 0, conv window, PLE history/ring).
void q4_mtp_state_save(engine & e, q4_mtp_gpu_state & st);
void q4_mtp_state_load(engine & e, q4_mtp_gpu_state & st);

// Read one verify row's argmax (device -> host).
int q4_mtp_verify_argmax(engine & e, q4_mtp_gpu_state & st, int row);

// CLI speculative loop (greedy only), used by `gen --mtp`.  `gp.speculative_greedy()`
// must hold.  Falls back to the plain generate when the draft is unavailable.
std::vector<int> q4_mtp_generate(engine & e, const std::vector<int> & prompt, const struct gen_params & gp,
                                 const std::function<bool(int)> & cb, std::vector<float> * first_logits);

// True when the loaded model carries the bundled NextN block and
// PF_Q4_MTP_DRAFT is set.
bool q4_mtp_enabled(const engine & e);

// Allocate the host scratch/KV for `cap` positions.
void q4_mtp_init(engine & e, q4_mtp_state & st, int cap);

// Copy the trunk's final HC residual for the last decoded row (hc_dim floats).
// Call after decode_batch has synced.
void q4_mtp_capture_residual(engine & e, float * out);

// Teacher-forced commit: run the draft block at `pos` on (tok, h_prev) and
// write its K/V into the base pool.  No LM head.
void q4_mtp_commit(engine & e, q4_mtp_state & st, int32_t tok, const float * h_prev, int pos);

// Copy the committed base KV into the cycle scratch so a draft chain can append
// to it without polluting the base.
void q4_mtp_cycle_begin(engine & e, q4_mtp_state & st);

// One draft token at `pos` against the cycle KV, with the draft head + shared
// LM head.  Writes n_vocab logits and the raw HC residual (hc_dim) to h_out.
void q4_mtp_step(engine & e, q4_mtp_state & st, int32_t tok, const float * h_prev, int pos, float * logits,
                 float * h_out);

// Diagnostic: the TRUNK's own output mixer + shared LM head applied to a raw
// HC residual.  q4_normal_head(hid[p-1]) must reproduce the trunk's argmax at
// p-1, which validates both the captured residual and the head arithmetic the
// draft uses.
void q4_normal_head(engine & e, const float * h_res, float * logits);

} // namespace si
