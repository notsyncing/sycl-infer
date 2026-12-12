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
#include <vector>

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
