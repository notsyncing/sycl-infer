#pragma once
#include <sycl/sycl.hpp>                // IWYU pragma: keep
#include <sycl/ext/oneapi/bfloat16.hpp> // IWYU pragma: keep
#include <cstdint>

#include "kv_type.h" // IWYU pragma: keep (re-exported for the kernel TUs)
#include "w8.h"

namespace si {

constexpr int kMaxT = 32;      // max tokens per row (prefill chunk)
constexpr int kI8Q = 32;       // int8/int4 KV: head dimensions per quant scale
constexpr int kMaxB = 32;      // max concurrent sequences (continuous batching)
constexpr int kMaxRows = 32;   // max rows in the per-token buffers
constexpr int kBlockSize = 32; // paged KV cache block size (tokens)

constexpr int kMaxSplits = 64; // partial-buffer capacity (prefill K-split)
// decode K-split capacity.  The decode attention is occupancy bound and its
// useful warp count is bounded by one occupancy wave (~8 warps per compute
// unit), so the engine derives dec_splits from n_head and the device's compute
// units (see engine.cpp) and this is only the hard ceiling.  The partials
// buffers are sized from the runtime dec_splits, not from this constant.
// Measured optima: 27B (n_head 24, 512 EUs) 160, 0.8B (n_head 8) ~416-480.
constexpr int kMaxDecSplits = 512;
// Prefix-cache snapshot map length.  Block boundaries are indexed *modulo*
// this ring, not by their absolute prompt position: a forward covers at most
// kMaxB*kMaxT tokens, i.e. kMaxB*kMaxT/kBlockSize boundaries, so there is no
// aliasing inside one forward however deep the prompt is.  The MTP verify also
// indexes it per token (0 .. kMaxB*kMaxT-1), which is why it must stay at least
// kMaxB*kMaxT.
constexpr int kPcMapLen = 1024;
static_assert(kMaxB * kMaxT <= kPcMapLen, "MTP per-token snapshots index 0..kMaxB*kMaxT-1");
static_assert(kMaxB * kMaxT / kBlockSize < kPcMapLen, "a forward's boundary span must fit the ring");
// max merged vision tokens one image may contribute to a prompt (bounds the
// engine's image-embedding buffer and the vision scratch buffers)
// MinerU's layout page is 1036x1036 = 37x37 merged tokens (1369), so the old
// 1024 budget could not hold one page.  4096 also covers a large block crop.
constexpr int kMaxImgTokens = 4096;
// max ViT patch tokens one image may produce (4 patches per merged token); the
// device vision buffers are sized from this
constexpr int kMaxImgPatches = 4 * kMaxImgTokens;

// one GEMV output segment (for batched multi-segment launches)
struct gemv_seg {
    const void * w;  // quantized weight rows [n_rows][K]
    uint32_t type;   // ggml type of w
    int32_t K;       // input length
    int32_t n_rows;  // number of output rows
    int32_t dev = 0; // backend device index (multi-device grouping)
    const float * x; // input activations, row stride x_stride
    int32_t x_stride;
    const float * act_up; // if non-null: x is activated as silu(x)*act_up
    float * out;          // output, row stride out_stride
    int32_t out_stride;
    const float * residual; // optional residual to add
    float alpha;            // output multiplier
    // optional pre-extracted per-32-value (scale, min) pairs in fp32, row-major
    // [n_rows][K/32]: lets the decode GEMV skip the packed 6-bit scale decode
    const sycl::float2 * meta32 = nullptr;
    // optional device pointer to the *raw* GGUF bytes for this tensor, used by
    // the fp32 dequant GEMV.  It travels with the segment because seg_plan
    // sorts segments by (device, type), so a positional binding would attach
    // each tensor's copy to the wrong segment.  Only PF_MTP_LAYER_EXACT sets
    // it; every shipping path uses `w`.
    const void * w_raw = nullptr;
    // DP4A path: when w8.vals != nullptr this segment runs on the int8 GEMM
    // with activations quantized by xq_launch into the shared x8 scratch.
    w8t w8;
    const int8_t * x8 = nullptr;
    const sycl::float2 * xmeta = nullptr; // activation scales (fp32!)
    const int32_t * xsumq = nullptr;
    // CPU-only: run the integer GEMV straight from the GGUF blocks in `w`
    // (type/K/n_rows are the real tensor geometry), no SIn packing needed.
    bool i8 = false;
    // XMX/decode path: int8 oneDNN weight, row-major [n_rows][K] with one fp32
    // scale per row in `wsc` (`wi8` points into the oneDNN weight buffer).  The
    // decode GEMV reads this instead of the oneDNN primitive (M=1 is dominated
    // by per-call overhead there).
    const int8_t * wi8 = nullptr;
    const float * wsc = nullptr;
};

// scalar state shared between kernels of one step (device memory)
struct step_info {
    int32_t n_rows;                // rows (sequences) in this step: 1 or B
    int32_t n_real;                // tokens per row (prefill chunk length or 1)
    int32_t tpb;                   // token slots per row buffer (row = r*tpb + t)
    int32_t pos[kMaxB];            // first position of each row
    // Per-row real token count for chunk-batched prefill (mode 2): the last
    // row of a batch may be partial when the prompt is not a multiple of
    // kMaxT.  0 means "use n_real" (mode 0/1 and graph-replay callers).
    int32_t n_real_row[kMaxB];
    int32_t slot[kMaxB];           // state slot / KV block-table row per row
    int32_t active[kMaxB];         // 1 if the row participates
    int32_t tokens[kMaxB * kMaxT]; // token ids (row * kMaxT + t)
    // ---- prefix-cache state snapshots (PF_PREFIX_CACHE) -------------------
    // A tracked prefill writes the conv/GDN state at every completed 32-token
    // block boundary into the checkpoint pool: `pc_active` is 1 only during
    // the forward of that prefill, and `pc_row_slot[b % kPcMapLen]` names the
    // checkpoint slot for absolute boundary b (= b complete blocks, i.e. after
    // token b*32) or -1.  The map is a ring, so a prompt deeper than
    // kPcMapLen*32 still captures: one forward spans at most
    // kMaxB*kMaxT/kBlockSize boundaries.  Both fields are read inside the
    // kernels, so they survive graph replay.
    int32_t pc_active;
    int32_t pc_stride;              // floats per checkpoint slot
    float * pc_base;                // checkpoint pool (device USM)
    int32_t pc_row_slot[kPcMapLen]; // boundary -> checkpoint slot or -1
    // When `mtp_dt` is set a *tracked* forward snapshots the recurrent state
    // after EVERY token instead of at 32-token boundaries: the GDN kernel writes
    // state(t) into pc_base + pc_row_slot[t]*pc_stride.  The MTP spec-decode
    // verify uses this to roll the state back to the accepted draft length.
    int32_t mtp_dt;
    // MTP spec verify: compute the forward but do NOT store the recurrent state
    // (GDN state / conv window) back.  The verify's batch must leave the live
    // state untouched so the commit can advance it by exactly the accepted
    // tokens; a dry verify also disables the per-token snapshots.
    int32_t mtp_dry;

    // ---- multimodal input (images) ----------------------------------------
    // When `mrope_on` is set the attention RoPE reads a full 4-section position
    // per token from `mrope` (section-major: mrope[s*kMaxB*kMaxT + r*kMaxT + t])
    // instead of the implicit `pos[r] + t`.  `img_row[t]` >= 0 replaces the
    // token's embedding with row `img_row[t]` of `img_embd` (n_embd floats).
    int32_t mrope_on;
    int32_t mrope_sections[4]; // text-model rope sections (pairs)
    // 1 = Qwen3-VL interleaved M-RoPE (qwen35/qwen35moe/qwen4exp), 0 = blocked
    // (Qwen2-VL).  This is an architecture fact, not derivable from the
    // section widths: on the 27B/35B the sections sum to n_rot/2 as well.
    int32_t mrope_interleaved;
    int32_t mrope[4 * kMaxB * kMaxT];
    const float * img_embd;
    int32_t img_row[kMaxB * kMaxT];
};

// per-layer snapshot target handed to the conv/GDN kernels: the state slice of
// layer `gi` inside a checkpoint slot is
//   base + slot*stride + layer_off + [0, gdn_per)          (GDN state)
//   base + slot*stride + layer_off + gdn_per + [0, conv_per) (conv state)
struct pc_snap {
    float * base = nullptr;
    int64_t stride = 0;
    int64_t layer_off = 0;
    int32_t gdn_per = 0;
    int32_t conv_per = 0;
    // Total size of the checkpoint pool in floats, so a kernel that computes its
    // offset from a slot index and a layer offset can bound the store.  0
    // disables the check.  Set by the engine from pc_max_states * pc_state_floats.
    int64_t cap_floats = 0;
};

void rmsnorm_launch(sycl::queue & q, const float * x, const float * w, float * out, int n_rows, int n, float eps);
// MTP (NextN) draft head preparation: for every live token of `info` compute
//   out[i] = [ rmsnorm(enorm, emb(tok_i)) ; rmsnorm(hnorm, h_{i-1}) ]
// (2*n_embd wide, embedding half first - the order blk.N.nextn.eh_proj expects).
// `h` holds the main model's hidden states [token][n_embd] for the same batch;
// token i takes h[i-1] and the first token of each row takes `h_prev[r]` (the
// main hidden at the position before the row's first token).
// MTP draft head: copy the main model's post-output-norm hidden rows into a
// dedicated buffer right after the forward that produced them, so the draft
// head never reads the shared activation scratch (which later kernels reuse).
void mtp_capture_launch(sycl::queue & q, const float * src, float * dst, int n_rows, int n);
void mtp_concat_launch(sycl::queue & q, const void * table, uint32_t type, size_t row_bytes, const float * enorm,
                       const float * hnorm, const float * h, const float * h_prev, const step_info * info,
                       float * out, int n_embd, float eps, const int32_t * tok_dev = nullptr);
// Candidate-restricted LM head for the MTP draft (see mtp_argmax.cpp): collect a
// candidate set from a distribution the target just produced, evaluate the head
// only on those rows, and take the argmax over them.
void mtp_cand_launch(sycl::queue & q, const float * logits, int n, const int32_t * am_idx, const float * am_val,
                     float margin, int32_t * ids, int cap);
void mtp_gather_launch(sycl::queue & q, const int32_t * ids, int cap, const int8_t * w8, const uint16_t * wsc,
                       const int8_t * xq, const uint16_t * asa, const float * xs, int K, int N, float * vals);
void mtp_gather_argmax_launch(sycl::queue & q, const float * vals, const int32_t * ids, int cap, int32_t * out_id,
                              float * out_val);
// Per-row argmax over an [M][n] f32 logits matrix, writing only the indices
// (and optionally the values) back: the MTP verify needs it for its accept test,
// and a host copy of M*n_vocab floats per cycle costs ~7 MB.
void mtp_argmax_launch(sycl::queue & q, const float * logits, int n, int32_t * out_idx, float * out_val, int M);
void copy_row_launch(sycl::queue & q, const float * src, float * dst, const step_info * info, int n, int row = -1);
void embed_launch(sycl::queue & q, const void * table, uint32_t type, const step_info * info, float * out, int n_embd,
                  size_t row_bytes, int max_rows = 0);
// 4-bit (u4) decode GEMV (M == 1) and the even/odd activation split it needs.
// See src/backend/gpu/kernels/w4_gemv.cpp and common/w4.h.
void w4_split_act_launch(sycl::queue & q, const int8_t * axg, int8_t * axe, int8_t * axo, int M, int K);
void i8_grp_gemv_launch(sycl::queue & q, const int8_t * w8, const uint16_t * wsc, const int8_t * xq,
                        const uint16_t * asa, const float * xs, float * out, const float * residual, float alpha, int K,
                        int N);
// int8 grouped GEMV over M = 2..13 rows of a *narrow* weight: per-row arithmetic
// bit-identical to i8_grp_gemv_launch (same lane->group map and reduction), but
// with a 12-argument / one-local_accessor signature instead of nat_gemm's 25 / 6.
// It exists because nat_gemm's per-launch cost (~52 us, measured) dwarfs the work
// on tensors like the GDN's K=5120 x 48 alpha/beta projections: 48 layers x 2
// launches is ~4 ms of the MTP verify's marginal-row budget.
void i8_grp_gemv_rows_launch(sycl::queue & q, const int8_t * w8, const uint16_t * wsc, const int8_t * xq,
                             const uint16_t * asa, const float * xs, float * out, int out_stride,
                             const float * residual, float alpha, int M, int K, int N);
// One launch for a whole call group's *narrow* int8 segments (they share the
// quantized activation and the K).  The 27B's GDN has two of them per layer --
// ssm_alpha and ssm_beta, 48 rows each -- and a per-segment launch costs ~40 us
// of exposed latency for 0.26 MB of weights (measured at M=5: K=5120 x 32 rows
// 40.1 us, x 96 rows 40.9 us, x 1024 rows 13.5 us at K=1024; the launch floor
// itself is 5.8 us), so 48 layers x 2 launches is ~4 ms of the verify's
// marginal-row budget.  Fusing them takes the 27B weight pass from 68.3 to
// 66.5 ms at M=5 (53.9 -> 53.4 at M=1).
struct i8_grp_seg {
    const int8_t * w8;
    const uint16_t * wsc;
    int n_rows;
    float * out;
    int out_stride;
    float alpha;
    const float * residual;
    // g-major scale-plane row stride (rows in the weight store); 0 = n_rows.
    // A row slice of a larger store (the split decode LM head: lower half of
    // device 0's full store) reads rows 0..n_rows-1 of w8 but keeps the full
    // store's scale stride.  The fast launch and the batched rows_multi launch
    // read it; other launches get 0 and use n_rows.
    int wsc_stride = 0;
};
void i8_grp_gemv_rows_multi_launch(sycl::queue & q, const i8_grp_seg * segs, int n_segs, int total_rows,
                                    const int8_t * xq, const uint16_t * asa, const float * xs, int M, int K);
// M == 1 decode: fuse the call's activation quantizer and all of its plain-int8
// segments into one launch (bit-identical to quantize() + one GEMV per segment).
void i8_grp_quant_gemv_launch(sycl::queue & q, const i8_grp_seg * segs, int n_segs, int total_rows,
                              const float * x, const float * up, int K, float post_silu_scale = 0.f);
// Bit-identical faster form of i8_grp_quant_gemv_launch (signed dp4a, direct
// g-major weight-scale reads, RB=32 on 1024-thread work-group cards).  Used by
// the token-mixer decode path (gemv_many / wo) behind PF_MIXER_GEMV_FAST.
void i8_grp_quant_gemv_fast_launch(sycl::queue & q, const i8_grp_seg * segs, int n_segs, int total_rows,
                                   const float * x, const float * up, int K, float post_silu_scale = 0.f);
// The u4 counterpart of i8_grp_quant_gemv_launch: quantize the call's activation
// (per-32-group scale, even/odd k split, group sums) and run every one of its
// plain-u4 segments from the same launch.  Bit-identical to quantize(do_split)
// followed by one w4_gemv_launch per segment; `up` applies silu(gate) for
// ffn_down.  Returns false (and launches nothing) when the activation tile and
// the weight-scale staging do not fit this card's SLM.
struct w4_grp_seg {
    const uint8_t * vals;   // [n_rows][K/2] nibble plane
    const uint16_t * scale; // per-(g,n) f16 step plane
    const uint16_t * off;   // per-(g,n) f16 offset plane
    int n_rows;
    float * out;
    float alpha;
    const float * residual;
};
bool w4_grp_quant_gemv_launch(sycl::queue & q, const w4_grp_seg * segs, int n_segs, int total_rows,
                              const float * x, const float * up, int K);
void w4_gemm_launch(sycl::queue & q, const uint8_t * vals, const uint16_t * scale, const uint16_t * off,
                    const int8_t * axe, const int8_t * axo, const uint16_t * asa, const float * xs, float * out,
                    int out_stride, const float * residual, float alpha, int M, int K, int N);
void w4_gemv_launch(sycl::queue & q, const uint8_t * vals, const uint16_t * scale, const uint16_t * off,
                    const int8_t * axe, const int8_t * axo, const uint16_t * asa, const float * xs, float * out,
                    int out_stride, const float * residual, float alpha, int K, int N);
// 2-bit draft store GEMV (see w2t in common/w4.h): the MTP draft's LM head at
// 0.375 B/weight instead of u4's 0.625.  `xq` is the *contiguous* per-32-group
// int8 activation (no even/odd split planes): the 2-bit plane is stored in
// element order, so each byte expands to the one dp4a word of its four weights.
void w2_gemv_launch(sycl::queue & q, const uint8_t * vals, const uint16_t * scale, const uint16_t * off,
                    const int8_t * xq, const uint16_t * asa, const float * xs, float * out, int out_stride,
                    const float * residual, float alpha, int K, int N);
// Batched (M = 2..13) native-width GEMM for the MTP speculative verify: the
// activation tile is staged in SLM once per workgroup and reused across 16*C
// output columns, so the weight stream is read once for all M rows.  `fmt` is
// 0 = u4, 1 = k5, 2 = cb4, 3 = grouped int8; w0/w1 are the format's value
// planes (u4 vals / k5 vals+hi / cb4 idx / int8 w8), lut16/bit_lut the cb4/k5
// lookups, and scale/off the per-(g,n) f16 planes (off unused for cb4/int8).
// Returns false (caller must fall back) for M outside 2..13 or K % 32 != 0.
bool nat_gemm_launch(sycl::queue & q, int fmt, const void * w0, const void * w1, const int8_t * w8,
                     const uint16_t * scale, const uint16_t * off, const uint16_t * lut16, const uint32_t * bit_lut,
                     const int8_t * axe, const int8_t * axo, const int8_t * axg, const uint16_t * asa,
                     const float * xs, float * out, int out_stride, const float * residual, float alpha, int M, int K,
                     int N);

// Native-width 5-bit (Q5_K) decode GEMV (M == 1): the nibble plane is the u4
// one, so the even/odd activation split is reused; the fifth bit comes from the
// `hi` plane and is recombined with one OR per dp4a operand.  See common/w4.h.
//   y[n] = sum_g asa[g] * ( step[g][n]*QDOT_g[n] + off[g][n]*XS[g] )
void k5_gemv_launch(sycl::queue & q, const uint8_t * vals, const uint8_t * hi, const uint16_t * scale,
                    const uint16_t * off, const int8_t * axe, const int8_t * axo, const uint16_t * asa,
                    const float * xs, float * out, const float * residual, float alpha, int K, int N);
// expand the two 5-bit planes into int8 q5 in element order, for the prefill
// matmul: out[n*K + k] = lo4 | (bit << 4), in [0,31]
void k5_expand_launch(sycl::queue & q, const uint8_t * vals, const uint8_t * hi, const uint32_t * bit_lut, int8_t * out,
                      int K, int N);

// Native-width 3-bit (Q3_K) decode GEMV (M == 1, see common/w4.h).  The 2-bit
// low plane holds four consecutive elements per byte, `hi` carries the high bit
// in k5t's even/odd split order, and the 8-level integer q_u = q2 | (bit << 2)
// is dotted against the even/odd int8 activation planes with dp4a.  The -4 of
// w = dl*(q_u-4) lives in the `off` plane, so no per-element sign fixup is
// needed.  Q3_K has two scales per 32 elements, so each 32-element tile is
// accumulated as two 16-element scale groups; their activation sums for the
// correction are computed in-kernel from the even/odd planes (`xs` is unused):
//   y[n] = sum_{32g} asa[g] * ( dl[2g]*QDOT0 + off[2g]*XS0
//                              + dl[2g+1]*QDOT1 + off[2g+1]*XS1 )
void q3_gemv_launch(sycl::queue & q, const uint8_t * vals, const uint8_t * hi, const uint16_t * scale,
                    const uint16_t * off, const int8_t * axe, const int8_t * axo, const uint16_t * asa,
                    const float * xs, float * out, const float * residual, float alpha, int K, int N);
// expand to int8 q_u in [0,7] in element order; a consumer applies the
// per-16-element f16 scale and the -4 correction itself (Q3_K's native scale
// grid is 16 wide, so oneDNN's per-32 grouped weight scales cannot serve it).
void q3_expand_launch(sycl::queue & q, const uint8_t * vals, const uint8_t * hi, const uint32_t * bit_lut, int8_t * out,
                      int K, int N);

// Codebook 4-bit (IQ4_XS / IQ4_NL) decode GEMV (M == 1) and the index->int8
// expansion the prefill matmul needs.  See common/w4.h and w4_gemv.cpp.
//   y[n] = sum_g asa[g] * scale[g][n] * QDOT_g[n],  QDOT from the 16-entry int8
//   table `lut` indexed by the packed nibbles (so the native values are exact).
// `lut16` is the 256-entry byte-pair table lut16[b] = value(b & 0xF) |
// value(b >> 4) << 8 over the 16 codebook values (see cb4_pack).  The index
// plane is interleaved (byte k = elements 2k/2k+1), so one index byte gives the
// two codebook values of a dp4a half-word.
void cb4_gemv_launch(sycl::queue & q, const uint8_t * idx, const uint16_t * lut16, const uint16_t * scale,
                     const int8_t * xq, const uint16_t * asa, const float * xs, float * out, const float * residual,
                     float alpha, int K, int N);
// expand the index plane into int8 weights (for the oneDNN prefill matmul):
// out[n*K + k] = the codebook value of index k, in element order
void cb4_expand_launch(sycl::queue & q, const uint8_t * idx, const uint16_t * lut16, int8_t * out, int K, int N);

// Native-width dense GEMMs (A770 XMX).  Pure launches over caller-owned
// device operands: no shared scratch, so two prefill stage threads on distinct
// queues/instances are stage-safe.  See dense_gemm.cpp for the layouts.
//   Q8_0 / grouped int8: out = sum_g asa * (scale * dot(w8, xq) + off * xs)
//   (off/xs may be null; Q8_0 native has neither).
bool dense_s8_gemm_launch(sycl::queue & q, const int8_t * w, const uint16_t * scale, const uint16_t * off,
                          const float * xs, const int8_t * xq, const uint16_t * asa, int M, int K, int N, float * out,
                          int out_stride, const float * residual, float alpha);
// SG8 + SLM workgroup-tiled (64x128) OpenCL DPAS grouped-int8 dense GEMM for
// the native Q8_0 store (PF_DENSE_OCL=0 disables; A770 Level Zero only).
bool dense_ocl_enabled(sycl::queue & q);
bool dense_ocl_i8_gemm_launch(sycl::queue & q, const int8_t * w, const uint16_t * scale, const int8_t * xq,
                              const uint16_t * asa, int M, int K, int N, float * out, int out_stride,
                              const float * residual, float alpha);
bool dense_ocl_bf16_gemm_launch(sycl::queue & q, const uint16_t * w, const float * x, int x_stride, int M, int K, int N,
                                float * out, int out_stride, const float * residual, float alpha);
// Native-width 4/5-bit and codebook dense DPAS launches (A770 Level Zero
// OpenCL modules, same packed-activation scheme; no dense int8 expansion copy).
bool dense_ocl_u4_gemm_launch(sycl::queue & q, const uint8_t * vals, const uint16_t * scale, const uint16_t * off,
                              const float * xs, const int8_t * xq, const uint16_t * asa, int M, int K, int N,
                              float * out, int out_stride, const float * residual, float alpha);
bool dense_ocl_k5_gemm_launch(sycl::queue & q, const uint8_t * vals, const uint8_t * hi, const uint16_t * scale,
                              const uint16_t * off, const float * xs, const int8_t * xq, const uint16_t * asa, int M,
                              int K, int N, float * out, int out_stride, const float * residual, float alpha);
bool dense_ocl_cb4_gemm_launch(sycl::queue & q, const uint8_t * idx, const uint16_t * scale, const int8_t * xq,
                               const uint16_t * asa, int M, int K, int N, float * out, int out_stride,
                               const float * residual, float alpha);
bool dense_ocl_q6_gemm_launch(sycl::queue & q, const uint8_t * lo4, const uint8_t * hi2, const int8_t * sc,
                              const uint16_t * d, const int8_t * xq, const uint16_t * asa, int M, int K, int N,
                              float * out, int out_stride, const float * residual, float alpha);
bool dense_ocl_q3_gemm_launch(sycl::queue & q, const uint8_t * vals, const uint8_t * hi, const uint16_t * scale,
                              const int8_t * xq, const uint16_t * asa, int M, int K, int N, float * out,
                              int out_stride, const float * residual, float alpha);
bool dense_ocl_iq3s_gemm_launch(sycl::queue & q, const uint8_t * blocks, const uint32_t * lut, const int8_t * xq,
                                const uint16_t * asa, int M, int K, int N, float * out, int out_stride,
                                const float * residual, float alpha);
bool dense_ocl_iq3s_gemv_launch(sycl::queue & q, const uint8_t * blocks, const uint32_t * lut, const int8_t * xq,
                                const uint16_t * asa, int N, int K, float * out, const float * residual, float alpha);
bool dense_ocl_q2_gemm_launch(sycl::queue & q, const uint8_t * blocks, const int8_t * xq, const uint16_t * asa, int M,
                             int K, int N, float * out, int out_stride, const float * residual, float alpha);
// f16 XMX offset-correction GEMM folded into finishing out:
// out = alpha*(main + corrsrc[M][ng] f16 * off[ng][N] f16) + residual.
bool dense_ocl_corr_f16_launch(sycl::queue & q, const uint16_t * corrsrc, const uint16_t * off, const float * main,
                               const float * residual, float * out, int out_stride, int M, int ng, int N, float alpha);
// Native BF16: raw BF16 weights [N][K], f32 activations rounded to BF16 (the
// XMX bf16 operand type), f32 accumulation, fused silu(x)*up when up != null.
bool dense_bf16_gemm_launch(sycl::queue & q, const uint16_t * w, const float * x, int x_stride, const float * up,
                            int up_stride, int M, int K, int N, float * out, int out_stride, const float * residual,
                            float alpha);
// f32 activations [M][x_stride] (optionally silu(x)*up) rounded RTNE to BF16
// into a compact [M][K] plane for the native BF16 XMX GEMM / oneDNN bf16 path.
void dense_pack_bf16_launch(sycl::queue & q, const float * x, int x_stride, const float * up, int up_stride,
                            uint16_t * out, int M, int K);
// Native u4 (Q4_K/Q4_0/Q4_1), k5 (Q5_K/Q5_0/Q5_1) and cb4 (IQ4_XS/NL)
// dense GEMMs: the native value planes + f16 per-32 (step, offset) metadata,
// grouped per-32 activation xq/asa and group sums xs.
bool dense_u4_gemm_launch(sycl::queue & q, const uint8_t * vals, const uint16_t * scale, const uint16_t * off,
                          const float * xs, const int8_t * xq, const uint16_t * asa, int M, int K, int N, float * out,
                          int out_stride, const float * residual, float alpha);
bool dense_k5_gemm_launch(sycl::queue & q, const uint8_t * vals, const uint8_t * hi, const uint16_t * scale,
                          const uint16_t * off, const float * xs, const int8_t * xq, const uint16_t * asa, int M, int K,
                          int N, float * out, int out_stride, const float * residual, float alpha);
bool dense_cb4_gemm_launch(sycl::queue & q, const uint8_t * idx, const uint16_t * scale, const int8_t * xq,
                           const uint16_t * asa, int M, int K, int N, float * out, int out_stride,
                           const float * residual, float alpha);
// Q6_K / Q3_K native GEMMs: 16-element scale groups (two DPAS halves per
// 32-value activation group).  Q6 planes: lo4/hi2 (unsigned 6-bit split),
// per-16 int8 `sc`, f16 `d` per 256 block; Q3 planes: 2-bit `vals`, k5t-order
// high bits, per-16 f16 `scale`.
bool dense_q6_gemm_launch(sycl::queue & q, const uint8_t * lo4, const uint8_t * hi2, const int8_t * sc,
                          const uint16_t * d, const int8_t * xq, const uint16_t * asa, int M, int K, int N, float * out,
                          int out_stride, const float * residual, float alpha);
bool dense_q6_gemv_launch(sycl::queue & q, const uint8_t * lo4, const uint8_t * hi2, const int8_t * sc,
                          const uint16_t * d, const int8_t * xq, const uint16_t * asa, float * out, int out_stride,
                          const float * residual, float alpha, int K, int N);
bool dense_q3_gemm_launch(sycl::queue & q, const uint8_t * vals, const uint8_t * hi, const uint16_t * scale,
                          const int8_t * xq, const uint16_t * asa, int M, int K, int N, float * out, int out_stride,
                          const float * residual, float alpha);
// Raw F32/F16/BF16 dense fallback (exact f32 accumulation, f32 activations;
// type = 0 F32, 1 F16, 30 BF16).  Used for float shapes whose K/stride do not
// meet the BF16 XMX operand alignment or for the vision/audio float linears.
bool dense_fp_gemm_launch(sycl::queue & q, uint32_t type, const void * w, const float * x, int x_stride,
                          const float * up, int up_stride, int M, int K, int N, float * out, int out_stride,
                          const float * residual, float alpha);
// Raw native IQ3_S blocks (type 21) decoded in-kernel to signed int8 grid
// values with the per-32 scale, grouped-int8 DPAS.
bool dense_iq3s_gemm_launch(sycl::queue & q, const uint8_t * blocks, const uint32_t * lut, const int8_t * xq,
                            const uint16_t * asa, int M, int K, int N, float * out, int out_stride,
                            const float * residual, float alpha);

void gemv_group_launch(sycl::queue & q, uint32_t type, const gemv_seg * segs, int n_segs, int total_rows, int TB,
                       int nsb, int n_tok_blocks = 0);
// Exact fp32 M=1 decode GEMV for the dense-trunk GGUF types F16 (1), BF16 (30),
// Q3_K (11) and IQ4_XS (23).  One 32-lane sub-group per output row, eight
// consecutive values per lane; the segment type is read on the device.
void gemv_dec_vt_launch(sycl::queue & q, const gemv_seg * segs, int n_segs, int total_rows, int nsb);
// Exact fp32 GEMV for GGUF Q2_0 (type 42); every segment must be type 42 with
// K a multiple of 256.  One lane owns eight consecutive values of one block.
void q2_0_gemv_launch(sycl::queue & q, const gemv_seg * segs, int n_segs, int total_rows, int TB, int nsb,
                      int n_tok_blocks = 0);
// M=1 decode GEMV for the BF16 store (common/w4.h: bf16t, f16 value plane).
// Same segment/grid discipline as gemv_dec_vt: one 32-lane sub-group per output
// row, eight consecutive values per lane, rows_per_wg from the device profile.
// `segs[].w` points at the f16 [n_rows][K] plane (type tag 30); f16 -> f32 is a
// bit-shift conversion, and K need not be a multiple of 256 (tail masked).
void bf16_gemv_launch(sycl::queue & q, const gemv_seg * segs, int n_segs, int total_rows, int nsb);
// qwen4exp decode: one launch for a group whose segments mix Q8_0 and F32,
// with every row keeping the arithmetic of its own type's standalone kernel
// (see gemv.cpp).  `plan` returns false when that would not be bit-identical;
// the caller then dispatches one launch per consecutive type run instead.
bool gemv_mix_q8_f32_plan(sycl::queue & q, const gemv_seg * segs, int n_segs, int TB, int & n8, int & n0,
                          int & wg_warps, int & wpr0, bool & force_scalar);
void gemv_mix_q8_f32_launch(sycl::queue & q, const gemv_seg * segs, int n_segs, int n8, int n0, int wg_warps,
                            int wpr0, bool force_scalar);
// kscales/vscales: the int8/int4 per-32 fp16 scale planes (nullptr for the
// other storage types); one plane entry per (block, kv head, token, 32 dims)
// PF_KVSTORE_SUM accessors (see qk_norm_rope.cpp).  `kv_store_sum_slot` allocates
// on first use and returns -1 when the knob is off or the table is full.
int kv_store_sum_slot(sycl::queue & q, int n_rows = 1, int n_real = 1);
int64_t * kv_store_sum_ptr(sycl::queue & q);

void qk_norm_rope_launch(sycl::queue & q, float * qbuf, float * kbuf, float * vbuf, const float * q_norm,
                         const float * k_norm, void * kpool, void * vpool, const int32_t * tables,
                         const step_info * info, int n_head, int n_head_kv, int head_dim, int n_rot, float rope_base,
                         const float * rope_freqs, float rope_mscale, float eps, int max_blocks, int n_rows,
                         int n_real, const void * kscales = nullptr, const void * vscales = nullptr,
                         int sum_slot = -1, int64_t * sum_kv = nullptr, const float * q_bias = nullptr,
                         const float * k_bias = nullptr, const float * v_bias = nullptr, int qgate = 2,
                         bool rot = false);
// Runtime QSA decode geometry for a recorded sparse decode graph (the token's
// position and the pool/selection counts derived from it live in device memory
// so the graph replay sees the current step's values).  `dyn == nullptr` on the
// direct path keeps the host-passed scalar arguments and the original kernel
// shapes; with a device pointer the grid is the graph's fixed capacity and the
// kernels use `pos`/`n_pool`/`n_top`/`n_sel` from this buffer.
struct qsa_dyn_info {
    int32_t pos;
    int32_t n_vis;
    int32_t n_pool;
    int32_t n_top;
    int32_t n_sel;
    int32_t kp;
    int32_t pad0;
    int32_t pad1;
};
// QSA Stage 2 (PF_QSA_DEVATTN): compact the selected paged-KV rows and write
// the scratch step_info that presents them as a one-row sequence.
void qsa_sinfo_launch(sycl::queue & q, step_info * info, int nsel, const qsa_dyn_info * dyn = nullptr);
void qsa_gather_launch(sycl::queue & q, const void * kpool, const void * vpool, const int32_t * tables,
                       const int32_t * sel, int nsel, int n_kv, int head_dim, int block_size, void * ck, void * cv,
                       const void * kscales = nullptr, const void * vscales = nullptr, void * cks = nullptr,
                       void * cvs = nullptr, int krow_bytes = 0, int vrow_bytes = 0, int nq = 0,
                       const qsa_dyn_info * dyn = nullptr, step_info * info = nullptr);
// QSA sparse prefill (PF_QSA_PF_DEV): the selector stays on the host and the
// attention runs on the device for a `n_rows`-row wave.  The scratch step_info
// presents each row as a one-token sequence whose position is its selected-key
// count, and the compact pool is indexed by an identity table with a
// `cap_blocks`-row stride (row r's blocks start at r*cap_blocks).
void qsa_sinfo_multi_launch(sycl::queue & q, step_info * info, const int32_t * counts, int n_rows);
void qsa_gather_rows_launch(sycl::queue & q, const void * kpool, const void * vpool, const int32_t * src_table,
                            const int32_t * sel, const int32_t * counts, int row_stride, int cap_blocks, int n_rows,
                            int n_kv, int head_dim, int block_size, void * ck, void * cv,
                            const void * kscales = nullptr, const void * vscales = nullptr, void * cks = nullptr,
                            void * cvs = nullptr, int krow_bytes = 0, int vrow_bytes = 0, int nq = 0);
// Direct sparse-prefill attention (qsa_attention PF_QSA_DIRECT): the selected
// key lists name paged KV rows through `src_table`, and the attention warps
// read those rows directly instead of gathering them into a compact pool.
// Bit-identical to qsa_gather_rows_launch + attn_launch on the compact pool for
// f16/i8 and classic scalar direct; the A770 i4 DPAS path (`PF_QSA_I4_DPAS`)
// is near-exact (32-dim int8 query quantization shared with i8 DP4A).
// Supports equal f16, i8 and i4 K/V (returns false for mixed/unsupported
// types, which keep the gather path).  `sel` is [n_rows][row_stride],
// `counts` is [n_rows].  For the
// single-row decode path (`dyn != nullptr`, or `counts == nullptr` with
// `fixed_count > 0`) the key count comes from device geometry / a scalar, and
// `info` (when non-null) is filled with the compact step_info the combine
// kernel reads - replacing both the gather and its fused sinfo write.
bool qsa_attn_direct_launch(sycl::queue & q, const float * qbuf, const void * kpool, const void * vpool,
                            const void * kscales, const void * vscales, float * partials,
                            const int32_t * src_table, const int32_t * sel, const int32_t * counts,
                            int row_stride, int n_head, int n_head_kv, int head_dim, int n_splits, int n_rows,
                            float scale, const qsa_dyn_info * dyn = nullptr, step_info * info = nullptr,
                            int fixed_count = 0);
// QSA device indexer (PF_QSA_IDX_DEV): a BF16 GEMV of the two indexer
// projections over one token, then q_norm + RoPE on the q rows.  `x` is the
// live `mixed` activation (device USM), `qw`/`kw` are the uploaded BF16
// weights.  `qout` receives the normed+RoPEd q (inh*id floats) and `kout` the
// raw indexer key (id floats) - the host pools the *raw* key, exactly as the
// host implementation does.  Decode only (one token), which is the shape the
// D2H of qout/kout is sized for.
void qsa_indexer_launch(sycl::queue & q, const float * x, const void * qw, const void * kw, int K, int inh, int id,
                        int n_rot, float rope_base, int pos, const float * q_norm, float * qout, float * kout,
                        float eps, const qsa_dyn_info * dyn = nullptr);
// QSA device selector (PF_QSA_SEL_DEV, step 3).  The ring/pool are the host's
// f16-rounded f32 values kept on the card, so the device and the host selector
// see the same numbers:
//   * qsa_idx_update_launch writes the raw key into the ring and, on a pool
//     boundary, averages it in the host's order, applies k_norm + RoPE and
//     stores the pool entry;
//   * qsa_score_launch is the per-pool sum of max(dot, 0) over indexer heads;
//   * qsa_topk_launch selects the `n_top` best pools with the canonical rule
//     (score descending, pool index ascending) using a 64-bit rank key radix
//     select, sorts the selected pools by index, then expands them into the
//     selected key list (complete pools plus the incomplete tail) exactly as
//     the host selector's `sel`.
void qsa_idx_update_launch(sycl::queue & q, const float * kraw, int pos, sycl::half * ring, sycl::half * pool,
                           const float * k_norm, int id, int kp, int n_rot, float rope_base, float eps,
                           const qsa_dyn_info * dyn = nullptr);
void qsa_score_launch(sycl::queue & q, const float * qact, const sycl::half * pool, int n_pool, int id, int inh,
                      float inv, float * scores, const qsa_dyn_info * dyn = nullptr);
void qsa_topk_launch(sycl::queue & q, const float * scores, int n_pool, int n_top, int kp, int n_vis, int32_t * pools,
                     int32_t * sel, int expand_tokens = 1, const qsa_dyn_info * dyn = nullptr);
// Exact multi-work-group form of qsa_topk_launch.  Same cutoff, same selected
// pools and same `sel` expansion (byte-identical output), but the 8 radix
// passes run across all Xe cores instead of one work-group, which is the point
// at 1M depth.  Scratch is `qsa_state::dev_buf` (two 256-bin histograms, pref/
// rem, gather counter); hist must hold 512 uint32_t (two 256-bin buffers).  The
// caller falls back to qsa_topk_launch when the scratch is null.
void qsa_topk_par_launch(sycl::queue & q, const float * scores, int n_pool, int n_top, int kp, int n_vis,
                         int32_t * pools, int32_t * sel, int expand_tokens, uint32_t * hist, uint64_t * pref,
                         int32_t * rem, int32_t * cnt, const qsa_dyn_info * dyn = nullptr);
// PF_QSA_PF_SEL_DEV: the whole QSA selector for a prefill chunk on the device,
// so the host no longer drains the queue between the layer's rope and `wo`.
// The indexer projection is batched over the chunk's tokens (raw key, plus
// normed+RoPEd q), the ring/pool update replays the host's per-token order, the
// score/select run per row, and the result lands in the same sel/counts the
// ordinary `qsa_devattn_prefill_run` gathers from.
void qsa_indexer_batch_launch(sycl::queue & q, const float * x, const void * qw, const void * kw, int K, int inh, int id,
                              int n_rot, float rope_base, int pos0, const float * q_norm, float * qout,
                              float * kout, float eps, int n_tok);
void qsa_idx_update_batch_launch(sycl::queue & q, const float * kraw, int pos0, sycl::half * ring, sycl::half * pool,
                                 float * poolf, const float * k_norm, int id, int kp, int n_rot, float rope_base,
                                 float eps, int n_tok);
void qsa_score_rows_launch(sycl::queue & q, const float * qact, const sycl::half * pool, int n_pool, int id, int inh,
                           float inv, float * scores, int n_tok, int dense_prefix = 0);
void qsa_topk_rows_launch(sycl::queue & q, const float * scores, int n_pool, int n_top_max, int kp, int pos0,
                          int row_stride, int32_t * pools, int32_t * counts, int32_t * sel, int n_tok,
                          int expand_tokens = 1);
// Pooled QSA K/V store: writes one pooled K/V per `kp` tokens into a pool laid
// out like the paged pool (so gather/attn read it with an identity table).  A
// decode token (n_tok==1) updates an f32 `ring` of `kp` rows and flushes the
// pool on the boundary; a prefill chunk averages each complete pool's `kbuf`/
// `vbuf` rows.  `rk`/`rv` are [kp][nkv*head_dim] f32.

void attn_launch(sycl::queue & q, const float * qbuf, const float * gate, const void * kpool, const void * vpool,
                 float * partials, const int32_t * tables, int n_head, int n_head_kv, int head_dim, int n_splits,
                 const step_info * info, float scale, int max_blocks, int n_rows, int n_real, float * out = nullptr,
                 int group = -1, const void * kscales = nullptr, const void * vscales = nullptr,
                 const step_info * info_host = nullptr);
// group: -1 = auto (PF_DEC_GROUP, default on), 0 = classic one-warp-per-head,
// 1 = grouped (one warp per kv head, 4 query heads sharing each K/V load).
// Only honoured for n_real == 1, head_dim == 256, n_head == 4*n_head_kv and
// out == nullptr (a fused n_splits == 1 call keeps the classic kernel).
void attn_combine_launch(sycl::queue & q, const float * partials, const float * gate, float * out,
                         const step_info * info, int n_head, int head_dim, int n_splits, int n_rows, int n_real);
// Flat prefilling combine for contiguous w-row / 1-token-info partials (no step_info):
// used by the whole-chunk QSA direct path; same split order/exp weights as attn_combine.
void attn_combine_flat_launch(sycl::queue & q, const float * partials, const float * gate, float * out,
                              int n_head, int head_dim, int n_splits, int n_rows);
// XMX (oneDNN int8 matmul) prefill attention - default on, PF_ATTN_XMX=0
// disables, see attn_xmx.cpp.
// Fills the split-partials layout; returns false if the call is out of scope
// (i8 KV, head_dim 256, oneDNN available), in which case the caller runs the
// classic kernel.
bool attn_xmx_launch(sycl::queue & q, const float * qbuf, const float * gate, const void * kpool, const void * vpool,
                     float * partials, const int32_t * tables, int n_head, int n_head_kv, int head_dim, int n_splits,
                     const step_info * info, float scale, int max_blocks, int n_rows, int n_real, float * out,
                     const void * kscales, const void * vscales, const step_info * info_host = nullptr);

// f16 DPAS/XMX attention (PF_ATTN_XMX_F16): A770 f16 paged KV, f32 accumulate.
bool attn_xmx_f16_launch(sycl::queue & q, const float * qbuf, const float * gate, const void * kpool,
                         const void * vpool, float * partials, const int32_t * tables, int n_head, int n_head_kv,
                         int head_dim, int n_splits, const step_info * info, float scale, int max_blocks, int n_rows,
                         int n_real, float * out, const void * kscales, const void * vscales,
                         const step_info * info_host = nullptr);
// True when attn_xmx_f16_launch will handle this shape (env/geometry/device/
// min_keys/min_M/single slot/buffer allocation).  Lets the forward pass
// ATTN_OUT directly and skip attn_combine for the fused dense XMX path.
bool attn_xmx_f16_eligible(sycl::queue & q, const void * kpool, const void * vpool, const int32_t * tables,
                           int n_head, int n_head_kv, int head_dim, const step_info * info, int max_blocks,
                           int n_rows, int n_real, const step_info * info_host);
// Sparse QSA prefill variant (PF_QSA_XMX_F16): dense masked DPAS GEMM over all
// key positions up to max_nkv with a per-row selected-key bitset; writes attn_out.
bool qsa_attn_xmx_f16_sparse_launch(sycl::queue & q, const float * qbuf, const float * gate, const void * kpool,
                                    const void * vpool, float * out, const int32_t * src_table, const int32_t * sel,
                                    const int32_t * counts, int row_stride, int n_head, int n_head_kv, int head_dim,
                                    int n_rows, float scale, int max_nkv);
void conv_l2_launch(sycl::queue & q, const float * qkv_raw, float * conv_state, const float * conv_w, float * conv_out,
                    const step_info * info, int conv_dim, int kernel_size, int head_k_dim, int n_k_heads, float eps,
                    int n_rows, int n_real, int row0 = 0, int tpb_arg = -1, bool cross_row = false);
void conv_state_update_launch(sycl::queue & q, const float * qkv_raw, float * conv_state, const step_info * info,
                              int conv_dim, int kernel_size, int n_rows, int row0 = 0, int tpb_arg = -1,
                              int nreal_arg = -1, bool last_row_only = false, pc_snap snap = {});
void gdn_launch(sycl::queue & q, const float * conv_out, const float * alpha, const float * dt_bias,
                const float * ssm_a, const float * beta, float * state, float * attn_out, const step_info * info,
                int head_dim, int n_k_heads, int n_heads, int conv_dim, float scale, int n_slots, int n_rows,
                int row0 = 0, int tpb_arg = -1, int nreal_arg = -1, pc_snap snap = {},
                const float * pre_bt = nullptr, const float * pre_g = nullptr, bool qk_norm_pre = false,
                float norm_eps = 0.f, float * gdn_dpas_ws = nullptr);
// qwen4exp GDN decode fusion: one launch for the four-segment grouped-int8
// GEMV (qkv, gate, beta, alpha) with the causal-conv epilogue on the qkv rows
// (pre-norm silu output + conv-window shift/snapshot) and the per-head beta/g
// coefficient precompute in the beta/alpha work-group.  The q/k L2 norm is
// applied by gdn_launch(..., qk_norm_pre=true) from the pre-norm conv_out.
// Bit-identical to the fast grouped-int8 GEMV followed by gdn_conv_launch.
// Plain single-row decode only; returns false without launching when the
// geometry/SLM tile is out of scope.
bool q4_gdn_conv_gemv_launch(sycl::queue & q, const i8_grp_seg * segs, int n_segs, const float * x, int K,
                             const step_info * info, float * conv_state, const float * conv_w, float * conv_out,
                             int conv_dim, pc_snap snap, const float * dt_bias, const float * ssm_a, float * pre_bt,
                             float * pre_g);
// Round-12 GDN decode mega-fusion (35B geometry): one persistent kernel runs
// the qkv/wgate/beta/alpha GEMV+conv+coeffs, the single-token recurrence and
// the gated_norm+quant+ssm_out GEMV with device-wide barriers between phases.
// Bit-identical to the three-launch path; `bar` is a persistent {count, gen}
// device word zeroed once at setup (self-resetting across launches/graph
// replays), `grid_wgs` selects the resident 64- or 128-thousand-thread-WG grid.
// Returns false without launching when geometry/SLM/card limits are out of scope.
bool q4_gdn_mega_launch(sycl::queue & q, const i8_grp_seg * segs, const float * x, int K, const step_info * info,
                        float * conv_state, const float * conv_w, float * conv_out, int conv_dim, pc_snap snap,
                        const float * dt_bias, const float * ssm_a, float * pre_bt, float * pre_g, float * state,
                        float * attn_out, float scale, const float * z, const float * norm_w, float eps,
                        bool sigmoid_gate, uint32_t * bar, int grid_wgs);
// Recurrence + gated_norm+quant+ssm_out only (the conv GEMV already ran).
bool q4_gdn_recur_gn_launch(sycl::queue & q, const i8_grp_seg & out_seg, const float * conv_out, int conv_dim,
                            const step_info * info, const float * pre_bt, const float * pre_g, float * state,
                            float * attn_out, float scale, const float * z, const float * norm_w, float eps,
                            bool sigmoid_gate, uint32_t * bar, int grid_wgs);
void gated_norm_launch(sycl::queue & q, const float * attn, const float * z, const float * weight, float * out,
                       const step_info * info, int n_heads, int head_dim, float eps, int n_rows, int n_real,
                       int row0 = 0, bool sigmoid_gate = false);
// Work-group-per-head GDN: all `head_dim/cols` column groups of one head share
// a work-group, stage the token's q/k in SLM once, and (optionally) fuse the
// gated norm and the conv-window update into the same launch.  Same arithmetic
// as gdn_launch + gated_norm_launch + conv_state_update_launch.
// Warp-per-group GDN conv: the 128-channel q/k L2 tree is reproduced by one
// warp (exact), and a single-token row's conv-window shift is folded into the
// same lane.  PF_GDN_CONV_FAST=0 keeps conv_l2_launch.
void gdn_conv_launch(sycl::queue & q, const float * qkv_raw, float * conv_state, const float * conv_w,
                     float * conv_out, const step_info * info, int conv_dim, int kernel_size, int head_k_dim,
                     int n_k_heads, float eps, int n_rows, int n_real, int row0, int tpb_arg, bool cross_row,
                     bool update_state, pc_snap snap, const float * alpha_raw = nullptr,
                     const float * beta_raw = nullptr, const float * dt_bias = nullptr,
                     const float * ssm_a = nullptr, float * pre_bt = nullptr, float * pre_g = nullptr);
void gdn_head_launch(sycl::queue & q, const float * qkv_raw, float * conv_state, int conv_k, const float * conv_out,
                     const float * alpha, const float * dt_bias, const float * ssm_a, const float * beta,
                     float * state, float * attn_out, const float * z, const float * norm_w, float * merged,
                     const step_info * info, int head_dim, int n_k_heads, int n_heads, int conv_dim, float scale,
                     int n_rows, int row0, int tpb_arg, int nreal_arg, pc_snap snap, bool fuse_state,
                     bool fuse_gated, float eps, bool last_row_only, int cols);

// qwen4exp hyper-connections (see src/backend/gpu/kernels/q4exp.cpp).  The
// buffers are flat [token][hc][n_embd]; `residual` is the stream array and the
// mixer's output is one n_embd-wide token vector.
sycl::event q4_hc_norm_launch(sycl::queue & q, const float * x, const float * w, float * out, int n_tok, int n_embd,
                              int hc, float eps, int wg_override = 0);
// MTP draft (qwen4exp) NextN input assembly: cat[s] = [emb_norm;
// hprev_s * rms_global(hprev) * hnorm_s] for every stream s, with one RMS
// statistic over the whole hc*n_embd hprev residual (the same formula as the
// host draft path's hnorm).  One work-group.
void q4_mtp_cat_launch(sycl::queue & q, const float * emb_norm, const float * hprev, const float * hnorm, float * cat,
                       int hc, int n_embd, float eps);
sycl::event q4_hc_mix_launch(sycl::queue & q, const float * xn, const float * gate, float * mixed, int n_tok,
                             int n_embd, int hc);
sycl::event q4_hc_combine_launch(sycl::queue & q, float * residual, const float * block_out, const float * inject,
                                 int n_tok, int n_embd, int hc);
// Fuse the HC combine update with the next sublayer's RMSNorm: updates
// `residual` in place and writes the normalized `out` (same order as
// q4_hc_combine_launch followed by q4_hc_norm_launch).
sycl::event q4_hc_combine_norm_launch(sycl::queue & q, float * residual, const float * block_out,
                                      const float * inject, const float * norm_w, float * out, int n_tok,
                                      int n_embd, int hc, float eps);
// Fused decode HC sublayer prologue: residual combine (`residual_in` ->
// `residual_out`, out-of-place so the update does not race the read), the
// per-stream RMSNorm (`xn_out`), and the grouped-int8 down GEMV with the
// post-silu epilogue (`out`), in one launch.  Specialized for hc == 4,
// n_embd == 2048, N == 256, K == 8192 and one token.  Bit-identical to
// q4_hc_combine_norm_launch + i8_grp_quant_gemv_launch (alpha 1, post-silu).
sycl::event q4_hc_combine_down_launch(sycl::queue & q, const float * residual_in, float * residual_out,
                                      const float * block_out, const float * inject, const float * norm_w,
                                      float * xn_out, float * out, const int8_t * w8, const uint16_t * wsc, int K,
                                      int N, int n_embd, float eps, float post_silu_scale);
// Fused decode HC sublayer prologue (second form): the residual combine, the
// per-stream RMSNorm and the grouped-int8 activation quantization of the
// normalized `xn` in one launch.  Writes the residual update, `out` (xn) and
// the quantized activation (`xq` int8 [n_tok][hc][n_embd] and its per-32-group
// f16 scales `asa`), bit-identical to q4_hc_combine_norm_launch followed by
// the activation quantizer inside i8_grp_quant_gemv_launch.  The specialized
// fixed geometry is the 35B decode (n_embd 2048, hc 4) at the profile-backed
// work-group width; the caller falls back to the plain combine+norm when it
// cannot use the prequantized down kernel.
sycl::event q4_hc_combine_norm_quant_launch(sycl::queue & q, float * residual, const float * block_out,
                                            const float * inject, const float * norm_w, float * out, int8_t * xq,
                                            uint16_t * asa, int n_tok, int n_embd, int hc, float eps);
// No-xn prefill variant: same residual/xq/asa as the launcher above, but
// skips writing the normalized xn and stores the per-(token, stream) RMS
// scale; q4_hc_inject_mix_nox_launch reconstructs xn on the fly.  Fixed 35B
// geometry (n_embd 2048, hc 4).
sycl::event q4_hc_combine_norm_quant_nox_launch(sycl::queue & q, float * residual, const float * block_out,
                                                const float * inject, const float * norm_w, int8_t * xq,
                                                uint16_t * asa, float * scale, int n_tok, int n_embd, int hc,
                                                float eps, const float * next_inject = nullptr,
                                                float * inj_part = nullptr);
// True when the nox combine can accumulate the next sublayer's inject rows
// (the 1024-thread fixed geometry); the caller then passes next_inject/inj_part.
bool q4_hc_combine_norm_quant_nox_inj_ok(sycl::queue & q);
// Fused HC down from the prequantized activation `xq`/`asa` produced by
// q4_hc_combine_norm_quant_launch: K = 8192 (hc 4 x n_embd 2048), N = 256,
// one token, post-silu epilogue.  Bit-identical to the signed-dp4a warp-split
// HC down GEMV (`i8_grp_quant_gemv_launch` with post_silu_scale != 0) because
// the activation quantization bits are produced by the combine kernel.  Returns
// false (launching nothing) outside that geometry.
bool q4_hc_down_quant_launch(sycl::queue & q, const int8_t * xq, const uint16_t * asa, const int8_t * w8,
                             const uint16_t * wsc, float * out, int K, int N, float post_silu_scale,
                             const uint16_t * wsc_t = nullptr);
// MTP-verify HC down: M rows (2..9) of the 35B geometry (K = 8192, N = 256) with
// one 256-thread work-group per output column, a thread per 32-value group and
// the row-major transposed f16 scale plane `wsc_t` ([N][K/32]).  One WG per
// column gives N = 256 work-groups (32 with the M=1 dist mapping), so the M-row
// case is not occupancy-bound; the per-group dp4a tree and the silu epilogue
// match q4_hc_down_quant_launch.  M >= 2 only; returns false outside the
// geometry.
bool q4_hc_down_quant_rows_launch(sycl::queue & q, const int8_t * xq, const uint16_t * asa, const int8_t * w8,
                                  const uint16_t * wsc_t, float * out, int M, int K, int N, float post_silu_scale);
// MTP-verify M-row shared expert (35B geometry: n_embd 2048, n_ff 512):
// gate/up with fused per-32 activation quantization and silu(gate)*up output
// h [M][n_ff]; down with fused quantization of h.  `nc` columns per work-group
// (gate/up: 4 warps/column, TX=nc*128; down: 1 warp/column, TX=nc*32).  M is
// 2..9.  Returns false outside the geometry or when the work-group limit
// rejects TX.
bool q4_shared_gateup_verify_launch(sycl::queue & q, const float * x, const int8_t * gw, const uint16_t * gsc,
                                    const int8_t * uw, const uint16_t * usc, float * hout, int M, int nc, int n_embd,
                                    int n_ff);
bool q4_shared_down_verify_launch(sycl::queue & q, const float * h, const int8_t * dw, const uint16_t * dsc,
                                  float * out, int M, int nc, int K, int N);
// MTP-verify M-row HC sublayer tail: quantize lo, up GEMV (4 streams x n_embd),
// stream mix and the F32 inject projection in one launch (35B geometry: hc 4,
// n_embd 2048, K 256, up rows 8192).  `iw_f32` is the preconverted inject plane
// [4][8192]; `gate_out` may be null.  Returns false outside the geometry.
bool q4_hc_up_mix_verify_launch(sycl::queue & q, const float * lo, const int8_t * upw8, const uint16_t * upwsc,
                                int n_up_rows, const float * iw_f32, int iK, int iN, const float * xn,
                                float * inj_out, float * mixed, float * gate_out, int M, int n_embd, int hc);
sycl::event q4_silu_scale_launch(sycl::queue & q, float * x, int n, float scale);
// K is not a multiple of 256 (the HC up projection's 320): the ordinary GEMV
// works in 256-value superblocks and would drop the tail.
void q4_up_gemv_launch(sycl::queue & q, const void * w, uint32_t type, const float * x, int xs, float * out, int os,
                       int n_tok, int K, int N);
void q4_inject_launch(sycl::queue & q, const void * w, uint32_t type, const float * x, int xs, float * out, int os,
                      int n_tok, int K, int N);
// qwen4exp FFN tail: routed-expert reduce + shared-expert gate add + HC combine
// in one launch (writes `block_out` and accumulates the 4 stream residual).
void q4_moe_reduce_gate_combine_launch(sycl::queue & q, const float * acc, const float * wts, int top_k, int n_tok,
                                       int n_embd, const void * gate, uint32_t gtype, const float * mixed,
                                       int x_stride, const float * shared, int sh_stride, const float * inject, int hc,
                                       float * residual, float * block_out, int out_stride,
                                       const float * sgate_pre = nullptr);
// Fused FFN tail: routed reduce + shared gate add + shared down projection
// (the bit-identical i8_grp_quant_gemv_impl<16> arithmetic) + combine in one
// launch.  Bit-identical to q4_moe_reduce_gate_combine_launch after the shared
// down GEMV on sh_h; sh_w8/sh_wsc are the shared down tensor's grouped-int8
// store ([sh_N][sh_K] bytes / [sh_K/32][sh_N] f16).
void q4_moe_reduce_gate_combine_shdn_launch(sycl::queue & q, const float * acc, const float * wts, int top_k,
                                            int n_tok, int n_embd, const void * gate, uint32_t gtype,
                                            const float * mixed, int x_stride, const float * sh_h,
                                            const float * sh_up, int sh_stride, int sh_K, int sh_N,
                                            const int8_t * sh_w8, const uint16_t * sh_wsc,
                                            const float * inject, int hc, float * residual, float * block_out,
                                            int out_stride, const float * sgate_pre = nullptr);
// qwen4exp: the HC inject and HC mix are independent, so one dispatch can carry
// both (inject groups first, then the mixer's).  Bit-identical to the two
// launches; falls back to them when the inject is not the F32 workgroup form.
// qwen4exp PLE device epilogue (q4_ple.cpp).  gate reads the residual in place
// (hidden) and writes the per-(token,stream) sqrt-magnitude gate; gated_norm
// does value*gate + grouped RMSNorm; conv_residual does the 4-tap causal conv
// (normed within the chunk / hist before it) + silu + gated, accumulating into
// the residual IN PLACE.  Host USM buffers (value/key/gate/normed/hist) are
// read/written over PCIe; only the residual must be device memory.
sycl::event q4_ple_gate_launch(sycl::queue & q, const float * key, const float * hidden, const float * w_key,
                               const float * w_query, float * gate, const int32_t * rows, int n_tok, int n_embd,
                               int hc, float eps);
sycl::event q4_ple_gated_norm_launch(sycl::queue & q, const float * value, const float * gate, const float * w_conv,
                                     float * gated, float * normed, const int32_t * rows, int n_tok, int n_embd,
                                     int hc, float eps);
sycl::event q4_ple_conv_residual_launch(sycl::queue & q, const float * gated, const float * normed,
                                        const float * conv_w, float * residual, const float * hist,
                                        const int32_t * n_hist, const int32_t * rows, const int32_t * slots,
                                        const int32_t * poss, const int32_t * base_pos, int n_tok, int n_embd,
                                        int hc, int ngram, int kern, int hist_rows);
// Single-launch n_tok==1 epilogue: one 256-thread work-group per stream runs
// the gate, gated-norm and conv-residual arithmetic above in order, keeping
// the current token's gated/normed rows in SLM.  Bit-identical outputs to the
// three launches (same subgroup reductions and channel loop order).
sycl::event q4_ple_apply_fused_launch(sycl::queue & q, const float * key, const float * hidden, const float * w_key,
                                      const float * w_query, const float * value, const float * w_conv,
                                      const float * conv_w, float * residual, float * gate, float * gated,
                                      float * normed, const float * hist, const int32_t * n_hist,
                                      const int32_t * rows, const int32_t * slots, const int32_t * poss,
                                      const int32_t * base_pos, int n_tok, int n_embd, int hc, float eps,
                                      int ngram, int kern, int hist_rows);
// Bit-exact BF16 PLE projection on the device (M=1).  Raw GGUF bf16 weight rows
// for key/value, float activation; output is bit-identical to the host AVX-512
// dequant_sb(type 30) + dot_f32_avx512 path.  K must be a multiple of 256.
void q4_ple_bf16_gemv_launch(sycl::queue & q, const void * w_key, const void * w_val, int rows_key, int rows_val,
                             const float * x, int K, float * out_key, float * out_val);
sycl::event q4_hc_inject_mix_launch(sycl::queue & q, const void * iw, uint32_t type, const float * ix, int ixs,
                                    float * iout, int ios, int iK, int iN, const float * xn, const float * gate,
                                    float * mixed, int n_tok, int n_embd, int hc);
// No-xn prefill inject+mix: reads the residual, per-(token,stream) RMS scale
// and norm weight from q4_hc_combine_norm_quant_nox_launch and reconstructs
// the normalized activation as (residual * scale) * norm_w.  Same arithmetic
// and reduction order as q4_hc_inject_mix_launch on the F32 inject path
// (hc 4, iN 4, iK = hc * n_embd, n_embd multiple of 256).  Returns false
// outside that geometry.
bool q4_hc_inject_mix_nox_launch(sycl::queue & q, const void * iw, const float * res, const float * xscale,
                                 const float * normw, float * iout, int ios, int iK, int iN, const float * gate,
                                 float * mixed, int n_tok, int n_embd, int hc, const float * inj_part = nullptr,
                                 const int8_t * mix_xq = nullptr, const uint16_t * mix_asa = nullptr);
// One decode launch for the four-stream HC sublayer tail: the dense int8 up
// GEMV, the Q8_0/F32 inject projection and the stream mix.  Specialized for
// hc == 4, low-rank K == 256, n_tok == 1 and n_embd % 16 == 0.  `w8`/`wsc` are
// the grouped-int8 store's [hc*n_embd][256] bytes and [8][hc*n_embd] f16
// scales.  Bit-identical to gemm_i8_quant_group + q4_hc_inject_mix_launch;
// `gate_out` may be null, and `lo` must be the post-silu low-rank vector.
// When `iw_f32` is given for a Q8_0 inject (`type == 8`), the inject uses the
// preconverted exact-order F32 store (`hc_inject_f32` in the qwen4exp state)
// and the same lane/warp reduction tree as the Q8_0 reference: bit-identical
// to the raw Q8_0 path, without the per-block f16 decode and byte loads.
// Returns an event from the single kernel launch.
sycl::event q4_hc_up_mix_inject_launch(sycl::queue & q, const int8_t * w8, const uint16_t * wsc, const float * lo,
                                       float * gate_out, const void * iw, uint32_t type, const float * ix, int ixs,
                                       float * iout, int ios, int iK, int iN, const float * xn, float * mixed,
                                       int n_embd, int hc, const float * iw_f32 = nullptr);

// Persistent cooperative HC sublayer for the 35B decode geometry (hc 4,
// n_embd 2048, low-rank 256, K 8192): one grid of 32 co-resident 1024-thread
// work-groups executes (optionally) combine+norm+quant, the distributed-exact
// down GEMV + post-silu, and the fused up GEMV + mix + inject with
// device-scope grid barriers between phases.  `bar` is a 64-uint32 slot whose
// [0] arrival count and [32] generation (separate cache lines) are zeroed once
// at setup and updated only by the kernel (safe for repeated launches and
// graph replay).  `inj_w` is the raw inject pointer (Q8_0 or F32); `inj_f32`
// is the preconverted exact-order F32 Q8_0 store when available.  Returns
// false (launching nothing) outside the profile-enabled geometry.  Bit-
// identical to q4_hc_combine_norm_quant_launch + q4_hc_down_quant_launch +
// q4_hc_up_mix_inject_launch (or the down+up pair when do_combine is false).
bool q4_hc_sublayer_coop_launch(sycl::queue & q, bool do_combine, float * residual, const float * block_out,
                                const float * inject_old, const float * norm_w, float * xn_out, int8_t * xq,
                                uint16_t * asa, float eps, const int8_t * down_w8, const uint16_t * down_wsc_t,
                                float * lo_out, const int8_t * up_w8, const uint16_t * up_wsc, float * gate_out,
                                const void * inj_w, const float * inj_f32, uint32_t inj_type, const float * ix,
                                int ixs, float * inj_out, int iK, int iN, float * mixed_out, int hc, int n_embd,
                                int lowr, float post_silu_scale, uint32_t * bar, sycl::event * ev_out = nullptr);

// qwen4exp token-mixer decode fusion (q4_mixer.cpp): merges gated_norm_launch
// into the activation quantization phase of the single-segment
// i8_grp_quant_gemv_launch for ssm_out (attn = gdn attn_pre, z = gate).  It is
// bit-identical to the two-launch path.  M == 1 decode only; K must equal
// n_heads*head_dim.  Returns false (and launches nothing) when the geometry or
// the SLM tile is out of scope.
bool q4_gdn_norm_quant_gemv_launch(sycl::queue & q, const i8_grp_seg & seg, const float * attn, const float * z,
                                   const float * weight, int n_heads, int head_dim, float eps, bool sigmoid_gate,
                                   int K);

// ---- qwen4exp MTP verify (M = 2..9 rows) fused kernels (q4_verify.cpp) ----
// Multi-row form of the fast grouped-int8 GEMV: quantizes the M activation
// rows once and streams each weight row once for all M outputs.  One launch
// covers up to four segments sharing K (attention q/w/k/v; wo is a single
// segment).  Default: SG=8/C=2/TX=512 (same per-column fp order as nat_gemm,
// signed dp4a without XOR correction); a SG=32 persistent warp-per-row form is
// kept for PF_Q4_VERIFY_C2=0 or rows below PF_Q4_VERIFY_C2_MIN_ROWS.  Returns
// false without launching when M is outside 2..9, a segment is invalid, or the
// SLM tile does not fit the card (caller keeps the gemv_many/nat_gemm path).
bool q4_verify_i8_gemv_launch(sycl::queue & q, const i8_grp_seg * segs, int n_segs, int total_rows, const float * x,
                              int x_stride, int M, int K);
// Exact verify-GEMV (SG=16, C=2) quantization of compact NextN draft-input
// half rows: x[n_rows][K] -> xq[n_rows][K] + f16 scales[n_rows][K/32], using
// qv_quant_rows_sg's scale (lmax/127, zero group = 1) and rounding.
bool q4_mtp_eh_quant_launch(sycl::queue & q, const float * x, int x_stride, int n_rows, int K, int8_t * xq,
                            uint16_t * asa);
// NextN draft-input projection for a staged prompt batch (T tokens, hc = 4),
// bit-identical per output row to q4_verify_i8_gemv_launch on the materialized
// [T*hc][2*n_embd] cat rows (same per-lane group order and SG16 reduction),
// but reading the compact [T][n_embd] enorm + [T*hc][n_embd] hnorm*hprev
// quantized rows once per token.
bool q4_mtp_eh_batch_launch(sycl::queue & q, const int8_t * w8, const uint16_t * wsc, int N, int n_embd, int hc,
                            int T, const int8_t * xq_e, const uint16_t * asa_e, const int8_t * xq_h,
                            const uint16_t * asa_h, float * out, int out_stride);
// GDN verify pre-token-mixer fusion: SG=8/C=2 grid (128 rows per 512-thread
// work-group; qkv and gate rows must be multiples of 128 and the beta/alpha
// rows fit in the trailing work-group) for the four-segment grouped-int8 GEMV
// (wqkv, wgate, ssm_beta, ssm_alpha) with the causal-conv epilogue (silu, then
// the q/k-group L2 norm using n_k_heads/norm_eps; v groups unchanged), the
// conv-window shift/checkpoint snapshot, the raw QKV qsave copy and the
// per-(token,head) beta/alpha coefficient precompute folded in.  conv_k must be
// 4; conv_dim == segs[0].n_rows.  Returns false outside that geometry.  The
// conv_out it writes is already normalized: gdn_verify_recur_launch must be
// called with norm_pre=false.
bool q4_gdn_verify_pre_launch(sycl::queue & q, const i8_grp_seg * segs, const float * x, int M, int K,
                              const step_info * info, float * conv_state, const float * conv_w, float * conv_out,
                              int conv_dim, pc_snap snap, const float * dt_bias, const float * ssm_a, float * pre_bt,
                              float * pre_g, float * qsave, int n_k_heads, float norm_eps);
// GDN verify recurrence for M consecutive positions (M = 2..9) at the 35B
// geometry (head_dim 128).  Reads precomputed bt/g from pre_bt/pre_g laid out
// [m][n_heads], applies the deferred q/k L2 norm when norm_pre (the
// association tree of gdn_conv_launch/gdn_kernel), writes the per-token state
// snapshots for rollback (mtp_dt layout) and the per-token attn output.
// Bit-identical to gdn_launch with the same inputs.
bool gdn_verify_recur_launch(sycl::queue & q, const float * conv_out, const float * pre_bt, const float * pre_g,
                             float * state, float * attn_out, const step_info * info, int head_dim, int n_k_heads,
                             int n_heads, int conv_dim, float scale, int n_rows, int tpb_arg, pc_snap snap,
                             bool norm_pre, float norm_eps, int M);
// GDN verify gated-norm + activation quantize + grouped-int8 ssm_out GEMV for
// M rows: one 1024-thread work-group per 32 output rows, phase 1 computes the
// per-head RMSNorm + sigmoid(z) gate and the per-32 int8 quantization into SLM
// (bit-identical to gated_norm_launch + act_quant_grp_launch), phase 2 streams
// the ssm_out weight row once for all M rows.  When xq_tmp/asa_tmp scratch is
// supplied, a tiny per-head kernel does the norm/quant once per layer and each
// work-group stages the padded SLM tile from it.  M = 2..9; returns false when
// the geometry/SLM tile is out of scope.
bool q4_gdn_norm_quant_gemv_rows_launch(sycl::queue & q, const i8_grp_seg & seg, const float * attn, const float * z,
                                        const float * weight, int n_heads, int head_dim, float eps, bool sigmoid_gate,
                                        int M, int K, int8_t * xq_tmp = nullptr, uint16_t * asa_tmp = nullptr);

void q4_repeat_launch(sycl::queue & q, const float * emb, float * residual, int n_tok, int n_embd, int hc);

// ---------------------------------------------------------------------------
// DP4A (int8) path.  Weights live in the SI8 format (see w8.h); activations
// are quantized on the fly by xq_launch into per-16-element symmetric int8
// groups (scale + sum(q) kept alongside for the weight min/zero-point).
//
// xq_launch: x8[t][k] = clamp(round(act/sx)), where act = x (or silu(x)*up).
//   xmeta[t][g] = fp16(sx) | fp16(0)<<16      (g = k/16)
//   xsumq[t][g] = sum of the 16 int8 values    (for the min correction)
void xq_launch(sycl::queue & q, const float * x, const float * up, int x_stride, int up_stride, int8_t * x8,
               sycl::float2 * xmeta, int32_t * xsumq, const step_info * info, int TB, int K);

// dp4a_gemv_launch: single-token decode GEMV on SI8 weights.
// One sub-group covers 32 rows (lane = row), so the group-major weight layout
// gives fully coalesced 16-byte loads for the whole sub-group.  The quantized
// activation group (16 bytes) and its scale/sum are broadcast.
void dp4a_gemv_launch(sycl::queue & q, const w8t & w, const int8_t * x8, const sycl::float2 * xmeta,
                      const int32_t * xsumq, float * out, const float * residual, float alpha, int n_rows_out);

// i8_row_gemv_launch: single-token decode GEMV over a row-major [N][K] int8
// weight with one fp32 scale per row (the oneDNN weight buffer). `xq` is the
// row-quantized activation (K int8 values) and `sx_dev` a device pointer to its
// scale (read inside the kernel).
void i8_row_gemv_launch(sycl::queue & q, const int8_t * w, const float * sw, const int8_t * xq, const float * sx_dev,
                        float * out, int K, int N, const float * residual, float alpha);

// One launch for all segments of a decode call: `segs` (device array, n_segs
// entries) share the activation row `xq`/`sx_dev`.  total_rows = sum(n_rows).
void i8_row_gemv_multi_launch(sycl::queue & q, const gemv_seg * segs, int n_segs, int total_rows, const int8_t * xq,
                              const float * sx_dev, const int32_t * xsum_dev);

// dp4a_gemm_launch: out[t][row] = alpha * sum_k w[row][k] * x[t][k] (+ residual)
// with w in SI8 and x quantized as above.  One workgroup covers 256 rows, each
// sub-group a 32-row x 32-token tile (hardware dp4a).
void dp4a_gemm_launch(sycl::queue & q, const w8t & w, const int8_t * x8, const sycl::float2 * xmeta,
                      const int32_t * xsumq, float * out, int out_stride, const float * residual, float alpha, int TB);

// ---------------------------------------------------------------------------
// Vision encoder kernels (src/kernels/vit.cpp).  All activations are fp32 and
// the weights are BF16 (type 30) or F32 (type 0), row-major [N][K].
// ---------------------------------------------------------------------------

// out[t][n] = alpha * sum_k W[n][k] * x[t][k] + (residual ? residual[t][n] : 0)
void vit_gemm_launch(sycl::queue & q, const void * w, uint32_t wtype, int N, int K, const float * x, int x_stride,
                     float * out, int out_stride, int T, float alpha, const float * residual);

// LayerNorm over n elements per row (bias optional), with an optional input
// stride and output stride.
void vit_layernorm_launch(sycl::queue & q, const float * x, int x_stride, const float * w, const float * b, float * out,
                          int out_stride, int rows, int n, float eps);

// in-place GELU (tanh approximation), matching ggml_gelu
void vit_gelu_launch(sycl::queue & q, float * x, int n);
// in-place quick_gelu (Qwen2-VL vision blocks) and exact erf GELU (merger)
void vit_quick_gelu_launch(sycl::queue & q, float * x, int n);
void vit_gelu_errf_launch(sycl::queue & q, float * x, int n);
// out[r][i] = silu(gate[r][i]) * up[r][i] (row stride `stride`)
void vit_silu_mul_launch(sycl::queue & q, const float * gate, const float * up, int stride, float * out, int rows,
                         int cols);

// y[row][i] += bias[i] for rows rows of cols elements
void vit_add_bias_launch(sycl::queue & q, float * y, int y_stride, const float * bias, int rows, int cols);

// y[row][i] += x[row][i] for rows rows of cols elements
void vit_add_launch(sycl::queue & q, float * y, int y_stride, const float * x, int x_stride, int rows, int cols);

// 2D "vision" RoPE on the Q and K halves of the fused qkv buffer
// ([n_tok][3*n_embd]); pairs 0..head_dim/4-1 use the patch row, the rest the
// patch column, with the frequency exponent reset per section.
void vit_rope_launch(sycl::queue & q, float * qkv, int qkv_stride, int n_tok, int n_head, int head_dim, int out_w,
                     int merge, float rope_base);

// bidirectional (non-causal) attention over all n_tok tokens, per head
void vit_attn_launch(sycl::queue & q, const float * qkv, int qkv_stride, float * out, int out_stride, int n_tok,
                     int n_head, int head_dim, float scale);

// copy rows of `cols` elements: out[row][i] = x[row][i]
void vit_copy_launch(sycl::queue & q, const float * x, int x_stride, float * out, int out_stride, int rows, int cols);

// inkling2v axial 2D vision RoPE on the Q and K halves of the fused qkv buffer
// ([n_tok][3*n_embd], q|k|v).  Token 0 is the CLS (position 0); token t >= 1 is
// a patch in the tower's merged order (m = (t-1)/merge^2, sub = (t-1)%merge^2,
// py = (m/out_w)*merge + sub/merge, px = (m%out_w)*merge + sub%merge).  The
// first head_dim/2 dims rotate by pos_w = px+1 and the second half by
// pos_h = py+1, each with n_dims = head_dim/2 and GPT-NeoX pair layout.
void inkling2v_rope_launch(sycl::queue & q, float * qkv, int qkv_stride, int n_tok, int n_head, int head_dim,
                           int out_w, int merge, float rope_base);

// x[row][i] += scale[i] * y[row][i] (inkling2v LayerScale + residual)
void inkling2v_scale_add_launch(sycl::queue & q, float * x, int x_stride, const float * y, int y_stride,
                                const float * scale, int rows, int cols);

// ---------------------------------------------------------------------------
// Audio encoder kernels (src/kernels/at.cpp).
// ---------------------------------------------------------------------------

// 1D conv (reference conv1d_all in audio_model.cpp):
//   out[t][o] = b[o] + sum_tap sum_i w[o][tap*x_in+i] * x[t*stride+tap-pad][i]
// with zero padding outside the input; `w` is f32 [w_out][taps*x_in].
void at_conv1d_launch(sycl::queue & q, const float * x, int x_frames, int x_in, int taps, int stride, int pad,
                      const float * w, const float * b, float * out, int y_frames, int w_out);

// 1D RoPE on the Q/K halves of a fused qkv buffer ([n_tok][3*n_embd]):
// every pair of token t uses position t with the standard inverse frequencies.
void at_rope1d_launch(sycl::queue & q, float * qkv, int qkv_stride, int n_tok, int n_head, int head_dim,
                      float rope_base);

// ---------------------------------------------------------------------------
// DFlash / DFlash2 draft model (src/backend/gpu/kernels/dflash.cpp).  The draft
// is a separate 5-layer model with head_dim 128, no attention gate, non-causal
// attention inside its own draft block and a *ring* K/V cache (the cell for
// absolute position p is p % ring), so none of the main-model attention kernels
// apply.  See spec/dflash.cpp for the forward that drives them.

// Strided row capture for the draft's target-feature buffer (see dflash.cpp).
void df_capture_launch(sycl::queue & q, const float * src, float * dst, int n_rows, int n, int dst_row_stride);
// out = a + b, elementwise over [n_rows][n].
void df_add_launch(sycl::queue & q, const float * a, const float * b, float * out, int n_rows, int n);
// DFlash2 grouped dynamic depthwise convolution:
//   out[i,c] = sum_{t<=i, t<conv_k} (base[c,n_embd*t,n_embd*conv_k*side]
//                                     + dyn[i,(t*2+side)*n_groups + c/conv_group])
//                                  * x[i-t,c]
// `width` is the conv's channel count (the attention side conv runs on the
// n_head*head_dim-wide attention output, the FFN side on n_embd); `base_width` is
// the conv_base tensor's channel count (the draft's n_embd) and `dyn_proj` the
// projection's row stride.
void df_conv_launch(sycl::queue & q, const float * x, const float * dyn, const float * base, float * out,
                    const float * residual, int n_rows, int width, int base_width, int conv_k, int conv_group,
                    int dyn_proj, int side);
// Q/K rms-norm + RoPE and the K/V ring write.  `pos_dev` is the absolute position
// of each row (device USM); `do_q` is false for the injection call, which has no
// Q.  kv_bytes is 4 (f32 ring) or 2 (f16 ring).  `row_stride` is the distance in
// floats between consecutive rows of qbuf/kbuf/vbuf: the QKV GEMMs write the
// three segments with a shared [n_head*head_dim + 2*n_head_kv*head_dim] stride,
// so it is *not* head_dim and indexing row r at r*head_dim silently reads a
// neighbouring row's data (that was a 5.4x wrong-value injection).
void df_qknorm_rope_store_launch(sycl::queue & q, float * qbuf, float * kbuf, float * vbuf, const float * q_norm,
                                 const float * k_norm, void * kpool, void * vpool, const int32_t * pos_dev, int n_rows,
                                 int n_head, int n_head_kv, int head_dim, int n_rot, float rope_base, float eps,
                                 int ring, int kv_bytes, bool do_q, int row_stride, bool do_norm);
// Draft attention over [committed window, whole block] (non-causal in the block),
// partials in the main model's [row][head][split][2+head_dim] layout.
void df_attn_launch(sycl::queue & q, const float * qbuf, const void * kpool, const void * vpool, float * partials,
                    const int32_t * pos_dev, int n_rows, int n_blk, int n_head, int n_head_kv, int head_dim,
                    int ring, int swa, int n_splits, float scale, int kv_bytes, int row_stride,
                    bool block_uniform = false);
void df_attn_combine_launch(sycl::queue & q, const float * partials, float * out, int n_rows, int n_head,
                            int head_dim, int n_splits, const float * sinks);
// Per-row top-k over an [M][n] logit matrix; ties resolve to the lower index.
// Per-row top-K over a [M][n] logit matrix.  K <= 30 (derived from the 64 KB SLM budget): the per-lane SLM lists are
// the budget is 8*(256*K+1) + 8*256 <= 65536, so K <= 30; a larger K must be
// IGNORED, not launched (it would fail with UR_RESULT_ERROR_OUT_OF_RESOURCES).  `S` slices per row: each workgroup
// reduces one slice to K and the last pass merges the S*K partials, so the grid is
// M*S workgroups instead of M.  With M=6 a one-workgroup-per-row grid occupies
// 6 of 512 EUs and this kernel measured 2.1 ms for 5.96 MB (~2.8 GB/s).
void df_topk_launch(sycl::queue & q, const float * logits, int n, int32_t * ids, float * vals, int M, int K);
void df_topk_launch(sycl::queue & q, const float * logits, int n, int32_t * ids, float * vals, int M, int K,
                    int32_t * pids, float * pvals, int S);
// DFlash2 candidate selector: fills lattice[i][0..K) with the candidate ids and
// lattice[i][K + p*K + c] with edge(p->c) = <A[p]*gate_i, B[c]> + unary_i[c].
// A/B are the per-token u4 codebooks (rank floats per token, one Q4_K block).
void df_sel_launch(sycl::queue & q, const int32_t * ids, const float * vals, const float * gate,
                   const uint8_t * prev_vals, const uint16_t * prev_scales, const uint16_t * prev_offs,
                   const uint8_t * next_vals, const uint16_t * next_scales, const uint16_t * next_offs,
                   float * lattice, int32_t anchor, int n_blk, int n_vocab, int rank, int K);

// ---------------------------------------------------------------------------
// DSpark drafter (llama.cpp `dflash` variant with a Markov RNN head; see
// build_dspark_inp_block / build_dspark_markov_head in the reference).  These
// replace the DFlash2 selector walk.  The two GEMMs the head needs
// (joint_proj, markov_w2) go through the shared df_gemm, and the `markov_w1[prev]`
// gather through the shared embedding path, so every launcher here is pure
// elementwise/pack math and is unit-tested against a scalar reference.
//
// Block input: row 0 is the *anchor token's* embedding, optionally RMSNorm-ed by
// `tok_norm` (the target's embed_norm); rows 1..M-1 are the learned `mask_embd`
// rows, NOT a mask token id through the embedding table (build_dspark_inp_block).
//   out[r*n_embd + i] = r==0 ? norm(anchor_embd[i]) : mask_embd[(r-1)*n_embd + i]
// `tok_norm` may be null (no tok_norm); `eps` is the target's rms epsilon.
void dspark_block_input_launch(sycl::queue & q, const float * anchor_embd, const float * mask_embd,
                               const float * tok_norm, float * out, int M, int n_embd, float eps);

// Gather one row of an embedding-like table on the device: `out[0:n]` is
// `table[tok_dev[0]]`, dequantized with the shared GGUF dequantizer.  The token
// id lives on the device so the markov chain can advance without a host sync.
void dspark_gather_launch(sycl::queue & q, const void * table, uint32_t type, size_t row_bytes,
                          const int32_t * tok_dev, float * out, int n);

// f_rnn / per-layer context mix: out[i] = sum_s ctx_mix[s] * feat[feat_row][s][i].
// `ctx_mix` already holds the softmax weights (the exporter folds softmax into
// the stored weight), so this is a plain weighted sum, NOT a softmax.  The
// caller runs rmsnorm_launch(out, ctx_norm) afterwards.  `feat` is the
// interleaved [row][n_target*n_embd] block the trunk captured.
void dspark_ctx_mix_launch(sycl::queue & q, const float * feat, int feat_row, int n_target, const float * ctx_mix,
                           float * out, int n_embd, int row_stride = 0, int slot_stride = 0);

// Pack the RNN joint input for one block position:
//   joint_in[0:R]         = state[0:R]
//   joint_in[R:2R]        = w1_prev[0:R]
//   joint_in[2R:2R+E]     = hidden[0:E]
//   joint_in[2R+E:2R+2E]  = f_rnn[0:E]   (only when has_f_rnn; the joint_proj's K
//                                          is then 2R+2E, else 2R+E)
// so the caller can run one df_gemm(joint_proj, joint_in) for the whole batch.
void dspark_pack_joint_launch(sycl::queue & q, const float * state, const float * w1_prev, const float * hidden,
                              const float * f_rnn, float * joint_in, int n_embd, int rank, bool has_f_rnn);

// One RNN step from the projected `joint` [3R], over a [n_rows] batch:
//   gate   = sigmoid(joint[0:R]); cand = tanh(joint[R:2R])
//   state' = gate*state + (1-gate)*cand
//   markov = tanh(joint[2R:3R])
// Pure elementwise; `state` is updated in place ([n_rows][R]), `markov` written
// to a scratch the caller feeds to df_gemm(markov_w2).
void dspark_rnn_state_launch(sycl::queue & q, const float * joint, float * state, float * markov, int n_rows, int rank);

// Fold the Markov bias into the block's base logits and softcap:
//   logits[v] = base_logits[v] + bias[v] (+ w2_bias[v] when present)
//   logits[v] = softcap>0 ? softcap*tanh(logits[v]/softcap) : logits[v]
// over a [n_rows][n_vocab] block-major logit matrix.  softcap is applied AFTER
// the bias (the Inkling path's softcap_after_bias=true, because the rnn_state is
// fixed).  When do_argmax, also writes next_tok[r] = argmax_v logits[r][v].
void dspark_logit_fold_launch(sycl::queue & q, const float * base_logits, const float * bias, const float * w2_bias,
                              float * logits, int n_rows, int n_vocab, float softcap, int32_t * next_tok,
                              bool do_argmax, int base_stride = 0);



// ---------------------------------------------------------------------------
// Mixture of Experts.  The expert a token uses is a runtime value read from
// device memory, so the weight address comes from a slot table rather than from
// the launcher:  slot = slot_map[expert] (-1 = not resident here), and the
// weight is bank + slot*slot_stride.  With every expert resident slot_map is the
// identity, so one kernel serves both the resident and the ncmoe case.
// `x` is the post-attention-norm hidden state, `h` the [n_pairs][n_ff_exp]
// silu(gate)*up intermediate and `acc` the [n_pairs][n_embd] down partials,
// where n_pairs = n_tok*top_k and a pair's token is pair_index/top_k.
// `logits` is caller-owned scratch of n_tok*n_expert floats (8 KB for the 35B).
// It is passed in rather than allocated because the engine records command
// graphs, and a malloc inside a capture is illegal.
// Returns true when the optional decode CSR/activation-quantisation work was
// folded into the fused softmax/top-k kernel (caller skips moe_csr_build_launch
// and moe_actq_launch for the token rows).  All optional pointers default to
// null, preserving the original contract.
bool moe_router_launch(sycl::queue & q, const void * gate_inp, uint32_t gp_type, const float * x, int x_stride,
                       int n_tok, int n_embd, int n_expert, int top_k, float * logits, int32_t * ids, float * wts,
                       const float * mixed = nullptr, int n_embd_q = 0, int8_t * xq = nullptr,
                       uint16_t * asa = nullptr, float * xs = nullptr, int32_t * off = nullptr,
                       int32_t * cur = nullptr, int32_t * active = nullptr, int32_t * nactive = nullptr,
                       int32_t * pair = nullptr, int n_pairs = 0, const void * shexp_gate = nullptr,
                       uint32_t shexp_type = 0, float * sgate = nullptr, int32_t * pos = nullptr,
                       const int8_t * sh_wg = nullptr, const uint16_t * sh_wgsc = nullptr,
                       const int8_t * sh_wu = nullptr, const uint16_t * sh_wusc = nullptr,
                       float * sh_out = nullptr, int sh_nseg = 0, int sh_K = 0,
                       bool * shared_done = nullptr, const int8_t * shd_w8 = nullptr,
                       const uint16_t * shd_wsc = nullptr, float * shd_out = nullptr, const float * shd_x = nullptr,
                       const float * shd_up = nullptr, int shd_nrows = 0, int shd_K = 0,
                       bool * shared_down_done = nullptr, bool logits_precomputed = false);
// Shared-expert gate dot (one sub-group per token), exact arithmetic of the
// gate sub-groups inside the tiled router; used when router logits are
// precomputed by a separate dense matmul.
void moe_shared_gate_dot_launch(sycl::queue & q, const void * gate, uint32_t gate_type, const float * x, int x_stride,
                                int n_tok, int n_embd, float * sgate);
// Opt-in multi-partial softmax + top-k over PRECOMPUTED per-token logits.  The
// single-work-group fused path in moe_router_launch is the default; this is only
// called from there when PF_MOE_TOPK_SPLIT selects S in {2,4,8}.  `split <= 1`
// falls through to the same fused kernel with the given work-group width, so
// S=1 is bit-identical to the default.  Scratch is per-queue and reused.
sycl::event moe_router_softmax_topk_split_launch(sycl::queue & q, float * logits, int n_tok, int n_expert, int top_k,
                                                 int32_t * ids, float * wts, int split, int wg);
// token -> expert CSR (`off[n_expert+1]`, `pair[n_pairs]`) plus the list of
// experts that at least one token selected (`active`, `n_active`).
void moe_csr_clear_launch(sycl::queue & q, int32_t * off, int32_t * cur, int32_t * active, int32_t * n_active,
                          int n_expert);
void moe_csr_count_launch(sycl::queue & q, const int32_t * ids, int n_pairs, int32_t * off);
void moe_csr_prefix_launch(sycl::queue & q, int32_t * off, int32_t * active, int32_t * n_active, int n_expert);
void moe_csr_scatter_launch(sycl::queue & q, const int32_t * ids, int32_t * off, int32_t * cur, int32_t * pair,
                            int n_pairs);
// One-launch CSR build for a decode token (clear + count + prefix + active +
// scatter in a single work-group).  Same off/active/pair contract as the four
// launches above; used when n_tok == 1 where the top-k ids are distinct.
void moe_csr_build_launch(sycl::queue & q, const int32_t * ids, int n_pairs, int n_expert, int32_t * off,
                          int32_t * cur, int32_t * active, int32_t * n_active, int32_t * pair);
// Fused CSR build + activation quantization in one launch: work-group 0 builds
// the CSR while the other work-groups run the fast grouped activation
// quantizer, overlapping two independent kernels on the in-order queue.  Same
// outputs as moe_csr_build_launch followed by moe_actq_launch.
void moe_csr_build_actq_launch(sycl::queue & q, const int32_t * ids, int n_pairs, int n_expert, int32_t * off,
                               int32_t * cur, int32_t * active, int32_t * n_active, int32_t * pair, const float * x,
                               int x_stride, int n_rows, int K, int8_t * xq, uint16_t * asa, float * xs);
// Inverse of the CSR scatter: pos[pair[i]] = i.  The banked prefill keeps
// d_moe_acc in CSR order (a contiguous GEMM destination) and the weighted
// reduction needs the pair id -> position map.
void moe_csr_pos_launch(sycl::queue & q, const int32_t * pair, int32_t * pos, int n_pairs);
void moe_gate_up_launch(sycl::queue & q, const void * gbank, const void * ubank, const int32_t * slot_map,
                        size_t slot_gb, size_t slot_ub, const int32_t * off, const int32_t * pair,
                        const int32_t * active, const int32_t * n_active, int n_act_max, const float * x, int x_stride,
                        float * h, int h_stride, int n_embd, int n_ff_exp, int top_k, uint32_t gtype,
                        uint32_t utype);
void moe_down_launch(sycl::queue & q, const void * dbank, const int32_t * slot_map, size_t slot_db, const int32_t * off,
                     const int32_t * pair, const int32_t * active, const int32_t * n_active, int n_act_max,
                     const float * h, int h_stride, float * acc, int acc_stride, int n_embd, int n_ff_exp,
                     uint32_t dtype);
// ---------------------------------------------------------------------------
// Grouped dp4a expert GEMM (the prefill path; see docs/design/15-moe-ncmoe.md).
//
// Quantize a MoE activation tile to the form the dense int8 path already uses
// - per-row-group int8 plus an f16 scale and an f32 sum per 32-wide group -
// so `moe_grp_*` below can drive dp4a straight off the GGUF expert blocks.
// One 32-lane group per (row, group), i.e. the same shape as
// `act_quant_grp_launch`, so the two paths agree on what an activation is.
void moe_actq_launch(sycl::queue & q, const float * x, int x_stride, int n_rows, int K, int8_t * xq,
                     uint16_t * asa, float * xs, const int32_t * ids = nullptr,
                     const int32_t * slot_map = nullptr, const int32_t * off = nullptr,
                     const int32_t * pair = nullptr, const int32_t * active = nullptr,
                     const int32_t * n_active = nullptr, int n_act_max = 0);
// silu(gate) * up for every routed pair: one launch, both banks read in the
// same pass so the activation row is fetched once.  Returns false when the
// geometry or a quant type is outside what the dp4a path implements, and the
// caller must then use moe_gate_up_launch.
//
// `dec` selects the DECODE-shaped tile (PF_MOE_CFG_DEC) instead of the prefill
// one.  The two are different shapes, not different tunings: a prefill routes
// ~54 (token, expert) pairs per expert and a decode step routes one, so the
// prefill's M=8 row tile is seven eighths empty on a decode step and the
// decode's own tile is one or two rows.
bool moe_grp_gate_up_launch(sycl::queue & q, const void * gbank, const void * ubank, const int32_t * slot_map,
                            size_t slot_gb, size_t slot_ub, const int32_t * off, const int32_t * pair,
                            const int32_t * active, const int32_t * n_active, int n_act_max, int n_expert,
                            int n_pairs, const int8_t * xq, const uint16_t * asa, const float * xs, float * h, int h_stride,
                            int n_embd, int n_ff_exp, int top_k, uint32_t gtype, uint32_t utype, bool dec);
// Fused Q5_K (type 13) decode gate/up + silu + per-32-group activation
// quantization.  One launch replaces moe_grp_gate_up_launch() (case 61 decode
// tile) + moe_actq_launch(), writing the same f32 silu*up row (out_h optional)
// and the quantized hidden tile to out_xq/out_asa/out_xs.  Bit-identical to
// the two-launch sequence; returns false when the geometry/config is outside
// the M=1 32-column decode tile so the caller keeps the two launches.
bool moe_grp_gate_up_q5_siluq_launch(sycl::queue & q, const void * gbank, const void * ubank,
                                     const int32_t * slot_map, size_t slot_gb, size_t slot_ub,
                                     const int32_t * off, const int32_t * pair, const int32_t * active,
                                     const int32_t * n_active, int n_act_max, int n_expert, int n_pairs,
                                     const int8_t * xq, const uint16_t * asa, const float * xs, int8_t * out_xq,
                                     uint16_t * out_asa, float * out_xs, float * out_h, int n_embd, int n_ff_exp,
                                     int top_k, uint32_t gtype, uint32_t utype, bool dec);
// Decode GEMV over the routed down int8 bank (PF_MOE_DOWN_I8): one warp per
// (pair, output row), 32 lanes covering a 32-value group each, contiguous int8
// reads.  out[p][n] = sum_g asa[p][g] * step[g][n] * dot(xq[p][g], q8[n][g]).
// No host read and no wait, so it records into the decode command graph exactly
// like the raw row GEMV it replaces (the raw planes are not uploaded once a
// layer is banked).
void moe_i8_gemv_down_launch(sycl::queue & q, const uint8_t * bank, size_t plane_bytes, const int32_t * ids,
                             int n_pairs, const int8_t * xq, const uint16_t * asa, const float * xs, int K, int N,
                             float * out, int out_stride);
// The single-token decode's expert GEMV, row-shaped instead of group-shaped:
// one warp per (expert, output row), 32 lanes covering a superblock's 128 weight
// bytes as one coalesced access.  Declines unless every active expert has
// exactly one pair (the M=1 decode) and the type has the 4-byte lane mapping
// (Q4_K/Q5_K), in which case the caller falls back to the grouped path above.
// A device profile's moe.row_gemv selects it (Xe2: yes; Xe-LP/HPG: no).
bool moe_row_gemv_gate_up_launch(sycl::queue & q, const void * gbank, const void * ubank, const int32_t * slot_map,
                                 size_t slot_gb, size_t slot_ub, const int32_t * ids, int n_pairs,
                                 const int8_t * xq, const uint16_t * asa, float * h, int h_stride, int n_embd,
                                 int n_ff_exp, uint32_t gtype, uint32_t utype);
bool moe_row_gemv_down_launch(sycl::queue & q, const void * dbank, const int32_t * slot_map, size_t slot_db,
                              const int32_t * ids, int n_pairs, const int8_t * xq, const uint16_t * asa,
                              float * acc, int acc_stride, int n_embd, int n_ff_exp, uint32_t dtype);
// Grouped u4 gate/up prefill GEMM over the resident per-expert bank: one
// launch for every (active expert, column block) of a layer, each workgroup
// staging a 128-value K chunk of the expert's u4 plane (expanded to int8 in
// SLM) and running the expert's pairs in 64-row tiles.  The caller has already
// quantized the token rows with act_quant_grp_run (xq/asa/xs), so no gather or
// per-tile quantize happens.  `gate` != null applies silu(gate)*acc (the up
// launch, in place over the gate output).  Returns false when the shape cannot
// be served.
bool moe_grp_u4_launch(sycl::queue & q, const uint8_t * bank, size_t plane_bytes, const int32_t * off,
                       const int32_t * pair, const int32_t * active, const int32_t * n_active, int n_act_max,
                       const int8_t * xq, const uint16_t * asa, const float * xs, float * out, int out_stride, int K,
                        int N, int top_k, const float * gate, int proj = 0, bool single = false,
                        const int32_t * slot_map = nullptr);
// Codebook (IQ4_XS) sibling of moe_grp_u4_launch: identical bank/tile layout,
// but the nibble plane holds IQ4_XS codebook *indices* and the staging expands
// them through kvalues_iq4nl into signed int8 (dp4a_s8s8) instead of the u4
// 0..15 unsigned nibbles (dp4a_s8u8).  off is stored 0 (the codebook carries
// the sign), so the bank plane is otherwise the u4 one.  Same arithmetic as the
// raw moe_grp_gate_up_launch's type-23 path, only a different read layout.
bool moe_grp_cb4_launch(sycl::queue & q, const uint8_t * bank, size_t plane_bytes, const int32_t * off,
                        const int32_t * pair, const int32_t * active, const int32_t * n_active, int n_act_max,
                        const int8_t * xq, const uint16_t * asa, const float * xs, float * out, int out_stride, int K,
                        int N, int top_k, const float * gate, int proj = 0, bool single = false,
                        const int32_t * slot_map = nullptr);
// Raw Q6_K tiled prefill down GEMM on DP4A (moe_q6_dp4a.cpp): stages each
// 16-value half as signed int8 (v-32), accumulates with dp4a_s8s8 against the
// pre-quantized activation, and scales once per 16-value sub-block by
// d*scale*asa.  Down only: activation/output row = pair id.
bool moe_q6_dp4a_launch(sycl::queue & q, const void * bank, size_t slot_stride,
                        const int32_t * slot_map, const int32_t * off, const int32_t * pair,
                        const int32_t * active, const int32_t * n_active, int n_act_max,
                        const int8_t * xq, const uint16_t * asa, float * out, int out_stride,
                        int K, int N, int bm_env);
// Fused u4/cb4 gate+up prefill GEMM over the resident fused bank: one launch
// shares the staged activation and writes silu(gate)*up directly (same per-group
// arithmetic as moe_grp_u4_launch/moe_grp_cb4_launch).  `cb4` selects the IQ4_XS
// codebook expansion; returns false for an unsupported tile geometry.
// Batched u4 expert gate/up support (moe_batch.cpp), used by the skew-robust
// bucketed oneDNN path.  All three operate on the bank's 32-value-group layout
// (PF_W4_GROUP=32).
//   copy: for each batch slot j, expert e = meta_e ? meta_e[j] : j (skip dummy
//         meta_e<0; direct mode with meta_e=null skips off-inactive experts)
//         copies the [ng][N2] f16 step plane to wsc[j] and, when wvals is
//         non-null, the [N2][K/2] u4 value plane to wvals[j].
//   pack: fills the active [B][M] activation rows (src/ssc/xsr) and writes the
//         pair-id map prow for every row (-1 for padding; padded src/scale rows
//         are left untouched because the pool starts zeroed and oneDNN rows are
//         independent).  meta_start/meta_count select the CSR slice of each
//         batch item; when both are null direct mode uses the batch index as
//         expert and min(off[e+1]-off[e], M) rows.
//   epilogue: adds the f16 offset correction `sum_g xsr[row,g]*off[e,g,n]` (off
//         read straight from the bank) to the f32 gate/up matmul output and
//         writes silu(gate)*up to h[prow[row]].
bool moe_batch_copy_launch(sycl::queue & q, const uint8_t * bank, size_t plane_bytes,
                           const int32_t * meta_e, const int32_t * meta_count, const int32_t * off,
                           int B, int K, int N2, uint8_t * wvals, uint16_t * wsc);
bool moe_batch_pack_launch(sycl::queue & q, const int8_t * xq, const uint16_t * asa, const float * xs,
                           const int32_t * off, const int32_t * pair, const int32_t * meta_start,
                           const int32_t * meta_count, int B, int M, int K, int top_k, int8_t * src,
                           uint16_t * ssc, uint16_t * xsr, int32_t * prow);
bool moe_batch_epilogue_launch(sycl::queue & q, const float * dst, const uint16_t * xsr,
                               const uint8_t * bank, size_t plane_bytes, const int32_t * meta_e,
                               const int32_t * prow, int B, int M, int K, int N, float * h,
                               int h_stride);
bool moe_grp_u4_fused_launch(sycl::queue & q, const uint8_t * bank, size_t plane_bytes,
                             const int32_t * off, const int32_t * pair, const int32_t * active,
                             const int32_t * n_active, int n_act_max, const int8_t * xq,
                             const uint16_t * asa, const float * xs, float * out, int out_stride,
                             int K, int N, int top_k, bool cb4,
                             const int32_t * slot_map = nullptr);
// Raw Q5_K tiled prefill expert GEMM on DP4A (moe_q5_dp4a.cpp): the same
// CSR-driven (expert, BN=256 column block, BM-row pair tile) grid as
// moe_tiled_gemm_launch, but stages the raw 5-bit block values as int8 and
// accumulates with dp4a against the pre-quantized activation (xq/asa/xs),
// applying the per-32-group affine (step, off) once per group.  `top_k` > 0 is
// gate/up (activation row = pair/top_k), 0 is down (row = pair); `gate` != null
// multiplies by silu(gate) in place.  `bm_env` 0 picks the device-profile BM.
bool moe_q5_dp4a_launch(sycl::queue & q, const void * bank, size_t slot_stride,
                        const int32_t * slot_map, const int32_t * off, const int32_t * pair,
                        const int32_t * active, const int32_t * n_active, int n_act_max,
                        const int8_t * xq, const uint16_t * asa, const float * xs, float * out,
                        int out_stride, int K, int N, int top_k, const float * gate, int bm_env);
// Routed-expert u4 bank (PF_MOE_U4BANK): the prefill's per-expert oneDNN u4
// gate/up GEMM reads a contiguous [tile_m][K] f32 activation tile gathered from
// the token rows its pairs point at, and writes the fused silu(gate)*up back to
// the pair rows.  The padded tile rows are the GEMM's M bucket (32/64) and are
// zero-filled; only the first `n` output rows are scattered.
void moe_u4_gather_launch(sycl::queue & q, const float * x, const int32_t * pair, int p0, int n, int tile_m, int top_k,
                          int K, float * tile);
// Gate/up's activation is quantized ONCE per layer (act_quant_grp_run) instead
// of once per (expert, 64-row tile).  This gathers the already-quantized rows a
// tile needs - xq [tile_m][K] int8, asa [tile_m][K/32] f16, xs [tile_m][K/32]
// f32 - from the token rows `pair[p0+j] / top_k`.  It is the exact same bytes
// the per-tile quantizer would have produced (it quantizes row by row), so the
// oneDNN GEMM's result is unchanged; only the f32 gather + requantize goes
// away, which measured ~35 us of the ~70 us a tile cost.
void moe_u4_gather_i8_launch(sycl::queue & q, const int8_t * xq, const uint16_t * asa, const float * xs,
                             const int32_t * pair, int p0, int n, int tile_m, int top_k, int K, int8_t * tq, int8_t * txe, int8_t * txo,
                             uint16_t * tasa, float * txs, uint16_t * tcorr);
void moe_u4_scatter_silu_launch(sycl::queue & q, const float * g, const float * u, const int32_t * pair, int p0, int n,
                                int N, float * h, int h_stride);
// decode form: both operands already sit at the pair rows (M=1 GEMVs wrote them)
// dst[pair[p0+j]][c] = src[j][c], no activation: the int8 down bank's output is
// already the projection result (the gate/up scatter applies silu because it
// consumed the two halves).
void moe_scatter_launch(sycl::queue & q, const float * src, const int32_t * pair, int p0, int n, int N, float * dst,
                        int dst_stride);
void moe_u4_silu_mul_launch(sycl::queue & q, float * g, const float * u, int n);
// Grouped u4 expert GEMV: one launch for every (pair, row-block) of a decode's
// gate or up projection, straight out of the packed per-expert bank.  The grid
// is (pair, row block) exactly as w4_gemv_launch shapes ONE tensor: each
// sub-group owns output row n and stages its scale/off tile in SLM.  The
// expert of pair ia is ids[ia], its plane starts at
// bank + slot_map?[ids[ia]] * plane_bytes (slot_map == nullptr means identity).
// The activation is the *contiguous* per-32-group int8 form `xq` (moe_actq),
// row = top_k > 0 ? ia / top_k : ia, so no even/odd split is needed; the
// nibble pairs are expanded in registers instead.  With `gate` non-null the
// result is silu(gate[ia * out_stride + n]) * acc (the up pass, in place over
// the gate row).  No host read, no wait: recordable in a command graph.
void moe_u4_gemv_launch(sycl::queue & q, const uint8_t * bank, size_t plane_bytes, const int32_t * slot_map,
                        const int32_t * ids, int n_pairs, const int8_t * xq, const uint16_t * asa, const float * xs,
                        int K, int N, float * out, int out_stride, const float * gate, int top_k);
// IQ4_XS codebook sibling of moe_u4_gemv_launch (M=1 decode): same bank plane
// (fused gate|up indices, f16 scale, zero off), but the nibble plane holds
// codebook indices and each is expanded through kvalues_iq4nl into a signed
// int8 (dp4a_s8s8), matching the M>1 moe_grp_cb4_launch.
void moe_cb4_gemv_launch(sycl::queue & q, const uint8_t * bank, size_t plane_bytes, const int32_t * slot_map,
                         const int32_t * ids, int n_pairs, const int8_t * xq, const uint16_t * asa, const float * xs,
                         int K, int N, float * out, int out_stride, const float * gate, int top_k);
// Fused decode routed gate/up + silu*up + activation quantization
// (PF_Q4_FUSE_GUQ): one launch over the fused [gate | up] u4/cb4 bank writes
// the quantized hidden tile directly (out_xq/out_asa/out_xs with row length
// n_ff and n_ff/32 groups) and the optional f32 hidden row (out_h), instead of
// moe_u4_gemv_launch + moe_silu_quant_fused_launch.  Bit-identical to the two
// launches; returns false when the shape/SLM budget does not fit (caller
// keeps the two-kernel path).  `bank` is a full-resident or slot-mapped plane
// of 2*n_ff rows; ids/slot_map/top_k follow moe_u4_gemv_launch.  The caller
// must pass a quantized hidden destination disjoint from the input `xq`.
bool moe_u4_gateup_siluq_launch(sycl::queue & q, const uint8_t * bank, size_t plane_bytes,
                                const int32_t * slot_map, const int32_t * ids, int n_pairs, const int8_t * xq,
                                const uint16_t * asa, const float * xs, int K, int n_ff, int8_t * out_xq,
                                uint16_t * out_asa, float * out_xs, float * out_h, int out_h_stride, int top_k);
// IQ4_XS codebook sibling for moe_cb4_gemv_launch (same contract, cb4 bank).
bool moe_cb4_gateup_siluq_launch(sycl::queue & q, const uint8_t * bank, size_t plane_bytes,
                                 const int32_t * slot_map, const int32_t * ids, int n_pairs, const int8_t * xq,
                                 const uint16_t * asa, const float * xs, int K, int n_ff, int8_t * out_xq,
                                 uint16_t * out_asa, float * out_xs, float * out_h, int out_h_stride, int top_k);
// Native raw GGUF-layout decode gate/up + silu + per-32-group activation
// quantization (moe_raw_gemv.cpp): reads separate raw gate/up planes directly
// (Q4_K 144-byte or IQ4_XS 136-byte superblocks), gtype 12 / 23.  Same output
// contract as moe_u4_gateup_siluq_launch (quantized hidden tile at pair rows,
// optional f32 h).  Non-null `pair` selects the router CSR pair-major grid.
bool moe_raw_gateup_siluq_launch(sycl::queue & q, const uint8_t * gbank, const uint8_t * ubank,
                                 size_t slot_gb, size_t slot_ub, const int32_t * slot_map,
                                 const int32_t * ids, const int32_t * pair, int n_pairs, const int8_t * xq,
                                 const uint16_t * asa, const float * xs, int K, int n_ff, int8_t * out_xq,
                                 uint16_t * out_asa, float * out_xs, float * out_h, int out_h_stride,
                                 int top_k, uint32_t gtype);
// Ordered per-pair MTP-verify sibling of moe_u4_gateup_siluq_launch: identical
// work and arithmetic per pair, but the grid is ordered by the router's CSR pair
// list (pair[q] = original pair id) with the column block outer, so duplicate
// experts' work-groups run adjacent and share the weight block in L2/L1.
bool moe_u4_gateup_siluq_ord_launch(sycl::queue & q, const uint8_t * bank, size_t plane_bytes,
                                    const int32_t * slot_map, const int32_t * ids, const int32_t * pair,
                                    int n_pairs, const int8_t * xq, const uint16_t * asa, const float * xs, int K,
                                    int n_ff, int8_t * out_xq, uint16_t * out_asa, float * out_xs, float * out_h,
                                    int out_h_stride, int top_k, bool cb4);
// down: [p_e, n_ff_exp] x [n_ff_exp, n_embd] per active expert.  Same contract.
bool moe_grp_down_launch(sycl::queue & q, const void * dbank, const int32_t * slot_map, size_t slot_db,
                         const int32_t * off, const int32_t * pair, const int32_t * active, const int32_t * n_active,
                         int n_act_max, int n_expert, int n_pairs, const int8_t * xq, const uint16_t * asa,
                         const float * xs, float * acc, int acc_stride, int n_embd, int n_ff_exp, uint32_t dtype,
                         bool dec, int pair_top_k = 1);
// qwen4exp decode FFN-tail fusion: routed down + weighted top-k reduce + shared
// gate add in one launch.  Bit-identical to moe_grp_down_launch (decode M=1
// case 61, Q5_K/Q6_K), moe_down_q5_1[_sb]_launch (dtype 7) or
// moe_down_q8_0_launch (dtype 8) followed by the reduce tail with n_tok == 1
// and top_k == n_pairs <= 8.  Writes block_out[col] = sum_j wts[j] *
// down(pair j, col) + sigmoid_f(sgate_pre[0]) * shared[col].  Returns false
// (launching nothing) when the geometry, env override or down dialect is out of
// scope, so the caller runs the unfused down + tail.
bool moe_grp_down_tail_launch(sycl::queue & q, const void * dbank, const int32_t * slot_map, size_t slot_db,
                              const int32_t * off, const int32_t * pair, const int32_t * active,
                              const int32_t * n_active, int n_act_max, int n_expert, int n_pairs,
                              const int8_t * xq, const uint16_t * asa, const float * xs, const float * wts,
                              const float * shared, const float * sgate_pre, float * block_out, int n_embd,
                              int n_ff_exp, int top_k, uint32_t dtype, bool q5sb, const int32_t * pos = nullptr);
// The row tile (M) the grouped expert GEMM resolves for this queue and mode,
// from PF_MOE_CFG / PF_MOE_CFG_DOWN / PF_MOE_CFG_DEC and the device profile.
// Diagnostics only: the kernel dispatch itself owns the choice.  A decode's
// "auto" (cfg 0) is reported as its single-token tile (1 row).
int moe_grp_tile_rows(sycl::queue & q, bool down, bool dec);
// Native Q5_1 down: the same grouped [pairs][n_ff_exp] x [n_ff_exp][n_embd]
// contract as the grouped path, but straight off the Q5_1 blocks (24 B per
// 32-value group, no superblock).  The grouped kernel works in 256-value
// superblocks and so declines this dtype/K; this one runs dp4a per 32-value
// group with the +m zero point in the group sum.  `xq`/`asa`/`xs` are the
// pair-row activation tile written by `moe_actq_launch`.
void moe_down_q5_1_launch(sycl::queue & q, const void * dbank, const int32_t * slot_map, size_t slot_db,
                          const int32_t * off, const int32_t * pair, const int32_t * active,
                          const int32_t * n_active, int n_act_max, int n_expert, int n_pairs, const int8_t * xq,
                          const uint16_t * asa, const float * xs, float * acc, int acc_stride, int n_embd,
                          int n_ff_exp);
// The same projection on the byte-neutral 128-value panel repack of the down
// plane (PF_Q4_Q5SB); bit-identical to the Q5_1 kernel above.
void moe_down_q5_1_sb_launch(sycl::queue & q, const void * dbank, const int32_t * slot_map, size_t slot_db,
                             const int32_t * off, const int32_t * pair, const int32_t * active,
                             const int32_t * n_active, int n_act_max, int n_expert, int n_pairs, const int8_t * xq,
                             const uint16_t * asa, const float * xs, float * acc, int acc_stride, int n_embd,
                             int n_ff_exp);
// Native Q8_0 down: 34-byte blocks (f16 d + 32 int8), same contract; the
// signed weights are biased by 128 inside dp4a and the activation group sum
// removes the bias.  Used by the Q4_K/Q8_0-down layers 4, 30, 46 and 47.
void moe_down_q8_0_launch(sycl::queue & q, const void * dbank, const int32_t * slot_map, size_t slot_db,
                          const int32_t * off, const int32_t * pair, const int32_t * active,
                          const int32_t * n_active, int n_act_max, int n_expert, int n_pairs, const int8_t * xq,
                          const uint16_t * asa, const float * xs, float * acc, int acc_stride, int n_embd,
                          int n_ff_exp);
// Q8_0 gate/up routed-expert GEMV straight from the native blocks with the
// `moe_actq_launch` signed int8 activation tile: signed*signed dp4a, per-group
// f16 scales, silu(gate)*up stored at the pair row.  One warp per (active
// expert, output row), 8 lanes per 32-value group.  Used by the qwen4exp MTP
// draft layer (external Q8_0 sidecar), whose experts have no grouped dp4a
// instantiation.
void moe_gate_up_q8_0_launch(sycl::queue & q, const void * gbank, const void * ubank, const int32_t * slot_map,
                             size_t slot_gb, size_t slot_ub, const int32_t * off, const int32_t * pair,
                             const int32_t * active, const int32_t * n_active, int n_act_max, const int8_t * xq,
                             const uint16_t * asa, float * h, int h_stride, int n_embd, int n_ff_exp, int top_k);
// Optional prefill tail form: when `shared` is non-null, overwrite out with
// sum_j wts*acc + g*shared, with g = sigmoid(sgate[t]) (or 1 when sgate is
// null) - one high-occupancy launch replacing reduce + gate_add.
void moe_reduce_launch(sycl::queue & q, const float * acc, const float * wts, int top_k, int n_tok, int n_embd,
                       int acc_stride, float * out, int out_stride, const float * sgate = nullptr,
                       const float * shared = nullptr, int sh_stride = 0);
// MoE epilogue: out[t] += sigmoid(gate . x[t]) * shared[t].  A null `gate`
// skips the factor (a model whose shared expert is ungated).
void moe_gate_add_launch(sycl::queue & q, const void * gate, uint32_t gtype, const float * x, int x_stride, int n_tok,
                         int n_embd, const float * shared, int sh_stride, float * out, int out_stride);

void moe_u4_silu_pair_launch(sycl::queue & q, const float * g, const float * u, int n_pairs, int N, float * h);
// The fused gate+up bank writes [pairs][2N] (columns 0..N-1 gate, N..2N-1 up),
// so one silu kernel produces the FFN input.  `scatter` writes h at the pair
// id (the tiled down path indexes by pair id); the linear form keeps the CSR
// (pair-position) order the int8 down bank consumes.
void moe_u4_silu_fused_launch(sycl::queue & q, const float * gu, int n_rows, int N, float * h, int h_stride);
// Fused silu(gate)*up + per-32-group activation quantization for decode: one
// 32-lane group per (pair, group), writing xq/asa/xs (and h when non-null).
void moe_silu_quant_fused_launch(sycl::queue & q, const float * gu, int n_rows, int N, float * h, int h_stride,
                                 int8_t * xq, uint16_t * asa, float * xs);
void moe_u4_silu_fused_scatter_launch(sycl::queue & q, const float * gu, const int32_t * pair, int n_pairs, int N,
                                      float * h, int h_stride);
// Xe2 int8 DPAS expert gate/up over the fused u4 bank (see moe_dpas.cpp): one
// kernel launch per layer over the host-built tile table + padded silu scatter.
bool moe_dpas_gate_up_layer_launch(sycl::queue & q, const uint8_t * bank_g, size_t gp, const int32_t * active_h,
                                   const int32_t * off_h, int nact_h, const int32_t * pair_dev,
                                   const int8_t * tok_xq, const uint16_t * tok_asa, const float * tok_xs, float * h,
                                   int h_stride, int rows_total, int K, int N, int np, int top_k);
// A770 256-GRF OpenCL-C DPAS grouped-u4 gate/up over the embedded acm-g10
// zebin (moe_dpas_ocl.cpp): loads the module into the SYCL queue's native L0
// context, packs AP/asaT/axT and the per-layer tile table, launches the kernel
// through a SYCL-wrapped kernel, then silu-scatters into h.
bool moe_dpas_ocl_gate_up_layer_launch(sycl::queue & q, const uint8_t * bank_g, size_t gp,
                                       const int32_t * off_dev, int n_expert, const int32_t * pair_dev,
                                       const int8_t * tok_xq, const uint16_t * tok_asa,
                                       const float * tok_xs, float * gu, float * h, int h_stride,
                                       int rows_total, int K, int N, int np, int top_k, bool cb4);
void moe_dpas_ocl_release(sycl::queue & q);
// Raw Q5_K/Q6_K QCL DPAS projection kernels.  Q5_K gate/up reads two raw
// banks (gate then up, N columns each) and silu-scatters into h; down reads
// the raw down bank and writes directly to acc[pair][N] (rows are pair ids,
// top_k=0 input layout).  smap is the layer's expert->slot map (skipped
// experts must fall through to the grouped path).
bool moe_dpas_ocl_gate_up_q5_layer_launch(
        sycl::queue & q, const uint8_t * bank_g, size_t gp, const uint8_t * bank_u, size_t gu_p,
        const int32_t * smap, const int32_t * off_dev, int n_expert, const int32_t * pair_dev,
        const int8_t * tok_xq, const uint16_t * tok_asa, const float * tok_xs, float * gu,
        float * h, int h_stride, int rows_total, int K, int N, int np, int top_k);
// A770 native GGUF-layout routed-expert gate/up DPAS kernels (moe_dpas_raw4_ocl.cl
// embedded zebins): raw 144-byte Q4_K / 136-byte IQ4_XS superblocks are read
// directly with no u4 expansion copy, gate/up are fused and silu*up is written
// at the pair rows (same contract as the fused u4/Q5 paths).
bool moe_dpas_ocl_gate_up_q4_layer_launch(
        sycl::queue & q, const uint8_t * bank_g, size_t gp, const uint8_t * bank_u, size_t gu_p,
        const int32_t * smap, const int32_t * off_dev, int n_expert, const int32_t * pair_dev,
        const int8_t * tok_xq, const uint16_t * tok_asa, const float * tok_xs, float * gu,
        float * h, int h_stride, int rows_total, int K, int N, int np, int top_k);
bool moe_dpas_ocl_gate_up_iq4xs_layer_launch(
        sycl::queue & q, const uint8_t * bank_g, size_t gp, const uint8_t * bank_u, size_t gu_p,
        const int32_t * smap, const int32_t * off_dev, int n_expert, const int32_t * pair_dev,
        const int8_t * tok_xq, const uint16_t * tok_asa, const float * tok_xs, float * gu,
        float * h, int h_stride, int rows_total, int K, int N, int np, int top_k);
bool moe_dpas_ocl_down_q5_layer_launch(
        sycl::queue & q, const uint8_t * bank_d, size_t pd, const int32_t * smap,
        const int32_t * off_dev, int n_expert, const int32_t * pair_dev, const int8_t * tok_xq,
        const uint16_t * tok_asa, const float * tok_xs, float * acc, int out_stride,
        int rows_total, int K, int N, int np, const float * src_f32 = nullptr,
        int src_f32_stride = 0);
bool moe_dpas_ocl_down_q6_layer_launch(
        sycl::queue & q, const uint8_t * bank_d, size_t pd, const int32_t * smap,
        const int32_t * off_dev, int n_expert, const int32_t * pair_dev, const int8_t * tok_xq,
        const uint16_t * tok_asa, const float * tok_xs, float * acc, int out_stride,
        int rows_total, int K, int N, int np, const float * src_f32 = nullptr,
        int src_f32_stride = 0);
bool moe_dpas_ocl_down_i8_layer_launch(
        sycl::queue & q, const uint8_t * bank_d, size_t pd, const int32_t * off_dev,
        int n_expert, const int32_t * pair_dev, const int8_t * tok_xq, const uint16_t * tok_asa,
        const float * tok_xs, float * acc, int out_stride, int rows_total, int K, int N,
        int np, const float * src_f32 = nullptr, int src_f32_stride = 0);
bool moe_dpas_ocl_down_u4_layer_launch(
        sycl::queue & q, const uint8_t * bank_d, size_t pd, const int32_t * off_dev,
        int n_expert, const int32_t * pair_dev, const int8_t * tok_xq, const uint16_t * tok_asa,
        const float * tok_xs, float * acc, int out_stride, int rows_total, int K, int N,
        int np, const float * src_f32 = nullptr, int src_f32_stride = 0);
bool moe_dpas_gate_up_cb4_layer_launch(sycl::queue & q, const uint8_t * bank_g, size_t gp,
                                       const int32_t * active_h, const int32_t * off_h, int nact_h,
                                       const int32_t * pair_dev, const int8_t * tok_xq,
                                       const uint16_t * tok_asa, const float * tok_xs, float * h, int h_stride,
                                       int rows_total, int K, int N, int np, int top_k);
// Xe2 fp16 DPAS routed down for Q6_K banks: per-16-value scale grain matches
// the DPAS K=16, so the 210-byte superblocks are dequantized in registers and
// the scale applies to each 16-wide dot.  Same CSR/slot_map contract as the
// tiled down; output rows are the pair ids (out[pid][N]).
bool moe_dpas_down_q6_layer_launch(sycl::queue & q, const void * bank_d, size_t slot_stride,
                                   const int32_t * slot_map, const int32_t * off, const int32_t * pair,
                                   const int32_t * active, const int32_t * n_active, int n_act_max,
                                   const int8_t * xq, const uint16_t * asa, float * out, int out_stride,
                                   int K, int N, int n_pairs);
// Xe2 fp16 DPAS routed down for Q5_K banks: one 32-value group is two K=16
// DPAS calls accumulated into one fp32 dot, with the epilogue applying the
// group's (d*sc, dmin*mi) and the activation group sum.
bool moe_dpas_down_q5_layer_launch(sycl::queue & q, const void * bank_d, size_t slot_stride,
                                   const int32_t * slot_map, const int32_t * off, const int32_t * pair,
                                   const int32_t * active, const int32_t * n_active, int n_act_max,
                                   const int8_t * xq, const uint16_t * asa, float * out, int out_stride,
                                   int K, int N, int n_pairs);
// Fused f32-source siblings of the Q5_K/Q6_K N8 DPAS down kernels: quantize
// the f32 hidden tile (pair rows, moe_actq_fast8 bit-identical arithmetic) into
// the CSR int8 activation tile with transposed scales/xsum in the same launch.
bool moe_dpas_down_q6_f32_layer_launch(sycl::queue & q, const void * bank_d, size_t slot_stride,
                                       const int32_t * slot_map, const int32_t * off,
                                       const int32_t * pair, const int32_t * active,
                                       const int32_t * n_active, int n_act_max, const float * src_h,
                                       int h_stride, float * out, int out_stride, int K, int N,
                                       int n_pairs);
bool moe_dpas_down_q5_f32_layer_launch(sycl::queue & q, const void * bank_d, size_t slot_stride,
                                       const int32_t * slot_map, const int32_t * off,
                                       const int32_t * pair, const int32_t * active,
                                       const int32_t * n_active, int n_act_max, const float * src_h,
                                       int h_stride, float * out, int out_stride, int K, int N,
                                       int n_pairs);
// Xe2 fp16 DPAS gate/up for Q5_K raw banks (separate gate/up planes, slot-map
// addressed): gate into a temp, up into h, then silu(gate)*up in place.
bool moe_dpas_gate_up_q5_layer_launch(sycl::queue & q, const void * bank_g, size_t stride_g,
                                      const void * bank_u, size_t stride_u, const int32_t * slot_map,
                                      const int32_t * off, const int32_t * pair, const int32_t * active,
                                      const int32_t * n_active, int n_act_max, const int8_t * xq,
                                      const uint16_t * asa, float * h, int h_stride, int K, int N,
                                      int n_pairs, int top_k);
// Xe2 int8 DPAS gate/up for raw Q4_K banks: the 144-byte superblocks are read
// directly (no u4 repack, so a raw bank keeps its fastest decode path), the
// two 32-value groups of each qs chunk share one load, and each pair goes
// through one int8 DPAS K=32; gate into a temp, up into h, silu(gate)*up.
bool moe_dpas_gate_up_q4_layer_launch(sycl::queue & q, const void * bank_g, size_t stride_g,
                                      const void * bank_u, size_t stride_u, const int32_t * slot_map,
                                      const int32_t * off, const int32_t * pair, const int32_t * active,
                                      const int32_t * n_active, int n_act_max, const int8_t * xq,
                                      const uint16_t * asa, float * h, int h_stride, int K, int N,
                                      int n_pairs, int top_k);
// Xe2 int8 DPAS gate/up for raw IQ4_XS banks: 136-byte blocks, signed codebook
// expanded through the LUT in registers into int8 DPAS B tiles; per-32 scale
// d*(ls-32) and the activation scale apply in the epilogue.
bool moe_dpas_gate_up_iq4xs_layer_launch(sycl::queue & q, const void * bank_g, size_t stride_g,
                                         const void * bank_u, size_t stride_u, const int32_t * slot_map,
                                         const int32_t * off, const int32_t * pair, const int32_t * active,
                                         const int32_t * n_active, int n_act_max, const int8_t * xq,
                                         const uint16_t * asa, float * h, int h_stride, int K, int N,
                                         int n_pairs, int top_k);
// Free the DPAS launcher's per-queue scratch (tile tables, CSR activation stage,
// padded gate/up and expansion buffers) owned by moe_dpas.cpp.  Idempotent and
// safe when the queue has no scratch; call before the queue is destroyed.
void moe_dpas_release(sycl::queue & q);
// The banked prefill's weighted reduction: d_moe_acc is in CSR order, so the
// pair -> token mapping is the inverse-scatter position map.
void moe_reduce_csr_launch(sycl::queue & q, const float * acc, const float * wts, const int32_t * pos, int top_k,
                           int n_tok, int n_embd, int acc_stride, float * out, int out_stride);

// CSR-order activation staging for the oneDNN expert GEMMs.  The token-row
// quantizer writes xq/asa/xs (act_quant_grp_run), and the expert bank's GEMMs
// need the *pair* rows contiguously - one copy for the whole layer instead of
// one gather per (expert, tile), so each expert's slice can be bound to a
// oneDNN memory object with no kernel at all.  corr is the f16 xs*asa plane the
// u4/int8 offset correction consumes.
void moe_csr_gather_i8_launch(sycl::queue & q, const int8_t * xq, const uint16_t * asa, const float * xs,
                              const int32_t * pair, int n_pairs, int top_k, int K, int8_t * tq,
                              uint16_t * tasa, float * txs, uint16_t * tcorr);
// The same correction plane for an activation that is already in pair order
// (the down projection: moe_actq_launch quantizes d_moe_h row by row).
void moe_csr_corr_launch(sycl::queue & q, const uint16_t * asa, const float * xs, uint16_t * corr, int n_rows, int ng);
// The routed down projection's offset term, added once over the whole layer:
// acc[p][n] += sum_g off_e[g][n] * xs[p][g].  One workgroup per (expert, 256
// column block) walks that expert's CSR pairs, so the per-32 off plane is read
// coalesced and the pair's 16 xs values are register/L1 resident.  This
// replaces a oneDNN correction matmul per expert.
void moe_down_corr_add_launch(sycl::queue & q, const uint8_t * bank, size_t plane_bytes, int K, int N,
                              const int32_t * off, const int32_t * active, const int32_t * n_active, int n_act_max,
                              const uint16_t * asa, const float * xs, float * acc, int acc_stride);

// ---------------------------------------------------------------------------
// Inkling-2-Mini model-owned forward (arch/inkling2/forward_gpu.cpp).
struct ink_nvfp4_seg {
    const void * w;   // [N][K] NVFP4 or Q8_0 planes (one expert)
    const float * x;  // [n_tok][x_stride]
    float * out;      // [n_tok][out_stride]
    float alpha;      // per-expert F32 level (and the routing weight for down)
};

void ink_q8_0_gemv_launch(sycl::queue & q, const ink_nvfp4_seg * segs, int n_segs, int K, int N, int n_tok,
                          int x_stride, int out_stride);
void ink_f32_gemv_launch(sycl::queue & q, const float * w, const float * x, float * out, int K, int N, int n_tok,
                         int x_stride, int out_stride);
void ink_nvfp4_moe_launch(sycl::queue & q, const void * base, size_t plane_bytes, const int32_t * ids,
                          const float * scales, const float * wmul, const float * x, float * out, int K, int N,
                          int topk, int x_stride, int out_stride);
void ink_situ_batch_launch(sycl::queue & q, const float * gu, float * h, int n, int ff, float beta, float lb,
                           const float * slot_scale = nullptr);


void ink_reduce_topk_launch(sycl::queue & q, const float * down, float * acc, int topk, int n);
void ink_ctrl_fused_launch(sycl::queue & q, const float * cur0, const float * cur1, const float * cur2,
                           const float * cur3, const float * msg, const float * d0, const float * d1,
                           const float * d2, const float * d3, const float * gn0, const float * gn1,
                           const float * gn2, const float * gn3, const float * fg0, const float * fg1,
                           const float * fg2, const float * fg3, float * out, int T, int E, int R, int c0, int nc);
void ink_ctrl_batch_gate_launch(sycl::queue & q, const float * cur0, const float * cur1, const float * cur2,
                                const float * cur3, const float * msg, float * gate, int T, int E, int c0, int nc);
void ink_ctrl_batch_down_launch(sycl::queue & q, const float * gate, const float * d0, const float * d1,
                                const float * d2, const float * d3, float * g4, int T, int E, int R, int c0, int nc);
void ink_ctrl_batch_apply_launch(sycl::queue & q, const float * cur0, const float * cur1, const float * cur2,
                                 const float * cur3, const float * msg, const float * g4,
                                 const float * gn0, const float * gn1, const float * gn2, const float * gn3,
                                 const float * fg0, const float * fg1, const float * fg2, const float * fg3,
                                 float * out, int T, int E, int R, int c0, int nc);
void ink_pair_scales_launch(sycl::queue & q, const int32_t * ids, const float * gscales, const float * dscales,
                            const float * wts, float * gpair, float * dpair, int n_pairs);
void ink_csr_pair_scales_launch(sycl::queue & q, const int32_t * off, const int32_t * pair, const float * gscales,
                                const float * dscales, const float * wts, float * gpair, float * dpair, int n_expert,
                                int n_pairs);
void ink_reduce_pair_launch(sycl::queue & q, const float * down, const float * dpair, int topk, int n_tok, int n_embd,
                            float * acc);
void ink_csr_prep_launch(sycl::queue & q, const int32_t * pair, const float * wts, int32_t * tok, float * w,
                         int32_t * id, int topk, int n);
void ink_router_launch(sycl::queue & q, const float * logits, const float * bias, int32_t * ids, float * wts,
                       int n_tok, int n_exp, int topk, float scale, float eps);

void ink_clip_launch(sycl::queue & q, float * qbuf, float * kbuf, float * rbuf, float * vbuf, const float * qclip,
                     const float * relclip, const float * tau, int n_tok, int n_head, int n_kv, int hd, int n_rel,
                     float qk_clip, float rel_clip, float veps);
void ink_conv_launch(sycl::queue & q, const float * x, const float * w, const float * dynamic, float * state,
                     float * out, int n_tok, int C, int conv_ch, int k, int n_valid = 1 << 30);
void ink_kv_store_launch(sycl::queue & q, const float * k, const float * v, sycl::half * ks, sycl::half * vs, int cap,
                         int pos0, int n_tok, int kv_dim, int n_valid = 1 << 30);
void ink_img_scatter_launch(sycl::queue & q, float * x, const float * img, const int32_t * img_row, int n_tok,
                            int embd);
bool ink_attn_xmx_launch(sycl::queue & q, const float * qbuf, const sycl::half * kring, const sycl::half * vring,
                         const float * rel, const float * rel_bias, const float * sinks, float * out, int T,
                         int n_head, int n_kv, int hd, int n_rel, int extent, int window, int full, int cap,
                         int pos0, int n_valid, int max_keys, int8_t * q8, float * qs, int8_t * k8, int8_t * v8,
                         float * ks, float * vs, int32_t * qk, uint8_t * p8, float * ps, float * sc, int32_t * pv);
void ink_attn_launch(sycl::queue & q, const float * qbuf, const sycl::half * ks, const sycl::half * vs, const float * rbuf,
                     const float * rel_bias, const float * sinks, float * out, int n_tok, int n_head, int n_kv,
                     int hd, int n_rel, int extent, int window, int full, int cap, int pos0);
// Batched decode: n_rows independent sequences, one token each, each with its
// own absolute position and its own KV-ring slot.  `ks`/`vs` are the whole
// multi-slot ring ([slot][cap][kv_dim]) and row r's slice starts at
// row_slot[r]*kv_stride (== cap*kv_dim) elements.  Same math as ink_attn_launch
// per row; the row loop is device-side so one launch covers the batch.
void ink_attn_batch_launch(sycl::queue & q, const float * qbuf, const sycl::half * ks, const sycl::half * vs,
                           const float * rbuf, const float * rel_bias, const float * sinks, float * out, int n_rows,
                           const int32_t * row_pos, const int32_t * row_slot, int64_t kv_stride, int n_head,
                           int n_kv, int hd, int n_rel, int extent, int window, int full, int cap);
// Batched KV store: row r writes its single token at cell row_pos[r]%cap of its
// own slot slice.  k/v are [n_rows][kv_dim].
void ink_kv_store_batch_launch(sycl::queue & q, const float * k, const float * v, sycl::half * ks, sycl::half * vs,
                               int cap, const int32_t * row_pos, const int32_t * row_slot, int64_t kv_stride,
                               int n_rows, int kv_dim);
void ink_mix_row_launch(sycl::queue & q, const float * blocks, int n_blocks, const float * cur, const float * query,
                        float * out, int t, int embd, int n_tok);
void ink_mix_launch(sycl::queue & q, const float * blocks, int n_blocks, const float * cur, const float * query,
                    float * out, int n_tok, int embd, int nq);
void ink_concat_norm_launch(sycl::queue & q, const float * cur, const float * msg, float * gate, int n_tok, int embd);
void ink_control_apply_launch(sycl::queue & q, const float * cur, const float * msg, const float * gain,
                              const float * forget, float * out, int n_tok, int embd);
void ink_ew_launch(sycl::queue & q, int op, const float * a, const float * b, float * out, int n, float alpha);
} // namespace si
