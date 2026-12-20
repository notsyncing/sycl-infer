#pragma once
// ---------------------------------------------------------------------------
// Compute backend abstraction (shared by the two backends).
//
// The engine's forward pass is written against this interface; the GPU backend
// (src/backend/gpu/) forwards to the SYCL kernel library
// (src/backend/gpu/kernels/) and the host CPU backend (src/backend/cpu/) calls
// the intrinsic kernel library (src/backend/cpu/kernels/).  The launch
// signatures mirror kernels.h so the GPU backend is a thin forwarding layer and
// the CPU backend only has to convert the shared PODs (`step_info`,
// `gemv_seg`) into their SYCL-free mirrors.
//
// Backends are single-device: one backend owns one queue/device (or the host
// CPU).  Multi-device execution composes several backends, one per layer
// partition (see engine::layer_dev_).
// ---------------------------------------------------------------------------
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>

#include <sycl/sycl.hpp> // IWYU pragma: keep

#include "kernels.h"
#include "kv_type.h"

namespace si {

enum class device_kind : int { gpu = 0, cpu = 1 };

struct compute_backend {
    virtual ~compute_backend() = default;
    virtual const char * name() const = 0;
    virtual bool is_cpu() const = 0;
    virtual device_kind kind() const = 0;

    // ---- kernels (mirror src/backend/gpu/kernels/kernels.h) ----
    virtual void rmsnorm(const float * x, const float * w, float * out, int n_rows, int n, float eps) = 0;
    virtual void copy_row(const float * src, float * dst, const step_info * info, int n, int row) = 0;
    virtual void embed(const void * table, uint32_t type, const step_info * info, float * out, int n_embd,
                       size_t row_bytes, int max_rows = 0) = 0;
    // MTP (NextN) draft head input preparation, see kernels.h
    // MTP: copy the post-output-norm hidden rows into the draft head's buffer
    virtual void mtp_capture(const float * src, float * dst, int n_rows, int n) = 0;
    // [M][n] logits -> per-row argmax (indices on device; the MTP accept test)
    virtual void mtp_argmax(const float * logits, int n, int32_t * out_idx, float * out_val, int M) = 0;
    virtual void mtp_concat(const void * table, uint32_t type, size_t row_bytes, const float * enorm,
                            const float * hnorm, const float * h, const float * h_prev, const step_info * info,
                            float * out, int n_embd, float eps, const int32_t * tok_dev) = 0;
    // Candidate-restricted LM head for the MTP draft (kernels.h): the draft needs
    // one token per step, so the head is evaluated only on a candidate set taken
    // from a distribution the target just produced instead of all n_vocab rows.
    virtual void mtp_cand(const float * logits, int n, const int32_t * am_idx, const float * am_val, float margin,
                          int32_t * ids, int cap) = 0;
    virtual void mtp_gather(const int32_t * ids, int cap, const int8_t * w8, const uint16_t * wsc, const int8_t * xq,
                            const uint16_t * asa, const float * xs, int K, int N, float * vals) = 0;
    virtual void mtp_gather_argmax(const float * vals, const int32_t * ids, int cap, int32_t * out_id,
                                   float * out_val) = 0;
    virtual void gemv_group(uint32_t type, const gemv_seg * segs, int n_segs, int total_rows, int TB, int nsb,
                            int n_tok_blocks) = 0;
    // qwen4exp decode: one launch for a group mixing Q8_0 and F32 segments, each
    // row on its own type's kernel (see gemv.cpp).  GPU only; the caller falls
    // back to per-type launches for a CPU partition.
    virtual void gemv_mix_q8_f32(const gemv_seg * segs, int n_segs, int n8, int n0, int wg_warps, int wpr0,
                                 bool force_scalar) {
        (void)segs;
        (void)n_segs;
        (void)n8;
        (void)n0;
        (void)wg_warps;
        (void)wpr0;
        (void)force_scalar;
        throw std::runtime_error("gemv_mix_q8_f32: GPU only");
    }
    virtual void qk_norm_rope(float * qbuf, float * kbuf, float * vbuf, const float * q_norm, const float * k_norm,
                              void * kpool, void * vpool, const int32_t * tables, const step_info * info, int n_head,
                              int n_head_kv, int head_dim, int n_rot, float rope_base, const float * rope_freqs,
                              float rope_mscale, float eps, int max_blocks, int n_rows, int n_real,
                              const void * kscales, const void * vscales, const float * q_bias = nullptr,
                              const float * k_bias = nullptr, const float * v_bias = nullptr, int qgate = 2) = 0;
    virtual void attn(const float * qbuf, const float * gate, const void * kpool, const void * vpool, float * partials,
                      const int32_t * tables, int n_head, int n_head_kv, int head_dim, int n_splits,
                      const step_info * info, float scale, int max_blocks, int n_rows, int n_real, float * out,
                      int group, const void * kscales, const void * vscales,
                      const step_info * info_host = nullptr) = 0;
    virtual void attn_combine(const float * partials, const float * gate, float * out, const step_info * info,
                              int n_head, int head_dim, int n_splits, int n_rows, int n_real) = 0;
    virtual void conv_l2(const float * qkv_raw, float * conv_state, const float * conv_w, float * conv_out,
                         const step_info * info, int conv_dim, int kernel_size, int head_k_dim, int n_k_heads,
                         float eps, int n_rows, int n_real, int row0, int tpb_arg, bool cross_row) = 0;
    virtual void conv_state_update(const float * qkv_raw, float * conv_state, const step_info * info, int conv_dim,
                                   int kernel_size, int n_rows, int row0, int tpb_arg, int nreal_arg,
                                   bool last_row_only, pc_snap snap) = 0;
    virtual void gdn(const float * conv_out, const float * alpha, const float * dt_bias, const float * ssm_a,
                     const float * beta, float * state, float * attn_out, const step_info * info, int head_dim,
                     int n_k_heads, int n_heads, int conv_dim, float scale, int n_slots, int n_rows, int row0,
                     int tpb_arg, int nreal_arg, pc_snap snap) = 0;
    virtual void gated_norm(const float * attn, const float * z, const float * weight, float * out,
                            const step_info * info, int n_heads, int head_dim, float eps, int n_rows, int n_real,
                            int row0, bool sigmoid_gate = false) = 0;

    // ---- SIn int8 (DP4A) path ----
    virtual void xq(const float * x, const float * up, int x_stride, int up_stride, int8_t * x8, sycl::float2 * xmeta,
                    int32_t * xsumq, const step_info * info, int TB, int K) = 0;
    virtual void dp4a_gemv(const w8t & w, const int8_t * x8, const sycl::float2 * xmeta, const int32_t * xsumq,
                           float * out, const float * residual, float alpha) = 0;
    virtual void dp4a_gemm(const w8t & w, const int8_t * x8, const sycl::float2 * xmeta, const int32_t * xsumq,
                           float * out, int out_stride, const float * residual, float alpha, int TB) = 0;
    // CPU integer path: the integer dot is computed straight from the GGUF
    // blocks referenced by `s.w` (activated into x8 by xq); the GPU does not
    // set s.i8 and may fall back to the fp32 segments.
    virtual void i8_gemv(const gemv_seg & s) = 0;
    virtual void i8_gemm(const gemv_seg & s, int TB) = 0;
    // XMX decode: single-token GEMV over the segment's row-major int8 weight
    // (s.wi8/s.wsc), using the activation row `xq` (K values) and a device
    // pointer to its scale.
    virtual void i8_row_gemv(const gemv_seg & s, const int8_t * xq, const float * sx) = 0;
    // decode: all segments of a call in one launch (shared activation row)
    virtual void i8_row_gemv_multi(const gemv_seg * segs, int n_segs, int total_rows, const int8_t * xq,
                                   const float * sx, const int32_t * xsum) = 0;

    virtual void synchronize() = 0;
};

std::unique_ptr<compute_backend> make_gpu_backend(sycl::queue & q);
// The CPU backend takes a waiter rather than a queue: cpu_backend.cpp is compiled
// with -fno-sycl (see SI_CPU_SOURCES) so it cannot hold a sycl::queue at all, which
// is why its synchronize() used to be an empty override - and that made every
// engine::sync_all() call site a silent no-op on the CPU path.  `sync` must block
// until the work submitted to that backend's queue has completed.
std::unique_ptr<compute_backend> make_cpu_backend(std::function<void()> sync = nullptr);

inline const char * device_kind_name(device_kind k) {
    return k == device_kind::cpu ? "cpu" : "gpu";
}

} // namespace si
