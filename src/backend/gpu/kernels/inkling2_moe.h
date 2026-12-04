#pragma once
// Grouped (CSR) routed-expert GEMM/GEMV kernels for Inkling-2-Mini.
//
// The Inkling-2-Mini forward used to process one token at a time and read each
// selected expert's plane once per token.  For batched prefill the engine
// groups the routed pairs by expert (CSR: `off[n_expert+1]` gives each expert's
// contiguous slot range) so every expert plane is streamed once per chunk.
//
// Pair convention used by these kernels:
//   * `pair[slot]` is the row index into `x` (the token the slot belongs to),
//   * `pos[pair_id]` is the CSR slot of that pair, and
//   * `wts[pair_id]` is the router weight in pair-id order.
// The gate/up kernels therefore read x once per slot and write `gu` in CSR slot
// order; the down kernels consume the CSR-ordered intermediate and fold the
// routing weight in.
//
// Kept separate from kernels.h so the Inkling-2 forward can be brought up
// without touching the shared kernel declaration list.
#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

namespace si {

// Fused gate/up expert GEMM over CSR groups.  Expert e's plane is
// `base + e*plane_bytes` and holds N rows of K ggml NVFP4 (type 40) values;
// rows [0, N/2) are gate, [N/2, N) are up.  One 32-lane sub-group owns one
// (expert, row) and reads that row's blocks once, then walks the expert's CSR
// slots.  `scales` is the per-expert F32 level (nullptr = 1); `x` is indexed by
// `pair[slot]` with `x_stride` floats between rows.
void ink_nvfp4_csr_gate_up_launch(sycl::queue & q, const void * base, size_t plane_bytes, const int32_t * off,
                                  const int32_t * pair, const float * scales, const float * x, float * gu, int K,
                                  int N, int n_pairs, int x_stride, int n_expert);

// Same shape as the NVFP4 gate/up entry point for ggml Q5_K (type 13) planes.
// The Q5_K block already carries its own scale/min, so `scales` is ignored
// (alpha 1).
void ink_q5k_csr_gate_up_launch(sycl::queue & q, const void * base, size_t plane_bytes, const int32_t * off,
                                const int32_t * pair, const float * scales, const float * x, float * gu, int K,
                                int N, int n_pairs, int x_stride, int n_expert);

// Down-projection expert GEMM over CSR groups.  `h[slot][K]` is the CSR-ordered
// FFN intermediate; the output is `down[slot][N]`.  `alpha` is
// `(scales ? scales[e] : 1) * wts[pos[slot]]`.
void ink_nvfp4_csr_down_launch(sycl::queue & q, const void * base, size_t plane_bytes, const int32_t * off,
                               const int32_t * pair, const int32_t * pos, const float * scales, const float * wts,
                               const float * h, float * down, int K, int N, int n_pairs, int x_stride, int n_expert);

// Same shape as the NVFP4 down entry point for ggml Q8_0 (type 8) planes.
// Q8_0 carries its own scale, so `scales` is ignored; alpha is
// `wts[pos[slot]]`.
void ink_q8_csr_down_launch(sycl::queue & q, const void * base, size_t plane_bytes, const int32_t * off,
                            const int32_t * pair, const int32_t * pos, const float * scales, const float * wts,
                            const float * h, float * down, int K, int N, int n_pairs, int x_stride, int n_expert);

// Unweighted CSR reduction: `acc[t*E+d] = sum_j down[pos[t*topk+j]*E+d]`.  The
// routing weight is already folded into `down` by the down kernels.  One
// work-item per output element.
void ink_reduce_csr_launch(sycl::queue & q, const float * down, const int32_t * pos, int topk, int n_tok, int n_embd,
                           float * acc, const float * slot_scale = nullptr);

} // namespace si
