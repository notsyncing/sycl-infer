#pragma once
// DeepSeek-V4.1-Flash's batched dense-prefill helpers.
//
// PF_DS41_BATCH_PF selects the chunk size (default 128, 8/16/32/64/128; 0 restores
// the legacy per-token loop).  Only dense linears are batched; RoPE/window/
// compressor/indexer/MLA, routed experts, Engram's cached gather and the head
// stay per token (the head runs once per prompt).  The router, selector and
// candidate blocks are device-side.
//
// The dense store's oneDNN instance is the SAME decode instance, widened from
// cap_M=2 to cap_M=8 when the knob is on: 8 is nat_gemm's batched M window, and
// it keeps the instance decode-only (no K*N expansion scratch, in particular
// the head's 662 MB).  Larger chunks are issued as 8-row sub-batches, so no
// second weight copy and no extra VRAM are needed.
#include <cstdint>

#include <sycl/sycl.hpp> // IWYU pragma: keep

#include "dnnl_gemm.h"
#include "kernels.h"

namespace si {

// The sub-batch M used by both the store's cap_M and the row GEMM.
constexpr int kDs41BatchGemvM = 128;

// PF_DS41_BATCH_PF, validated: 0 (off), 8, 16, 32, 64 or 128 (default).
int ds41_batch_pf_m();

// out[m][out_stride + n] = alpha * W[n][k]*x[m][x_stride + k] + residual[m][n].
// `D` may be null (raw fp32-dequant GEMV fallback); `dseg` is one device-side
// gemv_seg the caller owns.  Tries the oneDNN store in 8-row sub-batches, then
// falls back to one TB=1 gemv_group_launch per row for any store/shape it
// cannot serve.
void ds41_gemv_rows(sycl::queue & q, dnnl_gemm * D, gemv_seg * dseg, const void * w, uint32_t type, int K, int N,
                    const float * x, int x_stride, float * out, int out_stride, int M,
                    const float * residual = nullptr, float alpha = 1.f);

} // namespace si
