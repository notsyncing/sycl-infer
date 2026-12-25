#pragma once
// Raw fp32 GEMV over ggml MXFP4 (type 39, 32 values / 17-byte block):
//
//   y[m][n] = dot(dequant(w[expert][n][0..K]), x[m][0..K])
//
// The weight row is read directly from its 17-byte blocks: one E8M0 scale and
// 16 packed E2M1 nibbles (low nibble = element j, high nibble = element j+16).
// A 32-lane sub-group owns one output row and lane l consumes value l of every
// 32-value block, so the activation loads are coalesced and the two nibble
// groups are read as one byte per lane.  The batch dimension reuses each weight
// block across all M rows (1..8).  This is the format DeepSeek-V4.1-Flash 1214's
// routed down projections use for seven layers; the generic fp32 dequant GEMV
// would otherwise misread type 39 as F32 and produce silent garbage.
#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp> // IWYU pragma: keep

namespace si {

constexpr int kDs41Mxfp4QK = 32;
constexpr int kDs41Mxfp4BlockBytes = 17;

inline constexpr size_t ds41_mxfp4_block_bytes(uint32_t type) {
    return type == 39 ? (size_t)kDs41Mxfp4BlockBytes : 0;
}

void ds41_mxfp4_gemv_launch(sycl::queue & q, const void * w_row_base, int K, int N_out,
                            int expert, size_t plane_bytes, const float * d_x, float * d_y,
                            int M = 1, int x_stride = 0, int y_stride = 0);

} // namespace si
