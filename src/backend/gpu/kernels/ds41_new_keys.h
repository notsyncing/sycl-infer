// Tracked declarations for the new DeepSeek-V4.1-Flash prefill/cache kernels
// (packed FP4 cache + large-context candidate blocks).  Kept in a narrow header
// so ci/check_kernel_coverage.py scans these launchers without pulling in the
// older ds41 kernel declarations that predate the map.
#pragma once

#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp> // IWYU pragma: keep

namespace si {

// Compressed-cache row packing: E2M1 nibbles + bf16 block scales.
// Layout: [K/2 bytes packed][nblocks x 2-byte bf16 scale].
size_t ds41_fp4_row_bytes(int K, int block);
void ds41_fp4_pack_row_launch(sycl::queue & q, const float * v, int K, int block, bool e4m3_scale,
                              uint8_t * row);
void ds41_gather_fp4_launch(sycl::queue & q, const uint8_t * packed, size_t row_bytes, int K, int block,
                            const int32_t * sel, int n_sel, float * out);
void ds41_indexer_score_fp4_launch(sycl::queue & q, const float * qi, const uint8_t * ik,
                                   size_t row_bytes, int hdim, int block, const float * w, float * score,
                                   int n_rows, int n_head, float wscale = 1.f);

// Large-context candidate blocks (>16384 blocks: global bmax + radix select).
void ds41_cand_blocks_big_launch(sycl::queue & q, const float * score, int n_vis, int block,
                                 int topk_blocks, float * bmax, int32_t * ids, uint8_t * keep, int * nb);

} // namespace si
