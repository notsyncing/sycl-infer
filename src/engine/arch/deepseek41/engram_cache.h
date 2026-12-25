// DeepSeek-V4.1-Flash Engram table cache.
//
// The Engram table is a 126 GiB Q5_K shard (768M rows x 256 values in the 1214
// release) and only a small Zipf-hot subset is touched.  Keeping it on the
// mmap alone makes every token's 24-row gather a synchronous major fault (and
// a fault holds mmap_lock, so parallel gathers collapse to serial SSD latency).
// This cache is the same idea as qwen4exp's PLE RAM tier:
//   * a direct-mapped host RAM table of dequantized f32 rows (tag + row);
//   * misses read one row through pread on the owning GGUF shard (no mmap
//     page-table path), then dequantize with the shared quant code;
//   * the gather is split into a read-only hit pass, a parallel miss/dequant
//     pass, and a serial cache install, so concurrent readers never race on a
//     slot.
// The table is never mutated; prefix-cache snapshots serialize only the
// per-sequence token history, not this process-wide cache.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "model.h"

namespace si {

struct ds41_engram_cache {
    void init(const model & m, const wt & table, int head_dim, size_t ram_mb, int nthreads = 16);
    void release();

    bool ready() const { return table_ && head_dim_ > 0 && row_floats_ > 0; }
    size_t capacity_rows() const { return cap_; }
    size_t hits() const { return hits_; }
    size_t misses() const { return misses_; }

    // Gather `n_rows` global table rows into `out[n_rows][head_dim]` (f32).
    // `rows` values are absolute row ids in the Engram table.
    void gather(const int32_t * rows, int n_rows, float * out);
    // Ask the kernel to read ahead a set of table rows (posix_fadvise
    // WILLNEED) so the synchronous gather finds miss pages in page cache.
    // Cache hits cost nothing; a cache without a pread fd is a no-op.
    void prefetch(const int32_t * rows, int n_rows);

private:
    const wt * table_ = nullptr;
    const void * base_ = nullptr;
    uint32_t type_ = 0;
    int head_dim_ = 0;
    int K_ = 0;
    size_t row_bytes_ = 0;
    int fd_ = -1;
    off_t file_base_ = 0;
    size_t cap_ = 0;
    size_t row_floats_ = 0;
    int nthreads_ = 1;
    bool dontneed_ = true;
    bool locked_ = false;
    std::vector<int64_t> tag_;
    std::vector<float> row_;
    size_t hits_ = 0;
    size_t misses_ = 0;
};

} // namespace si
