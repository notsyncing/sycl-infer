// DeepSeek-V4.1-Flash Engram table cache.
//
// The Engram table is a 126 GiB Q5_K shard (768M rows x 256 values in the 1214
// release) and only a small Zipf-hot subset is touched.  Keeping it on the
// mmap alone makes every token's 24-row gather a synchronous major fault (and
// a fault holds mmap_lock, so parallel gathers collapse to serial SSD latency).
// This cache is the same idea as qwen4exp's PLE RAM tier:
//   * a direct-mapped host RAM table of dequantized f32 rows (tag + row);
//   * misses are read in one asynchronous batched io_uring submission through
//     an aligned O_DIRECT window on the owning GGUF shard (registered fixed
//     buffers when the kernel allows), then dequantized with the shared quant
//     code; pread/mmap is the clean fallback when io_uring or O_DIRECT is not
//     available;
//   * the gather is split into a read-only hit pass, a batched miss/dequant
//     pass, and a serial cache install after every row is ready, so concurrent
//     readers never race on a slot.
// The table is never mutated; prefix-cache snapshots serialize only the
// per-sequence token history, not this process-wide cache.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <vector>

#include "model.h"

namespace si {

struct ds41_engram_uring;

// One O_DIRECT aligned read window covering a row at `row_off`.
struct ds41_engram_window {
    off_t offset = 0;   // aligned file offset
    size_t length = 0;  // aligned read length (multiple of align)
    size_t delta = 0;   // row starts at window+delta (delta < align)
};

struct ds41_engram_options {
    bool pread = true;
    bool prefetch = false;
    bool dontneed = true;
    bool mlock = false;
    bool iouring = true;
    bool direct = true;
    int threads = 16;
    int uring_depth = 128;
};

struct ds41_engram_cache {
    ds41_engram_cache();
    ~ds41_engram_cache();
    ds41_engram_cache(const ds41_engram_cache &) = delete;
    ds41_engram_cache & operator=(const ds41_engram_cache &) = delete;

    void init(const model & m, const wt & table, int head_dim, size_t ram_mb, int nthreads = 16);
    void release();

    // Model profile default (32768 MiB for ds41) + PF_DS41_ENGRAM_MB override.
    // A negative or unparsable override leaves the profile default in place.
    static size_t resolve_ram_mb(size_t profile_default_mb);
    static ds41_engram_options options_from_env(int nthreads_default = 16);
    // O_DIRECT memory/offset alignment derived from st_blksize: a power of two
    // no smaller than 4096 (a 176-byte Q5_K row needs a whole sector window).
    static size_t align_for_block_size(size_t blksize);
    static ds41_engram_window direct_window(off_t row_off, size_t row_bytes, size_t align);

    bool ready() const { return table_ && head_dim_ > 0 && row_floats_ > 0; }
    bool uring_ready() const { return uring_ok_.load(std::memory_order_acquire) && uring_ != nullptr; }
    bool direct_ready() const { return direct_fd_ >= 0; }
    bool fixed_buffers() const;
    const char * io_mode() const;
    size_t capacity_rows() const { return cap_; }
    size_t hits() const { return hits_.load(std::memory_order_relaxed); }
    size_t misses() const { return misses_.load(std::memory_order_relaxed); }

    // Gather `n_rows` global table rows into `out[n_rows][head_dim]` (f32).
    // `rows` values are absolute row ids in the Engram table.
    void gather(const int32_t * rows, int n_rows, float * out);
    // Ask the kernel to read ahead a set of table rows.  On the direct path
    // this is a batched O_DIRECT read that installs the rows in the RAM tier;
    // on the pread/mmap path it keeps the existing posix_fadvise(WILLNEED)
    // hint.  Cache hits cost nothing; a cache without a pread fd is a no-op.
    void prefetch(const int32_t * rows, int n_rows);

private:
    void setup_uring();
    void load_unique_rows(const std::vector<int64_t> & rows, float * out, const std::vector<int> & out_slot);
    void load_buffered(const std::vector<int64_t> & rows, float * out, const std::vector<int> & out_slot,
                       const std::vector<size_t> & indices);
    void install_rows(const std::vector<int64_t> & rows, const float * src, const std::vector<int> & src_slot);

    const wt * table_ = nullptr;
    const void * base_ = nullptr;
    uint32_t type_ = 0;
    int head_dim_ = 0;
    int K_ = 0;
    size_t row_bytes_ = 0;
    int fd_ = -1;
    int direct_fd_ = -1;
    off_t file_base_ = 0;
    size_t direct_align_ = 4096;
    size_t cap_ = 0;
    size_t row_floats_ = 0;
    int nthreads_ = 1;
    ds41_engram_options options_;
    bool locked_ = false;
    std::unique_ptr<ds41_engram_uring> uring_;
    std::atomic<bool> uring_ok_{false};
    std::mutex io_mu_;
    std::shared_mutex cache_mu_;
    std::vector<int64_t> tag_;
    std::vector<float> row_;
    std::atomic<size_t> hits_{0};
    std::atomic<size_t> misses_{0};
};

} // namespace si
