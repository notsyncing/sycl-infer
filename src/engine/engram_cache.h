// Generic n-gram embedding table cache shared by model-owned forwards.
//
// A large compressed embedding table is read one row per n-gram hash column
// on the host while only a small hot subset is touched.  This cache keeps a
// direct-mapped host RAM tier of dequantized f32 rows (tag + row), and resolves
// misses through one asynchronous batched io_uring submission over an aligned
// O_DIRECT window on the owning GGUF shard (registered fixed buffers when the
// kernel allows) with a clean parallel pread / mmap fallback.
//   * The gather is split into a read-only hit pass (optionally parallel), a
//     unique-miss load/dequant pass, and a serial install after every row is
//     ready, so concurrent readers never race on a slot.
//   * Direct-mapped collisions keep the caller's miss order on install; the
//     final slot owner and hit contents match the plain serial loop.
//   * The table is read-only and process-wide; prefix-cache snapshots never
//     serialize this cache, only the per-sequence token history that produces
//     the row ids.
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

struct engram_io_uring;

// One O_DIRECT aligned read window covering a row at `row_off`.
struct engram_window {
    off_t offset = 0;   // aligned file offset
    size_t length = 0;  // aligned read length (multiple of align)
    size_t delta = 0;   // row starts at window+delta (delta < align)
};

// Static IO policy for the table-backed fetch path.  `autoselect` chooses
// buffered pread/mmap when the table is known resident at load (full-table RAM
// tier or a caller-declared prefault) and io_uring+O_DIRECT otherwise.
enum class engram_io_policy {
    autoselect = 0,
    pread = 1,
    uring = 2,
};

// Caller-resolved options.  Hash/apply logic and the environment variable
// names stay in each architecture layer; this struct only carries the shared
// cache semantics.
struct engram_options {
    bool pread = true;                 // buffered pread when the shard fd is known
    bool prefetch = false;             // opt-in prefetch()
    bool dontneed = true;              // per-row fadvise/madvise DONTNEED after a miss
    bool mlock = false;                // page-lock the RAM tier
    engram_io_policy io_policy = engram_io_policy::autoselect;
    // Caller knows the table is resident in host RAM at load (e.g. the arch
    // layer prefaulted it): auto policy selects buffered pread/mmap instead of
    // disk-backed io_uring.
    bool table_resident_at_load = false;
    bool direct = true;                // O_DIRECT fd for io_uring
    bool uring_buffered = false;       // io_uring on the buffered fd (page-cache friendly)
    bool clamp_ram = true;             // clamp the RAM budget to 25% of physical RAM
    bool mincore = false;              // skip pread for mmap-resident rows
    bool parde = true;                 // dequantize inside the pread miss workers
    // A hit-only warm gather can copy rows in parallel once n_rows reaches this
    // threshold.  `hit_threads == 1` keeps the serial pass.
    int hit_threads = 1;
    int hit_min_rows = 512;
    // Miss rows below this threshold stay on one thread (amortise the pool).
    int parallel_miss_min_rows = 65;
    int threads = 16;                  // miss/pread/dequant worker jobs
    int uring_depth = 128;             // io_uring queue depth
    size_t min_cap_rows = 1024;        // capacity floor (power of two)
    // Tag bytes charged to the capacity estimate; callers that historically
    // stored a 32-bit tag pass 4, the shared cache itself uses int64 tags.
    size_t capacity_tag_bytes = sizeof(int64_t);
    // Diagnostic prefix for log messages, e.g. an architecture short name.
    const char * log_tag = "engram";
};

struct engram_cache {
    engram_cache();
    ~engram_cache();
    engram_cache(const engram_cache &) = delete;
    engram_cache & operator=(const engram_cache &) = delete;

    void init(const model & m, const wt & table, int head_dim, size_t ram_mb,
              const engram_options & opts = engram_options());
    void release();

    // O_DIRECT memory/offset alignment derived from st_blksize: a power of two
    // no smaller than 4096.
    static size_t align_for_block_size(size_t blksize);
    static engram_window direct_window(off_t row_off, size_t row_bytes, size_t align);

    bool ready() const { return table_ && head_dim_ > 0 && row_floats_ > 0; }
    bool uring_ready() const { return uring_ok_.load(std::memory_order_acquire) && uring_ != nullptr; }
    bool using_uring() const;
    bool direct_ready() const { return direct_fd_ >= 0; }
    bool fixed_buffers() const;
    const char * io_mode() const;
    size_t capacity_rows() const { return cap_; }
    size_t capacity() const { return cap_; }
    size_t hits() const { return hits_.load(std::memory_order_relaxed); }
    size_t misses() const { return misses_.load(std::memory_order_relaxed); }

    // Gather `n_rows` table rows into `out` (f32).  Row i is written at
    // `out + i * (out_stride_floats ? out_stride_floats : head_dim)`.  `rows`
    // values are absolute row ids in the table; negative rows write zeros.
    void gather(const int32_t * rows, int n_rows, float * out, int out_stride_floats = 0);
    // Ask the kernel to read ahead a set of table rows.  On the direct path
    // this is a batched O_DIRECT read that dequantizes and installs the rows in
    // the RAM tier; on the pread/mmap path it issues posix_fadvise(WILLNEED).
    // Cache hits and a cache without a pread fd cost nothing; a no-op unless
    // options.prefetch is on.
    void prefetch(const int32_t * rows, int n_rows);

private:
    bool setup_uring();
    void select_io_policy();
    void load_unique_rows(const std::vector<int64_t> & rows, float * out, const std::vector<int> & out_slot,
                          size_t out_stride);
    void load_buffered(const std::vector<int64_t> & rows, float * out, const std::vector<int> & out_slot,
                       const std::vector<size_t> & indices, size_t out_stride);
    void install_rows(const std::vector<int64_t> & rows, const float * src, const std::vector<int> & src_slot,
                      size_t src_stride);
    bool row_resident(int64_t row_id) const;
    void drop_row(int64_t row_id, const void * mapped_src, bool used_pread);

    const wt * table_ = nullptr;
    const void * base_ = nullptr;
    uint32_t type_ = 0;
    int head_dim_ = 0;
    int K_ = 0;
    size_t row_bytes_ = 0;
    void * map_base_ = nullptr;
    size_t map_size_ = 0;
    int fd_ = -1;
    int direct_fd_ = -1;
    off_t file_base_ = 0;
    size_t direct_align_ = 4096;
    size_t cap_ = 0;
    size_t table_rows_ = 0;
    size_t row_floats_ = 0;
    int nthreads_ = 1;
    engram_options options_;
    bool locked_ = false;
    std::unique_ptr<engram_io_uring> uring_;
    std::atomic<bool> uring_ok_{false};
    std::atomic<bool> active_uring_{false};
    std::mutex io_mu_;
    std::shared_mutex cache_mu_;
    std::vector<int64_t> tag_;
    std::vector<float> row_;
    std::atomic<size_t> hits_{0};
    std::atomic<size_t> misses_{0};
};

} // namespace si
