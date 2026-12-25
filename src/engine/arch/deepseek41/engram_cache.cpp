#include "engram_cache.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <unistd.h>
#include <fcntl.h>
#include <sys/sysinfo.h>
#include <sys/mman.h>
#include <cerrno>

#include "common/env.h"
#include "log.h"
#include "quant.h"

namespace si {

void ds41_engram_cache::init(const model & m, const wt & table, int head_dim, size_t ram_mb, int nthreads) {
    release();
    if (!table.data || head_dim <= 0 || table.K != head_dim) {
        if (table.data && table.K != head_dim) {
            si::logf("[ds41] engram cache disabled: table K=%d != head_dim=%d\n", table.K, head_dim);
        }
        return;
    }
    table_ = &table;
    base_ = table.data;
    type_ = table.type;
    head_dim_ = head_dim;
    K_ = table.K;
    row_bytes_ = ggml_row_bytes(type_, (uint64_t)K_);
    row_floats_ = (size_t)head_dim_;
    nthreads_ = std::max(1, std::min(16, nthreads));
    dontneed_ = si::env::i32("PF_DS41_ENGRAM_DONTNEED", 1) != 0;

    // Resolve the owning shard so misses can use pread instead of taking a
    // page fault on the mmap.  For a single-file model shards[0] is the file.
    fd_ = -1;
    file_base_ = 0;
    const uintptr_t bp = (uintptr_t)base_;
    for (const auto & sh : m.gguf.shards) {
        const uintptr_t sb = (uintptr_t)sh.base;
        if (bp >= sb && bp < sb + (uintptr_t)sh.size) {
            fd_ = sh.fd;
            file_base_ = (off_t)(bp - sb);
            // The 126 GiB table is random-access; readahead of neighboring
            // rows only evicts the 185.7 GiB trunk from the page cache.
            (void)posix_fadvise(fd_, file_base_, 0, POSIX_FADV_RANDOM);
            break;
        }
    }

    cap_ = 0;
    if (ram_mb > 0) {
        struct sysinfo si {};
        if (sysinfo(&si) == 0 && si.totalram > 0) {
            const size_t total_mb = (size_t)((unsigned long long)si.totalram * (unsigned long long)si.mem_unit / (1024ull * 1024ull));
            const size_t max_mb = total_mb / 4;
            if (max_mb > 0 && ram_mb > max_mb) {
                si::logf("[ds41] engram cache %.0f MiB clamped to %.0f MiB (25%% of RAM)\n",
                        (double)ram_mb, (double)max_mb);
                ram_mb = max_mb;
            }
        }
        const size_t per_row = (size_t)head_dim_ * sizeof(float) + sizeof(int64_t);
        size_t want = (ram_mb * 1024ull * 1024ull) / std::max<size_t>(1, per_row);
        size_t p2 = 1;
        while (p2 * 2 <= want) {
            p2 *= 2;
        }
        if (p2 < 1024) {
            p2 = 1024;
        }
        try {
            tag_.assign(p2, -1);
            row_.assign(p2 * row_floats_, 0.f);
            cap_ = p2;
            if (si::env::i32("PF_DS41_ENGRAM_MLOCK", 0) != 0) {
                const size_t tb = tag_.size() * sizeof(int64_t);
                const size_t rb = row_.size() * sizeof(float);
                if (mlock(tag_.data(), tb) != 0 || mlock(row_.data(), rb) != 0) {
                    si::logf("[ds41] engram RAM tier mlock failed: %s\n", std::strerror(errno));
                } else {
                    locked_ = true;
                }
            }
        } catch (const std::exception & ex) {
            si::logf("[ds41] engram RAM cache %.0f MiB allocation failed (%s); using the mmap tier only\n",
                    (double)ram_mb, ex.what());
            tag_.clear();
            row_.clear();
            cap_ = 0;
        }
    }
    hits_ = misses_ = 0;
    if (cap_ > 0) {
        si::logf("[ds41] engram RAM tier: %zu rows x %d f32 (%.0f MiB), pread=%s\n", cap_, head_dim_,
                (double)(cap_ * row_floats_ * sizeof(float)) / 1048576.0, fd_ >= 0 ? "on" : "off");
    }
}

void ds41_engram_cache::release() {
    if (locked_) {
        munlock(tag_.data(), tag_.size() * sizeof(int64_t));
        munlock(row_.data(), row_.size() * sizeof(float));
        locked_ = false;
    }
    table_ = nullptr;
    base_ = nullptr;
    fd_ = -1;
    file_base_ = 0;
    cap_ = 0;
    tag_.clear();
    row_.clear();
    tag_.shrink_to_fit();
    row_.shrink_to_fit();
}

void ds41_engram_cache::prefetch(const int32_t * rows, int n_rows) {
    if (!ready() || !rows || n_rows <= 0 || fd_ < 0 || si::env::i32("PF_DS41_ENGRAM_PREFETCH", 0) == 0) {
        return;
    }
    const uint32_t mask = cap_ > 0 ? (uint32_t)(cap_ - 1) : 0;
    for (int i = 0; i < n_rows; i++) {
        const int64_t row = rows[i];
        if (row < 0) {
            continue;
        }
        if (cap_ > 0 && tag_[(uint32_t)row & mask] == row) {
            continue;
        }
        const off_t off = file_base_ + (off_t)((size_t)row * row_bytes_);
        (void)posix_fadvise(fd_, off, (off_t)row_bytes_, POSIX_FADV_WILLNEED);
    }
}

void ds41_engram_cache::gather(const int32_t * rows, int n_rows, float * out) {
    if (!ready() || !rows || !out || n_rows <= 0) {
        return;
    }
    const size_t hd = (size_t)head_dim_;
    const uint32_t mask = (uint32_t)(cap_ - 1);
    std::vector<int> miss_idx;
    miss_idx.reserve((size_t)n_rows);

    // Pass 1: cache hits only.  No writer runs here, so concurrent readers do
    // not need a lock; misses are resolved below.
    for (int i = 0; i < n_rows; i++) {
        const int64_t row_id = rows[i];
        if (row_id >= 0 && cap_ > 0) {
            const uint32_t slot = (uint32_t)row_id & mask;
            if (tag_[slot] == row_id) {
                std::memcpy(out + (size_t)i * hd, row_.data() + (size_t)slot * hd, hd * sizeof(float));
                hits_++;
                continue;
            }
        }
        miss_idx.push_back(i);
    }
    if (miss_idx.empty()) {
        return;
    }
    misses_ += miss_idx.size();

    const bool use_pread = fd_ >= 0 && si::env::i32("PF_DS41_ENGRAM_PREAD", 1) != 0;
    auto read_one = [&](int idx, uint8_t * scratch) {
        const int64_t row_id = rows[idx];
        float * dst = out + (size_t)idx * hd;
        if (row_id < 0) {
            std::memset(dst, 0, hd * sizeof(float));
            return;
        }
        const off_t off = file_base_ + (off_t)((size_t)row_id * row_bytes_);
        if (use_pread && scratch &&
            pread(fd_, scratch, row_bytes_, off) == (ssize_t)row_bytes_) {
            // Do not let the table's page cache dispace the locked trunk: the
            // direct-mapped RAM tier owns the hot rows, so the just-read table
            // page is dropped again (PF_DS41_ENGRAM_DONTNEED=0 for the A/B).
            if (dontneed_) {
                (void)posix_fadvise(fd_, off, (off_t)row_bytes_, POSIX_FADV_DONTNEED);
            }
            dequantize_row(type_, scratch, dst, K_);
        } else {
            const char * src = (const char *)base_ + (size_t)row_id * row_bytes_;
            dequantize_row(type_, src, dst, K_);
        }
    };

    const int nm = (int)miss_idx.size();
    // A single token's 24-row gather must not spawn 15 threads per call; only
    // a chunk/batch gather is large enough to amortise the pool.
    const int nthr = nm > 64 ? std::min(nthreads_, nm) : 1;
    if (nthr <= 1) {
        std::vector<uint8_t> scratch(row_bytes_);
        for (int i : miss_idx) {
            read_one(i, use_pread ? scratch.data() : nullptr);
        }
    } else {
        std::vector<std::thread> th;
        th.reserve((size_t)nthr);
        auto worker = [&](int tid) {
            std::vector<uint8_t> scratch(use_pread ? row_bytes_ : 0);
            for (int k = tid; k < nm; k += nthr) {
                read_one(miss_idx[(size_t)k], use_pread ? scratch.data() : nullptr);
            }
        };
        for (int t = 1; t < nthr; t++) {
            th.emplace_back(worker, t);
        }
        worker(0);
        for (auto & x : th) {
            x.join();
        }
    }

    // Pass 3: install misses.  A duplicate row in the same batch may be
    // installed more than once; the value is identical and benign.
    if (cap_ > 0) {
        for (int i : miss_idx) {
            const int64_t row_id = rows[i];
            if (row_id < 0) {
                continue;
            }
            const uint32_t slot = (uint32_t)row_id & mask;
            std::memcpy(row_.data() + (size_t)slot * hd, out + (size_t)i * hd, hd * sizeof(float));
            tag_[slot] = row_id;
        }
    }
}

} // namespace si
