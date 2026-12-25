#include "engram_cache.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysinfo.h>
#include <sys/syscall.h>
#include <sys/uio.h>

#if defined(__linux__) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter) && defined(__NR_io_uring_register)
#include <linux/io_uring.h>
#define SI_DS41_HAVE_IO_URING 1
#else
#define SI_DS41_HAVE_IO_URING 0
#endif

#include "common/env.h"
#include "log.h"
#include "quant.h"

namespace si {

namespace {

struct uring_op {
    uint64_t off = 0;
    uint32_t len = 0;
};

int open_direct_fd(int shard_fd, std::string & err) {
    char proc[64];
    std::snprintf(proc, sizeof(proc), "/proc/self/fd/%d", shard_fd);
    int fd = open(proc, O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd < 0) {
        int first_errno = errno;
        char path[4096];
        ssize_t n = readlink(proc, path, sizeof(path) - 1);
        if (n > 0) {
            path[n] = '\0';
            fd = open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
        }
        if (fd < 0) {
            const int e = errno ? errno : first_errno;
            err = std::strerror(e);
            return -1;
        }
    }
    const int flags = fcntl(fd, F_GETFL);
    if (flags < 0 || (flags & O_DIRECT) == 0) {
        err = "opened fd is not O_DIRECT";
        close(fd);
        return -1;
    }
    return fd;
}

} // namespace

struct ds41_engram_uring {
    int ring_fd = -1;
    unsigned sq_entries = 0;
    void * sq_ring = nullptr;
    void * cq_ring = nullptr;
    void * sqes = nullptr;
    size_t sq_ring_sz = 0;
    size_t cq_ring_sz = 0;
    size_t sqes_sz = 0;
    bool single_mmap = false;
    unsigned * sq_head = nullptr;
    unsigned * sq_tail = nullptr;
    unsigned * sq_mask = nullptr;
    unsigned * sq_array = nullptr;
    unsigned * cq_head = nullptr;
    unsigned * cq_tail = nullptr;
    unsigned * cq_mask = nullptr;
    struct io_uring_cqe * cqes = nullptr;
    uint8_t * arena = nullptr;
    size_t align = 4096;
    size_t stride = 0;
    size_t arena_bytes = 0;
    int depth = 0;
    bool fixed = false;
    bool registered = false;
    bool poisoned = false;

    ~ds41_engram_uring() { cleanup(); }

    void cleanup() {
        // A failed batch may still have SQEs in flight; freeing the arena or
        // unmapping the ring would let the kernel write released memory.  Leak
        // the ring/arena until process exit on that (unexpected) path.
        if (poisoned) {
            return;
        }
#if SI_DS41_HAVE_IO_URING
        if (registered && ring_fd >= 0) {
            (void)syscall(__NR_io_uring_register, ring_fd, IORING_UNREGISTER_BUFFERS, nullptr, 0);
            registered = false;
        }
        if (sqes && sqes != MAP_FAILED) {
            munmap(sqes, sqes_sz);
        }
        if (sq_ring && sq_ring != MAP_FAILED) {
            munmap(sq_ring, sq_ring_sz);
        }
        if (!single_mmap && cq_ring && cq_ring != MAP_FAILED) {
            munmap(cq_ring, cq_ring_sz);
        }
        if (ring_fd >= 0) {
            close(ring_fd);
        }
#endif
        sqes = nullptr;
        sq_ring = nullptr;
        cq_ring = nullptr;
        ring_fd = -1;
        sq_head = sq_tail = sq_mask = sq_array = nullptr;
        cq_head = cq_tail = cq_mask = nullptr;
        cqes = nullptr;
        if (arena) {
            std::free(arena);
            arena = nullptr;
        }
        arena_bytes = 0;
        stride = 0;
        depth = 0;
        fixed = false;
        registered = false;
    }

    bool open_ring(int requested, std::string & err) {
#if SI_DS41_HAVE_IO_URING
        struct io_uring_params p {};
        const int fd = (int)syscall(__NR_io_uring_setup, (unsigned)std::max(1, requested), &p);
        if (fd < 0) {
            err = std::string("io_uring_setup: ") + std::strerror(errno);
            return false;
        }
        ring_fd = fd;
        single_mmap = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
        size_t sqsz = (size_t)p.sq_off.array + (size_t)p.sq_entries * sizeof(unsigned);
        size_t cqsz = (size_t)p.cq_off.cqes + (size_t)p.cq_entries * sizeof(struct io_uring_cqe);
        if (single_mmap && cqsz > sqsz) {
            sqsz = cqsz;
        }
        if (single_mmap) {
            cqsz = sqsz;
        }
        sq_ring_sz = sqsz;
        cq_ring_sz = cqsz;
        sqes_sz = (size_t)p.sq_entries * sizeof(struct io_uring_sqe);
        sq_ring = mmap(nullptr, sq_ring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd,
                       IORING_OFF_SQ_RING);
        if (sq_ring == MAP_FAILED) {
            sq_ring = nullptr;
            err = std::string("mmap sq ring: ") + std::strerror(errno);
            cleanup();
            return false;
        }
        if (single_mmap) {
            cq_ring = sq_ring;
        } else {
            cq_ring = mmap(nullptr, cq_ring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd,
                           IORING_OFF_CQ_RING);
            if (cq_ring == MAP_FAILED) {
                cq_ring = nullptr;
                err = std::string("mmap cq ring: ") + std::strerror(errno);
                cleanup();
                return false;
            }
        }
        sqes = mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
        if (sqes == MAP_FAILED) {
            sqes = nullptr;
            err = std::string("mmap sqes: ") + std::strerror(errno);
            cleanup();
            return false;
        }
        auto at = [](void * base, unsigned off) { return (unsigned *)((uint8_t *)base + off); };
        sq_head = at(sq_ring, p.sq_off.head);
        sq_tail = at(sq_ring, p.sq_off.tail);
        sq_mask = at(sq_ring, p.sq_off.ring_mask);
        sq_array = at(sq_ring, p.sq_off.array);
        cq_head = at(cq_ring, p.cq_off.head);
        cq_tail = at(cq_ring, p.cq_off.tail);
        cq_mask = at(cq_ring, p.cq_off.ring_mask);
        cqes = (struct io_uring_cqe *)((uint8_t *)cq_ring + p.cq_off.cqes);
        sq_entries = p.sq_entries;
        depth = std::max(1, std::min(requested, (int)p.sq_entries));
        return true;
#else
        (void)requested;
        err = "io_uring is not available on this platform";
        return false;
#endif
    }

    bool submit_sq(unsigned end_tail, std::string & err) {
#if SI_DS41_HAVE_IO_URING
        for (;;) {
            const unsigned head = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
            if (head == end_tail) {
                return true;
            }
            const unsigned to_submit = end_tail - head;
            const int ret = (int)syscall(__NR_io_uring_enter, ring_fd, to_submit, 0, 0, nullptr, 0);
            if (ret < 0) {
                if (errno == EINTR) {
                    continue;
                }
                err = std::string("io_uring_enter submit: ") + std::strerror(errno);
                return false;
            }
            if (ret == 0) {
                err = "io_uring_enter submitted 0 entries";
                return false;
            }
        }
#else
        (void)end_tail;
        err = "io_uring is not available on this platform";
        return false;
#endif
    }

    bool wait_cq(unsigned expected, std::vector<int32_t> & res, std::string & err) {
#if SI_DS41_HAVE_IO_URING
        unsigned done = 0;
        while (done < expected) {
            unsigned head = __atomic_load_n(cq_head, __ATOMIC_RELAXED);
            const unsigned tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
            while (head != tail) {
                const struct io_uring_cqe * cqe = &cqes[head & *cq_mask];
                const unsigned idx = (unsigned)cqe->user_data;
                if (idx < res.size() && res[idx] == INT32_MIN) {
                    res[idx] = cqe->res;
                    done++;
                }
                head++;
            }
            __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
            if (done < expected) {
                const int ret = (int)syscall(__NR_io_uring_enter, ring_fd, 0, expected - done,
                                             IORING_ENTER_GETEVENTS, nullptr, 0);
                if (ret < 0) {
                    if (errno == EINTR) {
                        continue;
                    }
                    err = std::string("io_uring_enter wait: ") + std::strerror(errno);
                    return false;
                }
            }
        }
        return true;
#else
        (void)expected;
        (void)res;
        err = "io_uring is not available on this platform";
        return false;
#endif
    }

    bool probe(std::string & err) {
#if SI_DS41_HAVE_IO_URING
        const unsigned tail0 = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);
        const unsigned head0 = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
        if (tail0 - head0 + 1 > sq_entries) {
            err = "SQ ring full during probe";
            return false;
        }
        const unsigned idx = tail0 & *sq_mask;
        sq_array[idx] = idx;
        struct io_uring_sqe * sqe = &((struct io_uring_sqe *)sqes)[idx];
        std::memset(sqe, 0, sizeof(*sqe));
        sqe->opcode = IORING_OP_NOP;
        sqe->user_data = 0;
        __atomic_store_n(sq_tail, tail0 + 1, __ATOMIC_RELEASE);
        if (!submit_sq(tail0 + 1, err)) {
            return false;
        }
        std::vector<int32_t> res(1, INT32_MIN);
        if (!wait_cq(1, res, err)) {
            return false;
        }
        if (res[0] != 0) {
            err = "io_uring NOP probe failed";
            return false;
        }
        return true;
#else
        err = "io_uring is not available on this platform";
        return false;
#endif
    }

    bool alloc_arena(size_t row_bytes, size_t a, std::string & err) {
        if (depth <= 0 || row_bytes == 0 || a == 0) {
            err = "invalid arena geometry";
            return false;
        }
        const size_t max_need = (a - 1) + row_bytes;
        const size_t max_window = ((max_need + a - 1) / a) * a;
        const size_t total = max_window * (size_t)depth;
        void * p = nullptr;
        const int rc = posix_memalign(&p, a, total);
        if (rc != 0 || !p) {
            err = "posix_memalign failed";
            return false;
        }
        arena = (uint8_t *)p;
        align = a;
        stride = max_window;
        arena_bytes = total;
        return true;
    }

    bool register_buffers(std::string & err) {
#if SI_DS41_HAVE_IO_URING
        if (!arena || depth <= 0 || stride == 0) {
            err = "no arena to register";
            return false;
        }
        std::vector<struct iovec> iovs((size_t)depth);
        for (int i = 0; i < depth; i++) {
            iovs[(size_t)i].iov_base = arena + (size_t)i * stride;
            iovs[(size_t)i].iov_len = stride;
        }
        const int ret = (int)syscall(__NR_io_uring_register, ring_fd, IORING_REGISTER_BUFFERS, iovs.data(),
                                     (unsigned)depth);
        if (ret < 0) {
            err = std::string("register buffers: ") + std::strerror(errno);
            return false;
        }
        fixed = true;
        registered = true;
        return true;
#else
        err = "io_uring is not available on this platform";
        return false;
#endif
    }

    bool read_batch(const uring_op * ops, int n, int source_fd, std::vector<int32_t> & res, std::string & err) {
#if SI_DS41_HAVE_IO_URING
        if (n <= 0) {
            res.clear();
            return true;
        }
        if (n > depth || !arena || stride == 0 || source_fd < 0) {
            err = "invalid io_uring read batch";
            return false;
        }
        const unsigned tail0 = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);
        const unsigned head0 = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
        if (tail0 - head0 + (unsigned)n > sq_entries) {
            err = "SQ ring full";
            return false;
        }
        for (int i = 0; i < n; i++) {
            const unsigned idx = (tail0 + (unsigned)i) & *sq_mask;
            sq_array[idx] = idx;
            struct io_uring_sqe * sqe = &((struct io_uring_sqe *)sqes)[idx];
            std::memset(sqe, 0, sizeof(*sqe));
            sqe->opcode = fixed ? IORING_OP_READ_FIXED : IORING_OP_READ;
            sqe->fd = source_fd;
            sqe->off = (unsigned long long)ops[i].off;
            sqe->addr = (unsigned long long)(uintptr_t)(arena + (size_t)i * stride);
            sqe->len = ops[i].len;
            if (fixed) {
                sqe->buf_index = (unsigned short)i;
            }
            sqe->user_data = (unsigned long long)(unsigned)i;
        }
        __atomic_store_n(sq_tail, tail0 + (unsigned)n, __ATOMIC_RELEASE);
        if (!submit_sq(tail0 + (unsigned)n, err)) {
            poisoned = true;
            return false;
        }
        res.assign((size_t)n, INT32_MIN);
        if (!wait_cq((unsigned)n, res, err)) {
            poisoned = true;
            return false;
        }
        return true;
#else
        (void)ops;
        (void)n;
        (void)source_fd;
        (void)res;
        err = "io_uring is not available on this platform";
        return false;
#endif
    }
};

ds41_engram_cache::ds41_engram_cache() = default;

ds41_engram_cache::~ds41_engram_cache() {
    release();
}

size_t ds41_engram_cache::resolve_ram_mb(size_t profile_default_mb) {
    size_t mb = profile_default_mb;
    if (const char * es = si::env::str("PF_DS41_ENGRAM_MB")) {
        const long v = atol(es);
        if (v >= 0) {
            mb = (size_t)v;
        }
    }
    return mb;
}

ds41_engram_options ds41_engram_cache::options_from_env(int nthreads_default) {
    ds41_engram_options o;
    o.pread = si::env::i32("PF_DS41_ENGRAM_PREAD", 1) != 0;
    o.prefetch = si::env::i32("PF_DS41_ENGRAM_PREFETCH", 0) != 0;
    o.dontneed = si::env::i32("PF_DS41_ENGRAM_DONTNEED", 1) != 0;
    o.mlock = si::env::i32("PF_DS41_ENGRAM_MLOCK", 0) != 0;
    o.iouring = si::env::i32("PF_DS41_ENGRAM_IOURING", 1) != 0;
    o.direct = si::env::i32("PF_DS41_ENGRAM_DIRECT", 1) != 0;
    o.threads = std::max(1, std::min(16, nthreads_default));
    o.uring_depth = std::max(1, std::min(1024, si::env::i32("PF_DS41_ENGRAM_IOURING_DEPTH", 128)));
    return o;
}

size_t ds41_engram_cache::align_for_block_size(size_t blksize) {
    size_t a = blksize ? blksize : 4096;
    if (a > ((size_t)1 << 30)) {
        a = (size_t)1 << 30;
    }
    size_t p = 1;
    while (p < a) {
        p <<= 1;
    }
    if (p < 4096) {
        p = 4096;
    }
    return p;
}

ds41_engram_window ds41_engram_cache::direct_window(off_t row_off, size_t row_bytes, size_t align) {
    ds41_engram_window w;
    const size_t a = align ? align : 1;
    const off_t off = row_off < 0 ? 0 : row_off;
    const size_t rem = (size_t)off % a;
    w.offset = off - (off_t)rem;
    w.delta = rem;
    const size_t need = w.delta + row_bytes;
    w.length = ((need + a - 1) / a) * a;
    return w;
}

bool ds41_engram_cache::fixed_buffers() const {
    return uring_ && uring_->fixed;
}

const char * ds41_engram_cache::io_mode() const {
    if (uring_ready()) {
        return "io_uring+O_DIRECT";
    }
    if (fd_ >= 0 && options_.pread) {
        return "pread";
    }
    return "mmap";
}

void ds41_engram_cache::setup_uring() {
    std::string err;
    const int dfd = open_direct_fd(fd_, err);
    if (dfd < 0) {
        si::logf("[ds41] engram io: O_DIRECT unavailable (%s); falling back to pread/mmap\n", err.c_str());
        return;
    }
    struct stat st {};
    size_t align = 4096;
    if (fstat(dfd, &st) == 0 && st.st_blksize > 0) {
        align = align_for_block_size((size_t)st.st_blksize);
    }
    direct_align_ = align;
    auto u = std::make_unique<ds41_engram_uring>();
    if (!u->open_ring(options_.uring_depth, err)) {
        close(dfd);
        si::logf("[ds41] engram io: io_uring unavailable (%s); falling back to pread/mmap\n", err.c_str());
        return;
    }
    if (!u->probe(err)) {
        close(dfd);
        si::logf("[ds41] engram io: io_uring probe failed (%s); falling back to pread/mmap\n", err.c_str());
        return;
    }
    if (!u->alloc_arena(row_bytes_, align, err)) {
        close(dfd);
        si::logf("[ds41] engram io: O_DIRECT arena unavailable (%s); falling back to pread/mmap\n", err.c_str());
        return;
    }
    if (u->register_buffers(err)) {
        si::logf("[ds41] engram io: registered %d fixed buffers (%zu B each)\n", u->depth, u->stride);
    } else {
        si::logf("[ds41] engram io: fixed buffers unavailable (%s); using aligned O_DIRECT buffers\n",
                 err.c_str());
    }
    direct_fd_ = dfd;
    uring_ = std::move(u);
    uring_ok_.store(true, std::memory_order_release);
    si::logf("[ds41] engram io: io_uring+O_DIRECT batch ready (depth=%d, fixed=%s, align=%zu, stride=%zu)\n",
             uring_->depth, uring_->fixed ? "on" : "off", direct_align_, uring_->stride);
}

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
    options_ = options_from_env(nthreads);
    nthreads_ = options_.threads;

    // Resolve the owning shard so misses can use pread/io_uring instead of
    // taking a page fault on the mmap.  For a single-file model shards[0] is
    // the file.
    fd_ = -1;
    direct_fd_ = -1;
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
    const size_t requested_mb = ram_mb;
    if (ram_mb > 0) {
        struct sysinfo si {};
        if (sysinfo(&si) == 0 && si.totalram > 0) {
            const size_t total_mb = (size_t)((unsigned long long)si.totalram * (unsigned long long)si.mem_unit /
                                             (1024ull * 1024ull));
            const size_t max_mb = total_mb / 4;
            if (max_mb > 0 && ram_mb > max_mb) {
                si::logf("[ds41] engram cache %.0f MiB clamped to %.0f MiB (25%% of RAM)\n", (double)ram_mb,
                         (double)max_mb);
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
            if (options_.mlock) {
                const size_t tb = tag_.size() * sizeof(int64_t);
                const size_t rb = row_.size() * sizeof(float);
                const bool tag_locked = mlock(tag_.data(), tb) == 0;
                const bool row_locked = mlock(row_.data(), rb) == 0;
                if (tag_locked && row_locked) {
                    locked_ = true;
                } else {
                    const int e = errno;
                    if (tag_locked) {
                        munlock(tag_.data(), tb);
                    }
                    if (row_locked) {
                        munlock(row_.data(), rb);
                    }
                    si::logf("[ds41] engram RAM tier mlock failed: %s\n", std::strerror(e));
                }
            }
        } catch (const std::exception & ex) {
            si::logf("[ds41] engram RAM cache %.0f MiB allocation failed (%s); using the mmap tier only\n",
                     (double)ram_mb, ex.what());
            tag_.clear();
            row_.clear();
            cap_ = 0;
            locked_ = false;
        }
    }
    hits_.store(0, std::memory_order_relaxed);
    misses_.store(0, std::memory_order_relaxed);

    if (fd_ >= 0 && options_.pread && options_.iouring && options_.direct) {
        setup_uring();
    } else if (fd_ < 0) {
        si::logf("[ds41] engram io: table shard fd unavailable; using mmap\n");
    } else if (!options_.pread) {
        si::logf("[ds41] engram io: pread disabled (PF_DS41_ENGRAM_PREAD=0); using mmap\n");
    } else if (!options_.iouring) {
        si::logf("[ds41] engram io: io_uring disabled (PF_DS41_ENGRAM_IOURING=0); using pread/mmap\n");
    } else if (!options_.direct) {
        si::logf("[ds41] engram io: O_DIRECT disabled (PF_DS41_ENGRAM_DIRECT=0); using pread/mmap\n");
    }

    if (cap_ > 0) {
        si::logf("[ds41] engram RAM tier: %zu rows x %d f32 (%.0f MiB), budget=%.0f MiB, io=%s, pread=%s, "
                 "mlock=%s, prefetch=%s\n",
                 cap_, head_dim_, (double)(cap_ * row_floats_ * sizeof(float)) / 1048576.0, (double)requested_mb,
                 io_mode(), options_.pread ? "on" : "off", locked_ ? "on" : "off",
                 options_.prefetch ? "on" : "off");
    } else if (ram_mb == 0 && options_.prefetch) {
        si::logf("[ds41] engram cache disabled (0 MiB); prefetch uses fadvise on the mmap/pread path\n");
    }
}

void ds41_engram_cache::release() {
    uring_ok_.store(false, std::memory_order_release);
    if (uring_) {
        uring_.reset();
    }
    if (direct_fd_ >= 0) {
        close(direct_fd_);
        direct_fd_ = -1;
    }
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
    row_floats_ = 0;
    tag_.clear();
    row_.clear();
    tag_.shrink_to_fit();
    row_.shrink_to_fit();
}

void ds41_engram_cache::load_buffered(const std::vector<int64_t> & rows, float * out,
                                      const std::vector<int> & out_slot,
                                      const std::vector<size_t> & indices) {
    if (indices.empty()) {
        return;
    }
    const size_t hd = row_floats_;
    const bool use_pread = fd_ >= 0 && options_.pread;
    auto read_one = [&](size_t k, uint8_t * scratch) {
        const int64_t row_id = rows[k];
        float * dst = out + (size_t)out_slot[k] * hd;
        const off_t off = file_base_ + (off_t)((size_t)row_id * row_bytes_);
        if (use_pread && scratch && pread(fd_, scratch, row_bytes_, off) == (ssize_t)row_bytes_) {
            // Do not let the table's page cache displace the locked trunk: the
            // direct-mapped RAM tier owns the hot rows, so the just-read table
            // page is dropped again (PF_DS41_ENGRAM_DONTNEED=0 for the A/B).
            if (options_.dontneed) {
                (void)posix_fadvise(fd_, off, (off_t)row_bytes_, POSIX_FADV_DONTNEED);
            }
            dequantize_row(type_, scratch, dst, K_);
        } else {
            const char * src = (const char *)base_ + (size_t)row_id * row_bytes_;
            dequantize_row(type_, src, dst, K_);
        }
    };

    const int nm = (int)indices.size();
    // A single token's 24-row gather must not spawn 15 threads per call; only
    // a chunk/batch gather is large enough to amortise the pool.
    const int nthr = nm > 64 ? std::min(nthreads_, nm) : 1;
    if (nthr <= 1) {
        std::vector<uint8_t> scratch(use_pread ? row_bytes_ : 0);
        for (size_t k : indices) {
            read_one(k, use_pread ? scratch.data() : nullptr);
        }
    } else {
        std::vector<std::thread> th;
        th.reserve((size_t)nthr);
        auto worker = [&](int tid) {
            std::vector<uint8_t> scratch(use_pread ? row_bytes_ : 0);
            for (int i = tid; i < nm; i += nthr) {
                read_one(indices[(size_t)i], use_pread ? scratch.data() : nullptr);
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
}

void ds41_engram_cache::load_unique_rows(const std::vector<int64_t> & rows, float * out,
                                         const std::vector<int> & out_slot) {
    const size_t n = rows.size();
    if (n == 0) {
        return;
    }
    if (!uring_ready()) {
        std::vector<size_t> all(n);
        for (size_t i = 0; i < n; i++) {
            all[i] = i;
        }
        load_buffered(rows, out, out_slot, all);
        return;
    }

    std::lock_guard<std::mutex> io_lk(io_mu_);
    if (!uring_ready()) {
        std::vector<size_t> all(n);
        for (size_t i = 0; i < n; i++) {
            all[i] = i;
        }
        load_buffered(rows, out, out_slot, all);
        return;
    }

    const size_t hd = row_floats_;
    const int depth = std::min(uring_->depth, (int)n);
    std::vector<uring_op> ops((size_t)depth);
    std::vector<size_t> deltas((size_t)depth);
    std::vector<int32_t> res;
    std::vector<size_t> fallback;
    size_t pos = 0;
    bool logged_disable = false;
    while (pos < n) {
        if (!uring_ready()) {
            fallback.push_back(pos);
            pos++;
            continue;
        }
        const size_t count = std::min((size_t)depth, n - pos);
        for (size_t j = 0; j < count; j++) {
            const int64_t row_id = rows[pos + j];
            const off_t row_off = file_base_ + (off_t)((size_t)row_id * row_bytes_);
            const ds41_engram_window win = direct_window(row_off, row_bytes_, direct_align_);
            ops[j].off = (uint64_t)win.offset;
            ops[j].len = (uint32_t)win.length;
            deltas[j] = win.delta;
        }
        std::string err;
        if (!uring_->read_batch(ops.data(), (int)count, direct_fd_, res, err)) {
            if (!logged_disable) {
                si::logf("[ds41] engram io: io_uring batch failed (%s); falling back to pread/mmap\n", err.c_str());
                logged_disable = true;
            }
            uring_ok_.store(false, std::memory_order_release);
            for (size_t j = 0; j < count; j++) {
                fallback.push_back(pos + j);
            }
            pos += count;
            continue;
        }
        bool disable = false;
        for (size_t j = 0; j < count; j++) {
            const size_t k = pos + j;
            const size_t need = deltas[j] + row_bytes_;
            const int32_t got = res[j];
            if (got >= 0 && (size_t)got >= need) {
                const uint8_t * raw = uring_->arena + j * uring_->stride + deltas[j];
                dequantize_row(type_, raw, out + (size_t)out_slot[k] * hd, K_);
                continue;
            }
            if (got < 0) {
                const int e = -got;
                if (e == EINVAL || e == EOPNOTSUPP || e == ENOTSUP || e == EFAULT || e == EBADF) {
                    disable = true;
                }
            }
            fallback.push_back(k);
        }
        if (disable) {
            if (!logged_disable) {
                si::logf("[ds41] engram io: O_DIRECT read rejected; falling back to pread/mmap\n");
                logged_disable = true;
            }
            uring_ok_.store(false, std::memory_order_release);
        }
        pos += count;
    }
    if (!fallback.empty()) {
        load_buffered(rows, out, out_slot, fallback);
    }
}

void ds41_engram_cache::install_rows(const std::vector<int64_t> & rows, const float * src,
                                     const std::vector<int> & src_slot) {
    if (cap_ == 0 || rows.empty()) {
        return;
    }
    const size_t hd = row_floats_;
    const uint32_t mask = (uint32_t)(cap_ - 1);
    std::unique_lock<std::shared_mutex> lock(cache_mu_);
    for (size_t k = 0; k < rows.size(); k++) {
        const int64_t row_id = rows[k];
        if (row_id < 0) {
            continue;
        }
        const uint32_t slot = (uint32_t)row_id & mask;
        std::memcpy(row_.data() + (size_t)slot * hd, src + (size_t)src_slot[k] * hd, hd * sizeof(float));
        tag_[(size_t)slot] = row_id;
    }
}

void ds41_engram_cache::prefetch(const int32_t * rows, int n_rows) {
    if (!ready() || !rows || n_rows <= 0 || fd_ < 0 || !options_.prefetch) {
        return;
    }
    std::vector<int64_t> uniq;
    std::vector<int> src_slot;
    if (uring_ready() && cap_ > 0) {
        const uint32_t mask = (uint32_t)(cap_ - 1);
        std::unordered_map<int64_t, int> seen;
        {
            std::shared_lock<std::shared_mutex> lock(cache_mu_);
            for (int i = 0; i < n_rows; i++) {
                const int64_t row = rows[i];
                if (row < 0) {
                    continue;
                }
                if (tag_[(uint32_t)row & mask] == row) {
                    continue;
                }
                if (seen.emplace(row, 1).second) {
                    uniq.push_back(row);
                }
            }
        }
        if (uniq.empty()) {
            return;
        }
        src_slot.resize(uniq.size());
        for (size_t i = 0; i < uniq.size(); i++) {
            src_slot[i] = (int)i;
        }
        std::vector<float> tmp(uniq.size() * row_floats_);
        load_unique_rows(uniq, tmp.data(), src_slot);
        install_rows(uniq, tmp.data(), src_slot);
        return;
    }
    if (uring_ready() && cap_ == 0) {
        // O_DIRECT bypasses the page cache; there is no RAM tier to install.
        return;
    }
    const uint32_t mask = cap_ > 0 ? (uint32_t)(cap_ - 1) : 0;
    std::vector<int64_t> todo;
    {
        std::shared_lock<std::shared_mutex> lock(cache_mu_);
        for (int i = 0; i < n_rows; i++) {
            const int64_t row = rows[i];
            if (row < 0) {
                continue;
            }
            if (cap_ > 0 && tag_[(uint32_t)row & mask] == row) {
                continue;
            }
            todo.push_back(row);
        }
    }
    for (int64_t row : todo) {
        const off_t off = file_base_ + (off_t)((size_t)row * row_bytes_);
        (void)posix_fadvise(fd_, off, (off_t)row_bytes_, POSIX_FADV_WILLNEED);
    }
}

void ds41_engram_cache::gather(const int32_t * rows, int n_rows, float * out) {
    if (!ready() || !rows || !out || n_rows <= 0) {
        return;
    }
    const size_t hd = (size_t)head_dim_;
    const uint32_t mask = cap_ > 0 ? (uint32_t)(cap_ - 1) : 0;
    std::vector<int> miss_idx;
    miss_idx.reserve((size_t)n_rows);

    // Pass 1: cache hits only.  A shared lock keeps concurrent installs from
    // replacing a slot while it is copied; misses are resolved below.
    {
        std::shared_lock<std::shared_mutex> lock(cache_mu_);
        for (int i = 0; i < n_rows; i++) {
            const int64_t row_id = rows[i];
            if (row_id >= 0 && cap_ > 0) {
                const uint32_t slot = (uint32_t)row_id & mask;
                if (tag_[(size_t)slot] == row_id) {
                    std::memcpy(out + (size_t)i * hd, row_.data() + (size_t)slot * hd, hd * sizeof(float));
                    hits_.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
            }
            miss_idx.push_back(i);
        }
    }
    if (miss_idx.empty()) {
        return;
    }
    misses_.fetch_add(miss_idx.size(), std::memory_order_relaxed);

    std::vector<int64_t> uniq_rows;
    std::vector<int> uniq_out;
    std::vector<std::pair<int, int>> dups;
    std::unordered_map<int64_t, int> seen;
    uniq_rows.reserve(miss_idx.size());
    uniq_out.reserve(miss_idx.size());
    seen.reserve(miss_idx.size() * 2);
    for (int idx : miss_idx) {
        const int64_t row_id = rows[idx];
        if (row_id < 0) {
            std::memset(out + (size_t)idx * hd, 0, hd * sizeof(float));
            continue;
        }
        const auto ins = seen.emplace(row_id, (int)uniq_rows.size());
        if (ins.second) {
            uniq_rows.push_back(row_id);
            uniq_out.push_back(idx);
        } else {
            dups.emplace_back(idx, uniq_out[(size_t)ins.first->second]);
        }
    }
    if (!uniq_rows.empty()) {
        load_unique_rows(uniq_rows, out, uniq_out);
        for (const auto & d : dups) {
            std::memcpy(out + (size_t)d.first * hd, out + (size_t)d.second * hd, hd * sizeof(float));
        }
        // Install after every row is resolved.  Keep the original miss order
        // so direct-mapped collisions end with the same slot owner as the
        // pre-uring install loop (duplicates simply write the same value).
        if (cap_ > 0) {
            std::unique_lock<std::shared_mutex> lock(cache_mu_);
            for (int idx : miss_idx) {
                const int64_t row_id = rows[idx];
                if (row_id < 0) {
                    continue;
                }
                const uint32_t slot = (uint32_t)row_id & mask;
                std::memcpy(row_.data() + (size_t)slot * hd, out + (size_t)idx * hd, hd * sizeof(float));
                tag_[(size_t)slot] = row_id;
            }
        }
    }
}

} // namespace si
