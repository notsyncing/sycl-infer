#include "engram_cache.h"

#include "common/env.h"

#include <algorithm>
#include <climits>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <numeric>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/sysinfo.h>
#include <sys/uio.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>

#include "backend/cpu/kernels/common.h"
#include "log.h"
#include "quant.h"

#if defined(__linux__) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter) && defined(__NR_io_uring_register)
#include <linux/io_uring.h>
#define SI_ENGRAM_HAVE_IO_URING 1
#else
#define SI_ENGRAM_HAVE_IO_URING 0
#endif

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

struct engram_io_uring {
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

    ~engram_io_uring() { cleanup(); }

    void cleanup() {
        // A failed batch may still have SQEs in flight; freeing the arena or
        // unmapping the ring would let the kernel write released memory.  Leak
        // the ring/arena until process exit on that (unexpected) path.
        if (poisoned) {
            return;
        }
#if SI_ENGRAM_HAVE_IO_URING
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
#if SI_ENGRAM_HAVE_IO_URING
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
#if SI_ENGRAM_HAVE_IO_URING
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
#if SI_ENGRAM_HAVE_IO_URING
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
#if SI_ENGRAM_HAVE_IO_URING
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
#if SI_ENGRAM_HAVE_IO_URING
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
#if SI_ENGRAM_HAVE_IO_URING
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

engram_cache::engram_cache() = default;

engram_cache::~engram_cache() {
    release();
}

size_t engram_cache::align_for_block_size(size_t blksize) {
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

engram_window engram_cache::direct_window(off_t row_off, size_t row_bytes, size_t align) {
    engram_window w;
    const size_t a = align ? align : 1;
    const off_t off = row_off < 0 ? 0 : row_off;
    const size_t rem = (size_t)off % a;
    w.offset = off - (off_t)rem;
    w.delta = rem;
    const size_t need = w.delta + row_bytes;
    w.length = ((need + a - 1) / a) * a;
    return w;
}

bool engram_cache::fixed_buffers() const {
    return uring_ && uring_->fixed;
}

bool engram_cache::using_uring() const {
    return active_uring_.load(std::memory_order_acquire) && uring_ready();
}

const char * engram_cache::io_mode() const {
    if (using_uring()) {
        return options_.uring_buffered ? "io_uring+buffered" : "io_uring+O_DIRECT";
    }
    if (fd_ >= 0 && options_.pread) {
        return "pread";
    }
    return "mmap";
}

bool engram_cache::setup_uring() {
    const char * tag = options_.log_tag ? options_.log_tag : "engram";
    std::string err;
    if (fd_ < 0 || !options_.pread || !options_.direct) {
        return false;
    }
    int dfd = -1;
    if (options_.uring_buffered) {
        // Buffered io_uring keeps the page cache on the table shard so rows
        // fetched by one request/process are warm for later gathers; offsets
        // in the SQEs are explicit, so a dup of the shard fd is sufficient.
        dfd = dup(fd_);
        if (dfd < 0) {
            err = std::string("dup(shard fd): ") + std::strerror(errno);
            si::logf("[%s] engram io: buffered io_uring unavailable (%s); falling back to pread/mmap\n", tag,
                     err.c_str());
            return false;
        }
    } else {
        dfd = open_direct_fd(fd_, err);
        if (dfd < 0) {
            si::logf("[%s] engram io: O_DIRECT unavailable (%s); falling back to pread/mmap\n", tag,
                     err.c_str());
            return false;
        }
    }
    struct stat st {};
    size_t align = 4096;
    if (fstat(dfd, &st) == 0 && st.st_blksize > 0) {
        align = align_for_block_size((size_t)st.st_blksize);
    }
    direct_align_ = align;
    auto u = std::make_unique<engram_io_uring>();
    if (!u->open_ring(options_.uring_depth, err)) {
        close(dfd);
        si::logf("[%s] engram io: io_uring unavailable (%s); falling back to pread/mmap\n", tag, err.c_str());
        return false;
    }
    if (!u->probe(err)) {
        close(dfd);
        si::logf("[%s] engram io: io_uring probe failed (%s); falling back to pread/mmap\n", tag, err.c_str());
        return false;
    }
    if (!u->alloc_arena(row_bytes_, align, err)) {
        close(dfd);
        si::logf("[%s] engram io: O_DIRECT arena unavailable (%s); falling back to pread/mmap\n", tag, err.c_str());
        return false;
    }
    if (u->register_buffers(err)) {
        si::logf("[%s] engram io: registered %d fixed buffers (%zu B each)\n", tag, u->depth, u->stride);
    } else {
        si::logf("[%s] engram io: fixed buffers unavailable (%s); using aligned O_DIRECT buffers\n", tag,
                 err.c_str());
    }
    direct_fd_ = dfd;
    uring_ = std::move(u);
    uring_ok_.store(true, std::memory_order_release);
    si::logf("[%s] engram io: io_uring+%s batch ready (depth=%d, fixed=%s, align=%zu, stride=%zu)\n", tag,
             options_.uring_buffered ? "buffered" : "O_DIRECT", uring_->depth, uring_->fixed ? "on" : "off",
             direct_align_, uring_->stride);
    return true;
}

void engram_cache::select_io_policy() {
    const char * tag = options_.log_tag ? options_.log_tag : "engram";
    active_uring_.store(false, std::memory_order_release);
    if (!(fd_ >= 0 && options_.pread)) {
        if (fd_ < 0) {
            si::logf("[%s] engram io: table shard fd unavailable; using mmap\n", tag);
        } else {
            si::logf("[%s] engram io: pread disabled; using mmap\n", tag);
        }
        return;
    }
    if (options_.io_policy == engram_io_policy::pread) {
        si::logf("[%s] engram io: policy=pread, chosen=pread, actual=%s\n", tag, io_mode());
        return;
    }
    if (options_.io_policy == engram_io_policy::uring) {
        if (!options_.direct) {
            si::logf("[%s] engram io: policy=uring but O_DIRECT disabled; chosen=pread, actual=%s\n", tag,
                     io_mode());
            return;
        }
        const bool ok = setup_uring();
        if (ok) {
            active_uring_.store(true, std::memory_order_release);
        }
        si::logf("[%s] engram io: policy=uring, chosen=%s, actual=%s\n", tag,
                 ok ? "io_uring+O_DIRECT" : "pread(fallback)", io_mode());
        return;
    }
    // Auto: a full-table RAM tier or a caller-declared prefault means the table
    // is known host-resident at load, so buffered pread/mmap avoids the O_DIRECT
    // page-cache bypass; any other table is disk-backed and uses io_uring.
    const bool full_ram = table_rows_ > 0 && cap_ >= table_rows_;
    const bool resident = full_ram || options_.table_resident_at_load;
    if (resident) {
        si::logf("[%s] engram io auto: reason=%s, chosen=pread, actual=%s\n", tag,
                 full_ram ? "full-ram-tier" : "table-resident-at-load", io_mode());
        return;
    }
    if (!options_.direct) {
        si::logf("[%s] engram io auto: reason=disk-backed-no-direct, chosen=pread, actual=%s\n", tag, io_mode());
        return;
    }
    const bool ok = setup_uring();
    if (ok) {
        active_uring_.store(true, std::memory_order_release);
    }
    si::logf("[%s] engram io auto: reason=disk-backed, chosen=%s, actual=%s\n", tag,
             ok ? "io_uring+O_DIRECT" : "pread(fallback)", io_mode());
}

void engram_cache::init(const model & m, const wt & table, int head_dim, size_t ram_mb,
                        const engram_options & opts) {
    release();
    options_ = opts;
    const char * tag = options_.log_tag ? options_.log_tag : "engram";
    if (!table.data || head_dim <= 0 || table.K != head_dim) {
        if (table.data && table.K != head_dim) {
            si::logf("[%s] engram cache disabled: table K=%d != head_dim=%d\n", tag, table.K, head_dim);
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
    table_rows_ = table.N > 0 ? (size_t)table.N : 0;
    nthreads_ = std::max(1, options_.threads);
    map_base_ = m.gguf.map_base;
    map_size_ = m.gguf.map_size;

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
            // The table is random-access; readahead of neighboring rows only
            // evicts the trunk from the page cache.
            (void)posix_fadvise(fd_, file_base_, 0, POSIX_FADV_RANDOM);
            break;
        }
    }

    cap_ = 0;
    const size_t requested_mb = ram_mb;
    if (ram_mb > 0) {
        if (options_.clamp_ram) {
            struct sysinfo si {};
            if (sysinfo(&si) == 0 && si.totalram > 0) {
                const size_t total_mb =
                        (size_t)((unsigned long long)si.totalram * (unsigned long long)si.mem_unit /
                                 (1024ull * 1024ull));
                const size_t max_mb = total_mb / 4;
                if (max_mb > 0 && ram_mb > max_mb) {
                    si::logf("[%s] engram cache %.0f MiB clamped to %.0f MiB (25%% of RAM)\n", tag,
                             (double)ram_mb, (double)max_mb);
                    ram_mb = max_mb;
                }
            }
        }
        const size_t per_row = (size_t)head_dim_ * sizeof(float) + options_.capacity_tag_bytes;
        size_t want = (ram_mb * 1024ull * 1024ull) / std::max<size_t>(1, per_row);
        size_t p2 = 1;
        while (p2 * 2 <= want) {
            p2 *= 2;
        }
        if (p2 < options_.min_cap_rows) {
            p2 = options_.min_cap_rows;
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
                    si::logf("[%s] engram RAM tier mlock failed: %s\n", tag, std::strerror(e));
                }
            }
        } catch (const std::exception & ex) {
            si::logf("[%s] engram RAM cache %.0f MiB allocation failed (%s); using the mmap tier only\n", tag,
                     (double)ram_mb, ex.what());
            tag_.clear();
            row_.clear();
            cap_ = 0;
            locked_ = false;
        }
    }
    hits_.store(0, std::memory_order_relaxed);
    misses_.store(0, std::memory_order_relaxed);
    select_io_policy();

    if (cap_ > 0) {
        si::logf("[%s] engram RAM tier: %zu rows x %d f32 (%.0f MiB), budget=%.0f MiB, io=%s, pread=%s, "
                 "mlock=%s, prefetch=%s\n",
                 tag, cap_, head_dim_, (double)(cap_ * row_floats_ * sizeof(float)) / 1048576.0,
                 (double)requested_mb, io_mode(), options_.pread ? "on" : "off", locked_ ? "on" : "off",
                 options_.prefetch ? "on" : "off");
    } else if (ram_mb == 0 && options_.prefetch) {
        si::logf("[%s] engram cache disabled (0 MiB); prefetch uses fadvise on the mmap/pread path\n", tag);
    }
}

void engram_cache::release() {
    active_uring_.store(false, std::memory_order_release);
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
    type_ = 0;
    head_dim_ = 0;
    K_ = 0;
    row_bytes_ = 0;
    map_base_ = nullptr;
    map_size_ = 0;
    fd_ = -1;
    file_base_ = 0;
    direct_align_ = 4096;
    cap_ = 0;
    table_rows_ = 0;
    row_floats_ = 0;
    nthreads_ = 1;
    tag_.clear();
    row_.clear();
    tag_.shrink_to_fit();
    row_.shrink_to_fit();
}

bool engram_cache::row_resident(int64_t row_id) const {
    if (!base_ || !map_base_ || row_id < 0) {
        return false;
    }
    const uintptr_t p = (uintptr_t)base_ + (size_t)row_id * row_bytes_;
    const uintptr_t a0 = p & ~(uintptr_t)4095;
    const uintptr_t a1 = (p + row_bytes_ + 4095) & ~(uintptr_t)4095;
    const size_t np = (size_t)((a1 - a0) >> 12);
    if (np == 0) {
        return true;
    }
    unsigned char stack_mv[8];
    std::vector<unsigned char> heap_mv;
    unsigned char * mv = stack_mv;
    if (np > sizeof(stack_mv)) {
        heap_mv.resize(np);
        mv = heap_mv.data();
    }
    if (mincore((void *)a0, np * 4096, mv) != 0) {
        return false;
    }
    for (size_t i = 0; i < np; i++) {
        if ((mv[i] & 1) == 0) {
            return false;
        }
    }
    return true;
}

void engram_cache::drop_row(int64_t row_id, const void * mapped_src, bool used_pread) {
    if (!options_.dontneed || row_id < 0) {
        return;
    }
    if (used_pread && fd_ >= 0) {
        const off_t off = file_base_ + (off_t)((size_t)row_id * row_bytes_);
        (void)posix_fadvise(fd_, off, (off_t)row_bytes_, POSIX_FADV_DONTNEED);
        return;
    }
    if (mapped_src) {
        const size_t pg = 4096;
        const uintptr_t a0 = (uintptr_t)mapped_src & ~(uintptr_t)(pg - 1);
        const uintptr_t a1 = ((uintptr_t)mapped_src + row_bytes_ + pg - 1) & ~(uintptr_t)(pg - 1);
        if (a1 > a0) {
            (void)madvise((void *)a0, a1 - a0, MADV_DONTNEED);
        }
        return;
    }
    if (fd_ >= 0) {
        const off_t off = file_base_ + (off_t)((size_t)row_id * row_bytes_);
        (void)posix_fadvise(fd_, off, (off_t)row_bytes_, POSIX_FADV_DONTNEED);
    }
}

void engram_cache::load_buffered(const std::vector<int64_t> & rows, float * out,
                                 const std::vector<int> & out_slot, const std::vector<size_t> & indices,
                                 size_t out_stride) {
    if (indices.empty()) {
        return;
    }
    const size_t hd = row_floats_;
    const bool use_pread = fd_ >= 0 && options_.pread;
    const int nm = (int)indices.size();
    int nthr = 1;
    if (options_.threads > 0 && nm >= options_.parallel_miss_min_rows) {
        nthr = std::min(nthreads_, nm);
    }
    if (nthr < 1) {
        nthr = 1;
    }
    auto dst_of = [&](size_t k) -> float * { return out + (size_t)out_slot[k] * out_stride; };
    auto off_of = [&](int64_t row_id) -> off_t {
        return file_base_ + (off_t)((size_t)row_id * row_bytes_);
    };

    if (use_pread && !options_.parde) {
        // PARDEQ=0: pread the raw row in parallel, then dequantize in the
        // original miss order so the workers only own the I/O.
        std::vector<uint8_t> pbuf(rows.size() * row_bytes_);
        std::vector<char> ok(rows.size(), 0);
        si::par(nthr, [&](int tid) {
            for (int ii = tid; ii < nm; ii += nthr) {
                const size_t k = indices[(size_t)ii];
                const int64_t row_id = rows[k];
                if (options_.mincore && row_resident(row_id)) {
                    continue;
                }
                if (pread(fd_, pbuf.data() + (size_t)ii * row_bytes_, row_bytes_, off_of(row_id)) ==
                    (ssize_t)row_bytes_) {
                    ok[(size_t)ii] = 1;
                }
            }
        });
        for (int ii = 0; ii < nm; ii++) {
            const size_t k = indices[(size_t)ii];
            const int64_t row_id = rows[k];
            float * dst = dst_of(k);
            if (ok[(size_t)ii]) {
                if (options_.dontneed) {
                    drop_row(row_id, nullptr, true);
                }
                dequantize_row(type_, pbuf.data() + (size_t)ii * row_bytes_, dst, K_);
            } else {
                const char * src = (const char *)base_ + (size_t)row_id * row_bytes_;
                dequantize_row(type_, src, dst, K_);
                if (options_.dontneed) {
                    drop_row(row_id, src, false);
                }
            }
        }
        return;
    }

    auto work = [&](int tid) {
        std::vector<uint8_t> scratch(use_pread ? row_bytes_ : 0);
        for (int ii = tid; ii < nm; ii += nthr) {
            const size_t k = indices[(size_t)ii];
            const int64_t row_id = rows[k];
            float * dst = dst_of(k);
            bool used_pread = false;
            if (use_pread && scratch.data() && !(options_.mincore && row_resident(row_id)) &&
                pread(fd_, scratch.data(), row_bytes_, off_of(row_id)) == (ssize_t)row_bytes_) {
                used_pread = true;
                if (options_.dontneed) {
                    drop_row(row_id, nullptr, true);
                }
                dequantize_row(type_, scratch.data(), dst, K_);
            } else {
                const char * src = (const char *)base_ + (size_t)row_id * row_bytes_;
                dequantize_row(type_, src, dst, K_);
                if (options_.dontneed) {
                    drop_row(row_id, src, used_pread);
                }
            }
        }
        (void)hd;
    };
    si::par(nthr, work);
}

void engram_cache::load_unique_rows(const std::vector<int64_t> & rows, float * out,
                                    const std::vector<int> & out_slot, size_t out_stride) {
    const size_t n = rows.size();
    if (n == 0) {
        return;
    }
    if (!using_uring()) {
        std::vector<size_t> all(n);
        for (size_t i = 0; i < n; i++) {
            all[i] = i;
        }
        load_buffered(rows, out, out_slot, all, out_stride);
        return;
    }

    std::lock_guard<std::mutex> io_lk(io_mu_);
    if (!using_uring()) {
        std::vector<size_t> all(n);
        for (size_t i = 0; i < n; i++) {
            all[i] = i;
        }
        load_buffered(rows, out, out_slot, all, out_stride);
        return;
    }

    const char * tag = options_.log_tag ? options_.log_tag : "engram";
    const size_t hd = row_floats_;
    const int depth = std::min(uring_->depth, (int)n);
    std::vector<uring_op> ops((size_t)depth);
    std::vector<size_t> deltas((size_t)depth);
    std::vector<int32_t> res;
    std::vector<size_t> fallback;
    size_t pos = 0;
    bool logged_disable = false;
    while (pos < n) {
        if (!using_uring()) {
            fallback.push_back(pos);
            pos++;
            continue;
        }
        const size_t count = std::min((size_t)depth, n - pos);
        for (size_t j = 0; j < count; j++) {
            const int64_t row_id = rows[pos + j];
            const off_t row_off = file_base_ + (off_t)((size_t)row_id * row_bytes_);
            const engram_window win = direct_window(row_off, row_bytes_, direct_align_);
            ops[j].off = (uint64_t)win.offset;
            ops[j].len = (uint32_t)win.length;
            deltas[j] = win.delta;
        }
        std::string err;
        if (!uring_->read_batch(ops.data(), (int)count, direct_fd_, res, err)) {
            if (!logged_disable) {
                si::logf("[%s] engram io: io_uring batch failed (%s); falling back to pread/mmap\n", tag,
                         err.c_str());
                logged_disable = true;
            }
            uring_ok_.store(false, std::memory_order_release);
            active_uring_.store(false, std::memory_order_release);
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
                dequantize_row(type_, raw, out + (size_t)out_slot[k] * out_stride, K_);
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
                si::logf("[%s] engram io: O_DIRECT read rejected; falling back to pread/mmap\n", tag);
                logged_disable = true;
            }
            uring_ok_.store(false, std::memory_order_release);
            active_uring_.store(false, std::memory_order_release);
        }
        pos += count;
    }
    (void)hd;
    if (!fallback.empty()) {
        load_buffered(rows, out, out_slot, fallback, out_stride);
    }
}

void engram_cache::install_rows(const std::vector<int64_t> & rows, const float * src,
                                const std::vector<int> & src_slot, size_t src_stride) {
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
        std::memcpy(row_.data() + (size_t)slot * hd, src + (size_t)src_slot[k] * src_stride,
                    hd * sizeof(float));
        tag_[(size_t)slot] = row_id;
    }
}

void engram_cache::prefetch(const int32_t * rows, int n_rows) {
    if (!ready() || !rows || n_rows <= 0 || fd_ < 0 || !options_.prefetch) {
        return;
    }
    std::vector<int64_t> uniq;
    std::vector<int> src_slot;
    if (using_uring() && cap_ > 0) {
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
        load_unique_rows(uniq, tmp.data(), src_slot, row_floats_);
        install_rows(uniq, tmp.data(), src_slot, row_floats_);
        return;
    }
    if (using_uring() && cap_ == 0) {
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

void engram_cache::gather(const int32_t * rows, int n_rows, float * out, int out_stride_floats) {
    if (!ready() || !rows || !out || n_rows <= 0) {
        return;
    }
    const size_t hd = row_floats_;
    const size_t stride = out_stride_floats > 0 ? (size_t)out_stride_floats : hd;
    const uint32_t mask = cap_ > 0 ? (uint32_t)(cap_ - 1) : 0;
    std::vector<int> miss_idx;
    miss_idx.reserve((size_t)n_rows);

    bool did_parallel_hits = false;
    if (cap_ > 0 && options_.hit_threads > 1 && n_rows >= options_.hit_min_rows) {
        const int nthr = std::min(options_.hit_threads, n_rows);
        if (nthr > 1) {
            did_parallel_hits = true;
            std::shared_lock<std::shared_mutex> lock(cache_mu_);
            std::vector<unsigned char> missed((size_t)n_rows, 0);
            si::par(nthr, [&](int tid) {
                for (int i = tid; i < n_rows; i += nthr) {
                    const int64_t row_id = rows[i];
                    if (row_id >= 0) {
                        const uint32_t slot = (uint32_t)row_id & mask;
                        if (tag_[(size_t)slot] == row_id) {
                            std::memcpy(out + (size_t)i * stride, row_.data() + (size_t)slot * hd,
                                        hd * sizeof(float));
                            continue;
                        }
                    }
                    missed[(size_t)i] = 1;
                }
            });
            size_t hit_count = 0;
            for (int i = 0; i < n_rows; i++) {
                if (missed[(size_t)i]) {
                    miss_idx.push_back(i);
                } else {
                    hit_count++;
                }
            }
            if (hit_count > 0) {
                hits_.fetch_add(hit_count, std::memory_order_relaxed);
            }
        }
    }

    if (!did_parallel_hits) {
        // Pass 1: cache hits only.  A shared lock keeps concurrent installs
        // from replacing a slot while it is copied; misses are resolved below.
        std::shared_lock<std::shared_mutex> lock(cache_mu_);
        size_t hit_count = 0;
        for (int i = 0; i < n_rows; i++) {
            const int64_t row_id = rows[i];
            if (row_id >= 0 && cap_ > 0) {
                const uint32_t slot = (uint32_t)row_id & mask;
                if (tag_[(size_t)slot] == row_id) {
                    std::memcpy(out + (size_t)i * stride, row_.data() + (size_t)slot * hd,
                                hd * sizeof(float));
                    hit_count++;
                    continue;
                }
            }
            miss_idx.push_back(i);
        }
        if (hit_count > 0) {
            hits_.fetch_add(hit_count, std::memory_order_relaxed);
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
            std::memset(out + (size_t)idx * stride, 0, hd * sizeof(float));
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
        static const bool sort_io = si::env::i32("PF_ENGRAM_SORT_IO", 1) != 0;
        if (sort_io && uniq_rows.size() > 1) {
            // Read unique table rows in ascending file-offset order; the
            // destination slots stay in query order so duplicate copies and
            // the direct-mapped cache install loop keep their exact semantics.
            std::vector<size_t> ord(uniq_rows.size());
            std::iota(ord.begin(), ord.end(), (size_t)0);
            std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return uniq_rows[a] < uniq_rows[b]; });
            std::vector<int64_t> srows(uniq_rows.size());
            std::vector<int> sout(uniq_rows.size());
            for (size_t i = 0; i < ord.size(); i++) {
                srows[i] = uniq_rows[ord[i]];
                sout[i] = uniq_out[ord[i]];
            }
            load_unique_rows(srows, out, sout, stride);
        } else {
            load_unique_rows(uniq_rows, out, uniq_out, stride);
        }
        for (const auto & d : dups) {
            std::memcpy(out + (size_t)d.first * stride, out + (size_t)d.second * stride, hd * sizeof(float));
        }
        // Install after every row is resolved.  Keep the original miss order
        // so direct-mapped collisions end with the same slot owner as the
        // serial install loop (duplicates simply write the same value).
        if (cap_ > 0) {
            std::unique_lock<std::shared_mutex> lock(cache_mu_);
            for (int idx : miss_idx) {
                const int64_t row_id = rows[idx];
                if (row_id < 0) {
                    continue;
                }
                const uint32_t slot = (uint32_t)row_id & mask;
                std::memcpy(row_.data() + (size_t)slot * hd, out + (size_t)idx * stride,
                            hd * sizeof(float));
                tag_[(size_t)slot] = row_id;
            }
        }
    }
}

} // namespace si
