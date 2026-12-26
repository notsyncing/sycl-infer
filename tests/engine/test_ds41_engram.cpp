// Hermetic tests for the DeepSeek-V4.1-Flash Engram cache: option/MB
// resolution, O_DIRECT window alignment, the io_uring+O_DIRECT batch path when
// the kernel supports it, and the pread/mmap fallbacks.  No GPU, no model.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "arch/deepseek41/engram_cache.h"
#include "quant.h"

using namespace si;

static int g_fail = 0;

#define CHECK(cond, what)                                                                                              \
    do {                                                                                                               \
        if (cond) {                                                                                                    \
            printf("  ok       %s\n", what);                                                                           \
        } else {                                                                                                       \
            fprintf(stderr, "FAIL %s\n", what);                                                                        \
            g_fail++;                                                                                                  \
        }                                                                                                              \
    } while (0)

static void clear_env() {
    const char * names[] = {
        "PF_DS41_ENGRAM_MB",       "PF_DS41_ENGRAM_THREADS",      "PF_DS41_ENGRAM_PREAD",
        "PF_DS41_ENGRAM_PREFETCH", "PF_DS41_ENGRAM_DONTNEED",     "PF_DS41_ENGRAM_MLOCK",
        "PF_DS41_ENGRAM_IOURING",  "PF_DS41_ENGRAM_DIRECT",      "PF_DS41_ENGRAM_IOURING_DEPTH",
        "PF_DS41_ENGRAM_IO_AUTO",
    };
    for (const char * n : names) {
        unsetenv(n);
    }
}

static std::string make_table_file(size_t rows, size_t row_bytes, std::vector<float> & expected) {
    char tmpl[] = "/tmp/ds41_engram_XXXXXX";
    const char * dir = mkdtemp(tmpl);
    if (!dir) {
        return {};
    }
    const std::string path = std::string(dir) + "/table.bin";
    std::vector<uint8_t> bytes(rows * row_bytes, 0);
    expected.assign(rows * 256, 0.f);
    for (size_t r = 0; r < rows; r++) {
        block_q5_K blk {};
        blk.d = ggml_float_to_half(0.5f);
        blk.dmin = ggml_float_to_half(0.25f);
        for (size_t i = 0; i < K_SCALE_SIZE; i++) {
            blk.scales[i] = (uint8_t)(0x13u * (unsigned)(r + 1) + (unsigned)(i * 17u));
        }
        for (size_t i = 0; i < sizeof(blk.qh); i++) {
            blk.qh[i] = (uint8_t)(0x5au ^ (unsigned)(r * 31u + i * 7u));
        }
        for (size_t i = 0; i < sizeof(blk.qs); i++) {
            blk.qs[i] = (uint8_t)(0xa3u + (unsigned)(r * 13u + i * 5u));
        }
        static_assert(sizeof(block_q5_K) == 176, "Q5_K row size");
        std::memcpy(bytes.data() + r * row_bytes, &blk, sizeof(blk));
        dequantize_row(GGML_TYPE_Q5_K, bytes.data() + r * row_bytes, expected.data() + r * 256, 256);
    }
    const int fd = open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        return {};
    }
    const size_t total = bytes.size();
    size_t done = 0;
    while (done < total) {
        const ssize_t n = write(fd, bytes.data() + done, total - done);
        if (n <= 0) {
            close(fd);
            return {};
        }
        done += (size_t)n;
    }
    close(fd);
    return path;
}

static bool open_table_model(const std::string & path, model & m, wt & tab, size_t rows) {
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return false;
    }
    struct stat st {};
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return false;
    }
    const size_t size = (size_t)st.st_size;
    void * base = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        return false;
    }
    m.gguf.map_base = base;
    m.gguf.map_size = size;
    m.gguf.data_offset = 0;
    gguf_file::shard_t sh;
    sh.fd = fd;
    sh.base = base;
    sh.size = size;
    sh.data_offset = 0;
    m.gguf.shards.push_back(sh);
    tab.data = base;
    tab.type = GGML_TYPE_Q5_K;
    tab.K = 256;
    tab.N = (int32_t)rows;
    return true;
}

static double check_rows(const float * out, const std::vector<int32_t> & rows, const std::vector<float> & expected,
                         const char * label) {
    double max_diff = 0.0;
    for (size_t i = 0; i < rows.size(); i++) {
        for (int d = 0; d < 256; d++) {
            const float want = rows[i] < 0 ? 0.f : expected[(size_t)rows[i] * 256 + (size_t)d];
            const double diff = std::fabs((double)out[i * 256 + (size_t)d] - (double)want);
            if (diff > max_diff) {
                max_diff = diff;
            }
        }
    }
    const std::string what = std::string(label) + " max|diff|=" + std::to_string(max_diff);
    CHECK(max_diff == 0.0, what.c_str());
    return max_diff;
}

int main() {
    printf("ds41 engram cache\n");

    // ---- option and MB resolution ---------------------------------------
    clear_env();
    CHECK(ds41_engram_cache::resolve_ram_mb(32768) == 32768u,
          "profile 32768 MiB tier is the default when PF_DS41_ENGRAM_MB is unset");
    setenv("PF_DS41_ENGRAM_MB", "1234", 1);
    CHECK(ds41_engram_cache::resolve_ram_mb(32768) == 1234u, "PF_DS41_ENGRAM_MB overrides the profile default");
    setenv("PF_DS41_ENGRAM_MB", "-1", 1);
    CHECK(ds41_engram_cache::resolve_ram_mb(32768) == 32768u, "a negative override keeps the profile default");
    setenv("PF_DS41_ENGRAM_MB", "0", 1);
    CHECK(ds41_engram_cache::resolve_ram_mb(32768) == 0u, "0 disables the RAM tier");
    clear_env();

    {
        const ds41_engram_options o = ds41_engram_cache::options_from_env(4);
        CHECK(o.pread && !o.prefetch && o.dontneed && !o.mlock && o.direct &&
                      o.io_policy == engram_io_policy::autoselect && !o.table_resident_at_load,
              "defaults: auto IO, pread/direct on, prefetch/mlock off");
        CHECK(o.threads == 4 && o.uring_depth == 128, "default threads and io_uring depth");
    }
    setenv("PF_DS41_ENGRAM_IOURING", "0", 1);
    {
        const ds41_engram_options o = ds41_engram_cache::options_from_env(4);
        CHECK(o.io_policy == engram_io_policy::pread, "PF_DS41_ENGRAM_IOURING=0 forces pread");
    }
    setenv("PF_DS41_ENGRAM_IOURING", "1", 1);
    {
        const ds41_engram_options o = ds41_engram_cache::options_from_env(4);
        CHECK(o.io_policy == engram_io_policy::uring, "PF_DS41_ENGRAM_IOURING=1 forces uring");
    }
    unsetenv("PF_DS41_ENGRAM_IOURING");
    setenv("PF_DS41_ENGRAM_IO_AUTO", "0", 1);
    {
        const ds41_engram_options o = ds41_engram_cache::options_from_env(4);
        CHECK(o.io_policy == engram_io_policy::uring, "PF_DS41_ENGRAM_IO_AUTO=0 keeps the legacy uring default");
    }
    setenv("PF_DS41_ENGRAM_IOURING", "0", 1);
    {
        const ds41_engram_options o = ds41_engram_cache::options_from_env(4);
        CHECK(o.io_policy == engram_io_policy::pread, "explicit IOURING beats IO_AUTO");
    }
    unsetenv("PF_DS41_ENGRAM_IOURING");
    unsetenv("PF_DS41_ENGRAM_IO_AUTO");
    setenv("PF_DS41_ENGRAM_PREAD", "0", 1);
    setenv("PF_DS41_ENGRAM_PREFETCH", "1", 1);
    setenv("PF_DS41_ENGRAM_DONTNEED", "0", 1);
    setenv("PF_DS41_ENGRAM_MLOCK", "1", 1);
    setenv("PF_DS41_ENGRAM_IOURING", "0", 1);
    setenv("PF_DS41_ENGRAM_DIRECT", "0", 1);
    setenv("PF_DS41_ENGRAM_IOURING_DEPTH", "4096", 1);
    {
        const ds41_engram_options o = ds41_engram_cache::options_from_env(64);
        CHECK(!o.pread && o.prefetch && !o.dontneed && o.mlock && !o.direct &&
                      o.io_policy == engram_io_policy::pread,
              "env switches parse");
        CHECK(o.threads == 16 && o.uring_depth == 1024, "thread and depth clamps");
    }
    clear_env();

    // ---- O_DIRECT geometry ---------------------------------------------
    CHECK(ds41_engram_cache::align_for_block_size(0) == 4096u, "missing st_blksize defaults to 4096");
    CHECK(ds41_engram_cache::align_for_block_size(512) == 4096u, "512-byte block maps to 4096 alignment");
    CHECK(ds41_engram_cache::align_for_block_size(4096) == 4096u, "4096 block keeps 4096 alignment");
    CHECK(ds41_engram_cache::align_for_block_size(4097) == 8192u, "non-power-of-two block rounds up");
    CHECK(ds41_engram_cache::align_for_block_size(65536) == 65536u, "large block size is preserved");
    {
        const ds41_engram_window w = ds41_engram_cache::direct_window(0, 176, 4096);
        CHECK(w.offset == 0 && w.delta == 0 && w.length == 4096, "row 0 window");
    }
    {
        const ds41_engram_window w = ds41_engram_cache::direct_window(176 * 31, 176, 4096);
        CHECK(w.offset == 4096 && w.delta == 1360 && w.length == 4096 && w.offset % 4096 == 0 &&
                  w.length % 4096 == 0,
              "misaligned 176-byte row gets an aligned window");
        CHECK(w.delta + 176 <= w.length, "window covers the row");
    }
    {
        const ds41_engram_window w = ds41_engram_cache::direct_window(4095, 176, 4096);
        CHECK(w.offset == 0 && w.delta == 4095 && w.length == 8192, "row crossing a block boundary");
    }
    {
        const ds41_engram_window w = ds41_engram_cache::direct_window(4096, 176, 4096);
        CHECK(w.offset == 4096 && w.delta == 0 && w.length == 4096, "already aligned row keeps one block");
    }

    // ---- synthetic Q5_K table: gather, cache, prefetch, fallbacks -------
    const size_t rows = 32;
    std::vector<float> expected;
    const std::string path = make_table_file(rows, 176, expected);
    if (path.empty()) {
        printf("test_ds41_engram: failed to create temp table\n");
        return 1;
    }
    model m;
    wt tab;
    if (!open_table_model(path, m, tab, rows)) {
        printf("test_ds41_engram: failed to map temp table\n");
        return 1;
    }

    const std::vector<int32_t> hit_rows = {31, 3, 3, -1, 0, 22, 23, 17, 2, 23};
    const double cache_budget_mb = 1.0;
    {
        clear_env();
        setenv("PF_DS41_ENGRAM_IOURING", "1", 1);
        ds41_engram_cache cache;
        cache.init(m, tab, 256, ds41_engram_cache::resolve_ram_mb((size_t)cache_budget_mb), 4);
        CHECK(cache.ready() && cache.capacity_rows() == 1024u, "1 MiB budget clamps to the 1024-row floor");
        printf("  direct path: uring=%d direct=%d fixed=%d mode=%s\n", (int)cache.uring_ready(),
               (int)cache.direct_ready(), (int)cache.fixed_buffers(), cache.io_mode());
        if (cache.uring_ready()) {
            CHECK(cache.direct_ready(), "io_uring path owns an O_DIRECT fd");
        }

        std::vector<float> out(hit_rows.size() * 256);
        cache.gather(hit_rows.data(), (int)hit_rows.size(), out.data());
        check_rows(out.data(), hit_rows, expected, "first gather (direct or fallback)");
        CHECK(cache.hits() == 0 && cache.misses() == hit_rows.size(), "first gather counts all misses");

        std::fill(out.begin(), out.end(), 0.f);
        cache.gather(hit_rows.data(), (int)hit_rows.size(), out.data());
        check_rows(out.data(), hit_rows, expected, "second gather cache hits");
        CHECK(cache.hits() == 9 && cache.misses() == hit_rows.size() + 1, "second gather hits 9 rows and misses -1");

        // Prefetch: the direct path loads/installs in a batch, fadvise only warms.
        setenv("PF_DS41_ENGRAM_PREFETCH", "1", 1);
        // Re-init with prefetch enabled so options_.prefetch is on.
        cache.init(m, tab, 256, 1, 4);
        const std::vector<int32_t> pf_rows = {5, 7, 9, 7};
        const bool direct_prefetch = cache.uring_ready();
        const size_t h0 = cache.hits(), m0 = cache.misses();
        cache.prefetch(pf_rows.data(), (int)pf_rows.size());
        std::vector<float> pf_out(pf_rows.size() * 256);
        cache.gather(pf_rows.data(), (int)pf_rows.size(), pf_out.data());
        check_rows(pf_out.data(), pf_rows, expected, "prefetch followed by gather");
        if (direct_prefetch) {
            CHECK(cache.hits() == h0 + pf_rows.size() && cache.misses() == m0,
                  "direct prefetch installs rows before gather");
        } else {
            CHECK(cache.misses() == m0 + pf_rows.size(), "fallback prefetch leaves rows as misses");
        }
        cache.release();
    }
    clear_env();

    // ---- static auto selection and forced pread / mmap fallbacks ---------
    {
        // Default auto + a RAM tier that covers the small test table (1024
        // rows >= 32) resolves to buffered pread, matching the resident tier.
        clear_env();
        ds41_engram_cache cache;
        cache.init(m, tab, 256, 1, 4);
        CHECK(cache.capacity_rows() >= rows, "1 MiB test tier covers the 32-row table");
        CHECK(std::strcmp(cache.io_mode(), "pread") == 0 && !cache.uring_ready() && !cache.direct_ready(),
              "auto full-RAM table selects pread");
        std::vector<float> out(hit_rows.size() * 256);
        cache.gather(hit_rows.data(), (int)hit_rows.size(), out.data());
        check_rows(out.data(), hit_rows, expected, "auto full-RAM gather");
        cache.release();
    }
    {
        // Default auto + disk tier (cap=0 < rows): io_uring when available,
        // else pread, i.e. the historical disk-backed behavior.
        clear_env();
        setenv("PF_DS41_ENGRAM_MB", "0", 1);
        ds41_engram_cache cache;
        cache.init(m, tab, 256, 0, 4);
        printf("  auto disk-backed: uring=%d direct=%d mode=%s\n", (int)cache.uring_ready(),
               (int)cache.direct_ready(), cache.io_mode());
        if (cache.uring_ready()) {
            CHECK(cache.direct_ready() && std::strcmp(cache.io_mode(), "io_uring+O_DIRECT") == 0,
                  "auto disk-backed selects io_uring+O_DIRECT");
        } else {
            CHECK(std::strcmp(cache.io_mode(), "pread") == 0, "auto disk-backed falls back to pread");
        }
        std::vector<float> out(hit_rows.size() * 256);
        cache.gather(hit_rows.data(), (int)hit_rows.size(), out.data());
        check_rows(out.data(), hit_rows, expected, "auto disk-backed gather");
        cache.release();
    }
    {
        clear_env();
        setenv("PF_DS41_ENGRAM_IOURING", "0", 1);
        setenv("PF_DS41_ENGRAM_MB", "1", 1);
        ds41_engram_cache cache;
        cache.init(m, tab, 256, ds41_engram_cache::resolve_ram_mb(0), 4);
        CHECK(!cache.uring_ready() && !cache.direct_ready(), "PF_DS41_ENGRAM_IOURING=0 disables the direct path");
        CHECK(std::strcmp(cache.io_mode(), "pread") == 0, "io_uring off selects the pread path");
        std::vector<float> out(hit_rows.size() * 256);
        cache.gather(hit_rows.data(), (int)hit_rows.size(), out.data());
        check_rows(out.data(), hit_rows, expected, "pread fallback gather");
        cache.release();
    }
    {
        setenv("PF_DS41_ENGRAM_IOURING", "0", 1);
        setenv("PF_DS41_ENGRAM_DIRECT", "0", 1);
        ds41_engram_cache cache;
        cache.init(m, tab, 256, 1, 4);
        CHECK(!cache.uring_ready() && std::strcmp(cache.io_mode(), "pread") == 0,
              "PF_DS41_ENGRAM_DIRECT=0 disables the direct path");
        std::vector<float> out(hit_rows.size() * 256);
        cache.gather(hit_rows.data(), (int)hit_rows.size(), out.data());
        check_rows(out.data(), hit_rows, expected, "direct-off fallback gather");
        cache.release();
    }
    {
        setenv("PF_DS41_ENGRAM_IOURING", "0", 1);
        setenv("PF_DS41_ENGRAM_PREAD", "0", 1);
        ds41_engram_cache cache;
        cache.init(m, tab, 256, 1, 4);
        CHECK(!cache.uring_ready() && std::strcmp(cache.io_mode(), "mmap") == 0, "PREAD=0 selects mmap");
        std::vector<float> out(hit_rows.size() * 256);
        cache.gather(hit_rows.data(), (int)hit_rows.size(), out.data());
        check_rows(out.data(), hit_rows, expected, "mmap fallback gather");
        cache.release();
    }
    {
        // PREAD=0 alone (auto policy) keeps the mmap semantics.
        clear_env();
        setenv("PF_DS41_ENGRAM_PREAD", "0", 1);
        ds41_engram_cache cache;
        cache.init(m, tab, 256, 1, 4);
        CHECK(!cache.uring_ready() && !cache.direct_ready() && std::strcmp(cache.io_mode(), "mmap") == 0,
              "auto PREAD=0 keeps mmap");
        cache.release();
    }
    {
        clear_env();
        setenv("PF_DS41_ENGRAM_MLOCK", "1", 1);
        setenv("PF_DS41_ENGRAM_MB", "1", 1);
        ds41_engram_cache cache;
        cache.init(m, tab, 256, ds41_engram_cache::resolve_ram_mb(0), 4);
        std::vector<float> out(hit_rows.size() * 256);
        cache.gather(hit_rows.data(), (int)hit_rows.size(), out.data());
        check_rows(out.data(), hit_rows, expected, "mlock path gather");
        cache.release();
    }
    {
        clear_env();
        setenv("PF_DS41_ENGRAM_MB", "0", 1);
        ds41_engram_cache cache;
        cache.init(m, tab, 256, ds41_engram_cache::resolve_ram_mb(0), 4);
        CHECK(cache.ready() && cache.capacity_rows() == 0u, "PF_DS41_ENGRAM_MB=0 disables the RAM tier");
        std::vector<float> out(hit_rows.size() * 256);
        cache.gather(hit_rows.data(), (int)hit_rows.size(), out.data());
        check_rows(out.data(), hit_rows, expected, "no-cache gather");
        std::fill(out.begin(), out.end(), 0.f);
        cache.gather(hit_rows.data(), (int)hit_rows.size(), out.data());
        check_rows(out.data(), hit_rows, expected, "no-cache second gather");
        CHECK(cache.hits() == 0 && cache.misses() == 2 * hit_rows.size(), "no RAM tier never hits");
        cache.release();
    }
    clear_env();
    unlink(path.c_str());
    const std::string dir = path.substr(0, path.rfind('/'));
    if (!dir.empty()) {
        rmdir(dir.c_str());
    }
    printf("ds41 engram cache: %s\n", g_fail ? "FAIL" : "ok");
    return g_fail ? 1 : 0;
}
