// Hermetic tests for the shared Engram/PLE table cache (src/engine/engram_cache):
// direct-mapped collisions and install order, duplicate dedup, cap=0 disk tier,
// out stride, prefetch, static auto IO selection (full RAM / resident-at-load /
// explicit overrides / fallbacks), pread/mmap/io_uring fallbacks, parallel hit
// copy, worker dequant modes and stats.  No GPU, no model.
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

#include "engine/engram_cache.h"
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

static constexpr int kHeadDim = 256;
static constexpr size_t kRowBytes = 176; // Q5_K row for 256 values

static std::string make_table_file(size_t rows, std::vector<float> & expected) {
    const char * td = getenv("TMPDIR");
    const std::string root = (td && *td) ? td : "/tmp";
    char tmpl[4096];
    std::snprintf(tmpl, sizeof(tmpl), "%s/engram_cache_XXXXXX", root.c_str());
    const char * dir = mkdtemp(tmpl);
    if (!dir) {
        return {};
    }
    const std::string path = std::string(dir) + "/table.bin";
    std::vector<uint8_t> bytes(rows * kRowBytes, 0);
    expected.assign(rows * (size_t)kHeadDim, 0.f);
    for (size_t r = 0; r < rows; r++) {
        block_q5_K blk {};
        blk.d = ggml_float_to_half(0.5f);
        blk.dmin = ggml_float_to_half(0.25f);
        for (size_t i = 0; i < K_SCALE_SIZE; i++) {
            blk.scales[i] = (uint8_t)(0x17u * (unsigned)(r + 1) + (unsigned)(i * 19u));
        }
        for (size_t i = 0; i < sizeof(blk.qh); i++) {
            blk.qh[i] = (uint8_t)(0x5au ^ (unsigned)(r * 29u + i * 7u));
        }
        for (size_t i = 0; i < sizeof(blk.qs); i++) {
            blk.qs[i] = (uint8_t)(0xa3u + (unsigned)(r * 13u + i * 5u));
        }
        static_assert(sizeof(block_q5_K) == kRowBytes, "Q5_K row size");
        std::memcpy(bytes.data() + r * kRowBytes, &blk, sizeof(blk));
        dequantize_row(GGML_TYPE_Q5_K, bytes.data() + r * kRowBytes, expected.data() + r * kHeadDim, kHeadDim);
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

static bool open_table_model(const std::string & path, model & m, wt & tab, size_t rows, bool with_shard) {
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
    if (with_shard) {
        gguf_file::shard_t sh;
        sh.fd = fd;
        sh.base = base;
        sh.size = size;
        sh.data_offset = 0;
        m.gguf.shards.push_back(sh);
    } else {
        close(fd);
    }
    tab.data = base;
    tab.type = GGML_TYPE_Q5_K;
    tab.K = kHeadDim;
    tab.N = (int32_t)rows;
    return true;
}

static void check_rows_stride(const float * out, size_t stride, int n_rows, const std::vector<int32_t> & rows,
                              const std::vector<float> & expected, const char * label) {
    double max_diff = 0.0;
    for (int i = 0; i < n_rows; i++) {
        for (int d = 0; d < kHeadDim; d++) {
            const float want = rows[(size_t)i] < 0 ? 0.f : expected[(size_t)rows[(size_t)i] * kHeadDim + (size_t)d];
            const double diff = std::fabs((double)out[(size_t)i * stride + (size_t)d] - (double)want);
            if (diff > max_diff) {
                max_diff = diff;
            }
        }
    }
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s max|diff|=%.9g", label, max_diff);
    CHECK(max_diff == 0.0, buf);
}

static void check_rows(const float * out, int n_rows, const std::vector<int32_t> & rows,
                       const std::vector<float> & expected, const char * label) {
    check_rows_stride(out, kHeadDim, n_rows, rows, expected, label);
}

static engram_options base_opts() {
    engram_options o;
    o.log_tag = "test";
    o.io_policy = engram_io_policy::pread;
    o.direct = true;
    o.pread = true;
    o.clamp_ram = false;
    o.hit_threads = 1;
    return o;
}

int main() {
    printf("shared engram cache\n");
    const size_t rows = 4096;
    std::vector<float> expected;
    const std::string path = make_table_file(rows, expected);
    if (path.empty()) {
        printf("test_engram_cache: failed to create temp table\n");
        return 1;
    }
    model m;
    wt tab;
    if (!open_table_model(path, m, tab, rows, true)) {
        printf("test_engram_cache: failed to map temp table\n");
        return 1;
    }
    model m_nofd;
    m_nofd.gguf.map_base = nullptr;
    m_nofd.gguf.map_size = 0;

    // Geometry helpers and option defaults.
    CHECK(engram_cache::align_for_block_size(0) == 4096u, "missing st_blksize defaults to 4096");
    CHECK(engram_cache::align_for_block_size(4097) == 8192u, "non-power-of-two block rounds up");
    {
        const engram_options d;
        CHECK(d.pread && d.direct && d.dontneed && !d.prefetch && !d.mlock && d.clamp_ram &&
                      d.io_policy == engram_io_policy::autoselect && !d.table_resident_at_load,
              "default options are auto IO with the shared cache defaults");
        const engram_window w = engram_cache::direct_window(176 * 31, 176, 4096);
        CHECK(w.offset == 4096 && w.delta == 1360 && w.length == 4096 && w.offset % 4096 == 0 &&
                      w.length % 4096 == 0,
              "misaligned row gets an aligned O_DIRECT window");
    }

    // ---- static auto IO policy selection ---------------------------------
    {
        // Disk-backed table (RAM tier smaller than the table): auto selects
        // io_uring+O_DIRECT when available, else pread.
        engram_options o = base_opts();
        o.io_policy = engram_io_policy::autoselect;
        o.table_resident_at_load = false;
        engram_cache cache;
        cache.init(m, tab, kHeadDim, 1, o);
        printf("  auto disk-backed: uring=%d direct=%d mode=%s\n", (int)cache.uring_ready(),
               (int)cache.direct_ready(), cache.io_mode());
        if (cache.uring_ready()) {
            CHECK(cache.direct_ready() && std::strcmp(cache.io_mode(), "io_uring+O_DIRECT") == 0,
                  "auto disk-backed selects io_uring+O_DIRECT");
        } else {
            CHECK(std::strcmp(cache.io_mode(), "pread") == 0, "auto disk-backed falls back to pread");
        }
        const std::vector<int32_t> r = {3, 100, -1, 3, 4095};
        std::vector<float> out(r.size() * kHeadDim);
        cache.gather(r.data(), (int)r.size(), out.data());
        check_rows(out.data(), (int)r.size(), r, expected, "auto disk-backed gather");

        // Full-table RAM tier: auto selects buffered pread without setup.
        o.table_resident_at_load = false;
        cache.init(m, tab, kHeadDim, 8, o);
        CHECK(cache.capacity_rows() >= rows, "8 MiB tier covers the 4096-row test table");
        CHECK(std::strcmp(cache.io_mode(), "pread") == 0 && !cache.uring_ready() && !cache.direct_ready(),
              "auto full-RAM table selects pread");
        cache.gather(r.data(), (int)r.size(), out.data());
        check_rows(out.data(), (int)r.size(), r, expected, "auto full-RAM gather");

        // Caller-declared resident-at-load (e.g. arch prefault) with a small
        // RAM tier also selects buffered pread and never opens O_DIRECT.
        o.table_resident_at_load = true;
        cache.init(m, tab, kHeadDim, 1, o);
        CHECK(std::strcmp(cache.io_mode(), "pread") == 0 && !cache.uring_ready() && !cache.direct_ready(),
              "auto table_resident_at_load selects pread");
        cache.gather(r.data(), (int)r.size(), out.data());
        check_rows(out.data(), (int)r.size(), r, expected, "auto resident-at-load gather");

        // Explicit uring overrides the resident hint.
        o.io_policy = engram_io_policy::uring;
        o.table_resident_at_load = true;
        cache.init(m, tab, kHeadDim, 1, o);
        if (cache.uring_ready()) {
            CHECK(cache.direct_ready() && std::strcmp(cache.io_mode(), "io_uring+O_DIRECT") == 0,
                  "explicit uring ignores table_resident_at_load");
        } else {
            CHECK(std::strcmp(cache.io_mode(), "pread") == 0, "explicit uring failure falls back to pread");
        }
        cache.gather(r.data(), (int)r.size(), out.data());
        check_rows(out.data(), (int)r.size(), r, expected, "explicit uring resident-hint gather");

        // Auto disk-backed with O_DIRECT disabled falls back cleanly to pread.
        o.io_policy = engram_io_policy::autoselect;
        o.table_resident_at_load = false;
        o.direct = false;
        cache.init(m, tab, kHeadDim, 1, o);
        CHECK(std::strcmp(cache.io_mode(), "pread") == 0 && !cache.uring_ready() && !cache.direct_ready(),
              "auto without O_DIRECT falls back to pread");
        cache.gather(r.data(), (int)r.size(), out.data());
        check_rows(out.data(), (int)r.size(), r, expected, "auto no-direct fallback gather");

        // Explicit pread=0 keeps mmap for both auto and explicit uring.
        o = base_opts();
        o.pread = false;
        o.io_policy = engram_io_policy::autoselect;
        o.table_resident_at_load = true;
        cache.init(m, tab, kHeadDim, 1, o);
        CHECK(std::strcmp(cache.io_mode(), "mmap") == 0 && !cache.uring_ready() && !cache.direct_ready(),
              "auto PREAD=0 selects mmap even with resident hint");
        o.io_policy = engram_io_policy::uring;
        cache.init(m, tab, kHeadDim, 1, o);
        CHECK(std::strcmp(cache.io_mode(), "mmap") == 0 && !cache.uring_ready() && !cache.direct_ready(),
              "explicit uring PREAD=0 keeps legacy mmap");
        cache.gather(r.data(), (int)r.size(), out.data());
        check_rows(out.data(), (int)r.size(), r, expected, "auto/uring pread-disabled mmap gather");
    }

    // ---- direct-mapped collisions + duplicate dedup + stats ---------------
    {
        engram_cache cache;
        cache.init(m, tab, kHeadDim, 1, base_opts());
        CHECK(cache.ready() && cache.capacity_rows() == 1024u, "1 MiB budget clamps to the 1024-row floor");
        CHECK(std::strcmp(cache.io_mode(), "pread") == 0, "io_uring off selects pread");
        CHECK(!cache.uring_ready() && !cache.direct_ready(), "no direct fd when io_uring is off");

        const std::vector<int32_t> rows1 = {3, 1027, 3, -1, 0, 2051};
        std::vector<float> out(rows1.size() * kHeadDim);
        cache.gather(rows1.data(), (int)rows1.size(), out.data());
        check_rows(out.data(), (int)rows1.size(), rows1, expected, "collision gather");
        CHECK(cache.hits() == 0 && cache.misses() == rows1.size(), "first gather counts all misses");

        std::fill(out.begin(), out.end(), 0.f);
        cache.gather(rows1.data(), (int)rows1.size(), out.data());
        check_rows(out.data(), (int)rows1.size(), rows1, expected, "second collision gather");
        // Slot 3 ends owned by 2051; row 0 hits.  All colliding rows re-read,
        // duplicates (3 twice) and -1 are misses; install order restores 3 last.
        CHECK(cache.hits() == 2 && cache.misses() == rows1.size() + 4,
              "second gather hits only the current slot owners (2) and counts 4 misses");

        std::vector<float> out2(2 * kHeadDim);
        const std::vector<int32_t> rows2 = {2051, 3};
        cache.gather(rows2.data(), 2, out2.data());
        check_rows(out2.data(), 2, rows2, expected, "collision ownership after reinstall");
        CHECK(cache.hits() == 3 && cache.misses() == 11,
              "third gather hits the current slot owner (3) and misses 2051");

        // Reversed order: 3 misses and installs last, taking back slot 3.
        const std::vector<int32_t> rows3 = {2051, 3};
        cache.gather(rows3.data(), 2, out2.data());
        check_rows(out2.data(), 2, rows3, expected, "collision order reversal");
        CHECK(cache.hits() == 4 && cache.misses() == 12, "reversed scan hits 2051 and misses 3");
        const std::vector<int32_t> rows4 = {3};
        std::vector<float> out3(kHeadDim);
        cache.gather(rows4.data(), 1, out3.data());
        check_rows(out3.data(), 1, rows4, expected, "last miss order owns the slot");
        CHECK(cache.hits() == 5 && cache.misses() == 12, "slot owner hits after collision reversal");
    }

    // ---- duplicate dedup on a fresh cache --------------------------------
    {
        engram_cache cache;
        cache.init(m, tab, kHeadDim, 1, base_opts());
        const std::vector<int32_t> rows = {7, 7, 7, 7};
        std::vector<float> out(rows.size() * kHeadDim);
        cache.gather(rows.data(), 4, out.data());
        check_rows(out.data(), 4, rows, expected, "duplicate miss gather");
        CHECK(cache.hits() == 0 && cache.misses() == 4, "duplicates count as misses but load once");
        cache.gather(rows.data(), 4, out.data());
        check_rows(out.data(), 4, rows, expected, "duplicate hit gather");
        CHECK(cache.hits() == 4 && cache.misses() == 4, "duplicates hit after install");
    }

    // ---- cap=0 disk tier --------------------------------------------------
    {
        engram_options o = base_opts();
        engram_cache cache;
        cache.init(m, tab, kHeadDim, 0, o);
        CHECK(cache.ready() && cache.capacity_rows() == 0u, "ram_mb=0 keeps the disk-tier cache ready");
        const std::vector<int32_t> rows0 = {11, 12, 11, -1, 0, 11};
        std::vector<float> out(rows0.size() * kHeadDim);
        cache.gather(rows0.data(), (int)rows0.size(), out.data());
        check_rows(out.data(), (int)rows0.size(), rows0, expected, "cap=0 pread gather");
        CHECK(cache.hits() == 0 && cache.misses() == rows0.size(), "cap=0 never installs or hits");
        cache.gather(rows0.data(), (int)rows0.size(), out.data());
        check_rows(out.data(), (int)rows0.size(), rows0, expected, "cap=0 second gather");
        CHECK(cache.hits() == 0 && cache.misses() == 2 * rows0.size(), "cap=0 stays all misses");
    }

    // ---- out_stride -------------------------------------------------------
    {
        engram_cache cache;
        cache.init(m, tab, kHeadDim, 1, base_opts());
        const size_t stride = (size_t)kHeadDim + 17;
        const std::vector<int32_t> rows = {11, 12, -1, 11, 2051};
        std::vector<float> out(rows.size() * stride, 1234.5f);
        cache.gather(rows.data(), (int)rows.size(), out.data(), (int)stride);
        check_rows_stride(out.data(), stride, (int)rows.size(), rows, expected, "out_stride gather");
        bool gaps_ok = true;
        for (size_t i = 0; i < rows.size(); i++) {
            for (size_t d = kHeadDim; d < stride; d++) {
                if (out[i * stride + d] != 1234.5f) {
                    gaps_ok = false;
                }
            }
        }
        CHECK(gaps_ok, "out_stride leaves the inter-row padding untouched");
    }

    // ---- prefetch on the buffered fallback -------------------------------
    {
        engram_options o = base_opts();
        o.prefetch = true;
        engram_cache cache;
        cache.init(m, tab, kHeadDim, 1, o);
        const std::vector<int32_t> pf = {5, 7, 9, 7};
        cache.prefetch(pf.data(), (int)pf.size());
        CHECK(cache.hits() == 0 && cache.misses() == 0, "fadvise prefetch does not touch RAM stats");
        std::vector<float> out(pf.size() * kHeadDim);
        cache.gather(pf.data(), (int)pf.size(), out.data());
        check_rows(out.data(), (int)pf.size(), pf, expected, "prefetch then gather");
        CHECK(cache.misses() == pf.size(), "buffered prefetch leaves rows as cache misses");
    }

    // ---- io_uring direct path and its prefetch ---------------------------
    {
        engram_options o = base_opts();
        o.io_policy = engram_io_policy::uring;
        o.direct = true;
        o.prefetch = true;
        engram_cache cache;
        cache.init(m, tab, kHeadDim, 1, o);
        printf("  direct path: uring=%d direct=%d fixed=%d mode=%s\n", (int)cache.uring_ready(),
               (int)cache.direct_ready(), (int)cache.fixed_buffers(), cache.io_mode());
        if (cache.uring_ready()) {
            CHECK(cache.direct_ready(), "io_uring path owns an O_DIRECT fd");
        }
        const std::vector<int32_t> pf = {5, 7, 9, 7};
        const bool direct = cache.uring_ready();
        cache.prefetch(pf.data(), (int)pf.size());
        std::vector<float> out(pf.size() * kHeadDim);
        cache.gather(pf.data(), (int)pf.size(), out.data());
        check_rows(out.data(), (int)pf.size(), pf, expected, "direct/fallback prefetch gather");
        if (direct) {
            CHECK(cache.hits() == pf.size() && cache.misses() == 0, "direct prefetch installs rows");
        } else {
            CHECK(cache.hits() == 0 && cache.misses() == pf.size(), "unavailable uring falls back to pread");
        }
    }

    // ---- io_uring unavailable / forced fallbacks -------------------------
    {
        engram_options o = base_opts();
        o.io_policy = engram_io_policy::uring;
        o.direct = false;
        engram_cache cache;
        cache.init(m, tab, kHeadDim, 1, o);
        CHECK(!cache.uring_ready() && std::strcmp(cache.io_mode(), "pread") == 0, "DIRECT=0 disables direct path");
        const std::vector<int32_t> r = {31, 3, -1, 0};
        std::vector<float> out(r.size() * kHeadDim);
        cache.gather(r.data(), (int)r.size(), out.data());
        check_rows(out.data(), (int)r.size(), r, expected, "direct-off fallback gather");
    }
    {
        engram_options o = base_opts();
        o.pread = false;
        engram_cache cache;
        cache.init(m, tab, kHeadDim, 1, o);
        CHECK(!cache.uring_ready() && std::strcmp(cache.io_mode(), "mmap") == 0, "PREAD=0 selects mmap");
        const std::vector<int32_t> r = {31, 3, -1, 0};
        std::vector<float> out(r.size() * kHeadDim);
        cache.gather(r.data(), (int)r.size(), out.data());
        check_rows(out.data(), (int)r.size(), r, expected, "mmap fallback gather");
    }
    {
        engram_options o = base_opts();
        o.io_policy = engram_io_policy::uring;
        o.direct = true;
        engram_cache cache;
        cache.init(m_nofd, tab, kHeadDim, 1, o);
        CHECK(!cache.uring_ready() && !cache.direct_ready() && std::strcmp(cache.io_mode(), "mmap") == 0,
              "unknown shard fd disables pread/io_uring and selects mmap");
        const std::vector<int32_t> r = {31, 3, -1, 0};
        std::vector<float> out(r.size() * kHeadDim);
        cache.gather(r.data(), (int)r.size(), out.data());
        check_rows(out.data(), (int)r.size(), r, expected, "no-fd mmap gather");
    }

    // ---- parallel hit copy (with out stride and mixed misses) -------------
    {
        engram_options o = base_opts();
        o.hit_threads = 4;
        o.hit_min_rows = 8;
        engram_cache cache;
        cache.init(m, tab, kHeadDim, 1, o);
        std::vector<int32_t> warm;
        for (int i = 0; i < 16; i++) {
            warm.push_back(i);
        }
        std::vector<float> wout(warm.size() * kHeadDim);
        cache.gather(warm.data(), (int)warm.size(), wout.data());
        check_rows(wout.data(), (int)warm.size(), warm, expected, "warm set for parallel hits");
        CHECK(cache.hits() == 0 && cache.misses() == warm.size(), "warm gather misses");

        std::vector<int32_t> hit_rows;
        for (int i = 0; i < 64; i++) {
            hit_rows.push_back(i % 16);
        }
        const size_t stride = (size_t)kHeadDim + 9;
        std::vector<float> hout(hit_rows.size() * stride, -7.f);
        cache.gather(hit_rows.data(), (int)hit_rows.size(), hout.data(), (int)stride);
        check_rows_stride(hout.data(), stride, (int)hit_rows.size(), hit_rows, expected, "parallel hit gather");
        CHECK(cache.hits() == 64 && cache.misses() == warm.size(), "parallel hit gather counts all hits");
        bool gaps_ok = true;
        for (size_t i = 0; i < hit_rows.size(); i++) {
            for (size_t d = kHeadDim; d < stride; d++) {
                if (hout[i * stride + d] != -7.f) {
                    gaps_ok = false;
                }
            }
        }
        CHECK(gaps_ok, "parallel hit copy respects out_stride padding");

        // Mixed parallel hit + miss pass through the same gather.
        std::vector<int32_t> mix;
        for (int i = 0; i < 12; i++) {
            mix.push_back(i);
        }
        mix.push_back(3000);
        mix.push_back(15);
        const size_t h0 = cache.hits(), m0 = cache.misses();
        std::vector<float> mout(mix.size() * kHeadDim);
        cache.gather(mix.data(), (int)mix.size(), mout.data());
        check_rows(mout.data(), (int)mix.size(), mix, expected, "parallel-hit mixed miss gather");
        CHECK(cache.hits() == h0 + 13 && cache.misses() == m0 + 1, "mixed gather counts 13 hits and 1 miss");
    }

    // ---- worker dequant modes, mincore, threads ---------------------------
    {
        engram_options o = base_opts();
        o.threads = 4;
        o.parallel_miss_min_rows = 8;
        engram_cache cache;
        cache.init(m, tab, kHeadDim, 1, o);
        std::vector<int32_t> r;
        for (int i = 0; i < 96; i++) {
            r.push_back(100 + ((i * 37) % 300));
        }
        std::vector<float> out(r.size() * kHeadDim);
        cache.gather(r.data(), (int)r.size(), out.data());
        check_rows(out.data(), (int)r.size(), r, expected, "parallel pread+dequant gather");
    }
    {
        engram_options o = base_opts();
        o.threads = 4;
        o.parallel_miss_min_rows = 8;
        o.parde = false;
        engram_cache cache;
        cache.init(m, tab, kHeadDim, 1, o);
        std::vector<int32_t> r;
        for (int i = 0; i < 96; i++) {
            r.push_back(200 + ((i * 53) % 300));
        }
        std::vector<float> out(r.size() * kHeadDim);
        cache.gather(r.data(), (int)r.size(), out.data());
        check_rows(out.data(), (int)r.size(), r, expected, "PARDEQ=0 serial-dequant gather");
    }
    {
        engram_options o = base_opts();
        o.mincore = true;
        o.threads = 4;
        o.parallel_miss_min_rows = 8;
        engram_cache cache;
        cache.init(m, tab, kHeadDim, 1, o);
        std::vector<int32_t> r = {41, 43, 47, 53, 59, 61, 67, 71, 73, 79};
        std::vector<float> out(r.size() * kHeadDim);
        cache.gather(r.data(), (int)r.size(), out.data());
        check_rows(out.data(), (int)r.size(), r, expected, "MINCORE path gather");
    }
    {
        engram_options o = base_opts();
        o.mlock = true;
        engram_cache cache;
        cache.init(m, tab, kHeadDim, 1, o);
        const std::vector<int32_t> r = {17, 18, 19};
        std::vector<float> out(r.size() * kHeadDim);
        cache.gather(r.data(), (int)r.size(), out.data());
        check_rows(out.data(), (int)r.size(), r, expected, "mlock path gather");
        cache.release();
    }

    unlink(path.c_str());
    const std::string dir = path.substr(0, path.rfind('/'));
    if (!dir.empty()) {
        rmdir(dir.c_str());
    }
    printf("shared engram cache: %s\n", g_fail ? "FAIL" : "ok");
    return g_fail ? 1 : 0;
}
