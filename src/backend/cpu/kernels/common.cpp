// ---------------------------------------------------------------------------
// Shared CPU kernel infrastructure: the persistent worker pool, the runtime
// ISA dispatch table (AVX2 / AVX-VNNI / AVX-512, selected from cpu_isa.h), the
// fused dequantized GEMV row, and the RMSNorm helpers used by more than one
// kernel file.
//
// Compiled with -fno-sycl (see CMakeLists), so <immintrin.h> and the target
// attributes are host-only.
// ---------------------------------------------------------------------------
#include "common.h"

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <thread>
#include <utility>
#include <vector>

#include <immintrin.h>

#include "cpu_isa.h"
#include "common/env.h"

namespace si {

namespace {

// CLI override (--cpu-threads); 0 = auto.  Read when the pool is first used.
int g_cpu_threads_override = 0;

// Number of physical cores, topology-agnostic (works on hybrid P/E parts and
// on uniform CPUs alike): count the distinct (physical id, core id) pairs in
// /proc/cpuinfo.  Returns 0 when the platform does not expose them (e.g. some
// ARM kernels), in which case the caller falls back to hardware_concurrency.
int detect_physical_cores() {
    FILE * f = fopen("/proc/cpuinfo", "r");
    if (!f) {
        return 0;
    }
    std::set<std::pair<int, int>> cores;
    char line[256];
    int phys = -1, core = -1;
    while (fgets(line, sizeof(line), f)) {
        if (line[0] == '\n' || line[0] == '\0') {
            if (phys >= 0 && core >= 0) {
                cores.insert({phys, core});
            }
            phys = core = -1;
            continue;
        }
        const char * colon;
        if (strncmp(line, "physical id", 11) == 0 && (colon = strchr(line, ':')) != nullptr) {
            phys = atoi(colon + 1);
        } else if (strncmp(line, "core id", 7) == 0 && (colon = strchr(line, ':')) != nullptr) {
            core = atoi(colon + 1);
        }
    }
    if (phys >= 0 && core >= 0) {
        cores.insert({phys, core});
    }
    fclose(f);
    return (int)cores.size();
}

int detect_threads() {
    if (g_cpu_threads_override > 0) {
        return g_cpu_threads_override;
    }
    if (const char * e = si::env::str("PF_CPU_THREADS")) {
        const int n = atoi(e);
        if (n >= 1) {
            return n;
        }
    }
    const unsigned hw = std::thread::hardware_concurrency();
    // physical cores are the better default for the AVX2/FMA-bound CPU kernels
    // (HT siblings and slow E-cores add little and can even hurt)
    const int phys = detect_physical_cores();
    if (phys >= 1 && (int)hw >= 1 && phys <= (int)hw) {
        return phys;
    }
    return hw ? (int)hw : 1;
}

// One pool per process.  The forward pass issues many small parallel regions
// (one per GEMV call group), so a condition-variable wake dominates once the
// pool has more than a couple of workers.  Workers spin briefly on the
// generation counter and only sleep on the CV when idle; the publisher only
// notifies when a worker is known to be asleep.  Every worker is still counted
// (`remaining_`), so main acks each run and a generation is never skipped; the
// one-time `ready_` handshake makes the first generation race-free.
thread_local int g_cpu_par_depth = 0;

class thread_pool {
public:
    static thread_pool & get() {
        static thread_pool p;
        return p;
    }

    void run(int n, const std::function<void(int)> & fn) {
        if (n <= 0) {
            return;
        }
        if (n == 1) {
            // frequent in decode (rmsnorm/embed rows==1): do not wake the pool
            fn(0);
            return;
        }
        if (g_cpu_par_depth > 0) {
            // A nested call from inside a pool job must not touch the shared job
            // slot; run it on this thread.  PF_Q4_PP also calls par from two
            // prefill stage threads, which serialise on run_mu_ below.
            for (int i = 0; i < n; i++) {
                fn(i);
            }
            return;
        }
        std::unique_lock<std::mutex> run_lk(run_mu_);
        struct depth_guard {
            depth_guard() { ++g_cpu_par_depth; }
            ~depth_guard() { --g_cpu_par_depth; }
        } depth_guard_;
        if (nthreads_ <= 1) {
            for (int i = 0; i < n; i++) {
                fn(i);
            }
            return;
        }
        {
            std::unique_lock<std::mutex> lk(m_);
            // first call: every worker must have recorded its baseline
            // generation, else a late-starting worker could read the new gen as
            // its baseline and skip the run (main would wait forever)
            if (!ready_all_) {
                ready_cv_.wait(lk, [&] { return ready_ == (int)workers_.size(); });
                ready_all_ = true;
            }
            job_ = &fn;
            n_ = n;
            next_.store(0, std::memory_order_relaxed);
            remaining_ = (int)workers_.size();
            gen_.fetch_add(1, std::memory_order_release);
            if (sleepers_.load(std::memory_order_relaxed) > 0) {
                cv_.notify_all();
            }
        }
        int i;
        while ((i = next_.fetch_add(1, std::memory_order_relaxed)) < n) {
            fn(i);
        }
        std::unique_lock<std::mutex> lk(m_);
        done_cv_.wait(lk, [&] { return remaining_ == 0; });
        job_ = nullptr;
    }

private:
    static constexpr int kSpin = 128;

    thread_pool() : nthreads_(detect_threads()) {
        for (int i = 0; i + 1 < nthreads_; i++) {
            workers_.emplace_back([this] { worker(); });
        }
    }
    ~thread_pool() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_.store(true, std::memory_order_relaxed);
            gen_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto & t : workers_) {
            t.join();
        }
    }
    thread_pool(const thread_pool &) = delete;
    thread_pool & operator=(const thread_pool &) = delete;

    void worker() {
        uint64_t seen;
        {
            std::lock_guard<std::mutex> lk(m_);
            seen = gen_.load(std::memory_order_relaxed);
            ready_++;
            ready_cv_.notify_all();
        }
        for (;;) {
            int spins = 0;
            while (gen_.load(std::memory_order_acquire) == seen) {
                if (stop_.load(std::memory_order_relaxed)) {
                    return;
                }
                if (++spins < kSpin) {
                    _mm_pause();
                } else {
                    std::unique_lock<std::mutex> lk(m_);
                    sleepers_.fetch_add(1, std::memory_order_relaxed);
                    cv_.wait(lk, [&] {
                        return stop_.load(std::memory_order_relaxed) || gen_.load(std::memory_order_acquire) != seen;
                    });
                    sleepers_.fetch_sub(1, std::memory_order_relaxed);
                }
            }
            if (stop_.load(std::memory_order_relaxed)) {
                return;
            }
            seen = gen_.load(std::memory_order_acquire);
            const std::function<void(int)> * job = job_;
            const int n = n_;
            int i;
            g_cpu_par_depth++;
            while ((i = next_.fetch_add(1, std::memory_order_relaxed)) < n) {
                (*job)(i);
            }
            g_cpu_par_depth--;
            {
                std::lock_guard<std::mutex> lk(m_);
                if (--remaining_ == 0) {
                    done_cv_.notify_one();
                }
            }
        }
    }

    int nthreads_;
    std::vector<std::thread> workers_;
    std::mutex run_mu_;
    std::mutex m_;
    std::condition_variable cv_, done_cv_, ready_cv_;
    const std::function<void(int)> * job_ = nullptr;
    int n_ = 0, remaining_ = 0;
    std::atomic<int> next_{0};
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> sleepers_{0};
    std::atomic<bool> stop_{false};
    int ready_ = 0;
    bool ready_all_ = false;
};

// ------------------------------------------------------------- SIMD kernels
__attribute__((target("avx2,fma"))) float dot_f32_avx2(const float * __restrict a, const float * __restrict b,
                                                       int n) {
    // Four independent accumulators break the FMA latency chain (the old
    // single accumulator measured ~4-8 GFLOP/s/core on the multi-token CPU
    // expert path, far below the AVX2/AVX-512 issue rate).
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 0), _mm256_loadu_ps(b + i + 0), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), a3);
    }
    a0 = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    for (; i + 8 <= n; i += 8) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), a0);
    }
    __m128 lo = _mm256_castps256_ps128(a0);
    __m128 hi = _mm256_extractf128_ps(a0, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    float s = _mm_cvtss_f32(lo);
    for (; i < n; i++) {
        s += a[i] * b[i];
    }
    return s;
}

__attribute__((target("avx512f,avx512bw,avx512vl"))) float dot_f32_avx512(const float * __restrict a,
                                                                         const float * __restrict b, int n) {
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 64 <= n; i += 64) {
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 0), _mm512_loadu_ps(b + i + 0), a0);
        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), a1);
        a2 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 32), _mm512_loadu_ps(b + i + 32), a2);
        a3 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 48), _mm512_loadu_ps(b + i + 48), a3);
    }
    a0 = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
    for (; i + 16 <= n; i += 16) {
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), a0);
    }
    float s = _mm512_reduce_add_ps(a0);
    for (; i < n; i++) {
        s += a[i] * b[i];
    }
    return s;
}

__attribute__((target("avx2,fma"))) float sumsq_f32_avx2(const float * __restrict a, int n) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(a + i);
        acc = _mm256_fmadd_ps(v, v, acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    float s = _mm_cvtss_f32(lo);
    for (; i < n; i++) {
        s += a[i] * a[i];
    }
    return s;
}

__attribute__((target("avx512f,avx512bw,avx512vl"))) float sumsq_f32_avx512(const float * __restrict a, int n) {
    __m512 acc = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512 v = _mm512_loadu_ps(a + i);
        acc = _mm512_fmadd_ps(v, v, acc);
    }
    float s = _mm512_reduce_add_ps(acc);
    for (; i < n; i++) {
        s += a[i] * a[i];
    }
    return s;
}

// int8 dot product: unsigned weight bytes (0..63) x signed activation bytes.
// AVX2 uses maddubs+madd; AVX-VNNI / AVX-512-VNNI use a single dpbusd.
__attribute__((target("avx2,fma"))) int32_t dot_i8_avx2(const uint8_t * __restrict w, const int8_t * __restrict x,
                                                        int n) {
    __m256i acc = _mm256_setzero_si256();
    const __m256i ones = _mm256_set1_epi16(1);
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m256i wv = _mm256_loadu_si256((const __m256i *)(w + i));
        const __m256i xv = _mm256_loadu_si256((const __m256i *)(x + i));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(wv, xv), ones));
    }
    __m128i lo = _mm256_castsi256_si128(acc);
    __m128i hi = _mm256_extracti128_si256(acc, 1);
    lo = _mm_add_epi32(lo, hi);
    lo = _mm_hadd_epi32(lo, lo);
    lo = _mm_hadd_epi32(lo, lo);
    int32_t s = _mm_cvtsi128_si32(lo);
    for (; i < n; i++) {
        s += (int)w[i] * (int)x[i];
    }
    return s;
}

__attribute__((target("avx2,avxvnni"))) int32_t dot_i8_vnni(const uint8_t * __restrict w, const int8_t * __restrict x,
                                                            int n) {
    __m256i acc = _mm256_setzero_si256();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m256i wv = _mm256_loadu_si256((const __m256i *)(w + i));
        const __m256i xv = _mm256_loadu_si256((const __m256i *)(x + i));
        acc = _mm256_dpbusd_epi32(acc, wv, xv);
    }
    __m128i lo = _mm256_castsi256_si128(acc);
    __m128i hi = _mm256_extracti128_si256(acc, 1);
    lo = _mm_add_epi32(lo, hi);
    lo = _mm_hadd_epi32(lo, lo);
    lo = _mm_hadd_epi32(lo, lo);
    int32_t s = _mm_cvtsi128_si32(lo);
    for (; i < n; i++) {
        s += (int)w[i] * (int)x[i];
    }
    return s;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni"))) int32_t dot_i8_avx512(const uint8_t * __restrict w,
                                                                                     const int8_t * __restrict x,
                                                                                     int n) {
    __m512i acc = _mm512_setzero_si512();
    int i = 0;
    for (; i + 64 <= n; i += 64) {
        const __m512i wv = _mm512_loadu_si512((const void *)(w + i));
        const __m512i xv = _mm512_loadu_si512((const void *)(x + i));
        acc = _mm512_dpbusd_epi32(acc, wv, xv);
    }
    int32_t s = _mm512_reduce_add_epi32(acc);
    for (; i < n; i++) {
        s += (int)w[i] * (int)x[i];
    }
    return s;
}

// ------------------------------------------------- fused quantized GEMV dot
// These replace the scalar reference dequant (quant.h) + separate fp32 dot:
// each 32-value sub-block is expanded with SIMD and immediately accumulated
// into the fp32 dot, which removes the reference dequant that profiling showed
// at ~60% of decode.  All four row formats use the same layout as quant.h.
__attribute__((target("avx2,fma"))) float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}

// one Q4_K superblock (256 values): y = d*sc*q - dmin*m, q in 0..15
__attribute__((target("avx2,fma"))) float q4k_dot_sb(const block_q4_K * blk, const float * x) {
    const float d = ggml_half_to_float(blk->d);
    const float mn = ggml_half_to_float(blk->dmin);
    const uint8_t * q = blk->qs;
    __m256 acc = _mm256_setzero_ps();
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4(is + 0, blk->scales, &sc0, &m0);
        get_scale_min_k4(is + 1, blk->scales, &sc1, &m1);
        const __m256 d1 = _mm256_set1_ps(d * sc0), f1 = _mm256_set1_ps(mn * m0);
        const __m256 d2 = _mm256_set1_ps(d * sc1), f2 = _mm256_set1_ps(mn * m1);
        for (int l = 0; l < 32; l += 8) {
            const __m128i bytes = _mm_loadl_epi64((const __m128i *)(q + l));
            const __m256i vi = _mm256_cvtepu8_epi32(bytes);
            const __m256 lo = _mm256_cvtepi32_ps(_mm256_and_si256(vi, _mm256_set1_epi32(0xF)));
            const __m256 hi = _mm256_cvtepi32_ps(_mm256_srli_epi32(vi, 4));
            acc = _mm256_fmadd_ps(_mm256_fmsub_ps(lo, d1, f1), _mm256_loadu_ps(x + j + l), acc);
            acc = _mm256_fmadd_ps(_mm256_fmsub_ps(hi, d2, f2), _mm256_loadu_ps(x + j + 32 + l), acc);
        }
        q += 32;
        is += 2;
    }
    return hsum256(acc);
}

// one Q5_K superblock: Q4_K plus the 5th bit from qh (per 64-value group)
__attribute__((target("avx2,fma"))) float q5k_dot_sb(const block_q5_K * blk, const float * x) {
    const float d = ggml_half_to_float(blk->d);
    const float mn = ggml_half_to_float(blk->dmin);
    const uint8_t * q = blk->qs;
    const uint8_t * qh = blk->qh;
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i hi4 = _mm256_set1_epi32(0xF);
    __m256 acc = _mm256_setzero_ps();
    int is = 0;
    uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4(is + 0, blk->scales, &sc0, &m0);
        get_scale_min_k4(is + 1, blk->scales, &sc1, &m1);
        const __m256 d1 = _mm256_set1_ps(d * sc0), f1 = _mm256_set1_ps(mn * m0);
        const __m256 d2 = _mm256_set1_ps(d * sc1), f2 = _mm256_set1_ps(mn * m1);
        const __m256i v1 = _mm256_set1_epi32(u1), v2 = _mm256_set1_epi32(u2);
        for (int l = 0; l < 32; l += 8) {
            const __m256i vi = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(q + l)));
            const __m256i hb = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(qh + l)));
            const __m256i lob = _mm256_slli_epi32(_mm256_min_epu32(_mm256_and_si256(hb, v1), one), 4);
            const __m256i hib = _mm256_slli_epi32(_mm256_min_epu32(_mm256_and_si256(hb, v2), one), 4);
            const __m256 lo = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_and_si256(vi, hi4), lob));
            const __m256 hi = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_srli_epi32(vi, 4), hib));
            acc = _mm256_fmadd_ps(_mm256_fmsub_ps(lo, d1, f1), _mm256_loadu_ps(x + j + l), acc);
            acc = _mm256_fmadd_ps(_mm256_fmsub_ps(hi, d2, f2), _mm256_loadu_ps(x + j + 32 + l), acc);
        }
        q += 32;
        is += 2;
        u1 = (uint8_t)(u1 << 2);
        u2 = (uint8_t)(u2 << 2);
    }
    return hsum256(acc);
}

// one Q6_K superblock: 6-bit values, per-16 scales, no min term
__attribute__((target("avx2,fma"))) float q6k_dot_sb(const block_q6_K * blk, const float * x) {
    const float d = ggml_half_to_float(blk->d);
    const uint8_t * ql = blk->ql;
    const uint8_t * qh = blk->qh;
    const int8_t * sc = blk->scales;
    const __m256i m3 = _mm256_set1_epi32(3);
    const __m256i c32 = _mm256_set1_epi32(32);
    __m256 acc = _mm256_setzero_ps();
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; l += 8) {
            const int is = l / 16;
            const __m256 s0 = _mm256_set1_ps(d * sc[is + 0]);
            const __m256 s1 = _mm256_set1_ps(d * sc[is + 2]);
            const __m256 s2 = _mm256_set1_ps(d * sc[is + 4]);
            const __m256 s3 = _mm256_set1_ps(d * sc[is + 6]);
            const __m256i a = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(ql + l)));
            const __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(ql + l + 32)));
            const __m256i h = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(qh + l)));
            __m256i q1 = _mm256_add_epi32(_mm256_and_si256(a, _mm256_set1_epi32(0xF)),
                                          _mm256_slli_epi32(_mm256_and_si256(h, m3), 4));
            __m256i q2 = _mm256_add_epi32(_mm256_and_si256(b, _mm256_set1_epi32(0xF)),
                                          _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h, 2), m3), 4));
            __m256i q3 = _mm256_add_epi32(_mm256_srli_epi32(a, 4),
                                          _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h, 4), m3), 4));
            __m256i q4 = _mm256_add_epi32(_mm256_srli_epi32(b, 4),
                                          _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h, 6), m3), 4));
            q1 = _mm256_sub_epi32(q1, c32);
            q2 = _mm256_sub_epi32(q2, c32);
            q3 = _mm256_sub_epi32(q3, c32);
            q4 = _mm256_sub_epi32(q4, c32);
            acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(q1), s0), _mm256_loadu_ps(x + n + l), acc);
            acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(q2), s1), _mm256_loadu_ps(x + n + l + 32), acc);
            acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(q3), s2), _mm256_loadu_ps(x + n + l + 64), acc);
            acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(q4), s3), _mm256_loadu_ps(x + n + l + 96), acc);
        }
        ql += 64;
        qh += 32;
        sc += 8;
    }
    return hsum256(acc);
}

// 256 values = 8 Q8_0 blocks
__attribute__((target("avx2,fma"))) float q8_0_dot_sb(const block_q8_0 * w, const float * x) {
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < 8; b++) {
        const block_q8_0 * blk = w + b;
        const __m256 d = _mm256_set1_ps(ggml_half_to_float(blk->d));
        for (int l = 0; l < 32; l += 8) {
            const __m256i vi = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(blk->qs + l)));
            const __m256 vf = _mm256_mul_ps(_mm256_cvtepi32_ps(vi), d);
            acc = _mm256_fmadd_ps(vf, _mm256_loadu_ps(x + b * 32 + l), acc);
        }
    }
    return hsum256(acc);
}


__attribute__((target("avx2,fma"))) inline float dot8_avx2(const float * w, const float * x) {
    return hsum256(_mm256_mul_ps(_mm256_loadu_ps(w), _mm256_loadu_ps(x)));
}

// Eight 4-bit/8-bit codebook values in a 64-bit word -> 8 signed floats scaled
// by db, multiplied by the 8 activation values and accumulated.  Sign pattern
// `sg` has bit j for lane j (the same mapping as kmask_iq2xs[j] = 1<<j).
__attribute__((target("avx2,fma"))) inline __m256 iq8_fma(uint64_t g, uint8_t sg, float db, const float * x,
                                                         __m256 acc) {
    const __m256i lane = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const __m256i sgi = _mm256_set1_epi32((int)sg);
    const __m256i neg = _mm256_cmpeq_epi32(_mm256_and_si256(sgi, lane), lane);
    const __m256i wi = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)g));
    __m256 wf0 = _mm256_cvtepi32_ps(wi);
    wf0 = _mm256_castsi256_ps(_mm256_xor_si256(_mm256_castps_si256(wf0),
                                               _mm256_and_si256(neg, _mm256_set1_epi32((int)0x80000000u))));
    const __m256 wf = _mm256_mul_ps(wf0, _mm256_set1_ps(db));
    return _mm256_fmadd_ps(wf, _mm256_loadu_ps(x), acc);
}

__attribute__((target("avx2,fma"))) inline __m256 iq8_2x4_fma(uint32_t g1, uint32_t g2, uint8_t sg, float db,
                                                              const float * x, __m256 acc) {
    const __m256i lane = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const __m256i sgi = _mm256_set1_epi32((int)sg);
    const __m256i neg = _mm256_cmpeq_epi32(_mm256_and_si256(sgi, lane), lane);
    const __m128i a = _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)g1));
    const __m128i b = _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)g2));
    const __m256i wi = _mm256_set_m128i(b, a);
    __m256 wf0 = _mm256_cvtepi32_ps(wi);
    wf0 = _mm256_castsi256_ps(_mm256_xor_si256(_mm256_castps_si256(wf0),
                                               _mm256_and_si256(neg, _mm256_set1_epi32((int)0x80000000u))));
    const __m256 wf = _mm256_mul_ps(wf0, _mm256_set1_ps(db));
    return _mm256_fmadd_ps(wf, _mm256_loadu_ps(x), acc);
}

// Fused per-superblock dot for the IQ2/IQ3 codebooks and MXFP4.  The weights
// are decoded once and immediately multiplied by the 8 activation values; no
// full float row is materialised.  All codebooks and sign tables are the same
// shared ggml/quant.h tables the host dequantizer uses.
__attribute__((target("avx2,fma"))) float iq2_xxs_dot_sb(const block_iq2_xxs * blk, const float * x) {
    const float d = ggml_half_to_float(blk->d);
    const uint8_t * qsb = (const uint8_t *)blk->qs;
    __m256 acc = _mm256_setzero_ps();
    for (int ib = 0; ib < 8; ib++) {
        uint32_t aux[2];
        std::memcpy(aux, qsb + 8 * ib, sizeof(aux));
        const uint8_t * aux8 = (const uint8_t *)aux;
        const float db = d * (0.5f + (float)(aux[1] >> 28)) * 0.25f;
        for (int l = 0; l < 4; l++) {
            const uint8_t sg = ksigns_iq2xs[(aux[1] >> (7 * l)) & 127u];
            acc = iq8_fma(iq2xxs_grid[aux8[l]], sg, db, x + ib * 32 + l * 8, acc);
        }
    }
    return hsum256(acc);
}

__attribute__((target("avx2,fma"))) float iq2_xs_dot_sb(const block_iq2_xs * blk, const float * x) {
    const float d = ggml_half_to_float(blk->d);
    __m256 acc = _mm256_setzero_ps();
    for (int ib = 0; ib < 8; ib++) {
        const float db0 = d * (0.5f + (float)(blk->scales[ib] & 0xf)) * 0.25f;
        const float db1 = d * (0.5f + (float)(blk->scales[ib] >> 4)) * 0.25f;
        for (int l = 0; l < 4; l++) {
            const uint16_t q = blk->qs[4 * ib + l];
            const uint8_t sg = ksigns_iq2xs[q >> 9];
            acc = iq8_fma(iq2xs_grid[q & 511], sg, (l >> 1) ? db1 : db0, x + ib * 32 + l * 8, acc);
        }
    }
    return hsum256(acc);
}

__attribute__((target("avx2,fma"))) float iq2_s_dot_sb(const block_iq2_s * blk, const float * x) {
    const float d = ggml_half_to_float(blk->d);
    const uint8_t * qs = blk->qs;
    const uint8_t * qh = blk->qh;
    const uint8_t * signs = blk->qs + 32;
    __m256 acc = _mm256_setzero_ps();
    for (int ib = 0; ib < 8; ib++) {
        const float db0 = d * (0.5f + (float)(blk->scales[ib] & 0xf)) * 0.25f;
        const float db1 = d * (0.5f + (float)(blk->scales[ib] >> 4)) * 0.25f;
        for (int l = 0; l < 4; l++) {
            const uint64_t g = iq2s_grid[qs[l] | ((qh[ib] << (8 - 2 * l)) & 0x300)];
            acc = iq8_fma(g, signs[l], (l >> 1) ? db1 : db0, x + ib * 32 + l * 8, acc);
        }
        qs += 4;
        signs += 4;
    }
    return hsum256(acc);
}

__attribute__((target("avx2,fma"))) float iq3_xxs_dot_sb(const block_iq3_xxs * blk, const float * x) {
    const float d = ggml_half_to_float(blk->d);
    const uint8_t * qs = blk->qs;
    const uint8_t * ss = blk->qs + 64;
    __m256 acc = _mm256_setzero_ps();
    for (int ib = 0; ib < 8; ib++) {
        uint32_t aux;
        std::memcpy(&aux, ss + 4 * ib, 4);
        const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
        for (int l = 0; l < 4; l++) {
            const uint8_t sg = ksigns_iq2xs[(aux >> (7 * l)) & 127u];
            const uint32_t g1 = iq3xxs_grid[qs[8 * ib + 2 * l]];
            const uint32_t g2 = iq3xxs_grid[qs[8 * ib + 2 * l + 1]];
            acc = iq8_2x4_fma(g1, g2, sg, db, x + ib * 32 + l * 8, acc);
        }
    }
    return hsum256(acc);
}

__attribute__((target("avx2,fma"))) float iq3_s_dot_sb(const block_iq3_s * blk, const float * x) {
    const float d = ggml_half_to_float(blk->d);
    const uint8_t * qs = blk->qs;
    const uint8_t * qh = blk->qh;
    const uint8_t * signs = blk->signs;
    __m256 acc = _mm256_setzero_ps();
    for (int ib = 0; ib < 8; ib++) {
        const float db = d * (1.f + 2.f * (float)((ib & 1) ? (blk->scales[ib >> 1] >> 4)
                                                          : (blk->scales[ib >> 1] & 0xf)));
        for (int l = 0; l < 4; l++) {
            const int g1i = (int)qs[ib * 8 + 2 * l] | (((int)qh[ib] << (8 - 2 * l)) & 256);
            const int g2i = (int)qs[ib * 8 + 2 * l + 1] | (((int)qh[ib] << (7 - 2 * l)) & 256);
            acc = iq8_2x4_fma(iq3s_grid[g1i & 511], iq3s_grid[g2i & 511], signs[ib * 4 + l], db,
                              x + ib * 32 + l * 8, acc);
        }
    }
    return hsum256(acc);
}

__attribute__((target("avx2,fma"))) float mxfp4_dot_sb(const block_mxfp4 * blk, const float * x) {
    static const float k[16] = {
        0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
        0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f,
    };
    __m256 acc = _mm256_setzero_ps();
    const __m256i mask15 = _mm256_set1_epi32(15);
    for (int b = 0; b < 8; b++) {
        const block_mxfp4 & m = blk[b];
        const float d = mxfp4_e8m0_to_fp32_half(m.e);
        const __m128i lo = _mm_loadl_epi64((const __m128i *)(m.qs + 0));
        const __m128i hi = _mm_loadl_epi64((const __m128i *)(m.qs + 8));
        const __m256i b0 = _mm256_cvtepu8_epi32(lo);
        const __m256i b1 = _mm256_cvtepu8_epi32(hi);
        const __m256i i0 = _mm256_and_si256(b0, mask15);
        const __m256i i1 = _mm256_and_si256(b1, mask15);
        const __m256i i2 = _mm256_and_si256(_mm256_srli_epi32(b0, 4), mask15);
        const __m256i i3 = _mm256_and_si256(_mm256_srli_epi32(b1, 4), mask15);
        const __m256 vd = _mm256_set1_ps(d);
        acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_i32gather_ps(k, i0, 4), vd),
                              _mm256_loadu_ps(x + b * 32 + 0), acc);
        acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_i32gather_ps(k, i1, 4), vd),
                              _mm256_loadu_ps(x + b * 32 + 8), acc);
        acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_i32gather_ps(k, i2, 4), vd),
                              _mm256_loadu_ps(x + b * 32 + 16), acc);
        acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_i32gather_ps(k, i3, 4), vd),
                              _mm256_loadu_ps(x + b * 32 + 24), acc);
    }
    return hsum256(acc);
}

__attribute__((target("avx2,fma"))) float qgemv_sb_avx2(uint32_t type, const char * w, const float * x);
// Vectorized superblock decode to fp32 scratch, used by the multi-token grouped
// CPU expert path: decode the weights once, then dot_f32 them against every
// token in the expert's group.  The scalar quant.h dequantizer is too slow to
// repay the reuse at M>2 (measured) even though it avoids the repeated reads.
__attribute__((target("avx2,fma"))) inline __m256 iq8_weights8(uint64_t g, uint8_t sg, float db) {
    const __m256i lane = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const __m256i sgi = _mm256_set1_epi32((int)sg);
    const __m256i neg = _mm256_cmpeq_epi32(_mm256_and_si256(sgi, lane), lane);
    const __m256i wi = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)g));
    __m256 wf = _mm256_cvtepi32_ps(wi);
    wf = _mm256_castsi256_ps(_mm256_xor_si256(_mm256_castps_si256(wf),
                                              _mm256_and_si256(neg, _mm256_set1_epi32((int)0x80000000u))));
    return _mm256_mul_ps(wf, _mm256_set1_ps(db));
}

__attribute__((target("avx2,fma"))) inline __m256 iq8_weights2x4(uint32_t g1, uint32_t g2, uint8_t sg, float db) {
    const __m256i lane = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const __m256i sgi = _mm256_set1_epi32((int)sg);
    const __m256i neg = _mm256_cmpeq_epi32(_mm256_and_si256(sgi, lane), lane);
    const __m128i a = _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)g1));
    const __m128i b = _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)g2));
    const __m256i wi = _mm256_set_m128i(b, a);
    __m256 wf = _mm256_cvtepi32_ps(wi);
    wf = _mm256_castsi256_ps(_mm256_xor_si256(_mm256_castps_si256(wf),
                                              _mm256_and_si256(neg, _mm256_set1_epi32((int)0x80000000u))));
    return _mm256_mul_ps(wf, _mm256_set1_ps(db));
}

__attribute__((target("avx2,fma"))) int qdequant_sb_avx2(uint32_t type, const char * w, float * y) {
    switch (type) {
    case 16: {
        const block_iq2_xxs * blk = (const block_iq2_xxs *)w;
        const float d = ggml_half_to_float(blk->d);
        const uint8_t * qsb = (const uint8_t *)blk->qs;
        for (int ib = 0; ib < 8; ib++) {
            uint32_t aux[2];
            std::memcpy(aux, qsb + 8 * ib, sizeof(aux));
            const uint8_t * aux8 = (const uint8_t *)aux;
            const float db = d * (0.5f + (float)(aux[1] >> 28)) * 0.25f;
            for (int l = 0; l < 4; l++) {
                const uint8_t sg = ksigns_iq2xs[(aux[1] >> (7 * l)) & 127u];
                _mm256_storeu_ps(y + ib * 32 + l * 8, iq8_weights8(iq2xxs_grid[aux8[l]], sg, db));
            }
        }
        return 256;
    }
    case 17: {
        const block_iq2_xs * blk = (const block_iq2_xs *)w;
        const float d = ggml_half_to_float(blk->d);
        for (int ib = 0; ib < 8; ib++) {
            const float db0 = d * (0.5f + (float)(blk->scales[ib] & 0xf)) * 0.25f;
            const float db1 = d * (0.5f + (float)(blk->scales[ib] >> 4)) * 0.25f;
            for (int l = 0; l < 4; l++) {
                const uint16_t q = blk->qs[4 * ib + l];
                _mm256_storeu_ps(y + ib * 32 + l * 8,
                                 iq8_weights8(iq2xs_grid[q & 511], ksigns_iq2xs[q >> 9], (l >> 1) ? db1 : db0));
            }
        }
        return 256;
    }
    case 22: {
        const block_iq2_s * blk = (const block_iq2_s *)w;
        const float d = ggml_half_to_float(blk->d);
        const uint8_t * qs = blk->qs;
        const uint8_t * qh = blk->qh;
        const uint8_t * signs = blk->qs + 32;
        for (int ib = 0; ib < 8; ib++) {
            const float db0 = d * (0.5f + (float)(blk->scales[ib] & 0xf)) * 0.25f;
            const float db1 = d * (0.5f + (float)(blk->scales[ib] >> 4)) * 0.25f;
            for (int l = 0; l < 4; l++) {
                const uint64_t g = iq2s_grid[qs[l] | ((qh[ib] << (8 - 2 * l)) & 0x300)];
                _mm256_storeu_ps(y + ib * 32 + l * 8,
                                 iq8_weights8(g, signs[l], (l >> 1) ? db1 : db0));
            }
            qs += 4;
            signs += 4;
        }
        return 256;
    }
    case 18: {
        const block_iq3_xxs * blk = (const block_iq3_xxs *)w;
        const float d = ggml_half_to_float(blk->d);
        const uint8_t * qs = blk->qs;
        const uint8_t * ss = blk->qs + 64;
        for (int ib = 0; ib < 8; ib++) {
            uint32_t aux;
            std::memcpy(&aux, ss + 4 * ib, 4);
            const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
            for (int l = 0; l < 4; l++) {
                const uint8_t sg = ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                _mm256_storeu_ps(y + ib * 32 + l * 8,
                                 iq8_weights2x4(iq3xxs_grid[qs[8 * ib + 2 * l]],
                                                iq3xxs_grid[qs[8 * ib + 2 * l + 1]], sg, db));
            }
        }
        return 256;
    }
    case 21: {
        const block_iq3_s * blk = (const block_iq3_s *)w;
        const float d = ggml_half_to_float(blk->d);
        const uint8_t * qs = blk->qs;
        const uint8_t * qh = blk->qh;
        const uint8_t * signs = blk->signs;
        for (int ib = 0; ib < 8; ib++) {
            const float db = d * (1.f + 2.f * (float)((ib & 1) ? (blk->scales[ib >> 1] >> 4)
                                                              : (blk->scales[ib >> 1] & 0xf)));
            for (int l = 0; l < 4; l++) {
                const int g1i = (int)qs[ib * 8 + 2 * l] | (((int)qh[ib] << (8 - 2 * l)) & 256);
                const int g2i = (int)qs[ib * 8 + 2 * l + 1] | (((int)qh[ib] << (7 - 2 * l)) & 256);
                _mm256_storeu_ps(y + ib * 32 + l * 8,
                                 iq8_weights2x4(iq3s_grid[g1i & 511], iq3s_grid[g2i & 511],
                                                signs[ib * 4 + l], db));
            }
        }
        return 256;
    }
    case 39: {
        static const float k[16] = {
            0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
            0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f,
        };
        const block_mxfp4 * blk = (const block_mxfp4 *)w;
        const __m256i mask15 = _mm256_set1_epi32(15);
        for (int b = 0; b < 8; b++) {
            const block_mxfp4 & m = blk[b];
            const float d = mxfp4_e8m0_to_fp32_half(m.e);
            const __m128i lo = _mm_loadl_epi64((const __m128i *)(m.qs + 0));
            const __m128i hi = _mm_loadl_epi64((const __m128i *)(m.qs + 8));
            const __m256i b0 = _mm256_cvtepu8_epi32(lo);
            const __m256i b1 = _mm256_cvtepu8_epi32(hi);
            const __m256i i0 = _mm256_and_si256(b0, mask15);
            const __m256i i1 = _mm256_and_si256(b1, mask15);
            const __m256i i2 = _mm256_and_si256(_mm256_srli_epi32(b0, 4), mask15);
            const __m256i i3 = _mm256_and_si256(_mm256_srli_epi32(b1, 4), mask15);
            const __m256 vd = _mm256_set1_ps(d);
            _mm256_storeu_ps(y + b * 32 + 0, _mm256_mul_ps(_mm256_i32gather_ps(k, i0, 4), vd));
            _mm256_storeu_ps(y + b * 32 + 8, _mm256_mul_ps(_mm256_i32gather_ps(k, i1, 4), vd));
            _mm256_storeu_ps(y + b * 32 + 16, _mm256_mul_ps(_mm256_i32gather_ps(k, i2, 4), vd));
            _mm256_storeu_ps(y + b * 32 + 24, _mm256_mul_ps(_mm256_i32gather_ps(k, i3, 4), vd));
        }
        return 256;
    }
    default: return 0;
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq"))) int qdequant_sb_avx512(uint32_t type,
                                                                                    const char * w, float * y) {
    switch (type) {
    case 18: {
        const block_iq3_xxs * blk = (const block_iq3_xxs *)w;
        const float d = ggml_half_to_float(blk->d);
        const uint8_t * qs = blk->qs;
        const uint8_t * ss = blk->qs + 64;
        for (int ib = 0; ib < 8; ib++) {
            uint32_t aux;
            std::memcpy(&aux, ss + 4 * ib, 4);
            const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
            for (int l = 0; l < 4; l += 2) {
                const __m128i bytes = _mm_setr_epi32(
                    (int)iq3xxs_grid[qs[8 * ib + 2 * l]], (int)iq3xxs_grid[qs[8 * ib + 2 * l + 1]],
                    (int)iq3xxs_grid[qs[8 * ib + 2 * l + 2]], (int)iq3xxs_grid[qs[8 * ib + 2 * l + 3]]);
                __m512 wf = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(bytes));
                const uint8_t s0 = ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                const uint8_t s1 = ksigns_iq2xs[(aux >> (7 * (l + 1))) & 127u];
                const __mmask16 sm = (uint16_t)((uint16_t)s0 | ((uint16_t)s1 << 8));
                __m512i wb = _mm512_castps_si512(wf);
                wb = _mm512_mask_xor_epi32(wb, sm, wb, _mm512_set1_epi32((int)0x80000000u));
                wf = _mm512_mul_ps(_mm512_castsi512_ps(wb), _mm512_set1_ps(db));
                _mm512_storeu_ps(y + ib * 32 + l * 8, wf);
            }
        }
        return 256;
    }
    case 39: {
        static const float k[16] = {
            0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
            0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f,
        };
        const block_mxfp4 * blk = (const block_mxfp4 *)w;
        const __m512i mask15 = _mm512_set1_epi32(15);
        for (int b = 0; b < 8; b++) {
            const block_mxfp4 & m = blk[b];
            const float d = mxfp4_e8m0_to_fp32_half(m.e);
            const __m512i bv = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)m.qs));
            const __m512i i0 = _mm512_and_si512(bv, mask15);
            const __m512i i1 = _mm512_and_si512(_mm512_srli_epi32(bv, 4), mask15);
            const __m512 vd = _mm512_set1_ps(d);
            _mm512_storeu_ps(y + b * 32 + 0, _mm512_mul_ps(_mm512_i32gather_ps(i0, k, 4), vd));
            _mm512_storeu_ps(y + b * 32 + 16, _mm512_mul_ps(_mm512_i32gather_ps(i1, k, 4), vd));
        }
        return 256;
    }
    default: return qdequant_sb_avx2(type, w, y);
    }
}


// ---- AVX-512 fused IQ/MXFP4 superblocks: two 8-value IQ groups per 16-lane FMA,
// 16 nibbles per MXFP4 gather.  The i9-10940X has AVX-512F/BW/DQ/VL, so this
// variant is selected by the same isa_table as the AVX2 one.
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq"))) inline __m512 iq16_fma(
    uint64_t g0, uint64_t g1, uint8_t sg0, uint8_t sg1, float db, const float * x, __m512 acc) {
    const __m128i bytes = _mm_unpacklo_epi64(_mm_cvtsi64_si128((long long)g0), _mm_cvtsi64_si128((long long)g1));
    __m512 wf = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(bytes));
    const __mmask16 m = (uint16_t)((uint16_t)sg0 | ((uint16_t)sg1 << 8));
    __m512i wb = _mm512_castps_si512(wf);
    wb = _mm512_mask_xor_epi32(wb, m, wb, _mm512_set1_epi32((int)0x80000000u));
    wf = _mm512_mul_ps(_mm512_castsi512_ps(wb), _mm512_set1_ps(db));
    return _mm512_fmadd_ps(wf, _mm512_loadu_ps(x), acc);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq"))) inline __m512 iq16_2x4_fma(
    uint32_t g1a, uint32_t g2a, uint32_t g1b, uint32_t g2b, uint8_t sg0, uint8_t sg1, float db, const float * x,
    __m512 acc) {
    const __m128i bytes = _mm_setr_epi32((int)g1a, (int)g2a, (int)g1b, (int)g2b);
    __m512 wf = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(bytes));
    const __mmask16 m = (uint16_t)((uint16_t)sg0 | ((uint16_t)sg1 << 8));
    __m512i wb = _mm512_castps_si512(wf);
    wb = _mm512_mask_xor_epi32(wb, m, wb, _mm512_set1_epi32((int)0x80000000u));
    wf = _mm512_mul_ps(_mm512_castsi512_ps(wb), _mm512_set1_ps(db));
    return _mm512_fmadd_ps(wf, _mm512_loadu_ps(x), acc);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq"))) float iq2_xxs_dot_sb_512(const block_iq2_xxs * blk,
                                                                                    const float * x) {
    const float d = ggml_half_to_float(blk->d);
    const uint8_t * qsb = (const uint8_t *)blk->qs;
    __m512 acc = _mm512_setzero_ps();
    for (int ib = 0; ib < 8; ib++) {
        uint32_t aux[2];
        std::memcpy(aux, qsb + 8 * ib, sizeof(aux));
        const uint8_t * aux8 = (const uint8_t *)aux;
        const float db = d * (0.5f + (float)(aux[1] >> 28)) * 0.25f;
        for (int l = 0; l < 4; l += 2) {
            const uint64_t g0 = iq2xxs_grid[aux8[l]];
            const uint64_t g1 = iq2xxs_grid[aux8[l + 1]];
            const uint8_t s0 = ksigns_iq2xs[(aux[1] >> (7 * l)) & 127u];
            const uint8_t s1 = ksigns_iq2xs[(aux[1] >> (7 * (l + 1))) & 127u];
            acc = iq16_fma(g0, g1, s0, s1, db, x + ib * 32 + l * 8, acc);
        }
    }
    return _mm512_reduce_add_ps(acc);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq"))) float iq2_xs_dot_sb_512(const block_iq2_xs * blk,
                                                                                  const float * x) {
    const float d = ggml_half_to_float(blk->d);
    __m512 acc = _mm512_setzero_ps();
    for (int ib = 8 * 0; ib < 8; ib++) {
        const float db0 = d * (0.5f + (float)(blk->scales[ib] & 0xf)) * 0.25f;
        const float db1 = d * (0.5f + (float)(blk->scales[ib] >> 4)) * 0.25f;
        for (int l = 0; l < 4; l += 2) {
            const uint16_t q0 = blk->qs[4 * ib + l];
            const uint16_t q1 = blk->qs[4 * ib + l + 1];
            acc = iq16_fma(iq2xs_grid[q0 & 511], iq2xs_grid[q1 & 511], ksigns_iq2xs[q0 >> 9],
                           ksigns_iq2xs[q1 >> 9], (l >> 1) ? db1 : db0, x + ib * 32 + l * 8, acc);
        }
    }
    return _mm512_reduce_add_ps(acc);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq"))) float iq2_s_dot_sb_512(const block_iq2_s * blk,
                                                                                   const float * x) {
    const float d = ggml_half_to_float(blk->d);
    const uint8_t * qs = blk->qs;
    const uint8_t * qh = blk->qh;
    const uint8_t * signs = blk->qs + 32;
    __m512 acc = _mm512_setzero_ps();
    for (int ib = 0; ib < 8; ib++) {
        const float db0 = d * (0.5f + (float)(blk->scales[ib] & 0xf)) * 0.25f;
        const float db1 = d * (0.5f + (float)(blk->scales[ib] >> 4)) * 0.25f;
        for (int l = 0; l < 4; l += 2) {
            const uint64_t g0 = iq2s_grid[qs[l] | ((qh[ib] << (8 - 2 * l)) & 0x300)];
            const uint64_t g1 = iq2s_grid[qs[l + 1] | ((qh[ib] << (8 - 2 * (l + 1))) & 0x300)];
            acc = iq16_fma(g0, g1, signs[l], signs[l + 1], (l >> 1) ? db1 : db0,
                           x + ib * 32 + l * 8, acc);
        }
        qs += 4;
        signs += 4;
    }
    return _mm512_reduce_add_ps(acc);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq"))) float iq3_xxs_dot_sb_512(const block_iq3_xxs * blk,
                                                                                    const float * x) {
    const float d = ggml_half_to_float(blk->d);
    const uint8_t * qs = blk->qs;
    const uint8_t * ss = blk->qs + 64;
    __m512 acc = _mm512_setzero_ps();
    for (int ib = 0; ib < 8; ib++) {
        uint32_t aux;
        std::memcpy(&aux, ss + 4 * ib, 4);
        const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
        for (int l = 0; l < 4; l += 2) {
            const uint8_t s0 = ksigns_iq2xs[(aux >> (7 * l)) & 127u];
            const uint8_t s1 = ksigns_iq2xs[(aux >> (7 * (l + 1))) & 127u];
            const uint32_t g1a = iq3xxs_grid[qs[8 * ib + 2 * l]];
            const uint32_t g2a = iq3xxs_grid[qs[8 * ib + 2 * l + 1]];
            const uint32_t g1b = iq3xxs_grid[qs[8 * ib + 2 * l + 2]];
            const uint32_t g2b = iq3xxs_grid[qs[8 * ib + 2 * l + 3]];
            acc = iq16_2x4_fma(g1a, g2a, g1b, g2b, s0, s1, db, x + ib * 32 + l * 8, acc);
        }
    }
    return _mm512_reduce_add_ps(acc);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq"))) float iq3_s_dot_sb_512(const block_iq3_s * blk,
                                                                                  const float * x) {
    const float d = ggml_half_to_float(blk->d);
    const uint8_t * qs = blk->qs;
    const uint8_t * qh = blk->qh;
    const uint8_t * signs = blk->signs;
    __m512 acc = _mm512_setzero_ps();
    for (int ib = 0; ib < 8; ib++) {
        const float db = d * (1.f + 2.f * (float)((ib & 1) ? (blk->scales[ib >> 1] >> 4)
                                                          : (blk->scales[ib >> 1] & 0xf)));
        for (int l = 0; l < 4; l += 2) {
            const int g1a = (int)qs[ib * 8 + 2 * l] | (((int)qh[ib] << (8 - 2 * l)) & 256);
            const int g2a = (int)qs[ib * 8 + 2 * l + 1] | (((int)qh[ib] << (7 - 2 * l)) & 256);
            const int g1b = (int)qs[ib * 8 + 2 * l + 2] | (((int)qh[ib] << (8 - 2 * (l + 1))) & 256);
            const int g2b = (int)qs[ib * 8 + 2 * l + 3] | (((int)qh[ib] << (7 - 2 * (l + 1))) & 256);
            acc = iq16_2x4_fma(iq3s_grid[g1a & 511], iq3s_grid[g2a & 511], iq3s_grid[g1b & 511],
                               iq3s_grid[g2b & 511], signs[ib * 4 + l], signs[ib * 4 + l + 1], db,
                               x + ib * 32 + l * 8, acc);
        }
    }
    return _mm512_reduce_add_ps(acc);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq"))) float mxfp4_dot_sb_512(const block_mxfp4 * blk,
                                                                                  const float * x) {
    static const float k[16] = {
        0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
        0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f,
    };
    __m512 acc = _mm512_setzero_ps();
    const __m512i mask15 = _mm512_set1_epi32(15);
    for (int b = 0; b < 8; b++) {
        const block_mxfp4 & m = blk[b];
        const float d = mxfp4_e8m0_to_fp32_half(m.e);
        const __m512i bv = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)m.qs));
        const __m512i i0 = _mm512_and_si512(bv, mask15);
        const __m512i i1 = _mm512_and_si512(_mm512_srli_epi32(bv, 4), mask15);
        const __m512 vd = _mm512_set1_ps(d);
        acc = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_i32gather_ps(i0, k, 4), vd),
                              _mm512_loadu_ps(x + b * 32 + 0), acc);
        acc = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_i32gather_ps(i1, k, 4), vd),
                              _mm512_loadu_ps(x + b * 32 + 16), acc);
    }
    return _mm512_reduce_add_ps(acc);
}

// Multi-token fused superblock kernels: decode one weight group once into a
// zmm and FMA it against up to four token rows before advancing.  The old
// grouped path wrote a 20 KB float row per weight row (192 MB of L1/L2 traffic
// for a 13 MB expert) and then re-read it per token; on the i9-10940X that
// left the experts at ~1-2 GB/s against a ~46 GB/s streaming read.  Keeping the
// decoded weights in registers removes both the rowbuf writes and the per-token
// L2 traffic.
#define SI_IQ_FMA_NT(WF, OFF) \
    for (int tt = 0; tt < NT; tt++) { \
        acc[tt] = _mm512_fmadd_ps((WF), _mm512_loadu_ps(xp[tt] + (OFF)), acc[tt]); \
    }

__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq"))) void dot_rows6_4_512(
    const float * const * wp, int K, const float * const * xs, float * out) {
    __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps(), c02 = _mm512_setzero_ps(), c03 = _mm512_setzero_ps(), c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps(), c12 = _mm512_setzero_ps(), c13 = _mm512_setzero_ps(), c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps(), c22 = _mm512_setzero_ps(), c23 = _mm512_setzero_ps(), c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps(), c32 = _mm512_setzero_ps(), c33 = _mm512_setzero_ps(), c40 = _mm512_setzero_ps(), c41 = _mm512_setzero_ps(), c42 = _mm512_setzero_ps(), c43 = _mm512_setzero_ps(), c50 = _mm512_setzero_ps(), c51 = _mm512_setzero_ps(), c52 = _mm512_setzero_ps(), c53 = _mm512_setzero_ps();
    int k = 0;
    for (; k + 16 <= K; k += 16) {
        const __m512 x0 = _mm512_loadu_ps(xs[0] + k);
        const __m512 x1 = _mm512_loadu_ps(xs[1] + k);
        const __m512 x2 = _mm512_loadu_ps(xs[2] + k);
        const __m512 x3 = _mm512_loadu_ps(xs[3] + k);
        {
            const __m512 w = _mm512_loadu_ps(wp[0] + k);
            c00 = _mm512_fmadd_ps(w, x0, c00);
            c01 = _mm512_fmadd_ps(w, x1, c01);
            c02 = _mm512_fmadd_ps(w, x2, c02);
            c03 = _mm512_fmadd_ps(w, x3, c03);
        }
        {
            const __m512 w = _mm512_loadu_ps(wp[1] + k);
            c10 = _mm512_fmadd_ps(w, x0, c10);
            c11 = _mm512_fmadd_ps(w, x1, c11);
            c12 = _mm512_fmadd_ps(w, x2, c12);
            c13 = _mm512_fmadd_ps(w, x3, c13);
        }
        {
            const __m512 w = _mm512_loadu_ps(wp[2] + k);
            c20 = _mm512_fmadd_ps(w, x0, c20);
            c21 = _mm512_fmadd_ps(w, x1, c21);
            c22 = _mm512_fmadd_ps(w, x2, c22);
            c23 = _mm512_fmadd_ps(w, x3, c23);
        }
        {
            const __m512 w = _mm512_loadu_ps(wp[3] + k);
            c30 = _mm512_fmadd_ps(w, x0, c30);
            c31 = _mm512_fmadd_ps(w, x1, c31);
            c32 = _mm512_fmadd_ps(w, x2, c32);
            c33 = _mm512_fmadd_ps(w, x3, c33);
        }
        {
            const __m512 w = _mm512_loadu_ps(wp[4] + k);
            c40 = _mm512_fmadd_ps(w, x0, c40);
            c41 = _mm512_fmadd_ps(w, x1, c41);
            c42 = _mm512_fmadd_ps(w, x2, c42);
            c43 = _mm512_fmadd_ps(w, x3, c43);
        }
        {
            const __m512 w = _mm512_loadu_ps(wp[5] + k);
            c50 = _mm512_fmadd_ps(w, x0, c50);
            c51 = _mm512_fmadd_ps(w, x1, c51);
            c52 = _mm512_fmadd_ps(w, x2, c52);
            c53 = _mm512_fmadd_ps(w, x3, c53);
        }
    }
    float s00 = _mm512_reduce_add_ps(c00);
    for (int kk = k; kk < K; kk++) s00 += wp[0][kk] * xs[0][kk];
    out[0 * 4 + 0] = s00;
    float s01 = _mm512_reduce_add_ps(c01);
    for (int kk = k; kk < K; kk++) s01 += wp[0][kk] * xs[1][kk];
    out[0 * 4 + 1] = s01;
    float s02 = _mm512_reduce_add_ps(c02);
    for (int kk = k; kk < K; kk++) s02 += wp[0][kk] * xs[2][kk];
    out[0 * 4 + 2] = s02;
    float s03 = _mm512_reduce_add_ps(c03);
    for (int kk = k; kk < K; kk++) s03 += wp[0][kk] * xs[3][kk];
    out[0 * 4 + 3] = s03;
    float s10 = _mm512_reduce_add_ps(c10);
    for (int kk = k; kk < K; kk++) s10 += wp[1][kk] * xs[0][kk];
    out[1 * 4 + 0] = s10;
    float s11 = _mm512_reduce_add_ps(c11);
    for (int kk = k; kk < K; kk++) s11 += wp[1][kk] * xs[1][kk];
    out[1 * 4 + 1] = s11;
    float s12 = _mm512_reduce_add_ps(c12);
    for (int kk = k; kk < K; kk++) s12 += wp[1][kk] * xs[2][kk];
    out[1 * 4 + 2] = s12;
    float s13 = _mm512_reduce_add_ps(c13);
    for (int kk = k; kk < K; kk++) s13 += wp[1][kk] * xs[3][kk];
    out[1 * 4 + 3] = s13;
    float s20 = _mm512_reduce_add_ps(c20);
    for (int kk = k; kk < K; kk++) s20 += wp[2][kk] * xs[0][kk];
    out[2 * 4 + 0] = s20;
    float s21 = _mm512_reduce_add_ps(c21);
    for (int kk = k; kk < K; kk++) s21 += wp[2][kk] * xs[1][kk];
    out[2 * 4 + 1] = s21;
    float s22 = _mm512_reduce_add_ps(c22);
    for (int kk = k; kk < K; kk++) s22 += wp[2][kk] * xs[2][kk];
    out[2 * 4 + 2] = s22;
    float s23 = _mm512_reduce_add_ps(c23);
    for (int kk = k; kk < K; kk++) s23 += wp[2][kk] * xs[3][kk];
    out[2 * 4 + 3] = s23;
    float s30 = _mm512_reduce_add_ps(c30);
    for (int kk = k; kk < K; kk++) s30 += wp[3][kk] * xs[0][kk];
    out[3 * 4 + 0] = s30;
    float s31 = _mm512_reduce_add_ps(c31);
    for (int kk = k; kk < K; kk++) s31 += wp[3][kk] * xs[1][kk];
    out[3 * 4 + 1] = s31;
    float s32 = _mm512_reduce_add_ps(c32);
    for (int kk = k; kk < K; kk++) s32 += wp[3][kk] * xs[2][kk];
    out[3 * 4 + 2] = s32;
    float s33 = _mm512_reduce_add_ps(c33);
    for (int kk = k; kk < K; kk++) s33 += wp[3][kk] * xs[3][kk];
    out[3 * 4 + 3] = s33;
    float s40 = _mm512_reduce_add_ps(c40);
    for (int kk = k; kk < K; kk++) s40 += wp[4][kk] * xs[0][kk];
    out[4 * 4 + 0] = s40;
    float s41 = _mm512_reduce_add_ps(c41);
    for (int kk = k; kk < K; kk++) s41 += wp[4][kk] * xs[1][kk];
    out[4 * 4 + 1] = s41;
    float s42 = _mm512_reduce_add_ps(c42);
    for (int kk = k; kk < K; kk++) s42 += wp[4][kk] * xs[2][kk];
    out[4 * 4 + 2] = s42;
    float s43 = _mm512_reduce_add_ps(c43);
    for (int kk = k; kk < K; kk++) s43 += wp[4][kk] * xs[3][kk];
    out[4 * 4 + 3] = s43;
    float s50 = _mm512_reduce_add_ps(c50);
    for (int kk = k; kk < K; kk++) s50 += wp[5][kk] * xs[0][kk];
    out[5 * 4 + 0] = s50;
    float s51 = _mm512_reduce_add_ps(c51);
    for (int kk = k; kk < K; kk++) s51 += wp[5][kk] * xs[1][kk];
    out[5 * 4 + 1] = s51;
    float s52 = _mm512_reduce_add_ps(c52);
    for (int kk = k; kk < K; kk++) s52 += wp[5][kk] * xs[2][kk];
    out[5 * 4 + 2] = s52;
    float s53 = _mm512_reduce_add_ps(c53);
    for (int kk = k; kk < K; kk++) s53 += wp[5][kk] * xs[3][kk];
    out[5 * 4 + 3] = s53;
}
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq"))) void dot_rows6_3_512(
    const float * const * wp, int K, const float * const * xs, float * out) {
    __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps(), c02 = _mm512_setzero_ps(), c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps(), c12 = _mm512_setzero_ps(), c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps(), c22 = _mm512_setzero_ps(), c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps(), c32 = _mm512_setzero_ps(), c40 = _mm512_setzero_ps(), c41 = _mm512_setzero_ps(), c42 = _mm512_setzero_ps(), c50 = _mm512_setzero_ps(), c51 = _mm512_setzero_ps(), c52 = _mm512_setzero_ps();
    int k = 0;
    for (; k + 16 <= K; k += 16) {
        const __m512 x0 = _mm512_loadu_ps(xs[0] + k);
        const __m512 x1 = _mm512_loadu_ps(xs[1] + k);
        const __m512 x2 = _mm512_loadu_ps(xs[2] + k);
        {
            const __m512 w = _mm512_loadu_ps(wp[0] + k);
            c00 = _mm512_fmadd_ps(w, x0, c00);
            c01 = _mm512_fmadd_ps(w, x1, c01);
            c02 = _mm512_fmadd_ps(w, x2, c02);
        }
        {
            const __m512 w = _mm512_loadu_ps(wp[1] + k);
            c10 = _mm512_fmadd_ps(w, x0, c10);
            c11 = _mm512_fmadd_ps(w, x1, c11);
            c12 = _mm512_fmadd_ps(w, x2, c12);
        }
        {
            const __m512 w = _mm512_loadu_ps(wp[2] + k);
            c20 = _mm512_fmadd_ps(w, x0, c20);
            c21 = _mm512_fmadd_ps(w, x1, c21);
            c22 = _mm512_fmadd_ps(w, x2, c22);
        }
        {
            const __m512 w = _mm512_loadu_ps(wp[3] + k);
            c30 = _mm512_fmadd_ps(w, x0, c30);
            c31 = _mm512_fmadd_ps(w, x1, c31);
            c32 = _mm512_fmadd_ps(w, x2, c32);
        }
        {
            const __m512 w = _mm512_loadu_ps(wp[4] + k);
            c40 = _mm512_fmadd_ps(w, x0, c40);
            c41 = _mm512_fmadd_ps(w, x1, c41);
            c42 = _mm512_fmadd_ps(w, x2, c42);
        }
        {
            const __m512 w = _mm512_loadu_ps(wp[5] + k);
            c50 = _mm512_fmadd_ps(w, x0, c50);
            c51 = _mm512_fmadd_ps(w, x1, c51);
            c52 = _mm512_fmadd_ps(w, x2, c52);
        }
    }
    float s00 = _mm512_reduce_add_ps(c00);
    for (int kk = k; kk < K; kk++) s00 += wp[0][kk] * xs[0][kk];
    out[0 * 4 + 0] = s00;
    float s01 = _mm512_reduce_add_ps(c01);
    for (int kk = k; kk < K; kk++) s01 += wp[0][kk] * xs[1][kk];
    out[0 * 4 + 1] = s01;
    float s02 = _mm512_reduce_add_ps(c02);
    for (int kk = k; kk < K; kk++) s02 += wp[0][kk] * xs[2][kk];
    out[0 * 4 + 2] = s02;
    float s10 = _mm512_reduce_add_ps(c10);
    for (int kk = k; kk < K; kk++) s10 += wp[1][kk] * xs[0][kk];
    out[1 * 4 + 0] = s10;
    float s11 = _mm512_reduce_add_ps(c11);
    for (int kk = k; kk < K; kk++) s11 += wp[1][kk] * xs[1][kk];
    out[1 * 4 + 1] = s11;
    float s12 = _mm512_reduce_add_ps(c12);
    for (int kk = k; kk < K; kk++) s12 += wp[1][kk] * xs[2][kk];
    out[1 * 4 + 2] = s12;
    float s20 = _mm512_reduce_add_ps(c20);
    for (int kk = k; kk < K; kk++) s20 += wp[2][kk] * xs[0][kk];
    out[2 * 4 + 0] = s20;
    float s21 = _mm512_reduce_add_ps(c21);
    for (int kk = k; kk < K; kk++) s21 += wp[2][kk] * xs[1][kk];
    out[2 * 4 + 1] = s21;
    float s22 = _mm512_reduce_add_ps(c22);
    for (int kk = k; kk < K; kk++) s22 += wp[2][kk] * xs[2][kk];
    out[2 * 4 + 2] = s22;
    float s30 = _mm512_reduce_add_ps(c30);
    for (int kk = k; kk < K; kk++) s30 += wp[3][kk] * xs[0][kk];
    out[3 * 4 + 0] = s30;
    float s31 = _mm512_reduce_add_ps(c31);
    for (int kk = k; kk < K; kk++) s31 += wp[3][kk] * xs[1][kk];
    out[3 * 4 + 1] = s31;
    float s32 = _mm512_reduce_add_ps(c32);
    for (int kk = k; kk < K; kk++) s32 += wp[3][kk] * xs[2][kk];
    out[3 * 4 + 2] = s32;
    float s40 = _mm512_reduce_add_ps(c40);
    for (int kk = k; kk < K; kk++) s40 += wp[4][kk] * xs[0][kk];
    out[4 * 4 + 0] = s40;
    float s41 = _mm512_reduce_add_ps(c41);
    for (int kk = k; kk < K; kk++) s41 += wp[4][kk] * xs[1][kk];
    out[4 * 4 + 1] = s41;
    float s42 = _mm512_reduce_add_ps(c42);
    for (int kk = k; kk < K; kk++) s42 += wp[4][kk] * xs[2][kk];
    out[4 * 4 + 2] = s42;
    float s50 = _mm512_reduce_add_ps(c50);
    for (int kk = k; kk < K; kk++) s50 += wp[5][kk] * xs[0][kk];
    out[5 * 4 + 0] = s50;
    float s51 = _mm512_reduce_add_ps(c51);
    for (int kk = k; kk < K; kk++) s51 += wp[5][kk] * xs[1][kk];
    out[5 * 4 + 1] = s51;
    float s52 = _mm512_reduce_add_ps(c52);
    for (int kk = k; kk < K; kk++) s52 += wp[5][kk] * xs[2][kk];
    out[5 * 4 + 2] = s52;
}
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq"))) void dot_rows6_2_512(
    const float * const * wp, int K, const float * const * xs, float * out) {
    __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps(), c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps(), c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps(), c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps(), c40 = _mm512_setzero_ps(), c41 = _mm512_setzero_ps(), c50 = _mm512_setzero_ps(), c51 = _mm512_setzero_ps();
    int k = 0;
    for (; k + 16 <= K; k += 16) {
        const __m512 x0 = _mm512_loadu_ps(xs[0] + k);
        const __m512 x1 = _mm512_loadu_ps(xs[1] + k);
        {
            const __m512 w = _mm512_loadu_ps(wp[0] + k);
            c00 = _mm512_fmadd_ps(w, x0, c00);
            c01 = _mm512_fmadd_ps(w, x1, c01);
        }
        {
            const __m512 w = _mm512_loadu_ps(wp[1] + k);
            c10 = _mm512_fmadd_ps(w, x0, c10);
            c11 = _mm512_fmadd_ps(w, x1, c11);
        }
        {
            const __m512 w = _mm512_loadu_ps(wp[2] + k);
            c20 = _mm512_fmadd_ps(w, x0, c20);
            c21 = _mm512_fmadd_ps(w, x1, c21);
        }
        {
            const __m512 w = _mm512_loadu_ps(wp[3] + k);
            c30 = _mm512_fmadd_ps(w, x0, c30);
            c31 = _mm512_fmadd_ps(w, x1, c31);
        }
        {
            const __m512 w = _mm512_loadu_ps(wp[4] + k);
            c40 = _mm512_fmadd_ps(w, x0, c40);
            c41 = _mm512_fmadd_ps(w, x1, c41);
        }
        {
            const __m512 w = _mm512_loadu_ps(wp[5] + k);
            c50 = _mm512_fmadd_ps(w, x0, c50);
            c51 = _mm512_fmadd_ps(w, x1, c51);
        }
    }
    float s00 = _mm512_reduce_add_ps(c00);
    for (int kk = k; kk < K; kk++) s00 += wp[0][kk] * xs[0][kk];
    out[0 * 4 + 0] = s00;
    float s01 = _mm512_reduce_add_ps(c01);
    for (int kk = k; kk < K; kk++) s01 += wp[0][kk] * xs[1][kk];
    out[0 * 4 + 1] = s01;
    float s10 = _mm512_reduce_add_ps(c10);
    for (int kk = k; kk < K; kk++) s10 += wp[1][kk] * xs[0][kk];
    out[1 * 4 + 0] = s10;
    float s11 = _mm512_reduce_add_ps(c11);
    for (int kk = k; kk < K; kk++) s11 += wp[1][kk] * xs[1][kk];
    out[1 * 4 + 1] = s11;
    float s20 = _mm512_reduce_add_ps(c20);
    for (int kk = k; kk < K; kk++) s20 += wp[2][kk] * xs[0][kk];
    out[2 * 4 + 0] = s20;
    float s21 = _mm512_reduce_add_ps(c21);
    for (int kk = k; kk < K; kk++) s21 += wp[2][kk] * xs[1][kk];
    out[2 * 4 + 1] = s21;
    float s30 = _mm512_reduce_add_ps(c30);
    for (int kk = k; kk < K; kk++) s30 += wp[3][kk] * xs[0][kk];
    out[3 * 4 + 0] = s30;
    float s31 = _mm512_reduce_add_ps(c31);
    for (int kk = k; kk < K; kk++) s31 += wp[3][kk] * xs[1][kk];
    out[3 * 4 + 1] = s31;
    float s40 = _mm512_reduce_add_ps(c40);
    for (int kk = k; kk < K; kk++) s40 += wp[4][kk] * xs[0][kk];
    out[4 * 4 + 0] = s40;
    float s41 = _mm512_reduce_add_ps(c41);
    for (int kk = k; kk < K; kk++) s41 += wp[4][kk] * xs[1][kk];
    out[4 * 4 + 1] = s41;
    float s50 = _mm512_reduce_add_ps(c50);
    for (int kk = k; kk < K; kk++) s50 += wp[5][kk] * xs[0][kk];
    out[5 * 4 + 0] = s50;
    float s51 = _mm512_reduce_add_ps(c51);
    for (int kk = k; kk < K; kk++) s51 += wp[5][kk] * xs[1][kk];
    out[5 * 4 + 1] = s51;
}
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq"))) void dot_rows6_1_512(
    const float * const * wp, int K, const float * const * xs, float * out) {
    __m512 c00 = _mm512_setzero_ps(), c10 = _mm512_setzero_ps(), c20 = _mm512_setzero_ps(), c30 = _mm512_setzero_ps(), c40 = _mm512_setzero_ps(), c50 = _mm512_setzero_ps();
    int k = 0;
    for (; k + 16 <= K; k += 16) {
        const __m512 x0 = _mm512_loadu_ps(xs[0] + k);
        {
            const __m512 w = _mm512_loadu_ps(wp[0] + k);
            c00 = _mm512_fmadd_ps(w, x0, c00);
        }
        {
            const __m512 w = _mm512_loadu_ps(wp[1] + k);
            c10 = _mm512_fmadd_ps(w, x0, c10);
        }
        {
            const __m512 w = _mm512_loadu_ps(wp[2] + k);
            c20 = _mm512_fmadd_ps(w, x0, c20);
        }
        {
            const __m512 w = _mm512_loadu_ps(wp[3] + k);
            c30 = _mm512_fmadd_ps(w, x0, c30);
        }
        {
            const __m512 w = _mm512_loadu_ps(wp[4] + k);
            c40 = _mm512_fmadd_ps(w, x0, c40);
        }
        {
            const __m512 w = _mm512_loadu_ps(wp[5] + k);
            c50 = _mm512_fmadd_ps(w, x0, c50);
        }
    }
    float s00 = _mm512_reduce_add_ps(c00);
    for (int kk = k; kk < K; kk++) s00 += wp[0][kk] * xs[0][kk];
    out[0 * 4 + 0] = s00;
    float s10 = _mm512_reduce_add_ps(c10);
    for (int kk = k; kk < K; kk++) s10 += wp[1][kk] * xs[0][kk];
    out[1 * 4 + 0] = s10;
    float s20 = _mm512_reduce_add_ps(c20);
    for (int kk = k; kk < K; kk++) s20 += wp[2][kk] * xs[0][kk];
    out[2 * 4 + 0] = s20;
    float s30 = _mm512_reduce_add_ps(c30);
    for (int kk = k; kk < K; kk++) s30 += wp[3][kk] * xs[0][kk];
    out[3 * 4 + 0] = s30;
    float s40 = _mm512_reduce_add_ps(c40);
    for (int kk = k; kk < K; kk++) s40 += wp[4][kk] * xs[0][kk];
    out[4 * 4 + 0] = s40;
    float s50 = _mm512_reduce_add_ps(c50);
    for (int kk = k; kk < K; kk++) s50 += wp[5][kk] * xs[0][kk];
    out[5 * 4 + 0] = s50;
}
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq"))) void dot_rows6_avx512(
    const float * const * w, int K, const float * const * xs, int NT, float * out) {
    switch (NT) {
    case 1: dot_rows6_1_512(w, K, xs, out); break;
    case 2: dot_rows6_2_512(w, K, xs, out); break;
    case 3: dot_rows6_3_512(w, K, xs, out); break;
    default: dot_rows6_4_512(w, K, xs, out); break;
    }
}

// AVX-512 VNNI row GEMV for IQ2_XXS (16), IQ3_XXS (18), IQ3_S (21).
// Activation is token-major Q8 (x8[g*32+i], xm[g] f16-rounded scale, same
// rounding as cpu_xq).  A 64-value chunk packs two 32-value activation groups:
// dpbusd produces 16 int32 dwords (8 per group), which are converted to fp32
// and scaled per group, then accumulated into a 16-lane fp32 accumulator; only
// one horizontal reduction at the end of the whole row.  Weight grid bytes are
// unsigned magnitudes (0..62); the sign mask negates the signed activation
// bytes instead, matching dpbusd's unsigned-weight x signed-activation rule.
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq"))) inline __m512 vnni_scale_pair(float s0, float s1) {
    return _mm512_mask_blend_ps((__mmask16)0xFF00u, _mm512_set1_ps(s0), _mm512_set1_ps(s1));
}
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq"))) inline __m512 vnni_scale4(float s0, float s1, float s2,
                                                                                              float s3) {
    const __m512 mini = _mm512_castps128_ps512(_mm_set_ps(s3, s2, s1, s0));
    const __m512i idx = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    return _mm512_permutexvar_ps(idx, mini);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma"))) float qgemv_vnni_row_avx512(
    uint32_t type, const char * wrow, int K, const int8_t * x8, const float * xm) {
    __m512 acc = _mm512_setzero_ps();
    const __m512i zero_i = _mm512_setzero_si512();
    const int nblocks = K / 256;
    if (type == 16) {
        const block_iq2_xxs * blk = (const block_iq2_xxs *)wrow;
        for (int b = 0; b < nblocks; b++) {
            const float d = ggml_half_to_float(blk[b].d);
            const uint8_t * qs = (const uint8_t *)blk[b].qs;
            for (int ibp = 0; ibp < 4; ibp++) {
                uint64_t sm = 0;
                float db[2];
                uint32_t qidx[2];
                for (int j = 0; j < 2; j++) {
                    const int ib = 2 * ibp + j;
                    const uint8_t * base = qs + ib * 8;
                    uint32_t aux1;
                    std::memcpy(&aux1, base + 4, 4);
                    std::memcpy(&qidx[j], base, 4);
                    db[j] = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
                    for (int l = 0; l < 4; l++) {
                        const int gi = 4 * j + l;
                        const uint8_t sg = ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
                        sm |= (uint64_t)sg << (8 * gi);
                    }
                }
                const uint64_t idx8 = (uint64_t)qidx[0] | ((uint64_t)qidx[1] << 32);
                const __m512i idx = _mm512_cvtepu8_epi64(_mm_cvtsi64_si128((long long)idx8));
                const __m512i wu = _mm512_i64gather_epi64(idx, iq2xxs_grid, 8);
                const int g0 = b * 8 + 2 * ibp;
                const __m512i xv = _mm512_loadu_si512((const void *)(x8 + (size_t)g0 * 32));
                const __m512i xf = _mm512_mask_sub_epi8(xv, (__mmask64)sm, zero_i, xv);
                const __m512i dots = _mm512_dpbusd_epi32(zero_i, wu, xf);
                const __m512 sc = vnni_scale_pair(db[0] * xm[g0], db[1] * xm[g0 + 1]);
                acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dots), sc, acc);
            }
        }
        return _mm512_reduce_add_ps(acc);
    }
    if (type == 18) {
        const block_iq3_xxs * blk = (const block_iq3_xxs *)wrow;
        for (int b = 0; b < nblocks; b++) {
            const float d = ggml_half_to_float(blk[b].d);
            const uint8_t * qs = blk[b].qs;
            const uint8_t * ss = qs + 64;
            for (int ibp = 0; ibp < 4; ibp++) {
                uint64_t sm = 0;
                float db[2];
                for (int j = 0; j < 2; j++) {
                    const int ib = 2 * ibp + j;
                    uint32_t aux;
                    std::memcpy(&aux, ss + ib * 4, 4);
                    db[j] = d * (0.5f + (float)(aux >> 28)) * 0.5f;
                    for (int l = 0; l < 4; l++) {
                        const uint8_t sg = ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                        sm |= (uint64_t)sg << (8 * (4 * j + l));
                    }
                }
                const __m128i qbytes = _mm_loadu_si128((const __m128i *)(qs + ibp * 16));
                const __m512i idx = _mm512_cvtepu8_epi32(qbytes);
                const __m512i wu = _mm512_i32gather_epi32(idx, iq3xxs_grid, 4);
                const int g0 = b * 8 + 2 * ibp;
                const __m512i xv = _mm512_loadu_si512((const void *)(x8 + (size_t)g0 * 32));
                const __m512i xf = _mm512_mask_sub_epi8(xv, (__mmask64)sm, zero_i, xv);
                const __m512i dots = _mm512_dpbusd_epi32(zero_i, wu, xf);
                const __m512 sc = vnni_scale_pair(db[0] * xm[g0], db[1] * xm[g0 + 1]);
                acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dots), sc, acc);
            }
        }
        return _mm512_reduce_add_ps(acc);
    }
    if (type == 21) {
        const block_iq3_s * blk = (const block_iq3_s *)wrow;
        for (int b = 0; b < nblocks; b++) {
            const float d = ggml_half_to_float(blk[b].d);
            const uint8_t * qs = blk[b].qs;
            const uint8_t * qh = blk[b].qh;
            const uint8_t * signs = blk[b].signs;
            for (int p = 0; p < 4; p++) {
                uint64_t sm;
                std::memcpy(&sm, signs + p * 8, 8);
                const float db1 = d * (1.f + 2.f * (float)(blk[b].scales[p] & 0xf));
                const float db2 = d * (1.f + 2.f * (float)(blk[b].scales[p] >> 4));
                const __m128i qbytes = _mm_loadu_si128((const __m128i *)(qs + p * 16));
                __m512i idx = _mm512_cvtepu8_epi32(qbytes);
                const __mmask16 hi = (__mmask16)((uint16_t)qh[p * 2] | ((uint16_t)qh[p * 2 + 1] << 8));
                idx = _mm512_mask_or_epi32(idx, hi, idx, _mm512_set1_epi32(256));
                const __m512i wu = _mm512_i32gather_epi32(idx, iq3s_grid, 4);
                const int g0 = b * 8 + 2 * p;
                const __m512i xv = _mm512_loadu_si512((const void *)(x8 + (size_t)g0 * 32));
                const __m512i xf = _mm512_mask_sub_epi8(xv, (__mmask64)sm, zero_i, xv);
                const __m512i dots = _mm512_dpbusd_epi32(zero_i, wu, xf);
                const __m512 sc = vnni_scale_pair(db1 * xm[g0], db2 * xm[g0 + 1]);
                acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dots), sc, acc);
            }
        }
        return _mm512_reduce_add_ps(acc);
    }
    if (type == 17) {
        const block_iq2_xs * blk = (const block_iq2_xs *)wrow;
        for (int b = 0; b < nblocks; b++) {
            const float d = ggml_half_to_float(blk[b].d);
            const uint16_t * qs = blk[b].qs;
            for (int ibp = 0; ibp < 4; ibp++) {
                const __m128i qv = _mm_loadu_si128((const __m128i *)(qs + 8 * ibp));
                const __m128i gidx = _mm_and_si128(qv, _mm_set1_epi16(0x1ff));
                const __m512i idx = _mm512_cvtepu16_epi64(gidx);
                const __m512i wu = _mm512_i64gather_epi64(idx, iq2xs_grid, 8);
                uint64_t sm = 0;
                for (int j = 0; j < 8; j++) {
                    const uint16_t q = qs[8 * ibp + j];
                    const uint8_t sg = ksigns_iq2xs[q >> 9];
                    sm |= (uint64_t)sg << (8 * j);
                }
                const int ib0 = 2 * ibp, ib1 = ib0 + 1;
                const float db0a = d * (0.5f + (float)(blk[b].scales[ib0] & 0xf)) * 0.25f;
                const float db1a = d * (0.5f + (float)(blk[b].scales[ib0] >> 4)) * 0.25f;
                const float db0b = d * (0.5f + (float)(blk[b].scales[ib1] & 0xf)) * 0.25f;
                const float db1b = d * (0.5f + (float)(blk[b].scales[ib1] >> 4)) * 0.25f;
                const int g0 = b * 8 + 2 * ibp;
                const __m512i xv = _mm512_loadu_si512((const void *)(x8 + (size_t)g0 * 32));
                const __m512i xf = _mm512_mask_sub_epi8(xv, (__mmask64)sm, zero_i, xv);
                const __m512i dots = _mm512_dpbusd_epi32(zero_i, wu, xf);
                const __m512 sc = vnni_scale4(db0a * xm[g0], db1a * xm[g0], db0b * xm[g0 + 1],
                                              db1b * xm[g0 + 1]);
                acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dots), sc, acc);
            }
        }
        return _mm512_reduce_add_ps(acc);
    }
    if (type == 22) {
        const block_iq2_s * blk = (const block_iq2_s *)wrow;
        for (int b = 0; b < nblocks; b++) {
            const float d = ggml_half_to_float(blk[b].d);
            const uint8_t * qs = blk[b].qs;
            for (int ibp = 0; ibp < 4; ibp++) {
                const uint8_t * q = qs + ibp * 8;
                uint64_t idx8[8];
                for (int j = 0; j < 2; j++) {
                    const int ib = 2 * ibp + j;
                    const uint8_t qhb = blk[b].qh[ib];
                    for (int l = 0; l < 4; l++) {
                        idx8[4 * j + l] = (uint64_t)q[4 * j + l] |
                                          (uint64_t)((qhb << (8 - 2 * l)) & 0x300);
                    }
                }
                const __m512i idx = _mm512_loadu_si512((const void *)idx8);
                const __m512i wu = _mm512_i64gather_epi64(idx, iq2s_grid, 8);
                uint64_t sm;
                std::memcpy(&sm, qs + 32 + ibp * 8, 8);
                const int ib0 = 2 * ibp, ib1 = ib0 + 1;
                const float db0a = d * (0.5f + (float)(blk[b].scales[ib0] & 0xf)) * 0.25f;
                const float db1a = d * (0.5f + (float)(blk[b].scales[ib0] >> 4)) * 0.25f;
                const float db0b = d * (0.5f + (float)(blk[b].scales[ib1] & 0xf)) * 0.25f;
                const float db1b = d * (0.5f + (float)(blk[b].scales[ib1] >> 4)) * 0.25f;
                const int g0 = b * 8 + 2 * ibp;
                const __m512i xv = _mm512_loadu_si512((const void *)(x8 + (size_t)g0 * 32));
                const __m512i xf = _mm512_mask_sub_epi8(xv, (__mmask64)sm, zero_i, xv);
                const __m512i dots = _mm512_dpbusd_epi32(zero_i, wu, xf);
                const __m512 sc = vnni_scale4(db0a * xm[g0], db1a * xm[g0], db0b * xm[g0 + 1],
                                              db1b * xm[g0 + 1]);
                acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dots), sc, acc);
            }
        }
        return _mm512_reduce_add_ps(acc);
    }
    if (type == 39) {
        static const uint8_t magtab_s[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12};
        const __m512i magtab = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)magtab_s));
        const __m512i m0f = _mm512_set1_epi8(0x0f);
        const __m512i signbit = _mm512_set1_epi8(0x08);
        const block_mxfp4 * blk = (const block_mxfp4 *)wrow;
        for (int b = 0; b < nblocks; b++) {
            for (int p = 0; p < 4; p++) {
                const block_mxfp4 & a = blk[b * 8 + 2 * p];
                const block_mxfp4 & c = blk[b * 8 + 2 * p + 1];
                const float d0 = mxfp4_e8m0_to_fp32_half(a.e) * 0.5f;
                const float d1 = mxfp4_e8m0_to_fp32_half(c.e) * 0.5f;
                const __m128i qa = _mm_loadu_si128((const __m128i *)a.qs);
                const __m128i qc = _mm_loadu_si128((const __m128i *)c.qs);
                const __m128i la = _mm_and_si128(qa, _mm_set1_epi8(0x0f));
                const __m128i ha = _mm_and_si128(_mm_srli_epi16(qa, 4), _mm_set1_epi8(0x0f));
                const __m128i lc = _mm_and_si128(qc, _mm_set1_epi8(0x0f));
                const __m128i hc = _mm_and_si128(_mm_srli_epi16(qc, 4), _mm_set1_epi8(0x0f));
                __m512i idx = _mm512_castsi128_si512(la);
                idx = _mm512_inserti32x4(idx, ha, 1);
                idx = _mm512_inserti32x4(idx, lc, 2);
                idx = _mm512_inserti32x4(idx, hc, 3);
                const __m512i wu = _mm512_shuffle_epi8(magtab, idx);
                const __mmask64 sm = _mm512_test_epi8_mask(idx, signbit);
                const int g0 = b * 8 + 2 * p;
                const __m512i xv = _mm512_loadu_si512((const void *)(x8 + (size_t)g0 * 32));
                const __m512i xf = _mm512_mask_sub_epi8(xv, sm, zero_i, xv);
                const __m512i dots = _mm512_dpbusd_epi32(zero_i, wu, xf);
                const __m512 sc = vnni_scale_pair(d0 * xm[g0], d1 * xm[g0 + 1]);
                acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dots), sc, acc);
            }
        }
        return _mm512_reduce_add_ps(acc);
    }
    return 0.f;
}

// Decode one IQ2/IQ3/MXFP4 weight row into the compact multi-token cache.  The
// 64-value chunk layout matches qgemv_vnni_row's dpbusd lane order exactly:
// signed int8 grid values (64 bytes), 16 int32 correction lanes
// (-128 * sum of each 4-byte lane's signed weights, so dpbusd against unsigned
// x+128 activations yields sum(x*w) directly without a per-row sign flip), and
// four fp32 scales applied to four 16-value lanes.  IQ2_XS/IQ2_S use their two
// half-group scales per 32 values; the other formats repeat their 32-value
// scale into both halves.  One decode per weight row is amortised over every
// token of the expert, so a P>=3 prefill never re-decodes a weight tile per
// token tile.
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni"), always_inline)) inline void vnni_store_chunk(
    uint8_t * dst, int32_t * corr_out, int c, __m512i wu, uint64_t sm) {
    const __m512i zero_i = _mm512_setzero_si512();
    const __m512i sw = _mm512_mask_sub_epi8(wu, (__mmask64)sm, zero_i, wu);
    _mm512_storeu_si512((void *)(dst + (size_t)c * 64), sw);
    const __m512i sum = _mm512_dpbusd_epi32(zero_i, _mm512_set1_epi8(1), sw);
    _mm512_storeu_si512((void *)(corr_out + (size_t)c * 16),
                        _mm512_mullo_epi32(sum, _mm512_set1_epi32(-128)));
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni"))) void qgemv_vnni_decode_avx512(
    uint32_t type, const char * wrow, int K, uint8_t * dst) {
    int32_t * corr_out = (int32_t *)(dst + vnni_corr_off(K));
    float * scale_out = (float *)(dst + vnni_scale_off(K));
    const int nblocks = K / 256;
    if (type == 16) {
        const block_iq2_xxs * blk = (const block_iq2_xxs *)wrow;
        for (int b = 0; b < nblocks; b++) {
            const float d = ggml_half_to_float(blk[b].d);
            const uint8_t * qs = (const uint8_t *)blk[b].qs;
            for (int ibp = 0; ibp < 4; ibp++) {
                uint64_t sm = 0;
                float db[2];
                uint32_t qidx[2];
                for (int j = 0; j < 2; j++) {
                    const int ib = 2 * ibp + j;
                    const uint8_t * base = qs + ib * 8;
                    uint32_t aux1;
                    std::memcpy(&aux1, base + 4, 4);
                    std::memcpy(&qidx[j], base, 4);
                    db[j] = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
                    for (int l = 0; l < 4; l++) {
                        const int gi = 4 * j + l;
                        const uint8_t sg = ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
                        sm |= (uint64_t)sg << (8 * gi);
                    }
                }
                const uint64_t idx8 = (uint64_t)qidx[0] | ((uint64_t)qidx[1] << 32);
                const __m512i idx = _mm512_cvtepu8_epi64(_mm_cvtsi64_si128((long long)idx8));
                const __m512i wu = _mm512_i64gather_epi64(idx, iq2xxs_grid, 8);
                const int c = b * 4 + ibp;
                vnni_store_chunk(dst, corr_out, c, wu, sm);
                scale_out[c * 4 + 0] = db[0];
                scale_out[c * 4 + 1] = db[0];
                scale_out[c * 4 + 2] = db[1];
                scale_out[c * 4 + 3] = db[1];
            }
        }
        return;
    }
    if (type == 18) {
        const block_iq3_xxs * blk = (const block_iq3_xxs *)wrow;
        for (int b = 0; b < nblocks; b++) {
            const float d = ggml_half_to_float(blk[b].d);
            const uint8_t * qs = blk[b].qs;
            const uint8_t * ss = qs + 64;
            for (int ibp = 0; ibp < 4; ibp++) {
                uint64_t sm = 0;
                float db[2];
                for (int j = 0; j < 2; j++) {
                    const int ib = 2 * ibp + j;
                    uint32_t aux;
                    std::memcpy(&aux, ss + ib * 4, 4);
                    db[j] = d * (0.5f + (float)(aux >> 28)) * 0.5f;
                    for (int l = 0; l < 4; l++) {
                        const uint8_t sg = ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                        sm |= (uint64_t)sg << (8 * (4 * j + l));
                    }
                }
                const __m128i qbytes = _mm_loadu_si128((const __m128i *)(qs + ibp * 16));
                const __m512i idx = _mm512_cvtepu8_epi32(qbytes);
                const __m512i wu = _mm512_i32gather_epi32(idx, iq3xxs_grid, 4);
                const int c = b * 4 + ibp;
                vnni_store_chunk(dst, corr_out, c, wu, sm);
                scale_out[c * 4 + 0] = db[0];
                scale_out[c * 4 + 1] = db[0];
                scale_out[c * 4 + 2] = db[1];
                scale_out[c * 4 + 3] = db[1];
            }
        }
        return;
    }
    if (type == 21) {
        const block_iq3_s * blk = (const block_iq3_s *)wrow;
        for (int b = 0; b < nblocks; b++) {
            const float d = ggml_half_to_float(blk[b].d);
            const uint8_t * qs = blk[b].qs;
            const uint8_t * qh = blk[b].qh;
            const uint8_t * signs = blk[b].signs;
            for (int p = 0; p < 4; p++) {
                uint64_t sm;
                std::memcpy(&sm, signs + p * 8, 8);
                const float db1 = d * (1.f + 2.f * (float)(blk[b].scales[p] & 0xf));
                const float db2 = d * (1.f + 2.f * (float)(blk[b].scales[p] >> 4));
                const __m128i qbytes = _mm_loadu_si128((const __m128i *)(qs + p * 16));
                __m512i idx = _mm512_cvtepu8_epi32(qbytes);
                const __mmask16 hi = (__mmask16)((uint16_t)qh[p * 2] | ((uint16_t)qh[p * 2 + 1] << 8));
                idx = _mm512_mask_or_epi32(idx, hi, idx, _mm512_set1_epi32(256));
                const __m512i wu = _mm512_i32gather_epi32(idx, iq3s_grid, 4);
                const int c = b * 4 + p;
                vnni_store_chunk(dst, corr_out, c, wu, sm);
                scale_out[c * 4 + 0] = db1;
                scale_out[c * 4 + 1] = db1;
                scale_out[c * 4 + 2] = db2;
                scale_out[c * 4 + 3] = db2;
            }
        }
        return;
    }
    if (type == 17) {
        const block_iq2_xs * blk = (const block_iq2_xs *)wrow;
        for (int b = 0; b < nblocks; b++) {
            const float d = ggml_half_to_float(blk[b].d);
            const uint16_t * qs = blk[b].qs;
            for (int ibp = 0; ibp < 4; ibp++) {
                const __m128i qv = _mm_loadu_si128((const __m128i *)(qs + 8 * ibp));
                const __m128i gidx = _mm_and_si128(qv, _mm_set1_epi16(0x1ff));
                const __m512i idx = _mm512_cvtepu16_epi64(gidx);
                const __m512i wu = _mm512_i64gather_epi64(idx, iq2xs_grid, 8);
                uint64_t sm = 0;
                for (int j = 0; j < 8; j++) {
                    const uint16_t q = qs[8 * ibp + j];
                    const uint8_t sg = ksigns_iq2xs[q >> 9];
                    sm |= (uint64_t)sg << (8 * j);
                }
                const int ib0 = 2 * ibp, ib1 = ib0 + 1;
                const float db0a = d * (0.5f + (float)(blk[b].scales[ib0] & 0xf)) * 0.25f;
                const float db1a = d * (0.5f + (float)(blk[b].scales[ib0] >> 4)) * 0.25f;
                const float db0b = d * (0.5f + (float)(blk[b].scales[ib1] & 0xf)) * 0.25f;
                const float db1b = d * (0.5f + (float)(blk[b].scales[ib1] >> 4)) * 0.25f;
                const int c = b * 4 + ibp;
                vnni_store_chunk(dst, corr_out, c, wu, sm);
                scale_out[c * 4 + 0] = db0a;
                scale_out[c * 4 + 1] = db1a;
                scale_out[c * 4 + 2] = db0b;
                scale_out[c * 4 + 3] = db1b;
            }
        }
        return;
    }
    if (type == 22) {
        const block_iq2_s * blk = (const block_iq2_s *)wrow;
        for (int b = 0; b < nblocks; b++) {
            const float d = ggml_half_to_float(blk[b].d);
            const uint8_t * qs = blk[b].qs;
            for (int ibp = 0; ibp < 4; ibp++) {
                const uint8_t * q = qs + ibp * 8;
                uint64_t idx8[8];
                for (int j = 0; j < 2; j++) {
                    const int ib = 2 * ibp + j;
                    const uint8_t qhb = blk[b].qh[ib];
                    for (int l = 0; l < 4; l++) {
                        idx8[4 * j + l] = (uint64_t)q[4 * j + l] |
                                          (uint64_t)((qhb << (8 - 2 * l)) & 0x300);
                    }
                }
                const __m512i idx = _mm512_loadu_si512((const void *)idx8);
                const __m512i wu = _mm512_i64gather_epi64(idx, iq2s_grid, 8);
                uint64_t sm;
                std::memcpy(&sm, qs + 32 + ibp * 8, 8);
                const int ib0 = 2 * ibp, ib1 = ib0 + 1;
                const float db0a = d * (0.5f + (float)(blk[b].scales[ib0] & 0xf)) * 0.25f;
                const float db1a = d * (0.5f + (float)(blk[b].scales[ib0] >> 4)) * 0.25f;
                const float db0b = d * (0.5f + (float)(blk[b].scales[ib1] & 0xf)) * 0.25f;
                const float db1b = d * (0.5f + (float)(blk[b].scales[ib1] >> 4)) * 0.25f;
                const int c = b * 4 + ibp;
                vnni_store_chunk(dst, corr_out, c, wu, sm);
                scale_out[c * 4 + 0] = db0a;
                scale_out[c * 4 + 1] = db1a;
                scale_out[c * 4 + 2] = db0b;
                scale_out[c * 4 + 3] = db1b;
            }
        }
        return;
    }
    if (type == 39) {
        static const uint8_t magtab_s[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12};
        const __m512i magtab = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)magtab_s));
        const __m512i signbit = _mm512_set1_epi8(0x08);
        const block_mxfp4 * blk = (const block_mxfp4 *)wrow;
        for (int b = 0; b < nblocks; b++) {
            for (int p = 0; p < 4; p++) {
                const block_mxfp4 & a = blk[b * 8 + 2 * p];
                const block_mxfp4 & cblk = blk[b * 8 + 2 * p + 1];
                const float d0 = mxfp4_e8m0_to_fp32_half(a.e) * 0.5f;
                const float d1 = mxfp4_e8m0_to_fp32_half(cblk.e) * 0.5f;
                const __m128i qa = _mm_loadu_si128((const __m128i *)a.qs);
                const __m128i qc = _mm_loadu_si128((const __m128i *)cblk.qs);
                const __m128i la = _mm_and_si128(qa, _mm_set1_epi8(0x0f));
                const __m128i ha = _mm_and_si128(_mm_srli_epi16(qa, 4), _mm_set1_epi8(0x0f));
                const __m128i lc = _mm_and_si128(qc, _mm_set1_epi8(0x0f));
                const __m128i hc = _mm_and_si128(_mm_srli_epi16(qc, 4), _mm_set1_epi8(0x0f));
                __m512i idx = _mm512_castsi128_si512(la);
                idx = _mm512_inserti32x4(idx, ha, 1);
                idx = _mm512_inserti32x4(idx, lc, 2);
                idx = _mm512_inserti32x4(idx, hc, 3);
                const __m512i wu = _mm512_shuffle_epi8(magtab, idx);
                const __mmask64 sm = _mm512_test_epi8_mask(idx, signbit);
                const int c = b * 4 + p;
                vnni_store_chunk(dst, corr_out, c, wu, (uint64_t)sm);
                scale_out[c * 4 + 0] = d0;
                scale_out[c * 4 + 1] = d0;
                scale_out[c * 4 + 2] = d1;
                scale_out[c * 4 + 3] = d1;
            }
        }
        return;
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,fma"), always_inline)) inline __m512 vnni_scale4_vec(
    const float * s4) {
    const __m512 mini = _mm512_castps128_ps512(_mm_loadu_ps(s4));
    const __m512i idx = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    return _mm512_permutexvar_ps(idx, mini);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,fma"), always_inline)) inline __m512 vnni_pair_vec(
    float s0, float s1) {
    return _mm512_mask_blend_ps((__mmask16)0xFF00u, _mm512_set1_ps(s0), _mm512_set1_ps(s1));
}

template <int NQ>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,fma"))) void qgemv_vnni_rows4_pass(
    const uint8_t * const * rows, int K, const int8_t * const * x8, const float * const * xm, int t_off,
    float * out) {
    const uint8_t * wgt[4];
    const int32_t * corr[4];
    const float * wsc[4];
    const size_t corr_off = vnni_corr_off(K);
    const size_t scale_off = vnni_scale_off(K);
    for (int r = 0; r < 4; r++) {
        wgt[r] = rows[r];
        corr[r] = (const int32_t *)(rows[r] + corr_off);
        wsc[r] = (const float *)(rows[r] + scale_off);
    }
    __m512 acc[4][NQ];
    for (int r = 0; r < 4; r++) {
        for (int t = 0; t < NQ; t++) {
            acc[r][t] = _mm512_setzero_ps();
        }
    }
    const __m512i signbit80 = _mm512_set1_epi8((char)0x80);
    const int nchunks = K / 64;
    for (int c = 0; c < nchunks; c++) {
        const size_t co = (size_t)c * 64;
        const int g = c * 2;
        // Token-outer order keeps the four decoded weight vectors live and
        // computes each token's unsigned activation and scale once per chunk.
        // Signed weights + precomputed -128*sum(w) lane corrections let each
        // dpbusd start from the correction vector (loaded straight into the
        // accumulator), so there is no sign flip or zeroing per row/token.
        // Passing at most two tokens keeps 4*NQ fp32 accumulators (<=8) plus
        // four weight vectors in registers without spilling.
        __m512i wu[4];
        __m512 wsc16[4];
        for (int r = 0; r < 4; r++) {
            wu[r] = _mm512_loadu_si512((const void *)(wgt[r] + co));
            wsc16[r] = vnni_scale4_vec(wsc[r] + (size_t)c * 4);
        }
        for (int t = 0; t < NQ; t++) {
            const __m512i xv = _mm512_loadu_si512((const void *)(x8[t] + co));
            const __m512i xu = _mm512_xor_si512(xv, signbit80);
            const __m512 xscale = vnni_pair_vec(xm[t][g], xm[t][g + 1]);
            for (int r = 0; r < 4; r++) {
                __m512i dots = _mm512_loadu_si512((const void *)(corr[r] + (size_t)c * 16));
                dots = _mm512_dpbusd_epi32(dots, xu, wu[r]);
                const __m512 sc = _mm512_mul_ps(wsc16[r], xscale);
                acc[r][t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dots), sc, acc[r][t]);
            }
        }
    }
    for (int r = 0; r < 4; r++) {
        for (int t = 0; t < NQ; t++) {
            out[r * 4 + t_off + t] = _mm512_reduce_add_ps(acc[r][t]);
        }
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,fma"))) void qgemv_vnni_rows4_avx512(
    const uint8_t * const * rows, int K, const int8_t * const * x8, const float * const * xm, int nt, float * out) {
    switch (nt) {
    case 1:
        qgemv_vnni_rows4_pass<1>(rows, K, x8, xm, 0, out);
        break;
    case 2:
        qgemv_vnni_rows4_pass<2>(rows, K, x8, xm, 0, out);
        break;
    case 3:
        qgemv_vnni_rows4_pass<2>(rows, K, x8, xm, 0, out);
        qgemv_vnni_rows4_pass<1>(rows, K, x8 + 2, xm + 2, 2, out);
        break;
    default:
        qgemv_vnni_rows4_pass<2>(rows, K, x8, xm, 0, out);
        qgemv_vnni_rows4_pass<2>(rows, K, x8 + 2, xm + 2, 2, out);
        break;
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq"))) float qgemv_sb_avx512(uint32_t type, const char * w,
                                                                                 const float * x) {
    switch (type) {
    // The i9-10940X AVX-512 downclocks enough that the 256-bit path is faster
    // for IQ2/IQ3_S; AVX-512 wins for IQ3_XXS and MXFP4 gathers.
    case 16: return qgemv_sb_avx2(type, w, x);
    case 17: return qgemv_sb_avx2(type, w, x);
    case 18: return iq3_xxs_dot_sb_512((const block_iq3_xxs *)w, x);
    case 21: return qgemv_sb_avx2(type, w, x);
    case 22: return qgemv_sb_avx2(type, w, x);
    case 39: return mxfp4_dot_sb_512((const block_mxfp4 *)w, x);
    default: return qgemv_sb_avx2(type, w, x);
    }
}

__attribute__((target("avx2,fma"))) float qgemv_sb_avx2(uint32_t type, const char * w, const float * x) {
    switch (type) {
    case 12: return q4k_dot_sb((const block_q4_K *)w, x);
    case 13: return q5k_dot_sb((const block_q5_K *)w, x);
    case 14: return q6k_dot_sb((const block_q6_K *)w, x);
    case 8: return q8_0_dot_sb((const block_q8_0 *)w, x);
    case 16: return iq2_xxs_dot_sb((const block_iq2_xxs *)w, x);
    case 17: return iq2_xs_dot_sb((const block_iq2_xs *)w, x);
    case 18: return iq3_xxs_dot_sb((const block_iq3_xxs *)w, x);
    case 21: return iq3_s_dot_sb((const block_iq3_s *)w, x);
    case 22: return iq2_s_dot_sb((const block_iq2_s *)w, x);
    case 39: return mxfp4_dot_sb((const block_mxfp4 *)w, x);
    default: return 0.0f;
    }
}

// runtime dispatch table (resolved once)
struct isa_table : cpu_isa_dispatch {
    isa_table() {
        switch (cpu_best_isa()) {
        case cpu_isa::avx512:
            dot_f32 = dot_f32_avx512;
            sumsq = sumsq_f32_avx512;
            break;
        case cpu_isa::avx2:
            dot_f32 = dot_f32_avx2;
            sumsq = sumsq_f32_avx2;
            break;
        default:
            dot_f32 = nullptr;
            sumsq = nullptr;
            break;
        }
        if (!dot_f32) {
            dot_f32 = [](const float * a, const float * b, int n) {
                float s = 0;
                for (int i = 0; i < n; i++) {
                    s += a[i] * b[i];
                }
                return s;
            };
            sumsq = [](const float * a, int n) {
                float s = 0;
                for (int i = 0; i < n; i++) {
                    s += a[i] * a[i];
                }
                return s;
            };
        }
        if (cpu_best_isa() == cpu_isa::avx512 && cpu_features_of().avx512vnni) {
            dot_i8 = dot_i8_avx512;
        } else if (cpu_has_avxvnni()) {
            dot_i8 = dot_i8_vnni;
        } else if (cpu_best_isa() != cpu_isa::scalar) {
            dot_i8 = dot_i8_avx2;
        } else {
            dot_i8 = [](const uint8_t * w, const int8_t * x, int n) {
                int32_t s = 0;
                for (int i = 0; i < n; i++) {
                    s += (int)w[i] * (int)x[i];
                }
                return s;
            };
        }
        if (cpu_best_isa() == cpu_isa::avx512 && cpu_features_of().avx512f && cpu_features_of().avx512bw) {
            qgemv_sb = qgemv_sb_avx512;
            qdequant_sb = qdequant_sb_avx512;
            dot_rows6 = dot_rows6_avx512;
            qgemv_vnni_row = cpu_features_of().avx512vnni ? qgemv_vnni_row_avx512 : nullptr;
            qgemv_vnni_decode = cpu_features_of().avx512vnni ? qgemv_vnni_decode_avx512 : nullptr;
            qgemv_vnni_rows4 = cpu_features_of().avx512vnni ? qgemv_vnni_rows4_avx512 : nullptr;
        } else if (cpu_best_isa() != cpu_isa::scalar) {
            qgemv_sb = qgemv_sb_avx2;
            qdequant_sb = qdequant_sb_avx2;
            dot_rows6 = nullptr;
            qgemv_vnni_row = nullptr;
            qgemv_vnni_decode = nullptr;
            qgemv_vnni_rows4 = nullptr;
        } else {
            qgemv_sb = nullptr;
            qdequant_sb = nullptr;
            dot_rows6 = nullptr;
            qgemv_vnni_row = nullptr;
            qgemv_vnni_decode = nullptr;
            qgemv_vnni_rows4 = nullptr;
        }
    }
};

} // namespace

const cpu_isa_dispatch & isa() {
    static const isa_table t;
    return t;
}

int cpu_thread_count() {
    return detect_threads();
}

void cpu_set_thread_count(int n) {
    g_cpu_threads_override = n > 0 ? n : 0;
}

void cpu_par(int n, const std::function<void(int)> & fn) {
    thread_pool::get().run(n, fn);
}

// ------------------------------------------------------------- weight dequant
int sb_bytes(uint32_t type) {
    switch (type) {
    case 11: return 110;
    case 12: return 144;
    case 13: return 176;
    case 14: return 210;
    case 20: return 8 * 18; // 8 IQ4_NL blocks per 256-value superblock
    case 23: return 136;
    case 42: return 4 * 18; // 4 Q2_0 blocks per 256-value superblock
    case 8: return 8 * 34; // 8 Q8_0 blocks per 256-value superblock
    case 16: return 66;    // IQ2_XXS
    case 17: return 74;    // IQ2_XS
    case 18: return 98;    // IQ3_XXS
    case 21: return 110;   // IQ3_S
    case 22: return 82;    // IQ2_S
    case 39: return 8 * 17; // 8 MXFP4 blocks per 256 values
    case 7: return 8 * 24; // 8 Q5_1 blocks per 256-value superblock
    case 1:
    case 30: return 256 * 2; // f16 / bf16
    case 0: return 1024;
    default: return 0;
    }
}

int sb_step(uint32_t type) {
    (void)type;
    return 256; // every supported format dequantizes 256 values per call
}

int dequant_sb(uint32_t type, const char * p, float * dst) {
    switch (type) {
    case 12:
        dequantize_block_q4_K((const block_q4_K *)p, dst);
        return 256;
    case 13:
        dequantize_block_q5_K((const block_q5_K *)p, dst);
        return 256;
    case 14:
        dequantize_block_q6_K((const block_q6_K *)p, dst);
        return 256;
    case 8:
        for (int b = 0; b < 8; b++) {
            dequantize_block_q8_0((const block_q8_0 *)(p + b * 34), dst + b * 32);
        }
        return 256;
    case 7:
        for (int b = 0; b < 8; b++) {
            dequantize_block_q5_1((const block_q5_1 *)(p + b * 24), dst + b * 32);
        }
        return 256;
    case 1:
        for (int i = 0; i < 256; i++) {
            dst[i] = ggml_half_to_float(((const uint16_t *)p)[i]);
        }
        return 256;
    case 30:
        for (int i = 0; i < 256; i++) {
            dst[i] = ggml_bf16_to_float(((const uint16_t *)p)[i]);
        }
        return 256;
    case 11:
        dequantize_block_q3_K((const block_q3_K *)p, dst);
        return 256;
    case 20:
        for (int b = 0; b < 8; b++) {
            dequantize_block_iq4_nl((const block_iq4_nl *)(p + b * 18), dst + b * 32);
        }
        return 256;
    case 16:
        dequantize_block_iq2_xxs((const block_iq2_xxs *)p, dst);
        return 256;
    case 17:
        dequantize_block_iq2_xs((const block_iq2_xs *)p, dst);
        return 256;
    case 18:
        dequantize_block_iq3_xxs((const block_iq3_xxs *)p, dst);
        return 256;
    case 21:
        dequantize_block_iq3_s((const block_iq3_s *)p, dst);
        return 256;
    case 22:
        dequantize_block_iq2_s((const block_iq2_s *)p, dst);
        return 256;
    case 39:
        for (int b = 0; b < 8; b++) {
            dequantize_block_mxfp4((const block_mxfp4 *)(p + b * 17), dst + b * 32);
        }
        return 256;
    case 23:
        dequantize_block_iq4_xs((const block_iq4_xs *)p, dst);
        return 256;
    case 42:
        for (int b = 0; b < 4; b++) {
            dequantize_block_q2_0((const block_q2_0 *)(p + b * 18), dst + b * 64);
        }
        return 256;
    case 0:
        std::memcpy(dst, p, 256 * 4);
        return 256;
    default:
        return 0;
    }
}

void gemv_row(uint32_t type, const char * wrow, const float * x, const float * up, int K, float alpha,
              const float * residual, float * out) {
    const int step = sb_step(type);
    const int bytes = sb_bytes(type);
    if (type == 0) {
        const float s = dot_f32(x, (const float *)wrow, K);
        *out = alpha * s + (residual ? *residual : 0.0f);
        return;
    }
    float acc = 0.0f;
    float tmp[256];
    float xa[256];
    const bool need_act = (up != nullptr);
    // the fused single-pass dot only knows the K-quant/native types; the
    // IQ/Q3_K formats fall back to dequantize + fp32 dot
    const bool fused = (isa().qgemv_sb != nullptr) && cpu_fused_gemv_type(type);
    for (int off = 0; off < K; off += step) {
        const char * wp = wrow + (size_t)(off / step) * bytes;
        const float * xr;
        if (need_act) {
            for (int i = 0; i < step; i++) {
                xa[i] = cpu_silu(x[off + i]) * up[off + i];
            }
            xr = xa;
        } else {
            xr = x + off;
        }
        if (fused) {
            acc += isa().qgemv_sb(type, wp, xr);
        } else {
            const int n = dequant_sb(type, wp, tmp);
            acc += dot_f32(tmp, xr, n);
        }
    }
    *out = alpha * acc + (residual ? *residual : 0.0f);
}

// ------------------------------------------------------------------ RMSNorm
void rmsnorm_row(const float * x, const float * w, float * out, int n, float eps) {
    const float ss = sumsq_f32(x, n);
    const float scale = 1.0f / std::sqrt(ss / n + eps);
    for (int i = 0; i < n; i++) {
        out[i] = x[i] * scale * w[i];
    }
}

void rmsnorm_inplace(float * x, const float * w, int n, float eps) {
    const float ss = sumsq_f32(x, n);
    const float scale = 1.0f / std::sqrt(ss / n + eps);
    for (int i = 0; i < n; i++) {
        x[i] *= scale * w[i];
    }
}

} // namespace si
