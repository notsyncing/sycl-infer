#include "log.h"

// DeepSeek-V4.1-Flash GPU forward (`deepseek41`), the device counterpart of the
// validated host forward in arch/deepseek41/forward_host.cpp.  See docs/design/23-deepseek41.md.
//
// What runs where:
//   * device: the token embedding expand, every dense GEMV (q LoRA, kv, the 8
//     wo_a groups + wo_b, the shared expert, the router's logits, the head),
//     RMSNorm, the mHC mixer, MLA attention, the compressor, the indexer score,
//     the fp8/fp4 activations, and the routed expert GEMVs (IQ2 raw or any
//     GGUF type the generic fp32 GEMV reads).
//   * host: the Engram n-gram hash and its 24-row gather through the direct-
//     mapped RAM/pread tier (the 126 GiB table is never uploaded), the expert
//     LRU, the sampler, and the expert H2D copies.  The router, DSA top-k,
//     candidate blocks, score masking and compact-row gather all run on the
//     device now; prefill batches the router (one launch + one id/weight D2H
//     per layer/chunk) and uses the encoder/decoder split; decode keeps the
//     single-token path but no longer D2H's the indexer scores.
//
// The layer split is the engine's `--layer-map`; every layer's window ring and
// each KV source's compressed cache live on the device that owns the layer.
// With `0-19:gpu.0,20-39:gpu.1` the compressed-cache dependency falls exactly
// on the partition boundary (layers 21..39 read layer 20's cache on gpu.1), so
// only the 4-stream hidden state and the lagged `pre` mix cross the boundary.
//
// Environment:
//   PF_DS41_GPU=0      force the host forward
//   PF_DS41_BANK=0     disable the routed-expert bank (one staging slot/layer)
//   PF_DS41_TIME=1     per-phase decode timing (adds a wait per phase)
//   PF_DS41_STATS=1    routing / upload counts
//   PF_DS41_NOQ=1      disable the fp8/fp4 activation roundings (debug)
//   PF_DS41_ENG_BF16=1 round the Engram gather to bf16 (torch path A/B)
//   PF_DS41_CHECK=1    compare the first token's logits against the host forward
//   PF_DS41_SPLIT=1    split each layer's routed experts across BOTH cards so
//                      the two PCIe links upload concurrently (default off;
//                      A/B against the unsplit path).  PF_DS41_SPLIT_RATIO is
//                      the share of expert ids on card 0 (default 0.34 = the
//                      measured 5.18:9.98 GB/s link ratio);
//                      PF_DS41_BANK0_MB / PF_DS41_BANK1_MB override the two
//                      cards' bank budgets (defaults split --moe-vram-mb by the
//                      same ratio).  PF_DS41_ABL=nomoe|noattn|nohead is a
//                      wrong-output timing ablation.
//   PF_DS41_BATCH_PF=8|16|32|64|128|256  layer-major prefill chunk (default
//                      128, or 256 when ctx <= 1024; 0 selects the legacy
//                      per-token loop).  256 lets a ~200-token prompt prefill
//                      the encoder in one chunk; it costs ~65 MB extra scratch.  Prompt prefill runs
//                      the encoder layers over all prompt chunks and the
//                      decoder layers only over the trailing 128-token window.
//   PF_DS41_HYBRID=1   host cold-expert tier (single-token + prefill).  In a
//                      batched prefill the cold experts are split by token
//                      group size between CPU and GPU upload (ratio default
//                      0.4, PF_DS41_HYBRID_RATIO overrides); grouped CPU
//                      experts reuse one vectorized weight decode across all
//                      tokens of the group (see cpu_moe_experts).
//   PF_DS41_CHUNK_MERGE=0|1|N  memory-bounded cross-chunk routing merge
//                      (default auto = budgeted rows; 0 disables for A/B; N =
//                      requested macro-group rows).  The encoder runs a macro
//                      group of N prompt tokens layer-major, routing all rows
//                      of the group at each layer and uploading/computing each
//                      cold expert once per layer for the merged token group.
//                      Device/host macro buffers are capped by
//                      PF_DS41_CHUNK_MERGE_MB (per-card default 192 MiB) and
//                      PF_DS41_CHUNK_MERGE_HOST_MB (default 1024 MiB); a
//                      disabled/unsupported config falls back to the serial
//                      chunk-major path.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <sycl/sycl.hpp>

#include "ds41_attn.h"
#include "ds41_hc.h"
#include "ds41_iq2.h"
#include "ds41_iq2_tables.h"
#include "ds41_ops.h"
#include "backend/cpu/cpu_types.h"
#include "ds41_mxfp4.h"
#include "dnnl_gemm.h"
#include "engine.h"
#include "arch/deepseek41/dense_store.h"
#include "arch/deepseek41/engram_cache.h"
#include "arch/deepseek41/exec_merge.h"
#include "arch/deepseek41/exec_plan.h"
#include "arch/deepseek41/draft_model.h"
#include "arch/deepseek41/draft_plan.h"
#include "arch/deepseek41/forward.h"
#include "arch/deepseek41/accessors.h"
#include "arch/deepseek41/hparams.h"
#include "quant.h"
#include "sampler.h"
#include "common/env.h"

namespace si {

using namespace sycl;

namespace {

// ===========================================================================
// Scalar helpers shared with the host reference (arch/deepseek41/forward_host.cpp).
// ===========================================================================
inline float sigmoidg(float x) { return 1.f / (1.f + sycl::exp(-x)); }
inline float silug(float x) { return x / (1.f + sycl::exp(-x)); }
inline float softplusg(float x) { return x > 20.f ? x : sycl::log1p(sycl::exp(x)); }

inline float pow2g(int e) {
    union {
        uint32_t u;
        float f;
    } v;
    v.u = (uint32_t)(e + 127) << 23;
    return v.f;
}

// E4M3FN nearest representable (round to nearest even), same bits trick as the
// host reference and ds41_attn.cpp.
inline float e4m3g(float v) {
    const bool neg = sycl::signbit(v);
    float a = sycl::fabs(v);
    if (!(a > 0.f)) {
        return neg ? -0.0f : 0.0f;
    }
    if (a >= 448.f) {
        return neg ? -448.f : 448.f;
    }
    union {
        float f;
        uint32_t u;
    } bits;
    bits.f = a;
    const uint32_t u = bits.u;
    const int E = (int)((u >> 23) & 0xffu) - 127;
    const float step = (E < -6) ? pow2g(-9) : pow2g(E - 3);
    float out = sycl::rint(a / step) * step;
    if (out > 448.f) {
        out = 448.f;
    }
    return neg ? -out : out;
}

// fp8_round_row: one power-of-two scale per 32 values.  The exponent is taken
// from the float bits (exact) rather than via log2/exp2, which measured ~3.7%
// off on this device in the ds41_attn probe.
void fp8_round_launch(queue & q, float * v, int n) {
    if (!v || n <= 0) {
        return;
    }
    q.parallel_for(range<1>((size_t)((n + 31) / 32)), [=](id<1> ib) {
        const int b = (int)ib[0] * 32;
        const int m = sycl::min(32, n - b);
        float amax = 1e-4f;
        for (int i = 0; i < m; i++) {
            amax = sycl::fmax(amax, sycl::fabs(v[b + i]));
        }
        const float quot = amax / 448.f;
        union {
            float f;
            uint32_t u;
        } bits;
        bits.f = quot;
        const uint32_t u = bits.u;
        const int E = (int)((u >> 23) & 0xffu) - 127;
        const bool exact = (u & 0x007fffffu) == 0;
        const float s = pow2g(exact ? E : E + 1); // 2^ceil(log2 quot)
        for (int i = 0; i < m; i++) {
            float xv = v[b + i] / s;
            xv = sycl::fmax(-448.f, sycl::fmin(448.f, xv));
            v[b + i] = e4m3g(xv) * s;
        }
    });
}

void swiglu_clamp_launch(queue & q, const float * g, const float * u, float * out, int n, float lim) {
    q.parallel_for(range<1>((size_t)n), [=](id<1> i) {
        const float gv = sycl::fmin(g[i[0]], lim);
        const float uv = sycl::fmax(-lim, sycl::fmin(lim, u[i[0]]));
        out[i[0]] = silug(gv) * uv;
    });
}

void yadd_launch(queue & q, float * y, const float * acc, float w, int n) {
    q.parallel_for(range<1>((size_t)n), [=](id<1> i) { y[i[0]] += w * acc[i[0]]; });
}

void window_write_launch(queue & q, const float * row, float * win, int * win_pos, int pos, int cap, int d) {
    const int slot = ((pos % cap) + cap) % cap;
    q.parallel_for(range<1>((size_t)(d + 1)), [=](id<1> i) {
        const int e = (int)i[0];
        if (e < d) {
            win[(size_t)slot * (size_t)d + (size_t)e] = row[e];
        } else {
            win_pos[slot] = pos;
        }
    });
}

void gather_rows_launch(queue & q, const uint8_t * ckv, size_t row_bytes, int d, int block,
                        const int32_t * sel, int n_sel, float * out) {
    ds41_gather_fp4_launch(q, ckv, row_bytes, d, block, sel, n_sel, out);
}

// Engram apply: dot_s over one stream's d values, then h += gate*value.
void engram_dot_launch(queue & q, const float * h, const float * kv, const float * gate, int hc, int d,
                       float * gbuf) {
    constexpr int WG = 256;
    q.submit([&](handler & hd) {
        local_accessor<float, 1> red(3 * WG, hd);
        hd.parallel_for(nd_range<1>((size_t)hc * WG, WG), [=](nd_item<1> it) {
            const int k = (int)it.get_group(0);
            const int tid = (int)it.get_local_id(0);
            const float * hk = h + (size_t)k * (size_t)d;
            const float * kk = kv + (size_t)k * (size_t)d;
            const float * wg = gate + (size_t)k * (size_t)d;
            float sh = 0.f, sk = 0.f, sd = 0.f;
            for (int i = tid; i < d; i += WG) {
                const float hv = hk[i];
                const float kvv = kk[i];
                sh = sycl::fma(hv, hv, sh);
                sk = sycl::fma(kvv, kvv, sk);
                sd = sycl::fma(hv * wg[i], kvv, sd);
            }
            red[tid] = sh;
            red[WG + tid] = sk;
            red[2 * WG + tid] = sd;
            sycl::group_barrier(it.get_group());
            for (int s = WG / 2; s > 0; s >>= 1) {
                if (tid < s) {
                    red[tid] += red[tid + s];
                    red[WG + tid] += red[WG + tid + s];
                    red[2 * WG + tid] += red[2 * WG + tid + s];
                }
                sycl::group_barrier(it.get_group());
            }
            if (tid == 0) {
                const float rh = sycl::rsqrt(red[0] / (float)d + 1e-20f);
                const float rk = sycl::rsqrt(red[WG] / (float)d + 1e-20f);
                const float dot = red[2 * WG] * rh * rk / sycl::sqrt((float)d);
                gbuf[k] = sigmoidg(sycl::copysign(sycl::sqrt(sycl::fmax(sycl::fabs(dot), 1e-6f)), dot));
            }
        });
    });
}

void engram_add_launch(queue & q, float * h, const float * kv, const float * gbuf, int hc, int d) {
    const float * value = kv + (size_t)hc * (size_t)d;
    q.parallel_for(range<2>((size_t)hc, (size_t)d), [=](id<2> i) {
        const int k = (int)i[0];
        h[(size_t)k * (size_t)d + (size_t)i[1]] += gbuf[k] * value[i[1]];
    });
}

// bf16 round (round-to-nearest-even on the 16-bit boundary), same as the host.
inline float bf16g(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}

// ---------------------------------------------------------------------------
// YaRN/window frequency tables, exactly the host's build_freqs.
// ---------------------------------------------------------------------------
void build_freqs(float * fr, int rd, float base, int orig, float factor, float bf, float bs) {
    for (int j = 0; j < rd / 2; j++) {
        fr[j] = 1.f / std::pow(base, 2.f * (float)j / (float)rd);
    }
    if (orig > 0) {
        auto corr = [&](float rot) {
            return (float)rd * std::log((float)orig / (rot * 2.f * (float)M_PI)) /
                   (2.f * std::log(base));
        };
        const int low = std::max((int)std::floor(corr(bf)), 0);
        const int high = std::min((int)std::ceil(corr(bs)), rd - 1);
        for (int j = 0; j < rd / 2; j++) {
            float ramp = ((float)j - (float)low) / std::max((float)(high - low), 1e-3f);
            ramp = std::min(1.f, std::max(0.f, ramp));
            const float smooth = 1.f - ramp;
            fr[j] = fr[j] / factor * (1.f - smooth) + fr[j] * smooth;
        }
    }
}

// Mean of the hc streams of a row (the target feature a DSpark drafter reads
// at its target layers).  out[r][e] = (1/hc) * sum_s h[r][s][e].
void hc_mean_launch(queue & q, const float * h, float * out, int rows, int hc, int dim) {
    if (!h || !out || rows <= 0 || hc <= 0 || dim <= 0) {
        return;
    }
    q.parallel_for(range<1>((size_t)rows * (size_t)dim), [=](id<1> i) {
        const int r = (int)i[0] / dim;
        const int e = (int)i[0] % dim;
        float acc = 0.f;
        for (int s = 0; s < hc; s++) {
            acc += h[((size_t)r * (size_t)hc + (size_t)s) * (size_t)dim + (size_t)e];
        }
        out[(size_t)r * (size_t)dim + (size_t)e] = acc / (float)hc;
    });
}

} // namespace

// ===========================================================================
// Expert staging copy crew
// ===========================================================================
// A bank miss copies the expert's three planes from the (page-cache-backed)
// mmap into pinned staging before the H2D.  That memcpy is one host thread and
// ~0.9 ms per miss; once the split makes both PCIe links concurrent the copies
// are the token's critical path (measured: 72 ms/token unsplit, 119 ms split).
// Four workers splitting each plane in half take the 9.2 MB copy to ~0.3 ms.
// A fixed crew with an atomic job cursor, one generation at a time.
struct ds41_copy_crew {
    struct job {
        const uint8_t * s;
        uint8_t * d;
        size_t n;
    };
    // Three helpers plus the calling thread.  The generation handshake is
    // spin-waited: a condvar wake for a 0.3 ms copy cost ~0.5 ms per miss, which
    // was most of the staging time it was meant to hide.
    static constexpr int kW = 3;
    job jobs[16];
    std::atomic<int> njobs{0}, next{0}, done{0}, gen{0};
    std::atomic<bool> quit{false};
    std::thread th[kW];

    ds41_copy_crew() {
        for (int i = 0; i < kW; i++) {
            th[i] = std::thread([this] { worker(); });
        }
    }
    ~ds41_copy_crew() {
        quit.store(true, std::memory_order_release);
        for (auto & t : th) {
            t.join();
        }
    }
    void copy_range(int k) {
        std::memcpy(jobs[k].d, jobs[k].s, jobs[k].n);
    }
    void worker() {
        int seen = 0;
        for (;;) {
            while (gen.load(std::memory_order_acquire) == seen) {
                if (quit.load(std::memory_order_acquire)) {
                    return;
                }
                std::this_thread::yield();
            }
            seen = gen.load(std::memory_order_acquire);
            const int n = njobs.load(std::memory_order_relaxed);
            for (;;) {
                const int k = next.fetch_add(1, std::memory_order_relaxed);
                if (k >= n) {
                    break;
                }
                copy_range(k);
            }
            done.fetch_add(1, std::memory_order_release);
        }
    }
    void run(const job * js, int n) {
        for (int i = 0; i < n; i++) {
            jobs[i] = js[i];
        }
        njobs.store(n, std::memory_order_relaxed);
        next.store(0, std::memory_order_relaxed);
        done.store(0, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_release);
        // the caller copies too
        for (;;) {
            const int k = next.fetch_add(1, std::memory_order_relaxed);
            if (k >= n) {
                break;
            }
            copy_range(k);
        }
        while (done.load(std::memory_order_acquire) < kW) {
            std::this_thread::yield();
        }
    }
};

// ===========================================================================
// State
// ===========================================================================
struct ds41_dspark_gpu;

struct ds41_gpu_state {
    engine & e;
    model & m;
    const hparams & hp;
    const ds41_hparams & d;
    int ndev = 0;
    int n_layer = 0, dim = 0, hc = 0, kv_dim = 0, W = 0, idx_dim = 0;
    int q_lora = 0, H = 0, D = 0, n_rot = 0, rot_off = 0, E = 0, topk = 0, ff = 0, ffsh = 0;
    int idx_nh = 0, idx_hd = 0, idx_k = 0, out_g = 0, out_rank = 0;
    int max_seq = 0;
    int hc_mix = 0;
    float freq_win[32] = {0}, freq_comp[32] = {0};
    bool noq = false, eng_bf16 = false, stats = false;
    bool pf_time = false;
    int timing = 0;
    bool moe_vl = false; // the current token is an image row: VL router bias
    bool dbg = false;
    // Wrong-output-only timing ablations (PF_DS41_ABL=nomoe|noattn|nohead):
    // they attribute the per-token cost by removing a phase, exactly as the
    // measured-results notes prescribe; never use them for correctness.
    bool abl_nomoe = false, abl_noattn = false, abl_nohead = false, abl_nostage = false;
    int bank_budget_mb = 0;
    int cand_max_blocks = 0;
    int cand_min_pos = -1; // first position whose layer-20 candidates are needed
    ds41_engram_cache engram_cache_;

    // ---- per-device scratch ------------------------------------------------
    struct devbuf {
        int idx = 0;
        sycl::queue * q = nullptr;
        std::unique_ptr<sycl::queue> cq; // separate in-order copy queue (H2D overlap)
        float *h = nullptr, *res = nullptr, *mixx = nullptr, *x = nullptr, *y = nullptr, *acc = nullptr;
        float *qr = nullptr, *qb = nullptr, *ob = nullptr, *kvrow = nullptr, *latent = nullptr;
        float *og = nullptr, *xn = nullptr, *g = nullptr, *u = nullptr, *hh = nullptr, *sh = nullptr;
        float *score = nullptr, *qi = nullptr, *iw = nullptr, *ikproj = nullptr, *rowo = nullptr;
        float *compact = nullptr;
        int32_t *sel = nullptr;
        float *tapbuf = nullptr; // [max_rows][dim] target-tap mean capture
        float *cpu_y = nullptr;
        float *hb_y = nullptr; // [max_rows][dim] batched cold-expert CPU result
        int32_t *sel_rows = nullptr; // [max_rows][idx_k] selection per layer-major token
        uint8_t *cand_keep = nullptr; // [max_rows][max_blocks] candidate masks
        int *cand_nb_dev = nullptr;
        float *cand_bmax = nullptr;
        int32_t *cand_ids = nullptr;
        float *logits = nullptr;
        float *a_pre = nullptr, *a_post = nullptr, *a_comb = nullptr;
        float *f_pre = nullptr, *f_post = nullptr, *f_comb = nullptr;
        float *pre_prev = nullptr, *mix_mixes = nullptr, *mix_partials = nullptr;
        float *fwin = nullptr, *fcomp = nullptr;
        int32_t *idummy = nullptr;
        // Engram stage
        float *eng_ev = nullptr, *eng_kv = nullptr, *eng_g = nullptr;
        // expert split: this card's MoE input, its per-j expert outputs, and
        // the peer's copied-in outputs (indexed [j*dim]).
        float *px = nullptr, *pacc = nullptr, *premote = nullptr;
        // gemv_seg ring (host staging + device mirror)
        gemv_seg *hsegs = nullptr, *dsegs = nullptr;
        int seg_cap = 0, seg_used = 0;
        ds41_iq2_tables *tab = nullptr;
        size_t maxclen = 0;
        // Batched router scratch (prefill): logits / ids / weights for up to
        // max(batch_m, sliding_window) rows and one bias copy.
        float *r_logits = nullptr, *r_wts = nullptr, *r_bias = nullptr;
        int32_t *r_ids = nullptr;
        float *gbuf_x = nullptr, *gbuf_g = nullptr, *gbuf_u = nullptr, *gbuf_h = nullptr, *gbuf_y = nullptr;
        // pinned expert-upload staging ring (8 planes, non-blocking H2D): one
        // layer selects up to `topk` (6) experts, so 4 slots could stall the
        // ring on the last two.
        uint8_t * estage = nullptr;
        size_t estage_cap = 0;
        int estage_next = 0;
        sycl::event estage_ev[8];
        bool estage_pending[8] = {false, false, false, false, false, false, false, false};
    };
    std::vector<devbuf> dv;

    // Opt-in batched-prefill scratch: one row slot per token of the chunk.
    // The per-token elementwise state (mHC mixes, compressor, indexer, MLA,
    // router, experts) keeps using the existing devbuf scratch; only the
    // cross-layer hidden state and the dense GEMM operands are array-shaped.
    struct chunkbuf {
        float *h = nullptr, *res = nullptr, *pre = nullptr, *x = nullptr, *qr = nullptr;
        float *qb = nullptr, *kvrow = nullptr, *ob = nullptr, *og = nullptr;
        float *g = nullptr, *u = nullptr, *sh = nullptr, *sfn = nullptr, *y = nullptr;
        float *a_pre = nullptr, *a_post = nullptr, *a_comb = nullptr;
        float *f_pre = nullptr, *f_post = nullptr, *f_comb = nullptr;
        float *mixes = nullptr, *parts = nullptr;
    };
    std::vector<chunkbuf> cb;
    int batch_m = 0;
    // Memory-bounded cross-chunk merge buffers: the per-token hidden state
    // (`h`, `pre`) and the layer-major MoE operands (`x`, `sfn`, `y`, ffn
    // mixes) for up to `merge_rows` prompt rows live here, while the transient
    // projection/attention scratch stays in the chunkbuf of `batch_m` rows.
    struct mergebuf {
        float *h = nullptr, *pre = nullptr;
        float *x = nullptr, *sfn = nullptr, *y = nullptr;
        float *f_post = nullptr, *f_comb = nullptr;
    };
    std::vector<mergebuf> mb;
    int merge_rows = 0;
    int merge_subchunk = 0;
    int stage_rows = 0;
    float *hstage_chunk = nullptr, *pstage_chunk = nullptr;

    // ---- per-layer window rings (allocated on the owning device) ----------
    std::vector<float *> win;
    std::vector<int32_t *> winpos;

    // ---- group-shared compressed caches ------------------------------------
    struct src {
        int dev = -1;
        int ratio = 0;
        size_t maxclen = 0;
        uint8_t *ckv = nullptr, *ik = nullptr; // packed E2M1 rows + f16 block scales
        float *rkv = nullptr, *rsc = nullptr;
        size_t ckv_rb = 0, ik_rb = 0;
        int clen = 0, ring_n = 0, ik_rows = 0;
    };
    std::vector<src> sources;
    std::vector<int> kv_slot_of; // [n_layer] -> source index or -1

    // ---- routed-expert bank (per layer, on the owning device) -------------
    struct bank {
        int dev = -1;
        uint32_t gt = 0, ut = 0, dt = 0;
        size_t pg = 0, pu = 0, pd = 0;
        int R = 0;
        void *g = nullptr, *u = nullptr, *d = nullptr;
        std::vector<int32_t> e_slot; // [n_expert] -> slot or -1
        std::vector<int32_t> slot_e; // [R] -> expert or -1
        std::vector<uint32_t> age;   // [R]
        uint32_t tick = 0;
        bool iq2_g = false, iq2_u = false, iq2_d = false;
        size_t uploads = 0; // planes
        uint64_t hits = 0, misses = 0; // bank statistics
        size_t miss_bytes = 0;
    };
    // One bank per (layer, card): banks[li*ndev + c].  Without the split only
    // the layer's owning card has one allocated; with PF_DS41_SPLIT every card
    // holds the experts whose id it owns (ids < split_c0 on card 0), so both
    // links upload concurrently.
    std::vector<bank> banks;
    bool split_exp = false;
    int split_c0 = 0;
    bool hybrid_cold = false;
    std::vector<float> hybrid_x, hybrid_y, hybrid_tmp, hybrid_acc;
    std::vector<float> hybrid_bx, hybrid_by, hybrid_bacc;
    int expert_card(int e) const { return split_exp && e >= split_c0 ? 1 : 0; }
    bank & bank_of(int li, int c) { return banks[(size_t)li * (size_t)ndev + (size_t)c]; }
    // routing frequency from the prompt, used to calibrate the resident set
    std::vector<std::vector<uint32_t>> route_freq;
    bool calib = false;
    void calibrate();

    // ---- per-sequence state (one sequence; the profile caps rows at 1) -----
    int pos = 0;
    int64_t hist[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int hist_n = 0;
    int pad = 0;
    std::vector<uint8_t> cand;
    int cand_nb = 0;
    bool has_cand = false;
    int sel_k = 0;
    int sel_dev = -1;
    // Candidate-block masks captured at the candidate source layer (20) for
    // the trailing window.  The decoder prefill runs in a second pass, so the
    // masks must survive from the encoder pass instead of living in a local
    // per-chunk vector.
    // Exact/prefix GPU prompt-cache snapshot (last prompt's device caches to
    // host memory).  A restart with the same prompt prefix restores window and
    // compressed caches instead of re-prefilling; the bank residency is kept
    // across requests independently of this snapshot.
    struct pc_layer_state {
        std::vector<float> win;
        std::vector<int32_t> winpos;
    };
    struct pc_src_state {
        std::vector<uint8_t> ckv, ik;
        std::vector<float> rkv, rsc;
        int clen = 0, ring_n = 0, ik_rows = 0;
    };
    std::vector<int> pc_tokens;
    std::vector<float> pc_logits;
    std::vector<pc_layer_state> pc_layers;
    std::vector<pc_src_state> pc_srcs;
    int pc_pos = 0;
    int64_t pc_hist[8] = {0};
    int pc_hist_n = 0;
    int pc_pad = 0;
    size_t pc_cap_bytes = 512ull * 1024ull * 1024ull;
    bool pc_capture(const std::vector<int> & toks, const std::vector<float> & logits);
    bool pc_restore(int & cached, std::vector<float> & logits);
    void pc_drop() {
        pc_tokens.clear();
        pc_logits.clear();
        pc_layers.clear();
        pc_srcs.clear();
        pc_dspark = false;
        pc_dring_kv.clear();
        pc_dring_pos.clear();
    }
    std::vector<int32_t> r_ids_host;
    std::vector<float> r_wts_host;
    std::vector<std::vector<uint8_t>> range_cand;
    std::vector<int> range_cand_nb;
    std::vector<std::vector<uint8_t>> dec_cand;
    std::vector<int> dec_cand_nb;
    bool have_dec_cand = false;
    std::vector<std::vector<int32_t>> range_sel;
    std::vector<int> range_sel_k;
    std::vector<std::vector<int32_t>> dec_sel;
    std::vector<int> dec_sel_k;
    bool have_dec_sel = false;
    int dec_sel_dev = -1;

    // small host-side copies of tensors the host reads
    std::vector<float> router_bias, router_bias_vl;
    const float * router_bias_p = nullptr, *router_bias_vl_p = nullptr;

    // ---- DSpark sidecar state (null when no drafter was requested) --------
    std::unique_ptr<ds41_dspark_gpu> dspark;
    bool dspark_on = false;
    int dspark_nmax = 0; // cap on drafts per cycle (0 = sidecar block_size)
    // target-feature capture: per-layer row of streams' mean, kept in a
    // 128-position host ring keyed by absolute position; the draft ring is
    // seeded from it for committed tokens only.
    int tap_n = 0;
    int tap_stride = 0; // tap_n * dim
    int tap_slot_of_layer[64];
    std::vector<float> tap_host; // [W][tap_stride]
    std::vector<int32_t> tap_pos; // [W]
    std::vector<float> tap_stage; // host staging for one batch capture [tap_n][maxM][dim]
    int tap_maxm = 0;
    bool tap_pending = false;
    bool tap_capture = false;
    // Verify (batched target forward + rollback) state for one draft cycle.
    bool verify_active = false;
    int verify_pos0 = 0, verify_M = 0, verify_row = 0;
    std::vector<std::vector<float>> v_win_old;
    std::vector<std::vector<int32_t>> v_winpos_old;
    struct vsrc_save {
        int clen = 0, ring_n = 0, ik_rows = 0;
        std::vector<float> rkv, rsc;
    };
    std::vector<vsrc_save> v_src_old;
    std::vector<std::vector<float>> v_ring_k, v_ring_g;
    int64_t v_hist[8] = {0};
    int v_hist_n = 0;
    // prefix snapshot of the drafter's main-KV rings (restored with the target
    // caches so a warm prefix hit keeps speculative drafting usable).
    std::vector<std::vector<float>> pc_dring_kv;
    std::vector<std::vector<int32_t>> pc_dring_pos;
    bool pc_dspark = false;

    // host staging
    float *hstage = nullptr, *pstage = nullptr, *sstage = nullptr;
    float *xp_stage = nullptr, *pacc_host = nullptr;
    std::vector<float> logits_host;
    std::vector<float> h0;

    // timing
    struct times {
        double dense = 0, attn = 0, moe = 0, head = 0, emb = 0, total = 0;
        uint64_t tok = 0;
    } tm;
    times tm_prof; // PF_DS41_TIME=2 same-stream phase split (adds per-phase waits)

    std::unique_ptr<ds41_copy_crew> crew;
    std::vector<std::pair<void *, int>> owned;
    std::vector<void *> host_owned;

    ds41_gpu_state(engine & en);
    ~ds41_gpu_state();

    // ---- helpers ----------------------------------------------------------
    sycl::queue & Q(int dev) const { return *dv[(size_t)dev].q; }
    devbuf & DV(int dev) { return dv[(size_t)dev]; }
    const devbuf & DV(int dev) const { return dv[(size_t)dev]; }
    const void * wp(int dev, const void * host) const { return e.wptr(dev, host); }
    // A dense GEMV's key: the uploaded device pointer, or the host pointer when
    // the tensor is registered as a oneDNN store (the upload then skips its raw
    // copy).  Both are what gemv1 resolves the store by, and the raw fallback
    // needs the device pointer - so this is wptr() with wkey()'s exception.
    const void * wk(int dev, const void * host) const { return e.wkey(dev, host); }
    int dev_of_layer(int li) const { return e.layer_dev_[(size_t)li]; }

    template <class T>
    T * alloc_dev(int dev, size_t n, const char * what) {
        if (n == 0) {
            return nullptr; // a model with no Engram layers allocates no row stage
        }
        T * p = sycl::malloc_device<T>(n, Q(dev));
        if (!p) {
            throw std::runtime_error(std::string("ds41 GPU: device allocation failed (") + what +
                                     ", " + std::to_string((unsigned long long)(n * sizeof(T))) + " bytes)");
        }
        owned.emplace_back((void *)p, dev);
        return p;
    }
    void * alloc_host(size_t n, const char * what) {
        void * p = sycl::malloc_host(n, Q(0));
        if (!p) {
            throw std::runtime_error(std::string("ds41 GPU: host allocation failed (") + what + ")");
        }
        host_owned.push_back(p);
        return p;
    }

    void reset_state();
    void init_dspark();
    void reset_dspark();
    void capture_taps_layer(int li, int dev, const float * h, int M, int pos_base);
    void finish_taps(int M, int pos_base);
    void seed_draft_range(int p_start, int p_end);
    std::vector<int> draft_block(int anchor, int pos0, std::vector<float> * conf_out);
    void draft_cpu_moe(int il, const float * x_host, float * y_host, const int32_t * rids, const float * rwts);
    void verify_begin(const int * toks, int M, int pos0, std::vector<int> & hrows,
                      std::vector<float> & margins);
    void verify_commit(int keep, int pos0, int M, const int * toks);

    // dense GEMV (raw GGUF type) and group form
    void gemv_calls(int dev, uint32_t type, std::vector<gemv_seg> & segs);
    void gemv1(int dev, const void * w, uint32_t type, int K, int N, const float * x, float * out,
               const float * residual = nullptr, float alpha = 1.f, int out_stride = 0);
    void gemv1_rows(int dev, const void * w, uint32_t type, int K, int N, const float * x, int x_stride,
                    float * out, int out_stride, int M, const float * residual = nullptr, float alpha = 1.f);
    void rms(int dev, const float * x, const void * w, float * out, int n);
    void rms_rows(int dev, const float * x, const void * w, float * out, int rows, int n);

    // forward pieces
    void forward_token(int tok, bool want_logits, const mm_prompt * mm);
    void forward_chunk(const int * toks, int M, const mm_prompt * mm);
    void forward_range(const int * toks, int M, const mm_prompt * mm, int l0, int l1, int pos_base);
    void forward_range_merged(const int * toks, int M, const mm_prompt * mm, int l0, int l1, int pos_base);
    void attention(int li, int dev, const float * x, float * o);
    void push_kvsrc(int li, int dev, const float * x);
    void append_src(int li, int sidx, const float * latent, int block);
    void index_select(int li, int dev, const float * x, const float * qr, int32_t * sel_out = nullptr,
                      bool do_gather = true, int row = 0);
    void moe(int li, int dev, const float * x, float * y, bool do_shared = true,
             const float * shared_acc = nullptr, const int32_t * pre_ids = nullptr,
             const float * pre_wts = nullptr);
    void moe_batch_rows(int li, int dev, const float * x_rows, float * y_rows, int M,
                        const int32_t * rids, const float * rwts, const float * shared_rows, float lim,
                        bool slot_wave_wait = false);
    int bank_slot(int li, int iexp, int card = -1);
    int bank_peek(int li, int iexp, int card) const {
        const int c = card >= 0 ? card : dev_of_layer(li);
        const bank & B = banks[(size_t)li * (size_t)ndev + (size_t)c];
        return B.e_slot[(size_t)iexp] >= 0 ? B.e_slot[(size_t)iexp] : -1;
    }
    int bank_free_count(int li, int card) const {
        const int c = card >= 0 ? card : dev_of_layer(li);
        const bank & B = banks[(size_t)li * (size_t)ndev + (size_t)c];
        int n = 0;
        for (int v : B.e_slot) {
            if (v < 0) {
                n++;
            }
        }
        return n;
    }
    void engram_apply(int li, int dev, float * h);
    void engram_rows(int li, const int64_t * hist, int hist_n, int32_t * rows) const;

    void handoff(int from, int to);
    void handoff_chunk(int from, int to, int M);
    void handoff_merge(int from, int to, int M);
    void head(int dev);
    void head_rows(int dev, const float * h, const float * pre);

    void route_one(int li, const float * x, int dev, int32_t * ids, float * wts);
};

// Device-side DSpark drafter: the uploaded sidecar weights, per-stage private
// main-KV rings and the block-forward scratch.  The target forward owns the
// target-tap capture and the verify/rollback; this struct is driven by
// ds41_gpu_state::draft_block / seed_draft_range.
struct ds41_dspark_gpu {
    struct wref {
        const void * p = nullptr;
        uint32_t t = 0;
    };
    struct layer_dev {
        int dev = -1;
        wref wq_a, wq_b, wkv, wo_a, wo_b, ffn_gate, ffn_up, ffn_down, gate_inp;
        const void * ge = nullptr, * ue = nullptr, * de = nullptr;
        size_t ge_pb = 0, ue_pb = 0, de_pb = 0;
        uint32_t gt = 0, ut = 0, dt = 0;
        const float * attn_norm = nullptr, * q_a_norm = nullptr, * kv_norm = nullptr;
        const float * attn_sinks = nullptr, * ffn_norm = nullptr;
        const float * hc_attn_fn = nullptr, * hc_attn_base = nullptr, * hc_attn_scale = nullptr;
        const float * hc_ffn_fn = nullptr, * hc_ffn_base = nullptr, * hc_ffn_scale = nullptr;
        const float * exp_bias = nullptr;
        float clamp_exp = 10.f, clamp_shexp = 10.f;
        float * ring_kv = nullptr;   // [ring][D]
        int32_t * ring_pos = nullptr; // [ring]
    };
    struct layer_scratch {
        int dev = -1;
        float *h = nullptr, *res = nullptr, *x = nullptr, *qr = nullptr;
        float *qb = nullptr, *kv = nullptr, *ob = nullptr, *og = nullptr;
        float *y = nullptr, *sfn = nullptr;
        float *sh_g = nullptr, *sh_u = nullptr, *sh_h = nullptr;
        float *a_pre = nullptr, *a_post = nullptr, *a_comb = nullptr;
        float *f_pre = nullptr, *f_post = nullptr, *f_comb = nullptr;
        float *pre_cur = nullptr; // [T][hc] attention pre-mix carried across stages
        float *mixes = nullptr, *parts = nullptr;
        float *moe_x = nullptr, *moe_g = nullptr, *moe_u = nullptr, *moe_h = nullptr, *moe_y = nullptr;
        float *r_logits = nullptr, *r_wts = nullptr;
        int32_t * r_ids = nullptr;
        float *col = nullptr; // [T][dim] collapsed output on the last stage
        float *seed_x = nullptr; // [ring][dim] main_x for stages off device 0
        float *seed_kv = nullptr; // [ring][D]
    };
    std::unique_ptr<ds41_dspark_model> model;
    ds41_dspark_plan plan;
    int n_layer = 0, n_target = 0, dim = 0, ff_exp = 0, ff_shexp = 0;
    int H = 0, D = 0, n_rot = 0, rot_off = 0, q_lora = 0, out_g = 0, out_rank = 0;
    int E = 0, topk = 0, rank = 0, W = 0, T = 0, n_vocab = 0;
    float expert_scale = 1.f, rms_eps = 1e-20f, sinkhorn_eps = 1e-6f;
    int sinkhorn_iters = 20, hc = 0;
    std::vector<layer_dev> layer;
    std::vector<layer_scratch> scr;
    // Global (device 0) sidecar tensors: fc, enc/output norms, markov_w2.
    wref fc;
    const void * markov_w2 = nullptr;
    uint32_t markov_w2_type = 0;
    const float * enc_norm = nullptr, * output_norm = nullptr;
    const float * markov_w2_bias = nullptr; // device copy on dev 0
    const float * conf_proj = nullptr; // host F32 [dim+rank]
    const float * conf_bias = nullptr;
    // Global scratch on device 0.
    float * seed_in = nullptr, * seed_main = nullptr; // [W][n_target*dim], [W][dim]
    float * xh0 = nullptr, * xn = nullptr; // [T][dim]
    float * logits_row = nullptr, * mbias = nullptr; // [n_vocab]
    float * mvec = nullptr; // [rank]
    // host staging / mirrors for small per-draft control values
    std::vector<float> hstage, pstage, xstage;
    std::vector<int32_t> r_ids_host;
    std::vector<float> r_wts_host;
    std::vector<float> mrow; // [rank]
    std::vector<float> xh_host; // [T][dim]
    std::vector<float> logits_host_row; // [n_vocab]
    // Routed draft experts are read straight from the sidecar mmap on the CPU
    // by default: they are 6.7 GiB of MXFP4 (15 pairs/stage) and keeping them
    // off the 16 GiB cards leaves the trunk bank almost intact.  Uploading them
    // is available with PF_DS41_DSPARK_GPU_EXPERTS=1 when the budget is lower.
    bool cpu_experts = true;
    std::vector<float> cpu_x, cpu_y, cpu_d;
    size_t bytes_dev[8] = {0};
    int forced_dev = -1;
    bool ready = false;
};

ds41_gpu_state::ds41_gpu_state(engine & en)
    : e(en), m(en.m), hp(en.m.hp), d(ds41_hp(en.m.hp)) {
    noq = si::env::flag("PF_DS41_NOQ");
    eng_bf16 = si::env::flag("PF_DS41_ENG_BF16");
    pf_time = si::env::flag("PF_DS41_PF_TIME");
    stats = si::env::flag("PF_DS41_STATS");
    timing = si::env::i32("PF_DS41_TIME", 0);
    dbg = si::env::flag("PF_DS41_DEBUG");
    batch_m = ds41_batch_pf_m();
    if (const char * ab = si::env::str("PF_DS41_ABL")) {
        abl_nomoe = std::strstr(ab, "nomoe") != nullptr;
        abl_noattn = std::strstr(ab, "noattn") != nullptr;
        abl_nohead = std::strstr(ab, "nohead") != nullptr;
        abl_nostage = std::strstr(ab, "nostage") != nullptr;
    }
    n_layer = hp.n_layer;
    dim = hp.n_embd;
    hc = d.hc_mult;
    kv_dim = d.kv_dim;
    W = d.sliding_window;
    idx_dim = d.idx_head_dim;
    q_lora = d.q_lora_rank;
    H = hp.n_head;
    D = d.kv_dim;
    n_rot = hp.n_rot;
    rot_off = d.rot_off;
    E = hp.n_expert;
    topk = hp.n_expert_used;
    ff = hp.n_ff_exp > 0 ? hp.n_ff_exp : hp.n_ff;
    ffsh = hp.n_ff_shexp > 0 ? hp.n_ff_shexp : hp.n_ff;
    idx_nh = d.idx_n_head;
    idx_hd = d.idx_head_dim;
    idx_k = d.idx_top_k;
    out_g = d.out_group_count;
    out_rank = d.out_lora_rank;
    max_seq = std::max(1, en.max_seq);
    if (!si::env::str("PF_DS41_BATCH_PF") && max_seq <= 8192) {
        // Contexts through 8k keep the ~65 MB VRAM headroom for the larger
        // chunk (packed FP4 KV + selector stay small); 256 rows halves the
        // number of cold-expert re-reads across long-prompt chunks.  Longer
        // contexts keep 128 to preserve memory headroom.
        batch_m = 256;
    }
    cand_max_blocks = (max_seq + std::max(1, d.cand_block) - 1) / std::max(1, d.cand_block) + 2;
    hc_mix = (2 + hc) * hc;
    ndev = (int)en.dev_kind_.size();
    split_exp = ndev >= 2 && si::env::i32("PF_DS41_SPLIT", 0) != 0;
    hybrid_cold = si::env::flag("PF_DS41_HYBRID");
    {
        const long mb = si::env::i32("PF_DS41_PC_MB", 512);
        pc_cap_bytes = (size_t)std::max(0L, mb) * 1024ull * 1024ull;
    }
    if (hybrid_cold) {
        hybrid_x.assign((size_t)dim, 0.f);
        hybrid_y.assign((size_t)dim, 0.f);
        hybrid_tmp.assign((size_t)dim, 0.f);
        hybrid_acc.assign((size_t)topk * (size_t)dim, 0.f);
    }
    {
        // Cross-chunk routing merge: a memory-bounded macro group keeps the
        // per-token hidden state on device and runs one router/expert pass per
        // layer over the whole group.  Count every per-row device and host
        // buffer added by the merge path so the row count is bounded before
        // any allocation (no OOM regression at --moe-vram-mb 16000).
        const size_t hrow_b = (size_t)hc * (size_t)dim;
        const size_t dev_row_bytes =
            (hrow_b + (size_t)hc + (size_t)dim * 3 + (size_t)hc + (size_t)hc * (size_t)hc) * sizeof(float)
            + (size_t)E * sizeof(float) + (size_t)topk * (sizeof(int32_t) + sizeof(float))
            + (size_t)idx_k * sizeof(int32_t) + (size_t)cand_max_blocks + sizeof(int)
            + (hybrid_cold ? (size_t)dim * sizeof(float) : 0);
        const size_t host_row_bytes =
            (size_t)topk * 2 * sizeof(float)
            + (hybrid_cold ? (size_t)(2 + topk) * (size_t)dim * sizeof(float)
                                    + (size_t)topk * (size_t)ff * sizeof(float)
                              : 0);
        const char * em = si::env::str("PF_DS41_CHUNK_MERGE");
        const int auto_rows = 1024;
        const int requested = ds41_parse_merge_rows(em, auto_rows);
        const int dev_mb = si::env::i32("PF_DS41_CHUNK_MERGE_MB", 192);
        const int host_mb = si::env::i32("PF_DS41_CHUNK_MERGE_HOST_MB", 1024);
        const ds41_merge_policy mp =
            ds41_make_merge_policy(requested, batch_m, dev_row_bytes, host_row_bytes, dev_mb, host_mb);
        merge_rows = batch_m > 0 ? mp.rows : 0;
        merge_subchunk = batch_m;
        if (merge_rows > 0) {
            si::logf("[ds41] prefill merge: rows=%d (requested=%d, subchunk=%d%s%s), ~%.1f MiB/card, host budget %d MiB\n",
                     merge_rows, mp.requested, merge_subchunk, mp.limited ? ", budget-capped" : "",
                     hybrid_cold ? ", hybrid" : "", (double)merge_rows * (double)dev_row_bytes / 1048576.0,
                     host_mb);
        } else if (requested > 0) {
            si::logf("[ds41] prefill merge: requested %d rows but memory budget/subchunk disables it; using serial chunk path\n",
                     requested);
        }
    }
    {
        float ratio = 0.34f;
        if (const char * sr = si::env::str("PF_DS41_SPLIT_RATIO")) {
            ratio = (float)atof(sr);
        }
        ratio = std::min(0.9f, std::max(0.1f, ratio));
        split_c0 = split_exp ? std::max(1, std::min(E - 1, (int)std::lround((double)ratio * (double)E))) : 0;
    }

    // Routed-expert bank budget: --moe-vram-mb (the profile is runtime_bank, so
    // the generic cache is inactive and this config field is free for ds41).
    bank_budget_mb = en.moe_cfg_.vram_mb;
    if (const char * eb = si::env::str("PF_DS41_BANK_MB")) {
        bank_budget_mb = atoi(eb);
    }
    const char * eb0 = si::env::str("PF_DS41_BANK");
    if (eb0 && atoi(eb0) == 0) {
        bank_budget_mb = 0;
    }

    build_freqs(freq_win, n_rot, hp.rope_base, 0, 1.f, 0.f, 0.f);
    const float factor = d.yarn_factor > 0.f ? d.yarn_factor : 16.f;
    const int orig = d.yarn_orig > 0 ? d.yarn_orig : 65536;
    const float bf = d.yarn_beta_fast > 0.f ? d.yarn_beta_fast : 32.f;
    const float bs = d.yarn_beta_slow > 0.f ? d.yarn_beta_slow : 1.f;
    build_freqs(freq_comp, n_rot, d.compress_rope_base > 0.f ? d.compress_rope_base : 160000.f, orig,
                factor, bf, bs);

    pad = ds41_model(m).engram_token_map.empty() ? 0 : ds41_model(m).engram_token_map[(size_t)d.engram_pad];
    {
        const size_t em_mb =
            ds41_engram_cache::resolve_ram_mb(en.mp_ ? en.mp_->policy.engram_ram_mb_default : 0);
        const wt & etab = ds41_model(m).ple_table;
        engram_cache_.init(m, etab, d.ple_head_dim, em_mb,
                           si::env::i32("PF_DS41_ENGRAM_THREADS", 16));
    }

    // ---- per-device scratch ----------------------------------------------
    dv.resize((size_t)ndev);
    cb.resize((size_t)ndev);
    mb.resize((size_t)ndev);
    for (int i = 0; i < ndev; i++) {
        devbuf & t = dv[(size_t)i];
        t.idx = i;
        t.q = &e.dev_queue(i);
        try {
            t.cq = std::make_unique<sycl::queue>(t.q->get_context(), t.q->get_device(),
                                                 sycl::property::queue::in_order());
        } catch (...) {
            t.cq.reset();
        }
        const size_t hc_d = (size_t)hc * (size_t)dim;
        t.h = alloc_dev<float>(i, hc_d, "h");
        t.res = alloc_dev<float>(i, hc_d, "res");
        t.mixx = alloc_dev<float>(i, (size_t)dim, "mixx");
        t.x = alloc_dev<float>(i, (size_t)dim, "x");
        t.y = alloc_dev<float>(i, (size_t)dim, "y");
        t.acc = alloc_dev<float>(i, (size_t)dim, "acc");
        t.qr = alloc_dev<float>(i, (size_t)q_lora, "qr");
        t.qb = alloc_dev<float>(i, (size_t)H * (size_t)D, "q");
        t.ob = alloc_dev<float>(i, (size_t)H * (size_t)D, "o");
        t.kvrow = alloc_dev<float>(i, (size_t)D, "kvrow");
        t.latent = alloc_dev<float>(i, (size_t)D, "latent");
        t.og = alloc_dev<float>(i, (size_t)out_g * (size_t)out_rank, "og");
        t.xn = alloc_dev<float>(i, (size_t)dim, "xn");
        t.g = alloc_dev<float>(i, (size_t)ff, "gate");
        t.u = alloc_dev<float>(i, (size_t)ff, "up");
        t.hh = alloc_dev<float>(i, (size_t)ff, "hh");
        t.sh = alloc_dev<float>(i, (size_t)ffsh, "shared");
        t.qi = alloc_dev<float>(i, (size_t)idx_nh * (size_t)idx_hd, "index q");
        t.iw = alloc_dev<float>(i, (size_t)idx_nh, "index w");
        t.ikproj = alloc_dev<float>(i, (size_t)idx_hd, "index k");
        t.rowo = alloc_dev<float>(i, (size_t)D, "row");
        t.compact = alloc_dev<float>(i, (size_t)idx_k * (size_t)D, "compact");
        t.sel = alloc_dev<int32_t>(i, (size_t)idx_k, "sel");
        t.logits = alloc_dev<float>(i, (size_t)hp.n_vocab, "logits");
        t.a_pre = alloc_dev<float>(i, (size_t)hc, "a_pre");
        t.a_post = alloc_dev<float>(i, (size_t)hc, "a_post");
        t.a_comb = alloc_dev<float>(i, (size_t)hc * (size_t)hc, "a_comb");
        t.f_pre = alloc_dev<float>(i, (size_t)hc, "f_pre");
        t.f_post = alloc_dev<float>(i, (size_t)hc, "f_post");
        t.f_comb = alloc_dev<float>(i, (size_t)hc * (size_t)hc, "f_comb");
        t.pre_prev = alloc_dev<float>(i, (size_t)hc, "pre_prev");
        t.mix_mixes = alloc_dev<float>(i, (size_t)hc_mix, "mixes");
        t.mix_partials = alloc_dev<float>(i, (size_t)ds41_hc_mix_partials(hc), "mix partials");
        t.fwin = alloc_dev<float>(i, 32, "freq win");
        t.fcomp = alloc_dev<float>(i, 32, "freq comp");
        t.eng_ev = alloc_dev<float>(i, (size_t)d.ple_n_heads * (size_t)d.ple_head_dim, "engram rows");
        t.eng_kv = alloc_dev<float>(i, (size_t)(hc + 1) * (size_t)dim, "engram kv");
        t.eng_g = alloc_dev<float>(i, (size_t)hc, "engram gate");
        if (split_exp) {
            t.px = alloc_dev<float>(i, (size_t)dim, "peer moe x");
            t.pacc = alloc_dev<float>(i, (size_t)topk * (size_t)dim, "local expert acc");
            t.premote = alloc_dev<float>(i, (size_t)topk * (size_t)dim, "peer expert acc");
        }
        t.idummy = alloc_dev<int32_t>(i, 8, "scratch");
        t.seg_cap = 512;
        t.hsegs = (gemv_seg *)alloc_host((size_t)t.seg_cap * sizeof(gemv_seg), "seg staging");
        t.dsegs = alloc_dev<gemv_seg>(i, (size_t)t.seg_cap, "seg ring");
        t.maxclen = (size_t)max_seq + 2;
        t.tab = alloc_dev<ds41_iq2_tables>(i, 1, "iq2 tables");
        {
            const size_t maxr = (size_t)std::max({batch_m > 0 ? batch_m : 1, W, merge_rows});
            t.r_logits = alloc_dev<float>(i, maxr * (size_t)E, "router logits");
            t.r_ids = alloc_dev<int32_t>(i, maxr * (size_t)topk, "router ids");
            t.r_wts = alloc_dev<float>(i, maxr * (size_t)topk, "router wts");
            t.r_bias = alloc_dev<float>(i, (size_t)E, "router bias");
            t.sel_rows = alloc_dev<int32_t>(i, maxr * (size_t)idx_k, "selection rows");
            t.cpu_y = alloc_dev<float>(i, (size_t)dim, "cold expert add");
            if (hybrid_cold) {
                t.hb_y = alloc_dev<float>(i, maxr * (size_t)dim, "batch cold expert add");
            }
            const size_t maxb = (size_t)((max_seq + std::max(1, d.cand_block) - 1) / std::max(1, d.cand_block) + 2);
            t.cand_keep = alloc_dev<uint8_t>(i, maxr * maxb, "candidate keep");
            t.cand_nb_dev = alloc_dev<int>(i, maxr, "candidate nb");
            t.cand_bmax = alloc_dev<float>(i, maxb, "candidate bmax");
            t.cand_ids = alloc_dev<int32_t>(i, maxb, "candidate ids");
            t.gbuf_x = alloc_dev<float>(i, (size_t)16 * (size_t)std::max(dim, 1), "batch expert x");
            t.gbuf_g = alloc_dev<float>(i, (size_t)16 * (size_t)std::max(ff, 1), "batch expert gate");
            t.gbuf_u = alloc_dev<float>(i, (size_t)16 * (size_t)std::max(ff, 1), "batch expert up");
            t.gbuf_h = alloc_dev<float>(i, (size_t)16 * (size_t)std::max(ff, 1), "batch expert h");
            t.gbuf_y = alloc_dev<float>(i, (size_t)16 * (size_t)std::max(dim, 1), "batch expert out");
        }

        if (batch_m > 0) {
            // ~20 MB/card at M=32, all reused across layers.  The per-token
            // elementwise scratch stays in devbuf; only operands that must be
            // live for all M rows at once are array-shaped here.
            chunkbuf & C = cb[i];
            // The decoder tail is up to the 128-token window even when the
            // encoder chunk is smaller; size every row buffer for both.
            const size_t b = (size_t)std::max(batch_m, W);
            auto ca = [&](size_t rows, const char * what) { return alloc_dev<float>(i, b * rows, what); };
            C.h = ca((size_t)hc * (size_t)dim, "pf h");
            C.res = ca((size_t)hc * (size_t)dim, "pf res");
            C.pre = ca((size_t)hc, "pf pre");
            C.x = ca((size_t)dim, "pf x");
            C.qr = ca((size_t)q_lora, "pf qr");
            C.qb = ca((size_t)H * (size_t)D, "pf q");
            C.kvrow = ca((size_t)D, "pf kv");
            C.ob = ca((size_t)H * (size_t)D, "pf o");
            C.og = ca((size_t)out_g * (size_t)out_rank, "pf og");
            C.g = ca((size_t)ff, "pf gate");
            C.u = ca((size_t)ff, "pf up");
            C.sh = ca((size_t)ffsh, "pf shared");
            C.sfn = ca((size_t)dim, "pf shared down");
            C.y = ca((size_t)dim, "pf moe out");
            C.a_pre = ca((size_t)hc, "pf a pre");
            C.a_post = ca((size_t)hc, "pf a post");
            C.a_comb = ca((size_t)hc * (size_t)hc, "pf a comb");
            C.f_pre = ca((size_t)hc, "pf f pre");
            C.f_post = ca((size_t)hc, "pf f post");
            C.f_comb = ca((size_t)hc * (size_t)hc, "pf f comb");
            C.mixes = ca((size_t)hc_mix, "pf mixes");
            C.parts = ca((size_t)ds41_hc_mix_partials(hc), "pf partials");
        }

        if (merge_rows > 0) {
            // Allocation is bounded by the constructor budget; if a card still
            // refuses it, disable the merge (the serial chunk path below stays
            // available) instead of failing the whole GPU forward.
            try {
                mergebuf & MB = mb[(size_t)i];
                const size_t mr = (size_t)merge_rows;
                const size_t hrow_b = (size_t)hc * (size_t)dim;
                MB.h = alloc_dev<float>(i, mr * hrow_b, "merge h");
                MB.pre = alloc_dev<float>(i, mr * (size_t)hc, "merge pre");
                MB.x = alloc_dev<float>(i, mr * (size_t)dim, "merge x");
                MB.sfn = alloc_dev<float>(i, mr * (size_t)dim, "merge shared ffn");
                MB.y = alloc_dev<float>(i, mr * (size_t)dim, "merge moe y");
                MB.f_post = alloc_dev<float>(i, mr * (size_t)hc, "merge f post");
                MB.f_comb = alloc_dev<float>(i, mr * (size_t)hc * (size_t)hc, "merge f comb");
            } catch (const std::exception & ex) {
                si::logf("[ds41] prefill merge disabled: macro buffer allocation failed on card %d: %s\n",
                         i, ex.what());
                merge_rows = 0;
            }
        }

        t.q->memcpy(t.fwin, freq_win, 32 * sizeof(float));
        t.q->memcpy(t.fcomp, freq_comp, 32 * sizeof(float));
        ds41_iq2_tables htab;
        std::memcpy(htab.xxs, ds41_iq2xxs_grid, sizeof(htab.xxs));
        std::memcpy(htab.xs, ds41_iq2xs_grid, sizeof(htab.xs));
        std::memcpy(htab.s, ds41_iq2s_grid, sizeof(htab.s));
        std::memcpy(htab.iq3xxs, ds41_iq3xxs_grid, sizeof(htab.iq3xxs));
        std::memcpy(htab.iq3s, ds41_iq3s_grid, sizeof(htab.iq3s));
        std::memcpy(htab.signs, ds41_ksigns_iq2xs, sizeof(htab.signs));
        t.q->memcpy(t.tab, &htab, sizeof(htab));
    }
    // Per-device indexer score buffer.  Layer 20 is a ratio-1 owner, so the
    // visible row count reaches max_seq (the old /2 sizing was only enough for
    // the ratio-2 owners and wrote past the buffer on long contexts).
    for (int i = 0; i < ndev; i++) {
        dv[(size_t)i].maxclen = (size_t)max_seq + 2;
        dv[(size_t)i].score = alloc_dev<float>(i, dv[(size_t)i].maxclen, "score");
    }
    // host staging (shared USM context across all GPU partitions)
    hstage = (float *)alloc_host((size_t)hc * (size_t)dim * sizeof(float), "h handoff");
    pstage = (float *)alloc_host((size_t)hc * sizeof(float), "pre handoff");
    const size_t sstage_n = (size_t)std::max({(size_t)hp.n_vocab, (size_t)(max_seq + 2), (size_t)q_lora,
                                              (size_t)out_rank, (size_t)H * (size_t)D,
                                              (size_t)(hc + 1) * (size_t)dim, (size_t)idx_nh * (size_t)idx_hd});
    sstage = (float *)alloc_host(sstage_n * sizeof(float), "d2h staging");
    if (batch_m > 0) {
        const size_t b = (size_t)std::max(batch_m, W);
        stage_rows = (int)b;
        hstage_chunk = (float *)alloc_host(b * (size_t)hc * (size_t)dim * sizeof(float),
                                           "pf h handoff");
        pstage_chunk = (float *)alloc_host(b * (size_t)hc * sizeof(float), "pf pre handoff");
    }
    if (split_exp) {
        xp_stage = (float *)alloc_host((size_t)dim * sizeof(float), "peer x staging");
        pacc_host = (float *)alloc_host((size_t)topk * (size_t)dim * sizeof(float), "peer acc staging");
    }
    logits_host.resize((size_t)hp.n_vocab);
    h0.resize((size_t)dim);
    {
        const size_t maxr = (size_t)std::max({batch_m > 0 ? batch_m : 1, W, merge_rows});
        r_ids_host.resize(maxr * (size_t)topk);
        r_wts_host.resize(maxr * (size_t)topk);
    }

    // host copies of the router biases (read every token, and the GGUF pages of
    // these 384-value tensors would otherwise be released after the upload).
    if (ds41_layer_of(m.layers[0]).exp_probs_b) {
        router_bias.assign(ds41_layer_of(m.layers[0]).exp_probs_b, ds41_layer_of(m.layers[0]).exp_probs_b + E);
        router_bias_p = router_bias.data();
    }
    if (ds41_layer_of(m.layers[0]).exp_probs_b_vl) {
        router_bias_vl.assign(ds41_layer_of(m.layers[0]).exp_probs_b_vl, ds41_layer_of(m.layers[0]).exp_probs_b_vl + E);
        router_bias_vl_p = router_bias_vl.data();
    }

    // ---- per-layer window rings ------------------------------------------
    win.assign((size_t)n_layer, nullptr);
    winpos.assign((size_t)n_layer, nullptr);
    for (int li = 0; li < n_layer; li++) {
        const int dev = dev_of_layer(li);
        if (dev < 0 || dev >= ndev || e.dev_kind_[(size_t)dev] != 0) {
            throw std::runtime_error("ds41 GPU: every layer must be on a GPU partition");
        }
        win[(size_t)li] = alloc_dev<float>(dev, (size_t)W * (size_t)D, "window ring");
        winpos[(size_t)li] = alloc_dev<int32_t>(dev, (size_t)W, "window positions");
        Q(dev).memset(win[(size_t)li], 0, (size_t)W * (size_t)D * sizeof(float));
        Q(dev).memset(winpos[(size_t)li], 0xff, (size_t)W * sizeof(int32_t));
    }

    // ---- group-shared compressed caches ----------------------------------
    sources.resize((size_t)d.n_kv_src);
    kv_slot_of.assign((size_t)n_layer, -1);
    for (int s = 0; s < d.n_kv_src; s++) {
        const int src_layer = d.kv_src[s];
        const int dev = dev_of_layer(src_layer);
        src & S = sources[(size_t)s];
        S.dev = dev;
        S.ratio = d.compress_ratio[src_layer];
        if (S.ratio <= 0) {
            throw std::runtime_error("ds41 GPU: a KV source with ratio 0");
        }
        S.maxclen = (size_t)((max_seq + S.ratio - 1) / S.ratio + 2);
        S.ckv_rb = ds41_fp4_row_bytes(D, 16);
        S.ik_rb = ds41_fp4_row_bytes(idx_hd, 32);
        S.ckv = alloc_dev<uint8_t>(dev, S.maxclen * S.ckv_rb, "compressed kv fp4");
        S.ik = alloc_dev<uint8_t>(dev, S.maxclen * S.ik_rb, "compressed index k fp4");
        S.rkv = alloc_dev<float>(dev, (size_t)S.ratio * (size_t)D, "compressor kv ring");
        S.rsc = alloc_dev<float>(dev, (size_t)S.ratio * (size_t)D, "compressor gate ring");
    }
    for (int li = 0; li < n_layer; li++) {
        const int src = d.kv_src_of[li];
        if (src < 0) {
            continue;
        }
        for (int s = 0; s < d.n_kv_src; s++) {
            if (d.kv_src[s] == src) {
                kv_slot_of[(size_t)li] = s;
                break;
            }
        }
    }

    // Load/place/upload the DSpark sidecar before the expert bank is sized so
    // its per-card weight + scratch bytes are subtracted from the bank budget.
    init_dspark();

    // ---- routed-expert bank ----------------------------------------------
    // banks[li*ndev + c]: without the split only the owning card is allocated;
    // with PF_DS41_SPLIT each card holds the experts whose id it owns, so the
    // two PCIe links upload concurrently (the layers stay on their owner).
    banks.assign((size_t)n_layer * (size_t)std::max(1, ndev), bank{});
    route_freq.assign((size_t)n_layer, std::vector<uint32_t>((size_t)E, 0));
    const size_t budget_bytes = (size_t)std::max(0, bank_budget_mb) * 1024 * 1024;
    size_t total_bank_bytes = 0;
    size_t card_budget[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    // Reserve what the sequence state costs on each card before the bank is
    // sized: the compressed caches and their index keys, the window rings, and
    // 256 MiB of activation/scratch/logits margin.  Without this the default
    // split fits at ctx 32k by luck and fails at 64k (measured DEVICE_LOST).
    size_t card_reserve[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (const src & S : sources) {
        if (S.dev < 0 || S.dev >= ndev) {
            continue;
        }
        card_reserve[S.dev] += S.maxclen * ((size_t)D + (size_t)idx_hd) * sizeof(float) +
                               (size_t)S.ratio * (size_t)D * 2 * sizeof(float);
    }
    for (int li = 0; li < n_layer; li++) {
        const int dev = dev_of_layer(li);
        if (dev >= 0 && dev < ndev) {
            card_reserve[dev] += (size_t)W * (size_t)D * sizeof(float) + (size_t)W * sizeof(int32_t);
        }
    }
    for (int c = 0; c < ndev; c++) {
        card_reserve[c] += 512ULL * 1024 * 1024;
        if (dspark_on && dspark) {
            card_reserve[c] += dspark->bytes_dev[(size_t)c];
        }
    }
    if (split_exp) {
        // The id ratio (split_c0, by link speed) is NOT the budget ratio: card 0
        // carries the dense MLA weights, the LM head and (at depth) three of the
        // four compressed caches, so it gets slightly less of the bank budget.
        // 0.47/0.53 at the default 16 GB is the measured fit on this box;
        // PF_DS41_BANK0_MB / PF_DS41_BANK1_MB override either side.
        double br = 0.47;
        if (const char * brs = si::env::str("PF_DS41_SPLIT_BUDGET_RATIO")) {
            br = atof(brs);
        }
        br = std::min(0.9, std::max(0.1, br));
        card_budget[0] = (size_t)((double)budget_bytes * br);
        for (int c = 1; c < ndev; c++) {
            card_budget[c] = (size_t)((double)budget_bytes * (1.0 - br) / (double)(ndev - 1));
        }
        for (int c = 0; c < ndev; c++) {
            card_budget[c] = card_budget[c] > card_reserve[c] ? card_budget[c] - card_reserve[c] : 0;
        }
        if (const char * b0 = si::env::str("PF_DS41_BANK0_MB")) {
            card_budget[0] = (size_t)std::max(0, atoi(b0)) * 1024 * 1024;
        }
        if (const char * b1 = si::env::str("PF_DS41_BANK1_MB")) {
            card_budget[1] = (size_t)std::max(0, atoi(b1)) * 1024 * 1024;
        }
    } else {
        // Every card budgets the same total; the per-layer share divides by
        // n_layer, so each layer's bank is sized identically on its owner.
        for (int c = 0; c < ndev; c++) {
            card_budget[c] = budget_bytes > card_reserve[c] ? budget_bytes - card_reserve[c] : 0;
        }
    }
    for (int li = 0; li < n_layer; li++) {
        const moe_t & M = m.layers[(size_t)li].moe;
        for (int c = 0; c < ndev; c++) {
            if (!split_exp && c != dev_of_layer(li)) {
                continue;
            }
            bank & B = bank_of(li, c);
            B.dev = c;
            B.gt = M.gate_exps.type;
            B.ut = M.up_exps.type;
            B.dt = M.down_exps.type;
            B.pg = M.gate_exps.plane_bytes;
            B.pu = M.up_exps.plane_bytes;
            B.pd = M.down_exps.plane_bytes;
            const size_t per = B.pg + B.pu + B.pd;
            int cap_ids = E;
            if (split_exp) {
                const int first = c == 0 ? 0 : split_c0;
                const int last = c == 0 ? split_c0 : E;
                cap_ids = std::max(1, last - first);
            }
            int R = 1;
            if (card_budget[c] > 0 && per > 0) {
                // --moe-vram-mb is the TOTAL bank budget across all devices; the
                // per-layer share divides by the total layer count.  With the
                // split each card has its own budget (ratio split, overridable).
                const size_t share = card_budget[c] / (size_t)std::max(1, n_layer);
                R = (int)(share / per);
                R = std::max(1, std::min(R, cap_ids));
            }
            B.R = R;
            try {
                B.g = alloc_dev<uint8_t>(B.dev, (size_t)B.R * B.pg, "expert gate bank");
                B.u = alloc_dev<uint8_t>(B.dev, (size_t)B.R * B.pu, "expert up bank");
                B.d = alloc_dev<uint8_t>(B.dev, (size_t)B.R * B.pd, "expert down bank");
            } catch (const std::exception & ex) {
                throw std::runtime_error(std::string("ds41 GPU expert bank: layer ") + std::to_string(li) +
                                         " card " + std::to_string(c) + " R=" + std::to_string(B.R) +
                                         " per-expert " + std::to_string((double)per / 1048576.0) + " MiB: " +
                                         ex.what());
            }
            total_bank_bytes += (size_t)B.R * per;
            B.e_slot.assign((size_t)E, -1);
            B.slot_e.assign((size_t)B.R, -1);
            B.age.assign((size_t)B.R, 0);
            B.tick = 0;
            // IQ2 uses the raw IQ2 GEMV; every other type goes through the
            // generic fp32-dequant GEMV (Q4_K/Q5_K/Q6_K/Q8_0/BF16/F32 all
            // supported).
            B.iq2_g = ds41_iq2_block_bytes(B.gt) != 0;
            B.iq2_u = ds41_iq2_block_bytes(B.ut) != 0;
            B.iq2_d = ds41_iq2_block_bytes(B.dt) != 0;
            if ((size_t)B.dev < e.dev_used_bytes_.size()) {
                e.dev_used_bytes_[(size_t)B.dev] += (uint64_t)((size_t)B.R * per);
            }
        }
    }
    // Pinned staging per device: the 3 planes of one expert are memcpy'd
    // from the mmap into pinned host memory, then copied asynchronously, so a
    // bank miss does not block the host/queue on pageable USM.
    {
        std::vector<size_t> max_plane((size_t)ndev, 0);
        for (int li = 0; li < n_layer; li++) {
            const moe_t & M = m.layers[(size_t)li].moe;
            const size_t per = M.gate_exps.plane_bytes + M.up_exps.plane_bytes + M.down_exps.plane_bytes;
            const int dv_i = dev_of_layer(li);
            if (split_exp) {
                // every card can serve any layer's experts
                for (int d2 = 0; d2 < ndev; d2++) {
                    max_plane[(size_t)d2] = std::max(max_plane[(size_t)d2], per);
                }
            } else if (dv_i >= 0 && dv_i < ndev) {
                max_plane[(size_t)dv_i] = std::max(max_plane[(size_t)dv_i], per);
            }
        }
        for (int d = 0; d < ndev; d++) {
            if (max_plane[(size_t)d] == 0) {
                continue;
            }
            dv[(size_t)d].estage_cap = max_plane[(size_t)d];
            dv[(size_t)d].estage = (uint8_t *)alloc_host(8 * max_plane[(size_t)d], "expert staging ring");
            for (int k = 0; k < 8; k++) {
                dv[(size_t)d].estage_ev[k] = sycl::event{};
            }
        }
    }

    if (!dv.empty() && dv[0].estage) {
        crew = std::make_unique<ds41_copy_crew>();
    }
    si::logf("[ds41] head: type=%u K=%d N=%d rowbytes=%zu | tok_embd type=%u K=%d\n",
            (unsigned)m.output.type, m.output.K, m.output.N,
            (size_t)ggml_row_bytes(m.output.type, (uint64_t)m.output.K), (unsigned)m.tok_embd.type, m.tok_embd.K);
    si::logf(
            "[ds41] expert bank: budget=%d MB%s, %.1f MiB resident (card0 R=%d, card1 R=%d), "
            "E=%d top%d, expert type %u/%u/%u%s\n",
            bank_budget_mb, split_exp ? " (split across cards)" : "", (double)total_bank_bytes / 1048576.0,
            n_layer > 0 ? bank_of(0, 0).R : 0, (n_layer > 0 && ndev > 1) ? bank_of(0, 1).R : 0, E, topk,
            (unsigned)m.layers[0].moe.gate_exps.type, (unsigned)m.layers[0].moe.up_exps.type,
            (unsigned)m.layers[0].moe.down_exps.type,
            n_layer == 0 ? "" : (bank_of(0, dev_of_layer(0)).iq2_g ? " (IQ2 GEMV)" : " (raw GEMV)"));
}

void ds41_gpu_state::calibrate() {
    // Keep the prompt's most-frequently-routed experts in the bank.  The LRU
    // during the prefill ends up holding the last token's experts; the hot set
    // over the whole prompt is a better prior for the decode.
    for (int li = 0; li < n_layer; li++) {
        for (int c = 0; c < ndev; c++) {
            if (!split_exp && c != dev_of_layer(li)) {
                continue;
            }
            bank & B = bank_of(li, c);
            std::vector<std::pair<uint32_t, int>> v;
            v.reserve((size_t)E);
            const int first = split_exp && c != 0 ? split_c0 : 0;
            const int last = split_exp && c == 0 ? split_c0 : E;
            for (int e = first; e < last; e++) {
                const uint32_t f = route_freq[(size_t)li][(size_t)e];
                if (f) {
                    v.emplace_back(f, e);
                }
            }
            const int keep = std::min<int>(B.R, (int)v.size());
            std::partial_sort(v.begin(), v.begin() + keep, v.end(),
                              [](const std::pair<uint32_t, int> & a, const std::pair<uint32_t, int> & b) {
                                  return a.first != b.first ? a.first > b.first : a.second < b.second;
                              });
            for (int i = 0; i < keep; i++) {
                bank_slot(li, v[(size_t)i].second, c);
            }
        }
    }
    calib = false;
}

ds41_gpu_state::~ds41_gpu_state() {
    engram_cache_.release();
    for (auto & t : dv) {
        if (t.cq) {
            t.cq->wait();
        }
        if (t.q) {
            t.q->wait();
        }
    }
    for (auto & pr : owned) {
        if (pr.first && pr.second >= 0 && pr.second < (int)dv.size() && dv[(size_t)pr.second].q) {
            sycl::free(pr.first, Q(pr.second));
        }
    }
    owned.clear();
    for (void * p : host_owned) {
        if (p) {
            sycl::free(p, Q(0));
        }
    }
    host_owned.clear();
}

// ===========================================================================
// Dense GEMV helpers
// ===========================================================================
void ds41_gpu_state::gemv_calls(int dev, uint32_t type, std::vector<gemv_seg> & segs) {
    if (segs.empty()) {
        return;
    }
    devbuf & t = DV(dev);
    int total_rows = 0;
    for (const gemv_seg & s : segs) {
        total_rows += s.n_rows;
    }
    int done = 0;
    while (done < (int)segs.size()) {
        if (t.seg_used + (int)segs.size() - done > t.seg_cap) {
            t.q->wait();
            t.seg_used = 0;
        }
        const int base = t.seg_used;
        const int n = (int)segs.size() - done;
        for (int i = 0; i < n; i++) {
            t.hsegs[base + i] = segs[(size_t)(done + i)];
        }
        t.q->memcpy(t.dsegs + base, t.hsegs + base, (size_t)n * sizeof(gemv_seg));
        const int sb = segs[(size_t)done].K / 256;
        gemv_group_launch(*t.q, type, t.dsegs + base, n, total_rows, 1, sb, 0);
        t.seg_used += n;
        done += n;
    }
}

void ds41_gpu_state::gemv1(int dev, const void * w, uint32_t type, int K, int N, const float * x, float * out,
                           const float * residual, float alpha, int out_stride) {
    if (type == 39) {
        // MXFP4 raw GEMV (the 1214 release stores seven routed down planes in
        // MXFP4); the generic dispatcher has no type-39 row decoder and would
        // otherwise treat the bytes as F32.
        ds41_mxfp4_gemv_launch(Q(dev), w, K, N, 0, 0, x, out, 1, 0, out_stride ? out_stride : N);
        return;
    }
    // A oneDNN-managed dense store (setup_ds41_dense_store): the k5 M=1 GEMV
    // reads the native 5-bit values at 249 GB/s instead of the raw
    // fp32-dequant path's 110 (PF_DS41_DENSE_Q8 additionally routes Q8_0
    // through the int8 GEMV; it is off by default).
    // The activation is quantized per 32-value group exactly as every other
    // oneDNN decode path does; `quantize` + `gemm` are one launch each on this
    // device's in-order queue.  The plain path below stays for the expert bank,
    // the BF16 compressor/indexer tensors and PF_DS41_DENSE_STORE=0.
    if ((out_stride == 0 || out_stride == N) && K > 0 && (K % 32) == 0) {
        if (dnnl_gemm * D = e.dnnl_for(dev)) {
            if (D->has_weight_k5(w) || D->has_weight(w)) {
                auto v = D->quantize(x, nullptr, K, 0, 1, K, /*do_split=*/true);
                if (v.valid() && D->gemm(v, w, residual, alpha, 1, K, out, N)) {
                    return;
                }
            }
        }
    }
    gemv_seg s{};
    s.w = w;
    s.type = type;
    s.K = K;
    s.n_rows = N;
    s.dev = dev;
    s.x = x;
    s.x_stride = K;
    s.out = out;
    s.out_stride = out_stride ? out_stride : N;
    s.residual = residual;
    s.alpha = alpha;
    std::vector<gemv_seg> one{s};
    gemv_calls(dev, type, one);
}

void ds41_gpu_state::gemv1_rows(int dev, const void * w, uint32_t type, int K, int N, const float * x, int x_stride,
                                float * out, int out_stride, int M, const float * residual, float alpha) {
    if (type == 39) {
        if (residual || alpha != 1.f) {
            throw std::runtime_error("ds41 mxfp4: residual fusion is not implemented");
        }
        ds41_mxfp4_gemv_launch(Q(dev), w, K, N, 0, 0, x, out, M, x_stride, out_stride ? out_stride : N);
        return;
    }
    ds41_gemv_rows(Q(dev), e.dnnl_for(dev), DV(dev).dsegs, w, type, K, N, x, x_stride, out, out_stride, M,
                   residual, alpha);
}

void ds41_gpu_state::rms(int dev, const float * x, const void * w, float * out, int n) {
    rmsnorm_launch(Q(dev), x, (const float *)wp(dev, w), out, 1, n, hp.rms_eps);
}

void ds41_gpu_state::rms_rows(int dev, const float * x, const void * w, float * out, int rows, int n) {
    rmsnorm_launch(Q(dev), x, (const float *)wp(dev, w), out, rows, n, hp.rms_eps);
}

// ===========================================================================
// Sequence state
// ===========================================================================
// ===========================================================================
// DSpark sidecar: load, place, upload and allocate the drafter
// ===========================================================================
void ds41_gpu_state::init_dspark() {
    if (!e.ds41x_.dspark_requested || e.ds41x_.draft_path.empty()) {
        return;
    }
    const std::string & path = e.ds41x_.draft_path;
    if (batch_m <= 0) {
        si::logf("[dspark] PF_DS41_BATCH_PF=0 disables the batched target verify; plain decode\n");
        return;
    }
    auto G = std::make_unique<ds41_dspark_gpu>();
    G->model = std::make_unique<ds41_dspark_model>();
    G->model->load(path, dim, hp.n_vocab);
    const ds41_dspark_hp & h = G->model->hp;
    const ds41_dspark_model & DM = *G->model;

    ds41_dspark_target_facts tf;
    tf.n_layer = hp.n_layer;
    tf.n_embd = hp.n_embd;
    tf.n_vocab = hp.n_vocab;
    auto kv_int = [&](const char * k, int def) -> int {
        const gguf_kv * v = m.gguf.meta(k);
        if (!v) {
            return def;
        }
        return v->type == 5 ? (int)v->i64 : (int)v->u64;
    };
    tf.has_dspark = m.gguf.meta("deepseek41.dspark.block_size") != nullptr;
    tf.block_size = kv_int("deepseek41.dspark.block_size", -1);
    tf.noise_token_id = kv_int("deepseek41.dspark.noise_token_id", -1);
    tf.markov_rank = kv_int("deepseek41.dspark.markov_rank", -1);
    tf.expert_count = kv_int("deepseek41.dspark.expert_count", -1);
    tf.expert_used = kv_int("deepseek41.dspark.expert_used_count", -1);
    if (const gguf_kv * tl = m.gguf.meta("deepseek41.dspark.target_layers")) {
        if (tl->is_arr()) {
            tf.n_target = std::min<int>((int)tl->arr.size(), 16);
            for (int i = 0; i < tf.n_target; i++) {
                tf.target_layers[i] = (int)tl->arr[(size_t)i].i64;
            }
        }
    }
    auto fail = [&](const std::string & w) {
        throw std::runtime_error("[dspark] " + w);
    };
    if (!ds41_dspark_check_target(h, tf, nullptr)) {
        std::string why;
        ds41_dspark_check_target(h, tf, &why);
        fail(why);
    }
    // The draft stages reuse the target's MLA geometry and RoPE tables; a
    // sidecar whose head/rope/window disagree would silently run the wrong
    // attention math, so refuse it at startup instead of drafting noise.
    if (h.n_head != H || h.n_rot != n_rot || h.head_dim != D || h.q_lora_rank != q_lora ||
        h.out_group_count != out_g || h.out_lora_rank != out_rank || h.sliding_window != W) {
        fail("sidecar MLA geometry (heads/head_dim/n_rot/q_lora/out groups/window) disagrees with the target");
    }
    if (h.hc_mult != hc) {
        fail("sidecar hyper_connection.count disagrees with the target mHC stream count");
    }
    if (std::fabs(h.rope_base - hp.rope_base) > 1e-3f) {
        fail("sidecar rope.freq_base disagrees with the target ratio-0 RoPE base");
    }
    if ((dim % 256) != 0 || (h.n_ff_exp % 256) != 0 || (h.n_ff_shexp % 256) != 0) {
        fail("draft dense GEMV requires embedding/FFN widths divisible by 256");
    }
    int forced = -1;
    if (const char * dv = si::env::str("PF_DS41_DSPARK_DEV")) {
        if (std::strcmp(dv, "auto") != 0 && dv[0] != '\0') {
            forced = atoi(dv);
        }
    }
    if (forced >= ndev) {
        fail("PF_DS41_DSPARK_DEV out of range");
    }
    for (int d = 0; d < ndev; d++) {
        if (e.dev_kind_[(size_t)d] != 0) {
            fail("the DSpark forward needs an all-GPU --layer-map");
        }
    }
    std::string why;
    if (!ds41_dspark_make_plan(h, tf, ndev, forced, DM.layer_bytes, DM.global_bytes, &G->plan, &why)) {
        fail(why);
    }
    // Measured best on the 2x16 GiB bank-limited box: 4 drafts (M=5 verify
    // rows) balances acceptance against target rows/cycle better than the full
    // block_size=5; the full block remains reachable with PF_DS41_DSPARK_NMAX=5.
    dspark_nmax = std::min(h.block_size, 4);
    if (const char * nm = si::env::str("PF_DS41_DSPARK_NMAX")) {
        const int v = atoi(nm);
        if (v > 0) {
            dspark_nmax = std::min(v, h.block_size);
        }
    }
    G->forced_dev = forced;
    G->n_layer = h.n_layer;
    G->n_target = h.n_target;
    G->dim = h.n_embd;
    G->ff_exp = h.n_ff_exp;
    G->ff_shexp = h.n_ff_shexp;
    G->H = h.n_head;
    G->D = h.head_dim;
    G->n_rot = h.n_rot;
    G->rot_off = h.rot_off;
    G->q_lora = h.q_lora_rank;
    G->out_g = h.out_group_count;
    G->out_rank = h.out_lora_rank;
    G->E = h.n_expert;
    G->topk = h.n_expert_used;
    G->rank = h.markov_rank;
    G->W = h.sliding_window;
    G->T = h.block_size;
    G->n_vocab = hp.n_vocab;
    G->expert_scale = h.expert_scale;
    G->rms_eps = h.rms_eps;
    G->sinkhorn_iters = h.hc_sinkhorn;
    G->sinkhorn_eps = h.hc_eps;
    G->hc = h.hc_mult;
    G->conf_proj = DM.conf_proj;
    G->conf_bias = DM.conf_bias;

    auto dalloc_b = [&](int dev, size_t nbytes, const char * what) -> uint8_t * {
        if (nbytes == 0) {
            return nullptr;
        }
        uint8_t * p = alloc_dev<uint8_t>(dev, nbytes, what);
        G->bytes_dev[(size_t)dev] += nbytes;
        if ((size_t)dev < e.dev_used_bytes_.size()) {
            e.dev_used_bytes_[(size_t)dev] += (uint64_t)nbytes;
        }
        return p;
    };
    auto up_bytes = [&](int dev, const void * src, size_t nbytes, const char * what) -> const void * {
        uint8_t * p = dalloc_b(dev, nbytes, what);
        if (p && src && nbytes) {
            Q(dev).memcpy((void *)p, src, nbytes);
        }
        return p;
    };
    auto wt_bytes = [](const wt & w) -> size_t {
        return ggml_row_bytes(w.type, (uint64_t)w.K) * (size_t)std::max(0, w.N);
    };
    auto up_wt = [&](int dev, const wt & w, const char * what) -> ds41_dspark_gpu::wref {
        return {up_bytes(dev, w.data, wt_bytes(w), what), w.type};
    };
    auto up_f32 = [&](int dev, const float * p, size_t n, const char * what) -> const float * {
        return (const float *)up_bytes(dev, p, n * sizeof(float), what);
    };
    auto dfloat = [&](int dev, size_t n, const char * what) -> float * {
        return (float *)dalloc_b(dev, n * sizeof(float), what);
    };
    auto di32 = [&](int dev, size_t n, const char * what) -> int32_t * {
        return (int32_t *)dalloc_b(dev, n * sizeof(int32_t), what);
    };

    const int gd = G->plan.global_dev; // 0: the target LM head / output norm live here
    G->fc = up_wt(gd, DM.fc, "dspark fc");
    G->markov_w2 = up_bytes(gd, DM.markov_w2.data, wt_bytes(DM.markov_w2), "dspark markov_w2");
    G->markov_w2_type = DM.markov_w2.type;
    if (DM.markov_w2_bias) {
        G->markov_w2_bias = up_f32(gd, DM.markov_w2_bias, (size_t)hp.n_vocab, "dspark markov_w2 bias");
    }
    G->enc_norm = up_f32(gd, DM.enc_norm, (size_t)dim, "dspark enc norm");
    G->output_norm = up_f32(gd, DM.output_norm, (size_t)dim, "dspark output norm");

    G->layer.resize((size_t)h.n_layer);
    G->scr.resize((size_t)h.n_layer);
    bool all_type39 = true;
    for (int il = 0; il < h.n_layer; il++) {
        if (DM.layers[(size_t)il].gate_exps.type != 39 || DM.layers[(size_t)il].up_exps.type != 39 ||
            DM.layers[(size_t)il].down_exps.type != 39) {
            all_type39 = false;
        }
    }
    const bool want_gpu_experts = si::env::i32("PF_DS41_DSPARK_GPU_EXPERTS", 0) != 0;
    if (!want_gpu_experts && !all_type39) {
        fail("CPU DSpark experts require MXFP4 (type 39) sidecar experts; set PF_DS41_DSPARK_GPU_EXPERTS=1");
    }
    G->cpu_experts = !want_gpu_experts;
    const int kparts = (int)ds41_hc_mix_partials(h.hc_mult);
    const size_t T = (size_t)h.block_size;
    const size_t W = (size_t)h.sliding_window;
    const size_t hc_b = (size_t)h.hc_mult * (size_t)dim;
    const size_t qb_b = (size_t)h.n_head * (size_t)h.head_dim;
    const size_t og_b = (size_t)h.out_group_count * (size_t)h.out_lora_rank;
    const size_t hc_mix_b = (size_t)(2 + h.hc_mult) * (size_t)h.hc_mult;
    for (int il = 0; il < h.n_layer; il++) {
        const ds41_dspark_layer & L = DM.layers[(size_t)il];
        ds41_dspark_gpu::layer_dev & D = G->layer[(size_t)il];
        const int dev = G->plan.layer_dev[il];
        D.dev = dev;
        D.wq_a = up_wt(dev, L.wq_a, "dspark wq_a");
        D.wq_b = up_wt(dev, L.wq_b, "dspark wq_b");
        D.wkv = up_wt(dev, L.wkv, "dspark wkv");
        D.wo_a = up_wt(dev, L.wo_a, "dspark wo_a");
        D.wo_b = up_wt(dev, L.wo_b, "dspark wo_b");
        D.ffn_gate = up_wt(dev, L.ffn_gate, "dspark ffn gate");
        D.ffn_up = up_wt(dev, L.ffn_up, "dspark ffn up");
        D.ffn_down = up_wt(dev, L.ffn_down, "dspark ffn down");
        D.gate_inp = up_wt(dev, L.gate_inp, "dspark gate inp");
        if (!G->cpu_experts) {
            D.ge = up_bytes(dev, L.gate_exps.data, L.gate_exps.plane_bytes * (size_t)L.gate_exps.E, "dspark gate exps");
            D.ue = up_bytes(dev, L.up_exps.data, L.up_exps.plane_bytes * (size_t)L.up_exps.E, "dspark up exps");
            D.de = up_bytes(dev, L.down_exps.data, L.down_exps.plane_bytes * (size_t)L.down_exps.E, "dspark down exps");
        }
        D.ge_pb = L.gate_exps.plane_bytes;
        D.ue_pb = L.up_exps.plane_bytes;
        D.de_pb = L.down_exps.plane_bytes;
        D.gt = L.gate_exps.type;
        D.ut = L.up_exps.type;
        D.dt = L.down_exps.type;
        D.attn_norm = up_f32(dev, L.attn_norm, (size_t)dim, "dspark attn norm");
        D.q_a_norm = up_f32(dev, L.q_a_norm, (size_t)h.q_lora_rank, "dspark q_a norm");
        D.kv_norm = up_f32(dev, L.kv_norm, (size_t)h.head_dim, "dspark kv norm");
        D.attn_sinks = up_f32(dev, L.attn_sinks, (size_t)h.n_head, "dspark sinks");
        D.ffn_norm = up_f32(dev, L.ffn_norm, (size_t)dim, "dspark ffn norm");
        D.hc_attn_fn = (const float *)up_bytes(dev, L.hc_attn_fn.data, wt_bytes(L.hc_attn_fn), "dspark hc attn fn");
        D.hc_attn_base = up_f32(dev, L.hc_attn_base, hc_mix_b, "dspark hc attn base");
        D.hc_attn_scale = up_f32(dev, L.hc_attn_scale, 3, "dspark hc attn scale");
        D.hc_ffn_fn = (const float *)up_bytes(dev, L.hc_ffn_fn.data, wt_bytes(L.hc_ffn_fn), "dspark hc ffn fn");
        D.hc_ffn_base = up_f32(dev, L.hc_ffn_base, hc_mix_b, "dspark hc ffn base");
        D.hc_ffn_scale = up_f32(dev, L.hc_ffn_scale, 3, "dspark hc ffn scale");
        D.exp_bias = up_f32(dev, L.exp_probs_b, (size_t)h.n_expert, "dspark exp bias");
        D.clamp_exp = L.clamp_exp;
        D.clamp_shexp = L.clamp_shexp;
        D.ring_kv = dfloat(dev, W * (size_t)h.head_dim, "dspark main-KV ring");
        D.ring_pos = di32(dev, W, "dspark ring positions");
        Q(dev).memset(D.ring_pos, 0xff, W * sizeof(int32_t));

        ds41_dspark_gpu::layer_scratch & S = G->scr[(size_t)il];
        S.dev = dev;
        S.h = dfloat(dev, T * hc_b, "dspark h");
        S.res = dfloat(dev, T * hc_b, "dspark res");
        S.x = dfloat(dev, T * (size_t)dim, "dspark x");
        S.qr = dfloat(dev, T * (size_t)h.q_lora_rank, "dspark qr");
        S.qb = dfloat(dev, T * qb_b, "dspark qb");
        S.kv = dfloat(dev, T * (size_t)h.head_dim, "dspark kv");
        S.ob = dfloat(dev, T * qb_b, "dspark ob");
        S.og = dfloat(dev, T * og_b, "dspark og");
        S.y = dfloat(dev, T * (size_t)dim, "dspark y");
        S.sfn = dfloat(dev, T * (size_t)dim, "dspark sfn");
        S.sh_g = dfloat(dev, T * (size_t)h.n_ff_shexp, "dspark sh g");
        S.sh_u = dfloat(dev, T * (size_t)h.n_ff_shexp, "dspark sh u");
        S.sh_h = dfloat(dev, T * (size_t)h.n_ff_shexp, "dspark sh h");
        S.a_pre = dfloat(dev, T * (size_t)h.hc_mult, "dspark a_pre");
        S.a_post = dfloat(dev, T * (size_t)h.hc_mult, "dspark a_post");
        S.a_comb = dfloat(dev, T * (size_t)h.hc_mult * (size_t)h.hc_mult, "dspark a_comb");
        S.f_pre = dfloat(dev, T * (size_t)h.hc_mult, "dspark f_pre");
        S.f_post = dfloat(dev, T * (size_t)h.hc_mult, "dspark f_post");
        S.f_comb = dfloat(dev, T * (size_t)h.hc_mult * (size_t)h.hc_mult, "dspark f_comb");
        S.pre_cur = dfloat(dev, T * (size_t)h.hc_mult, "dspark pre_cur");
        S.mixes = dfloat(dev, T * hc_mix_b, "dspark mixes");
        S.parts = dfloat(dev, T * (size_t)kparts, "dspark mix partials");
        const size_t moe_rows = T * (size_t)h.n_expert_used;
        if (!G->cpu_experts) {
            S.moe_x = dfloat(dev, moe_rows * (size_t)dim, "dspark moe x");
            S.moe_g = dfloat(dev, moe_rows * (size_t)h.n_ff_exp, "dspark moe g");
            S.moe_u = dfloat(dev, moe_rows * (size_t)h.n_ff_exp, "dspark moe u");
            S.moe_h = dfloat(dev, moe_rows * (size_t)h.n_ff_exp, "dspark moe h");
        }
        S.moe_y = dfloat(dev, T * (size_t)dim, "dspark moe y");
        S.r_logits = dfloat(dev, T * (size_t)h.n_expert, "dspark router logits");
        S.r_wts = dfloat(dev, T * (size_t)h.n_expert_used, "dspark router wts");
        S.r_ids = di32(dev, T * (size_t)h.n_expert_used, "dspark router ids");
        S.col = dfloat(dev, (G->cpu_experts ? T : T * (size_t)h.n_expert_used) * (size_t)dim,
                       "dspark collapsed hidden");
        S.seed_x = dfloat(dev, W * (size_t)dim, "dspark seed x");
        S.seed_kv = dfloat(dev, W * (size_t)h.head_dim, "dspark seed kv");
    }
    G->seed_in = dfloat(gd, W * (size_t)h.n_target * (size_t)dim, "dspark seed in");
    G->seed_main = dfloat(gd, W * (size_t)dim, "dspark seed main");
    G->xh0 = dfloat(gd, T * (size_t)dim, "dspark xh");
    G->xn = dfloat(gd, T * (size_t)dim, "dspark xn");
    G->logits_row = dfloat(gd, (size_t)hp.n_vocab, "dspark logits row");
    G->mbias = dfloat(gd, (size_t)hp.n_vocab, "dspark markov bias");
    G->mvec = dfloat(gd, (size_t)h.markov_rank, "dspark markov vec");
    G->hstage.resize(T * hc_b);
    G->pstage.resize(T * (size_t)h.hc_mult);
    G->xstage.resize(W * (size_t)dim);
    G->r_ids_host.resize(T * (size_t)h.n_expert_used);
    G->r_wts_host.resize(T * (size_t)h.n_expert_used);
    if (G->cpu_experts) {
        const size_t P = T * (size_t)h.n_expert_used;
        G->cpu_x.resize(T * (size_t)dim);
        G->cpu_y.resize(T * (size_t)dim);
        G->cpu_d.resize(P * (size_t)dim);
    }
    G->mrow.resize((size_t)h.markov_rank);
    G->xh_host.resize(T * (size_t)dim);
    G->logits_host_row.resize((size_t)hp.n_vocab);

    // Target-tap capture scratch on each device that owns a target layer.
    tap_n = h.n_target;
    tap_stride = tap_n * dim;
    for (int i = 0; i < 64; i++) {
        tap_slot_of_layer[i] = -1;
    }
    for (int i = 0; i < h.n_target; i++) {
        const int li = h.target_layers[i];
        if (li < 0 || li >= hp.n_layer) {
            fail("target tap layer out of range");
        }
        if (d.is_ple[li]) {
            fail("target tap layer is an Engram layer (unsupported)");
        }
        if (li < 64) {
            tap_slot_of_layer[li] = i;
        }
    }
    tap_host.assign((size_t)W * (size_t)tap_stride, 0.f);
    tap_pos.assign((size_t)W, -1);
    const size_t maxr = (size_t)std::max(batch_m, (int)W);
    tap_maxm = (int)maxr;
    tap_stage.assign((size_t)tap_n * maxr * (size_t)dim, 0.f);
    std::vector<bool> tap_alloc((size_t)ndev, false);
    for (int i = 0; i < h.n_target; i++) {
        const int li = h.target_layers[i];
        const int dev = dev_of_layer(li);
        if (dev < 0 || dev >= ndev) {
            fail("target tap layer maps to no GPU device");
        }
        if (!tap_alloc[(size_t)dev]) {
            DV(dev).tapbuf = (float *)dalloc_b(dev, maxr * (size_t)dim * sizeof(float), "dspark tap capture");
            tap_alloc[(size_t)dev] = true;
        }
    }
    // Queue the remaining uploads and fail loudly if any device allocation was
    // rejected before we hand the plan to the bank sizing.
    for (int d = 0; d < ndev; d++) {
        Q(d).wait();
    }
    std::string plan_txt;
    for (int il = 0; il < h.n_layer; il++) {
        plan_txt += (il ? "," : "");
        plan_txt += std::to_string(G->plan.layer_dev[il]);
    }
    si::logf("[dspark] %s: %s loaded: %d stages block=%d ring=%d taps=[%d,%d,%d] markov=%d; "
             "stage->gpu [%s] experts=%s, reserve %.0f/%.0f MiB (gpu0/gpu1)\n",
             e.mp_ ? e.mp_->key : "deepseek41", path.c_str(), h.n_layer, h.block_size, h.sliding_window,
             h.target_layers[0], h.target_layers[std::min(1, h.n_target - 1)],
             h.target_layers[h.n_target - 1], h.markov_rank, plan_txt.c_str(),
             G->cpu_experts ? "cpu" : "gpu",
             (double)G->bytes_dev[0] / 1048576.0, ndev > 1 ? (double)G->bytes_dev[1] / 1048576.0 : 0.0);
    G->ready = true;
    dspark = std::move(G);
    dspark_on = true;
}

void ds41_gpu_state::capture_taps_layer(int li, int dev, const float * h, int M, int pos_base) {
    (void)pos_base;
    if (!dspark_on || !tap_capture || !dspark || M <= 0 || M > tap_maxm) {
        return;
    }
    if (li < 0 || li >= 64) {
        return;
    }
    const int slot = tap_slot_of_layer[li];
    if (slot < 0) {
        return;
    }
    hc_mean_launch(Q(dev), h, DV(dev).tapbuf, M, hc, dim);
    Q(dev).memcpy(tap_stage.data() + ((size_t)slot * (size_t)tap_maxm) * (size_t)dim, DV(dev).tapbuf,
                  (size_t)M * (size_t)dim * sizeof(float));
    tap_pending = true;
}

void ds41_gpu_state::finish_taps(int M, int pos_base) {
    if (!dspark_on || !tap_capture || !tap_pending || M <= 0 || M > tap_maxm) {
        tap_pending = false;
        return;
    }
    for (int d = 0; d < ndev; d++) {
        Q(d).wait();
    }
    const int W = dspark->W;
    for (int slot = 0; slot < tap_n; slot++) {
        const float * src = tap_stage.data() + ((size_t)slot * (size_t)tap_maxm) * (size_t)dim;
        for (int r = 0; r < M; r++) {
            const int pos = pos_base + r;
            if (pos < 0) {
                continue;
            }
            const int rs = pos % W;
            std::memcpy(tap_host.data() + (size_t)rs * (size_t)tap_stride + (size_t)slot * (size_t)dim,
                        src + (size_t)r * (size_t)dim, (size_t)dim * sizeof(float));
            tap_pos[(size_t)rs] = pos;
        }
    }
    tap_pending = false;
}

void ds41_gpu_state::seed_draft_range(int p_start, int p_end) {
    if (!dspark_on || !dspark || !dspark->ready) {
        return;
    }
    ds41_dspark_gpu & G = *dspark;
    if (p_end <= p_start) {
        return;
    }
    if (p_start < p_end - G.W) {
        p_start = p_end - G.W;
    }
    const int nfeat = G.n_target * dim;
    std::vector<int> positions;
    std::vector<float> in_host;
    positions.reserve((size_t)(p_end - p_start));
    in_host.reserve((size_t)(p_end - p_start) * (size_t)nfeat);
    int missing = 0;
    for (int p = p_start; p < p_end; p++) {
        const int rs = p % G.W;
        if (rs < 0 || rs >= (int)tap_pos.size() || tap_pos[(size_t)rs] != p) {
            missing++;
            continue;
        }
        positions.push_back(p);
        const float * row = tap_host.data() + (size_t)rs * (size_t)tap_stride;
        in_host.insert(in_host.end(), row, row + nfeat);
    }
    if (missing > 0 && si::env::i32("PF_DS41_DSPARK_DEBUG", 0) != 0) {
        si::logf("[dspark] seed %d..%d: %d positions without captured target taps\n", p_start, p_end, missing);
    }
    const int n = (int)positions.size();
    if (n <= 0) {
        return;
    }
    const int gd = G.plan.global_dev;
    static const bool dbg_seed = si::env::flag("PF_DS41_DSPARK_DEBUG");
    if (dbg_seed) {
        si::logf("[dspark] seed %d..%d (%d positions, %d missing)\n", p_start, p_end, n, missing);
    }
    Q(gd).memcpy(G.seed_in, in_host.data(), (size_t)n * (size_t)nfeat * sizeof(float));
    gemv1_rows(gd, G.fc.p, G.fc.t, nfeat, G.dim, G.seed_in, nfeat, G.seed_main, G.dim, n);
    rmsnorm_launch(Q(gd), G.seed_main, G.enc_norm, G.seed_main, n, G.dim, G.rms_eps);
    std::vector<float> main_host((size_t)n * (size_t)G.dim);
    Q(gd).memcpy(main_host.data(), G.seed_main, main_host.size() * sizeof(float)).wait();
    for (int il = 0; il < G.n_layer; il++) {
        const ds41_dspark_gpu::layer_dev & D = G.layer[(size_t)il];
        ds41_dspark_gpu::layer_scratch & S = G.scr[(size_t)il];
        const int dev = D.dev;
        sycl::queue & q = Q(dev);
        const float * xin = G.seed_main;
        if (dev != gd) {
            q.memcpy(S.seed_x, main_host.data(), main_host.size() * sizeof(float));
            xin = S.seed_x;
        }
        gemv1_rows(dev, D.wkv.p, D.wkv.t, G.dim, G.D, xin, G.dim, S.seed_kv, G.D, n);
        rmsnorm_launch(q, S.seed_kv, D.kv_norm, S.seed_kv, n, G.D, G.rms_eps);
        for (int r = 0; r < n; r++) {
            float * kv = S.seed_kv + (size_t)r * (size_t)G.D;
            ds41_rope_launch(q, kv, 1, G.D, G.rot_off, G.n_rot, positions[(size_t)r], 0, DV(dev).fwin, false);
            fp8_round_launch(q, kv, G.D);
            ds41_window_write_launch(q, kv, D.ring_kv, D.ring_pos, positions[(size_t)r], G.W, G.D);
        }
    }
}

std::vector<int> ds41_gpu_state::draft_block(int anchor, int pos0, std::vector<float> * conf_out) {
    std::vector<int> drafts;
    if (!dspark_on || !dspark || !dspark->ready || dspark_nmax <= 0) {
        return drafts;
    }
    ds41_dspark_gpu & G = *dspark;
    const ds41_dspark_model & DM = *G.model;
    static const bool dbg = si::env::flag("PF_DS41_DSPARK_DEBUG");
    const int T = G.T;
    const int n_topk = G.topk;
    if (dbg) {
        si::logf("[dspark] draft_block anchor=%d pos0=%d\n", anchor, pos0);
    }
    const int nd = std::min(dspark_nmax, T);
    if (anchor < 0 || anchor >= G.n_vocab) {
        return drafts;
    }
    const int gd = G.plan.global_dev;
    const size_t hrow_b = (size_t)hc * (size_t)dim;
    const size_t qb_b = (size_t)H * (size_t)D;
    const size_t og_b = (size_t)out_g * (size_t)out_rank;
    const size_t hc_mix_b = (size_t)(2 + hc) * (size_t)hc;
    const size_t comb_b = (size_t)hc * (size_t)hc;
    const int kparts = (int)ds41_hc_mix_partials(hc);
    const float kq_scale = 1.f / std::sqrt((float)D);

    // Block embeddings: [anchor, noise x (block_size-1)] from the target's
    // shared token embedding table (dequantized on the host, replicated to hc).
    const wt & te = m.tok_embd;
    const size_t te_rb = ggml_row_bytes(te.type, (uint64_t)te.K);
    const char * te_base = (const char *)wp(0, te.data);
    std::vector<float> emb((size_t)T * (size_t)dim);
    for (int t = 0; t < T; t++) {
        const int id = (t == 0) ? anchor : DM.hp.noise_token_id;
        if (id < 0 || id >= G.n_vocab) {
            throw std::runtime_error("[dspark] noise token id out of vocabulary");
        }
        dequantize_row(te.type, te_base + (size_t)id * te_rb, emb.data() + (size_t)t * (size_t)dim, dim);
    }
    for (int t = 0; t < T; t++) {
        float * hrow = G.hstage.data() + (size_t)t * hrow_b;
        const float * erow = emb.data() + (size_t)t * (size_t)dim;
        for (int s = 0; s < hc; s++) {
            std::memcpy(hrow + (size_t)s * (size_t)dim, erow, (size_t)dim * sizeof(float));
        }
    }
    std::vector<float> pre_init((size_t)T * (size_t)hc, 0.f);
    for (int t = 0; t < T; t++) {
        pre_init[(size_t)t * (size_t)hc] = 1.f;
    }
    {
        ds41_dspark_gpu::layer_scratch & S0 = G.scr[0];
        const int dev0 = G.layer[0].dev;
        Q(dev0).memcpy(S0.h, G.hstage.data(), (size_t)T * hrow_b * sizeof(float));
        Q(dev0).memcpy(S0.pre_cur, pre_init.data(), pre_init.size() * sizeof(float));
    }
    std::vector<int> rids((size_t)T * (size_t)n_topk);
    std::vector<float> rwts((size_t)T * (size_t)n_topk);

    for (int il = 0; il < G.n_layer; il++) {
        const ds41_dspark_gpu::layer_dev & LD = G.layer[(size_t)il];
        ds41_dspark_gpu::layer_scratch & S = G.scr[(size_t)il];
        const int dev = LD.dev;
        sycl::queue & q = Q(dev);
        devbuf & dv = DV(dev);
        if (il > 0) {
            ds41_dspark_gpu::layer_scratch & P = G.scr[(size_t)(il - 1)];
            const int pdev = G.layer[(size_t)(il - 1)].dev;
            if (pdev == dev) {
                q.memcpy(S.h, P.h, (size_t)T * hrow_b * sizeof(float));
                q.memcpy(S.pre_cur, P.pre_cur, (size_t)T * (size_t)hc * sizeof(float));
            } else {
                Q(pdev).memcpy(G.hstage.data(), P.h, (size_t)T * hrow_b * sizeof(float)).wait();
                q.memcpy(S.h, G.hstage.data(), (size_t)T * hrow_b * sizeof(float));
                Q(pdev).memcpy(G.pstage.data(), P.pre_cur, (size_t)T * (size_t)hc * sizeof(float)).wait();
                q.memcpy(S.pre_cur, G.pstage.data(), (size_t)T * (size_t)hc * sizeof(float));
            }
        }
        // ---- A: mHC attention mixes + pre-mix/norm per row ----------------
        q.memcpy(S.res, S.h, (size_t)T * hrow_b * sizeof(float));
        for (int t = 0; t < T; t++) {
            float * hrow = S.h + (size_t)t * hrow_b;
            ds41_hc_mixes_launch(q, hrow, LD.hc_attn_fn, LD.hc_attn_scale, LD.hc_attn_base,
                                 S.mixes + (size_t)t * hc_mix_b, S.parts + (size_t)t * (size_t)kparts,
                                 S.a_pre + (size_t)t * (size_t)hc, S.a_post + (size_t)t * (size_t)hc,
                                 S.a_comb + (size_t)t * comb_b, hc, dim, G.sinkhorn_iters, G.sinkhorn_eps);
            ds41_hc_pre_launch(q, hrow, S.pre_cur + (size_t)t * (size_t)hc, dv.mixx, hc, dim);
            rmsnorm_launch(q, dv.mixx, LD.attn_norm, S.x + (size_t)t * (size_t)dim, 1, dim, G.rms_eps);
        }
        // ---- B: batched q_a / q_norm / q_b / wkv / kv_norm ---------------
        gemv1_rows(dev, LD.wq_a.p, LD.wq_a.t, G.dim, G.q_lora, S.x, G.dim, S.qr, G.q_lora, T);
        rmsnorm_launch(q, S.qr, LD.q_a_norm, S.qr, T, G.q_lora, G.rms_eps);
        gemv1_rows(dev, LD.wq_b.p, LD.wq_b.t, G.q_lora, G.H * G.D, S.qr, G.q_lora, S.qb, (int)qb_b, T);
        gemv1_rows(dev, LD.wkv.p, LD.wkv.t, G.dim, G.D, S.x, G.dim, S.kv, G.D, T);
        rmsnorm_launch(q, S.kv, LD.kv_norm, S.kv, T, G.D, G.rms_eps);
        // ---- C: RoPE + fp8 kv, non-causal window + whole block attention ---
        for (int t = 0; t < T; t++) {
            const int pos = pos0 + t;
            ds41_rope_launch(q, S.qb + (size_t)t * qb_b, H, D, rot_off, n_rot, pos, 0, dv.fwin, false);
            ds41_rope_launch(q, S.kv + (size_t)t * (size_t)D, 1, D, rot_off, n_rot, pos, 0, dv.fwin, false);
            fp8_round_launch(q, S.kv + (size_t)t * (size_t)D, D);
        }
        for (int t = 0; t < T; t++) {
            const int pos = pos0 + t;
            const int n_win = std::min(pos0, G.W);
            const int win_start = std::max(0, pos0 - G.W);
            ds41_mla_attn_launch(q, S.qb + (size_t)t * qb_b, LD.ring_kv, LD.ring_pos, G.W, S.kv, T,
                                 LD.attn_sinks, H, D, pos, n_win, win_start, kq_scale, dv.fwin, rot_off, n_rot,
                                 S.ob + (size_t)t * qb_b);
            fp8_round_launch(q, S.ob + (size_t)t * qb_b, H * D);
        }
        // ---- D: grouped wo_a + wo_b --------------------------------------
        const int gsz = H / out_g * D;
        const size_t wa_row_b = ggml_row_bytes(LD.wo_a.t, (uint64_t)gsz);
        const char * wa = (const char *)LD.wo_a.p;
        for (int g = 0; g < out_g; g++) {
            gemv1_rows(dev, wa + (size_t)g * (size_t)out_rank * wa_row_b, LD.wo_a.t, gsz, out_rank,
                       S.ob + (size_t)g * (size_t)gsz, (int)qb_b, S.og + (size_t)g * (size_t)out_rank, (int)og_b, T);
        }
        gemv1_rows(dev, LD.wo_b.p, LD.wo_b.t, (int)og_b, G.dim, S.og, (int)og_b, S.y, G.dim, T);
        // ---- E: mHC attention post, ffn mixes, ffn pre/norm --------------
        for (int t = 0; t < T; t++) {
            float * hrow = S.h + (size_t)t * hrow_b;
            ds41_hc_post_launch(q, S.y + (size_t)t * (size_t)dim, S.res + (size_t)t * hrow_b,
                                S.a_post + (size_t)t * (size_t)hc, S.a_comb + (size_t)t * comb_b, hrow, hc, dim);
            q.memcpy(S.res + (size_t)t * hrow_b, hrow, hrow_b * sizeof(float));
            ds41_hc_mixes_launch(q, hrow, LD.hc_ffn_fn, LD.hc_ffn_scale, LD.hc_ffn_base,
                                 S.mixes + (size_t)t * hc_mix_b, S.parts + (size_t)t * (size_t)kparts,
                                 S.f_pre + (size_t)t * (size_t)hc, S.f_post + (size_t)t * (size_t)hc,
                                 S.f_comb + (size_t)t * comb_b, hc, dim, G.sinkhorn_iters, G.sinkhorn_eps);
            ds41_hc_pre_launch(q, hrow, S.a_pre + (size_t)t * (size_t)hc, dv.mixx, hc, dim);
            rmsnorm_launch(q, dv.mixx, LD.ffn_norm, S.x + (size_t)t * (size_t)dim, 1, dim, G.rms_eps);
            q.memcpy(S.pre_cur + (size_t)t * (size_t)hc, S.f_pre + (size_t)t * (size_t)hc,
                     (size_t)hc * sizeof(float));
        }
        // ---- F/G: router + shared FFN + routed experts -------------------
        if (G.cpu_experts) {
            // Launch the router and copy x to the host, then enqueue the shared
            // expert behind the copy and wait on the copy event: the host CPU
            // routed-expert pass runs while the GPU computes the shared FFN.
            q.memcpy(dv.r_bias, LD.exp_bias, (size_t)G.E * sizeof(float));
            ds41_router_launch(q, LD.gate_inp.p, LD.gate_inp.t, S.x, T, G.dim, dv.r_bias, nullptr, 0, G.E, G.topk,
                               G.expert_scale, S.r_logits, S.r_ids, S.r_wts);
            q.memcpy(rids.data(), S.r_ids, (size_t)T * (size_t)n_topk * sizeof(int32_t));
            q.memcpy(rwts.data(), S.r_wts, (size_t)T * (size_t)n_topk * sizeof(float));
            auto ev_x = q.memcpy(G.cpu_x.data(), S.x, (size_t)T * (size_t)dim * sizeof(float));
            gemv1_rows(dev, LD.ffn_gate.p, LD.ffn_gate.t, G.dim, G.ff_shexp, S.x, G.dim, S.sh_g, G.ff_shexp, T);
            gemv1_rows(dev, LD.ffn_up.p, LD.ffn_up.t, G.dim, G.ff_shexp, S.x, G.dim, S.sh_u, G.ff_shexp, T);
            swiglu_clamp_launch(q, S.sh_g, S.sh_u, S.sh_h, T * G.ff_shexp, LD.clamp_shexp);
            gemv1_rows(dev, LD.ffn_down.p, LD.ffn_down.t, G.ff_shexp, G.dim, S.sh_h, G.ff_shexp, S.sfn, G.dim, T);
            ev_x.wait();
            draft_cpu_moe(il, G.cpu_x.data(), G.cpu_y.data(), rids.data(), rwts.data());
            q.memcpy(S.moe_y, G.cpu_y.data(), (size_t)T * (size_t)dim * sizeof(float));
        } else {
            gemv1_rows(dev, LD.ffn_gate.p, LD.ffn_gate.t, G.dim, G.ff_shexp, S.x, G.dim, S.sh_g, G.ff_shexp, T);
            gemv1_rows(dev, LD.ffn_up.p, LD.ffn_up.t, G.dim, G.ff_shexp, S.x, G.dim, S.sh_u, G.ff_shexp, T);
            swiglu_clamp_launch(q, S.sh_g, S.sh_u, S.sh_h, T * G.ff_shexp, LD.clamp_shexp);
            gemv1_rows(dev, LD.ffn_down.p, LD.ffn_down.t, G.ff_shexp, G.dim, S.sh_h, G.ff_shexp, S.sfn, G.dim, T);
            q.memcpy(dv.r_bias, LD.exp_bias, (size_t)G.E * sizeof(float));
            ds41_router_launch(q, LD.gate_inp.p, LD.gate_inp.t, S.x, T, G.dim, dv.r_bias, nullptr, 0, G.E, G.topk,
                               G.expert_scale, S.r_logits, S.r_ids, S.r_wts);
            q.memcpy(rids.data(), S.r_ids, (size_t)T * (size_t)n_topk * sizeof(int32_t));
            q.memcpy(rwts.data(), S.r_wts, (size_t)T * (size_t)n_topk * sizeof(float));
            q.wait();
            q.memset(S.moe_y, 0, (size_t)T * (size_t)dim * sizeof(float));
            struct group_t {
                int tok;
                float wt;
            };
            std::vector<std::vector<group_t>> groups((size_t)G.E);
            for (int t = 0; t < T; t++) {
                for (int kk = 0; kk < n_topk; kk++) {
                    const int e = rids[(size_t)t * (size_t)n_topk + (size_t)kk];
                    if (e < 0 || e >= G.E) {
                        throw std::runtime_error("[dspark] drafter router returned an expert id out of range");
                    }
                    groups[(size_t)e].push_back({t, rwts[(size_t)t * (size_t)n_topk + (size_t)kk]});
                }
            }
            for (int e = 0; e < G.E; e++) {
                const auto & gr = groups[(size_t)e];
                if (gr.empty()) {
                    continue;
                }
                const int g = (int)gr.size();
                for (int gi = 0; gi < g; gi++) {
                    q.memcpy(S.moe_x + (size_t)gi * (size_t)dim, S.x + (size_t)gr[(size_t)gi].tok * (size_t)dim,
                             (size_t)dim * sizeof(float));
                }
                const void * gp = (const uint8_t *)LD.ge + (size_t)e * LD.ge_pb;
                const void * up = (const uint8_t *)LD.ue + (size_t)e * LD.ue_pb;
                const void * dp = (const uint8_t *)LD.de + (size_t)e * LD.de_pb;
                gemv1_rows(dev, gp, LD.gt, G.dim, G.ff_exp, S.moe_x, G.dim, S.moe_g, G.ff_exp, g);
                gemv1_rows(dev, up, LD.ut, G.dim, G.ff_exp, S.moe_x, G.dim, S.moe_u, G.ff_exp, g);
                swiglu_clamp_launch(q, S.moe_g, S.moe_u, S.moe_h, g * G.ff_exp, LD.clamp_exp);
                gemv1_rows(dev, dp, LD.dt, G.ff_exp, G.dim, S.moe_h, G.ff_exp, S.col, G.dim, g);
                for (int gi = 0; gi < g; gi++) {
                    yadd_launch(q, S.moe_y + (size_t)gr[(size_t)gi].tok * (size_t)dim,
                                S.col + (size_t)gi * (size_t)dim, gr[(size_t)gi].wt, dim);
                }
            }
        }
        yadd_launch(q, S.moe_y, S.sfn, 1.f, T * dim);
        for (int t = 0; t < T; t++) {
            ds41_hc_post_launch(q, S.moe_y + (size_t)t * (size_t)dim, S.res + (size_t)t * hrow_b,
                                S.f_post + (size_t)t * (size_t)hc, S.f_comb + (size_t)t * comb_b,
                                S.h + (size_t)t * hrow_b, hc, dim);
        }
    }

    // ---- final collapse with the last stage's ffn pre-mix ---------------
    const int last_model_layer = G.n_layer - 1;
    ds41_dspark_gpu::layer_scratch & SL = G.scr[(size_t)last_model_layer];
    const int last_dev = G.layer[(size_t)last_model_layer].dev;
    for (int t = 0; t < T; t++) {
        ds41_hc_pre_launch(Q(last_dev), SL.h + (size_t)t * hrow_b, SL.pre_cur + (size_t)t * (size_t)hc,
                           SL.col + (size_t)t * (size_t)dim, hc, dim);
    }
    Q(last_dev).memcpy(G.xh_host.data(), SL.col, (size_t)T * (size_t)dim * sizeof(float)).wait();
    Q(gd).memcpy(G.xh0, G.xh_host.data(), (size_t)T * (size_t)dim * sizeof(float));

    // ---- trunk LM head + chained Markov bias + confidence ---------------
    drafts.reserve((size_t)nd);
    if (conf_out) {
        conf_out->clear();
        conf_out->reserve((size_t)nd);
    }
    const wt & w1 = DM.markov_w1;
    const size_t w1_rb = ggml_row_bytes(w1.type, (uint64_t)w1.K);
    int prev = anchor;
    for (int t = 0; t < nd; t++) {
        rmsnorm_launch(Q(gd), G.xh0 + (size_t)t * (size_t)dim, G.output_norm, G.xn + (size_t)t * (size_t)dim, 1,
                       dim, G.rms_eps);
        gemv1(gd, wk(gd, m.output.data), m.output.type, m.output.K, m.output.N,
              G.xn + (size_t)t * (size_t)dim, G.logits_row);
        dequantize_row(w1.type, (const char *)w1.data + (size_t)prev * w1_rb, G.mrow.data(), G.rank);
        Q(gd).memcpy(G.mvec, G.mrow.data(), (size_t)G.rank * sizeof(float));
        gemv1(gd, G.markov_w2, G.markov_w2_type, G.rank, G.n_vocab, G.mvec, G.mbias);
        if (G.markov_w2_bias) {
            yadd_launch(Q(gd), G.logits_row, G.markov_w2_bias, 1.f, G.n_vocab);
        }
        yadd_launch(Q(gd), G.logits_row, G.mbias, 1.f, G.n_vocab);
        Q(gd).memcpy(G.logits_host_row.data(), G.logits_row, (size_t)G.n_vocab * sizeof(float)).wait();
        int tok = 0;
        float best = G.logits_host_row[0];
        for (int v = 1; v < G.n_vocab; v++) {
            if (G.logits_host_row[(size_t)v] > best) {
                best = G.logits_host_row[(size_t)v];
                tok = v;
            }
        }
        drafts.push_back(tok);
        if (conf_out) {
            float score = 0.f;
            if (DM.conf_proj) {
                const float * cw = DM.conf_proj;
                const float * xr = G.xh_host.data() + (size_t)t * (size_t)dim;
                for (int i = 0; i < dim; i++) {
                    score += cw[i] * xr[i];
                }
                for (int i = 0; i < G.rank; i++) {
                    score += cw[dim + i] * G.mrow[(size_t)i];
                }
                if (DM.conf_bias) {
                    score += DM.conf_bias[0];
                }
                conf_out->push_back(1.f / (1.f + std::exp(-score)));
            } else {
                conf_out->push_back(1.f);
            }
        }
        prev = tok;
    }
    (void)og_b;
    return drafts;
}

// Routed draft MoE on host cores through the shared CPU grouped-expert block
// kernel (the same AVX-512/VNNI path target prefill uses): each expert plane is
// read straight from the sidecar mmap, grouped by expert across the block rows
// and reduced with the router weights.  Keeping the 6.7 GiB of MXFP4 experts
// off the 16 GiB cards preserves the trunk bank for target decode/verify.
void ds41_gpu_state::draft_cpu_moe(int il, const float * x_host, float * y_host, const int32_t * rids,
                                   const float * rwts) {
    ds41_dspark_gpu & G = *dspark;
    const ds41_dspark_model & DM = *G.model;
    const ds41_dspark_layer & L = DM.layers[(size_t)il];
    const int K = G.topk;
    const int P = G.T * K;
    for (int i = 0; i < P; i++) {
        const int e = rids[i];
        if (e < 0 || e >= G.E) {
            throw std::runtime_error("[dspark] drafter router returned an expert id out of range");
        }
    }
    cpu_moe cm{};
    cm.gate_exps = {(const char *)L.gate_exps.data, L.gate_exps.type, L.gate_exps.K, L.gate_exps.N,
                    L.gate_exps.plane_bytes};
    cm.up_exps = {(const char *)L.up_exps.data, L.up_exps.type, L.up_exps.K, L.up_exps.N, L.up_exps.plane_bytes};
    cm.down_exps = {(const char *)L.down_exps.data, L.down_exps.type, L.down_exps.K, L.down_exps.N,
                    L.down_exps.plane_bytes};
    cm.n_expert = G.E;
    cm.top_k = K;
    cm.n_ff_exp = G.ff_exp;
    cm.n_embd = G.dim;
    cpu_moe_experts(cm, x_host, G.dim, G.T, K, rids, nullptr, G.cpu_d.data(), G.dim, true, L.clamp_exp);
    std::fill(y_host, y_host + (size_t)G.T * (size_t)G.dim, 0.f);
    cpu_moe_reduce(G.cpu_d.data(), rwts, K, G.T, G.dim, G.dim, y_host, G.dim);
}

void ds41_gpu_state::verify_begin(const int * toks, int M, int pos0, std::vector<int> & hrows,
                                  std::vector<float> & margins) {
    hrows.assign((size_t)M, 0);
    margins.assign((size_t)M, 0.f);
    if (!dspark_on || !dspark || !dspark->ready || !batch_m || M <= 0) {
        return;
    }
    if (M > tap_maxm || M > W) {
        throw std::runtime_error("[dspark] verify block exceeds the capture buffer");
    }
    for (int d = 0; d < ndev; d++) {
        Q(d).wait();
    }
    // Save the cache state the block may overwrite: per-layer window slots for
    // its positions, each compressor's ring + metadata, and the Engram history.
    v_win_old.resize((size_t)n_layer);
    v_winpos_old.resize((size_t)n_layer);
    for (int li = 0; li < n_layer; li++) {
        const int dev = dev_of_layer(li);
        sycl::queue & q = Q(dev);
        v_win_old[(size_t)li].resize((size_t)M * (size_t)D);
        v_winpos_old[(size_t)li].resize((size_t)M);
        for (int r = 0; r < M; r++) {
            const int slot = (pos0 + r) % W;
            q.memcpy(v_win_old[(size_t)li].data() + (size_t)r * (size_t)D,
                     win[(size_t)li] + (size_t)slot * (size_t)D, (size_t)D * sizeof(float));
            q.memcpy(&v_winpos_old[(size_t)li][(size_t)r], &winpos[(size_t)li][slot], sizeof(int32_t));
        }
    }
    v_src_old.resize(sources.size());
    v_ring_k.assign(sources.size(), {});
    v_ring_g.assign(sources.size(), {});
    for (size_t si = 0; si < sources.size(); si++) {
        src & S = sources[si];
        vsrc_save & V = v_src_old[si];
        V.clen = S.clen;
        V.ring_n = S.ring_n;
        V.ik_rows = S.ik_rows;
        if (S.ratio > 1) {
            V.rkv.resize((size_t)S.ratio * (size_t)D);
            V.rsc.resize((size_t)S.ratio * (size_t)D);
            Q(S.dev).memcpy(V.rkv.data(), S.rkv, V.rkv.size() * sizeof(float));
            Q(S.dev).memcpy(V.rsc.data(), S.rsc, V.rsc.size() * sizeof(float));
            v_ring_k[si].assign((size_t)M * (size_t)D, 0.f);
            v_ring_g[si].assign((size_t)M * (size_t)D, 0.f);
        }
    }
    std::memcpy(v_hist, hist, sizeof(v_hist));
    v_hist_n = hist_n;
    for (int d = 0; d < ndev; d++) {
        Q(d).wait();
    }
    static const bool vdbg = si::env::flag("PF_DS41_DSPARK_DEBUG");
    if (vdbg) {
        si::logf("[dspark] verify_begin M=%d pos0=%d snapshot saved\n", M, pos0);
    }
    verify_active = true;
    verify_pos0 = pos0;
    verify_M = M;
    verify_row = 0;
    tap_capture = true;
    cand_min_pos = -1;
    have_dec_cand = false;
    have_dec_sel = false;
    dec_cand.clear();
    dec_sel.clear();
    forward_range(toks, M, nullptr, 0, n_layer, pos0);
    tap_capture = false;
    for (int d = 0; d < ndev; d++) {
        Q(d).wait();
    }
    if (vdbg) {
        si::logf("[dspark] verify forward_range done M=%d\n", M);
    }
    // Target logits for every row of the block: collapse + head + argmax/margin.
    const int last_dev = dev_of_layer(n_layer - 1);
    if (last_dev != 0) {
        handoff_chunk(last_dev, 0, M);
    }
    const size_t hrow_b = (size_t)hc * (size_t)dim;
    ds41_dspark_gpu & G = *dspark;
    for (int r = 0; r < M; r++) {
        if (!abl_nohead) {
            head_rows(0, cb[0].h + (size_t)r * hrow_b, cb[0].pre + (size_t)r * (size_t)hc);
        }
        Q(0).memcpy(G.logits_host_row.data(), DV(0).logits, (size_t)G.n_vocab * sizeof(float)).wait();
        int best = 0;
        float v1 = G.logits_host_row[0];
        float v2 = -std::numeric_limits<float>::infinity();
        for (int v = 1; v < G.n_vocab; v++) {
            const float x = G.logits_host_row[(size_t)v];
            if (x > v1) {
                v2 = v1;
                v1 = x;
                best = v;
            } else if (x > v2) {
                v2 = x;
            }
        }
        hrows[(size_t)r] = best;
        margins[(size_t)r] = v1 - v2;
    }
}

void ds41_gpu_state::verify_commit(int keep, int pos0, int M, const int * toks) {
    if (!verify_active || !dspark_on) {
        return;
    }
    if (keep < 1) {
        keep = 1;
    }
    if (keep > M) {
        keep = M;
    }
    static const bool cdbg = si::env::flag("PF_DS41_DSPARK_DEBUG");
    if (cdbg) {
        si::logf("[dspark] verify_commit keep=%d M=%d\n", keep, M);
    }
    if (keep == M) {
        // The full block is committed: forward_range already left pos, hist and
        // every cache aligned with pos0 + M.
        verify_active = false;
        return;
    }
    ds41_dspark_gpu & G = *dspark;
    // Window rings: keep the updated slots of the accepted rows, restore the
    // old slots of the rejected tail.
    for (int li = 0; li < n_layer; li++) {
        const int dev = dev_of_layer(li);
        sycl::queue & q = Q(dev);
        for (int r = keep; r < M; r++) {
            const int slot = (pos0 + r) % W;
            q.memcpy(win[(size_t)li] + (size_t)slot * (size_t)D,
                     v_win_old[(size_t)li].data() + (size_t)r * (size_t)D, (size_t)D * sizeof(float));
            q.memcpy(&winpos[(size_t)li][slot], &v_winpos_old[(size_t)li][(size_t)r], sizeof(int32_t));
        }
    }
    // Compressor sources: restore the pre-block ring, then replay the accepted
    // rows' logged ring writes; clen/ik_rows keep only the completed accepted
    // groups (their compressed rows were appended sequentially by the verify
    // forward and remain valid at the same row indices).
    for (size_t si = 0; si < sources.size(); si++) {
        src & S = sources[si];
        const vsrc_save & V = v_src_old[si];
        sycl::queue & q = Q(S.dev);
        if (S.ratio == 1) {
            S.clen = V.clen + keep;
            S.ik_rows = V.ik_rows + keep;
            continue;
        }
        q.memcpy(S.rkv, V.rkv.data(), V.rkv.size() * sizeof(float));
        q.memcpy(S.rsc, V.rsc.data(), V.rsc.size() * sizeof(float));
        const int owner_layer = d.kv_src[si];
        const bool has_gate = ds41_layer_of(m.layers[(size_t)owner_layer]).comp_wgate.data != nullptr;
        const int old_rn = V.ring_n;
        for (int r = 0; r < keep; r++) {
            const int slot = (old_rn + r) % S.ratio;
            q.memcpy(S.rkv + (size_t)slot * (size_t)D, v_ring_k[si].data() + (size_t)r * (size_t)D,
                     (size_t)D * sizeof(float));
            if (has_gate) {
                q.memcpy(S.rsc + (size_t)slot * (size_t)D, v_ring_g[si].data() + (size_t)r * (size_t)D,
                         (size_t)D * sizeof(float));
            }
        }
        const int total = old_rn + keep;
        S.ring_n = total % S.ratio;
        const int groups = total / S.ratio;
        S.clen = V.clen + groups;
        S.ik_rows = V.ik_rows + groups;
    }
    // Engram history: rebuild from the restored pre-block history with only the
    // kept input tokens.
    std::memcpy(hist, v_hist, sizeof(hist));
    hist_n = v_hist_n;
    const auto & tab = ds41_model(m).engram_token_map;
    for (int r = 0; r < keep; r++) {
        int64_t mapped = toks[r];
        if (!tab.empty() && toks[r] >= 0 && (size_t)toks[r] < tab.size()) {
            mapped = tab[(size_t)toks[r]];
        }
        for (int i = 7; i > 0; i--) {
            hist[i] = hist[i - 1];
        }
        hist[0] = mapped;
        hist_n = std::min(8, pos0 + r + 1);
    }
    pos = pos0 + keep;
    verify_active = false;
    (void)G;
}

void ds41_gpu_state::reset_dspark() {
    if (!dspark || !dspark->ready) {
        return;
    }
    ds41_dspark_gpu & G = *dspark;
    for (int il = 0; il < G.n_layer; il++) {
        const int dev = G.layer[(size_t)il].dev;
        Q(dev).memset(G.layer[(size_t)il].ring_pos, 0xff, (size_t)G.W * sizeof(int32_t));
    }
    for (int i = 0; i < ndev; i++) {
        Q(i).wait();
    }
    std::fill(tap_pos.begin(), tap_pos.end(), -1);
    verify_active = false;
}

void ds41_gpu_state::reset_state() {
    pos = 0;
    hist[0] = hist[1] = hist[2] = hist[3] = hist[4] = hist[5] = hist[6] = hist[7] = 0;
    hist_n = 0;
    cand.clear();
    cand_nb = 0;
    has_cand = false;
    range_cand.clear();
    range_cand_nb.clear();
    dec_cand.clear();
    dec_cand_nb.clear();
    have_dec_cand = false;
    range_sel.clear();
    range_sel_k.clear();
    dec_sel.clear();
    dec_sel_k.clear();
    have_dec_sel = false;
    dec_sel_dev = -1;
    cand_min_pos = -1;
    sel_k = 0;
    sel_dev = -1;
    for (int i = 0; i < ndev; i++) {
        for (int li = 0; li < n_layer; li++) {
            if (dev_of_layer(li) != i) {
                continue;
            }
            Q(i).memset(win[(size_t)li], 0, (size_t)W * (size_t)D * sizeof(float));
            Q(i).memset(winpos[(size_t)li], 0xff, (size_t)W * sizeof(int32_t));
        }
    }
    for (src & S : sources) {
        S.clen = S.ring_n = S.ik_rows = 0;
    }
    verify_active = false;
    reset_dspark();
}

// ===========================================================================
// Engram (host hash + gather, device projection/apply)
// ===========================================================================
void ds41_gpu_state::engram_rows(int li, const int64_t * h, int n_hist, int32_t * rows) const {
    const int ncol = d.ple_n_heads;
    const int eidx = d.engram_index_of[li];
    const int ng = std::min(d.ple_ngram, 8);
    int64_t tok[8];
    for (int s = 0; s < ng; s++) {
        tok[s] = (s < n_hist) ? h[s] : (int64_t)pad;
    }
    int64_t rolling = (int64_t)((uint64_t)tok[0] * (uint64_t)d.ple_mult[(size_t)eidx * 4 + 0]);
    for (int o = 1; o < ng; o++) {
        const int64_t prod = (int64_t)((uint64_t)tok[o] * (uint64_t)d.ple_mult[(size_t)eidx * 4 + o]);
        rolling = (int64_t)((uint64_t)rolling ^ (uint64_t)prod);
        for (int hj = 0; hj < d.ple_heads_per_ngram; hj++) {
            const int col = (o - 1) * d.ple_heads_per_ngram + hj;
            const int64_t voc = (int64_t)d.ple_vocab[(size_t)eidx * ncol + col];
            int64_t r = rolling % voc;
            if (r < 0) {
                r += voc;
            }
            rows[col] = (int32_t)(r + (int64_t)d.ple_off[(size_t)eidx * ncol + col]);
        }
    }
}

void ds41_gpu_state::engram_apply(int li, int dev, float * h) {
    const layer_t & L = m.layers[(size_t)li];
    const int ncol = d.ple_n_heads;
    const int hd = d.ple_head_dim;

    int32_t rows[64];
    engram_rows(li, hist, hist_n, rows);

    // Gather the 24 rows through the direct-mapped RAM tier (misses use pread
    // on the table shard) instead of faulting the 126 GiB mmap on every token.
    std::vector<float> ev((size_t)ncol * (size_t)hd);
    if (engram_cache_.ready()) {
        engram_cache_.gather(rows, ncol, ev.data());
    } else {
        const wt & tab = ds41_model(m).ple_table;
        const size_t rb = ggml_row_bytes(tab.type, (uint64_t)tab.K);
        const char * base = (const char *)tab.data;
        for (int col = 0; col < ncol; col++) {
            dequantize_row(tab.type, base + (size_t)rows[col] * rb, ev.data() + (size_t)col * hd, hd);
        }
    }
    if (eng_bf16) {
        for (float & v : ev) {
            v = bf16g(v);
        }
    }
    devbuf & t = DV(dev);
    t.q->memcpy(t.eng_ev, ev.data(), ev.size() * sizeof(float)).wait();
    gemv1(dev, wk(dev, ds41_layer_of(L).engram_kv.data), ds41_layer_of(L).engram_kv.type, ds41_layer_of(L).engram_kv.K, ds41_layer_of(L).engram_kv.N,
          t.eng_ev, t.eng_kv);
    engram_dot_launch(*t.q, h, t.eng_kv, (const float *)wp(dev, ds41_layer_of(L).engram_gate), hc, dim, t.eng_g);
    engram_add_launch(*t.q, h, t.eng_kv, t.eng_g, hc, dim);
}

// ===========================================================================
// KV source (compressor) and indexer
// ===========================================================================
void ds41_gpu_state::append_src(int li, int sidx, const float * latent, int block) {
    const layer_t & L = m.layers[(size_t)li];
    src & S = sources[(size_t)sidx];
    const int dev = S.dev;
    devbuf & t = DV(dev);
    sycl::queue & q = *t.q;
    const int row = S.clen;
    if (row >= (int)S.maxclen) {
        throw std::runtime_error("ds41 GPU: compressed cache overflow");
    }
    // compressed K row: rope at the block start, then fp4(block=16, e4m3)
    q.memcpy(t.rowo, latent, (size_t)D * sizeof(float));
    ds41_rope_launch(q, t.rowo, 1, D, rot_off, n_rot, block * S.ratio, 0, t.fcomp, false);
    // Pack the rounded E2M1 row + f16 block scales.  The packing carries the
    // same nearest-even code and E4M3 scale as fp4_round_row, so it is lossless
    // against the old f32 rounded cache and ~6.5x smaller (320 B vs 2048 B).
    ds41_fp4_pack_row_launch(q, t.rowo, D, 16, true, S.ckv + (size_t)row * S.ckv_rb);

    // index key from the *pre-rope* latent
    gemv1(dev, wk(dev, ds41_layer_of(L).idx_attn_k.data), ds41_layer_of(L).idx_attn_k.type, ds41_layer_of(L).idx_attn_k.K,
          ds41_layer_of(L).idx_attn_k.N, latent, t.ikproj);
    rms(dev, t.ikproj, ds41_layer_of(L).idx_k_norm, t.ikproj, idx_hd);
    ds41_rope_launch(q, t.ikproj, 1, idx_hd, idx_hd - 64, 64, block * S.ratio, 0, t.fcomp, false);
    ds41_fp4_pack_row_launch(q, t.ikproj, idx_hd, 32, false, S.ik + (size_t)row * S.ik_rb);
    S.clen = row + 1;
    S.ik_rows = S.clen;
}

void ds41_gpu_state::push_kvsrc(int li, int dev, const float * x) {
    const layer_t & L = m.layers[(size_t)li];
    const int sidx = kv_slot_of[(size_t)li];
    if (sidx < 0) {
        return;
    }
    src & S = sources[(size_t)sidx];
    devbuf & t = DV(dev);
    if (S.ratio == 1) {
        gemv1(dev, wk(dev, ds41_layer_of(L).comp_wkv.data), ds41_layer_of(L).comp_wkv.type, ds41_layer_of(L).comp_wkv.K, ds41_layer_of(L).comp_wkv.N, x,
              t.latent);
        rms(dev, t.latent, ds41_layer_of(L).comp_norm, t.latent, D);
        append_src(li, sidx, t.latent, S.clen);
        return;
    }
    float * kdst = S.rkv + (size_t)S.ring_n * (size_t)D;
    gemv1(dev, wk(dev, ds41_layer_of(L).comp_wkv.data), ds41_layer_of(L).comp_wkv.type, ds41_layer_of(L).comp_wkv.K, ds41_layer_of(L).comp_wkv.N, x, kdst);
    if (ds41_layer_of(L).comp_wgate.data) {
        float * gdst = S.rsc + (size_t)S.ring_n * (size_t)D;
        gemv1(dev, wk(dev, ds41_layer_of(L).comp_wgate.data), ds41_layer_of(L).comp_wgate.type, ds41_layer_of(L).comp_wgate.K,
              ds41_layer_of(L).comp_wgate.N, x, gdst);
    }
    if (verify_active && verify_row >= 0 && verify_row < verify_M) {
        // Log the ring-slot writes of each verify row so a partial commit can
        // restore the rejected rows' compressor ring without recomputing.
        const size_t off = (size_t)verify_row * (size_t)D;
        if (sidx < (int)v_ring_k.size() && v_ring_k[(size_t)sidx].size() >= off + (size_t)D) {
            Q(S.dev).memcpy(v_ring_k[(size_t)sidx].data() + off, kdst, (size_t)D * sizeof(float));
        }
        if (ds41_layer_of(L).comp_wgate.data && sidx < (int)v_ring_g.size() &&
            v_ring_g[(size_t)sidx].size() >= off + (size_t)D) {
            Q(S.dev).memcpy(v_ring_g[(size_t)sidx].data() + off,
                            S.rsc + (size_t)S.ring_n * (size_t)D, (size_t)D * sizeof(float));
        }
    }
    S.ring_n++;
    if (S.ring_n < S.ratio) {
        return;
    }
    ds41_compressor_launch(*t.q, S.rkv, S.rsc, (const float *)wp(dev, ds41_layer_of(L).comp_norm), t.latent, 1,
                           S.ratio, D, hp.rms_eps);
    append_src(li, sidx, t.latent, S.clen);
    S.ring_n = 0;
}

void ds41_gpu_state::index_select(int li, int dev, const float * x, const float * qr, int32_t * sel_out,
                                  bool do_gather, int row) {
    const layer_t & L = m.layers[(size_t)li];
    const int ratio = d.compress_ratio[li];
    const int sidx = kv_slot_of[(size_t)li];
    if (sidx < 0) {
        sel_k = 0;
        return;
    }
    src & S = sources[(size_t)sidx];
    const int clen = std::min((pos + 1) / ratio, S.clen);
    if (clen <= 0) {
        sel_k = 0;
        return;
    }
    devbuf & t = DV(dev);
    sycl::queue & q = *t.q;
    int32_t * so = sel_out ? sel_out : t.sel;
    uint8_t * keep_ptr = t.cand_keep + (size_t)row * (size_t)cand_max_blocks;

    gemv1(dev, wk(dev, ds41_layer_of(L).idx_attn_q_b.data), ds41_layer_of(L).idx_attn_q_b.type,
          ds41_layer_of(L).idx_attn_q_b.K, ds41_layer_of(L).idx_attn_q_b.N, qr, t.qi);
    ds41_rope_launch(q, t.qi, idx_nh, idx_hd, idx_hd - 64, 64, pos, 0, t.fcomp, false);
    if (!noq) {
        ds41_fp4_round_launch(q, t.qi, idx_nh * idx_hd, 32, false);
    }
    gemv1(dev, wk(dev, ds41_layer_of(L).idx_proj.data), ds41_layer_of(L).idx_proj.type,
          ds41_layer_of(L).idx_proj.K, ds41_layer_of(L).idx_proj.N, x, t.iw);
    const float wscale = 1.f / std::sqrt((float)idx_hd * (float)idx_nh);
    ds41_indexer_score_fp4_launch(q, t.qi, S.ik, S.ik_rb, idx_hd, 32, t.iw, t.score, clen, idx_nh, wscale);

    if (li == d.cand_src) {
        const int nb = (clen + d.cand_block - 1) / d.cand_block;
        cand_nb = nb;
        const bool want = (cand_min_pos < 0 || pos >= cand_min_pos);
        if (want) {
            if (nb <= 16384) {
                ds41_cand_blocks_launch(q, t.score, clen, d.cand_block, d.cand_topk_blocks, keep_ptr,
                                        t.cand_nb_dev + row);
            } else {
                ds41_cand_blocks_big_launch(q, t.score, clen, d.cand_block, d.cand_topk_blocks,
                                            t.cand_bmax, t.cand_ids, keep_ptr, t.cand_nb_dev + row);
            }
            has_cand = true;
        } else {
            has_cand = false;
        }
    } else if (d.cand_src >= 0 && li > d.cand_src && has_cand) {
        ds41_cand_mask_launch(q, t.score, keep_ptr, clen, d.cand_block);
    }

    const int k = std::min(idx_k, clen);
    ds41_select_launch(q, t.score, clen, k, so);
    if (do_gather) {
        gather_rows_launch(q, S.ckv, S.ckv_rb, D, 16, so, k, t.compact);
    }
    sel_k = k;
    sel_dev = dev;
}

// ===========================================================================
// Attention (one token)
// ===========================================================================
void ds41_gpu_state::attention(int li, int dev, const float * x, float * oo) {
    const layer_t & L = m.layers[(size_t)li];
    const int ratio = d.compress_ratio[li];
    const bool comp = ratio > 0;
    const float * fc = comp ? DV(dev).fcomp : DV(dev).fwin;
    devbuf & t = DV(dev);
    sycl::queue & q = *t.q;

    // qr = rms(wq_a x, q_a_norm)
    gemv1(dev, wk(dev, ds41_layer_of(L).wq_a.data), ds41_layer_of(L).wq_a.type, ds41_layer_of(L).wq_a.K, ds41_layer_of(L).wq_a.N, x, t.qr);
    if (dbg) { q.memcpy(sstage, t.qr, (size_t)q_lora*sizeof(float)).wait(); double ss=0; for(int i=0;i<q_lora;i++) ss+=(double)sstage[i]*sstage[i]; si::logf("[ds41g]   qr rms %.6f\n", std::sqrt(ss/(double)q_lora)); }
    rms(dev, t.qr, ds41_layer_of(L).q_a_norm, t.qr, q_lora);
    gemv1(dev, wk(dev, ds41_layer_of(L).wq_b.data), ds41_layer_of(L).wq_b.type, ds41_layer_of(L).wq_b.K, ds41_layer_of(L).wq_b.N, t.qr, t.qb);
    if (dbg) { q.memcpy(sstage, t.qb, 64*sizeof(float)).wait(); double ss=0; for(int i=0;i<64;i++) ss+=(double)sstage[i]*sstage[i]; si::logf("[ds41g]   q[0:64] rms %.6f\n", std::sqrt(ss/64.0)); }
    ds41_rope_launch(q, t.qb, H, D, rot_off, n_rot, pos, 0, fc, false);

    // window K row
    gemv1(dev, wk(dev, ds41_layer_of(L).wkv.data), ds41_layer_of(L).wkv.type, ds41_layer_of(L).wkv.K, ds41_layer_of(L).wkv.N, x, t.kvrow);
    rms(dev, t.kvrow, ds41_layer_of(L).kv_norm, t.kvrow, D);
    ds41_rope_launch(q, t.kvrow, 1, D, rot_off, n_rot, pos, 0, fc, false);
    if (!noq) {
        fp8_round_launch(q, t.kvrow, D);
    }
    window_write_launch(q, t.kvrow, win[(size_t)li], winpos[(size_t)li], pos, W, D);

    if (comp) {
        const int src = d.kv_src_of[li];
        const bool is_src = (src == li);
        const bool is_idx = (li == d.topk_src_of[li]);
        if (is_src) {
            push_kvsrc(li, dev, x);
        }
        if (is_idx) {
            index_select(li, dev, x, t.qr, nullptr, false);
        }
    }

    const int n_win = std::min(pos + 1, W);
    const int win_start = std::max(0, pos - W + 1);
    int K = 0;
    if (comp && kv_slot_of[(size_t)li] >= 0) {
        K = std::min(sel_k, (int)sources[(size_t)kv_slot_of[(size_t)li]].clen);
    }
    // The compact buffer is only valid on the device that produced the
    // selection; with the 19/20 split every consumer is on that device.
    if (sel_dev != dev) {
        K = 0;
    }
    if (K > 0) {
        // Layers between two index sources reuse the previous source's ids;
        // re-gather so the compact buffer is correct after another token ran.
        const src & SG = sources[(size_t)kv_slot_of[(size_t)li]];
        gather_rows_launch(q, SG.ckv, SG.ckv_rb, D, 16, t.sel, K, t.compact);
    }
    ds41_mla_attn_launch(q, t.qb, win[(size_t)li], winpos[(size_t)li], W,
                         (K > 0) ? t.compact : nullptr, K,
                         (const float *)wp(dev, ds41_layer_of(L).attn_sinks), H, D, pos, n_win, win_start,
                         1.f / std::sqrt((float)D), fc, rot_off, n_rot, t.ob);
    if (!noq) {
        fp8_round_launch(q, t.ob, H * D);
    }

    // 8 groups through wo_a, then wo_b
    const int gsz = H / out_g * D;
    const size_t row_b = ggml_row_bytes(ds41_layer_of(L).wo_a.type, (uint64_t)ds41_layer_of(L).wo_a.K);
    const char * wab = (const char *)wk(dev, ds41_layer_of(L).wo_a.data);
    for (int g = 0; g < out_g; g++) {
        gemv1(dev, wab + (size_t)g * (size_t)out_rank * row_b, ds41_layer_of(L).wo_a.type, gsz, out_rank,
              t.ob + (size_t)g * (size_t)gsz, t.og + (size_t)g * (size_t)out_rank);
    }
    if (dbg) { q.memcpy(sstage, t.og, (size_t)out_rank*sizeof(float)).wait(); double ss=0; for(int i=0;i<out_rank;i++) ss+=(double)sstage[i]*sstage[i]; si::logf("[ds41g]   og rms %.6f\n", std::sqrt(ss/(double)out_rank));
        q.memcpy(sstage, t.ob, (size_t)std::min(64,H*D)*sizeof(float)).wait(); ss=0; double mx=0; for(int i=0;i<std::min(64,H*D);i++){ss+=(double)sstage[i]*sstage[i]; mx=std::max(mx,(double)std::fabs(sstage[i]));} si::logf("[ds41g]   attn pre-wo rms %.6f max %.6f\n", std::sqrt(ss/64.0), mx); }
    gemv1(dev, wk(dev, ds41_layer_of(L).wo_b.data), ds41_layer_of(L).wo_b.type, ds41_layer_of(L).wo_b.K, ds41_layer_of(L).wo_b.N, t.og, oo);
}

// ===========================================================================
// MoE
// ===========================================================================
int ds41_gpu_state::bank_slot(int li, int iexp, int card) {
    const int c = card >= 0 ? card : dev_of_layer(li);
    bank & B = bank_of(li, c);
    const moe_t & M = m.layers[(size_t)li].moe;
    if (B.e_slot[(size_t)iexp] >= 0) {
        const int s = B.e_slot[(size_t)iexp];
        B.age[(size_t)s] = ++B.tick;
        B.hits++;
        return s;
    }
    B.misses++;
    B.miss_bytes += B.pg + B.pu + B.pd;
    int v = -1;
    for (int r = 0; r < B.R; r++) {
        if (B.slot_e[(size_t)r] < 0) {
            v = r;
            break;
        }
    }
    if (v < 0) {
        uint32_t best = std::numeric_limits<uint32_t>::max();
        for (int r = 0; r < B.R; r++) {
            if (B.age[(size_t)r] < best) {
                best = B.age[(size_t)r];
                v = r;
            }
        }
    }
    if (B.slot_e[(size_t)v] >= 0) {
        B.e_slot[(size_t)B.slot_e[(size_t)v]] = -1;
    }
    B.slot_e[(size_t)v] = iexp;
    B.e_slot[(size_t)iexp] = v;
    B.age[(size_t)v] = ++B.tick;
    sycl::queue & q = Q(B.dev);
    devbuf & t = DV(B.dev);
    sycl::queue & cq = t.cq ? *t.cq : q;
    if (t.estage) {
        // Stage all three planes in pinned memory, then enqueue the H2D.  The
        // in-order queue orders the copy before the GEMV, but the copy itself
        // is non-blocking, so the host can stage the next expert while this
        // one transfers.  A 4-slot ring is enough to cover a token's 6 experts.
        const int si = t.estage_next++ & 7;
        if (t.estage_pending[si]) {
            t.estage_ev[si].wait();
            t.estage_pending[si] = false;
        }
        uint8_t * st = t.estage + (size_t)si * t.estage_cap;
        if (!abl_nostage) {
            const uint8_t * sg = (const uint8_t *)M.gate_exps.plane(iexp);
            const uint8_t * su = (const uint8_t *)M.up_exps.plane(iexp);
            const uint8_t * sd = (const uint8_t *)M.down_exps.plane(iexp);
            auto half = [](ds41_copy_crew::job * js, int & k, const uint8_t * src, uint8_t * dst, size_t n) {
                const size_t h = n / 2;
                js[k++] = {src, dst, h};
                js[k++] = {src + h, dst + h, n - h};
            };
            ds41_copy_crew::job js[6];
            int k = 0;
            half(js, k, sg, st, B.pg);
            half(js, k, su, st + B.pg, B.pu);
            half(js, k, sd, st + B.pg + B.pu, B.pd);
            if (crew) {
                crew->run(js, k);
            } else {
                for (int j = 0; j < k; j++) {
                    std::memcpy(js[j].d, js[j].s, js[j].n);
                }
            }
        }
        cq.memcpy((uint8_t *)B.g + (size_t)v * B.pg, st, B.pg);
        cq.memcpy((uint8_t *)B.u + (size_t)v * B.pu, st + B.pg, B.pu);
        t.estage_ev[si] = cq.memcpy((uint8_t *)B.d + (size_t)v * B.pd, st + B.pg + B.pu, B.pd);
        t.estage_pending[si] = true;
        if (t.cq) {
            // Make the compute queue wait for the copy, so the next GEMV reads
            // the slot; the copy queue is free to start the next expert's H2D.
            q.ext_oneapi_submit_barrier({t.estage_ev[si]});
        }
    } else {
        q.memcpy((uint8_t *)B.g + (size_t)v * B.pg, M.gate_exps.plane(iexp), B.pg);
        q.memcpy((uint8_t *)B.u + (size_t)v * B.pu, M.up_exps.plane(iexp), B.pu);
        q.memcpy((uint8_t *)B.d + (size_t)v * B.pd, M.down_exps.plane(iexp), B.pd);
    }
    B.uploads += 3;
    return v;
}

void ds41_gpu_state::route_one(int li, const float * x, int dev, int32_t * ids, float * wts) {
    const layer_t & L = m.layers[(size_t)li];
    devbuf & t = DV(dev);
    sycl::queue & q = *t.q;
    const float * bias = (moe_vl && router_bias_vl_p) ? router_bias_vl_p : router_bias_p;
    if (bias) {
        q.memcpy(t.r_bias, bias, (size_t)E * sizeof(float));
    }
    ds41_router_launch(q, wk(dev, L.moe.gate_inp), L.moe.gate_inp_type, x, 1, dim,
                       bias ? t.r_bias : nullptr, nullptr, 0, E, topk, d.expert_scale,
                       t.r_logits, t.r_ids, t.r_wts);
    q.memcpy(r_ids_host.data(), t.r_ids, (size_t)topk * sizeof(int32_t));
    q.memcpy(r_wts_host.data(), t.r_wts, (size_t)topk * sizeof(float));
    q.wait();
    for (int j = 0; j < topk; j++) {
        ids[j] = r_ids_host[(size_t)j];
        wts[j] = r_wts_host[(size_t)j];
    }
    if (calib) {
        for (int j = 0; j < topk; j++) {
            route_freq[(size_t)li][(size_t)ids[j]]++;
        }
    }
}

void ds41_gpu_state::moe(int li, int dev, const float * x, float * y, bool do_shared, const float * shared_acc,
                         const int32_t * pre_ids, const float * pre_wts) {
    const layer_t & L = m.layers[(size_t)li];
    devbuf & t = DV(dev);
    sycl::queue & q = *t.q;
    const float lim = d.swiglu_clamp[li];

    q.memset(y, 0, (size_t)dim * sizeof(float));

    if (split_exp) {
        // Publish x to the peer before route_one's blocking logits wait: that
        // wait drains the owner's in-order queue, so the copy is complete by
        // the time the peer's H2D is enqueued, with no extra host wait.
        q.memcpy(xp_stage, x, (size_t)dim * sizeof(float));
    }

    int32_t ids[16];
    float wts[16];
    if (pre_ids && pre_wts) {
        for (int j = 0; j < topk; j++) {
            ids[j] = pre_ids[j];
            wts[j] = pre_wts[j];
        }
        if (calib) {
            for (int j = 0; j < topk; j++) {
                route_freq[(size_t)li][(size_t)ids[j]]++;
            }
        }
    } else {
        route_one(li, x, dev, ids, wts);
    }

    // Cold-expert hybrid tier (PF_DS41_HYBRID=1).  Fill any free bank slots
    // first (so a short prompt/decode does not start with an empty bank), then
    // evaluate the remaining cold experts together on the CPU from the host
    // mmap while the GPU executes the hot experts.  Only the 20 KB result is
    // uploaded.  One batched cpu_moe_experts call handles all cold experts of
    // this layer/token, avoiding six per-layer pool wakeups.
    bool cold[16] = {};
    int cold_ids[16];
    float cold_w[16];
    int ncold = 0;
    if (hybrid_cold) {
        int free_slots = split_exp ? 0 : bank_free_count(li, dev);
        for (int j = 0; j < topk; j++) {
            const int card = split_exp ? expert_card(ids[j]) : dev;
            if (bank_peek(li, ids[j], card) >= 0) {
                continue;
            }
            if (free_slots > 0 && !split_exp) {
                free_slots--; // run_expert will fill this free slot
                continue;
            }
            cold[j] = true;
            cold_ids[ncold] = ids[j];
            cold_w[ncold] = wts[j];
            ncold++;
        }
        if (ncold > 0) {
            q.memcpy(hybrid_x.data(), x, (size_t)dim * sizeof(float)).wait();
        }
    }
    // One expert's three GEMVs + clamp, on `card`'s queue, into `out`.  The
    // types come from that card's bank for this layer (both cards hold the same
    // per-layer type facts; only the resident ids differ).
    auto run_expert = [&](int card, int ie, const float * xin, float * out) {
        devbuf & dv = DV(card);
        sycl::queue & dq = *dv.q;
        bank & B = bank_of(li, card);
        const int slot = bank_slot(li, ie, card);
        const void * gw = (const uint8_t *)B.g + (size_t)slot * B.pg;
        const void * uw = (const uint8_t *)B.u + (size_t)slot * B.pu;
        const void * dw = (const uint8_t *)B.d + (size_t)slot * B.pd;
        if (B.iq2_g) {
            ds41_iq2_gemv_launch(dq, gw, dim, ff, B.gt, 0, 0, xin, dv.g, 1, 0, 0, dv.tab);
        } else {
            gemv1(card, gw, B.gt, dim, ff, xin, dv.g);
        }
        if (B.iq2_u) {
            ds41_iq2_gemv_launch(dq, uw, dim, ff, B.ut, 0, 0, xin, dv.u, 1, 0, 0, dv.tab);
        } else {
            gemv1(card, uw, B.ut, dim, ff, xin, dv.u);
        }
        swiglu_clamp_launch(dq, dv.g, dv.u, dv.hh, ff, lim);
        if (B.iq2_d) {
            ds41_iq2_gemv_launch(dq, dw, ff, dim, B.dt, 0, 0, dv.hh, out, 1, 0, 0, dv.tab);
        } else {
            gemv1(card, dw, B.dt, ff, dim, dv.hh, out);
        }
    };

    auto cpu_cold_add = [&]() {
        if (ncold <= 0) {
            return;
        }
        std::fill(hybrid_y.begin(), hybrid_y.end(), 0.f);
        const moe_t & LM = m.layers[(size_t)li].moe;
        cpu_moe cm{};
        cm.gate_exps = {(const char *)LM.gate_exps.data, LM.gate_exps.type, LM.gate_exps.K, LM.gate_exps.N,
                        LM.gate_exps.plane_bytes};
        cm.up_exps = {(const char *)LM.up_exps.data, LM.up_exps.type, LM.up_exps.K, LM.up_exps.N,
                      LM.up_exps.plane_bytes};
        cm.down_exps = {(const char *)LM.down_exps.data, LM.down_exps.type, LM.down_exps.K, LM.down_exps.N,
                        LM.down_exps.plane_bytes};
        cm.n_expert = LM.gate_exps.E;
        cm.top_k = ncold;
        cm.n_ff_exp = LM.gate_exps.N;
        cm.n_embd = dim;
        cpu_moe_experts(cm, hybrid_x.data(), dim, 1, ncold, cold_ids, nullptr, hybrid_acc.data(), dim, true, lim);
        for (int r = 0; r < ncold; r++) {
            const float w = cold_w[r];
            const float * er = hybrid_acc.data() + (size_t)r * (size_t)dim;
            for (int i = 0; i < dim; i++) {
                hybrid_y[(size_t)i] += w * er[i];
            }
        }
        q.memcpy(t.cpu_y, hybrid_y.data(), (size_t)dim * sizeof(float));
    };
    if (!split_exp) {
        for (int j = 0; j < topk; j++) {
            if (cold[j]) {
                continue;
            }
            run_expert(dev, ids[j], x, t.acc);
            yadd_launch(q, y, t.acc, wts[j], dim);
        }
        cpu_cold_add();
        if (ncold > 0) {
            yadd_launch(q, y, t.cpu_y, 1.f, dim);
        }
    } else {
        const int peer = (dev + 1) % ndev;
        int own_j[16];
        int peer_j[16];
        int n_own = 0, n_peer = 0;
        for (int j = 0; j < topk; j++) {
            if (cold[j]) {
                continue;
            }
            if (expert_card(ids[j]) == dev) {
                own_j[n_own++] = j;
            } else {
                peer_j[n_peer++] = j;
            }
        }
        sycl::event peer_ev;
        if (n_peer > 0) {
            Q(peer).memcpy(DV(peer).px, xp_stage, (size_t)dim * sizeof(float));
            for (int k = 0; k < n_peer; k++) {
                const int j = peer_j[k];
                run_expert(peer, ids[j], DV(peer).px, DV(peer).pacc + (size_t)j * (size_t)dim);
            }
            // The whole top-k block comes back so the owner can replay the adds
            // in the original order; 120 KB per layer is noise next to the
            // expert planes.
            peer_ev = Q(peer).memcpy(pacc_host, DV(peer).pacc,
                                     (size_t)topk * (size_t)dim * sizeof(float));
        }
        for (int k = 0; k < n_own; k++) {
            const int j = own_j[k];
            run_expert(dev, ids[j], x, t.pacc + (size_t)j * (size_t)dim);
        }
        if (n_peer > 0) {
            // The owner's own GEMVs are already running; this waits only for
            // the peer's remainder, not for the owner's queue.
            peer_ev.wait();
            q.memcpy(t.premote, pacc_host, (size_t)topk * (size_t)dim * sizeof(float));
        }
        // Same expert dots and the same add sequence as the unsplit path, so
        // this is bit-identical to it.
        for (int j = 0; j < topk; j++) {
            if (cold[j]) {
                continue;
            }
            const float * acc = expert_card(ids[j]) == dev ? t.pacc + (size_t)j * (size_t)dim
                                                           : t.premote + (size_t)j * (size_t)dim;
            yadd_launch(q, y, acc, wts[j], dim);
        }
        cpu_cold_add();
        if (ncold > 0) {
            yadd_launch(q, y, t.cpu_y, 1.f, dim);
        }
    }

    if (!do_shared) {
        // The batched prefill computed the shared FFN for the whole chunk
        // already; keep the same add order (routed first, shared last).
        yadd_launch(q, y, shared_acc, 1.f, dim);
        return;
    }
    // shared expert (ungated add, same one-sided clamp family)
    const float slim = d.swiglu_clamp_shexp[li];
    gemv1(dev, wk(dev, L.ffn_gate.data), L.ffn_gate.type, L.ffn_gate.K, L.ffn_gate.N, x, t.g);
    gemv1(dev, wk(dev, L.ffn_up.data), L.ffn_up.type, L.ffn_up.K, L.ffn_up.N, x, t.u);
    swiglu_clamp_launch(q, t.g, t.u, t.sh, ffsh, slim);
    gemv1(dev, wk(dev, L.ffn_down.data), L.ffn_down.type, L.ffn_down.K, L.ffn_down.N, t.sh, t.acc);
    yadd_launch(q, y, t.acc, 1.f, dim);
}

void ds41_gpu_state::moe_batch_rows(int li, int dev, const float * x_rows, float * y_rows, int M,
                                     const int32_t * rids, const float * rwts, const float * shared_rows,
                                     float lim, bool slot_wave_wait) {
    if (M <= 1 || split_exp) {
        return;
    }
    devbuf & t = DV(dev);
    sycl::queue & q = *t.q;
    if (calib) {
        for (int i = 0; i < M * topk; i++) {
            route_freq[(size_t)li][(size_t)rids[i]]++;
        }
    }
    const int np = M * topk;
    std::vector<int> cnt, off, gtok, grank;
    ds41_aggregate_routes(rids, M, topk, E, cnt, off, gtok, grank);
    std::vector<float> gwt((size_t)np);
    for (int p = 0; p < np; p++) {
        gwt[(size_t)p] = rwts[(size_t)gtok[(size_t)p] * (size_t)topk + (size_t)grank[(size_t)p]];
    }
    // Cold-expert prefill hybrid (PF_DS41_HYBRID=1).  As in single-token moe(),
    // fill free bank slots first, but send the much larger prefill cold set to
    // the CPU from the host mmap instead of streaming every expert plane over
    // PCIe.  Over a merged macro group, cnt and the CPU split span all chunks
    // of the group so each cold expert task is one per layer for the whole
    // merged token set.  The CPU runs grouped multi-token experts while the GPU
    // computes the resident experts, then only the M*dim output is copied back.
    std::vector<int> cpu_e((size_t)E, 0);
    std::vector<int32_t> cpu_mask((size_t)E, -1);
    int ncpu = 0;
    if (hybrid_cold) {
        std::vector<uint8_t> resident((size_t)E, 0);
        for (int e = 0; e < E; e++) {
            resident[(size_t)e] = bank_peek(li, e, dev) >= 0 ? 1 : 0;
        }
        float ratio = 0.5f;
        if (const char * rs = si::env::str("PF_DS41_HYBRID_RATIO")) {
            ratio = (float)atof(rs);
        }
        const ds41_hybrid_split sp =
            ds41_split_hybrid_cold(cnt, resident, bank_free_count(li, dev), ratio);
        cpu_mask = sp.mask;
        for (int e = 0; e < E; e++) {
            if (cpu_mask[(size_t)e] == 0) {
                cpu_e[(size_t)e] = 1;
            }
        }
        ncpu = sp.cpu_pairs;
    }
    std::thread cpu_th;
    if (ncpu > 0) {
        hybrid_bx.resize((size_t)M * (size_t)dim);
        q.memcpy(hybrid_bx.data(), x_rows, (size_t)M * (size_t)dim * sizeof(float)).wait();
        hybrid_bacc.resize((size_t)np * (size_t)dim);
        const moe_t & LM = m.layers[(size_t)li].moe;
        cpu_moe cm{};
        cm.gate_exps = {(const char *)LM.gate_exps.data, LM.gate_exps.type, LM.gate_exps.K, LM.gate_exps.N,
                        LM.gate_exps.plane_bytes};
        cm.up_exps = {(const char *)LM.up_exps.data, LM.up_exps.type, LM.up_exps.K, LM.up_exps.N,
                      LM.up_exps.plane_bytes};
        cm.down_exps = {(const char *)LM.down_exps.data, LM.down_exps.type, LM.down_exps.K, LM.down_exps.N,
                        LM.down_exps.plane_bytes};
        cm.n_expert = LM.gate_exps.E;
        cm.top_k = topk;
        cm.n_ff_exp = LM.gate_exps.N;
        cm.n_embd = dim;
        cpu_th = std::thread([this, &cm, M, &rids, &cpu_mask, lim]() {
            cpu_moe_experts(cm, hybrid_bx.data(), dim, M, topk, rids, cpu_mask.data(), hybrid_bacc.data(), dim,
                            true, lim);
        });
    }
    // Async H2D slots are safe to reuse after the compute that read them has
    // drained.  Before this change the bank relied on host staging being slower
    // than the compute so a slot was never overwritten while still in use; a
    // merged macro group gives each expert many more token rows (longer compute)
    // and cold uploads can outpace the queue.  Wait for the compute queue once
    // per R new uploads (one full slot cycle), not per expert, so the copy/GPU
    // overlap stays intact while slot reuse is race-free.
    const int bank_r = std::max(1, bank_of(li, dev).R);
    int cold_since_wait = 0;
    for (int e = 0; e < E; e++) {
        const int g = cnt[(size_t)e];
        if (g <= 0 || (hybrid_cold && cpu_e[(size_t)e])) {
            continue;
        }
        if (slot_wave_wait && bank_peek(li, e, dev) < 0) {
            if (cold_since_wait >= bank_r) {
                q.wait();
                cold_since_wait = 0;
            }
            cold_since_wait++;
        }
        const int slot = bank_slot(li, e, dev);
        bank & B = bank_of(li, dev);
        const void * gw = (const uint8_t *)B.g + (size_t)slot * B.pg;
        const void * uw = (const uint8_t *)B.u + (size_t)slot * B.pu;
        const void * dw = (const uint8_t *)B.d + (size_t)slot * B.pd;
        for (int s = 0; s < g; s += 16) {
            const int rows = std::min(16, g - s);
            for (int r = 0; r < rows; r++) {
                const int tk = gtok[(size_t)off[(size_t)e] + (size_t)s + (size_t)r];
                q.memcpy(t.gbuf_x + (size_t)r * (size_t)dim, x_rows + (size_t)tk * (size_t)dim,
                         (size_t)dim * sizeof(float));
            }
            if (B.iq2_g) {
                ds41_iq2_gemv_launch(q, gw, dim, ff, B.gt, 0, 0, t.gbuf_x, t.gbuf_g, rows, dim, ff, t.tab);
            } else {
                gemv1_rows(dev, gw, B.gt, dim, ff, t.gbuf_x, dim, t.gbuf_g, ff, rows);
            }
            if (B.iq2_u) {
                ds41_iq2_gemv_launch(q, uw, dim, ff, B.ut, 0, 0, t.gbuf_x, t.gbuf_u, rows, dim, ff, t.tab);
            } else {
                gemv1_rows(dev, uw, B.ut, dim, ff, t.gbuf_x, dim, t.gbuf_u, ff, rows);
            }
            swiglu_clamp_launch(q, t.gbuf_g, t.gbuf_u, t.gbuf_h, rows * ff, lim);
            if (B.iq2_d) {
                ds41_iq2_gemv_launch(q, dw, ff, dim, B.dt, 0, 0, t.gbuf_h, t.gbuf_y, rows, ff, dim, t.tab);
            } else {
                gemv1_rows(dev, dw, B.dt, ff, dim, t.gbuf_h, ff, t.gbuf_y, dim, rows);
            }
            for (int r = 0; r < rows; r++) {
                const int tk = gtok[(size_t)off[(size_t)e] + (size_t)s + (size_t)r];
                const float w = gwt[(size_t)off[(size_t)e] + (size_t)s + (size_t)r];
                yadd_launch(q, y_rows + (size_t)tk * (size_t)dim, t.gbuf_y + (size_t)r * (size_t)dim, w, dim);
            }
        }
    }
    if (ncpu > 0) {
        cpu_th.join();
        hybrid_by.resize((size_t)M * (size_t)dim);
        std::fill(hybrid_by.begin(), hybrid_by.end(), 0.f);
        for (int tk = 0; tk < M; tk++) {
            float * out = hybrid_by.data() + (size_t)tk * (size_t)dim;
            for (int r = 0; r < topk; r++) {
                const int pr = tk * topk + r;
                const int e = rids[(size_t)pr];
                if (!cpu_e[(size_t)e]) {
                    continue;
                }
                const float w = rwts[(size_t)pr];
                const float * er = hybrid_bacc.data() + (size_t)pr * (size_t)dim;
                for (int i = 0; i < dim; i++) {
                    out[i] += w * er[i];
                }
            }
        }
        q.memcpy(t.hb_y, hybrid_by.data(), (size_t)M * (size_t)dim * sizeof(float));
        for (int tk = 0; tk < M; tk++) {
            yadd_launch(q, y_rows + (size_t)tk * (size_t)dim, t.hb_y + (size_t)tk * (size_t)dim, 1.f, dim);
        }
    }
    // Shared FFN is added last, matching moe(..., shared_acc) add order.
    for (int tk = 0; tk < M; tk++) {
        yadd_launch(q, y_rows + (size_t)tk * (size_t)dim, shared_rows + (size_t)tk * (size_t)dim, 1.f, dim);
    }
}

// ===========================================================================
// Cross-partition handoff + head
// ===========================================================================
void ds41_gpu_state::handoff(int from, int to) {
    if (from == to) {
        return;
    }
    const size_t hb = (size_t)hc * (size_t)dim * sizeof(float);
    const size_t pb = (size_t)hc * sizeof(float);
    Q(from).memcpy(hstage, DV(from).h, hb).wait();
    Q(from).memcpy(pstage, DV(from).pre_prev, pb).wait();
    Q(to).memcpy(DV(to).h, hstage, hb).wait();
    Q(to).memcpy(DV(to).pre_prev, pstage, pb).wait();
}

void ds41_gpu_state::handoff_chunk(int from, int to, int M) {
    if (from == to) {
        return;
    }
    const size_t hb = (size_t)M * (size_t)hc * (size_t)dim * sizeof(float);
    const size_t pb = (size_t)M * (size_t)hc * sizeof(float);
    Q(from).memcpy(hstage_chunk, cb[(size_t)from].h, hb).wait();
    Q(from).memcpy(pstage_chunk, cb[(size_t)from].pre, pb).wait();
    Q(to).memcpy(cb[(size_t)to].h, hstage_chunk, hb).wait();
    Q(to).memcpy(cb[(size_t)to].pre, pstage_chunk, pb).wait();
}

void ds41_gpu_state::handoff_merge(int from, int to, int M) {
    if (from == to || M <= 0) {
        return;
    }
    const size_t hrow_b = (size_t)hc * (size_t)dim;
    const int step = std::max(1, stage_rows);
    for (int off = 0; off < M; off += step) {
        const int n = std::min(step, M - off);
        Q(from).memcpy(hstage_chunk, mb[(size_t)from].h + (size_t)off * hrow_b,
                       (size_t)n * hrow_b * sizeof(float)).wait();
        Q(from).memcpy(pstage_chunk, mb[(size_t)from].pre + (size_t)off * (size_t)hc,
                       (size_t)n * (size_t)hc * sizeof(float)).wait();
        Q(to).memcpy(mb[(size_t)to].h + (size_t)off * hrow_b, hstage_chunk,
                     (size_t)n * hrow_b * sizeof(float)).wait();
        Q(to).memcpy(mb[(size_t)to].pre + (size_t)off * (size_t)hc, pstage_chunk,
                     (size_t)n * (size_t)hc * sizeof(float)).wait();
    }
}

void ds41_gpu_state::head(int dev) {
    head_rows(dev, DV(dev).h, DV(dev).pre_prev);
}

void ds41_gpu_state::head_rows(int dev, const float * h, const float * pre) {
    devbuf & t = DV(dev);
    sycl::queue & q = *t.q;
    ds41_hc_pre_launch(q, h, pre, t.mixx, hc, dim);
    rms(dev, t.mixx, m.output_norm, t.xn, dim);
    gemv1(dev, wk(dev, m.output.data), m.output.type, m.output.K, m.output.N, t.xn, t.logits);
}

// ===========================================================================
// Prompt prefix snapshot (exact prompt/extension reuse)
// ===========================================================================
static bool ds41_gpu_pc_enabled() {
    const char * e = si::env::str("PF_PREFIX_CACHE");
    return !(e && atoi(e) == 0);
}

bool ds41_gpu_state::pc_capture(const std::vector<int> & toks, const std::vector<float> & logits) {
    if (!ds41_gpu_pc_enabled() || pc_cap_bytes == 0 || toks.empty() || logits.empty()) {
        pc_drop();
        return false;
    }
    size_t bytes = 0;
    const size_t lwin = (size_t)W * (size_t)D * sizeof(float);
    const size_t lwp = (size_t)W * sizeof(int32_t);
    for (int li = 0; li < n_layer; li++) {
        bytes += lwin + lwp;
    }
    for (const src & S : sources) {
        const int rows = std::max(0, std::min(S.clen, (int)S.maxclen));
        bytes += (size_t)rows * (S.ckv_rb + S.ik_rb);
        bytes += (size_t)S.ratio * (size_t)D * sizeof(float) * 2;
    }
    if (dspark_on && dspark) {
        bytes += (size_t)dspark->n_layer * ((size_t)W * (size_t)D * sizeof(float) + (size_t)W * sizeof(int32_t));
    }
    bytes += logits.size() * sizeof(float);
    if (bytes > pc_cap_bytes) {
        pc_drop();
        return false;
    }
    // The prompt head's D2H logits copy is enqueued without a wait in
    // forward_chunk; drain it before snapshotting the host logits vector or a
    // warm restore would replay stale zeros as the prompt distribution.
    for (int i = 0; i < ndev; i++) {
        Q(i).wait();
    }
    pc_tokens = toks;
    pc_logits = logits;
    pc_layers.clear();
    pc_layers.resize((size_t)n_layer);
    for (int li = 0; li < n_layer; li++) {
        pc_layer_state & L = pc_layers[(size_t)li];
        L.win.resize((size_t)W * (size_t)D);
        L.winpos.resize((size_t)W);
        const int dev = dev_of_layer(li);
        Q(dev).memcpy(L.win.data(), win[(size_t)li], L.win.size() * sizeof(float));
        Q(dev).memcpy(L.winpos.data(), winpos[(size_t)li], L.winpos.size() * sizeof(int32_t));
        Q(dev).wait();
    }
    pc_srcs.clear();
    pc_srcs.resize(sources.size());
    for (size_t si = 0; si < sources.size(); si++) {
        const src & S = sources[si];
        pc_src_state & P = pc_srcs[si];
        const int rows = std::max(0, std::min(S.clen, (int)S.maxclen));
        P.clen = S.clen;
        P.ring_n = S.ring_n;
        P.ik_rows = S.ik_rows;
        P.ckv.resize((size_t)rows * S.ckv_rb);
        P.ik.resize((size_t)rows * S.ik_rb);
        P.rkv.resize((size_t)S.ratio * (size_t)D);
        P.rsc.resize((size_t)S.ratio * (size_t)D);
        if (rows > 0) {
            Q(S.dev).memcpy(P.ckv.data(), S.ckv, P.ckv.size());
            Q(S.dev).memcpy(P.ik.data(), S.ik, P.ik.size());
        }
        Q(S.dev).memcpy(P.rkv.data(), S.rkv, P.rkv.size() * sizeof(float));
        Q(S.dev).memcpy(P.rsc.data(), S.rsc, P.rsc.size() * sizeof(float));
        Q(S.dev).wait();
    }
    pc_dspark = false;
    pc_dring_kv.clear();
    pc_dring_pos.clear();
    if (dspark_on && dspark && dspark->ready) {
        ds41_dspark_gpu & G = *dspark;
        pc_dring_kv.resize((size_t)G.n_layer);
        pc_dring_pos.resize((size_t)G.n_layer);
        for (int il = 0; il < G.n_layer; il++) {
            const ds41_dspark_gpu::layer_dev & D = G.layer[(size_t)il];
            pc_dring_kv[(size_t)il].resize((size_t)G.W * (size_t)G.D);
            pc_dring_pos[(size_t)il].resize((size_t)G.W);
            Q(D.dev).memcpy(pc_dring_kv[(size_t)il].data(), D.ring_kv,
                            pc_dring_kv[(size_t)il].size() * sizeof(float));
            Q(D.dev).memcpy(pc_dring_pos[(size_t)il].data(), D.ring_pos,
                            pc_dring_pos[(size_t)il].size() * sizeof(int32_t));
            Q(D.dev).wait();
        }
        pc_dspark = true;
    }
    pc_pos = pos;
    std::memcpy(pc_hist, hist, sizeof(pc_hist));
    pc_hist_n = hist_n;
    pc_pad = pad;
    return true;
}

bool ds41_gpu_state::pc_restore(int & cached, std::vector<float> & logits) {
    if (!ds41_gpu_pc_enabled() || pc_tokens.empty() || pc_layers.size() != (size_t)n_layer || pc_srcs.size() != sources.size()) {
        return false;
    }
    reset_state();
    for (int li = 0; li < n_layer; li++) {
        const pc_layer_state & L = pc_layers[(size_t)li];
        if (L.win.size() != (size_t)W * (size_t)D || L.winpos.size() != (size_t)W) {
            pc_drop();
            return false;
        }
        const int dev = dev_of_layer(li);
        Q(dev).memcpy(win[(size_t)li], L.win.data(), L.win.size() * sizeof(float));
        Q(dev).memcpy(winpos[(size_t)li], L.winpos.data(), L.winpos.size() * sizeof(int32_t));
        Q(dev).wait();
    }
    for (size_t si = 0; si < sources.size(); si++) {
        src & S = sources[si];
        const pc_src_state & P = pc_srcs[si];
        if (P.clen < 0 || P.clen > (int)S.maxclen) {
            pc_drop();
            return false;
        }
        if (!P.ckv.empty()) {
            Q(S.dev).memcpy(S.ckv, P.ckv.data(), P.ckv.size());
        }
        if (!P.ik.empty()) {
            Q(S.dev).memcpy(S.ik, P.ik.data(), P.ik.size());
        }
        Q(S.dev).memcpy(S.rkv, P.rkv.data(), P.rkv.size() * sizeof(float));
        Q(S.dev).memcpy(S.rsc, P.rsc.data(), P.rsc.size() * sizeof(float));
        Q(S.dev).wait();
        S.clen = P.clen;
        S.ring_n = P.ring_n;
        S.ik_rows = P.ik_rows;
    }
    if (dspark_on && dspark && dspark->ready) {
        if (!pc_dspark || pc_dring_kv.size() != (size_t)dspark->n_layer ||
            pc_dring_pos.size() != (size_t)dspark->n_layer) {
            pc_drop();
            return false;
        }
        ds41_dspark_gpu & G = *dspark;
        for (int il = 0; il < G.n_layer; il++) {
            const ds41_dspark_gpu::layer_dev & D = G.layer[(size_t)il];
            if (pc_dring_kv[(size_t)il].size() != (size_t)G.W * (size_t)G.D ||
                pc_dring_pos[(size_t)il].size() != (size_t)G.W) {
                pc_drop();
                return false;
            }
            Q(D.dev).memcpy(D.ring_kv, pc_dring_kv[(size_t)il].data(),
                            pc_dring_kv[(size_t)il].size() * sizeof(float));
            Q(D.dev).memcpy(D.ring_pos, pc_dring_pos[(size_t)il].data(),
                            pc_dring_pos[(size_t)il].size() * sizeof(int32_t));
            Q(D.dev).wait();
        }
    }
    pos = pc_pos;
    std::memcpy(hist, pc_hist, sizeof(hist));
    hist_n = pc_hist_n;
    pad = pc_pad;
    cached = (int)pc_tokens.size();
    logits = pc_logits;
    return true;
}

// ===========================================================================
// One token
// ===========================================================================
void ds41_gpu_state::forward_token(int tok, bool want_logits, const mm_prompt * mm) {
    const auto t_start = std::chrono::steady_clock::now();
    const auto t_start0 = t_start; // phase split reference (PF_DS41_TIME=2)
    const bool is_img = mm && (size_t)pos < mm->img_row.size() && mm->img_row[(size_t)pos] >= 0;

    // mapped-token history (most recent first)
    int64_t mapped = tok;
    if (!ds41_model(m).engram_token_map.empty() && tok >= 0 && (size_t)tok < ds41_model(m).engram_token_map.size()) {
        mapped = ds41_model(m).engram_token_map[(size_t)tok];
    }
    for (int i = 7; i > 0; i--) {
        hist[i] = hist[i - 1];
    }
    hist[0] = mapped;
    if (hist_n < 8) {
        hist_n++;
    }

    // embedding on the host (one row) then expand to hc streams on dev 0
    const wt & te = m.tok_embd;
    if (is_img) {
        const int rr = mm->img_row[(size_t)pos];
        std::memcpy(h0.data(), mm->embd.data() + (size_t)rr * (size_t)dim, (size_t)dim * sizeof(float));
    } else {
        const size_t rb = ggml_row_bytes(te.type, (uint64_t)te.K);
        const char * base = (const char *)wp(0, te.data);
        dequantize_row(te.type, base + (size_t)tok * rb, h0.data(), dim);
    }
    int cur = 0;
    {
        devbuf & t = DV(0);
        t.q->memcpy(t.h, h0.data(), (size_t)dim * sizeof(float));
        q4_repeat_launch(*t.q, t.h, t.h, 1, dim, hc);
        const float init_pre[8] = {1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        t.q->memcpy(t.pre_prev, init_pre, (size_t)hc * sizeof(float)).wait();
    }

    for (int li = 0; li < n_layer; li++) {
        const int dev = dev_of_layer(li);
        if (dev != cur) {
            handoff(cur, dev);
            cur = dev;
        }
        const layer_t & L = m.layers[(size_t)li];
        devbuf & t = DV(dev);
        sycl::queue & q = *t.q;

        if (d.is_ple[li] && !is_img) {
            engram_apply(li, dev, t.h);
        }
        if (dspark_on && tap_capture && li >= 0 && li < 64 && tap_slot_of_layer[li] >= 0) {
            if (d.is_ple[li]) {
                throw std::runtime_error("[dspark] target tap layer must not be an Engram layer");
            }
            capture_taps_layer(li, dev, t.h, 1, pos);
        }
        // res = h
        q.memcpy(t.res, t.h, (size_t)hc * (size_t)dim * sizeof(float));

        ds41_hc_mixes_launch(q, t.h, (const float *)wp(dev, ds41_layer_of(L).hc_attn_fn.data),
                             (const float *)wp(dev, ds41_layer_of(L).hc_attn_scale),
                             (const float *)wp(dev, ds41_layer_of(L).hc_attn_base), t.mix_mixes, t.mix_partials,
                             t.a_pre, t.a_post, t.a_comb, hc, dim, d.hc_sinkhorn, d.hc_eps);
        ds41_hc_pre_launch(q, t.h, t.pre_prev, t.mixx, hc, dim);
        rms(dev, t.mixx, L.attn_norm, t.x, dim);
        if (dbg) {
            q.memcpy(sstage, t.x, (size_t)dim * sizeof(float)).wait();
            double ss = 0; for (int i=0;i<dim;i++) ss += (double)sstage[i]*sstage[i];
            si::logf("[ds41g]  L%d x rms %.6f\n", li, std::sqrt(ss/(double)dim));
        }
        if (!abl_noattn) {
            double a0 = 0;
            if (timing >= 2) {
                Q(dev).wait();
                a0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start0).count();
            }
            attention(li, dev, t.x, t.ob);
            if (timing >= 2) {
                Q(dev).wait();
                tm_prof.attn += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start0).count() - a0;
            }
        }
        if (dbg) {
            q.memcpy(sstage, t.ob, (size_t)dim * sizeof(float)).wait();
            double ss = 0; for (int i=0;i<dim;i++) ss += (double)sstage[i]*sstage[i];
            si::logf("[ds41g]  L%d attn out rms %.6f\n", li, std::sqrt(ss/(double)dim));
        }
        ds41_hc_post_launch(q, t.ob, t.res, t.a_post, t.a_comb, t.h, hc, dim);

        // res = h (post-attention)
        q.memcpy(t.res, t.h, (size_t)hc * (size_t)dim * sizeof(float));
        ds41_hc_mixes_launch(q, t.h, (const float *)wp(dev, ds41_layer_of(L).hc_ffn_fn.data),
                             (const float *)wp(dev, ds41_layer_of(L).hc_ffn_scale),
                             (const float *)wp(dev, ds41_layer_of(L).hc_ffn_base), t.mix_mixes, t.mix_partials,
                             t.f_pre, t.f_post, t.f_comb, hc, dim, d.hc_sinkhorn, d.hc_eps);
        ds41_hc_pre_launch(q, t.h, t.a_pre, t.mixx, hc, dim);
        rms(dev, t.mixx, L.post_attn_norm, t.x, dim);
        moe_vl = is_img;
        if (!abl_nomoe) {
            double m0 = 0;
            if (timing >= 2) {
                Q(dev).wait();
                m0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start0).count();
            }
            moe(li, dev, t.x, t.y);
            if (timing >= 2) {
                Q(dev).wait();
                tm_prof.moe += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start0).count() - m0;
            }
        }
        moe_vl = false;
        if (dbg) {
            q.memcpy(sstage, t.y, (size_t)dim * sizeof(float)).wait();
            double ss = 0; for (int i=0;i<dim;i++) ss += (double)sstage[i]*sstage[i];
            si::logf("[ds41g]  L%d moe out rms %.6f\n", li, std::sqrt(ss/(double)dim));
        }
        ds41_hc_post_launch(q, t.y, t.res, t.f_post, t.f_comb, t.h, hc, dim);
        q.memcpy(t.pre_prev, t.f_pre, (size_t)hc * sizeof(float));
        if (dbg) {
            q.memcpy(sstage, t.h, (size_t)dim * sizeof(float)).wait();
            double ss = 0;
            for (int i = 0; i < dim; i++) ss += (double)sstage[i] * sstage[i];
            si::logf("[ds41g] layer %2d rms(h[s0]) %.6f\n", li, std::sqrt(ss / (double)dim));
        }
    }
    if (tap_pending) {
        finish_taps(1, pos);
    }
    pos++;

    if (!want_logits) {
        if (timing) {
            Q(cur).wait();
            // Count prefill tokens too: before this the average only covered
            // the logits steps and a prompt-only run printed a bogus rate.
            const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
            tm.total += ms;
            tm.tok++;
            if (timing >= 2) {
                tm.attn = tm_prof.attn;
                tm.moe = tm_prof.moe;
            }
        }
        return;
    }
    if (cur != 0) {
        handoff(cur, 0);
    }
    if (!abl_nohead) {
        double h0ms = 0;
        if (timing >= 2) {
            Q(0).wait();
            h0ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
        }
        head(0);
        if (timing >= 2) {
            Q(0).wait();
            tm.head += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count() -
                       h0ms;
        }
    }
    devbuf & t = DV(0);
    Q(0).memcpy(logits_host.data(), t.logits, (size_t)hp.n_vocab * sizeof(float)).wait();
    if (timing) {
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
        tm.total += ms;
        tm.tok++;
        if (timing >= 2) {
            tm.attn = tm_prof.attn;
            tm.moe = tm_prof.moe;
        }
    }
}

// ===========================================================================
// Encoder/decoder prefill (PF_DS41_BATCH_PF, default 32)
// ===========================================================================
// Layer-major walk over a chunk of M tokens.  Only the dense linears are
// batched; everything with per-token state (the window/compressor/indexer/
// MLA, the routed experts, the device indexer's host top-k, Engram's 126 GiB
// cached gather) runs in a token loop inside the layer.  All M rows of the recurrent
// state and of the dense operands live in chunkbuf and are carried across
// layers; the small per-token elementwise scratch stays in devbuf and is
// reused by the loops (hence the a_*/f_*/mixes arrays).
void ds41_gpu_state::forward_range(const int * toks, int M, const mm_prompt * mm, int l0, int l1,
                                   int pos_base) {
    if (M <= 0 || l0 >= l1 || l0 < 0 || l1 > n_layer) {
        return;
    }
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    double t_prep = 0, t_attn = 0, t_mhc = 0, t_ffn = 0, t_moe = 0;
    clk::time_point t_all = clk::now();
    const int pos0 = pos_base >= 0 ? pos_base : pos;
    const bool embed = (l0 == 0);
    auto map_of = [&](int tok) {
        const auto & tab = ds41_model(m).engram_token_map;
        if (!tab.empty() && tok >= 0 && (size_t)tok < tab.size()) {
            return (int64_t)tab[(size_t)tok];
        }
        return (int64_t)tok;
    };
    // The history before this range is st.hist (most recent first); token tk
    // sees its own mapped token at hist[0] and earlier range tokens after it.
    int64_t before[8];
    std::memcpy(before, hist, sizeof(before));
    const int n_before = hist_n;
    std::vector<std::array<int64_t, 8>> hv(embed ? (size_t)M : 0);
    if (embed) {
        for (int tk = 0; tk < M; tk++) {
            for (int j = 0; j < 8; j++) {
                const int q = j - tk - 1;
                hv[(size_t)tk][(size_t)j] = (j <= tk) ? map_of(toks[tk - j])
                                                      : (q < n_before ? before[q] : (int64_t)pad);
            }
        }
    }
    if (embed && engram_cache_.ready()) {
        // Warm the Engram rows for every layer in this encoder chunk before the
        // per-token gathers.  On the io_uring+O_DIRECT path this is a batched
        // read that installs the rows into the RAM tier; on pread/mmap it is
        // the existing posix_fadvise(WILLNEED) hint.
        std::vector<int32_t> pf;
        for (int li = l0; li < l1; li++) {
            if (!d.is_ple[li]) {
                continue;
            }
            for (int tk = 0; tk < M; tk++) {
                int32_t rows[64];
                engram_rows(li, hv[(size_t)tk].data(), 8, rows);
                pf.insert(pf.end(), rows, rows + d.ple_n_heads);
            }
        }
        if (!pf.empty()) {
            engram_cache_.prefetch(pf.data(), (int)pf.size());
        }
    }
    auto set_hist = [&](int tk) {
        if (!embed) {
            return;
        }
        std::memcpy(hist, hv[(size_t)tk].data(), sizeof(hist));
        hist_n = std::min(8, pos0 + tk + 1);
    };
    std::vector<std::vector<uint8_t>> cand_rows((size_t)M);
    std::vector<int> cand_nb_rows((size_t)M, 0);
    std::vector<bool> has_cand_rows((size_t)M, false);
    std::vector<int> sel_k_rows((size_t)M, 0), sel_dev_rows((size_t)M, -1);
    if (!embed && have_dec_cand && (int)dec_cand.size() == M) {
        devbuf & td = DV(dev_of_layer(l0));
        for (int tk = 0; tk < M; tk++) {
            cand_nb_rows[(size_t)tk] = dec_cand_nb[(size_t)tk];
            has_cand_rows[(size_t)tk] = true;
            if (!dec_cand[(size_t)tk].empty()) {
                td.q->memcpy(td.cand_keep + (size_t)tk * (size_t)cand_max_blocks, dec_cand[(size_t)tk].data(),
                             dec_cand[(size_t)tk].size());
            }
        }
    }
    if (!embed && have_dec_sel && (int)dec_sel.size() == M) {
        devbuf & td = DV(dev_of_layer(l0));
        for (int tk = 0; tk < M; tk++) {
            sel_k_rows[(size_t)tk] = dec_sel_k[(size_t)tk];
            sel_dev_rows[(size_t)tk] = dec_sel_dev;
            if (!dec_sel[(size_t)tk].empty()) {
                td.q->memcpy(td.sel_rows + (size_t)tk * (size_t)idx_k, dec_sel[(size_t)tk].data(),
                             dec_sel[(size_t)tk].size() * sizeof(int32_t));
            }
        }
    }
    auto set_token_state = [&](int tk) {
        cand = cand_rows[(size_t)tk];
        cand_nb = cand_nb_rows[(size_t)tk];
        has_cand = has_cand_rows[(size_t)tk];
        sel_k = sel_k_rows[(size_t)tk];
        sel_dev = sel_dev_rows[(size_t)tk];
    };
    auto get_token_state = [&](int tk) {
        cand_rows[(size_t)tk] = cand;
        cand_nb_rows[(size_t)tk] = cand_nb;
        has_cand_rows[(size_t)tk] = has_cand;
        sel_k_rows[(size_t)tk] = sel_k;
        sel_dev_rows[(size_t)tk] = sel_dev;
    };
    auto is_img_at = [&](int tk) {
        return mm && (size_t)(pos0 + tk) < mm->img_row.size() && mm->img_row[(size_t)pos0 + (size_t)tk] >= 0;
    };

    if (embed) {
        // Prologue: embed each row on the host, expand it to hc streams on device.
        const int dev0 = dev_of_layer(0);
        devbuf & t = DV(dev0);
        chunkbuf & C = cb[(size_t)dev0];
        const wt & te = m.tok_embd;
        const size_t rb = ggml_row_bytes(te.type, (uint64_t)te.K);
        const char * base = (const char *)wp(0, te.data);
        const float init_pre[8] = {1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int tk = 0; tk < M; tk++) {
            set_hist(tk);
            float * dst = hstage_chunk + (size_t)tk * (size_t)dim;
            if (is_img_at(tk)) {
                const int rr = mm->img_row[(size_t)pos0 + (size_t)tk];
                std::memcpy(dst, mm->embd.data() + (size_t)rr * (size_t)dim, (size_t)dim * sizeof(float));
            } else {
                dequantize_row(te.type, base + (size_t)toks[tk] * rb, dst, dim);
            }
            float * hrow = C.h + (size_t)tk * (size_t)hc * (size_t)dim;
            t.q->memcpy(hrow, dst, (size_t)dim * sizeof(float));
            q4_repeat_launch(*t.q, hrow, hrow, 1, dim, hc);
            t.q->memcpy(C.pre + (size_t)tk * (size_t)hc, init_pre, (size_t)hc * sizeof(float));
        }
    }

    const int kparts = (int)ds41_hc_mix_partials(hc);
    int cur = dev_of_layer(l0);
    for (int li = l0; li < l1; li++) {
        clk::time_point t0 = clk::now();
        const int dev = dev_of_layer(li);
        if (dev != cur) {
            handoff_chunk(cur, dev, M);
            cur = dev;
        }
        const layer_t & L = m.layers[(size_t)li];
        const ds41_layer & DL = ds41_layer_of(L);
        devbuf & t = DV(dev);
        chunkbuf & C = cb[(size_t)dev];
        sycl::queue & q = *t.q;
        const bool comp = d.compress_ratio[li] > 0;
        const float * fc = comp ? t.fcomp : t.fwin;
        const size_t hrow_b = (size_t)hc * (size_t)dim;
        const size_t qb_b = (size_t)H * (size_t)D;
        const size_t og_b = (size_t)out_g * (size_t)out_rank;
        const size_t comb_b = (size_t)hc * (size_t)hc;

        if (dspark_on && tap_capture && li >= 0 && li < 64 && tap_slot_of_layer[li] >= 0) {
            if (d.is_ple[li]) {
                throw std::runtime_error("[dspark] target tap layer must not be an Engram layer");
            }
            capture_taps_layer(li, dev, C.h, M, pos0);
        }
        // ---- A: Engram + mHC attention pre-mix, one token at a time --------
        for (int tk = 0; tk < M; tk++) {
            set_hist(tk);
            const bool is_img = is_img_at(tk);
            float * hrow = C.h + (size_t)tk * hrow_b;
            if (d.is_ple[li] && !is_img) {
                if (!embed) {
                    throw std::runtime_error("ds41: an Engram layer must be in the encoder range");
                }
                engram_apply(li, dev, hrow);
            }
            q.memcpy(C.res + (size_t)tk * hrow_b, hrow, hrow_b * sizeof(float));
            ds41_hc_mixes_launch(q, hrow, (const float *)wp(dev, DL.hc_attn_fn.data),
                                 (const float *)wp(dev, DL.hc_attn_scale),
                                 (const float *)wp(dev, DL.hc_attn_base), C.mixes + (size_t)tk * (size_t)hc_mix,
                                 C.parts + (size_t)tk * (size_t)kparts, C.a_pre + (size_t)tk * (size_t)hc,
                                 C.a_post + (size_t)tk * (size_t)hc, C.a_comb + (size_t)tk * comb_b, hc, dim,
                                 d.hc_sinkhorn, d.hc_eps);
            ds41_hc_pre_launch(q, hrow, C.pre + (size_t)tk * (size_t)hc, t.mixx, hc, dim);
            rmsnorm_launch(q, t.mixx, (const float *)wp(dev, L.attn_norm), C.x + (size_t)tk * (size_t)dim, 1,
                           dim, hp.rms_eps);
        }

        if (pf_time) Q(dev).wait();
        t_prep += ms(t0, clk::now());
        clk::time_point t1 = clk::now();
        // ---- B: batched wq_a / q RMS / wq_b / wkv / kv RMS -----------------
        gemv1_rows(dev, wk(dev, DL.wq_a.data), DL.wq_a.type, DL.wq_a.K, DL.wq_a.N, C.x, dim, C.qr, q_lora, M);
        rmsnorm_launch(q, C.qr, (const float *)wp(dev, DL.q_a_norm), C.qr, M, q_lora, hp.rms_eps);
        gemv1_rows(dev, wk(dev, DL.wq_b.data), DL.wq_b.type, DL.wq_b.K, DL.wq_b.N, C.qr, q_lora, C.qb, (int)qb_b, M);
        gemv1_rows(dev, wk(dev, DL.wkv.data), DL.wkv.type, DL.wkv.K, DL.wkv.N, C.x, dim, C.kvrow, D, M);
        rmsnorm_launch(q, C.kvrow, (const float *)wp(dev, DL.kv_norm), C.kvrow, M, D, hp.rms_eps);

        // ---- C: RoPE / window / compressor / indexer / MLA, per token ------
        for (int tk = 0; tk < M; tk++) {
            pos = pos0 + tk;
            verify_row = tk;
            set_token_state(tk);
            float * qbrow = C.qb + (size_t)tk * qb_b;
            float * kvrow = C.kvrow + (size_t)tk * (size_t)D;
            ds41_rope_launch(q, qbrow, H, D, rot_off, n_rot, pos, 0, fc, false);
            ds41_rope_launch(q, kvrow, 1, D, rot_off, n_rot, pos, 0, fc, false);
            if (!noq) {
                fp8_round_launch(q, kvrow, D);
            }
            window_write_launch(q, kvrow, win[(size_t)li], winpos[(size_t)li], pos, W, D);
            int32_t * selslot = t.sel_rows + (size_t)tk * (size_t)idx_k;
            if (comp) {
                const int src = d.kv_src_of[li];
                if (src == li) {
                    push_kvsrc(li, dev, C.x + (size_t)tk * (size_t)dim);
                }
                if (li == d.topk_src_of[li]) {
                    index_select(li, dev, C.x + (size_t)tk * (size_t)dim, C.qr + (size_t)tk * (size_t)q_lora,
                                 selslot, false, tk);
                }
            }
            int nk = 0;
            if (comp && kv_slot_of[(size_t)li] >= 0) {
                nk = std::min(sel_k, (int)sources[(size_t)kv_slot_of[(size_t)li]].clen);
            }
            if (sel_dev != dev) {
                nk = 0;
            }
            if (nk > 0) {
                const src & SG = sources[(size_t)kv_slot_of[(size_t)li]];
                gather_rows_launch(q, SG.ckv, SG.ckv_rb, D, 16, selslot, nk, t.compact);
            }
            const int n_win = std::min(pos + 1, W);
            const int win_start = std::max(0, pos - W + 1);
            ds41_mla_attn_launch(q, qbrow, win[(size_t)li], winpos[(size_t)li], W, (nk > 0) ? t.compact : nullptr,
                                 nk, (const float *)wp(dev, DL.attn_sinks), H, D, pos, n_win, win_start,
                                 1.f / std::sqrt((float)D), fc, rot_off, n_rot, C.ob + (size_t)tk * qb_b);
            if (!noq) {
                fp8_round_launch(q, C.ob + (size_t)tk * qb_b, H * D);
            }
            get_token_state(tk);
        }

        if (pf_time) Q(dev).wait();
        t_attn += ms(t1, clk::now());
        clk::time_point t2 = clk::now();
        // ---- D: batched 8x wo_a groups + wo_b (overwrite ob with dim) ------
        const int gsz = H / out_g * D;
        const size_t row_b = ggml_row_bytes(DL.wo_a.type, (uint64_t)DL.wo_a.K);
        const char * wab = (const char *)wk(dev, DL.wo_a.data);
        for (int g = 0; g < out_g; g++) {
            gemv1_rows(dev, wab + (size_t)g * (size_t)out_rank * row_b, DL.wo_a.type, gsz, out_rank,
                       C.ob + (size_t)g * (size_t)gsz, (int)qb_b, C.og + (size_t)g * (size_t)out_rank, (int)og_b, M);
        }
        gemv1_rows(dev, wk(dev, DL.wo_b.data), DL.wo_b.type, DL.wo_b.K, DL.wo_b.N, C.og, (int)og_b, C.ob, (int)qb_b, M);

        if (pf_time) Q(dev).wait();
        t_attn += ms(t2, clk::now());
        clk::time_point t3 = clk::now();
        // ---- E: mHC attention post-mix, ffn pre-mix and norm, per token ---
        for (int tk = 0; tk < M; tk++) {
            float * hrow = C.h + (size_t)tk * hrow_b;
            ds41_hc_post_launch(q, C.ob + (size_t)tk * qb_b, C.res + (size_t)tk * hrow_b, C.a_post + (size_t)tk * (size_t)hc,
                                C.a_comb + (size_t)tk * comb_b, hrow, hc, dim);
            q.memcpy(C.res + (size_t)tk * hrow_b, hrow, hrow_b * sizeof(float));
            ds41_hc_mixes_launch(q, hrow, (const float *)wp(dev, DL.hc_ffn_fn.data),
                                 (const float *)wp(dev, DL.hc_ffn_scale),
                                 (const float *)wp(dev, DL.hc_ffn_base), C.mixes + (size_t)tk * (size_t)hc_mix,
                                 C.parts + (size_t)tk * (size_t)kparts, C.f_pre + (size_t)tk * (size_t)hc,
                                 C.f_post + (size_t)tk * (size_t)hc, C.f_comb + (size_t)tk * comb_b, hc, dim,
                                 d.hc_sinkhorn, d.hc_eps);
            ds41_hc_pre_launch(q, hrow, C.a_pre + (size_t)tk * (size_t)hc, t.mixx, hc, dim);
            rmsnorm_launch(q, t.mixx, (const float *)wp(dev, L.post_attn_norm), C.x + (size_t)tk * (size_t)dim, 1,
                           dim, hp.rms_eps);
        }

        if (pf_time) Q(dev).wait();
        t_mhc += ms(t3, clk::now());
        clk::time_point t4 = clk::now();
        // ---- F: batched shared FFN (routed experts stay per token) --------
        q.memset(C.y, 0, (size_t)M * (size_t)dim * sizeof(float));
        gemv1_rows(dev, wk(dev, L.ffn_gate.data), L.ffn_gate.type, L.ffn_gate.K, L.ffn_gate.N, C.x, dim, C.g, ff, M);
        gemv1_rows(dev, wk(dev, L.ffn_up.data), L.ffn_up.type, L.ffn_up.K, L.ffn_up.N, C.x, dim, C.u, ff, M);
        const float slim = d.swiglu_clamp_shexp[li];
        for (int tk = 0; tk < M; tk++) {
            swiglu_clamp_launch(q, C.g + (size_t)tk * (size_t)ff, C.u + (size_t)tk * (size_t)ff,
                                C.sh + (size_t)tk * (size_t)ffsh, ffsh, slim);
        }
        gemv1_rows(dev, wk(dev, L.ffn_down.data), L.ffn_down.type, L.ffn_down.K, L.ffn_down.N, C.sh, ffsh, C.sfn,
                   dim, M);

        if (pf_time) Q(dev).wait();
        t_ffn += ms(t4, clk::now());
        clk::time_point t5 = clk::now();
        // ---- G: router + routed experts + shared add + mHC ffn post-mix --
        bool any_vl = false;
        for (int tk = 0; tk < M; tk++) {
            any_vl = any_vl || is_img_at(tk);
        }
        if (!any_vl) {
            // One device router launch and one D2H of ids/wts per layer/chunk;
            // the old path copied 384 logits and sorted on the host per token.
            const float * bias = router_bias_p;
            if (bias) {
                q.memcpy(t.r_bias, bias, (size_t)E * sizeof(float));
            }
            ds41_router_launch(q, wk(dev, L.moe.gate_inp), L.moe.gate_inp_type, C.x, M, dim,
                               bias ? t.r_bias : nullptr, nullptr, 0, E, topk, d.expert_scale,
                               t.r_logits, t.r_ids, t.r_wts);
            q.memcpy(r_ids_host.data(), t.r_ids, (size_t)M * (size_t)topk * sizeof(int32_t));
            q.memcpy(r_wts_host.data(), t.r_wts, (size_t)M * (size_t)topk * sizeof(float));
            q.wait();
        }
        if (!any_vl && !split_exp && (M >= 64 || (verify_active && M >= 2))) {
            moe_batch_rows(li, dev, C.x, C.y, M, r_ids_host.data(), r_wts_host.data(), C.sfn, d.swiglu_clamp[li]);
            for (int tk = 0; tk < M; tk++) {
                float * hrow = C.h + (size_t)tk * hrow_b;
                ds41_hc_post_launch(q, C.y + (size_t)tk * (size_t)dim, C.res + (size_t)tk * hrow_b,
                                    C.f_post + (size_t)tk * (size_t)hc, C.f_comb + (size_t)tk * comb_b, hrow, hc, dim);
                q.memcpy(C.pre + (size_t)tk * (size_t)hc, C.f_pre + (size_t)tk * (size_t)hc,
                         (size_t)hc * sizeof(float));
            }
        } else {
            for (int tk = 0; tk < M; tk++) {
                moe_vl = is_img_at(tk);
                if (!any_vl) {
                    moe(li, dev, C.x + (size_t)tk * (size_t)dim, C.y + (size_t)tk * (size_t)dim,
                        /*do_shared=*/false, C.sfn + (size_t)tk * (size_t)dim,
                        &r_ids_host[(size_t)tk * (size_t)topk], &r_wts_host[(size_t)tk * (size_t)topk]);
                } else {
                    moe(li, dev, C.x + (size_t)tk * (size_t)dim, C.y + (size_t)tk * (size_t)dim,
                        /*do_shared=*/false, C.sfn + (size_t)tk * (size_t)dim);
                }
                moe_vl = false;
                float * hrow = C.h + (size_t)tk * hrow_b;
                ds41_hc_post_launch(q, C.y + (size_t)tk * (size_t)dim, C.res + (size_t)tk * hrow_b,
                                    C.f_post + (size_t)tk * (size_t)hc, C.f_comb + (size_t)tk * comb_b, hrow, hc, dim);
                q.memcpy(C.pre + (size_t)tk * (size_t)hc, C.f_pre + (size_t)tk * (size_t)hc,
                         (size_t)hc * sizeof(float));
            }
        }
        if (pf_time) Q(dev).wait();
        t_moe += ms(t5, clk::now());
    }
    if (pf_time) {
        si::logf("[ds41pf] M=%d layers=%d..%d total=%.0f ms (prep %.0f attn %.0f mhc %.0f ffn %.0f moe %.0f)\n",
                 M, l0, l1, ms(t_all, clk::now()), t_prep, t_attn, t_mhc, t_ffn, t_moe);
    }
    if (tap_pending) {
        finish_taps(M, pos0);
    }
    if (d.cand_src >= l0 && d.cand_src < l1) {
        range_cand_nb = std::move(cand_nb_rows);
        range_sel_k = sel_k_rows;
        range_cand.clear();
        range_sel.clear();
    }
    pos = pos0 + M;
}

// ===========================================================================
// Memory-bounded cross-chunk routing merge (PF_DS41_CHUNK_MERGE)
// ===========================================================================
// Encoder layers 0..prune_layer over a macro group of up to merge_rows prompt
// tokens.  The layers run in the same order as the chunk-major walk, and the
// per-token caches/state are updated in token order inside each layer, so the
// layer order, KV/compressed caches, candidate/selection state and prefix
// snapshot are identical to the serial path.  The difference is the working set:
// the per-token hidden state (h/pre) and the layer's MoE operands (x/sfn/y and
// ffn mixes) are carried across the whole macro group, while the transient
// projection/attention scratch stays in the batch_m chunk buffers.  Each layer
// therefore routes every row of the group once and calls moe_batch_rows once:
// a cold expert plane upload, bank slot fill or CPU hybrid task covers all
// token groups of the group instead of being repeated for every small chunk.
void ds41_gpu_state::forward_range_merged(const int * toks, int M, const mm_prompt * mm, int l0, int l1,
                                          int pos_base) {
    if (M <= 0 || l0 >= l1) {
        return;
    }
    if (l0 != 0 || mm != nullptr || M > merge_rows || merge_rows <= 0) {
        throw std::runtime_error("ds41 prefill merge: unsupported merged range");
    }
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    clk::time_point t_all = clk::now();
    double t_prep = 0, t_attn = 0, t_mhc = 0, t_ffn = 0, t_moe = 0;
    const int pos0 = pos_base >= 0 ? pos_base : pos;
    auto map_of = [&](int tok) {
        const auto & tab = ds41_model(m).engram_token_map;
        if (!tab.empty() && tok >= 0 && (size_t)tok < tab.size()) {
            return (int64_t)tab[(size_t)tok];
        }
        return (int64_t)tok;
    };
    int64_t before[8];
    std::memcpy(before, hist, sizeof(before));
    const int n_before = hist_n;
    std::vector<std::array<int64_t, 8>> hv((size_t)M);
    for (int tk = 0; tk < M; tk++) {
        for (int j = 0; j < 8; j++) {
            const int q = j - tk - 1;
            hv[(size_t)tk][(size_t)j] = (j <= tk) ? map_of(toks[tk - j])
                                                  : (q < n_before ? before[q] : (int64_t)pad);
        }
    }
    if (engram_cache_.ready()) {
        std::vector<int32_t> pf;
        for (int li = l0; li < l1; li++) {
            if (!d.is_ple[li]) {
                continue;
            }
            for (int tk = 0; tk < M; tk++) {
                int32_t rows[64];
                engram_rows(li, hv[(size_t)tk].data(), 8, rows);
                pf.insert(pf.end(), rows, rows + d.ple_n_heads);
            }
        }
        if (!pf.empty()) {
            engram_cache_.prefetch(pf.data(), (int)pf.size());
        }
    }
    auto set_hist = [&](int g) {
        std::memcpy(hist, hv[(size_t)g].data(), sizeof(hist));
        hist_n = std::min(8, pos0 + g + 1);
    };
    std::vector<std::vector<uint8_t>> cand_rows((size_t)M);
    std::vector<int> cand_nb_rows((size_t)M, 0);
    std::vector<bool> has_cand_rows((size_t)M, false);
    std::vector<int> sel_k_rows((size_t)M, 0), sel_dev_rows((size_t)M, -1);
    auto set_token_state = [&](int g) {
        cand = cand_rows[(size_t)g];
        cand_nb = cand_nb_rows[(size_t)g];
        has_cand = has_cand_rows[(size_t)g];
        sel_k = sel_k_rows[(size_t)g];
        sel_dev = sel_dev_rows[(size_t)g];
    };
    auto get_token_state = [&](int g) {
        cand_rows[(size_t)g] = cand;
        cand_nb_rows[(size_t)g] = cand_nb;
        has_cand_rows[(size_t)g] = has_cand;
        sel_k_rows[(size_t)g] = sel_k;
        sel_dev_rows[(size_t)g] = sel_dev;
    };

    const int dev0 = dev_of_layer(0);
    const size_t hrow_b = (size_t)hc * (size_t)dim;
    const size_t qb_b = (size_t)H * (size_t)D;
    const size_t og_b = (size_t)out_g * (size_t)out_rank;
    const size_t comb_b = (size_t)hc * (size_t)hc;
    const int sub = std::max(1, std::min(merge_subchunk > 0 ? merge_subchunk : batch_m, M));

    // Prologue: embed every token of the macro group into its device h/pre
    // slots on layer 0's card (same host dequantizer as the chunk prologue).
    {
        devbuf & t = DV(dev0);
        chunkbuf & C = cb[(size_t)dev0];
        mergebuf & MB = mb[(size_t)dev0];
        const wt & te = m.tok_embd;
        const size_t rb = ggml_row_bytes(te.type, (uint64_t)te.K);
        const char * base = (const char *)wp(0, te.data);
        const float init_pre[8] = {1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int so = 0; so < M; so += sub) {
            const int n = std::min(sub, M - so);
            for (int tk = 0; tk < n; tk++) {
                const int g = so + tk;
                set_hist(g);
                float * dst = hstage_chunk + (size_t)tk * (size_t)dim;
                dequantize_row(te.type, base + (size_t)toks[g] * rb, dst, dim);
                float * hwork = C.h + (size_t)tk * hrow_b;
                t.q->memcpy(hwork, dst, (size_t)dim * sizeof(float));
                q4_repeat_launch(*t.q, hwork, hwork, 1, dim, hc);
                t.q->memcpy(MB.h + (size_t)g * hrow_b, hwork, hrow_b * sizeof(float));
                t.q->memcpy(MB.pre + (size_t)g * (size_t)hc, init_pre, (size_t)hc * sizeof(float));
            }
        }
    }

    const int kparts = (int)ds41_hc_mix_partials(hc);
    int cur = dev_of_layer(l0);
    for (int li = l0; li < l1; li++) {
        const int dev = dev_of_layer(li);
        if (dev != cur) {
            handoff_merge(cur, dev, M);
            cur = dev;
        }
        const layer_t & L = m.layers[(size_t)li];
        const ds41_layer & DL = ds41_layer_of(L);
        devbuf & t = DV(dev);
        chunkbuf & C = cb[(size_t)dev];
        mergebuf & MB = mb[(size_t)dev];
        sycl::queue & q = *t.q;
        const bool comp = d.compress_ratio[li] > 0;
        const float * fc = comp ? t.fcomp : t.fwin;
        (void)qb_b;
        (void)og_b;

        // ---- Pass 1: A..F for each transient subchunk; layer-major MoE
        // operands land in MB.x/MB.sfn for every row of the macro group. ----
        for (int so = 0; so < M; so += sub) {
            const int n = std::min(sub, M - so);
            clk::time_point ts = clk::now();
            q.memcpy(C.h, MB.h + (size_t)so * hrow_b, (size_t)n * hrow_b * sizeof(float));
            q.memcpy(C.pre, MB.pre + (size_t)so * (size_t)hc, (size_t)n * (size_t)hc * sizeof(float));

            // A: Engram + mHC attention pre-mix and norm.
            for (int tk = 0; tk < n; tk++) {
                const int g = so + tk;
                set_hist(g);
                float * hrow = C.h + (size_t)tk * hrow_b;
                if (d.is_ple[li]) {
                    engram_apply(li, dev, hrow);
                }
                q.memcpy(C.res + (size_t)tk * hrow_b, hrow, hrow_b * sizeof(float));
                ds41_hc_mixes_launch(q, hrow, (const float *)wp(dev, DL.hc_attn_fn.data),
                                     (const float *)wp(dev, DL.hc_attn_scale),
                                     (const float *)wp(dev, DL.hc_attn_base),
                                     C.mixes + (size_t)tk * (size_t)hc_mix,
                                     C.parts + (size_t)tk * (size_t)kparts,
                                     C.a_pre + (size_t)tk * (size_t)hc,
                                     C.a_post + (size_t)tk * (size_t)hc,
                                     C.a_comb + (size_t)tk * comb_b, hc, dim, d.hc_sinkhorn, d.hc_eps);
                ds41_hc_pre_launch(q, hrow, C.pre + (size_t)tk * (size_t)hc, t.mixx, hc, dim);
                rmsnorm_launch(q, t.mixx, (const float *)wp(dev, L.attn_norm),
                               C.x + (size_t)tk * (size_t)dim, 1, dim, hp.rms_eps);
            }
            if (pf_time) {
                Q(dev).wait();
            }
            t_prep += ms(ts, clk::now());
            ts = clk::now();
            // B: batched dense projections for the subchunk.
            gemv1_rows(dev, wk(dev, DL.wq_a.data), DL.wq_a.type, DL.wq_a.K, DL.wq_a.N, C.x, dim, C.qr,
                       q_lora, n);
            rmsnorm_launch(q, C.qr, (const float *)wp(dev, DL.q_a_norm), C.qr, n, q_lora, hp.rms_eps);
            gemv1_rows(dev, wk(dev, DL.wq_b.data), DL.wq_b.type, DL.wq_b.K, DL.wq_b.N, C.qr, q_lora, C.qb,
                       (int)qb_b, n);
            gemv1_rows(dev, wk(dev, DL.wkv.data), DL.wkv.type, DL.wkv.K, DL.wkv.N, C.x, dim, C.kvrow, D, n);
            rmsnorm_launch(q, C.kvrow, (const float *)wp(dev, DL.kv_norm), C.kvrow, n, D, hp.rms_eps);

            // C: RoPE / window / compressor / indexer / MLA, per token.
            for (int tk = 0; tk < n; tk++) {
                const int g = so + tk;
                pos = pos0 + g;
                set_token_state(g);
                float * qbrow = C.qb + (size_t)tk * qb_b;
                float * kvrow = C.kvrow + (size_t)tk * (size_t)D;
                ds41_rope_launch(q, qbrow, H, D, rot_off, n_rot, pos, 0, fc, false);
                ds41_rope_launch(q, kvrow, 1, D, rot_off, n_rot, pos, 0, fc, false);
                if (!noq) {
                    fp8_round_launch(q, kvrow, D);
                }
                window_write_launch(q, kvrow, win[(size_t)li], winpos[(size_t)li], pos, W, D);
                int32_t * selslot = t.sel_rows + (size_t)g * (size_t)idx_k;
                if (comp) {
                    const int src = d.kv_src_of[li];
                    if (src == li) {
                        push_kvsrc(li, dev, C.x + (size_t)tk * (size_t)dim);
                    }
                    if (li == d.topk_src_of[li]) {
                        index_select(li, dev, C.x + (size_t)tk * (size_t)dim,
                                     C.qr + (size_t)tk * (size_t)q_lora, selslot, false, g);
                    }
                }
                int nk = 0;
                if (comp && kv_slot_of[(size_t)li] >= 0) {
                    nk = std::min(sel_k, (int)sources[(size_t)kv_slot_of[(size_t)li]].clen);
                }
                if (sel_dev != dev) {
                    nk = 0;
                }
                if (nk > 0) {
                    const src & SG = sources[(size_t)kv_slot_of[(size_t)li]];
                    gather_rows_launch(q, SG.ckv, SG.ckv_rb, D, 16, selslot, nk, t.compact);
                }
                const int n_win = std::min(pos + 1, W);
                const int win_start = std::max(0, pos - W + 1);
                ds41_mla_attn_launch(q, qbrow, win[(size_t)li], winpos[(size_t)li], W,
                                     (nk > 0) ? t.compact : nullptr, nk,
                                     (const float *)wp(dev, DL.attn_sinks), H, D, pos, n_win, win_start,
                                     1.f / std::sqrt((float)D), fc, rot_off, n_rot,
                                     C.ob + (size_t)tk * qb_b);
                if (!noq) {
                    fp8_round_launch(q, C.ob + (size_t)tk * qb_b, H * D);
                }
                get_token_state(g);
            }
            if (pf_time) {
                Q(dev).wait();
            }
            t_attn += ms(ts, clk::now());
            ts = clk::now();
            // D: batched 8x wo_a groups + wo_b.
            const int gsz = H / out_g * D;
            const size_t row_b = ggml_row_bytes(DL.wo_a.type, (uint64_t)DL.wo_a.K);
            const char * wab = (const char *)wk(dev, DL.wo_a.data);
            for (int g = 0; g < out_g; g++) {
                gemv1_rows(dev, wab + (size_t)g * (size_t)out_rank * row_b, DL.wo_a.type, gsz, out_rank,
                           C.ob + (size_t)g * (size_t)gsz, (int)qb_b, C.og + (size_t)g * (size_t)out_rank,
                           (int)og_b, n);
            }
            gemv1_rows(dev, wk(dev, DL.wo_b.data), DL.wo_b.type, DL.wo_b.K, DL.wo_b.N, C.og, (int)og_b,
                       C.ob, (int)qb_b, n);
            if (pf_time) {
                Q(dev).wait();
            }
            t_attn += ms(ts, clk::now());
            ts = clk::now();
            // E: mHC attention post-mix, ffn pre-mix/norm; outputs go directly
            // to the macro MoE operands and per-token ffn mixes.
            for (int tk = 0; tk < n; tk++) {
                const int g = so + tk;
                float * hrow = C.h + (size_t)tk * hrow_b;
                ds41_hc_post_launch(q, C.ob + (size_t)tk * qb_b, C.res + (size_t)tk * hrow_b,
                                    C.a_post + (size_t)tk * (size_t)hc, C.a_comb + (size_t)tk * comb_b,
                                    hrow, hc, dim);
                ds41_hc_mixes_launch(q, hrow, (const float *)wp(dev, DL.hc_ffn_fn.data),
                                     (const float *)wp(dev, DL.hc_ffn_scale),
                                     (const float *)wp(dev, DL.hc_ffn_base),
                                     C.mixes + (size_t)tk * (size_t)hc_mix,
                                     C.parts + (size_t)tk * (size_t)kparts,
                                     MB.pre + (size_t)g * (size_t)hc,
                                     MB.f_post + (size_t)g * (size_t)hc,
                                     MB.f_comb + (size_t)g * comb_b, hc, dim, d.hc_sinkhorn, d.hc_eps);
                ds41_hc_pre_launch(q, hrow, C.a_pre + (size_t)tk * (size_t)hc, t.mixx, hc, dim);
                rmsnorm_launch(q, t.mixx, (const float *)wp(dev, L.post_attn_norm),
                               MB.x + (size_t)g * (size_t)dim, 1, dim, hp.rms_eps);
            }
            // E's hrow is the attention-post hidden state needed by the later
            // ffn post-mix; keep it in MB.h (the old layer input is no longer
            // needed once A has consumed it for every token of the subchunk).
            q.memcpy(MB.h + (size_t)so * hrow_b, C.h, (size_t)n * hrow_b * sizeof(float));
            if (pf_time) {
                Q(dev).wait();
            }
            t_mhc += ms(ts, clk::now());
            ts = clk::now();
            // F: shared FFN over the subchunk rows (routed MoE stays layer-major).
            const float slim = d.swiglu_clamp_shexp[li];
            gemv1_rows(dev, wk(dev, L.ffn_gate.data), L.ffn_gate.type, L.ffn_gate.K, L.ffn_gate.N,
                       MB.x + (size_t)so * (size_t)dim, dim, C.g, ff, n);
            gemv1_rows(dev, wk(dev, L.ffn_up.data), L.ffn_up.type, L.ffn_up.K, L.ffn_up.N,
                       MB.x + (size_t)so * (size_t)dim, dim, C.u, ff, n);
            for (int tk = 0; tk < n; tk++) {
                swiglu_clamp_launch(q, C.g + (size_t)tk * (size_t)ff, C.u + (size_t)tk * (size_t)ff,
                                    C.sh + (size_t)tk * (size_t)ffsh, ffsh, slim);
            }
            gemv1_rows(dev, wk(dev, L.ffn_down.data), L.ffn_down.type, L.ffn_down.K, L.ffn_down.N,
                       C.sh, ffsh, MB.sfn + (size_t)so * (size_t)dim, dim, n);
            if (pf_time) {
                Q(dev).wait();
            }
            t_ffn += ms(ts, clk::now());
        }

        // ---- Pass 2: one router + one routed-expert pass for the whole macro
        // group (per layer).  Every cold expert plane/CPU task now covers all
        // token groups of the group instead of one small chunk. ----
        clk::time_point t5 = clk::now();
        q.memset(MB.y, 0, (size_t)M * (size_t)dim * sizeof(float));
        if (router_bias_p) {
            q.memcpy(t.r_bias, router_bias_p, (size_t)E * sizeof(float));
        }
        ds41_router_launch(q, wk(dev, L.moe.gate_inp), L.moe.gate_inp_type, MB.x, M, dim,
                           router_bias_p ? t.r_bias : nullptr, nullptr, 0, E, topk, d.expert_scale,
                           t.r_logits, t.r_ids, t.r_wts);
        q.memcpy(r_ids_host.data(), t.r_ids, (size_t)M * (size_t)topk * sizeof(int32_t));
        q.memcpy(r_wts_host.data(), t.r_wts, (size_t)M * (size_t)topk * sizeof(float));
        q.wait();
        if (M == 1) {
            moe(li, dev, MB.x, MB.y, /*do_shared=*/false, MB.sfn, r_ids_host.data(), r_wts_host.data());
        } else {
            moe_batch_rows(li, dev, MB.x, MB.y, M, r_ids_host.data(), r_wts_host.data(), MB.sfn,
                           d.swiglu_clamp[li], /*slot_wave_wait=*/true);
        }

        // ---- Pass 3: ffn post-mix for each subchunk; writes h for the next
        // layer back into MB.h.  MB.pre already holds f_pre from E. ----
        for (int so = 0; so < M; so += sub) {
            const int n = std::min(sub, M - so);
            for (int tk = 0; tk < n; tk++) {
                const int g = so + tk;
                float * hrow = C.h + (size_t)tk * hrow_b;
                ds41_hc_post_launch(q, MB.y + (size_t)g * (size_t)dim,
                                    MB.h + (size_t)g * hrow_b, MB.f_post + (size_t)g * (size_t)hc,
                                    MB.f_comb + (size_t)g * comb_b, hrow, hc, dim);
            }
            q.memcpy(MB.h + (size_t)so * hrow_b, C.h, (size_t)n * hrow_b * sizeof(float));
        }
        if (pf_time) {
            Q(dev).wait();
        }
        t_moe += ms(t5, clk::now());
    }
    if (pf_time) {
        si::logf("[ds41pf] merge M=%d layers=%d..%d total=%.0f ms (prep %.0f attn %.0f mhc %.0f ffn %.0f moe %.0f)\n",
                 M, l0, l1, ms(t_all, clk::now()), t_prep, t_attn, t_mhc, t_ffn, t_moe);
    }
    if (d.cand_src >= l0 && d.cand_src < l1) {
        range_cand_nb = std::move(cand_nb_rows);
        range_sel_k = sel_k_rows;
        range_cand.clear();
        range_sel.clear();
    }
    pos = pos0 + M;
}

// Prompt prefill.  The encoder half (layers 0..last KV owner) runs over every
// prompt chunk; only the trailing sliding-window of hidden states is retained
// for the decoder half (layers above the last owner).  This is the architecture
// difference the old per-token path missed: prefill weights/compute for layers
// 21..39 are O(window), not O(prompt), and the same split removes their five
// DSA index sources from the O(N^2) prompt indexer.  Decode still runs the whole
// stack in forward_token().
void ds41_gpu_state::forward_chunk(const int * toks, int M, const mm_prompt * mm) {
    if (batch_m <= 0 || M <= 0) {
        return;
    }
    const ds41_prefill_plan plan = ds41_make_prefill_plan(hp, d, mm == nullptr);
    const int chunk = batch_m;
    const size_t hrow_b = (size_t)hc * (size_t)dim;

    if (!plan.enabled) {
        cand_min_pos = -1;
        int p = 0;
        int last_n = 0;
        while (p < M) {
            const int n = std::min(chunk, M - p);
            forward_range(toks + p, n, mm, 0, n_layer, pos);
            p += n;
            last_n = n;
        }
        int last_dev = dev_of_layer(n_layer - 1);
        if (last_dev != 0) {
            handoff_chunk(last_dev, 0, last_n);
        }
        if (!abl_nohead) {
            head_rows(0, cb[0].h + (size_t)(last_n - 1) * hrow_b,
                      cb[0].pre + (size_t)(last_n - 1) * (size_t)hc);
        }
        DV(0).q->memcpy(logits_host.data(), DV(0).logits, (size_t)hp.n_vocab * sizeof(float)).wait();
        return;
    }

    const int keep = plan.keep_rows;
    cand_min_pos = std::max(0, M - keep);
    std::vector<float> tail_h((size_t)keep * hrow_b, 0.f);
    std::vector<float> tail_pre((size_t)keep * (size_t)hc, 0.f);
    std::vector<std::vector<uint8_t>> tail_cand;
    std::vector<int> tail_cand_nb;
    std::vector<std::vector<int32_t>> tail_sel;
    std::vector<int> tail_sel_k;
    int tail_n = 0;
    const int enc_dev = dev_of_layer(plan.prune_layer);
    const int keep_start = std::max(0, M - keep);
    auto append_tail = [&](int n, int j0, const float * hsrc, const float * presrc) {
        const int take = n - j0;
        devbuf & ED = DV(enc_dev);
        Q(enc_dev).memcpy(tail_h.data() + (size_t)tail_n * hrow_b,
                          hsrc + (size_t)j0 * hrow_b, (size_t)take * hrow_b * sizeof(float));
        Q(enc_dev).memcpy(tail_pre.data() + (size_t)tail_n * (size_t)hc,
                          presrc + (size_t)j0 * (size_t)hc, (size_t)take * (size_t)hc * sizeof(float));
        for (int j = j0; j < n; j++) {
            const int nb = range_cand_nb[(size_t)j];
            std::vector<uint8_t> kb((size_t)std::max(0, nb));
            if (nb > 0) {
                Q(enc_dev).memcpy(kb.data(), ED.cand_keep + (size_t)j * (size_t)cand_max_blocks,
                                  (size_t)nb);
                Q(enc_dev).wait();
            }
            tail_cand.push_back(std::move(kb));
            tail_cand_nb.push_back(nb);
            const int k = range_sel_k[(size_t)j];
            std::vector<int32_t> si((size_t)std::max(0, k));
            if (k > 0) {
                Q(enc_dev).memcpy(si.data(), ED.sel_rows + (size_t)j * (size_t)idx_k,
                                  (size_t)k * sizeof(int32_t));
                Q(enc_dev).wait();
            }
            tail_sel.push_back(std::move(si));
            tail_sel_k.push_back(k);
        }
        Q(enc_dev).wait();
        tail_n += take;
    };
    const bool merge_on = chunk > 0 && stage_rows > 0 && merge_subchunk > 0
                          && ds41_merge_eligible(plan.enabled, mm != nullptr, split_exp,
                                                 d.cand_src == plan.prune_layer, M, chunk, merge_rows)
                          && merge_rows > 0 && !mb.empty() && mb[(size_t)enc_dev].h != nullptr;
    int p = 0;
    while (p < M) {
        if (merge_on) {
            const int n = std::min(merge_rows, M - p);
            forward_range_merged(toks + p, n, mm, 0, plan.prune_layer + 1, pos);
            const int j0 = std::max(0, keep_start - p);
            if (j0 < n) {
                append_tail(n, j0, mb[(size_t)enc_dev].h, mb[(size_t)enc_dev].pre);
            }
            range_cand_nb.clear();
            range_sel_k.clear();
            p += n;
        } else {
            const int n = std::min(chunk, M - p);
            forward_range(toks + p, n, mm, 0, plan.prune_layer + 1, pos);
            const int j0 = std::max(0, keep_start - p);
            if (j0 < n) {
                append_tail(n, j0, cb[(size_t)enc_dev].h, cb[(size_t)enc_dev].pre);
            }
            range_cand_nb.clear();
            range_sel_k.clear();
            p += n;
        }
    }
    if (tail_n != std::min(M, keep)) {
        throw std::runtime_error("ds41 prefill: tail window size mismatch");
    }

    // `pos` is now the end of the prompt.  Run the decoder half on the trailing
    // window with the true positions so RoPE and the compressed-index visibility
    // stay aligned with the full forward.  Older raw-window entries are absent
    // (masked by win_pos), exactly like llama.cpp's sliced ubatch.
    const int prompt_end = pos;
    const int tail_pos0 = prompt_end - tail_n;
    const int first_dec = plan.prune_layer + 1;
    const int dec_dev = dev_of_layer(first_dec);
    chunkbuf & CT = cb[(size_t)dec_dev];
    Q(dec_dev).memcpy(CT.h, tail_h.data(), (size_t)tail_n * hrow_b * sizeof(float));
    Q(dec_dev).memcpy(CT.pre, tail_pre.data(), (size_t)tail_n * (size_t)hc * sizeof(float));
    Q(dec_dev).wait();
    dec_cand = std::move(tail_cand);
    dec_cand_nb = std::move(tail_cand_nb);
    have_dec_cand = (int)dec_cand.size() == tail_n;
    dec_sel = std::move(tail_sel);
    dec_sel_k = std::move(tail_sel_k);
    have_dec_sel = (int)dec_sel.size() == tail_n;
    dec_sel_dev = dev_of_layer(plan.prune_layer);
    forward_range(toks + (M - tail_n), tail_n, mm, first_dec, n_layer, tail_pos0);
    cand_min_pos = -1;
    have_dec_cand = false;
    dec_cand.clear();
    dec_cand_nb.clear();
    have_dec_sel = false;
    dec_sel.clear();
    dec_sel_k.clear();
    dec_sel_dev = -1;

    int last_dev = dev_of_layer(n_layer - 1);
    if (last_dev != 0) {
        handoff_chunk(last_dev, 0, tail_n);
    }
    if (!abl_nohead) {
        head_rows(0, cb[0].h + (size_t)(tail_n - 1) * hrow_b,
                  cb[0].pre + (size_t)(tail_n - 1) * (size_t)hc);
    }
    DV(0).q->memcpy(logits_host.data(), DV(0).logits, (size_t)hp.n_vocab * sizeof(float)).wait();
}

} // namespace si

// ===========================================================================
// Public entry points
// ===========================================================================
namespace si {

ds41_gpu_state * ds41_gpu_create(engine & e) {
    try {
        return new ds41_gpu_state(e);
    } catch (const std::exception & ex) {
        if (e.ds41x_.dspark_requested) {
            // An explicit DSpark sidecar request must not silently degrade to a
            // host forward that ignores the drafter.
            throw;
        }
        si::logf("[ds41] GPU forward unavailable: %s (falling back to the host forward)\n", ex.what());
        return nullptr;
    }
}

void ds41_gpu_destroy(ds41_gpu_state * st) { delete st; }

std::vector<int> ds41_gpu_generate(model & m, tokenizer & tk, const std::vector<int> & prompt, const mm_prompt * mm,
                                   const gen_params & gp, const std::function<bool(int)> & cb,
                                   std::vector<float> * first_logits, size_t * cached_tokens,
                                   ds41_gpu_state & st) {
    if (cached_tokens) {
        *cached_tokens = 0;
    }
    const auto t_call0 = std::chrono::steady_clock::now();
    const bool dp_stats = si::env::i32("PF_DS41_DSPARK_STATS", 0) != 0;
    std::vector<int> ids = prompt;
    std::vector<int> gen;
    sampler_state ss;
    ss.seed(gp.seed ? gp.seed : std::random_device{}());
    st.logits_host.assign((size_t)m.hp.n_vocab, 0.f);

    int cached = 0;
    bool restored = false;
    if (!mm && ds41_gpu_pc_enabled() && !st.pc_tokens.empty() && ids.size() >= st.pc_tokens.size()
        && std::equal(st.pc_tokens.begin(), st.pc_tokens.end(), ids.begin())) {
        std::vector<float> cached_logits;
        if (st.pc_restore(cached, cached_logits)) {
            restored = true;
            st.logits_host = cached_logits;
        }
    }
    if (!restored) {
        st.reset_state();
        cached = 0;
    }
    if (cached_tokens) {
        *cached_tokens = (size_t)cached;
    }

    const bool dspark_prompt = st.dspark_on && st.dspark && st.dspark->ready && !mm;
    const bool exact_hit = restored && (size_t)cached == ids.size();
    st.tap_capture = dspark_prompt && !exact_hit;
    st.calib = true;
    if (exact_hit) {
        // exact prompt hit: logits_host and the drafter's main-KV rings were
        // restored together by pc_restore.
    } else if (st.batch_m > 0 && ids.size() - (size_t)cached > 1) {
        st.forward_chunk(ids.data() + cached, (int)(ids.size() - (size_t)cached), mm);
    } else {
        for (size_t i = (size_t)cached; i < ids.size(); i++) {
            st.forward_token(ids[i], i + 1 == ids.size(), mm);
        }
    }
    st.tap_capture = false;
    if (dspark_prompt && !exact_hit) {
        // Seed the drafter's main-KV rings for the newly committed prompt tail
        // (only the trailing sliding window is ever visible to a draft block).
        const int prompt_end = (int)ids.size();
        const int seed_start = std::max((int)cached, prompt_end - st.dspark->W);
        st.seed_draft_range(seed_start, prompt_end);
    }
    if (!mm) {
        st.pc_capture(ids, st.logits_host);
    }
    if (si::env::i32("PF_DS41_CAL", 0) != 0) {
        st.calibrate();
    }
    st.calib = false;
    const auto t_after_prefill = std::chrono::steady_clock::now();
    if (first_logits) {
        *first_logits = st.logits_host;
    }
    // PF_DUMP_DEC_LOGITS=<prefix>: the same per-step logit dump the generic
    // decode loop writes (prefix.<step>.bin, step 0 = the prompt).  It is what
    // separates "the store moved a near-tie" from "the store is wrong".
    const char * dbg_lg = si::env::str("PF_DUMP_DEC_LOGITS");
    auto dump_logits = [&](int step) {
        if (!dbg_lg) {
            return;
        }
        char path[1024];
        snprintf(path, sizeof(path), "%s.%d.bin", dbg_lg, step);
        FILE * f = fopen(path, "wb");
        if (f) {
            fwrite(st.logits_host.data(), sizeof(float), st.logits_host.size(), f);
            fclose(f);
        }
    };
    const float * logits = st.logits_host.data();
    dump_logits(0);
    const bool spec_on = dspark_prompt && gp.speculative_greedy() && gp.max_tokens > 0 && !st.logits_host.empty();
    if (spec_on) {
        const int V = (int)st.logits_host.size();
        auto eos_at = [&](int t) { return !gp.ignore_eos && (t == tk.eos_id || t == 1); };
        if (st.e.spec_margin_on_) {
            st.e.note_margin_of(logits, V);
        }
        int anchor = sample_token(logits, V, gp, ids, ss);
        if (!eos_at(anchor)) {
            gen.push_back(anchor);
            bool stop = (cb && !cb(anchor));
            if (!stop) {
                ids.push_back(anchor);
            }
            int pending_pos = st.pos;
            uint64_t rounds = 0, offered = 0, accepted = 0;
            const bool stats_on = dp_stats;
            const auto tstat0 = std::chrono::steady_clock::now();
            double ms_draft = 0.0, ms_verify = 0.0, ms_seed = 0.0;
            const float pmin = si::env::f32("PF_DS41_DSPARK_PMIN", 0.f);
            while (!stop && (int)gen.size() < gp.max_tokens && pending_pos + 1 < st.max_seq) {
                const auto td0 = std::chrono::steady_clock::now();
                std::vector<float> conf;
                std::vector<int> cand = st.draft_block(anchor, pending_pos, &conf);
                if (stats_on) {
                    ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                }
                if ((int)cand.size() > st.dspark_nmax) {
                    cand.resize((size_t)st.dspark_nmax);
                }
                const int room = st.max_seq - pending_pos - 1;
                if (room <= 0) {
                    break;
                }
                if ((int)cand.size() > room) {
                    cand.resize((size_t)room);
                }
                if (pmin > 0.f && conf.size() >= cand.size()) {
                    int nkeep = 0;
                    while (nkeep < (int)cand.size() && conf[(size_t)nkeep] >= pmin) {
                        nkeep++;
                    }
                    cand.resize((size_t)nkeep);
                }
                if (cand.empty()) {
                    // No draft (confidence cut or cap): one plain target step.
                    st.forward_token(anchor, true, nullptr);
                    if (st.e.spec_margin_on_) {
                        st.e.note_margin_of(st.logits_host.data(), V);
                    }
                    int next = sample_token(st.logits_host.data(), V, gp, ids, ss);
                    if (eos_at(next)) {
                        stop = true;
                        break;
                    }
                    gen.push_back(next);
                    if ((int)gen.size() >= gp.max_tokens || (cb && !cb(next))) {
                        stop = true;
                        break;
                    }
                    ids.push_back(next);
                    anchor = next;
                    pending_pos = st.pos;
                    continue;
                }
                const int nd = (int)cand.size();
                const int M = 1 + nd;
                std::vector<int> vtoks((size_t)M);
                vtoks[0] = anchor;
                for (int r = 0; r < nd; r++) {
                    vtoks[(size_t)r + 1] = cand[(size_t)r];
                }
                std::vector<int> hrows;
                std::vector<float> margins;
                const auto tv0 = std::chrono::steady_clock::now();
                st.verify_begin(vtoks.data(), M, pending_pos, hrows, margins);
                if (stats_on) {
                    ms_verify += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
                }
                int j = 0;
                while (j < nd && hrows[(size_t)j] == cand[(size_t)j]) {
                    j++;
                }
                const int bonus = hrows[(size_t)j];
                const int keep = j + 1;
                const auto ts0 = std::chrono::steady_clock::now();
                st.verify_commit(keep, pending_pos, M, vtoks.data());
                st.seed_draft_range(pending_pos, pending_pos + keep);
                if (stats_on) {
                    ms_seed += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                }
                if (si::env::flag("PF_DS41_DSPARK_DEBUG")) {
                    std::string dbg_s = "[dspark] cycle pos=" + std::to_string(pending_pos) + " drafts=[";
                    for (int r = 0; r < nd; r++) {
                        dbg_s += (r ? "," : "") + std::to_string(cand[(size_t)r]);
                    }
                    dbg_s += "] rows=[";
                    for (int r = 0; r < M; r++) {
                        dbg_s += (r ? "," : "") + std::to_string(hrows[(size_t)r]);
                    }
                    dbg_s += "] accept=" + std::to_string(j);
                    si::logf("%s\n", dbg_s.c_str());
                }
                rounds++;
                offered += (uint64_t)nd;
                accepted += (uint64_t)j;
                for (int r = 0; r < j; r++) {
                    if (st.e.spec_margin_on_) {
                        st.e.note_margin(margins[(size_t)r]);
                    }
                    const int ct = cand[(size_t)r];
                    if (eos_at(ct)) {
                        stop = true;
                        break;
                    }
                    gen.push_back(ct);
                    if (cb && !cb(ct)) {
                        stop = true;
                        break;
                    }
                    ids.push_back(ct);
                    if ((int)gen.size() >= gp.max_tokens) {
                        stop = true;
                        break;
                    }
                }
                if (stop) {
                    break;
                }
                if (st.e.spec_margin_on_) {
                    st.e.note_margin(margins[(size_t)j]);
                }
                if (eos_at(bonus)) {
                    break;
                }
                gen.push_back(bonus);
                const bool cb_stop = cb && !cb(bonus);
                if ((int)gen.size() >= gp.max_tokens || cb_stop) {
                    break;
                }
                ids.push_back(bonus);
                pending_pos += keep;
                anchor = bonus;
            }
            if (stats_on) {
                const double total_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tstat0).count();
                si::logf("[dspark] rounds=%llu drafts=%llu accepted=%llu avg_accept=%.2f kept_tokens=%zu "
                         "draft_ms=%.0f verify_ms=%.0f seed_ms=%.0f total_ms=%.0f\n",
                         (unsigned long long)rounds, (unsigned long long)offered, (unsigned long long)accepted,
                         rounds ? (double)accepted / (double)rounds : 0.0, gen.size(), ms_draft, ms_verify,
                         ms_seed, total_ms);
            }
        }
    } else {
        for (int step = 0; step < gp.max_tokens; step++) {
            if (st.e.spec_margin_on_) {
                st.e.note_margin_of(logits, (int)st.logits_host.size());
            }
            const int tok = sample_token(logits, (int)st.logits_host.size(), gp, ids, ss);
            if (!gp.ignore_eos && (tok == tk.eos_id || tok == 1)) {
                break;
            }
            gen.push_back(tok);
            if (cb && !cb(tok)) {
                break;
            }
            ids.push_back(tok);
            st.forward_token(tok, true, mm);
            logits = st.logits_host.data();
            dump_logits(step + 1);
        }
    }
    if (st.stats || dp_stats) {
        const auto t_done = std::chrono::steady_clock::now();
        const double pre_ms = std::chrono::duration<double, std::milli>(t_after_prefill - t_call0).count();
        const double dec_ms = std::chrono::duration<double, std::milli>(t_done - t_after_prefill).count();
        const double dec_s = dec_ms / 1000.0;
        si::logf("[ds41g] timing prefill_ms=%.0f decode_ms=%.0f tokens=%zu decode_tok_s=%.2f\n", pre_ms, dec_ms,
                 gen.size(), dec_s > 0.0 ? (double)gen.size() / dec_s : 0.0);
    }
    if (st.timing) {
        si::logf("[ds41g] %llu forwards, %.2f ms/token total", (unsigned long long)st.tm.tok,
                st.tm.tok ? st.tm.total / (double)st.tm.tok : 0.0);
        if (st.timing >= 2 && st.tm.tok) {
            si::logf(", attn %.2f + moe %.2f + head %.2f ms/token",
                    st.tm.attn / (double)st.tm.tok, st.tm.moe / (double)st.tm.tok,
                    st.tm.head / (double)st.tm.tok);
        }
        si::logf("\n");
    }
    if (st.stats) {
        size_t up = 0;
        for (const auto & b : st.banks) {
            up += b.uploads;
        }
        uint64_t hits = 0, misses = 0;
        size_t mb = 0;
        for (const auto & b : st.banks) {
            hits += b.hits;
            misses += b.misses;
            mb += b.miss_bytes;
        }
        const double total = (double)(hits + misses);
        si::logf("[ds41g] expert plane uploads=%zu bank hit=%.1f%% (%llu/%llu) miss=%.1f MiB\n", up,
                total > 0 ? 100.0 * (double)hits / total : 0.0,
                (unsigned long long)hits, (unsigned long long)total, (double)mb / 1048576.0);
    }
    return gen;
}

} // namespace si
