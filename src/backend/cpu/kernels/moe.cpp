#include "log.h"

// ---------------------------------------------------------------------------
// Host MoE kernels for the CPU partition.
//
// A routed-MoE model has to run on the CPU backend two ways: an all-`cpu`
// --device cpu run, and a --layer-map whose last partition is `cpu` (the
// hybrid GPU+CPU split, where the CPU takes the tail layers).  Both go through
// record_forward's MoE branch, which used to call the SYCL launchers
// unconditionally and died at startup on `No kernel named moe_router_logits`
// for the CPU device.
//
// These mirror src/backend/gpu/kernels/moe.cpp step for step, because the
// hybrid case runs *both* paths in one forward and a discrepancy between them
// would show up as a layer-number-dependent error rather than a crash:
//
//   router    logits = gate_inp @ x, softmax, top-k by *rank counting* so ties
//             break to the lower index, then renormalise by
//             max(sum, 6.103515625e-5f) - the same clamp llama.cpp uses
//   experts   silu(gate) * up, then down.  The weights are NOT applied here:
//             the reduction multiplies, exactly like moe_reduce_launch.
//   epilogue  out += sigmoid(gate_inp_shexp @ x) * shared
//
// The expert dot products accumulate in double, matching test_moe_ref's
// reference implementation rather than the device's fp32; that difference is
// the ~1% routed-energy gap measured between a resident and a spilled pair.
// ---------------------------------------------------------------------------

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>

#include "common.h"

#include <algorithm>
#include <cmath>

namespace si {

// ---- the activation a quantized row element -----------------------------------
static inline float moe_rd_elem(uint32_t type, const char * base, size_t off, int i) {
    switch (type) {
    case GGML_TYPE_F32: return ((const float *) base)[i];
    case GGML_TYPE_F16: return ggml_half_to_float(((const uint16_t *) base)[i]);
    case GGML_TYPE_BF16: {
        uint32_t b = ((const uint16_t *) base)[i];
        b <<= 16;
        float f;
        std::memcpy(&f, &b, 4);
        return f;
    }
    default: (void) off; return 0.f;
    }
}

// dequantize expert `e`'s row `r` of `t` into `dst`.
// `plane_bytes` is one *expert's* width, so the row's address is the tensor base
// plus the expert's plane plus the row.  Forgetting the plane evaluates every
// expert against expert 0's weights - the read is in range and the answer is
// plausible, which is why that mistake survived a passing gen.
// Fused row dot for the host cold-expert tier.  For the shared K-quant/IQ/
// MXFP4 formats this decodes each 256-value superblock inside AVX2 and dots it
// immediately (no full float row buffer); other formats keep the dequant+dot
// fallback.  `fast_f32=false` preserves the double-precision oracle path.
static inline float moe_expert_row_dot(const cpu_moe_wt & t, size_t e, int r, const float * x, int K,
                                       float * rowbuf, bool fast_f32) {
    const char * p = t.data + e * t.plane_bytes + (size_t)r * quant_row_bytes(t.type, K);
    if (fast_f32 && isa().qgemv_sb != nullptr && cpu_fused_gemv_type(t.type)) {
        float out = 0.f;
        gemv_row(t.type, p, x, nullptr, K, 1.f, nullptr, &out);
        return out;
    }
    if (t.type == 0) {
        if (fast_f32) {
            return dot_f32(x, (const float *)p, K);
        }
        double a = 0;
        for (int k = 0; k < K; k++) {
            a += (double)((const float *)p)[k] * (double)x[k];
        }
        return (float)a;
    }
    dequantize_row(t.type, p, rowbuf, K);
    if (fast_f32) {
        return dot_f32(rowbuf, x, K);
    }
    double a = 0;
    for (int k = 0; k < K; k++) {
        a += (double)rowbuf[k] * (double)x[k];
    }
    return (float)a;
}

// ---- the router ----------------------------------------------------------------
// logits = gate_inp @ x, softmax, top-k, renormalise.
// `logits` is scratch of n_tok*n_expert floats (it may be null if the caller only
// wants ids/wts and already has its own scratch; we always need it, so it is not
// optional here).
void cpu_moe_route(const float * x, int x_stride, const void * gate_inp, uint32_t gp_type, int n_tok, int n_embd,
                   int n_expert, int top_k, float * logits, int32_t * ids, float * wts, bool fast_f32) {
    // The logits are per (token, expert) independent, and the F32 router (what
    // every Qwen MoE uses) is a plain dot: 512 rows of 2560.  This used to be a
    // serial double loop, which cost 217 ms/token on the 512-expert model.
    par(n_tok * n_expert, [&](int j) {
        const int t = j / n_expert;
        const int e = j % n_expert;
        const float * xr = x + (size_t)t * x_stride;
        const float * w = (const float *)gate_inp + (size_t)e * n_embd;
        if (fast_f32 && gp_type == GGML_TYPE_F32) {
            logits[(size_t)t * n_expert + e] = dot_f32(xr, w, n_embd);
        } else if (gp_type == GGML_TYPE_F32) {
            double a = 0;
            for (int k = 0; k < n_embd; k++) {
                a += (double)w[k] * (double)xr[k];
            }
            logits[(size_t)t * n_expert + e] = (float)a;
        } else {
            const char * wb = (const char *)gate_inp + (size_t)e * (size_t)n_embd * 2;
            double a = 0;
            for (int k = 0; k < n_embd; k++) {
                a += (double)moe_rd_elem(gp_type, wb, 0, k) * (double)xr[k];
            }
            logits[(size_t)t * n_expert + e] = (float)a;
        }
    });
    par(n_tok, [&](int t) {
        float * p = logits + (size_t)t * n_expert;
        float mx = -3.402823466e38f;
        for (int e = 0; e < n_expert; e++) {
            mx = std::fmax(mx, p[e]);
        }
        float sum = 0.f;
        for (int e = 0; e < n_expert; e++) {
            p[e] = std::exp(p[e] - mx);
            sum += p[e];
        }
        const float inv = 1.f / sum;
        for (int e = 0; e < n_expert; e++) {
            p[e] *= inv;
        }
        int32_t * ir = ids + (size_t)t * top_k;
        float * wr = wts + (size_t)t * top_k;
        float wsum = 0.f;
        for (int e = 0; e < n_expert; e++) {
            const float pe = p[e];
            int rank = 0;
            for (int f = 0; f < n_expert; f++) {
                const float pf = p[f];
                if (pf > pe || (pf == pe && f < e)) {
                    rank++;
                }
            }
            if (rank < top_k) {
                ir[rank] = e;
                wr[rank] = pe;
                wsum += pe;
            }
        }
        const float den = std::fmax(wsum, 6.103515625e-5f);
        for (int j = 0; j < top_k; j++) {
            wr[j] /= den;
        }
    });
}

// ---- grouped int8 expert path (qwen4exp) ---------------------------------------
//
// The per-pair path below re-reads an expert's weights for every pair that
// selected it.  At a 512-token prefill that is ~54 reads of each expert, i.e.
// ~73 GB of extra traffic per layer; the grouped path reads each expert's
// gate/up/down once for all of its pairs.  Gate/up use the K-quant int8 GEMM
// (Q4_K); down uses the symmetric int8 store built at startup because the
// Q5_1 down bank is not a K-quant block and K=640 is not a 256 multiple.
static void moe_experts_grouped_i8(const cpu_moe & M, const float * x, int x_stride, int n_tok, int top_k,
                                   const int32_t * ids, float * acc, int acc_stride) {
    const int K = M.n_embd, n_ff = M.n_ff_exp, Kd = n_ff, E = M.n_expert;
    const int np = n_tok * top_k;
    const int G = K / 32, Gd = Kd / 32;
    std::vector<int> cnt, off, cur, pairs;
    std::vector<float> x8m;
    std::vector<int32_t> xq8m;
    std::vector<int8_t> x8, x8h;
    std::vector<float> hmeta, hbuf;
    std::vector<int32_t> hsum;
    static std::atomic<int> grp_calls{0};
    const bool grp_t = grp_calls.fetch_add(1) == 0;
    auto ms_now = [] {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    const double tg0 = grp_t ? ms_now() : 0.0;
    if (std::getenv("PF_Q4_GRPDBG")) {
        si::logf("[grp] enter n_tok=%d np=%d\n", n_tok, np);
    }
    cnt.assign((size_t)E, 0);
    off.assign((size_t)E + 1, 0);
    pairs.resize((size_t)np);
    for (int pr = 0; pr < np; pr++) {
        if (ids[pr] < 0 || ids[pr] >= E) {
            si::logf("[moe] bad expert id %d at pair %d (E=%d)\n", ids[pr], pr, E);
            return;
        }
        cnt[(size_t)ids[pr]]++;
    }
    for (int e = 0; e < E; e++) {
        off[(size_t)e + 1] = off[(size_t)e] + cnt[(size_t)e];
    }
    cur = off;
    for (int pr = 0; pr < np; pr++) {
        pairs[(size_t)cur[(size_t)ids[pr]]++] = pr;
    }
    int maxP = 0, maxE = -1;
    for (int e = 0; e < E; e++) {
        const int P = off[(size_t)e + 1] - off[(size_t)e];
        if (P > maxP) {
            maxP = P;
            maxE = e;
        }
    }
    if (std::getenv("PF_Q4_GRPDBG")) {
        si::logf("[grp] maxP=%d e=%d\n", maxP, maxE);
    }
    x8.resize((size_t)K * n_tok);
    x8m.resize((size_t)G * n_tok * 2);
    xq8m.resize((size_t)G * n_tok * 2);
    cpu_xq(x, nullptr, x_stride, 0, x8.data(), x8m.data(), xq8m.data(), nullptr, n_tok, K);
    const double tx1 = grp_t ? ms_now() : 0.0;
    if (std::getenv("PF_Q4_GRPDBG")) {
        si::logf("[grp] xq done\n");
    }
    hbuf.assign((size_t)np * n_ff, 0.f);
    if (isa().qgemv_sb == nullptr) {
        return;
    }
    // One job per expert: the expert's weights are read once and its pairs are
    // dotted serially.  The earlier shape (a parallel GEMM inside a serial
    // expert loop) cost ~74k pool wakeups per prefill and measured 8 GB/s.
    static std::atomic<int> grp_done{0};
    grp_done.store(0);
    par(E, [&](int e) {
        const int b = off[(size_t)e], P = off[(size_t)e + 1] - b;
        const int gd = grp_done.fetch_add(1);
        if (std::getenv("PF_Q4_GRPDBG") && (e == 0 || (gd % 64) == 0)) {
            si::logf("[grp] expert e=%d P=%d done=%d\n", e, P, gd);
        }
        if (P <= 0) {
            return;
        }
        const int * pl = pairs.data() + b;
        static std::atomic<int> first_pos{0};
        static std::atomic<int> first_two{0};
        const bool fp = std::getenv("PF_Q4_GRPDBG") && first_pos.fetch_add(1) == 0;
        const bool fp2 = std::getenv("PF_Q4_GRPDBG") && P >= 2 && first_two.fetch_add(1) == 0;
        if (fp2) {
            si::logf("[grp] first P>=2 e=%d P=%d\n", e, P);
        }
        if (fp) {
            si::logf("[grp] first P>0 e=%d P=%d\n", e, P);
        }
        thread_local std::vector<int8_t> x8e;
        thread_local std::vector<float> xme, gbuf, ubuf;
        thread_local std::vector<int32_t> xqe;
        // The K-quant int8 GEMM tiles tokens in groups of 32 and indexes
        // g*TB + t; TB must be a multiple of 32 or the last tile reads past
        // the group.  Pad the per-expert pair block to 32.
        const int PP = (P + 31) & ~31;
        x8e.resize((size_t)K * PP);
        xme.resize((size_t)G * PP * 2);
        xqe.resize((size_t)G * PP * 2);
        gbuf.resize((size_t)n_ff * PP);
        ubuf.resize((size_t)n_ff * PP);
        for (int v = P; v < PP; v++) {
            for (int g = 0; g < G; g++) {
                const size_t d2 = (size_t)g * PP + v;
                std::memset(x8e.data() + d2 * 32, 0, 32);
                xme[d2 * 2] = 0.f;
                xme[d2 * 2 + 1] = 0.f;
                xqe[d2 * 2] = 0;
                xqe[d2 * 2 + 1] = 0;
            }
        }
        for (int v = 0; v < P; v++) {
            const int tok = pl[v] / top_k;
            for (int g = 0; g < G; g++) {
                const size_t dst = (size_t)g * PP + v;
                const size_t src = (size_t)g * n_tok + tok;
                std::memcpy(x8e.data() + dst * 32, x8.data() + src * 32, 32);
                xme[dst * 2] = x8m[src * 2];
                xme[dst * 2 + 1] = x8m[src * 2 + 1];
                xqe[dst * 2] = xq8m[src * 2];
                xqe[dst * 2 + 1] = xq8m[src * 2 + 1];
            }
        }
        const char * gp = (const char *)M.gate_exps.data + (size_t)e * M.gate_exps.plane_bytes;
        const char * up = (const char *)M.up_exps.data + (size_t)e * M.up_exps.plane_bytes;
        if (fp) {
            si::logf("[grp] first gemm start\n");
        }
        cpu_i8_gemm_batch_serial(12, gp, x8e.data(), xme.data(), xqe.data(), K, n_ff, PP, gbuf.data(), n_ff);
        if (fp2) {
            si::logf("[grp] P2 gate done\n");
        }
        if (fp) {
            si::logf("[grp] first gemm gate done\n");
        }
        cpu_i8_gemm_batch_serial(12, up, x8e.data(), xme.data(), xqe.data(), K, n_ff, PP, ubuf.data(), n_ff);
        if (fp2) {
            si::logf("[grp] P2 up done\n");
        }
        if (fp) {
            si::logf("[grp] first gemm up done\n");
        }
        for (int v = 0; v < P; v++) {
            for (int i = 0; i < n_ff; i++) {
                hbuf[(size_t)pl[v] * n_ff + i] = cpu_silu(gbuf[(size_t)v * n_ff + i]) * ubuf[(size_t)v * n_ff + i];
            }
        }
        if (fp2) {
            si::logf("[grp] P2 h done\n");
        }
        if (fp) {
            si::logf("[grp] first h done\n");
        }
    });
    const double tg1 = grp_t ? ms_now() : 0.0;
    if (std::getenv("PF_Q4_GRPDBG")) {
        si::logf("[moe] grouped pass1 done n_tok=%d np=%d\n", n_tok, np);
    }
    if (!M.down_i8 || !M.down_sc || M.down_K != Kd || M.down_N != K) {
        si::logf("[moe] grouped down store missing/mismatched (%p %p K=%d N=%d)\n", (void *)M.down_i8,
                (void *)M.down_sc, M.down_K, M.down_N);
        return;
    }
    x8h.resize((size_t)Kd * np);
    hmeta.resize((size_t)Gd * np * 2);
    hsum.resize((size_t)Gd * np * 2);
    cpu_xq(hbuf.data(), nullptr, Kd, 0, x8h.data(), hmeta.data(), hsum.data(), nullptr, np, Kd);
    const double th1 = grp_t ? ms_now() : 0.0;
    if (std::getenv("PF_Q4_GRPDBG")) {
        si::logf("[moe] grouped pass2 start\n");
    }
    par(E, [&](int e) {
        const int b = off[(size_t)e], P = off[(size_t)e + 1] - b;
        if (P <= 0) {
            return;
        }
        if (M.down_type == 7 && M.down_raw && M.down_row_bytes) {
            cpu_q5_1_down_grouped_serial((const char *)M.down_raw + (size_t)e * M.down_exps.plane_bytes,
                                         M.down_row_bytes, x8h.data(), hmeta.data(), hsum.data(), np, P, M.down_N,
                                         M.down_K, acc, acc_stride, pairs.data() + b);
        } else {
        cpu_q4_down_grouped_serial(M.down_i8 + (size_t)e * M.down_N * M.down_K,
                                   M.down_sc + (size_t)e * M.down_N * (M.down_K / 32), x8h.data(), hmeta.data(),
                                   hsum.data(), np, P, M.down_N, M.down_K, acc, acc_stride, pairs.data() + b);
        }
    });
    if (grp_t && std::getenv("PF_Q4_GRPDBG")) {
        const double te = ms_now();
        si::logf("[grp] one call: xq=%.0f gate=%.0f hxq=%.0f down=%.0f ms\n", tx1 - tg0, tg1 - tx1,
                th1 - tg1, te - th1);
    }
}

// Multi-token CPU routed experts: one weight-row decode feeds every token of
// the expert's group.  Grouped prefills have several tokens per expert;
// decoding once with this grouped path is cheaper than running the per-pair
// fused dot and re-reading the same block once per token.
// Returns false when the shapes/types cannot use it or the group is too small
// to repay the decode reuse (the existing per-pair path stays the default for
// decode and tiny prompts).
static bool moe_group_types_ok(const cpu_moe & M) {
    if (!M.gate_exps.data || !M.up_exps.data || !M.down_exps.data) {
        return false;
    }
    auto ok = [](uint32_t t) { return t == 0 || sb_bytes(t) > 0; };
    return ok(M.gate_exps.type) && ok(M.up_exps.type) && ok(M.down_exps.type);
}

static bool moe_group_profitable(const cpu_moe & M, int n_tok, int top_k, const int32_t * ids, const int * slots) {
    if (n_tok < 2 || !moe_group_types_ok(M)) {
        return false;
    }
    int cnt[1024];
    const int E = M.n_expert;
    if (E <= 0 || E > 1024) {
        return false;
    }
    std::fill(cnt, cnt + E, 0);
    int nact = 0;
    for (int pr = 0; pr < n_tok * top_k; pr++) {
        const int e = ids[pr];
        if (e < 0 || e >= E || (slots && slots[e] < 0)) {
            continue;
        }
        cnt[e]++;
        nact++;
    }
    if (nact < 2) {
        return false;
    }
    int nuniq = 0;
    for (int e = 0; e < E; e++) {
        if (cnt[e] > 0) {
            nuniq++;
        }
    }
    return nact >= 2 * nuniq; // average group >= 2 tokens/expert
}

template <class T, size_t Align>
struct moe_aligned_alloc {
    using value_type = T;
    template <class U>
    struct rebind {
        using other = moe_aligned_alloc<U, Align>;
    };
    moe_aligned_alloc() noexcept = default;
    template <class U>
    moe_aligned_alloc(const moe_aligned_alloc<U, Align> &) noexcept {}
    T * allocate(size_t n) {
        void * p = nullptr;
        if (posix_memalign(&p, Align, std::max<size_t>(1, n) * sizeof(T)) != 0 || !p) {
            throw std::bad_alloc();
        }
        return (T *)p;
    }
    void deallocate(T * p, size_t) noexcept { std::free(p); }
    template <class U>
    bool operator==(const moe_aligned_alloc<U, Align> &) const noexcept { return true; }
    template <class U>
    bool operator!=(const moe_aligned_alloc<U, Align> &) const noexcept { return false; }
};
using moe_fvec = std::vector<float, moe_aligned_alloc<float, 64>>;
using moe_bvec = std::vector<uint8_t, moe_aligned_alloc<uint8_t, 64>>;

static void moe_experts_grouped_f32(const cpu_moe & M, const float * x, int x_stride, int n_tok, int top_k,
                                    const int32_t * ids, const int * slots, float * acc, int acc_stride,
                                    float clamp_lim) {
    const int K = M.n_embd, Kd = M.n_ff_exp, E = M.n_expert;
    const int np = n_tok * top_k;
    // dot_rows6 reads both weight and activation rows as full 64-byte vectors;
    // an unaligned vector<float> crosses two cache lines on every load.  Copy
    // the token rows to a 64-byte-aligned, 16-float-padded matrix (a few MB,
    // negligible next to the expert planes) so every row load is aligned.
    int xstride = x_stride;
    const float * xbase = x;
    moe_fvec xa;
    const bool x_aligned = ((uintptr_t)x & 63u) == 0 && ((size_t)x_stride * sizeof(float) & 63u) == 0;
    if (!x_aligned) {
        xstride = (x_stride + 15) & ~15;
        xa.resize((size_t)n_tok * (size_t)xstride);
        for (int t = 0; t < n_tok; t++) {
            std::memcpy(xa.data() + (size_t)t * (size_t)xstride, x + (size_t)t * (size_t)x_stride,
                        (size_t)std::abs(x_stride) * sizeof(float));
        }
        xbase = xa.data();
    }
    const int hstride = (Kd + 15) & ~15;
    const int row_stride = (std::max(K, Kd) + 15) & ~15;
    const uint32_t gt = M.gate_exps.type, ut = M.up_exps.type, dt = M.down_exps.type;
    const size_t grb = quant_row_bytes(gt, K);
    const size_t urb = quant_row_bytes(ut, K);
    const size_t drb = quant_row_bytes(dt, Kd);
    const int gstep = sb_step(gt), ustep = sb_step(ut), dstep = sb_step(dt);
    const size_t gsb = (size_t)sb_bytes(gt), usb = (size_t)sb_bytes(ut), dsb = (size_t)sb_bytes(dt);
    auto decode_sb = [](uint32_t ty, const char * wp, float * dst) -> int {
        if (isa().qdequant_sb) {
            const int n = isa().qdequant_sb(ty, wp, dst);
            if (n > 0) {
                return n;
            }
        }
        return dequant_sb(ty, wp, dst);
    };
    std::vector<int> cnt((size_t)E, 0), off((size_t)E + 1, 0), cur, pairs;
    for (int pr = 0; pr < np; pr++) {
        const int e = ids[pr];
        if (e < 0 || e >= E || (slots && slots[e] < 0)) {
            std::memset(acc + (size_t)pr * (size_t)acc_stride, 0, (size_t)K * sizeof(float));
            continue;
        }
        cnt[(size_t)e]++;
    }
    for (int e = 0; e < E; e++) {
        off[(size_t)e + 1] = off[(size_t)e] + cnt[(size_t)e];
    }
    cur = off;
    pairs.resize((size_t)off[(size_t)E]);
    for (int pr = 0; pr < np; pr++) {
        const int e = ids[pr];
        if (e < 0 || e >= E || (slots && slots[e] < 0)) {
            continue;
        }
        pairs[(size_t)cur[(size_t)e]++] = pr;
    }
    const bool use_tiled = isa().dot_rows6 != nullptr;
    const bool vnni_types = isa().qgemv_vnni_row != nullptr
                            && cpu_vnni_type(gt) && cpu_vnni_type(ut) && cpu_vnni_type(dt);
    const bool use_vnni_small = use_tiled && n_tok <= 2 && vnni_types;
    const char * vnni_pf_env = std::getenv("PF_DS41_VNNI_PREFILL");
    const bool vnni_pf_on = !(vnni_pf_env && vnni_pf_env[0] == '0');
    const bool use_vnni_prefill = use_tiled && n_tok >= 3 && vnni_pf_on && vnni_types
                                  && (K % 256) == 0 && (Kd % 256) == 0
                                  && isa().qgemv_vnni_decode != nullptr && isa().qgemv_vnni_rows4 != nullptr;
    auto quant_act = [](const float * src, int stride, int n, int8_t * dst, float * meta) {
        const int G = n / 32;
        for (int g = 0; g < G; g++) {
            float mx = 0.f;
            for (int i = 0; i < 32; i++) mx = std::max(mx, std::fabs(src[(size_t)g * 32 + i]));
            const float sc = mx > 0.f ? mx / 127.f : 1.f;
            const float inv = mx > 0.f ? 127.f / mx : 0.f;
            int8_t * d = dst + (size_t)g * 32;
            for (int i = 0; i < 32; i++) {
                const float v = src[(size_t)g * 32 + i] * inv;
                d[i] = (int8_t)std::max(-127.f, std::min(127.f, std::round(v)));
            }
            if (meta) meta[g] = ggml_half_to_float(ggml_float_to_half(mx > 0.f ? sc : 0.f));
        }
    };
    auto decode_row_into = [&](uint32_t ty, const char * wrow, int n, int step, size_t sb, float * dst) {
        if (ty == 0) {
            std::memcpy(dst, wrow, (size_t)n * sizeof(float));
            return;
        }
        for (int offk = 0; offk < n; offk += step) {
            decode_sb(ty, wrow + (size_t)(offk / step) * sb, dst + offk);
        }
    };
    moe_fvec hshared;
    if (use_tiled) {
        // Task-parallel 6-row tiled GEMM: split every large-P expert into
        // output-row tasks so all 14 physical cores stay balanced even when
        // only a few hot experts dominate routing.  Gate/up writes the per-pair
        // intermediate rows into hshared[pr * hstride]; a barrier (second par)
        // then runs the down projection row tasks.
        hshared.resize((size_t)np * (size_t)hstride);
        std::vector<int8_t> vx8, vh8;
        std::vector<float> vxm, vhm;
        if (use_vnni_small || use_vnni_prefill) {
            // Token-major Q8 activation: quantized once per layer, shared by
            // every active expert task (gate/up and down both index tokens).
            vx8.resize((size_t)n_tok * (size_t)K);
            vxm.resize((size_t)n_tok * (size_t)(K / 32));
            if (n_tok <= 2) {
                for (int t = 0; t < n_tok; t++) {
                    quant_act(xbase + (size_t)t * xstride, 1, K, vx8.data() + (size_t)t * K,
                              vxm.data() + (size_t)t * (K / 32));
                }
            } else {
                par(n_tok, [&](int t) {
                    quant_act(xbase + (size_t)t * xstride, 1, K, vx8.data() + (size_t)t * K,
                              vxm.data() + (size_t)t * (K / 32));
                });
            }
            vh8.resize((size_t)np * (size_t)Kd);
            vhm.resize((size_t)np * (size_t)(Kd / 32));
        }
        std::vector<int> te, ti;
        for (int e = 0; e < E; e++) {
            const int P = cnt[(size_t)e];
            if (P < 3) continue;
            for (int i0 = 0; i0 < Kd; i0 += 24) {
                te.push_back(e);
                ti.push_back(i0);
            }
        }
        if (!te.empty() && use_vnni_prefill) {
            // Multi-token VNNI prefill: decode four weight rows once into the
            // compact signed-weight / lane-correction / scale cache, then apply
            // them to all P tokens in tiles of up to four with dpbusd and
            // delayed fp32 lanes.  The 24-row task split matches the float path.
            const size_t dstride = vnni_decoded_row_stride(K);
            par((int)te.size(), [&](int k) {
                const int e = te[(size_t)k], task_i0 = ti[(size_t)k];
                const int b = off[(size_t)e], P = cnt[(size_t)e];
                thread_local moe_bvec decbuf;
                thread_local std::vector<float> gtmp;
                decbuf.resize((size_t)4 * dstride);
                gtmp.resize((size_t)4 * (size_t)P);
                const char * gbase = M.gate_exps.data + (size_t)e * M.gate_exps.plane_bytes;
                const char * ubase = M.up_exps.data + (size_t)e * M.up_exps.plane_bytes;
                const uint8_t * decp[4];
                const int8_t * x8p[4];
                const float * xmp[4];
                float out[16];
                for (int i0 = task_i0; i0 < std::min(task_i0 + 24, Kd); i0 += 4) {
                    const int nr = std::min(4, Kd - i0);
                    for (int r = 0; r < nr; r++) {
                        uint8_t * d = decbuf.data() + (size_t)r * dstride;
                        isa().qgemv_vnni_decode(gt, gbase + (size_t)(i0 + r) * grb, K, d);
                        decp[r] = d;
                    }
                    for (int r = nr; r < 4; r++) decp[r] = decp[0];
                    for (int t0 = 0; t0 < P; t0 += 4) {
                        const int nt = std::min(4, P - t0);
                        for (int t = 0; t < nt; t++) {
                            const int tok = pairs[(size_t)b + (size_t)t0 + (size_t)t] / top_k;
                            x8p[t] = vx8.data() + (size_t)tok * K;
                            xmp[t] = vxm.data() + (size_t)tok * (K / 32);
                        }
                        for (int t = nt; t < 4; t++) {
                            x8p[t] = x8p[0];
                            xmp[t] = xmp[0];
                        }
                        isa().qgemv_vnni_rows4(decp, K, x8p, xmp, nt, out);
                        for (int r = 0; r < nr; r++) {
                            for (int t = 0; t < nt; t++) {
                                gtmp[(size_t)r * (size_t)P + (size_t)t0 + (size_t)t] = out[r * 4 + t];
                            }
                        }
                    }
                    for (int r = 0; r < nr; r++) {
                        uint8_t * d = decbuf.data() + (size_t)r * dstride;
                        isa().qgemv_vnni_decode(ut, ubase + (size_t)(i0 + r) * urb, K, d);
                        decp[r] = d;
                    }
                    for (int r = nr; r < 4; r++) decp[r] = decp[0];
                    for (int t0 = 0; t0 < P; t0 += 4) {
                        const int nt = std::min(4, P - t0);
                        for (int t = 0; t < nt; t++) {
                            const int tok = pairs[(size_t)b + (size_t)t0 + (size_t)t] / top_k;
                            x8p[t] = vx8.data() + (size_t)tok * K;
                            xmp[t] = vxm.data() + (size_t)tok * (K / 32);
                        }
                        for (int t = nt; t < 4; t++) {
                            x8p[t] = x8p[0];
                            xmp[t] = xmp[0];
                        }
                        isa().qgemv_vnni_rows4(decp, K, x8p, xmp, nt, out);
                        for (int r = 0; r < nr; r++) {
                            for (int t = 0; t < nt; t++) {
                                float ag = gtmp[(size_t)r * (size_t)P + (size_t)t0 + (size_t)t];
                                float au = out[r * 4 + t];
                                if (clamp_lim > 0.f) {
                                    ag = std::min(ag, clamp_lim);
                                    au = std::max(-clamp_lim, std::min(clamp_lim, au));
                                }
                                const int pr = pairs[(size_t)b + (size_t)t0 + (size_t)t];
                                hshared[(size_t)pr * (size_t)hstride + (size_t)(i0 + r)] = cpu_silu(ag) * au;
                            }
                        }
                    }
                }
            });
        } else if (!te.empty()) {
            par((int)te.size(), [&](int k) {
                const int e = te[(size_t)k], task_i0 = ti[(size_t)k];
                const int b = off[(size_t)e], P = cnt[(size_t)e];
                thread_local moe_fvec rowbuf;
                thread_local std::vector<float> gtmp;
                rowbuf.resize((size_t)6 * (size_t)row_stride);
                gtmp.resize((size_t)6 * (size_t)P);
                const char * gbase = M.gate_exps.data + (size_t)e * M.gate_exps.plane_bytes;
                const char * ubase = M.up_exps.data + (size_t)e * M.up_exps.plane_bytes;
                const float * wp[6];
                const float * x4[4];
                float out[24];
                for (int i0 = task_i0; i0 < std::min(task_i0 + 24, Kd); i0 += 6) {
                const int nr = std::min(6, Kd - i0);
                for (int r = 0; r < nr; r++) {
                    wp[r] = rowbuf.data() + (size_t)r * (size_t)row_stride;
                    decode_row_into(gt, gbase + (size_t)(i0 + r) * grb, K, gstep, gsb,
                                    rowbuf.data() + (size_t)r * (size_t)row_stride);
                }
                for (int r = nr; r < 6; r++) wp[r] = wp[0];
                for (int t0 = 0; t0 < P; t0 += 4) {
                    const int nt = std::min(4, P - t0);
                    for (int t = 0; t < nt; t++) {
                        const int pr = pairs[(size_t)b + (size_t)t0 + (size_t)t];
                        x4[t] = xbase + (size_t)(pr / top_k) * (size_t)xstride;
                    }
                    for (int t = nt; t < 4; t++) x4[t] = x4[0];
                    isa().dot_rows6(wp, K, x4, nt, out);
                    for (int r = 0; r < nr; r++) {
                        for (int t = 0; t < nt; t++) {
                            gtmp[(size_t)r * (size_t)P + (size_t)t0 + (size_t)t] = out[r * 4 + t];
                        }
                    }
                }
                for (int r = 0; r < nr; r++) {
                    wp[r] = rowbuf.data() + (size_t)r * (size_t)row_stride;
                    decode_row_into(ut, ubase + (size_t)(i0 + r) * urb, K, ustep, usb,
                                    rowbuf.data() + (size_t)r * (size_t)row_stride);
                }
                for (int r = nr; r < 6; r++) wp[r] = wp[0];
                for (int t0 = 0; t0 < P; t0 += 4) {
                    const int nt = std::min(4, P - t0);
                    for (int t = 0; t < nt; t++) {
                        const int pr = pairs[(size_t)b + (size_t)t0 + (size_t)t];
                        x4[t] = xbase + (size_t)(pr / top_k) * (size_t)xstride;
                    }
                    for (int t = nt; t < 4; t++) x4[t] = x4[0];
                    isa().dot_rows6(wp, K, x4, nt, out);
                    for (int r = 0; r < nr; r++) {
                        for (int t = 0; t < nt; t++) {
                            float ag = gtmp[(size_t)r * (size_t)P + (size_t)t0 + (size_t)t];
                            float au = out[r * 4 + t];
                            if (clamp_lim > 0.f) {
                                ag = std::min(ag, clamp_lim);
                                au = std::max(-clamp_lim, std::min(clamp_lim, au));
                            }
                            const int pr = pairs[(size_t)b + (size_t)t0 + (size_t)t];
                            hshared[(size_t)pr * (size_t)hstride + (size_t)(i0 + r)] = cpu_silu(ag) * au;
                        }
                    }
                }
                }
            });
        }
        // P=1/P=2 decode groups: only top-k experts are active per token, so
        // per-expert tasks leave most of the 14 physical cores idle.  Split
        // each expert's output rows into 64-row tasks instead (gate/up first,
        // down after the hshared barrier).
        std::vector<int> se, si;
        for (int e = 0; e < E; e++) {
            const int P = cnt[(size_t)e];
            if (P != 1 && P != 2) continue;
            for (int i0 = 0; i0 < Kd; i0 += 64) {
                se.push_back(e);
                si.push_back(i0);
            }
        }
        if (!se.empty()) {
            par((int)se.size(), [&](int k) {
                const int e = se[(size_t)k], i0 = si[(size_t)k];
                const int b = off[(size_t)e], P = cnt[(size_t)e], nr = std::min(64, Kd - i0);
                thread_local moe_fvec rowbuf;
                thread_local moe_bvec decbuf;
                rowbuf.resize((size_t)row_stride);
                const bool use_vnni_rows2 = use_vnni_small && isa().qgemv_vnni_decode && isa().qgemv_vnni_rows4;
                const size_t dstride = vnni_decoded_row_stride(K);
                if (use_vnni_rows2) decbuf.resize(dstride);
                const char * gbase = M.gate_exps.data + (size_t)e * M.gate_exps.plane_bytes;
                const char * ubase = M.up_exps.data + (size_t)e * M.up_exps.plane_bytes;
                if (P == 1) {
                    const int pr = pairs[(size_t)b];
                    const int tok = pr / top_k;
                    const float * xr = xbase + (size_t)tok * (size_t)xstride;
                    const int8_t * xr8 = use_vnni_small ? vx8.data() + (size_t)tok * K : nullptr;
                    const float * xrm = use_vnni_small ? vxm.data() + (size_t)tok * (K / 32) : nullptr;
                    for (int i = i0; i < i0 + nr; i++) {
                        float ag, au;
                        if (use_vnni_small) {
                            ag = isa().qgemv_vnni_row(gt, gbase + (size_t)i * grb, K, xr8, xrm);
                            au = isa().qgemv_vnni_row(ut, ubase + (size_t)i * urb, K, xr8, xrm);
                        } else {
                            ag = moe_expert_row_dot(M.gate_exps, (size_t)e, i, xr, K, rowbuf.data(), true);
                            au = moe_expert_row_dot(M.up_exps, (size_t)e, i, xr, K, rowbuf.data(), true);
                        }
                        if (clamp_lim > 0.f) {
                            ag = std::min(ag, clamp_lim);
                            au = std::max(-clamp_lim, std::min(clamp_lim, au));
                        }
                        hshared[(size_t)pr * (size_t)hstride + (size_t)i] = cpu_silu(ag) * au;
                    }
                } else {
                    const int pr0 = pairs[(size_t)b], pr1 = pairs[(size_t)b + 1];
                    const float * x0 = xbase + (size_t)(pr0 / top_k) * (size_t)xstride;
                    const float * x1 = xbase + (size_t)(pr1 / top_k) * (size_t)xstride;
                    const int tok0 = pr0 / top_k, tok1 = pr1 / top_k;
                    const int8_t * x8a = use_vnni_small ? vx8.data() + (size_t)tok0 * K : nullptr;
                    const int8_t * x8b = use_vnni_small ? vx8.data() + (size_t)tok1 * K : nullptr;
                    const float * xma = use_vnni_small ? vxm.data() + (size_t)tok0 * (K / 32) : nullptr;
                    const float * xmb = use_vnni_small ? vxm.data() + (size_t)tok1 * (K / 32) : nullptr;
                    float sbuf[256];
                    for (int i = i0; i < i0 + nr; i++) {
                        float g0 = 0.f, g1 = 0.f, u0 = 0.f, u1 = 0.f;
                        const char * gw = gbase + (size_t)i * grb;
                        if (use_vnni_rows2) {
                            const int8_t * xp8[4] = {x8a, x8b, x8a, x8a};
                            const float * xpm[4] = {xma, xmb, xma, xma};
                            uint8_t * d = decbuf.data();
                            const uint8_t * dp[4] = {d, d, d, d};
                            float out2[16];
                            isa().qgemv_vnni_decode(gt, gw, K, d);
                            isa().qgemv_vnni_rows4(dp, K, xp8, xpm, 2, out2);
                            g0 = out2[0]; g1 = out2[1];
                            const char * uw0 = ubase + (size_t)i * urb;
                            isa().qgemv_vnni_decode(ut, uw0, K, d);
                            isa().qgemv_vnni_rows4(dp, K, xp8, xpm, 2, out2);
                            u0 = out2[0]; u1 = out2[1];
                        } else if (use_vnni_small) {
                            g0 = isa().qgemv_vnni_row(gt, gw, K, x8a, xma);
                            g1 = isa().qgemv_vnni_row(gt, gw, K, x8b, xmb);
                            const char * uw0 = ubase + (size_t)i * urb;
                            u0 = isa().qgemv_vnni_row(ut, uw0, K, x8a, xma);
                            u1 = isa().qgemv_vnni_row(ut, uw0, K, x8b, xmb);
                        } else if (gt == 0) {
                            g0 = dot_f32((const float *)gw, x0, K);
                            g1 = dot_f32((const float *)gw, x1, K);
                        } else {
                            for (int offk = 0; offk < K; offk += gstep) {
                                const int n = decode_sb(gt, gw + (size_t)(offk / gstep) * gsb, sbuf);
                                g0 += dot_f32(sbuf, x0 + offk, n);
                                g1 += dot_f32(sbuf, x1 + offk, n);
                            }
                        }
                        if (!use_vnni_small) {
                            const char * uw = ubase + (size_t)i * urb;
                            if (ut == 0) {
                                u0 = dot_f32((const float *)uw, x0, K);
                                u1 = dot_f32((const float *)uw, x1, K);
                            } else {
                                for (int offk = 0; offk < K; offk += ustep) {
                                    const int n = decode_sb(ut, uw + (size_t)(offk / ustep) * usb, sbuf);
                                    u0 += dot_f32(sbuf, x0 + offk, n);
                                    u1 += dot_f32(sbuf, x1 + offk, n);
                                }
                            }
                        }
                        if (clamp_lim > 0.f) {
                            g0 = std::min(g0, clamp_lim);
                            g1 = std::min(g1, clamp_lim);
                            u0 = std::max(-clamp_lim, std::min(clamp_lim, u0));
                            u1 = std::max(-clamp_lim, std::min(clamp_lim, u1));
                        }
                        hshared[(size_t)pr0 * (size_t)hstride + (size_t)i] = cpu_silu(g0) * u0;
                        hshared[(size_t)pr1 * (size_t)hstride + (size_t)i] = cpu_silu(g1) * u1;
                    }
                }
            });
        }
        if (use_vnni_small) {
            for (int e = 0; e < E; e++) {
                const int P = cnt[(size_t)e];
                if (P != 1 && P != 2) continue;
                const int b = off[(size_t)e];
                for (int p = 0; p < P; p++) {
                    const int pr = pairs[(size_t)b + (size_t)p];
                    quant_act(hshared.data() + (size_t)pr * (size_t)hstride, 1, Kd,
                              vh8.data() + (size_t)pr * Kd, vhm.data() + (size_t)pr * (Kd / 32));
                }
            }
        }
        if (use_vnni_prefill) {
            // hshared barrier completed in the gate/up par calls above; each
            // active multi-token pair's intermediate row is quantized once and
            // reused by every down-projection row task.
            par(np, [&](int pr) {
                const int e = ids[pr];
                if (e < 0 || e >= E || cnt[(size_t)e] < 3) {
                    return;
                }
                quant_act(hshared.data() + (size_t)pr * (size_t)hstride, 1, Kd,
                          vh8.data() + (size_t)pr * Kd, vhm.data() + (size_t)pr * (Kd / 32));
            });
        }
        te.clear();
        ti.clear();
        for (int e = 0; e < E; e++) {
            const int P = cnt[(size_t)e];
            if (P < 3) continue;
            for (int r0 = 0; r0 < K; r0 += 24) {
                te.push_back(e);
                ti.push_back(r0);
            }
        }
        if (!te.empty() && use_vnni_prefill) {
            const size_t dstride_d = vnni_decoded_row_stride(Kd);
            par((int)te.size(), [&](int k) {
                const int e = te[(size_t)k], task_r0 = ti[(size_t)k];
                const int b = off[(size_t)e], P = cnt[(size_t)e];
                thread_local moe_bvec decbuf;
                decbuf.resize((size_t)4 * dstride_d);
                const char * dbase = M.down_exps.data + (size_t)e * M.down_exps.plane_bytes;
                const uint8_t * decp[4];
                const int8_t * h8p[4];
                const float * hmp[4];
                float out[16];
                for (int r0 = task_r0; r0 < std::min(task_r0 + 24, K); r0 += 4) {
                    const int nr = std::min(4, K - r0);
                    for (int r = 0; r < nr; r++) {
                        uint8_t * d = decbuf.data() + (size_t)r * dstride_d;
                        isa().qgemv_vnni_decode(dt, dbase + (size_t)(r0 + r) * drb, Kd, d);
                        decp[r] = d;
                    }
                    for (int r = nr; r < 4; r++) decp[r] = decp[0];
                    for (int t0 = 0; t0 < P; t0 += 4) {
                        const int nt = std::min(4, P - t0);
                        int prs[4] = {0, 0, 0, 0};
                        for (int t = 0; t < nt; t++) {
                            prs[t] = pairs[(size_t)b + (size_t)t0 + (size_t)t];
                            h8p[t] = vh8.data() + (size_t)prs[t] * Kd;
                            hmp[t] = vhm.data() + (size_t)prs[t] * (Kd / 32);
                        }
                        for (int t = nt; t < 4; t++) {
                            h8p[t] = h8p[0];
                            hmp[t] = hmp[0];
                        }
                        isa().qgemv_vnni_rows4(decp, Kd, h8p, hmp, nt, out);
                        for (int r = 0; r < nr; r++) {
                            for (int t = 0; t < nt; t++) {
                                acc[(size_t)prs[t] * (size_t)acc_stride + (size_t)(r0 + r)] = out[r * 4 + t];
                            }
                        }
                    }
                }
            });
        } else if (!te.empty()) {
            par((int)te.size(), [&](int k) {
                const int e = te[(size_t)k], task_r0 = ti[(size_t)k];
                const int b = off[(size_t)e], P = cnt[(size_t)e];
                thread_local moe_fvec rowbuf;
                rowbuf.resize((size_t)6 * (size_t)row_stride);
                const char * dbase = M.down_exps.data + (size_t)e * M.down_exps.plane_bytes;
                const float * wp[6];
                const float * x4[4];
                float out[24];
                for (int r0 = task_r0; r0 < std::min(task_r0 + 24, K); r0 += 6) {
                const int nr = std::min(6, K - r0);
                for (int r = 0; r < nr; r++) {
                    wp[r] = rowbuf.data() + (size_t)r * (size_t)row_stride;
                    decode_row_into(dt, dbase + (size_t)(r0 + r) * drb, Kd, dstep, dsb,
                                    rowbuf.data() + (size_t)r * (size_t)row_stride);
                }
                for (int r = nr; r < 6; r++) wp[r] = wp[0];
                for (int t0 = 0; t0 < P; t0 += 4) {
                    const int nt = std::min(4, P - t0);
                    int prs[4] = {0, 0, 0, 0};
                    for (int t = 0; t < nt; t++) {
                        prs[t] = pairs[(size_t)b + (size_t)t0 + (size_t)t];
                        x4[t] = hshared.data() + (size_t)prs[t] * (size_t)hstride;
                    }
                    for (int t = nt; t < 4; t++) x4[t] = x4[0];
                    isa().dot_rows6(wp, Kd, x4, nt, out);
                    for (int r = 0; r < nr; r++) {
                        for (int t = 0; t < nt; t++) {
                            acc[(size_t)prs[t] * (size_t)acc_stride + (size_t)(r0 + r)] = out[r * 4 + t];
                        }
                    }
                }
                }
            });
        }
        se.clear();
        si.clear();
        for (int e = 0; e < E; e++) {
            const int P = cnt[(size_t)e];
            if (P != 1 && P != 2) continue;
            for (int r0 = 0; r0 < K; r0 += 64) {
                se.push_back(e);
                si.push_back(r0);
            }
        }
        if (!se.empty()) {
            par((int)se.size(), [&](int k) {
                const int e = se[(size_t)k], r0 = si[(size_t)k];
                const int b = off[(size_t)e], P = cnt[(size_t)e], nr = std::min(64, K - r0);
                thread_local moe_fvec rowbuf;
                thread_local moe_bvec decbuf;
                rowbuf.resize((size_t)row_stride);
                const bool use_vnni_rows2 = use_vnni_small && isa().qgemv_vnni_decode && isa().qgemv_vnni_rows4;
                const size_t dstride = vnni_decoded_row_stride(Kd);
                if (use_vnni_rows2) decbuf.resize(dstride);
                const char * dbase = M.down_exps.data + (size_t)e * M.down_exps.plane_bytes;
                if (P == 1) {
                    const int pr = pairs[(size_t)b];
                    const float * hr = hshared.data() + (size_t)pr * (size_t)hstride;
                    const int8_t * h8p = use_vnni_small ? vh8.data() + (size_t)pr * Kd : nullptr;
                    const float * hmp = use_vnni_small ? vhm.data() + (size_t)pr * (Kd / 32) : nullptr;
                    for (int r = r0; r < r0 + nr; r++) {
                        acc[(size_t)pr * (size_t)acc_stride + (size_t)r] =
                            use_vnni_small ? isa().qgemv_vnni_row(dt, dbase + (size_t)r * drb, Kd, h8p, hmp)
                                           : moe_expert_row_dot(M.down_exps, (size_t)e, r, hr, Kd, rowbuf.data(), true);
                    }
                } else {
                    const int pr0 = pairs[(size_t)b], pr1 = pairs[(size_t)b + 1];
                    const float * h0 = hshared.data() + (size_t)pr0 * (size_t)hstride;
                    const float * h1 = hshared.data() + (size_t)pr1 * (size_t)hstride;
                    const int8_t * h8a = use_vnni_small ? vh8.data() + (size_t)pr0 * Kd : nullptr;
                    const int8_t * h8b = use_vnni_small ? vh8.data() + (size_t)pr1 * Kd : nullptr;
                    const float * hma = use_vnni_small ? vhm.data() + (size_t)pr0 * (Kd / 32) : nullptr;
                    const float * hmb = use_vnni_small ? vhm.data() + (size_t)pr1 * (Kd / 32) : nullptr;
                    float sbuf[256];
                    for (int r = r0; r < r0 + nr; r++) {
                        float d0 = 0.f, d1 = 0.f;
                        const char * dw = dbase + (size_t)r * drb;
                        if (use_vnni_rows2) {
                            uint8_t * d = decbuf.data();
                            const uint8_t * dp[4] = {d, d, d, d};
                            const int8_t * xp8[4] = {h8a, h8b, h8a, h8a};
                            const float * xpm[4] = {hma, hmb, hma, hma};
                            float out2[16];
                            isa().qgemv_vnni_decode(dt, dw, Kd, d);
                            isa().qgemv_vnni_rows4(dp, Kd, xp8, xpm, 2, out2);
                            d0 = out2[0]; d1 = out2[1];
                        } else if (use_vnni_small) {
                            d0 = isa().qgemv_vnni_row(dt, dw, Kd, h8a, hma);
                            d1 = isa().qgemv_vnni_row(dt, dw, Kd, h8b, hmb);
                        } else if (dt == 0) {
                            d0 = dot_f32((const float *)dw, h0, Kd);
                            d1 = dot_f32((const float *)dw, h1, Kd);
                        } else {
                            for (int offk = 0; offk < Kd; offk += dstep) {
                                const int n = decode_sb(dt, dw + (size_t)(offk / dstep) * dsb, sbuf);
                                d0 += dot_f32(sbuf, h0 + offk, n);
                                d1 += dot_f32(sbuf, h1 + offk, n);
                            }
                        }
                        acc[(size_t)pr0 * (size_t)acc_stride + (size_t)r] = d0;
                        acc[(size_t)pr1 * (size_t)acc_stride + (size_t)r] = d1;
                    }
                }
            });
        }
    }
    par(E, [&](int e) {
        const int b = off[(size_t)e], P = off[(size_t)e + 1] - b;
        if (P <= 0) {
            return;
        }
        if (use_tiled) {
            return;
        }
        thread_local moe_fvec hbuf, rowbuf;
        thread_local std::vector<float> gv, uv, dv, gtmp;
        hbuf.resize((size_t)P * (size_t)hstride);
        gv.resize((size_t)P);
        uv.resize((size_t)P);
        dv.resize((size_t)P);
        const char * gbase = M.gate_exps.data + (size_t)e * M.gate_exps.plane_bytes;
        const char * ubase = M.up_exps.data + (size_t)e * M.up_exps.plane_bytes;
        const char * dbase = M.down_exps.data + (size_t)e * M.down_exps.plane_bytes;
        rowbuf.resize((size_t)row_stride);
        gv.resize((size_t)P);
        uv.resize((size_t)P);
        dv.resize((size_t)P);
        if (P == 1) {
            // One token: the fused AVX2/AVX-512 row dot decodes weights in
            // registers; materialising a full float row would write 20 KB to
            // decode 1.5 KB of IQ2, so skip the row buffer entirely.
            const int pr = pairs[(size_t)b];
            const float * xr = xbase + (size_t)(pr / top_k) * (size_t)xstride;
            for (int i = 0; i < Kd; i++) {
                float ag = moe_expert_row_dot(M.gate_exps, (size_t)e, i, xr, K, rowbuf.data(), true);
                float au = moe_expert_row_dot(M.up_exps, (size_t)e, i, xr, K, rowbuf.data(), true);
                if (clamp_lim > 0.f) {
                    ag = std::min(ag, clamp_lim);
                    au = std::max(-clamp_lim, std::min(clamp_lim, au));
                }
                hbuf[(size_t)i] = cpu_silu(ag) * au;
            }
            for (int r = 0; r < K; r++) {
                acc[(size_t)pr * (size_t)acc_stride + (size_t)r] =
                    moe_expert_row_dot(M.down_exps, (size_t)e, r, hbuf.data(), Kd, rowbuf.data(), true);
            }
            return;
        }
        if (P == 2) {
            // Two tokens: decode each superblock once into a 1 KB scratch and
            // dot both tokens; this avoids writing the 20 KB full row buffer
            // when the reuse is only 2x.
            const int pr0 = pairs[(size_t)b], pr1 = pairs[(size_t)b + 1];
            const float * x0 = xbase + (size_t)(pr0 / top_k) * (size_t)xstride;
            const float * x1 = xbase + (size_t)(pr1 / top_k) * (size_t)xstride;
            float sbuf[256];
            for (int i = 0; i < Kd; i++) {
                gv[0] = gv[1] = uv[0] = uv[1] = 0.f;
                const char * gw = gbase + (size_t)i * grb;
                if (gt == 0) {
                    gv[0] = dot_f32((const float *)gw, x0, K);
                    gv[1] = dot_f32((const float *)gw, x1, K);
                } else {
                    for (int offk = 0; offk < K; offk += gstep) {
                        const int n = decode_sb(gt, gw + (size_t)(offk / gstep) * gsb, sbuf);
                        gv[0] += dot_f32(sbuf, x0 + offk, n);
                        gv[1] += dot_f32(sbuf, x1 + offk, n);
                    }
                }
                const char * uw = ubase + (size_t)i * urb;
                if (ut == 0) {
                    uv[0] = dot_f32((const float *)uw, x0, K);
                    uv[1] = dot_f32((const float *)uw, x1, K);
                } else {
                    for (int offk = 0; offk < K; offk += ustep) {
                        const int n = decode_sb(ut, uw + (size_t)(offk / ustep) * usb, sbuf);
                        uv[0] += dot_f32(sbuf, x0 + offk, n);
                        uv[1] += dot_f32(sbuf, x1 + offk, n);
                    }
                }
                for (int p = 0; p < 2; p++) {
                    float ag = gv[(size_t)p], au = uv[(size_t)p];
                    if (clamp_lim > 0.f) {
                        ag = std::min(ag, clamp_lim);
                        au = std::max(-clamp_lim, std::min(clamp_lim, au));
                    }
                    hbuf[(size_t)p * (size_t)hstride + (size_t)i] = cpu_silu(ag) * au;
                }
            }
            for (int r = 0; r < K; r++) {
                dv[0] = dv[1] = 0.f;
                const char * dw = dbase + (size_t)r * drb;
                const float * h0 = hbuf.data();
                const float * h1 = hbuf.data() + hstride;
                if (dt == 0) {
                    dv[0] = dot_f32((const float *)dw, h0, Kd);
                    dv[1] = dot_f32((const float *)dw, h1, Kd);
                } else {
                    for (int offk = 0; offk < Kd; offk += dstep) {
                        const int n = decode_sb(dt, dw + (size_t)(offk / dstep) * dsb, sbuf);
                        dv[0] += dot_f32(sbuf, h0 + offk, n);
                        dv[1] += dot_f32(sbuf, h1 + offk, n);
                    }
                }
                acc[(size_t)pr0 * (size_t)acc_stride + (size_t)r] = dv[0];
                acc[(size_t)pr1 * (size_t)acc_stride + (size_t)r] = dv[1];
            }
            return;
        }
        // >=3 tokens: decode the whole row once and run the full-row AVX dot
        // per token (one call per token instead of one per superblock).
        auto decode_row = [&](uint32_t ty, const char * wrow, int n, int step, size_t sb) -> const float * {
            if (ty == 0) {
                return (const float *)wrow;
            }
            for (int offk = 0; offk < n; offk += step) {
                decode_sb(ty, wrow + (size_t)(offk / step) * sb, rowbuf.data() + offk);
            }
            return rowbuf.data();
        };
        for (int i = 0; i < Kd; i++) {
            const float * gw = decode_row(gt, gbase + (size_t)i * grb, K, gstep, gsb);
            for (int p = 0; p < P; p++) {
                const int tk = pairs[(size_t)b + (size_t)p] / top_k;
                gv[(size_t)p] = dot_f32(gw, xbase + (size_t)tk * (size_t)xstride, K);
            }
            const float * uw = decode_row(ut, ubase + (size_t)i * urb, K, ustep, usb);
            for (int p = 0; p < P; p++) {
                const int tk = pairs[(size_t)b + (size_t)p] / top_k;
                uv[(size_t)p] = dot_f32(uw, xbase + (size_t)tk * (size_t)xstride, K);
            }
            for (int p = 0; p < P; p++) {
                float ag = gv[(size_t)p], au = uv[(size_t)p];
                if (clamp_lim > 0.f) {
                    ag = std::min(ag, clamp_lim);
                    au = std::max(-clamp_lim, std::min(clamp_lim, au));
                }
                hbuf[(size_t)p * (size_t)hstride + (size_t)i] = cpu_silu(ag) * au;
            }
        }
        for (int r = 0; r < K; r++) {
            const float * dw = decode_row(dt, dbase + (size_t)r * drb, Kd, dstep, dsb);
            for (int p = 0; p < P; p++) {
                const int pr = pairs[(size_t)b + (size_t)p];
                acc[(size_t)pr * (size_t)acc_stride + (size_t)r] =
                    dot_f32(dw, hbuf.data() + (size_t)p * (size_t)hstride, Kd);
            }
        }
    });
}

// ---- the routed experts --------------------------------------------------------
// Fills acc[pr*acc_stride + r] for every (token, expert) pair, skipping rows
// whose expert is not resident when `slots` is non-null.  The weights are NOT
// applied: the reduction multiplies, so this is the unweighted expert output.
void cpu_moe_experts(const cpu_moe & M, const float * x, int x_stride, int n_tok, int top_k, const int32_t * ids,
                     const int * slots, float * acc, int acc_stride, bool fast_f32, float clamp_lim) {
    if (clamp_lim <= 0.f && fast_f32 && !slots && M.down_i8 && n_tok >= 8 && M.gate_exps.type == 12
        && M.up_exps.type == 12) {
        moe_experts_grouped_i8(M, x, x_stride, n_tok, top_k, ids, acc, acc_stride);
        return;
    }
    if (fast_f32 && moe_group_types_ok(M)
        && (isa().dot_rows6 != nullptr || moe_group_profitable(M, n_tok, top_k, ids, slots))) {
        moe_experts_grouped_f32(M, x, x_stride, n_tok, top_k, ids, slots, acc, acc_stride, clamp_lim);
        return;
    }
    const int n_ff = M.n_ff_exp;
    const int K = M.n_embd;
    const int Kd = n_ff;
    const int np = n_tok * top_k;
    // Per-pair activated intermediate.  Phase 1 and phase 2 are separate
    // parallel passes: a pair's down projection needs all n_ff values, so it
    // cannot be fused with its gate/up rows without a barrier.
    std::vector<float> h((size_t)np * n_ff);
    // Blocks of 8 output rows: the activation (or h) is dequantized once per
    // job instead of once per row, and 8 rows is enough work to amortise it.
    constexpr int B = 8;
    const int nb1 = (n_ff + B - 1) / B;
    par(np * nb1, [&](int j) {
        const int pr = j / nb1;
        const int i0 = (j % nb1) * B;
        const int t = pr / top_k;
        const int e = ids[pr];
        if (e < 0 || e >= M.n_expert || (slots && slots[e] < 0)) {
            for (int i = i0; i < i0 + B && i < n_ff; i++) {
                h[(size_t)pr * n_ff + i] = 0.f;
            }
            return;
        }
        thread_local std::vector<float> rowbuf;
        rowbuf.resize((size_t)K);
        const float * xr = x + (size_t)t * x_stride;
        const size_t eo = (size_t)e;
        for (int i = i0; i < i0 + B && i < n_ff; i++) {
            float ag = moe_expert_row_dot(M.gate_exps, eo, i, xr, K, rowbuf.data(), fast_f32);
            float au = moe_expert_row_dot(M.up_exps, eo, i, xr, K, rowbuf.data(), fast_f32);
            if (clamp_lim > 0.f) {
                ag = std::min(ag, clamp_lim);
                au = std::max(-clamp_lim, std::min(clamp_lim, au));
            }
            h[(size_t)pr * n_ff + i] = cpu_silu(ag) * au;
        }
    });
    const int nb2 = (K + B - 1) / B;
    par(np * nb2, [&](int j) {
        const int pr = j / nb2;
        const int r0 = (j % nb2) * B;
        const int e = ids[pr];
        if (e < 0 || e >= M.n_expert || (slots && slots[e] < 0)) {
            for (int r = r0; r < r0 + B && r < K; r++) {
                acc[(size_t)pr * acc_stride + r] = 0.f;
            }
            return;
        }
        thread_local std::vector<float> rowbuf;
        rowbuf.resize((size_t)Kd);
        const float * hr = h.data() + (size_t)pr * (size_t)n_ff;
        const size_t eo = (size_t)e;
        for (int r = r0; r < r0 + B && r < K; r++) {
            acc[(size_t)pr * acc_stride + r] =
                moe_expert_row_dot(M.down_exps, eo, r, hr, Kd, rowbuf.data(), fast_f32);
        }
    });
}

// ---- one expert for one token: the CPU-miss half of the qwen4exp split -------
//
// The device's resident experts go through moe_actq_launch + the grouped dp4a
// kernels.  A CPU miss has to be the same arithmetic: the activation is
// quantized with the same per-32 amax/127 rule (f16-rounded scale), gate/up
// are dotted from the GGUF blocks with the CPU's int8 row kernel, and down
// reads the native Q5_1/Q8_0 blocks.  The only difference left is the dot order
// and the per-group fp32 association.
//
// The weights must be the PINNED expert source for a banked GPU layer: the
// engine's page release drops that layer's GGUF pages after the bank upload,
// so reading the mmap here would re-fault every row from disk.  The caller
// passes the pinned planes in `cpu_moe`, exactly like the H2D source.

// Quantize one row exactly as cpu_xq does (the f16-rounded per-32 scale and
// round-half-away codes), but serially: a 640/2560-value row is a few
// microseconds, while the pool's dispatch for 20-80 tiny tasks measured
// ~40 us - more than the quantization itself.
static void quant_row_1(const float * x, int K, int8_t * x8, float * xmeta, int32_t * xsumq) {
    const int G = K / 32;
    for (int g = 0; g < G; g++) {
        const float * v = x + (size_t)g * 32;
        float mx = 0.0f;
        for (int i = 0; i < 32; i++) {
            mx = std::max(mx, std::fabs(v[i]));
        }
        const float scale = mx > 0.0f ? mx / 127.0f : 1.0f;
        const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
        int32_t s0 = 0, s1 = 0;
        for (int i = 0; i < 32; i++) {
            const int32_t q = (int32_t)std::max(-127.0f, std::min(127.0f, std::round(v[i] * inv)));
            x8[(size_t)g * 32 + i] = (int8_t)q;
            (i < 16 ? s0 : s1) += q;
        }
        xmeta[(size_t)g * 2] = ggml_half_to_float(ggml_float_to_half(mx > 0.0f ? scale : 0.0f));
        xmeta[(size_t)g * 2 + 1] = 0.0f;
        xsumq[(size_t)g * 2] = s0;
        xsumq[(size_t)g * 2 + 1] = s1;
    }
}

// All of one layer's missing pairs for ONE token.  The activation is quantized
// once (every pair of a token shares it), then each pair runs gate/up/down with
// the CPU's int8 kernels.  `ids[p]` is the expert, `acc[p*acc_stride]` the row.
void cpu_moe_experts_i8(const cpu_moe & M, const float * x, int x_stride, int n_pairs, const int32_t * ids,
                        float * acc, int acc_stride) {
    const int K = M.n_embd;
    const int n_ff = M.n_ff_exp;
    const int G = K / 32, Gd = n_ff / 32;
    const bool cmd = std::getenv("PF_Q4_CMDBG") != nullptr;
    const auto cm_ms = [] {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    const double cm0 = cmd ? cm_ms() : 0.0;
    double cm_xq = 0.0;
    thread_local std::vector<int8_t> x8, h8;
    thread_local std::vector<float> xmeta, hmeta, gbuf, ubuf, hbuf;
    thread_local std::vector<int32_t> xsumq, hsumq;
    x8.resize((size_t)K);
    xmeta.resize((size_t)G * 2);
    xsumq.resize((size_t)G * 2);
    quant_row_1(x, K, x8.data(), xmeta.data(), xsumq.data());
    if (cmd) {
        cm_xq = cm_ms();
    }
    // Four chunks per worker: enough to balance the tail, few enough that a
    // chunk is real work rather than a pool round trip.
    const int nch = std::max(1, cpu_thread_count() * 4);
    gbuf.resize((size_t)n_ff);
    ubuf.resize((size_t)n_ff);
    hbuf.resize((size_t)n_ff);
    h8.resize((size_t)n_ff);
    hmeta.resize((size_t)Gd * 2);
    hsumq.resize((size_t)Gd * 2);
    for (int p = 0; p < n_pairs; p++) {
        const int expert = ids[p];
        float * out = acc + (size_t)p * acc_stride;
        if (M.gate_exps.data && M.up_exps.data) {
            cpu_gemv_seg s{};
            s.w = (const char *)M.gate_exps.data + (size_t)expert * M.gate_exps.plane_bytes;
            s.type = M.gate_exps.type;
            s.K = K;
            s.n_rows = n_ff;
            s.x = x;
            s.x_stride = x_stride;
            s.x8 = x8.data();
            s.xmeta = xmeta.data();
            s.xsumq = xsumq.data();
            s.out = gbuf.data();
            s.out_stride = 1;
            s.alpha = 1.0f;
            cpu_i8_gemv1_chunked(s, nch);
            s.w = (const char *)M.up_exps.data + (size_t)expert * M.up_exps.plane_bytes;
            s.type = M.up_exps.type;
            s.out = ubuf.data();
            cpu_i8_gemv1_chunked(s, nch);
        } else {
            std::fill(gbuf.begin(), gbuf.end(), 0.f);
            std::fill(ubuf.begin(), ubuf.end(), 0.f);
        }
        for (int i = 0; i < n_ff; i++) {
            hbuf[(size_t)i] = cpu_silu(gbuf[(size_t)i]) * ubuf[(size_t)i];
        }
        quant_row_1(hbuf.data(), n_ff, h8.data(), hmeta.data(), hsumq.data());
        if (M.down_raw != nullptr && M.down_row_bytes != 0
            && (M.down_exps.type == GGML_TYPE_Q5_1 || M.down_exps.type == GGML_TYPE_Q8_0)) {
            const char * w = (const char *)M.down_raw + (size_t)expert * M.down_exps.plane_bytes;
            if (M.down_exps.type == GGML_TYPE_Q5_1) {
                cpu_q5_1_down_grouped(w, M.down_row_bytes, h8.data(), hmeta.data(), hsumq.data(), 1, 1, K, n_ff, out,
                                      acc_stride, nullptr);
            } else {
                cpu_q8_0_down_grouped(w, M.down_row_bytes, h8.data(), hmeta.data(), hsumq.data(), 1, 1, K, n_ff, out,
                                      acc_stride, nullptr);
            }
        } else if (M.down_i8 && M.down_sc) {
            cpu_q4_down_grouped(M.down_i8 + (size_t)expert * (size_t)M.down_N * (size_t)M.down_K,
                                M.down_sc + (size_t)expert * (size_t)M.down_N * (size_t)(M.down_K / 32), h8.data(),
                                hmeta.data(), hsumq.data(), 1, 1, K, n_ff, out, acc_stride, nullptr);
        } else {
            std::memset(out, 0, (size_t)K * sizeof(float));
        }
    }
    if (cmd) {
        const double e = cm_ms();
        si::logf("[q4cmd] pairs=%d xq=%.3f per_pair=%.3f tot=%.3f ms\n", n_pairs, cm_xq - cm0,
                (e - cm_xq) / std::max(1, n_pairs), e - cm0);
    }
}

// ---- the weighted reduction -----------------------------------------------------
void cpu_moe_reduce(const float * acc, const float * wts, int top_k, int n_tok, int n_embd, int acc_stride, float * out,
                    int out_stride) {
    par(n_tok * n_embd, [&](int i) {
        const int t = i / n_embd;
        const int e = i - t * n_embd;
        double a = 0;
        for (int j = 0; j < top_k; j++) {
            const size_t pr = (size_t) t * top_k + j;
            a += (double) wts[pr] * acc[pr * (size_t) acc_stride + e];
        }
        out[(size_t) t * out_stride + e] += (float) a;
    });
}

// ---- the shared expert's sigmoid gate, and adding both halves ------------------
void cpu_moe_epilogue(const float * x, int x_stride, const void * gate, uint32_t gtype, int n_tok, int n_embd,
                      const float * shared, int sh_stride, float * out, int out_stride) {
    par(n_tok, [&](int t) {
        const float * xr = x + (size_t) t * x_stride;
        float g = 1.f;
        if (gate) {
            double a = 0;
            for (int k = 0; k < n_embd; k++) {
                a += (double) moe_rd_elem(gtype, (const char *) gate, 0, k) * (double) xr[k];
            }
            g = cpu_sigmoid((float) a);
        }
        for (int e = 0; e < n_embd; e++) {
            out[(size_t) t * out_stride + e] += g * shared[(size_t) t * sh_stride + e];
        }
    });
}

} // namespace si
