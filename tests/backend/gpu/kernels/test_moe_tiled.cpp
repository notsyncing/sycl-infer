// Hermetic oracle for the tiled prefill expert GEMM (`moe_tiled.{h,cpp}`).
//
// Its only coverage used to be the 35B end-to-end prefill, which can only say
// "the text is wrong" - and the kernel is almost entirely wiring: it reads the
// native GGUF blocks where they lie (a CSR pair table picks the expert and the
// activation row), unpacks one 32-value group per k-step into SLM, and writes
// `pair[p] * out_stride + column`.  An unpack or an index mistake is invisible
// in an aggregate but is exactly what this test localises.
//
// Oracle: `quant.h`'s own dequantizer (the engine's block layout, and the
// packing the kernel hand-rolls in `q4k_scale_min`) dotted in double against
// the int8 activation times the f16 per-32-group scale that
// `moe_actq_launch` actually produced, for the exact (expert, pair, row) the
// kernel writes.
//
// Why the numbers are powers of two: the super-block d/dmin are drawn from
// {2^-10, 2^-11} and every activation 32-group is seeded with +-127 so
// `moe_actq_launch` resolves its scale to exactly 2^-10.  Every weight, every
// activation value and every partial sum is then exactly representable in
// fp32, so the double reference and the kernel dot agree to 0 and a nonzero
// error is an unpacking/indexing fault rather than the summation order of a
// K=2048 fp32 dot (a random f16 d/dmin alone puts ~2.5e-6 of pure accumulation
// noise on that comparison, which would make the 2e-6 gate meaningless).
//
// What is covered: Q4_K gate (top_k > 0, no gate), Q4_K up (top_k > 0, gate
// non-null, written in place), Q4_K down (top_k == 0) and Q5_K down; a CSR
// with an uneven pair split (40 / 4 / 4), an expert with zero pairs, an expert
// past `n_active[0]`, a non-resident (slot -1) expert, a non-identity
// slot_map, `pair[]` as a permutation, padded lanes past `np` (they must not
// write, checked with sentinel guard rows) and both tile shapes the audit
// flagged: a short tail (4 and 15 pairs) and two tiles (33, 40 pairs).
//
// Usage: ./test_moe_tiled            (add 'time' to repeat the T-MAC/s smoke)

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "kernels.h"
#include "common/env.h"
#include "device/device_profile.h"
#include "moe_tiled.h"
#include "quant.h"

using namespace si;
using namespace sycl;

namespace {

constexpr float kSentinel = -12345.25f;
constexpr int kGuard = 8; // sentinel rows before and after the output
int g_fails = 0;

// The inverse of quant.h's get_scale_min_k4, for the eight 32-value sub-blocks
// of one super-block.  Packing here and decoding through quant.h is what keeps
// the test independent of the kernel's own six-bit unpacker.
void pack_scales(const int sc[8], const int mn[8], uint8_t q[12]) {
    for (int j = 0; j < 4; j++) {
        q[j + 0] = (uint8_t)((sc[j + 0] & 63) | ((sc[j + 4] >> 4) << 6));
        q[j + 4] = (uint8_t)((mn[j + 0] & 63) | ((mn[j + 4] >> 4) << 6));
        q[j + 8] = (uint8_t)((sc[j + 4] & 15) | ((mn[j + 4] & 15) << 4));
    }
}

// One expert bank: `n_slots` slots of `N` rows, each row `K/256` GGUF blocks.
// `slot_stride` is deliberately not `N * rb`, so a kernel that ignores it (or
// assumes slots are contiguous) is caught.
struct bank {
    uint32_t type = 12;
    int K = 0;
    int N = 0;
    int n_slots = 0;
    size_t rb = 0;           // bytes per output row (ggml_row_bytes)
    size_t slot_stride = 0;  // bytes per expert slot
    std::vector<char> host;
    std::vector<float> w; // [slot][row][K], quant.h's own dequantization
    void * dev = nullptr;

    float weight(int slot, int row, int k) const { return w[((size_t)slot * N + row) * K + k]; }
};

bank make_bank(queue & q, uint32_t type, int K, int N, int n_slots, uint32_t seed) {
    bank b;
    b.type = type;
    b.K = K;
    b.N = N;
    b.n_slots = n_slots;
    const int bs = (type == 12) ? (int)sizeof(block_q4_K)
                   : (type == 13) ? (int)sizeof(block_q5_K)
                   : (type == 14) ? (int)sizeof(block_q6_K)
                   : (type == 7)  ? (int)sizeof(block_q5_1)
                                  : (int)sizeof(block_q8_0);
    const bool g32 = (type == 7 || type == 8);
    const int nsb = g32 ? K / 32 : K / 256;
    b.rb = (size_t)nsb * bs;
    b.slot_stride = (size_t)N * b.rb + 64;
    b.host.assign((size_t)n_slots * b.slot_stride, 0);

    std::mt19937 rng(seed);
    const uint16_t dpow[2] = {ggml_float_to_half(ldexpf(1.f, -10)), ggml_float_to_half(ldexpf(1.f, -11))};
    int bad_pack = 0;
    for (int s = 0; s < n_slots; s++) {
        for (int r = 0; r < N; r++) {
            for (int sb = 0; sb < nsb; sb++) {
                char * blk = b.host.data() + (size_t)s * b.slot_stride + (size_t)r * b.rb + (size_t)sb * bs;
                const uint16_t d = dpow[rng() & 1];
                if (type == 7) {
                    // Q5_1 group block: f16 d, f16 m, 4B qh bits, 16B nibbles.
                    const float mf = ((rng() & 1) ? -1.f : 1.f) * ldexpf(1.f, -10);
                    const uint16_t m = ggml_float_to_half(mf);
                    std::memcpy(blk + 0, &d, 2);
                    std::memcpy(blk + 2, &m, 2);
                    for (int i = 0; i < 20; i++) blk[4 + i] = (char)(rng() & 0xFF);
                    continue;
                }
                if (type == 8) {
                    // Q8_0 group block: f16 d, 32 signed int8 values.
                    std::memcpy(blk + 0, &d, 2);
                    for (int i = 0; i < 32; i++) blk[2 + i] = (char)((int)(rng() % 255) - 127);
                    continue;
                }
                if (type == 14) {
                    // Q6_K: ql[128] +0, qh[64] +128, int8 scales[16] +192, f16 d +208.
                    for (int i = 0; i < 192; i++) blk[i] = (char)(rng() & 0xFF);
                    for (int j = 0; j < 16; j++) blk[192 + j] = (char)((int)(rng() % 61) - 30); // never 0
                    std::memcpy(blk + 208, &d, 2);
                    continue;
                }
                const uint16_t dm = dpow[rng() & 1];
                std::memcpy(blk + 0, &d, 2);
                std::memcpy(blk + 2, &dm, 2);
                int sc[8], mn[8];
                for (int j = 0; j < 8; j++) {
                    sc[j] = 1 + (int)(rng() % 63); // never 0: no all-zero group
                    mn[j] = (int)(rng() % 64);
                }
                uint8_t scales[12];
                pack_scales(sc, mn, scales);
                std::memcpy(blk + 4, scales, 12);
                for (int j = 0; j < 8; j++) {
                    uint8_t gs = 0, gm = 0;
                    get_scale_min_k4(j, scales, &gs, &gm);
                    if (gs != (uint8_t)sc[j] || gm != (uint8_t)mn[j]) bad_pack++;
                }
                const int qs_off = (type == 12) ? 16 : 48;
                for (int i = 0; i < 128; i++) blk[qs_off + i] = (char)(rng() & 0xFF);
                if (type == 13) {
                    for (int i = 0; i < 32; i++) blk[16 + i] = (char)(rng() & 0xFF);
                }
            }
        }
    }
    if (bad_pack) {
        printf("test bug: pack_scales/get_scale_min_k4 disagree on %d sub-blocks\n", bad_pack);
        g_fails++;
    }

    b.w.assign((size_t)n_slots * N * K, 0.f);
    std::vector<float> tmp(256);
    for (int s = 0; s < n_slots; s++) {
        for (int r = 0; r < N; r++) {
            for (int sb = 0; sb < nsb; sb++) {
                const char * blk =
                    b.host.data() + (size_t)s * b.slot_stride + (size_t)r * b.rb + (size_t)sb * bs;
                if (type == 12) {
                    dequantize_block_q4_K((const block_q4_K *)blk, tmp.data());
                } else if (type == 13) {
                    dequantize_block_q5_K((const block_q5_K *)blk, tmp.data());
                } else if (type == 14) {
                    dequantize_block_q6_K((const block_q6_K *)blk, tmp.data());
                } else if (type == 7) {
                    dequantize_block_q5_1((const block_q5_1 *)blk, tmp.data());
                } else {
                    dequantize_block_q8_0((const block_q8_0 *)blk, tmp.data());
                }
                const int nval = g32 ? 32 : 256;
                std::memcpy(&b.w[((size_t)s * N + r) * K + sb * nval], tmp.data(),
                            (size_t)nval * sizeof(float));
            }
        }
    }
    b.dev = malloc_device(b.host.size(), q);
    q.memcpy(b.dev, b.host.data(), b.host.size()).wait();
    return b;
}

// int8 activation plus its f16 per-32-group scale, produced by the engine's
// own quantizer so the test does not restate its rounding.
struct activation {
    int n_rows = 0;
    int K = 0;
    std::vector<int8_t> xq;
    std::vector<uint16_t> asa;
    std::vector<float> xs;
    int8_t * d_xq = nullptr;
    uint16_t * d_asa = nullptr;
    float * d_xs = nullptr;
};

activation make_activation(queue & q, int n_rows, int K, uint32_t seed) {
    const float kQ = ldexpf(1.f, -10); // 2^-10
    std::mt19937 rng(seed);
    std::vector<float> x((size_t)n_rows * K);
    for (auto & v : x) v = (float)((int)(rng() % 255) - 127) * kQ;
    // Force the group maximum to exactly 127*2^-10, so moe_actq_launch's
    // `mx / 127` is exactly 2^-10 and the scale's f16 store is exact.
    for (int r = 0; r < n_rows; r++) {
        for (int g = 0; g < K / 32; g++) {
            const int at = g * 32 + (int)(rng() % 32);
            x[(size_t)r * K + at] = ((rng() & 1) ? 127.f : -127.f) * kQ;
        }
    }
    float * d_x = malloc_device<float>(x.size(), q);
    float * d_xs = malloc_device<float>((size_t)n_rows * (K / 32), q);
    q.memcpy(d_x, x.data(), x.size() * sizeof(float)).wait();

    activation a;
    a.n_rows = n_rows;
    a.K = K;
    a.xq.resize((size_t)n_rows * K);
    a.asa.resize((size_t)n_rows * (K / 32));
    a.xs.resize((size_t)n_rows * (K / 32));
    a.d_xq = malloc_device<int8_t>(a.xq.size(), q);
    a.d_asa = malloc_device<uint16_t>(a.asa.size(), q);
    a.d_xs = d_xs;
    moe_actq_launch(q, d_x, K, n_rows, K, a.d_xq, a.d_asa, d_xs);
    q.memcpy(a.xq.data(), a.d_xq, a.xq.size()).wait();
    q.memcpy(a.asa.data(), a.d_asa, a.asa.size() * sizeof(uint16_t)).wait();
    q.memcpy(a.xs.data(), d_xs, a.xs.size() * sizeof(float)).wait();
    free(d_x, q);

    int bad = 0;
    for (uint16_t bits : a.asa) {
        if (ggml_half_to_float(bits) != kQ) bad++;
    }
    printf("activation %dx%d: %s (%d group scales != 2^-10)\n", n_rows, K, bad ? "FAIL" : "OK  ", bad);
    if (getenv("MOE_TILED_ROWDUMP")) {
        for (int r = 0; r < n_rows; r++) {
            long nz = 0;
            for (int k = 0; k < K; k++) nz += a.xq[(size_t)r * K + k] != 0;
            printf("  act row %2d: nz=%4ld xq0=%4d asa0=%.6g\n", r, nz, (int)a.xq[(size_t)r * K],
                   (double)ggml_half_to_float(a.asa[(size_t)r * (K / 32)]));
        }
    }
    if (bad) g_fails++;
    return a;
}

struct csr {
    int n_expert = 0;
    int n_pairs = 0;
    int n_active = 0;
    int n_act_max = 0;
    int top_k = 0;
    std::vector<int32_t> off, pair, active, slot_map;
};

struct dcsr {
    int32_t *off = nullptr, *pair = nullptr, *active = nullptr, *nact = nullptr, *slot = nullptr;
};

dcsr upload_csr(queue & q, const csr & c) {
    dcsr d;
    d.off = malloc_device<int32_t>(c.n_expert + 1, q);
    d.pair = malloc_device<int32_t>(c.n_pairs > 0 ? c.n_pairs : 1, q);
    d.active = malloc_device<int32_t>(c.n_act_max > 0 ? c.n_act_max : 1, q);
    d.nact = malloc_device<int32_t>(1, q);
    d.slot = malloc_device<int32_t>(c.n_expert, q);
    std::vector<int32_t> act((size_t)std::max(c.n_act_max, 1), 0);
    for (size_t i = 0; i < c.active.size(); i++) act[i] = c.active[i];
    const int32_t na = c.n_active;
    q.memcpy(d.off, c.off.data(), (c.n_expert + 1) * sizeof(int32_t));
    q.memcpy(d.pair, c.pair.data(), c.n_pairs * sizeof(int32_t));
    q.memcpy(d.active, act.data(), act.size() * sizeof(int32_t));
    q.memcpy(d.nact, &na, sizeof(int32_t));
    q.memcpy(d.slot, c.slot_map.data(), c.n_expert * sizeof(int32_t));
    q.wait();
    return d;
}

// `n_active` lets a case stop the active list early (the kernel's
// `ia >= n_active[0]` guard); `n_act_max` is the grid size, so it stays at the
// full non-empty expert count.
csr make_csr(const std::vector<int> & sizes, int top_k, std::vector<int32_t> slot_map, uint32_t seed,
             int n_active = -1) {
    csr c;
    c.n_expert = (int)sizes.size();
    c.top_k = top_k;
    c.slot_map = std::move(slot_map);
    c.off.assign((size_t)c.n_expert + 1, 0);
    for (int e = 0; e < c.n_expert; e++) c.off[e + 1] = c.off[e] + sizes[e];
    c.n_pairs = c.off[(size_t)c.n_expert];
    c.pair.resize((size_t)c.n_pairs);
    std::iota(c.pair.begin(), c.pair.end(), 0);
    // pair[] is a permutation: the CSR position and the output row are then
    // unrelated, which is what makes a `pair[]`-vs-`rows[]` mix-up visible.
    std::shuffle(c.pair.begin(), c.pair.end(), std::mt19937(seed));
    for (int e = 0; e < c.n_expert; e++) {
        if (sizes[e] > 0) c.active.push_back(e);
    }
    c.n_active = n_active < 0 ? (int)c.active.size() : n_active;
    c.n_act_max = (int)c.active.size();
    return c;
}

float silu_ref(float x) { return x / (1.0f + std::exp(-x)); }

// Launch one projection, then compare every row it owns against the scalar
// reference in double, every row it does not own against the pre-launch
// buffer, and every guard row against the sentinel.
void run_projection(const char * what, queue & q, const bank & b, const csr & c, const activation & act,
                    float * d_out_base, int out_stride, float * d_gate, int kind = 0, int bm_env = 0,
                    const std::vector<int32_t> * tpref = nullptr) {
    const size_t rows = (size_t)c.n_pairs + 2 * kGuard;
    const size_t nfloat = rows * (size_t)out_stride;
    std::vector<float> before(nfloat), after(nfloat);
    q.memcpy(before.data(), d_out_base, nfloat * sizeof(float)).wait();

    float * out = d_out_base + (size_t)kGuard * out_stride;
    dcsr d = upload_csr(q, c);
    float * d_h = nullptr;
    if (kind == 5 || kind == 6) {
        // Reconstruct an f32 hidden tile whose exact quantizer result is act:
        // h = xq * group-scale.  The fused f32-source launcher must then match
        // the same scalar oracle bit-for-bit (same scale, rounding, sum).
        const int gstr = b.K / 32;
        std::vector<float> hv((size_t)act.n_rows * (size_t)b.K);
        for (int r = 0; r < act.n_rows; r++) {
            for (int g = 0; g < gstr; g++) {
                const float sc = ggml_half_to_float(act.asa[(size_t)r * gstr + g]);
                for (int k = 0; k < 32; k++)
                    hv[(size_t)r * (size_t)b.K + (size_t)g * 32 + k] =
                            (float)act.xq[(size_t)r * (size_t)b.K + (size_t)g * 32 + k] * sc;
            }
        }
        d_h = malloc_device<float>(hv.size(), q);
        q.memcpy(d_h, hv.data(), hv.size() * sizeof(float)).wait();
    }
    int32_t * d_tpref = nullptr;
    if (tpref != nullptr) {
        d_tpref = malloc_device<int32_t>(tpref->size(), q);
        q.memcpy(d_tpref, tpref->data(), tpref->size() * sizeof(int32_t)).wait();
    }
    const bool ok = kind == 1
                        ? moe_q5_dp4a_launch(q, b.dev, b.slot_stride, d.slot, d.off, d.pair, d.active, d.nact,
                                             c.n_act_max, act.d_xq, act.d_asa, act.d_xs, out, out_stride, b.K,
                                             b.N, c.top_k, d_gate, bm_env)
                        : kind == 2
                              ? moe_q6_dp4a_launch(q, b.dev, b.slot_stride, d.slot, d.off, d.pair, d.active,
                                                   d.nact, c.n_act_max, act.d_xq, act.d_asa, out, out_stride,
                                                   b.K, b.N, bm_env)
                          : kind == 3
                                ? moe_dpas_down_q5_layer_launch(q, b.dev, b.slot_stride, d.slot, d.off, d.pair,
                                                                d.active, d.nact, c.n_act_max, act.d_xq, act.d_asa,
                                                                out, out_stride, b.K, b.N, c.n_pairs)
                            : kind == 4
                                  ? moe_dpas_down_q6_layer_launch(q, b.dev, b.slot_stride, d.slot, d.off,
                                                                  d.pair, d.active, d.nact, c.n_act_max,
                                                                  act.d_xq, act.d_asa, out, out_stride, b.K, b.N,
                                                                  c.n_pairs)
                              : kind == 5
                                    ? moe_dpas_down_q5_f32_layer_launch(q, b.dev, b.slot_stride, d.slot, d.off,
                                                                        d.pair, d.active, d.nact, c.n_act_max,
                                                                        d_h, b.K, out, out_stride, b.K, b.N,
                                                                        c.n_pairs)
                                : kind == 6
                                      ? moe_dpas_down_q6_f32_layer_launch(q, b.dev, b.slot_stride, d.slot, d.off,
                                                                          d.pair, d.active, d.nact, c.n_act_max,
                                                                          d_h, b.K, out, out_stride, b.K, b.N,
                                                                          c.n_pairs)
                                      : moe_tiled_gemm_launch(q, b.dev, b.slot_stride, d.slot, d.off, d.pair,
                                                              d.active, d.nact, c.n_act_max, act.d_xq,
                                                              act.d_asa, out, out_stride, b.K, b.N, c.top_k,
                                                              b.type, d_gate, -1, d_tpref,
                                                              d_tpref ? tpref->back() : 0);
    q.wait();
    if (d_h) sycl::free(d_h, q);
    if (d_tpref) sycl::free(d_tpref, q);
    q.memcpy(after.data(), d_out_base, nfloat * sizeof(float)).wait();
    if (!ok) {
        printf("%-34s FAIL  launcher declined (K=%d N=%d type=%u)\n", what, b.K, b.N, b.type);
        g_fails++;
        return;
    }

    // Which rows must the kernel write, and what is the value?  The gate
    // (up's in-place operand) is read back from the device so the reference
    // sees the exact bytes the epilogue reads.
    const float * gate_host = nullptr;
    if (d_gate != nullptr) {
        if (d_gate != out) {
            printf("%-34s FAIL  test bug: gate must alias out (in-place)\n", what);
            g_fails++;
            return;
        }
        gate_host = before.data() + (size_t)kGuard * out_stride;
    }
    std::vector<char> written((size_t)c.n_pairs, 0);
    std::vector<float> want((size_t)c.n_pairs * out_stride, 0.f);
    const int gstride = b.K / 32;
    for (int ia = 0; ia < c.n_active; ia++) {
        const int e = c.active[(size_t)ia];
        const int slot = c.slot_map[(size_t)e];
        const int np = c.off[(size_t)e + 1] - c.off[(size_t)e];
        if (slot < 0 || np <= 0) continue; // the kernel retires these whole
        for (int pos = c.off[(size_t)e]; pos < c.off[(size_t)e + 1]; pos++) {
            const int pid = c.pair[(size_t)pos];
            const int prow = c.top_k > 0 ? pid / c.top_k : pid;
            written[(size_t)pid] = 1;
            for (int n = 0; n < b.N; n++) {
                double acc = 0.0;
                for (int k = 0; k < b.K; k++) {
                    const double a = (double)act.xq[(size_t)prow * b.K + k] *
                                     (double)ggml_half_to_float(act.asa[(size_t)prow * gstride + k / 32]);
                    acc += a * (double)b.weight(slot, n, k);
                }
                const size_t o = (size_t)pid * out_stride + n;
                want[o] = gate_host ? (float)(silu_ref(gate_host[o]) * acc) : (float)acc;
            }
        }
    }

    if (getenv("MOE_TILED_ROWDUMP")) {
        for (int pid = 0; pid < c.n_pairs; pid++) {
            printf("  rowdump %-30s pid %2d written %d want0 %11.5g got0 %11.5g\n", what, pid, (int)written[(size_t)pid],
                   (double)want[(size_t)pid * out_stride], (double)after[((size_t)kGuard + pid) * out_stride]);
        }
    }
    double worst = 0.0;
    int worst_pid = -1, worst_n = -1, pad_guard = 0, touched_unowned = -1;
    int n_bad_rows = 0;
    std::vector<int> bad_pids;
    for (int pid = 0; pid < c.n_pairs; pid++) {
        const float * got = &after[((size_t)kGuard + pid) * out_stride];
        const float * pre = &before[((size_t)kGuard + pid) * out_stride];
        if (!written[(size_t)pid]) {
            if (std::memcmp(got, pre, (size_t)out_stride * sizeof(float)) != 0 && touched_unowned < 0) {
                touched_unowned = pid;
            }
            continue;
        }
        double rowmax = 1e-30, rowbad = 0.0;
        for (int n = 0; n < out_stride; n++) rowmax = std::max(rowmax, std::fabs((double)want[(size_t)pid * out_stride + n]));
        for (int n = 0; n < out_stride; n++) {
            const double diff = std::fabs((double)got[n] - (double)want[(size_t)pid * out_stride + n]);
            const double r = diff / rowmax;
            rowbad = std::max(rowbad, r);
            if (r > worst) {
                worst = r;
                worst_pid = pid;
                worst_n = n;
            }
        }
        if (rowbad > 2e-6) {
            n_bad_rows++;
            bad_pids.push_back(pid);
        }
    }
    // Guard rows: a lane whose TM rows are all padding has rows[] == -1, and a
    // write at a negative pid lands here (out points kGuard rows in).
    for (int g = 0; g < kGuard; g++) {
        for (int side = 0; side < 2; side++) {
            const size_t row = side == 0 ? (size_t)g : (size_t)(kGuard + c.n_pairs + g);
            if (memcmp(&after[row * out_stride], &before[row * out_stride], (size_t)out_stride * sizeof(float)) != 0 &&
                pad_guard == 0) {
                pad_guard = side == 0 ? -(g + 1) : (g + 1);
            }
        }
    }

    const bool okc = worst <= 2e-6 && pad_guard == 0 && touched_unowned < 0;
    if (!okc) g_fails++;
    printf("%-34s %s  max|d|/rowmax=%.2e", what, okc ? "OK  " : "FAIL", worst);
    if (worst > 2e-6) printf(" (pair %d col %d)", worst_pid, worst_n);
    if (touched_unowned >= 0) printf(" [wrote unowned pair %d]", touched_unowned);
    if (pad_guard != 0) printf(" [pad wrote guard row %d]", pad_guard);
    printf("\n");
    if (worst > 2e-6) {
        printf("   bad rows %d:", n_bad_rows);
        for (int p : bad_pids) printf(" %d", p);
        printf("\n");
    }

    // When a row disagrees, ask *what* the kernel computed: try every expert
    // slot and every plausible activation row (pair id, pair/top_k, CSR
    // position, position/top_k) and report the one that reproduces the bytes.
    if (!okc && worst_pid >= 0) {
        const int pid = worst_pid;
        int pos = -1, own_e = -1;
        for (int e = 0; e < c.n_expert; e++) {
            for (int p = c.off[(size_t)e]; p < c.off[(size_t)e + 1]; p++) {
                if (c.pair[(size_t)p] == pid) {
                    pos = p;
                    own_e = e;
                }
            }
        }
        double rowmax = 1e-30;
        for (int n = 0; n < out_stride; n++)
            rowmax = std::max(rowmax, std::fabs((double)want[(size_t)pid * out_stride + n]));
        printf("   pair %d: expert %d pos %d prow %d rowmax %.4g  want[0..3] %.4g %.4g %.4g %.4g  got %.4g %.4g %.4g %.4g\n",
               pid, own_e, pos, c.top_k > 0 ? pid / c.top_k : pid, rowmax, (double)want[(size_t)pid * out_stride + 0],
               (double)want[(size_t)pid * out_stride + 1], (double)want[(size_t)pid * out_stride + 2],
               (double)want[(size_t)pid * out_stride + 3], (double)after[((size_t)kGuard + pid) * out_stride + 0],
               (double)after[((size_t)kGuard + pid) * out_stride + 1], (double)after[((size_t)kGuard + pid) * out_stride + 2],
               (double)after[((size_t)kGuard + pid) * out_stride + 3]);
        for (int b0 = 0; b0 < b.N; b0 += 256) {
            const int b1 = std::min(b0 + 256, b.N);
            double mx = 0.0;
            int cnt = 0;
            for (int n = b0; n < b1; n++) {
                const double r = std::fabs((double)after[((size_t)kGuard + pid) * out_stride + n] -
                                           (double)want[(size_t)pid * out_stride + n]) /
                                 rowmax;
                mx = std::max(mx, r);
                cnt += r > 2e-6;
            }
            printf("   cols %4d..%4d: max %.2e bad %d\n", b0, b1 - 1, mx, cnt);
        }
        {
            int bp = -1;
            double bv = 1e30;
            for (int pid2 = 0; pid2 < c.n_pairs; pid2++) {
                double mx = 0.0;
                for (int n = 0; n < out_stride; n++) {
                    mx = std::max(mx, std::fabs((double)after[((size_t)kGuard + pid) * out_stride + n] -
                                                (double)want[(size_t)pid2 * out_stride + n]) /
                                           rowmax);
                }
                if (mx < bv) {
                    bv = mx;
                    bp = pid2;
                }
            }
            printf("   best want row: %d -> %.2e\n", bp, bv);
        }
        double best = 1e30;
        int be = -1, bmode = -1;
        for (int e2 = 0; e2 < c.n_expert; e2++) {
            const int s2 = c.slot_map[(size_t)e2];
            if (s2 < 0) continue;
            for (int mode = 0; mode < 4; mode++) {
                const int pr2 = mode == 0 ? (c.top_k > 0 ? pid / c.top_k : pid)
                                : mode == 1 ? pid
                                : mode == 2 ? pos
                                            : (c.top_k > 0 ? pos / c.top_k : pos);
                if (pr2 < 0 || pr2 >= act.n_rows) continue;
                double mx = 0.0;
                for (int n = 0; n < out_stride; n++) {
                    double acc = 0.0;
                    for (int k = 0; k < b.K; k++) {
                        acc += (double)act.xq[(size_t)pr2 * b.K + k] *
                               (double)ggml_half_to_float(act.asa[(size_t)pr2 * gstride + k / 32]) *
                               (double)b.weight(s2, n, k);
                    }
                    const double v =
                        gate_host ? (double)(silu_ref(gate_host[(size_t)pid * out_stride + n]) * acc) : acc;
                    mx = std::max(mx, std::fabs((double)after[((size_t)kGuard + pid) * out_stride + n] - v) / rowmax);
                }
                if (mx < best) {
                    best = mx;
                    be = e2;
                    bmode = mode;
                }
            }
        }
        static const char * modes[] = {"pair/top_k", "pair", "pos", "pos/top_k"};
        printf("   best match: expert %d, prow=%s -> %.2e\n", be, bmode >= 0 ? modes[bmode] : "?", best);
    }
}

// T-MAC/s smoke: a large-enough grid that the number means something.  No
// reference here - correctness is the checks above.
void time_tiled(queue & q, const char * what, const bank & b, int n_expert, int pairs_per_expert,
                const activation & act, float * d_out, int out_stride, int top_k, int reps) {
    csr c;
    c.n_expert = n_expert;
    c.top_k = top_k;
    c.slot_map.resize((size_t)n_expert);
    for (int e = 0; e < n_expert; e++) c.slot_map[(size_t)e] = e % b.n_slots;
    c.off.assign((size_t)n_expert + 1, 0);
    for (int e = 0; e < n_expert; e++) c.off[(size_t)e + 1] = c.off[(size_t)e] + pairs_per_expert;
    c.n_pairs = c.off[(size_t)n_expert];
    c.pair.resize((size_t)c.n_pairs);
    std::iota(c.pair.begin(), c.pair.end(), 0);
    for (int e = 0; e < n_expert; e++) c.active.push_back(e);
    c.n_active = n_expert;
    c.n_act_max = n_expert;

    dcsr d = upload_csr(q, c);
    for (int i = 0; i < 3; i++) { // warm-up (JIT + caches)
        moe_tiled_gemm_launch(q, b.dev, b.slot_stride, d.slot, d.off, d.pair, d.active, d.nact, c.n_act_max, act.d_xq,
                              act.d_asa, d_out, out_stride, b.K, b.N, top_k, b.type, nullptr);
    }
    q.wait();
    // Pipelined: reps launches behind one wait, so the host submission latency
    // is amortised (the shape a real prefill batch sees).
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; i++) {
        moe_tiled_gemm_launch(q, b.dev, b.slot_stride, d.slot, d.off, d.pair, d.active, d.nact, c.n_act_max, act.d_xq,
                              act.d_asa, d_out, out_stride, b.K, b.N, top_k, b.type, nullptr);
    }
    q.wait();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const double macs = (double)c.n_pairs * b.N * b.K * reps;
    double best_ms = 1e30;
    for (int i = 0; i < 5; i++) { // one launch per wait: submission is inside the sample
        const auto s0 = std::chrono::steady_clock::now();
        moe_tiled_gemm_launch(q, b.dev, b.slot_stride, d.slot, d.off, d.pair, d.active, d.nact, c.n_act_max, act.d_xq,
                              act.d_asa, d_out, out_stride, b.K, b.N, top_k, b.type, nullptr);
        q.wait();
        best_ms = std::min(best_ms,
                           std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count());
    }
    const double single_macs = (double)c.n_pairs * b.N * b.K;
    printf("%-34s %.2f T-MAC/s pipelined / %.2f single  (%d pairs x %d x %d, %d reps, %.1f ms)\n", what,
           macs / (ms * 1e9), single_macs / (best_ms * 1e9), c.n_pairs, b.N, b.K, reps, ms);
}

} // namespace

int main(int argc, char ** argv) {
    const bool do_time = argc > 1 && std::string(argv[1]) == "time";
    try {
        // In-order, like the engine's queues: every buffer here is filled by a
        // memcpy immediately before the launch that reads it, and SYCL 2020's
        // default is out-of-order (a race here silently corrupts the CSR and
        // the activation, which looks exactly like a kernel unpack bug).
        setenv("PF_TEST_ENV_RELOAD", "1", 0);
        queue q{gpu_selector_v, property::queue::in_order()};
        const std::string dev = q.get_device().get_info<info::device::name>();
        printf("device: %s  (local mem %zu B, work-group %zu)\n", dev.c_str(),
               q.get_device().get_info<info::device::local_mem_size>(),
               q.get_device().get_info<info::device::max_work_group_size>());

        // n_embd = 2048, n_ff = 512, i.e. the gate/up shape is [n_ff][n_embd]
        // and the down shape is [n_embd][n_ff].
        const int K_gu = 2048, N_gu = 512;
        const int K_dn = 512, N_dn = 2048;
        const bank bank_gate = make_bank(q, 12, K_gu, N_gu, 3, 11);
        const bank bank_up = make_bank(q, 12, K_gu, N_gu, 3, 12);
        const bank bank_dn4 = make_bank(q, 12, K_dn, N_dn, 3, 13);
        const bank bank_dn5 = make_bank(q, 13, K_dn, N_dn, 3, 14);
        const bank bank_dn6 = make_bank(q, 14, K_dn, N_dn, 3, 15);
        const bank bank_gate5 = make_bank(q, 13, K_gu, N_gu, 3, 16);
        const bank bank_up5 = make_bank(q, 13, K_gu, N_gu, 3, 17);
        printf("banks: Q4_K %dx%d (%.2f MiB), Q5_K %dx%d (%.2f MiB)\n", N_gu, K_gu,
               bank_gate.host.size() / 1048576.0, N_dn, K_dn, bank_dn5.host.size() / 1048576.0);

        const int top_k = 2;
        const activation act_gu = make_activation(q, 48 / top_k, K_gu, 21); // 48 pairs, 24 tokens
        const activation act_dn = make_activation(q, 48, K_dn, 22);          // one row per pair

        // ---- the main CSR: 40 / 4 / 4 pairs, non-identity slots.
        // 40 is two tiles (32 + 8); 4 is a short tail.  pair[] is a
        // permutation, so the output row and the CSR position are unrelated.
        const csr c_main = make_csr({40, 4, 4}, top_k, {2, 0, 1}, 31);
        // The up projection reads a different bank through a different slot
        // map, so a slot mix-up between the two calls cannot cancel out.
        const csr c_up = make_csr({40, 4, 4}, top_k, {1, 2, 0}, 31);
        // The down projection indexes its activation by pair id (top_k == 0),
        // because the engine quantizes one row per routed pair for it.
        const csr c_down = make_csr({40, 4, 4}, 0, {2, 0, 1}, 31);

        const size_t rows = (size_t)c_main.n_pairs + 2 * kGuard;
        float * d_gu = malloc_device<float>(rows * (size_t)N_gu, q);
        float * d_dn = malloc_device<float>(rows * (size_t)N_dn, q);
        std::vector<float> sent_gu(rows * (size_t)N_gu, kSentinel);
        std::vector<float> sent_dn(rows * (size_t)N_dn, kSentinel);
        auto reset_gu = [&] { q.memcpy(d_gu, sent_gu.data(), sent_gu.size() * sizeof(float)).wait(); };
        auto reset_dn = [&] { q.memcpy(d_dn, sent_dn.data(), sent_dn.size() * sizeof(float)).wait(); };

        // gate into the up buffer's payload, then up in place over it.  The
        // sentinel is not reset between the two: the up epilogue must read the
        // gate output the gate launch just wrote.
        reset_gu();
        run_projection("gate Q4_K top_k>0", q, bank_gate, c_main, act_gu, d_gu, N_gu, nullptr);
        run_projection("up Q4_K top_k>0, gate, in place", q, bank_up, c_up, act_gu, d_gu, N_gu,
                       d_gu + (size_t)kGuard * N_gu);

        reset_gu();
        run_projection("gate Q5_K dp4a top_k>0", q, bank_gate5, c_main, act_gu, d_gu, N_gu, nullptr, 1);
        run_projection("up Q5_K dp4a top_k>0, gate", q, bank_up5, c_up, act_gu, d_gu, N_gu,
                       d_gu + (size_t)kGuard * N_gu, 1);
        reset_dn();
        run_projection("down Q4_K top_k=0", q, bank_dn4, c_down, act_dn, d_dn, N_dn, nullptr);
        reset_dn();
        run_projection("down Q5_K top_k=0", q, bank_dn5, c_down, act_dn, d_dn, N_dn, nullptr);
        reset_dn();
        run_projection("down Q5_K dp4a top_k=0", q, bank_dn5, c_down, act_dn, d_dn, N_dn, nullptr, 1);
        reset_dn();
        run_projection("down Q6_K top_k=0", q, bank_dn6, c_down, act_dn, d_dn, N_dn, nullptr);
        reset_dn();
        run_projection("down Q6_K dp4a top_k=0", q, bank_dn6, c_down, act_dn, d_dn, N_dn, nullptr, 2);
        // BM=32 instantiations (env PF_MOE_Q5_DP4A_BM=32 / PF_MOE_Q6_DP4A_BM=32
        // on A770): the 40-pair expert also covers the two-tile tail.
        reset_gu();
        run_projection("gate Q5_K dp4a BM32", q, bank_gate5, c_main, act_gu, d_gu, N_gu, nullptr, 1, 32);
        reset_dn();
        run_projection("down Q5_K dp4a BM32", q, bank_dn5, c_down, act_dn, d_dn, N_dn, nullptr, 1, 32);
        reset_dn();
        run_projection("down Q6_K dp4a BM32", q, bank_dn6, c_down, act_dn, d_dn, N_dn, nullptr, 2, 32);
        // BN=64/256 tile geometries: narrower/multi-block column loops and the
        // tail expert (40/4/4) at each BM.
        {
            const struct { int bn; int bm; int kind; const char * name; } bncases[] = {
                {64, 64, 1, "down Q5_K dp4a BN64 BM64"},   {64, 32, 2, "down Q6_K dp4a BN64 BM32"},
                {256, 32, 1, "down Q5_K dp4a BN256 BM32"}, {256, 64, 2, "down Q6_K dp4a BN256 BM64"},
            };
            for (const auto & bc : bncases) {
                const std::string sv = std::to_string(bc.bn);
                setenv("PF_MOE_Q5_DP4A_BN", sv.c_str(), 1);
                setenv("PF_MOE_Q6_DP4A_BN", sv.c_str(), 1);
                reset_dn();
                run_projection(bc.name, q, bc.kind == 1 ? bank_dn5 : bank_dn6, c_down, act_dn, d_dn, N_dn,
                               nullptr, bc.kind, bc.bm);
            }
            unsetenv("PF_MOE_Q5_DP4A_BN");
            unsetenv("PF_MOE_Q6_DP4A_BN");
        }

        // Split pair-tile schedule: skewed experts with 3 / 1 / 2 BM=64 pair
        // tiles each (prefix 0,3,4,6); every WG handles exactly one tile and
        // must produce the same rows as the per-expert loop baseline.
        {
            const csr c_skew = make_csr({130, 4, 70}, 0, {0, 1, 2}, 35);
            const activation act_sk = make_activation(q, c_skew.n_pairs, K_dn, 36);
            const size_t rows_sk = (size_t)c_skew.n_pairs + 2 * kGuard;
            float * d_skew = malloc_device<float>(rows_sk * (size_t)N_dn, q);
            std::vector<float> sent_sk(rows_sk * (size_t)N_dn, kSentinel);
            q.memcpy(d_skew, sent_sk.data(), sent_sk.size() * sizeof(float)).wait();
            const std::vector<int32_t> tp = {0, 3, 4, 6};
            run_projection("down Q4_K split tiles skew", q, bank_dn4, c_skew, act_sk, d_skew, N_dn, nullptr,
                           0, 0, &tp);
            free(d_skew, q);
        }

        // A zero-pair expert (33 / 0 / 15: expert 0 is 32+1, expert 2 is a
        // 15-pair tail).  Expert 1 is still in `active[]`, so the kernel's
        // `np <= 0` retire path is the one under test.
        reset_dn();
        const csr c_zero = make_csr({33, 0, 15}, 0, {2, 0, 1}, 32);
        run_projection("down Q4_K 0-pair expert", q, bank_dn4, c_zero, act_dn, d_dn, N_dn, nullptr);

        // Only the first two experts are active: expert 2's four pairs must be
        // left alone even though the grid still has a slot for it.
        reset_dn();
        const csr c_cap = make_csr({40, 4, 4}, 0, {2, 0, 1}, 33, 2);
        run_projection("down Q4_K n_active cuts expert 2", q, bank_dn4, c_cap, act_dn, d_dn, N_dn, nullptr);

        // A non-resident expert (slot -1) contributes nothing.
        reset_dn();
        const csr c_nr = make_csr({40, 4, 4}, 0, {2, -1, 0}, 34);
        run_projection("down Q4_K slot -1 expert", q, bank_dn4, c_nr, act_dn, d_dn, N_dn, nullptr);

        // N8 raw DPAS down kernels: same oracle, including the two-tile/tail
        // expert, zero-pair retire, n_active cap and non-resident slot.
        if (si::dev::has_dpas_for_queue(q)) {
            reset_dn();
            run_projection("down Q5_K dpas raw", q, bank_dn5, c_down, act_dn, d_dn, N_dn, nullptr, 3);
            reset_dn();
            run_projection("down Q6_K dpas raw", q, bank_dn6, c_down, act_dn, d_dn, N_dn, nullptr, 4);
            reset_dn();
            run_projection("down Q5_K dpas 0-pair", q, bank_dn5, c_zero, act_dn, d_dn, N_dn, nullptr, 3);
            reset_dn();
            run_projection("down Q6_K dpas n_active", q, bank_dn6, c_cap, act_dn, d_dn, N_dn, nullptr, 4);
            reset_dn();
            run_projection("down Q5_K dpas slot -1", q, bank_dn5, c_nr, act_dn, d_dn, N_dn, nullptr, 3);
            reset_dn();
            run_projection("down Q5_K dpas f32", q, bank_dn5, c_down, act_dn, d_dn, N_dn, nullptr, 5);
            reset_dn();
            run_projection("down Q6_K dpas f32", q, bank_dn6, c_down, act_dn, d_dn, N_dn, nullptr, 6);
            reset_dn();
            run_projection("down Q5_K dpas f32 cap", q, bank_dn5, c_cap, act_dn, d_dn, N_dn, nullptr, 5);
            reset_dn();
            run_projection("down Q6_K dpas f32 0pair", q, bank_dn6, c_zero, act_dn, d_dn, N_dn, nullptr, 6);
        }

        // ---- 640-dim geometry: Q4_K gate/up with N=640 (partial BN=256 tail
        // column block) and Q5_1/Q8_0 down with K=640 group32 blocks, plus a
        // group32 N=640 tail case.
        {
            const int K3 = 2560, N3 = 640;
            const bank bg = make_bank(q, 12, K3, N3, 3, 71);
            const bank bu = make_bank(q, 12, K3, N3, 3, 72);
            const activation ag = make_activation(q, 48 / top_k, K3, 73);
            const size_t rows3 = (size_t)c_main.n_pairs + 2 * kGuard;
            float * d3g = malloc_device<float>(rows3 * (size_t)N3, q);
            float * d3u = malloc_device<float>(rows3 * (size_t)N3, q);
            std::vector<float> s3(rows3 * (size_t)N3, kSentinel);
            q.memcpy(d3g, s3.data(), s3.size() * sizeof(float)).wait();
            run_projection("gate Q4_K N=640 tail", q, bg, c_main, ag, d3g, N3, nullptr);
            q.memcpy(d3u, s3.data(), s3.size() * sizeof(float)).wait();
            run_projection("gate Q4_K N=640 (for up)", q, bg, c_main, ag, d3u, N3, nullptr);
            run_projection("up Q4_K N=640 tail gate", q, bu, c_up, ag, d3u, N3,
                           d3u + (size_t)kGuard * N3);
            // N tail under a short/empty-expert CSR too (4/0/15 pair split).
            const csr c_tail640 = make_csr({4, 0, 15}, top_k, {2, -1, 0}, 77);
            q.memcpy(d3g, s3.data(), s3.size() * sizeof(float)).wait();
            run_projection("gate Q4_K N=640 0/slot-1", q, bg, c_tail640, ag, d3g, N3, nullptr);
            free(d3g, q); free(d3u, q);

            const int Kd = 640, Nd = 2560;
            const bank bd7 = make_bank(q, 7, Kd, Nd, 3, 74);
            const bank bd8 = make_bank(q, 8, Kd, Nd, 3, 75);
            const activation ad = make_activation(q, 48, Kd, 76);
            const size_t rowsd = (size_t)c_down.n_pairs + 2 * kGuard;
            float * dd7 = malloc_device<float>(rowsd * (size_t)Nd, q);
            float * dd8 = malloc_device<float>(rowsd * (size_t)Nd, q);
            std::vector<float> sd(rowsd * (size_t)Nd, kSentinel);
            q.memcpy(dd7, sd.data(), sd.size() * sizeof(float)).wait();
            run_projection("down Q5_1 K=640", q, bd7, c_down, ad, dd7, Nd, nullptr);
            q.memcpy(dd8, sd.data(), sd.size() * sizeof(float)).wait();
            run_projection("down Q8_0 K=640", q, bd8, c_down, ad, dd8, Nd, nullptr);
            // Group-32 N=640 tail: 5/4/15 pair split, non-resident expert and
            // partial tiles across BM=64.
            const bank bt7 = make_bank(q, 7, Kd, 640, 3, 78);
            const bank bt8 = make_bank(q, 8, Kd, 640, 3, 79);
            const csr c_td = make_csr({5, 4, 15}, 0, {2, -1, 0}, 80);
            const activation at = make_activation(q, 24, Kd, 81);
            const size_t rowst = (size_t)c_td.n_pairs + 2 * kGuard;
            float * dt7 = malloc_device<float>(rowst * 640, q);
            float * dt8 = malloc_device<float>(rowst * 640, q);
            std::vector<float> st(rowst * 640, kSentinel);
            q.memcpy(dt7, st.data(), st.size() * sizeof(float)).wait();
            run_projection("down Q5_1 K=640 N=640 tail", q, bt7, c_td, at, dt7, 640, nullptr);
            q.memcpy(dt8, st.data(), st.size() * sizeof(float)).wait();
            run_projection("down Q8_0 K=640 N=640 tail", q, bt8, c_td, at, dt8, 640, nullptr);
            free(dd7, q); free(dd8, q); free(dt7, q); free(dt8, q);
        }

        // ---- Compact active-pair moe_actq_launch (off/pair/active grid)
        // must match the dense-row quantization bit-for-bit on active pair
        // rows and leave inactive rows untouched.
        {
            const int Kq = 512, nrows = 8;
            std::mt19937 rng(1234);
            std::vector<float> xh((size_t)nrows * Kq);
            for (auto & v : xh) v = ((float)(int)(rng() % 2001) - 1000.f) / 512.f;
            float * dx = malloc_device<float>(xh.size(), q);
            q.memcpy(dx, xh.data(), xh.size() * sizeof(float)).wait();
            const size_t meta = (size_t)nrows * (Kq / 32);
            int8_t * q1 = malloc_device<int8_t>(xh.size(), q);
            int8_t * q2 = malloc_device<int8_t>(xh.size(), q);
            uint16_t * a1 = malloc_device<uint16_t>(meta, q);
            uint16_t * a2 = malloc_device<uint16_t>(meta, q);
            float * x1 = malloc_device<float>(meta, q);
            float * x2 = malloc_device<float>(meta, q);
            std::vector<int8_t> sentq(xh.size(), (int8_t)77);
            std::vector<uint16_t> senda(meta, (uint16_t)0xBEEF);
            std::vector<float> senx(meta, 321.f);
            q.memcpy(q2, sentq.data(), sentq.size()).wait();
            q.memcpy(a2, senda.data(), senda.size() * 2).wait();
            q.memcpy(x2, senx.data(), senx.size() * 4).wait();
            moe_actq_launch(q, dx, Kq, nrows, Kq, q1, a1, x1);
            const std::vector<int32_t> off{0, 3, 3, 5};
            const std::vector<int32_t> pair{4, 1, 0, 3, 2};
            const std::vector<int32_t> active{2, 0};
            int32_t * doff = malloc_device<int32_t>(off.size(), q);
            int32_t * dpair = malloc_device<int32_t>(pair.size(), q);
            int32_t * dact = malloc_device<int32_t>(active.size(), q);
            int32_t * dnact = malloc_device<int32_t>(1, q);
            const int32_t na = 2;
            q.memcpy(doff, off.data(), off.size() * 4).wait();
            q.memcpy(dpair, pair.data(), pair.size() * 4).wait();
            q.memcpy(dact, active.data(), active.size() * 4).wait();
            q.memcpy(dnact, &na, 4).wait();
            moe_actq_launch(q, dx, Kq, 5, Kq, q2, a2, x2, nullptr, nullptr, doff, dpair, dact, dnact, 2);
            std::vector<int8_t> gq(xh.size());
            std::vector<int8_t> dq(xh.size());
            std::vector<uint16_t> ga(meta), da(meta);
            std::vector<float> gx(meta), dxh(meta);
            q.memcpy(gq.data(), q2, gq.size()).wait();
            q.memcpy(dq.data(), q1, dq.size()).wait();
            q.memcpy(ga.data(), a2, ga.size() * 2).wait();
            q.memcpy(da.data(), a1, da.size() * 2).wait();
            q.memcpy(gx.data(), x2, gx.size() * 4).wait();
            q.memcpy(dxh.data(), x1, dxh.size() * 4).wait();
            int badc = 0, untouched_bad = 0;
            std::vector<char> is_act((size_t)nrows, 0);
            for (int pr : pair) {
                is_act[(size_t)pr] = 1;
                for (int k = 0; k < Kq; k++) badc += gq[(size_t)pr * Kq + k] != dq[(size_t)pr * Kq + k];
                for (int g = 0; g < Kq / 32; g++) {
                    badc += ga[(size_t)pr * (Kq / 32) + g] != da[(size_t)pr * (Kq / 32) + g];
                    badc += !(gx[(size_t)pr * (Kq / 32) + g] == dxh[(size_t)pr * (Kq / 32) + g]);
                }
            }
            for (int pr = 0; pr < nrows; pr++) {
                if (is_act[(size_t)pr]) continue;
                for (int k = 0; k < Kq; k++) untouched_bad += gq[(size_t)pr * Kq + k] != sentq[(size_t)pr * Kq + k];
                for (int g = 0; g < Kq / 32; g++) {
                    untouched_bad += ga[(size_t)pr * (Kq / 32) + g] != senda[(size_t)pr * (Kq / 32) + g];
                    untouched_bad += !(gx[(size_t)pr * (Kq / 32) + g] == senx[(size_t)pr * (Kq / 32) + g]);
                }
            }
            const bool okq = badc == 0 && untouched_bad == 0;
            printf("%-34s %s  diffs=%d untouched=%d\n", "compact moe_actq active", okq ? "OK  " : "FAIL", badc,
                   untouched_bad);
            if (!okq) g_fails++;
            free(dx, q); free(q1, q); free(q2, q); free(a1, q); free(a2, q); free(x1, q); free(x2, q);
            free(doff, q); free(dpair, q); free(dact, q); free(dnact, q);
        }

        // ---- T-MAC/s smoke check.  The grid here is larger than the correctness
        // cases (32 experts x 32 pairs, i.e. one full BM tile each, which is what
        // the real routing looks like), so the number is a kernel rate and not a
        // launch-latency measurement.
        {
            const int n_ex = 32, ppe = 32;
            const int t_reps = do_time ? 400 : 100; // 20 leaves the clock ramp in the sample
            activation t_gu = make_activation(q, (n_ex * ppe) / top_k, K_gu, 41);
            activation t_dn = make_activation(q, n_ex * ppe, K_dn, 42);
            float * d_tgu = malloc_device<float>((size_t)(n_ex * ppe) * N_gu, q);
            float * d_tdn = malloc_device<float>((size_t)(n_ex * ppe) * N_dn, q);
            time_tiled(q, "T-MAC/s gate Q4_K", bank_gate, n_ex, ppe, t_gu, d_tgu, N_gu, top_k, t_reps);
            time_tiled(q, "T-MAC/s down Q4_K", bank_dn4, n_ex, ppe, t_dn, d_tdn, N_dn, 0, t_reps);
            time_tiled(q, "T-MAC/s down Q5_K", bank_dn5, n_ex, ppe, t_dn, d_tdn, N_dn, 0, t_reps);
        }
    } catch (const std::exception & e) {
        printf("EXCEPTION: %s\n", e.what());
        return 2;
    }
    if (g_fails) {
        printf("MOE TILED: %d FAILURES\n", g_fails);
    } else {
        printf("all moe_tiled stages OK\n");
    }
    return g_fails ? 1 : 0;
}
