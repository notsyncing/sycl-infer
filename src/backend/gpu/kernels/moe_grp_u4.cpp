// Grouped u4 gate/up GEMM over the resident per-expert u4 bank.
//
// The routed-expert prefill's gate/up used to be one oneDNN u4 matmul per
// (expert, 64-pair tile): at the 35B A3B's density (~40 pairs/expert) that is
// ~190 dispatches per layer-chunk plus a gather, an activation quantize and a
// scatter per tile.  None of that work depends on the expert - the activation
// tile is the same token rows for every expert - so it is hoisted out:
//
//   * one activation quantizer call per layer (act_quant_grp_run), and
//   * one kernel launch over every (active expert, column block) of the layer.
//
// Each workgroup stages one Q4_K row block's u4 plane for its column range in
// K-chunks of 128 values (4 groups), expands the nibbles to int8 in SLM, and
// runs the expert's pairs in BM-row tiles.  The arithmetic is the bank's own
// formula, exactly as the decode GEMV computes it:
//
//     out[m][n] = sum_g sa[m][g] * (step[g][n] * dot(q[g][n], xq[m][g])
//                                   + off[g][n] * sum(xq[m][g]))
//
// with dot() a dp4a over the group's 32 int8 values (q is 0..15, unsigned) and
// sum() the same quantizer's integer group sum (xs).  That is the same
// expression the oneDNN path computes (oneDNN's grouped-scale u4 matmul plus
// the shift(xs) correction), so this is a different accumulation *order*, not
// a different formula.
//
// The bank plane is [N][K/2] u4 (see common/w4.h), so a column's 64 bytes for
// a 128-value K chunk are one cache line and the staging map is
// (column, quarter) so a warp reads eight whole lines.  Staging scales/offs is
// [K/32][N] f16 and therefore already coalesced along n.
//
// One projection per launch: the caller runs gate first and passes its output
// as `gate` to the up launch, which applies silu(gate)*up in place.  Fusing the
// two would double the accumulator count (spills) and the SLM tile for no
// weight-traffic saving.
#include "kernels.h"

#include <cstdio>

#include "common/env.h"
#include "device/device_profile.h"
#include "w4.h" // w4_group_shift (PF_W4_GROUP)
#include "kernel_utils.h"

namespace si {

using namespace sycl;
using namespace si::kd;

namespace {

constexpr int kKC = 128; // K values per staged chunk (4 groups of 32)
constexpr int kKG = kKC / 32;

// First four of the eight u4 values packed in one uint32 (elements 0..3).
inline uint32_t u4_first4(uint32_t v) {
    return (v & 0x0000000Fu) | ((v & 0x000000F0u) << 4) | ((v & 0x00000F00u) << 8) | ((v & 0x0000F000u) << 12);
}
inline uint32_t u4_next4(uint32_t v) {
    return u4_first4(v >> 16); // elements 4..7
}

// Expand one 16-byte group (32 u4 values) to 8 int8 words, in element order.
inline void u4_expand16(const uint8_t * p, uint32_t * w) {
    const uint4 v = *reinterpret_cast<const uint4 *>(p);
    w[0] = u4_first4(v.x());
    w[1] = u4_next4(v.x());
    w[2] = u4_first4(v.y());
    w[3] = u4_next4(v.y());
    w[4] = u4_first4(v.z());
    w[5] = u4_next4(v.z());
    w[6] = u4_first4(v.w());
    w[7] = u4_next4(v.w());
}

// IQ4_XS codebook (common/quant.h kvalues_iq4nl).  A device kernel cannot index
// the host `static const` global reliably, so keep a local copy; the 16 values
// are ggml's fixed int8 table.
inline constexpr int8_t kIq4Codebook[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                            1,    13,   25,  38,  53,  69,  89,  113};

// Expand one 16-byte IQ4_XS index group to 8 int32 words of SIGNED codebook
// bytes, in element order.  The index plane is byte-interleaved exactly like
// the u4 nibble plane (byte k holds elements 2k low-nibble / 2k+1 high-nibble),
// so the same 32-nibble walk gives the codebook value of each element.  The
// result feeds dp4a_s8s8 (the codebook is signed), unlike u4's dp4a_s8u8.
inline void cb4_expand16(const uint8_t * p, uint32_t * w) {
    const uint4 v = *reinterpret_cast<const uint4 *>(p);
    const uint32_t bytes[4] = {v.x(), v.y(), v.z(), v.w()};
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const uint32_t b = bytes[i];
        uint32_t lo01 = (uint32_t)(uint8_t)kIq4Codebook[b & 0xFu] |
                        ((uint32_t)(uint8_t)kIq4Codebook[(b >> 4) & 0xFu] << 8);
        uint32_t lo23 = (uint32_t)(uint8_t)kIq4Codebook[(b >> 8) & 0xFu] |
                        ((uint32_t)(uint8_t)kIq4Codebook[(b >> 12) & 0xFu] << 8);
        uint32_t lo45 = (uint32_t)(uint8_t)kIq4Codebook[(b >> 16) & 0xFu] |
                        ((uint32_t)(uint8_t)kIq4Codebook[(b >> 20) & 0xFu] << 8);
        uint32_t lo67 = (uint32_t)(uint8_t)kIq4Codebook[(b >> 24) & 0xFu] |
                        ((uint32_t)(uint8_t)kIq4Codebook[(b >> 28) & 0xFu] << 8);
        w[2 * i] = lo01 | (lo23 << 16);      // nibbles 8i+0..3
        w[2 * i + 1] = lo45 | (lo67 << 16);  // nibbles 8i+4..7
    }
}

// Hardware f16->f32.  kernel_utils' fast_h2f has a denormal/NaN branch that
// costs ~8 instructions; called 32x per output tile (the step/off factors were
// inside the row*column loop) it dominated the dp4a issue rate in the first
// version: hoisting the factors and using the one-instruction conversion took
// the kernel from 0.32 to (see below) T-MAC/s.
inline float h2f(uint16_t h) {
    sycl::half x;
    __builtin_memcpy((void *)&x, &h, sizeof(x));
    return (float)x;
}

// The expanded-int8 weight tile is stored chunk-major: one uint4 (16 int8) at
// ((gt*8 + col_local*2 + half)*32 + lane).  Lanes are 16 B apart inside a
// chunk, which is the widest conflict-free stride a 16-byte SLM load can have
// (8 lanes fill the 32 banks per cycle).  Storing it column-major instead - the
// obvious layout - puts all 32 lanes on the same four banks (a column's 32 B
// stride is exactly the bank-wrap period) and measured 5.4x slower end to end.
template <int TC>
inline size_t wchunk(int gt, int c, int half, int lane) {
    return (((size_t)(gt * (TC * 2) + c * 2 + half)) * 32 + (size_t)lane) * 16;
}

// BM pair rows per weight pass.  TM = BM / 8 keeps the thread row map
// (8 row-groups x 32 column-groups = 256 threads) true for every BM.
template <int BM, int BN, int TC>
struct shape {
    static constexpr int TM = BM / 8;
    static constexpr size_t slm_bytes = (size_t)kKG * BN * 32     // int8 weight tile
                                        + (size_t)BM * kKC         // int8 activation tile
                                        + 2 * (size_t)kKG * BN * 2 // step + off
                                        + (size_t)BM * kKG * 2      // activation scales
                                        + (size_t)BM * kKG * 4      // activation group sums
                                        + (size_t)BM * 4;           // row table
    static_assert(BM % 8 == 0, "TM = BM/8");
    static_assert(BN == TC * 32, "thread column map must cover BN");
    static constexpr int TX = 256;
};

template <int BM, int BN, int TC, bool CB>
void grp_u4_impl(queue & q, const uint8_t * bank, size_t plane_bytes, const int32_t * slot_map,
                 const int32_t * off,
                 const int32_t * pair, const int32_t * active, const int32_t * n_active, int n_act_max,
                 const int8_t * xq, const uint16_t * asa, const float * xs, float * out, int out_stride, int K,
                  int N, int top_k, const float * gate, int abl, int proj, bool single) {
    constexpr int TM = shape<BM, BN, TC>::TM;
    constexpr int kTX = shape<BM, BN, TC>::TX;
    const int nblk = N / BN;
    const int ng = K / 32;
    const int gs = si::w4_group_shift(); // host value; device code cannot read it
    const int ngw = ng >> gs;
    const size_t rb = (size_t)(K / 2);
    const int nkt = K / kKC;
    const size_t vb = (size_t)N * rb;

    q.submit([&](handler & h) {
        // uint32 element types, not int8_t: a byte accessor makes IGC lower every
        // 4-byte SLM read as four byte inserts (measured ~590 `mov .b` and 297
        // `shr` per group against 256 dp4a, i.e. 0.51 T-MAC/s).  The buffers hold
        // the same bytes; only the accessor's element type changes.
        local_accessor<uint32_t, 1> ws((size_t)kKG * BN * 32 / 4, h);
        local_accessor<uint32_t, 1> as((size_t)BM * kKC / 4, h);
        local_accessor<uint16_t, 1> scs((size_t)kKG * BN, h);
        local_accessor<uint16_t, 1> ofs((size_t)kKG * BN, h);
        local_accessor<uint16_t, 1> asas((size_t)BM * kKG, h);
        local_accessor<float, 1> xss((size_t)BM * kKG, h);
        local_accessor<int32_t, 1> rows(BM, h); // activation row = pair / top_k
        local_accessor<int32_t, 1> pids(BM, h); // output row = the pair id

        h.parallel_for(nd_range<1>((size_t)n_act_max * (size_t)nblk * kTX, kTX), [=](nd_item<1> it) {
            const int gid = (int)it.get_group(0);
            const int ia = gid / nblk;
            const int cb = gid - ia * nblk;
            if (ia >= n_active[0]) {
                return;
            }
            const int e = active[ia];
            const int p_first = off[e];
            const int np = off[e + 1] - p_first;
            if (np <= 0) {
                return;
            }
            // slot_map: the on-demand path packs each selected expert into an LRU
            // slot, so the bank is indexed by slot, not expert id.  A negative
            // slot (not resident, e.g. a tail skip) contributes zero, the same
            // contract as the raw grouped kernel.  nullptr = identity (full
            // residency, slot == expert).
            const int slot = slot_map ? slot_map[e] : e;
            if (slot < 0) {
                return;
            }
            const int tid = (int)it.get_local_id(0);
            const int mg = tid >> 5; // 8 row groups
            const int cg = tid & 31; // 32 column groups
            const int m0 = mg * TM;
            const int c0 = cg * TC;
            const size_t col0 = (size_t)cb * BN;
            const uint8_t * exp = bank + (size_t)slot * plane_bytes;
            const uint8_t * plane = exp + (single ? 0 : (size_t)proj * vb);
            const uint16_t * scl =
                reinterpret_cast<const uint16_t *>(exp + (single ? vb : 2 * vb));
            const uint16_t * ofl = scl + (size_t)ngw * (size_t)(single ? N : 2 * N);

            for (int pt = 0; pt * BM < np; pt++) {
                const int pbase = pt * BM;
                const int nv = (np - pbase < BM) ? (np - pbase) : BM;
                // Only the first `active_rows` rows (a whole number of thread
                // row groups) can be read by a lane that does compute; the
                // rest are never touched, so skip staging them.
                const int active_rows = ((nv + TM - 1) / TM) * TM;
                int rs_tab[TM];
#pragma unroll
                for (int m = 0; m < TM; m++) {
                    const int r = m0 + m;
                    rs_tab[m] = (r < nv) ? r : 0;
                }
                if (tid < BM) {
                    const int pr = (tid < nv) ? pair[p_first + pbase + tid] : -1;
                    pids[tid] = pr;
                    rows[tid] = (pr >= 0) ? (pr / top_k) : -1;
                }
                float acc[TM][TC];
#pragma unroll
                for (int i = 0; i < TM; i++)
#pragma unroll
                    for (int j = 0; j < TC; j++) acc[i][j] = 0.f;

                for (int kc0 = 0; kc0 < K; kc0 += kKC) {
                    // ---- weight staging: (column, quarter) -> one 64 B line
                    const bool do_stage = (abl != 2);
                    for (int i = tid; do_stage && i < BN * 4; i += kTX) {
                        const int col = i >> 2;
                        const int qq = i & 3;
                        const uint8_t * p = plane + (col0 + (size_t)col) * rb + (size_t)(kc0 / 2) + (size_t)qq * 16;
                        uint32_t tmp[8];
                        if constexpr (CB) {
                            cb4_expand16(p, tmp);
                        } else {
                            u4_expand16(p, tmp);
                        }
                        const int lane_l = col / TC; // which thread owns this column
                        const int cl = col - lane_l * TC;
                        *reinterpret_cast<uint4 *>(&ws[wchunk<TC>(qq, cl, 0, lane_l) / 4]) =
                            uint4(tmp[0], tmp[1], tmp[2], tmp[3]);
                        *reinterpret_cast<uint4 *>(&ws[wchunk<TC>(qq, cl, 1, lane_l) / 4]) =
                            uint4(tmp[4], tmp[5], tmp[6], tmp[7]);
                    }
                    // ---- step / off for this chunk
                    for (int i = tid; do_stage && i < kKG * BN; i += kTX) {
                        const int g = i / BN;
                        const int n = i - g * BN;
                        const size_t s = (size_t)((kc0 / 32 + g) >> gs) * (size_t)(single ? N : 2 * N) +
                                         (single ? 0 : (size_t)proj * (size_t)N) + col0 + n;
                        scs[i] = scl[s];
                        ofs[i] = ofl[s];
                    }
                    it.barrier(access::fence_space::local_space);
                    // rows[] is visible after this barrier; the activation
                    // staging below reads it.
                    for (int i = tid; do_stage && i < active_rows * (kKC / 16); i += kTX) {
                        const int m = i / (kKC / 16);
                        const int kk = (i % (kKC / 16)) * 16;
                        uint4 * d = reinterpret_cast<uint4 *>(&as[((size_t)m * kKC + kk) / 4]);
                        const int arow = rows[m];
                        if (arow >= 0) {
                            *d = *reinterpret_cast<const uint4 *>(xq + (size_t)arow * K + kc0 + kk);
                        } else {
                            *d = uint4(0, 0, 0, 0);
                        }
                    }
                    for (int i = tid; do_stage && i < active_rows * kKG; i += kTX) {
                        const int m = i / kKG;
                        const int g = i - m * kKG;
                        const int arow = rows[m];
                        if (arow >= 0) {
                            asas[i] = asa[(size_t)arow * ng + kc0 / 32 + g];
                            xss[i] = xs[(size_t)arow * ng + kc0 / 32 + g];
                        } else {
                            asas[i] = 0;
                            xss[i] = 0.f;
                        }
                    }
                    it.barrier(access::fence_space::local_space);

                    // ---- compute: TM rows x TC columns per thread.  A lane
                    // whose whole row group is padding writes nothing, so skip
                    // its dp4a/fma chain entirely (the barriers are outside).
                    if (m0 < nv) {
                    for (int gt = 0; gt < kKG && abl != 1; gt++) {
                        float stv[TC], ofv[TC];
#pragma unroll
                        for (int c = 0; c < TC; c++) {
                            stv[c] = h2f(scs[gt * BN + c0 + c]);
                            ofv[c] = h2f(ofs[gt * BN + c0 + c]);
                        }
                        float sa[TM], xsr[TM];
#pragma unroll
                        for (int m = 0; m < TM; m++) {
                            sa[m] = h2f(asas[rs_tab[m] * kKG + gt]);
                            xsr[m] = xss[rs_tab[m] * kKG + gt];
                        }
                        int32_t q[TM][TC];
#pragma unroll
                        for (int m = 0; m < TM; m++)
#pragma unroll
                            for (int c = 0; c < TC; c++) q[m][c] = 0;
                        // Two halves of the 32-value group: the activation
                        // row chunk is loaded once as two uint4 per row (the
                        // pair tile is 16-byte aligned per group) instead of
                        // one scalar SLM load per word per row.
                        for (int half = 0; half < 2; half++) {
                            uint32_t avw[TM][4];
#pragma unroll
                            for (int m = 0; m < TM; m++) {
                                const uint4 a4 = vload<uint4, uint32_t>(
                                    &as[rs_tab[m] * (kKC / 4) + gt * 8 + half * 4]);
                                avw[m][0] = a4.x();
                                avw[m][1] = a4.y();
                                avw[m][2] = a4.z();
                                avw[m][3] = a4.w();
                            }
                            uint32_t wv[TC][4];
#pragma unroll
                            for (int c = 0; c < TC; c++) {
                                const uint4 w4 = *reinterpret_cast<const uint4 *>(
                                    &ws[wchunk<TC>(gt, c, half, cg) / 4]);
                                wv[c][0] = w4.x();
                                wv[c][1] = w4.y();
                                wv[c][2] = w4.z();
                                wv[c][3] = w4.w();
                            }
#pragma unroll
                            for (int jj = 0; jj < 4; jj++)
#pragma unroll
                                for (int m = 0; m < TM; m++)
#pragma unroll
                                    for (int c = 0; c < TC; c++)
                                        if constexpr (CB) {
                                            q[m][c] = dp4a_s8s8((int32_t)avw[m][jj],
                                                                (int32_t)wv[c][jj], q[m][c]);
                                        } else {
                                            q[m][c] = dp4a_s8u8((int32_t)avw[m][jj],
                                                                wv[c][jj], q[m][c]);
                                        }
                        }
#pragma unroll
                        for (int m = 0; m < TM; m++)
#pragma unroll
                            for (int c = 0; c < TC; c++)
                                acc[m][c] = sycl::fma(sa[m], stv[c] * (float)q[m][c] + ofv[c] * xsr[m],
                                                      acc[m][c]);
                    }
                    }
                    it.barrier(access::fence_space::local_space);
                }

                // ---- epilogue: pair rows, optional silu(gate)*acc
#pragma unroll
                for (int m = 0; m < TM; m++) {
                    const int rr = m0 + m;
                    if (rr >= nv) {
                        continue;
                    }
                    const int pid = pids[rr];
                    if (pid < 0) {
                        continue;
                    }
                    const size_t o = (size_t)pid * (size_t)out_stride + col0 + c0;
#pragma unroll
                    for (int c = 0; c < TC; c++) {
                        out[o + c] = gate ? silu_f(gate[o + c]) * acc[m][c] : acc[m][c];
                    }
                }
                it.barrier(access::fence_space::local_space);
            }
        });
    });
}


// Fused gate+up prefill: one launch reads the activation tile and both weight
// planes of the fused bank, accumulates gate and up with the exact per-group
// arithmetic of the two single-projection launches, and writes silu(gate)*up
// directly.  Both accumulators stay live across the K loop; the weight tile
// and dp4a temporaries are reused per projection so register pressure stays at
// the single-projection form.  Activation staging/global xq reads happen once
// instead of twice, and the intermediate f32 gate write+read disappears.
template <int BM, int BN, int TC, bool CB>
void grp_u4_fuse_impl(queue & q, const uint8_t * bank, size_t plane_bytes, const int32_t * slot_map,
                      const int32_t * off, const int32_t * pair, const int32_t * active,
                      const int32_t * n_active, int n_act_max, const int8_t * xq, const uint16_t * asa,
                      const float * xs, float * out, int out_stride, int K, int N, int top_k) {
    constexpr int TM = shape<BM, BN, TC>::TM;
    constexpr int kTX = shape<BM, BN, TC>::TX;
    const int nblk = N / BN;
    const int ng = K / 32;
    const int gs = si::w4_group_shift();
    const int ngw = ng >> gs;
    const size_t rb = (size_t)(K / 2);
    const int nkt = K / kKC;
    const size_t vb = (size_t)N * rb;

    q.submit([&](handler & h) {
        local_accessor<uint32_t, 1> wsg((size_t)kKG * BN * 32 / 4, h);
        local_accessor<uint32_t, 1> wsu((size_t)kKG * BN * 32 / 4, h);
        local_accessor<uint32_t, 1> as((size_t)BM * kKC / 4, h);
        local_accessor<uint16_t, 1> scsg((size_t)kKG * BN, h);
        local_accessor<uint16_t, 1> ofsg((size_t)kKG * BN, h);
        local_accessor<uint16_t, 1> scsu((size_t)kKG * BN, h);
        local_accessor<uint16_t, 1> ofsu((size_t)kKG * BN, h);
        local_accessor<uint16_t, 1> asas((size_t)BM * kKG, h);
        local_accessor<float, 1> xss((size_t)BM * kKG, h);
        local_accessor<int32_t, 1> rows(BM, h);
        local_accessor<int32_t, 1> pids(BM, h);

        h.parallel_for(nd_range<1>((size_t)n_act_max * (size_t)nblk * kTX, kTX), [=](nd_item<1> it) {
            const int gid = (int)it.get_group(0);
            const int ia = gid / nblk;
            const int cb = gid - ia * nblk;
            if (ia >= n_active[0]) {
                return;
            }
            const int e = active[ia];
            const int p_first = off[e];
            const int np = off[e + 1] - p_first;
            if (np <= 0) {
                return;
            }
            const int slot = slot_map ? slot_map[e] : e;
            if (slot < 0) {
                return;
            }
            const int tid = (int)it.get_local_id(0);
            const int mg = tid >> 5;
            const int cg = tid & 31;
            const int m0 = mg * TM;
            const int c0 = cg * TC;
            const size_t col0 = (size_t)cb * BN;
            const uint8_t * exp = bank + (size_t)slot * plane_bytes;
            const uint8_t * pg = exp;
            const uint8_t * pu = exp + vb;
            const uint16_t * scl = reinterpret_cast<const uint16_t *>(exp + 2 * vb);
            const uint16_t * ofl = scl + (size_t)ngw * (size_t)(2 * N);

            for (int pt = 0; pt * BM < np; pt++) {
                const int pbase = pt * BM;
                const int nv = (np - pbase < BM) ? (np - pbase) : BM;
                const int active_rows = ((nv + TM - 1) / TM) * TM;
                int rs_tab[TM];
#pragma unroll
                for (int m = 0; m < TM; m++) {
                    const int r = m0 + m;
                    rs_tab[m] = (r < nv) ? r : 0;
                }
                if (tid < BM) {
                    const int pr = (tid < nv) ? pair[p_first + pbase + tid] : -1;
                    pids[tid] = pr;
                    rows[tid] = (pr >= 0) ? (pr / top_k) : -1;
                }
                float accg[TM][TC], accu[TM][TC];
#pragma unroll
                for (int i = 0; i < TM; i++)
#pragma unroll
                    for (int j = 0; j < TC; j++) {
                        accg[i][j] = 0.f;
                        accu[i][j] = 0.f;
                    }
                it.barrier(access::fence_space::local_space);

                auto * wg = wsg.get_multi_ptr<access::decorated::no>().get();
                auto * wu = wsu.get_multi_ptr<access::decorated::no>().get();
                auto * aptr = as.get_multi_ptr<access::decorated::no>().get();
                const auto * scg = scsg.get_multi_ptr<access::decorated::no>().get();
                const auto * ofg = ofsg.get_multi_ptr<access::decorated::no>().get();
                const auto * scu = scsu.get_multi_ptr<access::decorated::no>().get();
                const auto * ofu = ofsu.get_multi_ptr<access::decorated::no>().get();
                const auto * asp = asas.get_multi_ptr<access::decorated::no>().get();
                const auto * xsp = xss.get_multi_ptr<access::decorated::no>().get();

                for (int kc0 = 0; kc0 < K; kc0 += kKC) {
                    for (int i = tid; i < BN * 4; i += kTX) {
                        const int col = i >> 2;
                        const int qq = i & 3;
                        const int lane_l = col / TC;
                        const int cl = col - lane_l * TC;
                        const uint8_t * p = pg + (col0 + (size_t)col) * rb + (size_t)(kc0 / 2) + (size_t)qq * 16;
                        uint32_t tmp[8];
                        if constexpr (CB) {
                            cb4_expand16(p, tmp);
                        } else {
                            u4_expand16(p, tmp);
                        }
                        *reinterpret_cast<uint4 *>(&wg[wchunk<TC>(qq, cl, 0, lane_l) / 4]) =
                            uint4(tmp[0], tmp[1], tmp[2], tmp[3]);
                        *reinterpret_cast<uint4 *>(&wg[wchunk<TC>(qq, cl, 1, lane_l) / 4]) =
                            uint4(tmp[4], tmp[5], tmp[6], tmp[7]);
                        p = pu + (col0 + (size_t)col) * rb + (size_t)(kc0 / 2) + (size_t)qq * 16;
                        if constexpr (CB) {
                            cb4_expand16(p, tmp);
                        } else {
                            u4_expand16(p, tmp);
                        }
                        *reinterpret_cast<uint4 *>(&wu[wchunk<TC>(qq, cl, 0, lane_l) / 4]) =
                            uint4(tmp[0], tmp[1], tmp[2], tmp[3]);
                        *reinterpret_cast<uint4 *>(&wu[wchunk<TC>(qq, cl, 1, lane_l) / 4]) =
                            uint4(tmp[4], tmp[5], tmp[6], tmp[7]);
                    }
                    for (int i = tid; i < kKG * BN; i += kTX) {
                        const int g = i / BN;
                        const int n = i - g * BN;
                        const size_t s = (size_t)((kc0 / 32 + g) >> gs) * (size_t)(2 * N) + col0 + n;
                        scsg[i] = scl[s];
                        ofsg[i] = ofl[s];
                        scsu[i] = scl[s + N];
                        ofsu[i] = ofl[s + N];
                    }
                    for (int i = tid; i < active_rows * (kKC / 16); i += kTX) {
                        const int m = i / (kKC / 16);
                        const int kk = (i % (kKC / 16)) * 16;
                        uint4 * d = reinterpret_cast<uint4 *>(&aptr[((size_t)m * kKC + kk) / 4]);
                        const int arow = rows[m];
                        if (arow >= 0) {
                            *d = *reinterpret_cast<const uint4 *>(xq + (size_t)arow * K + kc0 + kk);
                        } else {
                            *d = uint4(0, 0, 0, 0);
                        }
                    }
                    for (int i = tid; i < active_rows * kKG; i += kTX) {
                        const int m = i / kKG;
                        const int g = i - m * kKG;
                        const int arow = rows[m];
                        if (arow >= 0) {
                            asas[i] = asa[(size_t)arow * ng + kc0 / 32 + g];
                            xss[i] = xs[(size_t)arow * ng + kc0 / 32 + g];
                        } else {
                            asas[i] = 0;
                            xss[i] = 0.f;
                        }
                    }
                    it.barrier(access::fence_space::local_space);

                    // A lane whose whole row group is padding writes no output;
                    // skip its dp4a/fma work (staging above and barriers stay
                    // uniform).  The activation half-group is loaded once as a
                    // uint4 per row and shared by the gate and up projections
                    // (and its scale/sum read once) instead of reloading it from
                    // SLM in each projection.
                    if (m0 < nv) {
                    for (int gt = 0; gt < kKG; gt++) {
                        float stg[TC], offg[TC], stu[TC], offu[TC];
#pragma unroll
                        for (int c = 0; c < TC; c++) {
                            stg[c] = h2f(scg[gt * BN + c0 + c]);
                            offg[c] = h2f(ofg[gt * BN + c0 + c]);
                            stu[c] = h2f(scu[gt * BN + c0 + c]);
                            offu[c] = h2f(ofu[gt * BN + c0 + c]);
                        }
                        float sa[TM], xsr[TM];
#pragma unroll
                        for (int m = 0; m < TM; m++) {
                            sa[m] = h2f(asp[rs_tab[m] * kKG + gt]);
                            xsr[m] = xsp[rs_tab[m] * kKG + gt];
                        }
                        int32_t qg[TM][TC], qu[TM][TC];
#pragma unroll
                        for (int m = 0; m < TM; m++)
#pragma unroll
                            for (int c = 0; c < TC; c++) {
                                qg[m][c] = 0;
                                qu[m][c] = 0;
                            }
                        for (int half = 0; half < 2; half++) {
                            uint32_t avw[TM][4];
#pragma unroll
                            for (int m = 0; m < TM; m++) {
                                const uint4 a4 = vload<uint4, uint32_t>(
                                    &aptr[rs_tab[m] * (kKC / 4) + gt * 8 + half * 4]);
                                avw[m][0] = a4.x();
                                avw[m][1] = a4.y();
                                avw[m][2] = a4.z();
                                avw[m][3] = a4.w();
                            }
                            uint32_t wv[TC][4];
#pragma unroll
                            for (int c = 0; c < TC; c++) {
                                const uint4 w4 = *reinterpret_cast<const uint4 *>(
                                    &wg[wchunk<TC>(gt, c, half, cg) / 4]);
                                wv[c][0] = w4.x();
                                wv[c][1] = w4.y();
                                wv[c][2] = w4.z();
                                wv[c][3] = w4.w();
                            }
#pragma unroll
                            for (int jj = 0; jj < 4; jj++)
#pragma unroll
                                for (int m = 0; m < TM; m++)
#pragma unroll
                                    for (int c = 0; c < TC; c++)
                                        if constexpr (CB) {
                                            qg[m][c] = dp4a_s8s8((int32_t)avw[m][jj],
                                                                 (int32_t)wv[c][jj], qg[m][c]);
                                        } else {
                                            qg[m][c] = dp4a_s8u8((int32_t)avw[m][jj],
                                                                 wv[c][jj], qg[m][c]);
                                        }
#pragma unroll
                            for (int c = 0; c < TC; c++) {
                                const uint4 w4 = *reinterpret_cast<const uint4 *>(
                                    &wu[wchunk<TC>(gt, c, half, cg) / 4]);
                                wv[c][0] = w4.x();
                                wv[c][1] = w4.y();
                                wv[c][2] = w4.z();
                                wv[c][3] = w4.w();
                            }
#pragma unroll
                            for (int jj = 0; jj < 4; jj++)
#pragma unroll
                                for (int m = 0; m < TM; m++)
#pragma unroll
                                    for (int c = 0; c < TC; c++)
                                        if constexpr (CB) {
                                            qu[m][c] = dp4a_s8s8((int32_t)avw[m][jj],
                                                                 (int32_t)wv[c][jj], qu[m][c]);
                                        } else {
                                            qu[m][c] = dp4a_s8u8((int32_t)avw[m][jj],
                                                                 wv[c][jj], qu[m][c]);
                                        }
                        }
#pragma unroll
                        for (int m = 0; m < TM; m++)
#pragma unroll
                            for (int c = 0; c < TC; c++) {
                                accg[m][c] = sycl::fma(sa[m], stg[c] * (float)qg[m][c] + offg[c] * xsr[m],
                                                       accg[m][c]);
                                accu[m][c] = sycl::fma(sa[m], stu[c] * (float)qu[m][c] + offu[c] * xsr[m],
                                                       accu[m][c]);
                            }
                    }
                    }
                    it.barrier(access::fence_space::local_space);
                }

#pragma unroll
                for (int m = 0; m < TM; m++) {
                    const int rr = m0 + m;
                    if (rr >= nv) continue;
                    const int pid = pids[rr];
                    if (pid < 0) continue;
                    const size_t o = (size_t)pid * (size_t)out_stride + col0 + c0;
#pragma unroll
                    for (int c = 0; c < TC; c++) out[o + c] = silu_f(accg[m][c]) * accu[m][c];
                }
                it.barrier(access::fence_space::local_space);
            }
        });
    });
}

// Single-weight-tile gate+up variant (PF_MOE_U4_FUSE_SEQ=1).  Same grid and
// arithmetic as grp_u4_fuse_impl, but one expanded weight tile + one step/off
// plane is staged and reused for gate then up inside each K chunk.  The
// activation tile stays in SLM across the two projections of the chunk, so
// global traffic is unchanged and only the intermediate barrier pair is added.
// SLM drops from ~23.5 KB (two weight tiles) to ~14.3 KB, which lifts the
// 64 KB-per-Xe-core A770 from 2 to 4 resident work-groups.  Each projection
// keeps the exact group order and DP4A/scale-FMA sequence of the fused form,
// so silu(gate)*up is bit-identical.
template <int BM, int BN, int TC>
struct fuse_seq_shape {
    static constexpr size_t slm_bytes = (size_t)kKG * BN * 32     // int8 weight tile
                                        + (size_t)BM * kKC         // int8 activation tile
                                        + 2 * (size_t)kKG * BN * 2 // step + off
                                        + (size_t)BM * kKG * 2      // activation scales
                                        + (size_t)BM * kKG * 4      // activation group sums
                                        + 2 * (size_t)BM * 4;       // rows + pids
};

template <int BM, int BN, int TC, bool CB>
void grp_u4_fuse_seq_impl(queue & q, const uint8_t * bank, size_t plane_bytes, const int32_t * slot_map,
                          const int32_t * off, const int32_t * pair, const int32_t * active,
                          const int32_t * n_active, int n_act_max, const int8_t * xq, const uint16_t * asa,
                          const float * xs, float * out, int out_stride, int K, int N, int top_k) {
    constexpr int TM = shape<BM, BN, TC>::TM;
    constexpr int kTX = shape<BM, BN, TC>::TX;
    const int nblk = N / BN;
    const int ng = K / 32;
    const int gs = si::w4_group_shift();
    const int ngw = ng >> gs;
    const size_t rb = (size_t)(K / 2);
    const size_t vb = (size_t)N * rb;

    q.submit([&](handler & h) {
        local_accessor<uint32_t, 1> ws((size_t)kKG * BN * 32 / 4, h);
        local_accessor<uint32_t, 1> as((size_t)BM * kKC / 4, h);
        local_accessor<uint16_t, 1> scs((size_t)kKG * BN, h);
        local_accessor<uint16_t, 1> ofs((size_t)kKG * BN, h);
        local_accessor<uint16_t, 1> asas((size_t)BM * kKG, h);
        local_accessor<float, 1> xss((size_t)BM * kKG, h);
        local_accessor<int32_t, 1> rows(BM, h);
        local_accessor<int32_t, 1> pids(BM, h);

        h.parallel_for(nd_range<1>((size_t)n_act_max * (size_t)nblk * kTX, kTX), [=](nd_item<1> it) {
            const int gid = (int)it.get_group(0);
            const int ia = gid / nblk;
            const int cb = gid - ia * nblk;
            if (ia >= n_active[0]) {
                return;
            }
            const int e = active[ia];
            const int p_first = off[e];
            const int np = off[e + 1] - p_first;
            if (np <= 0) {
                return;
            }
            const int slot = slot_map ? slot_map[e] : e;
            if (slot < 0) {
                return;
            }
            const int tid = (int)it.get_local_id(0);
            const int mg = tid >> 5;
            const int cg = tid & 31;
            const int m0 = mg * TM;
            const int c0 = cg * TC;
            const size_t col0 = (size_t)cb * BN;
            const uint8_t * exp = bank + (size_t)slot * plane_bytes;
            const uint8_t * pg = exp;
            const uint8_t * pu = exp + vb;
            const uint16_t * scl = reinterpret_cast<const uint16_t *>(exp + 2 * vb);
            const uint16_t * ofl = scl + (size_t)ngw * (size_t)(2 * N);

            for (int pt = 0; pt * BM < np; pt++) {
                const int pbase = pt * BM;
                const int nv = (np - pbase < BM) ? (np - pbase) : BM;
                const int active_rows = ((nv + TM - 1) / TM) * TM;
                int rs_tab[TM];
#pragma unroll
                for (int m = 0; m < TM; m++) {
                    const int r = m0 + m;
                    rs_tab[m] = (r < nv) ? r : 0;
                }
                if (tid < BM) {
                    const int pr = (tid < nv) ? pair[p_first + pbase + tid] : -1;
                    pids[tid] = pr;
                    rows[tid] = (pr >= 0) ? (pr / top_k) : -1;
                }
                float accg[TM][TC], accu[TM][TC];
#pragma unroll
                for (int i = 0; i < TM; i++)
#pragma unroll
                    for (int j = 0; j < TC; j++) {
                        accg[i][j] = 0.f;
                        accu[i][j] = 0.f;
                    }
                it.barrier(access::fence_space::local_space);

                auto * wg = ws.get_multi_ptr<access::decorated::no>().get();
                auto * aptr = as.get_multi_ptr<access::decorated::no>().get();
                auto * scp = scs.get_multi_ptr<access::decorated::no>().get();
                auto * ofp = ofs.get_multi_ptr<access::decorated::no>().get();
                const auto * asp = asas.get_multi_ptr<access::decorated::no>().get();
                const auto * xsp = xss.get_multi_ptr<access::decorated::no>().get();

                for (int kc0 = 0; kc0 < K; kc0 += kKC) {
#pragma unroll
                    for (int pr = 0; pr < 2; pr++) {
                        const uint8_t * plane_p = (pr == 0) ? pg : pu;
                        for (int i = tid; i < BN * 4; i += kTX) {
                            const int col = i >> 2;
                            const int qq = i & 3;
                            const int lane_l = col / TC;
                            const int cl = col - lane_l * TC;
                            const uint8_t * p = plane_p + (col0 + (size_t)col) * rb +
                                                (size_t)(kc0 / 2) + (size_t)qq * 16;
                            uint32_t tmp[8];
                            if constexpr (CB) {
                                cb4_expand16(p, tmp);
                            } else {
                                u4_expand16(p, tmp);
                            }
                            *reinterpret_cast<uint4 *>(&wg[wchunk<TC>(qq, cl, 0, lane_l) / 4]) =
                                uint4(tmp[0], tmp[1], tmp[2], tmp[3]);
                            *reinterpret_cast<uint4 *>(&wg[wchunk<TC>(qq, cl, 1, lane_l) / 4]) =
                                uint4(tmp[4], tmp[5], tmp[6], tmp[7]);
                        }
                        for (int i = tid; i < kKG * BN; i += kTX) {
                            const int g = i / BN;
                            const int n = i - g * BN;
                            const size_t s = (size_t)((kc0 / 32 + g) >> gs) * (size_t)(2 * N) +
                                             (size_t)pr * (size_t)N + col0 + n;
                            scp[i] = scl[s];
                            ofp[i] = ofl[s];
                        }
                        if (pr == 0) {
                            // The activation tile/group metadata is shared by
                            // both projections of this K chunk.
                            for (int i = tid; i < active_rows * (kKC / 16); i += kTX) {
                                const int m = i / (kKC / 16);
                                const int kk = (i % (kKC / 16)) * 16;
                                uint4 * d = reinterpret_cast<uint4 *>(&aptr[((size_t)m * kKC + kk) / 4]);
                                const int arow = rows[m];
                                if (arow >= 0) {
                                    *d = *reinterpret_cast<const uint4 *>(xq + (size_t)arow * K + kc0 + kk);
                                } else {
                                    *d = uint4(0, 0, 0, 0);
                                }
                            }
                            for (int i = tid; i < active_rows * kKG; i += kTX) {
                                const int m = i / kKG;
                                const int g = i - m * kKG;
                                const int arow = rows[m];
                                if (arow >= 0) {
                                    asas[i] = asa[(size_t)arow * ng + kc0 / 32 + g];
                                    xss[i] = xs[(size_t)arow * ng + kc0 / 32 + g];
                                } else {
                                    asas[i] = 0;
                                    xss[i] = 0.f;
                                }
                            }
                        }
                        it.barrier(access::fence_space::local_space);

                        if (m0 < nv) {
                        for (int gt = 0; gt < kKG; gt++) {
                            float stv[TC], ofv[TC];
#pragma unroll
                            for (int c = 0; c < TC; c++) {
                                stv[c] = h2f(scp[gt * BN + c0 + c]);
                                ofv[c] = h2f(ofp[gt * BN + c0 + c]);
                            }
                            float sa[TM], xsr[TM];
#pragma unroll
                            for (int m = 0; m < TM; m++) {
                                sa[m] = h2f(asp[rs_tab[m] * kKG + gt]);
                                xsr[m] = xsp[rs_tab[m] * kKG + gt];
                            }
                            int32_t q[TM][TC];
#pragma unroll
                            for (int m = 0; m < TM; m++)
#pragma unroll
                                for (int c = 0; c < TC; c++) q[m][c] = 0;
                            for (int half = 0; half < 2; half++) {
                                uint32_t avw[TM][4];
#pragma unroll
                                for (int m = 0; m < TM; m++) {
                                    const uint4 a4 = vload<uint4, uint32_t>(
                                        &aptr[rs_tab[m] * (kKC / 4) + gt * 8 + half * 4]);
                                    avw[m][0] = a4.x();
                                    avw[m][1] = a4.y();
                                    avw[m][2] = a4.z();
                                    avw[m][3] = a4.w();
                                }
                                uint32_t wv[TC][4];
#pragma unroll
                                for (int c = 0; c < TC; c++) {
                                    const uint4 w4 = *reinterpret_cast<const uint4 *>(
                                        &wg[wchunk<TC>(gt, c, half, cg) / 4]);
                                    wv[c][0] = w4.x();
                                    wv[c][1] = w4.y();
                                    wv[c][2] = w4.z();
                                    wv[c][3] = w4.w();
                                }
#pragma unroll
                                for (int jj = 0; jj < 4; jj++)
#pragma unroll
                                    for (int m = 0; m < TM; m++)
#pragma unroll
                                        for (int c = 0; c < TC; c++)
                                            if constexpr (CB) {
                                                q[m][c] = dp4a_s8s8((int32_t)avw[m][jj],
                                                                    (int32_t)wv[c][jj], q[m][c]);
                                            } else {
                                                q[m][c] = dp4a_s8u8((int32_t)avw[m][jj],
                                                                    wv[c][jj], q[m][c]);
                                            }
                            }
                            if (pr == 0) {
#pragma unroll
                                for (int m = 0; m < TM; m++)
#pragma unroll
                                    for (int c = 0; c < TC; c++)
                                        accg[m][c] = sycl::fma(sa[m],
                                                               stv[c] * (float)q[m][c] + ofv[c] * xsr[m],
                                                               accg[m][c]);
                            } else {
#pragma unroll
                                for (int m = 0; m < TM; m++)
#pragma unroll
                                    for (int c = 0; c < TC; c++)
                                        accu[m][c] = sycl::fma(sa[m],
                                                               stv[c] * (float)q[m][c] + ofv[c] * xsr[m],
                                                               accu[m][c]);
                            }
                        }
                        }
                        it.barrier(access::fence_space::local_space);
                    }
                }

#pragma unroll
                for (int m = 0; m < TM; m++) {
                    const int rr = m0 + m;
                    if (rr >= nv) continue;
                    const int pid = pids[rr];
                    if (pid < 0) continue;
                    const size_t o = (size_t)pid * (size_t)out_stride + col0 + c0;
#pragma unroll
                    for (int c = 0; c < TC; c++) out[o + c] = silu_f(accg[m][c]) * accu[m][c];
                }
                it.barrier(access::fence_space::local_space);
            }
        });
    });
}

} // namespace

template <bool CB>
static bool grp_u4_fuse_dispatch(queue & q, const uint8_t * bank, size_t plane_bytes,
                                 const int32_t * slot_map, const int32_t * off, const int32_t * pair,
                                 const int32_t * active, const int32_t * n_active, int n_act_max,
                                 const int8_t * xq, const uint16_t * asa, const float * xs, float * out,
                                 int out_stride, int K, int N, int top_k) {
    if (bank == nullptr || off == nullptr || pair == nullptr || active == nullptr || n_active == nullptr ||
        xq == nullptr || asa == nullptr || xs == nullptr || out == nullptr) {
        return false;
    }
    if (top_k <= 0 || K <= 0 || N <= 0 || K % kKC != 0 || N % 128 != 0 || out_stride < N) {
        return false;
    }
    const size_t slm = (size_t)si::dev::for_queue(q).hw.local_mem_size;
    const int bm = si::dev::profile_int(q, "PF_MOE_GRP_BM", 32);
    const int bn = si::dev::profile_int(q, "PF_MOE_GRP_BN", si::dev::for_queue(q).moe.grp_bn);
    if (si::dev::wg_clamped_for_queue(q, 256) < 256) {
        return false;
    }
    // PF_MOE_U4_FUSE_SEQ=1: single expanded weight tile reused gate-then-up
    // per K chunk (~14.3 KB SLM, 4 WGs/Xe-core instead of 2).  Default off
    // keeps the measured two-tile fused form until A/B'd on the target card.
    const bool seq = si::env::flag("PF_MOE_U4_FUSE_SEQ");
    if (bn == 64 && bm == 32) {
        if (seq) {
            if (slm < fuse_seq_shape<32, 64, 2>::slm_bytes) return false;
            grp_u4_fuse_seq_impl<32, 64, 2, CB>(q, bank, plane_bytes, slot_map, off, pair, active,
                                                n_active, n_act_max, xq, asa, xs, out, out_stride, K, N,
                                                top_k);
        } else {
            if (slm < 24 * 1024) return false;
            grp_u4_fuse_impl<32, 64, 2, CB>(q, bank, plane_bytes, slot_map, off, pair, active, n_active,
                                            n_act_max, xq, asa, xs, out, out_stride, K, N, top_k);
        }
        return true;
    }
    if (bn == 32 && bm == 32) {
        if (seq) {
            if (slm < fuse_seq_shape<32, 32, 1>::slm_bytes) return false;
            grp_u4_fuse_seq_impl<32, 32, 1, CB>(q, bank, plane_bytes, slot_map, off, pair, active,
                                                n_active, n_act_max, xq, asa, xs, out, out_stride, K, N,
                                                top_k);
        } else {
            if (slm < shape<32, 32, 1>::slm_bytes) return false;
            grp_u4_fuse_impl<32, 32, 1, CB>(q, bank, plane_bytes, slot_map, off, pair, active, n_active,
                                            n_act_max, xq, asa, xs, out, out_stride, K, N, top_k);
        }
        return true;
    }
    return false;
}

bool moe_grp_u4_fused_launch(queue & q, const uint8_t * bank, size_t plane_bytes, const int32_t * off,
                             const int32_t * pair, const int32_t * active, const int32_t * n_active,
                             int n_act_max, const int8_t * xq, const uint16_t * asa, const float * xs,
                             float * out, int out_stride, int K, int N, int top_k, bool cb4,
                             const int32_t * slot_map) {
    return cb4 ? grp_u4_fuse_dispatch<true>(q, bank, plane_bytes, slot_map, off, pair, active, n_active,
                                            n_act_max, xq, asa, xs, out, out_stride, K, N, top_k)
               : grp_u4_fuse_dispatch<false>(q, bank, plane_bytes, slot_map, off, pair, active, n_active,
                                             n_act_max, xq, asa, xs, out, out_stride, K, N, top_k);
}

template <bool CB>
static bool grp_u4_dispatch(queue & q, const uint8_t * bank, size_t plane_bytes, const int32_t * slot_map,
                            const int32_t * off,
                            const int32_t * pair, const int32_t * active, const int32_t * n_active, int n_act_max,
                            const int8_t * xq, const uint16_t * asa, const float * xs, float * out, int out_stride,
                            int K, int N, int top_k, const float * gate, int proj, bool single) {
    if (bank == nullptr || off == nullptr || pair == nullptr || active == nullptr || n_active == nullptr ||
        xq == nullptr || asa == nullptr || xs == nullptr || out == nullptr) {
        return false;
    }
    // gate/up only: the activation row of a pair is pair / top_k.
    if (top_k <= 0 || K <= 0 || N <= 0 || K % kKC != 0 || N % 128 != 0 || out_stride < N) {
        return false;
    }
    const size_t slm = (size_t)si::dev::for_queue(q).hw.local_mem_size;
    if (slm < shape<32, 128, 4>::slm_bytes || si::dev::wg_clamped_for_queue(q, 256) < 256) {
        return false;
    }
    // BM/BN are per-card tiles (arc_a770 measured BN=64 > BN=128 on the 35B
    // prefill: 512 789->799, 1024 857->878, 2048 848->864 tok/s).  PF_MOE_GRP_BM/BN
    // override; the profile value is the measured default.
    const si::dev::profile & sdp = si::dev::for_queue(q);
    const int bm = si::dev::profile_int(q, "PF_MOE_GRP_BM", 32);
    const int bn = si::dev::profile_int(q, "PF_MOE_GRP_BN", sdp.moe.grp_bn);
    const int abl = si::env::i32("PF_MOE_GRP_ABL", 0); // 1 = staging only, 2 = compute only (wrong results)
    if (bn == 64) {
        if (bm == 64) {
            grp_u4_impl<64, 64, 2, CB>(q, bank, plane_bytes, slot_map, off, pair, active, n_active, n_act_max, xq, asa, xs, out,
                                       out_stride, K, N, top_k, gate, abl, proj, single);
        } else {
            grp_u4_impl<32, 64, 2, CB>(q, bank, plane_bytes, slot_map, off, pair, active, n_active, n_act_max, xq, asa, xs, out,
                                       out_stride, K, N, top_k, gate, abl, proj, single);
        }
    } else if (bm == 64) {
        grp_u4_impl<64, 128, 4, CB>(q, bank, plane_bytes, slot_map, off, pair, active, n_active, n_act_max, xq, asa, xs, out,
                                    out_stride, K, N, top_k, gate, abl, proj, single);
    } else if (bm == 16) {
        grp_u4_impl<16, 128, 4, CB>(q, bank, plane_bytes, slot_map, off, pair, active, n_active, n_act_max, xq, asa, xs, out,
                                    out_stride, K, N, top_k, gate, abl, proj, single);
    } else {
        grp_u4_impl<32, 128, 4, CB>(q, bank, plane_bytes, slot_map, off, pair, active, n_active, n_act_max, xq, asa, xs, out,
                                    out_stride, K, N, top_k, gate, abl, proj, single);
    }
    return true;
}

bool moe_grp_u4_launch(queue & q, const uint8_t * bank, size_t plane_bytes, const int32_t * off,
                       const int32_t * pair, const int32_t * active, const int32_t * n_active, int n_act_max,
                       const int8_t * xq, const uint16_t * asa, const float * xs, float * out, int out_stride, int K,
                        int N, int top_k, const float * gate, int proj, bool single, const int32_t * slot_map) {
    return grp_u4_dispatch<false>(q, bank, plane_bytes, slot_map, off, pair, active, n_active, n_act_max, xq, asa, xs, out,
                                  out_stride, K, N, top_k, gate, proj, single);
}

bool moe_grp_cb4_launch(queue & q, const uint8_t * bank, size_t plane_bytes, const int32_t * off,
                        const int32_t * pair, const int32_t * active, const int32_t * n_active, int n_act_max,
                        const int8_t * xq, const uint16_t * asa, const float * xs, float * out, int out_stride, int K,
                        int N, int top_k, const float * gate, int proj, bool single, const int32_t * slot_map) {
    return grp_u4_dispatch<true>(q, bank, plane_bytes, slot_map, off, pair, active, n_active, n_act_max, xq, asa, xs, out,
                                 out_stride, K, N, top_k, gate, proj, single);
}

} // namespace si
