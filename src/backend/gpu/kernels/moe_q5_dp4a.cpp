// Raw Q5_K tiled prefill expert GEMM on integer DP4A.
//
// The fp32-SLM tiled kernel (moe_tiled.cpp) dequantizes one 32-value weight
// group into 32*BN floats per k-step and runs 1024 fp32 FMAs per thread group:
// measured 1.75-2.6 T-MAC/s on the 35B's raw Q5_K gate/up and down layers.
// That kernel's own notes say it is issue-bound.  Q5_K's block is already a
// 5-bit integer grid with a per-32-group affine map
//
//     w = d*sc*q - dmin*m = step*q + off      (q in 0..31, off = -dmin*m)
//
// so the exact same arithmetic can be staged as int8 weights (0..31) and
// accumulated with dp4a over the signed int8 activation, then scaled per
// 32-value group exactly as the u4 bank kernel does:
//
//     sa * (step * dot_u8s8(q, xq) + off * sum(xq))
//
// The activation xq/asa/xs is what moe_actq_launch already produced for every
// other expert kernel.  Arithmetic is linear and integer-exact per group; only
// the fp32 accumulation order differs from the fp32-SLM tiled kernel (same
// contract as the u4 bank path: near-tie equivalence, checked by the unit
// oracle and the model decode-vs-prefill gate).
//
// The block walk mirrors moe_tiled.cpp so the superblock metadata (d/dmin,
// 12-byte packed scales, 32-byte qh) is loaded once per 256-value superblock
// and the 128-byte qs plane once per pair of 32-value groups, instead of per
// group.  Geometry: BN=64/128/256 columns, NT=2*BN threads (two lanes per
// column stage 16 values each), BM=32/64 rows per pair tile.  Each thread owns
// TM=BM/8 rows x 4 columns.  The SLM weight and scale rows are permuted
// [kTN][kNG] so every warp-wide staging store and compute load is
// bank-conflict-free; the activation row stride is BM+4 words for the same
// reason, and the weight/activation staging of group k+1 overlaps the dp4a
// chain of group k in the second buffer (one barrier per 32-value group).

#include "kernels.h"

#include "device/device_profile.h"
#include "kernel_utils.h"

namespace si {

using namespace sycl;
using namespace si::kd;

namespace {

constexpr int kBK = 32; // one 32-value scale group
constexpr int kTN = 4;  // output columns per thread

// The Q4_K/Q5_K 6-bit scale/min extraction, identical to moe_tiled.cpp.
inline void q5k_scale_min(uint32_t s0, uint32_t s1, uint32_t s2, int sb, int & sc8, int & mi8) {
    const uint64_t lo = (uint64_t)s0 | ((uint64_t)s1 << 32);
    const uint32_t qsb = (uint32_t)((lo >> (8 * sb)) & 0xFFu);
    const uint32_t qs4 = (sb < 4) ? (uint32_t)((lo >> (8 * (sb + 4))) & 0xFFu)
                                  : (uint32_t)((s2 >> (8 * (sb - 4))) & 0xFFu);
    if (sb < 4) {
        sc8 = (int)(qsb & 63u);
        mi8 = (int)(qs4 & 63u);
    } else {
        const uint32_t qm4 = (uint32_t)((lo >> (8 * (sb - 4))) & 0xFFu);
        sc8 = (int)((qs4 & 0xFu) | ((qm4 >> 6) << 4));
        mi8 = (int)((qs4 >> 4) | ((qsb >> 6) << 4));
    }
}

template <int BM, int BN>
void moe_q5_dp4a_impl(queue & q, const char * bank, size_t slot_stride, const int32_t * slot_map,
                      const int32_t * off, const int32_t * pair, const int32_t * active,
                      const int32_t * n_active, int n_act_max, const int8_t * xq, const uint16_t * asa,
                      const float * xs, float * out, int out_stride, int K, int N, int top_k,
                      const float * gate) {
    constexpr int TM = BM / 8;
    constexpr int kNT = 2 * BN;
    constexpr int kNG = BN / kTN;
    constexpr int kAS = BM + 4; // padded activation row stride: conflict-free stores, 16B aligned
    constexpr int kRB = 176;    // sizeof(block_q5_K)
    const int nblk = N / BN;
    const int nkt = K / kBK;
    const int ng = K / 32;
    const size_t rb = (size_t)(K / 256) * kRB;

    struct alignas(16) slm_t {
        uint32_t w[2][8 * BN]; // [j=0..7][t]: four k-bytes packed per word
        uint32_t a[2][8 * kAS]; // [j][row] in the padded stride
        float step[2][BN];
        float off[2][BN];
        float asc[2][BM];
        float xsum[2][BM];
        int32_t rows[2 * BM]; // [0..BM): activation row; [BM..2BM): output pair id
    };
    constexpr size_t slm_bytes = sizeof(slm_t);
    constexpr int slm_words = (int)((slm_bytes + 3) / 4);

    q.submit([&](handler & h) {
        local_accessor<uint32_t, 1> slm(slm_words, h);
        h.parallel_for(nd_range<1>((size_t)n_act_max * (size_t)nblk * kNT, kNT),
                       [=](nd_item<1> it) {
            auto * S = reinterpret_cast<slm_t *>(slm.get_multi_ptr<access::decorated::no>().get());
            const int gid = (int)it.get_group(0);
            const int ia = gid / nblk;
            if (ia >= n_active[0]) {
                return;
            }
            const int cb = gid - ia * nblk;
            const int e = active[ia];
            const int slot = slot_map[e];
            if (slot < 0) {
                return;
            }
            const int p_first = off[e];
            const int np = off[e + 1] - p_first;
            if (np <= 0) {
                return;
            }
            const int tid = (int)it.get_local_id(0);
            const int scol = tid % BN;
            const int khalf = tid / BN; // 0 or 1: which 16 k-values it stages
            // Permute the staging thread index into [c][cg] order so weight and
            // scale stores are contiguous across a warp; compute threads read
            // the same permuted slice.
            const int cg_st = scol % kNG;
            const int c_st = scol / kNG;
            const int col_st = cg_st * kTN + c_st;
            const size_t col0 = (size_t)cb * BN;
            const char * wrow = bank + (size_t)slot * slot_stride + (col0 + (size_t)col_st) * rb;
            const int cg = tid % kNG;
            const int m0 = (tid / kNG) * TM;
            const int c0 = cg * kTN;

            for (int pt = 0; pt * BM < np; pt++) {
                const int pbase = pt * BM;
                const int nv = (np - pbase < BM) ? (np - pbase) : BM;
                const int active_rows = ((nv + TM - 1) / TM) * TM;
                if (tid < BM) {
                    const int pr = (tid < nv) ? pair[p_first + pbase + tid] : -1;
                    S->rows[BM + tid] = pr;
                    S->rows[tid] = (pr >= 0) ? ((top_k > 0) ? (pr / top_k) : pr) : -1;
                }
                sycl::group_barrier(it.get_group());

                float acc[TM][kTN];
#pragma unroll
                for (int i = 0; i < TM; i++)
#pragma unroll
                    for (int j = 0; j < kTN; j++) acc[i][j] = 0.f;

                // Superblock-resident metadata, loaded once per 256-value
                // superblock and the qs chunk once per group pair.
                uint32_t hdr[4] = {0, 0, 0, 0};
                uint32_t hw[4] = {0, 0, 0, 0};
                uint32_t qw[4] = {0, 0, 0, 0};
                float dblk = 1.f, dmblk = 0.f;

                auto stage = [&](int kt, int buf) {
                    const int k0 = kt * kBK;
                    const int sb = (k0 & 255) >> 5;
                    const size_t b = (size_t)(k0 / 256) * kRB;
                    if (sb == 0) {
                        const uint4 h4 = vload<uint4>(wrow + b);
                        hdr[0] = h4.x();
                        hdr[1] = h4.y();
                        hdr[2] = h4.z();
                        hdr[3] = h4.w();
                        dblk = fast_h2f((uint16_t)(hdr[0] & 0xFFFFu));
                        dmblk = fast_h2f((uint16_t)(hdr[0] >> 16));
                        const uint4 qh4 = vload<uint4>(wrow + b + 16 + 16 * khalf);
                        hw[0] = qh4.x();
                        hw[1] = qh4.y();
                        hw[2] = qh4.z();
                        hw[3] = qh4.w();
                    }
                    if (!(sb & 1)) {
                        const uint4 qs4 = vload<uint4>(wrow + b + 48 + (size_t)(sb >> 1) * 32 + 16 * khalf);
                        qw[0] = qs4.x();
                        qw[1] = qs4.y();
                        qw[2] = qs4.z();
                        qw[3] = qs4.w();
                    }
                    const uint32_t nsh = (sb & 1) ? 4u : 0u;
                    const uint32_t hsh = (uint32_t)sb;
#pragma unroll
                    for (int w = 0; w < 4; w++) {
                        const uint32_t nib = (qw[w] >> nsh) & 0x0F0F0F0Fu;
                        const uint32_t hi = ((hw[w] >> hsh) & 0x01010101u) << 4;
                        S->w[buf][(khalf * 4 + w) * BN + scol] = nib | hi;
                    }
                    if (khalf == 0) {
                        int sc8, mi8;
                        q5k_scale_min(hdr[1], hdr[2], hdr[3], sb, sc8, mi8);
                        S->step[buf][scol] = dblk * (float)sc8;
                        S->off[buf][scol] = -(dmblk * (float)mi8);
                    }
                    // Activation: active groups' rows x 8 words for this
                    // 32-value group.
                    for (int i = tid; i < active_rows * 8; i += kNT) {
                        const int m = i >> 3;
                        const int j = i & 7;
                        const int row = S->rows[m];
                        uint32_t word = 0;
                        if (row >= 0) {
                            word = *reinterpret_cast<const uint32_t *>(xq + (size_t)row * (size_t)K + k0 + 4 * j);
                        }
                        S->a[buf][j * kAS + m] = word;
                    }
                    if (tid < active_rows) {
                        const int row = S->rows[tid];
                        if (row >= 0) {
                            S->asc[buf][tid] = fast_h2f(asa[(size_t)row * (size_t)ng + (size_t)kt]);
                            S->xsum[buf][tid] = xs[(size_t)row * (size_t)ng + (size_t)kt];
                        } else {
                            S->asc[buf][tid] = 0.f;
                            S->xsum[buf][tid] = 0.f;
                        }
                    }
                };

                stage(0, 0);
                sycl::group_barrier(it.get_group());

                for (int kt = 0; kt < nkt; kt++) {
                    const int buf = kt & 1;
                    if (kt + 1 < nkt) {
                        stage(kt + 1, buf ^ 1);
                    }

                    // A lane whose whole TM-row group is padding writes no
                    // output; skip its dp4a/fma chain (barriers stay uniform).
                    if (m0 < nv) {
                    float stv[kTN], ofv[kTN];
#pragma unroll
                    for (int c = 0; c < kTN; c++) {
                        stv[c] = S->step[buf][c * kNG + cg];
                        ofv[c] = S->off[buf][c * kNG + cg];
                    }
                    int32_t dot[TM][kTN];
#pragma unroll
                    for (int i = 0; i < TM; i++)
#pragma unroll
                        for (int c = 0; c < kTN; c++) dot[i][c] = 0;
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        uint32_t av[TM];
#pragma unroll
                        for (int q4 = 0; q4 < TM / 4; q4++) {
                            const uint4 a4 = vload<uint4, uint32_t>(&S->a[buf][j * kAS + m0 + q4 * 4]);
                            av[q4 * 4 + 0] = a4.x();
                            av[q4 * 4 + 1] = a4.y();
                            av[q4 * 4 + 2] = a4.z();
                            av[q4 * 4 + 3] = a4.w();
                        }
                        uint32_t wt[kTN];
#pragma unroll
                        for (int c = 0; c < kTN; c++) wt[c] = S->w[buf][j * BN + c * kNG + cg];
#pragma unroll
                        for (int i = 0; i < TM; i++)
#pragma unroll
                            for (int c = 0; c < kTN; c++)
                                dot[i][c] = dp4a_s8u8((int32_t)av[i], wt[c], dot[i][c]);
                    }
                    float asv[TM], xsv[TM];
#pragma unroll
                    for (int q4 = 0; q4 < TM / 4; q4++) {
                        const sycl::float4 a4 = vload<sycl::float4, float>(&S->asc[buf][m0 + q4 * 4]);
                        const sycl::float4 x4 = vload<sycl::float4, float>(&S->xsum[buf][m0 + q4 * 4]);
                        asv[q4 * 4 + 0] = a4.x(); asv[q4 * 4 + 1] = a4.y();
                        asv[q4 * 4 + 2] = a4.z(); asv[q4 * 4 + 3] = a4.w();
                        xsv[q4 * 4 + 0] = x4.x(); xsv[q4 * 4 + 1] = x4.y();
                        xsv[q4 * 4 + 2] = x4.z(); xsv[q4 * 4 + 3] = x4.w();
                    }
#pragma unroll
                    for (int i = 0; i < TM; i++) {
                        const float sa = asv[i];
                        const float xr = xsv[i];
#pragma unroll
                        for (int c = 0; c < kTN; c++)
                            acc[i][c] = sycl::fma(sa, stv[c] * (float)dot[i][c] + ofv[c] * xr, acc[i][c]);
                    }
                    }
                    if (kt + 1 < nkt) {
                        sycl::group_barrier(it.get_group());
                    }
                }

                // Epilogue: pair rows, optional silu(gate)*acc.
#pragma unroll
                for (int i = 0; i < TM; i++) {
                    const int rr = m0 + i;
                    if (rr >= nv) {
                        continue;
                    }
                    const int pid = S->rows[BM + rr];
                    if (pid < 0) {
                        continue;
                    }
                    const size_t o = (size_t)pid * (size_t)out_stride + col0 + c0;
#pragma unroll
                    for (int c = 0; c < kTN; c++) {
                        out[o + c] = gate ? silu_f(gate[o + c]) * acc[i][c] : acc[i][c];
                    }
                }
                if ((pt + 1) * BM < np) {
                    sycl::group_barrier(it.get_group());
                }
            }
        });
    });
}

} // namespace

bool moe_q5_dp4a_launch(queue & q, const void * bank, size_t slot_stride, const int32_t * slot_map,
                        const int32_t * off, const int32_t * pair, const int32_t * active,
                        const int32_t * n_active, int n_act_max, const int8_t * xq, const uint16_t * asa,
                        const float * xs, float * out, int out_stride, int K, int N, int top_k,
                        const float * gate, int bm_env) {
    if (bank == nullptr || slot_map == nullptr || off == nullptr || pair == nullptr || active == nullptr ||
        n_active == nullptr || xq == nullptr || asa == nullptr || xs == nullptr || out == nullptr) {
        return false;
    }
    if (n_act_max <= 0 || K <= 0 || N <= 0 || (K % 256) != 0 || (N % 128) != 0 || out_stride < N) {
        return false;
    }
    if (top_k < 0) {
        return false;
    }
    const size_t slm = (size_t)si::dev::for_queue(q).hw.local_mem_size;
    const int bn = si::dev::profile_int(q, "PF_MOE_Q5_DP4A_BN",
                                         si::dev::for_queue(q).moe.q5_dp4a_bn);
    const int nthr = 2 * (bn == 64 ? 64 : (bn == 128 ? 128 : 256));
    if (si::dev::wg_clamped_for_queue(q, nthr) < nthr || slm < 16 * 1024) {
        return false;
    }
    int bm = bm_env;
    if (bm == 0) {
        bm = si::dev::profile_int(q, "PF_MOE_Q5_DP4A_BM",
                                  si::dev::for_queue(q).moe.q5_dp4a_bm);
    }
    if (bn == 64) {
        if (bm == 64) {
            moe_q5_dp4a_impl<64, 64>(q, (const char *)bank, slot_stride, slot_map, off, pair, active,
                                     n_active, n_act_max, xq, asa, xs, out, out_stride, K, N, top_k, gate);
        } else {
            moe_q5_dp4a_impl<32, 64>(q, (const char *)bank, slot_stride, slot_map, off, pair, active,
                                     n_active, n_act_max, xq, asa, xs, out, out_stride, K, N, top_k, gate);
        }
    } else if (bn == 128) {
        if (bm == 64) {
            moe_q5_dp4a_impl<64, 128>(q, (const char *)bank, slot_stride, slot_map, off, pair, active,
                                      n_active, n_act_max, xq, asa, xs, out, out_stride, K, N, top_k, gate);
        } else {
            moe_q5_dp4a_impl<32, 128>(q, (const char *)bank, slot_stride, slot_map, off, pair, active,
                                      n_active, n_act_max, xq, asa, xs, out, out_stride, K, N, top_k, gate);
        }
    } else if (bm == 64) {
        moe_q5_dp4a_impl<64, 256>(q, (const char *)bank, slot_stride, slot_map, off, pair, active,
                                  n_active, n_act_max, xq, asa, xs, out, out_stride, K, N, top_k, gate);
    } else {
        moe_q5_dp4a_impl<32, 256>(q, (const char *)bank, slot_stride, slot_map, off, pair, active,
                                  n_active, n_act_max, xq, asa, xs, out, out_stride, K, N, top_k, gate);
    }
    return true;
}

} // namespace si
