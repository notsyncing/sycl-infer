// Raw Q6_K tiled prefill expert GEMM on integer DP4A (down projection).
//
// Q6_K is six-bit signed (v-32) with one 8-bit scale per 16-value sub-block
// and one f16 d per 256-value super-block.  The fp32-SLM tiled kernel reads
// the same blocks but pays 1024 fp32 FMAs per output group; this form stages
// each 16-value half as four packed signed-int8 words (v-32) and accumulates
// with dp4a_s8s8 against the int8 activation, then scales once per 16-value
// sub-block:
//
//     sa * (d * sc) * sum_j (v_j - 32) * xq_j
//
// which is the same linear map as the reference dequantizer.  The block walk
// mirrors moe_q5_dp4a.cpp: per 256-value super-block d/qh/ql are loaded once
// per half and the qs half is reused across its two 16-value sub-blocks, so
// each raw byte is read once per pair tile.  Geometry: BN=64/128/256 columns,
// NT=2*BN threads (two lanes per column, one per 16-value half), BM=32/64 rows.
// The SLM weight/scale rows are permuted [kTN][kNG] and the activation stride
// padded by 4 words, keeping staging stores and compute loads bank-conflict
// free; weight/activation staging of group k+1 overlaps the dp4a chain of group
// k in the second buffer (one barrier per 32-value group).

#include "kernels.h"

#include "device/device_profile.h"
#include "kernel_utils.h"

namespace si {

using namespace sycl;
using namespace si::kd;

namespace {

constexpr int kBK = 32; // two 16-value Q6_K sub-blocks
constexpr int kTN = 4;  // output columns per thread

// Q6_K's 210-byte block leaves a row start only 2-byte aligned.  Load 4-byte
// aligned words and shift when the slice is 2 mod 4: half the load instructions
// of eight 2-byte loads, and never an aligned-only 16-byte vector load.
inline uint32_t q6_ld32(const char * p) {
    uint32_t v;
    __builtin_memcpy(&v, p, 4);
    return v;
}
inline void q6_load16(const char * p, uint32_t * o) {
    if (((uintptr_t)p & 3u) == 0u) {
        o[0] = q6_ld32(p);
        o[1] = q6_ld32(p + 4);
        o[2] = q6_ld32(p + 8);
        o[3] = q6_ld32(p + 12);
    } else {
        const uint32_t a = q6_ld32(p - 2);
        const uint32_t b = q6_ld32(p + 2);
        const uint32_t c = q6_ld32(p + 6);
        const uint32_t d = q6_ld32(p + 10);
        const uint32_t e = q6_ld32(p + 14);
        o[0] = (a >> 16) | (b << 16);
        o[1] = (b >> 16) | (c << 16);
        o[2] = (c >> 16) | (d << 16);
        o[3] = (d >> 16) | (e << 16);
    }
}

template <int BM, int BN>
void moe_q6_dp4a_impl(queue & q, const char * bank, size_t slot_stride, const int32_t * slot_map,
                      const int32_t * off, const int32_t * pair, const int32_t * active,
                      const int32_t * n_active, int n_act_max, const int8_t * xq, const uint16_t * asa,
                      float * out, int out_stride, int K, int N) {
    constexpr int TM = BM / 8;
    constexpr int kNT = 2 * BN;
    constexpr int kNG = BN / kTN;
    constexpr int kAS = BM + 4; // padded activation row stride: conflict-free stores, 16B aligned
    constexpr int kRB = 210;    // sizeof(block_q6_K)
    const int nblk = N / BN;
    const int nkt = K / kBK;
    const int ng = K / 32;
    const size_t rb = (size_t)(K / 256) * kRB;

    struct alignas(16) slm_t {
        uint32_t w[2][8 * BN];  // [j=khalf*4+w][t]
        uint32_t a[2][8 * kAS]; // [j][row] in the padded stride
        float step[2][2 * BN];  // [buf][khalf][t]: d * scale
        float asc[2][BM];       // activation scale per row for this 32-group
        int32_t rows[BM];       // output pair id (and activation row for down)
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
            const int khalf = tid / BN;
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
                    S->rows[tid] = (tid < nv) ? pair[p_first + pbase + tid] : -1;
                }
                sycl::group_barrier(it.get_group());

                float acc[TM][kTN];
#pragma unroll
                for (int i = 0; i < TM; i++)
#pragma unroll
                    for (int j = 0; j < kTN; j++) acc[i][j] = 0.f;

                float dblk = 0.f;
                uint32_t qh[4] = {0, 0, 0, 0};
                uint32_t ql0[4] = {0, 0, 0, 0};
                uint32_t ql1[4] = {0, 0, 0, 0};

                auto stage = [&](int kt, int buf) {
                    const int k0 = kt * kBK;
                    const int sb = kt & 7;
                    const int half = sb >> 2;
                    const int sub = sb & 3;
                    const size_t b = (size_t)(kt / 8) * kRB;
                    const int l0 = khalf * 16;
                    if (sub == 0) {
                        if (sb == 0) {
                            const uint16_t db = *reinterpret_cast<const uint16_t *>(wrow + b + 208);
                            dblk = fast_h2f(db);
                        }
                        q6_load16(wrow + b + 128 + half * 32 + l0, qh);
                        q6_load16(wrow + b + half * 64 + l0, ql0);
                    } else if (sub == 1) {
                        q6_load16(wrow + b + half * 64 + 32 + l0, ql1);
                    }
                    const uint32_t nib = (uint32_t)((sub >> 1) * 4);
                    const uint32_t qhs = (uint32_t)(2 * sub);
                    const uint32_t * ql = (sub & 1) ? ql1 : ql0;
#pragma unroll
                    for (int w = 0; w < 4; w++) {
                        const uint32_t nibv = (ql[w] >> nib) & 0x0F0F0F0Fu;
                        const uint32_t hi = ((qh[w] >> qhs) & 0x03030303u) << 4;
                        const uint32_t v = nibv | hi;
                        // (v - 32) per byte without cross-byte carries: low 5 bits
                        // plus 0xE0 sign fill when bit 5 (the bias) is clear.
                        const uint32_t neg = (((~v) & 0x20202020u) >> 5) * 0xE0u;
                        S->w[buf][(khalf * 4 + w) * BN + scol] = (v & 0x1F1F1F1Fu) | neg;
                    }
                    const int sc_i = half * 8 + 2 * sub + khalf;
                    const int8_t sc = *reinterpret_cast<const int8_t *>(wrow + b + 192 + sc_i);
                    S->step[buf][khalf * BN + scol] = dblk * (float)sc;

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
                        S->asc[buf][tid] = (row >= 0) ? fast_h2f(asa[(size_t)row * (size_t)ng + (size_t)kt]) : 0.f;
                    }
                };

                stage(0, 0);
                sycl::group_barrier(it.get_group());

                for (int kt = 0; kt < nkt; kt++) {
                    const int buf = kt & 1;
                    if (kt + 1 < nkt) {
                        stage(kt + 1, buf ^ 1);
                    }

                    if (m0 < nv) {
                    float ascv[TM];
#pragma unroll
                    for (int q4 = 0; q4 < TM / 4; q4++) {
                        const sycl::float4 a4 = vload<sycl::float4, float>(&S->asc[buf][m0 + q4 * 4]);
                        ascv[q4 * 4 + 0] = a4.x(); ascv[q4 * 4 + 1] = a4.y();
                        ascv[q4 * 4 + 2] = a4.z(); ascv[q4 * 4 + 3] = a4.w();
                    }
                    for (int h = 0; h < 2; h++) {
                        float stv[kTN];
#pragma unroll
                        for (int c = 0; c < kTN; c++) stv[c] = S->step[buf][h * BN + c * kNG + cg];
                        int32_t dot[TM][kTN];
#pragma unroll
                        for (int i = 0; i < TM; i++)
#pragma unroll
                            for (int c = 0; c < kTN; c++) dot[i][c] = 0;
#pragma unroll
                        for (int j = 0; j < 4; j++) {
                            const int jj = h * 4 + j;
                            uint32_t av[TM];
#pragma unroll
                            for (int q4 = 0; q4 < TM / 4; q4++) {
                                const uint4 a4 = vload<uint4, uint32_t>(&S->a[buf][jj * kAS + m0 + q4 * 4]);
                                av[q4 * 4 + 0] = a4.x();
                                av[q4 * 4 + 1] = a4.y();
                                av[q4 * 4 + 2] = a4.z();
                                av[q4 * 4 + 3] = a4.w();
                            }
                            uint32_t wt[kTN];
#pragma unroll
                            for (int c = 0; c < kTN; c++) wt[c] = S->w[buf][jj * BN + c * kNG + cg];
#pragma unroll
                            for (int i = 0; i < TM; i++)
#pragma unroll
                                for (int c = 0; c < kTN; c++)
                                    dot[i][c] = dp4a_s8s8((int32_t)av[i], (int32_t)wt[c], dot[i][c]);
                        }
#pragma unroll
                        for (int i = 0; i < TM; i++) {
                            const float sa = ascv[i];
#pragma unroll
                            for (int c = 0; c < kTN; c++)
                                acc[i][c] = sycl::fma(sa, stv[c] * (float)dot[i][c], acc[i][c]);
                        }
                    }
                    }
                    if (kt + 1 < nkt) {
                        sycl::group_barrier(it.get_group());
                    }
                }

#pragma unroll
                for (int i = 0; i < TM; i++) {
                    const int rr = m0 + i;
                    if (rr >= nv) continue;
                    const int pid = S->rows[rr];
                    if (pid < 0) continue;
                    const size_t o = (size_t)pid * (size_t)out_stride + col0 + c0;
#pragma unroll
                    for (int c = 0; c < kTN; c++) out[o + c] = acc[i][c];
                }
                if ((pt + 1) * BM < np) {
                    sycl::group_barrier(it.get_group());
                }
            }
        });
    });
}

} // namespace

bool moe_q6_dp4a_launch(queue & q, const void * bank, size_t slot_stride, const int32_t * slot_map,
                        const int32_t * off, const int32_t * pair, const int32_t * active,
                        const int32_t * n_active, int n_act_max, const int8_t * xq, const uint16_t * asa,
                        float * out, int out_stride, int K, int N, int bm_env) {
    if (bank == nullptr || slot_map == nullptr || off == nullptr || pair == nullptr || active == nullptr ||
        n_active == nullptr || xq == nullptr || asa == nullptr || out == nullptr) {
        return false;
    }
    if (n_act_max <= 0 || K <= 0 || N <= 0 || (K % 256) != 0 || (N % 128) != 0 || out_stride < N) {
        return false;
    }
    const size_t slm = (size_t)si::dev::for_queue(q).hw.local_mem_size;
    const int bn = si::dev::profile_int(q, "PF_MOE_Q6_DP4A_BN",
                                         si::dev::for_queue(q).moe.q5_dp4a_bn);
    const int nthr = 2 * (bn == 64 ? 64 : (bn == 128 ? 128 : 256));
    if (si::dev::wg_clamped_for_queue(q, nthr) < nthr || slm < 16 * 1024) {
        return false;
    }
    int bm = bm_env;
    if (bm == 0) {
        bm = si::dev::profile_int(q, "PF_MOE_Q6_DP4A_BM",
                                  si::dev::for_queue(q).moe.q5_dp4a_bm);
    }
    if (bn == 64) {
        if (bm == 64) {
            moe_q6_dp4a_impl<64, 64>(q, (const char *)bank, slot_stride, slot_map, off, pair, active,
                                     n_active, n_act_max, xq, asa, out, out_stride, K, N);
        } else {
            moe_q6_dp4a_impl<32, 64>(q, (const char *)bank, slot_stride, slot_map, off, pair, active,
                                     n_active, n_act_max, xq, asa, out, out_stride, K, N);
        }
    } else if (bn == 128) {
        if (bm == 64) {
            moe_q6_dp4a_impl<64, 128>(q, (const char *)bank, slot_stride, slot_map, off, pair, active,
                                      n_active, n_act_max, xq, asa, out, out_stride, K, N);
        } else {
            moe_q6_dp4a_impl<32, 128>(q, (const char *)bank, slot_stride, slot_map, off, pair, active,
                                      n_active, n_act_max, xq, asa, out, out_stride, K, N);
        }
    } else if (bm == 64) {
        moe_q6_dp4a_impl<64, 256>(q, (const char *)bank, slot_stride, slot_map, off, pair, active,
                                  n_active, n_act_max, xq, asa, out, out_stride, K, N);
    } else {
        moe_q6_dp4a_impl<32, 256>(q, (const char *)bank, slot_stride, slot_map, off, pair, active,
                                  n_active, n_act_max, xq, asa, out, out_stride, K, N);
    }
    return true;
}

} // namespace si
