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
// each raw byte is read once per pair tile.  Geometry: BN=256 columns, NT=512
// threads (two lanes per column, one per 16-value half), BM=32/64 rows.

#include "kernels.h"

#include "device/device_profile.h"
#include "kernel_utils.h"

namespace si {

using namespace sycl;
using namespace si::kd;

namespace {

constexpr int kBK = 32; // two 16-value Q6_K sub-blocks
constexpr int kTN = 4;  // output columns per thread

// Q6_K's 210-byte block makes a row start only 2-byte aligned, so the 16-byte
// ql/qh slice must be assembled from two-byte loads (an assume-aligned uint4
// load at that address reads the wrong bytes on the device).
inline void q6_load16(const char * p, uint32_t * o) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
        uint16_t a, b;
        __builtin_memcpy(&a, p + 4 * i, 2);
        __builtin_memcpy(&b, p + 4 * i + 2, 2);
        o[i] = (uint32_t)a | ((uint32_t)b << 16);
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
    constexpr int kRB = 210; // sizeof(block_q6_K)
    const int nblk = N / BN;
    const int nkt = K / kBK;
    const int ng = K / 32;
    const size_t rb = (size_t)(K / 256) * kRB;

    struct alignas(16) slm_t {
        uint32_t w[8 * BN];   // [j=khalf*4+w][col]
        uint32_t a[BM * 8];   // [j][row]
        float step[2 * BN];   // [khalf][col]: d * scale
        float asc[BM];        // activation scale per row for this 32-group
        int32_t rows[BM];     // output pair id (and activation row for down)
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
            const size_t col0 = (size_t)cb * BN;
            const char * wrow = bank + (size_t)slot * slot_stride + (col0 + (size_t)scol) * rb;
            const int m0 = (tid / kNG) * TM;
            const int c0 = (tid % kNG) * kTN;

            for (int pt = 0; pt * BM < np; pt++) {
                const int pbase = pt * BM;
                const int nv = (np - pbase < BM) ? (np - pbase) : BM;
                const int active_rows = ((nv + TM - 1) / TM) * TM;
                if (tid < BM) {
                    S->rows[tid] = (tid < nv) ? pair[p_first + pbase + tid] : -1;
                }
                it.barrier(access::fence_space::local_space);

                float acc[TM][kTN];
#pragma unroll
                for (int i = 0; i < TM; i++)
#pragma unroll
                    for (int j = 0; j < kTN; j++) acc[i][j] = 0.f;

                float d = 0.f;
                uint32_t qh[4] = {0, 0, 0, 0};
                uint32_t ql0[4] = {0, 0, 0, 0};
                uint32_t ql1[4] = {0, 0, 0, 0};
                for (int kt = 0; kt < nkt; kt++) {
                    const int k0 = kt * kBK;
                    const int sb = kt & 7;
                    const int half = sb >> 2;
                    const int sub = sb & 3;
                    const size_t b = (size_t)(kt / 8) * kRB;
                    const int l0 = khalf * 16;
                    if (sub == 0) {
                        const uint16_t db = *reinterpret_cast<const uint16_t *>(wrow + b + 208);
                        d = fast_h2f(db);
                        q6_load16(wrow + b + 128 + half * 32 + l0, qh);
                        q6_load16(wrow + b + half * 64 + l0, ql0);
                    } else if (sub == 1) {
                        q6_load16(wrow + b + half * 64 + 32 + l0, ql1);
                    }
                    const int nib = (sub >> 1) * 4;
                    const int qhs = 2 * sub;
                    const uint32_t * ql = (sub & 1) ? ql1 : ql0;
#pragma unroll
                    for (int w = 0; w < 4; w++) {
                        uint32_t word = 0;
#pragma unroll
                        for (int b4 = 0; b4 < 4; b4++) {
                            const int l = w * 4 + b4;
                            const uint32_t qlb = (ql[l >> 2] >> (8 * (l & 3))) & 0xFFu;
                            const uint32_t qhb = (qh[l >> 2] >> (8 * (l & 3))) & 0xFFu;
                            const uint32_t v = ((qlb >> nib) & 0xFu) | (((qhb >> qhs) & 3u) << 4);
                            const uint8_t sv = (uint8_t)((int32_t)v - 32);
                            word |= (uint32_t)sv << (8 * b4);
                        }
                        S->w[(khalf * 4 + w) * BN + scol] = word;
                    }
                    const int sc_i = half * 8 + 2 * sub + khalf;
                    const int8_t sc = *reinterpret_cast<const int8_t *>(wrow + b + 192 + sc_i);
                    S->step[khalf * BN + scol] = d * (float)sc;

                    for (int i = tid; i < active_rows * 8; i += kNT) {
                        const int m = i >> 3;
                        const int j = i & 7;
                        const int row = S->rows[m];
                        uint32_t word = 0;
                        if (row >= 0) {
                            word = *reinterpret_cast<const uint32_t *>(xq + (size_t)row * (size_t)K + k0 + 4 * j);
                        }
                        S->a[j * BM + m] = word;
                    }
                    if (tid < active_rows) {
                        const int row = S->rows[tid];
                        S->asc[tid] = (row >= 0) ? fast_h2f(asa[(size_t)row * (size_t)ng + (size_t)kt]) : 0.f;
                    }
                    it.barrier(access::fence_space::local_space);

                    if (m0 < nv) {
                    float ascv[TM];
#pragma unroll
                    for (int q4 = 0; q4 < TM / 4; q4++) {
                        const sycl::float4 a4 = vload<sycl::float4, float>(&S->asc[m0 + q4 * 4]);
                        ascv[q4 * 4 + 0] = a4.x(); ascv[q4 * 4 + 1] = a4.y();
                        ascv[q4 * 4 + 2] = a4.z(); ascv[q4 * 4 + 3] = a4.w();
                    }
                    for (int h = 0; h < 2; h++) {
                        const float4 st4 = vload<sycl::float4, float>(&S->step[h * BN + c0]);
                        float stv[kTN];
                        stv[0] = st4.x(); stv[1] = st4.y(); stv[2] = st4.z(); stv[3] = st4.w();
                        int32_t dot[TM][kTN];
#pragma unroll
                        for (int i = 0; i < TM; i++)
#pragma unroll
                            for (int j = 0; j < kTN; j++) dot[i][j] = 0;
#pragma unroll
                        for (int j = 0; j < 4; j++) {
                            const int jj = h * 4 + j;
                            uint32_t av[TM];
#pragma unroll
                            for (int q4 = 0; q4 < TM / 4; q4++) {
                                const uint4 a4 = vload<uint4, uint32_t>(&S->a[jj * BM + m0 + q4 * 4]);
                                av[q4 * 4 + 0] = a4.x();
                                av[q4 * 4 + 1] = a4.y();
                                av[q4 * 4 + 2] = a4.z();
                                av[q4 * 4 + 3] = a4.w();
                            }
                            const uint4 wv = vload<uint4>(&S->w[jj * BN + c0]);
                            const uint32_t wt[4] = {wv.x(), wv.y(), wv.z(), wv.w()};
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
                    it.barrier(access::fence_space::local_space);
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
                    it.barrier(access::fence_space::local_space);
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
