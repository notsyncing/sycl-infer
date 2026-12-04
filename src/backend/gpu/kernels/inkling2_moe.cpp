// Grouped (CSR) routed-expert kernels for Inkling-2-Mini.
//
// WHY.  The per-token NVFP4 expert GEMV in inkling2.cpp reads each selected
// expert's weight plane once per token.  In a prefill chunk the same expert is
// selected by many tokens, so the plane is streamed many times.  The engine
// already groups pairs by expert (CSR), which lets one sub-group own an
// (expert, output-row) and reuse the decoded row across every slot of that
// expert.  These kernels do exactly that: the weight row is decoded into
// per-lane registers once, then the CSR slot loop only touches activations.
#include "inkling2_moe.h"

#include "kernel_utils.h"
#include "inkling2_ue4m3.h"
#include "quant.h"

namespace si {

using namespace sycl;
using namespace si::kd;

namespace {

// Largest K these kernels are built for is 2560.  NVFP4/Q5_K lanes own 72
// values at K=2304; Q8_0 lanes own one value per 32-block.  A private array
// this size spills to local memory on a wide row, but it is still read from L1
// for every slot instead of re-streaming the plane from global memory.
constexpr int kCsrMaxLaneVals = 80;

// ggml type-40 codebook and UE4M3 sub-block scale.  Duplicated from inkling2.cpp
// on purpose: this TU is brought up independently of the trunk forward.
inline float csr_nvfp4_code(uint8_t c) {
    static const float k[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    return (c & 8) ? -k[c & 7] : k[c & 7];
}

inline float csr_ue4m3(uint8_t u) {
    if (u == 0 || u == 0x7F) {
        return 0.f;
    }
    const int e = (u >> 3) & 0xF;
    const int m = u & 0x7;
    if (e == 0) {
        return ldexpf((float)m, -9);
    }
    return ldexpf(1.f + (float)m / 8.f, e - 7);
}

// Decode and dot one NVFP4 row for one activation.  The row is re-read from
// L1/L2 for each CSR slot instead of being staged in an 80-float private array;
// the array spilled to local memory and cut occupancy by 8x on A770.
inline float csr_nvfp4_row_dot(const uint8_t * w, const float * xp, int nb, int lane) {
    const int sblk = lane / 8;
    const int jj = lane % 8;
    float acc = 0.f;
    for (int b = 0; b < nb; b++) {
        const uint8_t * blk = w + (size_t)b * 36;
        const float d = csr_ue4m3(blk[sblk]);
        const uint8_t qs = blk[4 + sblk * 8 + jj];
        const int i0 = b * 64 + sblk * 16 + jj;
        acc += d * csr_nvfp4_code(qs & 0xF) * xp[i0];
        acc += d * csr_nvfp4_code(qs >> 4) * xp[i0 + 8];
    }
    return acc;
}

// Decode and dot one Q5_K row for one activation (same lane mapping as
// gemv_dec_vec_kernel<13>).
inline float csr_q5k_row_dot(const uint8_t * w, const float * xp, int nsb, int lane) {
    const int s = lane / 4;
    const int m = lane % 4;
    const int c = s / 2;
    const int half = s % 2;
    float acc = 0.f;
    for (int sb = 0; sb < nsb; sb++) {
        const uint8_t * blk = w + (size_t)sb * 176;
        const float d = fast_h2f(*(const uint16_t *)blk);
        const float dmin = fast_h2f(*(const uint16_t *)(blk + 2));
        uint8_t sc, mn;
        get_scale_min_k4(s, blk + 4, &sc, &mn);
        const float ds = d * sc;
        const float dm = dmin * mn;
        const uint8_t * qh = blk + 16 + 8 * m;
        const uint8_t * qb = blk + 48 + 32 * c + 8 * m;
        const uint2 q = *reinterpret_cast<const uint2 *>(qb);
        const int base = sb * 256 + 32 * s + 8 * m;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int nib = half ? (int)(((q.x() >> (8 * j)) & 0xFF) >> 4) : (int)((q.x() >> (8 * j)) & 0xF);
            const int hbit = ((qh[j] >> (2 * c + half)) & 1) << 4;
            acc += (ds * (float)(nib + hbit) - dm) * xp[base + j];
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int nib = half ? (int)(((q.y() >> (8 * j)) & 0xFF) >> 4) : (int)((q.y() >> (8 * j)) & 0xF);
            const int hbit = ((qh[j + 4] >> (2 * c + half)) & 1) << 4;
            acc += (ds * (float)(nib + hbit) - dm) * xp[base + 4 + j];
        }
    }
    return acc;
}

} // namespace

// ---------------------------------------------------------------------------
// NVFP4 gate/up.
void ink_nvfp4_csr_gate_up_launch(queue & q, const void * base, size_t plane_bytes, const int32_t * off,
                                  const int32_t * pair, const float * scales, const float * x, float * gu, int K,
                                  int N, int n_pairs, int x_stride, int n_expert) {
    (void)n_pairs;
    const int total_rows = n_expert * N;
    const int rows_per_wg = 4;
    const size_t n_wg = (size_t)((total_rows + rows_per_wg - 1) / rows_per_wg);
    const int nb = K / 64;
    q.parallel_for(nd_range<1>(n_wg * 128, 128), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int sg = (int)it.get_local_id(0) / 32;
        const int lane = (int)it.get_local_id(0) % 32;
        const int row = (int)it.get_group(0) * rows_per_wg + sg;
        if (row >= total_rows) {
            return;
        }
        const int e = row / N;
        const int r = row - e * N;
        const int p0 = off[e];
        const int p1 = off[e + 1];
        if (p0 >= p1) {
            return; // expert with no routed slot
        }
        const uint8_t * w = (const uint8_t *)base + (size_t)e * plane_bytes + (size_t)r * (size_t)nb * 36;
        const float alpha = scales ? scales[e] : 1.f;
        const sub_group g = it.get_sub_group();
        for (int p = p0; p < p1; p++) {
            const float * xp = x + (size_t)pair[p] * x_stride;
            float acc = csr_nvfp4_row_dot(w, xp, nb, lane);
            acc = sg_sum(acc, g);
            if (lane == 0) {
                gu[(size_t)p * N + r] = alpha * acc;
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Q5_K gate/up.
void ink_q5k_csr_gate_up_launch(queue & q, const void * base, size_t plane_bytes, const int32_t * off,
                                const int32_t * pair, const float * scales, const float * x, float * gu, int K,
                                int N, int n_pairs, int x_stride, int n_expert) {
    (void)n_pairs;
    (void)scales; // Q5_K carries its own scale; alpha is 1.
    const int total_rows = n_expert * N;
    const int rows_per_wg = 4;
    const size_t n_wg = (size_t)((total_rows + rows_per_wg - 1) / rows_per_wg);
    const int nsb = K / 256;
    q.parallel_for(nd_range<1>(n_wg * 128, 128), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int sg = (int)it.get_local_id(0) / 32;
        const int lane = (int)it.get_local_id(0) % 32;
        const int row = (int)it.get_group(0) * rows_per_wg + sg;
        if (row >= total_rows) {
            return;
        }
        const int e = row / N;
        const int r = row - e * N;
        const int p0 = off[e];
        const int p1 = off[e + 1];
        if (p0 >= p1) {
            return;
        }
        const uint8_t * w = (const uint8_t *)base + (size_t)e * plane_bytes + (size_t)r * (size_t)nsb * 176;
        const sub_group g = it.get_sub_group();
        for (int p = p0; p < p1; p++) {
            const float * xp = x + (size_t)pair[p] * x_stride;
            float acc = csr_q5k_row_dot(w, xp, nsb, lane);
            acc = sg_sum(acc, g);
            if (lane == 0) {
                gu[(size_t)p * N + r] = acc;
            }
        }
    });
}

// ---------------------------------------------------------------------------
// NVFP4 down.
void ink_nvfp4_csr_down_launch(queue & q, const void * base, size_t plane_bytes, const int32_t * off,
                               const int32_t * pair, const int32_t * pos, const float * scales, const float * wts,
                               const float * h, float * down, int K, int N, int n_pairs, int x_stride, int n_expert) {
    (void)n_pairs;
    (void)pair; // h/down are already in CSR slot order.
    const int total_rows = n_expert * N;
    const int rows_per_wg = 4;
    const size_t n_wg = (size_t)((total_rows + rows_per_wg - 1) / rows_per_wg);
    const int nb = K / 64;
    q.parallel_for(nd_range<1>(n_wg * 128, 128), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int sg = (int)it.get_local_id(0) / 32;
        const int lane = (int)it.get_local_id(0) % 32;
        const int row = (int)it.get_group(0) * rows_per_wg + sg;
        if (row >= total_rows) {
            return;
        }
        const int e = row / N;
        const int r = row - e * N;
        const int p0 = off[e];
        const int p1 = off[e + 1];
        if (p0 >= p1) {
            return;
        }
        const uint8_t * w = (const uint8_t *)base + (size_t)e * plane_bytes + (size_t)r * (size_t)nb * 36;
        const float se = scales ? scales[e] : 1.f;
        const sub_group g = it.get_sub_group();
        for (int p = p0; p < p1; p++) {
            const float * hp = h + (size_t)p * x_stride;
            float acc = csr_nvfp4_row_dot(w, hp, nb, lane);
            acc = sg_sum(acc, g);
            if (lane == 0) {
                down[(size_t)p * N + r] = se * wts[pos[p]] * acc;
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Q8_0 down.  Lane l owns value l of every 32-value block.
void ink_q8_csr_down_launch(queue & q, const void * base, size_t plane_bytes, const int32_t * off,
                            const int32_t * pair, const int32_t * pos, const float * scales, const float * wts,
                            const float * h, float * down, int K, int N, int n_pairs, int x_stride, int n_expert) {
    (void)n_pairs;
    (void)pair;
    (void)scales; // Q8_0 carries its own scale.
    const int total_rows = n_expert * N;
    const int rows_per_wg = 4;
    const size_t n_wg = (size_t)((total_rows + rows_per_wg - 1) / rows_per_wg);
    const int nb = K / 32;
    q.parallel_for(nd_range<1>(n_wg * 128, 128), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int sg = (int)it.get_local_id(0) / 32;
        const int lane = (int)it.get_local_id(0) % 32;
        const int row = (int)it.get_group(0) * rows_per_wg + sg;
        if (row >= total_rows) {
            return;
        }
        const int e = row / N;
        const int r = row - e * N;
        const int p0 = off[e];
        const int p1 = off[e + 1];
        if (p0 >= p1) {
            return;
        }
        const uint8_t * w = (const uint8_t *)base + (size_t)e * plane_bytes + (size_t)r * (size_t)nb * 34;
        const sub_group g = it.get_sub_group();
        for (int p = p0; p < p1; p++) {
            const float * hp = h + (size_t)p * x_stride;
            float acc = 0.f;
            for (int b = 0; b < nb; b++) {
                const uint8_t * blk = w + (size_t)b * 34;
                const float d = fast_h2f((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
                acc += d * (float)(int8_t)blk[2 + lane] * hp[b * 32 + lane];
            }
            acc = sg_sum(acc, g);
            if (lane == 0) {
                down[(size_t)p * N + r] = wts[pos[p]] * acc;
            }
        }
    });
}

// ---------------------------------------------------------------------------
// CSR reduction of the per-pair down projections.  `pos` maps pair id -> slot.
void ink_reduce_csr_launch(queue & q, const float * down, const int32_t * pos, int topk, int n_tok, int n_embd,
                           float * acc, const float * slot_scale) {
    q.parallel_for(range<1>((size_t)n_tok * (size_t)n_embd), [=](id<1> i) {
        const size_t idx = (size_t)i[0];
        const int t = (int)(idx / (size_t)n_embd);
        const int d = (int)(idx - (size_t)t * (size_t)n_embd);
        float s = 0.f;
        for (int j = 0; j < topk; j++) {
            const int slot = pos[(size_t)t * topk + j];
            s += down[(size_t)slot * (size_t)n_embd + d];
        }
        acc[idx] = s;
    });
}

} // namespace si
