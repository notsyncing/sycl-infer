#include "log.h"

#include "kernels.h"
#include "device/device_profile.h"
#include "kernel_utils.h"
#include "qsa_i4_dpas_zebin.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "common/env.h"
#ifdef SI_HAVE_DPAS_OCL
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/ext/oneapi/experimental/raw_kernel_arg.hpp>
#include <level_zero/ze_api.h>
#include <map>
#include <memory>
#include <mutex>
#endif

namespace si {

using namespace sycl;
using namespace si::kd;

// ---------------------------------------------------------------------------
// PF_ATTN_VEC=0: classic per-lane strided mapping
// Per queue: both of these defaults are per-device measurements (attn.vec and
// attn.dec_group are documented as off on both shipped parts for *opposite*
// reasons), so a split across cards must read its own card's value.  The env is
// the same everywhere and is cached by profile_flag.
static inline bool attn_vec_env(const sycl::queue & q) {
    return si::dev::profile_flag(q, "PF_ATTN_VEC", si::dev::for_queue(q).attn.vec != 0);
}

// ---------------------------------------------------------------------------
// Grouped attention (PF_DEC_GROUP=1; opt-in, decode and partial-split
// prefill).  n_head/n_head_kv query heads share one kv head (4 for this
// model), so the classic kernel - one warp per (row, token, head, split) -
// reads each kv head's K and V once per query head, i.e. 4x per key, which is
// what saturates L2 at long context.  Here one warp owns all HPG heads of a
// kv head: K/V are loaded once per key and reused from registers for every
// head, and the per-head arithmetic (dot product, online softmax, V
// accumulation) keeps the exact op sequence of the classic vectorized kernel,
// so the partials are bit-identical and argmax/top-1 cannot change by
// construction.
template <int HPG, typename KV>
static void attn_group_kernel(queue & q, const float * qbuf, const KV * kp_base, const KV * vp_base, float * partials,
                              const int32_t * tables, int n_head, int n_head_kv, int head_dim, int n_splits,
                              const step_info * info, float scale, int max_blocks, int n_rows, int n_real) {
    constexpr int HD = 256;
    const int qstride = n_head * 2 * head_dim;
    const int pstride = 2 + head_dim;
    // A query-head group owns HPG of the hpg_all = n_head/n_head_kv query
    // heads sharing one kv head; n_groups tiles the shared K/V stream when
    // hpg_all > HPG (qwen4exp is 8:1: HPG 2/4 lets a group keep the classic
    // per-head op sequence bit-identically while reusing each K/V load).
    const int hpg_all = (n_head_kv > 0 && n_head % n_head_kv == 0) ? n_head / n_head_kv : 0;
    const int n_groups = hpg_all > HPG ? hpg_all / HPG : 1;
    const int n_wg = n_rows * n_real * n_head_kv * n_groups * n_splits;
    q.parallel_for(nd_range<1>((size_t)n_wg * 32, 32), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int gid = it.get_group(0);
        const int s = gid % n_splits;
        int rem = gid / n_splits;
        const int g = rem % n_groups;
        rem /= n_groups;
        const int kvh = rem % n_head_kv;
        rem /= n_head_kv;
        const int t = rem % n_real;
        const int r = rem / n_real;
        const int h0 = (kvh * n_groups + g) * HPG;
        const int lane = it.get_local_id(0);
        const sub_group sgg = it.get_sub_group();
        float * part0 =
            partials + (((size_t)r * info->tpb + t) * n_head + h0) * n_splits * pstride + (size_t)s * pstride;

        if (r >= info->n_rows || t >= row_nr(info, r) || !info->active[r]) {
#pragma unroll
            for (int j = 0; j < HPG; j++) {
                float * part = part0 + (size_t)j * n_splits * pstride;
                if (lane == 0) {
                    part[0] = -INFINITY;
                    part[1] = 0.f;
                }
#pragma unroll
                for (int i = 0; i < HD / 32; i++) {
                    part[2 + lane + 32 * i] = 0.f;
                }
            }
            return;
        }
        const int pos = info->pos[r] + t;
        const int row = r * info->tpb + t;
        const int n_kv = pos + 1;
        const int chunk = (n_kv + n_splits - 1) / n_splits;
        const int t0 = s * chunk;
        const int t1 = sycl::min(t0 + chunk, n_kv);
        const int32_t * table = tables + (size_t)info->slot[r] * max_blocks;

        // same lane->dim mapping as the classic vectorized path: two coalesced
        // float4 chunks per lane, [4*lane, 4*lane+4) and + HD/2
        const int d0 = lane * 4;
        const int d1 = d0 + HD / 2;
        sycl::float4 qa[HPG], qb[HPG], aa[HPG], ab[HPG];
        float m[HPG], l[HPG];
#pragma unroll
        for (int j = 0; j < HPG; j++) {
            const float * qh = qbuf + (size_t)row * qstride + (size_t)(h0 + j) * 2 * head_dim;
            qa[j] = *reinterpret_cast<const sycl::float4 *>(qh + d0);
            qb[j] = *reinterpret_cast<const sycl::float4 *>(qh + d1);
            aa[j] = sycl::float4(0.f, 0.f, 0.f, 0.f);
            ab[j] = sycl::float4(0.f, 0.f, 0.f, 0.f);
            m[j] = -INFINITY;
            l[j] = 0.f;
        }
        for (int kk = t0; kk < t1; kk++) {
            const int kb = table[kk / kBlockSize];
            const int ko = kk % kBlockSize;
            const KV * kp = kp_base + (((size_t)kb * n_head_kv + kvh) * kBlockSize + ko) * head_dim;
            const KV * vp = vp_base + (((size_t)kb * n_head_kv + kvh) * kBlockSize + ko) * head_dim;
            // one K load and one V load per key, shared by all HPG heads
            const sycl::float4 ka = kv_ld4(kp + d0);
            const sycl::float4 kb4 = kv_ld4(kp + d1);
            const sycl::float4 va = kv_ld4(vp + d0);
            const sycl::float4 vb = kv_ld4(vp + d1);
#pragma unroll
            for (int j = 0; j < HPG; j++) {
                float dot = dot4(qa[j], ka) + dot4(qb[j], kb4);
                dot = sg_sum(dot, sgg) * scale;
                const float mnew = sycl::max(m[j], dot);
                const float e = sycl::exp(dot - mnew);
                const float corr = sycl::exp(m[j] - mnew);
                l[j] = l[j] * corr + e;
                aa[j] = fma4(va, e, mul4(aa[j], corr));
                ab[j] = fma4(vb, e, mul4(ab[j], corr));
                m[j] = mnew;
            }
        }
#pragma unroll
        for (int j = 0; j < HPG; j++) {
            float * part = part0 + (size_t)j * n_splits * pstride;
            if (lane == 0) {
                part[0] = m[j];
                part[1] = l[j];
            }
            *reinterpret_cast<sycl::float4 *>(part + 2 + d0) = aa[j];
            *reinterpret_cast<sycl::float4 *>(part + 2 + d1) = ab[j];
        }
    });
}

// ---------------------------------------------------------------------------
// Flash-style tiled prefill attention (i8/i4 KV, opt-in via PF_ATTN_FLASH=1).
//
// The classic kernel gives one warp one (row, token, query head, split), so
// every K/V row is read once per query head (HPG-fold redundancy, 6x on the
// 27B) and once per query token; at 16k that is ~1.66 TB of K/V reads per
// 512-token chunk at ~613 GB/s, i.e. bandwidth-bound.  This kernel keeps the
// per-key online softmax but stages a BK-key K/V block in SLM once and reuses
// it across a query tile of BQ tokens and all HPG query heads of the kv head
// (BQ*HPG-fold traffic cut).  One work-group = (row r, query tile qt, kv head,
// split s); one warp owns one (query, head) pair.  The partials layout is
// unchanged, so attn_combine_launch still merges it.
template <int HPG, typename KV>
static void attn_flash_kernel(queue & q, const float * qbuf, const KV * kp_base, const KV * vp_base,
                              const sycl::half * ksc_base, const sycl::half * vsc_base, float * partials,
                              const int32_t * tables, int n_head, int n_head_kv, int head_dim, int n_splits,
                              const step_info * info, float scale, int max_blocks, int n_rows, int n_real) {
    constexpr int HD = 256;
    constexpr int BQ = 4;  // query tokens per work-group
    constexpr int BK = 64; // keys staged per SLM block
    constexpr bool I4 = std::is_same_v<KV, uint8_t>;
    constexpr int ROW = I4 ? HD / 2 : HD; // pool elements per KV row
    constexpr int NSC = HD / 32;          // fp16 block scales per row
    const int qstride = n_head * 2 * head_dim;
    const int pstride = 2 + head_dim;
    const int n_qt = (kMaxT + BQ - 1) / BQ;
    const int n_wg = n_rows * n_qt * n_head_kv * n_splits;
    const int wg = BQ * HPG * 32;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<KV, 1> s_k((size_t)BK * ROW, h);
        sycl::local_accessor<KV, 1> s_v((size_t)BK * ROW, h);
        sycl::local_accessor<sycl::half, 1> s_ks((size_t)BK * NSC, h);
        sycl::local_accessor<sycl::half, 1> s_vs((size_t)BK * NSC, h);
        h.parallel_for(nd_range<1>((size_t)n_wg * wg, wg), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int gid = it.get_group(0);
            const int r = gid / (n_qt * n_head_kv * n_splits);
            const int rem0 = gid % (n_qt * n_head_kv * n_splits);
            const int qt = rem0 / (n_head_kv * n_splits);
            const int rem = rem0 % (n_head_kv * n_splits);
            const int kvh = rem / n_splits;
            const int s = rem % n_splits;
            const int h0 = kvh * HPG;
            const int tid = it.get_local_linear_id();
            const int warp = tid / 32;
            const int lane = tid % 32;
            const int ql = warp / HPG; // query token inside the tile
            const int j = warp % HPG;  // query head inside the kv group
            const int t = qt * BQ + ql;
            const sub_group sgg = it.get_sub_group();
            const bool valid = (t < row_nr(info, r)) && info->active[r];
            const int pos = valid ? info->pos[r] + t : -1;
            // Uniform key range for the whole work-group (barriers must be hit
            // the same number of times by every warp): the split covers
            // [0, max_nkv) of the tile's largest position, and each warp masks
            // the keys beyond its own causal bound below.
            const int tmax = info->active[r] ? sycl::min(qt * BQ + BQ, row_nr(info, r)) : 0;
            const int max_nkv = tmax > 0 ? info->pos[r] + tmax : 0;
            const int chunk = (max_nkv + n_splits - 1) / n_splits;
            const int t0 = s * chunk;
            const int t1 = sycl::min(t0 + chunk, max_nkv);
            const int32_t * table = tables + (size_t)info->slot[r] * max_blocks;
            const int d0 = lane * 4;
            const int d1 = d0 + HD / 2;
            const int row = r * info->tpb + t;
            float * part = partials + (((size_t)r * info->tpb + t) * n_head + h0 + j) * n_splits * pstride
                           + (size_t)s * pstride;
            sycl::float4 qa(0.f, 0.f, 0.f, 0.f), qb(0.f, 0.f, 0.f, 0.f);
            sycl::float4 aa(0.f, 0.f, 0.f, 0.f), ab(0.f, 0.f, 0.f, 0.f);
            float m = -INFINITY, l = 0.f;
            if (valid) {
                const float * qh = qbuf + (size_t)row * qstride + (size_t)(h0 + j) * 2 * head_dim;
                qa = *reinterpret_cast<const sycl::float4 *>(qh + d0);
                qb = *reinterpret_cast<const sycl::float4 *>(qh + d1);
            }
            for (int k0 = t0; k0 < t1; k0 += BK) {
                const int nk = sycl::min(BK, t1 - k0);
                for (int i = tid; i < nk * ROW; i += wg) {
                    const int k = i / ROW, jj = i % ROW;
                    const int kk = k0 + k;
                    const int kb = table[kk / kBlockSize];
                    const int ko = kk % kBlockSize;
                    const size_t unit = (size_t)kb * n_head_kv + kvh;
                    s_k[i] = kv_row_data(kp_base, unit, ko, head_dim)[jj];
                    s_v[i] = kv_row_data(vp_base, unit, ko, head_dim)[jj];
                }
                for (int i = tid; i < nk * NSC; i += wg) {
                    const int k = i / NSC, jj = i % NSC;
                    const int kk = k0 + k;
                    const int kb = table[kk / kBlockSize];
                    const int ko = kk % kBlockSize;
                    const size_t unit = (size_t)kb * n_head_kv + kvh;
                    s_ks[i] = kv_row_scales(ksc_base, unit, ko, head_dim)[jj];
                    s_vs[i] = kv_row_scales(vsc_base, unit, ko, head_dim)[jj];
                }
                sycl::group_barrier(it.get_group());
                if (valid) {
                    for (int k = 0; k < nk; k++) {
                        if (k0 + k > pos) {
                            break; // causal
                        }
                        sycl::float4 ka, kb4, va, vb;
                        if constexpr (I4) {
                            ka = i4_ld4(&s_k[k * ROW], d0);
                            kb4 = i4_ld4(&s_k[k * ROW], d1);
                            va = i4_ld4(&s_v[k * ROW], d0);
                            vb = i4_ld4(&s_v[k * ROW], d1);
                        } else {
                            ka = kv_ld4(&s_k[k * ROW] + d0);
                            kb4 = kv_ld4(&s_k[k * ROW] + d1);
                            va = kv_ld4(&s_v[k * ROW] + d0);
                            vb = kv_ld4(&s_v[k * ROW] + d1);
                        }
                        const float sA = (float)s_ks[k * NSC + lane / 8];
                        const float sB = (float)s_ks[k * NSC + 4 + lane / 8];
                        const float vsA = (float)s_vs[k * NSC + lane / 8];
                        const float vsB = (float)s_vs[k * NSC + 4 + lane / 8];
                        float dot = dot4(qa, ka) * sA + dot4(qb, kb4) * sB;
                        dot = sg_sum(dot, sgg) * scale;
                        const float mnew = sycl::max(m, dot);
                        const float e = sycl::exp(dot - mnew);
                        const float corr = sycl::exp(m - mnew);
                        l = l * corr + e;
                        aa = fma4(va, e * vsA, mul4(aa, corr));
                        ab = fma4(vb, e * vsB, mul4(ab, corr));
                        m = mnew;
                    }
                }
                sycl::group_barrier(it.get_group());
            }
            if (valid) {
                if (lane == 0) {
                    part[0] = m;
                    part[1] = l;
                }
                *reinterpret_cast<sycl::float4 *>(part + 2 + d0) = aa;
                *reinterpret_cast<sycl::float4 *>(part + 2 + d1) = ab;
            }
        });
    });
}

// ---------------------------------------------------------------------------
// f16 GQA prefill attention: key-per-lane QK, head-grouped K reuse in SLM.
//
// The classic kernel maps one warp to one (query token, query head, split):
// each key is dotted with a 32-lane reduction and exp'd per head, and every
// key's K/V is re-read once per query head.  For the f16 8:1 GQA geometry
// (qwen4exp: 16 heads / 2 kv heads, head_dim 256) the KV working set at a
// 1k chunk fits L2, so the classic call is bound by that redundant L2 traffic
// and by per-key subgroup reductions/exp.  This kernel keeps the f16 KV loads
// and every accumulation in f32 (no quantization), but changes the mapping:
//   * a work-group owns BQ=16 consecutive query tokens of one row, one kv head,
//     one query-head group (HG=2 heads of the 8 sharing that kv head) and one
//     split.  Its threads cooperatively convert each 32-key K block to f32 in
//     SLM in KD=64-dim passes (coalesced 16-byte half loads, padded 68-float
//     rows so the per-lane 16-byte reads are bank-conflict-free), so one K
//     conversion serves 16 tokens and HG heads; a warp owns one token and all
//     HG heads;
//   * each lane owns one key of the staged block.  QK accumulates the full
//     256-dim f32 dot sequentially per lane (four independent f32 partial sums
//     per head for FMA ILP), with no 32-lane reduction per key/head; the f32
//     block-online softmax needs one subgroup max/sum reduction + one exp per
//     (lane key, head) per 32-key block instead of per key;
//   * PV keeps the classic dim-per-lane output layout (lane owns 8 output
//     dims) so V rows are still coalesced 16-byte global loads; the per-key
//     weights are broadcast from the owning lane with select_from_group.
// Partials layout and the combine contract are unchanged.  The split key range
// is the WG's uniform partition of [0, max_nkv_tile) intersected with each
// token's causal range (a superset of that token's keys); this keeps all warps
// in the WG in lockstep for the K-stage barriers while attn_combine_launch
// merges the disjoint split ranges exactly as for the classic kernel.  Per-key
// arithmetic differs from classic only in fp32 association (4-way partial-sum
// dot followed by a pairwise add, 32-key block online softmax, tile-wide split
// boundaries); f16 KV values are unchanged and there is no quantized
// intermediate.
template <int HG>
static void attn_gqa_f16_kernel(queue & q, const float * qbuf, const sycl::half * kp_base, const sycl::half * vp_base,
                                float * partials, const int32_t * tables, int n_head, int n_head_kv, int n_splits,
                                const step_info * info, float scale, int max_blocks, int n_rows, int n_real, int qgate,
                                int n_grp) {
    constexpr int HD = 256;
    constexpr int BQ = 16;          // query tokens (warps) per work-group
    constexpr int D0 = 8;           // output dims per lane
    constexpr int BK = 32;          // keys per staged block (one per lane)
    constexpr int KD = 64;          // K dims staged per SLM pass (four passes per key block)
    constexpr int KSTRIDE = KD + 4; // 68 floats: 16B-aligned rows; 16B reads conflict-free
    const int qstride = n_head * qgate * HD;
    const int pstride = 2 + HD;
    const int n_qt = (n_real + BQ - 1) / BQ;
    const int n_wg = n_rows * n_qt * n_head_kv * n_grp * n_splits;
    const int wg = BQ * 32;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> s_k((size_t)BK * KSTRIDE, h);
        h.parallel_for(nd_range<1>((size_t)n_wg * wg, wg), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int gid = (int)it.get_group(0);
            const int tid = (int)it.get_local_id(0);
            const int warp = tid / 32;
            const int lane = tid % 32;
            const sub_group sgg = it.get_sub_group();
            const int s = gid % n_splits;
            int rem = gid / n_splits;
            const int g = rem % n_grp;
            rem /= n_grp;
            const int kvh = rem % n_head_kv;
            rem /= n_head_kv;
            const int qt = rem % n_qt;
            const int r = rem / n_qt;
            const int tt = qt * BQ + warp;
            const int row = r * info->tpb + tt;
            const int h0 = (kvh * n_grp + g) * HG;
            const bool in_range = tt < n_real;
            const bool row_ok = r < info->n_rows && info->active[r];
            const int rnr = row_ok ? row_nr(info, r) : 0;
            const int t_lo = qt * BQ;
            const int t_lim = sycl::min(rnr, n_real);
            const int t_hi = sycl::min(t_lo + BQ, t_lim);
            const bool wg_has = row_ok && t_hi > t_lo;
            const bool tokin = in_range && row_ok && tt < rnr;

            float m[HG], l[HG], acc[HG][D0];
#pragma unroll
            for (int h = 0; h < HG; h++) {
                m[h] = -INFINITY;
                l[h] = 0.f;
#pragma unroll
                for (int j = 0; j < D0; j++) {
                    acc[h][j] = 0.f;
                }
            }
            if (wg_has) {
                // WG-uniform key range: the partition of the tile's max causal
                // length; each token intersects it with its own causal prefix.
                const int max_nkv = info->pos[r] + t_hi;
                const int chunk = (max_nkv + n_splits - 1) / n_splits;
                const int t0 = s * chunk;
                const int t1 = sycl::min(t0 + chunk, max_nkv);
                const int pos_t = info->pos[r] + tt;
                const int lim = tokin ? sycl::min(t1, pos_t + 1) : t0;
                const int32_t * table = tables + (size_t)info->slot[r] * max_blocks;
                const float * qrow = qbuf + (size_t)(tokin ? row : 0) * qstride;
                for (int k0 = t0; k0 < t1; k0 += BK) {
                    const int nk = sycl::min(BK, t1 - k0);
                    const bool do_tok = tokin && lim > k0;
                    const bool key_valid = (k0 + lane) < lim;
                    float dot[HG][4];
#pragma unroll
                    for (int h = 0; h < HG; h++) {
#pragma unroll
                        for (int q = 0; q < 4; q++) {
                            dot[h][q] = 0.f;
                        }
                    }
                    for (int half = 0; half < HD / KD; half++) {
                        const int db = half * KD;
                        for (int c = tid; c < nk * (KD / 8); c += wg) {
                            const int rowk = c / (KD / 8);
                            const int ch = c % (KD / 8);
                            const int kk = k0 + rowk;
                            const int kb = table[kk / kBlockSize];
                            const int ko = kk % kBlockSize;
                            const sycl::half * src = kp_base +
                                (((size_t)kb * n_head_kv + kvh) * kBlockSize + ko) * HD + db + ch * 8;
                            const sycl::vec<sycl::half, 8> hv = vload<sycl::vec<sycl::half, 8>, sycl::half>(src);
                            float *dst = &s_k[rowk * KSTRIDE + ch * 8];
#pragma unroll
                            for (int j = 0; j < 8; j++) {
                                dst[j] = (float)hv[j];
                            }
                        }
                        sycl::group_barrier(it.get_group());
                        if (do_tok) {
                            const float * krow = &s_k[lane * KSTRIDE];
                            for (int d0 = 0; d0 < KD; d0 += D0) {
                                const sycl::float4 ka = vload<sycl::float4, float>(krow + d0);
                                const sycl::float4 kb = vload<sycl::float4, float>(krow + d0 + 4);
                                const float kvf[D0] = {ka.x(), ka.y(), ka.z(), ka.w(),
                                                       kb.x(), kb.y(), kb.z(), kb.w()};
#pragma unroll
                                for (int h = 0; h < HG; h++) {
                                    const float * qp = qrow + (size_t)(h0 + h) * qgate * HD + db + d0;
                                    const sycl::float4 qa = vload<sycl::float4, float>(qp);
                                    const sycl::float4 qb = vload<sycl::float4, float>(qp + 4);
                                    const float qv[8] = {qa.x(), qa.y(), qa.z(), qa.w(), qb.x(), qb.y(), qb.z(), qb.w()};
#pragma unroll
                                    for (int j = 0; j < D0; j++) {
                                        dot[h][j & 3] = sycl::fma(qv[j], kvf[j], dot[h][j & 3]);
                                    }
                                }
                            }
                        }
                        sycl::group_barrier(it.get_group());
                    }
                    if (do_tok) {
                        float e[HG];
#pragma unroll
                        for (int h = 0; h < HG; h++) {
                            const float dsum = (dot[h][0] + dot[h][1]) + (dot[h][2] + dot[h][3]);
                            const float dv = key_valid ? dsum * scale : -INFINITY;
                            const float mx = sg_max(dv, sgg);
                            const float mn = sycl::fmax(m[h], mx);
                            const float corr = sycl::exp(m[h] - mn);
                            const float ev = key_valid ? sycl::exp(dv - mn) : 0.f;
                            e[h] = ev;
                            l[h] = l[h] * corr + sg_sum(ev, sgg);
                            m[h] = mn;
#pragma unroll
                            for (int j = 0; j < D0; j++) {
                                acc[h][j] *= corr;
                            }
                        }
                        const int cnt = sycl::min(32, lim - k0);
                        for (int src = 0; src < cnt; src++) {
                            const int kk = k0 + src;
                            const int kb = table[kk / kBlockSize];
                            const int ko = kk % kBlockSize;
                            const sycl::half * vp =
                                vp_base + (((size_t)kb * n_head_kv + kvh) * kBlockSize + ko) * HD + (size_t)lane * D0;
                            const sycl::vec<sycl::half, 8> vh = vload<sycl::vec<sycl::half, 8>, sycl::half>(vp);
                            const sycl::id<1> si{(size_t)src};
                            float wv[HG];
#pragma unroll
                            for (int h = 0; h < HG; h++) {
                                wv[h] = sycl::select_from_group(sgg, e[h], si);
                            }
                            float vf[D0];
#pragma unroll
                            for (int j = 0; j < D0; j++) {
                                vf[j] = (float)vh[j];
                            }
#pragma unroll
                            for (int h = 0; h < HG; h++) {
#pragma unroll
                                for (int j = 0; j < D0; j++) {
                                    acc[h][j] = sycl::fma(wv[h], vf[j], acc[h][j]);
                                }
                            }
                        }
                    }
                }
            }
            if (in_range) {
#pragma unroll
                for (int h = 0; h < HG; h++) {
                    float * part =
                        partials + (((size_t)row * n_head + (size_t)(h0 + h)) * n_splits + (size_t)s) * pstride;
                    if (lane == 0) {
                        part[0] = m[h];
                        part[1] = l[h];
                    }
#pragma unroll
                    for (int j = 0; j < D0; j++) {
                        part[2 + lane * D0 + j] = acc[h][j];
                    }
                }
            }
        });
    });
}

// PF_ATTN_F16V2 (default 2 = bit-identical): dedicated f16 prefill kernel with
// the classic one-warp-per-(row,token,head,split) grid (the A770's 31k warps
// stay) and the same partials/combine contract.
//   mode 1 (EXACT=false): classic d0/d1 dot/load layout + hardware exp
//     (sycl::native::exp, first-key -inf guarded, clamped at -87) + single-fma
//     new-max rescale.  Measured 76.2 -> 66.2 ms attn core; near-exact
//     (partial max|diff| 4.8e-7) but flips MoE-routing near-ties on low-margin
//     prompts.
//   mode 2 (EXACT=true): exactly the classic arithmetic (sycl::exp and
//     fma4(va, 1, mul4(aa, corr))) in the dedicated kernel, so the output is
//     bit-identical to the classic vectorized f16 kernel.
// f16 KV and f32 accumulation are unchanged; partial m stays in natural-log
// units so attn_combine is unchanged.  The block-hoisted paged-table loop and
// the 8-contiguous-dim / 16-byte half8 load variant were both slower on A770
// and are not kept.
template <bool EXACT>
static void attn_f16_v2_launch(queue & q, const float * qbuf, const float * gate, const sycl::half * kp_base,
                               const sycl::half * vp_base, float * partials, const int32_t * tables, int n_head,
                               int n_head_kv, int n_splits, const step_info * info, float scale, int max_blocks,
                               int n_rows, int n_real, float * out, int qgate) {
    constexpr int HD = 256;
    const int qstride = n_head * qgate * HD;
    const int pstride = 2 + HD;
    const bool fuse = out != nullptr && n_splits == 1;
    const int n_wg = n_rows * n_real * n_head * n_splits;
    // PF_ATTN_ORDER=1: same warp set, permuted so the hpg query heads that
    // share one KV head are adjacent warps at the same (row, token, split) and
    // read the same K/V rows in lockstep (L1/L2 GQA reuse).  Arithmetic and
    // partials are unchanged (bit-identical).
    const int hpg = (n_head_kv > 0 && n_head % n_head_kv == 0) ? n_head / n_head_kv : 0;
    const bool order = hpg > 0 && si::env::i32("PF_ATTN_ORDER", 1) != 0;
    q.parallel_for(nd_range<1>((size_t)n_wg * 32, 32), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int gid = it.get_group(0);
        const int per_r = n_head * n_splits;
        const int r = gid / (n_real * per_r);
        const int rem0 = gid % (n_real * per_r);
        const int t = rem0 / per_r;
        const int rr = rem0 % per_r;
        int h, s;
        if (order) {
            const int hl = rr % hpg;
            const int tmp = rr / hpg;
            s = tmp % n_splits;
            const int kvh = tmp / n_splits;
            h = kvh * hpg + hl;
        } else {
            h = rr / n_splits;
            s = rr % n_splits;
        }
        const int lane = it.get_local_id(0);
        const sub_group sgg = it.get_sub_group();
        float * part =
            partials + (((size_t)r * info->tpb + t) * n_head + h) * n_splits * pstride + (size_t)s * pstride;
        if (r >= info->n_rows || t >= row_nr(info, r) || !info->active[r]) {
            if (lane == 0) {
                part[0] = -INFINITY;
                part[1] = 0.f;
            }
#pragma unroll
            for (int i = 0; i < HD / 32; i++) {
                part[2 + lane + 32 * i] = 0.f;
            }
            return;
        }
        const int pos = info->pos[r] + t;
        const int row = r * info->tpb + t;
        const int n_kv = pos + 1;
        const int chunk = (n_kv + n_splits - 1) / n_splits;
        const int t0 = s * chunk;
        const int t1 = sycl::min(t0 + chunk, n_kv);
        const float * qrow = qbuf + (size_t)row * qstride + (size_t)h * qgate * HD;
        const int kvh = (h * n_head_kv) / n_head;
        const int32_t * table = tables + (size_t)info->slot[r] * max_blocks;
        const int d0 = lane * 4;
        const int d1 = d0 + HD / 2;
        const sycl::float4 qa = *reinterpret_cast<const sycl::float4 *>(qrow + d0);
        const sycl::float4 qb = *reinterpret_cast<const sycl::float4 *>(qrow + d1);
        sycl::float4 aa(0.f, 0.f, 0.f, 0.f), ab(0.f, 0.f, 0.f, 0.f);
        float m = -INFINITY, l = 0.f;
        for (int kk = t0; kk < t1; kk++) {
            const int kb = table[kk / kBlockSize];
            const int ko = kk % kBlockSize;
            const size_t unit = (size_t)kb * n_head_kv + kvh;
            const sycl::half * kp = kv_row_data(kp_base, unit, ko, HD);
            const sycl::half * vp = kv_row_data(vp_base, unit, ko, HD);
            const sycl::float4 ka = kv_ld4(kp + d0);
            const sycl::float4 kb4 = kv_ld4(kp + d1);
            const sycl::float4 va = kv_ld4(vp + d0);
            const sycl::float4 vb = kv_ld4(vp + d1);
            float dot = dot4(qa, ka) + dot4(qb, kb4);
            dot = sg_sum(dot, sgg) * scale;
            if (dot > m) {
                const float corr = EXACT ? sycl::exp(m - dot)
                                         : ((m == -INFINITY) ? 0.f
                                                             : sycl::native::exp(sycl::fmax(m - dot, -87.f)));
                m = dot;
                l = l * corr + 1.0f;
                if constexpr (EXACT) {
                    aa = fma4(va, 1.0f, mul4(aa, corr));
                    ab = fma4(vb, 1.0f, mul4(ab, corr));
                } else {
                    aa = fma4(aa, corr, va);
                    ab = fma4(ab, corr, vb);
                }
            } else {
                const float e = EXACT ? sycl::exp(dot - m)
                                      : sycl::native::exp(sycl::fmax(dot - m, -87.f));
                l += e;
                aa = fma4(va, e, aa);
                ab = fma4(vb, e, ab);
            }
        }
        if (fuse) {
            const float * gb = gate ? gate + (size_t)row * qstride + (size_t)h * qgate * HD + HD : nullptr;
            float * ob = out + (size_t)row * n_head * HD + (size_t)h * HD;
            sycl::float4 oa, obb;
            for (int j = 0; j < 4; j++) {
                oa[j] = (l > 0.f ? aa[j] / l : 0.f) * (gb ? sigmoid_f(gb[d0 + j]) : 1.f);
                obb[j] = (l > 0.f ? ab[j] / l : 0.f) * (gb ? sigmoid_f(gb[d1 + j]) : 1.f);
            }
            *reinterpret_cast<sycl::float4 *>(ob + d0) = oa;
            *reinterpret_cast<sycl::float4 *>(ob + d1) = obb;
            return;
        }
        if (lane == 0) {
            part[0] = m;
            part[1] = l;
        }
        *reinterpret_cast<sycl::float4 *>(part + 2 + d0) = aa;
        *reinterpret_cast<sycl::float4 *>(part + 2 + d1) = ab;
    });
}

// PF_ATTN_FLASH=1 enables the flash tiled prefill attention.  It is opt-in
// (default off): the prototype stages K/V in SLM and does FA-2 sub-blocks, but
// measured on 2x A770 it is *not* faster than the classic kernel (96 vs 140
// t/s pp512 at 16k), because the classic is bound by the per-score arithmetic
// (the 32-lane dot + sub-group reduction + exp chain), not by the redundant
// K/V traffic that the tiling removes.  Beating it needs the dot in int8/dp4a
// and a key-per-lane mapping, not just tiling.
static inline bool attn_flash_env() {
    static const bool v = [] {
        const char * e = si::env::str("PF_ATTN_FLASH");
        return e && atoi(e) != 0;
    }();
    return v;
}

// PF_DEC_GROUP=1 enables the grouped kernel; it is opt-in because on the Iris
// Xe the classic kernel is measurably faster (it has 4x the warps: the K/V
// redundancy is served by L2 and the extra parallelism wins).  The grouped path
// needs a non-fused call (out == nullptr) and n_head = 4 * n_head_kv with the
// 256-wide head.
static inline int dec_group_env(const sycl::queue & q) {
    // the grouped decode kernel has n_head_kv instead of n_head workgroups; it
    // is off on BOTH parts but for opposite measured reasons (A770: 5x slower at
    // 64k; Iris Xe: measurably faster for the classic kernel, which has 4x the
    // warps).  The default belongs in the profile because it is a per-device
    // measurement, so it is read from this queue's card, not the first one.
    return si::dev::profile_flag(q, "PF_DEC_GROUP", si::dev::for_queue(q).attn.dec_group != 0) ? 1 : 0;
}

#ifdef SI_HAVE_DPAS_OCL
// Dense i4 attention for QSA's dense-equivalent prefix (positions <= idx_top_k)
// on Xe-HPG.  The classic kernel unpacks i4 nibbles per head into scalar f32
// dot products; this mixed-DPAS K + f16-DPAS P*V kernel processes 8 query heads
// per workgroup at 32-key chunks (see qsa_i4_dpas.cl).  Loaded from the same
// embedded OpenCL module as the sparse QSA i4 kernel, under its own kernel name.
struct attn_i4_dpas_slot {
    ze_module_handle_t mod = nullptr;
    ze_kernel_handle_t zk = nullptr;
    std::unique_ptr<sycl::kernel> sk;
    bool tried = false;
    bool ok = false;
};

std::mutex & attn_i4_dpas_mu() {
    static std::mutex m;
    return m;
}

std::map<const queue *, std::unique_ptr<attn_i4_dpas_slot>> & attn_i4_dpas_reg() {
    static std::map<const queue *, std::unique_ptr<attn_i4_dpas_slot>> r;
    return r;
}

bool load_attn_i4_dpas(queue & q, attn_i4_dpas_slot & s) {
    if (s.tried) return s.ok;
    s.tried = true;
    if (qsa_i4_dpas_zebin::kZebinSize == 0) return false;
    try {
        ze_context_handle_t zctx =
                sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
        ze_device_handle_t zdev =
                sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_device());
        ze_module_desc_t md{};
        md.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
        md.format = ZE_MODULE_FORMAT_NATIVE;
        md.inputSize = qsa_i4_dpas_zebin::kZebinSize;
        md.pInputModule = qsa_i4_dpas_zebin::kZebin;
        if (zeModuleCreate(zctx, zdev, &md, &s.mod, nullptr) != ZE_RESULT_SUCCESS) return false;
        ze_kernel_desc_t kd{};
        kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
        kd.pKernelName = "qsa_i4_dense_dpas";
        if (zeKernelCreate(s.mod, &kd, &s.zk) != ZE_RESULT_SUCCESS) {
            zeModuleDestroy(s.mod);
            s.mod = nullptr;
            return false;
        }
        zeKernelSetGroupSize(s.zk, 32, 1, 1);
        auto kb = sycl::make_kernel_bundle<sycl::backend::ext_oneapi_level_zero,
                                           sycl::bundle_state::executable>(
                sycl::backend_input_t<sycl::backend::ext_oneapi_level_zero,
                                      sycl::kernel_bundle<sycl::bundle_state::executable>>{
                        s.mod, sycl::ext::oneapi::level_zero::ownership::keep},
                q.get_context());
        auto sk = sycl::make_kernel<sycl::backend::ext_oneapi_level_zero>(
                sycl::backend_input_t<sycl::backend::ext_oneapi_level_zero, sycl::kernel>{
                        kb, s.zk, sycl::ext::oneapi::level_zero::ownership::keep},
                q.get_context());
        s.sk = std::make_unique<sycl::kernel>(std::move(sk));
        s.ok = true;
    } catch (...) {
        s.ok = false;
    }
    return s.ok;
}

attn_i4_dpas_slot * attn_i4_dpas_state(queue & q) {
    std::lock_guard<std::mutex> lk(attn_i4_dpas_mu());
    auto it = attn_i4_dpas_reg().find(&q);
    if (it != attn_i4_dpas_reg().end()) return it->second->ok ? it->second.get() : nullptr;
    auto st = std::make_unique<attn_i4_dpas_slot>();
    if (std::strcmp(si::dev::for_queue(q).key, "arc_a770") != 0
        || q.get_device().get_backend() != sycl::backend::ext_oneapi_level_zero || !load_attn_i4_dpas(q, *st)) {
        attn_i4_dpas_reg().emplace(&q, std::move(st));
        return nullptr;
    }
    auto * raw = st.get();
    attn_i4_dpas_reg().emplace(&q, std::move(st));
    return raw;
}

static bool attn_i4_dense_dpas_launch(queue & q, const float * qbuf, const void * kpool, const void * vpool,
                                     const void * kscales, const void * vscales, float * partials,
                                     const int32_t * tables, const step_info * info, int max_blocks,
                                     int n_head_kv, int n_splits, int n_rows, int n_real, float scale) {
    attn_i4_dpas_slot * st = attn_i4_dpas_state(q);
    if (!st || n_rows <= 0 || n_real <= 0 || n_splits <= 0 || n_head_kv <= 0 || max_blocks <= 0 || !info
        || !tables || !partials) {
        return false;
    }
    const long long total = (long long)n_rows * n_real * n_head_kv * n_splits;
    if (total <= 0 || total > 0x7fffffffLL / 32) return false;
    void * p_q = (void *)qbuf;
    void * p_k = (void *)kpool;
    void * p_v = (void *)vpool;
    void * p_ks = (void *)kscales;
    void * p_vs = (void *)vscales;
    void * p_part = (void *)partials;
    void * p_tab = (void *)tables;
    void * p_info = (void *)info;
    const sycl::kernel & sk = *st->sk;
    q.submit([&](sycl::handler & h) {
        int idx = 0;
        auto reg = [&](const void * p, size_t sz) {
            h.set_arg(idx++, sycl::ext::oneapi::experimental::raw_kernel_arg(p, sz));
        };
        reg(&p_q, sizeof(p_q));
        reg(&p_k, sizeof(p_k));
        reg(&p_v, sizeof(p_v));
        reg(&p_ks, sizeof(p_ks));
        reg(&p_vs, sizeof(p_vs));
        reg(&p_part, sizeof(p_part));
        reg(&p_tab, sizeof(p_tab));
        reg(&p_info, sizeof(p_info));
        reg(&max_blocks, sizeof(max_blocks));
        reg(&n_head_kv, sizeof(n_head_kv));
        reg(&n_splits, sizeof(n_splits));
        reg(&n_real, sizeof(n_real));
        reg(&scale, sizeof(scale));
        h.parallel_for(sycl::nd_range<1>((size_t)total * 32, 32), sk);
    });
    return true;
}
#endif

void attn_launch(queue & q, const float * qbuf, const float * gate, const void * kpool, const void * vpool,
                 float * partials, const int32_t * tables, int n_head, int n_head_kv, int head_dim, int n_splits,
                 const step_info * info, float scale, int max_blocks, int n_rows, int n_real, float * out, int group,
                 const void * kscales, const void * vscales, const step_info * info_host) {
    constexpr int HD = 256;
    // the two-float4-per-lane mapping below is specific to head_dim 256;
    // narrower heads (Qwen2-VL is 64) take the scalar lane+32*i path.
    const bool avec = attn_vec_env(q) && head_dim == HD;
    // Qwen3.5's q projection interleaves q and the output gate per head
    // (`[head][q|gate]`); Qwen2/Qwen2-VL carry no gate and the projection writes
    // `[head][q]`.  The head stride follows the presence of the gate buffer.
    const int qgate = gate ? 2 : 1;
    const int qstride = n_head * qgate * head_dim;
    const int pstride = 2 + head_dim;
    const bool fuse = out != nullptr && n_splits == 1;
    const int n_wg = n_rows * n_real * n_head * n_splits;
#ifdef SI_HAVE_DPAS_OCL
    // Dense i4 QSA prefix: DPAS K + f16 DPAS P*V on the A770 (profile
    // qsa_i4_dpas).  PF_ATTN_I4_DPAS=0 restores the classic i4 kernels.
    if (group < 0 && !fuse && head_dim == HD && n_head_kv > 0 && n_head == 8 * n_head_kv && n_rows > 0
        && n_rows <= kMaxB && n_real > 0 && n_real <= kMaxT && n_splits > 0 && kv_k_dtype() == kv_dtype_t::i4
        && kv_v_dtype() == kv_dtype_t::i4 && kscales && vscales && partials && tables && info) {
        const si::dev::profile & dp = si::dev::for_queue(q);
        if (si::dev::profile_flag(q, "PF_ATTN_I4_DPAS", dp.attn.qsa_i4_dpas != 0) != 0
            && attn_i4_dense_dpas_launch(q, qbuf, kpool, vpool, kscales, vscales, partials, tables, info, max_blocks,
                                         n_head_kv, n_splits, n_rows, n_real, scale)) {
            return;
        }
    }
#endif
    // XMX (oneDNN int8) attention: the fused mode-2 shape and the non-fused
    // (partials) mode-1/tail shape.  Opt-in: PF_ATTN_XMX=1.
    if (n_real > 1 && head_dim == HD) {
        if (attn_xmx_f16_launch(q, qbuf, gate, kpool, vpool, partials, tables, n_head, n_head_kv, head_dim, n_splits,
                                info, scale, max_blocks, n_rows, n_real, out, kscales, vscales, info_host)) {
            return;
        }
        if (attn_xmx_launch(q, qbuf, gate, kpool, vpool, partials, tables, n_head, n_head_kv, head_dim, n_splits,
                            info, scale, max_blocks, n_rows, n_real, out, kscales, vscales, info_host)) {
            return;
        }
    }
    // flash tiled prefill attention for i8/i4 KV (see attn_flash_kernel).
    // n_real > 1 restricts it to the prefill path: the single-token decode
    // keeps the dedicated classic/grouped kernels.
    if (!fuse && n_real > 1 && attn_flash_env() && head_dim == HD && n_head_kv > 0 && n_head % n_head_kv == 0
        && (n_head / n_head_kv == 4 || n_head / n_head_kv == 6) && kv_k_dtype() == kv_v_dtype()
        && kv_dtype_has_scales(kv_k_dtype())) {
        const int hpg = n_head / n_head_kv;
        static const bool dbg = si::env::flag("PF_ATTN_DBG");
        if (dbg) {
            si::logf("[attn] flash kernel: hpg=%d n_splits=%d n_rows=%d n_real=%d\n", hpg, n_splits, n_rows,
                    n_real);
        }
        const sycl::half * ksc = (const sycl::half *)kscales;
        const sycl::half * vsc = (const sycl::half *)vscales;
        auto fk = [&](const auto * kp, const auto * vp) {
            if (hpg == 4) {
                attn_flash_kernel<4>(q, qbuf, kp, vp, ksc, vsc, partials, tables, n_head, n_head_kv, head_dim, n_splits,
                                     info, scale, max_blocks, n_rows, n_real);
            } else {
                attn_flash_kernel<6>(q, qbuf, kp, vp, ksc, vsc, partials, tables, n_head, n_head_kv, head_dim, n_splits,
                                     info, scale, max_blocks, n_rows, n_real);
            }
        };
        if (kv_k_dtype() == kv_dtype_t::i8) {
            fk((const int8_t *)kpool, (const int8_t *)vpool);
        } else {
            fk((const uint8_t *)kpool, (const uint8_t *)vpool);
        }
        return;
    }
    // f16 8:1 GQA prefill (key-per-lane, head-grouped; see attn_gqa_f16_kernel).
    // Auto-only (group < 0): group=0 keeps the classic path for A/B and
    // group=1 keeps the existing grouped-kernel contract for the stage test.
    // PF_Q4_ATTN_G8=0 restores the classic kernel for an A/B.
    const int hpg = (n_head_kv > 0 && n_head % n_head_kv == 0) ? n_head / n_head_kv : 0;
    if (group < 0 && !fuse && n_real > 1 && n_real <= kMaxT && n_rows > 0 && n_rows <= kMaxB && head_dim == HD
        && hpg == 8 && n_splits > 0 && n_splits <= kMaxSplits && kv_k_dtype() == kv_dtype_t::f16
        && kv_v_dtype() == kv_dtype_t::f16) {
        const si::dev::profile & dp = si::dev::for_queue(q);
        const bool g8 = si::dev::profile_flag(q, "PF_Q4_ATTN_G8", dp.decode.attn_g8_pf != 0);
        if (g8 && dp.hw.max_work_group_size >= 512 && dp.hw.local_mem_size >= 32 * (64 + 4) * 4) {
            const int qgate = gate ? 2 : 1;
            attn_gqa_f16_kernel<2>(q, qbuf, (const sycl::half *)kpool, (const sycl::half *)vpool, partials, tables,
                                   n_head, n_head_kv, n_splits, info, scale, max_blocks, n_rows, n_real, qgate, 4);
            return;
        }
    }
    const int grp = group >= 0 ? group : dec_group_env(q);
    // the grouped kernel has no int8/int4 path (it reuses kv_ld4 on a full row)
    if (grp && !kv_dtype_has_scales(kv_k_dtype()) && !kv_dtype_has_scales(kv_v_dtype()) && !fuse && head_dim == HD
        && n_head_kv > 0 && n_head % n_head_kv == 0 && n_head / n_head_kv == 4) {
        switch (kv_k_dtype()) {
        case kv_dtype_t::f32:
            attn_group_kernel<4>(q, qbuf, (const float *)kpool, (const float *)vpool, partials, tables, n_head,
                                 n_head_kv, head_dim, n_splits, info, scale, max_blocks, n_rows, n_real);
            return;
        case kv_dtype_t::bf16:
            attn_group_kernel<4>(q, qbuf, (const sycl::ext::oneapi::bfloat16 *)kpool,
                                 (const sycl::ext::oneapi::bfloat16 *)vpool, partials, tables, n_head, n_head_kv,
                                 head_dim, n_splits, info, scale, max_blocks, n_rows, n_real);
            return;
        case kv_dtype_t::f16:
            attn_group_kernel<4>(q, qbuf, (const sycl::half *)kpool, (const sycl::half *)vpool, partials, tables,
                                 n_head, n_head_kv, head_dim, n_splits, info, scale, max_blocks, n_rows, n_real);
            return;
        case kv_dtype_t::i8: // quantized: no grouped path (excluded by the guard above)
        case kv_dtype_t::i4: break;
        }
    }
    // PF_ATTN_F16V2 (default 2 = exact; 1 = near-exact, 0 = classic): dedicated f16 prefill kernel, see
    // attn_f16_v2_launch.  Mode 1 is the near-exact hardware-exp + fma form;
    // mode 2 is the bit-identical classic-arithmetic form.  With the env unset
    // the classic kernel below is unchanged.
    const int f16v2_mode = si::env::i32("PF_ATTN_F16V2", 2);
    if (f16v2_mode > 0 && avec && n_real > 1 && kv_k_dtype() == kv_dtype_t::f16
        && kv_v_dtype() == kv_dtype_t::f16) {
        if (f16v2_mode >= 2) {
            attn_f16_v2_launch<true>(q, qbuf, gate, (const sycl::half *)kpool, (const sycl::half *)vpool, partials,
                                     tables, n_head, n_head_kv, n_splits, info, scale, max_blocks, n_rows, n_real,
                                     out, qgate);
        } else {
            attn_f16_v2_launch<false>(q, qbuf, gate, (const sycl::half *)kpool, (const sycl::half *)vpool, partials,
                                      tables, n_head, n_head_kv, n_splits, info, scale, max_blocks, n_rows, n_real,
                                      out, qgate);
        }
        return;
    }
    auto launch = [&](const auto * kp_base, const auto * vp_base, const sycl::half * ksc_base,
                      const sycl::half * vsc_base) {
        using KV = std::remove_cv_t<std::remove_pointer_t<decltype(kp_base)>>;
        using VV = std::remove_cv_t<std::remove_pointer_t<decltype(vp_base)>>;
        constexpr bool I8 = std::is_same_v<KV, int8_t>;
        constexpr bool I4 = std::is_same_v<KV, uint8_t>;
        constexpr bool V8 = std::is_same_v<VV, int8_t>;
        constexpr bool V4 = std::is_same_v<VV, uint8_t>;
        q.parallel_for(nd_range<1>((size_t)n_wg * 32, 32), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int gid = it.get_group(0);
            const int r = gid / (n_real * n_head * n_splits);
            const int rem0 = gid % (n_real * n_head * n_splits);
            const int t = rem0 / (n_head * n_splits);
            const int rem = rem0 % (n_head * n_splits);
            const int h = rem / n_splits;
            const int s = rem % n_splits;
            const int lane = it.get_local_id(0);
            const sub_group sgg = it.get_sub_group();
            float * part =
                partials + (((size_t)r * info->tpb + t) * n_head + h) * n_splits * pstride + (size_t)s * pstride;

            if (r >= info->n_rows || t >= row_nr(info, r) || !info->active[r]) {
                if (lane == 0) {
                    part[0] = -INFINITY;
                    part[1] = 0.f;
                }
#pragma unroll
                for (int i = 0; i < head_dim / 32; i++) {
                    part[2 + lane + 32 * i] = 0.f;
                }
                return;
            }
            const int pos = info->pos[r] + t;
            const int row = r * info->tpb + t;
            const int n_kv = pos + 1;
            const int chunk = (n_kv + n_splits - 1) / n_splits;
            const int t0 = s * chunk;
            const int t1 = sycl::min(t0 + chunk, n_kv);

            const float * q = qbuf + (size_t)row * qstride + (size_t)h * qgate * head_dim;
            const int kvh = (h * n_head_kv) / n_head;
            const int32_t * table = tables + (size_t)info->slot[r] * max_blocks;

            // each lane owns 8 *contiguous* head dimensions (4x fewer load
            // instructions; the partials layout is unchanged)
            if (avec) {
                // two 16-byte chunks per lane, both warp-coalesced:
                // chunk A = floats [4*lane, 4*lane+4), chunk B = + HD/2
                const int d0 = lane * 4;
                const int d1 = d0 + HD / 2;
                const sycl::float4 qa = *reinterpret_cast<const sycl::float4 *>(q + d0);
                const sycl::float4 qb = *reinterpret_cast<const sycl::float4 *>(q + d1);
                sycl::float4 aa(0.f, 0.f, 0.f, 0.f), ab(0.f, 0.f, 0.f, 0.f);
                float m = -INFINITY, l = 0.f;
                for (int kk = t0; kk < t1; kk++) {
                    const int kb = table[kk / kBlockSize];
                    const int ko = kk % kBlockSize;
                    const size_t unit = (size_t)kb * n_head_kv + kvh;
                    const auto * kp = kv_row_data(kp_base, unit, ko, head_dim);
                    const auto * vp = kv_row_data(vp_base, unit, ko, head_dim);
                    sycl::float4 ka, kb4, va, vb;
                    if constexpr (I4) {
                        ka = i4_ld4(kp, d0);
                        kb4 = i4_ld4(kp, d1);
                    } else {
                        ka = kv_ld4(kp + d0);
                        kb4 = kv_ld4(kp + d1);
                    }
                    if constexpr (V4) {
                        va = i4_ld4(vp, d0);
                        vb = i4_ld4(vp, d1);
                    } else {
                        va = kv_ld4(vp + d0);
                        vb = kv_ld4(vp + d1);
                    }
                    float dot;
                    if constexpr (I8 || I4) {
                        // the two 4-dim chunks of a lane sit in blocks lane/8 and
                        // 4 + lane/8; the block scale multiplies the chunk's dot4
                        const auto * ks = kv_row_scales(ksc_base, unit, ko, head_dim);
                        const float sA = (float)ks[lane / 8];
                        const float sB = (float)ks[4 + lane / 8];
                        dot = dot4(qa, ka) * sA + dot4(qb, kb4) * sB;
                    } else {
                        dot = dot4(qa, ka) + dot4(qb, kb4);
                    }
                    dot = sg_sum(dot, sgg) * scale;
                    if (dot > m) {
                        const float corr = sycl::exp(m - dot);
                        m = dot;
                        l = l * corr + 1.0f;
                        if constexpr (V8 || V4) {
                            const auto * vs = kv_row_scales(vsc_base, unit, ko, head_dim);
                            aa = fma4(va, (float)vs[lane / 8], mul4(aa, corr));
                            ab = fma4(vb, (float)vs[4 + lane / 8], mul4(ab, corr));
                        } else {
                            aa = fma4(va, 1.0f, mul4(aa, corr));
                            ab = fma4(vb, 1.0f, mul4(ab, corr));
                        }
                    } else {
                        const float e = sycl::exp(dot - m);
                        l += e;
                        if constexpr (V8 || V4) {
                            const auto * vs = kv_row_scales(vsc_base, unit, ko, head_dim);
                            aa = fma4(va, e * (float)vs[lane / 8], aa);
                            ab = fma4(vb, e * (float)vs[4 + lane / 8], ab);
                        } else {
                            aa = fma4(va, e, aa);
                            ab = fma4(vb, e, ab);
                        }
                    }
                }
                if (fuse) {
                    // n_splits == 1: no partial buffer round-trip and no combine
                    // kernel - every lane already holds the full softmax sum
                    const float * gb = gate ? gate + (size_t)row * qstride + h * 2 * head_dim + head_dim : nullptr;
                    float * ob = out + (size_t)row * n_head * head_dim + h * head_dim;
                    sycl::float4 oa, obb;
                    for (int j = 0; j < 4; j++) {
                        oa[j] = (l > 0.f ? aa[j] / l : 0.f) * (gb ? sigmoid_f(gb[d0 + j]) : 1.f);
                        obb[j] = (l > 0.f ? ab[j] / l : 0.f) * (gb ? sigmoid_f(gb[d1 + j]) : 1.f);
                    }
                    *reinterpret_cast<sycl::float4 *>(ob + d0) = oa;
                    *reinterpret_cast<sycl::float4 *>(ob + d1) = obb;
                    return;
                }
                if (lane == 0) {
                    part[0] = m;
                    part[1] = l;
                }
                *reinterpret_cast<sycl::float4 *>(part + 2 + d0) = aa;
                *reinterpret_cast<sycl::float4 *>(part + 2 + d1) = ab;
                return;
            }

            float acc[HD / 32]; // widest instantiation; loops use head_dim/32
#pragma unroll
            for (int i = 0; i < head_dim / 32; i++) {
                acc[i] = 0.f;
            }
            float m = -INFINITY, l = 0.f;

            for (int kk = t0; kk < t1; kk++) {
                const int kb = table[kk / kBlockSize];
                const int ko = kk % kBlockSize;
                const size_t unit = (size_t)kb * n_head_kv + kvh;
                const auto * kp = kv_row_data(kp_base, unit, ko, head_dim);
                const auto * vp = kv_row_data(vp_base, unit, ko, head_dim);
                float dot = 0.f;
                if constexpr (I8 || I4) {
                    // dims lane+32*i are exactly block i: one scale per iteration
                    const auto * ks = kv_row_scales(ksc_base, unit, ko, head_dim);
#pragma unroll
                    for (int i = 0; i < head_dim / 32; i++) {
                        float kv;
                        if constexpr (I4) {
                            kv = i4_ld(kp, lane + 32 * i);
                        } else {
                            kv = kv_ld(kp + lane + 32 * i);
                        }
                        dot += q[lane + 32 * i] * kv * (float)ks[i];
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < head_dim / 32; i++) {
                        dot += q[lane + 32 * i] * kv_ld(kp + lane + 32 * i);
                    }
                }
                dot = sg_sum(dot, sgg) * scale;
                if (dot > m) {
                    const float corr = sycl::exp(m - dot);
                    m = dot;
                    l = l * corr + 1.0f;
                    if constexpr (V8 || V4) {
                        const auto * vs = kv_row_scales(vsc_base, unit, ko, head_dim);
#pragma unroll
                        for (int i = 0; i < head_dim / 32; i++) {
                            float vv;
                            if constexpr (V4) {
                                vv = i4_ld(vp, lane + 32 * i);
                            } else {
                                vv = kv_ld(vp + lane + 32 * i);
                            }
                            acc[i] = acc[i] * corr + vv * (float)vs[i];
                        }
                    } else {
#pragma unroll
                        for (int i = 0; i < head_dim / 32; i++) {
                            acc[i] = acc[i] * corr + kv_ld(vp + lane + 32 * i);
                        }
                    }
                } else {
                    const float e = sycl::exp(dot - m);
                    l += e;
                    if constexpr (V8 || V4) {
                        const auto * vs = kv_row_scales(vsc_base, unit, ko, head_dim);
#pragma unroll
                        for (int i = 0; i < head_dim / 32; i++) {
                            float vv;
                            if constexpr (V4) {
                                vv = i4_ld(vp, lane + 32 * i);
                            } else {
                                vv = kv_ld(vp + lane + 32 * i);
                            }
                            acc[i] = acc[i] + e * vv * (float)vs[i];
                        }
                    } else {
#pragma unroll
                        for (int i = 0; i < head_dim / 32; i++) {
                            acc[i] = acc[i] + e * kv_ld(vp + lane + 32 * i);
                        }
                    }
                }
            }

            if (fuse) {
                const float * gb = gate ? gate + (size_t)row * qstride + h * 2 * head_dim + head_dim : nullptr;
                float * ob = out + (size_t)row * n_head * head_dim + h * head_dim;
#pragma unroll
                for (int i = 0; i < head_dim / 32; i++) {
                    ob[lane + 32 * i] = (l > 0.f ? acc[i] / l : 0.f) * (gate ? sigmoid_f(gb[lane + 32 * i]) : 1.f);
                }
                return;
            }
            if (lane == 0) {
                part[0] = m;
                part[1] = l;
            }
#pragma unroll
            for (int i = 0; i < head_dim / 32; i++) {
                part[2 + lane + 32 * i] = acc[i];
            }
        });
    };
    const sycl::half * ksc = (const sycl::half *)kscales;
    const sycl::half * vsc = (const sycl::half *)vscales;
    using bf16 = sycl::ext::oneapi::bfloat16;
    // K picks the launch instantiation, V is dispatched inside it, so
    // --kv-type K:V can mix the two scale-carrying types (i4/i8).
    auto with_k = [&](const auto * kp, const sycl::half * ksc_p) {
        switch (kv_v_dtype()) {
        case kv_dtype_t::f32: launch(kp, (const float *)vpool, ksc_p, nullptr); break;
        case kv_dtype_t::bf16: launch(kp, (const bf16 *)vpool, ksc_p, nullptr); break;
        case kv_dtype_t::f16: launch(kp, (const sycl::half *)vpool, ksc_p, nullptr); break;
        case kv_dtype_t::i8: launch(kp, (const int8_t *)vpool, ksc_p, vsc); break;
        case kv_dtype_t::i4: launch(kp, (const uint8_t *)vpool, ksc_p, vsc); break;
        }
    };
    switch (kv_k_dtype()) {
    case kv_dtype_t::f32: with_k((const float *)kpool, nullptr); break;
    case kv_dtype_t::bf16: with_k((const bf16 *)kpool, nullptr); break;
    case kv_dtype_t::f16: with_k((const sycl::half *)kpool, nullptr); break;
    case kv_dtype_t::i8: with_k((const int8_t *)kpool, ksc); break;
    case kv_dtype_t::i4: with_k((const uint8_t *)kpool, ksc); break;
    }
}

void attn_combine_launch(queue & q, const float * partials, const float * gate, float * out, const step_info * info,
                         int n_head, int head_dim, int n_splits, int n_rows, int n_real) {
    const si::dev::profile & dp = si::dev::for_queue(q);
    const bool fast = si::dev::profile_flag(q, "PF_ATTN_COMBINE_FAST", dp.decode.attn_combine_fast != 0);
    const int pstride = 2 + head_dim;
    const int qgate = gate ? 2 : 1;
    const int qstride = n_head * qgate * head_dim;
    // Bit-identical fast form: one work-group per (row, token, head, dim
    // chunk).  The per-split softmax weights exp(m_s - M) are computed once
    // for the head into SLM (instead of by every dimension thread) and the
    // split loop accumulates in the original order.  When the [n_splits][G]
    // partials tile fits the card's SLM budget, L loader roles per output
    // dimension stream the whole tile into SLM with coalesced loads and the G
    // output threads do the sequential split accumulation entirely from SLM
    // (measured ~2x the prefetch-only form and ~3x the original combine at
    // nsp 48/64); otherwise the same kernel reads the partials directly with
    // 4-way load prefetch.
    const int G = (head_dim % 64 == 0) ? 64 : ((head_dim % 32 == 0) ? 32 : head_dim);
    const int max_wg = dp.hw.max_work_group_size;
    const bool prefill_shape = (long long)n_rows * n_real > 1;
    // PF_ATTN_COMBINE_HEAD=1: prefill-only one-work-group-per-(row,head)
    // combine.  Every dim thread computes the split max/exp weights itself and
    // accumulates in the same sequential split order; no SLM, no barrier, and
    // 4x fewer work-groups than the per-64-dim-chunk form (which was
    // dispatch/barrier bound at 61440 tiny groups per 960-token layer).
    if (fast && prefill_shape && head_dim > 0 && n_splits > 0 && n_splits <= 256
        && si::env::i32("PF_ATTN_COMBINE_HEAD", 0) > 0) {
        const int nl = n_splits;
        const size_t total = (size_t)n_rows * n_real * n_head * head_dim;
        q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
            const int d = (int)(id[0] % (size_t)head_dim);
            const int hg = (int)(id[0] / (size_t)head_dim);
            const int hd = hg % n_head;
            const int r = hg / (n_real * n_head);
            const int t = (hg / n_head) % n_real;
            if (r >= info->n_rows || t >= row_nr(info, r) || !info->active[r]) {
                return;
            }
            const int row = r * info->tpb + t;
            const float * part = partials + (((size_t)r * info->tpb + t) * n_head + hd) * nl * pstride;
            float M = -INFINITY;
            for (int s = 0; s < nl; s++) {
                M = sycl::max(M, part[(size_t)s * pstride]);
            }
            float sum = 0.f, acc = 0.f;
            for (int s = 0; s < nl; s++) {
                const float w = sycl::exp(part[(size_t)s * pstride] - M);
                sum += part[(size_t)s * pstride + 1] * w;
                acc += part[(size_t)s * pstride + 2 + d] * w;
            }
            const float gate_v =
                gate ? sigmoid_f(gate[(size_t)row * qstride + hd * 2 * head_dim + head_dim + d]) : 1.f;
            out[(size_t)row * n_head * head_dim + hd * head_dim + d] =
                (sum > 0.f ? acc / sum : 0.f) * gate_v;
        });
        return;
    }
    if (fast && max_wg >= G && n_splits > 0 && n_splits <= 256 && G > 0 && head_dim % G == 0) {
        const int chunks = head_dim / G;
        const size_t tile_bytes = ((size_t)n_splits * (size_t)G + 256 + 256) * sizeof(float);
        // tile_bytes already includes the w/l buffers.  Stage up to the card's
        // SLM budget: the 1024-thread combine work-group is already one per Xe
        // core, and the old half-budget cap sent nsp>=96 (d>=2k) to the
        // unstaged path (57.5 us combine vs 25.1 at nsp96; 134 -> 101 us layer).
        // nsp<=80 (d512/d1024 profile picks 48/80) is unchanged.
        // PF_ATTN_COMBINE_STAGE=0 (default 0) forces the unstaged fast form for prefill;
        // PF_ATTN_COMBINE_L=N overrides the loader-role count L (default from
        // the card profile / max work-group).  Both are A/B switches for the
        // sparse prefill shape (nsp 32, 1024 rows in 8-row waves): the staged
        // 1024-thread group spends 30 of its 32 warps idle during role 0's
        // 32-split accumulation and launches 16x more threads than the
        // unstaged G=64 form.
        // PF_ATTN_COMBINE_STAGE=0 (default) applies the unstaged form only for prefill; decode stays staged
        // shapes (n_rows*n_real > 1); single-row decode keeps the staged path.
        const bool stage = tile_bytes <= (size_t)dp.slm.budget_bytes
                           && !(prefill_shape && si::env::i32("PF_ATTN_COMBINE_STAGE", 0) == 0);
        if (stage) {
            // Loader roles per output dimension: as many as the card's max
            // work-group allows (1024 threads -> L=16 for G=64 on A770; 512 ->
            // L=8), capped at 16.  More roles stream the partial tile with
            // more parallel memory-level loaders; role 0 still owns the exact
            // sequential accumulation.
            const int l_env = si::env::i32("PF_ATTN_COMBINE_L", 0);
            const int L = l_env > 0 ? std::min(l_env, std::max(1, max_wg / G))
                                    : std::min(std::max(1, dp.attn.combine_loaders_max), std::max(1, max_wg / G));
            const int nl = n_splits;
            const size_t total = (size_t)n_rows * n_real * n_head * chunks * G * L;
            q.submit([&](handler & h) {
                local_accessor<float, 1> buf((size_t)nl * (size_t)G, h);
                local_accessor<float, 1> wbuf(256, h);
                local_accessor<float, 1> lbuf(256, h);
                h.parallel_for(nd_range<1>(total, (size_t)G * L), [=](nd_item<1> it) {
                    const int gid0 = (int)it.get_group(0);
                    const int tid = (int)it.get_local_id(0);
                    const int role = tid / G;
                    const int dl = tid % G;
                    const int chunk = gid0 % chunks;
                    const int hg = gid0 / chunks;
                    const int hd = hg % n_head;
                    const int r = hg / (n_real * n_head);
                    const int t = (hg / n_head) % n_real;
                    const int d = chunk * G + dl;
                    if (r >= info->n_rows || t >= row_nr(info, r) || !info->active[r]) {
                        return;
                    }
                    const int row = r * info->tpb + t;
                    const float * part = partials + (((size_t)r * info->tpb + t) * n_head + hd) * nl * pstride;
                    if (tid < nl) {
                        float M = -INFINITY;
                        for (int s = 0; s < nl; s++) {
                            M = sycl::max(M, part[s * pstride]);
                        }
                        for (int s = tid; s < nl; s += G * L) {
                            wbuf[s] = sycl::exp(part[s * pstride] - M);
                            lbuf[s] = part[s * pstride + 1];
                        }
                    }
                    for (int s = role; s < nl; s += L) {
                        buf[(size_t)s * G + dl] = part[s * pstride + 2 + d];
                    }
                    sycl::group_barrier(it.get_group());
                    if (role != 0) {
                        return;
                    }
                    float sum = 0.f, acc = 0.f;
                    int s = 0;
                    for (; s + 3 < nl; s += 4) {
                        const float w0 = wbuf[s], w1 = wbuf[s + 1], w2 = wbuf[s + 2], w3 = wbuf[s + 3];
                        const float l0 = lbuf[s], l1 = lbuf[s + 1], l2 = lbuf[s + 2], l3 = lbuf[s + 3];
                        const float a0 = buf[(size_t)(s + 0) * G + dl], a1 = buf[(size_t)(s + 1) * G + dl];
                        const float a2 = buf[(size_t)(s + 2) * G + dl], a3 = buf[(size_t)(s + 3) * G + dl];
                        sum += l0 * w0;
                        sum += l1 * w1;
                        sum += l2 * w2;
                        sum += l3 * w3;
                        acc += a0 * w0;
                        acc += a1 * w1;
                        acc += a2 * w2;
                        acc += a3 * w3;
                    }
                    for (; s < nl; s++) {
                        const float w = wbuf[s];
                        sum += lbuf[s] * w;
                        acc += buf[(size_t)s * G + dl] * w;
                    }
                    const float gate_v =
                        gate ? sigmoid_f(gate[(size_t)row * qstride + hd * 2 * head_dim + head_dim + d]) : 1.f;
                    out[(size_t)row * n_head * head_dim + hd * head_dim + d] =
                        (sum > 0.f ? acc / sum : 0.f) * gate_v;
                });
            });
            return;
        }
        const size_t total = (size_t)n_rows * n_real * n_head * chunks * G;
        q.submit([&](handler & h) {
            local_accessor<float, 1> wbuf(256, h);
            h.parallel_for(nd_range<1>(total, (size_t)G), [=](nd_item<1> it) {
                const int gid0 = (int)it.get_group(0);
                const int chunk = gid0 % chunks;
                const int hg = gid0 / chunks;
                const int hd = hg % n_head;
                const int r = hg / (n_real * n_head);
                const int t = (hg / n_head) % n_real;
                const int d = chunk * G + (int)it.get_local_id(0);
                if (r >= info->n_rows || t >= row_nr(info, r) || !info->active[r]) {
                    return;
                }
                const int row = r * info->tpb + t;
                const float * part = partials + (((size_t)r * info->tpb + t) * n_head + hd) * n_splits * pstride;
                const int lid = (int)it.get_local_id(0);
                if (lid < n_splits) {
                    float M = -INFINITY;
                    for (int s = 0; s < n_splits; s++) {
                        M = sycl::max(M, part[s * pstride]);
                    }
                    for (int s = lid; s < n_splits; s += G) {
                        wbuf[s] = sycl::exp(part[s * pstride] - M);
                    }
                }
                sycl::group_barrier(it.get_group());
                float sum = 0.f, acc = 0.f;
                int s = 0;
                for (; s + 3 < n_splits; s += 4) {
                    const float w0 = wbuf[s], w1 = wbuf[s + 1], w2 = wbuf[s + 2], w3 = wbuf[s + 3];
                    const float l0 = part[(s + 0) * pstride + 1], l1 = part[(s + 1) * pstride + 1];
                    const float l2 = part[(s + 2) * pstride + 1], l3 = part[(s + 3) * pstride + 1];
                    const float a0 = part[(s + 0) * pstride + 2 + d], a1 = part[(s + 1) * pstride + 2 + d];
                    const float a2 = part[(s + 2) * pstride + 2 + d], a3 = part[(s + 3) * pstride + 2 + d];
                    sum += l0 * w0;
                    sum += l1 * w1;
                    sum += l2 * w2;
                    sum += l3 * w3;
                    acc += a0 * w0;
                    acc += a1 * w1;
                    acc += a2 * w2;
                    acc += a3 * w3;
                }
                for (; s < n_splits; s++) {
                    const float w = wbuf[s];
                    sum += part[s * pstride + 1] * w;
                    acc += part[s * pstride + 2 + d] * w;
                }
                const float gate_v =
                    gate ? sigmoid_f(gate[(size_t)row * qstride + hd * 2 * head_dim + head_dim + d]) : 1.f;
                out[(size_t)row * n_head * head_dim + hd * head_dim + d] =
                    (sum > 0.f ? acc / sum : 0.f) * gate_v;
            });
        });
        return;
    }
    q.parallel_for(nd_range<1>((size_t)n_rows * n_real * n_head * head_dim, head_dim), [=](nd_item<1> it) {
        const int gid = it.get_group(0);
        const int r = gid / (n_real * n_head);
        const int t = (gid / n_head) % n_real;
        const int h = gid % n_head;
        const int d = it.get_local_id(0);
        if (r >= info->n_rows || t >= row_nr(info, r) || !info->active[r]) {
            return;
        }
        const int row = r * info->tpb + t;
        const float * part = partials + (((size_t)r * info->tpb + t) * n_head + h) * n_splits * pstride;
        float M = -INFINITY;
        for (int s = 0; s < n_splits; s++) {
            M = sycl::max(M, part[s * pstride]);
        }
        float sum = 0.f, acc = 0.f;
        for (int s = 0; s < n_splits; s++) {
            const float w = sycl::exp(part[s * pstride] - M);
            sum += part[s * pstride + 1] * w;
            acc += part[s * pstride + 2 + d] * w;
        }
        const float gate_v = gate ? sigmoid_f(gate[(size_t)row * qstride + h * 2 * head_dim + head_dim + d]) : 1.f;
        out[(size_t)row * n_head * head_dim + h * head_dim + d] = (sum > 0.f ? acc / sum : 0.f) * gate_v;
    });
}

void attn_combine_flat_launch(queue & q, const float * partials, const float * gate, float * out, int n_head,
                              int head_dim, int n_splits, int n_rows) {
    const int pstride = 2 + head_dim;
    const int qgate = gate ? 2 : 1;
    const int qstride = n_head * qgate * head_dim;
    const int G = (head_dim % 64 == 0) ? 64 : ((head_dim % 32 == 0) ? 32 : head_dim);
    if (n_rows <= 0 || n_head <= 0 || head_dim <= 0 || n_splits <= 0 || n_splits > 256 || G <= 0
        || head_dim % G != 0) {
        return;
    }
    const int chunks = head_dim / G;
    // Vectorised flat combine: two contiguous dims per thread (float2 loads /
    // stores; pstride is even for head_dim % 64 == 0).  Same per-dim split
    // order and gate arithmetic as the scalar form, so partials->out is
    // bit-identical while halving threads and memory instructions.
    if (si::env::i32("PF_ATTN_COMBINE_VEC", 0) != 0 && head_dim % 64 == 0) {
        const int VG = 64;
        const int vchunks = head_dim / VG;
        const int vwg = VG / 2;
        const size_t vtotal = (size_t)n_rows * (size_t)n_head * (size_t)vchunks * (size_t)vwg;
        q.submit([&](handler & h) {
            local_accessor<float, 1> wbuf(256, h);
            h.parallel_for(nd_range<1>(vtotal, (size_t)vwg), [=](nd_item<1> it) {
                const int gid0 = (int)it.get_group(0);
                const int chunk = gid0 % vchunks;
                const int hg = gid0 / vchunks;
                const int hd = hg % n_head;
                const int r = hg / n_head;
                const int lid = (int)it.get_local_id(0);
                const int d = chunk * VG + lid * 2;
                const float * part = partials + ((size_t)r * n_head + hd) * n_splits * pstride;
                if (lid < n_splits) {
                    float M = -INFINITY;
                    for (int s = 0; s < n_splits; s++) {
                        M = sycl::max(M, part[s * pstride]);
                    }
                    for (int s = lid; s < n_splits; s += vwg) {
                        wbuf[s] = sycl::exp(part[s * pstride] - M);
                    }
                }
                sycl::group_barrier(it.get_group());
                float sum = 0.f, acc0 = 0.f, acc1 = 0.f;
                int s = 0;
                for (; s + 3 < n_splits; s += 4) {
                    const float w0 = wbuf[s], w1 = wbuf[s + 1], w2 = wbuf[s + 2], w3 = wbuf[s + 3];
                    const float l0 = part[(s + 0) * pstride + 1], l1 = part[(s + 1) * pstride + 1];
                    const float l2 = part[(s + 2) * pstride + 1], l3 = part[(s + 3) * pstride + 1];
                    const float2 a0 = *reinterpret_cast<const float2 *>(part + (s + 0) * pstride + 2 + d);
                    const float2 a1 = *reinterpret_cast<const float2 *>(part + (s + 1) * pstride + 2 + d);
                    const float2 a2 = *reinterpret_cast<const float2 *>(part + (s + 2) * pstride + 2 + d);
                    const float2 a3 = *reinterpret_cast<const float2 *>(part + (s + 3) * pstride + 2 + d);
                    sum += l0 * w0;
                    sum += l1 * w1;
                    sum += l2 * w2;
                    sum += l3 * w3;
                    acc0 += a0.x() * w0;
                    acc0 += a1.x() * w1;
                    acc0 += a2.x() * w2;
                    acc0 += a3.x() * w3;
                    acc1 += a0.y() * w0;
                    acc1 += a1.y() * w1;
                    acc1 += a2.y() * w2;
                    acc1 += a3.y() * w3;
                }
                for (; s < n_splits; s++) {
                    const float w = wbuf[s];
                    sum += part[s * pstride + 1] * w;
                    const float2 a = *reinterpret_cast<const float2 *>(part + s * pstride + 2 + d);
                    acc0 += a.x() * w;
                    acc1 += a.y() * w;
                }
                float g0 = 1.f, g1 = 1.f;
                if (gate) {
                    const float2 gv = *reinterpret_cast<const float2 *>(
                            gate + (size_t)r * qstride + hd * 2 * head_dim + head_dim + d);
                    g0 = sigmoid_f(gv.x());
                    g1 = sigmoid_f(gv.y());
                }
                float2 * o = reinterpret_cast<float2 *>(out + (size_t)r * n_head * head_dim + hd * head_dim + d);
                *o = float2((sum > 0.f ? acc0 / sum : 0.f) * g0, (sum > 0.f ? acc1 / sum : 0.f) * g1);
            });
        });
        return;
    }
    const size_t total = (size_t)n_rows * (size_t)n_head * (size_t)chunks * (size_t)G;
    q.submit([&](handler & h) {
        local_accessor<float, 1> wbuf(256, h);
        h.parallel_for(nd_range<1>(total, (size_t)G), [=](nd_item<1> it) {
            const int gid0 = (int)it.get_group(0);
            const int chunk = gid0 % chunks;
            const int hg = gid0 / chunks;
            const int hd = hg % n_head;
            const int r = hg / n_head;
            const int d = chunk * G + (int)it.get_local_id(0);
            const float * part = partials + ((size_t)r * n_head + hd) * n_splits * pstride;
            const int lid = (int)it.get_local_id(0);
            if (lid < n_splits) {
                float M = -INFINITY;
                for (int s = 0; s < n_splits; s++) {
                    M = sycl::max(M, part[s * pstride]);
                }
                for (int s = lid; s < n_splits; s += G) {
                    wbuf[s] = sycl::exp(part[s * pstride] - M);
                }
            }
            sycl::group_barrier(it.get_group());
            float sum = 0.f, acc = 0.f;
            int s = 0;
            for (; s + 3 < n_splits; s += 4) {
                const float w0 = wbuf[s], w1 = wbuf[s + 1], w2 = wbuf[s + 2], w3 = wbuf[s + 3];
                const float l0 = part[(s + 0) * pstride + 1], l1 = part[(s + 1) * pstride + 1];
                const float l2 = part[(s + 2) * pstride + 1], l3 = part[(s + 3) * pstride + 1];
                const float a0 = part[(s + 0) * pstride + 2 + d], a1 = part[(s + 1) * pstride + 2 + d];
                const float a2 = part[(s + 2) * pstride + 2 + d], a3 = part[(s + 3) * pstride + 2 + d];
                sum += l0 * w0;
                sum += l1 * w1;
                sum += l2 * w2;
                sum += l3 * w3;
                acc += a0 * w0;
                acc += a1 * w1;
                acc += a2 * w2;
                acc += a3 * w3;
            }
            for (; s < n_splits; s++) {
                const float w = wbuf[s];
                sum += part[s * pstride + 1] * w;
                acc += part[s * pstride + 2 + d] * w;
            }
            const float gate_v =
                gate ? sigmoid_f(gate[(size_t)r * qstride + hd * 2 * head_dim + head_dim + d]) : 1.f;
            out[(size_t)r * n_head * head_dim + hd * head_dim + d] =
                (sum > 0.f ? acc / sum : 0.f) * gate_v;
        });
    });
}

} // namespace si
