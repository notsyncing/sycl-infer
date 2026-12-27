#include "kernels.h"
#include "device/device_profile.h"
#include "kernel_utils.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sycl/ext/intel/esimd.hpp>
#include "common/env.h"

namespace si {

using namespace sycl;
using namespace si::kd;
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

// ---------------------------------------------------------------------------
// GDN recurrence.  One warp owns C adjacent state rows (cols) of one head: the
// q/k vectors are loaded once per token per warp and shared by all C rows, and
// the C independent reduction chains hide the shuffle latency.  C=1 is the
// original mapping (one state row per warp, q/k re-read per row).
template <int C, int WPW = 8>
static void gdn_kernel(queue & q, const float * conv_out, const float * alpha, const float * dt_bias,
                       const float * ssm_a, const float * beta, float * state, float * attn_out, const step_info * info,
                       int head_dim, int n_k_heads, int n_heads, int conv_dim, float scale, int n_rows, int row0,
                       int tpb_arg, int nreal_arg, pc_snap snap, bool norm_pre, float norm_eps) {
    const int col_groups = head_dim / C;
    const int total_warps = n_heads * col_groups;
    const int n_wg = (total_warps * n_rows + WPW - 1) / WPW;
    const int q_off = 0;
    const int k_off = n_k_heads * head_dim;
    const int v_off = 2 * n_k_heads * head_dim;
    q.parallel_for(
        nd_range<1>((size_t)n_wg * WPW * 32, WPW * 32), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int gid = it.get_group(0) * WPW + it.get_local_id(0) / 32;
            const int r = gid / total_warps;
            const int rr = row0 + r;
            const int wid = gid % total_warps;
            const int lane = it.get_local_id(0) % 32;
            if (rr >= info->n_rows || !info->active[rr]) {
                return;
            }
            const int head = wid / col_groups;
            const int col0 = (wid % col_groups) * C;
            // q/k carry n_k_heads heads, v carries n_heads; every v head is
            // paired with q/k head (head % n_k_heads).  The reference expands
            // the q/k head axis with ggml_repeat_4d, whose tiling is modulo
            // (interleaved), not blocked - the two agree only when
            // n_k_heads == n_heads (the 0.8B reference); Qwen3.8-27B has
            // 16 key heads against 48 value heads.
            const int qk_head = head % n_k_heads;
            const sub_group sgg = it.get_sub_group();
            // hoist the step_info fields: reloading them from host USM inside the
            // token loop costs more than the arithmetic (they alias our writes)
            const int tpb = tpb_arg > 0 ? tpb_arg : info->tpb;
            // nreal_arg overrides the row's token count for the fully-fused
            // chunk-batched prefill (PF_GDN_FUSE=2): one row of `nreal_arg`
            // tokens walks the whole batch and carries the recurrence state,
            // exactly like cpu_gdn.  Without the override the kernel processed
            // only row 0 (kMaxT tokens) and left every later chunk row with a
            // stale state - the mode-2 prefill bug.
            const int n_real = nreal_arg > 0 ? nreal_arg : row_nr(info, rr);
            const int pc_on = info->pc_active;
            const int pbase = info->pos[rr];

            float * st = state + (size_t)info->slot[rr] * n_heads * head_dim * head_dim
                         + ((size_t)head * head_dim + col0) * head_dim;
            float s[C][4];
#pragma unroll
            for (int c = 0; c < C; c++) {
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    s[c][j] = st[(size_t)c * head_dim + lane + 32 * j];
                }
            }

            const float A = ssm_a[head];
            const float * cor = conv_out + (size_t)rr * tpb * conv_dim;
            const float * alr = alpha + (size_t)rr * tpb * n_heads;
            const float * ber = beta + (size_t)rr * tpb * n_heads;

            for (int t = 0; t < n_real; t++) {
                const float * qv = cor + (size_t)t * conv_dim + q_off + qk_head * head_dim;
                const float * kv = cor + (size_t)t * conv_dim + k_off + qk_head * head_dim;
                const float bt = sigmoid_f(ber[t * n_heads + head]);
                const float sp = sycl::log(1.0f + sycl::exp(alr[t * n_heads + head] + dt_bias[head]));
                const float g = sycl::exp(A * sp);
                // Hoist q/k out of the C-row loop: every row of this head uses
                // the same 128-element q/k, and the loads were inside both the
                // dot and the update loop.
                float qreg[4], kreg[4];
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    qreg[j] = qv[lane + 32 * j];
                    kreg[j] = kv[lane + 32 * j];
                }
                if (norm_pre) {
                    // deferred q/k L2 norm: same association tree as the WG4
                    // conv kernel's warp-0 reduction (v[lane], l+32, l+64, l+96)
                    const float aq = qreg[0] * qreg[0] + qreg[2] * qreg[2];
                    const float bq = qreg[1] * qreg[1] + qreg[3] * qreg[3];
                    const float invq = 1.0f / sycl::fmax(sycl::sqrt(sg_sum(aq + bq, sgg)), norm_eps);
                    const float ak = kreg[0] * kreg[0] + kreg[2] * kreg[2];
                    const float bk = kreg[1] * kreg[1] + kreg[3] * kreg[3];
                    const float invk = 1.0f / sycl::fmax(sycl::sqrt(sg_sum(ak + bk, sgg)), norm_eps);
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        qreg[j] *= invq;
                        kreg[j] *= invk;
                    }
                }

                float vval[C], dots[C];
#pragma unroll
                for (int c = 0; c < C; c++) {
                    vval[c] = cor[(size_t)t * conv_dim + v_off + head * head_dim + col0 + c];
                    float a = 0.f;
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        a += s[c][j] * kreg[j];
                    }
                    dots[c] = a;
                }
                float del[C];
#pragma unroll
                for (int c = 0; c < C; c++) {
                    del[c] = (vval[c] - g * sg_sum(dots[c], sgg)) * bt;
                }
                float at[C];
#pragma unroll
                for (int c = 0; c < C; c++) {
                    float a = 0.f;
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        s[c][j] = g * s[c][j] + kreg[j] * del[c];
                        a += s[c][j] * qreg[j];
                    }
                    at[c] = sg_sum(a, sgg) * scale;
                }
                if (lane == 0) {
#pragma unroll
                    for (int c = 0; c < C; c++) {
                        attn_out[((size_t)rr * tpb + t) * n_heads * head_dim + head * head_dim + col0 + c] = at[c];
                    }
                }
                // prefix cache: this token completes a 32-token block -> snapshot
                // MTP spec verify (info->mtp_dt): snapshot after EVERY token so
                // the recurrence can be rolled back to the accepted draft length.
                if (pc_on && (info->mtp_dt || (pbase + t + 1) % kBlockSize == 0)) {
                    const int stt = info->pc_row_slot[(info->mtp_dt ? t : (pbase + t + 1) / kBlockSize) % kPcMapLen];
                    if (stt >= 0) {
                        float * dst = snap.base + (size_t)stt * snap.stride + snap.layer_off
                                      + ((size_t)head * head_dim + col0) * head_dim;
#pragma unroll
                        for (int c = 0; c < C; c++) {
#pragma unroll
                            for (int j = 0; j < 4; j++) {
                                dst[(size_t)c * head_dim + lane + 32 * j] = s[c][j];
                            }
                        }
                    }
                }
            }
            if (!info->mtp_dry) {
#pragma unroll
                for (int c = 0; c < C; c++) {
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        st[(size_t)c * head_dim + lane + 32 * j] = s[c][j];
                    }
                }
            }
        });
}

// Row-group GDN: a warp owns 8 state rows of one head, 4 lanes per row, each
// lane 32 contiguous columns.  Same total threads and 32 state registers per
// lane as gdn_kernel's scalar C=8 mapping, but the 128-wide dot reduction is
// two 4-lane xor shuffles instead of a 32-lane tree per row (one shuffle pair
// covers all 8 rows of the warp), and q/k load as eight float4 per lane.  Only
// used for head_dim 128 and the long-token prefill (n_real >= 8); the decode
// keeps the float4 path and short rows the scalar kernel.
template <int WPW = 8>
static void gdn_row_kernel(queue & q, const float * conv_out, const float * alpha, const float * dt_bias,
                           const float * ssm_a, const float * beta, float * state, float * attn_out,
                           const step_info * info, int head_dim, int n_k_heads, int n_heads, int conv_dim,
                           float scale, int n_rows, int row0, int tpb_arg, int nreal_arg, pc_snap snap,
                           bool norm_pre, float norm_eps) {
    (void)norm_pre;
    (void)norm_eps;
    constexpr int ROWS_PER_WARP = 8; // 32 lanes / 4 lanes per row
    const int warps_per_head = head_dim / ROWS_PER_WARP;
    const int total_warps = n_heads * warps_per_head;
    const int n_wg = (total_warps * n_rows + WPW - 1) / WPW;
    const int q_off = 0;
    const int k_off = n_k_heads * head_dim;
    const int v_off = 2 * n_k_heads * head_dim;
    q.parallel_for(
        nd_range<1>((size_t)n_wg * WPW * 32, WPW * 32), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int gid = it.get_group(0) * WPW + it.get_local_id(0) / 32;
            const int r = gid / total_warps;
            const int rr = row0 + r;
            const int wid = gid % total_warps;
            const int lane = it.get_local_id(0) % 32;
            if (rr >= info->n_rows || !info->active[rr]) {
                return;
            }
            const int head = wid / warps_per_head;
            const int rg = wid - head * warps_per_head;
            const int sub = lane >> 2;
            const int ch = lane & 3;
            const int row = rg * ROWS_PER_WARP + sub;
            const int qk_head = head % n_k_heads;
            const sub_group sgg = it.get_sub_group();
            const int tpb = tpb_arg > 0 ? tpb_arg : info->tpb;
            const int n_real = nreal_arg > 0 ? nreal_arg : row_nr(info, rr);
            const int pc_on = info->pc_active;
            const int pbase = info->pos[rr];
            float * st = state + (size_t)info->slot[rr] * n_heads * head_dim * head_dim
                         + ((size_t)head * head_dim + row) * head_dim + ch * 32;
            float s[32];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const float4 v = *(const float4 *)(st + j * 4);
                s[j * 4 + 0] = v.x();
                s[j * 4 + 1] = v.y();
                s[j * 4 + 2] = v.z();
                s[j * 4 + 3] = v.w();
            }
            const float A = ssm_a[head];
            const float * cor = conv_out + (size_t)rr * tpb * conv_dim;
            const float * alr = alpha + (size_t)rr * tpb * n_heads;
            const float * ber = beta + (size_t)rr * tpb * n_heads;
            for (int t = 0; t < n_real; t++) {
                const float * qv = cor + (size_t)t * conv_dim + q_off + qk_head * head_dim + ch * 32;
                const float * kv = cor + (size_t)t * conv_dim + k_off + qk_head * head_dim + ch * 32;
                // Stream q/k as float4 instead of caching a 32-float work array:
                // s[32]+w[32] doubled the register footprint and collapsed warp
                // occupancy; the reloaded k for the update hits L1.
                float dot = 0.f;
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const float4 v = *(const float4 *)(kv + j * 4);
                    dot += s[j * 4 + 0] * v.x() + s[j * 4 + 1] * v.y() + s[j * 4 + 2] * v.z() +
                           s[j * 4 + 3] * v.w();
                }
                dot += sycl::permute_group_by_xor(sgg, dot, 1);
                dot += sycl::permute_group_by_xor(sgg, dot, 2);
                const float bt = sigmoid_f(ber[t * n_heads + head]);
                const float sp = sycl::log(1.0f + sycl::exp(alr[t * n_heads + head] + dt_bias[head]));
                const float g = sycl::exp(A * sp);
                const float vval = cor[(size_t)t * conv_dim + v_off + head * head_dim + row];
                const float del = (vval - g * dot) * bt;
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const float4 v = *(const float4 *)(kv + j * 4);
                    s[j * 4 + 0] = g * s[j * 4 + 0] + v.x() * del;
                    s[j * 4 + 1] = g * s[j * 4 + 1] + v.y() * del;
                    s[j * 4 + 2] = g * s[j * 4 + 2] + v.z() * del;
                    s[j * 4 + 3] = g * s[j * 4 + 3] + v.w() * del;
                }
                float dq = 0.f;
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const float4 v = *(const float4 *)(qv + j * 4);
                    dq += s[j * 4 + 0] * v.x() + s[j * 4 + 1] * v.y() + s[j * 4 + 2] * v.z() +
                          s[j * 4 + 3] * v.w();
                }
                dq += sycl::permute_group_by_xor(sgg, dq, 1);
                dq += sycl::permute_group_by_xor(sgg, dq, 2);
                if (ch == 0) {
                    attn_out[((size_t)rr * tpb + t) * n_heads * head_dim + head * head_dim + row] = dq * scale;
                }
                if (pc_on && (info->mtp_dt || (pbase + t + 1) % kBlockSize == 0)) {
                    const int stt = info->pc_row_slot[
                        (info->mtp_dt ? t : (pbase + t + 1) / kBlockSize) % kPcMapLen];
                    if (stt >= 0) {
                        float * dst = snap.base + (size_t)stt * snap.stride + snap.layer_off
                                      + ((size_t)head * head_dim + row) * head_dim + ch * 32;
#pragma unroll
                        for (int j = 0; j < 8; j++) {
                            *(float4 *)(dst + j * 4) =
                                float4(s[j * 4 + 0], s[j * 4 + 1], s[j * 4 + 2], s[j * 4 + 3]);
                        }
                    }
                }
            }
            if (!info->mtp_dry) {
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    *(float4 *)(st + j * 4) = float4(s[j * 4 + 0], s[j * 4 + 1], s[j * 4 + 2], s[j * 4 + 3]);
                }
            }
        });
}

// float4 variant: a lane owns 4 *contiguous* state columns, so q/k come in one
// 16-byte load per lane (4x fewer load instructions) and the state lives in one
// float4 register.
template <int C, int WPW = 8>
static void gdn_f4_kernel(queue & q, const float * conv_out, const float * alpha, const float * dt_bias,
                          const float * ssm_a, const float * beta, float * state, float * attn_out,
                          const step_info * info, int head_dim, int n_k_heads, int n_heads, int conv_dim, float scale,
                          int n_rows, int row0, int tpb_arg, int nreal_arg, pc_snap snap, bool norm_pre,
                          float norm_eps) {
    const int col_groups = head_dim / C;
    const int total_warps = n_heads * col_groups;
    const int n_wg = (total_warps * n_rows + WPW - 1) / WPW;
    const int q_off = 0;
    const int k_off = n_k_heads * head_dim;
    const int v_off = 2 * n_k_heads * head_dim;
    q.parallel_for(
        nd_range<1>((size_t)n_wg * WPW * 32, WPW * 32), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int gid = it.get_group(0) * WPW + it.get_local_id(0) / 32;
            const int r = gid / total_warps;
            const int rr = row0 + r;
            const int wid = gid % total_warps;
            const int lane = it.get_local_id(0) % 32;
            if (rr >= info->n_rows || !info->active[rr]) {
                return;
            }
            const int head = wid / col_groups;
            const int col0 = (wid % col_groups) * C;
            // modulo (interleaved) q/k head pairing, as in the scalar kernel
            const int qk_head = head % n_k_heads;
            const sub_group sgg = it.get_sub_group();
            const int j0 = 4 * lane;
            const int tpb = tpb_arg > 0 ? tpb_arg : info->tpb;
            // see the scalar kernel: nreal_arg is the fused mode-2 batch length
            const int n_real = nreal_arg > 0 ? nreal_arg : row_nr(info, rr);
            const int pc_on = info->pc_active;
            const int pbase = info->pos[rr];

            float * st = state + (size_t)info->slot[rr] * n_heads * head_dim * head_dim
                         + ((size_t)head * head_dim + col0) * head_dim;
            float4 s[C];
#pragma unroll
            for (int c = 0; c < C; c++) {
                s[c] = *(const float4 *)(st + (size_t)c * head_dim + j0);
            }

            const float A = ssm_a[head];
            const float * cor = conv_out + (size_t)rr * tpb * conv_dim;
            const float * alr = alpha + (size_t)rr * tpb * n_heads;
            const float * ber = beta + (size_t)rr * tpb * n_heads;

            for (int t = 0; t < n_real; t++) {
                const float * qv = cor + (size_t)t * conv_dim + q_off + qk_head * head_dim;
                const float * kv = cor + (size_t)t * conv_dim + k_off + qk_head * head_dim;
                float4 k4 = *(const float4 *)(kv + j0);
                float4 q4 = *(const float4 *)(qv + j0);
                if (norm_pre) {
                    // deferred q/k L2 norm with the conv kernel's association
                    const float q0 = qv[lane], q1 = qv[lane + 32], q2 = qv[lane + 64], q3 = qv[lane + 96];
                    const float aq = q0 * q0 + q2 * q2;
                    const float bq = q1 * q1 + q3 * q3;
                    const float invq = 1.0f / sycl::fmax(sycl::sqrt(sg_sum(aq + bq, sgg)), norm_eps);
                    const float k0 = kv[lane], k1 = kv[lane + 32], k2 = kv[lane + 64], k3 = kv[lane + 96];
                    const float ak = k0 * k0 + k2 * k2;
                    const float bk = k1 * k1 + k3 * k3;
                    const float invk = 1.0f / sycl::fmax(sycl::sqrt(sg_sum(ak + bk, sgg)), norm_eps);
                    q4 = mul4(q4, invq);
                    k4 = mul4(k4, invk);
                }
                const float bt = sigmoid_f(ber[t * n_heads + head]);
                const float sp = sycl::log(1.0f + sycl::exp(alr[t * n_heads + head] + dt_bias[head]));
                const float g = sycl::exp(A * sp);
                float del[C];
#pragma unroll
                for (int c = 0; c < C; c++) {
                    const float vval = cor[(size_t)t * conv_dim + v_off + head * head_dim + col0 + c];
                    const float kvv = sg_sum(dot4(s[c], k4), sgg);
                    del[c] = (vval - g * kvv) * bt;
                }
                float at[C];
#pragma unroll
                for (int c = 0; c < C; c++) {
                    s[c] = fma4(k4, del[c], mul4(s[c], g));
                    at[c] = sg_sum(dot4(s[c], q4), sgg) * scale;
                }
                if (lane == 0) {
#pragma unroll
                    for (int c = 0; c < C; c++) {
                        attn_out[((size_t)rr * tpb + t) * n_heads * head_dim + head * head_dim + col0 + c] = at[c];
                    }
                }
                // prefix cache: this token completes a 32-token block -> snapshot
                // (see the scalar kernel: info->mtp_dt snapshots every token)
                if (pc_on && (info->mtp_dt || (pbase + t + 1) % kBlockSize == 0)) {
                    const int stt = info->pc_row_slot[(info->mtp_dt ? t : (pbase + t + 1) / kBlockSize) % kPcMapLen];
                    if (stt >= 0) {
                        float * dst = snap.base + (size_t)stt * snap.stride + snap.layer_off
                                      + ((size_t)head * head_dim + col0) * head_dim;
#pragma unroll
                        for (int c = 0; c < C; c++) {
                            *(float4 *)(dst + (size_t)c * head_dim + j0) = s[c];
                        }
                    }
                }
            }
            if (!info->mtp_dry) {
#pragma unroll
                for (int c = 0; c < C; c++) {
                    *(float4 *)(st + (size_t)c * head_dim + j0) = s[c];
                }
            }
        });
}

// Shared coefficient arithmetic for the GDN recurrence.  Both the recurrence
// kernel and the decode conv kernel (which can precompute these once per head
// for the whole layer) call it so the float results stay bit-identical.
static inline void gdn_head_coeffs(float alpha_v, float beta_v, float dt_bias_v, float A, float & bt, float & g) {
    bt = sigmoid_f(beta_v);
    const float sp = sycl::log(1.0f + sycl::exp(alpha_v + dt_bias_v));
    g = sycl::exp(A * sp);
}

// Prefill GDN recurrence with 16 lanes per state row (2 state rows per warp).
// Original 32-lane tree: mask 16 pairs lanes l and l^16, so lane i (0..15)
// holds original lanes {i, i+16} locally (columns 4*i + 64*j), sums p0+p1
// (stage 16), then four XOR masks (8,4,2,1) finish the bit-identical reduction.
// 2048 warps (4/EU) with half the shuffle instructions and 2x fewer q/k staging
// copies; the 8-lane variant (1024 warps, 2/EU) lost occupancy and regressed.
//
// STAGE copies each token block's v rows and (with PRECOMP) the beta/g
// coefficients into the work-group's SLM with the same cooperative staging
// pass as q/k.  The inner token loop previously issued three independent
// global loads (v, pre_bt, pre_g) per token; with only 4 warps/EU on A770 their
// latency was exposed on the recurrence's serial chain.  The values are
// identical and read in the same per-token order, so the arithmetic stays
// bit-identical.
//
// PC is the prefix-cache snapshot path template (the launcher passes true when
// pc_snap::base is non-null).  Compiling it out keeps the benchmark/no-cache
// prefill free of the snapshot pointer/branch register pressure; with PC the
// runtime `info->pc_active` guard and store order are unchanged.
//
// q is loaded after the state update (not alongside k): that shortens the live
// range of q4 across the k-dot/update and measured ~5% faster on A770 at the
// same bit-identical arithmetic order.  WPW=32 (1024-thread WG, two
// work-groups per head) measured best on A770.  With WPW=32 there are only two
// WGs per Xe core, so the SLM budget allows TB=32 (40 KiB/WG: qk 32 KiB + v 8
// KiB + beta/g 256 B) instead of TB=8 (9 KiB): four times fewer block barriers
// and staging passes, measured 0.818 vs 0.946 ms/layer in the isolated probe
// (TB=16 0.868, TB=48 0.825 but 60 KiB/WG).  The launcher keeps TB=8 for the
// narrower WPW=16/8 fallbacks so a 512-thread card keeps its occupancy.
template <int WPW, bool PRECOMP, bool STAGE, bool PC, int TB>
static void gdn_pf_l16_kernel(queue & q, const float * conv_out, const float * alpha, const float * dt_bias,
                              const float * ssm_a, const float * beta, float * state, float * attn_out,
                              const step_info * info, int head_dim_in, int n_k_heads, int n_heads, int conv_dim,
                              float scale, int n_rows, int row0, int tpb_arg, int nreal_arg, pc_snap snap,
                              const float * pre_bt, const float * pre_g) {
    (void)head_dim_in;
    constexpr int head_dim = 128;
    constexpr int rows_per_warp = 2;
    constexpr int qk_tok = 2 * head_dim;
    constexpr int v_tok = rows_per_warp * WPW;
    constexpr int bg_tok = 2;
    constexpr int hd4 = head_dim / 4;
    const int warps_per_head = head_dim / rows_per_warp;
    const int total_warps = n_heads * warps_per_head;
    const int n_wg = (total_warps * n_rows + WPW - 1) / WPW;
    const int k_off = n_k_heads * head_dim;
    const int v_off = 2 * n_k_heads * head_dim;
    constexpr size_t kShFloats = (size_t)TB * qk_tok + (STAGE ? (size_t)TB * (v_tok + bg_tok) : 0);
    q.submit([&](handler & h) {
        local_accessor<float, 1> sh_acc(kShFloats, h);
        h.parallel_for(nd_range<1>((size_t)n_wg * WPW * 32, WPW * 32),
                       [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int tid = (int)it.get_local_id(0);
            const int lw = tid / 32;
            float * sh = sh_acc.get_multi_ptr<sycl::access::decorated::no>().get();
            float * qk = sh;
            float * vsh = STAGE ? sh + (size_t)TB * qk_tok : nullptr;
            float * bgsh = STAGE ? vsh + (size_t)TB * v_tok : nullptr;
            const int gid = (int)it.get_group(0) * WPW + lw;
            const int r = gid / total_warps;
            const int rr = row0 + r;
            const int wid = gid % total_warps;
            const int lane = tid & 31;
            if (rr >= info->n_rows || !info->active[rr]) {
                return;
            }
            const int head = wid / warps_per_head;
            const int wp = wid % warps_per_head;
            const int rowl = lane >> 4;
            const int i16 = lane & 15;
            const int col0 = wp * rows_per_warp + rowl;
            const int qk_head = head % n_k_heads;
            const sub_group sgg = it.get_sub_group();
            const int tpb = tpb_arg > 0 ? tpb_arg : info->tpb;
            const int n_real = nreal_arg > 0 ? nreal_arg : row_nr(info, rr);
            int pc_on = 0, pbase = 0;
            if constexpr (PC) {
                pc_on = info->pc_active;
                pbase = info->pos[rr];
            }
            float * st = state + (size_t)info->slot[rr] * n_heads * head_dim * head_dim
                         + ((size_t)head * head_dim + col0) * head_dim;
            float4 s[2];
#pragma unroll
            for (int j = 0; j < 2; j++) {
                s[j] = *(const float4 *)(st + 4 * i16 + 64 * j);
            }
            float A = 0.f;
            const float * cor = nullptr;
            const float * alr = nullptr;
            const float * ber = nullptr;
            if constexpr (!PRECOMP) {
                A = ssm_a[head];
                alr = alpha + (size_t)rr * tpb * n_heads;
                ber = beta + (size_t)rr * tpb * n_heads;
            }
            if constexpr (!STAGE) {
                cor = conv_out + (size_t)rr * tpb * conv_dim;
            }
            const int base_row = (wp - lw) * rows_per_warp;
            auto red16 = [&](float v) {
                v += sycl::permute_group_by_xor(sgg, v, 8);
                v += sycl::permute_group_by_xor(sgg, v, 4);
                v += sycl::permute_group_by_xor(sgg, v, 2);
                v += sycl::permute_group_by_xor(sgg, v, 1);
                return v;
            };
            auto step = [&](int t, int bi) {
                const int qbase = bi * qk_tok;
                float4 k4[2];
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const int off = qbase + 4 * i16 + 64 * j;
                    k4[j] = *reinterpret_cast<const float4 *>(&qk[off + head_dim]);
                }
                float bt, g;
                if constexpr (PRECOMP) {
                    if constexpr (STAGE) {
                        bt = bgsh[bi * bg_tok];
                        g = bgsh[bi * bg_tok + 1];
                    } else {
                        const size_t bg_i = (size_t)(rr * tpb + t) * (size_t)n_heads + (size_t)head;
                        bt = pre_bt[bg_i];
                        g = pre_g[bg_i];
                    }
                } else {
                    gdn_head_coeffs(alr[t * n_heads + head], ber[t * n_heads + head], dt_bias[head], A, bt, g);
                }
                float vval;
                if constexpr (STAGE) {
                    vval = vsh[bi * v_tok + lw * rows_per_warp + rowl];
                } else {
                    vval = cor[(size_t)t * conv_dim + v_off + head * head_dim + col0];
                }
                float dk[2];
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    dk[j] = dot4(s[j], k4[j]);
                }
                const float kvv = red16(dk[0] + dk[1]);
                const float del = (vval - g * kvv) * bt;
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    s[j] = fma4(k4[j], del, mul4(s[j], g));
                }
                float4 q4[2];
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const int off = qbase + 4 * i16 + 64 * j;
                    q4[j] = *reinterpret_cast<const float4 *>(&qk[off]);
                }
                float dq[2];
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    dq[j] = dot4(s[j], q4[j]);
                }
                const float at = red16(dq[0] + dq[1]) * scale;
                if (i16 == 0) {
                    attn_out[((size_t)rr * tpb + t) * n_heads * head_dim + head * head_dim + col0] = at;
                }
                if constexpr (PC) {
                    if (pc_on && (info->mtp_dt || (pbase + t + 1) % kBlockSize == 0)) {
                        const int stt =
                            info->pc_row_slot[(info->mtp_dt ? t : (pbase + t + 1) / kBlockSize) % kPcMapLen];
                        if (stt >= 0) {
                            float * dst = snap.base + (size_t)stt * snap.stride + snap.layer_off
                                          + ((size_t)head * head_dim + col0) * head_dim;
#pragma unroll
                            for (int j = 0; j < 2; j++) {
                                *(float4 *)(dst + 4 * i16 + 64 * j) = s[j];
                            }
                        }
                    }
                }
            };
            const int nblk = (n_real + TB - 1) / TB;
            for (int tb = 0; tb < nblk; tb++) {
                const int t0 = tb * TB;
                const int tcnt = sycl::min(TB, n_real - t0);
                for (int u = tid; u < tcnt * 2 * hd4; u += WPW * 32) {
                    const int b = u / (2 * hd4);
                    const int i = u - b * (2 * hd4);
                    const size_t tok_base = (size_t)(rr * tpb + t0 + b) * conv_dim + (size_t)qk_head * head_dim;
                    const int dst = b * qk_tok;
                    if (i < hd4) {
                        const float4 v = *reinterpret_cast<const float4 *>(conv_out + tok_base + 4 * i);
                        *reinterpret_cast<float4 *>(&qk[dst + 4 * i]) = v;
                    } else {
                        const int w = i - hd4;
                        const float4 v = *reinterpret_cast<const float4 *>(conv_out + tok_base + k_off + 4 * w);
                        *reinterpret_cast<float4 *>(&qk[dst + head_dim + 4 * w]) = v;
                    }
                }
                if constexpr (STAGE) {
                    constexpr int v4pt = v_tok / 4;
                    const int nv = tcnt * v4pt;
                    const size_t vbase =
                        (size_t)(rr * tpb + t0) * conv_dim + v_off + (size_t)head * head_dim + (size_t)base_row;
                    for (int u = tid; u < nv; u += WPW * 32) {
                        const int b = u / v4pt;
                        const int qi = u - b * v4pt;
                        const float4 v = *reinterpret_cast<const float4 *>(conv_out + vbase + (size_t)b * conv_dim
                                                                             + 4 * qi);
                        *reinterpret_cast<float4 *>(&vsh[b * v_tok + 4 * qi]) = v;
                    }
                    if (tid < tcnt) {
                        if constexpr (PRECOMP) {
                            const size_t bg_i =
                                (size_t)(rr * tpb + t0 + tid) * (size_t)n_heads + (size_t)head;
                            bgsh[tid * bg_tok] = pre_bt[bg_i];
                            bgsh[tid * bg_tok + 1] = pre_g[bg_i];
                        }
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
                if (tcnt == TB) {
                    for (int bi = 0; bi < TB; bi++) {
                        step(t0 + bi, bi);
                    }
                } else {
                    for (int bi = 0; bi < tcnt; bi++) {
                        step(t0 + bi, bi);
                    }
                }
                if (tb + 1 < nblk) {
                    it.barrier(sycl::access::fence_space::local_space);
                }
            }
            if (!info->mtp_dry) {
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    *(float4 *)(st + 4 * i16 + 64 * j) = s[j];
                }
            }
        });
    });
}

// Float4 decode recurrence with the work-group's q/k staged in SLM: a
// 1024-thread work-group's 8 warps cover 8 consecutive column groups of one
// head, so every warp was re-reading the same 1 KiB q/k.  The work-group loads
// it once into SLM (per token) and every warp reads it from there; same
// dot4 / fma4 / sg_sum order as gdn_f4_kernel, bit-identical.  Decode
// (n_real == 1) only, with col_groups a multiple of WPW so a work-group never
// spans two heads.
// NORMPRE_MODE: 0 = compile the deferred q/k L2 norm out, 1 = compile it in,
// 2 = runtime `norm_pre` branch (the old form, kept for the A/B).  On the 35B
// decode the runtime bool measured 23.6 us/layer against 18.8 us for the
// compile-time form (the branch keeps the norm temporaries live across the
// join and inflates the register footprint of this 4096-warp kernel).
template <int C, int WPW, bool PRECOMP = false, bool SINGLE = false, int NORMPRE_MODE = 2>
static void gdn_f4_shared_kernel(queue & q, const float * conv_out, const float * alpha, const float * dt_bias,
                                 const float * ssm_a, const float * beta, float * state, float * attn_out,
                                 const step_info * info, int head_dim_in, int n_k_heads, int n_heads, int conv_dim,
                                 float scale, int n_rows, int row0, int tpb_arg, int nreal_arg, pc_snap snap,
                                 const float * pre_bt, const float * pre_g, bool norm_pre, float norm_eps) {
    (void)head_dim_in;
    (void)norm_pre;
    // The launcher only dispatches this kernel for head_dim == 128; making it a
    // compile-time constant turns the col_groups division into a shift and
    // shrinks the register footprint (the runtime form measured ~1.5 us slower).
    constexpr int head_dim = 128;
    const int col_groups = head_dim / C;
    const int total_warps = n_heads * col_groups;
    const int n_wg = (total_warps * n_rows + WPW - 1) / WPW;
    const int k_off = n_k_heads * head_dim;
    const int v_off = 2 * n_k_heads * head_dim;
    // Chunked prefill stages a block of tokens per barrier: the recurrence is
    // sequential over tokens in registers, but q/k come from global conv_out.
    // TB=8 (8 KB SLM) measured 91 ms GDN core vs 96 ms at TB=4 on A770 (992
    // tokens, 30 layers): fewer barriers beat the extra occupancy; decode
    // keeps TB=1.
    constexpr int TB = SINGLE ? 1 : 8;
    q.submit([&](handler & h) {
        local_accessor<float, 1> qk_acc((size_t)TB * 2 * head_dim, h);
        h.parallel_for(nd_range<1>((size_t)n_wg * WPW * 32, WPW * 32),
                       [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int tid = (int)it.get_local_id(0);
            float *qk = qk_acc.get_multi_ptr<sycl::access::decorated::no>().get();
            const int gid = (int)it.get_group(0) * WPW + tid / 32;
            const int r = SINGLE ? 0 : gid / total_warps;
            const int rr = row0 + r;
            const int wid = SINGLE ? gid : gid % total_warps;
            const int lane = tid % 32;
            if (rr >= info->n_rows || !info->active[rr]) {
                return;
            }
            const int head = wid / col_groups;
            const int col0 = (wid % col_groups) * C;
            const int qk_head = head % n_k_heads;
            const sub_group sgg = it.get_sub_group();
            const int j0 = 4 * lane;
            // SINGLE: the decode row has one token and tpb == 1 (host dispatch
            // condition).  A compile-time trip count lets the compiler remove
            // the loop back-edge and keep the state in registers; the generic
            // runtime-trip loop measured 2x this kernel on the A770.
            const int tpb = SINGLE ? 1 : (tpb_arg > 0 ? tpb_arg : info->tpb);
            const int n_real = SINGLE ? 1 : (nreal_arg > 0 ? nreal_arg : row_nr(info, rr));
            const int pc_on = info->pc_active;
            const int pbase = info->pos[rr];
            float * st = state + (size_t)info->slot[rr] * n_heads * head_dim * head_dim
                         + ((size_t)head * head_dim + col0) * head_dim;
            float4 s[C];
#pragma unroll
            for (int c = 0; c < C; c++) {
                s[c] = *(const float4 *)(st + (size_t)c * head_dim + j0);
            }
            const float A = ssm_a[head];
            const float * cor = conv_out + (size_t)rr * tpb * conv_dim;
            const float * alr = alpha + (size_t)rr * tpb * n_heads;
            const float * ber = beta + (size_t)rr * tpb * n_heads;
            constexpr int hd4 = head_dim / 4;
            const int nblk = (n_real + TB - 1) / TB;
            for (int tb = 0; tb < nblk; tb++) {
                const int t0 = tb * TB;
                const int tcnt = sycl::min(TB, n_real - t0);
                for (int u = tid; u < tcnt * 2 * hd4; u += WPW * 32) {
                    const int b = u / (2 * hd4);
                    const int i = u - b * (2 * hd4);
                    const size_t tok_base = (size_t)(rr * tpb + t0 + b) * conv_dim + (size_t)qk_head * head_dim;
                    const int dst = b * 2 * head_dim;
                    if (i < hd4) {
                        const float4 v = *reinterpret_cast<const float4 *>(conv_out + tok_base + 4 * i);
                        *reinterpret_cast<float4 *>(&qk[dst + 4 * i]) = v;
                    } else {
                        const int w = i - hd4;
                        const float4 v = *reinterpret_cast<const float4 *>(conv_out + tok_base + k_off + 4 * w);
                        *reinterpret_cast<float4 *>(&qk[dst + head_dim + 4 * w]) = v;
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
                for (int bi = 0; bi < tcnt; bi++) {
                const int t = t0 + bi;
                const int qbase = bi * (2 * head_dim);
                float4 q4{qk[qbase + j0], qk[qbase + j0 + 1], qk[qbase + j0 + 2], qk[qbase + j0 + 3]};
                float4 k4{qk[qbase + head_dim + j0], qk[qbase + head_dim + j0 + 1],
                          qk[qbase + head_dim + j0 + 2], qk[qbase + head_dim + j0 + 3]};
                auto apply_norm = [&]() {
                    // deferred q/k L2 norm: conv_out carries pre-norm silu; the
                    // exact 128-tree association ((v0^2+v2^2)+(v1^2+v3^2)) ->
                    // sg_sum is computed from the staged SLM values (read-only
                    // after the staging barrier, so no extra barrier is needed).
                    const float q0 = qk[qbase + lane], q1 = qk[qbase + lane + 32];
                    const float q2 = qk[qbase + lane + 64], q3 = qk[qbase + lane + 96];
                    const float aq = q0 * q0 + q2 * q2;
                    const float bq = q1 * q1 + q3 * q3;
                    const float invq = 1.0f / sycl::fmax(sycl::sqrt(sg_sum(aq + bq, sgg)), norm_eps);
                    const float k0 = qk[qbase + head_dim + lane], k1 = qk[qbase + head_dim + lane + 32];
                    const float k2 = qk[qbase + head_dim + lane + 64], k3 = qk[qbase + head_dim + lane + 96];
                    const float ak = k0 * k0 + k2 * k2;
                    const float bk = k1 * k1 + k3 * k3;
                    const float invk = 1.0f / sycl::fmax(sycl::sqrt(sg_sum(ak + bk, sgg)), norm_eps);
                    q4 = mul4(q4, invq);
                    k4 = mul4(k4, invk);
                };
                if constexpr (NORMPRE_MODE == 1) {
                    apply_norm();
                } else if constexpr (NORMPRE_MODE == 2) {
                    if (norm_pre) {
                        apply_norm();
                    }
                }
                float bt, g;
                if constexpr (PRECOMP) {
                    const size_t bg_i = (size_t)(rr * tpb + t) * (size_t)n_heads + (size_t)head;
                    bt = pre_bt[bg_i];
                    g = pre_g[bg_i];
                } else {
                    gdn_head_coeffs(alr[t * n_heads + head], ber[t * n_heads + head], dt_bias[head], A, bt, g);
                }
                float del[C];
#pragma unroll
                for (int c = 0; c < C; c++) {
                    const float vval = cor[(size_t)t * conv_dim + v_off + head * head_dim + col0 + c];
                    const float kvv = sg_sum(dot4(s[c], k4), sgg);
                    del[c] = (vval - g * kvv) * bt;
                }
                float at[C];
#pragma unroll
                for (int c = 0; c < C; c++) {
                    s[c] = fma4(k4, del[c], mul4(s[c], g));
                    at[c] = sg_sum(dot4(s[c], q4), sgg) * scale;
                }
                if (lane == 0) {
#pragma unroll
                    for (int c = 0; c < C; c++) {
                        attn_out[((size_t)rr * tpb + t) * n_heads * head_dim + head * head_dim + col0 + c] = at[c];
                    }
                }
                if (pc_on && (info->mtp_dt || (pbase + t + 1) % kBlockSize == 0)) {
                    const int stt =
                        info->pc_row_slot[(info->mtp_dt ? t : (pbase + t + 1) / kBlockSize) % kPcMapLen];
                    if (stt >= 0) {
                        float * dst = snap.base + (size_t)stt * snap.stride + snap.layer_off
                                      + ((size_t)head * head_dim + col0) * head_dim;
#pragma unroll
                        for (int c = 0; c < C; c++) {
                            *(float4 *)(dst + (size_t)c * head_dim + j0) = s[c];
                        }
                    }
                }
                }
                if (tb + 1 < nblk) {
                    it.barrier(sycl::access::fence_space::local_space);
                }
            }
            if (!info->mtp_dry) {
#pragma unroll
                for (int c = 0; c < C; c++) {
                    *(float4 *)(st + (size_t)c * head_dim + j0) = s[c];
                }
            }
        });
    });
}

template <int C, int WPW, bool PRECOMP = false, bool SINGLE = false>
static void gdn_f4_shared_sel(queue & q, const float * conv_out, const float * alpha, const float * dt_bias,
                              const float * ssm_a, const float * beta, float * state, float * attn_out,
                              const step_info * info, int head_dim_in, int n_k_heads, int n_heads, int conv_dim,
                              float scale, int n_rows, int row0, int tpb_arg, int nreal_arg, pc_snap snap,
                              const float * pre_bt, const float * pre_g, bool norm_pre, float norm_eps,
                              int norm_mode) {
#define SI_GDN_SHARED_CALL(MODE)                                                                                      \
    gdn_f4_shared_kernel<C, WPW, PRECOMP, SINGLE, MODE>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out,  \
                                                        info, head_dim_in, n_k_heads, n_heads, conv_dim, scale,    \
                                                        n_rows, row0, tpb_arg, nreal_arg, snap, pre_bt, pre_g,     \
                                                        norm_pre, norm_eps)
    if (norm_mode == 2) {
        SI_GDN_SHARED_CALL(2);
    } else if (norm_mode == 1) {
        SI_GDN_SHARED_CALL(1);
    } else {
        SI_GDN_SHARED_CALL(0);
    }
#undef SI_GDN_SHARED_CALL
}

// ---------------------------------------------------------------------------
// Work-group-per-head GDN.  Every work-group owns one (row, head): all
// head_dim/C column groups of that head are its warps, so the 1 KiB of q/k a
// token needs is staged in shared local memory once per token instead of being
// re-read by each column group (the per-warp mapping pays that re-read
// head_dim/C times, which is what makes the chunk-batched prefill's serial
// token loop expensive).  The work-group shape also lets the gated norm and
// the conv-window update ride in the same launch: the norm needs all 128
// attn values of the head (one work-group barrier), and the conv state is only
// read by the conv kernel - which has already run - so updating it here has no
// reader race.  Same dot / same reduction order as the per-warp kernels, so
// the emitted stream is unchanged.
//
// F4 mirrors the float4 decode mapping (lanes own four contiguous j); the
// scalar mapping mirrors gdn_kernel's (lanes own lane+32*j).  Which one runs
// is the same n_real rule gdn_launch uses, so the arithmetic per token is
// bit-identical to the kernel it replaces.
template <int C, bool F4>
static void gdn_head_kernel(queue & q, const float * qkv_raw, float * conv_state, int conv_k,
                            const float * conv_out, const float * alpha, const float * dt_bias, const float * ssm_a,
                            const float * beta, float * state, float * attn_out, const float * z,
                            const float * norm_w, float * merged, const step_info * info, int head_dim,
                            int n_k_heads, int n_heads, int conv_dim, float scale, int n_rows, int row0,
                            int tpb_arg, int nreal_arg, pc_snap snap, bool fuse_state, bool fuse_gated,
                            float eps, bool last_row_only) {
    const int col_groups = head_dim / C;
    const int wg = col_groups * 32;
    q.submit([&](handler & h) {
        local_accessor<float, 1> sh(2 * head_dim + 2, h);
        h.parallel_for(nd_range<1>((size_t)n_rows * n_heads * wg, wg),
                       [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int g = it.get_group(0);
            const int r = g / n_heads;
            const int head = g % n_heads;
            const int rr = row0 + r;
            if (rr >= info->n_rows || !info->active[rr]) {
                return;
            }
            const int lid = it.get_local_id(0);
            const int lane = lid % 32;
            const int wid = lid / 32; // column group
            const int col0 = wid * C;
            const int qk_head = head % n_k_heads;
            const sub_group sgg = it.get_sub_group();
            const int tpb = tpb_arg > 0 ? tpb_arg : info->tpb;
            const int n_real = nreal_arg > 0 ? nreal_arg : row_nr(info, rr);
            const int q_off = 0;
            const int k_off = n_k_heads * head_dim;
            const int v_off = 2 * n_k_heads * head_dim;
            const int j0 = 4 * lane;
            float * st = state + (size_t)info->slot[rr] * n_heads * head_dim * head_dim
                         + ((size_t)head * head_dim + col0) * head_dim;
            // The state element a lane owns follows the *same* mapping as the
            // arithmetic: float4 decode lanes own four contiguous j, the
            // scalar (chunk) lanes own lane + 32*j.
            const int jb = F4 ? j0 : lane;
            const int js = F4 ? 1 : 32;
            float s[C][4];
#pragma unroll
            for (int c = 0; c < C; c++) {
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    s[c][j] = st[(size_t)c * head_dim + jb + js * j];
                }
            }
            const float A = ssm_a[head];
            const float dtb = dt_bias[head];
            const float * cor = conv_out + (size_t)rr * tpb * conv_dim;
            const int pc_on = info->pc_active;
            const int pbase = info->pos[rr];
            for (int t = 0; t < n_real; t++) {
                // stage this token's q/k (and alpha/beta) once per work-group
                it.barrier();
#pragma unroll 1
                for (int i = lid; i < 2 * head_dim; i += wg) {
                    const size_t src = (size_t)(rr * tpb + t) * conv_dim + qk_head * head_dim
                                    + (i < head_dim ? i : (k_off + i - head_dim));
                    sh[i] = conv_out[src];
                }
                if (lid == 2 * head_dim) {
                    sh[2 * head_dim] = alpha[(size_t)(rr * tpb + t) * n_heads + head];
                    sh[2 * head_dim + 1] = beta[(size_t)(rr * tpb + t) * n_heads + head];
                }
                it.barrier();
                const float bt = sigmoid_f(sh[2 * head_dim + 1]);
                const float sp = sycl::log(1.0f + sycl::exp(sh[2 * head_dim] + dtb));
                const float gmul = sycl::exp(A * sp);
                float del[C], at[C];
#pragma unroll
                for (int c = 0; c < C; c++) {
                    float dots = 0.f;
                    if (F4) {
                        float4 k4{sh[head_dim + j0], sh[head_dim + j0 + 1], sh[head_dim + j0 + 2],
                                  sh[head_dim + j0 + 3]};
                        float4 s4{s[c][0], s[c][1], s[c][2], s[c][3]};
                        dots = dot4(s4, k4);
                    } else {
#pragma unroll
                        for (int j = 0; j < 4; j++) {
                            dots += s[c][j] * sh[head_dim + lane + 32 * j];
                        }
                    }
                    const float vval = cor[(size_t)t * conv_dim + v_off + head * head_dim + col0 + c];
                    del[c] = (vval - gmul * sg_sum(dots, sgg)) * bt;
                }
#pragma unroll
                for (int c = 0; c < C; c++) {
                    float a = 0.f;
                    if (F4) {
                        float4 k4{sh[head_dim + j0], sh[head_dim + j0 + 1], sh[head_dim + j0 + 2],
                                  sh[head_dim + j0 + 3]};
                        float4 q4{sh[j0], sh[j0 + 1], sh[j0 + 2], sh[j0 + 3]};
                        float4 s4{s[c][0], s[c][1], s[c][2], s[c][3]};
                        s4 = fma4(k4, del[c], mul4(s4, gmul));
                        s[c][0] = s4.x();
                        s[c][1] = s4.y();
                        s[c][2] = s4.z();
                        s[c][3] = s4.w();
                        a = dot4(s4, q4);
                    } else {
#pragma unroll
                        for (int j = 0; j < 4; j++) {
                            s[c][j] = gmul * s[c][j] + sh[head_dim + lane + 32 * j] * del[c];
                            a += s[c][j] * sh[lane + 32 * j];
                        }
                    }
                    at[c] = sg_sum(a, sgg) * scale;
                }
                if (lane == 0) {
#pragma unroll
                    for (int c = 0; c < C; c++) {
                        attn_out[((size_t)rr * tpb + t) * n_heads * head_dim + head * head_dim + col0 + c] = at[c];
                    }
                }
                if (pc_on && (info->mtp_dt || (pbase + t + 1) % kBlockSize == 0)) {
                    const int stt = info->pc_row_slot[(info->mtp_dt ? t : (pbase + t + 1) / kBlockSize) % kPcMapLen];
                    if (stt >= 0) {
                        float * dst = snap.base + (size_t)stt * snap.stride + snap.layer_off
                                      + ((size_t)head * head_dim + col0) * head_dim;
#pragma unroll
                        for (int c = 0; c < C; c++) {
#pragma unroll
                            for (int j = 0; j < 4; j++) {
                                dst[(size_t)c * head_dim + jb + js * j] = s[c][j];
                            }
                        }
                    }
                }
            }
            // gated norm: one warp per token of this head, exactly the
            // gated_norm_launch body (32 lanes x head_dim/32 values).
            if (fuse_gated) {
                it.barrier();
                for (int t = wid; t < n_real; t += col_groups) {
                    const int row = rr * tpb + t;
                    const float * a = attn_out + (size_t)row * n_heads * head_dim + head * head_dim;
                    float ss = 0.f;
#pragma unroll
                    for (int i = 0; i < head_dim / 32; i++) {
                        const float v = a[lane + 32 * i];
                        ss += v * v;
                    }
                    const float inv = 1.0f / sycl::sqrt(sg_sum(ss, sgg) / head_dim + eps);
#pragma unroll
                    for (int i = 0; i < head_dim / 32; i++) {
                        const int idx = lane + 32 * i;
                        merged[(size_t)row * n_heads * head_dim + head * head_dim + idx] =
                            a[idx] * inv * norm_w[idx] * silu_f(z[(size_t)row * n_heads * head_dim + head * head_dim + idx]);
                    }
                }
            }
            // conv-window update: every channel belongs to exactly one head or
            // q/k group, so the q/k plane is written by the head that owns the
            // qk group (head < n_k_heads) and v by every head.  The conv kernel
            // has already read the old window (it is a previous launch), so the
            // in-place shift has no reader race.
            if (fuse_state) {
                // A whole-batch call (nreal_arg > 0, mode 2) passes n_rows=1
                // over the linear token buffer; it *is* the last row.
                const int n = nreal_arg > 0 ? nreal_arg : row_nr(info, rr);
                const int base = rr * tpb;
                const int a = base + n - 1;
                const int is_last = nreal_arg > 0 ? 1 : (rr == info->n_rows - 1);
                float * cstate = conv_state + (size_t)info->slot[rr] * 3 * conv_dim;
                const int end_tok = info->pos[rr] + n;
                const int cap = (info->pc_active && end_tok % kBlockSize == 0) ? info->pc_row_slot[(end_tok / kBlockSize) % kPcMapLen] : -1;
                const bool wr = (!last_row_only || is_last) && !info->mtp_dry;
                float * snapdst = cap >= 0 ? snap.base + (size_t)cap * snap.stride + snap.layer_off + snap.gdn_per
                                           : nullptr;
#pragma unroll 1
                for (int i = lid; i < 3 * head_dim; i += wg) {
                    const int plane = i / head_dim;
                    const int ch_i = i % head_dim;
                    int ch;
                    if (plane == 2) {
                        ch = v_off + head * head_dim + ch_i;
                    } else if (head < n_k_heads) {
                        ch = (plane == 0 ? q_off : k_off) + qk_head * head_dim + ch_i;
                    } else {
                        continue;
                    }
                    const float old1 = cstate[(size_t)1 * conv_dim + ch];
                    const float old2 = cstate[(size_t)2 * conv_dim + ch];
                    const float v2 = qkv_raw[(size_t)a * conv_dim + ch];
                    const int a1 = a - 1;
                    const float v1 = (a1 >= base) ? qkv_raw[(size_t)a1 * conv_dim + ch]
                                                  : ((last_row_only && a1 >= 0) ? qkv_raw[(size_t)a1 * conv_dim + ch] : old2);
                    const int a0 = a - 2;
                    const float v0 = (a0 >= base) ? qkv_raw[(size_t)a0 * conv_dim + ch]
                                                  : ((last_row_only && a0 >= 0) ? qkv_raw[(size_t)a0 * conv_dim + ch] : old1);
                    if (wr) {
                        cstate[(size_t)0 * conv_dim + ch] = v0;
                        cstate[(size_t)1 * conv_dim + ch] = v1;
                        cstate[(size_t)2 * conv_dim + ch] = v2;
                    }
                    if (snapdst) {
                        snapdst[(size_t)0 * conv_dim + ch] = v0;
                        snapdst[(size_t)1 * conv_dim + ch] = v1;
                        snapdst[(size_t)2 * conv_dim + ch] = v2;
                    }
                }
            }
            if (!info->mtp_dry) {
#pragma unroll
                for (int c = 0; c < C; c++) {
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        st[(size_t)c * head_dim + jb + js * j] = s[c][j];
                    }
                }
            }
        });
    });
}

// Decode fast path for the warp-per-group conv: one 128-thread work-group
// (4 warps) per 128-channel group, one channel per thread (kernel_size == 4).
// The original warp-per-group kernel has only 64 warps for conv_dim 8192 and
// each lane serialises four channels + four silu; splitting the four 32-lane
// slices across warps keeps the exact per-channel arithmetic and the exact
// ((v0^2+v2^2)+(v1^2+v3^2)) -> sg_sum norm tree (recomputed by warp 0 from the
// staged values) while giving the card 4x the parallelism (measured 1.7x).
static void gdn_conv_wg4_kernel(queue & q, const float * qkv_raw, float * conv_state, const float * conv_w,
                                float * conv_out, const step_info * info, int conv_dim, int head_k_dim,
                                int n_k_heads, float eps, int n_rows, int n_real, int row0, int tpb_arg,
                                bool update_state, pc_snap snap, const float * alpha_raw = nullptr,
                                const float * beta_raw = nullptr, const float * dt_bias = nullptr,
                                const float * ssm_a = nullptr, float * pre_bt = nullptr, float * pre_g = nullptr) {
    const int n_groups = conv_dim / head_k_dim;
    const int n_norm_groups = 2 * n_k_heads;
    const int pre_heads = pre_bt ? (n_groups - n_norm_groups) : 0;
    const int tpb = tpb_arg > 0 ? tpb_arg : info->tpb;
    q.submit([&](handler & h) {
        local_accessor<float, 1> vals(4 * 32, h);
        local_accessor<float, 1> invs(1, h);
        h.parallel_for(nd_range<1>((size_t)n_rows * n_real * n_groups * 128, 128),
                       [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int g = (int)it.get_group(0);
            const int r = g / (n_real * n_groups);
            const int t = (g / n_groups) % n_real;
            const int grp = g % n_groups;
            const int lid = (int)it.get_local_id(0);
            const int k = lid / 32;
            const int lane = lid % 32;
            const int rr = row0 + r;
            if (rr >= info->n_rows || t >= row_nr(info, rr) || !info->active[rr]) {
                return;
            }
            const int row = rr * tpb + t;
            const sub_group sgg = it.get_sub_group();
            const int cb = grp * head_k_dim;
            const int ch = cb + lane + 32 * k;
            float acc = 0.f;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float wv = conv_w[(size_t)i + (size_t)4 * ch];
                const int p = t + i - 3;
                if (p >= 0) {
                    acc += wv * qkv_raw[(size_t)(rr * tpb + p) * conv_dim + ch];
                } else {
                    acc += wv * conv_state[(size_t)info->slot[rr] * 3 * conv_dim
                                           + (size_t)(p + 3) * conv_dim + ch];
                }
            }
            float v = silu_f(acc);
            if (grp < n_norm_groups) {
                vals[k * 32 + lane] = v;
                it.barrier(sycl::access::fence_space::local_space);
                if (k == 0) {
                    const float v0 = vals[0 * 32 + lane];
                    const float v1 = vals[1 * 32 + lane];
                    const float v2 = vals[2 * 32 + lane];
                    const float v3 = vals[3 * 32 + lane];
                    // exact 128-tree association: ((v0^2+v2^2) + (v1^2+v3^2))
                    const float a = v0 * v0 + v2 * v2;
                    const float b = v1 * v1 + v3 * v3;
                    const float ss = sg_sum(a + b, sgg);
                    if (lane == 0) {
                        invs[0] = 1.0f / sycl::fmax(sycl::sqrt(ss), eps);
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
                v *= invs[0];
            }
            if (pre_heads > 0 && grp >= n_norm_groups && grp < n_norm_groups + pre_heads && k == 0 && lane == 0) {
                const int h = grp - n_norm_groups;
                if (h < pre_heads) {
                    const size_t bi = (size_t)row * (size_t)pre_heads + (size_t)h;
                    float bt, g;
                    gdn_head_coeffs(alpha_raw[bi], beta_raw[bi], dt_bias[h], ssm_a[h], bt, g);
                    pre_bt[bi] = bt;
                    pre_g[bi] = g;
                }
            }
            conv_out[(size_t)row * conv_dim + ch] = v;
            if (update_state) {
                const int end_tok = info->pos[rr] + 1;
                const int cap = (info->pc_active && end_tok % kBlockSize == 0)
                                    ? info->pc_row_slot[(end_tok / kBlockSize) % kPcMapLen]
                                    : -1;
                float * cstate = conv_state + (size_t)info->slot[rr] * 3 * conv_dim;
                float * snapdst = cap >= 0
                                      ? snap.base + (size_t)cap * snap.stride + snap.layer_off + snap.gdn_per
                                      : nullptr;
                const float old1 = cstate[(size_t)1 * conv_dim + ch];
                const float old2 = cstate[(size_t)2 * conv_dim + ch];
                const float x = qkv_raw[(size_t)row * conv_dim + ch];
                if (!info->mtp_dry) {
                    cstate[(size_t)0 * conv_dim + ch] = old1;
                    cstate[(size_t)1 * conv_dim + ch] = old2;
                    cstate[(size_t)2 * conv_dim + ch] = x;
                }
                if (snapdst) {
                    snapdst[(size_t)0 * conv_dim + ch] = old1;
                    snapdst[(size_t)1 * conv_dim + ch] = old2;
                    snapdst[(size_t)2 * conv_dim + ch] = x;
                }
            }
        });
    });
}

// ---------------------------------------------------------------------------
// Warp-per-group conv.  conv_l2_launch runs one 128-thread work-group per
// (row, token, channel group) and reduces the q/k L2 norm with a 7-round SLM
// barrier tree.  The same tree is exactly a warp reduction when each lane owns
// the four channels (l, l+32, l+64, l+96): the first two tree steps are
// (v[l]^2+v[l+64]^2) + (v[l+32]^2+v[l+96]^2), and the remaining strides
// 16/8/4/2/1 are the sub-group butterfly.  So one warp does a group's 128
// channels with no local memory and no barriers, bit-identically.
//
// update_state folds the conv-window shift into the same lane for a
// single-token row: that lane is the only reader and writer of its channels,
// so the in-place shift needs no cross-work-item ordering (a separate
// conv_state_update launch copies the same three floats).  Chunked rows keep
// the separate launch because their first tokens read the old window while
// the last token writes the new one.

// Prefill depthwise conv (kernel_size == 4, head_k_dim == 128, cross_row):
// four consecutive tokens per warp.  The same lane layout as the warp-per-
// group kernel keeps the exact 128-channel q/k norm tree (lane owns channels
// lane+32*k, ((v0^2+v2^2)+(v1^2+v3^2)) then the 16/8/4/2/1 butterfly), while
// the 4-token tile amortises the conv weights (one aligned float4 load per
// channel for four tokens) and the raw taps (t-3..t+3 for 4 tokens instead of
// 16 per-token reads).  The four q/k norm reductions are interleaved per
// butterfly stage (each token's own mask order is unchanged).  conv_w is
// channel-major [channel][4] so w4 = conv_w + 4*ch is 16-byte aligned.
// Partial rows and groups use padded xw slots (only valid indices are read);
// both paths were checked bit-identical (max|diff|=0) to the warp-per-group
// kernel on full and partial (990-token) chunk layouts.
static void gdn_conv_k4_kernel(queue & q, const float * qkv_raw, const float * conv_state, const float * conv_w,
                               float * conv_out, const step_info * info, int conv_dim, int head_k_dim,
                               int n_k_heads, float eps, int n_rows, int n_real, int row0, int tpb_arg,
                               const float * alpha_raw, const float * beta_raw, const float * dt_bias,
                               const float * ssm_a, float * pre_bt, float * pre_g) {
    constexpr int K = 4;
    const int n_groups = conv_dim / head_k_dim;
    const int n_norm_groups = 2 * n_k_heads;
    const int pre_heads = pre_bt ? (n_groups - n_norm_groups) : 0;
    const int tpb = tpb_arg > 0 ? tpb_arg : info->tpb;
    const int kt = (n_real + K - 1) / K;
    q.parallel_for(nd_range<1>((size_t)n_rows * kt * n_groups * 32, 32),
                   [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int g = it.get_group(0);
        const int r = g / (kt * n_groups);
        const int tg = (g / n_groups) % kt;
        const int grp = g % n_groups;
        const int lane = it.get_local_id(0);
        const int rr = row0 + r;
        const int t0 = tg * K;
        if (rr >= info->n_rows || !info->active[rr]) return;
        const int nval = sycl::min(n_real, row_nr(info, rr));
        if (t0 >= nval) return;
        const int tcnt = sycl::min(K, nval - t0);
        const bool full = (tcnt == K);
        const sub_group sgg = it.get_sub_group();
        const int cb = grp * head_k_dim;
        float v[K][4];
        const size_t csbase = (size_t)info->slot[rr] * 3 * conv_dim;
        const int gbase = rr * tpb + t0 - (K - 1);
        const bool no_state = (gbase >= 0);
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int ch = cb + lane + 32 * k;
            const sycl::float4 w4 = *reinterpret_cast<const sycl::float4 *>(conv_w + (size_t)4 * ch);
            const float w[4] = {w4.x(), w4.y(), w4.z(), w4.w()};
            float xw[K + 3];
            if (full) {
                if (no_state) {
#pragma unroll
                    for (int idx = 0; idx < K + 3; idx++)
                        xw[idx] = qkv_raw[(size_t)(gbase + idx) * conv_dim + ch];
                } else {
#pragma unroll
                    for (int idx = 0; idx < K + 3; idx++) {
                        const int gt = gbase + idx;
                        xw[idx] = gt >= 0 ? qkv_raw[(size_t)gt * conv_dim + ch]
                                          : conv_state[csbase + (size_t)(gt + 3) * conv_dim + ch];
                    }
                }
            } else {
#pragma unroll
                for (int idx = 0; idx < K + 3; idx++) {
                    if (idx < tcnt + 3) {
                        const int gt = gbase + idx;
                        xw[idx] = gt >= 0 ? qkv_raw[(size_t)gt * conv_dim + ch]
                                          : conv_state[csbase + (size_t)(gt + 3) * conv_dim + ch];
                    } else {
                        xw[idx] = 0.f;
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < K; j++) {
                float acc = 0.f;
#pragma unroll
                for (int i = 0; i < 4; i++) acc += w[i] * xw[j + i];
                v[j][k] = silu_f(acc);
            }
        }
        if (grp < n_norm_groups) {
            float ss[K];
#pragma unroll
            for (int j = 0; j < K; j++) {
                const float a = v[j][0] * v[j][0] + v[j][2] * v[j][2];
                const float b = v[j][1] * v[j][1] + v[j][3] * v[j][3];
                ss[j] = a + b;
            }
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
#pragma unroll
                for (int j = 0; j < K; j++) ss[j] += sycl::permute_group_by_xor(sgg, ss[j], mask);
            }
#pragma unroll
            for (int j = 0; j < K; j++) {
                if (j < tcnt) {
                    const float inv = 1.0f / sycl::fmax(sycl::sqrt(ss[j]), eps);
#pragma unroll
                    for (int k = 0; k < 4; k++) v[j][k] *= inv;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < K; j++) {
            if (j < tcnt) {
                const int row = rr * tpb + t0 + j;
#pragma unroll
                for (int k = 0; k < 4; k++) conv_out[(size_t)row * conv_dim + cb + lane + 32 * k] = v[j][k];
            }
        }
        if (pre_heads > 0 && grp >= n_norm_groups && grp < n_norm_groups + pre_heads && lane == 0) {
            const int h = grp - n_norm_groups;
#pragma unroll
            for (int j = 0; j < K; j++) {
                if (j < tcnt) {
                    const int row = rr * tpb + t0 + j;
                    const size_t bi = (size_t)row * (size_t)pre_heads + (size_t)h;
                    float bt, g2;
                    gdn_head_coeffs(alpha_raw[bi], beta_raw[bi], dt_bias[h], ssm_a[h], bt, g2);
                    pre_bt[bi] = bt;
                    pre_g[bi] = g2;
                }
            }
        }
    });
}

void gdn_conv_launch(queue & q, const float * qkv_raw, float * conv_state, const float * conv_w, float * conv_out,
                     const step_info * info, int conv_dim, int kernel_size, int head_k_dim, int n_k_heads,
                     float eps, int n_rows, int n_real, int row0, int tpb_arg, bool cross_row,
                     bool update_state, pc_snap snap, const float * alpha_raw, const float * beta_raw,
                     const float * dt_bias, const float * ssm_a, float * pre_bt, float * pre_g) {
    const si::dev::profile & cdp = si::dev::for_queue(q);
    const bool wg4 = si::dev::profile_flag(q, "PF_GDN_CONV_WG4", cdp.decode.gdn_conv_wg4 != 0);
    if (wg4 && !cross_row && n_real == 1 && kernel_size == 4 && head_k_dim == 128
        && conv_dim % head_k_dim == 0 && cdp.hw.max_work_group_size >= 128) {
        gdn_conv_wg4_kernel(q, qkv_raw, conv_state, conv_w, conv_out, info, conv_dim, head_k_dim, n_k_heads, eps,
                            n_rows, n_real, row0, tpb_arg, update_state, snap, alpha_raw, beta_raw, dt_bias, ssm_a,
                            pre_bt, pre_g);
        return;
    }
    const bool k4 = si::env::i32("PF_GDN_CONV_K4", 1) != 0;
    if (k4 && cross_row && kernel_size == 4 && head_k_dim == 128 && conv_dim % head_k_dim == 0) {
        gdn_conv_k4_kernel(q, qkv_raw, conv_state, conv_w, conv_out, info, conv_dim, head_k_dim, n_k_heads, eps,
                           n_rows, n_real, row0, tpb_arg, alpha_raw, beta_raw, dt_bias, ssm_a, pre_bt, pre_g);
        return;
    }
    const int n_groups = conv_dim / head_k_dim;
    const int n_norm_groups = 2 * n_k_heads;
    const int pre_heads = pre_bt ? (n_groups - n_norm_groups) : 0;
    const int tpb = tpb_arg > 0 ? tpb_arg : info->tpb;
    q.parallel_for(
        nd_range<1>((size_t)n_rows * n_real * n_groups * 32, 32),
        [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int g = it.get_group(0);
            const int r = g / (n_real * n_groups);
            const int t = (g / n_groups) % n_real;
            const int grp = g % n_groups;
            const int lane = it.get_local_id(0);
            const int rr = row0 + r;
            if (rr >= info->n_rows || t >= row_nr(info, rr) || !info->active[rr]) {
                return;
            }
            const int row = rr * tpb + t;
            const sub_group sgg = it.get_sub_group();
            const int cb = grp * head_k_dim;
            float v[4];
            float ss = 0.f;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                // tree layout: lane owns channels lane + 32*k
                const int ch = cb + lane + 32 * k;
                float acc = 0.f;
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const float wv = conv_w[(size_t)i + (size_t)kernel_size * ch];
                    const int p = t + i - (kernel_size - 1);
                    const int gp = cross_row ? (rr * tpb + p) : p;
                    const int qi = cross_row ? gp : (rr * tpb + p);
                    if (gp >= 0) {
                        acc += wv * qkv_raw[(size_t)qi * conv_dim + ch];
                    } else {
                        acc += wv * conv_state[(size_t)info->slot[rr] * 3 * conv_dim
                                               + (size_t)(gp + kernel_size - 1) * conv_dim + ch];
                    }
                }
                v[k] = silu_f(acc);
            }
            if (grp < n_norm_groups) {
                // exact 128-tree association: ((v0^2+v2^2) + (v1^2+v3^2))
                const float a = v[0] * v[0] + v[2] * v[2];
                const float b = v[1] * v[1] + v[3] * v[3];
                ss = sg_sum(a + b, sgg);
                const float inv = 1.0f / sycl::fmax(sycl::sqrt(ss), eps);
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    v[k] *= inv;
                }
            }
#pragma unroll
            for (int k = 0; k < 4; k++) {
                conv_out[(size_t)row * conv_dim + cb + lane + 32 * k] = v[k];
            }
            if (pre_heads > 0 && grp >= n_norm_groups && grp < n_norm_groups + pre_heads && lane == 0) {
                const int h = grp - n_norm_groups;
                const size_t bi = (size_t)row * (size_t)pre_heads + (size_t)h;
                float bt, g;
                gdn_head_coeffs(alpha_raw[bi], beta_raw[bi], dt_bias[h], ssm_a[h], bt, g);
                pre_bt[bi] = bt;
                pre_g[bi] = g;
            }
            if (update_state && !cross_row && n_real == 1) {
                // the only token of this row: shift the window in place
                const int end_tok = info->pos[rr] + 1;
                const int cap = (info->pc_active && end_tok % kBlockSize == 0) ? info->pc_row_slot[(end_tok / kBlockSize) % kPcMapLen] : -1;
                float * cstate = conv_state + (size_t)info->slot[rr] * 3 * conv_dim;
                float * snapdst = cap >= 0 ? snap.base + (size_t)cap * snap.stride + snap.layer_off + snap.gdn_per
                                           : nullptr;
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const int ch = cb + lane + 32 * k;
                    const float old1 = cstate[(size_t)1 * conv_dim + ch];
                    const float old2 = cstate[(size_t)2 * conv_dim + ch];
                    const float x = qkv_raw[(size_t)row * conv_dim + ch];
                    if (!info->mtp_dry) {
                        cstate[(size_t)0 * conv_dim + ch] = old1;
                        cstate[(size_t)1 * conv_dim + ch] = old2;
                        cstate[(size_t)2 * conv_dim + ch] = x;
                    }
                    if (snapdst) {
                        snapdst[(size_t)0 * conv_dim + ch] = old1;
                        snapdst[(size_t)1 * conv_dim + ch] = old2;
                        snapdst[(size_t)2 * conv_dim + ch] = x;
                    }
                }
            }
        });
}

void gdn_head_launch(queue & q, const float * qkv_raw, float * conv_state, int conv_k, const float * conv_out,
                     const float * alpha, const float * dt_bias, const float * ssm_a, const float * beta,
                     float * state, float * attn_out, const float * z, const float * norm_w, float * merged,
                     const step_info * info, int head_dim, int n_k_heads, int n_heads, int conv_dim, float scale,
                     int n_rows, int row0, int tpb_arg, int nreal_arg, pc_snap snap, bool fuse_state,
                     bool fuse_gated, float eps, bool last_row_only, int cols) {
    const int n_real = nreal_arg > 0 ? nreal_arg : info->n_real;
    const si::dev::profile & dp = si::dev::for_queue(q);
    static const int vec_mode = [] {
        const char * e = si::env::str("PF_GDN_VEC");
        return e ? atoi(e) : -1;
    }();
    // Same float4 rule gdn_launch uses, so the per-token arithmetic is the one
    // the kernel being replaced would have produced.
    const bool f4 = (vec_mode < 0) ? (n_real < dp.shape.gdn_vec_max_rows) : (vec_mode != 0);
    const int cc = cols == 4 ? 4 : 8;
    if (cc == 4) {
        if (f4) {
            gdn_head_kernel<4, true>(q, qkv_raw, conv_state, conv_k, conv_out, alpha, dt_bias, ssm_a, beta, state,
                                     attn_out, z, norm_w, merged, info, head_dim, n_k_heads, n_heads, conv_dim, scale,
                                     n_rows, row0, tpb_arg, nreal_arg, snap, fuse_state, fuse_gated, eps,
                                     last_row_only);
        } else {
            gdn_head_kernel<4, false>(q, qkv_raw, conv_state, conv_k, conv_out, alpha, dt_bias, ssm_a, beta, state,
                                      attn_out, z, norm_w, merged, info, head_dim, n_k_heads, n_heads, conv_dim, scale,
                                      n_rows, row0, tpb_arg, nreal_arg, snap, fuse_state, fuse_gated, eps,
                                      last_row_only);
        }
    } else {
        if (f4) {
            gdn_head_kernel<8, true>(q, qkv_raw, conv_state, conv_k, conv_out, alpha, dt_bias, ssm_a, beta, state,
                                     attn_out, z, norm_w, merged, info, head_dim, n_k_heads, n_heads, conv_dim, scale,
                                     n_rows, row0, tpb_arg, nreal_arg, snap, fuse_state, fuse_gated, eps,
                                     last_row_only);
        } else {
            gdn_head_kernel<8, false>(q, qkv_raw, conv_state, conv_k, conv_out, alpha, dt_bias, ssm_a, beta, state,
                                      attn_out, z, norm_w, merged, info, head_dim, n_k_heads, n_heads, conv_dim, scale,
                                      n_rows, row0, tpb_arg, nreal_arg, snap, fuse_state, fuse_gated, eps,
                                      last_row_only);
        }
    }
}

struct gdn_dpas_wg_kernel {
    const float * state_in;
    const float * conv_out;
    float * state_out;
    float * attn_out;
    const uint32_t * b1;
    const uint32_t * b2;
    const uint32_t * lmat;
    const float * meta;
    const step_info * info;
    pc_snap snap;
    int nh, nkh, conv_dim, T, nch, n_chunks;
    float scale;
    void operator()(nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int d = 128, C = 32;
        constexpr uint32_t OFF_SF0 = 0;       // 8KB state f16 slot 0 / B2
        constexpr uint32_t OFF_SF1 = 8192;    // 8KB state f16 slot 1 / (SCR+Dsc when other)
        constexpr uint32_t OFF_LM = 16384;    // 4KB
        constexpr uint32_t OFF_B1A = 20480;   // 16KB B1 slot A / DeltaS
        constexpr uint32_t OFF_B1B = 36864;   // 16KB B1 slot B / DeltaS
        constexpr uint32_t OFF_KS = 53248;    // 4KB
        constexpr uint32_t OFF_QS = 57344;    // 4KB
        constexpr uint32_t OFF_DEL = 61440;   // 4KB
        esimd::slm_init<65536>();
        const int grp = (int)it.get_group(0);
        const int lid = (int)it.get_local_id(0);
        const int h = grp / 4;
        const int wt = grp % 4;
        const int rbase = wt * 32;
        const int r = rbase + lid;
        const int mt = lid / 8;
        const int mrow = lid % 8;
        const int qh = h % nkh;
        const int voff = 2 * nkh * d + h * d;
        const int slot = info->slot[0];
        const int pc_on = info->pc_active;
        const int pbase = info->pos[0];
        const float * st_in = state_in + (((size_t)slot * (size_t)nh + (size_t)h) * d + (size_t)r) * d;
        float * st_out = state_out + (((size_t)slot * (size_t)nh + (size_t)h) * d + (size_t)r) * d;
        esimd::simd<float, 128> Srow;
        {
            esimd::simd<float, 64> lo = esimd::block_load<float, 64>(st_in);
            esimd::simd<float, 64> hi = esimd::block_load<float, 64>(st_in + 64);
            Srow.template select<64, 1>(0) = lo;
            Srow.template select<64, 1>(64) = hi;
        }
#define WRITE_STATE_F16(BASE) \
        do { \
            _Pragma("unroll") \
            for (int ks = 0; ks < 8; ks++) { \
                esimd::simd<float, 16> fr = Srow.template select<16, 1>(ks * 16); \
                esimd::slm_block_store<sycl::half, 16>( \
                    (uint32_t)((BASE) + (mt * 8 + ks) * 256 + mrow * 32), \
                    esimd::convert<sycl::half>(fr)); \
            } \
        } while (0)
        WRITE_STATE_F16(OFF_SF0);
        for (int ch = 0; ch < n_chunks; ch++) {
            const int t0 = ch * C;
            const size_t hc = (size_t)h * nch + ch;
            const size_t hcq = (size_t)(h % nkh) * nch + ch;
            const uint32_t * b1h = b1 + hcq * (8 * 8 * 64);
            const uint32_t * b2h = b2 + hcq * (16 * 2 * 64);
            const uint32_t * lmh = lmat + hc * (2 * 8 * 64);
            const float * mh = meta + hc * 128;
            const uint32_t SF_CUR = (ch & 1) ? OFF_SF1 : OFF_SF0;
            const uint32_t SF_OTH = (ch & 1) ? OFF_SF0 : OFF_SF1;
            const uint32_t B1_CUR = (ch & 1) ? OFF_B1B : OFF_B1A;
            const uint32_t OFF_SCR = SF_OTH;
            const uint32_t OFF_DSC = SF_OTH + 2048;
            const uint32_t OFF_B2 = SF_CUR;
            const uint32_t OFF_DS = B1_CUR;
            const uint32_t OFF_OP1 = B1_CUR + 8192;
            const uint32_t OFF_META = SF_OTH + 4096;
            const uint32_t OFF_DVN = SF_OTH + 4608;
#define SLM_LD1(OFF) (esimd::slm_block_load<float, 1>((uint32_t)(OFF))[0])
            // B1: flat 16KB, one 512B block per work-item
            {
                const size_t idx = (size_t)lid * 128;
                esimd::simd<uint32_t, 128> raw = esimd::block_load<uint32_t, 128>(b1h + idx);
                esimd::slm_block_store<uint32_t, 128>((uint32_t)(B1_CUR + idx * 4), raw);
            }
            // LM: flat 4KB, one 128B block per work-item
            {
                const size_t idx = (size_t)lid * 32;
                esimd::simd<uint32_t, 32> raw = esimd::block_load<uint32_t, 32>(lmh + idx);
                esimd::slm_block_store<uint32_t, 32>((uint32_t)(OFF_LM + idx * 4), raw);
            }
            if (lid < 16) {
                esimd::simd<float, 8> mraw = esimd::block_load<float, 8>(mh + lid * 8);
                esimd::slm_block_store<float, 8>((uint32_t)(OFF_META + lid * 32), mraw);
            }
            {
                esimd::simd<float, 32> vraw(0.f);
                if (t0 + lid < T) {
                    vraw = esimd::block_load<float, 32>(
                        conv_out + (size_t)(t0 + lid) * conv_dim + voff + rbase);
                }
                esimd::slm_block_store<float, 32>((uint32_t)(OFF_KS + lid * 128), vraw);
            }
            esimd::fence<esimd::fence_mask::local_barrier>(); __esimd_barrier();
            const float pC = SLM_LD1(OFF_META + 96 * 4);
            const float pn_lid = SLM_LD1(OFF_META + (32 + lid) * 4);
            // GEMM1: 32 output tiles, one per work-item; K tiles also build RHS VNNI
            {
                const int qf = lid / 16;
                const int rem = lid % 16;
                const int mt1 = rem / 4, nt = rem % 4;
                esimd::simd<float, 64> acc0(0.f), acc1(0.f);
#pragma unroll
                for (int ks = 0; ks < 8; ks += 2) {
                    esimd::simd<sycl::half, 128> a0 = esimd::slm_block_load<sycl::half, 128>(
                        (uint32_t)(SF_CUR + (mt1 * 8 + ks) * 256));
                    const uint32_t boff0 = B1_CUR + (uint32_t)(((qf * 4 + nt) * 8 + ks) * 256);
                    esimd::simd<uint32_t, 64> raw0 = esimd::slm_block_load<uint32_t, 64>(boff0);
                    esimd::simd<sycl::half, 128> b0;
                    b0.template bit_cast_view<uint32_t>() = raw0;
                    acc0 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(acc0, b0, a0);
                    esimd::simd<sycl::half, 128> a1 = esimd::slm_block_load<sycl::half, 128>(
                        (uint32_t)(SF_CUR + (mt1 * 8 + ks + 1) * 256));
                    const uint32_t boff1 = B1_CUR + (uint32_t)(((qf * 4 + nt) * 8 + ks + 1) * 256);
                    esimd::simd<uint32_t, 64> raw1 = esimd::slm_block_load<uint32_t, 64>(boff1);
                    esimd::simd<sycl::half, 128> b1t;
                    b1t.template bit_cast_view<uint32_t>() = raw1;
                    acc1 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(acc1, b1t, a1);
                }
                esimd::simd<float, 64> acc = acc0 + acc1;
                if (qf) {
                    esimd::simd<uint32_t, 64> offs;
#pragma unroll
                    for (int mm = 0; mm < 8; mm++)
#pragma unroll
                        for (int nn = 0; nn < 8; nn++)
                            offs[mm * 8 + nn] = (uint32_t)(OFF_QS + (nt * 8 + nn) * 128 + (mt1 * 8 + mm) * 4);
                    esimd::slm_scatter<float, 64>(offs, acc);
                } else {
                    const int ksblk = nt >> 1;
                    esimd::simd<float, 8> btv = esimd::slm_block_load<float, 8>(
                        OFF_META + (nt * 8) * 4);
                    esimd::simd<float, 8> pnv = esimd::slm_block_load<float, 8>(
                        OFF_META + (32 + nt * 8) * 4);
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const int tl = nt * 8 + 2 * i;
                        const float bta = btv[2 * i], btb = btv[2 * i + 1];
                        const float pna = pnv[2 * i], pnb = pnv[2 * i + 1];
                        esimd::simd<float, 8> ksa = acc.template select<8, 8>(2 * i);
                        esimd::simd<float, 8> ksb = acc.template select<8, 8>(2 * i + 1);
                        esimd::simd<float, 8> va = esimd::slm_block_load<float, 8>(
                            (uint32_t)(OFF_KS + tl * 128 + mt1 * 32));
                        esimd::simd<float, 8> vb = esimd::slm_block_load<float, 8>(
                            (uint32_t)(OFF_KS + (tl + 1) * 128 + mt1 * 32));
                        esimd::simd<float, 8> ra = va * bta - ksa * (bta * pna);
                        esimd::simd<float, 8> rb = vb * btb - ksb * (btb * pnb);
                        esimd::simd<sycl::half, 16> pr;
                        pr.template select<8, 2>(0) = esimd::convert<sycl::half>(ra);
                        pr.template select<8, 2>(1) = esimd::convert<sycl::half>(rb);
                        const int p = (nt & 1) * 4 + i;
                        esimd::slm_block_store<sycl::half, 16>(
                            (uint32_t)(OFF_SCR + (mt1 * 2 + ksblk) * 256 + p * 32), pr);
                    }
                }
            }
            esimd::fence<esimd::fence_mask::local_barrier>(); __esimd_barrier();
            // Fused Del + DelVNNI + Dsc A: 16 tiles (mg4 x nt4), lid<16
            if (lid < 16) {
                const int mg = lid / 4, nt = lid % 4;
                esimd::simd<float, 64> acc(0.f);
#pragma unroll
                for (int ks = 0; ks < 2; ks++) {
                    esimd::simd<uint32_t, 64> rawb = esimd::slm_block_load<uint32_t, 64>(
                        (uint32_t)(OFF_SCR + (nt * 2 + ks) * 256));
                    esimd::simd<sycl::half, 128> btile;
                    btile.template bit_cast_view<uint32_t>() = rawb;
                    esimd::simd<uint32_t, 64> rawa = esimd::slm_block_load<uint32_t, 64>(
                        (uint32_t)(OFF_LM + (mg * 2 + ks) * 256));
                    esimd::simd<sycl::half, 128> atile;
                    atile.template bit_cast_view<uint32_t>() = rawa;
                    acc = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(acc, btile, atile);
                }
                const int kst = mg / 2;
                const int th = mg & 1;
                // Build Dsc A directly from acc columns
                esimd::simd<float, 8> pss = esimd::slm_block_load<float, 8>(
                    OFF_META + (64 + mg * 8) * 4);
#pragma unroll
                for (int n = 0; n < 8; n++) {
                    esimd::simd<float, 8> col = acc.template select<8, 8>(n);
                    esimd::simd<sycl::half, 8> hv = esimd::convert<sycl::half>(col * pss);
                    esimd::slm_block_store<sycl::half, 8>(
                        (uint32_t)(OFF_DSC + (nt * 2 + kst) * 256 + n * 32 + th * 16), hv);
                }
                // Build DelVNNI directly from acc registers
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    esimd::simd<float, 8> ra = acc.template select<8, 1>((2 * i) * 8);
                    esimd::simd<float, 8> rb = acc.template select<8, 1>((2 * i + 1) * 8);
                    esimd::simd<sycl::half, 16> pr;
                    pr.template select<8, 2>(0) = esimd::convert<sycl::half>(ra);
                    pr.template select<8, 2>(1) = esimd::convert<sycl::half>(rb);
                    const int p = (mg & 1) * 4 + i;
                    esimd::slm_block_store<sycl::half, 16>(
                        (uint32_t)(OFF_DVN + (nt * 2 + kst) * 256 + p * 32), pr);
                }
            } else {
                const int u = lid - 16;
                const size_t idx = (size_t)u * 128;
                esimd::simd<uint32_t, 128> raw = esimd::block_load<uint32_t, 128>(b2h + idx);
                esimd::slm_block_store<uint32_t, 128>((uint32_t)(OFF_B2 + idx * 4), raw);
            }
            esimd::fence<esimd::fence_mask::local_barrier>(); __esimd_barrier();
            // O partials: 16 tiles x 2 ks = 32 tasks, one per work-item
            {
                const int tile = lid >> 1;
                const int ks = lid & 1;
                const int mg = tile / 4, nt = tile % 4;
                esimd::simd<float, 64> acc(0.f);
                esimd::simd<uint32_t, 64> rawb = esimd::slm_block_load<uint32_t, 64>(
                    (uint32_t)(OFF_DVN + (nt * 2 + ks) * 256));
                esimd::simd<sycl::half, 128> btile;
                btile.template bit_cast_view<uint32_t>() = rawb;
                esimd::simd<uint32_t, 64> rawa = esimd::slm_block_load<uint32_t, 64>(
                    (uint32_t)(OFF_LM + 2048 + (mg * 2 + ks) * 256));
                esimd::simd<sycl::half, 128> atile;
                atile.template bit_cast_view<uint32_t>() = rawa;
                acc = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(acc, btile, atile);
                const uint32_t pb = ks ? OFF_OP1 : OFF_DEL;
#pragma unroll
                for (int mm = 0; mm < 8; mm++) {
                    const int t = mg * 8 + mm;
                    esimd::simd<float, 8> om = acc.template select<8, 1>(mm * 8);
                    esimd::slm_block_store<float, 8>(
                        (uint32_t)(pb + (t * 32 + nt * 8) * 4), om);
                }
            }
            // State update: 64 tiles (mt4 x nt16), two mt per work-item sharing B2
            {
                const int nt = lid & 15;
                const int mtA = lid >> 4;
                const int mtB = mtA + 2;
                esimd::simd<float, 64> accA(0.f), accB(0.f);
#pragma unroll
                for (int ks = 0; ks < 2; ks++) {
                    esimd::simd<uint32_t, 64> raw = esimd::slm_block_load<uint32_t, 64>(
                        (uint32_t)(OFF_B2 + (nt * 2 + ks) * 256));
                    esimd::simd<sycl::half, 128> b;
                    b.template bit_cast_view<uint32_t>() = raw;
                    esimd::simd<uint32_t, 64> rawa = esimd::slm_block_load<uint32_t, 64>(
                        (uint32_t)(OFF_DSC + (mtA * 2 + ks) * 256));
                    esimd::simd<sycl::half, 128> aA;
                    aA.template bit_cast_view<uint32_t>() = rawa;
                    accA = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(accA, b, aA);
                    esimd::simd<uint32_t, 64> rawb = esimd::slm_block_load<uint32_t, 64>(
                        (uint32_t)(OFF_DSC + (mtB * 2 + ks) * 256));
                    esimd::simd<sycl::half, 128> aB;
                    aB.template bit_cast_view<uint32_t>() = rawb;
                    accB = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(accB, b, aB);
                }
                esimd::slm_block_store<sycl::half, 64>(
                    (uint32_t)(OFF_DS + (mtA * 16 + nt) * 128),
                    esimd::convert<sycl::half>(accA));
                esimd::slm_block_store<sycl::half, 64>(
                    (uint32_t)(OFF_DS + (mtB * 16 + nt) * 128),
                    esimd::convert<sycl::half>(accB));
            }
            esimd::fence<esimd::fence_mask::local_barrier>(); __esimd_barrier();
            {
                const int t = lid;
                esimd::simd<float, 32> p0 = esimd::slm_block_load<float, 32>(
                    (uint32_t)(OFF_DEL + (uint32_t)(t * 128)));
                esimd::simd<float, 32> p1 = esimd::slm_block_load<float, 32>(
                    (uint32_t)(OFF_OP1 + (uint32_t)(t * 128)));
                const float pn = pn_lid;
                esimd::simd<float, 32> qs = esimd::slm_block_load<float, 32>(
                    (uint32_t)(OFF_QS + t * 128));
                esimd::simd<float, 32> out32 = (p0 + p1 + qs * pn) * scale;
                if (t0 + t < T) {
                    esimd::block_store<float, 32>(
                        attn_out + ((size_t)(t0 + t) * nh + h) * d + rbase, out32);
                }
            }
            {
                const uint32_t rm = (uint32_t)(OFF_DS + ((mt * 16) * 128) + mrow * 16);
#pragma unroll
                for (int nt = 0; nt < 16; nt++) {
                    esimd::simd<sycl::half, 8> dh = esimd::slm_block_load<sycl::half, 8>(
                        (uint32_t)(rm + (uint32_t)(nt * 128)));
                    esimd::simd<float, 8> dlt = esimd::convert<float>(dh);
                    esimd::simd<float, 8> old = Srow.template select<8, 1>(nt * 8);
                    Srow.template select<8, 1>(nt * 8) = old * pC + dlt;
                }
            }
            WRITE_STATE_F16(SF_OTH);
            if (pc_on && (ch + 1) * C <= T) {
                const int absb = pbase + (ch + 1) * C;
                if (absb % kBlockSize == 0) {
                    const int stt = info->pc_row_slot[(absb / kBlockSize) % kPcMapLen];
                    if (stt >= 0) {
                        float * dst = snap.base + (size_t)stt * (size_t)snap.stride + snap.layer_off
                                      + ((size_t)h * 128 + (size_t)r) * 128;
                        esimd::block_store<float, 64>(dst, Srow.template select<64, 1>(0));
                        esimd::block_store<float, 64>(dst + 64, Srow.template select<64, 1>(64));
                    }
                }
            }
        }
        esimd::block_store<float, 64>(st_out, Srow.template select<64, 1>(0));
        esimd::block_store<float, 64>(st_out + 64, Srow.template select<64, 1>(64));
#undef SLM_LD1
#undef WRITE_STATE_F16
    }
};


// ---- Device prep for the WG32 DPAS chunked recurrence ---------------------
// One 32-thread workgroup per (head, chunk).  Stages Q/K transposed with a
// padded stride, computes meta (log-decay, P/Pscale), lower-triangle L/M,
// inverts L, and packs the DPAS f16 tiles (B1/B2/LM) and float meta.
static inline uint16_t gdn_half_bits(float v) {
    sycl::half h = sycl::half(v);
    return __builtin_bit_cast(uint16_t, h);
}
static inline void gdn_store4_half(sycl::half * base, int e0, float a, float b, float c, float d) {
    uint64_t w = (uint64_t)gdn_half_bits(a) | ((uint64_t)gdn_half_bits(b) << 16)
                 | ((uint64_t)gdn_half_bits(c) << 32) | ((uint64_t)gdn_half_bits(d) << 48);
    *reinterpret_cast<uint64_t *>(base + e0) = w;
}
// Optimized prep: Q/K staged as half-rounded floats in a [dim][33] SLM
// layout (conflict-free for both the token-major staging stores and the
// transposed dot reads), only the lower triangle is computed, both value
// heads' log-decay scans and meta planes run in parallel warps, and the
// triangular inverse writes a fully-defined LI (including padded rows/cols).
static void gdn_dpas_prep(sycl::queue & q, const float * conv_out, const float * pre_bt,
                          const float * pre_g, int n_heads, int n_k_heads, int conv_dim, int T, int nch,
                          uint16_t * b1, uint16_t * b2, uint16_t * lm, float * meta) {
    constexpr int C = 32, D = 128, STR = 33, NW = 1024;
    constexpr int OFF_K = 0;
    constexpr int OFF_Q = OFF_K + D * STR;
    constexpr int OFF_DK = OFF_Q + D * STR;
    constexpr int OFF_DQ = OFF_DK + C * C;
    constexpr int OFF_L = OFF_DQ + C * C;
    constexpr int OFF_M = OFF_L + C * C;
    constexpr int OFF_LI = OFF_M + C * C;
    constexpr int OFF_BTA = OFF_LI + C * C;
    constexpr int OFF_LOG = OFF_BTA + 2 * C;
    constexpr int SLM_F = OFF_LOG + 2 * (C + 1);
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm_acc(SLM_F, h);
        h.parallel_for(sycl::nd_range<1>((size_t)n_k_heads * nch * NW, NW),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int gid = (int)it.get_group(0);
            const int tid = (int)it.get_local_id(0);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const int qh = gid / nch;
            const int ch = gid % nch;
            const int t0 = ch * C;
            const int Ct = sycl::min(C, T - t0);
            float * slm = slm_acc.get_multi_ptr<sycl::access::decorated::no>().get();
            float * Kt = slm + OFF_K;
            float * Qt = slm + OFF_Q;
            float * DK = slm + OFF_DK;
            float * DQ = slm + OFF_DQ;
            float * L = slm + OFF_L;
            float * M = slm + OFF_M;
            float * LI = slm + OFF_LI;
            float * BTA = slm + OFF_BTA;
            float * logp = slm + OFF_LOG;
            const int k_off = n_k_heads * D;
            // Stage half-rounded Q/K transposed [dim][token] as floats.
            for (int idx = tid; idx < D * C; idx += NW) {
                const int tok = idx >> 7;
                const int d = idx & 127;
                float kv = 0.f, qv = 0.f;
                if (tok < Ct) {
                    const float * row = conv_out + (size_t)(t0 + tok) * conv_dim;
                    qv = (float)sycl::half(row[qh * D + d]);
                    kv = (float)sycl::half(row[k_off + qh * D + d]);
                }
                Kt[d * STR + tok] = kv;
                Qt[d * STR + tok] = qv;
            }
            it.barrier(sycl::access::fence_space::local_space);
            // Lower-triangle DK/DQ dots (warps 2..18) overlap with both value
            // heads' parallel log-decay scans and scalar meta planes (warps 0/1).
            const sub_group sgg = it.get_sub_group();
            if (warp < 2) {
                const int hs = warp;
                const int hh = qh + hs * n_k_heads;
                const int t = lane;
                float bt = 0.f, lg = 0.f;
                if (t < Ct) {
                    const size_t bi = (size_t)(t0 + t) * (size_t)n_heads + (size_t)hh;
                    bt = pre_bt[bi];
                    const float gv = pre_g[bi];
                    lg = sycl::log(gv > 1e-45f ? gv : 1e-45f);
                }
                float lp = lg;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const float pv = sycl::shift_group_right(sgg, lp, off);
                    if (lane >= off) {
                        lp += pv;
                    }
                }
                const float lpC = sycl::select_from_group(sgg, lp, 31);
                BTA[hs * C + t] = bt;
                logp[hs * (C + 1) + t + 1] = lp;
                if (t == 0) {
                    logp[hs * (C + 1)] = 0.f;
                }
                float * mh = meta + (size_t)hh * nch * 128 + (size_t)ch * 128;
                if (t < Ct) {
                    mh[t] = bt;
                    mh[32 + t] = sycl::exp(lp);
                    mh[64 + t] = sycl::exp(lpC - lp);
                } else {
                    mh[t] = 0.f;
                    mh[32 + t] = 0.f;
                    mh[64 + t] = 0.f;
                }
                if (t == 0) {
                    mh[96] = sycl::exp(lpC);
                }
            } else if (tid >= 64 && tid - 64 < C * (C + 1) / 2) {
                const int pair = tid - 64;
                int t = (int)((sycl::sqrt((float)(8 * pair + 1)) - 1.f) * 0.5f);
                while ((t + 1) * (t + 2) / 2 <= pair) t++;
                while (t * (t + 1) / 2 > pair) t--;
                const int j = pair - t * (t + 1) / 2;
                if (t < Ct) {
                    float sk = 0.f, sq = 0.f;
#pragma unroll 4
                    for (int d = 0; d < D; d++) {
                        const float kt = Kt[d * STR + t];
                        const float qt = Qt[d * STR + t];
                        const float kj = Kt[d * STR + j];
                        sk += kt * kj;
                        sq += qt * kj;
                    }
                    DK[t * C + j] = sk;
                    DQ[t * C + j] = sq;
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
            sycl::half * b1h = reinterpret_cast<sycl::half *>(b1) + (size_t)qh * nch * (8 * 8 * 128)
                               + (size_t)ch * (8 * 8 * 128);
            sycl::half * b2h = reinterpret_cast<sycl::half *>(b2) + (size_t)qh * nch * (16 * 2 * 128)
                               + (size_t)ch * (16 * 2 * 128);
            const bool tri = tid < C * (C + 1) / 2;
            int tri_t = 0, tri_j = 0;
            if (tri) {
                tri_t = (int)((sycl::sqrt((float)(8 * tid + 1)) - 1.f) * 0.5f);
                while ((tri_t + 1) * (tri_t + 2) / 2 <= tid) tri_t++;
                while (tri_t * (tri_t + 1) / 2 > tid) tri_t--;
                tri_j = tid - tri_t * (tri_t + 1) / 2;
            }
            for (int hs = 0; hs < 2; hs++) {
                const int hh = qh + hs * n_k_heads;
                const float * bta = BTA + hs * C;
                const float * lp = logp + hs * (C + 1);
                // Build L (strict lower) and M (lower incl. diag) for this head.
                if (tri && tri_t < Ct) {
                    const int t = tri_t, j = tri_j;
                    const float diff = lp[t + 1] - lp[j + 1];
                    const float ratio = sycl::exp(diff < 0.f ? diff : 0.f);
                    L[t * C + j] = (j < t) ? bta[t] * ratio * DK[t * C + j] : 0.f;
                    M[t * C + j] = ratio * DQ[t * C + j];
                }
                it.barrier(sycl::access::fence_space::local_space);
                // Invert unit-lower L into a fully-defined LI.
                {
                    const int j = warp;
                    if (j < Ct) {
                        float li_col = (lane == j) ? 1.f : 0.f;
                        for (int i = j + 1; i < Ct; i++) {
                            float v = (lane >= j && lane < i) ? L[i * C + lane] * li_col : 0.f;
                            v += sycl::permute_group_by_xor(sgg, v, 16);
                            v += sycl::permute_group_by_xor(sgg, v, 8);
                            v += sycl::permute_group_by_xor(sgg, v, 4);
                            v += sycl::permute_group_by_xor(sgg, v, 2);
                            v += sycl::permute_group_by_xor(sgg, v, 1);
                            if (lane == i) li_col = -v;
                        }
                        LI[lane * C + j] = (lane >= j && lane < Ct) ? li_col : 0.f;
                    } else {
                        LI[lane * C + j] = (lane == j) ? 1.f : 0.f;
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
                // Pack LM tiles for this head (LI full, M masked to the lower triangle).
                sycl::half * lmh = reinterpret_cast<sycl::half *>(lm) + (size_t)hh * nch * (2 * 8 * 128)
                                   + (size_t)ch * (2 * 8 * 128);
                for (int idx = warp; idx < 16; idx += 32) {
                    const int which = idx >> 3, tile = idx & 7;
                    const int mg = tile >> 1, ks = tile & 1;
                    float vv[4];
#pragma unroll
                    for (int u = 0; u < 4; u++) {
                        const int e = lane * 4 + u;
                        const int m = e >> 4, k = e & 15;
                        const int tr = mg * 8 + m, tc = ks * 16 + k;
                        vv[u] = which ? ((tr < Ct && tc <= tr) ? M[tr * C + tc] : 0.f)
                                      : LI[tr * C + tc];
                    }
                    gdn_store4_half(lmh + which * 1024 + tile * 128 + lane * 4, 0, vv[0], vv[1], vv[2], vv[3]);
                }
                it.barrier(sycl::access::fence_space::local_space);
            }
            // Pack B1/B2 once per q/k head.
            for (int tile = warp; tile < 64; tile += 32) {
                const int nt = tile >> 3;
                const int ks = tile & 7;
                const bool isq = nt >= 4;
                const int tt = nt & 3;
                float vv[4];
#pragma unroll
                for (int u = 0; u < 4; u++) {
                    const int e = lane * 4 + u;
                    const int kp = e >> 4;
                    const int rem = e & 15;
                    const int n = rem >> 1;
                    const int k = (kp << 1) | (rem & 1);
                    const int c = ks * 16 + k;
                    const int tok = tt * 8 + n;
                    vv[u] = (isq ? Qt : Kt)[c * STR + tok];
                }
                gdn_store4_half(b1h + tile * 128 + lane * 4, 0, vv[0], vv[1], vv[2], vv[3]);
            }
            for (int tile = warp; tile < 32; tile += 32) {
                const int nt = tile >> 1;
                const int ks = tile & 1;
                float vv[4];
#pragma unroll
                for (int u = 0; u < 4; u++) {
                    const int e = lane * 4 + u;
                    const int kp = e >> 4;
                    const int rem = e & 15;
                    const int n = rem >> 1;
                    const int k = (kp << 1) | (rem & 1);
                    const int tok = ks * 16 + k;
                    const int col = nt * 8 + n;
                    vv[u] = Kt[col * STR + tok];
                }
                gdn_store4_half(b2h + tile * 128 + lane * 4, 0, vv[0], vv[1], vv[2], vv[3]);
            }
        });
    });
}


// Device-prep + WG32 register-state DPAS chunked GDN recurrence.  Selected for
// prefill (mode 2) on qwen4exp's n_heads == 2*n_k_heads geometry when
// PF_GDN_DPAS is enabled (default on; =0 restores the bit-exact l16 path), with
// precomputed beta/g planes and prefix-cache snapshots at chunk boundaries.  A
// PC-active forward whose base token is not 32-aligned falls back to l16 so no
// mid-chunk checkpoint is missed.  All unsupported shapes keep l16.
static void gdn_dpas_prefill_launch(queue & q, const float * conv_out, const float * pre_bt, const float * pre_g,
                                    float * state, float * attn_out, const step_info * info, int head_dim,
                                    int n_k_heads, int n_heads, int conv_dim, float scale, int T, float * ws,
                                    pc_snap snap) {
    const int nch = (T + 31) / 32;
    uint16_t * b1 = reinterpret_cast<uint16_t *>(ws);
    uint16_t * b2 = b1 + (size_t)n_k_heads * nch * (8 * 8 * 128);
    uint16_t * lm = b2 + (size_t)n_k_heads * nch * (16 * 2 * 128);
    float * meta = reinterpret_cast<float *>(lm + (size_t)n_heads * nch * (2 * 8 * 128));
    gdn_dpas_prep(q, conv_out, pre_bt, pre_g, n_heads, n_k_heads, conv_dim, T, nch, b1, b2, lm, meta);
    gdn_dpas_wg_kernel k{state, conv_out, state, attn_out, reinterpret_cast<const uint32_t *>(b1),
                         reinterpret_cast<const uint32_t *>(b2), reinterpret_cast<const uint32_t *>(lm), meta, info,
                         snap, n_heads, n_k_heads, conv_dim, T, nch, nch, scale};
    q.parallel_for(nd_range<1>((size_t)n_heads * 4 * 32, 32), k);
}

void gdn_launch(queue & q, const float * conv_out, const float * alpha, const float * dt_bias, const float * ssm_a,
                const float * beta, float * state, float * attn_out, const step_info * info, int head_dim,
                int n_k_heads, int n_heads, int conv_dim, float scale, int n_slots, int n_rows, int row0,
                int tpb_arg, int nreal_arg, pc_snap snap, const float * pre_bt, const float * pre_g,
                bool qk_norm_pre, float norm_eps, float * gdn_dpas_ws) {
    (void)n_slots;
    const si::dev::profile & dp = si::dev::for_queue(q);
    // PF_GDN_COLS=1/2/4/8: state rows per warp (1 = the original mapping), and
    // PF_GDN_WG: warps per workgroup.  The *env* is the same on every card, so it
    // is read once; the profile default is not - it comes from this queue's own
    // device via `dp`, so a split across cards with different gdn tuning gets the
    // right shape on each.  Baking either into a function-local static would pin
    // the whole process to whichever card resolved first, which is the bug this
    // whole per-device path exists to fix.
    static const int cols_env = [] {
        const char * e = si::env::str("PF_GDN_COLS");
        return e ? atoi(e) : 0;
    }();
    const int cols_src = cols_env ? cols_env : dp.shape.gdn_cols;
    const int cols = (cols_src == 1 || cols_src == 2 || cols_src == 4 || cols_src == 8) ? cols_src : 2;
    static const int wpw_env = [] {
        const char * e = si::env::str("PF_GDN_WG");
        return e ? atoi(e) : 0;
    }();
    const int wpw_src = wpw_env ? wpw_env : dp.shape.gdn_warps_per_wg;
    const int wpw = wpw_src == 1 ? 1 : (wpw_src == 2 ? 2 : (wpw_src == 4 ? 4 : (wpw_src == 16 ? 16 : 8)));
    // decode has one token per row: halving the warp count costs more than the
    // shared q/k loads save, so only batch columns when the row has real work
    const int n_real = nreal_arg > 0 ? nreal_arg : info->n_real;
    // PF_GDN_COLS_MIN: the n_real at which batching columns starts paying.  The
    // default 8 is the prefill's row width; the MTP verify runs n_real = k+1 = 5
    // and was therefore excluded, so the knob exists to price the verify's
    // recurrence against the multi-column path (measured: every PF_GDN_COLS>1
    // variant is 1-1.7 ms slower there, so the gate is right).
    static const int cols_min = [] {
        const char * e = si::env::str("PF_GDN_COLS_MIN");
        return e ? atoi(e) : 8;
    }();
    const int c = (n_real >= cols_min && head_dim % cols == 0) ? cols : 1;

    // float4 (contiguous 4 columns per lane) variant: one 16-byte load per
    // lane for q/k instead of four 4-byte loads; the state lives in one float4
    // register.  It only pays for a *single* token per row: the float4 state
    // slice is 4x the registers, so as soon as a row carries more the occupancy
    // collapses.  Measured on the 27B / 2x A770, the gdn kernel's ms per pass:
    //
    //   n_real     1     2     4     8    12    16    32
    //   float4  4.64  7.66  7.68 10.24 12.38 14.63 22.03
    //   scalar  4.89  5.23  5.23  5.92  6.91  8.26 12.17
    //
    // i.e. float4 wins by 0.25 ms at n_real=1 (the plain decode) and loses by
    // 1.46x from n_real=2, widening to 1.81x at 32 - its marginal is 0.51 ms per
    // extra token against the scalar path's 0.25.  The MTP verify sits at
    // n_real = k+1 = 5, where the scalar kernel is 2.5 ms of a ~95 ms pass
    // faster.  PF_GDN_VEC: unset/-1 = this rule, 0 = always scalar, 1 = always
    // float4 (the old default, kept for A/B).
    static const int vec_mode = [] {
        const char * e = si::env::str("PF_GDN_VEC");
        return e ? atoi(e) : -1;
    }();
    const bool f4 = (vec_mode < 0) ? (n_real < dp.shape.gdn_vec_max_rows) : (vec_mode != 0);
    const bool shared_qk_env = si::dev::profile_flag(q, "PF_GDN_SHARED_QK", dp.decode.gdn_shared_qk != 0);
    if (shared_qk_env && f4 && n_real == 1 && head_dim == 128 && wpw == 8) {
        const int cc = (c == 1) ? 1 : (c == 2 ? 2 : 4);
        const int cg = head_dim / cc;
        if (cg >= wpw && cg % wpw == 0) {
            const bool single =
                    si::dev::profile_flag(q, "PF_GDN_SINGLE", dp.decode.gdn_single != 0) && n_rows == 1 && row0 == 0
                    && nreal_arg == 1 && tpb_arg == 1;
            // PF_GDN_NORM_SPEC=0 restores the runtime norm_pre branch (A/B).
            const bool norm_spec = si::dev::profile_flag(q, "PF_GDN_NORM_SPEC", dp.decode.gdn_norm_spec != 0);
            const int norm_mode = !norm_spec ? 2 : (qk_norm_pre ? 1 : 0);
            if (pre_bt && pre_g) {
                if (single) {
                    switch (cc) {
                    case 1:
                        gdn_f4_shared_sel<1, 8, true, true>(q, conv_out, alpha, dt_bias, ssm_a, beta, state,
                                                               attn_out, info, head_dim, n_k_heads, n_heads, conv_dim,
                                                               scale, n_rows, row0, tpb_arg, nreal_arg, snap, pre_bt,
                                                               pre_g, qk_norm_pre, norm_eps, norm_mode);
                        return;
                    case 2:
                        gdn_f4_shared_sel<2, 8, true, true>(q, conv_out, alpha, dt_bias, ssm_a, beta, state,
                                                               attn_out, info, head_dim, n_k_heads, n_heads, conv_dim,
                                                               scale, n_rows, row0, tpb_arg, nreal_arg, snap, pre_bt,
                                                               pre_g, qk_norm_pre, norm_eps, norm_mode);
                        return;
                    default:
                        gdn_f4_shared_sel<4, 8, true, true>(q, conv_out, alpha, dt_bias, ssm_a, beta, state,
                                                               attn_out, info, head_dim, n_k_heads, n_heads, conv_dim,
                                                               scale, n_rows, row0, tpb_arg, nreal_arg, snap, pre_bt,
                                                               pre_g, qk_norm_pre, norm_eps, norm_mode);
                        return;
                    }
                }
                switch (cc) {
                case 1:
                    gdn_f4_shared_sel<1, 8, true>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info,
                                                     head_dim, n_k_heads, n_heads, conv_dim, scale, n_rows, row0,
                                                     tpb_arg, nreal_arg, snap, pre_bt, pre_g, qk_norm_pre, norm_eps, norm_mode);
                    return;
                case 2:
                    gdn_f4_shared_sel<2, 8, true>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info,
                                                     head_dim, n_k_heads, n_heads, conv_dim, scale, n_rows, row0,
                                                     tpb_arg, nreal_arg, snap, pre_bt, pre_g, qk_norm_pre, norm_eps, norm_mode);
                    return;
                default:
                    gdn_f4_shared_sel<4, 8, true>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info,
                                                     head_dim, n_k_heads, n_heads, conv_dim, scale, n_rows, row0,
                                                     tpb_arg, nreal_arg, snap, pre_bt, pre_g, qk_norm_pre, norm_eps, norm_mode);
                    return;
                }
            }
            if (single) {
                switch (cc) {
                case 1:
                    gdn_f4_shared_sel<1, 8, false, true>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out,
                                                            info, head_dim, n_k_heads, n_heads, conv_dim, scale, n_rows,
                                                            row0, tpb_arg, nreal_arg, snap, nullptr, nullptr,
                                                            qk_norm_pre, norm_eps, norm_mode);
                    return;
                case 2:
                    gdn_f4_shared_sel<2, 8, false, true>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out,
                                                            info, head_dim, n_k_heads, n_heads, conv_dim, scale, n_rows,
                                                            row0, tpb_arg, nreal_arg, snap, nullptr, nullptr,
                                                            qk_norm_pre, norm_eps, norm_mode);
                    return;
                default:
                    gdn_f4_shared_sel<4, 8, false, true>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out,
                                                            info, head_dim, n_k_heads, n_heads, conv_dim, scale, n_rows,
                                                            row0, tpb_arg, nreal_arg, snap, nullptr, nullptr,
                                                            qk_norm_pre, norm_eps, norm_mode);
                    return;
                }
            }
            switch (cc) {
            case 1:
                gdn_f4_shared_sel<1, 8, false>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info,
                                                  head_dim, n_k_heads, n_heads, conv_dim, scale, n_rows, row0, tpb_arg,
                                                  nreal_arg, snap, nullptr, nullptr, qk_norm_pre, norm_eps, norm_mode);
                return;
            case 2:
                gdn_f4_shared_sel<2, 8, false>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info,
                                                  head_dim, n_k_heads, n_heads, conv_dim, scale, n_rows, row0, tpb_arg,
                                                  nreal_arg, snap, nullptr, nullptr, qk_norm_pre, norm_eps, norm_mode);
                return;
            default:
                gdn_f4_shared_sel<4, 8, false>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info,
                                                  head_dim, n_k_heads, n_heads, conv_dim, scale, n_rows, row0, tpb_arg,
                                                  nreal_arg, snap, nullptr, nullptr, qk_norm_pre, norm_eps, norm_mode);
                return;
            }
        }
    }
    // Chunked prefill (n_real > 1): the shared-SLM float4 recurrence uses the
    // same q/k staging as the decode path.  The work-group's WPW warps all own
    // column groups of one head (cg % WPW == 0), so the 256 floats of that
    // head's q/k are loaded once per token instead of by every column group,
    // and the beta/alpha coefficients are read from the conv kernel's
    // precomputed planes when available.  The row kernel below is replaced for
    // high-EU cards (A770: 512 warps for n_heads*head_dim/8 = 512 EU is one
    // warp/EU; this form has n_heads*head_dim/C warps and full occupancy).
    const bool pf_shared_env =
            si::dev::profile_flag(q, "PF_GDN_PF_SHARED", dp.decode.gdn_pf_shared != 0);
    if (pf_shared_env && !f4 && n_real >= cols_min && head_dim == 128) {
        if (!qk_norm_pre) {
            if (si::env::i32("PF_GDN_DPAS", 1) != 0 && gdn_dpas_ws != nullptr && pre_bt && pre_g
                && n_heads == 2 * n_k_heads && n_rows == 1 && row0 == 0 && n_slots > 0 && info != nullptr) {
                gdn_dpas_prefill_launch(q, conv_out, pre_bt, pre_g, state, attn_out, info, head_dim, n_k_heads,
                                        n_heads, conv_dim, scale, n_real, gdn_dpas_ws, snap);
                return;
            }
            // PF_GDN_PF_L16=0 restores the old shared-SLM float4 path below
            // (91 ms GDN core vs 76.8 baseline before this round).
            const bool l16_on = si::env::i32("PF_GDN_PF_L16", 1) != 0;
            if (l16_on) {
                // WPW (warps per work-group) and TB (tokens per SLM block) for
                // the l16 recurrence.  A770 measured: WPW=32 (1024 threads,
                // 2 WGs/head) beats 16 by 3-6% and 8 by ~15%; with WPW=32,
                // TB=32 beats TB=8 by 13.5% and TB=16 by 6% (fewer barriers /
                // staging passes; 40 KiB SLM/WG stays inside the 64 KiB WG
                // limit and two WGs/Xe core).  PF_GDN_PF_WPW / PF_GDN_PF_TB
                // pin the widths for A/B; an explicit PF_GDN_WG still pins
                // WPW when PF_GDN_PF_WPW is unset.
                const int pf_wpw_env = si::env::i32("PF_GDN_PF_WPW", 0);
                int pfp = pf_wpw_env;
                if (pfp != 8 && pfp != 16 && pfp != 32) {
                    if (wpw_env) {
                        pfp = wpw;
                    } else {
                        pfp = dp.hw.max_work_group_size >= 1024 ? 32
                              : (dp.hw.max_work_group_size >= 512 ? 16 : 8);
                    }
                }
                if (pfp * 32 > dp.hw.max_work_group_size) {
                    pfp = dp.hw.max_work_group_size >= 512 ? 16 : 8;
                }
                if (pfp * 32 > dp.hw.max_work_group_size) {
                    pfp = 8;
                }
                const int pf_tb_env = si::env::i32("PF_GDN_PF_TB", 0);
                const bool stage = si::env::i32("PF_GDN_PF_STAGE", 1) != 0;
                const bool pc_on_t = snap.base != nullptr;
                const bool has_pre = pre_bt && pre_g;
                int tb = 8;
                if (pfp == 32) {
                    tb = (pf_tb_env == 8 || pf_tb_env == 16 || pf_tb_env == 32) ? pf_tb_env : 32;
                    if (!has_pre || !stage) {
                        tb = 32; // only the TB=32 stage-off / no-precomp arms are instantiated
                    }
                    const size_t slm_bytes = (size_t)tb * (2 * 128 + 2 * pfp + 2) * sizeof(float);
                    if (slm_bytes > (size_t)dp.hw.local_mem_size) {
                        tb = 8;
                    }
                }
#define SI_GDN_PF_CALL(WPW_, PRE_, STAGE_, PC_, TB_)                                                                   \
    gdn_pf_l16_kernel<WPW_, PRE_, STAGE_, PC_, TB_>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info,   \
                                                    head_dim, n_k_heads, n_heads, conv_dim, scale, n_rows, row0,       \
                                                    tpb_arg, nreal_arg, snap, pre_bt, pre_g)
#define SI_GDN_PF_PC(WPW_, PRE_, STAGE_, TB_)                                                                          \
    do {                                                                                                               \
        if (pc_on_t) {                                                                                                 \
            SI_GDN_PF_CALL(WPW_, PRE_, STAGE_, true, TB_);                                                             \
        } else {                                                                                                       \
            SI_GDN_PF_CALL(WPW_, PRE_, STAGE_, false, TB_);                                                            \
        }                                                                                                              \
    } while (0)
                if (pfp == 32) {
                    if (!has_pre) {
                        SI_GDN_PF_PC(32, false, true, 32);
                    } else if (!stage) {
                        SI_GDN_PF_PC(32, true, false, 32);
                    } else if (tb == 32) {
                        SI_GDN_PF_PC(32, true, true, 32);
                    } else if (tb == 16) {
                        SI_GDN_PF_PC(32, true, true, 16);
                    } else {
                        SI_GDN_PF_PC(32, true, true, 8);
                    }
                } else if (pfp == 16) {
                    if (!has_pre) {
                        SI_GDN_PF_PC(16, false, true, 8);
                    } else if (stage) {
                        SI_GDN_PF_PC(16, true, true, 8);
                    } else {
                        SI_GDN_PF_PC(16, true, false, 8);
                    }
                } else {
                    if (!has_pre) {
                        SI_GDN_PF_PC(8, false, true, 8);
                    } else if (stage) {
                        SI_GDN_PF_PC(8, true, true, 8);
                    } else {
                        SI_GDN_PF_PC(8, true, false, 8);
                    }
                }
#undef SI_GDN_PF_PC
#undef SI_GDN_PF_CALL
                return;
            }
        }
        if (wpw == 8) {
            // qk_norm_pre (and the PF_GDN_PF_L16=0 fallback) keeps the
            // shared-SLM float4 kernel with its own norm/projection shapes.
            const int cc = (c == 1) ? 1 : (c == 2 ? 2 : 4);
            const int cg = head_dim / cc;
            if (cg >= wpw && cg % wpw == 0) {
                const bool norm_spec = si::dev::profile_flag(q, "PF_GDN_NORM_SPEC", dp.decode.gdn_norm_spec != 0);
                const int norm_mode = !norm_spec ? 2 : (qk_norm_pre ? 1 : 0);
                if (pre_bt && pre_g) {
                    switch (cc) {
                    case 1:
                        gdn_f4_shared_sel<1, 8, true>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info,
                                                      head_dim, n_k_heads, n_heads, conv_dim, scale, n_rows, row0,
                                                      tpb_arg, nreal_arg, snap, pre_bt, pre_g, qk_norm_pre, norm_eps,
                                                      norm_mode);
                        return;
                    case 2:
                        gdn_f4_shared_sel<2, 8, true>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info,
                                                      head_dim, n_k_heads, n_heads, conv_dim, scale, n_rows, row0,
                                                      tpb_arg, nreal_arg, snap, pre_bt, pre_g, qk_norm_pre, norm_eps,
                                                      norm_mode);
                        return;
                    default:
                        gdn_f4_shared_sel<4, 8, true>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info,
                                                      head_dim, n_k_heads, n_heads, conv_dim, scale, n_rows, row0,
                                                      tpb_arg, nreal_arg, snap, pre_bt, pre_g, qk_norm_pre, norm_eps,
                                                      norm_mode);
                        return;
                    }
                }
                switch (cc) {
                case 1:
                    gdn_f4_shared_sel<1, 8, false>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info,
                                                   head_dim, n_k_heads, n_heads, conv_dim, scale, n_rows, row0, tpb_arg,
                                                   nreal_arg, snap, nullptr, nullptr, qk_norm_pre, norm_eps, norm_mode);
                    return;
                case 2:
                    gdn_f4_shared_sel<2, 8, false>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info,
                                                   head_dim, n_k_heads, n_heads, conv_dim, scale, n_rows, row0, tpb_arg,
                                                   nreal_arg, snap, nullptr, nullptr, qk_norm_pre, norm_eps, norm_mode);
                    return;
                default:
                    gdn_f4_shared_sel<4, 8, false>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info,
                                                   head_dim, n_k_heads, n_heads, conv_dim, scale, n_rows, row0, tpb_arg,
                                                   nreal_arg, snap, nullptr, nullptr, qk_norm_pre, norm_eps, norm_mode);
                    return;
                }
            }
        }
    }
    static const bool rowk_env = si::env::i32("PF_GDN_ROWK", 1) != 0;
    if (rowk_env && !f4 && head_dim == 128 && n_real >= 8 && wpw == 8) {
        gdn_row_kernel<8>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info, head_dim, n_k_heads,
                          n_heads, conv_dim, scale, n_rows, row0, tpb_arg, nreal_arg, snap, qk_norm_pre, norm_eps);
        return;
    }
    if (f4 && head_dim % 4 == 0) {
        // Column batching only has C = 1/2/4 instantiations (a wider request
        // runs the 4-column form: the kernel derives its grid from its own C,
        // so this is a valid mapping, just not a wider one).
        const int cc = (c == 1) ? 1 : (c == 2 ? 2 : 4);
        // WPW (warps per work-group) changes only the launch shape, never the
        // arithmetic, so it is a pure occupancy knob.  Measured on the Xe2
        // part: 4 and 8 are equal within noise, 16 costs ~2% (fewer groups to
        // schedule); the profile default is 8.
        switch (wpw * 10 + cc) {
        case 21:
            gdn_f4_kernel<1, 2>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info, head_dim, n_k_heads, n_heads,
                                conv_dim, scale, n_rows, row0, tpb_arg, nreal_arg, snap, qk_norm_pre, norm_eps);
            return;
        case 22:
            gdn_f4_kernel<2, 2>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info, head_dim, n_k_heads, n_heads,
                                conv_dim, scale, n_rows, row0, tpb_arg, nreal_arg, snap, qk_norm_pre, norm_eps);
            return;
        case 24:
            gdn_f4_kernel<4, 2>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info, head_dim, n_k_heads, n_heads,
                                conv_dim, scale, n_rows, row0, tpb_arg, nreal_arg, snap, qk_norm_pre, norm_eps);
            return;
        case 41:
            gdn_f4_kernel<1, 4>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info, head_dim, n_k_heads, n_heads,
                                conv_dim, scale, n_rows, row0, tpb_arg, nreal_arg, snap, qk_norm_pre, norm_eps);
            return;
        case 42:
            gdn_f4_kernel<2, 4>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info, head_dim, n_k_heads, n_heads,
                                conv_dim, scale, n_rows, row0, tpb_arg, nreal_arg, snap, qk_norm_pre, norm_eps);
            return;
        case 44:
            gdn_f4_kernel<4, 4>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info, head_dim, n_k_heads, n_heads,
                                conv_dim, scale, n_rows, row0, tpb_arg, nreal_arg, snap, qk_norm_pre, norm_eps);
            return;
        case 81:
            gdn_f4_kernel<1, 8>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info, head_dim, n_k_heads, n_heads,
                                conv_dim, scale, n_rows, row0, tpb_arg, nreal_arg, snap, qk_norm_pre, norm_eps);
            return;
        case 82:
            gdn_f4_kernel<2, 8>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info, head_dim, n_k_heads, n_heads,
                                conv_dim, scale, n_rows, row0, tpb_arg, nreal_arg, snap, qk_norm_pre, norm_eps);
            return;
        case 84:
            gdn_f4_kernel<4, 8>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info, head_dim, n_k_heads, n_heads,
                                conv_dim, scale, n_rows, row0, tpb_arg, nreal_arg, snap, qk_norm_pre, norm_eps);
            return;
        case 161:
            gdn_f4_kernel<1, 16>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info, head_dim, n_k_heads, n_heads,
                                 conv_dim, scale, n_rows, row0, tpb_arg, nreal_arg, snap, qk_norm_pre, norm_eps);
            return;
        case 162:
            gdn_f4_kernel<2, 16>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info, head_dim, n_k_heads, n_heads,
                                 conv_dim, scale, n_rows, row0, tpb_arg, nreal_arg, snap, qk_norm_pre, norm_eps);
            return;
        case 164:
            gdn_f4_kernel<4, 16>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info, head_dim, n_k_heads, n_heads,
                                 conv_dim, scale, n_rows, row0, tpb_arg, nreal_arg, snap, qk_norm_pre, norm_eps);
            return;
        default:
            gdn_f4_kernel<1, 8>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info, head_dim, n_k_heads, n_heads,
                                conv_dim, scale, n_rows, row0, tpb_arg, nreal_arg, snap, qk_norm_pre, norm_eps);
            return;
        }
    }
    if (wpw == 1) {
        switch (c) {
        case 1:
            gdn_kernel<1, 1>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info, head_dim, n_k_heads, n_heads,
                             conv_dim, scale, n_rows, row0, tpb_arg, nreal_arg, snap, qk_norm_pre, norm_eps);
            break;
        default:
            gdn_kernel<2, 1>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info, head_dim, n_k_heads, n_heads,
                             conv_dim, scale, n_rows, row0, tpb_arg, nreal_arg, snap, qk_norm_pre, norm_eps);
            break;
        }
        return;
    }
    if (wpw == 2) {
        switch (c) {
        case 1:
            gdn_kernel<1, 2>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info, head_dim, n_k_heads, n_heads,
                             conv_dim, scale, n_rows, row0, tpb_arg, nreal_arg, snap, qk_norm_pre, norm_eps);
            break;
        default:
            gdn_kernel<2, 2>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info, head_dim, n_k_heads, n_heads,
                             conv_dim, scale, n_rows, row0, tpb_arg, nreal_arg, snap, qk_norm_pre, norm_eps);
            break;
        }
        return;
    }
    if (wpw == 4) {
        switch (c) {
        case 2:
            gdn_kernel<2, 4>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info, head_dim, n_k_heads, n_heads,
                             conv_dim, scale, n_rows, row0, tpb_arg, nreal_arg, snap, qk_norm_pre, norm_eps);
            break;
        case 4:
            gdn_kernel<4, 4>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info, head_dim, n_k_heads, n_heads,
                             conv_dim, scale, n_rows, row0, tpb_arg, nreal_arg, snap, qk_norm_pre, norm_eps);
            break;
        default:
            gdn_kernel<1, 4>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info, head_dim, n_k_heads, n_heads,
                             conv_dim, scale, n_rows, row0, tpb_arg, nreal_arg, snap, qk_norm_pre, norm_eps);
            break;
        }
        return;
    }
    if (wpw == 16) {
        switch (c) {
        case 1:
            gdn_kernel<1, 16>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info, head_dim, n_k_heads, n_heads,
                              conv_dim, scale, n_rows, row0, tpb_arg, nreal_arg, snap, qk_norm_pre, norm_eps);
            break;
        case 4:
            gdn_kernel<4, 16>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info, head_dim, n_k_heads, n_heads,
                              conv_dim, scale, n_rows, row0, tpb_arg, nreal_arg, snap, qk_norm_pre, norm_eps);
            break;
        case 8:
            gdn_kernel<8, 16>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info, head_dim, n_k_heads, n_heads,
                              conv_dim, scale, n_rows, row0, tpb_arg, nreal_arg, snap, qk_norm_pre, norm_eps);
            break;
        default:
            gdn_kernel<2, 16>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info, head_dim, n_k_heads, n_heads,
                              conv_dim, scale, n_rows, row0, tpb_arg, nreal_arg, snap, qk_norm_pre, norm_eps);
            break;
        }
        return;
    }
    switch (c) {
    case 1:
        gdn_kernel<1>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info, head_dim, n_k_heads, n_heads, conv_dim,
                      scale, n_rows, row0, tpb_arg, nreal_arg, snap, qk_norm_pre, norm_eps);
        break;
    case 4:
        gdn_kernel<4>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info, head_dim, n_k_heads, n_heads, conv_dim,
                      scale, n_rows, row0, tpb_arg, nreal_arg, snap, qk_norm_pre, norm_eps);
        break;
    case 8:
        gdn_kernel<8>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info, head_dim, n_k_heads, n_heads, conv_dim,
                      scale, n_rows, row0, tpb_arg, nreal_arg, snap, qk_norm_pre, norm_eps);
        break;
    default:
        gdn_kernel<2>(q, conv_out, alpha, dt_bias, ssm_a, beta, state, attn_out, info, head_dim, n_k_heads, n_heads, conv_dim,
                      scale, n_rows, row0, tpb_arg, nreal_arg, snap, qk_norm_pre, norm_eps);
        break;
    }
}

} // namespace si
