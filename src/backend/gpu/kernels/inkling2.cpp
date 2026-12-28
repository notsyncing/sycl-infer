// Inkling-2-Mini device kernels.
//
// These are the pieces the generic kernel library does not have: an NVFP4
// (ggml type 40) GEMV with the per-expert F32 level, the sigmoid router with a
// selection bias, SiTU, the relative-attention Q/K/R clipping and V norm, the
// stateful causal short convolution, relative-bias + sink attention, the
// attention-residual depth mix, and the cross-pass controller gate.
#include "kernels.h"
#include "kernel_utils.h"
#include "inkling2_ue4m3.h"
#include "quant.h"
#include "common/env.h"

#include <cmath>

namespace si {

constexpr int kRouterMaxExp = 256;

using namespace sycl;
using namespace si::kd;

namespace {


inline float ink_nvfp4_code(uint8_t c) {
    static const float k[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    return (c & 8) ? -k[c & 7] : k[c & 7];
}

inline float ink_ue4m3(uint8_t u) {
    return kInkUe4m3Lut[u];
}

// Work-group reduction that returns the sum to every lane.
template <typename G> inline float ink_sum(G g, float v) {
    return reduce_over_group(g, v, plus<>());
}

} // namespace

// ---------------------------------------------------------------------------
// NVFP4 expert GEMV.  One 32-lane sub-group owns one output row and loops the
// tokens, so a weight block is read once per prompt chunk.  The block layout is
// the ggml type-40 one: four UE4M3 sub-block scales followed by 32 bytes whose
// low/high nibbles are elements (s*16+j) and (s*16+j+8).  The per-expert F32
// third level rides in seg.alpha.

// Q8_0 GEMV for the 1152-wide down projections of the last four layers (their
// rows are not a multiple of the generic 256-value superblock).  Lane l owns
// value l of every 32-value block.
void ink_q8_0_gemv_launch(sycl::queue & q, const ink_nvfp4_seg * segs, int n_segs, int K, int N, int n_tok,
                          int x_stride, int out_stride) {
    const int total_rows = n_segs * N;
    const int rows_per_wg = 4;
    const size_t n_wg = (size_t)((total_rows + rows_per_wg - 1) / rows_per_wg);
    q.parallel_for(nd_range<1>(n_wg * 128, 128), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int tid = (int)it.get_local_id(0);
        const int sg = tid / 32;
        const int lane = tid % 32;
        const int row = (int)it.get_group(0) * rows_per_wg + sg;
        if (row >= total_rows) {
            return;
        }
        int si = 0;
        int r = row;
        while (si + 1 < n_segs && r >= N) {
            r -= N;
            si++;
        }
        const ink_nvfp4_seg s = segs[si];
        const uint8_t * w = (const uint8_t *)s.w + (size_t)r * (size_t)(K / 32) * 34;
        float acc[kMaxT];
#pragma unroll
        for (int t = 0; t < kMaxT; t++) {
            acc[t] = 0.f;
        }
        for (int b = 0; b < K / 32; b++) {
            const uint8_t * blk = w + (size_t)b * 34;
            const uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            const float d = ggml_half_to_float(dh);
            const int8_t qv = (int8_t)blk[2 + lane];
            const float wv = d * (float)qv;
            const int idx = b * 32 + lane;
            for (int t = 0; t < n_tok; t++) {
                acc[t] += wv * s.x[(size_t)t * x_stride + idx];
            }
        }
        auto g = it.get_sub_group();
        for (int t = 0; t < n_tok; t++) {
            const float v = ink_sum(g, acc[t]);
            if (lane == 0) {
                s.out[(size_t)t * out_stride + r] = s.alpha * v;
            }
        }
    });
}


// Plain F32 GEMV for K not a multiple of 256 (the loop controllers' 64-wide
// gain/forget projections).  One 32-lane group per output row.
void ink_f32_gemv_launch(sycl::queue & q, const float * w, const float * x, float * out, int K, int N, int n_tok,
                         int x_stride, int out_stride) {
    q.parallel_for(nd_range<1>((size_t)N * 32, 32), [=](nd_item<1> it) {
        const int row = (int)it.get_group(0);
        const int lane = (int)it.get_local_id(0);
        const float * wr = w + (size_t)row * K;
        for (int t = 0; t < n_tok; t++) {
            const float * xr = x + (size_t)t * x_stride;
            float a = 0.f;
            for (int k = lane; k < K; k += 32) {
                a += wr[k] * xr[k];
            }
            a = ink_sum(it.get_group(), a);
            if (lane == 0) {
                out[(size_t)t * out_stride + row] = a;
            }
        }
    });
}


// Device-id NVFP4 expert GEMV: one launch covers all routed experts, reading the
// router's ids/wts on the device (no per-layer host round trip).  `wmul` folds
// the routing weight into the down projection's per-expert F32 level.
void ink_nvfp4_moe_launch(sycl::queue & q, const void * base, size_t plane_bytes, const int32_t * ids,
                          const float * scales, const float * wmul, const float * x, float * out, int K, int N,
                          int topk, int x_stride, int out_stride) {
    const int total_rows = topk * N;
    q.parallel_for(nd_range<1>((size_t)total_rows * 32, 32), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int row = (int)it.get_group(0);
        const int lane = (int)it.get_local_id(0);
        const int j = row / N;
        const int r = row % N;
        const int id = ids[j];
        const float alpha = (scales ? scales[id] : 1.f) * (wmul ? wmul[j] : 1.f);
        const uint8_t * w = (const uint8_t *)base + (size_t)id * plane_bytes + (size_t)r * (size_t)(K / 64) * 36;
        const int sblk = lane / 8;
        const int jj = lane % 8;
        const float * xj = x + (size_t)j * x_stride;
        float acc = 0.f;
        for (int b = 0; b < K / 64; b++) {
            const uint8_t * blk = w + (size_t)b * 36;
            const float d = ink_ue4m3(blk[sblk]);
            const uint8_t qs = blk[4 + sblk * 8 + jj];
            const int i0 = b * 64 + sblk * 16 + jj;
            acc += d * ink_nvfp4_code(qs & 0xF) * xj[i0];
            acc += d * ink_nvfp4_code(qs >> 4) * xj[i0 + 8];
        }
        acc = ink_sum(it.get_sub_group(), acc);
        if (lane == 0) {
            out[(size_t)j * out_stride + r] = alpha * acc;
        }
    });
}

// SiTU for every routed expert in one launch.
void ink_situ_batch_launch(sycl::queue & q, const float * gu, float * h, int n, int ff, float beta, float lb,
                           const float * slot_scale) {
    q.parallel_for(range<1>((size_t)n * ff), [=](id<1> i) {
        const int e = (int)i / ff;
        const int j = (int)i % ff;
        const float sc = slot_scale ? slot_scale[e] : 1.f;
        const float g = sc * gu[(size_t)e * 2 * ff + j];
        const float u = sc * gu[(size_t)e * 2 * ff + ff + j];
        const float a = beta * sycl::tanh(g / beta) * (1.f / (1.f + sycl::exp(-g)));
        const float b = lb > 0.f ? lb * sycl::tanh(u / lb) : u;
        h[(size_t)e * ff + j] = a * b;
    });
}

// Per-slot gate/up and down multipliers from the per-expert F32 levels: the u4
// store is packed from the raw plane without the expert scale, so it is applied
// here (and the down level also carries the router weight).

// Sum the per-expert down projections in one launch.
void ink_reduce_topk_launch(sycl::queue & q, const float * down, float * acc, int topk, int n) {
    q.parallel_for(range<1>((size_t)n), [=](sycl::id<1> i) {
        float s = 0.f;
        for (int j = 0; j < topk; j++) {
            s += down[(size_t)j * n + i];
        }
        acc[i] = s;
    });
}

// ---------------------------------------------------------------------------
// Sigmoid router with the selection bias, then top-k, normalisation and the
// expert weight scale.  Selection uses sigmoid(logit)+bias; the returned weight
// uses the unbiased sigmoid of the selected experts.
void ink_router_launch(sycl::queue & q, const float * logits, const float * bias, int32_t * ids, float * wts,
                       int n_tok, int n_exp, int topk, float scale, float eps) {
    q.parallel_for(range<1>((size_t)n_tok), [=](id<1> i) {
        const int t = (int)i;
        const float * lg = logits + (size_t)t * n_exp;
        float probs[kRouterMaxExp];
        // n_exp is 128 for this model; keep a bounded local buffer.
        const int ne = n_exp < kRouterMaxExp ? n_exp : kRouterMaxExp;
        for (int e = 0; e < ne; e++) {
            probs[e] = 1.f / (1.f + sycl::exp(-lg[e]));
        }
        // The "already selected" test was a scan over the k slots already
        // chosen, so the selection loop was O(topk^2 * n_exp) per token.  A
        // bitmask (ne <= 256 fits in eight 32-bit words) makes it O(1).
        uint32_t used[kRouterMaxExp / 32];
        for (int w = 0; w < kRouterMaxExp / 32; w++) {
            used[w] = 0;
        }
        for (int k = 0; k < topk; k++) {
            int best = -1;
            float bestv = -1e30f;
            for (int e = 0; e < ne; e++) {
                if (used[e >> 5] & (1u << (e & 31))) {
                    continue;
                }
                const float v = probs[e] + (bias ? bias[e] : 0.f);
                if (v > bestv) {
                    bestv = v;
                    best = e;
                }
            }
            ids[(size_t)t * topk + k] = best;
            used[best >> 5] |= 1u << (best & 31);
        }
        float sum = eps;
        for (int k = 0; k < topk; k++) {
            sum += probs[ids[(size_t)t * topk + k]];
        }
        const float ws = scale / sum;
        for (int k = 0; k < topk; k++) {
            wts[(size_t)t * topk + k] = probs[ids[(size_t)t * topk + k]] * ws;
        }
    });
}

// situ(g,u) = beta*tanh(g/beta)*sigmoid(g) * lb*tanh(u/lb)

// Q/K/R clip + tau, and the V RMS norm.  One 32-lane group per head.
void ink_clip_launch(sycl::queue & q, float * qbuf, float * kbuf, float * rbuf, float * vbuf, const float * qclip,
                     const float * relclip, const float * tau, int n_tok, int n_head, int n_kv, int hd, int n_rel,
                     float qk_clip, float rel_clip, float veps) {
    const int per_tok = n_head + n_kv + n_head + n_kv;
    q.parallel_for(nd_range<1>((size_t)n_tok * per_tok * 32, 32), [=](nd_item<1> it) {
        const int wg = (int)it.get_group(0);
        const int t = wg / per_tok;
        int which = wg % per_tok;
        const int lane = (int)it.get_local_id(0);
        const bool is_q = which < n_head;
        const bool is_k = !is_q && which < n_head + n_kv;
        const bool is_r = !is_q && !is_k && which < 2 * n_head + n_kv;
        const int head = is_q ? which : is_k ? which - n_head : is_r ? which - n_head - n_kv : which - 2 * n_head - n_kv;
        auto g = it.get_group();
        if (is_q) {
            float * p = qbuf + (size_t)t * n_head * hd + (size_t)head * hd;
            float sq = 0.f;
            float vals[4];
            for (int i = 0; i < 4; i++) {
                const int d = lane + i * 32;
                const float v = p[d] * qclip[d + (size_t)head * hd];
                vals[i] = v;
                sq += v * v;
            }
            sq = ink_sum(g, sq);
            const float n = sycl::sqrt(sq);
            const float f = (qk_clip / (n > qk_clip ? n : qk_clip)) * tau[t];
            for (int i = 0; i < 4; i++) {
                p[lane + i * 32] = vals[i] * f;
            }
        } else if (is_k) {
            float * p = kbuf + (size_t)t * n_kv * hd + (size_t)head * hd;
            float sq = 0.f;
            float vals[4];
            for (int i = 0; i < 4; i++) {
                const int d = lane + i * 32;
                vals[i] = p[d];
                sq += vals[i] * vals[i];
            }
            sq = ink_sum(g, sq);
            const float n = sycl::sqrt(sq);
            const float f = qk_clip / (n > qk_clip ? n : qk_clip);
            for (int i = 0; i < 4; i++) {
                p[lane + i * 32] = vals[i] * f;
            }
        } else if (is_r) {
            float * p = rbuf + (size_t)t * n_head * n_rel + (size_t)head * n_rel;
            float v = 0.f;
            if (lane < n_rel) {
                v = p[lane] * relclip[lane + (size_t)head * n_rel];
            }
            const float sq = ink_sum(g, v * v);
            const float n = sycl::sqrt(sq);
            const float f = (rel_clip / (n > rel_clip ? n : rel_clip)) * tau[t];
            if (lane < n_rel) {
                p[lane] = v * f;
            }
        } else {
            float * p = vbuf + (size_t)t * n_kv * hd + (size_t)head * hd;
            float sq = 0.f;
            for (int i = 0; i < 4; i++) {
                const float v = p[lane + i * 32];
                sq += v * v;
            }
            sq = ink_sum(g, sq);
            const float f = 1.f / sycl::sqrt(sq / (float)hd + veps);
            for (int i = 0; i < 4; i++) {
                p[lane + i * 32] *= f;
            }
        }
    });
}

// Stateful causal short convolution.  `state` points at this convolution's
// channel slice inside the per-visit history (stride conv_ch between the k-1
// history rows).  `dynamic` holds [t][k*n_heads] input-dependent taps.
void ink_conv_launch(sycl::queue & q, const float * x, const float * w, const float * dynamic, float * state,
                     float * out, int n_tok, int C, int conv_ch, int k, int n_valid) {
    const size_t nwg = ((size_t)C + 255) / 256;
    q.parallel_for(nd_range<1>(nwg * 256, 256), [=](nd_item<1> it) {
        const int c = (int)it.get_global_id(0);
        if (c >= C) {
            return;
        }
        const int n_heads = C / 128; // kv head width is 128; only used for K/V
        const int per_head = n_heads > 0 ? C / n_heads : C;
        for (int t = 0; t < n_tok; t++) {
            float xw[64];
            for (int lag = 0; lag < k; lag++) {
                xw[lag] = lag < k - 1 ? state[(size_t)lag * conv_ch + c] : x[(size_t)t * C + c];
            }
            float s = 0.f;
            for (int lag = 0; lag < k; lag++) {
                s += xw[lag] * w[(size_t)c * k + lag];
            }
            if (dynamic) {
                const int hh = per_head > 0 ? c / per_head : 0;
                for (int lag = 0; lag < k; lag++) {
                    s += xw[k - 1 - lag] * dynamic[(size_t)t * k * n_heads + (size_t)hh * k + lag];
                }
            }
            const float inv = 1.f / sycl::sqrt((float)((dynamic ? 2 : 1) * k + 1));
            out[(size_t)t * C + c] = (x[(size_t)t * C + c] + s) * inv;
            if (t < n_valid) {
                for (int lag = 0; lag < k - 1; lag++) {
                    state[(size_t)lag * conv_ch + c] = xw[lag + 1];
                }
            }
        }
    });
}

void ink_kv_store_launch(sycl::queue & q, const float * k, const float * v, sycl::half * ks, sycl::half * vs, int cap,
                         int pos0, int n_tok, int kv_dim, int n_valid) {
    const size_t total = (size_t)n_tok * kv_dim;
    q.parallel_for(nd_range<1>(((total + 255) / 256) * 256, 256), [=](nd_item<1> it) {
        const size_t idx = it.get_global_id(0);
        if (idx >= total) {
            return;
        }
        const int t = (int)(idx / kv_dim);
        const int d = (int)(idx % kv_dim);
        if (t >= n_valid) {
            return;
        }
        const int cell = (pos0 + t) % cap;
        ks[(size_t)cell * kv_dim + d] = sycl::half(k[(size_t)t * kv_dim + d]);
        vs[(size_t)cell * kv_dim + d] = sycl::half(v[(size_t)t * kv_dim + d]);
    });
}

// Batched decode KV store: n_rows independent sequences, one token each.  Row r
// writes its token at cell row_pos[r]%cap of the ring slice at
// row_slot[r]*kv_stride (elements) inside the whole multi-slot ring.  This is
// the per-row analogue of ink_kv_store_launch, which assumes one linear run.
void ink_kv_store_batch_launch(sycl::queue & q, const float * k, const float * v, sycl::half * ks, sycl::half * vs,
                               int cap, const int32_t * row_pos, const int32_t * row_slot, int64_t kv_stride,
                               int n_rows, int kv_dim) {
    const size_t total = (size_t)n_rows * kv_dim;
    q.parallel_for(nd_range<1>(((total + 255) / 256) * 256, 256), [=](nd_item<1> it) {
        const size_t idx = it.get_global_id(0);
        if (idx >= total) {
            return;
        }
        const int r = (int)(idx / kv_dim);
        const int d = (int)(idx % kv_dim);
        const int cell = ((row_pos[r] % cap) + cap) % cap;
        const size_t base = (size_t)row_slot[r] * (size_t)kv_stride + (size_t)cell * kv_dim + d;
        ks[base] = sycl::half(k[(size_t)r * kv_dim + d]);
        vs[base] = sycl::half(v[(size_t)r * kv_dim + d]);
    });
}

// Relative-position bias + per-query/head sink attention over the visit's KV
// ring.  One 32-lane group per (token, query head); lane l owns dims l, l+32,
// l+64, l+96.  The sink is a zero-valued key whose logit is 0 after the table
// subtraction, hence l=1, m=0 initially.
void ink_attn_launch(sycl::queue & q, const float * qbuf, const sycl::half * ks, const sycl::half * vs, const float * rbuf,
                     const float * rel_bias, const float * sinks, float * out, int n_tok, int n_head, int n_kv,
                     int hd, int n_rel, int extent, int window, int full, int cap, int pos0) {
    const int ratio = n_head / n_kv;
    q.parallel_for(nd_range<1>((size_t)n_tok * n_head * 32, 32), [=](nd_item<1> it) {
        const int wg = (int)it.get_group(0);
        const int t = wg / n_head;
        const int h = wg % n_head;
        const int lane = (int)it.get_local_id(0);
        const int pos = pos0 + t;
        const int start = full ? 0 : (pos - window + 1 > 0 ? pos - window + 1 : 0);
        const int kvh = h / ratio;
        const float * qp = qbuf + (size_t)t * n_head * hd + (size_t)h * hd;
        const float * rp = rbuf + (size_t)t * n_head * n_rel + (size_t)h * n_rel;
        const float sink = sinks[(size_t)t * n_head + h];
        float qv[4];
        for (int i = 0; i < 4; i++) {
            qv[i] = qp[lane + i * 32];
        }
        float m = 0.f;
        float l = 1.f;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        auto g = it.get_group();
        const float scale = 1.f / sycl::sqrt((float)hd);
        for (int p = start; p <= pos; p++) {
            const int cell = full ? p : p % cap;
            const sycl::half * kp = ks + (size_t)cell * n_kv * hd + (size_t)kvh * hd;
            float dot = 0.f;
            for (int i = 0; i < 4; i++) {
                dot += qv[i] * (float)kp[lane + i * 32];
            }
            const int dist = pos - p;
            float part = dot * scale;
            if (dist < extent && lane < n_rel) {
                part += rel_bias[(size_t)dist * n_rel + lane] * rp[lane];
            }
            // One reduction carries the scaled q.k and the relative bias: the
            // old form did a second subgroup reduction per key for the bias.
            const float s = ink_sum(g, part) - sink;
            const float nm = s > m ? s : m;
            const float corr = sycl::exp(m - nm);
            const float e = sycl::exp(s - nm);
            l = l * corr + e;
            const sycl::half * vp = vs + (size_t)cell * n_kv * hd + (size_t)kvh * hd;
            for (int i = 0; i < 4; i++) {
                acc[i] = acc[i] * corr + e * (float)vp[lane + i * 32];
            }
            m = nm;
        }
        const float inv = 1.f / l;
        float * op = out + (size_t)t * n_head * hd + (size_t)h * hd;
        for (int i = 0; i < 4; i++) {
            op[lane + i * 32] = acc[i] * inv;
        }
    });
}

// Batched decode attention: n_rows independent sequences, one token each.  The
// per-row position and KV-ring slot replace the single (pos0, ring) of
// ink_attn_launch; everything else is the same 32-lane group per (row, head).
void ink_attn_batch_launch(sycl::queue & q, const float * qbuf, const sycl::half * ks, const sycl::half * vs,
                           const float * rbuf, const float * rel_bias, const float * sinks, float * out, int n_rows,
                           const int32_t * row_pos, const int32_t * row_slot, int64_t kv_stride, int n_head,
                           int n_kv, int hd, int n_rel, int extent, int window, int full, int cap) {
    const int ratio = n_head / n_kv;
    q.parallel_for(nd_range<1>((size_t)n_rows * n_head * 32, 32), [=](nd_item<1> it) {
        const int wg = (int)it.get_group(0);
        const int t = wg / n_head;
        const int h = wg % n_head;
        const int lane = (int)it.get_local_id(0);
        const int pos = row_pos[t];
        const int start = full ? 0 : (pos - window + 1 > 0 ? pos - window + 1 : 0);
        const int kvh = h / ratio;
        const sycl::half * row_ks = ks + (size_t)row_slot[t] * (size_t)kv_stride;
        const sycl::half * row_vs = vs + (size_t)row_slot[t] * (size_t)kv_stride;
        const float * qp = qbuf + (size_t)t * n_head * hd + (size_t)h * hd;
        const float * rp = rbuf + (size_t)t * n_head * n_rel + (size_t)h * n_rel;
        const float sink = sinks[(size_t)t * n_head + h];
        float qv[4];
        for (int i = 0; i < 4; i++) {
            qv[i] = qp[lane + i * 32];
        }
        float m = 0.f;
        float l = 1.f;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        auto g = it.get_group();
        const float scale = 1.f / sycl::sqrt((float)hd);
        for (int p = start; p <= pos; p++) {
            const int cell = full ? p : p % cap;
            const sycl::half * kp = row_ks + (size_t)cell * n_kv * hd + (size_t)kvh * hd;
            float dot = 0.f;
            for (int i = 0; i < 4; i++) {
                dot += qv[i] * (float)kp[lane + i * 32];
            }
            const int dist = pos - p;
            float part = dot * scale;
            if (dist < extent && lane < n_rel) {
                part += rel_bias[(size_t)dist * n_rel + lane] * rp[lane];
            }
            const float s = ink_sum(g, part) - sink;
            const float nm = s > m ? s : m;
            const float corr = sycl::exp(m - nm);
            const float e = sycl::exp(s - nm);
            l = l * corr + e;
            const sycl::half * vp = row_vs + (size_t)cell * n_kv * hd + (size_t)kvh * hd;
            for (int i = 0; i < 4; i++) {
                acc[i] = acc[i] * corr + e * (float)vp[lane + i * 32];
            }
            m = nm;
        }
        const float inv = 1.f / l;
        float * op = out + (size_t)t * n_head * hd + (size_t)h * hd;
        for (int i = 0; i < 4; i++) {
            op[lane + i * 32] = acc[i] * inv;
        }
    });
}

// Attention-residual depth mix.  blocks is [max_blocks][n_tok][embd] (push
// order); states are [norm(block_last), ..., norm(block_0), norm(cur)].
void ink_mix_launch(sycl::queue & q, const float * blocks, int n_blocks, const float * cur, const float * query,
                    float * out, int n_tok, int embd, int nq) {
    // One work-group per token, one 32-lane subgroup per depth state: the states
    // are scored in parallel instead of as S sequential group-wide reductions.
    // That barrier chain, not bandwidth, was what made this the largest single
    // cost of a prefill chunk.  Each state is read twice per token - once for
    // its norm/dot, once in the weighted sum - with the softmax weights in SLM.
    const int S = n_blocks + 1;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> sc((size_t)16 + 2 * 4 * (size_t)16, h);
        h.parallel_for(nd_range<1>((size_t)n_tok * 256, 256), [=](nd_item<1> it) {
            const int t = (int)it.get_group(0);
            const int tid = (int)it.get_local_id(0);
            const int sg = tid / 32;
            const int lane = tid % 32;
            auto sub = it.get_sub_group();
            float *sq = sc.get_multi_ptr<sycl::access::decorated::no>().get();
            float *dt = sq + 16;      // dt[qi][s], padded stride 16
            float *w = dt + 64;       // w[qi][s], padded stride 16
            for (int s = sg; s < S; s += 8) {
                const float * st = s < n_blocks ? blocks + ((size_t)(n_blocks - 1 - s) * n_tok + t) * embd
                                                : cur + (size_t)t * embd;
                float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                for (int d = lane; d < embd; d += 32) {
                    const float v = st[d];
                    a0 += v * v;
                    if (nq > 0) a1 += v * query[d];
                    if (nq > 1) a2 += v * query[embd + d];
                    if (nq > 2) a3 += v * query[2 * embd + d];
                }
                a0 = reduce_over_group(sub, a0, sycl::plus<float>());
                a1 = reduce_over_group(sub, a1, sycl::plus<float>());
                a2 = reduce_over_group(sub, a2, sycl::plus<float>());
                a3 = reduce_over_group(sub, a3, sycl::plus<float>());
                if (lane == 0) {
                    sq[s] = a0;
                    dt[s] = a1;
                    dt[16 + s] = a2;
                    dt[32 + s] = a3;
                }
            }
            sycl::group_barrier(it.get_group());
            const float rs = 1.f / sycl::sqrt((float)embd);
            for (int qi = 0; qi < nq; qi++) {
                float mx = -1e30f;
                for (int s = 0; s < S; s++) {
                    const float nf = 1.f / sycl::sqrt(sq[s] / (float)embd + 1e-6f);
                    const float v = dt[qi * 16 + s] * nf * rs;
                    mx = v > mx ? v : mx;
                }
                float sum = 0.f;
                for (int s = 0; s < S; s++) {
                    const float nf = 1.f / sycl::sqrt(sq[s] / (float)embd + 1e-6f);
                    const float e = sycl::exp(dt[qi * 16 + s] * nf * rs - mx);
                    w[qi * 16 + s] = e;
                    sum += e;
                }
                const float inv = 1.f / sum;
                for (int s = 0; s < S; s++) {
                    w[qi * 16 + s] *= inv * (1.f / sycl::sqrt(sq[s] / (float)embd + 1e-6f));
                }
            }
            sycl::group_barrier(it.get_group());
            // One pass over the depth blocks for all `nq` outputs: each state
            // element feeds every query from registers.  The per-query form read
            // every state element `nq` times (340 MB against 170 MB at nq=3,
            // S=9), and on the device stream that was the mix's whole cost.
            const int nd = nq < 4 ? nq : 4;
            for (int d = tid; d < embd; d += 256) {
                float acc[4] = {0.f, 0.f, 0.f, 0.f};
                for (int s = 0; s < S; s++) {
                    const float * st = s < n_blocks ? blocks + ((size_t)(n_blocks - 1 - s) * n_tok + t) * embd
                                                    : cur + (size_t)t * embd;
                    const float v = st[d];
                    for (int qi = 0; qi < nd; qi++) {
                        acc[qi] += w[qi * 16 + s] * v;
                    }
                }
                for (int qi = 0; qi < nd; qi++) {
                    out[((size_t)qi * n_tok + t) * embd + d] = acc[qi];
                }
            }
        });
    });
}

// gate = rmsnorm([cur ; message]) over 2*embd.
void ink_concat_norm_launch(sycl::queue & q, const float * cur, const float * msg, float * gate, int n_tok, int embd) {
    q.parallel_for(nd_range<1>((size_t)n_tok * 256, 256), [=](nd_item<1> it) {
        const int t = (int)it.get_group(0);
        const int tid = (int)it.get_local_id(0);
        const int n = 2 * embd;
        const float * c = cur + (size_t)t * embd;
        const float * m = msg + (size_t)t * embd;
        float sq = 0.f;
        for (int d = tid; d < embd; d += 256) {
            const float a = c[d];
            const float b = m[d];
            sq += a * a + b * b;
        }
        sq = ink_sum(it.get_group(), sq);
        const float f = 1.f / sycl::sqrt(sq / (float)n + 1e-6f);
        float * o = gate + (size_t)t * n;
        for (int d = tid; d < embd; d += 256) {
            o[d] = c[d] * f;
            o[embd + d] = m[d] * f;
        }
    });
}

void ink_control_apply_launch(sycl::queue & q, const float * cur, const float * msg, const float * gain,
                              const float * forget, float * out, int n_tok, int embd) {
    q.parallel_for(range<1>((size_t)n_tok * embd), [=](id<1> i) {
        const int t = (int)i / embd;
        const int d = (int)i % embd;
        const float f = sycl::tanh(forget[(size_t)t * embd + d]);
        const float g = sycl::tanh(gain[(size_t)t * embd + d]);
        out[(size_t)t * embd + d] = cur[(size_t)t * embd + d] * (1.f - f) + g * msg[(size_t)t * embd + d];
    });
}


// Fused cross-pass controller: gate = rmsnorm([cur;message]), then
// gain/forget = tanh(G g), out = cur - forget*cur + gain*message.  One
// work-group per control (the projections are 64-wide, so a launch per
// projection would cost more than the arithmetic).


// Replace the rows that carry an image embedding.  The text path has already
// applied tok_norm to every row; an image row is the projector's output and
// must not be normalised or read from tok_embd.
void ink_img_scatter_launch(sycl::queue & q, float * x, const float * img, const int32_t * img_row, int n_tok,
                            int embd) {
    q.parallel_for(range<1>((size_t)n_tok * embd), [=](id<1> i) {
        const int t = (int)i / embd;
        const int d = (int)i % embd;
        const int r = img_row[t];
        if (r >= 0) {
            x[(size_t)t * embd + d] = img[(size_t)r * embd + d];
        }
    });
}


// Convert the engine's CSR arrays into the per-slot arrays the Inkling expert
// kernels consume: pair[slot] carries the originating pair id, so the token is
// pair[slot]/topk and the routing weight is wts[pair[slot]].  `id` is the
// identity used where a kernel wants a slot-indexed weight table.
void ink_csr_prep_launch(sycl::queue & q, const int32_t * pair, const float * wts, int32_t * tok, float * w,
                         int32_t * id, int topk, int n) {
    q.parallel_for(range<1>((size_t)n), [=](sycl::id<1> i) {
        const int s = (int)i;
        const int pid = pair[s];
        tok[s] = pid / topk;
        w[s] = wts[pid];
        id[s] = s;
    });
}


// Per-pair-id scales for the pair-id-ordered u4 expert path.  `pair[p]` is the
// originating pair id; gate/up rows and the down rows are stored at that id.
void ink_csr_pair_scales_launch(sycl::queue & q, const int32_t * off, const int32_t * pair, const float * gscales,
                                const float * dscales, const float * wts, float * gpair, float * dpair, int n_expert,
                                int n_pairs) {
    q.parallel_for(range<1>((size_t)n_expert), [=](sycl::id<1> ie) {
        const int e = (int)ie;
        const float gs = gscales ? gscales[e] : 1.f;
        const float ds = dscales ? dscales[e] : 1.f;
        for (int p = off[e]; p < off[e + 1] && p < n_pairs; p++) {
            const int pid = pair[p];
            gpair[pid] = gs;
            dpair[pid] = ds * wts[pid];
        }
    });
}

void ink_reduce_pair_launch(sycl::queue & q, const float * down, const float * dpair, int topk, int n_tok, int n_embd,
                            float * acc) {
    q.parallel_for(range<1>((size_t)n_tok * (size_t)n_embd), [=](sycl::id<1> ii) {
        const size_t idx = (size_t)ii[0];
        const int t = (int)(idx / (size_t)n_embd);
        const int d = (int)(idx % (size_t)n_embd);
        float s = 0.f;
        for (int j = 0; j < topk; j++) {
            const int pid = t * topk + j;
            s += down[(size_t)pid * n_embd + d] * dpair[pid];
        }
        acc[(size_t)t * n_embd + d] = s;
    });
}


// Decode: per-pair scales straight from the router ids/wts (no CSR build).
void ink_pair_scales_launch(sycl::queue & q, const int32_t * ids, const float * gscales, const float * dscales,
                            const float * wts, float * gpair, float * dpair, int n_pairs) {
    q.parallel_for(range<1>((size_t)n_pairs), [=](sycl::id<1> ii) {
        const int p = (int)ii;
        const int e = ids[p];
        gpair[p] = gscales ? gscales[e] : 1.f;
        dpair[p] = (dscales ? dscales[e] : 1.f) * wts[p];
    });
}


// Batched cross-pass controller.  One layer's four controls share the same
// cur/msg layout, so the three projections are run as three kernels instead of
// five launches per control (the measured 33 ms/layer was launch-bound).
void ink_ctrl_batch_gate_launch(sycl::queue & q, const float * cur0, const float * cur1, const float * cur2,
                                const float * cur3, const float * msg, float * gate, int T, int E, int c0, int nc) {
    // One 32-lane subgroup per (control, token), 8 rows per work-group: the
    // 256-thread-per-row form spent its time in a group-wide barrier for a
    // 2E-element reduction and was the largest single cost of a loop pass.
    const int rows = nc * T;
    const int groups = (rows + 7) / 8;
    q.parallel_for(nd_range<1>((size_t)groups * 256, 256), [=](nd_item<1> it) {
        const int gid = (int)it.get_group(0);
        const int sg = (int)it.get_local_id(0) / 32;
        const int lane = (int)it.get_local_id(0) % 32;
        const int r = gid * 8 + sg;
        if (r >= rows) {
            return;
        }
        const int ci = r / T;
        const int t = r - ci * T;
        const int c = c0 + ci;
        const float * cu = c == 0 ? cur0 : (c == 1 ? cur1 : (c == 2 ? cur2 : cur3));
        const float * cc = cu + (size_t)t * E;
        const float * m = msg + (size_t)c * T * E + (size_t)t * E;
        float ss = 0.f;
        for (int d = lane; d < E; d += 32) {
            ss += cc[d] * cc[d] + m[d] * m[d];
        }
        const auto g = it.get_sub_group();
        ss = reduce_over_group(g, ss, sycl::plus<float>());
        const float f = 1.f / sycl::sqrt(ss / (float)(2 * E) + 1e-6f);
        float * o = gate + ((size_t)ci * T + t) * 2 * E;
        for (int d = lane; d < E; d += 32) {
            o[d] = cc[d] * f;
            o[E + d] = m[d] * f;
        }
    });
}

void ink_ctrl_batch_down_launch(sycl::queue & q, const float * gate, const float * d0, const float * d1,
                                const float * d2, const float * d3, float * g4, int T, int E, int R, int c0, int nc) {
    q.parallel_for(nd_range<1>((size_t)nc * T * R * 32, 32), [=](nd_item<1> it) {
        const int gid = (int)it.get_group(0);
        const int ci = gid / (T * R);
        const int rem = gid - ci * (T * R);
        const int t = rem / R;
        const int r = rem - t * R;
        const int c = c0 + ci;
        const float * dw = c == 0 ? d0 : (c == 1 ? d1 : (c == 2 ? d2 : d3));
        const float * gi = gate + ((size_t)ci * T + t) * 2 * E;
        const float * wr = dw + (size_t)r * 2 * E;
        const int lane = (int)it.get_local_id(0);
        float s = 0.f;
        for (int k = lane; k < 2 * E; k += 32) {
            s += wr[k] * gi[k];
        }
        s = ink_sum(it.get_group(), s);
        if (lane == 0) {
            g4[(size_t)ci * T * R + (size_t)t * R + r] = s;
        }
    });
}

void ink_ctrl_batch_apply_launch(sycl::queue & q, const float * cur0, const float * cur1, const float * cur2,
                                 const float * cur3, const float * msg, const float * g4,
                                 const float * gn0, const float * gn1, const float * gn2, const float * gn3,
                                 const float * fg0, const float * fg1, const float * fg2, const float * fg3,
                                 float * out, int T, int E, int R, int c0, int nc) {
    q.parallel_for(range<1>((size_t)nc * T * E), [=](sycl::id<1> ii) {
        const size_t idx = (size_t)ii[0];
        const int ci = (int)(idx / ((size_t)T * E));
        const int rem = (int)(idx % ((size_t)T * E));
        const int t = rem / E;
        const int d = rem % E;
        const int c = c0 + ci;
        const float * cu = c == 0 ? cur0 : (c == 1 ? cur1 : (c == 2 ? cur2 : cur3));
        const float * gw = c == 0 ? gn0 : (c == 1 ? gn1 : (c == 2 ? gn2 : gn3));
        const float * fw = c == 0 ? fg0 : (c == 1 ? fg1 : (c == 2 ? fg2 : fg3));
        const float * g = g4 + (size_t)ci * T * R + (size_t)t * R;
        const float * wg = gw + (size_t)d * R;
        const float * wf = fw + (size_t)d * R;
        float gv = 0.f, fv = 0.f;
        for (int r = 0; r < R; r++) {
            gv += wg[r] * g[r];
            fv += wf[r] * g[r];
        }
        const float f = sycl::tanh(fv);
        const float gg = sycl::tanh(gv);
        const float cv = cu[(size_t)t * E + d];
        out[((size_t)ci * T + t) * E + d] = cv * (1.f - f) + gg * msg[(size_t)c * T * E + (size_t)t * E + d];
    });
}


// Fully fused controller for one (control, token): rmsnorm([cur;msg]) -> down
// (R outputs) -> gain/forget (E each) -> apply.  One 256-thread work-group per
// control-token reuses the weight rows across the group instead of launching
// three kernels and re-reading them per element.
void ink_ctrl_fused_launch(sycl::queue & q, const float * cur0, const float * cur1, const float * cur2,
                           const float * cur3, const float * msg, const float * d0, const float * d1,
                           const float * d2, const float * d3, const float * gn0, const float * gn1,
                           const float * gn2, const float * gn3, const float * fg0, const float * fg1,
                           const float * fg2, const float * fg3, float * out, int T, int E, int R, int c0, int nc) {
    // One work-group per (control, token).  The 2E -> R down projection used to
    // give each rank one thread (64 of 256 busy), so that thread ran a 2E-long
    // FMA dependency chain; it is now split four ways across the group and the
    // four partials reduced, and the gain/forget pass is a 256-way split over
    // the output dims with the R-length dot unrolled.  The controller runs in
    // every core layer of every loop pass, so this latency is not amortized
    // away anywhere else.
    q.submit([&](handler & h) {
        local_accessor<float, 1> gate((size_t)2 * E, h);
        local_accessor<float, 1> gs((size_t)R, h);
        local_accessor<float, 1> part((size_t)4 * (size_t)R, h);
        h.parallel_for(nd_range<1>((size_t)nc * T * 256, 256), [=](nd_item<1> it) {
            const int wg = (int)it.get_group(0);
            const int ci = wg / T;
            const int t = wg - ci * T;
            const int tid = (int)it.get_local_id(0);
            const int c = c0 + ci;
            const float * cu = c == 0 ? cur0 : (c == 1 ? cur1 : (c == 2 ? cur2 : cur3));
            const float * cc = cu + (size_t)t * E;
            const float * m = msg + (size_t)c * T * E + (size_t)t * E;
            auto grp = it.get_group();
            float ss = 0.f;
            for (int d = tid; d < E; d += 256) {
                ss += cc[d] * cc[d] + m[d] * m[d];
            }
            ss = reduce_over_group(grp, ss, sycl::plus<float>());
            const float f = 1.f / sycl::sqrt(ss / (float)(2 * E) + 1e-6f);
            for (int d = tid; d < E; d += 256) {
                gate[d] = cc[d] * f;
                gate[E + d] = m[d] * f;
            }
            sycl::group_barrier(it.get_group());
            const float * dw = c == 0 ? d0 : (c == 1 ? d1 : (c == 2 ? d2 : d3));
            // down: R ranks x 4 ways each over the 2E dot.  Groups of four
            // consecutive threads share a rank, so the four partials reduce
            // through SLM; R = 64 fills 256 threads exactly.
            // R ranks, 4 ways each over the 2E dot (R = 64 fills all 256
            // threads).  An 8-way split halves the chain but needs two barrier
            // rounds and measured slower (12.03 s against 11.92 s).
            {
                const int r = tid / 4;
                const int w = tid & 3;
                const float * wr = dw + (size_t)r * 2 * E;
                float a = 0.f;
                for (int k = w; k < 2 * E; k += 4) {
                    a += wr[k] * gate[k];
                }
                part[(size_t)r * 4 + w] = a;
                sycl::group_barrier(it.get_group());
                if (w == 0) {
                    gs[r] = part[(size_t)r * 4] + part[(size_t)r * 4 + 1] + part[(size_t)r * 4 + 2] +
                            part[(size_t)r * 4 + 3];
                }
            }
            sycl::group_barrier(it.get_group());
            const float * gw = c == 0 ? gn0 : (c == 1 ? gn1 : (c == 2 ? gn2 : gn3));
            const float * fw = c == 0 ? fg0 : (c == 1 ? fg1 : (c == 2 ? fg2 : fg3));
            for (int d = tid; d < E; d += 256) {
                // Four independent dot-product chains per step: the R = 64
                // length was a single dependent FMA chain per output dim.
                float gv0 = 0.f, gv1 = 0.f, gv2 = 0.f, gv3 = 0.f;
                float fv0 = 0.f, fv1 = 0.f, fv2 = 0.f, fv3 = 0.f;
                const float * wg = gw + (size_t)d * R;
                const float * wf = fw + (size_t)d * R;
                for (int r = 0; r + 3 < R; r += 4) {
                    gv0 += wg[r] * gs[r];
                    gv1 += wg[r + 1] * gs[r + 1];
                    gv2 += wg[r + 2] * gs[r + 2];
                    gv3 += wg[r + 3] * gs[r + 3];
                    fv0 += wf[r] * gs[r];
                    fv1 += wf[r + 1] * gs[r + 1];
                    fv2 += wf[r + 2] * gs[r + 2];
                    fv3 += wf[r + 3] * gs[r + 3];
                }
                for (int r = (R & ~3); r < R; r++) {
                    gv0 += wg[r] * gs[r];
                    fv0 += wf[r] * gs[r];
                }
                const float gv = (gv0 + gv1) + (gv2 + gv3);
                const float fv = (fv0 + fv1) + (fv2 + fv3);
                const float ff = sycl::tanh(fv);
                const float gg = sycl::tanh(gv);
                out[((size_t)ci * T + t) * E + d] = cc[d] * (1.f - ff) + gg * m[d];
            }
        });
    });
}


// Depth-mix for ONE token row (the output head): the same softmax(norm(state) .
// query) weighting over the S depth blocks, for row `t` only.  The prefill mix
// runs a work-group per token over the whole chunk; the head needs the last row
// and nothing else, and doing the whole chunk there was ~4% of a 4.8k prefill.
void ink_mix_row_launch(sycl::queue & q, const float * blocks, int n_blocks, const float * cur, const float * query,
                        float * out, int t, int embd, int n_tok) {
    const int S = n_blocks + 1;
    q.submit([&](sycl::handler & h) {
        local_accessor<float, 1> sc((size_t)2 * 16, h);
        h.parallel_for(nd_range<1>(256, 256), [=](nd_item<1> it) {
            const int tid = (int)it.get_local_id(0);
            auto grp = it.get_group();
            float * sq = sc.get_multi_ptr<sycl::access::decorated::no>().get();
            float * wq = sq + 16;
            float ss = 0.f, dt = 0.f;
            for (int s = 0; s < S; s++) {
                const float * st = s < n_blocks
                                       ? blocks + ((size_t)(n_blocks - 1 - s) * n_tok + t) * embd
                                       : cur + (size_t)t * embd;
                float a0 = 0.f, a1 = 0.f;
                for (int d = tid; d < embd; d += 256) {
                    const float v = st[d];
                    a0 += v * v;
                    a1 += v * query[d];
                }
                a0 = reduce_over_group(grp, a0, sycl::plus<float>());
                a1 = reduce_over_group(grp, a1, sycl::plus<float>());
                if (tid == 0) {
                    sq[s] = a0;
                    wq[s] = a1;
                }
                sycl::group_barrier(it.get_group());
            }
            const float rs = 1.f / sycl::sqrt((float)embd);
            float mx = -1e30f;
            for (int s = 0; s < S; s++) {
                const float nf = 1.f / sycl::sqrt(sq[s] / (float)embd + 1e-6f);
                const float v = wq[s] * nf * rs;
                mx = v > mx ? v : mx;
            }
            float sum = 0.f;
            for (int s = 0; s < S; s++) {
                const float nf = 1.f / sycl::sqrt(sq[s] / (float)embd + 1e-6f);
                wq[s] = sycl::exp(wq[s] * nf * rs - mx);
                sum += wq[s];
            }
            const float inv = 1.f / sum;
            for (int s = 0; s < S; s++) {
                wq[s] *= inv * (1.f / sycl::sqrt(sq[s] / (float)embd + 1e-6f));
            }
            sycl::group_barrier(it.get_group());
            for (int d = tid; d < embd; d += 256) {
                float v = 0.f;
                for (int s = 0; s < S; s++) {
                    const float * st = s < n_blocks
                                           ? blocks + ((size_t)(n_blocks - 1 - s) * n_tok + t) * embd
                                           : cur + (size_t)t * embd;
                    v += wq[s] * st[d];
                }
                out[d] = v;
            }
        });
    });
}

// Small elementwise helper.  op: 0 copy, 1 add, 2 sigmoid_mul, 3 accumulate
// (out += a), 4 scaled copy (alpha*a), 5 a + alpha*b, 6 final-logit softcap
// (alpha*tanh(x/alpha), alpha = cap; monotonic so greedy argmax is unchanged).
void ink_ew_launch(sycl::queue & q, int op, const float * a, const float * b, float * out, int n, float alpha) {
    q.parallel_for(range<1>((size_t)n), [=](sycl::id<1> i) {
        const float x = a[i];
        const float y = b ? b[i] : 0.f;
        switch (op) {
        case 0: out[i] = x; break;
        case 1: out[i] = x + y; break;
        case 2: out[i] = x * (1.f / (1.f + sycl::exp(-y))); break;
        case 3: out[i] += x; break;
        case 4: out[i] = alpha * x; break;
        case 6: out[i] = alpha * sycl::tanh(x / alpha); break;
        default: out[i] = x + alpha * y; break;
        }
    });
}

} // namespace si
