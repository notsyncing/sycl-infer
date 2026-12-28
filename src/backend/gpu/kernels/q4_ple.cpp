// qwen4exp PLE (per-layer-embedding) device epilogue: gate + apply.
//
// Reference is the host path (cpu_q4_ple_gate / cpu_q4_ple_apply).  These move
// the same arithmetic onto the layer's device so a prefill chunk stops paying
// the ~90 ms host bubble (gate 16 + apply 47 + the b.res d2h/h2d).  The gate
// reads the activation residual (b.res) IN PLACE and the apply writes it IN
// PLACE, so neither the to_host nor the from_host copy is needed; value/key/
// gate/normed/hist stay in their existing host USM (the device reads/writes it
// over PCIe, still far faster than the host loop's ~2 GB/s).
//
// The reductions are tree reductions, so the result is NOT bit-identical to the
// host AVX sumsq (fp32 reassociation): near-tie equivalent, the same contract
// the device PLE projection already runs under.
#include "kernels.h"
#include "kernel_utils.h"
#include "common/env.h"
#include "device/device_profile.h"

namespace si {

using namespace sycl;
using namespace si::kd;

namespace {

inline float ple_sigmoid(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }
inline float ple_silu(float x) { return x / (1.0f + sycl::exp(-x)); }
inline int ple_row(const int32_t * rows, int i) { return rows ? rows[i] : i; }

// PF_Q4_PLE_FAST=0 restores the original dynamic-loop kernels below for A/B.
static bool ple_fast_on() {
    static const bool on = si::env::i32("PF_Q4_PLE_FAST", 1) != 0;
    return on;
}

// One workgroup per (token, stream): rmsnorm key and hidden, dot with
// w_key/w_query, sqrt-magnitude gate.  hidden is the residual (device); key,
// w_key, w_query and the gate output are host USM.
template <int WG>
static sycl::event ple_gate_impl(queue & q, const float * key, const float * hidden, const float * w_key,
                                 const float * w_query, float * gate, const int32_t * rows, int n_tok, int n_embd,
                                 int hc, float eps) {
    constexpr int NSG = WG / 32;
    const float inv_sqrt = 1.0f / sycl::sqrt((float)n_embd);
    return q.submit([&](handler & h) {
        local_accessor<float, 1> red((size_t)3 * NSG, h);
        h.parallel_for(nd_range<1>((size_t)n_tok * hc * WG, WG), [=](nd_item<1> it) {
            const int j = it.get_group(0);
            const int i = j / hc;
            const int s = j % hc;
            const int tid = it.get_local_id(0);
            const sub_group sg = it.get_sub_group();
            const int vr = ple_row(rows, i);
            const size_t base = (size_t)vr * hc * n_embd + (size_t)s * n_embd;
            const float * k = key + base;
            const float * qq = hidden + base;
            const float * wk = w_key + (size_t)s * n_embd;
            const float * wq = w_query + (size_t)s * n_embd;
            float sk = 0.f, sq = 0.f;
            for (int d = tid; d < n_embd; d += WG) {
                sk += k[d] * k[d];
                sq += qq[d] * qq[d];
            }
            sk = reduce_over_group(sg, sk, plus<float>());
            sq = reduce_over_group(sg, sq, plus<float>());
            const int sgl = (int)sg.get_local_linear_id();
            const int sgi = (int)sg.get_group_linear_id();
            if (sgl == 0) {
                red[sgi] = sk;
                red[NSG + sgi] = sq;
            }
            sycl::group_barrier(it.get_group());
            if (sgi == 0) {
                float vk = (sgl < NSG) ? red[sgl] : 0.f;
                float vq = (sgl < NSG) ? red[NSG + sgl] : 0.f;
                vk = reduce_over_group(sg, vk, plus<float>());
                vq = reduce_over_group(sg, vq, plus<float>());
                if (sgl == 0) {
                    red[2 * NSG] = vk;
                    red[2 * NSG + 1] = vq;
                }
            }
            sycl::group_barrier(it.get_group());
            const float ik = 1.0f / sycl::sqrt(red[2 * NSG] / n_embd + eps);
            const float iq = 1.0f / sycl::sqrt(red[2 * NSG + 1] / n_embd + eps);
            float acc = 0.f;
            for (int d = tid; d < n_embd; d += WG) {
                acc += k[d] * wk[d] * ik * qq[d] * wq[d] * iq;
            }
            acc = reduce_over_group(sg, acc, plus<float>());
            if (sgl == 0) {
                red[sgi] = acc;
            }
            sycl::group_barrier(it.get_group());
            if (sgi == 0) {
                float v = (sgl < NSG) ? red[sgl] : 0.f;
                v = reduce_over_group(sg, v, plus<float>());
                if (sgl == 0) {
                    const float sval = v * inv_sqrt;
                    const float mag = sycl::sqrt(sycl::fmax(1e-6f, sycl::fabs(sval)));
                    gate[(size_t)vr * hc + s] = ple_sigmoid(sval < 0.0f ? -mag : mag);
                }
            }
        });
    });
}

// Fixed-geometry PLE gate (35B n_embd 2048, 104 GiB n_embd 2560): the per-thread
// key/hidden values stay in registers across the reduction instead of being
// re-read in the dot pass.  For n_embd 2048 that removes a second 32 KB
// host-USM key row read per (token, stream), i.e. ~32 MB of PCIe traffic on a
// 992-token prefill.  The reduction tree is the same as ple_gate_impl (every
// subgroup reduces the same partial panel), with one barrier per reduction
// instead of two.
template <int WG, int NEMBD>
static sycl::event ple_gate_fixed_impl(queue & q, const float * key, const float * hidden, const float * w_key,
                                       const float * w_query, float * gate, const int32_t * rows, int n_tok,
                                       int hc, float eps) {
    constexpr int NSG = WG / 32;
    constexpr int ITERS = NEMBD / WG;
    static_assert(NEMBD % WG == 0, "PLE fixed gate needs n_embd divisible by WG");
    const float inv_sqrt = 1.0f / sycl::sqrt((float)NEMBD);
    return q.submit([&](handler & h) {
        local_accessor<float, 1> red((size_t)3 * NSG, h);
        h.parallel_for(nd_range<1>((size_t)n_tok * hc * WG, WG), [=](nd_item<1> it) {
            const int j = it.get_group(0);
            const int i = j / hc;
            const int s = j % hc;
            const int tid = it.get_local_id(0);
            const sub_group sg = it.get_sub_group();
            const int vr = ple_row(rows, i);
            const size_t base = (size_t)vr * hc * NEMBD + (size_t)s * NEMBD;
            const float * k = key + base;
            const float * qq = hidden + base;
            const float * wk = w_key + (size_t)s * NEMBD;
            const float * wq = w_query + (size_t)s * NEMBD;
            float kr[ITERS], qr[ITERS];
            float sk = 0.f, sq = 0.f;
#pragma unroll
            for (int ix = 0; ix < ITERS; ix++) {
                const int d = tid + ix * WG;
                const float kv = k[d];
                const float qv = qq[d];
                kr[ix] = kv;
                qr[ix] = qv;
                sk += kv * kv;
                sq += qv * qv;
            }
            sk = reduce_over_group(sg, sk, plus<float>());
            sq = reduce_over_group(sg, sq, plus<float>());
            const int sgl = (int)sg.get_local_linear_id();
            const int sgi = (int)sg.get_group_linear_id();
            if (sgl == 0) {
                red[sgi] = sk;
                red[NSG + sgi] = sq;
            }
            sycl::group_barrier(it.get_group());
            const float vk = reduce_over_group(sg, (sgl < NSG) ? red[sgl] : 0.f, plus<float>());
            const float vq = reduce_over_group(sg, (sgl < NSG) ? red[NSG + sgl] : 0.f, plus<float>());
            const float ik = 1.0f / sycl::sqrt(vk / (float)NEMBD + eps);
            const float iq = 1.0f / sycl::sqrt(vq / (float)NEMBD + eps);
            float acc = 0.f;
#pragma unroll
            for (int ix = 0; ix < ITERS; ix++) {
                const int d = tid + ix * WG;
                acc += kr[ix] * wk[d] * ik * qr[ix] * wq[d] * iq;
            }
            acc = reduce_over_group(sg, acc, plus<float>());
            if (sgl == 0) {
                red[2 * NSG + sgi] = acc;
            }
            sycl::group_barrier(it.get_group());
            const float v = reduce_over_group(sg, (sgl < NSG) ? red[2 * NSG + sgl] : 0.f, plus<float>());
            if (sgi == 0 && sgl == 0) {
                const float sval = v * inv_sqrt;
                const float mag = sycl::sqrt(sycl::fmax(1e-6f, sycl::fabs(sval)));
                gate[(size_t)vr * hc + s] = ple_sigmoid(sval < 0.0f ? -mag : mag);
            }
        });
    });
}

// Loop 1+2: gated = value * gate, then a grouped RMSNorm of the gated value.
// One workgroup per (token, stream); gated_v is kept in registers so the
// rmsnorm pass does not re-read `value`.
template <int WG>
static sycl::event ple_gated_norm_impl(queue & q, const float * value, const float * gate, const float * w_conv,
                                       float * gated, float * normed, const int32_t * rows, int n_tok, int n_embd,
                                       int hc, float eps) {
    constexpr int NSG = WG / 32;
    const int hc_dim = hc * n_embd;
    return q.submit([&](handler & h) {
        local_accessor<float, 1> red(NSG, h);
        h.parallel_for(nd_range<1>((size_t)n_tok * hc * WG, WG), [=](nd_item<1> it) {
            const int j = it.get_group(0);
            const int i = j / hc;
            const int s = j % hc;
            const int tid = it.get_local_id(0);
            const sub_group sg = it.get_sub_group();
            const int vr = ple_row(rows, i);
            const float * vp = value + (size_t)vr * n_embd;
            const float * wc = w_conv + (size_t)s * n_embd;
            float * gp = gated + (size_t)vr * hc_dim + (size_t)s * n_embd;
            float * np = normed + (size_t)vr * hc_dim + (size_t)s * n_embd;
            const float g = gate[(size_t)vr * hc + s];
            float ss = 0.f;
            for (int d = tid; d < n_embd; d += WG) {
                const float gv = vp[d] * g;
                gp[d] = gv;
                ss += gv * gv;
            }
            ss = reduce_over_group(sg, ss, plus<float>());
            const int sgl = (int)sg.get_local_linear_id();
            const int sgi = (int)sg.get_group_linear_id();
            if (sgl == 0) {
                red[sgi] = ss;
            }
            sycl::group_barrier(it.get_group());
            if (sgi == 0) {
                float v = (sgl < NSG) ? red[sgl] : 0.f;
                v = reduce_over_group(sg, v, plus<float>());
                if (sgl == 0) {
                    red[0] = v;
                }
            }
            sycl::group_barrier(it.get_group());
            const float scale = 1.0f / sycl::sqrt(red[0] / n_embd + eps);
            for (int d = tid; d < n_embd; d += WG) {
                np[d] = gp[d] * scale * wc[d];
            }
        });
    });
}

// Fixed-geometry gated norm with G streams per work-group (G=1 is the plain
// per-(token, stream) form; G=2 shares the value row across two streams).
// The gated values stay in registers instead of being re-read from the host
// `gated` buffer in the norm pass, and a G=2 group reads `value` once instead
// of twice (a 992-token prefill saves ~24 MB of PCIe reads for hc 4).  The
// per-stream arithmetic order and reduction tree match ple_gated_norm_impl.
template <int WG, int NEMBD, int G>
static sycl::event ple_gated_norm_fixed_impl(queue & q, const float * value, const float * gate,
                                             const float * w_conv, float * gated, float * normed,
                                             const int32_t * rows, int n_tok, int hc, float eps) {
    constexpr int NSG = WG / 32;
    constexpr int ITERS = NEMBD / WG;
    static_assert(NEMBD % WG == 0, "PLE fixed gated_norm needs n_embd divisible by WG");
    const int hc_dim = hc * NEMBD;
    const int ngroups = hc / G;
    return q.submit([&](handler & h) {
        local_accessor<float, 1> red((size_t)G * NSG, h);
        h.parallel_for(nd_range<1>((size_t)n_tok * ngroups * WG, WG), [=](nd_item<1> it) {
            const int j = it.get_group(0);
            const int i = j / ngroups;
            const int s0 = (j % ngroups) * G;
            const int tid = it.get_local_id(0);
            const sub_group sg = it.get_sub_group();
            const int vr = ple_row(rows, i);
            const float * vp = value + (size_t)vr * NEMBD;
            float gval[G], ss[G];
            float gvw[G][ITERS];
#pragma unroll
            for (int g = 0; g < G; g++) {
                gval[g] = gate[(size_t)vr * hc + s0 + g];
                ss[g] = 0.f;
            }
#pragma unroll
            for (int ix = 0; ix < ITERS; ix++) {
                const int d = tid + ix * WG;
                const float vv = vp[d];
#pragma unroll
                for (int g = 0; g < G; g++) {
                    const float gv = vv * gval[g];
                    gvw[g][ix] = gv;
                    ss[g] += gv * gv;
                }
            }
#pragma unroll
            for (int g = 0; g < G; g++) {
                float * gp = gated + (size_t)vr * hc_dim + (size_t)(s0 + g) * NEMBD;
#pragma unroll
                for (int ix = 0; ix < ITERS; ix++) {
                    gp[tid + ix * WG] = gvw[g][ix];
                }
            }
            const int sgl = (int)sg.get_local_linear_id();
            const int sgi = (int)sg.get_group_linear_id();
#pragma unroll
            for (int g = 0; g < G; g++) {
                const float part = reduce_over_group(sg, ss[g], plus<float>());
                if (sgl == 0) {
                    red[(size_t)g * NSG + sgi] = part;
                }
            }
            sycl::group_barrier(it.get_group());
#pragma unroll
            for (int g = 0; g < G; g++) {
                const float tot = reduce_over_group(sg, (sgl < NSG) ? red[(size_t)g * NSG + sgl] : 0.f,
                                                    plus<float>());
                const float scale = 1.0f / sycl::sqrt(tot / (float)NEMBD + eps);
                const int s = s0 + g;
                const float * wc = w_conv + (size_t)s * NEMBD;
                float * np = normed + (size_t)vr * hc_dim + (size_t)s * NEMBD;
#pragma unroll
                for (int ix = 0; ix < ITERS; ix++) {
                    const int d = tid + ix * WG;
                    np[d] = gvw[g][ix] * scale * wc[d];
                }
            }
        });
    });
}

// Loop 3: 4-tap causal conv over `normed` (within the chunk) + `hist` (before
// it), silu, add `gated`, accumulate into the residual IN PLACE (device b.res).
// One work-item per (token, channel).  base_pos[i] is the position of token i's
// slot's first token in this call (host-computed, as in cpu_q4_ple_apply).
static sycl::event ple_conv_residual_impl(queue & q, const float * gated, const float * normed, const float * conv_w,
                                          float * residual, const float * hist, const int32_t * n_hist,
                                          const int32_t * rows, const int32_t * slots, const int32_t * poss,
                                          const int32_t * base_pos, int n_tok, int n_embd, int hc, int ngram, int kern,
                                          int hist_rows) {
    const int hc_dim = hc * n_embd;
    return q.submit([&](handler & h) {
        h.parallel_for(range<1>((size_t)n_tok * hc_dim), [=](id<1> jj) {
            const int c = (int)jj % hc_dim;
            const int i = (int)jj / hc_dim;
            const int slot = slots[i];
            const int base = base_pos[i];
            const int pi = poss[i];
            const int vr = ple_row(rows, i);
            float acc = 0.f;
            for (int k = 0; k < kern; k++) {
                const int d = (kern - 1 - k) * ngram;
                const int tp = pi - d;
                float xv;
                if (tp >= base) {
                    const int gi = i - (pi - tp);
                    xv = normed[(size_t)ple_row(rows, gi) * hc_dim + c];
                } else {
                    const int hi = hist_rows + (tp - base);
                    xv = (hi >= 0 && hi < hist_rows && n_hist[slot] > hi)
                             ? hist[((size_t)slot * hist_rows + hi) * hc_dim + c]
                             : 0.0f;
                }
                acc += conv_w[(size_t)k + (size_t)kern * c] * xv;
            }
            const size_t row = (size_t)vr * hc_dim;
            residual[row + c] += gated[row + c] + ple_silu(acc);
        });
    });
}

// Fixed 4-tap conv+residual for prefill: one work-group owns a contiguous
// channel tile of one token and loops the tile (ch_per_wg channels, chosen so
// a 992-token chunk still launches 3968 256-thread groups).  Thread 0 resolves
// the token's slot/history metadata and the four tap source rows once into
// SLM, so the per-channel loop no longer repeats the division/modulo, host
// scalar loads or tap/history addressing for every element (the old kernel
// ran that per (token, channel) = 8.1M times).  Values, conv tap order and
// silu expression are unchanged, so each channel's result is identical.
template <int WG, int KERN>
static sycl::event ple_conv_residual_k4_impl(queue & q, const float * gated, const float * normed,
                                             const float * conv_w, float * residual, const float * hist,
                                             const int32_t * n_hist, const int32_t * rows, const int32_t * slots,
                                             const int32_t * poss, const int32_t * base_pos, int n_tok, int n_embd,
                                             int hc, int ngram, int hist_rows, int nblk, int ch_per_wg) {
    const int hc_dim = hc * n_embd;
    return q.submit([&](handler & h) {
        local_accessor<int, 1> meta((size_t)(4 + KERN), h);
        local_accessor<int, 1> toff((size_t)KERN, h);
        h.parallel_for(nd_range<1>((size_t)n_tok * (size_t)nblk * WG, WG), [=](nd_item<1> it) {
            const int j = (int)it.get_group(0);
            const int i = j / nblk;
            const int blk = j - i * nblk;
            const int c0 = blk * ch_per_wg;
            if (c0 >= hc_dim) {
                return;
            }
            const int tid = (int)it.get_local_id(0);
            if (tid == 0) {
                const int slot = slots[i];
                const int base = base_pos[i];
                const int pi = poss[i];
                const int vr = ple_row(rows, i);
                meta[0] = slot;
                meta[1] = base;
                meta[2] = pi;
                meta[3] = vr;
                const int nh = n_hist ? n_hist[slot] : 0;
#pragma unroll
                for (int kk = 0; kk < KERN; kk++) {
                    const int d = (KERN - 1 - kk) * ngram;
                    const int tp = pi - d;
                    if (tp >= base) {
                        const int gi = i - (pi - tp);
                        const int gr = ple_row(rows, gi);
                        meta[4 + kk] = 0;
                        toff[kk] = gr * hc_dim;
                    } else {
                        const int hi = hist_rows + (tp - base);
                        if (hi >= 0 && hi < hist_rows && nh > hi) {
                            meta[4 + kk] = 1;
                            toff[kk] = (slot * hist_rows + hi) * hc_dim;
                        } else {
                            meta[4 + kk] = 2;
                            toff[kk] = 0;
                        }
                    }
                }
            }
            sycl::group_barrier(it.get_group(), sycl::memory_scope::work_group);
            const int c1 = (c0 + ch_per_wg < hc_dim) ? (c0 + ch_per_wg) : hc_dim;
            const size_t row = (size_t)meta[3] * (size_t)hc_dim;
            const float * src[KERN];
#pragma unroll
            for (int kk = 0; kk < KERN; kk++) {
                const int kind = meta[4 + kk];
                const int of = toff[kk];
                src[kk] = kind == 0 ? (normed + (size_t)of)
                                    : (kind == 1 ? (hist + (size_t)of) : nullptr);
            }
            for (int c = c0 + tid; c < c1; c += WG) {
                float acc = 0.f;
#pragma unroll
                for (int kk = 0; kk < KERN; kk++) {
                    const float xv = src[kk] ? src[kk][c] : 0.0f;
                    acc += conv_w[(size_t)kk + (size_t)KERN * (size_t)c] * xv;
                }
                residual[row + c] += gated[row + c] + ple_silu(acc);
            }
        });
    });
}

} // namespace

sycl::event q4_ple_gate_launch(queue & q, const float * key, const float * hidden, const float * w_key,
                               const float * w_query, float * gate, const int32_t * rows, int n_tok, int n_embd,
                               int hc, float eps) {
    const int want = si::dev::wg_clamped_for_queue(q, 256);
    const bool fast = ple_fast_on();
    if (want >= 512) {
        if (fast && n_embd == 2048) {
            return ple_gate_fixed_impl<512, 2048>(q, key, hidden, w_key, w_query, gate, rows, n_tok, hc, eps);
        }
        if (fast && n_embd == 2560) {
            return ple_gate_fixed_impl<512, 2560>(q, key, hidden, w_key, w_query, gate, rows, n_tok, hc, eps);
        }
        return ple_gate_impl<512>(q, key, hidden, w_key, w_query, gate, rows, n_tok, n_embd, hc, eps);
    }
    if (fast && want >= 256) {
        if (n_embd == 2048) {
            return ple_gate_fixed_impl<256, 2048>(q, key, hidden, w_key, w_query, gate, rows, n_tok, hc, eps);
        }
        if (n_embd == 2560) {
            return ple_gate_fixed_impl<256, 2560>(q, key, hidden, w_key, w_query, gate, rows, n_tok, hc, eps);
        }
    }
    return ple_gate_impl<256>(q, key, hidden, w_key, w_query, gate, rows, n_tok, n_embd, hc, eps);
}

sycl::event q4_ple_gated_norm_launch(queue & q, const float * value, const float * gate, const float * w_conv,
                                     float * gated, float * normed, const int32_t * rows, int n_tok, int n_embd,
                                     int hc, float eps) {
    const int want = si::dev::wg_clamped_for_queue(q, 256);
    const bool fast = ple_fast_on();
    if (want >= 512) {
        if (fast && n_embd == 2048) {
            if (hc >= 2 && (hc & 1) == 0 && n_tok >= 8) {
                return ple_gated_norm_fixed_impl<512, 2048, 2>(q, value, gate, w_conv, gated, normed, rows, n_tok,
                                                               hc, eps);
            }
            return ple_gated_norm_fixed_impl<512, 2048, 1>(q, value, gate, w_conv, gated, normed, rows, n_tok, hc,
                                                           eps);
        }
        if (fast && n_embd == 2560) {
            if (hc >= 2 && (hc & 1) == 0 && n_tok >= 8) {
                return ple_gated_norm_fixed_impl<512, 2560, 2>(q, value, gate, w_conv, gated, normed, rows, n_tok,
                                                               hc, eps);
            }
            return ple_gated_norm_fixed_impl<512, 2560, 1>(q, value, gate, w_conv, gated, normed, rows, n_tok, hc,
                                                           eps);
        }
        return ple_gated_norm_impl<512>(q, value, gate, w_conv, gated, normed, rows, n_tok, n_embd, hc, eps);
    }
    if (fast && want >= 256) {
        // Prefill (n_tok large, hc even) shares each value row across two
        // streams; small batches and odd hc keep one stream per group.
        if (n_embd == 2048) {
            if (hc >= 2 && (hc & 1) == 0 && n_tok >= 8) {
                return ple_gated_norm_fixed_impl<256, 2048, 2>(q, value, gate, w_conv, gated, normed, rows, n_tok,
                                                               hc, eps);
            }
            return ple_gated_norm_fixed_impl<256, 2048, 1>(q, value, gate, w_conv, gated, normed, rows, n_tok, hc,
                                                           eps);
        }
        if (n_embd == 2560) {
            if (hc >= 2 && (hc & 1) == 0 && n_tok >= 8) {
                return ple_gated_norm_fixed_impl<256, 2560, 2>(q, value, gate, w_conv, gated, normed, rows, n_tok,
                                                               hc, eps);
            }
            return ple_gated_norm_fixed_impl<256, 2560, 1>(q, value, gate, w_conv, gated, normed, rows, n_tok, hc,
                                                           eps);
        }
    }
    return ple_gated_norm_impl<256>(q, value, gate, w_conv, gated, normed, rows, n_tok, n_embd, hc, eps);
}

sycl::event q4_ple_conv_residual_launch(queue & q, const float * gated, const float * normed, const float * conv_w,
                                        float * residual, const float * hist, const int32_t * n_hist,
                                        const int32_t * rows, const int32_t * slots, const int32_t * poss,
                                        const int32_t * base_pos, int n_tok, int n_embd, int hc, int ngram, int kern,
                                        int hist_rows) {
    const int want = si::dev::wg_clamped_for_queue(q, 256);
    const int hc_dim = hc * n_embd;
    if (ple_fast_on() && want >= 256 && kern == 4 && n_tok > 0 && hc_dim > 0) {
        int iters = 1;
        if (n_tok >= 512) {
            iters = 8;
        } else if (n_tok >= 128) {
            iters = 4;
        } else if (n_tok >= 16) {
            iters = 2;
        }
        const int ch_per_wg = iters * 256;
        const int nblk = (hc_dim + ch_per_wg - 1) / ch_per_wg;
        return ple_conv_residual_k4_impl<256, 4>(q, gated, normed, conv_w, residual, hist, n_hist, rows, slots, poss,
                                                 base_pos, n_tok, n_embd, hc, ngram, hist_rows, nblk, ch_per_wg);
    }
    return ple_conv_residual_impl(q, gated, normed, conv_w, residual, hist, n_hist, rows, slots, poss, base_pos,
                                  n_tok, n_embd, hc, ngram, kern, hist_rows);
}

// ---------------------------------------------------------------------------
// Bit-exact BF16 GEMV for the PLE key/value projections (the 35B's PLE weights
// are GGUF type 30, bf16).  The reference is the host AVX-512 path
// (dequant_sb(type 30) + dot_f32_avx512, see backend/cpu/kernels/common.cpp):
//   * each 256-value superblock is 16 vectors of 16 values; lane j accumulates
//     `acc = fma(bf16_to_f32(w), x, acc)` sequentially over the 16 rows
//     r = 0..15 at positions r*16+j;
//   * the 16 lanes reduce in the emitted _mm512_reduce_add_ps order:
//     h[k]=l[k]+l[k+8], g[k]=h[k]+h[k+4], s=(g0+g2)+(g1+g3);
//   * the 8 superblocks are added sequentially into a float accumulator.
// Reproducing the lane/association order makes the device projection
// bit-identical to the host path (on an AVX-512 host; the caller guards on
// cpu_best_isa()==avx512 and falls back to the host otherwise).
// ---------------------------------------------------------------------------
namespace {
inline float ple_bf16_to_f32(uint16_t h) {
    const uint32_t bits = (uint32_t)h << 16;
    float f;
    __builtin_memcpy((void *)&f, &bits, sizeof(f));
    return f;
}
} // namespace

void q4_ple_bf16_gemv_launch(queue & q, const void * w_key, const void * w_val, int rows_key, int rows_val,
                             const float * x, int K, float * out_key, float * out_val) {
    if (!w_key || !w_val || K <= 0 || (K % 256) != 0 || rows_key <= 0 || rows_val <= 0) {
        return;
    }
    const int total_rows = rows_key + rows_val;
    const int n_sb = K / 256;
    const uint16_t * wk = (const uint16_t *)w_key;
    const uint16_t * wv = (const uint16_t *)w_val;
    const si::dev::profile & dp = si::dev::for_queue(q);
    const int env_w = si::env::i32("PF_Q4_PLE_GEMV_WGS", -1);
    const int pref = env_w >= 0 ? env_w : dp.decode.ple_gemv_wgs;
    const int natural = (total_rows + 15) / 16;
    if (pref > 0) {
        const int nwg = pref < natural ? pref : natural;
        const uint16_t * wkp = wk;
        const uint16_t * wvp = wv;
        q.submit([&](handler & h) {
            h.parallel_for(nd_range<1>((size_t)nwg * 256, 256),
                           [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const sub_group sg = it.get_sub_group();
                const int lid = (int)it.get_local_id(0);
                const int warp = lid >> 5;
                const int lane32 = lid & 31;
                const int lane = lane32 & 15;
                const int half = lane32 >> 4;
                const int g = (int)it.get_group(0);
                for (int row = g * 16 + warp * 2 + half; row < total_rows; row += nwg * 16) {
                    const bool is_val = row >= rows_key;
                    const uint16_t * wr =
                            (is_val ? wvp : wkp) + (size_t)(is_val ? row - rows_key : row) * (size_t)K;
                    float * orow = is_val ? (out_val + (row - rows_key)) : (out_key + row);
                    float outer = 0.0f;
                    for (int sb = 0; sb < n_sb; ++sb) {
                        float acc = 0.0f;
                        const uint16_t * wsb = wr + (size_t)sb * 256;
                        const float * xsb = x + (size_t)sb * 256;
                        for (int r = 0; r < 16; ++r) {
                            const int idx = r * 16 + lane;
                            const float wf = ple_bf16_to_f32(wsb[idx]);
                            acc = sycl::fma(wf, xsb[idx], acc);
                        }
                        const float a8 = sycl::permute_group_by_xor(sg, acc, 8);
                        const float hh = acc + a8;
                        const float a4 = sycl::permute_group_by_xor(sg, hh, 4);
                        const float gg = hh + a4;
                        const float a2 = sycl::permute_group_by_xor(sg, gg, 2);
                        const float c02 = gg + a2;
                        const float a1 = sycl::permute_group_by_xor(sg, c02, 1);
                        const float s = c02 + a1;
                        if (lane == 0) {
                            outer = outer + s;
                        }
                    }
                    if (lane == 0) {
                        orow[0] = outer;
                    }
                }
            });
        });
        return;
    }
    // 16 rows per 256-thread workgroup: 8 subgroups x 2 rows (each 32-lane
    // subgroup has two 16-lane halves, one row each).
    const int kRowsPerWg = 16;
    const int nwg = (total_rows + kRowsPerWg - 1) / kRowsPerWg;
    q.submit([&](handler & h) {
        h.parallel_for(nd_range<1>((size_t)nwg * 256, 256), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const sub_group sg = it.get_sub_group();
            const int lid = (int)it.get_local_id(0);
            const int warp = lid >> 5;
            const int lane32 = lid & 31;
            const int lane = lane32 & 15;
            const int half = lane32 >> 4;
            const int row = (int)it.get_group(0) * kRowsPerWg + warp * 2 + half;
            const bool valid = row < total_rows;
            const int rr = valid ? row : 0;
            const bool is_val = rr >= rows_key;
            const uint16_t * wr = (is_val ? wv : wk) + (size_t)(is_val ? rr - rows_key : rr) * (size_t)K;
            float * orow = is_val ? (out_val + (rr - rows_key)) : (out_key + rr);
            float outer = 0.0f;
            for (int sb = 0; sb < n_sb; ++sb) {
                float acc = 0.0f;
                const uint16_t * wsb = wr + (size_t)sb * 256;
                const float * xsb = x + (size_t)sb * 256;
                for (int r = 0; r < 16; ++r) {
                    const int idx = r * 16 + lane;
                    const float wf = ple_bf16_to_f32(wsb[idx]);
                    acc = sycl::fma(wf, xsb[idx], acc);
                }
                // Exact _mm512_reduce_add_ps association on the 16 lanes.
                const float a8 = sycl::permute_group_by_xor(sg, acc, 8);
                const float h = acc + a8;
                const float a4 = sycl::permute_group_by_xor(sg, h, 4);
                const float g = h + a4;
                const float a2 = sycl::permute_group_by_xor(sg, g, 2);
                const float c02 = g + a2;
                const float a1 = sycl::permute_group_by_xor(sg, c02, 1);
                const float s = c02 + a1;
                if (lane == 0) {
                    outer = outer + s;
                }
            }
            if (valid && lane == 0) {
                orow[0] = outer;
            }
        });
    });
}


// ---------------------------------------------------------------------------
// Round-12 fused n_tok==1 epilogue (PF_Q4_PLE_FUSE, profile decode.ple_fuse).
// One 256-thread work-group per stream executes the same three arithmetic
// steps as ple_gate_impl<256>, ple_gated_norm_impl<256> and
// ple_conv_residual_impl in order.  The current token's gated/normed rows are
// kept in SLM for the conv (and still written to the host-USM outputs), so no
// host round-trip or extra launch is needed.  Every reduction tree, lane
// order, multiply/add order and the per-channel conv loop are copied from the
// separate kernels, making the outputs bit-identical.
template <int WG>
static sycl::event ple_apply_fused_impl(queue & q, const float * key, const float * hidden, const float * w_key,
                                        const float * w_query, const float * value, const float * w_conv,
                                        const float * conv_w, float * residual, float * gate, float * gated,
                                        float * normed, const float * hist, const int32_t * n_hist,
                                        const int32_t * rows, const int32_t * slots, const int32_t * poss,
                                        const int32_t * base_pos, int n_embd, int hc, float eps, int ngram,
                                        int kern, int hist_rows) {
    constexpr int NSG = WG / 32;
    const float inv_sqrt = 1.0f / sycl::sqrt((float)n_embd);
    const int hc_dim = hc * n_embd;
    return q.submit([&](handler & h) {
        local_accessor<float, 1> red((size_t)3 * NSG, h);
        local_accessor<float, 1> gs(1, h);
        local_accessor<float, 1> gated_s((size_t)n_embd, h);
        local_accessor<float, 1> norm_s((size_t)n_embd, h);
        h.parallel_for(nd_range<1>((size_t)hc * WG, WG), [=](nd_item<1> it) {
            const int s = (int)it.get_group(0);
            const int tid = (int)it.get_local_id(0);
            const sub_group sg = it.get_sub_group();
            const int sgl = (int)sg.get_local_linear_id();
            const int sgi = (int)sg.get_group_linear_id();
            const int vr = ple_row(rows, 0);
            const size_t base = (size_t)vr * hc * n_embd + (size_t)s * n_embd;
            const float * k = key + base;
            const float * qq = hidden + base;
            const float * wk = w_key + (size_t)s * n_embd;
            const float * wq = w_query + (size_t)s * n_embd;
            float sk = 0.f, sq = 0.f;
            for (int d = tid; d < n_embd; d += WG) {
                sk += k[d] * k[d];
                sq += qq[d] * qq[d];
            }
            sk = reduce_over_group(sg, sk, plus<float>());
            sq = reduce_over_group(sg, sq, plus<float>());
            if (sgl == 0) {
                red[sgi] = sk;
                red[NSG + sgi] = sq;
            }
            sycl::group_barrier(it.get_group());
            if (sgi == 0) {
                float vk = (sgl < NSG) ? red[sgl] : 0.f;
                float vq = (sgl < NSG) ? red[NSG + sgl] : 0.f;
                vk = reduce_over_group(sg, vk, plus<float>());
                vq = reduce_over_group(sg, vq, plus<float>());
                if (sgl == 0) {
                    red[2 * NSG] = vk;
                    red[2 * NSG + 1] = vq;
                }
            }
            sycl::group_barrier(it.get_group());
            const float ik = 1.0f / sycl::sqrt(red[2 * NSG] / n_embd + eps);
            const float iq = 1.0f / sycl::sqrt(red[2 * NSG + 1] / n_embd + eps);
            float acc = 0.f;
            for (int d = tid; d < n_embd; d += WG) {
                acc += k[d] * wk[d] * ik * qq[d] * wq[d] * iq;
            }
            acc = reduce_over_group(sg, acc, plus<float>());
            if (sgl == 0) {
                red[sgi] = acc;
            }
            sycl::group_barrier(it.get_group());
            if (sgi == 0) {
                float v = (sgl < NSG) ? red[sgl] : 0.f;
                v = reduce_over_group(sg, v, plus<float>());
                if (sgl == 0) {
                    const float sval = v * inv_sqrt;
                    const float mag = sycl::sqrt(sycl::fmax(1e-6f, sycl::fabs(sval)));
                    const float gv = ple_sigmoid(sval < 0.0f ? -mag : mag);
                    gs[0] = gv;
                    gate[(size_t)vr * hc + s] = gv;
                }
            }
            sycl::group_barrier(it.get_group());
            const float g = gs[0];
            const float * vp = value + (size_t)vr * n_embd;
            const float * wc = w_conv + (size_t)s * n_embd;
            float * gp = gated + (size_t)vr * hc_dim + (size_t)s * n_embd;
            float * np = normed + (size_t)vr * hc_dim + (size_t)s * n_embd;
            float ss = 0.f;
            for (int d = tid; d < n_embd; d += WG) {
                const float gv = vp[d] * g;
                gp[d] = gv;
                gated_s[d] = gv;
                ss += gv * gv;
            }
            ss = reduce_over_group(sg, ss, plus<float>());
            if (sgl == 0) {
                red[sgi] = ss;
            }
            sycl::group_barrier(it.get_group());
            if (sgi == 0) {
                float v = (sgl < NSG) ? red[sgl] : 0.f;
                v = reduce_over_group(sg, v, plus<float>());
                if (sgl == 0) {
                    red[0] = v;
                }
            }
            sycl::group_barrier(it.get_group());
            const float scale = 1.0f / sycl::sqrt(red[0] / n_embd + eps);
            for (int d = tid; d < n_embd; d += WG) {
                const float nv = gated_s[d] * scale * wc[d];
                np[d] = nv;
                norm_s[d] = nv;
            }
            sycl::group_barrier(it.get_group());
            const int slot = slots[0];
            const int basep = base_pos[0];
            const int pi = poss[0];
            for (int d = tid; d < n_embd; d += WG) {
                const int c = s * n_embd + d;
                float cacc = 0.f;
                for (int kk = 0; kk < kern; kk++) {
                    const int dd = (kern - 1 - kk) * ngram;
                    const int tp = pi - dd;
                    float xv;
                    if (tp >= basep) {
                        const int gi = 0 - (pi - tp);
                        xv = (gi == 0) ? norm_s[d] : 0.f;
                    } else {
                        const int hi = hist_rows + (tp - basep);
                        xv = (hi >= 0 && hi < hist_rows && n_hist[slot] > hi)
                                     ? hist[((size_t)slot * hist_rows + hi) * hc_dim + c]
                                     : 0.0f;
                    }
                    cacc += conv_w[(size_t)kk + (size_t)kern * c] * xv;
                }
                const size_t row = (size_t)vr * hc_dim;
                residual[row + c] += gated_s[d] + ple_silu(cacc);
            }
        });
    });
}

sycl::event q4_ple_apply_fused_launch(sycl::queue & q, const float * key, const float * hidden, const float * w_key,
                                      const float * w_query, const float * value, const float * w_conv,
                                      const float * conv_w, float * residual, float * gate, float * gated,
                                      float * normed, const float * hist, const int32_t * n_hist,
                                      const int32_t * rows, const int32_t * slots, const int32_t * poss,
                                      const int32_t * base_pos, int n_tok, int n_embd, int hc, float eps,
                                      int ngram, int kern, int hist_rows) {
    (void)n_tok;
    return ple_apply_fused_impl<256>(q, key, hidden, w_key, w_query, value, w_conv, conv_w, residual, gate, gated,
                                     normed, hist, n_hist, rows, slots, poss, base_pos, n_embd, hc, eps, ngram, kern,
                                     hist_rows);
}

} // namespace si
