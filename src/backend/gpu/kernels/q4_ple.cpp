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
#include "device/device_profile.h"

namespace si {

using namespace sycl;
using namespace si::kd;

namespace {

inline float ple_sigmoid(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }
inline float ple_silu(float x) { return x / (1.0f + sycl::exp(-x)); }
inline int ple_row(const int32_t * rows, int i) { return rows ? rows[i] : i; }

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
            it.barrier();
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
            it.barrier();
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
            it.barrier();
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
            it.barrier();
            if (sgi == 0) {
                float v = (sgl < NSG) ? red[sgl] : 0.f;
                v = reduce_over_group(sg, v, plus<float>());
                if (sgl == 0) {
                    red[0] = v;
                }
            }
            it.barrier();
            const float scale = 1.0f / sycl::sqrt(red[0] / n_embd + eps);
            for (int d = tid; d < n_embd; d += WG) {
                np[d] = gp[d] * scale * wc[d];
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

} // namespace

sycl::event q4_ple_gate_launch(queue & q, const float * key, const float * hidden, const float * w_key,
                               const float * w_query, float * gate, const int32_t * rows, int n_tok, int n_embd,
                               int hc, float eps) {
    const int want = si::dev::wg_clamped_for_queue(q, 256);
    if (want >= 512) {
        return ple_gate_impl<512>(q, key, hidden, w_key, w_query, gate, rows, n_tok, n_embd, hc, eps);
    }
    return ple_gate_impl<256>(q, key, hidden, w_key, w_query, gate, rows, n_tok, n_embd, hc, eps);
}

sycl::event q4_ple_gated_norm_launch(queue & q, const float * value, const float * gate, const float * w_conv,
                                     float * gated, float * normed, const int32_t * rows, int n_tok, int n_embd,
                                     int hc, float eps) {
    const int want = si::dev::wg_clamped_for_queue(q, 256);
    if (want >= 512) {
        return ple_gated_norm_impl<512>(q, value, gate, w_conv, gated, normed, rows, n_tok, n_embd, hc, eps);
    }
    return ple_gated_norm_impl<256>(q, value, gate, w_conv, gated, normed, rows, n_tok, n_embd, hc, eps);
}

sycl::event q4_ple_conv_residual_launch(queue & q, const float * gated, const float * normed, const float * conv_w,
                                        float * residual, const float * hist, const int32_t * n_hist,
                                        const int32_t * rows, const int32_t * slots, const int32_t * poss,
                                        const int32_t * base_pos, int n_tok, int n_embd, int hc, int ngram, int kern,
                                        int hist_rows) {
    return ple_conv_residual_impl(q, gated, normed, conv_w, residual, hist, n_hist, rows, slots, poss, base_pos,
                                  n_tok, n_embd, hc, ngram, kern, hist_rows);
}

} // namespace si
