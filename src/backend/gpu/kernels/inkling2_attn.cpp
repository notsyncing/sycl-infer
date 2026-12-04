// Inkling-2-Mini's XMX (oneDNN int8) prefill attention.
//
// The scalar kernel pays a 32-lane dot, a subgroup reduction and an exp per
// (query head, key).  This path keeps the two attention GEMMs on the XMX units:
//   QK^T: [HPG*T, 128] s8 x [128, nkeys] s8 -> [HPG*T, nkeys] s32
//   PV  : [HPG*T, nkeys] u8 x [nkeys, 128] s8 -> [HPG*T, 128] s32
// with one call per KV head (the HPG query heads are stacked).  The relative
// bias table, per-query/head sink, causal/SWA mask and softmax run in a
// dedicated kernel between them.
//
// Scope: prefill (T > 1), nkeys <= window + chunk - 1.  Decode and very deep
// full-attention visits stay on the scalar kernel.
#include "kernels.h"
#include "kernel_utils.h"
#include "common/dp4a.h"
#include "backend/dnnl_gemm.h"

#include <cmath>

namespace si {

using namespace sycl;

namespace {

inline float h2f_(sycl::half h) { return (float)h; }

// One subgroup per query row; lane owns 4 head dims.
void q_quant_launch(queue & q, const float * qbuf, int8_t * q8, float * qs, int T, int n_head, int n_kv, int hd) {
    const int M = 3 * T;
    q.parallel_for(nd_range<1>((size_t)n_kv * M * 32, 32), [=](nd_item<1> it) {
        const int gid = (int)it.get_group(0);
        const int kv = gid / M;
        const int row = gid - kv * M;
        const int qmod = row / T;
        const int t = row - qmod * T;
        const int lane = (int)it.get_local_id(0);
        const int head = kv * 3 + qmod;
        const float * src = qbuf + (size_t)t * n_head * hd + (size_t)head * hd;
        float vals[4];
        float mx = 0.f;
        for (int i = 0; i < 4; i++) {
            const int d = lane + i * 32;
            vals[i] = src[d];
            mx = sycl::fmax(mx, sycl::fabs(vals[i]));
        }
        mx = reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
        const float sc = mx > 0.f ? mx / 127.f : 1.f;
        const float inv = 1.f / sc;
        int8_t * dst = q8 + ((size_t)kv * M + row) * hd;
        for (int i = 0; i < 4; i++) {
            int v = (int)sycl::round(vals[i] * inv);
            dst[lane + i * 32] = (int8_t)sycl::max(-127, sycl::min(127, v));
        }
        if (lane == 0) {
            qs[(size_t)kv * M + row] = sc;
        }
    });
}

// One work-group per KV head: block-wide max for K and V over the key range.
void kv_scale_launch(queue & q, const sycl::half * kring, const sycl::half * vring, int cap, int start, int nkeys,
                     int n_kv, int hd, float * ks, float * vs) {
    q.parallel_for(nd_range<1>((size_t)n_kv * 256, 256), [=](nd_item<1> it) {
        const int kv = (int)it.get_group(0);
        const int tid = (int)it.get_local_id(0);
        float mk = 0.f, mv = 0.f;
        for (int ki = tid; ki < nkeys; ki += 256) {
            const int cell = (start + ki) % cap;
            const sycl::half * kp = kring + (size_t)cell * n_kv * hd + (size_t)kv * hd;
            const sycl::half * vp = vring + (size_t)cell * n_kv * hd + (size_t)kv * hd;
            for (int d = 0; d < hd; d++) {
                mk = sycl::fmax(mk, sycl::fabs(h2f_(kp[d])));
                mv = sycl::fmax(mv, sycl::fabs(h2f_(vp[d])));
            }
        }
        mk = reduce_over_group(it.get_group(), mk, sycl::maximum<float>());
        mv = reduce_over_group(it.get_group(), mv, sycl::maximum<float>());
        if (tid == 0) {
            ks[kv] = mk > 0.f ? mk / 127.f : 1.f;
            vs[kv] = mv > 0.f ? mv / 127.f : 1.f;
        }
    });
}

void kv_quant_launch(queue & q, const sycl::half * kring, const sycl::half * vring, int cap, int start, int nkeys,
                     int nkeys_real, int n_kv, int hd, float * ks, float * vs, int8_t * k8, int8_t * v8) {
    q.parallel_for(range<1>((size_t)n_kv * nkeys * hd), [=](sycl::id<1> ii) {
        const size_t idx = (size_t)ii[0];
        const int kv = (int)(idx / ((size_t)nkeys * hd));
        const int rem = (int)(idx % ((size_t)nkeys * hd));
        const int ki = rem / hd;
        const int d = rem - ki * hd;
        int8_t kk = 0, vv = 0;
        if (ki < nkeys_real) {
            const int cell = (start + ki) % cap;
            const float k = h2f_(kring[(size_t)cell * n_kv * hd + (size_t)kv * hd + d]) / ks[kv];
            const float v = h2f_(vring[(size_t)cell * n_kv * hd + (size_t)kv * hd + d]) / vs[kv];
            kk = (int8_t)sycl::max(-127, sycl::min(127, (int)sycl::round(k)));
            vv = (int8_t)sycl::max(-127, sycl::min(127, (int)sycl::round(v)));
        }
        k8[((size_t)kv * nkeys + ki) * hd + d] = kk;
        v8[((size_t)kv * nkeys + ki) * hd + d] = vv;
    });
}

// Bias + sink + mask + softmax + u8 requantize.  One subgroup per query row.
void softmax_launch(queue & q, const int32_t * qk, const float * qs, const float * ks, const float * rel,
                    const float * rel_bias, const float * sinks, uint8_t * p8, float * ps, float * sc,
                    int T, int n_head, int n_kv, int n_rel, int extent, int window, int full, int start, int nkeys,
                    int nkeys_real, int pos0, int n_valid, float attn_scale) {
    const int M = 3 * T;
    q.parallel_for(nd_range<1>((size_t)n_kv * M * 32, 32), [=](nd_item<1> it) {
        const int gid = (int)it.get_group(0);
        const int kv = gid / M;
        const int row = gid - kv * M;
        const int grow = kv * M + row;
        const int qmod = row / T;
        const int t = row - qmod * T;
        const int lane = (int)it.get_local_id(0);
        const int head = kv * 3 + qmod;
        uint8_t * po = p8 + (size_t)grow * nkeys;
        float * so = sc + (size_t)grow * nkeys;
        if (t >= n_valid) {
            for (int ki = lane; ki < nkeys; ki += 32) {
                po[ki] = 0;
            }
            if (lane == 0) {
                ps[grow] = 0.f;
            }
            return;
        }
        const int pos = pos0 + t;
        const int lo = full ? 0 : sycl::max(0, pos - window + 1);
        const float qscale = qs[grow] * ks[kv];
        const float * rt = rel + (size_t)t * n_head * n_rel + (size_t)head * n_rel;
        const float sink = sinks[(size_t)t * n_head + head];
        float mx = 0.f; // the sink key has logit 0
        for (int ki = lane; ki < nkeys; ki += 32) {
            const int p = start + ki;
            const bool ok = (ki < nkeys_real) && (p <= pos) && (full || p >= lo);
            float s = -INFINITY;
            if (ok) {
                s = (float)qk[(size_t)grow * nkeys + ki] * qscale * attn_scale;
                const int dist = pos - p;
                if (dist < extent) {
                    const float * rb = rel_bias + (size_t)dist * n_rel;
                    float b = 0.f;
                    for (int r = 0; r < n_rel; r++) {
                        b += rb[r] * rt[r];
                    }
                    s += b;
                }
                s -= sink;
            }
            so[ki] = s;
            mx = sycl::fmax(mx, s);
        }
        mx = reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
        mx = sycl::fmax(mx, 0.f);
        float sum = 0.f;
        float pmax = 0.f;
        for (int ki = lane; ki < nkeys; ki += 32) {
            const float e = sycl::exp(so[ki] - mx);
            so[ki] = e;
            sum += e;
            pmax = sycl::fmax(pmax, e);
        }
        // The sink is a zero-valued key whose logit is 0; add it ONCE to the
        // denominator after the reduction, never once per lane.
        sum = reduce_over_group(it.get_group(), sum, sycl::plus<float>()) + sycl::exp(0.f - mx);
        pmax = reduce_over_group(it.get_group(), pmax, sycl::maximum<float>());
        const float inv = 1.f / sum;
        const float pscale = pmax > 0.f ? (pmax * inv) / 255.f : 0.f;
        const float pinv = pscale > 0.f ? 1.f / pscale : 0.f;
        for (int ki = lane; ki < nkeys; ki += 32) {
            const float p = so[ki] * inv;
            int v = (int)sycl::round(p * pinv);
            po[ki] = (uint8_t)sycl::max(0, sycl::min(255, v));
        }
        if (lane == 0) {
            ps[grow] = pscale;
        }
    });
}

void out_launch(queue & q, const int32_t * pv, const float * ps, const float * vs, float * out, int T, int n_head,
                int n_kv, int hd) {
    const int M = 3 * T;
    q.parallel_for(range<1>((size_t)T * n_head * hd), [=](sycl::id<1> ii) {
        const size_t idx = (size_t)ii[0];
        const int t = (int)(idx / ((size_t)n_head * hd));
        const int rem = (int)(idx % ((size_t)n_head * hd));
        const int head = rem / hd;
        const int d = rem - head * hd;
        const int kv = head / 3;
        const int qmod = head - kv * 3;
        const int row = kv * M + qmod * T + t;
        out[idx] = (float)pv[(size_t)row * hd + d] * ps[row] * vs[kv];
    });
}

} // namespace

bool ink_attn_xmx_launch(queue & q, const float * qbuf, const sycl::half * kring, const sycl::half * vring,
                         const float * rel, const float * rel_bias, const float * sinks, float * out, int T,
                         int n_head, int n_kv, int hd, int n_rel, int extent, int window, int full, int cap,
                         int pos0, int n_valid, int max_keys, int8_t * q8, float * qs, int8_t * k8, int8_t * v8,
                         float * ks, float * vs, int32_t * qk, uint8_t * p8, float * ps, float * sc, int32_t * pv) {
    dnnl_gemm * D = dnnl_for_queue(q);
    if (!D || T <= 1 || n_head != 3 * n_kv || hd != 128) {
        return false;
    }
    const int pmax = pos0 + n_valid - 1;
    // The earliest query (t=0) needs keys back to pos0-window+1; the common
    // range must start there, not at the latest query's window.
    const int start = full ? 0 : sycl::max(0, pos0 - window + 1);
    const int nkeys_real = pmax - start + 1;
    if (nkeys_real <= 0) {
        return false;
    }
    // A width rounded to 256 keeps the number of oneDNN shapes small while
    // covering long full-attention visits (up to the caller's buffer, 8192).
    const int nkeys = std::min(max_keys, (nkeys_real + 255) & ~255);
    if (nkeys < nkeys_real) {
        return false;
    }
    const int M = 3 * T;
    const float attn_scale = 1.f / std::sqrt((float)hd);
    q_quant_launch(q, qbuf, q8, qs, T, n_head, n_kv, hd);
    kv_scale_launch(q, kring, vring, cap, start, nkeys, n_kv, hd, ks, vs);
    kv_quant_launch(q, kring, vring, cap, start, nkeys, nkeys_real, n_kv, hd, ks, vs, k8, v8);
    for (int kv = 0; kv < n_kv; kv++) {
        if (!D->attn_qk_dim(M, hd, nkeys, q8 + (size_t)kv * M * hd, k8 + (size_t)kv * nkeys * hd,
                            qk + (size_t)kv * M * nkeys)) {
            return false;
        }
    }
    softmax_launch(q, qk, qs, ks, rel, rel_bias, sinks, p8, ps, sc, T, n_head, n_kv, n_rel, extent, window, full,
                   start, nkeys, nkeys_real, pos0, n_valid, attn_scale);
    for (int kv = 0; kv < n_kv; kv++) {
        if (!D->attn_pv_dim(M, nkeys, hd, p8 + (size_t)kv * M * nkeys, v8 + (size_t)kv * nkeys * hd,
                            pv + (size_t)kv * M * hd)) {
            return false;
        }
    }
    out_launch(q, pv, ps, vs, out, T, n_head, n_kv, hd);
    return true;
}

} // namespace si
