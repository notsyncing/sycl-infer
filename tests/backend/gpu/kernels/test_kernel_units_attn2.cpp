// Model-free unit tests for the fused GDN variants, the DFlash draft kernels,
// and the oneDNN int8 prefill attention.
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "dnnl_gemm.h"
#include "kernels.h"
#include "kv_type.h"
#include "quant.h"

using namespace si;
using namespace sycl;

static int g_fail = 0;
static void fail(const char * name, const char * what) {
    std::printf("%-34s FAIL (%s)\n", name, what);
    g_fail++;
}
static void check_f32(const char * name, const std::vector<float> & got, const std::vector<float> & exp, double tol,
                      double floor = 1.0) {
    if (got.size() != exp.size()) return fail(name, "size");
    double maxd = 0, maxv = 0;
    for (size_t i = 0; i < got.size(); i++) {
        maxd = std::max(maxd, (double)std::fabs(got[i] - exp[i]));
        maxv = std::max(maxv, (double)std::fabs(exp[i]));
    }
    const bool ok = maxd <= tol * std::max(floor, maxv);
    std::printf("%-34s n=%-6zu max|exp|=%.5f max|diff|=%.3e %s\n", name, got.size(), maxv, maxd, ok ? "OK" : "FAIL");
    if (!ok) g_fail++;
}
static float sigmoid_(float v) { return 1.0f / (1.0f + std::exp(-v)); }
static float rnd(int i, float scale = 2.0f) {
    const unsigned h = (unsigned)(i * 2654435761u + 1013904223u);
    return ((float)((h >> 8) & 0xffff) / 32768.0f - 1.0f) * scale;
}
template <typename T> static T * dev(queue & q, size_t n) { return malloc_device<T>(n, q); }
template <typename T> static void up(queue & q, T * d, const std::vector<T> & h) {
    q.memcpy(d, h.data(), h.size() * sizeof(T)).wait();
}
template <typename T> static void dn(queue & q, std::vector<T> & h, const T * d) {
    q.memcpy(h.data(), d, h.size() * sizeof(T)).wait();
}

// ---------------------------------------------------------------------------
static void test_gdn_conv(queue & q) {
    const int conv_dim = 384, hk = 128, kernel = 4, tpb = 32, slot = 1, n_slots = 2;
    const float eps = 1e-6f;
    std::vector<float> raw((size_t)tpb * conv_dim), w((size_t)kernel * conv_dim);
    for (size_t i = 0; i < raw.size(); i++) raw[i] = rnd((int)i);
    for (size_t i = 0; i < w.size(); i++) w[i] = rnd((int)i + 300) * 0.1f;
    std::vector<float> st0((size_t)n_slots * 3 * conv_dim), st1 = st0;
    for (size_t i = 0; i < st0.size(); i++) st0[i] = st1[i] = rnd((int)i + 700) * 0.1f;
    step_info info{};
    info.n_rows = 1;
    info.n_real = 1;
    info.tpb = tpb;
    info.pos[0] = 5;
    info.slot[0] = slot;
    info.active[0] = 1;
    info.n_real_row[0] = 1;
    float * d_raw = dev<float>(q, raw.size());
    float * dw = dev<float>(q, w.size());
    float * d_st0 = dev<float>(q, st0.size()), *d_st1 = dev<float>(q, st1.size());
    float * d_o0 = dev<float>(q, raw.size()), *d_o1 = dev<float>(q, raw.size());
    step_info * d_info = dev<step_info>(q, 1);
    up(q, d_raw, raw); up(q, dw, w); up(q, d_st0, st0); up(q, d_st1, st1); up(q, d_info, {info});
    gdn_conv_launch(q, d_raw, d_st0, dw, d_o0, d_info, conv_dim, kernel, hk, 1, eps, 1, 1, 0, tpb, false, false, {});
    conv_l2_launch(q, d_raw, d_st1, dw, d_o1, d_info, conv_dim, kernel, hk, 1, eps, 1, 1, 0, tpb, false);
    std::vector<float> o0(raw.size()), o1(raw.size());
    dn(q, o0, d_o0);
    dn(q, o1, d_o1);
    check_f32("gdn_conv vs conv_l2", o0, o1, 1e-6, 1e-3);

    // the folded state update (one token)
    std::vector<float> es = st0;
    const float * cs = st0.data() + (size_t)slot * 3 * conv_dim;
    float * esw = es.data() + (size_t)slot * 3 * conv_dim;
    for (int i = 0; i < conv_dim; i++) {
        esw[i] = cs[conv_dim + i];
        esw[conv_dim + i] = cs[2 * conv_dim + i];
        esw[2 * conv_dim + i] = raw[i];
    }
    gdn_conv_launch(q, d_raw, d_st0, dw, d_o0, d_info, conv_dim, kernel, hk, 1, eps, 1, 1, 0, tpb, false, true, {});
    std::vector<float> gst(st0.size());
    dn(q, gst, d_st0);
    check_f32("gdn_conv state update", gst, es, 0.0);
    free(d_raw, q); free(dw, q); free(d_st0, q); free(d_st1, q); free(d_o0, q); free(d_o1, q); free(d_info, q);
}

// ---------------------------------------------------------------------------
static void test_gdn_head(queue & q) {
    const int hd = 128, n_head = 2, n_kv = 1, conv_dim = 2 * n_kv * hd + n_head * hd, tpb = 32, slot = 0, n_slots = 1;
    const int n_heads_hd = n_head * hd;
    const float scale = 1.0f / std::sqrt((float)hd), eps = 1e-6f;
    std::vector<float> raw((size_t)tpb * conv_dim), cor((size_t)tpb * conv_dim);
    std::vector<float> alpha((size_t)tpb * n_head), beta((size_t)tpb * n_head), z((size_t)tpb * n_heads_hd);
    std::vector<float> dt(n_head), ssm(n_head), nw(hd), st0((size_t)n_slots * n_head * hd * hd);
    for (size_t i = 0; i < raw.size(); i++) raw[i] = rnd((int)i);
    for (size_t i = 0; i < cor.size(); i++) cor[i] = rnd((int)i + 200);
    for (size_t i = 0; i < alpha.size(); i++) alpha[i] = rnd((int)i + 400) * 0.1f;
    for (size_t i = 0; i < beta.size(); i++) beta[i] = rnd((int)i + 600) * 0.1f;
    for (size_t i = 0; i < z.size(); i++) z[i] = rnd((int)i + 800);
    for (int i = 0; i < n_head; i++) {
        dt[i] = rnd(i + 1000) * 0.1f;
        ssm[i] = -0.1f - 0.05f * i;
    }
    for (int i = 0; i < hd; i++) nw[i] = 0.5f + 0.1f * (i % 5);
    for (size_t i = 0; i < st0.size(); i++) st0[i] = rnd((int)i + 1200) * 0.01f;
    std::vector<float> cst((size_t)n_slots * 3 * conv_dim), cst_ref = cst;
    for (size_t i = 0; i < cst.size(); i++) cst[i] = cst_ref[i] = rnd((int)i + 1500) * 0.1f;

    step_info info{};
    info.n_rows = 1;
    info.n_real = 1;
    info.tpb = tpb;
    info.pos[0] = 0;
    info.slot[0] = slot;
    info.active[0] = 1;
    info.n_real_row[0] = 1;

    float * d_raw = dev<float>(q, raw.size()), *d_cor = dev<float>(q, cor.size());
    float * d_alpha = dev<float>(q, alpha.size()), *d_beta = dev<float>(q, beta.size());
    float * d_dt = dev<float>(q, n_head), *d_ssm = dev<float>(q, n_head), *d_nw = dev<float>(q, hd);
    float * d_z = dev<float>(q, z.size()), *d_st = dev<float>(q, st0.size()), *d_st_ref = dev<float>(q, st0.size());
    float * d_attn = dev<float>(q, (size_t)tpb * n_heads_hd), *d_attn_ref = dev<float>(q, (size_t)tpb * n_heads_hd);
    float * d_merged = dev<float>(q, (size_t)tpb * n_heads_hd), *d_merged_ref = dev<float>(q, (size_t)tpb * n_heads_hd);
    float * d_cst = dev<float>(q, cst.size()), *d_cst_ref = dev<float>(q, cst.size());
    step_info * d_info = dev<step_info>(q, 1);
    up(q, d_raw, raw); up(q, d_cor, cor); up(q, d_alpha, alpha); up(q, d_beta, beta); up(q, d_dt, dt);
    up(q, d_ssm, ssm); up(q, d_nw, nw); up(q, d_z, z); up(q, d_st, st0); up(q, d_st_ref, st0);
    up(q, d_cst, cst); up(q, d_cst_ref, cst_ref); up(q, d_info, {info});

    gdn_head_launch(q, d_raw, d_cst, 4, d_cor, d_alpha, d_dt, d_ssm, d_beta, d_st, d_attn, d_z, d_nw, d_merged,
                    d_info, hd, n_kv, n_head, conv_dim, scale, 1, 0, tpb, 1, {}, true, true, eps, false, 8);
    gdn_launch(q, d_cor, d_alpha, d_dt, d_ssm, d_beta, d_st_ref, d_attn_ref, d_info, hd, n_kv, n_head, conv_dim,
               scale, n_slots, 1, 0, tpb, 1);
    gated_norm_launch(q, d_attn_ref, d_z, d_nw, d_merged_ref, d_info, n_head, hd, eps, 1, 1, 0, false);
    conv_state_update_launch(q, d_raw, d_cst_ref, d_info, conv_dim, 4, 1, 0, tpb, 1, false);

    std::vector<float> attn((size_t)tpb * n_heads_hd), attn_ref(attn.size());
    std::vector<float> merged((size_t)tpb * n_heads_hd), merged_ref(merged.size());
    std::vector<float> gst(st0.size()), gst_ref(st0.size()), gc(cst.size()), gc_ref(cst.size());
    dn(q, attn, d_attn); dn(q, attn_ref, d_attn_ref);
    dn(q, merged, d_merged); dn(q, merged_ref, d_merged_ref);
    dn(q, gst, d_st); dn(q, gst_ref, d_st_ref);
    dn(q, gc, d_cst); dn(q, gc_ref, d_cst_ref);
    // Direct scalar reference for the n_real == 1, C == 4 mapping (the shape
    // both launches use here): state row col0+c, all 128 columns.
    std::vector<float> esca((size_t)tpb * n_heads_hd, 0.f), escs = st0;
    for (int h = 0; h < n_head; h++) {
        const int qk_head = h % n_kv;
        const float A = ssm[h];
        const float bt = sigmoid_(beta[h]);
        const float g = std::exp(A * std::log(1.f + std::exp(alpha[h] + dt[h])));
        for (int col0 = 0; col0 < hd; col0 += 4) {
            for (int c = 0; c < 4; c++) {
                const int row = col0 + c;
                float * sr = &escs[((size_t)h * hd + row) * hd];
                const float * kr = &cor[(size_t)n_kv * hd + (size_t)qk_head * hd]; // k_off = n_kv*hd
                const float * qr = &cor[0];
                double dot = 0, qd = 0;
                for (int j = 0; j < hd; j++) dot += (double)sr[j] * kr[j];
                const float del = (cor[(size_t)2 * n_kv * hd + (size_t)h * hd + row] - g * (float)dot) * bt;
                for (int j = 0; j < hd; j++) sr[j] = g * sr[j] + kr[j] * del;
                for (int j = 0; j < hd; j++) qd += (double)sr[j] * qr[j];
                esca[(size_t)h * hd + row] = (float)qd * scale;
            }
        }
    }
    check_f32("gdn_launch vs scalar", attn_ref, esca, 1e-5, 1e-3);
    check_f32("gdn_head attn", attn, attn_ref, 1e-6, 1e-3);
    check_f32("gdn_head merged", merged, merged_ref, 1e-6, 1e-3);
    check_f32("gdn_head state", gst, gst_ref, 1e-6, 1e-3);
    check_f32("gdn_head conv state", gc, gc_ref, 1e-6, 1e-3);

    // Precomputed GDN coefficients: the conv launch fills beta/gate once per
    // head into scratch and the decode recurrence reads them; both the conv
    // output and the recurrence result must be bit-identical to the fallback.
    {
        std::vector<float> cwv((size_t)4 * conv_dim);
        for (size_t i = 0; i < cwv.size(); i++) cwv[i] = rnd((int)i + 1700) * 0.05f;
        float * d_cw = dev<float>(q, cwv.size());
        float * d_cor_pre = dev<float>(q, cor.size());
        float * d_pbt = dev<float>(q, n_head), *d_pg = dev<float>(q, n_head);
        float * d_st_pre = dev<float>(q, st0.size());
        float * d_attn_pre = dev<float>(q, (size_t)tpb * n_heads_hd);
        up(q, d_cw, cwv);
        up(q, d_st_pre, st0);
        gdn_conv_launch(q, d_raw, d_cst_ref, d_cw, d_cor_pre, d_info, conv_dim, 4, hd, n_kv, eps, 1, 1, 0, tpb,
                        false, false, {}, d_alpha, d_beta, d_dt, d_ssm, d_pbt, d_pg);
        gdn_launch(q, d_cor, d_alpha, d_dt, d_ssm, d_beta, d_st_pre, d_attn_pre, d_info, hd, n_kv, n_head, conv_dim,
                   scale, n_slots, 1, 0, tpb, 1, {}, d_pbt, d_pg);
        std::vector<float> attn_pre((size_t)tpb * n_heads_hd), gst_pre(st0.size());
        dn(q, attn_pre, d_attn_pre);
        dn(q, gst_pre, d_st_pre);
        check_f32("gdn_precomp attn exact", attn_pre, attn_ref, 0.0, 0.0);
        check_f32("gdn_precomp state exact", gst_pre, gst_ref, 0.0, 0.0);
        free(d_cw, q); free(d_cor_pre, q); free(d_pbt, q); free(d_pg, q);
        free(d_st_pre, q); free(d_attn_pre, q);
    }

    free(d_raw, q); free(d_cor, q); free(d_alpha, q); free(d_beta, q); free(d_dt, q); free(d_ssm, q);
    free(d_nw, q); free(d_z, q); free(d_st, q); free(d_st_ref, q); free(d_attn, q); free(d_attn_ref, q);
    free(d_merged, q); free(d_merged_ref, q); free(d_cst, q); free(d_cst_ref, q); free(d_info, q);
}

// ---------------------------------------------------------------------------
static void test_df_rope(queue & q) {
    const int n_rows = 2, n_head = 2, n_kv = 1, hd = 32, n_rot = 32, ring = 4, row_stride = n_head * hd;
    const float base = 10000.f, eps = 1e-6f;
    std::vector<float> qv((size_t)n_rows * row_stride), k((size_t)n_rows * row_stride), v((size_t)n_rows * row_stride);
    std::vector<float> qn(hd), kn(hd);
    for (size_t i = 0; i < qv.size(); i++) qv[i] = rnd((int)i);
    for (size_t i = 0; i < k.size(); i++) k[i] = rnd((int)i + 300);
    for (size_t i = 0; i < v.size(); i++) v[i] = rnd((int)i + 600);
    for (int i = 0; i < hd; i++) {
        qn[i] = 0.5f + 0.1f * (i % 3);
        kn[i] = 0.7f + 0.05f * (i % 5);
    }
    std::vector<float> kp((size_t)ring * n_kv * hd, 0.f), vp((size_t)ring * n_kv * hd, 0.f);
    std::vector<int32_t> pos{5, 7};
    float * d_q = dev<float>(q, qv.size()), *d_k = dev<float>(q, k.size()), *d_v = dev<float>(q, v.size());
    float * d_qn = dev<float>(q, hd), *d_kn = dev<float>(q, hd);
    float * d_kp = dev<float>(q, kp.size()), *d_vp = dev<float>(q, vp.size());
    int32_t * d_pos = dev<int32_t>(q, n_rows);
    up(q, d_q, qv); up(q, d_k, k); up(q, d_v, v); up(q, d_qn, qn); up(q, d_kn, kn); up(q, d_kp, kp); up(q, d_vp, vp);
    up(q, d_pos, pos);
    df_qknorm_rope_store_launch(q, d_q, d_k, d_v, d_qn, d_kn, d_kp, d_vp, d_pos, n_rows, n_head, n_kv, hd, n_rot, base,
                                eps, ring, 4, true, row_stride, true);
    std::vector<float> gq(qv.size()), gk(k.size()), gv(v.size()), gkp(kp.size()), gvp(vp.size());
    dn(q, gq, d_q); dn(q, gk, d_k); dn(q, gv, d_v); dn(q, gkp, d_kp); dn(q, gvp, d_vp);
    std::vector<float> eq = qv, ek = k, ev = v, ekp(kp), evp(vp);
    auto rope = [&](float * h, int p) {
        const int half = n_rot / 2;
        for (int i = 0; i < half; i++) {
            const float ang = (float)p * std::exp2(-2.f * i / (float)n_rot * std::log2(base));
            const float c = std::cos(ang), sn = std::sin(ang);
            const float x0 = h[i], x1 = h[i + half];
            h[i] = x0 * c - x1 * sn;
            h[i + half] = x0 * sn + x1 * c;
        }
    };
    for (int r = 0; r < n_rows; r++) {
        for (int h = 0; h < n_head; h++) {
            float * p = &eq[(size_t)r * row_stride + (size_t)h * hd];
            double ss = 0;
            for (int i = 0; i < hd; i++) ss += (double)p[i] * p[i];
            const float inv = 1.0f / std::sqrt((float)(ss / hd) + eps);
            for (int i = 0; i < hd; i++) p[i] *= inv * qn[i];
            rope(p, pos[r]);
        }
        for (int h = 0; h < n_kv; h++) {
            float * p = &ek[(size_t)r * row_stride + (size_t)h * hd];
            double ss = 0;
            for (int i = 0; i < hd; i++) ss += (double)p[i] * p[i];
            const float inv = 1.0f / std::sqrt((float)(ss / hd) + eps);
            for (int i = 0; i < hd; i++) p[i] *= inv * kn[i];
            rope(p, pos[r]);
            const size_t dst = ((size_t)(pos[r] % ring) * n_kv + h) * hd;
            for (int i = 0; i < hd; i++) ekp[dst + i] = p[i];
            const float * src = &v[(size_t)r * row_stride + (size_t)h * hd];
            for (int i = 0; i < hd; i++) evp[dst + i] = src[i];
        }
    }
    check_f32("df_qknorm_rope q", gq, eq, 1e-5, 1e-3);
    check_f32("df_qknorm_rope k", gk, ek, 1e-5, 1e-3);
    check_f32("df_qknorm_rope kpool", gkp, ekp, 1e-5, 1e-3);
    check_f32("df_qknorm_rope vpool", gvp, evp, 0.0);
    (void)gv; (void)ev;
    free(d_q, q); free(d_k, q); free(d_v, q); free(d_qn, q); free(d_kn, q); free(d_kp, q); free(d_vp, q);
    free(d_pos, q);
}

static void test_df_attn(queue & q) {
    const int n_rows = 2, n_blk = 3, n_head = 2, n_kv = 1, hd = 128, ring = 8, swa = 4, n_splits = 2;
    const int row_stride = n_head * hd, pstride = 2 + hd;
    const float scale = 1.0f / std::sqrt((float)hd);
    std::vector<float> qbuf((size_t)n_rows * row_stride), kp((size_t)ring * n_kv * hd), vp(kp.size());
    for (size_t i = 0; i < qbuf.size(); i++) qbuf[i] = rnd((int)i);
    for (size_t i = 0; i < kp.size(); i++) {
        kp[i] = rnd((int)i + 300);
        vp[i] = rnd((int)i + 600);
    }
    std::vector<int32_t> pos{5};
    const int pos0 = pos[0];
    float * d_q = dev<float>(q, qbuf.size()), *d_kp = dev<float>(q, kp.size()), *d_vp = dev<float>(q, vp.size());
    float * d_part = dev<float>(q, (size_t)n_rows * n_head * n_splits * pstride);
    int32_t * d_pos = dev<int32_t>(q, 1);
    up(q, d_q, qbuf); up(q, d_kp, kp); up(q, d_vp, vp); up(q, d_pos, pos);
    df_attn_launch(q, d_q, d_kp, d_vp, d_part, d_pos, n_rows, n_blk, n_head, n_kv, hd, ring, swa, n_splits, scale, 4,
                   row_stride);
    std::vector<float> part((size_t)n_rows * n_head * n_splits * pstride);
    dn(q, part, d_part);
    std::vector<float> epart(part.size(), 0.f);
    for (int r = 0; r < n_rows; r++) {
        const int p = pos0 + r;
        const int hi = pos0 + n_blk - 1;
        const int lo = std::max(0, p - swa + 1);
        const int nk = hi - lo + 1;
        const int per = (nk + n_splits - 1) / n_splits;
        for (int h = 0; h < n_head; h++) {
            const int kh = h / (n_head / n_kv);
            for (int s = 0; s < n_splits; s++) {
                const int k0 = lo + s * per, k1 = std::min(hi + 1, k0 + per);
                float mx = -INFINITY, ls = 0;
                std::vector<float> acc(hd, 0.f);
                for (int kk = k0; kk < k1; kk++) {
                    const int cell = (kk % ring) * n_kv + kh;
                    float dot = 0;
                    for (int d = 0; d < hd; d++) dot += qbuf[(size_t)r * row_stride + (size_t)h * hd + d] * kp[(size_t)cell * hd + d];
                    dot *= scale;
                    const float nm = std::max(mx, dot);
                    const float corr = std::exp(mx - nm), pw = std::exp(dot - nm);
                    ls = ls * corr + pw;
                    for (int d = 0; d < hd; d++) acc[d] = acc[d] * corr + pw * vp[(size_t)cell * hd + d];
                    mx = nm;
                }
                float * o = &epart[(((size_t)r * n_head + h) * n_splits + s) * pstride];
                o[0] = ls > 0 ? mx : -INFINITY;
                o[1] = ls;
                for (int d = 0; d < hd; d++) o[2 + d] = acc[d];
            }
        }
    }
    check_f32("df_attn partials", part, epart, 1e-5, 1e-3);

    // combine, with and without a sink
    std::vector<float> sinks{n_head, 0.f};
    float * d_out = dev<float>(q, (size_t)n_rows * n_head * hd);
    float * d_sinks = dev<float>(q, n_head);
    up(q, d_sinks, sinks);
    df_attn_combine_launch(q, d_part, d_out, n_rows, n_head, hd, n_splits, d_sinks);
    std::vector<float> out((size_t)n_rows * n_head * hd), eout(out.size());
    dn(q, out, d_out);
    for (int g = 0; g < n_rows * n_head; g++) {
        const float * base = &epart[(size_t)g * n_splits * pstride];
        float mx = -INFINITY;
        for (int s = 0; s < n_splits; s++) mx = std::max(mx, base[(size_t)s * pstride]);
        float ls = 0;
        std::vector<float> acc(hd, 0.f);
        for (int s = 0; s < n_splits; s++) {
            const float * pp = base + (size_t)s * pstride;
            const float wgt = pp[1] > 0 ? std::exp(pp[0] - mx) : 0.f;
            ls += pp[1] * wgt;
            for (int d = 0; d < hd; d++) acc[d] += pp[2 + d] * wgt;
        }
        const float h0 = sinks[g / n_rows];
        const float sink = 1.f / (1.f + std::exp(h0 - mx - std::log(ls)));
        for (int d = 0; d < hd; d++) eout[(size_t)g * hd + d] = (ls > 0 ? acc[d] / ls : 0.f) * sink;
    }
    check_f32("df_attn_combine", out, eout, 1e-6, 1e-3);
    free(d_q, q); free(d_kp, q); free(d_vp, q); free(d_part, q); free(d_pos, q); free(d_out, q); free(d_sinks, q);
}

// ---------------------------------------------------------------------------
static void test_df_sel(queue & q) {
    const int K = 16, rank = 256, n_blk = 3, n_vocab = 8;
    const int row = K + K * K;
    std::vector<int32_t> ids((size_t)n_blk * K);
    for (size_t i = 0; i < ids.size(); i++) ids[i] = (int32_t)((i * 3) % n_vocab);
    std::vector<float> vals((size_t)n_blk * K);
    for (size_t i = 0; i < vals.size(); i++) vals[i] = rnd((int)i) * 0.1f;
    std::vector<float> gate((size_t)n_blk * rank);
    for (size_t i = 0; i < gate.size(); i++) gate[i] = 0.1f + 0.001f * (float)(i % 17);
    std::vector<uint8_t> pv((size_t)n_vocab * (rank / 2)), nv(pv.size());
    std::vector<uint16_t> ps((size_t)(rank / 32) * n_vocab), ns(ps.size()), po(ps.size()), no(ps.size());
    for (size_t i = 0; i < pv.size(); i++) {
        pv[i] = (uint8_t)(i * 37 + 11);
        nv[i] = (uint8_t)(i * 53 + 7);
    }
    for (size_t i = 0; i < ps.size(); i++) {
        ps[i] = ggml_float_to_half(0.01f * (float)(i % 5 + 1));
        ns[i] = ggml_float_to_half(0.02f * (float)(i % 3 + 1));
        po[i] = ggml_float_to_half(-0.01f * (float)(i % 4));
        no[i] = ggml_float_to_half(-0.005f * (float)(i % 2));
    }
    const int32_t anchor = 3;
    float * d_lat = dev<float>(q, (size_t)n_blk * row);
    int32_t * d_ids = dev<int32_t>(q, ids.size());
    float * d_vals = dev<float>(q, vals.size()), *d_gate = dev<float>(q, gate.size());
    uint8_t * d_pv = dev<uint8_t>(q, pv.size()), *d_nv = dev<uint8_t>(q, nv.size());
    uint16_t * d_ps = dev<uint16_t>(q, ps.size()), *d_ns = dev<uint16_t>(q, ns.size());
    uint16_t * d_po = dev<uint16_t>(q, po.size()), *d_no = dev<uint16_t>(q, no.size());
    up(q, d_lat, std::vector<float>((size_t)n_blk * row, -1.f));
    up(q, d_ids, ids); up(q, d_vals, vals); up(q, d_gate, gate);
    up(q, d_pv, pv); up(q, d_nv, nv); up(q, d_ps, ps); up(q, d_ns, ns); up(q, d_po, po); up(q, d_no, no);
    df_sel_launch(q, d_ids, d_vals, d_gate, d_pv, d_ps, d_po, d_nv, d_ns, d_no, d_lat, anchor, n_blk, n_vocab, rank, K);
    std::vector<float> lat((size_t)n_blk * row);
    dn(q, lat, d_lat);

    auto val = [&](const std::vector<uint8_t> & v, const std::vector<uint16_t> & s, const std::vector<uint16_t> & o,
                   int id, int d) {
        const float st = ggml_half_to_float(s[(size_t)(d / 32) * n_vocab + id]);
        const float of = ggml_half_to_float(o[(size_t)(d / 32) * n_vocab + id]);
        const uint8_t by = v[(size_t)id * (rank / 2) + (d >> 1)];
        const int qv = (d & 1) ? (by >> 4) : (by & 0xF);
        return st * (float)qv + of;
    };
    bool ok = true;
    for (int i = 1; i < n_blk; i++) {
        for (int c = 0; c < K; c++) {
            if (lat[(size_t)i * row + c] != (float)ids[(size_t)i * K + c]) ok = false;
        }
        for (int p = 0; p < K; p++) {
            const int32_t ia = (i == 1) ? anchor : ids[(size_t)(i - 1) * K + p];
            for (int c = 0; c < K; c++) {
                const int32_t ib = ids[(size_t)i * K + c];
                double s = 0;
                for (int d = 0; d < rank; d++) {
                    const float a = (ia >= 0 && ia < n_vocab)
                                        ? val(pv, ps, po, ia, d) * gate[(size_t)i * rank + (d & ~3)]
                                        : 0.f;
                    const float b = (ib >= 0 && ib < n_vocab) ? val(nv, ns, no, ib, d) : 0.f;
                    s += (double)a * b;
                }
                s += vals[(size_t)i * K + c];
                const float got = lat[(size_t)i * row + K + p * K + c];
                if (std::fabs(got - (float)s) > 1e-5f * std::max(1.f, std::fabs((float)s))) ok = false;
            }
        }
    }
    std::printf("%-34s %s\n", "df_sel_launch", ok ? "OK" : "FAIL");
    if (!ok) g_fail++;
    free(d_lat, q); free(d_ids, q); free(d_vals, q); free(d_gate, q); free(d_pv, q); free(d_nv, q);
    free(d_ps, q); free(d_ns, q); free(d_po, q); free(d_no, q);
}

// ---------------------------------------------------------------------------
static void test_attn_xmx(queue & q) {
    const int n_head = 2, n_kv = 1, hd = 256, n_rows = 1, n_real = 2, tpb = 32, max_blocks = 2;
    const int pos = 62; // 64 keys
    const float scale = 1.0f / std::sqrt((float)hd);
    dnnl_gemm dg(q);
    dnnl_register_queue(q, &dg);
    kv_dtype_set_kv(kv_dtype_t::i8, kv_dtype_t::i8);
    // i8 pool: [block][kv head][token][hd] + a f16 scale per 32 values
    const size_t pool = (size_t)max_blocks * n_kv * 32 * hd;
    std::vector<int8_t> kp(pool), vp(pool);
    std::vector<uint16_t> ksc(pool / 32), vsc(pool / 32);
    for (size_t i = 0; i < pool; i++) {
        kp[i] = (int8_t)((int)(i * 7) % 255 - 127);
        vp[i] = (int8_t)((int)(i * 11) % 255 - 127);
    }
    for (size_t i = 0; i < ksc.size(); i++) {
        ksc[i] = ggml_float_to_half(0.01f);
        vsc[i] = ggml_float_to_half(0.01f);
    }
    std::vector<float> qbuf((size_t)n_real * (n_head * 2 * hd));
    for (size_t i = 0; i < qbuf.size(); i++) qbuf[i] = rnd((int)i);
    step_info info{};
    info.n_rows = n_rows;
    info.n_real = n_real;
    info.tpb = tpb;
    info.pos[0] = pos;
    info.slot[0] = 0;
    info.active[0] = 1;
    info.n_real_row[0] = n_real;
    int8_t * d_kp = dev<int8_t>(q, pool), *d_vp = dev<int8_t>(q, pool);
    uint16_t * d_ksc = dev<uint16_t>(q, ksc.size()), *d_vsc = dev<uint16_t>(q, vsc.size());
    float * d_q = dev<float>(q, qbuf.size());
    float * d_o = dev<float>(q, (size_t)n_real * n_head * hd);
    float * d_c = dev<float>(q, (size_t)n_real * n_head * hd);
    int32_t * d_tab = dev<int32_t>(q, max_blocks);
    // attn_xmx reads info->active/row_nr on the HOST to size its query tile,
    // so step_info is host USM here (the engine allocates it that way).
    step_info * d_info = malloc_host<step_info>(1, q);
    *d_info = info;
    up(q, d_kp, kp); up(q, d_vp, vp); up(q, d_ksc, ksc); up(q, d_vsc, vsc); up(q, d_q, qbuf);
    up(q, d_tab, std::vector<int32_t>{0, 1});
    float * d_p = dev<float>(q, (size_t)n_real * n_head * 1 * (2 + hd));
    const bool ok = attn_xmx_launch(q, d_q, nullptr, d_kp, d_vp, d_p, d_tab, n_head, n_kv, hd, 1, d_info, scale,
                                    max_blocks, n_rows, n_real, d_o, d_ksc, d_vsc);
    if (!ok) {
        fail("attn_xmx_launch", "declined for an in-scope i8 call");
    } else {
        attn_launch(q, d_q, nullptr, d_kp, d_vp, d_c, d_tab, n_head, n_kv, hd, 1, d_info, scale, max_blocks, n_rows,
                    n_real, d_c, -1, d_ksc, d_vsc);
        std::vector<float> g((size_t)n_real * n_head * hd), e(g.size());
        dn(q, g, d_o);
        dn(q, e, d_c);
        check_f32("attn_xmx vs classic", g, e, 1e-2, 1e-2);
    }
    free(d_kp, q); free(d_vp, q); free(d_ksc, q); free(d_vsc, q); free(d_q, q); free(d_o, q); free(d_c, q);
    free(d_tab, q); free(d_info, q); free(d_p, q);
    dnnl_register_queue(q, nullptr);
}

// ---------------------------------------------------------------------------
// f16 8:1 GQA prefill path (key-per-lane, head-grouped) vs the classic kernel.
// Covers paged tables that are not identity, non-multiple-of-32 key ranges
// (block tails), partial rows (n_real_row < n_real), empty splits (n_splits >
// n_kv), an inactive row, and gate-less (qgate=1) qbuffers.
static void test_attn_gqa8(queue & q) {
    const int n_head = 16, n_kv = 2, hd = 256, tpb = 32;
    const int max_blocks = 4, n_slots = 4, n_rows = 4, n_real = 7;
    const int qgate = 2;
    const float scale = 1.0f / std::sqrt((float)hd);
    // Force the auto path on for this check even if the caller's A/B env is 0.
    setenv("PF_Q4_ATTN_G8", "1", 1);
    kv_dtype_set_kv(kv_dtype_t::f16, kv_dtype_t::f16);
    // Paged f16 pool: [block][kv head][token][head_dim].
    const size_t pool = (size_t)max_blocks * n_kv * kBlockSize * hd;
    std::vector<sycl::half> kh(pool), vh(pool);
    for (size_t i = 0; i < pool; i++) {
        kh[i] = sycl::half(rnd((int)i) * 0.25f);
        vh[i] = sycl::half(rnd((int)i + 5000) * 0.25f);
    }
    std::vector<float> qh((size_t)n_rows * tpb * n_head * qgate * hd);
    for (size_t i = 0; i < qh.size(); i++) qh[i] = rnd((int)i + 90000) * 1.5f;
    // Non-identity block maps per slot (also proves table[slot] is honoured).
    const int32_t perms[4][4] = {{2, 0, 3, 1}, {1, 3, 0, 2}, {3, 2, 1, 0}, {0, 1, 2, 3}};
    std::vector<int32_t> tab((size_t)n_slots * max_blocks);
    for (int sl = 0; sl < n_slots; sl++) {
        for (int b = 0; b < max_blocks; b++) tab[(size_t)sl * max_blocks + b] = perms[sl][b];
    }
    step_info info{};
    info.n_rows = n_rows;
    info.n_real = n_real;
    info.tpb = tpb;
    for (int r = 0; r < n_rows; r++) {
        info.slot[r] = r;
        info.active[r] = r < 3 ? 1 : 0;
        info.n_real_row[r] = r == 0 ? n_real : (r == 1 ? 5 : (r == 2 ? 3 : n_real));
        info.pos[r] = r == 0 ? 70 : (r == 1 ? 33 : (r == 2 ? 0 : 5));
    }
    sycl::half * d_kp = dev<sycl::half>(q, pool), *d_vp = dev<sycl::half>(q, pool);
    float * d_q = dev<float>(q, qh.size());
    int32_t * d_tab = dev<int32_t>(q, tab.size());
    step_info * d_info = dev<step_info>(q, 1);
    q.memcpy(d_kp, kh.data(), pool * sizeof(sycl::half));
    q.memcpy(d_vp, vh.data(), pool * sizeof(sycl::half));
    q.memcpy(d_q, qh.data(), qh.size() * sizeof(float));
    q.memcpy(d_tab, tab.data(), tab.size() * sizeof(int32_t));
    q.memcpy(d_info, &info, sizeof(info)).wait();
    const size_t out_elems = (size_t)n_rows * tpb * n_head * hd;

    auto run_pair = [&](const char * label, int nsp, bool use_gate) {
        const size_t part_elems = (size_t)n_rows * tpb * n_head * nsp * (2 + hd);
        float * p0 = dev<float>(q, part_elems), *p1 = dev<float>(q, part_elems);
        float * o0 = dev<float>(q, out_elems), *o1 = dev<float>(q, out_elems);
        q.memset(p0, 0, part_elems * 4); q.memset(p1, 0, part_elems * 4);
        q.memset(o0, 0, out_elems * 4); q.memset(o1, 0, out_elems * 4);
        const float * gate = use_gate ? d_q : nullptr;
        attn_launch(q, d_q, gate, d_kp, d_vp, p0, d_tab, n_head, n_kv, hd, nsp, d_info, scale, max_blocks, n_rows,
                    n_real, nullptr, 0);
        attn_launch(q, d_q, gate, d_kp, d_vp, p1, d_tab, n_head, n_kv, hd, nsp, d_info, scale, max_blocks, n_rows,
                    n_real, nullptr, -1);
        attn_combine_launch(q, p0, gate, o0, d_info, n_head, hd, nsp, n_rows, n_real);
        attn_combine_launch(q, p1, gate, o1, d_info, n_head, hd, nsp, n_rows, n_real);
        std::vector<float> h0(part_elems), h1(part_elems), y0(out_elems), y1(out_elems);
        q.memcpy(h0.data(), p0, part_elems * 4);
        q.memcpy(h1.data(), p1, part_elems * 4);
        q.memcpy(y0.data(), o0, out_elems * 4);
        q.memcpy(y1.data(), o1, out_elems * 4).wait();
        // nsp=1 has the same per-token key range, so the partials must agree
        // within f32 association rounding. For nsp>1 the WG-uniform split
        // boundary is a different partition of the same causal keys (combine
        // is exact); the output comparison below covers it.
        double maxd = 0, maxrel = 0;
        bool bad = false;
        for (int r = 0; r < n_rows; r++) {
            if (!info.active[r] || nsp != 1) {
                continue;
            }
            for (int t = 0; t < info.n_real_row[r]; t++) {
                const size_t row = (size_t)r * tpb + t;
                for (int h = 0; h < n_head; h++) {
                    for (int s = 0; s < nsp; s++) {
                        const size_t base = ((row * n_head + h) * nsp + s) * (size_t)(2 + hd);
                        for (int i = 0; i < 2 + hd; i++) {
                            const float a = h0[base + i], b = h1[base + i];
                            if (a == b) continue;
                            if (std::isinf(a) || std::isinf(b) || std::isnan(a) || std::isnan(b)) {
                                bad = true;
                                continue;
                            }
                            const double d = std::fabs((double)a - (double)b);
                            maxd = std::max(maxd, d);
                            maxrel = std::max(maxrel, d / std::max(1.0, (double)std::fabs(a)));
                            if (d > 2e-4 * std::max(1.0, (double)std::fabs(a))) bad = true;
                        }
                    }
                }
            }
        }
        double ymax = 0;
        for (int r = 0; r < 3; r++) {
            for (int t = 0; t < info.n_real_row[r]; t++) {
                const size_t row = (size_t)r * tpb + t;
                for (int h = 0; h < n_head; h++) {
                    for (int d = 0; d < hd; d++) {
                        const size_t i = (row * n_head + h) * hd + d;
                        const double dd = std::fabs((double)y0[i] - (double)y1[i]);
                        ymax = std::max(ymax, dd);
                        if (dd > 2e-4 * std::max(1.0, (double)std::fabs(y0[i]))) bad = true;
                    }
                }
            }
        }
        // Inactive row partials: m=-inf, l=0, acc=0 (classic invalid branch).
        for (int t = 0; t < n_real; t++) {
            const size_t row = (size_t)3 * tpb + t;
            for (int h = 0; h < n_head; h++) {
                for (int s = 0; s < nsp; s++) {
                    const size_t base = ((row * n_head + h) * nsp + s) * (size_t)(2 + hd);
                    if (!std::isinf(h1[base]) || h1[base] > 0.f || h1[base + 1] != 0.f) bad = true;
                    for (int i = 2; i < 2 + hd; i++) {
                        if (h1[base + i] != 0.f) bad = true;
                    }
                }
            }
        }
        std::printf("%-34s part max|diff|=%.3e rel=%.3e out max|diff|=%.3e %s\n", label, maxd, maxrel, ymax,
                    bad ? "FAIL" : "OK");
        if (bad) g_fail++;
        free(p0, q); free(p1, q); free(o0, q); free(o1, q);
    };
    run_pair("attn_gqa8 nsp1 gate", 1, true);
    run_pair("attn_gqa8 nsp2 gate", 2, true);
    run_pair("attn_gqa8 nsp3 gate", 3, true);
    run_pair("attn_gqa8 nsp2 nogate", 2, false);

    free(d_kp, q); free(d_vp, q); free(d_q, q); free(d_tab, q); free(d_info, q);
    kv_dtype_set_kv(kv_dtype_t::i8, kv_dtype_t::i8);
}

// ---------------------------------------------------------------------------
// PF_ATTN_F16V2: opt-in f16 classic-kernel variant (classic d0/d1 dot layout,
// native exp, fma new-max rescale) must match the classic vectorized kernel on
// the same f16 paged KV.  Covers a
// non-identity block map, causal paged positions, multiple splits, the fused
// n_splits==1 output path, gate and no-gate q buffers, and an inactive row.
static void test_attn_f16_v2(queue & q) {
    const int n_head = 16, n_kv = 2, hd = 256, tpb = 32, max_blocks = 4, n_slots = 3;
    const int n_rows = 3, n_real = 6;
    const int qgate = 2;
    const float scale = 1.0f / std::sqrt((float)hd);
    kv_dtype_set_kv(kv_dtype_t::f16, kv_dtype_t::f16);
    const size_t pool = (size_t)max_blocks * n_kv * kBlockSize * hd;
    std::vector<sycl::half> kh(pool), vh(pool);
    for (size_t i = 0; i < pool; i++) {
        kh[i] = sycl::half(rnd((int)i) * 0.25f);
        vh[i] = sycl::half(rnd((int)i + 5000) * 0.25f);
    }
    std::vector<float> qh((size_t)n_rows * tpb * n_head * qgate * hd);
    for (size_t i = 0; i < qh.size(); i++) qh[i] = rnd((int)i + 90000) * 1.5f;
    const int32_t perms[3][4] = {{2, 0, 3, 1}, {1, 3, 0, 2}, {3, 2, 1, 0}};
    std::vector<int32_t> tab((size_t)n_slots * max_blocks);
    for (int sl = 0; sl < n_slots; sl++) {
        for (int b = 0; b < max_blocks; b++) tab[(size_t)sl * max_blocks + b] = perms[sl][b];
    }
    step_info info{};
    info.n_rows = n_rows;
    info.n_real = n_real;
    info.tpb = tpb;
    for (int r = 0; r < n_rows; r++) {
        info.slot[r] = r;
        info.active[r] = r < 2 ? 1 : 0;
        info.n_real_row[r] = r == 0 ? n_real : (r == 1 ? 4 : n_real);
        info.pos[r] = r == 0 ? 70 : (r == 1 ? 35 : 9);
    }
    sycl::half * d_kp = dev<sycl::half>(q, pool), *d_vp = dev<sycl::half>(q, pool);
    float * d_q = dev<float>(q, qh.size());
    int32_t * d_tab = dev<int32_t>(q, tab.size());
    step_info * d_info = dev<step_info>(q, 1);
    q.memcpy(d_kp, kh.data(), pool * sizeof(sycl::half));
    q.memcpy(d_vp, vh.data(), pool * sizeof(sycl::half));
    q.memcpy(d_q, qh.data(), qh.size() * sizeof(float));
    q.memcpy(d_tab, tab.data(), tab.size() * sizeof(int32_t));
    q.memcpy(d_info, &info, sizeof(info)).wait();
    const size_t out_elems = (size_t)n_rows * tpb * n_head * hd;

    auto compare = [&](const char * label, const std::vector<float> & a, const std::vector<float> & b) {
        double maxd = 0, maxrel = 0;
        bool bad = false;
        for (size_t i = 0; i < a.size(); i++) {
            if (a[i] == b[i]) continue;
            if (std::isinf(a[i]) || std::isinf(b[i]) || std::isnan(a[i]) || std::isnan(b[i])) {
                bad = true;
                continue;
            }
            const double d = std::fabs((double)a[i] - (double)b[i]);
            const double rel = d / std::max(1.0, (double)std::fabs(a[i]));
            maxd = std::max(maxd, d);
            maxrel = std::max(maxrel, rel);
            if (d > 5e-4 * std::max(1.0, (double)std::fabs(a[i]))) bad = true;
        }
        std::printf("%-34s max|diff|=%.3e rel=%.3e %s\n", label, maxd, maxrel, bad ? "FAIL" : "OK");
        if (bad) g_fail++;
    };
    auto compare_exact = [&](const char * label, const std::vector<float> & a, const std::vector<float> & b) {
        size_t bad = 0;
        float maxd = 0.f;
        for (size_t i = 0; i < a.size(); i++) {
            if (a[i] == b[i]) continue;
            if (std::isnan(a[i]) && std::isnan(b[i])) continue;
            bad++;
            maxd = std::max(maxd, std::fabs(a[i] - b[i]));
        }
        std::printf("%-34s max|diff|=%.3e %s\n", label, maxd, bad ? "FAIL" : "OK");
        if (bad) g_fail++;
    };

    auto run_case = [&](const char * label, int nsp, bool use_gate, bool fused) {
        const size_t part_elems = (size_t)n_rows * tpb * n_head * nsp * (2 + hd);
        float * p0 = dev<float>(q, part_elems), *p1 = dev<float>(q, part_elems), *p2 = dev<float>(q, part_elems);
        float * o0 = dev<float>(q, out_elems), *o1 = dev<float>(q, out_elems), *o2 = dev<float>(q, out_elems);
        q.memset(p0, 0, part_elems * 4); q.memset(p1, 0, part_elems * 4); q.memset(p2, 0, part_elems * 4);
        q.memset(o0, 0, out_elems * 4); q.memset(o1, 0, out_elems * 4); q.memset(o2, 0, out_elems * 4);
        const float * gate = use_gate ? d_q : nullptr;
        auto call = [&](float * part, float * out, int mode) {
            if (mode == 0) unsetenv("PF_ATTN_F16V2");
            else { char v[4]; std::snprintf(v, sizeof(v), "%d", mode); setenv("PF_ATTN_F16V2", v, 1); }
            attn_launch(q, d_q, gate, d_kp, d_vp, part, d_tab, n_head, n_kv, hd, nsp, d_info, scale, max_blocks,
                        n_rows, n_real, fused ? out : nullptr, 0);
            if (!fused) attn_combine_launch(q, part, gate, out, d_info, n_head, hd, nsp, n_rows, n_real);
        };
        call(p0, o0, 0);
        unsetenv("PF_ATTN_F16V2");
        std::vector<float> h0(part_elems), y0(out_elems);
        q.memcpy(h0.data(), p0, part_elems * 4);
        q.memcpy(y0.data(), o0, out_elems * 4).wait();
        call(p1, o1, 1);
        call(p2, o2, 2);
        unsetenv("PF_ATTN_F16V2");
        std::vector<float> h1(part_elems), y1(out_elems), h2(part_elems), y2(out_elems);
        q.memcpy(h1.data(), p1, part_elems * 4);
        q.memcpy(y1.data(), o1, out_elems * 4);
        q.memcpy(h2.data(), p2, part_elems * 4);
        q.memcpy(y2.data(), o2, out_elems * 4).wait();
        char lab[96];
        if (!fused) {
            std::snprintf(lab, sizeof(lab), "%s part v2", label);
            compare(lab, h0, h1);
            std::snprintf(lab, sizeof(lab), "%s part v2 exact", label);
            compare_exact(lab, h0, h2);
        }
        std::snprintf(lab, sizeof(lab), "%s out v2", label);
        compare(lab, y0, y1);
        std::snprintf(lab, sizeof(lab), "%s out v2 exact", label);
        compare_exact(lab, y0, y2);
        // PF_ATTN_ORDER=1 permutes the warp grid to make the GQA head group
        // adjacent; the exact kernel must stay bit-identical.
        setenv("PF_ATTN_F16V2", "2", 1);
        setenv("PF_ATTN_ORDER", "1", 1);
        attn_launch(q, d_q, gate, d_kp, d_vp, p1, d_tab, n_head, n_kv, hd, nsp, d_info, scale, max_blocks,
                    n_rows, n_real, fused ? o1 : nullptr, 0);
        if (!fused) attn_combine_launch(q, p1, gate, o1, d_info, n_head, hd, nsp, n_rows, n_real);
        unsetenv("PF_ATTN_ORDER");
        unsetenv("PF_ATTN_F16V2");
        std::vector<float> ho(part_elems), yo(out_elems);
        q.memcpy(ho.data(), p1, part_elems * 4);
        q.memcpy(yo.data(), o1, out_elems * 4).wait();
        if (!fused) {
            std::snprintf(lab, sizeof(lab), "%s part order exact", label);
            compare_exact(lab, h0, ho);
        }
        std::snprintf(lab, sizeof(lab), "%s out order exact", label);
        compare_exact(lab, y0, yo);
        free(p0, q); free(p1, q); free(p2, q);
        free(o0, q); free(o1, q); free(o2, q);
    };

    run_case("f16v2 nsp2 gate", 2, true, false);
    run_case("f16v2 nsp3 gate", 3, true, false);
    run_case("f16v2 nsp2 nogate", 2, false, false);
    run_case("f16v2 fused gate", 1, true, true);
    run_case("f16v2 fused nogate", 1, false, true);

    free(d_kp, q); free(d_vp, q); free(d_q, q); free(d_tab, q); free(d_info, q);

    // Large-position multi-row case matching the mode-2 prefill geometry:
    // 20 rows x 32 tokens, pos[r] = r*32 (positions up to 640), 32 paged
    // blocks in a non-identity permutation.
    {
        const int ROWS = 20, TPB = 32, NREAL = 32, MB = 32, NSP = 2;
        const size_t lpool = (size_t)MB * n_kv * kBlockSize * hd;
        std::vector<sycl::half> lkh(lpool), lvh(lpool);
        for (size_t i = 0; i < lpool; i++) {
            lkh[i] = sycl::half(rnd((int)(i & 0x7fffffff)) * 0.25f);
            lvh[i] = sycl::half(rnd((int)((i + 7000) & 0x7fffffff)) * 0.25f);
        }
        const size_t lq = (size_t)ROWS * TPB * n_head * qgate * hd;
        std::vector<float> lqh(lq);
        for (size_t i = 0; i < lq; i++) lqh[i] = rnd((int)((i + 90000) & 0x7fffffff)) * 1.5f;
        std::vector<int32_t> ltab(MB);
        for (int b = 0; b < MB; b++) ltab[b] = (b * 7 + 3) & (MB - 1);
        step_info linfo{};
        linfo.n_rows = ROWS;
        linfo.n_real = NREAL;
        linfo.tpb = TPB;
        for (int r = 0; r < ROWS; r++) {
            linfo.slot[r] = 0;
            linfo.active[r] = 1;
            linfo.n_real_row[r] = TPB;
            linfo.pos[r] = r * TPB;
        }
        sycl::half * lkp = dev<sycl::half>(q, lpool), *lvp = dev<sycl::half>(q, lpool);
        float * lqb = dev<float>(q, lq);
        int32_t * ltb = dev<int32_t>(q, ltab.size());
        step_info * linf = dev<step_info>(q, 1);
        up(q, lkp, lkh); up(q, lvp, lvh); up(q, lqb, lqh); up(q, ltb, ltab);
        q.memcpy(linf, &linfo, sizeof(linfo)).wait();
        const size_t lout = (size_t)ROWS * TPB * n_head * hd;
        const size_t lpart = (size_t)ROWS * TPB * n_head * NSP * (2 + hd);
        float * lp0 = dev<float>(q, lpart), *lp1 = dev<float>(q, lpart), *lp2 = dev<float>(q, lpart);
        float * lo0 = dev<float>(q, lout), *lo1 = dev<float>(q, lout), *lo2 = dev<float>(q, lout);
        q.memset(lp0, 0, lpart * 4); q.memset(lp1, 0, lpart * 4); q.memset(lp2, 0, lpart * 4);
        q.memset(lo0, 0, lout * 4); q.memset(lo1, 0, lout * 4); q.memset(lo2, 0, lout * 4);
        unsetenv("PF_ATTN_F16V2");
        attn_launch(q, lqb, lqb, lkp, lvp, lp0, ltb, n_head, n_kv, hd, NSP, linf, scale, MB, ROWS, NREAL, nullptr, 0);
        attn_combine_launch(q, lp0, lqb, lo0, linf, n_head, hd, NSP, ROWS, NREAL);
        setenv("PF_ATTN_F16V2", "1", 1);
        attn_launch(q, lqb, lqb, lkp, lvp, lp1, ltb, n_head, n_kv, hd, NSP, linf, scale, MB, ROWS, NREAL, nullptr, 0);
        attn_combine_launch(q, lp1, lqb, lo1, linf, n_head, hd, NSP, ROWS, NREAL);
        setenv("PF_ATTN_F16V2", "2", 1);
        attn_launch(q, lqb, lqb, lkp, lvp, lp2, ltb, n_head, n_kv, hd, NSP, linf, scale, MB, ROWS, NREAL, nullptr, 0);
        attn_combine_launch(q, lp2, lqb, lo2, linf, n_head, hd, NSP, ROWS, NREAL);
        unsetenv("PF_ATTN_F16V2");
        std::vector<float> lh0(lpart), lh1(lpart), lh2(lpart), ly0(lout), ly1(lout), ly2(lout);
        q.memcpy(lh0.data(), lp0, lpart * 4); q.memcpy(lh1.data(), lp1, lpart * 4); q.memcpy(lh2.data(), lp2, lpart * 4);
        q.memcpy(ly0.data(), lo0, lout * 4); q.memcpy(ly1.data(), lo1, lout * 4); q.memcpy(ly2.data(), lo2, lout * 4).wait();
        compare("f16v2 large part", lh0, lh1);
        compare("f16v2 large out", ly0, ly1);
        compare_exact("f16v2 large part exact", lh0, lh2);
        compare_exact("f16v2 large out exact", ly0, ly2);
        free(lkp, q); free(lvp, q); free(lqb, q); free(ltb, q); free(linf, q);
        free(lp0, q); free(lp1, q); free(lp2, q); free(lo0, q); free(lo1, q); free(lo2, q);
    }
    kv_dtype_set_kv(kv_dtype_t::i8, kv_dtype_t::i8);
}

// ---------------------------------------------------------------------------
// gdn_launch chunked-prefill l16 path: staged v/beta/g, q/k load split, WPW
// variants and the prefix-cache snapshot template must agree with the scalar
// reference, and the staged/width/snapshot arms must be bit-identical to the
// unstaged l16 arm (same arithmetic order).
static void test_gdn_prefill(queue & q) {
    const int hd = 128, n_head = 2, n_kv = 1, conv_dim = 2 * n_kv * hd + n_head * hd;
    const int T = 32, tpb = 32, slot = 0, n_slots = 1;
    const int n_heads_hd = n_head * hd;
    const float scale = 1.0f / std::sqrt((float)hd), eps = 1e-6f;
    std::vector<float> conv((size_t)T * conv_dim), alpha((size_t)T * n_head), beta((size_t)T * n_head);
    std::vector<float> dt(n_head), ssm(n_head), state((size_t)n_slots * n_head * hd * hd);
    std::vector<float> pbt((size_t)T * n_head), pg((size_t)T * n_head);
    for (size_t i = 0; i < conv.size(); i++) conv[i] = rnd((int)i + 25000) * 0.05f;
    for (size_t i = 0; i < alpha.size(); i++) alpha[i] = rnd((int)i + 26000) * 0.3f - 0.5f;
    for (size_t i = 0; i < beta.size(); i++) beta[i] = rnd((int)i + 27000) * 0.3f;
    for (int i = 0; i < n_head; i++) {
        dt[i] = rnd(i + 28000) * 0.1f;
        ssm[i] = -0.1f - 0.05f * i;
    }
    for (size_t i = 0; i < state.size(); i++) state[i] = rnd((int)i + 29000) * 0.02f;
    for (int t = 0; t < T; t++) {
        for (int h = 0; h < n_head; h++) {
            const float bv = beta[(size_t)t * n_head + h];
            const float bt = sigmoid_(bv);
            const float sp = std::log(1.0f + std::exp(alpha[(size_t)t * n_head + h] + dt[h]));
            const float g = std::exp(ssm[h] * sp);
            pbt[(size_t)t * n_head + h] = bt;
            pg[(size_t)t * n_head + h] = g;
        }
    }
    // float scalar reference in the kernel's exact per-token order
    std::vector<float> ref((size_t)T * n_heads_hd, 0.f), ref_state = state;
    for (int h = 0; h < n_head; h++) {
        const int qh = h % n_kv;
        for (int row = 0; row < hd; row++) {
            float * sr = &ref_state[((size_t)h * hd + row) * hd];
            for (int t = 0; t < T; t++) {
                const float * qp = &conv[(size_t)t * conv_dim + qh * hd];
                const float * kp = &conv[(size_t)t * conv_dim + n_kv * hd + qh * hd];
                float kv = 0.f;
                for (int j = 0; j < hd; j++) kv += sr[j] * kp[j];
                const float v = conv[(size_t)t * conv_dim + 2 * n_kv * hd + h * hd + row];
                const float bt = pbt[(size_t)t * n_head + h];
                const float g = pg[(size_t)t * n_head + h];
                const float del = (v - g * kv) * bt;
                float at = 0.f;
                for (int j = 0; j < hd; j++) {
                    sr[j] = g * sr[j] + kp[j] * del;
                    at += sr[j] * qp[j];
                }
                ref[(size_t)t * n_heads_hd + h * hd + row] = at * scale;
            }
        }
    }
    float * d_conv = dev<float>(q, conv.size());
    float * d_alpha = dev<float>(q, alpha.size()), *d_beta = dev<float>(q, beta.size());
    float * d_dt = dev<float>(q, n_head), *d_ssm = dev<float>(q, n_head);
    float * d_st = dev<float>(q, state.size()), *d_out = dev<float>(q, (size_t)T * n_heads_hd);
    float * d_pbt = dev<float>(q, pbt.size()), *d_pg = dev<float>(q, pg.size());
    float * d_snap = dev<float>(q, state.size());
    step_info info{};
    info.n_rows = 1;
    info.n_real = T;
    info.tpb = tpb;
    info.pos[0] = 0;
    info.slot[0] = slot;
    info.active[0] = 1;
    info.n_real_row[0] = T;
    info.mtp_dt = 0;
    info.mtp_dry = 0;
    for (int i = 0; i < kPcMapLen; i++) info.pc_row_slot[i] = -1;
    info.pc_row_slot[1] = 0; // T=32 completes block boundary 1
    step_info * d_info = dev<step_info>(q, 1);
    up(q, d_conv, conv); up(q, d_alpha, alpha); up(q, d_beta, beta); up(q, d_dt, dt); up(q, d_ssm, ssm);
    up(q, d_pbt, pbt); up(q, d_pg, pg);
    up(q, d_info, {info});
    auto run = [&](const char * l16, const char * stage, const char * pwpw, bool use_pre, bool use_pc,
                   std::vector<float> & out_attn, std::vector<float> & out_state, std::vector<float> * out_snap) {
        setenv("PF_GDN_PF_L16", l16, 1);
        setenv("PF_GDN_PF_STAGE", stage, 1);
        if (pwpw) setenv("PF_GDN_PF_WPW", pwpw, 1); else unsetenv("PF_GDN_PF_WPW");
        step_info hi = info;
        hi.pc_active = use_pc ? 1 : 0;
        up(q, d_info, {hi});
        q.memcpy(d_st, state.data(), state.size() * 4).wait();
        if (use_pc) q.memset(d_snap, 0, state.size() * 4);
        pc_snap snap{};
        if (use_pc) {
            snap.base = d_snap;
            snap.stride = (int64_t)n_head * hd * hd;
            snap.layer_off = 0;
            snap.gdn_per = (int32_t)(n_head * hd * hd);
            snap.conv_per = 0;
            snap.cap_floats = (int64_t)n_head * hd * hd;
        }
        gdn_launch(q, d_conv, d_alpha, d_dt, d_ssm, d_beta, d_st, d_out, d_info, hd, n_kv, n_head, conv_dim, scale,
                   n_slots, 1, 0, tpb, T, snap, use_pre ? d_pbt : nullptr, use_pre ? d_pg : nullptr, false, eps);
        q.wait();
        out_attn.resize((size_t)T * n_heads_hd);
        out_state.resize(state.size());
        dn(q, out_attn, d_out);
        dn(q, out_state, d_st);
        if (out_snap) {
            out_snap->resize(state.size());
            dn(q, *out_snap, d_snap);
        }
    };
    std::vector<float> base_a, base_s, a, st, sn;
    run("1", "1", nullptr, true, false, base_a, base_s, nullptr);
    check_f32("gdn_pf l16 vs scalar", base_a, ref, 2e-4, 1e-3);
    check_f32("gdn_pf l16 state vs scalar", base_s, ref_state, 2e-4, 1e-3);
    // Staged off and each legal work-group width keep bit-identical arithmetic.
    run("1", "0", nullptr, true, false, a, st, nullptr);
    check_f32("gdn_pf stage0 exact", a, base_a, 0.0, 0.0);
    check_f32("gdn_pf stage0 state exact", st, base_s, 0.0, 0.0);
    const size_t max_wg = q.get_device().get_info<sycl::info::device::max_work_group_size>();
    const int widths[3] = {8, 16, 32};
    for (int w : widths) {
        if ((size_t)w * 32 > max_wg) continue;
        char buf[8];
        std::snprintf(buf, sizeof(buf), "%d", w);
        run("1", "1", buf, true, false, a, st, nullptr);
        std::string nm = std::string("gdn_pf wpw") + buf + " exact";
        check_f32(nm.c_str(), a, base_a, 0.0, 0.0);
        check_f32((nm + " state").c_str(), st, base_s, 0.0, 0.0);
    }
    // Prefix-cache snapshot template: same output/state, snapshot == final state.
    run("1", "1", nullptr, true, true, a, st, &sn);
    check_f32("gdn_pf pc exact", a, base_a, 0.0, 0.0);
    check_f32("gdn_pf pc state exact", st, base_s, 0.0, 0.0);
    check_f32("gdn_pf pc snapshot", sn, base_s, 0.0, 0.0);
    // Old shared-SLM fallback (PF_GDN_PF_L16=0) and the no-precomp arm.
    run("0", "1", nullptr, true, false, a, st, nullptr);
    check_f32("gdn_pf l16=0 fallback", a, ref, 2e-4, 1e-3);
    check_f32("gdn_pf l16=0 fallback state", st, ref_state, 2e-4, 1e-3);
    run("1", "1", nullptr, false, false, a, st, nullptr);
    check_f32("gdn_pf no-precomp", a, ref, 2e-4, 1e-3);
    check_f32("gdn_pf no-precomp state", st, ref_state, 2e-4, 1e-3);
    setenv("PF_GDN_PF_L16", "1", 1);
    setenv("PF_GDN_PF_STAGE", "1", 1);
    unsetenv("PF_GDN_PF_WPW");
    free(d_conv, q); free(d_alpha, q); free(d_beta, q); free(d_dt, q); free(d_ssm, q);
    free(d_st, q); free(d_out, q); free(d_pbt, q); free(d_pg, q); free(d_snap, q); free(d_info, q);
}

// ---------------------------------------------------------------------------
// PF_GDN_DPAS prefill: WG32 register-state DPAS path vs the l16 default on a
// partial final chunk and a tiny gate (float log-decay must not NaN/underflow).
static void test_gdn_dpas_prefill(queue & q) {
    const int hd = 128, n_head = 2, n_kv = 1, conv_dim = 2 * n_kv * hd + n_head * hd;
    const float scale = 1.0f / std::sqrt((float)hd), eps = 1e-6f;
    const int Ts[2] = {33, 127};
    for (int tc = 0; tc < 2; tc++) {
        const int T = Ts[tc];
        const int nch = (T + 31) / 32;
        std::vector<float> conv((size_t)T * conv_dim), alpha((size_t)T * n_head), beta((size_t)T * n_head);
        std::vector<float> dt(n_head), ssm(n_head), state((size_t)n_head * hd * hd);
        std::vector<float> pbt((size_t)T * n_head), pg((size_t)T * n_head);
        for (size_t i = 0; i < conv.size(); i++) conv[i] = rnd((int)i + 32000) * 0.05f;
        for (size_t i = 0; i < alpha.size(); i++) alpha[i] = rnd((int)i + 33000) * 0.3f - 0.5f;
        for (size_t i = 0; i < beta.size(); i++) beta[i] = rnd((int)i + 34000) * 0.3f;
        for (int i = 0; i < n_head; i++) { dt[i] = rnd(i + 35000) * 0.1f; ssm[i] = -0.1f - 0.05f * i; }
        for (size_t i = 0; i < state.size(); i++) state[i] = rnd((int)i + 36000) * 0.02f;
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < n_head; h++) {
                const float bt = sigmoid_(beta[(size_t)t * n_head + h]);
                const float sp = std::log(1.0f + std::exp(alpha[(size_t)t * n_head + h] + dt[h]));
                const float g = std::exp(ssm[h] * sp);
                pbt[(size_t)t * n_head + h] = bt;
                pg[(size_t)t * n_head + h] = (t == 5) ? 1e-34f : g; // tiny gate in the first chunk
            }
        }
        const size_t state_n = state.size();
        float * d_conv = dev<float>(q, conv.size());
        float * d_alpha = dev<float>(q, alpha.size()), *d_beta = dev<float>(q, beta.size());
        float * d_dt = dev<float>(q, n_head), *d_ssm = dev<float>(q, n_head);
        float * d_pbt = dev<float>(q, pbt.size()), *d_pg = dev<float>(q, pg.size());
        float * d_st0 = dev<float>(q, state_n), *d_st1 = dev<float>(q, state_n);
        float * d_o0 = dev<float>(q, (size_t)T * n_head * hd), *d_o1 = dev<float>(q, (size_t)T * n_head * hd);
        const size_t ws_halves = (size_t)n_kv * nch * (8 * 8 * 128 + 16 * 2 * 128)
                                 + (size_t)n_head * nch * (2 * 8 * 128);
        const size_t ws_floats = ws_halves / 2 + (size_t)n_head * nch * 128 + 64;
        float * d_ws = dev<float>(q, ws_floats);
        up(q, d_conv, conv); up(q, d_alpha, alpha); up(q, d_beta, beta);
        up(q, d_dt, dt); up(q, d_ssm, ssm); up(q, d_pbt, pbt); up(q, d_pg, pg);
        step_info info{};
        info.n_rows = 1; info.n_real = T; info.tpb = T; info.pos[0] = 0; info.slot[0] = 0;
        info.active[0] = 1; info.n_real_row[0] = T;
        for (int i = 0; i < kPcMapLen; i++) info.pc_row_slot[i] = -1;
        step_info * d_info = dev<step_info>(q, 1);
        up(q, d_info, {info});
        up(q, d_st0, state);
        unsetenv("PF_GDN_DPAS");
        gdn_launch(q, d_conv, d_alpha, d_dt, d_ssm, d_beta, d_st0, d_o0, d_info, hd, n_kv, n_head, conv_dim, scale,
                   1, 1, 0, T, T, {}, d_pbt, d_pg, false, eps, nullptr);
        q.wait();
        up(q, d_st1, state);
        setenv("PF_GDN_DPAS", "1", 1);
        gdn_launch(q, d_conv, d_alpha, d_dt, d_ssm, d_beta, d_st1, d_o1, d_info, hd, n_kv, n_head, conv_dim, scale,
                   1, 1, 0, T, T, {}, d_pbt, d_pg, false, eps, d_ws);
        q.wait();
        unsetenv("PF_GDN_DPAS");
        std::vector<float> a0((size_t)T * n_head * hd), a1((size_t)T * n_head * hd), s0(state_n), s1(state_n);
        dn(q, a0, d_o0); dn(q, a1, d_o1); dn(q, s0, d_st0); dn(q, s1, d_st1);
        char nm[64];
        std::snprintf(nm, sizeof(nm), "gdn_dpas T=%d out vs l16", T);
        check_f32(nm, a1, a0, 2e-3, 1.0);
        std::snprintf(nm, sizeof(nm), "gdn_dpas T=%d state vs l16", T);
        check_f32(nm, s1, s0, 2e-3, 1.0);
        free(d_conv, q); free(d_alpha, q); free(d_beta, q); free(d_dt, q); free(d_ssm, q);
        free(d_pbt, q); free(d_pg, q); free(d_st0, q); free(d_st1, q); free(d_o0, q); free(d_o1, q);
        free(d_ws, q); free(d_info, q);
    }
    // Prefix-cache snapshot: T=64 with pc_row_slot[1]=0 must checkpoint the
    // state after the first chunk, bit-identical to a T=32 DPAS run.
    {
        const int T = 64, nch = (T + 31) / 32;
        std::vector<float> conv((size_t)T * conv_dim), alpha((size_t)T * n_head), beta((size_t)T * n_head);
        std::vector<float> dt(n_head), ssm(n_head), state((size_t)n_head * hd * hd);
        std::vector<float> pbt((size_t)T * n_head), pg((size_t)T * n_head);
        for (size_t i = 0; i < conv.size(); i++) conv[i] = rnd((int)i + 42000) * 0.05f;
        for (size_t i = 0; i < alpha.size(); i++) alpha[i] = rnd((int)i + 43000) * 0.3f - 0.5f;
        for (size_t i = 0; i < beta.size(); i++) beta[i] = rnd((int)i + 44000) * 0.3f;
        for (int i = 0; i < n_head; i++) { dt[i] = rnd(i + 45000) * 0.1f; ssm[i] = -0.1f - 0.05f * i; }
        for (size_t i = 0; i < state.size(); i++) state[i] = rnd((int)i + 46000) * 0.02f;
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < n_head; h++) {
                const float bt = sigmoid_(beta[(size_t)t * n_head + h]);
                const float sp = std::log(1.0f + std::exp(alpha[(size_t)t * n_head + h] + dt[h]));
                pbt[(size_t)t * n_head + h] = bt;
                pg[(size_t)t * n_head + h] = std::exp(ssm[h] * sp);
            }
        }
        const size_t state_n = state.size();
        float * d_conv = dev<float>(q, conv.size());
        float * d_alpha = dev<float>(q, alpha.size()), *d_beta = dev<float>(q, beta.size());
        float * d_dt = dev<float>(q, n_head), *d_ssm = dev<float>(q, n_head);
        float * d_pbt = dev<float>(q, pbt.size()), *d_pg = dev<float>(q, pg.size());
        float * d_st = dev<float>(q, state_n), *d_snap = dev<float>(q, state_n);
        float * d_o64 = dev<float>(q, (size_t)T * n_head * hd);
        float * d_o32 = dev<float>(q, (size_t)32 * n_head * hd);
        const size_t ws_halves = (size_t)n_kv * nch * (8 * 8 * 128 + 16 * 2 * 128)
                                 + (size_t)n_head * nch * (2 * 8 * 128);
        float * d_ws = dev<float>(q, ws_halves / 2 + (size_t)n_head * nch * 128 + 64);
        step_info info{};
        info.n_rows = 1; info.n_real = T; info.tpb = T; info.pos[0] = 0; info.slot[0] = 0;
        info.active[0] = 1; info.n_real_row[0] = T;
        for (int i = 0; i < kPcMapLen; i++) info.pc_row_slot[i] = -1;
        info.pc_active = 1;
        info.pc_row_slot[1] = 0;
        step_info * d_info = dev<step_info>(q, 1);
        up(q, d_conv, conv); up(q, d_alpha, alpha); up(q, d_beta, beta);
        up(q, d_dt, dt); up(q, d_ssm, ssm); up(q, d_pbt, pbt); up(q, d_pg, pg);
        up(q, d_st, state); up(q, d_info, {info});
        q.memset(d_snap, 0, state_n * sizeof(float));
        pc_snap snap{};
        snap.base = d_snap; snap.stride = (int64_t)state_n; snap.layer_off = 0;
        snap.gdn_per = (int32_t)state_n; snap.conv_per = 0; snap.cap_floats = (int64_t)state_n;
        setenv("PF_GDN_DPAS", "1", 1);
        gdn_launch(q, d_conv, d_alpha, d_dt, d_ssm, d_beta, d_st, d_o64, d_info, hd, n_kv, n_head, conv_dim, scale,
                   1, 1, 0, T, T, snap, d_pbt, d_pg, false, eps, d_ws);
        q.wait();
        step_info info32 = info;
        info32.n_real = 32; info32.tpb = 32; info32.n_real_row[0] = 32;
        info32.pc_active = 0;
        info32.pc_row_slot[1] = -1;
        up(q, d_st, state); up(q, d_info, {info32});
        gdn_launch(q, d_conv, d_alpha, d_dt, d_ssm, d_beta, d_st, d_o32, d_info, hd, n_kv, n_head, conv_dim, scale,
                   1, 1, 0, 32, 32, {}, d_pbt, d_pg, false, eps, d_ws);
        q.wait();
        unsetenv("PF_GDN_DPAS");
        std::vector<float> snapv(state_n), s32(state_n), o64((size_t)T * n_head * hd), o32((size_t)32 * n_head * hd);
        dn(q, snapv, d_snap); dn(q, s32, d_st); dn(q, o64, d_o64); dn(q, o32, d_o32);
        check_f32("gdn_dpas pc snapshot", snapv, s32, 1e-6, 1e-3);
        o64.resize(o32.size());
        check_f32("gdn_dpas pc out prefix", o64, o32, 1e-6, 1e-3);
        free(d_conv, q); free(d_alpha, q); free(d_beta, q); free(d_dt, q); free(d_ssm, q);
        free(d_pbt, q); free(d_pg, q); free(d_st, q); free(d_snap, q);
        free(d_o64, q); free(d_o32, q); free(d_ws, q); free(d_info, q);
    }
}

// ---------------------------------------------------------------------------
// PF_ATTN_COMBINE_STAGE=0 / PF_ATTN_COMBINE_L=N must match the default staged
// combine (same split order, same exp weights) on the sparse-prefill shape.
static void test_attn_combine_envs(queue & q) {
    const int n_head = 4, hd = 256, nsp = 8, n_rows = 2;
    const int pstride = 2 + hd;
    step_info info{};
    info.n_rows = n_rows;
    info.tpb = 1;
    info.n_real = 1;
    info.n_real_row[0] = 1;
    info.n_real_row[1] = 1;
    info.active[0] = 1;
    info.active[1] = 1;
    info.pos[0] = 3;
    info.pos[1] = 8;
    info.slot[0] = 0;
    info.slot[1] = 0;
    step_info * d_info = dev<step_info>(q, 1);
    q.memcpy(d_info, &info, sizeof(info)).wait();
    const size_t npart = (size_t)n_rows * n_head * nsp * pstride;
    std::vector<float> part(npart);
    for (int r = 0; r < n_rows; r++) {
        for (int h = 0; h < n_head; h++) {
            for (int s = 0; s < nsp; s++) {
                float * p = &part[(((size_t)r * n_head + h) * nsp + s) * pstride];
                p[0] = rnd(r * 1000 + h * 100 + s + 1) * 2.f;
                p[1] = 0.25f + std::fabs(rnd(r * 1000 + h * 100 + s + 500));
                for (int d = 0; d < hd; d++) p[2 + d] = rnd(r * 7919 + h * 613 + s * 97 + d);
            }
        }
    }
    const size_t nout = (size_t)n_rows * n_head * hd;
    float * d_part = dev<float>(q, npart);
    up(q, d_part, part);
    float * d_o0 = dev<float>(q, nout), *d_o1 = dev<float>(q, nout), *d_o2 = dev<float>(q, nout);
    unsetenv("PF_ATTN_COMBINE_STAGE");
    unsetenv("PF_ATTN_COMBINE_L");
    attn_combine_launch(q, d_part, nullptr, d_o0, d_info, n_head, hd, nsp, n_rows, 1);
    setenv("PF_ATTN_COMBINE_STAGE", "0", 1);
    attn_combine_launch(q, d_part, nullptr, d_o1, d_info, n_head, hd, nsp, n_rows, 1);
    unsetenv("PF_ATTN_COMBINE_STAGE");
    setenv("PF_ATTN_COMBINE_L", "2", 1);
    attn_combine_launch(q, d_part, nullptr, d_o2, d_info, n_head, hd, nsp, n_rows, 1);
    unsetenv("PF_ATTN_COMBINE_L");
    std::vector<float> o0(nout), o1(nout), o2(nout);
    q.memcpy(o0.data(), d_o0, nout * 4).wait();
    q.memcpy(o1.data(), d_o1, nout * 4).wait();
    q.memcpy(o2.data(), d_o2, nout * 4).wait();
    check_f32("combine stage=0 vs default", o1, o0, 1e-6, 1e-5);
    check_f32("combine L=2 vs default", o2, o0, 1e-6, 1e-5);
    // Flat (no step_info) combine used by the whole-chunk QSA direct path.
    float * d_o3 = dev<float>(q, nout), *d_o4 = dev<float>(q, nout);
    attn_combine_flat_launch(q, d_part, nullptr, d_o3, n_head, hd, nsp, n_rows);
    std::vector<float> o3(nout);
    q.memcpy(o3.data(), d_o3, nout * 4).wait();
    check_f32("combine flat vs default", o3, o0, 1e-6, 1e-5);
    {
        float * d_o5 = dev<float>(q, nout);
        setenv("PF_ATTN_COMBINE_VEC", "1", 1);
        attn_combine_flat_launch(q, d_part, nullptr, d_o5, n_head, hd, nsp, n_rows);
        unsetenv("PF_ATTN_COMBINE_VEC");
        std::vector<float> o5(nout);
        q.memcpy(o5.data(), d_o5, nout * 4).wait();
        size_t ndiff = 0;
        for (size_t i = 0; i < nout; i++) {
            if (o5[i] != o3[i]) ndiff++;
        }
        std::printf("%-34s %s (diff=%zu)\n", "combine flat vec bit-exact", ndiff ? "FAIL" : "OK", ndiff);
        if (ndiff) g_fail++;
        free(d_o5, q);
    }
    std::vector<float> gv((size_t)n_rows * n_head * 2 * hd);
    for (size_t i = 0; i < gv.size(); i++) gv[i] = rnd((int)i + 3300) * 2.f;
    float * d_gate = dev<float>(q, gv.size());
    up(q, d_gate, gv);
    unsetenv("PF_ATTN_COMBINE_STAGE");
    attn_combine_launch(q, d_part, d_gate, d_o3, d_info, n_head, hd, nsp, n_rows, 1);
    attn_combine_flat_launch(q, d_part, d_gate, d_o4, n_head, hd, nsp, n_rows);
    std::vector<float> y3(nout), y4(nout);
    q.memcpy(y3.data(), d_o3, nout * 4).wait();
    q.memcpy(y4.data(), d_o4, nout * 4).wait();
    check_f32("combine flat gate vs default", y4, y3, 1e-6, 1e-5);
    {
        setenv("PF_ATTN_COMBINE_VEC", "1", 1);
        attn_combine_flat_launch(q, d_part, d_gate, d_o4, n_head, hd, nsp, n_rows);
        unsetenv("PF_ATTN_COMBINE_VEC");
        q.memcpy(y4.data(), d_o4, nout * 4).wait();
        check_f32("combine flat vec gate vs scalar", y4, y3, 1e-6, 1e-5);
    }
    setenv("PF_ATTN_COMBINE_HEAD", "1", 1);
    attn_combine_launch(q, d_part, nullptr, d_o4, d_info, n_head, hd, nsp, n_rows, 1);
    unsetenv("PF_ATTN_COMBINE_HEAD");
    q.memcpy(y4.data(), d_o4, nout * 4).wait();
    check_f32("combine head vs default", y4, o0, 1e-6, 1e-5);
    free(d_o3, q); free(d_o4, q); free(d_gate, q);
    // Single-row decode shape (n_rows*n_real == 1): STAGE=0/V2 must keep the
    // staged default and produce the identical result.
    {
        step_info dinfo{};
        dinfo.n_rows = 1;
        dinfo.tpb = 1;
        dinfo.n_real = 1;
        dinfo.n_real_row[0] = 1;
        dinfo.active[0] = 1;
        dinfo.pos[0] = 5;
        dinfo.slot[0] = 0;
        step_info * dd = dev<step_info>(q, 1);
        q.memcpy(dd, &dinfo, sizeof(dinfo)).wait();
        const size_t dpn = (size_t)n_head * nsp * pstride;
        float * dp = dev<float>(q, dpn);
        up(q, dp, std::vector<float>(part.begin(), part.begin() + dpn));
        const size_t don = (size_t)n_head * hd;
        float * do0 = dev<float>(q, don), *do1 = dev<float>(q, don);
        unsetenv("PF_ATTN_COMBINE_STAGE");
        attn_combine_launch(q, dp, nullptr, do0, dd, n_head, hd, nsp, 1, 1);
        setenv("PF_ATTN_COMBINE_STAGE", "0", 1);
        attn_combine_launch(q, dp, nullptr, do1, dd, n_head, hd, nsp, 1, 1);
        unsetenv("PF_ATTN_COMBINE_STAGE");
        std::vector<float> a0(don), a1(don);
        q.memcpy(a0.data(), do0, don * 4).wait();
        q.memcpy(a1.data(), do1, don * 4).wait();
        check_f32("combine decode stage=0 vs default", a1, a0, 0.0, 0.0);
        free(dd, q); free(dp, q); free(do0, q); free(do1, q);
    }
    free(d_info, q); free(d_part, q); free(d_o0, q); free(d_o1, q); free(d_o2, q);
}


// ---------------------------------------------------------------------------
// Prefill conv (cross_row, kernel=4) K4 warp tile must be bit-identical to the
// old warp-per-group kernel for full and partial chunk rows, with and without
// the beta/g precompute, and must preserve the exact q/k norm tree.
static void test_gdn_conv_k4(queue & q) {
    const int hd = 128, n_kv = 1, n_head = 2, kernel = 4;
    const int conv_dim = 2 * n_kv * hd + n_head * hd; // 4 groups: q, k, v0, v1
    const int n_rows = 2, n_real = 8, tpb = 8, n_slots = 2;
    const float eps = 1e-6f;
    std::vector<float> raw((size_t)n_rows * tpb * conv_dim), w((size_t)kernel * conv_dim);
    std::vector<float> st0((size_t)n_slots * 3 * conv_dim);
    std::vector<float> alpha((size_t)n_rows * tpb * n_head), beta((size_t)n_rows * tpb * n_head);
    std::vector<float> dt(n_head), ssm(n_head);
    for (size_t i = 0; i < raw.size(); i++) raw[i] = rnd((int)i + 31000);
    for (size_t i = 0; i < w.size(); i++) w[i] = rnd((int)i + 32000) * 0.2f;
    for (size_t i = 0; i < st0.size(); i++) st0[i] = rnd((int)i + 33000) * 0.1f;
    for (size_t i = 0; i < alpha.size(); i++) {
        alpha[i] = rnd((int)i + 34000) * 0.3f;
        beta[i] = rnd((int)i + 35000) * 0.3f;
    }
    for (int i = 0; i < n_head; i++) {
        dt[i] = rnd(i + 36000) * 0.1f;
        ssm[i] = -0.1f - 0.05f * i;
    }
    step_info info{};
    info.n_rows = n_rows;
    info.n_real = n_real;
    info.tpb = tpb;
    for (int r = 0; r < n_rows; r++) {
        info.pos[r] = 0;
        info.slot[r] = r;
        info.active[r] = 1;
        info.n_real_row[r] = (r == n_rows - 1) ? 5 : n_real; // partial tail row
    }
    float * d_raw = dev<float>(q, raw.size());
    float * dw = dev<float>(q, w.size());
    float * d_st = dev<float>(q, st0.size());
    float * d_out = dev<float>(q, raw.size());
    float * d_al = dev<float>(q, alpha.size());
    float * d_be = dev<float>(q, beta.size());
    float * d_dt = dev<float>(q, n_head);
    float * d_ssm = dev<float>(q, n_head);
    float * d_pbt = dev<float>(q, alpha.size());
    float * d_pg = dev<float>(q, alpha.size());
    step_info * d_info = dev<step_info>(q, 1);
    up(q, d_raw, raw); up(q, dw, w); up(q, d_st, st0); up(q, d_al, alpha); up(q, d_be, beta);
    up(q, d_dt, dt); up(q, d_ssm, ssm); up(q, d_info, {info});
    auto run = [&](const char * env_val, bool use_pre, std::vector<float> & out, std::vector<float> & pbt,
                   std::vector<float> & pg) {
        setenv("PF_GDN_CONV_K4", env_val, 1);
        q.memset(d_out, 0, raw.size() * 4);
        q.memset(d_pbt, 0, alpha.size() * 4);
        q.memset(d_pg, 0, alpha.size() * 4);
        q.wait();
        gdn_conv_launch(q, d_raw, d_st, dw, d_out, d_info, conv_dim, kernel, hd, n_kv, eps, n_rows, n_real, 0, tpb,
                        true, false, {}, d_al, d_be, d_dt, d_ssm, use_pre ? d_pbt : nullptr,
                        use_pre ? d_pg : nullptr);
        q.wait();
        out.resize(raw.size());
        pbt.resize(alpha.size());
        pg.resize(alpha.size());
        dn(q, out, d_out);
        dn(q, pbt, d_pbt);
        dn(q, pg, d_pg);
    };
    std::vector<float> ref_o, ref_bt, ref_g, o, bt, g;
    run("0", true, ref_o, ref_bt, ref_g);
    run("1", true, o, bt, g);
    check_f32("gdn_conv_k4 cross_row exact", o, ref_o, 0.0, 0.0);
    check_f32("gdn_conv_k4 pre_bt exact", bt, ref_bt, 0.0, 0.0);
    check_f32("gdn_conv_k4 pre_g exact", g, ref_g, 0.0, 0.0);
    run("0", false, ref_o, ref_bt, ref_g);
    run("1", false, o, bt, g);
    check_f32("gdn_conv_k4 no-pre exact", o, ref_o, 0.0, 0.0);
    setenv("PF_GDN_CONV_K4", "1", 1);
    free(d_raw, q); free(dw, q); free(d_st, q); free(d_out, q); free(d_al, q); free(d_be, q);
    free(d_dt, q); free(d_ssm, q); free(d_pbt, q); free(d_pg, q); free(d_info, q);
}

// ---------------------------------------------------------------------------
// PF_ATTN_XMX_F16: f16 DPAS/XMX dense prefill path must stay close to the
// classic f16 kernel (f16 Q/P operands, f32 accumulate/softmax; measure max diff).
// Exercises attn_launch -> attn_xmx_f16_launch; the sparse selector path
// also routes to qsa_attn_xmx_f16_sparse_launch on matching f16 geometry.
static void test_attn_xmx_f16_pack(queue & q) {
    const int n_head = 16, n_kv = 2, hd = 256, tpb = 32, max_blocks = 32, n_slots = 1;
    const int n_rows = 31, n_real = 32, qgate = 2;
    const float scale = 1.0f / std::sqrt((float)hd);
    kv_dtype_set_kv(kv_dtype_t::f16, kv_dtype_t::f16);
    const size_t pool = (size_t)max_blocks * n_kv * kBlockSize * hd;
    std::vector<sycl::half> kh(pool), vh(pool);
    for (size_t i = 0; i < pool; i++) {
        kh[i] = sycl::half(rnd((int)i) * 0.25f);
        vh[i] = sycl::half(rnd((int)i + 5000) * 0.25f);
    }
    std::vector<float> qh((size_t)n_rows * tpb * n_head * qgate * hd);
    for (size_t i = 0; i < qh.size(); i++) qh[i] = rnd((int)i + 90000) * 1.5f;
    std::vector<int32_t> tab((size_t)n_slots * max_blocks);
    for (int b = 0; b < max_blocks; b++) tab[b] = b;
    step_info info{};
    info.n_rows = n_rows;
    info.n_real = n_real;
    info.tpb = tpb;
    for (int r = 0; r < n_rows; r++) {
        info.slot[r] = 0;
        info.active[r] = 1;
        info.n_real_row[r] = n_real;
        info.pos[r] = r * tpb;
    }
    sycl::half * d_k = dev<sycl::half>(q, pool), *d_v = dev<sycl::half>(q, pool);
    float * d_q = dev<float>(q, qh.size());
    int32_t * d_tab = dev<int32_t>(q, tab.size());
    step_info * d_info = dev<step_info>(q, 1);
    up(q, d_k, kh); up(q, d_v, vh); up(q, d_q, qh); up(q, d_tab, tab);
    q.memcpy(d_info, &info, sizeof(info)).wait();
    const size_t out_n = (size_t)tpb * n_head * hd;
    const size_t part_n = (size_t)tpb * n_head * (2 + hd);
    float * p0 = dev<float>(q, part_n), *p1 = dev<float>(q, part_n);
    float * o0 = dev<float>(q, out_n), *o1 = dev<float>(q, out_n);
    q.memset(o0, 0, out_n * 4); q.memset(o1, 0, out_n * 4);
    setenv("PF_ATTN_XMX_F16", "1", 1);
    setenv("PF_XMX_F16_MIN_KEYS", "0", 1);
    setenv("PF_XMX_F16_MIN_M", "0", 1);
    setenv("PF_XMX_F16_FUSED_SM", "0", 1);
    attn_launch(q, d_q, d_q, d_k, d_v, p0, d_tab, n_head, n_kv, hd, 1, d_info, scale, max_blocks, n_rows, n_real,
                o0, 0, nullptr, nullptr, &info);
    setenv("PF_XMX_F16_FUSED_SM", "1", 1);
    attn_launch(q, d_q, d_q, d_k, d_v, p1, d_tab, n_head, n_kv, hd, 1, d_info, scale, max_blocks, n_rows, n_real,
                o1, 0, nullptr, nullptr, &info);
    unsetenv("PF_XMX_F16_FUSED_SM");
    std::vector<float> ho0(out_n), ho1(out_n);
    q.memcpy(ho0.data(), o0, out_n * 4); q.memcpy(ho1.data(), o1, out_n * 4).wait();
    double maxd = 0, maxrel = 0;
    size_t bad = 0;
    for (size_t i = 0; i < out_n; i++) {
        if (ho0[i] == ho1[i]) continue;
        if (!std::isfinite(ho0[i]) || !std::isfinite(ho1[i])) { bad++; continue; }
        const double d = std::fabs((double)ho0[i] - (double)ho1[i]);
        const double rel = d / std::max(1.0, (double)std::fabs(ho0[i]));
        maxd = std::max(maxd, d);
        maxrel = std::max(maxrel, rel);
        if (d > 5e-3 * std::max(1.0, (double)std::fabs(ho0[i]))) bad++;
    }
    std::printf("%-34s max|diff|=%.3e rel=%.3e bad=%zu %s\n", "xmx_f16 pack out", maxd, maxrel, bad,
                bad ? "FAIL" : "OK");
    if (bad) g_fail++;
    unsetenv("PF_ATTN_XMX_F16"); unsetenv("PF_XMX_F16_MIN_KEYS"); unsetenv("PF_XMX_F16_MIN_M");
    free(d_k, q); free(d_v, q); free(d_q, q); free(d_tab, q); free(d_info, q);
    free(p0, q); free(p1, q); free(o0, q); free(o1, q);
    kv_dtype_set_kv(kv_dtype_t::i8, kv_dtype_t::i8);
}

static void test_qsa_xmx_f16_sparse_pack(queue & q) {
    const int n_head = 16, n_kv = 2, hd = 256, n_rows = 8;
    const int max_nkv = 160;
    const int max_blocks = (max_nkv + kBlockSize - 1) / kBlockSize;
    const int row_stride = max_nkv;
    const float scale = 1.0f / std::sqrt((float)hd);
    kv_dtype_set_kv(kv_dtype_t::f16, kv_dtype_t::f16);
    const size_t pool = (size_t)max_blocks * n_kv * kBlockSize * hd;
    std::vector<sycl::half> kh(pool), vh(pool);
    for (size_t i = 0; i < pool; i++) {
        kh[i] = sycl::half(rnd((int)i) * 0.25f);
        vh[i] = sycl::half(rnd((int)i + 5000) * 0.25f);
    }
    const int qstride = n_head * 2 * hd;
    std::vector<float> qh((size_t)n_rows * qstride);
    for (size_t i = 0; i < qh.size(); i++) qh[i] = rnd((int)i + 90000) * 1.5f;
    std::vector<int32_t> tab((size_t)max_blocks);
    for (int b = 0; b < max_blocks; b++) tab[b] = b;
    std::vector<int32_t> sel((size_t)n_rows * row_stride, 0), cnt(n_rows);
    for (int r = 0; r < n_rows; r++) {
        cnt[r] = max_nkv / 2;
        for (int j = 0; j < cnt[r]; j++) sel[(size_t)r * row_stride + j] = j * 2;
    }
    sycl::half * d_k = dev<sycl::half>(q, pool), *d_v = dev<sycl::half>(q, pool);
    float * d_q = dev<float>(q, qh.size());
    int32_t * d_tab = dev<int32_t>(q, tab.size());
    int32_t * d_sel = dev<int32_t>(q, sel.size());
    int32_t * d_cnt = dev<int32_t>(q, cnt.size());
    up(q, d_k, kh); up(q, d_v, vh); up(q, d_q, qh); up(q, d_tab, tab); up(q, d_sel, sel); up(q, d_cnt, cnt);
    const size_t out_n = (size_t)n_rows * n_head * hd;
    float * o0 = dev<float>(q, out_n), *o1 = dev<float>(q, out_n);
    q.memset(o0, 0, out_n * 4); q.memset(o1, 0, out_n * 4);
    setenv("PF_QSA_XMX_F16", "1", 1);
    setenv("PF_XMX_F16_BLK", "64", 1);
    setenv("PF_XMX_F16_FUSED_SM", "0", 1);
    const bool ok0 = qsa_attn_xmx_f16_sparse_launch(q, d_q, d_q, d_k, d_v, o0, d_tab, d_sel, d_cnt, row_stride,
                                                    n_head, n_kv, hd, n_rows, scale, max_nkv);
    setenv("PF_XMX_F16_FUSED_SM", "1", 1);
    const bool ok1 = qsa_attn_xmx_f16_sparse_launch(q, d_q, d_q, d_k, d_v, o1, d_tab, d_sel, d_cnt, row_stride,
                                                    n_head, n_kv, hd, n_rows, scale, max_nkv);
    unsetenv("PF_XMX_F16_FUSED_SM"); unsetenv("PF_XMX_F16_BLK"); unsetenv("PF_QSA_XMX_F16");
    std::vector<float> ho0(out_n), ho1(out_n);
    q.memcpy(ho0.data(), o0, out_n * 4);
    q.memcpy(ho1.data(), o1, out_n * 4).wait();
    double maxd = 0, maxv = 0;
    size_t bad = 0;
    for (size_t i = 0; i < out_n; i++) {
        if (!std::isfinite(ho0[i]) || !std::isfinite(ho1[i])) { bad++; continue; }
        maxv = std::max(maxv, (double)std::fabs(ho0[i]));
        const double d = std::fabs((double)ho0[i] - (double)ho1[i]);
        maxd = std::max(maxd, d);
        if (d > 5e-3 * std::max(1.0, (double)std::fabs(ho0[i]))) bad++;
    }
    if (!ok0 || !ok1 || maxv == 0) bad++;
    std::printf("%-34s max|diff|=%.3e max|out|=%.3e bad=%zu %s\n", "qsa_xmx_f16 sparse pack", maxd, maxv, bad,
                bad ? "FAIL" : "OK");
    if (bad) g_fail++;
    free(d_k, q); free(d_v, q); free(d_q, q); free(d_tab, q); free(d_sel, q); free(d_cnt, q);
    free(o0, q); free(o1, q);
    kv_dtype_set_kv(kv_dtype_t::i8, kv_dtype_t::i8);
}

static void test_attn_xmx_f16(queue & q) {
    const int n_head = 16, n_kv = 2, hd = 256, tpb = 32, max_blocks = 8, n_slots = 2;
    const int n_rows = 2, n_real = 6, qgate = 2, nsp = 2;
    const float scale = 1.0f / std::sqrt((float)hd);
    kv_dtype_set_kv(kv_dtype_t::f16, kv_dtype_t::f16);
    const size_t pool = (size_t)max_blocks * n_kv * kBlockSize * hd;
    std::vector<sycl::half> kh(pool), vh(pool);
    for (size_t i = 0; i < pool; i++) {
        kh[i] = sycl::half(rnd((int)i) * 0.25f);
        vh[i] = sycl::half(rnd((int)i + 5000) * 0.25f);
    }
    std::vector<float> qh((size_t)n_rows * tpb * n_head * qgate * hd);
    for (size_t i = 0; i < qh.size(); i++) qh[i] = rnd((int)i + 90000) * 1.5f;
    const int32_t perms[2][8] = {{2, 0, 3, 1, 6, 4, 7, 5}, {1, 3, 0, 2, 5, 7, 4, 6}};
    std::vector<int32_t> tab((size_t)n_slots * max_blocks);
    for (int sl = 0; sl < n_slots; sl++)
        for (int b = 0; b < max_blocks; b++) tab[(size_t)sl * max_blocks + b] = perms[sl][b];
    step_info info{};
    info.n_rows = n_rows;
    info.n_real = n_real;
    info.tpb = tpb;
    for (int r = 0; r < n_rows; r++) {
        info.slot[r] = 0;
        info.active[r] = 1;
        info.n_real_row[r] = r == 0 ? 5 : 4;
        info.pos[r] = r == 0 ? 40 : 25;
    }
    sycl::half * d_k = dev<sycl::half>(q, pool), *d_v = dev<sycl::half>(q, pool);
    float * d_q = dev<float>(q, qh.size());
    int32_t * d_tab = dev<int32_t>(q, tab.size());
    step_info * d_info = dev<step_info>(q, 1);
    up(q, d_k, kh); up(q, d_v, vh); up(q, d_q, qh); up(q, d_tab, tab);
    q.memcpy(d_info, &info, sizeof(info)).wait();
    const size_t part_n = (size_t)n_rows * tpb * n_head * nsp * (2 + hd);
    const size_t out_n = (size_t)n_rows * tpb * n_head * hd;
    float * p0 = dev<float>(q, part_n), *p1 = dev<float>(q, part_n);
    float * o0 = dev<float>(q, out_n), *o1 = dev<float>(q, out_n);
    q.memset(p0, 0, part_n * 4); q.memset(p1, 0, part_n * 4);
    q.memset(o0, 0, out_n * 4); q.memset(o1, 0, out_n * 4);
    unsetenv("PF_ATTN_XMX_F16");
    attn_launch(q, d_q, d_q, d_k, d_v, p0, d_tab, n_head, n_kv, hd, nsp, d_info, scale, max_blocks, n_rows, n_real,
                nullptr, 0, nullptr, nullptr, &info);
    attn_combine_launch(q, p0, d_q, o0, d_info, n_head, hd, nsp, n_rows, n_real);
    setenv("PF_ATTN_XMX_F16", "1", 1);
    setenv("PF_XMX_F16_MIN_KEYS", "0", 1);
    setenv("PF_XMX_F16_MIN_M", "0", 1);
    attn_launch(q, d_q, d_q, d_k, d_v, p1, d_tab, n_head, n_kv, hd, nsp, d_info, scale, max_blocks, n_rows,
                n_real, nullptr, 0, nullptr, nullptr, &info);
    unsetenv("PF_ATTN_XMX_F16");
    unsetenv("PF_XMX_F16_MIN_KEYS");
    unsetenv("PF_XMX_F16_MIN_M");
    attn_combine_launch(q, p1, d_q, o1, d_info, n_head, hd, nsp, n_rows, n_real);
    std::vector<float> hp0(part_n), hp1(part_n), ho0(out_n), ho1(out_n);
    q.memcpy(hp0.data(), p0, part_n * 4); q.memcpy(hp1.data(), p1, part_n * 4);
    q.memcpy(ho0.data(), o0, out_n * 4); q.memcpy(ho1.data(), o1, out_n * 4).wait();
    auto cmp = [&](const char * lab, const std::vector<float> & a, const std::vector<float> & b, double tol) {
        double maxd = 0, maxrel = 0;
        bool badf = false;
        for (size_t i = 0; i < a.size(); i++) {
            if (a[i] == b[i]) continue;
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { badf = true; continue; }
            const double d = std::fabs((double)a[i] - (double)b[i]);
            const double rel = d / std::max(1.0, (double)std::fabs(a[i]));
            maxd = std::max(maxd, d);
            maxrel = std::max(maxrel, rel);
            if (d > tol * std::max(1.0, (double)std::fabs(a[i]))) badf = true;
        }
        std::printf("%-34s max|diff|=%.3e rel=%.3e %s\n", lab, maxd, maxrel, badf ? "FAIL" : "OK");
        if (badf) g_fail++;
    };
    // nsp>1 xmx writes split0 full and the remaining splits empty (-inf, 0),
    // so the combined output is the comparable result here.
    cmp("xmx_f16 out", ho0, ho1, 5e-3);
    (void)hp0;
    (void)hp1;
    // The XMX path writes split 0 and marks every other split empty (-inf, 0).
    bool used_xmx = true;
    for (int r = 0; r < n_rows && used_xmx; r++) {
        const int nr = r == 0 ? 5 : 4;
        for (int t = 0; t < nr && used_xmx; t++) {
            const int row = r * tpb + t;
            for (int h = 0; h < n_head; h++) {
                const float * p = &hp1[(((size_t)row * n_head + h) * nsp + 1) * (2 + hd)];
                if (p[0] != -INFINITY || p[1] != 0.f) {
                    used_xmx = false;
                    break;
                }
            }
        }
    }
    std::printf("%-34s %s\n", "xmx_f16 path used", used_xmx ? "OK" : "FAIL");
    if (!used_xmx) g_fail++;
    free(d_k, q); free(d_v, q); free(d_q, q); free(d_tab, q); free(d_info, q);
    free(p0, q); free(p1, q); free(o0, q); free(o1, q);
    kv_dtype_set_kv(kv_dtype_t::i8, kv_dtype_t::i8);
}

// A770 dense i4 DPAS attention (QSA dense prefix, positions <= idx_top_k):
// 16 heads / 2 KV heads / head_dim 256, paged i4 K/V with non-identity block
// maps, partial rows, an inactive row, n_splits with empty splits, plus a
// dense decode form (tpb=1).  The i8 query quantisation makes this near-exact
// vs the classic kernel (same tolerance as the sparse i4 DPAS test).
static void test_attn_i4_dense_dpas(queue & q) {
    const int n_head = 16, n_kv = 2, hd = 256, tpb = kMaxT, max_blocks = 4, n_slots = 4;
    const int phys_blocks = 8;
    const float scale = 1.0f / std::sqrt((float)hd);
    const int qgate = 2;
    kv_dtype_set_kv(kv_dtype_t::i4, kv_dtype_t::i4);
    const size_t row_bytes = kv_dtype_row_bytes(kv_dtype_t::i4, hd);
    const size_t kv_bytes = (size_t)phys_blocks * n_kv * kBlockSize * row_bytes;
    const size_t sc_elems = (size_t)phys_blocks * n_kv * kBlockSize * (hd / 32);
    std::vector<uint8_t> kh(kv_bytes), vh(kv_bytes);
    for (size_t i = 0; i < kv_bytes; i++) {
        const int kl = (int)std::floor(rnd((int)i * 2 + 2100, 1.0f) * 8.f);
        const int kH = (int)std::floor(rnd((int)i * 2 + 2101, 1.0f) * 8.f);
        const int vl = (int)std::floor(rnd((int)i * 2 + 2300, 1.0f) * 8.f);
        const int vH = (int)std::floor(rnd((int)i * 2 + 2301, 1.0f) * 8.f);
        kh[i] = (uint8_t)((kl & 0xF) | ((kH & 0xF) << 4));
        vh[i] = (uint8_t)((vl & 0xF) | ((vH & 0xF) << 4));
    }
    std::vector<sycl::half> hks(sc_elems), hvs(sc_elems);
    for (size_t i = 0; i < sc_elems; i++) {
        const uint16_t ha = ggml_float_to_half(0.008f + std::fabs(rnd((int)i + 2500)) * 0.004f);
        const uint16_t hb = ggml_float_to_half(0.008f + std::fabs(rnd((int)i + 2700)) * 0.004f);
        __builtin_memcpy(&hks[i], &ha, 2);
        __builtin_memcpy(&hvs[i], &hb, 2);
    }
    uint8_t * d_k = dev<uint8_t>(q, kv_bytes), *d_v = dev<uint8_t>(q, kv_bytes);
    q.memcpy(d_k, kh.data(), kv_bytes);
    q.memcpy(d_v, vh.data(), kv_bytes);
    sycl::half * d_ks = dev<sycl::half>(q, sc_elems), *d_vs = dev<sycl::half>(q, sc_elems);
    q.memcpy(d_ks, hks.data(), sc_elems * 2);
    q.memcpy(d_vs, hvs.data(), sc_elems * 2);
    const int32_t perms[4][4] = {{3, 1, 0, 2}, {2, 0, 3, 1}, {1, 3, 2, 0}, {0, 1, 2, 3}};
    std::vector<int32_t> tab((size_t)n_slots * max_blocks);
    for (int sl = 0; sl < n_slots; sl++) {
        for (int bl = 0; bl < max_blocks; bl++) tab[(size_t)sl * max_blocks + bl] = perms[sl][bl];
    }
    int32_t * d_tab = dev<int32_t>(q, tab.size());
    q.memcpy(d_tab, tab.data(), tab.size() * 4);
    const int n_rows = 4, n_real = 7;
    const size_t qstride = (size_t)n_head * qgate * hd;
    std::vector<float> hq((size_t)n_rows * tpb * qstride);
    for (size_t i = 0; i < hq.size(); i++) hq[i] = rnd((int)i + 3100) * 0.5f;
    float * d_q = dev<float>(q, hq.size());
    q.memcpy(d_q, hq.data(), hq.size() * 4);
    step_info info{};
    info.n_rows = n_rows;
    info.n_real = n_real;
    info.tpb = tpb;
    info.pos[0] = 70;
    info.pos[1] = 33;
    info.pos[2] = 0;
    info.pos[3] = 5;
    info.n_real_row[0] = 0;
    info.n_real_row[1] = 5;
    info.n_real_row[2] = 0;
    info.n_real_row[3] = 0;
    info.slot[0] = 0;
    info.slot[1] = 1;
    info.slot[2] = 2;
    info.slot[3] = 3;
    info.active[0] = 1;
    info.active[1] = 1;
    info.active[2] = 1;
    info.active[3] = 0;
    step_info * d_info = dev<step_info>(q, 1);
    q.memcpy(d_info, &info, sizeof(info)).wait();
    const int max_nsp = 8;
    const size_t part_elems = (size_t)n_rows * tpb * n_head * max_nsp * (2 + hd);
    const size_t out_elems = (size_t)n_rows * tpb * n_head * hd;
    float * p_ref = dev<float>(q, part_elems), *p_dir = dev<float>(q, part_elems);
    float * o_ref = dev<float>(q, out_elems), *o_dir = dev<float>(q, out_elems);

    auto run_case = [&](const char * tag, int nsp, bool decode) {
        step_info si = info;
        step_info * dp = d_info;
        if (decode) {
            si.n_rows = 2;
            si.n_real = 1;
            si.tpb = 1;
            si.pos[0] = 50;
            si.pos[1] = 20;
            si.n_real_row[0] = 0;
            si.n_real_row[1] = 0;
            si.slot[0] = 0;
            si.slot[1] = 1;
            si.active[0] = 1;
            si.active[1] = 1;
            for (int r = 2; r < kMaxB; r++) {
                si.active[r] = 0;
                si.n_real_row[r] = 0;
                si.pos[r] = 0;
                si.slot[r] = 0;
            }
            q.memcpy(d_info, &si, sizeof(si)).wait();
        }
        q.memset(p_ref, 0, (size_t)si.n_rows * si.tpb * n_head * nsp * (2 + hd) * 4);
        q.memset(p_dir, 0, (size_t)si.n_rows * si.tpb * n_head * nsp * (2 + hd) * 4);
        setenv("PF_ATTN_I4_DPAS", "0", 1);
        attn_launch(q, d_q, d_q, d_k, d_v, p_ref, d_tab, n_head, n_kv, hd, nsp, dp, scale, max_blocks, si.n_rows,
                    si.n_real, nullptr, -1, (const void *)d_ks, (const void *)d_vs, &si);
        setenv("PF_ATTN_I4_DPAS", "1", 1);
        attn_launch(q, d_q, d_q, d_k, d_v, p_dir, d_tab, n_head, n_kv, hd, nsp, dp, scale, max_blocks, si.n_rows,
                    si.n_real, nullptr, -1, (const void *)d_ks, (const void *)d_vs, &si);
        const size_t n = (size_t)si.n_rows * si.tpb * n_head * nsp * (2 + hd);
        std::vector<float> ref(n), dir(n);
        q.memcpy(ref.data(), p_ref, n * 4);
        q.memcpy(dir.data(), p_dir, n * 4).wait();
        double mx = 0, mrel = 0;
        bool bad = false;
        for (int r = 0; r < si.n_rows; r++) {
            const int rnr = si.n_real_row[r] > 0 ? si.n_real_row[r] : si.n_real;
            const bool live = si.active[r] && r < 3;
            for (int t = 0; t < si.n_real; t++) {
                const size_t row = (size_t)r * si.tpb + t;
                for (int h = 0; h < n_head; h++) {
                    for (int s = 0; s < nsp; s++) {
                        const size_t base = ((row * n_head + h) * nsp + s) * (size_t)(2 + hd);
                        for (int i = 0; i < 2 + hd; i++) {
                            const float a = ref[base + i], b = dir[base + i];
                            if (a == b) continue;
                            if (!std::isfinite(a) || !std::isfinite(b)) {
                                bad = true;
                                continue;
                            }
                            const double d = std::fabs((double)a - (double)b);
                            const double rel = d / std::max(1.0, (double)std::fabs(a));
                            mx = std::max(mx, d);
                            mrel = std::max(mrel, rel);
                            if (!live || t >= rnr) bad = true;
                            if (d > 1e-2 * std::max(1.0, (double)std::fabs(a))) bad = true;
                        }
                    }
                }
            }
        }
        attn_combine_launch(q, p_ref, d_q, o_ref, dp, n_head, hd, nsp, si.n_rows, si.n_real);
        attn_combine_launch(q, p_dir, d_q, o_dir, dp, n_head, hd, nsp, si.n_rows, si.n_real);
        std::vector<float> yr(out_elems), yd(out_elems);
        q.memcpy(yr.data(), o_ref, out_elems * 4);
        q.memcpy(yd.data(), o_dir, out_elems * 4).wait();
        double ymx = 0, ymrel = 0;
        for (int r = 0; r < si.n_rows; r++) {
            const int rnr = si.n_real_row[r] > 0 ? si.n_real_row[r] : si.n_real;
            if (!si.active[r]) continue;
            for (int t = 0; t < rnr; t++) {
                const size_t row = (size_t)r * si.tpb + t;
                for (int i = 0; i < n_head * hd; i++) {
                    const size_t idx = row * (size_t)n_head * hd + i;
                    const float a = yr[idx], b = yd[idx];
                    if (a == b) continue;
                    if (!std::isfinite(a) || !std::isfinite(b)) {
                        bad = true;
                        continue;
                    }
                    const double d = std::fabs((double)a - (double)b);
                    const double rel = d / std::max(1.0, (double)std::fabs(a));
                    ymx = std::max(ymx, d);
                    ymrel = std::max(ymrel, rel);
                    if (d > 1e-2 * std::max(1.0, (double)std::fabs(a))) bad = true;
                }
            }
        }
        std::printf("%-34s part max|diff|=%.3g rel=%.3g out max|diff|=%.3g rel=%.3g %s\n", tag, mx, mrel, ymx,
                    ymrel, bad ? "FAIL" : "OK");
        if (bad) g_fail++;
    };
    run_case("attn_i4_dense_dpas nsp1 prefill", 1, false);
    run_case("attn_i4_dense_dpas nsp2 prefill", 2, false);
    run_case("attn_i4_dense_dpas nsp3 prefill", 3, false);
    run_case("attn_i4_dense_dpas nsp8 decode", 8, true);
    unsetenv("PF_ATTN_I4_DPAS");
    free(d_k, q); free(d_v, q); free(d_ks, q); free(d_vs, q); free(d_tab, q); free(d_q, q);
    free(d_info, q); free(p_ref, q); free(p_dir, q); free(o_ref, q); free(o_dir, q);
    kv_dtype_set_kv(kv_dtype_t::f16, kv_dtype_t::f16);
}

int main() {
    setenv("PF_TEST_ENV_RELOAD", "1", 1);
    setenv("PF_GDN_COLS", "8", 1);
    setenv("PF_GDN_COLS_MIN", "1", 1);
    setenv("PF_GDN_VEC", "0", 1);
    setenv("PF_GDN_PF_SHARED", "1", 1);
    setenv("PF_ATTN_XMX_MIN", "1", 1);
    try {
        queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
        std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        test_gdn_conv(q);
        test_gdn_head(q);
        test_gdn_prefill(q);
    test_gdn_dpas_prefill(q);
        test_gdn_conv_k4(q);
        test_df_rope(q);
        test_df_attn(q);
        test_df_sel(q);
        test_attn_xmx(q);
        test_attn_gqa8(q);
        test_attn_i4_dense_dpas(q);
        test_attn_f16_v2(q);
        test_attn_combine_envs(q);
        test_attn_xmx_f16(q);
        test_attn_xmx_f16_pack(q);
        test_qsa_xmx_f16_sparse_pack(q);
    } catch (const sycl::exception & e) {
        std::printf("SYCL exception: %s\n", e.what());
        return 1;
    }
    if (g_fail) {
        std::printf("test_kernel_units_attn2: FAILURES: %d\n", g_fail);
        return 1;
    }
    std::printf("test_kernel_units_attn2: all units OK\n");
    return 0;
}
