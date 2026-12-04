// Inkling-2-Mini host reference forward.
//
// This is the CPU oracle the GPU forward is checked against.  It follows the
// latest llama.cpp inkling2 graph step for step:
//   * 24 physical layers, the [6,18) core visited three times (48 visits), each
//     visit with its own KV ring and short-convolution state;
//   * depth mixing over the attention-residual blocks, with learned queries;
//   * a learned relative-position bias table, per-query/per-head attention sink
//     and L2 clipping instead of RoPE;
//   * stateful causal short convolutions on K, V, the attention output and the
//     FFN output (input-dependent taps on the full-attention layers);
//   * the low-rank cross-pass controllers on repeated visits;
//   * a 128-expert sigmoid-routed MoE with SiTU and per-expert NVFP4 scales.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "engine.h"
#include "arch/inkling2/accessors.h"
#include "arch/inkling2/forward.h"
#include "arch/inkling2/hparams.h"
#include "arch/inkling2/tensors.h"
#include "backend/cpu/kernels/common.h"
#include "common/env.h"
#include "quant.h"
#include "sampler.h"
#include "tokenizer.h"

namespace si {
namespace {

inline float sigmoidf_(float x) {
    return 1.f / (1.f + std::exp(-x));
}

void rms_no_weight(const float * x, float * out, int n, float eps) {
    double ss = 0;
    for (int i = 0; i < n; i++) {
        ss += (double)x[i] * (double)x[i];
    }
    const float inv = 1.f / std::sqrt((float)(ss / (double)n) + eps);
    for (int i = 0; i < n; i++) {
        out[i] = x[i] * inv;
    }
}

void rms_weighted(const float * x, const float * w, float * out, int n, float eps) {
    double ss = 0;
    for (int i = 0; i < n; i++) {
        ss += (double)x[i] * (double)x[i];
    }
    const float inv = 1.f / std::sqrt((float)(ss / (double)n) + eps);
    for (int i = 0; i < n; i++) {
        out[i] = x[i] * inv * w[i];
    }
}

// Dequantize one row and dot it with x.  This is deliberately simple: the CPU
// path is the oracle, and it is the only path that has to understand every type
// (including NVFP4 with its per-expert scale).
float row_dot(uint32_t type, const void * row, const float * x, int K) {
    if (type == GGML_TYPE_F32) {
        return dot_f32((const float *)row, x, K);
    }
    thread_local std::vector<float> buf;
    buf.resize((size_t)K);
    dequantize_row(type, row, buf.data(), K);
    return dot_f32(buf.data(), x, K);
}

void matvec(const void * w, uint32_t type, int K, int N, const float * x, float * out, float alpha = 1.f,
            const float * residual = nullptr) {
    const size_t rb = quant_row_bytes(type, K);
    if (type == GGML_TYPE_F32) {
        par(N, [&](int n) {
            const float v = dot_f32((const float *)w + (size_t)n * K, x, K);
            out[n] = alpha * v + (residual ? residual[n] : 0.f);
        });
        return;
    }
    par(N, [&](int n) {
        thread_local std::vector<float> buf;
        buf.resize((size_t)K);
        dequantize_row(type, (const char *)w + (size_t)n * rb, buf.data(), K);
        const float v = dot_f32(buf.data(), x, K);
        out[n] = alpha * v + (residual ? residual[n] : 0.f);
    });
}

void expert_matvec(const void * plane, uint32_t type, int K, int N, const float * x, float * out, float scale) {
    const size_t rb = quant_row_bytes(type, K);
    par(N, [&](int n) {
        thread_local std::vector<float> buf;
        buf.resize((size_t)K);
        dequantize_row(type, (const char *)plane + (size_t)n * rb, buf.data(), K);
        out[n] = scale * dot_f32(buf.data(), x, K);
    });
}

float expert_scale(const float * scale, int count, int e) {
    if (!scale || count <= 0) {
        return 1.f;
    }
    return scale[count == 1 ? 0 : e];
}

struct Host {
    const model * m = nullptr;
    const hparams * hp = nullptr;
    const inkling2_hparams * d = nullptr;
    int n_embd = 0, n_head = 0, n_head_kv = 0, hd = 0, kv_dim = 0;
    int n_rel = 0, extent = 0, window = 0, conv_k = 0, conv_hist = 0, conv_ch = 0;
    int max_seq = 0;
    float eps = 0.f;
    // per visit
    std::vector<std::vector<float>> kst, vst; // [cap][kv_dim]
    std::vector<std::vector<float>> conv;     // [hist][conv_ch]
    std::vector<int> cap;
};

int kv_index(const Host & h, int v, int pos) {
    const int c = h.cap[(size_t)v];
    return c > 0 ? pos % c : pos;
}

void kv_store(Host & h, int v, int pos, const float * kcur, const float * vcur) {
    const int idx = kv_index(h, v, pos);
    std::memcpy(&h.kst[(size_t)v][(size_t)idx * h.kv_dim], kcur, (size_t)h.kv_dim * sizeof(float));
    std::memcpy(&h.vst[(size_t)v][(size_t)idx * h.kv_dim], vcur, (size_t)h.kv_dim * sizeof(float));
}

// Causal short convolution with a residual; `dynamic` adds input-dependent taps
// per head on the full-attention K/V projections.
void shortconv(Host & h, int v, const float * cur, const wt & w, const float * dynamic, int n_ch, int offset,
               float * out) {
    const int k = h.conv_k;
    std::vector<float> x((size_t)k * (size_t)n_ch);
    float * hist = h.conv[(size_t)v].data() + (size_t)offset;
    for (int lag = 0; lag < h.conv_hist; lag++) {
        std::memcpy(&x[(size_t)lag * n_ch], hist + (size_t)lag * h.conv_ch, (size_t)n_ch * sizeof(float));
    }
    std::memcpy(&x[(size_t)(k - 1) * n_ch], cur, (size_t)n_ch * sizeof(float));

    const float * wp = (const float *)w.data;
    for (int c = 0; c < n_ch; c++) {
        float s = 0.f;
        for (int lag = 0; lag < k; lag++) {
            s += x[(size_t)lag * n_ch + c] * wp[(size_t)c * k + lag];
        }
        out[c] = s;
    }
    if (dynamic) {
        const int n_heads = n_ch / h.hd;
        const int per_head = n_ch / n_heads;
        for (int lag = 0; lag < k; lag++) {
            const float * win = &x[(size_t)(k - 1 - lag) * n_ch];
            for (int c = 0; c < n_ch; c++) {
                const int hh = c / per_head;
                out[c] += win[c] * dynamic[(size_t)hh * k + lag];
            }
        }
    }
    const float inv = 1.f / std::sqrt((float)((dynamic ? 2 : 1) * k + 1));
    for (int c = 0; c < n_ch; c++) {
        out[c] = (cur[c] + out[c]) * inv;
    }
    // keep the last k-1 inputs
    for (int lag = 0; lag < h.conv_hist; lag++) {
        std::memcpy(hist + (size_t)lag * h.conv_ch, &x[(size_t)(lag + 1) * n_ch], (size_t)n_ch * sizeof(float));
    }
}

// Attention-residual depth mix: states are [norm(block_last), ..., norm(block_0),
// norm(cur)], queried by the learned per-layer / per-output query matrix.
// The result is query-major: out[q*n_embd + d].
void depth_mix(const Host & h, const std::vector<std::vector<float>> & blocks, const float * cur, const float * query,
               int nq, float * out) {
    const int S = (int)blocks.size() + 1;
    std::vector<float> states((size_t)S * h.n_embd);
    int s = 0;
    for (int i = (int)blocks.size() - 1; i >= 0; i--, s++) {
        rms_no_weight(blocks[(size_t)i].data(), &states[(size_t)s * h.n_embd], h.n_embd, 1e-6f);
    }
    rms_no_weight(cur, &states[(size_t)s * h.n_embd], h.n_embd, 1e-6f);

    const float scale = 1.f / std::sqrt((float)h.n_embd);
    std::vector<float> scores((size_t)S);
    for (int q = 0; q < nq; q++) {
        const float * qv = query + (size_t)q * h.n_embd;
        float mx = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < S; i++) {
            scores[(size_t)i] = dot_f32(&states[(size_t)i * h.n_embd], qv, h.n_embd) * scale;
            mx = std::max(mx, scores[(size_t)i]);
        }
        float sum = 0.f;
        for (int i = 0; i < S; i++) {
            scores[(size_t)i] = std::exp(scores[(size_t)i] - mx);
            sum += scores[(size_t)i];
        }
        float * o = out + (size_t)q * h.n_embd;
        std::memset(o, 0, (size_t)h.n_embd * sizeof(float));
        for (int i = 0; i < S; i++) {
            const float p = scores[(size_t)i] / sum;
            const float * st = &states[(size_t)i * h.n_embd];
            for (int d = 0; d < h.n_embd; d++) {
                o[d] += p * st[d];
            }
        }
    }
}

// (1 - forget(cur,message)) * cur + gain(cur,message) * message
void control(const Host & h, const inkling2_layer & L, int ctrl, const float * cur, const float * message,
             float * out) {
    const int E = h.n_embd;
    std::vector<float> gate((size_t)2 * E);
    std::memcpy(gate.data(), cur, (size_t)E * sizeof(float));
    std::memcpy(gate.data() + E, message, (size_t)E * sizeof(float));
    rms_no_weight(gate.data(), gate.data(), 2 * E, 1e-6f);

    const int r = L.loop_ctrl_down[ctrl].N; // gate rank (64)
    std::vector<float> g((size_t)r), gain((size_t)E), forget((size_t)E);
    matvec(L.loop_ctrl_down[ctrl].data, L.loop_ctrl_down[ctrl].type, 2 * E, r, gate.data(), g.data());
    matvec(L.loop_ctrl_gain[ctrl].data, L.loop_ctrl_gain[ctrl].type, r, E, g.data(), gain.data());
    matvec(L.loop_ctrl_forget[ctrl].data, L.loop_ctrl_forget[ctrl].type, r, E, g.data(), forget.data());
    for (int d = 0; d < E; d++) {
        const float f = std::tanh(forget[(size_t)d]);
        const float gg = std::tanh(gain[(size_t)d]);
        out[d] = cur[d] - f * cur[d] + gg * message[d];
    }
}

struct Blocks {
    std::vector<std::vector<float>> list;
    // bank used by a repeated pass: earlier pass's blocks after its first core
    // block plus that pass's output
    std::vector<std::vector<float>> bank;
    std::vector<float> bank_out;
    bool has_bank = false;
};

void layer(Host & h, int v, int phys, int ip, int pass, Blocks & bs, const float * in, float * out, int pos) {
    const inkling2_layer & L = inkling2_layer_of(h.m->layers[(size_t)phys]);
    const int E = h.n_embd;
    const std::vector<float> inpSA(in, in + E);

    // ---- attention inputs (depth mix, then the cross-pass controller) ----
    std::vector<float> mixbuf;
    std::vector<float> inputs[3];
    for (int j = 0; j < 3; j++) {
        inputs[j].assign((size_t)E, 0.f);
    }
    if (L.attn_res_query) {
        const int nq = L.attn_res_query_count;
        mixbuf.resize((size_t)nq * E);
        depth_mix(h, bs.list, in, L.attn_res_query, nq, mixbuf.data());
        for (int j = 0; j < 3; j++) {
            const int q = nq == 1 ? 0 : j;
            std::memcpy(inputs[j].data(), mixbuf.data() + (size_t)q * E, (size_t)E * sizeof(float));
        }
    } else {
        for (int j = 0; j < 3; j++) {
            std::memcpy(inputs[j].data(), in, (size_t)E * sizeof(float));
        }
    }

    std::vector<float> messages;
    if (pass > 0 && bs.has_bank) {
        messages.resize((size_t)4 * E);
        depth_mix(h, bs.bank, bs.bank_out.data(), (const float *)L.loop_msg_query.data, 4, messages.data());
        for (int j = 0; j < 3; j++) {
            std::vector<float> c((size_t)E);
            control(h, L, j, inputs[j].data(), messages.data() + (size_t)j * E, c.data());
            inputs[j] = std::move(c);
        }
    }

    std::vector<float> xn[3];
    for (int j = 0; j < 3; j++) {
        xn[j].resize((size_t)E);
    }
    const bool is_swa = h.d->is_swa[phys];
    if (is_swa) {
        if (messages.empty()) {
            rms_weighted(inputs[0].data(), L.attn_norm, xn[0].data(), E, h.eps);
            xn[1] = xn[0];
            xn[2] = xn[0];
        } else {
            for (int j = 0; j < 3; j++) {
                rms_weighted(inputs[j].data(), L.attn_norm, xn[j].data(), E, h.eps);
            }
        }
    } else {
        rms_weighted(inputs[0].data(), L.q_inp_norm, xn[0].data(), E, h.eps);
        rms_weighted(inputs[1].data(), L.k_inp_norm, xn[1].data(), E, h.eps);
        rms_weighted(inputs[2].data(), L.v_inp_norm, xn[2].data(), E, h.eps);
    }

    // ---- Q/K/V and relative query ----
    const int qdim = h.n_head * h.hd;
    std::vector<float> q((size_t)qdim), kraw((size_t)h.kv_dim), vraw((size_t)h.kv_dim);
    std::vector<float> kcur((size_t)h.kv_dim), vcur((size_t)h.kv_dim), rcur((size_t)h.n_rel * h.n_head);
    std::vector<float> dynk, dynv;
    if (!is_swa) {
        dynk.resize((size_t)L.attn_k_conv_proj.N);
        dynv.resize((size_t)L.attn_v_conv_proj.N);
        matvec(L.attn_k_conv_proj.data, L.attn_k_conv_proj.type, E, L.attn_k_conv_proj.N, xn[1].data(), dynk.data());
        matvec(L.attn_v_conv_proj.data, L.attn_v_conv_proj.type, E, L.attn_v_conv_proj.N, xn[2].data(), dynv.data());
    }
    matvec(L.wq.data, L.wq.type, E, qdim, xn[0].data(), q.data());
    matvec(L.wk.data, L.wk.type, E, h.kv_dim, xn[1].data(), kraw.data());
    matvec(L.wv.data, L.wv.type, E, h.kv_dim, xn[2].data(), vraw.data());
    matvec(L.attn_rel.data, L.attn_rel.type, E, h.n_rel * h.n_head, xn[0].data(), rcur.data());

    shortconv(h, v, kraw.data(), L.attn_k_conv, is_swa ? nullptr : dynk.data(), h.kv_dim, 0, kcur.data());
    shortconv(h, v, vraw.data(), L.attn_v_conv, is_swa ? nullptr : dynv.data(), h.kv_dim, h.kv_dim, vcur.data());

    // Q clip (per-dimension per-head scale, then L2 clamp)
    const float qk_clip = h.d->qk_clip;
    for (int hh = 0; hh < h.n_head; hh++) {
        float * qh = &q[(size_t)hh * h.hd];
        double ss = 0;
        for (int dd = 0; dd < h.hd; dd++) {
            qh[dd] *= L.attn_q_clip[dd + (size_t)hh * h.hd];
            ss += (double)qh[dd] * qh[dd];
        }
        const float n = std::sqrt((float)ss);
        const float f = qk_clip / std::max(n, qk_clip);
        for (int dd = 0; dd < h.hd; dd++) {
            qh[dd] *= f;
        }
    }
    for (int hh = 0; hh < h.n_head_kv; hh++) {
        float * kh = &kcur[(size_t)hh * h.hd];
        double ss = 0;
        for (int dd = 0; dd < h.hd; dd++) {
            ss += (double)kh[dd] * kh[dd];
        }
        const float n = std::sqrt((float)ss);
        const float f = qk_clip / std::max(n, qk_clip);
        for (int dd = 0; dd < h.hd; dd++) {
            kh[dd] *= f;
        }
    }
    // V RMS norm
    for (int hh = 0; hh < h.n_head_kv; hh++) {
        rms_no_weight(&vcur[(size_t)hh * h.hd], &vcur[(size_t)hh * h.hd], h.hd, h.eps);
    }
    // Relative-query clip
    const float rel_clip = h.d->relative_clip;
    for (int hh = 0; hh < h.n_head; hh++) {
        float * rh = &rcur[(size_t)hh * h.n_rel];
        double ss = 0;
        for (int r = 0; r < h.n_rel; r++) {
            rh[r] *= L.attn_rel_clip[r + (size_t)hh * h.n_rel];
            ss += (double)rh[r] * rh[r];
        }
        const float n = std::sqrt((float)ss);
        const float f = rel_clip / std::max(n, rel_clip);
        for (int r = 0; r < h.n_rel; r++) {
            rh[r] *= f;
        }
    }

    // Log-scaled positions on the full-attention layers.
    float tau = 1.f;
    if (!is_swa) {
        tau = 1.f + h.d->log_scale_alpha * std::log(std::max(1.f, (float)(pos + 1) / (float)h.d->log_scale_floor));
        for (int i = 0; i < qdim; i++) {
            q[(size_t)i] *= tau;
        }
        for (int i = 0; i < h.n_rel * h.n_head; i++) {
            rcur[(size_t)i] *= tau;
        }
    }

    kv_store(h, v, pos, kcur.data(), vcur.data());

    // sink logits
    std::vector<float> sinks((size_t)h.n_head);
    matvec(L.attn_sink_proj.data, L.attn_sink_proj.type, E, h.n_head, xn[0].data(), sinks.data());

    // attention
    std::vector<float> att((size_t)qdim, 0.f);
    const float scale = 1.f / std::sqrt((float)h.hd);
    const int ratio = h.n_head / h.n_head_kv;
    const int kstart = is_swa ? std::max(0, pos - h.window + 1) : 0;
    std::vector<float> sc((size_t)(pos - kstart + 1));
    for (int hh = 0; hh < h.n_head; hh++) {
        const int kh = hh / ratio;
        const float * qh = &q[(size_t)hh * h.hd];
        const float * rh = &rcur[(size_t)hh * h.n_rel];
        float mx = 0.f; // the sink contributes exp(0)
        int idx = 0;
        for (int p = kstart; p <= pos; p++, idx++) {
            const int ki = kv_index(h, v, p);
            const float * kp = &h.kst[(size_t)v][(size_t)ki * h.kv_dim + (size_t)kh * h.hd];
            float s = dot_f32(qh, kp, h.hd) * scale;
            const int dist = pos - p;
            if (dist < h.extent) {
                const float * rb = L.attn_rel_bias + (size_t)dist * h.n_rel;
                float b = 0.f;
                for (int r = 0; r < h.n_rel; r++) {
                    b += rb[r] * rh[r];
                }
                s += b;
            }
            s -= sinks[(size_t)hh];
            sc[(size_t)idx] = s;
            mx = std::max(mx, s);
        }
        float sum = std::exp(-mx);
        float * ah = &att[(size_t)hh * h.hd];
        std::memset(ah, 0, (size_t)h.hd * sizeof(float));
        idx = 0;
        for (int p = kstart; p <= pos; p++, idx++) {
            const float e = std::exp(sc[(size_t)idx] - mx);
            sum += e;
            const int ki = kv_index(h, v, p);
            const float * vp = &h.vst[(size_t)v][(size_t)ki * h.kv_dim + (size_t)kh * h.hd];
            for (int dd = 0; dd < h.hd; dd++) {
                ah[dd] += e * vp[dd];
            }
        }
        const float inv = 1.f / sum;
        for (int dd = 0; dd < h.hd; dd++) {
            ah[dd] *= inv;
        }
    }

    // attention output gate, then wo
    std::vector<float> gate_out((size_t)qdim), attg((size_t)qdim), wo((size_t)E), post((size_t)E);
    matvec(L.wgate.data, L.wgate.type, E, qdim, xn[0].data(), gate_out.data());
    for (int i = 0; i < qdim; i++) {
        attg[(size_t)i] = att[(size_t)i] * sigmoidf_(gate_out[(size_t)i]);
    }
    matvec(L.wo.data, L.wo.type, qdim, E, attg.data(), wo.data());
    shortconv(h, v, wo.data(), L.attn_post_conv, nullptr, E, 2 * h.kv_dim, post.data());

    // residual / new attention-residual block
    std::vector<float> cur(E);
    if (ip % h.d->attn_res_block == 0) {
        bs.list.push_back(inpSA);
        cur = post;
    } else {
        for (int i = 0; i < E; i++) {
            cur[(size_t)i] = inpSA[(size_t)i] + post[(size_t)i];
        }
    }

    // ---- MoE ----
    const std::vector<float> ffn_inp = cur;
    std::vector<float> ffn_mix((size_t)E);
    if (pass > 0 && !messages.empty()) {
        depth_mix(h, bs.list, cur.data(), L.ffn_res_query, 1, ffn_mix.data());
        std::vector<float> c((size_t)E);
        control(h, L, 3, ffn_mix.data(), messages.data() + (size_t)3 * E, c.data());
        ffn_mix = std::move(c);
    } else {
        depth_mix(h, bs.list, cur.data(), L.ffn_res_query, 1, ffn_mix.data());
    }
    std::vector<float> xn2((size_t)E);
    rms_weighted(ffn_mix.data(), L.ffn_norm, xn2.data(), E, h.eps);

    const int n_exp = h.hp->n_expert;
    const int topk = h.hp->n_expert_used;
    const int ff = h.hp->n_ff_exp;
    std::vector<float> logits((size_t)n_exp), probs((size_t)n_exp), sel((size_t)n_exp);
    matvec(L.ffn_gate_inp.data, L.ffn_gate_inp.type, E, n_exp, xn2.data(), logits.data());
    for (int e = 0; e < n_exp; e++) {
        probs[(size_t)e] = sigmoidf_(logits[(size_t)e]);
        sel[(size_t)e] = probs[(size_t)e] + (L.ffn_exp_probs_b ? L.ffn_exp_probs_b[e] : 0.f);
    }
    std::vector<int> ids((size_t)topk);
    for (int j = 0; j < topk; j++) {
        int best = -1;
        for (int e = 0; e < n_exp; e++) {
            bool used = false;
            for (int k = 0; k < j; k++) {
                used = used || ids[(size_t)k] == e;
            }
            if (used) {
                continue;
            }
            if (best < 0 || sel[(size_t)e] > sel[(size_t)best]) {
                best = e;
            }
        }
        ids[(size_t)j] = best;
    }
    float wsum = 1e-20f;
    for (int j = 0; j < topk; j++) {
        wsum += probs[(size_t)ids[(size_t)j]];
    }
    const float wscale = h.hp->expert_weights_scale / wsum;

    const size_t gu_rb = quant_row_bytes(L.gate_up_type, E);
    const size_t dn_rb = quant_row_bytes(L.down_type, ff);
    const char * gu = (const char *)L.gate_up_data;
    const char * dn = (const char *)L.down_data;
    std::vector<float> acc((size_t)E, 0.f), g((size_t)ff), u((size_t)ff), hh((size_t)ff), down((size_t)E);
    for (int j = 0; j < topk; j++) {
        const int e = ids[(size_t)j];
        const float gs = expert_scale(L.gate_up_scale, L.gate_up_scale ? h.hp->n_expert : 0, e);
        const float ds = expert_scale(L.down_scale, L.down_scale ? h.hp->n_expert : 0, e);
        const char * gp = gu + (size_t)e * (size_t)ff * 2 * gu_rb; // plane = [2*ff][K]
        const char * up = gp + (size_t)ff * gu_rb;
        expert_matvec(gp, L.gate_up_type, E, ff, xn2.data(), g.data(), gs);
        expert_matvec(up, L.gate_up_type, E, ff, xn2.data(), u.data(), gs);
        for (int i = 0; i < ff; i++) {
            const float beta = h.d->situ_beta;
            const float lb = h.d->situ_linear_beta;
            const float a = beta * std::tanh(g[(size_t)i] / beta) * sigmoidf_(g[(size_t)i]);
            const float b = lb * std::tanh(u[(size_t)i] / lb);
            hh[(size_t)i] = a * b;
        }
        const char * dp = dn + (size_t)e * (size_t)E * dn_rb; // plane = [E][ff]
        expert_matvec(dp, L.down_type, ff, E, hh.data(), down.data(), ds);
        const float w = wscale * probs[(size_t)e];
        for (int i = 0; i < E; i++) {
            acc[(size_t)i] += w * down[(size_t)i];
        }
    }

    std::vector<float> ffn_post((size_t)E), res((size_t)E);
    shortconv(h, v, acc.data(), L.ffn_post_conv, nullptr, E, 2 * h.kv_dim + E, ffn_post.data());
    for (int i = 0; i < E; i++) {
        res[(size_t)i] = ffn_inp[(size_t)i] + ffn_post[(size_t)i];
    }
    std::memcpy(out, res.data(), (size_t)E * sizeof(float));
}


struct Gen {
    Host h;
    Blocks bs;
    std::vector<float> cur, tmp;
};
// ---------------------------------------------------------------------------
// Architecture-owned exact-prefix cache.  A prompt that extends the snapshot
// resumes after the common token prefix; a fully cached prompt reuses the
// cached final logits.
bool ink_pc_enabled() {
    const char * e = si::env::str("PF_PREFIX_CACHE");
    return !(e && atoi(e) == 0);
}

size_t ink_common_prefix(const inkling2_cache * c, const model & m, const std::vector<int> & prompt) {
    if (!c || !ink_pc_enabled() || c->model != &m || c->tokens.empty()) {
        return 0;
    }
    if (c->tokens.size() > prompt.size()) {
        return 0; // the cached logits are for a longer prompt; a shorter prefix has none
    }
    size_t n = c->tokens.size();
    size_t i = 0;
    while (i < n && c->tokens[i] == prompt[i]) {
        i++;
    }
    return i;
}

bool ink_pc_restore_host(const inkling2_cache & c, Gen & g, size_t n) {
    Host & h = g.h;
    size_t need_cv = 0;
    for (int v = 0; v < h.d->n_visit; v++) {
        need_cv += h.conv[(size_t)v].size();
        if (h.d->visit_full_attn[v]) {
            if ((int)n > h.cap[(size_t)v]) {
                return false;
            }
        } else if (c.cap[(size_t)v] != h.cap[(size_t)v]) {
            return false;
        }
    }
    if (c.conv.size() != need_cv) {
        return false;
    }
    size_t off = 0;
    for (int v = 0; v < h.d->n_visit; v++) {
        const int slen = c.cap[(size_t)v];
        if (h.d->visit_full_attn[v]) {
            for (int p = 0; p < (int)n; p++) {
                for (int d = 0; d < h.kv_dim; d++) {
                    h.kst[(size_t)v][(size_t)p * h.kv_dim + d] = ggml_half_to_float(c.kv[off++]);
                    h.vst[(size_t)v][(size_t)p * h.kv_dim + d] = ggml_half_to_float(c.kv[off++]);
                }
            }
        } else {
            for (int i = 0; i < slen * h.kv_dim; i++) {
                h.kst[(size_t)v][(size_t)i] = ggml_half_to_float(c.kv[off++]);
                h.vst[(size_t)v][(size_t)i] = ggml_half_to_float(c.kv[off++]);
            }
        }
    }
    // conv is visit-major, hist*conv_ch each
    size_t coff = 0;
    for (int v = 0; v < h.d->n_visit; v++) {
        for (size_t i = 0; i < h.conv[(size_t)v].size(); i++) {
            h.conv[(size_t)v][i] = c.conv[coff++];
        }
    }
    return true;
}

void ink_pc_snapshot_host(inkling2_cache & c, const model & m, Gen & g, const std::vector<int> & prompt,
                          const std::vector<float> & logits) {
    if (!ink_pc_enabled()) {
        return;
    }
    Host & h = g.h;
    const size_t n = prompt.size();
    size_t kv_sz = 0, cv_sz = 0;
    for (int v = 0; v < h.d->n_visit; v++) {
        kv_sz += (size_t)2 * (h.d->visit_full_attn[v] ? n : (size_t)h.cap[(size_t)v]) * h.kv_dim;
        cv_sz += h.conv[(size_t)v].size();
    }
    const size_t bytes = kv_sz * 2 + cv_sz * 4 + logits.size() * 4;
    if (bytes > (size_t)1024 * 1024 * 1024) {
        return;
    }
    c.model = &m;
    c.tokens = prompt;
    c.cap.resize((size_t)h.d->n_visit);
    c.kv.resize(kv_sz);
    c.conv.resize(cv_sz);
    c.logits = logits;
    c.len = (int)n;
    size_t off = 0, coff = 0;
    for (int v = 0; v < h.d->n_visit; v++) {
        const int len = h.d->visit_full_attn[v] ? (int)n : h.cap[(size_t)v];
        c.cap[(size_t)v] = len;
        for (int i = 0; i < len * h.kv_dim; i++) {
            c.kv[off++] = ggml_float_to_half(h.kst[(size_t)v][(size_t)i]);
            c.kv[off++] = ggml_float_to_half(h.vst[(size_t)v][(size_t)i]);
        }
        for (size_t i = 0; i < h.conv[(size_t)v].size(); i++) {
            c.conv[coff++] = h.conv[(size_t)v][i];
        }
    }
}




void init_host(Gen & g, const model & m, int max_seq) {
    const hparams & hp = m.hp;
    const inkling2_hparams & d = inkling2_hp(hp);
    Host & h = g.h;
    h.m = &m;
    h.hp = &hp;
    h.d = &d;
    h.n_embd = hp.n_embd;
    h.n_head = hp.n_head;
    h.n_head_kv = hp.n_head_kv;
    h.hd = hp.head_dim;
    h.kv_dim = d.kv_dim;
    h.n_rel = d.n_relative;
    h.extent = d.relative_extent;
    h.window = d.sliding_window;
    h.conv_k = d.conv_k;
    h.conv_hist = d.conv_hist;
    h.conv_ch = d.conv_channels;
    h.max_seq = std::max(1, max_seq);
    h.eps = hp.rms_eps;
    h.kst.resize((size_t)d.n_visit);
    h.vst.resize((size_t)d.n_visit);
    h.conv.resize((size_t)d.n_visit);
    h.cap.resize((size_t)d.n_visit);
    for (int v = 0; v < d.n_visit; v++) {
        const bool full = d.visit_full_attn[v];
        const int cap = full ? h.max_seq : std::min(h.window, h.max_seq + h.window);
        h.cap[(size_t)v] = cap;
        h.kst[(size_t)v].assign((size_t)cap * h.kv_dim, 0.f);
        h.vst[(size_t)v].assign((size_t)cap * h.kv_dim, 0.f);
        h.conv[(size_t)v].assign((size_t)h.conv_hist * h.conv_ch, 0.f);
    }
    g.cur.assign((size_t)h.n_embd, 0.f);
    g.tmp.assign((size_t)h.n_embd, 0.f);
}

void forward_token(Gen & g, int token, const float * img, int pos, std::vector<float> * logits) {
    Host & h = g.h;
    const inkling2_hparams & d = *h.d;
    const int E = h.n_embd;

    // input embedding (text) or the vision tower's row (already in model space)
    std::vector<float> x((size_t)E);
    if (img) {
        std::memcpy(x.data(), img, (size_t)E * sizeof(float));
    } else {
        const wt & te = h.m->tok_embd;
        thread_local std::vector<float> deq;
        deq.resize((size_t)E);
        dequantize_row(te.type, (const char *)te.data + (size_t)token * quant_row_bytes(te.type, E), deq.data(), E);
        rms_weighted(deq.data(), inkling2_extras(*h.m).tok_norm, x.data(), E, h.eps);
    }
    std::memcpy(g.cur.data(), x.data(), (size_t)E * sizeof(float));

    g.bs.list.clear();
    g.bs.bank.clear();
    g.bs.bank_out.clear();
    g.bs.has_bank = false;

    std::vector<std::vector<float>> prelude_blocks;
    std::vector<float> prelude;
    int v = 0;
    for (int il = 0; il < d.core_start; il++, v++) {
        layer(h, v, il, il, 0, g.bs, g.cur.data(), g.tmp.data(), pos);
        g.cur.swap(g.tmp);
    }
    prelude = g.cur;
    prelude_blocks = g.bs.list;

    for (int pass = 0; pass < d.loop_passes; pass++) {
        std::vector<std::vector<float>> bank;
        std::vector<float> bank_out;
        if (pass > 0) {
            const size_t keep = prelude_blocks.size() + 1;
            for (size_t i = keep; i < g.bs.list.size(); i++) {
                bank.push_back(g.bs.list[i]);
            }
            bank_out = g.cur;
            g.cur = prelude;
            g.bs.list = prelude_blocks;
        }
        g.bs.bank = bank;
        g.bs.bank_out = bank_out;
        g.bs.has_bank = pass > 0;
        for (int ip = d.core_start; ip < d.core_end; ip++, v++) {
            layer(h, v, ip, ip, pass, g.bs, g.cur.data(), g.tmp.data(), pos);
            g.cur.swap(g.tmp);
        }
    }
    g.bs.bank.clear();
    g.bs.bank_out.clear();
    g.bs.has_bank = false;
    for (int il = d.core_end; il < d.n_phys; il++, v++) {
        layer(h, v, il, il, 0, g.bs, g.cur.data(), g.tmp.data(), pos);
        g.cur.swap(g.tmp);
    }

    if (!logits) {
        return;
    }
    // output: depth mix with the output query, final norm, LM head, softcap
    std::vector<float> mix((size_t)E), xn((size_t)E);
    depth_mix(h, g.bs.list, g.cur.data(), inkling2_extras(*h.m).output_res_query, 1, mix.data());
    rms_weighted(mix.data(), h.m->output_norm, xn.data(), E, h.eps);
    logits->assign((size_t)h.hp->n_vocab, 0.f);
    matvec(h.m->output.data, h.m->output.type, E, h.hp->n_vocab, xn.data(), logits->data());
    if (d.final_softcap > 0.f) {
        const float cap = d.final_softcap;
        for (float & z : *logits) {
            z = cap * std::tanh(z / cap);
        }
    }
}

} // namespace

std::vector<int> inkling2_generate(model & m, tokenizer & tk, const std::vector<int> & prompt, const mm_prompt * mm,
                                   const gen_params & gp, const std::function<bool(int)> & cb,
                                   std::vector<float> * first_logits, size_t * cached_tokens,
                                   inkling2_cache * cache) {
    if (cached_tokens) {
        *cached_tokens = 0;
    }
    if (prompt.empty()) {
        return {};
    }
    const int max_seq = std::max((int)prompt.size() + gp.max_tokens + 1, 1);
    Gen g;
    init_host(g, m, max_seq);

    const inkling2_hparams & d = inkling2_hp(m.hp);
    const bool has_media = mm && !mm->img_row.empty()
                           && std::any_of(mm->img_row.begin(), mm->img_row.end(), [](int r) { return r >= 0; });
    const size_t pc_n = has_media ? 0 : ink_common_prefix(cache, m, prompt);
    size_t pc_ok = 0;
    if (pc_n > 0 && ink_pc_restore_host(*cache, g, pc_n)) {
        pc_ok = pc_n;
        if (cached_tokens) {
            *cached_tokens = pc_n;
        }
        si::logf("[inkling2] prefix reuse %zu/%zu tokens\n", pc_n, prompt.size());
    }
    const int E = m.hp.n_embd;
    auto img_of = [&](size_t i) -> const float * {
        if (!mm || mm->embd.empty() || i >= mm->img_row.size()) {
            return nullptr;
        }
        const int r = mm->img_row[i];
        if (r < 0 || (size_t)r >= (size_t)(mm->n_rows > 0 ? mm->n_rows : (int)(mm->embd.size() / (size_t)E))) {
            return nullptr;
        }
        return mm->embd.data() + (size_t)r * E;
    };

    std::vector<float> logits;
    const bool dbg = si::env::flag("PF_INK_DBG");
    if (dbg) {
        std::fprintf(stderr, "[ink] prompt ids:");
        for (int id : prompt) {
            std::fprintf(stderr, " %d", id);
        }
        std::fprintf(stderr, "\n");
    }
    if (pc_ok == prompt.size() && cache && !cache->logits.empty()) {
        logits = cache->logits;
    } else {
        for (size_t i = pc_ok; i < prompt.size(); i++) {
            logits.clear();
            forward_token(g, prompt[i], img_of(i), (int)i, &logits);
        }
    }
    (void)d;
    if (cache && !has_media && pc_ok != prompt.size() && !logits.empty()) {
        ink_pc_snapshot_host(*cache, m, g, prompt, logits);
    }
    if (dbg && !logits.empty()) {
        std::vector<int> top(logits.size());
        for (size_t i = 0; i < top.size(); i++) {
            top[i] = (int)i;
        }
        std::partial_sort(top.begin(), top.begin() + 10, top.end(),
                          [&](int a, int b) { return logits[(size_t)a] > logits[(size_t)b]; });
        std::fprintf(stderr, "[ink] top:");
        for (int j = 0; j < 10; j++) {
            std::fprintf(stderr, " %d(%s)=%.4f", top[(size_t)j], tk.token_piece(top[(size_t)j]).c_str(),
                         logits[(size_t)top[(size_t)j]]);
        }
        std::fprintf(stderr, "\n");
    }
    if (first_logits) {
        *first_logits = logits;
    }

    sampler_state ss;
    ss.seed(gp.seed ? gp.seed : std::random_device{}());
    std::vector<int> ids = prompt;
    std::vector<int> out;
    int pos = (int)prompt.size();
    auto dbg_top = [&](int step, int tok) {
        if (!dbg || logits.empty()) {
            return;
        }
        std::vector<int> top(logits.size());
        for (size_t i = 0; i < top.size(); i++) {
            top[i] = (int)i;
        }
        std::partial_sort(top.begin(), top.begin() + 6, top.end(),
                          [&](int a, int b) { return logits[(size_t)a] > logits[(size_t)b]; });
        std::fprintf(stderr, "[ink] step %d pos %d pick %d(%s) top:", step, pos - 1, tok,
                     tk.token_piece(tok).c_str());
        for (int j = 0; j < 6; j++) {
            std::fprintf(stderr, " %d(%s)=%.3f", top[(size_t)j], tk.token_piece(top[(size_t)j]).c_str(),
                         logits[(size_t)top[(size_t)j]]);
        }
        std::fprintf(stderr, "\n");
    };
    for (int step = 0; step < gp.max_tokens; step++) {
        const int tok = sample_token(logits.data(), (int)logits.size(), gp, ids, ss);
        dbg_top(step, tok);
        if (!gp.ignore_eos && (tok == tk.eos_id || tok == tk.eot_id)) {
            break;
        }
        out.push_back(tok);
        if (cb && !cb(tok)) {
            break;
        }
        ids.push_back(tok);
        if (step + 1 >= gp.max_tokens) {
            break;
        }
        logits.clear();
        forward_token(g, tok, nullptr, pos++, &logits);
    }
    return out;
}

} // namespace si
