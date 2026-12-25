#include "log.h"

// DeepSeek-V4.1-Flash's dense linear stores, moved out of generic engine.cpp so
// the generic engine has no architecture-specific store setup.  The member
// declaration stays in engine.h (it is one architecture method, and the
// architecture-boundary gate excludes the header).
#include "engine.h"

#include "arch/deepseek41/accessors.h"
#include "arch/deepseek41/dense_store.h"
#include "arch/deepseek41/hparams.h"
#include "kernels.h"
#include "quant.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include "common/env.h"

namespace si {

int ds41_batch_pf_m() {
    static const int m = [] {
        const int v = si::env::i32("PF_DS41_BATCH_PF", 128);
        if (v == 0) {
            return 0;
        }
        return (v == 8 || v == 16 || v == 32 || v == 64 || v == 128 || v == 256) ? v : 128;
    }();
    return m;
}

void ds41_gemv_rows(sycl::queue & q, dnnl_gemm * D, gemv_seg * dseg, const void * w, uint32_t type, int K, int N,
                    const float * x, int x_stride, float * out, int out_stride, int M,
                    const float * residual, float alpha) {
    if (M <= 0 || K <= 0 || N <= 0) {
        return;
    }
    // The store is the same instance decode uses.  With the batch knob on its
    // cap_M is 8 (nat_gemm's window), so a bigger chunk is split into 8-row
    // sub-batches instead of asking for an M the instance cannot serve.
    const bool stored = D && (K % 32) == 0 && (D->has_weight_k5(w) || D->has_weight(w));
    auto raw = [&](int m0, int rows) {
        // One TB=1 GEMV per row: the batched (TB>1) generic dequant kernel is
        // not universally available (it needs a per-type batched path), while
        // the oneDNN store above is the measured fast route.  This fallback is
        // only for stores/shapes that route cannot serve.
        for (int t = 0; t < rows; t++) {
            const int m = m0 + t;
            gemv_seg s{};
            s.w = w;
            s.type = type;
            s.K = K;
            s.n_rows = N;
            s.x = x + (size_t)m * (size_t)x_stride;
            s.x_stride = x_stride;
            s.out = out + (size_t)m * (size_t)out_stride;
            s.out_stride = out_stride;
            s.residual = residual ? residual + (size_t)m * (size_t)out_stride : nullptr;
            s.alpha = alpha;
            q.memcpy(dseg, &s, sizeof(s)); // in-order: the launch below reads this copy
            gemv_group_launch(q, type, dseg, 1, N, 1, K / 256, 0);
        }
    };
    if (!stored) {
        raw(0, M);
        return;
    }
    for (int m0 = 0; m0 < M; m0 += kDs41BatchGemvM) {
        const int rows = std::min(kDs41BatchGemvM, M - m0);
        auto v = D->quantize(x + (size_t)m0 * (size_t)x_stride, nullptr, x_stride, 0, rows, K, true);
        if (v.valid() && D->gemm(v, w, residual ? residual + (size_t)m0 * (size_t)out_stride : nullptr, alpha,
                                 rows, K, out + (size_t)m0 * (size_t)out_stride, out_stride)) {
            continue;
        }
        raw(m0, rows);
    }
}

// DeepSeek-V4.1-Flash's dense linear stores (see engine.h).  Its GPU forward is
// per-token M=1 and reads every dense weight through ds41_gpu_state::gemv1, so
// the generic seg_plan stores never applied to it: Q5_K went through the raw
// fp32-dequant GEMV at 110 GB/s.  The k5 store keeps the native 5-bit values
// (no re-quantization, 0.75 B/w) and its M=1 GEMV measures 249 GB/s.  Q8_0 has
// no native store; PF_DS41_DENSE_Q8 registers the ordinary per-32-group int8
// conversion for it (measured worst per-row rel 2.2e-4, but neutral on time).
//
// The key is the host tensor pointer: a converted tensor skips its raw device
// upload, so engine::wkey(dev, t.data) returns the host pointer - and that is
// what the forward passes to gemv1.  PF_DS41_DENSE_STORE=0 restores the raw
// GEMV (the exact A/B: nothing is registered and the raw upload happens).
bool engine::setup_ds41_dense_store() {
    if (!dnnl_gemm_enabled(q)) {
        return false;
    }
    const char * es = si::env::str("PF_DS41_DENSE_STORE");
    if (es && atoi(es) == 0) {
        return false;
    }
    // Q8_0 has no native store; the ordinary per-32-group int8 conversion is
    // *not* the 0.98% generic re-quantization here: Q8_0 already carries one
    // f16 scale per 32 values, so the conversion keeps its own grid (measured
    // worst per-row rel 2.2e-4 against the same fp32 dot, below the k5 store's
    // 1.1e-3, because the activation quantization dominates).  It is an A/B and
    // **off** by default: the interleaved 3-rep cell measured decode 124.3
    // (k5 only) vs 125.0 (with the 80 int8 stores) ms/token, i.e. no time win
    // here - the Q8_0 projections are 372 MB of a 6.3 GB dense stream - so the
    // default keeps the raw Q8_0 GEMV and its exact weights.
    const bool add_q8 = si::env::i32("PF_DS41_DENSE_Q8", 1) != 0;
    const bool add_q6 = si::env::i32("PF_DS41_DENSE_Q6", 1) != 0;
    // Diagnostic bisection: PF_DS41_DENSE_ONLY=wq_b,wo_a,... registers only the
    // named groups (the others keep their raw upload and GEMV), so a store that
    // changes the stream can be isolated to one tensor class.
    const char * only = si::env::str("PF_DS41_DENSE_ONLY");
    auto want = [&](const char * tag) { return !only || std::strstr(only, tag) != nullptr; };
    const ds41_hparams & d = ds41_hp(m.hp);
    dnnl_dev_.clear();
    dnnl_dev_.resize(backends_.size());
    for (size_t dd = 0; dd < backends_.size(); dd++) {
        if (dev_kind_[dd] != 0 || !dev_queues_[dd]) {
            continue; // the ds41 GPU forward requires an all-GPU layer map
        }
        // Decode-only by default: one row per GEMV, so the prefill-capacity
        // scratch (360 MB/card) and the k5 expansion scratch (662 MB for the
        // head alone) would be dead VRAM.  With PF_DS41_BATCH_PF the SAME
        // instance is widened to 8 rows (nat_gemm's batched window) - no second
        // weight copy, no head expansion, and decode's M=1 path is unchanged.
        dnnl_dev_[dd] = std::make_unique<dnnl_gemm>(*dev_queues_[dd], ds41_batch_pf_m() > 0 ? kDs41BatchGemvM : 2,
                                                   8192);
    }
    size_t n_k5 = 0, n_i8 = 0;
    uint64_t bytes = 0;
    // the stores are device memory this engine owns, so they must be in the
    // per-device accounting the control plane reports as free memory
    std::vector<uint64_t> dev_bytes(backends_.size(), 0);
    // `key` identifies the store and equals the pointer gemv1 receives;
    // `host_data` is where the packed rows start (the tensor base, or a group's
    // byte offset inside a stacked tensor such as wo_a).
    auto reg_k5 = [&](int dev, const void * key, const void * host_data, uint32_t type, int K, int N) {
        dnnl_gemm * D = dnnl_for(dev);
        if (!D || !key || !host_data || type != 13 || K <= 0 || N <= 0 || (K % 32) != 0) {
            return;
        }
        if (D->add_weight_k5(key, host_data, type, K, N)) {
            const uint64_t b =
                (uint64_t)((double)K * (double)N * 0.75) + 2ull * (uint64_t)(K / 32) * (uint64_t)N * 2;
            n_k5++;
            bytes += b;
            if ((size_t)dev < dev_bytes.size()) {
                dev_bytes[(size_t)dev] += b;
            }
        }
    };
    // Every dense tensor with a oneDNN-convertible type goes through the
    // int8 store.  Earlier this only registered Q5_K (k5) and, when the
    // PF_DS41_DENSE_Q8 A/B was set, wq_a/wkv.  The 1214 dense mix is 5.35 GB
    // Q8_0 + 2.27 GB Q6_K + float tensors: leaving the Q8_0/Q6_K projections on
    // the raw per-row GEMV made prefill read them once per token.  A Q8_0
    // int8 store has the same byte size as the GGUF rows; Q6_K adds ~30%
    // (2.94 GB vs 2.27 GB).  PF_DS41_DENSE_Q8=0 / PF_DS41_DENSE_Q6=0 isolate
    // the two groups as an A/B.
    auto reg_generic = [&](int dev, const void * key, const void * host_data, uint32_t type, int K, int N,
                           const char * tag) {
        dnnl_gemm * D = dnnl_for(dev);
        if (!D || !key || !host_data || !want(tag)) {
            return;
        }
        if (type == 13) {
            return; // handled by the native k5 store below
        }
        if ((type == 8 && !add_q8) || (type == 14 && !add_q6)) {
            return;
        }
        if (type != 8 && type != 14) {
            return;
        }
        if (!D->has_weight(key) && D->add_weight(key, host_data, type, K, N, /*eager=*/false, /*lazy=*/true)) {
            const uint64_t b = (uint64_t)K * (uint64_t)N + 2ull * (uint64_t)(K / 32) * (uint64_t)N;
            n_i8++;
            bytes += b;
            if ((size_t)dev < dev_bytes.size()) {
                dev_bytes[(size_t)dev] += b;
            }
        }
    };
    for (int li = 0; li < m.hp.n_layer; li++) {
        const int dev = layer_dev_[(size_t)li];
        if (dev < 0 || (size_t)dev >= dev_kind_.size() || dev_kind_[(size_t)dev] != 0) {
            continue;
        }
        const layer_t & L = m.layers[(size_t)li];
        const ds41_layer & D = ds41_layer_of(L);
        if (want("wq_b")) {
            reg_k5(dev, D.wq_b.data, D.wq_b.data, D.wq_b.type, D.wq_b.K, D.wq_b.N);
            reg_generic(dev, D.wq_b.data, D.wq_b.data, D.wq_b.type, D.wq_b.K, D.wq_b.N, "wq_b");
        }
        if (want("wq_a")) {
            reg_generic(dev, D.wq_a.data, D.wq_a.data, D.wq_a.type, D.wq_a.K, D.wq_a.N, "wq_a");
        }
        if (want("wkv")) {
            reg_generic(dev, D.wkv.data, D.wkv.data, D.wkv.type, D.wkv.K, D.wkv.N, "wkv");
        }
        if (want("wo_b")) {
            reg_k5(dev, D.wo_b.data, D.wo_b.data, D.wo_b.type, D.wo_b.K, D.wo_b.N);
            reg_generic(dev, D.wo_b.data, D.wo_b.data, D.wo_b.type, D.wo_b.K, D.wo_b.N, "wo_b");
        }
        // wo_a is one tensor holding out_group_count stacked groups; the GEMV
        // is called once per group with a byte offset into it, so each group is
        // its own store keyed at that offset.
        if (want("wo_a")) {
            const int out_g = d.out_group_count > 0 ? d.out_group_count : 1;
            const int out_rank = d.out_lora_rank > 0 ? d.out_lora_rank : 0;
            const int gsz = m.hp.n_head / out_g * d.kv_dim;
            const uint64_t row_b = (uint64_t)ggml_row_bytes(D.wo_a.type, (uint64_t)gsz);
            for (int g = 0; g < out_g; g++) {
                const char * key = (const char *)D.wo_a.data + (size_t)g * (size_t)out_rank * row_b;
                reg_k5(dev, key, key, D.wo_a.type, gsz, out_rank);
                reg_generic(dev, key, key, D.wo_a.type, gsz, out_rank, "wo_a");
            }
        }
        if (want("ffn")) {
            reg_k5(dev, L.ffn_gate.data, L.ffn_gate.data, L.ffn_gate.type, L.ffn_gate.K, L.ffn_gate.N);
            reg_generic(dev, L.ffn_gate.data, L.ffn_gate.data, L.ffn_gate.type, L.ffn_gate.K, L.ffn_gate.N,
                        "ffn");
            reg_k5(dev, L.ffn_up.data, L.ffn_up.data, L.ffn_up.type, L.ffn_up.K, L.ffn_up.N);
            reg_generic(dev, L.ffn_up.data, L.ffn_up.data, L.ffn_up.type, L.ffn_up.K, L.ffn_up.N, "ffn");
            reg_k5(dev, L.ffn_down.data, L.ffn_down.data, L.ffn_down.type, L.ffn_down.K, L.ffn_down.N);
            reg_generic(dev, L.ffn_down.data, L.ffn_down.data, L.ffn_down.type, L.ffn_down.K, L.ffn_down.N,
                        "ffn");
        }
        if (want("engram") && D.engram_kv.data) {
            reg_k5(dev, D.engram_kv.data, D.engram_kv.data, D.engram_kv.type, D.engram_kv.K, D.engram_kv.N);
            reg_generic(dev, D.engram_kv.data, D.engram_kv.data, D.engram_kv.type, D.engram_kv.K,
                        D.engram_kv.N, "engram");
        }
    }
    // The LM head runs on the primary device.  A tied head shares token_embd's
    // bytes, which the embed kernel reads as raw GGUF rows on the host, so it
    // cannot be replaced by a store.
    if (want("head") && m.output.data && m.output.data != m.tok_embd.data) {
        reg_k5(0, m.output.data, m.output.data, m.output.type, m.output.K, m.output.N);
    }
    if (n_k5 + n_i8 > 0) {
        if (dev_used_bytes_.size() < dev_bytes.size()) {
            dev_used_bytes_.resize(dev_bytes.size(), 0);
        }
        for (size_t d = 0; d < dev_bytes.size(); d++) {
            dev_used_bytes_[d] += dev_bytes[d];
        }
    }
    ds41x_.dense_store = (n_k5 + n_i8) > 0;
    if (ds41x_.dense_store) {
        si::logf(
                "[ds41] dense stores: %zu k5 + %zu int8 oneDNN tensors, %.0f MB%s "
                "(PF_DS41_DENSE_STORE=0 restores the raw GEMV)\n",
                n_k5, n_i8, (double)bytes / 1048576.0, add_q8 ? "" : " (Q8_0 kept raw)");
    } else {
        dnnl_dev_.clear();
    }
    return ds41x_.dense_store;
}

} // namespace si
