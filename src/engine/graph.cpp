#include "log.h"

#include "engine.h"
#include "device/device_profile.h"
#include "backend/gpu/kernels/moe_tiled.h" // the tiled prefill expert GEMM
#include "backend/cpu/cpu_types.h" // the cpu-partition MoE mirror
#include "backend/gpu/kernels/kernels.h" // the fused GDN decode/prefill kernel

#include <algorithm>
#include <numeric>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include "common/env.h"

namespace si {

// ---------------------------------------------------------------------------
bool engine::g_capturing_ = false;
struct capture_guard {
    capture_guard() {
        engine::g_capturing_ = true;
    }
    ~capture_guard() {
        engine::g_capturing_ = false;
    }
};
// The oneDNN guard is *not* tied to capture_guard: the single-device prefill
// graphs have always been recorded with oneDNN in the pass (mode 1 runs its
// GEMMs on oneDNN), and changing that is a separate question from the MTP
// verify, which is all-SYCL by construction.  Only a capture that declares it
// must be all-SYCL arms the guard.
struct dnnl_capture_guard {
    dnnl_capture_guard() {
        dnnl_set_capturing(true);
    }
    ~dnnl_capture_guard() {
        dnnl_set_capturing(false);
    }
};
static double prof_ci_t[256];
static long prof_ci_n[256];
static bool prof_on() {
    static bool p = si::env::flag("PF_PROF") && si::env::flag("PF_NOGRAPH");
    return p && !engine::g_capturing_;
}
static double prof_acc[16];
static long prof_calls = 0;

// row-offset copy of a plan segment: all token-major pointers move by
// row * tpb, the quantized activation views by row * (K*32) bytes
static gemv_seg row_offset_seg(const gemv_seg & s, int r, int tpb) {
    gemv_seg c = s;
    c.dev = s.dev;
    const size_t off = (size_t)r * tpb;
    c.x = s.x + off * s.x_stride;
    if (s.act_up) {
        c.act_up = s.act_up + off * s.x_stride;
    }
    c.out = s.out + off * s.out_stride;
    if (s.residual) {
        c.residual = s.residual + off * s.out_stride;
    }
    if (s.w8.vals) {
        c.x8 = s.x8 + (size_t)r * (size_t)s.w8.K * 32;
        c.xmeta = s.xmeta + (size_t)r * (s.w8.K / 32);
        c.xsumq = s.xsumq + (size_t)r * (s.w8.K / 16);
    }
    return c;
}
// ---------------------------------------------------------------------------
// The plan is a contract with record_forward: one group of calls per layer in
// build order (4 for a dense layer, 6 for a MoE one) plus an optional device-0
// head call, with layer_c0 marking each layer's first call.  record_forward
// consumes it through an incrementing cursor, so any skew miswires activations
// silently - validate both ends.
void seg_plan::validate(int n_layer, const char * what) const {
    auto fail = [&](const std::string & msg) {
        throw std::runtime_error(std::string("seg_plan::validate[") + what + "]: " + msg);
    };
    if (n_layer >= 0) {
        const int nl = n_layer;
        if ((int)layer_c0.size() != nl + 1) {
            fail("layer_c0 has " + std::to_string(layer_c0.size()) + " entries for " + std::to_string(nl) +
                 " layers");
        }
        if (layer_c0[0] != 0) {
            fail("layer_c0[0] != 0");
        }
        // The span per layer used to be the literal 4.  A MoE layer spends six
        // (two attention/GDN, the routed experts, the shared expert's gate/up and
        // down, and the epilogue that gates and adds the shared expert), so the
        // check is now that each layer's span is non-empty, the head index is
        // the call count, and the two agree.  That is the invariant the replay
        // actually depends on: the cursor consumes exactly the calls in order.
        for (int il = 0; il < nl; il++) {
            const int span = layer_c0[(size_t)il + 1] - layer_c0[(size_t)il];
            if (span <= 0) {
                fail("layer " + std::to_string(il) + " spans " + std::to_string(span) + " calls");
            }
        }
        const int ncalls = layer_c0[(size_t)nl] + (has_head ? 1 : 0);
        if ((int)calls.size() != ncalls) {
            fail("plan has " + std::to_string(calls.size()) + " calls, expected " + std::to_string(ncalls));
        }
        if (has_head) {
            // the head call is last and pinned to the primary device: it reads
            // the primary's buffers after record_forward's bind_acts(0)
            for (size_t i = (size_t)calls.back().seg_off; i < segs.size(); i++) {
                if (segs[i].dev != 0) {
                    fail("head segment on device " + std::to_string(segs[i].dev));
                }
            }
        }
    }
    // Each call's segment slice and group slice are half-open ranges written by
    // begin_call/add and finalize.  Nothing in the type stops them running past
    // their arrays, and a replay that trusted one would index out of bounds
    // rather than miswire quietly - so check them once, here.
    for (size_t ci = 0; ci < calls.size(); ci++) {
        const call_t & c = calls[ci];
        if (c.seg_off < 0 || c.seg_count < 0 || (size_t)(c.seg_off + c.seg_count) > segs.size()) {
            fail("call " + std::to_string(ci) + " covers segs [" + std::to_string(c.seg_off) + ", +"
                 + std::to_string(c.seg_count) + ") of " + std::to_string(segs.size()));
        }
        if (c.group_begin < 0 || c.group_count < 0 || (size_t)(c.group_begin + c.group_count) > groups.size()) {
            fail("call " + std::to_string(ci) + " covers groups [" + std::to_string(c.group_begin) + ", +"
                 + std::to_string(c.group_count) + ") of " + std::to_string(groups.size()));
        }
    }
    for (size_t g = 0; g < groups.size(); g++) {
        const auto & gr = groups[g];
        for (int j = 1; j < gr.n; j++) {
            if (segs[(size_t)gr.off + j].dev != segs[(size_t)gr.off].dev) {
                fail("call group spans devices");
            }
        }
    }
}

seg_plan engine::build_plan(int T, int tb, bool head_batched, bool use_w8, bool with_head) {
    seg_plan plan;
    const hparams & hp = m.hp;
    const int n_slices = use_w8 ? 1 : (T + tb - 1) / tb;
    auto add_sliced = [&](gemv_seg s) {
        for (int sl = 0; sl < n_slices; sl++) {
            gemv_seg c = s;
            c.x = s.x + (size_t)sl * tb * s.x_stride;
            if (s.act_up) {
                c.act_up = s.act_up + (size_t)sl * tb * s.x_stride;
            }
            c.out = s.out + (size_t)sl * tb * s.out_stride;
            if (s.residual) {
                c.residual = s.residual + (size_t)sl * tb * s.out_stride;
            }
            plan.add(c);
        }
    };
    // SI8/int8 variant: one full-chunk segment (no 8-token slicing).  The GPU
    // uses the packed w8 copy; the CPU sets `i8` and reads the GGUF blocks
    // directly (so w/type/K/n_rows are the real tensor geometry).  In
    // multi-device mode each GPU segment takes the w8 copy of its own device's
    // partition (weight_store's per-device maps) when the int8 decode path is
    // on - prefill then runs oneDNN on it, single-token decode dp4a_gemv - and
    // the CPU partitions set `i8`; otherwise the segments stay shaped for the
    // fp32/oneDNN paths.
    // weight key/pointer for a segment: the device copy when it was uploaded,
    // otherwise the host weight pointer, which is the oneDNN int8 weight key
    // (the converter skips the raw upload of every tensor it converted).
    // Resolve exactly like wptr(): a single-device run goes through the model's
    // one uploaded blob, and only multi-device keeps a per-device host->device
    // map.  (Indexing that empty map used to be out-of-bounds, which both
    // segfaulted the CPU backend and - with the fp32 path, where a segment's
    // `w` is dereferenced on the device - silently fed the kernels host
    // pointers, so the logits were garbage.)
    auto wkey = [&](int dev, const void * host) -> const void * {
        if (!host) {
            return nullptr;
        }
        if (!multi_dev) {
            return wptr(dev, host); // single device: the one uploaded blob
        }
        const auto & mp = weight_maps_[(size_t)dev];
        auto it = mp.find(host);
        return it != mp.end() ? it->second : host;
    };
    auto add8 = [&](int dev, const wt & w, const w8t & w8, const float * x, int xs, float * out, int os,
                    const float * res) {
        w8t w8v = w8;
        if (const w8t * dw = ws_.w8_for(dev, w.data)) {
            w8v = *dw;
        }
        gemv_seg c{};
        c.dev = dev;
        // with a SIn copy the raw device weight is not uploaded: key the
        // segment on the packed buffer (oneDNN/fallback paths use w8.vals too)
        c.w = w8v.vals ? (const void *)w8v.vals : wkey(dev, w.data);
        if (md_xmx && !c.w8.vals) {
            if (dnnl_gemm * D = dnnl_for(dev)) {
                c.wi8 = D->weight_data(c.w);
                c.wsc = D->weight_scales(c.w);
            }
        }
        c.type = w.type;
        c.K = w.K;
        c.n_rows = w.N;
        c.x = x;
        c.x_stride = xs;
        c.out = out;
        c.out_stride = os;
        c.residual = res;
        c.alpha = 1.0f;
        c.w8 = w8v;
        c.x8 = d_x8;
        c.xmeta = d_xmeta;
        c.xsumq = d_xsumq;
        // i8 only for CPU-partition layers: single-device CPU, or the CPU
        // backends of a multi-device run (dev_kind_ is empty when !multi_dev)
        c.i8 = use_w8 && (multi_dev ? dev_kind_[(size_t)dev] == 1 : cpu_mode);
        plan.add(c);
    };
    auto mk = [&](int dev, const wt & w, const float * x, int xs, float * out, int os, const float * res) {
        gemv_seg s{};
        s.dev = dev;
        s.w = wkey(dev, w.data);
        if (md_xmx) {
            // decode reads the oneDNN int8 buffer directly (M=1 has too much
            // per-call overhead through the primitive)
            if (dnnl_gemm * D = dnnl_for(dev)) {
                s.wi8 = D->weight_data(s.w);
                s.wsc = D->weight_scales(s.w);
            }
        }
        s.meta32 = meta32_of(w.data);
        s.type = w.type;
        s.K = w.K;
        s.n_rows = w.N;
        s.x = x;
        s.x_stride = xs;
        s.act_up = nullptr;
        s.out = out;
        s.out_stride = os;
        s.residual = res;
        s.alpha = 1.0f;
        return s;
    };
    for (int il = 0; il < hp.n_layer; il++) {
        const layer_t & L = m.layers[il];
        const int dev = multi_dev ? layer_dev_[il] : 0;
        bind_acts(dev); // per-device activations: the plan captures dev's buffers
        plan.layer_c0.push_back((int)plan.calls.size());
        if (L.recurrent) {
            plan.begin_call(tb, hp.n_embd / 256);
            if (use_w8) {
                add8(dev, L.wqkv, L.wqkv8, d_xnorm, hp.n_embd, d_qkv, hp.qkv_dim(), nullptr);
                add8(dev, L.wgate, L.wgate8, d_xnorm, hp.n_embd, d_z, hp.d_inner, nullptr);
                plan.set_xq(d_xnorm, nullptr, hp.n_embd, hp.n_embd, hp.n_embd);
            } else {
                add_sliced(mk(dev, L.wqkv, d_xnorm, hp.n_embd, d_qkv, hp.qkv_dim(), nullptr));
                add_sliced(mk(dev, L.wgate, d_xnorm, hp.n_embd, d_z, hp.d_inner, nullptr));
            }
            // ssm_beta / ssm_alpha get their own call.  They are F32 (type 0),
            // which oneDNN's int8 matmul cannot take, and the multi-device
            // oneDNN eligibility test is all-or-nothing *per call* - so sharing a
            // call with wqkv/wgate makes one unconvertible tensor drop the whole
            // call, and on a mode-2 prefill the fp32 gemv_group it then lands on
            // writes nothing: d_qkv stays zero, the GDN produces nothing, and the
            // residual stream diverges at layer 0 with no error anywhere.  A
            // 32-row call is cheap next to the qkv projection.
            plan.begin_call(tb, hp.n_embd / 256);
            add_sliced(mk(dev, L.ssm_beta, d_xnorm, hp.n_embd, d_beta, hp.dt_rank, nullptr));
            add_sliced(mk(dev, L.ssm_alpha, d_xnorm, hp.n_embd, d_alpha, hp.dt_rank, nullptr));
            plan.begin_call(tb, hp.d_inner / 256);
            if (use_w8) {
                add8(dev, L.ssm_out, L.ssm_out8, d_attn_merged, hp.d_inner, d_x, hp.n_embd, d_x);
                plan.set_xq(d_attn_merged, nullptr, hp.d_inner, hp.d_inner, hp.d_inner);
            } else {
                add_sliced(mk(dev, L.ssm_out, d_attn_merged, hp.d_inner, d_x, hp.n_embd, d_x));
            }
        } else {
            plan.begin_call(tb, hp.n_embd / 256);
            if (use_w8) {
                add8(dev, L.wq, L.wq8, d_xnorm, hp.n_embd, d_qbuf,
                 hp.n_head * (hp.attn_gate ? 2 : 1) * hp.head_dim, nullptr);
                add8(dev, L.wk, L.wk8, d_xnorm, hp.n_embd, d_kbuf, hp.n_head_kv * hp.head_dim, nullptr);
                add8(dev, L.wv, L.wv8, d_xnorm, hp.n_embd, d_vbuf, hp.n_head_kv * hp.head_dim, nullptr);
                plan.set_xq(d_xnorm, nullptr, hp.n_embd, hp.n_embd, hp.n_embd);
            } else {
                add_sliced(mk(dev, L.wq, d_xnorm, hp.n_embd, d_qbuf, hp.n_head * 2 * hp.head_dim, nullptr));
                add_sliced(mk(dev, L.wk, d_xnorm, hp.n_embd, d_kbuf, hp.n_head_kv * hp.head_dim, nullptr));
                add_sliced(mk(dev, L.wv, d_xnorm, hp.n_embd, d_vbuf, hp.n_head_kv * hp.head_dim, nullptr));
            }
            plan.begin_call(tb, hp.n_head * hp.head_dim / 256);
            if (use_w8) {
                add8(dev, L.wo, L.wo8, d_attn_out, hp.n_head * hp.head_dim, d_x, hp.n_embd, d_x);
                plan.set_xq(d_attn_out, nullptr, hp.n_head * hp.head_dim, hp.n_head * hp.head_dim,
                            hp.n_head * hp.head_dim);
            } else {
                add_sliced(mk(dev, L.wo, d_attn_out, hp.n_head * hp.head_dim, d_x, hp.n_embd, d_x));
            }
        }
        plan.begin_call(tb, hp.n_embd / 256);
        if (L.moe.ok()) {
            // MoE FFN: the routed half is one call that dispatches the router +
            // per-expert kernels (no segments - the expert choice is made on the
            // device), then the *shared* expert runs as an ordinary dense FFN of
            // width n_ff (= n_ff_shexp), and a final call gates it and adds both
            // halves into the residual stream.  The order matters: the routed
            // sum lands in d_x first and the shared expert's down reads
            // d_moe_shout, so the residual is never read half-updated.
            plan.begin_moe_call(seg_plan::call_t::moe_routed, tb, hp.n_embd / 256);
            bind_moe_acts(dev);
            // shared expert: gate/up, then down (no residual - the epilogue
            // applies the sigmoid gate and then adds the residual)
            plan.begin_call(tb, hp.n_embd / 256);
            if (use_w8) {
                add8(dev, L.ffn_gate, L.ffn_gate8, d_xnorm, hp.n_embd, d_moe_sh, ffn_stride, nullptr);
                add8(dev, L.ffn_up, L.ffn_up8, d_xnorm, hp.n_embd, d_moe_sh + hp.n_ff, ffn_stride, nullptr);
                plan.set_xq(d_xnorm, nullptr, hp.n_embd, hp.n_embd, hp.n_embd);
            } else {
                add_sliced(mk(dev, L.ffn_gate, d_xnorm, hp.n_embd, d_moe_sh, ffn_stride, nullptr));
                add_sliced(mk(dev, L.ffn_up, d_xnorm, hp.n_embd, d_moe_sh + hp.n_ff, ffn_stride, nullptr));
            }
            plan.begin_call(tb, hp.n_ff / 256);
            if (use_w8) {
                add8(dev, L.ffn_down, L.ffn_down8, d_moe_sh, ffn_stride, d_moe_shout, hp.n_embd, nullptr);
                plan.set_xq(d_moe_sh, d_moe_sh + hp.n_ff, ffn_stride, ffn_stride, hp.n_ff);
                plan.set_act_up(d_moe_sh + hp.n_ff, d_moe_sh);
            } else {
                gemv_seg s = mk(dev, L.ffn_down, d_moe_sh, ffn_stride, d_moe_shout, hp.n_embd, nullptr);
                s.act_up = d_moe_sh + hp.n_ff;
                add_sliced(s);
            }
            plan.begin_moe_call(seg_plan::call_t::moe_epilogue, tb, hp.n_embd / 256);
            continue;
        }
        if (use_w8) {
            add8(dev, L.ffn_gate, L.ffn_gate8, d_xnorm, hp.n_embd, d_ffn, ffn_stride, nullptr);
            add8(dev, L.ffn_up, L.ffn_up8, d_xnorm, hp.n_embd, d_ffn + hp.n_ff, ffn_stride, nullptr);
            plan.set_xq(d_xnorm, nullptr, hp.n_embd, hp.n_embd, hp.n_embd);
        } else {
            add_sliced(mk(dev, L.ffn_gate, d_xnorm, hp.n_embd, d_ffn, ffn_stride, nullptr));
            add_sliced(mk(dev, L.ffn_up, d_xnorm, hp.n_embd, d_ffn + hp.n_ff, ffn_stride, nullptr));
        }
        plan.begin_call(tb, hp.n_ff / 256);
        if (use_w8) {
            // ffn_down: activations are silu(gate)*up.  The quantizer applies it
            // from calls.back().xq.up; the fp32 GEMV (and the oneDNN fallback) apply it
            // from the segment's act_up, so that must be set here as well -
            // otherwise the fp32 path multiplies by the raw gate.
            add8(dev, L.ffn_down, L.ffn_down8, d_ffn, ffn_stride, d_x, hp.n_embd, d_x);
            plan.set_xq(d_ffn, d_ffn + hp.n_ff, ffn_stride, ffn_stride, hp.n_ff);
            plan.set_act_up(d_ffn + hp.n_ff, d_ffn);
        } else {
            gemv_seg s = mk(dev, L.ffn_down, d_ffn, ffn_stride, d_x, hp.n_embd, d_x);
            s.act_up = d_ffn + hp.n_ff;
            add_sliced(s);
        }
    }
    // head: decode -> kMaxB rows of d_xnorm; prefill -> single row in d_last_hidden
    // (the DP4A path keeps the head on the fp32 GEMV: only one row is needed)
    // Skipped entirely for non-final prefill chunks (with_head == false).
    plan.has_head = with_head || head_batched;
    plan.layer_c0.push_back((int)plan.calls.size()); // the head call index
    if (with_head || head_batched) {
        // The head always runs on the primary backend, and bind_acts() only
        // rebinds the engine's members - the plan has already captured the
        // *last layer's* device buffers above (d_xnorm/d_x8/... belong to
        // layer_dev_[n_layer-1]).  Rebind to device 0 here so the head segment
        // captures the primary's buffers, which is where record_forward's
        // rmsnorm (after its own bind_acts(0)) writes them.  Without this the
        // batch-1 decode head read a buffer no kernel had written for that
        // step, so the decode's logits (and thus its sampling) were wrong
        // while the prefill - which goes through run_head() - stayed correct.
        bind_acts(0);
        plan.begin_call(head_batched ? tb : 1, hp.n_embd / 256);
        gemv_seg s{};
        s.dev = 0;
        // wkey, not wptr: `wkey` returns the (not-uploaded) host pointer for a
        // converted head, which is its oneDNN key - and gemv_at's oneDNN branch
        // now covers single-token calls in every mode, so the fp32 gemv_group
        // (which would dereference that pointer on the device) is never reached.
        // A head that could not be converted is still uploaded and wkey returns
        // its device pointer, keeping the fp32 fallback valid.
        s.w = wkey(0, m.output.data);
        s.type = m.output.type;
        s.K = hp.n_embd;
        s.n_rows = hp.n_vocab;
        s.x = head_batched ? d_xnorm : d_last_hidden;
        s.x_stride = hp.n_embd;
        s.act_up = nullptr;
        s.out = d_logits;
        s.out_stride = hp.n_vocab;
        s.residual = nullptr;
        s.alpha = 1.0f;
        if (use_w8 && head_batched) {
            // batch-1 decode: run the LM head (45% of the decode weights) on the
            // int8 GEMV path as well.  The head always runs on the primary
            // device (backend 0); multi-device uses that device's w8 copy.
            w8t t8 = m.output8;
            if (const w8t * dw = ws_.w8_for(0, m.output.data)) {
                t8 = *dw;
            }
            if (t8.vals) {
                s.w8 = t8;
                s.x8 = d_x8;
                s.xmeta = d_xmeta;
                s.xsumq = d_xsumq;
                plan.set_xq(d_xnorm, nullptr, hp.n_embd, hp.n_embd, hp.n_embd);
            }
        }
        // multi-device oneDNN weight path: without an xq entry gemv_at cannot
        // take the dnnl_call branch, so the head fell through to the fp32
        // dequant GEMV - 12.3 ms per token vs 3.7 ms for the int8 grouped GEMV
        // (measured on the 27B, 2x A770).  `head_batched` selects the activation
        // the segment points at: the batch-1 decode head reads d_xnorm, the
        // single-token prefill head reads d_last_hidden (see s.x above).
        if (md_xmx && !plan.calls.back().xq.x) {
            plan.set_xq(head_batched ? d_xnorm : d_last_hidden, nullptr, hp.n_embd, hp.n_embd, hp.n_embd);
        }
        plan.add(s);
    }
    plan.validate(hp.n_layer, "build_plan");
    return plan;
}
// PF_DUMP_SEGS: fingerprint of one GEMV segment's whole field set plus its
// output row, so the int8 / u4 / fp32 weight paths can be diffed tensor by
// tensor and field by field inside a layer.  Diagnostic only.
static void dbg_dump_seg(sycl::queue & q, const gemv_seg & sg, int call, int tb, int nsb, int nch, int up_stride,
                         int xq_up_stride, int xq_x_stride) {
    const int n = std::min(sg.out_stride, 2048);
    static std::vector<float> h;
    if ((int)h.size() < n) {
        h.resize((size_t)n);
    }
    q.memcpy(h.data(), sg.out, (size_t)n * 4).wait();
    double s0 = 0, s1 = 0;
    float mx = 0;
    for (int i = 0; i < n; i++) {
        const double v = h[i];
        s0 += v;
        s1 += v * v;
        mx = sycl::fmax(mx, sycl::fabs((float)v));
    }
    si::logf(
            "[seg] call=%2d type=%-2u K=%-5d rows=%-5d x_stride=%-6d out_stride=%-6d alpha=%.2f res=%d "
            "up=%d up_stride=%-6d xq_xs=%-6d xq_us=%-6d tb=%-2d nsb=%-4d nch=%d | sum=%12.6f sumsq=%14.6f max=%.6f\n",
            call, sg.type, sg.K, sg.n_rows, sg.x_stride, sg.out_stride, (double)sg.alpha, sg.residual ? 1 : 0,
            sg.act_up ? 1 : 0, up_stride, xq_x_stride, xq_up_stride, tb, nsb, nch, s0, s1, mx);
}

// PF_DUMP_LAYERS: fingerprint of one device activation buffer, printed so two
// weight paths (int8 / u4 / fp32) can be compared layer by layer to see where
// they start to differ.  Diagnostic only, off unless PF_DUMP_LAYERS is set.
// A device->host read-back that degrades to a MESSAGE instead of terminating the
// process.  Every fingerprint diagnostic wants a blocking wait, and SYCL forbids
// waiting on an event that belongs to a recorded command graph:
//
//   "wait method cannot be used for an event associated with a command graph"
//
// which is what PF_DUMP_LAYERS and PF_MOE_REFDUMP_ALL both hit, because the
// multi-device decode graph is recorded once at startup and REPLAYED afterwards -
// so the existing `!g_capturing_` guard (which only covers the recording pass) does
// not help, and both diagnostics aborted the whole run with a core dump instead of
// printing nothing.  That is the worst possible failure for a diagnostic: it looks
// like a code fault and it silently cost a wrong conclusion once already.
//
// Returns false and says so ONCE per process when the read-back is impossible.
static bool dev_read_back(sycl::queue & q, void * dst, const void * src, size_t bytes, const char * who) {
    try {
        q.memcpy(dst, src, bytes).wait();
        return true;
    } catch (sycl::exception & e) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            si::logf(
                    "[dump] %s DISABLED: %s\n"
                    "       A recorded command graph is replayed on this queue and SYCL will not\n"
                    "       wait on its events.  This diagnostic needs a direct replay - run the\n"
                    "       same command with PF_NOGRAPH=1.\n",
                    who, e.what());
        }
        return false;
    }
}

static void dbg_dump_fp(sycl::queue & q, const float * d, int n, const char * tag, int il, int dev) {
    static std::vector<float> h;
    if ((int)h.size() < n) {
        h.resize((size_t)n);
    }
    if (!dev_read_back(q, h.data(), d, (size_t)n * 4, "PF_DUMP_LAYERS")) {
        return;
    }
    double s0 = 0, s1 = 0;
    float mx = 0;
    int am = 0;
    for (int i = 0; i < n; i++) {
        const double v = h[i];
        s0 += v;
        s1 += v * v;
        if (std::fabs((float)v) > mx) {
            mx = std::fabs((float)v);
            am = i;
        }
    }
    si::logf("[dump] %-5s il=%2d dev=%d sum=%.6f sumsq=%.6f max=%.6f@%d\n", tag, il, dev, s0, s1, mx, am);
}

// PF_DUMP_RAW=<prefix>: write the full activation vector of one layer to
// <prefix>.ilNN.w<which>.bin, so a decode and a prefill run can be diffed
// element by element (the printed sum/sumsq fingerprints cannot see a change of
// direction, only of magnitude).
static void dbg_dump_raw(sycl::queue & q, const float * d, int n, const char * prefix, int call, int il, int which) {
    static std::vector<float> h;
    if ((int)h.size() < n) {
        h.resize((size_t)n);
    }
    q.memcpy(h.data(), d, (size_t)n * 4).wait();
    char path[512];
    snprintf(path, sizeof(path), "%s.c%d.il%02d.w%d.bin", prefix, call, il, which);
    if (FILE * fp = fopen(path, "wb")) {
        fwrite(h.data(), 4, (size_t)n, fp);
        fclose(fp);
    }
}

// PF_DUMP_KV=<dir>: append the live tokens' post-norm+RoPE K and V (f32) of
// every full-attention layer to <dir>/{k,v}_LL.bin, so KV quantization schemes
// can be studied offline.  Diagnostic only; skipped while a command graph is
// being recorded (a host read/wait inside a recording is illegal).
static void dbg_dump_kv(sycl::queue & q, const float * kbuf, const float * vbuf, int mode, int nrows, int nreal,
                        int n_head_kv, int head_dim, int il) {
    const int tp = (mode == 2) ? kMaxT : nreal;
    const size_t per = (size_t)n_head_kv * head_dim;
    const size_t total = (size_t)nrows * tp * per;
    static std::vector<float> hk, hv;
    hk.resize(total);
    hv.resize(total);
    q.memcpy(hk.data(), kbuf, total * 4).wait();
    q.memcpy(hv.data(), vbuf, total * 4).wait();
    char path[512];
    snprintf(path, sizeof(path), "%s/k_%02d.bin", si::env::str("PF_DUMP_KV"), il);
    if (FILE * fp = fopen(path, "ab")) {
        fwrite(hk.data(), 4, total, fp);
        fclose(fp);
    }
    snprintf(path, sizeof(path), "%s/v_%02d.bin", si::env::str("PF_DUMP_KV"), il);
    if (FILE * fp = fopen(path, "ab")) {
        fwrite(hv.data(), 4, total, fp);
        fclose(fp);
    }
}

// PF_LAUNCHCNT: tally the SYCL submissions of one record_forward pass.  At the
// verify's shapes a call is dominated by its own dispatch (~7 us measured by
// dev/bench_wpass.cpp's per-call overhead), so the *number* of launches is the
// quantity that decides whether a fusion is worth anything - and which one.
namespace {
struct launch_count {
    long xq = 0, seg = 0, norm = 0, gdn = 0, attn = 0, misc = 0, calls = 0, pass = 0;
    // fusibility: an xq can only be merged with the *previous* call's if both
    // read the same source (a later layer's xq depends on the earlier call's
    // GEMM output, so nothing else is hoistable), and two segments of a call can
    // be merged only if they share the weight store's K and output stride.
    const float * xq_prev = nullptr;
    long xq_merge = 0, seg_merge = 0;
    const void * seg_prev_key = nullptr;
    int seg_prev_k = 0, seg_prev_out = 0;
    void flush(int mode) {
        if (!si::env::flag("PF_LAUNCHCNT")) {
            return;
        }
        pass++;
        si::logf(
                "[lc] pass=%ld mode=%d xq=%ld (mergeable-adjacent=%ld) gemm-seg=%ld (mergeable-adjacent=%ld) "
                "norm=%ld gdn=%ld attn=%ld  total=%ld  fusible=%ld\n",
                pass, mode, xq, xq_merge, seg, seg_merge, norm, gdn, attn, xq + seg + norm + gdn + attn,
                (xq - xq_merge) + (seg - seg_merge));
        xq = seg = norm = gdn = attn = misc = calls = 0;
        xq_merge = seg_merge = 0;
        xq_prev = nullptr;
        seg_prev_key = nullptr;
    }
};
thread_local launch_count g_lc;
} // namespace

void engine::record_forward(int mode, const seg_plan & plan, gemv_seg * d_segs, int rows, gemv_seg * d_segs_rows,
                            int at_nsp_hint, const md_phase * ph, const step_info * info) {
    // Per-chunk step_info (multi-device prefill pipeline: two chunks can be in
    // flight on the two devices at once, so the shared d_info cannot be used).
    const step_info * inf = info ? info : d_info;
    // mode 2: chunk-batched prefill. `rows` is the total token count, split into
    // rows/kMaxT chunk rows; GEMM calls are executed segment-major (all chunk
    // rows of one tensor back to back) so the weights stay L2-hot.
    const int NCH = (mode == 2) ? (rows + kMaxT - 1) / kMaxT : 1;
    const size_t NSEG = plan.segs.size();
    const hparams & hp = m.hp;
    // backend index of the layer currently processed (multi-device): the
    // gemv_at closure reads it to pick the device's oneDNN instance
    int cur_dev = 0;
    // Phased recording (multi-device decode graphs): one phase covers a
    // contiguous run of layers on one device, with no device switch inside it,
    // so the handoff (a host round trip) stays outside the graph.
    const bool phased = (ph != nullptr);
    int dbg_layer = -1; // current layer index for the PF_DUMP_SEGS diagnostic
    // layer whose MoE calls the current call belongs to; the plan carries no
    // layer index per call, and the MoE dispatch needs the layer's expert
    // tensors, so the layer loop publishes it here (the same way dbg_layer does)
    int moe_il = 0;
    if (!phased && multi_dev) {
        // A direct-replay pass can be *entered* with another device's bindings
        // still installed: the MTP draft binds the draft device's MoE buffers
        // and activations, and the verify that follows starts at layer 0 of the
        // primary.  The layer loop only rebinds at a partition boundary, so
        // without this the first partition silently reads and writes the other
        // device's buffers (a graph-replayed pass is immune: its pointers are
        // baked in, which is why this only ever showed up with ncmoe on).
        bind_acts(0);
        // and the MoE half has its own binding, because the speculative draft
        // binds the draft device's (mtp_moe's bind_moe_acts)
        bind_moe_acts(0);
    }
    const bool prof = prof_on();
    auto tnow = [] { return std::chrono::high_resolution_clock::now(); };
    auto tms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    const auto pt0 = tnow();
    double c_embed = 0, c_gemv = 0, c_head = 0, c_attn = 0, c_gdn = 0, c_norm = 0;
    // PF_HOSTPROF: the same buckets as PF_PROF but without the per-stamp device
    // wait, so they measure *submission* cost instead of device time.
    static const bool hostprof = si::env::flag("PF_HOSTPROF");
    static const bool dbg_dump = [] {
        const char * e = si::env::str("PF_DUMP_LAYERS");
        return e && atoi(e) != 0;
    }();
    // PF_MOE_REFDUMP: print the three mid-layer fingerprints tests/common/cpu_ref.h
    // records, so the engine and the CPU reference can be compared textually.
    static const bool dbg_refdump = si::env::flag("PF_MOE_REFDUMP");
    static bool dbg_refdump_emb = dbg_refdump;
    static bool dbg_refdump_xq = dbg_refdump;
    static bool dbg_refdump_path = dbg_refdump;
    static int dbg_refdump_dnnl = dbg_refdump ? 6 : 0;
    // PF_DUMP_SEGS=<layer>: dump that layer's per-segment fields + output
    // fingerprint (-1 = every layer, noisy).  Diagnostic only.
    static const int dbg_segs = [] {
        const char * e = si::env::str("PF_DUMP_SEGS");
        return e ? atoi(e) : -2;
    }();
    double c_g8 = 0, c_gf = 0; // w8 GEMM vs fp32/side GEMV time inside gemv
    size_t ci = 0;
    static const bool dbg_pfb2 = si::env::flag("PF_DBG_PFB");
    // Per-group timing under PF_PROF (PF_NOGRAPH mode only: waits serialize).
    // Multi-device runs each partition on its own queue, so the wait must target
    // the queue the current layer was enqueued on - waiting on `q` (the primary
    // queue, which is a *different* queue object in multi-device mode) returned
    // immediately and reported enqueue-only times.
    auto sync_cur = [&]() {
        if (multi_dev) {
            dev_queue(cur_dev).wait();
        } else {
            q.wait();
        }
    };
    auto stamp = [&](double & acc, const std::chrono::high_resolution_clock::time_point & a) {
        if (prof) {
            sync_cur();
            acc += tms(a, tnow());
        } else if (hostprof) {
            // host-side attribution only: no device wait, so the buckets are
            // pure enqueue cost.  Used to tell a slow kernel from a slow
            // submission (the MTP verify spends ~217 ms on the host alone).
            acc += tms(a, tnow());
        }
    };
    // A MoE call carries no segments: it dispatches the router and the per-expert
    // kernels instead.  The expert choice is made on the device every step, so
    // this survives command-graph capture - which a host-side "which experts"
    // decision could not, because reading the router's ids during a recording
    // would both stall the queue and freeze the answer.
    // PF_MOE_TIME: per-phase *device* time for the routed half.  The prefill's 94%
// routed-expert cost was attributed by guessing twice and both guesses measured
// no faster, so it is measured: the timer waits on the in-order queue before each
// timestamp, which serialises the phases but attributes them.  `=2` also prints
// the aggregate (one line per process, from a static destructor).
static const bool moe_time_on = si::env::flag("PF_MOE_TIME");
// Grouped dp4a expert GEMM.  ON by default, and it is now a *win* rather than a
// curiosity: pp512 on the 35B A3B / 2x A770 goes 246.4 -> 507.6 t/s (2.06x)
// with a bit-identical argmax, because the fp32 dequant path it replaces
// re-dequantises each expert's weight row once per routed pair.  It was
// default-off while it was *slower* than what it replaced (173 vs 246 t/s at
// 8-18 GB/s); the two changes that made it worth shipping are both in
// moe_grp_impl and both are register-locality bugs rather than tuning - see the
// "runtime-indexed arrays" note there, and AGENTS.md.
// PF_MOE_DP4A=0 restores the fp32 dequant expert GEMMs.
// The two gates are resolved per queue at the call site below (the default lives
// in the card's device profile), not cached in a process-wide static: a
// --layer-map may span two cards and each must run its own path.
// Decode takes the fp32 dequant expert path by default.  The grouped dp4a kernel
// is built for prefill's shape and decode is the wrong shape for it: a decode
// step is n_tok = 1 with top_k = 8, so each selected expert contributes exactly
// ONE row and the M = 8 tile is 7/8 empty.  Measured on the 35B A3B: 56.7 ms/token
// grouped against 41.2 with PF_MOE_DP4A=0 at depth 0 (1.38x) and 68.5 against 55.1
// at 64k (1.24x), the routed experts being 39.6 ms of the 56.7 - 70% of the whole
// decode step.
//
// That measurement was with the PREFILL's tile, and it is what the "the kernel
// is prefill-shaped" note meant.  The decode now has its own tile
// (PF_MOE_CFG_DEC, one or two rows), and with it the grouped path is the
// FASTER one: 37.69 ms/token against 38.98 for the fp32 path at N=1, and
// 78.62 against 87.62 at N=8.  So the decode uses the grouped dp4a path by
// default now, and PF_MOE_DP4A_DEC=0 restores the fp32 dequant experts.
//
// Note what the diagnosis is NOT.  The obvious reading of the shape is "the grid
// is starved": n_act x N/RB = 8 x 16 = 128 work-groups on 512 EUs.  That is wrong,
// and it was measured rather than assumed - halving RB through the existing cfg
// cases doubles the work-group count and changes nothing (56.8 -> 56.6 ms), while
// RB = 8 (512 work-groups) is 81.1.  The reason is that RB = NSG * C, so the TOTAL
// thread count n_act * N * 8 / C is invariant under NSG: the sweep traded work-group
// size for work-group count and net zero.  What limits this shape is 16384 threads =
// 512 warps = one warp per EU, and no tile shape reaches past it - which is also
// why a split-K rewrite is not obviously the answer either.
// Prefill side: the kernel needs enough row tiles to fill the machine, which is a
// function of the chunk's token count, not of the model.
static const int moe_grp_min_tok = si::env::i32("PF_MOE_GRP_MIN_TOK", 8);
static double moe_time_ms[6] = {0, 0, 0, 0, 0, 0};
static int moe_time_calls = 0, moe_time_ntok = 0, moe_time_pairs = 0;
static const char * const moe_time_nm[6] = {"router", "csr", "gate_up", "down", "reduce", "epilogue"};
struct moe_time_report {
    ~moe_time_report() {
        if (!moe_time_on) {
            return;
        }
        double sum = 0;
        for (int i = 0; i < 6; i++) {
            sum += moe_time_ms[i];
        }
        si::logf("[moe] phases: ");
        for (int i = 0; i < 6; i++) {
            si::logf("%s=%.1f ", moe_time_nm[i], moe_time_ms[i]);
        }
        si::logf("sum=%.1f ms", sum);
        if (moe_time_calls) {
            si::logf("  calls=%d n_tok=%d n_pairs=%d", moe_time_calls, moe_time_ntok, moe_time_pairs);
        }
        si::logf("\n");
    }
};
static moe_time_report moe_time_report_;

struct moe_timer {
    std::chrono::steady_clock::time_point t0;
    sycl::queue * q = nullptr;
    int phase = -1;
    int sync = 0;
    // A wait on a queue that is recording a command graph throws, so the timer
    // drops its attribution for those passes instead of killing the process:
    // PF_MOE_TIME is a diagnostic and must not be able to stop a run.
    bool can_sync() const {
        return sync && q && !engine::g_capturing_;
    }
    void set(int p) {
        phase = p;
        if (can_sync()) {
            q->wait();
        }
        t0 = std::chrono::steady_clock::now();
    }
    void lap(int p) {
        if (phase < 0) {
            set(p);
            return;
        }
        if (can_sync()) {
            q->wait();
        }
        moe_time_ms[phase] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        set(p);
    }
};

auto moe_call = [&](size_t idx) {
        const moe_t & M = m.layers[(size_t)moe_il].moe;
        const int il = moe_il;
        const int dev = cur_dev;
        // A routed MoE has to run on a cpu partition as well as a gpu one, and
        // the SYCL launchers below cannot: they name a device kernel that does
        // not exist on the host device ("No kernel named moe_router_logits").
        const bool cpu_dev = (dev >= 0 && (size_t) dev < dev_kind_.size() && dev_kind_[(size_t) dev] == 1);
        const bool cpu_dev_host = !multi_dev && cpu_mode;
        const bool on_cpu = cpu_dev_host || cpu_dev;
        sycl::queue & qq = dev_queue(dev);
        moe_timer mtimer;
        mtimer.q = &qq;
        mtimer.sync = moe_time_on ? si::env::i32("PF_MOE_TIME", 1) : 0;
        const int k = hp.n_expert_used;
        const int n_tok = rows; // flat live tokens in every mode
        // PF_ABL_NOMOE / PF_ABL_NOSHEXP: drop one half of the MoE FFN, to tell
        // which half a broken model is broken in.  Both are the same kind of
        // "produce a plausible wrong answer" ablation as PF_ABL_NOATTN /
        // PF_ABL_NOGDN, and both are non-causal on purpose.
        static const bool abl_nomoe = si::env::flag("PF_ABL_NOMOE");
        static const bool moe_dump = si::env::flag("PF_MOE_DUMP");
        static int moe_dump_n = 0;
        static const bool abl_noshexp = si::env::flag("PF_ABL_NOSHEXP");
        if (plan.calls[idx].kind == seg_plan::call_t::moe_routed) {
            const int n_pairs = n_tok * k;
            if (dbg_refdump && il == 0 && !engine::g_capturing_ && mode == 0) {
                std::vector<float> b((size_t)rows * hp.n_embd);
                dev_queue(dev).memcpy(b.data(), d_x, b.size() * sizeof(float)).wait();
                double sum = 0, sumsq = 0, mx = 0;
                for (float v : b) { sum += v; sumsq += (double)v * v; mx = std::max(mx, std::fabs((double)v)); }
                si::logf("[dump] %-20s sum=%.6f sumsq=%.6f max=%.6f\n", "ffn_in-0", sum, sumsq, mx);
            }
            const int n_act = std::min(hp.n_expert, n_pairs);
            moe_time_calls++;
            if (moe_time_calls == 1) {
                moe_time_ntok = n_tok;
                moe_time_pairs = n_pairs;
            }
            const int32_t * sm = d_moe_slotmap + (size_t)moe_il * hp.n_expert;
            // ncmoe / expert cache: pairs whose expert is not resident are skipped
            // by the device kernels (slot == -1), so the host half computes them
            // and the same weighted reduction folds them into the residual
            const bool moe_cpu_enabled = moe_cache_.active() && !moe_cache_.all_resident();
            const bool moe_calib_active = moe_cache_.active() && !moe_cache_.all_resident() && !moe_calib_done_;
            std::vector<float> before_r;
            if (!abl_nomoe) {
            // d_x still holds the residual here; capture it before the routed half
            // lands in it, so the refdump below can report the difference.
            if (dbg_refdump && !engine::g_capturing_ &&
                (si::env::flag("PF_MOE_REFDUMP_ALL") || si::env::i32("PF_MOE_REFDUMP_LAYER", 0) == (int) moe_il)) {
                before_r.resize((size_t) n_tok * hp.n_embd);
                dev_read_back(qq, before_r.data(), d_x, before_r.size() * 4, "PF_MOE_REFDUMP");
            }
            if (on_cpu) {
                // The routed half entirely on the host.  A routed-MoE model has to
                // run on a cpu partition (the all-`cpu` backend and a --layer-map
                // whose tail is `cpu`), and the SYCL launchers below cannot: they
                // name a device kernel that has no host counterpart, which is a
                // startup failure ("No kernel named moe_router_logits"), not a
                // slow path.  d_xnorm/d_x are the engine's device pointers, and on
                // a cpu partition those *are* host pointers, so the host kernels
                // read and write them in place.
                cpu_moe CM;
                auto cw = [&](const moe_wt & t) {
                    // the mmap pointer: a cpu partition keeps its weights on the host
                    return cpu_moe_wt{(const char *) t.data, t.type, t.K, t.N, t.plane_bytes};
                };
                CM.gate_exps = cw(M.gate_exps);
                CM.up_exps = cw(M.up_exps);
                CM.down_exps = cw(M.down_exps);
                CM.gate_inp = wptr(dev, M.gate_inp);
                CM.gate_inp_type = M.gate_inp_type;
                CM.n_expert = hp.n_expert;
                CM.top_k = k;
                CM.n_ff_exp = hp.n_ff_exp;
                CM.n_embd = hp.n_embd;
                std::vector<float> logits_h((size_t) n_tok * hp.n_expert);
                std::vector<int32_t> ids_h((size_t) n_pairs);
                std::vector<float> wts_h((size_t) n_pairs);
                std::vector<float> acc_h((size_t) n_pairs * (size_t) hp.n_embd);
                cpu_moe_route(d_xnorm, hp.n_embd, CM.gate_inp, M.gate_inp_type, n_tok, hp.n_embd, hp.n_expert, k,
                              logits_h.data(), ids_h.data(), wts_h.data());
                if (moe_calib_active && !engine::g_capturing_) {
                    if ((int) moe_calib_ids_.size() <= (int) moe_il) {
                        moe_calib_ids_.resize(moe_il + 1);
                    }
                    moe_calib_ids_[moe_il] = ids_h;
                }
                // slots = nullptr: a cpu partition computes every routed expert on
                // the host anyway, so the resident set is not a split here - there
                // is no second half for it to hand the remainder to.  The tiers
                // still apply to where the *bytes* come from.
                cpu_moe_experts(CM, d_xnorm, hp.n_embd, n_tok, k, ids_h.data(), nullptr, acc_h.data(), hp.n_embd);
                if (si::env::flag("PF_MOE_CPUDBG")) {
                    double sx = 0, sa = 0;
                    long bad = 0;
                    for (int i = 0; i < n_tok * hp.n_embd; i++) {
                        const float v = d_xnorm[i];
                        if (!std::isfinite(v)) {
                            bad++;
                        }
                        sx += (double) v * v;
                    }
                    for (size_t i = 0; i < acc_h.size(); i++) {
                        if (!std::isfinite(acc_h[i])) {
                            bad++;
                        }
                        sa += (double) acc_h[i] * acc_h[i];
                    }
                    si::logf("[moe] cpu-branch dev=%d il=%d n_tok=%d ids0=%d sum_w=%.4g rms_x=%.5g rms_acc=%.5g nan=%ld\n",
                            dev, moe_il, n_tok, n_tok > 0 ? ids_h[0] : -1,
                            (double) std::accumulate(wts_h.begin(), wts_h.begin() + std::min<size_t>(wts_h.size(), (size_t) k), 0.0),
                            std::sqrt(sx / (n_tok * hp.n_embd)), std::sqrt(sa / (double) acc_h.size()), bad);
                }
                cpu_moe_reduce(acc_h.data(), wts_h.data(), k, n_tok, hp.n_embd, hp.n_embd, d_x, hp.n_embd);
            } else {
            mtimer.lap(0);
            moe_router_launch(qq, wptr(dev, M.gate_inp), M.gate_inp_type, d_xnorm, hp.n_embd, n_tok, hp.n_embd,
                              hp.n_expert, k, d_moe_logits, d_moe_ids, d_moe_wts);
            if (moe_calib_active && !engine::g_capturing_) {
                // one read-back per layer per calibration prefill: the resident
                // set is measured from real traffic rather than a static table,
                // and it is frozen afterwards so the bank cannot change under a
                // recorded command graph
                std::vector<int32_t> ids_h((size_t) n_pairs);
                qq.memcpy(ids_h.data(), d_moe_ids, ids_h.size() * 4).wait();
                if ((int) moe_calib_ids_.size() <= (int) moe_il) {
                    moe_calib_ids_.resize(moe_il + 1);
                }
                moe_calib_ids_[moe_il] = ids_h;
            }
            mtimer.lap(1);
            // Grouped dp4a expert GEMM, opt-in (PF_MOE_DP4A=1): the same product
            // off the same GGUF blocks, with the activation int8-quantized per
            // 32-value group and the multiply in dp4a.  The fp32 dequant path
            // stays the default and is also the fallback for any shape the dp4a
            // path declines.
            const auto & A = moe_as_[(size_t)(dev >= 0 ? dev : 0)];
            // The grouped dp4a kernel is PREFILL-shaped and decode is not (see the
            // `n_tok > 1` note below), so PF_MOE_DP4A_DEC chooses between them per
            // mode rather than per process.
            //
            // "Decode" is the MODE, not the token count.  This used to be
            // `n_tok <= 1`, which is true only for a ONE-row decode: a batched
            // decode has n_tok = rows = N, so every batched decode step was
            // treated as a prefill and ran the prefill's M=8 row tile - which
            // is seven eighths empty on a decode step, where each selected
            // expert contributes exactly ONE row.  Measured on the 35B A3B /
            // 2x A770 (dev/bench_conc, the decode step, the dp4a path):
            // N=8 87.94 ms with the M=8 tile against **78.62** with a decode
            // tile, N=16 137.43 against **130.50**, N=32 193.32 against
            // **191.64**, and N=1 53.95 against **37.69** with a one-row tile.
            const bool dec_step = (mode == 0);
            // The routed-expert u4 gate/up bank (PF_MOE_U4BANK): when this
            // layer's gate/up live in the packed per-expert u4 bank, gate/up is
            // the bank's own path (per-expert oneDNN u4 GEMM for a prefill, the
            // M=1 u4 GEMV for a decode) and every raw gate/up kernel below -
            // tiled, row-shaped, grouped, fp32 - must not run: the raw tensors
            // were never uploaded.  Down is unaffected and keeps its raw path.
            const bool u4_gu = !on_cpu && moe_u4_bank_ok(dev, moe_il) && !moe_host_split();
            // The banked prefill keeps the routed activation/accumulator in CSR
            // order (contiguous per expert, so the GEMMs write their destinations
            // directly and no per-tile scatter runs).  It needs both banks: the
            // u4 gate/up produces the CSR-ordered h and the int8 down consumes it.
            const bool csr_layer = !dec_step && u4_gu && !on_cpu && moe_down_i8_bank_ok(dev, moe_il) &&
                                   !moe_host_split();
            // Per queue (this layer's device), env first then the card profile:
            // a heterogeneous --layer-map must not run card 0's dp4a choice on
            // card 1.  PF_MOE_DP4A / PF_MOE_DP4A_DEC remain the A/B overrides.
            const si::dev::profile & mdp = si::dev::for_queue(qq);
            const bool grp_want = dec_step
                                      ? si::dev::profile_flag(qq, "PF_MOE_DP4A_DEC", mdp.moe.dp4a_dec != 0)
                                      : si::dev::profile_flag(qq, "PF_MOE_DP4A", mdp.moe.dp4a != 0);
            bool grp_ok = grp_want && A.xq && !moe_host_split() && !on_cpu && (dec_step || n_tok >= moe_grp_min_tok);
            // The row-shaped single-token expert GEMV (Xe2): one warp per
            // (expert, output row), so the whole superblock's 128 weight bytes
            // are one coalesced load.  It is only valid when every active expert
            // has exactly one pair, i.e. a one-row decode; a batched decode keeps
            // the grouped kernel's M-row tile, which reads a row's weights once
            // for all of its pairs.  PF_MOE_ROW is the A/B over the profile value.
            //
            // It also consumes the router's `ids` DIRECTLY: a one-token decode's
            // eight pairs are eight experts, so the CSR (clear/count/prefix/
            // scatter, four launches per layer) has nothing to add and is skipped
            // unless a projection has to fall back to the grouped kernel.
            const bool row_mode = dec_step && n_tok == 1 && grp_ok
                                  && si::dev::profile_flag(qq, "PF_MOE_ROW", mdp.moe.row_gemv != 0);
            const bool row_gu = row_mode && !u4_gu && (M.gate_exps.type == 12 || M.gate_exps.type == 13)
                                && M.up_exps.type == M.gate_exps.type;
            const bool row_dn = row_mode && (M.down_exps.type == 12 || M.down_exps.type == 13);
            // Prefill: the tiled fp32-SLM expert GEMM (BM=32 pairs, BN=512
            // columns, 1024-thread workgroup).  Measured 0.85 T-MAC/s against
            // the grouped kernel's 0.27, and it reads the same native blocks;
            // it declines on a card without a 1024-thread workgroup and 68 KB
            // of SLM (so an A770 keeps the grouped path).  Q6_K-down layers and
            // a pair count below one tile stay on the grouped kernel too.
            // Measured on the 35B / Arc 140V: even a 100-token tail batch
            // (~3 pairs/expert, so a 32-row tile is mostly padding) is faster
            // on the tiled kernel, because its per-MAC cost is 3.1x lower and
            // the padding is paid in MACs, not in weight reads.  So the only
            // gate is "at least one tile" plus the launcher's own shape/type
            // checks (a small A770 declines on SLM and keeps the grouped path).
            // 256 pairs = 32 tokens: below that the 32-row tile is mostly
            // padding and the grouped kernel wins the small absolute time
            // (measured: a 16-token prompt is 0.84 s tiled vs 0.70 s grouped).
            const bool tiled_want = mode == 2 && grp_ok && !moe_host_split() && n_pairs >= 256
                                    && si::dev::profile_flag(qq, "PF_MOE_TILED", mdp.moe.tiled != 0);
            const bool tiled_gu = tiled_want && !u4_gu && M.gate_exps.type == 12 && M.up_exps.type == 12;
            const bool tiled_dn = tiled_want && (M.down_exps.type == 12 || M.down_exps.type == 13);
            if (!(row_gu && row_dn)) {
                moe_csr_clear_launch(qq, d_moe_off, d_moe_cur, d_moe_active, d_moe_nact, hp.n_expert);
                moe_csr_count_launch(qq, d_moe_ids, n_pairs, d_moe_off);
                moe_csr_prefix_launch(qq, d_moe_off, d_moe_active, d_moe_nact, hp.n_expert);
                moe_csr_scatter_launch(qq, d_moe_ids, d_moe_off, d_moe_cur, d_moe_pair, n_pairs);
            }
            if (csr_layer) {
                // pair id -> CSR position, for the weighted reduction.
                moe_csr_pos_launch(qq, d_moe_pair, d_moe_pos, n_pairs);
            }
            mtimer.lap(2);
            bool gu_done = u4_gu && moe_gate_up_u4(dev, moe_il, M, n_tok, n_pairs, mode);
            if (grp_ok && !gu_done) {
                if (!si::env::flag("PF_MOE_NOACTQ"))
                    moe_actq_launch(qq, d_xnorm, hp.n_embd, n_tok, hp.n_embd, A.xq, A.asa, A.xs);
                bool tdone = false;
                if (tiled_gu) {
                    // gate into d_moe_h, then up reads that f32 gate back and
                    // writes silu(g)*u in place (one element, one owner).
                    tdone = moe_tiled_gemm_launch(qq, wptr(dev, M.gate_exps.data), moe_slot_gb[(size_t)moe_il], sm,
                                                  d_moe_off, d_moe_pair, d_moe_active, d_moe_nact, n_act, A.xq, A.asa,
                                                  d_moe_h, hp.n_ff_exp, hp.n_embd, hp.n_ff_exp, k,
                                                  M.gate_exps.type, nullptr, n_pairs);
                    if (tdone)
                        tdone = moe_tiled_gemm_launch(qq, wptr(dev, M.up_exps.data), moe_slot_ub[(size_t)moe_il], sm,
                                                      d_moe_off, d_moe_pair, d_moe_active, d_moe_nact, n_act, A.xq,
                                                      A.asa, d_moe_h, hp.n_ff_exp, hp.n_embd, hp.n_ff_exp, k,
                                                      M.up_exps.type, d_moe_h, n_pairs);
                }
                if (!tdone && !(row_gu && moe_row_gemv_gate_up_launch(qq, wptr(dev, M.gate_exps.data),
                                                            wptr(dev, M.up_exps.data), sm,
                                                            moe_slot_gb[(size_t)moe_il],
                                                            moe_slot_ub[(size_t)moe_il], d_moe_ids, n_pairs, A.xq,
                                                            A.asa, d_moe_h, hp.n_ff_exp, hp.n_embd, hp.n_ff_exp,
                                                            M.gate_exps.type, M.up_exps.type))) {
                    grp_ok = moe_grp_gate_up_launch(qq, wptr(dev, M.gate_exps.data), wptr(dev, M.up_exps.data), sm,
                                                    moe_slot_gb[(size_t)moe_il], moe_slot_ub[(size_t)moe_il], d_moe_off,
                                                    d_moe_pair, d_moe_active, d_moe_nact, n_act, hp.n_expert, n_pairs, A.xq,
                                                    A.asa, A.xs, d_moe_h, hp.n_ff_exp, hp.n_embd, hp.n_ff_exp, k,
                                                    M.gate_exps.type, M.up_exps.type, dec_step);
                }
            }
            if (!grp_ok && !gu_done) {
                moe_gate_up_launch(qq, wptr(dev, M.gate_exps.data), wptr(dev, M.up_exps.data), sm,
                                  moe_slot_gb[(size_t)moe_il], moe_slot_ub[(size_t)moe_il], d_moe_off, d_moe_pair, d_moe_active, d_moe_nact, n_act, d_xnorm, hp.n_embd,
                                  d_moe_h, hp.n_ff_exp, hp.n_embd, hp.n_ff_exp, k, M.gate_exps.type, M.up_exps.type);
            }
            mtimer.lap(3);
            const bool i8_bank = !on_cpu && moe_down_i8_bank_ok(dev, moe_il) && !moe_host_split();
            const bool i8_dn = mode != 0 && i8_bank;
            if (grp_ok) {
                if (!si::env::flag("PF_MOE_NOACTQ"))
                    moe_actq_launch(qq, d_moe_h, hp.n_ff_exp, n_pairs, hp.n_ff_exp, A.xq, A.asa, A.xs);
                bool tdone = false;
                if (i8_bank && dec_step) {
                    // A banked layer's raw planes were never uploaded, so the
                    // decode reads the same store through the int8 GEMV.  It is
                    // the same formula and the same bytes the prefill GEMM uses,
                    // records into the decode command graph, and keeps the
                    // expert-id addressing of the raw row GEMV it replaces.
                    moe_i8_gemv_down_launch(qq, (const uint8_t *)wptr(dev, M.down_exps.data),
                                            moe_i8_plane_[(size_t)moe_il], d_moe_ids, n_pairs, A.xq, A.asa, A.xs,
                                            hp.n_ff_exp, hp.n_embd, d_moe_acc, hp.n_embd);
                    tdone = true;
                }
                if (i8_dn) {
                    // The raw planes were never uploaded once this layer is
                    // banked, so a refusal is an error, not a fallback.
                    if (!moe_down_i8(dev, moe_il, M, n_pairs, n_act)) {
                        throw std::runtime_error("int8 expert down bank: GEMM failed");
                    }
                    tdone = true;
                }
                if (!tdone && tiled_dn) {
                    // top_k == 0: the down activation is indexed by the CSR
                    // pair position (d_moe_h was quantized per pair row).
                    tdone = moe_tiled_gemm_launch(qq, wptr(dev, M.down_exps.data), moe_slot_db[(size_t)moe_il], sm,
                                                  d_moe_off, d_moe_pair, d_moe_active, d_moe_nact, n_act, A.xq, A.asa,
                                                  d_moe_acc, hp.n_embd, hp.n_ff_exp, hp.n_embd, 0,
                                                  M.down_exps.type, nullptr, n_pairs);
                }
                if (!tdone && !(row_dn && moe_row_gemv_down_launch(qq, wptr(dev, M.down_exps.data), sm,
                                                          moe_slot_db[(size_t)moe_il], d_moe_ids, n_pairs, A.xq,
                                                          A.asa, d_moe_acc, hp.n_embd, hp.n_embd, hp.n_ff_exp,
                                                          M.down_exps.type))) {
                    grp_ok = moe_grp_down_launch(qq, wptr(dev, M.down_exps.data), sm, moe_slot_db[(size_t)moe_il], d_moe_off,
                                                 d_moe_pair, d_moe_active, d_moe_nact, n_act, hp.n_expert, n_pairs, A.xq, A.asa,
                                                 A.xs, d_moe_acc, hp.n_embd, hp.n_embd, hp.n_ff_exp, M.down_exps.type,
                                                 dec_step, k);
                }
            }
            if (!grp_ok) {
                moe_down_launch(qq, wptr(dev, M.down_exps.data), sm, moe_slot_db[(size_t)moe_il], d_moe_off, d_moe_pair, d_moe_active,
                                d_moe_nact, n_act, d_moe_h, hp.n_ff_exp, d_moe_acc, hp.n_embd, hp.n_embd, hp.n_ff_exp,
                                M.down_exps.type);
            }
            // ncmoe / expert cache: the device kernels skipped every pair whose
            // expert is not resident (slot == -1), so those rows of d_moe_acc are
            // still stale.  They must be filled *before* the reduction, not added
            // afterwards: the reduce weights every row, so a stale row would be
            // weighted in as if it were this layer's output (and the correct value
            // added on top of it - the "routed energy 2-4x too big from layer 1
            // on, exact at layer 0" signature).
            if (moe_cpu_enabled && !engine::g_capturing_) {
                moe_cpu_experts(moe_il, M, n_tok, k, n_pairs, dev, d_xnorm);
            }
            if (si::env::flag("PF_MOE_CPUDBG") && !engine::g_capturing_) {
                // Same line the cpu branch prints, so the two halves of a
                // --layer-map can be compared at the same layer.  The read has to
                // go through the queue: on a GPU partition d_xnorm is a *device*
                // pointer, so dereferencing it on the host is a SEGV that looks
                // like a kernel bug and lands in decode_batch/build_md_dec_graphs.
                std::vector<float> xr_h((size_t) n_tok * hp.n_embd);
                qq.memcpy(xr_h.data(), d_xnorm, xr_h.size() * sizeof(float)).wait();
                double sx2 = 0;
                for (float v : xr_h) {
                    sx2 += (double) v * v;
                }
                si::logf("[moe] gpu-branch dev=%d il=%d n_tok=%d rms_x=%.5g\n", dev, moe_il, n_tok,
                        std::sqrt(sx2 / (double) xr_h.size()));
            }
            mtimer.lap(4);
            if (csr_layer) {
                moe_reduce_csr_launch(qq, d_moe_acc, d_moe_wts, d_moe_pos, k, n_tok, hp.n_embd, hp.n_embd, d_x,
                                      hp.n_embd);
            } else {
                moe_reduce_launch(qq, d_moe_acc, d_moe_wts, k, n_tok, hp.n_embd, hp.n_embd, d_x, hp.n_embd);
            }
            }
            mtimer.lap(5);
            // PF_MOE_HIST: how many routed pairs each active expert has.  This
            // is the number that fixes the row tile of the grouped expert GEMM:
            // an expert with more pairs than the tile is re-read once per extra
            // tile, so the tile has to cover the distribution's mass, not its
            // mean.  Printed for the first layer only (the distribution is the
            // same shape every layer) and from the CSR, so it costs one copy.
            if (si::env::flag("PF_MOE_HIST") && !engine::g_capturing_ && moe_il == 0 && mode != 0) {
                std::vector<int32_t> hoff((size_t)hp.n_expert + 1), hact((size_t)hp.n_expert + 1), hn(2);
                qq.memcpy(hoff.data(), d_moe_off, hoff.size() * 4).wait();
                qq.memcpy(hact.data(), d_moe_active, hact.size() * 4).wait();
                qq.memcpy(hn.data(), d_moe_nact, 2 * 4).wait();
                std::vector<int> h((size_t)hp.n_expert + 1, 0);
                for (int i = 0; i < hn[0]; i++) h[hoff[hact[i] + 1] - hoff[hact[i]]]++;
                int tot = 0, wsum = 0, w8 = 0, w16 = 0, w24 = 0, w32 = 0, mx = 0;
                for (int i = 0; i <= hp.n_expert; i++) {
                    if (!h[i]) continue;
                    tot += h[i];
                    wsum += h[i] * i;
                    w8 += (i <= 8) ? h[i] : 0;
                    w16 += (i <= 16) ? h[i] : 0;
                    w24 += (i <= 24) ? h[i] : 0;
                    w32 += (i <= 32) ? h[i] : 0;
                    mx = std::max(mx, i);
                }
                // The tile the gate/up prefill GEMM actually resolves for this
                // queue (env -> card profile), not the "cfg 43 means 8, anything
                // else 16" guess this used to make: the schedule model below
                // prices ceil(p/M) row tiles, so a wrong M mis-prices every
                // makespan it reports.
                const int tile_m = moe_grp_tile_rows(qq, /*down=*/false, /*dec=*/false);
                double wtile = 0;
                for (int i = 0; i <= hp.n_expert; i++) {
                    if (h[i]) wtile += (double)h[i] * ((i + tile_m - 1) / tile_m);
                }
                // What the dispatched ORDER costs.  moe_grp_impl's grid is one
                // work-group per (expert, column block) in the order `active[]`
                // lists them, and each takes ceil(p/M) row tiles, so the list is
                // a schedule and the makespan depends entirely on the order it is
                // in.  `active[]` is built in ascending expert index, i.e. random
                // with respect to cost, so the 16-tile expert is as likely to go
                // last as first.  Greedy list-schedule both orders over 512 slots
                // (one per EU) and report the two makespans: that is the ceiling
                // on fixing this, measured before writing the fix.
                // NB: one work-group per (expert, COLUMN BLOCK), not per expert -
                // nwg = N/RB, and every column block of an expert walks the same
                // ceil(p/M) row tiles.  Getting that wrong makes the schedule look
                // 71 items on 512 slots (max 34 vs an ideal 1.05) and hides the
                // question entirely.
                const int nwg = (hp.n_ff_exp + 31) / 32; // gate/up: N = 512, RB = 32
                auto makespan = [&](bool lpt) {
                    std::vector<int> cost;
                    for (int i = 0; i < hn[0]; i++) {
                        const int p = hoff[hact[i] + 1] - hoff[hact[i]];
                        const int t = (p + tile_m - 1) / tile_m;
                        for (int b = 0; b < nwg; b++) cost.push_back(t);
                    }
                    if (lpt) std::sort(cost.begin(), cost.end(), std::greater<int>());
                    std::vector<long> slot(512, 0);
                    for (int c : cost) {
                        size_t best = 0;
                        for (size_t s = 1; s < slot.size(); s++) {
                            if (slot[s] < slot[best]) best = s;
                        }
                        slot[best] += c;
                    }
                    long mx = 0, sum = 0;
                    for (long v : slot) {
                        mx = std::max(mx, v);
                        sum += v;
                    }
                    return std::make_pair(mx, sum);
                };
                const auto in_order = makespan(false);
                const auto lpt = makespan(true);
                const long perfect = (in_order.second + 511) / 512;
                si::logf(
                        "[moe hist] n_tok=%d top_k=%d n_active=%d/%d mean=%.1f max=%d  <=8:%d <=16:%d <=24:%d "
                        "<=32:%d  tiles=%.0f (weight re-read x%.2f)\n",
                        n_tok, k, hn[0], hp.n_expert, (double)wsum / std::max(1, tot), mx, w8, w16, w24, w32, wtile,
                        wtile / std::max(1, tot));
                si::logf(
                        "[moe sched] M=%d nwg=%d  in-order makespan %ld tile-units, LPT %ld, perfect %ld  ->  LPT is "
                        "worth %.0f%% of the expert-GEMM time\n",
                        tile_m, nwg, in_order.first, lpt.first, perfect,
                        100.0 * (in_order.first - lpt.first) / std::max(1L, in_order.first));
                for (int i = 0; i <= hp.n_expert; i++) {
                    if (h[i]) si::logf("[moe hist]   pairs=%3d experts=%d\n", i, h[i]);
                }
            }
            }
            // d_x right after the reduce *is* the routed contribution (the
            // reduce accumulates into the residual), which is what cpu_ref's
            // moe_routed-0 snapshots; d_moe_acc is the per-expert partial and
            // holds n_tok*top_k pairs, so folding it is a different quantity.
            if (dbg_refdump && !engine::g_capturing_ &&
                (si::env::flag("PF_MOE_REFDUMP_ALL") || si::env::i32("PF_MOE_REFDUMP_LAYER", 0) == (int) moe_il)) {
                auto fpr = [&](const char * nm, const float * p, size_t n) {
                    double sum = 0, sumsq = 0, mx = 0;
                    for (size_t i = 0; i < n; i++) {
                        sum += p[i];
                        sumsq += (double) p[i] * p[i];
                        mx = std::max(mx, std::fabs((double) p[i]));
                    }
                    si::logf("[dump] %-20s sum=%.6f sumsq=%.6f max=%.6f\n", nm, sum, sumsq, mx);
                };
                std::vector<float> rr((size_t)n_tok * hp.n_embd);
                if (dev_read_back(qq, rr.data(), d_x, rr.size() * 4, "PF_MOE_REFDUMP")) {
                fpr(moe_il == 0 ? "routed-0" : "routed", rr.data(), rr.size());
                // the exact contribution: after minus before, elementwise.
                // Differences of *sums of squares* are not additive, so this is
                // the only honest per-token number.
                if (!before_r.empty()) {
                    std::vector<float> dr(rr.size());
                    for (size_t i = 0; i < dr.size(); i++) {
                        dr[i] = rr[i] - before_r[i];
                    }
                    {
                        char n3[48];
                        snprintf(n3, sizeof(n3), "routed_exact-L%d", (int) moe_il);
                        fpr(n3, dr.data(), dr.size());
                    }
                    for (int t : {0, n_tok - 1}) {
                        char n2[40];
                        snprintf(n2, sizeof(n2), "routed_exact%s/t%d", moe_il == 0 ? "-0" : "", t);
                        fpr(n2, dr.data() + (size_t) t * hp.n_embd, hp.n_embd);
                    }
                }
                }
            }
            g_lc.seg++;
            // PF_MOE_DUMP: the routed half's own diagnostics, one line per MoE
            // layer.  The expert choice is a *device* decision, so on a broken
            // model this is the only thing that says whether the router read a
            // sane hidden state and whether the experts amplified it.  Decode
            // only, and never while a command graph is being recorded: the
            // multi-device prefill pipeline has two chunks in flight and a
            // blocking device-to-host read here deadlocks it.
            if (moe_dump && mode == 0 && !engine::g_capturing_ && moe_dump_n < hp.n_layer) {
                moe_dump_n++;
                std::vector<int32_t> hi(8);
                qq.memcpy(hi.data(), d_moe_ids, 8 * sizeof(int32_t)).wait();
                // full scan of the routed buffers, not just pair 0: one NaN in
                // one (token, expert) pair is enough to poison the layer, and a
                // partial read cannot tell "this pair is bad" from "the whole
                // buffer is bad"
                {
                    const size_t npr = (size_t)n_tok * k;
                    std::vector<float> hb(npr * (size_t)hp.n_ff_exp), ab(npr * (size_t)hp.n_embd);
                    qq.memcpy(hb.data(), d_moe_h, hb.size() * sizeof(float)).wait();
                    qq.memcpy(ab.data(), d_moe_acc, ab.size() * sizeof(float)).wait();
                    size_t bh = 0, ba = 0;
                    int hpair = -1, apair = -1;
                    double hmax = 0, amax = 0;
                    for (size_t i = 0; i < hb.size(); i++) {
                        if (!std::isfinite(hb[i])) { if (!bh) hpair = (int)(i / hp.n_ff_exp); bh++; }
                        else hmax = std::max(hmax, std::fabs((double)hb[i]));
                    }
                    for (size_t i = 0; i < ab.size(); i++) {
                        if (!std::isfinite(ab[i])) { if (!ba) apair = (int)(i / hp.n_embd); ba++; }
                        else amax = std::max(amax, std::fabs((double)ab[i]));
                    }
                    if (bh || ba) {
                        si::logf("[moe] il=%2d NONFINITE h=%zu (first pair %d, id %d) acc=%zu (first pair %d, id %d)"
                                        " |max h=%.4g acc=%.4g\n", moe_il, bh, hpair,
                                hpair >= 0 ? hi[hpair % k] : -1, ba, apair, apair >= 0 ? hi[apair % k] : -1, hmax, amax);
                        // which rows, and does the address the kernel derives for
                        // this expert actually hold this layer's bytes?
                        int rlo = 1 << 30, rhi = -1;
                        for (int pr = 0; pr < n_tok * k; pr++) {
                            for (int n = 0; n < hp.n_embd; n++) {
                                if (!std::isfinite(ab[(size_t)pr * hp.n_embd + n])) {
                                    rlo = std::min(rlo, n);
                                    rhi = std::max(rhi, n);
                                }
                            }
                        }
                        si::logf("[moe]   bad acc rows %d..%d of %d\n", rlo, rhi, hp.n_embd);
                        const moe_t & M = m.layers[(size_t)moe_il].moe;
                        std::vector<int32_t> smh((size_t)hp.n_expert);
                        qq.memcpy(smh.data(), d_moe_slotmap + (size_t)moe_il * hp.n_expert,
                                  (size_t)hp.n_expert * sizeof(int32_t)).wait();
                        for (int j = 0; j < k && j < 8; j++) {
                            const int e = hi[j], sl = smh[e];
                            const char * db = (const char *)wptr(dev, M.down_exps.data);
                            const size_t off = (size_t)sl * moe_slot_db[(size_t)moe_il];
                            si::logf("[moe]   expert %d slot %d off %zu (plane %zu, tensor %zu)\n", e, sl, off,
                                    M.down_exps.plane_bytes, M.down_exps.total_bytes());
                            if (sl < 0) continue;
                            for (int row : {0, hp.n_embd / 2, hp.n_embd - 1}) {
                                const size_t roff = off + (size_t)row * (hp.n_ff_exp / 256) * 176;
                                std::vector<char> got(176);
                                qq.memcpy(got.data(), db + roff, 176).wait();
                                const char * hb = (const char *)M.down_exps.data + roff;
                                si::logf("[moe]     row %4d @%zu %s (host d=%.4g dev d=%.4g)\n", row, roff,
                                        memcmp(got.data(), hb, 176) == 0 ? "matches host" : "DIFFERS",
                                        (float)*(const uint16_t *)hb,
                                        (float)*(const uint16_t *)got.data());
                            }
                        }
                    }
                }
                std::vector<float> hw(8), ha(hp.n_embd), hx0(hp.n_embd), hxn(hp.n_embd), hh(hp.n_ff_exp), wv(hp.n_embd);
                qq.memcpy(hw.data(), d_moe_wts, 8 * sizeof(float)).wait();
                qq.memcpy(ha.data(), d_moe_acc, (size_t)hp.n_embd * sizeof(float)).wait();
                qq.memcpy(hx0.data(), d_x, (size_t)hp.n_embd * sizeof(float)).wait();
                qq.memcpy(hxn.data(), d_xnorm, (size_t)hp.n_embd * sizeof(float)).wait();
                qq.memcpy(hh.data(), d_moe_h, (size_t)hp.n_ff_exp * sizeof(float)).wait();
                double sa = 0, sx = 0, sn = 0, sh = 0, sw = 0;
                for (int i = 0; i < hp.n_embd; i++) {
                    sa += (double)ha[i] * ha[i];
                    sx += (double)hx0[i] * hx0[i];
                    sn += (double)hxn[i] * hxn[i];
                    sw += (double)wv[i] * wv[i];
                }
                for (int i = 0; i < hp.n_ff_exp; i++) sh += (double)hh[i] * hh[i];
                // the norm weight's rms is the *floor* on |xnorm|: RMSNorm
                // returns x/rms(x) * w, so a correct layer gives |xnorm| ~ |w|
                const double wref = std::sqrt(sw / hp.n_embd);
                si::logf("[moe] il=%2d ids", moe_il);
                for (int i = 0; i < 8; i++) si::logf(" %d/%.4g", hi[i], hw[i]);
                si::logf(" |rms xnorm=%.4g (w=%.4g) h=%.4g acc=%.4g d_x=%.4g\n", std::sqrt(sn / hp.n_embd),
                        wref, std::sqrt(sh / hp.n_ff_exp), std::sqrt(sa / hp.n_embd), std::sqrt(sx / hp.n_embd));
            }
            return;
        }
        // moe_epilogue: d_x += sigmoid(gate_inp_shexp . d_xnorm) * shared_out
        if (dbg_refdump && il == 0 && !engine::g_capturing_ && mode == 0) {
            std::vector<float> b((size_t)rows * hp.n_embd);
            dev_queue(dev).memcpy(b.data(), d_x, b.size() * sizeof(float)).wait();
            double sum = 0, sumsq = 0, mx = 0;
            for (float v : b) { sum += v; sumsq += (double)v * v; mx = std::max(mx, std::fabs((double)v)); }
            si::logf("[dump] %-20s sum=%.6f sumsq=%.6f max=%.6f\n", "ffn_out-0", sum, sumsq, mx);
        }
        if (!abl_noshexp) {
            if (on_cpu) {
                // d_x += sigmoid(gate_inp_shexp . xnorm) * shared.  Same formula as
                // moe_gate_add_launch, one sub-group per token there and one
                // worker per token here.
                cpu_moe_epilogue(d_xnorm, hp.n_embd,
                                 M.gate_inp_shexp ? wptr(dev, M.gate_inp_shexp) : nullptr, M.gate_inp_shexp_type,
                                 n_tok, hp.n_embd, d_moe_shout, hp.n_embd, d_x, hp.n_embd);
            } else {
            moe_gate_add_launch(qq, M.gate_inp_shexp ? wptr(dev, M.gate_inp_shexp) : nullptr, M.gate_inp_shexp_type,
                                d_xnorm, hp.n_embd, n_tok, hp.n_embd, d_moe_shout, hp.n_embd, d_x, hp.n_embd);
            }
        }
    };
    auto gemv_at = [&](size_t idx) {
        if (plan.calls[idx].kind != seg_plan::call_t::dense) {
            moe_call(idx);
            return;
        }
        const int gb = plan.calls[idx].group_begin;
        const int gc = plan.calls[idx].group_count;
        if (dbg_pfb2) {
            const gemv_seg & s0 = plan.segs[plan.groups[gb].off];
            si::logf("[gemv_at] idx=%zu groups=%d first_w8=%d mode=%d rows=%d", idx, gc, s0.w8.vals ? 1 : 0,
                    mode, rows);
            if (plan.calls[idx].tb == 1) {
                si::logf(" HEAD x=%p out=%p out_stride=%d n_rows=%d type=%u d_x=%p d_logits=%p",
                        (const void *)s0.x, (void *)s0.out, s0.out_stride, s0.n_rows, s0.type, (void *)d_x,
                        (void *)d_logits);
            }
            si::logf("\n");
        }
        // DP4A path: quantize this call's activations once, then run the
        // int8 GEMMs (segments with a w8 view) and fp32 GEMVs (the rest)
        const int tb = plan.calls[idx].tb;
        // the head call runs on a single token (d_last_hidden) - never batched
        const bool single = (tb == 1);
        const auto a_grp = tnow();
        const int nb = single ? 1 : NCH;
        // chunk-batched prefill: one M-tiled GEMM over all chunks' tokens.  The
        // activation layout is (g*tbm + t) with t the flat token index (chunk
        // rows are tpb=32 apart, so the tokens are contiguous).
        const int tbm = (mode == 2 && !single) ? rows : tb;
        // f32 GEMM path (model profile `f32_gemm`): the decoder's linears were
        // dequantized once at load and the generic f32 kernel runs every
        // segment.  This skips the int8 activation quantization, which is the
        // difference that matters for a small fine-tuned model; the raw GGUF
        // copies are still uploaded because the embedding kernel reads them.
        if (f32_path_) {
            bool ok = true;
            const int gb0 = plan.calls[idx].group_begin;
            const int gc0 = plan.calls[idx].group_count;
            for (int g = 0; g < gc0 && ok; g++) {
                const seg_plan::group_t & gr = plan.groups[gb0 + g];
                for (int j = 0; j < gr.n && ok; j++) {
                    const gemv_seg & sj = plan.segs[gr.off + j];
                    auto it = f32_weights_.find(sj.w);
                    if (it == f32_weights_.end()) {
                        ok = false;
                        break;
                    }
                    const float * xsrc = sj.x;
                    int xs = sj.x_stride;
                    if (sj.act_up) {
                        if (!d_f32act) {
                            ok = false;
                            break;
                        }
                        vit_silu_mul_launch(dev_queue(cur_dev), sj.x, sj.act_up, sj.x_stride, d_f32act, tbm, sj.K);
                        xsrc = d_f32act;
                        xs = sj.K;
                    }
                    vit_gemm_launch(dev_queue(cur_dev), it->second.ptr, GGML_TYPE_F32, sj.n_rows, sj.K, xsrc, xs, sj.out,
                                    sj.out_stride, tbm, sj.alpha, sj.residual);
                }
            }
            if (ok) {
                return;
            }
        }
        // PF_GEMM_DNNL: run this call's w8 GEMMs on oneDNN.  Per call, not per
        // segment: the activation quantization is shared by all tensors of the
        // call, exactly like the dp4a xq_launch above.  Only take this route
        // when every w8 segment of the call has a converted weight (otherwise
        // the dp4a kernel below needs the x8 buffers quantized the usual way).
        // Mode 1 (chunked, incl. the <32-token prompt tail) also runs its GEMMs
        // on oneDNN, at M = kMaxT: the chunked path is otherwise ~100 ms for a
        // 25-token tail because every GEMM is a full-weight pass at M=32.
        // the dnnl_gemm bound to the backend computing the current call (the
        // single-device instance, or the device's own in multi-device mode)
        dnnl_gemm * D = dnnl_for(cur_dev);
        const bool dnnl_call = [&]() -> bool {
            // single-device decode keeps the dp4a GEMV; multi-device without a
            // SIn copy routes decode through oneDNN too (M=1, via the custom
            // i8_row_gemv), so all of the layer linears live in one int8
            // representation for both phases
            // `single` calls outside decode used to be excluded, which sent the
            // *prefill* LM head to the fp32 dequant gemv_group - the same slow
            // path the decode head had (10.1 vs 3.3 ms).  Now that the head's
            // weight is only a oneDNN entry (its raw device copy is skipped when
            // it was converted), that fallback would also dereference a host
            // pointer, so the oneDNN branch must cover it.  The remaining checks
            // still require an xq entry and a convertible weight per segment.
            if (!D || (mode == 0 && !multi_dev)) {
                return false;
            }
            if (idx >= plan.calls.size() || !plan.calls[idx].xq.x) {
                return false;
            }
            const int gb0 = plan.calls[idx].group_begin;
            const int gc0 = plan.calls[idx].group_count;
            for (int g = 0; g < gc0; g++) {
                const seg_plan::group_t & gr0 = plan.groups[gb0 + g];
                for (int j = 0; j < gr0.n; j++) {
                    const gemv_seg & sj = plan.segs[gr0.off + j];
                    // key: the SIn w8 copy on the single-device path, the fp32
                    // device weight pointer (gemv_seg::w) in multi-device mode
                    const void * key = sj.w8.vals ? sj.w8.vals : sj.w;
                    const int kk = sj.w8.vals ? sj.w8.K : sj.K;
                    // multi-device has no w8 view: every segment of the call is
                    // routed to oneDNN, so all of them must be convertible
                    const bool need = sj.w8.vals || multi_dev;
                    if (need
                        && (!(D->has_weight(key) || D->has_weight_w4(key) || D->has_weight_k5(key)
                              || D->has_weight_cb4(key))
                            || kk != plan.calls[idx].xq.K)) {
                        // a whole call is dropped from the oneDNN path because of
                        // one segment, and the fp32 fallback it lands on writes
                        // nothing in mode 2 - so name the segment instead of
                        // letting it surface as an all-zero activation
                        if (dbg_refdump && !engine::g_capturing_ && dbg_refdump_dnnl > 0) {
                            dbg_refdump_dnnl--;
                            si::logf(
                                    "[dump] dnnl_call=false idx=%d seg=%d type=%d K=%d w8=%d need=%d has_w=%d w4=%d k5=%d "
                                    "cb4=%d kk=%d xqK=%d\n",
                                    (int)idx, j, (int)sj.type, (int)sj.K, sj.w8.vals ? 1 : 0, (int)need,
                                    (int)D->has_weight(key), (int)D->has_weight_w4(key), (int)D->has_weight_k5(key),
                                    (int)D->has_weight_cb4(key), (int)kk, (int)plan.calls[idx].xq.K);
                        }
                        return false;
                    }
                }
            }
            return true;
        }();
        // The view every GEMM below must carry: it names the one activation
        // quantized for this call, so a later GEMM in the same call cannot
        // accidentally read a different one - and a call that skipped the
        // quantize no longer compiles.  Invalid when dnnl_call is false, which is
        // exactly when the gemm paths below are not taken either.
        act_view av;
        bool fused_quant = false;
        if (dnnl_call) {
            const seg_plan::xq_t & xq = plan.calls[idx].xq;
            // M == 1 decode: one launch for this call's activation quantizer AND
            // all of its plain-int8 segments.  A 0.8B-class decoder has ~360
            // kernels per token and most projections are 0.1-9 MB, so the launch
            // floor is a large share of the step; this removes the quantizer
            // (4/layer) and fuses q|k|v / gate|up (up to 3 launches -> 1).  The
            // kernel reproduces act_quant_grp_launch and i8_grp_gemv_impl's
            // arithmetic exactly, so the output is unchanged; a call with an
            // unconvertible segment or a K/SLM the kernel cannot take returns
            // false and this falls through to the ordinary path below.
            if (mode == 0 && tb == 1) {
                const int c0 = plan.calls[idx].seg_off;
                const int cs = plan.calls[idx].seg_count;
                bool ok = cs >= 1 && cs <= 4 && xq.K > 0 && (xq.K % 32) == 0;
                const void * keys[4];
                int nrows[4];
                const float * outs[4], * res[4];
                float alphas[4];
                int call_rows = 0;
                for (int j = 0; ok && j < cs; j++) {
                    const gemv_seg & sj = plan.segs[c0 + j];
                    ok = !sj.w8.vals && sj.i8 == 0 && sj.K == xq.K && D->has_weight(sj.w);
                    keys[j] = sj.w;
                    nrows[j] = sj.n_rows;
                    outs[j] = sj.out;
                    res[j] = sj.residual;
                    alphas[j] = sj.alpha;
                    call_rows += sj.n_rows;
                }
                // A single very wide segment (the LM head: 150k rows) pays more
                // to re-quantize the activation per work-group than the one
                // launch it saves, so it keeps the separate quantizer.
                if (cs == 1 && call_rows > 8192) {
                    ok = false;
                }
                if (ok) {
                    fused_quant = D->gemm_i8_quant_group(xq.x, xq.up, keys, nrows, outs, res, alphas, cs, xq.K);
                }
            }
            // The u4 counterpart of the branch above: with PF_W4_ALL a decode
            // call's segments are native-u4 stores, so the int8 fusion declines
            // and every call paid a separate activation quantizer (~160/step).
            // PF_W4_QFUSE=0 restores it for A/B.  Same wide-single-segment
            // exclusion: the LM head's requantization per work-group costs more
            // than the launch it saves.
            // The default is this queue's card profile: the fusion pays by
            // saving a launch against a per-work-group requantization, and that
            // trade was only measured on the 64-EU part (arc_140v).  A
            // 512-EU card launches ~8x the work-groups, so its requantization
            // redundancy grows with the machine and the injective step is not
            // free there; it stays off until measured.  PF_W4_QFUSE overrides.
            const bool w4_qfuse =
                si::dev::profile_flag(dev_queue(cur_dev), "PF_W4_QFUSE",
                                      si::dev::for_queue(dev_queue(cur_dev)).moe.w4_qfuse != 0);
            if (!fused_quant && w4_qfuse && mode == 0 && tb == 1) {
                const int c0 = plan.calls[idx].seg_off;
                const int cs = plan.calls[idx].seg_count;
                bool ok = cs >= 1 && cs <= 4 && xq.K > 0 && (xq.K % 32) == 0;
                const void * keys[4];
                int nrows[4];
                const float * outs[4], * res[4];
                float alphas[4];
                int call_rows = 0;
                for (int j = 0; ok && j < cs; j++) {
                    const gemv_seg & sj = plan.segs[c0 + j];
                    ok = !sj.w8.vals && sj.i8 == 0 && sj.K == xq.K && D->has_weight_w4(sj.w);
                    keys[j] = sj.w;
                    nrows[j] = sj.n_rows;
                    outs[j] = sj.out;
                    res[j] = sj.residual;
                    alphas[j] = sj.alpha;
                    call_rows += sj.n_rows;
                }
                if (cs == 1 && call_rows > 8192) {
                    ok = false;
                }
                if (ok) {
                    fused_quant = D->gemm_w4_quant_group(xq.x, xq.up, keys, nrows, outs, res, alphas, cs, xq.K);
                }
            }
            if (!fused_quant) {
            const auto a2 = tnow();
            // The LM head is always the plan's last call.  PF_HEAD_U4 routes it
            // through the extra u4 store that setup_md_dnnl registers beside the
            // int8 one (both decode and the single-token prefill head are M == 1
            // here).  The MTP verify is excluded: its head readout is part of the
            // acceptance oracle and stays on the int8 store it was measured with.
            static const bool head_u4 = [] {
                const char * e = si::env::str("PF_HEAD_U4");
                return !e || atoi(e) != 0;
            }();
            const bool is_head = head_u4 && plan.has_head && idx + 1 == plan.calls.size() && !inf->mtp_dry;
            // decode reads the even/odd split in the u4 GEMV; prefill does not
            // do_split also feeds the native-u4 GEMM's even/odd activation planes,
            // which the MTP speculative verify (a mode-2 batch) uses.
            av = D->quantize(xq.x, xq.up, xq.x_stride, xq.up_stride, tbm, xq.K,
                             /*do_split=*/mode == 0 || inf->mtp_dry != 0 || is_head);
            // one-shot: the first quantise of the layer-0 prefill is where a
            // zeroed d_qkv originates (an all-zero int8 activation makes the
            // GEMM write exact zeros, which is indistinguishable from "the GEMM
            // never ran" downstream)
            if (dbg_refdump && !engine::g_capturing_ && dbg_refdump_xq) {
                dbg_refdump_xq = false;
                // view fields only: act_data()/act_scales() dereference the
                // view and fault on a degenerate one, which is itself the thing
                // being diagnosed here
                double xn = 0;
                {
                    std::vector<float> t(256);
                    dev_queue(cur_dev).memcpy(t.data(), xq.x, t.size() * 4).wait();
                    for (float v : t) {
                        xn += std::fabs((double)v);
                    }
                }
                si::logf("[dump] xq0 M=%d K=%d |x[..256]|=%.6f view{m=%d k=%d split=%d gen=%u valid=%d}\n", tbm, xq.K,
                        xn, av.m, av.k, (int)av.split, av.gen, (int)av.valid());
            }
            g_lc.calls++;
            g_lc.xq++;
            g_lc.xq_merge += (g_lc.xq_prev == xq.x) ? 1 : 0;
            g_lc.xq_prev = xq.x;
            if (prof_on()) {
                sync_cur();
                prof_acc[5] += tms(a2, tnow());
            }
            } // !fused_quant
        } else if (idx < plan.calls.size() && plan.calls[idx].xq.x) {
            const seg_plan::xq_t & xq = plan.calls[idx].xq;
            const bool p2 = prof_on();
            const auto a2 = tnow();
            if (mode == 2 && !single) {
                cur_be->xq(xq.x, xq.up, xq.x_stride, xq.up_stride, d_x8, d_xmeta, d_xsumq, inf, tbm, xq.K);
            } else {
                for (int r = 0; r < nb; r++) {
                    const float * xr = xq.x + (size_t)r * kMaxT * xq.x_stride;
                    const float * ur = xq.up ? xq.up + (size_t)r * kMaxT * xq.up_stride : nullptr;
                    // TB must be the call's token count (kMaxT for prefill chunks,
                    // the batch size for decode) - it sets the x8 group stride
                    cur_be->xq(xr, ur, xq.x_stride, xq.up_stride, d_x8 + (size_t)r * (size_t)xq.K * tb,
                              d_xmeta + (size_t)r * (xq.K / 32), d_xsumq + (size_t)r * (xq.K / 16), inf, tb, xq.K);
                }
            }
            if (p2) {
                sync_cur();
                prof_acc[5] += tms(a2, tnow());
            }
        }
        for (int g = 0; !fused_quant && g < gc; g++) {
            const seg_plan::group_t & gr = plan.groups[gb + g];
            const gemv_seg & s0 = plan.segs[gr.off];
            if (dbg_refdump && !engine::g_capturing_ && dbg_refdump_path && idx == 0) {
                dbg_refdump_path = false;
                si::logf(
                        "[dump] grp0 idx=%d mode=%d tbm=%d K=%d n_rows=%d out_stride=%d w8=%d i8=%d dnnl_call=%d\n",
                        (int)idx, mode, (int) tbm, (int) s0.K, (int) s0.n_rows, (int) s0.out_stride, s0.w8.vals ? 1 : 0,
                        s0.i8 ? 1 : 0, (int)dnnl_call);
            }
            const auto a_g2 = tnow();
            if (s0.i8) {
                // CPU integer path: compute straight from the GGUF blocks
                if (mode != 0 && !single) {
                    for (int j = 0; j < gr.n; j++) {
                        cur_be->i8_gemm(plan.segs[gr.off + j], tbm);
                    }
                } else {
                    for (int r = 0; r < nb; r++) {
                        for (int j = 0; j < gr.n; j++) {
                            const gemv_seg sj =
                                (nb > 1) ? row_offset_seg(plan.segs[gr.off + j], r, kMaxT) : plan.segs[gr.off + j];
                            if (tb == 1) {
                                cur_be->i8_gemv(sj);
                            } else {
                                cur_be->i8_gemm(sj, tb);
                            }
                        }
                    }
                }
            } else if (s0.w8.vals) {
                // a group may hold several DP4A segments (same quant type, e.g.
                // wqkv+wgate or ffn_gate+ffn_up): each is a separate GEMM
                // (mode 1 chunked prefill uses the same path with tbm = kMaxT)
                if (mode != 0 && !single) {
                    for (int j = 0; j < gr.n; j++) {
                        const gemv_seg & sj = plan.segs[gr.off + j];
                        if (dnnl_call
                            && D->gemm(av, sj.w8.vals, sj.residual, sj.alpha, tbm, sj.w8.K, sj.out, sj.out_stride)) {
                            continue;
                        }
                        // fallback: an unsupported oneDNN shape (unexpected) needs
                        // the dp4a x8 quantization the dnnl_call branch skipped
                        if (dnnl_call) {
                            const seg_plan::xq_t & xq = plan.calls[idx].xq;
                            cur_be->xq(xq.x, xq.up, xq.x_stride, xq.up_stride, d_x8, d_xmeta, d_xsumq, inf, tbm,
                                      xq.K);
                        }
                        cur_be->dp4a_gemm(sj.w8, sj.x8, sj.xmeta, sj.xsumq, sj.out, sj.out_stride, sj.residual, sj.alpha, tbm);
                    }
                } else {
                    for (int r = 0; r < nb; r++) {
                        for (int j = 0; j < gr.n; j++) {
                            const gemv_seg sj =
                                (nb > 1) ? row_offset_seg(plan.segs[gr.off + j], r, kMaxT) : plan.segs[gr.off + j];
                            if (tb == 1) { // single-token decode: dedicated coalesced GEMV
                                cur_be->dp4a_gemv(sj.w8, sj.x8, sj.xmeta, sj.xsumq, sj.out, sj.residual, sj.alpha);
                            } else {
                                cur_be->dp4a_gemm(sj.w8, sj.x8, sj.xmeta, sj.xsumq, sj.out, sj.out_stride,
                                              sj.residual, sj.alpha, tb);
                            }
                        }
                    }
                }
            } else if (multi_dev && dnnl_call) {
                // multi-device GPU group: segments carry no SIn w8 view (the
                // w8 copies are not built), so run the prefill GEMMs on the
                // device's oneDNN instance, keyed by gemv_seg::w.  dnnl_call
                // verified every segment of the call is convertible; a gemm
                // failure (unexpected) falls the whole group back to fp32.
                bool dnnl_done = true;
                const int8_t * aq = D->act_data(av);
                const float * asc = D->act_scales(av);
                bool decoded = false;
                // ONE ROW ONLY.  `i8_row_gemv_multi` is the single-token GEMV:
                // it reads one activation row and writes one output row, so on a
                // batched decode (tb >= 2) rows 1..N-1 - including d_logits row 1 -
                // were never written and every sequence but row 0 sampled stale
                // memory.  With tb >= 2 fall through to the two M-aware paths
                // below (gemm_i8_group for M <= 13, per-segment gemm_w4/gemm).
                if (tb == 1 && aq && asc) {
                    // all segments of the call share the activation row: one
                    // GEMV launch covers the whole call
                    bool all = true;
                    int tot = 0;
                    for (int j = 0; j < gr.n; j++) {
                        const gemv_seg & sj = plan.segs[gr.off + j];
                        if (!sj.wi8 || !sj.wsc) {
                            all = false;
                            break;
                        }
                        tot += sj.n_rows;
                    }
                    if (all) {
                        static const bool nogemv = si::env::flag("PF_ABL_NOGEMV");
                        if (!nogemv) {
                            cur_be->i8_row_gemv_multi(d_segs + gr.off, gr.n, tot, aq, asc, D->act_sum(av));
                        }
                        decoded = true;
                    }
                }
                static const bool nofuse = si::env::flag("PF_NOFUSE");
                if (!decoded && !nofuse && gr.n > 1 && tbm <= 13) {
                    // Narrow int8 group: one launch for the whole group.  The
                    // GDN puts ssm_alpha and ssm_beta (48 rows each) in one
                    // group, and a per-segment launch costs ~40 us of exposed
                    // latency for 0.26 MB - 48 layers x 2 of them is a quarter of
                    // the MTP verify's marginal-row budget.  Returns false when
                    // the group is not eligible, and the per-segment path below
                    // runs unchanged.
                    const void * keys[4];
                    const float * outs[4], * res[4];
                    int nrows[4];
                    float alphas[4];
                    bool ok = gr.n <= 4;
                    for (int j = 0; ok && j < gr.n; j++) {
                        const gemv_seg & sj = plan.segs[gr.off + j];
                        keys[j] = sj.w;
                        nrows[j] = sj.n_rows;
                        outs[j] = sj.out;
                        res[j] = sj.residual;
                        alphas[j] = sj.alpha;
                        ok = sj.K == plan.segs[gr.off].K && sj.out_stride == plan.segs[gr.off].out_stride;
                    }
                    if (ok) {
                        decoded = D->gemm_i8_group(av, keys, nrows, outs, plan.segs[gr.off].out_stride, res, alphas,
                                                   gr.n, tbm, plan.segs[gr.off].K);
                        if (si::env::flag("PF_FUSEDBG")) {
                            static long fused = 0, tried = 0;
                            tried++;
                            fused += decoded;
                            si::logf("[fused] M=%d gr.n=%d K=%d -> %d (tried=%ld fused=%ld)\n", tbm, gr.n,
                                    plan.segs[gr.off].K, (int)decoded, tried, fused);
                        }
                    }
                }
                if (!decoded) {
                    for (int j = 0; j < gr.n; j++) {
                        const gemv_seg & sj = plan.segs[gr.off + j];
                        // 4-bit weights first (u4 + grouped step scales + offset
                        // correction); gemm() returns false for those keys, and
                        // gemm_w4() returns false for int8 keys - so either
                        // order works, try the 4-bit one first.
                        static long c_w4 = 0, c_i8 = 0, c_fb = 0;
                        static const bool w4dbg = [] {
                            const char * e = si::env::str("PF_W4_DEBUG");
                            return e && atoi(e) != 0;
                        }();
                        g_lc.seg++;
                        g_lc.seg_merge += (g_lc.seg_prev_key != nullptr && g_lc.seg_prev_k == sj.K
                                           && g_lc.seg_prev_out == sj.out_stride)
                                              ? 1
                                              : 0;
                        g_lc.seg_prev_key = sj.w;
                        g_lc.seg_prev_k = sj.K;
                        g_lc.seg_prev_out = sj.out_stride;
                        if (D->gemm_w4(av, sj.w, sj.residual, sj.alpha, tbm, sj.K, sj.out, sj.out_stride)) {
                            c_w4++;
                            continue;
                        }
                        if (D->gemm(av, sj.w, sj.residual, sj.alpha, tbm, sj.K, sj.out, sj.out_stride)) {
                            c_i8++;
                            continue;
                        }
                        c_fb++;
                        static int nrep = 0;
                        if (w4dbg && nrep++ < 3) {
                            si::logf(
                                    "[w4] segment fell through: w4=%ld i8=%ld fb=%ld (mode=%d M=%d K=%d w4key=%d)\n",
                                    c_w4, c_i8, c_fb, mode, tbm, sj.K, (int)D->has_weight_w4(sj.w));
                        }
                        dnnl_done = false;
                        break;
                    }
                }
                if (!dnnl_done) {
                    cur_be->gemv_group(gr.type, d_segs + gr.off, gr.n, gr.rows, tb, plan.calls[idx].nsb,
                                       (mode == 2 && !single) ? NCH : 0);
                }
            } else if (mode == 2 && !single) {
                // chunk-batched prefill: one dispatch over all chunk rows via
                // the token-block grid.  Per-row calls of these (small) fp32
                // tensors cost ~0.5 ms of dispatch tail each, so one call per
                // group is much cheaper than NCH calls.
                cur_be->gemv_group(gr.type, d_segs + gr.off, gr.n, gr.rows, tb, plan.calls[idx].nsb, NCH);
            } else {
                for (int r = 0; r < nb; r++) {
                    const gemv_seg * segs_r = (nb > 1 && d_segs_rows) ? d_segs_rows + (size_t)r * NSEG : d_segs;
                    cur_be->gemv_group(gr.type, segs_r + gr.off, gr.n, gr.rows, tb, plan.calls[idx].nsb, 0);
                }
            }
            if (dbg_segs != -2 && (dbg_segs < 0 || dbg_segs == dbg_layer)) {
                for (int j = 0; j < gr.n; j++) {
                    const gemv_seg & sj = plan.segs[gr.off + j];
                    const seg_plan::xq_t & xq0 = plan.calls[idx].xq;
                    dbg_dump_seg(dev_queue(cur_dev), sj, idx, tb, plan.calls[idx].nsb, NCH,
                                 sj.act_up ? sj.x_stride : 0, xq0.x_stride, xq0.up_stride);
                }
            }
            if (prof) {
                sync_cur();
                const double dt = tms(a_g2, tnow());
                if (s0.w8.vals || s0.i8 || (multi_dev && dnnl_call)) {
                    c_g8 += dt;
                } else {
                    c_gf += dt;
                }
            }
        }
        (void)a_grp;
    };
    auto gemv = [&]() {
        const auto a = tnow();
        gemv_at(ci);
        const int my_ci = (int)ci;
        ci++;
        if (prof) {
            sync_cur();
            const double dt = tms(a, tnow());
            c_gemv += dt;
            if (my_ci < 256) {
                prof_ci_t[my_ci] += dt;
                prof_ci_n[my_ci]++;
            }
        }
    };
    const float * out_norm = wf32(0, m.output_norm);
    int attn_idx = 0;
    const int T = (mode == 0) ? rows : (mode == 2 ? rows : kMaxT);
    // grid extents: decode = `rows` sequences x 1 token, prefill = 1 row x `rows`
    // tokens, chunk-batched prefill = NCH chunk rows x kMaxT tokens
    const int nrows = (mode == 0) ? rows : (mode == 2 ? NCH : 1);
    const int nreal = (mode == 0) ? 1 : (mode == 2 ? kMaxT : rows);
    // debug stops: 1 = after the first sub-layer of a layer, 2 = after post-attn
    // norm, 3 = after the first FFN GEMM, 4 = right after the embedding
    const int dbg_mid = [] {
        const char * e = si::env::str("PF_DBG_MID");
        return e ? atoi(e) : 0;
    }();

    if (!phased || ph->embed) {
        const auto a = tnow();
        // the plan builders leave the members bound to the last layer's device;
        // the embedding always runs on the primary device, so bind its buffers
        // before writing d_x (otherwise device 0 reads the other partition's USM)
        if (multi_dev) {
            bind_acts(0);
        }
        cur_be = &backend();
        cur_be->embed(wptr(0, m.tok_embd.data), m.tok_embd.type, inf, d_x, hp.n_embd, m.tok_embd_row_bytes);
        if (prof) {
            sync_cur();
            c_embed += tms(a, tnow());
        }
        if (dbg_dump) {
            dbg_dump_fp(dev_queue(0), d_x, hp.n_embd, "embed", -1, 0);
        }
        if (dbg_mid == 4 && !phased) {
            return;
        }
    }

    const int stop_layer = [] {
        const char * e = si::env::str("STOP_AFTER_LAYER");
        return e ? atoi(e) : -1;
    }();
    int prev_dev = 0; // embedding runs on the primary device
    // The members must be bound to the phase's device before its kernels are
    // recorded.
    if (phased && multi_dev) {
        bind_acts(ph->dev);
        prev_dev = ph->dev;
        cur_dev = ph->dev; // gemv_at reads dnnl_for(cur_dev)
    }
    const int il_beg = phased ? ph->l0 : 0;
    const int il_end = phased ? ph->l1 : hp.n_layer;
    const bool head_only = phased && ph->head && ph->l0 == ph->l1;
    if (phased && (size_t)hp.n_layer + 1 <= plan.layer_c0.size()) {
        // a phase starts at its first layer's call, not at call 0
        ci = (size_t)plan.layer_c0[head_only ? (size_t)hp.n_layer : (size_t)il_beg];
    }
    // The plan is consumed in build order through ci (gemv() advances it once
    // per call, 4 per layer).  A cursor starting anywhere else makes the
    // partition read another layer's call metadata while executing its own
    // segments - the silent-wrong-layers failure.  Plans without a layer_c0
    // (plan_mtp_, consumed by direct index, never here) skip the check.
    const bool have_c0 = plan.layer_c0.size() == (size_t)hp.n_layer + 1;
    if (have_c0) {
        const size_t ci_beg = phased ? (size_t)plan.layer_c0[head_only ? (size_t)hp.n_layer : (size_t)il_beg] : 0;
        if (ci != ci_beg) {
            throw std::runtime_error("record_forward: call cursor starts at " + std::to_string(ci) + ", phase needs " +
                                     std::to_string(ci_beg));
        }
    }
    // debug: 1 = after the first sub-layer of a layer, 2 = after post-attn
    // norm, 3 = after the first FFN GEMM, 4 = right after the embedding
    static int dbg_call_no = -1;
    for (int il = il_beg; il < il_end; il++) {
        const layer_t & L = m.layers[il];
        // multi-device: pick this layer's backend; synchronize the previous
        // device at a partition boundary so its writes to the shared host-USM
        // activations are visible before the next device reads them
        compute_backend & LB = be_of(il);
        cur_be = &LB;
        const int dev = multi_dev ? layer_dev_[il] : 0;
        cur_dev = dev;
        dbg_layer = il;
        moe_il = il;
        // Research hook (research/): capture the per-token residual stream d_x
        // at the *input* of each layer, for an alternative signal source to the
        // single-token FFN capture.  The caller pre-sizes and pins x_cap_out;
        // x_cap_rows<=0 disables it.  No env var needed, like ffn_cap_out.
        if (x_cap_out && x_cap_rows > 0 && d_x) {
            dev_read_back(dev_queue(cur_dev),
                          x_cap_out + (size_t)il * (size_t)x_cap_rows * hp.n_embd,
                          d_x, (size_t)x_cap_rows * hp.n_embd * sizeof(float), "x capture");
        }
        if (!phased && multi_dev && dev != prev_dev) {
            const auto a_ho = tnow();
            handoff_x(prev_dev, dev, (size_t)nrows * (size_t)nreal);
            stamp(prof_acc[9], a_ho);
            bind_acts(dev);
            prev_dev = dev;
        }
        static const bool nogdn = [] {
            const char * e = si::env::str("PF_ABL_NOGDN");
            return e && atoi(e) != 0;
        }();
        static const bool noattn = [] {
            const char * e = si::env::str("PF_ABL_NOATTN");
            return e && atoi(e) != 0;
        }();
        // GDN sub-block ablations (timing only, wrong results by design).
        static const bool nogated = [] {
            const char * e = si::env::str("PF_ABL_NOGATED");
            return e && atoi(e) != 0;
        }();
        static const bool noconv = [] {
            const char * e = si::env::str("PF_ABL_NOCONV");
            return e && atoi(e) != 0;
        }();
                // DFlash draft: this layer is one of the drafter's target_layers, so save
        // its *input* hidden state into the interleaved feature buffer the draft
        // injects from.  It must come after the device handoff above (d_x belongs
        // to this layer's device) and before any kernel can overwrite d_x.
        static const bool df_nocap = si::env::flag("PF_DFLASH_NOCAP");
        if (dfl.dflash_on_ && dfl.d_df_feat && !df_nocap) {
            const int df_slot = df_tgt_slot(il);
            if (df_slot >= 0) {
                // slot stride is n_feat (the whole interleaved row), NOT n_embd:
                // with n_tgt_layer slots the latter makes every slot alias slot 0,
                // and the draft then reads one layer's hidden state five times.
                df_capture_launch(dev_queue(dev), d_x, dfl.d_df_feat + (size_t)df_slot * hp.n_embd, T, hp.n_embd,
                                  dfl.dfm_->hp.n_feat);
            }
        }
        const auto a_n = tnow();
        cur_be->rmsnorm(d_x, wf32(dev, L.attn_norm), d_xnorm, T, hp.n_embd, hp.rms_eps);
        g_lc.norm++;
        stamp(c_norm, a_n);
        if (L.recurrent) {
            gemv(); // wqkv + wgate
            gemv(); // ssm_beta + ssm_alpha (own call: F32, not oneDNN-convertible)
            const size_t conv_per = (size_t)(hp.conv_k - 1) * hp.qkv_dim();      // per slot
            const size_t gdn_per = (size_t)hp.dt_rank * hp.d_state * hp.d_state; // per slot
            const int gi = m.gdn_layer_index[il];
            // multi-device: each partition owns only its own GDN layers' state
            // (local index); the state never crosses the boundary, only d_x does
            const int gl = multi_dev ? layer_gdn_local_[(size_t)il] : gi;
            float * cs = d_conv_state + (size_t)gl * state_slots_ * conv_per; // [layer][slot][3][conv_dim]
            float * gs = d_gdn_state + (size_t)gl * state_slots_ * gdn_per;   // [layer][slot][rank][S][S]
            // prefix cache: per-layer slice of a checkpoint slot (see pc_snap)
            pc_snap snap{};
            if (d_pc_states && pc_enabled) {
                snap.base = d_pc_states;
                snap.stride = (int64_t)pc_state_floats;
                snap.layer_off = (int64_t)gi * ((int64_t)gdn_per + (int64_t)conv_per);
                snap.gdn_per = (int32_t)gdn_per;
                snap.conv_per = (int32_t)conv_per;
                // the pool's real extent, so the kernels can bound their stores
                snap.cap_floats = (int64_t)pc_max_states * (int64_t)pc_state_floats;
            }
            // MTP spec verify: redirect the per-token snapshots into this
            // partition's GDN-state history (device-local, dense layer layout)
            if (si::env::flag("PF_MTP_INFOCHK") && inf->pc_active) {
                static int cnt = 0;
                if (cnt++ < 4) {
                    si::logf("[mtp] infochk rf: mtp_dt=%d pc_active=%d dev=%d nhist=%zu hist=%p\n", inf->mtp_dt,
                            inf->pc_active, dev, mtp.d_mtp_hist_.size(), (void *)mtp.d_mtp_hist_[(size_t)dev]);
                }
            }
            if (inf->mtp_dt && (size_t)dev < mtp.d_mtp_hist_.size() && mtp.d_mtp_hist_[(size_t)dev] != nullptr) {
                // Same [slot][layer][gdn|conv] layout the prefix-cache checkpoints
                // use: conv_state_update writes at layer_off + gdn_per, so the
                // conv plane must exist per layer or it would land in the NEXT
                // layer's GDN snapshot and corrupt the rollback state.
                snap.base = mtp.d_mtp_hist_[(size_t)dev];
                snap.stride = (int64_t)n_gdn_dev_[(size_t)dev] * ((int64_t)gdn_per + (int64_t)conv_per);
                snap.layer_off = (int64_t)gl * ((int64_t)gdn_per + (int64_t)conv_per);
                snap.gdn_per = (int32_t)gdn_per;
                snap.conv_per = (int32_t)conv_per;
                snap.cap_floats = (int64_t)mtp.mtp_nsnap * snap.stride;
            }
            // the GDN recurrence is sequential over tokens.  In chunk-batched
            // prefill the whole batch is *materialized* (qkv), so one call per
            // kernel can cover all chunk rows: the conv reads cross-row taps
            // from qkv_raw, the state update runs once for the last row, and
            // the recurrence walks all tokens in one kernel.  This removes the
            // per-row dependency chain (48 launches -> 4).
            const int gdn_rows = (mode == 2) ? NCH : 1;
            const int gdn_nr = (mode == 2) ? kMaxT : nreal;
            // PF_GDN_FUSE: 1 = fused conv + per-row gdn, 2 = fully fused (one
            // gdn call over the whole batch; default).  The per-row mode-2 loop
            // (0) does not survive graph recording (repeated identical kernels
            // with USM args are not replayed per node), so it is diagnosed only.
            static const int fuse_gdn = [] {
                const char * e = si::env::str("PF_GDN_FUSE");
                const int v = e ? atoi(e) : 2;
                return v == 1 ? 1 : 2;
            }();
            // PF_GDN_HEAD (default off; =1 enables): one work-group per head
            // runs the scan with the token's q/k staged in SLM and folds the
            // gated norm and the conv-window update into the same launch.  It
            // is exact, but the per-head work-group uses only 32 of the 64 EUs
            // and loses ~0.3 ms/token on the decode; it wins ~10% on the
            // chunk-batched prefill's scan (PF_GDN_HEAD=1 is the A/B).
            static const int head_mode = [] {
                const char * e = si::env::str("PF_GDN_HEAD");
                return e ? atoi(e) : 0;
            }();
            static const int head_cols = [] {
                const char * e = si::env::str("PF_GDN_HEAD_COLS");
                return (e && atoi(e) == 4) ? 4 : 8;
            }();
            const bool gpu_layer = multi_dev ? (dev_kind_[(size_t)dev] == 0) : !cpu_mode;
            const int head_wg = (hp.d_state % head_cols == 0) ? (hp.d_state / head_cols) * 32 : 0;
            const bool use_head = gpu_layer && head_mode != 0 && !nogdn && head_wg > 0 && head_wg <= 1024 &&
                                  !(mode == 2 && fuse_gdn < 2);
            // PF_GDN_CONV_FAST (default on): the warp-per-group conv.  It is
            // exact (see gdn_conv_launch) and, for a single-token row, it folds
            // the conv-window shift into the same lane, so the separate
            // conv_state_update launch goes away.
            static const int conv_fast = [] {
                const char * e = si::env::str("PF_GDN_CONV_FAST");
                return e ? atoi(e) : 1;
            }();
            const bool fast_conv = gpu_layer && conv_fast != 0 && hp.conv_k == 4 && hp.d_state == 128;
            const bool fused_conv_state = fast_conv && mode != 2 && gdn_nr == 1;
            auto run_conv = [&](int cn, int cr, int c0, int ctpb, bool cross, bool upd) {
                if (fast_conv) {
                    gdn_conv_launch(dev_queue(dev), d_qkv, cs, wf32(dev, L.ssm_conv1d), d_conv_out, inf, hp.qkv_dim(),
                                    hp.conv_k, hp.d_state, hp.n_group, hp.rms_eps, cn, cr, c0, ctpb, cross, upd, snap);
                } else {
                    cur_be->conv_l2(d_qkv, cs, wf32(dev, L.ssm_conv1d), d_conv_out, inf, hp.qkv_dim(), hp.conv_k,
                                    hp.d_state, hp.n_group, hp.rms_eps, cn, cr, c0, ctpb, cross);
                }
            };
            const auto a_g = tnow();
            auto a_sub = tnow();
            if (use_head) {
                const float hscale = 1.0f / std::sqrt((float)hp.d_state);
                if (mode == 2) {
                    if (!noconv) {
                        run_conv(NCH, kMaxT, 0, kMaxT, /*cross_row=*/true, /*upd=*/false);
                        g_lc.gdn++;
                    }
                    stamp(prof_acc[11], a_sub);
                    a_sub = tnow();
                    gdn_head_launch(dev_queue(dev), d_qkv, cs, hp.conv_k, d_conv_out, d_alpha, wf32(dev, L.ssm_dt),
                                    wf32(dev, L.ssm_a), d_beta, gs, d_attn_pre, d_z, wf32(dev, L.ssm_norm),
                                    d_attn_merged, inf, hp.d_state, hp.n_group, hp.dt_rank, hp.qkv_dim(), hscale, 1,
                                    0, T, T, snap, /*fuse_state=*/!noconv, /*fuse_gated=*/!nogated, hp.rms_eps,
                                    /*last_row_only=*/true, head_cols);
                    g_lc.gdn++;
                    stamp(prof_acc[13], a_sub);
                } else {
                    if (!noconv) {
                        run_conv(nrows, gdn_nr, 0, -1, false, /*upd=*/false);
                        g_lc.gdn++;
                    }
                    stamp(prof_acc[11], a_sub);
                    a_sub = tnow();
                    gdn_head_launch(dev_queue(dev), d_qkv, cs, hp.conv_k, d_conv_out, d_alpha, wf32(dev, L.ssm_dt),
                                    wf32(dev, L.ssm_a), d_beta, gs, d_attn_pre, d_z, wf32(dev, L.ssm_norm),
                                    d_attn_merged, inf, hp.d_state, hp.n_group, hp.dt_rank, hp.qkv_dim(), hscale,
                                    nrows, 0, -1, -1, snap, /*fuse_state=*/!noconv, /*fuse_gated=*/!nogated,
                                    hp.rms_eps, /*last_row_only=*/false, head_cols);
                    g_lc.gdn++;
                    stamp(prof_acc[13], a_sub);
                }
            } else if (mode == 2 && fuse_gdn >= 1 && !nogdn) {
                if (!noconv) {
                    run_conv(NCH, kMaxT, 0, kMaxT, /*cross_row=*/true, /*upd=*/false);
                    g_lc.gdn++;
                }
                stamp(prof_acc[11], a_sub);
                a_sub = tnow();
                if (!noconv) {
                    cur_be->conv_state_update(d_qkv, cs, inf, hp.qkv_dim(), hp.conv_k, NCH, 0, kMaxT, kMaxT,
                                             /*last_row_only=*/true, snap);
                }
                stamp(prof_acc[12], a_sub);
                a_sub = tnow();
                static const bool tdbg = si::env::flag("PF_TIME");
                if (fuse_gdn >= 2) {
                    if (tdbg && !engine::g_capturing_) {
                        q.wait();
                    }
                    const auto t0 = tnow();
                    cur_be->gdn(d_conv_out, d_alpha, wf32(dev, L.ssm_dt), wf32(dev, L.ssm_a), d_beta, gs, d_attn_pre,
                               inf, hp.d_state, hp.n_group, hp.dt_rank, hp.qkv_dim(),
                               1.0f / std::sqrt((float)hp.d_state), state_slots_, 1, 0, T, T, snap);
                    if (tdbg && !engine::g_capturing_) {
                        q.wait();
                        si::logf("[t] layer %d gdn=%.2f ms\n", il, tms(t0, tnow()));
                    }
                } else {
                    for (int r0 = 0; r0 < NCH; r0++) {
                        cur_be->gdn(d_conv_out, d_alpha, wf32(dev, L.ssm_dt), wf32(dev, L.ssm_a), d_beta, gs,
                                   d_attn_pre, inf, hp.d_state, hp.n_group, hp.dt_rank, hp.qkv_dim(),
                                   1.0f / std::sqrt((float)hp.d_state), state_slots_, 1, r0, -1, -1, snap);
                    }
                }
                stamp(prof_acc[13], a_sub);
                a_sub = tnow();
            } else if (!nogdn) {
                static const bool dbg_g = si::env::flag("PF_GDN_DBG");
                for (int r0 = 0; r0 < gdn_rows; r0++) {
                    const int rr0 = (mode == 2) ? r0 : 0;
                    const int rn = (mode == 2) ? 1 : nrows;
                    if (dbg_g) {
                        si::logf(
                                "[gdn] mode=%d r0=%d rr0=%d rn=%d gdn_nr=%d info_n_rows=%d "
                                "active=%d tpb=%d\n",
                                mode, r0, rr0, rn, gdn_nr, inf->n_rows, inf->active[rr0], inf->tpb);
                    g_lc.gdn++;
                    }
                    a_sub = tnow();
                    if (!noconv) {
                        run_conv(rn, gdn_nr, rr0, -1, false, /*upd=*/fused_conv_state);
                    }
                    stamp(prof_acc[11], a_sub);
                    a_sub = tnow();
                    g_lc.gdn++;
                    if (!noconv && !fused_conv_state) {
                        cur_be->conv_state_update(d_qkv, cs, inf, hp.qkv_dim(), hp.conv_k, rn, rr0, -1, -1, false,
                                                 snap);
                    }
                    stamp(prof_acc[12], a_sub);
                    a_sub = tnow();
                    cur_be->gdn(d_conv_out, d_alpha, wf32(dev, L.ssm_dt), wf32(dev, L.ssm_a), d_beta, gs, d_attn_pre,
                               inf, hp.d_state, hp.n_group, hp.dt_rank, hp.qkv_dim(),
                               1.0f / std::sqrt((float)hp.d_state), state_slots_, rn, rr0, -1, -1, snap);
                    stamp(prof_acc[13], a_sub);
                }
                a_sub = tnow();
            }
            if (inf->mtp_dt && (size_t)dev < mtp.d_mtp_rin_.size() && mtp.d_mtp_rin_[(size_t)dev] != nullptr) {
                // MTP spec verify: keep this layer's per-token recurrence inputs
                // so the commit can replay the accepted tokens on the restored
                // state (the engine's per-token state snapshot is not reliable).
                const int nsv = std::min(T, mtp.mtp_nsnap);
                const int cvd = hp.qkv_dim();
                const int dtr = hp.dt_rank;
                const size_t st = (size_t)mtp.mtp_nsnap;
                float * rb = mtp.d_mtp_rin_[(size_t)dev] + (size_t)gl * st * (size_t)(cvd + 2 * dtr);
                float * qs = mtp.d_mtp_qsave_[(size_t)dev] + (size_t)gl * st * (size_t)cvd;
                cur_be->mtp_capture(d_qkv, qs, 1, nsv * cvd);
                cur_be->mtp_capture(d_conv_out, rb, 1, nsv * cvd);
                cur_be->mtp_capture(d_alpha, rb + st * (size_t)cvd, 1, nsv * dtr);
                cur_be->mtp_capture(d_beta, rb + st * (size_t)(cvd + dtr), 1, nsv * dtr);
            }
            // gated_norm has no state dependency on the row order, so all chunk
            // rows run in one dispatch (batched it is ~4x cheaper than NCH calls)
            g_lc.gdn++;
            if (!nogated && !use_head) {
                cur_be->gated_norm(d_attn_pre, d_z, wf32(dev, L.ssm_norm), d_attn_merged, inf, hp.dt_rank, hp.d_state,
                                  hp.rms_eps, mode == 2 ? NCH : nrows, gdn_nr, 0);
            }
            stamp(prof_acc[14], a_sub);
            a_sub = tnow();
            stamp(c_gdn, a_g);
            gemv();
            if (dbg_mid == 1) {
                break;
            }
        } else {
            gemv();
            // pool layer stride is in bytes (kv_layer_stride / kv_v_layer_stride, see kv_setup);
            // multi-device indexes the pool of the device that owns this layer
            // by its device-local attention-layer index
            void * kp;
            void * vp;
            const void * ksc0;
            const void * vsc0;
            if (multi_dev) {
                const int d = layer_dev_[il];
                const int la = layer_attn_local_[il];
                kp = (char *)dev_kpool_[(size_t)d] + (size_t)la * kv_layer_stride;
                vp = (char *)dev_vpool_[(size_t)d] + (size_t)la * kv_v_layer_stride;
                ksc0 = dev_kscales_[(size_t)d] ? (char *)dev_kscales_[(size_t)d] + (size_t)la * kv_scale_stride
                                               : nullptr;
                vsc0 = dev_vscales_[(size_t)d] ? (char *)dev_vscales_[(size_t)d] + (size_t)la * kv_v_scale_stride
                                               : nullptr;
            } else {
                kp = (char *)d_kpool + (size_t)attn_idx * kv_layer_stride;
                vp = (char *)d_vpool + (size_t)attn_idx * kv_v_layer_stride;
                ksc0 = d_kscales ? (char *)d_kscales + (size_t)attn_idx * kv_scale_stride : nullptr;
                vsc0 = d_vscales ? (char *)d_vscales + (size_t)attn_idx * kv_v_scale_stride : nullptr;
            }
            const auto a_a = tnow();
            // Attention split count for this forward.
            //  PF_ATTN_SPLIT=N           force N splits for prefill (1 = fused)
            //  PF_DEC_SPLIT=N            decode split count (default kMaxSplits)
            //  mode 2 direct (oneDNN)    splits ~= ceil(max n_kv / PF_ATTN_SPLIT_KEYS)
            //                            clamped to [1, n_splits]
            //  mode 2 recorded variants  split chosen at record time (hint)
            //  mode 1 (single-row)       n_splits
            static const int at_split = [] {
                const char * e = si::env::str("PF_ATTN_SPLIT");
                return e ? atoi(e) : 0;
            }();
            // per *device*: this is inside the per-layer loop, so a split across
            // cards with different attn tuning must see its own default
            const int at_split_keys = si::dev::profile_int(dev_queue(cur_dev), "PF_ATTN_SPLIT_KEYS",
                                                          si::dev::for_queue(dev_queue(cur_dev)).attn.split_keys);
            // PF_ATTN_FUSE=0: keep the separate attn_combine kernel even when
            // n_splits == 1 (A/B knob; fusion is the default)
            static const bool at_fuse = [] {
                const char * e = si::env::str("PF_ATTN_FUSE");
                return !(e && atoi(e) == 0);
            }();
            int nsp;
            float * part;
            if (mode == 0) {
                nsp = dec_splits;
                part = d_partials_dec;
                if (at_split > 0) {
                    nsp = std::min(std::max(at_split, 1), dec_splits);
                }
            } else if (mode == 2) {
                nsp = n_splits;
                if (at_split > 0) {
                    nsp = at_split;
                } else if (at_nsp_hint > 0) {
                    nsp = at_nsp_hint; // recorded variant
                } else {
                    int max_nkv = 0;
                    for (int r = 0; r < nrows; r++) {
                        max_nkv = std::max(max_nkv, inf->pos[r] + nreal);
                    }
                    nsp = (max_nkv + at_split_keys - 1) / at_split_keys;
                }
                nsp = std::min(std::max(nsp, 1), n_splits);
                part = d_partials;
            } else {
                nsp = at_split > 0 ? at_split : n_splits;
                nsp = std::min(std::max(nsp, 1), n_splits);
                part = d_partials;
            }
            if (noattn) {
                gemv();
                attn_idx++;
                if (dbg_mid == 1) {
                    break;
                }
                continue;
            }
            const void * ksc = ksc0;
            const void * vsc = vsc0;
            cur_be->qk_norm_rope(d_qbuf, d_kbuf, d_vbuf, L.q_norm ? wf32(dev, L.q_norm) : nullptr,
                                L.k_norm ? wf32(dev, L.k_norm) : nullptr, kp, vp, d_tables,
                                inf, hp.n_head, hp.n_head_kv, hp.head_dim, hp.n_rot, hp.rope_base,
                                rope_freqs_for(dev), d_rope_mscale_, hp.rms_eps, max_blocks, nrows, nreal, ksc, vsc,
                                L.q_bias ? wf32(dev, L.q_bias) : nullptr,
                                L.k_bias ? wf32(dev, L.k_bias) : nullptr,
                                L.v_bias ? wf32(dev, L.v_bias) : nullptr, hp.attn_gate ? 2 : 1);
            static const bool dbg_kv = si::env::flag("PF_DUMP_KV");
            if (dbg_kv && !engine::g_capturing_ && mode != 0) {
                dbg_dump_kv(dev_queue(cur_dev), d_kbuf, d_vbuf, mode, nrows, nreal, hp.n_head_kv, hp.head_dim, il);
            }
            const bool at_fused = (nsp == 1 && at_fuse);
            // hp.attn_gate is false for Qwen2/Qwen2-VL: their q projection has
            // no output gate, so the second half of the qbuf row is unwritten
            // and must not be multiplied in (a stale/zero gate would halve or
            // zero the attention output).
            const float * agate = hp.attn_gate ? d_qbuf : nullptr;
            cur_be->attn(d_qbuf, agate, kp, vp, part, d_tables, hp.n_head, hp.n_head_kv, hp.head_dim, nsp, inf,
                        hp.attn_scale, max_blocks, nrows, nreal, at_fused ? d_attn_out : nullptr, -1, ksc, vsc);
            // n_splits == 1 (batched prefill): the attention kernel writes the
            // gated output directly and the combine kernel is skipped
            if (!at_fused) {
                cur_be->attn_combine(part, agate, d_attn_out, inf, hp.n_head, hp.head_dim, nsp, nrows, nreal);
            }
            stamp(c_attn, a_a);
            gemv();
            attn_idx++;
            if (dbg_mid == 1) {
                break;
            }
        }
        const auto a_n2 = tnow();
        cur_be->rmsnorm(d_x, wf32(dev, L.post_attn_norm), d_xnorm, T, hp.n_embd, hp.rms_eps);
        stamp(c_norm, a_n2);
        // PF_MOE_REFDUMP: the embedding, before layer 0 touches anything.
        // rmsnorm hides the residual's *scale*, so this is the only place a
        // uniformly-too-small residual stream is visible.
        if (dbg_refdump && !engine::g_capturing_ && dbg_refdump_emb) {
            dbg_refdump_emb = false;
            auto fp0 = [&](const char * nm, const float * p, size_t n) {
                double sum = 0, sumsq = 0, mx = 0;
                for (size_t i = 0; i < n; i++) {
                    sum += p[i];
                    sumsq += (double)p[i] * p[i];
                    mx = std::max(mx, std::fabs((double)p[i]));
                }
                si::logf("[dump] %-20s sum=%.6f sumsq=%.6f max=%.6f\n", nm, sum, sumsq, mx);
            };
            // `rows` is the flat live-token count; in mode 2 `nrows` is the
            // chunk-row count and `T` is kMaxT, so either of those reads past
            // (or short of) the real data.
            std::vector<float> h((size_t)rows * hp.n_embd);
            dev_queue(dev).memcpy(h.data(), d_x, h.size() * sizeof(float)).wait();
            fp0("embd", h.data(), h.size());
        }
        // PF_MOE_REFDUMP: the same three fingerprints tests/common/cpu_ref.h
        // records (`attn_post_norm-0`, `ffn_out-0`, `l_out-0`), so the engine and
        // the CPU reference can be diffed textually and the divergence localised
        // to "attention/GDN output" vs "FFN output" rather than to a layer index.
        if (dbg_refdump && il == 0 && !engine::g_capturing_) {
            auto fp = [&](const char * nm, const float * p, size_t n) {
                double sum = 0, sumsq = 0, mx = 0;
                for (size_t i = 0; i < n; i++) {
                    sum += p[i];
                    sumsq += (double)p[i] * p[i];
                    mx = std::max(mx, std::fabs((double)p[i]));
                }
                si::logf("[dump] %-20s sum=%.6f sumsq=%.6f max=%.6f\n", nm, sum, sumsq, mx);
            };
            std::vector<float> h((size_t)rows * hp.n_embd);
            dev_queue(dev).memcpy(h.data(), d_xnorm, h.size() * sizeof(float)).wait();
            fp("attn_post_norm-0", h.data(), h.size());
            // d_x here is the residual after attention (the norm has not
            // touched it yet): RMSNorm is scale-invariant, so a per-token
            // scale error in the attention contribution survives every folded
            // fingerprint above and only shows up here.
            {
                std::vector<float> ar(h.size());
                dev_queue(dev).memcpy(ar.data(), d_x, ar.size() * sizeof(float)).wait();
                fp("attn_residual-0", ar.data(), ar.size());
                for (int t : {0, (int) rows - 1}) {
                    char n2[40];
                    snprintf(n2, sizeof(n2), "attn_residual-0/t%d", t);
                    fp(n2, ar.data() + (size_t) t * hp.n_embd, hp.n_embd);
                }
            }
            {
                char nm[40];
                snprintf(nm, sizeof(nm), "attn_post_norm-0/t%zu", (size_t)rows - 1);
                fp(nm, h.data() + (size_t)(rows - 1) * hp.n_embd, hp.n_embd);
            }
            // the GDN chain behind that residual (layer 0 is recurrent), against
            // cpu_ref's final_output_pre-0 / final_output-0 / z-0: rmsnorm hides
            // the residual's scale, so these are what localise a wrong magnitude
            const size_t RD = (size_t)rows * hp.d_inner;
            std::vector<float> hg(RD);
            dev_queue(dev).memcpy(hg.data(), d_attn_pre, RD * sizeof(float)).wait();
            fp("final_output_pre-0", hg.data(), RD);
            dev_queue(dev).memcpy(hg.data(), d_attn_merged, RD * sizeof(float)).wait();
            fp("final_output-0", hg.data(), RD);
            dev_queue(dev).memcpy(hg.data(), d_z, RD * sizeof(float)).wait();
            fp("z-0", hg.data(), RD);
            {
                const size_t RQ = (size_t)rows * hp.qkv_dim();
                std::vector<float> hq(RQ);
                dev_queue(dev).memcpy(hq.data(), d_qkv, RQ * sizeof(float)).wait();
                fp("linear_attn_qkv_mixed-0", hq.data(), RQ);
                dev_queue(dev).memcpy(hq.data(), d_conv_out, RQ * sizeof(float)).wait();
                fp("conv_l2-0", hq.data(), RQ);
            }
        }
        if (dbg_mid == 2) {
            break;
        }
        gemv();
        if (dbg_mid == 3) {
            break;
        }
        if (L.moe.ok()) {
            // routed experts (call 3), shared expert gate/up + down (4, 5) and
            // the gated epilogue (6) - all consumed by the calls the plan
            // recorded for this layer, in the order it recorded them
            gemv(); // moe_routed
            gemv(); // shared expert gate/up
            gemv(); // shared expert down
            gemv(); // moe_epilogue
        } else {
            gemv();
        }
        if (dbg_refdump && il == 0 && !engine::g_capturing_) {
            auto fp = [&](const char * nm, const float * p, size_t n) {
                double sum = 0, sumsq = 0, mx = 0;
                for (size_t i = 0; i < n; i++) {
                    sum += p[i];
                    sumsq += (double)p[i] * p[i];
                    mx = std::max(mx, std::fabs((double)p[i]));
                }
                si::logf("[dump] %-20s sum=%.6f sumsq=%.6f max=%.6f\n", nm, sum, sumsq, mx);
            };
            const size_t R = (size_t)rows * hp.n_embd;
            std::vector<float> h(R), fo(R);
            dev_queue(dev).memcpy(h.data(), d_x, R * sizeof(float)).wait();
            fp("l_out-0", h.data(), R);
            if (L.moe.ok()) {
                // d_x *after* the reduce is the routed contribution (the
                // reduce accumulates into the residual), so this is what has to
                // match cpu_ref's moe_routed-0 - not d_moe_acc, which is the
                // per-expert partial and only holds rows*top_k pairs.
                {
                    std::vector<float> rx(R);
                    dev_queue(dev).memcpy(rx.data(), d_x, R * sizeof(float)).wait();
                    fp("post_routed-0", rx.data(), R);
                    for (int t : {0, (int) rows - 1}) {
                        char n2[40];
                        snprintf(n2, sizeof(n2), "post_routed-0/t%d", t);
                        fp(n2, rx.data() + (size_t) t * hp.n_embd, hp.n_embd);
                    }
                }
                dev_queue(dev).memcpy(fo.data(), d_moe_acc, R * sizeof(float)).wait();
                fp("acc_packed-0", fo.data(), R);
                for (int t : {0, (int)rows - 1}) {
                    if (t < 0 || t >= (int) rows) {
                        continue;
                    }
                    char nm[40];
                    snprintf(nm, sizeof(nm), "moe_routed-0/t%d", t);
                    fp(nm, fo.data() + (size_t) t * hp.n_embd, hp.n_embd);
                }
                {
                    // CSR total: sum(off[e+1]-off[e]) must be rows*top_k, and
                    // n_active*top_k must be the pair budget the expert kernels
                    // launch with.  A stale ids buffer inflates both and shows up
                    // as a position-dependent over-count in the routed output.
                    std::vector<int32_t> off((size_t)hp.n_expert + 1), na(2);
                    dev_queue(dev).memcpy(off.data(), d_moe_off, off.size() * 4).wait();
                    dev_queue(dev).memcpy(na.data(), d_moe_nact, 2 * 4).wait();
                    int64_t tot = 0;
                    for (int e = 0; e < hp.n_expert; e++) {
                        tot += (int64_t) off[(size_t) e + 1] - off[(size_t) e];
                    }
                    si::logf("[dump] csr off[0]=%d off[n]=%d total=%lld (want %lld) n_active=%d\n", off[0],
                            off[hp.n_expert], (long long) tot, (long long) rows * hp.n_expert_used, na[0]);
                }
                dev_queue(dev).memcpy(fo.data(), d_moe_shout, R * sizeof(float)).wait();
                fp("moe_sh-0", fo.data(), R);
                {
                    std::vector<float> g1((size_t) rows);
                    dev_queue(dev).memcpy(g1.data(), d_moe_sg, g1.size() * 4).wait();
                    si::logf("[dump] moe_gate-0/t0=%.8f  tL=%.8f\n", g1[0], g1[rows - 1]);
                }
                {
                    std::vector<int32_t> ii((size_t)rows * hp.n_expert_used);
                    dev_queue(dev).memcpy(ii.data(), d_moe_ids, ii.size() * 4).wait();
                    si::logf("[dump] moe_ids-0   ");
                    for (int j = 0; j < hp.n_expert_used; j++) {
                        si::logf(" %d", ii[(size_t)(rows - 1) * hp.n_expert_used + j]);
                    }
                    si::logf("\n");
                }
                {
                    // silu(gate)*up for the top-ranked expert of two tokens: the
                    // bisection point between the expert gate/up half and the
                    // down half of the routed contribution
                    std::vector<float> hh((size_t)hp.n_ff_exp);
                    dev_queue(dev).memcpy(hh.data(), d_moe_h, hh.size() * 4).wait();
                    fp("moe_h0-0", hh.data(), hp.n_ff_exp);
                    dev_queue(dev).memcpy(hh.data(), d_moe_h + (size_t)(rows - 1) * hp.n_expert_used * hp.n_ff_exp,
                                           hh.size() * 4).wait();
                    fp("moe_hL-0", hh.data(), hp.n_ff_exp);
                    std::vector<float> yy((size_t)hp.n_embd);
                    for (int t : {0, (int) rows - 1}) {
                        for (int j = 0; j < hp.n_expert_used; j++) {
                            dev_queue(dev).memcpy(yy.data(),
                                                   d_moe_acc + ((size_t) t * hp.n_expert_used + j) * hp.n_embd,
                                                   yy.size() * 4).wait();
                            char n2[40];
                            snprintf(n2, sizeof(n2), "acc t%d j%d", t, j);
                            fp(n2, yy.data(), hp.n_embd);
                        }
                    }
                }
                {
                    std::vector<float> ww((size_t)rows * hp.n_expert_used);
                    dev_queue(dev).memcpy(ww.data(), d_moe_wts, ww.size() * sizeof(float)).wait();
                    // the last token's row only: the weights are per token and the
                    // reference snapshotted them per token too
                    fp("moe_wts-0", ww.data() + (size_t)(rows - 1) * hp.n_expert_used, hp.n_expert_used);
                }
            }
        }
        // PF_DUMP_LAYERS: per-layer hidden-state fingerprint, to check that the
        // u4 and int8 paths diverge smoothly across layers (amplification)
        // rather than jumping at one layer (a wiring bug).
        if (dbg_dump) {
            if (il == 0) {
                dbg_call_no++;
                si::logf("[dump] call=%d extents mode=%d rows=%d nrows=%d nreal=%d NCH=%d\n", dbg_call_no, mode,
                        rows, nrows, nreal, NCH);
            }
            dbg_dump_fp(dev_queue(cur_dev), d_x, hp.n_embd, "layer", il, cur_dev);
            // also fingerprint the *last real* token slot: mode 2 lays a chunk
            // out as [NCH][kMaxT][n_embd] with only inf->n_real_row[r] slots
            // live, mode 0/1 keep their tokens in row 0 - the token a following
            // decode continues from must be fingerprinted on both sides
            const int last_slot = (mode == 2) ? (NCH - 1) * kMaxT + (int)inf->n_real_row[NCH - 1] - 1
                                              : nreal - 1;
            if (last_slot > 0) {
                dbg_dump_fp(dev_queue(cur_dev), d_x + (size_t)last_slot * hp.n_embd, hp.n_embd, "layerlast", il,
                            cur_dev);
            }
            if (const char * rp = si::env::str("PF_DUMP_RAW")) {
                dbg_dump_raw(dev_queue(cur_dev), d_x, hp.n_embd, rp, dbg_call_no, il, 0);
                if (last_slot > 0) {
                    dbg_dump_raw(dev_queue(cur_dev), d_x + (size_t)last_slot * hp.n_embd, hp.n_embd, rp, dbg_call_no, il,
                                 1);
                    // How MANY tokens diverge, not just whether one does.  `w1` is
                    // the last real token and it was the only one of the two
                    // fingerprinted rows that ever differed, which leaves three
                    // readings open - that single token, its whole chunk, or every
                    // chunk's last row - and they imply different mechanisms.  The
                    // offsets walk backwards from `last_slot` by tokens (1, 2) and
                    // by chunk rows (1, 2, 8, 16), so one run separates them.
                    static const int kBack[] = {1, 2, kMaxT, 2 * kMaxT, 8 * kMaxT, 16 * kMaxT};
                    for (int bi = 0; bi < 6; bi++) {
                        const int off = kBack[bi];
                        if (last_slot < off) {
                            break;
                        }
                        dbg_dump_raw(dev_queue(cur_dev), d_x + (size_t)(last_slot - off) * hp.n_embd, hp.n_embd, rp,
                                     dbg_call_no, il, 2 + bi);
                    }
                }
            }
            if (const char * fp = si::env::str("PF_DUMP_FFN")) {
                if (d_ffn) {
                    const char * se = si::env::str("PF_DUMP_FFN_SLOT");
                    const int slot = se ? atoi(se) : last_slot;
                    std::vector<float> hf((size_t)2 * hp.n_ff);
                    if (dev_read_back(dev_queue(cur_dev), hf.data(),
                                      d_ffn + (size_t)slot * ffn_stride, hf.size() * 4, "PF_DUMP_FFN")) {
                        char fpath[512];
                        snprintf(fpath, sizeof(fpath), "%s.il%02d.bin", fp, il);
                        if (FILE * ff = fopen(fpath, "wb")) {
                            fwrite(hf.data(), 4, hf.size(), ff);
                            fclose(ff);
                        }
                    }
                }
            }
        }
        // Research hook (see research/): in-memory twin of PF_DUMP_FFN, backing
        // syi_model_capture_ffn.  Not gated on PF_DUMP_LAYERS: the C API needs
        // it with no env var set.  The research caller pre-sizes ffn_cap_out
        // for its layers and pins ffn_cap_layer (>=0 one layer, <0 all layers,
        // row-major by layer).
        if (ffn_cap_out && d_ffn && (ffn_cap_layer < 0 || ffn_cap_layer == il)) {
            if (dev_read_back(dev_queue(cur_dev), ffn_cap_out + (size_t)(ffn_cap_layer < 0 ? il : 0) * 2 * hp.n_ff,
                              d_ffn + (size_t)ffn_cap_slot * ffn_stride, (size_t)2 * hp.n_ff * 4, "FFN capture")) {
                // filled
            }
        }
        if (il == stop_layer) {
            break;
        }
    }
    // Production path consumes exactly its phase's calls (4 per layer: the
    // head runs separately off the cursor).  Diagnostic truncations
    // (STOP_AFTER_LAYER / PF_DBG_MID) exit early by construction and skip this.
    if (have_c0 && stop_layer < 0 && dbg_mid == 0) {
        const size_t ci_end =
            (size_t)plan.layer_c0[phased ? (head_only ? (size_t)hp.n_layer : (size_t)il_end) : (size_t)hp.n_layer];
        if (ci != ci_end) {
            throw std::runtime_error("record_forward: call cursor ends at " + std::to_string(ci) + ", phase needs " +
                                     std::to_string(ci_end));
        }
    }

    const auto a_out = tnow();
    // The last partition wrote d_x on its own queue: wait for it before the
    // primary device reads the hidden state for the output norm / LM head.
    // Without this the head races the last device (the earlier pipeline only
    // synchronized when the device changed, i.e. never after the final range).
    if (!phased && multi_dev) {
        // move the final hidden state back to the primary device for the head
        handoff_x(prev_dev, 0, (size_t)nrows * (size_t)nreal);
        bind_acts(0);
        // the head is pinned to backend 0, and gemv_at reads dnnl_for(cur_dev),
        // so reset it here: after the loop cur_dev is the *last layer's* device,
        // whose oneDNN table has no entry for the primary's head weight and
        // would silently drop the head to the fp32 dequant GEMV.
        cur_dev = 0;
    }
    if (phased && !ph->head) {
        return; // this phase ends before the output norm / head
    }
    // global tensors (output norm, LM head) live on the primary device
    cur_be = &backend();
    cur_be->rmsnorm(d_x, out_norm, d_xnorm, T, hp.n_embd, hp.rms_eps);
    if (mtp.mtp_on && mtp.d_mtp_main_h) {
        // the MTP head applies its own hnorm to the *pre*-output-norm trunk
        // hidden (llama.cpp: t_h_pre_norm), so capture d_x here, on the device
        // and in order, before any other kernel can reuse the scratch.
        cur_be->mtp_capture(d_x, mtp.d_mtp_main_h, T, hp.n_embd);
    }
    if (mode != 0) {
        cur_be->copy_row(d_xnorm, d_last_hidden, inf, hp.n_embd, -1);
    }
    stamp(c_norm, a_out);
    if (plan.has_head) {
        const auto a = tnow();
        gemv_at(plan.calls.size() - 1); // head is the last call group
        if (prof) {
            dev_queue(0).wait(); // the head is pinned to the primary device
            c_head += tms(a, tnow());
        }
    }
    g_lc.flush(mode);
    if (prof || hostprof) {
        const double c_host = tms(pt0, tnow());
        if (prof && !engine::g_capturing_) {
            dev_queue(0).wait();
        }
        const double c_total = tms(pt0, tnow());
        prof_acc[0] += c_embed;
        prof_acc[2] += c_gemv + c_head;
        const double c_base = prof ? c_total : c_host;
        prof_acc[3] += c_base - c_embed - c_gemv - c_head - c_attn - c_gdn - c_norm;
        prof_acc[4] += c_base;
        prof_acc[6] += c_attn;
        prof_acc[7] += c_gdn;
        if (prof) {
            prof_acc[9] += 0;
        }
        prof_acc[8] += c_norm;
        prof_calls++;
        const long every = (mode == 2) ? 1 : 8;
        if ((prof_calls % every) == 0) {
            printf("[prof%s] %s: gemv=%.2f xq=%.2f head=%.2f attn=%.2f gdn=%.2f norm=%.2f "
                   "other=%.2f total=%.2f ms (embed=%.2f)\n",
                   hostprof && !prof ? "HOST " : "", mode == 2 ? "batch" : "chunk", prof_acc[2] / every, prof_acc[5] / every, c_head, prof_acc[6] / every,
                   prof_acc[7] / every, prof_acc[8] / every, prof_acc[3] / every, prof_acc[4] / every,
                   prof_acc[0] / every);
            printf("      gemv split: w8=%.2f fp32/side=%.2f (incl. per-group sync)\n", c_g8, c_gf);
            printf("      handoff: %.2f ms  (multi-device xfer + wait; blocks the host)\n", prof_acc[9] / every);
            printf("      gdn split: conv_l2=%.2f conv_state=%.2f gdn=%.2f gated=%.2f\n", prof_acc[11] / every,
                   prof_acc[12] / every, prof_acc[13] / every, prof_acc[14] / every);
            for (double & v : prof_acc) {
                v = 0;
            }
            c_g8 = c_gf = 0;
            prof_calls = 0;
            // PF_PROF_ALL: dump every call group (ms/step = ms/call * calls/step)
            static const bool prof_all = si::env::flag("PF_PROF_ALL");
            int idx[256];
            for (int i = 0; i < 256; i++) {
                idx[i] = i;
            }
            std::sort(idx, idx + 256, [](int a, int b) { return prof_ci_t[a] > prof_ci_t[b]; });
            const int top = prof_all ? 256 : 8;
            double gemv_sum = 0;
            for (int k = 0; k < top; k++) {
                const int i = idx[k];
                if (prof_ci_t[i] <= 0 || prof_ci_n[i] == 0) {
                    continue;
                }
                const seg_plan::xq_t & xq = plan.calls[i].xq;
                const gemv_seg & s0 = plan.segs[plan.groups[plan.calls[i].group_begin].off];
                const double per_step = prof_ci_t[i] / (double)every;
                gemv_sum += per_step;
                printf("   ci=%3d %7.3f ms/call  %5.1f calls/step  %6.2f ms/step  K=%-6d N=%-6d type=%-7s nr=%d xq=%d\n", i,
                       prof_ci_t[i] / prof_ci_n[i], (double)prof_ci_n[i] / (double)every, per_step, xq.K,
                       s0.w8.ok() ? s0.w8.N : s0.n_rows, ggml_type_name(s0.w8.ok() ? s0.w8.type : s0.type), s0.n_rows,
                       xq.x ? 1 : 0);
                prof_ci_t[i] = 0;
                prof_ci_n[i] = 0;
            }
            if (prof_all) {
                printf("   [sum of call groups = %.2f ms/step]\n", gemv_sum);
            }
        }
    }
}
void engine::build_plans() {
    const bool w8_skip_raw = multi_dev && md_int8;
    // CPU backend: build the same segment plans the GPU records, but keep them
    // host-side and replay them directly (no SYCL command graph can be encoded
    // by the host kernels).
    if (!w8_skip_raw) {
    plan_pf_ = build_plan(kMaxT, 8, false);
    plan_pf_.finalize();
    if (plan_pf_.segs.size() > 4096) {
        throw std::runtime_error("segment buffer too small");
    }
    q.memcpy(d_segs_pf, plan_pf_.segs.data(), plan_pf_.segs.size() * sizeof(gemv_seg)).wait();
    }
    // per-token-count prefill plans: the fp32 plan is sliced by kPfSlice, so T
    // rows are T/8 slices.  A prompt shorter than the chunk only pays for its
    // rounded-up token count instead of a full kMaxT chunk.
    for (int i = 0; !w8_skip_raw && i < kPfSlots; i++) {
        const int T = (i + 1) * kPfSlice;
        plan_pf_slot[i] = build_plan(T, kPfSlice, false);
        plan_pf_slot[i].finalize();
        if (plan_pf_slot[i].segs.size() > 2048) {
            throw std::runtime_error("segment buffer too small");
        }
        d_segs_pf_slot[i] = alloc_elems<gemv_seg>(plan_pf_slot[i].segs.size());
        q.memcpy(d_segs_pf_slot[i], plan_pf_slot[i].segs.data(), plan_pf_slot[i].segs.size() * sizeof(gemv_seg))
            .wait();
        plan_pf_nh_slot[i] = build_plan(T, kPfSlice, false, false, false);
        plan_pf_nh_slot[i].finalize();
        d_segs_pf_nh_slot[i] = alloc_elems<gemv_seg>(plan_pf_nh_slot[i].segs.size());
        q.memcpy(d_segs_pf_nh_slot[i], plan_pf_nh_slot[i].segs.data(),
                 plan_pf_nh_slot[i].segs.size() * sizeof(gemv_seg))
            .wait();
    }
    if (pf8 || multi_dev) {
        // multi-device has no recorded graphs and always replays these plans
        // directly, so build them even without oneDNN (the w8 copies may be
        // absent, in which case the fp32 GEMV path handles each segment)
        if (pf8 || multi_dev) {
            plan_pf8_ = build_plan(kMaxT, kMaxT, false, true, true);
            plan_pf8_.finalize();
            q.memcpy(d_segs_pf8, plan_pf8_.segs.data(), plan_pf8_.segs.size() * sizeof(gemv_seg)).wait();
            plan_pf8_nh_ = build_plan(kMaxT, kMaxT, false, true, false);
            plan_pf8_nh_.finalize();
            if (plan_pf8_nh_.segs.size() > 4096) {
                throw std::runtime_error("segment buffer too small");
            }
            d_segs_pf8_nh = alloc_elems<gemv_seg>(plan_pf8_nh_.segs.size());
            q.memcpy(d_segs_pf8_nh, plan_pf8_nh_.segs.data(), plan_pf8_nh_.segs.size() * sizeof(gemv_seg)).wait();
        }
        if (multi_dev) {
            // chunk-batched (mode 2) prefill: same plan shape as plan_pf8_ (one
            // row per kMaxT-token chunk), replayed directly with `rows` = total
            // tokens so all of one prompt's chunks run GEMMs segment-major /
            // weights L2-hot in a single forward.  d_segs_pfb holds per-chunk-row
            // row-offset copies like the single-device graph path.
            plan_pfb_ = build_plan(kMaxT, kMaxT, false, true, true);
            plan_pfb_.finalize();
            const size_t nseg = plan_pfb_.segs.size();
            if (nseg > 4096) {
                throw std::runtime_error("segment buffer too small");
            }
            d_segs_pfb = alloc_elems<gemv_seg>((size_t)kMaxB * nseg);
            std::vector<gemv_seg> h((size_t)kMaxB * nseg);
            for (int r = 0; r < kMaxB; r++) {
                for (size_t i = 0; i < nseg; i++) {
                    h[(size_t)r * nseg + i] = row_offset_seg(plan_pfb_.segs[i], r, kMaxT);
                }
            }
            q.memcpy(d_segs_pfb, h.data(), h.size() * sizeof(gemv_seg)).wait();
        }
        if (pf8_dec || (multi_dev && (md_int8 || md_xmx))) {
            // single-token decode on int8: GPU segments dp4a_gemv (per-device
            // w8), CPU segments i8_gemv - same plan shape both partitions
            plan_dec8_ = build_plan(1, 1, true, true, true);
            plan_dec8_.finalize();
            if (plan_dec8_.segs.size() > 1024) {
                throw std::runtime_error("segment buffer too small");
            }
            d_segs_dec8 = alloc_elems<gemv_seg>(plan_dec8_.segs.size());
            q.memcpy(d_segs_dec8, plan_dec8_.segs.data(), plan_dec8_.segs.size() * sizeof(gemv_seg)).wait();
        }
    }
    for (auto & b : buckets_) {
        b.plan = build_plan(b.tb, b.tb, true, multi_dev || md_int8);
        b.plan.finalize();
        if (b.plan.segs.size() > 1024) {
            throw std::runtime_error("segment buffer too small");
        }
        // sized from the plan, not a fixed 1024: there is a bucket per row
        // count now, and 32 x 1024 gemv_segs would be ~6 MB of device memory
        // for nothing.
        b.d_segs = alloc_elems<gemv_seg>(b.plan.segs.size());
        q.memcpy(b.d_segs, b.plan.segs.data(), b.plan.segs.size() * sizeof(gemv_seg)).wait();
    }
    // leave the members on the primary device for any runtime use
    if (multi_dev) {
        bind_acts(0);
    }
    if (mtp.mtp_on || dfl.dflash_on_) {
        // Verify plan: the main model over n = k+1 tokens (mode 2, one chunk row)
        // with the LM head batched over every row, so d_logits gets the
        // per-draft-position distributions the acceptance compares.  Shared by
        // the MTP and DFlash drafters.
        mtp.plan_vf_ = build_plan(kMaxT, kMaxT, /*head_batched=*/true, /*use_w8=*/true, /*with_head=*/true);
        mtp.plan_vf_.finalize();
        if (mtp.plan_vf_.segs.size() > 4096) {
            throw std::runtime_error("segment buffer too small (verify plan)");
        }
        mtp.d_segs_vf = alloc_elems<gemv_seg>(mtp.plan_vf_.segs.size());
        q.memcpy(mtp.d_segs_vf, mtp.plan_vf_.segs.data(), mtp.plan_vf_.segs.size() * sizeof(gemv_seg)).wait();
        bind_acts(0);
        if (mtp.mtp_on) {
            build_mtp_plan();
        }
    }
}

void engine::warm_bank_path() {
    const auto t0 = std::chrono::steady_clock::now();
    // ---- one ungraphed decode forward, to JIT the bank's kernels ----
    bind_acts(0);
    bind_moe_acts(0);
    d_info->pc_active = 0;
    d_info->n_rows = 1;
    d_info->tpb = 1;
    d_info->n_real = 1;
    d_info->mrope_on = 0;
    d_info->img_embd = nullptr;
    for (int r = 0; r < kMaxB; r++) {
        d_info->pos[r] = 0;
        d_info->slot[r] = r % kMaxB;
        d_info->active[r] = (r == 0) ? 1 : 0;
        d_info->tokens[r] = 0;
        d_info->n_real_row[r] = 1;
    }
    if (!plan_dec8_.segs.empty() && d_segs_dec8) {
        record_forward(0, plan_dec8_, d_segs_dec8, 1);
        sync_all();
    }
    // The warm pass advanced slot 0's recurrent state (and wrote KV block 0); a
    // real request starts from zero, exactly like the recorded graphs assume.
    zero_slot(0);

    // ---- the u4 prefill primitives' first execute (oneDNN JITs on it) ----
    // One warm per device that owns a banked layer: each partition has its own
    // dnnl_gemm and its own primitive cache.
    for (size_t d = 0; d < dnnl_dev_.size(); d++) {
        dnnl_gemm * D = dnnl_dev_[d].get();
        if (!D || d >= dev_kind_.size() || dev_kind_[d] != 0) {
            continue;
        }
        int banked = -1;
        for (int il = 0; il < m.hp.n_layer; il++) {
            if (layer_dev_[(size_t)il] == (int)d && moe_u4_bank_[(size_t)il]) {
                banked = il;
                break;
            }
        }
        if (banked < 0 || d >= moe_as_.size()) {
            continue;
        }
        sycl::queue & qd = dev_queue((int)d);
        const moe_t & M = m.layers[(size_t)banked].moe;
        const auto & A = moe_as_[d];
        const int K = m.hp.n_embd, N = m.hp.n_ff_exp;
        const uint8_t * bg = (const uint8_t *)wptr((int)d, M.gate_exps.data);
        const uint8_t * bu = (const uint8_t *)wptr((int)d, M.up_exps.data);
        qd.memset(A.gather, 0, (size_t)64 * K * sizeof(float));
        for (int Mt : {32, 64}) {
            act_view v = D->quantize(A.gather, nullptr, K, K, Mt, K, /*do_split=*/false);
            if (!v.valid() || !D->gemm_w4(v, bg, nullptr, 1.0f, Mt, K, A.gu, N) ||
                !D->gemm_w4(v, bu, nullptr, 1.0f, Mt, K, A.gu + (size_t)Mt * N, N)) {
                si::logf("[moe] u4 bank warmup: prefill prim M=%d failed (dev %zu)\n", Mt, d);
            }
        }
        qd.wait();
    }
    si::logf("[moe] u4 bank warmup: %.2f s\n",
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

void engine::build_md_dec_graphs() {
    static const bool nog = si::env::flag("PF_NOGRAPH");
    if (!multi_dev || !(md_int8 || md_xmx) || !d_segs_dec8 || m.hp.n_layer <= 0 || nog) {
        return; // PF_NOGRAPH=1 keeps the direct replay (diagnostics/PF_PROF)
    }
    // A banked layer's decode gate/up is `moe_u4_gemv_launch`: one kernel per
    // projection that addresses the expert from its router id *inside* the
    // kernel.  Nothing is read on the host, so the decode records like any
    // other MoE layer.  (The PRE-FILL still uses the per-expert oneDNN GEMM,
    // which cannot be captured; that path is the direct replay.)
    // Split the layer loop into contiguous device runs.  The embedding always
    // runs on the primary device and the output norm + head after the loop do
    // too, so the first phase carries the embedding and the last one the head.
    std::vector<md_phase> phs = split_md_phases();

    // a CPU partition runs host code, not kernels on a queue, so it cannot be
    // recorded; fall back to the direct replay for any mixed map
    for (const md_phase & ph : phs) {
        if (ph.dev < 0 || (size_t)ph.dev >= dev_kind_.size() || dev_kind_[(size_t)ph.dev] != 0) {
            si::logf("[md] decode command graphs: skipped (device %d is not a GPU partition)\n", ph.dev);
            return;
        }
    }

    // PF_MD_GRAPH_DEV: which devices get a recorded graph (default: all GPU
    // partitions).  Diagnostic/A-B knob while bringing the multi-device graphs
    // up - a phase without a graph falls back to the direct replay.
    static const int graph_dev = [] {
        const char * e = si::env::str("PF_MD_GRAPH_DEV");
        return e ? atoi(e) : -1; // -1 = every phase
    }();
    capture_guard cg;
    md_dec_.clear();
    md_dec_.reserve(phs.size());
    for (const md_phase & ph : phs) {
        md_cmd_graph mg;
        mg.ph = ph;
        if (graph_dev < 0 || ph.dev == graph_dev) {
            sycl::queue & qd = dev_queue(ph.dev);
            mg.g = std::make_unique<sx::command_graph<sx::graph_state::modifiable>>(qd.get_context(), qd.get_device());
            mg.g->begin_recording(qd);
            record_forward(0, plan_dec8_, d_segs_dec8, 1, nullptr, 0, &ph);
            mg.g->end_recording();
            mg.e = std::make_unique<sx::command_graph<sx::graph_state::executable>>(mg.g->finalize());
        }
        md_dec_.push_back(std::move(mg));
    }
    md_dec_ok = true;
    // leave the members on the primary device for any runtime use
    bind_acts(0);
    si::logf("[md] decode command graphs: %zu phase(s) over %zu backend(s)\n", md_dec_.size(), backends_.size());
}

void engine::replay_md_dec_graphs() {
    for (size_t i = 0; i < md_dec_.size(); i++) {
        const md_phase & ph = md_dec_[i].ph;
        if (md_dec_[i].e) {
            dev_queue(ph.dev).ext_oneapi_graph(*md_dec_[i].e);
        } else {
            // no graph for this phase: replay it directly on its own queue
            record_forward(0, plan_dec8_, d_segs_dec8, 1, nullptr, 0, &ph);
        }
        if (i + 1 < md_dec_.size() && md_dec_[i + 1].ph.dev != ph.dev) {
            // hand the activation to the next phase's device; handoff_x waits on
            // the producing queue and stages through host memory (no P2P)
            handoff_x(ph.dev, md_dec_[i + 1].ph.dev, 1);
        }
    }
    // the head phase wrote d_logits on the primary device; rebind the members so
    // fetch_logits()/run_head() read the right buffers
    bind_acts(0);
}

// ---------------------------------------------------------------------------
// The MTP verify pass, recorded the same way as the decode.
//
// The verify is a mode-2 batch over mtp.mtp_k+1 rows: a *fixed* shape, executed
// every cycle with the same plan, the same segment count and the same buffers,
// so it is the ideal command-graph payload - everything that varies per cycle
// (token ids, positions, slots, n_real, the KV page table) is read from
// host/device USM inside the kernels, which is exactly the invariant the
// graphs already rely on.  The measured prize is the ~810 per-cycle SYCL
// submissions of the direct replay (PF_MTP_SUBMIT: 82 ms of host submit for a
// 86 ms pass).
//
// Two things can make a pass unrecordable, and both are checked rather than
// assumed:
//   * oneDNN cannot be recorded.  The verify's GEMMs all take the native
//     (nat_gemm) SYCL path, but a shape nat cannot serve falls back to oneDNN
//     inside dnnl_gemm::gemm, which throws while a capture is in progress
//     (oneDNN would otherwise execute against a recording queue).
//   * attn_xmx_launch is a host-side oneDNN path chosen by the key count, so a
//     verify recorded at a short context would keep the classic kernel after
//     the context outgrows xmx_min_keys.  That is correct but slow, so the
//     graphs are simply dropped once the context crosses the threshold and the
//     direct replay (which re-decides per call) takes over.
void engine::build_md_verify_graphs() {
    static const bool nog = si::env::flag("PF_NOGRAPH");
    const sycl::queue & qv = dev_queue(0); // the verify's partition
    const int xmx_min =
        si::dev::profile_int(qv, "PF_ATTN_XMX_MIN", si::dev::for_queue(qv).attn.xmx_min_keys);
    // The verify runs draft_len + 1 rows.  For MTP that is mtp.mtp_k + 1, but DFlash2
    // has its own (CLI-tunable) draft length and leaves mtp.mtp_k at 0 - using it here
    // recorded a 1-row graph that vf_graph_usable() then rejected for every
    // 4-row verify, so the whole cycle replayed directly with no graph at all.
    const int rows = (dfl.dflash_on_ ? dfl.df_k_ : mtp.mtp_k) + 1;
    vf_dec_rows = rows;
    if (!mtp.d_segs_vf || nog || rows <= 0 || mtp.plan_vf_.segs.empty()) {
        return;
    }
    if (moe_u4_any_ && m.hp.n_layer > 0) {
        // A verify batch is mode 2, whose banked gate/up is the per-expert
        // oneDNN u4 GEMM.  oneDNN owns its own stream and cannot be recorded
        // (dnnl_capture_guard throws), so the verify keeps the direct replay.
        // The DECODE's banked path is `moe_u4_gemv_launch`, pure SYCL kernels,
        // and does record - see build_md_dec_graphs.
        si::logf("[md] verify command graphs: skipped (u4 expert bank prefill GEMM is oneDNN)\n");
        return;
    }
    // phase split: one graph per contiguous device run, the head on the primary
    std::vector<md_phase> phs = split_md_phases();
    for (const md_phase & ph : phs) {
        if (ph.dev < 0 || (size_t)ph.dev >= dev_kind_.size() || dev_kind_[(size_t)ph.dev] != 0) {
            return; // a CPU partition runs host code
        }
    }
    capture_guard cg;
    struct dnnl_capture_guard dcg;
    // Record against a step_info that looks like the real verify: the host-side
    // decisions record_forward makes while recording (the attention split count
    // is derived from pos + n_real) must not be *smaller* than what a replay at
    // a longer context needs, so record at the longest context the graph stays
    // valid for.  A too-large split count is correct (the extra splits mask
    // themselves out); a too-small one would not be.
    const int rec_pos = std::max(0, xmx_min - rows - kMaxT);
    d_info->n_rows = 1;
    d_info->tpb = kMaxT;
    d_info->n_real = rows;
    d_info->n_real_row[0] = rows;
    d_info->pos[0] = rec_pos;
    d_info->slot[0] = 0;
    d_info->active[0] = 1;
    d_info->pc_active = 1;
    d_info->mtp_dt = 1;
    d_info->mtp_dry = 1;
    for (int t = 0; t < mtp.mtp_nsnap && t < kPcMapLen; t++) {
        d_info->pc_row_slot[t] = t;
    }
    vf_dec_.clear();
    vf_dec_.reserve(phs.size());
    for (const md_phase & ph : phs) {
        md_cmd_graph mg;
        mg.ph = ph;
        sycl::queue & qd = dev_queue(ph.dev);
        mg.g = std::make_unique<sx::command_graph<sx::graph_state::modifiable>>(qd.get_context(), qd.get_device());
        mg.g->begin_recording(qd);
        try {
            record_forward(2, mtp.plan_vf_, mtp.d_segs_vf, rows, mtp.d_segs_vf, 0, &ph);
            mg.g->end_recording();
            mg.e = std::make_unique<sx::command_graph<sx::graph_state::executable>>(mg.g->finalize());
        } catch (const std::exception & ex) {
            si::logf("[mtp] verify graphs: phase dev=%d not recordable (%s) - direct replay\n", ph.dev, ex.what());
            // leave the queue out of the recording state before dropping the
            // graph, or every later submission on it fails
            try {
                mg.g->end_recording();
            } catch (...) {
            }
            mg.g.reset();
            vf_dec_.clear();
            vf_dec_ok = false;
            bind_acts(0);
            return;
        }
        vf_dec_.push_back(std::move(mg));
    }
    vf_dec_ok = true;
    // the capture ran the forward for real: undo its device-side effects on the
    // recurrent state / KV so the first genuine cycle starts clean.  The verify
    // is dry (no state write) and writes only its own snapshot slots + KV for
    // rows the next cycle re-writes, and d_info is rewritten before every real
    // call, so nothing here has to be undone beyond the flags.
    d_info->pc_active = 0;
    d_info->mtp_dt = 0;
    d_info->mtp_dry = 0;
    bind_acts(0);
    si::logf("[mtp] verify command graphs: %zu phase(s), %d rows\n", vf_dec_.size(), rows);
}

bool engine::vf_graph_usable(int rows, int pos0) const {
    if (!vf_dec_ok || rows != vf_dec_rows || vf_dec_.empty()) {
        return false;
    }
    // the recorded attention is the classic kernel; once oneDNN's int8 matmul
    // would win, hand the pass back to the direct replay (which re-decides)
    const sycl::queue & qv = dev_queue(0); // the verify's partition
    const int xmx_min =
        si::dev::profile_int(qv, "PF_ATTN_XMX_MIN", si::dev::for_queue(qv).attn.xmx_min_keys);
    const bool xmx_on = si::dev::profile_flag(qv, "PF_ATTN_XMX", si::dev::for_queue(qv).attn.xmx);
    if (xmx_on && pos0 + rows > xmx_min) {
        return false;
    }
    return true;
}

void engine::replay_md_verify_graphs() {
    for (size_t i = 0; i < vf_dec_.size(); i++) {
        const md_phase & ph = vf_dec_[i].ph;
        if (vf_dec_[i].e) {
            dev_queue(ph.dev).ext_oneapi_graph(*vf_dec_[i].e);
        } else {
            record_forward(2, mtp.plan_vf_, mtp.d_segs_vf, vf_dec_rows, mtp.d_segs_vf, 0, &ph);
        }
        if (i + 1 < vf_dec_.size() && vf_dec_[i + 1].ph.dev != ph.dev) {
            handoff_x(ph.dev, vf_dec_[i + 1].ph.dev, (size_t)vf_dec_rows);
        }
    }
    bind_acts(0);
}

// The row counts that get a recorded command graph on the single-device
// decode path.  Recording one costs a whole forward's worth of kernels at
// startup, so the set is deliberately coarse: the other row counts decode by
// direct replay, which runs the exact row count rather than rounding up to a
// power of two.  kMaxB is included so the largest batch has a graph too.
static bool dec_graph_rows(int tb) {
    return tb == 1 || tb == 2 || tb == 4 || tb == 8 || tb == 16 || tb == kMaxB;
}

void engine::build_graphs() {
    if (cpu_mode || multi_dev) {
        build_plans();
        if (multi_dev) {
            build_md_dec_graphs();
            if (moe_u4_any_) {
                warm_bank_path();
            }
        }
        if (mtp.mtp_on || dfl.dflash_on_) {
            build_md_verify_graphs();
        }
        return;
    }
    capture_guard cg;
    plan_pf_ = build_plan(kMaxT, 8, false); // 1 row x kMaxT tokens, 8-token gemv slices
    plan_pf_.finalize();
    if (plan_pf_.segs.size() > 4096) {
        throw std::runtime_error("segment buffer too small");
    }
    q.memcpy(d_segs_pf, plan_pf_.segs.data(), plan_pf_.segs.size() * sizeof(gemv_seg)).wait();

    for (auto & b : buckets_) {
        b.plan = build_plan(b.tb, b.tb, true);
        b.plan.finalize();
        if (b.plan.segs.size() > 1024) {
            throw std::runtime_error("segment buffer too small");
        }
        b.d_segs = alloc_elems<gemv_seg>(b.plan.segs.size());
        q.memcpy(b.d_segs, b.plan.segs.data(), b.plan.segs.size() * sizeof(gemv_seg)).wait();
        // A command graph per bucket costs a whole forward recording at
        // startup, so only the coarse row counts get one; the rest decode by
        // direct replay (the multi-device / CPU path's mechanism), which runs
        // the exact row count instead of rounding up.
        if (!dec_graph_rows(b.tb)) {
            continue;
        }
        b.g = std::make_unique<sx::command_graph<sx::graph_state::modifiable>>(q.get_context(), q.get_device());
        b.g->begin_recording(q);
        record_forward(0, b.plan, b.d_segs, b.tb);
        b.g->end_recording();
        b.e = std::make_unique<sx::command_graph<sx::graph_state::executable>>(b.g->finalize());
    }

    g_pf = std::make_unique<sx::command_graph<sx::graph_state::modifiable>>(q.get_context(), q.get_device());
    g_pf->begin_recording(q);
    record_forward(1, plan_pf_, d_segs_pf, kMaxT);
    g_pf->end_recording();
    e_pf = std::make_unique<sx::command_graph<sx::graph_state::executable>>(g_pf->finalize());

    // SI8/DP4A prefill graph (enabled with PF_DP4A=1)
    {
        if (pf8) {
            plan_pf8_ = build_plan(kMaxT, kMaxT, false, true, true);
            plan_pf8_.finalize();
            q.memcpy(d_segs_pf8, plan_pf8_.segs.data(), plan_pf8_.segs.size() * sizeof(gemv_seg)).wait();
            g_pf8 = std::make_unique<sx::command_graph<sx::graph_state::modifiable>>(q.get_context(), q.get_device());
            g_pf8->begin_recording(q);
            record_forward(1, plan_pf8_, d_segs_pf8, kMaxT);
            g_pf8->end_recording();
            e_pf8 = std::make_unique<sx::command_graph<sx::graph_state::executable>>(g_pf8->finalize());
            // second variant without the head (used for all but the last prompt chunk)
            // batch-1 decode graph on the int8 path (only when explicitly enabled:
            // the SI8 copies are ~2x the GGUF bytes for Q4_K/Q5_K, so the decode
            // GEMV wins only once the values are nibble-packed)
            if (pf8_dec) {
                plan_dec8_ = build_plan(1, 1, true, true, true);
                plan_dec8_.finalize();
                gemv_seg * d_segs_d8 = sycl::malloc_device<gemv_seg>(plan_dec8_.segs.size(), q);
                q.memcpy(d_segs_d8, plan_dec8_.segs.data(), plan_dec8_.segs.size() * sizeof(gemv_seg)).wait();
                g_dec8 =
                    std::make_unique<sx::command_graph<sx::graph_state::modifiable>>(q.get_context(), q.get_device());
                g_dec8->begin_recording(q);
                record_forward(0, plan_dec8_, d_segs_d8, 1);
                g_dec8->end_recording();
                e_dec8 = std::make_unique<sx::command_graph<sx::graph_state::executable>>(g_dec8->finalize());
                sycl::free(d_segs_d8, q);
            }
            // chunk-batched prefill: all chunks in one forward, GEMMs batched
            // across rows so a tensor's weights stay resident in L2.  The
            // chunk-row loops and the M-tiled token count are baked into the
            // recording, so record one graph per supported batch size.
            {
                plan_pfb_ = build_plan(kMaxT, kMaxT, false, true, true);
                plan_pfb_.finalize();
                const size_t nseg = plan_pfb_.segs.size();
                d_segs_pfb = sycl::malloc_device<gemv_seg>((size_t)kMaxB * nseg, q);
                // ONE copy for all rows: a per-row q.memcpy from the same host
                // vector races with the next row's writes (the copy is async),
                // which silently mixed the row offsets
                std::vector<gemv_seg> h((size_t)kMaxB * nseg);
                for (int r = 0; r < kMaxB; r++) {
                    for (size_t i = 0; i < nseg; i++) {
                        h[(size_t)r * nseg + i] = row_offset_seg(plan_pfb_.segs[i], r, kMaxT);
                    }
                }
                q.memcpy(d_segs_pfb, h.data(), h.size() * sizeof(gemv_seg)).wait();
                // prefill K-split: a recorded graph bakes its grid, so each
                // variant picks a split for its own chunk size (the direct
                // dnnl path derives it from the real n_kv instead).  Bigger
                // chunks amortize the combine cost over more tokens, so the
                // hint grows with ntok up to 4; the long-context win of a
                // wider split is left to the direct path.
                for (int nch : {2, 4, 8, 16}) {
                    pfb_variant v;
                    v.ntok = nch * kMaxT;
                    // PF_GEMM_DNNL runs mode 2 directly (oneDNN cannot be
                    // recorded); the variant only carries its token count so
                    // batched_prefill_fit() still selects the same sizes
                    if (!use_dnnl) {
                        const char * ese = si::env::str("PF_ATTN_SPLIT");
                        const int fixed = ese ? atoi(ese) : 0;
                        const int hint = fixed > 0 ? fixed : std::min({n_splits, 4, std::max(1, v.ntok / 128)});
                        v.g = std::make_unique<sx::command_graph<sx::graph_state::modifiable>>(q.get_context(),
                                                                                               q.get_device());
                        v.g->begin_recording(q);
                        record_forward(2, plan_pfb_, d_segs_pfb, v.ntok, d_segs_pfb, hint);
                        v.g->end_recording();
                        v.e = std::make_unique<sx::command_graph<sx::graph_state::executable>>(v.g->finalize());
                    }
                    pfb_vars_.push_back(std::move(v));
                }
            }
            seg_plan plan_pf8_nh = build_plan(kMaxT, kMaxT, false, true, false);
            plan_pf8_nh.finalize();
            gemv_seg * d_segs_nh = sycl::malloc_device<gemv_seg>(plan_pf8_nh.segs.size(), q);
            q.memcpy(d_segs_nh, plan_pf8_nh.segs.data(), plan_pf8_nh.segs.size() * sizeof(gemv_seg)).wait();
            auto g_nh =
                std::make_unique<sx::command_graph<sx::graph_state::modifiable>>(q.get_context(), q.get_device());
            g_nh->begin_recording(q);
            record_forward(1, plan_pf8_nh, d_segs_nh, kMaxT);
            g_nh->end_recording();
            e_pf8_nh = std::make_unique<sx::command_graph<sx::graph_state::executable>>(g_nh->finalize());
            sycl::free(d_segs_nh, q);
        }
    }
}

} // namespace si
