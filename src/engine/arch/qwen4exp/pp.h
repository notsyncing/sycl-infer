#pragma once
#include <cstdlib>
#include <vector>

// Pure policy/planning helpers for the qwen4exp two-stage prefill pipeline.
// Kept free of SYCL/engine headers so the gate matrix and chunk planning can be
// unit-tested hermetically (tests/engine/test_q4_pp_units.cpp).
namespace si {
namespace q4pp {

enum class policy { auto_on, off, force };

// Unset/empty defaults to auto-on; explicit 0 disables; any explicit nonzero
// (normally 1) requests the pipeline and only bypasses the auto-only
// performance/capacity heuristics, never the correctness/safety gates.
inline policy parse_policy(const char * v) {
    if (!v || !*v) {
        return policy::auto_on;
    }
    char * end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (end != v && end && *end == '\0') {
        return n == 0 ? policy::off : policy::force;
    }
    // "auto" (and any nonnumeric token) keeps the default auto-on policy
    // rather than silently disabling the pipeline through atoi()==0.
    return policy::auto_on;
}

enum class reason {
    ok,
    explicit_off,
    no_pipeline,
    multimodal,
    slot_invalid,
    not_two_gpu,
    mtp_active,
    verify_active,
    dense_missing,
    host_router,
    hist,
    ffcmp,
    no_shgpu,
    pref_dev_ids,
    ablation,
    bank_incomplete,
    shared_dense_missing,
    layer_split,
    ple_split,
    pc_grid,
    no_chunks,
    short_prompt,
    scoring,
};

inline const char * reason_str(reason r) {
    switch (r) {
    case reason::ok: return "ok";
    case reason::explicit_off: return "explicit-off";
    case reason::no_pipeline: return "not-multi-device";
    case reason::multimodal: return "multimodal";
    case reason::slot_invalid: return "slot-out-of-range";
    case reason::not_two_gpu: return "not-two-gpu";
    case reason::mtp_active: return "mtp-active";
    case reason::verify_active: return "verify-active";
    case reason::dense_missing: return "no-dense-store";
    case reason::host_router: return "host-router";
    case reason::hist: return "moe-hist";
    case reason::ffcmp: return "ffcmp";
    case reason::no_shgpu: return "host-shared-expert";
    case reason::pref_dev_ids: return "host-routed-ids";
    case reason::ablation: return "ablation";
    case reason::bank_incomplete: return "bank-not-full-residency";
    case reason::shared_dense_missing: return "shared-expert-no-dense-store";
    case reason::layer_split: return "bad-layer-split";
    case reason::ple_split: return "ple-layer-not-stage0";
    case reason::pc_grid: return "pc-chunk-grid-mismatch";
    case reason::no_chunks: return "no-full-row-chunks";
    case reason::short_prompt: return "short-prompt-auto";
    case reason::scoring: return "scoring-serial";
    }
    return "unknown";
}

struct chunk {
    int off = 0;
    int len = 0;
};

// The pipeline processes complete 32-token rows, leaving the final partial row
// for the serial tail.  This is the same chunking the serial qwen4exp loop
// uses, so a PP cold run and a serial cold run have the same M per chunk.
inline std::vector<chunk> make_chunks(int n, int chunk_tokens, int kMaxT) {
    std::vector<chunk> out;
    if (n <= 0 || kMaxT <= 0 || chunk_tokens < kMaxT) {
        return out;
    }
    const int step = (chunk_tokens / kMaxT) * kMaxT;
    if (step < kMaxT) {
        return out;
    }
    int off = 0;
    while (n - off >= kMaxT) {
        const int rem = n - off;
        const int full_rows = (rem / kMaxT) * kMaxT;
        const int want = step < full_rows ? step : full_rows;
        if (want < kMaxT) {
            break;
        }
        out.push_back({off, want});
        off += want;
    }
    return out;
}

// Contiguous two-device layer split: layers [0, split) on gpu.0 and
// [split, n_layer) on gpu.1, with no holes.  Returns -1 when not eligible.
inline int split_index(const int * layer_dev, int n_layer) {
    if (!layer_dev || n_layer < 2) {
        return -1;
    }
    int split = 0;
    while (split < n_layer && layer_dev[split] == 0) {
        split++;
    }
    if (split <= 0 || split >= n_layer) {
        return -1;
    }
    for (int il = 0; il < n_layer; il++) {
        if (layer_dev[il] != (il < split ? 0 : 1)) {
            return -1;
        }
    }
    return split;
}

// A prefix-cache checkpoint is only resumable on the cold chunk grid; a PP
// chunk different from R or the policy grid would capture states the cache
// cannot replay with the same batch shape.
inline bool pc_grid_ok(bool pc_enabled, int pp_chunk, int R, int grid) {
    if (!pc_enabled) {
        return true;
    }
    return pp_chunk == R && (grid <= 0 || grid == R);
}

// Auto-on only starts the pipeline when a second chunk can meaningfully
// overlap the first chunk's second stage: require at least half a chunk of
// overlap.  Shorter prompts / warm suffix resumes stay serial (a one-chunk
// pipeline has no overlap and only pays thread start + boundary staging);
// explicit force ignores this heuristic.
inline bool auto_worth(int n, int chunk_tokens, int kMaxT) {
    if (n <= 0 || chunk_tokens <= 0 || kMaxT <= 0) {
        return false;
    }
    const int step = (chunk_tokens / kMaxT) * kMaxT;
    if (step < kMaxT) {
        return false;
    }
    return n >= step + step / 2;
}

struct gate_input {
    bool multi_dev = false;
    bool cpu_mode = false;
    bool mm = false;
    int slot = -1;
    int state_slots = 0;
    bool mtp_active = false;
    bool draft_requested = false;
    bool q4_mtp_enabled = false;
    bool verify_on = false;
    bool two_gpu = false;
    bool has_dense_store = false;
    bool host_router = false;
    bool hist = false;
    bool ffcmp = false;
    bool no_shgpu = false;
    bool pref_dev_ids = true;
    bool ablation = false;
    bool all_full_bank = false;
    // Native dense stores and the oneDNN-int8 fallback store are both
    // per-device, GPU-resident dense stores.  The flag means every layer's
    // shared gate/up/down is backed by one (not a host fallback).
    bool dense_native = false;
    bool all_shared_dense = false;
    int split = -1;
    bool ple_split_ok = true;
    bool pc_enabled = false;
    int pc_grid = 0;
    int pp_chunk = 0;
    int R = 0;
    bool scoring = false;
};

struct gate_result {
    bool run = false;
    reason why = reason::ok;
};

inline gate_result evaluate(policy pol, const gate_input & g, int n, int kMaxT) {
    if (pol == policy::off) {
        return {false, reason::explicit_off};
    }
    if (!g.multi_dev || g.cpu_mode) {
        return {false, reason::no_pipeline};
    }
    if (g.mm) {
        return {false, reason::multimodal};
    }
    if (g.slot < 0 || g.slot >= g.state_slots) {
        return {false, reason::slot_invalid};
    }
    if (!g.two_gpu) {
        return {false, reason::not_two_gpu};
    }
    // Generic MTP (trunk NextN with a paged KV slice) and DFlash still need the
    // serial path.  The model-owned qwen4exp MTP is allowed to run the two-stage
    // pipeline for its PROMPT prefill (q4_prefill_text_capture); the verify is a
    // separate mode-2 forward and is still gated by verify_on below.
    if (g.mtp_active || g.draft_requested) {
        return {false, reason::mtp_active};
    }
    (void)g.q4_mtp_enabled;
    if (g.verify_on) {
        return {false, reason::verify_active};
    }
    if (g.scoring) {
        return {false, reason::scoring};
    }
    if (!g.has_dense_store) {
        return {false, reason::dense_missing};
    }
    if (g.host_router) {
        return {false, reason::host_router};
    }
    if (g.hist) {
        return {false, reason::hist};
    }
    if (g.ffcmp) {
        return {false, reason::ffcmp};
    }
    if (g.no_shgpu) {
        return {false, reason::no_shgpu};
    }
    if (!g.pref_dev_ids) {
        return {false, reason::pref_dev_ids};
    }
    if (g.ablation) {
        return {false, reason::ablation};
    }
    if (!g.all_full_bank) {
        return {false, reason::bank_incomplete};
    }
    (void)g.dense_native;
    if (!g.all_shared_dense) {
        return {false, reason::shared_dense_missing};
    }
    if (g.split <= 0) {
        return {false, reason::layer_split};
    }
    if (!g.ple_split_ok) {
        return {false, reason::ple_split};
    }
    if (!pc_grid_ok(g.pc_enabled, g.pp_chunk, g.R, g.pc_grid)) {
        return {false, reason::pc_grid};
    }
    if (make_chunks(n, g.pp_chunk, kMaxT).empty()) {
        return {false, reason::no_chunks};
    }
    if (pol == policy::auto_on && !auto_worth(n, g.pp_chunk, kMaxT)) {
        return {false, reason::short_prompt};
    }
    return {true, reason::ok};
}

} // namespace q4pp
} // namespace si
