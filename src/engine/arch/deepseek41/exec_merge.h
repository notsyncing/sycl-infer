// DeepSeek-V4.1-Flash cross-chunk routing/prefill merge scheduling.
//
// Long-context prompt prefill runs the encoder layers in chunks because the
// cross-layer chunk buffers (h, qb/ob, FFN operands) are sized by device memory.
// The routed-expert work is per layer: a cold expert plane upload (or a CPU
// hybrid task) is only useful for the token group that selected it.  Processing
// one small chunk at a time reloads nearly the same cold expert set for every
// chunk of the prompt.
//
// The merge path groups several chunks into a memory-bounded macro group:
// layers run in the same order, but the hidden state of the whole macro group
// is carried across layers, each layer's router scans all rows of the group,
// and each cold expert is uploaded/computed once for all of its rows in that
// layer.  This header holds the pure policies (env parsing, memory-budgeted row
// count, macro-group partition, route aggregation, CPU/GPU cold split) so the
// scheduling is hermetic-testable without a GGUF or a GPU.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace si {

struct ds41_merge_policy {
    int rows = 0;          // effective macro-group rows; 0 disables the merge
    int requested = 0;     // rows requested by the env switch (0 = off)
    int subchunk = 0;      // rows per transient chunk buffer inside a group
    int device_cap = 0;    // row cap from the per-card device budget
    int host_cap = 0;      // row cap from the host budget
    bool limited = false;  // the memory budget reduced the request
};

// PF_DS41_CHUNK_MERGE: unset/empty/"auto"/1 = auto_rows (the memory-budgeted
// default); 0 = off; N > 1 = N rows.  Negative/malformed values disable.
inline int ds41_parse_merge_rows(const char * v, int auto_rows) {
    if (!v || !*v) {
        return std::max(0, auto_rows);
    }
    if (std::strcmp(v, "auto") == 0) {
        return std::max(0, auto_rows);
    }
    char * end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (end == v || n <= 0) {
        return 0;
    }
    if (n == 1) {
        return std::max(0, auto_rows);
    }
    return (int)std::min<long>(n, 1000000L);
}

inline int ds41_merge_budget_rows(size_t bytes_per_row, int budget_mb) {
    if (bytes_per_row == 0 || budget_mb <= 0) {
        return 0;
    }
    const size_t bytes = (size_t)budget_mb * 1024u * 1024u;
    return (int)(bytes / bytes_per_row);
}

inline ds41_merge_policy ds41_make_merge_policy(int requested, int subchunk, size_t device_row_bytes,
                                                size_t host_row_bytes, int device_budget_mb,
                                                int host_budget_mb) {
    ds41_merge_policy p;
    p.requested = std::max(0, requested);
    p.subchunk = std::max(1, subchunk);
    if (p.requested == 0) {
        return p;
    }
    p.device_cap = ds41_merge_budget_rows(device_row_bytes, device_budget_mb);
    p.host_cap = ds41_merge_budget_rows(host_row_bytes, host_budget_mb);
    int rows = p.requested;
    if (p.device_cap > 0 && p.device_cap < rows) {
        rows = p.device_cap;
        p.limited = true;
    }
    if (p.host_cap > 0 && p.host_cap < rows) {
        rows = p.host_cap;
        p.limited = true;
    }
    // Keep macro groups on the subchunk grid so every internal subchunk has the
    // same rows as the serial chunk-major path (the dense GEMMs and per-token
    // loops then run the same batches, only the routed-expert grouping merges).
    rows = (rows / p.subchunk) * p.subchunk;
    // A group that cannot hold more than one subchunk would do the same work as
    // the chunk-major path with extra macro buffers; keep the serial fallback.
    if (rows <= p.subchunk) {
        p.rows = 0;
        return p;
    }
    p.rows = rows;
    return p;
}

struct ds41_merge_group {
    int offset = 0;
    int rows = 0;
};

inline std::vector<ds41_merge_group> ds41_make_merge_groups(int total_rows, int max_rows) {
    std::vector<ds41_merge_group> out;
    if (total_rows <= 0 || max_rows <= 0) {
        return out;
    }
    for (int off = 0; off < total_rows; off += max_rows) {
        out.push_back({off, std::min(max_rows, total_rows - off)});
    }
    return out;
}

inline bool ds41_merge_eligible(bool plan_enabled, bool has_mm, bool split_exp, bool cand_at_prune,
                                int total_rows, int subchunk_rows, int merge_rows) {
    return plan_enabled && !has_mm && !split_exp && cand_at_prune && merge_rows > subchunk_rows
           && merge_rows > 0 && total_rows > subchunk_rows;
}

// Aggregate M tokens' top-k routes into per-expert pair lists.  `off[e]`/
// `off[e+1]` delimit expert e's pairs; pair p stores the token `tok[p]` and the
// token's top-k rank `rank[p]` in token-major, rank-minor order.  Merging
// chunks is exactly calling this once over the concatenated macro-group rows:
// every (token, rank) pair appears once, and each cold expert sees one group
// spanning every chunk instead of one group per chunk.
inline void ds41_aggregate_routes(const int32_t * ids, int n_tok, int top_k, int n_expert,
                                  std::vector<int> & cnt, std::vector<int> & off, std::vector<int> & tok,
                                  std::vector<int> & rank) {
    const int E = std::max(0, n_expert);
    const int np = std::max(0, n_tok * top_k);
    cnt.assign((size_t)E, 0);
    off.assign((size_t)E + 1, 0);
    tok.resize((size_t)np);
    rank.resize((size_t)np);
    if (E == 0 || np == 0) {
        return;
    }
    for (int pr = 0; pr < np; pr++) {
        const int e = ids[pr];
        if (e >= 0 && e < E) {
            cnt[(size_t)e]++;
        }
    }
    for (int e = 0; e < E; e++) {
        off[(size_t)e + 1] = off[(size_t)e] + cnt[(size_t)e];
    }
    std::vector<int> cur(off.begin(), off.end() - 1);
    for (int tk = 0; tk < n_tok; tk++) {
        for (int r = 0; r < top_k; r++) {
            const int pr = tk * top_k + r;
            const int e = ids[pr];
            if (e < 0 || e >= E) {
                continue;
            }
            const int p = cur[(size_t)e]++;
            tok[(size_t)p] = tk;
            rank[(size_t)p] = r;
        }
    }
}

struct ds41_hybrid_split {
    std::vector<int> cold;      // cold experts, sorted by (group size, expert id)
    std::vector<int32_t> mask;  // [E] 0 = CPU cold expert, -1 = GPU/inactive
    int cpu_experts = 0;
    int cpu_pairs = 0;
    int gpu_cold_experts = 0;
};

// Partition a layer's cold routed experts between the CPU hybrid tier and the
// GPU bank.  Free bank slots are filled by the GPU first; the remaining cold
// experts are sorted by token-group size and the smallest `ceil(ratio * n)`
// groups go to the CPU (whose cost scales with pairs while the PCIe upload is
// per expert), so both sides overlap.  Over a merged macro group `cnt` is the
// group size across all chunks, which is what turns per-chunk tasks into one
// per-layer CPU/GPU split.
inline ds41_hybrid_split ds41_split_hybrid_cold(const std::vector<int> & cnt,
                                                const std::vector<uint8_t> & resident, int free_slots,
                                                float ratio) {
    const int E = (int)cnt.size();
    ds41_hybrid_split sp;
    sp.mask.assign((size_t)E, -1);
    int fs = std::max(0, free_slots);
    std::vector<int> cold;
    for (int e = 0; e < E; e++) {
        if (cnt[(size_t)e] <= 0) {
            continue;
        }
        if (e < (int)resident.size() && resident[(size_t)e]) {
            continue;
        }
        if (fs > 0) {
            fs--; // the GPU run_expert path will fill this empty bank slot
            continue;
        }
        cold.push_back(e);
    }
    std::sort(cold.begin(), cold.end(), [&](int a, int b) {
        return cnt[(size_t)a] != cnt[(size_t)b] ? cnt[(size_t)a] < cnt[(size_t)b] : a < b;
    });
    ratio = std::max(0.f, std::min(1.f, ratio));
    const int ncpu_e = (int)std::ceil((double)ratio * (double)cold.size());
    for (int j = 0; j < ncpu_e && j < (int)cold.size(); j++) {
        const int e = cold[(size_t)j];
        sp.mask[(size_t)e] = 0;
        sp.cpu_experts++;
        sp.cpu_pairs += cnt[(size_t)e];
    }
    sp.gpu_cold_experts = (int)cold.size() - sp.cpu_experts;
    sp.cold = std::move(cold);
    return sp;
}

} // namespace si
