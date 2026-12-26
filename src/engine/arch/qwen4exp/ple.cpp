#include "log.h"

// qwen4exp PLE host helpers (16-gram gather and the rolling-history commit).
//
// These stay separate from the forward walk: the decode command graph replays
// device work around them, and the prefix cache snapshots the host state they
// touch.  The table rows go through the shared architecture-neutral
// engram_cache (src/engine/engram_cache); the n-gram hash and the PF_Q4_PLE_*
// option mapping stay here.
#include "engine.h"
#include "arch/qwen4exp/accessors.h"
#include "arch/qwen4exp/hparams.h"
#include "common/env.h"
#include "common/quant.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace si {

engram_options q4_ple_engram_options(size_t ram_mb) {
    engram_options o;
    o.log_tag = "q4";
    o.pread = si::env::i32("PF_Q4_PLE_PREAD", 1) != 0;
    o.prefetch = si::env::i32("PF_Q4_PLE_PREFETCH", 0) != 0;
    o.dontneed = si::env::i32("PF_Q4_PLE_DONTNEED", ram_mb == 0 ? 1 : 0) != 0;
    o.mlock = false;
    int uring_override = -1;
    if (const char * e = si::env::str("PF_Q4_PLE_IOURING")) {
        uring_override = std::atoi(e) != 0 ? 1 : 0;
    }
    int auto_override = -1;
    if (const char * e = si::env::str("PF_Q4_PLE_IO_AUTO")) {
        auto_override = std::atoi(e) != 0 ? 1 : 0;
    }
    if (uring_override == 0) {
        o.io_policy = engram_io_policy::pread;
    } else if (uring_override == 1) {
        o.io_policy = engram_io_policy::uring;
    } else if (auto_override == 0) {
        o.io_policy = engram_io_policy::pread;
    } else {
        o.io_policy = engram_io_policy::autoselect;
    }
    // PF_Q4_PLE_PREFAULT warms the table into host RAM at startup before the
    // first gather, so auto policy can select buffered pread.
    o.table_resident_at_load = si::env::flag("PF_Q4_PLE_PREFAULT");
    o.direct = true;
    o.uring_buffered = si::env::i32("PF_Q4_PLE_URING_BUFFERED", 1) != 0;
    o.clamp_ram = false;
    o.mincore = si::env::i32("PF_Q4_PLE_MINCORE", 0) != 0;
    o.parde = si::env::i32("PF_Q4_PLE_PARDEQ", 1) != 0;
    int nthr = si::env::i32("PF_Q4_PLE_THREADS", 128);
    const int max_thr = si::env::i32("PF_Q4_PLE_MAX_THREADS", 128);
    if (nthr < 1) {
        nthr = 1;
    }
    if (nthr > max_thr) {
        nthr = max_thr;
    }
    if (nthr < 1) {
        nthr = 1;
    }
    o.threads = nthr;
    int hit_thr = si::env::i32("PF_Q4_PLE_HIT_THREADS", 8);
    if (hit_thr < 1) {
        hit_thr = 1;
    }
    if (hit_thr > 16) {
        hit_thr = 16;
    }
    o.hit_threads = hit_thr;
    o.hit_min_rows = 512;
    o.parallel_miss_min_rows = 1;
    o.uring_depth = si::env::i32("PF_Q4_PLE_URING_DEPTH", 1024);
    if (o.uring_depth < 1) o.uring_depth = 1;
    if (o.uring_depth > 4096) o.uring_depth = 4096;
    o.min_cap_rows = 1024;
    // Historical qwen4exp capacity estimate charged a 4-byte int32 tag.
    o.capacity_tag_bytes = sizeof(int32_t);
    return o;
}

// The 16-gram gather used to be inline in the layer loop, but a replayed
// command graph cannot carry host work: the conv kernel is recorded reading
// q4_ple_emb_ by pointer, so the host refreshes it before each replay.
void engine::q4_ple_gather(int dev, int n_tok, int mode, const step_info * inf_override) {
    (void)dev;
    const hparams & hp = m.hp;
    const step_info * inf = inf_override ? inf_override : d_info;
    const int n_embd = hp.n_embd;
    auto tok_of = [&](int i) { return inf->tokens[i]; };
    auto slot_of = [&](int i) { return inf->slot[mode == 2 ? i / kMaxT : i]; };
    const int n_heads = q4_hp(hp).ple_n_heads;
    const size_t need_idx = (size_t)n_heads * (size_t)n_tok;
    std::vector<int32_t> & idx = q4x_.q4_ple_idx_;
    if (idx.size() < need_idx) {
        idx.resize(need_idx);
    }
    for (int i = 0; i < n_tok; i++) {
        const int32_t tok = tok_of(i);
        const int slot = slot_of(i);
        int64_t ctx[8];
        ctx[0] = tok;
        bool cut = false;
        for (int s = 1; s < q4_hp(hp).ple_ngram; s++) {
            int32_t prev;
            if (mode != 0 && i - s >= 0) {
                prev = inf->tokens[i - s];
            } else {
                prev = q4x_.q4_ple_prev_[(size_t)slot * 8 + (q4_hp(hp).ple_ngram - 1 - s)];
            }
            cut = cut || prev == q4_hp(hp).ple_eos;
            ctx[s] = cut ? q4_hp(hp).ple_eos : prev;
        }
        for (int ng = 2; ng <= q4_hp(hp).ple_ngram; ng++) {
            uint64_t mixed = (uint64_t)ctx[0] * (uint64_t)q4_hp(hp).ple_mult[0];
            for (int j = 1; j < ng; j++) {
                mixed ^= (uint64_t)ctx[j] * (uint64_t)q4_hp(hp).ple_mult[j];
            }
            const int base = (ng - 2) * q4_hp(hp).ple_heads_per_ngram;
            for (int g = 0; g < q4_hp(hp).ple_heads_per_ngram; g++) {
                const int hi = base + g;
                idx[(size_t)i * q4_hp(hp).ple_n_heads + hi] =
                    (int32_t)(mixed % q4_hp(hp).ple_vocab[hi] + q4_hp(hp).ple_off[hi]);
            }
        }
    }
    const int hd = q4_hp(hp).ple_head_dim;
    const int total = n_tok * n_heads;
    if (q4x_.engram_cache_.ready()) {
        // Opt-in prefetch uses the shared cache's batched direct read (or
        // fadvise on the buffered fallback); a no-op unless PF_Q4_PLE_PREFETCH.
        if (total > 0) {
            q4x_.engram_cache_.prefetch(idx.data(), total);
        }
        if ((size_t)n_heads * (size_t)hd == (size_t)n_embd) {
            q4x_.engram_cache_.gather(idx.data(), total, q4x_.q4_ple_emb_);
        } else {
            // Preserve the historical [token][n_embd] layout with each head at
            // eh * hd when the heads do not fill n_embd exactly.
            for (int i = 0; i < n_tok; i++) {
                q4x_.engram_cache_.gather(idx.data() + (size_t)i * (size_t)n_heads, n_heads,
                                          q4x_.q4_ple_emb_ + (size_t)i * (size_t)n_embd, hd);
            }
        }
    } else {
        // The shared cache is unavailable only with an invalid/missing table;
        // keep the direct-dequant fallback so a run does not silently skip PLE.
        const wt & tab = q4_model(m).ple_table;
        const size_t rb = quant_row_bytes(tab.type, hd);
        const char * base = (const char *)tab.data;
        for (int i = 0; i < n_tok; i++) {
            for (int h = 0; h < n_heads; h++) {
                const int32_t row = idx[(size_t)i * (size_t)n_heads + (size_t)h];
                float * dst = q4x_.q4_ple_emb_ + (size_t)i * (size_t)n_embd + (size_t)h * (size_t)hd;
                dequantize_row(tab.type, base + (size_t)row * rb, dst, hd);
            }
        }
    }
    static const bool ple_hash = si::env::i32("PF_Q4_PLE_HASH", 0) != 0;
    if (ple_hash) {
        const size_t ne = (size_t)n_tok * (size_t)n_embd;
        uint64_t h = 1469598103934665603ULL;
        double sm = 0.0;
        for (size_t i = 0; i < ne; i++) {
            uint32_t bits = 0;
            std::memcpy(&bits, &q4x_.q4_ple_emb_[i], sizeof(bits));
            h = (h ^ (uint64_t)bits) * 1099511628211ULL;
            sm += (double)q4x_.q4_ple_emb_[i];
        }
        si::logf("[q4plehash] n=%d emb=%016llx sum=%.9g\n", n_tok, (unsigned long long)h, sm);
    }
}

// The device PLE epilogue writes the normed rows into q4_ple_b_; the host's
// rolling history append (loop 4 of cpu_q4_ple_apply) must run after the
// replayed graph has drained.
void engine::q4_ple_commit(int n_tok) {
    const hparams & hp = m.hp;
    if (q4_hp(hp).ple_layer < 0 || !q4x_.q4_ple_hist_ || !q4x_.q4_ple_b_) {
        return;
    }
    const step_info * inf = d_info;
    const int hc_dim = q4_hp(hp).hc_mult * hp.n_embd;
    const int hr = (q4_hp(hp).ple_conv - 1) * q4_hp(hp).ple_ngram;
    for (int i = 0; i < n_tok;) {
        const int slot = inf->slot[i];
        int end = i;
        while (end < n_tok && inf->slot[end] == slot) {
            end++;
        }
        const int cnt = end - i;
        float * h = q4x_.q4_ple_hist_ + (size_t)slot * hr * hc_dim;
        const int valid = q4x_.q4_ple_nhist_[slot];
        const int keep = cnt < hr ? cnt : hr;
        const int keep_old = valid < (hr - keep) ? valid : (hr - keep);
        const int old_dst = hr - keep - keep_old;
        const int old_src = hr - valid;
        if (keep_old > 0 && old_dst != old_src) {
            std::memmove(h + (size_t)old_dst * hc_dim, h + (size_t)old_src * hc_dim,
                         (size_t)keep_old * hc_dim * sizeof(float));
        }
        for (int t = 0; t < keep; t++) {
            std::memcpy(h + (size_t)(hr - keep + t) * hc_dim,
                        q4x_.q4_ple_b_ + (size_t)(i + cnt - keep + t) * hc_dim, (size_t)hc_dim * sizeof(float));
        }
        q4x_.q4_ple_nhist_[slot] = keep_old + keep;
        i = end;
    }
}

} // namespace si
