#include "log.h"

// qwen4exp PLE host helpers (16-gram gather and the rolling-history commit).
//
// These stay separate from the forward walk: the decode command graph replays
// device work around them, and the prefix cache snapshots the host state they
// touch.
#include "engine.h"
#include "arch/qwen4exp/accessors.h"
#include "arch/qwen4exp/hparams.h"
#include "common/env.h"
#include "common/quant.h"
#include "backend/cpu/kernels/common.h"

#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace si {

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
    const bool dontneed =
            si::env::i32("PF_Q4_PLE_DONTNEED", q4x_.engram_ram_mb_ == 0 ? 1 : 0) != 0;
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
    const char * base = (const char *)q4_model(m).ple_table.data;
    if (q4x_.engram_cap_ == 0) {
        // Disk-tier engram: each row is a random 4 KB page fault from the SSD.
        // Overlap the faults across host threads instead of faulting one at a
        // time (serial: 8192 x ~75 us = ~610 ms on the 512-token prefill).
        int nthr = si::env::i32("PF_Q4_PLE_THREADS", 128);
        static const int ple_max_thr = si::env::i32("PF_Q4_PLE_MAX_THREADS", 128);
        if (nthr < 1) nthr = 1;
        if (nthr > ple_max_thr) nthr = ple_max_thr;
        const size_t rb = quant_row_bytes(q4_model(m).ple_table.type, hd);
        const size_t total = (size_t)n_tok * (size_t)n_heads;
        // The table is an mmap of one shard; resolve its fd and file offset so
        // the gather can use pread instead of mapping pages in.  A page fault
        // takes the process mmap_lock, and 8 faulting threads collapse to the
        // serial SSD latency; pread has no page-table/mmap_lock path and each
        // thread keeps its own request in flight.
        int pfd = -1;
        off_t pbase_file = 0;
        for (const auto & sh : m.gguf.shards) {
            const uintptr_t sb = (uintptr_t)sh.base, se = sb + sh.size;
            const uintptr_t bp = (uintptr_t)base;
            if (bp >= sb && bp < se) {
                pfd = sh.fd;
                pbase_file = (off_t)(bp - sb);
                break;
            }
        }
        const uint32_t ptype = q4_model(m).ple_table.type;
        auto work = [&](int tid) {
            std::vector<uint8_t> rbuf(pfd >= 0 ? rb : 0);
            for (size_t e = (size_t)tid; e < total; e += (size_t)nthr) {
                const int32_t row = idx[e];
                const size_t ei = e / (size_t)n_heads;
                const size_t eh = e - ei * (size_t)n_heads;
                const char * src = base + (size_t)row * rb;
                float * dst = q4x_.q4_ple_emb_ + ei * (size_t)n_embd + eh * (size_t)hd;
                if (pfd >= 0 &&
                    pread(pfd, rbuf.data(), rb, pbase_file + (off_t)((size_t)row * rb)) == (ssize_t)rb) {
                    dequantize_row(ptype, (const char *)rbuf.data(), dst, hd);
                } else {
                    dequantize_row(ptype, src, dst, hd);
                }
            }
        };
        par(nthr, work);
        // Drop the table's cached pages after all reads so the engram stays on
        // disk and does not evict the resident weights (shared-memory iGPU).
        // One page-aligned fadvise over the file offset range replaces 8192
        // per-row madvise calls (each an mmap_lock write + TLB shootdown) and
        // never faults the table into this process's page tables.
        if (dontneed) {
            const size_t pg = 4096;
            const size_t tab_rb = quant_row_bytes(q4_model(m).ple_table.type, q4_model(m).ple_table.K);
            const size_t tab_bytes = tab_rb * (size_t)q4_model(m).ple_table.N;
            if (pfd >= 0) {
                const off_t f0 = (pbase_file + (off_t)pg - 1) & ~(off_t)(pg - 1);
                const off_t f1 = (pbase_file + (off_t)tab_bytes) & ~(off_t)(pg - 1);
                if (f1 > f0) {
                    posix_fadvise(pfd, f0, f1 - f0, POSIX_FADV_DONTNEED);
                }
            } else {
                const uintptr_t a0 = (uintptr_t)base & ~(uintptr_t)(pg - 1);
                const uintptr_t a1 = ((uintptr_t)base + tab_bytes + pg - 1) & ~(uintptr_t)(pg - 1);
                if (a1 > a0) {
                    madvise((void *)a0, a1 - a0, MADV_DONTNEED);
                }
            }
        }
        q4x_.engram_misses_ += total;
    } else {
        const uint32_t type = q4_model(m).ple_table.type;
        const size_t rb = quant_row_bytes(type, hd);
        const uint32_t cap_mask = (uint32_t)(q4x_.engram_cap_ - 1);
        const size_t row_floats = (size_t)hd;
        int * const tags = q4x_.engram_tag_.data();
        const float * const rows = q4x_.engram_row_.data();
        float * const dst0 = q4x_.q4_ple_emb_;
        const int total = n_tok * n_heads;
        const int32_t * const ip = idx.data();
        size_t hits = 0, misses = 0;
        bool gathered = false;
        static const int hit_thr_env = si::env::i32("PF_Q4_PLE_HIT_THREADS", 8);
        const int nthr = hit_thr_env < 1 ? 1 : (hit_thr_env > 16 ? 16 : hit_thr_env);
        if (nthr > 1 && total >= 512) {
            // Optimistic read-only parallel gather: on a warm cache every row is
            // a copy from engram_row_ and the cache is never written, so each
            // thread can copy its disjoint output rows in parallel.  Any miss
            // disables that path and the serial pass below performs the full
            // gather + cache update (the partial hit copies are overwritten).
            std::vector<char> any_miss((size_t)nthr, 0);
            auto work = [&](int tid) {
                for (int e = tid; e < total; e += nthr) {
                    const int32_t row = ip[e];
                    const uint32_t slot = (uint32_t)row & cap_mask;
                    if (tags[slot] != row) {
                        any_miss[(size_t)tid] = 1;
                        continue;
                    }
                    const int ei = e / n_heads;
                    const int eh = e - ei * n_heads;
                    float * dst = dst0 + (size_t)ei * (size_t)n_embd + (size_t)eh * row_floats;
                    std::memcpy(dst, rows + (size_t)slot * row_floats, row_floats * sizeof(float));
                }
            };
            par(nthr, work);
            bool miss = false;
            for (char c : any_miss) {
                miss = miss || c != 0;
            }
            if (!miss) {
                hits = (size_t)total;
                gathered = true;
            }
        }
        if (!gathered) {
            // A small engram RAM tier still misses most random 16-gram rows.
            // The serial loop below then takes a page fault per miss (an mmap
            // fault holds mmap_lock, so parallel faults collapse to serial SSD
            // latency).  Resolve the shard fd and pread the miss rows in
            // parallel into a host buffer first, then let the original in-order
            // loop dequantize and update the direct-mapped cache exactly as
            // before.  PF_Q4_PLE_PREAD=0 keeps the old mmap path.
            static const bool ple_pread = si::env::i32("PF_Q4_PLE_PREAD", 1) != 0;
            std::vector<uint8_t> pbuf;
            std::vector<float> pfb;
            std::vector<int> pre_idx;
            std::vector<char> pre_ok;
            static const bool ple_pdeq = si::env::i32("PF_Q4_PLE_PARDEQ", 1) != 0;
            if (ple_pread) {
                int pfd = -1;
                off_t pbase_file = 0;
                for (const auto & sh : m.gguf.shards) {
                    const uintptr_t sb = (uintptr_t)sh.base, se = sb + sh.size;
                    const uintptr_t bp = (uintptr_t)base;
                    if (bp >= sb && bp < se) {
                        pfd = sh.fd;
                        pbase_file = (off_t)(bp - sb);
                        break;
                    }
                }
                pre_idx.assign((size_t)total, -1);
                std::vector<int> miss_e;
                // Warm pages are faster through the mmap (no syscall copy); only
                // rows with a non-resident page are queued for the parallel
                // pread.  mincore on the row's page range is a few hundred ns.
                auto row_resident = [&](int32_t row) -> bool {
                    const uintptr_t a0 = (uintptr_t)(base + (size_t)row * rb) & ~(uintptr_t)4095;
                    const uintptr_t a1 = ((uintptr_t)(base + (size_t)(row + 1) * rb) + 4095) & ~(uintptr_t)4095;
                    const size_t np = (size_t)((a1 - a0) >> 12);
                    if (np == 0) {
                        return true;
                    }
                    unsigned char stack_mv[8];
                    std::vector<unsigned char> heap_mv;
                    unsigned char * mv = stack_mv;
                    if (np > sizeof(stack_mv)) {
                        heap_mv.resize(np);
                        mv = heap_mv.data();
                    }
                    if (mincore((void *)a0, np * 4096, mv) != 0) {
                        return false;
                    }
                    for (size_t i = 0; i < np; i++) {
                        if ((mv[i] & 1) == 0) {
                            return false;
                        }
                    }
                    return true;
                };
                // mincore per miss costs ~80 us (mmap_lock) and was the
                // dominant PLE gather cost (1.0 s of a 1.0 s 1024-token gather).
                // Queue every cache miss for the parallel pread instead: a
                // cached page is a cheap copy, and a cold page is already
                // handled in parallel.  PF_Q4_PLE_MINCORE=1 restores the old
                // resident-page filter for A/B.
                static const bool ple_mincore = si::env::i32("PF_Q4_PLE_MINCORE", 0) != 0;
                for (int e = 0; e < total; e++) {
                    const int32_t row = ip[e];
                    const uint32_t slot = (uint32_t)row & cap_mask;
                    if (tags[slot] != row && pfd >= 0 && (!ple_mincore || !row_resident(row))) {
                        pre_idx[(size_t)e] = (int)miss_e.size();
                        miss_e.push_back(e);
                    }
                }
                if (pfd >= 0 && !miss_e.empty()) {
                    pbuf.resize((size_t)miss_e.size() * rb);
                    if (ple_pdeq) {
                        pfb.resize((size_t)miss_e.size() * row_floats);
                    }
                    pre_ok.assign(miss_e.size(), 0);
                    int nthr = si::env::i32("PF_Q4_PLE_THREADS", 128);
                    static const int ple_max_thr = si::env::i32("PF_Q4_PLE_MAX_THREADS", 128);
                    if (nthr < 1) nthr = 1;
                    if (nthr > ple_max_thr) nthr = ple_max_thr;
                    if (nthr > (int)miss_e.size()) nthr = (int)miss_e.size();
                    auto work = [&](int tid) {
                        for (int k = tid; k < (int)miss_e.size(); k += nthr) {
                            const int32_t row = ip[miss_e[(size_t)k]];
                            if (pread(pfd, pbuf.data() + (size_t)k * rb, rb,
                                      pbase_file + (off_t)((size_t)row * rb)) == (ssize_t)rb) {
                                if (ple_pdeq) {
                                    dequantize_row(type, (const char *)(pbuf.data() + (size_t)k * rb),
                                                   pfb.data() + (size_t)k * row_floats, (int)row_floats);
                                }
                                pre_ok[(size_t)k] = 1;
                            }
                        }
                    };
                    par(nthr, work);
                }
            }
            for (int e = 0; e < total; e++) {
                const int32_t row = ip[e];
                const uint32_t slot = (uint32_t)row & cap_mask;
                const int ei = e / n_heads;
                const int eh = e - ei * n_heads;
                float * dst = dst0 + (size_t)ei * (size_t)n_embd + (size_t)eh * row_floats;
                if (tags[slot] == row) {
                    std::memcpy(dst, rows + (size_t)slot * row_floats, row_floats * sizeof(float));
                    hits++;
                } else {
                    const char * src = base + (size_t)row * rb;
                    const int pk = pre_idx.empty() ? -1 : pre_idx[(size_t)e];
                    if (pk >= 0 && (size_t)pk < pre_ok.size() && pre_ok[(size_t)pk]) {
                        if (ple_pdeq && !pfb.empty()) {
                            std::memcpy(dst, pfb.data() + (size_t)pk * row_floats,
                                        row_floats * sizeof(float));
                        } else {
                            dequantize_row(type, (const char *)(pbuf.data() + (size_t)pk * rb), dst, hd);
                        }
                    } else {
                        dequantize_row(type, src, dst, hd);
                    }
                    if (dontneed) {
                        const size_t pg = 4096;
                        const size_t a0 = (size_t)src & ~(pg - 1);
                        const size_t a1 = ((size_t)src + rb + pg - 1) & ~(pg - 1);
                        madvise((void *)a0, a1 - a0, MADV_DONTNEED);
                    }
                    std::memcpy(q4x_.engram_row_.data() + (size_t)slot * row_floats, dst,
                                row_floats * sizeof(float));
                    tags[slot] = row;
                    misses++;
                }
            }
        }
        q4x_.engram_hits_ += hits;
        q4x_.engram_misses_ += misses;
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
