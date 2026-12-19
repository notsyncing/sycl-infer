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

#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace si {

// The 16-gram gather used to be inline in the layer loop, but a replayed
// command graph cannot carry host work: the conv kernel is recorded reading
// q4_ple_emb_ by pointer, so the host refreshes it before each replay.
void engine::q4_ple_gather(int dev, int n_tok, int mode) {
    (void)dev;
    const hparams & hp = m.hp;
    const step_info * inf = d_info;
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
        int nthr = si::env::i32("PF_Q4_PLE_THREADS", 16);
        if (nthr < 1) nthr = 1;
        if (nthr > 16) nthr = 16;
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
        auto work = [&](int tid) {
            std::vector<uint8_t> rbuf(pfd >= 0 ? rb : 0);
            for (size_t e = (size_t)tid; e < total; e += (size_t)nthr) {
                const int i = (int)(e / (size_t)n_heads);
                const int h = (int)(e - (size_t)i * (size_t)n_heads);
                const int32_t row = idx[(size_t)i * n_heads + h];
                const char * src = base + (size_t)row * rb;
                float * dst = q4x_.q4_ple_emb_ + (size_t)i * n_embd + (size_t)h * (size_t)hd;
                if (pfd >= 0 &&
                    pread(pfd, rbuf.data(), rb, pbase_file + (off_t)((size_t)row * rb)) == (ssize_t)rb) {
                    dequantize_row(q4_model(m).ple_table.type, (const char *)rbuf.data(), dst, hd);
                } else {
                    dequantize_row(q4_model(m).ple_table.type, src, dst, hd);
                }
            }
        };
        if (nthr == 1) {
            work(0);
        } else {
            std::vector<std::thread> th;
            th.reserve((size_t)nthr);
            for (int t = 1; t < nthr; t++) th.emplace_back(work, t);
            work(0);
            for (auto & x : th) x.join();
        }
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
        for (int i = 0; i < n_tok; i++) {
            for (int h = 0; h < n_heads; h++) {
                const int32_t row = idx[(size_t)i * n_heads + h];
                const size_t rb = quant_row_bytes(q4_model(m).ple_table.type, hd);
                const char * src = base + (size_t)row * rb;
                float * dst = q4x_.q4_ple_emb_ + (size_t)i * n_embd + (size_t)h * (size_t)hd;
                const uint32_t slot = (uint32_t)row & (uint32_t)(q4x_.engram_cap_ - 1);
                if (q4x_.engram_tag_[slot] == row) {
                    std::memcpy(dst, q4x_.engram_row_.data() + (size_t)slot * (size_t)hd,
                                (size_t)hd * sizeof(float));
                    q4x_.engram_hits_++;
                } else {
                    dequantize_row(q4_model(m).ple_table.type, src, dst, hd);
                    if (dontneed) {
                        const size_t pg = 4096;
                        const size_t a0 = (size_t)src & ~(pg - 1);
                        const size_t a1 = ((size_t)src + rb + pg - 1) & ~(pg - 1);
                        madvise((void *)a0, a1 - a0, MADV_DONTNEED);
                    }
                    std::memcpy(q4x_.engram_row_.data() + (size_t)slot * (size_t)hd, dst,
                                (size_t)hd * sizeof(float));
                    q4x_.engram_tag_[slot] = row;
                    q4x_.engram_misses_++;
                }
            }
        }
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
