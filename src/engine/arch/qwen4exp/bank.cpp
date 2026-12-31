#include "log.h"

// qwen4exp expert bank / pinned-source / upload lifecycle.
//
// The routed-expert bank, the pinned host source for its planes, the LRU upload
// ring and the hot-set calibration live in the model's own translation unit so
// forward.cpp stays focused on the layer walk.  Everything below drives the
// same qwen4exp_state fields and engine devices the forward does.
#include "engine.h"
#include "arch/qwen4exp/accessors.h"
#include "arch/qwen4exp/hparams.h"
#include "common/env.h"
#include "common/quant.h"
#include "common/w4.h"
#include "backend/cpu/cpu_types.h"
#include "device/device_profile.h"
#include "device/h2d_probe.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <numeric>
#include <stdexcept>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace si {

namespace {

// ---- pinned expert source: direct, parallel file reads -------------------
//
// q4_alloc_banks copies 69.8 GiB out of the GGUF mmap into pinned host USM
// with one std::memcpy per expert plane (one host thread, ~141 serial copies).
// On a cold page cache that memcpy *is* the whole disk pass and it dominates
// startup.  The split GGUF knows each tensor's shard fd and file offset
// (tensor.data minus that shard's base), so the same bytes can be pread()ed
// straight into the pinned destination, divided over a few workers.  A range
// that is not wholly inside one shard is never read from the reservation's
// PROT_NONE gaps: the caller falls back to memcpy for it.
bool gguf_shard_range(const gguf_file & g, const void * p, size_t n, int & fd, off_t & off) {
    const uintptr_t s = (uintptr_t)p;
    if (!p || n == 0) {
        return false;
    }
    for (const gguf_file::shard_t & sh : g.shards) {
        const uintptr_t b = (uintptr_t)sh.base;
        if (!sh.base) {
            continue;
        }
        if (s >= b && s - b <= sh.size && n <= sh.size - (s - b)) {
            fd = sh.fd;
            off = (off_t)(s - b);
            return fd >= 0;
        }
    }
    return false;
}

// pread [off, off+n) from one fd into dst over `nw` disjoint slices.  Returns
// false on any short/error read so the caller can fall back to a full memcpy
// (the destination is simply overwritten again).  Pinned USM is ordinary
// memory to pread; the pages are already locked, so there are no faults.
bool parallel_pread(int fd, off_t off, void * dst, size_t n, int nw) {
    if (!dst || n == 0) {
        return true;
    }
    if (fd < 0) {
        return false;
    }
    // SEQUENTIAL widens the kernel's readahead window so the workers' disjoint
    // slices become large requests rather than 4 KiB probes.
    const off_t pg = 4096;
    const off_t aoff = off & ~(pg - 1);
    const size_t alen = n + (size_t)(off - aoff);
    posix_fadvise(fd, aoff, (off_t)alen, POSIX_FADV_SEQUENTIAL);
    auto run = [&](int w, std::atomic<int> * fail) {
        const size_t chunk = (n + (size_t)nw - 1) / (size_t)nw;
        size_t a = chunk * (size_t)w;
        size_t b = std::min(n, a + chunk);
        uint8_t * d = (uint8_t *)dst;
        while (a < b) {
            if (fail->load(std::memory_order_relaxed)) {
                return;
            }
            const ssize_t r = pread(fd, d + a, b - a, off + (off_t)a);
            if (r < 0) {
                if (errno == EINTR) {
                    continue;
                }
                fail->store(1, std::memory_order_relaxed);
                return;
            }
            if (r == 0) {
                fail->store(1, std::memory_order_relaxed); // short file
                return;
            }
            a += (size_t)r;
        }
    };
    std::atomic<int> fail{0};
    if (nw <= 1 || n < (8u << 20)) {
        run(0, &fail);
        return fail.load() == 0;
    }
    std::vector<std::thread> th;
    th.reserve((size_t)nw - 1);
    for (int w = 0; w < nw - 1; w++) {
        th.emplace_back(run, w, &fail);
    }
    run(nw - 1, &fail);
    for (auto & t : th) {
        t.join();
    }
    return fail.load() == 0;
}
} // namespace

// The routed down bank's symmetric int8 store (per-32 scale).  Q5_1's block is
// not a K-quant superblock and K=640 is not a 256 multiple, so the K-quant int8
// GEMM cannot consume it; the host FFN path and the PF_Q4_CPU_MISS / PF_Q4_FFCMP
// diagnostics read this instead.
//
// It used to be built for EVERY layer at startup, unconditionally: 42.2 GiB and
// 112.8 s on the 2x A770 box, for a store only the layers that do NOT run in the
// VRAM bank ever read (one layer - layer 2 - in the recommended all-GPU config).
// The per-layer cost is 943.7 MB and ~2.3 s, so the selective build below is the
// difference between a 2 minute and a 2 second startup.
void engine::q4_build_down_i8() {
    const hparams & hp = m.hp;
    if (hp.n_expert <= 0) {
        return;
    }
    const char * em0 = si::env::str("PF_Q4_MIRROR");
    const bool mirror_mode = (em0 && em0[0] == '1') && moe_cfg_.vram_mb == 0;
    // PF_Q4_FFCMP is the banked layer's output oracle and its reference reads
    // this store, so an oracle run needs it for every layer.  A/B:
    // PF_Q4_DOWN_I8_ALL=1.
    const bool eager = si::env::flag("PF_Q4_DOWN_I8_ALL") || si::env::str("PF_Q4_FFCMP") != nullptr
                       // i32, not str: the consumer at the decode's CPU-miss
                       // path is `i32("PF_Q4_CPU_MISS", 0)`, so an explicit
                       // `PF_Q4_CPU_MISS=0` must not force the full store.
                       || si::env::i32("PF_Q4_CPU_MISS", 0) != 0;
    const double c0 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    size_t bytes = 0;
    int nlayers = 0;
    for (int il = 0; il < hp.n_layer; il++) {
        layer_t & L = m.layers[(size_t)il];
        qwen4exp_layer & X = q4_layer(L);
        if (X.down_i8 || L.moe.down_exps.E <= 0) {
            continue;
        }
        const int d = multi_dev ? layer_dev_[(size_t)il] : 0;
        const bool host_layer = !multi_dev || d < 0 || dev_kind_[(size_t)d] == 1;
        if (mirror_mode && !host_layer) {
            continue; // GPU layers read the pinned mirror; no int8 down store
        }
        // A banked layer computes its routed FFN on the card in both modes
        // (the Q5_K prefill path was folded into the bank in round 8), so a
        // banked layer never reads this host int8 store unless a diagnostic /
        // host-fallback knob (`eager`) explicitly asks for it.  Keeping the
        // old `decode_only_bank` exemption built 8 layers (2.2 GiB host RAM,
        // ~2.1 s startup) that the default run never touched.
        if (!eager && il < (int)q4x_.q4_bank_layer_.size() && q4x_.q4_bank_layer_[(size_t)il].g
            && (q4x_.q4_bank_layer_[(size_t)il].u4_down
                || (q4x_.q4_hot_ && q4x_.q4_hot_ready_))) {
            continue;
        }
        const int E = L.moe.down_exps.E, N = L.moe.down_exps.N, K = L.moe.down_exps.K;
        const size_t nb = (size_t)E * N * K;
        uint8_t * d8 = (uint8_t *)std::malloc(nb);
        float * ds = (float *)std::malloc((size_t)E * N * (K / 32) * sizeof(float));
        if (!d8 || !ds) {
            throw std::runtime_error("qwen4exp: down int8 conversion allocation failed");
        }
        cpu_q4_convert_down(L.moe.down_exps.data, L.moe.down_exps.type, K, N, E, L.moe.down_exps.plane_bytes, d8, ds);
        X.down_i8 = d8;
        X.down_sc = ds;
        X.down_i8_K = K;
        X.down_i8_N = N;
        X.down_i8_E = E;
        q4x_.q4_owned_.push_back(d8);
        q4x_.q4_owned_.push_back(ds);
        bytes += nb + (size_t)E * N * (K / 32) * sizeof(float);
        nlayers++;
    }
    const double c1 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    si::logf("[q4] down int8 store: %d layer(s), %.1f GiB in %.1f s\n", nlayers,
            (double)bytes / (1024.0 * 1024.0 * 1024.0), c1 - c0);

    // Prefill K-quant down int8 store: signed int8 values with one f16 scale per
    // 32-value group, sized [E][N*K values][ng*N scales].  It sits beside the
    // raw down bank (decode still reads the raw layout); the DPAS prefill
    // kernel reads it directly, skipping the Q5_K/Q6_K bit decode and the
    // half-zero second DPAS (measured Q6_K 2.04 -> 0.74 ms/layer, Q5_K
    // 1.12 -> 0.78 ms/layer standalone).
    // Measured on 2xA770 (raw gate/up bank + native Q6 down): the store only
    // fits ~4 layers at 512k (1088 MiB) and ~1 at 1M (272 MiB), and at that
    // capacity the fused raw/native prefill path matches it within run noise
    // (final A/B 512k cold 3744.1 vs 3748.9 tok/s, warm 6868 vs 6721; no-store
    // frees 1088 MiB and avoids the lossy per-32 int8 re-quantization). At
    // short/mid context many more layers fit (12 at 8k, +1.5% cold prefill), so
    // the default stays on there.
    // PF_Q4_DN_I8=0/1 always overrides.
    const char * dn_i8_env = si::env::str("PF_Q4_DN_I8");
    const bool dn_i8_dev_on = dn_i8_env != nullptr ? (std::atoi(dn_i8_env) != 0) : (max_seq < 262144);
    if (dn_i8_dev_on && hp.n_expert > 0 && q4x_.q4_bank_layer_.size() >= (size_t)hp.n_layer) {
        const long cap_mb = (long)si::env::i32("PF_Q4_DN_I8_MB", 0);
        const size_t reserve_b =
                (size_t)std::max(0, si::env::i32("PF_Q4_DN_I8_RESERVE_MB", 512)) * 1048576ull;
        // The split LM-head half and the model-owned MTP draft state are now
        // allocated BEFORE this store (q4_alloc prewarms them), so their real
        // footprint is already reflected in `avail` and no blanket MTP reserve
        // is needed.  The old 1800 MiB draft reserve starved the down-int8
        // store from 18 to 9 layers at 512 (14 -> 5 at 64k) and inflated KV
        // bytes/token.  PF_Q4_MTP_MEM_RESERVE_MB remains as an A/B override.
        const size_t mtp_reserve_b =
                (mtp.mtp_on ? (size_t)std::max(0, si::env::i32("PF_Q4_MTP_MEM_RESERVE_MB", 0)) : 0)
                * 1048576ull;
        const int ndev = multi_dev ? (int)backends_.size() : 1;
        std::vector<size_t> avail((size_t)ndev, 0);
        std::vector<int> avail_ok((size_t)ndev, 0);
        for (int d = 0; d < ndev; d++) {
            if (multi_dev && d < (int)dev_kind_.size() && dev_kind_[(size_t)d] == 1) {
                continue;
            }
            try {
                sycl::device dv = dev_queue(d).get_device();
                uint64_t fb = 0;
                if (dv.has(sycl::aspect::ext_intel_free_memory)) {
                    fb = dv.get_info<sycl::ext::intel::info::device::free_memory>();
                }
                if (fb) {
                    avail[(size_t)d] = (size_t)fb;
                    avail_ok[(size_t)d] = 1;
                }
            } catch (...) {
            }
        }
        const double d0 = std::chrono::duration<double>(
                                  std::chrono::steady_clock::now().time_since_epoch())
                                  .count();
        size_t dev_bytes = 0;
        int nconv = 0;
        for (int il = hp.n_layer - 1; il >= 0; il--) {
            layer_t & L = m.layers[(size_t)il];
            const moe_wt & T = L.moe.down_exps;
            if (!T.ok() || (T.type != 13 && T.type != 14) || T.K != hp.n_ff_exp || T.N != hp.n_embd ||
                (T.K % 32) != 0 || T.E <= 0) {
                continue;
            }
            const int d = multi_dev ? layer_dev_[(size_t)il] : 0;
            if (d < 0 || d >= ndev ||
                (multi_dev && d < (int)dev_kind_.size() && dev_kind_[(size_t)d] == 1)) {
                continue;
            }
            qwen4exp_state::q4_bank_t & b = q4x_.q4_bank_layer_[(size_t)il];
            if (!b.d || b.d_i8 || b.u4_down) {
                continue;
            }
            const int E = T.E, N = T.N, K = T.K;
            const int ng = K / 32;
            const size_t vb = (size_t)N * (size_t)K;
            const size_t sb = (size_t)ng * (size_t)N * 2;
            const size_t gp = vb + sb;
            const size_t nbytes = (size_t)E * gp;
            if (cap_mb > 0 && (int64_t)(dev_bytes + nbytes) > (int64_t)cap_mb * 1048576LL) {
                continue;
            }
            size_t rsv = reserve_b;
            if (mtp_reserve_b > 0) {
                const bool draft_dev = d == (multi_dev ? mtp.mtp_dev : 0);
                if (draft_dev) {
                    rsv += mtp_reserve_b;
                }
            }
            if (!avail_ok[(size_t)d] || avail[(size_t)d] < nbytes + rsv) {
                continue;
            }
            sycl::queue & qd = dev_queue(d);
            std::vector<uint8_t> qtmp((size_t)E * vb);
            std::vector<float> scf((size_t)E * (size_t)N * (size_t)ng);
            cpu_q4_convert_down(T.data, T.type, K, N, E, T.plane_bytes, qtmp.data(), scf.data());
            std::vector<uint8_t> out(nbytes);
            const int nth = 8;
            std::vector<std::thread> th;
            th.reserve((size_t)nth);
            for (int w = 0; w < nth; w++) {
                th.emplace_back([&, w] {
                    for (int e = w; e < E; e += nth) {
                        uint8_t * dst = out.data() + (size_t)e * gp;
                        const uint8_t * src = qtmp.data() + (size_t)e * vb;
                        for (size_t i = 0; i < vb; i++) {
                            dst[i] = (uint8_t)(src[i] ^ 0x80u);
                        }
                        uint16_t * sp = (uint16_t *)(dst + vb);
                        for (int n = 0; n < N; n++) {
                            const float * sr =
                                    scf.data() + ((size_t)e * (size_t)N + (size_t)n) * (size_t)ng;
                            for (int g = 0; g < ng; g++) {
                                sp[(size_t)g * (size_t)N + (size_t)n] = ggml_float_to_half(sr[g]);
                            }
                        }
                    }
                });
            }
            for (auto & x : th) {
                x.join();
            }
            void * devp = sycl::malloc_device(nbytes, qd);
            if (!devp) {
                continue;
            }
            qd.memcpy(devp, out.data(), nbytes).wait();
            b.d_i8 = devp;
            b.sd_i8 = gp;
            dev_bytes += nbytes;
            avail[(size_t)d] -= nbytes;
            nconv++;
        }
        if (nconv) {
            const double d1 = std::chrono::duration<double>(
                                      std::chrono::steady_clock::now().time_since_epoch())
                                      .count();
            si::logf("[q4] prefill down int8 store: %d Q5_K/Q6_K layer(s), %.1f MiB device in %.1f s\n",
                    nconv, (double)dev_bytes / (1024.0 * 1024.0), d1 - d0);
        }
    }
}

// ---------------------------------------------------------------------------
// LRU expert upload through a pinned staging ring.
//
// WHY.  A q.memcpy whose source is not USM makes this backend block the calling
// thread until the whole in-order queue drains: measured on the A770, a 1 MB
// copy behind a kernel costs 1.7 ms of host time against 0.016 ms when the
// source is pinned.  The LRU's source is the GGUF mmap, so each of an expert's
// three planes paid that rendezvous on top of a ~2 GB/s copy - PF_Q4_HOT_TIME
// prices it at 1.43 ms per expert, i.e. 225 MB and 112 ms of a decode token at
// --moe-vram-mb 20000 (the largest single item in the FFN section, larger than
// gate/up and down together).
//
// The ring keeps the ordering exactly as it was: the device copy is still
// enqueued on the layer's own in-order queue, before the kernels that read the
// bank, and the slot map copy that follows it is ordered the same way.  What
// changes is only that a plain host memcpy into pinned memory happens instead
// of a pageable device copy, so the host can go on enqueuing (measured 39 ms
// of host time for a token's 223 MB against 112 ms before).  A ring slot is
// reused only after its copy has completed, which paces the host against the
// device instead of idling it.
//
// PF_Q4_STAGE=0 restores the direct pageable copies for the A/B.
// ---------------------------------------------------------------------------
void engine::q4_upload_init(int nd, size_t max_plane) {
    static const bool stage_off = si::env::i32("PF_Q4_STAGE", 1) == 0;
    if (stage_off || nd <= 0 || max_plane == 0) {
        return;
    }
    // 32 slots is ~5 decode layers of misses at the measured 6.3 copies/layer,
    // so the host can stay that far ahead of the device without ever stalling
    // on a copy it issued for a layer that is still queued.  The count is the
    // card's measured default (profile.moe.upload_ring); a profile that says 0
    // disables the ring and leaves the direct pageable copies.  The ring slot
    // count and staging stride are single globals shared by every device in the
    // partition, so a heterogeneous --layer-map takes the minimum across the
    // devices (the slowest/smallest card sets the budget; 0 disables it).
    int ring = 0;
    for (int d = 0; d < nd; d++) {
        const int r = si::dev::for_queue(dev_queue(d)).moe.upload_ring;
        if (r <= 0) {
            ring = 0;
            break;
        }
        if (d == 0 || r < ring) {
            ring = r;
        }
    }
    if (ring <= 0) {
        return;
    }
    q4x_.q4_up_slots_ = ring;
    q4x_.q4_up_stride_ = ((max_plane + 4095) / 4096) * 4096;
    const size_t bytes = (size_t)q4x_.q4_up_slots_ * q4x_.q4_up_stride_;
    q4x_.q4_up_stage_.assign((size_t)nd, nullptr);
    q4x_.q4_up_next_.assign((size_t)nd, 0);
    q4x_.q4_up_ev_.assign((size_t)nd * (size_t)q4x_.q4_up_slots_, sycl::event());
    q4x_.q4_up_live_.assign((size_t)nd * (size_t)q4x_.q4_up_slots_, 0);
    for (int d = 0; d < nd; d++) {
        if (multi_dev && d < (int)dev_kind_.size() && dev_kind_[(size_t)d] == 1) {
            continue; // a cpu partition owns no bank
        }
        char * p = (char *)sycl::malloc_host(bytes, dev_queue(d));
        if (!p) {
            si::logf("[q4] upload staging: %.1f MB pinned allocation failed; using direct copies\n",
                    (double)bytes / (1024.0 * 1024.0));
            for (int e = 0; e < d; e++) {
                if (q4x_.q4_up_stage_[(size_t)e]) {
                    sycl::free(q4x_.q4_up_stage_[(size_t)e], dev_queue(e));
                }
            }
            q4x_.q4_up_stage_.clear();
            q4x_.q4_up_ev_.clear();
            q4x_.q4_up_live_.clear();
            q4x_.q4_up_slots_ = 0;
            return;
        }
        q4x_.q4_up_stage_[(size_t)d] = p;
    }
    q4x_.q4_up_q_.resize((size_t)nd);
    q4x_.q4_up_last_ev_.assign((size_t)nd, sycl::event());
    q4x_.q4_up_last_live_.assign((size_t)nd, 0);
    for (int d = 0; d < nd; d++) {
        if (multi_dev && d < (int)dev_kind_.size() && dev_kind_[(size_t)d] == 1) {
            continue;
        }
        // Same context as the compute queue: the pinned staging USM belongs
        // to it, and the bank pointers the copy writes are allocated from it.
        sycl::queue & qd = dev_queue(d);
        // Profiling only for the PF_Q4_UPSTAT diagnostic: this is the queue every
        // expert-plane copy in the decode rides, and timestamps on it buy
        // nothing when nobody reads them.
        static const bool upstat_prof = si::env::flag("PF_Q4_UPSTAT");
        const sycl::property_list upq_props =
            upstat_prof ? sycl::property_list{sycl::property::queue::in_order(),
                                              sycl::property::queue::enable_profiling{}}
                        : sycl::property_list{sycl::property::queue::in_order()};
        q4x_.q4_up_q_[(size_t)d] =
            std::make_unique<sycl::queue>(qd.get_context(), qd.get_device(), upq_props);
    }
    si::logf("[q4] upload staging: %d x %.2f MB pinned per device (async copy queue)\n", q4x_.q4_up_slots_,
            (double)q4x_.q4_up_stride_ / (1024.0 * 1024.0));
}

void engine::q4_upload_impl(int dev, sycl::queue & q, void * dst, const void * src, size_t n, bool async,
                            bool pinned) {
    static const bool upstat = si::env::flag("PF_Q4_UPSTAT");
    if (pinned) {
        // The source is a pinned host mirror: the device copy can read it
        // directly, so there is no staging memcpy at all.  This is the whole
        // point of PF_Q4_PIN_SRC - the 4.6 s of per-prefill host memcpy was
        // the largest single cost after the five host-expert layers.
        const auto c0 = upstat ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
        const sycl::event ev = q.memcpy(dst, src, n);
        if (async && dev >= 0 && dev < (int)q4x_.q4_up_last_ev_.size()) {
            q4x_.q4_up_last_ev_[(size_t)dev] = ev;
            q4x_.q4_up_last_live_[(size_t)dev] = 1;
        }
        if (upstat) {
            const auto c1 = std::chrono::steady_clock::now();
            q4x_.q4_up_enq_ms_ += std::chrono::duration<double, std::milli>(c1 - c0).count();
            q4x_.q4_up_bytes_ += n;
            q4x_.q4_up_calls_++;
            q4x_.q4_up_prof_.push_back(ev);
        }
        return;
    }
    if (q4x_.q4_up_slots_ <= 0 || dev < 0 || dev >= (int)q4x_.q4_up_stage_.size() || !q4x_.q4_up_stage_[(size_t)dev]
        || n > q4x_.q4_up_stride_) {
        const sycl::event ev = q.memcpy(dst, src, n);
        if (async && dev >= 0 && dev < (int)q4x_.q4_up_last_ev_.size()) {
            q4x_.q4_up_last_ev_[(size_t)dev] = ev;
            q4x_.q4_up_last_live_[(size_t)dev] = 1;
        }
        return;
    }
    int & nx = q4x_.q4_up_next_[(size_t)dev];
    const int slot = nx;
    nx = (nx + 1) % q4x_.q4_up_slots_;
    const size_t idx = (size_t)dev * (size_t)q4x_.q4_up_slots_ + (size_t)slot;
    if (q4x_.q4_up_live_[idx]) {
        const auto t0 = std::chrono::steady_clock::now();
        q4x_.q4_up_ev_[idx].wait();
        q4x_.q4_up_wait_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        q4x_.q4_up_live_[idx] = 0;
    }
    char * st = q4x_.q4_up_stage_[(size_t)dev] + (size_t)slot * q4x_.q4_up_stride_;
    const auto c0 = upstat ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
    std::memcpy(st, src, n);
    // Streamed fill on a shared-memory iGPU (Arc 140V): the source is the GGUF
    // mmap; reading it here faults its pages in, and across the bank fill that
    // would hold every expert plane twice (mmap page cache + the device copy)
    // in the one RAM pool, so the full-residency fill OOMs.  The pinned ring
    // slot now holds the bytes and the H2D reads the ring, not src, so drop the
    // mmap source page(s) immediately: the fill stays ~ring-sized.  Range-checked
    // to the GGUF reservation so a non-mmap source is never DONTNEED'd.
    if (si::env::i32("PF_Q4_STREAM_SRC", 1) != 0 && m.gguf.map_base) {
        const size_t sb = (size_t)src, mb = (size_t)m.gguf.map_base, me = mb + m.gguf.map_size;
        if (sb >= mb && sb + n <= me) {
            const size_t pg = 4096;
            const size_t a0 = sb & ~(pg - 1);
            const size_t a1 = (sb + n + pg - 1) & ~(pg - 1);
            madvise((void *)a0, a1 - a0, MADV_DONTNEED);
        }
    }
    const auto c1 = upstat ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
    q4x_.q4_up_ev_[idx] = q.memcpy(dst, st, n);
    if (async && dev >= 0 && dev < (int)q4x_.q4_up_last_ev_.size()) {
        q4x_.q4_up_last_ev_[(size_t)dev] = q4x_.q4_up_ev_[idx];
        q4x_.q4_up_last_live_[(size_t)dev] = 1;
    }
    if (upstat) {
        const auto c2 = std::chrono::steady_clock::now();
        q4x_.q4_up_copy_ms_ += std::chrono::duration<double, std::milli>(c1 - c0).count();
        q4x_.q4_up_enq_ms_ += std::chrono::duration<double, std::milli>(c2 - c1).count();
        q4x_.q4_up_bytes_ += n;
        q4x_.q4_up_calls_++;
        q4x_.q4_up_prof_.push_back(q4x_.q4_up_ev_[idx]);
    }
    q4x_.q4_up_live_[idx] = 1;
}

void engine::q4_upload(int dev, void * dst, const void * src, size_t n, bool pinned) {
    q4_upload_impl(dev, dev_queue(dev), dst, src, n, false, pinned);
}

void engine::q4_upload_async(int dev, void * dst, const void * src, size_t n, bool pinned) {
    sycl::queue * qc = (dev >= 0 && dev < (int)q4x_.q4_up_q_.size()) ? q4x_.q4_up_q_[(size_t)dev].get() : nullptr;
    q4_upload_impl(dev, qc ? *qc : dev_queue(dev), dst, src, n, true, pinned);
}

// Move whole layers' routed banks into VRAM, up to --moe-vram-mb per device.
// A banked layer runs its entire MoE on the card (all experts resident), so it
// needs no host expert traffic and no mixed/ids round trip; the layers that do
// not fit stay on the host.  Unlike the ncmoe slot map, this is a real bank:
// the kernels read `bank + slot*plane_bytes` from device memory.
// Fused gate+up u4/cb4 plane (one expert), matching the full-resident bank's
// layout (setup_moe_u4_bank's pack_fused): vals [2N][K/2] with gate rows then up
// rows, then one f16 scale plane [K/G][2N] and one f16 off plane of the same
// shape, each group's N gate entries followed by its N up entries.  The grouped
// u4 GEMM and the u4 GEMV read exactly this layout.
static size_t q4_fused_plane_bytes(int K, int N) {
    const size_t G = (size_t)si::w4_group();
    const size_t vb = (size_t)N * (size_t)(K / 2);
    const size_t ng = G ? (size_t)K / G : 0;
    return 2 * vb + 8 * ng * (size_t)N;
}

static bool q4_pack_fused(uint32_t type, const void * gsrc, const void * usrc, int K, int N, bool cb4, void * dst) {
    const int G = si::w4_group();
    if (G <= 0 || (K % G) != 0) {
        return false;
    }
    const int ng = K / G;
    const size_t vb = (size_t)N * (size_t)(K / 2);
    uint8_t * d = (uint8_t *)dst;
    uint16_t * sc = reinterpret_cast<uint16_t *>(d + 2 * vb);
    uint16_t * of = sc + (size_t)ng * (size_t)(2 * N);
    if (cb4) {
        si::cb4t cg, cu;
        if (!si::cb4_pack(type, gsrc, K, N, cg) || !si::cb4_pack(type, usrc, K, N, cu)) {
            return false;
        }
        std::memcpy(d, cg.idx.data(), vb);
        std::memcpy(d + vb, cu.idx.data(), vb);
        for (int g = 0; g < ng; g++) {
            std::memcpy(sc + (size_t)g * (2 * N), cg.scale.data() + (size_t)g * N, (size_t)N * 2);
            std::memcpy(sc + (size_t)g * (2 * N) + N, cu.scale.data() + (size_t)g * N, (size_t)N * 2);
            std::memset(of + (size_t)g * (2 * N), 0, (size_t)(2 * N) * 2); // IQ4_XS sign is in the codebook
        }
    } else {
        si::w4t sg, su;
        if (!si::w4_pack(type, gsrc, K, N, sg) || !si::w4_pack(type, usrc, K, N, su)) {
            return false;
        }
        std::memcpy(d, sg.vals.data(), vb);
        std::memcpy(d + vb, su.vals.data(), vb);
        for (int g = 0; g < ng; g++) {
            std::memcpy(sc + (size_t)g * (2 * N), sg.scale.data() + (size_t)g * N, (size_t)N * 2);
            std::memcpy(sc + (size_t)g * (2 * N) + N, su.scale.data() + (size_t)g * N, (size_t)N * 2);
            std::memcpy(of + (size_t)g * (2 * N), sg.off.data() + (size_t)g * N, (size_t)N * 2);
            std::memcpy(of + (size_t)g * (2 * N) + N, su.off.data() + (size_t)g * N, (size_t)N * 2);
        }
    }
    return true;
}

// On-demand u4 gate/up: pack the raw pinned gate+up planes into the fused u4
// slot layout on the host while staging the H2D, so the device slot holds u4
// and only the packed bytes cross PCIe.  This is the path that scales with link
// bandwidth (the fused plane is ~11% larger than the raw Q4_K gate+up for the
// 104 GiB model, so it only wins once PCIe is fast enough that the ~5x cheaper
// grouped-u4 GEMM dominates the upload).
void engine::q4_upload_u4(int dev, void * dst, const void * g, const void * u, uint32_t type, int K, int N, bool cb4,
                          bool async) {
    const size_t pl2 = q4_fused_plane_bytes(K, N);
    if (!async) {
        std::vector<uint8_t> tmp(pl2);
        if (!q4_pack_fused(type, g, u, K, N, cb4, tmp.data())) {
            return;
        }
        dev_queue(dev).memcpy(dst, tmp.data(), pl2).wait();
        return;
    }
    sycl::queue * qc = (dev >= 0 && dev < (int)q4x_.q4_up_q_.size()) ? q4x_.q4_up_q_[(size_t)dev].get() : nullptr;
    sycl::queue & q = qc ? *qc : dev_queue(dev);
    const bool have_ring = q4x_.q4_up_slots_ > 0 && dev >= 0 && dev < (int)q4x_.q4_up_stage_.size()
                           && q4x_.q4_up_stage_[(size_t)dev] && pl2 <= q4x_.q4_up_stride_;
    if (!have_ring) {
        std::vector<uint8_t> tmp(pl2);
        if (!q4_pack_fused(type, g, u, K, N, cb4, tmp.data())) {
            return;
        }
        dev_queue(dev).memcpy(dst, tmp.data(), pl2).wait();
        return;
    }
    int & nx = q4x_.q4_up_next_[(size_t)dev];
    const int slot = nx;
    nx = (nx + 1) % q4x_.q4_up_slots_;
    const size_t idx = (size_t)dev * (size_t)q4x_.q4_up_slots_ + (size_t)slot;
    if (q4x_.q4_up_live_[idx]) {
        q4x_.q4_up_ev_[idx].wait();
        q4x_.q4_up_live_[idx] = 0;
    }
    char * st = q4x_.q4_up_stage_[(size_t)dev] + (size_t)slot * q4x_.q4_up_stride_;
    if (!q4_pack_fused(type, g, u, K, N, cb4, st)) {
        return;
    }
    q4x_.q4_up_ev_[idx] = q.memcpy(dst, st, pl2);
    if (dev >= 0 && dev < (int)q4x_.q4_up_last_ev_.size()) {
        q4x_.q4_up_last_ev_[(size_t)dev] = q4x_.q4_up_ev_[idx];
        q4x_.q4_up_last_live_[(size_t)dev] = 1;
    }
    q4x_.q4_up_live_[idx] = 1;
}


// ---------------------------------------------------------------------------
// PF_Q4_U4_ALL: uniform 4-bit device store for every routed expert projection.
//
// The default bank keeps Q4_K gate/up in a lossless u4/cb4 store and leaves
// Q5_K/Q6_K gate/up and down in native blocks (with an optional prefill-only
// int8 down copy).  This builds one 4-bit plane per expert for both gate/up
// (fused [2N][K/2] + f16 step/off) and down (single [N][K/2] + f16 step/off),
// matching the existing full-resident u4/cb4 kernels:
//   * IQ4_XS/IQ4_NL tensors keep their native codebook indices (cb4, group 32);
//   * Q4_K gate/up keeps its native (step, offset) grid;
//   * other types (Q5_K/Q6_K/...) are re-quantized onto the affine 4-bit grid
//     with per-group min/max (W4 detail: common/w4.cpp pack_generic).
// Both gate/up and down are built together per device, all-or-nothing: if a
// layer cannot be packed or the bytes do not fit free memory, this returns
// false for that device and the existing bank/raw path is used unchanged.
bool engine::q4_setup_uniform_all() {
    if (!si::env::i32("PF_Q4_U4_ALL", 0)) {
        return false;
    }
    if (!mp_ || !m.hp.is_moe() || m.hp.n_expert <= 0 || cpu_mode) {
        return false;
    }
    if (si::env::i32("PF_Q4_U4_STAGE", 0) || si::env::str("PF_Q4_MIRROR") ||
        si::env::str("PF_Q4_HOT_LAYERS") || si::env::str("PF_Q4_HOT_ONLY") ||
        si::env::str("PF_Q4_BANK_LAYER") || si::env::i32("PF_Q4_NOGRP", 0) ||
        si::env::i32("PF_Q4_NOGRP_DOWN", 0) || si::env::i32("PF_Q4_NOGRP_UP", 0)) {
        return false;
    }
    {
        const char * bk = si::env::str("PF_Q4_BANK");
        if (bk && bk[0] == '0') {
            return false;
        }
    }
    if (!si::env::i32("PF_Q4_FULLRES", mp_->policy.full_residency_slotmap ? 1 : 0)) {
        return false;
    }
    const int G = si::w4_group();
    if (G != 32 && G != 64 && G != 128) {
        return false;
    }
    const hparams & hp = m.hp;
    const int nL = hp.n_layer;
    const size_t nRows = (size_t)nL + (m.mtp.moe.ok() ? 1 : 0);
    if (moe_u4_bank_.size() < nRows) {
        moe_u4_bank_.resize(nRows, 0);
        moe_u4_gplane_.resize(nRows, 0);
        moe_u4_uplane_.resize(nRows, 0);
    }
    if (moe_u4_down_bank_.size() < nRows) {
        moe_u4_down_bank_.resize(nRows, 0);
        moe_u4_dplane_.resize(nRows, 0);
    }
    auto plane_of = [&](int K, int N, size_t & vb, size_t & sb, size_t & pl) {
        vb = (size_t)N * (size_t)(K / 2);
        sb = (size_t)(K / G) * (size_t)N * 2;
        pl = vb + 2 * sb;
    };
    auto pack_kind = [&](uint32_t t, int K, int N) -> uint8_t {
        if (!t || K <= 0 || N <= 0 || (K % G) != 0) {
            return 0;
        }
        if (t == 23 || t == 20) { // IQ4_XS / IQ4_NL: native codebook at G=32
            if (G == 32 && (K % 32) == 0 && si::cb4_supported(t)) {
                return 2;
            }
            return 0;
        }
        if (t == 0 || t == 1) {
            return 0; // F32 / F16 are not routed-expert quant stores
        }
        if (quant_row_bytes(t, K) == 0) {
            return 0;
        }
        return 1;
    };
    const bool ls_fit = si::env::i32("PF_Q4_U4_ALL_LS", 0) != 0;
    auto pack_one = [&](uint32_t t, const void * src, int K, int N, uint8_t kind, si::w4t & u, si::cb4t & c) -> bool {
        if (kind == 2) {
            return si::cb4_pack(t, src, K, N, c);
        }
        if (t == 12 && si::w4_group() == 32) {
            if (si::w4_pack(t, src, K, N, u)) {
                return true;
            }
        }
        if (ls_fit) {
            return si::w4_pack_any_ls(t, src, K, N, u);
        }
        return si::w4_pack_any(t, src, K, N, u);
    };
    const bool decl_model = mp_ && mp_->policy.u4_expert_bank;
    const int nd = multi_dev ? (int)backends_.size() : 1;
    bool any = false;
    for (int dev = 0; dev < nd; dev++) {
        sycl::queue & qd = dev_queue(dev);
        const bool want = si::dev::profile_flag(qd, "PF_Q4_U4BANK",
                                                decl_model && si::dev::for_queue(qd).caps.u4_bank != 0);
        if (!want || (multi_dev && dev < (int)dev_kind_.size() && dev_kind_[(size_t)dev] == 1)) {
            continue;
        }
        // Collect this device's routed layers and validate geometry/type before
        // touching any memory: all-or-nothing per device.
        struct uni_layer {
            int il;
            uint8_t gu_kind, dn_kind;
        };
        std::vector<uni_layer> layers;
        const size_t E = (size_t)hp.n_expert;
        size_t need = 0, stage_bytes = 0;
        bool ok = true;
        for (int il = 0; il < nL; il++) {
            if (layer_dev_[(size_t)il] != dev) {
                continue;
            }
            const layer_t & L = m.layers[(size_t)il];
            const moe_t & M = L.moe;
            if (!M.ok() || M.gate_exps.E != (int32_t)E || M.up_exps.E != (int32_t)E ||
                M.down_exps.E != (int32_t)E) {
                ok = false;
                break;
            }
            if (M.gate_exps.type != M.up_exps.type ||
                M.gate_exps.K != hp.n_embd || M.gate_exps.N != hp.n_ff_exp ||
                M.up_exps.K != hp.n_embd || M.up_exps.N != hp.n_ff_exp ||
                M.down_exps.K != hp.n_ff_exp || M.down_exps.N != hp.n_embd) {
                ok = false;
                break;
            }
            // Keep this in step with forward's gate_ok/down_bankable: a uniform
            // store for a layer the dispatch will not bank would break the host
            // fallback's expectation of raw tensors.
            const uint32_t gt = M.gate_exps.type, dt = M.down_exps.type;
            const bool g_ok = (gt == 12 || gt == 23 || gt == 13 || gt == 42) &&
                              (dt == 7 || dt == 8 || dt == 13 || dt == 14 || dt == 23 || dt == 42);
            if (!g_ok) {
                ok = false;
                break;
            }
            if ((hp.n_embd % 128) != 0 || (hp.n_ff_exp % 128) != 0) {
                ok = false;
                break;
            }
            const uint8_t gu = pack_kind(M.gate_exps.type, M.gate_exps.K, M.gate_exps.N);
            const uint8_t dn = pack_kind(M.down_exps.type, M.down_exps.K, M.down_exps.N);
            if (!gu || !dn || pack_kind(M.up_exps.type, M.up_exps.K, M.up_exps.N) != gu) {
                ok = false;
                break;
            }
            size_t vbg, sbg, plg, vbd, sbd, pld;
            plane_of(M.gate_exps.K, M.gate_exps.N, vbg, sbg, plg);
            plane_of(M.down_exps.K, M.down_exps.N, vbd, sbd, pld);
            const size_t gbytes = 2 * plg * E;
            const size_t dbytes = pld * E;
            need += gbytes + dbytes;
            stage_bytes = std::max(stage_bytes, std::max(gbytes, dbytes));
            layers.push_back({il, gu, dn});
        }
        if (!ok || layers.empty() || !stage_bytes) {
            if (!layers.empty()) {
                si::logf("[moe] uniform 4-bit store (dev %d): geometry/type not uniformly packable - keeping the "
                         "default expert path\n", dev);
            }
            continue;
        }
        // Capacity: the uniform store is the complete expert residency, so no
        // separate raw hot-bank bytes are reserved for these layers.
        {
            size_t avail = 0;
            try {
                const sycl::device dv = qd.get_device();
                const uint64_t total = dv.get_info<sycl::info::device::global_mem_size>();
                uint64_t freeb = 0;
                if (dv.has(sycl::aspect::ext_intel_free_memory)) {
                    freeb = dv.get_info<sycl::ext::intel::info::device::free_memory>();
                }
                const size_t own = dev < (int)dev_used_bytes_.size() ? dev_used_bytes_[(size_t)dev] : 0;
                const size_t own_avail = total > own ? (size_t)(total - own) : 0;
                const bool clamp_on = si::dev::profile_flag(qd, "PF_Q4_BANK_CLAMP",
                                                            si::dev::for_queue(qd).caps.trust_free_mem != 0);
                avail = (freeb && clamp_on) ? (size_t)std::min<uint64_t>(freeb, own_avail) : own_avail;
            } catch (...) {
                avail = 0;
            }
            const size_t reserve =
                    (size_t)std::max(0, si::env::i32("PF_Q4_BANK_RESERVE_MB", 128)) * 1048576ull;
            if (avail && need + reserve > avail) {
                si::logf("[moe] uniform 4-bit store (dev %d): needs %.0f MiB, only %.0f MiB free after a %zu MiB "
                         "reserve - keeping the default expert path\n",
                         dev, (double)need / 1048576.0, (double)avail / 1048576.0, reserve / 1048576);
                continue;
            }
        }
        uint8_t * stage = sycl::malloc_host<uint8_t>(stage_bytes, qd);
        if (!stage) {
            si::logf("[moe] uniform 4-bit store (dev %d): %.1f MiB staging allocation failed - keeping the default "
                     "expert path\n", dev, (double)stage_bytes / 1048576.0);
            continue;
        }
        auto now = [] {
            return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        };
        const double t0 = now();
        double pack_s = 0.0, copy_s = 0.0;
        struct built {
            int il;
            uint8_t * bg;
            uint8_t * bd;
            size_t gplane, dplane;
            uint8_t gu_kind, dn_kind;
        };
        std::vector<built> done;
        bool failed = false;
        for (const uni_layer & ul : layers) {
            const layer_t & L = m.layers[(size_t)ul.il];
            const moe_t & M = L.moe;
            const int K = M.gate_exps.K, N = M.gate_exps.N;
            const int Kd = M.down_exps.K, Nd = M.down_exps.N;
            const int ng = K / G, ngd = Kd / G;
            size_t vbg, sbg, plg, vbd, sbd, pld;
            plane_of(K, N, vbg, sbg, plg);
            plane_of(Kd, Nd, vbd, sbd, pld);
            const size_t vb2 = 2 * vbg;
            const size_t sb2 = (size_t)ng * (size_t)(2 * N) * 2;
            const size_t gu_plane = vb2 + 2 * sb2;
            const size_t gu_bytes = gu_plane * E;
            const size_t dn_bytes = pld * E;
            const double p0 = now();
            // ---- fused gate/up ----
            {
                std::atomic<int> bad{0};
                const int NT = 8;
                std::vector<std::thread> th;
                th.reserve((size_t)NT);
                for (int w = 0; w < NT; w++) {
                    th.emplace_back([&, w] {
                        si::w4t sg, su;
                        si::cb4t cg, cu;
                        for (int e = w; e < (int)E; e += NT) {
                            if (bad.load(std::memory_order_relaxed)) {
                                return;
                            }
                            if (!pack_one(M.gate_exps.type, M.gate_exps.plane(e), K, N, ul.gu_kind, sg, cg) ||
                                !pack_one(M.up_exps.type, M.up_exps.plane(e), K, N, ul.gu_kind, su, cu)) {
                                bad = 1;
                                return;
                            }
                            uint8_t * d = stage + (size_t)e * gu_plane;
                            uint16_t * sc = reinterpret_cast<uint16_t *>(d + vb2);
                            uint16_t * of = sc + (size_t)ng * (size_t)(2 * N);
                            if (ul.gu_kind == 2) {
                                std::memcpy(d, cg.idx.data(), vbg);
                                std::memcpy(d + vbg, cu.idx.data(), vbg);
                                for (int g = 0; g < ng; g++) {
                                    std::memcpy(sc + (size_t)g * (2 * N), cg.scale.data() + (size_t)g * N,
                                                (size_t)N * 2);
                                    std::memcpy(sc + (size_t)g * (2 * N) + N, cu.scale.data() + (size_t)g * N,
                                                (size_t)N * 2);
                                    std::memset(of + (size_t)g * (2 * N), 0, (size_t)(2 * N) * 2);
                                }
                            } else {
                                std::memcpy(d, sg.vals.data(), vbg);
                                std::memcpy(d + vbg, su.vals.data(), vbg);
                                for (int g = 0; g < ng; g++) {
                                    std::memcpy(sc + (size_t)g * (2 * N), sg.scale.data() + (size_t)g * N,
                                                (size_t)N * 2);
                                    std::memcpy(sc + (size_t)g * (2 * N) + N, su.scale.data() + (size_t)g * N,
                                                (size_t)N * 2);
                                    std::memcpy(of + (size_t)g * (2 * N), sg.off.data() + (size_t)g * N,
                                                (size_t)N * 2);
                                    std::memcpy(of + (size_t)g * (2 * N) + N, su.off.data() + (size_t)g * N,
                                                (size_t)N * 2);
                                }
                            }
                        }
                    });
                }
                for (auto & t : th) {
                    t.join();
                }
                if (bad.load()) {
                    failed = true;
                    break;
                }
            }
            pack_s += now() - p0;
            uint8_t * bg = sycl::malloc_device<uint8_t>(gu_bytes, qd);
            if (!bg) {
                si::logf("[moe] uniform 4-bit store (dev %d): gate/up %.1f MiB device allocation failed at layer "
                         "%d\n", dev, (double)gu_bytes / 1048576.0, ul.il);
                failed = true;
                break;
            }
            const double c0 = now();
            qd.memcpy(bg, stage, gu_bytes).wait();
            copy_s += now() - c0;
            // ---- down ----
            const double p1 = now();
            {
                std::atomic<int> bad{0};
                const int NT = 8;
                std::vector<std::thread> th;
                th.reserve((size_t)NT);
                for (int w = 0; w < NT; w++) {
                    th.emplace_back([&, w] {
                        si::w4t sd;
                        si::cb4t cd;
                        for (int e = w; e < (int)E; e += NT) {
                            if (bad.load(std::memory_order_relaxed)) {
                                return;
                            }
                            if (!pack_one(M.down_exps.type, M.down_exps.plane(e), Kd, Nd, ul.dn_kind, sd, cd)) {
                                bad = 1;
                                return;
                            }
                            uint8_t * d = stage + (size_t)e * pld;
                            uint16_t * sc = reinterpret_cast<uint16_t *>(d + vbd);
                            uint16_t * of = sc + (size_t)ngd * (size_t)Nd;
                            if (ul.dn_kind == 2) {
                                std::memcpy(d, cd.idx.data(), vbd);
                                std::memcpy(sc, cd.scale.data(), (size_t)ngd * (size_t)Nd * 2);
                                std::memset(of, 0, (size_t)ngd * (size_t)Nd * 2);
                            } else {
                                std::memcpy(d, sd.vals.data(), vbd);
                                std::memcpy(sc, sd.scale.data(), (size_t)ngd * (size_t)Nd * 2);
                                std::memcpy(of, sd.off.data(), (size_t)ngd * (size_t)Nd * 2);
                            }
                        }
                    });
                }
                for (auto & t : th) {
                    t.join();
                }
                if (bad.load()) {
                    failed = true;
                    sycl::free(bg, qd);
                    break;
                }
            }
            pack_s += now() - p1;
            uint8_t * bd = sycl::malloc_device<uint8_t>(dn_bytes, qd);
            if (!bd) {
                sycl::free(bg, qd);
                si::logf("[moe] uniform 4-bit store (dev %d): down %.1f MiB device allocation failed at layer %d\n",
                         dev, (double)dn_bytes / 1048576.0, ul.il);
                failed = true;
                break;
            }
            const double c1 = now();
            qd.memcpy(bd, stage, dn_bytes).wait();
            copy_s += now() - c1;
            done.push_back({ul.il, bg, bd, gu_plane, pld, ul.gu_kind, ul.dn_kind});
        }
        sycl::free(stage, qd);
        if (failed) {
            for (const built & b : done) {
                sycl::free(b.bg, qd);
                sycl::free(b.bd, qd);
            }
            continue;
        }
        // Commit: flags, weight-map registration, host-page release.
        if (weight_maps_.size() <= (size_t)dev) {
            weight_maps_.resize((size_t)dev + 1);
        }
        if (dev_used_bytes_.size() <= (size_t)dev) {
            dev_used_bytes_.resize((size_t)dev + 1, 0);
        }
        size_t dev_bytes = 0, gu_bytes_sum = 0, dn_bytes_sum = 0;
        int nu4 = 0, ncb4 = 0;
        for (const built & b : done) {
            const layer_t & L = m.layers[(size_t)b.il];
            weight_maps_[(size_t)dev][L.moe.gate_exps.data] = b.bg;
            weight_maps_[(size_t)dev][L.moe.up_exps.data] = b.bg;
            weight_maps_[(size_t)dev][L.moe.down_exps.data] = b.bd;
            m.page_out_host(L.moe.gate_exps.data, L.moe.gate_exps.total_bytes());
            m.page_out_host(L.moe.up_exps.data, L.moe.up_exps.total_bytes());
            m.page_out_host(L.moe.down_exps.data, L.moe.down_exps.total_bytes());
            moe_u4_bank_[(size_t)b.il] = b.gu_kind;
            moe_u4_gplane_[(size_t)b.il] = b.gplane;
            moe_u4_uplane_[(size_t)b.il] = b.gplane;
            moe_u4_down_bank_[(size_t)b.il] = b.dn_kind;
            moe_u4_dplane_[(size_t)b.il] = b.dplane;
            dev_bytes += (size_t)E * (b.gplane + b.dplane);
            gu_bytes_sum += (size_t)E * b.gplane;
            dn_bytes_sum += (size_t)E * b.dplane;
            if (b.gu_kind == 2 || b.dn_kind == 2) {
                ncb4++;
            } else {
                nu4++;
            }
        }
        dev_used_bytes_[(size_t)dev] += dev_bytes;
        moe_u4_any_ = true;
        any = true;
        si::logf("[moe] uniform 4-bit store (dev %d): %d layers, %.1f MiB (gate/up %.1f + down %.1f; G=%d, %d u4, "
                 "%d with cb4) packed %.2f s in %.2f s of copies (%.2f s total)\n",
                 dev, (int)done.size(), (double)dev_bytes / 1048576.0,
                 (double)gu_bytes_sum / 1048576.0, (double)dn_bytes_sum / 1048576.0, G, nu4, ncb4, pack_s,
                 copy_s, now() - t0);
    }
    return any;
}

void engine::q4_alloc_banks() {
    const hparams & hp = m.hp;
    const int E0 = hp.n_expert;
    // A retry (KV/MTP downgrade) re-enters here after q4_setup_uniform_all has
    // already built the device stores: release the previous sentinel buffers
    // before rebuilding the bank-layer table.
    for (int il = 0; il < (int)q4x_.q4_bank_layer_.size(); il++) {
        qwen4exp_state::q4_bank_t & b = q4x_.q4_bank_layer_[(size_t)il];
        if (!b.u4_down) {
            continue;
        }
        const int dv = multi_dev && il < (int)layer_dev_.size() ? layer_dev_[(size_t)il] : 0;
        if (dv < 0 || dv >= (int)backends_.size()) {
            continue;
        }
        sycl::queue & qd = dev_queue(dv);
        if (b.g) sycl::free(b.g, qd);
        if (b.u) sycl::free(b.u, qd);
        if (b.d) sycl::free(b.d, qd);
        if (b.sm) sycl::free(b.sm, qd);
        if (b.sm2) sycl::free(b.sm2, qd);
    }
    q4x_.q4_bank_layer_.assign((size_t)hp.n_layer, {});
    // PF_Q4_U4_ALL: layers whose gate/up and down both live in the uniform
    // per-expert 4-bit device store need no slot array or raw upload here.  Give
    // them a tiny sentinel so the "layer is banked and resident" guard accepts
    // them, mark q4_full_ so the forward takes the static identity path, and
    // keep the down plane stride in b.sd for q4_moe_down.
    int n_uniform = 0;
    for (int il = 0; il < hp.n_layer; il++) {
        const bool ug = (size_t)il < moe_u4_bank_.size() && moe_u4_bank_[(size_t)il] != 0;
        const bool ud = (size_t)il < moe_u4_down_bank_.size() && moe_u4_down_bank_[(size_t)il] != 0;
        if (!ug || !ud) {
            continue;
        }
        const int dv = multi_dev && il < (int)layer_dev_.size() ? layer_dev_[(size_t)il] : 0;
        if (dv < 0 || dv >= (int)backends_.size() ||
            (multi_dev && dv < (int)dev_kind_.size() && dev_kind_[(size_t)dv] == 1)) {
            continue;
        }
        if (q4x_.q4_full_.size() < (size_t)hp.n_layer) {
            q4x_.q4_full_.assign((size_t)hp.n_layer, 0);
        }
        sycl::queue & qd = dev_queue(dv);
        qwen4exp_state::q4_bank_t b;
        b.g = dev_alloc_on(dv, 256);
        b.u = dev_alloc_on(dv, 256);
        b.d = dev_alloc_on(dv, 256);
        b.sm = (int32_t *)dev_alloc_on(dv, (size_t)E0 * sizeof(int32_t));
        b.sm2 = (int32_t *)dev_alloc_on(dv, (size_t)E0 * sizeof(int32_t));
        if (!b.g || !b.u || !b.d || !b.sm || !b.sm2) {
            throw std::runtime_error("qwen4exp: uniform 4-bit bank sentinel allocation failed");
        }
        b.r = E0;
        b.sg = 0;
        b.su = 0;
        b.sd = moe_u4_dplane_[(size_t)il];
        b.u4 = true;
        b.cb4 = moe_u4_bank_[(size_t)il] == 2;
        b.u4_down = true;
        b.cb4_down = moe_u4_down_bank_[(size_t)il] == 2;
        std::vector<int32_t> mh((size_t)E0);
        for (int e = 0; e < E0; e++) {
            mh[(size_t)e] = e;
        }
        qd.memcpy(b.sm, mh.data(), mh.size() * sizeof(int32_t)).wait();
        qd.memcpy(b.sm2, mh.data(), mh.size() * sizeof(int32_t)).wait();
        q4x_.q4_bank_layer_[(size_t)il] = b;
        q4x_.q4_full_[(size_t)il] = 1;
        n_uniform++;
    }
    if (n_uniform) {
        q4x_.q4_hot_ = true;
        q4x_.q4_hot_ready_ = true;
        if (n_uniform == hp.n_layer) {
            q4x_.q4_cal_done_ = true; // no LRU hot set to calibrate
        }
        q4x_.q4_hot_r_ = E0;
        si::logf("[q4] uniform 4-bit expert store: %d/%d layer(s) full-resident in per-expert 4-bit planes "
                 "(PF_Q4_U4_ALL)\n", n_uniform, hp.n_layer);
    }
    // Strata's --stream-experts, in its simplest form: every expert lives in a
    // pinned host mirror and the GPU expert kernels read it over PCIe.  A single
    // sycl::malloc_host fails above ~2 GiB on this driver, but one allocation per
    // expert tensor (each < 2 GiB) works; 48 layers x 3 tensors = 72 GiB total
    // (measured 72 GiB pinned and 4.28 GB/s device read on the A770).
    const char * em = si::env::str("PF_Q4_MIRROR");
    // Opt-in: on this box the GPU reads a pinned host mirror at 4.28 GB/s and
    // the two cards' layer pipelines are serial, so the CPU i8 expert path is
    // faster.  PF_Q4_MIRROR=1 enables the Strata-style stream for A/B.
    q4x_.q4_mirror_ = (em && em[0] == '1') && moe_cfg_.vram_mb == 0;
    if (q4x_.q4_mirror_) {
        const int nd = multi_dev ? (int)backends_.size() : 1;
        std::vector<int32_t *> sm((size_t)nd, nullptr);
        std::vector<size_t> used((size_t)nd, 0);
        int nbank = 0;
        size_t total = 0;
        const char * hl = si::env::str("PF_Q4_HOT_LAYERS");
        const int hmax = hl ? std::max(0, atoi(hl)) : 1 << 30;
        for (int il = 0; il < hp.n_layer && nbank < hmax; il++) {
            const int dev = multi_dev ? layer_dev_[(size_t)il] : 0;
            if (dev < 0 || dev >= nd || (multi_dev ? dev_kind_[(size_t)dev] : (cpu_mode ? 1 : 0)) == 1) {
                continue;
            }
            layer_t & L = m.layers[(size_t)il];
            const size_t bg = (size_t)L.moe.gate_exps.E * L.moe.gate_exps.plane_bytes;
            const size_t bu = (size_t)L.moe.up_exps.E * L.moe.up_exps.plane_bytes;
            const size_t bd = (size_t)L.moe.down_exps.E * L.moe.down_exps.plane_bytes;
            if (bg >= (2ull << 30) || bu >= (2ull << 30) || bd >= (2ull << 30)) {
                si::logf("[q4] mirror: layer %d tensor >= 2 GiB, leaving it on the host\n", il);
                continue;
            }
            if (!sm[(size_t)dev]) {
                int32_t * mdev = (int32_t *)dev_alloc_on(dev, (size_t)L.moe.gate_exps.E * sizeof(int32_t));
                std::vector<int32_t> mh((size_t)L.moe.gate_exps.E);
                for (int e = 0; e < L.moe.gate_exps.E; e++) {
                    mh[(size_t)e] = e;
                }
                dev_queue(dev).memcpy(mdev, mh.data(), mh.size() * sizeof(int32_t));
                sm[(size_t)dev] = mdev;
            }
            qwen4exp_state::q4_bank_t b;
            b.g = sycl::malloc_host(bg, q);
            b.u = sycl::malloc_host(bu, q);
            b.d = sycl::malloc_host(bd + 256, q);
            if (!b.g || !b.u || !b.d) {
                if (b.g) sycl::free(b.g, q);
                if (b.u) sycl::free(b.u, q);
                if (b.d) sycl::free(b.d, q);
                si::logf("[q4] mirror: pinned allocation failed at layer %d\n", il);
                continue;
            }
            std::memcpy(b.g, L.moe.gate_exps.data, bg);
            std::memcpy(b.u, L.moe.up_exps.data, bu);
            std::memcpy(b.d, L.moe.down_exps.data, bd);
            b.sg = L.moe.gate_exps.plane_bytes;
            b.su = L.moe.up_exps.plane_bytes;
            b.sd = L.moe.down_exps.plane_bytes;
            b.sm = sm[(size_t)dev];
            q4x_.q4_bank_layer_[(size_t)il] = b;
            q4x_.q4_host_usm_.push_back(b.g);
            q4x_.q4_host_usm_.push_back(b.u);
            q4x_.q4_host_usm_.push_back(b.d);
            used[(size_t)dev] += bg + bu + bd;
            total += bg + bu + bd;
            nbank++;
        }
        si::logf("[q4] pinned expert mirror: %d layers, %.1f GiB (GPU reads over PCIe)\n", nbank,
                (double)total / (1024.0 * 1024.0 * 1024.0));
        if (nbank) {
            return;
        }
    }
    // --moe-vram-mb unset + profile auto_capacity: fill each card.  The
    // capacity clamp below turns an effectively unbounded budget into the
    // largest bank that fits, so residency adapts to the GPUs present instead
    // of defaulting to none.  PF_Q4_AUTO_BANK=0 disables for the A/B.
    static const bool auto_cap =
            si::env::i32("PF_Q4_AUTO_BANK", (mp_ && mp_->policy.auto_capacity) ? 1 : 0) != 0;
    const size_t budget = moe_cfg_.vram_mb ? moe_cfg_.vram_mb * 1024ull * 1024ull
                                           : (auto_cap ? (size_t)-1 : 0);
    if (budget == 0) {
        return;
    }
    // The banked GPU MoE path IS the default and it is output-correct.  The
    // early "the model emits garbage with 7-10 layers resident" reading was
    // two bugs, both fixed and both recorded in AGENTS.md: the banked branch
    // fed moe_reduce_launch an accumulator (b.block) that still held the
    // previous layer (the reduce accumulates, so it must be zeroed first), and
    // the generic expert down read its rows at n_ff/256 instead of ceil(K/256),
    // so every row after the first used the wrong weights.  PF_Q4_FFCMP gives
    // cosine 0.999999 against the host FFN for a banked layer.  PF_Q4_BANK=0
    // disables the bank and PF_Q4_BANK_LAYER=1 restores the old whole-layer
    // allocation, both for the A/B.
    const char * bk = si::env::str("PF_Q4_BANK");
    if (bk && bk[0] == '0') {
        si::logf("[q4] VRAM expert bank disabled by PF_Q4_BANK=0\n");
        return;
    }
    const int nd = multi_dev ? (int)backends_.size() : 1;
    // The per-expert LRU is the default: with the dedicated Q5_1 dp4a down it
    // is correct (GPU-vs-host acc cosine 0.99998) and faster than the
    // whole-layer bank (39.6 s against 45.5 on the 512-token prefill).
    // PF_Q4_BANK_LAYER=1 selects the whole-layer bank for A/B.
    // (The *CPU-miss* spill, PF_Q4_CPU_MISS, is the experimental path that does
    // not converge: it changes the arithmetic, which changes the next prefill's
    // routing, so the calibrated set never settles - see AGENTS.md.)
    const bool layer_mode = si::env::flag("PF_Q4_BANK_LAYER");
    if (!layer_mode) {
        // Per-expert hot bank: R slots in every eligible GPU layer, chosen from
        // the first prefill's routing (q4_hot_calibrate).  The budget is split
        // evenly per card and R is one uniform count, which the histogram says
        // costs almost nothing against a global oracle set (per-layer R=155
        // covers 97.5% of the pairs, global top-6200 95.8%).
        //
        // PF_Q4_BANK_Q5K=1 also banks a layer whose routed gate/up are Q5_K
        // (type 13) - qwen4exp's layer 2.  The grouped gate/up has a Q5_K
        // instantiation, but it had not been output-validated on this model, so
        // the gate is opt-in and PF_Q4_FFCMP=<layer> is the oracle.  The Q8_0
        // down has its own dp4a kernel (`moe_down_q8_0_launch`), which is what
        // lets the four Q4_K-gate/Q8_0-down layers 4, 30, 46 and 47 bank too;
        // before it they ran their routed experts on the host.
        static const bool bank_q5k = si::env::i32("PF_Q4_BANK_Q5K", mp_ && mp_->policy.bank_q5k ? 1 : 0) != 0;
        // The down type must be one the bank's down dispatch covers: Q5_1(7)/
        // Q8_0(8) have dedicated dp4a kernels, Q5_K(13)/Q6_K(14) take the
        // grouped down, IQ4_XS(23) the fp32-lane fallback (all on the device
        // bank).  Qwen4-35B-A3B: gate/up IQ4_XS(0-7)/Q4_K(8-31)/Q5_K(32-39),
        // down Q5_1/Q8_0, Q5_K(13), Q6_K(14).
        auto down_bankable = [](uint32_t t) { return t == 7 || t == 8 || t == 13 || t == 14 || t == 23; };
        auto bankable = [&](const layer_t & L) {
            const uint32_t gt = L.moe.gate_exps.type, ut = L.moe.up_exps.type;
            if (gt != ut) {
                return false;
            }
            if ((gt == 12 || gt == 23) && down_bankable(L.moe.down_exps.type)) {
                return true;
            }
            if (gt == 42 && L.moe.down_exps.type == 42) {
                return true;
            }
            // Q5_K gate/up (13) is opt-in: the grouped gate/up has a Q5_K
            // instantiation but decode-only tuning; PF_Q4_FFCMP is its oracle.
            return bank_q5k && gt == 13 && down_bankable(L.moe.down_exps.type);
        };
        const int E = hp.n_expert;
        // On-demand u4 gate/up (PF_Q4_U4_STAGE): eligible layers pack into a u4
        // slot bank on upload instead of holding raw gate/up.
        static const bool stage_u4 = si::env::i32("PF_Q4_U4_STAGE", 0) != 0;
        auto stage_layer = [&](const layer_t & L, bool is_u4l) {
            const uint32_t gt = L.moe.gate_exps.type;
            return stage_u4 && !is_u4l && (gt == 12 || gt == 23) && gt == L.moe.up_exps.type &&
                   L.moe.gate_exps.K == hp.n_embd && L.moe.gate_exps.N == hp.n_ff_exp &&
                   L.moe.up_exps.K == L.moe.gate_exps.K && L.moe.up_exps.N == L.moe.gate_exps.N;
        };
        int nd_gpu = 0;
        std::vector<size_t> sum_e((size_t)nd, 0);   // nominal per-slot bytes (budget divisor)
        std::vector<size_t> sum_act((size_t)nd, 0); // bytes a slot ACTUALLY allocates
        for (int il = 0; il < hp.n_layer; il++) {
            const int dev = multi_dev ? layer_dev_[(size_t)il] : 0;
            if (dev < 0 || dev >= nd || (multi_dev ? dev_kind_[(size_t)dev] : (cpu_mode ? 1 : 0)) == 1) {
                continue;
            }
            const layer_t & L = m.layers[(size_t)il];
            if (q4x_.q4_bank_layer_[(size_t)il].u4_down) {
                continue; // already served by the uniform 4-bit store
            }
            if (!bankable(L)) {
                continue;
            }
            const size_t gbl = L.moe.gate_exps.plane_bytes, ubl = L.moe.up_exps.plane_bytes,
                         dbl = L.moe.down_exps.plane_bytes;
            sum_e[(size_t)dev] += gbl + ubl + dbl;
            // A u4-banked layer keeps only its down plane in the hot bank (the
            // gate/up come from the fused u4 device store), so its real VRAM
            // cost per slot is `dbl`, not gbl+ubl+dbl.  A staged-u4 layer holds
            // the fused u4 gate/up plane plus the raw down.
            const bool is_u4l = (size_t)il < moe_u4_bank_.size() && moe_u4_bank_[(size_t)il];
            if (is_u4l) {
                sum_act[(size_t)dev] += dbl;
            } else if (stage_layer(L, is_u4l)) {
                sum_act[(size_t)dev] += q4_fused_plane_bytes(L.moe.gate_exps.K, L.moe.gate_exps.N) + dbl;
            } else {
                sum_act[(size_t)dev] += gbl + ubl + dbl;
            }
        }
        for (int d = 0; d < nd; d++) {
            if (sum_e[(size_t)d] > 0) {
                nd_gpu++;
            }
        }
        if (nd_gpu == 0) {
            if (n_uniform) {
                si::logf("[q4] hot expert bank: no raw/hot-bank layers (uniform 4-bit store covers %d)\n", n_uniform);
            }
            return;
        }
        // Slots per layer, PER DEVICE.  The budget is split evenly, but the
        // devices do not carry the same number of layers: on the recommended
        // 0-19 / 20-47 map device 0 owns 20 layers and device 1 owns 28, so a
        // single R (the minimum of the two) leaves ~2.8 GiB of device 0's VRAM
        // unallocated.  Measured on the box: a single R gave 104 slots/layer
        // for both cards; per-device gives device 0 152 and device 1 104, i.e.
        // ~30% fewer misses on the SLOW (x8, 5.17 GB/s) card at no cost on the
        // fast one.  PF_Q4_PERDEV_R=0 restores the single-R behaviour.
        static const bool perdev_r = si::env::i32("PF_Q4_PERDEV_R", 1) != 0;
        // Link-aware expert-slot tilt: the engine measured each card's pinned
        // H2D bandwidth at startup when the auto layer split ran.  A slower
        // host->device link makes a miss cost more there, so target more slots
        // per layer on that card.  The multiplier is bw_max/bw (capped at
        // kMaxSlotSkew) and 1 when no probe ran (explicit --layer-map or a
        // single device), which leaves those paths unchanged.
        std::vector<double> link_mult((size_t)nd, 1.0);
        bool link_skew_active = false;
        {
            double bw_max = 0.0;
            int nbw = 0;
            for (int d = 0; d < nd; d++) {
                const double bw = (size_t)d < dev_h2d_gbps_.size() ? dev_h2d_gbps_[(size_t)d] : 0.0;
                if (bw > 0.0) {
                    bw_max = std::max(bw_max, bw);
                    nbw++;
                }
            }
            if (nbw >= 2 && bw_max > 0.0) {
                for (int d = 0; d < nd; d++) {
                    const double bw = (size_t)d < dev_h2d_gbps_.size() ? dev_h2d_gbps_[(size_t)d] : 0.0;
                    if (bw > 0.0) {
                        link_mult[(size_t)d] = std::min(bw_max / bw, si::dev::kMaxSlotSkew);
                    }
                }
                link_skew_active = true;
            }
        }
        const bool use_link_shares = perdev_r && link_skew_active;
        // The budget is shared by the cards IN PROPORTION to what a slot costs
        // on each, not evenly.  An even split starves the card that owns more
        // layers: on the profile's own 17/23 map of the 35B it left device 0
        // with 108 of 256 experts and device 1 with 178, and the starved card
        // silently dropped three of every four routed experts (the model then
        // emitted prompt echoes).  Weighting by the per-slot bytes gives both
        // cards the same number of slots when they have the same free space,
        // which is what a "slots per layer" budget means.  PF_Q4_PERDEV_R=0
        // keeps the old even split (and its single-R behaviour below).
        size_t sum_e_all = 0;
        double sum_e_w_all = 0.0;
        for (int d = 0; d < nd; d++) {
            sum_e_all += sum_e[(size_t)d];
            sum_e_w_all += (double)sum_e[(size_t)d] * (use_link_shares ? link_mult[(size_t)d] : 1.0);
        }
        auto dev_budget = [&](int d) -> size_t {
            if (!perdev_r || sum_e_all == 0) {
                return budget / (size_t)nd_gpu;
            }
            if (use_link_shares) {
                if (!(sum_e_w_all > 0.0)) {
                    return 0;
                }
                return (size_t)((double)budget * (double)sum_e[(size_t)d] * link_mult[(size_t)d] / sum_e_w_all);
            }
            return (size_t)((double)budget * (double)sum_e[(size_t)d] / (double)sum_e_all);
        };
        // The budget is a target, not a guarantee: the KV pool, the activation
        // sets and the dense/u4 weights are already allocated when this runs, so
        // an oversized --moe-vram-mb (e.g. the pre-pooled-QSA 17500 on a 16 GB
        // card) used to over-commit and fault the first upload with DEVICE_LOST.
        // Clamp each card to what is actually free after a reserve.  This only
        // shrinks a bank that would not fit; a budget the card can hold is left
        // exactly as given.  On the 35B it trims the slow card's slots (245->190)
        // but the full-residency layers and the measured decode are unchanged.
        // The free-memory query is done once per device and cached: the
        // weighted link allocator below needs each card's slot cap before it
        // can redistribute a clamped card's leftover budget to the other.
        const size_t reserve =
                (size_t)std::max(0, si::env::i32("PF_Q4_BANK_RESERVE_MB", 128)) * 1048576ull;
        std::vector<int> fit_cap((size_t)nd, 512);
        std::vector<double> fit_avail_mb((size_t)nd, 0.0);
        for (int d = 0; d < nd; d++) {
            if (sum_act[(size_t)d] == 0) {
                continue;
            }
            sycl::queue & qd = dev_queue(d);
            // Per-device default (caps.trust_free_mem, 0 on the Xe2 iGPU whose
            // Level-Zero free-memory query is unreliable), env PF_Q4_BANK_CLAMP
            // overrides either way; no process-wide static because a
            // heterogeneous layer map may mix cards.
            const bool clamp_on = si::dev::profile_flag(qd, "PF_Q4_BANK_CLAMP",
                                                        si::dev::for_queue(qd).caps.trust_free_mem != 0);
            if (!clamp_on) {
                continue;
            }
            size_t avail = 0;
            try {
                const sycl::device dv = qd.get_device();
                const uint64_t total = dv.get_info<sycl::info::device::global_mem_size>();
                uint64_t freeb = 0;
                if (dv.has(sycl::aspect::ext_intel_free_memory)) {
                    freeb = dv.get_info<sycl::ext::intel::info::device::free_memory>();
                }
                const size_t own = (size_t)d < dev_used_bytes_.size() ? dev_used_bytes_[(size_t)d] : 0;
                const size_t own_avail = total > own ? (size_t)(total - own) : 0;
                avail = freeb ? (size_t)std::min<uint64_t>(freeb, own_avail) : own_avail;
            } catch (...) {
                avail = 0;
            }
            if (!avail) {
                continue;
            }
            // alloc_buffers() ran kv_setup() before aops_->setup(), so the KV
            // pool and the activation scratch are already allocated and already
            // reflected in both free_memory and dev_used_bytes_.  Subtracting a
            // planned KV share here double-counted it (the old 1 GiB reserve on
            // top of that starved the bank as soon as --ctx was large).
            const size_t cap = avail > reserve ? (avail - reserve) / sum_act[(size_t)d] : 0;
            fit_cap[(size_t)d] = (int)std::min<size_t>(cap, 512);
            fit_avail_mb[(size_t)d] = (double)avail / 1048576.0;
        }
        auto log_clamp = [&](int d, int asked, int cap_rd) {
            si::logf(
                    "[q4] hot bank dev %d: --moe-vram-mb asks %d slots/layer, only %d fit in %.0f MiB free "
                    "- clamping (raise nothing; the budget is already the ceiling)\n",
                    d, asked, cap_rd, fit_avail_mb[(size_t)d]);
            // A partial bank is a cache: a pair whose expert has no slot
            // contributes ZERO (the kernels skip sm[e] = -1), so the layer
            // computes with fewer experts and no renormalisation.  That is
            // fine at a high coverage and silently destroys the output at a
            // low one (measured on 2x A770: 65/256 slots -> `# 1000...`).
            // Say it out loud instead of leaving it to the reader of this
            // one line.
            if (cap_rd * 4 < E * 3) {
                si::logf(
                        "[q4] WARNING: dev %d holds %d of %d experts (%.0f%%): the rest are dropped from "
                        "every routing, which degrades the output.  Lower the bank budgets (u4 gate/up, "
                        "down int8) or the KV pool, or raise --moe-vram-mb.\n",
                        d, cap_rd, E, 100.0 * (double)cap_rd / (double)E);
            }
        };
        auto clamp_budget = [&](int d, int rd) {
            if (rd <= 0 || sum_act[(size_t)d] == 0) {
                return rd;
            }
            const int cap_rd = fit_cap[(size_t)d];
            if (cap_rd < rd) {
                log_clamp(d, rd, cap_rd);
                return cap_rd;
            }
            return rd;
        };
        q4x_.R_cur_.assign((size_t)nd, 0);
        int R = 512;
        const bool budget_unbounded = budget == (size_t)-1;
        const int max_rd = auto_cap ? std::min(512, E) : 512;
        if (budget_unbounded) {
            // Fill each card's free memory; the layer split (fewer layers on a
            // slower link) is what turns that into a higher R_slow/R_fast.
            for (int d = 0; d < nd; d++) {
                if (sum_e[(size_t)d] > 0) {
                    int rd = max_rd;
                    rd = clamp_budget(d, rd);
                    q4x_.R_cur_[(size_t)d] = rd;
                    R = std::min(R, rd);
                }
            }
        } else if (use_link_shares) {
            // Weighted water-fill of a finite --moe-vram-mb budget: target
            // R_d ~ link_mult[d] (slow link gets more slots/layer), clamp each
            // card to the slots its free VRAM can actually hold, and give a
            // clamped card's leftover budget to the other card so no VRAM is
            // stranded by the skew.
            const double k0 = sum_e_w_all > 0.0 ? (double)budget / sum_e_w_all : 0.0;
            for (int d = 0; d < nd; d++) {
                if (sum_e[(size_t)d] > 0) {
                    const int asked = (int)std::min<double>((double)max_rd, std::floor(k0 * link_mult[(size_t)d]));
                    if (asked > fit_cap[(size_t)d]) {
                        log_clamp(d, asked, fit_cap[(size_t)d]);
                    }
                }
            }
            std::vector<char> fixed((size_t)nd, 0);
            for (int d = 0; d < nd; d++) {
                fixed[(size_t)d] = sum_e[(size_t)d] == 0 ? 1 : 0;
            }
            for (int iter = 0; iter <= nd; iter++) {
                double fixed_bytes = 0.0;
                double free_w = 0.0;
                for (int d = 0; d < nd; d++) {
                    if (fixed[(size_t)d]) {
                        if (sum_e[(size_t)d] > 0) {
                            fixed_bytes += (double)sum_e[(size_t)d] * (double)q4x_.R_cur_[(size_t)d];
                        }
                    } else {
                        free_w += (double)sum_e[(size_t)d] * link_mult[(size_t)d];
                    }
                }
                const double rem = (double)budget > fixed_bytes ? (double)budget - fixed_bytes : 0.0;
                const double k = free_w > 0.0 ? rem / free_w : 0.0;
                bool newly_fixed = false;
                for (int d = 0; d < nd; d++) {
                    if (fixed[(size_t)d]) {
                        continue;
                    }
                    const int want = (int)std::min<double>((double)max_rd, std::floor(k * link_mult[(size_t)d]));
                    if (want > fit_cap[(size_t)d]) {
                        q4x_.R_cur_[(size_t)d] = fit_cap[(size_t)d];
                        fixed[(size_t)d] = 1;
                        newly_fixed = true;
                    } else {
                        q4x_.R_cur_[(size_t)d] = want;
                    }
                }
                if (!newly_fixed) {
                    break;
                }
            }
            for (int d = 0; d < nd; d++) {
                if (sum_e[(size_t)d] > 0) {
                    R = std::min(R, q4x_.R_cur_[(size_t)d]);
                }
            }
        } else {
            for (int d = 0; d < nd; d++) {
                if (sum_e[(size_t)d] > 0) {
                    const size_t slots = dev_budget(d) / sum_e[(size_t)d];
                    int rd = (int)std::min<size_t>(512, slots);
                    if (auto_cap) {
                        rd = std::min(rd, E); // no point holding more slots than experts
                    }
                    rd = clamp_budget(d, rd);
                    q4x_.R_cur_[(size_t)d] = rd;
                    R = std::min(R, rd);
                }
            }
            if (!perdev_r) {
                for (int d = 0; d < nd; d++) {
                    if (q4x_.R_cur_[(size_t)d] > 0) {
                        q4x_.R_cur_[(size_t)d] = R;
                    }
                }
            }
        }
        // Pre-allocation handshake for the MTP memory fallback: do not start
        // uploading a partial bank when MTP is resident and the full bank can
        // be restored by stepping the KV precision down; q4_alloc() retries us
        // after downgrade (or releases the MTP state if i4 still does not fit).
        if (q4x_.q4_bank_require_full_ && auto_cap && budget_unbounded && R < E) {
            q4x_.q4_bank_short_ = true;
            si::logf("[q4] hot bank not full-resident with current KV/MTP (%d/%d slots available) - retrying after "
                     "memory reclamation\n",
                     R, E);
            return;
        }
        if (R < 8) {
            si::logf("[q4] hot bank: budget too small for 8 slots/layer, all experts stay on the host\n");
            return;
        }
        int nbank = 0;
        size_t total = 0;
        // Pinned host source for the banked experts.  The GGUF mmap is
        // pageable, so every upload used to pay a host memcpy into the staging
        // ring first (4.6 s of the 544-token prefill).  A one-time copy into
        // pinned host memory lets the copy engine read the expert plane
        // directly; PF_Q4_PIN_SRC=0 restores the staging path for the A/B.
        static const bool pin_src = si::env::i32("PF_Q4_PIN_SRC", 1) != 0;
        // Byte-neutral Q5_1 -> 128-value panel repack of the down plane.  The
        // pinned host source is the only place the bytes exist before the H2D,
        // so the pack replaces that memcpy in place; it needs the pinned source
        // (the staging path copies straight from the mmap) and must be off
        // while PF_Q4_CPU_MISS reads the raw plane.  PF_Q4_Q5SB=0 keeps the
        // mmap bytes and the old kernel (the A/B in one binary).  Default OFF:
        // the repack is byte-neutral and bit-identical, but it does not move the
        // kernel's rate (see docs/design/18-qwen4exp.md §9.1), so it stays an
        // opt-in experiment rather than paying its startup cost by default.
        static const bool q5sb_on = si::env::i32("PF_Q4_Q5SB", 0) != 0;
        static const int q5sb_cmiss = si::env::i32("PF_Q4_CPU_MISS", 0);
        const bool q5sb_ok = q5sb_on && pin_src && q5sb_cmiss == 0;
        int q5sb_layers = 0;
        size_t q5sb_bytes = 0;
        double q5sb_s = 0.0;
        if (q5sb_on && !q5sb_ok) {
            si::logf("[q4] q5_1 down repack: disabled (needs PF_Q4_PIN_SRC=1 and PF_Q4_CPU_MISS=0)\n");
        }
        size_t pin_bytes = 0;
        int pin_layers = 0;
        // PF_Q4_PREAD (default on) reads each expert plane straight from its
        // shard fd into the pinned source, split over a few workers; =0 restores
        // the serial std::memcpy from the mmap for the A/B.  The typical plane is
        // 0.5-0.6 GiB, so a single reader leaves most of the disk queue idle.
        static const bool pread_on = si::env::i32("PF_Q4_PREAD", 1) != 0;
        static const int pread_w = std::max(1, std::min(16, si::env::i32("PF_Q4_PREAD_WORKERS", 8)));
        double pin_read_s = 0.0;
        auto pin_read = [&](void * dst, const void * src, size_t n) {
            const auto t0 = std::chrono::steady_clock::now();
            bool done = false;
            if (pread_on) {
                int fd = -1;
                off_t off = 0;
                if (gguf_shard_range(m.gguf, src, n, fd, off)) {
                    done = parallel_pread(fd, off, dst, n, pread_w);
                }
            }
            if (!done) {
                std::memcpy(dst, src, n);
            }
            pin_read_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        };
        sycl::queue & pin_q = q;
        const char * hln = si::env::str("PF_Q4_HOT_LAYERS");
        const int hn = hln ? std::max(0, atoi(hln)) : 1 << 30;
        const char * hon = si::env::str("PF_Q4_HOT_ONLY");
        const int honly = hon ? atoi(hon) : -1;
        for (int il = 0; il < hp.n_layer && nbank < hn; il++) {
            if (honly >= 0 && il != honly) {
                continue;
            }
            const int dev = multi_dev ? layer_dev_[(size_t)il] : 0;
            if (dev < 0 || dev >= nd || (multi_dev ? dev_kind_[(size_t)dev] : (cpu_mode ? 1 : 0)) == 1) {
                continue;
            }
            layer_t & L = m.layers[(size_t)il];
            if (q4x_.q4_bank_layer_[(size_t)il].u4_down) {
                continue; // already served by the uniform 4-bit store
            }
            if (!bankable(L)) {
                continue;
            }
            qwen4exp_state::q4_bank_t b;
            const int Rl = q4x_.R_cur_[(size_t)dev] > 0 ? q4x_.R_cur_[(size_t)dev] : R;
            b.r = Rl;
            const size_t gb = L.moe.gate_exps.plane_bytes, ub = L.moe.up_exps.plane_bytes,
                         db = L.moe.down_exps.plane_bytes;
            const bool is_u4 = (size_t)il < moe_u4_bank_.size() && moe_u4_bank_[(size_t)il];
            const bool stage_l = stage_layer(L, is_u4);
            const size_t pl2 = stage_l ? q4_fused_plane_bytes(L.moe.gate_exps.K, L.moe.gate_exps.N) : 0;
            // A u4-banked layer reads gate/up from the fused u4 bank (wptr); the
            // raw .g/.u slots here are a 1-element sentinel so the resident
            // guard accepts the layer and the down still uploads into .d.  A
            // staged-u4 layer allocates its fused u4 slot bank in .g and a
            // sentinel .u, and packs raw gate+up into .g on each upload.
            b.g = dev_alloc_on(dev, is_u4 ? 256 : (stage_l ? (size_t)Rl * pl2 : (size_t)Rl * gb));
            b.u = dev_alloc_on(dev, is_u4 ? 256 : (stage_l ? 256 : (size_t)Rl * ub));
            b.d = dev_alloc_on(dev, (size_t)Rl * db + 256);
            b.sm = (int32_t *)dev_alloc_on(dev, (size_t)E * sizeof(int32_t));
            b.sm2 = (int32_t *)dev_alloc_on(dev, (size_t)E * sizeof(int32_t));
            if (!b.g || !b.u || !b.d || !b.sm || !b.sm2) {
                throw std::runtime_error("qwen4exp: hot expert bank allocation failed (lower --moe-vram-mb)");
            }
            b.sg = gb;
            b.su = ub;
            b.sd = db;
            // A u4-banked layer's gate/up are the fused u4 bank (wptr); its raw
            // .g/.u here are only sentinels so the "whole layer resident" guard
            // passes and the down still uploads into .d.  The gate/up upload
            // sites below skip it (b.u4), and no VRAM is spent on raw gate/up.
            if (is_u4) {
                b.u4 = true;
                b.cb4 = (moe_u4_bank_[(size_t)il] == 2);
                b.sg = 0;
                b.su = 0;
            } else if (stage_l) {
                // .g is a [Rl] fused u4 gate+up slot bank; .u is a sentinel.
                b.u4_slots = true;
                b.cb4 = (L.moe.gate_exps.type == 23);
                b.sg = pl2;
                b.su = 0;
            }
            std::vector<int32_t> mh((size_t)E, -1);
            dev_queue(dev).memcpy(b.sm, mh.data(), mh.size() * sizeof(int32_t));
            dev_queue(dev).memcpy(b.sm2, mh.data(), mh.size() * sizeof(int32_t));
            if (pin_src) {
                b.hg = sycl::malloc_host((size_t)E * gb, pin_q);
                b.hu = sycl::malloc_host((size_t)E * ub, pin_q);
                b.hd = sycl::malloc_host((size_t)E * db, pin_q);
                if (b.hg && b.hu && b.hd) {
                    pin_read(b.hg, L.moe.gate_exps.data, (size_t)E * gb);
                    pin_read(b.hu, L.moe.up_exps.data, (size_t)E * ub);
                    if (q5sb_ok && L.moe.down_exps.type == 7 && (L.moe.down_exps.K % 128) == 0) {
                        // The panel repack reads and writes overlapping rows, so
                        // it needs the raw plane first (it is opt-in and off).
                        std::memcpy(b.hd, L.moe.down_exps.data, (size_t)E * db);
                        const auto t0 = std::chrono::steady_clock::now();
                        q5_1_sb_pack(L.moe.down_exps.data, L.moe.down_exps.K, L.moe.down_exps.N, E, b.hd);
                        q5sb_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        b.q5sb = true;
                        q5sb_layers++;
                        q5sb_bytes += (size_t)E * db;
                    } else {
                        pin_read(b.hd, L.moe.down_exps.data, (size_t)E * db);
                    }
                    q4x_.q4_pin_src_.push_back({b.hg, dev});
                    q4x_.q4_pin_src_.push_back({b.hu, dev});
                    q4x_.q4_pin_src_.push_back({b.hd, dev});
                    pin_bytes += (size_t)E * (gb + ub + db);
                    pin_layers++;
                } else {
                    if (b.hg) sycl::free(b.hg, pin_q);
                    if (b.hu) sycl::free(b.hu, pin_q);
                    if (b.hd) sycl::free(b.hd, pin_q);
                    b.hg = b.hu = b.hd = nullptr;
                    si::logf("[q4] pinned expert source: allocation failed at layer %d; using staging\n", il);
                }
            }
            q4x_.q4_bank_layer_[(size_t)il] = b;
            total += is_u4 ? (size_t)Rl * db : (stage_l ? (size_t)Rl * (pl2 + db) : (size_t)Rl * (gb + ub + db));
            nbank++;
        }
        q4x_.q4_hot_ = true;
        q4x_.q4_hot_ready_ = true;
        q4x_.q4_hot_r_ = R;
        q4x_.q4_sm_host_.assign((size_t)hp.n_layer * (size_t)E, -1);
        // [layer][R_l], with R_l from that layer's device (0 for a layer with
        // no bank, which never indexes these).
        q4x_.q4_r_off_.assign((size_t)hp.n_layer + 1, 0);
        for (int il = 0; il < hp.n_layer; il++) {
            const int rl = q4x_.q4_bank_layer_[(size_t)il].g ? q4x_.q4_bank_layer_[(size_t)il].r : 0;
            q4x_.q4_r_off_[(size_t)il + 1] = q4x_.q4_r_off_[(size_t)il] + (size_t)rl;
        }
        q4x_.q4_lru_age_.assign(q4x_.q4_r_off_.back(), 0);
        q4x_.q4_lru_heat_.assign(q4x_.q4_r_off_.back(), 0.f);
        // FULL RESIDENCY.  A layer whose slot count reaches the expert count can
        // hold every expert, so make its resident set STATIC and dense: upload
        // expert e into slot e once and mark the layer full.  Prefill then never
        // re-slots an expert it already holds - without this a 512-token chunk
        // selects all 256 experts, the two-pass schedule re-uploads them every
        // batch, and a prefill does ~7 GiB of PCIe copies (measured
        // enq 2.4 s + dma 1.4 s) for experts it could keep.  Decode likewise
        // reads the identity map with no per-layer ids D2H / host select.
        int nfull = 0;
        if (si::env::i32("PF_Q4_FULLRES", mp_ && mp_->policy.full_residency_slotmap ? 1 : 0) != 0) {
            q4x_.q4_full_.assign((size_t)hp.n_layer, 0);
            for (int il = 0; il < hp.n_layer; il++) {
                qwen4exp_state::q4_bank_t & b = q4x_.q4_bank_layer_[(size_t)il];
                // A staged-u4 layer packs into its slot bank on demand; it must
                // not take the static raw identity upload below (which copies
                // raw gate/up at the u4 slot stride).  Keep it on the pack path.
                if (!b.g || b.r < E || b.u4_slots || b.u4_down) {
                    continue;
                }
                const layer_t & L = m.layers[(size_t)il];
                const int dev = multi_dev ? layer_dev_[(size_t)il] : 0;
                sycl::queue & qd = dev_queue(dev);
                const bool pin = b.hg && b.hu && b.hd;
                const char * gsrc = pin ? (const char *)b.hg : (const char *)L.moe.gate_exps.data;
                const char * usrc = pin ? (const char *)b.hu : (const char *)L.moe.up_exps.data;
                const char * dsrc = pin ? (const char *)b.hd : (const char *)L.moe.down_exps.data;
                int32_t * row = &q4x_.q4_sm_host_[(size_t)il * (size_t)E];
                for (int e = 0; e < E; e++) {
                    row[(size_t)e] = e;
                    q4_upload(dev, (char *)b.g + (size_t)e * b.sg, gsrc + (size_t)e * b.sg, b.sg, pin);
                    q4_upload(dev, (char *)b.u + (size_t)e * b.su, usrc + (size_t)e * b.su, b.su, pin);
                    q4_upload(dev, (char *)b.d + (size_t)e * b.sd, dsrc + (size_t)e * b.sd, b.sd, pin);
                }
                qd.memcpy(b.sm, row, (size_t)E * sizeof(int32_t)).wait();
                q4x_.q4_full_[(size_t)il] = 1;
                nfull++;
            }
            if (nfull) {
                q4x_.q4_cal_done_ = true;
                si::logf("[q4] full-residency bank: %d/%d layer(s) hold all %d experts (static identity map)\n",
                        nfull, hp.n_layer, E);
            }
        }
        si::logf("[q4] hot expert bank: %d slots/layer, %d layers, %.1f GiB (calibrating on first prefill)\n", R,
                nbank, (double)total / (1024.0 * 1024.0 * 1024.0));
        if (link_skew_active && nd > 1) {
            std::vector<int> bank_layers((size_t)nd, 0);
            for (int il = 0; il < hp.n_layer; il++) {
                const int dev = multi_dev ? layer_dev_[(size_t)il] : 0;
                if (dev >= 0 && dev < nd && q4x_.q4_bank_layer_[(size_t)il].g) {
                    bank_layers[(size_t)dev]++;
                }
            }
            si::logf("[q4] link-skewed bank:");
            for (int d = 0; d < nd; d++) {
                if (sum_e[(size_t)d] > 0) {
                    si::logf(" dev%d=%d slots/layer (%d layers)", d, q4x_.R_cur_[(size_t)d], bank_layers[(size_t)d]);
                }
            }
            si::logf(" [H2D");
            for (int d = 0; d < nd; d++) {
                const double bw = (size_t)d < dev_h2d_gbps_.size() ? dev_h2d_gbps_[(size_t)d] : 0.0;
                if (bw > 0.0) {
                    si::logf(" dev%d=%.2f GB/s", d, bw);
                }
            }
            si::logf("]\n");
        }
        {
            int nstage = 0;
            for (int il = 0; il < hp.n_layer; il++) {
                if (q4x_.q4_bank_layer_[(size_t)il].u4_slots) {
                    nstage++;
                }
            }
            if (nstage) {
                si::logf("[q4] staged u4 gate/up: %d layer(s), packed on upload (PF_Q4_U4_STAGE)\n", nstage);
            }
        }
        if (pin_src) {
            const double gbps = pin_read_s > 0.0 ? (double)pin_bytes / 1e9 / pin_read_s : 0.0;
            si::logf(
                    "[q4] pinned expert source: %d layers, %.1f GiB in %.1f s (%.2f GB/s, %s, %d workers)\n", pin_layers,
                    (double)pin_bytes / (1024.0 * 1024.0 * 1024.0), pin_read_s, gbps, pread_on ? "pread" : "memcpy",
                    pread_on ? pread_w : 1);
        }
        if (q5sb_layers > 0) {
            si::logf("[q4] q5_1 down repack: %d layers, %.1f GiB in %.2f s\n", q5sb_layers,
                    (double)q5sb_bytes / (1024.0 * 1024.0 * 1024.0), q5sb_s);
        }
        size_t max_plane = 0;
        bool need_ring = false;
        for (int il = 0; il < hp.n_layer; il++) {
            const qwen4exp_state::q4_bank_t & b = q4x_.q4_bank_layer_[(size_t)il];
            if (!b.g) {
                continue;
            }
            max_plane = std::max(max_plane, std::max(b.sg, std::max(b.su, b.sd)));
            // The pinned staging ring only serves runtime expert uploads: an
            // LRU/partial-bank layer or an on-demand u4 slot bank.  A full
            // residency bank has none (the pinned source cannot be uploaded
            // into a full layer), and its 32 x 0.82 MB ring per card was pure
            // unused pinned USM.
            const bool full = il < (int)q4x_.q4_full_.size() && q4x_.q4_full_[(size_t)il] != 0;
            if (b.u4_slots || !full) {
                need_ring = true;
            }
        }
        if (need_ring) {
            q4_upload_init(nd, max_plane);
        } else {
            si::logf("[q4] upload staging: skipped (all banked layers full-resident; no runtime LRU uploads)\n");
        }
        const char * sf = si::env::str("PF_Q4_SM_LOAD");
        if (sf) {
            FILE * f = fopen(sf, "rb");
            if (f) {
                q4x_.q4_sm_host_.resize((size_t)hp.n_layer * (size_t)E);
                const size_t n = fread(q4x_.q4_sm_host_.data(), sizeof(int32_t), q4x_.q4_sm_host_.size(), f);
                fclose(f);
                if (n == q4x_.q4_sm_host_.size()) {
                    for (int il = 0; il < hp.n_layer; il++) {
                        qwen4exp_state::q4_bank_t & b = q4x_.q4_bank_layer_[(size_t)il];
                        if (!b.g) {
                            continue;
                        }
                        const layer_t & L = m.layers[(size_t)il];
                        int32_t * row = &q4x_.q4_sm_host_[(size_t)il * (size_t)E];
                        const int dev = multi_dev ? layer_dev_[(size_t)il] : 0;
                        sycl::queue & qd = dev_queue(dev);
                        const bool pin = b.hg && b.hu && b.hd;
                        const char * gsrc = pin ? (const char *)b.hg : (const char *)L.moe.gate_exps.data;
                        const char * usrc = pin ? (const char *)b.hu : (const char *)L.moe.up_exps.data;
                        const char * dsrc = pin ? (const char *)b.hd : (const char *)L.moe.down_exps.data;
                        // A saved map may have been written at a larger R (the
                        // slot count is per device now, and --moe-vram-mb is a
                        // runtime knob).  Clamp the map itself to -1, not just
                        // the plane copies: an out-of-range entry left in b.sm
                        // would make the forward treat a never-uploaded slot as
                        // resident and index past this layer's b.r slots.
                        const int rmax = b.r > 0 ? b.r : R;
                        for (int e = 0; e < E; e++) {
                            const int i = row[(size_t)e];
                            if (i < 0 || i >= rmax) {
                                row[(size_t)e] = -1;
                                continue;
                            }
                            if (b.u4_slots) {
                                q4_upload_u4(dev, (char *)b.g + (size_t)i * b.sg,
                                             gsrc + (size_t)e * L.moe.gate_exps.plane_bytes,
                                             usrc + (size_t)e * L.moe.up_exps.plane_bytes, L.moe.gate_exps.type,
                                             (int)m.hp.n_embd, (int)m.hp.n_ff_exp, b.cb4, false);
                            } else if (!b.u4) {
                                q4_upload(dev, (char *)b.g + (size_t)i * b.sg,
                                          gsrc + (size_t)e * L.moe.gate_exps.plane_bytes, b.sg, pin);
                                q4_upload(dev, (char *)b.u + (size_t)i * b.su,
                                          usrc + (size_t)e * L.moe.up_exps.plane_bytes, b.su, pin);
                            }
                            q4_upload(dev, (char *)b.d + (size_t)i * b.sd,
                                      dsrc + (size_t)e * L.moe.down_exps.plane_bytes, b.sd, pin);
                        }
                        // Upload the validated map, not the raw file row.
                        qd.memcpy(b.sm, row, (size_t)E * sizeof(int32_t));
                    }
                    q4x_.q4_hot_ready_ = true;
                    q4x_.q4_cal_done_ = true; // a static slot map is authoritative
                    si::logf("[q4] hot bank: slot map loaded from %s (static calibration)\n", sf);
                } else {
                    si::logf("[q4] slot map %s is short (%zu/%zu); ignored\n", sf, n, q4x_.q4_sm_host_.size());
                }
            } else {
                si::logf("[q4] slot map %s not readable\n", sf);
            }
        }
        const char * cf = si::env::str("PF_Q4_CAL_LOAD");
        if (cf) {
            FILE * f = fopen(cf, "rb");
            if (!f) {
                si::logf("[q4] calibration file %s not readable; will calibrate on the first prefill\n", cf);
            } else {
                q4x_.q4_cal_.resize((size_t)hp.n_layer * (size_t)E);
                const size_t n = fread(q4x_.q4_cal_.data(), sizeof(uint32_t), q4x_.q4_cal_.size(), f);
                fclose(f);
                if (n == q4x_.q4_cal_.size()) {
                    q4x_.q4_cal_pairs_ = 1;
                    q4_hot_calibrate();
                } else {
                    si::logf("[q4] calibration file %s is short (%zu/%zu); ignored\n", cf, n, q4x_.q4_cal_.size());
                    q4x_.q4_cal_.clear();
                }
            }
        }
        // Full-residency layers hold every expert on the card and have no
        // runtime LRU upload; the pinned host mirror (18.8 GiB for this model)
        // was only needed for the one-time init fill.  Keep it only under the
        // host-CPU-miss diagnostic (which reads bank->hg/hu/hd) or the explicit
        // PF_Q4_PIN_KEEP override.
        const bool keep_pin = si::env::i32("PF_Q4_CPU_MISS", 0) != 0
                              || si::env::str("PF_Q4_FFCMP") != nullptr || si::env::flag("PF_Q4_PIN_KEEP");
        // The init fill / SM_LOAD / calibration/ uploads enqueue H2D copies
        // from this pinned source on the compute queues (in-order); the
        // sources must stay valid until those copies finish.
        if (!keep_pin && !q4x_.q4_pin_src_.empty()) {
            for (int d = 0; d < nd; d++) {
                if (!(multi_dev ? dev_kind_[(size_t)d] == 1 : cpu_mode)) {
                    dev_queue(d).wait();
                }
            }
        }
        if (!keep_pin && !q4x_.q4_pin_src_.empty()) {
            std::vector<void *> drop;
            size_t free_bytes = 0;
            int free_layers = 0;
            for (int il = 0; il < hp.n_layer; il++) {
                if (il >= (int)q4x_.q4_full_.size() || !q4x_.q4_full_[(size_t)il]) {
                    continue;
                }
                qwen4exp_state::q4_bank_t & b = q4x_.q4_bank_layer_[(size_t)il];
                if (!b.g || !b.hg || !b.hu || !b.hd) {
                    continue;
                }
                const layer_t & L = m.layers[(size_t)il];
                drop.push_back(b.hg);
                drop.push_back(b.hu);
                drop.push_back(b.hd);
                free_bytes += (size_t)E * (L.moe.gate_exps.plane_bytes + L.moe.up_exps.plane_bytes
                                           + L.moe.down_exps.plane_bytes);
                b.hg = b.hu = b.hd = nullptr;
                free_layers++;
            }
            if (!drop.empty()) {
                std::vector<std::pair<void *, int>> keep;
                keep.reserve(q4x_.q4_pin_src_.size());
                for (auto & pr : q4x_.q4_pin_src_) {
                    bool hit = false;
                    for (void * p : drop) {
                        if (p == pr.first) {
                            hit = true;
                            break;
                        }
                    }
                    if (hit) {
                        sycl::free(pr.first, q);
                    } else {
                        keep.push_back(pr);
                    }
                }
                q4x_.q4_pin_src_.swap(keep);
                si::logf("[q4] released pinned expert source: %d full-resident layer(s), %.1f GiB "
                                "(PF_Q4_PIN_KEEP=1 or a CPU-miss/FFCMP oracle keeps it)\n",
                        free_layers, (double)free_bytes / (1024.0 * 1024.0 * 1024.0));
            }
        }
        return;
    }
    if (si::env::flag("PF_Q4_BANK_TYPES")) {
        for (int il = 0; il < hp.n_layer; il++) {
            const int dev = multi_dev ? layer_dev_[(size_t)il] : 0;
            if (dev < 0 || dev >= nd || (multi_dev ? dev_kind_[(size_t)dev] : cpu_mode) == 1) {
                continue;
            }
            const layer_t & L = m.layers[(size_t)il];
            si::logf("[q4bank] cand il=%d dev=%d g=%u u=%u d=%u\n", il, dev, L.moe.gate_exps.type,
                    L.moe.up_exps.type, L.moe.down_exps.type);
        }
        return;
    }
    int nd_gpu = 0;
    for (int d = 0; d < nd; d++) {
        if ((multi_dev ? dev_kind_[(size_t)d] : (cpu_mode ? 1 : 0)) == 0) {
            nd_gpu++;
        }
    }
    if (nd_gpu == 0) {
        return;
    }
    const size_t per_dev = budget / (size_t)nd_gpu;
    std::vector<size_t> used((size_t)nd, 0);
    std::vector<int32_t *> sm((size_t)nd, nullptr);
    int nbank = 0;
    size_t total = 0;
    const char * bm = si::env::str("PF_Q4_BANK_MAX");
    const int bmax = bm ? std::max(0, atoi(bm)) : 1 << 30;
    const char * bs = si::env::str("PF_Q4_BANK_SKIP");
    const int bskip = bs ? std::max(0, atoi(bs)) : 0;
    for (int il = 0; il < hp.n_layer && nbank < bmax; il++) {
        if (il < bskip) {
            continue;
        }
        const int dev = multi_dev ? layer_dev_[(size_t)il] : 0;
        if (dev < 0 || dev >= nd || (multi_dev ? dev_kind_[(size_t)dev] : cpu_mode) == 1) {
            continue;
        }
        layer_t & L = m.layers[(size_t)il];
        // The GPU Q5_K gate/up (layer 2) and Q8_0 down (layers 4, 30) are not
        // output-validated; leave those layers on the host path.
        if (L.moe.gate_exps.type != 12 || L.moe.up_exps.type != 12 || L.moe.down_exps.type != 7) {
            continue;
        }
        const size_t bg = (size_t)L.moe.gate_exps.E * L.moe.gate_exps.plane_bytes;
        const size_t bu = (size_t)L.moe.up_exps.E * L.moe.up_exps.plane_bytes;
        const size_t bd = (size_t)L.moe.down_exps.E * L.moe.down_exps.plane_bytes;
        const size_t need = bg + bu + bd;
        if (used[(size_t)dev] + need > per_dev) {
            continue;
        }
        if (!sm[(size_t)dev]) {
            int32_t * mdev = (int32_t *)dev_alloc_on(dev, (size_t)L.moe.gate_exps.E * sizeof(int32_t));
            std::vector<int32_t> mh((size_t)L.moe.gate_exps.E);
            for (int e = 0; e < L.moe.gate_exps.E; e++) {
                mh[(size_t)e] = e;
            }
            dev_queue(dev).memcpy(mdev, mh.data(), mh.size() * sizeof(int32_t));
            sm[(size_t)dev] = mdev;
        }
        qwen4exp_state::q4_bank_t b;
        b.g = dev_alloc_on(dev, bg);
        b.u = dev_alloc_on(dev, bu);
        b.d = dev_alloc_on(dev, bd + 256);
        if (!b.g || !b.u || !b.d) {
            throw std::runtime_error("qwen4exp: VRAM expert bank allocation failed (lower --moe-vram-mb)");
        }
        b.sg = L.moe.gate_exps.plane_bytes;
        b.su = L.moe.up_exps.plane_bytes;
        b.sd = L.moe.down_exps.plane_bytes;
        b.sm = sm[(size_t)dev];
        sycl::queue & qd = dev_queue(dev);
        qd.memcpy(b.g, L.moe.gate_exps.data, bg);
        qd.memcpy(b.u, L.moe.up_exps.data, bu);
        qd.memcpy(b.d, L.moe.down_exps.data, bd);
        q4x_.q4_bank_layer_[(size_t)il] = b;
        if (si::env::flag("PF_Q4_BANKCHK")) {
            auto chk = [&](const char * nm, void * dp, const void * sp, size_t bytes) {
                std::vector<uint8_t> got(256), want(256);
                const size_t off = std::min(bytes > 256 ? bytes - 256 : 0, (size_t)5 * 4096);
                qd.memcpy(got.data(), (const char *)dp + off, 256).wait();
                memcpy(want.data(), (const char *)sp + off, 256);
                int bad = 0;
                for (int i = 0; i < 256; i++) {
                    bad += got[(size_t)i] != want[(size_t)i];
                }
                si::logf("[q4bank] il=%d %s dev=%p host=%p bad=%d\n", il, nm, dp, sp, bad);
            };
            si::logf("[q4bank] il=%d g=%p u=%p d=%p types g=%u u=%u d=%u\n", il, b.g, b.u, b.d,
                    L.moe.gate_exps.type, L.moe.up_exps.type, L.moe.down_exps.type);
            chk("g", b.g, L.moe.gate_exps.data, bg);
            chk("u", b.u, L.moe.up_exps.data, bu);
            // A repacked layer's device down plane is the panel layout, not the
            // mmap's raw Q5_1 blocks; this bank path does not repack today, so
            // b.hd is null and the mmap is the source, but keep the comparison
            // honest if that changes.
            chk("d", b.d, b.q5sb ? (const void *)b.hd : (const void *)L.moe.down_exps.data, bd);
        }
        used[(size_t)dev] += need;
        total += need;
        nbank++;
    }
    if (nbank) {
        si::logf("[q4] VRAM expert bank: %d of %d layers (%.1f MiB total, %zu MiB/device budget)\n", nbank,
                hp.n_layer, (double)total / (1024.0 * 1024.0), per_dev / (1024ull * 1024ull));
    }
}

void engine::q4_hot_calibrate() {
    const int E = m.hp.n_expert;
    if (q4x_.q4_hot_r_ <= 0 || q4x_.q4_cal_.empty()) {
        return;
    }
    // One-shot: the bank is a cache of the first prefill's frequency set and
    // the LRU owns it from the first decode step on.  Re-running this would
    // shuffle every slot (one upload per moved expert) for no new information.
    q4x_.q4_cal_done_ = true;
    size_t bytes = 0;
    int layers = 0;
    size_t copied = 0;
    std::vector<int> order((size_t)E);
    for (int il = 0; il < m.hp.n_layer; il++) {
        qwen4exp_state::q4_bank_t & b = q4x_.q4_bank_layer_[(size_t)il];
        if (!b.g) {
            continue;
        }
        const int R = b.r > 0 ? b.r : q4x_.q4_hot_r_;
        const layer_t & L = m.layers[(size_t)il];
        const uint32_t * c = &q4x_.q4_cal_[(size_t)il * (size_t)E];
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int bb) {
            if (c[a] != c[bb]) {
                return c[a] > c[bb];
            }
            return a < bb;
        });
        std::vector<int32_t> sm((size_t)E, -1);
        for (int i = 0; i < R; i++) {
            sm[(size_t)order[(size_t)i]] = i;
        }
        const int dev = multi_dev ? layer_dev_[(size_t)il] : 0;
        sycl::queue & qd = dev_queue(dev);
        // Read the H2D source from the pinned mirror when it exists: the GGUF
        // mmap is pageable (a blocking copy) and its expert pages may have
        // been dropped after the prefill, while the mirror is the same bytes
        // already resident for the LRU uploads.
        const bool pin = b.hg && b.hu && b.hd;
        const char * gsrc = pin ? (const char *)b.hg : (const char *)L.moe.gate_exps.data;
        const char * usrc = pin ? (const char *)b.hu : (const char *)L.moe.up_exps.data;
        const char * dsrc = pin ? (const char *)b.hd : (const char *)L.moe.down_exps.data;
        qd.memcpy(b.sm, sm.data(), (size_t)E * sizeof(int32_t));
        int32_t * old = &q4x_.q4_sm_host_[(size_t)il * (size_t)E];
        const size_t rgb = L.moe.gate_exps.plane_bytes, rub = L.moe.up_exps.plane_bytes,
                     rdb = L.moe.down_exps.plane_bytes;
        for (int i = 0; i < R; i++) {
            const int e = order[(size_t)i];
            if (old[(size_t)e] == i) {
                continue; // already in this slot from the previous calibration
            }
            if (b.u4_slots) {
                q4_upload_u4(dev, (char *)b.g + (size_t)i * b.sg, gsrc + (size_t)e * rgb, usrc + (size_t)e * rub,
                             L.moe.gate_exps.type, (int)m.hp.n_embd, (int)m.hp.n_ff_exp, b.cb4, false);
            } else if (!b.u4) {
                qd.memcpy((char *)b.g + (size_t)i * b.sg, gsrc + (size_t)e * rgb, b.sg);
                qd.memcpy((char *)b.u + (size_t)i * b.su, usrc + (size_t)e * rub, b.su);
            }
            qd.memcpy((char *)b.d + (size_t)i * b.sd, dsrc + (size_t)e * rdb, b.sd);
            copied++;
        }
        std::memcpy(old, sm.data(), (size_t)E * sizeof(int32_t));
        bytes += (size_t)R * (b.sg + b.su + b.sd);
        layers++;
    }
    q4x_.q4_hot_ready_ = true;
    const size_t pairs = q4x_.q4_cal_pairs_;
    std::fill(q4x_.q4_cal_.begin(), q4x_.q4_cal_.end(), 0);
    q4x_.q4_cal_pairs_ = 0;
    si::logf("[q4] hot calibration: %d..%d slots/layer on %d layers, %zu experts copied, %.1f GiB, %zu pairs\n",
            q4x_.q4_hot_r_, q4x_.q4_hot_r_ == 0 ? 0 : q4x_.R_cur_.empty() ? 0 : q4x_.R_cur_[0], layers, copied,
            (double)bytes / (1024.0 * 1024.0 * 1024.0), pairs);
    const char * sf = si::env::str("PF_Q4_SM_SAVE");
    if (sf) {
        FILE * f = fopen(sf, "wb");
        if (f) {
            fwrite(q4x_.q4_sm_host_.data(), sizeof(int32_t), q4x_.q4_sm_host_.size(), f);
            fclose(f);
            si::logf("[q4] hot calibration: slot map saved to %s\n", sf);
        }
    }
}

} // namespace si
