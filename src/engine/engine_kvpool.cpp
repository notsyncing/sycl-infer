#include "log.h"

#include "engine.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace si {

// byte-sized device allocation (KV pools when they are not virtual USM)
static void * dalloc_bytes(sycl::queue & q, size_t bytes, bool host) {
    void * p = host ? sycl::malloc_host(bytes, q) : sycl::malloc_device(bytes, q);
    if (!p) {
        throw std::runtime_error("device alloc failed");
    }
    return p;
}
// ---------------------------------------------------------------------------
// Dynamic KV block pool.
//
// The pool address range is reserved once (virtual USM) so every pointer the
// recorded graphs hold stays valid; physical memory is committed in extents on
// demand up to `pool_cap` blocks.  Blocks are handed out lowest-id-first, so a
// completely free top extent can be unmapped again (shrink).  If the backend
// has no virtual USM support the pool falls back to a plain fixed allocation
// of the initial size.
size_t engine::kv_block_bytes() const {
    return (size_t)m.hp.n_head_kv * kBlockSize * kv_dtype_row_bytes(kv_k_dtype(), m.hp.head_dim);
}

size_t engine::kv_v_block_bytes() const {
    return (size_t)m.hp.n_head_kv * kBlockSize * kv_dtype_row_bytes(kv_v_dtype(), m.hp.head_dim);
}

size_t engine::kv_block_elem_off(int which, int layer, int block) const {
    const kv_dtype_t dt = which ? kv_v_dtype() : kv_k_dtype();
    const size_t esz = kv_dtype_bytes(dt);
    const size_t stride = which ? kv_v_layer_stride : kv_layer_stride;
    if (esz == 0 || stride < esz) {
        return 0;
    }
    // kv_layer_stride is a *byte* stride over n_blocks blocks of one layer, and
    // both storage types lay a layer out as exactly `stride / element size`
    // elements, so the layer's element span is stride / esz.
    const size_t layer_elems = stride / esz;
    return (size_t)layer * layer_elems + (size_t)block * (kv_dtype_row_bytes(dt, m.hp.head_dim)
                                                             ? (size_t)m.hp.n_head_kv * kBlockSize
                                                                   * m.hp.head_dim
                                                             : 0);
}

void engine::kv_read_vec(int layer, int which, size_t elem_off, float * dst, int n) {
    const kv_dtype_t dt = which ? kv_v_dtype() : kv_k_dtype();
    const int esz = kv_dtype_bytes(dt);
    // The pool base is per *device*, not per engine: in multi-device mode only
    // dev_kpool_ is allocated and the d_kpool member stays null, so reading
    // through it left the caller's buffer untouched and reported a perfect
    // match against zeros.  Resolve the layer's slice the way every producer
    // does (kv_layer_ptrs), and read it with that device's queue.
    const char * bk = nullptr, * bv = nullptr, * bks = nullptr, * bvs = nullptr;
    kv_layer_ptrs(layer, bk, bv, bks, bvs);
    const void * base = which ? (const void *)bv : (const void *)bk;
    const void * sbase_all = which ? (const void *)bvs : (const void *)bks;
    sycl::queue & rq = dev_queue(attn_dev(layer));
    if (!base || !dst || n <= 0) {
        return;
    }
    if (dt == kv_dtype_t::i8) {
        // elem_off indexes the paged element grid
        // [n_blocks][n_head_kv][kBlockSize][head_dim]; each (unit = block x kv
        // head) is [kBlockSize rows of head_dim int8][scale plane of
        // kBlockSize x head_dim/32 fp16].  Fetch the data range and the scale
        // planes of the touched units, then dequantize on the host.
        const int hd = m.hp.head_dim;
        const int nq = hd / kI8Q;
        std::vector<uint8_t> tmp((size_t)n);
        rq.memcpy(tmp.data(), (const int8_t *)base + elem_off, (size_t)n).wait();
        const size_t r0 = elem_off / hd, r1 = (elem_off + (size_t)n - 1) / hd;
        std::vector<sycl::half> sc((r1 - r0 + 1) * (size_t)nq);
        const void * sbase = sbase_all;
        for (size_t r = r0; r <= r1; r++) {
            rq.memcpy(&sc[(r - r0) * nq], (const sycl::half *)sbase + r * nq, (size_t)nq * 2).wait();
        }
        for (int i = 0; i < n; i++) {
            const size_t e = elem_off + (size_t)i;
            const size_t row = e / hd;
            dst[i] = (float)(int8_t)tmp[(size_t)i] * (float)sc[(row - r0) * nq + (e % hd) / kI8Q];
        }
        return;
    }
    if (dt == kv_dtype_t::i4) {
        // two nibbles per byte; the scale plane is the same as i8.  `elem_off`
        // indexes the element grid, so the byte range is [elem_off/2, (end)/2].
        const int hd = m.hp.head_dim;
        const int nq = hd / kI8Q;
        const size_t b0 = elem_off / 2;
        const size_t b1 = (elem_off + (size_t)n + 1) / 2;
        std::vector<uint8_t> tmp(b1 - b0);
        rq.memcpy(tmp.data(), (const uint8_t *)base + b0, tmp.size()).wait();
        const size_t r0 = elem_off / hd, r1 = (elem_off + (size_t)n - 1) / hd;
        std::vector<sycl::half> sc((r1 - r0 + 1) * (size_t)nq);
        const void * sbase = sbase_all;
        for (size_t r = r0; r <= r1; r++) {
            rq.memcpy(&sc[(r - r0) * nq], (const sycl::half *)sbase + r * nq, (size_t)nq * 2).wait();
        }
        for (int i = 0; i < n; i++) {
            const size_t e = elem_off + (size_t)i;
            const size_t row = e / hd;
            const uint8_t byte = tmp[e / 2 - b0];
            const int v = (e & 1) ? (byte >> 4) : (byte & 0xF);
            dst[i] = (float)((v ^ 8) - 8) * (float)sc[(row - r0) * nq + (e % hd) / kI8Q];
        }
        return;
    }
    if (esz == 4) {
        rq.memcpy((char *)dst, (const char *)base + elem_off * 4, (size_t)n * 4).wait();
        return;
    }
    std::vector<uint8_t> tmp((size_t)n * esz);
    rq.memcpy((char *)tmp.data(), (const char *)base + elem_off * esz, tmp.size()).wait();
    for (int i = 0; i < n; i++) {
        dst[i] = kv_ld_host(dt, tmp.data(), (size_t)i);
    }
}

int engine::attn_layers() const {
    int n = 0;
    for (int il = 0; il < m.hp.n_layer; il++) {
        n += !m.hp.is_recr(il);
    }
    // The MTP draft head is a full-attention layer with its own paged KV slice,
    // stored last (index n-1).  Keeping it inside attn_layers() makes the pool
    // sizing, the prefix-cache block blob and its serialize/deserialize loops
    // cover it with no extra plumbing.
    if (mtp.mtp_on && mp_ && mp_->spec.mtp) {
        n += 1;
    }
    return n;
}

// number of full-attention layers of the *main* model (without the MTP layer)
static int main_attn_layers(const hparams & hp) {
    int n = 0;
    for (int il = 0; il < hp.n_layer; il++) {
        n += !hp.is_recr(il);
    }
    return n;
}

void engine::kv_layer_ptrs(int a, const char *& kp, const char *& vp, const char *& ksc, const char *& vsc) const {
    if (multi_dev) {
        if (mtp.mtp_on && mp_ && mp_->spec.mtp && a == main_attn_layers(m.hp)) {
            // the MTP draft layer's KV lives on its own backend (--mtp-device),
            // as that partition's last attention slice
            const size_t md = (mtp.mtp_dev >= 0 && (size_t)mtp.mtp_dev < dev_kpool_.size()) ? (size_t)mtp.mtp_dev : 0;
            const int la = mtp.mtp_attn_local_;
            kp = (const char *)dev_kpool_[md] + (size_t)la * kv_layer_stride;
            vp = (const char *)dev_vpool_[md] + (size_t)la * kv_v_layer_stride;
            ksc = dev_kscales_[md] ? (const char *)dev_kscales_[md] + (size_t)la * kv_scale_stride : nullptr;
            vsc = dev_vscales_[md] ? (const char *)dev_vscales_[md] + (size_t)la * kv_v_scale_stride : nullptr;
            return;
        }
        // global attention layer `a` is stored in the pool of the device that
        // computes its layer, at that device's local attention index
        int il = -1, na = 0;
        for (int t = 0; t < m.hp.n_layer; t++) {
            if (!m.hp.is_recr(t)) {
                if (na++ == a) {
                    il = t;
                    break;
                }
            }
        }
        const int d = layer_dev_[(size_t)il];
        const int la = layer_attn_local_[(size_t)il];
        kp = (const char *)dev_kpool_[(size_t)d] + (size_t)la * kv_layer_stride;
        vp = (const char *)dev_vpool_[(size_t)d] + (size_t)la * kv_v_layer_stride;
        ksc = dev_kscales_[(size_t)d] ? (const char *)dev_kscales_[(size_t)d] + (size_t)la * kv_scale_stride : nullptr;
        vsc = dev_vscales_[(size_t)d] ? (const char *)dev_vscales_[(size_t)d] + (size_t)la * kv_v_scale_stride : nullptr;
        return;
    }
    kp = (const char *)d_kpool + (size_t)a * kv_layer_stride;
    vp = (const char *)d_vpool + (size_t)a * kv_v_layer_stride;
    ksc = d_kscales ? (const char *)d_kscales + (size_t)a * kv_scale_stride : nullptr;
    vsc = d_vscales ? (const char *)d_vscales + (size_t)a * kv_v_scale_stride : nullptr;
}

// The control plane's view of the devices (docs/design/16-router.md §7.3).
// The router asks the worker this over the JSON-RPC control plane, and uses
// the free memory reported AFTER the load to decide whether the next model
// of the same device group fits.
std::vector<engine::device_mem_info> engine::device_memory() const {
    std::vector<device_mem_info> out;

    // The devices this engine runs on: the primary queue in the single-device
    // case, one per partition in the multi-device case.
    std::vector<const sycl::queue *> queues;
    if (multi_dev) {
        for (size_t d = 0; d < dev_queues_.size(); d++) {
            queues.push_back(dev_queues_[d]);
        }
    } else {
        queues.push_back(&q);
    }

    // The KV bytes per device: in the multi-device case each partition holds
    // the attention layers it computes (the same split kv_setup() allocates);
    // in the single-device case everything is on the primary queue.
    std::vector<uint64_t> kv_bytes(queues.size(), 0);
    if (multi_dev) {
        std::vector<int> local_attn(queues.size(), 0);
        for (int il = 0; il < m.hp.n_layer; il++) {
            if (!m.hp.is_recr(il) && layer_dev_[(size_t)il] >= 0 &&
                (size_t)layer_dev_[(size_t)il] < local_attn.size()) {
                local_attn[(size_t)layer_dev_[(size_t)il]]++;
            }
        }
        if (mtp.mtp_on && mp_ && mp_->spec.mtp && mtp.mtp_dev >= 0 && (size_t)mtp.mtp_dev < local_attn.size()) {
            local_attn[(size_t)mtp.mtp_dev]++;
        }
        for (size_t d = 0; d < local_attn.size(); d++) {
            kv_bytes[d] = ((uint64_t)kv_layer_stride + (uint64_t)kv_v_layer_stride) * (uint64_t)local_attn[d];
        }
    } else {
        kv_bytes[0] = (uint64_t)kv_bytes_total();
    }

    for (size_t i = 0; i < queues.size(); i++) {
        if (!queues[i]) {
            continue;
        }
        device_mem_info info;
        info.index = (int)i;
        info.kv_bytes = kv_bytes[i];
        if ((size_t)i < dev_used_bytes_.size()) {
            info.used_bytes = dev_used_bytes_[(size_t)i];
        }
        try {
            const sycl::device d = queues[i]->get_device();
            info.name = d.get_info<sycl::info::device::name>();
            info.total_vram_bytes = (uint64_t)d.get_info<sycl::info::device::global_mem_size>();
            // Best effort: not every backend implements the free-memory
            // aspect, and where it does exist it does NOT count the SYCL
            // allocations (the Level Zero backend reported 13 GB free on a
            // card holding 9 GB of weights).  So it is reported, but the
            // admission uses the model-side number below.
            if (d.has(sycl::aspect::ext_intel_free_memory)) {
                info.driver_free_vram_bytes = (uint64_t)d.get_info<sycl::ext::intel::info::device::free_memory>();
            }
        } catch (const std::exception &) {
            // A device that cannot be queried is reported without its memory
            // figures rather than not at all.
        }
        if (info.total_vram_bytes > info.used_bytes) {
            // What this model leaves on the card.  The model's own accounting
            // over-counts a little (the cumulative allocations count the
            // prefix cache's churn), so this free figure is an
            // UNDER-estimate - the safe direction for an admission decision.
            info.free_vram_bytes = info.total_vram_bytes - info.used_bytes;
        }
        out.push_back(info);
    }
    return out;
}

int engine::attn_dev(int a) const {
    if (!multi_dev) {
        return 0;
    }
    if (mtp.mtp_on && mp_ && mp_->spec.mtp && a == main_attn_layers(m.hp)) {
        return mtp.mtp_dev;
    }
    int na = 0;
    for (int t = 0; t < m.hp.n_layer; t++) {
        if (!m.hp.is_recr(t)) {
            if (na++ == a) {
                return layer_dev_[(size_t)t];
            }
        }
    }
    return 0;
}

void engine::kv_setup(int n_attn, int initial_blocks) {
    if (owns_kv_pool()) {
        // deepseek41 owns its sliding-window and group-shared compressed caches
        // (arch/deepseek41/forward_host.cpp / arch/deepseek41/forward_gpu.cpp) and never touches the paged
        // pool.  engine.cpp already sets n_blocks = 1, but the multi-device
        // branch below re-derives n_blocks from pool_cap and commits the whole
        // context: 4096 blocks x 16 KB x 20 attention layers = 1.28 GB per card
        // at ctx 128k, which is what made the split bank miss at depth.
        initial_blocks = 1;
        pool_cap = 1;
        if (aops_ && aops_->decode_batch) {
            // This model owns its KV (per-visit rings) but is driven by the
            // scheduler's batched decode: the scheduler still hands out block
            // ids for its own bookkeeping (one per sequence per block), so the
            // id space must span the concurrent slots, even though the model
            // never reads the paged pool.  Commit ids only; the multi-device
            // branch below skips the real allocation.
            const int bps = (std::max(1, max_seq) + kBlockSize - 1) / kBlockSize;
            pool_cap = std::max(1, std::min((int)kMaxB, max_slots) * bps);
            kv_bookkeeping_only = true;
        }
    }
    const size_t block_bytes = kv_block_bytes();
    const size_t v_block_bytes = kv_v_block_bytes();
    const bool has_scales = kv_dtype_has_scales(kv_k_dtype()) || kv_dtype_has_scales(kv_v_dtype());
    if (multi_dev) {
        // One committed pool per device, holding only the attention layers that
        // device computes.  Block ids are global, so the same block table works
        // for every pool; only the per-layer base differs.
        (void)n_attn;
        n_blocks = pool_cap;
        kv_virtual = false;
        kv_layer_stride = (size_t)n_blocks * block_bytes;
        kv_v_layer_stride = (size_t)n_blocks * v_block_bytes;
        const int ndev = (int)backends_.size();
        std::vector<int> local_attn((size_t)ndev, 0);
        for (int il = 0; il < m.hp.n_layer; il++) {
            if (!m.hp.is_recr(il)) {
                local_attn[(size_t)layer_dev_[il]]++;
            }
        }
        if (mtp.mtp_on && mp_ && mp_->spec.mtp) {
            // the MTP draft layer's KV lives on --mtp-device, after that
            // partition's own attention layers
            const int md = (mtp.mtp_dev >= 0 && mtp.mtp_dev < ndev) ? mtp.mtp_dev : 0;
            mtp.mtp_attn_local_ = local_attn[(size_t)md];
            local_attn[(size_t)md]++;
        }
        dev_kpool_.assign((size_t)ndev, nullptr);
        dev_vpool_.assign((size_t)ndev, nullptr);
        dev_kscales_.assign((size_t)ndev, nullptr);
        dev_vscales_.assign((size_t)ndev, nullptr);
        if (kv_bookkeeping_only) {
            // Pointers stay valid (one block) so nothing dereferences null, but
            // the model never reads them; the block ids below are pure
            // bookkeeping for the scheduler.
            for (int d = 0; d < ndev; d++) {
                const int na = local_attn[(size_t)d];
                if (na <= 0) {
                    continue;
                }
                dev_kpool_[(size_t)d] = dev_alloc_on(d, block_bytes * (size_t)na);
                dev_vpool_[(size_t)d] = dev_alloc_on(d, v_block_bytes * (size_t)na);
            }
            block_used_.assign((size_t)pool_cap, 0);
            block_extent_.assign((size_t)pool_cap, -1);
            pc_block_node_.assign((size_t)pool_cap, -1);
            pool_initial = pool_cap;
            pool_blocks = pool_cap;
            for (int b = 0; b < pool_cap; b++) {
                free_blocks_.push(b);
            }
            return;
        }
        if (has_scales) {
            kv_scale_stride =
                (size_t)n_blocks * m.hp.n_head_kv * kBlockSize * (m.hp.head_dim / kI8Q) * sizeof(sycl::half);
            kv_v_scale_stride = kv_scale_stride;
        }
        for (int d = 0; d < ndev; d++) {
            const int na = local_attn[(size_t)d];
            if (na <= 0) {
                continue;
            }
            dev_kpool_[(size_t)d] = dev_alloc_on(d, (size_t)n_blocks * block_bytes * (size_t)na);
            dev_vpool_[(size_t)d] = dev_alloc_on(d, (size_t)n_blocks * v_block_bytes * (size_t)na);
            if (has_scales) {
                const size_t scale_bytes = kv_scale_stride * (size_t)na;
                dev_kscales_[(size_t)d] = dev_alloc_on(d, scale_bytes);
                dev_vscales_[(size_t)d] = dev_alloc_on(d, kv_v_scale_stride * (size_t)na);
            }
        }
        // SIZED BY pool_cap, NOT BY n_blocks.  A block index legitimately reaches
        // pool_cap - 1: kv_grow() hands out indices up to pool_blocks - 1 and
        // pool_blocks grows toward pool_cap at run time, while n_blocks is only the
        // INITIAL committed count.  Sizing to n_blocks is an out-of-bounds read AND
        // write the moment the pool grows, which is what this is.
        block_used_.assign((size_t)pool_cap, 0);
        block_extent_.assign((size_t)pool_cap, -1);
        pc_block_node_.assign((size_t)pool_cap, -1);
        pool_initial = pool_cap;
        pool_blocks = 0;
        kv_grow(pool_cap);
        return;
    }
    if (cpu_mode) {
        // Host KV: no virtual-memory machinery; commit the whole reserved range
        // up front as host USM and hand the blocks out through the normal free
        // list (kv_grow only does bookkeeping when kv_virtual is false).
        initial_blocks = pool_cap;
        kv_virtual = false;
        n_blocks = initial_blocks;
        kv_layer_stride = (size_t)n_blocks * block_bytes;
        kv_v_layer_stride = (size_t)n_blocks * v_block_bytes;
        if (has_scales) {
            kv_scale_stride =
                (size_t)n_blocks * m.hp.n_head_kv * kBlockSize * (m.hp.head_dim / kI8Q) * sizeof(sycl::half);
            kv_v_scale_stride = kv_scale_stride;
            d_kscales = dalloc_bytes(q, kv_scale_stride * n_attn, true);
            d_vscales = dalloc_bytes(q, kv_v_scale_stride * n_attn, true);
            if (!d_kscales || !d_vscales) {
                throw std::runtime_error("int8 KV scale planes failed");
            }
        }
        // pool_cap, not n_blocks - see the note at the other assign() above.  THIS
        // IS THE SITE THAT WAS BROKEN: n_blocks is initial_blocks here, and with an
        // automatic cap (kv_cap_mb = -1) pool_cap exceeds it, so every block past
        // the initial count indexed off the end of three host vectors.  Symptom, on
        // the 35B A3B / 2x A770 at 16384-token depth: the pool grew from 512 to 528
        // blocks and the decode stream stopped being reproducible, three distinct
        // token-stream hashes out of six runs, with the PREFILL logits already
        // differing by ~5% (prefill argmax margin 8.52 vs 7.68, l1 23.28 vs 22.16)
        // while the argmax itself agreed - which is why it survived as "decode is
        // flaky" and is really a host-side heap overflow corrupting block state.
        // `initial_blocks` is clamped to pool_cap just above (line ~313), so pool_cap
        // is the safe and sufficient size here.
        block_used_.assign((size_t)pool_cap, 0);
        block_extent_.assign((size_t)pool_cap, -1);
        pc_block_node_.assign((size_t)pool_cap, -1);
        pool_initial = initial_blocks;
        pool_blocks = 0;
        d_kpool = dalloc_bytes(q, (size_t)initial_blocks * block_bytes * n_attn, true);
        d_vpool = dalloc_bytes(q, (size_t)initial_blocks * v_block_bytes * n_attn, true);
        kv_grow(initial_blocks);
        return;
    }
    const size_t mb2 = (size_t)2 << 20;
    // Level Zero requires mappings of >= 2 MB to be 2 MB aligned, so the whole
    // layout (layer stride and extent starts) is kept on 2 MB boundaries.
    // With fp32 KV a block is 64 KB (32 blocks = 2 MB); a 2-byte element type
    // halves that, so the granule is derived from the block size.  K and V may
    // have different block sizes (--kv-type i4:i8), so the granule is the common
    // multiple of the two.
    const int align_k = (int)std::max<size_t>(1, (mb2 + block_bytes - 1) / block_bytes);
    const int align_v = (int)std::max<size_t>(1, (mb2 + v_block_bytes - 1) / v_block_bytes);
    const int align = align_k / (int)std::gcd(align_k, align_v) * align_v;
    kv_align_blocks = align;
    if (pool_cap < align) {
        pool_cap = align;
    }
    if (pool_cap % align) {
        pool_cap = (pool_cap + align - 1) / align * align;
    }
    if (initial_blocks > pool_cap) {
        initial_blocks = pool_cap;
    }
    if (initial_blocks % align) {
        initial_blocks = (initial_blocks + align - 1) / align * align;
    }
    if (initial_blocks > pool_cap) {
        initial_blocks = pool_cap;
    }

    bool ok = false;
    const size_t k_reserve = (((size_t)pool_cap * block_bytes * n_attn) + (size_t)(1 << 20) - 1) / (size_t)(1 << 20) * (size_t)(1 << 20);
    const size_t v_reserve = (((size_t)pool_cap * v_block_bytes * n_attn) + (size_t)(1 << 20) - 1) / (size_t)(1 << 20) * (size_t)(1 << 20);
    try {
        const size_t gran = sx::get_mem_granularity(q.get_device(), q.get_context());
        kv_vbase = sx::reserve_virtual_mem((k_reserve + gran - 1) / gran * gran, q.get_context());
        kv_vbase_v = sx::reserve_virtual_mem((v_reserve + gran - 1) / gran * gran, q.get_context());
        kv_reserve_bytes = (k_reserve + gran - 1) / gran * gran;
        kv_reserve_bytes_v = (v_reserve + gran - 1) / gran * gran;
        ok = kv_vbase != 0 && kv_vbase_v != 0;
        kv_map2 = ok && kv_vbase % mb2 == 0 && kv_vbase_v % mb2 == 0 && ((size_t)pool_cap * block_bytes) % mb2 == 0
                  && ((size_t)pool_cap * v_block_bytes) % mb2 == 0;
    } catch (const std::exception & ex) {
        si::logf("[kv] virtual USM unavailable (%s)\n", ex.what());
    }
    kv_virtual = ok;
    if (kv_virtual && !kv_map2) {
        // sub-2 MB mappings only need 64 KB alignment (guaranteed by the
        // reservation), so growth is limited to extents below 2 MB
        kv_map2 = false;
        if (initial_blocks > 16) {
            initial_blocks = 16;
        }
        si::logf("[kv] reservation is not 2 MB aligned: growth uses <2 MB extents\n");
    }
    if (!kv_virtual) {
        // fixed pool fallback: no growth, no shrink
        pool_cap = initial_blocks;
        n_blocks = initial_blocks; // kv_layer_stride / reservation shrink with it
        kv_layer_stride = (size_t)n_blocks * kv_block_bytes();
        kv_v_layer_stride = (size_t)n_blocks * kv_v_block_bytes();
    } else {
        n_blocks = pool_cap;
        kv_layer_stride = (size_t)n_blocks * kv_block_bytes();
        kv_v_layer_stride = (size_t)n_blocks * kv_v_block_bytes();
    }
    // int8/i4: separate fp16 scale planes, indexed like the data pool (one plane
    // per layer for K and V).  They are tiny (head_dim/32 halves per row) and
    // do not participate in the virtual-memory growth.
    if (has_scales) {
        kv_scale_stride = (size_t)n_blocks * m.hp.n_head_kv * kBlockSize * (m.hp.head_dim / kI8Q) * sizeof(sycl::half);
        kv_v_scale_stride = kv_scale_stride;
        d_kscales = dalloc_bytes(q, kv_scale_stride * n_attn, cpu_mode);
        d_vscales = dalloc_bytes(q, kv_v_scale_stride * n_attn, cpu_mode);
        if (!d_kscales || !d_vscales) {
            throw std::runtime_error("int8 KV scale planes failed");
        }
    }
    // pool_cap, not n_blocks - see above.  Equal here (pool_cap = initial_blocks on
    // the fixed-pool path) but written once so the three sites cannot disagree.
    block_used_.assign((size_t)pool_cap, 0);
    block_extent_.assign((size_t)pool_cap, -1);
    pc_block_node_.assign((size_t)pool_cap, -1);
    pool_initial = initial_blocks;
    pool_blocks = 0;
    if (!kv_virtual) {
        d_kpool = dalloc_bytes(q, (size_t)initial_blocks * block_bytes * n_attn, cpu_mode);
        d_vpool = dalloc_bytes(q, (size_t)initial_blocks * v_block_bytes * n_attn, cpu_mode);
        kv_grow(initial_blocks);
        return;
    }
    d_kpool = (void *)kv_vbase;
    d_vpool = (void *)kv_vbase_v;
    kv_initializing = true;
    const bool ok0 = kv_grow(initial_blocks);
    kv_initializing = false;
    if (!ok0) {
        throw std::runtime_error("KV pool reservation failed");
    }
    pool_print("init");
}

// commit up to `want` more blocks (bounded by the cap)
bool engine::kv_grow(int want) {
    if (want < 1 || pool_blocks >= pool_cap) {
        return false;
    }
    if (kv_map2) {
        // keep extent starts on 2 MB boundaries (see kv_setup)
        const int a = std::max(1, kv_align_blocks);
        want = (want + a - 1) / a * a;
    } else if (want > 16) {
        want = 16;
    }
    const int count = std::min(want, pool_cap - pool_blocks);
    const int first = pool_blocks;
    const size_t bytes = (size_t)count * kv_block_bytes();
    const size_t v_bytes = (size_t)count * kv_v_block_bytes();
    size_t map_bytes = bytes;
    size_t map_v_bytes = v_bytes;
    try {
        const size_t gran = sx::get_mem_granularity(q.get_device(), q.get_context());
        map_bytes = ((bytes + gran - 1) / gran) * gran;
        map_v_bytes = ((v_bytes + gran - 1) / gran) * gran;
    } catch (...) {
    }
    kv_extent ex;
    ex.first = first;
    ex.count = count;
    ex.map_bytes = map_bytes;
    ex.map_v_bytes = map_v_bytes;
    try {
        if (kv_virtual) {
            const size_t layer_bytes = (size_t)n_blocks * kv_block_bytes();
            const size_t layer_bytes_v = (size_t)n_blocks * kv_v_block_bytes();
            const int na = attn_layers();
            ex.phys_k.reserve(na);
            ex.phys_v.reserve(na);
            for (int il = 0; il < na; il++) {
                const uintptr_t off = (uintptr_t)il * layer_bytes + (uintptr_t)first * kv_block_bytes();
                auto pk = std::make_unique<sx::physical_mem>(q, map_bytes);
                pk->map(kv_vbase + off, map_bytes, sx::address_access_mode::read_write);
                ex.phys_k.push_back(std::move(pk));
                const uintptr_t offv = (uintptr_t)il * layer_bytes_v + (uintptr_t)first * kv_v_block_bytes();
                auto pv = std::make_unique<sx::physical_mem>(q, map_v_bytes);
                pv->map(kv_vbase_v + offv, map_v_bytes, sx::address_access_mode::read_write);
                ex.phys_v.push_back(std::move(pv));
            }
        }
    } catch (const std::exception & ex2) {
        // leave the extent unmapped; the blocks are simply not available
        si::logf("[kv] grow failed (%s): pool stays at %d blocks\n", ex2.what(), pool_blocks);
        return false;
    }
    for (int b = first; b < first + count; b++) {
        free_blocks_.push(b);
        block_extent_[b] = (int)kv_extents_.size();
    }
    kv_extents_.push_back(std::move(ex));
    extent_used_.push_back(0);
    pool_blocks += count;
    pool_grows++;
    if (kv_virtual && !kv_initializing) {
        pool_print("grow");
    }
    return true;
}

void engine::kv_shrink() {
    if (!kv_virtual) {
        return;
    }
    // only memory *above* the initial pool is given back: a burst that grew the
    // pool can release it, but the historical fixed pool never churns
    while (!kv_extents_.empty() && extent_used_.back() == 0 && kv_extents_.back().first >= pool_initial) {
        kv_extent ex = std::move(kv_extents_.back());
        // the extent's blocks are all free: drop them from the free list
        std::vector<int> keep;
        keep.reserve(free_blocks_.size());
        while (!free_blocks_.empty()) {
            int b = free_blocks_.top();
            free_blocks_.pop();
            if (b < ex.first || b >= ex.first + ex.count) {
                keep.push_back(b);
            }
        }
        for (int b : keep) {
            free_blocks_.push(b);
        }
        const size_t layer_bytes = (size_t)n_blocks * kv_block_bytes();
        const size_t layer_bytes_v = (size_t)n_blocks * kv_v_block_bytes();
        const int na = attn_layers();
        for (int il = 0; il < na && il < (int)ex.phys_k.size(); il++) {
            const uintptr_t off = (uintptr_t)il * layer_bytes + (uintptr_t)ex.first * kv_block_bytes();
            const uintptr_t offv = (uintptr_t)il * layer_bytes_v + (uintptr_t)ex.first * kv_v_block_bytes();
            sx::unmap((void *)(kv_vbase + off), ex.map_bytes, q.get_context());
            sx::unmap((void *)(kv_vbase_v + offv), ex.map_v_bytes, q.get_context());
        }
        ex.phys_k.clear();
        ex.phys_v.clear();
        for (int b = ex.first; b < ex.first + ex.count; b++) {
            block_extent_[b] = -1;
        }
        pool_blocks -= ex.count;
        kv_extents_.pop_back();
        extent_used_.pop_back();
        pool_shrinks++;
        pool_print("shrink");
    }
}

void engine::kv_release_pool() {
    if (multi_dev) {
        // per-device pools are device USM on the GPU (freed on that device's
        // own queue) and host USM on a CPU partition (freed on the primary q)
        const int ndev = (int)backends_.size();
        auto rel = [&](std::vector<void *> & v) {
            for (int d = 0; d < ndev && d < (int)v.size(); d++) {
                if (!v[(size_t)d]) {
                    continue;
                }
                if (dev_kind_[(size_t)d] == 1 || (size_t)d >= dev_queues_.size() || !dev_queues_[(size_t)d]) {
                    sycl::free(v[(size_t)d], q);
                } else {
                    sycl::free(v[(size_t)d], *dev_queues_[(size_t)d]);
                }
            }
            v.clear();
        };
        rel(dev_kpool_);
        rel(dev_vpool_);
        rel(dev_kscales_);
        rel(dev_vscales_);
        return;
    }
    if (kv_virtual) {
        const size_t layer_bytes = (size_t)n_blocks * kv_block_bytes();
        const size_t layer_bytes_v = (size_t)n_blocks * kv_v_block_bytes();
        const int na = attn_layers();
        for (auto & ex : kv_extents_) {
            for (int il = 0; il < na && il < (int)ex.phys_k.size(); il++) {
                const uintptr_t off = (uintptr_t)il * layer_bytes + (uintptr_t)ex.first * kv_block_bytes();
                const uintptr_t offv = (uintptr_t)il * layer_bytes_v + (uintptr_t)ex.first * kv_v_block_bytes();
                sx::unmap((void *)(kv_vbase + off), ex.map_bytes, q.get_context());
                sx::unmap((void *)(kv_vbase_v + offv), ex.map_v_bytes, q.get_context());
            }
            ex.phys_k.clear();
            ex.phys_v.clear();
        }
        kv_extents_.clear();
        if (kv_vbase) {
            sx::free_virtual_mem(kv_vbase, kv_reserve_bytes, q.get_context());
        }
        if (kv_vbase_v) {
            sx::free_virtual_mem(kv_vbase_v, kv_reserve_bytes_v, q.get_context());
        }
        kv_vbase = kv_vbase_v = 0;
        d_kpool = d_vpool = nullptr; // these pointed into the virtual reservation
    } else {
        if (d_kpool) {
            sycl::free(d_kpool, q);
        }
        if (d_vpool) {
            sycl::free(d_vpool, q);
        }
        d_kpool = d_vpool = nullptr;
    }
    // The scale planes are ordinary device/host allocations on both layouts;
    // the old virtual branch left them behind when rebuilding the pool.
    if (d_kscales) {
        sycl::free(d_kscales, q);
    }
    if (d_vscales) {
        sycl::free(d_vscales, q);
    }
    d_kscales = d_vscales = nullptr;
}

// Startup-only KV precision fallback for model-owned MTP.  Called after the
// KV pool exists but before any block/node/forward has been used: the pool is
// released, K/V step one precision lower in the order produced by
// kv_dtype_next_lower(), and the pool is rebuilt (accounting and PC byte sizes
// updated to match).  Returns false at i4, when no block can be freed safely,
// or when the engine has already used the pool.
bool engine::kv_downgrade_for_mtp(const char * why) {
    if (cpu_mode || owns_kv_pool() || kv_bookkeeping_only) {
        return false;
    }
    if (pool_used_blocks() != 0 || !pc_nodes_.empty()) {
        si::logf("[kv] MTP memory adaptation (%s) refused: KV pool already in use (%d blocks, %zu pc nodes)\n",
                 why ? why : "MTP", pool_used_blocks(), pc_nodes_.size());
        return false;
    }
    const kv_dtype_t ok = kv_k_dtype(), ov = kv_v_dtype();
    const kv_dtype_t nk = kv_dtype_next_lower(ok), nv = kv_dtype_next_lower(ov);
    if (nk == ok && nv == ov) {
        return false;
    }
    if (!kv_dtype_mix_ok(nk, nv)) {
        return false;
    }
    const size_t old_total_cap = kv_bytes_cap();
    const int ndev = multi_dev ? (int)backends_.size() : 1;
    if (multi_dev) {
        // kv_setup() allocated each device's local attention-layer slices with
        // dev_alloc_on(), so subtract those exact bytes before releasing; the
        // rebuild adds the new (smaller) pool through the same accounting and
        // bank/down-int8 sizing sees the true free memory afterwards.
        std::vector<int> local_attn((size_t)ndev, 0);
        for (int il = 0; il < m.hp.n_layer; il++) {
            if (!m.hp.is_recr(il) && layer_dev_[(size_t)il] >= 0 && layer_dev_[(size_t)il] < ndev) {
                local_attn[(size_t)layer_dev_[(size_t)il]]++;
            }
        }
        if (mtp.mtp_on && mp_ && mp_->spec.mtp && mtp.mtp_dev >= 0 && mtp.mtp_dev < ndev) {
            local_attn[(size_t)mtp.mtp_dev]++;
        }
        const bool old_scales = kv_dtype_has_scales(ok) || kv_dtype_has_scales(ov);
        for (int d = 0; d < ndev; d++) {
            if (local_attn[(size_t)d] <= 0 || (size_t)d >= dev_used_bytes_.size()) {
                continue;
            }
            const size_t per_dev = (kv_layer_stride + kv_v_layer_stride) * (size_t)local_attn[(size_t)d]
                                   + (old_scales ? (kv_scale_stride + kv_v_scale_stride) * (size_t)local_attn[(size_t)d]
                                                 : 0);
            dev_used_bytes_[(size_t)d] = dev_used_bytes_[(size_t)d] > per_dev
                                                 ? dev_used_bytes_[(size_t)d] - per_dev
                                                 : 0;
        }
    }
    kv_release_pool();
    free_blocks_ = decltype(free_blocks_){};
    kv_extents_.clear();
    extent_used_.clear();
    block_used_.clear();
    block_extent_.clear();
    pc_block_node_.clear();
    pool_blocks = 0;
    pool_peak = 0;
    pool_grows = 0;
    pool_shrinks = 0;
    kv_layer_stride = 0;
    kv_v_layer_stride = 0;
    kv_scale_stride = 0;
    kv_v_scale_stride = 0;
    kv_virtual = false;
    kv_vbase = kv_vbase_v = 0;
    kv_reserve_bytes = kv_reserve_bytes_v = 0;
    kv_k_ = nk;
    kv_v_ = nv;
    if (kv_scope_) {
        kv_scope_->set(nk, nv);
    }
    // Recompute the same pool_cap the constructor computed from engine_config
    // (an explicit --kv-cap-mb is a byte budget, so lower precision gives more
    // blocks; the default auto cap is one block per 32 tokens).
    const int n_attn = attn_layers();
    const size_t blk_pair = kv_block_bytes() + kv_v_block_bytes();
    const int cap_blocks = kv_cap_mb_cfg_ > 0
                               ? (int)(((int64_t)kv_cap_mb_cfg_ * 1024 * 1024) / ((int64_t)blk_pair * n_attn))
                               : (kv_cap_mb_cfg_ < 0 ? max_blocks : 0);
    pool_cap = std::max(kv_blocks_cfg_, cap_blocks);
    if (pc_enabled) {
        pool_cap = std::max(pool_cap, pc_max_states);
    }
    pool_initial = kv_blocks_cfg_;
    n_blocks = pool_cap;
    if (owns_kv_pool() && !cpu_mode) {
        n_blocks = 1;
    }
    if (pc_enabled && pc_max_states > 0) {
        pc_vram_bytes = (size_t)pc_max_states *
                        ((pc_state_floats ? pc_state_floats * 4 : 0) + pc_block_blob_bytes());
    }
    kv_setup(n_attn, pool_initial);
    si::logf("[kv] MTP memory adaptation (%s): KV %s/%s -> %s/%s, pool %d blocks, reservation %.0f -> %.0f MB\n",
             why ? why : "MTP", kv_dtype_name(ok), kv_dtype_name(ov), kv_dtype_name(nk), kv_dtype_name(nv),
             pool_cap, (double)old_total_cap / 1048576.0, (double)kv_bytes_cap() / 1048576.0);
    return true;
}

void engine::pool_print(const char * tag) const {
    const double mb = 1024.0 * 1024.0;
    const double block_mb = (double)(kv_block_bytes() + kv_v_block_bytes()) * attn_layers() / mb;
    si::logf(
            "[kv] %s: pool=%d blocks (%.0f MB), cap=%d (%.0f MB), in_use=%d, peak=%llu, "
            "grows=%llu shrinks=%llu%s\n",
            tag, pool_blocks, pool_blocks * block_mb, pool_cap, pool_cap * block_mb, pool_used_blocks(),
            (unsigned long long)pool_peak, (unsigned long long)pool_grows, (unsigned long long)pool_shrinks,
            kv_virtual ? "" : " (fixed)");
}

int engine::alloc_block() {
    for (;;) {
        if (!free_blocks_.empty()) {
            const int b = free_blocks_.top();
            free_blocks_.pop();
            // A block index outside the bookkeeping arrays is a bug in whoever
            // grew the pool, and `continue` would turn it into a silently dropped
            // block - which is how a heap overflow stayed invisible here for long
            // enough to read as "decode is flaky at 16k".  Fail loudly instead.
            if (b < 0 || b >= (int)block_used_.size()) {
                throw std::runtime_error("kv pool: block " + std::to_string(b) + " is outside the " +
                                         std::to_string(block_used_.size()) + "-entry bookkeeping arrays");
            }
            if (block_used_[b]) {
                continue; // defensive: never hand out a block twice
            }
            block_used_[b] = 1;
            if (block_extent_[b] >= 0) {
                extent_used_[block_extent_[b]]++;
            }
            if ((uint64_t)pool_used_blocks() > pool_peak) {
                pool_peak = pool_used_blocks();
            }
            return b;
        }
        // out of free blocks: first give back cache nodes, then commit more
        // of the reserved range
        if (pc_enabled && pc_evict_lru()) {
            continue;
        }
        if (pool_blocks < pool_cap && kv_grow(pool_chunk)) {
            continue;
        }
        return -1;
    }
}

void engine::free_block(int b) {
    if (b < 0 || b >= (int)block_used_.size()) {
        return;
    }
    if (!block_used_[b]) {
        return; // already free (double release)
    }
    block_used_[b] = 0;
    if (block_extent_[b] >= 0) {
        extent_used_[block_extent_[b]]--;
    }
    free_blocks_.push(b);
    // a fully free top extent can go back to the system
    if (kv_virtual && !kv_extents_.empty() && block_extent_[b] == (int)kv_extents_.size() - 1) {
        kv_shrink();
    }
}

// ---------------------------------------------------------------------------
void engine::set_table(int slot, const std::vector<int> & blocks) {
    if (slot < 0 || slot >= kMaxB) {
        return;
    }
    // A negative index is not a value the pool can produce, so a caller holding one
    // failed to handle `alloc_block()`'s exhaustion return.  Passing it through puts
    // -1 in the table, and `kv_row_data(kp_base, kb * n_head_kv + kvh, ...)` then
    // indexes the pool at a negative offset - a silent out-of-bounds device read
    // whose result depends on the allocator's state, not an error.  That is not
    // hypothetical: dev/bench_pf did exactly this for every depth cell above 16384
    // (it sized the pool from `n_blocks` instead of `max_seq`), and the symptom was
    // a prefill argmax that was not reproducible rather than anything that pointed
    // at the pool.  Refuse it here so the next caller that forgets is an exception.
    for (size_t i = 0; i < blocks.size(); i++) {
        if (blocks[i] < 0) {
            throw std::runtime_error("engine::set_table: negative KV block index " + std::to_string(blocks[i]) +
                                     " at entry " + std::to_string(i) + " of " + std::to_string(blocks.size()) +
                                     " - the caller did not handle alloc_block() returning -1");
        }
    }
    const size_t n = std::min(blocks.size(), (size_t)max_blocks);
    for (size_t i = 0; i < n; i++) {
        h_tables[(size_t)slot * max_blocks + i] = blocks[i];
    }
    // Zero past `n` as well: re-arming a slot with a SHORTER list than last time
    // otherwise leaves the previous run's block indices behind, which is the same
    // class of silent corruption - a valid-looking index into a freed block.
    const int32_t fill = 0;
    for (size_t i = n; i < (size_t)max_blocks; i++) {
        h_tables[(size_t)slot * max_blocks + i] = fill;
    }
    // multi-device: the block table is host USM read by every queue, so write
    // it on the host instead of enqueuing a copy on the primary queue (which
    // the second device would not be ordered against)
    if (host_act) {
        std::memcpy(d_tables + (size_t)slot * max_blocks, h_tables.data() + (size_t)slot * max_blocks,
                    (size_t)max_blocks * 4);
    } else {
        q.memcpy(d_tables + (size_t)slot * max_blocks, h_tables.data() + (size_t)slot * max_blocks, (size_t)max_blocks * 4);
    }
}

// grow so slot `pos + lookahead` still fits a fresh KV block (the generate
// loops' common check)
bool engine::ensure_block_headroom(std::vector<int> & blocks, int pos, int lookahead) {
    const int need_full = (pos + lookahead + kBlockSize - 1) / kBlockSize;
    const int need = std::min(need_full, kv_block_limit());
    bool grew = false;
    while ((int)blocks.size() < need) {
        int b = alloc_block();
        if (b < 0) {
            break;
        }
        blocks.push_back(b);
        grew = true;
    }
    if (grew) {
        set_table(0, blocks);
    }
    return (int)blocks.size() >= need;
}

// zero a step_info and restore the model-constant M-RoPE sections (memset
// alone clears them)
void engine::reset_step_info(step_info * inf) {
    std::memset(inf, 0, sizeof(step_info));
    std::memcpy(inf->mrope_sections, m.hp.rope_sections, sizeof(m.hp.rope_sections));
    inf->mrope_interleaved = m.hp.mrope_interleaved;
}

} // namespace si
