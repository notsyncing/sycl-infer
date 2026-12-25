#pragma once

#include "log.h"
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <mutex>
#include <queue>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>                               // IWYU pragma: keep
#include <sycl/ext/oneapi/virtual_mem/virtual_mem.hpp> // IWYU pragma: keep

#include "dnnl_gemm.h"
#include "backend.h"
#include "kernels.h"
#include "moe_cache.h"
#include "model.h"
#include "weight_store.h"
#include "model_profile.h"
#include "multimodal.h"
#include "pc_disk.h"
#include "pc_ram.h"
#include "sampler.h"
#include "tokenizer.h"
#include "dflash.h"
#include "common/env.h"

#include "engine_types.h"
#include "arch/arch_ops.h"
#include "spec/mtp_state.h"
#include "spec/dflash_state.h"
#include "spec/spec_quality.h"
#include "arch/qwen4exp/state.h"
#include "arch/qwen4exp/expert.h"
#include "arch/deepseek41/state.h"
#include "arch/inkling2/state.h"

namespace si {

namespace sx = sycl::ext::oneapi::experimental;

// Live progress of one prefill forward, in absolute token positions.
//
// The scheduler's own `prompt_pos` only moves when a prefill call returns, so a
// whole-prompt prefill (a model-owned forward that chunks internally, or a 1M
// token prompt) would report 0% for its entire run.  The forward updates this
// watch as it goes and the control plane reads it, so "in progress" is visible
// while it matters.  Atomics: the writer is the forward thread, the reader is
// the control-plane thread.
struct prefill_watch {
    std::atomic<int> done{0};
    std::atomic<int> total{0};
    // Optional scheduler cancellation flag.  A whole-prompt forward checks it
    // at chunk boundaries and returns early; the caller retires the sequence
    // instead of treating the partial prefill as complete.
    const std::atomic<bool> * cancel = nullptr;
};

// engine's construction inputs, by name.
//
// This was seventeen positional arguments, eleven of them ints whose -1 meant
// "not set, take the environment or the default" - so changing one value meant
// counting positions, and a test's call read
//     engine e(model, 2048, 16, 512, 0, "", -1, -1, -1, -1, -1, lm);
// with five indistinguishable -1s in the middle.  Each sentinel is spelled out at
// its field below, because the signature never said what any of them meant.
struct engine_config {
    std::string model_path;
    int max_seq = 8192;
    int n_splits = 16;  // decode attention splits per query head
    int n_blocks = 512; // KV pool blocks

    // Max concurrent sequences.  kMaxB is the hard ceiling (step_info rows, the
    // block table, d_logits), but the *recurrent* state is allocated per slot and
    // dominates VRAM on a 27B: 16 slots x 24 GDN layers x 48*128*128 f32 is
    // 1.125 GiB per card, of which a single-stream long-context run uses one
    // slot.  Lowering this gives that memory back; the server never hands out a
    // slot index >= max_slots.  NOT kMaxB: kMaxB is the CEILING (step_info rows, the
    // block table, d_logits) and is 32, but the default must stay at 16 or the
    // recurrent state doubles - 16 slots is 1.125 GiB per card on a 27B, 32 is
    // 2.25 GiB - which is a shipping regression nobody asked for.  Raising the
    // default is a separate decision from raising the ceiling.
    int max_slots = 16;
    // ncmoe-style split: experts kept on the device per layer (0 = all of them).
    // Everything outside the resident set is computed on the host, which is
    // also what makes the VRAM/RAM/disk expert cache tiers meaningful.
    int moe_resident = 0;
    size_t moe_vram_mb = 0;
    size_t moe_ram_mb = 0;
    // qwen4exp PLE ("engram") row cache in host RAM.  Misses fall through to
    // the 26.8 GiB mmap, i.e. the OS page cache / disk tier.  kEngramRamAuto
    // means "the model profile's policy.engram_ram_mb_default" (qwen4exp 4096);
    // an explicit --engram-ram-mb / engine_config value still wins.
    static constexpr size_t kEngramRamAuto = (size_t)-1;
    size_t engram_ram_mb = kEngramRamAuto;

    // qwen4exp routed-expert tail-skip (Strata's CUDA path): an expert that
    // every token routes at rank >= N is not admitted on a miss; it keeps
    // sm[e] = -1 and contributes zero.  0 = the exact expert set (the default);
    // 1..9 are meaningful (a rank is 0..n_expert_used-1) and >= 10 is
    // effectively off.  kQ4TailSkipAuto means "the PF_Q4_TAIL_SKIP env, else
    // 0"; an explicit --q4-tail-skip / engine_config value wins over the env.
    static constexpr int kQ4TailSkipAuto = -1;
    int q4_tail_skip = kQ4TailSkipAuto;

    // YaRN context extension (src/common/yarn.h).  `yarn` off by default: it is
    // a scaling method whose gains in the paper come from long-context
    // fine-tuning, so it is opt-in.  `yarn_factor` 0 = derive from the trained
    // context and max_seq; `yarn_orig_ctx` 0 = read it from the GGUF.
    bool yarn = false;
    int yarn_orig_ctx = 0;
    float yarn_factor = 0.0f;
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;
    float yarn_attn_factor = 0.0f;

    // Reserved for the C ABI.  The CLI no longer accepts `--head-split` and
    // the engine does not implement it (AGENTS.md lists the split as a change
    // deliberately not made); a caller must leave this 0.
    bool head_split = false;

    // KV pool cap.  Three states:
    //   > 0  explicit cap in MB
    //   < 0  auto: reserve exactly what max_seq needs (the pool still commits
    //        lazily, so the extra range is only virtual address space)
    //   == 0 unbounded (pool_cap falls back to n_blocks)
    int kv_cap_mb = 0;

    // Prefix cache.  An empty pc_dir disables the disk tier; the four budgets
    // use -1 for "not set", which falls back to PF_PC_VRAM_MB / PF_PC_MEM_MB /
    // PF_PC_RAM_MB / PF_PC_DISK_MB and then to the documented defaults.
    // See docs/design/06-prefix-cache.md.
    std::string pc_dir;
    int pc_disk_mb = -1;
    int pc_mem_mb = -1; // alias of pc_vram_mb
    int pc_ram_mb = -1;
    int pc_vram_mb = -1;

    // Per-engine KV storage types (kv_dtype_t; -1 = the process-wide
    // PF_KV_TYPE / --kv-type value).  The engine installs them as a
    // thread-local kv_scope for construction and every forward, so two models
    // with different KV types can coexist in one process.
    int kv_k = -1;
    int kv_v = -1;
    // CPU backend worker count (0 = auto / PF_CPU_THREADS).  The pool is
    // process-wide: the first CPU engine fixes it.
    int cpu_threads = 0;
    // Prefix cache policy: -1 = profile/PF_PREFIX_CACHE, 0 = off, 1 = on.
    int prefix_cache = -1;
    // Decode attention K-split (0 = device profile / PF_DEC_SPLIT).
    int dec_splits = 0;

    // -1 = not set (PF_DEVICE, then auto); 0 = gpu, 1 = cpu.
    int device = -1;
    // "begin-end:gpu.N[,begin-end:...]" closed layer ranges; empty puts every
    // layer on one device.  See AGENTS.md's --layer-map section.
    std::string layer_map;
    // For a model whose profile declares link_aware_bank: probe each used
    // GPU's pinned H2D bandwidth at startup and tilt the auto layer map (fewer
    // layers on the slower link, hence more expert slots per layer there).
    // Default on; --no-expert-link-skew turns it off for an A/B.
    bool expert_link_skew = true;

    // Speculative drafting.  mtp_k = 0 turns the MTP drafter off (the model
    // must also bundle blk.N.nextn.* and the run must be a multi-device oneDNN
    // int8 partition - the constructor downgrades to plain decoding otherwise).
    // draft_k is the DFlash2 block length and draft_dev the partition its draft
    // layer runs on.
    int mtp_k = 0;
    std::string draft_path;
    int draft_k = 0;
    int draft_dev = 0;

    // Record the target's own top1-top2 margin at every emitted token (see
    // engine::spec_margins()).  Off by default; PF_SPEC_MARGIN=1 forces it on
    // for a run the CLI started.
    bool spec_margins = false;
};

// DeepSeek-V4.1-Flash's model-owned forward entry points live in
// arch/deepseek41/forward.h; only the architecture's own code includes them.
// engine.h keeps the composed per-model state below.

struct engine {
    model m;
    // The text model's device-side weights: the single-device whole-mmap blob,
    // the single-device SIn copies' allocations, and the per-device w8 maps.
    // `model` keeps only the GGUF/bindings/w8t data slots.
    weight_store ws_;
    // The model's declarative profile (== m.prof), set once the engine has
    // loaded the model.  Policy branches read this instead of a model flag; it
    // is never null after construction.
    const model_profile * mp_ = nullptr;
    // The architecture dispatch row for mp_->fwd (arch/arch_ops.h): the single
    // seam for lifecycle, capability and request-path decisions.  Null for the
    // shared generic plan, and for an unknown kind.
    const arch_ops * aops_ = nullptr;
    friend struct arch_ops_registry;

    // Does this model own its forward pass (the qwen4exp HC/PLE/QSA walk)?
    // The single predicate every dispatch site uses; the profile's `fwd` is the
    // only source, there is no per-model flag left.
    bool hc_fwd() const { return mp_ && mp_->fwd == model_profile::fwd_kind::hc_ple_qsa; }
    // Fixed cold prefill chunk stride declared by the model profile (0 = none).
    int pc_chunk_tokens() const { return mp_ && mp_->policy.prefill_chunk > 0 ? mp_->policy.prefill_chunk : 0; }
    // DeepSeek-V4.1-Flash owns a completely different forward (MLA + compressed
    // cross-layer KV + DSA + mHC + Engram).  It has no paged KV pool and no
    // seg_plan; its arch_ops row declares both facts and generate_impl hands the
    // whole request to arch/deepseek41/runtime.cpp.
    bool owns_kv_pool() const { return aops_ && aops_->owns_kv_pool; }
    bool owns_request_path() const { return aops_ && aops_->owns_request_path; }
    // True when the architecture registered its own dense oneDNN stores (ds41);
    // null for every other row, so this is the only place generic code asks.
    bool arch_dense_store() const { return aops_ && aops_->dense_store && aops_->dense_store(*this); }
    // The GPU implementation of that forward and its dense-store flag
    // (arch/deepseek41/state.h); `gpu` is null on a CPU run, for a non-ds41
    // model, or when PF_DS41_GPU=0.
    deepseek41_state ds41x_;
    bool ds41_gpu() const { return ds41x_.gpu != nullptr; }
    // Inkling-2-Mini's model-owned forward state (arch/inkling2/state.h).
    inkling2_state ink2x_;
    tokenizer tk;
    int device_req = -1; // resolved device request (0 = gpu, 1 = cpu)
    // A pipeline-parallel run over several GPUs shares one SYCL context: USM
    // host allocations are context-scoped, so without this the host-USM
    // activations are not valid on the second device (intermittent faults).
    std::shared_ptr<sycl::context> md_ctx_;
    sycl::queue q;
    // compute backend: one for the single-device path; multi-device runs keep
    // one backend per layer partition (see layer_dev_ / backends_)
    device_kind dev_kind = device_kind::gpu;
    bool cpu_mode = false; // single-device CPU compute (no command graphs)
    std::unique_ptr<compute_backend> be;
    compute_backend & backend() {
        return multi_dev ? *backends_[0] : *be;
    }

    // ---- multi-device layer placement (dense models) --------------------
    // One backend per distinct device named in the layer map; each attention
    // layer's paged KV lives on the device that computes it, so the pool is
    // split per device (same global block ids, one pool per device).  For a
    // mixed CPU/GPU map the activations stay in host USM so the boundary
    // hidden state is shared without an explicit copy.
    bool multi_dev = false;
    bool host_act = false; // engine scratch allocated as host USM
    std::vector<std::unique_ptr<compute_backend>> backends_;
    std::vector<std::unique_ptr<sycl::queue>> owned_queues_; // extra GPU queues we create
    std::vector<sycl::queue *> dev_queues_;                  // GPU backend queues (may alias q)
    // per backend: host tensor data ptr -> device memory copy.  Only the
    // tensors of the layers placed on that device (plus the global tok_embd /
    // output_norm, which run on the primary device) are uploaded, so the GPU
    // holds just its partition of the weights, not a whole-GGUF copy.  Empty
    // for a backend that reads the host mmap directly (CPU).
    std::vector<std::unordered_map<const void *, void *>> weight_maps_;
    // Interior-slice alias pointers registered into weight_maps_ for merged
    // weight tensors (qwen4exp's attn_qkv|attn_gate, ...).  They point INTO
    // another tensor's device allocation, so they are not freeable bases; the
    // teardown free loop skips them (the base allocation is freed once).
    std::unordered_set<const void *> weight_map_aliases_;
    // f32 copies of the decoder linears, keyed by their raw device pointer.
    // Only built when the model profile asks for the f32 GEMM path.
    struct f32wt {
        float * ptr = nullptr;
        int K = 0;
        int N = 0;
    };
    std::unordered_map<const void *, f32wt> f32_weights_;
    // resolved at construction from the model profile, with PF_F32=0 as the A/B
    bool f32_path_ = false;
    float * d_f32act = nullptr;
    void build_f32_weights();
    // multi-device decode: the per-device SIn (w8) copies of the GPU
    // partitions' layer weights live in ws_ (host tensor pointer -> w8t on
    // that device, allocated on the device's queue).  The single-sequence
    // decode plan then runs the GPU segments on dp4a_gemv (like single-device)
    // and the CPU ones on i8_gemv; empty when int8 decode is disabled
    // (PF_DP4A / PF_DP4A_DEC=0).
    bool md_int8 = false;
    // multi-device XMX path: oneDNN int8 weights built per device (used when
    // the device supports the int8 matmul primitive); falls back to the w8/dp4a
    // path when oneDNN is unavailable for the device (PF_GEMM_DNNL=0)
    bool md_xmx = false;
    bool setup_md_dnnl();
    // DeepSeek-V4.1-Flash's GPU forward has no seg_plan: every dense GEMV is a
    // ds41 gemv1 call.  This builds the per-device oneDNN stores it resolves
    // through dnnl_for(dev) - k5 for Q5_K (exact native values, 0.75 B/w) and,
    // behind PF_DS41_DENSE_Q8, the ordinary int8 conversion for Q8_0.  A
    // converted tensor then skips its raw device upload (see
    // upload_device_weights) and wkey() returns the host pointer, which is the
    // store's key - exactly what the forward passes to gemv1.
    // The flag itself lives in ds41x_.dense_store (arch/deepseek41/state.h).
    bool setup_ds41_dense_store();
    std::vector<int> layer_dev_;                           // layer -> backend index
    std::vector<int> layer_attn_local_;                    // layer -> local attention index (-1)
    std::vector<int> dev_kind_;                            // backend -> 0 gpu / 1 cpu
    std::vector<void *> dev_kpool_, dev_vpool_, dev_kscales_, dev_vscales_;
    // What this engine put on each device (the weights, the activations, the
    // recurrent state, the KV pool).  The Level Zero backend does NOT
    // implement the free-memory aspect, so this is how the control plane
    // answers "how much of the card is left" (docs/design/16-router.md §7.3).
    std::vector<uint64_t> dev_used_bytes_;
    // Startup pinned-H2D bandwidth probes (GB/s), 0 = not measured.
    // gpu_h2d_gbps_ is indexed by physical gpu_devices() order; setup_multi_device
    // maps it to backend index in dev_h2d_gbps_.  The expert bank reads the
    // per-backend vector to weight its per-device slot allocation.
    std::vector<double> gpu_h2d_gbps_;
    std::vector<double> dev_h2d_gbps_;
    compute_backend * cur_be = nullptr; // backend of the layer being recorded
    compute_backend & be_of(int layer) {
        return multi_dev ? *backends_[(size_t)layer_dev_[layer]] : *be;
    }
    // queue whose device owns backend `d` (falls back to the primary queue for
    // CPU partitions and the single-device path).  Public so a test that drives
    // one layer's kernels standalone runs them on that layer's device instead of
    // whichever device the pointers happen to be bound to.
    sycl::queue & dev_queue(int d) {
        return const_cast<sycl::queue &>(std::as_const(*this).dev_queue(d));
    }
    const sycl::queue & dev_queue(int d) const {
        if (multi_dev && d >= 0 && d < (int)dev_queues_.size() && dev_queues_[(size_t)d] && dev_kind_[(size_t)d] == 0) {
            return *dev_queues_[(size_t)d];
        }
        return q;
    }
    // Device pointer of a weight tensor as uploaded on backend `dev` (the host
    // mmap for a CPU partition).  Public because a test that drives one layer's
    // kernels standalone needs it, and weight_store::ptr is not a substitute:
    // multi-device has no whole-blob upload, so ptr hands back the *host*
    // pointer and the kernel dereferences host memory on the device.
    const void * wptr(int dev, const void * host) const;
    void kv_layer_ptrs(int a, const char *& kp, const char *& vp, const char *& ksc, const char *& vsc) const;
    void sync_all();
    // Resolve a weight key the way build_plan's wkey does: the uploaded device
    // pointer when the tensor was copied to that partition, otherwise the host
    // pointer - which is the tensor's oneDNN key when it was converted (the
    // upload skips the raw copy of every converted tensor).
    const void * wkey(int dev, const void * host) const {
        if (!host) {
            return nullptr;
        }
        if (!multi_dev) {
            return wptr(dev, host);
        }
        const auto & mp = weight_maps_[(size_t)dev];
        auto it = mp.find(host);
        return it != mp.end() ? it->second : host;
    }
    const float * wf32(int dev, const float * host) const;
    // the YaRN table for `dev`, or null when YaRN is off (single-device reuses
    // the one device copy, multi-device one per partition).
    //
    // The invariant is that a non-empty h_rope_freqs_ implies a non-null per-device
    // pointer, because the kernels apply d_rope_mscale_ to cos/sin *unconditionally*.
    // A null table with a non-unit mscale is the silent-wrong-answer case, so it is
    // caught here rather than left to a text comparison to notice.
    const float * rope_freqs_for(int dev) const {
        if (h_rope_freqs_.empty()) {
            return nullptr;
        }
        const float * p = as_.empty() ? d_rope_freqs : as_[(size_t)dev].rope_freqs;
        if (!p) {
            si::logf("[yarn] internal error: no frequency table for device %d - disabling YaRN\n", dev);
            const_cast<engine *>(this)->h_rope_freqs_.clear();
            const_cast<engine *>(this)->d_rope_mscale_ = 1.0f;
            return nullptr;
        }
        return p;
    }
    void build_rope_freqs(int n_rot, float base);
    void free_rope_freqs();
    int max_seq;                 // max tokens per sequence (limited by the block pool)
    int max_slots = kMaxB;       // max concurrent sequences (engine_config::max_slots)
    // This engine's KV storage types, installed as a thread-local scope while
    // it constructs and forwards.  Public so the scheduler thread can install
    // the same scope for the lifetime of its loop.
    kv_dtype_t kv_k_ = kv_dtype_t::i8;
    kv_dtype_t kv_v_ = kv_dtype_t::i8;
    // Installed by the constructor on the constructing thread and kept alive
    // for the engine's lifetime, so kv_k_dtype() (the thread-local the kernels
    // and the byte/cap math read) resolves to this engine's type after the
    // constructor too - not just while it runs.  Other threads (the scheduler)
    // install their own scope from kv_k_/kv_v_.
    std::optional<kv_scope> kv_scope_;
    int n_splits;                // prefill K-split ceiling (PF_ATTN_SPLIT overrides)
    int dec_splits = kMaxSplits; // decode K-split (PF_DEC_SPLIT overrides)
    int ffn_stride;              // 2 * n_ff
    int n_blocks;                // reserved KV blocks (virtual address range size)
    int max_blocks;              // block table size per sequence
    int kv_block_limit() const {
        return max_blocks;
    }
    size_t kv_layer_stride;      // K pool bytes per attention layer
    size_t kv_v_layer_stride = 0; // V pool bytes per attention layer (== kv_layer_stride
                                  // unless --kv-type K:V mixes i4 with i8)

    // activation buffers, [kMaxRows][...]
    float * d_x = nullptr;
    float * d_xnorm = nullptr;
    float * d_qkv = nullptr;
    float * d_z = nullptr;
    float * d_beta = nullptr;
    float * d_alpha = nullptr;
    float * d_conv_out = nullptr;
    float * d_attn_pre = nullptr;
    float * d_attn_merged = nullptr;
    float * d_qbuf = nullptr;
    float * d_kbuf = nullptr;
    float * d_vbuf = nullptr;
    float * d_attn_out = nullptr;
    float * d_ffn = nullptr;
    // --- research capture hooks (see research/) -----------------------------
    // The only research state that must live in the engine: the layer loop in
    // record_forward (graph.cpp) reads these to copy an FFN row into a caller
    // buffer, and prefill_chunk/ prefill_batch read capture_mode to force a
    // direct (non-graph) replay so that loop actually runs.  Everything else
    // (tokenization, KV setup, buffer ownership, the C API) is in research/.
    // ffn_cap_layer < 0 means all layers: row il lands at ffn_cap_out + il*2*n_ff.
    float * ffn_cap_out = nullptr;
    int ffn_cap_layer = -1;
    int ffn_cap_slot = 0;
    // Optional per-token residual-stream capture (research/): at the start of
    // each layer, copy d_x into x_cap_out.  Caller pre-sizes
    // [n_layers][x_cap_rows][n_embd] floats; x_cap_rows = nrows*nreal for the
    // single chunk being prefilled.  x_cap_rows<=0 disables it.
    float * x_cap_out = nullptr;
    int x_cap_rows = 0;
    bool capture_mode = false;
    float * d_partials = nullptr;     // prefill partials [R][n_head][n_splits][2+head_dim]
    float * d_partials_dec = nullptr; // decode partials [kMaxB][n_head][dec_splits][2+head_dim]
    float * d_logits = nullptr;       // [kMaxB][vocab]
    float * d_last_hidden = nullptr;
    float * d_img_embd = nullptr; // [kMaxImgTokens][n_embd] vision embeddings
    // generate_mm's decode loop sets the per-step M-RoPE row itself; a model
    // whose decode entry point resets step_info (qwen4exp) has to keep it for
    // that loop instead of clearing mrope_on.  False for every text-only run.
    bool mm_decode_rope_ = false;

    // ---- Mixture of Experts ------------------------------------------------
    // Per-device scratch for the routed half of a MoE FFN.  `ids`/`wts` are the
    // router's top-k output, `h` the [n_pairs][n_ff_exp] silu(gate)*up and `acc`
    // the [n_pairs][n_embd] down partials; a pair's token index is pair/top_k.
    // The CSR arrays group the pairs by expert so each expert's weights are
    // streamed once for all the tokens that selected it.  `sh`/`shout` hold the
    // *shared* expert's gate/up and down output, and `sg` its per-token sigmoid
    // gate.  `slotmap` is [n_layer][n_expert]: the slot each expert occupies in
    // this device's expert bank, -1 when it is not resident here.
    struct moe_act {
        float * logits = nullptr;    // [R][n_expert] router logits (softmax'd in place)
        int32_t * ids = nullptr;    // [R*k] expert id per (token, slot)
        float * wts = nullptr;      // [R*k] normalized router weight
        float * h = nullptr;        // [R*k][n_ff_exp]
        float * acc = nullptr;      // [R*k][n_embd]
        float * sh = nullptr;       // [R][2*n_ff_shexp] shared-expert gate/up
        float * shout = nullptr;    // [R][n_embd] shared-expert down output
        float * sg = nullptr;       // [R] shared-expert gate
        int32_t * off = nullptr;    // [n_expert+1] CSR offsets
        int32_t * cur = nullptr;    // [n_expert] scatter cursor
        int32_t * pair = nullptr;   // [R*k] pair indices grouped by expert
        int32_t * active = nullptr; // [n_expert+1] experts with >= 1 token
        int32_t * nact = nullptr;   // [1] count of the above
        int32_t * slotmap = nullptr;// [n_layer][n_expert]
        // Grouped dp4a expert GEMM activation tile: the int8 values plus the
        // per-32-group f16 scale and f32 sum.  Two shapes use it and they are
        // not live at once - gate/up quantize the token rows (R x n_embd), then
        // down quantizes the pair rows (R*k x n_ff_exp) over the `h` they
        // produced - so one buffer sized for both is enough (moe_acts_alloc).
        int8_t * xq = nullptr;    // [rows][K]
        uint16_t * asa = nullptr; // [rows][K/32]
        float * xs = nullptr;     // [rows][K/32]
        // u4 gate/up bank scratch (PF_MOE_U4BANK).  `gu` is the up projection's
        // destination at pair rows for a decode, and the two [64][N] GEMM output
        // tiles (gate at +0, up at +64*N floats) for a prefill; `gather` is the
        // [64][n_embd] f32 activation tile the prefill GEMM reads.
        float * gu = nullptr;
        float * g2 = nullptr;        // prefill up projection, CSR order (gate is in `gu`)
        int32_t * pos = nullptr;     // pair id -> CSR position (inverse of `pair`)
        float * gather = nullptr;
        // One copy of the layer's quantized activation in CSR (pair) order, so
        // each expert's rows are contiguous and the oneDNN expert GEMMs can
        // bind them directly instead of running a gather kernel per tile.
        // Sized for P pair rows of n_embd (the larger of the gate/up and down
        // shapes), plus the last tile's padding.
        int8_t * csr_xq = nullptr;
        uint16_t * csr_asa = nullptr;
        float * csr_xs = nullptr;
        uint16_t * csr_corr = nullptr;
    };
    std::vector<moe_act> moe_as_;
    // residency + the disk/RAM/VRAM expert cache tiers
    // the host half of the expert split needs this; graph.cpp reaches it
    // through the engine, so the cache keeps its own API instead of being
    // a friend
    moe_cache moe_cache_;
    moe_cache_cfg moe_cfg_{};   // set from engine_config in the constructor
    std::vector<int32_t> moe_slotmap_host_;   // the slot table, mirrored for the host expert path
    std::vector<std::vector<int32_t>> moe_calib_ids_;   // per-layer router output of the calibration prefill
    int moe_calib_tok_ = 0;
    bool moe_calib_done_ = false;
    // the ncmoe host half: every (token, expert) pair whose expert is not
    // resident on the device, computed from the GGUF blocks on the host
    void moe_cpu_experts(size_t moe_il, const moe_t & M, int n_tok, int top_k, int n_pairs, int dev,
                           const float * xbuf);
    // true when some experts live on the host, which rules out a recorded graph
    // True while a command graph is being recorded.  The MTP verify path
    // needs it because the ncmoe host half cannot live inside a graph.
    static bool g_capturing_;
    bool moe_host_split() const {
        return moe_cache_.active() && !moe_cache_.all_resident();
    }
    void moe_calibrate(int dev);
    std::vector<moe_t> moe_all_;   // trunk layers + the NextN block, indexed like the slot map
    // Bound by bind_moe_acts(dev); null on a dense model.
    float * d_moe_logits = nullptr;
    int32_t * d_moe_ids = nullptr;
    float * d_moe_wts = nullptr;
    float * d_moe_h = nullptr;
    float * d_moe_acc = nullptr;
    float * d_moe_sh = nullptr;
    float * d_moe_shout = nullptr;
    float * d_moe_sg = nullptr;
    int32_t * d_moe_off = nullptr, *d_moe_cur = nullptr, *d_moe_pair = nullptr, *d_moe_active = nullptr,
            *d_moe_nact = nullptr, *d_moe_pos = nullptr;
    const int32_t * d_moe_slotmap = nullptr; // [n_layer][n_expert] of this device

    // Where a device's expert weights live.  `resident` (the default) is the
    // device copy of the GGUF expert tensors, addressed by the expert id itself;
    // `cached` is an LRU slot bank the host refills per step, addressed by
    // slot_map.  Both are the same kernel - see the slot table in moe.cpp.
    struct moe_bank {
        void * g = nullptr, *u = nullptr, *d = nullptr;
        size_t sg = 0, su = 0, sd = 0; // bytes between consecutive slots
    };
    std::vector<moe_bank> moe_banks_;
    // false when the expert cache splits experts between the device and the host,
    // which is a *construction-time* fact: release_host_weight_pages() runs
    // before setup_moe_slots(), so it cannot ask the cache
    bool moe_resident = true;
    // qwen4exp: every routed expert is computed on the host (the 70 GiB bank
    // cannot live on the cards); set before setup_moe_slots()
    bool moe_host_only_ = false;
    // set once the expert cache has decided its residency, so the constructor's
    // page release can hand the decision to the post-setup one
    bool moe_host_weights_deferred_ = false;
    // Slot stride per LAYER (bytes between consecutive expert planes).  This
    // cannot be one value per device: the expert quant type is a per-layer
    // property of the *file*, not of the architecture, and a mixed-quantization
    // model (this one has Q5_K ffn_down_exps for 38 layers and Q6_K for three)
    // gives Q6_K planes 860,160 bytes against Q5_K's 720,896.  Taking the
    // stride from layer 0 silently addresses the wrong plane for the minority
    // layers - still valid bytes, so nothing faults, just the wrong weights.
    std::vector<size_t> moe_slot_gb, moe_slot_ub, moe_slot_db;
    // the largest of each, which is what a shared slot bank must reserve per
    // slot (see moe_cache); 0 when every layer agrees.
    size_t moe_slot_gb_max = 0, moe_slot_ub_max = 0, moe_slot_db_max = 0;
    int moe_topk = 0;

    // ---- routed-expert u4 gate/up bank (PF_MOE_U4BANK) --------------------
    // When the per-tensor (multi-device) upload is in use, a MoE layer's
    // gate_exps/up_exps are packed once into one `E * plane` u4 device buffer
    // each (see common/w4.h) instead of the raw Q4_K upload, and the prefill
    // runs per-expert oneDNN u4 GEMMs over it.  `moe_u4_bank_` is indexed like
    // moe_all_ (trunk layers + the NextN block); a 0 keeps that layer on its raw
    // experts (the MTP block is deliberately not banked yet).
    std::vector<uint8_t> moe_u4_bank_;
    std::vector<size_t> moe_u4_gplane_, moe_u4_uplane_;
    // PF_Q4_U4_ALL: one uniform 4-bit device plane per expert for the routed
    // down projection too (single-plane w4t/cb4 layout).  Indexed like
    // moe_u4_bank_; 0 = raw/hot-bank down, 1 = u4, 2 = cb4.
    std::vector<uint8_t> moe_u4_down_bank_;
    std::vector<size_t> moe_u4_dplane_;
    bool moe_u4_any_ = false;
    bool moe_u4bank_wanted() const;
    bool setup_moe_u4_bank(int dev, dnnl_gemm & D, sycl::queue & qd, bool force = false);
    bool q4_setup_uniform_all();
    void moe_u4_setup_all();
    bool moe_u4_bank_ok(int dev, int moe_il) const;
    // gate/up through the bank: per-expert oneDNN u4 GEMM (prefill) or the M=1
    // per-expert u4 GEMV (decode).  Returns false when it cannot serve this
    // call, in which case the caller keeps the raw path.
    bool moe_gate_up_u4(int dev, int moe_il, const moe_t & M, int n_tok, int n_pairs, int mode);
    // One direct decode forward + one M=32/64 u4 GEMM at startup.  Recording the
    // decode command graph used to do this for free; the bank's host pass forces
    // that graph off, and without this warmup the first prefill pays ~4 s of
    // kernel JIT (measured) instead of ~0.6 s.
    void warm_bank_path();

    // ---- routed-expert int8 down bank (PF_MOE_DOWN_I8) --------------------
    // The down projection's raw Q5_K/Q6_K planes are re-quantized once at load
    // into a per-expert int8 store ([N][K] values + [K/32][N] f16 step, the same
    // bytes dnnl_gemm::add_weight() would produce) and the prefill runs one
    // oneDNN int8 GEMM per (expert, 64-pair tile) over the already-quantized
    // pair-row activations.  Q5_K/Q6_K are otherwise read by the fp32 tiled
    // kernel, which is at this card's fp32 ALU peak.  `moe_i8_bank_` is indexed
    // like moe_all_; 0 means that layer keeps the raw planes (and the tiled
    // path).  PF_MOE_DOWN_I8=0 disables it, PF_MOE_DOWN_I8_MB caps the bank.
    std::vector<uint8_t> moe_i8_bank_;
    std::vector<size_t> moe_i8_plane_;
    bool moe_i8_any_ = false;
    bool moe_down_i8_wanted() const;
    bool setup_moe_down_i8_bank(int dev, dnnl_gemm & D, sycl::queue & qd);
    // ---- deferred expert-bank governor (PF_MOE_BANK_AUTO) ----------------
    // The u4 gate/up and int8 down banks cost more device bytes than the raw
    // planes they replace, and on a shared-memory iGPU those bytes are the
    // host's RAM.  The raw expert planes are therefore deferred out of
    // upload_device_weights() and finalize_moe_banks() (end of
    // alloc_buffers()) keeps the banks that fit above a reserve, uploading the
    // rest raw.  See the comment at the implementation.
    bool moe_bank_auto() const;
    bool moe_u4bank_eligible(const moe_t & M) const;
    bool moe_down_i8_eligible(const moe_wt & T) const;
    void upload_raw_tensor(int dev, const moe_wt & t, const char * why);
    void finalize_moe_banks();
    bool moe_down_i8_bank_ok(int dev, int moe_il) const;
    bool moe_down_i8(int dev, int moe_il, const moe_t & M, int n_pairs, int n_act);
    void bind_moe_acts(int dev);

    // ---- qwen4exp (hyper-connections + PLE) -----------------------------
    // The model's own state - per-device trunk scratch, the PLE/engram row
    // cache, the routed-expert bank and its LRU, and the prefix-cache extras -
    // lives in arch/qwen4exp/state.h.  The methods that drive it stay here.
    qwen4exp_state q4x_;

    void q4_upload(int dev, void * dst, const void * src, size_t n, bool pinned = false);
    // Prefill-only: enqueue on the per-device copy queue so the H2D rides
    // alongside the previous batch's expert GEMMs.  The caller waits
    // q4x_.q4_up_last_ev_[dev] before enqueuing the kernels that read the bank.
    void q4_upload_async(int dev, void * dst, const void * src, size_t n, bool pinned = false);
    void q4_upload_impl(int dev, sycl::queue & q, void * dst, const void * src, size_t n, bool async, bool pinned);
    // On-demand u4 gate/up (PF_Q4_U4_STAGE): pack the raw pinned gate+up planes
    // into the fused u4 slot layout on the host while staging the H2D, so the
    // device slot holds u4 and only the packed bytes cross PCIe.
    void q4_upload_u4(int dev, void * dst, const void * g, const void * u, uint32_t type, int K, int N, bool cb4,
                      bool async);
    void q4_upload_init(int nd, size_t max_plane);
    void q4_hot_calibrate();
    void q4_hist_report() const;
    void q4_pc_alloc();
    void q4_pc_clear(int st);
    size_t q4_pc_extra_floats(int depth_blocks) const;
    // Snapshot the PLE history at every block boundary this forward completed
    // (the checkpoint slot comes from `info->pc_row_slot`).
    void q4_pc_ple_store(const step_info & info, int slot, int base_pos, int n_tok, const int32_t * toks,
                         const float * hist_before, int nhist_before, const int32_t * prev_before,
                         const float * normed);
    void q4_pc_qsa_store(int st, int a, const float * pool, int n_pool, const float * ring);
    // Mark a checkpoint's QSA extras complete after both PF_Q4_PP stages (or the
    // serial stage) have finished writing their attention layers.
    void q4_pc_finalize(const step_info & info, int end_pos);
    // Install a checkpoint's PLE/QSA extras into `slot` (pc_restore_state).
    void q4_pc_restore(int slot, int st, int depth_blocks);
    // QSA: host-side indexer cache/mirror and the sparse attention.  The state
    // (and its per-layer/per-slot scratch) lives in q4x_.qsa; see
    // arch/qwen4exp/qsa_state.h.  These methods drive it.
    void qsa_early_mixed(int a, const layer_t & L, int dev, int mode, int n_tok, const step_info * inf,
                         const float * mixed);
    void qsa_idx_dev_ensure(int dev, int n_tok);
    void qsa_early_indexer(int a, const layer_t & L, int dev, int mode, int n_tok, const step_info * inf,
                           const float * mixed);
    void qsa_idx_slot_ensure(int a, int slot, int dev);
    void qsa_idx_slot_release(int a, int slot);
    void qsa_idx_slot_release_all();
    void qsa_handoff_ensure(int dev, size_t n);
    void qsa_idx_device_chain(int a, const layer_t & L, int dev, int slot, int pos);
    void qsa_devattn_run_dev(int a, int dev, int slot, int pos, int nsel, const float * qbuf, float * attn_out);
    void qsa_stage_ensure(int a, int n_tok, bool need_q, bool need_out, int dev);
    void qsa_idx_stage_ensure(int a, int n_tok, int dev);
    void qsa_devattn_ensure(int dev);
    void qsa_compact_ensure(int dev);
    void qsa_devattn_aux(int a, int dev);
    void qsa_devattn_hsel_ensure(int a, int dev);
    void qsa_devattn_run(int a, int dev, int slot, int pos, const std::vector<int> & sel, const float * qbuf,
                         float * attn_out);
    // Sparse prefill: the host selector has filled `hsel`/`hcnt` for the whole
    // chunk; gather/attend/combine run on the device in `cap_wave`-row waves.
    void qsa_devattn_prefill_run(int a, int dev, int n_tok, int slot, const int32_t * hsel, const int32_t * hcnt,
                                 const float * qbuf, float * attn_out);
    // PF_QSA_PF_SEL_DEV: the selection is already on the device (d.dsel /
    // d.dcounts, filled by qsa_topk_rows_launch), so this is the same
    // gather/attend/combine without the host `sel`/`cnt` H2D.
    void qsa_devattn_prefill_run_dev(int a, int dev, int n_tok, int slot, const float * qbuf, float * attn_out);
    // PF_QSA_PF_SEL_DEV scratch: per-row pool scores and selected-pool ids.
    void qsa_pf_sel_ensure(int dev, int n_tok, int n_pool);
    // Pooled QSA K/V: one entry per `kp` tokens, gathered by the sparse paths.
    bool qsa_pool_ptrs(int a, int slot, int dev, const void *& kp, const void *& vp, const void *& ksc,
                       const void *& vsc, const int32_t *& tab, int & nblk);
    // PF_QSA_PF_SEL_DEV: hand the host pool/ring for (layer a, slot) to the
    // device the first time the device selector owns it.
    void qsa_idx_handoff(int a, int slot, int dev, int pos);
    // Sparse decode graph: fill the host-side per-token QSA geometry and hand
    // the device selector state for (all attention layers, slot) over before a
    // graph is recorded.  `qsa_dyn_fill` is also run in the replay prologue.
    void qsa_dyn_fill(int pos);
    bool q4_prepare_sparse_decode(int pos, int slot);
    // PF_QSA_PF_SEL_DEV: copy the device-owned pool/ring back to the host
    // `slot_state` before the host selector/update consumes it (decode, or a
    // prefill fallback).  `pos` is the first position the host will write.
    void qsa_idx_sync_host(int a, int slot, int dev, int pos);
    void qsa_apply_update(int a, const layer_t & L, int n_tok, const int * posv, const int * slotv,
                          const float * mixed_host, float * qpos, bool with_q,
                          const float * iq_pre = nullptr, const float * ik_pre = nullptr,
                          const step_info * pcinf = nullptr);
    // Gather/dequantize `npos` selected positions of (layer a, slot) from the
    // paged K/V into compact f32 rows [npos][n_head_kv*head_dim].  The host QSA
    // attention reads only this buffer, so no per-slot K/V mirror is kept.
    void qsa_gather_positions(int a, int slot, const int32_t * pos, int npos);
    double qsa_flush();
    // PF_Q4_PP: range-scoped flushes so the two pipeline stages never touch
    // each other's pending QSA layers; qsa_flush_layer(a) covers layer a.
    double qsa_flush_range(int a_lo, int a_hi);
    double qsa_flush_layer(int a);
    // A slot is about to be handed to a new sequence (or the engine is being
    // reset): drop its host mirror/pool/ring and any deferred update that names
    // it.  `slot < 0` resets every slot.  No-op when QSA is off.
    void qsa_reset_slot(int slot);
    // Drop (instead of applying) every deferred QSA update / early copy left
    // active by an aborted forward, after waiting any queued event.  Used by
    // the PF_Q4_PP error/cancel path so a stale pending entry cannot write to a
    // released checkpoint slot or reuse a previous request's step_info.
    void qsa_discard_pending();
    bool qsa_attention(int a, const layer_t & L, int dev, int n_tok, const step_info * inf, const float * mixed,
                       float * qbuf, const float * kbuf, const float * vbuf, float * attn_out);
    // MTP verify QSA rollback: snapshot the device ring and the verify rows'
    // raw indexer keys per attention layer, then on a partial accept restore the
    // ring to the accepted prefix (n_acc = accepted rows).
    void qsa_mtp_snap_ensure(int a, int dev, int slot, int rows, int pos0, int kp, int id, const float * k_norm,
                             int n_rot, float rope_base, float eps);
    void qsa_mtp_verify_rollback(int n_acc);
    // PF_Q4_MTP_SELFTEST: save/restore the whole QSA slot state around the
    // plain reference decode so the MTP cycles start from the post-prefill state.
    void qsa_selftest_save(int slot);
    void qsa_selftest_restore();
    void q4_alloc_banks();
    void q4_alloc();
    // Decode LM head split across two GPUs (model_profile::policy.head_split).
    // PF_HEAD_U4 defaults off when the split is available; explicit env wins.
    bool head_u4_enabled() const;
    void q4_head_split_setup();
    void q4_head_split_submit(int n_tok);
    void q4_head_split_finish();
    // int8 store of the routed down planes, for the layers that do not run in
    // the VRAM bank (and for the host-miss / FFCMP diagnostics).
    void q4_build_down_i8();
    void q4_prefault();
    // mode 0 = decode (n_rows sequences, one token each), mode 2 = prefill
    // (one sequence, n_tok tokens laid out in kMaxT-wide rows)
    void q4_forward(int mode, int n_tok, bool with_head);
    // PF_Q4_PP stage entry: pp_stage 0 = embed + layers [0, split),
    // pp_stage 1 = layers [split, n_layer) (+ head when with_head is set);
    // inf_arg is the per-chunk step_info (stage 0 and stage 1 of the same
    // chunk share it; the next chunk uses the other parity buffer).
    void q4_forward_impl(int mode, int n_tok, bool with_head, int pp_stage, int pp_split,
                         const step_info * inf_arg);
    // PF_Q4_PF_SUPER: layer-major super-chunk driver and its expert-major MoE
    // phase.  Runs only when the env flag is set and the configuration passes
    // the gates; otherwise q4_prefill_common stays on the existing chunk path.
    void q4_super_run(const std::vector<int> & toks, int slot, int n, int start, int total,
                      prefill_watch * watch);
    void q4_super_moe_layer(int il, int dev, int n_sub, size_t & pf_upb, int & pf_batches, int & pf_act);
    // Routed-expert gate/up and down dispatch (arch/qwen4exp/expert.cpp).
    void q4_moe_gate_up(const q4_expert_ctx & c, const q4_moe_plan & p, const int32_t * smap,
                        bool * h_quantized = nullptr, bool * h_in_csr = nullptr);
    bool q4_moe_down(const q4_expert_ctx & c, const q4_moe_plan & p, const int32_t * smap);
    // Shared chunker: text-only when `mm == nullptr`, otherwise each chunk
    // carries the prompt's M-RoPE positions and image-row mapping, so an image
    // block can span chunk rows without shifting either.  `start` is the
    // prompt-token index, not a RoPE position.
    void q4_prefill_common(const std::vector<int> & toks, int slot, int n, int start, const mm_prompt * mm,
                           prefill_watch * watch = nullptr);
    void q4_prefill_text(const std::vector<int> & toks, int slot, int n, int start, prefill_watch * watch = nullptr);
    // MTP prompt prefill: same chunked/PP prefill, copying every token's final HC
    // residual to res_out[np][hc_dim] as each chunk completes.
    void q4_prefill_text_capture(const std::vector<int> & toks, int n, float * res_out, int hc_dim);
    // Multimodal prefill: runs the whole expanded prompt through the model's
    // own chunker (mode 2 for full kMaxT rows, mode 1 for the tail), keeping
    // the expert bank calibration and the PLE history on the same path as a
    // text prefill.  Bypasses the prefix cache, like every mm prompt.
    void q4_prefill_mm(const mm_prompt & p, int slot);
    void q4_zero_state(int slot);

    // paged KV cache + tables.  The pools are raw byte storage whose element
    // type is kv_dtype() (f32/bf16/f16/i8/i4, see kernels.h); sizes are in
    // elements of that type and all pointers are advanced in bytes.
    void * d_kpool = nullptr; // [n_attn][n_blocks][n_head_kv][kBlockSize][head_dim]
    void * d_vpool = nullptr;
    // int8 only: per-32 fp16 scale planes, same [attn][block][kv head][token][group]
    // indexing, allocated with the same block count as the pools
    void * d_kscales = nullptr;
    void * d_vscales = nullptr;
    size_t kv_scale_stride = 0;   // bytes per attention layer in a scale plane (K)
    size_t kv_v_scale_stride = 0; // ... and V (== kv_scale_stride unless mixed)
    int32_t * d_tables = nullptr; // [kMaxB][max_blocks]
    std::vector<int32_t> h_tables;

    // recurrent states, one slot per sequence
    // Slot axis of the recurrent state.  state_slots_ is max_slots clamped to
    // kMaxB and is what every [layer][slot][...] stride below is built from;
    // the rest of the engine keeps addressing rows by kMaxB (step_info, the
    // block table, d_logits), which are per-sequence buffers, not per-state.
    int state_slots_ = kMaxB;
    // YaRN per-pair frequency table (src/common/yarn.h).  Null and 1.0 when the
    // feature is off, which is what every default run passes; a table is
    // n_rot/2 floats uploaded once per device.
    std::vector<float> h_rope_freqs_;
    float d_rope_mscale_ = 1.0f;
    float * d_rope_freqs = nullptr; // single-device copy of h_rope_freqs_
    // YaRN configuration, resolved in the constructor (build_rope_freqs derives
    // the factor from max_seq when the config left it at 0 and may turn the
    // feature off again, so the flags live here rather than in the config).
    bool yarn_on_ = false;
    int yarn_orig_ctx_ = 0;
    float yarn_factor_ = 0.0f;
    float yarn_beta_fast_ = 32.0f;
    float yarn_beta_slow_ = 1.0f;
    float yarn_attn_factor_ = 0.0f;
    float * d_gdn_state = nullptr;  // [state_slots_][n_gdn][dt_rank][d_state][d_state]
    float * d_conv_state = nullptr; // [kMaxB][n_gdn][3][conv_dim]

    // ---------------- dynamic KV block pool ------------------------------
    // The pool address range is reserved once with virtual USM (so the recorded
    // graphs keep their base pointers) and the physical memory is committed in
    // extents as the pool grows.  Blocks are handed out lowest-first so a
    // completely free top extent can be unmapped again.
    int pool_blocks = 0;  // blocks backed by physical memory right now
    int pool_cap = 0;     // reservation size in blocks (>= pool_blocks)
    int pool_initial = 0; // blocks committed at startup (--blocks)
    int pool_chunk = 64;  // blocks committed per growth step
    uint64_t pool_peak = 0, pool_grows = 0, pool_shrinks = 0;
    bool kv_virtual = false; // false: plain fixed malloc_device pool (fallback)
    bool kv_bookkeeping_only = false; // own-KV model driven by scheduler: ids only, no paged memory
    bool kv_initializing = false;
    bool kv_map2 = false; // extents are 2 MB aligned (Level Zero requirement)
    uintptr_t kv_vbase = 0, kv_vbase_v = 0;
    size_t kv_reserve_bytes = 0;
    size_t kv_reserve_bytes_v = 0;

    step_info * d_info = nullptr; // host USM
    // multi-device prefill pipeline: a second step_info so the chunk on device 0
    // and the previous chunk on device 1 can be in flight together
    step_info * d_info2_ = nullptr;
    // pipeline state: the chunk whose device-0 phase has been enqueued but whose
    // device-1 phase has not
    bool pf_pipe_pending_ = false;
    int pf_pipe_parity_ = 0;
    int pf_pipe_rows_ = 0;
    // per-chunk step_info used by pc_capture_begin/pc_commit during the pipeline
    step_info * pf_info_ = nullptr;

    // SI8 DP4A scratch: quantized activations of the current call (kMaxT rows)
    int8_t * d_x8 = nullptr;
    sycl::float2 * d_xmeta = nullptr; // activation scales (fp32)
    int32_t * d_xsumq = nullptr;

    // Pipeline parallel: one activation set per backend, allocated in that
    // device's own USM.  The GEMMs then read activations (especially the huge
    // per-group x8 scratch) from VRAM instead of re-reading host-USM over PCIe.
    // `as_` is empty on the single-device path, which keeps the members above.
    struct act_set {
        float * x = nullptr, *xnorm = nullptr, *qkv = nullptr, *z = nullptr, *beta = nullptr, *alpha = nullptr;
        float * conv_out = nullptr, *attn_pre = nullptr, *attn_merged = nullptr, *qbuf = nullptr, *kbuf = nullptr;
        float * vbuf = nullptr, *attn_out = nullptr, *ffn = nullptr, *partials = nullptr, *partials_dec = nullptr;
        int8_t * x8 = nullptr;
        sycl::float2 * xmeta = nullptr;
        int32_t * xsumq = nullptr;
        // this partition's recurrent state (its own GDN layers only; the state
        // never crosses a partition boundary, only the hidden activation does)
        float * gdn_state = nullptr;
        float * conv_state = nullptr;
        // this partition's copy of the YaRN frequency table (null when off)
        float * rope_freqs = nullptr;
    };
    std::vector<act_set> as_;
    // global layer -> index of its GDN layer within its own partition
    std::vector<int> layer_gdn_local_;
    std::vector<int> n_gdn_dev_;
    act_set alloc_act_set(int dev);
    // MoE scratch for one device; a no-op when the model is dense
    void moe_acts_alloc(int dev);
    // Idempotent bank scratch for one device (gu/g2/pos always; the u4
    // activation staging only when a u4/cb4 bank was built).  Shared by
    // moe_acts_alloc() and the model-owned late-bank setup so the two paths
    // cannot drift (a missing csr_xq/asa/xs silently disables the fused
    // gate/up+silu+quant kernel).
    void moe_bank_scratch_alloc(int dev, bool need_u4, bool need_gather, int csr_width, bool need_corr);
    // fill the expert slot tables (identity when every expert is resident)
    void setup_moe_slots();
    // point the d_* members at backend `dev`'s buffers (no-op single-device)
    void bind_acts(int dev);
    // hand the hidden state from backend `from` to `to` (device-to-device via a
    // host staging buffer, blocking on `from`).  `rows` is the number of flat
    // token rows the forward actually uses - the activation layout is
    // [token][n_embd], so copy only those instead of the full kMaxB*kMaxT
    // staging buffer (single-token decode needs 1 row, not 512).
    void handoff_x(int from, int to, size_t rows, void * staging = nullptr);
    void * h_handoff = nullptr;
    // second staging buffer so the pipelined prefill can enqueue the device-1
    // copy of chunk i while the host stages chunk i+1
    void * h_handoff2_ = nullptr;

    gemv_seg * d_segs_dec8 = nullptr; // CPU SI8 decode plan (no command graph)
    gemv_seg * d_segs_pf = nullptr;
    gemv_seg * d_segs_pf8 = nullptr;
    gemv_seg * d_segs_aux = nullptr;
    // CPU/multi-device prefill: one plan per token count T in {8,16,24,32} so a
    // short prompt does not compute a full kMaxT chunk.  `plan_pf_`/graph-based
    // plans above stay for the GPU path; these are the host-side replays.
    static constexpr int kPfSlice = 8;
    static constexpr int kPfSlots = kMaxT / kPfSlice;
    seg_plan plan_pf_slot[kPfSlots];    // fp32, with head (final chunk / generate)
    seg_plan plan_pf_nh_slot[kPfSlots]; // fp32, no head (scheduler non-final chunk)
    gemv_seg * d_segs_pf_slot[kPfSlots] = {};
    gemv_seg * d_segs_pf_nh_slot[kPfSlots] = {};
    // Decode buckets, one per row count (1..kMaxB): the decode runs EXACTLY
    // n_rows rows.  `g`/`e` are the recorded command graph, which only the
    // single-device path uses and only for the coarse row counts (see
    // graph.cpp's dec_graph_rows); a bucket without one is replayed
    // directly from its plan.
    struct dec_bucket {
        int tb;
        seg_plan plan;
        gemv_seg * d_segs = nullptr;
        std::unique_ptr<sx::command_graph<sx::graph_state::modifiable>> g;
        std::unique_ptr<sx::command_graph<sx::graph_state::executable>> e;
    };
    std::vector<dec_bucket> buckets_;

    float * h_logits = nullptr; // [kMaxB][vocab], pinned USM when available
    bool h_logits_pinned_ = false;
    // Per-emitted-token margin of the target's own logits for the last
    // generate() call (see spec_margins()).  Off by default: the plain path
    // already has the row on the host, but the speculative paths have to
    // download the verify's rows, which is a diagnostic-only cost.
    std::vector<float> spec_margins_;
    bool spec_margin_on_ = false;
    // Greedy qwen4exp decode's device argmax (see fetch_argmax).  The
    // model-owned decode forward enqueues it at the end of the mode-0 head so
    // the launch rides the same submission as the rest of the forward; the
    // 4-byte result lands in the pinned h_logits and the forward's own sync
    // waits for it.
    bool dec_argmax_dev_ = false;
    int32_t * d_dec_argmax_ = nullptr;
    // Separate scratch for the server scheduler's device greedy readout
    // (PF_GREEDY_DEV_ARGMAX).  NOT the drafters' verify_scratch (mtp.verify.d_argmax
    // / d_argval, shared by MTP and DFlash2) and NOT d_dec_argmax_ (qwen4exp's
    // generate_impl, enqueued inside its model-owned forward).  The scheduler
    // owns this one and launches it after decode_batch has synced, so no
    // forward or drafter can overwrite it between launch and readout.
    int32_t * d_greedy_argmax_ = nullptr;

    std::unique_ptr<sx::command_graph<sx::graph_state::modifiable>> g_pf;
    // prefill graph using the SI8/DP4A int8 path
    std::unique_ptr<sx::command_graph<sx::graph_state::modifiable>> g_pf8;
    std::unique_ptr<sx::command_graph<sx::graph_state::executable>> e_pf8;
    // prefills that are not the last prompt chunk do not need the LM head
    std::unique_ptr<sx::command_graph<sx::graph_state::executable>> e_pf8_nh;
    // CPU backend: prefill plans (final / non-final chunk) and their host
    // segment copies; recorded graphs above are unused on the CPU path
    seg_plan plan_pf8_nh_;
    gemv_seg * d_segs_pf8_nh = nullptr;
    // decode (batch-1) graph on the SI8/DP4A path
    std::unique_ptr<sx::command_graph<sx::graph_state::modifiable>> g_dec8;
    std::unique_ptr<sx::command_graph<sx::graph_state::executable>> e_dec8;

    // chunk-batched prefill (mode 2): GEMMs of all chunks batched per layer,
    // chunk-major row segments so one tensor's weights stay L2-hot.
    // One recorded graph per batch size (the chunk-row loops and the M-tiled
    // token count are baked into the recording, so each size needs its own).
    gemv_seg * d_segs_pfb = nullptr; // [kMaxB][plan.segs.size()] row-offset copies
    struct pfb_variant {
        int ntok = 0; // tokens covered (multiple of kMaxT)
        std::unique_ptr<sx::command_graph<sx::graph_state::modifiable>> g;
        std::unique_ptr<sx::command_graph<sx::graph_state::executable>> e;
    };
    std::vector<pfb_variant> pfb_vars_;
    seg_plan plan_pfb_;
    // Largest chunk-batched size to use for `rem` pending prompt tokens (0 =
    // none).  The dp4a path replays a recorded graph, so it is limited to the
    // recorded variants (one graph per batch size).  PF_GEMM_DNNL replays mode
    // 2 directly, where every multiple of kMaxT up to kMaxB*kMaxT is a valid
    // batch size, so it prefills the whole remainder in one forward (the old
    // 256+128+25 split re-read all weights three times for a 409-token prompt).
    int batched_prefill_fit(int rem) const {
        if (cpu_mode) {
            return 0; // CPU uses the chunked prefill path
        }
        // single-GPU oneDNN and multi-device with a oneDNN GPU partition both
        // replay mode 2 directly, where every batch size up to kMaxB*kMaxT is
        // valid (the last row may be partial, see step_info::n_real_row).
        // The md_int8 fallback must NOT take partial batches: its dp4a GEMM
        // (and the per-device w8/x8 layout) is only correct for a full
        // kMaxT-token row, so a partial mode-2 batch silently corrupts the
        // hidden state (visible as a decode-vs-prefill mismatch on 2-GPU
        // md_int8).  Fall through to the recorded multiples-of-kMaxT variants
        // and the chunked path for the tail, exactly like the fp32 path.
        if (use_dnnl || (multi_dev && dnnl_any_dev())) {
            // direct replay: any batch size up to kMaxB*kMaxT is valid (the
            // last row may be partial, see step_info::n_real_row)
            if (si::env::flag("PF_NO_PFB_PARTIAL")) { // A/B: old multiple-of-kMaxT only
                int n = (rem / kMaxT) * kMaxT;
                if (n > kMaxB * kMaxT) {
                    n = kMaxB * kMaxT;
                }
                return n >= 2 * kMaxT ? n : 0;
            }
            // PF_PFB_MAX_M: optional cap on the mode-2 batch (A/B; 0 = no cap)
            //
            // The old default capped the multi-device batch at kMaxT because a
            // batch of M >= 2*kMaxT produced wrong logits.  The real cause was
            // the fully-fused GDN kernel (PF_GDN_FUSE=2) ignoring `nreal_arg`:
            // the fused mode-2 call passes one row of T tokens, but the kernel
            // used row_nr(info, 0) = kMaxT, so only the first chunk row got the
            // recurrence and every later row saw a stale state.  gdn.cpp now
            // honors nreal_arg (like cpu_gdn), so mode-2 is correct at any M
            // and the cap is gone.  Keeping it at kMaxT cost ~7x on multi-device
            // pp512 (mode-1 chunked, ~91 t/s vs ~660 t/s mode-2 on 2x A770).
            const char * em = si::env::str("PF_PFB_MAX_M");
            const int mcap = em ? atoi(em) : 0;
            if (multi_dev && mcap > 0) {
                return std::min(rem, mcap);
            }
            return std::min(rem, kMaxB * kMaxT);
        }
        int best = 0;
        for (const auto & v : pfb_vars_) {
            if (v.ntok <= rem && v.ntok > best) {
                best = v.ntok;
            }
        }
        return best;
    }
    bool pf8 = false;
    bool pf8_dec = false; // SI8 decode (needs packed weights to win; off by default)
    // oneDNN int8 matmul for the chunk-batched (mode 2) prefill
    // (PF_GEMM_DNNL, default on); null when disabled with PF_GEMM_DNNL=0
    std::unique_ptr<dnnl_gemm> dnnl;
    bool use_dnnl = false;
    // multi-device: one dnnl_gemm per GPU backend, each bound to that device's
    // queue and holding only the layers that device computes (CPU layers keep
    // reading the GGUF blocks; there are no SIn w8 copies on this path, so the
    // weight keys are the fp32 device-weight pointers the plan segments carry
    // in gemv_seg::w).  Null entries for CPU backends and when PF_GEMM_DNNL=0.
    std::vector<std::unique_ptr<dnnl_gemm>> dnnl_dev_;
    // true when at least one GPU backend owns a dnnl_gemm: multi-device prefill
    // then runs every GPU layer on oneDNN via the full-chunk pf8-style plan
    bool dnnl_any_dev() const {
        return std::any_of(dnnl_dev_.begin(), dnnl_dev_.end(),
                           [](const std::unique_ptr<dnnl_gemm> & d) { return d != nullptr; });
    }
    // the dnnl_gemm bound to backend `dev` (the single-device instance, or the
    // device's own in multi-device mode; null on CPU backends)
    dnnl_gemm * dnnl_for(int dev) const {
        if (!multi_dev) {
            return dnnl.get();
        }
        return (size_t)dev < dnnl_dev_.size() ? dnnl_dev_[(size_t)dev].get() : nullptr;
    }
    std::unique_ptr<sx::command_graph<sx::graph_state::executable>> e_pf;

    seg_plan plan_pf_, plan_pf8_, plan_dec8_;

    // ------------------------------------------------------------------
    // MTP (NextN) speculative draft head.  Enabled when the GGUF ships a
    // blk.<n_layer> NextN block and the caller asked for it (--mtp N).  The MTP
    // layer is a full-attention qwen35 block that runs on the primary device and
    // owns its own paged KV slice (attention layer index attn_layers()-1), so it
    // shares the block table, the prefix cache and the KV storage type.
    // ------------------------------------------------------------------
    // The state itself is in spec/mtp_state.h.
    mspec_state mtp;

    void mtp_rollback(int j);
    const wt & draft_head() const { return m.mtp.shared_head.data ? m.mtp.shared_head : m.output; }
    void build_mtp_plan();
    void mtp_gemv(int ci, int M, int step = -1);
    // the NextN block's routed experts + shared-expert epilogue.  Called
    // for the plan's moe_routed / moe_epilogue calls; a no-op when the
    // draft layer is dense.
    void mtp_moe(int ci, int M, int step = -1);
    // run the MTP layer over `n` tokens at positions pos0.. (mode 1 layout:
    // row 0, n <= kMaxT).  `h` is the main model's hidden [token][n_embd] for the
    // same tokens (h_{-1} comes from hprev), extra_writes the KV and the head.
    void mtp_forward(const int32_t * toks, const float * h, const float * hprev, int n, int slot, int pos0,
                     bool with_head, const int32_t * tok_dev = nullptr, int step = -1);
    // verify forward: main model over `n` tokens at pos0..; logits land in
    // d_logits rows 0..n-1.  Also fills mtp.d_mtp_hprev with the hidden at each row.
    void mtp_verify(const std::vector<int> & toks, int n, int slot, int pos0);
    std::vector<int> generate_mtp(const std::vector<int> & prompt, const gen_params & gp,
                                  const std::function<bool(int)> & cb, std::vector<float> * first_logits);

    // ---- DFlash / DFlash2 draft model (src/engine/spec/dflash.cpp) --------
    // A block-diffusion drafter in its own GGUF: it reads the target's hidden
    // states at `dflash.target_layers`, keeps its own K/V ring for every committed
    // token, and emits a whole block of candidates in one forward pass.  Enabled
    // by --spec-type dflash2 (a non-empty --spec-draft-model).
    // The state itself is in spec/dflash_state.h.
    dflash_state dfl;

    // --spec-draft-model was asked for (setup_dflash runs after the weight
    // conversion, so setup_md_dnnl cannot ask dfl).  A draft's verify is a
    // *recorded* multi-row forward, so the lazy oneDNN weight ladder must not be
    // the default there.
    bool draft_requested_ = false;

    void setup_dflash(const std::string & draft_path);
    bool df_gemm(const wt & w, const float * x, int xs, float * out, int os, const float * res, int M,
                 const float * up = nullptr, int us = 0);
    bool df_gemm_head(const float * x, int M);
    size_t df_ring_stride_bytes() const;
    void df_inject(int M, int pos0, int feat_row);
    void df_block(int pos0, const int32_t * toks, int M);
    std::vector<int> df_draft(int pos0, int anchor_tok, int n_max);
    std::vector<int> generate_dflash(const std::vector<int> & prompt, const gen_params & gp,
                                     const std::function<bool(int)> & cb, std::vector<float> * first_logits);
    // index of this layer in the draft's target_layers list, or -1
    int df_tgt_slot(int layer) const {
        if (!dfl.dfm_) {
            return -1;
        }
        for (int i = 0; i < dfl.dfm_->hp.n_tgt_layer; i++) {
            if (dfl.dfm_->hp.tgt_layer[i] == layer) {
                return i;
            }
        }
        return -1;
    }

    // fp32 (scale, min) side arrays for Q4_K/Q5_K, keyed by the tensor's host data pointer
    std::unordered_map<const void *, sycl::float2 *> meta32_;
    bool use_meta32 = false;
    void build_meta32(sycl::queue & q);
    const sycl::float2 * meta32_of(const void * data) const {
        auto it = meta32_.find(data);
        return it == meta32_.end() ? nullptr : it->second;
    }

    std::mutex mtx;
    // `mtp_k` > 0 turns on the MTP (NextN) draft head; a non-empty `draft_path`
    // turns on a DFlash/DFlash2 drafter loaded from its own GGUF (the two are
    // the two --spec-type values and are mutually exclusive).

    engine(const engine_config & cfg);
    ~engine();

    void reset_state();

    // ---- both entry points assume the caller holds `mtx` ----
    // process `n` tokens of one sequence starting at `start` (n <= kMaxT); the
    // sequence's KV blocks must already be assigned in its table row `slot`
    void prefill_chunk(const std::vector<int> & toks, int start, int n, int slot, bool with_head = true);
    // Prefill a whole text prompt with the fastest available path: the
    // chunk-batched mode 2 for every full kMaxT multiple it supports and the
    // chunked mode 1 only for the <kMaxT tail (or when no batched variant
    // exists, e.g. the CPU backend).  The sequence's KV blocks must already be
    // assigned in table row `slot`.
    // Prefill `n` tokens starting at their absolute token/KV position `start`.
    // The default covers the ordinary whole-prompt single-sequence path.
    // `watch`, when given, is updated with the absolute position completed so
    // far (see prefill_watch); it is a display/control-plane aid only.
    void prefill_text(const std::vector<int> & toks, int slot, int n, int start = 0, prefill_watch * watch = nullptr);
    // chunk-batched prefill: one row per kMaxT chunk, all chunks of one prompt
    // in a single forward (GEMMs segment-major, weights L2-hot).  Replayed
    // directly (mode 2): recorded graphs on single-device dp4a, oneDNN direct on
    // single-GPU PF_GEMM_DNNL, per-device oneDNN + i8_gemm on the multi-device
    // GPU/CPU partitions (batched_prefill_fit() enables it there).
    void prefill_batch(const std::vector<int> & toks, int start, int n, int slot, int pos0);
    // Multi-device prefill pipeline helpers (see prefill_batch).
    void pf_pipe_finish(bool head);
    void prefill_flush();
    static void setup_pf_info(step_info * inf, const std::vector<int> & toks, int start, int n, int slot, int pos0);
    // one decode step for up to kMaxB sequences; returns the logits rows
    void decode_batch(const int32_t * tokens, const int32_t * poss, const int32_t * slots, int n_rows);
    // copy the logits of row r to the host
    void fetch_logits(int row, float * out);
    // device-side argmax of logits row r (greedy decode; the fast path that
    // avoids the 993 KB D2H fetch and the host scan).  Same tie rule as the
    // host scan: the lowest token id wins.
    int fetch_argmax(int row);
    // Default PF_GREEDY_DEV_ARGMAX path for the scheduler (opt out with =0): argmax logits row `row`
    // on the device and return the token id, or -1 when the caller must take the
    // host path (NaN at index 0, an invalid id, or no GPU on the primary device).
    // Uses d_greedy_argmax_, not the forward's/drafters' argmax scratch.
    int fetch_greedy_argmax(int row);
    // True when d_logits is a device allocation on a GPU primary device.  A CPU
    // partition's scratch is host USM, so a device kernel there would read the
    // wrong address space.
    bool can_greedy_dev_argmax() const;
    // LM head on the last prefill hidden (tests/diagnostics; generate_mtp uses
    // it for the prompt's first token after its multi-batch prefill).
    std::vector<float> run_head();
    // Per-position logits streaming for perplexity / prompt_logprobs scoring.
    // `cb(pos0, nrows, logits, vocab)` receives host logits row-major for token
    // positions [pos0, pos0+nrows) of the scored window (the position index,
    // not the target index).  Fresh state per call (all slots/KV/recurrent/step
    // info reset), banded LM head so no full logits matrix is materialized, and
    // normal prefill/decode/MTP/prefix-cache paths are untouched when no
    // scoring call is active.
    using score_logits_fn = std::function<void(int pos0, int nrows, const float * logits, int vocab)>;
    void score_tokens(const std::vector<int> & tokens, int band_rows, const score_logits_fn & cb);
    // Run the LM head over a primary-device hidden matrix [nrows][n_embd] in
    // bands and stream logits rows through score_cb_.  Used by score_tokens and
    // by a model-owned forward's score_prefill hook.
    void score_head_hidden(const float * hidden, int nrows, int base_pos);
    bool score_active_ = false;
    int score_band_rows_ = 32;
    score_logits_fn score_cb_;
    float * d_score_logits_ = nullptr;
    int d_score_logits_rows_ = 0;
    float * h_score_logits_ = nullptr;
    // The target's own top1-top2 margin at every token the last generate()
    // call emitted, in emission order.  Empty unless the run was made with
    // margin recording on (engine_config::spec_margins or PF_SPEC_MARGIN=1).
    //
    // This is the oracle the speculative paths are judged by: a difference
    // from the plain greedy stream is a near-tie (and therefore benign) exactly
    // when the margin at that step is below specq::kNearTieMargin.  See
    // src/engine/spec/spec_quality.h.
    const std::vector<float> & spec_margins() const {
        return spec_margins_;
    }
    // Record one emitted token's margin.  A no-op when recording is off.
    void note_margin(float m) {
        if (spec_margin_on_) {
            spec_margins_.push_back(m);
        }
    }
    // The margin of one host logits row, recorded for the token it produced.
    void note_margin_of(const float * row, int n) {
        if (spec_margin_on_) {
            spec_margins_.push_back(specq::top2_margin(row, n));
        }
    }
    // run the prefill forward without a graph (diagnostics / fallback)

    // ---- simple single-sequence API (kept for tests / CLI) ----
    void reset_single();
    std::vector<float> eval(const std::vector<int> & tokens);
    std::vector<int> generate(const std::vector<int> & prompt, const gen_params & gp,
                              const std::function<bool(int)> & cb, std::vector<float> * first_logits = nullptr);
    // The architecture's own speculative loop when it has one, else generate().
    std::vector<int> generate_spec(const std::vector<int> & prompt, const gen_params & gp,
                                   const std::function<bool(int)> & cb = nullptr);
    // Bypass the speculative router for an independent greedy baseline (tests
    // and diagnostics).  Uses the same single-sequence forward and sampler.
    std::vector<int> generate_plain(const std::vector<int> & prompt, const gen_params & gp,
                                    const std::function<bool(int)> & cb, std::vector<float> * first_logits = nullptr);
    // multimodal variant: `p` carries the expanded tokens, the vision
    // embeddings and the M-RoPE positions of the prompt
    std::vector<int> generate_mm(const mm_prompt & p, const gen_params & gp, const std::function<bool(int)> & cb,
                                 std::vector<float> * first_logits = nullptr);
    // Prompt tokens served from the model-owned prefix cache on the most recent
    // generate()/generate_mm() call (ds41 today; 0 for every other forward).
    // Reset per call, and atomic so the server's post-generate read cannot race
    // a concurrent request's reset.
    size_t last_cached_tokens() const {
        return last_cached_tokens_.load(std::memory_order_relaxed);
    }
    bool is_eos(int tok) const {
        return tok == tk.eos_id || tok == tk.eot_id;
    }

    // zero the recurrent state (GDN + conv) of one slot (used when admitting a sequence)
    void zero_slot(int slot);

    // block allocator (host side).  alloc_block() first evicts prefix-cache
    // nodes and then commits more pool memory (up to pool_cap) before failing.
    int alloc_block();
    void free_block(int b);
    bool has_free_block() const {
        return !free_blocks_.empty();
    }
    void set_table(int slot, const std::vector<int> & blocks);
    // true iff every slot up to pos+lookahead has a block
    bool ensure_block_headroom(std::vector<int> & blocks, int pos, int lookahead);
    void reset_step_info(step_info * inf);

    // block pool accounting (host side, informational)
    int pool_free_blocks() const {
        return (int)free_blocks_.size();
    }
    int pool_used_blocks() const {
        return pool_blocks - (int)free_blocks_.size();
    }
    void pool_print(const char * tag) const;
    // bytes of one block in one attention layer, per side (element-size aware)
    size_t kv_block_bytes() const;
    size_t kv_v_block_bytes() const;
    size_t kv_elem_bytes() const {
        return (size_t)kv_dtype_bytes(kv_k_dtype());
    }
    // committed and reserved K+V bytes over all attention layers
    size_t kv_bytes_total() const {
        return (kv_block_bytes() + kv_v_block_bytes()) * (size_t)attn_layers() * pool_blocks;
    }
    // ---------------- control plane: the device memory view ----------------
    // What the router's control plane asks about: per device, its identity
    // and its memory, plus how much of it this model holds.  The router uses
    // it for the empirical VRAM admission (docs/design/16-router.md §9): the
    // free memory a worker reports AFTER it loaded is what the next model of
    // the same device group has to fit into.
    struct device_mem_info {
        int index = 0;                // the physical GPU ordinal
        std::string name;
        uint64_t total_vram_bytes = 0;
        // What this model leaves on the card (the capacity minus its own
        // footprint).  The driver's figure is kept separately: on the Level
        // Zero backend it does not count the SYCL allocations.
        uint64_t free_vram_bytes = 0;
        uint64_t driver_free_vram_bytes = 0;
        uint64_t used_bytes = 0;      // what THIS model put on the device
        uint64_t kv_bytes = 0;        // the KV pool this device holds
    };
    std::vector<device_mem_info> device_memory() const;

    size_t kv_bytes_cap() const {
        return (kv_block_bytes() + kv_v_block_bytes()) * (size_t)attn_layers() * pool_cap;
    }
    // copy `n` elements of one KV vector out of the pool into fp32 (converts
    // the storage type; used by the stage tests)
    // `elem_off` is relative to the layer's slice (i.e. block * per_block);
    // the layer selects both the device and the slice, because the pool base
    // is per-device and the d_kpool member is null on a layer map.
    void kv_read_vec(int layer, int which, size_t elem_off, float * dst, int n);
    // Element offset of one block's K (which=0) or V (which=1) inside the paged
    // pool, i.e. the `elem_off` to hand kv_read_vec to read that block.
    //
    // Exposed because kv_read_vec indexes the whole pool
    // ([layer][block][kv head][token][dim]) while the per-layer element stride
    // follows from the pool's private n_blocks and the storage type's element
    // size.  A caller therefore cannot address layer != 0 without either
    // guessing or duplicating the engine's layout - and a check that only ever
    // reads layer 0 is exactly the kind of narrow check that reports "the KV
    // round-trips fine" while a later layer is corrupt.
    size_t kv_block_elem_off(int which, int layer, int block) const;
    // Number of attention layers that own a paged KV slice (the main model's,
    // plus the MTP draft head's when it is enabled).  Public because it is the
    // layer count a caller must iterate to inspect the whole KV, and guessing it
    // is how a check ends up reading one layer and calling the KV sound.
    int n_attn_layers() const { return attn_layers(); }
    // Slot axis of the recurrent state (max_slots clamped to kMaxB).  A
    // model-owned forward that keeps its own per-sequence state (Inkling-2's
    // per-visit KV rings and conv history) sizes that state from this, not from
    // kMaxB, so --max-slots stays the single knob for it.
    int state_slots() const { return state_slots_; }
    // Startup-only memory adaptation for model-owned MTP: when the selected or
    // context-tier KV type leaves too little device memory for the draft state
    // (or a byte-capped pool cannot hold the request), free the unused KV pool,
    // step K/V down (f32 -> f16 -> i8 -> i4, bf16 -> i8), and rebuild the pool
    // at the lower precision.  Refuses once any block is live or any
    // prefix-cache node exists, so it can never corrupt existing KV/state.
    bool kv_downgrade_for_mtp(const char * why);
    // Lower the concurrent-slot count before the model-owned setup allocates
    // per-slot state.  Used by a model whose per-sequence KV ring is large: the
    // scheduler caps admission at max_slots and the visit buffers at
    // state_slots(), so both must move together.  Never raises the count.
    void cap_state_slots(int n) {
        if (n < 1) {
            n = 1;
        }
        if (n < max_slots) {
            max_slots = n;
        }
        state_slots_ = std::max(1, std::min(max_slots, kMaxB));
    }

    // ---- prefix cache (PF_PREFIX_CACHE=1) -------------------------------
    // A cache node is one full 32-token block of a prefilled prompt, keyed by a
    // chained hash of the parent node and the block's token ids.  Each node may
    // carry a checkpoint of the recurrent state (GDN + conv, ~19 MB) at its
    // boundary; without it a node is useless for this hybrid model, so only
    // nodes whose checkpoint exists are matched on admit.
    // All entry points assume the caller holds `mtx`.
    bool pc_enabled = false;
    int pc_max_states = 0; // checkpoint budget (nodes <= pc_max_states)
    uint64_t pc_stat_hits = 0, pc_stat_misses = 0, pc_stat_tokens = 0;
    uint64_t pc_stat_states = 0, pc_stat_evict_nodes = 0, pc_stat_evict_states = 0;
    // ---- disk tier (PF_PC_DIR / --pc-dir) --------------------------------
    // A lookup walks the tiers in order VRAM -> RAM -> disk; an eviction
    // demotes the node the other way (VRAM -> RAM -> disk -> dropped).  The
    // RAM and disk tiers keep the serialized record and are LRU bounded; VRAM
    // is bounded by the checkpoint pool plus the KV block pool.
    std::string pc_dir;       // disk base directory (empty = no disk tier)
    size_t pc_vram_bytes = 0; // VRAM budget the checkpoint pool was sized from
    size_t pc_disk_bytes = 0; // disk budget (0 = unbounded once enabled)
    size_t pc_ram_bytes = 0;  // host-RAM budget (0 = no RAM tier)
    bool pcd_enabled = false; // pc_dir set and the store opened
    bool pcr_enabled = false; // RAM tier open
    std::unique_ptr<pc_disk_store> pcd;
    std::unique_ptr<pc_ram_store> pcr;
    uint64_t pc_stat_spills = 0, pc_stat_loads = 0;                     // to/from disk
    uint64_t pc_stat_ram_stores = 0, pc_stat_ram_loads = 0, pc_stat_ram_spills = 0;
    // open the model-scoped directory and load the record index (no data)
    void pc_disk_init();
    void pc_ram_init();
    // on graceful shutdown move every resident VRAM node and all RAM records
    // into the disk tier (no-op without a disk directory)
    void pc_flush_to_disk();
    // match `prompt` against the cache, restore the recurrent state and append
    // the matched blocks to `blocks`; returns the matched token count (0 if the
    // slot must be zeroed by the caller)
    int pc_admit(int slot, const std::vector<int> & prompt, std::vector<int> & blocks);
    // reserve checkpoint slots for the block boundaries this forward completes
    // (called from prefill_chunk/prefill_batch); the conv/GDN kernels write the
    // snapshots, pc_commit links them to the cache nodes afterwards.
    // `tok_off` is where token position `pos0` lives in `toks`.
    void pc_capture_begin(int slot, const std::vector<int> & toks, int tok_off, int pos0, int n,
                          bool single_boundary = false, int tag = -1, step_info * target = nullptr,
                          int grid_multi = 0);
    // register the blocks of the just-prefilled prompt [0, done) as cache nodes
    // and attach the checkpoint slots captured by the forward.  `tag` selects
    // the reservation group (default -1; PF_Q4_PP uses 0/1 for the two chunk
    // parities so two chunks can be in flight before the first is committed).
    void pc_commit(int slot, const std::vector<int> & toks, const std::vector<int> & blocks, int done,
                   int tag = -1);
    // release checkpoint slots reserved by an uncommitted capture group
    void pc_release_pending(int tag);
    // release a retiring sequence's blocks: cached nodes lose a reference, the
    // rest go back to the pool
    void pc_retire(int slot, const std::vector<int> & blocks);
    void pc_print_stats(const char * tag) const;
    bool pc_on() const {
        return pc_enabled;
    }
    int pc_nodes() const {
        return (int)pc_nodes_.size();
    }
    // Test/diagnostic: all cache indexes must name the current node after a
    // swap-remove eviction.  Not called from the hot path.
    bool pc_indices_valid() const;
    size_t pc_disk_records() const {
        return (pcd_enabled && pcd) ? pcd->count() : 0;
    }
    size_t pc_ram_records() const {
        return (pcr_enabled && pcr) ? pcr->count() : 0;
    }

private:
    std::priority_queue<int, std::vector<int>, std::greater<int>> free_blocks_;
    void alloc_buffers();
    void build_graphs();
    void build_plans();
    // allocate `bytes` on the active backend's memory (device USM for GPU, host
    // USM for the CPU backend) so the same engine scratch works for both
    void * alloc_bytes(size_t bytes);
    // allocate on a specific backend's memory (device USM for that GPU, host USM
    // for the CPU backend); used by the multi-device KV pools
    void * dev_alloc_on(int dev, size_t bytes);
    void setup_multi_device(const std::string & layer_map);
    // multi-device: upload only the tensors of the layers placed on `dev` (plus
    // the global tensors that always run on the primary device) into that
    // backend's weight_maps_ entry, so the GPU memory holds just its partition
    void upload_device_weights(int dev);
    // after every weight tensor has been copied/converted to its device, drop
    // the GGUF mmap's host-resident pages from this process (the mapping stays
    // valid; CPU partitions keep theirs because their kernels read the mmap)
    void release_host_weight_pages();
    template <typename T> T * alloc_elems(size_t n) {
        return (T *)alloc_bytes(n * sizeof(T));
    }
    seg_plan build_plan(int T, int tb, bool head_batched, bool use_w8 = false, bool with_head = true);

    // ---- multi-device decode command graphs --------------------------------
    // The multi-device path replays record_forward directly, so a single-token
    // decode pays the per-kernel dispatch latency of ~700 submissions per step
    // (measured ~9 ms of a 62 ms step).  The single-device path hides that
    // behind a SYCL command graph; this does the same per partition: one graph
    // per contiguous device run of the layer loop, plus the embedding on the
    // first phase and the output norm + LM head on a final primary-device
    // phase, replayed in order with the existing host-staged handoff between
    // them.  Only the batch-1 decode plan is graphed; batched decode and
    // prefill keep the direct replay.
    struct md_phase {
        int dev = 0;
        int l0 = 0, l1 = 0; // layer range [l0, l1)
        bool embed = false; // embedding first (primary device)
        bool head = false;  // output norm + LM head after (primary device)
    };
    struct md_cmd_graph {
        md_phase ph;
        std::unique_ptr<sx::command_graph<sx::graph_state::modifiable>> g;
        std::unique_ptr<sx::command_graph<sx::graph_state::executable>> e;
    };
    // Split the layer loop into contiguous device runs (embedding+head live on
    // the primary device); shared by the decode/verify graph builders and the
    // prefill pipeline.
    std::vector<md_phase> split_md_phases() const;
    std::vector<md_cmd_graph> md_dec_;
    bool md_dec_ok = false;
    // The MTP verify's own command graphs.  Same phase split as the decode
    // (one graph per contiguous device run, host handoff between), but the
    // recorded pass is the mode-2 batch over k+1 rows: a fixed shape, so it is
    // recorded once and replayed every cycle.  See build_md_verify_graphs().
    std::vector<md_cmd_graph> vf_dec_;
    bool vf_dec_ok = false;
    int vf_dec_rows = 0;

    // Multi-device prefill pipeline: the layer split into contiguous device runs
    // (device 0 with the embedding, device 1, device 0 with the head).  When the
    // map is exactly this two-GPU-partition shape, prefill_batch overlaps chunk
    // i+1 on device 0 with chunk i on device 1 instead of running them strictly
    // one after the other (T0+T1 -> max(T0,T1)).
    std::vector<md_phase> md_pf_phases_;
    bool pf_pipe_ok_ = false;
    int pf_pipe_count_ = 0; // parity source for the double-buffered step_info
    void build_md_dec_graphs();
    void replay_md_dec_graphs();
    void build_md_verify_graphs();
    void replay_md_verify_graphs();
    // true when the recorded verify graphs are usable for a `rows`-row pass at
    // `pos0`; false falls back to the direct replay.
    bool vf_graph_usable(int rows, int pos0) const;

    // ---- qwen4exp decode command graph (PF_Q4_DEC_GRAPH) ----------------
    // The model-owned forward records one SYCL command graph per contiguous
    // device run (split_md_phases) and replays them with the existing host
    // residual handoff.  The 16-gram PLE gather and the QSA dense update are
    // host state, so they run in a per-step prologue/epilogue around the
    // replays rather than being baked into the graph.
    std::vector<md_cmd_graph> q4_dec_;
    bool q4_dec_ready_ = false;
    int q4_dec_state_ = 0; // 0 = not attempted, 1 = ready, 2 = disabled
    bool q4_dec_sparse_ = false; // the recorded graph is the sparse-QSA decode path
    int q4_dec_pool_cap_ = 0;    // sparse graph pool-count grid capacity
    int q4_dec_slot_ = -1;       // slot the sparse graph's QSA pointers belong to
    bool q4_dec_band_ = false; // a phase is being recorded
    int q4_dec_phase_ = 0;
    std::vector<md_phase> q4_dec_phases_;
    bool q4_decode_graph_usable(int n_rows, int pos0, int slot0);
    void q4_build_decode_graphs();
    void q4_drop_decode_graphs();
    // Drop a recorded decode graph before freeing/reallocating any QSA staging
    // or device buffer whose pointer the graph may have captured.  Thread-safe
    // and no-op when no graph is recorded; the next decode step re-records it.
    void q4_invalidate_decode_graph();
    void q4_replay_decode_graphs(int n_tok);
    void q4_dec_prologue(int n_tok);
    void q4_dec_epilogue(int n_tok);
    void q4_ple_gather(int dev, int n_tok, int mode, const step_info * inf_override = nullptr);
    void q4_ple_commit(int n_tok);
    void q4_handoff_res(int from, int to, int n_tok);

    void record_forward(int mode, const seg_plan & plan, gemv_seg * d_segs, int rows, gemv_seg * d_segs_rows = nullptr,
                        int at_nsp_hint = 0, const md_phase * ph = nullptr, const step_info * info = nullptr);

    // shared body of generate/generate_mm (mm == nullptr for text-only prompts)
    std::vector<int> generate_impl(const std::vector<int> & prompt, const mm_prompt * mm, const gen_params & gp,
                                   const std::function<bool(int)> & cb, std::vector<float> * first_logits,
                                   bool allow_spec = true);
    // Prompt tokens the model-owned forward reused from its own prefix cache
    // (ds41).  Every other architecture reports through sequence::reused.
    std::atomic<size_t> last_cached_tokens_{0};

    // dynamic pool internals
    struct kv_extent {
        int first = 0; // first block id covered
        int count = 0; // blocks covered
        size_t map_bytes = 0;   // K mapping size
        size_t map_v_bytes = 0; // V mapping size (== map_bytes unless --kv-type K:V mixed)
        // one physical allocation per (attention layer, K/V): a physical_mem
        // object can only be mapped once
        std::vector<std::unique_ptr<sx::physical_mem>> phys_k, phys_v;
    };
    std::vector<kv_extent> kv_extents_;
    std::vector<int> extent_used_;    // blocks in use per extent
    std::vector<uint8_t> block_used_; // [n_blocks] 1 = allocated
    std::vector<int> block_extent_;   // [n_blocks] extent index or -1
    int kv_align_blocks = 32;         // blocks per 2 MB mapping granule
    void kv_setup(int n_attn, int initial_blocks);
    // QSA pooling: reserve the dummy block that absorbs the per-token store past
    // the dense region, and point every slot's table entries there.
    bool kv_grow(int want);
    void kv_shrink();
    void kv_release_pool();
    int kv_cap_mb_cfg_ = -1; // engine_config::kv_cap_mb, kept for pool rebuild
    int kv_blocks_cfg_ = 512; // engine_config::n_blocks, kept for pool rebuild
    void pool_note_peak() {
        if ((uint64_t)pool_used_blocks() > pool_peak) {
            pool_peak = pool_used_blocks();
        }
    }
    int attn_layers() const;
    // base pointers of global attention layer `a`'s K/V storage (+ int8 scale
    // planes, null when the kv type has none): the single pool on the normal
    // path, the owning device's pool in multi-device mode (block ids are global,
    // so `block` offsets within each device's local layer stride are the same)
    // backend index that owns global attention layer `a` (0 when single-device)
    int attn_dev(int a) const;


    // prefix cache internals
    struct pc_node {
        uint64_t hash = 0;
        int32_t block = -1;
        int32_t refcount = 0; // live sequences holding this block
        uint64_t lru = 0;
        int32_t state = -1;       // checkpoint slot or -1
        int32_t depth = 0;        // blocks in this node's hash chain (1 = root)
        int32_t toks[kBlockSize]; // token ids (exact verification on lookup)
    };
    std::vector<pc_node> pc_nodes_;
    std::unordered_map<uint64_t, int32_t> pc_map_; // chained hash -> node
    std::vector<int32_t> pc_block_node_;           // block id -> node or -1
    uint64_t pc_clock = 0;
    float * d_pc_states = nullptr; // [pc_max_states][pc_state_floats]
    size_t pc_state_floats = 0;
    std::vector<int32_t> pc_state_owner; // checkpoint slot -> node
    std::vector<int32_t> pc_state_free;
    std::vector<uint64_t> pc_state_stamp;
    // checkpoint slots reserved for the *current* forward, linked to nodes by
    // pc_commit: {node hash, checkpoint slot}.  The default group is the single
    // forward path; groups 0/1 are the in-flight chunk parities of PF_Q4_PP.
    std::vector<std::pair<uint64_t, int32_t>> pc_pending_;
    std::vector<std::pair<uint64_t, int32_t>> pc_pending_pp_[2];
    std::vector<std::pair<uint64_t, int32_t>> & pc_pending_group(int tag);
    struct pc_slot {
        uint64_t chain = 0;     // chained hash through the last registered block
        int32_t registered = 0; // number of leading blocks that are cache nodes
        bool tracking = false;  // pc_admit ran for this slot: capture snapshots
    };
    std::array<pc_slot, kMaxB> pc_slot_;

    static uint64_t pc_hash_block(uint64_t chain, const int32_t * toks);
    int pc_find(uint64_t chain, const int32_t * toks) const; // node index or -1
    int pc_add_node(uint64_t chain, const int32_t * toks, int block, int depth);
    void pc_restore_state(int slot, int st);
    int pc_state_take();           // free or LRU-evicted checkpoint slot, -1 if none
    void pc_state_drop(int st);    // drop the checkpoint of its owner node
    void pc_state_release(int st); // unowned reserved slot back to the free list
    int pc_evict_lru();            // evict one unreferenced node; 1 = evicted
    void pc_evict_node(int ni);
    // disk tier helpers
    size_t pc_block_blob_bytes() const; // serialized K/V(+scales) of one block
    void pc_serialize_block(int block, std::vector<uint8_t> & blob);
    void pc_deserialize_block(const uint8_t * blob, int block);
    void pc_serialize_state(int st, std::vector<float> & out);
    void pc_deserialize_state(const float * in, int st, int depth_blocks);
    // The checkpoint blob's architecture-owned tail, in floats (0 when the
    // forward has no extras): the arch_ops hook, so the generic tiers size a
    // record without knowing which forward wrote it.
    size_t pc_state_extra_floats(int depth_blocks) {
        return aops_ && aops_->pc_extra_floats ? aops_->pc_extra_floats(*this, depth_blocks) : 0;
    }
    // demote a node to the next enabled tier (RAM, else disk); returns true
    // when the record is stored in a lower tier
    bool pc_demote_node(int ni);
    // write a node straight to disk, bypassing the RAM tier (flush path)
    bool pc_node_to_disk(int ni);
    void pc_ram_to_disk(pc_ram_entry e);
    // promote a serialized record into a fresh VRAM node; returns the node or -1
    int pc_promote_bytes(const pc_disk_meta & meta, const uint8_t * blob, const float * state);
    int pc_promote_ram(uint64_t hash, const int32_t * toks);
    int pc_promote_disk(pc_disk_meta meta);
    // attach a checkpoint that only a lower tier holds to an existing VRAM node
    bool pc_attach_state_from_lower(int ni, uint64_t hash, const int32_t * toks);
    size_t gdn_per_slot() const;
    size_t conv_per_slot() const;
};

} // namespace si
