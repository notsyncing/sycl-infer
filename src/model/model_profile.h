#pragma once
// ---------------------------------------------------------------------------
// Model profiles: the declarative, per-architecture description of what a model
// *is* and which engine mechanisms it is allowed to use.
//
// WHY THIS EXISTS
// ---------------
// qwen4exp differs from the generic Qwen3.5 stack in ways that are not device
// tuning: it walks its own forward pass (hyper-connections, PLE, QSA, a
// per-expert LRU bank), it cannot use the prefix cache or MTP yet, it wants one
// decode row and a whole-prompt server prefill, and its file cannot be converted
// to the SIn/oneDNN weight stores.  Those decisions used to be per-model flags
// scattered through engine.cpp and scheduler.cpp.  A model profile
// puts them in one auditable place, the same way a device profile does for the
// GPU.
//
// THE BOUNDARY -- MODEL VS DEVICE
// -------------------------------
// A field belongs here when it is a property of the *model file / architecture*:
// the forward kind, HC/PLE/QSA geometry, whether the prefix cache can represent
// its state, which weight representations its file can use, whether MTP/DFlash/MM
// are wired, and which owner runs its routed experts.
//
// A field does NOT belong here when it is:
//   * a per-card tuning value (kernel split counts, work-group widths, u4/k5/cb4
//     defaults, occupancy) - that is src/device/<profile>.cpp;
//   * a per-layer expert plane size or any VRAM/memory budget (`sg/su/sd`, the
//     bank budget, `--moe-vram-mb`, `--ctx`, KV type) - those are properties of
//     the specific file and the run, not of the architecture, and a profile that
//     carried them would silently serve the wrong strides for another file.
//
// Per-*size* defaults of one architecture (its 35B vs its 104 GiB variant) DO
// belong here: they are declared as tiers keyed by n_embd (`kv_tiers`,
// `md_split_tiers`), so same-architecture-different-size models are expressed
// without naming either file.
//
// The static profile is data.  Anything that needs per-engine state stays in the
// engine; selection is by the GGUF's exact `general.architecture` key (the
// loader registry is the single table), never by a fuzzy name matcher.
//
// An environment variable still overrides a profile *default* (PF_PREFIX_CACHE,
// PF_MD_SPLITS, --engram-ram-mb, ...): the profile is what the engine does
// unasked, the env/CLI is the A/B.
// ---------------------------------------------------------------------------
#include <cstddef>

namespace si {

struct model_profile {
    // How the forward pass is executed.  `generic_plan` is the shared
    // seg_plan/record_forward path; `hc_ple_qsa` is the qwen4exp walk
    // (arch/qwen4exp/forward.cpp), which cannot be expressed as the generic plan.
    enum class fwd_kind { generic_plan, hc_ple_qsa, deepseek41, inkling2 };

    // Which vision tower an mmproj for this architecture is.  The loader
    // (src/mm/vision.cpp) is one module that implements every variant; this
    // field selects the per-architecture differences (fused vs separate q/k/v,
    // position embeddings, FFN/merger activation, head width) and is
    // cross-checked against the mmproj's own `clip.projector_type`.
    enum class vision_kind { none, qwen3vl, qwen2vl, deepseek41v, inkling2v };

    // How the scheduler feeds a prompt to prefill.  `chunk32` is the shared
    // chunker (kMaxT chunks, the batched mode-2 path); `whole_prompt` asks
    // prefill_text for the whole remaining prompt in one call, because the
    // model's forward has no generic mode-2 variant and chunks internally.
    enum class prefill_kind { chunk32, whole_prompt };

    // Who owns the routed experts.  `engine_cache` is the generic three-tier
    // moe_cache; `runtime_bank` is a forward-specific per-expert LRU bank;
    // `host_only` computes every routed pair on the host.
    enum class moe_owner { engine_cache, runtime_bank, host_only };

    const char * key = "";        // exact `general.architecture` value
    const char * name = "";       // human name, for the [model] banner
    const char * provenance = ""; // how these values were obtained

    fwd_kind fwd = fwd_kind::generic_plan;
    // Which vision tower this architecture's mmproj uses; `none` means the
    // architecture has no multimodal path at all.
    vision_kind vision = vision_kind::none;

    // Hyper-connections (qwen4exp): the residual is `streams` parallel copies of
    // the hidden state, mixed through a grouped RMSNorm and a `low_rank` gate.
    struct residual_t {
        bool hyper = false;
        int streams = 0;
        int low_rank = 0;
    } residual;

    // Per-layer extras: PLE (the n-gram-hash embedding table) and QSA (the
    // indexer plus its pooled top-k selector).
    struct extras_t {
        bool ple = false;
        bool qsa = false;
        int qsa_top_k = 0;   // keys the selector keeps per query
        int qsa_pool = 0;    // compress ratio (keys per pool), 0 = dense
        int idx_heads = 0;   // indexer query heads
        int idx_head_dim = 0;
    } extras;

    // Engine policy.  These are what the engine does unasked; an env var or a
    // CLI flag still overrides them for an A/B.
    struct policy_t {
        // Rows one decode forward may carry.  0 = the engine ceiling (kMaxB).
        // 0 = engine ceiling (concurrent rows enabled).  qwen4exp uses this
        // with min_decode_batch=3.
        int max_decode_rows = 0;
        // Minimum ready rows before the scheduler uses a multi-row decode
        // forward.  Below this, rows decode one at a time (single-row recorded
        // graph); 1 = always batch.  qwen4exp uses 3: a 2-row direct forward
        // measured 35.8 ms/step against 34.6 ms for two single-row graph steps
        // (generic multi-row kernels plus 2x expert sets break even), while
        // N=4/N=8 aggregate tok/s scale 1.54x/2.5x over the serialized baseline.
        int min_decode_batch = 1;
        prefill_kind prefill = prefill_kind::chunk32;
        // Cold prefill chunk stride in tokens for a model that chunks its own
        // prefill (0 = no fixed grid; the generic chunker picks by length).
        // Prefix-cache checkpoints capture and resume only on multiples of this
        // stride so the resumed suffix replays the same batch shapes (M).
        int prefill_chunk = 0;
        // Max attention K-splits the model-owned dense prefill path uses (0 =
        // the engine's n_splits).  qwen4exp's generic dense path is only the
        // <= idx_top_k region, where the split count is at most 4; its sparse
        // QSA path uses dec_splits and partials_dec instead.  The generic plan
        // allocated partials for all 16 splits (~258 MiB/card), which kept the
        // 1M context deployment ~400 MiB/card short of fitting the u4 bank.
        int prefill_attn_splits = 0;
        // Can the checkpoint/blob represent this model's per-slot state?
        bool prefix_cache = true;
        // Synthesise a layer map when none was given (a split GGUF cannot use
        // the single-blob upload, so its per-tensor upload needs the multi-
        // device path even on one GPU).
        bool auto_layer_map = false;
        // Keep the synthesised map on a single GPU even when several are
        // present.  Right-sized for a small model: layer-pipeline parallelism
        // adds a handoff between the halves without reducing a batch-1 decode,
        // and it keeps the vision tower and the text trunk on one card.
        bool auto_layer_map_one_gpu = false;
        // Fill each card's routed-expert bank when --moe-vram-mb is not given:
        // the engine's capacity clamp turns an effectively unbounded budget
        // into the largest bank that fits beside the KV pool, so residency
        // adapts to whatever GPUs are present instead of defaulting to none.
        // It is a *default* only - an explicit --moe-vram-mb always wins.
        bool auto_capacity = false;
        // The routed expert bank is larger than device capacity (its misses
        // cross PCIe), so the auto layer map may skew the per-device layer count
        // toward the measured H2D bandwidth: the slow card gets fewer layers and
        // therefore more expert slots per layer, letting the fast card carry
        // more of the host->device miss traffic.  Declared by the architecture
        // because it only has meaning for a runtime per-expert LRU bank; an
        // explicit --layer-map or `--no-expert-link-skew` wins.
        bool link_aware_bank = false;
        // Turn MTP on by default when the model bundles a NextN head and the
        // architecture's MTP path is a measured win.  Off unless a profile says
        // otherwise: MTP is a near-greedy stream change and a short-context
        // single-stream win, so a server or a long-context run must not get it
        // by default.  An explicit --mtp / PF_MTP always wins.
        bool auto_mtp = false;
        // Draft tokens per verify cycle for this architecture's MTP path (the
        // measured optimum).  A model whose speculative win differs overrides
        // it; explicit --mtp N / PF_MTP / PF_Q4_MTP_K always win.
        int mtp_k = 4;
        // Recommended two-GPU split for the synthesised map, per model size.
        // The tier is selected by n_embd exactly like kv_tiers (the largest tier
        // with min_embd <= n_embd wins), so one architecture can split its 35B
        // and its 104 GiB variant differently.  `first_gpu0_layers` = trunk
        // layers placed on gpu.0 (the rest go to gpu.1); 0 = an even split.  It
        // is only a *default* for the auto-synthesised map: an explicit
        // --layer-map always wins, and the engine clamps the value to [1, n-1].
        // The 35B front-loads 17 of 40 layers onto gpu.0 (measured; a naive
        // even 20/20 places the PLE layer and the cheap early trunk on the busy
        // second card), while the 104 GiB model keeps the even split.  This is
        // not a per-run fact: it is the architecture's recommended auto
        // placement by size, the same shape as kv_tiers.
        struct md_split_tier {
            int min_embd = 0;
            int first_gpu0_layers = 0;
        };
        md_split_tier md_split_tiers[3] = {};
        // Keep the attention K-split on a multi-device run.  The generic
        // multi-device path pins n_splits/dec_splits to 1; a model whose
        // forward derives its own split (qwen4exp) sets this.
        bool md_splits = false;
        // Default for the PLE engram row cache (`--engram-ram-mb`).  Only read
        // by a forward that has PLE; 0 = no cache.
        size_t engram_ram_mb_default = 0;
        // Keep the GGUF page cache across `page_out_host` (`PF_Q4_KEEPCACHE`).
        // A model whose startup copies tens of GiB into a pinned expert source
        // reads the file more than once and would otherwise pay the disk pass
        // on every start.  The PTEs are still dropped, so RSS is unchanged.
        bool keep_file_cache = false;
        // Repack the Q4_K routed gate/up planes into a fused u4 expert bank at
        // startup (a qwen4exp forward mechanism; the grouped u4 GEMM reads it
        // ~5x faster than the raw grouped dp4a at this density).  It is a
        // capability of the architecture's forward, not a global engine
        // default: `moe_u4_setup_all` is called from that forward only, and a
        // generic MoE keeps its own `PF_MOE_U4BANK` native bank.  An explicit
        // `PF_Q4_U4BANK=0/1` still overrides it for an A/B.
        bool u4_expert_bank = false;
        // The qwen4exp forward's own mechanisms, declared as capabilities of the
        // architecture rather than global env defaults (the env var still wins
        // for an A/B in each case).  A generic model leaves all of them false/0,
        // so a future generic read cannot silently inherit a qwen4exp default.
        bool decode_graph = false;             // PF_Q4_DEC_GRAPH: replay recorded decode graphs
        bool ple_device = false;               // PF_Q4_PLE_DEV: PLE gate/apply on the device
        bool full_residency_slotmap = false;   // PF_Q4_FULLRES: identity expert slot map at full residency
        bool bank_q5k = false;                 // PF_Q4_BANK_Q5K: bank Q5_K routed gate/up planes
        // PF_QSA_SEL_DEV_DEPTH: first decoder position that uses the device QSA
        // selector (0 = host everywhere).  The host selector is O(depth).
        int qsa_sel_dev_depth = 0;
        // The KV storage type this model's forward actually uses.  Empty means
        // the shared `--kv-type K:V` applies.  A model-owned forward that keeps
        // its own rings (Inkling-2's per-visit f16 rings, DeepSeek's K==V
        // latent) names its fixed type here, because the shared switch cannot
        // reach it.
        const char * kv_type = "";
        // Auto KV precision by context, per model size.  Tiers are selected by
        // the model's n_embd (the largest tier with min_embd <= n_embd wins),
        // so ONE architecture (qwen4exp = 35B n_embd 2048 and the 104 GiB model
        // n_embd 2560) can declare a different default: e.g. the 35B downscales
        // to i8 past 64k and i4 past 256k (1M cannot hold f16 KV on 2x16GB),
        // while the 104 GiB model keeps f16 (its i8 KV dequant decays).  When no
        // --kv-type / PF_KV_TYPE is given: keep the default (f16 for
        // prefer_f16_kv models) up to i8_above, i8 above, i4 above i4_above
        // (0 = disabled).  Explicit --kv-type always wins.
        struct kv_ctx_tier {
            int min_embd = 0;
            int i8_above = 0;
            int i4_above = 0;
        };
        kv_ctx_tier kv_tiers[3] = {};
        // Decode-mode LM head split across two GPUs: each card holds one row
        // range of the int8 head store and runs the row-independent GEMV (and
        // its partial argmax) concurrently, so the head's weight stream is
        // halved.  Bit-identical per row; requires a multi-GPU all-GPU split
        // and an untied head registered in the oneDNN int8 store.  Env
        // override: PF_Q4_HEAD_SPLIT=0/1.  A model-owned forward mechanism,
        // declared by the architecture like decode_graph.
        bool head_split = false;
    } policy;

    // The vendor's recommended sampling for this architecture, from its model
    // card / generation_config.json.  The engine applies the preset matching
    // the request's mode (thinking vs instruct) to every sampling field the
    // client did not set; an explicit request or CLI value always wins.  This
    // is model-card policy, not a per-card tuning value: the same numbers apply
    // on every GPU.
    //
    // `declared == false` keeps the engine's generic gen_params defaults, so a
    // profile that has no published recipe does not silently change sampling.
    struct sampling_t {
        struct preset_t {
            float temperature = 1.0f;
            float top_p = 0.95f;
            int top_k = 40; // 0 = no top-k cap
            float min_p = 0.0f;
            float presence_penalty = 0.0f;
            float frequency_penalty = 0.0f;
            float repeat_penalty = 1.0f;
        };
        bool declared = false;
        // `thinking` is the preset for a prompt that opens a reasoning block
        // (enable_thinking / the template's own default); `instruct` is the
        // non-thinking one.  A model with a single published recipe sets both
        // the same.
        preset_t thinking;
        preset_t instruct;
    } sampling;

    // Weight representation the file can actually use.  These are capabilities,
    // not preferences: a Q8_0/Q5_1/BF16 mix cannot enter the SIn packer or the
    // oneDNN grouped-scale converter at all.
    struct rep_t {
        bool sin_w8 = true;               // build SIn int8 copies (dp4a)
        bool dnnl_int8 = true;            // convertible to oneDNN int8 weights
        // The architecture owns a oneDNN int8 store for its own geometry (a
        // per-layer expert plane, a model-specific dense/expert split), so the
        // shared store does not apply but the int8 GEMM path does.  It is a
        // declaration, not a switch: the arch's own setup builds the store.
        bool arch_dnnl_int8 = false;
        bool raw_gemv_decode = false; // decode reads the raw GGUF blocks
        // Dequantize the decoder's linears to f32 and run the GEMMs on the
        // generic f32 kernel instead of the int8 oneDNN path.  A small
        // fine-tuned model can be sensitive to the int8 activation
        // quantization (Qwen2-VL/MinerU is), and f32 costs only ~15% of a
        // 1.2B decode's time.  Default off for every other architecture.
        bool f32_gemm = false;
        // The architecture's dense extras (visit_dense_wts) include BF16 (type
        // 30) projections that must take the oneDNN int8 store at prefill even
        // though the generic text path keeps type-30 tensors off it.  qwen4exp's
        // PLE key/value are BF16 and run once per prefill at M = chunk; off the
        // store they fall to the 32-token-block fp32 GEMV (16 weight passes at
        // M=512, ~150 ms of a 910 ms 512-token prefill).  Declared policy, not a
        // use-site flag; the arch's own visit_dense_wts decides which tensors.
        bool dense_bf16_int8 = false;
        bool split_per_tensor_upload = false; // needs the per-tensor upload path
    } rep;

    // Mechanisms this architecture can use.  A false value is a declared
    // capability, not a silent fallback: the engine prints `why` once when a
    // user asks for the mechanism.
    struct spec_t {
        bool mtp = true;
        // The architecture owns a NextN draft/verify path of its own (not the
        // generic qwen35 seg_plan MTP).  `mtp` above still gates the generic
        // path; this gates the model-owned one, and the runtime --mtp/spec flag
        // is still required.  qwen4exp is the precedent (dense-attention verify
        // with per-token recurrent rollback, CLI direct path only).
        bool mtp_owned = false;
        bool dflash = true;
        bool multimodal = true;
        // A multimodal prompt must go through the model's own forward chunker.
        // The generic mm driver feeds one kMaxT row per prefill_chunk, which is
        // exactly the path a model-owned forward (qwen4exp: hyper-connections,
        // PLE, QSA and the per-expert bank) bypasses; its whole-prompt
        // batching is where those live.  This is the declarative capability the
        // loader used to publish separately from the profile.
        bool mm_owned_prefill = false;
        const char * why = "";
    } spec;

    moe_owner moe = moe_owner::engine_cache;
};

// The name of a forward kind, for the PF_MODEL_INFO banner.  It lives here (not
// in the generic model.cpp) so the generic registry does not have to name an
// architecture to report it; the enum itself is the architecture vocabulary.
inline const char * fwd_kind_name(model_profile::fwd_kind k) {
    switch (k) {
    case model_profile::fwd_kind::hc_ple_qsa:
        return "hc_ple_qsa";
    case model_profile::fwd_kind::deepseek41:
        return "deepseek41";
    case model_profile::fwd_kind::inkling2:
        return "inkling2";
    default:
        return "generic_plan";
    }
}

// One profile per `general.architecture` value, owned by that architecture's
// `src/model/arch/<arch>/profile.cpp` and published through its `load.h` as
// `<arch>_profile()`.  The internal table in `src/model/arch/registry.cpp` points
// at those; a new architecture needs both a loader and a profile, and
// model::load refuses a row whose key does not match the loader.

} // namespace si
