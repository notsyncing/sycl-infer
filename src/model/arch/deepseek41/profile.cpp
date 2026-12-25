// Model profile: DeepSeek-V4.1-Flash ("deepseek41").
//
// A 40-layer, all-MoE decoder with a very different forward from every other
// architecture here:
//   * MLA attention: q is a 1280-wide low-rank projection expanded to 64 heads
//     of 512, and the single KV head is a 512-wide latent used as both K and V
//     (K-only cache; the output is de-roped and projected through 8 groups of
//     `wo_a` then `wo_b`).
//   * Compressed sparse attention: each layer keeps a 128-token sliding window
//     and reads a *group-shared* compressed KV cache.  Layers 2/8/14/20 own the
//     caches (ratio 2/2/2/1); later layers read the owner's rows.  A per-layer
//     DSA indexer selects the top 512 compressed rows, with a two-level
//     candidate stage at layer 20.
//   * 4-stream hyper-connections (Sinkhorn mixing) with a lagged pre-mix, and
//     Engram on layers 1 and 14 (an n-gram-hash gather from the 126 GiB Q5_K table).
//   * 384 routed experts (top-6, sqrt-softplus gating) plus an ungated shared
//     expert, both with a one-sided SwiGLU clamp of 10.
//
// The forward is model-owned (arch/deepseek41/forward_host.cpp): the generic seg_plan cannot
// express the cross-layer compressed caches, the indexer or the lagged mHC.
//
// Provenance: geometry is the reference GGUF's metadata
// (DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL, 7 shards + 7.4 GiB DSpark sidecar;
// the earlier 1017-GSQ-RCO-IQ2_XS reference had the same core geometry):
// 64 heads / 1 KV head, key_value_length 512, rope.dimension_count 64,
// q_lora_rank 1280, output_group_count 8 / output_lora_rank 1024,
// compress_ratios [0,0,2x18,1x20], kv_source_layers [2,8,14,20],
// indexer.source_layers [2,8,14,20,24,28,32,36], indexer 32x128 top_k 512,
// candidate_source_layer 20 / 2048 blocks x 8, hyper_connection 4 streams /
// 24 mix outputs / sinkhorn 20 / eps 1e-6, expert_count 384 / used 6 /
// shared 1, expert_feed_forward_length 2304, expert_weights_scale 1.5,
// expert_gating_func 4 (sqrt-softplus), swiglu clamp 10, ple.layers [1,14],
// ngram 4 / heads_per_ngram 8 / 256-wide rows, engram.pad_token_id 2.  The
// reference math is DeepSeek's inference/model.py as ported by Strata's
// tools/dsv41/ref.py; llama.cpp's `deepseek41` implementation agrees apart from
// the KV activation rounding (FP8/FP4 there, f16 here).  The 1214 release uses
// MXFP4 for seven routed-down expert planes, Q5_K for the 126 GiB Engram table,
// and ships a DSpark sidecar; the loader accepts MXFP4 (type 39) and the Engram
// table is read through its own host cache.  Prefill follows llama.cpp's
// encoder/decoder split (layers 0..20 full prompt, 21..39 trailing window).
//
// NOT here: any VRAM budget, the expert bank size, the KV type or the layer
// map.  Those are properties of a run, not of the architecture.
#include "load.h"
#include "model_profile.h"

namespace si {

namespace {

const model_profile kDeepseek41Profile = {
    .key = "deepseek41",
    .name = "DeepSeek-V4.1-Flash (MLA + DSA + mHC + Engram)",
    .provenance =
        "Reference GGUF metadata (DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL; `UD-IQ2_K_XL` is an IQ2/IQ3 + MXFP4 mix, not Q2_K): 64 heads / 1 KV head, "
        "kv 512, rope 64 of 512 (offset 448), q_lora 1280, out 8x1024, compress [0,0,2x18,1x20], "
        "kv sources [2,8,14,20], index sources [2,8,14,20,24,28,32,36], indexer 32x128 top_k 512, "
        "candidate layer 20 / 2048 blocks x 8, hyper-connection 4 streams / 24 / 20 iters / 1e-6, "
        "384 experts top-6 + 1 shared, ffn 2304, scale 1.5, sqrt-softplus gating, swiglu clamp 10, "
        "Engram layers [1,14] (ngram 4, 8 heads per ngram, 256-wide). Reference math: DeepSeek "
        "inference/model.py via Strata tools/dsv41/ref.py; llama.cpp src/models/deepseek41.cpp. "
        "Prefill schedule: encoder layers 0..20 full prompt, decoder 21..39 trailing 128-token window. "
        "No throughput measurement yet on this platform.",

    .fwd = model_profile::fwd_kind::deepseek41,
    .vision = model_profile::vision_kind::deepseek41v,

    // mHC: 4 streams and 24 mix outputs ((2+4)*4); `low_rank` is that width.
    .residual = {.hyper = true, .streams = 4, .low_rank = 24},
    .extras = {
        .ple = true,
        .qsa = true, // DSA: the lightning indexer + compressed-row top-k
        .qsa_top_k = 512,
        .qsa_pool = 2,
        .idx_heads = 32,
        .idx_head_dim = 128,
    },

    .policy = {
        // The compressed caches are per-sequence streams and the 1214 trunk is
        // 199.4 GB (185.7 GiB) against 2x16 GiB VRAM, so one sequence is the
        // honest unit until a multi-stream cache exists.
        .max_decode_rows = 1,
        .prefill = model_profile::prefill_kind::whole_prompt,
        .prefix_cache = true,
        .auto_layer_map = true,
        .auto_layer_map_one_gpu = false,
        .md_splits = true,
        // The 1214 Engram table is 126 GiB (768M Q5_K rows of 256 values); the
        // cache clamps itself to a fraction of physical RAM on small hosts and
        // PF_DS41_ENGRAM_MB / --engram-ram-mb overrides it per run.
        .engram_ram_mb_default = 32768,
        .keep_file_cache = true,
        // The forward keeps its own compressed caches in packed E2M1 + bf16
        // block scales with K == V (the MLA latent), so the shared --kv-type
        // K:V cannot reach them; the name is declared here.
        .kv_type = "fp4 compressed cache (E2M1 + bf16 block scales; K==V latent)",
    },

    // DeepSeek-V4.1-Flash model card (huggingface.co/deepseek-ai/
    // DeepSeek-V4.1-Flash, "Minimal Inference", read 2026-12-08): recommended
    // sampling is temperature 1.0, top_p 0.95 or 1.0.  The card names no top_k
    // (the API ignores it), no min_p and no penalty (the API deprecates
    // presence/frequency), so those stay at their neutral values and top_k 0
    // means "no cap".  One recipe covers thinking and non-thinking: the API
    // ignores temperature in thinking mode, but 1.0 is the documented value.
    .sampling = {
        .declared = true,
        .thinking = {.temperature = 1.0f, .top_p = 0.95f, .top_k = 0, .min_p = 0.0f,
                     .presence_penalty = 0.0f, .frequency_penalty = 0.0f, .repeat_penalty = 1.0f},
        .instruct = {.temperature = 1.0f, .top_p = 0.95f, .top_k = 0, .min_p = 0.0f,
                     .presence_penalty = 0.0f, .frequency_penalty = 0.0f, .repeat_penalty = 1.0f},
    },

    .rep = {
        // IQ2/IQ3/MXFP4 (routed experts) and Q5_K (Engram) are not SIn- or
        // oneDNN-int8-convertible; the dense half is Q8_0/Q6_K/F32/BF16.
        .sin_w8 = false,
        .dnnl_int8 = false,
        // The dense half still runs on oneDNN int8 GEMVs, through the arch's
        // own store (the per-layer expert planes have no shared geometry).
        .arch_dnnl_int8 = true,
        .raw_gemv_decode = true,
        .split_per_tensor_upload = true, // 6-shard split GGUF
    },

    .spec = {
        .mtp = false,
        .dflash = true,
        .multimodal = true,
        .mm_owned_prefill = false,
        .why =
            "The 1214 package's DSpark sidecar is a separate 7.4 GiB Q8_0/MXFP4 3-layer 128-expert "
            "DSpark draft model, wired opt-in via --spec-type dspark / --spec-draft-model.  "
            "Measured on 2x16 GiB at --moe-vram-mb 16000 with prefix cache on: keeping the 6.7 GiB "
            "of MXFP4 experts on host cores (default) reserves 330/358 MiB of GPU memory and keeps "
            "bank R=30, while uploading them reserves 2626/4949 MiB and requires a smaller bank.  "
            "The model-owned forward taps layers 37..39, runs the 3-layer DSpark block and verifies it "
            "with a batched target forward and state rollback.  The fox continuation accepted 3.43/4 "
            "drafts (85.7%) at 4.83 tok/s vs 5.33 tok/s plain "
            "(nmax=4; 4.14/5 at 3.85 tok/s with nmax=5), and prose accepted 0.78/4 (0.78 tok/s vs "
            "3.77 plain): the target verify's extra rows and expert-bank misses make it opt-in, "
            "not a default win on this bank-limited box.  MTP stays declared off (the 1214 trunk "
            "has no NextN block).  "
            "forward owns the request path: the compressed caches are per-sequence streams and the "
            "trunk is 185.7 GiB against 2x16 GiB of VRAM, so one sequence is the honest unit until a "
            "multi-stream cache exists - which is also why there is one decode row and no concurrent "
            "requests.  Logprobs are not offered on this path: the model-owned forward samples "
            "without the logprob out-parameter.  Multimodal is the deepseek41v mmproj (32-block "
            "vision tower, 3x3 merge projector, img_start/img_end/newline sentinels).  Both forwards "
            "keep a prompt snapshot: the HOST path uses the disk/RAM prefix cache, and the GPU state "
            "keeps an exact/prefix snapshot in host RAM (PF_DS41_PC_MB, 512 MiB default) and reports "
            "cached_tokens for a matching prefix.",
    },

    .moe = model_profile::moe_owner::runtime_bank,
};

} // namespace

const model_profile & deepseek41_profile() { return kDeepseek41Profile; }

} // namespace si
