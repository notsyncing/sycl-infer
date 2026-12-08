// Model profile: Inkling-2-Mini ("inkling2_loop").
//
// A 24-physical-layer, 128-expert MoE transformer whose middle 12 layers run
// three times.  The forward is model-owned: it walks 48 visits (each with its
// own KV and short-convolution state), mixes the outputs of earlier
// attention-residual blocks across the depth, and applies a learned relative
// position bias instead of RoPE.  None of that is expressible as the generic
// seg_plan, so the architecture owns the whole request path (the deepseek41
// pattern): its own KV rings, its own prefix-cache payload, and its own
// multimodal prompt handling.
//
// Provenance: metadata of Inkling-2-Mini-UD-Q4_K_M.gguf (24 layers, loop
// [6,18) x3, n_embd 2304, 24/8 heads x128, 128 experts top-8, ff 1152, vocab
// 201024/200058, SWA 1024, relative extent 1024 x 16, qk_clip 22.627,
// attn_res block 6, shortconv 4) plus the latest llama.cpp inkling2 reference
// implementation.  The two GPUs are split by physical layer (auto map 0-11 /
// 12-23); no weight is replicated because a visit's cache state lives with the
// physical layer that owns it.
#include "load.h"
#include "model_profile.h"

namespace si {
namespace arch {

namespace {

const model_profile kInkling2Profile = {
    .key = "inkling2_loop",
    .name = "Inkling-2-Mini (looped MoE, relative attention)",
    .provenance =
        "Reference GGUF metadata: 24 layers with loop [6,18) x3, n_embd 2304, 24 query / 8 KV heads "
        "x128, 128 experts top-8 (ff 1152), vocab 201024/200058, SWA 1024, relative bias extent "
        "1024 x 16, qk_clip 22.627, attention-residual block 6, shortconv 4; math cross-checked "
        "against the latest llama.cpp inkling2/dspark references.  Policy: one decode row "
        "(sequential loop state per sequence), whole-request model-owned forward, arch-owned "
        "prefix cache, physical-layer 2-GPU split with no weight replication, raw GGUF weights "
        "(NVFP4 experts and Q8_0/Q5_K dense tensors are not SIn/oneDNN-convertible without a "
        "scaled store).",

    .fwd = model_profile::fwd_kind::inkling2,
    .vision = model_profile::vision_kind::inkling2v,

    .residual = {},
    .extras = {},

    .policy = {
        .max_decode_rows = 4,
        .prefill = model_profile::prefill_kind::whole_prompt,
        .prefix_cache = true,
        .auto_layer_map = true,
        .auto_layer_map_one_gpu = false,
        .md_splits = true,
        .engram_ram_mb_default = 0,
        .keep_file_cache = true,
        // The forward keeps its own per-visit rings in f16, so the shared
        // --kv-type K:V cannot reach them.
        .kv_type = "f16 (own per-visit rings)",
    },

    // Inkling-2-Mini: the model card's generation_config.json ships only
    // temperature 1.0; Unsloth's run guide (and the ggml-org IQ4_NL file)
    // recommend temperature 1.0, top_p 1.0, top_k 0 (no cap), min_p 0.0, no
    // penalties.  The card names no separate thinking recipe, so both presets
    // are the same.
    .sampling = {
        .declared = true,
        .thinking = {.temperature = 1.0f, .top_p = 1.0f, .top_k = 0, .min_p = 0.0f,
                     .presence_penalty = 0.0f, .frequency_penalty = 0.0f, .repeat_penalty = 1.0f},
        .instruct = {.temperature = 1.0f, .top_p = 1.0f, .top_k = 0, .min_p = 0.0f,
                     .presence_penalty = 0.0f, .frequency_penalty = 0.0f, .repeat_penalty = 1.0f},
    },

    .rep = {
        .sin_w8 = false,
        .dnnl_int8 = false,
        // The forward registers its own oneDNN int8 dense store and uses the
        // XMX attention path above 256 keys.
        .arch_dnnl_int8 = true,
        .raw_gemv_decode = true,
        .split_per_tensor_upload = false,
    },

    .spec = {
        .mtp = false,
        .dflash = true,
        .multimodal = true,
        .mm_owned_prefill = true,
        .why =
            "the trunk file carries no NextN block, so MTP is off; speculation is the separate DSpark "
            "drafter GGUF (markov head + per-visit target taps), wired into the GPU forward and gated on "
            "that file being supplied.  It measures 1.22x decode at n_max 3 (179 -> 147 ms/token, AOT, "
            "2x A770) and its divergences from plain greedy are near ties whose continuations stay "
            "coherent and on-topic, so it is the supported speculative path for this architecture.  It "
            "runs on the model-owned request path (the CLI and the direct generate entry point); the "
            "scheduler's batched decode does not draft yet.  Prefix cache, multimodal (inkling2v) and the "
            "two-GPU pipeline are supported; a host-only (PF_INK_GPU=0) run has no tap capture and stays "
            "plain",
    },

    .moe = model_profile::moe_owner::engine_cache,
};

} // namespace

const model_profile & inkling2_profile() { return kInkling2Profile; }

} // namespace arch
} // namespace si
