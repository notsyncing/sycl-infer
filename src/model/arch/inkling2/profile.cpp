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
    },

    .rep = {
        .sin_w8 = false,
        .dnnl_int8 = false,
        .raw_gemv_decode = true,
        .split_per_tensor_upload = false,
    },

    .spec = {
        .mtp = false,
        .dflash = true,
        .multimodal = true,
        .mm_owned_prefill = true,
        .why =
            "the trunk file carries no NextN block; speculation is the separate DSpark DFLASH GGUF "
            "(markov head + per-visit target taps), wired into the GPU forward and gated on that "
            "file being supplied.  It runs end to end but is not yet a speedup (low acceptance, "
            "see docs/PERFORMANCE.md 11.5), so it is opt-in and plain decode is the default.  "
            "Prefix cache, multimodal (inkling2v) and the two-GPU pipeline are supported; a "
            "host-only (PF_INK_GPU=0) run has no tap capture and stays plain",
    },

    .moe = model_profile::moe_owner::engine_cache,
};

} // namespace

const model_profile & inkling2_profile() { return kInkling2Profile; }

} // namespace arch
} // namespace si
