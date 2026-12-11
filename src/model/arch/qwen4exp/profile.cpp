// Model profile: Qwen3.8-Flash-Next ("qwen4exp").
//
// The hybrid GDN/full-attention trunk plus hyper-connections, PLE and QSA, and a
// per-expert LRU bank.  Its own forward walk (arch/qwen4exp/forward.cpp) means the
// generic seg_plan/record_forward mechanisms cannot represent it, so the
// prefix cache and multimodal paths have their own hooks inside that walk:
//   * the checkpoint blob carries the GDN/conv state (the generic pool) plus
//     the PLE rolling history and the QSA indexer pool/ring (host state), and
//     the QSA host mirror is rebuilt from the restored KV blocks;
//   * the vision tower is the same qwen3vl mmproj the 27B uses
//     (`clip.projector_type = qwen3vl_merger`), and the model-owned chunker
//     (`spec.mm_owned_prefill`) slices M-RoPE and img_row per chunk.
//
// Provenance: the geometry is the reference GGUF's metadata
// (Qwen3.8-Flash-Next-UD-Q4_K_XL, 4 shards): hyper_connection.count=4 and
// low_rank=320 (a PER-FILE fact - Qwen4-35B-A3B uses 256; the profile leaves
// low_rank 0 = wildcard and the loader fills it from the file); attention.indexer.head_count=4,
// key_length=128, top_k=2048 and
// compress_ratios=4 (docs/design/18-qwen4exp.md's QSA table).  The policy and the
// weight representation are the measured values in that document and AGENTS.md:
// 1 decode row (2 rows = 0.85x, 208.1 vs 176.5 ms/step on 2x A770 at the 17500 MB
// bank), whole-prompt server prefill (2.2x: 36.8-41.7 s vs 83.0-92.6 s on a
// 2412-token prompt), the qwen3vl vision tower (`clip.projector_type =
// qwen3vl_merger`, projection_dim 2560 = text n_embd), the prefix cache with
// PLE/QSA state in the checkpoint, the engram cache's 4096 MB default, and the
// raw-GGUF decode because Q8_0/Q5_1/BF16 do not convert to SIn or oneDNN int8.
//
// NOT here: any per-layer expert plane size, the bank budget, the KV type or a
// specific run's --layer-map.  Those are properties of a specific file/run (the
// file mixes Q4_K, Q5_K, Q5_1 and Q8_0 down projections, so even the strides are
// per layer).  The *recommended auto* split, per model size, does live here
// (`policy.md_split_tiers`, keyed by n_embd): it is what the engine uses when no
// --layer-map was given, not a per-run placement.
#include "load.h"
#include "model_profile.h"

namespace si {

namespace {

const model_profile kQwen4ExpProfile = {
    .key = "qwen4exp",
    .name = "Qwen3.8-Flash-Next (HC + PLE + QSA)",
    .provenance =
        "Reference GGUF metadata: hyper_connection 4 streams (low_rank is a per-file fact: 320 for the "
        "104 GiB Qwen3.8-Flash-Next, 256 for Qwen4-35B-A3B), indexer 4 heads x 128, "
        "top_k 2048 over pools of 4. Policy and weight values measured in docs/design/18-qwen4exp.md "
        "and AGENTS.md on 2x A770 (17500 MB bank, f16 KV): one decode row 0.85x for two, whole-prompt "
        "prefill 2.2x, prefix cache with PLE/QSA checkpoints, the qwen3vl mmproj (projection_dim 2560), "
        "4096 MB engram default, raw GGUF decode (Q8_0/Q5_1/BF16 are not SIn/oneDNN-convertible).",

    .fwd = model_profile::fwd_kind::hc_ple_qsa,
    .vision = model_profile::vision_kind::qwen3vl,

    .residual = {.hyper = true, .streams = 4, .low_rank = 0},
    .extras = {
        .ple = true,
        .qsa = true,
        .qsa_top_k = 2048,
        .qsa_pool = 4,
        .idx_heads = 4,
        .idx_head_dim = 128,
    },

    .policy = {
        .max_decode_rows = 1,
        .prefill = model_profile::prefill_kind::whole_prompt,
        .prefix_cache = true,
        .auto_layer_map = true,
        .auto_layer_map_one_gpu = false,
        // Recommended two-GPU auto split by model size (n_embd), same shape as
        // kv_tiers.  35B (n_embd 2048): 17 of 40 layers on gpu.0 = the measured
        // `0-16:gpu.0,17-39:gpu.1`; a naive even split places the PLE layer and
        // the cheap early trunk on the busy second card.  The 104 GiB model
        // (n_embd 2560) keeps the even split.  --layer-map still wins.
        .md_split_tiers = {{2560, 0}, {2048, 17}, {0, 0}},
        .md_splits = true,
        .engram_ram_mb_default = 4096,
        .keep_file_cache = true,
        .u4_expert_bank = true, // Q4_K gate/up repack; PF_Q4_U4BANK=0 reverts
        .decode_graph = true,           // recorded decode graph: host CPU 48->28 ms/step
        .ple_device = true,             // device PLE gate/apply (in place)
        .full_residency_slotmap = true, // full residency -> identity slot map, no per-chunk upload
        .bank_q5k = true,               // bank Q5_K gate/up; without it 8 layers run the host path
        .qsa_pool = true,               // pooled main K/V past idx_top_k (1M fits)
        .qsa_sel_dev_depth = 16384,     // host selector below 16k, device at/above (O(depth) host scan)
        // KV dtype by context, per model size (n_embd): the 104 GiB model
        // (n_embd 2560) keeps f16; the 35B (n_embd 2048) downscales to i8
        // past 64k and i4 past 256k.  Explicit --kv-type still wins.
        .kv_tiers = {{2560, 0, 0}, {2048, 65536, 262144}, {0, 65536, 262144}},
        // QSA only attends the selected pools, so per-token KV is only needed
        // for the dense-equivalent region below idx_top_k.  Beyond it the sparse
        // path reads one pooled K/V per idx_kpool tokens (see qsa.cpp).
        .kv_dense_tokens = 2048,
    },

    // Qwen3.8-Flash-Next model card (huggingface.co/Qwen/Qwen3.8-Flash-Next,
    // "Best Practices", read 2026-12-08):
    //   thinking: temperature 1.0, top_p 0.95, top_k 20, min_p 0,
    //             presence_penalty 0.0, repetition_penalty 1.0
    //   instruct: temperature 0.7, top_p 0.80, top_k 20, min_p 0,
    //             presence_penalty 1.5, repetition_penalty 1.0
    // The thinking preset drops presence_penalty to 0 (unlike the Qwen3.5/
    // 3.6 cards); the checkpoint's generation_config.json ships exactly
    // temperature 1.0 / top_k 20 / top_p 0.95.
    .sampling = {
        .declared = true,
        .thinking = {.temperature = 1.0f, .top_p = 0.95f, .top_k = 20, .min_p = 0.0f,
                     .presence_penalty = 0.0f, .frequency_penalty = 0.0f, .repeat_penalty = 1.0f},
        .instruct = {.temperature = 0.7f, .top_p = 0.8f, .top_k = 20, .min_p = 0.0f,
                     .presence_penalty = 1.5f, .frequency_penalty = 0.0f, .repeat_penalty = 1.0f},
    },

    .rep = {
        .sin_w8 = false,
        .dnnl_int8 = false,
        .raw_gemv_decode = true,
        .dense_bf16_int8 = true, // PLE BF16 projections -> int8 store at prefill (+21%)
        .split_per_tensor_upload = true,
    },

    .spec = {
        .mtp = false,
        .dflash = false,
        .multimodal = true,
        .mm_owned_prefill = true,
        .why =
            "MTP and DFlash are off.  The NextN head ships as a SEPARATE GGUF "
            "(mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf, 32 tensors, block_count 49, "
            "nextn_shared_target_tensors) and the engine's MTP head comes from the TRUNK file's "
            "blk.N.nextn.* tensors - only the qwen35 loader binds those (m.has_mtp) - so there is no "
            "loader that can take the NextN head from a second file, and the model-owned HC/PLE/QSA "
            "forward has no draft/verify hooks for the generic mtp_verify either.  The measured cost "
            "is a no-go in any case: the qwen4exp verify costs 257/416/497 ms at n=1/3/5 against kill "
            "lines of 190/230 ms.  One decode row only: two rows select about twice the distinct "
            "experts, the routed weight read doubles and batching measured 0.85x (208.1 vs 176.5 "
            "ms/step on 2x A770 at the 17500 MB bank).  The model-owned chunker carries the per-chunk "
            "M-RoPE/img_row a multimodal prompt needs.",
    },

    .moe = model_profile::moe_owner::runtime_bank,
};

} // namespace

const model_profile & qwen4exp_profile() { return kQwen4ExpProfile; }

} // namespace si
