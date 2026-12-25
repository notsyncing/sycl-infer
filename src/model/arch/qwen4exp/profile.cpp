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
// concurrent multi-row decode (max_decode_rows=0, min_decode_batch=3: on the
// 35B 2 rows break even with two one-row graph steps while N=4/8/16/32 scale
// aggregate tg 92/140/190/204 tok/s vs ~57 serialized with prefix cache on),
// whole-prompt server prefill (2.2x: 36.8-41.7 s vs 83.0-92.6 s on a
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
        "and AGENTS.md on 2x A770 (17500 MB bank, f16 KV): multi-row decode enabled with min batch 3 "
        "(35B 2 rows break even, N=4/8/16/32 PC-on aggregate tg 92/140/190/204 vs ~57 serialized tok/s), "
        "whole-prompt prefill 2.2x, prefix cache with PLE/QSA checkpoints, the qwen3vl mmproj "
        "(projection_dim 2560), 4096 MB engram default, oneDNN int8 dense store shared by prefill and decode.",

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
        .max_decode_rows = 0, // engine ceiling (kMaxB): concurrent multi-row decode enabled
        .min_decode_batch = 3, // 2 rows break even with the one-row graph; >=3 batches win
        .prefill = model_profile::prefill_kind::whole_prompt,
        // qwen4_prefill_common chunks internally at kMaxB*kMaxT (32*32).
        .prefill_chunk = 1024,
        .prefill_attn_splits = 2,
        .prefix_cache = true,
        .auto_layer_map = true,
        .auto_layer_map_one_gpu = false,
        // With no --moe-vram-mb, fill each card's expert bank to whatever fits
        // (the capacity clamp decides): the 104 GiB model then runs at the
        // measured ~13.2 GiB / 81 slots/layer instead of falling back to the
        // slow all-host expert path, and a fully-resident model still packs.
        .auto_capacity = true,
        // The 104 GiB routed bank cannot fit on the cards: measure each card's
        // pinned H2D bandwidth at startup and skew the auto layer split so the
        // slower link owns fewer layers (more expert slots per layer) and the
        // fast card takes more host miss traffic.  Explicit --layer-map and
        // --no-expert-link-skew still override.
        .link_aware_bank = true,
        .mtp_k = 4, // measured optimum (k=4 1.49x at 512 tokens; k=8 slower)
        // Recommended two-GPU auto split by model size (n_embd), same shape as
        // kv_tiers.  35B (n_embd 2048): 17 of 40 layers on gpu.0 = the measured
        // `0-16:gpu.0,17-39:gpu.1`; a naive even split places the PLE layer and
        // the cheap early trunk on the busy second card.  The 104 GiB model
        // (n_embd 2560) keeps the even split.  --layer-map still wins.
        .md_split_tiers = {{2560, 0}, {2048, 17}, {0, 0}},
        .md_splits = true,
        .engram_ram_mb_default = 4096,
        .keep_file_cache = true,
        // Q4_K gate/up repack (PF_Q4_U4BANK=0 reverts).  This declares the
        // CAPABILITY, not that every size fits: the fused u4 store is a device
        // allocation, so setup_moe_u4_bank() packs it only when the whole expert
        // set fits beside the KV pool on each card.  The 104 GiB model on
        // 2x16GB does not (it keeps the raw routed experts, printed at startup);
        // the 35B does.  A size tier here would be wrong - whether it fits is a
        // device fact (card count, free memory after KV), and the same 104 GiB
        // file packs on a box with more per-device memory.
        .u4_expert_bank = true,
        .decode_graph = true,           // recorded decode graph: host CPU 48->28 ms/step
        .ple_device = true,             // device PLE gate/apply (in place)
        .full_residency_slotmap = true, // full residency -> identity slot map, no per-chunk upload
        .bank_q5k = true,               // bank Q5_K gate/up; without it 8 layers run the host path
        // Device decode selector for every sparse decode position (pos+1 >
        // idx_top_k -> pos >= 2048).  The recorded sparse decode graph collapses
        // the host selector's ungraphed per-layer walks (~700 submissions/token
        // and an O(depth) host partial_sort per attention layer) into the same
        // three graph phases as dense decode; on a CPU-contended host the host
        // selector measured 27-28 ms/token vs 18.7-19.1 ms device+graph at 4290
        // tokens, and the device chain is within noise of host when idle.  The
        // threshold is the dense-equivalence boundary itself; PF_QSA_SEL_DEV=0
        // or PF_QSA_SEL_DEV_DEPTH=N keeps the host-selector fallback for A/B.
        .qsa_sel_dev_depth = 2048,
        // KV dtype by context, per model size (n_embd): the 104 GiB model
        // (n_embd 2560) keeps f16; the 35B (n_embd 2048) downscales to i8
        // past 64k and i4 past 256k.  Explicit --kv-type still wins.
        .kv_tiers = {{2560, 0, 0}, {2048, 65536, 262144}, {0, 65536, 262144}},
        // The 35B decode head (Q8_0, 248320 x 2048) is the single largest
        // per-token weight stream (~1.5 ms on one A770); splitting its rows
        // across the two GPUs when both are GPU partitions halves it with
        // bit-identical logits (row-independent int8 GEMV).  A one-GPU map or
        // non-qwen4exp model leaves the mechanism off.
        .head_split = true,
        // QSA only attends the selected pools, so per-token KV is only needed
        // for the dense-equivalent region below idx_top_k.  Beyond it the sparse
        // path reads one pooled K/V per idx_kpool tokens (see qsa.cpp).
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
        // The dense trunk is oneDNN-convertible (Q8_0/F32/BF16 -> int8), and
        // decode reads that conversion instead of a second raw device copy.
        // Keeping both cost ~2.4 GiB on 2x16GB and is what prevented the whole
        // 35B (except the engram table) plus KV from being resident.
        .dnnl_int8 = true,
        .raw_gemv_decode = false,
        .dense_bf16_int8 = true, // PLE BF16 projections -> int8 store at prefill (+21%)
        .split_per_tensor_upload = true,
    },

    .spec = {
        .mtp = false,
        .mtp_owned = true,
        .dflash = false,
        .multimodal = true,
        .mm_owned_prefill = true,
        .why =
            "The GENERIC MTP path is off (it needs the qwen35 trunk NextN block and a seg_plan; the "
            "model-owned HC/PLE/QSA forward has neither), and there is no DFlash drafter.  The "
            "architecture-owned NextN path (mtp_owned) is opt-in via --mtp on the CLI direct path: it "
            "runs the bundled blk.N block on the device (private KV ring), verifies k+1 positions with a "
            "batched forward and rolls the GDN/conv/PLE state back per token.  The verify needs dense "
            "attention, so an --mtp run disables pooled/indexer QSA and pays the full paged KV.  "
            "The scheduler batches decode rows (max_decode_rows = 0) once at least three are ready "
            "(min_decode_batch = 3): on the 35B two rows break even with two one-row graph steps "
            "(35.8 vs 34.6 ms/step) while N=4/8/16/32 PC-on aggregate tg scale to 92/140/190/204 tok/s "
            "against ~57 serialized; the direct M>1 forward uses nat_gemm for dense weights and device "
            "PLE projections.  The model-owned chunker carries the per-chunk M-RoPE/img_row a "
            "multimodal prompt needs.",
    },

    .moe = model_profile::moe_owner::runtime_bank,
};

} // namespace

const model_profile & qwen4exp_profile() { return kQwen4ExpProfile; }

} // namespace si
