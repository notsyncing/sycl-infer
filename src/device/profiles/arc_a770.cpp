// Device profile: Intel Arc A770 (DG2) -- the reference card for this engine.
//
// Two A770s, 16 GB each, in the 2-device split the reports measure
// (--layer-map 0-31:gpu.0,32-63:gpu.1).  Every number here was measured on one of
// them unless the field says otherwise; the citations are to the reports that
// carry the full tables.
//
// This file is the card's COMPLETE implementation: its values, its key, and the
// matcher that recognises it.  Nothing outside here knows what an A770 is.
#include "device/device_profile.h"

#include <string>

namespace si::dev {

static const profile arc_a770 = {
    .key = "arc_a770",
    .name = "Intel Arc A770 (DG2)",
    .provenance =
        "measured on 1-2x A770 16 GB (DG2, 512 EUs/card), 27B UD-Q4_K_M split "
        "0-31:gpu.0,32-63:gpu.1. Decode split curve and the 8-warps/EU cliff: "
        "attn+combine at 64k depth, nsp 64/128/144/160/168/176 -> "
        "3.05/2.18/1.75/1.70/1.74/2.68 ms. Prefill attention stage breakdown and "
        "the gather reduction: same shape, 37.8 ms/layer at 64k of which 18.1 was "
        "the single-work-group block-max. GEMV/GEMM/GDN tunings: per-shape "
        "measurements quoted next to each field.  The caps.* group records "
        "that the PLE device apply, descriptor ring, free-memory bank clamp "
        "and fused u4 gate/up bank are safe/usable here.",

    // reported by sycl, used as the fallback when the query is unavailable
    .hw = {
        .compute_units = 512,
        .max_work_group_size = 1024, // rmsnorm uses the whole group
        .local_mem_size = 65536,     // 64 KB SLM per work-group

        // Xe-HPG (DG2): HAS the XMX / DPAS unit.  QUERIED at run time from the
        // driver's advertised extensions (cl_intel_subgroup_matrix_multiply_
        // accumulate); this is only the fallback.  Measured: dpas<8,8,float>
        // and mixed s8 x u4 (IGC intel_sub_group_i8_i4_matrix_mad_k32) both JIT
        // here, and a register-resident already-packed-operand DPAS reaches
        // 14.5 T-MAC/s (dev/dpas_slm arm C).
        .has_dpas = 1,

        // Xe-HPG reports sub-group sizes {8, 16, 32}; measured (sycl-ls /
        // info::device::sub_group_sizes).  nat_gemm keeps SG=8 here so the
        // batched GEMM is byte-for-byte the kernel all the A770 numbers were
        // measured with.
        .sub_group8 = 1,
    },

    // MEASURED: 7.5 of the 8 warps/EU an Xe-HPG EU holds.  The cliff itself is
    // architectural (4 sub-schedulers x 2 warp slots).
    .occ = {.warps_per_eu_x2 = 15},

    // A deliberate reserve under the 64 KB hardware limit: the w4/k5/codebook
    // GEMVs' fits(rb) checks use it, and nat_gemm's M*KT*APAD tile is sized on it.
    .slm = {.budget_bytes = 48 * 1024},

    // the decode int8 GEMV splits K when the output is too small to fill the
    // machine; the row GEMM wants the same thing at a much wider threshold.
    .split = {
        .gemv_rows = 2048,
        .gemm_rows = 16384,
        .max = 8,
    },

    // MEASURED: 1024 threads over n_embd=5120 cut the serial load iterations from
    // 20 to 5 and the SLM reduction from 8 barriers to 2; 256 threads measured
    // 32 us/call = 4.1 ms of an 85 ms multi-device decode.
    // GDN cols 2: the float4 state slice costs 4x the registers, so it only wins
    // at one real row per pass (the n_real x {float4,scalar} ms table in gdn.cpp).
    .shape = {
        .gemv_rows_per_wg = 8,
        .rmsnorm_wg = 1024,
        .gdn_cols = 1,     // shared-SLM prefill: C=1 gives 4096 warps (full occupancy; measured core 108 vs 115 ms at C=2 on 992 tokens); the scalar/row fallback uses cols_min=8
        .gdn_warps_per_wg = 8,
        .gdn_vec_max_rows = 2,
        // MEASURED: 16 rows per work-group is the native-weight GEMV's default
        // (the two f16 planes fit the 48 KB reserve at 16; PF_W4_RB 8/32 was
        // swept as the A/B and both lose).
        .w4_rows_per_wg = 16,
        // MEASURED: 32-byte slots beat 48 (u4 M=8 0.360 -> 0.240 ms,
        // docs/design/03-kernels.md); 48 spills the accumulators at M>=8.  The
        // u4 M=12/13 override back to 48 is a shape rule, not a card value.
        .nat_gemm_apad = 32,
        // MEASURED (qwen4exp): a Q8_0 GEMV splits K only below 512 output rows
        // (the LM head's wide shape is faster unsplit) and an F32 GEMV below
        // 128 (ssm_alpha/beta's 48 rows is the shape it exists for).
        .q8_rows = 512,
        .f32_rows = 128,
        .i8q_fast_rb = 32,
        .i8q_w2_rb = 16,
        .i8q_w4_rb = 8,
        .i8q_dn_rb = 16,
        .i8q_w2_min_rows = 256,
        .i8q_w2_max_rows = 2048,
        .i8q_w4_min_rows = 16,
        .i8q_w4_max_rows = 256,
        .i8q_dn_max_rows = 4096,
        // HC combine+norm width: MEASURED on A770 (WG256/512/1024 ->
        // 20.65/13.02/9.77 us/call, 80 calls/token; full decode depth512/1024
        // 23.2->22.9 / 23.6->23.3 ms/token, hashes unchanged).  A770 is the
        // 1024-thread card; Iris Xe caps a work-group at 512; Arc 140V
        // inherits 1024 (its work-group cap allows it, unmeasured).
        .hc_combine_wg = 1024,
        // Round-12 cooperative HC sublayer grid: 32 one-1024-thread-WG work-
        // groups = one per Xe core (A770 has 32, 16 EUs each), all resident
        // across the device-scope grid barriers.  Measured on the A770
        // (bit-identical; neutral time, 240 -> ~86 HC launches/token).
        .hc_coop_wgs = 32,
        .embed_wgs = 128, // MEASURED on A770: 128 WGs x 256 thr (persistent embed grid)
        // Grouped-int8 warp-split row tiles per work-group: 1 = original
        // one-tile geometry.  A770 depth-512 A/B: tiles 2/4 neutral-to-slower
        // (22.8-23.1 vs 22.7 ms/token), so 1 ships; INHERITED elsewhere.
        .i8q_w2_tiles = 1,
        .i8q_w4_tiles = 1,
        .i8q_dn_tiles = 1,
        .vfy_shared_gu_nc = 8,
        .vfy_shared_dn_nc = 32,
    },

    // MEASURED: a single work-group over the whole key block cost 18.1 ms of the
    // 37.8 ms one attention layer takes at 64k depth; 64 gets it to 9.1 and
    // 256/512 are no better.
    // xmx on: oneDNN's int8 matmul beats the dp4a kernels by ~11x at M=512 here.
    .attn = {
        .xmx_gather_red = 64,
        .xmx_gather_red_max = 512,
        .vec = 1,
        .xmx = 1,
        .xmx_min_keys = 2048, // below this the classic kernel wins
        .split_keys = 512,
        .dec_group = 0,       // measured 5x slower than classic at 64k (report 4.1)
        .vit_tile = 70,       // ILP 48/32/1024 SG16 RQ2/RQP2, 2.10 vs 3.26 s
        .xmx_gather_q = 8,    // 0.902 -> 0.771 ms/call; 4.5x the one-row shape
        .dflash_slices = 8,   // measured: 1/8/32/64/128/256 -> 2.09/1.39/1.52/1.69/1.70/1.67 ms
        .kv_rot = 1,           // i4 K Hadamard rotation; measured, see AGENTS.md
        .dec_nsp_min = 16,
        .dec_nsp_depth_base = 16,
        // Round-11: div 50 picks nsp=48 at d512, 80 at d1024 and 96 at d2048
        // (classic decode attention total 66.09 -> 63.16 us/layer at d1024,
        // 49.95 unchanged at d512).
        .dec_nsp_depth_div = 50,
        .combine_loaders_max = 16,
        // MEASURED (QSA sparse decode, compact pool nsel~2051, 2x A770, probe
        // at 4/8/32/131k pools): nsp 96/128/160 -> 0.083/0.090/0.092 ms/layer
        // (f16) and 0.103/0.108/0.103 (i8); nsp 80/64 -> 0.086/0.094 (f16),
        // 0.108/0.126 (i8).  96 is the f16/i8 joint optimum.
        .qsa_dec_nsp = 96,
        // MEASURED (A770, with the 1024-thread single-WG radix and its early
        // exit): single/par at 4096 -> 0.043/0.138 ms, 32768 -> 0.113/0.135,
        // 131072 -> 0.372/0.167.  Single is faster through 32768 pools (128k
        // decode depth) and saves 17 launches/layer; 32768 is the measured
        // crossover for the decode depths this profile serves.
        .qsa_topk_single_max_pools = 32768,
        .qsa_i8_dp4a = 1,       // i8 QSA direct: dp4a query-quantized K dot, measured +11% 128k-class prefill
        .qsa_i4_dpas = 1,
        .qsa_i4_hpt = 2,
        .qsa_i4_v2 = 0,
        .qsa_score_p = 32,
    },

    // the native 4/5-bit stores save real decode bandwidth here (0.625/0.75 vs
    // 1.0/1.125 B/weight), which is why all of them are on.
    .wt = {
        .w4 = 1,
        .k5 = 1,
        .cb4 = 1,
        .dp4a = 1,
        .gemm_dnnl = 1,
        .dpas_in_gemm = 0, // measured 37x slower than dp4a in a real GEMM
        // MEASURED: the batched native GEMM is the shipped batched-decode / MTP
        // verify path here.  DG2's oneDNN 3.11 compiles no XMX GEMM kernel (the
        // library has no non-DUMMY dpas), so its grouped-scale int8 matmul is
        // the 11x-slower reference nat_gemm beats at M=512 and by ~1.4x at the
        // verify's M.  sub_group8 = 1 keeps the measured SG=8 instantiation.
        .nat_gemm = 1,
        .dense_native = 1,
    },

    // MEASURED (35B A3B / qwen4exp on 2x A770): cfg 43 is moe_grp_go's M=8
    // C=2 NSG=16 tile, the best of the register-budget sweep and the best for
    // both projections; the decode uses its own one/two-row tile (0 = auto).
    // flat is the prefill grid (one work-group per row tile) and is off on a
    // decode, where its host-side upper bound launches surplus work-groups.
    // The upload ring (32 slots, ~5 layers of misses) and pf_wmin (24) are the
    // measured qwen4exp defaults.
    .moe = {
        .cfg_gate = 43,
        .cfg_down = 43,
        .cfg_dec = 0,
        .cfg_dec_multi = 62, // measured on A770 (MTP verify: 40 pairs -> ~20 experts, 55.6% single-pair; case 62 HLOAD M=2 test_decode_vs_prefill/margin oracle)
        .flat = 1,
        .flat_dec = 0,
        .dp4a = 1,
        .dp4a_dec = 1,
        .upload_ring = 32,
        .pf_wmin = 24,
        .row_gemv = 0,
        .tiled = 1, // measured on A770: 35B prefill +21% @3.4k / +23% @16k, output byte-identical; PF_MOE_TILED=0 opts out
        .gu_tile = 0,
        .dn_tile = 128,
        .w4_qfuse = 0,
        .sb128 = 1,      // measured on A770: neutral on the banked config, +3% all-raw (23.15->22.48 ms/tok); test_decode_vs_prefill 8/8, test_moe_grp_sb128 the oracle
        .grp_bn = 64,    // measured on A770: u4 grouped gate/up BN=64 > BN=128 (1024-token prefill 857->878, 2048 848->864 tok/s), test_decode_vs_prefill 8/8
        .q5_dp4a = 1,      // measured: raw Q5_K gate/up and down DP4A tiled kernel beats fp32-SLM tiled (test_moe_tiled Q5_K oracle)
        .q5_dp4a_bm = 64,   // measured on A770: BM=64 beats BM=32 (Q5_K gate 73->59 ms, down13 99->84 ms per 1k chunk)
        .q5_dp4a_bn = 128,  // measured on A770: BN=128 beats 256 for Q5 gate/down and Q6 down (fewer columns/WG, more work-groups)
        .q6_dp4a = 1,      // measured on A770: Q6_K down DP4A tiled kernel replaces fp32-SLM tiled
        .u4_fuse = 1,      // measured on A770: fused gate+up u4/cb4 prefill (bit-identical, shared activation staging)
        // The XMX/DPAS routed-expert kernels are the Xe2 (Arc 140V) path; the
        // A770 runs the measured vector grouped/tiled path, so they stay off.
        .dpas_expert = 0,
        .dpas_ocl = 1,
        // The BN=512 wide tile is a Xe2 shape (and its 73.5 KB SLM image is
        // not in a 64 KB AOT image), so the A770 keeps BN=256.
        .tiled_wide = 0,
        .down_hoist = 1,
        .rt_rank = 1,
        .rt_rank_max_experts = 256,
        .rt_rank_max_k = 8,
        .rt_csrpar = 1,
        .rt_fast2 = 1,
        .down_tail = 1,
        // Measured: the fused u4 gate/up kernel's 64-row tile runs two warps
        // per channel block at 1024 threads (128 WGs x 32 warps) instead of
        // 512 (128 x 16); depth-512 graph decode 18.0/18.3 -> 17.6/17.9
        // ms/token, bit-identical stream hash (PF_Q4_GUQ_WG=512 restores the
        // half-occupancy form).
        .gu_siluq_wg = 1024,
        .guq5_hload = 1, // measured on A770 (MTP verify: 40 pairs -> ~20 experts, 55.6% single-pair; case 62 HLOAD M=2 test_decode_vs_prefill/margin oracle)
        .vfy_gu_ord = 1, // measured on A770 (pair-major CSR grid: probe 0.134 -> 0.117 ms/layer; bit-identical per pair)
    },

    // Capabilities/workarounds: all on/trusted on the measured reference card.
    // PLE device apply, the persistent descriptor ring (122.5 -> 120.9 ms/token)
    // and the free-memory bank clamp are safe here, and the fused u4 gate/up
    // bank is the shipped prefill path (PF_Q4_U4BANK=0 opts out for an A/B).
    .caps = {
        .ple_device = 1,
        .desc_ring = 1,
        .trust_free_mem = 1,
        .u4_bank = 1,
    },

    .decode = {
        .i8q_w2 = 1,
        .i8q_w4 = 1,
        .i8q_dn = 1,
        .mixer_gemv_fast = 1,
        .gn_gemv_fast = 1,
        .hcn_fast = 1,
        .argmax_unroll = 1,
        .argmax_unroll_n = 8,
        .gdn_conv_wg4 = 1,
        .gdn_shared_qk = 1,
        .gdn_pf_shared = 1,
        .attn_g8_pf = 0,
        .attn_combine_fast = 1,
        .qk_norm_split = 1,
        .attn_nsp_depth = 1,
        .verify_sg = 16,
        // Signed-dp4a + direct weight-scale reads inside the grouped-int8
        // warp-split GEMV paths (bit-identical; A770 depth-512 A/B 22.9 ->
        // 22.7-22.9 ms/token, hashes unchanged; inherited on the other cards).
        .i8q_fast = 1,
        .i8q_hcdn_vs = 1,
        .gdn_precomp = 1,
        .device_info = 1,
        .gdn_conv_gemv_fuse = 1,
        // HC combine+norm+quant -> prequantized HC down GEMV (bit-identical;
        // A770 probe down 26.3 -> 14.3 us/call, combine+down pair 26.5 -> 22.6
        // us/call, 80 calls/token; full decode -0.28 ms/token, hash unchanged).
        .hc_combine_quant = 1,
        .hcdn_meta = 1,
        .hcdn_dist = 1, // Distributed-finalize HC down (bit-identical; MEASURED on A770 35B:
        // 12.2 -> 10.9 us/call in the warm probe, depth512/1024 full decode A/B
        // in docs/PERFORMANCE.md §11).
        .gdn_single = 1,
        .hc_inj_f32 = 1,
        .embed_persist = 1, // persistent-grid embed (bit-identical; measured on A770)
        // Round-10: bit-identical decode specialisations measured on the A770
        // (GDN recurrence 23.4->18.8 us, conv beta/alpha 82.6->79.3, gated-norm
        // ssm_out 32.6->31.7, persistent fast GEMV attention qkv 68.1->64.0).
        .gdn_norm_spec = 1,
        .gdn_conv_beta_early = 1,
        .gn_gemv_spec = 1,
        .gemv_persist = 1,
        // Round-11 (A770, measured; not yet swept on Iris Xe / Arc 140V):
        // P = 32 one-wave persistent fast GEMV WGs (>=4096-row shapes) and
        // 64-WG persistent GDN conv GEMV.
        .gemv_persist_wgs = 32,
        .gdn_conv_persist_wgs = 128,
        // Round-12 cooperative HC sublayer (one 32x1024 persistent kernel per
        // HC sublayer, including combine+norm+quant).  Bit-identical to the
        // multi-launch stream, but the grid-barrier phases cost more than the
        // launch savings once the decode graph replays it: paired A/B measured
        // ~0.1 ms/token faster with `.hc_coop=0` at 512 (17.49 -> 17.40 ms) and
        // ~0.05 ms at 4k; `PF_Q4_HC_COOP=1` restores the cooperative kernel.
        .hc_coop = 0,
        .hc_coop_combine = 1,
        // Round-12 GDN decode mega-kernel (bit-exact 35B-geometry launch
        // fusion, 3 -> 1 with a resident 64 x 1024 grid barrier).  Measured
        // neutral/slightly slower than the 3-launch stream (barrier + C=2
        // recurrence cost vs overlapped launch; docs/PERFORMANCE.md §17), so
        // the default stays off; PF_Q4_GDN_MEGA=1 opts in and the grid default
        // remains the measured resident 64-WG shape.
        .gdn_mega = 0,
        .gdn_mega_wgs = 64,
        // Round-12: router logits + shared gate/up folded into one launch and
        // router selection + shared down into one launch (bit-identical; A770
        // depth-512/1024 decode A/B in docs/PERFORMANCE.md section 18).
        .router_fuse = 1,
        .ple_fuse = 1,
        .ple_gemv_wgs = 512,
        .vfy_hc_up = 1,
    },
};

static bool arc_a770_matches(const std::string & device_name) {
    // "Intel Arc A770 (DG2)" reports as-is on Level Zero.  Matching the family
    // name as well means a future A750/A580 lands here rather than falling
    // through -- which is deliberate, because it is the same DG2 part, and the
    // alternative is silently inheriting someone else's tuning.
    // The SKU-less Xe2 name ("Intel(R) Arc(TM) Graphics") must NOT land here:
    // it is a different microarchitecture with its own row (arc_140v) and a
    // quarter of the bandwidth, so inheriting these values would be silently
    // wrong rather than merely conservative.
    if (device_name.find("Arc(TM) Graphics") != std::string::npos ||
        device_name.find("Arc(R) Graphics") != std::string::npos ||
        device_name.find("Arc Graphics") != std::string::npos) {
        return false;
    }
    return device_name.find("Arc") != std::string::npos ||
           device_name.find("A770") != std::string::npos;
}

// extern: the registry in device_registry.cpp names this symbol
extern const device_entry arc_a770_device = {
    .key = "arc_a770",
    .prof = &arc_a770,
    .matches = arc_a770_matches,
};

} // namespace si::dev