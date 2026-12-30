// Device profile: Intel Iris Xe Graphics (Xe-LP, integrated).
//
// This is the part the engine was originally written on (see src/common/w8.h:
// "On this GPU (Iris Xe-LP) that path is limited by instructions and load
// sectors, while hardware DP4A gives 4x the raw throughput"), and it is the
// *other* half of the SIn int8 design.  The A770 is the newer profile and carries
// far more measurement behind it, so most fields here are INHERITED and say so.
//
// Being explicit about which numbers are unmeasured matters: the integrated part
// shares system memory with the CPU, so every bandwidth-sensitive constant here is
// suspect until it is re-measured on an idle machine.
//
// This file is the card's COMPLETE implementation: its values, its key, and the
// matcher that recognises it.  Nothing outside here knows what an Iris Xe is.
#include "device/device_profile.h"

#include <string>

namespace si::dev {

static const profile iris_xe = {
    .key = "iris_xe",
    .name = "Intel Iris Xe (Xe-LP)",
    .provenance =
        "Hardware facts are reported by SYCL on this machine (96 EUs, 64 KB SLM, "
        "512-thread max work-group).  THE REST IS INHERITED from the A770, not "
        "re-measured: both parts are Xe-LP so the 8-warp/EU sub-group lattice is the "
        "same, but the optimum was not re-swept.  The reason: this GPU shares system "
        "memory with the host, and dev/bench_attn27 --dec-only on an otherwise loaded "
        "machine returned 2.1-4.4 ms for one configuration across three repeats, i.e. "
        "the noise exceeded the effect.  Re-run the sweeps on an idle box before "
        "trusting these for bandwidth-sensitive work.  THE moe.* GROUP AND THE "
        "shape.w4_rows_per_wg / q8_rows / f32_rows FIELDS ARE ALSO INHERITED AND "
        "UNMEASURED HERE; the expert tile and the K-split thresholds were picked on a "
        "512-EU card.  The caps.* workarounds are INHERITED from arc_a770; "
        "moe.dpas_expert is 0 because Xe-LP has no DPAS unit, and moe.tiled_wide "
        "is 0 because the wide tile is a Xe2 shape.",

    // measured (sycl): 96 EUs is 1/5.3 of an A770, and the max work-group is HALF
    // it -- 512, not 1024, which is load-bearing (see shape.rmsnorm_wg).
    .hw = {
        .compute_units = 96,
        .max_work_group_size = 512,
        .local_mem_size = 65536,

        // Xe-LP: NO DPAS.  QUERIED at run time; this is only the fallback.
        // MEASURED, not assumed - the driver does not advertise
        // cl_intel_subgroup_matrix_multiply_accumulate, and IGC refuses
        // llvm.genx.dpas2.v64f32 AND .v64i32 with "Intrinsic is not supported by
        // the <XeLP> platform".  A DPAS kernel here therefore fails to BUILD, and
        // this is the card the reference model runs on, so anything XMX has to be
        // gated on si::dev::has_dpas_for_queue().
        .has_dpas = 0,

        // Xe-LP reports {8, 16, 32}; nat_gemm keeps the measured SG=8 form.
        .sub_group8 = 1,
    },

    // INHERITED: same Xe-LP lattice, so 7.5 is the expected shape.  With 96 EUs
    // this gives dec_splits = 7.5*96/n_head against the A770's 480, which is the
    // point of deriving it from the EU count.
    .occ = {.warps_per_eu_x2 = 15},

    // INHERITED: the SLM size matches the A770 exactly, so the reserve transfers.
    // This one is a hardware fact rather than a tuning.
    .slm = {.budget_bytes = 48 * 1024},

    // INHERITED, and the most suspect group here: these size the machine to fill,
    // so they should scale with 96 EUs rather than 512.  Left at the A770 values
    // pending a sweep -- a deliberate "not yet measured", not a claim that they are
    // right.
    .split = {
        .gemv_rows = 2048,
        .gemm_rows = 16384,
        .max = 8,
    },

    // rmsnorm_wg 512 is MEASURED and load-bearing: it is the widest group this
    // part accepts, so the A770's 1024-thread kernel does not launch here at all.
    // The rest is INHERITED -- the GDN float4/scalar crossover is a register-file
    // measurement and the register file is the same Xe-LP one, so it plausibly
    // transfers, but the surrounding ms table was measured on the A770.
    .shape = {
        .gemv_rows_per_wg = 8,
        .rmsnorm_wg = 512,
        .gdn_cols = 2,
        .gdn_warps_per_wg = 8,
        .gdn_vec_max_rows = 2,
        // INHERITED, not re-measured: the SLM budget is the same so the same
        // tile *fits*, and 16 is the conservative value (8/32 both measured
        // worse on the A770, but this part's read bandwidth is the unknown).
        .w4_rows_per_wg = 16,
        // INHERITED, not re-measured on this part: same Xe-LP lattice and SLM
        // budget, so the A770's 32-byte slot is copied rather than invented.
        // The u4 M=12/13 override back to 48 stays in the kernel.
        .nat_gemm_apad = 32,
        // INHERITED: both thresholds scale with the row count needed to fill
        // the machine, i.e. with the EU count, so these are suspect on a part
        // with 96 EUs.  No sweep has been run here.
        .q8_rows = 512,
        .f32_rows = 128,
        // INHERITED from the A770's 512-thread fallback; unmeasured here.
        .i8q_fast_rb = 16,
        .i8q_w2_rb = 8,
        .i8q_w4_rb = 0, // needs a 1024-thread work-group; disabled here
        .i8q_dn_rb = 16,
        .i8q_w2_min_rows = 256,
        .i8q_w2_max_rows = 2048,
        .i8q_w4_min_rows = 16,
        .i8q_w4_max_rows = 256,
        .i8q_dn_max_rows = 4096,
        // HC combine+norm width: the widest this 512-thread part accepts
        // (MEASURED hardware cap; the A770's 1024-thread width does not launch
        // here, so the launcher also clamps to wg_clamped_for_queue).
        .hc_combine_wg = 512,
        .hc_coop_wgs = 0,
        .embed_wgs = 128, // INHERITED from A770 (unmeasured on this card)
        // Grouped-int8 warp-split row tiles per work-group: 1 = original
        // one-tile geometry.  A770 depth-512 A/B: tiles 2/4 neutral-to-slower
        // (22.8-23.1 vs 22.7 ms/token), so 1 ships; INHERITED elsewhere.
        .i8q_w2_tiles = 1,
        .i8q_w4_tiles = 1,
        .i8q_dn_tiles = 1,
        .vfy_shared_gu_nc = 0,
        .vfy_shared_dn_nc = 0,
    },

    // gather_red INHERITED: a one-work-group version would be worse still at 96
    // EUs, so keeping 64 is the conservative direction.
    // xmx is INHERITED but UNTESTED: this is the part where DP4A was worth 4x over
    // the scalar path, so whether oneDNN's int8 matmul pays off is unknown -- do
    // not read "on" as "measured good".
    // dec_group is MEASURED here, for the OPPOSITE reason to the A770: the grouped
    // kernel has n_head_kv rather than n_head workgroups, and the classic kernel
    // is measurably faster on this part because it has 4x the warps.  Same value,
    // opposite evidence -- the case the split exists for.
    .attn = {
        .xmx_gather_red = 64,
        .xmx_gather_red_max = 512,
        .vec = 1,
        .xmx = 1,
        .xmx_min_keys = 2048,
        .split_keys = 512,
        .dec_group = 0,
        // 70 is 1024 threads and this part caps a work-group at 512, so the
        // launcher's fallback would pick 0 anyway; state it (INHERITED).
        .vit_tile = 0,
        .xmx_gather_q = 8,   // INHERITED (unmeasured here)
        .dflash_slices = 8,  // INHERITED (unmeasured here)
        .kv_rot = 1,         // INHERITED (unmeasured here)
        // INHERITED from the A770, unmeasured here.
        .dec_nsp_min = 16,
        .dec_nsp_depth_base = 16,
        .dec_nsp_depth_div = 64,
        .combine_loaders_max = 16,
        // INHERITED left at the legacy values: the A770 QSA nsp sweep was not
        // re-run on this 96-EU part, so 0 keeps its EU-derived dec_splits and
        // the legacy multi-work-group top-k.
        .qsa_dec_nsp = 0,
        .qsa_topk_single_max_pools = 0,
        .qsa_i8_dp4a = 0,       // i8 QSA direct: dp4a query-quantized K dot, measured +11% 128k-class prefill
        .qsa_i4_dpas = 0,
        .qsa_i4_hpt = 1,
        .qsa_i4_v2 = 0,
        .qsa_score_p = 64,
    },

    .wt = {
        .w4 = 1,
        .k5 = 1,
        .cb4 = 1,
        .dp4a = 1,
        .gemm_dnnl = 1,
        .dpas_in_gemm = 0, // same Xe-LP DPAS, same 37x-slower measurement
        // INHERITED from the A770 (same Xe-LP class, same oneDNN 3.11 build with
        // no XMX GEMM kernel, same sub-group lattice); NOT re-measured here.
        .nat_gemm = 1,
        .dense_native = 0,
    },

    // INHERITED, ALL OF IT: the tile cases, the flat grid, the dp4a gates and
    // the qwen4exp ring/workspace were chosen on a 512-EU discrete card.  The
    // expert GEMM's binding constraint is registers-per-lane, which is the same
    // Xe-LP register file, so the tile *plausibly* transfers -- but the
    // bandwidth-vs-occupancy balance that picked M=8 is not the same on an
    // integrated part, and none of these has been swept here.  Do not read
    // "same as the A770" as "measured".
    .moe = {
        .cfg_gate = 43,
        .cfg_down = 43,
        .cfg_dec = 0,
        .cfg_dec_multi = 62, // INHERITED from the A770, unmeasured here
        .flat = 1,
        .flat_dec = 0,
        .dp4a = 1,
        .dp4a_dec = 1,
        .upload_ring = 32,
        .pf_wmin = 24,
        .row_gemv = 0,
        .tiled = 0,
        .gu_tile = 0,
        .dn_tile = 128,
        .w4_qfuse = 0,
        .sb128 = 0,      // PF_MOE_SB128: off until an end-to-end A/B pins it
        .grp_bn = 128,   // INHERITED from the pre-BN-tile default (not re-measured on this card)
        .q5_dp4a = 0,      // INHERITED: kernel not measured on this card; fp32 tiled kept
        .q5_dp4a_bm = 32,   // INHERITED: unmeasured card keeps the smaller BM=32 tile
        .q5_dp4a_bn = 256,  // INHERITED: unmeasured card keeps BN=256
        .q6_dp4a = 0,      // INHERITED: kernel not measured on this card
        .u4_fuse = 0,      // INHERITED: not measured on this card
        // Xe-LP has no XMX/DPAS unit (has_dpas = 0 above), so the DPAS
        // expert path can neither build nor run here; the profile default is 0
        // and the use site also gates on has_dpas_for_queue().
        .dpas_expert = 0,
        .dpas_ocl = 0,
        // INHERITED (unmeasured here): the wide BN=512 tile is a Xe2 shape.
        .tiled_wide = 0,
        // INHERITED from the A770, unmeasured here.
        .down_hoist = 1,
        .rt_rank = 1,
        .rt_rank_max_experts = 256,
        .rt_rank_max_k = 8,
        .rt_csrpar = 1,
        .rt_fast2 = 1,
        .down_tail = 1,
        .gu_siluq_wg = 512,
        .guq5_hload = 1, // INHERITED from the A770, unmeasured here
        .vfy_gu_ord = 0, // unmeasured here; token-major order
    },

    // INHERITED from the A770, unmeasured on this part: PLE device apply, the
    // persistent descriptor ring, the free-memory bank clamp and the fused u4
    // gate/up bank are left at the A770's safe values (no evidence of the Xe2
    // faults here).  Each remains env-overridable for an A/B.
    .caps = {
        .ple_device = 1,
        .desc_ring = 1,
        .trust_free_mem = 1,
        .u4_bank = 1,
    },

    // INHERITED from the A770, unmeasured on Iris Xe: the fast paths are
    // bit-exact and guard their own SLM/work-group limits; shape.i8q_w4_rb=0
    // disables the 1024-thread HC-down split on this 512-thread part.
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
        .gdn_pf_shared = 0,
        .attn_g8_pf = 1,
        .attn_combine_fast = 1,
        .qk_norm_split = 1,
        .attn_nsp_depth = 1,
        .verify_sg = 8,
        // Signed-dp4a + direct weight-scale reads inside the grouped-int8
        // warp-split GEMV paths (bit-identical; A770 depth-512 A/B 22.9 ->
        // 22.7-22.9 ms/token, hashes unchanged; inherited on the other cards).
        .i8q_fast = 1,
        .i8q_hcdn_vs = 1,
        .gdn_precomp = 1,
        .device_info = 1,
        .gdn_conv_gemv_fuse = 1,
        // Unmeasured here: the prequantized HC down kernel needs a 1024-thread
        // work-group (Iris Xe has 512; Xe2 is unmeasured), so off until an A/B
        // on this card; env PF_Q4_HC_PREQ=1 forces it where WG1024 exists.
        .hc_combine_quant = 0,
        .hcdn_meta = 1,
        .hcdn_dist = 0, // 0: hc_down_quant_dist needs a 1024-thread work-group (hardware cap 512).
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
        // INHERITED (not measured): the A770's round-11 occupancy grid sizes
        // are off, so these cards keep the pre-round-11 shapes until swept.
        .gemv_persist_wgs = 0,
        .gdn_conv_persist_wgs = 0,
        // Round-12 cooperative HC sublayer: unmeasured / needs a 1024-thread
        // work-group and the distributed HC down table (Iris), so off.
        .hc_coop = 0,
        .hc_coop_combine = 0,
        // Round-12 GDN mega-kernel needs a measured resident grid barrier;
        // unmeasured cards keep the three-launch path.
        .gdn_mega = 0,
        .gdn_mega_wgs = 0,
        .router_fuse = 0,
        .ple_fuse = 0,
        .ple_gemv_wgs = 0,
        .vfy_hc_up = 0, // unmeasured / requires the 1024-thread down geometry
    },
};

static bool iris_xe_matches(const std::string & device_name) {
    // "Iris" only, deliberately NOT "Xe": "Xe" is a substring of "Iris Xe" and
    // also catches future Xe parts whose tunings differ.  A new Xe-LP/Xe-HP card
    // should get its own file and row rather than inherit these.
    return device_name.find("Iris") != std::string::npos;
}

// extern: the registry in device_registry.cpp names this symbol
extern const device_entry iris_xe_device = {
    .key = "iris_xe",
    .prof = &iris_xe,
    .matches = iris_xe_matches,
};

} // namespace si::dev