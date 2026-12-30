// Device profile: Intel Arc 140V Graphics (Xe2, Lunar Lake, integrated).
//
// The driver reports this part as "Intel(R) Arc(TM) Graphics" with no SKU, so
// the matcher keys on that exact signature rather than on a model name.  It is
// a 64-EU Xe2 part with XMX (DPAS), 128 KB of SLM per work-group and a 1024
// thread max work-group, sharing LPDDR5X with the CPU: dev/bench_bw2 measures
// ~107 GB/s of peak read bandwidth (against 376 GB/s on an A770), which is the
// single number every decode decision here has to be read against.
//
// PROVENANCE.  The hardware facts are queried by SYCL and repeated here only as
// the fallback.  The tuning groups are mostly INHERITED from the A770 and are
// marked as such: this part is bandwidth-starved where the A770 is not, so the
// reads that matter (split thresholds, w4 rows) should be re-swept.  The one
// value that IS measured here is moe.row_gemv: the grouped expert kernel's
// eight-lane-per-group mapping issues scattered 32-byte requests and measures
// ~22 GB/s of unique weight on this part, while the warp-per-row form (one
// coalesced 128-byte load per superblock) is what a 107 GB/s part needs.
#include "device/device_profile.h"

#include <string>

namespace si::dev {

static const profile arc_140v = {
    .key = "arc_140v",
    .name = "Intel Arc 140V (Xe2, Lunar Lake)",
    .provenance =
        "Hardware facts MEASURED (SYCL): 64 EUs, 128 KB SLM, 1024-thread max "
        "work-group, XMX/DPAS advertised.  Peak read bandwidth measured at "
        "107 GB/s (dev/bench_bw2, 1 GB USM buffer).  moe.row_gemv is MEASURED "
        "here: the single-token decode's expert GEMV as one warp per output row "
        "(a 128-byte coalesced weight load per superblock) instead of the "
        "grouped kernel's scattered 32-byte group loads.  Every other tuning "
        "group is INHERITED from arc_a770 and NOT re-swept on this part; in "
        "particular split.*, shape.w4_rows_per_wg / q8_rows / f32_rows and "
        "attn.* are 512-EU values and should be treated as a starting point.  "
        "The banked prefill expert GEMM tiles ARE swept here: gu_tile 32 "
        "(5.46 s against the cost model's 5.65 s on a 3.3k-token 35B prefill) "
        "and dn_tile 96 (5.36 s against 128's 5.46 s; 192/256 lose).  "
        "moe.dpas_expert, moe.tiled_wide and the caps.* workarounds are "
        "MEASURED here (docs/PERFORMANCE.md §5.6): XMX int8/fp16 DPAS expert "
        "kernels, the wide BN=512 gate/up tile, and the device-PLE fault, "
        "descriptor-ring race, unreliable iGPU free-memory query and the u4 "
        "bank regression/graph-replay hang.",

    .hw = {
        .compute_units = 64,
        .max_work_group_size = 1024,
        .local_mem_size = 131072,
        // Xe2: XMX is present and the driver is expected to advertise
        // cl_intel_subgroup_matrix_multiply_accumulate.  QUERIED at run time;
        // this is only the fallback.
        .has_dpas = 1,

        // Xe2 (Lunar Lake) reports sub-group sizes {16, 32} only - measured
        // with info::device::sub_group_sizes on this part.  A kernel declared
        // reqd_sub_group_size(8) does not launch here, so nat_gemm's batched
        // GEMM runs its SG=16 instantiation (NSG=8, RB=16); the SG=8 form is
        // still compiled for the Xe-LP/Xe-HPG cards.
        .sub_group8 = 0,
    },

    // INHERITED: the 8-warp/EU Xe2 lattice is not measured here.  With 64 EUs
    // the decode split count derives as warps_per_eu_x2 * 64 / (2 * n_head).
    .occ = {.warps_per_eu_x2 = 15},

    // INHERITED budget of the measured 128 KB SLM (the kernels were sized
    // against 48 KB on both Arc parts (Xe-HPG A770 / Xe-LP Iris) and that reserve still fits).
    .slm = {.budget_bytes = 48 * 1024},

    // INHERITED, and the group most likely to be wrong: these thresholds size a
    // K-split to fill the machine, so a 64-EU part fills at a quarter of the row
    // count.  Left at the A770 values pending a sweep - an explicit "not yet
    // measured", not a claim that they are right.
    .split = {
        .gemv_rows = 2048,
        .gemm_rows = 16384,
        .max = 8,
    },

    // rmsnorm_wg 1024 is safe here because the part accepts it; the clamp in
    // si::dev::wg_clamped_for_queue still guards a smaller card.  The rest is
    // INHERITED: the GDN scalar/float4 crossover is a register-file property of
    // the same 8-lane lattice, but its ms table was measured on the A770.
    .shape = {
        .gemv_rows_per_wg = 8,
        .rmsnorm_wg = 1024,
        .gdn_cols = 8, // MEASURED: 290 -> 212 ms per 804-token state scan; 16 is a cliff
        .gdn_warps_per_wg = 8,
        .gdn_vec_max_rows = 2,
        .w4_rows_per_wg = 16, // INHERITED (SLM budget is the same)
        // INHERITED: not measured on Xe2 (the default path is oneDNN there), so
        // the A770's 32-byte slot is copied rather than invented.  The u4
        // M=12/13 override back to 48 stays in the kernel.
        .nat_gemm_apad = 32,
        .q8_rows = 512,       // INHERITED: scales with EU count
        .f32_rows = 128,      // INHERITED
        // INHERITED from the A770, unmeasured on Xe2.
        .i8q_fast_rb = 32,
        .i8q_w2_rb = 16,
        .i8q_w4_rb = 8,
        .i8q_dn_rb = 16,
        .i8q_w2_min_rows = 256,
        .i8q_w2_max_rows = 2048,
        .i8q_w4_min_rows = 16,
        .i8q_w4_max_rows = 256,
        .i8q_dn_max_rows = 4096,
        // HC combine+norm width: INHERITED from the A770's 1024 (this part's
        // max work-group is 1024), not re-measured.
        .hc_combine_wg = 1024,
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

    // INHERITED.  attn.xmx is oneDNN's int8 prefill attention and needs
    // head_dim 256, so it does not apply to the 35B A3B (head_dim 128) either
    // way.  dec_group stays off (both Arc parts measured it off, for opposite
    // reasons); it has not been re-measured on Xe2.
    .attn = {
        .xmx_gather_red = 64,
        .xmx_gather_red_max = 512,
        .vec = 1,
        .xmx = 1,
        // MEASURED on this card: the 804-key chunk is 153.7 ms on the classic
        // kernel and 48 ms on xmx; 2048 was the A770 crossover, inherited.
        .xmx_min_keys = 512,
        .split_keys = 512,
        .dec_group = 0,
        .vit_tile = 70,       // INHERITED; 1024-thread tiles launch on this part
        .xmx_gather_q = 8,    // INHERITED (unmeasured here)
        .dflash_slices = 8,   // INHERITED (unmeasured here)
        .kv_rot = 1,          // INHERITED (unmeasured here)
        // INHERITED from the A770, unmeasured on Xe2.
        .dec_nsp_min = 16,
        .dec_nsp_depth_base = 16,
        .dec_nsp_depth_div = 64,
        .combine_loaders_max = 16,
        // INHERITED left at the legacy values (unmeasured on Xe2): 0 keeps the
        // EU-derived dec_splits and the legacy parallel top-k.
        .qsa_dec_nsp = 0,
        .qsa_topk_single_max_pools = 0,
        .qsa_i8_dp4a = 0,       // i8 QSA direct: dp4a query-quantized K dot, measured +11% 128k-class prefill
        .qsa_i4_dpas = 0,
        .qsa_i4_hpt = 1,
        .qsa_i4_v2 = 0,
        .qsa_score_p = 64,
    },

    // INHERITED: the native stores save bytes, which matters MORE on a
    // bandwidth-starved part, so all four are on.  dpas_in_gemm stays off: the
    // DPAS GEMM was measured 37x slower on the A770 and has not been rebuilt for
    // Xe2; this profile does not claim it would lose here.
    .wt = {
        .w4 = 1,
        .k5 = 1,
        .cb4 = 1,
        .dp4a = 1,
        .gemm_dnnl = 1,
        .dpas_in_gemm = 0,
        // MEASURED on this part (35B A3B, PF_W4_ALL, ctx 8192, i8 KV, 128-token
        // greedy requests, one process per cell): the batched native GEMM is
        // SLOWER than oneDNN's fallback here, so it stays off.  With the SG=16
        // instantiation enabled (PF_NAT=1) the aggregate decode was 26.2 /
        // 33.4 tok/s at N=2 / N=4 against 27.4 / 36.1 for the oneDNN int8
        // matmul (-3.5% / -7%), N=1 unchanged (29.0, and its stream is
        // byte-identical).  Reason: only two tensors reach it - the LM head
        // (K=2048, N=248320) and one N=8192 - and on Xe2 oneDNN runs its int8
        // matmul with DPAS, which is the shape XMX is best at; on DG2 the same
        // comparison went the other way because that library has no XMX kernel
        // at all.  PF_NAT=1 forces it on for a re-measure on another workload.
        .nat_gemm = 0,
        .dense_native = 0,
    },

    // The grouped tile cases and grids are INHERITED.  row_gemv is the Xe2
    // value: a single-token decode is a set of independent per-(expert,row)
    // GEMVs, and one warp per row reads each weight row as 128-byte coalesced
    // loads.  It applies only to Q4_K/Q5_K and only when every active expert has
    // exactly one pair; other shapes fall back to the grouped path.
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
        .row_gemv = 1,
        .tiled = 1,
        .gu_tile = 32,
        .dn_tile = 96,
        .w4_qfuse = 1,
        .sb128 = 0,      // PF_MOE_SB128: off until an end-to-end A/B pins it
        .grp_bn = 128,   // INHERITED from the pre-BN-tile default (not re-measured on this card)
        .q5_dp4a = 0,      // INHERITED: kernel not measured on this card
        .q5_dp4a_bm = 32,   // INHERITED: unmeasured card keeps the smaller BM=32 tile
        .q5_dp4a_bn = 256,  // INHERITED: unmeasured card keeps BN=256
        .q6_dp4a = 0,      // INHERITED: kernel not measured on this card
        .u4_fuse = 0,      // INHERITED: not measured on this card
        // MEASURED here (docs/PERFORMANCE.md §5.6): Xe2's matrix engine beats
        // the vector grouped path ~10x at the matrix level.  Int8 DPAS gate/up
        // + Q6_K/Q5_K DPAS down measured prefill 329-339 tok/s against 224
        // raw, and the down segment 377 -> 194-210 ms.  The use site still
        // checks has_dpas_for_queue() (Xe2 advertises XMX).
        .dpas_expert = 1,
        .dpas_ocl = 0,
        // MEASURED Xe2 gate/up tile (moe_tiled.cpp): BM=64 x BN=512 measures
        // 0.911 T-MAC/s against 0.734 at BN=256.  It needs 73.5 KB SLM and
        // 1024 threads, so the launcher keeps the compile-time SI_MOE_TILED_WIDE
        // and shape/SLM/work-group guards.
        .tiled_wide = 1,
        // INHERITED from the A770, unmeasured on Xe2.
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

    // Measured workarounds/facts for this part (docs/PERFORMANCE.md §5.6):
    // the device-PLE apply faults, the persistent GEMV descriptor ring races
    // on multi-step decode (3rd token), the iGPU Level-Zero free-memory query
    // is unreliable, and the full-resident u4 gate/up bank is slower than raw
    // and hangs under SYCL-graph replay.  Every field stays env-overridable
    // for an A/B (PF_Q4_PLE_DEV / PF_Q4_GEMVSEG / PF_Q4_BANK_CLAMP /
    // PF_Q4_U4BANK=1).
    .caps = {
        .ple_device = 0,
        .desc_ring = 0,
        .trust_free_mem = 0,
        .u4_bank = 0,
    },

    // INHERITED from the A770, unmeasured on Xe2; the launchers' work-group
    // and SLM guards still decide whether each fast path can run here.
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
        .attn_g8_pf = 0,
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
        .hcdn_dist = 0, // INHERITED off: no 1024-thread HC down measurement on Xe2 (the geometry
        // needs a 1024-thread work-group, same gate as hc_combine_quant).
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
        // work-group and the distributed HC down table (140v), so off.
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

static bool arc_140v_matches(const std::string & device_name) {
    // Lunar Lake reports NO SKU: "Intel(R) Arc(TM) Graphics".  Match that
    // signature (Arc immediately followed by the trademark and "Graphics"), which
    // is never true of "Intel(R) Arc(TM) A770 Graphics" or any other SKU-bearing
    // DG2/BMG name.  A future part that reports the same generic name gets this
    // profile, which is the intended behaviour until it is measured itself.
    return device_name.find("Arc(TM) Graphics") != std::string::npos
           || device_name.find("Arc(R) Graphics") != std::string::npos
           || device_name.find("Arc Graphics") != std::string::npos;
}

// extern: the registry in device_registry.cpp names this symbol
extern const device_entry arc_140v_device = {
    .key = "arc_140v",
    .prof = &arc_140v,
    .matches = arc_140v_matches,
};

} // namespace si::dev
