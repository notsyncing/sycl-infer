// Device profiles: every tuned constant that depends on which GPU we run on,
// and the registry that decides which card we are on.
//
// WHY THIS EXISTS
// ---------------
// The kernel library and the engine carry a lot of numbers that were picked by
// measuring on one specific card (historically the reference Iris Xe-LP, then
// the 2x Arc A770).  Most are *not* universal: the occupancy wave, the sub-group
// lattice, the usable SLM budget, the read bandwidth and whether the oneDNN int8
// matmul path pays off at all differ between a discrete DG2 part and an
// integrated Xe-LP part.  Leaving those as literals spread through the sources
// means a new card silently gets the last card's tuning.
//
// The rule (see AGENTS.md "Device profiles"): a value measured on a particular
// GPU belongs in that GPU's profile, not as a literal at its use site.  The use
// site asks for it by name: si::dev::active().<group>.<field>.
//
// LAYOUT -- ONE FILE PER CARD, ONE REGISTRY
// -----------------------------------------
//   src/device/profiles/<card>.cpp   one card's complete implementation: its
//                                    key, its values, and its OWN matcher
//   src/device/device_registry.cpp   the list of those entries, and the
//                                    selection / reporting that reads them
//   src/device/device_profile.h      this file: the struct and the API
//
// A card is one self-contained file, so the registry holds no knowledge of any
// particular card and a card file holds no knowledge of any other.  Adding a card
// is one new file plus one row in kDevices.
//
// Every value is written with a DESIGNATED INITIALIZER -- `.key = ...`,
// `.shape = {.rmsnorm_wg = ...}` -- so the fields are explicit and a reordered or
// inserted field cannot silently shift every value after it.  (That is not
// hypothetical: an earlier draft of this file had rmsnorm_wg under attn_vec and
// every later field printed one slot off.)  The build uses -Wall -Wextra, so an
// omitted field warns rather than defaulting silently.
//
// Provenance is part of the data, not a comment: every card states how its
// numbers were obtained, and a value carried across from another card because
// the two share an architecture is marked INHERITED rather than implied.
#pragma once

#include <string>
#include <vector>
#include <sycl/sycl.hpp>

// Baked in by CMake (-DSYCL_INFER_AOT_PROFILE=<key>); empty means auto-detect.
#ifndef SI_FORCE_DEVICE_PROFILE
#define SI_FORCE_DEVICE_PROFILE ""
#endif

namespace si::dev {

struct profile {
    const char * key;        // "arc_a770" / "iris_xe", what PF_DEVICE_PROFILE matches
    const char * name;       // human name, for the [dev] banner
    const char * provenance; // how these numbers were obtained

    // Hardware facts SYCL already reports; the profile value is the fallback for
    // when the query is unavailable.
    struct hw_t {
        int compute_units;
        int max_work_group_size;
        int local_mem_size; // bytes of SLM per work-group

        // Does the card have the XMX / DPAS unit?  1 = yes, 0 = no.
        //
        // THIS IS A HARDWARE FACT AND IT IS NOT ABOUT GENERATION NUMBERS: it is
        // split by microarchitecture, and the two parts of this engine run on
        // opposite sides of it.  The A770 is **Xe-HPG** (DG2) and has DPAS; the
        // Iris Xe is **Xe-LP** and does not, and cannot be made to - IGC's ISA
        // builder refuses the intrinsic outright on Xe-LP:
        //
        //   llvm.genx.dpas2.v64f32.v64f32.v64i32.v64i32(...):
        //       Intrinsic is not supported by the <XeLP> platform
        //
        // for both the fp32-accumulate form and the int32-accumulate form, and
        // `block_load<uint32_t,64>(p, overaligned_tag<16>)` fails the same way
        // (its lsc.load.ugm.v16i32 lowering).  So a DPAS kernel here does not run
        // slowly on an Iris Xe, it does not BUILD - and since the engine's AOT
        // target is acm-g10 while its reference model runs on an Iris Xe, a
        // kernel that is unconditionally compiled is a portability landmine.
        //
        // QUERIED, not stored, wherever the query exists: the SYCL aspect
        // ext_intel_matrix (Level Zero) or the OpenCL extension
        // `cl_intel_subgroup_matrix_multiply_accumulate` (Xe-HPG) is present on
        // DPAS cards and absent on Xe-LP, so si::dev::has_dpas_for_queue()
        // reads them and this field is also the measured fallback for a driver
        // that omits both (Level Zero Xe2 reports the aspect but not the
        // CL-named extension).  Tri-state on purpose: -1 means "not asked",
        // which is how the query declining is distinguished from the answer
        // being no.
        int has_dpas;

        // Does the card's sub-group lattice include an 8-wide sub-group?
        // 1 = yes (Xe-LP Iris Xe and Xe-HPG A770 report {8,16,32}),
        // 0 = no (Xe2 Arc 140V reports {16,32} only).
        //
        // This is a launch *capability*, not a tuning value: a SYCL kernel
        // declared [[sycl::reqd_sub_group_size(8)]] cannot run on a device that
        // does not advertise 8, and the runtime throws rather than slowing
        // down.  nat_gemm_launch's batched native GEMM is instantiated at both
        // SG=8 and SG=16 and picks the one the card can launch; SG=8 keeps the
        // Arc A770 bit-identical to the measured kernel (NSG = TX/SG = 16,
        // RB = 32), SG=16 is the Xe2 form (NSG = 8, RB = 16) and is
        // numerically verified against the M=1 GEMV (dev/nat_repro).
        //
        // Not queried per launch: si::dev::for_queue(q) is a cached pointer
        // compare (0.039 us), whereas an info::device::sub_group_sizes query in
        // a launcher is a driver round trip (see the rmsnorm 3.2 ms/launch
        // regression in AGENTS.md).  An unknown card inherits kDevices[0]'s
        // value, so a new Xe2-class part needs its own profile row.
        int sub_group8;
    } hw;

    // The decode attention launches n_head * dec_splits warps per layer and a
    // Xe-LP EU holds 8 of them; past that the excess is not co-resident and the
    // time steps up.  dec_splits = (wpe/2) * EUs / n_head.  Measured on one A770
    // (512 EUs): nsp 128/144/160/168/176 -> 2.177/1.748/1.699/1.744/2.678 ms per
    // layer at 64k depth, where 176 = 8.25 warps/EU falls off the cliff.
    //
    // Stored DOUBLED (15 = 7.5): the optimum is fractional and an int "7" makes
    // dec_splits 7/4 of what it should be -- 72 instead of 160 on the A770 --
    // which that curve prices at ~1.9x on the attention.
    struct occ_t {
        int warps_per_eu_x2;
    } occ;

    // The u4/k5/codebook decode GEMVs stage two f16 planes per row in SLM and
    // refuse a rows-per-workgroup value that does not fit; nat_gemm's
    // M*KT*APAD tile is sized against the same budget.  48 KB of the 64 KB limit
    // is a deliberate reserve, not the hardware limit.
    struct slm_t {
        int budget_bytes;
    } slm;

    // How much output a kernel needs before splitting is worth it.  These scale
    // with the EU count, so they are the most card-specific of the tuning.
    struct split_t {
        int gemv_rows; // decode int8 GEMV: split K below this many output rows
        int gemm_rows; // prefill row GEMM: same idea, a much wider threshold
        int max;       // cap on the resulting split count
    } split;

    // Per-kernel launch geometry.  rmsnorm_wg is the one field that differs as
    // HARDWARE rather than tuning: the A770 takes a 1024-thread work-group and
    // the Iris Xe only 512, so an unconditional 1024-thread kernel does not
    // launch on the integrated part at all.  It must be a template parameter (a
    // SYCL kernel cannot capture a runtime-initialised global), which also lets
    // the strided load loops unroll.
    struct shape_t {
        int gemv_rows_per_wg; // rows per work-group, vectorized decode GEMV
        int rmsnorm_wg;       // one work-group per row; the widest accepted
        int gdn_cols;         // GDN state rows per warp
        int gdn_warps_per_wg;
        int gdn_vec_max_rows; // float4 state slice only wins below this many
                              // real rows per pass (it costs 4x the registers)

        // Rows per work-group for the native-weight decode GEMVs (u4, and the
        // i8-grouped / cb4 kernels that share the same SLM tile).  Only 8, 16
        // and 32 are instantiated - the fit check decides between them and
        // anything else is clamped to the nearest - so this is a tuning, not a
        // free parameter.  16 is the measured A770 value.
        int w4_rows_per_wg;

        // Base activation stride (bytes) for nat_gemm's SLM tile: one 16-byte
        // aligned slot per staged 32-byte activation group.  MEASURED 32 on the
        // A770 (48 -> 32 made u4 M=8 0.360 -> 0.240 ms; 48 spills the larger
        // accumulator set at M>=8).  The u4 M=12/13 override back to 48 is a
        // shape rule and stays in the kernel.  SLM sizing is constexpr, so this
        // must be a template parameter; the launcher selects the specialization
        // from for_queue(q).shape.nat_gemm_apad.
        int nat_gemm_apad;

        // Narrow-shape thresholds for the two K-split decode GEMVs.  Above
        // these output-row counts the generic (unsplit) kernel wins; below
        // them the split pays because the row count cannot fill the machine.
        // Both are per-card hardware thresholds, not model shapes.
        int q8_rows;  // Q8_0 decode GEMV (PF_Q4_GEMV8_SPLIT_ROWS)
        int f32_rows; // F32 decode GEMV (PF_Q4_F32_SPLIT's row gate)

        // qwen4exp grouped-int8 decode GEMV geometry (round-6).  The fast
        // signed-dp4a/direct-scale kernel packs this many rows per work-group;
        // only 16 and 32 are instantiated (32 requires a 1024-thread
        // work-group).  32 is the measured A770 value, 16 the 512-thread
        // fallback.  The warp-split shapes carry their own rows-per-WG:
        // W=2 for K=2048 narrow rows, W=4 for K=8192 HC down (needs a
        // 1024-thread work-group), and the 16-lane K=512 down split (its
        // rows/WG is i8q_dn_rb: 16, or 32 on a 1024-thread card; A770 A/B
        // 16 vs 32 was neutral so 16 ships, PF_Q4_I8Q_DN_RB overrides).
        // 0 disables that specialization (fallback to the generic kernel).
        int i8q_fast_rb;
        int i8q_w2_rb;
        int i8q_w4_rb;
        int i8q_dn_rb;
        // Output-row ranges where those narrow shapes still underfill the card
        // (the same role as q8_rows/f32_rows above); tuned on A770, inherited
        // elsewhere.
        int i8q_w2_min_rows;
        int i8q_w2_max_rows;
        int i8q_w4_min_rows;
        int i8q_w4_max_rows;
        int i8q_dn_max_rows;
        // HC combine+norm work-group width (hardware-capped by max_work_group,
        // so Iris Xe is 512).  Measured on A770 with the 35B geometry
        // (n_embd 2048, hc 4): WG256 20.65 us/call, WG512 13.02, WG1024 9.77
        // (x80 calls/token -> 1.652 / 1.042 / 0.782 ms).  Full decode A/B at
        // depth 512/1024: 23.2 -> 22.9 / 23.6 -> 23.3 ms/token, stream hashes
        // unchanged (d9dad41601e82183 / 0d2b24dad5e83d3f).  The reduction tree
        // changes with the width; unit tests pin the generic/fixed bit-exactness
        // at each width and the scalar tolerance.  1024 on the 1024-thread
        // cards, 512 on Iris Xe.
        int hc_combine_wg;
        // Resident work-group count of the cooperative HC sublayer kernel
        // (decode.hc_coop).  The kernel needs a 1024-thread work-group and
        // every work-group co-resident across a grid barrier (32 = one per
        // Xe core on the A770, 16 EUs/core).  0 disables the path (cards
        // whose limit/work-group count was not measured); PF_Q4_HC_COOP_WGS
        // overrides for an A/B.
        int hc_coop_wgs;
        // Persistent-grid work-group count for embed_launch (256-thread
        // groups).  The launch extent is fixed so command-graph capture stays
        // valid; the kernel loops over the active rows/elements declared by
        // the device step_info, so a decode step (one row) activates 2048
        // threads instead of scheduling 8192 mostly-idle work-groups.
        // MEASURED on A770 (depth 512 tg32, 35B): 128 work-groups (4 per Xe
        // core) is the full-occupancy grid; INHERITED on the other cards.
        int embed_wgs;
        // Row tiles per work-group for the grouped-int8 warp-split paths
        // (K=2048 W2, K=8192 W4, K=512 DN16): one activation quantization per
        // work-group is amortized over `tiles` row tiles.  1 is the original
        // geometry.  Measured on A770 (depth 512 tg32): tiles 2/4 were neutral
        // to slightly slower than 1 (22.8-23.1 vs 22.7 ms/token), so the
        // shipped default is 1; kept as profile-backed A/B geometry.
        int i8q_w2_tiles;
        int i8q_w4_tiles;
        int i8q_dn_tiles;
        // MTP-verify M-row shared expert geometry (35B: n_embd 2048, n_ff 512):
        // columns per work-group for the fused gate/up kernel (4 warps/column
        // -> TX = nc*128, nc <= 8) and the fused down kernel (1 warp/column ->
        // TX = nc*32, nc <= 32).  0 disables the M-row path (oneDNN/nat_gemm
        // fallback).  MEASURED on A770 (2MB gate+up floor 10.6 us; M=5):
        // gate/up NC=4 14.9 us vs NC=8 16-19 us; down NC=32 7.9 us vs NC=16
        // 8.4 us and NC=8 10.5 us; the two-kernel path replaces 3 oneDNN/nat
        // GEMMs plus 2 activation quantizers per layer (~50 us -> ~23 us
        // isolated).  Env: PF_Q4_VFY_SHARED_GU_NC / PF_Q4_VFY_SHARED_DN_NC
        // (0 disables).
        int vfy_shared_gu_nc;
        int vfy_shared_dn_nc;
    } shape;

    // The gather's stage-1 max reduction is a latency fix for running ONE
    // work-group over a whole key block: that cost 18.1 ms of the 37.8 ms one
    // attention layer takes at 64k depth, and 64 work-groups gets it to 9.1
    // (256/512 no better).
    struct attn_t {
        int xmx_gather_red;
        int xmx_gather_red_max;
        int vec;          // PF_ATTN_VEC
        int xmx;          // PF_ATTN_XMX (oneDNN int8 matmul prefill attention)
        int xmx_min_keys; // below this the classic kernel wins
        int split_keys;   // PF_ATTN_SPLIT_KEYS
        int dec_group;    // PF_DEC_GROUP (grouped decode attention)
        // Vision-tower attention tile (PF_VIT_ATTN).  The default 70 shape is
        // 1024 threads; a card capped at 512 gets the 32/32/512 fallback, but
        // the *choice* is a per-card measurement, so it lives here.
        int vit_tile;
        // Gather lanes per key row in attn_xmx's stage 2 (PF_XMX_GQ).
        int xmx_gather_q;
        // DFlash2 top-k slices per row (PF_DFLASH_SLICES).  8 is the measured
        // optimum on the A770 and deliberately not the occupancy-maximising
        // value; it is a latency/merge trade that differs per card.
        int dflash_slices;
        // PF_KV_ROT: rotate Q/K by a normalized Hadamard before the i4 K cache
        // quantizes them.  Orthonormal, so the attention dot product is
        // unchanged; the i4 error is smaller because a head vector's outliers
        // are spread over its 32-value scale groups (27B, 12k K dump: relative
        // L2 15% lower, per-32 group max/median 4.6 -> 2.4).  The FWHT is a few
        // adds/subtracts per element, so the measured prefill cost is ~2% and
        // the decode cost is below the noise; 1 on the A770, inherited on Iris
        // Xe and the Arc 140V until each has its own measurement.
        int kv_rot;
        // Decode attention split schedule (round-6): floor, and the depth
        // scaling nsp = max(dec_nsp_min, dec_nsp_depth_base *
        // max(1, round(sqrt(depth / dec_nsp_depth_div)))).  combine_loaders_max
        // caps the staged-combine loader roles (also bounded by max_wg/head_dim).
        // All measured on A770 (16, 16, 64, 16).
        int dec_nsp_min;
        int dec_nsp_depth_base;
        int dec_nsp_depth_div;
        int combine_loaders_max;
        // QSA sparse decode attention (compact pool of idx_top_k keys) split
        // count.  0 = the legacy EU-derived dec_splits; the compact pool is
        // only ~2048 keys regardless of context depth, so the depth-scaled dense
        // schedule does not apply.  A770 measured nsp 96/128/160 ->
        // 0.083/0.090/0.092 ms/layer (f16) and 0.103/0.108/0.103 (i8): 96 is the
        // measured best and fewer partials/combine than 160.  PF_QSA_DEC_NSP
        // overrides for A/B.
        int qsa_dec_nsp;
        // Largest visible pool count for which QSA's decode selector uses the
        // single-work-group exact radix top-k (widest WG + early exit) instead
        // of the multi-work-group form.  The single-WG kernel is 2 launches vs
        // 19 and on the A770 measured faster through 32768 pools: single/par
        // 4096 -> 0.043/0.132 ms, 32768 -> 0.113/0.134, 131072 -> 0.373/0.166
        // (byte-identical cutoffs).  0 = always use the parallel form (legacy).
        // Env PF_QSA_TOPK_SINGLE_MAX overrides; PF_QSA_TOPK_PAR=0 forces single.
        int qsa_topk_single_max_pools;
        // PF_QSA_I8_DP4A: quantize each 32-dim query group to int8 (absmax/127)
        // and compute the i8 K dot with two dp4a instead of converting K to f32
        // and running f32 FMA.  V still accumulates in f32 with the i8 scale.
        // Measured on A770 at 16k depth: sparse i8 attention 22.6 -> 17.0
        // ms/layer, 128k-class prefill +11%; 64k PPL delta +0.0008, 594
        // near-tie flips, 0 confident flips vs the f32-scaled i8 K path.
        // f16 KV is unchanged (the kernel's non-i8 branch does not quantize).
        int qsa_i8_dp4a;
        // PF_QSA_I4_DPAS: i4 QSA direct attention on A770 through the embedded
        // mixed s8 x i4 DPAS kernel (8 query heads x 8 keys per SG8 DPAS tile for
        // K, scalar V).  Measured 3.15 vs 5.67 ms/layer at 16k-class prefill
        // (320 rows, 8 splits) with max|dlogit| within the i8 DP4A contract;
        // =0 restores the scalar HPT2 unpack+simd direct kernel.
        int qsa_i4_dpas;
        // PF_QSA_I4_HPT: scalar i4 direct fallback query heads per warp that
        // share one KV head and one unpacked K/V row (1/2; must divide
        // n_head/n_head_kv).  A770 measured HPT2 1.43x faster prefill than HPT1.
        int qsa_i4_hpt;
        // PF_QSA_I4_V2: default V2 softmax arm for the scalar i4 fallback
        // (0 = classic exp/order; A770 measured V2 on/off equal within noise on
        // the HPT2 fallback, while classic order keeps that arm reproducible).
        int qsa_i4_v2;
        // PF_QSA_SCORE_P: pool columns per score-tile work-group (R=8 rows
        // fixed).  P=32 halves the SLM tile from 32 KiB to 16 KiB and raises
        // resident work-group count; A770 16k/64k prefill score 0.94 -> 0.73
        // ms/layer, 64k cold/immediate warm pp +1.4%/+1.8%.
        int qsa_score_p;
    } attn;

    // Feature defaults.  The native 4/5-bit stores cut bytes per weight, so
    // whether they pay depends on the card's read bandwidth relative to its
    // compute -- a per-device measurement, hence a profile default rather than a
    // constant.  The env var overrides each one for A/B.
    struct wt_t {
        int w4;           // PF_W4 (native u4 store)
        int k5;           // PF_K5 (native 5-bit store)
        int cb4;          // PF_CB4 (codebook 4-bit store)
        int dp4a;         // PF_DP4A
        int gemm_dnnl;    // PF_GEMM_DNNL (oneDNN prefill GEMM)
        int dpas_in_gemm; // esimd::dpas: measured 37x slower than dp4a in a real
                          // GEMM on both cards (7.44 ms against nat_gemm's 0.200
                          // at M=5), so nothing depends on it; kept for a part
                          // where it wins

        // PF_NAT: use nat_gemm_launch - the batched native-width GEMM (u4 /
        // k5 / cb4 / int8) behind gemm_w4/gemm for M = 2..13, i.e. the batched
        // decode and the MTP verify.  It beats oneDNN's grouped-scale int8
        // matmul by 11x at M=512 and ~1.4x at the verify's M on the A770,
        // because DG2's oneDNN 3.11 has no XMX GEMM kernel compiled in at all.
        // On Xe2 (Arc 140V) that is NOT true any more: oneDNN there runs the
        // int8 matmul with DPAS, and the native kernel measured 3.5% (N=2) to
        // 7% (N=4) SLOWER end to end on the 35B A3B batched decode - it is the
        // LM head (K=2048, N=248320) and one 8192-wide tensor that reach it, and
        // that is exactly the shape XMX is best at.  So the default is 1 on the
        // Xe-LP/Xe-HPG cards and 0 on the Xe2 one; PF_NAT overrides either way
        // (PF_NAT=1 on Xe2 runs the SG=16 form, PF_NAT=0 on the A770 keeps the
        // oneDNN matmul).
        int nat_gemm;
        // PF_DENSE_NATIVE: build dense linears in their native-width/block GGUF
        // representation (Q8_0 int8+f16 per-32 scales, raw BF16, Q6_K, Q3_K,
        // Q5_0/Q5_1 via k5, Q4_0/Q4_1 via u4, IQ4_I/Q4_XS codebook, F16/F32 raw)
        // with XMX DPAS dense GEMMs, instead of the lossy oneDNN per-32 int8
        // copy.  On (A770) this is the required default; the env switch keeps
        // the old oneDNN conversion for A/B validation.
        int dense_native;
    } wt;

    // Routed-expert GEMM and qwen4exp expert-bank tuning.
    //
    // The tile cases (cfg_*) name moe_grp_go's dispatch: the winner is a
    // register-budget / occupancy trade measured per card (M*FUSE*C has to stay
    // in registers, and the weight re-read factor is ceil(p_e/M)), so the
    // default case number is a profile value, not a literal at the launch site.
    // cfg_dec = 0 means "auto": one row per expert for a single-token decode
    // and two for a batched one.  That 0 is a *measured value*, which is why
    // the resolver must not treat an env 0 as "unset" here (see
    // moe_cfg_for() in moe.cpp).
    //
    // upload_ring / pf_wmin are qwen4exp's: the pinned expert-upload staging
    // ring (slots per device) and the two-pass prefill's minimum workspace.
    // Both trade pinned host memory against stalls that depend on the card's
    // H2D behaviour.
    struct moe_t {
        int cfg_gate;    // PF_MOE_CFG: gate+up tile case
        int cfg_down;    // PF_MOE_CFG_DOWN: down tile case
        int cfg_dec;     // PF_MOE_CFG_DEC: decode tile case, 0 = auto
        // PF_MOE_CFG_DEC_MULTI: multi-pair decode (MTP verify / batched) tile
        // case.  62 = the two-row HLOAD tile (case-61 geometry, exact active
        // rows); 59 keeps the legacy generic M=2 case on unmeasured cards.
        int cfg_dec_multi;
        int flat;        // PF_MOE_FLAT: row tile in the grid (prefill)
        int flat_dec;    // PF_MOE_FLAT_DEC: the same on a decode step
        int dp4a;        // PF_MOE_DP4A: grouped dp4a expert GEMM (prefill)
        int dp4a_dec;    // PF_MOE_DP4A_DEC: the same on a decode step
        int upload_ring; // qwen4exp expert-upload staging ring, slots/device
        int pf_wmin;     // qwen4exp two-pass prefill minimum workspace
        int row_gemv;    // PF_MOE_XE2: warp-per-row single-token expert GEMV
        int tiled;       // PF_MOE_TILED: tiled fp32-SLM prefill expert GEMM
        int gu_tile;     // PF_MOE_GU_TILE: banked prefill gate/up GEMM M, 0 = cost model
        int dn_tile;     // PF_MOE_DN_TILE: banked prefill down GEMM M
        int w4_qfuse;    // PF_W4_QFUSE: M=1 quantize+u4-GEMV fusion (narrow dense parts)
        int sb128;       // PF_MOE_SB128: 128-byte superblock fetch on a decode (Q4_K)
        int grp_bn;      // PF_MOE_GRP_BN: u4 grouped gate/up GEMM output-column tile
        // PF_MOE_Q5_DP4A: raw Q5_K prefill gate/up and down use the DP4A
        // tiled kernel (moe_q5_dp4a.cpp) instead of the fp32-SLM tiled GEMM.
        // Measured on A770; other cards keep the fp32 tile.
        int q5_dp4a;
        // Row tile of the raw Q5_K DP4A prefill kernel (32 or 64).
        int q5_dp4a_bm;
        // Output-column tile of the raw Q5_K/Q6_K DP4A prefill kernels (128/256).
        int q5_dp4a_bn;
        // PF_MOE_Q6_DP4A: Q6_K down prefill through the DP4A tiled kernel.
        int q6_dp4a;
        // PF_MOE_U4_FUSE: fused gate+up prefill over the resident u4/cb4 bank
        // (one launch, shared activation staging; bit-identical to two launches).
        int u4_fuse;
        // PF_Q4_DPAS: default for the Xe2 int8/fp16 XMX/DPAS routed-expert
        // kernels (moe_dpas.cpp) instead of the vector grouped path.  Xe2
        // measures ~10x at the matrix level; the use site still gates the
        // launch on si::dev::has_dpas_for_queue() because a card without the
        // unit cannot even build the kernel (Xe-LP).
        int dpas_expert;
        // A770 256-GRF OpenCL/L0 DPAS grouped-u4/cb4 gate/up (embedded zebin,
        // PF_Q4_DPAS_OCL).  Measured on 2x A770: +6-9.5% warm prefill, near-tie
        // association vs the grouped DP4A path; 0 on other/unmeasured cards.
        int dpas_ocl;
        // PF_MOE_TILED_WIDE: default for the BN=512 x BM=64 wide tiled
        // gate/up expert GEMM.  The kernel is compiled only under
        // SI_MOE_TILED_WIDE (a 64 KB AOT image cannot contain its 73.5 KB
        // SLM tile); at run time the launcher also requires BM=64, N%512==0,
        // enough SLM and a 1024-thread work-group.
        int tiled_wide;
        // Round-6 decode expert/router kernel defaults (bit-exact fast paths):
        // superblock-word hoist in grouped down (PF_MOE_DOWN_HOIST), and the
        // exact-rank top-k algorithm (PF_MOE_RT_RANK) gated on model geometry
        // (n_expert <= rt_rank_max_experts, top_k <= rt_rank_max_k), plus
        // parallel CSR prefix/write (PF_MOE_RT_CSRPAR).  Measured on A770:
        // rank-scan 1 for <=256 experts/top-k<=8 (k-rounds for 512/10).
        int down_hoist;
        int rt_rank;
        int rt_rank_max_experts;
        int rt_rank_max_k;
        int rt_csrpar;
        // Round-7 bit-exact decode fast paths: the trimmed fused router
        // softmax/top-k/CSR schedule (PF_MOE_RT_FAST2) and the routed grouped
        // down + weighted reduce + shared-gate tail fusion (PF_MOE_DOWN_TAIL).
        int rt_fast2;
        int down_tail;
        // Work-group width of the fused u4/cb4 decode gate/up+silu+quant kernel
        // (512 = 2 channels per warp, 1024 = 1 channel per warp on cards whose
        // max work-group accepts 1024 threads; PF_Q4_GUQ_WG overrides).
        int gu_siluq_wg;
        // PF_Q4_GUQ5_HLOAD: hoist the Q5_K superblock words/scale factors in
        // the Q5_K grouped decode gate/up (FUSE=2 HLOAD branch).
        int guq5_hload;
        // PF_Q4_VERIFY_GU_ORD: MTP-verify u4/cb4 gate/up launched in the
        // router's CSR pair order (column block outer) so duplicate experts'
        // work-groups share their weight block in L2/L1.  Bit-identical per
        // pair; measured on A770; 0 keeps token-major order on other cards.
        int vfy_gu_ord;
    } moe;

    // Hardware/driver capabilities and workarounds, as distinct from tunings:
    // each field says whether a mechanism is SAFE or USABLE on the card at
    // all.  A card that does not support one states the measured fault or
    // performance reason; the env A/B still overrides either direction at the
    // use site (si::dev::profile_flag).
    struct caps_t {
        // PF_Q4_PLE_DEV: device PLE gate/apply is safe.  0 on Arc 140V where
        // the device-PLE apply faults (docs/PERFORMANCE.md §5.6); host PLE.
        int ple_device;
        // PF_Q4_GEMVSEG: the persistent GEMV descriptor ring is safe across
        // multi-step decode.  0 on Arc 140V where it races on the 3rd token
        // (blocking descriptor copies instead, docs/PERFORMANCE.md §5.6).
        int desc_ring;
        // PF_Q4_BANK_CLAMP: the driver/SYCL free-memory query may clamp the
        // expert bank.  0 on Arc 140V where the iGPU Level-Zero free-memory
        // query is unreliable, so the engine's own accounting is trusted.
        int trust_free_mem;
        // PF_Q4_U4BANK: the full-resident fused-u4 gate/up bank is a usable
        // device default.  0 on Arc 140V where it is slower than the raw
        // grouped path and hangs under SYCL-graph replay (PERFORMANCE §5.6).
        int u4_bank;
    } caps;

    // Recent qwen4exp single-token decode fast paths, as per-card defaults
    // (env vars still override each one for A/B via profile_flag).  These are
    // measured on the A770; i8q_w2/w4/dn select the warp-split kernels whose
    // rows/WG live in shape.i8q_*_rb, while argmax_unroll_n is the number of
    // look-ahead loads per lane in the one-row argmax scan.
    struct decode_t {
        int i8q_w2;
        int i8q_w4;
        int i8q_dn;
        int mixer_gemv_fast;
        int gn_gemv_fast;
        int hcn_fast;
        int argmax_unroll;
        int argmax_unroll_n;
        int gdn_conv_wg4;
        int gdn_shared_qk;
        // Chunked prefill (n_real >= 8): use the shared-SLM float4 recurrence
        // with the conv launch's precomputed beta/alpha coefficients instead of
        // the row/warp mapping.  MEASURED on A770 35B A3B (992-token chunk):
        // 512 row-kernel warps over 512 EUs left one warp/EU and cost 216 ms of
        // a 965 ms forward; the shared form's 2048 warps (4/EU) plus shared q/k
        // and precomputed coeffs cuts the GDN core to ~113 ms (PF_GDN_ROWK=0),
        // and the shared form cuts further (PF_GDN_PF_SHARED A/B).  Bit-order:
        // same f32 float4 arithmetic as the decode recurrence.  0 on cards not
        // measured (the row/warp path stays for them).
        int gdn_pf_shared;
        // f16 8:1 GQA prefill attention (attn.cpp attn_gqa_f16_kernel): measured
        // on Iris Xe 96 EU 1.45x faster than classic, but on A770 512 EU the
        // classic kernel's redundant-K/V parallel warps win (65 vs 59 ms for
        // the 10 attention layers of a 992-token chunk), so A770 defaults off.
        // PF_Q4_ATTN_G8 overrides either way.
        int attn_g8_pf;
        int attn_combine_fast;
        int qk_norm_split;
        int attn_nsp_depth;
        // MTP-verify grouped-int8 GEMV subgroup width (8 or 16).  SG=16 splits
        // each 32-value group across two lanes (16 B each) and halves the
        // work-group's column block, doubling resident warps for the low-row
        // shapes.  Bit-identical to SG=8 (same integer per-group dot, same
        // group order per effective lane, same 8-lane reduction tree; the GDN
        // pre RMS norm keeps the SG=8 chunk partition), pinned by a unit
        // assertion.  MEASURED on A770 (interleaved isolated A/B: gdn pre
        // 93.6->86.2 us, wo 50.0->41.4 us, qkv 76.5->73.0 us).  8 (old path)
        // INHERITED on other cards.
        int verify_sg;
        // Signed-dp4a + direct g-major scale reads + no xs plane inside the
        // grouped-int8 warp-split GEMV paths (W2/W4/DN16 and the generic
        // fallback when fast).  Bit-identical integer/fp accumulation order;
        // A770 full decode A/B (on top of hc_combine_wg 1024, depth 512 tg32):
        // 22.9 -> 22.7-22.9 ms/token (neutral-to-gain, within 0.2 ms noise),
        // hashes unchanged, unit-tested bit-exact vs the non-fast reference.
        int i8q_fast;
        // Signed-dp4a warp-split HC down GEMV (same geometry/order; drops the
        // 0x80 XOR + activation-sum plane).
        int i8q_hcdn_vs;
        // Precompute the per-head GDN beta/alpha coefficients once per layer in
        // the conv launch and reuse them in the decode recurrence kernel.
        int gdn_precomp;
        // Copy the small per-step step_info to device memory once per device
        // per forward so mixer/GDN/attention work-groups do not read it over
        // PCIe from host USM.
        int device_info;
        // Fuse the GDN decode causal conv + window shift (and the per-head
        // beta/alpha coefficient precompute) into the QKV/wgate/beta/alpha
        // grouped-int8 GEMV row epilogue, deferring the q/k L2 norm to the
        // decode recurrence kernel.  Bit-exact; plain single-row decode only.
        int gdn_conv_gemv_fuse;
        // Fused decode HC combine+norm produces the quantized activation for
        // a following prequantized HC-down kernel (removes the per-WG
        // activation quantizer from the signed-dp4a down GEMV; bit-identical).
        // MEASURED on A770 35B decode; 1024-thread work-groups only.
        int hc_combine_quant;
        // Stage the HC-down f16 weight scales (g-major [ng][N]) coalesced in
        // SLM instead of one cache line per lane across g.  Bit-identical.
        int hcdn_meta;
        // Distributed-finalize HC down: each of the four K-split warps forms
        // its two float terms (from a row-major transposed f16 scale table
        // [N][NG]) and warp 0 sums the 8 terms per lane in the original order.
        // Bit-identical to the one-warp finalize; needs the 1024-thread
        // work-group, so Iris Xe keeps the baseline path.  Measured on A770.
        int hcdn_dist;
        // Compile-time single-token trip count for the decode GDN recurrence:
        // the runtime-trip loop keeps the state live across the loop back-edge
        // and measures 2x.  Bit-identical.
        int gdn_single;
        // Preconvert the Q8_0 HC inject weights to an exact-order F32 store at
        // setup and use it in the fused HC tail (bit-identical to the raw Q8_0
        // inject path; removes the per-block f16 decode/byte loads that made
        // the inject WGs the kernel's latency tail).
        int hc_inj_f32;
        // Persistent-grid embed lookup (bit-identical): a fixed wgs*256 grid
        // loops over the device-declared active rows/elements instead of
        // scheduling kMaxB*kMaxT*n_sb*256 work-items for every decode token.
        int embed_persist;
        // Round-10 qwen4exp decode: compile-time q/k-norm branch in the shared
        // GDN recurrence (bit-identical; A770 23.4 -> 18.8 us/layer), beta/alpha
        // heads folded onto the first main work-groups of the fused GDN
        // qkv+conv GEMV (bit-identical; A770 82.6 -> 79.3 us/layer), the 35B
        // gated-norm+ssm_out geometry specialised (bit-identical; 32.6 -> 31.7
        // us/layer), and the persistent-grid fast grouped-int8 GEMV (bit-
        // identical; attention qkv 68.1 -> 64.0 us/layer).  Measured on the
        // A770, INHERITED on the other cards.
        int gdn_norm_spec;
        int gdn_conv_beta_early;
        int gn_gemv_spec;
        int gemv_persist;
        // Round-11 occupancy-guided decode defaults.  gemv_persist_wgs is the
        // persistent fast-GEMV grid size for a 1024-thread work-group (RB=32;
        // doubled for RB=16); 0 keeps the old compute_units/4 formula on a card
        // that has not been measured.  A770: 32 (one 1024-thread WG per Xe
        // core; attention qkv 65.4 -> 57.9 us/layer, >=4096-row shapes only).
        int gemv_persist_wgs;
        // Persistent GDN conv+qkv GEMV grid size (0 = non-persistent; A770 64:
        // 80.5 -> 77.0 us/layer, 334 -> 349 GB/s; phase 1 runs 64 vs 384 times).
        int gdn_conv_persist_wgs;
        // Round-12 cooperative HC sublayer: fuse HC combine+norm+quant (when
        // hc_coop_combine), down+silu and up+mix+inject into one persistent
        // 32x1024 grid with device-scope grid barriers (240 -> 80 kernel
        // launches/token; bit-identical).  Requires the 1024-thread geometry
        // and the distributed-exact HC down scale table; PF_Q4_HC_COOP /
        // PF_Q4_HC_COOP_COMBINE override.  Enabled on the A770 where the grid
        // and headroom were measured; 0 (unmeasured) on other cards.
        int hc_coop;
        int hc_coop_combine;
        // Round-12 GDN decode mega-kernel: one persistent launch for
        // qkv/wgate/beta/alpha+conv -> recurrence -> gated_norm+quant+ssm_out
        // using a device-wide barrier.  gdn_mega is the per-card enable
        // (bit-exact, 35B geometry only); gdn_mega_wgs is the resident grid
        // default for that barrier (0 = unmeasured/off; A770 64 = 2 WGs per Xe
        // core).  Measured neutral/slightly slower than the three-launch
        // stream (docs/PERFORMANCE.md §17), so the A770 default is 0 and
        // PF_Q4_GDN_MEGA=1 opts in.  A grid above the ~128 resident-WG
        // ceiling would deadlock the barrier, so an unmeasured card keeps both
        // fields zero and falls back to the three-launch path.
        int gdn_mega;
        int gdn_mega_wgs;
        // Round-12 qwen4exp decode: fold the shared expert's gate/up + gate
        // dot into the router-logits launch (extra 256-thread work-groups) and
        // the shared down projection into the router selection launch (extra
        // work-groups hidden under the single selection WG).  Bit-identical
        // arithmetic per output row; env PF_Q4_ROUTER_FUSE overrides.  Measured
        // on the A770; 0 on the other cards until swept.
        int router_fuse;
        // Round-12 PLE decode epilogue: one 256-thread work-group per stream
        // runs gate -> gated-norm -> conv-residual with the current token's
        // gated/normed rows kept in SLM (same reductions/order, bit-identical
        // to the three kernels; saves 2 launches and two host-USM reads).
        // Measured on the A770; 0 on the other cards until swept.
        int ple_fuse;
        // Round-12 persistent grid for the bit-exact BF16 PLE projection
        // (rows_key + rows_val rows): one persistent 256-thread work-group
        // grid loops row tiles; A770 512 WGs (probe 0.240 ->0.201 ms, 42 MB),
        // 0 keeps the original one-tile-per-WG grid.
        int ple_gemv_wgs;
        // MTP-verify M-row HC tail: quantize lo + up GEMV (4 streams) + stream
        // mix + F32 inject in one launch, plus the prequantized combine+norm+
        // quant prologue for hc_down.  MEASURED on A770 (M=5, per sublayer):
        // fused tail 15.8 us vs up 12.6 + inject_mix 6.9 + lo quantizer;
        // quantized activation arithmetic is identical, only float group-sum
        // order moves.  0 keeps the per-launch path.  Env PF_Q4_VFY_HC_UP.
        int vfy_hc_up;
    } decode;
};

// ---------------------------------------------------------------------------
// The registry.  A card contributes exactly ONE `device_entry`, defined in its
// own translation unit under src/device/profiles/, holding its key, its values
// and its own matcher -- so "how is this GPU recognised" lives with the card it
// recognises, not in a central switch.
// ---------------------------------------------------------------------------
struct device_entry {
    const char * key;                                          // explicit
    const profile * prof;                                      // that card's values
    bool (*matches)(const std::string & device_name);          // that card's matcher
};

// The registered cards, in match order: the first entry whose matcher accepts the
// device name wins, so a broad matcher belongs after any specific one.  Adding a
// card = one file under src/device/profiles/ + one row here.
extern const device_entry *const kDevices[];
extern const int kNumDevices;

// The loud fallback for a card nobody claims: key "unknown", hardware facts at 0
// (so a derived quantity that divides by the EU count is obviously wrong rather
// than plausibly right), and every tuning a copy of arc_a770's.
const profile & unknown_profile();

// The profile for the GPU we are running on, chosen once from the SYCL device
// name and cached for the process.  `PF_DEVICE_PROFILE=<key>` forces one;
// `PF_DEVICE_INFO=1` prints the resolved profile and its provenance.
//
// Prefer for_queue() in anything that is handed a queue: active() is
// process-wide, so it silently applies the first GPU's tuning to a second one.
const profile & active();

// The profile of the device behind `q`, cached per device identity (SYCL's
// device operator== compares handles, so the lookup is a pointer compare and
// not the get_devices() enumeration that cost 3.2 ms per launch).  A kernel
// launcher must use this, not active(), or a heterogeneous --layer-map runs
// every card with the first card's tuning.
const profile & for_queue(const sycl::queue & q);

// Work-group width clamp against one specific device.  The device limit is a
// hardware fact and cannot change over a run, but querying it is not free
// (`device::get_devices()` measured 3.2 ms per call: 210 ms of host time in one
// MTP verify pass, invisible in the graphed decode because the graph records the
// launch once), so it is cached per device alongside the profile.
int wg_clamped_for_queue(const sycl::queue & q, int want);

// Does THIS queue's device have the XMX / DPAS unit?  Queried from the driver's
// advertised extensions, with the card's profile as the fallback.  A launcher that
// would emit a DPAS intrinsic MUST gate on this: on Xe-LP (Iris Xe) IGC refuses
// llvm.genx.dpas2 outright, so the failure is a JIT error on the first launch, not
// a slow path.  Per-queue rather than per-process, because a --layer-map may span
// two different microarchitectures and each must answer for itself.
bool has_dpas_for_queue(const sycl::queue & q);
bool has_dpas(const sycl::device & d);

// The "env overrides a profile default" pattern, per device.
//
// Nearly every tuning is `env ? atoi(env) : active().shape.x`, and the old form
// of that - a function-local `static const` initialised from a profile value -
// silently pins the whole process to whichever card resolved first.  These two
// helpers make the correct shape the only one that is convenient: the env is the
// same on every card so it is read once, the default is read per call from the
// queue's own device (a pointer compare through for_queue, not a driver query).
// Returns `profile_default` when the env is unset or parses to 0.
int profile_int(const sycl::queue & q, const char * env_name, int profile_default);
// `env=0` wins over a true default, anything else lets the default stand.
bool profile_flag(const sycl::queue & q, const char * env_name, bool profile_default);

// Resolve from a SYCL device name without touching any device state, by asking
// each registered card's own matcher.
const profile & for_name(const std::string & device_name);

// Why a set of GPUs cannot share one profile, if it cannot.
//
// active() resolves once per process from the *first* GPU and wg_clamped() caches
// that card's max_work_group_size, so every launch - on every card - reads the
// first card's tuning.  A heterogeneous --layer-map therefore does not merely
// run the second card with the wrong occupancy/SLM budget/split rows: it can
// launch a work-group the second card cannot accept (the A770 takes 1024
// threads, the Iris Xe only 512), which is a hard launch failure rather than a
// slowdown.  So the split is refused rather than silently mis-tuned.
//
// Pure over device names, so a test can drive it without two cards in the box.
struct profile_split {
    bool homogeneous = true;
    std::string first_name, first_key;
    std::string other_name, other_key; // the first device that disagrees
};
profile_split check_profiles_homogeneous(const std::vector<std::string> & device_names);

// The banner.  A shared helper so the auto-detect path and a forced
// PF_DEVICE_PROFILE both report themselves; returning early from the forced
// branch used to skip this, which made a forced profile look like it had not
// been applied.
void report(const profile & p, const char * how, bool warn_unknown = true);

// Clamp a work-group width to what the device actually accepts.  This is what
// makes a profile safe on a card nobody claims: the profile supplies the *wanted*
// width (a tuning) and this subtracts the hardware limit, so an unprofiled card
// gets a smaller kernel rather than a launch failure.
int wg_clamped(int want);

} // namespace si::dev