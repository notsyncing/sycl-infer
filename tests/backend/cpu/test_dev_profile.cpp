// Device-profile homogeneity (check_profiles_homogeneous).  Hermetic: no GPU.
//
// Why this check exists: active() resolves one profile per process from the
// *first* GPU, and wg_clamped() caches that card's max_work_group_size, so every
// launch - on every card - reads the first card's tuning.  A heterogeneous
// --layer-map therefore mis-tunes the second card, and can launch a work-group
// it cannot accept (the A770 allows 1024 threads, the Iris Xe only 512), which
// is a launch failure rather than a slowdown.  The pure helper is driven here
// with synthetic device names so the logic is covered without two cards.
#include <cstdio>
#include <string>
#include <vector>

#include "device/device_profile.h"
#include "device/h2d_probe.h"

using namespace si;

static int g_fail = 0;

static void homogeneous(const char * what, const std::vector<std::string> & names, const char * expect_key) {
    const dev::profile_split s = dev::check_profiles_homogeneous(names);
    if (!s.homogeneous) {
        fprintf(stderr, "FAIL %s: expected homogeneous, got '%s' vs '%s'\n", what, s.first_key.c_str(),
                s.other_key.c_str());
        g_fail++;
        return;
    }
    if (std::string(s.first_key) != expect_key) {
        fprintf(stderr, "FAIL %s: expected profile '%s', got '%s'\n", what, expect_key, s.first_key.c_str());
        g_fail++;
        return;
    }
    printf("  homogeneous %-38s -> %s\n", what, s.first_key.c_str());
}

static void heterogeneous(const char * what, const std::vector<std::string> & names, const char * expect_first,
                          const char * expect_other) {
    const dev::profile_split s = dev::check_profiles_homogeneous(names);
    if (s.homogeneous) {
        fprintf(stderr, "FAIL %s: expected a split, got homogeneous '%s'\n", what, s.first_key.c_str());
        g_fail++;
        return;
    }
    if (s.first_key != expect_first || s.other_key != expect_other) {
        fprintf(stderr, "FAIL %s: expected '%s' vs '%s', got '%s' vs '%s'\n", what, expect_first, expect_other,
                s.first_key.c_str(), s.other_key.c_str());
        g_fail++;
        return;
    }
    // the message has to name both cards, or an operator cannot act on it
    if (s.first_name.empty() || s.other_name.empty()) {
        fprintf(stderr, "FAIL %s: the split does not name the devices\n", what);
        g_fail++;
        return;
    }
    printf("  SPLIT      %-38s -> '%s' vs '%s'\n", what, s.first_key.c_str(), s.other_key.c_str());
}

static void expect_int(const char * what, int got, int want) {
    if (got != want) {
        fprintf(stderr, "FAIL %s: expected %d, got %d\n", what, want, got);
        g_fail++;
        return;
    }
    printf("  value      %-38s -> %d\n", what, got);
}

// The narrowed device-profile fields (moe.* and the three GEMV shape gates).
// They are pinned here for the same reason the split/shape groups are pinned in
// the card files: a field that silently keeps a literal at its use site reads
// as "the profile decided", and a card that omits one gets the compiler's zero.
static void profile_values(const char * who, const dev::profile & p, int row_gemv = 0, int tiled = 0,
                           int gu_tile = 0, int dn_tile = 128, int qfuse = 0, int vit_tile = 70,
                           int grp_bn = 64, int q5_dp4a = 0, int q5_bm = 32, int q5_bn = 256, int q6_dp4a = 0, int u4_fuse = 0, int dpas_expert = 0, int tiled_wide = 0, int ple_device = 1,
                           int desc_ring = 1, int trust_free_mem = 1, int u4_bank = 1, int vfy_hc = 0,
                           int vfy_gu = 0, int vfy_dn = 0) {
    expect_int((std::string(who) + " moe.cfg_gate").c_str(), p.moe.cfg_gate, 43);
    expect_int((std::string(who) + " moe.cfg_down").c_str(), p.moe.cfg_down, 43);
    // 0 is the measured value: "auto" picks one row per expert for a
    // single-token decode and two for a batched one.
    expect_int((std::string(who) + " moe.cfg_dec").c_str(), p.moe.cfg_dec, 0);
    expect_int((std::string(who) + " moe.cfg_dec_multi").c_str(), p.moe.cfg_dec_multi, 62);
    expect_int((std::string(who) + " moe.flat").c_str(), p.moe.flat, 1);
    expect_int((std::string(who) + " moe.flat_dec").c_str(), p.moe.flat_dec, 0);
    expect_int((std::string(who) + " moe.dp4a").c_str(), p.moe.dp4a, 1);
    expect_int((std::string(who) + " moe.dp4a_dec").c_str(), p.moe.dp4a_dec, 1);
    expect_int((std::string(who) + " moe.upload_ring").c_str(), p.moe.upload_ring, 32);
    expect_int((std::string(who) + " moe.pf_wmin").c_str(), p.moe.pf_wmin, 24);
    expect_int((std::string(who) + " moe.row_gemv").c_str(), p.moe.row_gemv, row_gemv);
    expect_int((std::string(who) + " moe.tiled").c_str(), p.moe.tiled, tiled);
    expect_int((std::string(who) + " moe.gu_tile").c_str(), p.moe.gu_tile, gu_tile);
    expect_int((std::string(who) + " moe.dn_tile").c_str(), p.moe.dn_tile, dn_tile);
    expect_int((std::string(who) + " moe.w4_qfuse").c_str(), p.moe.w4_qfuse, qfuse);
    expect_int((std::string(who) + " moe.grp_bn").c_str(), p.moe.grp_bn, grp_bn);
    expect_int((std::string(who) + " moe.q5_dp4a").c_str(), p.moe.q5_dp4a, q5_dp4a);
    expect_int((std::string(who) + " moe.q5_dp4a_bm").c_str(), p.moe.q5_dp4a_bm, q5_bm);
    expect_int((std::string(who) + " moe.q5_dp4a_bn").c_str(), p.moe.q5_dp4a_bn, q5_bn);
    expect_int((std::string(who) + " moe.q6_dp4a").c_str(), p.moe.q6_dp4a, q6_dp4a);
    expect_int((std::string(who) + " moe.u4_fuse").c_str(), p.moe.u4_fuse, u4_fuse);
    expect_int((std::string(who) + " moe.dpas_expert").c_str(), p.moe.dpas_expert, dpas_expert);
    expect_int((std::string(who) + " moe.dpas_ocl").c_str(), p.moe.dpas_ocl,
               std::string(who) == "arc_a770" ? 1 : 0);
    expect_int((std::string(who) + " moe.tiled_wide").c_str(), p.moe.tiled_wide, tiled_wide);
    expect_int((std::string(who) + " caps.ple_device").c_str(), p.caps.ple_device, ple_device);
    expect_int((std::string(who) + " caps.desc_ring").c_str(), p.caps.desc_ring, desc_ring);
    expect_int((std::string(who) + " caps.trust_free_mem").c_str(), p.caps.trust_free_mem, trust_free_mem);
    expect_int((std::string(who) + " caps.u4_bank").c_str(), p.caps.u4_bank, u4_bank);
    expect_int((std::string(who) + " shape.w4_rows_per_wg").c_str(), p.shape.w4_rows_per_wg, 16);
    expect_int((std::string(who) + " shape.q8_rows").c_str(), p.shape.q8_rows, 512);
    expect_int((std::string(who) + " shape.f32_rows").c_str(), p.shape.f32_rows, 128);
    expect_int((std::string(who) + " shape.nat_gemm_apad").c_str(), p.shape.nat_gemm_apad, 32);
    // The vision tile is a launch capability as well as a tuning: 70 uses a
    // 1024-thread work-group, which an Iris Xe cannot launch, so its row says 0.
    expect_int((std::string(who) + " attn.vit_tile").c_str(), p.attn.vit_tile, vit_tile);
    expect_int((std::string(who) + " attn.xmx_gather_q").c_str(), p.attn.xmx_gather_q, 8);
    expect_int((std::string(who) + " attn.dflash_slices").c_str(), p.attn.dflash_slices, 8);
    expect_int((std::string(who) + " attn.kv_rot").c_str(), p.attn.kv_rot, 1);
    // Invariants a card file cannot express: only 8/16/32 are instantiated for
    // the native-weight GEMV, and a ring/workspace of 0 would disable a path
    // rather than tune it.
    if (p.shape.w4_rows_per_wg != 8 && p.shape.w4_rows_per_wg != 16 && p.shape.w4_rows_per_wg != 32) {
        fprintf(stderr, "FAIL %s shape.w4_rows_per_wg=%d is not an instantiated tile\n", who,
                p.shape.w4_rows_per_wg);
        g_fail++;
    }
    if (p.moe.upload_ring <= 0 || p.moe.pf_wmin < 1) {
        fprintf(stderr, "FAIL %s moe ring/workspace must be positive (ring=%d wmin=%d)\n", who,
                p.moe.upload_ring, p.moe.pf_wmin);
        g_fail++;
    }
    expect_int((std::string(who) + " decode.vfy_hc_up").c_str(), p.decode.vfy_hc_up, vfy_hc);
    expect_int((std::string(who) + " shape.vfy_shared_gu_nc").c_str(), p.shape.vfy_shared_gu_nc, vfy_gu);
    expect_int((std::string(who) + " shape.vfy_shared_dn_nc").c_str(), p.shape.vfy_shared_dn_nc, vfy_dn);
}

// Round-6 decode profile fields: geometry is per-card (Iris has 512-thread WGs)
// while the measured feature defaults are pinned for every card.
static void decode_profile_values(const char * who, const dev::profile & p, int fast_rb, int w2_rb, int w4_rb,
                                  int dn_rb, int hc_wg, int hc_cq, int nsp_div, int gemv_wgs, int gconv_wgs,
                                  int guq_wg = 512, int coop_wgs = 32, int coop = 1, int coop_comb = 1,
                                  int mega = 0, int mega_wgs = 0) {
    expect_int((std::string(who) + " shape.i8q_fast_rb").c_str(), p.shape.i8q_fast_rb, fast_rb);
    expect_int((std::string(who) + " shape.i8q_w2_rb").c_str(), p.shape.i8q_w2_rb, w2_rb);
    expect_int((std::string(who) + " shape.i8q_w4_rb").c_str(), p.shape.i8q_w4_rb, w4_rb);
    expect_int((std::string(who) + " shape.i8q_dn_rb").c_str(), p.shape.i8q_dn_rb, dn_rb);
    expect_int((std::string(who) + " shape.i8q_w2_min_rows").c_str(), p.shape.i8q_w2_min_rows, 256);
    expect_int((std::string(who) + " shape.i8q_w2_max_rows").c_str(), p.shape.i8q_w2_max_rows, 2048);
    expect_int((std::string(who) + " shape.i8q_w4_min_rows").c_str(), p.shape.i8q_w4_min_rows, 16);
    expect_int((std::string(who) + " shape.i8q_w4_max_rows").c_str(), p.shape.i8q_w4_max_rows, 256);
    expect_int((std::string(who) + " shape.i8q_dn_max_rows").c_str(), p.shape.i8q_dn_max_rows, 4096);
    expect_int((std::string(who) + " attn.dec_nsp_min").c_str(), p.attn.dec_nsp_min, 16);
    expect_int((std::string(who) + " attn.dec_nsp_depth_base").c_str(), p.attn.dec_nsp_depth_base, 16);
    expect_int((std::string(who) + " attn.dec_nsp_depth_div").c_str(), p.attn.dec_nsp_depth_div, nsp_div);
    expect_int((std::string(who) + " attn.combine_loaders_max").c_str(), p.attn.combine_loaders_max, 16);
    // QSA sparse decode: A770 measured nsp 96 and single-WG top-k through 8192
    // pools; the other cards leave both at the legacy EU-derived/parallel form.
    const bool is_a770 = std::string(who) == "arc_a770";
    expect_int((std::string(who) + " attn.qsa_dec_nsp").c_str(), p.attn.qsa_dec_nsp, is_a770 ? 96 : 0);
    expect_int((std::string(who) + " attn.qsa_topk_single_max_pools").c_str(),
               p.attn.qsa_topk_single_max_pools, is_a770 ? 32768 : 0);
    expect_int((std::string(who) + " attn.qsa_i8_dp4a").c_str(), p.attn.qsa_i8_dp4a, is_a770 ? 1 : 0);
    expect_int((std::string(who) + " attn.qsa_i4_dpas").c_str(), p.attn.qsa_i4_dpas, is_a770 ? 1 : 0);
    expect_int((std::string(who) + " attn.qsa_i4_hpt").c_str(), p.attn.qsa_i4_hpt, is_a770 ? 2 : 1);
    expect_int((std::string(who) + " attn.qsa_i4_v2").c_str(), p.attn.qsa_i4_v2, 0);
    expect_int((std::string(who) + " attn.qsa_score_p").c_str(), p.attn.qsa_score_p, is_a770 ? 32 : 64);
    expect_int((std::string(who) + " moe.down_hoist").c_str(), p.moe.down_hoist, 1);
    expect_int((std::string(who) + " moe.rt_rank").c_str(), p.moe.rt_rank, 1);
    expect_int((std::string(who) + " moe.rt_rank_max_experts").c_str(), p.moe.rt_rank_max_experts, 256);
    expect_int((std::string(who) + " moe.rt_rank_max_k").c_str(), p.moe.rt_rank_max_k, 8);
    expect_int((std::string(who) + " moe.rt_csrpar").c_str(), p.moe.rt_csrpar, 1);
    expect_int((std::string(who) + " moe.rt_fast2").c_str(), p.moe.rt_fast2, 1);
    expect_int((std::string(who) + " moe.down_tail").c_str(), p.moe.down_tail, 1);
    expect_int((std::string(who) + " moe.gu_siluq_wg").c_str(), p.moe.gu_siluq_wg, guq_wg);
    expect_int((std::string(who) + " moe.guq5_hload").c_str(), p.moe.guq5_hload, 1);
    expect_int((std::string(who) + " moe.vfy_gu_ord").c_str(), p.moe.vfy_gu_ord,
               std::string(who) == "arc_a770" ? 1 : 0);
    expect_int((std::string(who) + " decode.i8q_w2").c_str(), p.decode.i8q_w2, 1);
    expect_int((std::string(who) + " decode.i8q_w4").c_str(), p.decode.i8q_w4, 1);
    expect_int((std::string(who) + " decode.i8q_dn").c_str(), p.decode.i8q_dn, 1);
    expect_int((std::string(who) + " decode.mixer_gemv_fast").c_str(), p.decode.mixer_gemv_fast, 1);
    expect_int((std::string(who) + " decode.gn_gemv_fast").c_str(), p.decode.gn_gemv_fast, 1);
    expect_int((std::string(who) + " decode.hcn_fast").c_str(), p.decode.hcn_fast, 1);
    expect_int((std::string(who) + " decode.argmax_unroll").c_str(), p.decode.argmax_unroll, 1);
    expect_int((std::string(who) + " decode.argmax_unroll_n").c_str(), p.decode.argmax_unroll_n, 8);
    expect_int((std::string(who) + " decode.gdn_conv_wg4").c_str(), p.decode.gdn_conv_wg4, 1);
    expect_int((std::string(who) + " decode.gdn_shared_qk").c_str(), p.decode.gdn_shared_qk, 1);
    expect_int((std::string(who) + " decode.gdn_pf_shared").c_str(), p.decode.gdn_pf_shared,
               std::string(who) == "arc_a770" ? 1 : 0);
    expect_int((std::string(who) + " decode.attn_g8_pf").c_str(), p.decode.attn_g8_pf,
               std::string(who) == "iris_xe" ? 1 : 0);
    expect_int((std::string(who) + " decode.attn_combine_fast").c_str(), p.decode.attn_combine_fast, 1);
    expect_int((std::string(who) + " decode.qk_norm_split").c_str(), p.decode.qk_norm_split, 1);
    expect_int((std::string(who) + " decode.attn_nsp_depth").c_str(), p.decode.attn_nsp_depth, 1);
    expect_int((std::string(who) + " decode.verify_sg").c_str(), p.decode.verify_sg,
               std::string(who) == "arc_a770" ? 16 : 8);
    expect_int((std::string(who) + " decode.i8q_fast").c_str(), p.decode.i8q_fast, 1);
    expect_int((std::string(who) + " shape.hc_combine_wg").c_str(), p.shape.hc_combine_wg, hc_wg);
    expect_int((std::string(who) + " shape.embed_wgs").c_str(), p.shape.embed_wgs, 128);
    expect_int((std::string(who) + " shape.hc_coop_wgs").c_str(), p.shape.hc_coop_wgs, coop_wgs);
    expect_int((std::string(who) + " shape.i8q_w2_tiles").c_str(), p.shape.i8q_w2_tiles, 1);
    expect_int((std::string(who) + " shape.i8q_w4_tiles").c_str(), p.shape.i8q_w4_tiles, 1);
    expect_int((std::string(who) + " shape.i8q_dn_tiles").c_str(), p.shape.i8q_dn_tiles, 1);
    expect_int((std::string(who) + " decode.i8q_hcdn_vs").c_str(), p.decode.i8q_hcdn_vs, 1);
    expect_int((std::string(who) + " decode.gdn_precomp").c_str(), p.decode.gdn_precomp, 1);
    expect_int((std::string(who) + " decode.device_info").c_str(), p.decode.device_info, 1);
    expect_int((std::string(who) + " decode.gdn_conv_gemv_fuse").c_str(), p.decode.gdn_conv_gemv_fuse, 1);
    expect_int((std::string(who) + " decode.hc_combine_quant").c_str(), p.decode.hc_combine_quant, hc_cq);
    expect_int((std::string(who) + " decode.hcdn_meta").c_str(), p.decode.hcdn_meta, 1);
    expect_int((std::string(who) + " decode.hcdn_dist").c_str(), p.decode.hcdn_dist, hc_cq);
    expect_int((std::string(who) + " decode.gdn_single").c_str(), p.decode.gdn_single, 1);
    expect_int((std::string(who) + " decode.hc_inj_f32").c_str(), p.decode.hc_inj_f32, 1);
    expect_int((std::string(who) + " decode.embed_persist").c_str(), p.decode.embed_persist, 1);
    expect_int((std::string(who) + " decode.gdn_norm_spec").c_str(), p.decode.gdn_norm_spec, 1);
    expect_int((std::string(who) + " decode.gdn_conv_beta_early").c_str(), p.decode.gdn_conv_beta_early, 1);
    expect_int((std::string(who) + " decode.gn_gemv_spec").c_str(), p.decode.gn_gemv_spec, 1);
    expect_int((std::string(who) + " decode.gemv_persist").c_str(), p.decode.gemv_persist, 1);
    expect_int((std::string(who) + " decode.gemv_persist_wgs").c_str(), p.decode.gemv_persist_wgs, gemv_wgs);
    expect_int((std::string(who) + " decode.hc_coop").c_str(), p.decode.hc_coop, coop);
    expect_int((std::string(who) + " decode.hc_coop_combine").c_str(), p.decode.hc_coop_combine, coop_comb);
    expect_int((std::string(who) + " decode.gdn_conv_persist_wgs").c_str(), p.decode.gdn_conv_persist_wgs,
               gconv_wgs);
    expect_int((std::string(who) + " decode.gdn_mega").c_str(), p.decode.gdn_mega, mega);
    expect_int((std::string(who) + " decode.gdn_mega_wgs").c_str(), p.decode.gdn_mega_wgs, mega_wgs);
    expect_int((std::string(who) + " decode.router_fuse").c_str(), p.decode.router_fuse, hc_cq);
    expect_int((std::string(who) + " decode.ple_fuse").c_str(), p.decode.ple_fuse, hc_cq);
    expect_int((std::string(who) + " decode.ple_gemv_wgs").c_str(), p.decode.ple_gemv_wgs, hc_cq ? 512 : 0);
    if (p.shape.i8q_fast_rb != 16 && p.shape.i8q_fast_rb != 32) {
        fprintf(stderr, "FAIL %s shape.i8q_fast_rb=%d is not an instantiated tile\n", who, p.shape.i8q_fast_rb);
        g_fail++;
    }
    if (p.shape.i8q_w2_rb != 0 && p.shape.i8q_w2_rb != 8 && p.shape.i8q_w2_rb != 16) {
        fprintf(stderr, "FAIL %s shape.i8q_w2_rb=%d is not supported\n", who, p.shape.i8q_w2_rb);
        g_fail++;
    }
    if (p.shape.i8q_w4_rb != 0 && p.shape.i8q_w4_rb != 8) {
        fprintf(stderr, "FAIL %s shape.i8q_w4_rb=%d is not supported\n", who, p.shape.i8q_w4_rb);
        g_fail++;
    }
    if (p.shape.i8q_dn_rb != 0 && p.shape.i8q_dn_rb != 16 && p.shape.i8q_dn_rb != 32) {
        fprintf(stderr, "FAIL %s shape.i8q_dn_rb=%d is not supported\n", who, p.shape.i8q_dn_rb);
        g_fail++;
    }
}
int main() {
    printf("check_profiles_homogeneous\n");
    // The names the two shipped profiles match.
    const std::string a770 = "Intel(R) Arc(TM) A770 Graphics";
    const std::string iris = "Intel(R) Iris(R) Xe Graphics";
    // Lunar Lake reports no SKU.  This name must NOT resolve to arc_a770: the
    // A770 matcher matches any "Arc", and a SKU-less Xe2 part is a different
    // microarchitecture with a quarter of the bandwidth.
    const std::string arc140v = "Intel(R) Arc(TM) Graphics";

    homogeneous("empty list", {}, "");
    homogeneous("one A770", {a770}, "arc_a770");
    homogeneous("two identical A770s", {a770, a770}, "arc_a770");
    homogeneous("three identical A770s", {a770, a770, a770}, "arc_a770");
    homogeneous("two Iris Xe", {iris, iris}, "iris_xe");
    homogeneous("one Arc 140V", {arc140v}, "arc_140v");
    heterogeneous("A770 + Arc 140V", {a770, arc140v}, "arc_a770", "arc_140v");
    heterogeneous("Iris Xe + Arc 140V", {iris, arc140v}, "iris_xe", "arc_140v");

    // The case that matters: the two shipped cards have different work-group
    // limits (1024 vs 512), so a split across them cannot be launched safely.
    heterogeneous("A770 + Iris Xe", {a770, iris}, "arc_a770", "iris_xe");
    heterogeneous("Iris Xe + A770 (order)", {iris, a770}, "iris_xe", "arc_a770");
    // The disagreement may be anywhere in the list, not just position 1.
    heterogeneous("A770, A770, Iris Xe", {a770, a770, iris}, "arc_a770", "iris_xe");

    // An unprofiled card resolves to "unknown"; two of those are homogeneous
    // (same wrong-but-consistent tuning), and they differ from a real card.
    heterogeneous("A770 + unknown card", {a770, "Some Future GPU"}, "arc_a770", "unknown");
    homogeneous("two unknown cards", {"Future GPU A", "Future GPU B"}, "unknown");

    printf("profile values (moe.* and the GEMV shape gates)\n");
    profile_values("arc_a770", dev::for_name(a770), 0, 1, 0, 128, 0, 70, 64, 1, 64, 128, 1, 1, 0, 0, 1, 1, 1, 1, 1, 8, 32);
    // The Iris profile inherits these from the A770 and SAYS SO in its
    // provenance; the values still have to be present and identical, because a
    // missing field is a zero tile, not "unmeasured".  Its caps.* are inherited
    // 1; no DPAS unit and no Xe2 wide tile.
    profile_values("iris_xe", dev::for_name(iris), 0, 0, 0, 128, 0, 0, 128, 0, 32, 256, 0, 0, 0, 0, 1, 1, 1, 1);
    // Xe2 is the one card that turns on the warp-per-row expert GEMV, the XMX
    // DPAS expert path and the wide tiled gate/up tile, and the one card whose
    // caps.* workarounds are all off (device-PLE fault, descriptor-ring race,
    // unreliable free-memory query, u4 bank regression/graph hang).  Every
    // other field is inherited, so it must still agree.
    profile_values("arc_140v", dev::for_name(arc140v), 1, 1, 32, 96, 1, 70, 128, 0, 32, 256, 0, 0, 1, 1, 0, 0, 0, 0);
    // The unclaimed card is a copy of the A770 row, new fields included.
    profile_values("unknown", dev::unknown_profile(), 0, 1, 0, 128, 0, 70, 64, 0, 32, 256, 0, 0, 0, 0, 1, 1, 1, 1);
    printf("round-6 decode profile fields\n");
    decode_profile_values("arc_a770", dev::for_name(a770), 32, 16, 8, 16, 1024, 1, 50, 32, 128, 1024, 32, 0, 1, 0, 64);
    decode_profile_values("iris_xe", dev::for_name(iris), 16, 8, 0, 16, 512, 0, 64, 0, 0, 512, 0, 0, 0, 0, 0);
    decode_profile_values("arc_140v", dev::for_name(arc140v), 32, 16, 8, 16, 1024, 0, 64, 0, 0, 512, 0, 0, 0, 0, 0);
    decode_profile_values("unknown", dev::unknown_profile(), 32, 16, 8, 16, 1024, 1, 50, 32, 128, 1024, 0, 0, 0, 0, 0);
    // ...with its hardware facts zeroed, so a derived quantity cannot look
    // plausibly right on a card nobody profiled.
    if (dev::unknown_profile().hw.compute_units != 0 || dev::unknown_profile().hw.has_dpas != -1) {
        fprintf(stderr, "FAIL unknown profile must zero its hardware facts and leave DPAS unasked\n");
        g_fail++;
    }

    printf("link-aware expert-slot split\n");
    {
        // Approximate 104 GiB qwen4exp geometry: 48 layers, 16 GiB cards,
        // ~0.110 GiB dense and ~3 MiB per expert slot per layer.  Measured
        // A770 H2D is ~5.1 GB/s on the slow link and ~9.8 GB/s on the fast one.
        const double GiB = 1024.0 * 1024.0 * 1024.0;
        const double dense = 0.1104 * GiB;
        const double slot = 2.988 * 1024.0 * 1024.0;
        const double mem = 16.0 * GiB;
        const int slow0 = dev::link_skew_layer_split(48, 24, 5.13, 9.78, dense, slot, mem, mem);
        const int slow1 = dev::link_skew_layer_split(48, 24, 9.78, 5.13, dense, slot, mem, mem);
        // gpu.0 (slow) must own fewer layers, and the result is symmetric.
        if (slow0 < 14 || slow0 >= 24) {
            fprintf(stderr, "FAIL slow gpu.0 split %d is not in the expected [14,24) range\n", slow0);
            g_fail++;
        } else {
            printf("  value      slow-link gpu.0 layers             -> %d (gpu.1 %d)\n", slow0, 48 - slow0);
        }
        expect_int("slow-link split is symmetric", slow1, 48 - slow0);
        expect_int("equal bandwidth keeps the base split", dev::link_skew_layer_split(48, 24, 9.78, 9.78, dense, slot, mem, mem), 24);
        expect_int("missing bandwidth keeps the base split", dev::link_skew_layer_split(48, 17, 0.0, 9.78, dense, slot, mem, mem), 17);
        expect_int("ratio below noise keeps the base split", dev::link_skew_layer_split(48, 24, 9.78, 9.90, dense, slot, mem, mem), 24);
        expect_int("slot ratio target is capped",
                dev::link_skew_layer_split(48, 24, 1.0, 100.0, dense, slot, mem, mem),
                dev::link_skew_layer_split(48, 24, 1.0, dev::kMaxSlotSkew, dense, slot, mem, mem));
        const int tiny = dev::link_skew_layer_split(4, 2, 5.0, 10.0, dense, slot, mem, mem);
        if (tiny < 1 || tiny > 3) {
            fprintf(stderr, "FAIL tiny layer count produced an out-of-range split %d\n", tiny);
            g_fail++;
        }
    }

    if (g_fail) {
        fprintf(stderr, "test_dev_profile: %d check(s) failed\n", g_fail);
        return 1;
    }
    printf("test_dev_profile: all checks OK\n");
    return 0;
}