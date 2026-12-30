#include "log.h"

// Device registry: the list of cards, and the selection that reads it.
//
// This file knows nothing about any particular GPU.  Each card owns a
// src/device/profiles/<card>.cpp that defines one `device_entry` -- its key, its
// values, and its own matcher -- and all this file does is hold those entries in
// match order and pick the first whose matcher accepts the name SYCL reports.
// Adding a card is one new file plus one row below.
#include "device/device_profile.h"
#include "device/device_select.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>
#include "common/env.h"

namespace si::dev {

// the registered cards -- one extern per src/device/profiles/<card>.cpp, and one
// row here.  Order is match order, first match wins.
extern const device_entry arc_a770_device; // src/device/profiles/arc_a770.cpp
extern const device_entry iris_xe_device;  // src/device/profiles/iris_xe.cpp
extern const device_entry arc_140v_device; // src/device/profiles/arc_140v.cpp

const device_entry *const kDevices[] = {
    &arc_a770_device,
    &iris_xe_device,
    &arc_140v_device,
};
const int kNumDevices = (int)(sizeof(kDevices) / sizeof(kDevices[0]));

// A card nobody claims.  Built from the arc_a770 entry at compile time so it
// cannot drift from the row it copies -- which is the whole point of copying it.
const profile & unknown_profile() {
    static const profile unknown = [] {
        profile u = *kDevices[0]->prof;
        u.key = "unknown";
        u.name = "unrecognised GPU";
        u.provenance = "NO MEASUREMENTS.  Every tuned value is a copy of "
                       "arc_a770's, which is a guess: add a profile for this card "
                       "under src/device/profiles/ before trusting any of them.";
        u.hw.compute_units = 0;
        u.hw.max_work_group_size = 0;
        u.hw.local_mem_size = 0;
        // -1, not a copy of arc_a770's 1: an unrecognised card must be ASKED, not
        // assumed to have the unit.  A card that does have it loses nothing (the
        // query wins); a card that does not would otherwise fail to JIT.
        u.hw.has_dpas = -1;
        // An unknown card must not claim the 8-lane sub-group lattice (nat_gemm
        // instantiates reqd_sub_group_size(8) and would throw on a card without
        // it), nor the measured native-GEMM default that depends on it.
        u.hw.sub_group8 = 0;
        u.wt.nat_gemm = 0;
        // The cooperative HC sublayer grid is a hardware-residency contract
        // (32 co-resident 1024-thread work-groups); an unknown card must not
        // inherit it, or a grid barrier deadlocks on a smaller GPU.
        u.shape.hc_coop_wgs = 0;
        u.decode.hc_coop = 0;
        u.decode.hc_coop_combine = 0;
        // A grid-barrier launch needs a measured resident work-group count;
        // an unmeasured card keeps the three-launch GDN path.
        u.decode.gdn_mega = 0;
        u.decode.gdn_mega_wgs = 0;
        // A770-specific prefill kernels (shared-SLM GDN and the GQA8 tiled
        // attention variant) are not measured on an unknown card.
        u.decode.gdn_pf_shared = 0;
        u.decode.attn_g8_pf = 0;
        // A770-measured QSA sparse defaults (i8 query-quantized dp4a K dot and
        // the 32-pool score tile); an unmeasured card keeps the exact i8 path
        // and the conservative 64-pool f32 tile.
        u.attn.qsa_i8_dp4a = 0;
        // A770-only i4 mixed-DPAS path and HPT2 scalar fallback: an
        // unmeasured card keeps scalar HPT1 and no DPAS kernel.
        u.attn.qsa_i4_dpas = 0;
        u.attn.qsa_i4_hpt = 1;
        u.attn.qsa_i4_v2 = 0;
        u.attn.qsa_score_p = 64;
        // MTP-verify M-row fast paths are measured on the A770 geometry only;
        // an unmeasured card keeps the generic nat_gemm/oneDNN route.
        u.shape.vfy_shared_gu_nc = 0;
        u.shape.vfy_shared_dn_nc = 0;
        u.decode.vfy_hc_up = 0;
        u.decode.verify_sg = 8;
        u.moe.vfy_gu_ord = 0;
        u.moe.dpas_ocl = 0;
        u.moe.q5_dp4a = 0;
        u.moe.q5_dp4a_bm = 32;
        u.moe.q5_dp4a_bn = 256;
        u.moe.q6_dp4a = 0;
        u.moe.u4_fuse = 0;
        // QSA split/top-k tuning is measured on the A770 only; an unmeasured
        // card keeps the legacy EU-derived split count and parallel top-k.
        u.attn.qsa_dec_nsp = 0;
        u.attn.qsa_topk_single_max_pools = 0;
        return u;
    }();
    return unknown;
}

const profile & for_name(const std::string & device_name) {
    for (int i = 0; i < kNumDevices; i++) {
        if (kDevices[i]->matches(device_name)) {
            return *kDevices[i]->prof;
        }
    }
    return unknown_profile();
}

profile_split check_profiles_homogeneous(const std::vector<std::string> & device_names) {
    profile_split r;
    if (device_names.empty()) {
        return r;
    }
    const profile & first = for_name(device_names[0]);
    r.first_name = device_names[0];
    r.first_key = first.key;
    for (size_t i = 1; i < device_names.size(); i++) {
        const profile & p = for_name(device_names[i]);
        if (std::strcmp(p.key, first.key) != 0) {
            r.homogeneous = false;
            r.other_name = device_names[i];
            r.other_key = p.key;
            return r;
        }
    }
    return r;
}

// ---------------------------------------------------------------------------
// Per-device resolution, so a heterogeneous split is actually supported.
//
// Everything above is process-wide: one profile and one max_work_group_size,
// both from the first GPU.  Launchers, though, are handed a `queue`, so they
// can ask which device they are about to launch on.  Two rules make that cheap
// enough for a launch path:
//
//   * the lookup keys on sycl::device equality, which compares the underlying
//     handle - a couple of pointer compares, NOT the device enumeration that
//     cost 3.2 ms per call (210 ms of host time in one MTP verify pass);
//   * the name and the work-group limit are queried exactly once per device, on
//     first sight, and cached.
//
// Both facts are cached together because both come from the same device and the
// work-group limit is a driver query in its own right.
namespace {

struct dev_record {
    sycl::device dev;
    const profile * prof = nullptr;
    int max_wg = 0;
    // Queried once per device: does the driver advertise the DPAS/XMX capability.
    // -1 = the query did not answer, so the profile's hw.has_dpas is the fallback.
    int has_dpas = -1;
};

std::mutex & dev_cache_mutex() {
    static std::mutex m;
    return m;
}
std::vector<dev_record> & dev_cache() {
    static std::vector<dev_record> v;
    return v;
}

// Resolve and cache one device.  Called with the lock held by the slow path.
const dev_record & fill(sycl::device d) {
    dev_record rec;
    rec.dev = d;
    const char * forced = si::env::str("PF_DEVICE_PROFILE");
    const char * baked = SI_FORCE_DEVICE_PROFILE;
    if (forced && *forced) {
        baked = forced;
    }
    if (baked && *baked) {
        // A forced profile applies to every queue; the hardware facts still come
        // from the device, which is the whole split between tuning and fact.
        for (int i = 0; i < kNumDevices; i++) {
            if (std::strcmp(baked, kDevices[i]->key) == 0) {
                rec.prof = kDevices[i]->prof;
                break;
            }
        }
        if (!rec.prof && std::strcmp(baked, "unknown") == 0) {
            rec.prof = &unknown_profile();
        }
        if (rec.prof) {
            report(*rec.prof, "forced by PF_DEVICE_PROFILE / build (per queue)", d.is_gpu());
        }
    }
    if (!rec.prof) {
        std::string name;
        try {
            name = d.get_info<sycl::info::device::name>();
        } catch (...) {
        }
        rec.prof = &for_name(name);
        // Only a real GPU gets the unknown-card warning; a CPU queue has no
        // card to profile and must stay quiet in a --device cpu run.
        report(*rec.prof, ("resolved from this queue's device: " + name).c_str(), d.is_gpu());
    }
    try {
        rec.max_wg = (int)d.get_info<sycl::info::device::max_work_group_size>();
    } catch (...) {
    }
    if (!rec.max_wg) {
        rec.max_wg = rec.prof->hw.max_work_group_size;
    }
    if (rec.max_wg < 32) {
        rec.max_wg = 32; // a sub-group is the floor for anything below this
    }
    // DPAS / XMX presence.  A hardware fact, queried where the runtime exposes
    // it: Xe-HPG/Xe2 advertise the matrix unit, Xe-LP does not, and IGC's ISA
    // builder enforces the same split when it refuses llvm.genx.dpas2 outright.
    // The SYCL aspect is what the Level Zero device reports (ext_intel_matrix);
    // the OpenCL extension string is what the OpenCL device reports (A770
    // advertises it, Iris Xe does not).  On Level Zero Xe2 the CL-named
    // extension is absent from the extension list even though the aspect is
    // present, so querying only the string silently disabled DPAS on the Xe2
    // profile; a card whose measured profile declares has_dpas is also allowed
    // to answer for a driver that omits both.  Read once per device behind the
    // cache.
    try {
        bool matrix = false;
        try {
            matrix = d.has(sycl::aspect::ext_intel_matrix);
        } catch (...) {
        }
        if (!matrix) {
            // Suppression is local to the one call for that reason.
#if defined(__SYCL_COMPILER_VERSION) && __SYCL_COMPILER_VERSION >= 202001
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
            auto ext = d.get_info<sycl::info::device::extensions>();
#if defined(__SYCL_COMPILER_VERSION) && __SYCL_COMPILER_VERSION >= 202001
#pragma clang diagnostic pop
#endif
            for (const auto & e : ext) {
                if (e == "cl_intel_subgroup_matrix_multiply_accumulate" ||
                    e == "cl_intel_subgroup_split_matrix_multiply_accumulate") {
                    matrix = true;
                    break;
                }
            }
        }
        rec.has_dpas = (matrix || rec.prof->hw.has_dpas > 0) ? 1 : 0;
    } catch (...) {
        rec.has_dpas = rec.prof->hw.has_dpas; // driver would not answer
    }
    dev_cache().push_back(rec);
    return dev_cache().back();
}

const dev_record & record_for(const sycl::device & d) {
    {
        std::lock_guard<std::mutex> lk(dev_cache_mutex());
        for (const dev_record & r : dev_cache()) {
            if (r.dev == d) {
                return r;
            }
        }
    }
    // resolve outside the lock: a driver query under a mutex is the one thing
    // that could serialise two engines' first launches
    std::lock_guard<std::mutex> lk(dev_cache_mutex());
    for (const dev_record & r : dev_cache()) {
        if (r.dev == d) {
            return r;
        }
    }
    return fill(d);
}

} // namespace

const profile & for_queue(const sycl::queue & q) {
    return *record_for(q.get_device()).prof;
}

int wg_clamped_impl(int want, const sycl::device * dev) {
    int limit;
    if (dev) {
        limit = record_for(*dev).max_wg;
    } else {
        static const int limit0 = [] {
            auto devs = si::dev::gpu_devices();
            if (devs.empty()) {
                return 32;
            }
            const sycl::device first = devs[0];
            return record_for(first).max_wg;
        }();
        limit = limit0;
    }
    // round down to a whole sub-group: the two-level SLM reductions all assume
    // the group is a multiple of 32
    return want > limit ? (limit / 32) * 32 : want;
}

int wg_clamped_for_queue(const sycl::queue & q, int want) {
    const sycl::device d = q.get_device();
    return wg_clamped_impl(want, &d);
}

bool has_dpas_for_queue(const sycl::queue & q) {
    const dev_record & r = record_for(q.get_device());
    if (r.has_dpas >= 0) {
        return r.has_dpas != 0;
    }
    const int fb = r.prof->hw.has_dpas;
    if (fb > 0) {
        return true;
    }
    // Unknown card AND the driver would not answer: say so once rather than
    // letting a kernel compile-and-fail later, which on Xe-LP is a JIT error
    // inside the first launch and not a fallback.
    return false;
}

bool has_dpas(const sycl::device & d) {
    const dev_record & r = record_for(d);
    if (r.has_dpas >= 0) {
        return r.has_dpas != 0;
    }
    return r.prof->hw.has_dpas > 0;
}

// Env values are the same on every card, so they are read once and cached.  The
// cache is a small fixed table keyed by the *name*, not a function-local static:
// a static inside profile_int would be per function, so two different env names
// passed to the same call site would share one slot - and templating on the
// literal is not an option either, since `const char (&)[N]` instantiates by
// length and two same-length literals collapse into one instantiation.
int cached_env(const char * name, int unset_value) {
    // Unit tests flip PF_* overrides inside one process to compare two kernel
    // geometries against each other; without this test-only bypass the first
    // read would pin the whole process.  Read the gate once (the test sets it
    // in a static initializer before main, so no getenv cost in production) and
    // only then bypass the name cache.  Production/benchmark runs leave it
    // unset and keep the cache.
    static const bool test_reload = [] {
        const char * e = si::env::str("PF_TEST_ENV_RELOAD");
        return e != nullptr && e[0] != '\0' && !(e[0] == '0' && e[1] == '\0');
    }();
    if (test_reload) {
        const char * e = si::env::str(name);
        return e ? std::atoi(e) : unset_value;
    }
    struct slot {
        const char * name;
        int val;
        int found;
    };
    static std::mutex m;
    // 256 slots: the old 32-entry table overflowed on the qwen4exp profile/env
    // names and every later call took the mutex + getenv path.  Slots are
    // immutable once published; readers scan lock-free (release/acquire on
    // `used`) and only a first sighting takes the mutex, so per-launch
    // profile_flag/profile_int no longer serialise hot host code.
    static slot table[256];
    static std::atomic<int> used{0};
    const int n = used.load(std::memory_order_acquire);
    for (int i = 0; i < n; i++) {
        if (table[i].name == name || std::strcmp(table[i].name, name) == 0) {
            return table[i].found ? table[i].val : unset_value;
        }
    }
    std::lock_guard<std::mutex> lk(m);
    const int cur = used.load(std::memory_order_relaxed);
    for (int i = 0; i < cur; i++) {
        if (table[i].name == name || std::strcmp(table[i].name, name) == 0) {
            return table[i].found ? table[i].val : unset_value;
        }
    }
    const char * e = si::env::str(name);
    const int val = e ? std::atoi(e) : unset_value;
    const int found = e ? 1 : 0;
    if (cur < (int)(sizeof(table) / sizeof(table[0]))) {
        table[cur].name = name;
        table[cur].val = val;
        table[cur].found = found;
        used.store(cur + 1, std::memory_order_release);
    }
    return found ? val : unset_value;
}

int profile_int(const sycl::queue & q, const char * env_name, int profile_default) {
    const int v = cached_env(env_name, 0);
    return v ? v : profile_default;
}

bool profile_flag(const sycl::queue & q, const char * env_name, bool profile_default) {
    const int v = cached_env(env_name, -1);
    return v >= 0 ? (v != 0) : profile_default;
}

void report(const profile & p, const char * how, bool warn_unknown) {
    if (si::env::flag("PF_DEVICE_INFO")) {
        si::logf(
                "[dev] profile=%s  (%s)\n"
                "      provenance: %s\n"
                "      hw: eus=%d max_wg=%d slm=%d B xmx(dpas)=%d\n"
                "      occupancy: warps_per_eu=%.1f (x2=%d)\n"
                "      slm_budget=%d B\n"
                "      split rows: gemv=%d gemm=%d max=%d\n"
                "      shapes: gemv_rows_per_wg=%d rmsnorm_wg=%d gdn(cols=%d warps=%d vec_max=%d)\n"
                "      gemv: w4_rows_per_wg=%d q8_split_rows=%d f32_split_rows=%d\n"
                "      moe: cfg gate=%d down=%d dec=%d flat=%d/%d dp4a=%d/%d "
                "ring=%d pf_wmin=%d sb128=%d dpas_expert=%d tiled_wide=%d\n"
                "      caps: ple_device=%d desc_ring=%d trust_free_mem=%d u4_bank=%d\n"
                "      attn: gather_red=%d (max %d) vec=%d xmx=%d xmx_min_keys=%d "
                "split_keys=%d dec_group=%d vit_tile=%d gather_q=%d dflash_slices=%d kv_rot=%d\n"
                "      weights: w4=%d k5=%d cb4=%d dp4a=%d gemm_dnnl=%d dpas=%d\n",
                p.key, how, p.provenance, p.hw.compute_units, p.hw.max_work_group_size,
                p.hw.local_mem_size, p.hw.has_dpas, p.occ.warps_per_eu_x2 / 2.0, p.occ.warps_per_eu_x2,
                p.slm.budget_bytes, p.split.gemv_rows, p.split.gemm_rows, p.split.max,
                p.shape.gemv_rows_per_wg, p.shape.rmsnorm_wg, p.shape.gdn_cols,
                p.shape.gdn_warps_per_wg, p.shape.gdn_vec_max_rows,
                p.shape.w4_rows_per_wg, p.shape.q8_rows, p.shape.f32_rows,
                p.moe.cfg_gate, p.moe.cfg_down, p.moe.cfg_dec, p.moe.flat, p.moe.flat_dec,
                p.moe.dp4a, p.moe.dp4a_dec, p.moe.upload_ring, p.moe.pf_wmin, p.moe.sb128,
                p.moe.dpas_expert, p.moe.tiled_wide,
                p.caps.ple_device, p.caps.desc_ring, p.caps.trust_free_mem, p.caps.u4_bank,
                p.attn.xmx_gather_red,
                p.attn.xmx_gather_red_max, p.attn.vec, p.attn.xmx, p.attn.xmx_min_keys,
                p.attn.split_keys, p.attn.dec_group, p.attn.vit_tile, p.attn.xmx_gather_q,
                p.attn.dflash_slices, p.attn.kv_rot, p.wt.w4, p.wt.k5, p.wt.cb4, p.wt.dp4a, p.wt.gemm_dnnl,
                p.wt.dpas_in_gemm);
    }
    if (warn_unknown && std::strcmp(p.key, "unknown") == 0) {
        si::logf(
                "[dev] WARNING: no device profile matches this GPU; tuned values are guesses "
                "copied from arc_a770.  Add a file under src/device/profiles/ and a row in "
                "kDevices -- see AGENTS.md.\n");
    }
}

const profile & active() {
    static const profile * resolved = []() -> const profile * {
        // SI_FORCE_DEVICE_PROFILE is baked in by CMake
        // (-DSYCL_INFER_AOT_PROFILE=...) so an AOT binary built for one card
        // still selects that card's profile when the SYCL device name would
        // mislead.  PF_DEVICE_PROFILE is the runtime equivalent and wins, so a
        // baked binary can still be re-pointed for an A/B.
        const char * baked = SI_FORCE_DEVICE_PROFILE;
        if (const char * forced = si::env::str("PF_DEVICE_PROFILE")) {
            baked = forced;
        }
        if (baked && *baked) {
            for (int i = 0; i < kNumDevices; i++) {
                if (std::strcmp(baked, kDevices[i]->key) == 0) {
                    report(*kDevices[i]->prof, "forced by PF_DEVICE_PROFILE / build");
                    return kDevices[i]->prof;
                }
            }
            if (std::strcmp(baked, "unknown") == 0) {
                const profile & p = unknown_profile();
                report(p, "forced by PF_DEVICE_PROFILE / build");
                return &p;
            }
            si::logf("[dev] device profile '%s' is not a registered card; "
                            "falling back to auto-detect\n",
                    baked);
        }
        // Ask SYCL for the device name once, if a GPU is present at all.  This
        // must not throw: it runs during init paths where the engine has not
        // necessarily selected a device yet.  The string is held by value --
        // get_info<name>() returns a temporary, and taking .c_str() on it leaves
        // `name` dangling, which is exactly the kind of bug that makes a card we
        // do have a profile for resolve as "unknown".
        std::string name;
        try {
            auto devs = si::dev::gpu_devices();
            if (!devs.empty()) {
                name = devs[0].get_info<sycl::info::device::name>();
            }
        } catch (...) {
            // no GPU visible (build-time tooling, a CPU-only run) -> unknown
        }
        if (name.empty()) {
            // A CPU-only run has no GPU to profile.  Report the fallback only
            // under PF_DEVICE_INFO; the unknown-card warning is for a card we
            // failed to recognise, not for "there is no card".
            const profile & p = unknown_profile();
            report(p, "no GPU visible (CPU-only run)", false);
            return &p;
        }
        const profile & p = for_name(name);
        report(p, "resolved from device name");
        return &p;
    }();
    return *resolved;
}

int wg_clamped(int want) {
    return wg_clamped_impl(want, /*dev=*/nullptr);
}

} // namespace si::dev