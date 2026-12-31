// A770 (Xe-HPG, 256-GRF) grouped u4/cb4 and raw Q5_K/Q6_K expert GEMMs via
// embedded OpenCL-built Level Zero zebins.  The measured-best single bucket is
// used by default (u4/cb4 MT4/NT4, raw Q5/Q6 MT8/NT2, W48) after the routing
// histogram showed extra split launches and decode reloads cost more than small
// experts gain: no D2H, device plan/pack, vectorized AP pack/silu-scatter, and
// the raw kernel reads each GGUF block once per tile.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/ext/oneapi/experimental/raw_kernel_arg.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#include "common/env.h"
#include "common/w4.h"
#include "device/device_profile.h"
#include "kernels.h"
#include "log.h"
#include "moe_dpas_ocl_zebin_cb4_mt2.h"
#include "moe_dpas_ocl_zebin_cb4_mt4.h"
#include "moe_dpas_ocl_zebin_mt2.h"
#include "moe_dpas_ocl_zebin_mt4.h"
#include "moe_dpas_ocl_zebin_u4_fuse.h"
#include "moe_dpas_ocl_zebin_cb4_fuse.h"
#include "moe_dpas_ocl_zebin_cb4_fuse_nooff.h"
#include "moe_dpas_ocl_zebin_dn_i8.h"
#include "moe_dpas_ocl_zebin_dn_u4.h"
#include "moe_dpas_raw_ocl_zebin_q5_mt2.h"
#include "moe_dpas_raw_ocl_zebin_q5_mt8.h"
#include "moe_dpas_raw_ocl_zebin_q5_mt4.h"
#include "moe_dpas_raw_ocl_zebin_q6_mt2.h"
#include "moe_dpas_raw_ocl_zebin_q6_mt8.h"
#include "moe_dpas_raw_ocl_zebin_q5_fuse.h"
#include "moe_dpas_raw_ocl_zebin_q5_fuse_mt4.h"
#include "moe_dpas_raw4_ocl_zebin_q4_mt4nt4.h"
#include "moe_dpas_raw4_ocl_zebin_q4_mt4nt2.h"
#include "moe_dpas_raw4_ocl_zebin_q4_mt2nt4.h"
#include "moe_dpas_raw4_ocl_zebin_q4_mt8nt2.h"
#include "moe_dpas_raw4_ocl_zebin_q4_mt4nt2_g128.h"
#include "moe_dpas_raw4_ocl_zebin_q4_mt2nt4_g128.h"
#include "moe_dpas_raw4_ocl_zebin_iq4_mt4nt4.h"
#include "moe_dpas_raw4_ocl_zebin_iq4_mt4nt2.h"
#include "moe_dpas_raw4_ocl_zebin_iq4_mt2nt4.h"
#include "moe_dpas_raw4_ocl_zebin_iq4_mt8nt2.h"
#include "moe_dpas_raw4_ocl_zebin_iq4_mt4nt2_g128.h"
#include "moe_dpas_raw4_ocl_zebin_iq4_mt2nt4_g128.h"

#ifdef SI_HAVE_DPAS_OCL
#include <level_zero/ze_api.h>
#endif

namespace si {
#ifdef SI_HAVE_DPAS_OCL
namespace {

struct kernel_slot {
    ze_module_handle_t mod = nullptr;
    ze_kernel_handle_t zk = nullptr;
    std::unique_ptr<sycl::kernel> sk;
    int w_threads = 0;
    int mt = 4;
    int nt = 4;
    bool loaded = false;
};

struct plan_buf {
    int32_t *te = nullptr, *tap = nullptr, *tor = nullptr, *tv = nullptr;
    size_t cap = 0;
};

struct ocl_queue_state {
    kernel_slot k[4]; // 0 mt2-u4, 1 mt4-u4, 2 mt2-cb4, 3 mt4-cb4
    kernel_slot kf[3]; // fused gate/up->h: 0 u4, 1 cb4, 2 cb4 (no offset plane)
    kernel_slot kd;    // predecoded int8 down store (Q6_K -> int8 per-32 scale)
    kernel_slot kdu;   // uniform u4 down store (single-plane, direct pair)
    kernel_slot kr[5]; // 0 q5 mt2, 1 q5 mt8, 2 q6 mt2, 3 q6 mt8, 4 q5 mt4
    kernel_slot kq[2]; // q5 fused gate/up->h: 0 MT8, 1 MT4
    kernel_slot kq4[6]; // raw Q4_K fused gate/up: mt4nt4, mt4nt2, mt2nt4, mt8nt2, mt4nt2-128, mt2nt4-128
    kernel_slot ki4[6]; // raw IQ4_XS fused gate/up: same variant order
    uint8_t *ap = nullptr;
    size_t ap_cap = 0;
    float *asaT = nullptr, *axT = nullptr;
    size_t asa_cap = 0;
    int32_t *src_row = nullptr;
    size_t src_row_cap = 0;
    int32_t *cfg_c = nullptr, *cfg_h = nullptr;
    size_t cfg_cap = 0;
    plan_buf p2, p4;
    bool failed = false;
};

std::map<const sycl::queue *, std::unique_ptr<ocl_queue_state>> g_states;
std::mutex g_mu;

template <typename T>
bool ensure_dev(sycl::queue &q, T *&p, size_t &cap, size_t need) {
    if (need <= cap) return true;
    if (p) {
        q.wait();
        sycl::free(p, q);
        p = nullptr;
        cap = 0;
    }
    if (need == 0) return true;
    if (need > (SIZE_MAX / sizeof(T))) return false;
    p = (T *)sycl::malloc_device(need * sizeof(T), q);
    if (!p) return false;
    cap = need;
    return true;
}

bool load_kernel(sycl::queue &q, kernel_slot &slot, const unsigned char *bin, size_t bsz,
                 int w_threads, int mt, int nt, const char *kname, const char *tag) {
    if (bsz == 0) return false;
    ze_module_handle_t mod = nullptr;
    ze_kernel_handle_t zk = nullptr;
    try {
        ze_context_handle_t zctx =
            sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
        ze_device_handle_t zdev =
            sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_device());
        ze_module_desc_t md{};
        md.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
        md.pNext = nullptr;
        md.format = ZE_MODULE_FORMAT_NATIVE;
        md.inputSize = bsz;
        md.pInputModule = bin;
        md.pBuildFlags = "";
        ze_result_t mr = zeModuleCreate(zctx, zdev, &md, &mod, nullptr);
        if (mr != ZE_RESULT_SUCCESS) {
            si::logf("[dpas-ocl] %s zeModuleCreate 0x%x - variant unavailable\n", tag, (unsigned)mr);
            return false;
        }
        ze_kernel_desc_t kd{};
        kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
        kd.pNext = nullptr;
        kd.pKernelName = kname;
        mr = zeKernelCreate(mod, &kd, &zk);
        if (mr != ZE_RESULT_SUCCESS) {
            si::logf("[dpas-ocl] %s zeKernelCreate 0x%x - variant unavailable\n", tag, (unsigned)mr);
            zeModuleDestroy(mod);
            return false;
        }
        zeKernelSetGroupSize(zk, (uint32_t)w_threads, 1, 1);
        auto kb = sycl::make_kernel_bundle<sycl::backend::ext_oneapi_level_zero,
                                           sycl::bundle_state::executable>(
            sycl::backend_input_t<sycl::backend::ext_oneapi_level_zero,
                                  sycl::kernel_bundle<sycl::bundle_state::executable>>{
                mod, sycl::ext::oneapi::level_zero::ownership::keep},
            q.get_context());
        auto sk = sycl::make_kernel<sycl::backend::ext_oneapi_level_zero>(
            sycl::backend_input_t<sycl::backend::ext_oneapi_level_zero, sycl::kernel>{
                kb, zk, sycl::ext::oneapi::level_zero::ownership::keep},
            q.get_context());
        slot.mod = mod;
        slot.zk = zk;
        slot.sk = std::make_unique<sycl::kernel>(std::move(sk));
        slot.w_threads = w_threads;
        slot.mt = mt;
        slot.nt = nt;
        slot.loaded = true;
        return true;
    } catch (const std::exception &e) {
        si::logf("[dpas-ocl] %s interop failed: %s\n", tag, e.what());
        if (zk) zeKernelDestroy(zk);
        if (mod) zeModuleDestroy(mod);
        return false;
    }
}

void destroy_slot(kernel_slot &slot) {
    slot.sk.reset();
    if (slot.zk) zeKernelDestroy(slot.zk);
    if (slot.mod) zeModuleDestroy(slot.mod);
    slot.zk = nullptr;
    slot.mod = nullptr;
    slot.loaded = false;
}

ocl_queue_state *get_state(sycl::queue &q) {
    auto it = g_states.find(&q);
    if (it != g_states.end()) return it->second->failed ? nullptr : it->second.get();
    auto st = std::make_unique<ocl_queue_state>();
    if (std::strcmp(si::dev::for_queue(q).key, "arc_a770") != 0 ||
        q.get_device().get_backend() != sycl::backend::ext_oneapi_level_zero) {
        st->failed = true;
        auto *raw = st.get();
        g_states.emplace(&q, std::move(st));
        return raw->failed ? nullptr : raw;
    }
    const char *wu2e = si::env::str("PF_Q4_DPAS_OCL_U4_W2");
    const char *wu4e = si::env::str("PF_Q4_DPAS_OCL_U4_W4");
    const int wu2 = (wu2e && std::atoi(wu2e) > 0) ? std::atoi(wu2e) : 16;
    const int wu4 = (wu4e && std::atoi(wu4e) > 0) ? std::atoi(wu4e) : 48;
    load_kernel(q, st->k[0], moe_dpas_ocl_zebin_mt2::kZebin, moe_dpas_ocl_zebin_mt2::kZebinSize,
                wu2, 2, 4, "gemm_gu_u4", "mt2-u4");
    load_kernel(q, st->k[1], moe_dpas_ocl_zebin_mt4::kZebin, moe_dpas_ocl_zebin_mt4::kZebinSize,
                wu4, 4, 4, "gemm_gu_u4", "mt4-u4");
    load_kernel(q, st->k[2], moe_dpas_ocl_zebin_cb4_mt2::kZebin,
                moe_dpas_ocl_zebin_cb4_mt2::kZebinSize, wu2, 2, 4, "gemm_gu_u4", "mt2-cb4");
    load_kernel(q, st->k[3], moe_dpas_ocl_zebin_cb4_mt4::kZebin,
                moe_dpas_ocl_zebin_cb4_mt4::kZebinSize, wu4, 4, 4, "gemm_gu_u4", "mt4-cb4");
    load_kernel(q, st->kf[0], moe_dpas_ocl_zebin_u4_fuse::kZebin,
                moe_dpas_ocl_zebin_u4_fuse::kZebinSize, wu4, 4, 4, "gemm_gu_u4", "u4-fuse");
    load_kernel(q, st->kf[1], moe_dpas_ocl_zebin_cb4_fuse::kZebin,
                moe_dpas_ocl_zebin_cb4_fuse::kZebinSize, wu4, 4, 4, "gemm_gu_u4", "cb4-fuse");
    load_kernel(q, st->kf[2], moe_dpas_ocl_zebin_cb4_fuse_nooff::kZebin,
                moe_dpas_ocl_zebin_cb4_fuse_nooff::kZebinSize, wu4, 4, 4, "gemm_gu_u4",
                "cb4-fuse-nooff");
    load_kernel(q, st->kd, moe_dpas_ocl_zebin_dn_i8::kZebin,
                moe_dpas_ocl_zebin_dn_i8::kZebinSize, wu4, 4, 4, "gemm_gu_u4", "dn-i8");
    load_kernel(q, st->kdu, moe_dpas_ocl_zebin_dn_u4::kZebin,
                moe_dpas_ocl_zebin_dn_u4::kZebinSize, wu4, 4, 4, "gemm_gu_u4", "dn-u4");
    // Raw default: one MT8/NT2 W48 variant for every expert (measured on the
    // 992-token routing histogram); FORCE_MT=2 selects the MT2/NT4 A/B slot.
    const char *w2e = si::env::str("PF_Q4_DPAS_OCL_RAW_W2");
    const char *w8e = si::env::str("PF_Q4_DPAS_OCL_RAW_W8");
    const int w2 = (w2e && std::atoi(w2e) > 0) ? std::atoi(w2e) : 32;
    const int w8 = (w8e && std::atoi(w8e) > 0) ? std::atoi(w8e) : 48;
    load_kernel(q, st->kr[0], moe_dpas_raw_ocl_zebin_q5_mt2::kZebin,
                moe_dpas_raw_ocl_zebin_q5_mt2::kZebinSize, w2, 2, 4, "gemm_raw_kq", "q5-mt2");
    load_kernel(q, st->kr[1], moe_dpas_raw_ocl_zebin_q5_mt8::kZebin,
                moe_dpas_raw_ocl_zebin_q5_mt8::kZebinSize, w8, 8, 2, "gemm_raw_kq", "q5-mt8");
    load_kernel(q, st->kr[2], moe_dpas_raw_ocl_zebin_q6_mt2::kZebin,
                moe_dpas_raw_ocl_zebin_q6_mt2::kZebinSize, w2, 2, 2, "gemm_raw_kq", "q6-mt2");
    load_kernel(q, st->kr[3], moe_dpas_raw_ocl_zebin_q6_mt8::kZebin,
                moe_dpas_raw_ocl_zebin_q6_mt8::kZebinSize, w8, 8, 2, "gemm_raw_kq", "q6-mt8");
    load_kernel(q, st->kq[0], moe_dpas_raw_ocl_zebin_q5_fuse::kZebin,
                moe_dpas_raw_ocl_zebin_q5_fuse::kZebinSize, w8, 8, 2, "gemm_raw_kq", "q5-fuse");
    load_kernel(q, st->kr[4], moe_dpas_raw_ocl_zebin_q5_mt4::kZebin,
                moe_dpas_raw_ocl_zebin_q5_mt4::kZebinSize, w8, 4, 2, "gemm_raw_kq", "q5-mt4");
    load_kernel(q, st->kq[1], moe_dpas_raw_ocl_zebin_q5_fuse_mt4::kZebin,
                moe_dpas_raw_ocl_zebin_q5_fuse_mt4::kZebinSize, w8, 4, 2, "gemm_raw_kq",
                "q5-fuse-mt4");
    // Native raw Q4_K / IQ4_XS gate/up variants.  Default remains variant 0
    // (MT4/NT4, 256-GRF); env PF_Q4_DPAS_OCL_{Q4,IQ4}_V selects the A/B slot.
    const char *rw4e = si::env::str("PF_Q4_DPAS_OCL_RAW4_W");
    const int rw4 = (rw4e && std::atoi(rw4e) > 0) ? std::atoi(rw4e) : 48;
    const int rw4_2 = (rw4e && std::atoi(rw4e) > 0) ? std::atoi(rw4e) : 32;
    load_kernel(q, st->kq4[0], moe_dpas_raw4_ocl_zebin_q4_mt4nt4::kZebin,
                moe_dpas_raw4_ocl_zebin_q4_mt4nt4::kZebinSize, rw4, 4, 4, "gemm_raw_kq", "q4-mt4nt4");
    load_kernel(q, st->kq4[1], moe_dpas_raw4_ocl_zebin_q4_mt4nt2::kZebin,
                moe_dpas_raw4_ocl_zebin_q4_mt4nt2::kZebinSize, rw4, 4, 2, "gemm_raw_kq", "q4-mt4nt2");
    load_kernel(q, st->kq4[2], moe_dpas_raw4_ocl_zebin_q4_mt2nt4::kZebin,
                moe_dpas_raw4_ocl_zebin_q4_mt2nt4::kZebinSize, rw4_2, 2, 4, "gemm_raw_kq", "q4-mt2nt4");
    load_kernel(q, st->kq4[3], moe_dpas_raw4_ocl_zebin_q4_mt8nt2::kZebin,
                moe_dpas_raw4_ocl_zebin_q4_mt8nt2::kZebinSize, rw4, 8, 2, "gemm_raw_kq", "q4-mt8nt2");
    load_kernel(q, st->kq4[4], moe_dpas_raw4_ocl_zebin_q4_mt4nt2_g128::kZebin,
                moe_dpas_raw4_ocl_zebin_q4_mt4nt2_g128::kZebinSize, rw4_2, 4, 2, "gemm_raw_kq",
                "q4-mt4nt2-128");
    load_kernel(q, st->kq4[5], moe_dpas_raw4_ocl_zebin_q4_mt2nt4_g128::kZebin,
                moe_dpas_raw4_ocl_zebin_q4_mt2nt4_g128::kZebinSize, rw4_2, 2, 4, "gemm_raw_kq",
                "q4-mt2nt4-128");
    load_kernel(q, st->ki4[0], moe_dpas_raw4_ocl_zebin_iq4_mt4nt4::kZebin,
                moe_dpas_raw4_ocl_zebin_iq4_mt4nt4::kZebinSize, rw4, 4, 4, "gemm_raw_kq", "iq4-mt4nt4");
    load_kernel(q, st->ki4[1], moe_dpas_raw4_ocl_zebin_iq4_mt4nt2::kZebin,
                moe_dpas_raw4_ocl_zebin_iq4_mt4nt2::kZebinSize, rw4, 4, 2, "gemm_raw_kq", "iq4-mt4nt2");
    load_kernel(q, st->ki4[2], moe_dpas_raw4_ocl_zebin_iq4_mt2nt4::kZebin,
                moe_dpas_raw4_ocl_zebin_iq4_mt2nt4::kZebinSize, rw4_2, 2, 4, "gemm_raw_kq", "iq4-mt2nt4");
    load_kernel(q, st->ki4[3], moe_dpas_raw4_ocl_zebin_iq4_mt8nt2::kZebin,
                moe_dpas_raw4_ocl_zebin_iq4_mt8nt2::kZebinSize, rw4, 8, 2, "gemm_raw_kq", "iq4-mt8nt2");
    load_kernel(q, st->ki4[4], moe_dpas_raw4_ocl_zebin_iq4_mt4nt2_g128::kZebin,
                moe_dpas_raw4_ocl_zebin_iq4_mt4nt2_g128::kZebinSize, rw4_2, 4, 2, "gemm_raw_kq",
                "iq4-mt4nt2-128");
    load_kernel(q, st->ki4[5], moe_dpas_raw4_ocl_zebin_iq4_mt2nt4_g128::kZebin,
                moe_dpas_raw4_ocl_zebin_iq4_mt2nt4_g128::kZebinSize, rw4_2, 2, 4, "gemm_raw_kq",
                "iq4-mt2nt4-128");
    auto *raw = st.get();
    g_states.emplace(&q, std::move(st));
    return raw;
}

bool ensure_plan(sycl::queue &q, plan_buf &p, size_t n) {
    if (n <= p.cap) return true;
    auto fr = [&](int32_t *x) {
        if (x) {
            q.wait();
            sycl::free(x, q);
        }
    };
    fr(p.te); fr(p.tap); fr(p.tor); fr(p.tv);
    p.te = p.tap = p.tor = p.tv = nullptr;
    p.cap = 0;
    p.te = (int32_t *)sycl::malloc_device(n * sizeof(int32_t), q);
    p.tap = (int32_t *)sycl::malloc_device(n * sizeof(int32_t), q);
    p.tor = (int32_t *)sycl::malloc_device(n * sizeof(int32_t), q);
    p.tv = (int32_t *)sycl::malloc_device(n * sizeof(int32_t), q);
    if (!p.te || !p.tap || !p.tor || !p.tv) return false;
    p.cap = n;
    return true;
}

void submit_plan(sycl::queue &q, const kernel_slot &slot, const plan_buf &db, int32_t *cfg,
                 int max_tiles, int nx, const void *bank, uint64_t gp, void *ap, void *asa,
                 void *ax, void *gu, const void *pair, int out_stride, int K, int N2, int ng) {
    if (max_tiles <= 0) return;
    const int w = slot.w_threads;
    const int nsub = w / 8;
    const int ntasks = max_tiles * nx;
    const int nwg = (ntasks + nsub - 1) / nsub;
    void *p_bank = (void *)bank;
    void *p_ap = ap, *p_asa = asa, *p_ax = ax;
    void *p_te = db.te, *p_tap = db.tap, *p_tor = db.tor, *p_tv = db.tv;
    void *p_c = gu;
    void *p_pair = (void *)pair;
    int32_t ios = out_stride;
    void *p_cfg = cfg;
    uint64_t gpu = gp;
    int32_t iK = K, iN2 = N2, ing = ng, inx = nx;
    const sycl::kernel &sk = *slot.sk;
    q.submit([&](sycl::handler &hd) {
        int idx = 0;
        auto reg = [&](const void *p, size_t sz) {
            hd.set_arg(idx++, sycl::ext::oneapi::experimental::raw_kernel_arg(p, sz));
        };
        reg(&p_bank, sizeof(p_bank));
        reg(&gpu, sizeof(gpu));
        reg(&p_ap, sizeof(p_ap));
        reg(&p_asa, sizeof(p_asa));
        reg(&p_ax, sizeof(p_ax));
        reg(&p_te, sizeof(p_te));
        reg(&p_tap, sizeof(p_tap));
        reg(&p_tor, sizeof(p_tor));
        reg(&p_tv, sizeof(p_tv));
        reg(&p_c, sizeof(p_c));
        reg(&p_pair, sizeof(p_pair));
        reg(&ios, sizeof(ios));
        reg(&p_cfg, sizeof(p_cfg));
        reg(&iK, sizeof(iK));
        reg(&iN2, sizeof(iN2));
        reg(&ing, sizeof(ing));
        reg(&inx, sizeof(inx));
        hd.parallel_for(sycl::nd_range<1>((size_t)nwg * (size_t)w, (size_t)w), sk);
    });
}

void submit_raw_plan(sycl::queue &q, const kernel_slot &slot, const plan_buf &db, int32_t *cfg,
                     int max_tiles, int nx, const void *bank, uint64_t pstride,
                     const void *bank_b, uint64_t pstride_b, void *ap, void *asa, void *ax,
                     void *c, const void *pair, int K, int N, int N2, int ng, int direct,
                     int out_stride) {
    if (max_tiles <= 0) return;
    const int w = slot.w_threads;
    const int nsub = w / 8;
    const int nwg = (max_tiles * nx + nsub - 1) / nsub;
    void *p_bank = (void *)bank, *p_bank_b = (void *)bank_b;
    void *p_ap = ap, *p_asa = asa, *p_ax = ax, *p_c = c;
    void *p_pair = (void *)pair;
    void *p_te = db.te, *p_tap = db.tap, *p_tor = db.tor, *p_tv = db.tv, *p_cfg = cfg;
    uint64_t p0 = pstride, p1 = pstride_b;
    int32_t iK = K, iN = N, iN2 = N2, ing = ng, inx = nx, idir = direct ? 1 : 0, ios = out_stride;
    const sycl::kernel &sk = *slot.sk;
    q.submit([&](sycl::handler &hd) {
        int idx = 0;
        auto reg = [&](const void *p, size_t sz) {
            hd.set_arg(idx++, sycl::ext::oneapi::experimental::raw_kernel_arg(p, sz));
        };
        reg(&p_bank, sizeof(p_bank));
        reg(&p_bank_b, sizeof(p_bank_b));
        reg(&p0, sizeof(p0));
        reg(&p1, sizeof(p1));
        reg(&p_ap, sizeof(p_ap));
        reg(&p_asa, sizeof(p_asa));
        reg(&p_ax, sizeof(p_ax));
        reg(&p_te, sizeof(p_te));
        reg(&p_tap, sizeof(p_tap));
        reg(&p_tor, sizeof(p_tor));
        reg(&p_tv, sizeof(p_tv));
        reg(&p_c, sizeof(p_c));
        reg(&p_pair, sizeof(p_pair));
        reg(&p_cfg, sizeof(p_cfg));
        reg(&iK, sizeof(iK));
        reg(&iN, sizeof(iN));
        reg(&iN2, sizeof(iN2));
        reg(&ing, sizeof(ing));
        reg(&inx, sizeof(inx));
        reg(&idir, sizeof(idir));
        reg(&ios, sizeof(ios));
        hd.parallel_for(sycl::nd_range<1>((size_t)nwg * (size_t)w, (size_t)w), sk);
    });
}

bool raw_layer_launch_locked(sycl::queue &q, int qtype, const uint8_t *bank, size_t pstride,
                             const uint8_t *bank_b, size_t pstride_b, const int32_t *smap,
                             const int32_t *off_dev, int n_expert, const int32_t *pair_dev,
                             const int8_t *tok_xq, const uint16_t *tok_asa, const float *tok_xs,
                             float *C, int out_stride, float *h, int h_stride, int K, int N, int np,
                             int top_k, bool direct, bool allow_fuse = false, const float *src_f32 = nullptr,
                             int src_f32_stride = 0) {
    const int N2 = direct ? N : 2 * N;
    const bool raw4 = (qtype == 12 || qtype == 23);
    if (qtype != 5 && qtype != 6 && qtype != 12 && qtype != 23 && qtype != 128 && qtype != 129)
        return false;
    if (raw4 && (direct || !allow_fuse)) return false;
    if (!direct) {
        const char *e = raw4 ? si::env::str(qtype == 12 ? "PF_Q4_DPAS_OCL_Q4" : "PF_Q4_DPAS_OCL_IQ4")
                             : si::env::str("PF_Q4_DPAS_OCL_Q5GU");
        if (e && std::atoi(e) == 0) return false;
    } else {
        // Raw Q5_K/Q6_K down: default on (measured 992-token prefill 1892 -> 1938
        // tok/s); PF_Q4_DPAS_OCL_DN=0 restores the q5/q6 dp4a down paths.
        const char *e = si::env::str("PF_Q4_DPAS_OCL_DN");
        if (e && std::atoi(e) == 0) return false;
    }
    const bool f32src = src_f32 != nullptr && top_k == 0 && (K % 32) == 0 && src_f32_stride >= K
                        && (((uintptr_t)src_f32 & 15) == 0) && (src_f32_stride % 4) == 0;
    if (!bank || !pstride || (!smap && qtype != 128 && qtype != 129) || !off_dev || n_expert <= 0 ||
        n_expert > 256 || !pair_dev || (!f32src && (!tok_xq || !tok_asa || !tok_xs)) || !C || np <= 0 || K <= 0 ||
        N <= 0 || (K % ((qtype == 128 || qtype == 129) ? 32 : 256)) != 0 || (N % 16) != 0 || (N2 % 32) != 0 ||
        top_k < 0)
        return false;
    if (direct) {
        if (top_k != 0 || out_stride < N) return false;
        bank_b = bank;
        pstride_b = pstride;
    } else {
        if (top_k <= 0 || !bank_b || !pstride_b || !h || h_stride < N) return false;
    }
    const int ng = K / 32;
    const int nE = n_expert;
    ocl_queue_state *st = get_state(q);
    if (!st) return false;
    // Measured MT4/NT2 raw Q5 tiles (half the per-tile rows of the MT8
    // variant, same N tile width) are the default; Q5_TILE4=0 restores MT8.
    const char *tile_env = si::env::str("PF_Q4_DPAS_OCL_Q5_TILE4");
    const bool q5_mt4 = !(tile_env && std::atoi(tile_env) == 0);
    const kernel_slot *cold = (qtype == 6) ? &st->kr[3]
                                           : (q5_mt4 && st->kr[4].loaded ? &st->kr[4] : &st->kr[1]);
    const kernel_slot *hot = cold;
    const char *fuse_env = si::env::str("PF_Q4_DPAS_OCL_Q5GU_FUSE");
    const int fuse_slot = (q5_mt4 && st->kq[1].loaded) ? 1 : 0;
    bool raw_fuse = allow_fuse && !(fuse_env && std::atoi(fuse_env) == 0) && qtype == 5 &&
                    st->kq[fuse_slot].loaded;
    const char *force_env = si::env::str("PF_Q4_DPAS_OCL_FORCE_MT");
    if (raw4) {
        const char *ve = si::env::str(qtype == 12 ? "PF_Q4_DPAS_OCL_Q4_V" : "PF_Q4_DPAS_OCL_IQ4_V");
        // Defaults measured on the A770 (MT2/NT4 256-GRF spill-free for Q4_K,
        // MT4/NT2 128-GRF occupancy winner for IQ4_XS).
        int vi = (ve && *ve) ? std::atoi(ve) : (qtype == 12 ? 2 : 4);
        if (vi < 0 || vi >= 6) vi = qtype == 12 ? 2 : 4;
        const kernel_slot *arr = (qtype == 12) ? st->kq4 : st->ki4;
        cold = hot = &arr[vi];
        raw_fuse = cold->loaded;
    } else if (qtype == 128) {
        cold = hot = &st->kd;
    } else if (qtype == 129) {
        cold = hot = &st->kdu;
    } else {
        if (!raw_fuse && force_env && std::atoi(force_env) == 2 &&
            st->kr[(qtype == 6) ? 2 : 0].loaded)
            cold = hot = &st->kr[(qtype == 6) ? 2 : 0];
        if (raw_fuse) cold = hot = &st->kq[fuse_slot];
    }
    if (!cold->loaded) return false;
    const int mode = 1;

    const int cold_tile = cold->mt * 8, hot_tile = hot->mt * 8;
    const int cap_rows = np + 7 * nE + 32;
    const int max_tc = np / cold_tile + nE + 2;
    const int max_th = np / hot_tile + nE + 2;
    if (!ensure_dev(q, st->ap, st->ap_cap, (size_t)K * (size_t)cap_rows)) return false;
    const size_t asa_need = (size_t)ng * (size_t)cap_rows;
    if (st->asa_cap < asa_need) {
        if (st->asaT || st->axT) {
            q.wait();
            if (st->asaT) sycl::free(st->asaT, q);
            if (st->axT) sycl::free(st->axT, q);
            st->asaT = st->axT = nullptr;
            st->asa_cap = 0;
        }
        st->asaT = (float *)sycl::malloc_device(asa_need * sizeof(float), q);
        st->axT = (float *)sycl::malloc_device(asa_need * sizeof(float), q);
        if (!st->asaT || !st->axT) return false;
        st->asa_cap = asa_need;
    }
    if (!ensure_dev(q, st->src_row, st->src_row_cap, (size_t)cap_rows)) return false;
    if (st->cfg_cap < 2) {
        if (st->cfg_c) { q.wait(); sycl::free(st->cfg_c, q); }
        if (st->cfg_h) { q.wait(); sycl::free(st->cfg_h, q); }
        st->cfg_c = (int32_t *)sycl::malloc_device(2 * sizeof(int32_t), q);
        st->cfg_h = (int32_t *)sycl::malloc_device(2 * sizeof(int32_t), q);
        st->cfg_cap = (st->cfg_c && st->cfg_h) ? 2 : 0;
        if (!st->cfg_cap) return false;
    }
    if (mode != 2 && !ensure_plan(q, st->p2, (size_t)max_tc)) return false;
    if (mode != 1 && !ensure_plan(q, st->p4, (size_t)max_th)) return false;

    int32_t *src_row = st->src_row;
    int32_t *cfg_c = st->cfg_c, *cfg_h = st->cfg_h;
    int32_t *c_te = st->p2.te, *c_tap = st->p2.tap, *c_tor = st->p2.tor, *c_tv = st->p2.tv;
    int32_t *h_te = st->p4.te, *h_tap = st->p4.tap, *h_tor = st->p4.tor, *h_tv = st->p4.tv;
    const int32_t *offd = off_dev, *paird = pair_dev, *smapd = smap;
    const int topk = top_k, npx = np, mode_ = mode, nE_ = nE;
    const int ctile = cold_tile, htile = hot_tile;
    const int hotmin = 32; // unused single-bucket mode; kept for the split branch

    q.submit([&](sycl::handler &hd) {
        sycl::local_accessor<int32_t, 1> lpe(sycl::range<1>(256), hd);
        sycl::local_accessor<int32_t, 1> lpad(sycl::range<1>(256), hd);
        sycl::local_accessor<int32_t, 1> lap0(sycl::range<1>(256), hd);
        sycl::local_accessor<int32_t, 1> lntc(sycl::range<1>(256), hd);
        sycl::local_accessor<int32_t, 1> lnth(sycl::range<1>(256), hd);
        sycl::local_accessor<int32_t, 1> lcoff(sycl::range<1>(256), hd);
        sycl::local_accessor<int32_t, 1> lhoff(sycl::range<1>(256), hd);
        hd.parallel_for(sycl::nd_range<1>(256, 256), [=](sycl::nd_item<1> it) {
            const int tid = (int)it.get_local_id(0);
            int pe = 0, pad = 0, nc = 0, nh = 0;
            if (tid < nE_) {
                int p0 = offd[tid], p1 = offd[tid + 1];
                p0 = std::max(0, std::min(npx, p0));
                p1 = std::max(p0, std::min(npx, p1));
                pe = p1 - p0;
                pad = (pe + 7) & ~7;
                const int slot = smapd ? smapd[tid] : tid;
                if (pe > 0 && slot >= 0) {
                    if (mode_ == 1) nc = (pe + ctile - 1) / ctile;
                    else if (mode_ == 2) nh = (pe + htile - 1) / htile;
                    else if (pe >= hotmin) nh = (pe + htile - 1) / htile;
                    else nc = (pe + ctile - 1) / ctile;
                }
            }
            lpe[tid] = pe;
            lpad[tid] = pad;
            lntc[tid] = nc;
            lnth[tid] = nh;
            sycl::group_barrier(it.get_group());
            if (tid == 0) {
                int ap = 0, tc = 0, th = 0;
                for (int e = 0; e < nE_; e++) {
                    lap0[e] = ap;
                    lcoff[e] = tc;
                    lhoff[e] = th;
                    ap += lpad[e];
                    tc += lntc[e];
                    th += lnth[e];
                }
                const int Ms = ap + 32;
                cfg_c[0] = Ms;
                cfg_c[1] = tc;
                cfg_h[0] = Ms;
                cfg_h[1] = th;
                for (int r = ap; r < Ms; r++) src_row[r] = -1;
            }
            sycl::group_barrier(it.get_group());
            if (tid < nE_) {
                pe = lpe[tid];
                if (pe <= 0) return;
                int p0 = offd[tid], p1 = offd[tid + 1];
                p0 = std::max(0, std::min(npx, p0));
                p1 = std::max(p0, std::min(npx, p1));
                pad = lpad[tid];
                const int ap0 = lap0[tid];
                for (int r = 0; r < pad; r++) {
                    int s = -1;
                    if (r < pe) {
                        s = paird[p0 + r];
                        if (topk > 0) s /= topk;
                    }
                    src_row[ap0 + r] = s;
                }
                const int slot = smapd ? smapd[tid] : tid;
                if (slot < 0) return;
                if (lnth[tid] > 0) {
                    const int ntl = lnth[tid];
                    int t = lhoff[tid];
                    for (int rt = 0; rt < ntl; rt++, t++) {
                        h_te[t] = slot;
                        h_tap[t] = ap0 + rt * htile;
                        h_tor[t] = p0 + rt * htile;
                        h_tv[t] = std::min(htile, pe - rt * htile);
                    }
                } else if (lntc[tid] > 0) {
                    const int ntl = lntc[tid];
                    int t = lcoff[tid];
                    for (int rt = 0; rt < ntl; rt++, t++) {
                        c_te[t] = slot;
                        c_tap[t] = ap0 + rt * ctile;
                        c_tor[t] = p0 + rt * ctile;
                        c_tv[t] = std::min(ctile, pe - rt * ctile);
                    }
                }
            }
        });
    });
    if (!q.is_in_order()) q.wait();

    const int8_t *src_xq = tok_xq;
    const uint16_t *src_asa = tok_asa;
    const float *src_xs = tok_xs;
    uint8_t *ap_d = st->ap;
    float *asa_d = st->asaT;
    float *ax_d = st->axT;
    const int K_ = K, ng_ = ng, MsMax = cap_rows;
    if (f32src) {
        // Fused activation quantization + AP pack from the f32 hidden tile
        // (prefill down projection): one work item per (AP row, 32-value
        // group) reproduces moe_actq_fast8 bit-for-bit, then writes the
        // transposed AP/asaT/axT layout the DPAS kernel consumes.  Eliminates
        // the separate quantize_h launch and its xq round-trip.
        const float *src_h = src_f32;
        const int hs = src_f32_stride;
        q.parallel_for(sycl::range<2>((size_t)MsMax, (size_t)ng_), [=](sycl::id<2> id) {
            const int Ms = cfg_c[0];
            const int ap = (int)id[0];
            if (ap >= Ms) return;
            const int g = (int)id[1];
            const int sr = src_row[ap];
            uint32_t words[8];
            float asaf = 0.f, axf = 0.f;
            if (sr >= 0) {
                const float *xr = src_h + (size_t)sr * (size_t)hs + (size_t)g * 32;
                float v[32];
#pragma unroll
                for (int c = 0; c < 8; c++) {
                    const sycl::float4 x4 = *reinterpret_cast<const sycl::float4 *>(xr + c * 4);
                    v[c * 4 + 0] = x4.x();
                    v[c * 4 + 1] = x4.y();
                    v[c * 4 + 2] = x4.z();
                    v[c * 4 + 3] = x4.w();
                }
                float mx = 0.f;
#pragma unroll
                for (int j = 0; j < 32; j++) mx = sycl::fmax(mx, sycl::fabs(v[j]));
                const float sc = mx > 0.f ? mx / 127.0f : 1.0f;
                const float inv = 1.0f / sc;
                int sum = 0;
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    int q0 = (int)sycl::round(v[j * 4 + 0] * inv);
                    int q1 = (int)sycl::round(v[j * 4 + 1] * inv);
                    int q2 = (int)sycl::round(v[j * 4 + 2] * inv);
                    int q3 = (int)sycl::round(v[j * 4 + 3] * inv);
                    q0 = sycl::max(-127, sycl::min(127, q0));
                    q1 = sycl::max(-127, sycl::min(127, q1));
                    q2 = sycl::max(-127, sycl::min(127, q2));
                    q3 = sycl::max(-127, sycl::min(127, q3));
                    sum += q0 + q1 + q2 + q3;
                    words[j] = (uint32_t)(uint8_t)(int8_t)q0 | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
                               | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
                               | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
                }
                sycl::half hsc(sc);
                uint16_t bits;
                __builtin_memcpy((void *)&bits, &hsc, sizeof(bits));
                if (mx <= 0.f) bits = 0;
                sycl::half hb;
                __builtin_memcpy((void *)&hb, &bits, sizeof(bits));
                asaf = (float)hb;
                axf = asaf * (float)sum;
            } else {
#pragma unroll
                for (int j = 0; j < 8; j++) words[j] = 0;
            }
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const int k4 = g * 8 + j;
                *reinterpret_cast<uint32_t *>(ap_d + ((size_t)k4 * (size_t)Ms + (size_t)ap) * 4) = words[j];
            }
            asa_d[(size_t)g * (size_t)Ms + (size_t)ap] = asaf;
            ax_d[(size_t)g * (size_t)Ms + (size_t)ap] = axf;
        });
    } else
    q.parallel_for(sycl::range<2>((size_t)((MsMax + 3) / 4), (size_t)(K_ / 16)), [=](sycl::id<2> id) {
        const int Ms = cfg_c[0];
        const int ap0 = (int)id[0] * 4;
        if (ap0 >= Ms) return;
        const int k4b = (int)id[1] * 4;
        int srow[4];
#pragma unroll
        for (int r = 0; r < 4; r++) {
            const int ap = ap0 + r;
            srow[r] = (ap < Ms) ? src_row[ap] : -1;
        }
        sycl::uint4 v[4];
#pragma unroll
        for (int r = 0; r < 4; r++) {
            if (srow[r] >= 0)
                v[r] = *reinterpret_cast<const sycl::uint4 *>(
                    reinterpret_cast<const uint8_t *>(src_xq) +
                    (size_t)srow[r] * (size_t)K_ + (size_t)k4b * 4);
            else
                v[r] = sycl::uint4(0, 0, 0, 0);
        }
        const uint32_t vv[4][4] = {{v[0].x(), v[0].y(), v[0].z(), v[0].w()},
                                   {v[1].x(), v[1].y(), v[1].z(), v[1].w()},
                                   {v[2].x(), v[2].y(), v[2].z(), v[2].w()},
                                   {v[3].x(), v[3].y(), v[3].z(), v[3].w()}};
#pragma unroll
        for (int g4 = 0; g4 < 4; g4++) {
            const int k4 = k4b + g4;
            if (k4 >= K_ / 4) break;
            if (ap0 + 4 <= Ms) {
                *reinterpret_cast<sycl::uint4 *>(
                    ap_d + ((size_t)k4 * (size_t)Ms + (size_t)ap0) * 4) =
                    sycl::uint4(vv[0][g4], vv[1][g4], vv[2][g4], vv[3][g4]);
            } else {
                for (int r = 0; r < 4; r++) {
                    const int ap = ap0 + r;
                    if (ap < Ms)
                        *reinterpret_cast<uint32_t *>(
                            ap_d + ((size_t)k4 * (size_t)Ms + (size_t)ap) * 4) = vv[r][g4];
                }
            }
        }
        if (k4b < ng_) {
            float av[4][4], xv[4][4];
#pragma unroll
            for (int r = 0; r < 4; r++) {
                for (int g4 = 0; g4 < 4; g4++) { av[r][g4] = 0.f; xv[r][g4] = 0.f; }
                if (srow[r] >= 0) {
                    const sycl::half4 ha = *reinterpret_cast<const sycl::half4 *>(
                        reinterpret_cast<const sycl::half *>(src_asa) +
                        (size_t)srow[r] * (size_t)ng_ + (size_t)k4b);
                    const sycl::float4 xf = *reinterpret_cast<const sycl::float4 *>(
                        src_xs + (size_t)srow[r] * (size_t)ng_ + (size_t)k4b);
                    const float haf[4] = {(float)ha.x(), (float)ha.y(), (float)ha.z(), (float)ha.w()};
                    const float xff[4] = {xf.x(), xf.y(), xf.z(), xf.w()};
#pragma unroll
                    for (int g4 = 0; g4 < 4; g4++) {
                        av[r][g4] = haf[g4];
                        xv[r][g4] = haf[g4] * xff[g4];
                    }
                }
            }
#pragma unroll
            for (int g4 = 0; g4 < 4; g4++) {
                const int k4 = k4b + g4;
                if (k4 >= ng_) break;
                if (ap0 + 4 <= Ms) {
                    *reinterpret_cast<sycl::float4 *>(
                        asa_d + (size_t)k4 * (size_t)Ms + (size_t)ap0) =
                        sycl::float4(av[0][g4], av[1][g4], av[2][g4], av[3][g4]);
                    *reinterpret_cast<sycl::float4 *>(
                        ax_d + (size_t)k4 * (size_t)Ms + (size_t)ap0) =
                        sycl::float4(xv[0][g4], xv[1][g4], xv[2][g4], xv[3][g4]);
                } else {
                    for (int r = 0; r < 4; r++) {
                        const int ap = ap0 + r;
                        if (ap < Ms) {
                            asa_d[(size_t)k4 * (size_t)Ms + (size_t)ap] = av[r][g4];
                            ax_d[(size_t)k4 * (size_t)Ms + (size_t)ap] = xv[r][g4];
                        }
                    }
                }
            }
        }
    });
    if (!q.is_in_order()) q.wait();

    const int nx_cold = N2 / (cold->nt * 8), nx_hot = N2 / (hot->nt * 8);
    if ((mode != 2 && (N2 % (cold->nt * 8)) != 0) || (mode != 1 && (N2 % (hot->nt * 8)) != 0))
        return false;
    try {
        if (qtype == 128 || qtype == 129) {
            if (mode != 2)
                submit_plan(q, *cold, st->p2, cfg_c, max_tc, nx_cold, bank, (uint64_t)pstride, st->ap,
                            st->asaT, st->axT, (void *)C, pair_dev, out_stride, K, N2, ng);
            if (mode != 1)
                submit_plan(q, *hot, st->p4, cfg_h, max_th, nx_hot, bank, (uint64_t)pstride, st->ap,
                            st->asaT, st->axT, (void *)C, pair_dev, out_stride, K, N2, ng);
        } else {
            if (mode != 2)
                submit_raw_plan(q, *cold, st->p2, cfg_c, max_tc, nx_cold, bank, (uint64_t)pstride, bank_b,
                                (uint64_t)pstride_b, st->ap, st->asaT, st->axT,
                                raw_fuse ? (void *)h : (void *)C, pair_dev, K, N, N2, ng,
                                raw_fuse ? 1 : (direct ? 1 : 0), raw_fuse ? h_stride : out_stride);
            if (mode != 1)
                submit_raw_plan(q, *hot, st->p4, cfg_h, max_th, nx_hot, bank, (uint64_t)pstride, bank_b,
                                (uint64_t)pstride_b, st->ap, st->asaT, st->axT,
                                raw_fuse ? (void *)h : (void *)C, pair_dev, K, N, N2, ng,
                                raw_fuse ? 1 : (direct ? 1 : 0), raw_fuse ? h_stride : out_stride);
        }
    } catch (const std::exception &e) {
        si::logf("[dpas-ocl-raw] launch failed: %s - fallback\n", e.what());
        return false;
    }
    if (direct || raw_fuse) return true;
    if (!q.is_in_order()) q.wait();

    const float *gu_d = C;
    const int32_t *pair_d = pair_dev;
    const int N_ = N, N2_ = N2, hs = h_stride;
    const int rgroups = (np + 7) / 8;
    if ((hs % 4) == 0 && (N2_ % 4) == 0 && (N_ % 4) == 0) {
        q.parallel_for(sycl::range<2>((size_t)rgroups, (size_t)(N_ / 4)), [=](sycl::id<2> id) {
            const int r0 = (int)id[0] * 8;
            const int c4 = (int)id[1] * 4;
#pragma unroll
            for (int r = 0; r < 8; r++) {
                const int row = r0 + r;
                if (row >= np) break;
                const int pid = pair_d[row];
                const sycl::float4 gv = *reinterpret_cast<const sycl::float4 *>(
                    gu_d + (size_t)row * (size_t)N2_ + c4);
                const sycl::float4 uv = *reinterpret_cast<const sycl::float4 *>(
                    gu_d + (size_t)row * (size_t)N2_ + N_ + c4);
                sycl::float4 o;
                o.x() = (gv.x() / (1.f + sycl::exp(-gv.x()))) * uv.x();
                o.y() = (gv.y() / (1.f + sycl::exp(-gv.y()))) * uv.y();
                o.z() = (gv.z() / (1.f + sycl::exp(-gv.z()))) * uv.z();
                o.w() = (gv.w() / (1.f + sycl::exp(-gv.w()))) * uv.w();
                *reinterpret_cast<sycl::float4 *>(h + (size_t)pid * (size_t)hs + c4) = o;
            }
        });
    } else {
        q.parallel_for(sycl::range<2>((size_t)rgroups, (size_t)N_), [=](sycl::id<2> id) {
            const int r0 = (int)id[0] * 8;
            const int c = (int)id[1];
#pragma unroll
            for (int r = 0; r < 8; r++) {
                const int row = r0 + r;
                if (row >= np) break;
                const int pid = pair_d[row];
                const float gv = gu_d[(size_t)row * (size_t)N2_ + c];
                const float uv = gu_d[(size_t)row * (size_t)N2_ + N_ + c];
                h[(size_t)pid * (size_t)hs + c] = (gv / (1.f + sycl::exp(-gv))) * uv;
            }
        });
    }
    return true;
}

} // namespace

void moe_dpas_ocl_release(sycl::queue &q) {
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_states.find(&q);
    if (it == g_states.end()) return;
    ocl_queue_state &st = *it->second;
    q.wait();
    for (auto &slot : st.k) destroy_slot(slot);
    for (auto &slot : st.kf) destroy_slot(slot);
    for (auto &slot : st.kr) destroy_slot(slot);
    for (auto &slot : st.kq) destroy_slot(slot);
    for (auto &slot : st.kq4) destroy_slot(slot);
    for (auto &slot : st.ki4) destroy_slot(slot);
    auto fr = [&](auto *p) { if (p) sycl::free(p, q); };
    fr(st.ap); fr(st.asaT); fr(st.axT); fr(st.src_row); fr(st.cfg_c); fr(st.cfg_h);
    for (plan_buf *pb : {&st.p2, &st.p4}) {
        fr(pb->te); fr(pb->tap); fr(pb->tor); fr(pb->tv);
    }
    g_states.erase(it);
}

bool moe_dpas_ocl_gate_up_layer_launch(sycl::queue &q, const uint8_t *bank_g, size_t gp,
                                       const int32_t *off_dev, int n_expert, const int32_t *pair_dev,
                                       const int8_t *tok_xq, const uint16_t *tok_asa,
                                       const float *tok_xs, float *gu, float *h, int h_stride,
                                       int rows_total, int K, int N, int np, int top_k, bool cb4) {
    (void)rows_total;
    if (!bank_g || !gp || !off_dev || n_expert <= 0 || n_expert > 256 || !pair_dev || !tok_xq ||
        !tok_asa || !tok_xs || !gu || !h || np <= 0 || K <= 0 || N <= 0 || (K % 32) != 0 ||
        (N % 16) != 0 || top_k <= 0 || h_stride < N) {
        return false;
    }
    const int N2 = 2 * N;
    const int ng = K / 32;
    const int nE = n_expert;

    std::lock_guard<std::mutex> lk(g_mu);
    ocl_queue_state *st = get_state(q);
    if (!st) return false;
    // Default single MT4/NT4 W48 variant; fused gate/up->h by default (FUSE_GU=0 A/B).
    const kernel_slot *cold = cb4 ? &st->k[3] : &st->k[1];
    const kernel_slot *hot = cold;
    const char *fuse_env = si::env::str("PF_Q4_DPAS_OCL_FUSE_GU");
    const char *nooff_env = si::env::str("PF_Q4_DPAS_OCL_CB4_NOOFF");
    const bool cb4_nooff = !(nooff_env && std::atoi(nooff_env) == 0);
    const int fslot = cb4 ? ((cb4_nooff && st->kf[2].loaded) ? 2 : 1) : 0;
    bool use_fuse = !(fuse_env && std::atoi(fuse_env) == 0) && st->kf[fslot].loaded;
    const char *uf = si::env::str("PF_Q4_DPAS_OCL_FORCE_U4_MT");
    if (uf && std::atoi(uf) == 2 && (cb4 ? st->k[2].loaded : st->k[0].loaded)) {
        cold = hot = cb4 ? &st->k[2] : &st->k[0];
        use_fuse = false;
    }
    if (use_fuse) cold = hot = &st->kf[fslot];
    if (!cold->loaded) return false;
    const char *cb4_env = si::env::str("PF_Q4_DPAS_OCL_CB4");
    if (cb4 && cb4_env && std::atoi(cb4_env) == 0) return false;
    const int mode = 1;

    const int cold_tile = cold->mt * 8, hot_tile = hot->mt * 8;
    const int cap_rows = np + 7 * nE + 32; // max sum(align8(pe)) + 32-row pad
    const int max_tc = np / cold_tile + nE + 2;
    const int max_th = np / hot_tile + nE + 2;
    const size_t ap_need = (size_t)K * (size_t)cap_rows;
    const size_t asa_need = (size_t)ng * (size_t)cap_rows;
    if (!ensure_dev(q, st->ap, st->ap_cap, ap_need)) return false;
    if (st->asa_cap < asa_need) {
        if (st->asaT || st->axT) {
            q.wait();
            if (st->asaT) sycl::free(st->asaT, q);
            if (st->axT) sycl::free(st->axT, q);
            st->asaT = st->axT = nullptr;
            st->asa_cap = 0;
        }
        st->asaT = (float *)sycl::malloc_device(asa_need * sizeof(float), q);
        st->axT = (float *)sycl::malloc_device(asa_need * sizeof(float), q);
        if (!st->asaT || !st->axT) return false;
        st->asa_cap = asa_need;
    }
    if (!ensure_dev(q, st->src_row, st->src_row_cap, (size_t)cap_rows)) return false;
    if (st->cfg_cap < 2) {
        if (st->cfg_c) { q.wait(); sycl::free(st->cfg_c, q); }
        if (st->cfg_h) { q.wait(); sycl::free(st->cfg_h, q); }
        st->cfg_c = (int32_t *)sycl::malloc_device(2 * sizeof(int32_t), q);
        st->cfg_h = (int32_t *)sycl::malloc_device(2 * sizeof(int32_t), q);
        st->cfg_cap = (st->cfg_c && st->cfg_h) ? 2 : 0;
        if (!st->cfg_cap) return false;
    }
    if (mode != 2 && !ensure_plan(q, st->p2, (size_t)max_tc)) return false;
    if (mode != 1 && !ensure_plan(q, st->p4, (size_t)max_th)) return false;

    int32_t *src_row = st->src_row;
    int32_t *cfg_c = st->cfg_c, *cfg_h = st->cfg_h;
    int32_t *c_te = st->p2.te, *c_tap = st->p2.tap, *c_tor = st->p2.tor, *c_tv = st->p2.tv;
    int32_t *h_te = st->p4.te, *h_tap = st->p4.tap, *h_tor = st->p4.tor, *h_tv = st->p4.tv;
    const int32_t *offd = off_dev, *paird = pair_dev;
    const int topk = top_k, npx = np, mode_ = mode, nE_ = nE;
    const int ctile = cold_tile, htile = hot_tile;
    const int u4hotmin = 32; // unused single-bucket mode; kept for the split branch

    // Build per-layer expert/tile plan on device: one 256-thread workgroup,
    // thread e owns expert e; prefix sums serial on thread 0 (<256 entries).
    q.submit([&](sycl::handler &hd) {
        sycl::local_accessor<int32_t, 1> lpe(sycl::range<1>(256), hd);
        sycl::local_accessor<int32_t, 1> lpad(sycl::range<1>(256), hd);
        sycl::local_accessor<int32_t, 1> lap0(sycl::range<1>(256), hd);
        sycl::local_accessor<int32_t, 1> lntc(sycl::range<1>(256), hd);
        sycl::local_accessor<int32_t, 1> lnth(sycl::range<1>(256), hd);
        sycl::local_accessor<int32_t, 1> lcoff(sycl::range<1>(256), hd);
        sycl::local_accessor<int32_t, 1> lhoff(sycl::range<1>(256), hd);
        hd.parallel_for(sycl::nd_range<1>(256, 256), [=](sycl::nd_item<1> it) {
            const int tid = (int)it.get_local_id(0);
            int pe = 0, pad = 0, nc = 0, nh = 0;
            if (tid < nE_) {
                int p0 = offd[tid], p1 = offd[tid + 1];
                p0 = std::max(0, std::min(npx, p0));
                p1 = std::max(p0, std::min(npx, p1));
                pe = p1 - p0;
                pad = (pe + 7) & ~7;
                if (pe > 0) {
                    if (mode_ == 1) nc = (pe + ctile - 1) / ctile;
                    else if (mode_ == 2) nh = (pe + htile - 1) / htile;
                    else if (pe >= u4hotmin) nh = (pe + htile - 1) / htile;
                    else nc = (pe + ctile - 1) / ctile;
                }
            }
            lpe[tid] = pe;
            lpad[tid] = pad;
            lntc[tid] = nc;
            lnth[tid] = nh;
            sycl::group_barrier(it.get_group());
            if (tid == 0) {
                int ap = 0, tc = 0, th = 0;
                for (int e = 0; e < nE_; e++) {
                    lap0[e] = ap;
                    lcoff[e] = tc;
                    lhoff[e] = th;
                    ap += lpad[e];
                    tc += lntc[e];
                    th += lnth[e];
                }
                const int Ms = ap + 32;
                cfg_c[0] = Ms;
                cfg_c[1] = tc;
                cfg_h[0] = Ms;
                cfg_h[1] = th;
                for (int r = ap; r < Ms; r++) src_row[r] = -1;
            }
            sycl::group_barrier(it.get_group());
            if (tid < nE_) {
                pe = lpe[tid];
                if (pe <= 0) return;
                int p0 = offd[tid], p1 = offd[tid + 1];
                p0 = std::max(0, std::min(npx, p0));
                p1 = std::max(p0, std::min(npx, p1));
                pad = lpad[tid];
                const int ap0 = lap0[tid];
                for (int r = 0; r < pad; r++) {
                    int s = -1;
                    if (r < pe) s = paird[p0 + r] / topk;
                    src_row[ap0 + r] = s;
                }
                if (lnth[tid] > 0) {
                    const int ntl = lnth[tid];
                    int t = lhoff[tid];
                    for (int rt = 0; rt < ntl; rt++, t++) {
                        h_te[t] = tid;
                        h_tap[t] = ap0 + rt * htile;
                        h_tor[t] = p0 + rt * htile;
                        h_tv[t] = std::min(htile, pe - rt * htile);
                    }
                } else if (lntc[tid] > 0) {
                    const int ntl = lntc[tid];
                    int t = lcoff[tid];
                    for (int rt = 0; rt < ntl; rt++, t++) {
                        c_te[t] = tid;
                        c_tap[t] = ap0 + rt * ctile;
                        c_tor[t] = p0 + rt * ctile;
                        c_tv[t] = std::min(ctile, pe - rt * ctile);
                    }
                }
            }
        });
    });
    if (!q.is_in_order()) q.wait();

    const int8_t *src_xq = tok_xq;
    const uint16_t *src_asa = tok_asa;
    const float *src_xs = tok_xs;
    uint8_t *ap_d = st->ap;
    float *asa_d = st->asaT;
    float *ax_d = st->axT;
    const int K_ = K, ng_ = ng, MsMax = cap_rows;
    // Pack AP and (for the first ng y-slices) asaT/axT in one launch.
    q.parallel_for(sycl::range<2>((size_t)((MsMax + 3) / 4), (size_t)(K_ / 16)), [=](sycl::id<2> id) {
        const int Ms = cfg_c[0];
        const int ap0 = (int)id[0] * 4;
        if (ap0 >= Ms) return;
        const int k4b = (int)id[1] * 4;
        int srow[4];
#pragma unroll
        for (int r = 0; r < 4; r++) {
            const int ap = ap0 + r;
            srow[r] = (ap < Ms) ? src_row[ap] : -1;
        }
        sycl::uint4 v[4];
#pragma unroll
        for (int r = 0; r < 4; r++) {
            if (srow[r] >= 0)
                v[r] = *reinterpret_cast<const sycl::uint4 *>(
                    reinterpret_cast<const uint8_t *>(src_xq) +
                    (size_t)srow[r] * (size_t)K_ + (size_t)k4b * 4);
            else
                v[r] = sycl::uint4(0, 0, 0, 0);
        }
        const uint32_t vv[4][4] = {{v[0].x(), v[0].y(), v[0].z(), v[0].w()},
                                   {v[1].x(), v[1].y(), v[1].z(), v[1].w()},
                                   {v[2].x(), v[2].y(), v[2].z(), v[2].w()},
                                   {v[3].x(), v[3].y(), v[3].z(), v[3].w()}};
#pragma unroll
        for (int g4 = 0; g4 < 4; g4++) {
            const int k4 = k4b + g4;
            if (k4 >= K_ / 4) break;
            if (ap0 + 4 <= Ms) {
                *reinterpret_cast<sycl::uint4 *>(
                    ap_d + ((size_t)k4 * (size_t)Ms + (size_t)ap0) * 4) =
                    sycl::uint4(vv[0][g4], vv[1][g4], vv[2][g4], vv[3][g4]);
            } else {
                for (int r = 0; r < 4; r++) {
                    const int ap = ap0 + r;
                    if (ap < Ms)
                        *reinterpret_cast<uint32_t *>(
                            ap_d + ((size_t)k4 * (size_t)Ms + (size_t)ap) * 4) = vv[r][g4];
                }
            }
        }
        if (k4b < ng_) {
            float av[4][4], xv[4][4];
#pragma unroll
            for (int r = 0; r < 4; r++) {
                for (int g4 = 0; g4 < 4; g4++) { av[r][g4] = 0.f; xv[r][g4] = 0.f; }
                if (srow[r] >= 0) {
                    const sycl::half4 ha = *reinterpret_cast<const sycl::half4 *>(
                        reinterpret_cast<const sycl::half *>(src_asa) +
                        (size_t)srow[r] * (size_t)ng_ + (size_t)k4b);
                    const sycl::float4 xf = *reinterpret_cast<const sycl::float4 *>(
                        src_xs + (size_t)srow[r] * (size_t)ng_ + (size_t)k4b);
                    const float haf[4] = {(float)ha.x(), (float)ha.y(), (float)ha.z(), (float)ha.w()};
                    const float xff[4] = {xf.x(), xf.y(), xf.z(), xf.w()};
#pragma unroll
                    for (int g4 = 0; g4 < 4; g4++) {
                        av[r][g4] = haf[g4];
                        xv[r][g4] = haf[g4] * xff[g4];
                    }
                }
            }
#pragma unroll
            for (int g4 = 0; g4 < 4; g4++) {
                const int k4 = k4b + g4;
                if (k4 >= ng_) break;
                if (ap0 + 4 <= Ms) {
                    *reinterpret_cast<sycl::float4 *>(
                        asa_d + (size_t)k4 * (size_t)Ms + (size_t)ap0) =
                        sycl::float4(av[0][g4], av[1][g4], av[2][g4], av[3][g4]);
                    *reinterpret_cast<sycl::float4 *>(
                        ax_d + (size_t)k4 * (size_t)Ms + (size_t)ap0) =
                        sycl::float4(xv[0][g4], xv[1][g4], xv[2][g4], xv[3][g4]);
                } else {
                    for (int r = 0; r < 4; r++) {
                        const int ap = ap0 + r;
                        if (ap < Ms) {
                            asa_d[(size_t)k4 * (size_t)Ms + (size_t)ap] = av[r][g4];
                            ax_d[(size_t)k4 * (size_t)Ms + (size_t)ap] = xv[r][g4];
                        }
                    }
                }
            }
        }
    });
    if (!q.is_in_order()) q.wait();

    const int nx_cold = N2 / (cold->nt * 8), nx_hot = N2 / (hot->nt * 8);
    if ((mode != 2 && (N2 % (cold->nt * 8)) != 0) || (mode != 1 && (N2 % (hot->nt * 8)) != 0))
        return false;
    try {
        if (mode != 2)
            submit_plan(q, *cold, st->p2, cfg_c, max_tc, nx_cold, bank_g, (uint64_t)gp, st->ap,
                        st->asaT, st->axT, use_fuse ? (void *)h : (void *)gu, pair_dev,
                        use_fuse ? h_stride : N2, K, N2, ng);
        if (mode != 1)
            submit_plan(q, *hot, st->p4, cfg_h, max_th, nx_hot, bank_g, (uint64_t)gp, st->ap,
                        st->asaT, st->axT, use_fuse ? (void *)h : (void *)gu, pair_dev,
                        use_fuse ? h_stride : N2, K, N2, ng);
    } catch (const std::exception &e) {
        si::logf("[dpas-ocl] launch failed: %s - fallback\n", e.what());
        return false;
    }
    if (use_fuse) return true;
    if (!q.is_in_order()) q.wait();

    const float *gu_d = gu;
    const int32_t *pair_d = pair_dev;
    const int N_ = N, N2_ = N2, hs = h_stride;
    const int rgroups = (np + 7) / 8;
    if ((hs % 4) == 0 && (N2_ % 4) == 0 && (N_ % 4) == 0) {
        q.parallel_for(sycl::range<2>((size_t)rgroups, (size_t)(N_ / 4)), [=](sycl::id<2> id) {
            const int r0 = (int)id[0] * 8;
            const int c4 = (int)id[1] * 4;
#pragma unroll
            for (int r = 0; r < 8; r++) {
                const int row = r0 + r;
                if (row >= np) break;
                const int pid = pair_d[row];
                const sycl::float4 gv = *reinterpret_cast<const sycl::float4 *>(
                    gu_d + (size_t)row * (size_t)N2_ + c4);
                const sycl::float4 uv = *reinterpret_cast<const sycl::float4 *>(
                    gu_d + (size_t)row * (size_t)N2_ + N_ + c4);
                sycl::float4 o;
                o.x() = (gv.x() / (1.f + sycl::exp(-gv.x()))) * uv.x();
                o.y() = (gv.y() / (1.f + sycl::exp(-gv.y()))) * uv.y();
                o.z() = (gv.z() / (1.f + sycl::exp(-gv.z()))) * uv.z();
                o.w() = (gv.w() / (1.f + sycl::exp(-gv.w()))) * uv.w();
                *reinterpret_cast<sycl::float4 *>(h + (size_t)pid * (size_t)hs + c4) = o;
            }
        });
    } else {
        q.parallel_for(sycl::range<2>((size_t)rgroups, (size_t)N_), [=](sycl::id<2> id) {
            const int r0 = (int)id[0] * 8;
            const int c = (int)id[1];
#pragma unroll
            for (int r = 0; r < 8; r++) {
                const int row = r0 + r;
                if (row >= np) break;
                const int pid = pair_d[row];
                const float gv = gu_d[(size_t)row * (size_t)N2_ + c];
                const float uv = gu_d[(size_t)row * (size_t)N2_ + N_ + c];
                h[(size_t)pid * (size_t)hs + c] = (gv / (1.f + sycl::exp(-gv))) * uv;
            }
        });
    }
    return true;
}

// Uniform 4-bit down store (PF_Q4_U4_ALL): single-plane w4t layout
// ([N][K/2] nibbles + f16 step/off), direct pair-id output.  Same direct DPAS
// kernel shape as dn_i8 but reading 4-bit weights with the offset correction.
bool moe_dpas_ocl_down_u4_layer_launch(
        sycl::queue &q, const uint8_t *bank_d, size_t pd, const int32_t *off_dev, int n_expert,
        const int32_t *pair_dev, const int8_t *tok_xq, const uint16_t *tok_asa,
        const float *tok_xs, float *acc, int out_stride, int rows_total, int K, int N, int np,
        const float *src_f32, int src_f32_stride) {
    (void)rows_total;
    const char *e = si::env::str("PF_Q4_DPAS_OCL_DN_U4");
    if (e && std::atoi(e) == 0) return false;
    if (si::w4_group() != 32) return false;
    std::lock_guard<std::mutex> lk(g_mu);
    return raw_layer_launch_locked(q, 129, bank_d, pd, bank_d, pd, nullptr, off_dev, n_expert,
                                   pair_dev, tok_xq, tok_asa, tok_xs, acc, out_stride, nullptr, 0,
                                   K, N, np, 0, true, false, src_f32, src_f32_stride);
}

bool moe_dpas_ocl_gate_up_q5_layer_launch(
        sycl::queue &q, const uint8_t *bank_g, size_t gp, const uint8_t *bank_u, size_t gu_p,
        const int32_t *smap, const int32_t *off_dev, int n_expert, const int32_t *pair_dev,
        const int8_t *tok_xq, const uint16_t *tok_asa, const float *tok_xs, float *gu, float *h,
        int h_stride, int rows_total, int K, int N, int np, int top_k) {
    (void)rows_total;
    std::lock_guard<std::mutex> lk(g_mu);
    return raw_layer_launch_locked(q, 5, bank_g, gp, bank_u, gu_p, smap, off_dev, n_expert,
                                   pair_dev, tok_xq, tok_asa, tok_xs, gu, 2 * N, h, h_stride, K, N,
                                   np, top_k, false, true);
}

bool moe_dpas_ocl_gate_up_q4_layer_launch(
        sycl::queue &q, const uint8_t *bank_g, size_t gp, const uint8_t *bank_u, size_t gu_p,
        const int32_t *smap, const int32_t *off_dev, int n_expert, const int32_t *pair_dev,
        const int8_t *tok_xq, const uint16_t *tok_asa, const float *tok_xs, float *gu, float *h,
        int h_stride, int rows_total, int K, int N, int np, int top_k) {
    (void)rows_total;
    std::lock_guard<std::mutex> lk(g_mu);
    return raw_layer_launch_locked(q, 12, bank_g, gp, bank_u, gu_p, smap, off_dev, n_expert,
                                   pair_dev, tok_xq, tok_asa, tok_xs, gu, 2 * N, h, h_stride, K, N,
                                   np, top_k, false, true);
}

bool moe_dpas_ocl_gate_up_iq4xs_layer_launch(
        sycl::queue &q, const uint8_t *bank_g, size_t gp, const uint8_t *bank_u, size_t gu_p,
        const int32_t *smap, const int32_t *off_dev, int n_expert, const int32_t *pair_dev,
        const int8_t *tok_xq, const uint16_t *tok_asa, const float *tok_xs, float *gu, float *h,
        int h_stride, int rows_total, int K, int N, int np, int top_k) {
    (void)rows_total;
    std::lock_guard<std::mutex> lk(g_mu);
    return raw_layer_launch_locked(q, 23, bank_g, gp, bank_u, gu_p, smap, off_dev, n_expert,
                                   pair_dev, tok_xq, tok_asa, tok_xs, gu, 2 * N, h, h_stride, K, N,
                                   np, top_k, false, true);
}

bool moe_dpas_ocl_down_q5_layer_launch(
        sycl::queue &q, const uint8_t *bank_d, size_t pd, const int32_t *smap,
        const int32_t *off_dev, int n_expert, const int32_t *pair_dev, const int8_t *tok_xq,
        const uint16_t *tok_asa, const float *tok_xs, float *acc, int out_stride, int rows_total,
        int K, int N, int np, const float *src_f32, int src_f32_stride) {
    (void)rows_total;
    std::lock_guard<std::mutex> lk(g_mu);
    return raw_layer_launch_locked(q, 5, bank_d, pd, bank_d, pd, smap, off_dev, n_expert, pair_dev,
                                   tok_xq, tok_asa, tok_xs, acc, out_stride, nullptr, 0, K, N, np,
                                   0, true, false, src_f32, src_f32_stride);
}

bool moe_dpas_ocl_down_q6_layer_launch(
        sycl::queue &q, const uint8_t *bank_d, size_t pd, const int32_t *smap,
        const int32_t *off_dev, int n_expert, const int32_t *pair_dev, const int8_t *tok_xq,
        const uint16_t *tok_asa, const float *tok_xs, float *acc, int out_stride, int rows_total,
        int K, int N, int np, const float *src_f32, int src_f32_stride) {
    (void)rows_total;
    std::lock_guard<std::mutex> lk(g_mu);
    return raw_layer_launch_locked(q, 6, bank_d, pd, bank_d, pd, smap, off_dev, n_expert, pair_dev,
                                   tok_xq, tok_asa, tok_xs, acc, out_stride, nullptr, 0, K, N, np,
                                   0, true, false, src_f32, src_f32_stride);
}

// Predecoded int8 down store (Q6_K converted to signed int8 with one f16 scale
// per 32-value group; values [N][K] then scale [ng][N] per expert).  Single
// full-expert plane, no slot map: smap is null and kernel slot is the expert.
bool moe_dpas_ocl_down_i8_layer_launch(
        sycl::queue &q, const uint8_t *bank_d, size_t pd, const int32_t *off_dev, int n_expert,
        const int32_t *pair_dev, const int8_t *tok_xq, const uint16_t *tok_asa,
        const float *tok_xs, float *acc, int out_stride, int rows_total, int K, int N, int np,
        const float *src_f32, int src_f32_stride) {
    (void)rows_total;
    const char *e = si::env::str("PF_Q4_DPAS_OCL_DN_I8");
    if (e && std::atoi(e) == 0) return false;
    std::lock_guard<std::mutex> lk(g_mu);
    return raw_layer_launch_locked(q, 128, bank_d, pd, bank_d, pd, nullptr, off_dev, n_expert,
                                   pair_dev, tok_xq, tok_asa, tok_xs, acc, out_stride, nullptr, 0,
                                   K, N, np, 0, true, false, src_f32, src_f32_stride);
}

#else
void moe_dpas_ocl_release(sycl::queue &) {}
bool moe_dpas_ocl_gate_up_layer_launch(sycl::queue &, const uint8_t *, size_t, const int32_t *,
                                       int, const int32_t *, const int8_t *, const uint16_t *,
                                       const float *, float *, float *, int, int, int, int, int,
                                       int, bool) {
    return false;
}
bool moe_dpas_ocl_gate_up_q5_layer_launch(
        sycl::queue &, const uint8_t *, size_t, const uint8_t *, size_t, const int32_t *,
        const int32_t *, int, const int32_t *, const int8_t *, const uint16_t *, const float *,
        float *, float *, int, int, int, int, int, int) {
    return false;
}
bool moe_dpas_ocl_gate_up_q4_layer_launch(
        sycl::queue &, const uint8_t *, size_t, const uint8_t *, size_t, const int32_t *,
        const int32_t *, int, const int32_t *, const int8_t *, const uint16_t *, const float *,
        float *, float *, int, int, int, int, int, int) {
    return false;
}
bool moe_dpas_ocl_gate_up_iq4xs_layer_launch(
        sycl::queue &, const uint8_t *, size_t, const uint8_t *, size_t, const int32_t *,
        const int32_t *, int, const int32_t *, const int8_t *, const uint16_t *, const float *,
        float *, float *, int, int, int, int, int, int) {
    return false;
}
bool moe_dpas_ocl_down_q5_layer_launch(
        sycl::queue &, const uint8_t *, size_t, const int32_t *, const int32_t *, int,
        const int32_t *, const int8_t *, const uint16_t *, const float *, float *, int, int, int,
        int, int, const float *, int) {
    return false;
}
bool moe_dpas_ocl_down_q6_layer_launch(
        sycl::queue &, const uint8_t *, size_t, const int32_t *, const int32_t *, int,
        const int32_t *, const int8_t *, const uint16_t *, const float *, float *, int, int, int,
        int, int, const float *, int) {
    return false;
}
bool moe_dpas_ocl_down_i8_layer_launch(
        sycl::queue &, const uint8_t *, size_t, const int32_t *, int, const int32_t *,
        const int8_t *, const uint16_t *, const float *, float *, int, int, int, int, int, const float *, int) {
    return false;
}
bool moe_dpas_ocl_down_u4_layer_launch(
        sycl::queue &, const uint8_t *, size_t, const int32_t *, int, const int32_t *,
        const int8_t *, const uint16_t *, const float *, float *, int, int, int, int, int, const float *, int) {
    return false;
}
#endif
} // namespace si
