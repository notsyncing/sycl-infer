// Loader/launcher for the embedded dense OpenCL DPAS kernels (dense_ocl.cl,
// built by ocloc in CMake and embedded as a Level-Zero native module, same
// pattern as moe_dpas_ocl/attn_dpas_f16).  The kernel is pure over its device
// operands (SLM is per-workgroup private, no persistent scratch): stage-safe.
#include "kernels.h"

#include "device/device_profile.h"
#include "log.h"
#include "common/env.h"
#include "dense_ocl_zebin.h"
#include "dense_ocl_compact_zebin.h"
#include "dense_ocl_tail_zebin.h"

#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>

#ifdef SI_HAVE_DPAS_OCL
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/ext/oneapi/experimental/raw_kernel_arg.hpp>
#include <level_zero/ze_api.h>

namespace si {
namespace {
struct dense_slot {
    bool tried = false;
    bool ok = false;
    ze_module_handle_t mod = nullptr;
    ze_kernel_handle_t zk = nullptr;
    std::unique_ptr<sycl::kernel> sk;
    int wg = 64;
};
struct dense_state {
    dense_slot k_i8;
    dense_slot k_bf16;
    dense_slot k_peak;
    dense_slot k_pack;
    dense_slot k_s8ap;
    dense_slot k_u4;
    dense_slot k_u4t;
    dense_slot k_u4i4;
    dense_slot k_u4i4t;
    dense_slot k_k5;
    dense_slot k_k5t;
    dense_slot k_k5sb32;
    dense_slot k_k5sb;
    dense_slot k_cb4;
    dense_slot k_cb4t;
    dense_slot k_q6;
    dense_slot k_q6t;
    dense_slot k_q3;
    dense_slot k_q3t;
    dense_slot k_iq3s;
    dense_slot k_iq3st;
    dense_slot k_iq3s_gemv;
    dense_slot k_q2;
    dense_slot k_q2t;
    dense_slot k_packf16;
    dense_slot k_packoff;
    dense_slot k_corrf16;
    int8_t * ap = nullptr;
    size_t ap_cap = 0;
    float * asat = nullptr;
    size_t asat_cap = 0;
    float * axt = nullptr;
    size_t axt_cap = 0;
    uint32_t * ap2 = nullptr;
    size_t ap2_cap = 0;
    ushort * offb = nullptr;
    size_t offb_cap = 0;
    bool failed = false;
};

// Must match the *_MT/_NT defaults in dense_ocl.cl.
constexpr int kDenseMt = 4, kDenseNt = 4;
constexpr int kU4Mt = 8, kU4Nt = 2;
constexpr int kK5Mt = 8, kK5Nt = 2;
constexpr int kK5SbMt = 4, kK5SbNt = 2;
constexpr int kCb4Mt = 8, kCb4Nt = 2;
constexpr int kQ6Mt = 8, kQ6Nt = 2;
constexpr int kQ3Mt = 8, kQ3Nt = 2;
constexpr int kIq3sMt = 8, kIq3sNt = 2;
constexpr int kCorrMt = 8, kCorrNt = 2;
constexpr int kQ2Mt = 8, kQ2Nt = 2;

// Pack xq [M][K] int8 into the DPAS A layout AP[k4][Mpad][4] and the per-group
// scale planes ASAT[ng][Mpad] (f32 asa), AXT[ng][Mpad] (asa*xs) into per-queue
// scratch.  Pure device work on the queue; no host allocation.
static bool dense_pack_ap(dense_state * st, sycl::queue & q, const int8_t * xq, const uint16_t * asa,
                          const float * xs, int M, int K, int Mpad, int ng, bool has_xs) {
    if (!st || !st->k_pack.ok) return false;
    const size_t ap_need = (size_t)Mpad * (size_t)K;
    const size_t sc_need = (size_t)Mpad * (size_t)ng;
    if (ap_need > st->ap_cap) {
        if (st->ap) sycl::free(st->ap, q);
        st->ap = sycl::malloc_device<int8_t>(ap_need, q);
        st->ap_cap = st->ap ? ap_need : 0;
    }
    if (sc_need > st->asat_cap) {
        if (st->asat) sycl::free(st->asat, q);
        if (st->axt) sycl::free(st->axt, q);
        st->asat = sycl::malloc_device<float>(sc_need, q);
        st->axt = sycl::malloc_device<float>(sc_need, q);
        st->asat_cap = st->asat ? sc_need : 0;
        st->axt_cap = st->axt ? sc_need : 0;
    }
    if (!st->ap || !st->asat || !st->axt) return false;
    const long pack_work = (long)(K / 4) * Mpad + (long)ng * Mpad;
    const int pwg = st->k_pack.wg;
    void * pxq = (void *)xq, * pasa = (void *)asa;
    void * pxs = (void *)(xs ? (const void *)xs : (const void *)st->axt);
    void * pap = (void *)st->ap, * pasat = (void *)st->asat, * paxt = (void *)st->axt;
    int iM = M, iMpad = Mpad, iK = K, ing = ng, i_has_xs = has_xs ? 1 : 0;
    q.submit([&](sycl::handler & h) {
        int idx = 0;
        auto reg = [&](const void * p_, size_t sz) {
            h.set_arg(idx++, sycl::ext::oneapi::experimental::raw_kernel_arg(p_, sz));
        };
        reg(&pxq, sizeof(pxq));
        reg(&pasa, sizeof(pasa));
        reg(&pxs, sizeof(pxs));
        reg(&pap, sizeof(pap));
        reg(&pasat, sizeof(pasat));
        reg(&paxt, sizeof(paxt));
        reg(&iM, sizeof(iM));
        reg(&iMpad, sizeof(iMpad));
        reg(&iK, sizeof(iK));
        reg(&ing, sizeof(ing));
        reg(&i_has_xs, sizeof(i_has_xs));
        h.parallel_for(sycl::nd_range<1>((size_t)((pack_work + pwg - 1) / pwg) * pwg, pwg), *st->k_pack.sk);
    });
    return true;
}
std::map<const sycl::queue *, std::unique_ptr<dense_state>> g_states;
std::mutex g_mu;

bool load_dense_kernel(sycl::queue & q, dense_slot & s, const char * name, int force_wg = 0, int module = 0) {
    if (s.tried) {
        return s.ok;
    }
    s.tried = true;
    const unsigned char * zb = module == 1 ? dense_ocl_compact_zebin::kZebin
                                           : (module == 2 ? dense_ocl_tail_zebin::kZebin : dense_ocl_zebin::kZebin);
    const size_t zsz = module == 1 ? dense_ocl_compact_zebin::kZebinSize
                                   : (module == 2 ? dense_ocl_tail_zebin::kZebinSize : dense_ocl_zebin::kZebinSize);
    if (zsz == 0) {
        return false;
    }
    try {
        ze_context_handle_t zctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
        ze_device_handle_t zdev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_device());
        ze_module_desc_t md{};
        md.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
        md.format = ZE_MODULE_FORMAT_NATIVE;
        md.inputSize = zsz;
        md.pInputModule = zb;
        if (zeModuleCreate(zctx, zdev, &md, &s.mod, nullptr) != ZE_RESULT_SUCCESS) {
            return false;
        }
        ze_kernel_desc_t kd{};
        kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
        kd.pKernelName = name;
        if (zeKernelCreate(s.mod, &kd, &s.zk) != ZE_RESULT_SUCCESS) {
            zeModuleDestroy(s.mod);
            s.mod = nullptr;
            return false;
        }
        s.wg = force_wg > 0 ? force_wg : si::env::i32("PF_DENSE_OCL_WG", 32);
        s.wg = std::max(8, std::min(256, (s.wg / 8) * 8));
        zeKernelSetGroupSize(s.zk, (uint32_t)s.wg, 1, 1);
        auto kb = sycl::make_kernel_bundle<sycl::backend::ext_oneapi_level_zero,
                                           sycl::bundle_state::executable>(
                sycl::backend_input_t<sycl::backend::ext_oneapi_level_zero,
                                      sycl::kernel_bundle<sycl::bundle_state::executable>>{
                        s.mod, sycl::ext::oneapi::level_zero::ownership::keep},
                q.get_context());
        auto sk = sycl::make_kernel<sycl::backend::ext_oneapi_level_zero>(
                sycl::backend_input_t<sycl::backend::ext_oneapi_level_zero, sycl::kernel>{
                        kb, s.zk, sycl::ext::oneapi::level_zero::ownership::keep},
                q.get_context());
        s.sk = std::make_unique<sycl::kernel>(std::move(sk));
        s.ok = true;
    } catch (...) {
        s.ok = false;
    }
    return s.ok;
}

// Creates/fetches the per-queue dense state.  Caller holds g_mu; this is the
// only path that touches g_states or loads the embedded module.  Each queue
// owns its own kernel handles and activation/correction scratch buffers, so
// stage threads running on distinct queues share no mutable state.
dense_state * get_dense_state_locked(sycl::queue & q) {
    auto it = g_states.find(&q);
    if (it != g_states.end()) {
        return it->second->failed ? nullptr : it->second.get();
    }
    auto st = std::make_unique<dense_state>();
    const auto & dp = si::dev::for_queue(q);
    if (std::strcmp(dp.key, "arc_a770") != 0
        || q.get_device().get_backend() != sycl::backend::ext_oneapi_level_zero
        || !load_dense_kernel(q, st->k_i8, "dense_i8_gemm")) {
        st->failed = true;
        auto * raw = st.get();
        g_states.emplace(&q, std::move(st));
        return raw->failed ? nullptr : raw;
    }
    if (!load_dense_kernel(q, st->k_bf16, "dense_bf16_gemm")) {
        st->failed = true;
        auto * raw = st.get();
        g_states.emplace(&q, std::move(st));
        return raw->failed ? nullptr : raw;
    }
    load_dense_kernel(q, st->k_pack, "dense_pack_ap_i8");
    load_dense_kernel(q, st->k_s8ap, "dense_s8_gemm_ap");
    load_dense_kernel(q, st->k_u4, "dense_u4_gemm_ap");
    load_dense_kernel(q, st->k_u4i4, "dense_u4_i4_gemm_ap");
    load_dense_kernel(q, st->k_k5, "dense_k5_gemm_ap");
    load_dense_kernel(q, st->k_k5sb, "dense_k5_gemm_sb", 64, 1);
    load_dense_kernel(q, st->k_k5sb32, "dense_k5_gemm_sb", 32, 1);
    load_dense_kernel(q, st->k_cb4, "dense_cb4_gemm_ap");
    load_dense_kernel(q, st->k_q6, "dense_q6_gemm_ap");
    load_dense_kernel(q, st->k_q3, "dense_q3_gemm_ap");
    load_dense_kernel(q, st->k_iq3s, "dense_iq3s_gemm_ap");
    load_dense_kernel(q, st->k_iq3s_gemv, "dense_iq3s_gemv");
    load_dense_kernel(q, st->k_q2, "dense_q2_gemm_ap");
    load_dense_kernel(q, st->k_u4t, "dense_u4_gemm_ap", 0, 2);
    load_dense_kernel(q, st->k_u4i4t, "dense_u4_i4_gemm_ap", 0, 2);
    load_dense_kernel(q, st->k_k5t, "dense_k5_gemm_ap", 0, 2);
    load_dense_kernel(q, st->k_cb4t, "dense_cb4_gemm_ap", 0, 2);
    load_dense_kernel(q, st->k_q6t, "dense_q6_gemm_ap", 0, 2);
    load_dense_kernel(q, st->k_q3t, "dense_q3_gemm_ap", 0, 2);
    load_dense_kernel(q, st->k_iq3st, "dense_iq3s_gemm_ap", 0, 2);
    load_dense_kernel(q, st->k_q2t, "dense_q2_gemm_ap", 0, 2);
    load_dense_kernel(q, st->k_packf16, "dense_pack_f16_ap");
    load_dense_kernel(q, st->k_packoff, "dense_pack_off_f16");
    if (st->k_packoff.ok) {
        // dense_pack_off_f16 is written for exactly 32 threads (32x4 tile).
        st->k_packoff.wg = 32;
        zeKernelSetGroupSize(st->k_packoff.zk, 32, 1, 1);
    }
    load_dense_kernel(q, st->k_corrf16, "dense_corr_f16_gemm");
    if (si::env::flag("PF_DENSE_OCL_PEAK") && !load_dense_kernel(q, st->k_peak, "dense_i8_peak")) {
        st->failed = true;
        auto * raw = st.get();
        g_states.emplace(&q, std::move(st));
        return raw->failed ? nullptr : raw;
    }
    auto * raw = st.get();
    g_states.emplace(&q, std::move(st));
    return raw;
}

// Hot path: a thread-local per-queue cache holds the already-initialized state
// pointer, so every launch after the first one for that (thread, queue) does a
// lock-free lookup.  The global mutex only guards first-touch initialization
// of a queue's state; stage threads use distinct queues and therefore distinct
// dense_state instances (module handles + scratch buffers are per queue).
dense_state * get_dense_state(sycl::queue & q) {
    thread_local std::unordered_map<const sycl::queue *, dense_state *> tls_cache;
    auto it = tls_cache.find(&q);
    if (it != tls_cache.end()) {
        return it->second;
    }
    dense_state * raw = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        raw = get_dense_state_locked(q);
    }
    tls_cache.emplace(&q, raw);
    return raw;
}
} // namespace

bool dense_ocl_enabled(sycl::queue & q) {
    static const bool on = [] {
        const char * e = si::env::str("PF_DENSE_OCL");
        return !e || std::atoi(e) != 0;
    }();
    return on && si::dev::has_dpas_for_queue(q);
}

bool dense_ocl_i8_gemm_launch(sycl::queue & q, const int8_t * w, const uint16_t * scale, const int8_t * xq,
                              const uint16_t * asa, int M, int K, int N, float * out, int out_stride,
                              const float * residual, float alpha) {
    if (!w || !scale || !xq || !asa || !out || M <= 0 || K <= 0 || N <= 0 || (K % 32) != 0 || !dense_ocl_enabled(q)) {
        return false;
    }
    dense_state * st = get_dense_state(q);
    if (!st) {
        return false;
    }
    if (st->k_s8ap.ok && st->k_pack.ok) {
        const int tileM = kDenseMt * 8, tileN = kDenseNt * 8;
        const int my = (M + tileM - 1) / tileM;
        const int nx = (N + tileN - 1) / tileN;
        const int Mpad = my * tileM;
        const int ng = K / 32;
        if (!dense_pack_ap(st, q, xq, asa, nullptr, M, K, Mpad, ng, false)) return false;
        void * pw = (void *)w, * psc = (void *)scale, * pout = (void *)out;
        void * pres = (void *)(residual ? residual : out);
        void * pap = (void *)st->ap, * pasat = (void *)st->asat;
        int i_stride = out_stride, iM = M, iMpad = Mpad, iK = K, iN = N, ing = ng, i_my = my, i_nx = nx;
        int i_res = residual ? 1 : 0;
        float falpha = alpha;
        const int wg = st->k_s8ap.wg;
        const int nsub = wg / 8;
        const size_t nwg = ((size_t)my * nx + nsub - 1) / nsub;
        q.submit([&](sycl::handler & h) {
            int idx = 0;
            auto reg = [&](const void * p_, size_t sz) {
                h.set_arg(idx++, sycl::ext::oneapi::experimental::raw_kernel_arg(p_, sz));
            };
            reg(&pap, sizeof(pap));
            reg(&pasat, sizeof(pasat));
            reg(&pw, sizeof(pw));
            reg(&psc, sizeof(psc));
            reg(&pout, sizeof(pout));
            reg(&pres, sizeof(pres));
            reg(&i_stride, sizeof(i_stride));
            reg(&iMpad, sizeof(iMpad));
            reg(&iM, sizeof(iM));
            reg(&iK, sizeof(iK));
            reg(&iN, sizeof(iN));
            reg(&ing, sizeof(ing));
            reg(&i_my, sizeof(i_my));
            reg(&i_nx, sizeof(i_nx));
            reg(&falpha, sizeof(falpha));
            reg(&i_res, sizeof(i_res));
            h.parallel_for(sycl::nd_range<1>(nwg * (size_t)wg, (size_t)wg), *st->k_s8ap.sk);
        });
        return true;
    }
    if (!st->k_i8.ok) {
        return false;
    }
    const int nsub = st->k_i8.wg / 8;
    const int tileN = (nsub / 2) * 32;
    const int nbn = (N + tileN - 1) / tileN;
    const int nbm = (M + 63) / 64;
    const size_t nwg = (size_t)nbn * (size_t)nbm;
    const int ng = K / 32;
    const int wg = st->k_i8.wg;
    void * pw = (void *)w, * psc = (void *)scale, * pxq = (void *)xq, * pasa = (void *)asa, * pout = (void *)out;
    void * pres = (void *)(residual ? residual : out);
    int i_stride = out_stride, iM = M, iK = K, iN = N, i_ng = ng, i_nbn = nbn, i_res = residual ? 1 : 0;
    float falpha = alpha;
    static const bool use_peak = si::env::flag("PF_DENSE_OCL_PEAK");
    const sycl::kernel & sk = use_peak && st->k_peak.ok ? *st->k_peak.sk : *st->k_i8.sk;
    q.submit([&](sycl::handler & h) {
        int idx = 0;
        auto reg = [&](const void * p, size_t sz) {
            h.set_arg(idx++, sycl::ext::oneapi::experimental::raw_kernel_arg(p, sz));
        };
        reg(&pw, sizeof(pw));
        reg(&psc, sizeof(psc));
        reg(&pxq, sizeof(pxq));
        reg(&pasa, sizeof(pasa));
        reg(&pout, sizeof(pout));
        reg(&pres, sizeof(pres));
        reg(&i_stride, sizeof(i_stride));
        reg(&iM, sizeof(iM));
        reg(&iK, sizeof(iK));
        reg(&iN, sizeof(iN));
        reg(&i_ng, sizeof(i_ng));
        reg(&i_nbn, sizeof(i_nbn));
        reg(&falpha, sizeof(falpha));
        reg(&i_res, sizeof(i_res));
        h.parallel_for(sycl::nd_range<1>(nwg * (size_t)wg, (size_t)wg), sk);
    });
    return true;
}
bool dense_ocl_bf16_gemm_launch(sycl::queue & q, const uint16_t * w, const float * x, int x_stride, int M, int K, int N,
                                float * out, int out_stride, const float * residual, float alpha) {
    if (!w || !x || !out || M <= 0 || K <= 0 || N <= 0 || (K % 16) != 0 || (x_stride % 4) != 0 ||
        !dense_ocl_enabled(q)) {
        return false;
    }
    dense_state * st = get_dense_state(q);
    if (!st || !st->k_bf16.ok) {
        return false;
    }
    const int nsub = st->k_bf16.wg / 8;
    const int tileN = (nsub / 2) * 32;
    const int nbn = (N + tileN - 1) / tileN;
    const int nbm = (M + 63) / 64;
    const size_t nwg = (size_t)nbn * (size_t)nbm;
    const int ng = K / 16;
    const int wg = st->k_bf16.wg;
    void * pw = (void *)w, * px = (void *)x, * pout = (void *)out;
    void * pres = (void *)(residual ? residual : out);
    int i_xs = x_stride, i_stride = out_stride, iM = M, iK = K, iN = N, i_ng = ng, i_nbn = nbn, i_res = residual ? 1 : 0;
    float falpha = alpha;
    const sycl::kernel & sk = *st->k_bf16.sk;
    q.submit([&](sycl::handler & h) {
        int idx = 0;
        auto reg = [&](const void * p, size_t sz) {
            h.set_arg(idx++, sycl::ext::oneapi::experimental::raw_kernel_arg(p, sz));
        };
        reg(&pw, sizeof(pw));
        reg(&px, sizeof(px));
        reg(&pout, sizeof(pout));
        reg(&pres, sizeof(pres));
        reg(&i_xs, sizeof(i_xs));
        reg(&i_stride, sizeof(i_stride));
        reg(&iM, sizeof(iM));
        reg(&iK, sizeof(iK));
        reg(&iN, sizeof(iN));
        reg(&i_ng, sizeof(i_ng));
        reg(&i_nbn, sizeof(i_nbn));
        reg(&falpha, sizeof(falpha));
        reg(&i_res, sizeof(i_res));
        h.parallel_for(sycl::nd_range<1>(nwg * (size_t)wg, (size_t)wg), sk);
    });
    return true;
}

bool dense_ocl_u4_gemm_launch(sycl::queue & q, const uint8_t * vals, const uint16_t * scale, const uint16_t * off,
                              const float * xs, const int8_t * xq, const uint16_t * asa, int M, int K, int N,
                              float * out, int out_stride, const float * residual, float alpha) {
    if (!vals || !scale || !off || !xq || !asa || !out || M <= 0 || K <= 0 || N <= 0 || (K % 32) != 0
        || !dense_ocl_enabled(q)) {
        return false;
    }
    dense_state * st = get_dense_state(q);
    if (!st || !st->k_pack.ok) return false;
    const bool use_i4 = si::env::flag("PF_DENSE_U4_I4") && st->k_u4i4.ok;
    const int tileM = kU4Mt * 8, tileN = kU4Nt * 8;
    const bool tail = (M % tileM) != 0;
    dense_slot & u4slot = use_i4 ? ((tail && st->k_u4i4t.ok) ? st->k_u4i4t : st->k_u4i4)
                                 : ((tail && st->k_u4t.ok) ? st->k_u4t : st->k_u4);
    if (!u4slot.ok) return false;
    const int my = (M + tileM - 1) / tileM, nx = (N + tileN - 1) / tileN, Mpad = my * tileM;
    const int ng = K / 32;
    if (!dense_pack_ap(st, q, xq, asa, xs, M, K, Mpad, ng, xs != nullptr)) return false;
    void * pap = (void *)st->ap, * pasat = (void *)st->asat, * paxt = (void *)st->axt;
    void * pw = (void *)vals, * psc = (void *)scale, * pof = (void *)off;
    void * pout = (void *)out, * pres = (void *)(residual ? residual : out);
    int i_stride = out_stride, iMpad = Mpad, iM = M, iK = K, iN = N, ing = ng, i_my = my, i_nx = nx;
    int i_res = residual ? 1 : 0;
    float falpha = alpha;
    const int wg = u4slot.wg, nsub = wg / 8;
    const size_t nwg = ((size_t)my * nx + nsub - 1) / nsub;
    q.submit([&](sycl::handler & h) {
        int idx = 0;
        auto reg = [&](const void * p_, size_t sz) {
            h.set_arg(idx++, sycl::ext::oneapi::experimental::raw_kernel_arg(p_, sz));
        };
        reg(&pap, sizeof(pap)); reg(&pasat, sizeof(pasat)); reg(&paxt, sizeof(paxt));
        reg(&pw, sizeof(pw)); reg(&psc, sizeof(psc)); reg(&pof, sizeof(pof));
        reg(&pout, sizeof(pout)); reg(&pres, sizeof(pres));
        reg(&i_stride, sizeof(i_stride)); reg(&iMpad, sizeof(iMpad)); reg(&iM, sizeof(iM));
        reg(&iK, sizeof(iK)); reg(&iN, sizeof(iN)); reg(&ing, sizeof(ing));
        reg(&i_my, sizeof(i_my)); reg(&i_nx, sizeof(i_nx)); reg(&falpha, sizeof(falpha)); reg(&i_res, sizeof(i_res));
        h.parallel_for(sycl::nd_range<1>(nwg * (size_t)wg, (size_t)wg), *u4slot.sk);
    });
    return true;
}

bool dense_ocl_k5_gemm_launch(sycl::queue & q, const uint8_t * vals, const uint8_t * hi, const uint16_t * scale,
                              const uint16_t * off, const float * xs, const int8_t * xq, const uint16_t * asa, int M,
                              int K, int N, float * out, int out_stride, const float * residual, float alpha) {
    if (!vals || !hi || !scale || !off || !xq || !asa || !out || M <= 0 || K <= 0 || N <= 0 || (K % 32) != 0
        || !dense_ocl_enabled(q)) {
        return false;
    }
    dense_state * st = get_dense_state(q);
    if (!st || !st->k_k5.ok || !st->k_pack.ok) return false;
    const int sb_tileM = kK5SbMt * 8;
    const int my_sb = (M + sb_tileM - 1) / sb_tileM;
    const bool sb64 = st->k_k5sb.ok && my_sb >= st->k_k5sb.wg / 8;
    const bool sb32 = !sb64 && st->k_k5sb32.ok && my_sb >= st->k_k5sb32.wg / 8;
    const bool sb = sb64 || sb32;
    const int tileM = sb ? sb_tileM : kK5Mt * 8;
    const int tileN = sb ? kK5SbNt * 8 : kK5Nt * 8;
    const bool tail = !sb && (M % tileM) != 0;
    const int my = (M + tileM - 1) / tileM, nx = (N + tileN - 1) / tileN, Mpad = my * tileM;
    const int ng = K / 32;
    if (!dense_pack_ap(st, q, xq, asa, xs, M, K, Mpad, ng, xs != nullptr)) return false;
    void * pap = (void *)st->ap, * pasat = (void *)st->asat, * paxt = (void *)st->axt;
    void * pw = (void *)vals, * phi = (void *)hi, * psc = (void *)scale, * pof = (void *)off;
    void * pout = (void *)out, * pres = (void *)(residual ? residual : out);
    int i_stride = out_stride, iMpad = Mpad, iM = M, iK = K, iN = N, ing = ng, i_my = my, i_nx = nx;
    int i_res = residual ? 1 : 0;
    float falpha = alpha;
    const dense_slot & ks = sb64 ? st->k_k5sb
                                : (sb32 ? st->k_k5sb32 : ((tail && st->k_k5t.ok) ? st->k_k5t : st->k_k5));
    const int wg = ks.wg, nsub = wg / 8;
    const size_t nwg = sb ? (size_t)((my + nsub - 1) / nsub) * (size_t)nx
                          : ((size_t)my * nx + nsub - 1) / nsub;
    q.submit([&](sycl::handler & h) {
        int idx = 0;
        auto reg = [&](const void * p_, size_t sz) {
            h.set_arg(idx++, sycl::ext::oneapi::experimental::raw_kernel_arg(p_, sz));
        };
        reg(&pap, sizeof(pap)); reg(&pasat, sizeof(pasat)); reg(&paxt, sizeof(paxt));
        reg(&pw, sizeof(pw)); reg(&phi, sizeof(phi)); reg(&psc, sizeof(psc)); reg(&pof, sizeof(pof));
        reg(&pout, sizeof(pout)); reg(&pres, sizeof(pres));
        reg(&i_stride, sizeof(i_stride)); reg(&iMpad, sizeof(iMpad)); reg(&iM, sizeof(iM));
        reg(&iK, sizeof(iK)); reg(&iN, sizeof(iN)); reg(&ing, sizeof(ing));
        reg(&i_my, sizeof(i_my)); reg(&i_nx, sizeof(i_nx)); reg(&falpha, sizeof(falpha)); reg(&i_res, sizeof(i_res));
        h.parallel_for(sycl::nd_range<1>(nwg * (size_t)wg, (size_t)wg), *ks.sk);
    });
    return true;
}

bool dense_ocl_cb4_gemm_launch(sycl::queue & q, const uint8_t * idx, const uint16_t * scale, const int8_t * xq,
                               const uint16_t * asa, int M, int K, int N, float * out, int out_stride,
                               const float * residual, float alpha) {
    if (!idx || !scale || !xq || !asa || !out || M <= 0 || K <= 0 || N <= 0 || (K % 32) != 0 || !dense_ocl_enabled(q))
        return false;
    dense_state * st = get_dense_state(q);
    if (!st || !st->k_cb4.ok || !st->k_pack.ok) return false;
    const int tileM = kCb4Mt * 8, tileN = kCb4Nt * 8;
    const bool tail = (M % tileM) != 0;
    const int my = (M + tileM - 1) / tileM, nx = (N + tileN - 1) / tileN, Mpad = my * tileM;
    const int ng = K / 32;
    if (!dense_pack_ap(st, q, xq, asa, nullptr, M, K, Mpad, ng, false)) return false;
    void * pap = (void *)st->ap, * pasat = (void *)st->asat;
    void * pidx = (void *)idx, * psc = (void *)scale, * pout = (void *)out;
    void * pres = (void *)(residual ? residual : out);
    int i_stride = out_stride, iMpad = Mpad, iM = M, iK = K, iN = N, ing = ng, i_my = my, i_nx = nx;
    int i_res = residual ? 1 : 0;
    float falpha = alpha;
    const dense_slot & slot = (tail && st->k_cb4t.ok) ? st->k_cb4t : st->k_cb4;
    const int wg = slot.wg, nsub = wg / 8;
    const size_t nwg = ((size_t)my * nx + nsub - 1) / nsub;
    q.submit([&](sycl::handler & h) {
        int idx_ = 0;
        auto reg = [&](const void * p_, size_t sz) {
            h.set_arg(idx_++, sycl::ext::oneapi::experimental::raw_kernel_arg(p_, sz));
        };
        reg(&pap, sizeof(pap)); reg(&pasat, sizeof(pasat)); reg(&pidx, sizeof(pidx)); reg(&psc, sizeof(psc));
        reg(&pout, sizeof(pout)); reg(&pres, sizeof(pres));
        reg(&i_stride, sizeof(i_stride)); reg(&iMpad, sizeof(iMpad)); reg(&iM, sizeof(iM)); reg(&iK, sizeof(iK));
        reg(&iN, sizeof(iN)); reg(&ing, sizeof(ing)); reg(&i_my, sizeof(i_my)); reg(&i_nx, sizeof(i_nx));
        reg(&falpha, sizeof(falpha)); reg(&i_res, sizeof(i_res));
        h.parallel_for(sycl::nd_range<1>(nwg * (size_t)wg, (size_t)wg), *slot.sk);
    });
    return true;
}

bool dense_ocl_q6_gemm_launch(sycl::queue & q, const uint8_t * lo4, const uint8_t * hi2, const int8_t * sc,
                              const uint16_t * d, const int8_t * xq, const uint16_t * asa, int M, int K, int N,
                              float * out, int out_stride, const float * residual, float alpha) {
    if (!lo4 || !hi2 || !sc || !d || !xq || !asa || !out || M <= 0 || K <= 0 || N <= 0 || (K % 256) != 0
        || !dense_ocl_enabled(q))
        return false;
    dense_state * st = get_dense_state(q);
    if (!st || !st->k_q6.ok || !st->k_pack.ok) return false;
    const int tileM = kQ6Mt * 8, tileN = kQ6Nt * 8;
    const bool tail = (M % tileM) != 0;
    const int my = (M + tileM - 1) / tileM, nx = (N + tileN - 1) / tileN, Mpad = my * tileM;
    const int ng = K / 32;
    if (!dense_pack_ap(st, q, xq, asa, nullptr, M, K, Mpad, ng, false)) return false;
    void * pap = (void *)st->ap, * pasat = (void *)st->asat;
    void * plo = (void *)lo4, * phi = (void *)hi2, * psc = (void *)sc, * pd = (void *)d;
    void * pout = (void *)out, * pres = (void *)(residual ? residual : out);
    int i_stride = out_stride, iMpad = Mpad, iM = M, iK = K, iN = N, ing = ng, i_my = my, i_nx = nx;
    int i_res = residual ? 1 : 0;
    float falpha = alpha;
    const dense_slot & slot = (tail && st->k_q6t.ok) ? st->k_q6t : st->k_q6;
    const int wg = slot.wg, nsub = wg / 8;
    const size_t nwg = ((size_t)my * nx + nsub - 1) / nsub;
    q.submit([&](sycl::handler & h) {
        int idx = 0;
        auto reg = [&](const void * p_, size_t sz) {
            h.set_arg(idx++, sycl::ext::oneapi::experimental::raw_kernel_arg(p_, sz));
        };
        reg(&pap, sizeof(pap)); reg(&pasat, sizeof(pasat)); reg(&plo, sizeof(plo)); reg(&phi, sizeof(phi));
        reg(&psc, sizeof(psc)); reg(&pd, sizeof(pd)); reg(&pout, sizeof(pout)); reg(&pres, sizeof(pres));
        reg(&i_stride, sizeof(i_stride)); reg(&iMpad, sizeof(iMpad)); reg(&iM, sizeof(iM)); reg(&iK, sizeof(iK));
        reg(&iN, sizeof(iN)); reg(&ing, sizeof(ing)); reg(&i_my, sizeof(i_my)); reg(&i_nx, sizeof(i_nx));
        reg(&falpha, sizeof(falpha)); reg(&i_res, sizeof(i_res));
        h.parallel_for(sycl::nd_range<1>(nwg * (size_t)wg, (size_t)wg), *slot.sk);
    });
    return true;
}

bool dense_ocl_q3_gemm_launch(sycl::queue & q, const uint8_t * vals, const uint8_t * hi, const uint16_t * scale,
                              const int8_t * xq, const uint16_t * asa, int M, int K, int N, float * out,
                              int out_stride, const float * residual, float alpha) {
    if (!vals || !hi || !scale || !xq || !asa || !out || M <= 0 || K <= 0 || N <= 0 || (K % 256) != 0
        || !dense_ocl_enabled(q))
        return false;
    dense_state * st = get_dense_state(q);
    if (!st || !st->k_q3.ok || !st->k_pack.ok) return false;
    const int tileM = kQ3Mt * 8, tileN = kQ3Nt * 8;
    const bool tail = (M % tileM) != 0;
    const int my = (M + tileM - 1) / tileM, nx = (N + tileN - 1) / tileN, Mpad = my * tileM;
    const int ng = K / 32;
    if (!dense_pack_ap(st, q, xq, asa, nullptr, M, K, Mpad, ng, false)) return false;
    void * pap = (void *)st->ap, * pasat = (void *)st->asat;
    void * pv = (void *)vals, * phi = (void *)hi, * psc = (void *)scale;
    void * pout = (void *)out, * pres = (void *)(residual ? residual : out);
    int i_stride = out_stride, iMpad = Mpad, iM = M, iK = K, iN = N, ing = ng, i_my = my, i_nx = nx;
    int i_res = residual ? 1 : 0;
    float falpha = alpha;
    const dense_slot & slot = (tail && st->k_q3t.ok) ? st->k_q3t : st->k_q3;
    const int wg = slot.wg, nsub = wg / 8;
    const size_t nwg = ((size_t)my * nx + nsub - 1) / nsub;
    q.submit([&](sycl::handler & h) {
        int idx = 0;
        auto reg = [&](const void * p_, size_t sz) {
            h.set_arg(idx++, sycl::ext::oneapi::experimental::raw_kernel_arg(p_, sz));
        };
        reg(&pap, sizeof(pap)); reg(&pasat, sizeof(pasat)); reg(&pv, sizeof(pv)); reg(&phi, sizeof(phi));
        reg(&psc, sizeof(psc)); reg(&pout, sizeof(pout)); reg(&pres, sizeof(pres));
        reg(&i_stride, sizeof(i_stride)); reg(&iMpad, sizeof(iMpad)); reg(&iM, sizeof(iM)); reg(&iK, sizeof(iK));
        reg(&iN, sizeof(iN)); reg(&ing, sizeof(ing)); reg(&i_my, sizeof(i_my)); reg(&i_nx, sizeof(i_nx));
        reg(&falpha, sizeof(falpha)); reg(&i_res, sizeof(i_res));
        h.parallel_for(sycl::nd_range<1>(nwg * (size_t)wg, (size_t)wg), *slot.sk);
    });
    return true;
}

bool dense_ocl_iq3s_gemm_launch(sycl::queue & q, const uint8_t * blocks, const uint32_t * lut, const int8_t * xq,
                                const uint16_t * asa, int M, int K, int N, float * out, int out_stride,
                                const float * residual, float alpha) {
    if (!blocks || !lut || !xq || !asa || !out || M <= 0 || K <= 0 || N <= 0 || (K % 256) != 0
        || !dense_ocl_enabled(q))
        return false;
    dense_state * st = get_dense_state(q);
    if (!st || !st->k_iq3s.ok || !st->k_pack.ok) return false;
    const int tileM = kIq3sMt * 8, tileN = kIq3sNt * 8;
    const bool tail = (M % tileM) != 0;
    const int my = (M + tileM - 1) / tileM, nx = (N + tileN - 1) / tileN, Mpad = my * tileM;
    const int ng = K / 32;
    if (!dense_pack_ap(st, q, xq, asa, nullptr, M, K, Mpad, ng, false)) return false;
    void * pap = (void *)st->ap, * pasat = (void *)st->asat;
    void * pblk = (void *)blocks, * plut = (void *)lut, * pout = (void *)out;
    void * pres = (void *)(residual ? residual : out);
    int i_stride = out_stride, iMpad = Mpad, iM = M, iK = K, iN = N, ing = ng, i_my = my, i_nx = nx;
    int i_res = residual ? 1 : 0;
    float falpha = alpha;
    const dense_slot & slot = (tail && st->k_iq3st.ok) ? st->k_iq3st : st->k_iq3s;
    const int wg = slot.wg, nsub = wg / 8;
    const size_t nwg = ((size_t)my * nx + nsub - 1) / nsub;
    q.submit([&](sycl::handler & h) {
        int idx = 0;
        auto reg = [&](const void * p_, size_t sz) {
            h.set_arg(idx++, sycl::ext::oneapi::experimental::raw_kernel_arg(p_, sz));
        };
        reg(&pap, sizeof(pap)); reg(&pasat, sizeof(pasat)); reg(&pblk, sizeof(pblk)); reg(&plut, sizeof(plut));
        reg(&pout, sizeof(pout)); reg(&pres, sizeof(pres));
        reg(&i_stride, sizeof(i_stride)); reg(&iMpad, sizeof(iMpad)); reg(&iM, sizeof(iM)); reg(&iK, sizeof(iK));
        reg(&iN, sizeof(iN)); reg(&ing, sizeof(ing)); reg(&i_my, sizeof(i_my)); reg(&i_nx, sizeof(i_nx));
        reg(&falpha, sizeof(falpha)); reg(&i_res, sizeof(i_res));
        h.parallel_for(sycl::nd_range<1>(nwg * (size_t)wg, (size_t)wg), *slot.sk);
    });
    return true;
}
bool dense_ocl_corr_f16_launch(sycl::queue & q, const uint16_t * corrsrc, const uint16_t * off, const float * main,
                               const float * residual, float * out, int out_stride, int M, int ng, int N, float alpha) {
    if (!corrsrc || !off || !out || M <= 0 || ng <= 0 || N <= 0 || !dense_ocl_enabled(q)) return false;
    dense_state * st = get_dense_state(q);
    if (!st || !st->k_packf16.ok || !st->k_packoff.ok || !st->k_corrf16.ok) return false;
    const int ngpad = ((ng + 15) / 16) * 16;
    const int tileM = kCorrMt * 8, tileN = kCorrNt * 8;
    const int my = (M + tileM - 1) / tileM, nx = (N + tileN - 1) / tileN, Mpad = my * tileM;
    const size_t need = (size_t)(ngpad / 2) * (size_t)Mpad;
    if (need > st->ap2_cap) {
        if (st->ap2) sycl::free(st->ap2, q);
        st->ap2 = sycl::malloc_device<uint32_t>(need, q);
        st->ap2_cap = st->ap2 ? need : 0;
    }
    if (!st->ap2) return false;
    const size_t offb_need = (size_t)N * (size_t)ngpad;
    if (offb_need > st->offb_cap) {
        if (st->offb) sycl::free(st->offb, q);
        st->offb = sycl::malloc_device<ushort>(offb_need, q);
        st->offb_cap = st->offb ? offb_need : 0;
    }
    if (!st->offb) return false;
    void * psrc = (void *)corrsrc, * pap2 = (void *)st->ap2;
    int iM = M, iMpad = Mpad, ing = ng, ingpad = ngpad;
    const int pwg = st->k_packf16.wg;
    const long total = (long)(ngpad / 2) * (long)Mpad;
    q.submit([&](sycl::handler & h) {
        int idx = 0;
        auto reg = [&](const void * p_, size_t sz) {
            h.set_arg(idx++, sycl::ext::oneapi::experimental::raw_kernel_arg(p_, sz));
        };
        reg(&psrc, sizeof(psrc)); reg(&pap2, sizeof(pap2));
        reg(&iM, sizeof(iM)); reg(&iMpad, sizeof(iMpad)); reg(&ing, sizeof(ing)); reg(&ingpad, sizeof(ingpad));
        h.parallel_for(sycl::nd_range<1>((size_t)((total + pwg - 1) / pwg) * pwg, pwg), *st->k_packf16.sk);
    });
    {
        void * poff_in = (void *)off, * poff_b = (void *)st->offb;
        const int owg = 32;
        const size_t ogx = (size_t)((N + 31) / 32), ogy = (size_t)((ngpad + 3) / 4);
        int iN = N, ing_ = ng, ingpad_ = ngpad, ingx_ = (int)ogx;
        q.submit([&](sycl::handler & h) {
            int idx = 0;
            auto reg = [&](const void * p_, size_t sz) {
                h.set_arg(idx++, sycl::ext::oneapi::experimental::raw_kernel_arg(p_, sz));
            };
            reg(&poff_in, sizeof(poff_in)); reg(&poff_b, sizeof(poff_b));
            reg(&iN, sizeof(iN)); reg(&ing_, sizeof(ing_)); reg(&ingpad_, sizeof(ingpad_)); reg(&ingx_, sizeof(ingx_));
            h.parallel_for(sycl::nd_range<1>(ogx * ogy * (size_t)owg, (size_t)owg), *st->k_packoff.sk);
        });
    }
    void * poff = (void *)st->offb, * pmain = (void *)(main ? main : out), * pres = (void *)(residual ? residual : out);
    void * pout = (void *)out;
    int i_main_stride = main ? N : N, i_out_stride = out_stride, iN = N, i_my = my, i_nx = nx;
    int i_has_main = main ? 1 : 0, i_has_res = residual ? 1 : 0;
    float falpha = alpha;
    const int wg = st->k_corrf16.wg, nsub = wg / 8;
    const size_t nwg = ((size_t)my * nx + nsub - 1) / nsub;
    q.submit([&](sycl::handler & h) {
        int idx = 0;
        auto reg = [&](const void * p_, size_t sz) {
            h.set_arg(idx++, sycl::ext::oneapi::experimental::raw_kernel_arg(p_, sz));
        };
        reg(&pap2, sizeof(pap2)); reg(&poff, sizeof(poff)); reg(&pmain, sizeof(pmain)); reg(&pres, sizeof(pres));
        reg(&pout, sizeof(pout));
        reg(&i_main_stride, sizeof(i_main_stride)); reg(&i_out_stride, sizeof(i_out_stride));
        reg(&iMpad, sizeof(iMpad)); reg(&iM, sizeof(iM)); reg(&iN, sizeof(iN)); reg(&ing, sizeof(ing));
        reg(&ingpad, sizeof(ingpad)); reg(&i_my, sizeof(i_my)); reg(&i_nx, sizeof(i_nx));
        reg(&falpha, sizeof(falpha)); reg(&i_has_main, sizeof(i_has_main)); reg(&i_has_res, sizeof(i_has_res));
        h.parallel_for(sycl::nd_range<1>(nwg * (size_t)wg, (size_t)wg), *st->k_corrf16.sk);
    });
    return true;
}
bool dense_ocl_iq3s_gemv_launch(sycl::queue & q, const uint8_t * blocks, const uint32_t * lut, const int8_t * xq,
                                const uint16_t * asa, int N, int K, float * out, const float * residual, float alpha) {
    if (!blocks || !lut || !xq || !asa || !out || N <= 0 || K <= 0 || (K % 256) != 0 || !dense_ocl_enabled(q))
        return false;
    dense_state * st = get_dense_state(q);
    if (!st || !st->k_iq3s_gemv.ok) return false;
    const int age = st->k_iq3s_gemv.wg;
    const size_t total = ((size_t)N + (size_t)age - 1) / (size_t)age * (size_t)age;
    void * pxq = (void *)xq, * pasa = (void *)asa, * pblk = (void *)blocks, * plut = (void *)lut;
    void * pout = (void *)out, * pres = (void *)(residual ? residual : out);
    int iN = N, iK = K, ing = K / 32, i_res = residual ? 1 : 0;
    float falpha = alpha;
    q.submit([&](sycl::handler & h) {
        int idx = 0;
        auto reg = [&](const void * p_, size_t sz) {
            h.set_arg(idx++, sycl::ext::oneapi::experimental::raw_kernel_arg(p_, sz));
        };
        reg(&pxq, sizeof(pxq)); reg(&pasa, sizeof(pasa)); reg(&pblk, sizeof(pblk)); reg(&plut, sizeof(plut));
        reg(&pout, sizeof(pout)); reg(&pres, sizeof(pres));
        reg(&iN, sizeof(iN)); reg(&iK, sizeof(iK)); reg(&ing, sizeof(ing));
        reg(&falpha, sizeof(falpha)); reg(&i_res, sizeof(i_res));
        h.parallel_for(sycl::nd_range<1>(total, (size_t)age), *st->k_iq3s_gemv.sk);
    });
    return true;
}

bool dense_ocl_q2_gemm_launch(sycl::queue & q, const uint8_t * blocks, const int8_t * xq, const uint16_t * asa, int M,
                             int K, int N, float * out, int out_stride, const float * residual, float alpha) {
    if (!blocks || !xq || !asa || !out || M <= 0 || K <= 0 || N <= 0 || (K % 64) != 0 || !dense_ocl_enabled(q))
        return false;
    dense_state * st = get_dense_state(q);
    if (!st || !st->k_q2.ok || !st->k_pack.ok) return false;
    const int tileM = kQ2Mt * 8, tileN = kQ2Nt * 8;
    const bool tail = (M % tileM) != 0;
    const int my = (M + tileM - 1) / tileM, nx = (N + tileN - 1) / tileN, Mpad = my * tileM;
    const int ng = K / 32;
    if (!dense_pack_ap(st, q, xq, asa, nullptr, M, K, Mpad, ng, false)) return false;
    void * pap = (void *)st->ap, * pasat = (void *)st->asat, * pblk = (void *)blocks;
    void * pout = (void *)out, * pres = (void *)(residual ? residual : out);
    int i_stride = out_stride, iMpad = Mpad, iM = M, iK = K, iN = N, ing = ng, i_my = my, i_nx = nx;
    int i_res = residual ? 1 : 0;
    float falpha = alpha;
    const dense_slot & slot = (tail && st->k_q2t.ok) ? st->k_q2t : st->k_q2;
    const int wg = slot.wg, nsub = wg / 8;
    const size_t nwg = ((size_t)my * nx + nsub - 1) / nsub;
    q.submit([&](sycl::handler & h) {
        int idx = 0;
        auto reg = [&](const void * p_, size_t sz) {
            h.set_arg(idx++, sycl::ext::oneapi::experimental::raw_kernel_arg(p_, sz));
        };
        reg(&pap, sizeof(pap)); reg(&pasat, sizeof(pasat)); reg(&pblk, sizeof(pblk));
        reg(&pout, sizeof(pout)); reg(&pres, sizeof(pres));
        reg(&i_stride, sizeof(i_stride)); reg(&iMpad, sizeof(iMpad)); reg(&iM, sizeof(iM));
        reg(&iK, sizeof(iK)); reg(&iN, sizeof(iN)); reg(&ing, sizeof(ing));
        reg(&i_my, sizeof(i_my)); reg(&i_nx, sizeof(i_nx)); reg(&falpha, sizeof(falpha)); reg(&i_res, sizeof(i_res));
        h.parallel_for(sycl::nd_range<1>(nwg * (size_t)wg, (size_t)wg), *slot.sk);
    });
    return true;
}
} // namespace si
#else
namespace si {
bool dense_ocl_enabled(sycl::queue &) {
    return false;
}
bool dense_ocl_i8_gemm_launch(sycl::queue &, const int8_t *, const uint16_t *, const int8_t *, const uint16_t *, int,
                              int, int, float *, int, const float *, float) {
    return false;
}
bool dense_ocl_bf16_gemm_launch(sycl::queue &, const uint16_t *, const float *, int, int, int, int, float *, int,
                                const float *, float) {
    return false;
}
bool dense_ocl_u4_gemm_launch(sycl::queue &, const uint8_t *, const uint16_t *, const uint16_t *, const float *,
                              const int8_t *, const uint16_t *, int, int, int, float *, int, const float *, float) {
    return false;
}
bool dense_ocl_k5_gemm_launch(sycl::queue &, const uint8_t *, const uint8_t *, const uint16_t *, const uint16_t *,
                              const float *, const int8_t *, const uint16_t *, int, int, int, float *, int,
                              const float *, float) {
    return false;
}
bool dense_ocl_cb4_gemm_launch(sycl::queue &, const uint8_t *, const uint16_t *, const int8_t *, const uint16_t *, int,
                               int, int, float *, int, const float *, float) {
    return false;
}
bool dense_ocl_q6_gemm_launch(sycl::queue &, const uint8_t *, const uint8_t *, const int8_t *, const uint16_t *,
                              const int8_t *, const uint16_t *, int, int, int, float *, int, const float *, float) {
    return false;
}
bool dense_ocl_q3_gemm_launch(sycl::queue &, const uint8_t *, const uint8_t *, const uint16_t *, const int8_t *,
                              const uint16_t *, int, int, int, float *, int, const float *, float) {
    return false;
}
bool dense_ocl_iq3s_gemm_launch(sycl::queue &, const uint8_t *, const uint32_t *, const int8_t *, const uint16_t *, int,
                                int, int, float *, int, const float *, float) {
    return false;
}
bool dense_ocl_corr_f16_launch(sycl::queue &, const uint16_t *, const uint16_t *, const float *, const float *,
                               float *, int, int, int, int, float) {
    return false;
}
bool dense_ocl_iq3s_gemv_launch(sycl::queue &, const uint8_t *, const uint32_t *, const int8_t *, const uint16_t *,
                                int, int, float *, const float *, float) {
    return false;
}
bool dense_ocl_q2_gemm_launch(sycl::queue &, const uint8_t *, const int8_t *, const uint16_t *, int, int, int, float *,
                             int, const float *, float) {
    return false;
}
} // namespace si
#endif