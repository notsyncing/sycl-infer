// QSA Stage 2 (PF_QSA_DEVATTN): device-side sparse attention helpers.
//
// The selector stays on the host.  These two kernels only bridge to the
// existing paged-attention kernels:
//   * qsa_gather_launch copies the selected key rows out of the paged K/V pool
//     into a compact pool laid out exactly like the paged one
//     ([block][kv head][kBlockSize token][head_dim]), so `attn` can read it
//     with a sequential block table;
//   * qsa_sinfo_launch writes the scratch step_info that makes that compact
//     pool look like a one-row, nsel-position sequence.  It is a device kernel
//     because a host-USM step_info would be overwritten for the next token
//     before the previous attention kernel had read it.
#include <cassert>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <type_traits>

#include <algorithm>

#include "kernels.h"
#include "kernel_utils.h"
#include "device/device_profile.h"
#include "common/env.h"
#include "qsa_i4_dpas_zebin.h"
#include <sycl/ext/oneapi/bfloat16.hpp>
#ifdef SI_HAVE_DPAS_OCL
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/ext/oneapi/experimental/raw_kernel_arg.hpp>
#include <level_zero/ze_api.h>
#endif

namespace si {

using namespace sycl;

void qsa_sinfo_launch(queue & q, step_info * info, int nsel, const qsa_dyn_info * dyn) {
    q.single_task([=]() {
        const int ns = dyn != nullptr ? dyn->n_sel : nsel;
        info->n_rows = 1;
        info->tpb = 1;
        info->n_real = 1;
        info->n_real_row[0] = 1;
        info->active[0] = 1;
        info->pos[0] = ns - 1; // the compact pool is a sequence 0..nsel-1
        info->slot[0] = 0;     // compact_table has no per-slot stride
    });
}

// Sparse-prefill scratch step_info: `n_rows` rows, each one token, each at the
// position that makes the compact pool look like a `counts[r]`-key sequence.
// It is a device kernel for the same reason as qsa_sinfo_launch: the next wave
// overwrites the buffer while this wave's attention may still be reading it,
// and only the queue's ordering may order them.
void qsa_sinfo_multi_launch(queue & q, step_info * info, const int32_t * counts, int n_rows) {
    q.single_task([=]() {
        info->n_rows = n_rows;
        info->tpb = 1;
        info->n_real = 1;
        for (int r = 0; r < n_rows; r++) {
            info->n_real_row[r] = 1;
            info->active[r] = 1;
            info->pos[r] = counts[r] - 1; // compact positions 0..counts[r]-1
            info->slot[r] = r;            // row r's block base is r*cap_blocks
        }
    });
}

// Compact the selected rows of a *whole prefill wave* into one pool.  The
// destination uses the paged layout ([block][kv head][kBlockSize][head_dim])
// with row r owning blocks [r*cap_blocks, (r+1)*cap_blocks), so the caller's
// identity block table maps row r straight to them.  Rows past `counts[r]`
// are left alone: attn's position bound never reads them.
//
// The pool is dtype-agnostic: `krow_bytes`/`vrow_bytes` are the bytes of one
// (token, kv head) row and the copy is a raw byte move, so f16, bf16, f32, i8
// and i4 all use the same kernel.  i8/i4 additionally carry a per-32 fp16
// scale plane, copied into `cks`/`cvs` with the same [block][kv][token][nq]
// indexing the attention kernel reads (see kv_row_scales), so the compact
// pool is exactly the paged pool the ordinary attention path reads.
void qsa_gather_rows_launch(queue & q, const void * kpool, const void * vpool, const int32_t * src_table,
                            const int32_t * sel, const int32_t * counts, int row_stride, int cap_blocks, int n_rows,
                            int n_kv, int head_dim, int block_size, void * ck, void * cv, const void * kscales,
                            const void * vscales, void * cks, void * cvs, int krow_bytes, int vrow_bytes, int nq) {
    assert(block_size == 32 && "QSA prefill gather assumes the engine's KV block size");
    assert(head_dim == 256 && "QSA prefill gather assumes Qwen3.5's 256-wide heads");
    assert(n_rows <= kMaxB && "QSA prefill wave exceeds the step_info row ceiling");
    if (n_rows <= 0 || n_kv <= 0 || head_dim <= 0 || block_size <= 0 || cap_blocks <= 0) {
        return;
    }
    const int krb = krow_bytes > 0 ? krow_bytes : head_dim * 2;
    const int vrb = vrow_bytes > 0 ? vrow_bytes : head_dim * 2;
    const char * K = (const char *)kpool;
    const char * V = (const char *)vpool;
    char * CK = (char *)ck;
    char * CV = (char *)cv;
    const sycl::half * KS = (const sycl::half *)kscales;
    const sycl::half * VS = (const sycl::half *)vscales;
    sycl::half * CKS = (sycl::half *)cks;
    sycl::half * CVS = (sycl::half *)cvs;
    const bool ksc = kscales != nullptr && cks != nullptr && nq > 0;
    const bool vsc = vscales != nullptr && cvs != nullptr && nq > 0;
    const int keys_per_row = cap_blocks * block_size;
    q.parallel_for(range<1>((size_t)n_rows * (size_t)keys_per_row * (size_t)n_kv), [=](id<1> i) {
        const int r = (int)(i / (size_t)(keys_per_row * n_kv));
        const int rem = (int)(i % (size_t)(keys_per_row * n_kv));
        const int j = rem / n_kv;
        const int kvh = rem % n_kv;
        if (j >= counts[r]) {
            return;
        }
        const int sp = sel[(size_t)r * row_stride + j];
        const int sb = src_table[sp / block_size];
        const int so = sp % block_size;
        const int db = r * cap_blocks + j / block_size;
        const int dd = j % block_size;
        const size_t unit_src = (size_t)sb * n_kv + kvh;
        const size_t unit_dst = (size_t)db * n_kv + kvh;
        const char * sk = K + (unit_src * block_size + so) * (size_t)krb;
        const char * sv = V + (unit_src * block_size + so) * (size_t)vrb;
        char * dk = CK + (unit_dst * block_size + dd) * (size_t)krb;
        char * dv = CV + (unit_dst * block_size + dd) * (size_t)vrb;
        int d = 0;
        for (; d + 16 <= krb; d += 16) {
            *reinterpret_cast<sycl::vec<sycl::half, 8> *>(dk + d) =
                *reinterpret_cast<const sycl::vec<sycl::half, 8> *>(sk + d);
        }
        for (; d < krb; d++) {
            dk[d] = sk[d];
        }
        d = 0;
        for (; d + 16 <= vrb; d += 16) {
            *reinterpret_cast<sycl::vec<sycl::half, 8> *>(dv + d) =
                *reinterpret_cast<const sycl::vec<sycl::half, 8> *>(sv + d);
        }
        for (; d < vrb; d++) {
            dv[d] = sv[d];
        }
        if (ksc) {
            const sycl::half * s = KS + (unit_src * block_size + so) * (size_t)nq;
            sycl::half * t = CKS + (unit_dst * block_size + dd) * (size_t)nq;
            for (int x = 0; x < nq; x++) {
                t[x] = s[x];
            }
        }
        if (vsc) {
            const sycl::half * s = VS + (unit_src * block_size + so) * (size_t)nq;
            sycl::half * t = CVS + (unit_dst * block_size + dd) * (size_t)nq;
            for (int x = 0; x < nq; x++) {
                t[x] = s[x];
            }
        }
    });
}

// Direct sparse-prefill attention: read the selected paged KV rows through
// `src_table` instead of copying them into the compact pool first.  The
// scalar arithmetic is the classic vectorized kernel's, key for key in split
// order, so f16/i8 (and the classic scalar i4 arm) partials match gather + attn
// bit for bit; the A770 i4 mixed-DPAS K path is near-exact (32-dim int8 query
// quantization, rel ~3.8e-4 against classic) and falls back to scalar HPT2
// when disabled or outside the 8-head/KV geometry.  `counts[r]` is the number of
// selected keys for row r and `sel[r]` names their sequence positions.
namespace {

// PF_QSA_DIRECT_V2 (env override; f16/i8 profile default on, scalar i4 profile
// default off): sparse direct attention with the classic d0/d1 dot/scale layout
// (identical dot association and i8 scale pair) and only the softmax changed —
// hardware exp (sycl::native::exp, first-key -inf guarded, clamped at -87) and
// a single-fma new-max rescale.  Compiled as a separate kernel so the classic
// path stays the exact arithmetic and carries no extra branches/registers (an
// earlier single kernel with runtime
// mode branches cost ~100 ms/chunk on the sparse prefill shape).
template <typename KV, bool V2, bool QDP4A = false>
static void qsa_direct_impl(queue & q, const float * qbuf, const KV * kp_base, const KV * vp_base,
                            const sycl::half * ksc_base, const sycl::half * vsc_base, float * partials,
                            const int32_t * src_table, const int32_t * sel, const int32_t * counts,
                            const qsa_dyn_info * dyn, int fixed_count, int row_stride, int n_head, int n_head_kv,
                            int head_dim, int n_splits, int n_rows, float scale, step_info * info, bool order) {
    constexpr int HD = 256;
    constexpr bool I4 = std::is_same_v<KV, uint8_t>;
    constexpr bool SC = std::is_same_v<KV, int8_t> || I4;
    constexpr bool QD = QDP4A && std::is_same_v<KV, int8_t>;
    const int qstride = n_head * 2 * head_dim;
    const int pstride = 2 + head_dim;
    const int total_warps = n_rows * n_head * n_splits;
    auto kfn = [=](nd_item<1> it) {
                       const int lw = (int)it.get_group(0);
                       const int hpg = (n_head_kv > 0 && n_head % n_head_kv == 0) ? n_head / n_head_kv : 0;
                       const int per_r = n_head * n_splits;
                       const int r = lw / per_r;
                       const int rem0 = lw % per_r;
                       int h, s;
                       if (order && hpg > 0) {
                           const int hl = rem0 % hpg;
                           const int tmp = rem0 / hpg;
                           s = tmp % n_splits;
                           const int kvh_o = tmp / n_splits;
                           h = kvh_o * hpg + hl;
                       } else {
                           h = rem0 / n_splits;
                           s = rem0 % n_splits;
                       }
                       const int kvh = (h * n_head_kv) / n_head;
                       const int lane = (int)it.get_local_id(0);
                       const sub_group sgg = it.get_sub_group();
                       float * part =
                           partials + ((size_t)r * n_head + h) * n_splits * pstride + (size_t)s * pstride;
                       const int n_kv =
                           dyn != nullptr ? dyn->n_sel : (counts != nullptr ? counts[r] : fixed_count);
                       if (info != nullptr && r == 0 && h == 0 && s == 0 && lane == 0) {
                           info->n_rows = 1;
                           info->tpb = 1;
                           info->n_real = 1;
                           info->n_real_row[0] = 1;
                           info->active[0] = 1;
                           info->pos[0] = n_kv - 1;
                           info->slot[0] = 0;
                       }
                       const int chunk = (n_kv + n_splits - 1) / n_splits;
                       const int t0 = s * chunk;
                       const int t1 = sycl::min(t0 + chunk, n_kv);
                       if (t0 >= t1) {
                           if (lane == 0) {
                               part[0] = -INFINITY;
                               part[1] = 0.f;
                           }
#pragma unroll
                           for (int i = 0; i < HD / 32; i++) {
                               part[2 + lane + 32 * i] = 0.f;
                           }
                           return;
                       }
                       const int d0 = lane * 4;
                       const int d1 = d0 + HD / 2;
                       const float * qh = qbuf + (size_t)r * qstride + (size_t)h * 2 * head_dim;
                       const sycl::float4 qa = *reinterpret_cast<const sycl::float4 *>(qh + d0);
                       const sycl::float4 qb = *reinterpret_cast<const sycl::float4 *>(qh + d1);
                       // PF_QSA_I8_DP4A: quantize each 32-dim query group to int8
                       // (group scale = absmax/127) so the i8 K dot uses two
                       // dp4a instead of converting K to f32 and f32 FMA.  V
                       // stays f32-scaled; attention scores see int8-q noise.
                       uint32_t q8a = 0, q8b = 0;
                       float qsa = 1.f, qsb = 1.f;
                       if constexpr (QD) {
                           auto amax4 = [](const sycl::float4 & v) {
                               return sycl::fmax(sycl::fmax(sycl::fabs(v.x()), sycl::fabs(v.y())),
                                                 sycl::fmax(sycl::fabs(v.z()), sycl::fabs(v.w())));
                           };
                           float ga = amax4(qa), gb = amax4(qb);
                           ga = sycl::fmax(ga, sycl::permute_group_by_xor(sgg, ga, 1));
                           ga = sycl::fmax(ga, sycl::permute_group_by_xor(sgg, ga, 2));
                           ga = sycl::fmax(ga, sycl::permute_group_by_xor(sgg, ga, 4));
                           gb = sycl::fmax(gb, sycl::permute_group_by_xor(sgg, gb, 1));
                           gb = sycl::fmax(gb, sycl::permute_group_by_xor(sgg, gb, 2));
                           gb = sycl::fmax(gb, sycl::permute_group_by_xor(sgg, gb, 4));
                           qsa = ga > 0.f ? ga / 127.f : 1.f;
                           qsb = gb > 0.f ? gb / 127.f : 1.f;
                           auto q1 = [](float v, float sc) -> uint32_t {
                               const int qv = (int)sycl::clamp(sycl::round(v / sc), -127.f, 127.f);
                               return (uint32_t)(uint8_t)(int8_t)qv;
                           };
                           q8a = q1(qa.x(), qsa) | (q1(qa.y(), qsa) << 8) | (q1(qa.z(), qsa) << 16)
                                 | (q1(qa.w(), qsa) << 24);
                           q8b = q1(qb.x(), qsb) | (q1(qb.y(), qsb) << 8) | (q1(qb.z(), qsb) << 16)
                                 | (q1(qb.w(), qsb) << 24);
                       }
                       const int32_t * selr = sel + (size_t)r * row_stride;
                       sycl::float4 aa(0.f, 0.f, 0.f, 0.f), ab(0.f, 0.f, 0.f, 0.f);
                       float m = -INFINITY, l = 0.f;
                       for (int kk = t0; kk < t1; kk++) {
                           const int sp = selr[kk];
                           const int ko = sp % kBlockSize;
                           const int kb = src_table[sp / kBlockSize];
                           const size_t unit = (size_t)kb * n_head_kv + kvh;
                           const KV * kp = kd::kv_row_data(kp_base, unit, ko, head_dim);
                           const KV * vp = kd::kv_row_data(vp_base, unit, ko, head_dim);
                           sycl::float4 va, vb;
                           if constexpr (I4) {
                               va = kd::i4_ld4(vp, d0);
                               vb = kd::i4_ld4(vp, d1);
                           } else {
                               va = kd::kv_ld4(vp + d0);
                               vb = kd::kv_ld4(vp + d1);
                           }
                           float dot;
                           float vsA = 1.f, vsB = 1.f;
                           if constexpr (SC) {
                               const auto * ks = kd::kv_row_scales(ksc_base, unit, ko, head_dim);
                               const auto * vs = kd::kv_row_scales(vsc_base, unit, ko, head_dim);
                               const float sA = (float)ks[lane / 8];
                               const float sB = (float)ks[4 + lane / 8];
                               vsA = (float)vs[lane / 8];
                               vsB = (float)vs[4 + lane / 8];
                               if constexpr (QD) {
                                   uint32_t ku0, ku1;
                                   __builtin_memcpy(&ku0, kp + d0, sizeof(ku0));
                                   __builtin_memcpy(&ku1, kp + d1, sizeof(ku1));
                                   dot = (float)dp4a_s8s8((int32_t)q8a, (int32_t)ku0, 0) * (qsa * sA)
                                         + (float)dp4a_s8s8((int32_t)q8b, (int32_t)ku1, 0) * (qsb * sB);
                               } else if constexpr (I4) {
                                   const sycl::float4 ka = kd::i4_ld4(kp, d0);
                                   const sycl::float4 kb4 = kd::i4_ld4(kp, d1);
                                   dot = kd::dot4(qa, ka) * sA + kd::dot4(qb, kb4) * sB;
                               } else {
                                   const sycl::float4 ka = kd::kv_ld4(kp + d0);
                                   const sycl::float4 kb4 = kd::kv_ld4(kp + d1);
                                   dot = kd::dot4(qa, ka) * sA + kd::dot4(qb, kb4) * sB;
                               }
                           } else {
                               const sycl::float4 ka = kd::kv_ld4(kp + d0);
                               const sycl::float4 kb4 = kd::kv_ld4(kp + d1);
                               dot = kd::dot4(qa, ka) + kd::dot4(qb, kb4);
                           }
                           dot = kd::sg_sum(dot, sgg) * scale;
                           if constexpr (V2) {
                               if (dot > m) {
                                   const float corr =
                                       (m == -INFINITY)
                                           ? 0.f
                                           : sycl::native::exp(sycl::fmax(m - dot, -87.f));
                                   m = dot;
                                   l = l * corr + 1.0f;
                                   if constexpr (SC) {
                                       aa = kd::fma4(va, vsA, kd::mul4(aa, corr));
                                       ab = kd::fma4(vb, vsB, kd::mul4(ab, corr));
                                   } else {
                                       aa = kd::fma4(aa, corr, va);
                                       ab = kd::fma4(ab, corr, vb);
                                   }
                               } else {
                                   const float e = sycl::native::exp(sycl::fmax(dot - m, -87.f));
                                   l += e;
                                   if constexpr (SC) {
                                       aa = kd::fma4(va, e * vsA, aa);
                                       ab = kd::fma4(vb, e * vsB, ab);
                                   } else {
                                       aa = kd::fma4(va, e, aa);
                                       ab = kd::fma4(vb, e, ab);
                                   }
                               }
                           } else {
                               if (dot > m) {
                                   const float corr = sycl::exp(m - dot);
                                   m = dot;
                                   l = l * corr + 1.0f;
                                   aa = kd::fma4(va, vsA, kd::mul4(aa, corr));
                                   ab = kd::fma4(vb, vsB, kd::mul4(ab, corr));
                               } else {
                                   const float e = sycl::exp(dot - m);
                                   l += e;
                                   aa = kd::fma4(va, e * vsA, aa);
                                   ab = kd::fma4(vb, e * vsB, ab);
                               }
                           }
                       }
                       if (lane == 0) {
                           part[0] = m;
                           part[1] = l;
                       }
                       *reinterpret_cast<sycl::float4 *>(part + 2 + d0) = aa;
                       *reinterpret_cast<sycl::float4 *>(part + 2 + d1) = ab;
                   };
    q.parallel_for(nd_range<1>((size_t)total_warps * 32, 32), si::grf_kernel_sg32<decltype(kfn)>{kfn});
}

// i4-specialised direct attention.  HPT query heads that share one KV head are
// processed together by one warp: the packed K/V nibbles and their per-32 f16
// scales are loaded and unpacked once per key and reused across the HPT heads
// (the 16 query / 2 KV geometry has 8 heads per KV head).  This is the scalar
// fallback for the A770 mixed s8 x i4 DPAS kernel and the primary path on
// profiles without DPAS; the per-head arithmetic/order stays the classic
// kernel's up to the compiler's fma contraction.
#ifdef SI_HAVE_DPAS_OCL
struct qsa_dpas_slot {
    ze_module_handle_t mod = nullptr;
    ze_kernel_handle_t zk = nullptr;
    std::unique_ptr<sycl::kernel> sk;
    bool tried = false;
    bool ok = false;
};

std::mutex & qsa_dpas_mu() {
    static std::mutex m;
    return m;
}

std::map<const queue *, std::unique_ptr<qsa_dpas_slot>> & qsa_dpas_reg() {
    static std::map<const queue *, std::unique_ptr<qsa_dpas_slot>> r;
    return r;
}

bool load_qsa_dpas(queue & q, qsa_dpas_slot & s) {
    if (s.tried) return s.ok;
    s.tried = true;
    if (qsa_i4_dpas_zebin::kZebinSize == 0) return false;
    try {
        ze_context_handle_t zctx =
                sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
        ze_device_handle_t zdev =
                sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_device());
        ze_module_desc_t md{};
        md.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
        md.format = ZE_MODULE_FORMAT_NATIVE;
        md.inputSize = qsa_i4_dpas_zebin::kZebinSize;
        md.pInputModule = qsa_i4_dpas_zebin::kZebin;
        if (zeModuleCreate(zctx, zdev, &md, &s.mod, nullptr) != ZE_RESULT_SUCCESS) return false;
        ze_kernel_desc_t kd{};
        kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
        kd.pKernelName = "qsa_i4_dpas";
        if (zeKernelCreate(s.mod, &kd, &s.zk) != ZE_RESULT_SUCCESS) {
            zeModuleDestroy(s.mod);
            s.mod = nullptr;
            return false;
        }
        zeKernelSetGroupSize(s.zk, 32, 1, 1);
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

qsa_dpas_slot * qsa_dpas_state(queue & q) {
    std::lock_guard<std::mutex> lk(qsa_dpas_mu());
    auto it = qsa_dpas_reg().find(&q);
    if (it != qsa_dpas_reg().end()) return it->second->ok ? it->second.get() : nullptr;
    auto st = std::make_unique<qsa_dpas_slot>();
    if (std::strcmp(si::dev::for_queue(q).key, "arc_a770") != 0
        || q.get_device().get_backend() != sycl::backend::ext_oneapi_level_zero || !load_qsa_dpas(q, *st)) {
        qsa_dpas_reg().emplace(&q, std::move(st));
        return nullptr;
    }
    auto * raw = st.get();
    qsa_dpas_reg().emplace(&q, std::move(st));
    return raw;
}
#endif

static bool qsa_i4_dpas_launch(queue & q, const float * qbuf, const uint8_t * kp, const uint8_t * vp,
                               const sycl::half * ksc, const sycl::half * vsc, float * partials,
                               const int32_t * src_table, const int32_t * sel, const int32_t * counts,
                               const qsa_dyn_info * dyn, int fixed_count, int row_stride, int n_head,
                               int n_head_kv, int head_dim, int n_splits, int n_rows, float scale,
                               step_info * info) {
#ifdef SI_HAVE_DPAS_OCL
    qsa_dpas_slot * st = qsa_dpas_state(q);
    if (!st || n_rows <= 0 || n_splits <= 0 || n_head_kv <= 0 || n_head != 8 * n_head_kv) return false;
    const int total_tasks = n_rows * n_head_kv * n_splits;
    if (total_tasks <= 0) return false;
    void * p_q = (void *)qbuf;
    void * p_k = (void *)kp;
    void * p_v = (void *)vp;
    void * p_ks = (void *)ksc;
    void * p_vs = (void *)vsc;
    void * p_part = (void *)partials;
    void * p_tab = (void *)src_table;
    void * p_sel = (void *)sel;
    void * p_cnt = (void *)counts;
    const int32_t * dyn_nsel = dyn != nullptr ? reinterpret_cast<const int32_t *>(dyn) + 4 : nullptr;
    void * p_dyn = (void *)dyn_nsel;
    void * p_info = (void *)info;
    const sycl::kernel & sk = *st->sk;
    q.submit([&](sycl::handler & h) {
        int idx = 0;
        auto reg = [&](const void * p, size_t sz) {
            h.set_arg(idx++, sycl::ext::oneapi::experimental::raw_kernel_arg(p, sz));
        };
        reg(&p_q, sizeof(p_q));
        reg(&p_k, sizeof(p_k));
        reg(&p_v, sizeof(p_v));
        reg(&p_ks, sizeof(p_ks));
        reg(&p_vs, sizeof(p_vs));
        reg(&p_part, sizeof(p_part));
        reg(&p_tab, sizeof(p_tab));
        reg(&p_sel, sizeof(p_sel));
        reg(&p_cnt, sizeof(p_cnt));
        reg(&row_stride, sizeof(row_stride));
        reg(&n_head, sizeof(n_head));
        reg(&n_head_kv, sizeof(n_head_kv));
        reg(&head_dim, sizeof(head_dim));
        reg(&n_splits, sizeof(n_splits));
        reg(&n_rows, sizeof(n_rows));
        reg(&fixed_count, sizeof(fixed_count));
        reg(&scale, sizeof(scale));
        reg(&p_dyn, sizeof(p_dyn));
        reg(&p_info, sizeof(p_info));
        h.parallel_for(sycl::nd_range<1>((size_t)total_tasks * 32, 32), sk);
    });
    return true;
#else
    (void)q; (void)qbuf; (void)kp; (void)vp; (void)ksc; (void)vsc; (void)partials; (void)src_table; (void)sel;
    (void)counts; (void)dyn; (void)fixed_count; (void)row_stride; (void)n_head; (void)n_head_kv; (void)head_dim;
    (void)n_splits; (void)n_rows; (void)scale; (void)info;
    return false;
#endif
}

template <int HPT, bool V2>
static void qsa_direct_i4_impl(queue & q, const float * qbuf, const uint8_t * kp_base, const uint8_t * vp_base,
                               const sycl::half * ksc_base, const sycl::half * vsc_base, float * partials,
                               const int32_t * src_table, const int32_t * sel, const int32_t * counts,
                               const qsa_dyn_info * dyn, int fixed_count, int row_stride, int n_head,
                               int n_head_kv, int head_dim, int n_splits, int n_rows, float scale,
                               step_info * info, bool order) {
    constexpr int HD = 256;
    const int qstride = n_head * 2 * head_dim;
    const int pstride = 2 + head_dim;
    const int hpg_global = (n_head_kv > 0 && n_head % n_head_kv == 0) ? n_head / n_head_kv : 0;
    const int per_r = (n_head / HPT) * n_splits;
    const size_t total_warps = (size_t)n_rows * (size_t)per_r;
    auto kfn = [=](nd_item<1> it) {
        const int lw = (int)it.get_group(0);
        const int r = lw / per_r;
        const int rem0 = lw % per_r;
        int hg, s;
        if (order && hpg_global > 0) {
            const int hgpk = hpg_global / HPT;
            const int hgl = rem0 % hgpk;
            const int tmp = rem0 / hgpk;
            s = tmp % n_splits;
            const int kvh_o = tmp / n_splits;
            hg = kvh_o * hgpk + hgl;
        } else {
            hg = rem0 / n_splits;
            s = rem0 % n_splits;
        }
        const int h0 = hg * HPT;
        const int kvh = (h0 * n_head_kv) / n_head;
        const int lane = (int)it.get_local_id(0);
        const sub_group sgg = it.get_sub_group();
        const int n_kv = dyn != nullptr ? dyn->n_sel : (counts != nullptr ? counts[r] : fixed_count);
        if (info != nullptr && r == 0 && h0 == 0 && s == 0 && lane == 0) {
            info->n_rows = 1;
            info->tpb = 1;
            info->n_real = 1;
            info->n_real_row[0] = 1;
            info->active[0] = 1;
            info->pos[0] = n_kv - 1;
            info->slot[0] = 0;
        }
        const int chunk = (n_kv + n_splits - 1) / n_splits;
        const int t0 = s * chunk;
        const int t1 = sycl::min(t0 + chunk, n_kv);
        if (t0 >= t1) {
#pragma unroll
            for (int hj = 0; hj < HPT; hj++) {
                float * part = partials + (((size_t)r * n_head + (size_t)(h0 + hj)) * n_splits + (size_t)s) * pstride;
                if (lane == 0) {
                    part[0] = -INFINITY;
                    part[1] = 0.f;
                }
#pragma unroll
                for (int i = 0; i < HD / 32; i++) {
                    part[2 + lane + 32 * i] = 0.f;
                }
            }
            return;
        }
        const int d0 = lane * 4;
        const int d1 = d0 + HD / 2;
        sycl::float4 qa[HPT], qb[HPT];
#pragma unroll
        for (int hj = 0; hj < HPT; hj++) {
            const float * qh = qbuf + (size_t)r * qstride + (size_t)(h0 + hj) * 2 * head_dim;
            qa[hj] = *reinterpret_cast<const sycl::float4 *>(qh + d0);
            qb[hj] = *reinterpret_cast<const sycl::float4 *>(qh + d1);
        }
        const int32_t * selr = sel + (size_t)r * row_stride;
        sycl::float4 aa[HPT], ab[HPT];
        float m[HPT], l[HPT];
#pragma unroll
        for (int hj = 0; hj < HPT; hj++) {
            aa[hj] = sycl::float4(0.f, 0.f, 0.f, 0.f);
            ab[hj] = sycl::float4(0.f, 0.f, 0.f, 0.f);
            m[hj] = -INFINITY;
            l[hj] = 0.f;
        }
        for (int kk = t0; kk < t1; kk++) {
            const int sp = selr[kk];
            const int ko = sp % kBlockSize;
            const int kb = src_table[sp / kBlockSize];
            const size_t unit = (size_t)kb * n_head_kv + kvh;
            const uint8_t * kp = kd::kv_row_data(kp_base, unit, ko, head_dim);
            const uint8_t * vp = kd::kv_row_data(vp_base, unit, ko, head_dim);
            const sycl::float4 va = kd::i4_ld4(vp, d0);
            const sycl::float4 vb = kd::i4_ld4(vp, d1);
            const sycl::half * ks = kd::kv_row_scales(ksc_base, unit, ko, head_dim);
            const sycl::half * vs = kd::kv_row_scales(vsc_base, unit, ko, head_dim);
            const float sA = (float)ks[lane / 8];
            const float sB = (float)ks[4 + lane / 8];
            const float vsA = (float)vs[lane / 8];
            const float vsB = (float)vs[4 + lane / 8];
            const sycl::float4 ka = kd::i4_ld4(kp, d0);
            const sycl::float4 kb4 = kd::i4_ld4(kp, d1);
            float dot[HPT];
#pragma unroll
            for (int hj = 0; hj < HPT; hj++) {
                dot[hj] = kd::dot4(qa[hj], ka) * sA + kd::dot4(qb[hj], kb4) * sB;
            }
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
#pragma unroll
                for (int hj = 0; hj < HPT; hj++) {
                    dot[hj] += sycl::permute_group_by_xor(sgg, dot[hj], mask);
                }
            }
#pragma unroll
            for (int hj = 0; hj < HPT; hj++) {
                const float dc = dot[hj] * scale;
                if constexpr (V2) {
                    if (dc > m[hj]) {
                        const float corr = (m[hj] == -INFINITY)
                                               ? 0.f
                                               : sycl::native::exp(sycl::fmax(m[hj] - dc, -87.f));
                        m[hj] = dc;
                        l[hj] = l[hj] * corr + 1.0f;
                        aa[hj] = kd::fma4(va, vsA, kd::mul4(aa[hj], corr));
                        ab[hj] = kd::fma4(vb, vsB, kd::mul4(ab[hj], corr));
                    } else {
                        const float e = sycl::native::exp(sycl::fmax(dc - m[hj], -87.f));
                        l[hj] += e;
                        aa[hj] = kd::fma4(va, e * vsA, aa[hj]);
                        ab[hj] = kd::fma4(vb, e * vsB, ab[hj]);
                    }
                } else {
                    if (dc > m[hj]) {
                        const float corr = sycl::exp(m[hj] - dc);
                        m[hj] = dc;
                        l[hj] = l[hj] * corr + 1.0f;
                        aa[hj] = kd::fma4(va, vsA, kd::mul4(aa[hj], corr));
                        ab[hj] = kd::fma4(vb, vsB, kd::mul4(ab[hj], corr));
                    } else {
                        const float e = sycl::exp(dc - m[hj]);
                        l[hj] += e;
                        aa[hj] = kd::fma4(va, e * vsA, aa[hj]);
                        ab[hj] = kd::fma4(vb, e * vsB, ab[hj]);
                    }
                }
            }
        }
#pragma unroll
        for (int hj = 0; hj < HPT; hj++) {
            float * part = partials + (((size_t)r * n_head + (size_t)(h0 + hj)) * n_splits + (size_t)s) * pstride;
            if (lane == 0) {
                part[0] = m[hj];
                part[1] = l[hj];
            }
            *reinterpret_cast<sycl::float4 *>(part + 2 + d0) = aa[hj];
            *reinterpret_cast<sycl::float4 *>(part + 2 + d1) = ab[hj];
        }
    };
    q.parallel_for(nd_range<1>(total_warps * 32, 32), si::grf_kernel_sg32<decltype(kfn)>{kfn});
}

template <typename KV>
static void qsa_direct_dispatch(queue & q, const float * qbuf, const void * kpool, const void * vpool,
                                const void * kscales, const void * vscales, float * partials, const int32_t * src_table,
                                const int32_t * sel, const int32_t * counts, const qsa_dyn_info * dyn,
                                int fixed_count, int row_stride, int n_head, int n_head_kv, int head_dim, int n_splits,
                                int n_rows, float scale, step_info * info) {
    const KV * kp = (const KV *)kpool;
    const KV * vp = (const KV *)vpool;
    const sycl::half * ksc = (const sycl::half *)kscales;
    const sycl::half * vsc = (const sycl::half *)vscales;
    const auto & dp = si::dev::for_queue(q);
    const bool v2 = si::dev::profile_flag(q, "PF_QSA_DIRECT_V2",
                                          std::is_same_v<KV, uint8_t> ? (dp.attn.qsa_i4_v2 != 0) : true)
                    != 0;
    const bool order = si::env::i32("PF_QSA_DIRECT_ORDER", 1) > 0;
    const bool i8_dp4a = si::dev::profile_flag(q, "PF_QSA_I8_DP4A", dp.attn.qsa_i8_dp4a != 0) != 0;
    if constexpr (std::is_same_v<KV, uint8_t>) {
        const bool i4_dpas = si::dev::profile_flag(q, "PF_QSA_I4_DPAS", dp.attn.qsa_i4_dpas != 0) != 0;
        if (i4_dpas && n_head == 8 * n_head_kv
            && qsa_i4_dpas_launch(q, qbuf, kp, vp, ksc, vsc, partials, src_table, sel, counts, dyn, fixed_count,
                                  row_stride, n_head, n_head_kv, head_dim, n_splits, n_rows, scale, info)) {
            return;
        }
        const int hpt_req = si::dev::profile_int(q, "PF_QSA_I4_HPT", dp.attn.qsa_i4_hpt);
        const bool hpt2 = hpt_req == 2 && n_head % 2 == 0
                          && (n_head_kv <= 0
                              || (n_head % n_head_kv == 0 && (n_head / n_head_kv) % 2 == 0));
        if (hpt2) {
            if (v2) {
                qsa_direct_i4_impl<2, true>(q, qbuf, kp, vp, ksc, vsc, partials, src_table, sel, counts, dyn,
                                            fixed_count, row_stride, n_head, n_head_kv, head_dim, n_splits, n_rows,
                                            scale, info, order);
            } else {
                qsa_direct_i4_impl<2, false>(q, qbuf, kp, vp, ksc, vsc, partials, src_table, sel, counts, dyn,
                                             fixed_count, row_stride, n_head, n_head_kv, head_dim, n_splits, n_rows,
                                             scale, info, order);
            }
            return;
        }
    }
    if (v2) {
        if constexpr (std::is_same_v<KV, int8_t>) {
            if (i8_dp4a) {
                qsa_direct_impl<KV, true, true>(q, qbuf, kp, vp, ksc, vsc, partials, src_table, sel, counts, dyn,
                                                fixed_count, row_stride, n_head, n_head_kv, head_dim, n_splits,
                                                n_rows, scale, info, order);
                return;
            }
        }
        qsa_direct_impl<KV, true>(q, qbuf, kp, vp, ksc, vsc, partials, src_table, sel, counts, dyn, fixed_count,
                                  row_stride, n_head, n_head_kv, head_dim, n_splits, n_rows, scale, info, order);
    } else {
        qsa_direct_impl<KV, false>(q, qbuf, kp, vp, ksc, vsc, partials, src_table, sel, counts, dyn, fixed_count,
                                   row_stride, n_head, n_head_kv, head_dim, n_splits, n_rows, scale, info, order);
    }
}

} // namespace

bool qsa_attn_direct_launch(queue & q, const float * qbuf, const void * kpool, const void * vpool,
                            const void * kscales, const void * vscales, float * partials,
                            const int32_t * src_table, const int32_t * sel, const int32_t * counts,
                            int row_stride, int n_head, int n_head_kv, int head_dim, int n_splits, int n_rows,
                            float scale, const qsa_dyn_info * dyn, step_info * info, int fixed_count) {
    if (n_rows <= 0 || n_head <= 0 || n_head_kv <= 0 || n_head % n_head_kv != 0 || head_dim != 256
        || n_splits <= 0 || row_stride <= 0 || !qbuf || !kpool || !vpool || !partials || !src_table || !sel
        || (!counts && !dyn && fixed_count <= 0) || (!counts && !dyn && n_rows != 1)) {
        return false;
    }
    const kv_dtype_t dk = kv_k_dtype(), dv = kv_v_dtype();
    if (dk != dv) {
        return false;
    }
    if (dk != kv_dtype_t::f16 && dk != kv_dtype_t::i8 && dk != kv_dtype_t::i4) {
        return false;
    }
    if (kv_dtype_has_scales(dk) && (!kscales || !vscales)) {
        return false;
    }
    if (dk == kv_dtype_t::f16) {
        qsa_direct_dispatch<sycl::half>(q, qbuf, kpool, vpool, kscales, vscales, partials, src_table, sel, counts,
                                        dyn, fixed_count, row_stride, n_head, n_head_kv, head_dim, n_splits, n_rows,
                                        scale, info);
    } else if (dk == kv_dtype_t::i8) {
        qsa_direct_dispatch<int8_t>(q, qbuf, kpool, vpool, kscales, vscales, partials, src_table, sel, counts, dyn,
                                    fixed_count, row_stride, n_head, n_head_kv, head_dim, n_splits, n_rows, scale,
                                    info);
    } else {
        qsa_direct_dispatch<uint8_t>(q, qbuf, kpool, vpool, kscales, vscales, partials, src_table, sel, counts, dyn,
                                     fixed_count, row_stride, n_head, n_head_kv, head_dim, n_splits, n_rows, scale,
                                     info);
    }
    return true;
}

// QSA device indexer: one token's indexer projection.  The host implementation
// (cpu_qsa_bf16_gemv + head_norm + head_rope) is the oracle; here each output
// row is one sub-group whose lanes walk the K dimension, then lane 0 writes the
// dot.  A second, tiny kernel applies q_norm and RoPE to the q rows in place.
// The dot reassociates (a sub-group reduction instead of AVX-512's four
// accumulators), so the selector scores can move by fp noise; PF_QSA_Q /
// PF_QSA_SCORE / PF_QSA_POOLS are the dump gates.
namespace {

inline float qsa_bf2f(uint16_t h) {
    const uint32_t b = (uint32_t)h << 16;
    float f;
    __builtin_memcpy(&f, &b, sizeof(f));
    return f;
}

// The host stores f16-rounded f32 pool/ring values with ggml_float_to_half,
// which truncates the mantissa.  sycl::half(float) rounds instead, so a direct
// cast differs by 1 ulp on many values; use the same truncation to keep the
// device pool bit-identical to the host's.
inline sycl::half qsa_half_trunc(float f) {
    const uint16_t u = ggml_float_to_half(f);
    sycl::half h;
    __builtin_memcpy(&h, &u, sizeof(h));
    return h;
}

// PF_QSA_IDX_GEMM (default 1, bit-exact): tiled batched indexer projection.  The per-token kernel
// below reads the whole BF16 weight matrix once per token (on the 35B that is
// 640 x 2048 bf16 = 2.6 MB/token, ~2.6 GB/layer for a 992-token chunk), while
// the activation is already staged in SLM.  This kernel transposes the reuse:
// a work-group owns TT=8 tokens and 8 output rows (one row per warp), stages
// the token tile x[TT][128] in SLM per 128-wide K block, and reads each weight
// row once for all 8 tokens.  Weight traffic drops 8x and x traffic (from L2)
// grows to n_tok*K*4 * rows/8.  Every (token,row) dot keeps the exact classic
// lane mapping (lane k, k+32, k+64, k+96 accumulate into a0..a3 in increasing
// k) and the same reduce_over_group order, so the result matches the
// per-token kernel bit for bit when the compiler contracts the same FMA form
// (K must be a multiple of 128; the caller keeps the old kernel otherwise, and
// its tail loop routes the remainder to a0 only).
static void qsa_indexer_batch_gemm(queue & q, const float * x, const void * qw, const void * kw, int K, int qrows,
                                   int rows, int id, int n_tok, float * qout, float * kout) {
    const uint16_t * QW = (const uint16_t *)qw;
    const uint16_t * KW = (const uint16_t *)kw;
    constexpr int TT = 8;
    constexpr int BK = 128;
    // One warp owns one output row; a wider work-group shares the staged x
    // tile across more rows, cutting the x traffic from L2 (rows/8 blocks at
    // WG=256 -> rows/32 at WG=1024).  PF_QSA_IDX_GEMM_WG overrides the width
    // (clamped to the device max and a multiple of 32).
    int wg = si::env::i32("PF_QSA_IDX_GEMM_WG", 0);
    const int max_wg = si::dev::for_queue(q).hw.max_work_group_size;
    if (wg <= 0) {
        wg = 1024;
    }
    if (wg > max_wg) {
        wg = max_wg;
    }
    wg = (wg / 32) * 32;
    if (wg < 32) {
        wg = 32;
    }
    const int nwarps = wg / 32;
    const int ntiles = (n_tok + TT - 1) / TT;
    const int rblocks = (rows + nwarps - 1) / nwarps;
    q.submit([&](handler & h) {
        local_accessor<float, 1> xs((size_t)TT * BK, h);
        auto kfn = [=](nd_item<1> it) {
                           const int gid = (int)it.get_group(0);
                           const int rb = gid % rblocks;
                           const int tb = gid / rblocks;
                           const int tid = (int)it.get_local_id(0);
                           const int warp = tid / 32;
                           const int lane = tid % 32;
                           const auto sg = it.get_sub_group();
                           const int t0 = tb * TT;
                           const int ntile = sycl::min(TT, n_tok - t0);
                           const int r = rb * nwarps + warp;
                           const bool have_row = r < rows;
                           const uint16_t * w =
                               have_row ? (r < qrows ? QW + (size_t)r * K : KW + (size_t)(r - qrows) * K) : nullptr;
                           float a[TT][4];
#pragma unroll
                           for (int tt = 0; tt < TT; tt++) {
#pragma unroll
                               for (int j = 0; j < 4; j++) {
                                   a[tt][j] = 0.f;
                               }
                           }
                           for (int k0 = 0; k0 < K; k0 += BK) {
                               for (int i = tid; i < TT * BK; i += wg) {
                                   const int tt = i / BK;
                                   const int kk = i % BK;
                                   const int t = t0 + tt;
                                   const int k = k0 + kk;
                                   xs[(size_t)i] = (t < n_tok && k < K) ? x[(size_t)t * K + k] : 0.f;
                               }
                               sycl::group_barrier(it.get_group());
                               if (have_row) {
                                   const int k = k0 + lane;
                                   const float w0 = qsa_bf2f(w[k]);
                                   const float w1 = qsa_bf2f(w[k + 32]);
                                   const float w2 = qsa_bf2f(w[k + 64]);
                                   const float w3 = qsa_bf2f(w[k + 96]);
                                   // Compile-time tt indices so the TT x 4
                                   // accumulator tile stays in registers (a
                                   // runtime-indexed a[tt][q] is demoted to
                                   // private memory: the first version was
                                   // ~25 ms slower per chunk).
                                   if (ntile == TT) {
#pragma unroll
                                       for (int tt = 0; tt < TT; tt++) {
                                           const size_t base = (size_t)tt * BK;
                                           a[tt][0] += w0 * xs[base + lane];
                                           a[tt][1] += w1 * xs[base + lane + 32];
                                           a[tt][2] += w2 * xs[base + lane + 64];
                                           a[tt][3] += w3 * xs[base + lane + 96];
                                       }
                                   } else {
#pragma unroll
                                       for (int tt = 0; tt < TT; tt++) {
                                           if (tt < ntile) {
                                               const size_t base = (size_t)tt * BK;
                                               a[tt][0] += w0 * xs[base + lane];
                                               a[tt][1] += w1 * xs[base + lane + 32];
                                               a[tt][2] += w2 * xs[base + lane + 64];
                                               a[tt][3] += w3 * xs[base + lane + 96];
                                           }
                                       }
                                   }
                               }
                               sycl::group_barrier(it.get_group());
                           }
                           if (have_row) {
#pragma unroll
                               for (int tt = 0; tt < TT; tt++) {
                                   if (tt < ntile) {
                                       const float s = reduce_over_group(
                                           sg, (a[tt][0] + a[tt][1]) + (a[tt][2] + a[tt][3]), sycl::plus<float>());
                                       if (lane == 0) {
                                           const int t = t0 + tt;
                                           if (r < qrows) {
                                               qout[(size_t)t * qrows + r] = s;
                                           } else {
                                               kout[(size_t)t * id + (r - qrows)] = s;
                                           }
                                       }
                                   }
                               }
                           }
                       };
        h.parallel_for(nd_range<1>((size_t)ntiles * (size_t)rblocks * wg, wg), si::grf_kernel_sg32<decltype(kfn)>{kfn});
    });
}

} // namespace

void qsa_indexer_launch(queue & q, const float * x, const void * qw, const void * kw, int K, int inh, int id,
                        int n_rot, float rope_base, int pos, const float * q_norm, float * qout, float * kout,
                        float eps, const qsa_dyn_info * dyn) {
    if (K <= 0 || inh <= 0 || id <= 0) {
        return;
    }
    const int qrows = inh * id;
    const int rows = qrows + id;
    const uint16_t * QW = (const uint16_t *)qw;
    const uint16_t * KW = (const uint16_t *)kw;
    q.parallel_for(nd_range<1>((size_t)rows * 32, 32), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int r = it.get_group(0);
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_id();
        const uint16_t * w = r < qrows ? QW + (size_t)r * K : KW + (size_t)(r - qrows) * K;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        int k = lane;
        for (; k + 96 < K; k += 128) {
            a0 += qsa_bf2f(w[k]) * x[k];
            a1 += qsa_bf2f(w[k + 32]) * x[k + 32];
            a2 += qsa_bf2f(w[k + 64]) * x[k + 64];
            a3 += qsa_bf2f(w[k + 96]) * x[k + 96];
        }
        for (; k < K; k += 32) {
            a0 += qsa_bf2f(w[k]) * x[k];
        }
        const float s = reduce_over_group(sg, (a0 + a1) + (a2 + a3), sycl::plus<float>());
        if (lane == 0) {
            if (r < qrows) {
                qout[r] = s;
            } else {
                kout[r - qrows] = s;
            }
        }
    });
    // q_norm (RMS over the indexer head) + RoPE.  The old form ran one
    // work-item per head: the serial sin/cos chain (n_rot/2 pairs) on four
    // threads was ~50 us of the indexer call's ~70 us.  One work-group per
    // head, one thread per dimension: the RMS sum stays in the host's serial
    // j order on lane 0 (bit-identical), then every RoPE pair is computed in
    // parallel (each pair's arithmetic is independent, so the output is
    // bit-identical too).  Dimensions past n_rot keep the normed value.
    if (id <= 256) {
        q.submit([&](handler & ch) {
            local_accessor<float, 1> lsc(1, ch);
            ch.parallel_for(nd_range<1>((size_t)inh * (size_t)id, (size_t)id), [=](nd_item<1> it) {
                const int h = (int)it.get_group(0);
                const int d = (int)it.get_local_id(0);
                float * p = qout + (size_t)h * id;
                if (d == 0) {
                    float ss = 0.f;
                    for (int i = 0; i < id; i++) {
                        ss += p[i] * p[i];
                    }
                    lsc[0] = 1.f / sycl::sqrt(ss / (float)id + eps);
                }
                sycl::group_barrier(it.get_group());
                const float s = lsc[0];
                const int half = n_rot / 2;
                const float log2_base = sycl::log2(rope_base);
                const int rpos = dyn != nullptr ? dyn->pos : pos;
                if (d < half) {
                    const float x0 = p[d] * s * q_norm[d];
                    const float x1 = p[d + half] * s * q_norm[d + half];
                    const float ang = (float)rpos * sycl::exp2(-2.0f * d / (float)n_rot * log2_base);
                    const float c = sycl::cos(ang), sn = sycl::sin(ang);
                    p[d] = x0 * c - x1 * sn;
                    p[d + half] = x0 * sn + x1 * c;
                } else if (d >= (half > 0 ? n_rot : 0)) {
                    p[d] = p[d] * s * q_norm[d];
                }
            });
        });
        return;
    }
    // Fallback for an indexer wider than a work-group allows (not the shipped
    // geometry: id is 128).
    q.parallel_for(range<1>((size_t)inh), [=](sycl::id<1> h) {
        float * p = qout + (size_t)h * id;
        float ss = 0.f;
        for (int i = 0; i < id; i++) {
            ss += p[i] * p[i];
        }
        const float s = 1.f / sycl::sqrt(ss / (float)id + eps);
        for (int i = 0; i < id; i++) {
            p[i] = p[i] * s * q_norm[i];
        }
        const int half = n_rot / 2;
        const float log2_base = sycl::log2(rope_base);
        const int rpos = dyn != nullptr ? dyn->pos : pos;
        for (int i = 0; i < half; i++) {
            const float ang = (float)rpos * sycl::exp2(-2.0f * i / (float)n_rot * log2_base);
            const float c = sycl::cos(ang), sn = sycl::sin(ang);
            const float x0 = p[i], x1 = p[i + half];
            p[i] = x0 * c - x1 * sn;
            p[i + half] = x0 * sn + x1 * c;
        }
    });
}

// ---------------------------------------------------------------- device selector
// The rank key: larger is a better pool.  Scores are non-negative (a sum of
// rectified dots), so their f32 bit patterns are monotonic; the low 32 bits are
// the inverted pool index, so an equal score prefers the lower index and every
// key is unique.  A radix select can therefore stop at an exact n_top-th key.
inline uint64_t qsa_rank_key(float v, int idx) {
    union {
        float f;
        uint32_t u;
    } bits;
    bits.f = v >= 0.f ? v : 0.f;
    return ((uint64_t)bits.u << 32) | (uint32_t)(0xffffffffu - (uint32_t)idx);
}

void qsa_idx_update_launch(queue & q, const float * kraw, int pos, sycl::half * ring, sycl::half * pool, const float * k_norm,
                           int id, int kp, int n_rot, float rope_base, float eps, const qsa_dyn_info * dyn) {
    if (id <= 0 || id > 256 || kp <= 1) {
        return;
    }
    static const int par_env = si::env::i32("PF_QSA_UPD_PAR", 1);
    if (par_env == 0) {
        q.submit([&](handler & h) {
            local_accessor<float, 1> pl((size_t)id, h);
            h.parallel_for(nd_range<1>((size_t)256, 256), [=](nd_item<1> it) {
                const int d = (int)it.get_local_id(0);
                const int cp = dyn != nullptr ? dyn->pos : pos;
                const int cslot = cp % kp;
                const int cpidx = cp / kp;
                if (d < id) {
                    ring[(size_t)cslot * id + d] = qsa_half_trunc(kraw[d]);
                }
                sycl::group_barrier(it.get_group());
                if (d == 0 && cslot == kp - 1) {
                    const float inv_kp = 1.0f / (float)kp;
                    for (int j = 0; j < id; j++) {
                        float acc = (float)ring[j];
                        for (int t = 1; t < kp; t++) {
                            acc += (float)ring[(size_t)t * id + j];
                        }
                        pl[j] = inv_kp * acc;
                    }
                    float ss = 0.f;
                    for (int j = 0; j < id; j++) {
                        ss += pl[j] * pl[j];
                    }
                    const float s = 1.f / sycl::sqrt(ss / (float)id + eps);
                    for (int j = 0; j < id; j++) {
                        pl[j] = pl[j] * s * k_norm[j];
                    }
                    const int half = n_rot / 2;
                    const float log2_base = sycl::log2(rope_base);
                    const int rpos = cp - (kp - 1);
                    for (int i = 0; i < half; i++) {
                        const float ang = (float)rpos * sycl::exp2(-2.0f * i / (float)n_rot * log2_base);
                        const float c = sycl::cos(ang), sn = sycl::sin(ang);
                        const float x0 = pl[i], x1 = pl[i + half];
                        pl[i] = x0 * c - x1 * sn;
                        pl[i + half] = x0 * sn + x1 * c;
                    }
                    for (int j = 0; j < id; j++) {
                        pool[(size_t)cpidx * id + j] = qsa_half_trunc(pl[j]);
                    }
                }
            });
        });
        return;
    }
    // Parallel boundary path: each dim averages its own kp ring taps, the RMS
    // sum stays in the original j order on one thread, and each RoPE pair
    // computes its own sin/cos (the old form serialised all of that on lane 0,
    // ~80 us at every kp-th token).  The arithmetic order is unchanged.
    q.submit([&](handler & h) {
        local_accessor<float, 1> pl((size_t)id, h);
        local_accessor<float, 1> red(1, h);
        h.parallel_for(nd_range<1>((size_t)256, 256), [=](nd_item<1> it) {
            const int d = (int)it.get_local_id(0);
            const int cp = dyn != nullptr ? dyn->pos : pos;
            const int cslot = cp % kp;
            const int cpidx = cp / kp;
            const sycl::half hd = d < id ? qsa_half_trunc(kraw[d]) : sycl::half(0.f);
            if (d < id) {
                ring[(size_t)cslot * id + d] = hd;
                if (cslot == kp - 1) {
                    float acc = 0.f;
                    for (int t = 0; t < kp; t++) {
                        acc += t == cslot ? (float)hd : (float)ring[(size_t)t * id + d];
                    }
                    pl[d] = (1.0f / (float)kp) * acc;
                }
            }
            sycl::group_barrier(it.get_group());
            if (cslot != kp - 1) {
                return;
            }
            if (d == 0) {
                float ss = 0.f;
                for (int j = 0; j < id; j++) {
                    ss += pl[j] * pl[j];
                }
                red[0] = 1.f / sycl::sqrt(ss / (float)id + eps);
            }
            sycl::group_barrier(it.get_group());
            const float s = red[0];
            if (d < id) {
                pl[d] = pl[d] * s * k_norm[d];
            }
            sycl::group_barrier(it.get_group());
            const int half = n_rot / 2;
            const float log2_base = sycl::log2(rope_base);
            const int rpos = cp - (kp - 1);
            if (d < half) {
                const float ang = (float)rpos * sycl::exp2(-2.0f * d / (float)n_rot * log2_base);
                const float c = sycl::cos(ang), sn = sycl::sin(ang);
                const float x0 = pl[d], x1 = pl[d + half];
                pool[(size_t)cpidx * id + d] = qsa_half_trunc(x0 * c - x1 * sn);
                pool[(size_t)cpidx * id + d + half] = qsa_half_trunc(x0 * sn + x1 * c);
            } else if (d >= (half > 0 ? n_rot : 0) && d < id) {
                pool[(size_t)cpidx * id + d] = qsa_half_trunc(pl[d]);
            }
        });
    });
}

void qsa_score_launch(queue & q, const float * qact, const sycl::half * pool, int n_pool, int id, int inh, float inv,
                      float * scores, const qsa_dyn_info * dyn) {
    if (n_pool <= 0 || id <= 0 || inh <= 0) {
        return;
    }
    // The per-pool loop below keeps the original fp order per head (k ascending,
    // then the rectified head sum in h order) so its scores are bit-identical,
    // but reads the pool row ONCE for all heads and via half8 vector loads.  The
    // scalar head-outer form re-read the row `inh` times from global and was
    // 0.15 ms/layer at 4k pools (1.25 ms at 131k pools, beyond L2) against
    // 0.023/0.094 ms here; qwen4exp's indexer is 4 heads x 128 dims.
    q.parallel_for(range<1>((size_t)n_pool), [=](sycl::id<1> pi) {
        const int p = (int)pi;
        if (dyn != nullptr && p >= dyn->n_pool) {
            return;
        }
        const sycl::half * pl = pool + (size_t)p * id;
        if (inh == 4 && (id % 8) == 0) {
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            const float * q0 = qact;
            const float * q1 = qact + id;
            const float * q2 = qact + 2 * (size_t)id;
            const float * q3 = qact + 3 * (size_t)id;
            for (int k = 0; k < id; k += 8) {
                const sycl::vec<sycl::half, 8> hv = *reinterpret_cast<const sycl::vec<sycl::half, 8> *>(pl + k);
                for (int j = 0; j < 8; j++) {
                    const float pv = (float)hv[j];
                    const int kk = k + j;
                    d0 += q0[kk] * pv;
                    d1 += q1[kk] * pv;
                    d2 += q2[kk] * pv;
                    d3 += q3[kk] * pv;
                }
            }
            float s = 0.f;
            s += d0 > 0.f ? d0 : 0.f;
            s += d1 > 0.f ? d1 : 0.f;
            s += d2 > 0.f ? d2 : 0.f;
            s += d3 > 0.f ? d3 : 0.f;
            scores[p] = s * inv;
            return;
        }
        float s = 0.f;
        for (int h = 0; h < inh; h++) {
            const float * qh = qact + (size_t)h * id;
            float d = 0.f;
            for (int k = 0; k < id; k++) {
                d += qh[k] * (float)pl[k];
            }
            s += d > 0.f ? d : 0.f;
        }
        scores[p] = s * inv;
    });
}

// Sort by index and expand into the host selector's `sel` order.  n_top <= 512,
// so one element per lane; the pad is INT_MAX.  The result is exactly the host's
// `sel`: complete pools ascending, then the incomplete tail.  Shared by the
// single-work-group `qsa_topk_launch` and the parallel `qsa_topk_par_launch`, so
// the two selectors produce byte-identical output.
static void qsa_topk_sort_expand(queue & q, int32_t * pools, int32_t * sel, int n_top, int kp, int n_vis,
                                 int expand_tokens, const qsa_dyn_info * dyn) {
    q.submit([&](handler & h) {
        local_accessor<int32_t, 1> sk(512, h);
        h.parallel_for(nd_range<1>((size_t)512, 512), [=](nd_item<1> it) {
            const int i = (int)it.get_local_id(0);
            const int nt = dyn != nullptr ? dyn->n_top : n_top;
            const int nvis = dyn != nullptr ? dyn->n_vis : n_vis;
            sk[i] = i < nt ? pools[i] : INT_MAX;
            sycl::group_barrier(it.get_group());
            for (int k = 2; k <= 512; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    const int partner = i ^ j;
                    if (partner > i) {
                        const bool asc = ((i & k) == 0);
                        const int32_t a = sk[i], b = sk[partner];
                        if (asc ? (a > b) : (a < b)) {
                            sk[i] = b;
                            sk[partner] = a;
                        }
                    }
                    sycl::group_barrier(it.get_group());
                }
            }
            const int npool = nvis / kp;
            if (!expand_tokens) {
                if (i < nt) {
                    sel[i] = sk[i];
                    pools[i] = sk[i];
                }
                return;
            }
            const int nsel = nt * kp + (nvis - npool * kp);
            for (int j = i; j < nsel; j += 512) {
                sel[j] = j < nt * kp ? sk[j / kp] * kp + (j % kp) : npool * kp + (j - nt * kp);
            }
            if (i < nt) {
                pools[i] = sk[i];
            }
        });
    });
}

// One work-group.  The radix pass is the ONNX TopK's: 8 key bytes, a 256-bin
// SLM histogram, keep the bucket that holds the n_top-th key.  The keys are
// unique, so the cutoff is exact.  A bitonic sort of the <=512 selected pools
// follows, by index, then the expansion into the host selector's `sel` order
// (pools ascending, kp keys each, then the incomplete tail).
void qsa_topk_launch(queue & q, const float * scores, int n_pool, int n_top, int kp, int n_vis, int32_t * pools,
                     int32_t * sel, int expand_tokens, const qsa_dyn_info * dyn) {
    if (n_pool <= 0 || n_top <= 0 || n_top > 512 || kp <= 1) {
        return;
    }
    static const int wg_env = si::env::i32("PF_QSA_TOPK_WG", 0);
    const int max_wg = si::dev::for_queue(q).hw.max_work_group_size;
    const int WG = wg_env > 0 ? std::min(wg_env, max_wg > 0 ? max_wg : 1024)
                              : std::min(1024, max_wg > 0 ? max_wg : 256);
    const int nwarp = (WG + 31) / 32;
    // One work-group.  The radix pass is the ONNX TopK's: 8 key bytes, a 256-bin
    // histogram, keep the bucket that holds the n_top-th key.  The histogram is
    // per-warp (nwarp x 256 words, <= 32 KiB at WG 1024): the single shared
    // 256-bin histogram serialised every lane of the work-group on the same
    // local atomic when the score exponent buckets were few (probe at 32768
    // pools: 0.053 vs 0.021 ms for the first pass).  The keys are unique; a
    // pass can stop early whenever the cutoff bucket's cumulative count is
    // exactly the remaining rank (all keys in the bucket are selected, so the
    // cutoff has low bits zero and `key >= cutoff` still yields exactly n_top).
    // The selected pool ids are then bitonic-sorted and expanded into `sel`
    // in the same kernel (the old separate sort+expand launch read the pool
    // ids back from global and cost a second launch per layer).
    q.submit([&](handler & h) {
        local_accessor<uint32_t, 1> hist((size_t)nwarp * 256, h);
        local_accessor<uint64_t, 1> lprefix(1, h);
        local_accessor<int, 1> lrem(1, h);
        local_accessor<int, 1> lpos(1, h);
        local_accessor<int, 1> ldone(1, h);
        local_accessor<int32_t, 1> lsk(512, h);
        h.parallel_for(nd_range<1>((size_t)WG, WG), [=](nd_item<1> it) {
            const int tid = (int)it.get_local_id(0);
            const int warp = tid / 32;
            const int np = dyn != nullptr ? dyn->n_pool : n_pool;
            const int nt = dyn != nullptr ? dyn->n_top : n_top;
            const int nvis = dyn != nullptr ? dyn->n_vis : n_vis;
            // Dense-equivalent selection: every visible pool is selected.  The
            // pool ids and the expansion are the identity.
            if (nt >= np) {
                for (int i = tid; i < np; i += WG) {
                    pools[i] = (int32_t)i;
                }
                const int npool = nvis / kp;
                if (!expand_tokens) {
                    for (int i = tid; i < nt; i += WG) {
                        sel[i] = i;
                    }
                    return;
                }
                const int nsel = nt * kp + (nvis - npool * kp);
                for (int j = tid; j < nsel; j += WG) {
                    sel[j] = j < nt * kp ? (j / kp) * kp + (j % kp) : npool * kp + (j - nt * kp);
                }
                return;
            }
            if (tid == 0) {
                lprefix[0] = 0;
                lrem[0] = nt;
                ldone[0] = 0;
                lpos[0] = 0;
            }
            sycl::group_barrier(it.get_group());
            for (int shift = 56; shift >= 0; shift -= 8) {
                for (int i = tid; i < nwarp * 256; i += WG) {
                    hist[i] = 0;
                }
                sycl::group_barrier(it.get_group());
                const uint64_t mask = shift == 56 ? 0ULL : (~0ULL << (shift + 8));
                const uint64_t pref = lprefix[0];
                for (int c = tid; c < np; c += WG) {
                    const uint64_t key = qsa_rank_key(scores[c], c);
                    if ((key & mask) != pref) {
                        continue;
                    }
                    const uint32_t b = (uint32_t)((key >> shift) & 0xff);
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space>
                        a(hist[(size_t)warp * 256 + b]);
                    a.fetch_add(1);
                }
                sycl::group_barrier(it.get_group());
                // Reduce the per-warp histograms into hist[0..255].  Each bin
                // b is read only by thread b, so writing hist[b] in place is
                // race-free behind the barrier.
                for (int b = tid; b < 256; b += WG) {
                    uint32_t tot = 0;
                    for (int w = 0; w < nwarp; w++) {
                        tot += hist[(size_t)w * 256 + b];
                    }
                    hist[b] = tot;
                }
                sycl::group_barrier(it.get_group());
                if (tid == 0) {
                    const int rem = lrem[0];
                    int acc = 0, b = -1;
                    for (int xb = 255; xb >= 0; --xb) {
                        acc += (int)hist[xb];
                        if (acc >= rem) {
                            b = xb;
                            break;
                        }
                    }
                    if (b >= 0) {
                        const int hb = (int)hist[b];
                        lprefix[0] |= (uint64_t)(uint32_t)b << shift;
                        lrem[0] = rem - (acc - hb);
                        // The bucket holding the rank-th key is fully selected
                        // when the cumulative count lands exactly on `rem` (a
                        // singleton bucket is the special case hb == 1): its
                        // keys are all needed, so the cutoff low bits stay zero.
                        if (acc == rem) {
                            ldone[0] = 1;
                        }
                    }
                }
                sycl::group_barrier(it.get_group());
                if (ldone[0] != 0) {
                    break;
                }
            }
            const uint64_t cutoff = lprefix[0];
            for (int i = tid; i < 512; i += WG) {
                lsk[i] = INT_MAX;
            }
            sycl::group_barrier(it.get_group());
            for (int c = tid; c < np; c += WG) {
                const uint64_t key = qsa_rank_key(scores[c], c);
                if (key < cutoff) {
                    continue;
                }
                sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>
                    a(lpos[0]);
                const int slot = a.fetch_add(1);
                if (slot < nt) {
                    lsk[slot] = (int32_t)c;
                }
            }
            sycl::group_barrier(it.get_group());
            // Bitonic sort of the <=512 selected pool ids by index, in SLM.
            for (int k = 2; k <= 512; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    for (int i = tid; i < 512; i += WG) {
                        const int partner = i ^ j;
                        if (partner > i) {
                            const bool asc = ((i & k) == 0);
                            const int32_t a = lsk[i], b = lsk[partner];
                            if (asc ? (a > b) : (a < b)) {
                                lsk[i] = b;
                                lsk[partner] = a;
                            }
                        }
                    }
                    sycl::group_barrier(it.get_group());
                }
            }
            const int npool = nvis / kp;
            if (!expand_tokens) {
                for (int i = tid; i < nt; i += WG) {
                    sel[i] = lsk[i];
                    pools[i] = lsk[i];
                }
                return;
            }
            const int nsel = nt * kp + (nvis - npool * kp);
            for (int j = tid; j < nsel; j += WG) {
                sel[j] = j < nt * kp ? lsk[j / kp] * kp + (j % kp) : npool * kp + (j - nt * kp);
            }
            for (int i = tid; i < nt; i += WG) {
                pools[i] = lsk[i];
            }
        });
    });
}

// Multi-work-group exact radix select.  Same cutoff and same selected set as
// `qsa_topk_launch` (the single-work-group oracle), but the 8 per-byte radix
// passes are spread across `n_wg` work-groups so the scan is not serialised on
// one Xe core (the O(depth) wall at 1M on the single-WG form).  Each pass is a
// per-WG SLM histogram merged into a global 256-bin histogram (atomics), then a
// one-work-group finalize updates `pref`/`rem` in `qsa_state::dev_buf` scratch;
// the gather reserves per-WG slot ranges from one global counter so only one
// global atomic per work-group is paid.  The keys are unique, so the cutoff is
// exact and `>= cutoff` holds exactly `n_top` pools; the shared sort/expand then
// makes `pools`/`sel` byte-identical to the oracle.
void qsa_topk_par_launch(queue & q, const float * scores, int n_pool, int n_top, int kp, int n_vis, int32_t * pools,
                         int32_t * sel, int expand_tokens, uint32_t * hist, uint64_t * pref, int32_t * rem,
                         int32_t * cnt, const qsa_dyn_info * dyn) {
    if (n_pool <= 0 || n_top <= 0 || n_top > 512 || kp <= 1) {
        return;
    }
    if (dyn == nullptr && n_top >= n_pool) {
        q.parallel_for(range<1>((size_t)n_pool), [=](sycl::id<1> i) { pools[i] = (int32_t)i; });
    } else {
        constexpr int WG = 256;
        // ~512 pools per work-group bounds the per-WG SLM match buffer and keeps
        // every Xe core busy without over-subscribing.  For the recorded sparse
        // graph `n_pool` is the grid capacity and the live pool/top counts come
        // from `dyn` in device memory, so the grid and chunk stay fixed across
        // replay while the pool set grows.
        const int n_wg = (n_pool + 511) / 512;
        const int chunk = (n_pool + n_wg - 1) / n_wg; // <= 512
        // Two 256-bin histograms, alternating per pass.  Each pass's finalize
        // zeroes the buffer the *next* pass will use, so no separate memset
        // launch is needed (this decode is launch-bound, so the command count
        // matters at 128k even though the scan itself is the 1M wall).
        uint32_t * hb0 = hist;
        uint32_t * hb1 = hist + 256;
        q.single_task([=]() {
            pref[0] = 0ULL;
            rem[0] = dyn != nullptr ? dyn->n_top : n_top;
            for (int i = 0; i < 256; i++) {
                hb0[i] = 0;
            }
        });
        for (int shift = 56; shift >= 0; shift -= 8) {
            const int pass = (56 - shift) / 8;
            const bool last = shift == 0;
            uint32_t * cur = (pass & 1) ? hb1 : hb0; // this pass accumulates here
            uint32_t * nxt = (pass & 1) ? hb0 : hb1; // next pass is zeroed here
            const uint64_t mask = shift == 56 ? 0ULL : (~0ULL << (shift + 8));
            q.submit([&](handler & h) {
                local_accessor<uint32_t, 1> lh(256, h);
                h.parallel_for(nd_range<1>((size_t)n_wg * WG, WG), [=](nd_item<1> it) {
                    const int wg = (int)it.get_group(0);
                    const int lane = (int)it.get_local_id(0);
                    for (int i = lane; i < 256; i += WG) {
                        lh[i] = 0;
                    }
                    sycl::group_barrier(it.get_group());
                    const uint64_t pref_v = pref[0];
                    const int np = dyn != nullptr ? dyn->n_pool : n_pool;
                    const int beg = wg * chunk;
                    const int end = beg + chunk < np ? beg + chunk : np;
                    for (int c = beg + lane; c < end; c += WG) {
                        const uint64_t key = qsa_rank_key(scores[c], c);
                        if ((key & mask) != pref_v) {
                            continue;
                        }
                        const uint32_t b = (uint32_t)((key >> shift) & 0xff);
                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>
                            a(lh[b]);
                        a.fetch_add(1);
                    }
                    sycl::group_barrier(it.get_group());
                    for (int i = lane; i < 256; i += WG) {
                        const uint32_t v = lh[i];
                        if (v == 0) {
                            continue;
                        }
                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                         sycl::access::address_space::global_space>
                            g(cur[i]);
                        g.fetch_add(v);
                    }
                });
            });
            q.single_task([=]() {
                const int rmn = rem[0];
                int acc = 0, b = -1;
                for (int xb = 255; xb >= 0; --xb) {
                    acc += (int)cur[xb];
                    if (acc >= rmn) {
                        b = xb;
                        break;
                    }
                }
                if (b >= 0) {
                    pref[0] |= (uint64_t)(uint32_t)b << shift;
                    rem[0] = rmn - (acc - (int)cur[b]);
                }
                for (int i = 0; i < 256; i++) {
                    nxt[i] = 0;
                }
                if (last) {
                    cnt[0] = 0;
                }
            });
        }
        // Gather every key >= cutoff.  Each work-group reserves one contiguous
        // range from the global counter, so the global atomic count is one per
        // work-group; the following sort makes the intra-range order irrelevant.
        q.submit([&](handler & h) {
            local_accessor<int32_t, 1> lmatch(512, h);
            local_accessor<int, 1> lcount(1, h);
            local_accessor<int, 1> lbase(1, h);
            h.parallel_for(nd_range<1>((size_t)n_wg * WG, WG), [=](nd_item<1> it) {
                const int wg = (int)it.get_group(0);
                const int lane = (int)it.get_local_id(0);
                if (lane == 0) {
                    lcount[0] = 0;
                }
                sycl::group_barrier(it.get_group());
                const uint64_t cutoff = pref[0];
                const int np = dyn != nullptr ? dyn->n_pool : n_pool;
                const int beg = wg * chunk;
                const int end = beg + chunk < np ? beg + chunk : np;
                for (int c = beg + lane; c < end; c += WG) {
                    const uint64_t key = qsa_rank_key(scores[c], c);
                    if (key < cutoff) {
                        continue;
                    }
                    sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space>
                        a(lcount[0]);
                    const int l = a.fetch_add(1);
                    if (l < 512) {
                        lmatch[l] = (int32_t)c;
                    }
                }
                sycl::group_barrier(it.get_group());
                if (lane == 0) {
                    sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                     sycl::access::address_space::global_space>
                        g(cnt[0]);
                    lbase[0] = g.fetch_add(lcount[0]);
                }
                sycl::group_barrier(it.get_group());
                const int base = lbase[0];
                const int lc = lcount[0];
                const int nt = dyn != nullptr ? dyn->n_top : n_top;
                for (int i = lane; i < lc; i += WG) {
                    const int slot = base + i;
                    if (slot < nt) {
                        pools[slot] = lmatch[i];
                    }
                }
            });
        });
    }
    qsa_topk_sort_expand(q, pools, sel, n_top, kp, n_vis, expand_tokens, dyn);
}

// ---------------------------------------------------------------- batch prefill selector
// PF_QSA_PF_SEL_DEV.  The host selector drains the in-order queue between a
// layer's rope and its `wo`, then runs a BF16 indexer GEMV, a per-row score and
// a top-k on the host while the device idles.  These four kernels move that
// whole chain onto the card for a prefill chunk.  The values are the same
// (the ring/pool update replays the host's per-token order, and the score/top-k
// use the same rank rule as the decode selector), so only fp accumulation
// order differs from the host path.

// Batched indexer projection: one token's BF16 q/k projection, then q_norm and
// RoPE on the q rows.  `x` is the live `mixed` activation, [n_tok][K].
void qsa_indexer_batch_launch(queue & q, const float * x, const void * qw, const void * kw, int K, int inh, int id,
                              int n_rot, float rope_base, int pos0, const float * q_norm, float * qout,
                              float * kout, float eps, int n_tok) {
    if (K <= 0 || inh < 0 || id <= 0 || n_tok <= 0) {
        return;
    }
    const int qrows = inh * id;
    const int rows = qrows + id;
    const uint16_t * QW = (const uint16_t *)qw;
    const uint16_t * KW = (const uint16_t *)kw;
    // PF_QSA_IDX_GEMM (default 1, bit-exact): tiled projection reusing each weight row
    // across TT=8 tokens (requires K % 128 == 0 for the exact accumulation
    // order; see qsa_indexer_batch_gemm).
    if (si::env::i32("PF_QSA_IDX_GEMM", 1) != 0 && (K % 128) == 0) {
        qsa_indexer_batch_gemm(q, x, qw, kw, K, qrows, rows, id, n_tok, qout, kout);
    } else {
    // One work-group per token, x staged in SLM, one sub-group per output row.
    // The activation is read from global once per token (the per-row form read
    // it 640x and was bandwidth-bound), and each row's dot is split over the
    // 32 lanes so the weight read is coalesced - the single-thread serial dot
    // was latency-bound on the weight loads and ~4x slower.
    constexpr int WG = 256;
    q.submit([&](handler & h) {
        local_accessor<float, 1> xs((size_t)K, h);
        h.parallel_for(nd_range<1>((size_t)n_tok * WG, WG), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int t = (int)it.get_group(0);
            const auto sg = it.get_sub_group();
            const int lane = (int)sg.get_local_id();
            const int sgi = (int)it.get_local_id(0) / 32;
            const float * xt = x + (size_t)t * K;
            for (int i = (int)it.get_local_id(0); i < K; i += WG) {
                xs[i] = xt[i];
            }
            sycl::group_barrier(it.get_group());
            for (int r = sgi; r < rows; r += WG / 32) {
                const uint16_t * w = r < qrows ? QW + (size_t)r * K : KW + (size_t)(r - qrows) * K;
                float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                int k = lane;
                for (; k + 96 < K; k += 128) {
                    a0 += qsa_bf2f(w[k]) * xs[k];
                    a1 += qsa_bf2f(w[k + 32]) * xs[k + 32];
                    a2 += qsa_bf2f(w[k + 64]) * xs[k + 64];
                    a3 += qsa_bf2f(w[k + 96]) * xs[k + 96];
                }
                for (; k < K; k += 32) {
                    a0 += qsa_bf2f(w[k]) * xs[k];
                }
                float s = reduce_over_group(sg, (a0 + a1) + (a2 + a3), sycl::plus<float>());
                if (lane == 0) {
                    if (r < qrows) {
                        qout[(size_t)t * qrows + r] = s;
                    } else {
                        kout[(size_t)t * id + (r - qrows)] = s;
                    }
                }
            }
        });
    });
    }
    if (inh > 0) {
        // PF_QSA_IDX_PAR (default off): one work-group per (token, head), one
        // thread per dimension.  The RMS sum keeps the serial j order on
        // thread 0, each RoPE pair computes its own sin/cos, and the algebra is
        // the same sequence as the serial kernel below, so the output is
        // bit-identical (~40 us/layer saved on the decode indexer path; the
        // batch kernel previously left the whole normalization on one thread
        // per (token, head)).
        if (si::env::i32("PF_QSA_IDX_PAR", 0) != 0 && id <= 256) {
            q.submit([&](handler & h) {
                local_accessor<float, 1> ls(1, h);
                h.parallel_for(nd_range<1>((size_t)n_tok * (size_t)inh * (size_t)id, (size_t)id),
                               [=](nd_item<1> it) {
                                   const int gh = (int)it.get_group(0);
                                   const int d = (int)it.get_local_id(0);
                                   const int t = gh / inh;
                                   const int hh = gh % inh;
                                   float * p = qout + (size_t)t * qrows + (size_t)hh * id;
                                   if (d == 0) {
                                       float ss = 0.f;
                                       for (int i = 0; i < id; i++) {
                                           ss += p[i] * p[i];
                                       }
                                       ls[0] = 1.f / sycl::sqrt(ss / (float)id + eps);
                                   }
                                   sycl::group_barrier(it.get_group());
                                   const float s = ls[0];
                                   const int half = n_rot / 2;
                                   const float log2_base = sycl::log2(rope_base);
                                   const int pos = pos0 + t;
                                   if (d < half) {
                                       const float x0 = p[d] * s * q_norm[d];
                                       const float x1 = p[d + half] * s * q_norm[d + half];
                                       const float ang = (float)pos * sycl::exp2(-2.0f * d / (float)n_rot * log2_base);
                                       const float c = sycl::cos(ang), sn = sycl::sin(ang);
                                       p[d] = x0 * c - x1 * sn;
                                       p[d + half] = x0 * sn + x1 * c;
                                   } else if (d >= (half > 0 ? n_rot : 0)) {
                                       p[d] = p[d] * s * q_norm[d];
                                   }
                               });
            });
            return;
        }
        q.parallel_for(range<1>((size_t)n_tok * (size_t)inh), [=](sycl::id<1> gi) {
            const int t = (int)gi / inh;
            const int h = (int)gi % inh;
            float * p = qout + (size_t)t * qrows + (size_t)h * id;
            float ss = 0.f;
            for (int i = 0; i < id; i++) {
                ss += p[i] * p[i];
            }
            const float s = 1.f / sycl::sqrt(ss / (float)id + eps);
            for (int i = 0; i < id; i++) {
                p[i] = p[i] * s * q_norm[i];
            }
            const int half = n_rot / 2;
            const float log2_base = sycl::log2(rope_base);
            const int pos = pos0 + t;
            for (int i = 0; i < half; i++) {
                const float ang = (float)pos * sycl::exp2(-2.0f * i / (float)n_rot * log2_base);
                const float c = sycl::cos(ang), sn = sycl::sin(ang);
                const float x0 = p[i], x1 = p[i + half];
                p[i] = x0 * c - x1 * sn;
                p[i + half] = x0 * sn + x1 * c;
            }
        });
    }
}

// Batched ring/pool update.  One work-group walks the chunk's tokens in order
// (the ring is `kp` entries indexed by pos % kp, so a pool completion reads the
// kp most recent raw keys exactly as the host does).  `kraw` is [n_tok][id].
void qsa_idx_update_batch_launch(queue & q, const float * kraw, int pos0, sycl::half * ring, sycl::half * pool,
                                 float * poolf, const float * k_norm, int id, int kp, int n_rot, float rope_base,
                                 float eps, int n_tok) {
    if (id <= 0 || id > 256 || kp <= 1 || n_tok <= 0) {
        return;
    }
    // Pools are independent: each completes from its kp raw keys (positions
    // p*kp .. p*kp+kp-1), so one work-item per (pool, dim) averages in parallel.
    // The first pool may straddle pos0; its members before pos0 are the handed-
    // off ring cells (already f16-rounded), the rest are this chunk's `kraw`.
    // The ring is rewritten afterwards, so the pool pass reads the old values.
    const int p0 = pos0 / kp;
    const int pl = (pos0 + n_tok) / kp - 1;
    const int npools = pl - p0 + 1;
    if (npools > 0) {
        q.parallel_for(range<1>((size_t)npools * (size_t)id), [=](sycl::id<1> gi) {
            const int p = p0 + (int)(gi / (size_t)id);
            const int d = (int)(gi % (size_t)id);
            float acc = 0.f;
            for (int j = 0; j < kp; j++) {
                const int qpos = p * kp + j;
                if (qpos < pos0) {
                    acc += (float)ring[(size_t)(qpos % kp) * id + d]; // stored f16-rounded
                } else {
                    acc += ggml_half_to_float(ggml_float_to_half(kraw[(size_t)(qpos - pos0) * id + d]));
                }
            }
            poolf[(size_t)(p - p0) * id + d] = (1.0f / (float)kp) * acc;
        });
        // k_norm + RoPE per completed pool (independent, one work-item each).
        // PF_QSA_UPD_BATCH_PAR (default 1, bit-exact) parallelises the per-dimension
        // norm/RoPE over a work-group of `id` threads: thread 0 keeps the
        // serial j-order RMS sum, each RoPE pair computes its own sin/cos, and
        // every value is the same f32 expression as the serial form (bit-
        // identical output, no per-pool ~64-deep serial sin/cos chain).
        if (si::env::i32("PF_QSA_UPD_BATCH_PAR", 1) != 0 && id <= 256) {
            q.submit([&](handler & h) {
                local_accessor<float, 1> ls(1, h);
                h.parallel_for(nd_range<1>((size_t)npools * (size_t)id, (size_t)id), [=](nd_item<1> it) {
                    const int pi = (int)it.get_group(0);
                    const int d = (int)it.get_local_id(0);
                    const int p = p0 + pi;
                    float * pp = poolf + (size_t)pi * id;
                    if (d == 0) {
                        float ss = 0.f;
                        for (int j = 0; j < id; j++) {
                            ss += pp[j] * pp[j];
                        }
                        ls[0] = 1.f / sycl::sqrt(ss / (float)id + eps);
                    }
                    sycl::group_barrier(it.get_group());
                    const float s = ls[0];
                    const int half = n_rot / 2;
                    const float log2_base = sycl::log2(rope_base);
                    const int rpos = p * kp; // the pool's RoPE position: last token - (kp-1)
                    if (d < half) {
                        const float x0 = pp[d] * s * k_norm[d];
                        const float x1 = pp[d + half] * s * k_norm[d + half];
                        const float ang = (float)rpos * sycl::exp2(-2.0f * d / (float)n_rot * log2_base);
                        const float c = sycl::cos(ang), sn = sycl::sin(ang);
                        pool[(size_t)p * id + d] = qsa_half_trunc(x0 * c - x1 * sn);
                        pool[(size_t)p * id + d + half] = qsa_half_trunc(x0 * sn + x1 * c);
                    } else if (d >= (half > 0 ? n_rot : 0)) {
                        pool[(size_t)p * id + d] = qsa_half_trunc(pp[d] * s * k_norm[d]);
                    }
                });
            });
        } else {
            q.parallel_for(range<1>((size_t)npools), [=](sycl::id<1> pi) {
                const int p = p0 + (int)pi;
                float * pp = poolf + (size_t)(p - p0) * id;
                float ss = 0.f;
                for (int j = 0; j < id; j++) {
                    ss += pp[j] * pp[j];
                }
                const float s = 1.f / sycl::sqrt(ss / (float)id + eps);
                for (int j = 0; j < id; j++) {
                    pp[j] = pp[j] * s * k_norm[j];
                }
                const int half = n_rot / 2;
                const float log2_base = sycl::log2(rope_base);
                const int rpos = p * kp; // the pool's RoPE position: last token - (kp-1)
                for (int i = 0; i < half; i++) {
                    const float ang = (float)rpos * sycl::exp2(-2.0f * i / (float)n_rot * log2_base);
                    const float c = sycl::cos(ang), sn = sycl::sin(ang);
                    const float x0 = pp[i], x1 = pp[i + half];
                    pp[i] = x0 * c - x1 * sn;
                    pp[i + half] = x0 * sn + x1 * c;
                }
                for (int j = 0; j < id; j++) {
                    pool[(size_t)p * id + j] = qsa_half_trunc(pp[j]);
                }
            });
        }
    }
    // Ring: only the last min(n_tok, kp) tokens are needed for the next partial
    // group; their slots are distinct, so they can be written in parallel.
    const int nw = std::min(n_tok, kp);
    q.parallel_for(range<1>((size_t)nw * (size_t)id), [=](sycl::id<1> gi) {
        const int t = n_tok - nw + (int)(gi / (size_t)id);
        const int d = (int)(gi % (size_t)id);
        const int pos = pos0 + t;
        ring[(size_t)(pos % kp) * id + d] = qsa_half_trunc(kraw[(size_t)t * id + d]);
    });
}

// Per-row pool score for a prefill chunk: scores[r][p] =
// sum_h max(dot(q[r][h], pool[p]), 0) * inv.  `qact` is [n_tok][inh*id].
// One work-group per (row, 8-pool block): the q row is staged in SLM once and
// reused by the 8 sub-groups, each of which scores one pool with a 32-lane dot
// (the per-(row,pool) serial form was latency-bound on a 512-long dependent
// FMA chain and the uncoalesced pool reads).
template <int R, int P>
static void qsa_score_tile_impl(queue & q, const float * qact, const sycl::half * pool, int n_pool, float inv,
                                float * scores, int n_tok) {
    constexpr int WG = 256;
    const int nr_tiles = (n_tok + R - 1) / R;
    const int np_tiles = (n_pool + P - 1) / P;
        q.submit([&](handler & h) {
            local_accessor<float, 1> ps((size_t)P * 128, h);
            h.parallel_for(nd_range<1>((size_t)nr_tiles * (size_t)np_tiles * WG, WG),
                           [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                               const int gid = (int)it.get_group(0);
                               const int rt = gid / np_tiles;
                               const int pt = gid % np_tiles;
                               const int tid = (int)it.get_local_id(0);
                               const int warp = tid / 32;
                               const int lane = tid % 32;
                               const auto sg = it.get_sub_group();
                               const int t0 = rt * R;
                               const int p0 = pt * P;
                               for (int i = tid; i < P * 16; i += WG) {
                                   const int pp = i / 16;
                                   const int kk = (i % 16) * 8;
                                   const int pi = p0 + pp;
                                   sycl::vec<sycl::half, 8> hv((sycl::half)0.f, (sycl::half)0.f,
                                                                (sycl::half)0.f, (sycl::half)0.f,
                                                                (sycl::half)0.f, (sycl::half)0.f,
                                                                (sycl::half)0.f, (sycl::half)0.f);
                                   if (pi < n_pool) {
                                       hv = *reinterpret_cast<const sycl::vec<sycl::half, 8> *>(pool
                                                                                                 + (size_t)pi * 128
                                                                                                 + kk);
                                   }
                                   const sycl::float4 a((float)hv[0], (float)hv[1], (float)hv[2],
                                                        (float)hv[3]);
                                   const sycl::float4 b((float)hv[4], (float)hv[5], (float)hv[6],
                                                        (float)hv[7]);
                                   *reinterpret_cast<sycl::float4 *>(&ps[(size_t)pp * 128 + kk]) = a;
                                   *reinterpret_cast<sycl::float4 *>(&ps[(size_t)pp * 128 + kk + 4]) = b;
                               }
                               sycl::group_barrier(it.get_group());
                               const int nr = sycl::min(R, n_tok - t0);
                               const int np = sycl::min(P, n_pool - p0);
                               if (warp >= nr) {
                                   return;
                               }
                               const int row = t0 + warp;
                               const int hl = lane >> 3;
                               const int sub = lane & 7;
                               const float * qh = qact + (size_t)row * 512 + (size_t)hl * 128 + sub * 4;
                               const sycl::float4 q0 = *reinterpret_cast<const sycl::float4 *>(qh);
                               const sycl::float4 q1 = *reinterpret_cast<const sycl::float4 *>(qh + 32);
                               const sycl::float4 q2 = *reinterpret_cast<const sycl::float4 *>(qh + 64);
                               const sycl::float4 q3 = *reinterpret_cast<const sycl::float4 *>(qh + 96);
                               int p = 0;
                               for (; p + 1 < np; p += 2) {
                                   const float * pa = &ps[(size_t)p * 128 + sub * 4];
                                   const float * pb = &ps[(size_t)(p + 1) * 128 + sub * 4];
                                   float d0 = 0.f, d1 = 0.f;
                                   {
                                       const sycl::float4 a0 = *reinterpret_cast<const sycl::float4 *>(pa);
                                       const sycl::float4 b0 = *reinterpret_cast<const sycl::float4 *>(pb);
                                       d0 += kd::dot4(q0, a0);
                                       d1 += kd::dot4(q0, b0);
                                   }
                                   {
                                       const sycl::float4 a1 = *reinterpret_cast<const sycl::float4 *>(pa + 32);
                                       const sycl::float4 b1 = *reinterpret_cast<const sycl::float4 *>(pb + 32);
                                       d0 += kd::dot4(q1, a1);
                                       d1 += kd::dot4(q1, b1);
                                   }
                                   {
                                       const sycl::float4 a2 = *reinterpret_cast<const sycl::float4 *>(pa + 64);
                                       const sycl::float4 b2 = *reinterpret_cast<const sycl::float4 *>(pb + 64);
                                       d0 += kd::dot4(q2, a2);
                                       d1 += kd::dot4(q2, b2);
                                   }
                                   {
                                       const sycl::float4 a3 = *reinterpret_cast<const sycl::float4 *>(pa + 96);
                                       const sycl::float4 b3 = *reinterpret_cast<const sycl::float4 *>(pb + 96);
                                       d0 += kd::dot4(q3, a3);
                                       d1 += kd::dot4(q3, b3);
                                   }
                                   d0 += sycl::permute_group_by_xor(sg, d0, 4);
                                   d1 += sycl::permute_group_by_xor(sg, d1, 4);
                                   d0 += sycl::permute_group_by_xor(sg, d0, 2);
                                   d1 += sycl::permute_group_by_xor(sg, d1, 2);
                                   d0 += sycl::permute_group_by_xor(sg, d0, 1);
                                   d1 += sycl::permute_group_by_xor(sg, d1, 1);
                                   float v0 = (sub == 0 && d0 > 0.f) ? d0 : 0.f;
                                   float v1 = (sub == 0 && d1 > 0.f) ? d1 : 0.f;
                                   v0 += sycl::permute_group_by_xor(sg, v0, 8);
                                   v1 += sycl::permute_group_by_xor(sg, v1, 8);
                                   v0 += sycl::permute_group_by_xor(sg, v0, 16);
                                   v1 += sycl::permute_group_by_xor(sg, v1, 16);
                                   if (lane == 0) {
                                       scores[(size_t)row * n_pool + p0 + p] = v0 * inv;
                                       scores[(size_t)row * n_pool + p0 + p + 1] = v1 * inv;
                                   }
                               }
                               for (; p < np; p++) {
                                   const float * pp = &ps[(size_t)p * 128 + sub * 4];
                                   const sycl::float4 k0 = *reinterpret_cast<const sycl::float4 *>(pp);
                                   const sycl::float4 k1 = *reinterpret_cast<const sycl::float4 *>(pp + 32);
                                   const sycl::float4 k2 = *reinterpret_cast<const sycl::float4 *>(pp + 64);
                                   const sycl::float4 k3 = *reinterpret_cast<const sycl::float4 *>(pp + 96);
                                   float d = kd::dot4(q0, k0) + kd::dot4(q1, k1) + kd::dot4(q2, k2)
                                             + kd::dot4(q3, k3);
                                   d += sycl::permute_group_by_xor(sg, d, 4);
                                   d += sycl::permute_group_by_xor(sg, d, 2);
                                   d += sycl::permute_group_by_xor(sg, d, 1);
                                   float v = (sub == 0 && d > 0.f) ? d : 0.f;
                                   v += sycl::permute_group_by_xor(sg, v, 8);
                                   v += sycl::permute_group_by_xor(sg, v, 16);
                                   if (lane == 0) {
                                       scores[(size_t)row * n_pool + p0 + p] = v * inv;
                                   }
                               }
                           });
        });
}

void qsa_score_rows_launch(queue & q, const float * qact, const sycl::half * pool, int n_pool, int id, int inh, float inv,
                           float * scores, int n_tok, int dense_prefix) {
    if (n_pool <= 0 || id <= 0 || inh <= 0 || n_tok <= 0) {
        return;
    }
    // Rows whose pool count is within the QSA budget are dense-equivalent:
    // qsa_topk_rows_launch selects every key without reading their scores, so
    // skip scoring the prefix entirely (advance both row-indexed buffers).
    if (dense_prefix > 0) {
        if (dense_prefix >= n_tok) {
            return;
        }
        const size_t qrow = (size_t)inh * (size_t)id;
        qact += (size_t)dense_prefix * qrow;
        scores += (size_t)dense_prefix * (size_t)n_pool;
        n_tok -= dense_prefix;
    }
    // PF_QSA_SCORE_TILE (default off), qwen4exp geometry (id 128, inh 4): the
    // per-(row, 8-pool) kernel staged the query row once per 8 pools and re-
    // read every pool row once per query row (q traffic ~0.5 GB and pool
    // traffic ~0.5 GB per layer for a 992-token chunk).  This tiled form
    // stages R=4 query rows (8 KB) and P pools (up to 8 KB) in SLM per
    // work-group and runs the R*P (pool, row) tasks across its 8 warps; the
    // per-head dot keeps the classic lane=k, k+32, k+64, k+96 accumulation
    // order and reduce_over_group call.
    if (id == 128 && inh == 4 && si::env::i32("PF_QSA_SCORE_TILE", 2) == 1) {
        constexpr int R = 4;
        constexpr int WG = 256;
        const int nr_tiles = (n_tok + R - 1) / R;
        int P = 32;
        while (P > 8 && (long long)nr_tiles * ((n_pool + P - 1) / P) < 1024) {
            P >>= 1;
        }
        const int np_tiles = (n_pool + P - 1) / P;
        q.submit([&](handler & h) {
            local_accessor<float, 1> qs((size_t)R * 512, h);
            local_accessor<sycl::half, 1> ps((size_t)P * 128, h);
            h.parallel_for(nd_range<1>((size_t)nr_tiles * (size_t)np_tiles * WG, WG),
                           [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                               const int gid = (int)it.get_group(0);
                               const int rt = gid / np_tiles;
                               const int pt = gid % np_tiles;
                               const int tid = (int)it.get_local_id(0);
                               const int warp = tid / 32;
                               const int lane = tid % 32;
                               const auto sg = it.get_sub_group();
                               const int t0 = rt * R;
                               const int p0 = pt * P;
                               for (int i = tid; i < R * 512; i += WG) {
                                   const int rr = i / 512;
                                   const int kk = i % 512;
                                   const int row = t0 + rr;
                                   qs[(size_t)i] = row < n_tok ? qact[(size_t)row * 512 + kk] : 0.f;
                               }
                               for (int i = tid; i < P * 128; i += WG) {
                                   const int pp = i / 128;
                                   const int kk = i % 128;
                                   const int pi = p0 + pp;
                                   ps[(size_t)i] = pi < n_pool ? pool[(size_t)pi * 128 + kk] : sycl::half(0.f);
                               }
                               sycl::group_barrier(it.get_group());
                               const int nr = sycl::min(R, n_tok - t0);
                               const int np = sycl::min(P, n_pool - p0);
                               for (int task = warp; task < nr * np; task += WG / 32) {
                                   const int pl_i = task / nr;
                                   const int rl = task % nr;
                                   const sycl::half * pl = &ps[(size_t)pl_i * 128];
                                   const float v0 = (float)pl[lane];
                                   const float v1 = (float)pl[lane + 32];
                                   const float v2 = (float)pl[lane + 64];
                                   const float v3 = (float)pl[lane + 96];
                                   const float * qr = &qs[(size_t)rl * 512];
                                   float s = 0.f;
                                   for (int h = 0; h < 4; h++) {
                                       const float * qh = qr + h * 128;
                                       float d = 0.f;
                                       d += qh[lane] * v0;
                                       d += qh[lane + 32] * v1;
                                       d += qh[lane + 64] * v2;
                                       d += qh[lane + 96] * v3;
                                       d = sycl::reduce_over_group(sg, d, sycl::plus<float>());
                                       s += d > 0.f ? d : 0.f;
                                   }
                                   if (lane == 0) {
                                       scores[(size_t)(t0 + rl) * n_pool + (p0 + pl_i)] = s * inv;
                                   }
                               }
                           });
        });
        return;
    }
    // PF_QSA_SCORE_TILE=2 (default), qwen4exp geometry: R=8 rows x P pools
    // per work-group (f32 pool tile in SLM converted once per WG).  A warp owns
    // one row with its 4-head query row held in registers, 8 lanes per head
    // (16 contiguous dims per lane, 5-shuffle head/total reduction) and 2 pools
    // per iteration so the two dependency chains interleave.  P=64 uses 32 KiB
    // SLM; P=32 (PF_QSA_SCORE_P=32) halves the SLM per WG for more resident
    // work-groups and halves the pool reuse per WG.  PF_QSA_SCORE_TILE=0
    // restores the scalar baseline, 1 the earlier half-pool R=4/P=32 tile.
    if (id == 128 && inh == 4 && si::env::i32("PF_QSA_SCORE_TILE", 2) == 2) {
        const int sp =
                si::dev::profile_int(q, "PF_QSA_SCORE_P", si::dev::for_queue(q).attn.qsa_score_p);
        if (sp == 32) {
            qsa_score_tile_impl<8, 32>(q, qact, pool, n_pool, inv, scores, n_tok);
        } else if (sp == 16) {
            qsa_score_tile_impl<8, 16>(q, qact, pool, n_pool, inv, scores, n_tok);
        } else {
            qsa_score_tile_impl<8, 64>(q, qact, pool, n_pool, inv, scores, n_tok);
        }
        return;
    }
    constexpr int WG = 256;
    constexpr int NPS = WG / 32; // 8 pools per work-group
    const int blocks = (n_pool + NPS - 1) / NPS;
    const int qn = inh * id;
    q.submit([&](handler & h) {
        local_accessor<float, 1> qs((size_t)qn, h);
        h.parallel_for(nd_range<1>((size_t)n_tok * (size_t)blocks * WG, WG), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int wid = (int)it.get_group(0);
            const int row = wid / blocks;
            const int pb = wid % blocks;
            const auto sg = it.get_sub_group();
            const int lane = (int)sg.get_local_id();
            const int sgi = (int)it.get_local_id(0) / 32;
            const float * qr = qact + (size_t)row * qn;
            for (int i = (int)it.get_local_id(0); i < qn; i += WG) {
                qs[i] = qr[i];
            }
            sycl::group_barrier(it.get_group());
            const int p = pb * NPS + sgi;
            if (p >= n_pool) {
                return;
            }
            const sycl::half * pl = pool + (size_t)p * id;
            float s = 0.f;
            for (int h = 0; h < inh; h++) {
                float d = 0.f;
                for (int k = lane; k < id; k += 32) {
                    d += qs[(size_t)h * id + k] * (float)pl[k];
                }
                d = reduce_over_group(sg, d, sycl::plus<float>());
                s += d > 0.f ? d : 0.f;
            }
            if (lane == 0) {
                scores[(size_t)row * n_pool + (size_t)p] = s * inv;
            }
        });
    });
}

// Per-row selector: the same radix select / canonical expansion as
// qsa_topk_launch, but each work-group owns one row.  Row r is at position
// pos0+r, so n_vis/n_pool_vis/n_top are derived, not passed.  A row whose pool
// count is within the budget is dense-equivalent and selects every key.
void qsa_topk_rows_launch(queue & q, const float * scores, int n_pool, int n_top_max, int kp, int pos0, int row_stride,
                          int32_t * pools, int32_t * counts, int32_t * sel, int n_tok, int expand_tokens) {
    if (n_tok <= 0 || n_pool <= 0 || n_top_max <= 0 || kp <= 1) {
        return;
    }
    // PF_QSA_TOPK_ROWS_FAST (default 1, byte-identical): per-warp 256-bin histograms (the
    // single 256-bin histogram serialised every lane on the same local atomic
    // when many scores fall in one exponent bucket) and the early exit when a
    // bucket's cumulative count equals the remaining rank (cutoff low bits stay
    // zero, so `key >= cutoff` still yields exactly n_top pools).  Same cutoff,
    // same selected set and same sel expansion as the single-histogram form.
    const bool fast = si::env::i32("PF_QSA_TOPK_ROWS_FAST", 1) != 0;
    constexpr int WG = 256;
    q.submit([&](handler & h) {
        const int nwarp = fast ? (WG / 32) : 1;
        local_accessor<uint32_t, 1> hist((size_t)nwarp * 256, h);
        local_accessor<uint64_t, 1> lprefix(1, h);
        local_accessor<int, 1> lrem(1, h);
        local_accessor<int, 1> lpos(1, h);
        local_accessor<int, 1> ldone(1, h);
        h.parallel_for(nd_range<2>(range<2>((size_t)n_tok, WG), range<2>(1, WG)), [=](nd_item<2> it) {
            const int r = (int)it.get_global_id(0);
            const int lane = (int)it.get_local_id(1);
            const int warp = lane / 32;
            const int n_vis = pos0 + r + 1;
            const int n_pool_vis = n_vis / kp;
            const int n_top = std::min(n_pool_vis, n_top_max);
            const float * sc = scores + (size_t)r * n_pool;
            int32_t * selr = sel + (size_t)r * row_stride;
            int32_t * poolr = pools + (size_t)r * 512;
            if (n_pool_vis <= n_top_max) {
                const int nsel = expand_tokens ? n_vis : n_pool_vis;
                for (int j = lane; j < nsel; j += WG) {
                    selr[j] = j;
                }
                if (lane == 0) {
                    counts[r] = nsel;
                }
                return;
            }
            if (lane == 0) {
                lprefix[0] = 0;
                lrem[0] = n_top;
                lpos[0] = 0;
                ldone[0] = 0;
            }
            sycl::group_barrier(it.get_group());
            for (int shift = 56; shift >= 0; shift -= 8) {
                for (int i = lane; i < nwarp * 256; i += WG) {
                    hist[i] = 0;
                }
                sycl::group_barrier(it.get_group());
                const uint64_t mask = shift == 56 ? 0ULL : (~0ULL << (shift + 8));
                const uint64_t pref = lprefix[0];
                const int hoff = fast ? warp * 256 : 0;
                for (int c = lane; c < n_pool_vis; c += WG) {
                    const uint64_t key = qsa_rank_key(sc[c], c);
                    if ((key & mask) != pref) {
                        continue;
                    }
                    const uint32_t b = (uint32_t)((key >> shift) & 0xff);
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space>
                        a(hist[(size_t)hoff + b]);
                    a.fetch_add(1);
                }
                sycl::group_barrier(it.get_group());
                if (fast) {
                    for (int b = lane; b < 256; b += WG) {
                        uint32_t tot = 0;
                        for (int w = 0; w < nwarp; w++) {
                            tot += hist[(size_t)w * 256 + b];
                        }
                        hist[b] = tot;
                    }
                    sycl::group_barrier(it.get_group());
                }
                if (lane == 0) {
                    const int rem = lrem[0];
                    int acc = 0, b = -1;
                    for (int xb = 255; xb >= 0; --xb) {
                        acc += (int)hist[xb];
                        if (acc >= rem) {
                            b = xb;
                            break;
                        }
                    }
                    if (b >= 0) {
                        const int hb = (int)hist[b];
                        lprefix[0] |= (uint64_t)(uint32_t)b << shift;
                        lrem[0] = rem - (acc - hb);
                        if (acc == rem) {
                            ldone[0] = 1;
                        }
                    }
                }
                sycl::group_barrier(it.get_group());
                if (fast && ldone[0] != 0) {
                    break;
                }
            }
            const uint64_t cutoff = lprefix[0];
            for (int c = lane; c < n_pool_vis; c += WG) {
                const uint64_t key = qsa_rank_key(sc[c], c);
                if (key < cutoff) {
                    continue;
                }
                sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>
                    a(lpos[0]);
                const int slot = a.fetch_add(1);
                if (slot < n_top) {
                    poolr[slot] = (int32_t)c;
                }
            }
            if (lane == 0) {
                counts[r] = expand_tokens ? (n_top * kp + (n_vis - n_pool_vis * kp)) : n_top;
            }
        });
    });
    // Sort each row's <=512 selected pools by index, then expand into `sel`
    // (complete pools ascending, then the incomplete tail).
    q.submit([&](handler & h) {
        local_accessor<int32_t, 1> sk(512, h);
        h.parallel_for(nd_range<2>(range<2>((size_t)n_tok, 512), range<2>(1, 512)), [=](nd_item<2> it) {
            const int r = (int)it.get_global_id(0);
            const int i = (int)it.get_local_id(1);
            const int n_vis = pos0 + r + 1;
            const int n_pool_vis = n_vis / kp;
            const int n_top = std::min(n_pool_vis, n_top_max);
            if (n_pool_vis <= n_top_max) {
                return; // dense rows were written by the previous kernel
            }
            const int32_t * poolr = pools + (size_t)r * 512;
            int32_t * selr = sel + (size_t)r * row_stride;
            sk[i] = i < n_top ? poolr[i] : INT_MAX;
            sycl::group_barrier(it.get_group());
            for (int k = 2; k <= 512; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    const int partner = i ^ j;
                    if (partner > i) {
                        const bool asc = ((i & k) == 0);
                        const int32_t a = sk[i], b = sk[partner];
                        if (asc ? (a > b) : (a < b)) {
                            sk[i] = b;
                            sk[partner] = a;
                        }
                    }
                    sycl::group_barrier(it.get_group());
                }
            }
            if (!expand_tokens) {
                if (i < n_top) {
                    selr[i] = sk[i];
                }
                return;
            }
            const int nsel = n_top * kp + (n_vis - n_pool_vis * kp);
            for (int j = i; j < nsel; j += 512) {
                selr[j] = j < n_top * kp ? sk[j / kp] * kp + (j % kp) : n_pool_vis * kp + (j - n_top * kp);
            }
        });
    });
}

void qsa_gather_launch(queue & q, const void * kpool, const void * vpool, const int32_t * tables,
                       const int32_t * sel, int nsel, int n_kv, int head_dim, int block_size, void * ck, void * cv,
                       const void * kscales, const void * vscales, void * cks, void * cvs, int krow_bytes,
                       int vrow_bytes, int nq, const qsa_dyn_info * dyn, step_info * info) {
    if (nsel <= 0 || n_kv <= 0 || head_dim <= 0 || block_size <= 0) {
        return;
    }
    const int krb = krow_bytes > 0 ? krow_bytes : head_dim * 2;
    const int vrb = vrow_bytes > 0 ? vrow_bytes : head_dim * 2;
    const char * K = (const char *)kpool;
    const char * V = (const char *)vpool;
    char * CK = (char *)ck;
    char * CV = (char *)cv;
    const sycl::half * KS = (const sycl::half *)kscales;
    const sycl::half * VS = (const sycl::half *)vscales;
    sycl::half * CKS = (sycl::half *)cks;
    sycl::half * CVS = (sycl::half *)cvs;
    const bool ksc = kscales != nullptr && cks != nullptr && nq > 0;
    const bool vsc = vscales != nullptr && cvs != nullptr && nq > 0;
    q.parallel_for(range<1>((size_t)nsel * (size_t)n_kv), [=](id<1> i) {
        const int j = (int)(i / (size_t)n_kv);
        if (i == 0 && info != nullptr) {
            // Fuse the scratch step_info write here instead of a separate
            // single-task launch per attention layer; the attention kernel is
            // ordered after this gather on the same queue.
            const int ns = dyn != nullptr ? dyn->n_sel : nsel;
            info->n_rows = 1;
            info->tpb = 1;
            info->n_real = 1;
            info->n_real_row[0] = 1;
            info->active[0] = 1;
            info->pos[0] = ns - 1;
            info->slot[0] = 0;
        }
        if (dyn != nullptr && j >= dyn->n_sel) {
            return;
        }
        const int kvh = (int)(i % (size_t)n_kv);
        const int sp = sel[j];
        const int sb = tables[sp / block_size];
        const int so = sp % block_size;
        const int db = j / block_size;
        const int dd = j % block_size;
        const size_t unit_src = (size_t)sb * n_kv + kvh;
        const size_t unit_dst = (size_t)db * n_kv + kvh;
        const char * sk = K + (unit_src * block_size + so) * (size_t)krb;
        const char * sv = V + (unit_src * block_size + so) * (size_t)vrb;
        char * dk = CK + (unit_dst * block_size + dd) * (size_t)krb;
        char * dv = CV + (unit_dst * block_size + dd) * (size_t)vrb;
        int d = 0;
        for (; d + 16 <= krb; d += 16) {
            *reinterpret_cast<sycl::vec<sycl::half, 8> *>(dk + d) =
                *reinterpret_cast<const sycl::vec<sycl::half, 8> *>(sk + d);
        }
        for (; d < krb; d++) {
            dk[d] = sk[d];
        }
        d = 0;
        for (; d + 16 <= vrb; d += 16) {
            *reinterpret_cast<sycl::vec<sycl::half, 8> *>(dv + d) =
                *reinterpret_cast<const sycl::vec<sycl::half, 8> *>(sv + d);
        }
        for (; d < vrb; d++) {
            dv[d] = sv[d];
        }
        if (ksc) {
            const sycl::half * s = KS + (unit_src * block_size + so) * (size_t)nq;
            sycl::half * t = CKS + (unit_dst * block_size + dd) * (size_t)nq;
            for (int x = 0; x < nq; x++) {
                t[x] = s[x];
            }
        }
        if (vsc) {
            const sycl::half * s = VS + (unit_src * block_size + so) * (size_t)nq;
            sycl::half * t = CVS + (unit_dst * block_size + dd) * (size_t)nq;
            for (int x = 0; x < nq; x++) {
                t[x] = s[x];
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Pooled QSA K/V store.  The QSA attention only ever reads the selected
// `idx_top_k/kp` pools, so the main K/V of a QSA layer is stored once per pool
// of `kp` tokens instead of once per token.  This kernel runs after
// qk_norm_rope (which produced the post-norm, post-RoPE K/V in `kbuf`/`vbuf`)
// and writes the *mean* of each completed pool into the pooled pool, laid out
// exactly like the paged pool ([block][kv head][kBlockSize pool][head_dim] +
// the same per-32 scale plane) so the ordinary gather/attention kernels read
// it unchanged with an identity block table.  A small f32 `ring` carries the
// incomplete pools across calls.
//
// `rk`/`rv` are [kp][nkv*head_dim] f32.  Pools are complete at every `kp`-th
// token, so a prefill chunk (many tokens, possibly spanning a pool) averages
// the chunk's rows directly; a decode token (n_tok == 1) writes its ring cell
// and, on a pool boundary, averages the ring.  The position arithmetic is the
// same `pool = pos/kp` the selector uses.
namespace {

// Device-side store of one pooled row (`vals[i]` is the lane's value of the
// 32-wide dim block `lane+32*i`).  Mirrors qk_norm_rope's store: f32/bf16/f16
// cast, i8/i4 use one fp16 scale per 32 dims and the same nibble packing.
template <typename VT>
inline void qsa_pool_store_row(VT * dst, sycl::half * sc, const float * vals, int kvh, int pool, int nkv,
                               int head_dim, const sycl::sub_group & sgg, int lane) {
    constexpr bool I8 = std::is_same_v<VT, int8_t>;
    constexpr bool I4 = std::is_same_v<VT, uint8_t>;
    const int nq = head_dim / 32;
    const int blk = pool / kBlockSize;
    const int so = pool % kBlockSize;
    const size_t unit = (size_t)blk * (size_t)nkv + (size_t)kvh;
    VT * row = dst + (unit * kBlockSize + so) * (size_t)(I4 ? head_dim / 2 : head_dim);
    sycl::half * scp = sc ? sc + (unit * kBlockSize + so) * (size_t)nq : nullptr;
    for (int i = 0; i < nq; i++) {
        const float v = vals[i];
        if constexpr (I8) {
            const float m = si::kd::sg_max(sycl::fabs(v), sgg);
            const float sf = m > 0.f ? m / 127.f : 1.f;
            row[lane + 32 * i] = (int8_t)si::kd::i8_quant(v, sf);
            if (lane == 0) {
                scp[i] = (sycl::half)sf;
            }
        } else if constexpr (I4) {
            const float m = si::kd::sg_max(sycl::fabs(v), sgg);
            const float sf = m > 0.f ? m / 7.f : 1.f;
            const uint32_t nib = (uint32_t)((uint8_t)si::kd::i4_quant(v, sf) & 0xF);
            const uint32_t nb = sycl::permute_group_by_xor(sgg, nib, 1);
            if ((lane & 1) == 0) {
                row[(i * 32 + lane) / 2] = (uint8_t)(nib | (nb << 4));
            }
            if (lane == 0) {
                scp[i] = (sycl::half)sf;
            }
        } else {
            row[lane + 32 * i] = (VT)v;
        }
    }
}

} // namespace

} // namespace si
