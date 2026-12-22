// f16 XMX/DPAS attention prototype for qwen4exp 35B on Arc A770.
//
// QK^T and PV run through the OpenCL f16 DPAS builtin
// (intel_sub_group_f16_f16_matrix_mad_k16, f32 accumulate) embedded as a
// Level-Zero zebin (same loader pattern as moe_dpas_ocl.cpp); there is no
// oneDNN JIT primitive creation at runtime.  Q and P are packed into the DPAS
// A layout [K/2][Mp][half2], K rows are gathered from the f16 paged KV as
// [N][256], V is gathered transposed as [256][K].  Softmax/accumulation are
// f32; P is f16 for the PV DPAS input.  Dense causal attention and the QSA
// sparse prefill (dense masked GEMM over all key positions, per-row selected
// bitset) share the same pipeline.  Fallback: caller uses the classic/direct
// kernels when the env is off or the geometry/device is unsupported.
#include "kernels.h"
#include "kernel_utils.h"
#include "device/device_profile.h"
#include "log.h"
#include "common/env.h"

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/ext/oneapi/experimental/raw_kernel_arg.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <vector>
#include <chrono>

#include "attn_dpas_f16_zebin.h"

#ifdef SI_HAVE_DPAS_OCL
#include <level_zero/ze_api.h>
#endif

namespace si {
using namespace sycl;
using namespace si::kd;

namespace {

constexpr int kF16HD = 256;
constexpr int kMT = 4;
constexpr int kNT = 2;
constexpr int kTileM = kMT * 8;
constexpr int kTileN = kNT * 8;
constexpr int kWg = 64; // 8 subgroups of 8 lanes

static inline int roundup(int v, int a) { return ((v + a - 1) / a) * a; }

static inline uint32_t pack_h2(float a, float b) {
    const uint16_t ua = sycl::bit_cast<uint16_t>(sycl::half(a));
    const uint16_t ub = sycl::bit_cast<uint16_t>(sycl::half(b));
    return (uint32_t)ua | ((uint32_t)ub << 16);
}

struct slot {
    bool tried = false;
    bool ok = false;
    int wg = 64;
#ifdef SI_HAVE_DPAS_OCL
    ze_module_handle_t mod = nullptr;
    ze_kernel_handle_t zk = nullptr;
    std::unique_ptr<sycl::kernel> sk;
#endif
};

struct bufs {
    int32_t *ap_q = nullptr;
    int32_t *ap_p = nullptr;
    sycl::half *kmat = nullptr;
    sycl::half *vt = nullptr;
    float *qk = nullptr;
    sycl::half *p16 = nullptr;
    float *acc = nullptr;
    float *m = nullptr;
    float *l = nullptr;
    int32_t *orow = nullptr;
    int32_t *oh = nullptr;
    int32_t *olim = nullptr;
    uint32_t *mask = nullptr;
    int cap_m = 0;
    int cap_blk = 0;
    int cap_mask_words = 0;
    int cap_mask_rows = 0;
};

struct state {
    slot k;
    bufs b;
    bool failed = false;
};

std::map<const sycl::queue *, std::unique_ptr<state>> &reg() {
    static std::map<const sycl::queue *, std::unique_ptr<state>> r;
    return r;
}
std::mutex &reg_mu() {
    static std::mutex m;
    return m;
}

bool load_kernel(sycl::queue &q, slot &s) {
#ifdef SI_HAVE_DPAS_OCL
    if (s.tried) {
        return s.ok;
    }
    s.tried = true;
    if (attn_dpas_f16_zebin::kZebinSize == 0) {
        return false;
    }
    try {
        ze_context_handle_t zctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
        ze_device_handle_t zdev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_device());
        ze_module_desc_t md{};
        md.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
        md.format = ZE_MODULE_FORMAT_NATIVE;
        md.inputSize = attn_dpas_f16_zebin::kZebinSize;
        md.pInputModule = attn_dpas_f16_zebin::kZebin;
        if (zeModuleCreate(zctx, zdev, &md, &s.mod, nullptr) != ZE_RESULT_SUCCESS) {
            return false;
        }
        ze_kernel_desc_t kd{};
        kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
        kd.pKernelName = "gemm_f16_dpas";
        if (zeKernelCreate(s.mod, &kd, &s.zk) != ZE_RESULT_SUCCESS) {
            zeModuleDestroy(s.mod);
            s.mod = nullptr;
            return false;
        }
        const int wg_env = si::env::i32("PF_XMX_F16_WG", kWg);
        s.wg = std::max(8, std::min(1024, (wg_env / 8) * 8));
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
#else
    (void)q;
    (void)s;
    return false;
#endif
}

state *get_state(sycl::queue &q) {
    std::lock_guard<std::mutex> lk(reg_mu());
    auto it = reg().find(&q);
    if (it != reg().end()) {
        return it->second->failed ? nullptr : it->second.get();
    }
    auto st = std::make_unique<state>();
    if (std::strcmp(si::dev::for_queue(q).key, "arc_a770") != 0
        || q.get_device().get_backend() != sycl::backend::ext_oneapi_level_zero || !load_kernel(q, st->k)) {
        st->failed = true;
        auto *raw = st.get();
        reg().emplace(&q, std::move(st));
        return raw->failed ? nullptr : raw;
    }
    auto *raw = st.get();
    reg().emplace(&q, std::move(st));
    return raw;
}

void free_bufs(queue &q, bufs &b) {
    q.wait();
    auto fr = [&](auto *p) {
        if (p) {
            sycl::free(p, q);
        }
    };
    fr(b.ap_q); fr(b.ap_p); fr(b.kmat); fr(b.vt); fr(b.qk); fr(b.p16); fr(b.acc);
    fr(b.m); fr(b.l); fr(b.orow); fr(b.oh); fr(b.olim); fr(b.mask);
    b = bufs{};
}

bool ensure_bufs(queue &q, bufs &b, int m_cap, int blk_cap, int mask_rows, int mask_words) {
    if (m_cap <= b.cap_m && blk_cap <= b.cap_blk && mask_rows <= b.cap_mask_rows && mask_words <= b.cap_mask_words) {
        return true;
    }
    const int mc = std::max(m_cap, b.cap_m);
    const int bc = std::max(blk_cap, b.cap_blk);
    const int mr = std::max(mask_rows, b.cap_mask_rows);
    const int mw = std::max(mask_words, b.cap_mask_words);
    free_bufs(q, b);
    b.ap_q = sycl::malloc_device<int32_t>((size_t)(kF16HD / 2) * mc, q);
    b.ap_p = sycl::malloc_device<int32_t>((size_t)(bc / 2) * mc, q);
    b.kmat = sycl::malloc_device<sycl::half>((size_t)bc * kF16HD, q);
    b.vt = sycl::malloc_device<sycl::half>((size_t)kF16HD * bc, q);
    b.qk = sycl::malloc_device<float>((size_t)mc * bc, q);
    b.p16 = sycl::malloc_device<sycl::half>((size_t)mc * bc, q);
    b.acc = sycl::malloc_device<float>((size_t)mc * kF16HD, q);
    b.m = sycl::malloc_device<float>(mc, q);
    b.l = sycl::malloc_device<float>(mc, q);
    b.orow = sycl::malloc_device<int32_t>(mc, q);
    b.oh = sycl::malloc_device<int32_t>(mc, q);
    b.olim = sycl::malloc_device<int32_t>(mc, q);
    b.mask = sycl::malloc_device<uint32_t>((size_t)mr * mw, q);
    if (!b.ap_q || !b.ap_p || !b.kmat || !b.vt || !b.qk || !b.p16 || !b.acc || !b.m || !b.l
        || !b.orow || !b.oh || !b.olim || (!b.mask && mr > 0 && mw > 0)) {
        free_bufs(q, b);
        return false;
    }
    b.cap_m = mc;
    b.cap_blk = bc;
    b.cap_mask_rows = mr;
    b.cap_mask_words = mw;
    return true;
}

#ifdef SI_HAVE_DPAS_OCL
void submit_gemm(queue &q, slot &s, const int32_t *ap, const sycl::half *bmat, float *c, int M, int N, int K, int Mp,
                 const int32_t *olim, int k0, int qkflag, int addc) {
    const int ntM = (M + kTileM - 1) / kTileM;
    const int ntN = (N + kTileN - 1) / kTileN;
    const int tiles = ntM * ntN;
    const int nsub = s.wg / 8;
    const int nwg = (tiles + nsub - 1) / nsub;
    if (tiles <= 0) {
        return;
    }
    void *pa = (void *)ap, *pb = (void *)bmat, *pc = (void *)c;
    void *po = (void *)olim;
    int iM = M, iN = N, iK = K, iMp = Mp, ik0 = k0, iqk = qkflag, iadd = addc;
    const sycl::kernel &sk = *s.sk;
    q.submit([&](sycl::handler &h) {
        int idx = 0;
        auto reg = [&](const void *p, size_t sz) {
            h.set_arg(idx++, sycl::ext::oneapi::experimental::raw_kernel_arg(p, sz));
        };
        reg(&pa, sizeof(pa));
        reg(&pb, sizeof(pb));
        reg(&pc, sizeof(pc));
        reg(&iM, sizeof(iM));
        reg(&iN, sizeof(iN));
        reg(&iK, sizeof(iK));
        reg(&iMp, sizeof(iMp));
        reg(&po, sizeof(po));
        reg(&ik0, sizeof(ik0));
        reg(&iqk, sizeof(iqk));
        reg(&iadd, sizeof(iadd));
        h.parallel_for(sycl::nd_range<1>((size_t)nwg * (size_t)s.wg, (size_t)s.wg), sk);
    });
}

#endif

void meta_dense(queue &q, const step_info *info, int n_rows, int kvh, int hpg, int M, int32_t *orow, int32_t *oh,
                int32_t *olim, float *m, float *l) {
    q.parallel_for(sycl::range<1>((size_t)M), [=](sycl::id<1> id) {
        int idx = (int)id[0];
        int rr = -1, tt = 0, jj = 0;
        for (int r = 0; r < n_rows; r++) {
            if (!info->active[r]) continue;
            const int cnt = row_nr(info, r) * hpg;
            if (idx < cnt) {
                tt = idx / hpg;
                jj = idx % hpg;
                rr = r;
                break;
            }
            idx -= cnt;
        }
        if (rr < 0) {
            orow[id[0]] = 0;
            oh[id[0]] = 0;
            olim[id[0]] = 0;
        } else {
            orow[id[0]] = rr * info->tpb + tt;
            oh[id[0]] = kvh * hpg + jj;
            olim[id[0]] = info->pos[rr] + tt + 1;
        }
        m[id[0]] = -INFINITY;
        l[id[0]] = 0.f;
    });
}

void meta_sparse(queue &q, int M, int kvh, int hpg, int maxnkv, const int32_t *sel, const int32_t *counts,
                 int row_stride, int32_t *orow, int32_t *oh, int32_t *olim, float *m, float *l) {
    q.parallel_for(sycl::range<1>((size_t)M), [=](sycl::id<1> id) {
        const int idx = (int)id[0];
        const int row = idx / hpg;
        const int j = idx % hpg;
        int lim = maxnkv;
        if (sel && counts) {
            const int cnt = counts[row];
            if (cnt > 0) {
                lim = sycl::min(maxnkv, sel[(size_t)row * row_stride + cnt - 1] + 1);
            } else {
                lim = 0;
            }
        }
        orow[idx] = row;
        oh[idx] = kvh * hpg + j;
        olim[idx] = lim;
        m[idx] = -INFINITY;
        l[idx] = 0.f;
    });
}

// Convert qbuf f32 [row][head][q|gate] rows into packed DPAS A [128][Mp] half2.
void pack_q(queue &q, const float *qbuf, const int32_t *orow, const int32_t *oh, int M, int Mp, int qstride,
            int32_t *ap) {
    const int row_tiles = (Mp + 31) / 32;
    const int k2_tiles = (kF16HD / 2) / 32; // 4
    const size_t nwg = (size_t)row_tiles * k2_tiles;
    q.submit([&](sycl::handler &h) {
        local_accessor<uint32_t, 1> tile(32 * 33, h);
        h.parallel_for(nd_range<1>(nwg * 256, 256), [=](nd_item<1> it) {
            const int gid = (int)it.get_group(0);
            const int kt = gid % k2_tiles;
            const int rt = gid / k2_tiles;
            const int r0 = rt * 32;
            const int k0 = kt * 32;
            const int tid = (int)it.get_local_id(0);
            const int warp = tid / 32;
            const int lane = tid % 32;
            for (int ii = 0; ii < 4; ii++) {
                const int rl = warp * 4 + ii;
                const int row = r0 + rl;
                uint32_t v = 0;
                if (row < M) {
                    const float *qr = qbuf + (size_t)orow[row] * qstride + (size_t)oh[row] * 2 * kF16HD;
                    const int k = 2 * (k0 + lane);
                    v = pack_h2(qr[k], qr[k + 1]);
                }
                tile[rl * 33 + lane] = v;
            }
            it.barrier(sycl::access::fence_space::local_space);
            for (int ii = 0; ii < 4; ii++) {
                const int kl = warp + ii * 8;
                const int row = r0 + lane;
                if (row < Mp) {
                    ap[(size_t)(k0 + kl) * Mp + row] = tile[lane * 33 + kl];
                }
            }
        });
    });
}

// Pack row-major f16 [M][K] into DPAS A layout [K/2][Mp] half2.
void pack_p(queue &q, const sycl::half *src, int M, int K, int Mp, int32_t *ap) {
    const int K2 = K / 2;
    const int row_tiles = (Mp + 31) / 32;
    const int k2_tiles = (K2 + 31) / 32;
    const size_t nwg = (size_t)row_tiles * k2_tiles;
    q.submit([&](sycl::handler &h) {
        local_accessor<uint32_t, 1> tile(32 * 33, h);
        h.parallel_for(nd_range<1>(nwg * 256, 256), [=](nd_item<1> it) {
            const int gid = (int)it.get_group(0);
            const int kt = gid % k2_tiles;
            const int rt = gid / k2_tiles;
            const int r0 = rt * 32;
            const int k0 = kt * 32;
            const int tid = (int)it.get_local_id(0);
            const int warp = tid / 32;
            const int lane = tid % 32;
            for (int ii = 0; ii < 4; ii++) {
                const int rl = warp * 4 + ii;
                const int row = r0 + rl;
                const int k2 = k0 + lane;
                uint32_t v = 0;
                if (row < M && k2 < K2) {
                    v = *reinterpret_cast<const uint32_t *>(src + (size_t)row * K + 2 * k2);
                }
                tile[rl * 33 + lane] = v;
            }
            it.barrier(sycl::access::fence_space::local_space);
            for (int ii = 0; ii < 4; ii++) {
                const int kl = warp + ii * 8;
                const int k2 = k0 + kl;
                const int row = r0 + lane;
                if (row < Mp && k2 < K2) {
                    ap[(size_t)k2 * Mp + row] = tile[lane * 33 + kl];
                }
            }
        });
    });
}

void gather_k(queue &q, const sycl::half *kp, int nkv, int kvh, int k0, int nk, int blk, const int32_t *table,
              sycl::half *kmat) {
    q.parallel_for(sycl::range<1>((size_t)blk * 64), [=](sycl::id<1> id) {
        const int idx = (int)id[0];
        const int key = idx / 64;
        const int d4 = (idx % 64) * 4;
        sycl::vec<sycl::half, 4> v((sycl::half)0.f, (sycl::half)0.f, (sycl::half)0.f, (sycl::half)0.f);
        if (key < nk) {
            const int kk = k0 + key;
            const int kb = table[kk / kBlockSize];
            const int ko = kk % kBlockSize;
            const sycl::half *p = kd::kv_row_data(kp, (size_t)kb * nkv + kvh, ko, kF16HD);
            v = *reinterpret_cast<const sycl::vec<sycl::half, 4> *>(p + d4);
        }
        *reinterpret_cast<sycl::vec<sycl::half, 4> *>(kmat + (size_t)key * kF16HD + d4) = v;
    });
}

void gather_v_t(queue &q, const sycl::half *vp, int nkv, int kvh, int k0, int nk, int blk, const int32_t *table,
                sycl::half *vt) {
    const int key_tiles = (blk + 31) / 32;
    const int dim_tiles = kF16HD / 32;
    const size_t nwg = (size_t)key_tiles * dim_tiles;
    q.submit([&](sycl::handler &h) {
        local_accessor<sycl::half, 1> tile(32 * 33, h);
        h.parallel_for(nd_range<1>(nwg * 256, 256), [=](nd_item<1> it) {
            const int bid = (int)it.get_group(0);
            const int dim_tile = bid % dim_tiles;
            const int key_tile = bid / dim_tiles;
            const int key0 = key_tile * 32;
            const int dim0 = dim_tile * 32;
            const int tid = (int)it.get_local_id(0);
            const int key_l = tid / 8;
            const int d4 = tid % 8;
            const int key = key0 + key_l;
            const int dim = dim0 + d4 * 4;
            sycl::half hv[4] = {(sycl::half)0.f, (sycl::half)0.f, (sycl::half)0.f, (sycl::half)0.f};
            if (key < blk && key < nk) {
                const int kk = k0 + key;
                const int kb = table[kk / kBlockSize];
                const int ko = kk % kBlockSize;
                const sycl::half *p = kd::kv_row_data(vp, (size_t)kb * nkv + kvh, ko, kF16HD);
                const sycl::vec<sycl::half, 4> v = *reinterpret_cast<const sycl::vec<sycl::half, 4> *>(p + dim);
                hv[0] = v[0]; hv[1] = v[1]; hv[2] = v[2]; hv[3] = v[3];
            }
            for (int i = 0; i < 4; i++) tile[key_l * 33 + d4 * 4 + i] = hv[i];
            it.barrier(sycl::access::fence_space::local_space);
            const int dl = tid / 8;
            const int kg = tid % 8;
            const int dim_w = dim0 + dl;
            const int key_w = key0 + kg * 4;
            if (key_w < blk) {
                sycl::vec<sycl::half, 4> outv;
                for (int i = 0; i < 4; i++) outv[i] = tile[(kg * 4 + i) * 33 + dl];
                *reinterpret_cast<sycl::vec<sycl::half, 4> *>(vt + (size_t)dim_w * blk + key_w) = outv;
            }
        });
    });
}

void softmax_block(queue &q, const float *qk, const int32_t *olim, int M, int blk, int nk, int k0, float scale,
                   sycl::half *p16, float *acc, float *m, float *l, const uint32_t *mask, int mask_words,
                   const int32_t *orow) {
    q.parallel_for(nd_range<1>((size_t)M * 32, 32), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int i = (int)it.get_group(0);
        const int lane = (int)it.get_local_id(0);
        const auto sg = it.get_sub_group();
        const int lim = sycl::max(0, sycl::min(nk, olim[i] - k0));
        const float *qrow = qk + (size_t)i * blk;
        sycl::half *prow = p16 + (size_t)i * blk;
        float lm = -INFINITY;
        const int vlim = lim - (lim % 4);
        if (mask == nullptr) {
            for (int k = lane * 4; k < vlim; k += 128) {
                const sycl::float4 f = *reinterpret_cast<const sycl::float4 *>(qrow + k);
                lm = sycl::fmax(lm, sycl::fmax(sycl::fmax(f.x(), f.y()), sycl::fmax(f.z(), f.w())) * scale);
            }
            if (lane < lim - vlim) {
                lm = sycl::fmax(lm, qrow[vlim + lane] * scale);
            }
        } else {
            const int row = orow[i];
            const uint32_t *mrow = mask + (size_t)row * mask_words;
            for (int k = lane; k < lim; k += 32) {
                const int pos = k0 + k;
                if ((mrow[pos >> 5] >> (pos & 31)) & 1u) {
                    lm = sycl::fmax(lm, qrow[k] * scale);
                }
            }
        }
        const float blo = sg_max(lm, sg);
        const float mo = m[i];
        const float mn = sycl::fmax(mo, blo);
        const float corr = mo == -INFINITY ? 0.f : sycl::native::exp(mo - mn);
        float s2 = 0.f;
        if (mask == nullptr) {
            for (int k = lane * 4; k < vlim; k += 128) {
                const sycl::float4 f = *reinterpret_cast<const sycl::float4 *>(qrow + k);
                const sycl::float4 e(sycl::native::exp(f.x() * scale - mn),
                                     sycl::native::exp(f.y() * scale - mn),
                                     sycl::native::exp(f.z() * scale - mn),
                                     sycl::native::exp(f.w() * scale - mn));
                const sycl::vec<sycl::half, 4> oh(sycl::half(e.x()), sycl::half(e.y()), sycl::half(e.z()),
                                                  sycl::half(e.w()));
                *reinterpret_cast<sycl::vec<sycl::half, 4> *>(prow + k) = oh;
                s2 += e.x() + e.y() + e.z() + e.w();
            }
            if (lane < lim - vlim) {
                const int k = vlim + lane;
                const float e = sycl::native::exp(qrow[k] * scale - mn);
                prow[k] = sycl::half(e);
                s2 += e;
            }
            for (int k = lim + lane; k < blk; k += 32) {
                prow[k] = sycl::half(0.f);
            }
        } else {
            const int row = orow[i];
            const uint32_t *mrow = mask + (size_t)row * mask_words;
            for (int k = lane; k < blk; k += 32) {
                float e = 0.f;
                if (k < lim) {
                    const int pos = k0 + k;
                    if ((mrow[pos >> 5] >> (pos & 31)) & 1u) {
                        e = sycl::native::exp(qrow[k] * scale - mn);
                    }
                }
                prow[k] = sycl::half(e);
                s2 += e;
            }
        }
        const float ssum = sg_sum(s2, sg);
        for (int c = lane; c < kF16HD; c += 32) {
            acc[(size_t)i * kF16HD + c] *= corr;
        }
        if (lane == 0) {
            l[i] = l[i] * corr + ssum;
            m[i] = mn;
        }
    });
}


// Fused softmax + DPAS-A pack: R rows per workgroup (one warp per row),
// exp values packed to half2 and transposed through SLM directly into the
// [K/2][Mp] DPAS A layout.  Pads on qk are loaded once into registers (blk<=1024)
// so the exp pass does not re-read the 31 MB qk matrix.  Missing key selection
// (mask) is the QSA sparse path; dense is mask==nullptr.
template <int R, bool MASK>
void softmax_pack_impl(queue &q, const float *qk, const int32_t *olim, int M, int Mp, int blk, int nk, int k0,
                       float scale, int32_t *ap_p, float *acc, float *m, float *l, const uint32_t *mask,
                       int mask_words, const int32_t *orow) {
    const int K2 = blk / 2;
    const int half = K2 / 2;
    const int odd_base = half + ((16 - (half & 31)) & 31);
    const int cols = half + odd_base;
    const int nwg = Mp / R;
    constexpr int kG = 32 / R;
    constexpr int kStride = R + 1;
    q.submit([&](sycl::handler &h) {
        local_accessor<uint32_t, 1> tile((size_t)cols * kStride, h);
        h.parallel_for(nd_range<1>((size_t)nwg * (R * 32), R * 32),
                       [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int gid = (int)it.get_group(0);
            const int tid = (int)it.get_local_id(0);
            const int warp = tid / 32;
            const int lane = tid % 32;
            const int row_base = gid * R;
            const int row = row_base + warp;
            const bool valid_row = row < M;
            const auto sg = it.get_sub_group();
            const int lim = valid_row ? sycl::max(0, sycl::min(nk, olim[row] - k0)) : 0;
            const float *qrow = qk + (size_t)row * blk;
            float ssum = 0.f;
            float corr = 0.f;
            float mn = -INFINITY;
            if constexpr (!MASK) {
                const int vlim = lim - (lim & 3);
                const int tail = lim - vlim;
                sycl::float4 qv[8];
                float lm = -INFINITY;
#pragma unroll
                for (int c = 0; c < 8; c++) {
                    const int k = c * 128 + lane * 4;
                    sycl::float4 v(0.f, 0.f, 0.f, 0.f);
                    if (k < vlim) {
                        v = *reinterpret_cast<const sycl::float4 *>(qrow + k);
                        lm = sycl::fmax(lm, sycl::fmax(sycl::fmax(v.x(), v.y()), sycl::fmax(v.z(), v.w())) * scale);
                    } else if (k < lim) {
                        const int cnt = lim - k;
                        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                        if (cnt > 0) a0 = qrow[k];
                        if (cnt > 1) a1 = qrow[k + 1];
                        if (cnt > 2) a2 = qrow[k + 2];
                        v = sycl::float4(a0, a1, a2, a3);
                    }
                    qv[c] = v;
                }
                if (lane < tail) {
                    lm = sycl::fmax(lm, qrow[vlim + lane] * scale);
                }
                const float blo = sg_max(lm, sg);
                const float mo = valid_row ? m[row] : -INFINITY;
                mn = sycl::fmax(mo, blo);
                corr = mo == -INFINITY ? 0.f : sycl::native::exp(mo - mn);
                float s2 = 0.f;
#pragma unroll
                for (int c = 0; c < 8; c++) {
                    const int k = c * 128 + lane * 4;
                    float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
                    if (k < vlim) {
                        const sycl::float4 v = qv[c];
                        e0 = sycl::native::exp(v.x() * scale - mn);
                        e1 = sycl::native::exp(v.y() * scale - mn);
                        e2 = sycl::native::exp(v.z() * scale - mn);
                        e3 = sycl::native::exp(v.w() * scale - mn);
                        s2 += e0 + e1 + e2 + e3;
                    } else if (k < lim) {
                        const sycl::float4 v = qv[c];
                        if (k < lim) e0 = sycl::native::exp(v.x() * scale - mn);
                        if (k + 1 < lim) e1 = sycl::native::exp(v.y() * scale - mn);
                        if (k + 2 < lim) e2 = sycl::native::exp(v.z() * scale - mn);
                    }
                    const int k2 = c * 64 + lane * 2;
                    if (k2 < K2) {
                        const int ce = k2 >> 1;
                        const int co = ce + odd_base;
                        tile[(size_t)ce * kStride + warp] = pack_h2(e0, e1);
                        tile[(size_t)co * kStride + warp] = pack_h2(e2, e3);
                    }
                }
                if (lane < tail) {
                    s2 += sycl::native::exp(qrow[vlim + lane] * scale - mn);
                }
                it.barrier(sycl::access::fence_space::local_space);
                const int grp = lane / R;
                const int rloc = lane % R;
                const int srow = row_base + rloc;
                const int warp_g = warp * kG + grp;
                for (int k2 = warp_g; k2 < K2; k2 += 32) {
                    const int col = (k2 >> 1) + ((k2 & 1) ? odd_base : 0);
                    ap_p[(size_t)k2 * Mp + srow] = tile[(size_t)col * kStride + rloc];
                }
                ssum = sg_sum(s2, sg);
            } else {
                const uint32_t *mrow = (mask && valid_row) ? mask + (size_t)orow[row] * mask_words : nullptr;
                uint32_t selbits = 0;
                float lm = -INFINITY;
                const int nt = (blk + 31) >> 5;
                if ((k0 & 31) == 0) {
                    const uint32_t *mw = mrow + (k0 >> 5);
                    for (int t = 0; t < nt; t++) {
                        const int k = 32 * t + lane;
                        if (k < lim) {
                            const uint32_t bits = mw[t];
                            if ((bits >> lane) & 1u) {
                                const float v = qrow[k];
                                lm = sycl::fmax(lm, v * scale);
                                selbits |= (1u << t);
                            }
                        }
                    }
                } else {
                    for (int t = 0; t < nt; t++) {
                        const int k = 32 * t + lane;
                        if (k < lim) {
                            const int pos = k0 + k;
                            if ((mrow[pos >> 5] >> (pos & 31)) & 1u) {
                                const float v = qrow[k];
                                lm = sycl::fmax(lm, v * scale);
                                selbits |= (1u << t);
                            }
                        }
                    }
                }
                const float blo = sg_max(lm, sg);
                const float mo = valid_row ? m[row] : -INFINITY;
                mn = sycl::fmax(mo, blo);
                corr = mo == -INFINITY ? 0.f : sycl::native::exp(mo - mn);
                float s2 = 0.f;
                for (int t = 0; t < nt; t++) {
                    const int k = 32 * t + lane;
                    float e = 0.f;
                    if ((selbits >> t) & 1u) {
                        e = sycl::native::exp(qrow[k] * scale - mn);
                    }
                    if (k < blk) s2 += e;
                    const float eo = sycl::permute_group_by_xor(sg, e, 1);
                    if ((lane & 1) == 0) {
                        const int k2 = 16 * t + (lane >> 1);
                        if (k2 < K2) {
                            const int col = (k2 >> 1) + ((k2 & 1) ? odd_base : 0);
                            tile[(size_t)col * kStride + warp] = pack_h2(e, eo);
                        }
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
                const int grp = lane / R;
                const int rloc = lane % R;
                const int srow = row_base + rloc;
                const int warp_g = warp * kG + grp;
                for (int k2 = warp_g; k2 < K2; k2 += 32) {
                    const int col = (k2 >> 1) + ((k2 & 1) ? odd_base : 0);
                    ap_p[(size_t)k2 * Mp + srow] = tile[(size_t)col * kStride + rloc];
                }
                ssum = sg_sum(s2, sg);
            }
            if (valid_row) {
                if (corr != 1.f && corr != 0.f) {
                    for (int c = lane; c < kF16HD; c += 32) {
                        acc[(size_t)row * kF16HD + c] *= corr;
                    }
                }
                if (lane == 0) {
                    l[row] = l[row] * corr + ssum;
                    m[row] = mn;
                }
            }
        });
    });
}

void softmax_pack(queue &q, const float *qk, const int32_t *olim, int M, int Mp, int blk, int nk, int k0,
                  float scale, int32_t *ap_p, float *acc, float *m, float *l, const uint32_t *mask,
                  int mask_words, const int32_t *orow) {
    const int rows = si::env::i32("PF_XMX_F16_SM_ROWS", 16);
    const int K2 = blk / 2;
    const bool use32 = (rows == 32) || (rows == 0 && (size_t)(K2 + 31) * 33 * 4 <= 65536);
    const bool masked = mask != nullptr;
    if (!use32 && rows == 8) {
        if (masked)
            softmax_pack_impl<8, true>(q, qk, olim, M, Mp, blk, nk, k0, scale, ap_p, acc, m, l, mask,
                                       mask_words, orow);
        else
            softmax_pack_impl<8, false>(q, qk, olim, M, Mp, blk, nk, k0, scale, ap_p, acc, m, l, mask,
                                        mask_words, orow);
    } else if (use32) {
        if (masked)
            softmax_pack_impl<32, true>(q, qk, olim, M, Mp, blk, nk, k0, scale, ap_p, acc, m, l, mask,
                                        mask_words, orow);
        else
            softmax_pack_impl<32, false>(q, qk, olim, M, Mp, blk, nk, k0, scale, ap_p, acc, m, l, mask,
                                         mask_words, orow);
    } else {
        if (masked)
            softmax_pack_impl<16, true>(q, qk, olim, M, Mp, blk, nk, k0, scale, ap_p, acc, m, l, mask,
                                        mask_words, orow);
        else
            softmax_pack_impl<16, false>(q, qk, olim, M, Mp, blk, nk, k0, scale, ap_p, acc, m, l, mask,
                                         mask_words, orow);
    }
}

void output_kernel(queue &q, const float *acc, const float *m, const float *l, const int32_t *orow,
                   const int32_t *oh, const float *gate, float *out, float *partials, int qstride, int n_head,
                   int n_splits, int pstride, int M, bool fuse) {
    if (!fuse) {
        q.parallel_for(sycl::range<1>((size_t)M * kF16HD), [=](sycl::id<1> id) {
            const int i = (int)(id[0] / kF16HD);
            const int c = (int)(id[0] % kF16HD);
            const int row = orow[i], hh = oh[i];
            for (int s = 0; s < n_splits; s++) {
                float *p = partials + (((size_t)row * n_head + hh) * n_splits + s) * pstride;
                if (c == 0) {
                    p[0] = s == 0 ? m[i] : -INFINITY;
                    p[1] = s == 0 ? l[i] : 0.f;
                }
                p[2 + c] = s == 0 ? acc[(size_t)i * kF16HD + c] : 0.f;
            }
        });
        return;
    }
    constexpr int kVec = 4;
    const int nvec = kF16HD / kVec;
    q.parallel_for(sycl::range<1>((size_t)M * nvec), [=](sycl::id<1> id) {
        const int i = (int)(id[0] / nvec);
        const int c = (int)(id[0] % nvec) * kVec;
        const int row = orow[i], hh = oh[i];
        float *ob = out + (size_t)row * n_head * kF16HD + (size_t)hh * kF16HD + c;
        if (l[i] <= 0.f) {
            *reinterpret_cast<sycl::float4 *>(ob) = sycl::float4(0.f, 0.f, 0.f, 0.f);
            return;
        }
        const float inv = 1.f / l[i];
        const sycl::float4 a = *reinterpret_cast<const sycl::float4 *>(acc + (size_t)i * kF16HD + c);
        if (gate) {
            const float *gb = gate + (size_t)row * qstride + (size_t)hh * 2 * kF16HD + kF16HD + c;
            const sycl::float4 gv = *reinterpret_cast<const sycl::float4 *>(gb);
            const sycl::float4 o(a.x() * inv * sigmoid_f(gv.x()), a.y() * inv * sigmoid_f(gv.y()),
                                 a.z() * inv * sigmoid_f(gv.z()), a.w() * inv * sigmoid_f(gv.w()));
            *reinterpret_cast<sycl::float4 *>(ob) = o;
        } else {
            const sycl::float4 o(a.x() * inv, a.y() * inv, a.z() * inv, a.w() * inv);
            *reinterpret_cast<sycl::float4 *>(ob) = o;
        }
    });
}

void build_mask(queue &q, const int32_t *sel, const int32_t *counts, int row_stride, int n_rows, int mask_words,
                uint32_t *mask) {
    q.parallel_for(sycl::range<1>((size_t)n_rows * mask_words), [=](sycl::id<1> id) {
        const int r = (int)(id[0] / mask_words);
        const int w = (int)(id[0] % mask_words);
        const int target = w * 32;
        const int32_t *selr = sel + (size_t)r * row_stride;
        const int cnt = counts ? counts[r] : 0;
        int lo = 0, hi = cnt;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (selr[mid] < target) lo = mid + 1;
            else hi = mid;
        }
        uint32_t bits = 0;
        for (int j = lo; j < cnt; j++) {
            const int p = selr[j] - target;
            if (p >= 32) break;
            if (p >= 0) bits |= 1u << p;
        }
        mask[(size_t)r * mask_words + w] = bits;
    });
}

static bool xmx16_preflight(queue &q, const void *kpool, const void *vpool, const int32_t *tables, int n_head,
                             int n_head_kv, int head_dim, const step_info *info, int max_blocks, int n_rows,
                             int n_real, const step_info *info_host, state *&st_out, bufs *&b_out, int &M_out,
                             int &max_nkv_out, int &Mp_out, int &blk_cap_out) {
    (void)n_real;
    if (si::env::i32("PF_ATTN_XMX_F16", 1) <= 0 || head_dim != kF16HD || !kpool || !vpool || !tables || n_rows <= 0
        || n_head_kv <= 0 || n_head % n_head_kv != 0 || kv_k_dtype() != kv_dtype_t::f16
        || kv_v_dtype() != kv_dtype_t::f16 || !info_host || !info) {
        return false;
    }
    const step_info *hi = info_host;
    state *st = get_state(q);
    if (!st) {
        return false;
    }
    const int hpg = n_head / n_head_kv;
    int max_nkv = 0, sum_rows = 0;
    for (int r = 0; r < n_rows; r++) {
        if (hi->active[r]) {
            max_nkv = std::max(max_nkv, hi->pos[r] + row_nr(hi, r));
            sum_rows += row_nr(hi, r);
        }
    }
    if (max_nkv <= 0 || sum_rows <= 0) {
        return false;
    }
#ifndef SI_HAVE_DPAS_OCL
    return false;
#endif
    // 992-token prompt: dense XMX at >=512 is ~4% faster (2400 -> 2500 tok/s);
    // the only greedy flips are near ties (step margins 0.02/0.08).
    const int min_keys = si::env::i32("PF_XMX_F16_MIN_KEYS", 512);
    if (max_nkv < min_keys) {
        return false;
    }
    for (int r = 0; r < n_rows; r++) {
        if (hi->active[r] && hi->slot[r] != hi->slot[0]) {
            return false;
        }
    }
    const int M = hpg * sum_rows;
    const int min_m = si::env::i32("PF_XMX_F16_MIN_M", 512);
    if (M < min_m) {
        return false;
    }
    const int Mp = roundup(M, kTileM);
    int blk_cap = si::env::i32("PF_XMX_F16_BLK", 1024);
    blk_cap = std::max(128, std::min(2048, (blk_cap / 16) * 16));
    if (!ensure_bufs(q, st->b, Mp + kTileM, blk_cap, 0, 0)) {
        return false;
    }
    st_out = st;
    b_out = &st->b;
    M_out = M;
    max_nkv_out = max_nkv;
    Mp_out = Mp;
    blk_cap_out = blk_cap;
    return true;
}

} // namespace

bool attn_xmx_f16_eligible(queue &q, const void *kpool, const void *vpool, const int32_t *tables, int n_head,
                           int n_head_kv, int head_dim, const step_info *info, int max_blocks, int n_rows,
                           int n_real, const step_info *info_host) {
    state *st = nullptr;
    bufs *b = nullptr;
    int M = 0, max_nkv = 0, Mp = 0, blk_cap = 0;
    return xmx16_preflight(q, kpool, vpool, tables, n_head, n_head_kv, head_dim, info, max_blocks, n_rows, n_real,
                           info_host, st, b, M, max_nkv, Mp, blk_cap);
}

bool attn_xmx_f16_launch(queue & q, const float * qbuf, const float * gate, const void * kpool, const void * vpool,
                         float * partials, const int32_t * tables, int n_head, int n_head_kv, int head_dim, int n_splits,
                         const step_info * info, float scale, int max_blocks, int n_rows, int n_real, float * out,
                         const void * kscales, const void * vscales, const step_info * info_host) {
    (void)kscales;
    (void)vscales;
    (void)n_real;
    state *st = nullptr;
    bufs *bp = nullptr;
    int M = 0, max_nkv = 0, Mp = 0, blk_cap = 0;
    if (!xmx16_preflight(q, kpool, vpool, tables, n_head, n_head_kv, head_dim, info, max_blocks, n_rows, n_real,
                         info_host, st, bp, M, max_nkv, Mp, blk_cap)) {
        return false;
    }
    const step_info *hi = info_host;
    const int hpg = n_head / n_head_kv;
    const bool fuse = out != nullptr;
    if (!fuse && !partials) {
        return false;
    }
    bufs &b = *bp;
    const int qstride = n_head * 2 * kF16HD;
    const int pstride = 2 + kF16HD;
    const int32_t *table = tables + (size_t)hi->slot[0] * max_blocks;
    const sycl::half *kp = (const sycl::half *)kpool;
    const sycl::half *vp = (const sycl::half *)vpool;
    const bool brk = si::env::flag("PF_XMX_F16_BREAK");
    const bool tdbg = si::env::flag("PF_XMX_F16_DBG");
    double t_meta = 0, t_qp = 0, t_g = 0, t_qk = 0, t_sm = 0, t_pp = 0, t_pv = 0, t_acc = 0, t_out = 0;
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point c) {
        return std::chrono::duration<double, std::milli>(c - a).count();
    };
    auto stage = [&](auto &&fn, double &acc) {
        if (brk) {
            q.wait();
            auto t0 = now();
            fn();
            q.wait();
            acc += ms(t0, now());
        } else {
            fn();
        }
    };
    if (tdbg) {
        si::logf("[xmx16] dense M=%d Mp=%d max_nkv=%d hpg=%d nkvh=%d fuse=%d nsp=%d\n", M, Mp, max_nkv, hpg,
                 n_head_kv, (int)fuse, n_splits);
    }
    const bool fused_sm = si::env::i32("PF_XMX_F16_FUSED_SM", 1) != 0;
    for (int kvh = 0; kvh < n_head_kv; kvh++) {
        stage([&] { meta_dense(q, info, n_rows, kvh, hpg, M, b.orow, b.oh, b.olim, b.m, b.l); }, t_meta);
        stage([&] { pack_q(q, qbuf, b.orow, b.oh, M, Mp, qstride, b.ap_q); }, t_qp);
        for (int k0 = 0; k0 < max_nkv;) {
            const int rem = max_nkv - k0;
            int blk = std::min(si::env::i32("PF_XMX_F16_BLK", 1024), roundup(rem, 16));
            blk = std::max(16, std::min(b.cap_blk, blk));
            const int nk = std::min(rem, blk);
            const int addc = k0 > 0 ? 1 : 0;
            stage([&] {
                gather_k(q, kp, n_head_kv, kvh, k0, nk, blk, table, b.kmat);
                gather_v_t(q, vp, n_head_kv, kvh, k0, nk, blk, table, b.vt);
            }, t_g);
#ifndef SI_HAVE_DPAS_OCL
            return false;
#else
            stage([&] {
                submit_gemm(q, st->k, b.ap_q, b.kmat, b.qk, M, blk, kF16HD, Mp, b.olim, k0, 1, 0);
            }, t_qk);
            if (fused_sm && blk <= 1024) {
                stage([&] {
                    softmax_pack(q, b.qk, b.olim, M, Mp, blk, nk, k0, scale, b.ap_p, b.acc, b.m, b.l, nullptr, 0,
                                 b.orow);
                }, t_sm);
            } else {
                stage([&] {
                    softmax_block(q, b.qk, b.olim, M, blk, nk, k0, scale, b.p16, b.acc, b.m, b.l, nullptr, 0,
                                  b.orow);
                }, t_sm);
                stage([&] { pack_p(q, b.p16, M, blk, Mp, b.ap_p); }, t_pp);
            }
            stage([&] {
                submit_gemm(q, st->k, b.ap_p, b.vt, b.acc, M, kF16HD, blk, Mp, b.olim, k0, 0, addc);
            }, t_pv);
#endif
            k0 += nk;
        }
        stage([&] {
            output_kernel(q, b.acc, b.m, b.l, b.orow, b.oh, gate, out, partials, qstride, n_head, n_splits, pstride,
                          M, fuse);
        }, t_out);
    }
    if (brk) {
        q.wait();
        si::logf("[xmx16] M=%d nkv=%d meta=%.3f qpack=%.3f gather=%.3f qk=%.3f sm=%.3f ppack=%.3f pv=%.3f acc=%.3f out=%.3f total=%.3f\n",
                 M, max_nkv, t_meta, t_qp, t_g, t_qk, t_sm, t_pp, t_pv, t_acc, t_out,
                 t_meta + t_qp + t_g + t_qk + t_sm + t_pp + t_pv + t_acc + t_out);
    }
    return true;
}

bool qsa_attn_xmx_f16_sparse_launch(queue & q, const float * qbuf, const float * gate, const void * kpool,
                                    const void * vpool, float * out, const int32_t * src_table, const int32_t * sel,
                                    const int32_t * counts, int row_stride, int n_head, int n_head_kv, int head_dim,
                                    int n_rows, float scale, int max_nkv) {
    if (si::env::i32("PF_QSA_XMX_F16", 1) <= 0 || head_dim != kF16HD || !kpool || !vpool || !out || !src_table
        || !sel || !counts || n_rows <= 0 || n_head_kv <= 0 || n_head % n_head_kv != 0
        || kv_k_dtype() != kv_dtype_t::f16 || kv_v_dtype() != kv_dtype_t::f16 || max_nkv <= 0) {
        return false;
    }
    state *st = get_state(q);
    if (!st) {
        return false;
    }
#ifndef SI_HAVE_DPAS_OCL
    return false;
#endif
    const int hpg = n_head / n_head_kv;
    const int M = hpg * n_rows;
    const int Mp = roundup(M, kTileM);
    int blk_cap = si::env::i32("PF_XMX_F16_BLK", 1024);
    blk_cap = std::max(128, std::min(2048, (blk_cap / 16) * 16));
    const int mask_words = (max_nkv + 31) / 32;
    if (!ensure_bufs(q, st->b, Mp + kTileM, blk_cap, n_rows, mask_words)) {
        return false;
    }
    bufs &b = st->b;
    const int qstride = n_head * 2 * kF16HD;
    const bool brk = si::env::i32("PF_XMX_F16_BREAK", 0) != 0;
    double t_mask = 0, t_meta = 0, t_qp = 0, t_g = 0, t_qk = 0, t_sm = 0, t_pv = 0, t_out = 0;
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point c) {
        return std::chrono::duration<double, std::milli>(c - a).count();
    };
    auto stage = [&](auto &&fn, double &acc) {
        if (brk) {
            q.wait();
            auto t0 = now();
            fn();
            q.wait();
            acc += ms(t0, now());
        } else {
            fn();
        }
    };
    stage([&] { build_mask(q, sel, counts, row_stride, n_rows, mask_words, b.mask); }, t_mask);
    const sycl::half *kp = (const sycl::half *)kpool;
    const sycl::half *vp = (const sycl::half *)vpool;
    const int32_t *table = src_table;
    const bool fused_sm = si::env::i32("PF_XMX_F16_FUSED_SM", 1) != 0;
    int nblk = 0;
    for (int kvh = 0; kvh < n_head_kv; kvh++) {
        stage([&] { meta_sparse(q, M, kvh, hpg, max_nkv, sel, counts, row_stride, b.orow, b.oh, b.olim, b.m, b.l); },
              t_meta);
        stage([&] { pack_q(q, qbuf, b.orow, b.oh, M, Mp, qstride, b.ap_q); }, t_qp);
        for (int k0 = 0; k0 < max_nkv;) {
            const int rem = max_nkv - k0;
            int blk = std::min(si::env::i32("PF_XMX_F16_BLK", 1024), roundup(rem, 16));
            blk = std::max(16, std::min(b.cap_blk, blk));
            const int nk = std::min(rem, blk);
            const int addc = k0 > 0 ? 1 : 0;
            if (kvh == 0) nblk++;
            stage([&] {
                gather_k(q, kp, n_head_kv, kvh, k0, nk, blk, table, b.kmat);
                gather_v_t(q, vp, n_head_kv, kvh, k0, nk, blk, table, b.vt);
            }, t_g);
            stage([&] {
                submit_gemm(q, st->k, b.ap_q, b.kmat, b.qk, M, blk, kF16HD, Mp, b.olim, k0, 1, 0);
            }, t_qk);
            if (fused_sm && blk <= 1024) {
                stage([&] {
                    softmax_pack(q, b.qk, b.olim, M, Mp, blk, nk, k0, scale, b.ap_p, b.acc, b.m, b.l, b.mask,
                                 mask_words, b.orow);
                }, t_sm);
            } else {
                stage([&] {
                    softmax_block(q, b.qk, b.olim, M, blk, nk, k0, scale, b.p16, b.acc, b.m, b.l, b.mask,
                                  mask_words, b.orow);
                }, t_sm);
                stage([&] { pack_p(q, b.p16, M, blk, Mp, b.ap_p); }, t_sm);
            }
            stage([&] {
                submit_gemm(q, st->k, b.ap_p, b.vt, b.acc, M, kF16HD, blk, Mp, b.olim, k0, 0, addc);
            }, t_pv);
            k0 += nk;
        }
        stage([&] {
            output_kernel(q, b.acc, b.m, b.l, b.orow, b.oh, gate, out, nullptr, qstride, n_head, 1, 2 + kF16HD, M,
                          true);
        }, t_out);
    }
    if (brk) {
        q.wait();
        si::logf("[xmx16] sparse M=%d nkv=%d blocks=%d mask=%.3f meta=%.3f qpack=%.3f gather=%.3f qk=%.3f sm=%.3f pv=%.3f out=%.3f total=%.3f\n",
                 M, max_nkv, nblk, t_mask, t_meta, t_qp, t_g, t_qk, t_sm, t_pv, t_out,
                 t_mask + t_meta + t_qp + t_g + t_qk + t_sm + t_pv + t_out);
    }
    return true;
}

} // namespace si
