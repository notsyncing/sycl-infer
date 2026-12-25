#pragma once
// ---------------------------------------------------------------------------
// Shared host-side helpers for the CPU kernels in this directory.
//
// This header is SYCL-free (the whole directory is compiled with -fno-sycl):
// mirrors of the engine PODs live in cpu_types.h, the ISA dispatch table and
// the parallel-for pool in common.cpp.  Everything here mirrors the SYCL
// kernels in src/backend/gpu/kernels/ so the CPU backend is numerically
// equivalent to the GPU one.
// ---------------------------------------------------------------------------
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <utility>

#include "cpu_types.h" // mirrors + launcher declarations (no SYCL)
#include "quant.h" // ggml block formats + host dequant
#include "common/rope.h"

namespace si {

constexpr int kCpuT = 32;   // kMaxT
constexpr int kCpuB = 16;   // kMaxB
constexpr int kCpuBlk = 32; // kBlockSize
// max segments flattened into one parallel region by cpu_gemv_group
constexpr int kCpuGemvMaxSegs = 64;

inline float cpu_silu(float x) {
    return x / (1.0f + std::exp(-x));
}
inline float cpu_sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

// ---- parallel for (persistent worker pool, see common.cpp) ----------------
void cpu_par(int n, const std::function<void(int)> & fn);
template <typename F> inline void par(int n, F && f) {
    cpu_par(n, std::function<void(int)>(std::forward<F>(f)));
}

// ---- ISA-dispatched primitives (see common.cpp) ---------------------------
struct cpu_isa_dispatch {
    float (*dot_f32)(const float *, const float *, int);
    float (*sumsq)(const float *, int);
    int32_t (*dot_i8)(const uint8_t *, const int8_t *, int);
    // fused dequant + dot for one 256-value superblock (null = scalar fallback)
    float (*qgemv_sb)(uint32_t type, const char * w, const float * x);
    // vectorized superblock dequant into 256 fp32 values (null = scalar fallback)
    int (*qdequant_sb)(uint32_t type, const char * w, float * y);
    // 6 weight rows x NT token rows dense fp32 dot (tiled GEMM microkernel)
    void (*dot_rows6)(const float * const * w, int K, const float * const * xs, int NT, float * out);
    // one-row VNNI int8 dot against token-major Q8 activation (x8[K], xm[K/32])
    float (*qgemv_vnni_row)(uint32_t type, const char * wrow, int K, const int8_t * x8, const float * xm);
    // Decode one IQ2/IQ3/MXFP4 row into the compact multi-token cache described
    // below; qgemv_vnni_rows4 then dots four decoded rows against up to four
    // token-major Q8 activations (out[r*4+t]); both null without AVX-512 VNNI.
    void (*qgemv_vnni_decode)(uint32_t type, const char * wrow, int K, uint8_t * dst);
    void (*qgemv_vnni_rows4)(const uint8_t * const * rows, int K, const int8_t * const * x8,
                             const float * const * xm, int nt, float * out);
};
// Compact decoded weight row for the multi-token AVX-512 VNNI path:
//   [0, K)                 signed 8-bit grid values (64 values/chunk)
//   [vnni_corr_off, ...)   16 int32 per 64-value chunk: -128 * the sum of
//                          each 4-byte lane's signed weights, so dpbusd against
//                          unsigned (x+128) activations yields sum(x*w) directly
//   [vnni_scale_off, ...)  four fp32 weight scales per 64-value chunk
//                          (one per 16-value block; 16-value blocks make the
//                          IQ2_XS/IQ2_S two-half scales uniform with IQ2/IQ3/MXFP4)
// Planes and row stride are 64-byte aligned.
inline size_t vnni_corr_off(int K) {
    return (size_t)K;
}
inline size_t vnni_scale_off(int K) {
    return ((size_t)K + (size_t)(K / 64) * 64 + 63) & ~(size_t)63;
}
inline size_t vnni_decoded_row_stride(int K) {
    return (vnni_scale_off(K) + (size_t)(K / 16) * 4 + 63) & ~(size_t)63;
}
const cpu_isa_dispatch & isa();
// Types for which isa().qgemv_sb has a fused AVX2 dequant+dot path.  IQ2/IQ3 and
// MXFP4 are shared host formats, not model-private code.
inline bool cpu_fused_gemv_type(uint32_t type) {
    switch (type) {
    case 8:  // Q8_0
    case 12: // Q4_K
    case 13: // Q5_K
    case 14: // Q6_K
    case 16: // IQ2_XXS
    case 17: // IQ2_XS
    case 18: // IQ3_XXS
    case 21: // IQ3_S
    case 22: // IQ2_S
    case 39: // MXFP4
        return true;
    default:
        return false;
    }
}
inline bool cpu_vnni_type(uint32_t type) {
    return type == 16 || type == 17 || type == 18 || type == 21 || type == 22 || type == 39;
}
inline float dot_f32(const float * a, const float * b, int n) {
    return isa().dot_f32(a, b, n);
}
inline float sumsq_f32(const float * a, int n) {
    return isa().sumsq(a, n);
}

// ---- fused dequantized GEMV (see common.cpp) ------------------------------
int sb_bytes(uint32_t type);
int sb_step(uint32_t type);
int dequant_sb(uint32_t type, const char * p, float * dst);
// out = alpha * sum_k W[row][k] * act(x[k]) (+ residual); act = silu(x)*up
void gemv_row(uint32_t type, const char * wrow, const float * x, const float * up, int K, float alpha,
              const float * residual, float * out);

// ---- RMSNorm helpers (shared with qk_norm_rope) ---------------------------
void rmsnorm_row(const float * x, const float * w, float * out, int n, float eps);
void rmsnorm_inplace(float * x, const float * w, int n, float eps);

// ---- KV element access (all storage dtypes, see kv_type.h) -----------------
inline float kv_load(cpu_kv_dtype t, const void * base, size_t i) {
    switch (t) {
    case cpu_kv_dtype::f32: return ((const float *)base)[i];
    case cpu_kv_dtype::bf16: {
        uint32_t bits = ((const uint16_t *)base)[i];
        bits <<= 16;
        float f;
        std::memcpy(&f, &bits, 4);
        return f;
    }
    case cpu_kv_dtype::f16: return ggml_half_to_float(((const uint16_t *)base)[i]);
    case cpu_kv_dtype::i4: {
        const uint8_t byte = ((const uint8_t *)base)[i >> 1];
        const int v = (i & 1) ? (byte >> 4) : (byte & 0xF);
        return (float)((v ^ 8) - 8);
    }
    default: return (float)((const int8_t *)base)[i];
    }
}
inline void kv_store(cpu_kv_dtype t, void * base, size_t i, float v) {
    switch (t) {
    case cpu_kv_dtype::f32: ((float *)base)[i] = v; break;
    case cpu_kv_dtype::bf16: {
        uint32_t bits;
        std::memcpy(&bits, &v, 4);
        ((uint16_t *)base)[i] = (uint16_t)(bits >> 16);
    } break;
    case cpu_kv_dtype::f16: ((uint16_t *)base)[i] = ggml_float_to_half(v); break;
    default: ((int8_t *)base)[i] = (int8_t)std::max(-127.0f, std::min(127.0f, std::round(v))); break;
    }
}
inline size_t kv_row_off(size_t unit, int ko, int head_dim) {
    return (unit * kCpuBlk + ko) * (size_t)head_dim;
}
inline size_t kv_scale_off(size_t unit, int ko, int head_dim) {
    return (unit * kCpuBlk + ko) * (size_t)(head_dim / kCpuI8Q);
}
// i4: row offset in packed bytes (two elements per byte)
inline size_t kv_row_off_i4(size_t unit, int ko, int head_dim) {
    return (unit * kCpuBlk + ko) * (size_t)(head_dim / 2);
}

// ---- RoPE (plain + the 4-section M-RoPE used by the text model) ------------
inline int mrope_section(const cpu_step_info * info, int pair, int n_rot) {
    const int s0 = info->mrope_sections[0];
    const int s1 = info->mrope_sections[1];
    const int s2 = info->mrope_sections[2];
    const int s3 = info->mrope_sections[3];
    const int sect = s0 + s1 + s2 + s3;
    const int sector = sect > 0 ? (pair % sect) : pair;
    // Qwen2-VL's sections are *blocked* (t, then row, then col); Qwen3.5's
    // interleave by sector%3.  The section sum is not a discriminator on the
    // 27B/35B (their Qwen3.5 sections also sum to n_rot/2), so the loader
    // records the layout in `mrope_interleaved`.
    if (!info->mrope_interleaved && sect == n_rot / 2) {
        if (sector < s0) {
            return 0;
        }
        if (sector < s0 + s1) {
            return 1;
        }
        if (sector < s0 + s1 + s2) {
            return 2;
        }
        return 3;
    }
    if (sector % 3 == 1 && sector < 3 * s1) {
        return 1;
    }
    if (sector % 3 == 2 && sector < 3 * s2) {
        return 2;
    }
    if (sector % 3 == 0 && sector < 3 * s0) {
        return 0;
    }
    return 3;
}
// `freqs` is the YaRN per-pair frequency table (src/common/yarn.h) or null for
// plain RoPE; `mscale` is YaRN's attention-temperature factor (1.0 when off).
// Multiplied into cos/sin rather than folded into the angle: the rotation stays
// a rotation and only its magnitude is compensated, which is what the paper's
// attention scaling does.
inline void rope_apply(float * v, int n_rot, float base, float rpos, const float * freqs = nullptr,
                       float mscale = 1.0f) {
    const int half = n_rot / 2;
    const float log2_base = std::log2(base);
    for (int i = 0; i < half; i++) {
        const float ang = freqs ? rpos * freqs[i] : rope_theta(rpos, i, n_rot, log2_base);
        const float c = std::cos(ang) * mscale, s = std::sin(ang) * mscale;
        const float x0 = v[i], x1 = v[i + half];
        v[i] = x0 * c - x1 * s;
        v[i + half] = x0 * s + x1 * c;
    }
}


// Normalized Walsh-Hadamard rotation of one Q or K head vector (PF_KV_ROT).
// The host mirror of the GPU helper: the same Sylvester matrix in the natural
// index order, the same block-diagonal choice for a head width that is not a
// power of two.  Orthonormal, so the attention dot product is unchanged.
inline int hadamard_dim(int head_dim) {
    if (head_dim < 64 || head_dim > 256 || (head_dim % 64) != 0) {
        return 0;
    }
    int rd = 64;
    while (head_dim % (2 * rd) == 0) {
        rd *= 2;
    }
    return rd;
}

inline void hadamard_inplace_cpu(float * v, int head_dim) {
    const int rd = hadamard_dim(head_dim);
    if (!rd) {
        return;
    }
    for (int off = 0; off < head_dim; off += rd) {
        float t[256];
        for (int i = 0; i < rd; i++) {
            t[i] = v[off + i];
        }
        for (int step = 1; step < rd; step <<= 1) {
            for (int i = 0; i < rd; i += 2 * step) {
                for (int j = 0; j < step; j++) {
                    const float a = t[i + j], b = t[i + j + step];
                    t[i + j] = a + b;
                    t[i + j + step] = a - b;
                }
            }
        }
        const float norm = 1.0f / std::sqrt((float)rd);
        for (int i = 0; i < rd; i++) {
            v[off + i] = t[i] * norm;
        }
    }
}

} // namespace si
