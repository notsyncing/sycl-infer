#include "log.h"

#include "w4.h"

#include "quant.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <string>
#include <vector>
#include <cstdlib>
#include "common/env.h"

namespace si {

bool w4_all_enabled() {
    static const bool on = [] {
        const char * e = si::env::str("PF_W4_ALL");
        return e && atoi(e) != 0;
    }();
    return on;
}

bool w4_only_set() {
    static const bool on = [] {
        const char * e = si::env::str("PF_W4_ALL_ONLY");
        return e && *e != 0;
    }();
    return on;
}

// Parse PF_W4_ALL_ONLY once (load time only) into the token list.  A token is
// either a class name, "all", or one layer's class as "blk.<il>.<class>" /
// "<il>:<class>".  Whitespace around tokens is ignored.
static const std::vector<std::string> & w4_only_tokens() {
    static const std::vector<std::string> toks = [] {
        std::vector<std::string> out;
        const char * e = si::env::str("PF_W4_ALL_ONLY");
        if (!e) {
            return out;
        }
        std::string cur;
        auto flush = [&] {
            size_t b = cur.find_first_not_of(" \t");
            size_t z = cur.find_last_not_of(" \t");
            if (b != std::string::npos) {
                out.push_back(cur.substr(b, z - b + 1));
            }
            cur.clear();
        };
        for (const char * p = e; *p; p++) {
            if (*p == ',') {
                flush();
            } else {
                cur.push_back(*p);
            }
        }
        flush();
        return out;
    }();
    return toks;
}

bool w4_only_allows(const char * cls, int layer) {
    if (!w4_only_set()) {
        return true;
    }
    const std::vector<std::string> & toks = w4_only_tokens();
    if (toks.empty()) {
        return true;
    }
    if (!cls) {
        // Unclassified call sites (MTP/draft stores) keep PF_W4_ALL's behaviour.
        return true;
    }
    const std::string c(cls);
    for (const std::string & t : toks) {
        if (t == "all" || t == c) {
            return true;
        }
        // blk.<il>.<class>
        if (t.rfind("blk.", 0) == 0) {
            const size_t dot = t.find('.', 4);
            if (dot != std::string::npos) {
                const int il = atoi(t.c_str() + 4);
                if (il == layer && t.compare(dot + 1, std::string::npos, c) == 0) {
                    return true;
                }
            }
            continue;
        }
        // <il>:<class>
        const size_t colon = t.find(':');
        if (colon != std::string::npos) {
            const int il = atoi(t.c_str());
            if (il == layer && t.compare(colon + 1, std::string::npos, c) == 0) {
                return true;
            }
        }
    }
    return false;
}

bool w4_k5_only() {
    static const bool on = [] {
        const char * e = si::env::str("PF_W4_K5");
        return e && atoi(e) != 0;
    }();
    return on;
}

int w4_group() {
    static const int g = [] {
        const char * e = si::env::str("PF_W4_GROUP");
        const int v = e ? atoi(e) : kW4Group;
        // Only 32/64/128 are powers of two that keep a 32-value sub-group
        // alignment for the decode GEMV; anything else keeps the native grid.
        if (v == 64 || v == 128) {
            return v;
        }
        if (e && v != kW4Group) {
            si::logf("[w4] PF_W4_GROUP=%d not supported (32|64|128), using 32\n", v);
        }
        return kW4Group;
    }();
    return g;
}

int w4_group_shift() {
    const int g = w4_group();
    return g == 128 ? 2 : (g == 64 ? 1 : 0);
}

bool w4_supported(uint32_t ggml_type) {
    // Q4_K: q in [0,15] on a per-32-group grid (d*sc_j, dmin*m_j).
    if (ggml_type == 12) {
        return true;
    }
    // PF_W4_K5=1: Q5_K only.  The k5 store is 0.75 B/weight (0.5 nibble plane
    // + 0.125 fifth-bit plane + 2 f16 per 32-group, see dnnl_gemm::weight_bytes)
    // and Q5_K is the largest single byte consumer of the 27B weight pass,
    // against the u4 grid's 0.625 - so this is the one lossy re-quantization with
    // a real payoff.  Separate from PF_W4_ALL (which also takes the cb4/int8
    // types) because the accuracy cost is a per-type decision, not a global one.
    if (w4_k5_only() && ggml_type == 13) {
        return true;
    }
    // PF_W4_ALL: every other quant type is re-quantized onto the same 4-bit
    // grid (see w4_all_enabled).  F32/F16 have no row_bytes entry.
    return w4_all_enabled() && ggml_type != 0 && ggml_type != 1;
}

// Q4_K: a 256-element super-block holds 8 groups of 32; the scale/min pair of
// each group is 6-bit packed (get_scale_min_k4), and the 4-bit values sit in
// qs[] as low nibble = first 32 elements, high nibble = next 32.
static bool pack_q4_K(const void * src, int K, int N, w4t & out) {
    if (K % QK_K != 0) {
        return false;
    }
    const int ng = K / kW4Group;
    out.vals.assign((size_t)N * K / 2, 0);
    out.scale.assign((size_t)ng * N, 0);
    out.off.assign((size_t)ng * N, 0);
    const size_t row_bytes = quant_row_bytes(12, K);
    for (int n = 0; n < N; n++) {
        const uint8_t * row = (const uint8_t *)src + (size_t)n * row_bytes;
        for (int b = 0; b < K / QK_K; b++) {
            const block_q4_K * x = (const block_q4_K *)row + b;
            const float d = ggml_half_to_float(x->d);
            const float mn = ggml_half_to_float(x->dmin);
            const uint8_t * qs = x->qs;
            int is = 0;
            int k = b * QK_K;
            for (int j = 0; j < QK_K; j += 64) {
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4(is + 0, x->scales, &sc0, &m0);
                get_scale_min_k4(is + 1, x->scales, &sc1, &m1);
                out.scale[(size_t)(k / kW4Group) * N + n] = ggml_float_to_half(d * sc0);
                out.off[(size_t)(k / kW4Group) * N + n] = (uint16_t)ggml_float_to_half(-mn * m0);
                out.scale[(size_t)(k / kW4Group + 1) * N + n] = ggml_float_to_half(d * sc1);
                out.off[(size_t)(k / kW4Group + 1) * N + n] = (uint16_t)ggml_float_to_half(-mn * m1);
                const size_t base = (size_t)n * K;
                for (int l = 0; l < 32; l++) {
                    const int qa = qs[l] & 0xF;
                    const int qb = (qs[l] >> 4) & 0xF;
                    size_t ia = base + k + l;
                    size_t ib = base + k + 32 + l;
                    out.vals[ia >> 1] |= (uint8_t)(qa << ((ia & 1) * 4));
                    out.vals[ib >> 1] |= (uint8_t)(qb << ((ib & 1) * 4));
                }
                qs += 32;
                is += 2;
                k += 64;
            }
        }
    }
    out.K = K;
    out.N = N;
    out.bits = 4;
    out.G = kW4Group;
    return true;
}

// Generic re-quantization onto the u4 grid (PF_W4_ALL): dequantize the row with
// the type's own reference dequantizer, then fit one affine (step, offset) per
// 32-group by min/max and round to a nibble.  This is the "cheap bytes" path:
// 0.625 B/weight instead of int8's 1.0625 for every non-Q4_K type, at the cost
// of the type's native resolution.  `off` is the *additive* constant (w ~=
// step*q + off) so it slots straight into the u4 GEMV's `step*qdot + off*xs`.
// Mirrors w8.cpp's PF_SI4 generic requant.
static bool pack_generic_impl(uint32_t ggml_type, const void * src, int K, int N, w4t & out,
                              bool allow, bool ls_fit) {
    const int G = w4_group();
    if (!(allow || w4_all_enabled()) || (K % G) != 0) {
        return false;
    }
    const size_t row_bytes = quant_row_bytes(ggml_type, K);
    if (row_bytes == 0) {
        return false;
    }
    const int ng = K / G;
    out.vals.assign((size_t)N * K / 2, 0);
    out.scale.assign((size_t)ng * N, 0);
    out.off.assign((size_t)ng * N, 0);
    std::vector<float> row((size_t)K);
    std::vector<float> qf((size_t)G);
    for (int n = 0; n < N; n++) {
        dequantize_row(ggml_type, (const char *)src + (size_t)n * row_bytes, row.data(), K);
        for (int g = 0; g < ng; g++) {
            const float * w = row.data() + (size_t)g * G;
            float mn = w[0], mx = w[0];
            for (int j = 1; j < G; j++) {
                mn = std::min(mn, w[j]);
                mx = std::max(mx, w[j]);
            }
            float step = (mx - mn) / 15.0f;
            if (!(step > 0.f)) {
                step = 1.f;
            }
            float off = mn;
            if (ls_fit) {
                // Least-squares affine refinement per group: start from the
                // min/max box and alternate (step,off) regression against the
                // rounded nibble grid.  Sampled Q5_K/Q6_K relative L2 drops
                // ~8.2-8.3% -> ~6.9-7.3% at the same 4-bit bytes/layout.
                const float inv0 = 1.0f / step;
                for (int j = 0; j < G; j++) {
                    float q = (w[j] - off) * inv0;
                    qf[(size_t)j] = std::min(15.0f, std::max(0.0f, std::nearbyint(q)));
                }
                for (int it = 0; it < 4; it++) {
                    float qm = 0.f, wm = 0.f;
                    for (int j = 0; j < G; j++) {
                        qm += qf[(size_t)j];
                        wm += w[j];
                    }
                    qm /= (float)G;
                    wm /= (float)G;
                    float cov = 0.f, var = 0.f;
                    for (int j = 0; j < G; j++) {
                        const float dq = qf[(size_t)j] - qm;
                        cov += dq * (w[j] - wm);
                        var += dq * dq;
                    }
                    if (!(var > 1e-12f) || !(cov > 0.f)) {
                        break;
                    }
                    const float a = cov / var;
                    if (!(a > 0.f)) {
                        break;
                    }
                    step = a;
                    off = wm - a * qm;
                    const float inv = 1.0f / step;
                    for (int j = 0; j < G; j++) {
                        float q = (w[j] - off) * inv;
                        qf[(size_t)j] = std::min(15.0f, std::max(0.0f, std::nearbyint(q)));
                    }
                }
            }
            uint16_t sh = ggml_float_to_half(step);
            uint16_t oh = ggml_float_to_half(off);
            out.scale[(size_t)g * N + n] = sh;
            out.off[(size_t)g * N + n] = oh;
            // The LS fit quantizes against the stored f16 pair so the kernel
            // reconstructs the grid the nibbles were chosen on; the historical
            // min/max path keeps its original unrounded choice (unchanged for
            // PF_W4_ALL / w4_pack_any).
            const float fs = ggml_half_to_float(sh);
            const float fo = ggml_half_to_float(oh);
            const float inv = ls_fit ? 1.0f / (fs > 0.f ? fs : 1.f) : (1.0f / step);
            const float qoff = ls_fit ? fo : off;
            const size_t base = (size_t)n * K + (size_t)g * G;
            for (int j = 0; j < G; j++) {
                int q = (int)std::lround((w[j] - qoff) * inv);
                q = std::max(0, std::min(15, q));
                const size_t ia = base + j;
                out.vals[ia >> 1] |= (uint8_t)(q << ((ia & 1) * 4));
            }
        }
    }
    out.K = K;
    out.N = N;
    out.bits = 4;
    out.G = G;
    return true;
}

static bool pack_generic(uint32_t ggml_type, const void * src, int K, int N, w4t & out, bool allow) {
    return pack_generic_impl(ggml_type, src, K, N, out, allow, false);
}


// Both IQ4_XS and IQ4_NL store a 32-value group's 4-bit codebook indices as
// "element j = low nibble of byte j, element 16+j = high nibble of byte j" (see
// the reference dequantizers).  The GEMV wants the *interleaved* order the u4
// and k5 planes use - byte k = elements 2k (low) / 2k+1 (high) - because then
// one 256-entry uint16 lookup turns an index byte into the two codebook values
// of one dp4a half-word, halving the LUT traffic per 4 weights (see the kernel
// comment).  This is a pure permutation: no value is touched.
static void interleave_group(const uint8_t * src, uint8_t * dst) {
    for (int k = 0; k < 16; k++) {
        uint8_t lo, hi;
        if (k < 8) {
            lo = (uint8_t)(src[2 * k] & 0xF);
            hi = (uint8_t)(src[2 * k + 1] & 0xF);
        } else {
            lo = (uint8_t)((src[2 * k - 16] >> 4) & 0xF);
            hi = (uint8_t)((src[2 * k - 15] >> 4) & 0xF);
        }
        dst[k] = (uint8_t)(lo | (hi << 4));
    }
}

bool cb4_supported(uint32_t ggml_type) {
    return ggml_type == 23 || ggml_type == 20; // IQ4_XS, IQ4_NL
}

bool cb4_pack(uint32_t ggml_type, const void * src, int K, int N, cb4t & out) {
    if (!src || !cb4_supported(ggml_type) || K <= 0 || N <= 0 || (K % 32) != 0) {
        return false;
    }
    const int ng = K / 32;
    const size_t row_bytes = quant_row_bytes(ggml_type, K);
    if (row_bytes == 0) {
        return false;
    }
    out.idx.assign((size_t)N * (size_t)(K / 2), 0);
    out.scale.assign((size_t)ng * N, 0);
    for (int n = 0; n < N; n++) {
        const char * row = (const char *)src + (size_t)n * row_bytes;
        uint8_t * irow = out.idx.data() + (size_t)n * (K / 2);
        if (ggml_type == 23) {
            // 136-byte super-block of 256: f16 d, u16 scales_h, u8 scales_l[4],
            // u8 qs[128]; per 32 values ls = scales_l/h[ib] and dl = d*(ls-32)
            for (int sb = 0; sb < K / QK_K; sb++) {
                const block_iq4_xs * blk = (const block_iq4_xs *)(row + (size_t)sb * sizeof(block_iq4_xs));
                const float d = ggml_half_to_float(blk->d);
                for (int ib = 0; ib < QK_K / 32; ib++) {
                    const int ls = ((blk->scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf)
                                   | (((blk->scales_h >> (2 * ib)) & 3) << 4);
                    const int g = sb * (QK_K / 32) + ib;
                    out.scale[(size_t)g * N + n] = ggml_float_to_half(d * (float)(ls - 32));
                    interleave_group(blk->qs + (size_t)ib * 16, irow + (size_t)g * 16);
                }
            }
        } else {
            // 18-byte block of 32: f16 d, u8 qs[16]; a single scale per group
            for (int g = 0; g < ng; g++) {
                const block_iq4_nl * blk = (const block_iq4_nl *)(row + (size_t)g * sizeof(block_iq4_nl));
                out.scale[(size_t)g * N + n] = blk->d;
                interleave_group(blk->qs, irow + (size_t)g * 16);
            }
        }
    }
    out.K = K;
    out.N = N;
    return true;
}

// Q5_K: 256-element super-block, 8 groups of 32; per group q5 = (qs nibble) |
// (qh bit << 4) and w = d*sc*q5 - dmin*m, with the 6-bit (sc, m) pair read by
// get_scale_min_k4.  The native qs layout is split-half (the low nibble of
// qs[l] is element j+l, the high nibble element j+32+l), while the decode GEMV
// wants the interleaved u4 layout, so the nibbles are repacked here; the fifth
// bits (one per element, strided across qh) become the separate `hi` plane in
// the split-plane element order the kernel reads.
static bool pack_q5_K(const void * src, int K, int N, k5t & out) {
    if (K % QK_K != 0) {
        return false;
    }
    const int ng = K / kW4Group;
    out.vals.assign((size_t)N * K / 2, 0);
    out.hi.assign((size_t)N * (K / 8), 0);
    out.scale.assign((size_t)ng * N, 0);
    out.off.assign((size_t)ng * N, 0);
    const size_t row_bytes = quant_row_bytes(13, K);
    for (int n = 0; n < N; n++) {
        const uint8_t * row = (const uint8_t *)src + (size_t)n * row_bytes;
        uint8_t * vrow = out.vals.data() + (size_t)n * (K / 2);
        uint8_t * hrow = out.hi.data() + (size_t)n * (K / 8);
        for (int b = 0; b < K / QK_K; b++) {
            const block_q5_K * x = (const block_q5_K *)row + b;
            const float d = ggml_half_to_float(x->d);
            const float mn = ggml_half_to_float(x->dmin);
            const uint8_t * qs = x->qs;
            const uint8_t * qh = x->qh;
            int is = 0;
            int p = 0; // bit position of this 64-block's pair inside qh[]
            for (int j = 0; j < QK_K; j += 64) {
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4(is + 0, x->scales, &sc0, &m0);
                get_scale_min_k4(is + 1, x->scales, &sc1, &m1);
                const int g = (b * QK_K + j) / kW4Group; // +0 = low nibbles, +1 = high
                out.scale[(size_t)g * N + n] = ggml_float_to_half(d * sc0);
                out.off[(size_t)g * N + n] = (uint16_t)ggml_float_to_half(-mn * m0);
                out.scale[(size_t)(g + 1) * N + n] = ggml_float_to_half(d * sc1);
                out.off[(size_t)(g + 1) * N + n] = (uint16_t)ggml_float_to_half(-mn * m1);
                uint16_t ev0 = 0, od0 = 0, ev1 = 0, od1 = 0;
                for (int l = 0; l < 32; l++) {
                    const size_t e0 = (size_t)b * QK_K + j + l; // group g, element l
                    const size_t e1 = e0 + 32;                   // group g+1
                    vrow[e0 >> 1] |= (uint8_t)((qs[l] & 0xF) << ((e0 & 1) * 4));
                    vrow[e1 >> 1] |= (uint8_t)(((qs[l] >> 4) & 0xF) << ((e1 & 1) * 4));
                    const int b0 = (qh[l] >> p) & 1;
                    const int b1 = (qh[l] >> (p + 1)) & 1;
                    if (l & 1) {
                        od0 |= (uint16_t)(b0 << (l >> 1));
                        od1 |= (uint16_t)(b1 << (l >> 1));
                    } else {
                        ev0 |= (uint16_t)(b0 << (l >> 1));
                        ev1 |= (uint16_t)(b1 << (l >> 1));
                    }
                }
                // 4 bytes per group: even-element bits then odd-element bits
                uint8_t * h0 = hrow + (size_t)g * 4;
                uint8_t * h1 = h0 + 4;
                h0[0] = (uint8_t)(ev0 & 0xFF);
                h0[1] = (uint8_t)(ev0 >> 8);
                h0[2] = (uint8_t)(od0 & 0xFF);
                h0[3] = (uint8_t)(od0 >> 8);
                h1[0] = (uint8_t)(ev1 & 0xFF);
                h1[1] = (uint8_t)(ev1 >> 8);
                h1[2] = (uint8_t)(od1 & 0xFF);
                h1[3] = (uint8_t)(od1 >> 8);
                qs += 32;
                is += 2;
                p += 2;
            }
        }
    }
    out.K = K;
    out.N = N;
    return true;
}

bool k5_supported(uint32_t ggml_type) {
    return ggml_type == 13; // Q5_K
}

bool k5_pack(uint32_t ggml_type, const void * src, int K, int N, k5t & out) {
    if (!src || !k5_supported(ggml_type) || K <= 0 || N <= 0 || (K % QK_K) != 0) {
        return false;
    }
    return pack_q5_K(src, K, N, out);
}

// Q3_K: unpack the same 16 six-bit scales the reference dequantizer reads (its
// bit-twiddling over the 12-byte scales[]), into one signed byte per 32-group.
static void q3_unpack_scales(const uint8_t * src, int8_t * out) {
    const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
    uint32_t aux[4];
    std::memcpy(aux, src, 12);
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    std::memcpy(out, aux, 16);
}

// Q3_K: 256-element super-block, 16 sub-blocks of 16 elements.  The reference
// dequantizer reads two scales per 32-value pair (one for each 16-element half),
// so the metadata planes are [K/16][N], not [K/32][N].  Per sub-block sg the
// scale is dl = d*(s_sg - 32) and the element is q_u = q2 | (hmask_bit << 2)
// with the value dl*(q_u-4).  qs holds the 2-bit fields of four 32-pairs per
// byte at shifts 0/2/4/6, split into two halves of 16; hmask[e] holds bit sg/2
// for element e of every sub-block (see dequantize_block_q3_K).  `vals` is
// repacked to 4 consecutive elements per byte and `hi` takes k5t's even/odd
// bit order, so the decode GEMV reads one 8-byte and one 4-byte word per 32 elems.
static bool pack_q3_K(const void * src, int K, int N, q3t & out) {
    if (K % QK_K != 0) {
        return false;
    }
    const int ng = K / 16;
    out.vals.assign((size_t)N * (K / 4), 0);
    out.hi.assign((size_t)N * (K / 8), 0);
    out.scale.assign((size_t)ng * N, 0);
    out.off.assign((size_t)ng * N, 0);
    const size_t row_bytes = quant_row_bytes(11, K);
    for (int n = 0; n < N; n++) {
        const uint8_t * row = (const uint8_t *)src + (size_t)n * row_bytes;
        uint8_t * vrow = out.vals.data() + (size_t)n * (K / 4);
        uint8_t * hrow = out.hi.data() + (size_t)n * (K / 8);
        for (int b = 0; b < K / QK_K; b++) {
            const block_q3_K * x = (const block_q3_K *)row + b;
            const float d = ggml_half_to_float(x->d);
            int8_t s[16];
            q3_unpack_scales(x->scales, s);
            for (int sg = 0; sg < QK_K / 16; sg++) {
                const int gb = b * (QK_K / 16) + sg; // global 16-element scale group
                const float dl = d * (float)(s[sg] - 32);
                out.scale[(size_t)gb * N + n] = ggml_float_to_half(dl);
                out.off[(size_t)gb * N + n] = (uint16_t)ggml_float_to_half(-4.f * dl);
                const int chunk = sg / 8;             // 0/1: which 128-element half
                const int j = (sg % 8) / 2;          // which 32-value pair
                const int half = sg % 2;             // first/second 16 elements
                const int qbase = chunk * 32 + half * 16;
                const int shift = j * 2;
                const int mbit = sg / 2;             // hmask bit for this pair
                for (int e = 0; e < 16; e++) {
                    const int q2 = (x->qs[qbase + e] >> shift) & 3;
                    const int hi = (x->hmask[half * 16 + e] >> mbit) & 1; // set = positive half
                    const size_t k = (size_t)gb * 16 + e;
                    vrow[k >> 2] |= (uint8_t)(q2 << ((k & 3) * 2));
                    const int p = (int)((k >> 1) & 15); // bit 0..15 of this 32-tile's half
                    const size_t hb = (size_t)(k >> 5) * 4 + ((k & 1) ? 2 : 0) + (size_t)(p >> 3);
                    hrow[hb] |= (uint8_t)(hi << (p & 7));
                }
            }
        }
    }
    out.K = K;
    out.N = N;
    out.ng = ng;
    return true;
}

bool q3_supported(uint32_t ggml_type) {
    return ggml_type == 11; // Q3_K
}

bool q3_pack(uint32_t ggml_type, const void * src, int K, int N, q3t & out) {
    if (!src || !q3_supported(ggml_type) || K <= 0 || N <= 0 || (K % QK_K) != 0) {
        return false;
    }
    return pack_q3_K(src, K, N, out);
}

bool w4_pack(uint32_t ggml_type, const void * src, int K, int N, w4t & out) {
    if (!src || K <= 0 || N <= 0) {
        return false;
    }
    switch (ggml_type) {
    case 12:
        // PF_W4_GROUP > 32 widens the grid beyond the K-quant's native per-32
        // (step, offset) pair, so the only way to build it is a re-quantization
        // of the dequantized row - the same generic pack PF_W4_ALL uses.
        if (w4_group() != kW4Group) {
            return pack_generic(ggml_type, src, K, N, out, true);
        }
        return pack_q4_K(src, K, N, out);
    case 13:
        // PF_W4_K5 (see w4_supported): Q5_K onto the u4 grid, nothing else.
        return pack_generic(ggml_type, src, K, N, out, w4_k5_only());
    default:
        return pack_generic(ggml_type, src, K, N, out, false);
    }
}

// The lossy generic pack for one explicitly chosen tensor, skipping the
// PF_W4_ALL gate: the MTP draft's LM head (PF_MTP_HEAD_W4) is read once per
// drafted token, so 0.625 B/weight instead of int8's 1.0625 is the draft's
// dominant cost - and the draft only needs its argmax.
bool w4_pack_any(uint32_t ggml_type, const void * src, int K, int N, w4t & out) {
    if (!src || K <= 0 || N <= 0) {
        return false;
    }
    return pack_generic(ggml_type, src, K, N, out, true);
}

// Same generic layout/bytes as w4_pack_any, with a least-squares affine fit
// per group instead of min/max (PF_Q4_U4_ALL_LS).  Slightly slower packing,
// lower weight error on Q5_K/Q6_K; Q4_K native and cb4 are unaffected.
bool w4_pack_any_ls(uint32_t ggml_type, const void * src, int K, int N, w4t & out) {
    if (!src || K <= 0 || N <= 0) {
        return false;
    }
    return pack_generic_impl(ggml_type, src, K, N, out, true, true);
}

// The 2-bit draft store (see w2t).  Same per-32 group (min, step) fit as
// pack_generic with 4 levels instead of 16, and the nibble plane replaced by a
// 2-bit plane: 8 data bytes + 2 f16 per 32 weights = 0.375 B/weight.
bool w2_pack_any(uint32_t ggml_type, const void * src, int K, int N, w2t & out) {
    if (!src || K <= 0 || N <= 0 || (K % kW4Group) != 0) {
        return false;
    }
    const size_t row_bytes = quant_row_bytes(ggml_type, K);
    if (row_bytes == 0) {
        return false;
    }
    const int ng = K / kW4Group;
    out.vals.assign((size_t)N * K / 4, 0);
    out.scale.assign((size_t)ng * N, 0);
    out.off.assign((size_t)ng * N, 0);
    std::vector<float> row((size_t)K);
    double num = 0.0, den = 0.0;
    for (int n = 0; n < N; n++) {
        dequantize_row(ggml_type, (const char *)src + (size_t)n * row_bytes, row.data(), K);
        for (int g = 0; g < ng; g++) {
            const float * w = row.data() + (size_t)g * kW4Group;
            float mn = w[0], mx = w[0];
            for (int j = 1; j < kW4Group; j++) {
                mn = std::min(mn, w[j]);
                mx = std::max(mx, w[j]);
            }
            float step = (mx - mn) / 3.0f;
            if (!(step > 0.f)) {
                step = 1.f;
            }
            const float inv = 1.0f / step;
            out.scale[(size_t)g * N + n] = ggml_float_to_half(step);
            out.off[(size_t)g * N + n] = ggml_float_to_half(mn);
            const size_t base = (size_t)n * (K / 4) + (size_t)g * 8;
            for (int j = 0; j < kW4Group; j++) {
                int q = (int)std::lround((w[j] - mn) * inv);
                q = std::max(0, std::min(3, q));
                const size_t ia = base + (size_t)(j >> 2);
                out.vals[ia] |= (uint8_t)(q << ((j & 3) * 2));
                const double d = (double)(mn + step * q) - (double)w[j];
                num += d * d;
                den += (double)w[j] * w[j];
            }
        }
    }
    out.rel_l2 = den > 0.0 ? std::sqrt(num / den) : 0.0;
    out.K = K;
    out.N = N;
    return true;
}

bool q20_supported(uint32_t ggml_type) {
    return ggml_type == 42; // Q2_0
}

bool q20_enabled() {
    static const bool on = [] {
        const char * e = si::env::str("PF_Q20_NATIVE");
        return e && atoi(e) != 0;
    }();
    return on;
}

// Q2_0's qs[] byte order is exactly w2t's 2-bit plane order, so this is a copy
// of the code bytes plus a duplication of each block's f16 d into the step and
// offset planes of its two 32-value groups.  No min/max fit, no rounding: the
// reconstructed step*code + off is bit-identical to dequantize_row(42, ...).
bool q20_pack(const void * src, int K, int N, w2t & out) {
    if (!src || K <= 0 || N <= 0 || (K % QK2_0) != 0) {
        return false;
    }
    const size_t row_bytes = quant_row_bytes(42, K);
    if (row_bytes == 0) {
        return false;
    }
    out.vals.assign((size_t)N * (K / 4), 0);
    out.scale.assign((size_t)(K / kW4Group) * N, 0);
    out.off.assign((size_t)(K / kW4Group) * N, 0);
    for (int n = 0; n < N; n++) {
        const char * row = (const char *)src + (size_t)n * row_bytes;
        for (int b = 0; b < K / QK2_0; b++) {
            const block_q2_0 * blk = (const block_q2_0 *)(row + (size_t)b * sizeof(block_q2_0));
            const uint16_t d = blk->d;
            const int g0 = (b * QK2_0) / kW4Group;
            const int g1 = g0 + 1;
            // Negating an f16 is a sign-bit flip, so -d is exact.  Storing the
            // raw bits avoids any float->half rounding on the offset plane.
            out.scale[(size_t)g0 * N + n] = d;
            out.off[(size_t)g0 * N + n] = (uint16_t)(d ^ 0x8000u);
            out.scale[(size_t)g1 * N + n] = d;
            out.off[(size_t)g1 * N + n] = (uint16_t)(d ^ 0x8000u);
            std::memcpy(out.vals.data() + (size_t)n * (K / 4) + (size_t)b * (QK2_0 / 4), blk->qs, QK2_0 / 4);
        }
    }
    out.rel_l2 = 0.0;
    out.K = K;
    out.N = N;
    return true;
}

static uint64_t g_bf16_rejects = 0;

uint64_t bf16_reject_count() {
    return g_bf16_rejects;
}

bool bf16_supported(uint32_t ggml_type) {
    return ggml_type == 30; // BF16
}

bool bf16_enabled() {
    static const bool on = [] {
        const char * e = si::env::str("PF_BF16_NATIVE");
        return e && atoi(e) != 0;
    }();
    return on;
}

// bf16 has fewer significant mantissa bits than f16; the only way the f16
// store can lose a value is an exponent outside f16's range (or a NaN/Inf
// encoding whose bits do not survive the round-trip).  Check every value of
// the tensor before committing to the store: one rejection keeps the whole
// tensor on the int8 conversion path rather than silently degrading it.
bool bf16_pack(const void * src, int K, int N, bf16t & out) {
    if (!src || !bf16_supported(30) || K <= 0 || N <= 0) {
        return false;
    }
    const size_t row_bytes = quant_row_bytes(30, K);
    if (row_bytes == 0) {
        return false;
    }
    std::vector<uint16_t> vals((size_t)N * K);
    for (int n = 0; n < N; n++) {
        const uint16_t * row = (const uint16_t *)((const char *)src + (size_t)n * row_bytes);
        for (int k = 0; k < K; k++) {
            const uint16_t v = row[k];
            const float f = ggml_bf16_to_float(v);
            const uint16_t h = ggml_float_to_half(f);
            const float back = ggml_half_to_float(h);
            uint32_t a = 0, b = 0;
            std::memcpy(&a, &f, 4);
            std::memcpy(&b, &back, 4);
            if (a != b) {
                ++g_bf16_rejects;
                return false; // leave `out` untouched
            }
            vals[(size_t)n * K + k] = h;
        }
    }
    out.vals = std::move(vals);
    out.K = K;
    out.N = N;
    return true;
}

} // namespace si
