#pragma once
// ---------------------------------------------------------------------------
// Plain native-width weight packing (w4) for the 4-bit prefill path.
//
// The GGUF K-quant types already store every weight on a per-32-group uniform
// grid,  w = step_g * q - offset_g,  with q at the type's native bit width and
// (step_g, offset_g) = (d*sc_j, dmin*m_j) read straight from the super-block.
// Measured against the model's own dequantized values (relative L2, per row):
//
//     int8 per-row (the previous conversion)    0.98 %
//     u4 with per-group min/max recomputed      4.39 %
//     u4 with the native (step, offset)         0.077 %   (f16 metadata)
//     u4 with the native (step, offset)         0         (f32 metadata)
//
// So keeping (q, step_g, offset_g) is both *lossless* and 1.6x smaller than
// int8: it is the weight representation for the 4-bit path.  The only error is
// the f16 rounding of the metadata, and it replaces ~1% of re-quantization
// error that the int8 conversion *adds*, so 4-bit is strictly more accurate.
//
// Layout (consumed by oneDNN as weights {K,N} format_tag::ba + grouped scales):
//     vals [((size_t)n * K + k) >> 1]  nibble (k & 1)     u4, K inner, lo first
//     scale[g * N + n]                 f16 step           (oneDNN grouped scales)
//     off  [g * N + n]                 f16 offset         (correction coeff)
// with g = k / 32.  Two separate f16 planes, because oneDNN's grouped-scale
// memory must be a contiguous f16 tensor in exactly that order (validated),
// and the correction reads the offset plane as a {NG,N} f16 matrix.
// Total K*N/2 + (K/32)*N*4 bytes, versus K*N for int8.
//
// The prefill matmul is
//     out = oneDNN(u4 weights, grouped f16 scales = step)  +  correction
//     correction[m][n] = sum_g offset[n][g] * XS[m][g]
// where XS[m][g] = sum_{k in g} x[m][k] is the activation group sum: the
// zero-point moves into a small M x (K/32) x N term instead of needing
// oneDNN's grouped zero-points (whose layout did not validate).  Since
// w = offset + step*q, the correction coefficient is exactly offset, so it
// needs no metadata beyond the same f16 offset the packing already stores.
// ---------------------------------------------------------------------------
#include "quant.h"

#include <cstdint>
#include <vector>

namespace si {

constexpr int kW4Group = 32;

// PF_W4_GROUP=32|64|128: the u4 store's scale/offset group width.  Group 32 is
// the native K-quant grid, so it is the only lossless setting; 64/128
// re-quantize the nibbles onto a wider grid and cut the two f16 metadata planes
// from 4 B per 32 weights to 4 B per 64/128, i.e. 0.625 -> 0.5625 -> 0.53125
// B/weight.  On this card the decode GEMV is bandwidth-bound at ~90% of the
// measured read ceiling, so that byte cut is the whole win - it is the same
// trade OpenVINO's int4 MatMul makes (0.539 B/w at group 128).  It is
// process-wide because the packed planes and every consumer (oneDNN's grouped
// scales, the decode GEMVs, the expert bank's plane stride) have to agree.
int w4_group();       // 32, 64 or 128
int w4_group_shift(); // log2(w4_group() / 32): 0, 1 or 2

struct w4t {
    std::vector<uint8_t> vals;   // [N][K] u4, K inner, low nibble first
    std::vector<uint16_t> scale; // [K/G][N] f16 step
    std::vector<uint16_t> off;   // [K/G][N] f16 offset
    int K = 0;
    int N = 0;
    int bits = 4;
    int G = kW4Group; // scale/offset group width this store was packed with
    bool ok() const {
        return !vals.empty() && !scale.empty() && !off.empty();
    }
};

// True when this ggml type has a native-width linear grid here.
bool w4_supported(uint32_t ggml_type);
bool w4_k5_only(); // PF_W4_K5: Q5_K alone onto the u4 grid (0.75 -> 0.625 B/w)

// PF_W4_ALL=1 re-quantizes every convertible type onto the same 4-bit grid
// instead of keeping int8.  u4 is 0.625 B/weight against int8's 1.0625, so a 27B
// decode reads 16.3 GB/token instead of 24.5 - but only Q4_K has a native 4-bit
// grid, so the other types lose their native resolution (measured ~4% relative
// L2 on the weights, against 0.98% for the int8 conversion).  Off by default.
bool w4_all_enabled();

// PF_W4_ALL_ONLY=<token>[,<token>...]: a per-tensor allow-list for the generic
// (lossy) 4-bit conversion.  A token is a tensor class the engine assigns at the
// conversion site ("ffn_gate", "ffn_up", "ffn_down", "qkv", "z", "ssm_out",
// "q", "k", "v", "o", "head", "ssm_beta", "ssm_alpha") and may be qualified to
// one layer as "blk.<il>.<class>" (or "<il>:<class>").  "all" selects every
// class the caller classifies.  When the variable is unset no filtering happens
// (PF_W4_ALL keeps its documented behaviour); when it is set, only the listed
// classes are packed to u4 and everything else keeps its int8 store - so a
// mixed map (e.g. OVMS's U4-dense/I8-head layout) can be reproduced.  Also
// enables the generic pack for a listed class without PF_W4_ALL.  Off by
// default.
bool w4_only_set();
bool w4_only_allows(const char * cls, int layer);

// Pack one GGUF tensor at its native width.  Returns false (and leaves `out`
// untouched) for unsupported types, which keep the int8 conversion.
bool w4_pack(uint32_t ggml_type, const void * src, int K, int N, w4t & out);

// The same generic (lossy) pack as the PF_W4_ALL path, for one explicitly
// chosen tensor and without that gate: the MTP draft's LM head.
bool w4_pack_any(uint32_t ggml_type, const void * src, int K, int N, w4t & out);
bool w4_pack_any_ls(uint32_t ggml_type, const void * src, int K, int N, w4t & out);

// ---- native-width 5-bit (Q5_K) ---------------------------------------------
// Q5_K sits on a 5-bit grid,  q5 = lo4 | (hi1 << 4),  w = d*sc*q5 - dmin*m  per
// 32-group.  Keeping the fifth bit in its own plane - rather than re-quantizing
// onto the 4-bit grid - keeps the *native* values exactly (no Q5_K tensor loses
// resolution) and reads 0.75 B/weight against the int8 conversion's 1.125.
// Q5_K is 35% of this model's weights, so that is the single largest per-token
// byte saving available, and it applies to every Q5_K tensor (attn_qkv,
// attn_gate, ssm_out, ffn gate/up/down).
//
// Layout: `vals` is the same interleaved nibble plane the u4 path builds (byte k
// holds elements 2k low-nibble / 2k+1 high-nibble), so the decode GEMV's
// even/odd activation split is reused unchanged; `hi` carries the fifth bit in
// the *element order of the split planes* so that one nibble of an expanded
// mask word covers exactly the four elements of one dp4a operand:
//   per 32-group 4 bytes, bits 0-15 = even elements 2i -> bit i,
//   bits 16-31 = odd elements 2i+1 -> bit i.
// The kernel recombines with a single OR (exact: lo4 < 16, so OR is +) and stays
// purely bandwidth-bound - measured at the card's ~405 GB/s read ceiling, where
// the int8 GEMV runs at 92% of it.
struct k5t {
    std::vector<uint8_t> vals;   // [N][K/2] nibbles, interleaved (u4 layout)
    std::vector<uint8_t> hi;     // [N][K/8] fifth bit, 4 bytes per 32-group
    std::vector<uint16_t> scale; // [ng][N] f16 step = d*sc
    std::vector<uint16_t> off;   // [ng][N] f16 additive constant = -dmin*m
    int K = 0;
    int N = 0;
    bool ok() const {
        return !vals.empty() && !hi.empty() && !scale.empty() && !off.empty();
    }
};

bool k5_supported(uint32_t ggml_type); // Q5_K (13)
bool k5_pack(uint32_t ggml_type, const void * src, int K, int N, k5t & out);

// ---- native-width 3-bit (Q3_K) ---------------------------------------------
// Q3_K sits on a 3-bit grid.  A 256-element super-block holds *sixteen*
// 16-element scale sub-blocks (the reference dequantizer reads a fresh dl for
// each half of a 32-value pair); sub-block g uses dl = d*(s_g - 32) (s_g
// unpacked from the 12 packed 6-bit scale bytes) and each element is
//   q_u = q2 | (hmask_bit << 2)   in [0,7],   w = dl * (q_u - 4).
// q2 is the 2-bit value from qs[] and the high bit is the corresponding bit of
// hmask[] (a *set* bit selects the positive half [0,3], a clear bit the negative
// half [-4,-1], exactly as the reference dequantizer's
// q2 - (hmask & m ? 0 : 4) does).  Keeping all three bits keeps the native
// integer levels exactly; the only error against the fp32 dequantization is the
// f16 rounding of (dl, off), the same metadata class as k5t and w4t.
//
// 0.375 B/weight of planes (0.25 data + 0.125 high bit) plus 4 B of f16
// metadata per 16 weights = 0.625 B/weight, against the int8 conversion's
// 1.0625.  Note the scale/off planes are [ng][N] with ng = K/16, not K/32:
// Q3_K has two distinct scales per 32 elements, so a K/32 plane would have to
// merge them and would lose the native values (the same f16-only error claim
// as k5t/w4t would no longer hold).  A
// decode GEMV reads the two planes and expands q_u with one 16-entry bit-spread
// LUT per dp4a operand - the 8 levels are the integer dot of q_u, with the -4
// moved into the `off` plane so no per-element sign fixup is needed.
//
// Layout: `vals` holds four consecutive 2-bit elements per byte (element k at
// bits (k&3)*2 of byte k>>2, low field first), so one 8-byte load covers a whole
// 32-group.  `hi` carries the high bit in the *split-plane element order* of
// k5t::hi (4 bytes per 32-group: bits 0-15 = even elements 2i -> bit i, bits
// 16-31 = odd elements 2i+1 -> bit i), so one LUT nibble covers the four
// elements of one dp4a operand.  Both planes are reordered from Q3_K's native
// split-half/n-bit layout at pack time.
struct q3t {
    std::vector<uint8_t> vals;   // [N][K/4] 2-bit low plane, 4 elements per byte
    std::vector<uint8_t> hi;     // [N][K/8] high bit, 4 bytes per 32-group (k5t order)
    std::vector<uint16_t> scale; // [ng][N] f16 dl = d*(s-32), ng = K/16
    std::vector<uint16_t> off;   // [ng][N] f16 -4*dl, ng = K/16
    int K = 0;
    int N = 0;
    int ng = 0;
    static_assert(sizeof(uint16_t) == 2, "f16 metadata planes are 16-bit");
    static_assert(QK_K == 256 && QK_K % 16 == 0 && QK_K / 16 == 16, "Q3_K: 16 sub-blocks of 16 elements");
    bool ok() const {
        return !vals.empty() && !hi.empty() && !scale.empty() && !off.empty();
    }
};

bool q3_supported(uint32_t ggml_type); // Q3_K (11)
bool q3_pack(uint32_t ggml_type, const void * src, int K, int N, q3t & out);

// ---- codebook 4-bit (IQ4_XS / IQ4_NL) --------------------------------------
// These types are NOT a linear 4-bit grid: their values are
//   w = scale[row][k/32] * kvalues_iq4nl[q],  q a 4-bit index
// with the 16-entry int8 table `kvalues_iq4nl` (common/quant.h).  Storing the
// index plane plus the per-32 f16 scale keeps the *native* values exactly (no
// re-quantization), needs 0.5625 B/weight instead of the int8 conversion's
// 1.0625, and - because oneDNN only knows linear u4 or s8 weights - lets prefill
// expand the indices to int8 through the same table.
//
// The index plane is stored in the same *interleaved* order as the u4/k5 nibble
// planes (byte k = elements 2k low-nibble / 2k+1 high-nibble) rather than the
// native split order: that lets one 256-entry uint16 lookup produce the two
// codebook values of a dp4a half-word, which halves the LUT loads per group
// (the kernel is instruction-bound, not bandwidth-bound, at 49-67% of the read
// ceiling).  cb4_pack permutes the native nibbles and nothing else.
struct cb4t {
    std::vector<uint8_t> idx;    // N*K/2 nibble indices, interleaved
    std::vector<uint16_t> scale; // ng*N f16 per-32 scale, [g][n]
    int K = 0, N = 0;
};
bool cb4_supported(uint32_t ggml_type); // IQ4_XS (23) / IQ4_NL (20)
bool cb4_pack(uint32_t ggml_type, const void * src, int K, int N, cb4t & out);

// ---- low-bit draft store (2-bit) -------------------------------------------
// The MTP draft reads the whole LM head once per drafted token - 795 MB of u4
// at 0.625 B/weight, and 1.35 GB on the int8 conversion - which is ~60% of the
// draft's bytes and 27% of the whole speculative cycle.  The draft only needs
// that head's *argmax*, and its weights are already re-quantized (the u4 copy
// is a lossy per-32 4-bit grid with 0.077% relative L2, against the exact int8
// conversion's 0.98% - and switching between them moves the acceptance by 0.02,
// see PF_MTP_HEAD_W4 in AGENTS.md).  A 2-bit grid is the same trade one step
// further: 0.25 B/weight of data + 4 B of f16 (step, offset) per 32-group =
// 0.375 B/weight, 40% less than u4.
//
// Layout (K inner, element k at byte k>>2, bits (k&3)*2, low field first) is
// chosen so the *contiguous* per-32-group int8 activation applies directly -
// no even/odd deinterleave planes like the u4 path needs - at the cost of a
// 3-shift/3-and expansion per 4 weights, which is far below the issue budget
// (the kernel stays bandwidth bound).
struct w2t {
    std::vector<uint8_t> vals;   // [N][K/4] 2-bit, K inner
    std::vector<uint16_t> scale; // [K/32][N] f16 step
    std::vector<uint16_t> off;   // [K/32][N] f16 offset (= group min)
    int K = 0;
    int N = 0;
    // relative L2 the 2-bit fit introduces against the dequantized source.
    // This is the number that decides whether the store is usable at all: the
    // head's argmax has to survive it (compare the u4 copy's 0.077% and the
    // int8 conversion's 0.98%, which measure as acceptance-neutral).
    double rel_l2 = 0.0;
    bool ok() const {
        return !vals.empty() && !scale.empty() && !off.empty();
    }
};

// Re-quantize any GGUF tensor onto the 2-bit per-32 grid.  Returns false for
// shapes the store cannot hold (K not a multiple of 32).
bool w2_pack_any(uint32_t ggml_type, const void * src, int K, int N, w2t & out);

// ---- exact Q2_0 store (type 42) -------------------------------------------
// Q2_0 is ALREADY a 2-bit grid: one f16 scale d per 64 values, code 0..3 with
// value = d*(code-1).  w2t can hold it with no re-quantization at all: the code
// plane is Q2_0's native qs[] byte order (element k at bits (k&3)*2 of byte
// k>>2, low field first), and the per-32 step/off planes store d / -d with the
// 64-value block's scale duplicated into its two 32-value groups.  Reconstruct
// step*code + off in f32 is then bit-identical to dequantize_row(42, ...).
// K must be a multiple of 64 (one Q2_0 block); the store keeps 0.375 B/weight.
// Off by default: PF_Q20_NATIVE=1 routes type 42 through this pack instead of
// the lossy generic w2_pack_any, leaving current behavior unchanged.
bool q20_supported(uint32_t ggml_type); // Q2_0 (42)
bool q20_enabled();                     // PF_Q20_NATIVE, default false
bool q20_pack(const void * src, int K, int N, w2t & out);

// ---- exact-when-possible BF16 store (type 30) -----------------------------
// bf16 is the top half of an f32, so a bf16 value has 8 significant mantissa
// bits - fewer than f16's 11 - and converts to f16 *exactly* as long as its
// exponent fits f16's range.  bf16_pack checks the round-trip
// ggml_float_to_half(ggml_bf16_to_float(v)) -> f32 bit-for-bit; if any value in
// the tensor fails it returns false and the caller keeps the int8 conversion.
// On success the store is a plain f16 [N][K] plane (2 B/weight), decoded in the
// M=1 GEMV by a bit-shift f16->f32 conversion (fast_h2f).
// Off by default: PF_BF16_NATIVE=1 enables the store; PF_BF16_INFO=1 logs the
// number of tensors rejected for an inexact round-trip.
struct bf16t {
    std::vector<uint16_t> vals; // [N][K] bit-exact f16 images of the bf16 values
    int K = 0;
    int N = 0;
    bool ok() const { return !vals.empty(); }
};

bool bf16_supported(uint32_t ggml_type); // BF16 (30)
bool bf16_enabled();                     // PF_BF16_NATIVE, default false
bool bf16_pack(const void * src, int K, int N, bf16t & out);
// Number of tensors bf16_pack rejected because an f16 round-trip was inexact.
uint64_t bf16_reject_count();

} // namespace si
