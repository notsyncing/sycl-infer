#pragma once
// ---------------------------------------------------------------------------
// oneDNN GPU int8 matmul for the M-tiled (chunk-batched, mode 2) prefill
// GEMMs, on by default; PF_GEMM_DNNL=0 disables it (the dp4a path runs and no
// allocation happens).
//
// Weight conversion: each GGUF K-quant tensor (Q4_K/Q5_K/Q6_K) is dequantized
// row by row and re-quantized to row-major int8 [N][K] with one symmetric
// scale per output row (the oneDNN "ba" weight layout, which the GPU int8
// matmul reads at full speed).  Activations are quantized per row too, once
// per call and shared by all tensors of that call (the ffn_down input is
// silu(gate)*up, applied during quantization).
//
// The matmul itself is a plain dnnl::matmul (src [M,K] s8, weights [K,N] s8
// in "ba" order, dst [M,N] s32) with no scales attribute: the per-row scales,
// the residual add and alpha are applied by a small elementwise epilogue
// kernel, so the integer accumulation stays exact.
// ---------------------------------------------------------------------------
#include <cstdint>
#include <memory>
#include <sycl/sycl.hpp> // IWYU pragma: keep

#include "gpu/kernels/kernels.h"

namespace si {

// true unless PF_GEMM_DNNL=0 (read once per process)
// Takes the queue so the default comes from that queue's device profile: a
// heterogeneous split can have gemm_dnnl on one card and off another.
bool dnnl_gemm_enabled(const sycl::queue & q);

// While a SYCL command graph is recording, a oneDNN primitive must not run:
// oneDNN owns its own stream and its execute() would either bypass the
// recording or invalidate the queue's state.  The engine sets this flag around
// every capture, and dnnl_capture_guard() throws from every execute() site so
// the caller can drop the graph and fall back to the direct replay instead of
// recording a pass that is silently missing work.
void dnnl_set_capturing(bool on);
void dnnl_capture_guard();

// The per-32-group activation quantizer quantize() uses, WITHOUT the even/odd
// split planes: xq [M][K] int8, asa [M][K/32] f16 and xs [M][K/32] f32.  The
// expert-bank decode's grouped u4 GEMV consumes the contiguous form, and it
// has to see the same bytes quantize() would have produced, so it calls this
// rather than a second (and subtly different) quantizer.  Pure kernel
// launches: no host read, no wait, recordable in a command graph.
void act_quant_grp_run(sycl::queue & q, const float * x, int x_stride, int M, int K, int8_t * xq, uint16_t * asa,
                       float * xs);

// What quantize() produced, and what every GEMM entry point requires.
//
// This used to be an implicit protocol on the object: a bool plus the (M, K)
// last quantized, which each of ~8 entry points re-checked.  That is exactly the
// shape that goes wrong silently - the u4/k5/cb4 paths read `split_valid` to
// decide whether the even/odd k planes in the scratch are the operands they
// expect, and a missing guard there corrupted the 0.8B multi-device decode
// (gen0/gen1/ref 220/220/567 against 248068/271/271) while every single-device
// test passed.  Mismatching M and K is only *half* detectable that way: a view
// that went stale because something else quantized in between is not detectable,
// and the caller cannot tell which one it is holding.
//
// So quantize() hands back an opaque view carrying the geometry and a generation
// counter, and each entry point takes it.  A GEMM without an activation is now a
// signature that does not compile, and a stale one fails a single integer
// compare instead of being silently believed.
struct act_view {
    int m = 0, k = 0;
    bool split = false; // the even/odd k planes are present
    unsigned gen = 0;   // 0 = invalid; otherwise which quantize() produced it
    bool valid() const {
        return gen != 0;
    }
};

struct dnnl_gemm {
    // `cap_m` / `cap_k` <= 0 keep the prefill-capacity scratch (kMaxB*kMaxT
    // rows, kActMaxK) that the seg_plan prefill and the MTP verify need.  A
    // smaller pair is a decode-only instance: its row scratch covers just the
    // rows it quantizes, and the k5/cb4 prefill expansion scratch is not
    // allocated - gemm()'s M > 1 branches then return false instead of
    // reading it.  DeepSeek-V4.1-Flash's model-owned walk is per-token M=1, so
    // the full-size scratch would be 360 MB of dead VRAM per card.
    explicit dnnl_gemm(sycl::queue & q, int cap_m = 0, int cap_k = 0);
    ~dnnl_gemm();
    dnnl_gemm(const dnnl_gemm &) = delete;
    dnnl_gemm & operator=(const dnnl_gemm &) = delete;

    // Convert one tensor.  `key` is the w8t.vals pointer of the matching SIn
    // copy (the DNNL path keys its cache by it); `host_data` is the mapped GGUF
    // tensor.  Returns false for unsupported types/shapes.
    //
    // float16 / float32 / bfloat16 sources are accepted (the vision mmproj
    // stores its linears in those); `eager` false skips the prefill primitive
    // ladder, so a caller that uses a fixed set of shapes (the vision tower's
    // M chunks) pays only for the shapes it asks for.
    // `lazy` is the same trade for a text partition that *does* prefill: the
    // ladder is skipped and gemm() creates each M's primitive on its first
    // call, except M=1, which is primed here because the 1-row decode is
    // recorded into a command graph (a primitive must not be built while
    // recording).  Measured on MinerU's multi-device partition: the page uses
    // M=1 (decode graph) and one large prefill M, so a ladder of 32 shapes per
    // tensor is almost entirely unused.
    bool add_weight(const void * key, const void * host_data, uint32_t ggml_type, int K, int N, bool eager = true,
                    bool lazy = false);
    bool has_weight(const void * key) const;
    // What table currently backs `key`, so callers (qwen4exp PP/shared path
    // gates and similar) do not have to infer native availability from
    // PF_DENSE_NATIVE, the GGUF type or internal map layout:
    //   native_width    - stored in the tensor's native GGUF width/grid:
    //                     Q8_0 values+per-32 f16 scales verbatim, raw
    //                     BF16/F32/F16/Q2_0/IQ3_S block planes, native Q4_K/
    //                     Q4_0/Q4_1 u4 grid, Q5_K/Q5_0/Q5_1 k5, Q6_K, Q3_K,
    //                     IQ4_XS/IQ4_NL codebook.  No dense int8 conversion
    //                     copy exists for this key.
    //   int8_converted  - legacy grouped-int8 conversion store (the old oneDNN
    //                     int8 path; lossy for non-Q8 types; used when
    //                     dense_native is off or native packing was rejected).
    //   other_converted - a non-native re-encoded store (generic 2-bit/u4
    //                     draft packs that are not an exact GGUF grid).
    //   none            - key is not registered.
    enum class weight_store_kind { none = 0, native_width = 1, int8_converted = 2, other_converted = 3 };
    weight_store_kind weight_kind(const void * key) const;
    // Boolean shorthand for weight_kind(key) == native_width.
    bool has_weight_native(const void * key) const;
    // F32 router matmul: out[M][N] = x[M][K] @ weight[N][K]^T (weight row-major
    // [N][K], both device USM).  Used by the MoE prefill router when a single
    // dense f32 matmul beats the tiled router kernel.  The primitive is cached
    // per (M,K,N); returns false when the shape/capture check rejects it.
    bool gemm_f32_router(const float * x, const void * weight, int M, int K, int N, float * out);

    // Same conversion, but the [N][K] matrix is assembled from `n_src` row
    // blocks: source s supplies `rows_per_src[s]` consecutive rows (its own
    // ggml type) and `srcs[s]` points at its first row.  Used by the Qwen2-VL
    // mmproj, whose q/k/v are three tensors that the kernels consume as one
    // fused [3E][E] projection: converting them directly skips building (and
    // re-reading) a 3E*E f32 copy of what is already in the file.
    bool add_weight_blocks(const void * key, const void * const * srcs, const int * rows_per_src, int n_src,
                           uint32_t ggml_type, int K, int N, bool lazy = false);

    // ---- 4-bit (u4) weights (see common/w4.h) -----------------------------
    // Native-width packing of a Q4_K tensor: u4 values [N][K] plus per-32-group
    // f16 step/offset planes.  Lossless within the f16 metadata (0.077% error
    // vs the int8 conversion's 0.98%) at 0.625 bytes/weight instead of 1.0.
    // The matmul keeps oneDNN's grouped f16 weight scales (= step) and moves
    // the offset (zero-point) into a separate correction term, because
    // oneDNN's grouped zero-point descriptors do not validate.
    // any_type: pack a type with no native 4-bit grid (the draft LM head).
    // gemv_only: skip the prefill primitive ladder - the consumer is the M=1
    // u4 GEMV only (the MTP draft layer, which never prefills).
    // cls/layer: the tensor class (see si::w4_only_allows) for the
    // PF_W4_ALL_ONLY allow-list.  Unclassified call sites pass nullptr.
    // lazy: skip the prefill ladder but stay usable for prefill - gemm_w4()
    // creates a missing shape's primitive on its first call; the M=1 primitive
    // is still created here so a 1-row command-graph capture never builds one
    // mid-recording.
    bool add_weight_w4(const void * key, const void * host_data, uint32_t ggml_type, int K, int N,
                       bool any_type = false, bool gemv_only = false, float scale_mul = 1.0f,
                       const char * cls = nullptr, int layer = -1, bool lazy = false);
    // Register a u4 store that *already lives in device memory* (the routed
    // experts' resident bank): no pack, no copy, three memory objects that wrap
    // `dev_vals` ([N][K/2] u4), `dev_scale` and `dev_off` ([K/32][N] f16).  The
    // caller owns the storage (one expert is a `plane`-byte slice of the bank,
    // see the layout in common/w4.h); this only makes the store addressable by
    // `gemm_w4`/`w4_planes`.  Returns false when the shape cannot be served.
    bool add_weight_w4_dev(const void * key, const void * dev_vals, const void * dev_scale, const void * dev_off,
                           int K, int N);
    bool has_weight_w4(const void * key) const;
    // Register a device-resident per-32-group int8 store (values [N][K] int8,
    // step [K/32][N] f16).  Same bytes add_weight() would have produced, so
    // gemm()'s int8 branch is the consumer; used by the routed down bank.
    bool add_weight_i8_dev(const void * key, const void * dev_vals, const void * dev_scales, const void * dev_off,
                           int K, int N);
    // the u4 store's device planes (values, per-(g,n) f16 step, per-(g,n) f16
    // offset).  For consumers that read single rows rather than run a GEMM - the
    // DFlash2 candidate selector gathers one row per candidate token.
    bool w4_planes(const void * key, const uint8_t ** vals, const uint16_t ** scales, const uint16_t ** offs, int * K,
                   int * N) const;

    // ---- batched u4 expert GEMM (grouped gate+up bank) --------------------
    // Skew-robust bucketed dispatch: oneDNN runs one batched [B,M,K] x
    // [B,K,2N] u4 matmul per fixed (B,M) shape with grouped f16 scales over
    // pooled src/scale/dst buffers; the f16 offset correction and
    // silu(gate)*up are a custom kernel reading the bank's own off plane.
    // A direct shape reads the bank's value planes in place (w_stride =
    // plane_bytes, B = n_expert, M = direct rows); a reordered heavy-expert
    // shape reads copied value planes (w_stride = N2*(K/2)) and separate
    // contiguous step scales (wsc).  The heavy bucket table and pool limits
    // live here so the dispatcher and the pool agree.
    struct u4_batch_bucket {
        int M;
        int Bcap;
    };
    static inline constexpr u4_batch_bucket kU4BatchHeavyBuckets[] = {
        {16, 64}, {32, 64}, {64, 16}, {128, 8},
        {256, 8}, {512, 4}, {1024, 2}, {2048, 1}};
    static inline constexpr int kU4BatchHeavyBucketCount = sizeof(kU4BatchHeavyBuckets) / sizeof(kU4BatchHeavyBuckets[0]);
    static inline constexpr int kU4BatchMaxB = 64;
    static inline constexpr int kU4BatchMaxRows = 2048;
    static inline constexpr int kU4BatchDirectMaxM = 128;

    struct u4_batch_bufs {
        int B = 0, M = 0, K = 0, N2 = 0, ng = 0;
        size_t w_stride = 0;         // bytes between batch weight values planes
        int8_t * src = nullptr;      // [B,M,K] s8
        uint16_t * ssc = nullptr;    // [B,M,ng] f16 source scales
        uint16_t * xsr = nullptr;    // [B,M,ng] f16 correction source
        uint16_t * wsc = nullptr;    // [B,ng,N2] f16 weight step planes
        uint8_t * wvals = nullptr;   // pooled copied value planes [B, N2*(K/2)]
        float * dst = nullptr;       // [B,M,N2] f32 gate|up
        int32_t * prow = nullptr;    // [B,M] pair id or -1
        int32_t * meta_e = nullptr;      // [meta_cap] expert id or -1
        int32_t * meta_start = nullptr;  // [meta_cap] CSR pair start
        int32_t * meta_count = nullptr;  // [meta_cap] row count
        int32_t * h_meta_e = nullptr;      // persistent host staging buffers
        int32_t * h_meta_start = nullptr;
        int32_t * h_meta_count = nullptr;
        int meta_cap = 0;
    };
    // Allocate the shared per-device pool once for geometry (K,N2) and the
    // direct batch width n_expert; false leaves the caller on grouped DP4A.
    bool u4_batch_prepare(int n_expert, int K, int N2);
    // Return pooled buffer handles for one (B,M,w_stride) shape (creates and
    // caches the oneDNN primitive lazily).
    bool u4_batch_acquire(int B, int M, int K, int N2, size_t w_stride, u4_batch_bufs & out);
    // Execute the cached batched matmul reading `wbase` (the bank or b.wvals).
    bool gemm_w4_batch(const void * wbase, const u4_batch_bufs & b);

    // ---- 2-bit draft store (see common/w4.h) ------------------------------
    // 0.375 B/weight against the u4 draft copy's 0.625 and the int8
    // conversion's 1.0625.  Only the M=1 GEMV consumes it (the MTP draft's LM
    // head, read once per drafted token), so there is no prefill primitive and
    // no oneDNN memory object - just the three planes plus a GEMV entry point.
    bool add_weight_w2(const void * key, const void * host_data, uint32_t ggml_type, int K, int N);
    bool has_weight_w2(const void * key) const;
    // Type 42 (Q2_0) does not need re-quantization: with PF_Q20_NATIVE=1
    // add_weight_w2 stores its native 2-bit codes + d/-d planes exactly
    // (q20_pack).  The store is still a w2t, so has_weight_w2/gemm_w2 consume
    // it; this name is the explicit capability query for callers that want to
    // distinguish the exact Q2_0 store from a generic 2-bit re-quantization.
    bool has_weight_q20(const void * key) const;
    // Same contract as gemm_w4 but on the 2-bit store and M == 1 only.
    bool gemm_w2(const act_view & v, const void * key, const float * residual, float alpha, int M, int K, float * out, int out_stride);

    // ---- exact-when-possible BF16 store (type 30, see common/w4.h) ---------
    // bf16 values that survive an f16 round-trip bit-for-bit are held as a
    // plain f16 [N][K] plane (2 B/weight).  A tensor with any out-of-range
    // value is rejected and keeps the int8 conversion.  Off by default
    // (PF_BF16_NATIVE=1); only the M=1 decode consumes this store, via
    // bf16_gemv_launch, which converts f16->f32 with a bit shift.  M>1 falls
    // back (the int8 prefill primitive).
    bool add_weight_bf16(const void * key, const void * host_data, uint32_t ggml_type, int K, int N);
    bool add_weight_bf16_rows(const void * key, const char * const * rows, int K, int N);
    bool has_weight_bf16(const void * key) const;
    // Native-width Q6_K planes (0.8203 B/weight): lo4/hi2 6-bit split,
    // per-16 int8 scales and f16 d.  Serviced by dense_q6_gemm_launch via gemm().
    bool add_weight_q6(const void * key, const void * host_data, uint32_t ggml_type, int K, int N);
    bool has_weight_q6(const void * key) const;
    // Raw native F32/F16 rows (no re-quantization), for the vision/audio mmproj.
    bool add_weight_fp(const void * key, const void * host_data, uint32_t ggml_type, int K, int N);
    bool has_weight_fp(const void * key) const;

    // ---- native-width 5-bit weights (Q5_K, see common/w4.h) ---------------
    // The 4-bit nibble plane plus a 1-bit fifth-bit plane and the same two
    // per-(g,n) f16 planes the u4 path uses: 0.75 B/weight against the int8
    // conversion's 1.125, with the native values kept exactly (no tensor is
    // re-quantized).  Decode recombines the planes in-kernel (k5_gemv_launch,
    // measured at the card's read ceiling); prefill expands q5 to int8 into the
    // shared scratch and runs the grouped-scale int8 primitive with the u4
    // offset-correction epilogue.
    bool add_weight_k5(const void * key, const void * host_data, uint32_t ggml_type, int K, int N);
    bool has_weight_k5(const void * key) const;

    // ---- native-width 3-bit weights (Q3_K, see common/w4.h) ---------------
    // A 2-bit low plane (4 elements per byte) plus one high-bit plane in k5t's
    // split order: 0.625 B/weight, keeping the native 8 integer levels (the
    // -4 offset lives in the f16 `off` plane).  Decode runs q3_gemv_launch.
    // Q3_K has one scale per 16 elements, so a bit-exact oneDNN prefill is not
    // available (its grouped weight scales are per 32); q3_expand_launch can
    // still materialize the exact integer levels for other consumers.
    bool add_weight_q3(const void * key, const void * host_data, uint32_t ggml_type, int K, int N);
    bool has_weight_q3(const void * key) const;

    // ---- codebook 4-bit weights (IQ4_XS / IQ4_NL, see common/w4.h) ---------
    // The native nibble indices plus one f16 scale per (32-value group, row):
    // 0.5625 B/weight instead of the int8 conversion's 1.0625, with the native
    // values kept exactly.  Decode expands the 16-entry table in-kernel;
    // prefill expands the indices to int8 into a reused scratch (the biggest
    // tensor, ~95 MB) and runs the ordinary int8 primitive over it.
    bool add_weight_cb4(const void * key, const void * host_data, uint32_t ggml_type, int K, int N);
    bool has_weight_cb4(const void * key) const;
    // diagnostics: total device bytes held by this instance's weight tables
    // (int8 + u4 + codebook + the codebook prefill scratch)
    size_t weight_bytes() const;
    // Same contract as gemm(); out = alpha*sx[m]*(acc4 + correction) + residual.
    bool gemm_w4(const act_view & v, const void * key, const float * residual, float alpha, int M, int K, float * out, int out_stride);
    // The same prefill GEMM, but for an activation that is *already* in the
    // grouped-scale int8 form and in the caller's CSR (pair) order, so this
    // binds xq/asa/corr straight into oneDNN memory objects - no per-tile
    // gather, no copy.  alpha == 1 and residual == null (the expert banks).
    // `corr` is the f16 xs*asa plane the offset correction consumes; `xs` is
    // only needed for the scalar-epilogue fallback.
    bool gemm_w4_csr(const void * key, const int8_t * xq, const uint16_t * asa, const float * xs,
                     const uint16_t * corr, int M, int K, float * out, int out_stride);

    // Quantize one call's activations: x is token-major [M][x_stride]; if up is
    // non-null the value is silu(x)*up (ffn_down).  The result stays valid
    // until the next quantize() call.
    // do_split also produces the even/odd k deinterleave of the grouped
    // activation (the u4 decode GEMV's operands); prefill only needs xq + asa +
    // xs, so it passes false and skips the extra stores.
    // Returns the view it produced, or an invalid one (gen == 0) on failure.
    act_view quantize(const float * x, const float * up, int x_stride, int up_stride, int M, int K,
                      bool do_split = true, bool need_sums = true);
    // The same scratch, filled by a gather of rows that are ALREADY quantized
    // (the engine's per-layer act_quant_grp_run).  Rows are the token rows
    // pair[p0+j] / top_k; a tile the per-tile quantize() would have produced is
    // byte-identical (it quantizes row by row), so any GEMM sees the same
    // operands.  split is false.  Used by the routed-expert gate/up path.
    act_view quantize_gathered(const int8_t * xq, const uint16_t * asa, const float * xs, const int32_t * pair,
                               int p0, int n, int top_k, int tile_m, int K);
    // True when `v` is still the activation sitting in the scratch buffers, i.e.
    // no quantize() has run since.  Every entry point that reads the scratch
    // checks this first and returns false (its caller then falls back) if not.
    bool view_is_current(const act_view & v) const;
    // out[m][row] = alpha * sx[m]*sw[row]*acc[m][row] + residual[m][row]
    // (acc from the oneDNN matmul of `v`'s activations).
    // Returns false and writes nothing when the tensor/shape is unsupported or
    // `v` is not the current activation.
    bool gemm(const act_view & v, const void * key, const float * residual, float alpha, int M, int K,
              float * out, int out_stride);
    // int8 counterpart of gemm_w4_csr, for the routed down bank's per-32-group
    // int8 store.  Same contract: the caller's CSR-order xq/asa/corr are bound
    // directly, so the per-expert tile costs one primitive execute.
    bool gemm_i8_csr(const void * key, const int8_t * xq, const uint16_t * asa, const float * xs,
                     const uint16_t * corr, int M, int K, float * out, int out_stride);
    // The step-scaled main matmul only (no offset correction): the caller adds
    // sum_g off[g][n]*xs[m][g] with its own grouped kernel.  Saves one oneDNN
    // execute per expert, which is comparable to the compute at this M.
    bool gemm_i8_csr_nocorr(const void * key, const int8_t * xq, const uint16_t * asa, int M, int K, float * out,
                            int out_stride);
    // Wait for queued GEMM work on both ordering domains (the queue and the
    // interop stream).  A SYCL queue wait does not cover a separate stream.
    void sync();
    // Pre-create the int8 primitives (and their offset-correction matmuls) for
    // every M bucket the routed down bank can use, so no primitive is compiled
    // between queued expert GEMMs.
    void warm_i8(int K, int N, const int * Ms, int n);

    // Execute every cached primitive once on dummy data so the first real
    // request does not pay the one-time kernel load.  Call after all weights
    // were added.  Returns the number of primitives executed.
    int warmup();

    // PF_LOAD_TIME: the registration split (host conversion / H2D / primitive
    // ladder) accumulated across add_weight*().  One line, no-op when off.
    void report_load(const char * who) const;

    // ---- diagnostics (dev checks) ----
    const int8_t * weight_data(const void * key) const;    // Register a device-side concatenation of two existing int8 weight stores
    // (rows a then b) under a private token key; returns the key or nullptr.
    // Used to run the shared expert's gate+up as one N=2*n_ff GEMM whose
    // direct_i8 output layout is the existing interleaved A.sh rows.
    const void * weight_concat_token(const void * ka, const void * kb, int K, int NA, int NB);

    const float * weight_scales(const void * key) const;
    // The grouped int8 weight's per-32-group f16 step plane ([K/32][N], the
    // layout i8_grp_gemv_launch and the MTP candidate head read); null for the
    // u4/k5/cb4 entries, which carry their own scale planes.
    const uint16_t * weight_group_scales(const void * key) const;
    // The grouped int8 store's two device planes and its geometry.  Returns
    // false (and writes nothing) when `key` is not a valid grouped-int8 weight.
    // The fused qwen4exp HC up+mix+inject kernel reads the weight bytes and
    // per-32-group scales directly instead of going through gemm_i8_quant_group.
    bool weight_i8_group_planes(const void * key, const int8_t ** w8, const uint16_t ** wsc, int * K, int * N) const;
    // PF_DNNL_EXPAND_CACHE: the per-entry [N][K] int8 expansion (k5/cb4 only),
    // null on the default path or for other store kinds.  Diagnostic only; the
    // plane stays owned by this object.  Lets a model-free test check that the
    // load-time expansion is bit-identical to the per-call one.
    const int8_t * expand_data(const void * key) const;
    // One launch for a whole call group of *narrow* int8 (grouped-scale)
    // segments: they share the quantized activation and the K, and each of them
    // is small enough that a per-segment launch's latency dominates its 0.26 MB
    // (the GDN's ssm_alpha / ssm_beta, 48 rows each - see kernels.h).  `keys`
    // are the segments' oneDNN keys, `n_rows` their output rows.  Returns false
    // without launching anything when the group is not eligible (a non-int8
    // segment, mixed K, more than four segments, or more rows than the narrow
    // cutoff), so the caller keeps its per-segment path.
    bool gemm_i8_group(const act_view & v, const void * const * keys, const int * n_rows, const float * const * outs,
                       int out_stride, const float * const * residuals, const float * alphas, int n_segs, int M,
                       int K);
    // Fused quantize + whole-call int8 GEMV for the M == 1 decode: one launch
    // for the call's activation quantizer and all of its plain-int8 segments.
    // Bit-identical to quantize() followed by one gemm() per segment; `x`/`up`
    // are the call's fp32 activations (up applies silu(gate) for ffn_down).
    // Returns false when a segment is not a plain grouped-int8 weight, the K
    // does not match, or the kernel's SLM tile does not fit this card.
    bool gemm_i8_quant_group(const float * x, const float * up, const void * const * keys, const int * n_rows,
                             const float * const * outs, const float * const * residuals, const float * alphas,
                             int n_segs, int K, float post_silu_scale = 0.0f);
    // Bit-identical faster kernel for the same call group (i8_grp_quant_gemv_fast_launch);
    // the token-mixer decode path selects it with PF_MIXER_GEMV_FAST.
    bool gemm_i8_quant_group_fast(const float * x, const float * up, const void * const * keys, const int * n_rows,
                                  const float * const * outs, const float * const * residuals, const float * alphas,
                                  int n_segs, int K, float post_silu_scale = 0.0f);
    // qwen4exp GDN decode: the four-segment grouped-int8 QKV/gate/beta/alpha
    // GEMV with the causal-conv epilogue and coefficient precompute fused
    // (q4_gdn_conv_gemv_launch).  Returns false without launching when a
    // segment is not a grouped-int8 weight or the geometry is out of scope.
    bool gemm_i8_conv_group(const float * x, const void * const * keys, const int * n_rows,
                            const float * const * outs, const float * alphas, int n_segs, int K,
                            const step_info * info, float * conv_state, const float * conv_w, float * conv_out,
                            int conv_dim, pc_snap snap, const float * dt_bias, const float * ssm_a, float * pre_bt,
                            float * pre_g);
    // The u4 counterpart: fused quantize + every plain-u4 segment of one M == 1
    // call in a single launch.  Bit-identical to quantize(do_split=true)
    // followed by one gemm_w4() per segment.  Returns false without launching
    // when a segment is not a u4 store, the K does not match, or the SLM tile
    // does not fit, so the caller keeps its per-segment path.
    bool gemm_w4_quant_group(const float * x, const float * up, const void * const * keys, const int * n_rows,
                             const float * const * outs, const float * const * residuals, const float * alphas,
                             int n_segs, int K);
    const int8_t * act_data(const act_view & v) const;
    // u4 path: the per-32-group quantized activations and their f16 scales
    // (device pointers), produced alongside the per-row form when a u4 weight
    // has been registered.
    const int8_t * act_grp_data(const act_view & v) const;
    // The even/odd k split of the same quantized activation ([M][K/2] each, the
    // M=1 u4 GEMV's operands).  False when the view is stale or was quantized
    // without do_split.
    bool act_split(const act_view & v, const int8_t ** even, const int8_t ** odd) const;
    const uint16_t * act_grp_scales(const act_view & v) const;
    const float * act_scales(const act_view & v) const;
    // Per-32-group f32 sum of the quantized activations ([M][K/32]): the XOR-bias
    // correction the u4/k5/int8 grouped GEMVs apply, and the MTP candidate head's.
    const float * act_group_sums(const act_view & v) const;
    // per-row sum of the quantized activations (int32, device memory) used by
    // the dp4a decode GEMV's weight bias correction
    const int32_t * act_sum(const act_view & v) const;

    // ---- XMX (int8) attention GEMMs (PF_ATTN_XMX, see attn.cpp) -----------
    // Plain int8 matmuls with an s32 accumulator for the two attention GEMMs:
    //   QK: [M, K=256] s8  x  [K, N=blk] s8 -> [M, N] s32
    //   PV: [M, K=blk] u8  x  [K, N=256] s8 -> [M, N] s32
    // The K operand of QK is stored [N, K] (per-key row of head_dim), so it is
    // read with a "ba" (transposed) weight descriptor.  No scales attribute:
    // the attention path rescales K/V/i8 to a single per-row scale at gather
    // time and applies the remaining scales in its own epilogue.  Shapes are
    // cached; the caller owns the operand/dst USM buffers.  Returns false when
    // the shape is unsupported (the caller falls back to the classic kernel).
    bool attn_qk(int M, int blk, const int8_t * q_kmajor, const int8_t * k_keymajor, int32_t * dst);
    bool attn_pv(int M, int blk, const uint8_t * p_major, const int8_t * v_keymajor, int32_t * dst);
    // Dimension-parameterized forms (Inkling head_dim = 128).  The default
    // wrappers above are the 27B/35B K=N=256 shapes.
    bool attn_qk_dim(int M, int K, int blk, const int8_t * q_kmajor, const int8_t * k_keymajor, int32_t * dst);
    bool attn_pv_dim(int M, int blk, int N, const uint8_t * p_major, const int8_t * v_keymajor, int32_t * dst);

private:
    struct impl;
    std::unique_ptr<impl> p;

    // shared body of add_weight / add_weight_blocks: `rows[r]` is row r's
    // first byte in its source tensor
    bool add_weight_rows(const void * key, const char * const * rows, uint32_t ggml_type, int K, int N, bool eager,
                         bool lazy);
};

// Queue -> dnnl_gemm registry: the attention kernels (src/backend/gpu/kernels/
// attn_xmx.cpp) are launched through the backend abstraction, which does not
// carry the engine's per-device dnnl_gemm table, so the engine registers each
// instance here at construction and the XMX attention looks it up by queue.
void dnnl_register_queue(sycl::queue & q, dnnl_gemm * g);
dnnl_gemm * dnnl_for_queue(sycl::queue & q);

} // namespace si
