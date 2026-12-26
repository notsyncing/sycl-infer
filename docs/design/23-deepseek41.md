# DeepSeek-V4.1-Flash (`deepseek41`)

DeepSeek-V4.1-Flash is a 40-layer, all-MoE decoder whose forward differs from
every other architecture here.  This file is the source-of-truth summary of
what the engine implements, which files own each part, and the facts that fail
silently if changed.  The reference math is DeepSeek's `inference/model.py`, as
ported by the torch oracle used during bring-up; the GGUF metadata is the file.

## Geometry (reference file `DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL`)

| item | value |
|---|---|
| layers / width / vocab | 40 / 5120 / 129280 |
| attention | 64 query heads, **1** KV head, key = value = 512, `rope.dimension_count = 64` |
| RoPE | last 64 of the 512 dims; **layer-dependent base** |
| q | low-rank `wq_a 5120→1280`, RMSNorm, `wq_b 1280→32768` |
| output | `wo_a` 8 groups × (4096→1024), concat 8192, `wo_b 8192→5120` |
| window | 128 tokens (includes self), all layers |
| compressed KV | owners `[2,8,14,20]`; `compress_ratios = [0,0, 2×18, 1×20, 0×3]` |
| DSA indexer | 32 heads × 128, per-query top 512 rows; sources `[2,8,14,20,24,28,32,36]` |
| candidate stage | layer 20 only: block max (8 rows), newest block pinned, top 2048 blocks |
| mHC | 4 streams, 24 mix outputs, Sinkhorn 20 iterations, eps 1e-6, lagged pre-mix |
| MoE | 384 routed experts, top-6, FFN 2304; 1 shared expert; `expert_weights_scale 1.5` |
| gating | `sqrt(softplus(logits))`; bias added to **selection only**; `w/(Σw+1e-20)·1.5` |
| SwiGLU | one-sided clamp: `min(gate,10)`, `clamp(up,-10,10)` |
| Engram | layers 1 and 14; n-gram 4, 8 heads per n-gram (24 columns), 256-wide rows; 1214 table is 126 GiB Q5_K (135 GB), not IQ4_NL |
| Routed experts | 1214 `UD-Q2_K_XL` is **not Q2_K**: IQ2_XXS/XS/S + IQ3_XXS/S + **MXFP4** (type 39, 7 down planes, 15.7 GiB) |
| DSpark | 1214 ships a separate 7.4 GiB Q8_0-dense + MXFP4-expert sidecar (`dspark.target_layers=[37,38,39]`, 3 stages, `block_size=5`, noise token 128799, 128 experts top-3, Markov rank 256); wired through the model-owned GPU forward (opt-in `--spec-type dspark`), see **DSpark draft sidecar** below |
| RMSNorm eps | **1e-20** everywhere |
| vision | separate mmproj, `clip.projector_type = deepseek41v`, projection 5120 |

Layer 0/1 have ratio 0 (window only).  Layers 2–19 have ratio 2 and read the
cache of the most recent owner `≤ il` (2, 8, 14).  Layers 20–39 have ratio 1
and read layer 20's per-token cache.  A layer with ratio 0 after a source still
reads that source's rows; only the layers before the first owner are
window-only.

## Files

| file | role |
|---|---|
| `src/model/arch/deepseek41/load.cpp` | loader; binds MLA, compressor, indexer, mHC, MoE, Engram; fills `hparams::arch` (a `ds41_hparams`) |
| `src/model/arch/deepseek41/profile.cpp` | model profile: `fwd = deepseek41`, `vision = deepseek41v`, policy |
| `src/model/arch/deepseek41/dspark_hp.h`, `draft_plan.h/.cpp` | pure DSpark sidecar geometry, target-fact cross-check and contiguous per-card peak assignment |
| `src/model/arch/deepseek41/draft_model.h/.cpp` | DSV4.1 DSpark sidecar loader/bindings (`fc`/`enc.output_norm`, MLA/mHC/MoE stages, MXFP4 experts, BF16 `markov_w1/w2`, `conf_proj`) |
| `src/model/arch/deepseek41/hparams.h` | `ds41_hparams : arch_hparams` (sources resolved to `kv_src_of`/`topk_src_of`), attached as `hparams::arch` and read through `ds41_hp(hp)` |
| `src/model/arch/deepseek41/tensors.h` | `ds41_layer` (per-layer MLA / compressor / indexer / Engram / mHC tensor views) and `ds41_model_extras` (Engram token map + table), held in `layer_t::extras` / `model::extras` |
| `src/model/arch/deepseek41/accessors.h` | `ds41_layer_of(L)` / `ds41_model(m)` pimpl accessors |
| `src/model/model.h` | `hparams::arch` (base `arch_hparams`) and the generic `layer_t::extras` / `model::extras` slots |
| `src/engine/arch/deepseek41/forward_host.cpp` | validated host forward (mHC, MLA, compressed KV, DSA, Engram, MoE), incremental `DecState`, prefix cache; encoder/decoder prompt split |
| `src/engine/engram_cache.{h,cpp}` | architecture-neutral shared Engram/PLE table cache: power-of-two direct-mapped f32 RAM tier (tag+row), optional 25% physical-RAM clamp, unique-miss dedup with original-order install, parallel hit copy through reentrant `par()`, batched io_uring+O_DIRECT aligned reads (registered fixed buffers when allowed, depth option) with parallel pread/mmap fallback, per-row `fadvise`/`madvise(DONTNEED)`, prefetch, mlock, cap=0 disk tier and stats; read-only process-wide, never serialized by prefix-cache snapshots |
| `src/engine/arch/deepseek41/engram_cache.{h,cpp}` | thin DS wrapper over the shared cache: preserves historical type names and maps `PF_DS41_ENGRAM_*` into `engram_options`; Engram row hash and apply stay in `forward_host.cpp` / `forward_gpu.cpp` |
| `src/engine/arch/deepseek41/exec_plan.h` | hermetic prefill schedule: last KV owner = prune layer, trailing sliding-window decoder rows |
| `src/engine/arch/deepseek41/exec_merge.h` | hermetic cross-chunk routing merge schedule: env parse, device/host row budget, macro-group partition, route aggregation, CPU/GPU cold-expert split |
| `src/engine/arch/deepseek41/forward_gpu.cpp` | the 2×A770 GPU forward (same semantics, device kernels), cross-chunk routing merge, target-tap capture, 3-stage DSpark block forward, batched verify + rollback, draft-ring prefix snapshot |
| `src/engine/arch/deepseek41/forward.h` | the forward entry points (`ds41_generate`, `ds41_gpu_*`); includes them only from the architecture's own TUs |
| `src/engine/arch/deepseek41/runtime.cpp` | the `arch_ops` hooks (setup, setup_weights, dense_store, destroy, generate) |
| `src/engine/arch/deepseek41/state.h` | the composed runtime state (GPU handle + dense-store flag) |
| `src/engine/arch/deepseek41/dense_store.cpp` | the per-device oneDNN k5/int8 dense stores (`setup_ds41_dense_store`) |
| `src/engine/arch/deepseek41/prefix_cache.h` | chained-hash longest-prefix state cache |
| `src/backend/gpu/kernels/ds41_iq2.{h,cpp}` | raw IQ2_XXS/XS/S expert GEMV (no expansion pass) |
| `src/backend/gpu/kernels/ds41_attn.{h,cpp}` | MLA attention, compressor, RoPE, fp4, indexer score |
| `src/backend/gpu/kernels/ds41_hc.{h,cpp}` | mHC mixes/pre/post |
| `src/backend/gpu/kernels/ds41_ops.{h,cpp}` | fp8 round, swiglu clamp, router, select, candidates, gather, window write, Engram apply |
| `src/backend/gpu/kernels/ds41_mxfp4.{h,cpp}` | raw ggml MXFP4 (type 39) GEMV, M=1..8, with a model-free unit test |
| `src/mm/vision.cpp` | `deepseek41v` tower + 3×3 merge projector + sentinels |
| `src/server/chat.cpp` | `render_chat_deepseek` structural fallback (minja cannot parse the template) |

## Forward

The forward is **model-owned**: it does not use `seg_plan` or the paged KV pool.
Its `arch_ops` row (`src/engine/arch/registry.cpp`, hooks in
`src/engine/arch/deepseek41/runtime.cpp`) declares `owns_kv_pool` and
`owns_request_path`; the engine's lifecycle sites ask `engine::owns_kv_pool()` /
`owns_request_path()`, and `generate_impl` hands the request to
`arch_ops::generate` (`ds41_generate` on the CPU or the GPU path).

Per layer, in order:

1. **Engram** (layers 1, 14): 24 columns from a rolling xor of the last 4 mapped
   token ids (`row = rolling % vocab[col] + off[col]`), 24 rows of 256 gathered
   from the 126 GiB Q5_K table (read through the RAM/pread tier), `engram_kv` 6144→25600, four keys + one value,
   signed-sqrt gate, added to all four streams.  Skipped for image rows.
2. **mHC attn**: `mixes = (flat·fnᵀ)·rsqrt(mean(flat²)+1e-20)`; pre/post/C as
   above; Sinkhorn = softmax over the 4 destinations, `+eps`, one column pass,
   then 19×(row,column), every denominator `+eps`.  The attention input uses
   the **previous** sublayer's pre-mix (layer 0 is stream 0 verbatim).
3. **Attention**: `qr = rms(x·wq_aᵀ)`, `q = qr·wq_bᵀ` (64×512); `kv = rms(x·wkvᵀ)`
   (one 512-wide head); RoPE on the last 64 dims.  Keys = the 128-token window
   plus the selected compressed rows; per-head sink is an extra value-0 key;
   `V = K`; output de-roped, `wo_a` groups, `wo_b`.
4. **Compressed row** (owners only): ratio 2 = per-feature softmax over the 2
   tokens' compressor scores, weighted sum of the two `wkv` rows, RMSNorm,
   RoPE at the **block start**, append `[K512 | indexK128]`; ratio 1 = the
   owner's own latent at the token.
5. **DSA**: index q from `qr` (32×128, RoPE on its last 64), index k from the
   **pre-RoPE** latent (128), `score = Σ_h relu(q·k)·w`, `w = x·projᵀ/√(128·32)`;
   top 512 rows; layer 20 additionally keeps 2048 candidate blocks of 8 and
   later index sources restrict to them.  Selection is reused from the previous
   index source otherwise.
6. **mHC ffn** (uses this layer's attn pre-mix), RMSNorm, MoE, mHC post; save
   the ffn pre-mix for the next layer.
7. Final `rms(hc_pre(h, last ffn pre), output_norm)`, untied head.

RoPE: ratio-0 layers use the model base with no scaling; ratio>0 layers use
`compress_rope_freq_base` + YaRN (factor 16, orig 65536, β 32/1) with the net
mscale cancelled to 1.0.  RMSNorm is always `1e-20`.

### Prefill schedule: encoder/decoder split

The 40-layer stack is not run as 40 layers over every prompt token.  Layers
0..20 (through the last KV-source owner) build the window + compressed caches
for the whole prompt.  Layers 21..39 only read the 128-token sliding window and
layer 20's ratio-1 cache, so they are run only on the trailing `sliding_window`
tokens (plus each decoded token).  `exec_plan.h` computes the split: the prune
layer is the last KV source (20), pruning is disabled for an output-less ubatch,
if the candidate source lies above it, or if an Engram layer lies above it.  On
the 1214 file this removes ~19/40 of the prefill weights and, more importantly,
five of the eight O(N^2) DSA index sources from the prompt pass.  The GPU
`forward_chunk()` saves the tail h/pre and layer-20 candidate masks, then runs
layers 21..39 on the tail with the true positions (matching llama.cpp's sliced
ubatch, including its boundary masking: raw-window entries older than the kept
tail are absent).  The host reference uses the same two-pass split in
`forward_prompt_range()`; decode still runs all 40 layers.

## Host implementation and measurements

`src/engine/arch/deepseek41/forward_host.cpp` is a scalar/AVX f32 implementation: it dequantizes the dense
weights once into RAM (routed experts are streamed from the mmap), keeps a
`DecState` per sequence (40 window rings of 128×512, four compressed caches of
640-wide rows, compressor rings, Engram history), and decodes one token at a
time.  Measured on the 2×A770 box, CPU backend:

* steady decode **~0.93 s/token** (naive whole-sequence recompute: 2.87 s/token);
* the raw completion `The capital of France is` -> ` Paris.` (ids 11111, 16, 1);
* a confident prompt (`The quick brown fox jumps over the lazy`) -> ` dog.` + EOS,
  identical to llama.cpp;
* chat `2+2` -> `4`; image chat (thinking off) -> `HELLO 123`; thinking on ->
  coherent reasoning.

The golden prompt's second token differs from llama.cpp (a near-tie between two
"." tokens and EOS); it is a numerics boundary, not a forward error.  All GGUF
dequantizers (IQ2_XXS/XS/S, IQ3_XXS, IQ4_NL, Q5_K, Q8_0, MXFP4) are bit-identical to
llama.cpp on the real tensors; IQ3_XXS was missing at first and its stale buffer
was masking the issue.

### Prefix cache

`src/engine/arch/deepseek41/prefix_cache.h` keys a chained FNV-1a hash per token and stores
`DecState` snapshots at the prompt end and every 16 tokens, with a 512 MiB
LRU-by-bytes budget.  A shared prefix resumes and only the suffix is
forwarded.  `ds41_generate` reports the reused count; the server maps it to
`usage.prompt_tokens_details.cached_tokens` and `prompt_cache_hit_tokens`.
Measured 2.7× on a 32-token reused prefix, with bit-identical logits.  This is
the **host** forward's cache: it snapshots `DecState`, which contains the
window, the compressed caches, the compressor rings and the Engram history, and
restores it for a reused prefix.  The GPU forward keeps the same state in
device buffers and currently does not snapshot it into this cache (the bank
stays warm, but a repeated prompt re-prefills); a device->host snapshot is a
clear extension point.

### Multimodal

`deepseek41v`: 32 blocks of RMSNorm, fused QKV + bias, 16 heads × 64, 2D vision
RoPE, bidirectional attention, SwiGLU, final `post_ln`; a 3×3 merge with the
patch grid zero-padded to multiples of 3, `mm.1` 9216→5120 + erf GELU, `mm.2`
5120→5120; then `[img_start] (row cells + [image_newline])* [img_end]`, i.e.
`N = ceil(H/42)·(ceil(W/42)+1)+2` tokens.  The text side feeds the rows at
plain 1-D positions, bypasses `tok_embd`, skips Engram, and uses
`exp_probs_b_vl` for the router.  The tower agrees with llama.cpp clip at
cos 0.9998.

The tower's linears default to the text model's oneDNN int8 matmul
(`PF_VISION_DNNL`, **on for `deepseek41v`**) when the tower is encoded on a
**GPU queue**: a 640x320 page (202 tokens) measures **17.6 s** on the bf16
`vit_gemm` path against **~1.7 s** on the int8 path, cos 0.9996 vs clip, and
the image chat still answers `HELLO 123` (`docs/PERFORMANCE.md` §6.4).  A
tower-level A/B on one A770 (Release JIT, 324 patches) re-measures **1305 ->
146 ms** with every linear registered (`[vtime] dnnl vision: on`, 490.9 MiB)
and cos 0.9969 / rel-L2 7.8 % against the fp32 host reference on a synthetic
gradient image.  All of the tower's linears (qkv/out/gate/up/down and
`mm.0`/`mm.2`) satisfy the K % 32 rule, so the compact upload is available
here.  `PF_VISION_DNNL=0` restores `vit_gemm`.

**The CLI's deployed `--device cpu` path is not one of those GPU-queue cells.**
With a CPU text queue the vision model is uploaded and encoded on that CPU
queue, so the oneDNN instance is not created (the int8 path there is oneDNN's
CPU engine, which measured slower than `vit_gemm`): it prints `[vision]
PF_VISION_DNNL needs a GPU queue; using vit_gemm` and runs the 18.3 s CPU
`vit_gemm` tower.  A full-page 640x320 run on 2026-11-15 (`--device cpu
--cpu-threads 28`) measured **728 s wall** (dominated by the 265 GiB text +
Engram load and the CPU prefill) and still answered `HELLO 123`; the
`PF_VISION_DNNL=1` cell reaches the same output through the fallback.  The
17.6 -> ~1.7 s cell is the standalone GPU-queue tower measurement, not the
CPU-text CLI path.

## GPU kernels (validated microbenchmarks, one A770)

| kernel | shape | time | accuracy vs host |
|---|---|---:|---|
| IQ2 GEMV | K=5120,N=2304, M=1 | 37–42 µs (73–91 GB/s) | max abs 1.5e-6 |
| IQ2 GEMV | K=2304,N=5120, M=1 | 38 µs (99 GB/s) | max abs 7.2e-7 |
| IQ2 GEMV | M=4 | 73–81 µs (2.0×/row) | same |
| mHC | K=20480,N=24, 20 iters | 0.045 ms | ≤1e-6 |
| MLA | 64×512, 128 window + 512 selected | 0.60 ms/layer | 3.1e-7 |
| compressor | ratio 2, 8 groups | 0.051 ms | 9.5e-7 |
| indexer score | 512 rows, 32×128 | 0.014 ms | 1.5e-5 |

The IQ2 GEMV is codebook/issue-bound, not DRAM-bound; the coalesced
value-per-lane mapping is 3–6× slower and is not shipped.  `sycl::exp2(int)` is
not exact on this device/JIT; fp4 powers of two are built from float bits.

The GPU engine path is `src/engine/arch/deepseek41/forward_gpu.cpp`: dense weights are uploaded per
tensor and split 0-19/20-39 (5.74 GiB), the routed experts live in a ds41-owned
LRU bank backed by the mmap, and `--device gpu` is selected with a layer map;
`PF_DS41_GPU=0` keeps the host forward.  The ds41 GPU path still skips the
generic seg_plan oneDNN partition (`setup_md_dnnl` declines for it), but since
2026-11-11 the *dense* linears use their own per-device `dnnl_gemm` stores -
k5 for Q5_K - see **Dense oneDNN stores** below.  Q8_0, BF16 and the routed
experts stay on the raw path.

### Expert split, copy crew, KV skip (design)

The 2026-11-07 measurement basis is in [§History](#history-superseded-measurements);
the design it introduced is current.  Measured on 2x A770, ctx 512,
`--moe-vram-mb 16000`, greedy, one process per cell: the 32-token greedy text
is **byte-identical** to the unsplit path.

* **Expert split across cards** (`PF_DS41_SPLIT`, default on for 2 GPUs).
  `banks[li*ndev + c]`: ids below `0.34 * E` live on card 0, the rest on card 1
  (`PF_DS41_SPLIT_RATIO`, the measured 5.18:9.98 GB/s link ratio), so one
  layer's misses use both links at once.  The budget split is separate
  (0.47/0.53, `PF_DS41_SPLIT_BUDGET_RATIO` or `PF_DS41_BANK0_MB`/
  `PF_DS41_BANK1_MB`) because card 0 also holds the dense MLA weights, the LM
  head and three of the four compressed caches.  Each card's budget is reduced
  by its window/compressed-cache bytes plus 512 MiB, so 512..262144 all
  allocate at 16000 MB.  The owner computes its experts into per-`j` slots
  while the peer does its own, the peer's slots come back as one 120 KB copy,
  and the six `yadd`s are replayed in top-k order - the same dots and the same
  add sequence, hence bit-identical output.  The router stays on the owner
  (its weight is uploaded only there).
* **Spin-waited copy crew** (`ds41_copy_crew`, 3 helpers + the caller).  The
  per-miss 9.2 MB mmap->pinned memcpy was 72 ms/token unsplit and 119 ms split
  on one host thread; four copiers splitting each plane in half take it to
  22/35 ms, and the staging ring is 8 slots (a layer selects up to 6 experts).
  Condvars were the problem (a wake per 0.3 ms copy cost ~0.5 ms/miss); the
  handshake is a spin generation counter.
* **The generic paged-KV pool is skipped** for ds41.  The forward owns the
  window and compressed caches, but the multi-device `kv_setup` re-derived
  `n_blocks` from `pool_cap` and committed 10.6 KB/token/card (1.28 GB/card at
  ctx 128k) - that was what made the split bank fault at depth.  `kv=1` now.

The prefill MoE uploads are ~42 misses/token, about one per layer, so each
9.2 MB H2D is exposed by the layer dependency; batching tokens does not help
because 384 experts with top-6 and strong adjacent-token locality give a
~29-expert union per layer over 8 tokens (most already resident), i.e. ~1 pair
per expert.  Collapsing a miss's three plane copies into one padded slot is
neutral (measured, reverted).  Text-only 18000 MB is the recommended budget
(16000 keeps room for the vision tower).  The `nohead`
ablation's 60 ms was a workload change (stale logits stop routing from moving
and cut 6.7 GB of misses), not the head (4.1 ms at 110 GB/s).  The dense Q5_K decode GEMV ran at 110 GB/s and was the largest remaining item;
it now uses the native k5 store (**Dense oneDNN stores** below), which took
decode to 124 ms/token and prefill to 133.  Bank hit saturates at ~60 %
(R 20-24 vs 384 experts).

### Dense oneDNN stores (2026-11-11)

The walk is per-token M=1, so the generic seg_plan stores never applied to it
and every dense GEMV read the raw GGUF type through
`gemv_dec_vec_kernel<13>` at 110 GB/s.  `setup_ds41_dense_store()`
(`engine.cpp`, called from `setup_multi_device` before the upload) now creates
a **decode-only** `dnnl_gemm(q, 2, 8192)` per GPU partition and registers:

* **k5** (`add_weight_k5`, exact native Q5_K values, 0.75 B/w) for `wq_b`,
  `wo_a` (one store per group - see the invariant), `wo_b`, the shared
  `ffn_gate/up/down`, `engram_kv` and the untied LM head;
* **int8** (`add_weight`, int8 oneDNN store) for **every** Q8_0 and Q6_K dense
  tensor (`wq_a`, `wq_b`, `wkv`, `wo_a` per group, `wo_b`, shared FFN, `engram_kv`).
  The 1214 dense mix is 5.35 GB Q8_0 + 2.27 GB Q6_K; leaving them on the raw
  per-row GEMV made prefill read dense weights once per token.  `PF_DS41_DENSE_Q8`
  / `PF_DS41_DENSE_Q6` (both default 1) remain A/B switches; Q8_0's int8 store is
  byte-neutral, Q6_K adds ~0.7 GB.

`gemv1` (`src/engine/arch/deepseek41/forward_gpu.cpp`) takes `wkey(dev, t.data)` - the device pointer
for an uploaded tensor, the host pointer (the store's key) for a converted one
- and, when the store exists, runs `quantize()` + `gemm()` instead of
`gemv_group_launch`.  A converted tensor skips its raw device upload via the
existing oneDNN skip rule, now also gated on `ds41x_.dense_store`.

**Historical decode-only sizing (superseded).** The prefill instance now uses
`kDs41BatchGemvM = 128` for the chunked path; the old note follows for the
record. `dnnl_gemm`'s prefill scratch is
`cap_M=1024, cap_K=32768` (360 MB/card) and `add_weight_k5` allocates a `K*N`
int8 expansion scratch for the M>1 path - 662 MB for the head alone.  With
`cap_m=2` the row scratch is ~1 MB, and `impl::decode_only` makes `add_weight_k5`
skip the expansion allocation (gemm()'s M>1 branches then decline).  The whole
store set costs +1.2 GB across both cards (+9% over raw Q5_K), and the bank
slots are unchanged.

Measured (2x A770, JIT `build-ds41-jit`, ctx 512, `--moe-vram-mb 18000`,
greedy, interleaved 3 reps, 80-token prompt + 64 **fixed** ids so both arms
compute the same tokens):

| cell | raw (`PF_DS41_DENSE_STORE=0`) | k5 store | delta |
|---|---:|---:|---:|
| decode, ctx 512 (ms/token) | 171.9 | **124.3** | -27.7% |
| prefill, 320-token prompt (ms/token) | 180.3 | **133.2** | -26.1% |
| decode, 3.6k depth (ms/token, 1 rep) | 208.0 | **186.2** | -10.5% |
| k5 + Q8_0 int8, decode ctx 512 | - | 125.0 | Q8 neutral |
| phase split, prefill 320 (`PF_DS41_TIME=2`) | attn 87.1 + MoE 87.8 | attn **49.9** + MoE 85.6 | dense -37 |
| phase split, decode (steady) | attn 84.5 + MoE 103.3 | attn **50.1** + MoE 97.7 | - |

Startup pays for the pack: engine ctor **5.0 -> 16.2 s** (5.9 GB of k5 packing,
single-threaded; the raw upload drops from 5.9 GB to 1.2 GB), and the CLI
reference cell's wall goes 9.0 -> 20.3 s.  `PF_DS41_DENSE_STORE=0` reproduces
the pre-change stream exactly (same md5).

**Exactness.** The k5 *weights* are exact, but `gemm()`'s M=1 branch requires
the per-32-group int8 activation form, so the dot is `quantize(x)` x native
Q5_K, not the raw path's fp32 activation.  Worst per-row relative error against
the exact fp32 dot: wq_b 1.1e-3, wo_a 5.5e-4, wo_b 3.9e-4, ffn_gate 4.7e-4,
ffn_down 8.8e-4, head 4.9e-4, engram 4.5e-4.  The reference cell's 32-token
greedy text is identical (` Paris.` in 3x3 paired runs and 4 earlier), and
`The Eiffel Tower is located in` / `def fibonacci(n):` are identical too, but a
forced 64-id stream diverges at a documented near-tie: the first 9 ids match,
then step 9 has token 455 vs EOS within **0.079** (raw) / **0.308** (store) and
the store chooses EOS.  So the store is text-equivalent on natural prompts, not
byte-identical on a forced stream; use `PF_DS41_DENSE_STORE=0` when exactness
is the requirement.  `PF_DS41_DENSE_ONLY=<wq_b|wo_a|wo_b|ffn|engram|head>` is the
bisection knob.

**Phase 2 (batched dense prefill) is not reachable from this walk.** The
per-token projections are ~24 ms of the 133 ms prefill (5.9 GB at 249 GB/s);
the MoE is 86 (57%) and the MLA core ~25.  Batching the dense projections
requires a layer-major chunked forward: the projection output is consumed
immediately by per-token state (the window ring at `pos`, the compressed-row
append with its block-start RoPE, the indexer pool over the pre-norm keys, the
lagged mHC pre-mix, the Engram history), so a chunked prefill is a second full
forward implementation.  The k5 store also has no M>1 path without the
expansion scratch (above), and a full-size instance does not fit at 18000 MB
(536 MB unallocated on card 0).  The measured ceiling from the dense alone,
even if it were free, is 133 -> ~108-115 ms/token (1.16-1.23x); a realistic
GEMV saving is ~20 ms -> ~113 ms/token.  Re-measured on the current HEAD
(2026-11-14) the numbers move but the shape does not: see **Batched prefill +
oneDNN dense** below for the split, the per-shape GEMM microbench and the
minimal layer-major design.

**XMX / DPAS (2026-11-08 study).**  The A770 is Xe-HPG (DG2) and does have the
unit; oneDNN 3.13.2 selects `jit:xe_hp:gemm:any` and reaches 41-44 T-MAC/s plain
s8 / 22-30 with our grouped scales at M=512 (89 TOPS, 34 % of the 262 TOPS
spec).  Hand-written ESIMD DPAS is not competitive (0.18-0.21 T-MAC/s; an 8-warp
DPAS work-group hangs in the IGC/AOT toolchain), so the actionable route is
oneDNN's systolic GEMM for the **dense prefill projections at M=chunk**.  That
needs the batched prefill first (this walk is per-token M=1) and an int8 weight
store: s8 is +45 % bytes, u4 is -9 % but 4.6 % lossy, and the 15 GiB cards cannot
absorb +3.1 GiB without cutting the expert bank.  Estimated prefill 180 ->
~150-160 (1.13-1.2x) for the dense alone.  The MoE is blocked by its IQ2
codebook format (s8 +3.8x, u4 +1.9x, which would cut the bank slots that
dominate the token); decode at M=1 gains nothing from DPAS (bandwidth-bound,
and oneDNN's 266-280 GB/s M=1 path needs an int8 store).

### Batched prefill + oneDNN dense: re-measured split, microbench and design (2026-11-14)

This section re-measures the "Phase 2" question on the current HEAD (the dense
k5 stores from 2026-11-11 are in) and prices the batched-dense alternative per
shape.  Everything below is measured; the design at the end is not implemented
and is labelled as such.

**Conditions.**  `bench-host` (2x Arc A770 16 GB), Release **JIT** `build/`,
`--device gpu --layer-map 0-19:gpu.0,20-39:gpu.1 --ctx 512 --max-slots 1`,
greedy, one process per cell, model pages in the host page cache (a *second*
process -- the first pays ~60 s of expert-plane page faults and is not a
throughput number).  Prefill cells use `--max-tokens 0` (prefill only),
`PF_DS41_TIME=2 PF_DS41_STATS=1`.  A phase's `attn` includes the dense
projections inside `attention()`; the shared expert's FFN is inside `moe`.
`head` runs once per prompt, so it is ~0 there.

| cell | total ms/tok | attn | MoE | bank hit |
|---|---:|---:|---:|---:|
| 12-token prompt, 18000 MB, **first** forward | 262.1 | 80.2 | 172.7 | 58.0% |
| 12-token prompt, 18000 MB, steady (repeat 2) | ~200 | 26.5 | 165.6 | 58.0% |
| 234-token prompt, 18000 MB | **172.0** | 33.8-35.4 | 130.2-131.7 | 70.3% |
| 234-token prompt, 16000 MB | 183.8 | 35.8 | 140.5 | 67.1% |
| 80-token prompt (decode bench, 18000 MB) | 121.7 | - | - | - |

The old `attn 49.9 + MoE 85.6` cell does not reproduce as a *pair*: `attn` is
now **better** (33-36 vs 49.9 -- the k5 stores are in) and the MoE is **worse**
(130-140 vs 85.6) because it is driven by the bank hit rate, which is a
property of the prompt's routing (70.3% here vs the doc's earlier cell) and of
the budget (140.5 at 16000 vs 130.2 at 18000, i.e. 2 GB of bank is worth
~10 ms/token).  The conclusion that matters is unchanged: the **MoE is 75-83%
of the prefill** and the **dense projections are ~29 ms/token**.  Decode on the
same build and config is **136.1 ms/token** (80-token prompt + 64 forward-only
tokens, differenced; the `--moe-vram-mb 18000` bank), not the 271-276 the
2026-11-07 paragraph records -- that number predates the dense k5 stores and a
warm page cache.  The k5-store table's 124.3 is 9% lower than this 136.1; the
box drifts ~13% between days (see AGENTS.md) and this tree carries unrelated
uncommitted `engine.cpp`/mm work, so read the two as the same cell within that
spread.

**Per-shape oneDNN microbench** (`dev/ds41_dense_mbench`, layer 0's real
tensors, one A770, reps=12, warm; `cur` = what the walk pays today, i.e. M
calls to the M=1 path: the k5 store's native GEMV for Q5_K, the raw GGUF GEMV
for Q8_0.  `i8` = the plain per-32-group int8 store.  `k5` = the k5 store's
M>1 path (per-call `k5_expand_launch` + the offset epilogue).  `nat` = the
M<=13 `nat_gemm` path on the native 5-bit planes, no expansion):

| tensor (K->N) | cur M=1 | nat M=8 | k5 M=32 | i8 M=32 | i8 M=64 |
|---|---:|---:|---:|---:|---:|
| wq_a 5120->1280 (Q8_0) | 0.1168 | - | - | 0.1609 | 0.1514 |
| wq_b 1280->32768 | 0.1250 | 0.1474 | 0.5764 | 0.1772 | 0.1943 |
| wkv 5120->512 (Q8_0) | 0.0235 | - | - | 0.0921 | 0.0969 |
| wo_a 4096->1024, per group | 0.0274 | 0.0659 | 0.3450 | 0.0776 | 0.0817 |
| wo_b 8192->5120 | 0.1231 | 0.1555 | 0.8880 | 0.2881 | 0.2971 |
| ffn_gate 5120->2304 | 0.0382 | 0.0835 | 0.4376 | 0.0953 | 0.1010 |
| ffn_up 5120->2304 | 0.0356 | 0.0779 | 0.4399 | 0.0938 | 0.1007 |
| ffn_down 2304->5120 | 0.0388 | 0.0503 | 0.3195 | 0.0896 | 0.0940 |
| head 5120->129280 | 1.2686 | 1.4917 | 7.0180 | 2.6596 | 2.7080 |
| engram_kv 6144->25600 | 0.3313 | 0.4085 | 1.9528 | 0.7232 | 0.7373 |

**Numerics.**  The batched result is compared row by row against the *same
store's* M=1 GEMV (k5 vs k5, int8 vs int8) on the same activation rows:
`max|d|` is 4e-5..4e-4 with a worst relative error of **5e-6..9e-6** for every
shape, including the head (0.55 GB) and the engram row (0.13 GB).  The
difference is accumulation order only; a cross-store comparison measures the
int8 re-quantization instead (1e-2) and must not be used as the batched path's
error.  The `nat` column is a different kernel (`nat_gemm` on the native
planes): it is the MTP verify's path and is documented bit-exact against the
M=1 GEMVs in `w4_gemv.cpp`; it was not re-verified in this pass.

**What the dense costs per prefill token** -- these columns are **sums of the
measured per-call times above** (40 layers; `wo_a` is 8 calls), not an in-situ
phase split; the in-situ `attn` column is the independent check.  The head is
excluded because it already runs once per prompt.  The Engram
projection is 2 layers, so it adds 0.66 ms/token to the `cur` column and
0.05 ms at M=32; the predicted-prefill table below counts it.

| route | per-layer | per chunk | per token |
|---|---:|---:|---:|
| current, per-token M=1 | 0.720 | - | **28.8** ms |
| nat, M=8, native k5 (no new store) | 1.291 | 51.6 ms | **6.45** ms |
| k5 store, M=32 (expansion per call) | 5.674 | 227 ms | **7.09** ms |
| int8 store, M=32 | 1.618 | 64.7 ms | **2.02** ms |
| int8 store, M=64 | 1.689 | 67.6 ms | **1.06** ms |

Two things the table says that a "batching is free" estimate misses.  The
**k5 store's M>1 path is not usable as-is**: the per-call `k5_expand_launch`
adds ~0.2-0.9 ms, which is 3.5x the int8 store at the same M and makes
wo_a's 8 small calls dominate (0.345 ms each for 3.5 MiB).  And the **per-call
floor matters at M<=8**: 400 dense calls per chunk pay ~0.01-0.05 ms each
regardless of size, which is why `nat` at M=8 (6.45 ms/token) is no better
than the k5 expansion at M=32 (7.09) even though it reads fewer bytes.

**VRAM.**  `PF_DS41_DENSE_Q8=1` is byte-neutral: the int8 store (390 MB over
40 layers) replaces the raw Q8_0 upload (372 MB), and the engine's total reads
5916 -> 6288 MB only because its report counts stores, not uploads.  A full swap of
the 523 k5 stores to int8 is 5916 -> 8381 MB, and the Q8_0 stores replace the
372 MB raw upload with 390 MB, so the device total goes **6288 -> 8771 MB
(+2.4 GB, +39%)**.  Keeping both stores is +8.4 GB, which does not fit.

**Predicted prefill** (dense replaced, everything else unchanged):

| cell | now | dense -> int8 M=32 | dense -> nat M=8 |
|---|---:|---:|---:|
| 80-token prompt | 121.7 | 94.3 (1.29x) | 98.8 (1.23x) |
| 234-token, 18000 MB | 172.0 | 144.6 (1.19x) | 149.1 (1.15x) |
| 234-token, 16000 MB | 183.8 | 156.4 (1.18x) | 160.9 (1.14x) |

The +2.4 GB comes out of the expert bank (2 GB of budget is ~10 ms/token at
this depth), so a realistic net is **1.15-1.18x**, not 1.19-1.29x; the nat
route needs no new store and is the low-risk variant at **1.14-1.23x**.

**What can be batched, and what must stay per token.**  Reading
`forward_gpu.cpp`:

*Batchable* (all elementwise or a pure GEMM over the chunk's rows):
the mHC pre/post mixes and `hc_pre` (`ds41_hc_*` take one row; loop them or
add a rows form), `rms` (`rms_rows` already exists), and every dense
projection: `wq_a`, `wq_b`, `wkv`, the 8 `wo_a` groups (`quantize`'s
`x_stride` = H*D, group offset `g*gsz`, `out_stride` = `out_g*out_rank`),
`wo_b`, the shared `ffn_gate/up/down` and `engram_kv`.

*Must stay per token (or sequential within the layer)*: the RoPE/fp8/window
write (`pos`-dependent but only elementwise -- it can also be batched with a
per-row `pos`), the compressor (`push_kvsrc`/`append_src`: the ring and the
block-start RoPE accumulate across tokens, and the `idx_attn_k` GEMV is per
block), the indexer and its host top-k (`index_select` does a D2H and a
`partial_sort` per token), the MLA attention (`ds41_mla_attn_launch` reads a
per-token window and a per-token selected row set), `route_one` (a 384-float
D2H and a host top-k per token), the routed-expert GEMVs (per-expert IQ2 at
M=1-pair), and `engram_apply`'s host n-gram hash/gather (`ple_table` is 110
GiB and never uploaded).

*Per-token state that a layer-major walk must carry as an array*: `pos`
(passed as an argument instead of the member), the Engram `hist[8]`/`hist_n`,
`cand`/`cand_nb`/`has_cand` (layer 20 writes them and layers 21+ of the *same
token* read them -- a shared member would make token 0 read token M-1's
candidates), and `sel_k`/`sel_dev`.  `S.clen`/`S.ring_n` are per *source*
(one layer) and stay sequential: a layer-major walk appends all M tokens of
the owner layer before a consumer layer runs, and `index_select` already
bounds `clen` by `(pos+1)/ratio`, so a longer cache is harmless.  The prefix
cache commits at block boundaries and needs the same per-token `pos`.

**Minimal correct change** (`forward_chunk(const int * toks, int M, ...)`,
used by the prefill loop; `forward_token` unchanged for decode and the tail):

1. Prefill prologue on the host: map tokens to the Engram n-gram rows
   (`rows[t][ncol]`), the per-token `pos` and `img_row` slice, and the mHC
   `pre_prev` init.
2. Chunk buffers on each device: `h[M][hc][dim]`, `x[M][dim]`, `y[M][dim]`,
   `qr[M][q_lora]`, `qb[M][H*D]`, `ob[M][H*D]`, `og[M][out_g*out_rank]`,
   `kvrow[M][D]`, `pre[M][hc]` -- ~12 MB per device at M=32.
3. Layer-major loop: mHC+norm over M rows -> ONE batched call per dense
   projection (`dnnl_gemm::quantize(x, up, x_stride, ..., M, K)` +
   `gemm(..., M, K, out, out_stride)`) -> per-token rope/window/compressor/
   indexer/MLA -> batched `wo_a`(x8)/`wo_b` -> per-token mHC post -> batched
   ffn -> per-token router/routed experts -> per-token mHC post.  On the k5
   store this also needs the `K*N` int8 expansion scratch (42 MB for the
   widest dense tensor, `wq_b`), which the decode-only instance does not
   allocate.
4. `gemv1` needs a general `(M, x_stride, out_stride)` entry: its oneDNN
   branch currently gates on `out_stride == 0 || out_stride == N`, which the
   8-group `wo_a` call violates.
5. A `dnnl_gemm` instance for the batched path must size `cap_M` from
   `M*N`, not from M: the accumulator cap is `cap_M*32768` int32, so the head
   (`N=129280`) refuses M=32 on the `cap_m=64` instance the decode uses and
   `gemm()` returns false (a silent 0.015 ms "call", which is how this was
   found).

**Why it was not implemented.**  It is a second loop over `n_layer`
(~400-600 lines) and it cannot be exercised by any independent slice: the
input to layer L for tokens 1..M-1 only exists once the layer-major order is
in place, so "batch one layer's FFN" has nothing to run on.  It also cannot be
accepted on stream equality: the batched GEMM reorders the k-sum, the router's
top-6 is a discrete function of the hidden state, and the measured 5e-6 row
error is the same class that already moved the k5 store's forced-id stream at
a near-tie (`Dense oneDNN stores` above).  The oracle has to be logits /
hidden-state tolerance plus the reference prompts' text, as for the k5 store --
not the argmax.  Given the 1.15-1.18x ceiling on a phase that is 17-24% dense,
the honest recommendation is: ship the int8 store swap only if the decode A/B
stays neutral (the in-situ `PF_DS41_DENSE_Q8` A/B measured **136.1 vs 135.1 /
137.3 / 137.0 ms/token**, i.e. neutral, despite a 2.7 ms/token per-call saving
on wq_a -- so a store's isolated GEMV win does not survive the pipeline), and
treat the layer-major walk as a prefill-throughput project, not a quick win.

**Implementation note (current).** `PF_DS41_BATCH_PF=8|16|32|64|128|256` selects
the layer-major prefill (`forward_chunk` in `forward_gpu.cpp`); default **128**,
with **256 automatically when ctx <= 8192** (or explicit env), and `0` restores
the per-token loop.  `256` lets the p20 raw prompt (201 tokens) run the encoder
layers in one chunk (M=201) instead of 128+73 and reduces duplicate cold-expert
upload; it costs ~65 MB extra device scratch (272 MB free vs 337 MB at batch
128).  The encoder half is layers 0..20 and the
decoder half layers 21..39 only over the trailing 128-token window (see the
prefill schedule section).  Dense linears go through the same per-device
`dnnl_gemm` store with `cap_M = kDs41BatchGemvM = 128`; the shared FFN and the
all-dense Q8_0/Q6_K stores are batched.  The routed experts use the raw IQ2/IQ3
GEMV (`ds41_iq2_gemv_launch` now handles types 16/17/22/18/21 with device
codebooks), MXFP4 raw (`ds41_mxfp4_gemv_launch`) and grouped M<=16 execution for
chunks >=64 tokens; the router/indexer/selection/candidate kernels are device
side.  The head still runs once per prompt; RoPE/window/compressor/indexer/MLA
are per token in the chunk path.

routed experts and Engram's host gather stay per token.  The oracle is first-
step logits within `1e-5` relative plus reference-prompt text, not stream
equality.  **A770 measurement (AOT Release, 2 cards): 1.21-1.23x prefill, but
now the default chunked path (with the encoder/decoder split above); the old
batched-dense-only measurement was 234-token prefill 110.66 -> 89.6-90.0 ms/token, and it was originally rejected for default-on.**
bank hit and VRAM do not change.  First-step logits differ by rel 0.38-0.55 and
natural prompts diverge materially (a poem at char 84, a story at char 219).
A per-layer dump locates the first deviation at layer 0 `wo_b` (k5 batched GEMM
rel 7.4e-5), amplified ~1.36x per layer to `max|dh|=80.19` at layer 39.  The
divergence is intrinsic to this model's mHC/MoE amplification, not a fixable
bug; the switch stays off and the `1e-5` oracle above is not met.

**Cross-chunk routing merge (`PF_DS41_CHUNK_MERGE`).**  The chunk-major prefill
above reloads a nearly identical cold-expert set for every prompt chunk: on a
long prompt layers 0..20 each have ~300 active experts while the bank holds
R=31/384, so the PCIe H2D stream and the CPU hybrid tasks repeat per chunk.
`PF_DS41_CHUNK_MERGE` (default on = `auto`/budgeted 1024-row default; `0` disables for A/B; `N` requests N rows; `PF_DS41_CHUNK_MERGE_MB` caps per-card macro
buffers, default 192 MiB; `PF_DS41_CHUNK_MERGE_HOST_MB` defaults 1024 MiB)
partitions the prompt into memory-bounded macro groups (`exec_merge.h`) and
runs `forward_range_merged()` layer-major over the group's chunks:
- Layers still run in strict order 0..prune_layer, and within a layer the
  transient subchunks (batch_m rows) execute the same dense/attention/MLA
  batches in token order as the serial chunk path.  KV/compressed caches,
  candidate/selection state, Engram history, tail-window capture and the GPU
  prefix snapshot therefore keep the serial ordering and `pos` semantics.  The
  final `logits_host` D2H copy is waited before `pc_capture` (both chunk-major
  and merged prefill), so an exact-prompt snapshot cannot store zeroed logits
  while the head copy is still in flight (the old race made repeat prompt hits
  sample token 0/BOS).
- The per-token hidden state (`h`, `pre`) and the layer's MoE operands
  (`x`, shared FFN output, `y`, ffn mixes) live in `mb[card]` for the whole
  macro group, while the large transient projection/attention scratch stays in
  the existing `batch_m` chunkbuf.  All rows of the group are routed once per
  layer and `moe_batch_rows` is called once with M=group rows: each cold expert
  plane upload, bank slot fill and CPU hybrid task spans every chunk of the
  group instead of one small chunk.  The GPU-only fused/raw kernels preserve
  per-row accumulation; the CPU hybrid split sees merged per-expert token
  counts and still sends the smallest groups to the 14-physical-core CPU while
  the GPU uploads the rest.
- Memory is bounded before allocation by counting every per-row device and
  host buffer (macro h/pre/x/sfn/y/mixes, router/sel/cand rows, hybrid scratch)
  and rounding the group to the subchunk grid.  `--moe-vram-mb 16000` keeps
  enough headroom: the default 1024-row group costs ~145 KiB/row/card
  (~148 MiB/card non-hybrid, ~168 MiB/card hybrid) and the policy clamps
  oversized requests to the budget.  Unsupported configs (plan disabled,
  multimodal rows, `PF_DS41_SPLIT=1`, `cand_src != prune_layer`, per-token
  `PF_DS41_BATCH_PF=0`, or no group larger than one subchunk) fall back to the
  serial chunk-major path; `PF_DS41_CHUNK_MERGE=0` is the serial fallback.
- Bank reuse safety: with merged groups an expert's compute (many token rows)
  can outlast the old assumption that host staging always dominates, so a slot
  must not be overwritten by async H2D while the compute queue still reads it.
  `moe_batch_rows(..., slot_wave_wait=true)` from the merged path waits for the
  compute queue once per `R` new cold uploads (one full slot cycle) instead of
  per expert or per event; the serial path passes `false` so its baseline
  pipeline is unchanged.  Bank hit/miss/upload and LRU ages are unchanged.
- Hermetic coverage in `test_ds41_plan`: env parsing, memory-budget clamps,
  macro-group partition/eligibility, merged route aggregation across chunks
  (one pair per token/rank, token-major order within each expert) and the
  deterministic CPU/GPU cold split over merged token counts.


### DSpark draft sidecar (2026-12-25)

The 1214 package ships `dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` next to the
trunk.  It is a `dflash` GGUF, but not the base/Inkling/Mistral DSpark layout:
the loader (`draft_model.cpp`) checks its own `dflash` metadata (3 stages,
width 5120, 64 query / 1 KV head x 512, `q_lora=1280`, 8 output groups x 1024,
window 128, `rope.dimension_count=64`, base 10000, rms eps 1e-20, 128 routed
experts top-3 with MXFP4 type-39 planes, shared expert, sqrt-softplus gating,
`block_size=5`, `sample_from_anchor=1`, 4-stream single-pass mHC, `markov_rank`
256) and rejects `compress_ratios!=0`, `sample_from_anchor=0`, f_rnn/joint/mask
embedding layouts or shapes that disagree with the target.  The target facts
`deepseek41.dspark.{block_size,noise_token_id,markov_rank,target_layers,
expert_count,expert_used_count}` must agree with the sidecar; the trunk's
`noise_token_id=128799` matches the sidecar's tokenizer mask id.  The sidecar has
no embedding or LM head of its own: the block uses the target's token embedding
(noise rows) and the target's untied head.

`draft_plan.cpp` validates the pure geometry and assigns contiguous stage ranges
to the GPU partitions by minimising the peak per-card weight bytes; the global
`fc`/`markov_w2`/norms stay on device 0 (the head's card).  On the 2-card build
the 3 equal stages plan as `0` -> gpu0 and `1,2` -> gpu1; the actual uploaded
weight + ring + scratch bytes are subtracted from each card's bank budget
before `ds41_gpu_state` sizes the expert bank.  The MXFP4 expert planes (6.7
GiB of the 7.4 GiB sidecar) are read directly from the sidecar mmap on host
cores by default through the shared CPU grouped-expert kernel (`cpu_moe_experts`),
so the drafter's GPU reserve is only 330/358 MiB and the trunk bank stays at
R=30 with `--moe-vram-mb 16000` (156 MiB free).  `PF_DS41_DSPARK_GPU_EXPERTS=1`
uploads the expert planes instead (reserve 2626/4949 MiB) and needs a lower
bank budget (`--moe-vram-mb 12000` or less on the 16 GiB cards).  The host CPU
routed pass overlaps the GPU shared FFN in each stage.  `PF_DS41_DSPARK_DEV=0|1`
forces one card for A/B; `--spec-draft-device` / `--mtp-device` sets it.

**Target taps and seed.**  The forward records the mean of the 4 mHC streams
entering target layers 37, 38, 39 into a 128-position host ring, only while a
speculative prompt/verify is capturing.  After prompt prefill and after each
verify commit, committed positions are seeded only: `main_x = rms(fc @
concat(taps), enc.output_norm)` then per stage `rms(wkv @ main_x, kv_norm)`,
RoPE at the absolute position (last 64 dims), fp8 block-32 rounding, and a write
into that stage's private 128-slot main-KV ring.  The ring is never modified by
drafting; an attention block reads the ring rows with positions `max(0,p0-128)`
through `p0-1` plus the whole block (all `block_size` rows, non-causal) and the
per-head attention sink.  The block input is `[anchor, noise x (block_size-1)]`
from the target embedding.  Each stage runs single-pass mHC: attention input
uses the carried previous ffn pre-mix (stream 0 for stage 0), ffn input uses this
stage's attention pre-mix, and the final collapse uses the last ffn pre-mix;
dense projections are batched over the 5 rows, routed experts grouped by expert
with MXFP4 GEMV, shared expert added after the routed sum.  The output path is
`rms(xh, output_norm) @ trunk_head + markov_w2 @ markov_w1[prev]`, chained
through the draft tokens (`prev` starts at the anchor), then `conf_proj` on
`[xh, markov_w1[prev]]` for the optional confidence cut.

**Verify and rollback.**  The draft block runs all 5 block rows; it returns up
to `min(block_size, 4)` drafts by default (measured best on the bank-limited
2x16 GiB box; `PF_DS41_DSPARK_NMAX=5` selects the full block, the env also
accepts 1..16).  The target verifies
`[anchor, drafts...]` in one `forward_range` (M=2..6) with the batched
`moe_batch_rows` group path and captures the target taps for all rows.  Row `j`'s
greedy target argmax decides acceptance; `keep=j+1` rows stay committed
(anchor + accepted drafts), the correction token is row `j`, and the next cycle
anchors on it.  If the block is only partially accepted, `verify_commit` saves
the pre-block state in `verify_begin` and restores only the rejected tail:
window slots (per layer, per position), compressor ring snapshots plus per-row
ring-slot logs for ratio-2 owners, `clen`/`ik_rows` for completed accepted
groups, the Engram history, and `pos`; accepted rows keep their cache writes.
The draft ring is then seeded from the kept rows' taps only.  Full acceptance
leaves `forward_range`'s state as-is.  Accepted/bonus tokens are emitted in order
and the target margins are recorded for the `spec_oracle` test.

**Prefix cache and slots.**  `pc_capture` drains every device queue before
copying the host logits vector: `forward_chunk` enqueues the prompt head's D2H
without a wait, so the old capture raced the copy and a warm restore replayed
stale prompt logits (plain prefix resume diverged at token 0; the sidecar path
masked it because seeding waited on device 0).  `pc_capture`/`pc_restore`
include the three private draft rings (kv + positions) alongside the target
window/compressed caches/history, so a warm prefix hit restores speculative drafting instead of
drafting with stale rings; if a snapshot lacks the draft rings, `pc_restore`
drops it and re-prefills.  `reset_state()` resets the rings, positions and tap
ring; partial-prompt resume seeds only the newly forwarded tail, using the
restored ring for the older positions.  The ds41 forward is single-sequence
(`owns_request_path`, no generic KV pool/slots); plan/slot state safety means
the target and drafter rings stay aligned at every commit/rollback.

**Selection and environment.**  `--spec-type dspark` enables it; the sidecar path
is `--spec-draft-model` or `PF_DS41_DSPARK_DRAFT`, otherwise the CLI auto-detects
the first `dspark*.gguf` next to the trunk.  `PF_DS41_DSPARK=1` (or a path value)
enables it without `--spec-type`.  `PF_DS41_DSPARK_DEV` selects the forced
device (default auto balanced split), `PF_DS41_DSPARK_GPU_EXPERTS=1` uploads the
MXFP4 expert planes instead of reading them on host cores, `PF_DS41_DSPARK_NMAX` caps drafts per
cycle (default 4, max `block_size`), `PF_DS41_DSPARK_PMIN` cuts drafts whose
confidence is below the value (default 0 = keep all; measured confidences were
below 0.5 on the smoke prompt so 0.5 truncated every draft), `PF_DS41_DSPARK_STATS=1` logs rounds/offered/accepted,
and `PF_DS41_DSPARK_DEBUG=1` logs stage/verify/rollback boundaries.  It requires
an all-GPU layer map and `PF_DS41_BATCH_PF>0` (batched verify); without GPU state
the host forward stays plain and an explicit sidecar request fails loudly.
Greedy (`temperature 0` or `top_k 1`) only; non-greedy and multimodal requests
run the plain target path while still seeding/restoring draft rings for the
prefix snapshot.

**Measured (2026-12-26, 2x Arc A770 16 GiB, i9-10940X 14C, AOT Release
acm-g10, 1214 trunk + `dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`, layer map
`0-19:gpu.0,20-39:gpu.1`, ctx 512, max-slots 1, `--moe-vram-mb 16000`,
`PF_PREFIX_CACHE=1` (cold capture), CPU draft experts default, `--temp 0
--top-k 1 --top-p 1`).**  Each CLI cell is one process; the shared host was
also running other jobs during these windows and its 178 GiB routed-expert
shards are page-cache/disk-backed, so numbers are smoke-grade (absolute decode
times drift with host load/page cache; same-window plain/spec pairs are the
comparison).

| prompt (tokens) | path | decode | acceptance | paper/phase notes |
|---|---|---|---|---|
| fox (8) | plain | 5.33 tok/s (6000 ms / 32), prefill 2182 ms | - | bank hit 76.9%, miss 27245 MiB |
| fox (8) | spec nmax=4 | 4.83 tok/s (6632 ms / 32), prefill 2198 ms | 3.43/4 = 85.7% (24/28), 7 rounds | verify 5893 ms (35 rows), draft 719 ms, seed 19 ms; bank hit 56.5%, miss 35792 MiB |
| fox (8) | spec nmax=5 | 3.85 tok/s (8310 ms / 32), prefill 2192 ms | 4.14/5 = 82.9% (29/35), 7 rounds | verify 7422 ms (42 rows), draft 866 ms; bank hit 56.2%, miss 39007 MiB |
| fox (8) | plain (nmax5 window) | 5.07 tok/s (6313 ms / 32), prefill 2176 ms | - | bank hit 76.9%, miss 27245 MiB |
| prose (15) | plain | 3.77 tok/s (8495 ms / 32), prefill 4040 ms | - | bank hit 65.2%, miss 48421 MiB (ran after spec, warmer pages) |
| prose (15) | spec nmax=4 | 0.78 tok/s (40958 ms / 32), prefill 17309 ms | 0.78/4 = 19.4% (14/72), 18 rounds | verify 38923 ms (90 rows), draft 1989 ms; bank hit 62.8%, miss 76731 MiB (ran cold before plain) |

`test_ds41_spec` (fox, 24 tokens, same config) passes with `diff=0` on every
compared token: spec vs plain median margins 6.128 vs 6.121 (undecided 4%/4%),
and spec warm prefix hit `cached=8` `diff=0`; plain prefix resume also `diff=0`
after the `pc_capture` logits-drain fix described below.  The prose row shows
the structural limit: when acceptance is ~20%, the verify computes ~2.8 target
rows per emitted token (90 rows for 31 emitted) and is slower than plain
regardless of warm pages.  On a larger-VRAM deployment (or full expert
residency) the batched verify's shared weight reads would make the same
acceptance profile a win; on this 16 GiB bank-limited box the drafter is
correct and opt-in, not a default throughput win.



## Invariants and gotchas

* **RoPE rotates the LAST 64 of 512 dims**, not the first.
* **K == V** and the cache is K-only; the output is de-roped.
* **Compressed rows are group-shared**: only 4 owners write; consumers read the
  owner's rows even when their own ratio is 0.
* **The index key comes from the pre-RoPE latent**; the compressed row is
  RoPE'd at the block start, not the token's position.
* **Candidate blocks only at layer 20**, with the newest partial block pinned.
* **ratio-0 layers must not get the compress base or YaRN.**
* **The mHC pre-mix is lagged by one sublayer**; the final norm uses the last
  layer's ffn pre-mix.
* **Router bias affects selection only, not the weights**; `sqrt(softplus)`, not
  softmax; `w/(Σ+1e-20)`, not the usual 6.1e-5 clamp.
* **SwiGLU clamp is one-sided** on the gate.
* **Engram's 1214 table is 126 GiB Q5_K**: never upload it; read rows through the host cache/pread tier, skip it
  for image rows.
* **The chat transition is `<|Assistant|>` + `<think>` / `</think>`**; a bare
  assistant marker leaves chat-mode image prompts with an unclosed think block
  and the model answers EOS.
* **A stacked weight's group store must be keyed *and packed* at the group
  offset.**  `wo_a` is one `[8*1024, 4096]` tensor whose GEMV call is made per
  group with a byte offset into it, so `setup_ds41_dense_store` registers eight
  k5 stores at `base + g*out_rank*row_bytes`.  Passing the group key but packing
  from the tensor base gave every group group 0's weights: the model stayed
  fluent-looking but degenerated within a few tokens, and only the per-group A/B
  (`PF_DS41_DENSE_ONLY=wo_a`) localized it.  Each of the six other store classes
  alone was coherent.
* **Anything that skips a raw upload must be resolved through `wkey`, not
  `wptr`.**  A converted tensor has no `weight_maps_` entry, so `wptr` throws
  ("weight tensor not uploaded to this device's partition") while `wkey`
  returns the host pointer - which is the store's key.  All dense `gemv1` call
  sites use `wk()` for exactly that reason; the expert bank pointers stay raw.
* **The generic multi-device oneDNN branch must exclude ds41.**  The
  `else if (multi_dev && !md_int8 && !md_xmx && ...)` block in the engine
  constructor re-creates `dnnl_dev_` for every non-seg_plan model; without the
  `!ds41x_.dense_store` guard it replaced the decode-only instances and then
  `wptr()`-ed the shared-expert tensors whose raw upload the store had skipped.
* **`mm_prompt::n_rows` is the embedding-row count**, not `n_img`: an image
  contributes many rows.

## Tests

Hermetic: `test_model_profile`, `test_hparams`, `test_mm_step`,
`test_chat_builtin`, `test_chat_deepseek`, `test_ds41_pc`, `test_ds41_plan` (encoder/decoder
schedule and cross-chunk routing merge planning), and `test_ds41_ops` (includes the MXFP4 raw GEMV case).
GPU stage tests/probes: `dev/ds41_iq2_probe`, `dev/ds41_attn_probe`,
`dev/ds41_ops_probe`, `dev/ds41_vision`.
Hermetic DSpark: `test_ds41_dspark_model` (synthetic DSV4.1 sidecar metadata/geometry,
MXFP4 expert plane accounting, target-fact rejections, two-device/forced plan).
GPU/model DSpark: `test_ds41_spec` (near-tie margin oracle against plain greedy,
plain + sidecar prefix-cache warm hit).
Model-backed: `dev/ds41_gen` (golden ids), `dev/test_ds41_pc` (prefix reuse),
`dev/bench_ds41` (prefill/decode).

## History: superseded measurements

These cells are **not current state**; they are kept for reading a change
against.  The current numbers are in `docs/PERFORMANCE.md` §6.4 and in
"Dense oneDNN stores" above.

* **2026-11-07, pre-dense-store**: decode **353 -> 276 ms/token (3.62 tok/s)**,
  prefill **165-180 ms/token** at 16000 MB.  Same-stream phase split
  (`PF_DS41_TIME=2`, per-phase waits): 275 ms = attention 90 + MoE 173
  (~140 H2D) + head 2.2 + ~10 other; prefill at 16000: 183.7 = attention 68 +
  MoE 107 (~65 H2D) + other 9.  A 320-token prompt: 164.2 ms/token (hit
  88.0 %) and 156.4 (6.39 tok/s, hit 90.7 %) at 18000 MB.  The dense Q5_K
  decode GEMV ran at 110 GB/s and was the largest remaining item; the k5
  stores took decode to 124 ms/token and prefill to 133.
* **2026-11-14 re-measure note**: the old `attn 49.9 + MoE 85.6` pair does not
  reproduce as a pair; `attn` is better (33-36) and the MoE worse (130-140)
  because the bank hit rate is prompt-dependent.  The conclusions that survive
  are current: the MoE is 75-83 % of the prefill and the dense projections are
  ~29 ms/token.


### Current rewrite status (2026-12-25)

AOT Release on the i9-10940X + 2x A770 host with the 1214 UD-Q2_K_XL file now
loads and runs (`--layer-map 0-19:gpu.0,20-39:gpu.1 --moe-vram-mb 16000`).
Measured with `PF_GEN_REPEAT=2 PF_PREFIX_CACHE=0`:
- short prompt p20 (257 tokens) warm prefill+1 decode: 65.3 s -> 12.6 s after all
  Q8_0/Q6_K dense oneDNN int8 stores, grouped M<=16 raw IQ2/IQ3/MXFP4 expert
  execution, packed FP4 compressed caches and the encoder/decoder split;
  `PF_DS41_PF_TIME=1` phase split is MoE ~8.8 s, attention ~2.2 s, prep ~0.6 s.
- Current default (batch 256 for ctx <= 8192, prefix cache on, 2026-12-25):
  p20 raw 201-token cold prefill 10.495 s (encoder M=201 6.688 s + decoder
  M=128 3.807 s) + 1 decode = 10.529 s; prefix-cache prompt hit + 1 decode =
  0.453 s.  The diagnostic PC-off A/B of batch 128 vs 256 was 11.5 s -> 10.9 s
  warm (encoder MoE 4.83 s -> 4.30 s); 256 costs ~65 MB extra device scratch
  (272 MB free vs 337 MB at batch 128), so long contexts keep 128.
- `PF_DS41_HYBRID=1` now also covers the batched prefill MoE: fill free bank
  slots, then send the cold experts with the *smallest* token groups to the CPU
  (`PF_DS41_HYBRID_RATIO`, default 0.4 of cold experts) while the GPU uploads
  and computes the rest.  The CPU uses the shared grouped multi-token expert
  path: AVX-512 VNNI prefill for every group with P>=3 tokens (default, see
  below; `PF_DS41_VNNI_PREFILL=0` restores the six-row fp32 tile) and the
  row-split small-group path for P=1/P=2; all-CPU offload (ratio 1) measured
  neutral/slower, so the split is what overlaps PCIe and host cores.  The
  shared grouped path is also used by the CPU backend and is covered by
  `test_cpu_ds41_units`.  With prefix cache on, `PF_DS41_HYBRID=1` measured
  10.379 s cold (+1 decode) vs 10.529 s default on the shared host (neutral
  within noise); keep it opt-in.
- Cross-chunk routing merge (2026-12-25, default on via `PF_DS41_CHUNK_MERGE=auto`;
  `0` is the A/B fallback; AOT
  Release, 2×A770, `--layer-map 0-19:gpu.0,20-39:gpu.1 --moe-vram-mb 16000
  --ctx 16384` (batch 128), `PF_CPU_THREADS=14`, prefix cache on default, one
  process per cell on the shared host so cells drift with CPU load):
  p20 raw 201-token cold prefill+1 decode **12.819 s -> 10.555 s (1.21x)** with
  the 1024-row auto group (145.6 MiB/card, 208 MB free; serial 354 MB free);
  expert uploads `7224 -> 6282`, miss bytes `28933 -> 25212 MiB`.
  `PF_DS41_HYBRID=1` merged auto measured 10.423 s (165.6 MiB/card, 188 MB
  free; CPU cold tier overlaps the merged GPU groups; neutral on 201 tokens).
  `PF_DS41_CHUNK_MERGE_MB=64` clamps to 384 rows (54.6 MiB/card, 300 MB free)
  and measured 10.563 s (suite2 window; hybrid 10.553 s).  `prompt_1000.txt`
  (621 tokens, same window): serial **38.135 s -> merge 24.888 s (1.53x)**;
  uploads `27525 -> 11799`, miss `104589 -> 46358 MiB` (2.33x fewer uploads);
  budget-64 two-group (384+237 rows) earlier measured 27.713 s.  Prefix-cache
  off diagnostic (labelled, suite2 window): serial 39.515 s -> merge 25.119 s
  (1.57x), uploads `28488 -> 12375`, miss `108399 -> 48624 MiB`; PC-on/off
  cells differ with host load rather than cache capture.  Exact-prompt repeat
  (`PF_GEN_REPEAT=2`): repeat 0 10.348 s, prefix-hit repeat 1 **0.019 s** with
  unchanged uploads and identical output.  Natural 1060-byte prompt (8 greedy
  tokens): serial 57.360 s -> merge 19.750 s (2.90x), both outputs identical
  `" Paris"`; p20 top-1 unchanged (token 1) while GPU first-step logits vary
  cos ~0.98-0.99 run-to-run in both serial and merge cells (existing device
  variance; semantic output matches, no confident flip observed).  Memory is
  pre-bounded per card/host by `exec_merge.h`; `PF_DS41_CHUNK_MERGE=0` is the
  serial A/B fallback.
- CPU grouped-expert kernel (2026-12-25): six 256-value weight rows are
  vector-decoded into a 64-byte-aligned 6-row tile and multiplied by up to four
  token rows with an explicit AVX-512 6xNT microkernel (unrolled `dot_f32` with
  four accumulators; hoisted vector loads; 64-byte-aligned x/h/row buffers).
  Tiled experts are split into 24-row work items across the 14 physical CPU
  cores (`cpu_thread_count()` default; hyperthreads are not used for compute),
  removing the single/hot-expert tail.  This fp32 tile is the fallback path for
  P>=3 (`PF_DS41_VNNI_PREFILL=0`) and is the current P=1/P=2 small-group path
  when VNNI is unavailable.  Earlier synthetic benchmark (weights warm):
  32 experts / M=201 425 ms -> 94 ms (4.5x, ~0.90 TFLOP/s aggregate), single
  expert (same total pair work) 75 ms (~1.13 TFLOP/s); measured 14-physical-core
  raw AVX-512 peak is ~1.16 TFLOP/s (28-thread HT 1.85 TFLOP/s is not used).
  Actual PC-on p20 cold prefill on the shared host: all-CPU cold experts 11.22 s
  vs GPU bank 11.00 s, and `PF_DS41_HYBRID=1` ratio 0.5/0.7 at 10.50 s (4.5%
  faster than the GPU-only cell in the same window); hybrid ratio default is
  now 0.5, still opt-in.  Unit oracle covers the tiled path on IQ2_XXS/XS/S,
  IQ3_XXS/S and MXFP4 (`test_cpu_ds41_units`).
- Multi-token VNNI prefill (2026-12-25, default on for P>=3): the grouped CPU
  path now runs AVX-512 VNNI for every expert group with P>=3 tokens instead of
  the fp32 tile; `PF_DS41_VNNI_PREFILL=0` is the A/B fallback.  Each weight row
  is decoded once into a compact 64-byte-aligned cache (signed int8 grid
  values, 16 int32 per 64-value chunk of `-128 * sum_4lane(w)` correction, and
  four fp32 16-value scales) and reused across all token tiles; decoded rows
  are dotted four weight rows at a time against up to four token-major Q8
  activations in two-token passes.  Activations are quantized once per layer
  (token-major per-32 int8 + f16-rounded scale), and `hshared` intermediate
  rows are quantized once per active pair after the gate/up barrier.  The
  kernel uses active-input VNNI (`x + 128` unsigned x signed weight, loaded
  correction accumulator) with `dpbusd`, converts 16 int32 lanes to fp32,
  scales per 16-value block and accumulates; no sign flip, zeroing or
  horizontal reduce runs per chunk (one reduce per output row).  The task-
  parallel 24-row work items, gate/up -> hshared barrier -> down ordering and
  one-sided SwiGLU clamp are unchanged.  Synthetic prefill benchmark (i9-10940X
  shared host, `taskset -c 0-13` 14 physical cores, interleaved same-process
  VNNI-on/off, median of 10 reps, dim=5120, ff=2304, topk=6, gate/up IQ2_XS +
  down MXFP4):
  32 experts / M=201 **112.8 vs 128.1 ms (1.14x)**, 64 experts / M=201
  **132.9 vs 158.7 ms (1.19x)**, 128 experts / M=201 **161.8 vs 227.9 ms
  (1.41x)**, 384 experts / M=201 **260.2 vs 385.1 ms (1.48x)**, single expert
  M=201 **100.6 vs 106.7 ms (1.06x)**; M=16 32/64 experts 36.2 vs 48.1 ms
  (1.33x) and 75.3 vs 79.8 ms (1.06x).  Absolute times drift with co-tenant
  load; the same-window A/B ratio is the result.  Unit oracle covers the decode
  cache + 4-row x NT kernel on IQ2_XXS/XS/S, IQ3_XXS/S and MXFP4, plus a
  multi-expert/skipped-slot/clamp grouped test (`test_cpu_ds41_units`).
- P=2 VNNI decode reuses one compact decoded weight row (`qgemv_vnni_decode`) for both
  tokens via `qgemv_vnni_rows4 nt=2` instead of decoding the row twice; synthetic
  18/21 M=2 E=32 improved 19.4 ms -> 11.9 ms (1.63x, 13 GB/s).  P=1 still uses
  `qgemv_vnni_row` (single token).
- P=1/P=2 CPU decode routing is now row-split across all physical cores: each
  active expert's gate/up and down rows are 64-row tasks (hshared barrier
  between phases) instead of one task per top-k expert.  Synthetic single-expert
  P=1 dropped 9.5 ms -> 2.4 ms (4x); six active experts still cap at ~7.4 GB/s
  weight throughput because fused IQ codebook decode, not core count, is the
  limit -- closing that needs the INT8/VNNI kernel, not more threads.
- VNNI decode kernel (2026-12-25): P=1/P=2 small groups on AVX-512-VNNI now
  quantize each token (`per-32` int8 + f16-rounded scale) and run
  `qgemv_vnni_row` for IQ2_XXS (16), IQ3_XXS (18), IQ3_S (21).  A 64-value
  chunk packs two 32-value groups, uses unsigned grid-magnitude x sign-flipped
  signed activation in `dpbusd`, keeps 16 dword lanes, multiplies by the two
  combined scales in fp32 and accumulates; one horizontal reduce per row.
  Weight grid lookups use `_mm512_i32gather_epi32`/`_i64gather_epi64` and sign
  masks are read as uint64.  Covers all routed-expert formats now, including IQ2_S (22: qh 2-bit high
  index expansion, 10-bit `iq2s_grid` qword gather, contiguous sign mask),
  IQ2_XS (17) and MXFP4 (39: 16-byte `_mm512_shuffle_epi8` magnitude table +
  nibble sign mask).  Synthetic decode throughput (14 physical cores): MXFP4
  27-30 GB/s, IQ2_S/IQ3_S 18 GB/s, IQ2_XS/IQ3 15-17 GB/s, IQ2_XXS 11-19 GB/s;
  still below 60 GB/s, with grid gather/sign/scale assembly remaining the limit
  rather than dpbusd.
- decode attention dropped 51 ms -> 33 ms/token with the all-dense stores;
  warm MoE is still dominated by the ~29 GB/prompt expert H2D on this 334.8 GB
  file (bank R=31/384, ~60% decode hit), which is the remaining hardware wall
  for the GPU-bank-only path.
- **Shared generic Engram/PLE cache.**  Both DeepSeek-V4.1 Engram (Q5_K
  256-wide) and qwen4exp PLE (IQ4_NL 160-wide) read random rows of a huge
  read-only GGUF table on the host through
  `src/engine/engram_cache.{h,cpp}`.  The generic file contains no architecture
  names, model branches or architecture env prefixes
  (`ci/check_arch_boundaries.py` checks it); each architecture wrapper parses
  its own env and keeps row hashing/apply in its own layer.  API:
  `init(model, wt table, head_dim, ram_mb, engram_options)`, `release()`,
  `ready()`, `io_mode()`, `uring_ready()`, `direct_ready()`,
  `fixed_buffers()`, `hits()`, `misses()`, `capacity_rows()`,
  `gather(const int32_t * rows, int n_rows, float * out, int
  out_stride_floats = 0)` and `prefetch(rows, n_rows)`.  IO selection is a
  static load-time option (`engram_options::io_policy`: `autoselect | pread |
  uring` plus `table_resident_at_load`): auto chooses buffered pread/mmap when
  `cap_ >= table_rows` (full-table RAM tier) or the arch wrapper declares a
  prefaulted table, otherwise disk-backed io_uring+O_DIRECT with clean
  pread/mmap fallback; there is no runtime mincore/page-cache probe.  The RAM tier is a
  power-of-two direct-mapped `tag(int64)+f32 row` array (slot `row & (cap-1)`,
  minimum 1024 rows); `clamp_ram` clamps the budget to 25% of physical RAM
  (DeepSeek true, qwen false), and `capacity_tag_bytes` preserves the historical
  4-byte qwen capacity estimate while the shared tag storage is int64.
  `gather` first copies hits (optionally in parallel via reentrant `par()`
  when `hit_threads > 1` and `n_rows >= hit_min_rows`), deduplicates unique
  misses, loads/dequantizes them with parallel pread workers (or batched
  io_uring), then installs in the caller's original miss order so direct-mapped
  collision owners and hit contents match the serial loop; duplicate rows are
  loaded once but still counted in `misses`.  Negative rows write zero.
  `out_stride_floats` lets callers place rows in a wider layout (qwen passes
  the PLE `[token][n_embd]` layout; its current models are contiguous because
  `n_heads*head_dim == n_embd`).  The cache is read-only and process-wide:
  prefix-cache snapshots only capture per-sequence token history/state, never
  table rows.
- **DeepSeek wrapper defaults are unchanged apart from auto IO.**  `PF_DS41_ENGRAM_MB` overrides
  the profile default 32768 MiB (`0` keeps the disk/mmap tier only, negative
  keeps the profile default); allocation clamps to 25% of physical RAM and
  rounds down to a power of two (>=1024 rows).  `PF_DS41_ENGRAM_PREAD=1`,
  `PF_DS41_ENGRAM_PREFETCH=0`, `PF_DS41_ENGRAM_DONTNEED=1`,
  `PF_DS41_ENGRAM_MLOCK=0`, `PF_DS41_ENGRAM_DIRECT=1` and
  `PF_DS41_ENGRAM_IOURING_DEPTH=128` keep their historical defaults;
  `PF_DS41_ENGRAM_THREADS` (default 16) is passed to `init(..., nthreads)` and
  clamped 1..16.  `PF_DS41_ENGRAM_IOURING` unset is static auto: the 32 GiB RAM
  tier is smaller than the 126 GiB Q5_K table, so it resolves to the
  historical disk-backed io_uring+O_DIRECT path; explicit `=0` forces pread and
  `=1` forces uring.  `PF_DS41_ENGRAM_IO_AUTO=0` restores the legacy uring
  default when `IOURING` is unset (`IOURING` explicit wins).  `mlock` is
  nonfatal (warning) if the kernel/RLIMIT refuses; `DONTNEED=0` keeps buffered
  pread pages in the page cache; `PREAD=0` selects the mmap path and takes
  precedence over auto/uring.
  The remaining qwen4exp generic cache knobs are also exposed for ds41 A/B:
  `PF_DS41_ENGRAM_URING_BUFFERED` (default 0 = O_DIRECT; 1 = buffered
  io_uring), `PF_DS41_ENGRAM_MINCORE` (default 0), `PF_DS41_ENGRAM_PARDEQ`
  (default 1), `PF_DS41_ENGRAM_MAX_THREADS` (default 16),
  `PF_DS41_ENGRAM_HIT_THREADS` (default 1) and
  `PF_DS41_ENGRAM_MISS_MIN_ROWS` (default 65).  `PF_ENGRAM_SORT_IO` is the
  shared generic knob (default on) inherited by both arches.
- **Batched io_uring + O_DIRECT miss path (auto-selected for disk-backed
  tables; DeepSeek default path, qwen cold default).**
  When selected and an owning-shard fd is resolved, each burst of unique misses
  is submitted as one io_uring batch (depth option) through an O_DIRECT fd
  opened on that shard.  A row is read in an aligned file window (`align >=
  4096` from `st_blksize`, aligned `offset`/`length`, row at `delta`) into
  aligned arena slots; the arena registers as fixed buffers
  (`IORING_REGISTER_BUFFERS` / `IORING_OP_READ_FIXED`) when allowed and falls
  back to aligned `IORING_OP_READ` otherwise.  Rows are dequantized after
  completion is reaped; the RAM tier installs only after all rows are ready.
  Prefetch on the direct path issues one batched read that dequantizes and
  installs rows (`prefetch` on the buffered path uses
  `posix_fadvise(WILLNEED)`).  Setup/probe/O_DIRECT/read errors log the reason
  and fall back to parallel pread (when `pread` is on) or mmap; a failed batch
  is poisoned and never reuses an incomplete ring/arena.  The buffered path
  issues `POSIX_FADV_RANDOM`, parallel pread+dequant workers (`parde`,
  `parallel_miss_min_rows` threshold), optional `mincore` resident filter,
  and per-row `fadvise`/`madvise(DONTNEED)` after a miss when `dontneed` is on;
  `pread=0` dequantizes from the mmap.  O_DIRECT bypasses the page cache and
  needs no DONTNEED.
- **Measured A/B (qwen4exp PLE, design 18 §6.4).**  The shared cache is the
  qwen PLE RAM/disk tier; qwen defaults to static auto (`PF_Q4_PLE_IOURING`
  unset): disk-backed cold table -> io_uring+O_DIRECT, full-RAM or
  `PF_Q4_PLE_PREFAULT=1` resident-at-load -> buffered pread.  On the 2026-12-26
  bench-host A/B auto selected uring on cold cells (0/512 sampled pages) and
  pread on prefault cells (512/512); auto 1k cold gather was 711.9 ms vs
  forced pread 1111.3 ms, auto warm gather 21.8 ms vs forced uring 717.1 ms;
  4k cold auto 1648.8 ms vs pread 1790.9 ms, 4k warm auto 40.3 ms vs uring
  1509.5 ms (shared-host variance noted in design 18).  `PF_Q4_PLE_PREFETCH`
  is opt-in.  `tests/engine/test_engram_cache.cpp` pins collisions/dedup/cap0/
  out_stride/prefetch/pread/mmap/uring fallback/stats/parallel hit plus static
  auto selection (full RAM tier, caller resident flag, explicit overrides,
  PREAD=0 mmap, O_DIRECT fallback); `test_ds41_engram` and
  `test_cpu_ds41_units` pin DeepSeek options/defaults and behavior.
- `PF_DS41_DENSE_Q8=0 PF_DS41_DENSE_Q6=0` restores the old raw dense GEMV for
  A/B; `PF_DS41_DENSE_STORE=0` disables the oneDNN stores entirely.
- `PF_DS41_IQ2` raw GEMV now covers IQ3_XXS (type 18) and IQ3_S (type 21), with
  a host-dequant correctness test in `test_ds41_ops`; `PF_DS41_SPLIT` defaults
  to 0 (non-split bank measured ~2x faster on decode than cross-card split).
