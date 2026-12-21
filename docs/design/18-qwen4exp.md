# 18 — Qwen3.8-Flash-Next (`qwen4exp`)

`Qwen3.8-Flash-Next-UD-Q4_K_XL` is the Qwen3.5 hybrid GDN/full-attention
trunk with hyper-connections, a per-layer n-gram embedding (PLE), query-side
sparse attention (QSA) and a 512-expert routed FFN.  It is the largest model
the engine runs: 104 GiB across four shards, of which 71.7 GiB is the routed
expert bank and 26.8 GiB the PLE table.  The dense trunk is only ~5.3 GiB, so
the model is host-RAM bound, not VRAM bound.

## 1. Geometry

| item | value |
|---|---|
| layers | 48 (36 Gated DeltaNet + 12 full attention, every 4th) |
| `n_embd` | 2560 |
| hyper-connections | `hc = 4` streams, low-rank gate 320 |
| routed experts | 512, top-10, FFN width 640, plus a shared expert |
| PLE | one layer, 16 n-gram-hash rows of a 160-wide table (IQ4_NL) |
| QSA | 128-wide indexer key, `compress_ratios = 4` pools (the code reads `q4_hp(hp).idx_kpool`, not a literal 4), top 2 048 keys |
| GGUF | 4 shards, UD-Q4_K_XL, `general.architecture = qwen4exp` |

Hyper-connections replace every layer norm.  The residual is `hc` parallel
streams `[n_embd][hc]`; a block mixes them through a grouped RMSNorm, the
320-wide low-rank gate and a per-stream scatter projection
(`hc_*_norm/down/up/inject`; the inject projection is `[hc_dim, hc]`).

## 2. Split GGUF loading

`gguf_file::load` recognises the `-NNNNN-of-MMMMM.gguf` suffix, opens every
sibling, and validates `split.no` against the file index and `split.count`
against the file names.  It then reserves one contiguous
`PROT_NONE | MAP_NORESERVE` range and maps each shard into it with
`MAP_FIXED` at a page-aligned slot.  The consequence is that
`tensor.data - map_base` remains a valid offset across the whole multi-file
model, so `dev_ptr`, page-out and the per-tensor upload path need no special
case.  The gaps between shards are padding, not file bytes.

`is_split()` is the predicate.  The single-blob upload **refuses** a split
file because its `memcpy` would read the `PROT_NONE` gaps; qwen4exp therefore
always takes the per-tensor (multi-device) upload, even when the layer map is
one GPU.  `drop_cache` translates a reservation-relative range into each
shard's own file range before `posix_fadvise`.

## 3. Forward path and placement

`q4_forward` walks the 48 layers itself.  HC/PLE do not fit the generic
`seg_plan` (one GEMV list per layer plus fixed epilogues), but the forward
reuses the existing GDN, attention, GEMV and paged-KV machinery.  The plan
builders and recorded decode graphs are deliberately skipped; the prefix cache
has its own hooks inside the walk (§3.4).
MTP is wired on the 35B variant (bundled NextN block + a Q8_0 sidecar, device draft + mode-2 verify; §12); the 104 GiB model's separate NextN head is not wired, so its `spec.mtp` stays false and `--mtp` prints one line.  DFlash has no q4
draft/verify path in this build; multimodal is routed through the model's own
chunker (§3.2).  The server's
q4 `prefill_batch` has no recorded variant, and batched q4exp decode is now
**measured and rejected**: two rows select ~20 distinct experts per layer
against ~10 each, so the routed-expert weight read doubles and the pair is
0.85x the throughput of decoding the two sequences one at a time.  The
scheduler caps qwen4exp at one row and serialises its sequences; see §7.1.
The scheduler's generic `prefill_batch` is not q4; it now routes qwen4exp prefill
through `prefill_text` for the whole remaining prompt (one scheduler chunk;
`q4_prefill_text` chunks internally at `kMaxB*kMaxT`).  A 2412-token server
request prefills in **41.7 s** (57.8 tok/s, one chunk) against **92.6 s** for
the old 32-token `prefill_chunk` workaround (**2.2x**), output md5 and sampled
ids matching the CLI; `PF_PFB_MAX_M=16` is no longer needed.  The 32-token vs
1024-token chunking shifts the QSA selector pools slightly (score cosine
0.9999945, max 0.0699, a few boundary pools), the known prefill accumulation
order; generated content matched.

The dense trunk is uploaded to the GPUs named by `--layer-map`; the PLE module
and the non-resident expert source stay in host RAM, and a routed pair with a
bank slot is computed on the card that owns it (a miss is uploaded from the
pinned source).  A `--layer-map` is synthesised when
none is given (two GPUs split the trunk evenly), but the recommended run is
explicit:

```bash
./build/sycl-infer \
  --model /path/to/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  --layer-map 0-19:gpu.0,20-47:gpu.1 --moe-vram-mb 17500 --cpu-threads 28 \
  --ctx 2048 --kv-type f16 gen --prompt "..."
```

Prefill measurements used `--ctx 4096 --kv-type i8`; both KV types work.

At startup the routed down bank is converted once to a symmetric int8 store
(per-32 scale): Q5_1's 32-value block is not a K-quant superblock and K=640 is
not a multiple of 256.  The host-resident expert, PLE and indexer pages are
then prefaulted (`PF_Q4_PREFAULT=0` skips it); a cold 4 KB fault per page
costs hundreds of ms/token at this model's expert traffic.

### 3.1 Model profile (M0+M1)

The architecture's policy is declarative: `src/model/model_profile.h` plus
`src/model/arch/qwen4exp/profile.cpp` (the registry rows in `model.cpp` point at the
const, and `model::load` requires the profile's key to be the GGUF's exact
`general.architecture`).  For qwen4exp:

| field | value |
|---|---|
| `fwd` | `hc_ple_qsa` (the model-owned walk; `generic_plan` is the shared `seg_plan`) |
| `residual` | hyper-connections, 4 streams, low rank 320 |
| `extras` | PLE on; QSA on, top_k 2048, pool 4, indexer 4 heads x 128 |
| `policy` | `max_decode_rows = 1`, prefill `whole_prompt`, prefix cache **yes**, auto layer map **yes** (`md_split_tiers`: 35B 17/40, 104 GiB even), md_splits **yes**, engram default 4096 MiB, `kv_tiers` (f16 <=64k, i8 >64k, i4 >256k by `n_embd`), and the forward mechanisms `decode_graph`/`ple_device`/`full_residency_slotmap`/`u4_expert_bank`/`bank_q5k`/`qsa_pool`/`qsa_sel_dev_depth` |
| `rep` | `sin_w8 = false`, `dnnl_int8 = false`, `raw_gemv_decode = true`, `split_per_tensor_upload = true` |
| `spec` | `mtp` stays false (generic NextN path), `mtp_owned` **true on the 35B** (bundled NextN + Q8 sidecar; §12), `dflash` false (no q4 draft path); multimodal **on**, `vision = qwen3vl`, routed through the model-owned chunker (the profile's `spec.mm_owned_prefill`) |
| `moe` | `runtime_bank` (not the generic three-tier cache) |

The engine stores `mp_ = m.prof` and every policy branch reads it:
`moe != engine_cache` turns the generic cache off (qwen4exp's bank owns every
slot), `policy.prefix_cache` turns on the checkpoint hooks of §3.4,
`policy.auto_layer_map`
synthesises a map when none is given, `policy.md_splits` keeps the multi-device
K-split on, `policy.engram_ram_mb_default` is the unset `--engram-ram-mb`
default, `rep.sin_w8` gates the `md_int8` path, `spec.mtp` prints the declared
reason and disables MTP before the `has_mtp` check, and the scheduler reads
`policy.max_decode_rows`/`prefill` (one row, whole prompt).  The generic
qwen35/qwen35moe profiles are `generic_plan`, engine-cache, chunk32 prefill,
prefix cache on, so their behaviour is unchanged.  `PF_MODEL_INFO=1` prints the
profile, policy, weights, capabilities and provenance; `test_model_profile`
pins the values.  The forward and prefix-cache dispatch reads the `arch_ops`
row (`engine::aops_`, `arch/arch_ops.h`: `prefill_text` / `prefill_mm` /
`decode_batch` / `run_head` and the `pc_*` hooks, selected by `mp_->fwd`; the
walk itself stays in `engine/arch/qwen4exp/forward.cpp` and its state in
`engine/arch/qwen4exp/{state,qsa_state}.h`): the policy is declarative, and the
forward is a runtime object reached only through the row.  The layer contract is
[24-arch-modules.md](24-arch-modules.md).

The profile is not a tuning store: per-card constants remain in the device
profile, and per-file/run values (expert plane strides, bank budget, KV type,
layer map, `TB` buckets, prefill chunk) stay arguments.  A model profile and a
device profile answer different questions: "what is this model and what may it
use" versus "how does this card run it".

### 3.2 Multimodal and the shared chunker

The text GGUF has no vision/audio tensors (the towers are separate mmproj
GGUFs, as for every architecture).  the qwen4exp profile declares
`spec.mm_owned_prefill`, and `generate_impl` then calls `q4_prefill_mm`
for the whole expanded prompt instead of one `kMaxT` row per `prefill_chunk`
(the generic loop would re-upload experts every 32 tokens and bypass the
HC/PLE/QSA state).  `q4_prefill_common` is the shared chunker: full `kMaxT` rows
use mode 2, the tail uses mode 1, and each chunk slices
`mm->mrope`/`mm->img_row` with `mm_write_step`, so an image block may span rows
without shifting a position or an embedding row.  With `mm == nullptr` it is the
old text path (same layout/positions), so text output is bit-identical.  The
decode loop sets `mm_decode_rope_` so `q4_forward`'s `step_info` reset does not
clear the per-step M-RoPE row; text-only runs and `reset_state` clear it.
`generate_mm` throws on media rows with no encoder output
(`has_encoded_embd`), which is the usual missing `--mmproj`/`--audio-mmproj`.
At startup the engine prints one `[mm]` line when the tokenizer has none of
`<|image_pad|>`/`<|video_pad|>`/`<|audio_pad|>`, so a media request fails at
prompt expansion with a clear message instead of a forward on an impossible
prompt.  `test_mm_step` (hermetic) pins the slice, a chunk boundary inside an
image block, and the error paths.

The shipped profile declares `vision = qwen3vl` and `spec.multimodal = true`;
the mmproj is the same `qwen3vl_merger` tower as the 27B (`clip.projector_type
= qwen3vl_merger`, `projection_dim 2560` = text `n_embd`).  Verified on the 2x
A770 box with `gen --image` and with `/v1/chat/completions` image parts: an
800x473 image produced 375 embedding rows and the text model consumed them.
**VRAM is the constraint**: the vision blob is ~866 MB and is uploaded to the
primary card.  A text-only `--moe-vram-mb 17500` run already sits at dev 0 own
15.9 GiB of a 15.47 GiB card, so a media request there dies with
`UR_RESULT_ERROR_DEVICE_LOST` in the first vision kernel (not a clean
allocation error).  Use `--moe-vram-mb 12000` for multimodal on 2x16 GB
(measured dev 0 own 13.15 GiB; the 800x473 image encoded in 6.5 s).  The
multimodal path bypasses the prefix cache (it is the single-sequence
`generate_mm` path).

### 3.3 Device-profile provenance (M0)

The qwen4exp-specific per-card numbers no longer live at the call sites:
`moe.cfg_gate`/`cfg_down`/`cfg_dec`, `moe.flat`/`flat_dec`,
`moe.dp4a`/`dp4a_dec`, `moe.upload_ring`, `moe.pf_wmin` and
`shape.w4_rows_per_wg`/`q8_rows`/`f32_rows` are fields in
`src/device/profiles/arc_a770.cpp`.  The A770 values are 43/43/0 (0 = decode
auto), 1/0, 1/1, 32, 24, 16, 512 and 128; the Iris Xe file carries the same
values but marks the whole `moe` group and the three shape fields **INHERITED /
UNMEASURED** - the expert tile's register constraint is shared, but the
bandwidth/occupancy balance that picked M=8 and the row thresholds that scale
with the EU count were swept only on the 512-EU card.  `PF_DEVICE_INFO=1`
prints the resolved groups.  The env remains the A/B; a field whose 0 is a
measured value (`cfg_dec` auto, `PF_Q4_F32_SPLIT=0`) reads the raw env with a
`-1` sentinel because `profile_int` folds env 0 into "unset".

### 3.4 Prefix-cache checkpoint

The generic checkpoint blob holds the GDN/conv state; qwen4exp appends its own
per-slot state to the same numbered checkpoint slot:

* the **PLE rolling history** (the last `(conv_k-1)*ngram` normalised rows,
  right-aligned, plus the previous-token ring).  A boundary's history is
  reconstructed from the chunk's `normed` rows and the pre-call copy of the
  slot's history, so no extra kernel is needed;
* the **QSA indexer pool and ring** (the raw 128-wide indexer keys, which are
  not in the paged KV and cannot be recomputed without the prefix hidden
  states).  `qsa_apply_update` snapshots them at each completed block whose
  `step_info::pc_row_slot` names a checkpoint;
* there is **no host attention mirror at all**: the host sparse path gathers
  the selected rows from the paged pool and dequantizes them, so a resume reads
  the same K/V the cold run did for any `--kv-type`.  The device sparse paths
  gather from the same pool.

`pc_serialize_state` appends both to the serialized record, so the RAM and disk
tiers round-trip a complete resume point.  A checkpoint resumes at **q4's own
chunk boundaries** (`kMaxB*kMaxT`, or `PF_Q4_PF_CHUNK` when the expert bank is
active) because the suffix must be prefilled with the same M the cold run used;
each internal chunk commits its end boundary as it finishes, and `pc_admit`
only accepts those prefixes.  Checking the deepest eight boundaries of every
chunk instead would steal the previous chunk's end checkpoint as the prompt
advances, leaving the cache with no resumable point.

Because the host sparse path reads the paged KV directly, a quantized KV type
is fully supported too (there is no pre-quantization mirror to lose).
Measured on 2x A770, text-only: `--ctx 2048 --kv-type f16`, a 1710-token
prompt prefills in 14.4-14.6 s with 1024 tokens resumed (31.8-64.0 s cold in the
same process), 32 tokens byte-identical.  `--ctx 4096 --kv-type f16`, a
3032-token prompt resumes 2048 tokens in 17.8 s (device QSA, 76.9 s cold) and
27.2 s with `PF_QSA_DEVATTN=0` (host gather, 88.2 s cold), identical streams.
`--ctx 4096 --kv-type i8`, the same prompt resumes 2048 tokens in 26.5 s
(87.2 s cold), identical.  The i8 host path decodes at ~0.15-0.22 s/token
(~5.3 tok/s at ~2.5k context; QSA ~45 ms/token, gather ~19 and f32 attention
~14) against the f16 device path's ~0.11-0.15 s/token (~7.7 tok/s); its
480-token sparse prefill chunk is 12.7 s against 8.5 s.  The i8 cell needs `--moe-vram-mb 12000` at ctx 4096:
the 17500 bank is already over the 15.47 GiB card by ~0.4 GiB and the sparse
chunk's expert uploads fault (`UR_RESULT_ERROR_DEVICE_LOST`).  The server
reports the match in `usage.prompt_tokens_details.cached_tokens` /
`prompt_cache_hit_tokens`.

## 4. QSA

The selector runs on the host (`src/engine/arch/qwen4exp/qsa.cpp`).  The attention over the
selected keys runs on the host for CPU, non-f16 KV, a non-256 head and the
`PF_QSA_DEVATTN=0` / `PF_QSA_PF_DEV=0` A/Bs, and on the device for the f16 GPU
sparse paths (one token via Stage 2, a whole prefill chunk via Stage 3 below).
The host path keeps **no** K/V mirror: `qsa_gather_positions` copies the
selected rows out of the paged pool (one D2H per touched block, plus the scale
plane for i8/i4) and dequantizes them into a compact f32 buffer, so the host
and device paths see the same stored values.  A prefill chunk gathers the
union of its rows' selections once per layer, then maps each row's selection
into that buffer.  Either path writes the result back for the existing `wo`
GEMV.  The cache stores the **raw** indexer key (the reference pools raw keys
before `k_norm`+RoPE), and the top-2048 selection is a `std::partial_sort` with
ggml's comparator.

Up to 2 048 keys the reference's selection covers every key, so the dense path
is exactly equivalent.  Above it the sparse path runs and appends the
incomplete tail.  Measured against llama.cpp layer 3 at 2 062 tokens: q/mixed
cos 0.9999, indexer score corr 0.9994.  The top-512 sets differ by one
boundary pool (fp accumulation order), so bit-exactness is not claimed.
`PF_Q4_QSADBG` and the `PF_QSA_*` dump knobs are diagnostics.

**The pool width is `q4_hp(hp).idx_kpool`, not a literal 4.**  `qsa_pool_div()` returns
`idx_kpool > 1 ? idx_kpool : 4` and every pool expression uses it: the pool
array and per-slot ring, `pos / kp`, `pos % kp`, the pooled key's RoPE position
`pos - (kp - 1)`, `n_pool_max = idx_top_k / kp`, the selected range `p*kp + j`,
and the incomplete tail.  The old `/4` arithmetic was invisible on this file
(its `compress_ratios` is 4) but a model that pools 8 would have selected the
wrong key set while still running.  `kp = 4` is bit-identical to the old code:
`1/4` is exact and the four-term sum keeps its order.  The guard is
`assert(kp >= 2)` plus a grep guard - no `/ 4`, `% 4` or `* 4 +` pool
arithmetic may remain in `src/engine/arch/qwen4exp/qsa.cpp`.

**The recommended `--ctx 2048` decode does not run QSA**: `q4x_.qsa.on` requires
`max_seq > idx_top_k` and both are 2 048, so the 88.2 ms/token cell has no QSA
cost.  Measured at `--ctx 4096` (same weights, bank and TCP prompt), the host
call was **26.8 ms/token** and **23.7 ms of it was the four blocking D2H waits
per layer** (`memcpy().wait()` drains the in-order queue while the host MoE
would otherwise overlap the device), not the dots: indexer BF16 projection
3.0, mirror/pool update 0.08.  The payload is 744 KiB/token; the wait is mostly
the layer's own producers.  The fixes, in order, are in
`src/engine/arch/qwen4exp/qsa.cpp` / `src/backend/gpu/kernels/qsa.cpp`:

* enqueue the four copies and wait once: QSA **21.5 ms**, decode 106.4 ->
  **100.8** (both `[q4]` sums; the deferred rows below also give the true
  forward wall, because a deferred update moves work past the `[q4]` print);
* while `pos < top_k` (the selector is dense-equivalent, the common decode),
  defer the whole update: the copies are enqueued per layer and the last
  layer's event is waited **after the LM head has been enqueued**, so the
  projection and the mirror update run while the head is on the device.  QSA
  **6.0 ms of call time**, decode **97.4 on the `[q4]` sum and 101.1 ms of
  true forward wall** (93.8 / 97.5 with QSA off); `PF_QSA_DEFER=0` costs
  **2.0 ms/token** (wall 103.2).  The same path defers a prefill tail
  of up to `kMaxB` tokens: the 96-token cell's 29-token first prefill's QSA
  call goes 479 -> **62-65 ms** (copy 422 -> 9-10); larger chunks stay inline
  because their copies are bandwidth-bound (1.19 s per 1024 tokens);
* batch 8 output rows per job in the BF16 indexer GEMV and skip the q
  projection when no selector runs (80% of the rows): the dense 1024-token
  prefill chunk's projection goes **560 -> 91.5 / 55.4 / 44.9 ms**
  (scalar / AVX2 / AVX-512).

**AVX-512 pays only in the sparse path.**  Above 2 048 keys the selector and
the attention have to stay inline before `wo`, so the copies keep one wait per
layer (**32.2 ms/token** at 2 055) and the attention is the largest remaining
item:

| per token, 12 full-attention layers | scalar | AVX2 | AVX-512 |
|---|---:|---:|---:|
| sparse decode, ms/token | 203.6 | 183.8 | **180.0** |
| sparse attention, ms | 39.3 | 19.2 | **16.0** |
| selector (512 pools), ms | 1.73 | 1.24 | 1.30 |
| D2H copy wait, ms | 32.2 | 32.1 | 32.2 |
| crossing prefill chunk, attention ms | 208.0 | 79.3 | **68.2** |
| 1024-token dense prefill, indexer GEMV ms | 91.5 | 55.4 | **44.9** |

The selector (512 pools) is serial on
purpose: ~2.7 us/layer is below one thread-pool wake.  Against the scalar path
the AVX-512 run has score cosine **1.000000**, the **same 512 selected pools**
(512/512), a **bit-identical** layer-0 `mixed` dump and indexer q max|diff|
**1.2e-6**.  In the 96-token cell AVX-512/AVX2/scalar are indistinguishable end
to end (within a +-0.2 ms run spread) because the host work is hidden under the device tail;
the copy restructure is the win there, not the vector width.  The three forms
live in `src/backend/cpu/kernels/qsa.cpp`; `PF_QSA_ISA` isolates them.

**The 32.2 ms above is mostly a producer drain, not copy bandwidth.**  The
four D2H copies are 10,240 + 49,152 + 2*2,048 = 63,488 B per layer, i.e.
**744 KiB per token** over the 12 full-attention layers.  The host cannot run
the sparse attention before `qk_norm_rope` has produced Q/K/V and cannot run
`wo` before the attention, so the wait is the layer's own GEMV/rope/FFN, not a
PCIe limit; a second copy queue does not remove the dependency.  The low-risk
wins are pinned per-layer staging, splitting the `mixed` copy from the selector
(the selector only needs `mixed` and the indexer q), storing the host K/V
mirror as f16 (it is already f16-rounded; attention 16.0 -> ~9-11 ms), and
putting the deferred dense-prefill K/V copies on a per-device copy queue
(~1.2 s per 1024-token chunk).  **The mirror and both K/V copy queues were
later removed**: the host sparse path now gathers/dequantizes the selected rows
from the paged pool in `qsa_gather_positions` (§3.4), which is why a prefix
cache resume works for a quantized KV type.  Removing the 16 ms host sparse attention needs
the device gather + `attn` path (Stage 2) with the selector left host-side;
that changes the accumulation order and needs a sparse-stream oracle.
(`PF_CPU_ISA` also scalarises the MoE/HC/PLE and is not an A/B of this path).

**Stage 1 (2026-10-27, mirror later removed).**  The low-risk items were
implemented in `src/engine/arch/qwen4exp/qsa.cpp` / `src/backend/gpu/kernels/qsa.cpp`: per-layer pinned USM staging for the
four D2H buffers and `attn_out` (a pageable `std::vector` D2H is synchronous, so
even the deferred copies blocked the host), an f16 host K/V mirror
(`PF_QSA_F16MIR`, since removed) and `PF_QSA_COPYQ` (since removed) putting the
dense big-chunk K/V copies on a per-device in-order copy queue with a guard
before the next attention layer.  The current host path keeps no mirror: it
gathers the selected rows from the paged pool.
The `--ctx 4096` numbers: short dense QSA call 7.17 -> **1.67 ms**; 1024-token
dense chunk 1434 -> **56 ms steady** (first chunk 279-322 including the mirror
allocation; ~1.38 s saved per chunk); sparse decode attention 13.0 -> **8.0 ms**;
crossing-128 attention 842 -> **552 ms**; output md5 and selector pools
byte-identical.

| short cell (96-token decode, `--ctx 4096`) | `[q4]` sum | true wall | QSA call |
|---|---:|---:|---:|
| QSA off (`--ctx 2048`) | 93.8 | 97.5 | - |
| QSA on, four waits per layer (first measurement) | 106.4 | - | 26.8 |
| QSA on, four copies -> one wait per layer | 100.8 | - | 21.5 |
| QSA on, deferred update, scalar | 97.3 | - | 6.1 |
| QSA on, deferred update, AVX2 | 97.3 | - | 6.1 |
| **QSA on, deferred update, AVX-512** | **97.4** | **101.1** | **6.0** |
| QSA on, `PF_QSA_DEFER=0`, AVX-512 | 99.5 | 103.2 | 20.2 |

The deferred call is `copy=5.25` (the single end-of-forward event wait),
`gemv=0.77/0.75/0.71` (bf16 indexer projections; the q projection - 80% of the
rows - is skipped while no selector runs) and `upd=0.05` for
scalar/AVX2/AVX-512.  The 93.3 ms `--ctx 2048` cell is unchanged (QSA off); at
`--ctx 4096` the dense-equivalent update is deferred under the LM head, so the
96-token cell also stays at 93.4 ms.  A
pre-existing lifecycle bug was found and fixed: `q4x_.qsa.cache` was not cleared by
`engine::zero_slot`, so a server reusing a slot above `idx_top_k` could read the
previous sequence's state.  `engine::qsa_reset_slot` now flushes, clears the
pending entries and destroys the per-slot pool/ring from `zero_slot` and
`reset_state`; QSA-off is a no-op.  Verified on the q4 server with three
sequential slot-0 requests: B1 == B2, A differs, 12 layers cleared, B1/B2
selector dumps byte-identical; the QSA-off and short QSA-on md5s are unchanged.
A prefix-cache resume at position > 0 needs saved QSA state, which §3.4 now
checkpoints (the indexer pool/ring); the attention reads the restored paged KV
directly.  The q4 server uses the whole-prompt q4 prefill
(no `PF_PFB_MAX_M`; 2.2x; §7.1).

**Stage 2 (`PF_QSA_DEVATTN=1`, default on for f16 GPU sparse decode).**  The host selector/indexer/raw-key
pool is untouched; for sparse decode (`need`, n_tok==1, GPU, f16 KV, head_dim
256) the selected rows are gathered into a compact f16 pool and the existing
device `be.attn`/`attn_combine` runs with a device scratch `step_info`;
`attn_combine` applies the QBUF sigmoid gate once and `wo` follows.  Measured on
2412-token sparse decode: QSA call **42.31 -> 35.29 ms**, decode wall
**164.97 -> 154.01 ms** (-6.6%; median 162.42 -> 153.32), QSA `attn`
**7.99 -> 3.04 ms**, `copy` unchanged 26.7; the 32-token stream is identical,
the 16-token logits agree 16/16 top-1 (max KL 0.00391), the selector score/pools
are byte-identical, and the one-layer ATTN_OUT/`wo` cos is 0.999999919 /
0.999999788.  `--ctx 2048` QSA-off and `--ctx 4096` short md5s are unchanged.
Caveats: there is no main K/V mirror, so a post-decode sparse prefill needs no
rebuild (the host path and the device prefill path both read the paged pool);
`head_dim != 256`, i8 and CPU use the host Stage 1 path, which gathers and
dequantizes the selected rows (sparse prefill has its own device path for f16,
Stage 3 below); the first device token allocates ~17 MB/device (~9.8 ms).
Default on for f16 GPU sparse decode on prompt->decode flows; `PF_QSA_DEVATTN=0`
keeps the host Stage 1 path.

**Stage 3: sparse prefill on the device (`PF_QSA_PF_DEV`, default on).**  A
sparse prefill chunk (`n_tok > 1`, `pos > idx_top_k`) used to run the host
attention over the mirror once per token - 4.6 s of QSA attention on the
1024-token crossing chunk and 2.3 s on the 576-token tail of the 3660-token
prompt below.  The selector is still the host one (same `std::partial_sort`
comparator, now run with `par(n_tok)` over independent rows into per-layer
pinned buffers), so the selected sets are bit-identical.  `qsa_devattn_prefill_run`
copies the ids and counts once per layer and then walks `cap_wave` rows per
wave:

* `qsa_sinfo_multi_launch` makes each row a one-token sequence whose position
  is its selected-key count and whose slot is its row index;
* `qsa_gather_rows_launch` compacts each row's selected paged-KV rows into its
  own slice of the compact pool (row `r` owns blocks
  `[r*cap_blocks, (r+1)*cap_blocks)`; the block table is the identity with a
  `cap_blocks` stride);
* the ordinary `attn`/`attn_combine` run over it with `partials_dec` and the
  decode split count (`PF_QSA_PF_NSP` may lower it).

One slot per chunk is required (a mixed-slot chunk falls back to the host
path).  The gate is GPU + f16 KV + `head_dim == 256` + `n_tok <= kMaxB*kMaxT`;
dense forwards (`pos <= idx_top_k`) never enter it.  `PF_QSA_PF_WAVE` (default
8) sets the compact-pool rows; its cost is
`wave * 65 * n_head_kv * 32 * head_dim * 2 * 2 B` of VRAM (77 MB/device at 8)
plus the per-layer pinned selection staging (8.5 MB/layer at `kMaxB*kMaxT`).

Measured 2026-11-03 on 2x A770, the 3660-token `/tmp/prompt4k.txt` cell
(`--ctx 4096 --kv-type f16`, `--moe-vram-mb 17500`, 28 threads, tail-skip 0,
one process per cell, two interleaved reps; the chunk wall is the `[qsa] fwd
wall` sum, not `[q4] rest`, which excludes async device work):

| | `PF_QSA_PF_DEV=0` | `=1` |
|---|---:|---:|
| QSA-call wall, sum | 75.47 s | **67.83 s** |
| post-load process wall | 80.88 s | 72.87 s |
| chunk 3 (1024, sparse) wall | 24.13 s | 19.05 s |
| chunk 4 (576, sparse) wall | 14.82 s | 12.26 s |
| QSA attention, chunk 3 / chunk 4 | 4.64 / 2.30 s | **0.046 / 0.026 s** |
| QSA selector, chunk 3 | 1.50 s | 0.13 s |
| decode median | 131-149 ms | **113 ms** |

The QSA-call wall falls 7.6 s and the post-load process wall (prefill + 16 decode) 8.0 s; the current warm 3,660-token prefill-row sum is 65.4 s (55.9 tok/s) on the final build.  The QSA call itself falls to ~1/100; what
remains of the crossing chunk is the gather's D2D traffic (each row re-gathers
its ~2 080 keys) and the existing paged attention.  Decode is unchanged (its
113 ms matches the cell without the new path; the 131-149 ms spread of the
host-prefill cells is the expert bank state the different prefill leaves).

**Stage 4: the whole sparse-prefill selector on the device (`PF_QSA_PF_SEL_DEV`, default on).**
Stage 3 kept the selector on the host: for every sparse chunk the host drained
the in-order queue between a layer's rope and its `wo` (the `copy` phase), ran a
BF16 indexer GEMV, a per-row score and a `std::partial_sort` top-k, then handed
the ids back for the device attention.  On the 16k 35B cell that is ~836 ms of a
~2 450 ms chunk (copy 138, gemv 140, upd 34, sel 490, attn 49), and the selector
is the expensive half because the 2 MB indexer pool is scored once per *row*
(1 024x per layer) on the host.  Stage 4 moves all four phases onto the card:

* `qsa_indexer_batch_launch` projects the whole chunk: one work-group per token,
  the `mixed` activation staged in SLM, one sub-group per output row (coalesced
  weight reads, the activation read once instead of 640x).  Its dot order is the
  same as `qsa_indexer_launch`, so the prefill q/k agree with the decode
  indexer.
* `qsa_idx_update_batch_launch` completes every pool in parallel from its `kp`
  raw keys instead of walking the chunk on one work-group; only the first pool
  may straddle `pos0`, and its pre-chunk members are the handed-off ring cells.
  The final `kp` tokens are written back to the ring afterwards.
* `qsa_score_rows_launch` scores eight pools per work-group with the q row in
  SLM and a 32-lane dot (the per-(row,pool) form was latency-bound on a 512-long
  dependent FMA chain and uncoalesced pool reads).
* `qsa_topk_rows_launch` runs the same radix select / canonical expansion per
  row that `PF_QSA_SEL_DEV` uses for decode.

The selected rows feed the existing `qsa_devattn_prefill_run` gather/attention
without a host `sel` round-trip.  The device ring/pool is the owner while the
path runs; the host `slot_state` is synced back lazily (`qsa_idx_sync_host`)
before the host selector/update first touches the slot, so **decode keeps the
proven host selector** (the path is independent of `PF_QSA_SEL_DEV`).  Each
batch/rows kernel is compared to its single-token form in
`test_kernel_units_moe_qsa`; the 2064-token `test_decode_vs_prefill` case is
byte-identical with and without the path (the `prefill` and `decode` argmaxes
match to the digit).

Measured 2026-12-10 on 2x A770, `--layer-map 0-19:gpu.0,20-39:gpu.1`,
`PF_PREFIX_CACHE=0 PF_MOE_VRAM_MB=22000`, one process per cell, AOT:

| prefill tok/s | 1k | 8k | 16k | 64k |
|---|---:|---:|---:|---:|
| host selector (`PF_QSA_PF_SEL_DEV=0`) | 1021 | 516 | 465 | 410 |
| device selector (default) | 1017 | **616** | **575** | **546** |

Decode is unchanged (the host selector runs on the synced pool): 16k 22.8 tok/s,
64k 17.4 tok/s, 1k 28.5.  Per-chunk device QSA cost at 16k (PF_QSA_PF_SYNC, a
diagnostic that serialises the queue and so over-counts): indexer 177 ms,
update 3 ms, score+topk 30-42 ms, gather+attn enqueue 70 ms, against the
pre-optimisation 262 / 215 / 150-367 / 72.  The remaining indexer cost is the
weight stream re-read once per token; it is the next target, not a correctness
question.  `PF_QSA_PF_SYNC` never belongs in a throughput number.


**i8 KV and the long-context staged selector pool (128k).**  Stage 4 originally required f16
KV: the compact gather copied `sycl::half` and the compact pool was allocated f16-sized, so the
128k cell - which must run **i8** because f16 KV OOMs - silently fell back to the host selector
and the host attention.  At 128k that host path is **63.7 tok/s** (measured 2026-12-11, same
binary, `PF_QSA_PF_SEL_DEV=0 PF_QSA_PF_DEV=0`): the host `sel` grows 0.9 s -> 14.6 s/chunk as the
pool grows 4k -> 32k (it re-scores the whole pool once per row and re-reads it from RAM) and the
host attention is ~7 s/chunk, so the prefill takes ~34 min.  Two changes fix it:

* **The compact gather is dtype-generic.**  `qsa_gather_launch` / `qsa_gather_rows_launch` take
  the per-row byte count and the i8/i4 per-32 fp16 scale plane, and the compact pool is
  allocated in the native dtype.  The ordinary scale-aware attention kernel reads it with the
  identity block table, so i8 takes the same device path as f16.  `qsa_half_trunc` reproduces
  `ggml_float_to_half`'s truncation (a `sycl::half(float)` cast rounds and differs by 1 ulp), so
  the device pool stays bit-identical to the host's.
* **`PF_QSA_PF_STAGED`: one staged pool per device for long context.**  The per-(layer, slot)
  f16 pools are ~40 MB/card at 128k and do not fit beside the committed i8 KV (1.3 GB) and the
  full-residency expert bank (~15 GB).  The staged form keeps the host pool authoritative: the
  host applies the chunk update from the device-computed raw indexer keys (0.5 MB D2H + the same
  `qsa_apply_update`), then stages the current layer's pool into ONE per-device f16 buffer
  before the score.  Selection and attention run in 16-row tiles, so only one tile's ids/scores
  are live (`dsel`/`r_scores` are tile-sized; the 128-row tile was 2^27 work-items and the
  backend rejected it).  The per-layer form is kept for <= ~80k because it avoids the host
  round-trip and is faster there.  `PF_QSA_PF_STAGED` is auto-selected from the per-device pool
  estimate (staged when it exceeds 28 MB/card) and `=0/1` forces it.

Measured 2026-12-11, 2x A770, `--layer-map 0-19:gpu.0,20-39:gpu.1`, `PF_PREFIX_CACHE=0
PF_MOE_VRAM_MB=22000`, `--engram-ram-mb 20000`, AOT, greedy, one process per cell:

| prefill tok/s (i8) | 1k | 16k | 64k | 128k |
|---|---:|---:|---:|---:|
| per-layer device pools (default <= 64k) | 1017 | **639** | **603** | - (does not fit) |
| staged (auto at 128k) | - | - | - | **438.6** |
| host selector before (`PF_QSA_PF_SEL_DEV=0 PF_QSA_PF_DEV=0`) | - | - | - | **63.7** |

The f16 per-layer path is unchanged: 16k **616** / 64k **579** tok/s.  Per-chunk QSA at 128k
(`PF_QSA_TIME=1`; `upd` includes its host wait, the others are enqueue): chunk 3 total 418 ms
(gemv 3.8, upd 190, sel 36, attn 185), chunk 128 total 477 ms (gemv 0.5, upd 360, sel 23,
attn 110).  The per-chunk total grows only 1.14x over the run (the `upd` growth is the staged
pool H2D plus one queue drain per layer), versus the host path's 22.7 s.  The compact attention
and the staged selector produce the same stream: `test_decode_vs_prefill` passes 8/8 with
`PF_QSA_PF_STAGED=0` and `=1`, and the 2064-token case is byte-identical to the pre-change
argmaxes.

**Direct-selection sparse prefill (`PF_QSA_DIRECT`, default on, 2026-12-21).**
The sparse prefill wave used to copy each row's selected paged-KV rows into
the compact pool (`qsa_gather_rows_launch`) before `attn`/`attn_combine`: at
the 16k shape (8 rows/wave, nsp 32, ~2051 keys) the gather alone measured
33.1 ms per attention layer (f16) and 18.2 ms (i8), on top of classic
attention 29.4/33.9 ms and combine 4.7 ms.  `qsa_attn_direct_launch` now
consumes the same `dsel`/`dcounts` and `src_table` and resolves each
selected key (`sp = sel[r][kk]`, block `src_table[sp/32]`, offset `sp%32`)
directly inside the attention warp, with the classic arithmetic per
(row, head, split) in the same split/key order.  The partials are therefore
bit-identical to gather + classic attention: `test_kernel_units_moe_qsa` runs
both for f16 and i8 with a non-identity source table, ragged counts and block
crossings (`qsa_attn_direct_launch` `max|diff|=0`).  Both prefill entry points
(`qsa_devattn_prefill_run` host-selected and `_run_dev` device-selected, plus
staged tiles) use it when `head_dim==256`, K/V dtypes are equal and f16 or
i8; `i4` (and mixed dtypes) keep the gather path, and `PF_QSA_DIRECT=0`
restores the old path.  `qsa_sinfo_multi_launch` still builds the wave
`step_info` consumed by `attn_combine`.  Probe (`dev/qsa_attn_probe`, 128
waves = one 1024-token attention layer): f16 gather+attn 67.2 ->
direct+combine 27.4 ms; i8 56.8 -> 35.1 ms.  Engine `bench_long` (2x A770 AOT
`acm-g10`, oneDNN 2026.1, 35B Q4_K_M, map `0-19:gpu.0,20-39:gpu.1`,
`PF_PREFIX_CACHE=0 PF_MOE_DOWN_I8=0`, depth = prompt tokens, tg32):
512 564.3 tok/s (baseline 570), 4k 732 -> **835.3**, 16k 657.5 -> **816.9**,
64k (i8) 643.0 -> **735.3** (same-session A/B; hash `4675731e8260d98c` both),
128k (i8) 518.5 -> **575.2**, stream hashes unchanged at 512/4k/16k/64k/128k;
decode path untouched.  Rejected in the probe: oneDNN XMX per row (M=8,
489 ms/layer i8), HPG-shared SLM staging (2x slower: scalar staging +
work-group barriers), 2/4 heads per warp (register spill, ~4x slower), packed
multi-warp work-groups (slower), nsp 24/40/48 (32 is the occupancy optimum),
key unroll 2/4 (neutral), lane-0 exp broadcast (25.5 vs 22.6 ms).

**Correctness and the old f16 rounding caveat (superseded).**  This paragraph
described the removed host mirror: it used `ggml_float_to_half` (truncating)
while the device KV store casts to `sycl::half` (round-to-nearest), a one-ulp
~6e-4 disagreement.  The current host path has no mirror; it dequantizes the
same paged K/V the device path reads, so that difference is gone and a
prefix-cache resume is exact for every KV type.  The historical measurement:
on a 2560-token prompt the only sparse chunk is the final 512-token one, so
chunks 1-2 take the same dense path in both cells: `PF_QSA_SCORE`/`POOLS`/`MIX`
are byte-identical, and the layer-0 attention over all 512 rows matched the
host attention to cosine **0.99999976** (mean 1.0, rel-RMS max **1.2e-6**) when
both read the same f16 K/V.  On the full 3660-token prompt the first-token
logits land on a near-tie - 760 vs 27775, margins 0.13 / 0.19, KL 0.0127 - so
the continuation differs; that is the same accumulation-order sensitivity the
Stage 2 decode already has.  A dense 512-token prompt's stdout is md5-identical
between the two cells.  `PF_QSA_ATTN_DUMP_ALL=1` writes every attention row (the
per-row oracle used above); the old `PF_QSA_F16RND` knob was removed with the mirror.

**Stage 4: device indexer (default on) and device selector (opt-in).**  The
host indexer GEMV read 39 MB/token of BF16 weights from the mmap and the host
selector scored every pooled key, so both grew with depth.  Two changes:

* **`PF_QSA_IDX_DEV` (default on).**  `qsa_indexer_launch` runs the two BF16
  projections on the card from the live `mixed` activation (the indexer
  tensors are already in `upload_device_weights`' per-device upload), applies
  `q_norm` + RoPE on the q rows, and enqueues only the 2.5 KB the host pool
  update/selector reads (iq 512 floats, raw ik 128).  It is launched right
  after `hc_mix`, so the wait is on this tiny chain, not on the layer's
  QKV/rope.  This replaces the 10 KB `mixed` D2H and the host GEMV.  The raw
  k still goes through the host ring/pool update, so its order is unchanged.

  Interleaved A/B, 3.6k `/tmp/prompt4k.txt` cell (`--ctx 4096`, f16, bank
  17 500, 28 threads, tail-skip 0, one process per cell, two reps each):
  decode wall **113.55 / 113.59 -> 110.21 / 110.24 ms** (-3.3 ms/token), QSA
  call 10.7 -> 7.1, `gemv` 3.81 -> 0.00, `attn` 1.15 -> 0.68.  At 14.6k
  (4x the prompt, `--ctx 32768`): **123.49 -> 119.73 ms** (-3.8).  The selected
  pool set is **identical**, the 32-token stream md5 is identical, q max|diff|
  is 1.2e-6 and the score max abs is 1.6e-5 (no boundary pool moved; the
  margin there is 4e-4).  The q max abs between the host and device indexers is
  7.0e-5 (the RoPE/bf16 dot reassociation) and the score max abs is 3.0e-5.

* **`PF_QSA_SEL_DEV` (default off).**  The raw-key ring and pool move to the
  card per (attention layer, slot): `qsa_idx_update_launch` writes the ring and
  completes a pool in the host's order when `pos%kp == kp-1`,
  `qsa_score_launch` is the per-pool rectified sum, and `qsa_topk_launch`
  selects the top pools with the canonical rank key (score descending, pool
  index ascending) via an 8-byte radix select plus an index sort, then expands
  them to the key list.  The host selector uses the same canonical rule, so
  host and device select the same set by construction.  The selected ids are
  consumed directly by the Stage 3 gather (no H2D).

  The device chain is not free: it competes with the routed experts.
  Interleaved at 3.6k: **110.2 -> 113.3 ms** (+3.1); at 14.6k it is a wash
  (**118.70 -> 119.02**) because the MoE grows by 8.4 ms while the host
  `rest` drops by 8.1.  So it defaults **off**; it remains as the A/B and as a
  possible lever on a config where the selector's host cost is much larger.
  Correctness is good: the selected set is identical at both depths (512/512),
  the score max abs is 6.4e-5 at 14.6k, and the 32-token stream md5 is
  identical.  Its VRAM is the pool `(max_seq/kp+1)*idx_head_dim*4 B` per
  (layer, slot) - 25 MB per active slot at 16k, 50 MB at 32k, 75 MB at 48k -
  plus a 2 KB ring and a per-device score/pool scratch (~65 KB at 32k); the
  one-time host->device pool handoff uses a pinned staging of
  `(pos/kp)*idx_head_dim` floats per device (1.9 MB at 14.6k).  The host
  ring/pool update (the step-2 path) is what runs with the default.

* **`PF_QSA_EARLY` (default on)** issues the per-layer `mixed` D2H right after
  `hc_mix` and the `sel` H2D without a host wait, so the copy overlaps the
  layer's QKV/rope instead of draining the in-order queue.  It is
  bit-identical (the 32-token stream md5 and the `PF_QSA_POOLS/SCORE/MIX/Q`
  dumps are equal) and worth **-3.5 ms/token at 3.6k (117.5 -> 114.0)**;
  `=0` restores the old placement and blocking waits.

## 5. PLE and the engram cache

The PLE layer hashes the token and its 16 n-gram context into 16 rows of a
160-wide table, projects them (`ple_key`/`ple_value`), gates them and applies a
depthwise convolution into the residual.  The host module is
`cpu_q4_ple_gate` + `cpu_q4_ple_apply`; `ple_conv1d` is `[kernel][channel]`
with `nb0 = kernel`, so tap `k` of channel `c` is `w[k + kern*c]`.

`--engram-ram-mb` (unset = the model profile's `policy.engram_ram_mb_default`,
4096 MiB; `0` disables) is a direct-mapped host-RAM cache of already
dequantized PLE rows.  The capacity is a power of two, the slot is
`row & (cap - 1)`, and the tag is the row id; a miss dequantizes from the GGUF
mmap, which is the disk tier.

### 5.1 What the PLE block actually costs (2026-11-01)

`PF_Q4_PLEFAULT=1` splits the block per token (`[q4ple] idx/gather/proj/d2h/
gate/apply/h2d`).  On the recommended config it was **3.94 ms**, and only
0.075 ms of that was the gather:

* **The engram cache's 1.5 % hit rate is capacity, not a bug.**
  `per_layer_token_embd` is IQ4_NL, **320,001,536 rows x 90 B = 28.8 GB**, and a
  token touches 16 rows = **1.44 KB**.  The index is `row & (cap-1)` with a
  default cap of 4,194,304 slots = **1.31 % of the rows**, and
  `--engram-ram-mb 16384` measures 4.7 % - i.e. `hit ~= cap/rows` exactly.
  There is no temporal reuse to exploit and the gather is 0.075 ms, so
  prefaulting 26.8 GiB (`PF_Q4_PLE_PREFAULT`) is not worth it.
* **`apply` was 1.90 ms against ~0.2 ms of work**, because each of its four
  10 240-element loops paid a `par()` wake + rendezvous of the 28-thread pool
  (**~0.5 ms per call** at this size; a pure 10240-float copy measured
  0.55 ms).  Regions whose **work** is <= `PF_Q4_PLE_SER_MAX` (65536 elements)
  now run on the calling thread: apply 1.90 -> 0.45 ms, block 3.94 -> 2.50 ms,
  **-1.2 ms/token, byte-identical**.  A prefill's 5.2 M-element regions still
  pool - the threshold is on the work, not on the job count, or loop 2 (only
  `n_tok*hc` jobs of `n_embd` elements each) would go serial at n_tok=512.
* **`proj` was 1.61 ms**: two host GEMVs over 34.8 MB at 21 GB/s.  The weights
  are already in the layer's VRAM (`upload_device_weights` covers
  `L.ple.key/value`), so `PF_Q4_PLEGPU=1` runs them with the existing Q8_0
  decode GEMV: **0.190 ms of device time = 183 GB/s**, 0 extra MiB, no extra
  D2H (the `to_host` the gate/apply path already did becomes the wait).  It is
  **-1.60 ms/token** and **opt-in**, because the device dot reassociates and
  the stream diverges at output token 38 on a genuine near-tie (the top two
  logits are 0.031 apart in both configs).

Measurement trap worth knowing: with a **cold** PLE page cache the gather is
10-12 ms/token (16 major faults), which swamps the 1.6 ms win - so both arms of
that A/B must run inside one lock, back to back.


## 6. Expert bank: per-expert LRU and two-pass prefill

The generic three-tier `moe_cache` is **inactive** on qwen4exp: the model
profile says `moe = runtime_bank`, so `engine.cpp` sets `moe_host_only_` and
`host_only = true`, the cache computes `total = 0`, and its device path lives
in `record_forward`'s `seg_plan` branch while q4exp uses its own layer walk.
The q4 path allocates its own banks:

* `--moe-vram-mb 17500` gives **121 slots per layer in 47 layers, 16.5 GiB**,
  including the four Q8_0-down layers 4, 30, 46 and 47 (the dedicated
  `moe_down_q8_0_launch`).  Only layer 2 stays on the host (Q5_K gate/up +
  Q8_0 down); its decode-only bank (`PF_Q4_BANK_Q5K=1`, 48 layers, 17.0 GiB)
  measured 107.2 ms against 93.3, so it stays off.  16000 gives 111
  slots/15.1 GiB and 101.2 ms; 17000 118/16.1 and 94.0; 18000 125/17.0 and is
  not faster than 17500.  The 17 500/121-slot point is the knee.
* The resident set is calibrated from the first prefill's routing and then
  maintained by an LRU.  The old eviction stopped at the first non-active slot
  instead of the least-recently-used one; fixing it cut misses **95 -> 58**
  and uploads **280 -> 169 MB/token**.
* The banked layers' expert planes are copied once into pinned host memory
  (`PF_Q4_PIN_SRC`, default on; 63.0 GiB for the 43 Q5_1-down layers, 69.8 GiB
  for all 47) and the H2D reads them directly, so there is no per-prefill
  staging memcpy.  With `PF_Q4_PIN_SRC=0` uploads go through the 32-slot pinned
  staging ring; a pageable `q.memcpy` from the GGUF mmap blocks the host until
  the queue drains and runs at ~2 GB/s (`PF_Q4_STAGE=0` restores it).
* A 512-token prefill selects up to **328 distinct experts per layer** against
  R=111, so the active set is split into batches of `<= R`, each with its own
  slot-map row and uploads.  Every `(token, expert)` pair is computed once.
  The token-row activation is **re-quantized at the start of every batch**,
  because `moe_actq_launch(A.h, ...)` overwrites the `A.xq/asa/xs` that
  gate/up reads.  `PF_Q4_PF_ONEPASS=1` restores the incorrect single pass.
  The batches are double-buffered and the next batch's expert planes are
  prefetched on a per-device in-order copy queue while the current batch's
  GEMMs run (`PF_Q4_PF_PIPE`, default on; `0` serial A/B); the kernels wait on
  that queue's event.  The exact next *layer* cannot be prefetched - its
  router needs the current layer's output - so the prefetch is the next
  expert batch.  Measured 544 tokens: MoE 13.44 -> 12.85 s in the first A/B
  (13.39 -> 13.34 s on a repeat, where the ~4 % drift exceeds the effect); the
  stream is identical.  That was before the pinned source and the Q8_0-down
  bank; together they remove the staging copy and four of the five host layers.
* With the pinned source, the 544-token prefill is 13.44 -> 12.31 s at 43
  layers, then 10.89 s MoE / 11.99 s prefill at 47 layers; the decode is 101.2
  ms/token against 103.7 with the staging and 121 on the 43-layer Q5_1 bank.
  `PF_Q4_PIN_SRC=0` is the A/B.

The bank is the shipped default and it is output-correct: `PF_Q4_FFCMP` gives
cosine 0.999999 for a banked layer.  The earlier "do not ship it enabled"
reading came from the stale `b.block` accumulator (the reduce accumulates) and
the K%256 down-row stride, both fixed above, not from the bank; `PF_Q4_BANK=0`
is the all-host A/B.  The bank's per-card knobs are the device profile's
`moe.*` fields (§3.3); `--moe-vram-mb` remains a run argument, not a profile
value.

Three kernels carry the bank's arithmetic:

* `moe_down_q5_1_launch` is the dedicated Q5_1 dp4a down (32-value groups,
  `NPB=8`).  The `m·xs` term is per group, carried on `lane%8 == 0` only; the
  first version counted it on every lane and was 8x wrong.
* `moe_down_q8_0_launch` is the Q8_0 counterpart: 34-byte blocks, signed
  weights biased by 128 inside dp4a (`q ^ 0x80`) and the `-128*sum(xq)` group
  correction on one lane; layer 4's FFCMP cosine is 0.999999.  It is what lets
  the four Q4_K/Q8_0-down layers bank.
* The generic down must accept K not a multiple of 256.  `moe_down_impl` used
  `n_ff_exp/256` as the row stride (2 for K=640) and read the wrong weights;
  the fix is `ceil(K/256)`, the real `quant_row_bytes` stride, masking past K,
  and a 256-byte guard on the bank.

### 6.1 CPU misses with GPU-first overlap (`PF_Q4_CPU_MISS`) — measured, rejected

Strata's CUDA path computes a non-resident expert on the host (`kind = -1` in
`expert_source.cpp`) instead of copying it.  The q4 port is behind
`PF_Q4_CPU_MISS` (default off): on a decode miss the pair is *not* uploaded;
the host computes it from the pinned source (the GGUF pages of a GPU layer are
released after the bank upload, so the mmap must not be read), stages the rows
in a pinned buffer and enqueues them into `A.acc` before `moe_reduce`.  The
resident grouped kernels are submitted first, so the host arithmetic runs under
them.  The host kernel matches the device's arithmetic: the activation goes
through the same per-32 amax/127 quantization (f16-rounded scale, the rule
`moe_actq_launch` writes), gate/up use the CPU's AVX-512-VNNI Q4_K row dot, and
down reads the native Q5_1/Q8_0 blocks (row-parallel; a row is 20 groups, so
the parallelism is over row chunks, not rows).  `=2` selects the existing f32
dequant path as the A/B.

The arithmetic is right and the performance is not.  One-layer probe (layer 0,
after a 16-token warm-up), vs the all-GPU bank: KL mean **1.2e-4**, max
2.0e-3, top-1 **40/40** (the first 16 steps, before the split starts, are
bit-identical).  That layer alone is a wash: frozen it misses 5.25/token
against 3.03 adaptive, but the host costs 2.52 ms and the layer wall is 2.69 ms
against the baseline's 3.1 ms - a per-miss win, erased at model scale by the
3.2x miss count.  The full cell is KL mean **1.9e-4**, max 6.4e-3, top-1
**96/96**, and `PF_Q4_FFCMP` reports layer 0 cos **0.999988**.  The last-32
wall is **148.1 ms against 99.3** (28 CPU threads; 227.1 at the default 14),
and 122.2 against 93.2 with `PF_Q4_TAIL_SKIP=7` (tail7, no longer the default).
The blocker is the resident
set, not the dot: the bank's hit rate comes from continuous LRU admission.
Frozen at decode step 16 (`PF_Q4_CPU_MISS_WARM`, default 16), it misses **156
of 460 pairs/token against 48.8** for the adaptive LRU, and a host miss costs
**0.58 ms in situ** at 28 threads (0.25-0.3 isolated) against the **0.52 ms
H2D it replaces**; the resident chain is only ~0.45 ms/layer, so there is
little to hide it under.  A 64-step warm-up narrows the loss to 115.3 vs
99.3 (MoE 94.7 vs 80.9 ms) but does not close it.  It cannot pay without admission, and admission puts
the upload bytes back.  `PF_Q4_CPU_MISS_LAYER=<il>` and
`PF_Q4_CPU_MISS_TIME` are the probe; the flag stays off.  The full table is in
[`../PERFORMANCE.md`](../PERFORMANCE.md) §4.4.

### 6.2 Placement and transfer details (2026-11-01)

* **R is per device.**  The budget is split evenly, but the two devices do not
  carry the same number of layers: on `0-19:gpu.0,20-47:gpu.1` device 0 owns 20
  and device 1 owns 28, so one `R` = the minimum left ~2.8 GiB of device 0's
  VRAM unallocated (104 slots/layer for both).  Per-device gives device 0 ~152
  and device 1 ~104 - fewer misses on the **slow** (x8, 5.17 GB/s) card at no
  cost on the fast one.  `q4_lru_age_`/`q4_lru_heat_` are now variable-stride,
  indexed through `q4_r_off_`; indexing them as `il * R` is wrong.
  `PF_Q4_PERDEV_R=0` restores the single-R behaviour.
* **The decode's expert H2D rides the per-device copy queue**, and the down
  plane is issued last and waited for only just before `down`, so ~1.2 MB of
  DMA runs under the gate/up GEMM.  Safe only because the router-ids `qd.wait()`
  drains the compute queue first - the previous layer's kernels must not still
  be reading a slot the copy overwrites.  Every path must still **upload** the
  down plane even when the split wait is off (`PF_Q4_DOWN_PREF=0`) or the copy
  queue does not exist (`PF_Q4_STAGE=0`); only the wait point may vary.
* **The routed-down int8 host store is built only for layers that do not run in
  the bank.**  It used to be built for all 48 layers at startup: **42.2 GiB and
  112.8 s** for a store only the non-banked layers (one, layer 2) and the
  `PF_Q4_FFCMP`/`PF_Q4_CPU_MISS` diagnostics read.  Selective: **1 layer,
  0.9 GiB, 0.5 s**; whole-run wall 200 -> 56 s and resident set 122 -> 80 GiB
  at that point (the current headline after the 2026-11-04 I/O pass is
  28.0-28.7 s warm / 109.4 s cold at 5.8 GiB peak RSS; §7.2).
  `PF_Q4_FFCMP` forces the full build, so the oracle's reference is unchanged.
* **The non-bank layer's shared expert used to be discarded.**  The non-bank
  path ended with an **unconditional** `from_host(dev, b.block, q4_host_out_)`;
  on the `sh_gpu` path that copies a stale host scratch over what
  `moe_gate_add_launch` just wrote, and `PF_Q4_DUMP=1` showed layer 2's
  `ffn_out` **bit-identical to its `moe_routed`**.  Removed.  This block's
  routed residual is computed on the *host*, so unlike the bank path it needs
  no `to_host` - adding one would overwrite it.

``moe_down_q5_1_launch`` now runs **NPB=1** by default (bit-identical, down
kernel 0.1875 -> 0.1674 ms/layer, decode 90.71 -> 89.41 ms/token, identical
md5).  The old NPB=8 came from a probe whose 12.29 MB working set was replayed
against a 16 MB L2 - see `docs/design/12-build-and-testing.md` §6.1.

### 6.3 Link-aware expert-slot skew (2026-12-17)

The 104 GiB file cannot fit its 71.7 GiB routed expert bank on two 16 GB cards,
so misses cross PCIe.  Two A770s in one box need not have the same link: one in
a x16 slot measures ~9.8 GB/s pinned H2D, one behind a x4-equivalent link
~5.1 GB/s (the device's 64-byte completion ceiling makes the measured ratio
~1.9x, not the nominal 4x).  A miss on the slow card therefore costs about
twice as much, so the slow card should own fewer layers and get more expert
slots per layer; the fast card takes more of the host-miss traffic.

* **Probe (`src/device/h2d_probe.cpp`).**  At startup, for a model whose profile
  sets `policy.link_aware_bank` (qwen4exp only) and whose routed-expert bytes
  exceed the total GPU memory, the engine measures each of `gpu.0`/`gpu.1`
  with a 64 MiB pinned-host -> device copy: one warm-up copy trains the PCIe
  link up from idle, then the best of three timed copies is the bandwidth.
  The Linux sysfs `current_link_width`/`current_link_speed` is **not** a usable
  input: an idle A770 reports x1 / 2.5 GT/s (and still did after the copy probe on
  the test box).  A failed allocation/copy leaves the split unchanged; the probe
  adds only ~0.05 s per device.
* **Auto split.**  `link_skew_layer_split` picks the `gpu.0` layer count from
  the measured ratio (clamped to `kMaxSlotSkew = 2.5`), pricing a layer as
  `dense_per_layer + R * slot_per_layer` from the loaded model so the dense part
  keeps the target slot ratio R_slow/R_fast = bw_fast/bw_slow.  On the 2xA770
  box the measured 1.90-1.92x turned the default 24/24 map into **17/31**
  (`gpu.0` is the 5.1 GB/s card).  The `auto_capacity` bank then fills each
  card: **R = 232 slots/layer x 17 layers on gpu.0, 121 x 31 on gpu.1**
  (ratio 1.92, 22.5 GiB total), versus 156/166 on the unskewed 24/24 map.
  An explicit `--layer-map` wins and skips the probe/skew.
* **Finite budget.**  With `--moe-vram-mb` the budget shares are weighted by
  `link_mult = bw_max/bw` (`PF_Q4_PERDEV_R=1`), and a clamped card's leftover
  budget is redistributed to the other card (water-fill), so the skew does not
  strand VRAM while respecting the requested ceiling.  On the same box,
  `--moe-vram-mb 17500` gives **17/31 layers, R=175/92** (1.90x) vs 24/24,
  R=121/121 unskewed, both using the full 17.0 GiB budget.
* **Switch and log.**  Enabled by default; `--no-expert-link-skew` disables the
  probe and tilt for an A/B (`[link] expert-slot skew disabled ...`).  Startup
  logs `[link] pinned H2D probe: ...`, `[link] expert-slot skew: ...`, and
  `[q4] link-skewed bank: dev0=... dev1=...`.
* **Measured (2x A770, AOT Release `acm-g10`, 2026-12-17)**, 662-token raw
  prompt, greedy, `--ctx 4096 --max-slots 1 --engram-ram-mb 65536
  PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_Q4_DEC_GRAPH=0`, one process per cell:
  * `--moe-vram-mb 17500`, 128 generated tokens: off 38.6 tok/s prefill,
    94.1 ms/token decode; on 47.8 tok/s prefill, 76.7 ms/token decode (both
    streams identical).  The faster link absorbs the shifted misses.
  * default `auto_capacity`, `PF_GEN_REPEAT=2`, 96 generated tokens, second
    repeat (bank warm): off 78.4 tok/s prefill, 70.3 ms/token decode; on
    82.6 tok/s prefill, 64.7 ms/token decode.  The first repeat includes bank
    fill and is noisier; the box drifts ~10%, so treat single-cell deltas as
    directional and repeat before quoting a binding number.
  The skew is an expert-slot tilt, not whole-layer no-LRU placement: whole
  layers measured 45.5 s prefill vs 39.6 s for the per-expert LRU because intra-
  layer routing is skewed and whole layers spend slots on cold experts (§9).


## 7. Measured (2x Arc A770, AOT Release)

**Current state, recommended config** (`--layer-map 0-19:gpu.0,20-47:gpu.1
--moe-vram-mb 17500 --cpu-threads 28 --kv-type f16 --max-slots 16`, tail-skip
0, `PF_QSA_IDX_DEV=1`, `PF_QSA_PF_DEV=1`, `PF_QSA_SEL_DEV=0`,
`PF_Q4_GEMV8_SPLIT_ROWS`/`WPR` at the profile's 512/8, `PF_Q4_HEAD_W4=0`):

| measurement | current |
|---|---:|
| warm prefill, 3 660 tokens (`--ctx 4096`) | **65.4 s (55.9 tok/s)** |
| warm prefill, 468 tokens (`--ctx 4096`) | **9.05 s (51.7 tok/s)** |
| decode, depth 512 (468-token prose, `--ctx 2048`, 95 steps, raw head) | **88.2 ms/step (11.34 tok/s)** |
| decode, depth 3 660 (`--ctx 4096`) | **110.2 ms/step (9.07 tok/s)** |
| decode, depth 14 607 (repeated text, `--ctx 32768`) | **119.7 ms/step (8.35 tok/s)** |
| startup, warm | **28.0-28.7 s** |
| startup, cold (page caches dropped) | **109.4 s** |
| peak process RSS | **5.8 GiB** |

The 14.6k prompt is synthetic (a repeated phrase); its routing is degenerate
and it is not comparable to a document.  One row per forward; MTP is gated off.
§7.2 has the per-stage budget of one decode step.

The 2026-10-27 archive table (former `0-23/24-47` map, tail-skip-7, the older
indexer and no QSA device prefill) is in [§10](#10-历史记录已废弃的设计与数字).

Correctness on the current config: `12 x 9` -> **108**, the TCP/UDP prompt is
coherent, the 27B `test_decode_vs_prefill` oracle is 8/8 OK, and `PF_Q4_FFCMP`
gives cosine 0.99998 against the host routed FFN (layer 4's Q8_0 down 0.999999,
layer 2's Q5_K/Q8_0 0.99995).  The profile/device/chunker changes add three
hermetic checks: `test_model_profile` (registry x exact profile keys and the
qwen4exp values), `test_mm_step` (the shared M-RoPE/image-row slice) and the
extended `test_dev_profile` (`moe.*`/`shape.*` on the A770, the Iris
inheritance and the unknown fallback).

### 7.1 Historical log (2026-10-27, old map / tail-7): batching, tail-skip, MTP and the prefill ceiling

> 本节是**历史日志**：旧 `--layer-map 0-23:gpu.0,24-47:gpu.1`、tail-skip 7（当前默认 0）、
> 2026-10-27。当前配置的数字见 §7 上表与 §7.2/§7.3 的 “current” 列；归档见 §10。

Unless a cell says otherwise: AOT Release, 2x Arc A770, `--layer-map
0-23:gpu.0,24-47:gpu.1`, `--moe-vram-mb 17500`, `--cpu-threads 28`,
`--ctx 2048 --kv-type f16`, `PF_PREFIX_CACHE=0`, one process per cell,
2026-10-27.  The deep-context cells use f16 KV; the 512-token prefill archive
is i8 and its decode is f16 (the f16 and i8 prefill rates agree, so
the KV type is not the difference).  [`../PERFORMANCE.md`](../PERFORMANCE.md)
§4.4 is the summary.

#### 7.1.1 Two-row decode: correct, but 0.85x

The q4 branch of `engine::decode_batch` sets one `step_info` row per sequence
and calls `q4_forward(0, n_rows, true)`.  `test_q4_batch` feeds both rows the
same teacher-forced stream, once decoded alone and once in one 2-row forward:

| | ms/step | tok/s | MoE | rest | upload |
|---|---:|---:|---:|---:|---:|
| row 0 alone | 95.96 | - | 80.08 | 12.51 | 132.5 MiB/step |
| row 1 alone | 80.55 | - | 63.88 | 11.36 | 61.3 MiB/step |
| **two alone (combined)** | **176.50** | **11.33** | - | - | 193.8 MiB/2 tok |
| **2-row batch** | **208.06** | **9.61** | 172.16 | 16.79 | **44.8 MiB/2 tok** |

The batch's MoE is **1.196x** the sum of the two singles: two prompts select
~20 distinct experts per layer against ~10 each, so the routed-expert weight
read doubles.  The dense trunk does amortise (batch `rest` 0.703x), but saves
only ~7 ms against ~28 ms lost in the experts.  The batch uploads **2.7x fewer
MiB/token** and is still slower, so it is weight-read bound, not H2D.  The LM
head runs at `TB=8` for two rows (the `q4_gemv_tb` bucket), so ~19 ms of the
residual is dead head work; removing it still leaves 0.91-0.94x.  Both rows are
numerically real and matched to their own baseline: top-1 **12/12** each, KL
mean **0.026** / **0.008**, max|dlogit| 2.28 / 1.16, no NaN, both rows moved in
11/11 step pairs.  A later run on the merged build measured 205.11 ms for the
batch against 169.58 for the two singles (**0.827x**).

| q4 server, two concurrent 32-token requests | aggregate | notes |
|---|---:|---|
| serialized one-row cap (shipped) | **5.40 tok/s** | req0 8.61 s, req1 11.84 s |
| serialized one-row cap + 28 threads | 5.57 tok/s | req0 8.31 s, req1 11.50 s; single 6.19 tok/s |
| round-robin one-row cap (tried, removed) | 4.33 tok/s | 14.79 s wall; two live sequences thrash the shared expert bank |
| one request at a time | 6.09 tok/s | 5.25 s for 32 tokens |

The shipped policy is **one row per forward**; the scheduler serialises
qwen4exp's sequences.  `PF_SCHED_MAX_DECODE` overrides the cap for tests.

#### 7.1.2 CPU threads and tail-skip

The default `PF_CPU_THREADS` is the physical-core count (14 on this 28-thread
box), but the host-side MoE/PLE/HC work scales with the logical count.  On the
96-token TCP prompt:

| threads | tail-skip | decode mean | wall (96 tok) | note |
|---:|---:|---:|---:|---|
| 14 | 0 | 120.7 ms | 20.95 s | default |
| 28 | 0 | 109.6 ms | 18.08 s | md5 identical; `rest` 23.22 -> 13.67 ms |
| 14 | 7 | 100.1 ms | 16.49 s | |
| **28** | **7** | **93.3 ms** | **15.52 s** | recommended; 10.7 tok/s |

The 93.3 ms cell is 28 threads + tail7 (no longer the default); the default-14
tail7 cell is 100.1 ms.  The server gains much less (5.40 -> 5.57 tok/s
aggregate; a single request 6.09 -> 6.19) because its q4 path is dominated by
the prefill and HTTP/sample path, and it still pays the one-row schedule.

Tail-skip (`PF_Q4_TAIL_SKIP=N` / `--q4-tail-skip N`, default 0 = the exact
expert set) drops a miss whose best rank over the batch is >= N: it stays
`sm[e] = -1`, contributes zero and is neither copied nor computed.  The
measurements below were taken at the old default, N=7, and are kept as
historical results.  It is a real approximation, gated on two prompts:

| prompt | top-1 agreement | first diff | KL at first diff | decode mean | wall |
|---|---:|---:|---:|---:|---:|
| short `The TCP/IP protocol is` | 28/29 steps | 28 | 0.029 | - | 14.35 -> **11.99 s** |
| 96-token TCP | 15/16 steps | 15 | 0.037 | 120.7 -> **100.1 ms** | 20.95 -> **16.49 s** |
| 96-token TCP, 28 threads, tail0 | - | - | - | 109.6 ms | 18.08 s |
| 96-token TCP, 28 threads, tail7 (no longer the default) | same stream as the 14-thread tail7 row | - | - | **93.3 ms** | **15.52 s** |

The first divergence was a near-tie in both (e.g. base 21.58 vs 21.07 with the
other candidate at 21.0); step-0 prefill logits had KL 0.019-0.021 with the
same top-1, and both outputs remained coherent.  The archive's 96-token cell
measured 93.6 -> **86.9 ms** (-7.2%), last-token upload **56.2 -> 32.2 MiB**
(-43%); rank 8 is 90.0 ms.  The default is now 0 (the exact expert set);
`--q4-tail-skip N` / `PF_Q4_TAIL_SKIP=N` opts back into the approximation, and
a performance-first decision accepts the near-tie flips when it is enabled.

#### 7.1.3 MTP verify gate: NO-GO

`test_q4_verify` prefills a 96-token warm prompt (bank calibration ~6.2 s), then
times a one-slot, n-consecutive-token `prefill_text` suffix (the existing mode-1
verify shape, LM head included) for n=1..6.

| run | n=1 | n=2 | n=3 | n=4 | n=5 | n=6 |
|---|---:|---:|---:|---:|---:|---:|
| warm, first gate | 257.8 | 318.0 | 416.4 | 427.7 | 496.8 | 496.9 |
| warm, merged build (tail7+28) | **234.2** | 295.5 | **375.6** | 392.1 | **434.1** | 462.4 |
| cold, merged build | 352.0 | 344.1 | 358.5 | 401.7 | 442.9 | 457.5 |

The kill thresholds were warm n=3 < 190 ms and n=5 < 230 ms; the measured
values are 1.9-2.2x over.  Even n=1 is 2.5x a plain token (93.3 ms), so the
existing mode-1 forward is not the verify shape.

> **MTP q4 result: NO-GO (2026-10-27).**  The verify gate (tail7, no longer the
> default, +28, warm)
> measured n=1/3/5 = **224.5 / 367.7 / 420.6 ms** (reproduced 368.3 / 418.7)
> against the kill lines 190 / 230; `PF_Q4_TIME` puts **207/331/403 ms** of the
> 232/368/447 ms forward in the FFN with only 150/436/576 MiB H2D, so the cost
> is the routed-expert compute/bank, not PCIe.  Each extra row is ~35-40 ms, the
> k+1 forward is 3.5-4.5x a plain token, and k=2/k=4 stay at 0.72x-1.0x even at
> the best measured acceptance; no k pays.  **No MTP code was added**; the
> draft semantics/state plan are design notes only.  The gate exposed two real
> q4 issues: `pos_of()` returned `pos[0]` for a multi-token mode-1 row (PLE
> positions after the first tail token; fixed to `pos[0]+i`, output
> byte-identical because PLE uses position differences), and
> `q4_hot_calibrate()` was dead code (wired at the first prefill behind
> `PF_Q4_CAL`, default off: +0.9-1.27 s wall, no decode-rate change).  The
> earlier 202/61 ms cold-bank claim was a load-time subtraction artifact; the
> actual first-32/steady is **94.4/94.1 ms**.

#### 7.1.4 The prefill ceiling

The 9.6 s warm 544-token prefill is ~4.3-4.9 s of expert upload (31-32 GiB at
6.9-7.9 GB/s), ~3.5-4.2 s of device MoE and ~1.1 s of non-MoE.  Host-spilling
the overflow experts has a ~0.25 ms/expert break-even against the existing
0.32-2.4 ms/expert path (no-go as a default), and a 2-chunk layer pipeline adds
~45% expert copies (+14.5 GiB, +1.9-2.4 s), so it lands at ~9.7 s, not 7.35 s.
A layer-map rebalance to the faster card drops R from 121 to ~103 and costs
~10% decode for ~0.2 s prefill.  **74 tok/s is not reachable on two cards**; the
warm prefill stays ~56 tok/s.

The server now uses the same whole-prompt `prefill_text`: 2,412 tokens in
41.7 s (57.8 tok/s) one chunk, against 92.6 s for the old 32-token
`prefill_chunk` workaround (2.2x), output md5/ids matching the CLI.  The
32-token vs 1024-token chunking shifts the QSA selector pools slightly (score
cosine 0.9999945, max 0.0699, a few boundary pools) - the known prefill
accumulation-order sensitivity; the generated content matched.

#### 7.1.5 Deep context (2026-10-27)

Conditions: the recommended 28 threads and tail7 (no longer the default), f16
KV, `--ctx 4096` for the
512 cell, `--ctx 32768` for 2,426 and 16,445, and `--ctx 65536` for the 48k
cell.  The 48k cell uses `--moe-vram-mb 16000` (111 slots/layer, 15.1 GiB)
because 17 500 MB does not allocate at that context; the other cells use
17 500 (121 slots, 16.5 GiB).  Prefill is the sum of the request's `[q4] fwd`
calls; decode is the mean of the `n=1` calls.

| depth | prompt | prefill | pp | tg | ms/step | decode steps |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 512 | 9.6 s (warm) | 53 tok/s | 10.70 tok/s | 93.3 | 95 |
| 2 426 | 2 426 | 45.4 s / 45.1 s (two reps) | 53.4 / 53.8 tok/s | 7.28 / 7.42 tok/s | 137.3 / 134.7 | 9 |
| 16 445 | 16 445 | 398.4 s | 41.3 tok/s | 8.24 tok/s | 121.3 | 9 |
| 48 139 | 48 139 | 1 343.8 s | 35.8 tok/s | 6.51 tok/s | 153.6 | 7 |

Raw runs:

* **512**: the 96-token TCP decode at `--ctx 4096` measured 93.56 ms over 95
  `n=1` calls (first 32 94.42, last 32 92.03), i.e. 10.70 tok/s.  The prefill
  (9.6 s warm for 512-544 tokens) is the archive i8 cell; the decode is f16.
  QSA is dense-equivalent at this length and its deferred update is hidden under
  the LM head.
* **2 426**: two reps of a 2×1024 + 352 + 26 prompt at `--ctx 32768`: prefill
  45.442 / 45.125 s, decode 137.29 / 134.70 ms.  This is the first sparse-QSA
  cell.  It is slower than the 16k cell, which is not a depth effect (both read
  2 048 keys); it was not bisected and is treated as routing/cache variance.
* **16 445**: a 16×1024 + 32 + 29 prompt at `--ctx 32768`, bank 17 500.  The
  `[q4] fwd` prefill sum is 396.66 s; the first content token arrived at
  398.37 s (the head and the first sample).  The 9 decode steps are
  `[143.8, 108.9, 134.2, 142.1, 119.7, 117.1, 119.7, 100.4, 106.0]` ms.
* **48 139**: a 47×1024 + 11 prompt at `--ctx 65536`, bank 16 000.  The 47
  prefill chunks sum to 1,343.79 s.  The 7 decode steps are
  `[204.2, 151.2, 127.9, 132.8, 136.3, 177.8, 144.7]` ms; the first step is
  cold and the spread is the bank/routing, so 153.6 ms is a sample, not a
  steady state.

**The sparse QSA path is not depth-flat.**  The selector scores every pooled
key before choosing the top 2 048, so its host cost grows with the key count
even though the device attention reads only 2 048 rows.  That is why 16k is
faster than 2.4k (bank/routing) but 48k is slower than 16k (selector): the
decode is 121 ms at 16k and 154 ms at 48k.  The prefill falls monotonically
with prompt length (53 -> 41 -> 36 tok/s) because each chunk attends to all the
KV before it.

### 7.2 The dense and startup passes: H2D ceilings, the expert GEMV, the dense floor (2026-11-01, startup rows 2026-11-04)

Unless stated otherwise: 2x Arc A770, AOT Release, `--layer-map
0-19:gpu.0,20-47:gpu.1`, `--moe-vram-mb 17500`, `--cpu-threads 28`,
`--ctx 2048 --kv-type f16`, 48-token greedy decode, one process per cell.
The box drifts ~3 % between runs; the cells below are alternating or
best-of-three.

| | before | after (current) |
|---|---:|---:|
| whole-run wall (48 tokens) | 7.350 s | **6.42 s** (-12.7 %) |
| startup to first token | ~200 s | **28.0-28.7 s warm / 109.4 s cold** |
| resident set | ~122 GiB | **5.8 GiB** |
| bank slots/layer | 121 (24/24 map) | 152 / 104 per device (20/28 map) |

Per-token stage budget measured with ablations (`PF_Q4_ABL_NOGEMV` /
`PF_Q4_ABL_NOMIX`) and barrier-pair segment timing (`PF_QSA_TIME`-style,
`PF_Q4_KTIME`, `PF_Q4_SEGTIME`):

| line | bytes/token | measured | floor | verdict |
|---|---:|---:|---:|---|
| dense GEMV stream (`pre`) | 3559.9 MB | 13.40 ms (266 GB/s) | ~12.5 (shape) | at floor |
| GDN + attention cores | - | 1.52 ms | - | small |
| PLE block (layer 1) | 34.8 MB + 16 rows | 3.94 -> **2.50 ms** | ~1.1 | was off; fixed |
| routed gate/up | 18.4 MB/layer | 0.115 ms (160 GB/s) | - | at floor |
| routed Q5_1 down | 12.3 MB/layer | 0.1875 -> **0.1674 ms** | ~79 GB/s | at floor |
| router GEMV `ffn_gate_inp` | 251.6 MB | 286 GB/s | 376 | 75 % |
| router fused selection | 2 KB | 0.0422 -> **0.0377 ms/layer** | - | latency-bound |
| LM head | 675 MB | 1.85 ms (364 GB/s) | 1.80 | at floor |

The dense part is **Q8_0/F32, not u4**: `rep.raw_gemv_decode` means every dense
linear is read in its raw GGUF type at M=1, so the stream is 3559.9 MB and not
5.2 GiB, and the M=1 rate is 294-364 GB/s rather than the 376 GB/s streaming
peak.  Against a shape-priced ~12.5 ms floor, 13.40 ms is 84 % - the earlier
"1.45x off a 14 ms floor" was comparing the whole `pre` against the GEMV-only
part and took the floor at the streaming peak.

**The x8 slot's H2D is at its protocol ceiling, and it is 64 B, not 128 B.**
Pinned bulk copy on the x8 card (root port `16:02.0`): H2D **5.186 GB/s**,
D2H **5.685 GB/s**, against a 7.877 GB/s encoded line rate.  Every element
advertises `MaxPayload 128` (the A770 and the retimer *capability* is 128, so
256 is impossible), and the root complex's **RCB is 64 B** (`LnkCtl` bit 3 = 0,
read-only), so a read completion carries 64 B: the TLP ceilings are **5.73
(writes) / 6.00 (completions)**.  D2H is at 99 % of its ceiling and H2D at
86 %; the last 14 % does not respond to 1/2/4/8 queues and threads, a device
kernel instead of `queue::memcpy`, OpenCL instead of Level Zero, or 2 MiB
alignment.  The config bits that would help (`RCB`, `MRRS`) are `EPERM` under
Secure Boot + `lockdown=[integrity]`.


What moved, and why:

* the routed-down int8 host store is built only for the non-banked layers
  (42.2 GiB / 112.8 s -> 0.9 GiB / 0.5 s) - most of the startup win;
* `R` is per device, so the 20/28 layer map stops wasting device 0's VRAM;
* the decode's expert H2D rides a per-device copy queue with the down plane
  waited for after gate/up, and `moe_down_q5_1` runs NPB=1
  (0.1875 -> 0.1674 ms/layer, bit-identical);
* the PLE host block's four `par()` calls were a 28-thread rendezvous each
  (-1.2 ms/token), and `PF_Q4_PLEGPU` moves its 34.8 MB projection to the card
  for another -1.60 ms/token (opt-in: not byte-identical);
* the fused router selection batches its SLM loads (-0.22 ms/token,
  bit-identical).

**What did not move, and why it cannot easily.**  The dense non-expert stream is
at its M=1 floor (3559.9 MB/token in 13.40 ms = 266 GB/s, LM head 364 GB/s =
97 % of the streaming rate), and the routed Q5_1 down is at the 24-byte-block
load-shape ceiling rather than a bandwidth one.  The x8 card's pinned H2D is
**5.186 GB/s** against a 6.00 GB/s 64-byte-completion ceiling - a protocol limit
(MaxPayload 128 is a hardware cap and the root complex's RCB is 64 B), not an
engine defect.  The candidate large change - a byte-neutral 128-value panel
repack of the Q5_1 down plane - was implemented and measured: it is
bit-identical and **slower** (0.1797 -> 0.2073 ms/layer), because bit-identity
pins the 4-byte-per-lane `qs` load shape; §9.1 has the numbers.

**Opt-in exception: the LM head has a native-u4 read (`PF_Q4_HEAD_W4`, default
0), and it is lossy.**  `setup_md_dnnl` already registers the `PF_HEAD_U4`
store for the head (default on), keyed by the host pointer; qwen4exp is the one
path that also keeps the raw head upload (`rep.raw_gemv_decode` skips both the page-out and
the upload's converted-tensor skip), so the q4 head keys the store on
`m.output.data`, not `wkey()`.  With the flag on, the mode-0 head quantizes the
activation in the split form (`do_split=true`, as `run_head` does) and runs
`gemm_w4` at M=1 (`K=2560`, `N=248320`); with it off the raw Q8_0 GEMV is
untouched.  Same binary, 96-token greedy on the cell above: the head-only
device span (`PF_Q4_HEAD_TIME`, barrier pair) is **1.885 -> 1.006 ms** steady
(**-0.879 ms/token**), 675 -> 397 MB of head stream at ~360-395 GB/s; the first
decode step pays a one-time ~12 ms first-use cost, so the 96-token average is
**-0.75 ms/token** (a run shorter than ~14 decode tokens is net slower; the
end-to-end wall is not the A/B number, because after the step-12 divergence the
two streams route different experts and their MoE time differs by more than the
head).  No VRAM/RSS growth: the store predates this change and the
split activation is the existing dnnl scratch (peak RSS 6 672 MB both arms).
Quality: before the streams split, per-step logits are mean|d| 0.136 / rms 0.17
/ cos 0.997; the greedy stream first diverges at step 12, where the raw head's
top-2 margin is **0.0015** (KL 0.017 at that step), and both outputs remain
coherent and on-topic.  The 1.85 ms head line in the table is the default raw
path and is unchanged.

#### Cold start: the pinned-source read was one serial memcpy (2026-11-04)

The 69.8 GiB pinned expert source was populated by one `std::memcpy` per expert
plane (141 calls, one host thread) out of the GGUF mmap.  On a cold page cache
that single fault path is the whole disk pass and it dominates startup, and
`page_out_host` then evicted the shards with `POSIX_FADV_DONTNEED`, so the next
start paid it again.  Three changes, all default on:

* `PF_Q4_PREAD=1` reads each plane **directly from its shard fd** into the
  pinned destination (`pread`), split over `PF_Q4_PREAD_WORKERS` (8) workers.
  The split GGUF already knows each tensor's shard: `tensor.data - shard.base`
  is the file offset, and a range that does not lie wholly inside one shard
  falls back to `memcpy` (the reservation's padding is `PROT_NONE` and is never
  read).  `=0` restores the serial memcpy.
* `PF_Q4_PREFAULT` now **skips** a banked layer's expert planes (they live in
  the pinned source, not the mmap) and the GPU-resident shared/router tensors;
  it keeps the non-banked host layer, the PLE table (opt-in) and the host QSA
  indexer.  `PF_Q4_PREFAULT_ALL=1` restores the old every-tensor touch.
* `PF_Q4_KEEPCACHE=1` (qwen4exp default) drops the PTEs but **not the page
  cache** in `page_out_host`, so a restart maps the shards instead of reading
  them.  The expert pages were already kept by the `!moe_resident` keep-set;
  this is what keeps the ~5 GB of dense weights warm across runs (~14 s).

Same box, same binary family, one process per cell, 2x A770,
`--layer-map 0-19:gpu.0,20-47:gpu.1 --moe-vram-mb 17500 --cpu-threads 28
--ctx 2048 --kv-type f16`, cold simulated with `posix_fadvise(DONTNEED)` on the
four shards after `sync`:

| arm | cold wall | pin phase (cold) | prefault (cold) | warm wall | peak RSS |
|---|---:|---:|---:|---:|---:|
| HEAD (serial memcpy, touch every tensor, evict) | **284.6 s** | ~247 s | 3.0 s | **56.4 s** | 76.1 GiB |
| pread only | 109.7 s | 64.9 s | 2.1 s | – | 76.1 GiB |
| pread + prefault skip | 114.6 s | 67.0 s | 1.4 s | 43.1 s* | 5.8 GiB |
| **pread + skip + keep cache** | **109.4-114.6 s** | **65.1-67.0 s** | **1.3-1.7 s** | **28.0-28.7 s** | **5.8 GiB** |

\* the next run after a `PF_Q4_KEEPCACHE=0` run; a second keep-cache run is
28.7 s.  The 56.4 s HEAD warm is the documented 52-55 s cell; the new warm is
not slower.

The cold floor is the **disk, not the engine**: this NVMe reads ~1.0 GB/s cold
sequentially, and 8 and 16 pread workers both measure 1.13-1.16 GB/s aggregate
(69.8 GiB / 1.15 GB/s ≈ 60 s).  One outlier cold run measured 142 s for the
pin phase under a transient; the two repeats are 65-67 s.  The old target of
25-35 s would need ~2.5 GB/s and is not reachable on this drive.

**Exactness.** Against a pristine HEAD build of the same commit (not just
knobs-off in the same binary): a 96-token greedy decode is **bit-identical at
every step** (`PF_DUMP_DEC_LOGITS`, 96/96 files) and the stdout md5 is
`e18cd2d7b663815ed68b7e1be1cdf695`; a 4212-token prefill's post-prefill logits
are bit-identical (`4940...` on the earlier build, `1efcbcd8...` on HEAD and
both new arms) with stdout `04399da0...`.  Within the new binary, pread-vs-memcpy
and keep-vs-evict produce byte-identical logits.  Steady-state decode is
unchanged (mean `[q4] fwd n=1` 97-112 ms/token, within run noise) and 4k prefill
per-chunk times are unchanged.

### 7.3 Historical depth cells, and the one-card experiment (2026-11-01)

Both cards, `--layer-map 0-19:gpu.0,20-47:gpu.1`, f16 KV, 28 threads, tail 7
(no longer the default),
`PF_PREFIX_CACHE=0`, one process per cell.  `pp` is prompt tokens over the
warm prefill (the `[q4] fwd n=<rows>` rows); `ms/step` is the mean of the
`[q4] fwd n=1` forward, skipping the first three steps while the bank warms.

| depth | prompt | pp | ms/step | tg | steps |
|---:|---:|---:|---:|---:|---:|
| 512 | 537 | 50.7 tok/s (10.6 s) | 93.6 | 10.68 tok/s | 23 |
| 16 037 | 16 037 | 48.9 tok/s (327.7 s) | 108.5 | 9.22 tok/s | 23 |
| 48 222 | 48 222 | 42.8 tok/s (1 126.8 s) | 108.5 | 9.21 tok/s | 11 |

The 48k prompt is a **repeated one-token word**: a 48k-token prose prompt is
~210 KB and a single argv entry is capped at 128 KB, so that cell's routing is
degenerate and its decode is not comparable to a document.  The 512 cell
reproduces in two consecutive runs (93.6 both); the prefill at 537 tokens
varies 49-51 tok/s and the same cell read 101.2 ms/step in a 31-step run, so
the bank's warm-up is the spread, not the engine.

**One card (the x16 slot).**  Hiding the x8 card and putting all 48 layers on
the x16 card (`ONEAPI_DEVICE_SELECTOR=level_zero:1`, `--layer-map 0-47:gpu.0`)
fits **5 250 MB of dense weights plus only a 4 000 MB bank = 28 slots/layer**
in 15.5 GiB; 5 000 MB fails to allocate, so VRAM is the constraint, not the
link.  The single card's H2D runs at 9.96 GB/s against the dual pair's ~5.17 on
half the traffic, but a quarter of the slots cancels it:

| depth | dual | one card (x16) |
|---|---:|---:|
| 512, 537 tok | **93.6 ms/step** | 101.6 (best of 3: 93.5) |
| 16 037 | 108.5 | **106.8** |
| 48 222 | **108.5** | does not fit (1.1 GB KV + bank) |

So the dual card stays the configuration to run: one card is a wash at 16k,
slower at 512, and cannot hold a 48k context.

### 7.4 Decode GPU overlap: measured blocker (2026-12-10)

The layer split (`0-19:gpu.0,20-39:gpu.1`) runs the two cards **serially** for a
batch-1 token: dev0 finishes layers 0-19, hands the residual to dev1, dev1 runs
20-39, then the head.  The only way both cards work on one token at once is to
split *each layer* (tensor/model parallelism) and combine per layer.  Two
diagnostics were added to price that (default off, wrong output by design like
the existing `PF_Q4_ABL_NOGEMV`/`NOMIX`): `PF_Q4_ABL_NOEXP` drops the routed
expert gate/up + down + reduce, `PF_Q4_ABL_NOSH` drops the shared expert.
Measured decomposition of one decode step (2x A770, `--moe-vram-mb 22000` full
residency, `--ctx 512`, 64 steps, AOT, best of one process per cell):

| component | ms/step | how |
|---|---:|---|
| dense GEMV stream (HC down, qkv/ssm/wo, router proj, PLE proj, **LM head**) | 9.8 | `NOGEMV` |
| token mixer (GDN / attention cores) | 3.6 | `NOMIX` |
| routed experts (gate/up + down + reduce) | 4.5 | `NOEXP` |
| shared expert (2 fused oneDNN launches/layer) | 2.05 | `NOSH` |
| PLE block (layer 1, host) | 1.5 | `PF_Q4_NOPLE` |
| HC elementwise (norm 1.9, silu 0.18, mix 0.37, combine 0.28) | 2.7 | `PF_Q4_HCTIME` |
| LM head alone | 1.75 | `PF_Q4_HEAD_TIME` |
| residual (router top-k, activation quant, cross-device handoff, final HC mixer, on-device kernel dispatch) | ~10-12 | remainder |
| **total** | **34.1-34.4** | `PF_PREFIX_CACHE=0` |

`PF_Q4_DEC_GRAPH=1` is wall-neutral here (**35.5 vs 34.1 ms**): the queue is
already device-bound, so host submission is not the lever; the ~800-kernel
dispatch cost in the residual is *on-device*.

**Expert-parallel is a no-go.** The routed experts are only **4.5 ms (13%)** of a
step.  Splitting them (each card holds half of every layer's 256 experts and both
compute their half in parallel, then sum) saves at most ~2 ms, and either a
per-layer cross-card handoff of the activation (`mixed` + ids, ~40 of them) or a
cross-card reduce of the expert sum eats it.  Dense is replicated and therefore
not faster.  This supersedes the "expert-parallel is the tractable scope" idea:
the experts are too small a share.

**Pipelined is impossible.** A single token is one dependency chain
(`layer i` -> `layer i+1`); there is no independent work for the second card,
so a 2-stage pipeline has nothing to overlap.

**Tensor-parallel is the only path, and it caps well under 2x.** Splitting every
layer's dense + expert GEMM and mixer by heads/channels across both cards is
~22 ms of splittable work against a ~12 ms residual that does not split cleanly
(router selection, activation quant, handoffs, on-device dispatch).  A perfect
split of the 22 ms lands near **~22-24 ms (1.4-1.5x)**, and it needs K-split raw
GEMV kernels (the down projections) + head-offset GDN/attention/conv kernels +
an HC channel split + a reduction/all-gather per sub-layer, touching the whole
model-owned forward.  The simplest possible instance - splitting the LM head by
rows (no reduction, bit-identical, the one fully independent tail op) - was
implemented and measured a **wash (33.87 vs 33.93 ms)**: the second card's half
plus the activation staging consumed the ~0.9 ms the head split could give.  If
even that does not overlap for a win, the per-layer reductions make a large TP
win implausible on this pair.  A per-card compute-imbalance on the serial chain
does not exist either: rebalancing the map (`0-21/22-39`, `0-16/17-39`) measured
34.0/34.5 against 34.2 ms - the total is invariant, as a serial sum must be.


## 8. Flags

| flag / env | default | meaning |
|---|---|---|
| `PF_MODEL_INFO=1` | off | print the resolved model profile (policy/weights/capabilities) and its provenance at load |
| `--moe-vram-mb MB` | 0 | per-expert LRU budget; 0 = all experts on the host |
| `--engram-ram-mb MB` | profile (4096) | PLE row cache in host RAM; unset = `policy.engram_ram_mb_default`, 0 disables |
| `--moe-ram-mb MB` | 0 | generic ncmoe host tier; not used by qwen4exp |
| `PF_Q4_BANK=0` / `PF_Q4_BANK_LAYER=1` | on / off | all-host path / whole-layer bank (A/B) |
| `PF_Q4_BANK_Q5K` | on | bank the Q5_K gate/up routed planes (profile `bank_q5k`); `=0` restores raw (without it 8 layers run the host path) |
| `PF_Q4_PIN_SRC=0` | on | stage from the mmap instead of the pinned expert source |
| `PF_Q4_PIN_KEEP=1` | off | keep the pinned expert source after a full-residency init fill; default releases it once every layer is full-resident (18.8 GiB on the 35B; `PF_Q4_CPU_MISS`/`PF_Q4_FFCMP` also keep it) |
| `PF_Q4_PREAD=0` / `PF_Q4_PREAD_WORKERS=N` | on / 8 | read the pinned expert source with parallel `pread` from each shard fd; `=0` restores the serial memcpy; 8 and 16 workers both measure the drive's ~1.15 GB/s ceiling |
| `PF_Q4_PREFAULT_ALL=1` | off | touch every tensor in the prefault again (the old behaviour); the default skips a banked layer's experts and the GPU-resident shared/router tensors |
| `PF_Q4_KEEPCACHE=0` | on (qwen4exp) | `page_out_host` drops the PTEs but keeps the shard page cache, so a restart is warm; `=0` restores the `POSIX_FADV_DONTNEED` eviction |
| `PF_Q4_TAIL_SKIP=N` | 0 | drop a miss whose best batch rank is >= N (default 0 = exact; 1..9 meaningful; `--q4-tail-skip` overrides; the 86.9 ms, 32.2 MiB vs 93.6/56.2 and the 2026-10-27 gate - KL 0.029/0.037 at near-tie divergences - were measured at N=7) |
| `--q4-tail-skip N` | 0 | CLI form of the above: default 0 = exact, 1..9 meaningful, env `PF_Q4_TAIL_SKIP` |
| `PF_Q4_CPU_MISS=1` | off | decode CPU miss for non-resident experts, int8 host path (`2` = f32 A/B); **148.1 vs 99.3 ms, rejected** (§6.1) |
| `PF_Q4_CPU_MISS_WARM=N` / `_LAYER=il` / `_TIME` | 16 / all / off | decode steps with the LRU before the split freezes / one-layer probe / per-layer host+GPU print |
| `PF_Q4_CMDBG=1` | off | per-call sub-phase ms inside the host miss expert |
| `PF_Q4_HEAT=1` | off | decayed-heat victim (105.7 ms / 156 MiB; slower, A/B only) |
| `PF_Q4_PF_ONEPASS=1` / `PF_Q4_PF_STATS=1` | off | old single pass / two-pass stats |
| `PF_Q4_PF_PIPE=0` | on | serial copies (A/B for the two-pass prefetch) |
| `PF_Q4_PF_WMIN` | profile `moe.pf_wmin` (24) | minimum two-pass workspace; `-1` = profile |
| `PF_Q4_LRU_OLD=1` | off | pre-fix eviction (A/B only, not an LRU) |
| `PF_Q4_STAGE=0` | on | pageable expert uploads instead of the pinned ring (ring = profile `moe.upload_ring`, 32) |
| `PF_Q4_INJECT=0` / `PF_Q4_GEMV8=0` / `PF_Q4_GEMVSEG=0` | on | generic HC inject / Q8_0 GEMV / blocking segment copy |
| `PF_Q4_HCFUSE=0` | on | one dispatch carries HC inject + `hc_mix` (bit-identical); requires the F32 workgroup inject and `n_embd % 256 == 0` |
| `PF_Q4_FUSE_HCM=0` | on | one decode launch carries the 35B HC up GEMV + inject + `hc_mix` (`q4_hc_up_mix_inject_launch`, bit-identical); requires decode M=1, GPU dense int8 decode, `hc == 4`, low-rank `256`, `n_embd % 16 == 0`, Q8_0/F32 inject and `PF_Q4_HCFUSE=1`; a Q8_0 inject uses the preconverted `INJ_KIND=3` store when `PF_Q4_HC_INJ_F32` is on and the inject buffer exists, else the raw Q8_0 path; all other geometry/prefill/CPU/`PF_Q4_ABL_NOGEMV` keep the old launches |
| `PF_Q4_HC_INJ_F32=0` | on (profile `decode.hc_inj_f32`) | preconverted exact-order F32 store for a Q8_0 HC inject: setup copies each `4 x 8192` Q8_0 inject weight to `float[row*K + k] = fl(cl(d) * qs)` per card (40 sublayers x 128 KiB = 5 MiB/card) and the fused HC tail runs `INJ_KIND=3` (same 2-row/8-warp/256-thread layout, lane block order, warp shift-left tree and 8-warp sequential fold as the Q8_0 path, 8-block preload). Bit-identical (unit test `q4_hc_fuse_hcm preconv` gate/inject/mix `max|diff|=0`; graph test `max|diff|=0`); warm library probe full HC up+mix+inject 27.97 -> 16.10 us/call; full decode -0.9 ms/token at depth 512/1024, hashes unchanged. `=0` restores the raw Q8_0 `INJ_KIND=0` path. Geometry: `hc == 4`, low-rank `256`, `K == hc_dim`, `K % 32 == 0`, inject type Q8_0 |
| `PF_Q4_FUSE_HCD=1` | off | one decode launch carries the 35B HC residual combine + next HC norm + down GEMV + silu (`q4_hc_combine_down_launch`, bit-identical to `q4_hc_combine_norm_launch` + `i8_grp_quant_gemv_launch`); the combine is deferred from `hc_combine` to the next `hc_mix` and updates the residual out of place in a decode-only `res_alt` buffer (swapped back when the forward returns).  Requires decode M=1, `!cap`, GPU dense int8 decode, `hc == 4`, low-rank `256`, `n_embd == 2048`, down `K == hc_dim`/`N == 256`, `PF_Q4_FUSE_HCN=1`, `PF_Q4_FUSE_SILU=1`; any other geometry/prefill/CPU/graph capture/`PF_Q4_ABL_NOGEMV`/default-off runs the old launches (the register-held version measured ~+0.2 ms/token at depth 512 vs the old two launches; kept off) |
| `PF_Q4_FUSE_HCN=0` | on | fuse the HC combine with the next HC norm (`q4_hc_combine_norm_launch`, bit-identical) |
| `PF_Q4_FUSE_GN=0` | on | fold `gated_norm` into the `ssm_out` dense-int8 GEMV activation-quant phase (`q4_gdn_norm_quant_gemv_launch`, bit-identical; M=1 GPU dense-int8 decode only, prefill/CPU/other geometry/`PF_Q4_ABL_NOGEMV` keep the two launches) |
| `PF_Q4_GN_GEMV_FAST=0` | on | bit-identical fast form of `q4_gdn_norm_quant_gemv_launch`: signed `dp4a_s8s8` (no 0x80 bias XOR and no phase-1 group-sum correction/xs plane), weight scale read directly from the g-major plane (no SLM staging pass/barrier), and RB=32 on cards whose max work-group is 1024 (halves the redundant per-WG gated-norm quantizer; RB=16 otherwise). Microbench K=4096 N=2048: 41.9 -> 33.5 us/layer (bit-identical; unit test `q4_gdn_mixer` `max|diff|=0`) |
| `PF_MIXER_GEMV_FAST=0` | on | route the token-mixer decode dense GEMVs (`gemv_many` GDN qkv+gate+beta+alpha group, attention qk/v group, and the attention `wo` projection) through `gemm_i8_quant_group_fast` / `i8_grp_quant_gemv_fast_launch` (same signed-dp4a/direct-scale/RB=32 form; bit-identical, unit test `i8_grp_quant_gemv_fast` bit-compares 1..4 segments, up-silu, post-silu and residuals). Other dense callers (HC, shared expert) keep `gemm_i8_quant_group` |
| `PF_GDN_CONV_WG4=0` | on | decode (single-token, `!cross_row`, `kernel_size == 4`, `head_k_dim == 128`) conv fast path: 128-thread work-group per channel group (4 warps, one channel per thread) with warp 0 recomputing the exact `((v0^2+v2^2)+(v1^2+v3^2)) -> sg_sum` norm tree from the staged values; bit-identical output/state (model-free unit test `gdn_conv`), standalone A770 microbench 16.1 -> 9.3 us/layer |
| `PF_GDN_SHARED_QK=0` | on | decode (`n_real == 1`, `head_dim == 128`, WPW=8) float4 GDN recurrence stages the work-group's q/k head once in SLM and all 8 warps read them from SLM; same dot4/fma4/sg_sum order, bit-identical (unit test `gdn_shared_qk`). Functionally all other geometry/prefill paths fall back to `gdn_f4_kernel` |
| `PF_ATTN_COMBINE_FAST=0` | on | dense attention combine rewrite: one work-group per (head, G=64/32-dim chunk); `exp(m_s-M)` computed once per split into SLM (instead of per dimension thread); when the `[n_splits][G]` partials tile fits half the SLM budget, L=max loader roles (up to 16 at 1024-thread WG) stream the tile into SLM with coalesced loads and role 0 runs the bit-identical sequential split accumulation from SLM; otherwise 4-way load prefetch. Bit-identical to the old combine kernel; measured 2x A770 depth512 nsp48 combine 46.3 (old form) -> 15.95 us/layer at L=16 (L=4/8/16 = 18.9/16.5/15.95) |
| `PF_QK_NORM_SPLIT=0` | on | launch `qk_norm_rope` as one 32-thread work-group per (row, token, head group) instead of one `n_sg*32`-thread work-group per token; identical per-warp arithmetic, bit-identical, standalone A770 decode probe 28.2 -> 13.5 us/layer (the original one 640-thread work-group left the card mostly idle) |
| `PF_Q4_ATTN_NSP_DEPTH=0` | on | dense decode `nsp = max(PF_Q4_ATTN_NSP_MIN, 16*round(sqrt(max_nkv/64)))` (48 at 513 keys, 64 at 1025) instead of the old `max(floor, (max_nkv+511)/512)` (16 at both); reduction-split change with identical greedy streams; measured with `PF_ATTN_COMBINE_FAST` (core+combine, L=16) at depth512 nsp 16/24/32/48/64 = 66.7/57.0/47.8/43.8/45.3 us/layer (old combine nsp16 76.4) and depth1024 nsp 16/32/48/64/96 = 113.7/71.5/60.3/57.5/57.6 us/layer (old combine nsp16 123.6); `0` restores the old schedule |

| `PF_Q4_ATTN_DEC_NS=N` | unset (cap = `dec_splits`) | dense decode attention `nsp` ceiling (default `dec_splits`, 160 on A770, instead of the prefill `n_splits` ceiling 4); with `PF_Q4_ATTN_NSP_DEPTH=0` depth 512/1024 select nsp=16, the default depths select 48/64; `4` restores the old 4-split count. Reduction-order change with identical greedy streams at 512/1024 (`d9dad41601e82183` / `0d2b24dad5e83d3f`); prefill and QSA-sparse (pos > 2048) paths unchanged |
| `PF_Q4_FUSE_SILU=0` | on | fold `q4_silu_scale` into the dense down GEMV epilogue (bit-identical) |
| `PF_Q4_FUSE_FFN=0` | on | fuse routed reduce + shared gate add (+ the next HC combine/norm) into the FFN tail (bit-identical) |
| `PF_Q4_FUSE_SILUQ=0` | on | routed decode silu + activation quantize in one per-32-group kernel (`moe_silu_quant_fused_launch`, bit-identical) |
| `PF_Q4_FUSE_GUQ=0` | on | routed decode gate/up GEMV + silu + activation quantize in one 512-thread WG per (pair, 32-channel block) kernel (`moe_u4_gateup_siluq_launch` / `moe_cb4_gateup_siluq_launch`, bit-identical; writes the quantized hidden tile into the CSR activation buffer and the down consumes it).  The late-built qwen4exp bank used to leave `A.csr_xq/asa/xs` null so the branch never ran; `moe_bank_scratch_alloc()` now allocates it per banked device (round 9), so u4/cb4 decode takes the fused launch and skips the f32 `A.h` write when the down dtype consumes the quantized tile. 2x A770 microbench 36.7-37.1 vs 38.5-39.2 us/layer for the two-kernel sequence; end-to-end direct/graph A/B is +0.1-0.2 ms/token slower (occupancy/SLM, see §15), so `=0` is the restore switch for the two-kernel `moe_u4_gemv_launch` + `moe_silu_quant_fused_launch` path |
| `PF_Q4_FUSE_GUQ5=0` | on | the Q5_K (8-layer raw bank) sibling of `PF_Q4_FUSE_GUQ`: `moe_grp_gate_up_q5_siluq_launch` folds the per-32-group activation quantize into the grouped gate/up+silu decode epilogue (bit-identical to `moe_grp_gate_up_launch` + `moe_actq_launch`, removes 8 launches/token); `=0` keeps the two launches |
| `PF_Q4_ACT_SLM=1` | off | stage the routed decode u4 GEMV activation row once per work-group in SLM in the transposed conflict-free layout; measured neutral/slightly slower (33.7-34.1 us/layer either way on 2x A770), A/B only |
| `PF_Q4_FUSE_RTQ=0` | on | decode router softmax/top-k also builds the CSR, and router logits quantizes the token activation in extra workgroups (bit-identical; quant moved out of the single top-k WG) |
| `PF_Q4_GEMV_SEGTYPE=0` | on | dispatch a GEMV call group per segment type; `0` skips the fused Q8_0+F32 launch, but either way a mixed group no longer takes segment 0's kernel |
| `PF_Q4_ARGMAX_DEV=0` | on | greedy q4 decode uses the device argmax (`mtp_argmax_launch`) instead of the 993 KB D2H + host scan; logprobs/penalties/dumps/CPU keep the host path |
| `PF_Q4_PLE_CHUNK=N` | 1 (16 rows) | rows per pool job for the PLE key/value host GEMV; `0` = one job per row, `1` = 16, `N>1` = N (bit-identical) |
| `PF_Q4_PLE_APPLY_IDIV=0` | on | nested `(i,s)`/`(i,c)` loops in `cpu_q4_ple_apply` instead of per-element `%`/`/` |
| `PF_Q4_HEAD_W4=1` | off | qwen4exp decode head from the native-u4 store (lossy; head 1.885 -> 1.006 ms, -0.879 ms/token, KL 0.0165 at step 12) |
| `PF_Q4_GEMV8_SPLIT_ROWS` / `_WPR` | profile `shape.q8_rows` (512) / `split.max` (8) | K-split row gate / warps per row for the Q8_0 decode GEMV; `-1` = profile; `4096`/8 is -3.8 ms at 512 but flips a near-tie (KL 4.9e-5 at step 12) |
| `PF_Q4_Q5SB=1` | off | byte-neutral Q5_1 down panel repack, bit-identical but slower (0.1797 -> 0.2073 ms/layer); A/B only |
| `PF_Q4_F32_SPLIT=0` | profile `split.max` (8) | F32 GDN beta/alpha GEMV; `-1` = profile, 0 = off |
| `PF_MOE_CFG` / `_DOWN` / `_DEC` | profile `moe.cfg_*` (43/43/0) | grouped expert GEMM tile case; `_DEC` 0 = auto |
| `PF_MOE_FLAT` / `_DEC` | profile `moe.flat`/`flat_dec` (1/0) | row tile in the grid |
| `PF_MOE_DP4A` / `_DEC` | profile `moe.dp4a`/`dp4a_dec` (1/1) | grouped dp4a expert GEMM |
| `PF_MOE_TILED_WIDE=0/1` | profile `moe.tiled_wide` (1 on Arc 140V, 0 elsewhere) | runtime A/B for the BN=512 x BM=64 wide tiled gate/up expert GEMM; also requires a build with `SI_MOE_TILED_WIDE`, BM=64, `N % 512 == 0`, 73.5 KB SLM and a 1024-thread work-group |
| `PF_Q4_DPAS=0/1` | profile `moe.dpas_expert` (1 on Arc 140V, 0 elsewhere) | runtime A/B for the XMX/DPAS routed-expert gate/up and down kernels; the launch is always also gated on `has_dpas_for_queue()`.  On a raw bank the 24 Q4_K and 8 IQ4_XS gate/up layers use the direct 144-byte-superblock / 136-byte-codebook DPAS kernels, keeping the raw decode bank; `PF_Q4_U4BANK=1` switches to the fused-u4 DPAS gate/up path for the higher prefill cell |
| `PF_QSA_TIME=1` | off | QSA host split per forward (`copy/gemv/upd/sel/attn`) |
| `PF_QSA_ISA=scalar\|avx2\|avx512` | auto | force only the QSA host kernels' ISA |
| `PF_QSA_DEFER=0` | on | inline update instead of the end-of-forward deferred update |
| ~~`PF_QSA_F16MIR`~~ / ~~`PF_QSA_COPYQ`~~ | — | **removed with the host K/V mirror**: the host sparse path gathers/dequantizes from the paged pool (no mirror, no K/V copy queue) |
| `PF_QSA_DEVATTN=1` | on | Stage 2 device sparse attention for f16 GPU decode; host selector unchanged; `=0` host Stage 1; see §7.1 |
| `PF_QSA_IDX_DEV=0` | on | host indexer projection + 10 KB `mixed` D2H; `=1` runs the BF16 GEMV + q norm/RoPE on the card and D2Hs 2.5 KB (step 2, see §4) |
| `PF_QSA_SEL_DEV` | auto | device ring/pool + canonical device selector; unset = host below `PF_QSA_SEL_DEV_DEPTH` (16384) and device at/above, `=1` forces device, `=0` host.  Device is 3.0/5.6/16.2/10.8 ms/token faster at 16k/32k/64k/128k, +0.8 at 4k. See §11. |
| `PF_QSA_EARLY=0` | on | old `mixed` placement and the blocking `sel` H2D; the default is -3.5 ms/token at 3.6k and bit-identical |
| `PF_QSA_SEL_DEV_DEPTH=N` | 16384 | first decode position that uses the device selector (0 = host everywhere); see §11 |
| `PF_QSA_TOPK_PAR=0` | on | single-work-group radix select instead of the multi-work-group exact top-k (byte-identical; the parallel form removes the O(depth)-on-one-EU wall at 1M); see §11 |
| `PF_QSA_PF_SEL_DEV=0` | on | host sparse-prefill selector instead of the device one (16k/64k 531/473 vs 682/651 tok/s); see §11 |
| `PF_QSA_DIRECT=0` | on | f16/i8 sparse prefill reads selected paged KV rows directly through `dsel`/`src_table` and skips the compact gather (bit-identical; i4 still gathers); see Stage 4 / 2026-12-21 |
| `--mtp N` / `PF_Q4_MTP_DRAFT` / `PF_Q4_MTP_DRAFT_FILE` | off / off / – | qwen4exp MTP: draft count (CLI `--mtp`), bind the bundled NextN block, use a Q8_0 sidecar GGUF; see §12 |
| `PF_Q4_MTP_GPU_DEV` / `PF_Q4_NOQSA` | 1 / off | device the draft runs on / force dense attention everywhere (an MTP run uses dense below 2048 keys and QSA above) |
| `PF_Q4_MTP_QSA` / `PF_Q4_MTP_CAP` | unset / 0 | force QSA (`1`) or dense (`0`) in an MTP run; default is dense below `idx_top_k=2048` keys, QSA above / hard ceiling on the draft ring's positions (`0` = grow the ring on demand via `mtp_ring_ensure`, keeping the cached weights; a failed allocation falls back to plain decode) |
| `PF_Q4_MTP_COMMIT_BATCH` / `PF_Q4_MTP_BIG_BATCH` | 16 / 1 | batched draft prompt staging over M-row verify kernels: `16` runs 16-position batches (`BIG_BATCH=0` or non-qwen4exp geometry caps the batch at 8) and falls back to 8/2-token/tail commits; `0/1` restores per-token commit |
| `PF_Q4_MTP_EH_SHARED` | 1 | share the per-token `enorm(emb)` half across the four HC streams in streaming staging: compact `[T][n_embd] + [T*hc][n_embd]` activation (40 KB/token vs 64), `q4_mtp_eh_quant_launch` (verify GEMV quantization) + exact SG16-order `q4_mtp_eh_batch_launch` (draft KV bit-identical to the old path); `=0` restores duplicated-cat verify GEMV staging |
| `PF_Q4_MTP_STAGE_PROF` / `PF_Q4_MTP_SELFTEST_N` | 0 / 32 | staging phase profiler (`1` host deq/norm/rms/fill + wait/enq, `2` serialized per-phase waits); selftest margin-reference generation length |
| `PF_Q4_MTP_PIN_CAP` | 0 | pinned chunk buffer for residual D2H (rejected: pinned read-back + host memcpy made 4k capture 34 -> 99 ms); kept as a diagnostic |
| `PF_Q4_MTP_CACHE` | 1 | cache the sidecar draft GPU state across `generate_spec` calls (key: sidecar path/geometry/device; only the KV ring and step metadata reset; `=0` frees per call) |
| `PF_Q4_MTP_HEAD_SPLIT` | 1 | draft readout reuses the `policy.head_split` half LM-head stores on both GPUs + half argmax; gated on split-ready/two GPUs; `=0` returns to the single-card full head |
| `PF_Q4_MTP_Q8MOE` | 1 | Q8_0 sidecar routed experts through `moe_actq_launch` + native-block dp4a (`moe_gate_up_q8_0_launch` + `moe_down_q8_0_launch`); `=0` old generic float gate/up/down |
| `PF_Q4_MTP_EH_FUSE` | 1 | four `eh_proj` streams as four segments of one `gemv_group` launch (bit-identical row arithmetic); `=0` four launches |
| `PF_Q4_MTP_GPU_PROF` | off | per-draft-step phase timing with queue waits (`[q4mtpp]` line; adds ~0.1-0.2 ms to the measured step) |
| `PF_Q4_MTP_CHUNKED_PREFILL` | 1 | chunked prompt prefill (mode-2 multiples + mode-1 tail) for draft residual capture; `=0` restores the old token-by-token decode capture (~18-20 ms/token) |
| `PF_Q4_MTP_CHAIN` / `PF_Q4_MTP_CHAIN_GRAPH` | 1 / 1 | device-resident draft chain (device `q4_mtp_cat_launch` input + `st.res` h_prev, no per-step residual D2H/H2D) / record the per-`nsp` draft step as a SYCL command graph; `=0` falls back to the legacy host-input loop / direct device-input launches |
| `PF_Q4_MTP_CHAIN_TIME` | off | per-draft-step timing (`[q4mtpc]` embed/launch/head, `[q4mtph]` split-head enqueue/wait line) |
| `PF_Q4_U4_DECG=1` | off | A/B switch: force the grouped (prefill-shaped) u4 GEMM path for a decode instead of the M=1 fused u4/cb4 GEMV.  Default 0 uses the fused decode GEMV; the old "GEMV is wrong" observation was the missing late-bank `A.gu/A.csr` scratch (all-zero accumulator), fixed by `moe_bank_scratch_alloc()` |
| `PF_Q4_HIST=1`, `PF_Q4_TIME`, `PF_Q4_PHASE`, `PF_Q4_HCTIME`, `PF_Q4_HOT_TIME` | off | routing histogram / phase attribution |
| `PF_Q4_PREFAULT=0` / `PF_Q4_NOPLE=1` / `PF_Q4_FFCMP=<layer>` | on / off / off | skip prefault / skip PLE / routed-FFN host oracle |

| `PF_Q4_PERDEV_R=0` | on | per-device bank slots/layer (device 0's share otherwise sits unused) |
| `PF_Q4_DOWN_PREF=0` | on | issue the down plane last and wait for it just before `down`; `0` = one wait for all three planes |
| `PF_Q4_DOWN_I8_ALL=1` | off | build the routed-down int8 store for every layer (42.2 GiB / ~110 s); default builds only non-banked layers (0 on a full-residency 35B) |
| `PF_Q4_Q5NPB=8` | 1 | rows per warp for `moe_down_q5_1_launch`; 1 and 8 are the only instantiations |
| `PF_Q4_Q5_LANE=1` | off | one lane per 32-value block in that kernel (+1.15-1.25x, **not bit-identical**) |
| `PF_Q4_SHFUSE=0` | on | unfused shared expert (quantize + one gemm per segment, 5 launches) instead of the fused 2-launch path |
| `PF_Q4_SHFUSE_FAST` | on (profile `decode.i8q_fast`) | route the shared expert's gate+up and down through the bit-identical fast grouped-int8 launch (signed dp4a, direct scale reads, RB=32 on 1024-thread cards). A770 probe: gate+up 14.2 -> 12.5 us, down 9.3 -> 9.0 us, pair 23.2 -> 21.2 us/layer; `test_kernel_units_native` `i8_grp_shared_*_fast` bit-identical; full decode depth512 tg32 -0.10 ms/token, hash unchanged |
| `PF_Q4_SHROUTER=0` | on | fold the shared expert's gate+up GEMV into the router's decode softmax/top-k+CSR launch (`moe_router_softmax_topk_decode<256>` grid `1 + ceil(2*n_ff/8)` work-groups): work-group 0 keeps the exact serial selection while the extra 256-thread work-groups run the bit-identical fast grouped-int8 gate+up (same quantizer, signed dp4a, per-lane g order and reduction). A770 probe: one busy selection WG (18.8 us) + 128 shared WGs (16.0 us) in one launch measures 18.6 us, i.e. fully hidden; `test_moe_kernels` `router_shared` ids/wts/logits/CSR/quant/gate+up bit-identical; full decode depth512 tg32 -0.35 ms/token, hash unchanged |
| `PF_Q4_HC_PREQ` / profile `decode.hc_combine_quant` | on (A770; off Iris Xe / Arc 140V until measured; requires 1024-thread WG) | HC combine+norm also writes the normalized activation's int8 `xq` and f16 per-32-group `asa`; the following HC down GEMV reads them directly. Two new kernels: `q4_hc_combine_norm_quant_launch` (same fixed combine+norm math; each sub-group already holds one 32-value group, max is exact and round/clamp/f16 are elementwise so bit-identical) and `q4_hc_down_quant_launch` (signed-dp4a vsplit `<8,4>` without the per-WG quantizer; xq/asa 8.5 KB stay hot in L2, read directly with no SLM copy/barrier, SLM drops to the 8 KB exchange plane). A770 probe: combine_norm 10.9 -> 10.9 us (quant added free), HC down 26.3 -> 14.3 us, pair 26.5 -> 22.6 us/call (80 calls/token); unit test `q4_hc_prequant` res/xn/lo `max|diff|=0`; full decode depth512 tg32 -0.28 ms/token, hash unchanged |
| `PF_Q4_I8Q_W2=0` | on | warp-split geometry for the decode `i8_grp_quant_gemv_launch` when `K=2048` and 256-2048 rows (35B shared gate/up): two warps share each row, each computes the integer 32-value group dots, and one warp runs the baseline accumulation loop + reduction; bit-identical, fallback for other shapes/cards |
| `PF_Q4_I8Q_W4=0` | on | warp-split geometry for `K=8192` and <=256 rows (35B HC down): four warps per row stage the integer dots in SLM, the first warp runs the baseline float loop + reduction; requires a 1024-thread work-group and the 22 KB SLM body under the half-budget reserve; bit-identical |
| `PF_Q4_I8Q_DN=0` | on | lane-split geometry for `K=512` (35B shared down): lanes 0..15/16..31 compute the two 16-byte halves of each 32-byte group, summed as exact integers by a sub-group shift before the baseline lane's float term and 32-lane reduction; bit-identical, steady-clock neutral at the 2048-row production shape (4096 rows ~0.35 us) |
| `PF_Q4_HCN_WG=256\|512\|1024` | profile `shape.hc_combine_wg` (A770/Arc 140V 1024, Iris Xe 512) | HC combine+norm work-group width, clamped to the device's max work-group. Measured A770 35B geometry: WG256/512/1024 = 20.65/13.02/9.77 us/call (80 calls/token); full decode depth512 tg32 23.2 -> 22.9 ms/token (WG512 23.3, neutral), depth1024 23.6 -> 23.3; both stream hashes unchanged (`d9dad41601e82183` / `0d2b24dad5e83d3f`, multiple reps/processes). The reduction tree changes with the width; the generic and fixed kernels agree bit-for-bit at each width and WG1024 vs WG256 differs only in fp reassociation (`max|diff|` 1.19e-7 on xn) |
| `PF_Q4_HCN_FAST=0` | on | fixed-geometry (`n_embd=2048`, `hc=4`) HC combine+norm kernel at all three profile-backed widths: same per-thread element stride, sub-group tree and SLM reduction as the generic template at that WG; only the final store loop is unrolled (unrolling the first pass changed the AOT `ss` reduction by 1 ulp, max|d| 4.8e-7 at n_tok=512); bit-identical to the generic template at WG256/512/1024 (unit test `max|diff|=0`) |
| `PF_Q4_I8Q_FAST=0` | on (profile `decode.i8q_fast`) | signed `dp4a_s8s8` (no 0x80 bias XOR, no group-sum reduction/xs plane) and direct g-major weight-scale reads (no SLM meta staging/barrier) inside the grouped-int8 warp-split GEMV paths W2/W4/DN16 and the generic fast fallback; same integer qd and fp accumulation order, bit-identical (`test_kernel_units_native` fast vs non-fast across W2/W4/DN/tails/post/up `bad=0 max|diff|=0`). A770 depth512 tg32 on top of `PF_Q4_HCN_WG=1024`: 22.9 -> 22.7-22.9 ms/token (neutral-to-gain, within the ~0.2 ms box noise), same hash |
| `q4_hc_up_mix_inject_launch` (`PF_Q4_FUSE_HCM`) | on | the fused HC up+mix+inject launch now uses signed `dp4a_s8s8` (no 0x80 XOR, no activation-sum plane/reduction) and keeps the four per-stream gate reduction results in registers in the channel's sub-group, so lane 0 runs the sequential mix without the SLM `gate_s` exchange or its second barrier (same g order, same 32-lane reduction, same sigmoid/sum order: bit-identical, unit test `q4_hc_fuse_hcm` + A770 probe gate/mixed/inj bit-diff 0). Probe 15.5 -> 15.0 us/call (80 calls/token) |
| `PF_Q4_I8Q_W2_TILES` / `_W4_TILES` / `_DN_TILES` | profile `shape.i8q_{w2,w4,dn}_tiles` (1) | row tiles per work-group for the grouped-int8 split kernels (fused into the fast path; 1 is the original geometry). A770 depth512 tg32 A/B: W2 tiles 2/4, DN tiles 2/4/8, W4 tiles 2 all measured 22.8-23.1 vs 22.7 ms/token at default (neutral-to-slower; the activation quantizer sharing is offset by lower warp occupancy), so 1 ships and the fields remain profile-backed A/B geometry. Unit-tested bit-exact including tails (DN tail rows 37 tiles 3, DN 2048 tiles 4, W2 512+512 tiles 2, W4 256 tiles 2) |
| `PF_Q4_I8Q_DN_RB=16\|32` | profile `shape.i8q_dn_rb` (16) | rows per work-group for the K=512 shared-down lane split; 32 uses a 1024-thread work-group and halves the redundant swiglu/quantizer work per row while keeping the same 2048 warps. A770 depth512 tg32: RB32 22.7 vs RB16 22.7 ms/token (neutral), so 16 stays default; bit-identical (unit tests tail and up cases `bad=0`) |
| `PF_Q4_GUQ_WG=512\|1024` | profile `moe.gu_siluq_wg` (A770 1024, Iris Xe/Arc 140V 512) | work-group width of the fused u4/cb4 decode gate/up+silu+quant kernel; 1024 requires maxWG>=1024 and otherwise falls back to 512. 512 = 16 warps x 2 channels/warp x 4 single-row passes; 1024 = 32 warps x one channel/warp (gate then up), same 64-row tile/SLM metadata/silu+quant epilogue and same per-row accumulation. On the 35B (K 2048, n_ff 512) 128 WGs x 32 warps = 4096 warps vs 2048 (50% -> full occupancy) and each warp's serial row chain halves. Bit-exact (unit test both widths, map/null-h; stream hashes unchanged); A770 depth512 graph 18.0/18.3 -> 17.6/18.0, depth1024 graph 18.0/18.7 -> 17.7/18.1, depth512 direct 18.3/18.4 -> 18.0/18.2, depth1024 direct 18.6/18.8 -> 18.2/18.5 ms/token (reps 2) |
| `PF_Q4_ROUTER_FUSE=0` / profile `decode.router_fuse` (A770 1, others 0) | on A770 | round-12 two-launch decode router/shared fusion: `moe_router_logits_shared_decode` (logits + quant + gate dot + shared gate/up, 105 WGs x 256) then `moe_router_softmax_topk_shdown` (selection WG0 + 128 shared-down WGs x 256, hidden under selection); no grid barrier, bit-identical (`test_moe_kernels` `router_fused` bad=0); 596->554 launches/token; d512 direct 17.8/17.9->17.4/17.5, graph 17.4/17.8->17.2/17.5, d1024 direct 18.0/18.1->17.6/17.8, graph 17.6/18.2->17.3/17.8 ms/tok, hashes unchanged |
| `PF_Q4_PLE_FUSE=0` / profile `decode.ple_fuse` (A770 1, others 0) | on A770 | round-12 fused `n_tok==1` PLE epilogue (`q4_ple_apply_fused_launch`, 1 WG/stream x 256, gated/normed in SLM); bit-identical (`q4_ple_apply_fused` bad=0); probe 36.2->40.1 us but 2 fewer launches; end-to-end neutral |
| `PF_Q4_PLE_GEMV_WGS` / profile `decode.ple_gemv_wgs` (A770 512, others 0) | 512 on A770 | round-12 persistent grid for the bit-exact BF16 PLE key/value projection (rows loop over `nwg` WGs, same lane/r-order/reduction); probe 0.240->0.201 ms (-16%); `test_q4_ple` env 0 vs 1 bit-identical (`pers=0`) |
| `PF_Q4_ARGMAX_UNROLL=0` | on | one-row device argmax with eight loads in flight per lane, same lane-to-index map and strict-`>` / lowest-index rule; bit-identical (A770 L0 117 -> 70 us for 248320 vocab) |
| `PF_Q4_SHOVER=0` | on | run the shared GEMVs after `moe_reduce` instead of under the routed-expert H2D wait |
| `PF_Q4_SHPREF=0` | on | plain strided `moe_gate_add` loops instead of the 8-pair register prefetch |
| `PF_Q4_PLE_SER_MAX` | 65536 | run a `cpu_q4_ple_apply` region on the calling thread when its WORK is below this |
| `PF_Q4_PLEGPU=1` | off | device PLE projections (-1.60 ms/token, 183 GB/s; **not byte-identical**) |
| `PF_Q4_PLE_XACT=0` | on | bit-exact BF16 PLE decode projection from raw BF16 copies on the device (AVX-512 host; `0` = host `hgemv2`; -0.8-0.9 ms/token, stream hash unchanged; requires decode M=1 and falls back to the host on a non-AVX-512 host or if the ~42 MiB copy cannot be allocated) |
| `PF_MOE_CFG_DEC=58` | auto 61 | decode `moe_grp` M=1 tile; auto picks case 61 (`NSG=32,C=1`, 256-thr WG) when `n_pairs<=top_k` and `K%256==0, N%32==0`, else 58 for a single-pair shape and 59 for a multi-pair decode; case 59 stays the M=2 multi-pair tile; bit-identical per-column reduction (-0.4-0.5 ms/token).  The down launcher receives the real `top_k` (`pair_top_k`) so a one-token decode actually resolves to 61 (it previously passed 1, so the auto test `n_pairs<=top_k` was always false and down silently stayed on case 59); `PF_MOE_CFG_DEC=59` restores the old tile for the A/B |
| `PF_MOE_DOWN_HOIST=0` | on (decode auto/forced case 61, `K%256==0`, `N%32==0`, non-flat, non-persistent) | decode `moe_grp` Q5_K/Q6_K down hoists the superblock `qs/ql/qh` words and the 12/16 packed scale bytes out of the eight-group loop (3 word loads for Q5_K scales, 4 for Q6_K, instead of 2 byte loads per group; 5 qs/qh word loads for Q5_K, 6 for Q6_K); operands and per-lane fma order identical, bit-exact (`test_grouped_down_hoist` Q5_K+Q6_K bit-exact + dequant reference; 26.9 vs 27.2 ms/token at depth 512, hash `d9dad41601e82183` unchanged) |
| `PF_MOE_RT_RANK=0` | on (n_expert<=256, top_k<=8) | exact top-k by rank scan with 8-wide batched SLM loads instead of k warp rounds of max+retire; identical ids/weights by construction (integer rank, same tie rule); 26.5 vs 26.9 ms/token at depth 512 (hash `d9dad41601e82183` unchanged); off for the 512-expert/top-10 geometry where the k-round path is faster |
| `PF_MOE_RT_CSRPAR=0` | on | fused decode CSR prefix in parallel across the work-group (sub-group scan + cross-warp offsets, parallel off/active/pair writes) instead of tid 0's serial n_expert loop/store; bit-identical CSR outputs (unit test), 25.3 vs 26.5 ms/token on top of hoist+rank (hash `d9dad41601e82183` unchanged) |
| `PF_MOE_RT_FAST2=0` | on | decode fused router softmax/top-k/CSR trimmed schedule (hist/cur init on the max scan, direct ids/wl/hist from the rank scan, per-lane top-k weight sum, parallel CSR uses hist directly, no normalised-logits writeback, writes `pos[rank]` for the down tail); bit-identical ids/wts/CSR/quant (`test_moe_kernels` A/B incl. pos), fused router device time 0.0367-0.0374 -> 0.0335-0.0339 ms/layer on 35B decode; requires `PF_MOE_RT_RANK=1` + `PF_MOE_RT_CSRPAR=1` and falls back to the old kernel otherwise; part of the depth512 tg64 23.1 -> 22.9 ms/token pair (hash `7ee32338937884da` unchanged) |
| `PF_MOE_DOWN_TAIL=0` | on | decode routed down + weighted reduce + shared-gate tail in one launch: 4-column x top_k-pair work-groups (512 WGs at N=2048), exact rank-order weighted sum in SLM, direct shared-gate add; Q5_K/Q6_K decode case 61, Q5_1 raw/panel, Q8_0; rank->slot from router `pos` else CSR scan; eliminates A.acc traffic and the tail launch; bit-exact (`down_tail_fused` all six unit cases `bitdiff=0/128`); requires n_tok=1 decode, top_k==n_pairs<=8, shared-gate `sgate_pre` path, no two-pass/cmiss/FFCMP/deferred-shared-down, else old down+tail runs; depth512 tg64 23.1 -> 22.9 ms/token combined with FAST2 (23.0 alone), depth1024 tg32 23.8/23.9 -> 23.3/23.5 (hash `0d2b24dad5e83d3f` unchanged) |
| `PF_Q4_FUSE_SHDN=1` | off | fuse the shared-expert down projection into the FFN tail launch when `PF_Q4_SHOVER` deferred it (bit-identical; unit-tested; measured ~30.0 vs 30.1 ms/tok at depth 512, inside run noise) |
| `PF_Q4_TAIL_PREF=1` | off | prefetch the routed top-k accumulators in the FFN tail (bit-identical; 29.9-30.0 vs 30.1 ms/tok, within noise) |
| `PF_Q4_GEMV_FUSE_MAXN` | 0 | cap `N` for the fused decode quantize+GEMV launch; `8192` routes the LM head through quantize + `i8_grp_gemv` (measured 30.0 vs 30.1 ms/tok, neutral) |
| `PF_MOE_RT_FAST=0` | on | batched SLM loads in the fused router selection (bit-identical, -0.22 ms/token) |
| `PF_Q4_KTIME=1` / `PF_Q4_SEGTIME=1` / `PF_Q4_SHTIME=1` | off | device-side kernel/segment timing from barrier pairs |
| `PF_Q4_PLEFAULT=1` / `PF_Q4_PLEAPPLY_TIME=1` / `PF_Q4_PLEGPU_TIME=1` | off | PLE stage splits |
| `PF_MOE_RT_ABL` / `PF_Q4_ABL_NOGEMV` / `PF_Q4_ABL_NOMIX` / `PF_Q4_ABL_NOEXP` / `PF_Q4_ABL_NOSH` | 0 | phase ablations for attribution (dense GEMV / mixer / routed experts / shared expert); **wrong output by design** |

Round-6 的几何与开关默认已经移入 device profile：`shape.i8q_{fast,w2,w4,dn}_rb` 和
`shape.i8q_{w2,w4}_rows_*` / `i8q_dn_max_rows` 控制 grouped-int8 GEMV 的行切分/阈值，
`attn.dec_nsp_{min,depth_base,depth_div}` 与 `attn.combine_loaders_max` 控制 decode split
与 combine loader，`moe.{down_hoist,rt_rank,rt_rank_max_experts,rt_rank_max_k,rt_csrpar,rt_fast2,down_tail}` 控制
router/down 快路径（round-7 的 `rt_fast2` / `down_tail` 默认在全部三个 profile 为 1，
对应 `PF_MOE_RT_FAST2` / `PF_MOE_DOWN_TAIL` 可逐项 A/B），`decode.*` 是上述 fast-path 开关的每卡默认（A770 全开；Iris Xe 因
512-thread WG 把 `i8q_fast_rb/w2_rb` 降到 16/8 并关闭 1024-thread 的 `i8q_w4_rb`）。
所有同名 `PF_*` 环境变量仍可逐项覆盖，便于 A/B。

Round-7 又把 HC combine+norm 宽度和 grouped-int8 split 的 fast/tile 几何移入 profile：
`shape.hc_combine_wg`（A770/Arc 140V 1024、Iris Xe 512）、`shape.i8q_{w2,w4,dn}_tiles`
（三卡均 1；A770 tiles 2/4 中性偏慢，保留为 A/B）与 `decode.i8q_fast`（三卡均 1，
signed-dp4a/直接尺度读取，bit-identical），`shape.i8q_dn_rb` 现支持 16/32（32 需要
1024-thread WG，A770 测 16 vs 32 中性，默认仍 16）。`PF_Q4_HCN_WG`、`PF_Q4_I8Q_FAST`、
`PF_Q4_I8Q_{W2,W4,DN}_TILES`、`PF_Q4_I8Q_DN_RB` 覆盖对应字段；`PF_Q4_HCN_WG=1024`
使 35B decode depth 512/1024 从 23.2/23.6 降到约 22.4-22.5/22.6-22.8 ms/token（tg32
reps=3 交替 A/B，stream hash `d9dad41601e82183` / `0d2b24dad5e83d3f` 不变，多次进程运行
全部 in-process STABLE），`PF_Q4_I8Q_FAST` 再带来约 0.1-0.2 ms/token。`PF_Q4_HCN_FAST`
的固定内核在 WG256/512/1024 三个宽度上均与通用模板 bit-exact（单元测试 `max|diff|=0`）；
`PF_Q4_HCN_WG` 的 1024 vs 256 只有 xn 的 fp reassociation（`max|diff|` 1.192e-7），
greedy stream 在 depth512/1024 上逐 bit 一致。测试进程用 `PF_TEST_ENV_RELOAD=1` 关闭
`profile_flag/profile_int` 的进程级 env 缓存，以便同一进程内比较 off/on 两套内核
（生产与 benchmark 不设置该变量，仍走缓存）。

内部诊断（默认关，只用于定位；不在上面的主线表里）：`PF_Q4_CAL_SAVE` /
`PF_Q4_SM_SAVE`（保存校准/静态 slot map）、`PF_Q4_HOT_ONLY` / `PF_Q4_HOT_LAYERS` /
`PF_Q4_HOTCHK`（hot-set 标定）、`PF_Q4_FFCMP_H` / `_MAP` / `_NATIVE`（routed-FFN oracle
的变体）、`PF_Q4_GEMV8_SCALAR` / `_RPW` / `_MAX_ROWS`（Q8_0 GEMV 变体）、
`PF_Q4_NOGRP_UP` / `PF_Q4_NO_SHGPU` / `PF_Q4_GEMVDET` / `PF_Q4_ROUTIME` / `PF_Q4_UPDMA` /
`PF_Q4_GRPDBG` / `PF_Q4_ARGMAX_TIME`、`PF_QSA_ATTN_LAYER`（只 dump 一层 QSA）。

The full knob list (including the `PF_QSA_*` dumps) is in
[`../../AGENTS.md`](../../AGENTS.md#environment-variables).

## 9. Dead ends

* **Strata-style full host mirror.**  `PF_Q4_MIRROR=1 --moe-vram-mb 0` keeps
  all 71.7 GiB in pinned host memory and lets the GPU read it over PCIe
  (4.28 GB/s).  On the 544-token prompt that is **14.1 s prefill / 178 ms
  decode**, against the bank's 11.4/9.6 s and 93.3 ms.  The stream re-reads
  the whole working set every prefill/token; the bank's H2D + VRAM is the
  right tier.  The useful part is the pinned mirror as the H2D source
  (`PF_Q4_PIN_SRC`).
* **Host-spill split.**  A static top-R set with the non-resident pairs on the
  host never converged: 5 498 of 5 957 slots changed on the next calibration.
  Routing is a discrete function of the hidden state, so a one-ulp difference
  flips the top-10 boundary; the all-GPU upload-on-miss path avoids the split.
* **Whole-layer bank.**  45.5 s, because 12 of 48 layers cover only ~25% of
  the traffic.  It is the A/B baseline (`PF_Q4_BANK_LAYER=1`).
* **Bigger banks and other transports.**  20000 MB fails to load; 18000 loads
  (125 slots, 17.0 GiB) but is **not** faster than 17500, and 16000 gives 111
  slots / 101.2 ms against 17500's 121 / 93.3 ms - the 17 500/121-slot point is
  the knee.  Parallel staging delays the first DMA (the floor is 170.5 MiB at
  5.9 GB/s), a pinned mirror cannot beat the same H2D, LFU is neutral at 72
  tokens and worse at 200, and a preloaded slot map is churned by the prefill.
  Native Q5_1 down on the host is slower than the generic path.
* **Layer 2 Q5_K banking** (`PF_Q4_BANK_Q5K=1`) is a decode loss (107.2 vs
  93.3 ms) and stays off; the four Q8_0-down layers 4/30/46/47 **are** banked
  through `moe_down_q8_0_launch`, and the native Q5_1/Q8_0 kernels mean those
  layers do not use the generic int8 conversion.
* **2-row batched decode** is 0.85-0.88x (208.1 vs 176.5 ms/step) because the
  routed-expert weight read doubles; the scheduler caps q4 at one row and
  serialises its sequences.  Round-robin (the first attempt at fairness) is
  worse (4.33 vs 5.40 tok/s aggregate) because two live sequences thrash the
  shared bank.
* **The device QSA selector (`PF_QSA_SEL_DEV=1`) is correct but slower.**  It
  selects the identical pool set (512/512 at both depths) and an identical
  32-token stream, but it is **+3.1 ms/token at 3.6k and a wash at 14.6k**
  (118.70 -> 119.02 ms): its device work contends with the routed experts while
  the host selector was already overlapped.  Default off; the host ring/pool
  update is the shipped path.
* **The router is not restructured further.**  The GEMV is already fully split
  over N (512 work-groups, one warp/EU) at 286 GB/s, and the fused softmax+top-k
  is a 39 us/layer serial selection on 2 KB; SLM max merge (+65 %), a 64-bit
  retire mask (+29 %) and a full-lane rank scan (+12 %) all lost.  A K-split
  would flip near-ties for ~5.6 us/layer.  Default: the fused kernel with the
  batched SLM loads (`PF_MOE_RT_FAST`, bit-identical, -0.22 ms/token).
* **Two current opt-ins are not defaults.**  `PF_Q4_HEAD_W4=1` reads the decode
  head from the native-u4 store (head 1.885 -> 1.006 ms, -0.879 ms/token) but is
  lossy (KL 0.0165 at step 12, the first decode step pays ~12 ms), so the raw
  Q8_0 head stays the default.  `PF_Q4_GEMV8_SPLIT_ROWS=4096` (+ `WPR=8`) is
  3.8 ms/step faster at depth 512 but changes the sum order and flips a
  near-tie (KL 4.9e-5 at step 12), so the profile's 512/8 stays the default.
* **MTP** is no-go for this build: the existing one-slot mode-1 forward costs
  257.8/416.4/496.8 ms at n=1/3/5 against 190/230 kill thresholds.  A new
  one-slot k+1-row verify mode would be required, and the 2-row result makes
  the likely 3/5-row cost too high to repay.
* **A 2-chunk prefill layer pipeline** adds ~45% expert copies (+14.5 GiB) and
  lands at ~9.7 s, so it does not reach 7.35 s; a layer-map rebalance drops R
  to ~103 and costs ~10% decode.  The 74 tok/s target is out of reach on two
  cards.
* **Tail-skip** works (120.7 -> 100.1 ms decode on the 96-token TCP prompt,
  KL 0.029-0.037 at near-tie divergences; the numbers were taken at N=7).  It
  is an expert-drop but the default is now **0 (exact)**;
  `--q4-tail-skip N` / `PF_Q4_TAIL_SKIP=N` opts in; the gate is in
  §7.1.

### 9.1 Dead ends from the 2026-11-01 pass

* **A native 4-bit expert bank.**  Designed, measured, rejected.  The u4 store
  is `0.625 B/w`, so gate+up+down is **3,072,000 B/expert - byte-identical to
  the raw GGUF** (`2 x 0.5625 + 0.75`): *no* extra slots, and it is lossy
  (~4.4 % rel-L2) where the raw Q4_K/Q5_1 planes are exact.  A lossless
  `Q5_1 -> k5t` repack is byte-neutral (0.75 B/w) and would only buy the
  kernel's load shape.  Do not re-derive it.
* **The Q5_1 down's 64-73 GB/s is the 24-byte block's load shape.**  Cold
  sweep (`dev/bench_q5cold.cpp`: 256-slot / 300 MB bank, 25 disjoint 10-slot
  subsets, barrier-pair device time): pure `uint4` read **363.5 GB/s** (the
  ceiling), Q4_K gate/up grouped **171**, Q4_K down grouped **178**, Q5_1
  one-lane **98-101**, Q5_1 SG8 NPB=1 **81-85**, SG8 NPB=8 **73.8**, SLM
  row-staged SG8 **52** (slower - the per-row barrier costs more than the
  coalescing buys).  A Q4_K 144-byte superblock feeds a warp 128 B of
  contiguous `qs` per instruction; Q5_1's 16-byte `qs` per block either needs 8
  lanes with duplicate words (SG8) or a 20/32-lane gather (one-lane).  The slot
  scatter is a no-op (73.8 adjacent = spread), the down-plane DMA wait is 3 %
  of the composite `dn`, and the ratio is preserved AOT vs JIT.
* **The byte-neutral 128-value panel repack was implemented, is bit-exact, and
  is SLOWER (`PF_Q4_Q5SB`, default off; measured 2026-11-03).**  The hypothesis
  above - that a superblock repack would reach the grouped kernel's rate - was
  tested rather than assumed.  `q5_1_sb_pack` rewrites each 640-wide down row
  (20 x 24 B blocks) into 5 x 96 B panels (qs[64] in the Q4_K split-half nibble
  order, qh[16], meta[16]) and `moe_down_q5_1_sb_launch` reads it with the
  *same* lane/group/pair map and FMA order.  It is byte-neutral (0.75 B/w, no
  extra GiB), the 43 repacked layers cost 25.2 GiB and 3.4-4.1 s of startup,
  and the result is **bit-identical**: 96 greedy steps produced the same text
  md5 and the same per-step `PF_DUMP_DEC_LOGITS` md5, `PF_Q4_Q5NPB` 1 and 8 are
  identical, and prefill is unchanged (70.35 vs 70.51 s on the 3.2 k-token
  prompt).  **But the down kernel is 0.1797 -> 0.2073 ms/layer (median, 4 128
  samples/layer), i.e. ~70 -> ~61 GB/s.**  The repack cannot change the `qs`
  issue shape: bit-identity fixes one 32-value group per lane and 4 B of `qs`
  per load, so the warp still issues the same four 4-byte loads per group
  slice; what does change is `qh`/`meta`, which the 24-byte block layout served
  as per-block broadcasts and the panel serves as wider, repeatedly-read
  slices.  The form that actually reaches ~100 GB/s is the 16-byte-per-lane
  `moe_row_gemv_impl` (measured 56 -> 100 GB/s), and that necessarily changes
  the reduction/decomposition - not bit-identical.  So the repack is kept as
  the opt-in A/B (`PF_Q4_Q5SB=1`; default 0, `--q4-tail-skip` and the bank
  budget remain the levers), and **the earlier "only route" claim above is
  superseded**.
* **The shared expert must stay on oneDNN at M=1.**  Replacing its three Q8_0
  matmuls with the raw GEMV loses **1.3-1.8 ms/token**: oneDNN is already at
  86-88 GiB/s at this shape, the raw gate/up matches it (91) but the swiglu
  **down** falls to the generic `lane=k` scalar dot at **33 GiB/s** because
  K=640 is not a multiple of 256.  **The launch count, not the math, is what
  costs at M=1, and it is now measured** (`PF_Q4_SHTIME`, barrier pairs over
  48 layers on the §7.2 cell): the shared GEMVs are **5.13 ms/token** fused
  (`PF_Q4_SHFUSE`: `gemm_i8_quant_group` does gate+up in one launch and down
  in one, bit-identical to quantize + one gemm per segment) against **6.74
  ms** unfused, and `moe_gate_add` is **1.64 ms** with `PF_Q4_SHPREF`
  (prefetch eight gate/mixed and shared/out pairs, same add order) against
  **3.67 ms** without.  The earlier "6.3 ms shared FFN, ~3.6 ms of it
  `moe_gate_add`" was the pre-prefetch number and its 3.6 ms was mostly the
  launch gap.  `PF_Q4_SHOVER` submits the shared GEMVs before the routed
  expert's `pre_ev.wait()` and leaves the gate add after `moe_reduce` (decode
  M=1 only).  All three knobs default on, are bit-identical (96-step
  `PF_DUMP_DEC_LOGITS` md5 and the prefill logits match with each on and
  off), and together are worth **2.85 ms/token** (89.67 vs 92.52).
* **Router restructurings that lost** (all bit-identical): SLM max merge
  +65 %, 64-bit retire mask +29 %, full-lane rank scan +12 %.  The GEMV is
  already fully split over N (512 work-groups, one warp/EU) at 286 GB/s, so
  there is nothing to split; a K-split would flip near-ties for ~5.6 us/layer.
  The remaining 39 us/layer is one work-group's serial selection on a 2 KB
  problem - eliminating it entirely is worth only ~1.3 ms/token.
* **Increasing the engram cache.**  `hit ~= cap/rows` exactly, the gather is
  0.075 ms, and the table is 28.8 GB; `PF_Q4_PLE_PREFAULT` costs 26.8 GiB to
  save <= 0.08 ms.

## 10. 历史记录：已废弃的设计与数字

本节保存**不再是当前状态**、但读一次变更时仍有参考价值的记录。正文只描述当前代码。

### 2026-10-27 专家放置与吞吐（旧 map / 旧默认）

旧配置：`--layer-map 0-23:gpu.0,24-47:gpu.1`、tail-skip 7、旧 indexer、无 QSA device prefill。
保留它是为了看各配置的相对关系，不是当前默认。

| configuration | 512-token prefill | decode |
|---|---:|---:|
| host experts, bank off | 48.7 s (10.5 tok/s) | ~500 ms/token (~2 tok/s) |
| whole-layer bank, 18000 MB | 45.5 s (11.25 tok/s) | ~470 ms/token (~2 tok/s) |
| full host mirror, GPU reads over PCIe (Strata-style) | 14.1 s (544 tokens) | 178 ms/token |
| per-expert LRU, all-GPU, 16000 MB, pinned source | ~12.0 s (45 tok/s) | ~101 ms/token (9.9 tok/s) |
| per-expert LRU, all-GPU, 17500 MB, pinned source | ~11.4 s cold / 9.6 s warm (47-56 tok/s) | ~93.3 ms/token (10.7 tok/s) |
| per-expert LRU, all-GPU, 18000 MB, pinned source | – | ~93.3 ms/token (10.7 tok/s) |

In the archive, the pinned expert source is 69.8 GiB of host RAM copied once at
startup.  A cold first prefill is **11.4 s** (the bank calibrates on it); the
second/steady prefill is **~9.6 s (56 tok/s)**.  Decode reaches **~93.3
ms/token (10.7 tok/s)** after ~16 tokens of LRU warm-up; a 64-token generation
is ~15.6 s wall including the warm prefill.  18 000 loads but is not faster
than 17 500.
2026-11-01 之后的当前状态见 §7（warm 3 660-token prefill 65.4 s、decode depth 512
88.2 ms/step、startup 28.0 s warm / 109.4 s cold）；tail-skip 的默认已改为 0（精确专家集）。

### 其他已废弃的路径

* **主机 K/V mirror**：QSA 主机路径曾维护一份 f16 K/V 镜像（48 MB/slot @4k、3.2 GB/slot @256k）
  和一条 K/V D2H 拷贝队列；现在主机稀疏路径直接从 paged pool gather + 反量化，`PF_QSA_F16MIR`
  与 `PF_QSA_COPYQ` 已删除。f16 rounding 的旧 caveat 也随之删除。
* **`PF_Q4_CPU_MISS`**：decode 的 CPU miss 路径测量为 1.49x 慢（见 §6.1），保留为 A/B，默认关。
* **旧 Q5_1 down 默认 `PF_Q4_Q5NPB=8`**：冷流扫描后 NPB=1 才是默认（90.71 -> 89.41 ms/token）。
* **`nat_gemm` 的 M <= 13 限制**：2026-11-03 起 u4/int8 有 M=14/16/20/24/28/32 的
  `nat_gemm_big`；k5/cb4 仍停在 13。旧的“任何 prefill 都落不进 M<=13 窗口”的结论只对 dense
  prefill（模式 2、`v.split == false`）成立。

## 11. 长上下文：KV 精度自动分档、设备选择器、并行精确 top-k、1M

主 K/V 始终是**逐 token 的精确 paged 存储**：QSA 的稀疏只作用在索引器键的 pool 上，被选中的 pool 再展开成它的全部 cell 去读主 K/V——llama.cpp 的 qwen4exp 实现也是如此。1M 时 i4 的逐 token KV 约 6 GB（`kv_cap_mb 6144`），这是 1M 与中等规模 expert bank 共存的代价；早期"每 8 token 存一份主 K/V"的近似已被删除，因为它在长提示上会丢掉请求本身（18k 提示、长系统提示 + 工具时只保留 0-2/7 个事实，精确 KV 为 6/7，llama.cpp 参考同为 6/7）。**KV 精度按 ctx 自动分档**（`policy.kv_tiers`，按 `n_embd` 选档，显式 `--kv-type` 覆盖）：35B f16 <= 64k、i8 > 64k、i4 > 256k。

**设备选择器。** prefill 的 QSA 选择器（`PF_QSA_PF_SEL_DEV`，默认开）整段在设备上跑（索引器 GEMV + 逐行 radix top-k）：16k/64k 从主机 531/473 提到设备 **682/651 tok/s**；128k 需要 i8 KV（f16 容量不够），>80k 时按 16 行把当前层的 pool staging 成 per-device f16 缓冲。decode 选择器在 `policy.qsa_sel_dev_depth`（35B 8192，`PF_QSA_SEL_DEV_DEPTH` 覆盖，`PF_QSA_SEL_DEV=0/1` 强制）之上改用设备端——2026-12-21 的 decode round 把设备链大幅降本（bit-exact score 单次读 pool、early-exit 单 WG top-k、并行 boundary update、nsp 96）并把稀疏设备选择器 decode 录成 command graph（`PF_Q4_DEC_GRAPH_SPARSE`）；quiet A/B 8k 主机 22.1 vs 设备+graph 20.8 ms/tok（steady 20.5 -> 19.4），16k direct 24.6 vs graph 21.1（hash 相同），4k 主机仍快约 0.8 ms，所以交叉点从 16k 移到 8k。主机选择器是 O(depth)。

**并行精确 top-k**（`PF_QSA_TOPK_PAR`，默认开）。decode 选择器的 radix 选择原本在单个 256 线程 work-group 上扫描全部 `n_pool`（1M 时 262k，单 EU ~8192 iter/lane），是 1M decode 的墙。改成多 work-group（每 8-bit 一趟全局 256-bin 直方图 + 单 WG finalize 推进 cutoff + 并行 gather），沿用同一 `qsa_rank_key` 顺序，输出与单 WG **逐位一致**；`n_pool=262144` 时 2.755 → 0.229 ms（~12x），`=0` 回退单 WG。

**1M 实测**（2x A770，map `0-16/17-39`，`PF_PREFIX_CACHE=0`）：`MVMB=16000`（178/256 slots、7.8 GiB、>2 GiB free/card）**pp 228.5 tok/s，decode 3.98 tok/s（251 ms）**；`MVMB=4000`（44 slots）为 174.2 tok/s / 258.5 ms。1M 预填在 `MVMB` 低于 ~10-12 GiB 脊线时是 **PCIe 流送受限**（16k `MVMB` 扫描：4000 时 341 tok/s，12000 时 700；pinned H2D 仅 ~5.2/10.0 GB/s，PCIe 3.0 x8/x16），高于脊线则 compute-bound。1M decode 仍是选择器受限。

## 12. MTP / NextN（35B）

trunk 自带 `blk.40`（完整 HC/QSA/MoE 块）+ `nextn.{eh_proj,enorm,hnorm,hc_head_norm,down,up}`；loader 把它绑到 `qwen4exp_model_extras::draft_layer`（`m.layers` 之外，`n_layer` 仍 40），`PF_Q4_MTP_DRAFT=1` 才绑定/保留页，`PF_Q4_MTP_DRAFT_FILE=<mtp-*.gguf>` 用更锐利的 Q8_0 sidecar（trunk 的 Q4_K_M 头接受率是 no-go，40-55% step-0）。`--mtp N` 走模型自有直连路径：设备端 draft（一个 blk.40 块 + LM head；本轮缓存/拆头/Q8 MoE 后 **1.86-1.94 ms/step**，旧版 4-5 ms/token；argmax 与 host 参考一致；Q8_0 sidecar teacher-forced 接受率 62-83%/step），`q4_forward(mode=2, N+1)` verify 对 GDN/conv/PLE 历史 + 位置式 KV 做**精确回滚**（同状态自测 20/20，仅近 tie 分歧，margin<2）。draft 的逐流输入是 `eh_proj([enorm(emb(t_p)); hnorm(h_{p-1})])`，其中 `hnorm` 对整个 `hc*n_embd` 做**一次** RMS（对 stream 取均值会崩，37.5%→62-80%）。

**draft 侧缓存与步骤优化（2026-12-20，2x A770，外部 Q8_0 sidecar）：** 一次请求的 cold init 原本每次 `generate_spec` 都重新做 28 次串行 pageable H2D（工作集 ~0.9 GB）+ 分配，实测 0.40-0.95 s（冷盘基线 4.2 s）。现在：
`q4_mtp_gpu_init` 用两块 8 MiB pinned staging 槽把 host memcpy 和 H2D 重叠（一次最后 wait），初装 **173-186 ms**；跨请求把整个 `q4_mtp_gpu_state` 缓存在 `qwen4exp_state::q4_mtp_gpu`（key：sidecar 路径/几何/device/cap，1400.3 MiB 记入 `dev_used_bytes_`，释放时扣回并在 `q4_destroy` 中先于队列销毁），下一次请求只 memset 可变 f16 KV ring + 重置元数据，**init 0.04-0.05 ms**（`PF_Q4_MTP_CACHE=0` 恢复每次初始化，输出 hash 相同）。draft 单步从基线 3.15 ms/token（本地 phase profiler ~3.3 ms）降到 **1.86-1.94 ms/token**（128-token sweep k=1..6，未开 profiler）：
* LM head 走已有的 `policy.head_split` 两卡半 store（`i8_grp_quant_gemv_fast_launch`，每卡半个 124160x2048 int8，各卡本地 `mtp_argmax_launch`，host 只交换 2x(idx,val) 并按 trunk 的 strict-`>`/最小编号规则合并）：head **1.41-1.56 → 0.79-0.82 ms/step**（半个 head 270 MB / ~376 GB/s 带宽底 ~0.72 ms），与完整 head 逐位相同（split 开关 selftest/hash 相同）。
* Q8_0 路由专家走量化激活块的 native-block dp4a：新增 `moe_gate_up_q8_0_launch`（每 warp 一个 (active expert, output row)，8 lane 覆盖一个 32 值 group，`dp4a_s8s8`，每 group f16 scale，gate/up 同一遍读出并写 `silu(gate)*up`），down 复用 `moe_down_q8_0_launch`，激活由 `moe_actq_launch` 生成；gate/up **0.30 → 0.08-0.09 ms/step**，整个 routed MoE ~0.42 ms/step。这只改变 draft 侧累加/量化次序，verify 目标输出仍由 margin oracle 控制；测试提示词上 hash 与 `PF_Q4_MTP_SELFTEST` 行数与旧 float 路径相同，且 `PF_Q4_MTP_Q8MOE=0` 可回退。
* CSR 四步融合为 `moe_csr_build_launch`；`eh_proj` 四流作为同一 `gemv_group` 的四个 segment 一次发射（`PF_Q4_MTP_EH_FUSE=1`，逐行向量化 Q8 算术语义不变、bit-identical），eh_proj **0.18-0.21 → 0.11-0.15 ms/step**（尝试的 TB=8 padded GEMM 反而 0.39-0.43 ms，已拒绝）。
* 残差 D2H 改为异步写 pinned `hnext_host`（步末在 head 后等待并拷给调用者），跨卡 8 KiB hidden 走 pinned `hstage_host` 且非阻塞 enqueue 另一卡的 GEMV；HC head/跨卡段 **0.47-0.52 → 0.11-0.13 ms/step**。
* 其余 phase（profiler 含边界 wait）：input 0.03-0.05、hca 0.11-0.13、attn 0.24-0.25、hcf 0.13 ms。没有新增 device-profile 字段（复用现有 `policy.head_split`）；`PF_Q4_MTP_GPU_PROF` 提供分阶段计时，`PF_Q4_MTP_TIME` 记录 init/reuse/free 和 cycles/step 平均。冷/暖、k sweep、selftest、已知风险见 `docs/PERFORMANCE.md` §19。

**MTP orchestration / 批处理前缀 / draft 命令图（round 3，2026-12-20）：** 模型自有路径不再用一个一个单 token decode 来准备 prompt 的 draft 残差，也不再让 draft 每个 step 做残差 D2H/H2D 与 host cat 拷贝：
* 默认走模型自己的 chunked prefill 捕获每个 prompt 位置的 trunk HC residual（mode-2 按 `kMaxT=32` 的倍数、内部 1024 chunk，最后 `<kMaxT` 走 mode-1；`PF_Q4_MTP_CHUNKED_PREFILL=0` 恢复旧的逐 token decode 捕获）。29-token prompt 的 prefill **518 → 142 ms 热（首请求冷 ~215 ms）**；98 token 312 ms；898 token 1010 ms（890 tok/s，全部 residual 捕获）。旧路径与 plain prefill 在近 tie 上不同；切换后与 plain prefill 状态一致，selftest 仍是 idx19 近 tie（margin 0.236 < 2，行 ok25/bad6/near-tie4/max 9.12，stream 26/32），`PF_Q4_MTP_CHAIN=0/1` 输出 hash 相同。
* `q4_mtp_gpu_commit` 只跑 KV producer 前缀（`eh_proj` + HC attention mixer + q/k/v + `qk_norm_rope` 写 draft KV），不再跑 attention 输出/FFN/MoE/HC head/head：29-token prompt 的 staging **28.0 → 11.6 ms**，长 prompt 0.96 → 0.32 ms/token（898 token 288 ms）；`test_q4exp_mtp_accept` 71.2% 接受率不变，GPU commit 0.34 ms/step。
* draft step 的 `h_prev` 直接留在 draft 设备的 `st.res`（不再每步 32 KB residual D2H/H2D、host 拼 cat）；新 kernel `q4_mtp_cat_launch`（单 WG，含单元测试）用 pinned 的 `enorm(emb(tok))` 行和设备端 residual 拼 `cat`。固定形状的 draft block（input prep → eh_proj → HC attn/attention → HC ffn/MoE → nextn hc_head）按 attention split 数 `nsp` 录成 SYCL command graph，回放时由 graph 内 copy node 读 pinned 的 `pos`/`tok`/8 KiB norm 行；descriptor ring 独立稳定。`PF_Q4_MTP_CHAIN_GRAPH=0` 回退直接 device-input 发射（已测）；capture 失败只关 graph；graph 随 draft state 缓存跨请求复用（冷状态首次 capture 约 3-5 ms）。split LM head 仍直接两卡 readout，`hout` staging 与上半个 head 重叠、
  用 event wait。共享机器 CPU 负载下 A/B：chain graph draft **8.53 vs legacy 11.27 ms/cycle**（k=4）；安静时约 0.2-0.5 ms/cycle 收益且输出 hash 相同。
* 下一周期的 `h_prev` 经 pinned buffer 从 device 0 `b.res[j]` 拷到 device 1 `st.res`（residual stage **0.33 → 0.06 ms/cycle**）；verify split head 让 device 0 的 stage copy/quantize/rows_multi/argmax 立即入队、与 device 1 的 hout copy 重叠（VTIME head 1.55 → 1.45 ms）；首个 greedy token 用 `engine::fetch_greedy_argmax(0)` 避免 993 KB D2H（需要 `first_logits`/`PF_DUMP_Q4LOG` 时仍走 `run_head`）。没有新增 device-profile 字段（都是运行时开关）。完整表/拒绝项/风险见 `docs/PERFORMANCE.md` round 3。

**关键性能点：** verify 不能用 prefill 的 M=8 expert tile 跑 3-5 个真实行——改用 decode 形状的 expert 核（`dec = (mode == 0) || q4_verify_on_`），verify 84 → 70 ms。**实测**（唯一文本，同配置两侧）：**k=4 1.47x @256**，k=3 1.24x @536 / 1.18x @1280，k=4 1.22x @2048（最佳 k 随深度）。残余 verify ~1.9 step **不是** expert 并集（那只有 ~2-3 ms/行），而是固定的 **oneDNN M>=2 int8 GEMM 惩罚**：M=1 走快 GEMV 类核，任何 M>=2 走通用 `jit:gemm`，40 层累计 ~28 ms 且基本与 M 无关（全驻留、M-pad 都中性；raw TB=8 反而 3x 更差；逐行 M=1 是 3x 带宽）。要再快需要原生 small-M int8 GEMM，所以 **~1.47x 是当前内核库的上限**。MTP 运行在 `idx_top_k=2048` 键以内默认 dense（与参考 selector 数学等价），超过时默认 QSA（设备 selector，部分接受时显式回滚 indexer ring 与 accepted prefix，`PF_Q4_MTP_QSA=1/0` 可强制）；`PF_Q4_MTP_COMMIT_BATCH` 自 round 6 起默认 16（见下）。draft 的私有 KV ring 自 round 6 起默认按需增长（`PF_Q4_MTP_CAP=0` 不封顶，分配失败才回退普通解码并打印一行）。serve 路径在 `PF_MTP_SERVER=1` 且为单个 greedy 选择时，经 `engine::generate_spec`（`arch_ops::mtp_generate` 钩子）运行本架构自己的 draft/verify 循环。

**长上下文 MTP（round 5，2026-12-21）：** 超过 `idx_top_k=2048` 键时 verify 默认走 QSA 设备 selector（`pc_active` 与 `mtp_dt` 同时存在时允许 `pf_sel_dev`；16k verify 89 → 47.7 ms，k=4 cycle 57.7 ms = 17.7 ms/token，比 plain 23.6 快 1.33x；4k/64k 分别为 56.4/62.4 ms cycle，64k 19.7 vs plain 26.8 ms/token）；部分接受时回滚 indexer ring（每层保存 pre-ring 与 verify 行 raw keys，恢复后按 accepted 行重放 `qsa_idx_update_batch_launch`；`PF_Q4_MTP_SELFTEST` 保存/恢复 QSA slot 状态）；`idx_top_k` 以内保持 dense（数学等价）。`PF_Q4_MTP_COMMIT_BATCH`（round 5 为 8，round 6 起 16）用 M 行 verify 核批量提交 prompt draft KV（4k stage 732 → 221 ms，64k 3.55 s）。round 5 时默认 `PF_Q4_MTP_CAP=65536` 对 64k+128 回退 plain；16k/64k 128-token 生成总时间因 staging 线性于 prompt 仍略慢于 plain（cycles 1.33x/1.36x，break-even ~150/~500 token）。顺带修复 `i8_grp_gemv_rows_multi` NS≥3 段扫描（用 `seg_v[si]` 而非 `seg_v[t]`，3 段 q/k/v 会把 q 行读成 v 权重），新增 NS=3 单元测试。完整表见 `docs/PERFORMANCE.md` MTP round 5。

**长上下文 MTP round 6（2026-12-21）：16 位置批量 + 精确 compact eh_proj + 动态 ring。** `PF_Q4_MTP_COMMIT_BATCH` 默认 16（`PF_Q4_MTP_BIG_BATCH=0` 退 8；三个 M 行 verify 核加 M=16）。`PF_Q4_MTP_EH_SHARED=1`（默认）只传一份每 token 的 `enorm(emb)`：`[T][n_embd] enorm + [T*hc][n_embd] hnorm*hprev`（40 KB/token 对 64）；`q4_mtp_eh_quant_launch` 用 `qv_quant_rows_sg` 的精确量化（`lmax/127`、零组 scale=1、`inv=1/sc`），`q4_mtp_eh_batch_launch` 复刻 SG16/C=2 verify 累加顺序（8 行/2-token 行组、512 线程 WG 64 列、4×32 组 K 分块入 8 KB SLM），draft KV 与旧 2-token 路径逐位一致（512 `f37e9820c9f65260` acc1.12；4k `cdfd62ac8e2c9b32` acc1.67 diff17 first111；16k acc2.33；4k selftest N=128 首次分歧 idx111 margin0.113）。Stage：512 24.2 ms（旧30.2）、4k 205.9（旧220-226）、16k 974.7 重载（正常约840，旧882）、64k 2983.4 ms（旧3545，1.19x）。拒绝：非精确 compact 核（512 stage16.6 但 4k acc 降到1.42、decode 24.00 vs 22.99）、精确 MROW=16 变体（29 spill 无收益）、pinned residual D2H（4k cap 34→99 ms，默认 0）；k=4 仍最优（4k k1/2/4/6 decode 24.87/24.36/22.99/25.04），未加自适应 k。`PF_Q4_MTP_CAP` 默认 0：`mtp_ring_ensure` 保留缓存权重、按需重分配 draft f16 KV ring+表（缓存键不再含 cap，扩容时清 draft graph、更新显存记账，失败回退 plain）；64k+128 直接运行（`GPU draft on device 1: 65676 positions, ... 1005.8 MiB device`，~2 KB/位置，128k 约 256 MiB ring），显式 `PF_Q4_MTP_CAP=500` 仍打印超限并回退 plain。新增诊断 `PF_Q4_MTP_STAGE_PROF=1/2`、`PF_Q4_MTP_SELFTEST_N`；新增 `q4_mtp_eh_quant_launch`/`q4_mtp_eh_batch_launch` 单元测试与 CPU `cpu_q4_scale_mul`/`cpu_q4_all_finite`。完整表见 `docs/PERFORMANCE.md` MTP round 6。

## 解码命令图（`PF_Q4_DEC_GRAPH`）

`PF_Q4_DEC_GRAPH`（**默认开**，`PF_Q4_DEC_GRAPH=0` 关闭回落到直接路径）让 qwen4exp 的 decode 走一条 SYCL 命令图回放路径，而不是
`q4_forward` 的逐 kernel 提交。`q4_build_decode_graphs` 用 `split_md_phases()`
把层循环切成连续的设备段（本模型是 `[dev0 embed+0..19]`、`[dev1 20..39]`、
`[dev0 head]`），每段在各自 queue 上 `begin_recording`/`end_recording` 录一张
图；`q4_replay_decode_graphs` 逐段 `ext_oneapi_graph`，段间的残差用现有的
host staging handoff（`q4_handoff_res`）。图的可用前提是全驻留专家 bank（无 router-ids D2H / LRU）、全 GPU
分区、QSA 稠密等价（`pos+1 <= idx_top_k`）且 `PF_QSA_DEFER` 开启；任一不满足或
录制失败就回落直接路径。默认开。

每步主机状态：`q4_dec_prologue` 做 16-gram PLE gather（`q4_ple_raw_` 可用时
device XACT 投影在录制段里，因此不再重复执行 host key/value 投影）并刷新 conv
的 slot/pos/base 与 QSA pending 的 pos/slot；`q4_dec_epilogue` 做 PLE 历史追加和
`qsa_flush`。`step_info` 现在也走设备镜像：录制段的开头把
`memcpy(info_dev, d_info, sizeof(step_info))` 录成一个图节点（源是 host USM，回放时
读取当前内容），只写本段所在的 device，所以回放 kernel 读 `ginf(dev)` 与直接路径
一致，且不把每个 work-group 的 host 读取带回来。

### 2026-12-19 round-8 修复与重测

之前 `PF_Q4_DEC_GRAPH=1` 在 2x A770 上坏掉（常量流 `8307 8307 ...`、hash
`1cd5647e18375b8b`；phase 1 span ~49 ms）的根因是**录制段的 attention 层索引从 0
开始**：`q4_forward` 直接路径的 `attn_idx` 随全局层循环递增，而录制 phase 1
（`il_begin=20`）重新初始化为 0，于是 dev1 的 5 个 attention 层（全局 attention
索引 5..9）拿到了 dev0 的 attention 层 0..4 的 KV/QSA 指针。既写错/读错卡上的
KV（输出错），又让 dev1 kernel 跨卡访问 dev0 的 KV（phase 1 变慢）。修复：
`attn_idx` 在录制开始时按 `[0, il_begin)` 内非 recurrent 层计数预置。另把
`q4_dec_prologue` 在 device XACT 可用时的 host PLE 投影去掉（prologue 1.2 -> 0.01 ms），
并把 `step_info` 的 H2D 镜像录进图（此前 capture 强制回 host 指针）。

A/B（2x A770，AOT Release `acm-g10`，oneDNN 2026.1，`bench_tg <gguf> 512 32 2
0-19:gpu.0,20-39:gpu.1`，env `PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0`，
交替 4 个进程）：直接路径 best **21.8-21.9** / mean **22.0-22.1 ms/tok**，进程 CPU
**25.8-26.2** ms/tok；命令图 best **21.1-21.2** / mean **21.5-21.6 ms/tok**，进程 CPU
**21.3-21.4 ms/tok**，hash `d9dad41601e82183` 完全一致。图的一次性构建约 25-35 ms
（计入首次 decode 进程；`tg32 reps=2` 中 rep0 多约 0.6-0.8 ms/tok，rep1 即稳态；
tg8 单进程会被这 30 ms 放大为 ~+4 ms/tok）。稳态 `PF_Q4_STEP_TIME=1` 拆分：
prologue 0.01、enqueue+handoff 19.4、drain 1.5、epilogue 0.01 ms；两段设备
9.8 / 9.5 ms + head ~1.4 ms。图现在把主机侧/驱动线程开销降约 4.5 ms/token，并且
wall 略快 0.7-0.8 ms/token（剩余 kernel dispatch 仍主要在 device 上）。

正确性 cell（graph 与直接路径同 hash）：depth512 tg8 `d9405c7113a8ac6e`（含
`PF_Q4_DINFO=0`、`PF_Q4_NOQSA=1`、round-7 fusions 全关）；depth1024 tg8
`047504ee8d498d61`；depth2040 tg16 跨过 2048 QSA 边界后回落直接路径
`d89843db04e03c09`；`0-16:gpu.0,17-39:gpu.1` map 也是 `d9405c7113a8ac6e`。
`tests/engine/test_q4_graph.cpp` 在同一 engine 里图回放 vs 直接路径逐 logit
比较（depth128, 8 steps, `max|diff|=0`）。

### 当前 decode 每 token kernel launch 数（UR trace，直接路径，depth512/tg8）

共 **705** 个 kernel launch（`bench_tg` 固定 teacher-forced 8 步与直接路径差；
UR trace 统计 `urEnqueueKernelLaunch` 名称）。按类别：

| 类别 | launches | 说明 |
|---|---:|---|
| HC（40 层 + head） | 248 | 80 down（signed vsplit）+ 80 up+inject+mix + 77 combine+norm + 3 combine + 4 norm（layer0/layer1/layer20/head）+ head silu/mix/up/down 4 |
| routed experts（40 层） | 200 | 每层 5：router logits + router softmax/top-k/CSR + gate/up + silu/quant（或 Q5_K raw gate/up）+ down+reduce+gate；其中 32 层 u4 bank 2 kernel，8 层 Q5_K raw 2 kernel |
| shared expert（40 层） | 80 | 每层 gate+up（vsplit）、down（dn16）各 1 |
| GDN（30 层） | 120 | 每层 4：qkv group 1 + conv 1 + recurrence 1 + norm+ssm_out 1 |
| attention（10 层） | 50 | 每层 5：qkv group 1 + qk_norm/rope 1 + attn 1 + combine 1 + wo 1 |
| LM head | 1 | fast grouped i8 GEMV |
| PLE（layer 1） | 4 | bf16 key/value + gate + gated_norm + conv residual |
| embed / heads 之外 | 2 | embed 1 + repeat-to-HC 1 |
| **合计** | **705** | 30 个 GDN 层 17/层 + 10 个 attention 层 18/层 + extras |

**可融合的剩余机会（按上限收益排序，均为 launch 数；5 us/launch 只是上界）：**
1. **routed u4 gate/up + silu + quant（32 层 = 32 launches）**：`moe_u4_gateup_siluq_launch`
   已实现且 unit-test 逐位一致，但 `A.csr_xq/asa/xs` 在 qwen4exp 晚建 u4 bank 时
   `moe_u4_setup_all()` 只补了 `a.gu`，CSR scratch 仍为 null，`fuse_guq` 条件失败，
   于是每层退化成 `moe_u4_gemv_impl` + `moe_silu_quant_fused_launch` 两次 launch。
   在 `moe_u4_setup_all()` 补分配 CSR scratch 即可启用（bit-exact；~0.16 ms/step
   上界 + 省 `A.gu` 往返；未在本 commit 改，避免碰 kernel/engine 所有权）。
2. **Q5_K 8 层的 gate/up + quant（8 launches）**：raw bank 的
   `moe_grp_impl<13>` 已含 silu 后仍单独 `moe_actq_launch` 做 quant；把 quant 折进
   grouped kernel 可省 8 次（需要新 kernel 变体，bit-exact 可做）。
3. **GDN conv+recurrence（30 launches）**：每层 conv 与 recurrence 两次 launch，
   融合需在 recurrence work-group 内重算 conv 窗口（省 30 launches，CONVOUT 流量小，
   收益主要是 launch；实现复杂）。
4. **attention combine + wo（10 launches）** / **qk_norm_rope + attn（10）**：
   前者可把 partial reduce 折进 wo GEMV 的 activation staging（bit-exact，省 10
   launches）；后者要把 KV 写回和 norm/rope 折进 attn kernel，风险较高。
5. **HC combine+norm+down**：`PF_Q4_FUSE_HCD=1` 已实现且 bit-identical，每 HC
   block 省 1 launch（80 total），但 round-5 实测在 depth512 慢 ~0.1-0.2 ms/step
   （16 个 work-group 重复 combine），保持默认 off；HC 其余 3-launch chain
   已是依赖链最短（combine+norm / down+silu / up+inject+mix）。
6. 路由 router logits + top-k/CSR（40）和 shared gate+up/down（80）都受全局
   top-k / 完整 activation 依赖限制，单 kernel 会失去并行度；不建议。
   图本身已消掉主机提交（进程 CPU -4.5 ms/tok、wall -0.7 ms/tok）；剩余
   705 个 launch 的 device dispatch gap 上界 705*5 us≈3.5 ms，但实测图对直接
   路径 device wall 只差约 ~0.7 ms，即多数 gap 被 in-order queue 遮盖。

`PF_Q4_STEP_TIME=1` 是该路径的诊断：直接路径打印 `submit`/`flush+drain`/`total`，
回放路径打印 `prologue`/`enqueue`/`drain`/`epilogue` 以及每段的设备 span。

## 13. Round-7 decode optimization (2026-12-19)

Three bit-exact changes in the qwen4exp model-owned decode path; all stream
hashes are unchanged on the 35B (`depth512 tg8/tg32`, `depth1024 tg8/tg32`).

* **Device `step_info` mirror (`decode.device_info`, `PF_Q4_DINFO`).**
  `q4_bufs::info_dev` is a per-device `step_info` allocated in `q4_alloc`;
  `q4_forward` enqueues one H2D copy per device at the top of the call.  Under
  graph capture the copy for the recorded phase's device is a graph node (the
  source is host USM, read at replay time); round-8 added this so the fused
  GDN conv path is active in the graph too (the direct path's `q4_info_on`
  condition is not disabled by `cap`).  Every qwen4exp kernel launcher receives
  `ginf(dev)` (embed, conv_l2/conv_state_update, gdn, gated_norm,
  qk_norm_rope, attn, attn_combine), removing a PCIe read of the metadata
  fields from every work-group.  Host-side code still uses `inf`; launchers
  must not dereference the `step_info *` on the host — qwen4exp passes the
  host-known `tpb`/`n_real` explicitly (`inf->tpb`, `nreal_arg=1`) to
  `gdn_conv_launch`/`conv_l2_launch`/`conv_state_update_launch`/`gdn_launch`.
* **GDN coefficient precompute (`decode.gdn_precomp`, `PF_Q4_GDN_PRE`).**
  The decode WG4 conv launch computes `bt = sigmoid(beta)` and
  `g = exp(ssm_a * log(1+exp(alpha + dt_bias)))` once per head (on the v-head
  group's lane 0, into `q4_bufs::gdn_bg`, sized `2 * dt_rank`; the old
  `2 * R * dt_rank` allocation was R-times oversized) and
  `gdn_f4_shared_kernel<C, 8, true>` reads them instead of evaluating the
  three transcendentals in every row warp.  `gdn_head_coeffs` is shared by
  both kernels; the recurrence output is bit-identical to the fallback.  Only
  plain single-row decode enables it (`mode == 0, n_tok == 1, n_rows == 1`).
  Probe: GDN recurrence 38.6 -> 29.8 us, conv+gdn pair 48.2 -> 41.0 us/layer.
* **Signed warp-split HC down (`decode.i8q_hcdn_vs`, `PF_Q4_HCDN_VS`).**
  For `K == 8192, N == 256, one segment, up == nullptr`, the grouped-int8
  quant GEMV uses `i8_grp_quant_gemv_vsplit_signed_impl<RB=8, W=4>`: the same
  geometry/SLM staging/warp-split/exchange and lane-order float accumulation
  as the vsplit kernel, but signed `dp4a_s8s8` on the stored int8 weights
  (no `0x80` bias XOR), no `xs` activation-sum plane and no xs staging.
  Probe 26-31 -> 21.5 us/call; output is bit-identical to both the old vsplit
  and the fast kernel.
* **Residual measurement.**  `PF_Q4_PHASE=1` (wait-serialised; relative
  shares only) attributed the non-MoE ~18.7 ms as GDN 6.6, attention 3.1,
  HC 6.9, head 1.6, PLE 0.4; isolated AOT probes put dense GEMV calibration at
  ~290-297 GB/s (qkv group 90.6 us, ssm_out 30.8 us) against HC down ~100 GB/s
  and GDN conv+gdn 56.2 us/layer, plus ~5 us per launch in an async loop.
  The ~10.3 ms round-6 residual is therefore dominated by small-grid kernel
  device time and launch gaps, not host submission; the three changes above
  remove ~0.6-0.7 ms of it (24.1 -> 23.5 tg8 @512, 23.3 -> 22.7 tg32 @512,
  23.7 -> 23.2 tg32 @1024).  Rejected: HC up xor reduction (no speedup,
  changed bit hash), one-warp-per-row HC down (29-67 us), W8/RB4 and W2/RB8
  signed vsplit (22.2/26.0 us vs 21.5 us).

## 14. Round-8 decode optimization (2026-12-19)

**GDN conv + window shift folded into the QKV grouped-int8 GEMV**
(`decode.gdn_conv_gemv_fuse`, `PF_Q4_GDN_CONV_FUSE`, default 1 on all three
profiles).  On the 35B the decode GDN token-mixer group is four grouped-int8
segments sharing K=2048: `wqkv` (8192 rows), `wgate` (4096), `ssm_beta` (32)
and `ssm_alpha` (32).  The QKV rows map one-to-one to conv channels
(`qkv_dim = 8192`, 64 channel groups of `d_state = 128`), and the single-token
causal conv + 3-tap window shift are per-channel, so the row epilogue can do
them with no cross-work-group sync.

`q4_gdn_conv_gemv_launch` (`src/backend/gpu/kernels/q4_mixer.cpp`) is one
launch for the whole four-segment group.  It copies the fast grouped-int8
GEMV's activation quantizer and per-row dp4a/reduction order verbatim, so the
QKV/gate/beta/alpha outputs are bit-identical.  In the QKV rows lane 0 of the
row's warp computes, after writing the raw QKV value:

* `acc = fma(w_i, tap_i, ...)` in the exact `i = 0..3` order of
  `gdn_conv_wg4_kernel` (`sycl::fma` is explicit: plain `acc += w*x` compiled to
  a different contraction and moved 16/384 test values by 1 ulp);
* `conv_out[ch] = silu_f(acc)` (pre-norm for the q/k groups);
* the conv window shift `cstate = [c1, c2, x]` and the prefix-cache snapshot
  (same `pos+1` 32-token-boundary cap lookup as the conv kernel).

The beta and alpha segments share one work-group: warp `h` evaluates beta row
`h` then alpha row `h`, writes both outputs and computes `bt`/`g` with the same
`gdn_head_coeffs` expression the conv kernel's v-head precompute used, into
`q4_bufs::gdn_bg`.  The grid is `ceil(qkv/RB) + ceil(gate/RB) + 1` work-groups
(385 at RB=32 vs 386 for the unfused four-segment launch).

**Why the q/k L2 norm moved to the recurrence.**  With RB=32 rows per
work-group (one row per warp) a 128-channel q/k group spans four work-groups,
so the L2 reduction cannot be closed in the row epilogue without a grid sync.
`gdn_launch` therefore takes `qk_norm_pre`/`norm_eps`; when the fused GEMV ran,
`gdn_f4_shared_kernel` (and the scalar/f4 fallbacks) applies the exact WG4
association `((v0^2+v2^2) + (v1^2+v3^2)) -> sg_sum` to the staged pre-norm q/k
and multiplies by `1/max(sqrt(ss), eps)` before the recurrence, which is
bit-identical to reading the normed `conv_out` the conv kernel used to write.
The conv launch (and its state shift + coefficient precompute) disappears; the
raw QKV output is still written for the MTP qsave/debug paths.

Fallback (the old `gdn_conv_launch` + `gdn_launch` pair) covers prefill, mode
1/2, batched/CPU rows, MTP verify, non-4 conv kernels, other head geometry, a
segment missing from the oneDNN grouped-int8 store, `PF_Q4_GDN_PRE=0`,
`PF_Q4_DINFO=0` and `PF_Q4_GDN_CONV_FUSE=0` / `PF_MIXER_GEMV_FAST=0`.  Graph
capture is **not** a fallback: the round-8 phase-local `step_info` mirror plus
the round-8 capture fix makes the fused path record normally
(`test_q4_graph` max|diff|=0); the older "graph capture (no device step_info
mirror)" note was stale.

**Attention QKV GEMV + `qk_norm_rope` fusion — rejected structurally.**  On the
35B the attention GEMV group is wq 8192 rows (`16 heads x [q 256 | gate 256]`),
wk 512 and wv 512.  `qk_norm_rope` reduces the 256-channel per-head Q/K L2 norm
and rots per head, then writes the KV pool.  Under the row-per-warp GEMV grid
one head spans 8 work-groups (16 for q+gate), so a row epilogue cannot see a
complete head; making one work-group own a head (32 warps x 8-16 rows each)
would cut the 288-work-group grid to roughly 20 and serialize the 0.8 ms GEMV
to remove a 0.4 ms rope launch.  No bit-exact row-epilogue form exists without
that geometry change, so it is not shipped.  The attention combine+wo fusion
was already rejected in `q4_mixer.cpp` (2.4x slower).


## 15. Round-9 routed expert scratch / gate-up+silu+quant fusion (2026-12-19)

**Late-bank scratch fix (bit-identical, default on).**  `moe_u4_setup_all()`
runs after `alloc_buffers()` for qwen4exp, because the profile's `moe` owner is
the architecture rather than the engine cache.  At `moe_acts_alloc()` time
`moe_host_only_` was true, so the pre-bank predicate skipped every bank scratch
and the late backfill only provided `A.gu/g2/pos`; `A.csr_xq/asa/xs` stayed
null and `q4_moe_gate_up`'s fused `fuse_guq` test failed silently, leaving all
32 u4/cb4 layers on the two-launch path.  `moe_bank_scratch_alloc()` is now the
single idempotent allocator shared by `moe_acts_alloc()` and
`moe_u4_setup_all()`, called only for devices that actually hold a banked
layer.  For qwen4exp's late bank it sizes the CSR rows at `n_ff_exp` (the fused
decode stride; `PF_Q4_XMX=3` prefill still requests `n_embd` + `csr_corr`) and
skips the generic `A.gather` consumer: default scratch is ~5.3 MiB/device
(`cp = P+512` rows, `n_ff=512`) against 22.2 MiB/device for the generic
`n_embd` shape.  The on-demand staged-u4 path (`PF_Q4_U4_STAGE=1`) gets its
scratch after `q4_alloc_banks()` because those slot banks are built inside it.

**Q5_K fused grouped gate/up+silu+quant (`PF_Q4_FUSE_GUQ5`, default on).**
`moe_grp_gate_up_q5_siluq_launch` is the grouped decode kernel's case-61 tile
(M=1, NSG=32, C=1, looped grid; Q5_K type 13) with a new `SILUQ` epilogue: the
32 column values of one pair row are staged, max/scale/round/clamp and the
integer group sum reproduce `moe_actq_launch`'s bits (max is order-independent,
integer sum exact), and the quantized tile goes straight to
`csr_xq/asa/xs` (optional f32 `out_h`, like the u4 fused kernel).  It removes
the 8 Q5_K layers' `moe_actq_launch`.  Unit test
`test_kernel_units_moe2::test_grp_q5_siluq` gates bit-exactness against
`moe_grp_gate_up_launch(dec=1)` + `moe_actq_launch` for identity/swapped slot
maps, an inactive expert slot (skipped row unwritten), and a null `out_h`;
`ci/kernel_test_map.txt` has the row.  u4/cb4 fused launches also get a null
`out_h` check, and the host `PF_Q4_GU_TIME` line reports `fused=1` when either
fused path ran.

**Audit fixes in the same scope.**
* `PF_Q4_U4_STAGE=1` (on-demand u4 slot bank) cb4 fused and GEMV fallback used
  `A.ids` while the non-cb4 sibling used `c.ids_out`; with `PF_Q4_IDS_HOST`
  default on, `A.ids` is stale and the router wrote only the pinned host
  `ids_out`.  Both now use `c.ids_out`.
* `q4_moe_down`'s Q5_1/Q8_0 dedicated dispatch set `okd=true` without checking
  the launcher's shape preconditions (`n_ff_exp % 32 == 0`, positive rows;
  Q5_1 panel also `% 128`).  A bad shape made the launcher return without
  writing and skipped the final fallback, leaving a zero/stale down output; the
  guard now falls through to the next path.
* `PF_Q4_U4_DECG` semantics/comments corrected (it is an A/B switch: `=1`
  forces the grouped decode path, default 0 uses fused GEMV); the stale "GEMV
  is measurably wrong" text was the old missing-scratch symptom.
* Pre-existing boundary-check violation `q4_share` in `engine.cpp` renamed
  `shared_mixer_scratch`; `check_arch_boundaries.py` is clean.

**Measured on 2x A770 (AOT Release `acm-g10`, oneDNN 2026.1,
`bench_tg <gguf> <512|1024> 32 1 0-19:gpu.0,20-39:gpu.1`, env
`PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0 PF_Q4_DEC_GRAPH=0`,
alternating processes, calm load).**  Both fused paths are enabled and
bit-identical (`[gu] fused=1` for all 32 u4/cb4 and 8 Q5_K decode layers):

| cell | depth512 best | depth1024 best | hash 512 / 1024 |
|---|---|---|---|
| `PF_Q4_FUSE_GUQ=0` (two-launch baseline) | 21.4-21.5 ms/tok | 21.8-22.1 ms/tok | `d9dad41601e82183` / `0d2b24dad5e83d3f` |
| default (u4+cb4 + Q5_K fused) | 21.6 ms/tok | 21.9-22.2 ms/tok | identical |
| u4+cb4 fused, `PF_Q4_FUSE_GUQ5=0` | 21.6 ms/tok | - | identical |

With the decode graph on (merged default, depth512 tg32 reps=2): baseline
best 20.6-20.7 / mean 21.0-21.1 vs fused best 20.9 / mean 21.3 ms/tok, hash
identical.  So the fusion removes 40 launches/token (32 u4/cb4 + 8 Q5_K) and
the `A.h` write/read, but on A770 it measures +0.1-0.3 ms/token slower in situ,
even though the isolated kernel microbench had it 2 us/layer faster.  The
likely cause is occupancy/parallelism: the fused u4 kernel uses one 512-thread
WG with 19.6 KiB SLM per (pair, 32-channel block) ~ 128 WGs/layer, while the
old `moe_u4_gemv_launch` (RB=16, N=2*n_ff=1024) launches 512 WGs of the same
width with 4 KiB meta SLM.  Kept default on per the task directive with
`PF_Q4_FUSE_GUQ=0` / `PF_Q4_FUSE_GUQ5=0` as A/B restores; Q5_K fused adds no
separate delta (`U4ON` and `BOTH` both 21.6).  `test_kernel_units_moe2` all
units OK (`PF_SKIP_DPAS=1`); `check_kernel_coverage.py` 244/244 declared
kernels covered (only the pre-existing stale `qsa_pool_store_launch` map row
still fails); `check_arch_boundaries.py` OK.
## 15. Round-9 state / allocation / CPU audit (2026-12-19)

**The round-8 graph path is active, not a fallback (docs corrected).**
`q4_info_on` is resolved from the profile in `q4_alloc` without a `cap` gate;
under graph capture `q4_forward` records the device `step_info` mirror copy for
that phase's device, so `conv_fuse_geom` (which checks `q4_info_on`) is true
while recording as well.  `PF_Q4_GDN_PRE=1`/`PF_Q4_GDN_CONV_FUSE=1` therefore
record the fused GDN QKV+conv GEMV into the decode graph; `test_q4_graph`
reports `max|diff|=0` against the direct path.  The comments in §13/§14 saying
graph capture has no device mirror / is a conv-fusion fallback were stale and
are corrected above.  `q4_decode_graph_usable` now also falls back for
diagnostics that read host state inside the layer loop (`PF_Q4_FFCMP`,
`PF_QSA_ATTN_DUMP`, `PF_Q4_PHASE`) and uses the cached per-device PLE flag.

**Memory fixes (35B, 2x A770 default full-residency bank):**

* **Host down-int8 store.**  `q4_build_down_i8` still exempted Q5_K-bank layers
  via `decode_only_bank`; round-8 banks Q5_K for prefill and decode, so all 40
  default layers run on the card.  The exemption built 8 layers (**2.2 GiB**
  host RAM, **2.1 s** startup) never read outside the CPU-miss/FFCMP/all
  oracles (which still force `eager`).  Default is now 0 layer(s), 0.0 GiB,
  0.0 s.
* **Full-residency pinned expert source.**  A full layer holds all 256 experts
  on the card after the init fill and has no runtime LRU upload, so the pinned
  host copy (18.8 GiB for the 40 layers) is released after the init/SM_LOAD/
  calibration work drains (`PF_Q4_PIN_KEEP=1` restores it; `PF_Q4_CPU_MISS`/
  `PF_Q4_FFCMP` imply keeping it).  `q4_prefault` skips expert mmap pages for
  a bank-full layer even after its pin pointer is cleared (`skipped 19.0 GiB
  already pinned/device` unchanged) and a `PF_Q4_PIN_FREE=0` A/B is not
  needed: the switch is `PF_Q4_PIN_KEEP=1`.
* **Upload staging ring.**  The 32 x 0.82 MB pinned ring per card (~52 MiB
  total) is only needed for runtime LRU/staged-u4 uploads.  When every bank
  layer is full-resident (40/40 on the 35B) and none is `u4_slots`,
  `q4_upload_init` is skipped with a log line; partial banks keep it.
* **Steady scratch.**  `b.gdn_bg` is sized `2*dt_rank` (was `2*R*dt_rank`;
  decode writes one head vector, precompute is decode-only).  `b.xn` is sized
  for its own max role (HC norm/QKV/qbuf) rather than the larger prefill
  attention-partials role of `b.gate`.  Device router buffers
  (`router_logits/ids/wts`) are allocated lazily in the non-bank GPU fallback;
  the full-residency bank routes into `A.*` and never reads them.  Together
  1.5625 MiB/card saved (q4_own dev0 12390->12388 MB, dev1 12003->12002 MB).
  `q4_moe_acc_` host fallback buffer (64 MiB) is allocated only on the
  non-bank CPU path; the other host fallback buffers stay allocated for the
  mixed CPU/GPU fallbacks.
* **Engine destruction leak (fixed).**  `q4_destroy` freed none of `q4b_`
  (~119 MiB device + ~66 MiB pinned host per card, plus host `host_segs`),
  the bank's device planes (~9.9 GiB), the upload staging ring (~52 MiB), the
  PLE host state (~118 MiB), the host fallback scratch (~66 MiB more), or the
  QSA selector scratch omitted from the QSA loop (`r_scores`/`r_pools`,
  `thist/tpref/trem/tcnt`, aux `dsel_stage[0/1]`, ~14 MiB at ctx 4640).
  `q4_destroy` now drains prefill/copy queues, clears recorded graphs and frees
  all of it (with the generic `act_set` aliases nulled before `b.xn`/`b.gate`
  are freed).  In-process engine construct/destroy tests no longer leak, and
  the prefix-cache disk flush still sees the PLE presence flag
  (`q4_ple_present_`) after the PLE buffers are gone.

**Host CPU / redundant-path cleanups:**

* **Per-device profile resolution.**  `q4_gs_on`, `q4_info_on`,
  `q4_gdnpre_on`, `q4_hcq_on`, `q4_info_on`, `q4_nsp_min/pf/dec_ns`,
  `q4_mixer_fast`, `q4_shfast`, `q4_gdn_fuse`, `q4_nsp_depth`, `q4_ple_dev`,
  `q4_down_tail` and `dense_dnnl_dec` are resolved once in `q4_alloc` instead
  of re-reading env/profile mutexes per layer/forward.  The remaining per-layer
  diagnostic env reads (`PF_Q4_NOPLE`, `PF_Q4_HOSTROUTER`, `PF_Q4_NO_SHGPU`,
  `PF_Q4_FFCMP`, `PF_Q4_DOWN_NATIVE`, `PF_Q4_HOT_TIME`, `PF_Q4_SHOVER`,
  `PF_Q4_ATTN_DEC_NS`, `PF_I8_NOGEMV`) are function-local static reads.
* **Env cache (`cached_env`).**  The table was 32 entries while qwen4exp alone
  queries more names, so later names fell through to `getenv` on every call
  under a mutex, and a cached `val` conflated an explicit 0 with unset.  It is
  now 256 entries, stores `found` separately, scans lock-free (atomic publish
  of append-only slots) and takes the mutex only on first sighting.  The
  `PF_TEST_ENV_RELOAD` bypass is unchanged.
* **Zero per-token vector allocations.**  The default full-residency decode
  used to allocate/free about 79 heap vectors per token: 5 top-level flag
  vectors, 3 PLE index vectors, `q4_ple_gather`'s idx vector, 2 QSA pos/slot
  vectors x 10 attention layers, QSA `ik` x 10, and `dpend.reserve` x 40
  bank layers (even though `layer_full` never uses it).  They now live in
  per-engine state (`q4x_.*`, `qsa_state::pos_scratch_/slot_scratch_/
  iq_scratch_/ik_scratch_`, `q4x_.q4_ple_idx_`), and `dpend` is inside the
  non-full LRU block; repeated PLE/QSA scratch resizes reuse capacity.
* **Residual handoff waits.**  `q4_handoff_res` kept `qf.wait()` (redundant
  before an in-order D2H copy waited by `.wait()`) and waited for the H2D copy
  on the destination queue even though every queue is in-order and the next
  consumer is enqueued on that same queue; the D2H wait remains (host-to-host
  visibility), the two redundant waits are gone.  Graph phase spans measure
  ~9.1/9.0 ms, total graph step 19.7-20.1 ms at tg8.
* **Generic boundary cleanup.**  `alloc_act_set`'s local `q4_share` variable
  in `src/engine/engine.cpp` (generic file) was renamed
  `shared_attn_scratch`; `check_arch_boundaries.py` is clean again.
* **Residual host CPU.**  `PF_Q4_STEP_TIME` direct submit remains ~18.7-19.1 ms
  for ~635 kernel launches (flush+drain ~1.5 ms).  The removed allocations/
  env locks are below that launch-submission floor; wall/stream changes are
  neutral (`d9dad41601e82183` at depth 512, `0d2b24dad5e83d3f` at 1024
  unchanged).

**Kept intentionally:** `PF_Q4_FUSE_HCD` remains an off-by-default A/B (its
`res_alt` is only 32 KiB/card; the fused combine+down register form measured
~+0.2 ms/token and is documented); full host fallback scratch stays allocated
for the mixed/CPU fallback paths (only the single-consumer `q4_moe_acc_` is
lazy); QSA decode selector device buffers stay preallocated before the bank
because allocating after bank sizing OOMs at long context; the host PLE
projection path in `q4_dec_prologue` is only taken when the device projection
is absent (`ple_xact_dev` false, non-AVX512/ABL) — AVX-512 default records
the device XACT projection in the graph and skips the host hgemv2, so there is
no duplicate projection.

Tests/gates: `test_dev_profile`, `test_q4_graph` (35B, layer map, depth 128,
`max|diff|=0`, `top1=8/8`, also with `PF_Q4_PIN_KEEP=1`), `check_arch_boundaries.py`
(clean), `check_kernel_coverage.py` (243/243 unit-tested; only the pre-existing
stale `qsa_pool_store_launch` row fails).
## 15. Round-9 decode optimization (2026-12-19)

Two bit-exact changes in the qwen4exp decode kernels (no lossy change, no
arithmetic reassociation; stream hashes unchanged on the 35B at depth 512/1024
and with the decode graph on).

**Single-token GDN recurrence template (`decode.gdn_single`, `PF_GDN_SINGLE`,
default 1 on all three profiles).**  The shared-qk GDN recurrence
(`gdn_f4_shared_kernel`) took a runtime `n_real` and ran the per-token body in
a `for (int t = 0; t < n_real; t++)` loop whose trip count the device compiler
could not see.  On the 35B decode (`n_real == 1`, `tpb == 1`, `n_rows == 1`,
`head_dim == 128`, `C == 1`, `WPW == 8`, 32 value heads, 16 key heads) the
runtime-trip kernel measured 36-41 us/call in a warmed AOT microbench and
39.4 us/call in the library probe, while the same body with a compile-time
single-token trip count measured 19.5-23.6 us/call (the loop back-edge keeps
the state and pointer live ranges larger and prevents the straight-line
schedule).  `gdn_launch` now dispatches `gdn_f4_shared_kernel<C, 8, PRECOMP,
SINGLE>` when `n_rows == 1 && row0 == 0 && nreal_arg == 1 && tpb_arg == 1`;
inside `SINGLE`, `r` is 0, `wid = gid`, `tpb = 1`, `n_real = 1`, and the
unrolled body keeps the exact dot4 / sg_sum / fma4 order (bit-identical; the
generic path for prefill, MTP verify, multi-row batches and other geometry is
unchanged).  `head_dim` is now a `constexpr 128` inside the shared kernel (the
launcher already only dispatches it for `head_dim == 128`), which turns the
`col_groups` division into a shift and shrinks the runtime address code.
Fresh warmed library probe: GDN recurrence 39.4 -> 23.6 us/layer, full GDN
3-kernel sequence 172.6 -> 151.9 us/layer.  Unit test `test_gdn_single` in
`test_kernel_units` checks the single-token output and updated state against a
scalar reference and checks the `PF_GDN_SINGLE=0/1` arms bit-for-bit
(`max|diff| = 0`).  Full decode A/B (depth 512, tg32, reps 5, direct):
default 20.2 best / 20.3 mean ms/tok vs `PF_GDN_SINGLE=0` 21.4 / 21.5
(hash `d9dad41601e82183` both); depth 1024: 20.5 / 20.7 vs 21.6 / 21.8
(hash `0d2b24dad5e83d3f` both).

**Coalesced SLM weight-scale staging in the prequantized HC down kernel
(`decode.hcdn_meta`, `PF_Q4_HCDN_META`, default 1 on all three profiles).**
`hc_down_quant_impl` read the g-major f16 weight-scale plane
`wsc[g * N + row]` directly.  With N=256 and one row per final-reduction warp
the 32 lanes walk `g = lane + 32j`, i.e. one cache line per lane; the warm
microbench measured 15.62 us/call direct vs 13.11 us/call when each work-group
stages its 8 x 256 f16 scales into SLM coalesced before the existing barrier
(4 KB extra SLM, no extra barrier; the exchange array is 8 KB).  The staged
kernel keeps the exact group sum `(q0+q1)+(q2+q3)`, the same per-lane float
accumulation order and the same `reduce_over_group`; `test_q4_hc_prequant`
now also runs the `PF_Q4_HCDN_META=0` arm and checks the output is
bit-identical (`max|diff| = 0`).  Full decode A/B (depth 512 tg32 reps 5):
20.2 / 20.3 default vs `PF_Q4_HCDN_META=0` 20.3 / 20.4; depth 1024:
20.5 / 20.7 vs 20.6 / 20.8; hashes unchanged.  The win is ~0.1-0.2 ms/token
(80 calls/token; the 2.5 us kernel delta is partly hidden behind submit).

**Final matrix** (2x Arc A770, AOT Release, `-DDNNL_ROOT=/opt/intel/oneapi/dnnl/2026.1`,
layer map `0-19:gpu.0,20-39:gpu.1`, `PF_PREFIX_CACHE=0 PF_HEAD_U4=0
PF_MOE_DOWN_I8=0`, `bench_tg` one process per cell under `flock
/tmp/kilo_gpu.lock`, best/mean of reps 5, box under shared load ~14-19):

| cell | direct graph=0 | graph=1 | hash |
|---|---:|---:|---|
| depth 512 default | 20.2 / 20.3 ms/tok | 20.0 / 20.2 | `d9dad41601e82183` |
| depth 512 `PF_GDN_SINGLE=0` | 21.4 / 21.5 | - | `d9dad41601e82183` |
| depth 512 `PF_Q4_HCDN_META=0` | 20.3 / 20.4 | - | `d9dad41601e82183` |
| depth 1024 default | 20.5 / 20.7 ms/tok | 20.1 / 20.4 | `0d2b24dad5e83d3f` |
| depth 1024 `PF_GDN_SINGLE=0` | 21.6 / 21.8 | - | `0d2b24dad5e83d3f` |
| depth 1024 `PF_Q4_HCDN_META=0` | 20.6 / 20.8 | - | `0d2b24dad5e83d3f` |

Warm per-kernel attribution (`probe_r9` AOT probe, 300 reps after a 0.3 s GPU
warm-up; small kernels are `submit`-bound in the library-linked probe, the HC
down/up numbers below are the self-contained loaded microbench; one launch's
async wall includes its submission gap):

| kernel (35B decode geometry) | us/call | calls/token | ms/token |
|---|---:|---:|---:|
| GDN qkv + conv/window + beta/alpha GEMV | 88.55 | 30 | 2.66 |
| GDN recurrence (single-token template) | 23.62 | 30 | 0.71 |
| GDN gated_norm + quant + ssm_out GEMV | 34.01 | 30 | 1.02 |
| attention qkv GEMV group | 68.55 | 10 | 0.69 |
| qk_norm_rope (f16 pool) | 18.50 | 10 | 0.19 |
| attention core + combine (d512, nsp 48) | 60.15 | 10 | 0.60 |
| attention wo GEMV | 31.04 | 10 | 0.31 |
| HC down prequant (warm micro 13.11) | 13.11 | 80 | 1.05 |
| HC up+mix+inject (library probe 17.85 is submit-bound) | ~13-18 | 80 | 1.07-1.43 |
| HC combine+norm+quant (library probe 16.88 submit-bound) | ~5-17 | 80 | 0.4-1.35 |

The GDN/attention numbers sum to ~6.2 ms/token; the routed+shared experts,
LM head, PLE and embed are the remainder of the ~20.2 ms direct cell.

**Explored and rejected in this scope (A770; full decode where noted).**

* **HC up+mix+inject XOR reduction**: replacing the four 32-lane masked
  `reduce_over_group` calls with a 3-step xor inside each 8-lane stream group
  ran at the same speed (12.27 vs 12.28 us/call) and was NOT bit-exact
  (4370/8192 gate and 258/2048 mixed values differed: the old mask-and-reduce
  tree is not the within-group xor4/2/1 tree).  Rejected.
* **HC up channel-weight prefetch before the staging barrier**: bit-exact,
  warm micro 12.16 -> 11.39-11.46 us/call (5.5%), but full decode A/B was
  neutral (20.2 / 20.3 with it off as well; 80 calls/token = 0.05 ms upper
  bound below the noise).  Not shipped.
* **HC down RB=4/W=8 (64 WGs, 4 warps/row) with or without scale staging**:
  bit-exact and slightly slower (15.30 vs 15.62 us direct, 13.38 vs 13.11 us
  staged).  Rejected; RB=8/W=4 with `meta` staging is kept.
* **Prefetching the first weight group before the quantizer barrier in the
  grouped-int8 GEMVs** (`fast_impl`, GDN conv GEMV, GDN norm+ssm_out): the
  isolated generic GEMV microbench liked it (K2048 N12352 direct 82.1 vs
  prefetch 80.0 us; prequantized input + prefetch 77.9 us), but full decode at
  depth 512 (reps 3) regressed 20.3 -> 21.6 ms/tok with it on (the early loads
  raise register pressure and compete for DRAM while the quantizer runs), and
  no stream hash moved.  Reverted, not shipped.  Pre-quantizing the activation
  in a separate launch was not pursued further: the isolated gain was ~4% per
  GEMV against 80 extra launches and global `xq` re-reads.
* **Compile-time `ng` in the grouped-int8 GEMV** (`NG=64` for K=2048): no
  change (83.51 vs 83.53 us); the K=2048 lane loop is only two iterations and
  the kernel is bandwidth-bound.
* **GDN recurrence geometry sweeps** (warmed micro, 15-16 us floor for the
  simple copy): shared SLM WPW8 16.19, WPW16 16.16, WPW4 16.42, no-SLM WPW8
  16.83, no-SLM WPW16 16.92 us; scalar `PF_GDN_VEC=0` full decode 33.4 ms/tok;
  `PF_GDN_WG=16` 22.4 and `PF_GDN_WG=4` 26.6 ms/tok at depth 512.  Kept the
  shared SLM WPW8 shape.
* **Attention depth/nsp**: warm probe d512 nsp48 core+combine 59.57 us vs
  nsp64 60.54 vs nsp80 61.16; d1024 nsp64 82.04 vs nsp80 73.91 us (SLM staging
  fits nsp<=80; at nsp>=96 the staged buffer exceeds half the SLM budget and
  combine jumps to 57 us).  Changing `dec_nsp_depth_div` from 64 to ~48 would
  pick nsp80 at 1024 but also changes every other depth and the pinned profile
  table; left unchanged for a ~0.06 ms/token upper bound.
* **`qk_norm_rope` compile-time head_dim**: warmed micro with the 35B f16 path
  12.05 us/call runtime head_dim vs 8.91 us/call constexpr 256 (one 640-thread
  WG 26.62 us, much worse), a ~3.1 us/layer / ~0.03 ms/token ceiling.  Not
  shipped: doubling the dtype/layout instantiations of the full kernel is not
  worth 0.03 ms.

## 16. Round-10 HC dense inject preconversion (2026-12-19)

The 35B's HC inject tensor is a raw Q8_0 `[4 x 8192]` matrix (the merged
`hc_*_down_inject` tensor type), while the down/up HC weights are oneDNN int8
grouped stores.  In the round-8 fused decode tail
(`q4_hc_up_mix_inject_launch`, 80 calls/token) the mix work-groups took
~12.6 us/call and the two Q8_0 inject work-groups (one per two rows, 8 warps
per row) took ~31.8 us on their own: every lane looped 32 sequential blocks
with a per-block f16 scale decode, a byte weight load and a float activation
load, the latency tail dominating the launch.  The F32 work-group inject path
was already ~9.4 us but uses a different float4 accumulation tree and is not
bit-identical to the Q8_0 inject it would replace.

**Preconverted exact-order F32 inject store (`decode.hc_inj_f32`, default 1
on all three device profiles; env `PF_Q4_HC_INJ_F32=0` A/B).**  At
`q4_alloc` setup (once per engine, before graph capture), each Q8_0 HC inject
weight is expanded on the host to a device `float[hc][hc_dim]` row-major
buffer:

    hf[row*K + b*32 + i] = fl(cl(ggml_half_to_float(d)) * (float)qs[i])

This is exactly the `d * (float)qs` float product the Q8_0 kernel formed
before multiplying by the activation, so precomputing it changes no
rounding.  The new `INJ_KIND=3` branch in `hc_up_mix_inject_impl` keeps the
raw Q8_0 path's geometry and reduction tree bit for bit: two rows per
512-thread work-group (256 threads = 8 warps per row), lane `l` accumulates
blocks `b = warph, warph+8, ...` in that order, the 8-block preload only
overlaps the global loads (the add sequence stays left-to-right), the warp
reduction is the same `shift_group_left` 16..1 tree, and the eight warp
results fold sequentially in warp order.  The F32 buffer costs 128 KiB per
sublayer (40 sublayers/card on the 2xA770 split = 5 MiB/card, 10 MiB total)
and is freed in `q4_destroy`; geometry gating is `hc == 4`, low-rank `256`,
`K == hc_dim`, `K % 32 == 0`, inject type Q8_0, GPU partition only.  Other
geometry (the 104 GiB model's low-rank 320), the F32-inject path, prefill,
CPU, and `PF_Q4_HC_INJ_F32=0` or `PF_Q4_FUSE_HCM=0` keep their previous
paths.  The non-fused `q4_hc_inject_mix_launch` is untouched.

Warm AOT library probe (300 reps, one process, same-kernel cache state; the
probe includes a ~4-5 us submit floor that is also present in the graph):
`q4_hc_up_mix_inject_launch` raw Q8_0 **27.97 us/call** -> preconverted F32
**16.10 us/call** (mix-only 12.70, F32 standard-order 13.88, Q8_0
inject-only 31.83, F32 inject-only 9.41); the 80 calls/token therefore cut
~0.9-1.0 ms of decode wall.  Bit-exact: `test_kernel_units` `q4_hc_fuse_hcm preconv
gate/inject/mix` compare against the old two-launch reference with
`max|diff| = 0` (all 1024/4/256 outputs), and `test_q4_graph` (35B, layer map,
depth 128) reports `max|diff|=0 mismatches=0 top1=8/8`.  Full decode A/B and
the final table are in `docs/PERFORMANCE.md`; stream hashes are unchanged.

**Explored and rejected in the HC/dense scope (A770 warm probes unless
noted):**

* **Standard-order F32 inject via a float4 kernel** (13.88 us/call full) is
  ~2.2 us/call faster than the exact-order preconverted path but its
  accumulation grouping (float4 per thread with 4 partial accumulators) is
  not bit-identical to the Q8_0 reference; kept only for the existing F32
  inject type, not used to replace Q8_0.
* **Exact-order preconverted F32 inject unroll/prefetch sweep**: 8-block
  preload (U8) was the best; U16/U32 spill registers (AOT reporting ~318
  spilled registers for U32); software-pipelined double buffering did not
  beat U8.
* **HC up+mix+inject WG=1024 / 32 channels per work-group** (64 mix WGs +
  one 4-row inject WG, same 66560 threads, half the redundant `lo`
  quantizer copies): self-contained probe full 19.16 vs 18.55 us and
  mix-only 16.92 vs 16.46 us vs the current WG=512/C=16 form; rejected.
* **HC down geometry sweep** (all bit-exact to RB8/W4/META): RB16/W2, RB32/W1,
  RB4/W8, RB4/W4, RB8/W2, RB16/W1, RB2/W4, RB1/W8 and META=0 were all equal
  or slower in the warmed interleaved probe (RB8/W4/META1 14.1-14.4 us vs
  15.0+ for the alternatives; the first variant in a fresh process pays the
  GPU clock ramp); the current 32-WG x 1024-thread form with scale staging
  stays.
* **HC down vectorized `int4` activation loads** and **manual two-group
  prefetch/unroll (`UNR2`)**: bit-exact but 14.7 / 15.0 us vs 14.1-14.4 us
  current; the compiler's existing schedule is better; rejected.
* **HC combine+norm+quant register caching** (keep the normalized values
  across the RMS barrier instead of re-reading the residual): timing neutral
  (10.65 vs 10.75 us) and NOT bit-exact (`xn` differed by 1 ulp on 1746/8192
  elements in the probe from AOT reassociation/contraction of the first-pass
  `ss += x*x`); rejected.
* **Fusing combine+down (`PF_Q4_FUSE_HCD`)** remains off: the old 16-WG
  register form duplicates combine+norm 16 times (measured +0.2 ms/token at
  depth 512), and a 32-WG form would duplicate it 32 times while the
  down geometry sweep shows RB8/W4/32-WG is needed for the down kernel;
  no warp-group-safe cross-WG barrier exists to share the quantized
  activation.  Keeping the two launches is cheaper.
* **Head HC tail / embed+repeat fusions**: the head HC tail is ~4-5 short
  launches once per token (~0.04 ms total, the 1.55 ms head phase is the
  LM-head weight read), and embed+repeat is two tiny launches; a fused
  embed-write-to-4-streams or head up+mix via the existing iN=0 mixed
  launcher would save at most ~0.01 ms/token and adds new kernel surface;
  left for a measured need.
## 16. Round-10 GDN/attention decode specialization (2026-12-19)

Four bit-exact decode changes on the 35B GDN and attention paths (no lossy
change, no arithmetic reassociation, stream hashes unchanged at depth 512/1024
with and without the decode graph).  All are profile defaults on the A770 and
inherited on the other two profiles (`PF_* = 0` restores the old form):

* `decode.gdn_norm_spec` (`PF_GDN_NORM_SPEC`): the shared-qk GDN recurrence
  `gdn_f4_shared_kernel` now dispatches `NORMPRE_MODE` 0/1/2 from the launcher
  (`qk_norm_pre` is host-known; 2 is the old runtime branch kept for the A/B).
  With `qk_norm_pre` a runtime bool the norm temporaries stay live across the
  branch join and the 4096-warp kernel pays ~4.6 us/layer; the compile-time
  form is bit-identical (`test_kernel_units_native` checks the `PF_GDN_NORM_SPEC`
  arms `max|diff| = 0`, plus the existing scalar/conv reference).  Warmed
  library probe: GDN recurrence 23.4 -> 18.0 us/layer.
* `decode.gdn_conv_beta_early` (`PF_Q4_GDN_BETA_EARLY`):
  `q4_gdn_conv_gemv_impl<RB, EARLY>` folds the beta/alpha coefficient heads
  onto warp 0 of the first `n_heads` main work-groups instead of a 385th
  tail work-group whose 64 serial rows cost ~3 us.  The grid becomes exactly
  `qkv_wgs + gate_wgs` (3 full waves on 35B); guard `n_heads <= nwg` and
  `s3.n_rows == s2.n_rows`.  Bit-identical outputs/pre_bt/pre_g/conv_state
  (`max|diff| = 0` in both the unit A/B and the two-launch reference test);
  probe 82.3/82.6 -> 79.2 us/layer.
* `decode.gn_gemv_spec` (`PF_Q4_GN_SPEC`): the 35B gated-norm+quant+ssm_out
  shape (`n_heads=32`, `head_dim=128`, `K=4096`) dispatches a compile-time
  geometry kernel (`gdn_norm_quant_gemv_spec_impl<32,128>`).  The weight group
  bound stays a runtime `ng`: making it `constexpr` changed the compiler's
  FMA contraction and produced a 1-ULP mismatch on the unit-test data
  (`8.7e-7` max), while the runtime loop is bit-identical and keeps the phase
  loop unrolled (probe 32.61 -> 31.81 us/layer; `h32 d128` unit case added).
* `decode.gemv_persist` (`PF_Q4_GEMV_PERSIST`): when the fast grouped-int8
  GEMV's row tiles exceed the resident work-group slots (`full_wgs > slots`,
  `total_rows <= 16384`; attention qkv 9216 rows = 288 tiles vs 128 slots),
  dispatch a persistent grid that quantizes the activation once per resident
  work-group and walks tiles with stride `slots`.  `HAS_UP` is a template
  parameter: a runtime `up` branch in the 3-segment persistent kernel measured
  76.8 vs 63.4 us/layer (register pressure), while the compiled-out arm is
  bit-identical (`test_kernel_units_native` runs 4128-row up/post-silu arms
  against both the original grid and the generic kernel, `max|diff| = 0`).
  Probe: qkv+gate 76.5 -> 73.5-74.1 us, attention qkv 65.95 -> 63.4-63.9 us.

Final A/B (2x A770, AOT Release, layer map `0-19:gpu.0,20-39:gpu.1`, env
`PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0`, reps 5 at 512 / 3 at 1024,
box under shared load ~17):

| cell | default best / mean | all flags 0 best / mean | hash |
|---|---:|---:|---|
| depth 512 direct | 19.9 / 20.0 ms/tok | 20.2 / 20.4 | `d9dad41601e82183` |
| depth 1024 direct | 20.2 / 20.4 ms/tok | 20.6 / 20.7 | `0d2b24dad5e83d3f` |
| depth 512 graph | 19.6 / 19.8 ms/tok | 20.0 / 20.3 | `d9dad41601e82183` |
| depth 1024 graph | 19.7 / 20.2 ms/tok | 20.2 / 20.6 | `0d2b24dad5e83d3f` |

Fresh warm attribution (35B decode geometry): GDN conv/qkv+beta/alpha 79.25,
recurrence 18.0, gated_norm+quant+ssm_out 31.8 -> 129.1 us/layer x 30 =
3.87 ms; attention qkv 63.9, qk_norm_rope ~18.5, core+combine 60.2, wo 31.0 =
173.6 us/layer x 10 = 1.74 ms.  GDN+attention scope ~5.61 ms/token (round-9
~6.2).

**Explored and rejected (warmed probe; all bit-exact unless noted):**
* Warp-split grouped-int8 GEMV (`RB16 W2`, `RB8 W2/W4`): slower (wo 35.2 vs
  29.7; attn qkv 72.0 vs 67.9; qkv+gate 80.5 vs 76.5) - the barrier + SLM
  exchange and the single accumulating warp outweigh the occupancy gain.
* Coalesced half-group load + pair-xor GEMV (4 warps/row, contiguous 16 B
  loads): bit-identical but slower (wo 41-44 us vs 30; attn 67 vs 64) because
  exchange/barrier/phase-1 dominate; hybrid attention tail (main 8192 +
  tail 1024 coalesced) was neutral 67.5 vs 68.1 (main path 67.0).
* Compile-time `NG` / preload in the fast GEMV (`NG64/128`): weight-loop
  constant is neutral (wo 29.49 vs 29.69) and preloading all groups regressed
  sharply (wo 34.9, attn 72.7); phase-only unroll was neutral (qkv+gate 77.1
  vs 76.4).
* SLM weight-scale staging with padded stride `RB+1`: bit-identical but slower
  (attn qkv 71.4 vs 68.0, qkv+gate 78.4 vs 76.5, wo 31.0 vs 29.7).
* GDN conv epilogue instruction/memory rewrite (hoisted state loads, float4
  conv_w): identical 79.29 vs 79.32 us; coalesced warp-0 epilogue via SLM
  (32 channels at once) was bit-identical but slower 81.74 vs 79.39.
* GDN recurrence norm broadcast via SLM (warp 0 computes q/k norms, other
  warps read): bit-identical 18.50 vs 18.81 (SNAP=1), 17.63 vs 18.28 (no
  snapshot), only ~0.3-0.6 us/layer; not shipped.
* State-copy floor with the same 4096-warp grid: 12.94 us/layer (4 MB
  read+write, 324 GB/s), with recurrence overhead 5.1 us (norm pre + 3
  sg_sum reductions + 2 dot/fma chains).
* Persistent-grid GDN conv GEMV: not shipped - the 2 extra beta/alpha rows
  riding on persistent work-groups create a ~3 us tail that cancels the
  ~2-3 us phase-1 savings (the non-persistent early-beta grid already avoids
  the extra WG).
## 16. Round-10 decode LM head split across GPUs + shared-router rows/warp (2026-12-20)

Setup identical to Round-9: 2x Arc A770 16 GB, AOT Release
(`-DSYCL_INFER_AOT=ON -DSYCL_INFER_AOT_DEVICE=acm-g10
-DDNNL_ROOT=/opt/intel/oneapi/dnnl/2026.1`), model
`Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`, layer map
`0-19:gpu.0,20-39:gpu.1`, env
`PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0` (graph off unless noted),
harness `dev/bench_tg.cpp` linked against `build-aot/libsycl_infer_core.a`,
one process per cell under `flock /tmp/kilo_gpu.lock`, reps 2, idle box
(load <1 at the measured cells).  Both shipped changes are bit-exact and all
stream hashes are unchanged.

| cell | direct graph=0 best / mean ms/tok | graph=1 best / mean | hash |
|---|---:|---:|---|
| depth 512 default (split on) | 19.6 / 19.8 | 19.3 / 19.6 | `d9dad41601e82183` |
| depth 512 `PF_Q4_HEAD_SPLIT=0` | 20.3 / 20.5 | 20.0 / 20.3 | `d9dad41601e82183` |
| depth 1024 default (split on) | 19.8 / 20.0 | 19.4 / 20.0 | `0d2b24dad5e83d3f` |
| depth 1024 `PF_Q4_HEAD_SPLIT=0` | 20.7 / 20.8 | 20.2 / 20.8 | `0d2b24dad5e83d3f` |

The LM head was the largest single weight stream in decode: Q8_0 248320 x
2048 converted to the oneDNN int8 store is ~540 MB (508 MB values + 32 MB
g-major f16 scales), ~1.4-1.5 ms on one A770 (`PF_Q4_HEAD_TIME`).  Round-10
splits its rows across the two cards when there is a second GPU partition:

* **New model-profile policy `policy.head_split`** (default false; true in
  `src/model/arch/qwen4exp/profile.cpp`, pinned in `test_model_profile`; env
  override `PF_Q4_HEAD_SPLIT=0/1`).  The setup in `engine::q4_head_split_setup`
  (called at the end of `q4_alloc` after the expert banks) requires:
  multi-device with devices 0 and 1 both GPU, an untied head, the int8 head
  active (it returns early if device 0 has a native u4/k5/cb4 head store, so
  the default `PF_HEAD_U4=1` path is untouched), and the int8 store's planes
  resolvable.  Device 0 reuses rows `[0, N/2)` of its existing full store;
  device 1 registers a half store of the upper rows through
  `dnnl_gemm::add_weight_blocks` from the GGUF rows (`124160` rows = 258 MiB
  extra on dev 1, logged as `[q4] decode LM head split across 2 GPUs: ...`).
* **`i8_grp_seg::wsc_stride`** (new trailing field, default 0 = `n_rows`):
  the fast grouped-int8 GEMV reads `wsc[g * wsc_stride + n]`, so device 0's
  lower slice keeps the full store's g-major scale stride while `n_rows` is
  `N/2`.  Device 0's per-row arithmetic is identical to the full GEMV; the
  unit test `i8_grp_quant_gemv_fast_slice` in `test_kernel_units_native`
  asserts the sliced output is bit-identical to the first half of the full
  GEMV; all `i8_grp_seg` arrays in `dnnl_gemm.cpp` are now zero-initialized.
* **Two independent M=1 GEMVs, no cross-GPU logits traffic.**  After the final
  HC mixer on device 0 the 8 KiB input vector is copied once through a pinned
  host staging buffer to device 1 (the blocking D2H also waits for the mixer).
  Each device runs `i8_grp_quant_gemv_fast_launch` over its half (`half` and
  `N - half` rows, same 2048-wide activation quantizer, same 32-lane row
  reduction).  Pure-greedy decode (`dec_argmax_dev_`) writes device-local
  logits per card, runs `mtp_argmax_launch` over each half and combines the
  two `(idx, val)` pairs on the host with the same strict-`>`/lowest-index tie
  rule as the single full scan; paths that fetch logits (sampling, logprobs,
  tests, `dev/bench_tg`) have each card write its half directly into the
  host-USM `d_logits` row, so there is no post-sync gather.
* **Graph phase.**  The recorded head phase keeps the final HC mixer only;
  `q4_replay_decode_graphs` (and the direct path after the mixer) submits the
  split head, `sync_all()`, then `q4_head_split_finish()` (argmax combine or,
  for greedy=false, nothing because the halves were written in place).
  `test_q4_graph` with `PF_HEAD_U4=0` passes `max|diff|=0, mismatches=0,
  top1=8/8`, which exercises the graph/direct logits equality through the
  split; with the default u4 head it also passes (head split disabled).
* **Reported cost after the split**: a temporary no-head forward ablation
  (`PF_Q4_ABL_NOHEAD`, removed before commit) measured the split head at
  ~0.75-0.8 ms/token remaining; full head before the split was ~1.4-1.5 ms.
  The measured A/B gain is 0.7 ms at depth 512 and 0.8-0.9 ms at depth 1024,
  direct and graph, hashes unchanged.

**Shared router gate+up rows-per-warp 2** (`moe_router_softmax_topk_decode`,
the `PF_Q4_SHROUTER` extra work-groups): one work-group now handles two rows
per warp (`sh_rpw = 2`), halving the number of work-groups (64 instead of 128
at the 35B shape) and the activation re-quantization each work-group repeats.
Bits are identical (the per-row quantizer, dp4a order and 32-lane reduction
are unchanged; `router_shared` in `test_moe_kernels` passes bit-identically).
A standalone probe of the exact shared gate+up geometry measured 22.6 ->
15.8 us/layer; full decode is neutral within +-0.1 ms because the shared work
is hidden under the single-work-group softmax/top-k/CSR work-group (the
`PF_Q4_SHROUTER=0` A/B delta stays ~0.3 ms).  Kept as the smaller kernel work
with no end-to-end cost.

**Fresh attribution in this scope (clean graph cells, depth 512):** head
split remaining ~0.75-0.8 ms (no-head ablation); router logits kernel
~0.6-0.8 ms (`PF_MOE_RT_SKIPLOG` ablation, bit-identical logits unaffected by
the rejected prefetch forms); routed experts gate/up+down+reduce ~2.4-2.6 ms
(`PF_Q4_ABL_NOEXP`: 19.7 -> 17.1 mean); PLE ~0.3-0.4 ms (`PF_Q4_NOPLE`:
19.7 -> 19.4); shared gate+up hidden in the router (`PF_Q4_SHROUTER=0`:
+0.3 ms); shared down ~8.3 us/layer standalone (~0.33 ms sequential; probe).
Dense GDN/attention/HC remain the Round-9 owners' numbers.

**Explored and rejected in this scope (all bit-exact unless noted):**

* **Split the decode router softmax/top-k/CSR into three kernels** (probs,
  warp-parallel rank+shared gate/up, CSR finalize): unit tests passed
  bit-exact (`router decode FAST2`), but graph A/B was 19.3/19.7 -> 19.6/19.9
  (+0.2-0.3 ms).  The single-WG softmax kernel's ~33 us/layer is mostly its
  one-work-group execution, while the added small-kernel dispatches and the
  single-WG probs/finalize launches cost more than the parallel rank saves.
* **Iterative tie-aware top-k max (8 passes) inside the decode kernel**:
  bit-exact (`FAST2` OK), graph A/B 19.3/19.6 -> 19.7/20.0-20.1 (+0.4 ms);
  the 16 work-group barriers on one work-group cost ~10 us/layer.  Reverted.
* **512-thread decode router work-group** (shared gate+up probe 26.3 ->
  12.7 us and standalone WG512 faster): full graph 19.4/19.7 -> 19.5/19.9
  (+0.2 ms) because the softmax work-group with 16 warps/barriers slows down;
  reverted to WG256.
* **Router logits prefetch arrays / float4+SLM transpose / 2-4 loader warps**:
  bit-exact probe improvements (v0 16.7, prefetch 15.2, vec4-slm 12.3,
  loader2 11.5, loader4 11.2 us for 2 MB) but full decode A/B neutral
  (19.4/19.7 both pref on and off; `PF_MOE_RT_SKIPLOG` leaves ~0.6-0.8 ms) —
  the 40-layer cold weight stream does not benefit; reverted to the simple
  kernel.
* **IQ4_XS cb4 SLM codebook LUT (256-entry uint16 f16-table of kQ4Cb)**:
  bit-exact probe fused gate/up 61.4 -> 57.6 us best (6%, ~0.04 ms/token
  over 8 layers) — too small for the kernel/SLM complexity; not shipped.
* **Hoisted activation loop in the fused u4/cb4 gate/up kernel**: bit-exact
  but probe 163 vs 41 us (register/occupancy collapse); rejected.
* **Shared down lane-split for K=512 (ng=16, half of each warp idle)**:
  bit-exact probe 8.30 -> 8.08 us (2.6%); not shipped.
* **Shared gate+up WG512 / rows-per-warp 4**: probe 12.7 us (WG512) but
  WG512 softmax regression above; RPW4 21.9 us worse than RPW2 15.8 us.
* **Head split when a native u4 head store is active**: not attempted — the
  u4 head is a different precision class and the split is intentionally gated
  to the int8 head (standard `PF_HEAD_U4=0`); the default u4 path stays
  single-card and its stream untouched.
* **Shared down reserve-lane / metabank and down-tail tuning**: down tail
  is ~0.8 ms vs a ~0.7 ms 240 MB bandwidth floor; no precision-preserving
  layout change beat it.

## Round 11 — GDN/attention occupancy, persistent grids and bandwidth audit (qwen4exp 35B decode)

2026-12-20, `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`, 2x A770,
AOT Release `acm-g10`, oneDNN 2026.1, layer map
`0-19:gpu.0,20-39:gpu.1`, env `PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0`,
`bench_tg <gguf> <512|1024> 32 3`, one process per cell under
`flock /tmp/kilo_gpu.lock`.  All stream hashes stayed identical
(`d9dad41601e82183` at 512, `0d2b24dad5e83d3f` at 1024), in-process STABLE.

Guided by the A770 occupancy model (32 Xe cores, 16 vector engines per core,
8 hardware threads per VE, 8 Send ports per core; a 1024-thread work-group
is roughly one Xe core's thread budget, so a kernel whose grid is one
work-group per core has to walk many row tiles per warp and reuse the
activation quantizer, while a half-empty 512-thread grid does not):

| kernel | grid (WG x threads) | warps | us/layer old -> new | GB/s old -> new |
|---|---|---:|---:|---:|
| GDN qkv+conv fused (`q4_gdn_conv_gemv`) | 384x1024 -> persistent 64x1024 | 12k -> 2k active per wave, 6 tiles/WG | **80.5 -> 77.0** | 334 -> 349 |
| GDN gated_norm+quant+ssm_out | 64x1024 | 2048 | 32.6 (unchanged) | 274 |
| GDN recurrence (C=1, 8 warps/WG) | 512x256 | 4096 | 19.0 (unchanged) | 222 |
| attention qkv (`wq|wk|wv`, 9216 rows) | 288x1024 -> persistent 32x1024 | 9 tiles/WG | **65.4 -> 57.9** | 306 -> 346 |
| attention wo | 64x1024 | 2048 | 30.9 -> 30.7 | 291 |
| qk_norm_rope (f16 pool) | 20x32 | 20 | 15.9 (unchanged) | - |
| attention core d512, nsp48 | 768x32 | 768 | 33.75 core (classic) | 31 (unique-cache) |
| attention core+combine d512, nsp48 | 768 warps + 64x1024 combine | - | 49.95 total | - |
| attention core+combine d1024, nsp80 | 1280 warps + 64x1024 | - | 63.16 total (nsp64 66.09) | - |
| attention combine at nsp96 (staged) | 64x1024, 26.6 KiB SLM | - | 25.2 (was 57.5 unstaged) | - |

**Shipped**

* **`decode.gdn_conv_persist_wgs` (A770 64; 0 on Iris Xe / Arc 140V until
  swept, env `PF_Q4_GDN_CONV_PERSIST`, `PF_Q4_GDN_CONV_SLOTS`).**  The fused
  GDN qkv+gate+beta/alpha GEMV now launches 64 persistent work-groups; each
  quantizes `x` once (phase 1 64x instead of 384x) and walks its share of the
  384 32-row tiles.  Work-group 0 carries the 32 beta/alpha heads on all 32
  warps (2 row-times) and gives two main tiles to groups 1/2 so the 64-WG
  split is balanced (7/7/6...6 row-times).  `test_kernel_units_native`
  compares a 4-WG persistent launch against the default grid: every output
  (`qkv, gate, beta, alpha, conv_out, conv_state, pre_bt, pre_g`) is
  bit-identical.  Probe: 80.5 -> 77.0 us (334 -> 349 GB/s; 386 row-units/64).
  `PF_Q4_GDN_BETA_EARLY=1` stays the default non-persistent form for cards
  without the profile value (probe 80.5 us; the extra first-32-WG stretch vs
  385-WG beta-first was neutral).
* **`decode.gemv_persist_wgs` (A770 32; 0 elsewhere, env
  `PF_Q4_GEMV_SLOTS`) for 4096..16384-row grouped-int8 fast GEMVs.**  The
  persistent grid is now one 1024-thread work-group per 16-VE Xe core
  (compute_units/16; RB=16 doubles it) instead of compute_units/4 = 128, so
  attention qkv (288 tiles) runs 32 WGs x 9 tiles and quantizes the activation
  32x rather than 288x: 65.4 -> 57.9 us/layer (306 -> 346 GB/s).  The
  4096-row minimum was required by the full-decode A/B: applying it to the
  2048-row wo / shared-down (64 WGs) and 1024-row shared gate/up shapes
  regressed decode by ~0.1 ms (`PF_Q4_GEMV_SLOTS=128` recovered it); with
  the gate only attention qkv takes the form.  `wo` is neutral (30.9 ->30.7).
* **`attn.dec_nsp_depth_div` A770 64 -> 50.**  With the classic decode
  attention kernel the split optimum at d1024 is nsp=80 (63.16 us total vs
  66.09 at nsp64); div 50 gives 48 at d512 (49.95 us, unchanged), 80 at
  d1024, 96 at d2048.  Pinned in `test_dev_profile`.
* **Combine stages up to the card's full 48 KiB SLM budget.**  `tile_bytes`
  already includes the w/l buffers; the old half-budget cap sent nsp>=96
  (depth >=2k) to the unstaged path (combine 57.5 us, total 134 us at d2048;
  staged 25.2 us, total 89.8 us at nsp96).  nsp<=80 (d512/d1024 profile
  picks) is unchanged.
* **End-to-end (same-session old `bench_tg_base` vs new, tg32 reps 3):**

| depth | graph | old best / mean | new best / mean | hash |
|---:|---:|---:|---:|---|
| 512 | 0 | 18.3 / 18.4 | **18.2 / 18.3** | `d9dad41601e82183` |
| 512 | 1 | 18.0 / 18.2 | **17.9 / 18.1** | `d9dad41601e82183` |
| 1024 | 0 | 18.5 / 18.7 | **18.4 / 18.6** | `0d2b24dad5e83d3f` |
| 1024 | 1 | 18.1 / 18.5 | **18.0 / 18.4** | `0d2b24dad5e83d3f` |

**Explored and rejected (all probes on the same box, device us/layer)**

* **Dedicated f16 256-wide decode attention kernel** (vec-only, block-table
  walk per 32-key block, constexpr HD=256, no scalar/fusion branches):
  bit-identical partials (ad-hoc unit test nsp 1/3/8/17, table remap,
  inactive row, removed with the kernel) but *slower* than the existing
  classic kernel: core 36.12 vs 33.75 at
  nsp48, 34.96 vs 31.76 at nsp64, 31.00 vs 29.99 at nsp80; total 52.27 vs
  49.95.  The generic kernel's register allocation was already better; the
  rewrite and the per-key block loop were dropped.  The block-table walk in
  the classic kernel was reverted too.
* **Projected dot reductions / two-key unroll (U2) in decode attention**:
  U2 core 50.5 vs 34.9 us at nsp64 (register pressure dropped occupancy);
  prefetch-ahead form 134 us at nsp48.  Rejected.
* **2/4 query heads per warp sharing one K/V load (HPG grouping)**: core
  55.4 (HPG2) and 127 (HPG4) at nsp48 vs 41.3 (HPG1) — fewer warps cost more
  than the 8:1 GQA L2 re-read saves.  Rejected.
* **Combine G/L geometry** (G=32 L=16/32, G=64 L=8, G=128 L=4/8): staged
  combine 16.5-16.8 us at nsp48 vs 16.2 default; no gain.
* **Persistent gated_norm+ssm_out (GN slots 16/24/32/48) and RB=16**: 33.2 /
  36.7 vs 32.6 us; the 64-WG default already fills the one-wave grid and its
  phase 1 is not the bottleneck.  Rejected.
* **GDN recurrence geometry**: C=2/4 (`PF_GDN_COLS_MIN=1`), WPW=4/16,
  no shared q/k, runtime norm spec off: all slower than C=1/WPW8 shared SLM
  (55-61 us for WG4/COL4 etc); kept default.
* **GDN conv RB=16** (768x512): 84.4 vs 80.4; kept RB=32.
* **Fast GEMV RB=16** on wo/qkv: 68.1 vs 65.4; kept RB=32.
* **`qk_norm_rope` split off** (640-thread single WG): 29.3 vs 15.9 us; kept
  the split-warp form.
* **Apply the 32-WG persistent grid to every fast GEMV** (`total_rows >32`
  tiles): end-to-end 18.4/18.5 vs 18.3/18.4 for the old slots (shared down /
  wo at 64 WGs lost more than attention qkv gained); restricted to
  >=4096-row shapes and verified end-to-end.  `test_kernel_units_attn2`,
  `test_kernel_units_native` (including the persistent GDN conv A/B) and
  `test_dev_profile` all OK; `check_arch_boundaries.py` clean;
  `check_kernel_coverage.py` 244/244 declared kernels unit-tested with only
  the pre-existing stale `qsa_pool_store_launch` row.

## Round 13 MTP verify forward (35B, external sidecar)

The verify forward `q4_forward(2, n=k+1, false)` no longer falls into oneDNN's
small-M int8 matmul (`jit:gemm:any`): all dense grouped-int8 projections on the
verify quantize with `do_split=true`, which lets `dnnl_gemm::gemm()` select the
batched native `nat_gemm` fmt3 kernel (M=2..9).  GDN (`wqkv/wgate/beta/alpha`)
and attention (`wq/wk/wv`) projections share one activation quantize through
`gemv_many`; the shared expert does the same split view; `conv_l2` and
`gated_norm` use `n_tok` instead of the 32-row chunk width; the verify reuses
the decode `partials_dec` ring for attention splits
(`max(4, ceil(keys/32))`, capped by the ring, `PF_Q4_MTP_ATTN_NSP` override);
the router CSR is built in one launch and the full-resident per-layer host wait
after the router is skipped; the last token's GDN state snapshot is skipped.

The 35B HC down (`K=8192`, `N=256`, M=2..9) gets its own launcher,
`q4_hc_down_quant_rows_launch` (`src/backend/gpu/kernels/q4exp.cpp`): one
256-thread work-group per output column, one thread per 32-value group, the
weight row shared across all M rows, the M=1 distributed kernel's dp4a term
order and a fused post-silu epilogue.  The HC inject uses the existing exact
F32 Q8_0 plane (`hc_inject_f32`) with the fused inject+mix kernel (mix 3.7 ->
1.3 ms).  The verify uses the device PLE epilogue (`PF_Q4_PLE_VERIFY=0` restores
the host path), and `q4_mtp_verify` passes `with_head=false` (the forward hands
the split residual to device 0 first; the per-row head runs HC+LM head itself).

Measured (2x A770, AOT acm-g10, oneDNN 2026.1, `bench_mtp2` external sidecar,
depth ~40): verify `VTIME` forward 70.1 -> 36.0 ms; k=4 end-to-end 68.58 ->
24.81 ms/token; VBENCH n=2/3/5/7 = 27.4/30.4/36.0/41.8 ms.  Selftest first
divergence stays the same near tie at idx 19 for k=1/2/4/6.  Full tables and rejected ideas: `docs/PERFORMANCE.md` round 13.

## Round 14 MTP verify GDN + attention (round-2, 35B external sidecar)

The verify forward's GDN and attention kernels are now fused for the M = k+1
row shape (`src/backend/gpu/kernels/q4_verify.cpp`, default on
`PF_Q4_VERIFY_FUSE=1; =0` keeps the round-13 `gemv_many`/`nat_gemm` + generic
GDN/attention path):

* `q4_verify_i8_gemv_launch`: multi-segment SG=8/C=2/TX=512 grouped-int8 GEMV
  (128 columns per work-group; activation broadcast across the warp's four
  subgroups and reused for two columns; signed dp4a, same per-column fp order
  as nat_gemm; M rows quantized once, weight row read once for all M). The SG=32
  persistent warp-per-row form is kept behind `PF_Q4_VERIFY_C2=0` /
  `PF_Q4_VERIFY_C2_MIN_ROWS`, for narrow shapes.
* `q4_gdn_verify_pre_launch`: the four GDN projections (`wqkv/wgate/beta/alpha`)
  with the causal-conv epilogue, q/k-group L2 norm, conv-window shift and
  32-boundary snapshot, `qsave` raw-QKV write and beta/alpha `pre_bt`/`pre_g`
  precompute in the same 128-row work-groups (conv_k=4; qkv/gate rows multiples
  of 128; beta/alpha in the trailing work-group).
* `gdn_verify_recur_launch`: M-step recurrence reading the precomputed
  coefficients (no per-warp transcendentals), unchanged state snapshot layout
  (C=1 warp-per-state-row, SG=32); also fixes the two-token conv-state window
  fallback in `conv_state_update_launch` (oldest tap read state row 2).
* `q4_gdn_norm_quant_gemv_rows_launch`: per-head norm/quantize kernel writing
  `vfy_xq`/`vfy_asa` scratch, then a 64x1024 grouped-int8 `ssm_out` kernel that
  stages the padded tile into SLM and reads each weight row once.

Measured (2x A770, AOT acm-g10, oneDNN 2026.1, `bench_mtp2` external sidecar,
config as round 13, depth ~40): verify `VBENCH n=5` 35.78 -> **33.36 ms**
(-2.42 ms / -6.8%; `PF_Q4_VERIFY_FUSE=0/1` same binary); k=4 128 tokens
17.81 -> **17.46 ms/token**, verify cycle 37.26 -> **35.06 ms** (k=1 23.41 ->
21.19, k=2 19.82 -> 18.71, k=6 22.20 -> 21.08). Selftest first divergence stays
the same near tie at idx 19 for k=1/2/4/6 (margins 0.310-0.370), same k=4
stream as fuse=0; rollback/state snapshots unchanged (`test_kernel_units_native`
new M=5/M=2 cases, C2 GEMV bit-exact vs nat_gemm, norm+ssm_out bit-exact).
Full tables, phase split and rejected ideas (SG=32 wide shapes, C2 for N=2048
ssm_out, NSP override) are in `docs/PERFORMANCE.md` round 14.

**Round-2 verify routed experts + k=8 (2026-12-20):** `q4_verify_hist_`,
`q4_verify_qsave_` and `snap.cap_floats` in `mtp.cpp`/`forward.cpp` are sized by
`kMaxVerifyRows = 9` (they were 8), so k=8 (n=9) now runs instead of failing in
init (24.52 ms/token at 128 tokens; k=4 remains best at 17.53 ms/token warm /
19.02 cold with the 162.7 ms sidecar init).  Verify routing is correlated across
the speculative rows: 40 pairs/layer hit only ~20.25 unique experts (histogram
over 40 layers: pe1 450, pe2 145, pe3 69, pe4 77, pe5 69).  The grouped-down
decode path uses the two-row HLOAD tile case 62 (`moe.cfg_dec_multi = 62`, env
`PF_MOE_CFG_DEC_MULTI`): the case-61 superblock hoist with exact active-row
branches (two rows per weight load; a trailing single pair takes the M=1 body,
never padded dp4a).  Multi-pair Q5_K gate/up also selects case 62 and the
`moe_grp_impl` FUSE=2 branch hoists each bank's superblock words/scales into
registers (`moe.guq5_hload = 1`, env `PF_Q4_GUQ5_HLOAD`), bit-identical per
bank to the generic path.  Paired old/new verify `VTIME` forward 35.82-35.96 ->
34.74-34.75 ms; routed gate/up+down+reduce ablation ~11.4 -> ~10.3 ms; k=4
128-token steady cycle 45.56 -> 44.52 ms (verify 37.40 -> 36.30, draft 7.70,
roll 0.22, resid 0.30); selftest/statecmp identical to old config (idx19 near
tie margin 0.301, rows ok25/bad6 near-tie rows4).  Rejected: row_gemv down/gateup
for verify (35.8 -> 62 ms; Xe2 shape), CSR-grouped u4 gate/up reuse (35.6 ->
36.8; L1/L2 already coalesces duplicates), fused gate+up pass (spills, 35.8 ->
44.7), precomputed-`xs` zero-point term (36.0 -> 36.7), M=4 HLOAD case63 (slower
than M=2), down-int8 bank (0 layers under full residency; 42.2 GiB set does not
fit).  Full tables/tests: `docs/PERFORMANCE.md` round-2 section.

## Long-context decode — QSA selector/attention + sparse decode graph (2026-12-21)

The sparse-QSA decode path is now graph-capturable and much cheaper on the
device, and the default device-selector threshold moved from 16k to 8k depth
(`policy.qsa_sel_dev_depth`, `attn.qsa_dec_nsp` = 96 on A770,
`attn.qsa_topk_single_max_pools` = 32768).  Kernel changes (all bit-identical
to the previous arithmetic unless noted): `qsa_score_launch` reads each pool
row once for all heads with half8 loads in the original k order;
`qsa_topk_launch` uses the card's widest WG with an early exit when a radix
bucket holds the last rank-1 key; `qsa_idx_update_launch` parallelises the
kp-boundary average/norm/RoPE; the scratch `step_info` write is fused into
`qsa_gather_launch`.  The recorded sparse graph (`PF_Q4_DEC_GRAPH_SPARSE`)
passes a per-device `qsa_dyn_info` (pos/n_vis/n_pool/n_top/n_sel/kp) through a
graph H2D copy node and fixes the kernel grids to a pool capacity with
headroom (`n_pool + max(n_pool/16, 64)`); the graph is dropped and re-recorded
on cap growth, slot change, sparse/dense regime change or `qsa_reset_slot`.
On the staged (`pf_staged`, 128k+) path the first decode handoff skips the
pool H2D/conversion because staged prefill already wrote the same full pool
into the slot's f16 device pool (`idx_slot_dev::pool_synced`), sending only
the kp ring (84 MB + 42M host conversions removed at 128k).

Measured (2x A770 AOT acm-g10 oneDNN 2026.1, `PF_PREFIX_CACHE=0
PF_MOE_DOWN_I8=0`, `dev/bench_long.cpp`, 32 tokens, quiet window): decode
ms/tok depth 512/4k/16k/64k/128k = **17.9/20.8/20.9/21.5/22.0** vs baseline
17.9/22.2/23.4/23.4/26.7; prefill 572.3/730.6/657.0/645.1/518.4 t/s
(unchanged); hashes match baseline at every depth (`d9dad41601e82183`,
`f51a32ada66089e0`, `c75a31cc051bd711`, `4675731e8260d98c`,
`aba17f1f25f76374`).  128k steady `q4step` 20.5-20.9 ms vs 16k 19.4 ms (depth
scaling +1.1-1.5 ms vs baseline +3.3); 128k bench moved 25.5 -> 22.0 after
the staged handoff skip.  Probe (A770, nsel~2051): QSA selector+attention
~0.26+0.11 ms/layer at f16, nsp 96 joint f16/i8 optimum; single top-k 0.043/
0.113/0.373 ms at 4k/32k/131k pools vs parallel 0.132/0.134/0.166.  Rejected:
`qsa_score_rows` (not bit-identical, maxd 1.5e-5, slower >8k pools), indexer
SLM x-staging and WG grouping (0.072-0.073 vs 0.067 ms/layer).  Tests:
`test_kernel_units_moe_qsa` (`test_qsa_dyn`), `test_kernel_units`,
`test_kernel_units_attn2`, profile/arch tests OK; `test_decode_vs_prefill`
8/8 with `PF_Q4_DEC_GRAPH=0` and sparse graph 2064 with `PF_QSA_SEL_DEV=1`;
the multi-case 35B graph crash in `urEnqueueCommandBufferExp` reproduces on
the baseline binary (pre-existing).  Full tables: `docs/PERFORMANCE.md`
"Long-context decode" section.
