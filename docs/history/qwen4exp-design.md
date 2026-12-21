# qwen4exp design history

This is the historical archive for [`../design/18-qwen4exp.md`](../design/18-qwen4exp.md).
It records the qwen4exp/Qwen4-35B-A3B bring-up and optimisation campaigns, the
superseded measurements and dead ends, so the current design document can stay
a statement of what the code does now.  Everything here is **historical**: the
numbers were measured on the build, harness, layer map, KV type and environment
stated in each entry, not on the current default configuration.  Current
tables and their exact conditions are in [`../PERFORMANCE.md`](../PERFORMANCE.md);
current load-bearing invariants are in [`../../AGENTS.md`](../../AGENTS.md).
Designs named in a rejection list were measured and must not be re-derived
without new evidence.

## 1. Early bring-up and the 104 GiB model (October–November 2026)

### 1.1 First placement (2026-10-27)

The first 104 GiB timings used the old `0-23:gpu.0,24-47:gpu.1` map,
tail-skip 7, the host QSA indexer/selector and no QSA device prefill:

| configuration | 512-token prefill | decode |
|---|---:|---:|
| host experts, bank off | 48.7 s (10.5 tok/s) | ~2 tok/s |
| whole-layer bank, 18000 MB | 45.5 s (11.25 tok/s) | ~2.1 tok/s |
| full host mirror, GPU reads over PCIe (Strata-style) | 14.1 s (544 tokens) | 5.6 tok/s |
| per-expert LRU, all-GPU, 16000 MB, pinned source | ~12.0 s (45 tok/s) | 9.9 tok/s |
| per-expert LRU, all-GPU, 17500 MB, pinned source | ~11.4 s cold / 9.6 s warm (47-56 tok/s) | 10.7 tok/s |
| per-expert LRU, all-GPU, 18000 MB, pinned source | — | 10.7 tok/s |

The 17500/121-slot point was the knee; 18000 loaded but was not faster and
20000 failed to allocate.  Later, on the merged build, the recommended header
cell was warm prefill 3,660 tokens 65.4 s (55.9 tok/s), 468 tokens 9.05 s,
decode 11.3 tok/s at depth 512 (raw head), 9.1 tok/s at 3,660 and 8.4 tok/s at
14,607 (synthetic repeated text), startup 28.0-28.7 s warm / 109.4 s cold,
peak RSS 5.8 GiB.  Those were the numbers before the December decode rounds.

* **Two-row decode (correct, 0.85x).**  `test_q4_batch` fed two rows the same
  teacher-forced stream: row 0 alone 10.42 tok/s, row 1 alone 12.41, two
  singles 5.67, 2-row batch 4.81 tok/s (0.85x); MoE was 1.196x the sum because
  two prompts select ~20 distinct experts per layer against ~10.  A later merge
  measured 4.88 vs 5.90 tok/s (0.827x).  Two concurrent server requests were
  5.40 tok/s aggregate serialised; round-robin was 4.33 tok/s because two live
  sequences thrash the shared expert bank.  The scheduler therefore caps
  qwen4exp at one row per forward.
* **CPU threads and tail-skip.**  Host MoE/PLE/HC work scales with logical
  threads: 96-token TCP decode went 8.28 tok/s (14 threads) to 9.12 tok/s (28
  threads), 9.99 tok/s (14 threads + tail-skip 7), 10.72 tok/s (28 + tail 7).
  Tail skip drops a miss whose best batch rank is `>= N` (pairs contribute zero),
  with near-tie first divergences (KL 0.029-0.037); the archive 96-token cell
  went 10.68 -> 11.51 tok/s.  The default became 0 (exact set); `--q4-tail-skip
  N` or `PF_Q4_TAIL_SKIP=N` opts in.
* **MTP verify gate: NO-GO (2026-10-27).**  `test_q4_verify` timed the old
  one-slot mode-1 suffix with the LM head: warm n=1/2/3/4/5/6 =
  257.8/318.0/416.4/427.7/496.8/496.9 ms (merged + tail7 + 28 threads:
  234.2/295.5/375.6/392.1/434.1/462.4) against kill lines warm n=3 < 190 ms and
  n=5 < 230 ms.  `PF_Q4_TIME` put 207/331/403 ms of the forward in the FFN with
  only 150/436/576 MiB H2D, so the cost was routed-expert compute/bank, not
  PCIe.  The gate found two real bugs: `pos_of()` returned `pos[0]` for a
  multi-token mode-1 row (fixed to `pos[0]+i`, output identical), and
  `q4_hot_calibrate()` was dead code.  The earlier "202/61 ms cold-bank" claim
  was a load-time subtraction artifact; actual first-32/steady decode was
  ~10.6 tok/s.  MTP stayed out for the 104 GiB file.  The 35B's model-owned
  MTP path was built separately later (§3).
* **Prefill ceiling.**  A 544-token warm prefill was ~4.3-4.9 s expert upload
  (31-32 GiB at 6.9-7.9 GB/s), ~3.5-4.2 s device MoE and ~1.1 s non-MoE.
  Host-spilling overflow experts was priced against the 0.32-2.4 ms/expert path
  (~0.25 ms break-even, no-go); a 2-chunk layer pipeline added ~45% expert
  copies (+14.5 GiB, +1.9-2.4 s) and landed at ~9.7 s rather than 7.35 s.
  Moving layers to the faster card cut R from 121 to ~103 and cost ~10%
  decode.  The whole-prompt server prefill went 92.6 s -> 41.7 s on 2,412
  tokens (2.2x) versus the old 32-token chunk workaround; chunk-size changes
  shifted a few QSA boundary pools (score cosine 0.9999945) but not content.
* **Deep context (old).**  Depth 512: 9.6 s prefill, 10.7 tok/s decode; 2,426:
  53.4 tok/s prefill, 7.3-7.4 tok/s decode; 16,445: 41.3 tok/s prefill, 8.2
  tok/s decode; 48,139 (bank 16000): 35.8 tok/s prefill, 6.5 tok/s decode (not
  a steady state; first step slower).  The sparse QSA path was not depth-flat
  then: the host selector re-scored every pooled key, so 48k was slower than
  16k even though device attention read only 2,048 rows.

### 1.2 Dense/startup pass (2026-11-01 / 2026-11-04)

The 104 GiB startup went from ~56 s warm to 28 s and peak RSS from ~76 GiB to
5.8 GiB.  What moved:

* the routed-down int8 host store was built only for non-banked layers (42.2
  GiB / 112.8 s -> 0.9 GiB / 0.5 s);
* R became per-device, so the 20/28 map stopped wasting device 0 VRAM;
* decode expert H2D rode a per-device copy queue with the down plane waited for
  after gate/up, and `moe_down_q5_1` ran NPB=1 (0.1875 -> 0.1674 ms/layer,
  bit-identical; decode 11.02 -> 11.18 tok/s);
* the PLE host block's four `par()` calls each paid a 28-thread rendezvous
  (~0.5 ms); `PF_Q4_PLEGPU` later put its 34.8 MB projection on the card and
  cut per-step latency by 1.60 ms (opt-in, not byte-identical);
* the fused router selection batched SLM loads (0.22 ms per-step saving,
  bit-identical).

The dense non-expert stream was measured at 3559.9 MB/token in 13.40 ms (266
GB/s) against a ~12.5 ms shape floor; the LM head was 675 MB in 1.85 ms (364
GB/s of 376).  The x8 card's pinned H2D measured 5.186 GB/s against a 6.00 GB/s
64-byte-completion ceiling (MaxPayload 128 hardware cap, root complex RCB 64 B,
read-only under Secure Boot lockdown); 1/2/4/8 queues, device kernels,
OpenCL and 2 MiB alignment did not improve it.  This block is why later
placement work targeted the slower card's slot count rather than the copy path.

Cold start (2026-11-04): the 69.8 GiB pinned expert source was one serial
`memcpy` per plane (141 calls).  `PF_Q4_PREAD` reads each plane from its shard
fd through 8 workers; `PF_Q4_PREFAULT` skips banked-layer expert planes, GPU
shared/router tensors and keeps host layers, the opt-in PLE table and host QSA
indexer; `PF_Q4_KEEPCACHE=1` (qwen4exp default) drops PTEs but keeps the shard
page cache warm across restarts.  Cold simulation (`posix_fadvise(DONTNEED)`):

| arm | cold wall | pin phase cold | prefault cold | warm wall | peak RSS |
|---|---:|---:|---:|---:|---:|
| HEAD (serial memcpy, touch all, evict) | 284.6 s | ~247 s | 3.0 s | 56.4 s | 76.1 GiB |
| pread only | 109.7 s | 64.9 s | 2.1 s | — | 76.1 GiB |
| pread + prefault skip | 114.6 s | 67.0 s | 1.4 s | 43.1 s* | 5.8 GiB |
| pread + skip + keep cache | 109.4-114.6 s | 65.1-67.0 s | 1.3-1.7 s | 28.0-28.7 s | 5.8 GiB |

* First run after a `PF_Q4_KEEPCACHE=0` run; the next keep-cache run was
  28.7 s.  The cold floor was the drive (~1.0-1.15 GB/s sequential with 8 or 16
  workers), not the engine.  A 96-token greedy decode was bit-identical to a
  pristine HEAD build (96/96 logit dumps, stdout md5 match); pread-vs-memcpy and
  keep-vs-evict were byte-identical.  Decode steady time was unchanged.

### 1.3 PLE, engram cache and the expert bank

**PLE costs (2026-11-01).**  `PF_Q4_PLEFAULT=1` split a 3.94 ms per-step PLE block:
gather 0.075 ms; engram cache hit rate 1.5% because the IQ4_NL table is
320,001,536 rows x 90 B = 28.8 GB and the 4,194,304-slot cache is 1.31% of the
rows (`hit ~= cap/rows` exactly; 16 GB cache 4.7%); so `PF_Q4_PLE_PREFAULT`
(26.8 GiB) saved <= 0.08 ms and stayed off.  `apply` was 1.90 ms due to four
10,240-element `par()` loops (28-thread rendezvous); work <= 65,536 elements
now runs serial on the calling thread (apply 1.90 -> 0.45 ms, block 3.94 ->
2.50 ms, 1.2 ms per-step saving, byte-identical).  Host key/value projection
was 1.61 ms (34.8 MB at 21 GB/s); the device path measured 0.190 ms device
time (183 GB/s), 1.60 ms per-step saving, opt-in because the device dot
reassociates and the stream diverged at token 38 on a genuine 0.031-margin
near-tie.  A cold PLE page cache makes the gather 10-12 ms per step via 16
major faults, which can swamp an A/B; run both arms back to back.

**Bank mechanics.**  The bank is calibrated from the first prefill and then
maintained by LRU; fixing eviction to stop at the least-recently-used slot cut
misses 95 -> 58 and uploads 280 -> 169 MB/token.  Banked planes were copied
once into pinned host memory (`PF_Q4_PIN_SRC`; 63.0 GiB for Q5_1-down layers,
69.8 GiB for all 47) so H2D reads it directly; `PF_Q4_PIN_SRC=0` uses the
32-slot pinned staging ring, and `PF_Q4_STAGE=0` uses pageable copies (~2 GB/s
and blocks the host).  A 512-token prefill selects up to 328 experts per layer
against R=111, so the active set is split into batches of `<= R`; the token-row
activation is re-quantized at the start of every batch because `moe_actq_launch`
overwrites `A.xq/asa/xs`; `PF_Q4_PF_ONEPASS=1` restores the incorrect single
pass.  Batches are double-buffered with the next batch's expert planes
prefetched on a per-device in-order copy queue (`PF_Q4_PF_PIPE`; 544-token MoE
13.44 -> 12.85 s first A/B, ~13.39 -> 13.34 s repeat; stream identical).  The
next layer cannot be prefetched because its router needs the current output.

Bank kernels/history: `moe_down_q5_1_launch` first counted the `m·xs` group term
on every lane (8x wrong; kept on `lane%8 == 0`); `moe_down_q8_0_launch` biases
weights with `q ^ 0x80` and applies the `-128*sum(xq)` correction on one lane;
the generic down used `n_ff_exp/256` as the row stride for K=640 (wrong rows)
and was fixed to `ceil(K/256)` with K masking and a 256-byte bank guard.
The old "do not ship the bank" reading came from the stale `b.block`
accumulator (the reduce accumulates) and that down stride; `PF_Q4_FFCMP` now
reports cosine 0.999999 for a banked layer.

**CPU-miss path (`PF_Q4_CPU_MISS`) — rejected.**  A host compute of a decode
miss reached KL 1.2e-4 (one layer) / 1.9e-4 (full), top-1 96/96, layer-0 FFCMP
0.999988, but the last-32 decode was 6.75 tok/s against 10.07 (28 CPU threads;
4.40 at 14).  Frozen at step 16 it missed 156 of 460 pairs/token against 48.8
for adaptive LRU; a host miss cost 0.58 ms in situ against the 0.52 ms H2D it
replaced and the resident chain was only ~0.45 ms/layer.  The path stays as
`PF_Q4_CPU_MISS_LAYER`/`_TIME` probes, default off.

**Placement details.**  Per-device R on `0-19:gpu.0,20-47:gpu.1` gave device 0
~152 slots and device 1 ~104 instead of 104 each, using ~2.8 GiB that had been
unallocated; its LRU arrays are variable-stride via `q4_r_off_` (indexing them
as `il*R` is wrong).  `PF_Q4_PERDEV_R=0` restores single-R.  Decode expert H2D
rides the per-device copy queue with the down plane issued last and waited just
before `down`; every path must still upload the down plane even when the split
wait is off or the copy queue is absent.  The routed-down int8 host store had
been built for all 48 layers (42.2 GiB, 112.8 s), then restricted to non-banked
layers (1 layer, 0.9 GiB, 0.5 s); `PF_Q4_FFCMP` forces the full build.  The
non-bank layer's shared expert used to be overwritten by an unconditional
`from_host` after `moe_gate_add_launch`; that stale copy was removed.

**Link-aware expert-slot skew (2026-12-17).**  A 104 GiB expert bank cannot fit
on two 16 GB cards, so misses cross PCIe; an x16 slot measured ~9.8 GB/s pinned
H2D and a x4-equivalent slot ~5.1 GB/s (ratio ~1.9x after the 64-byte
completion ceiling, not the nominal 4x).  The startup probe copies 64 MiB per
device, one warm-up then best of three (the idle sysfs link width x1/2.5 GT/s
is unusable).  `link_skew_layer_split` turns the default 24/24 map into 17/31
and `auto_capacity` fills R=232/121 (ratio 1.92, 22.5 GiB); with
`--moe-vram-mb 17500` it gives 17/31 layers, R=175/92 vs 24/24 R=121/121, both
using 17.0 GiB.  Measured 662-token prompt, 128 generated tokens, map
explicitly `0-19:gpu.0,20-47:gpu.1` where noted, `PF_PREFIX_CACHE=0
PF_HEAD_U4=0 PF_Q4_DEC_GRAPH=0`, one process per cell:

* `--moe-vram-mb 17500`, 128 tokens: off 38.6 tok/s prefill / 10.6 tok/s
  decode; on 47.8 tok/s / 13.0 tok/s, streams identical.
* `auto_capacity`, `PF_GEN_REPEAT=2`, 96 tokens, second repeat (warm bank):
  off 78.4 tok/s / 14.2 tok/s; on 82.6 tok/s / 15.5 tok/s.  The box drifts ~10%.

`--no-expert-link-skew` or an explicit `--layer-map` disables the probe and
tilt.  Whole-layer no-LRU placement was 45.5 s prefill against 39.6 s for the
per-expert LRU because intra-layer routing is skewed.

### 1.4 QSA stages 1–4 and the first long-context results

QSA originally ran the selector, indexer and attention on the host, with a
removed f16 host K/V mirror.  Historical measurements and what replaced them:

* **Stage 1 (2026-10-27).**  The host path had four blocking D2H waits per
  layer (`memcpy().wait()` drained the in-order queue): at `--ctx 4096`, QSA
  call was 26.8 ms per decode step and 23.7 ms was waits; indexer BF16
  projection 3.0, pool update 0.08.  Pinned USM staging, one wait instead of
  four, and a deferred update under the LM head took the short cell to QSA call
  6.0 ms, `[q4]` sum 10.3 tok/s / true wall 9.9 tok/s (QSA-off 10.7/10.3;
  `PF_QSA_DEFER=0` wall 9.7 tok/s).  A f16 host K/V mirror (`PF_QSA_F16MIR`)
  and K/V copy queue (`PF_QSA_COPYQ`) were implemented and later removed when
  the host sparse path began gathering/dequantizing from the paged pool.  That
  removal also deleted the old 1-ulp rounding caveat: the mirror used
  truncating `ggml_float_to_half` while the device stored `sycl::half`
  round-to-nearest (~6e-4); both paths now read the same paged values.  A
  lifecycle bug was fixed: `q4x_.qsa.cache` was not cleared by `zero_slot`;
  `qsa_reset_slot` now flushes and releases the slot's pool/ring from
  `zero_slot` and `reset_state`.
  AVX-512 helped the sparse host path (scalar/AVX2/AVX-512 sparse decode
  4.91/5.44/5.56 tok/s at 2,055 keys; sparse attention 39.3/19.2/16.0 ms),
  while the dense 1024-token indexer GEMV went 560 -> 91.5/55.4/44.9 ms.
* **Stage 2 (`PF_QSA_DEVATTN`, default on for f16 GPU sparse decode).**  The
  selected rows are gathered into a compact f16 pool and `be.attn`/`attn_combine`
  run on the device with a scratch `step_info`.  On a 2412-token prompt: QSA
  call 42.31 -> 35.29 ms, decode 6.06 -> 6.49 tok/s (+6.6%), QSA attention
  7.99 -> 3.04 ms; 32-token stream identical, logits top-1 16/16 (max KL
  0.00391), one-layer cos 0.9999999.  First device token allocated ~17 MB/device
  (~9.8 ms).  `head_dim != 256`, i8 and CPU used the host gather path at this
  stage.
* **Stage 3 (`PF_QSA_PF_DEV`, default on).**  Sparse prefill chunks used to run
  host attention per token: 4.6 s on a 1024-token crossing chunk and 2.3 s on a
  576-token tail.  `qsa_devattn_prefill_run` waves `cap_wave` rows (8 default),
  compacts each row into its own compact-pool slice and runs the ordinary
  `attn`/`attn_combine`.  On the 3,660-token prompt: QSA-call wall 75.47 ->
  67.83 s, post-load wall 80.88 -> 72.87 s, QSA attention chunk 3/4 4.64/2.30
  -> 0.046/0.026 s, decode median 6.7-7.6 -> 8.85 tok/s.  Costs: compact pool
  `wave * 65 * n_head_kv * 32 * head_dim * 2 * 2 B` (77 MB/device at 8) plus
  per-layer pinned selection staging (8.5 MB/layer at `kMaxB*kMaxT`).
* **Stage 4 prefill selector (`PF_QSA_PF_SEL_DEV`, default on).**  Moving the
  whole sparse selector to the device (`qsa_indexer_batch_launch`,
  `qsa_idx_update_batch_launch`, `qsa_score_rows_launch`, `qsa_topk_rows_launch`)
  took prefill 1k/8k/16k/64k from host 1021/516/465/410 to device
  1017/616/575/546 tok/s (2026-12-10); decode was unchanged because it still
  used the host selector.  At 16k the device QSA breakdown was indexer 177,
  update 3, score+topk 30-42, gather+attn enqueue 70 ms.
* **i8 and staged pool (2026-12-11).**  Stage 4 originally required f16 KV;
  at 128k the host fallback was 63.7 tok/s (host `sel` grew 0.9 -> 14.6 s/chunk
  and host attention ~7 s/chunk, ~34 min prefill).  The compact gather became
  dtype-generic (native dtype pool, i8/i4 per-32 scale plane, `qsa_half_trunc`
  reproducing the host's truncating f16 cast), and `PF_QSA_PF_STAGED` kept the
  host pool authoritative while staging one layer's pool per device.  Measured
  i8: 1k 1017, 16k 639, 64k 603, 128k staged 438.6 tok/s (host 63.7 at 128k);
  staged selection/attention tiles were initially 16 rows (later 8), and the
  staged auto threshold is 28 MB/card.  `PF_QSA_PF_SYNC` is a serialised
  diagnostic, never a throughput number.
* **Device indexer and early copies (Stage 4).**  `PF_QSA_IDX_DEV` (default on)
  replaced the 10 KB mixed D2H and host BF16 GEMV with a device indexer from the
  live mixed activation and a 2.5 KB iq/ik return: 3.6k probe decode
  8.81 -> 9.07 tok/s, QSA call 10.7 -> 7.1 ms, selected pools identical; 14.6k
  8.10 -> 8.35 tok/s.  `PF_QSA_EARLY` (default on) issued the mixed D2H right
  after `hc_mix` and the sel H2D without a wait, 8.51 -> 8.77 tok/s at 3.6k.
  The original 2026-11 `PF_QSA_SEL_DEV` device decode selector was correct
  (identical 512-pool set, identical stream) but slower: 9.07 -> 8.83 tok/s
  at 3.6k and a wash at 14.6k (8.42 -> 8.40 tok/s) because it contended with
  the routed experts while the host selector overlapped; it defaulted off at
  that time.  The December decode rounds made the device chain cheap enough to
  default at/above 8192 depth (§4).
* **Pooled main K/V removal.**  An early approximation kept one pooled main
  K/V per 8 tokens (`PF_QSA_POOL`).  On an 18k prompt with a long system prompt
  and tools it kept 0-2 of 7 request facts against 6 of 7 with exact per-token
  KV (llama.cpp also 6/7).  The pooled main K/V and its launcher
  (`qsa_pool_store_launch`) were removed; QSA now selects pools of indexer keys
  and attends their full exact per-token cells.  The old "up to 80k staged"
  wording later became "staged when the per-device pool exceeds 28 MB/card".
* **1M context (early).**  With exact i4 KV (5120 MiB), max_slots 1, QSA pools
  preallocated before the bank and a full-residency raw bank, one measured
  profile cell used `--moe-vram-mb 16000` (178/256 slots, 7.8 GiB, >2 GiB
  free/card) for 228.5 tok/s prefill / 3.98 tok/s decode; 4000 MB gave
  174.2 tok/s prefill / 3.87 tok/s decode.  At 1M the u4 gate/up bank did not
  fit.  The old staging tile/split experiments and the host-mirror numbers here
  are superseded by the exact-KV, device-selector design in the current
  document.
* **Old QSA dead ends.**  Host mirror (removed), per-row QSA score rows not
  bit-identical, out-of-order QSA reads, host partial_sort parallel per-row
  buffer; these were replaced by the device batch/score/top-k path.  The later
  QSA rejections (indexer SLM x-staging, dense/flash alternatives) are in §4.

## 2. Decode optimisation campaigns (December 17–21, 2026)

These rounds all measured the 35B file (2 shards, 40 trunk layers, 256 experts
top-8, `n_embd` 2048, HC low-rank 256) on 2x A770 AOT `acm-g10`, oneDNN 2026.1,
map `0-19:gpu.0,20-39:gpu.1`, `PF_PREFIX_CACHE=0 PF_HEAD_U4=0
PF_MOE_DOWN_I8=0` unless a cell states otherwise.  Stream hashes were
`d9dad41601e82183` at depth 512 and `0d2b24dad5e83d3f` at 1024 for the
bit-identical rounds.  The current document describes the resulting defaults;
the numbers below are the historical progression.

### 2.1 Fusions and graph bring-up (rounds 1–6, December 17–19)

The first mode-0 decode fusions moved the 35B from the pre-round ~22-26 tok/s
baseline toward ~43 tok/s:

* **Round 1** added fused decode gate/up+silu+quant, shared-expert
  prefetch, and first-launch fixes; `PF_Q4_FUSE_GUQ=0` and `PF_Q4_SHFUSE=0`
  existed as A/Bs.  The u4/cb4 gate/up+silu+quant launch was built at this
  stage, alongside `moe_u4_gemv_launch` and the decode gate/up grid.
* **Round 2** added fused HC combine+norm (`q4_hc_combine_norm_launch`),
  first-launch/helper fixes, FFN tail fusion (`PF_Q4_FUSE_FFN`), and the
  router/shared two-launch path.  The batch was bit-exact at the level of the
  decode stream hashes.
* **Round 3** fused HC up+mix+inject (`q4_hc_up_mix_inject_launch`, two Q8_0
  inject WGs + 16-channel mix) and the first shared-expert overlap.
* **Round 4** fused routed gate/up+silu+quant for u4/cb4 and Q5_K; SLM x-SLM
  staging was rejected.  The kernel was correct but the launch-count win was
  hidden by occupancy until the later 1024-thread form.
* **Round 5** tried HC combine+down (`PF_Q4_FUSE_HCD`, default off, slightly
  slower because combine repeats per WG), dense int8 tiling (rejected), and
  GDN gated_norm+ssm_out fusion.
* **Round 6** merged the wins and moved the measured profile values (A770
  `decode.hc_combine_quant`, `hcdn_dist`, `gdn_preconv`, `i8q_fast`, etc.).
  The key acceptance table was the decode baseline before round 7:
  ~41.5 tok/s direct/tg8 at 512, ~42.9 at tg32, ~42.2 at 1024.

**Decode command graph (introduced before round 7).**  `PF_Q4_DEC_GRAPH` (default
on) splits the layer loop into contiguous device phases (35B:
`[dev0 embed+0..19]`, `[dev1 20..39]`, `[dev0 head]`), records one SYCL command
graph per phase and replays them with `ext_oneapi_graph`; residual handoff
between phases uses `q4_handoff_res`.  The prologue gathered PLE and refreshed
slot/pos; the epilogue appended PLE history and flushed QSA.  The graph was
originally broken: phase 1 reset the attention-layer index to 0, so device 1's
5 attention layers used device 0's KV/QSA pointers (constant `8307` stream,
hash `1cd5647e18375b8b`, phase 1 span ~49 ms).  The 2026-12-19 round-8 fix
pre-seeded `attn_idx` by counting non-recurrent layers in `[0, il_begin)`;
the host PLE projection was dropped when device XACT was active (prologue
1.2 -> 0.01 ms), and the `step_info` H2D mirror became a graph node.  A/B:
direct best 45.7-45.9 / mean 45.3-45.5 tok/s; graph best 47.2-47.4 / mean
46.3-46.5 tok/s, hash identical.  One-time graph build was ~25-35 ms.
Correctness cells: depth 512 tg8
`d9405c7113a8ac6e`, 1024 tg8 `047504ee8d498d61`, 2040 tg16 (falls back after
2048) `d89843db04e03c09`, `0-16/17-39` map `d9405c7113a8ac6e`;
`test_q4_graph` compared replay vs direct logits (`max|diff|=0`, 8 steps).
The URI trace of the direct path at this time showed 705 launches/token: HC 248,
routed 200, shared 80, GDN 120, attention 50, head 1, PLE 4, embed 2.  Remaining
opportunities listed then included late-bank gate/up fusion, Q5_K fusion,
GDN conv/recurrence fusion (rejected as complex), attention combine+wo
(rejected 2.4x slower), HC combine+down (off), and router/shared (rounded).
Later rounds reduced the HC launches to ~86 with the cooperative sublayer.

### 2.2 Round 7 (2026-12-19)

Three bit-exact changes, stream hashes unchanged at 512/1024:

* **Device `step_info` mirror** (`PF_Q4_DINFO`, profile `decode.device_info`):
  per-device `info_dev`; the H2D copy became a graph node; every launcher reads
  `ginf(dev)`.  Host-side code keeps `inf` and passes host-known `tpb/n_real`
  explicitly; launchers must not dereference the device mirror on the host.
* **GDN coefficient precompute** (`PF_Q4_GDN_PRE`, profile `decode.gdn_precomp`):
  the conv WG4 launch computes `bt = sigmoid(beta)` and `g =
  exp(ssm_a*log(1+exp(alpha+dt_bias)))` once per head into `gdn_bg` (`2*dt_rank`
  bytes, not the old R-times oversized buffer); recurrence reads them instead of
  three transcendentals per row warp.  Probe: recurrence 38.6 -> 29.8 us,
  conv+gdn 48.2 -> 41.0 us/layer.
* **Signed warp-split HC down** (`PF_Q4_HCDN_VS`, profile
  `decode.i8q_hcdn_vs`): for K=8192,N=256,one segment uses signed `dp4a_s8s8`
  without the `0x80` XOR/xs plane; 26-31 -> 21.5 us/call, bit-identical.

Phase attribution (`PF_Q4_PHASE=1`, waits serialised) put non-MoE ~18.7 ms in
GDN 6.6, attention 3.1, HC 6.9, head 1.6, PLE 0.4.  Isolated AOT probes:
dense GEMV ~290-297 GB/s, HC down ~100 GB/s, GDN conv+gdn 56.2 us/layer, ~5 us
per launch async.  Combined ~0.6-0.7 ms removed (42.6 -> 43.5 tg8@512, 44.1 ->
44.8 tg32@512, 42.2 -> 43.1 tg32@1024, all tok/s).  Rejected: HC up xor reduction
(changed bit hash), one-warp-per-row HC down (29-67 us), W8/RB4 and W2/RB8
signed vsplit (22.2/26.0 vs 21.5 us).

### 2.3 Round 8 (2026-12-19)

* **GDN conv + window shift folded into QKV grouped-int8 GEMV**
  (`PF_Q4_GDN_CONV_FUSE`, profile `decode.gdn_conv_gemv_fuse`, default 1):
  `q4_gdn_conv_gemv_launch` runs the 4-segment `wqkv/wgate/ssm_beta/ssm_alpha`
  group, executes the 4-tap conv in the exact `i=0..3` fma order and writes the
  conv shift and prefix snapshot; beta/alpha share one WG and precompute
  `bt/g`.  The q/k L2 norm moved into the recurrence because one q/k group spans
  four WGs at RB=32; `gdn_launch` takes `qk_norm_pre` and keeps the exact
  two-pair norm tree.  Fallback covers prefill/verify/CPU/bad geometry/
  missing store/`PF_Q4_GDN_PRE=0`/`PF_Q4_DINFO=0`/`PF_Q4_GDN_CONV_FUSE=0`/
  `PF_MIXER_GEMV_FAST=0`.  Graph capture is not a fallback once the device
  mirror fix was in place.  (An earlier "conv fusion falls back during graph
  capture" note was stale.)
* **Attention QKV + qk_norm_rope fusion rejected structurally:** a 256-channel
  head spans 8 WGs under the row-per-warp grid (16 for q+gate); one WG per head
  would shrink a 288-WG 0.8 ms GEMV to ~20 WGs to save a 0.4 ms rope launch.
  Combine+wo was already 2.4x slower.

### 2.4 Round 9 (2026-12-19)

* **Late-bank scratch fix** (bit-identical, default on): `moe_u4_setup_all()`
  runs after `alloc_buffers()` for qwen4exp, and the old pre-bank predicate had
  left `A.csr_xq/asa/xs` null so `fuse_guq` failed silently and all 32 u4/cb4
  layers ran the two-launch path.  `moe_bank_scratch_alloc()` is now one
  idempotent allocator for all banked devices; qwen4exp's late bank sizes CSR at
  `n_ff_exp` (fused decode stride) and skips the generic `A.gather` consumer:
  ~5.3 MiB/device (`cp = P+512`) vs 22.2 MiB for the generic `n_embd` shape.
  On-demand staged-u4 gets scratch after `q4_alloc_banks()`.
* **Q5_K fused grouped gate/up+silu+quant** (`PF_Q4_FUSE_GUQ5`, default on):
  `moe_grp_gate_up_q5_siluq_launch` adds a fused silu+quant epilogue to the
  case-61 Q5_K decode tile and writes `csr_xq/asa/xs` directly; unit
  `test_grp_q5_siluq` covers identity/swapped slot maps, inactive rows and null
  `out_h`.  Removes the 8 Q5_K layers' `moe_actq_launch`.
* **Audit fixes:** `PF_Q4_U4_STAGE` cb4 used stale `A.ids` instead of
  `c.ids_out`; `q4_moe_down` Q5_1/Q8_0 dispatch set `okd=true` without checking
  shape preconditions and could skip fallback; `PF_Q4_U4_DECG` doc corrected;
  generic `q4_share` renamed `shared_mixer_scratch` for boundary checks.
* **Measured:** two-launch baseline vs fused at depth 512/1024 direct
  46.7-46.5 vs 46.3, 45.9-45.2 vs 45.7-45.0 tok/s (hash identical); graph
  48.5-48.3 vs 47.8 best (mean 47.6-47.4 vs 46.9 tok/s).  The fusion removed 40
  launches but measured ~0.2-0.6 tok/s lower in situ on A770 (occupancy: fused
  u4 uses 128 WGs x 512 with 19.6 KiB SLM; old `moe_u4_gemv` used 512 WGs with
  4 KiB meta SLM).  Kept default with `PF_Q4_FUSE_GUQ=0`/`PF_Q4_FUSE_GUQ5=0`
  A/Bs.

**Round-9 state/allocation/CPU audit:**

* `q4_decode_graph_usable` now falls back for diagnostics that read host state
  in the loop (`PF_Q4_FFCMP`, `PF_QSA_ATTN_DUMP`, `PF_Q4_PHASE`) and uses the
  cached per-device PLE flag.  The round-8 graph path was confirmed active, not
  a fallback; the earlier comments claiming capture lacked the device mirror
  were stale.
* Memory: host down-int8 store exempted Q5_K-bank layers (8 layers, 2.2 GiB,
  2.1 s startup) and built data never read outside oracles; default is 0
  layers/0 GiB/0 s.  Full-residency layers release the pinned host source
  (18.8 GiB for 40 layers) after init (`PF_Q4_PIN_KEEP=1` keeps it;
  CPU-miss/FFCMP imply keep), `q4_prefault` skips bank-full expert mmap pages,
  and `q4_upload_init` is skipped when all layers are full-resident and no
  staged-u4 slots exist (partial banks keep the ring).  `gdn_bg` is `2*dt_rank`,
  `b.xn` sized for its own role, device router buffers lazy in non-bank fallback
  (1.5625 MiB/card saved); host `q4_moe_acc_` (64 MiB) lazy on non-bank CPU.
  `q4_destroy` previously leaked `q4b_` (~119 MiB device + ~66 MiB pinned host
  per card), bank planes (~9.9 GiB), upload ring (~52 MiB), PLE host state
  (~118 MiB), host fallback (~66 MiB), and QSA scratch (~14 MiB at ctx 4640);
  all are now freed after draining queues and clearing graphs.  The prefix-cache
  disk flush still needs `q4_ple_present_` after PLE buffers are gone.
* Host CPU cleanups: per-device profile resolution once in `q4_alloc` (env
  mutex per layer removed); env cache grew 32 -> 256 entries, stores `found`
  separately, scans lock-free and mutexes only on first sighting; zero
  per-token vector allocations moved into engine/QSA state; residual handoff
  lost two redundant waits (in-order queues), keeping the D2H wait.  Direct
  submit remained ~18.7-19.1 ms for ~635 launches, wall/stream neutral.
* Kept: `PF_Q4_FUSE_HCD` off (slightly slower), full-host fallback scratch for
  mixed CPU/GPU paths, QSA device selector buffers preallocated before the bank
  because allocating after bank sizing OOMs at long context, and the host PLE
  prologue only when device XACT is absent (AVX-512 graph path records device
  XACT and skips host hgemv2).

**Round-9 decode optimization (same date):**

* **Single-token GDN recurrence template** (`PF_GDN_SINGLE`, profile
  `decode.gdn_single`, default 1): runtime `n_real` loop prevented a
  straight-line schedule; `gdn_f4_shared_kernel<C,8,PRECOMP,SINGLE>` for
  `n_rows=1,row0=0,nreal=1,tpb=1` keeps the exact dot4/sg_sum/fma4 order and
  makes `head_dim` constexpr 128.  Probe recurrence 39.4 -> 23.6 us/layer,
  3-kernel GDN 172.6 -> 151.9 us.  Full A/B depth 512 tg32: 49.5/49.3 tok/s
  default vs 46.7/46.5 with `PF_GDN_SINGLE=0`, hash `d9dad416...`; 1024:
  48.8/48.3 vs 46.3/45.9 tok/s (`0d2b...`).  Unit `test_gdn_single` compares
  scalar and both arms.
* **Coalesced SLM weight-scale staging in prequantized HC down**
  (`PF_Q4_HCDN_META`, profile `decode.hcdn_meta`): g-major f16 scales were
  strided; staging 8 x 256 f16 coalesced into 4 KiB SLM gave 15.62 -> 13.11
  us/call, exact group sum and reduction order.  Full decode ~0.1-0.2 ms per
  step win (49.5/49.3 vs 49.3/49.0 tok/s at 512; 48.8/48.3 vs 48.5/48.1 at
  1024), hash unchanged.
* Rejected in this scope: HC up xor reduction (same speed, changed bits); HC up
  channel prefetch (probe 5.5% but full decode neutral); HC down RB4/W8 (slower);
  grouped-int8 prefetch before quantizer barrier (49.3 -> 46.3 tok/s,
  register/DRAM pressure); compile-time `ng` (neutral); GDN geometry sweeps
  (shared SLM WPW8 remains best; scalar full decode 29.9 tok/s); attention nsp
  probe (d1024 nsp80 73.91 us vs nsp64 82.04; div 50 later shipped in round 11);
  `qk_norm_rope` constexpr head_dim (12.05 -> 8.91 us, not worth
  dtype/layout doubling).

### 2.5 Round 10 (December 19–20)

* **HC inject preconversion** (`decode.hc_inj_f32`, `PF_Q4_HC_INJ_F32`, default
  1): the raw Q8_0 HC inject was ~31.8 us for two inject WGs in the fused HC
  tail while mix was ~12.6 us.  Each Q8_0 weight is expanded once on the host
  to an exact-order F32 device buffer (`fl(cl(d)*qs)`, 128 KiB/sublayer =
  5 MiB/card on 35B, freed in `q4_destroy`); `INJ_KIND=3` keeps the old
  geometry/reduction tree.  Probe `q4_hc_up_mix_inject_launch` 27.97 -> 16.10
  us/call (80 calls/token, ~0.9-1.0 ms per-step saving), bit-identical
  (`max|diff|=0`), `test_q4_graph` still `max|diff|=0`.
* **GDN/attention specialisations:** `decode.gdn_norm_spec`
  (`PF_GDN_NORM_SPEC`) makes `qk_norm_pre` compile-time (recurrence 23.4 -> 18.0
  us/layer); `decode.gdn_conv_beta_early` (`PF_Q4_GDN_BETA_EARLY`) folds
  beta/alpha onto warp 0 of the first n_heads main WGs (79.2 vs 82.3 us, grid
  exactly qkv+gate WGs); `decode.gn_gemv_spec` (`PF_Q4_GN_SPEC`) compile-time
  32x128 geometry (32.61 -> 31.81 us; compile-time `ng` was a 1-ULP mismatch so
  `ng` stays runtime); `decode.gemv_persist` (`PF_Q4_GEMV_PERSIST`) persistent
  grid for 4096..16384 grouped-int8 rows (attention qkv 65.95 -> 63.4 us).
  Final A/B: depth 512 direct 50.3/50.0 vs flags-off 49.5/49.0 tok/s; 1024
  direct 49.5/49.0 vs 48.5/48.3; graph 51.0/50.5 and 50.8/49.5 tok/s (hashes
  unchanged).
  Rejected: warp-split GEMV geometries (slower), coalesced half-group/pair-xor
  (bit-identical but slower), compile-time NG/preload, SLM scale padding,
  GDN conv instruction rewrite/SLM warp-0 epilogue, SLM norm broadcast,
  persistent GDN conv (beta tail cancels savings), recurrence geometry sweeps.
* **Decode LM-head split across GPUs** (`policy.head_split`, `PF_Q4_HEAD_SPLIT`):
  device 0 reuses lower `[0,N/2)` rows of the full int8 store; device 1
  registers the upper rows as a half store (124160 rows = 258 MiB extra for the
  35B head); `i8_grp_seg::wsc_stride` preserves device 0's full scale stride.
  The 8 KiB activation crosses pinned host staging; each card writes its logits
  half directly into host-USM `d_logits` unless the (qwen4exp-disabled) device
  greedy argmax is active.  Measured direct/graph: 512 default 51.0/50.5 vs
  split-off 49.3/48.8 tok/s; 1024 50.5/50.0 vs 48.3/48.1 tok/s; hashes
  unchanged; head remaining ~0.75-0.8 ms vs ~1.4-1.5 full.  The graph head
  phase keeps only the final HC mixer; replay/direct submits the split, syncs,
  finishes.  The split is gated to the int8 head and left untouched beside a
  native u4/k5/cb4 head store.  Later `head_u4_enabled()` changed to prefer the
  split: `PF_HEAD_U4` defaults off when the profile-declared two-GPU split is
  available, explicit values win.
* **Shared router rows-per-warp 2** (`PF_Q4_SHROUTER`): 64 WGs instead of 128,
  bit-identical; probe 22.6 -> 15.8 us/layer, full decode neutral (hidden under
  the single-WG softmax/top-k/CSR work-group).
* Rejected: splitting router softmax/top-k/CSR into three kernels (slower
  graph), iterative 8-pass top-k (+0.4 ms per cycle), WG512 router (+0.2 ms
  per cycle), router logits prefetch/vec4-SLM/loader warps (probe wins, full decode
  neutral), IQ4_XS codebook SLM LUT (negligible per-step gain), hoisted
  activation loop in fused gate/up (occupancy collapse), shared down lane-split
  (2.6% probe), shared gate/up WG512/RPW4, root head split beside u4,
  shared-down reserve/meta tuning.

### 2.6 Round 11 (December 20)

Occupancy model: A770 has 32 Xe cores, 16 vector engines/core, 8 HW threads/VE,
8 send ports; a 1024-thread WG is ~one core's thread budget.  Old grids and
new persistent grids (all bit-exact; hashes `d9dad...`/`0d2b...`):

| kernel | grid old -> new | us/layer old -> new | GB/s |
|---|---|---:|---:|
| GDN qkv+conv fused | 384x1024 -> persistent 64x1024 | 80.5 -> 77.0 | 334 -> 349 |
| GDN gated_norm+quant+ssm_out | 64x1024 | 32.6 | 274 |
| GDN recurrence C=1 | 512x256 | 19.0 | 222 |
| attention qkv 9216 rows | 288x1024 -> persistent 32x1024 | 65.4 -> 57.9 | 306 -> 346 |
| attention wo | 64x1024 | 30.9 -> 30.7 | 291 |
| qk_norm_rope f16 | 20x32 | 15.9 | — |
| attention core+combine d512 nsp48 | 768+64x1024 | 49.95 total | — |
| attention core+combine d1024 nsp80 | — | 63.16 (nsp64 66.09) | — |
| combine nsp96 staged | 64x1024 26.6 KiB SLM | 25.2 (was 57.5 unstaged) | — |

Shipped: `decode.gdn_conv_persist_wgs=64` (A770; `PF_Q4_GDN_CONV_PERSIST`,
`PF_Q4_GDN_CONV_SLOTS`), `decode.gemv_persist_wgs=32` (A770, only 4096-row+
shapes; applying it to 2048-row wo/shared-down regressed ~0.1 ms),
`attn.dec_nsp_depth_div` 64 -> 50 (nsp 48 at 512, 80 at 1024, 96 at 2048), and
combine staging up to 48 KiB SLM.  End-to-end same-session old/new (tok/s):
512 direct 54.6/54.3 -> 54.9/54.6, graph 55.6/54.9 -> 55.9/55.2; 1024 direct
54.1/53.5 -> 54.3/53.8, graph 55.2/54.1 -> 55.6/54.3.  Rejected: dedicated
f16 256-wide decode attention (slower), projected-dot/U2 attention, 2/4
query heads per warp sharing K/V (55/127 vs 41 us core), combine geometry
sweeps, persistent GDN gated_norm/ssm_out, recurrence geometry, GDN conv RB16,
fast GEMV RB16, qk_norm_rope one-WG (29.3 vs 15.9 us), and the 32-WG persistent
grid on <4096-row shapes.

### 2.7 Round 12 (December 20)

* **Cooperative HC sublayer kernel** (`decode.hc_coop`,
  `decode.hc_coop_combine`, `shape.hc_coop_wgs=32` on A770; `PF_Q4_HC_COOP`,
  `_COMBINE`, `_WGS`): fuses combine+norm+quant, down+silu and up+mix+inject
  into one persistent 32x1024 grid with device-scope barriers.  77 of 80
  sublayers use it (3 sequence/PLE/device-boundary sublayers keep the old
  path); HC launches 240 -> ~86/token at ~800 kernels/token (UR trace showed
  596 launches/token after moving some; the kernel reads xq/asa from the
  prequantized combine).  Bit-identical, hashes unchanged; time was neutral
  (d512 direct 55.9/55.6 both; graph 57.5/56.2 vs 57.1/56.2; d1024 55.9/54.9
  vs 55.2/54.9 tok/s).  The grid requires all 32 1024-thread WGs co-resident
  (A770 only; unknown/other profiles zero it); barrier slots are one per
  (layer, sublayer) with count/gen on separate lines, zeroed in `q4_alloc`;
  graph replay safe.  Phase C uses two inject WGs (16 warps each) and mix on
  the other visible warps; one inject warp/WG was 1.2-3 ms slower (cold FP32
  inject tail).  Rejected: du-only, spread inject, GRF128, ILP2.
* **Router/shared two-launch fusion** (`decode.router_fuse`, `PF_Q4_ROUTER_FUSE`,
  A770 on, others off): launch 1 = router logits + quant + shared gate dot +
  shared gate/up (105 WGs x 256); launch 2 = exact selection WG0 + shared down
  (129 WGs x 256); no cooperative grid barrier.  Bit-identical, 596 -> 554
  launches/token; final A/B d512 direct 56.2/55.9 -> 57.5/57.1 tok/s, graph
  57.5/56.2 -> 58.1/57.1; d1024 direct 55.6/55.2 -> 56.8/56.2, graph
  56.8/54.9 -> 57.8/56.2 tok/s.  Rejected: single cooperative grid-barrier launch,
  split-K router logits (reassociation), head small-kernel fusion (<0.04 ms
  anyway).
* **PLE launch work:** `decode.ple_gemv_wgs=512` persistent bit-exact BF16
  projection (probe 0.240 -> 0.201 ms; env 0/1 bit-identical in `test_q4_ple`)
  and `decode.ple_fuse` (n_tok==1 PLE gate+norm+conv one launch; probe 36.2 ->
  40.1 us device but two fewer launches, end-to-end neutral, kept).
  `PF_Q4_PLE_XACT` became the exact BF16 device projection from raw BF16 copies
  (AVX-512 host guard), replacing the old host PLE projection in the graph.
* Also explored in this era: `PF_Q4_GDN_MEGA` (three-stage GDN mega-kernel,
  bit-exact, default off: neutral/slower, resident ceiling ~128 WGs, >128
  deadlocks the barrier; `PF_Q4_GDN_MEGA_MODE=2`, `_WGS`).  The multi-row
  verify work that started at this point became §3.

### 2.8 Head / argmax notes

The in-forward device greedy argmax (`mtp_argmax_launch` after the LM head) was
disabled for qwen4exp in `arch_ops::device_argmax=false`: the copy landed in
`h_logits` as the float logit's bit pattern (~1.1e9, out of vocab) and the
host argmax was slightly faster in the measured cell (25.5 vs 25.4 tok/s at
512 depth).  The head split's greedy partial-argmax branch remains in the code
but is inactive for this architecture unless the device argmax hook is enabled
again.  `PF_Q4_ARGMAX_DEV` could not override the architecture hook.  The old
`PF_Q4_HEAD_W4` native-u4 head (1.885 -> 1.006 ms head span) was lossy (KL
0.0165 at the step-12 near tie) and stayed opt-in; `PF_HEAD_U4`
(the oneDNN native-u4 store, default on before the split) became default off
when the two-GPU int8 split is available.

## 3. MTP / NextN campaigns (35B)

### 3.1 Phase 1: host reference and the GPU draft

The 35B's bundled `blk.40` is a full-attention qwen4exp block plus
`nextn.{eh_proj,enorm,hnorm}` and its own HC head.  The draft input is
`eh_proj([enorm(emb(t_p)); hnorm(h_{p-1})])`; `hnorm` is **one** RMS over the
whole `hc*n_embd` (per-stream averaging collapsed acceptance from 62-80% to
37.5%).  The host reference draft reproduced teacher-forced acceptance ~78.6%
at ctx 512 and 62-83%/step on the Q8_0 sidecar; the trunk's Q4_K_M head was a
no-go (40-55% step-0).  `PF_Q4_MTP_DRAFT=1` binds the bundled block outside
`m.layers`; `PF_Q4_MTP_DRAFT_FILE=<sidecar.gguf>` replaces weights with the Q8_0
sidecar.  The 104 GiB file's separate NextN GGUF was never wired; its MTP gate
was NO-GO (257/416/497 ms verify vs 190/230 kill lines).

### 3.2 Draft path and request caching (2026-12-20)

The Q8_0 sidecar's 28 draft weights were once re-uploaded per request with 28
serial pageable copies (~0.9 GB, 0.40-0.95 s warm-page-cache / 4.2 s cold).
`q4_mtp_gpu_init` now uses two 8 MiB pinned staging slots overlapping host
memcpy and H2D: cold init 173-186 ms (199 ms in the later final cell); the whole
`q4_mtp_gpu_state` is cached across `generate_spec` calls in
`qwen4exp_state::q4_mtp_gpu` (key: sidecar path/geometry/device/I8GEMV; 1400.3
MiB counted in `dev_used_bytes_`, freed in `q4_destroy` before queues);
subsequent warm init zeroes the mutable ring/metadata in 0.04-0.05 ms
(`PF_Q4_MTP_CACHE=0` restores per-request init).  A key change or init failure
frees partial state and falls back to plain decode.

The draft rose from ~317 tok/s (~3.15 ms per draft step; profiled ~303 tok/s)
to ~515-538 tok/s (1.86-1.94 ms per draft step):

* split LM head reuses trunk `policy.head_split` two-card half stores with
  local `mtp_argmax_launch` and host merge (1.41-1.56 -> 0.79-0.82 ms per
  draft step, bit-identical);
* Q8_0 routed experts use `moe_actq_launch` + native-block dp4a
  (`moe_gate_up_q8_0_launch` / `moe_down_q8_0_launch`; gate/up 0.30 -> 0.08-0.09
  ms; `PF_Q4_MTP_Q8MOE=0` restores float);
* CSR became one `moe_csr_build_launch`; four `eh_proj` streams became four
  segments of one `gemv_group` (`PF_Q4_MTP_EH_FUSE=1`, bit-identical; TB=8
  padded GEMM was rejected at 0.39-0.43 vs 0.11-0.15 ms);
* residual D2H and 8 KiB cross-device staging use pinned host buffers
  asynchronously (HC head/cross-device 0.47-0.52 -> 0.11-0.13 ms per draft
  step).  Remaining phases: input 0.03-0.05, hca 0.11-0.13, attn 0.24-0.25,
  hcf 0.13 ms.  No new device-profile field (reuses `policy.head_split`).

### 3.3 Orchestration, prefill capture and draft command graph (round 3)

* **Prompt prefill capture:** the draft prefix is built from the model's own
  chunked prefill (mode-2 multiples of `kMaxT` plus mode-1 tail, CH 1024),
  capturing every prompt position's trunk HC residual from `q4b_[0].res`; the
  old per-token capture (`PF_Q4_MTP_CHUNKED_PREFILL=0`) ran at ~53 tok/s.
  29-token prompt prefill 518 -> 142 ms warm (cold first request ~215 ms), 98
  tokens 312 ms, 898 tokens 1010 ms; selftest first divergence stayed the same
  near tie (idx 19, margin 0.236 < 2; stream 26/32).
* **Trimmed draft KV commit:** `q4_mtp_gpu_commit` runs only the KV producer
  prefix (eh_proj + HC attention mixer + q/k/v + qk_norm_rope; no attention
  output/FFN/MoE/head): staging 28.0 -> 11.6 ms for 29 tokens and 0.96 -> 0.32
  ms per staged position on long prompts; acceptance unchanged.
* **Device token chain and graph:** `h_prev` stays on the draft device in
  `st.res`; new `q4_mtp_cat_launch` assembles the NextN input from pinned
  `enorm(emb(tok))` and device residual; the fixed-shape draft block is
  recorded once per attention split count as a SYCL command graph
  (`PF_Q4_MTP_CHAIN`, `PF_Q4_MTP_CHAIN_GRAPH`, default on) with pinned pos/token
  and a stable descriptor ring; capture failure falls back to direct
  device-input launches.  Shared-machine CPU A/B: graph draft 8.53 vs legacy
  11.27 ms per 4-step draft cycle (k=4); quiet 0.2-0.5 ms per cycle, hash
  identical.  Residual stage 0.33 -> 0.06 ms per cycle; verify split head
  overlapped dev0 stage/quantize/rows with dev1 hout copy (VTIME head 1.55 ->
  1.45 ms); first greedy token uses
  `fetch_greedy_argmax(0)` avoiding the 993 KB D2H (run_head stays when
  first_logits/PF_DUMP_Q4LOG is requested).
* **Important bug:** graph replay does not inherit the prior queue copy's
  dependency; the residual H2D seed before replay must be waited (`ev1.wait()`
  plus pre-loop seed).  Without that, 400-token graph and direct streams
  diverged at a near tie (`ec225f...` vs `eca1b0...`); after the wait both
  matched (`eca1b0...`, 512 both `b5e80c...`).

### 3.4 Draft grouped-int8 and draft fusions (round 4, 2026-12-21)

The Q8_0 sidecar's dense matrices (`wq/wk/wv/wo`, shared expert gate/up/down,
HC down/up, `eh_proj`, `hc_head` down/up) now upload as grouped-int8 planes
(`w8` row-major int8 + g-major f16 `wsc`; Q8_0 bytes copied losslessly, only
the activation is quantized per 32-group; `PF_Q4_MTP_I8GEMV=1`).  Routed
experts stay raw Q8_0.  With the planes: eh_proj uses
`moe_actq_launch` + `i8_grp_gemv_rows_multi_launch` (M=4 reads weights once),
q/k/v one 3-segment fast launch, shared gate+up one 2-segment launch.  Shipped
fusions: router/shared group (`PF_Q4_MTP_ROUTER_FUSE=1`), HC
combine+norm+down+silu via `q4_hc_combine_down_launch` with ping-pong residual
and up+mix+inject via `q4_hc_up_mix_inject_launch` (`PF_Q4_MTP_HC_FUSE=1`),
and pipelined pinned cat/step_info prompt staging (`PF_Q4_MTP_COMMIT_PIPE=1`)
without a per-token drain.  Draft-cycle k=4 went 7.30-8.30 -> 6.57-7.71 ms
per cycle (-7 to -10%); staging 29 tokens 11.7 -> 7.4-7.6 ms; verify unchanged
~31 ms.  The 512-token greedy stream branched at a near tie (old hash
`e5f250b4...` mean_acc 2.50 vs new `b5e80ceb...` mean_acc 2.04; 512-token
decode 73.0 vs 81.4 tok/s at the different branches despite a faster cycle;
128-token cell total improved 2002.6 -> 1964.2 ms wall, 63.9 -> 65.2 tok/s
end-to-end).  A
new batched fast rows GEMV (RB=32 SLM activation tile, R=1/2/4 reuse) was
built, unit-tested bit-identical to rows_multi, and rejected: verify head
VHEAD gemm 1.13 -> 1.25 ms at R=1 and 6.1 ms at R=2 (register pressure),
neutral on draft eh; reverted.  Fallback knobs `CHAIN=0`, `CHAIN_GRAPH=0`,
`HC_FUSE=0`, `ROUTER_FUSE=0`, `COMMIT_PIPE=0`, `I8GEMV=0` all behaved; k=8
with `PF_Q4_MTP_CACHE=0` ran; no new device-profile fields.

**MTP verify buffer memory (round 4):** the verify/rollback buffers
(`q4_verify_hist_`, `q4_verify_qsave_`, snapshots, verify-head staging) are now
allocated lazily in `mtp_verify_ensure()` for the request's `k+1` rows and grown
on demand without evicting cached weights/KV.  At k=4 the verify region was
328.1 -> 265.3 MiB and total draft state 1470.2 -> ~1209.2 MiB (-17.8%) at
that stage; final measurements later put total draft at 1143-1151 MiB at k=4
(verify 265.3 MiB) and 1470.2 MiB at k=8.  A k=4 -> k=8 growth re-ensured in
5.8 ms in-process without reloading weights.  Streams bit-identical (128 hash
`a2466828d6e0942b`, 400 `eca1b0e1682031b6`), selftest/statecmp/k=8 unchanged,
cycle times unchanged.  Pinned verify host staging shrank 72 -> 40 KiB at k=4.
Host CPU prompt staging commit 0.33 -> 0.18 ms per commit on the host;
graph nodes ~35 -> ~23 launches; weight allocations 28 -> 42 (same bytes, grouped-int8 planes split per
tensor).  Earlier fixed 9-row buffers at k=4 held 328.1 MiB; the N-1 GDN
snapshot row trim saved 32.93 MB/card (65.86 MB / 62.8 MiB total on the 35B
split), and verify-only `gdn_bg`/`vfy_xq`/`vfy_asa` sized 9 rows instead of
`kMaxT=32` saved 0.21 MB across two cards.

### 3.5 Verify forward rounds (rounds 13–14 and follow-ups)

* **Round 13 (2026-12-20):** verify `q4_forward(2,n,false)` quantizes with
  `do_split=true` so `dnnl_gemm::gemm` selects native `nat_gemm` fmt3 for M=2..9
  instead of oneDNN `jit:gemm`; GDN/attention projections share activation
  quantization via `gemv_many`; shared expert same; `conv_l2`/`gated_norm` use
  `n_tok`; verify reuses decode `partials_dec` ring (`max(4,ceil(keys/32))`,
  `PF_Q4_MTP_ATTN_NSP`); CSR one launch; full-resident host wait after router
  skipped; last token GDN snapshot skipped.  HC down got
  `q4_hc_down_quant_rows_launch` (256-thread WG per column, thread per 32-group,
  weight row shared across M rows, fused post-silu); HC inject uses exact F32
  plane + fused inject+mix (mix 3.7 -> 1.3 ms); device PLE epilogue
  (`PF_Q4_PLE_VERIFY=0` host); `q4_mtp_verify` passes `with_head=false` and runs
  the per-row head itself.  Measured (sidecar, depth ~40): verify forward
  70.1 -> 36.0 ms; k=4 end-to-end 14.6 -> 40.3 tok/s; VBENCH n=2/3/5/7 =
  27.4/30.4/36.0/41.8 ms; selftest same near tie idx 19.
* **Round 14 (2026-12-20):** fused GDN/attention verify kernels
  (`q4_verify.cpp`, `PF_Q4_VERIFY_FUSE=1`; =0 keeps round-13 path):
  `q4_verify_i8_gemv_launch` (SG8/C=2/TX=512, 128 columns/WG, activation reused
  for two columns, signed dp4a, same fp order as nat_gemm; SG32 persistent
  form behind `PF_Q4_VERIFY_C2=0`/`_MIN_ROWS` for narrow shapes);
  `q4_gdn_verify_pre_launch` (four GDN projections + causal conv epilogue + q/k
  L2 norm + conv-window shift + 32-boundary snapshot + qsave + beta/alpha
  precompute in 128-row WGs); `gdn_verify_recur_launch` (M-step recurrence from
  precomputed coeffs, no per-warp transcendentals; fixed
  `conv_state_update_launch` two-token oldest-tap fallback to read row 1);
  `q4_gdn_norm_quant_gemv_rows_launch` (per-head norm/quant to `vfy_xq/vfy_asa`
  + 64x1024 grouped-int8 `ssm_out` staging padded tile in SLM).  Measured
  VBENCH n=5 35.78 -> 33.36 ms (-6.8%); k=4 128 tokens 56.2 -> 57.3 tok/s,
  cycle 37.26 -> 35.06 ms; k=1/2/6 42.7/50.5/45.0 -> 47.2/53.4/47.4 tok/s.
  Selftest first divergence same idx 19 near tie (0.310-0.370),
  snapshots unchanged; unit `test_kernel_units_native` M=5/M=2, C2
  bit-exact vs nat_gemm, norm+ssm_out bit-exact.  Rejected: SG32 wide shapes,
  C2 for N=2048 ssm_out, NSP override.
* **Round-2 verify routed experts + k=8:** buffers raised to
  `kMaxVerifyRows=9` so k=8 (n=9) runs (40.8 tok/s at 128 tokens; k=4 still
  best 57.0 tok/s warm / 52.6 tok/s cold including 162.7 ms sidecar init).
  Verify routes
  ~40 pairs to ~20.25 unique experts/layer (55.6% single-pair).  Multi-pair
  down uses two-row HLOAD case 62 (`moe.cfg_dec_multi=62`), exact active-row
  branches, trailing single pair takes M=1 body; Q5_K gate/up uses FUSE=2
  superblock hoist (`moe.guq5_hload=1`).  Paired verify forward 35.82-35.96 ->
  34.74-34.75 ms; routed ablation ~11.4 -> ~10.3 ms; cycle 45.56 -> 44.52
  (verify 37.40 -> 36.30, draft 7.70, roll 0.22, resid 0.30); selftest/statecmp
  identical (idx 19 near tie margin 0.301, stream 26/32).  Rejected: row_gemv
  down/gate-up for verify (35.8 -> 62 ms; Xe2 shape), CSR-grouped u4 gate/up
  WG reuse (35.6 -> 36.8; duplicate reads already coalesce in L1/L2),
  fused gate+up per warp (spills, 35.8 -> 44.7), precomputed `xs` zero-point
  (36.0 -> 36.7), M=4 HLOAD case 63 (35.3 vs 34.5), down-int8 bank (0 layers
  built under full residency; 42.2 GiB does not fit).
* **Verify head + cycle orchestration (round 13 follow-up):** shared int8 LM
  head read once for all k+1 rows via `i8_grp_gemv_rows_multi_launch`
  (bit-identical per row; `PF_Q4_MTP_HEAD_BATCH=0` per-row loop); when decode
  head split is live, dev0 lower half + dev1 upper half in parallel with local
  partial argmax merged on host (`PF_Q4_MTP_HEAD_SPLIT=0` single-card); trunk
  HC head batched across rows (down GEMV per-row raw); one `mtp_argmax_launch`
  call and one D2H copy for all n rows (`PF_Q4_MTP_ARGMAX_BATCH=0`); rollback
  merges contiguous conv-window copies and drops trailing `sync_all`.  Measured
  head 7.7-8.0 -> 1.45 ms split / 2.36 single-card; save 0.35 -> 0.16 ms;
  streams/selftest/statecmp identical.
* **Verify router (round 4 2026-12-21):** `PF_Q4_VERIFY_RTQ` folds verify
  `moe_actq_launch` quant into `moe_router_logits` (exact arithmetic) and uses
  expert-major multi-token logits grid (`e*n_tok+t`, bit-identical).  VBENCH
  n=5 29.42/29.43 -> 29.14/29.16 ms (-0.9%); k=4 512 tokens 80.9 -> 81.5
  tok/s; selftest/statecmp identical (near tie idx22 margin 0.131).  Rejected:
  grouped M=2 verify gate/up (spills >128 GRF, 57-62 ms), 16-lane-half split
  (neutral/slower), one-warp/expert multi-token logits (31.8 ms, underfill).
* **Verify GDN/attention SG=16 (round 4, 2026-12-21):** `decode.verify_sg`
  (A770 16, Iris Xe/Arc 140V/unknown 8, INHERITED; `PF_Q4_VERIFY_SG`) splits
  each 32-value group across a lane pair (16 B each), halves WG column block
  (wo 2048 rows: 16->32 WGs) and doubles resident warps; GDN pre uses SG16
  TX=1024 (same 128-row WG/64 subgroups) with the SG8 8-lane RMS partition via
  two half-zeroed `reduce_over_group`.  Bit-identical to SG8 (same integer dot,
  group order, 8-lane tree; `q4_verify_gemv SG16==SG8` passes; hashes match).
  Interleaved A/B: gdn_pre 93.63 -> 86.19 us/layer, qkv 76.45 -> 73.01, wo
  49.99 -> 41.40 (0.34 ms per forward saving); 512 k=4 81.2/81.2 -> 81.7/82.0 tok/s
  (verify 31.31/31.36 -> 30.97/30.97 ms, hash `e5f250b4...`, acc 2.50);
  128 clean pair 63.5 -> 64.3 tok/s (verify 31.19 -> 30.66 ms, hash `a246...`);
  selftest/STATECMP identical.  ssm_out row stays SG32 (SG16 not bit-exact,
  removed).  Rejected: verify attention split-count schedule (changed fp split
  order, 512 k4 hash `4b071d...`, 65.1 vs 81.1 tok/s; old floor-4/32 kept),
  fused verify attention (61.8 vs 41.5+19.8=61.3 us at d160 nsp16; removed),
  float4 recurrence state layout (neutral), C=1 SG16 wo/ssm_out (neutral),
  hand-rolled 8-lane pre-norm shuffle (1 ulp diff, replaced by builtin).
* **Verify attention:** partials ring reused with depth-scheduled split
  `max(4,ceil(max_nkv/32))`; fused verify attention was rejected (above;
  80-WG tail cancels launch/partials saving).
* **Later memory trim:** verify hist rows 9 -> 8 (only rows 0..n-2 written;
  rollback reads j<k<=n-1) saved 32.93 MB/card (65.86 MB / 62.8 MiB total on
  35B split), MTP init log 1470.0 -> 1407.2 MiB; verify-only gdn_bg/vfy_xq/
  vfy_asa at 9 rows not kMaxT=32 saved 0.21 MB; hashes unchanged (512 k4
  `e5f250b4...`, k8 smoke ok).  Sizing hist/qsave/head rows to the resolved
  k+1 later (round 5/6) gave verify 265.3 MiB at k=4 and draft 1143-1151 MiB.

### 3.6 Long-context MTP (rounds 5–6, 2026-12-21)

At long depth verify must use the same sparse QSA attention as plain decode
(dense attention diverges from the reference above 2048 keys and its prefill is
quadratic: 16k dense MTP prefill 36.3 s vs QSA 26.3 s).  Three fixes:

1. `pc_active=1` for the verify snapshot made `qsa_attention` reject the device
   selector and run the per-layer host `qsa_idx_sync_host` + host selector:
   16k QSA verify was 89 ms and total decode 30.4 tok/s.  Allowing `pc_active`
   when `inf->mtp_dt` cut verify to 47.7 ms and raised cycle-token throughput to
   56.5 tok/s (1.33x plain cycles at 42.4 tok/s).  Below the selector budget
   (`need=false`)
   verify still runs the device update-only path so indexer state stays
   consistent.  `q4_mtp_generate` uses dense MTP when
   `prompt+max_tokens+k+4 <= idx_top_k` and QSA above; `PF_Q4_MTP_QSA=1/0` and
   `PF_Q4_NOQSA=1` force; staged pool or missing device selector falls back
   plain with one log line.  The old main setting `PF_Q4_NOQSA=1` for `--mtp`
   was removed, and `q4_alloc` no longer disables QSA for `mtp_on`.
2. **QSA ring rollback:** verify writes `k+1` rows at `pos0..pos0+k`; with
   kp=4 the last kp rows overwrite every ring slot including accepted row 0, so
   rejected keys corrupted the next pool completion (k=6 acceptance collapsed
   and hashes diverged).  `qsa_attention` now snapshots each attention layer's
   pre-verify ring and raw keys of the verify rows (~42 KB total); on partial
   accept `qsa_mtp_verify_rollback(j+1)` restores the pre-ring and re-applies
   accepted rows with `qsa_idx_update_batch_launch`; pools completed only by
   rejected rows are recomputed by the next verify before selection.
   `PF_Q4_MTP_SELFTEST` saves/restores the whole QSA slot state (host cache +
   device ring/pool) around its plain reference, which previously advanced the
   indexer past the prompt.
3. `i8_grp_gemv_rows_multi` NS>=3 segment scan compared `seg_v[t]` instead of
   the current segment, so segment-0 rows past `seg1.n_rows` fell into segment
   2 (the 3-segment q/k/v call read v weights for q rows); fixed to `seg_v[si]`,
   pinned by an NS=3 unit case.

**Round 5 batched staging (8 positions, later 16):** `PF_Q4_MTP_COMMIT_BATCH=8`
committed 8 prompt positions through the M-row verify kernels (q/k/v M=8
3-segment; eh_proj 2-token groups; HC norm/down/up-mix).  Weight streams
~30 MB/token -> ~7 MB/token; 4096-prompt stage 732 -> 221 ms (3.3x); 64k stage
3.55 s (single-token extrapolation ~11.7 s).  Draft KV differed only at fp
accumulation ulps (target verify unchanged; k=4 acceptance/hash identical at
4k).  Rejected: `rows_multi` for wide q/k/v (L2 activation re-read bound,
497 ms vs 221 ms stage), host-selector QSA verify at long depth (89 ms at 16k),
dense MTP beyond 2048 (wrong reference and quadratic prefill).

**Round 5 measured (128 tokens unless noted, corpus prompt):** plain decode
55.8/45.7/42.3/37.4 tok/s at depth 512/4k/16k/64k; MTP k=4 cycles
42.6/56.4/57.7/62.4 ms, verify 33.2/46.7/47.7/48.9 ms; acceptance prompt-
dependent (0.64-2.5 mean).  16k k4 cycle-token throughput 56.5 vs plain 42.4
tok/s (1.33x) and 64k 50.8 vs 37.3 tok/s (1.36x), but stage+init at 128 tokens
made total MTP decode slower than plain (stage 0.88 s at 16k, 3.55 s at 64k;
break-even ~150 tokens at 16k and ~500 at 64k).  The old 64k cell needed
`PF_Q4_MTP_CAP=70000` (default 65536 fell back plain); draft memory at k=4 was
1142.0 MiB at 512
(base 876.7 + verify 265.3), 1149.1 at 4k, 1173.1 at 16k, 1269.3 at 64k.
Selftests: 512 dense k4 first diff idx10 margin 0.219; 4096 QSA k2/4/6 first
diff idx4 margins 0.083/0.040/0.057 (k4/k6 hash `5a67f552...`); 16384 QSA k4
32/32 exact; 1900 dense-auto and forced-QSA update-only 32/32 exact
(`a123be72...`); `test_q4exp_mtp_accept` 137/239 = 57.3%.

**Round 6 (final staging shape):** `PF_Q4_MTP_COMMIT_BATCH` default 16
(`PF_Q4_MTP_BIG_BATCH=0` caps 8); M-row verify kernels gained M=16
(`q4_verify_i8_gemv_launch` C2 SG8/SG16, `q4_hc_down_quant_rows_launch`,
`q4_hc_up_mix_verify_launch`).  `PF_Q4_MTP_EH_SHARED=1` stages compact
`[T][n_embd] enorm + [T*hc][n_embd] hnorm*hprev` (40 KB/token vs 64);
`q4_mtp_eh_quant_launch` matches `qv_quant_rows_sg` (`lmax/127`, zero-group
scale 1, `inv=1/sc`, not `moe_actq_launch`'s 127/max); `q4_mtp_eh_batch_launch`
reproduces the SG16/C=2 verify GEMV order (512-thread WG, 64 columns,
8-row/2-token row group, four 32-group K chunks in 8 KB SLM, `acc +=
sa*(scw*qd)`).  Bit-identical to the old per-2-token commit (unit T=1/2/5/8/16
vs materialized cat rows `max|diff|=0`; 512 k4 `f37e9820c9f65260` acc 1.12;
4k `cdfd62ac8e2c9b32` acc 1.67; 16k acc 2.33).  Stage 512 24.2 ms (old 30.2),
4k 205.9 (old 220-226), 16k clean 735.4 (loaded 974.7; old 882), 64k 2983.4
(old 3545, 1.19x).  Host prep 5.9-7.7 ms/512 (deq 1.1-1.5, norm 1.1-1.4,
rms 2.6-3.1 with 4-way double, fill 1.0-1.7) and enqueue halved by T=16.
`PF_Q4_MTP_CAP` default became 0 (dynamic): `mtp_ring_ensure` keeps cached
weights, grows only K/V + identity table for `prompt+generation+k+8`
positions (~2 KB/position; cache key no longer contains cap; growth waits
queue, frees graphs with old pointers, updates accounting, old ring kept on
failure).  64k+128 runs (65676 positions, 1005.8 MiB); explicit `PF_Q4_MTP_CAP=500`
with 512 depth logs and falls back plain.  Rejected: high-occupancy compact
eh in rows_multi order (512 stage 16.6 ms but 4k acceptance 1.67 -> 1.42,
decode 41.7 vs 43.5 tok/s), exact MROW=16 variant (29 spills, no p2 win),
`PF_Q4_MTP_PIN_CAP=1` (4k cap 34 -> 99 ms), adaptive k (4k k1/2/4/6 decode
40.2/41.1/43.5/39.9 tok/s; k=4 remains best).  Final cells later in
PERFORMANCE: short context k=4 64.35 tok/s at 128 tokens (plain 50.4), 80.31
tok/s at 512 (1.51x), long-context 4k/16k 128 tokens decode incl stage/init
41.0/34.7 tok/s, cycle-token 48.1/47.6 tok/s; verify buffers 265.3 MiB at
k=4 and total draft 1143-1151 MiB.

## 4. Long-context decode and prefill QSA rounds (2026-12-21)

### 4.1 Sparse prefill direct-selection attention

`qsa_attn_direct_launch` replaced per-wave compact gather for f16/i8.  At the
16k shape (T=8, nsp=32, 2051 keys, 128 waves): f16 gather 33.1 + classic attn
29.4 + combine 4.7 = 67.2 -> direct 22.7 + combine 4.7 = 27.4 ms/attention
layer; i8 56.8 -> 35.1 ms.  `qsa_attn_direct_launch` resolves each selected
key through `dsel`/`src_table` inside the attention warp (same classic
arithmetic/split order, `max|diff|=0` vs gather + `attn_launch` in
`test_kernel_units_moe_qsa`); i4 keeps gather; `PF_QSA_DIRECT=0` restores.
`bench_long` (2x A770 AOT `acm-g10`, oneDNN 2026.1, 35B Q4_K_M, map
`0-19:gpu.0,20-39:gpu.1`, `PF_PREFIX_CACHE=0 PF_MOE_DOWN_I8=0`, depth=prompt,
tg32): prefill 512 564.3 tok/s (baseline 570), 4k 732 -> 835.3, 16k 657.5 ->
816.9, 64k 643.0 -> 735.3 (same-session A/B, hash `4675731e8260d98c` both),
128k 518.5 -> 575.2; decode untouched then (54.9/43.1/42.2/42.7/36.9 tok/s at
512/4k/16k/64k/128k).
Probe rejections: oneDNN XMX per row (489 ms/layer i8), HPG-shared SLM
(2x slower), multi-head-per-warp (register spill), packed multi-warp WGs,
nsp 24/40/48 (32 optimum), unroll, lane-0 exp broadcast (25.5 vs 22.6 ms).

### 4.2 Long-context decode round 1

QSA sparse decode selector/attention and the decode graph were reworked:
`qsa_score_launch` reads each pool row once for all 4 heads with half8 loads
in original k order (bit-identical; 0.13-0.15 ms/layer at 4k/32k pools,
1.25 ms at 131k beyond L2 -> 0.018/0.028/0.115); `qsa_topk_launch` single WG
1024 with early exit when a bucket holds the last rank-1 key (4k/32k/131k
pools 0.043/0.113/0.373 ms vs parallel 0.132/0.134/0.166; profile
`attn.qsa_topk_single_max_pools`, A770 32768 = 128k); `qsa_idx_update_launch`
parallel kp boundary average/norm/RoPE (0.079 -> 0.011 ms, same order); fused
scratch `step_info` write into `qsa_gather_launch`; `attn.qsa_dec_nsp` = 96 on
A770 (0 = legacy `dec_splits`; `PF_QSA_DEC_NSP`).  Sparse decode graph
(`PF_Q4_DEC_GRAPH_SPARSE`, default on) passes per-device `qsa_dyn_info`
(pos/n_vis/n_pool/n_top/n_sel/kp) via graph H2D copy node and fixed grids
(`n_pool + max(n_pool/16, 64)`), dropped/re-recorded on cap growth, slot
change, sparse/dense regime change or `qsa_reset_slot`; host-selector sparse
path is not graphable.  `policy.qsa_sel_dev_depth` moved 16384 -> 8192 (quiet
A/B: 8k host 45.2 vs device+graph 48.1 tok/s, steady 48.8 -> 51.5; 16k direct
40.7 vs graph 47.4 tok/s; 4k host ~0.8 ms per step faster).  Staged prefill
(`pf_staged`, 128k+) handoff skips pool conversion/H2D via
`idx_slot_dev::pool_synced`, sending only kp ring (removes 84 MB H2D and 42M
conversions at 128k; 128k 39.2 -> 45.5 tok/s).  Final cells (32 tokens, quiet):
depth 512/4k/16k/64k/128k decode 55.9/48.1/47.8/46.5/45.5 tok/s vs baseline
55.9/45.0/42.7/42.7/37.5; prefill 572.3/730.6/657.0/645.1/518.4 tok/s
unchanged; hashes match.  Rejected:
`qsa_score_rows` (not bit-identical maxd 1.5e-5, slower >8k pools), indexer
SLM x-staging/WG grouping (0.072-0.073 vs 0.067 ms/layer), single-WG top-k
without early exit/WG 256/512/1024 (0.097/0.092/0.085 vs 0.043 at 4k),
`qsa_idx_update` first form wrote only rope half (unit caught dims
n_rot..id; fixed to write non-rotated tail too), lowering selector depth to
4096 (within noise, host still wins).

### 4.3 Long-context decode round 2

* `qsa_attn_direct_launch` now serves decode (`qsa_devattn_run` host-selected
  and `qsa_devattn_run_dev` graph): optional `dyn`, `info` (fills scratch
  step_info from warp 0), `fixed_count`; partials bit-identical (`max|diff|=0`
  f16/i8).  Probe per layer f16 gather 0.072 + attn 0.058 + combine 0.025 =
  0.156 -> direct 0.058 + combine 0.025 = 0.083; i8 0.144 -> 0.099.  `=0`
  restores gather+attn.
* Indexer q_norm+RoPE one WG per head (id threads), RMS serial in host j order
  on lane 0, sin/cos pairs parallel: indexer 0.070 -> 0.039 ms/layer.
* Top-k normalises per-warp 256-bin histograms (<=32 KiB SLM at WG1024), early
  exit on `acc==rem` (strictly subsumes single-key bucket), and fuses
  gather-to-SLM + 512-bitonic-sort + sel expansion; identity selection is a
  single-kernel fill.  Real-score probe np 4096/16384/32768: 0.0609/0.0929/
  0.1606 -> 0.0540/0.0672/0.0868 ms/layer.
* Lazy QSA scratch: `qsa_compact_ensure` allocates compact gather pool only on
  i4/mixed/bf16/f32 or `PF_QSA_DIRECT=0` fallback; `qsa_devattn_hsel_ensure`
  allocates per-layer prefill `hsel/hcnt` (8.13 MiB/layer, 81.3 MiB for 10
  attention layers) only on host-selector prefill fallback; decode non-early
  uses `dsel_stage`.  `PF_MEM_REPORT` at 512: dev0 12404 -> 12371 MB, dev1
  12275 -> 12242 MB (-66 MB total).  16k paired A/B: 46.7 -> 49.0-49.3 tok/s
  (-5% latency); 512 55.2-55.6 tok/s unchanged; 4k ~49.0-50.5 tok/s; 64k
  46.7 tok/s; 128k 45.7 tok/s on a slower-window run.

Pre-existing risk noted then: dense decode graph's deferred QSA update only ran
on the first replay token, leaving the host pool stale if a <2048 prompt
generated past 2048 in graph mode.  Fixed at 207a925: dense replay prologue now
reactivates pending entries and refreshes pos/slot (`qsa_flush` clears once per
step).  Tests `test_qsa_dyn` bit-exact dyn vs scalar + fused sinfo, exact-tie
top-k; decode_vs_prefill 8/8 with graph off and sparse graph 2064 with
`PF_QSA_SEL_DEV=1`; multi-case 35B graph crash in `urEnqueueCommandBufferExp`
reproduced on baseline binary (pre-existing test config issue).

### 4.4 Long-context prefill round 2 (2026-12-21)

Routed prefill expert kernels were ~32% of a 1024-token chunk.  Shipped:

* raw Q5_K gate/up/down DP4A (`moe_q5_dp4a.cpp`, `moe.q5_dp4a=1`, BM64 BN128;
  env `PF_MOE_Q5_DP4A`/`_BM`/`_BN`) replaces fp32-SLM tiled GEMM for type 13:
  gate+up 77.8 -> 55.1, down 13 99.2 -> 80.1 ms/chunk;
* raw Q6_K down DP4A (`moe_q6_dp4a.cpp`, `moe.q6_dp4a=1`, same tiles):
  down 14 34.1 -> 25.2 ms/chunk; **210-byte Q6_K block rows are only 2-byte
  aligned**, `q6_load16` assembles 16-byte slices from 2-byte loads (a
  `vload<uint4>` read wrong bytes for all 48 oracle rows);
* fused u4/cb4 gate+up prefill (`moe_grp_u4_fused_launch`, `moe.u4_fuse=1`,
  `PF_MOE_U4_FUSE`; narrow BM32/BN64/TC2 only): activation and both planes
  staged once, gate then up, writes silu(gate)*up; bit-identical to two-launch
  (0 diff for 6144 outputs; prefill logits identical A/B at 4k); u4/cb4 198.7
  -> 142.1 ms/chunk.

Combined expert kernel time 409.8 -> 302.5 ms/chunk (-26%); wall prefill 4k
827.7 -> 910.2 tok/s, 16k 817.9 -> 891.3, 64k 740.8 -> 799.7, 128k 586.4 ->
622.7 (earlier quiet window; final-code table in PERFORMANCE gives 895.8/
863.8/740.0/583.1 tok/s and decode 56.5/49.8/49.5/47.6/46.9 tok/s at
512/4k/16k/64k/128k).  Q5/Q6 fp order changed (4k prefill logits cos 0.9937 /
RMS 0.38 vs fp32-SLM; top-1 and 32-token hashes unchanged); accepted on the
near-tie contract.  Rejected: Q5 BM32 (slower), BN64 (between), BN256 (worse
by 5-8%); two-launch u4 BM64/BN128 (already slower than BM32/BN64 and would
not remove activation staging); u4 fusion BN128 (register/SLM pressure, 41 KB
SLM not attempted after BM32/BN64 win); raw grouped down/gate (neutral-to-
slower); fp32 tiled path superseded for type 13/14.

### 4.5 Remaining dead ends and superseded claims

The current document does not repeat these; they are archived here so they are
not retried by accident:

* **104 GiB:** full host mirror (14.1 s prefill / 5.6 tok/s decode vs bank
  11.4/9.6 s prefill and 10.7 tok/s decode), host-spill split (never converged;
  routing is a discrete function), whole-layer bank (45.5 s), bigger banks /
  parallel staging / LFU / preloaded slot map, CPU-miss path (1.49x slower,
  divergence), old `PF_Q4_BANK_Q5K` off (layer 2 was a loss at 9.3 vs 10.7
  tok/s before the 35B full-residency/predicate work; later enabled for Q5_K
  gate/up of the 35B), old `NPB=8` (NPB=1 is default), `PF_Q4_Q5SB` panel
  repack (bit-exact but 0.1797 -> 0.2073 ms/layer), shared expert raw GEMV
  (1.3-1.8 ms per decode step slower; K=640 down fell to 33 GiB/s), router
  split/merge/retire-mask/rank scan/K-split, duplicate/extra engram
  cache/prefault (hit ~= cap/rows; gather 0.075 ms; 26.8 GiB prefault not
  worth it).
* **QSA:** host K/V mirror (`PF_QSA_F16MIR`, `PF_QSA_COPYQ`, `PF_QSA_F16RND`
  removed), pooled main K/V (`PF_QSA_POOL` and `qsa_pool_store_launch`
  removed because it lost request facts), device selector originally default
  off because of expert contention, score-rows variant (not bit-identical),
  indexer SLM x-staging/WG grouping, `qsa_idx_update` partial-write form,
  4096 selector crossover, top-k variants without early exit, 16-row staged
  tile (later 8), XMX per-row, multi-head-per-warp, packed WGs, non-32 nsp,
  unroll, lane-0 exp broadcast.
* **Decode/verify:** HC up xor reduction (changed bits), HC up prefetch
  (neutral), HC down geometry sweeps, compile-time `ng` (neutral/1-ULP),
  grouped-int8 prefetch, warp-split GEMV geometries, dedicated f16 decode
  attention, projected dot/U2 attention, HPG grouping, combine geometry,
  persistent gated_norm/ssm_out, qk_norm_rope one-WG, attention qkv+qk_norm
  fusion (structural GEMV serialization), combine+wo (2.4x slower), router
  split/WG512/prefetch, shared down lane-split, shared gate+up WG512/RPW4,
  head small-kernel fusion, u4 head split beside native u4, row_gemv verify
  experts, CSR-grouped u4 verify, fused gate+up verify, precomputed xs,
  M=4 HLOAD case 63, down-int8 bank on 35B, verify attention split-count
  schedule, fused verify attention, float4 recurrence layout, C=1 SG16
  wo/ssm_out, hand-rolled pre-norm shuffle, verify grouped M=2 gate/up,
  one-warp/expert multi-token router logits, new batched fast rows GEMV
  (RB=32), and all MTP staging variants noted in §3.6.
* **Superseded statements/values:** `rep.raw_gemv_decode=true` / raw Q8_0
  dense decode for qwen4exp (current: `dnnl_int8=true`,
  `raw_gemv_decode=false`; raw copy cost ~2.4 GiB and blocked residency);
  default `PF_Q4_BANK_Q5K` off and `tail-skip 7`; QSA device selector default
  off / `qsa_sel_dev_depth=16384`; MTP "needs dense attention" / 104 GiB
  "MTP no-go" applied to the 35B (the 35B has a separate model-owned path;
  the 104 GiB separate NextN GGUF still has no loader); old profile rationale
  references to pooled main K/V, `17500 MB` as a fixed config and raw GGUF
  decode; old performance cells (~22-26 tok/s decode, 55 tok/s prefill)
  predating the December rounds; old graph regression (~14-22 tok/s,
  phase-local attention index bug) and `PF_Q4_ARGMAX_DEV`/device-argmax claims
  (the qwen4exp architecture row disables it, host argmax is current); old
  `PF_Q4_HEAD_W4` default/quality claims (opt-in lossy, not default);
  old `PF_Q4_MTP_CAP=65536` default (now 0/dynamic); old 1470 MiB draft
  memory at k=4 (now 1143-1151 MiB with lazy k+1 verify buffers and n-1
  snapshots); old `PF_Q4_PIN_FREE`, `PF_Q4_MTP_CAP` in cache key, and old
  pre-round 6 8-position staging; old `qsa` notes claiming host attention on
  all non-f16/non-256 paths (device direct path covers head_dim 256 f16/i8
  for prefill and decode; i4/mixed fall back).
* **Arc 140V (Lunar Lake) experiments:** the same 35B file on a 31.8 GiB
  shared-memory iGPU uses the raw expert bank with `moe.dpas_expert=1` (Q4_K
  and IQ4_XS; Q5_K stays tiled), full residency 40/40; the u4 gate/up bank
  hangs SYCL-graph replay and is slower there (~190.8 tok/s prefill, ~13.9
  tok/s decode vs raw 388.8 tok/s prefill / ~19.2 tok/s decode).  Profile
  records `trust_free_mem=0`,
  `ple_device=0`, `desc_ring=0`, `u4_bank=0`; PLE/engram stays on SSD with
  `--engram-ram-mb 0` (`PF_Q4_PLE_THREADS=16`, `posix_fadvise(DONTNEED)`;
  PLE block 59-62 ms/512 tokens at 16 threads vs 486 ms serial mmap faults);
  `PF_Q4_STREAM_SRC`/`PF_Q4_FREE_FILLED` avoid double-holding source and
  device.  One process per boot because the driver does not return GTT after
  exit.  These cells are historical; current defaults and tables live in
  PERFORMANCE §5.4.
