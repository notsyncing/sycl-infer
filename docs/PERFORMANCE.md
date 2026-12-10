# PERFORMANCE.md — measured throughput

This is the project's throughput table: prefill and decode by context depth and by batch size,
per model and per speculative path, on one fixed piece of hardware.

Every number here carries the conditions it was taken under, because a throughput number without
its conditions is not a number: a different `PF_*` switch selects a different kernel, and the
same binary measures ~13 % apart on different days.  The tables are therefore written with the
harness, the model and the layer split in the caption, and the commands that reproduce them are
in [§8](#8-reproducing).

**Adding or changing a measurement?**  Update the table it belongs to **and** every sentence
that quotes it (the README, a design doc, a code comment) in the same change - the rule is in
[`../AGENTS.md`](../AGENTS.md#measured-results-and-dead-ends).

## 1. The measurement conditions

| | |
|---|---|
| hardware | 2 × Intel Arc A770 16 GB (DG2), i9-10940X, 247 GB host RAM |
| driver | 12.55.8, as shipped on the box |
| build | AOT Release (`-DSYCL_INFER_AOT=ON`, the device image baked for `acm-g10`), `-O2` device code |
| device profile | `arc_a770` on both cards (`PF_DEVICE_INFO=1` prints the resolved profile and its provenance) |
| KV cache | `i8` (the default); `--kv-type` not set |
| prefix cache | **off** (`PF_PREFIX_CACHE=0`) - a prefix-cache hit inside one process moves the numbers |
| weights | each model's own UD-Q4_K_M: Q4_K on the native u4 grid, Q5_K on the native 5-bit grid, IQ4_XS/IQ4_NL on the codebook grid |
| batch | the engine's own continuous batching, one sequence per row |

### The harnesses

The measurement tools live in `dev/`, which is **not part of the repository** (it is
gitignored), so they are described here rather than linked:

| harness | what it measures | command |
|---|---|---|
| `dev/bench_pf` | the **isolated prefill** of N tokens - one forward, no decode | `./dev/bench_pf <gguf> <ntok> <reps> <layer-map>` |
| `dev/bench_tg` | the **decode** at a context depth: prefill to `depth`, then `ntok` greedy steps | `./dev/bench_tg <gguf> <depth> <ntok> <reps> <layer-map>` |
| `dev/bench_conc` | **N concurrent rows** at a depth: N prefills, then N rows of batched decode | `./dev/bench_conc <gguf> <layer-map> <N> <prompt> <gen> <reps>` |
| `dev/bench_mtp` | the **MTP** path: the plain decode and the speculative decode from one engine, one load | `./dev/bench_mtp <gguf> <layer-map> <tokens> <k,k,...> <nprompt>` |

Every cell is **one process per configuration**.  A prefix-cache hit inside one process moves
the numbers (the speculative acceptance most of all), and stacking two GPU jobs on the box makes
a card drop out (`UR_RESULT_ERROR_DEVICE_LOST`), which looks exactly like a code regression.

### How to read the columns

* **depth** is the KV depth at the first decode step (the prompt plus the
  generated tokens).  The harness is called with `prompt = depth - gen`, so the
  depth is exact rather than "the prompt length".
* **pp** is the prefill rate in tokens/s: the whole prompt over the time to the
  first token.
* **tg** is the decode rate in tokens/s, **aggregate over the N rows** - N rows
  each producing one token per step is N tokens per step, so the aggregate is
  what a server would deliver to N clients.
* **ms/step** is the wall time of one batched decode step (all N rows).
* **"best" is the statistic, never the mean.**  The box drifts ~13 % over
  hours, so only cells measured in the same run may be compared with each
  other, and a single representative is not a measurement.
* **The harness's own cost is inside the timed region**: it fetches each row's
  logits and argmaxes them on the host (~0.45 ms per row).  The engine's own
  marginal row is therefore ~3.4 ms where the table shows ~3.9 ms.  The server's
  pure-greedy path uses the device argmax (`PF_GREEDY_DEV_ARGMAX=1` by default),
  so this host cost applies only to guided/penalty/bias/logprobs sampling or
  `=0`; for those requests it is a real product cost, not only a harness artefact.
* The prefill rate at a depth is *not* the rate of an isolated chunk: a prompt
  of D tokens at depth D pays the attention over its own KV, so the longer the
  prompt the lower the average.  The isolated 512-token chunk (`bench_pf`) is
  the marginal cost of one more chunk and is the number to compare against
  another build's.

### What the server actually delivers

The harnesses measure the engine; a user measures the server.  The server's cold
time-to-first-**content** token — the HTTP round trip, the chat template, the tokenization, the
lazily grown KV pool, the prefill, the LM head and the sampler — measured with a streaming chat
completion:

| prompt | 27B | 35B A3B |
|---:|---:|---:|
| 512 tokens | 1.459 s = **351 tok/s** | 0.972 s = **527 tok/s** |
| 4 096 tokens | 5.668 s = 723 tok/s | 3.849 s = 1 064 tok/s |
| 16 384 tokens | 20.243 s = 809 tok/s | 13.550 s = 1 209 tok/s |

**The first SSE *chunk* arrives 0.085-0.156 s after the request — before the prefill has run at
all.**  A benchmark that divides the prompt length by the time-to-first-chunk therefore reports
~3 400 tok/s for a 512-token prompt that actually takes 1.46 s, and the same trap produces the
73 830 tok/s and 235 563 tok/s figures that the depth>0 cells of the OpenVINO comparison are
built on. The in-process harness (1.010 s for the same 512-token prompt) is the number to
compare builds with; the server's is the number a user feels.

## 2. The models

| model | file | architecture | placement |
|---|---|---|---|
| Qwen3.5-0.8B | `Qwen3.5-0.8B-Q4_K_M.gguf` | `qwen35` - hybrid Gated DeltaNet + full attention | one card |
| Qwen3.8-27B | `Qwen3.8-27B-UD-Q4_K_M.gguf` | `qwen35` - dense | two cards: `--layer-map 0-31:gpu.0,32-63:gpu.1` |
| Qwen3.6-35B-A3B | `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` | `qwen35moe` - routed MoE, 256 experts, 8 active | two cards: `--layer-map 0-19:gpu.0,20-39:gpu.1` |
| Qwen3.8-Flash-Next | `Qwen3.8-Flash-Next-UD-Q4_K_XL-0000N-of-00004.gguf` | `qwen4exp` - HC + PLE + QSA, 512 routed experts (top-10) | two cards; host-resident expert bank (§4.4) |
| Qwen4-35B-A3B | `Qwen4-35B-A3B-UD-Q4_K_M-0000N-of-00002.gguf` | `qwen4exp` - HC + PLE + QSA, 40 layers + bundled NextN, 256 experts (top-8), merged tensors | two cards; ~95% resident expert bank (§4.4.3) |
| MinerU2.5-Pro-2605-1.2B | `MinerU2.5-Pro-2605-1.2B-*.gguf` + mmproj | `qwen2vl` - dense Qwen2-VL decoder | one card (§7.4) |

The 27B and the 35B do not fit on one 16 GB card, so the two-card split is not an optimisation
for them - it is the only way to run them at all.

## 3. Qwen3.5-0.8B — the reference model

One card (the model fits an A770 with room to spare), `qwen35`: 24 layers, 16 Gated DeltaNet + 8
full attention, head_dim 128.  This is the model the test suite runs against; the numbers are
here as a scale reference.

| measurement | harness | result |
|---|---|---|
| the isolated 512-token prefill | `bench_pf`, 5 reps | **6 336 tok/s** (0.081 s; the mean over 5 reps is 6 260), argmax 4821 |
| the decode at depth 512 | `bench_tg`, 128 tokens, 3 reps | **78.7 tok/s** (12.7 ms/token) |

## 4. Qwen3.6-35B-A3B — the routed-MoE model

`Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`, `qwen35moe`: 40 layers, 256 experts with 8 active per token,
21.1 GiB of weights, `--layer-map 0-19:gpu.0,20-39:gpu.1`. The GGUF bundles the model's own
NextN head (`blk.40.nextn.*`).  The speculative path runs after the recurrent-state fix (an
8-token `--mtp 4 --max-slots 4` run is coherent), but no MTP throughput cells have been measured
for this model; see [§6.1](#61-mtp--the-models-own-nextn-head).

### 4.1 By context depth, one stream

`dev/bench_conc <gguf> 0-19:gpu.0,20-39:gpu.1 1 <depth-128> 128 2`, built against the current
core (Release AOT `acm-g10`, oneAPI 2026.2, oneDNN 2026.1), i8 KV, `PF_PREFIX_CACHE=0`, best-of,
one process per cell (measured 2026-11-28).  Both A770 prefill defaults are on: tiled expert GEMM
(`moe.tiled=1`) and the grouped-u4 gate/up path (`PF_MOE_GRP_U4_PF=1`, default after the
fused-plane fix; `=0` restores the per-expert oneDNN loop).

| depth | prompt | prefill wall | prefill rate | decode | ms/step |
|---:|---:|---:|---:|---:|---:|
| 512 | 384 | 0.413 s | 929.7 tok/s | 44.61 tok/s | 22.42 |
| 4 096 | 3 968 | 2.128 s | 1 865.0 tok/s | 43.88 tok/s | 22.79 |
| 16 384 | 16 256 | 7.612 s | 2 135.6 tok/s | 40.97 tok/s | 24.41 |
| 65 536 | 65 408 | 34.065 s | 1 920.1 tok/s | 32.63 tok/s | 30.64 |
| 131 072 | 130 944 | 85.433 s | 1 532.7 tok/s | 24.24 tok/s | 41.25 |

The tiled expert GEMM is the A770 default: the old 1024-thread / 68 KB SLM comment was stale
(the tiles need 512 threads and at most 42.5 KB), its output is byte-identical to the grouped
path, `PF_MOE_TILED=0` opts out, and auto BM selection is best (pinned BM=8 loses ~15%).  The A/B
measured ~neutral at 365 tokens and +21% / +23% at 3 381 / 15 965 tokens.  What
did not work: `PF_MOE_DOWN_I8=0` is a no-op (the governor already sheds the down bank),
`PF_MOE_U4BANK=0` alone crashes in oneDNN, disabling both banks helps prefill but costs decode
and is not a clean default change, and `PF_MOE_ROW=1` is a 26-34% decode regression on A770 (the
140V win does not transfer).

`PF_MOE_GRP_U4_PF` is now default-on after the fused-plane fix: a 384-token prefill-only control
measured 0.418 s (919.2 tok/s) with the default against 0.680 s (564.4 tok/s) at `=0`, with the
  same first-step argmax and byte-identical 32-token greedy streams.  It is gated to prefill (`mode != 0`), so the decode column above is
unchanged from the tiled-default table; the earlier fused-plane A/B measured 1.44x / 1.92x /
2.18x prefill at 365 / 3 381 / 15 965 tokens.

The **isolated 512-token chunk** from an empty KV (`bench_pf`, 5 reps) is **779 tok/s** (isolated
chunk, different harness; 0.657 s, the mean 768) with argmax 11171 — the same measurement the
engine's regression oracle uses.  That figure predates the grouped-u4 default; the table above
is the current-default measurement.

* **The decode is linear in depth and has no knee.**  From 22.42 ms/step at depth 512 to
  41.25 ms at 131 072 the slope is ~0.145 µs per token of context on top of a ~22 ms floor
  — the weight pass, the whole step with an empty KV.  Only the attention grows with the
  context, so its share of the step grows with depth.
* **The prefill's rate peaks around 16k of prompt and falls off after it.**  The rate
  *rises* with the prompt length first (929.7 tok/s for 384 tokens → 1 865.0 for 3 968 and
  2 135.6 for 16 256) because the fixed per-forward cost is amortised over more tokens, and
  then falls (1 920.1 at 65 408, 1 532.7 at 130 944) as the prompt attends to its own KV.
  **A "prefill tok/s" without the prompt length is not a number.**

### 4.2 By batch size, at depth 512

`dev/bench_conc <gguf> 0-19:gpu.0,20-39:gpu.1 <N> 384 128 2`, one process per cell
(best of 2, N=32 one rep; marginal = (ms/step(N) − ms/step(N/2)) / (N − N/2)), measured
2026-11-28 on the current default — both A770 prefill defaults on: tiled expert GEMM
(`moe.tiled=1`) and grouped-u4 gate/up (`PF_MOE_GRP_U4_PF=1` after the fused-plane fix) — with
the same Release AOT `acm-g10`, oneDNN 2026.1, i8 KV, `PF_PREFIX_CACHE=0` core as §4.1.  The
pre-tiled curve is in [§10](#10-history-superseded-cells-and-builds).  Grouped-u4 is
confirmed active: at N=1 the default prefills 384 tokens in 0.414 s (928.2 tok/s) against 0.678 s
(566.3 tok/s) with `PF_MOE_GRP_U4_PF=0`, same first-step argmax 3575; the tiled path prints 37
`[tiled]` lines under `PF_MOE_TILED_DBG=1` (BM=32).  Grouped-u4 is prefill-only, so decode at
N=1 matches §4.1's ~44.6 tok/s.

| N | prefill | decode (aggregate) | ms/step | marginal row |
|---:|---:|---:|---:|---:|
| 1 | 928.2 tok/s | 44.70 tok/s | 22.37 | – |
| 2 | 1 236.0 | 48.14 | 41.54 | 19.17 ms |
| 4 | 1 453.1 | 80.59 | 49.63 | 4.05 ms |
| 8 | 1 588.0 | 136.11 | 58.78 | 2.29 ms |
| 16 | 1 673.9 | 141.97 | 112.70 | 6.74 ms |
| 32 | 1 294.3 | 150.85 | 212.13 | 6.21 ms |

* **Aggregate decode grows with the batch; the marginal row is not monotone.**  The second
  row costs 19.17 ms (it pays for the batched GEMMs' first departure from the single-row
  shape), rows 3-4 cost 4.05 ms each, rows 5-8 2.29 ms, rows 9-16 6.74 ms and rows 17-32
  6.21 ms each.  The 9-to-16 segment is the routed experts' decode path: the weight re-read
  factor is `ceil(pairs/M)` per expert, so the rows landing on the same experts re-read their
  weights.  The older build's curve is in [§10](#10-history-superseded-cells-and-builds).
* **The prefill rate rises with N up to 16, then falls** (928 tok/s at N=1 → 1 236 at N=2 →
  1 453 at N=4 → 1 588 at N=8 → 1 674 at N=16, then 1 294 at N=32) — the grouped-u4 path
  removes the old nearly flat 560–568 tok/s ceiling.  N=32 is a single rep, so its rate still
  carries first-touch cost; the mode-2 batch is capped at `kMaxB * kMaxT` tokens, so prefill
  stops scaling past 16 rows while decode still grows to 150.9 tok/s.

### 4.3 Batched at depth 16 384

Also from the build before the tiled default; see [§10](#10-history-superseded-cells-and-builds).

| N | prefill | decode (aggregate) | ms/step |
|---|---:|---:|---:|
| 8 | 1 429.8 tok/s (8 × 16 256 tok, 90.955 s) | 76.42 tok/s | 104.68 |

This cell predates the tiled default and is not directly comparable to §4.2's current N=8
(136.11 tok/s, 58.78 ms/step); the older same-depth comparison (§10) showed batched decode
about 24 % slower at 16k than at 512, because eight rows' worth of attention over a 16k KV
costs extra step time.

The profiling queue property is opt-in and off by default: on oneAPI 2026.2 it costs 0.133 ms
per launch instead of 0.0055 ms (24x), which is why mode-2 prefill submits unprofiled.

### 4.2.1 Grouped expert GEMM: 128-byte superblock fetch (`PF_MOE_SB128`)

Measured 2026-12-05 on the 35B A3B / 2×A770 (same Release AOT `acm-g10`, i8 KV, ctx 512,
`--max-slots 1`).  The default config keeps the u4 gate/up bank on both cards and runs the raw
grouped kernel only for card0's down, so SB128 barely moves it; the all-raw config is where the
grouped kernel does all the expert work.

| config | decode ms/token | vs baseline |
|---|---:|---:|
| default banks (shipped) | **21.96** | — |
| all raw, SB128 off | 23.15 | +5.4 % |
| all raw, SB128 on | **22.48** | +2.4 % (SB128 recovers 3 % of the raw penalty) |

The cells use the CLI differencing `wall(64) − wall(16)` (16/64-token gens, prefill cancels) on
`--max-slots 1`, ctx 512.  The banked row is the shipped default; the two raw rows drop
`PF_MOE_BANK_AUTO=0 PF_MOE_U4BANK=0 PF_MOE_DOWN_I8=0`.  The isolated microbench
(`dev/probe_moe_sb`, the real decode tile M=1/C=2/NSG=16) puts the fetch at 1.25–1.78x for
gate/up at 16–32 pairs and 1.08–1.35x for down, but the end-to-end step is dominated by router,
CSR and attention, so it lands at ~3 % on the raw path and 0 on the banked one.

**The point of SB128 is (a little) VRAM and startup, not speed.**  The two expert banks cost
very differently against the raw planes they replace (measured log, both cards):

| projection | bank | raw | bank costs |
|---|---:|---:|---:|
| gate/up u4 | 6400 MiB | 5760 MiB | **+640 MiB/card** |
| down int8 | 5760/4896 MiB | 3520/2992 MiB | **+2240/+1904 MiB** (larger) |

So the **only** bank whose removal saves memory is gate/up, and it saves **640 MiB/card**, not the
2+ GiB a both-banks-on comparison suggests.  The down int8 bank is *bigger* than raw Q4_K/Q5_K
(int8 is 1.06 B/w vs 0.56-0.75) — it is a spend-memory-for-prefill-speed option and the default
governor does not build it (`keep gate/up u4, down raw`).  SB128 makes the raw gate/up plane
competitive (all-raw is ~2.4 % slower, table above) so dropping the u4 bank is a real choice:
**640 MiB/card freed, ~13 s less packing per card, for ~2.4 % decode.**  Dropping it outright
(`PF_MOE_U4BANK=0`) is **not yet shippable** on the loaded bench box: the governor then also sheds
the down bank and the run dies in a oneDNN `i8 csr correction` allocation at ~3.3 GiB free — that
OOM is identical with SB128 on and off, i.e. it is the bank drop, not this change.
Correctness: `test_decode_vs_prefill` on the 35B passes 8/8 with SB128 on (same token streams,
margins move by <1 logit — a near-tie-level accumulation change); `test_moe_grp_sb128` matches
`quant.h` to rel 2e-8..2e-6.  Default is on for A770 (`moe.sb128 = 1`), off for the other profiles.

### 4.4 Qwen3.8-Flash-Next

`Qwen3.8-Flash-Next-UD-Q4_K_XL` (4 shards, `qwen4exp`): 48 layers, 512 routed experts (top-10),
a 5.3 GiB dense trunk and a 71.7 GiB host-resident expert bank behind a per-expert LRU on the
cards.  **Current configuration** (AOT Release, 2x Arc A770): `--layer-map
0-19:gpu.0,20-47:gpu.1 --moe-vram-mb 17500 --cpu-threads 28 --kv-type f16 --max-slots 16`,
tail-skip 0 (the exact expert set), `PF_QSA_IDX_DEV=1`, `PF_QSA_PF_DEV=1`, `PF_QSA_SEL_DEV=0`,
`PF_Q4_GEMV8_SPLIT_ROWS`/`WPR` at the profile's 512/8, `PF_HEAD_U4=1` store but
`PF_Q4_HEAD_W4=0` (the raw Q8_0 head read), and `PF_PREFIX_CACHE=0` (a benchmark condition: a
warm cache inside one process would change the cells). is the x8 slot, so the 20/28 layer split
gives the x16 card more layers; the 17 500 MB bank is per device (152 slots/layer on device 0,
104 on device 1). One process per cell; the box drifts ~3 % between runs, so only cells measured
in the same run are compared.

**Startup and footprint.**  Warm restart to first token: **28.0-28.7 s**.  A cold start with the
four shard page caches dropped (`posix_fadvise(DONTNEED)` after `sync`): **109.4 s**.  Peak
process RSS is **5.8 GiB** and the shards stay in the page cache (**~99 GiB**), because the
pinned expert source is locked physical memory.  The 69.8 GiB pinned source is filled in **7.1
s** warm by parallel `pread` over 8 workers (**10.49 GB/s**); the prefault touches 1.9 GiB and
skips the other **70.3 GiB** that is already pinned or device-resident.  The cold floor is the
drive (~1.0-1.15 GB/s sequential), not the engine.  The routed-down int8 host store is built
only for the layers that do not run in the bank (0.9 GiB); the 71.7 GiB routed bank stays
host-resident.

**Column definitions.** `pp` is `prompt tokens / warm prefill`, from the engine's own `[q4] fwd
n=<rows>` prefill rows (a repeat in the same process; the first prefill of a process also
calibrates the expert bank and is 2-3 s slower).  `ms/step` is the mean wall clock of one decode
forward, i.e. the engine's `[q4] fwd n=1` line, and `tg = 1000 / ms/step`.  The first decode
step after a prefill is 1.5-2x slower while the bank warms, so a short generation reads high;
the cells below are steady-state values.

#### 4.4.1 By context depth, one stream

| depth | prompt | pp | tg | ms/step | conditions |
|---:|---:|---:|---:|---:|---|
| 512 | 468-token prose | **51.7 tok/s** (9.05 s warm) | **11.34 tok/s** | **88.2** | `--ctx 2048`, 95 decode steps, raw head (`PF_Q4_HEAD_W4=0`); pp at `--ctx 4096` |
| 3 660 | 3 660-token prose | **55.9 tok/s** (65.4 s warm) | 9.07 tok/s | 110.2 | `--ctx 4096`, QSA sparse prefill on device (`PF_QSA_PF_DEV=1`) |
| 14 607 | 14 607-token repeated text | – | 8.35 tok/s | 119.7 | `--ctx 32768`, sparse QSA decode |

The 14.6k prompt is **synthetic** (a repeated phrase, because a 14.6k-token prose prompt exceeds
the 128 KB single-argument limit), so its routing is degenerate and it is not directly
comparable to a document.  The 512 cell is the dense QSA path (the selector is dense-equivalent
under 2 048 keys and its deferred update is hidden under the LM head); the 3.6k and 14.6k cells
take the sparse path, which selects the top 2 048 pooled keys and attends to those on the
device.  The 3.6k decode includes the device indexer projection (`PF_QSA_IDX_DEV=1`, -3.3
ms/token against the host projection at this depth); the prefill row is the 3,660-token cell and
the 468-token cell is 9.05 s (51.7 tok/s), so neither is an isolated 512-token chunk.

**KV type and the depth curve.**  These cells were measured on **i8** KV (the pre-Task default);
the model now defaults to **f16** (`prefer_f16_kv`), which is faster on both axes because the
ungraphed QSA/attention dequantizes i8 KV per key at every step.  At the 3 660-token depth the
same harness measures i8 53.3 tok/s prefill / 133.6 ms decode against **f16 64.7 tok/s / 114 ms**
(+21% prefill, +17% decode); the 35B file shows the same direction more strongly.  `--kv-type i8`
restores the cells above.  See 4.4.3.2 for why.

**Numerics.**  Tail-skip 0 is the exact expert set.  The two QSA device paths are numerically
reordered: the sparse prefill attention can flip a near-tie on a full prompt (the dense
<=2,048-key path is byte-identical), and the indexer is a device dot (its selected pools and
32-token stream are identical on the measured cells).  `PF_QSA_PF_DEV=0` / `PF_QSA_IDX_DEV=0`
restore the host paths.

**The HC `up` M>1 fast path is gated on `hc_low_rank % 256 == 0`.**  Routing the HC up through
`gemv()` (the oneDNN int8 GEMM) at prefill M is correct only when the low-rank K is a 256
multiple; K=320 (this file) made `gemv()` fall through to a raw per-segment GEMV that
**corrupted the whole forward** - garbage text, greedy and sampled alike, on every prompt, while
the 35B file (K=256) was fine.  The gate keeps K=320 on `q4_up_gemv_launch` (correct at every M)
and gives K=256 the oneDNN path.  Caught only by running both files after the change; the 35B
gate suite is blind to it.

#### 4.4.2 Batching

qwen4exp decodes **one row per forward**; the scheduler caps it at one row and runs its
sequences one at a time.  A 2-row forward is correct but **0.85x** the throughput of decoding
the two sequences serially, because two prompts select ~20 distinct experts per layer against
~10 each and the routed-expert weight read doubles.  The 2-row form is therefore not used, and
there is no batched q4 path at depth.  MTP is gated off for this model, so there is no
speculative path to measure - and the gate is not a formality:

* **the plumbing is not there.**  The NextN head ships as a *separate* GGUF
  (`mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf`, 32 tensors, `block_count 49`,
  `nextn_shared_target_tensors`).  The engine's MTP head is bound from the **trunk** file's
  `blk.N.nextn.*` tensors, and only the qwen35 loader binds those (`m.has_mtp`).  There is no
  loader that takes a NextN head from a second file, and the model-owned HC/PLE/QSA forward has
  no draft/verify hooks for the generic `mtp_verify`.  A CLI flag cannot flip a capability: the
  profile gate prints `[mtp] qwen4exp: <why> - MTP disabled` and stays off.
* **the measured cost is a no-go.**  `test_q4_verify` on this box (2x A770, AOT, the LM head
  included): warm **271.1 / 343.6 / 437.0 / 429.8 / 509.6 / 498.1 ms** at n=1..6, against kill
  lines of 190 ms (n=3) and 230 ms (n=5) - the verify alone costs 2.3x what the whole draft
  path may spend.

**Prefix cache (text-only, enabled by default).**  Measured on the same 2x A770 box with the JIT
Release build that shipped the feature (one process, one run per cell, so these are not
best-of): `--ctx 2048 --kv-type f16`, a 1 710-token prompt prefills in **14.4-14.6 s with 1 024
tokens resumed** (31.8-64.0 s cold in the same process), and the 32-token greedy stream is
byte-identical.  `--ctx 4096`, a 3 032-token prompt (the QSA sparse path is live above 2 048),
f16: **76.9 s cold / 17.8 s with 2 048 tokens resumed** with the device QSA path, and **88.2 s /
27.2 s** with `PF_QSA_DEVATTN=0` (the host path gathers and dequantizes the selected rows from
the paged KV), all byte-identical. `--ctx 4096 --kv-type i8` (QSA host path, the mirror-free
gather) is **87.2 s / 26.5 s**, also byte-identical; that cell needs `--moe-vram-mb 12000`,
because the 17 500 bank is already over the card and the sparse chunk's expert uploads fault.
The cache resumes only at qwen4exp's own prefill chunk boundaries (`kMaxB*kMaxT` = 1 024
tokens), so a prompt shorter than that has no resumable prefix.  The state blob is 112.2 MB per
checkpoint (GDN/conv) plus the PLE history and QSA pool, and the default VRAM pool holds 8.  The
host QSA path keeps **no K/V mirror** (the old mirror was 48 MB/slot at 4k and 3.2 GB/slot at
256k).  Its cost is measured per step at ~2.5k context (ctx 4096, 2 300-token prompt): the f16
**device** path decodes at **0.11-0.15 s/token (6.7-9.1 tok/s)**, the i8 **host** path at
**0.15-0.22 s/token (4.5-6.7 tok/s)**, and the host QSA split is ~45 ms/token (gather ~19, f32
attention ~14, indexer/update ~8, copies ~5).  The i8 sparse 480-token prefill chunk is 12.7 s
against the device path's 8.5 s.  The default/recommended f16 device path is unchanged by the
mirror removal.

#### 4.4.3 Qwen4-35B-A3B — the 35B `qwen4exp` variant

`Qwen4-35B-A3B-UD-Q4_K_M` (2 shards, 22.6 GiB, `general.architecture = qwen4exp`): the smaller
sibling of Qwen3.8-Flash-Next with the same HC + PLE + QSA forward but 40 trunk layers + a
bundled NextN block (`block_count 41`, `nextn_predict_layers 1`, so `n_layer 40`), `n_embd 2048`,
16 query / 2 KV heads x 256, hyper-connection 4 streams / low_rank **256**, 256 routed experts
top-8 (expert_ff 512), and (unlike the 104 GiB file) **merged tensors**: `attn_qkv_gate` (qkv|z),
`ssm_beta_alpha` (beta|alpha) and `hc_*_down_inject` (down|inject) are single row-concatenations
that the loader binds as interior-view `wt` slices.  Expert types vary per layer: gate/up
IQ4_XS on 0-7, Q4_K on 8-31, Q5_K on 32-39; down Q5_K on 0-31 (Q5_1/Q8_0 elsewhere) and Q6_K on
the last eight.

Measured 2026-12-06 on 2x A770 (AOT Release, i8 KV, `PF_PREFIX_CACHE=0`), `dev/bench_conc` shape
(engine `prefill_text` then one `decode_batch` per step), `--layer-map 0-19:gpu.0,20-39:gpu.1`,
`--moe-vram-mb 22000` (full residency: 279 slots/layer, all 256 experts resident, static identity
slot map, zero per-chunk expert re-upload), `PF_Q4_BANK_Q5K=1`, `--engram-ram-mb 20000`:

### 4.4.3.1 By context depth, one stream

| depth | prompt | prefill wall | prefill rate | decode | ms/step | qwen35moe prefill / decode |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 512 | 0.57 s | 900 tok/s | 25.0 tok/s | 40.0 | 1010 tok/s / 22.7 ms |
| 2 048 | 2 048 | 2.1 s | 985 tok/s | 25.2 tok/s | 39.8 | 1860 tok/s / 22.6 ms |
| 1024 | 1024 | 1.0 s | 1020 tok/s | 25.2 tok/s | 39.4 | 1860 tok/s / 22.6 ms |
| 4 096 | 4 096 | 7.2 s | 578 tok/s | 25.5 tok/s | 39.3 | 1860 tok/s / 22.6 ms |
| 16 384 | 16 384 | 43.7 s | 375 tok/s | 22.9 tok/s | 43.7 | 1939 tok/s / 24.1 ms |

The depth curve is **flat** with f16 KV (the model's default, see 4.4.3.2): prefill 897/1006(1024) -> 985 ->
~630 -> ~440 tok/s (the 2k peak is chunk amortization: the default chunk is 512 tokens, so 512 is
one chunk and 2k is four that share the warm expert bank) and decode 41 -> 44 ms from 512 to
16 384.  These are **warm** (a repeat in the same process); the first prefill of a process also
calibrates the expert bank and is ~0.2 s slower (512 cold ~650, warm 897).  qwen35moe's column is
warm too (1010 at 512 warm, 613 cold).  The prefill is 44->897 tok/s over the original port (the PLE device projection, the u4
gate/up bank, the tiled down GEMM and the int8 PLE conversion, 4.4.3)
added ~12%.  With the shared **i8** default it
decayed badly (prefill 457 -> 182 -> 104, decode 37 -> 64 -> 71 ms) because qwen4exp's ungraphed
per-layer attention dequantizes i8 KV per key at every step; f16 removes that.  Batched decode is
not available: a `qwen4exp` forward is `max_decode_rows 1` and serialises rows (N=2 measures
261 ms/step), so only the one-stream column is meaningful.

### 4.4.3.2 Where the time goes vs the hardware roofline

Model weight bytes (decoded): **20.7 GB experts + 2.05 GB dense + 0.89 GB head = 23.6 GB**.
`dev/bench_bw` on one A770 sustains **220 GB/s pure-read (310 GB/s vectorized, 393 GB/s D2D)**.

* **Decode reads 3.59 GB/token** (top-8 experts 0.65 + dense+head 2.94), 1.79 GB/card.  The
  memory roofline is **~6-8 ms/step**; measured **40 ms** => **~5x off**.  Effective weight
  bandwidth is ~45 GB/s of 220.  It is **launch/queue-bound**, not bandwidth-bound: ~800 small
  kernels a token, un-graphed (`qwen4exp` is an `owns_request_path`/`max_decode_rows 1` forward;
  the generic recorded decode graph does not apply).  qwen35moe replays a 3-phase command graph
  at ~0 CPU/token, which is why it is 22 ms where this is 40.
* **GPU overlap is a no-go for this model; the ~34 ms is a serial two-card chain.**  Per-card
  spans are ~14.3 ms (layers 0-19) + ~16.5 ms (20-39) + head: they run one after the other, and a
  rebalanced map (`0-21/22-39`, `0-16/17-39`) measured 34.0/34.5 vs 34.2 ms - the total is
  invariant, as a serial sum must be.  `PF_Q4_DEC_GRAPH` (default on) cuts host CPU 48->28 ms/step and is wall-neutral on an idle pair (35.5 vs 34.1) but faster under CPU pressure (2-core taskset: 36.1->34.1 ms), so the
  step is device-bound.  A new per-phase ablation set (2026-12-10) prices one step at: dense GEMV
  9.8 ms, token mixer 3.6, routed experts 4.5, shared expert 2.05, PLE 1.5, HC elementwise 2.7,
  LM head 1.75, residual ~10-12 ms.  Expert-parallel is a no-go (experts are 13% and the
  per-layer handoff/reduce eats the ~2 ms it halves); pipelining cannot overlap one dependency
  chain; tensor-parallel is the only path but caps ~1.4-1.5x (~22 ms splittable vs ~12 ms
  residual) and needs K-split GEMV + head-offset mixer + HC channel split + a reduction per
  sub-layer - a row-split of the LM head (bit-identical, no reduction) measured a wash, so the
  per-layer machinery is unlikely to clear its own cost.  Full analysis in
  [design 18 §7.4](design/18-qwen4exp.md#74-decode-gpu-overlap-measured-blocker-2026-12-10).
* **KV type is the depth lever, and f16 is this model's default.**  i8 KV dequantizes per key in
  the ungraphed decode/prefill attention and that is what made the depth curve decay
  (i8 prefill 457->182->104 tok/s, decode 37->64->71 ms from 512 to 16k).  f16 KV flattens it
  (457->372->311 tok/s, 40->43->45 ms) at negligible capacity cost (10 full-attn layers x 2
  heads x 256 is < 0.7 GiB at 32k against 20 GiB of weights).  The profile declares
  `prefer_f16_kv` (honoured only when the user did not pass `--kv-type`; an explicit choice
  always wins).  Enabling it also required a **decode-attention fix**: the split count sets the
  fp accumulation order, so a decode step with `dec_splits` (~120) diverged from a one-token
  prefill with nsp=1 at the near-tie boundary (prompt 512, decode 938 vs prefill 856, margin
  2.24).  The decode now uses **nsp = 1** (matching a short-context prefill; `PF_DEC_SPLIT`
  1..320 is perf-neutral at 4k, so nothing is lost) and `test_decode_vs_prefill` passes 8/8 on
  both f16 and i8.
* **Prefill expert GEMM** reads all 256 experts per chunk (raw, 20.7 GB) at **~22 GB/s** - 10x
  below the card.  That is the grouped-dp4a kernel's limit on the raw Q4_K/Q5_K/IQ4_XS layout
  (32 B per 8-lane group); qwen35moe reads a **u4** bank (half the bytes, 128 B loads) through
  `moe_grp_u4_launch`.  At 512 tokens the expert GEMM is 479 ms of the chunk (= 1069 tok/s
  expert-only) and the whole forward is 456 tok/s, so the experts are ~all of it.
* **Prefill falls with depth** because above 2 048 keys `qwen4exp` runs its **QSA indexer**
  (top-2048 of pooled key blocks over the whole KV) - work qwen35moe has no equivalent of.  At
  16 384 q4's 104 tok/s is QSA-dominated; qwen35moe is still 1 939 (plain attention is cheap).

### 4.4.3.3 128k QSA sparse prefill (i8): the long-context scaling fix

The device sparse-prefill selector (design 18 Stage 4) was f16-only, so 128k - which must run
i8 KV - fell back to the host selector and host attention: 63.7 tok/s, with the host `sel`
growing 0.9 -> 14.6 s/chunk as the pool grows 4k -> 32k (it re-scores the whole pool once per
row) and the host attention ~7 s/chunk.  The compact gather is now dtype-generic (it carries
the i8 per-32 fp16 scale plane and stores the pool in the native dtype), so i8 takes the
device path; `PF_QSA_PF_STAGED` (auto beyond ~80k ctx) uses one staged f16 pool per device
(~8 MB) instead of the per-layer f16 pools (~40 MB/card) that do not fit beside the committed
KV and the full-residency expert bank.

Measured 2026-12-11, 2x A770, `--layer-map 0-19:gpu.0,20-39:gpu.1`, `PF_PREFIX_CACHE=0`,
`--moe-vram-mb 22000`, `--engram-ram-mb 20000`, AOT, `--kv-type i8`, greedy:

| prefill tok/s | 1k | 16k | 64k | 128k |
|---|---:|---:|---:|---:|
| before (host selector/attention) | - | - | - | **63.7** |
| after, per-layer pools (<= 64k) | 1017 | **639** | **603** | - (does not fit) |
| after, staged (128k) | - | - | - | **438.6** |

The 128k per-chunk QSA total is flat (418 ms at chunk 3, 477 ms at chunk 128) instead of the
host path's 22.7 s; f16 per-layer 16k/64k is unchanged at 616/579 tok/s.  `test_decode_vs_prefill`
passes 8/8 on both the per-layer and staged paths.  Detail and the full split are in
[design 18](design/18-qwen4exp.md).

**What made the biggest difference (this campaign).**  The starting point was ~44 tok/s prefill
and ~69 ms decode.  Four changes, each measured:

1. **Bankable-predicate fix** - `q4_alloc_banks`'s `bankable` and the forward's `gate_ok` must
   accept IQ4_XS(23)/Q4_K(12) gate-up with Q5_K(13)/Q6_K(14) down and Q5_K gate-up with Q6_K
   down.  If they miss the types, NO layer banks and the model silently falls to the host-expert
   path at **~219 ms/step**, **44 tok/s prefill** (the `[q4] hot expert bank: N slots/layer` line
   is the only evidence).  Keeping the two predicates in step is mandatory.
2. **Q5_K gate/up banked in prefill, not just decode** - it used to be `mode == 0` only; a 512
   prefill then ran the host expert path for those 8 layers (~250 ms/token of CPU MoE).  Removing
   the `mode == 0` gate took prefill **62 -> 371 tok/s**.
3. **Full-residency static identity map** - at `--moe-vram-mb 22000` all 256 experts fit, so the
   bank is uploaded once to slot `e` and its slot map frozen; prefill/decode skip the per-chunk
   expert re-upload (which was 7 GB of PCIe per chunk, `enq` 2.4 s + `dma` 1.4 s) and the per-layer
   router-ids D2H.  Expert uploads drop to **0**.
4. **HC dense linears to the oneDNN int8 store** (`arch_layer::visit_dense_wts`) - the
   hyper-connection `down`/`up` (8192x256 / 256x8192 Q8_0, twice per layer per chunk) ran the
   fp32 GEMV at M=chunk; converting them and routing the HC `up` through `gemv()` at M>1 took a
   512 prefill's hyper-connection time **1968 -> 155 ms** (device phase sum 2749 -> 847 ms).
5. **IQ4_XS grouped dp4a** - layers 0-7 store gate/up as IQ4_XS, whose values are the signed
   `kvalues_iq4nl` codebook.  A dp4a path (`dp4a_s8s8`, `dmin=0`, per-32-group `d*(ls-32)` scale)
   replaced the fp32-lane fallback: those 8 layers' gate/up went **329 -> 64 ms**, the 512-token
   expert total **746 -> 479 ms**, prefill **371 -> 456 tok/s**.  Pinned by
   `test_kernel_units_moe2` (`moe_grp_gate_up_launch IQ4_XS`, rel 2.7e-8) and the earlier
   fp32-lane case in `test_moe_kernels`.
6. **f16 KV by default + decode nsp=1** - the depth decay was i8 KV dequant in the ungraphed
   attention; f16 flattens the curve and nsp=1 makes decode agree with a one-token prefill (see
   4.4.3.2).  `test_decode_vs_prefill` 8/8 on f16 and i8.

**Why decode is ~5x and prefill ~2x off, and what would close it.**  Both gaps are the same
fact: the raw GGUF expert layout read by the grouped dp4a kernel is ~20-48 GB/s of the 220 the
card sustains, and the decode is un-graphed.  qwen35moe is faster on both because it (a) keeps the
experts in a **u4** bank (half the bytes, wide loads) driven by `moe_grp_u4_launch`, (b) has **no
HC/PLE/QSA**, and (c) replays a **command graph**.  The next step to reach qwen35moe prefill is a
u4 prefill GEMM over the bank (the `moe_grp_u4_launch` path already exists for qwen35moe); the
next step for decode is a cellable decode graph.  Neither is done here.

**Usage and correctness.**  The loader handles the merged-tensor slices (`bind_tensor_rows`), the
bundled-NextN exclusion (`n_layer = block_count - nextn_predict_layers`), and a tokenizer
`pre = "qwen4"` (QWEN35 pre-type + `ignore_merges`).  `--moe-vram-mb 22000` + `PF_Q4_BANK_Q5K=1`
+ **The PLE value projection is BF16 and is converted to int8** (`rep.dense_bf16_int8`).  The
PLE key/value run once per prefill at M = chunk.  The key is Q8_0 and already in the oneDNN int8
store; the **value is BF16** (`type 30`), which the generic text path deliberately leaves off the
int8 store, so `gemv()` fell to the 32-token-block segment GEMV and read the 4 MB BF16 plane once
per block (16x at M=512) = ~150 ms of the 910 ms 512-token prefill, the largest non-expert phase
after the experts.  `model_profile::rep.dense_bf16_int8` (true for qwen4exp) declares the arch's
dense extras convertible, so the value takes the int8 store and one int8 GEMM: 512 prefill 630 ->
761 tok/s (+21%), 2k 663 -> 811.  Judged on semantic quality, not bit-identity - the output text
is identical to the BF16 path on the measured prompts ("Tokyo", correct photosynthesis/water
cycle).  An earlier "confident decode-vs-prefill flip at prompt 65" that made this look like a
regression was **not** the PLE: it was a broken device argmax (next bullet).
+ **qwen4exp's device argmax is disabled (host argmax).**  The in-forward device greedy argmax
returned an out-of-vocabulary id (~1.1e9 - the float logit's bit pattern read as int), which
poisoned the sampled token and made `test_decode_vs_prefill` report a confident flip at prompt
65 while every other length's `gen0` was also garbage.  `arch_ops::device_argmax` is false for
hc_ple_qsa; the host argmax (sample_token's greedy scan) is correct **and** slightly faster
(38.4 vs 39.4 ms/step at 512 depth), so the device path bought nothing.  With it off the matrix
passes 8/8.
+ `--engram-ram-mb 20000` is the fast configuration; `PF_Q4_FULLRES=1` (default) enables the
full-residency static identity expert map.  **The Q4_K gate/up layers repack into a fused u4
bank** (`PF_Q4_U4BANK=1`, default) and the grouped u4 GEMM reads them ~5x faster than the raw
grouped dp4a at this file's 16-pairs/expert density (measured 1.35 vs 7.0 ms/layer on the
2048x512 Q4_K shape, 256 experts); the repack is a lossless nibble copy and its raw gate/up
planes are paged out and replaced in the weight map, so it is a VRAM win too (the per-card hot
bank drops 21.4 -> 13.7 GiB).  Only Q4_K layers qualify; IQ4_XS/Q5_K gate/up stay on the raw
grouped path.  The **router logits** GEMM (`moe_router_logits_tiled`) uses an **EB=8** expert tile across all prefill
lengths, not the old EB=16 above 64 rows: 16 accumulators spill and a 1024-token router costs 1.73 ms
at EB=16 vs 0.65 ms at EB=8, so the 128..2048-token prefill is +0.5..2.8% (1024: 986->1014, 512:
877->895).  EB only groups experts per tile, so the logits are bit-identical (test_forward 248068).  Q6_K (14) down likewise takes the tiled GEMM now (its per-16 scale maps to one lane of 16
values, 210-byte super-block): the Q6_K down was the largest remaining expert item (the 8
Q5_K-gate layers' down, ~9.4 ms/layer raw grouped), and tiled drops it to ~3 ms/layer, exact
against `dequantize_block_q6_K` (test_moe_tiled `down Q6_K` max|d|=0).  Q5_K (13) gate/up takes the **tiled BM-row GEMM** (`moe_tiled_gemm_launch`, previously down-only):
it reads the raw Q5_K bank plane directly (no repack, no extra VRAM) and at the prefill's ~32
pairs/expert is ~23% faster than the raw grouped dp4a, lifting the 8 Q5_K layers (32-39) the
same way (`PF_MOE_TILED_GU=0` opts out).  IQ4_XS (23) gate/up takes a **codebook (cb4) bank** on the same fused plane: the plane stores the
native 4-bit IQ4_XS indices (lossless - kvalues_iq4nl applied in the kernel) plus the per-32 f16
scale, and the kernel expands via the 16-entry codebook with dp4a_s8s8 (`moe_grp_cb4_launch`
prefill, `moe_cb4_gemv_launch` decode).  Same wide [N][K] layout as u4, so the 8 IQ4_XS layers
(0-7) match the u4 rate instead of the raw grouped dp4a: 1024-token prefill 877 -> 924 tok/s
(`test_decode_vs_prefill` 8/8 with identical token ids, test_forward 248068, the kernels'
`moe_grp_cb4_launch`/`moe_cb4_gemv_launch` unit tests compare to the codebook dequant).  The grouped u4 gate/up GEMM's output-column tile is per-card (`moe.grp_bn`): BN=64 on the
A770 beats BN=128 (1024-token prefill 857->877, 2048 848->863 tok/s; `test_decode_vs_prefill`
8/8, identical tokens), and `PF_MOE_GRP_BN` overrides it.  Decode reads the u4 bank through the M=1 fused GEMV.  `PF_Q4_U4BANK=0` keeps the
raw path.  **The down projection** (Q5_K/Q4_K) uses the tiled BM-row GEMM (`moe_tiled_gemm_launch`, `PF_Q4_TILED_DN=1` default): the down is wide-N/narrow-K (2048 x 512), the shape the tiled superblock-in-SLM kernel amortizes best; the Q5_1/Q8_0 down layers keep their dedicated grouped kernels.  Its tile is chosen from the batch's pairs/expert (`tiled_bm`): BM=64 at >=16 pairs/expert for **both** projections (the down used to stop at BM=32), BM=32 at 8..15, BM=8 below.  At the prefill's ~32 pairs/expert BM=64 halves the weight re-read: 512 prefill 763 -> 786, 1024 827 -> 856, 2048 814 -> 841 tok/s (`test_decode_vs_prefill` 8/8, identical tokens; `test_moe_tiled` OK).  `PF_MOE_TILED_BM=8|32|64` pins it.  625 -> 663 @2k with the tiled GEMM on.  Measured 512-token prefill 535 -> 585 tok/s, 2k 559 -> 612; `test_forward` argmax
unchanged (248068) and `test_decode_vs_prefill` passes 8/8.  **The PLE projections run on the device in a prefill
by default** (`PF_Q4_PLEGPU_PF=0` restores the host `hgemv2`): the host path is the single
largest non-expert prefill phase (194 ms after the device projection, 347 ms before, of a 1.28 s
512-token prefill at ~21 GB/s) while the device GEMV reaches ~183 GB/s.  The PLE key/value are
Q8_0 at K=2560, so `gemv()` takes the batched oneDNN int8 GEMM at M>1 (not the raw per-segment
GEMV that corrupts K=320).  Measured 512-token prefill 380 -> 425 tok/s, 4k 372 -> 412, 16k 311 ->
339; `test_forward` argmax is unchanged (248068) and `test_decode_vs_prefill` passes.  Decode
stays on the host path (`PF_Q4_PLEGPU=1` opts into the device M=1 GEMV, which is not
byte-identical - see 4.4.4).  `PF_Q4_DEC_NATIVE`/`PF_Q4_VT_GEMV` are decode
GEMV A/B knobs (measured neutral here).  Gates: `test_forward` (argmax 248068),
`test_decode_vs_prefill` 8/8, `test_sched`, `test_moe_kernels` (IQ4_XS fp32-lane rel 4.9e-7),
`test_kernel_units_moe2` (IQ4_XS grouped dp4a rel 2.7e-8), and a coherent image description
through the qwen3vl mmproj (`projection_dim 2048`).  `test_gpu_vs_ref` does not apply - `cpu_ref`
has no HC/PLE/QSA forward, the same as the 104 GiB model.

**The whole sparse-prefill QSA selector runs on the device** (`PF_QSA_PF_SEL_DEV`,
default on; `=0` restores the host selector).  The host path drained the queue
between every attention layer's rope and `wo` and ran a BF16 indexer GEMV, a
per-row score and a host top-k while the card idled; on the 35B at 16k that was
~836 ms of a ~2 450 ms 1024-token chunk (copy 138 / gemv 140 / upd 34 / sel 490
/ attn 49).  The device path runs the indexer (SLM activation, sub-group per
row), the parallel ring/pool update, a 32-lane per-row score and the per-row
radix top-k, feeding the existing `qsa_devattn_prefill_run` gather/attention
with no host `sel` round-trip; the device pool is synced back to the host before
decode's host selector reads it.  Measured 2026-12-10, 2x A770,
`--layer-map 0-19:gpu.0,20-39:gpu.1`, `PF_PREFIX_CACHE=0 PF_MOE_VRAM_MB=22000`,
AOT, one process per cell:

| prefill tok/s | 1k | 8k | 16k | 64k | 128k |
|---|---:|---:|---:|---:|---:|
| host selector (`PF_QSA_PF_SEL_DEV=0`) | 1021 | 516 | 465 | 410 | 63.7 (i8) |
| device selector, f16 (`PF_QSA_PF_SEL_DEV=1`) | 1017 | 616 | 575 | 546 | OOM (f16 capacity) |
| device, i8 + staged (`afd33c7`, default; 128k auto-staged) | 1011 | 637 | **639** | **603** | **438.6** |

**128k needed i8 KV (f16 OOMs on capacity) and the first device selector was
f16-only, so i8 silently fell back to the host path there — the super-linear
term (`sel` grew 15.6x for an 8x pool, host re-scoring the whole pool per row,
64 tok/s / 34 min).**  The fix makes the gather dtype-generic (i8/i4 per-32 fp16
scale plane, `qsa_half_trunc` reproduces ggml's f16 truncation so the device
pool is bit-identical) and, past ~80k, stages only the current layer's pool to
one per-device f16 buffer in 16-row tiles (a per-layer f16 pool does not fit
beside the 1.3 GB i8 KV + full-residency bank; a 128-row tile is 2^27 work-items
Level Zero rejects at the final chunk).  Per-chunk total then grows 1.14x
instead of 340x, `sel` flat at 23-36 ms: **128k 63.7 -> 438.6 tok/s**.  128k is
now expert-bound (~2 s of the ~2.5 s chunk is the routed-expert prefill); the
staged `upd` is the last growing QSA term (~15%).

Decode is unchanged (host selector on the synced pool): 22.8 tok/s at 16k,
17.4 at 64k (the decode QSA `copy` is host-blocked-on-device time, so removing
it does not move a device-bound MoE step; **long-context tg is MoE-bound, not
QSA-bound** — see the GPU-overlap blocker in §4.4.3.2).  The per-chunk device split after the
optimisation (PF_QSA_PF_SYNC, a serialising diagnostic): indexer 177 ms, update
3, score+topk 30-42, gather+attn enqueue 70, against 262 / 215 / 150-367 / 72
before.  The 2064-token `test_decode_vs_prefill` case is byte-identical with and
without the path; the batch kernels are unit-tested against their single-token
forms.

#### 4.4.4 Opt-in settings (non-default)

| setting | measured | note |
|---|---|---|
| `PF_Q4_GEMV8_SPLIT_ROWS=4096` (with `PF_Q4_GEMV8_WPR=8`) | depth 512, 96-token greedy: 84.8-85.1 vs 88.6-88.7 ms/step | -3.8 ms (4.2 %); changes the sum order and flips a near-tie (KL 4.9e-5 at step 12) |
| `PF_Q4_HEAD_W4=1` | same 96-token cell: head span 1.885 -> 1.006 ms; decode -0.879 ms/token | reads the native-u4 head store; lossy (KL 0.0165 at step 12); the first decode step pays ~12 ms |
| `PF_QSA_SEL_DEV=1` | 3.6k: +3.1 ms/step; 14.6k: a wash | correct (512/512 pools, identical 32-token stream); its device work contends with the routed experts |
| `PF_Q4_Q5SB=1` | Q5_1 down: 0.1797 -> 0.2073 ms/layer | byte-neutral 128-value panel repack; bit-identical but slower |
| `--q4-tail-skip 7` | 3.6k: 105.8 ms/step (9.45 tok/s) | drops a miss whose best batch rank is >= 7; approximate (can flip a near-tie) |

The default is 0 (the exact expert set); `--q4-tail-skip N` / `PF_Q4_TAIL_SKIP=N` opts in (1..9
meaningful).  Every row in this table was measured on the same A/B binary as the default cell it
is compared with.

#### 4.4.5 The GSQ-RCO-Q2_0 quant

`Qwen3.8-Flash-Next-GSQ-RCO-Q2_0` (2 shards, 63 GiB) stores its 512x3 routed expert tensors,
most shared experts and a few attention projections as mainline GGML `Q2_0` (type 42: 64 values
in 18 bytes, one f16 scale and 16 bytes of 2-bit codes, `(code-1)*d`).  The parser, host/device
dequantizers, generic GEMV, MoE gate/up/down kernels and the expert bank accept the type;
`ple_conv1d` also ships as f16 and is converted once at load.  OneDNN's exact int8 conversion
stores each 2-bit code as `int8` with the block's f16 `d` as its scale, so no weight value is
rounded.

Same 2x A770, AOT Release (`acm-g10`), 608-token prompt, 48 decode tokens, `--layer-map
0-19:gpu.0,20-47:gpu.1 --moe-vram-mb 17500 --cpu-threads 28 --kv-type f16 --max-slots 16 --ctx
4096`, `PF_PREFIX_CACHE=0`:

| quant | prefill (608 tokens) | decode | bank |
|---|---|---|---|
| UD-Q4_K_XL | 12.6 s (48.3 tok/s) | ~95 ms/token | 104 slots/layer |
| GSQ-RCO-Q2_0 | 30.6 s (19.9 tok/s) | ~225 ms/token | 237 slots/layer |

The bank stops being the limiter: Q2_0's expert planes are 31.6 GiB, so 237 slots/layer fit in
the same 17.1 GiB budget and decode misses 0-1 pair per layer (`gu=0.3`, `dn=0.2` ms/layer).
The cost moves to the dense token mixer (`pre=2.7` ms/layer under `PF_Q4_HOT_TIME=1`, against
0.4 for Q4_K_XL) and to the Q2_0 shared experts.  The exact int8 dense conversion recovers ~7%
(225 -> 213 ms/token; 47.0 -> 43.6 s end to end).  A dedicated exact Q2_0 decode/prefill GEMV
(`q2_0_gemv_launch`, one lane per eight consecutive values of a single 64-value block, two
16-bit weight loads) and a vectorized typed GEMV for F16/BF16/Q3_K/IQ4_XS (`gemv_dec_vt_launch`,
with a K-split variant) were added and unit-tested (`test_q2_0_gemv`, `test_gemv_dec_vt`).
Neither moves the end-to-end number: the Q2_0 kernel is opt-in and the typed kernel measured
**slower** than the generic path (214 -> 245 ms/token), so both default off.  Synthetic
microbenchmarks of the typed kernel lose to the generic path for Q3_K/IQ4_XS/BF16 even with
WPR=8. Decode ablations on the same AOT binary: `PF_Q4_ABL_NOGEMV=1` removes only 38 ms/token
(211 -> 174); `PF_Q4_ABL_NOMIX=1` removes none; `PF_Q4_DNNL_DEC=1` and exact-Q2_0 prefill
routing also move nothing.  The Q4_K_XL baseline is ~85 ms/token, so even a perfect dense-GEMV
kernel would leave Q2_0 at ~174 ms/token, above the 2x target (~43 ms).  The missing native
stores were added as opt-in A/B paths: `q3t` (Q3_K), the exact Q2_0 store in `w2t`, and an
f16-round-trip-gated BF16 store.  All-native decode measured ~225 ms/token against ~211 for the
default path; Q3 alone measured ~219 against ~207, and the BF16 store accepted no tensor on this
model because its f16 round-trip is inexact.  No lossy switch was used for any cell above.

Detailed logs - the QSA stages, the 2-row breakdown, tail-skip, the MTP no-go, the prefill
ceiling, the per-stage budget and the dead ends - are in
[`design/18-qwen4exp.md`](design/18-qwen4exp.md) §4, §6, §7 and §9.

### 4.5 On the Arc 140V (Lunar Lake), one card

`--layer-map 0-39:gpu.0`, i8 KV, `PF_W4_GROUP=32 PF_W4_ALL=1 PF_PREFIX_CACHE=0`, u4 dense + u4
LM head + the resident u4 gate/up bank and the down int8 bank (the `PF_MOE_BANK_AUTO` governor
keeps both only when they fit; see [AGENTS.md](../AGENTS.md) *Long context on the Arc 140V*).
Prefill is the `e2e_ttft` of a prose prompt minus the first token; decode is the SSE
chunk-to-chunk rate, 32-vs-288 differencing, temperature 0.

| cell | prefill | rate | decode | vs OVMS |
|---|---:|---:|---:|---:|
| 3.4k prompt | 5.35 s (best of 3, warm) | **641 tok/s** | ~30 tok/s | 1.17x / 0.76x |
| 11.5k | 21.3 s | ~540 tok/s | ~23 tok/s | 1.14x / 0.68x |
| 24k | 51.6 s | ~466 tok/s | ~19 tok/s | 1.17x / 0.70x |

The 11.5k/24k prefill cells predate the `moe.gu_tile=32`/`dn_tile=96` sweep (-4.6% at 3.4k), so
the shipped build is a little faster than the column.  OVMS (OpenVINO GPU plugin, int4 group-64
everywhere, FP32 MatMuls) is **~550 tok/s at 3.4k** / 473 @11.5k / 398 @24k: the prefill is
**1.14-1.23x** the reference engine and the decode is **0.68-0.76x**, because our per-token
stream is 2.07 GB of mostly 0.625 B/w u4 against its ~0.54 B/w int4 plus a smaller non-stream
share.  Decode's own split: dense 1.20 GB (13 ms), routed bank 0.87 GB (11 ms), GDN 2.0 ms
(state floor), router 1.1, attention 0.7, norm 0.6 and ~4-5 ms host/launch/sampling - 70% of the
step is the weight stream at 87-92 GB/s of the 107.4 GB/s measured peak.

Context capacity on this part is in [AGENTS.md](../AGENTS.md) *Long context on the Arc 140V*
(the device's 28.12 GiB is not enforced by Level Zero; 448k at i8 / 896k at i4 are the safe
maxima, 262k the trained window).

#### 4.5.1 The 35B deployed with the vision projector and 8 slots

`Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` + `mmproj-BF16.gguf`, one Arc 140V, inside the project worker
image (Ubuntu 26.04 runtime, AOT `lnl`): `--layer-map 0-39:gpu.0 --ctx 16384 --kv-type i8
--max-slots 8 --cpu-threads 8`, `PF_W4_ALL=1 PF_PREFIX_CACHE=0`, OpenAI server on `:8080`. The
`PF_MOE_BANK_AUTO` governor keeps the u4 gate/up bank and keeps the down plane **raw** here:
vision (866 MiB), 16k KV and 8 recurrent-state slots do not fit both banks, and the shed is the
documented +13.7% prefill cost, not a regression.  The deployed image is `lnl-aot-2026.2`, and
its text and image APIs work.

| cell | measured |
|---|---:|
| 3.4k prose prompt, warm | **546.4 tok/s** (first request 434.7 tok/s) |
| 10.3k prose prompt (10 273 tokens), warm | **522.6-523.9 tok/s** |
| short-prompt decode | **30.5 tok/s** (3.4k) / **27.1-27.2 tok/s** (10.3k) |
| 8 concurrent text requests | **44.4 tok/s aggregate** (4: 32.5) |
| 2 concurrent image requests | both correct (`hello`, `red`), 18.6 s wall |

**The 641 tok/s both-bank figure is not reachable with image input on this part**: keeping both
banks leaves ~1.5 GiB and the 866 MiB projector plus activations turns the shared-memory
overcommit into `UR_RESULT_ERROR_DEVICE_LOST`, which is the failure mode AGENTS.md warns about.
The governor sheds the down plane here, at the documented 13.7% prefill cost.

Image results on the same build: a 768x768 rendered word reads correctly (`WORLD`, `HELLO` ->
`hello`); a 1024x1024 three-line image reads `Hello World 2025` where the rendered text is
`HELLO / WORLD 2026 / QWEN TEST`. That is **not an engine bug**: a CPU `llama-mtmd-cli`
reference on the same GGUF + mmproj also read the first two lines only and invented the third
(`HELLO`, `WORLD`, `WORLD`), so the remaining error is the Q4_K_M model.  A 384x384 image (144
merged tokens) is below the model's reliable grounding floor and misreads; llama.cpp prints the
same warning and recommends >=1024 image tokens.  The Qwen3-VL preprocessing floor is now the
official `shortest_edge = 65536` (`vision_hparams::min_pixels`), which is not enough to upscale
a 384x384 image (147k pixels) but is the correct reference value for smaller inputs.

This deployment is the first image test of the Qwen3.5-family text path on this part and it
found the interleaved/blocked M-RoPE discriminator bug recorded in [AGENTS.md](../AGENTS.md)
*Invariants and gotchas*: with the old heuristic the same 768x768 `WORLD` image read `VOWEL`,
and a 384x384 `WORLD` read `BQ`.

## 5. Qwen3.8-27B — the dense model

`Qwen3.8-27B-UD-Q4_K_M.gguf`, `qwen35`: 64 layers, 16 full-attention (24 query heads over 4 kv
heads, head_dim 256) and the rest Gated DeltaNet, 15.4 GiB of weights, `--layer-map
0-31:gpu.0,32-63:gpu.1`.

### 5.1 By context depth, one stream

`dev/bench_tg <gguf> <depth> 64 3 0-31:gpu.0,32-63:gpu.1`, one process per cell,
i8 KV, `PF_PREFIX_CACHE=0`.

| depth | ms/step | decode |
|---:|---:|---:|
| 1 024 | 66.3 | 15.08 tok/s |
| 4 096 | 67.2 | 14.88 tok/s |
| 8 192 | 68.5 | 14.60 tok/s |
| 16 384 | 71.1 | 14.06 tok/s |

The **isolated 512-token prefill** from an empty KV (`bench_pf`, 5 reps) is **507 tok/s** (1.010
s, the mean 504), argmax 4821.

* **The decode is linear in depth, with a slope 2.2x the 35B's.**
  `ms/step = 66.0 + 0.313 us * depth` (the same fit as [§8](#8-what-the-curves-mean))
  predicts 67.2 at 4 096 and 71.1 at 16 384, matching the table.  The floor is
  the weight pass (66.0 ms — the 27B reads 15.4 GiB per token) and the slope is
  the attention: the 27B's 16 attention layers have head_dim 256 over 4 kv
  heads, so the decode's kv-head read is re-read 6 times per layer.  The depth
  sweep with the older prefill columns is in [§10](#10-history-superseded-cells-and-builds).

### 5.2 By batch size, at depth 512

AOT Release, one process per configuration, fixed ~372-token prompts, 128 forced greedy tokens,
i8 KV, `--ctx 131072`, `--layer-map 0-31:gpu.0,32-63:gpu.1`, `PF_PREFIX_CACHE=0`,
`SYCL_CACHE_PERSISTENT=0`, aggregate output tok/s = tokens / first-to-last-token window, mean of
2 reps.  Batch streams are not byte-compared (documented concurrency nondeterminism); N=1
streams are byte-identical across all three arms (SHA256 `0f8bb50b...`).

| configuration | N=1 | N=8 | N=16 |
|---|---:|---:|---:|
| old (`PF_GREEDY_DEV_ARGMAX=0 PF_NAT_BIG_ALL=0`) | 14.84 | 41.99 | 30.00 |
| greedy argmax only | 15.37 | 46.94 | 32.38 |
| current default (both on) | 15.36 | 47.00 | 40.18 |

N=16 is the row where the old k5/cb4 oneDNN fallback used to cut aggregate throughput by 28%
(the old table is in [§10](#10-history-superseded-cells-and-builds)).

The device greedy argmax is **default on** (`=0` opts out): it reuses `mtp_argmax_launch` with a
separate `d_greedy_argmax_` scratch and is gated to pure greedy — guided grammar, penalties,
bias and logprobs fall back to the host sampler.  Against the host sampler it measures 15.38 vs
14.85 tok/s at N=1 and 46.79 vs 41.75 tok/s on the N=8 server; greedy streams are
byte-identical. AOT Release validation: 9 correctness cells, all RC=0.

`nat_gemm_big` is also **default on** (`PF_NAT_BIG_ALL=0` opts out): it extends the native path
to Q5_K and codebook stores above 13 rows, removing the oneDNN expand+int8 fallback.  At M=16
the k5 GEMV has rel err ~4.3e-4 and cb4 ~7e-8 against fp32, within the file's 2e-3 tolerance;
four fixed greedy prompts (code, technical, story, JSON/KG extraction) are byte-identical at
N=1, including the extraction fact set, and N=8 output multisets are equal apart from request
ordering.  Near-tie margins may move without changing argmax.

### 5.3 Batched at depth 16 384

| N | prefill | decode (aggregate) | ms/step |
|---:|---:|---:|---:|
| 8 | 823.7 tok/s (8 × 16 256 tok, 157.889 s) | 41.07 tok/s | 194.80 |

Against the same batch at depth 512 (62.48 tok/s, 128.05 ms/step), the batched decode is **34 %
slower** at 16k of context — and it is 52 % slower than the *single-stream* decode at 16k (12.26
tok/s, 81.55 ms/step), i.e. at 16k of context the eight rows have stopped paying for each other:
the attention over the 16k KV dominates and does not amortise over the batch the way the weight
pass does.

### 5.4 DeepSeek-V4.1-Flash (deepseek41)

The reference file is `DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS` (40 layers, 64x512 MLA,
group-shared compressed KV, 384 experts top-6, Engram).  It does **not** fit the 2x16 GB cards:
155 GiB of text weights plus a 110 GiB Engram table.  The measured path is therefore the host
forward (CPU backend, i9-10940X, 28 threads), with the vision tower on the A770; the GPU engine
path and its numbers are in [design/23-deepseek41.md](design/23-deepseek41.md) and are added
here once its benchmark is recorded.

Conditions: `--device cpu --ctx 512 --max-slots 1`, greedy (`--temp 0`), model fully in the host
page cache, one process per cell.  The first forward of a process pays the one-time f32
dequantization of the ~5.7 GiB dense weights (~14 s); later requests reuse it.

| cell | result |
|---|---|
| raw completion `The capital of France is` | ` Paris.` (ids 11111, 16, 1) |
| first prompt (5 tokens), incremental | ~14.3 s, then **0.93 s/token** steady |
| same, whole-sequence recompute (`--naive`) | 2.87 s/token (grows with T) |
| confident prompt `The quick brown fox jumps over the lazy` | ` dog.` + EOS, identical to llama.cpp |
| chat `2+2` / image chat (thinking off) | `4` / `HELLO 123` |
| prefix cache, 42-token prompt (32 reused) | 114.5 s -> **41.8 s** (2.74x), logits identical |
| prefix cache, 12-token exact repeat | 45.5 s -> **17.0 s** (2.68x) |
| vision tower, 640x320 -> 202 tokens | **17.6 s on the bf16 `vit_gemm` path -> ~1.7 s with the default oneDNN int8 linears** (`PF_VISION_DNNL` on by default for `deepseek41v`), cos 0.9996 vs clip. This is a **GPU-queue tower** cell; the CLI `--device cpu` path encodes on the CPU queue, prints the fallback line, measures 18.3 s with `vit_gemm` and a 728 s full-page wall, and still outputs `HELLO 123` |
| vision tower, **27B `qwen3vl`**, 1036x1036 -> 1344 tokens | **37.9 s** with the default `vit_gemm`; **17.5 s** with `PF_VISION_DNNL=1` (opt-in) - see the note below |

The `qwen3vl` row: 27B (`Qwen3.8-27B-UD-Q4_K_M` + `mmproj-BF16`), 2x A770 (`--layer-map
0-31:gpu.0,32-63:gpu.1`), **Release JIT** build, one process per cell, `gen --image` of a
1036x1036 newspaper page, greedy.  The `[vtime]` encode totals are 37915 ms (`vit_gemm`) and
17490 ms (int8), `np=5376 n_out=1344 L=27`.  It stays opt-in rather than default because `n_ff =
4304` is not a multiple of 32, so only qkv/out/up/merger register (`[vtime] dnnl vision:
partial`, 326 MiB) and `down` keeps `vit_gemm`; the host/device probe on a 256x256 synthetic
image is cos 0.9976 / rel-L2 7 % against 1.0 / 1.5e-5 for the exact path (`test_multimodal`'s
5e-3 host/device check fails), and an OCR prompt loses the page masthead while the body text
matches.  `PF_VISION_DNNL=0` disables the path for every tower.

GPU kernel microbenchmarks (one A770, AOT/JIT device code, warm clocks):

| kernel | shape | time | rate |
|---|---|---:|---:|
| IQ2_XXS GEMV | K=5120,N=2304,M=1 | 41.8 us | 72.8 GB/s |
| IQ2_XS GEMV | K=5120,N=2304,M=1 | 37.3 us | 91.4 GB/s |
| IQ2_S GEMV | K=2304,N=5120,M=1 | 38.3 us | 98.8 GB/s |
| mHC mixer | K=20480,N=24,20 iters | 0.045 ms | - |
| MLA attention | 64x512, 128 window + 512 selected | 0.60 ms/layer | - |
| compressor | ratio 2, 8 groups | 0.051 ms | - |
| indexer score | 512 rows, 32x128 | 0.014 ms | - |

The host decode is 1.08 tok/s.  **GPU path (2x A770, with the dense k5 stores; Release JIT, ctx
512, `--device gpu --layer-map 0-19:gpu.0,20-39:gpu.1 --max-slots 1`, greedy, model pages warm
-- one process per cell, the *second* process after a first one faulted the 155 GiB of expert
pages in).**  Prefill-only (`--max-tokens 0`, `PF_DS41_TIME=2 PF_DS41_STATS=1`): 234-token
prompt **172.0 ms/token at 18000 MB** (attn 33.8-35.4 + MoE 130.2-131.7, bank hit 70.3 %) and
**183.8 at 16000 MB** (attn 35.8 + MoE 140.5, hit 67.1 %); a 12-token prompt (`The capital of
France is Paris and the capital of Germany is`, 16 words) reads 262.1 on its first forward and
~200 steady (attn 26.5 + MoE 165.6, hit 58.0 %).  Decode, differenced over 64 forward-only
tokens from an 80-token prompt: **136.1 ms/token (7.35 tok/s)** at 18000 MB.  The dense
projections sum to **28.8 ms/token** (sum of per-call microbench times over 40 layers: `wq_a`
0.117, `wq_b` 0.125, `wkv` 0.024, `wo_a` 8x0.027, `wo_b` 0.123, shared ffn 0.113 ms per layer),
against an `attn` phase of 33.8-35.4 ms that also contains the MLA core.  The batched-dense
alternative, its per-shape oneDNN microbench and the 1.15-1.18x ceiling are in
`design/23-deepseek41.md` ("Batched prefill + oneDNN dense"); no batched prefill is implemented.
The pre-dense-store cells are in [§10](#10-history-superseded-cells-and-builds).

**GPU path (dense k5 stores).**  ctx 512, `--device gpu --layer-map 0-19:gpu.0,20-39:gpu.1
--moe-vram-mb 16000 --max-slots 1`, greedy, one process per cell: dense 5.74 GiB is resident
(3.4 / 2.35 GiB), the bank is 14.6 GiB split across the two cards (card0 20 / card1 22 slots of
its own expert half), the hit rate is **59.8 %**, and each layer's routed experts are split so
both PCIe links upload concurrently, with the 32-token greedy completion **byte-identical** to
the unsplit path.  Recommended 18000 MB for text-only (ctx 32768 still fits) and 16000 when the
vision tower must fit.  Contexts 512..262144 allocate at 16000 MB (1.4-1.7 GiB free per card;
the unused generic paged-KV pool - 10.6 KB/token/card, 1.28 GB/card at 128k - is no longer
allocated; text-only 19000 is the measured max).  Correctness on the same build: ` Paris.`, chat
`2+2` -> `4`, image (640x320) -> `HELLO 123` with the vision tower. Token batching of the MoE
does not amortize because 384 experts with top-6 leave ~1 pair per expert over a chunk.  The
A770 does have XMX and the current oneDNN (3.13.2) uses it: `jit:xe_hp:gemm:any` measures 41-44
T-MAC/s plain s8 / 22-30 grouped at M=512 here; the per-token M=1 walk cannot use it for prefill
without a chunked forward (see design/23-deepseek41.md's Phase 2 note), and the MoE's IQ2 format
blocks s8/u4 without tripling the bank footprint.

**Dense oneDNN stores.**  The dense Q5_K linears ran at 110 GB/s through the raw fp32-dequant
GEMV (`gemv_dec_vec_kernel<13>`).  They now use the native k5 store (0.75 B/w, exact values, 249
GB/s at M=1) through a **decode-only** per-device `dnnl_gemm`; Q8_0 -> int8 is an opt-in A/B
that measured neutral.  Conditions: 2x A770, JIT `build-ds41-jit`, ctx 512, `--layer-map
0-19:gpu.0,20-39:gpu.1 --moe-vram-mb 18000 --max-slots 1`, greedy, one process per cell,
interleaved 3 reps; decode is the difference of two generation lengths over an 80-token prompt +
64 **fixed** ids (so both arms compute the same tokens; the sampled streams diverge at an EOS
near-tie after 9 tokens and would route different experts).

| cell | raw (`PF_DS41_DENSE_STORE=0`) | k5 store | delta |
|---|---:|---:|---:|
| decode, ctx 512 (ms/token) | 171.9 | **124.3** | -27.7% |
| prefill, 320-token prompt (ms/token) | 180.3 | **133.2** | -26.1% |
| decode, 3.6k depth (ms/token, 1 rep each) | 208.0 | **186.2** | -10.5% |
| k5 + Q8_0 int8, decode ctx 512 | - | 125.0 | Q8 neutral |
| engine ctor (startup) | 5.0 s | 16.2 s | k5 packing |
| CLI reference cell, wall | 9.0 s | 20.3 s | incl. startup |
| dense-store VRAM | - | +1.2 GB total | bank slots unchanged |

Per-phase (`PF_DS41_TIME=2`; waits inflate the absolute): the 320-token prefill is attention
87.1 + MoE 87.8 raw vs attention **49.9** + MoE 85.6 with the store; the steady decode is
attention 84.5 + MoE 103.3 vs attention **50.1** + MoE 97.7.  Exactness: the k5 weights are
exact, but `gemm()`'s M=1 branch quantizes the activation per 32 values, so the dot is not the
fp32 one - the reference cell's 32-token text is identical (` Paris.`) and two of three other
natural prompts are identical, while a forced stream flips at a 0.08-logit near-tie (455 vs EOS)
after 9 tokens.  `PF_DS41_DENSE_STORE=0` is the exact arm. Hot-set calibration (`PF_DS41_CAL=1`)
remains opt-in (a net loss for short generations).

### 5.5 i4 K Hadamard rotation (`PF_KV_ROT`)

The i4 K cache has one f16 scale per 32 head dims; a head vector with a few outliers makes one
scale dominate its group.  The rotation applies a normalized Walsh-Hadamard to Q and K before
the K store (orthonormal, so the attention dot product is unchanged; V is not rotated).  The
default is on for i4 on the GPU (`attn.kv_rot = 1`), opt-in on the CPU (`PF_KV_ROT=1`), and
`PF_KV_ROT=0` is the A/B.

Conditions: 27B Q4_K_M, 2x A770, Release JIT, `--layer-map 0-31:gpu.0,32-63:gpu.1 --ctx 20480
--kv-type i4:i8 --max-slots 2`, `PF_PREFIX_CACHE=0`, the 12,288-token prompt whose reply is 5
tokens (`{"facts":[]}`), one process per arm, three requests per arm.

| arm | request wall (12k prompt + 5 tokens) |
|---|---:|
| `PF_KV_ROT=0` | 24.4 / 24.6 / 24.9 s |
| `PF_KV_ROT=1` | 24.8 / 24.9 / 25.4 s |

The rotation is ~0.4 s of a 24 s request (~1.7%, mostly prefill); the decode FWHT is below the
request noise.  Accuracy: on the same K dump the i4 relative-L2 reconstruction went 0.1132 ->
0.0965 (-14.7%; per layer 8-24%) and the prompt's "good" section label went 0/3 empty -> 3/3
facts.  The "bad" section label still returned `{"facts":[]}` 3/3 under i4 with the rotation;
`i8` returns facts 4/4, so the rotation is an i4 improvement, not a substitute for i8.  The 27B
`i4:i8` `test_decode_vs_prefill` is 8/8 split OK; the 0.8B `i4:i8` is 8/8 on the GPU, the CPU
default (rotation off) and the default GPU+CPU hybrid.  See
[design/05-kv-cache.md](design/05-kv-cache.md) §7.1 and AGENTS.md.

**TurboQuant/PolarQuant/QJL was evaluated offline on the same K dump**, because the available
llama.cpp implementations cannot run this model: upstream master has no TurboQuant KV type (only
the Hadamard rotation), and the `tq3_0` fork (Algorithm 1, 3.5 bpw, no QJL) fails to load the
27B (`missing blk.64.ssm_conv1d.weight`; its base predates the file).  Attention-score relative
error with a random isotropic q, 16 full-attention layers x 2048 vectors: `i8` 0.00044, `i4`
0.00798, `i4`+Hadamard 0.00681, 4-bit TurboQuant MSE 0.00646, 4-bit MSE+QJL 0.00596, 3-bit TQ3
0.01231 (worse than `i4`), 3-bit+QJL 0.00975.  The QJL adds only 5-10% and the best 4-bit+QJL is
still 13.5x `i8`; the TQ3 is worse than the existing `i4`.  So the full 3-4 bit TurboQuant does
not fix this near-tie - it is a capacity tool.  Keep `i8` for KG extraction; the implemented
Hadamard rotation is the low-cost `i4` improvement.

## 6. Speculative decoding

Both speculative paths are **single-request** paths: they take the whole engine for the
generation, and they do not compose with batching — the server keeps them off by default
(`PF_MTP_SERVER=1` restores the MTP one for a strictly single-request workload).  Both
speculative paths run after the recurrent-state stride fix.

### 6.1 MTP — the model's own NextN head

`dev/bench_mtp <gguf> <layer-map> 128 4 3`: one engine, one load, the plain decode and the
speculative decode over three prompts (technical / story / code), 128 tokens each.  The plain
decode is prompt-independent within noise (69.70 ms/token here; 67.2 / 67.3 / 70.7 on the same
three prompts), so it is quoted once.

| prompt | plain | MTP k=4 | speedup | acceptance |
|---|---:|---:|---:|---:|
| technical explanation | 69.70 ms/token | **39.25 ms/token** | 1.78x | 1.84 |
| story opener | 69.70 ms/token | **52.63 ms/token** | 1.32x | 0.84 |
| code continuation | 69.70 ms/token | **36.46 ms/token** | 1.91x | 2.08 |

(the acceptance column is the engine's own `acc` (`PF_MTP_TIME=1`): 1.84, 0.84 and 2.08 on the
three prompts)

Re-measured on the bench box (AOT, 2x A770, greedy, `Explain in detail how attention works in a
transformer model, step by step.`, **400 generated tokens**, one process per cell):
**69.8 ms/token plain, 47.7 ms/token with MTP k=4 = 1.46x**, and 63.0 ms/token at k=2 (1.11x).
The plain figure matches the table above (69.70), so the difference is the depth: at 400 keys the
verify's attention costs more than a 128-token decode's, and the speedup shrinks with it.  The
acceptance is what moves, and the acceptance is prompt-dependent.

**Acceptance, not the engine, is what moves the speedup.**  The cycle is nearly constant across
the three prompts — `draft` 13.9-16.2 ms, `verify` 82.9-84.1 ms, `commit` + `rollback` 1.2 ms,
~106 ms every time — while the speedup spans 1.32x-1.91x.  Nothing about the engine differs
between those cells; only how many of the four drafted tokens the NextN head got right.  The
ceiling on the speedup is `1 + acceptance`, so a drafter that accepts 2.08 drafts per cycle
cannot beat 3.08x no matter how cheap the cycle gets.

### 6.2 DFlash2 — the block drafter

A second drafter with a different structure: the draft GGUF's own 5-layer head runs **one
non-causal forward** over `[anchor, MASK x (n_max)]` in a private K/V ring, and a selector
scores the top-K candidate sets per block position plus every ordered pair, so the host walks
one coherent path through the lattice instead of re-drawing per token.  It needs a matching
draft GGUF (`--spec-draft-model`).

The numbers below are the record of what the drafter costs.  `n_max` is the draft tokens per
cycle and the ceiling on the speedup is `1 + acceptance`:

| `n_max` | 1 | 2 | 3 | 4 | **5** | 6 |
|---|---:|---:|---:|---:|---:|---:|
| acceptance | 0.92 | 1.80 | 2.84 | 3.46 | **4.25** | 5.05 |
| ms/token | 46.1 | 33.8 | 26.1 | 24.0 | **21.8** | 20.1 |
| verify ms | 74.3 | 78.4 | 82.3 | 87.1 | **92.4** | 97.4 |

`n_max=5` is the shipped default, and the *prompt* is the headline:

| prompt at `n_max=5` | acceptance | ms/token | vs its own plain baseline |
|---|---:|---:|---:|
| code continuation | 4.25 | 21.8 | **3.08x** |
| technical explanation | 2.19 | 35.8 | 1.88x |
| story opener | 0.49 | 77.0 | **0.92x — slower than no drafter** |

At an acceptance of 0.49 each cycle emits 1.49 tokens for a 114 ms cycle, which is strictly
worse than the 70 ms plain step, and **no `n_max` rescues it** — the whole sweep above is worse
in ms/token than 21.8 on the story prompt. Acceptance has to be checked per workload before
enabling this, and a single speedup figure for the drafter is not a property of the drafter.

### 6.3 The quality criterion: the margin oracle

A speculative path must not change what the model says, but "the same token sequence" is the
wrong criterion for a path that changes the floating-point summation order: the verify is a
**batched** forward and the plain decode is a **single-row** one, so the two sum in a different
order and can differ in the last bits.  Where the target's own top1-top2 gap is small, the
argmax can legitimately flip.

So the criterion is not "the streams are identical" but "**every difference is a difference the
model was already indifferent to**", and it is measured, not assumed.  The engine records the
target's own top1-top2 gap at every emitted token (`engine::spec_margins`,
`src/engine/spec/spec_quality.h`); `tests/engine/spec_oracle.h` decides:

* a difference at a step whose gap is **below 2** is a near tie — benign;
* a difference at a step whose gap is **>= 2** is a regression: the target was confident and the
  speculative path disagreed, so the verify's state or its forward is wrong;
* the branch must stay as decisive as the baseline (median margin), must not be degenerate, and
  must keep the answer's content (word-level overlap).

Only the **first** difference is a gate: after it the two runs condition on different prefixes,
so their margins answer different questions and a later "confident" difference is a consequence
of the first, not independent evidence.

Measured (27B / 2x A770, 64 generated tokens, `test_spec`):

| path | prompt | first difference | the target's own gap there | verdict |
|---|---|---:|---:|---|
| MTP | short | none | — | identical |
| MTP | long | token 39 | **< 0.001** (an exact tie) | near tie — benign |
| DFlash2 | short | token 32 | **< 0.001** (an exact tie) | near tie — benign |
| DFlash2 | long | none | — | identical |

Both paths are also **reproducible**: two runs of the same configuration in one process agree
token for token (the earlier "not deterministic" report was the byte-identity check tripping over
a tie, not a scheduling dependence).  So on the 27B the two speculative paths differ from the
plain greedy stream **only where the target's own logits are tied** — which is the strongest
form of the near-tie contract, and the reason both paths can be enabled.

The Inkling-2 DSpark path is stronger still: over 96 tokens it reproduced the plain greedy
stream **token for token** (`test_inkling2_spec`).

## 7. The ONNX document pipeline

A different workload from everything above: the document pipeline's ONNX models (a layout
detector, a text detector and recogniser, two table structurers, a formula recogniser), run by
`sycl-infer-onnx` on one device. The numbers are the service's own operator timing
(`SI_ONNX_TIME=1`), and the conditions are: **one Arc A770 16 GB**, a JIT Release build
(`-DSI_ONNX=ON`), one 800x800 page, a warm service.

### 7.1 The layout detector, by operator

| what | time |
|---|---:|
| the whole model | **129-141 ms** |
| the `Conv`s (118 of them, oneDNN) | 93 ms |
| the `TopK` (300 of 13 125, three calls) | **4 ms** |
| the `MatMul`s (123, plus the bias/activation epilogue) | 9 ms |
| the `Concat`s (140 of them) | 5.5 ms |
| the `LayerNormalization`s | 3.3 ms |
| the `Transpose`s | 3 ms |
| the `Add`s | 1.9 ms |
| the mask-to-box head (one `MaskBox` scan) | 0.2 ms |
| the `GatherND` (12 million elements) | 0.7 ms |
| the first call, with the runtime's JIT and weight upload | ~1.2-1.4 s |

The service's call is **129-141 ms at batch 1** (146 ms per page at batch 2). The pipeline's
config drops the 48 MB mask output (`drop_outputs`), so it never crosses the wire; the executor
now holds 443 MiB at batch 1 instead of 911 MiB, because the mask branch is one scan and the
reshapes borrow their input buffers.  The full table and the dead ends are in
[`design/17-onnx-service.md`](design/17-onnx-service.md).

### 7.1.1 The oneDNN convolution policy (`PF_ONNX_CONV_DNNL`)

The convolution primitive has its own policy; the default is **1** (build from the second
sighting of a (weight, N, geometry) key, and only for `N >= 8`).  Conditions: one Arc A770 16
GB, Release **JIT** build (`-DSI_ONNX=ON`), warm page cache, one process per cell.  The document
is a 101-page annual report, the pipeline's default batches (layout 16, OCR det 32, table
structure 64), and `RapidDoc`'s in-process `libsycl_infer_onnx` backend.

Whole document (Markdown md5 `2f49cef6...` in every cell):

| policy | first run (pays first-use JIT) | warm run | vs policy 0 |
|---|---:|---:|---:|
| 0 (`PF_ONNX_CONV_DNNL=0`) | 109.9 s | **101.0 s** | - |
| **1 (default)** | 108.3 s | **98.8 s** | **-2.2 s (-2.2%)** |
| 2 | 119.3 s | 109.3 s | +8.3 s (+8.2%) |

Isolated model calls, steady state (best/typical of 5-6 reps):

| model | batch | spatial | policy 0 | policy 1 | delta |
|---|---:|---|---:|---:|---:|
| layout (`pp_doclayoutv3`) | 2 | 800x800 | 383 ms | 383 ms | 0 |
| layout | 4 | 800x800 | 718 ms | 722 ms | 0 |
| layout | 8 | 800x800 | 1 374-1 397 ms | 1 117-1 131 ms | **-19%** |
| layout | 16 | 800x800 | 2 699-2 728 ms | 2 198-2 212 ms | **-19%** |
| OCR det (`PP-OCRv6_det_small`) | 32 | 960x960 | 891-931 ms | 959-1 003 ms | **+7.6%** |

Two things follow, and both are why the default is a policy rather than a flag.  The gain is
**one model**: the layout detector's 800x800 batches (six of the seven calls are batch >= 8; the
5-page tail stays on SYCL), and that is the whole 2.2 s of the document.  The detector is
slightly slower because 61 of its 83 convolutions are 1x1 and already take the oneDNN matmul
path, leaving only the 3x3 remainder to pay the primitive's overhead.  And the `N >= 8` boundary
is measured, not assumed: batch 4 is identical and batch 8 is the first size where oneDNN wins.
Policy 2 applies the primitive to batch-1 crops (the table UNET), which is where its extra 10 s
comes from; its historical second-run md5 flip (one OCR cell) did **not** reproduce on this
document in three consecutive runs, but the speed result alone keeps it opt-in.  `"dnnl": false`
per model is a bigger hammer - it disables the matmuls too - and measures 3 141 ms against the
default's 2 199 ms on the layout batch-16 call.

### 7.1.2 Grouped/depthwise Conv and ConvTranspose: measured, not enabled

Two coverage gaps were priced before any code was kept.  Conditions: one Arc A770 16 GB, Release
JIT; the device time is `SI_ONNX_TIME=1` (a wait after every operator, so **only the shares**
are meaningful), and the kernel cells are standalone launches with the oneDNN primitive warmed.

**Grouped/depthwise `Conv`.**  Group>1 nodes are spread across the whole set (184 in the 13
model files here; 27 in each layout detector, 17 in the OCR detector, 57 in the formula
recogniser, 15 in the classifier, 14 in the recogniser/seal detector, 13 in the orientation
model).  The share was measured on the two that dominate the document's time:

| model (call) | group>1 nodes | share of the operator sum | group>1 ms |
|---|---:|---:|---:|
| layout, batch 16, 800x800 | 27 | 1.0-1.5% | 16 of 1 049 |
| OCR det, batch 32, 960x960 | 17 | 9.0% | 47 of 520 |

(The operator sum is `SI_ONNX_TIME`'s waits; the call's wall time also contains host/upload
work, so the wall share is smaller.)

A oneDNN grouped primitive is expressible with the weights as `[G][O/G][I/G][kh][kw]` (a strided
view of the runtime's `(C,kh,kw,M/g)`); that mapping was checked element-wise against the SYCL
kernel (max abs 4.8e-07), so the rejection is on speed only.  Warm, it is **2x slower** on the
detector's shapes (47 -> 94.8 ms) and **4x slower** on the layout's (16 -> 61.5 ms); the first
call also pays the primitive build.  With a 1-9% share that is not recoverable, so the SYCL
kernel stays and no switch was kept.

**`ConvTranspose`.**  Four calls matter: the OCR detector's 2x2 stride-2 (`C24 -> M24` 240x240
-> 480x480 and `C24 -> M1` 480x480 -> 960x960, pads 0) and the table UNET's 3x3 stride-2 with
pads 1 / output_padding 1 (`C128 -> M64` 36x128 -> 72x256, `C64 -> M16` 72x256 -> 144x512).  A
oneDNN `deconvolution_forward` compared element-wise with `conv_transpose2d_launch` on random
data:

| case | max abs | rel RMS |
|---|---:|---:|
| det 24->24, 2x2 s2 | 4.8e-07 | 7.7e-08 |
| det 24->1, 2x2 s2 | 0 | 0 |
| UNET 128->64, 3x3 s2 p1 op1 | 7.6e-06 | 3.6e-07 |
| UNET 64->16, 3x3 s2 p1 op1 | 5.3e-06 | 2.7e-07 |
| grouped 8->12 (g4), 3x3 s2 p1 op1 | 8.9e-08 | 4.4e-08 |
| dilation 2, 3x3 s1 p1 | 2.4e-07 | 1.0e-07 |

The mapping that makes them agree is in [design/17-onnx-service.md](design/17-onnx-service.md):
oneDNN's deconv weights are `[dst][src][kh][kw]` (the transpose of ONNX's ConvTranspose weight),
and `padding_r = pads_end - output_padding` (oneDNN has no output padding).  Warm kernel cells
(SYCL -> oneDNN): detector 24->24 **78.8 -> 12.3 ms (6.4x)**, detector 24->1 12.7 -> 12.2, UNET
128->64 **5.24 -> 0.19 (26x)**, UNET 64->16 **2.56 -> 0.65 (3.9x)**.

The document, however, goes the other way.  Its 528 deconv calls mix batch-1 table/UNET crops
(80x80 -> 160x160 and similar, where the kernels cost 0.05-0.5 ms) with the detector's batch-32
calls, and every oneDNN call must be waited for before the caller's next SYCL operation (a
oneDNN stream is not ordered against a following `memcpy`; without the wait the output reads
zeros, 3/3 reproductions).  That wait drains the oneDNN convolution work queued behind it: the
instrumented run logged **8.4 s of deconv time over the document** (a 41.8 ms first call of a
shape, 3.7 ms steady on one detector shape whose standalone kernel is 12.3 ms), and the wall is
+4.8 s:

| 101-page document | warm | Markdown |
|---|---:|---|
| SYCL deconvolution | **63.3 / 63.7 s** | identical |
| oneDNN deconvolution | 68.3 / 68.1 s (**+7.5%**) | identical |

(The in-process harness here batches differently from §7.1.1's 98.8 s cell and the 63-67 s arms
run with `formula_enable=False`; the formula-on arms are 66.4 s (SYCL) and 71.4 s (oneDNN), so
only the within-session delta is compared.)  OneDNN also refuses a primitive for one
constructible shape, `N=32 C=24 480x480 -> M24` (`N<=16` works).  The batched-call win is real,
but the document does not batch its deconvolutions and an 8% end-to-end regression is not a
default, so `exec_conv_transpose` keeps the SYCL kernel and the code was reverted.

### 7.2 The formula recogniser

The only model here whose loop runs the body (1 742 operators) per iteration: **145 ms per
iteration**, against ONNXRuntime's 12.4 on the same input.  Its output is integer-equal to
ONNXRuntime's on five real formula crops.

### 7.3 What the ONNX path taught, in one line each

* A selection that is quadratic in `k` looks like a hang: the layout model's
  `TopK` was 60 seconds a page before the sorted-insertion rewrite (10.5 ms);
  a 64-bit rank-key radix select now does the three layout calls in 4 ms.
* A device wait per operator costs the pipeline its depth: the guard band and
  the per-operator wait were 2.7x the formula model's device time.
* A value that no operator of a graph reads still has to stay alive when a
  subgraph reads it (the outer scope), and the copy has to set the tensor's
  own device pointer.
* A `CumSum` is not a `Reduce`; an `If` branch may declare a constant as its
  output; and an operator inside a branch must not be skipped as "constant".

### 7.4 The MinerU vision tower and two-step page extraction

The other document workload: MinerU2.5-Pro-2605-1.2B (`qwen2vl`: a Qwen2-VL dense decoder behind
a 32-layer, 1280-wide vision tower with 80-wide heads), run as the two-step extraction
(`sycl-infer-mineru`, the standalone `tools/mineru/` reference client).  Conditions: **one Arc
A770 16 GB**, AOT Release (`acm-g10`), clocks fixed at **2400 MHz** (`xpu-smi config -d 0
--standby never`), a quiet window, one 1036x1036 page (`layout_original_image_01.png`, 21
blocks), greedy, `--max-tokens 1024` per call (256 truncates the layout decode to 11 blocks),
one process per rep.  The page md5 was re-baselined after the sampler presence/frequency
penalty-sign fix; `--max-tokens 1024` and the AOT/JIT builds agree.  Warm page cache unless
stated: a concurrent GPU job time-slices the card and inflates a run up to 50x.

| phase | warm |
|---|---:|
| startup + text model load | **1.65 s** |
| layout vision encode (5476 patches -> 1369 tokens) | **2.49 s** |
| - attention (32 layers) | 2.10 s |
| - GEMM + other | 0.39 s |
| layout text prefill (1394 prompt tokens) | **0.26 s** |
| layout decode (463 tokens) | 3.16 s |
| 21 content blocks (vision + text, summed) | **2.77 s** (vision 1.31, text 1.93) |
| page text decode (676 tokens) | **4.60 s** (6.81 ms/token) |
| **page wall** | **10.99 / 11.23 s** (11.08/11.12/11.28) |
| cold file cache | **11.89 / 12.28 s** |

The output is the reference output at every step: page md5 `c79d2d222d6d90763f0d25c5ffb5269a`,
21 blocks; text-only `gen` md5 `bfc55c543af1d1aecae5da0b1f9b99e5`; vision self-check cos
0.999104.  The per-stage numbers come from `PF_MINERU_TIME=1` (prep / vision / prefill / decode
/ total per image) and `PF_VISION_TIME=1` (a `q.wait()` per vision stage); both are diagnostics
and the default path never waits there.

Against llama.cpp's SYCL backend (`llama-mtmd-cli`, same page/prompt/model). That build has **no
`llama-server`**, so the pipeline runs one process per image, and each process pays ~7.3 s of
model+mmproj init and ~6 s of SYCL JIT (its persistent JIT cache SIGSEGVs on this driver:
verified, three runs, all `SIGSEGV`):

| | this engine | llama.cpp |
|---|---:|---:|
| layout step, one layout-only process (wall) | **9.03 s** (8.91/9.15) | 28.2 s |
| the same, each process's model load removed | **~7.4 s** | 20.9 s |
| whole page, 21 blocks (wall, one process vs 22) | **11.0 s** | 398.2 s |

So the like-for-like single-request ratio is **3.1x** as run (2.8x excluding the model load each
engine pays).  The llama.cpp cells were measured once (its binary and per-process init/JIT are
unchanged by the engine's later passes); the full-page ratio is dominated by the CLI's per-image
init/JIT, not by its kernels - quote the layout-step figure (2.8-3.1x) whenever a conservative
number is wanted.

**Where the remaining time is, and the ceiling.**  The per-phase floor with the current
exact-order math is about **5.0 s one-shot** (load ~1.0, attention 0.87 traffic / 0.55 compute,
decode 0.9-1.5, vision GEMM 0.75, prefill 0.12, content ~0.5), or ~3.7 s with the process
reused.  The measured 11 s is the **bit-exact** ceiling; the gap to 5 s needs numerical
reordering or batching:

* **decode 4.60 s vs 0.9-1.5 s floor**: 676 tokens x 0.52 GB/token at 76-88
  GB/s.  The narrow N=896 projections expose ~896 warps (~112 of 512 EUs),
  which is the shape's ceiling; split-K/reordered reductions change the token
  stream, and oneDNN M=1 cannot enter the recorded decode graph.
* **attention 2.10 s vs 0.87 s traffic floor**: the exact-order ceiling.  f32
  oneDNN QK/PV reaches 1.59 s but is not the reference summation order and is
  run-to-run nondeterministic; a block-level check found identical content on
  the layout page (1/5 runs moved one text box by 0.001) but **different image
  captions and recognized text on the table page** (e.g. `2020年/2021年` vs
  `29/2020`, `铜箔/HM9000` vs `钢带/HMMHPL`, 2-5 of 14 blocks across runs).
  int8 oneDNN QK/PV (1.38 s) changed the page md5 and was nondeterministic.
  Both stay opt-in/off.
* **content vision**: 21 crops are now encoded in one `encode_device_batch` call
  (`PF_MINERU_BATCH_VISION`, default on; `=0` restores the per-crop loop). RoPE
  and attention stay per crop with row offsets; all linears and per-row kernels
  see the concatenated rows, so oneDNN builds only 1-2 M shapes instead of 21.
  On one A770, AOT Release, unlocked clocks, the 21-crop encode drops from
  **1.13 s to ~0.84 s (-26 %)** and the page wall from **12.09 to 11.75 s
  (-2.8 %)**; the four page md5s are byte-identical to the reference. An
  M-bucket padding alternative was measured **42 % slower** and stays off
  (`PF_VIT_M_BUCKET`, see §10).
* **load 1.65 s vs ~1.0 s**: the remaining int8 conversion (~0.85 s total); a
  preconverted cache was rejected (unversioned key surface / wrong-output
  risk).  `PF_I8_SPLITK` (split-K for the narrow int8 decode GEMV) is off: it
  was bit-exact on both tested pages (2/2 each) but is not guaranteed by
  construction.  `i8_grp_gemv_rows_multi` was rejected for this
  page: its 1-ulp difference from the single-call GEMV changes the stream.

New knobs for this path: `PF_VIT_ATTN=70` (ILP default; 0 = the 32/32/512 fallback, 71/72/73/76
= the other ILP shapes, 51 = f32 oneDNN opt-in), `PF_DNNL_LAZY`, `PF_VISION_COMPACT`,
`PF_VISION_DEFER_QKV`, `PF_LOAD_TIME`, `PF_DNNL_QCHK`, `PF_I8_SPLITK` (off).  The history of how
the page reached this point, including the rejected and opt-in paths, is in
[`design/21-mineru-qwen2vl.md`](design/21-mineru-qwen2vl.md).

### 7.5 Intel NPU: standalone latency and document models

Measured on the Lunar Lake box (NPU 4000 / `Intel(R) AI Boost`, driver 1.38, Level Zero graph
extension 1.18, compiler 8.3, max opset 11).  The runtime is independent: it loads the NPU
through Level Zero and never links OpenVINO. Conditions: Release build, one process per backend,
one request, 10 warmup + 30 timed calls for the tiny graph, static input shapes and FP16 IR
weights for the document models.

Fixed overhead on the checked-in tiny graph (`x[1,4] @ w[4,3] + b[3] -> relu`,
`syi_onnx_run_direct`, all backends returning `y = [0, 0.25, 11.5]`):

| backend | load | mean call | best | worst |
|---|---:|---:|---:|---:|
| NPU (Level Zero graph) | 3 ms | **0.357 ms** | 0.284 | 0.407 |
| CPU (SYCL host kernels) | 133 ms | 0.036 ms | 0.022 | 0.052 |
| GPU (SYCL + oneDNN) | 118 ms | 0.032 ms | 0.031 | 0.038 |

Caching the Level Zero queue, list and fence per graph cut the NPU call from 7.5 ms.  This table
measures launch overhead, not document throughput. ONNX Model Zoo MNIST (`mnist-8.onnx`) also
runs on NPU: its logits match the CPU executor to about 1e-3 (NPU 8.0859 vs CPU 8.0869 for the
argmax class).

Eight real document models were run with static-shape IR assets.  Latency is one request;
accuracy is against the OpenVINO CPU reference on the same input.

| model | input | NPU ms | CPU ms (OpenVINO) | accuracy |
|---|---|---:|---:|---|
| PP-DocLayoutV3 | 1x3x800x800 | 238 | – (project CPU cannot run `Pad`) | class argmax 24% on a real page, 58% on synthetic noise |
| PP-OCRv5 det | 1x3x512x512 | 23 (71 without FP16 IR) | 26 | max|diff| 6.8e-7 vs the project GPU |
| PP-OCRv5 rec | 1x3x48x320 | 16 | 14 | argmax 100%, max 0.037 on synthetic input |
| PP-LCNet table cls | 1x3x224x224 | 12.7 | 2.1 | argmax 100% |
| PP-LCNet doc ori | 1x3x224x224 | 12.6 | 2.7 | argmax 100% |
| PP-LCNet textline ori | 1x3x80x160 | 13.7 | 4.1 | argmax 100% |
| RT-DETR wired table | 1x3x640x640 | 86.7 | 550 | reference has inf on synthetic input |
| RT-DETR wireless table | 1x3x640x640 | 87.5 | 540 | reference has inf on synthetic input |

NPU wins on large graphs (6.3x on the table detectors, about 2.8x on the OCR detector versus
this project's GPU).  Small classifiers stay faster on CPU. The project's own GPU/CPU ONNX
executors cannot run the Paddle models with computed `Slice` shapes or `Pad`, so only the OCR
detector has a direct NPU-vs-GPU number here.

On a real PDF the validated configuration mixes devices: layout on ONNX Runtime (NPU FP16
precision is insufficient even with OpenVINO's own plugin), OCR detector on the project GPU
(dynamic input sizes), and recogniser plus fixed-shape classifiers on NPU.  That run produced
44,738 chars of coherent Chinese markdown with all four sampled native-text phrases present.  An
all-GPU run is also correct after `e1dc553` ordered the oneDNN stream against the SYCL queue:
44,735 chars over 122 pages in 136 s.  The earlier 1,367-char GPU result was a stream-ordering
bug, not a hardware limit.  The table stage was not included in either run because its detector
client needs dynamic canvas shapes.  See `design/17-onnx-service.md` §"The Intel NPU execution
path".

## 8. What the curves mean


**A "prefill tok/s" without the prompt length is not a number.**  Two quantities share the name:
the *isolated chunk* (what `bench_pf` measures — the marginal cost of one more 512-token chunk)
and the *average rate of a whole prompt* (what a user waits for).  The chunk rate rises with the
depth (the attention over the existing KV is cheap next to the weight stream) while the prompt's
average rate falls (the prompt attends to its own KV).  The average rate peaks at ~16k of prompt
on both models and falls off after it.

**The decode's cost is linear in the depth, with no knee.** `ms/step = a + b * depth`, where `a`
is the weight pass (the whole step with an empty KV) and `b` is the attention over the KV:

| | floor `a` | slope `b` |
|---|---:|---:|
| 27B | 66.0 ms | 0.313 µs/token |
| 35B A3B | 22.3 ms | 0.145 µs/token |

The 27B figures come from a depth sweep 1024→16384 with mode-2 prefill, measured indirectly.
The 27B re-reads each kv head more often per token: its 16 full-attention layers have 24 query /
4 kv heads at head_dim 256 (six query heads per kv head), while the 35B has 10 full-attention
layers with 16 query / 2 kv heads at the same head_dim 256 (eight query heads per kv head).

**qwen4exp is the exception: its decode steps up at the sparse-QSA boundary and grows with
depth.**  The 512-depth cell (QSA off/dense) is 88.2 ms; the sparse path is 110.2 ms at 3.6k and
119.7 ms at 14.6k.  The selector scores every pooled key before choosing the top 2 048, so its
cost grows with the key count while the device attention stays fixed at 2 048 rows.  Prefill is
51.7 tok/s at 468 tokens and 55.9 tok/s at 3,660 tokens on the current build.

**Batching amortises the weight pass, and the marginal row gets dearer.**  The aggregate
throughput grows with the batch; the per-row cost falls at first (the weight pass is shared) and
then rises again (the batched GEMMs and the routed experts' weight re-reads).  On the 35B A3B
(§4.2) the marginal row costs 19.17 ms for the second row, 4.05 ms for rows 3-4, 2.29 ms for
rows 5-8, 6.74 ms for rows 9-16 and 6.21 ms for rows 17-32; the 9-to-16 segment is the routed
experts' `ceil(pairs/M)` re-read.  On the 27B's current AOT serving table, N=8 is 47.00 tok/s
and N=16 is 40.18 tok/s.

**The prefill saturates with the batch and the decode does not.**  The prefill's mode-2 batch is
capped at `kMaxB * kMaxT` tokens, so the grouped-u4 path lifts the rate from 928 tok/s at N=1 to
1 674 at N=16 but it then falls (1 294 at N=32, a single rep) while the decode's aggregate grows
3.4× from N=1 to N=32 (44.7 → 150.9 tok/s).

**The dense model's aggregate is not monotone in the batch size.**  With both defaults on, the
27B goes from 47.00 tok/s at N=8 to 40.18 tok/s at N=16 in the AOT serving table (§5.2); the old
28 % cliff is in [§10](#10-history-superseded-cells-and-builds).  The same boundary on the 35B
A3B costs far less, because only its dense layers are affected — and it is the *prefill* side of
the boundary that hurt there, not the decode.

**The routed-MoE model decodes faster than the dense one** although it reads more weights: 8 of
its 256 experts are active per token, so a decode step touches a fraction of its 21 GiB, while
the 27B's decode reads all of its 15.4 GiB every token.  The MoE pays for that on the *prefill*,
where every expert of every pair is touched.

**The speculative paths trade a cycle for acceptance.**  The cycle cost is nearly constant
across prompts; what changes is how many drafted tokens the head gets right, and the ceiling on
the speedup is `1 + acceptance`.  A single speedup figure for a drafter is not a property of the
drafter — it is a property of the prompt.

## 9. Reproducing

The harnesses live in `dev/`, which is gitignored, so they are not part of the repository; the
commands below are what produced the tables above.

```bash
source /opt/intel/oneapi/setvars.sh
export LD_LIBRARY_PATH=/opt/intel/oneapi/2026.2/lib:/opt/intel/oneapi/compiler/2026.2/lib:$LD_LIBRARY_PATH
export PF_PREFIX_CACHE=0

M35=/path/to/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
M27=/path/to/Qwen3.8-27B-UD-Q4_K_M.gguf
LM35=0-19:gpu.0,20-39:gpu.1
LM27=0-31:gpu.0,32-63:gpu.1
GEN=128

# the isolated prefill of N tokens (an empty KV, one forward)
./dev/bench_pf "$M35" 512 5 "$LM35"

# one stream at a context depth: the prompt is depth-GEN, so the depth is exact
./dev/bench_conc "$M35" "$LM35" 1 $((16384-GEN)) $GEN 2

# N concurrent rows at a depth
./dev/bench_conc "$M35" "$LM35" 8 $((512-GEN)) $GEN 3

# the MTP path: the plain decode and the speculative decode from one load
PF_MTP_TIME=1 ./dev/bench_mtp "$M35" "$LM35" 128 4 3

# qwen4exp: one server process, then one prompt per depth.  pp is the sum of
# the request's [q4] fwd n>1 lines, tg the mean of its n=1 lines.
M4=/path/to/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf
PF_Q4_TIME=1 PF_PREFIX_CACHE=0 ./build/sycl-infer \
  --model "$M4" --layer-map 0-19:gpu.0,20-47:gpu.1 --moe-vram-mb 17500 \
  --cpu-threads 28 --ctx 32768 --kv-type f16 --q4-tail-skip 0 --port 18082 serve
python3 /tmp/sse_client.py 18082 "$(cat 16k.txt)" 10
```

**One process per cell**, and never two GPU jobs at once: a prefix-cache hit inside one process
moves the numbers, and two stacked GPU jobs make a card drop out with
`UR_RESULT_ERROR_DEVICE_LOST`, which looks exactly like a regression. Only compare cells
measured in the same run — the box drifts ~13 % over hours.

The build these numbers come from is an AOT Release build (`-DSYCL_INFER_AOT=ON`, the device
image baked for `acm-g10`); see [`../AGENTS.md`](../AGENTS.md#aot-builds-sycl_infer_aot) for the
AOT notes and the JIT-cache trap on this driver.

## 10. History: superseded cells and builds

This section keeps measurements that are **no longer current state** but are still useful to
read a change against.  The main tables above describe the current code.

### oneAPI 2026.2 vs 2026.1 (profiling-queue A/B)

Same model, same source, same AOT target (`acm-g10`), same host and the same server flags
(`--layer-map 0-19:gpu.0,20-39:gpu.1 --kv-type i8 --max-slots 4 --cpu-threads 28 --ctx 16384`,
`PF_PREFIX_CACHE=0 PF_MOE_BANK_RESERVE_MB=0`; both cards keep the u4 gate/up + int8 down bank):

| stack | 3.4k prefill | 10.3k prefill | decode |
|---|---:|---:|---:|
| oneAPI 2026.1 | **700.6 tok/s** | **714.7-721.0** | 39.6-42.1 |
| oneAPI 2026.2 | **107.4-108.4** | **108.5-108.9** | 39.9-41.9 |
| oneAPI 2026.2, queue profiling off | **699.7 tok/s** | not measured | 42.6 |

**The 6.5x is the engine's `enable_profiling` queue property, not the 2026.2 compiler, IGC or
oneDNN.**  On oneAPI 2026.2 a launch on a profiling-enabled in-order queue costs **0.133 ms
instead of 0.0055 ms (24x)**; mode-2 prefill submits ~10^5 kernels individually, while decode
replays a recorded command graph, which is why only prefill paid.  The A/B is decisive: the
2026.2 objects relinked with the host IGC/ocloc 26.31 are still slow; the 2026.1 binary on the
2026.2 runtime is slow (98.7 tok/s) while the same binary on the 2026.1 runtime is fast (697.3);
and the 2026.2 build with the profiling property off is **699.7 tok/s**.  The oneDNN JIT dump is
byte-identical across the runtimes and the `jit:gemm:any` primitive is the same - this is
per-submission bookkeeping, not codegen.

The property is now opt-in (`src/engine/engine.cpp`): a plain run leaves it off, the
device-timeline diagnostics (`PF_DFLASH_SEGTIME`, `PF_Q4_KTIME`, `PF_Q4_SEGTIME`,
`PF_Q4_SHTIME`, `PF_Q4_PLEGPU_TIME`, `PF_Q4_HEAD_TIME`) enable it automatically, and
`PF_QUEUE_PROF=1/0` forces it.  The cells above that say 2026.2 were measured before the fix and
must not be quoted as a runtime regression.  At the default 131k context the 2026.2 runtime's
larger device footprint still makes the bank governor shed to raw experts (281 tok/s with
profiling on); that bank-choice difference needs a fresh measurement with the queue property off
before deciding whether 2026.2 can be used on the A770.

### Arc 140V image/build A/B (2026.1 vs 2026.2)

Conditions: `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` + `mmproj-BF16.gguf`, one Arc 140V, `--layer-map
0-39:gpu.0 --ctx 16384 --kv-type i8 --max-slots 8 --cpu-threads 8`, `PF_W4_ALL=1
PF_PREFIX_CACHE=0`, OpenAI server on `:8080`. The table is the **2026.1** image (`lnl-aot`):

| cell | measured |
|---|---:|
| 3.4k prose prompt, warm | **6.14 s = 558 tok/s** (two runs 557.6 / 558.4) |
| same, first request after start | 7.6 s = 450 tok/s (oneDNN primitive creation) |
| 10.3k prose prompt (10 273 tokens), warm | **19.41 s = 529 tok/s** |
| short-prompt decode | **32.5 tok/s** (30.7-31.1 on the 3.4k cell, 28.0 at 10.3k) |
| 8 concurrent text requests, 215 completion tokens | **35.0 tok/s aggregate** (6.14 s wall) |
| 4 concurrent text requests, 107 completion tokens | 28.2 tok/s aggregate (3.79 s) |

The **2026.2 image with the profiling fix** (`lnl-aot-2026.2`) measures, at the same flags: 3.4k
warm **546.4 tok/s** (first 434.7), 10.3k **522.6-523.9 tok/s**, decode **30.5** (3.4k) /
**27.1-27.2** (10.3k), 8 concurrent **44.4 tok/s aggregate** (4: 32.5).  That is within 2.1% of
the 2026.1 image at 3.4k and better at concurrency; the text and image APIs work.  **The
deployed image is now `lnl-aot-2026.2`; the 2026.1 image remains an A/B.**

The 558 tok/s is the governor-shed number and matches the 641 tok/s both-bank figure times (1 -
0.137).

**The official Dockerfile build (`intel/oneapi-toolkit:2026.2.0-devel-ubuntu26.04`) measured 467
tok/s warm with the engine's old unconditional `enable_profiling` queue property.**  The oneAPI
A/B above shows that on 2026.2 this property costs 0.133 ms per launch instead of 0.0055 ms
(24x); with it off the same 35B build measures **699.7 tok/s** on the A770 and **546.4 tok/s**
on this 140V, so the 16% gap was the same queue cost, not a general runtime regression.  The
engine now leaves the property off by default; the device-timeline diagnostics turn it on
automatically and `PF_QUEUE_PROF=1/0` overrides.  Decode is unaffected (30.5-31.1 tok/s in
both).  A version-dependent near-tie is still visible in OCR: the 2026.2 image read the 768x768
`WORLD` as ` volid` while the 2026.1 image read `WORLD`, and both read the 1024x1024 image as
`Hello World 2025`.

### 27B depth sweep with prefill columns (pre-current-build)

`dev/bench_conc <gguf> 0-31:gpu.0,32-63:gpu.1 1 <depth-128> 128 3`, one process per cell:

| depth | prompt | prefill | prefill rate | decode | ms/step |
|---:|---:|---:|---:|---:|---:|
| 512 | 384 | 0.806 s | 476 tok/s | 13.41 tok/s | 74.55 |
| 16 384 | 16 256 | 16.522 s | **984 tok/s** | 12.26 tok/s | 81.55 |
| 65 536 | 65 408 | 74.154 s | 882 tok/s | 9.70 tok/s | 103.10 |

The average prefill rate peaks at ~16k of prompt (984 tok/s) and then falls as
the prompt attends to its own KV.  §5.1 carries the current decode-only sweep.

### Dense batched decode on the 27B (pre-nat_gemm_big)

`dev/bench_conc <gguf> 0-31:gpu.0,32-63:gpu.1 <N> 384 128 3`, one process per cell, measured on
the build before `nat_gemm_big`:

| N | prefill | decode (aggregate) | ms/step | per row |
|---:|---:|---:|---:|---:|
| 1 | 476.3 tok/s | 13.41 tok/s | 74.55 | 74.6 ms |
| 2 | 628.5 tok/s | 18.93 tok/s | 105.66 | 52.8 ms |
| 4 | 748.7 tok/s | 34.36 tok/s | 116.42 | 29.1 ms |
| 8 | 826.8 tok/s | **62.48 tok/s** | 128.05 | 16.0 ms |
| 16 | 872.7 tok/s | **45.20 tok/s** | 353.98 | 22.1 ms |
| 32 | 898.3 tok/s | 76.45 tok/s | 418.56 | 13.1 ms |

* **The aggregate is not monotone: it drops 28 % from 8 rows to 16.**  The step
  cost jumps from 128 ms to 354 ms for twice the rows.  On the measured build
  the cause was the native GEMM's **M ≤ 13 boundary** (`nat_gemm_launch`): above
  13 rows the dense layers left the native u4 path for oneDNN's int8 matmul, a
  different cost shape that cannot be recorded into a SYCL command graph.  This
  is the same boundary the 35B's measurement found on the *prefill* side, and
  on a dense model it is worth far more than on the MoE.
* The per-row cost falls all the way down to 13.1 ms at 32 rows — the weight
  pass is amortised over 32 rows and the attention over the KV is shared.

The current `nat_gemm_launch` accepts M = 2..32; by default (`PF_NAT_BIG_ALL=1`) M = 14/16/20/24/28/32
is instantiated for u4, k5, cb4 and grouped int8 (`=0` restores u4/int8 only); §5.2 has the re-measured
batch curve.

### Recurrent-state stride fix

> **The MTP/DFlash2 USM-copy crashes were one recurrent-state stride bug, not
> driver bugs.**  `mtp_verify`/`mtp_rollback` addressed the GDN/conv state with
> `kMaxB` as the slot stride while the buffers are allocated with
> `state_slots_` (`--max-slots`, default 16).  Raising the compile-time ceiling
> from 16 to 32 made every GDN layer after the first read past its allocation;
> the Level Zero USM copy then faulted at enqueue.  The five sites now use
> `state_slots_`.  After the fix, the 27B MTP `test_spec` passes (stream-equal
> and deterministic), DFlash2 `test_spec` passes, and a 35B A3B
> `--mtp 4 --max-slots 4` run emits coherent text.  The throughput cells above
> were not re-measured; they are the last measured pass, not a statement that
> the path is broken.

> **The DFlash2 path runs again.**  Its verify reuses `engine::mtp_verify`, and
> the SIGSEGV was the same `kMaxB` vs `state_slots_` recurrent-state stride bug
> (see §6.1).  `test_spec` (DFlash config) passes: stream-equal to the plain
> greedy decode on both prompts and deterministic.
>
> **The measurement trap remains**: with `--spec-draft-device 1` the drafter is
> *disabled* and the run is a plain decode — it exits 0 and produces text at the
> plain decode's rate.  That is not a working speculative path.

### DeepSeek-V4.1-Flash GPU path, 2026-11-07 (pre-dense-store)

Measured before the dense Q5_K oneDNN stores and with a cold page cache, one process per cell,
ctx 512, `--device gpu --layer-map 0-19:gpu.0,20-39:gpu.1 --moe-vram-mb 16000 --max-slots 1`,
greedy:

* decode **271-276 ms/token (3.6-3.7 tok/s)** against 330-353 before the
  performance pass;
* prefill **156-175 ms/token** (164-180 at 16000 MB), against 245-280 before;
* a 320-token prompt: 164.2 ms/token at 16000 MB (hit 88.0 %) and 156.4 at
  18000 MB (hit 90.7 %);
* same-stream phase split (`PF_DS41_TIME=2`): attention 90, MoE 173 (about 140
  of it H2D), head 2.2, other ~10 ms/token;
* startup: 15.4 s JIT / 14.45 s AOT with the pinned staging ring (30.1 s with
  pageable copies).

These are superseded by the cells in §5.4 (decode 124-136 ms/token, prefill 133-172 ms/token).

The opt-in `PF_DS41_BATCH_PF=8|16|32` implements the layer-major `forward_chunk` predicted at
1.15-1.18x in the dense projections. On two A770 (AOT Release, IQ2_XS shards, bank 18000 MB, ctx
512, greedy) prefill is **110.66 -> 89.6-90.0 ms/token (1.21-1.23x)** at 234 tokens, 125.0 ->
102.9 at 84, and 108.85 -> 90.20 at 514, with bank hit and VRAM unchanged. The output is NOT
semantics-preserving: first-step logits differ by `max|diff|=6.34-8.12` against
`max|expected|=11.64-21.12` (rel 0.38-0.55), and a poem and a story diverge at characters 84 and
219. A per-layer dump shows the first deviation at layer 0 `wo_b` (k5 batched GEMM rel 7.4e-5),
amplified about 1.36x per layer by mHC/MoE to `max|dh|=80.19` at layer 39. The switch stays off;
the divergence is intrinsic to the model's amplification, not a fixable bug.

### Vision M-bucket ladder (`PF_VIT_M_BUCKET`)

Measured on one A770, AOT Release, the same 1036x1036 bank page as §7.4, one
process per cell, warm page cache, greedy, `--max-tokens 1024`. Padding each
vision oneDNN linear's M to {64,128,256,512,1024} is bit-exact: all four page
md5s are `c79d2d222d6d90763f0d25c5ffb5269a`, and the model-free unit test
(`test_vit_m_bucket`) reports `max|diff|=0` on all nine residual/alpha/stride
cases. The padded rows cost more than the saved primitive creations:

| phase | unpadded | padded |
|---|---:|---:|
| layout vision | 2 533 ms | 2 679 ms |
| 21 crop vision (sum) | 1 129 ms | 6 197 ms |
| page wall | 12.10 s | 17.27 s (+42 %) |

The extra scratch is 60 MiB of device USM. The switch stays off; a future
crop-batching path needs a vision-API change that preserves output positions.

### 35B depth and batch tables (2026-10-20 build, before the tiled default)

These tables predate the tiled default, but the difference from §4.1 is NOT the tiled change:
a controlled A/B on the current build shows `PF_MOE_TILED=1` makes prefill **faster** (729 → 878
tok/s at 3.4k), and `=0` still measures ~728/748 — far below the old 1269/1477.  The gap is the
**Oct-20 core + oneAPI 2026.1 / oneDNN 2026.0 vs the current core + 2026.2 / 2026.1**: at 3968
tokens the old binary (pinned with `ONEAPI_DEVICE_SELECTOR=level_zero:*`) reproduces 1109 tok/s,
so ~12.6 % of the drop is toolchain and the rest is a month of core changes.  The device wait got
*faster* (1024 → 627 ms); the regression is host submit (2554 → 4236 ms) from the device-resident
u4 expert bank added in November.  Decode improved 1.7× over the same period from that bank plus
the fused M=1 quantizer/GEMV.  The two tables are therefore not comparable by tiled/default alone.
Depth,
`dev/bench_conc <gguf> 0-19:gpu.0,20-39:gpu.1 1 <depth-128> 128 3`, one process per cell:

| depth | prompt | prefill | prefill rate | decode | ms/step |
|---:|---:|---:|---:|---:|---:|
| 512 | 384 | 0.515 s | 745 tok/s | 26.38 tok/s | 37.91 |
| 4 096 | 3 968 | 3.127 s | 1 269 tok/s | 25.91 tok/s | 38.59 |
| 16 384 | 16 256 | 11.008 s | **1 477 tok/s** | 24.54 tok/s | 40.76 |
| 65 536 | 65 408 | 46.764 s | 1 399 tok/s | 20.20 tok/s | 49.50 |
| 131 072 | 130 944 | 105.466 s | 1 242 tok/s | 15.54 tok/s | 64.34 |

Batch at depth 512, `dev/bench_conc <gguf> 0-19:gpu.0,20-39:gpu.1 <N> 384 128 3`, one process
per cell:

| N | prefill | decode (aggregate) | ms/step | marginal row |
|---:|---:|---:|---:|---:|
| 1 | 745.1 tok/s | 26.38 tok/s | 37.91 | – |
| 2 | 993.1 tok/s | 35.70 tok/s | 56.03 | 18.1 ms |
| 4 | 1 184.2 tok/s | 60.91 tok/s | 65.67 | 4.8 ms |
| 8 | 1 309.9 tok/s | 101.12 tok/s | 79.11 | 3.4 ms |
| 16 | 1 382.9 tok/s | 122.05 tok/s | 131.09 | 6.5 ms |
| 32 | 1 417.4 tok/s | **168.33 tok/s** | 190.11 | 3.7 ms |

## 11. Inkling-2-Mini (`inkling2_loop`) — the looped-MoE model

`Inkling-2-Mini-UD-Q4_K_M.gguf`, `inkling2_loop`: 24 physical layers, the core
`[6,18)` visited three times (48 visits), 128 routed experts top-8, `n_embd`
2304, no RoPE (learned relative bias), f16 KV.  Two Arc A770,
`--layer-map 0-11:gpu.0,12-23:gpu.1`, AOT Release (`acm-g10`), greedy,
`PF_PREFIX_CACHE=0`, i8 KV.  Dense projections on oneDNN int8, routed experts on
the grouped native-u4 DP4A GEMM, XMX attention above 256 keys.

### 11.1 Prefill, single stream

One 1024-token chunk (`kInkT`), prompt repeated to the target length, measured
as `gen --max-tokens 1`.

| prompt | wall | prefill |
|---:|---:|---:|
| 1 125 tok | 3.33 s | 338 tok/s |
| 2 250 tok | 5.94 s | 379 tok/s |
| 4 500 tok | 11.02 s | **408 tok/s** |

The rate improves with depth because the fixed per-chunk overhead is amortised
over more tokens.  The chunk is the knee: 512 tokens gives ~5% less (more passes
over the expert weights per prompt) and 2048 collapses (25 s at 1.2k, 84 s at
4.8k — the XMX attention scratch and the dense GEMV sub-chunking both assume a
power-of-two chunk).  `PF_INK_CHUNK` lowers it.

### 11.2 Decode, one stream

| prompt | tokens | wall | decode |
|---|---:|---:|---:|
| `Hello there` | 40 | 7.01 s | — |
| `Hello there` | 140 | 24.38 s | — |
| **difference** | 100 | 17.37 s | **174 ms/token** (5.7 tok/s) |

The differenced rate cancels model load and prefill (`wall(N+100) - wall(N)`).
Decode is **occupancy/latency bound, not bandwidth bound**: the 48 visits
alternate gpu0/gpu1 inside every core pass (`phys 6-11` then `12-23`, three
times), and a pass's gpu1 half reads the residual its gpu0 half just produced, so
a single sequence is serialised across the two cards — a one-GPU run is the same
wall time.  The win from two cards is throughput on **concurrent** rows (§11.3),
not per-sequence latency.

### 11.3 Batched decode (scheduler-driven)

`owns_request_path=false`, `max_decode_rows=4`; the model batches through the
engine scheduler with per-slot KV/conv rings.  Server, `/v1/completions`, greedy,
100 tokens each, aggregate = N x 100 / wall.

| N | wall | aggregate | per-request |
|---:|---:|---:|---:|
| 1 | 17.4 s | 5.7 tok/s | 5.7 tok/s |
| 4 | 26.3 s | **15.2 tok/s** | 3.8 tok/s |

**2.6x** aggregate at N=4.  Sub-linear because each row selects its own top-8 of
128 experts, so the expert weight read grows with the number of *distinct*
experts across rows; the dense GEMMs, controller and attention are what
amortise.  `tests/engine/test_inkling2_batch` (two slots, same prompt, 12
teacher-forced steps, each row vs its single-row baseline) measures **1.71x** on
the pure model path (210 ms/step for 2 rows vs 362 ms for two single-row steps).
A single request through the scheduler is byte-identical to the CLI golden
(`\n\nThe quick brown fox jumps over the lazy dog`); rows of a batch are
near-greedy, not byte-identical (batched vs single GEMM summation order and
per-row position) — the same contract as qwen4exp.

### 11.4 What is not the wall

Measured with per-phase ablations on a 4.8k prompt (the figures move ~13% between
days; compare cells in one run):

| phase | share |
|---|---:|
| routed experts (grouped u4 DP4A) | 33% |
| XMX attention | 15% |
| depth mix | 9% |
| dense oneDNN int8 | 8% |
| cross-pass controller | 8% |

* The **expert GEMM is already at ~10 T-MAC/s** (5.30 ms per layer at the real
  geometry, staging 1.64 + compute 3.39 ms): DP4A-issue bound, not
  weight-bandwidth bound.  `BM=64` is slower.
* **u4 cannot use the XMX units.**  oneDNN's u4 matmul is emulated
  (4.8-5.7 T-MAC/s batched, below DP4A's 12.8).  int8 XMX is 13.4 T-MAC/s at the
  real M=64 (parity), 21.7 at M=128 and 34.3 at M=512 — but M=64 is what a 1024
  chunk gives and the full int8 bank is +5.7 GiB/card that does not fit.
* The cross-pass controller was the largest single phase before fusion
  (4.53 s of a 4.8k prefill); one fused kernel (gate norm + rank-64 down +
  gain/forget + apply) took it to 1.11 s.

### 11.5 DSpark drafter

The separate `dspark-Inkling-2-Mini-Q8_0.gguf` (3 layers, block 8, markov-context
RNN head, target layers `[5,23,41,48]`) speculates end to end behind
`--spec-type dflash2 --spec-draft-model <dspark gguf> --spec-draft-n-max 3`: the
target captures its four hidden taps, the drafter mixes them through its
per-layer ctx into a private KV ring, one block forward proposes 3 candidates, and
a batched target verify accepts the greedy-matching prefix before a rollback.

Re-measured on the bench box (AOT, 2x A770, greedy, `The quick brown fox...`,
**800 generated tokens**, one process per cell): **211.0 ms/token plain,
177.6 ms/token with the drafter at n_max 3 = 1.19x**, and 188.5 ms/token at
n_max 4 (1.12x) - n_max 3 is still the sweet spot.  The absolute numbers are
higher than the 200-token table below because the decode runs at depth 800;
the ratio is the comparable figure.  A 200-token cell is too short to measure
this drafter: its oneDNN primitives are JIT-compiled at first use and the arch's
direct path cannot be warmed inside one process (see below).

Measured (AOT, 2x A770, greedy, `The quick brown fox...` over 200 generated
tokens): **179 ms/token plain, 147 ms/token with the drafter = 1.22x**.  The
per-cycle accepted-candidate histogram (n_max 3, 60 tokens) is `[21,15,3]` at the
first three positions, i.e. ~54% of cycles accept the first candidate, ~38% the
second, and the 4th/5th draft positions never fire at 1024-token chunks - deep
block positions are the weak spot, so `n_max 3` is the sweet spot (5 measured
1.09x).

The stream is **greedy-equivalent in intent, not byte-identical**: it matches
plain greedy for tens of tokens and then diverges at a near tie (the batched
verify sums in a different order than a single-row forward).  Checked on three
prompts (a transformer-attention explanation, a C linked-list reverse, an "Once
upon a time" story) the diverged continuations are **coherent and on-topic** -
the linked-list code is correct, the explanations read normally - which is the
same near-tie contract MTP and DFlash2 record.  The drafter is opt-in (supply the
file); plain decode is unchanged without it.

The criterion is now measured rather than read: `test_inkling2_spec` records the
target's own top1-top2 margin at every emitted token and judges the run with the
margin oracle (§6.3).  Over 96 tokens the DSpark stream **reproduced the plain
greedy stream token for token** on the reference prompt, and the arch's own
prefix-cache resume reproduces it too (the restore used to leave stale ring
cells behind - see AGENTS.md).

**A warm measurement is not available for this architecture.**  The drafter's
oneDNN primitives are JIT-compiled at first use, and the arch's direct path
cannot be warmed inside one process: the second *fresh* prefill in a process
diverges from the first (AGENTS.md, the Inkling-2 defects).  So a 200-token
cell measures the drafter's JIT as well as its work, and the per-token numbers
above are from a process whose drafter was cold.

### 11.6 Reproduce

```
cmake -S . -B build-aot -DCMAKE_BUILD_TYPE=Release -DSYCL_INFER_AOT=ON -DSYCL_INFER_AOT_DEVICE=acm-g10
cmake --build build-aot --target sycl-infer -j$(nproc)
# prefill
PF_TIME=1 ./build-aot/sycl-infer --model Inkling-2-Mini-UD-Q4_K_M.gguf --device gpu \
  --layer-map 0-11:gpu.0,12-23:gpu.1 --ctx 16384 gen --raw --temp 0 --prompt "<4.5k-token prompt>" --max-tokens 1
# decode (difference two N)
./build-aot/sycl-infer ... --ctx 2048 gen --raw --temp 0 --prompt "Hello there" --max-tokens 140
# batch: serve, then N concurrent /v1/completions at temperature 0
```
