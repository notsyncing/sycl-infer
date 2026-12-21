# PERFORMANCE.md — measured throughput

This is the project's throughput table: prefill and decode by context depth and by batch size,
per model and per speculative path, on one fixed piece of hardware.

Every number here carries the conditions it was taken under, because a throughput number without
its conditions is not a number: a different `PF_*` switch selects a different kernel, and the
same binary measures ~13 % apart on different days.  The tables are therefore written with the
harness, the model and the layer split in the caption, and the commands that reproduce them are
in [§10](#10-reproducing).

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
| Qwen4-35B-A3B | `Qwen4-35B-A3B-UD-Q4_K_M-0000N-of-00002.gguf` | `qwen4exp` - HC + PLE + QSA, 40 layers + bundled NextN, 256 experts (top-8), merged tensors | two cards; 40/40 layers x 256/256 experts resident at 1M i4 KV — see §5 |
| MinerU2.5-Pro-2605-1.2B | `MinerU2.5-Pro-2605-1.2B-*.gguf` + mmproj | `qwen2vl` - dense Qwen2-VL decoder | one card (§8.4) |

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
for this model; see [§7.1](#71-mtp--the-models-own-nextn-head).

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
pre-tiled curve is in [§11](#11-history-superseded-cells-and-builds).  Grouped-u4 is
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
  weights.  The older build's curve is in [§11](#11-history-superseded-cells-and-builds).
* **The prefill rate rises with N up to 16, then falls** (928 tok/s at N=1 → 1 236 at N=2 →
  1 453 at N=4 → 1 588 at N=8 → 1 674 at N=16, then 1 294 at N=32) — the grouped-u4 path
  removes the old nearly flat 560–568 tok/s ceiling.  N=32 is a single rep, so its rate still
  carries first-touch cost; the mode-2 batch is capped at `kMaxB * kMaxT` tokens, so prefill
  stops scaling past 16 rows while decode still grows to 150.9 tok/s.

### 4.3 Batched at depth 16 384

Also from the build before the tiled default; see [§11](#11-history-superseded-cells-and-builds).

| N | prefill | decode (aggregate) | ms/step |
|---|---:|---:|---:|
| 8 | 1 429.8 tok/s (8 × 16 256 tok, 90.955 s) | 76.42 tok/s | 104.68 |

This cell predates the tiled default and is not directly comparable to §4.2's current N=8
(136.11 tok/s, 58.78 ms/step); the older same-depth comparison (§11) showed batched decode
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
cards.  **Configuration** (AOT Release, 2x Arc A770): `--layer-map
0-19:gpu.0,20-47:gpu.1 --moe-vram-mb 14000 --cpu-threads 28 --kv-type f16 --max-slots 16`,
tail-skip 0 (the exact expert set), pooled QSA (`PF_QSA_POOL`) with the device selector at/above
16k, `PF_HEAD_U4=1` store but `PF_Q4_HEAD_W4=0` (the raw Q8_0 head read), and `PF_PREFIX_CACHE=0`
(a benchmark condition).  The 20/28 split is the x8 slot, so the x16 card gets more layers.

**`--moe-vram-mb` is a ceiling, not a guarantee.**  The KV pool, activation sets and u4 LM-head
store are allocated before the hot bank is sized, so the bank is capacity-clamped to what fits: a
14000 target measures **81 slots/layer at the minimum card, 13.2 GiB total** (each card gets its
own count, `PF_Q4_PERDEV_R`), and a larger budget lands on the same fit rather than faulting
(`PF_Q4_BANK_CLAMP=0` restores the unclamped budget for an A/B).
The **fused u4 gate/up bank is skipped for this file** - the whole set needs 19000/28000 MiB and
does not fit beside the KV pool on 16 GB cards (`needs X MiB, only Y MiB free - keeping the raw
routed experts`), so routed gate/up run the raw grouped-dp4a kernels.  The same bank does pack on
the 35B (§5).  The opt-in on-demand u4 slot bank (`PF_Q4_U4_STAGE`) is experimental and, at
~5-10 GB/s/card, slower; see below and AGENTS.md.

**On-demand u4 on a high-bandwidth link (estimated, not measured).**  Moving the miss experts
from the host CPU to the GPU (`PF_Q4_U4_STAGE`) needs the link, not the compute.  Decode streams
~1.35 GB/token (403 miss experts x ~3.35 MiB at 16% residency) and a 352-token prefill chunk
~40 GB.  Against the measured host cost (~58 ms/token decode, ~7.75 s/chunk prefill) the
break-even is **~23 GB/s for decode** and **~5 GB/s for prefill**, *if the u4 pack is off the
critical path*; the GPU side computes these in ~1 ms/token and ~0.3 s/chunk.  So PCIe4 x16
(~25 GB/s) is marginal for decode, PCIe5 x16 (~50 GB/s) gives ~1.8x decode and several-x prefill,
CXL/PCIe6 more.  The catch is the pack: the current path packs raw->u4 on one CPU thread during
the H2D (~2 GB/s), which is why it is 3.3x *slower* here; it must pre-pack u4 into host RAM once
at load (71.7 -> ~80 GiB, fits) or pack on the GPU before the link is the limit.  On this 2xA770
the CPU path wins, and more VRAM (the full-resident u4 bank needs 19-28 GB/device) is the better
answer when capacity allows.

**Startup and footprint.**  Warm restart to first token: **28.0-28.7 s**.  A cold start with the
four shard page caches dropped (`posix_fadvise(DONTNEED)` after `sync`): **109.4 s**.  Peak
process RSS is **5.8 GiB**; the shards stay in the page cache (~99 GiB) because the pinned expert
source is locked physical memory.  The 71.7 GiB pinned source (48 layers) is filled by parallel
`pread` over 8 workers at **6.95-10.49 GB/s**; the prefault touches only the ~2 GiB that is not
already pinned or device-resident.  The cold floor is the drive (~1.0-1.15 GB/s sequential), not
the engine.  The 71.7 GiB routed bank stays host-resident; the routed-down host int8 store is
built only for the layers that do not bank (0.9 GiB).

**Link-aware expert-slot skew (2026-12-17).**  For the host-resident 104 GiB routed bank,
startup now measures each card's pinned H2D bandwidth and tilts the auto layer split: the
slower link gets fewer layers (more expert slots per layer), the faster card takes more miss
traffic.  The Linux sysfs link width is unreliable while idle (an A770 reports x1/2.5 GT/s even
after a copy), so the split uses a 64 MiB pinned H2D copy (one warm-up + best of three).  On
2x A770, gpu.0 measured **5.13 GB/s** and gpu.1 **9.74-9.89 GB/s** (ratio ~1.90-1.92x); the
auto map changed **24/24 -> 17/31** and `auto_capacity` gave **R = 232/121** slots/layer
(1.92x, 22.5 GiB total).  `--no-expert-link-skew` turns the probe and tilt off; an explicit
`--layer-map` wins.  Conditions: AOT Release `acm-g10`, 662-token raw prompt, greedy,
`--ctx 4096 --max-slots 1 --engram-ram-mb 65536 PF_PREFIX_CACHE=0 PF_HEAD_U4=0
PF_Q4_DEC_GRAPH=0`, one process per cell (unless noted), box drift ~10%:

| configuration | map | R (dev0/dev1) | 662-tok prefill | decode (last 64) |
|---|---|---:|---:|---:|
| `--moe-vram-mb 17500`, off | 24/24 | 121 / 121 | 38.6 tok/s | 94.1 ms/tok |
| `--moe-vram-mb 17500`, on | 17/31 | 175 / 92 | **47.8 tok/s** | **76.7 ms/tok** |
| `auto_capacity`, 2nd repeat, off | 24/24 | 156 / 166 | 78.4 tok/s | 70.3 ms/tok |
| `auto_capacity`, 2nd repeat, on | 17/31 | 232 / 121 | **82.6 tok/s** | **64.7 ms/tok** |

The finite-budget pair used 128 generated tokens and identical greedy streams; the
`auto_capacity` pair used `PF_GEN_REPEAT=2`, 96 generated tokens, and the second repeat is
reported because the first also fills the bank.  The explicit-budget gain is the larger one
(the unskewed 121-slot bank leaves the slow card carrying half the miss traffic); with
`auto_capacity` both cards are full and the tilt mainly moves decode misses to the fast link.
The first repeat of the auto cell is noisier and should not be quoted as a binding result.

**Column definitions.**  `pp` is `prompt tokens / the process's first prefill`, from the engine's
own `[q4] fwd n=<rows>` rows.  One process per cell, so the first prefill also calibrates the
expert bank (~2-3 s): the 373-token cell reads low and the deeper cells amortize it.  `ms/step`
is the mean of the last 64 of 95 decode forwards (`[q4] fwd n=1`), steady-state after the bank
warms (`tg = 1000 / ms/step`).  The box drifts ~10 % between runs; each cell is the best of two.

#### 4.4.1 By context depth, one stream

| depth | prompt | pp | tg | ms/step | conditions |
|---:|---:|---:|---:|---:|---|
| 373 | 373-token prose | **41.1 tok/s** (9.08 s) | **11.49 tok/s** | **87.0** | `--ctx 4096`, 95 steps, f16; host PLE (`PF_Q4_PLE_DEV=0`) so the greedy stream reaches 95 tokens |
| 4 114 | 4 114-token repeated prose | **67.6 tok/s** (60.8 s) | **10.27 tok/s** | **97.4** | `--ctx 8192`, pooled/sparse QSA, 95 steps |
| 14 960 | 14 960-token repeated prose | **68.7 tok/s** (217.7 s) | **8.70 tok/s** | **114.9** | `--ctx 32768`, sparse QSA, 63 steps |

The two deeper prompts are **synthetic** (the prose repeated; a 15k-token unique document exceeds
the 128 KB single-argument limit), so their routing is degenerate and they are not directly
comparable to a document.  `pp` rises with depth because the one-time bank calibration is
amortized: the 373-token cell's 9.08 s is ~2-3 s calibration, while the 4k/15k cells are the
steady regime at ~68 tok/s.  The 373-token cell is the dense QSA path (the selector is
dense-equivalent under 2 048 keys); the 4k/15k cells take the sparse path (top 2 048 pooled keys
attended on the device) and the device indexer projection.  Decode `ms/step` is flat-ish to ~4k
and gains ~18 ms by 15k (114.9 vs 97.4) from the QSA selector and attention.

**KV type.**  The model defaults to **f16** (`prefer_f16_kv`): this model's ungraphed
QSA/attention dequantizes i8 KV per key at every step, so i8 is slower on both axes here.
`--kv-type i8` still works for capacity; `PF_KV_TYPE`/`--kv-type` override the default.

**Numerics.**  Tail-skip 0 is the exact expert set.  The two QSA device paths are numerically
reordered: the sparse prefill attention can flip a near-tie on a full prompt (the dense
<=2,048-key path is byte-identical), and the indexer is a device dot (its selected pools and
32-token stream are identical on the measured cells).  `PF_QSA_PF_DEV=0` / `PF_QSA_IDX_DEV=0`
restore the host paths.  The device PLE epilogue is likewise a near-tie vs the host path
(`PF_Q4_PLE_DEV=0` restores host).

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

## 5. Qwen4-35B-A3B — the 35B `qwen4exp` variant

`Qwen4-35B-A3B-UD-Q4_K_M` (2 shards, 22.6 GiB, `general.architecture = qwen4exp`): the smaller
sibling of Qwen3.8-Flash-Next with the same HC + PLE + QSA forward but 40 trunk layers + a
bundled NextN block (`block_count 41`, `nextn_predict_layers 1`, so `n_layer 40`), `n_embd 2048`,
16 query / 2 KV heads x 256, hyper-connection 4 streams / low_rank **256**, 256 routed experts
top-8 (expert_ff 512), and (unlike the 104 GiB file) **merged tensors**: `attn_qkv_gate`,
`ssm_beta_alpha` and `hc_*_down_inject` are single row-concatenations the loader binds as
interior-view `wt` slices.  Expert types vary per layer: gate/up IQ4_XS on 0-7, Q4_K on 8-31,
Q5_K on 32-39; down Q5_K on 0-31 (Q5_1/Q8_0 elsewhere) and Q6_K on the last eight.

**Measured configuration** (2x A770, AOT Release `acm-g10`, oneDNN 2026.1): `--max-slots 1`,
`--engram-ram-mb 65536`, `PF_PREFIX_CACHE=0`, `PF_HEAD_U4=0`, `PF_MOE_DOWN_I8=0`,
`PF_Q4_DEC_GRAPH` left at the profile default (on since the round-8 fix below; the historical
cell tables in this section were measured with `PF_Q4_DEC_GRAPH=0` direct), the deployment's
balanced `0-19:gpu.0,20-39:gpu.1` map, and KV auto by
context (f16 <= 64k, i8 > 64k, i4 > 256k; an explicit `--kv-type` wins).  `PF_PREFIX_CACHE=0`
is the benchmark convention here (fresh prompts each cell); the deployed service leaves the
profile's prefix cache **enabled** (`policy.prefix_cache=true`, 16 GiB RAM / 64 GiB disk /
128 MiB VRAM tier; checkpoint states are host USM in the multi-device path and do not compete
with the full-resident bank).  Without
`--moe-vram-mb` the profile's `auto_capacity` fills each card: every cell below holds
**40/40 layers x 256/256 experts** (static identity slot map) and packs the u4 gate/up bank.
The deployment's 1M-context cell uses i4 KV (5120 MiB total) and declines the u4 bank (its
~1.0 GiB extra does not fit beside the KV and QSA scratch) while keeping the full raw bank
resident.  The recorded command graph is correct again after the round-8 phase-index fix and
now measures slightly *faster* than direct (see **round 8** below); the 46-70 vs 39-45 ms/step
regression quoted in earlier revisions came from the phase-1 attention-index bug and is
withdrawn.  The full change log - the per-step campaigns, their gates and their dead ends - is
in [design 18](design/18-qwen4exp.md); this section keeps the measured result.

### 5.1 By context depth, one stream

Warm (best of two reps in one process; the first prefill of a process also calibrates the expert
bank and is ~0.2 s slower).  `dev/bench_conc` shape: engine `prefill_text` then one `decode_batch`
per step; depth = prompt + 128 generated tokens, prompt = depth - 128; `ctx = depth + 1024`, so
the 65 536 row takes the profile's i8 tier once `ctx > 65 536` (the 512-16 384 rows are f16).

| depth | ctx | KV | prefill | decode | ms/step |
|---:|---:|:--:|---:|---:|---:|
| 512 | 1 536 | f16 | 719.8 tok/s | 25.46 tok/s | 39.27 |
| 2 048 | 3 072 | f16 | 915.5 tok/s | 23.92 tok/s | 41.80 |
| 4 096 | 5 120 | f16 | 735.0 tok/s | 23.41 tok/s | 42.72 |
| 16 384 | 17 408 | f16 | 640.1 tok/s | 23.06 tok/s | 43.38 |
| 65 536 | 66 560 | i8 | 626.4 tok/s | 23.08 tok/s | 43.33 |
| 131 072 | 132 096 | i8 | 526.9 tok/s | 22.42 tok/s | 44.61 |

Prefill peaks at 2k (915.5 tok/s) on chunk amortisation and falls to 626/527 tok/s at
64k/128k as the per-token QSA selector/attention work grows with depth.  Decode is flat across
the range (39.3 -> 44.6 ms from 512 to 128k): the i8 tier no longer decays because the QSA
device attention/selector path now accepts i8 and i4 as well as f16 (`qsa_attention` device
prefill/decode + `qsa_pf_sel_ensure` accept the scale plane).  (This table was measured before
the 2026-12-21 QSA direct-selection change; on the `bench_long` shape that change moved prefill
4k 732 -> 835, 16k 657 -> 817, 64k i8 643 -> 735 and 128k i8 519 -> 575 tok/s at unchanged
stream hashes - see §5.3.1.)

**By concurrency, at depth 512.**  Same configuration, `dev/bench_conc` N slots, each a fresh
384-token prompt, 128 decode steps, best of two reps (N=32 also two reps); `ctx` is
`N*(384+128)+1024` (f16 for all rows) and `max_slots=N`.  Decode is the aggregate across N rows;
`ms/step` is one N-row forward; marginal row is `(ms/step(N) - ms/step(N/2)) / (N - N/2)`.
Every row keeps the full 40/40 x 256/256 bank and u4 bank.

| N | prefill | decode (aggregate) | ms/step | marginal row |
|---:|---:|---:|---:|---:|
| 1 | 720.0 tok/s | 25.52 tok/s | 39.19 | - |
| 2 | 715.2 | 26.79 | 74.66 | 35.47 ms |
| 4 | 709.7 | 45.35 | 88.21 | 6.78 ms |
| 8 | 709.2 | 71.87 | 111.32 | 5.78 ms |
| 16 | 708.0 | 103.26 | 154.95 | 5.45 ms |
| 32 | 709.0 | 133.04 | 240.53 | 5.35 ms |

Decode aggregate grows 25.5 -> 133.0 tok/s (5.2x at N=32) while the marginal row settles at
5.4-5.8 ms from N=8 up; the second row pays most of the jump (35.5 ms) before the 4-to-8 row
shape amortises the weight reads.  Prefill is flat at ~709-720 tok/s across N.  These cells
drive the engine's N-row `decode_batch` directly; the qwen4exp profile still declares
`policy.max_decode_rows = 1`, which is what the server scheduler uses unless that policy is
overridden.

### 5.2 Where the time goes vs the hardware roofline

Model weight bytes (decoded): **20.7 GB experts + 2.05 GB dense + 0.89 GB head = 23.6 GB**.
`dev/bench_bw` on one A770 sustains **220 GB/s pure-read (310 GB/s vectorized, 393 GB/s D2D)**.

* **Decode reads 3.59 GB/token** (top-8 experts 0.65 + dense+head 2.94), 1.79 GB/card.  The
  memory roofline is **~6-8 ms/step**; the measured **39-45 ms** is **~5x off** and
  **launch/queue-bound**, not bandwidth-bound.  The qwen4exp profile's decode graph
  (`policy.decode_graph`, default on) is fixed in round 8: the earlier 46-70 vs 39-45 ms/step
  measurement was the dev1 attention phase using dev0's KV pointers (wrong stream + slow
  cross-device reads).  Re-measured graph vs direct is 21.1-21.2 vs 21.8-21.9 ms/token best
  and cuts process CPU by ~4.5 ms/token (see **round 8** below).
  **2026-12-17 decode fusions (2×A770, same shape/command):** the fused u4 gate/up decode GEMV
  was broken only by a null `A.gu` scratch (allocated before qwen4exp's late u4 bank build; fixed
  in `moe_u4_setup_all()`, FFCMP cos 0.99994 at il 5), and is now the default; decode CSR
  clear/count/prefix/scatter collapsed into one `moe_csr_build_launch`; dense M=1 `quantize +
  gemv` uses `gemm_i8_quant_group`. Measured step **37.5 -> 32.0-32.2 ms** (~15%) with the
  16-token greedy stream byte-identical; prefill is unchanged (warm 640/653 tokens 913 tok/s
  chunk, 804 tok/s overall with the mode-1 tail).
  **2026-12-17 decode fusion round 2 (2x A770, AOT Release `acm-g10`, oneDNN 2026.1, same
  config; harness `dev/bench_tg <gguf> <depth> 32 1 0-19:gpu.0,20-39:gpu.1`, which syncs per
  token and reads ~2.8 ms higher than `dev/bench_conc`):** the HC residual combine now also
  computes the next HC norm (`q4_hc_combine_norm_launch`), the HC silu folds into the dense
  down GEMV epilogue, the routed reduce + shared gate add fuse into one FFN-tail launch (the
  shared-expert gate dot is one extra workgroup in the router logits launch, overlapping the
  256 expert dots), routed decode silu+quantize is one per-32-group kernel, the GDN conv and
  state update use the existing generic fast path, and the router softmax/top-k also
  builds the decode CSR while the router logits launch quantizes the token activation in
  extra workgroups (the separate `moe_actq` launch still runs for prefill; moving that quant
  into the single top-k workgroup was ~5 ms slower and rejected). Measured `bench_tg` decode:
  depth 512 tg32 **34.4-35.0 -> 32.4-32.5 ms/token** (-2.4 to -2.6 ms, ~7%); depth 1024
  **37.8 -> 35.1 ms**; depth 2048 **37.9 -> 35.3 ms**; the 16- and 32-token greedy streams are
  byte-identical to the all-off baseline (`hash d9dad41601e82183` /
  `ede7ac1be464cadd`). The direct `bench_conc` step should sit ~29.5-30 ms by the same
  difference (not separately re-measured). A/B switches (all default on):
  `PF_Q4_FUSE_HCN=0`, `PF_Q4_FUSE_SILU=0`, `PF_Q4_FUSE_FFN=0`, `PF_Q4_FUSE_SILUQ=0`,
  `PF_Q4_FUSE_RTQ=0`; the GDN conv+state update port uses the existing
  `PF_GDN_CONV_FAST=0` knob.
  **2026-12-17 decode fusion round 3 (2x A770, AOT Release `acm-g10`, oneDNN 2026.1,
  same harness/env/command):** the 35B HC sublayer tail now runs the grouped-int8 `up`
  GEMV (K=256, N=8192), the Q8_0 inject projection and the stream mix in one decode launch
  (`q4_hc_up_mix_inject_launch`, A/B `PF_Q4_FUSE_HCM=0`).  The up GEMV's old RB=16 sub-group
  used only 8 of 32 lanes per output row (ng=8); the fused kernel maps one sub-group to one
  channel across all four streams (lane `s*8+g`), repacks each stream's 8 accumulators into
  lanes 0..7 before `reduce_over_group` (byte-identical gate bits), exchanges the gates
  through SLM and 64 lanes compute one sigmoid per (channel, stream); extra work-groups carry
  the inject projection with the old 256-thread per-row reduction order (two rows per
  512-thread group).  Measured `bench_tg` (sync per token): depth 512 tg32 reps=3
  **31.2 -> 29.6 ms/token** best (mean 31.4 -> 29.8, -1.6 ms ~5%); depth 1024 tg16 reps=2
  **33.6 -> 32.0 ms** best (mean 34.3 -> 32.7); depth 2048 tg16 reps=1 **35.6 -> 33.7 ms**;
  the greedy streams are byte-identical in both arms (`d9dad41601e82183` at 512/32 and
  `5ef5c149d37e1713` at 1024/16 and `ede7ac1be464cadd` at 2048/16), prefill unchanged
  (`562` vs `561` tok/s at 512); the model-free unit test compares gate/inject/mix bit-exact
  (Q8_0 and F32 inject, max|diff|=0) and `ci/kernel_test_map.txt` maps the launcher to
  `test_kernel_units.cpp`.  The old launches remain the fallback for `hc != 4`, low-rank
  `K != 256`, prefill, CPU and `PF_Q4_HCFUSE=0`/`PF_Q4_ABL_NOGEMV`.
  **2026-12-17 decode fusion round 4 — routed gate/up + silu + quantize (2x A770, AOT
  Release `acm-g10`, oneDNN 2026.1, same config):** the SLM activation-staging experiment
  on `moe_u4_gemv_launch` was first run and rejected: plain SLM staging measured 38-45 us/layer
  against 33-40 us/layer unstaged in alternating runs, and a conflict-free transposed
  layout was neutral/slightly slower (warmed microbench 33.7-34.1 us/layer either way, full
  decode 32.0-32.2 vs 31.9-32.0 ms/token); it stays opt-in off (`PF_Q4_ACT_SLM=1`).  The
  all-in-one decode kernel (`moe_u4_gateup_siluq_launch` / `moe_cb4_gateup_siluq_launch`,
  WG512 per (pair, 32-channel block), one output row per sub-group pass to stay under the
  128-register cap, activation and 64-row metadata staged in SLM, exact 32-lane reduction and
  32-channel quantization order) measured **36.7-37.1 us/layer** on the 35B gate/up shape
  (`bench_rem`: np8, K=2048, N=1024; fused vs 38.5-39.2 us/layer for `moe_u4_gemv_launch` +
  `moe_silu_quant_fused_launch`, 39.0 us/layer unstaged), i.e. ~2 us/layer (~0.08 ms/token)
  saved.  Full decode `bench_tg <gguf> 512 16/64 1 0-19:gpu.0,20-39:gpu.1`: tg16 31.9 vs
  32.0 ms/token and tg64 31.5 vs 31.5 ms/token within noise, with **bit-identical streams**
  (`hash b4178eeedb8f3448` / `7ee32338937884da`) and the unit test comparing the single launch
  bit-for-bit against the two-launch path for u4/cb4 and slot-map/non-resident slots.  Default
  on; `PF_Q4_FUSE_GUQ=0` restores the two-kernel path.
  **2026-12-18 decode fusion round 5 — HC combine+norm+down and dense i8 GEMV tiling (2x A770,
  AOT Release `acm-g10`, oneDNN 2026.1, `PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0 PF_Q4_DEC_GRAPH=0`,
  `--layer-map 0-19:gpu.0,20-39:gpu.1`):** the HC residual combine + next RMSNorm + down GEMV +
  post-silu was folded into one decode launch (`q4_hc_combine_down_launch`, `PF_Q4_FUSE_HCD=1`,
  default **off**).  The first version had every one of the 16 down work-groups recompute the
  combined activation and measured ~+0.5 ms/token at depth 512; the final version keeps two
  streams per pass with the exact WG256/8-subgroup combine reduction and the per-thread `v`
  values in registers for the quantizer (work-group 0 writes the out-of-place residual and `xn`
  once).  It is **bit-identical** (unit test `q4_hc_combine_down` res/xn/lo `max|diff| = 0` over
  8192/8192/256; streams match at every depth) and the timing is neutral-to-slightly-slower:
  `bench_tg <gguf> 512 32 1 <map>` 30.1 vs 30.2 ms/token (`d9dad41601e82183` both);
  `512 64 2` alternating 29.7/29.8 vs 29.9/30.0 ms/token (`7ee32338937884da` both);
  `1024 16 1` 33.2 vs 33.2 (`5ef5c149d37e1713` both);
  `2048 16 1` 34.5 vs 34.0 (`ede7ac1be464cadd` both), and `2048 32 1` alternating 33.1/32.9 vs
  32.9/33.4 (`396da6359a9ea878` both) — within box drift.  The HCTIME ~24 us/call for
  `q4_hc_combine_norm_launch` was a profiling-queue figure; on the in-order decode queue the
  separate launch cost is much smaller and is offset by the redundant combine work in 16
  work-groups, so the switch stays off and the old two-launch path is the default.
  The dense i8 grouped GEMV tiling experiment (`i8_grp_quant_gemv_launch` walking several row
  tiles after one quantization, bit-identical: unit test `i8_grp_quant_gemv tiles3` n=40
  `max|diff| = 0`) was also measured and reverted: forcing 4 tiles made the GDN call group
  (total rows 12352, K 2048) 30.5 vs 30.1 ms/token at depth 512 (`512 64 2`), and auto tiling
  was 30.2-30.3 vs 30.1-30.2 — the larger SLM metadata lowers resident work-groups and the
  extra runtime loop costs more than the ~772x redundant quantization it removes.  No tiling
  code or switch is kept in the tree.
  **2026-12-18 decode token-mixer round 5 (2x A770, AOT Release `acm-g10`, oneDNN 2026.1,
  `bench_tg <gguf> <depth> 32 3 0-19:gpu.0,20-39:gpu.1`, env `PF_PREFIX_CACHE=0 PF_HEAD_U4=0
  PF_MOE_DOWN_I8=0 PF_Q4_DEC_GRAPH=0`; full-residency bank 40/40 checked for every cell):**
  * **GDN `gated_norm` + `ssm_out` fusion (bit-exact).** `q4_gdn_norm_quant_gemv_launch`
    merges `gated_norm_launch` into the activation-quantization phase of the single-segment
    dense-int8 `ssm_out` GEMV: phase 1 computes the per-head RMSNorm + `sigmoid(z)` gate with
    the exact `gated_norm_launch` accumulation/expression order and then the same 32-value
    quantizer, f16 scale bits and integer group sums; phases 2/3 are
    `i8_grp_quant_gemv_impl`'s weight-scale staging and dp4a row loop. The model-free unit
    test compares bit-for-bit against `gated_norm_launch` + `i8_grp_quant_gemv_launch` for
    `(h=8,d=128,N=33)`, `(h=3,d=64,N=5)` and `(h=8,d=128,N=17)` with `sigmoid` and `silu`
    gates (`max|diff|=0.000e+00`, out-of-scope geometry declined). Standalone A770 microbench
    (K=4096, N=2048, 300 launches): two launches **0.0457** -> fused **0.0424 ms/layer**
    (~0.10 ms/token over 30 GDN layers). Full decode depth 512 tg32 reps=3: **29.5 best /
    29.7 mean** fused vs **29.5 / 29.7** `PF_Q4_FUSE_GN=0` (below the ~0.2 ms run noise;
    tg32 reps=1 29.9 vs 30.0), both hash `d9dad41601e82183`. Default on; `PF_Q4_FUSE_GN=0`
    restores the two launches; prefill, CPU and unsupported geometry fall back anyway.
  * **Decode attention split cap (large win, reduction-order change with identical streams).**
    `q4_configure` caps `n_splits` to 4 for the prefill `partials` memory, but `forward.cpp`
    also capped decode `nsp` at that same `n_splits` although decode's `partials_dec` is sized
    at `dec_splits` (160 on A770) and the sparse QSA path already uses `dec_splits`. Dense
    decode now uses `dec_splits` as its ceiling (floor 16; depths 512/1024 select nsp=16);
    `PF_Q4_ATTN_DEC_NS=4` restores the old count. Standalone kernel probe (A770, 16 heads,
    2 KV heads, head_dim 256, f16 KV, 513 keys): nsp 1/2/4 = **0.680/0.354/0.181-0.230
    ms/layer** vs **0.052** at nsp=16, **0.0237** at 64, **0.0265** at 160. Full decode tg32
    reps=3: depth 512 **27.9 best / 28.0 mean** vs **29.5 / 29.7** (nsp=4; **-1.6 ms/token**,
    hash `d9dad41601e82183` both); depth 1024 **28.5 / 28.7** vs **31.9 / 32.1** (nsp=4;
    **-3.4 ms/token**, hash `0d2b24dad5e83d3f` both); depth 512 nsp=64 27.8/28.0 and nsp=160
    28.7/28.9 (combine grows). Baseline nsp=2 ablation (`PF_Q4_ATTN_NSP_MIN=1`) measured 32.2
    ms/token (+2.3 ms) with the same hash. The split boundaries change the low bits of the
    attention partials (not bit-identical) - the accepted reduction-split semantic-quality
    category - while the emitted streams are identical; QSA sparse attention (pos > 2048)
    already used `dec_splits` and is unchanged.
  * Rejected in the same round (bit-exact where noted, measured, not shipped): fusing
    `attn_combine` into the `wo` GEMV quant phase is bit-identical (0/2048 differing) but
    **0.0440 -> 0.1074 ms/layer** (2.4x slower, +0.64 ms/token) because `attn_combine` is
    only ~4 us and the fused kernel re-reads the 66 KB split partials and redoes the exp merge
    in all 128 `wo` work-groups; removed. Attention-kernel latency tweaks (per-block table
    hoist, full K/V prefetch, K-only prefetch) are bit-identical but 0.18-0.23 -> 0.22-0.25
    ms/layer at nsp=4 (nsp=16 0.052 -> 0.075 for prefetch), so the inner loop is unchanged.
    GDN decode geometry sweeps on the baseline binary (`PF_GDN_COLS_MIN=1 PF_GDN_COLS=2`
    29.7, `COLS=4` 30.3, `PF_GDN_WG=4` 29.9, `WG=16` 30.0 ms/token, all hash identical) keep
    the A770 defaults; GDN conv+gdn standalone microbench is 0.0220+0.0221 =
    **0.0441 ms/layer**. QSA at short decode depth: `PF_Q4_NOQSA=1` plain **29.8 vs
    29.9-30.0 ms** (same hash) and `PF_QSA_TIME=1` shows **0.75 ms/token** host work (copy
    0.17, host k_proj 0.56, update 0.01) hidden under the 1.6 ms LM head, so the deferred
    copy/update path stays. Baseline `PF_Q4_PHASE=1` diagnostic (adds a wait per phase; wall
    34.2 ms vs 30.0 plain, phase sum 23.9 ms): GDN30 qkv 3.2 / core 2.5 / gn 0.6 / out 1.4 ms,
    attention10 qkv 0.9 / rope 0.4 / core 3.7 / wo 0.5 ms (NOQSA wall 33.2 ms, phase sum
    23.2 ms, attention core 2.7 ms).
  
  **2026-12-18 decode token-mixer round 6 — dense int8 GEMV / GDN / attention kernel
  fast paths (2x A770, AOT Release `acm-g10`, oneDNN 2026.1, same `bench_tg` harness/env,
  `bench_tg <gguf> <512|1024> 32 2 0-19:gpu.0,20-39:gpu.1`; OLD = all seven switches below
  off, NEW = defaults on; processes alternating OLD/NEW, two processes per side, hash per
  cell):**
  * **Dense mixer int8 GEMV (`i8_grp_quant_gemv_fast_launch`, `PF_MIXER_GEMV_FAST`,
    `PF_Q4_GN_GEMV_FAST`; bit-identical).** The 35B all-dense-int8 store converts every
    dense Q8_0/F32 tensor, so the 35B mixer takes `gemm_i8_quant_group` /
    `q4_gdn_norm_quant_gemv_launch`, not the raw `gemv_mix_q8_f32` path: the fast form
    computes the integer group dot with `dp4a_s8s8` directly (the 0x80 bias XOR and the
    128*sum(act) correction - and therefore the phase-1 integer group-sum reduction, the
    xs plane and its SLM read/subtract - are algebraically redundant), reads the f16 weight
    scale from the g-major plane directly instead of staging it in SLM (the work-group's
    consecutive rows hit the same cache lines), and uses RB=32 work-groups on a 1024-thread
    card (halving the redundant per-work-group activation quantization; RB=16 otherwise).
    q4_gdn_norm_quant_gemv keeps the gated RMSNorm + per-32-group quantizer phase once per
    work-group. Model-free unit tests: `i8_grp_quant_gemv_fast` is bit-identical to
    `i8_grp_quant_gemv_launch` for 1/2/3/4 segments with/without `up` silu, residual and
    post-silu scale (all four up/post combinations); `q4_gdn_mixer` cases `(h=8,d=128,N=33/17)` and `(h=3,d=64,N=5)` have
    `max|diff|=0`. Standalone A770 microbench (alternating, 6 rounds): GDN qkv+gate+beta+alpha
    group 115.0 -> 99.6 us/layer; attention qkv group 76.9 -> 70.6 us/layer; ssm_out shape
    (K=4096,N=2048) 36.95 -> 31.2 us/layer; fused q4 gated_norm+ssm_out 41.9 -> 33.5 us/layer
    (mean 48.4 -> 35.9). `PF_MIXER_GEMV_FAST=0` / `PF_Q4_GN_GEMV_FAST=0` restore the old
    kernels (HC/shared callers keep `gemm_i8_quant_group`).
  * **GDN conv (`PF_GDN_CONV_WG4`) and recurrence (`PF_GDN_SHARED_QK`); bit-identical.**
    Decode conv (`!cross_row && n_real == 1 && kernel_size == 4 && head_k_dim == 128`) runs
    a 128-thread work-group per channel group with one channel per thread; warp 0 recomputes
    the exact `((v0^2+v2^2)+(v1^2+v3^2)) -> sg_sum` norm tree from SLM values, 4x the
    parallelism of the 64-warp warp-per-group kernel (microbench 16.1 -> 9.3 us/layer;
    `gdn_conv` unit test `max|diff|=7.45e-9`, state update exact). Decode float4 GDN stages
    the work-group's q/k head in SLM once (the 8 warps cover one head's column groups) so the
    redundant global q/k reads collapse from 4 MB/layer to ~0.5 MB; same dot4/fma4/sg_sum
    order (microbench 34.25 -> 30.85 us/layer; `gdn_shared_qk` unit test tolerance PASS).
    Other geometry/prefill/CPU paths fall back to the existing kernels.
  * **Attention compute (`PF_ATTN_COMBINE_FAST`, `PF_Q4_ATTN_NSP_DEPTH`,
    `PF_QK_NORM_SPLIT`).** `qk_norm_rope` now launches one 32-thread work-group per head
    group instead of one `n_sg*32`-thread work-group per token (same arithmetic, bit-exact;
    standalone 28.2 -> 13.5 us/layer). `attn_combine` now uses one work-group per
    (head, 64/32-dim chunk), computes `exp(m_s-M)` once per split into SLM instead of in
    every dimension thread, and (when the `[n_splits][G]` partial tile fits half the card's
    SLM budget) streams the tile into SLM with L=min(16,max_wg/G) loader roles and runs the
    exact sequential split accumulation from SLM (otherwise 4-way load prefetch). Bit-exact
    against the old combine (unit test `attn_combine_fast` with nsp=13 covers the staged
    path and the unroll tail, nsp=200 covers the direct-read path). The decode split count
    now scales as `16*round(sqrt(max_nkv/64))` (48 at
    513 keys, 64 at 1025) instead of 16 at both (`PF_Q4_ATTN_NSP_DEPTH=0` restores 16).
    Microbench A770 f16 513 keys (core+combine): old nsp=16 76.4 us/layer -> nsp48 43.8
    us/layer; 1025 keys old nsp=16 123.6 -> nsp64 57.5. This is the accepted reduction-split
    change; greedy streams are identical at all measured cells: depth 512
    `d9dad41601e82183`, depth 1024 `0d2b24dad5e83d3f` (also tg8 `d9405c7113a8ac6e`, tg16
    `b4178eeedb8f3448`).
  * **Full-model A/B (OLD -> NEW; best / mean ms/token):** depth 512 **26.7 / 26.85 ->
    25.5 / 25.6** (-1.2 best, -1.25 mean, 37.4 -> 39.2 tok/s best), OLD cells `26.7/26.9`
    and `26.7/26.8`, NEW `25.5/25.6` and `25.5/25.6`; depth 1024 **27.3 / 27.6 -> 25.6 / 25.95**
    (-1.7 best, -1.65 mean), OLD `27.3/27.6` twice, NEW `25.7/26.0` and `25.6/25.9`; hashes
    `d9dad41601e82183` (512) and `0d2b24dad5e83d3f` (1024) both sides. Leave-one-out
    attribution (tg16 reps=1, single run/cell, same hash `b4178eeedb8f3448`, ±0.5 ms run
    noise): OLD 27.4, all-on 26.1; off `PF_MIXER_GEMV_FAST` 27.0, `PF_Q4_GN_GEMV_FAST`
    27.1, `PF_GDN_CONV_WG4` 27.4, `PF_GDN_SHARED_QK` 26.7, `PF_ATTN_COMBINE_FAST` 27.2,
    `PF_QK_NORM_SPLIT` 26.9, `PF_Q4_ATTN_NSP_DEPTH` 27.1 - every switch is directionally a
    win; the sum is dominated by the dense GEMV / q4-GEMV paths and the attention
    combine+nsp pair (the latter interact strongly, hence the leave-one-out sum exceeds the
    all-off delta).
  * **Rejected / not applicable in this round:** bit-exact split-K for the ssm_out/wo shape
    (RPW=16, SK=2 warps per row, stored int qd + sequential recompute) measured 34.9 us vs
    RB=32 direct 31.2 us (extra barrier/terms + 2x phase-1 redundancy); RPW=8 SK=4 40.0 us;
    per-lane `uint4` xq loads and K-unroll=2 neutral, transposed meta worse; GDN float4
    C=2 (32.0 us) and C=4 (52 us) remain unshipped (C=1 shared is 30.85; decode stays
    `c=1` via `cols_min`); attention split count 160/96 loses to 48/64 with the staged
    combine; combine+wo fusion remains rejected from round 5 (not retried); `PF_Q4_NOQSA=1`
    short-depth ~0.1 ms unchanged; the raw mixed Q8_0+F32 kernel `gemv_mix_q8_f32_kernel`
    was inspected but is unreachable on this file (all dense tensors are converted to the
    oneDNN int8 store; `PF_Q4_DNNL_DEC=0` throws because raw weights are not uploaded), so
    its load-width/loop-latency opportunities could not be measured or validated here.

  **2026-12-18 decode tail/PLE round 5 — bit-exact BF16 PLE projection + decode M=1 down
  geometry (2x A770, AOT Release `acm-g10`, oneDNN 2026.1, same `bench_tg` config/command,
  depth 512 tg32 reps=1, `0-19:gpu.0,20-39:gpu.1`, KV f16):** the PLE projections are BF16
  (GGUF type 30) and ran on the host (`hgemv2`, 1.1-1.2 ms of host time/token at layer 1).
  The in-kernel BF16 copy of the host AVX-512 `dequant_sb(30)` + `dot_f32_avx512` order
  (16-lane FMA chains per 256-value superblock, the emitted `_mm512_reduce_add_ps` tree
  `((g0+g2)+(g1+g3))`, sequential superblock adds) reads raw BF16 key/value copies kept on
  the card (41.9 MiB total on the 35B; allocated after the full-resident expert banks out of
  the 128 MiB reserve) and writes the same host-USM key/value buffers the device PLE gate
  consumes (`PF_Q4_PLE_XACT`, default on; host AVX-512 guard, decode M=1 only; allocation
  failure falls back to the host path).  The model-free unit test checks it bit-for-bit
  against the host scalar reference and the real `cpu_gemv_group` AVX-512 path
  (`mism=0`, max|diff|=0).  Separately, the decode `moe_grp` auto tile now selects case 61
  (`M=1, NSG=32, C=1`, 256-thread work-group, 32 one-column slices) instead of case 58
  (`NSG=16, C=2`, 128 threads): the per-column 8-lane K reduction and its order are
  unchanged, the 32-token stream is byte-identical, and the shape gate keeps case 58 for
  `K%256!=0` / `N%32!=0` and case 59 for `n_pairs>top_k` (batched decode).
  Measured `bench_tg` depth 512 tg32: base **30.0-30.1 ms/token** (`hash
  d9dad41601e82183`); `PF_Q4_PLE_XACT=1` **29.1-29.2** (-0.8-0.9); `PF_MOE_CFG_DEC=61`
  **29.5-29.6** (-0.4-0.5); both **28.7** (-1.25-1.4 ms, ~4.5%) in two alternating runs,
  same hash; the final default-on binary re-measured **28.9** vs 30.0-30.1 (-1.1-1.2 ms),
  same hash.  Depth 1024 tg32: base **32.3-32.8** vs both **31.1-31.2** (-1.5-1.6 ms) and
  the final default-on binary **31.2-31.6**, `hash 0d2b24dad5e83d3f` unchanged in both arms.  Investigated and rejected: the KC=512
  SLM-staged M=1 down tiles (`PF_MOE_CFG_DEC=60/62/63`, cases 60/62/63) measured
  28.3/27.0/27.1 ms/token but changed the stream hash (`c9d6afa0ed3b5eb7` / `171bb79dc8e18503`)
  so they are removed, not shipped; `PF_Q4_FUSE_SHDN=1` (shared down fused into the FFN tail,
  bit-identical, unit test max|diff|=0) measured 30.0 vs 30.1 ms/tok (30.1 combined —
  inside noise, opt-in off); `PF_Q4_TAIL_PREF=1` 29.9-30.0 vs 30.1 (inside noise, off);
  routing the LM head through quantize + `i8_grp_gemv` (`PF_Q4_GEMV_FUSE_MAXN=8192`)
  30.0 vs 30.1 (neutral, off); router-logits 256-thread grouping (`PF_MOE_RT_LWG=8`)
  30.1 vs 30.0 (neutral, reverted); local-fence barriers (`PF_Q4_PLE_LBAR=1` 30.0 vs 30.1,
  `PF_MOE_RT_LBAR=1` 30.1 vs 30.0; both neutral, reverted); keeping the PLE key/value host
  pages (`PF_Q4_PLE_KEEP=1`) 30.0 vs 30.1 (neutral, reverted; the first decode token's
  minor-fault burst is not visible in the 32-token mean).  `test_q4_ple` runs all bit-exact
  cases OK on the A770 box; `ci/kernel_test_map.txt` maps `q4_ple_bf16_gemv_launch` and
  `q4_moe_reduce_gate_combine_shdn_launch` to `test_q4_ple.cpp`; `check_kernel_coverage.py`
  reports 236/236 unit-tested kernels and only the pre-existing stale `qsa_pool_store_launch`
  row.  Risk/follow-up: the new AUTO decode geometry was measured on the 35B Q4_K_M file;
  other runtime-banked shapes fall back to 58 when the alignment gate fails and should be
  re-measured (the reduction order is unchanged).
  **2026-12-18 decode dense / HC / argmax geometry round 6 (2x A770, AOT Release `acm-g10`,
  oneDNN 2026.1, standard env `PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0
  PF_Q4_DEC_GRAPH=0`, map `0-19:gpu.0,20-39:gpu.1`, KV f16, 35B Q4_K_M):** four bit-exact
  geometry changes, all default on with A/B switches.  (1) `PF_Q4_I8Q_W2` adds a warp-split
  `i8_grp_quant_gemv_launch` geometry for the 35B shared gate/up (K=2048, 512+512 rows): two
  warps share a row, each computes the integer 32-value group dots (split into exact integer
  partial sums) and stages them in SLM, and the first warp replays the original float
  accumulation loop and sub-group reduction; (2) `PF_Q4_I8Q_DN` splits the K=512 shared-down
  group 32 bytes across lanes 0..15/16..31 and folds the two exact integer half-dots with a
  group shift before the original lane term and 32-lane reduction.  Steady-clock A770 AOT
  circle measurements on the production shapes (production-source harness, alternating
  rounds, best): W2 shared gate/up (K=2048, 512+512 rows, no `up`) 13.96 -> 13.36 us/call
  (with an `up` pointer 16.22 -> 14.71); DN shared down (K=512, 2048 rows, `up` set) 9.44 ->
  9.44 us/call (neutral; 4096 rows 13.26 -> 12.92); the earlier 400-iteration microbench
  over-stated these two because it ran the slower arm first on a cold/boosting clock.
  (3) `PF_Q4_I8Q_W4` splits the per-layer HC down (K=8192, N=256) across four warps per row
  (same SLM integer-dot exchange, 1024-thread WG, 48 KB SLM reserve): 28.12 -> 18.44 us/call
  (2 calls/layer x 40 = ~0.77 ms/token); the W4/RB4 (22.78 us) and W8/RB4 (18.58 us) forms
  are slower and rejected.  (4) `PF_Q4_HCN_FAST` is a
  fixed-geometry (`n_embd=2048`, `hc=4`) HC combine+norm kernel with the same per-thread
  element stride, WG256 tree and SLM reduction; only its final store loop is unrolled (the
  first-pass loop keeps the runtime order).  A full unroll of the first pass changed the AOT
  `ss += x*x` reduction by 1 ulp (max|d| 4.8e-7 and 93k/4.19M output bits at n_tok=512), so it
  was rejected; the bit-exact form measures 11.64 -> 11.54 us/call in a steady-clock A770
  round-robin microbench (~0.1 us/call, ~0.01 ms/token over 80 calls; end-to-end below noise).
  WG512/1024 change the reduction tree (max|d| 1.19e-7) and are not used.  `PF_Q4_ARGMAX_UNROLL`
  gives the one-row device argmax eight loads in flight per lane with the same lane-to-index
  map and tie rule: 116.99 -> 70.3 us/token for the 248320-vocab row (steady-clock A770 L0;
  ~0.047 ms/token; a 128-workgroup two-launch partial form measured 11.95 us but needs extra
  device scratch and is not shipped).
  All four are bit-identical in model-free unit tests (max|diff|=0, comparing the A/B-off and
  A/B-on kernels in one process) and the full decode streams are byte-identical to the
  all-off arm: `hash d9dad41601e82183` at depth 512 / tg32 and `hash 0d2b24dad5e83d3f` at
  depth 1024 / tg32.  `dev/bench_tg` depth 512 tg32 reps=2, two alternating off/on cycles
  (`bench_tg <gguf> 512 32 2 0-19:gpu.0,20-39:gpu.1`): off best **27.0 / 27.0**, mean
  **27.1 / 27.2**; on best **26.5 / 26.5**, mean **26.6 / 26.7** (-0.5 ms).  Depth 1024
  tg32 reps=2: off best **27.7 / 27.7**, mean **27.9 / 27.9**; on best **27.1 / 27.1**, mean
  **27.3 / 27.3** (-0.6 ms).  Every prefill/decode trace margin and the token stream are
  identical between the arms (`d9dad41601e82183` / `0d2b24dad5e83d3f`), so the whole-model
  decode is bit-exact, not merely stream-identical.  Isolated depth-512 arms: W4-only best
  **26.5** / mean **26.7** (the gain is the W4 HC-down occupancy), DN-only 27.0 / 27.1, W2-only
  27.0 / 27.2 (neutral in wall time; their kernel A/Bs are above), all-off 27.0 / 27.1.
  Investigated and rejected: the
  LM head at N=248320 is already at the streaming floor (base rb16 1328.8 us = 406.6 GB/s;
  tiles 16/64 = 1523/1616 us, rb32 = 1408 us, rb8 = 1419 us); pair-unrolled quant-GEMV with
  tiles for shared was slower (up 19.04 + down 10.76 = 29.80 us/layer at tile 2 vs 20.10
  split; tile 1 regressed to 77.7 us); a 4-lane-per-group split of the K=256 HC up in the
  generic GEMV regressed (14.06/14.60 vs 11.58 us).  The new templates are internal to
  `w4_gemv.cpp`, `q4exp.cpp` and `mtp_argmax.cpp`; no new launcher declaration, so
  `ci/kernel_test_map.txt` keeps the existing `i8_grp_quant_gemv_launch` /
  `q4_hc_combine_norm_launch` / `mtp_argmax_launch` rows and their tests cover the new
  geometries (tails, segment crossings, post-silu, tie-breaking).
  **2026-12-18 decode router/down round 6 — real auto case-61 down, hoisted
  grouped-down loads, rank-scan top-k, parallel CSR prefix and FFN-tail workgroup
  sweep (2x A770, AOT Release `acm-g10`, oneDNN 2026.1, standard env
  `PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0 PF_Q4_DEC_GRAPH=0`, layer map
  `0-19:gpu.0,20-39:gpu.1`, command `dev/bench_tg <gguf> <depth> 32 1
  0-19:gpu.0,20-39:gpu.1` (tg16: `512 16 1`), one process per cell, alternating
  baseline/all-on pairs):** A/B env: baseline `PF_MOE_CFG_DEC=59
  PF_MOE_DOWN_HOIST=0 PF_MOE_RT_RANK=0 PF_MOE_RT_CSRPAR=0`; all-on explicitly
  `PF_MOE_CFG_DEC=61 PF_MOE_DOWN_HOIST=1 PF_MOE_RT_RANK=1 PF_MOE_RT_CSRPAR=1`.
  The measured binary predates the default flip, so the explicit all-on env is
  what the current auto-61/rank/hoist/CSRPAR defaults select on this geometry.
  * **Auto M=1 down tile (default, bit-exact).**  The down launcher was passed
    `top_k = 1` instead of the model's `k`, so the auto gate `n_pairs <= top_k`
    was false on a one-token decode and the 32 Q5_K/Q6_K down layers silently
    stayed on case 59 (M=2, 128-thread WG).  Passing `pair_top_k = k` makes
    them take case 61 (`M=1, NSG=32, C=1`, 256-thread WG, 32 one-column
    slices), the tile already measured in round 5 (where `PF_MOE_CFG_DEC=61`
    measured -0.4-0.5 ms/token against the then-auto path whose down was still
    case 59).  The current default now equals forced 61; in the fresh forced-59
    vs forced-61 sweep below the move measures **27.7 -> 27.2 ms/token** at
    depth 512 tg32 (-0.5 ms; forced 59 also holds gate/up at 59), same hash
    `d9dad41601e82183`.
  * **`PF_MOE_DOWN_HOIST=1` (default, bit-exact, auto/forced case 61 only).**
    On that decode path the Q5_K/Q6_K grouped down kernel hoists the superblock
    `qs/ql/qh` words (5 / 6 word loads per lane instead of 16 / 16) and the
    12/16 scale bytes (3 / 4 word loads instead of 16 / 8 byte loads) out of the
    eight-group loop; every per-group operand and the two sequential `fma`s per
    group are unchanged, so output is bit-identical.  Model-free
    `test_grouped_down_hoist` checks Q5_K and Q6_K bit-exact against the
    unhoisted path and against the scalar dequant reference.  On top of auto 61:
    **26.9** vs 27.2 (-0.3 ms), same hash.
  * **`PF_MOE_RT_RANK=1` (default for n_expert<=256, top_k<=8; bit-exact).**
    The rank-scan top-k's inner loop now batches the broadcast SLM loads eight
    at a time (integer rank count, tie rule unchanged).  **26.5** vs 26.9
    (-0.4 ms), same hash; `=0` restores the k-round warp selection, and the
    512-expert/top-10 geometry keeps k rounds by default.
  * **`PF_MOE_RT_CSRPAR=1` (default, bit-exact).**  The fused decode router's
    CSR prefix is computed across the whole work-group (sub-group inclusive
    scan + cross-warp offsets, parallel writes of `off/active/pair`) instead
    of one thread's serial 256-expert loop and stores.  The CSR arrays are
    bit-identical (`test_moe_kernels` A/Bs rank, CSR-par and both fused vs the
    old path).  On top of hoist+rank: **25.3** vs 26.5 (-1.2 ms), same hash.
  * **Combined alternating A/B:** depth 512 tg32 baseline (forced case 59,
    other switches off) **27.7, 27.7** vs all-on **25.3, 25.3 ms/token**
    (-2.4 ms, -8.7%) in two alternating pairs, hash `d9dad41601e82183`; depth
    512 tg16 **28.1** vs **25.6** (hash `b4178eeedb8f3448`); depth 1024 tg32
    **28.6, 28.6** vs **26.1-26.2** (hash `0d2b24dad5e83d3f`; -2.4-2.5 ms,
    -8.5%).  All stream hashes are unchanged.
  * **Explored and rejected:** temporarily widening the FFN-tail kernel
    work-group to 64 and 128 threads in an earlier reps=2 alternating sweep on
    the same box measured 25.2-25.4 vs 25.0-25.1 ms/token (slower; reverted,
    default stays 256); the existing one-lane-per-group Q5_1 down
    (`PF_Q4_Q5_LANE=1`) measured 25.8-25.9 vs 25.0-25.1 with the same hash
    (slower on this 35B decode because the 8-lane split already has the higher
    occupancy; stays default off); a fused grouped-down+reduce tail was designed
    (warp per routed pair, 4-column blocks, weighted sum in rank order in SLM)
    but not shipped in this round — the remaining tail is one 8-workgroup
    reduce plus the 64 KiB/layer `A.acc` traffic, which is smaller than the
    router/CSR win already captured, and it would need a full AOT relink to A/B.
  **2026-12-19 merged round-7 combined result — device step_info mirror, GDN coefficient precompute, signed HC-down vsplit, profile-backed HC combine width/fast grouped-int8 splits, fused routed down+reduce/shared-gate tail and trimmed router schedule (2x A770, AOT Release `acm-g10`, oneDNN 2026.1, built on the remote box with full concurrency, `bench_tg <gguf> <512|1024> 32 1 0-19:gpu.0,20-39:gpu.1`, env `PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0 PF_Q4_DEC_GRAPH=0`):** round-7 switches all off (`PF_Q4_HCN_WG=256 PF_Q4_I8Q_FAST=0 PF_MOE_DOWN_TAIL=0 PF_MOE_RT_FAST2=0 PF_Q4_DINFO=0 PF_Q4_GDN_PRE=0 PF_Q4_HCDN_VS=0`) vs defaults on: depth 512 tg32 OFF **23.3-23.4** -> ON **21.9-22.0 ms/token** (-1.4 ms, -6.0%; 45.5-45.7 tok/s bench_tg; hash `d9dad41601e82183` identical); depth 1024 tg32 OFF **24.1** -> ON **22.5 ms/token** (-1.6 ms, -6.6%; 44.5 tok/s; hash `0d2b24dad5e83d3f` identical). Subtracting the ~2.8 ms `bench_tg` per-token host sync puts the forward step near ~19.1 ms (~52 tok/s). A770 tests rebuilt/run remotely: `test_dev_profile`, `test_kernel_units`, `test_kernel_units_native`, `test_kernel_units_attn2`, `test_moe_kernels`, `test_kernel_units_moe2` (`PF_SKIP_DPAS=1`) all OK; coverage 239/239 mapped with only the pre-existing stale `qsa_pool_store_launch` row.
  **2026-12-19/20 merged round-12 combined result — cooperative HC sublayer mega-kernel (32×1024 resident grid), opt-in GDN mega-kernel, fused router/shared launches and PLE epilogue/persistent BF16 GEMV (2x A770, AOT Release `acm-g10`, oneDNN 2026.1, remote 28-core full-concurrency build, `bench_tg <gguf> 512 32 2 0-19:gpu.0,20-39:gpu.1`, env `PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0`):** round-12 switches off (`PF_Q4_DEC_GRAPH=0 PF_Q4_HC_COOP=0 PF_Q4_ROUTER_FUSE=0 PF_Q4_PLE_FUSE=0 PF_Q4_PLE_GEMV_WGS=0`; GDN mega default off) direct best 17.8/mean 18.0 -> default **direct best 17.5/mean 17.6 ms/token (57.3 t/s best; hash `d9dad41601e82183` identical)** and **graph best 17.1/mean 17.5 ms/token (58.4 t/s best; hash identical)**; depth1024 isolated cells direct 17.6/17.8 graph 17.3/17.8 vs 18.0/18.1 and 17.6/18.2 (`0d2b24dad5e83d3f` identical). Isolated: router/shared fusion removes 40 launches/token and PLE epilogue 3->1 plus persistent BF16 GEMV 0.240->0.201 ms (launch audit 596->554 launches/token; depth512 direct 17.8/17.9->17.4/17.5, graph 17.4/17.8->17.2/17.5); cooperative HC sublayer kernel fuses 3 launches into 1 for 77/80 sublayers (HC launches 240->~86) and is time-neutral (direct 17.9/18.0 vs 17.9/18.0, graph 17.4/17.8 vs 17.5/17.8) so it ships default-on A770 only as a host/launch reduction with exclusive-code risk; GDN three-stage mega-kernel (`q4_gdn_mega_launch`, 64×1024 resident barrier) is bit-exact but neutral/slower (129.0-129.7 vs130.1 us/layer) and stays default off (`PF_Q4_GDN_MEGA=1`). Remote A770 tests: `test_model_profile`, `test_dev_profile` (unknown HC-coop expectations fixed), `test_kernel_units`, `test_kernel_units_native`, `test_kernel_units_attn2`, `test_moe_kernels`, `test_kernel_units_moe2` (`PF_SKIP_DPAS=1`), `test_q4_ple`, `test_q4_graph` (`PF_HEAD_U4=0`: `max|diff|=0 mismatches=0 top1=8/8`) all OK; boundaries clean; coverage count unit-tested with only the pre-existing stale `qsa_pool_store_launch` row failing.
  **2026-12-19/20 merged round-11 combined result — article-guided occupancy work: distributed HC-down finalize, persistent embed grid, GDN conv + attention qkv persistent grids, 1024-thread fused gate/up + exact embed, attention combine full-SLM staging (2x A770, AOT Release `acm-g10`, oneDNN 2026.1, remote 28-core full-concurrency build, `bench_tg <gguf> 512 32 2 0-19:gpu.0,20-39:gpu.1`, env `PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0`):** round-11 switches all off (`PF_Q4_DEC_GRAPH=0 PF_Q4_HCDN_DIST=0 PF_EMBED_PERSIST=0 PF_Q4_GDN_CONV_PERSIST=0 PF_Q4_GEMV_PERSIST=0 PF_Q4_GUQ_WG=512`) direct **best 18.3/mean 18.5** -> default **direct best 17.8/mean 17.9 ms/token (56.3 t/s best; hash `d9dad41601e82183` identical)** and **graph best 17.4/mean 17.8 ms/token (57.4 t/s best; hash identical)**, a further -0.5–0.7 ms (~3–4%) over round-10's 18.2/18.0. Isolated: HC distributed exact finalize 11.75–12.21 -> 10.34 us/down call, persistent embed exact 8 WGs (from128/8192), HC up-mix inject staging/null-gate small, `decode.hcdn_dist` default A770=1 other=0, `shape.embed_wgs=128` all; GDN conv persistent 64×1024 WGs 80.5->77.0 us/layer, attention qkv persistent 32×1024 65.4->57.9 (346 GB/s), `attn.dec_nsp_depth_div` A770 50 (nsp48@512/80@1024), combine staging up to full SLM budget; fused u4/cb4 gate/up+silu+quant WG1024 doubles warps (2048->4096) 18.0/18.3 -> 17.6/18.0 graph at depth512, 18.0/18.7 ->17.7/18.1 at 1024, `moe.gu_siluq_wg` A770=1024/Iris/140V=512; exact embed grid `max_rows`. Remote A770 tests: `test_model_profile`, `test_dev_profile`, `test_kernel_units`, `test_kernel_units_native`, `test_kernel_units_attn2`, `test_moe_kernels`, `test_kernel_units_moe2` (`PF_SKIP_DPAS=1`), `test_q4_graph` (`PF_HEAD_U4=0`: `max|diff|=0 mismatches=0 top1=8/8`) all OK; `check_arch_boundaries.py` clean; `check_kernel_coverage.py` 244/244 unit-tested with only the pre-existing stale `qsa_pool_store_launch` row failing.
  **2026-12-19 merged round-10 combined result — decode LM head split across both GPUs, single-token GDN/attention persistent-grid specializations, HC Q8_0 inject exact-order F32 preconversion (2x A770, AOT Release `acm-g10`, oneDNN 2026.1, remote 28-core full-concurrency build, `bench_tg <gguf> 512 32 2 0-19:gpu.0,20-39:gpu.1`, env `PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0`):** round-10 switches all off (`PF_Q4_DEC_GRAPH=0 PF_Q4_HEAD_SPLIT=0 PF_Q4_HC_INJ_F32=0 PF_GDN_NORM_SPEC=0 PF_Q4_GDN_BETA_EARLY=0 PF_Q4_GN_SPEC=0 PF_Q4_GEMV_PERSIST=0`) direct best 20.4/mean 20.5 -> default **direct best 18.2/mean 18.4 ms/token (54.8 t/s best; hash `d9dad41601e82183` identical)** and **graph best 18.0/mean 18.3 ms/token (55.7 t/s best; same hash)**, a -2.2 ms/-10.8% merged gain over round-9. Isolated: LM-head split direct 19.6/19.8 vs 20.3/20.5 at depth512 and 19.8/20.0 vs 20.7/20.8 at 1024 (graph 19.3/19.6 and 19.4/20.0; extra 258 MiB on dev1 for upper head rows; skip when native u4 head store exists / `PF_Q4_HEAD_SPLIT=0`); GDN/attention specializations depth512 direct 19.9/20.0 vs 20.2/20.4, graph 19.6/19.8 vs 20.0/20.3, depth1024 direct 20.2/20.4 vs 20.6/20.7/graph 19.7/20.2 (GDN conv/qkv 79.25 us/layer, recurrence 18.0, norm+quant+ssm 31.81, attention qkv 63.9/rope18.5/core+combine60.2/wo31.0); HC Q8_0 inject -> exact-order F32 preconvert adds 10 MiB total, HC up+mix+inject 27.97 -> 16.10 us/call, depth512 direct ~20.3/20.5 -> 19.4/19.5/graph 19.1/19.3, depth1024 graph 19.3/19.5. Remote A770 tests: `test_model_profile`, `test_dev_profile`, `test_kernel_units`, `test_kernel_units_native`, `test_kernel_units_attn2`, `test_moe_kernels`, `test_kernel_units_moe2` (`PF_SKIP_DPAS=1`), `test_q4_graph` (`PF_HEAD_U4=0`: `max|diff|=0 mismatches=0 top1=8/8`) all OK; `check_arch_boundaries.py` clean; `check_kernel_coverage.py` 244/244 or current count unit-tested with only the pre-existing stale `qsa_pool_store_launch` row failing.
  **2026-12-19 merged round-9 combined result — single-token GDN recurrence, late-bank CSR scratch/fused Q5_K+u4 gate/up, state/memory/CPU audit, HC-down scale staging (2x A770, AOT Release `acm-g10`, oneDNN 2026.1, remote 28-core full-concurrency build, `bench_tg <gguf> 512 32 2 0-19:gpu.0,20-39:gpu.1`, env `PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0`):** merged direct **best 20.3 / mean 20.5 ms/token (49.2 t/s best; hash `d9dad41601e82183`)** and graph **best 20.0 / mean 20.4 ms/token (49.9 t/s best; same hash)**, vs round-8 direct 21.3-21.4 / graph 20.6-21.0. `PF_Q4_FUSE_GUQ=0 PF_Q4_FUSE_GUQ5=0` measured best 20.5 vs default fused best 20.3 in the merged tree, so the 40-launch fused route stays default-on (it was +0.1-0.2 ms slower in the isolated audit branch). Isolated round-9 gains: GDN single-token template depth512 off 21.4-21.5 -> on 20.2/20.3 direct (graph 20.0/20.2), depth1024 off 21.6-21.8 -> on 20.5/20.7 (graph 20.1/20.4), stream identical; HC-down scale staging (4 KiB SLM) neutral/slight; audit released 18.8 GiB pinned expert source, skipped 2.2 GiB down-int8 host store and 52 MiB staging ring, cut bench peak RSS by 3.89 GiB, fixed teardown leaks (~119 MiB/card device + 66 MiB host + 9.9 GiB bank planes), removed 79 heap allocations/token (0 on default decode), made `cached_env` 256-slot/lock-free, hoisted per-layer profile/env lookups, and fixed late-bank `PF_Q4_U4_STAGE` ids, Q5_1/Q8 down fallback `okd`, and stale graph guards; merged `PF_MEM_REPORT` dev0 12392 MB / dev1 12006 MB (+2/+3 MiB from the 5.3 MiB/device dedicated CSR scratch vs 22.2 MiB generic). Remote A770 tests: `test_dev_profile`, `test_kernel_units`, `test_kernel_units_native`, `test_kernel_units_attn2`, `test_moe_kernels`, `test_kernel_units_moe2` (`PF_SKIP_DPAS=1`), `test_q4_graph` (`max|diff|=0 mismatches=0 top1=8/8`) all OK; `check_arch_boundaries.py` now clean; `check_kernel_coverage.py` 243/243 unit-tested with only the pre-existing stale `qsa_pool_store_launch` row failing.
  **2026-12-19 merged round-8 combined result — GDN conv/window folded into QKV GEMV, decode graph phase-index/mirror fix, prequant HC-down, shared gate/up hidden under router selection, fast shared GEMVs (2x A770, AOT Release `acm-g10`, oneDNN 2026.1, remote full-concurrency build, `bench_tg <gguf> <512|1024> 32 1 0-19:gpu.0,20-39:gpu.1`, env `PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0`):** direct path with round-8 switches off (`PF_Q4_GDN_CONV_FUSE=0 PF_Q4_HC_PREQ=0 PF_Q4_SHROUTER=0 PF_Q4_SHFUSE_FAST=0 PF_Q4_DEC_GRAPH=0`) **22.5-22.6** -> default direct **21.3-21.4 ms/token** at depth 512 (hash `d9dad41601e82183` identical; -1.2 ms, -5.4%); depth 1024 direct **21.8 ms/token** (hash `0d2b24dad5e83d3f`; subagent isolated OFF 22.57 -> ON 22.00). With the fixed decode graph on (`PF_Q4_DEC_GRAPH=1`, default) depth 512 tg32 reps=2 measured **best 20.6 / mean 21.0 ms/token (48.6 t/s best)**, hash identical, vs direct 21.3/21.4; depth 1024 graph 22.0 vs direct 21.8 (within box drift). Graph now records 3 phases (dev0 embed+0..19, dev1 20..39, dev0 head); the previous constant-stream/49 ms phase-1 bug was the phase-local `attn_idx` reset (dev1 attention layers used dev0 KV/QSA pointers), fixed together with the recorded step_info device-mirror copy and skipped host PLE prologue projection. `test_q4_graph` max|diff|=0 mismatches=0 top1=8/8; remote A770 tests `test_dev_profile`, `test_kernel_units`, `test_kernel_units_native`, `test_kernel_units_attn2`, `test_moe_kernels`, `test_kernel_units_moe2` (`PF_SKIP_DPAS=1`) all OK. Launch count measured by UR trace before the round-8 GDN/shared-router fusions: **705 kernels/token** (HC 248, routed 200, shared 80, GDN 120, attention 50, head 1, PLE 4, embed 2); merged round-8 removes ~30 GDN conv launches and ~40 shared gate/up launches (~635 remaining).
  **2026-12-19 round-8 — decode command graph fixed and recosted (2x A770, AOT Release `acm-g10`, oneDNN 2026.1, `bench_tg <gguf> 512 32 2 0-19:gpu.0,20-39:gpu.1`, env `PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0`, alternating 4 processes):** the decode graph was producing a constant stream (`8307 8307 ...`, hash `1cd5647e18375b8b`) and a ~49 ms phase-1 span because recorded phase 1 (`il_begin=20`) restarted `attn_idx` at 0: dev1's five attention layers (global attention index 5..9) used dev0's attention-layer 0..4 KV/QSA pointers, corrupting the forward and making dev1 kernels touch dev0's KV across the link.  Fix seeds `attn_idx` from the non-recurrent layers before `il_begin`; two further graph-path costs were removed in the same change: `q4_dec_prologue` no longer runs the host PLE key/value projection when the captured device XACT path exists (prologue 1.2 -> 0.01 ms), and the `step_info` device mirror is recorded as an H2D copy node at the top of each phase graph (only that phase's device) so replay kernels read device USM like direct.  A/B: direct best **21.8-21.9** / mean **22.0-22.1 ms/token**, process CPU **25.8-26.2 ms/token**; graph best **21.1-21.2** / mean **21.5-21.6 ms/token**, process CPU **21.3-21.4 ms/token**; hash `d9dad41601e82183` identical in every rep/process (main-thread CPU 21.5-21.9 -> 21.1-21.9; graph build ~25-35 ms once per process, so tg8 single-process shows ~+4 ms/token while tg32 reps=2 rep1 is steady state).  Steady graph `PF_Q4_STEP_TIME=1`: prologue 0.01, enqueue+handoff 19.4, drain 1.5, epilogue 0.01 ms; device spans phase0 9.8, phase1 9.5, head ~1.4 ms.  Correctness: depth512 tg8 `d9405c7113a8ac6e` for graph with `PF_Q4_DINFO=0`, `PF_Q4_NOQSA=1`, and all round-7 fusions off, plus on the `0-16:gpu.0,17-39:gpu.1` map; depth1024 tg8 graph=direct `047504ee8d498d61`; depth2040 tg16 crossing the 2048 QSA boundary (graph falls back to direct at pos 2048) graph=direct `d89843db04e03c09`; new `test_q4_graph` max|diff|=0 over 8 teacher-forced steps after a depth-128 prefill.  **Launch count (UR trace, direct path, depth512/tg8): 705 kernel launches/token** — HC 248 (80 HC-down, 80 up+inject+mix, 80 combine+norm/combine, 4 norms + 4 head HC), routed experts 200 (40 each router logits, router softmax/top-k/CSR, gate/up, silu/quant, down+reduce+gate), shared expert 80 (2/layer), GDN 120 (4/layer x30), attention 50 (5/layer x10), LM head 1, PLE 4, embed/repeat 2 (30 GDN layers avg 17, 10 attention layers 18).  Largest safe remaining fusion: **routed u4 gate/up+silu+quant** (32 launches) is already implemented bit-identically as `moe_u4_gateup_siluq_launch` but disabled because `moe_u4_setup_all()` only backfills `a.gu` after the late qwen4exp bank build and leaves `A.csr_xq/asa/xs` null, failing `fuse_guq`; allocating CSR scratch there enables it (~0.16 ms launch upper bound + removes `A.gu` traffic; left for the kernel/engine owner).  Next: Q5_K 8-layer gate/up+quant (8 launches), GDN conv+recurrence (30), attention combine+wo (10) / qk_norm+attn (10); HC combine+norm+down (`PF_Q4_FUSE_HCD`) saves 80 launches bit-exactly but measured +0.1-0.2 ms slower, keep off; router logits+topk and shared gate+up/down are dependency-bound and not advised.
  **2026-12-18 merged round-6 combined result — HC/shared GEMV splits, dense mixer GEMV/GDN/attention fast paths, router CSR/rank, down hoist (2x A770, AOT Release `acm-g10`, oneDNN 2026.1, `bench_tg <gguf> <512|1024> 32 1 0-19:gpu.0,20-39:gpu.1`, env `PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0 PF_Q4_DEC_GRAPH=0`):** all new round-6 switches off reproduces the prior default at **27.2-27.3 ms/token** (depth 512, hash `d9dad41601e82183`) and **28.0 ms/token** (depth 1024, hash `0d2b24dad5e83d3f`); with the round-6 defaults on (W2/W4/DN GEMV splits, HCN fast, argmax unroll, mixer/gn GEMV fast, GDN conv WG4/shared-qk, attn combine fast, qk-norm split, depth-scaled decode nsp, down hoist, router rank+CSR-par) the same cells measure **23.2 ms/token (43.0 tok/s best; -4.0 ms, -14.7%)** at depth 512 and **23.7 ms/token (42.1 tok/s; -4.3 ms, -15.4%)** at depth 1024, with both stream hashes unchanged. Subtracting the ~2.8 ms `bench_tg` per-token host sync puts the forward step near ~20.4 ms (~49 tok/s). The GPU is an in-order 2-card A770 split; single-stream target ~13 ms (~77 tok/s) at 3.59GB/token and ~400GB/s practical bandwidth still leaves ~7 ms in dense/expert/router/launch overhead.
  **2026-12-19 round-7 shared/HC norm — profile-backed HC combine+norm width and fast grouped-int8 split kernels (2x A770, AOT Release `acm-g10`, oneDNN 2026.1, Qwen4-35B-A3B-UD-Q4_K_M, f16 KV, layer map `0-19:gpu.0,20-39:gpu.1`, `bench_tg <gguf> <512|1024> 32 3 0-19:gpu.0,20-39:gpu.1`, env `PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0 PF_Q4_DEC_GRAPH=0`, one process per cell, alternating old/new pairs):** old arm `PF_Q4_I8Q_FAST=0 PF_Q4_HCN_WG=256 PF_Q4_I8Q_DN_RB=16` (round-6 splits/HCN-fast, original width and non-fast grouped-int8 split kernel) vs new defaults `PF_Q4_I8Q_FAST=1 PF_Q4_HCN_WG=1024` (tiles 1).  At **depth 512 tg32**: old best **22.9, 22.9** / mean **23.1, 23.1** ms/token vs new best **22.4, 22.3** / mean **22.5, 22.5** (-0.5 to -0.6 ms, -2.5%); hash `d9dad41601e82183` identical in every rep and process.  At **depth 1024 tg32**: old best **23.1, 23.2, 23.3** / mean **23.3, 23.3, 23.5** vs new best **22.6, 23.1, 22.6** / mean **22.8, 23.4, 22.8** (best pair -0.5 to -0.6 ms; one new cell hit the box drift at 23.1/23.4); hash `0d2b24dad5e83d3f` identical throughout (all reps in-process STABLE).  Single-cell attribution at depth 512 tg32: round-6 default **23.2**; `PF_Q4_HCN_WG=512` **23.3** (no win), `PF_Q4_HCN_WG=1024` **22.9** (-0.3); fast with WG256 **23.1**, fast+WG1024 **22.7** (-0.5 total).  Splits still pay: with fast on and HC WG1024, disabling the K=512 DN split (`PF_Q4_I8Q_DN=0`) measured **23.8** vs **22.9** (~0.9 ms), disabling the K=8192 W4 HC-down split (`PF_Q4_I8Q_W4=0`) **24.8** vs **22.9** (~1.9 ms), disabling W2 (`PF_Q4_I8Q_W2=0`) **23.0** vs **22.9** (neutral-to-0.1), and disabling all three **23.7** vs **22.9**.  The new kernels are bit-exact by construction: `test_kernel_units` shows `q4_hc_norm_fixed` vs generic `max|diff|=0` at WG256/512/1024 (`wg1024_vs_256` xn `1.192e-7`, residual 0), `q4_hc_combine_down` res/xn/lo `0`; `test_kernel_units_native` shows old vs fast/split `bad=0 max|diff|=0` for W2/W4/DN tails, post-silu, up-silu, tiles and RB32; `test_dev_profile` passes all profile pins; `check_kernel_coverage.py` reports **239/239 unit-tested** with only the pre-existing stale `qsa_pool_store_launch` row.  **Explored and rejected/neutral (A770 depth 512 tg32):** row tiles per work-group for the split kernels (`PF_Q4_I8Q_{W2,W4,DN}_TILES=2/4/8`) measured **22.8-23.1** vs **22.7** (neutral-to-slower: sharing the activation quantizer is offset by halving warp occupancy); DN rows-per-WG 32 (`PF_Q4_I8Q_DN_RB=32`, halves the redundant swiglu quantizer but same warp count) **22.7** vs **22.7** (neutral; default stays 16); generic fast RB32 in place of W2 **23.0** vs **22.9** (keep W2); no extra PLE/head win found in this scope — PLE XACT is already on and the raw Q8_0 LM head was measured in round 6 at the streaming floor (rb16 1328.8 us = 406.6 GB/s; `PF_Q4_HEAD_W4` stays excluded as lossy).  Profile fields shipped: `shape.hc_combine_wg` (A770/Arc 140V 1024, Iris Xe 512), `shape.i8q_{w2,w4,dn}_tiles` (all 1), `decode.i8q_fast` (all 1); `PF_Q4_I8Q_DN_RB` is profile-backed via existing `shape.i8q_dn_rb` (16).  `PF_TEST_ENV_RELOAD=1` is a test-only bypass of the profile env cache so the off/on kernel tests in one process measure both arms; production/bench leaves it unset.
  **2026-12-19 decode router fast schedule + routed down/reduce/shared-gate tail fusion (round 7; 2x A770, AOT Release `acm-g10`, oneDNN 2026.1, standard env
`PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0 PF_Q4_DEC_GRAPH=0`, layer map
`0-19:gpu.0,20-39:gpu.1`, one process per cell, alternating arms, command
`dev/bench_tg <gguf> <depth> <tg> 1 0-19:gpu.0,20-39:gpu.1`):** A/B env:
baseline `PF_MOE_DOWN_TAIL=0 PF_MOE_RT_FAST2=0`; all-on is the new profile
default (`moe.rt_fast2 = 1`, `moe.down_tail = 1`, all cards; both env
overridable).  Unit-test gates: `test_moe_kernels` FAST2 old/new/pos bit-exact;
`test_kernel_units_moe2` `down_tail_fused` Q5_K (pos + scan fallback), Q6_K,
Q5_1, Q5_1 panel and Q8_0 all `bitdiff=0/128`; `test_dev_profile`,
`test_model_profile`, `test_arch_ops` all OK; `check_kernel_coverage.py` clean
except the pre-existing stale `qsa_pool_store_launch` row.
* **`PF_MOE_RT_FAST2=1` (default, bit-exact).**  The decode-specialised fused
  router softmax/top-k/CSR kernel keeps the exact rank scan, sequential
  normaliser sum and weight clamp, but drops the redundant SLM/global
  round-trips: `hist`/`cur` initialisation rides the max scan; the rank scan
  writes the selected id, probability and `hist[e]` directly (no `ids` readback
  and no `sel` scatter); each `tid < top_k` computes the sequential weight sum
  itself (no tid0 broadcast barrier); the parallel CSR prefix consumes `hist`
  directly and also writes `pos[rank] = active-index` for the FFN tail; the
  normalised-logits writeback is omitted (no decode consumer reads it, and
  `PF_MOE_RT_CHK`/`PF_MOE_RT_OLD` force the old kernel when checking).  Device
  time with `PF_MOE_RT_TIME=1 PF_QUEUE_PROF=1` (steady `n=1 ne=256` lines):
  logits ~0.0330-0.0336 ms/layer unchanged, fused kernel **0.0367-0.0374 ->
  0.0335-0.0339 ms/layer** (-3.2 us/layer, ~0.13 ms/token), ids/weights/CSR/
  quant bit-identical (`test_moe_kernels` A/B, `pos=1`).  Requires rank scan
  (`PF_MOE_RT_RANK=1`) + parallel CSR (`PF_MOE_RT_CSRPAR=1`) + `n_expert<=WG`;
  otherwise the old kernel runs.
* **`PF_MOE_DOWN_TAIL=1` (default, bit-exact).**  Decode routed down and the
  weighted reduce + shared-gate tail are one launch: the down computes all
  `top_k` pair contributions for a 4-column output tile in exact rank order
  j=0..top_k-1 (8 warps = pairs, 4 x 8-lane slices = columns; 512 work-groups
  for N=2048, the same full-occupancy grid as decode case 61), reduces the pair
  results through 32 floats of SLM and writes `block_out[col] = sum_j wts[j] *
  down(j,col) + sigmoid_f(sgate_pre[0]) * shared[col]` directly; Q5_K/Q6_K use
  the hoisted decode weight loop, and Q5_1 raw/panel and Q8_0 use one
  work-group per column (8 warps = pairs) with the same per-lane FMA chain.
  `A.acc[top_k][n_embd]` traffic and the tail launch disappear.  The rank->
  expert slot comes from the router CSR `pos` (3 loads) when the fused router
  ran, else the CSR scan fallback; a `slot_map < 0` pair contributes zero.
  Out-of-scope shapes (two-pass/prefill/batched, `top_k > 8`, `cmiss`,
  `PF_Q4_FFCMP`, deferred shared-down, non-case-61/forced overrides) return to
  the unfused down + tail.  Depth 512 tg64: OFF **23.1, 23.1** vs ON **22.9,
  22.9 ms/token** (`hash 7ee32338937884da` unchanged); depth 512 tg32
  alternating pair OFF **23.2** vs ON **23.0** (`hash d9dad41601e82183`
  unchanged); per-feature at depth 512 tg64: OFF 23.1,
  `PF_MOE_DOWN_TAIL=1`/FAST2=0 **23.0**, FAST2=1/`PF_MOE_DOWN_TAIL=0` **23.0**,
  both **22.9**.  Depth 1024 tg32: OFF **23.8, 23.9** vs ON **23.3, 23.5
  ms/token** (`hash 0d2b24dad5e83d3f` unchanged; -0.4 to -0.6 ms).
* **Explored and rejected in round 7:** replacing the rank scan with an exact
  per-warp top-k (8 warp shuffle rounds per 32-expert warp + a warp-0 merge of
  8*top_k candidates) measured fused router **0.0394-0.0400 ms/layer** against
  0.0335-0.0339 for the trimmed rank scan (0.0367-0.0374 old), i.e. slower on
  A770: the `permute_group_by_xor` reducer chain costs more than the batched
  SLM-broadcast rank scan; reverted.  Packing the router-logits sub-groups into
  4/8 per work-group (`PF_MOE_RT_LWG`) left logits device time at ~0.0330
  ms/layer (no gain; reverted).  Non-bit-identical down cases 60/62/63 were not
  shipped.
* **u4 gate/up at 1M is capacity-gated, not a policy switch.**  Repacking Q4_K gate/up into the
  fused u4 store grows it from 0.5625 to 0.625 B/weight (~11%): on 2x16GB with the fixed 1M i4
  KV pool, dense int8 store, staged QSA pools and the full-residency hot bank it asked +640/+384
  MiB on gpu0/gpu1 against 403/382 MiB of headroom (128 MiB reserve).  The 2026-12-17 scratch
  reclaims (~272 MiB/card total) made the **1M deployment pack u4 on both cards (20+12 layers,
  6400+3840 MiB) and keep the 40/40 full-residency 256-slot bank**:
  * `prefill_attn_splits=2`, shared `partials`/`partials_dec`, staged QSA prefill reusing the
    per-layer device pool instead of a separate 64 MiB `pool_stage`: ~128 MiB/card.
  * mixer scratch overlap: `qbuf` reuses `qkv` (and `b.xn`), `conv_out`/`partials` reuse each
    other (and `b.gate`), `attn_out`/`attn_merged` share `attn_pre` (gated_norm is in-place-safe),
    `kbuf`/`vbuf` live in the GDN-only `z` allocation, plus dropping the unused `x`/`xnorm`,
    `gather`, and sharing `moe g2 == gu`; `kQsaSelRows=8`: another ~144 MiB/card.
  The 1M boot now reports `full-residency bank: 40/40`, `u4 gate/up bank: 20 + 12 layers`, and
  driver free 4/25 MiB/card with `PF_Q4_BANK_RESERVE_MB=0` (set in the deployment router config).
  Measured cold API prefill at 1M: 663 tokens **489.9 tok/s** (640-token chunk 542.5) vs raw
  362.5 tok/s before u4.  A 2463-token prompt reports **667.2 tok/s overall**; the `[prefill]`
  lines are cumulative averages, not per-chunk rates: the first two 1024-token dense-equivalent
  chunks report 697.8/779.6 cumulative (second chunk ~883 tok/s), the final 384-token full-row
  chunk covering positions 2048..2431 is the first sparse-QSA regime (QSA selector active past
  `idx_top_k=2048`) and realizes ~451 tok/s, and the 31-token mode-1 tail ~146 tok/s (sparse
  tail total ~390 tok/s).  The 512-token greedy stream is byte-identical to the pre-overlap
  baseline.  The Arc 140V
  profile still sets `caps.u4_bank=0` (full-resident u4 measured slower and hangs under graph
  replay); the 104 GiB model cannot fit it on 2x16GB.
* **GPU overlap is a no-go for this model; the time is a serial two-card chain.**  Per-card spans
  run one after the other, and the total is invariant under map rebalancing at a fixed bank, as a
  serial sum must be.  Expert-parallel is a no-go; pipelining cannot overlap one dependency
  chain; tensor-parallel is the only path (K-split GEMV + head-offset mixer + HC channel split +
  reduction per sub-layer).  Full analysis in
  [design 18 §7.4](design/18-qwen4exp.md#74-decode-gpu-overlap-measured-blocker-2026-12-10).
* **Prefill is expert-bound.**  The routed-expert GEMM reads the expert set on every chunk; the
  measured single-stream prefill is 915 tok/s at 2k and 527-626 tok/s at 64k-128k, with the u4
  gate/up bank packed in every measured cell.  With the 2026-12-21 QSA direct-selection
  attention the 16k `bench_long` chunk is ~1254 ms clean, of which attention is ~274 ms, mixer
  (GDN + attention projections) ~700 ms, routed experts ~440-490 ms (`q4seg` barrier-inflated
  524 ms) and QSA selector/update ~6 ms; at 1M only the raw bank fits, so closing the remaining
  prefill gap needs a faster raw/u4 expert GEMM rather than a wider KV pool.

### 5.3 Long context: exact per-token KV, QSA device paths, 1M residency

The pooled main K/V experiment (`policy.qsa_pool`) was removed: the profile and this deployment
keep **exact per-token KV** for every attention layer.  The sparse attention still selects
`idx_top_k = 2048` pools of `idx_kpool = 4` indexer keys per query; the selected pools' full
per-token K/V cells are attended.

QSA has three device-side pieces used from ~2k depth upward: the parallel indexer update/top-k
selector (prefill selector `qsa_pf_sel_ensure`, decode selector `qsa_idx_slot_ensure` above
`policy.qsa_sel_dev_depth = 16384`), the compact-pool gather, and the attention itself.  All
three now accept **f16, i8 and i4** KV (the gather carries the per-32 fp16 scale plane for
i8/i4); before this change i4 spilled to the host path at long contexts.  The prefill wave
uses 8 rows and an occupancy-matched split count (`dec_splits / wave`, rounded to 8), which
removed the 3x sparse-prefill penalty of reusing the decode grid.  At 1M the device scratch
(~64 MiB staged selector pool + compact caches) and slot-0 selector pools (5 attention layers
per card x 64 MiB at 1M) are preallocated before the expert bank so the bank is sized against
the real footprint.

**1M context fits fully resident on 2x16 GB:** with `--ctx 1048576` the profile selects i4 KV
(5120 MiB total), the bank holds all 256 experts on all 40 layers in the raw store, and the
device keeps ~490 MiB free on gpu.0 (`PF_HEAD_U4=0`) and ~130 MiB on gpu.1 after the QSA
preallocation.  `--max-slots 1` is required for 1M (extra slots would need extra per-layer
selector pools at that depth).

### 5.3.1 QSA direct-selection sparse prefill (2026-12-21)

The sparse prefill wave used to copy each 8-row wave's selected paged-KV rows
into the compact pool (`qsa_gather_rows_launch`) before classic attention and
combine.  `qsa_attn_direct_launch` reads the same rows directly through
`dsel`/`src_table` inside the attention warp with the classic arithmetic and
split order (bit-identical partials; unit test `max|diff|=0` vs gather +
`attn_launch`, f16 and i8; i4 keeps the gather path; `PF_QSA_DIRECT=0` restores
the old path).  Model-free probe `dev/qsa_attn_probe` at the 16k shape (T=8,
nsp=32, 2051 keys, 128 waves = one 1024-token attention layer) measured:

| per attention layer (ms) | gather | classic attn | combine | old total | direct | new total |
|---|---:|---:|---:|---:|---:|---:|
| f16 | 33.1 | 29.4 | 4.7 | 67.2 | 22.7 | **27.4** |
| i8 | 18.2 | 33.9 | 4.7 | 56.8 | 30.5 | **35.1** |

Engine `dev/bench_long <gguf> <depth> 32 1 0-19:gpu.0,20-39:gpu.1`, built AOT
`acm-g10` with oneDNN 2026.1 (2x A770, 35B Q4_K_M, `PF_PREFIX_CACHE=0
PF_MOE_DOWN_I8=0`, depth = prompt tokens, tg32 = 32 greedy tokens, one process
per cell; KV auto f16 <=64k, i8 >64k; baseline numbers from the pre-change
binary/bench_long):

| depth | baseline prefill | direct prefill | gain | direct decode | stream hash |
|---:|---:|---:|---:|---:|---|
| 512 | 564-570 tok/s | 564.3 tok/s | ~0 (dense path) | 18.2 ms/tok | `d9dad41601e82183` (=baseline) |
| 4 096 | 732 tok/s | **835.3 tok/s** | +14.1% | 23.2 ms/tok | `f51a32ada66089e0` (=baseline) |
| 16 384 | 656.6-657.5 tok/s | **816.9 tok/s** | +24.3% | 23.7 ms/tok | `c75a31cc051bd711` (=baseline) |
| 65 536 | 643.0 tok/s | **735.3 tok/s** | +14.4% | 23.4 ms/tok | `4675731e8260d98c` (A/B both) |
| 131 072 | 518.5 tok/s | **575.2 tok/s** | +10.9% | 27.1 ms/tok | `aba17f1f25f76374` |

The 64k cell was a same-session A/B: direct off 101.921 s (643.0 tok/s) vs on
89.132 s (735.3 tok/s), hash identical `4675731e8260d98c`; 16k off 24.95 s
(656.6) vs on 20.057 s (816.9), hash identical `c75a31cc051bd711`.  128k is i8
KV and stages the per-device selector pool.  Decode is untouched; the box
varies +/-1-3 ms/tok between cells (512/4k/64k decode varied with load even
direct off).  After this change the barrier-inflated 16k `q4seg` still puts
mixer ~783 ms of 1493 ms (attention path ~274 ms of that; GDN + projections
the rest) and routed experts ~524 ms (gu 317, down 164, shared 24) of a clean
~1254 ms chunk, so the routed-expert prefill GEMM is the remaining largest
prefill component (QSA selector/update ~6 ms/chunk).  Rejected in the probe:
oneDNN XMX per row (M=8, 489 ms/layer i8), HPG-shared SLM staging (2x slower
from scalar staging + barriers), 2/4 heads per warp (register spill),
packed multi-warp work-groups, nsp 24/40/48, key unroll 2/4, lane-0 exp
broadcast (25.5 vs 22.6 ms).  Mandatory tests: `test_decode_vs_prefill` 8/8 on
0.8B, `test_sched`/`test_forward`/`test_gpu_stages`/`test_gpu_vs_ref` OK,
`test_kernel_units_moe_qsa` OK (direct f16/i8 max|diff|=0); the stale
`qsa_pool_store_launch` test/map row left from the pooled-KV removal was
deleted, so `check_kernel_coverage.py` is 260/260 and
`check_arch_boundaries.py` OK.

### 5.4 Residency and memory knobs

With `policy.auto_capacity = true` and no `--moe-vram-mb`, the expert bank is filled to each
card's free memory: on a 1M-context deployment the u4 gate/up bank is declined because its
fused store adds ~1.0 GiB over the raw Q4_K/IQ4_XS gate/up and does not fit beside the KV/QSA
footprint; the raw bank still holds 40/40 x 256/256 experts.  At the <=128k contexts measured
above the u4 bank fits and is packed (log: 20 layers on gpu.0, 12 on gpu.1).  `--moe-vram-mb`
remains an upper ceiling on the bank, and `PF_Q4_BANK_RESERVE_MB` sets the margin left for the
driver/primitives (default 128 MiB).  `partials_dec` is sized by `max(state_slots, 8)` and the
dense prefill split count by the dense-equivalent depth (n_splits capped at 4); together these
reclaimed ~280 MiB/card at `--max-slots 1`.

### 5.5 MTP / NextN speculative decode

The 35B bundles the NextN draft block; `--mtp N` remains opt-in on the model-owned direct path.
The draft readout uses the shared oneDNN int8 LM head (the separate draft-head u4 copy is not
built for model-owned MTP), and generic MTP/verify buffers are not allocated for the
model-owned path.  The ~1 GiB draft weights/KV ring do not fit beside the 1M full-resident
bank, so the 1M deployment runs without `--mtp`; with a smaller `--ctx` the MTP path is
available and needs its own re-measurement against this shared-store decode.

#### 5.5.1 Verify head + cycle orchestration (round 13, 2026-12-20)

2x A770, AOT Release `acm-g10`, oneDNN 2026.1, `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`
+ `mtp-Qwen4-35B-A3B-Q8_0.gguf` sidecar, layer map `0-16:gpu.0,17-39:gpu.1`, harness
`dev/bench_mtp2 <gguf> <map> <tokens> <k> 1 1`, env
`PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0 PF_Q4_MTP_DRAFT=1
PF_Q4_MTP_DRAFT_FILE=<sidecar> PF_Q4_NOQSA=1 PF_Q4_MTP_TIME=1 PF_Q4_MTP_VTIME=1`.
The verify head used to run the trunk HC head + the shared 248320x2048 int8 LM head per row
(one full 508 MB head read per verify row, ~7.7-8.0 ms for n=5) and argmaxed each row with a
separate kernel launch + 4-byte D2H wait.  It now:

- batches the trunk HC head across the n rows (one `q4_hc_norm`/silu/up/mix; the down GEMV
  keeps the per-row raw path so each row's `hout` stays bit-identical);
- reads the LM head once for all n rows through `i8_grp_gemv_rows_multi_launch` (the per-row
  arithmetic is the M=1 grouped GEMV's, so logits are bit-identical to the old per-row read;
  `PF_Q4_MTP_HEAD_BATCH=0` restores the old loop);
- when the decode head split is ready (`policy.head_split`, `PF_Q4_HEAD_SPLIT`), runs device 0's
  lower `half` rows of its full int8 store and device 1's upper half store in parallel, each
  writing device-local logits and a per-row partial argmax, and merges on the host with the
  lowest-index tie rule (`PF_Q4_MTP_HEAD_SPLIT=0` keeps it single-card; the `rows_multi` kernel
  now honours `i8_grp_seg::wsc_stride` for device 0's row slice);
- argmaxes all n rows with one `mtp_argmax_launch` call and one D2H copy
  (`PF_Q4_MTP_ARGMAX_BATCH=0` restores per-call launches); `q4_mtp_verify_argmax` returns the
  cached token, so the accept loop and bonus lookup have no device work or syncs.

Head A/B at n=5 (same session, `bench_mtp2 ... 32 4 1 1`, `VTIME`): old per-row head
**7.67-8.02 ms**, single-card batched **2.35-2.42 ms**, split **1.44-1.50 ms**.  `VHEAD`
(`PF_Q4_MTP_VTIME=2` per-phase waits) at n=5 split: `hc=0.17 gemm=0.84 argmax=0.27 ms` plus
~0.24 ms for the 40 KB host staging copy + two 5-row activation quantizers.  For n=2 (k=1)
old 2.83-2.85 -> split 1.20-1.31 ms; n=7 (k=6) split ~1.66 ms.  `save` (conv-window snapshot +
PLE history + step_info) went 0.35 -> 0.16 ms after merging the two conv copies per layer into
one contiguous 2-row copy; rollback merges the conv window to one copy for j>=2 and at most two
for j<=1, and drops its trailing `sync_all` (the copies are enqueued ahead of the next cycle's
kernels on each in-order queue; the next cycle's residual-row copy on device 0 is the only host
wait).  Post-verify cycle overhead outside the verify call (`PF_Q4_MTP_TIME=2`, synced attribution,
k=4 ntok=32: `draft=12.35 verify=72.36 roll=0.19 resid=0.29 cyc=85.19 ms/cycle`): rollback
0.19 ms/cycle average (0.51 ms on the 3/8 cycles that rolled, device copies included) +
residual-row copy 0.29 ms; argmax loop 0 ms.  The unsynced `PF_Q4_MTP_TIME=1` roll line
(0.13-0.29 ms) is host submission only; the copies are queue-ordered ahead of the next cycle.

End-to-end 128 tokens, quiet cells, one process per cell (plain 19.27 ms/token, hash
`a4b41224c0c044bd`): new default (split head + batched argmax) **k=1 45.31 ms/token**
(mean accepted drafts 0.79, cycle 68.4 ms), **k=2 39.07** (1.37, 75.1 ms), **k=4 38.34**
(1.76, 86.6 ms), **k=6 38.87** (2.17, 98.8 ms); steady `cycle/(acc+1)` = 38.2 / 31.7 / 31.4 /
31.2 ms/token.  Most of the end-to-end cell is prompt prefill + draft prefix commit/init
(~0.9 s at 128 tokens, sibling-owned) and the verify forward (~70 ms/cycle at n=5, sibling-owned);
the head+orchestration now contributes ~1.9 ms/cycle.  Stream hashes are identical old-head vs
new-head at every k: ntok32 **`0a8c25cfff9adc97`** for k=1,2,4,6 (plain `1320547c9f3ede09`),
ntok128 k=1 `2b9dc975f2675396`, k=2 `028ec57f33cc6c52`, k=4 `faabbaa67164316f`, k=6
`2e5b72e93f2e648e` (different k gives a different verify batch shape and so different near-tie
branches).  `PF_Q4_MTP_SELFTEST=1` is byte-identical to the pre-change baseline at every k:
first divergence from the plain reference is token idx 19 at margin 0.27-0.44 (<2 near tie),
ok=25 bad=6 near-tie<2: 3-4, max|margin| 7.3-8.5 (branch-continuation tokens after the near
tie); `PF_Q4_MTP_STATECMP=1` prints the same component diffs as the baseline.

Rejected/deferred: `nat_gemm` fmt=3 for the small-M head (rows_multi is already bit-identical
and 0.84 ms per half, so re-tuning the GEMM buys little and loses bit-exactness); changing
`mtp_argmax_launch`'s M>1 work-group width (bit-exact but would retune the 27B/DFlash paths for
~0.1 ms here); shrinking the 288 KB PLE-history host snapshot (measurement showed `save` is
dominated by launch submission, not the copy); a one-copy full conv_state snapshot (would need
a new index layout for <0.05 ms).  Tests: `test_kernel_units_native` all OK including
`i8_grp_gemv_rows_multi wsc_stride` (`max|diff|=9.537e-07`); `check_kernel_coverage.py`
248/248 declared kernels covered (only the pre-existing stale `qsa_pool_store_launch` row);
`check_arch_boundaries.py` OK.  Switches: `PF_Q4_MTP_HEAD_BATCH`, `PF_Q4_MTP_HEAD_SPLIT`,
`PF_Q4_MTP_ARGMAX_BATCH` (all default on), `PF_Q4_MTP_VTIME=2` for the head breakdown; no new
device-profile fields (the batched kernels use the existing geometry and card profile).
### 5.6 Qwen4-35B-A3B on the Arc 140V (Lunar Lake handheld)

The same 35B `qwen4exp` file on a 31.8 GiB-RAM Lunar Lake iGPU (64 Xe2 EUs, ~28 GiB shared
GTT, SATA SSD).  It runs and answers coherently at prefill **~110-200 tok/s** (warm ~198) and decode
**~65 ms/token (15.4 tok/s) warm** with a memory layout that fits the single shared pool:

- **Engram/PLE table on SSD** (`--engram-ram-mb 0`): the host gather reads the mmap, and
  `PF_Q4_PLE_DONTNEED` (default on for a disk-tier engram) `MADV_DONTNEED`s each gathered row's
  page so the large PLE table does not evict the weights on a shared-memory iGPU.
- **Streamed expert fill, no doubling**: `PF_Q4_STREAM_SRC` drops each GGUF-mmap source page
  after it is staged into the pinned ring, and `PF_Q4_FREE_FILLED` drops the full-residency
  layers' expert pages once the bank holds them; together the fill never holds source+device at
  once, so the 18.8 GiB expert set fits without swap.  `PF_Q4_PIN_SRC=0` (an 18.8 GiB pinned
  host mirror would double) and `PF_Q4_KEEPCACHE=0`.
- **Bank clamp bypass**: the iGPU's Level-Zero free-memory query is unreliable.  The Arc 140V
  device profile now records `caps.trust_free_mem=0`, so the bank uses the real device limit by
  default (prefill +44%; `mv=12000`); `PF_Q4_BANK_CLAMP=0` is the explicit equivalent, `=1`
  restores the clamp for an A/B.
- **Two Xe2 kernel faults worked around in the profile**: the device-PLE apply faults, so
  `arc_140v` declares `caps.ple_device=0` (host PLE by default; `PF_Q4_PLE_DEV=1` forces the
  device path for an A/B); the persistent GEMV descriptor ring races on multi-step decode
  (3rd token), so `caps.desc_ring=0` selects blocking copies by default (`PF_Q4_GEMVSEG=1`
  forces the ring).  The A770-only SB128 16-byte superblock load faulted on Xe2; fixed with
  aligned 4x32-bit loads (no decode gain).

**Decode is at the structural ceiling of the current kernel set.**  The silicon streams
**107.5 GB/s**, but decode reads 3.6 GB/token at only ~**55 GB/s** (warm), and the step is flat ~65-78 ms
across every lever measured: bank 6k-40k, SB128 on/off, GEMV rows/wg 4/8/16, f32 split,
oneDNN/native.
The gap is many small per-token decode GEMV/elementwise GEMV launches at low occupancy on 64 EUs;
reaching ~40 ms needs a kernel-architecture rewrite (fuse the small decode kernels into fewer,
wider, high-occupancy Xe2 dispatches), not a flag.  A 22.6 GiB sibling (qwen35moe) does not fit
this GTT either (`OUT_OF_DEVICE_MEMORY`), so the 35.2 GiB qwen4exp file is inherently partial-
resident here.

**Full residency beats `mv=12000`; the grouped-u4 expert bank is a dead end at 64 EU.**
`MVMB=26000 PF_Q4_BANK_CLAMP=0` holds all 40 layers / 256 experts (18.8 GiB) and beat the earlier
`mv=12000` partial-residency cell (198 tok/s / 65 ms): warm prefill **224 tok/s at a 512-token
chunk**, **244 at 2048**, decode **53.6 ms (18.6 tok/s)** — the numbers to quote for this box.

The full-resident u4 bank (`PF_Q4_U4BANK=1 MVMB=0`) **fits** (u4 gate/up 10.24 GiB + raw down
9.9 GiB + dense; 40/40 layers resident) but is **not a win**: (1) its decode **hangs on the
SYCL-graph replay** (queue reset on the 2nd step; `PF_NOGRAPH=1` alone makes it stable — the graph
freezes a captured u4 pointer/state), and (2) once stable it is **slower than raw** — warm prefill
**190.8** tok/s, decode **72 ms**, against raw 224 / 54. The 5x grouped-u4 GEMM is a 512-EU A770
measurement; at 64 EUs the native grouped-dp4a occupancy path wins, so u4 (full **or** staged
`u4_slots`, which hits the same graph-replay hang) is a dead end on the 140V and is off by
default there (`arc_140v` `caps.u4_bank=0`, env `PF_Q4_U4BANK=1` for an A/B).  The kernels
themselves are exact (unit tests + probes at the real K=2048/N=512/multi-pair/slot=-1 geometry);
it is the graph interaction and the low-EU throughput that kill it.

**XMX is the prefill lever: int8 DPAS expert gate/up (`moe.dpas_expert=1` on Arc 140V).** Xe2's matrix engine
(128 int8 ops/cycle/EU, 8x16x32 DPAS per sub-group) beats the vector dp4a path by ~10x at the
matrix level. `src/backend/gpu/kernels/moe_dpas.cpp` runs the routed gate/up from the fused u4
bank: nibbles are expanded to s8 in registers, one 8x16x32 DPAS per 32-value group (K=32 = one Q4
scale group), and the per-group dequant is applied in registers
(`out += asa * (step * dot + off * xs)`; `off = -dmin*m` is stored signed, so the term is added).
The path is enabled by default there (the DPAS launch is also gated on `has_dpas_for_queue()`
and `PF_Q4_DPAS=0/1` overrides either direction).  Two gate/up layouts are covered:
- **Raw Q4_K bank (`moe_dpas_gate_up_q4_layer_launch`, the default)**: reads the 144-byte Q4_K
  superblock directly, processes the low/high nibble groups of each 32-byte qs chunk from one
  load, and runs one int8 DPAS K=32 per group, so the raw bank keeps its fastest decode path
  without a fused-u4 repack.  Model-free microbenchmark (`test_kernel_units_moe2`, Arc 140V,
  `PF_BENCH_Q4=1`, K=2048, N=512, E=256, np=4096): **5.05 ms/layer** (uniform 16 pairs/expert)
  and **5.96 ms/layer** (`PF_BENCH_SKEW=1`, 24/8 pairs per expert) against the raw grouped kernel's
  **27.31 / 26.89 ms/layer**; correct to 1.5e-3 absolute vs the scalar Q4_K reference (`test_dpas_gate_up_q4`).
  It covers the 24 Q4_K layers; the 8 IQ4_XS layers (0-7) use the raw-bank codebook variant
  below and the 8 Q5_K layers (32-39) stay on the tiled path.
- **Raw IQ4_XS bank (`moe_dpas_gate_up_iq4xs_layer_launch`)**: reads the 136-byte IQ4_XS blocks
  directly, expands the signed codebook through the 16-entry LUT in registers into int8 DPAS
  tiles (one K=32 DPAS per 32-value group), and applies `d*(ls-32)` and `asa` in the epilogue.
  Same model-free bench (`PF_BENCH_IQ4=1`, K=2048, N=512, E=256, np=4096): **13.47 ms/layer**
  uniform (24/8 skew 18.61) vs the raw grouped kernel's **31.71 / 33.77 ms/layer**; unit test
  `test_dpas_gate_up_iq4xs` (max|diff| 1.56e-2, max|exp| 103208).  Together with the raw Q4_K
  path the gate/up kernel microbench totals ~343 ms for 32 DPAS layers + 8 tiled Q5_K layers
  (`14.2 ms/layer`), versus ~1023 ms for the old raw grouped gate/up, while keeping the raw
  decode bank.  Q5_K raw DPAS remains opt-in (`PF_Q4_DPAS_GUQ5=1`) and measured no gain over
  the tiled kernel.
  **Warm end-to-end cell on Arc 140V (clean boot, default arc_140v raw bank, full residency
  40/40, `--ctx 1024 --max-slots 1 --moe-vram-mb 26000 --engram-ram-mb 0`, `PF_Q4_PIN_SRC=0
  PF_Q4_KEEPCACHE=0 PF_Q4_STREAM_SRC=1 PF_Q4_FREE_FILLED=1 PF_Q4_PLE_DONTNEED=1
  PF_PREFIX_CACHE=0 PF_Q4_TIME=1 PF_GEN_REPEAT=2`, 511-token repeated-sentence prompt, repeat 1 in the same process): `[prefill]
  511/511 ... 388.8 tok/s` (480+31 chunks), 16 greedy decode tokens ~52 ms/token, repeat wall
  2.152 s; the cold repeat 0 took 140.7 s (JIT + full-bank upload) and is not a throughput
  number.**  The earlier raw grouped cell on the same profile cited 224 tok/s at 512 tokens /
  53.6 ms/token; the raw default now gains ~1.7x prefill while retaining the same fastest
  decode, without the u4 bank's ~1 GiB overhead and graph-replay cost.  (The repeated-sentence prompt's
  routing is not natural-text routing; the gate/up microbench above is the shape-matched A/B.)
- **Fused u4 bank (`moe_dpas_gate_up_layer_launch`/`_cb4_`, `PF_Q4_U4BANK=1`)**: the original
  tile-table flow below, needed for the measured **329-339 tok/s** prefill cell but keeping
  the slower u4 decode (~72 ms, `PF_NOGRAPH=1`).  With the raw Q4_K DPAS path present, choosing
  `PF_Q4_U4BANK=1` is a prefill-vs-decode trade rather than the only way to enable gate/up DPAS.
One kernel launch per layer over a host-built tile table (padded `gu` buffer, fused silu-scatter
into `A.h` pair-id rows; CSR activation gather and the f16 asa->f32 conversion run inside the
launcher). Measured (512-token chunk, warm, clean boot; greedy tokens identical to the vector
baseline): **prefill 329-339 tok/s** (raw full-resident 224, u4-vector 196; **+51% over raw**),
decode unchanged (~72 ms, the u4 bank still needs `PF_NOGRAPH`). Implementation facts: the
`gather<uint32_t,8>` (32 B = 2 groups/row; `NElts=16` is rejected by vISA) was worth 187->267
tok/s by halving the 64 B cache-line waste; the padded-row ratio is ~1.17-1.22; DPAS covers the 24
Q4_K layers, while the 8 cb4/IQ4_XS layers (0-7) and the 8 Q5_K layers (32-39) still take the
vector grouped path; the engine's `moe_act` `gu`/`csr_*` buffers are NOT allocated on the full-u4
path, so the launcher owns its CSR/padded-`gu` buffers.  Kernel unit test: `test_dpas_gate_up` in
`test_kernel_units_moe2` (max|diff| 7.6e-6 vs the scalar reference).  The fused-u4 Q4_K path
uses **mixed u4 x s8 DPAS** (`dpas_argument_type::u4` for the raw nibble words, `s8` activations;
verified exact, 0/100 probe) so the nibble expansion is gone; the raw-bank Q4_K path uses
int8 x int8 DPAS and unit test `test_dpas_gate_up_q4` (max|diff| 1.5e-3, max|exp| 6409).
Tokens stay identical to the vector baseline.  Per-layer gate/up times with `PF_Q4_GU_TIME=1` (warm, 512-token chunk, each wait
serialized): **u4 DPAS 4.8 ms/layer** (24 layers, 116 ms), cb4 grouped 21.5 ms/layer (8 layers,
172 ms), Q5_K tiled 14.2 ms/layer (8 layers, 114 ms) = 402 ms of gate/up; the other ~1.1 s of
the 1.53 s prefill is down-expert/attention/QSA/mixer/dense.  A cb4 DPAS variant
(`PF_Q4_DPAS_CB4=1`: codebook expansion to s8 + s8 DPAS, unit-tested `test_dpas_gate_up_cb4`)
measured 25 ms/layer (the per-layer expansion traffic outweighs the faster GEMM), so it is opt-in
and off by default; a large per-work-item expansion chunk regressed to 140 ms/layer (the codebook
LUT array was not unrolled into registers; capped at 16 bytes/worker), and an in-kernel bit-sliced
boolean LUT probe was both wrong and 0.47 T-MAC/s (5x below the s8 DPAS baseline) — the
codebook path is ALU-bound, so cb4 stays on grouped.  Enabling `PF_MOE_DOWN_I8=1` on the full-u4
bank (down-int8 2.2 GiB fits) is token-identical and measured 337.9 tok/s (vs 323).

**PLE (engram) gather is the other large piece** (`[q4ple]`: on a 512-token prefill, disk-tier
engram makes every row a random 4 KB SSD access — 8192 lookups).  The gather now resolves the
PLE tensor's shard `fd`/file offset and reads rows with `pread` across host threads
(`PF_Q4_PLE_THREADS`, default 16), avoiding the process `mmap_lock` that collapsed 8 faulting
threads to serial SSD latency, and drops the table's page cache after the join with one
page-aligned `posix_fadvise(POSIX_FADV_DONTNEED)` over the table range.  A per-row
`MADV_DONTNEED` (8192 syscalls, ~36 us each: mmap_lock write + TLB shootdown) cost ~180 ms per
512-token prefill by itself (PLE block 486 ms); the pread+fadvise path measures **PLE 59-62 ms at default 16 threads** (92-98 ms at 8 threads; 32 threads is no better than 16; ~70% is the gather, projections 2.5 ms), and the PLE block was 635 ms with serial
mmap faults.  Keep `PF_Q4_PLE_DONTNEED=1` — turning it off keeps engram rows in page cache and the
shared pool thrashes/OOMs over a long run.

**Down-expert fp16 DPAS (Q6_K and Q5_K).**  `moe_dpas_down_q6_layer_launch` and
`moe_dpas_down_q5_layer_launch` run the routed down projection on the same raw expert bank with
fp16 DPAS (Xe2 peak ~1.0-1.1 TMAC/s, half of int8 but no int8 expansion store; the int8 expanded
cb4/Q5_K banks do not fit: device total 28795 MB vs 26540 MB own leaves only ~2.2 GB, and the
expanded cb4 plane alone is +2.0 GiB).  Q6_K: the 210-byte superblock's per-16-value scale grain
is exactly DPAS K=16; the 6-bit values are centered in bytes, converted to f16 and the
per-16 scale is applied to the 16-wide dot (`out += (d*sc)*dot`), with a 16x2 deinterleave of
the gathered dwords into the `[k-pair][column]` B tile.  Q5_K: one int8 `dpas<int8,int8>` K=32 per 32-value group
(`DpasQ5Down`, activation CSR-order int8 via `DnActI8` + f16 asa + xs), epilogue applies
`asa * ((d*sc)*dot - (dmin*mi)*xs)`; unit test max|diff| 3e-5 (was 2e-4 with the fp16 variant,
and the measured down segment is the same ~195-210 ms — this raw Q5 block path is load/epilogue
bound, not DPAS bound).  Both take the CSR/slot_map contract, zero-pad unused rows and store to
pair-id rows; unit tests `test_dpas_down_q6`/`test_dpas_down_q5` in `test_kernel_units_moe2`.  The second M=8 tile of a 16-row pair tile is skipped when the expert's remaining rows are
`<= 8` (`has_hi`), so partial last tiles do not run an empty DPAS (unit tests cover 5/11-row
experts).  Measured kernel time (512-token chunk, 4096 pairs, warm): **Q6_K
3.7-3.8 ms/layer (8 layers), Q5_K ~4.4 ms/layer (32 layers)** — the routed down segment went
from **377 ms (fp32 tiled) to ~194-210 ms** (`PF_Q4_DPAS=1`, `PF_Q4_DPAS_DN=1`,
`PF_Q4_DPAS_DNQ5=1`).
The Q6_K misaligned +210 superblock load composes its shifted dwords through the u16 view
(`select<64,2>`): the direct `(r0>>16)|(r1<<16)` folds to `llvm.fshl`, which AOT/VLD rejects as
an extra entry point.  Q5_K down is now int8 DPAS (`DpasQ5Down`: one `dpas<int8,int8>` K=32 per 32-value group with
`GuCb4ActI8`/`DnActI8` int8 activation + xs; unit test max|diff| 3e-5) and is token-identical,
but measured ~the same as the fp16 version (down ~195-200 ms): the raw Q5_K block path is
load/epilogue bound, not DPAS bound. The same int8 DPAS structure for Q5_K gate/up
(`PF_Q4_DPAS_GUQ5=1`) measured gu 364 vs 357 ms (no gain; 16-row tile reads the 360 MB/layer raw
gate/up planes under the same memory/ALU ceiling), so it stays default off.  The raw Q5_K block
gathers qh per 32-group although qh is shared across all 8 groups and qs across each even/odd
pair; an L1-cached reuse is already likely (per-workgroup weight footprint fits L1), and the
kernel is not DRAM-bandwidth-limited enough to justify a larger rewrite in this round.  **cb4 (IQ4_XS) gate/up int8 DPAS (`PF_Q4_DPAS_CB4=1`, default on with DPAS)**:
`moe_dpas_gate_up_cb4_layer_launch` now reads the fused cb4 bank, expands each gathered 16-byte
group (32 nibble indices) to 8 int32 dwords in the DPAS `[k-group4][channel][4-byte]` layout
using byte masks plus `iselect<64>` on the 16-entry codebook and strided `select<16,4>` writes,
loads CSR-order int8 activation via `load_2d<int8_t,32,8>` (a small `GuCb4ActI8` gather; no f16
conversion), runs `dpas<8,8,int32_t,int32_t,int8_t,int8_t>` (K=32 = one 32-value group) and
applies the bank's f16 scale plane with the activation scale: `out += asa*scale*dot`; the
padded gu buffer + `SiluScatterPad` flow is unchanged.  Unit test `test_dpas_gate_up_cb4`
(max|diff| 2.4e-4 vs reference).  Measured gate/up **402 -> 357 ms** (cb4 layers ~172 -> ~127 ms,
≈16 ms/layer vs 21.5 grouped), total device span **1222.2 ms**, warm prefill bench **398.7 t/s**;
the earlier fp16 cb4 kernel (29 ms/layer, half precision peak + half conversion + 16x2 deinterleave)
was removed/rejected; the grouped SLM 256-entry table variant was reverted.

**Attention prefill split count (`PF_Q4_ATTN_NSP_PF=1`).**  The split floor
`PF_Q4_ATTN_NSP_MIN=16` is for single-token decode occupancy; applying it to a 512-token prefill
launched 512x16x16 split workgroups plus a separate `attn_combine` (attention core **74.1 ->
50.8 ms** over the 10 attention layers) while a prefill already has 512x16 warps.  Prefill modes
now use `PF_Q4_ATTN_NSP_PF` default 1 (`mode != 0`; decode keeps the 16 floor), fused output with
`n_splits==1`; greedy tokens at prompt 512 are unchanged.  The online-softmax loop now branches
on `dot > m` (warp-uniform): when the running max does not move only `exp(dot-m)` is evaluated
and the `exp(m-mnew)=exp(0)` second exp is skipped (the max updates O(log n) times per 512 keys);
the arithmetic is the same expression per branch, measured attention core **50.8 -> 45.9 ms**
(10 layers) with tokens unchanged.  Switching the whole run to `i8` KV to
enable `attn_xmx` at 512 keys was slower (attention core 84.5 ms, decode 78.9 -> 94.5 ms) and is
not a win at this depth.

**GDN row-group kernel (`PF_GDN_ROWK=1`).**  The scalar GDN recurrence mapped 32 lanes across the
128 state columns of C=8 rows, so each row needed a 32-lane tree reduction (80 shuffle-adds per
warp-token).  `gdn_row_kernel` keeps the same total threads and 32 state registers/lane, but a
warp owns 8 rows of one head with 4 lanes per row and 32 contiguous columns/lane: q/k stream as
float4 and each dot reduces with two `permute_group_by_xor` masks (1,2).  Caching q/k in a
32-float work array doubled the register footprint and collapsed occupancy (~45 ms/layer);
streaming k twice (L1 hit) and q once restored it.  Measured **gdn core 170.7 -> 123.9 ms**
(30 layers, 4.13 ms/layer); decode and MTP keep the float4/scalar kernels, non-128 heads fall
back; tokens/stream unchanged on the 512-token prompt.  A 32-token chunked broadcast of
`bt`/`g` (one lane per token + `select_from_group`) measured identical (123.4 ms) — the
transcendentals are hidden, not the bottleneck — and was reverted.

**Router MT×EB tile (`PF_MOE_ROUTER_MT=4`, default 4 -> 4 tokens x 4 experts).**
The 1x8 tiled logits kernel re-read each token's 2 MB F32 router weight from L2; the 4x4
register tile keeps the lane k-order (`lane+32*r`, r ascending) and the GEMV butterfly so logits
are **bit-identical** (`PF_MOE_RT_CHK=1`: bad=0/131072 maxdiff=0, ids/wts bad=0/4096) and loads
the weight row once for 4 tokens.  Router segment **44.4 -> 30.5 ms** (40 layers).
MT=2x8 is also instantiated (EB=8 threshold); MT=1 stays the fallback for non-divisible rows.
MT=8x2 (same 16 accumulators, half the weight L2 traffic but 8 x loads/r) is bit-identical and
measured slower (router 35.7 ms vs 30.5 ms), so 4x4 is the default.
The attention online-softmax branch (`dot>m` warp-uniform, skips `exp(0)`) cut attention core
50.8 -> 45.9 ms.  Remaining rejected in this round: GDN 32-token `bt/g` broadcast (123.4 ms,
identical; transcendentals hidden) and Q5 int8 gate/up (no gain, see above).

**Prefill phase split, current best (512-token chunk, warm, `PF_Q4_SEGTIME=1
PF_Q4_SEGTIME_PF=1`, wait-serialized so relative only):** **1211.7 ms** device span
(segtime bench r0 **402.0 t/s**; clean no-phase **375-399 t/s across boots**, decode burst
**71-72 ms**, greedy **16/16 tokens match the baseline**): handoff/emb 2.5, PLE 72 (default
16 threads; 98 at 8), **mixer 271.5**
(GDN g ~57 + core ~124 + gn 7 + o 21; attention g 14 + rope 2 + core 51 + o 7), hc_comb1 15.5,
hc_ffn 84, **router 45**, select/aq 12, **gu 357** (Q4_K u4 DPAS ~116, cb4 int8 DPAS ~127, Q5_K tiled ~114), **down 190-210** (Q5_K 32 layers fp16 DPAS ~141 + Q6_K 8 layers ~30), pre-reduce 1.5,
reduce 16.5, shared 27, hc_comb2 15.8 ms.  `PF_Q4_PHASE=1 PF_Q4_PHASE_PF=1` sub-split matches
(GDN core 5.1 ms/layer, attn core 5.1 ms/layer, hc gemv ~65 + inject/mix ~64, norm ~27,
comb ~33).  Machine drift between boots is ±8-10% and the GTT leak is unchanged (one process per
boot; reboot between cells).  Remaining targets: down's 1.5x padding, mixer/GDN instruction count, HC inject/mix bandwidth, and PLE gather SSD
random IO (~90 ms).  Rejected in this round: Q5_K gate/up fp16 DPAS, cb4 fp16 DPAS, i8 KV for
XMX attention at 512 keys, cb4 grouped BN=64/BM=16 env cells (slower than BN=128/BM=32), HC
4-stream inject fusion (bit-identical but no measured mix-phase change, default off
`PF_Q4_INJECT4=0`), Q4/Q6/Q5 `PF_NOGRAPH=1` decode and per-page `MADV_DONTNEED`.

**Benchmark protocol on this box**: the Xe driver does not return GTT after a process exits (clean
or crash; `MemAvailable` stays ~14-16 GiB), so only the **first** full-residency process after a
reboot runs correctly.  Measure one cell per boot and reboot between cells.

### Round-7 decode residual: step_info device mirror, GDN coefficient precompute, signed HC-down vsplit (2026-12-19)

Setup: 2x Arc A770 16 GB, AOT Release (`-DSYCL_INFER_AOT=ON
-DSYCL_INFER_AOT_DEVICE=acm-g10 -DDNNL_ROOT=/opt/intel/oneapi/dnnl/2026.1`),
model `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`, layer map
`0-19:gpu.0,20-39:gpu.1`, env
`PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0 PF_Q4_DEC_GRAPH=0`.
Harness `dev/bench_tg.cpp` linked against `build-aot/libsycl_infer_core.a`
(one process per cell, `flock /tmp/kilo_gpu.lock` around every GPU run).  The
shared box was also running sibling AOT links; the cells below were taken with
the link/compiler processes reniced to 19 and only during stable windows
(obviously contended cells were discarded).  Reproduce a cell with:

```bash
flock /tmp/kilo_gpu.lock env PF_PREFIX_CACHE=0 PF_HEAD_U4=0 \
  PF_MOE_DOWN_I8=0 PF_Q4_DEC_GRAPH=0 dev/bench_tg \
  /path/to/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf 512 32 1 \
  0-19:gpu.0,20-39:gpu.1
```

| cell (depth 512, tg8, reps1) | ms/tok | hash |
|---|---:|---|
| baseline (`bench_tg_base`, commit before this round) | 24.1 | `d9405c7113a8ac6e` |
| new default (all three on) | 23.5 / 23.4 | `d9405c7113a8ac6e` |
| `PF_Q4_HCDN_VS=0` | 23.7 | `d9405c7113a8ac6e` |
| `PF_Q4_DINFO=0` | 23.7 | `d9405c7113a8ac6e` |
| `PF_Q4_GDN_PRE=0` | 23.7 | `d9405c7113a8ac6e` |

| depth / tokens | baseline ms/tok | new ms/tok | hash (both) |
|---|---:|---:|---|
| 512 / tg32 | 23.3 (42.93 t/s) | 22.7 (44.06 t/s) | `d9dad41601e82183` |
| 1024 / tg32 | 23.7 (42.20 t/s) | 23.2 (43.04 t/s) | `0d2b24dad5e83d3f` |

`tg8` at depth 1024 is also stream-identical (`047504ee8d498d61`, 24.2 ms/tok
new default).  Every cell is stream-identical to baseline (bit-exact outputs).

**Residual attribution (before the change).** The round-6 ablations left
~10.3 ms/tok outside dense (6.2), experts (2.9), mixer core (3.1) and shared
(1.5).  Direct measurements on the same build:

* `PF_Q4_PHASE=1` (wait-serialised, so it inflates absolute wall to 26.1 ms vs
  23.9 clean; relative shares only): the non-MoE phase sum was ~18.7 ms with
  GDN 30 layers **6.6 ms** (qkv GEMV 3.0, core 2.2, gn+ssm_out 1.4), attention
  10 layers **3.1 ms** (qkv 0.8, rope 0.4, core 1.5, wo 0.4), HC attn **3.6 ms**
  (norm 0.2, down 1.1, up 1.6, combine 0.7), HC ffn **3.3 ms** (down 1.0, up
  1.6, combine 0.7), head **1.6 ms**, PLE **0.4 ms**; MoE (router + routed +
  shared + tail) ~7.4 ms.  `PF_Q4_STEP_TIME=1` gives forward total 22.5 ms
  (submit 20.9 incl. the layer-handoff wait, drain 1.6), i.e. the tg8 harness
  adds ~1.4 ms of fetch/argmax on top of the forward.
* Isolated AOT probes (`dev/hc_probe.cpp`, `dev/gdn_probe.cpp`, same model
  geometry, weight buffers larger than L2 so DRAM-resident): dense group
  calibration `qkv group4 K=2048` 90.6 us (297 GB/s) and `ssm_out K=4096
  N=2048` 30.8 us (289 GB/s) are at the device ceiling; the small-grid entry
  points are not: HC down (K=8192 N=256) 26-31 us/call (~100 GB/s), HC
  up+mix+inject 15.4 us/call (mix-only 14.9, inject adds 0.5), GDN conv+gdn
  pair 56.2 us/layer (~1.69 ms over 30 layers).  A trivial launch costs ~5 us
  in this async loop, so the ~10.3 ms gap is dominated by **per-kernel device
  time of small/low-occupancy kernels plus ~5 us launch-to-launch gaps**, not
  host submission (host enqueue is 4-6 us/launch and mostly overlaps device
  execution; it only shows when the queue/device is starved).

**What changed (all bit-exact, stream hash unchanged):**

1. **`step_info` device mirror (`decode.device_info`, `PF_Q4_DINFO`, default 1).**
   The mixer/GDN/attention kernels read `pos/slot/tpb/active` from the
   host-USM `step_info` once per work-group; each such read is a PCIe access.
   qwen4exp now allocates a `step_info` per device (`q4_bufs::info_dev`) and
   enqueues one `sizeof(step_info)` H2D copy per device at the start of
   `q4_forward`; under decode-graph capture that copy is itself a graph node for
   the phase's device (source host USM read at replay time, round 8), so the
   mirror is active in both paths.  All qwen4exp kernel calls pass the device
   mirror (`ginf(dev)`); host-side code keeps `inf`.  Launchers that read
   `info->tpb`/`info->n_real` on the host before submitting now receive the
   host-known values explicitly (qwen4exp passes `inf->tpb`, `nreal_arg=1`).
   Probe: GDN conv 19.7 -> 10.9 us, GDN recurrence 49.5 -> 38.6 us, pair
   56.2 -> 48.2 us/layer.
2. **GDN coefficient precompute (`decode.gdn_precomp`, `PF_Q4_GDN_PRE`,
   default 1).**  The decode conv WG4 launch already visits one v-head group
   per head; its lane 0 now computes the per-head `bt = sigmoid(beta)` and
   `g = exp(A*log1p(exp(alpha+dt)))` once into `q4_bufs::gdn_bg` (tiny,
   2*R*dt_rank floats) and the shared recurrence kernel reads them
   (`gdn_f4_shared_kernel<C,8,true>`).  Same inline helper
   (`gdn_head_coeffs`) gives the identical float bits; probe: recurrence
   38.6 -> 29.8 us, pair 48.2 -> 41.0 us/layer (56.2 -> 41.0 combined with
   the device mirror; ~0.46 ms/token over 30 layers).
3. **Signed-dp4a warp-split HC down (`decode.i8q_hcdn_vs`, `PF_Q4_HCDN_VS`,
   default 1).**  The `ng == 256, N == 256, one-segment, no-up` shape (HC
   down with post-silu) now runs
   `i8_grp_quant_gemv_vsplit_signed_impl<RB=8, W=4>`: same work-group geometry,
   SLM staging, warp-split and lane-order float accumulation, but signed
   `dp4a_s8s8` directly on the stored int8 weights (no 0x80 XOR), no
   per-group activation-sum plane and no xs staging.  Probe: 26-31 -> 21.5
   us/call; bit-identical output hash to the old vsplit and to the fast
   kernel.  (W8/RB4 = 22.2 us and W2/RB8 = 26.0 us are slower; left behind the
   env values 2/3 for A/B only.)

Full-model A/B: 24.1 -> 23.5 ms/tok at depth 512 tg8; 23.3 -> 22.7 at depth
512 tg32; 23.7 -> 23.2 at depth 1024 tg32; ~0.15-0.2 ms per component.

**Rejected in this round:** HC up `reduce_over_group` 4x20 shuffles -> 3-step
xor tree (15.5 -> 15.7 us, within noise; and the float reduction tree order
changed the bit hash, so reverted); one-warp-per-row signed HC down with
RB=4/8/16 (29/42/67 us, slower than the signed warp-split 21.5 us — low
occupancy plus serialized per-warp quant); W8/RB4 and W2/RB8 signed vsplit
(above); device-info enabled with host-dereferencing launchers (crashed until
explicit `tpb_arg`/`nreal_arg` were passed; documented in the code).

Tests: `test_dev_profile: all checks OK` (3 new profile fields),
`test_kernel_units_native: all units OK` (signed HC-down bit-identity vs fast
across post=0/0.25), `test_kernel_units_attn2: all units OK` (GDN precompute
exact vs fallback, max|diff|=0).  `ci/check_kernel_coverage.py` unchanged
(239 declared/unit-tested; only the pre-existing stale `qsa_pool_store_launch`
row fails).

## 6. Qwen3.8-27B — the dense model

`Qwen3.8-27B-UD-Q4_K_M.gguf`, `qwen35`: 64 layers, 16 full-attention (24 query heads over 4 kv
heads, head_dim 256) and the rest Gated DeltaNet, 15.4 GiB of weights, `--layer-map
0-31:gpu.0,32-63:gpu.1`.

### 6.1 By context depth, one stream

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
  `ms/step = 66.0 + 0.313 us * depth` (the same fit as [§9](#9-what-the-curves-mean))
  predicts 67.2 at 4 096 and 71.1 at 16 384, matching the table.  The floor is
  the weight pass (66.0 ms — the 27B reads 15.4 GiB per token) and the slope is
  the attention: the 27B's 16 attention layers have head_dim 256 over 4 kv
  heads, so the decode's kv-head read is re-read 6 times per layer.  The depth
  sweep with the older prefill columns is in [§11](#11-history-superseded-cells-and-builds).

### 6.2 By batch size, at depth 512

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
(the old table is in [§11](#11-history-superseded-cells-and-builds)).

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

### 6.3 Batched at depth 16 384

| N | prefill | decode (aggregate) | ms/step |
|---:|---:|---:|---:|
| 8 | 823.7 tok/s (8 × 16 256 tok, 157.889 s) | 41.07 tok/s | 194.80 |

Against the same batch at depth 512 (62.48 tok/s, 128.05 ms/step), the batched decode is **34 %
slower** at 16k of context — and it is 52 % slower than the *single-stream* decode at 16k (12.26
tok/s, 81.55 ms/step), i.e. at 16k of context the eight rows have stopped paying for each other:
the attention over the 16k KV dominates and does not amortise over the batch the way the weight
pass does.

### 6.4 DeepSeek-V4.1-Flash (deepseek41)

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
The pre-dense-store cells are in [§11](#11-history-superseded-cells-and-builds).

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

### 6.5 i4 K Hadamard rotation (`PF_KV_ROT`)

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

## 7. Speculative decoding

Both speculative paths are **single-request** paths: they take the whole engine for the
generation, and they do not compose with batching — the server keeps them off by default
(`PF_MTP_SERVER=1` restores the MTP one for a strictly single-request workload).  Both
speculative paths run after the recurrent-state stride fix.

### 7.1 MTP — the model's own NextN head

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

### 7.2 DFlash2 — the block drafter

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

### 7.3 The quality criterion: the margin oracle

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

## 8. The ONNX document pipeline

A different workload from everything above: the document pipeline's ONNX models (a layout
detector, a text detector and recogniser, two table structurers, a formula recogniser), run by
`sycl-infer-onnx` on one device. The numbers are the service's own operator timing
(`SI_ONNX_TIME=1`), and the conditions are: **one Arc A770 16 GB**, a JIT Release build
(`-DSI_ONNX=ON`), one 800x800 page, a warm service.

### 8.1 The layout detector, by operator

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

### 8.1.1 The oneDNN convolution policy (`PF_ONNX_CONV_DNNL`)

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

### 8.1.2 Grouped/depthwise Conv and ConvTranspose: measured, not enabled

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

(The in-process harness here batches differently from §8.1.1's 98.8 s cell and the 63-67 s arms
run with `formula_enable=False`; the formula-on arms are 66.4 s (SYCL) and 71.4 s (oneDNN), so
only the within-session delta is compared.)  OneDNN also refuses a primitive for one
constructible shape, `N=32 C=24 480x480 -> M24` (`N<=16` works).  The batched-call win is real,
but the document does not batch its deconvolutions and an 8% end-to-end regression is not a
default, so `exec_conv_transpose` keeps the SYCL kernel and the code was reverted.

### 8.2 The formula recogniser

The only model here whose loop runs the body (1 742 operators) per iteration: **145 ms per
iteration**, against ONNXRuntime's 12.4 on the same input.  Its output is integer-equal to
ONNXRuntime's on five real formula crops.

### 8.3 What the ONNX path taught, in one line each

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

### 8.4 The MinerU vision tower and two-step page extraction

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
  (`PF_VIT_M_BUCKET`, see §11).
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

### 8.5 Intel NPU: standalone latency and document models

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

## 9. What the curves mean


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
27B goes from 47.00 tok/s at N=8 to 40.18 tok/s at N=16 in the AOT serving table (§6.2); the old
28 % cliff is in [§11](#11-history-superseded-cells-and-builds).  The same boundary on the 35B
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

## 10. Reproducing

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

## 11. History: superseded cells and builds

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
the prompt attends to its own KV.  §6.1 carries the current decode-only sweep.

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
is instantiated for u4, k5, cb4 and grouped int8 (`=0` restores u4/int8 only); §6.2 has the re-measured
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
> (see §7.1).  `test_spec` (DFlash config) passes: stream-equal to the plain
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

These are superseded by the cells in §6.4 (decode 124-136 ms/token, prefill 133-172 ms/token).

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

Measured on one A770, AOT Release, the same 1036x1036 bank page as §8.4, one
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

## 12. Inkling-2-Mini (`inkling2_loop`) — the looped-MoE model

`Inkling-2-Mini-UD-Q4_K_M.gguf`, `inkling2_loop`: 24 physical layers, the core
`[6,18)` visited three times (48 visits), 128 routed experts top-8, `n_embd`
2304, no RoPE (learned relative bias), f16 KV.  Two Arc A770,
`--layer-map 0-11:gpu.0,12-23:gpu.1`, AOT Release (`acm-g10`), greedy,
`PF_PREFIX_CACHE=0`, i8 KV.  Dense projections on oneDNN int8, routed experts on
the grouped native-u4 DP4A GEMM, XMX attention above 256 keys.

### 12.1 Prefill, single stream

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

### 12.2 Decode, one stream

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
wall time.  The win from two cards is throughput on **concurrent** rows (§12.3),
not per-sequence latency.

### 12.3 Batched decode (scheduler-driven)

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

### 12.4 What is not the wall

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

### 12.5 DSpark drafter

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
margin oracle (§7.3).  Over 96 tokens the DSpark stream **reproduced the plain
greedy stream token for token** on the reference prompt, and the arch's own
prefix-cache resume reproduces it too (the restore used to leave stale ring
cells behind - see AGENTS.md).

**A warm measurement is not available for this architecture.**  The drafter's
oneDNN primitives are JIT-compiled at first use, and the arch's direct path
cannot be warmed inside one process: the second *fresh* prefill in a process
diverges from the first (AGENTS.md, the Inkling-2 defects).  So a 200-token
cell measures the drafter's JIT as well as its work, and the per-token numbers
above are from a process whose drafter was cold.

### 12.6 Reproduce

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

## 13. qwen4exp round-8 — GDN conv/window folded into the QKV grouped-int8 GEMV (2026-12-19)

Setup: 2x Arc A770 16 GB, AOT Release (`-DSYCL_INFER_AOT=ON
-DSYCL_INFER_AOT_DEVICE=acm-g10 -DDNNL_ROOT=/opt/intel/oneapi/dnnl/2026.1`),
model `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`, layer map
`0-19:gpu.0,20-39:gpu.1`, env
`PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0 PF_Q4_DEC_GRAPH=0`,
`dev/bench_tg <gguf> <depth> 32 1 0-19:gpu.0,20-39:gpu.1`, one process per
cell under `flock /tmp/kilo_gpu.lock`.  The box was shared with sibling
round-8 work, so absolute cells are ~0.5 ms above the round-7 table; the
paired OFF/ON difference is the result.

| cell (tg32, reps1) | OFF (`PF_Q4_GDN_CONV_FUSE=0`) | ON (default) | delta | stream hash (both) |
|---|---:|---:|---:|---|
| depth 512 | 22.6 ms/tok (44.23 t/s) | 22.1 ms/tok (45.15 t/s) | **-0.5 ms** | `d9dad41601e82183` |
| depth 1024 | 23.0 ms/tok (43.51 t/s) | 22.5 ms/tok (44.48 t/s) | **-0.5 ms** | `0d2b24dad5e83d3f` |

Earlier ON cell at depth 512 measured 22.3 ms/tok (`d9dad41601e82183`), and
the pre-change baseline cell 23.0 ms/tok (`d9dad41601e82183`); all reps were
in-process STABLE.  Both hashes are unchanged.

What shipped: `decode.gdn_conv_gemv_fuse` (all three profiles 1; unknown card
copies the A770 row), `PF_Q4_GDN_CONV_FUSE` override via `profile_flag`,
`q4_gdn_conv_gemv_launch` in `src/backend/gpu/kernels/q4_mixer.cpp`,
`dnnl_gemm::gemm_i8_conv_group` (builds the four grouped-int8 segments and
calls it), `gdn_launch(..., qk_norm_pre, norm_eps)` applying the deferred q/k
L2 norm in the recurrence with the WG4 association tree, and the forward call
in `src/engine/arch/qwen4exp/forward.cpp` (plain mode-0 single-row decode with
the device `step_info` mirror; prefill/batched/CPU/verify/graph-capture/
geometry-off all keep the two-launch path).  The fused GEMV uses explicit
`sycl::fma` in the conv epilogue so the accumulator matches
`gdn_conv_wg4_kernel` bit-for-bit.

Tests/gates: `test_kernel_units_native` adds `test_q4_gdn_conv_gemv`:
QKV/gate/beta/alpha, pre-norm conv_out, conv_state, prefix-cache conv window
snapshot, `pre_bt`/`pre_g`, and the `qk_norm_pre` recurrence attn/state all
bit-exact (`max|diff|=0`); `test_kernel_units_attn2`, `test_dev_profile`,
`test_model_profile`, `test_arch_ops`, `test_cpu_gdn` all OK;
`check_kernel_coverage.py` reports 241/241 unit-tested with only the
pre-existing stale `qsa_pool_store_launch` row.

Explored/rejected: attention QKV GEMV + `qk_norm_rope` fusion (structurally
infeasible bit-exactly without one-work-group-per-head geometry: 16 heads x
512 q+gate rows / 256-row q/k norm groups span 8-16 RB=32 work-groups; a
head-owned grid collapses 288 work-groups to ~20 and is expected to regress
the 0.8 ms GEMV for a 0.4 ms rope launch); `attn_combine`+wo remains rejected
(2.4x slower in `q4_mixer.cpp`).  Deferred-L2-norm was chosen over a
128-channel-group GEMV grid for the same occupancy/bit-exactness reason.
### Round-8 launch-fusion / prequantization residual (2026-12-19, qwen4exp 35B decode)

Setup identical to Round-7 above: 2x Arc A770 16 GB, AOT Release
(`-DSYCL_INFER_AOT=ON -DSYCL_INFER_AOT_DEVICE=acm-g10 -DDNNL_ROOT=/opt/intel/oneapi/dnnl/2026.1`),
model `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`, layer map
`0-19:gpu.0,20-39:gpu.1`, env
`PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0 PF_Q4_DEC_GRAPH=0`,
harness `dev/bench_tg.cpp` against `build-aot/libsycl_infer_core.a`, one process
per cell under `flock /tmp/kilo_gpu.lock`, quiet windows (load < 4; the
`%.2f` print was added to the gitignored harness for attribution).

| cell (depth 512, tg32, reps1) | ms/tok | hash |
|---|---:|---|
| baseline (all three round-8 switches off) | 22.21 | `d9dad41601e82183` |
| new default (all on) | 21.34 / 21.42 | `d9dad41601e82183` |
| `PF_Q4_HC_PREQ=0` | 21.62 | `d9dad41601e82183` |
| `PF_Q4_SHROUTER=0` | 21.69 | `d9dad41601e82183` |
| `PF_Q4_SHFUSE_FAST=0` | 21.44 | `d9dad41601e82183` |

| depth / tokens | baseline ms/tok | new ms/tok | hash (both) |
|---|---:|---:|---|
| 512 / tg32 | 22.21 | 21.34-21.42 | `d9dad41601e82183` |
| 1024 / tg32 | 22.57 | 22.00 | `0d2b24dad5e83d3f` |

Every cell is stream-identical to the baseline (bit-exact outputs; the
built-in harness hash matches Round-7).  The default change is three bit-exact
launch/prequantization paths plus the signed-dp4a/register-mix HC-up kernel
(no lossy change, no arithmetic reassociation):

* **HC combine+norm prequantizes the down activation** (`decode.hc_combine_quant`
  profile field, `PF_Q4_HC_PREQ` override; A770 default on, Iris Xe/Arc 140V
  default off until measured; gated to the fixed `n_embd=2048, hc=4` geometry
  with a 1024-thread work-group).  `q4_hc_combine_norm_quant_launch` adds the
  grouped-int8 quantization to the existing combine+norm final store pass
  (sub-groups already own one 32-value group, max is exact) and
  `q4_hc_down_quant_launch` runs the signed-dp4a vsplit `<8,4>` HC down from the
  8.5 KB `xq/asa` in L2 with no SLM activation copy, no quantizer phase and no
  first barrier (SLM only the 8 KB exchange plane).  A770 probe: down
  26.3 -> 14.3 us/call, combine 10.9 -> 10.9 us, pair 26.5 -> 22.6 us/call,
  80 calls/token; unit test `q4_hc_prequant` bit-exact (res/xn/lo 0 diff);
  full decode -0.28 ms/token.
* **Routed-router softmax launch carries the shared gate+up GEMV**
  (`PF_Q4_SHROUTER`, default on).  The decode fused softmax/top-k/CSR kernel is
  one 256-thread work-group (~14 us serial selection on a mostly idle card);
  the launch now adds `ceil(2*n_ff/8)` = 128 extra 256-thread work-groups that
  compute the shared gate+up with the same signed-dp4a grouped-int8 math
  (bit-identical output).  Probe: a busy WG (18.8 us) + 128 shared WGs (16.0 us)
  in one launch measures 18.6 us (fully hidden); bit-identical in
  `test_moe_kernels` `router_shared` (ids/wts/logits/CSR/quant/gate+up); full
  decode -0.35 ms/token.
* **Shared expert uses the fast grouped-int8 launch**
  (`PF_Q4_SHFUSE_FAST`, default from `decode.i8q_fast`).  `shared_gemms` calls
  `gemm_i8_quant_group_fast` for gate+up and down with fallback to the W2/DN16
  launch; bit-identical (`test_kernel_units_native` `i8_grp_shared_gu_fast` /
  `i8_grp_shared_down_fast`); probe pair 23.2 -> 21.2 us/layer, full decode
  -0.10 ms/token.
* **HC up+mix+inject**: signed dp4a (no 0x80 XOR / xs plane) and register-only
  gate-to-mix handoff (no `gate_s` SLM or second barrier), bit-identical;
  probe 15.5 -> 15.0 us/call.  (Not separately switchable; it is the same
  kernel's internal simplification.)

**Explored and rejected in this scope (A770 probe unless noted).**

* *Old `PF_Q4_FUSE_HCD` (combine+norm+down in one launch with 16 down WGs)*:
  every down WG redundantly runs the full combine+norm+quant (32x/16x
  activation traffic as the combine kernel); probe 57.1 us/call against 26.5-31.1 us for the separate combine+down pair
  at the time (now 22.6 us with prequant), so it stays off.  A global-barrier single-launch combine+down would need all down WGs
  co-resident and reset state for graph replay; not used.
* *Shared expert custom/fused kernels*: W=1 gate/up (WG512, 64 WGs) 13.5-14.0
  us vs 12.3-12.5 us fast launch; WG=256 RB16/RB32 variants 18.1/20.3 us
  (RB8 16.0 us, hidden under the router selection); paired gate/up+swiglu+
  quant (16 WGs of 1024, 15.6 us) + prequant down (8.0 us) is 23.5 us vs
  21.2 us for the fast pair (neutral without removing the down launch); a
  single-launch gate+up+down would need a 16-WG grid barrier (not used).
  Shared-down-into-FFN-tail (`PF_Q4_FUSE_SHDN`) remains opt-in/no-win
  (~30.0 vs 30.1 on the older baseline).
* *Fusing HC combine/norm into the FFN tail or next down*: the tail's 512
  work-groups cover only 4 columns each, so a per-stream norm reduction needs
  cross-WG reduction; the old fused down already showed the combine-on-every-WG
  cost.  Updating the residual inside the tail would only save the 40 KB
  combine pass and complicate all three tail dtypes (measured projection
  <0.05 ms/token); left as a separate launch with the prequantized pair above.
* *HC up bank-conflict-free `sw_s` layout + float `asa_s`*: 15.35 vs 15.01 us
  (no win; bank conflicts were not the limiter).
* *Shared W1 gate/up* 13.5-14.0 us vs fast 12.3-12.5 us; *C32 WG1024 HC up*
  15.4 vs V2 15.0 us.


## 14. qwen4exp round-9 — late-bank scratch, Q5_K gate/up+silu+quant fusion (2026-12-19)

Measured on 2x Arc A770 16 GB (`bench_tg <Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf>
<512|1024> 32 1 0-19:gpu.0,20-39:gpu.1`, AOT Release `acm-g10`, build
`-DCMAKE_BUILD_TYPE=Release -DSYCL_INFER_AOT=ON -DSYCL_INFER_AOT_DEVICE=acm-g10
-DSYCL_INFER_AOT_JOBS=28 -DDNNL_ROOT=/opt/intel/oneapi/dnnl/2026.1`, link
`libsycl_infer_core.a /opt/intel/oneapi/dnnl/2026.1/lib/libdnnl.so
/usr/lib/x86_64-linux-gnu/libssl.so.3
/usr/lib/x86_64-linux-gnu/libcrypto.so.3 -lpthread -ldl`, env
`PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0 PF_Q4_DEC_GRAPH=0`,
`LD_LIBRARY_PATH=/opt/intel/oneapi/dnnl/2026.1/lib:$LD_LIBRARY_PATH`,
serialized with flock build/GPU locks and calm load 0.2-2.5).

**What changed.**  `moe_bank_scratch_alloc()` (engine.cpp) is the one
idempotent per-device bank-scratch allocator; `moe_u4_setup_all()` now calls it
for devices holding a late qwen4exp bank layer, which allocates the missing
`A.csr_xq/asa/xs` (and gu/g2/pos) so the existing bit-identical
`moe_u4_gateup_siluq_launch` / `moe_cb4_gateup_siluq_launch` runs on all 32
u4/cb4 decode layers (verified `[gu] ... fused=1` with `PF_Q4_GU_TIME=1`).
qwen4exp's late CSR width is `n_ff_exp` (5.3 MiB/device at `cp=P+512`,
`n_ff=512`; default skips unused `A.gather` and `A.csr_corr`; `PF_Q4_XMX=3`
keeps `n_embd` + corr).  Staged u4 (`PF_Q4_U4_STAGE=1`) gets scratch after
`q4_alloc_banks()`.  New `moe_grp_gate_up_q5_siluq_launch` folds
`moe_actq_launch` into the grouped Q5_K gate/up+silu decode epilogue with the
same bits (8 layers, 8 launches removed; optional null f32 `out_h`).  Also
fixed: `PF_Q4_U4_STAGE` cb4 stale `A.ids` -> `c.ids_out`; Q5_1/Q8_0 down
dispatch precondition guard so an unsupported shape falls back instead of
silently no-op; `PF_Q4_U4_DECG` docs/comment; `engine.cpp` `q4_share` boundary
rename.

**A/B (alternating processes).**  Launches removed: 40/token (32 u4/cb4 + 8
Q5_K), plus the u4 decode `A.h` write/read.

| cell | depth512 best (t/s) | depth1024 best (t/s) | hash 512 / 1024 |
|---|---|---|---|
| `PF_Q4_FUSE_GUQ=0` baseline | 21.4-21.5 (46.6-47.3) | 21.8-22.1 (45.3-45.9) | `d9dad41601e82183` / `0d2b24dad5e83d3f` |
| default fused | 21.6 (46.3-46.4) | 21.9-22.2 (45.1-45.7) | identical |
| u4/cb4 fused only (`PF_Q4_FUSE_GUQ5=0`) | 21.6 (46.3) | - | identical |

Graph-on cell (merged default, depth512 tg32 reps=2, `PF_Q4_DEC_GRAPH` unset):
baseline best 20.6-20.7 / mean 21.0-21.1 vs fused best 20.9 / mean 21.3
ms/token, hashes `d9dad41601e82183` identical in both reps of both cells.
The fused kernels are bit-exact in the model-free unit test (`test_grp_q5_siluq`
bit-exact incl. null `out_h`, swapped map, skipped inactive slot; u4 fused
null-`out_h` bit-exact) and in the stream hashes above, but in situ they
measure +0.1-0.2 ms/token slower in direct and +0.2-0.3 in graph mode on
A770.  The u4 fused launch is a 512-thread WG per (pair, 32-channel block) with
19.6 KiB SLM (128 WGs/layer at n_pairs 8), against the old
`moe_u4_gemv_launch` RB=16 4 KiB-meta grid (512 WGs); the isolated 2 us/layer
win did not survive the full-model occupancy mix.  Q5_K fused adds ~0 vs
u4-only.  Default remains on per the task directive; `PF_Q4_FUSE_GUQ=0`
restores the two-kernel path for both, `PF_Q4_FUSE_GUQ5=0` only the Q5_K one.

**Tests/gates.**  `test_kernel_units_moe2` (`PF_SKIP_DPAS=1`) all units OK;
`python3 ci/check_kernel_coverage.py` 244 declared kernels / 244 tested (only
the pre-existing stale `qsa_pool_store_launch` row fails);
`python3 ci/check_arch_boundaries.py` OK.  Explored/not driven further:
shared-expert deeper fusion and the eager Q5_K down int8 store (sibling audit
owns the latter); router logits+top-k remains dependency-bound.
### Round-9 memory/state audit (2026-12-19, qwen4exp 35B decode, 2x A770)

Setup identical to Round-8 above: AOT Release `acm-g10`, model
`Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`, layer map
`0-19:gpu.0,20-39:gpu.1`, env
`PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0`, `dev/bench_tg.cpp`,
one process per cell under `flock /tmp/kilo_gpu.lock`, load avg 2.5-7.

| cell (tg32) | before (round-8) | after round-9 | stream hash |
|---|---:|---:|---|
| direct depth 512, reps 2 | 21.3-21.4 ms/tok | **21.1 best / 21.3 mean ms/tok** | `d9dad41601e82183` (both reps STABLE) |
| direct depth 1024, reps 1 | 21.8 ms/tok | **21.9 ms/tok** | `0d2b24dad5e83d3f` |
| graph depth 512, reps 2 | 20.6 best / 21.0 mean | **20.7 best / 21.0 mean ms/tok** | `d9dad41601e82183` (both reps STABLE) |
| direct tg8 step split | submit 18.7-19.1, flush+drain 1.5 | **submit 18.7-19.0, flush+drain 1.5-1.6 ms** | `d9405c7113a8ac6e` |
| graph tg8 phase spans | ~9.3 / ~9.2 ms | **9.0-9.3 / 9.0-9.2 ms**, step 19.7-20.1 ms | `d9405c7113a8ac6e` |

Memory (same standard bench run with `PF_MEM_REPORT=1` and `/usr/bin/time -v`):

| quantity | before | after |
|---|---:|---:|
| `PF_MEM_REPORT` dev0 / dev1 own | 12390 / 12003 MB | **12388 / 12002 MB** (3.125 MiB total steady: xn split, gdn_bg, lazy router scratch) |
| max resident RSS (bench `engram_ram_mb=65536`, peak) | 38,885,448 KB | **34,804,480 KB** (-3.89 GiB) |
| default down-int8 host store | 8 layers, 2.2 GiB, 2.1 s | **0 layers, 0.0 GiB, 0.0 s** |
| full-residency pinned expert source | 40 layers, 18.8 GiB held | **18.8 GiB released after init fill** (`PF_Q4_PIN_KEEP=1` keeps) |
| upload staging ring | 32 x 0.82 MB pinned/card | **skipped** (52 MiB pinned total; partial banks keep it) |
| engine destroy | leaked `q4b_` (~119 MiB/card + ~66 MiB host/card), bank planes (~9.9 GiB), ring, PLE host ~118 MiB, host fallback ~66 MiB, QSA selector ~14 MiB | **freed/drained cleanly** |

What moved:

* `q4_build_down_i8`: removed the stale `decode_only_bank` exemption; Q5_K
  layers are banked in both modes, so the default full-residency 35B builds 0
  host stores (8 -> 0 layers, 2.2 GiB / 2.1 s saved).  `PF_Q4_CPU_MISS`,
  `PF_Q4_FFCMP` and `PF_Q4_DOWN_I8_ALL` still force `eager`.
* Full-residency bank releases its pinned expert source once init/SM_LOAD/
  calibration copies have drained; `q4_prefault` still skips its expert mmap
  pages (19.0 GiB skipped log unchanged).  Upload staging ring is skipped when
  every bank layer is full-resident and no `u4_slots` layer exists.
* Steady per-card VRAM: `gdn_bg` (`2*dt_rank`), `b.xn` sized for its own max
  role, router device buffers allocated lazily in the non-bank path; lazy host
  `q4_moe_acc_`.
* Destruction leak fix and QSA teardown omissions (r_scores/r_pools,
  thist/tpref/trem/tcnt, aux dsel_stage); prefix-cache disk flush uses
  `q4_ple_present_` instead of the freed PLE pointer.
* CPU/hygiene: 79 -> 0 per-token heap vector allocations on the default decode
  (dpend reserve, QSA/PLE/flag scratch moved to state); profile/env defaults
  resolved once in `q4_alloc`; `cached_env` 256 entries, lock-free reads,
  separate unset flag; redundant `qf.wait()`/H2D wait removed from
  `q4_handoff_res`; generic `engine.cpp` `q4_share` renamed
  `shared_attn_scratch` (boundary gate clean).
* No functional change to graph path: the round-8 device `step_info` mirror
  and fused GDN conv path were already active under graph capture; stale
  comments/fallbacks corrected (`q4_decode_graph_usable` also rejects
  `PF_Q4_FFCMP`/`PF_QSA_ATTN_DUMP`/`PF_Q4_PHASE` inside capture).

Tests: `test_dev_profile` OK; `test_q4_graph` OK (`max|diff|=0, mismatches=0,
top1=8/8`, and with `PF_Q4_PIN_KEEP=1`); `check_arch_boundaries.py` clean;
`check_kernel_coverage.py`: 243/243 unit-tested, only pre-existing stale
`qsa_pool_store_launch` row fails.  Wall is neutral (hash-identical); the wins are 18.8 GiB pinned host + 2.2 GiB down
store + 52 MiB ring released, 3.1 MiB steady device scratch, and clean teardown
of ~119 MiB/card device + host scratch plus the 9.9 GiB bank planes.
### Round-9 decode: single-token GDN recurrence and HC-down scale staging (2026-12-19, qwen4exp 35B decode)

Setup identical to Round-8: 2x Arc A770 16 GB, AOT Release
(`-DSYCL_INFER_AOT=ON -DSYCL_INFER_AOT_DEVICE=acm-g10
-DDNNL_ROOT=/opt/intel/oneapi/dnnl/2026.1`), model
`Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`, layer map
`0-19:gpu.0,20-39:gpu.1`, env
`PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0` (graph off unless noted),
harness `dev/bench_tg.cpp` linked against `build-aot/libsycl_infer_core.a`,
one process per cell under `flock /tmp/kilo_gpu.lock`, reps 5, box under
shared load (~14-19) but stream-stable.  Both changes are bit-exact and stream
hashes are unchanged.

| cell | direct graph=0 best / mean ms/tok | graph=1 best / mean | hash |
|---|---:|---:|---|
| depth 512 default | 20.2 / 20.3 | 20.0 / 20.2 | `d9dad41601e82183` |
| depth 512 `PF_GDN_SINGLE=0` | 21.4 / 21.5 | - | `d9dad41601e82183` |
| depth 512 `PF_Q4_HCDN_META=0` | 20.3 / 20.4 | - | `d9dad41601e82183` |
| depth 1024 default | 20.5 / 20.7 | 20.1 / 20.4 | `0d2b24dad5e83d3f` |
| depth 1024 `PF_GDN_SINGLE=0` | 21.6 / 21.8 | - | `0d2b24dad5e83d3f` |
| depth 1024 `PF_Q4_HCDN_META=0` | 20.6 / 20.8 | - | `0d2b24dad5e83d3f` |

Previous baseline in the same harness: 21.3-21.4 ms/tok at depth 512 and
21.8 ms/tok at depth 1024 (graph best ~20.6).  Both new switches are default
on in all three device profiles (`decode.gdn_single`, `decode.hcdn_meta`,
env `PF_GDN_SINGLE` / `PF_Q4_HCDN_META`), pinned in `test_dev_profile`.

What shipped:

* **Single-token GDN recurrence template** (`gdn_f4_shared_kernel<C, WPW,
  PRECOMP, SINGLE>` in `src/backend/gpu/kernels/gdn.cpp`).  The shared-qk
  decode recurrence had a runtime `for (t < n_real)` trip count; the compiler
  could not unroll it and the state/address live ranges stayed loop-carried.
  A warmed AOT microbench of the exact body: runtime-trip with runtime geometry
  38.8 us, compile-time single token with runtime geometry 18.96 us, const
  geometry+single 17.47 us, simple no-info/no-loop 16.2 us.  `gdn_launch`
  dispatches `SINGLE` for `n_rows == 1 && row0 == 0 && nreal_arg == 1 &&
  tpb_arg == 1` (plain decode); `head_dim` is `constexpr 128` inside the
  shared kernel (its launcher condition).  Warmed library probe (300 reps):
  GDN recurrence 39.4 -> 23.6 us/layer, full GDN 3-kernel sequence 172.6 ->
  151.9 us/layer; full decode -1.1 to -1.3 ms/token.  Bit-exact: unit test
  `test_gdn_single` checks output+state vs a scalar reference and the
  `PF_GDN_SINGLE` off/on arms (`max|diff| = 0`).
* **HC-down coalesced SLM weight-scale staging** (`hc_down_quant_impl<META>`
  in `src/backend/gpu/kernels/q4exp.cpp`).  The direct g-major `wsc[g*256+row]`
  read is one cache line per lane across `g`; staging the 8x256 f16 scales in
  SLM coalesced before the existing exchange barrier (4 KB SLM, no extra
  barrier) measured 15.62 -> 13.11 us/call in the warm microbench.  Bit-exact
  (same `(q0+q1)+(q2+q3)` exchange, accumulation order and reduction);
  `test_q4_hc_prequant` runs both `PF_Q4_HCDN_META` arms with 0 diff.  Full
  decode -0.1 to -0.2 ms/token (80 calls/token).

Fresh warm kernel attribution (35B decode geometry; `probe_r9` 300 reps after
0.3 s GPU warm-up, one launch's async wall includes submission; small kernels
are submit-bound in the library probe): GDN conv/qkv GEMV 88.55 us, recurrence
23.62, gated_norm+quant+ssm_out 34.01, GDN total 151.9 us/layer x 30 =
4.56 ms; attention qkv 68.55, qk_norm_rope 18.50, core+combine 60.15 (d512
nsp48), wo 31.04 = 178.2 us/layer x 10 = 1.78 ms; HC down 13.11 us (warm
micro) x 80 = 1.05 ms, HC up+mix+inject ~13-18 us and combine+norm+quant
~5-17 us (probe submit-bound).  The rest of the 20.2 ms direct cell is routed
+ shared experts, LM head, PLE and embed.

Rejected/neutral in this scope (details in design 18 §15): HC up XOR
reduction (not bit-exact: 4370/258 diffs, same 12.27 us speed); HC up weight
prefetch (bit-exact, micro 12.16 -> 11.39 us, full decode neutral 20.2/20.3
vs 20.2/20.3); HC down RB4/W8 (13.38 vs 13.11 us staged); grouped-int8 GEMV
prefetch before the quantizer barrier (isolated direct 82.1 -> 80.0 us but
full decode regressed 20.3 -> 21.6 ms, reverted); compile-time `ng=64`
(83.51 vs 83.53 us); GDN geometry sweeps (WPW16/WPW4/no-SLM within noise or
worse; full decode `PF_GDN_WG=16` 22.4, `=4` 26.6, `PF_GDN_VEC=0` 33.4 ms/tok);
attention nsp schedule (d1024 nsp80 73.9 vs nsp64 82.0 us but depth-div
change shifts other depths, ~0.06 ms ceiling); `qk_norm_rope` constexpr
head_dim (12.05 -> 8.91 us micro, ~0.03 ms ceiling, not worth doubling kernel
instantiations).
### Round-10 HC Q8_0 inject preconversion (2026-12-19, qwen4exp 35B decode)

## 15. qwen4exp round-10 — decode LM head split across GPUs + shared-router rows/warp (2026-12-20)

Setup identical to Round-9: 2x Arc A770 16 GB, AOT Release
(`-DSYCL_INFER_AOT=ON -DSYCL_INFER_AOT_DEVICE=acm-g10
-DDNNL_ROOT=/opt/intel/oneapi/dnnl/2026.1`), model
`Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`, layer map
`0-19:gpu.0,20-39:gpu.1`, env
`PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0`, harness
`dev/bench_tg.cpp` linked against `build-aot/libsycl_infer_core.a`, one
process per cell under `flock /tmp/kilo_gpu.lock`, reps 5, tg32.  The box was
shared with a sibling's AOT build near the end of the run (two cells' mean
has one slow rep); best is the comparable column.  The change is bit-exact
and stream hashes are unchanged.

| cell | direct graph=0 best / mean ms/tok | graph=1 best / mean | hash |
|---|---:|---:|---|
| depth 512 default (`PF_Q4_HC_INJ_F32=1`) | 19.3 / 19.4 | 19.1 / 19.3 | `d9dad41601e82183` |
| depth 512 `PF_Q4_HC_INJ_F32=0` | 20.7 / 22.0* | - | `d9dad41601e82183` |
| depth 1024 default | 19.7 / 24.8* | 19.3 / 19.5 | `0d2b24dad5e83d3f` |
| depth 1024 `PF_Q4_HC_INJ_F32=0` | 20.6 / 20.7 | - | `0d2b24dad5e83d3f` |

\* one rep overlapped a sibling AOT build; an earlier reps-3 quiet-window A/B
at depth 512 measured 20.3 / 20.5 (`=0`) vs 19.4 / 19.5 (`=1`), and at
depth 1024 the `=0` best was 20.6 vs `=1` 19.7.  Depth-512 graph was 19.1 /
19.3 against the round-9 20.0 / 20.2; depth-1024 graph 19.3 / 19.5 against
20.1 / 20.4.  Hashes are identical with the flag on and off at both depths.

What shipped:

* **Preconverted exact-order F32 HC inject store** (`decode.hc_inj_f32`,
  `PF_Q4_HC_INJ_F32`, default 1 in all three device profiles; pinned in
  `test_dev_profile`).  The 35B's HC inject is a raw Q8_0 `[4 x 8192]` matrix
  on the merged `hc_*_down_inject` tensor.  In the fused decode tail
  (`q4_hc_up_mix_inject_launch`, 80 calls/token) the two inject work-groups
  (two rows each, 8 warps per row) looped 32 sequential Q8_0 blocks per lane
  with a per-block f16 scale decode, byte weight load and float activation
  load; a warm library probe measured 31.83 us/call for inject-only, 27.97
  us/call for the full kernel and 12.70 us/call for the mix-only work-groups.
  `q4_alloc` now expands each Q8_0 inject weight once on the host to
  `float[hc][hc_dim]` with `fl(cl(ggml_half_to_float(d)) * (float)qs[i])`
  (the exact product the kernel formed before multiplying by the
  activation) into a per-card device buffer (40 sublayers x 128 KiB = 5 MiB
  per card, 10 MiB total, freed in `q4_destroy`), and `INJ_KIND=3` in
  `hc_up_mix_inject_impl` runs the identical lane/block order, warp
  `shift_group_left` tree, 8-warp sequential fold and 8-block preload over
  the F32 weights.  Warm library probe: full kernel 27.97 -> 16.10 us/call
  (F32 standard-order path 13.88, not bit-identical and not used for Q8_0;
  mix-only 12.70).  Unit test `q4_hc_fuse_hcm preconv` gate/inject/mix
  `max|diff|=0` against the old two-launch reference; `test_q4_graph` (35B,
  layer map, depth 128) `max|diff|=0 mismatches=0 top1=8/8`.
* Geometry gate: `hc == 4`, low-rank `256`, `K == hc_dim`, `K % 32 == 0`,
  inject type Q8_0, GPU partition.  The 104 GiB model's low-rank-320 inject,
  the existing F32-inject path, prefill, CPU, `PF_Q4_HC_INJ_F32=0` and
  `PF_Q4_FUSE_HCM=0` keep their previous paths.  No arithmetic reassociation
  and no lossy change; stream hashes unchanged.

Fresh target attribution (warm AOT library probe, 300 reps, one process;
submit/clock floor ~4-10 us): HC up+mix+inject 27.97 -> 16.10 us/call x80; HC down
prequant ~14.1-15.4 us/call x80 (RB8/W4/META1 unchanged); combine+norm+quant
~7-11 us/call x80 (submit-floor-dominated); null kernel 4-10 us depending on
box state.  Graph step spans after the change: phase 0 8.42 ms, phase 1
8.37 ms, head phase drain 1.55 ms (single-step graph timer total
18.4-18.5 ms, vs 19.3 / 19.5 ms/tok bench wall).  GDN/attention and
routed/shared/head/PLE remain sibling-owned; the HC and dense residual in
this scope is the ~16 us x80 up+mix+inject, ~14 us x80 down, and ~7-11 us
x80 combine+norm+quant above.

Rejected/neutral in this scope (A770 warm probes): standard-order F32
inject (13.88 us but not bit-exact to Q8_0); U16/U32 exact-order preload
(spills, slower than U8); HC up WG1024 / 32 channels per WG (full 19.16 vs
18.55 us, mix-only 16.92 vs 16.46); HC down RB16/W2, RB32/W1, RB4/W8,
RB4/W4, RB8/W2, RB16/W1, RB2/W4, RB1/W8, META0, vector `int4` xq loads and
manual two-group prefetch (all equal or slower than RB8/W4/META1);
combine+norm+quant register caching (neutral 10.65 vs 10.75 us and NOT
bit-exact: `xn` 1-ulp on 1746/8192 values from AOT reassociation);
`PF_Q4_FUSE_HCD` combine+down remains off (duplicates combine per WG);
head HC tail / embed+repeat fusions are ~0.01-0.04 ms/token ceilings.
### Round-10 GDN/attention decode specializations (2026-12-19, qwen4exp 35B decode)

Same box/harness/build/env as Round-9 (`2x Arc A770 16 GB`, AOT Release,
`-DDNNL_ROOT=/opt/intel/oneapi/dnnl/2026.1`, model
`Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`, layer map
`0-19:gpu.0,20-39:gpu.1`, `PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0`,
one process/cell under `flock /tmp/kilo_gpu.lock`, box shared load ~17,
reps 5 at depth 512 / 3 at 1024).  Four bit-exact changes in scope GDN and
attention; hashes unchanged.  `ALL=0` below is
`PF_GDN_NORM_SPEC=0 PF_Q4_GDN_BETA_EARLY=0 PF_Q4_GN_SPEC=0
PF_Q4_GEMV_PERSIST=0` on the same binary.

| cell | default best / mean ms/tok | all flags 0 best / mean | hash |
|---|---:|---:|---|
| depth 512 direct | 19.9 / 20.0 | 20.2 / 20.4 | `d9dad41601e82183` |
| depth 1024 direct | 20.2 / 20.4 | 20.6 / 20.7 | `0d2b24dad5e83d3f` |
| depth 512 graph | 19.6 / 19.8 | 20.0 / 20.3 | `d9dad41601e82183` |
| depth 1024 graph | 19.7 / 20.2 | 20.2 / 20.6 | `0d2b24dad5e83d3f` |

Profile fields (`decode.*`, all three profiles, env A/B override):
`gdn_norm_spec` (`PF_GDN_NORM_SPEC`), `gdn_conv_beta_early`
(`PF_Q4_GDN_BETA_EARLY`), `gn_gemv_spec` (`PF_Q4_GN_SPEC`), `gemv_persist`
(`PF_Q4_GEMV_PERSIST`).

Fresh warm attribution (library probe, 35B decode geometry): GDN conv/qkv +
conv epilogue + beta/alpha 79.25 us/layer (was 82.3/82.6; Round-9 88.55),
GDN recurrence 18.0 us/layer (was 23.4; 23.62), gated_norm+quant+ssm_out
31.81 us/layer (off 32.61; 34.01) -> GDN 3-kernel 129.1 us/layer x 30 =
3.87 ms/token.  Attention qkv 63.9 us/layer (persist off 65.95; 68.55),
qk_norm_rope ~18.5, core+combine 60.2 (d512 nsp48), wo 31.0 -> 173.6 us/layer
x 10 = 1.74 ms/token.  Scope total ~5.61 ms/token (Round-9 ~6.2).

What shipped: (1) compile-time `NORMPRE_MODE` in the shared GDN recurrence
(runtime `norm_pre` bool measured +4.6 us/layer; recurrence 23.4 -> 18.0 us);
(2) beta/alpha coefficient heads placed on warp 0 of the first `n_heads`
main work-groups of the fused GDN qkv+conv GEMV instead of a 385th tail
work-group (82.3 -> 79.2 us); (3) `gdn_norm_quant_gemv_spec_impl<32,128>` for
the 35B ssm_out geometry, with runtime `ng` in the weight loop (constexpr `ng`
changed FMA contraction and caused a 1-ULP diff; fixed, 32.61 -> 31.81 us);
(4) persistent-grid fast grouped-int8 GEMV for tile counts above the resident
WG slots (`full_wgs > slots && total_rows <= 16384`), with `HAS_UP` compile-
time (a runtime up branch made the 3-seg attention kernel 76.8 vs 63.4 us);
256-4096 warp exactness pinned in `test_kernel_units_native`
(`max|diff| = 0`), plus A/B bit-identity for the GDN conv early beta/alpha
and norm_spec arms.

Tests: `test_dev_profile`, `test_model_profile` OK; `test_kernel_units` all
units OK; `test_kernel_units_native` all units OK (new h32/d128 gated-norm
case, persistent-GEMV 4128-row cases, norm_spec A/B, early-beta A/B);
`test_decode_vs_prefill` on 35B 8/8 OK; `test_forward` 35B OK;
`check_arch_boundaries.py` clean; `check_kernel_coverage.py` 244/244 unit-
tested with only the pre-existing stale `qsa_pool_store_launch` row failing.
`test_sched` on 35B: 20-row decode section and sections 1-5 pass; the
4-sequence prefill oracle reports 2/4 byte-identical both with defaults and
with `ALL=0` (pre-existing qwen4exp scheduler behaviour, unchanged by this
round).  `test_gpu_stages`/`test_gpu_vs_ref` default to the absent 0.8B model
and `cpu_ref` has no qwen4exp HC/PLE/QSA forward, so those two were not run.

Rejected/neutral in scope: warp-split and coalesced half-group GEMVs
(barrier/exchange slower: wo 35-44 vs 29.7, attn 67-72 vs 64-68); hybrid
attention tail neutral (67.5 vs 68.1); compile-time `NG`/preload (neutral or
worse, preload 34.9 wo); padded SLM scale staging slower (attn 71.4 vs 68);
GDN conv epilogue hoist neutral (79.29 vs 79.32), coalesced warp-0 epilogue
slower (81.74); recurrence norm-share only 0.3-0.6 us/layer; persistent GDN
conv not shipped (beta/alpha tail cancels phase-1 saving).
process per cell under `flock /tmp/kilo_gpu.lock`, reps 2, idle box.
Bit-exact: all stream hashes unchanged.

| cell | direct graph=0 best / mean ms/tok | graph=1 best / mean | hash |
|---|---:|---:|---|
| depth 512 default (head split on) | 19.6 / 19.8 | 19.3 / 19.6 | `d9dad41601e82183` |
| depth 512 `PF_Q4_HEAD_SPLIT=0` | 20.3 / 20.5 | 20.0 / 20.3 | `d9dad41601e82183` |
| depth 1024 default (head split on) | 19.8 / 20.0 | 19.4 / 20.0 | `0d2b24dad5e83d3f` |
| depth 1024 `PF_Q4_HEAD_SPLIT=0` | 20.7 / 20.8 | 20.2 / 20.8 | `0d2b24dad5e83d3f` |

What shipped:

* **LM head split across the two GPUs** (`model_profile::policy.head_split`,
  true in qwen4exp, env `PF_Q4_HEAD_SPLIT`, gated to the int8 head so the
  default native-u4 head path is unchanged): device 0 reuses the lower half
  of its full int8 store through the new `i8_grp_seg::wsc_stride`; device 1
  registers the upper 124160 rows (~258 MiB) via
  `dnnl_gemm::add_weight_blocks`.  Each card runs the row-independent M=1
  grouped-int8 GEMV and (greedy) a partial argmax on device-local logits;
  sampling/logits paths write each half directly to host-USM `d_logits`.
  Head cost measured by ablation: full ~1.4-1.5 ms -> remaining ~0.75-0.8 ms;
  decode gain 0.7 ms at depth 512 and 0.8-0.9 ms at depth 1024, direct and
  graph.  Unit test `i8_grp_quant_gemv_fast_slice` (`test_kernel_units_native`)
  proves the slice bit-identical; `test_q4_graph` with `PF_HEAD_U4=0` passes
  `max|diff|=0, mismatches=0, top1=8/8` (and with default u4 head passes with
  the split disabled).
* **Shared router gate+up rows-per-warp 2** in
  `moe_router_softmax_topk_decode`: 128 -> 64 work-groups, activation
  quantized once per 16 rows; isolated probe 22.6 -> 15.8 us/layer, bit-exact
  (`router_shared` in `test_moe_kernels`), end-to-end neutral (hidden under
  the single-WG softmax).

Fresh attribution in this scope (depth 512, clean graph cells): head remaining
~0.75-0.8 ms; router logits ~0.6-0.8 ms; routed experts ~2.4-2.6 ms; PLE
~0.3-0.4 ms; shared gate+up hidden (+0.3 ms if unfolded); shared down
~8.3 us/layer standalone.  Rejected (bit-exact A/Bs): split router
softmax/topk/CSR into 3 kernels (+0.2-0.3 ms), iterative 8-pass top-k inside
the decode kernel (+0.4 ms, barrier cost), 512-thread router WG (+0.2 ms;
softmax slows), router logits prefetch/vec4-SLM/loader warps (isolated
16.7 -> 11.2 us but full decode neutral, reverted), cb4 SLM codebook LUT
(probe 61.4 -> 57.6 us, ~0.04 ms/token), hoisted fused-u4 gate/up loop
(163 vs 41 us probe), shared-down lane-split (8.30 -> 8.08 us probe).

Tests: `test_model_profile` OK; `test_moe_kernels` all stages OK;
`test_kernel_units_native` OK incl. `i8_grp_quant_gemv_fast_slice`;
`test_q4_graph` OK (`max|diff|=0`, mismatches=0, top1=8/8) both `PF_HEAD_U4=0`
and default; `check_arch_boundaries.py` clean; `check_kernel_coverage.py`:
244/244 declared kernels unit-tested, only the pre-existing stale
`qsa_pool_store_launch` row fails.

## 16. qwen4exp round-11 — HC occupancy/coalescing, distributed HC-down finalize, persistent embed grid (2026-12-19/20)

Setup: 2x Arc A770 16 GB, AOT Release (`-DSYCL_INFER_AOT=ON
-DSYCL_INFER_AOT_DEVICE=acm-g10 -DDNNL_ROOT=/opt/intel/oneapi/dnnl/2026.1`),
model `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`, layer map
`0-19:gpu.0,20-39:gpu.1`, env `PF_PREFIX_CACHE=0 PF_HEAD_U4=0
PF_MOE_DOWN_I8=0`, `dev/bench_tg` 3 reps, one process per cell under
`flock /tmp/kilo_gpu.lock`; the box was shared with sibling builds (load
3-20), so the same-binary old/new cells are the authoritative comparison.

| cell | round-11 default best / mean ms/tok | old flags best / mean | hash |
|---|---:|---:|---|
| d512 direct | 18.1 / 18.2 | 18.3 / 18.4 | `d9dad41601e82183` |
| d512 graph (=1) | 17.8 / 18.0 | 17.9 / 18.2 | `d9dad41601e82183` |
| d1024 direct | 18.2 / 18.4 | 18.6 / 18.7 | `0d2b24dad5e83d3f` |
| d1024 graph (=1) | 17.9 / 18.3 | 18.1 / 18.4 | `0d2b24dad5e83d3f` |

Old flags = `PF_Q4_HCDN_DIST=0 PF_EMBED_PERSIST=0` on the same binary (all
other round-11 changes are small/bit-exact and always on).  All streams are
in-process STABLE; hashes match round 10 exactly.  Isolated depth-512 direct
cells: `PF_Q4_HCDN_DIST=1 PF_EMBED_PERSIST=0` 18.1 / 18.1 vs old 18.3 / 18.4;
`PF_Q4_HCDN_DIST=0 PF_EMBED_PERSIST=1` 18.3 / 18.4 (within the ±0.1 ms
reps-3 noise; the combined gain is down-finalize + embed + small HC tail
changes).  Note the absolute depth-1024 old cell here is 18.6 / 18.7, not the
earlier 19.8 / 19.4 quote (same binary, same hash, lower shared-box load).

Work-group / occupancy audit (35B decode geometry: hc=4, n_embd=2048,
hc_dim=8192, lowr=256; A770 = 32 Xe cores, 1024 threads/core, 8 Send ports/Xe
core, 16 VEs x 8 lanes x 8 hardware threads; 512-thread WG = half a core's
threads, 1024-thread WG = one core):

| launcher | baseline grid | active device use | round-11 change |
|---|---|---|---|
| `q4_hc_combine_norm_quant_launch` | 4 WG x 1024 (one per stream) = 4096 thr | 4 of 32 Xe cores (1/8 device threads) | single barrier: every sub-group reduces the 32 second-level partials itself instead of sub-group 0 writing `red[0]` + second barrier (bit-identical; same for `hc_norm_impl`, `hc_combine_norm_impl`, fixed `hc_combine_norm`) |
| `q4_hc_down_quant_launch` | 32 WG x 1024 = 32768 thr (1 WG/core, 100% thread occupancy) | all 32 cores, but old finalize ran on only 8 warps/WG (warp 0 of each row; 24/32 warps idle) | distributed finalize (`decode.hcdn_dist`, `PF_Q4_HCDN_DIST`): all 4 K-split warps form their two float terms (p = a*b, q = qd) in registers and store to SLM; warp 0 sums the 8 terms/lane in the original runtime-trip order; row-major `[N][NG]` f16 scale transpose (`hc_down_sc_t`, 128 KiB/sublayer, 5 MiB/card) gives coalesced 64 B scale reads. Bit-identical (`max|diff|=0`). |
| `q4_hc_up_mix_inject_launch` | 128 mix WG x 512 + 2 inject WG x 512 = 130 WG, 66560 thr | 2 waves of 64 resident WG (2 per core) on 32 cores; inject tail is 2 WG x 256 threads/row reading 64 KiB/core | scale staging moved onto the 256 idle quant sub-group threads (`sgid >= 8`) concurrently with activation quantization; `gate_out` passed null in decode when `PF_Q4_DUMP` is off (skips 8192 scalar scattered gate stores); inject preload kept at U8. Bit-identical. |
| `embed_launch` | `kMaxB*kMaxT*n_sb*256` = 8192 WG x 256 = 2.10 M work-items fixed max grid | decode (1 row) activates 2048 elements; 99.98% work-items early-return; probe 19.26 us/call | persistent grid (`decode.embed_persist`, `PF_EMBED_PERSIST`; `shape.embed_wgs`, `PF_EMBED_WGS`): 128 WG x 256 = 32768 threads loops over device-declared `min(n_rows*tpb,kMaxB*kMaxT)*n_embd`; decode activates 8 WG/2048 threads; prefill loops 64 elements/thread. Bit-identical. |
| final HC head (`q4_hc_norm_launch` 4 WG x 256 = 1024 thr, 9.9 us/call; `q4_hc_mix_launch` 2048 work-items, 4.8 us; embed/repeat/silu once/token) | unchanged | ring1/tail once per token | norm single-barrier + head/repeat fusion left out (<=~0.02-0.04 ms/token ceiling; LM head is sibling-owned) |

Warm library probe (40 distinct per-sublayer weight sets > L2, one process,
submit/clock floor ~3 us, load-shared): HC down 11.75-12.21 -> 10.34 us/call
with the distributed finalize (exact a4), 1.4-1.9 us/call win x80; HC down
META-global distributed (needs a staging barrier) 11.90 us/call, neutral/slower
than baseline; HC down unrolled/non-exact variants 9.6-10.1 us but differ from
the reference by 1-2 ulp (54-88/256 values, max|d| 1.9e-6) and were rejected.
`hc_down SKIP_FINAL` 8.8 us/call shows the old finalize was ~2.9 us of the
11.75; pure 2 MiB streaming at 32 WG x 1024 (4 uint4/thread) was 8.0 us.
Up+mix+inject: full 14.96, mix-only 11.20, inject-only 11.08 (2 WG), inject
4 x 256 WG 10.63; stage-overlap + null gate is bit-identical and saves
~0.2-0.3 us/call; fast 8-lane reduction 14.83 us but gate differs 3.8e-6
(rejected); C8/WG256 15.21; inject-first 15.00 (neutral); preload4 14.83
(0.13 us, dropped to avoid a profile constant); preload1 22.74; compact
int8+scale inject 16.9 (byte loads/conversions; JIT ICE on U4; rejected).
Combine+norm+quant 6.28 -> 6.14 us/call with single barrier (no-reduction
diagnostic 5.68; combine_norm 5.72); splitting the 4 stream WGs needs a
cross-WG reduction (second launch or out-of-place residual swap) and was not
shipped (estimated <=~0.1 ms/token).  Embed old fixed max grid 19.26 us/call;
new persistent grid not separately probed (the probe TU hit an IGC ICE on a
candidate kernel); end-to-end delta is in the table above.

What shipped:

* `decode.hcdn_dist` (default 1 A770, 0 Iris Xe/Arc 140V, env
  `PF_Q4_HCDN_DIST`): `hc_down_quant_dist_impl` + `wsc_t` in
  `q4_hc_down_quant_launch`; `q4_alloc` transposes the oneDNN q8 group-scale
  plane once per (layer, sublayer) into `q4_bufs::hc_down_sc_t` (freed in
  `q4_destroy`).  Bit-identical (`test_q4_hc_prequant` dist on/off/null-table
  arms all max|diff|=0).
* `decode.embed_persist` (default 1 all profiles, env `PF_EMBED_PERSIST`) and
  `shape.embed_wgs` (128 all profiles, measured A770, env `PF_EMBED_WGS`):
  persistent-grid `embed_launch` with the old max grid kept as the `=0` arm;
  model-free test `test_embed_launch` (partial/img rows, decode row, q8 partial
  superblock, persist=0 identity) and map row updated to name
  `test_kernel_units.cpp`.
* `q4_hc_up_mix_inject_impl` stage overlap, `q4_hc_norm`/`combine_norm`/
  `combine_norm_quant` single-barrier reductions, and null `gate_out` in the
  decode HC mixer (all bit-exact).

Tests: `test_dev_profile`, `test_model_profile`, `test_kernel_units` (incl.
new `q4_hcdn_dist` / `embed_launch` cases) all OK on remote; full 35B
`bench_tg` depths 512/1024 direct+graph hashes identical and STABLE;
`check_arch_boundaries.py` clean; `check_kernel_coverage.py` 244/244 declared
kernels unit-tested with only the pre-existing stale `qsa_pool_store_launch`
row failing.
**2026-12-20 round-11 GDN/attention occupancy (2x A770, AOT Release `acm-g10`,
oneDNN 2026.1, `bench_tg <Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf> <512|1024> 32 3 0-19:gpu.0,20-39:gpu.1`,
env `PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0`, old/new same session,
ids `d9dad41601e82183` / `0d2b24dad5e83d3f` in-process STABLE):** shipped
`decode.gdn_conv_persist_wgs=64` (A770) — fused GDN qkv+conv GEMV persistent
grid, phase 1 384x ->64x, probe 80.5 ->77.0 us (334 ->349 GB/s), bit-identical
(`test_kernel_units_native`); `decode.gemv_persist_wgs=32` for 4096..16384-row
fast grouped-int8 GEMVs — attention qkv 288 ->32 WGs x9 tiles, probe
65.4 ->57.9 us (306 ->346 GB/s); `attn.dec_nsp_depth_div` 64 ->50 (d1024
nsp64 ->80, classic attention total 66.09 ->63.16 us; d512 unchanged 48);
combine stages up to the full 48 KiB SLM budget (nsp96 combine 57.5 ->25.2 us,
d2048 layer 134 ->89.8 us).  End-to-end old -> new: d512 direct 18.3/18.4 ->
18.2/18.3, graph 18.0/18.2 ->17.9/18.1; d1024 direct 18.5/18.7 ->18.4/18.6,
graph 18.1/18.5 ->18.0/18.4 ms/tok (best/mean), hashes unchanged.
Rejected: dedicated f16 decode attention kernel (classic 33.75 vs 36.12 us
core at nsp48; bit-identical but slower), two-key unroll/prefetch (50.5/134 us),
HPG2/4 query grouping (55/127 us), combine G/L geometry (neutral), persistent
GN ssm_out (33.2 vs32.6), RB16 for GN/conv/gemv (36.7/84.4/68.1 vs 32.6/80.4/
65.4), recurrence C=2/4/WG4/16/no-SLM (slower), qk_norm split off (29.3 vs
15.9), and applying 32-WG persistent GEMV to the 64-WG wo/shared-down shapes
(18.4/18.5 vs18.3/18.4); ordinary whole-decode A/B + kernel probes one process
per cell under flock, idle box.  Tests: `test_dev_profile` OK; `test_kernel_units_attn2` all units OK;
`test_kernel_units_native` all units OK incl. persistent conv A/B;
`check_arch_boundaries.py` clean; `check_kernel_coverage.py` 244/244
declared kernels unit-tested with only the pre-existing stale
`qsa_pool_store_launch` row.
## 17. qwen4exp round-11 — fused gate/up occupancy (1024-thread WG) + exact embed grid (2026-12-20)

2x Arc A770 16 GB, AOT Release `acm-g10`, oneDNN 2026.1, model
`Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`, layer map
`0-19:gpu.0,20-39:gpu.1`, env `PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0`,
`bench_tg <gguf> {512,1024} 32 2`, one process/cell, `flock /tmp/kilo_gpu.lock`.
All cells bit-exact: depth512 `d9dad41601e82183`, depth1024 `0d2b24dad5e83d3f`.

| cell | new (`moe.gu_siluq_wg=1024`) best / mean ms/tok | `PF_Q4_GUQ_WG=512` best / mean | hash |
|---|---:|---:|---|
| depth 512 graph=1 | 17.6 / 18.0 | 18.0 / 18.3 | `d9dad41601e82183` |
| depth 1024 graph=1 | 17.7 / 18.1 | 18.0 / 18.7 | `0d2b24dad5e83d3f` |
| depth 512 direct | 18.0 / 18.2 | 18.3 / 18.4 | `d9dad41601e82183` |
| depth 1024 direct | 18.2 / 18.5 | 18.6 / 18.8 | `0d2b24dad5e83d3f` |

Shipped:

* **Fused u4/cb4 decode gate/up+silu+quant work-group width**
  (`moe_u4_gateup_siluq_impl<CB, TX>`, `device_profile::moe.gu_siluq_wg`,
  `PF_Q4_GUQ_WG`; A770 1024, Iris Xe/Arc 140V 512; falls back to 512 when the
  device max work-group is < 1024).  The old 512-thread form has 16 warps
  x 2 channels/warp x 4 single-row passes; the 1024-thread form has 32 warps,
  one output channel per warp (gate then up), same 64-row tile, SLM metadata
  and silu/quant epilogue.  The 35B shape (K 2048, n_ff 512) moves
  128 WGs x 16 warps = 2048 warps to 128 x 32 = 4096 warps (50% -> full
  occupancy on the A770's 4096-warp model) and halves each warp's serial row
  chain.  Bit-identical per-row loop/reduction, verified at both widths in
  `test_kernel_units_moe2` (map/null-h/up and tails, `bit-exact`), and by
  unchanged stream hashes.  Only the geometry/template differs; no rounding
  change.
* **Exact embed grid when the host knows the token count**
  (`embed_launch(..., max_rows)`, backend `embed` optional `max_rows`,
  qwen4exp passes `n_tok`).  Decode launches `1*n_sb` = 8 work-groups instead
  of the graph-safe fixed `kMaxB*kMaxT*n_sb` = 8192 (prefill launches exactly
  `n_tok*n_sb`); `max_rows == 0` preserves the fixed grid for generic
  graph-recorded callers.  Neutral in time (18.0/18.3 vs 18.0/18.3 at the
  decode; no hash change), ships as exact work removal and covers the
  embed stage in `embed_stage.cpp`.

Occupancy audit of the rest of the scope (35B decode):

| kernel | grid / resident warps | conclusion |
|---|---|---|
| fused gate/up (u4/cb4) | 128 WGs x 16 warps -> 128 x 32 | changed, -0.3..-0.6 ms |
| down tail Q5_K/Q6_K hoist | 512 WGs x 256 threads = 4096 warps | already 100%; ~0.8 ms vs 0.7 ms floor |
| shared down dn16 (K=512) | 128 WGs x 512 (RB16) = 2048 warps | lane-split exact (earlier probe 8.30 -> 8.08 us, 2.6%); kernel launch/floor dominates |
| router logits decode | 256 WGs x 1 warp = 256 warps (6%) | bit-exact warp increase requires changing the fixed 32-lane chain; packed BF16 below rejects |
| router softmax+shared gate/up | 1 WG + 64 WGs x 8 warps | shared work hidden under the single-WG rank scan |
| LM head split | 124160 rows/half per card, full occupancy | ~254 MB/half in 0.75-0.8 ms ~339 GB/s of 376 GB/s measured peak |
| PLE gate/norm | 4 WGs; WG256/512/1024 tried | neutral, reverted |
| PLE BF16 GEMV | 640 WGs x 8 warps, 40 MB | SLM x-staging neutral; transposed layout aborted (see rejects) |
| embed | 8192 -> 8 WGs decode | exact work reduction, neutral |

Rejected / neutral in the scope (all bit-exact except the corrupted-cell test):

* **Packed BF16 router rows (`PF_Q4_ROUTER_BF16`)**: the GGUF f32
  `ffn_gate_inp` is BF16-exact for all experts e>0 on 40/40 layers (40.0 MiB
  packed, ~1 MB/layer; only expert 0 has a few low mantissa bits, which keep
  the f32 path).  Verified bit-identical, but depth512 graph decode was
  18.3/18.7 vs 17.9/18.2 ms/token (**+0.4 ms**, slower): the router GEMV is
  latency/instruction-bound at 256 warps and the 2-byte lane load plus
  bf16->f32 shift per element costs more than the halved bytes.  Reverted.
* **Fused gate/up ILP2** (preload both `ng=64` groups into registers before
  the two 8-dp4a terms): 18.6/18.9 vs 17.9/18.2 ms/token (register pressure,
  +0.7 ms); reverted.
* **Fused gate/up at 1024** is the only WG change that won; `moe_down_tail`
  and dn16 were already full/lane-split, and 1024-thread WG on shapes whose
  rows-per-warp barely drops (router softmax, gated PLE) was neutral/slower.
* **PLE gate/norm WG512/WG1024** (`PF_Q4_PLE_WG`): 17.9/18.3 and 18.0/18.3 vs
  17.9/18.2 at default WG256; neutral, reverted.
* **PLE X-SLM** (stage x once per 16-row WG): 18.0/18.3 vs 17.9/18.2,
  neutral; transposed BF16 superblock layout (`PF_Q4_PLE_LAYOUT`) aborted at
  setup (a single 40 MB pageable host->device copy in the transposed path
  raised `DEVICE_LOST`; not shipped).
* **Persistent GEMV for the LM head** (`PF_Q4_GEMV_PERSIST_MAX=1e6`):
  18.0/18.3 vs 17.9/18.2, neutral (head already bandwidth-bound; persistent
  saves activation re-quantization only); reverted.
* **Shared-down fusion at the FFN tail** (`PF_Q4_FUSE_SHDN=1`): 17.9/18.2-18.3
  vs 18.0/18.3 mean identical; remains off.
* **Router softmax / shared gate+up WG experiments** and **router logits
  prefetch/loader**: round-10 rejects stand unchanged.

Tests: `test_dev_profile` (A770 pin `moe.gu_siluq_wg=1024`, Iris Xe/Arc 140V
512), `test_model_profile`, `test_arch_ops` OK; `test_kernel_units_moe2` all
units OK including `moe_u4_gateup_siluq_launch` at both WG512 and WG1024
(bit-exact, map/null-h); `test_forward` 35B OK; `test_decode_vs_prefill` 8/8
length cases OK (splits, hash-relevant margins 3.4-11.9); `test_sched` 20-row
decode 20/20 rows moved, 4-seq prefill oracle 2/4 byte-identical
(pre-existing qwen4exp scheduler behaviour, sections 1-5 pass);
`check_arch_boundaries.py` OK; `check_kernel_coverage.py` 244/244 declared
kernels unit-tested with only the pre-existing stale
`qsa_pool_store_launch` row failing.  `test_gpu_stages`/`test_gpu_vs_ref`
remain unrunnable with the 35B-only model (absent 0.8B model; `cpu_ref` has
no qwen4exp HC/PLE/QSA forward); embed correctness is exercised by the
bit-identical decode/prefill streams and `test_forward`/`test_decode_vs_prefill`.
## 18. qwen4exp round-12 — cooperative HC sublayer mega-kernel (2026-12-20)

2x Arc A770 16 GB, AOT Release `acm-g10`, oneDNN 2026.1, model
`Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`, layer map
`0-19:gpu.0,20-39:gpu.1`, env `PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0`,
`bench_tg <gguf> {512,1024} 32 2`, one process/cell, quiet box under
`flock /tmp/kilo_gpu.lock`.  All cells bit-exact: depth512
`d9dad41601e82183`, depth1024 `0d2b24dad5e83d3f` (in-process STABLE).

| cell | old (`PF_Q4_HC_COOP=0`) best / mean ms/tok | new (default) best / mean | hash |
|---|---:|---:|---|
| depth 512 direct | 17.9 / 18.0 | 17.9 / 18.0 | `d9dad41601e82183` |
| depth 512 graph=1 | 17.5 / 17.8 | 17.4 / 17.8 | `d9dad41601e82183` |
| depth 1024 direct | 17.9 / 18.2 | 18.1 / 18.2 | `0d2b24dad5e83d3f` |
| depth 1024 graph=1 | 17.5 / 18.1 | 17.6 / 18.2 | `0d2b24dad5e83d3f` |

Shipped (`shape.hc_coop_wgs=32`, `decode.hc_coop=1`,
`decode.hc_coop_combine=1` on the A770 only; `PF_Q4_HC_COOP`,
`PF_Q4_HC_COOP_COMBINE`, `PF_Q4_HC_COOP_WGS` override; 0 on Iris Xe /
Arc 140V / unknown profile):

* **One persistent 32 x 1024 cooperative kernel per HC sublayer**
  (`q4_hc_sublayer_coop_launch`): the old path runs three launches per
  sublayer (combine+norm+quant 4 WGs, down+silu 32 WGs, up+mix+inject
  130 x 512), 3 x 80 = 240 HC launches/token on the 35B.  The new kernel runs
  all three phases in a grid of 32 work-groups of 1024 threads (one full Xe
  core each, all resident) with device-scope grid barriers after phase A
  (combine+norm+quant, WGs 0..3, the exact `fixed<1024,2048,4>` arithmetic)
  and phase B (distributed-exact down, 8 rows/WG, same runtime `N>>5` trip
  count).  Phase C (up+mix+inject) has no trailing grid barrier: two work-
  groups carry the inject projection, 16 warps each = two rows x 8 warps per
  row, reducing into the WG-local `red[32]` after a local barrier; their other
  16 warps plus the other 30 WGs carry the 2048 mix channels (8 channels per
  inject WG, then 68 channels for 22 mix WGs and 67 for 8).  The channel
  scales stage into `sw_s[lane][cl]` with stride 70 halfwords (bank-conflict-
  free) and `lo` is quantized once per WG.
* **Launch/forward plumbing**: `hc_combine` defers its combine+norm+quant to
  the following `hc_mix` (same-device, non-PLE, same phase) into one
  `do_combine=true` kernel; the 3 boundary sublayers (sequence start, PLE,
  device switch) keep the existing path or flush the deferred combine with the
  old launcher.  `hc_q_ready` is cleared on consumption.  The pending state is
  local to one `q4_forward`, and the barrier state is one 64-uint32 slot per
  (layer, sublayer) zeroed in `q4_alloc` (80 slots = 20 KiB/card); the kernel
  owns it across launches and graph replay (count returns to 0, generation is
  monotonic, count/gen on separate 128-byte cache lines).
* **Launch count**: 77 of 80 sublayers become one cooperative kernel; hctime
  records `coop=77`, `norm=3`, `mix=3`, `comb=3` (plus the fallback down
  kernels) versus `mix=80`, `comb=80`, `norm=3` + down in the old path; 240
  HC launches/token drop to ~86-89.  The host CPU launch saving offsets the
  small device overhead in direct mode; graph best/mean are neutral within
  run noise (-0.1 ms best at d512, +0.1 ms best at d1024).
* **Gates/fallbacks**: geometry hc=4, n_embd=2048, lowr=256, iK=8192, iN=4,
  WG1024, `hcdn_dist` and `hc_combine_quant` (HC_PREQ) enabled, `PF_Q4_HCN_WG`
  ==1024, mode 0 / n_tok 1 / dense_dnnl_dec, not CPU, not `PF_Q4_FUSE_HCD`
  (that legacy fuse gets precedence), and fuse_hcn/silu/hcm/hcfuse all on.
  `PF_Q4_HC_INJ_F32` selects the Q8 preconverted (kind 3) or raw (kind 0)
  inject; F32 inject kinds 1/2 also implemented.  Prefill, CPU and other
  profiles stay on the existing three-launch path.

Explored/rejected in this scope:

* **First version: one inject warp per WG** (warp0 of all 32 WGs computed one
  inject slice, mix warps 1..31 looped 64 channels, global scratch + final
  grid barrier): end-to-end depth512 direct 18.9/19.1 vs 17.8/18.0, graph
  18.7/19.1 vs 17.4/17.8; hctime coop 77 us/call.  The cold 128 KiB FP32 +
  32 KiB x inject stream spread as one latency-bound warp per core became the
  phase tail (realistic lab: inject-only 14.2 us and both 20.5 us vs existing
  up 15.5 us); the sw_s stride-64 layout also put all 32 lanes on one SLM
  bank and was replaced by stride 70.  Concentrating inject on two WGs (16
  warps each) with 8-12 mix channels and removing the trailing barrier fixed
  the tail; this is the shipped form.
* **Down+up only (`PF_Q4_HC_COOP_COMBINE=0`)**: depth512 direct 18.1/18.3,
  graph 17.7/18.1 vs full-fusion 17.7/17.9, 17.5/17.9 in the same 12-channel
  build; keeping the extra combine launch loses to folding it into the
  pending hc_mix.
* **8 vs 12 mix channels on the inject WGs**: 12 (final quiet cells
  17.8/18.0 direct, 17.5/17.9 graph with the separated barrier lines), 8
  (17.9/18.0, 17.4/17.8); byte balance 64 KiB inject + 8 KiB mix vs 67-68
  KiB mix keeps 8.
* **`grf_size<128>` kernel property** on the cooperative kernel: 43.33 vs
  43.27 us/sublayer in the isolated lab, neutral; not shipped.
* **Phase C ILP2** (preload two channels' weights per subgroup): 17.6-17.9
  vs 15.2-15.3 us in the lab, register pressure; not shipped.
* **Count/gen on one cache line vs two + `global_space` vs
  `global_and_local` barrier fence**: both kept at the two-line/global-only
  form (safe for global phase data; local SLM never crosses a grid barrier),
  end-to-end cost neutral (~0.1 ms) within the box's run-to-run drift.
* **Lab measurements of the cooperative kernel**: 3 grid barriers add
  ~4.4 us to an otherwise empty 32 x 1024 kernel; phase C loop-of-two-channels
  costs ~1 us vs a one-channel-per-warp two-wave grid (inherent because the
  persistent grid cannot exceed the 32 resident WGs), and the phase A wait
  makes 28 idle WGs spin on the generation line (backoff multiply chain
  keeps poll traffic low).  This is why the fusion is time-neutral rather
  than a throughput win.

Tests: `test_kernel_units` all units OK including `q4_hc_sublayer_coop`
(all four inject kinds, gate non-null, `do_combine` on/off, repeated launches
on one slot, max|diff|=0 bit-exact); `test_dev_profile` OK (A770
`hc_coop_wgs=32, hc_coop=1, hc_coop_combine=1`; Iris Xe/Arc 140V/unknown 0);
`test_model_profile` OK; `test_arch_ops` OK; `test_forward` 35B OK;
`test_q4_graph` 35B depth128 max|diff|=0, 8/8 steps; `test_decode_vs_prefill`
35B all 8 length cases OK; `test_sched` 20/20 decode rows moved, logprobs/
cancel/ignore_eos OK, prefill oracle 2/4 byte-identical and `same==nseq`
FAIL identical with `PF_Q4_HC_COOP=0` (pre-existing qwen4exp scheduler
behaviour, same as round-11); `ci/check_arch_boundaries.py` OK;
`ci/check_kernel_coverage.py` 245/245 declared kernels unit-tested, only the
pre-existing stale `qsa_pool_store_launch` map row failing.

## 17. qwen4exp round-12 — GDN/attention launch-fusion audit (2026-12-20)

Setup: same box/build/model as §16 (2x Arc A770 16 GB, AOT Release,
`-DDNNL_ROOT=/opt/intel/oneapi/dnnl/2026.1`, model
`Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`, layer map
`0-19:gpu.0,20-39:gpu.1`, `PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0`,
one process per cell under `flock /tmp/kilo_gpu.lock`).  Sibling builds made
the box load vary from 1 to >100 during this round; the isolated off/on cells
below are same-process/same-binary, and the end-to-end A/B hash is unchanged
everywhere (`d9dad41601e82183` at depth 512).

### 17.1 GDN mega-kernel (bit-exact, opt-in, default off)

`q4_gdn_mega_launch` / `q4_gdn_recur_gn_launch` (`src/backend/gpu/kernels/
q4_mixer.cpp`) fuse the per-layer GDN decode chain — stage A
qkv/wgate/beta/alpha grouped-int8 GEMV + causal-conv epilogue, stage B
single-token recurrence, stage C gated_norm + per-32 quant + ssm_out GEMV —
into one persistent kernel with a self-resetting device-wide
`{count,generation}` barrier (`q4_bufs::gdn_bar`, zeroed once at alloc).
The recurrence keeps the float4 C-row arithmetic; phase C keeps the runtime
`ng` weight-loop bound (constexpr `ng` is the known 1-ULP FMA-contraction
trap).  Stage A uses a flat row space (`qkv|gate|beta|alpha`, 12352 rows)
and phase B computes beta/g coeffs from the written ALPHA/BETA rows, so all
three grid shapes are bit-identical to the three-launch path:
`test_kernel_units_native` `q4_gdn_mega` / `q4_gdn_recur_gn` compare qkv,
gate, beta, alpha, conv_out, conv_state, pre_bt/pre_g, attn, state,
out and the prefix-cache snapshot with `max|diff|=0`.

A770 resident-grid probe (standalone, 6 KB SLM/WG, 1000 barrier loops):
64 WG x 1024 and 128 WG x 1024 complete (all WG resident), 80+ WG x 1024
hangs, and 192/256 WG x 256 hangs even with 1 KB SLM — the resident
work-group ceiling is ~128 WGs, not a thread-count limit.  (`probe_seq`:
three empty 1024-thread kernels 16.4 us vs one 4.3 us; three grid barriers
in one kernel 6.1 us, i.e. ~0.6 us/barrier at 64 WGs.)  A grid larger than
the resident count deadlocks the barrier, so the launcher is profile/env
gated and any out-of-range grid falls back.

Isolated 35B-geometry library probe (weights > L2, 60–100 reps, one process
per shape; µs/layer; reference = the three separate launches):

| shape | ref 3-launch | mega | recur+gn only |
|---|---:|---:|---:|
| conv only / gdn only / gn only (separate) | 77.4 / 19.3 / 32.9 (sum 129.6) | — | — |
| 64 WG x 1024, RB 32 (C=2) | 129.0 | 130.1 (**+1.1**) | 54.1 vs 52.2 (+1.9) |
| 128 WG x 512, RB 16 (C=2) | 129.7 | 139.7 (**+10.2**) | 59.4 vs 52.2 (+7.2) |
| 128 WG x 1024, RB 32 (C=1, `..._WGS=129`) | 129.6 | 130.15 (**+0.65**) | 52.3 vs 52.2 (+0.1) |

The separate-kernel stream sum equals the measured 3-launch sequence within
noise: back-to-back kernels hide the ~4 us launch floor behind the previous
kernel's work, so fusion saves no inter-kernel gap.  It only trades the
barrier cost against the lower occupancy of the fused grid; 64 WG (C=2
recurrence + 2 barriers) and 128 WG x 1024 (C=1 but full-occupancy grid,
one compiler register step from a barrier deadlock) both land at
neutral-to-slightly-slower.

End-to-end depth-512 A/B (`bench_tg 512 32 3`, same binary, hash unchanged):

| cell | off best/mean ms/tok | mega 64 WG best/mean | mega 129 (128 WG) best/mean |
|---|---:|---:|---:|
| direct | 17.8 / 17.9 | 17.7 / 17.9 | 17.7 / 17.8 |
| graph | 17.6 / 17.8 | 17.7 / 17.9 | 17.8 / 17.9 |

(All within the ±0.1 ms rep noise; the later loaded-box reps-5 run measured
direct 32–38 ms/tok with the same hash and mega 0.1–0.2 ms slower in graph,
confirming there is no win to enable.)  **Shipped opt-in only**: profile
fields `decode.gdn_mega = 0` and `decode.gdn_mega_wgs = 64` on the A770 (the
other two profiles and the unknown-profile copy are 0/0), env
`PF_Q4_GDN_MEGA=1` enables, `PF_Q4_GDN_MEGA_MODE`
(1 = full 3-stage, 2 = recurrence + gated_norm/ssm_out only),
`PF_Q4_GDN_MEGA_WGS` (64 / 128 / 129) selects the grid.  Launch count when
enabled: GDN 3 -> 1 per layer (60 launches/token saved across 30 layers; two
device barriers).

Rejected/deadlock-risk in the GDN path: 256 WG x 256 (C=2 at 256x256 is
20.5 us only 1.2 us slower than C=1, but 256 WGs exceed the ~128 resident WG
ceiling and deadlock the barrier), 128 WG x 512 (barrier completes, RB=16
gated-norm doubles the per-warp head loop and costs +7 us/layer), 128 WG x
1024 with only 64 active stage-A WGs (the 64 idle WGs at the barrier plus
half-core packing cost +39 us/layer), and persistent conv slots 96/128
(isolated conv 79.4 -> 80.3 us; end-to-end best 17.6/17.8 vs 17.7/17.9 is
noise).

### 17.2 Attention: no barrier fusion shipped

The same barrier-overhead result bounds the attention mixer (10 layers):
`qk_norm_rope` ~15.9 us, `attn core + combine` ~50 us (nsp 48 at d512), `wo`
~30.7 us — the separate launches already stream back-to-back, so a
grid-barrier fusion of qk_norm_rope + core + combine (+ wo) can at best
recover a ~0.6 us barrier per boundary and can only lose on occupancy
parity: the core's 768 one-warp WGs and the combine's 64x1024 grid do not
share a WG shape, and the combine staged tile already needs 14.3 KB SLM
(merging leaves ~18.6 KB/WG, cutting WG residency).  The round-11 rejection
of simple combine+wo fusion (slower) stands; an SLM-only per-head
core+combine staging (48 x 258 floats = 49.5 KB) exceeds the A770 48 KB SLM
budget.  Recomputing Q norm/RoPE inside every attention split (48x) to drop
the Q part of `qk_norm_rope` would change the norm reduction partition and
is not bit-exact; it was not shipped.  No attention fusion is enabled; nsp
stays on the measured round-11 schedule (no nsp change is bit-exact).

### 17.3 Tests / coverage

`test_dev_profile` (profile fields pinned), `test_arch_ops`,
`test_model_profile`, `test_kernel_units_native` (all units OK including
`q4_gdn_mega` / `q4_gdn_recur_gn` max|diff|=0 and the out-of-scope decline),
`check_arch_boundaries.py` clean, `check_kernel_coverage.py` 246/246
declared kernels unit-tested with only the pre-existing stale
`qsa_pool_store_launch` row failing.  Default (mega off) streams hash
unchanged at depth 512 direct and graph.

## 18. qwen4exp round-12 — launch audit + fused router/shared and PLE epilogue/persistent BF16 GEMV (2026-12-20)

2x Arc A770 16 GB, AOT Release `acm-g10`, oneDNN 2026.1, model
`Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`, layer map
`0-19:gpu.0,20-39:gpu.1`, env `PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0`,
`bench_tg <gguf> {512,1024} 32 2`, one process/cell, `flock /tmp/kilo_gpu.lock`.
All cells bit-exact: depth512 `d9dad41601e82183`, depth1024 `0d2b24dad5e83d3f`.

**Fresh launch audit (merged round-11 tree, UR tracing layer on a direct
`benchtg` `ntok=1 - ntok=0` pair, depth 8, one token of decode):** 596
kernel launches/token.  Scope-owned launches were 3/layer for the router and
shared expert (120): router logits (321 WGs x 32 threads = 321 warps, one
warp per expert + 64 1-warp quant WGs + 1 gate warp), router softmax/top-k/CSR
(WG0 + 64 shared gate/up WGs x 256 threads), and the shared-down fast GEMV
launch (64 WGs x 1024).  PLE was 4 launches on layer 1 (3 epilogue launches:
gate, gated-norm, conv-residual + the BF16 key/value GEMV).  The rest was
sibling HC/GDN/attention/embed plus the routed gate/up (40: 24 u4 bank + 8
cb4 + 8 Q5_K raw grouped) and routed down/tail (40: 32 Q5_K + 8 Q6_K hoist)
launches, and the LM-head small tail.

Scope audit:

| stage (old default) | grid / resident warps | old device / timeline |
|---|---|---|
| router logits + quant + gate | 321 WGs x 32 threads = 321 warps (7.8% of 4096) | ~17-20 us/layer (~0.7-0.8 ms/token) |
| router selection + shared gate/up | 1 selection WG (8 warps) + 64 WGs x 256 (512 warps, hidden) | ~18.8 us/layer (~0.75 ms/token; selection serial, shared work hidden) |
| shared down (fast grouped-int8) | 64 WGs x 1024 = 2048 warps (50%) | ~8.3 us/layer (~0.33 ms/token), separate launch |
| PLE BF16 key/value GEMV | 640 WGs x 256 = 5120 warps (1.25 waves), 42 MB | 0.240 ms/layer-1 probe |
| PLE epilogue (gate/norm/conv) | 4 WGs x 256 + range conv, 3 launches | 36.2 us/layer-1 probe |
| LM head split | 124160 rows/half per card, full occupancy | ~0.75-0.8 ms/token, ~339 GB/s of 376 GB/s peak |
| head small tail (HC norm/mix/silu) | 256-1024 threads | <0.04 ms/token |

**Shipped:**

* **Two-launch router/shared decode fusion** (`decode.router_fuse`, A770 1 /
  Iris Xe & Arc 140V 0, env `PF_Q4_ROUTER_FUSE`; bit-exact).  Launch 1
  (`moe_router_logits_shared_decode<RT>`, 105 WGs x 256 = 840 warps) runs
  router logits (one 32-lane sub-group per expert), the 64 activation-quant
  groups, the shared gate dot and the shared-expert gate/up GEMV concurrently.
  Launch 2 (`moe_router_softmax_topk_shdown<256>`, 129 WGs x 256 = 1032 warps)
  runs the exact 256-thread selection WG0 while 128 work-groups compute the
  shared-expert down projection (2 rows/warp), hiding it under selection.  No
  grid barrier or cooperative launch is used: a kernel boundary is the only
  ordering needed (launch 1 produces logits and A.sh; launch 2 consumes them).
  Every kernel body copies the old arithmetic/reduction/accumulation order:
  `test_moe_kernels` `router_fused` compares logits, ids, wts, CSR, quant and
  shared gate/up/down bit-for-bit (`bad=0`) against the three-launch path.
  Decode launches/token 596 -> 554 (-42: 40 router launch + 2 PLE epilogue);
  final same-session A/B old (`PF_Q4_ROUTER_FUSE=0 PF_Q4_PLE_FUSE=0
  PF_Q4_PLE_GEMV_WGS=0`) vs default (best/mean, hashes unchanged):
  depth-512 direct 17.8/17.9 -> 17.4/17.5, graph 17.4/17.8 -> 17.2/17.5;
  depth-1024 direct 18.0/18.1 -> 17.6/17.8, graph 17.6/18.2 -> 17.3/17.8
  ms/token.  Router-only at depth-1024 direct measured 17.6/17.9 (i.e. the
  router fusion carries most of the 0.3-0.4 ms; the PLE pieces are ~0.0-0.1).
* **Persistent BF16 PLE projection grid** (`decode.ple_gemv_wgs`: A770 512,
  Iris Xe/Arc 140V 0; env `PF_Q4_PLE_GEMV_WGS`, 0 disables).  The old
  640-WG grid is 1.25 waves at the 35B shape; the persistent grid loops rows
  over 512 WGs with the same lane/r-order and reduction tree.  Probe 0.240 ->
  0.201 ms (-16%); `test_q4_ple` runs env 0 vs 1 bit-identical (`pers=0
  max|diff|=0`).  End-to-end contribution is ~0.02 ms/token (within the table
  deltas above).
* **Fused n_tok==1 PLE epilogue** (`decode.ple_fuse`, A770 1 / others 0, env
  `PF_Q4_PLE_FUSE`; bit-exact).  One 256-thread work-group per stream runs
  gate -> gated-norm -> conv-residual in order with the current token's
  gated/normed rows in SLM, saving two launches and host-USM reads.
  `test_q4_ple` `q4_ple_apply_fused` compares gate/gated/normed/residual
  bit-for-bit (`bad=0`).  Isolated device probe 36.2 -> 40.1 us (the single WG
  serialises the 8 channels/thread conv), so end-to-end is neutral; kept for
  the two eliminated launches and CPU work removal.

**Rejected/explored (not shipped):** single cooperative launch merging the two
router/shared launches with a software grid barrier (would need guaranteed
co-residency of >=129 256-thread WGs and wider selection barriers; the two-
launch split already removes 40 launches/layer-group without that risk);
split-K router logits (changes the fixed 32-lane K chain / fp order, not
bit-exact; round-10/11 prefetch/loader/tile experiments were neutral/rejected);
head small-kernel fusion (HC norm + silu + mix are <0.04 ms total and the
split head is at bandwidth peak); split-K/M-bucket variants not retried.

Tests: `test_dev_profile` pins `decode.router_fuse`, `decode.ple_fuse` and
`decode.ple_gemv_wgs` on all three profiles (+ unknown); `test_model_profile`
and `test_arch_ops` OK; `test_q4_ple` (fused bit-exact + persistent env 0/1
bit-exact `pers=0 max|diff|=0`); `test_moe_kernels` `router_fused`
bit-identical (logits/ids/wts/CSR/quant/sh gate+up/sh down) and `router_shared`
OK; `test_forward` 35B OK; `test_q4_graph` 35B map `0-16:gpu.0,17-39:gpu.1`
depth128 `max|diff|=0 mismatches=0 top1=8/8` (3 graph phases);
`test_decode_vs_prefill` 35B map `0-19/20-39` all 8 length cases OK (margins
3.4-11.9); `test_sched` 20/20 decode rows moved and the same pre-existing
2/4 four-sequence prefill-oracle result as round-11; boundaries clean;
coverage 245/245 declared kernels unit-tested with only the pre-existing stale
`qsa_pool_store_launch` row.

## Round 13 — qwen4exp 35B MTP verify forward (2x A770 AOT acm-g10, oneDNN 2026.1, 2026-12-20)

Harness: `dev/bench_mtp2` (prompt ~40 tokens, `ntok 128`, max_seq 4096, max_slots 1,
engram_ram_mb 65536, prefix_cache 0), layer map `0-19:gpu.0,20-39:gpu.1`,
external sidecar `mtp-Qwen4-35B-A3B-Q8_0.gguf`, standard env
`PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0 PF_Q4_MTP_DRAFT=1
PF_Q4_MTP_DRAFT_FILE=<sidecar> PF_Q4_MTP_K=4 PF_Q4_NOQSA=1`.
The verify is dense, 5-token (`k=4`) `q4_forward(2, 5, false)` per cycle; the
head loop (`q4_mtp_verify`) is the sibling's scope and still measures ~7.2 ms.

**Before -> after (same prompt/config):** plain `generate_plain` 19.27 -> 19.18
ms/token (hash `b81255ce6aac3cc4`); MTP k=4 68.58 -> **24.81 ms/token**
(cycles 39, mean_acc 2.36, hash `ac94f1c42d3e564e`); `[q4mtp] VTIME` verify
forward 70.1 -> **36.0 ms** (steady 36.0-39.1; depth~40), **36.3 ms** at depth
520 (`BENCH_REP=13`).  Verify forward vs n (`PF_Q4_MTP_VBENCH`):
n=2 27.43, n=3 30.39, n=5 36.00, n=7 41.79 ms (n=9 fails in the pre-existing
8-token verify buffer allocation in `mtp.cpp` init, not in the forward).
End-to-end MTP k=1/2/4/6: 27.64/26.65/24.81/30.17 ms/token, cycles 74/58/39/40,
mean_acc 0.72/1.21/2.36/2.17; hashes `0bf954dc068e8bda`/`7b0e701d3d0d3638`/
`ac94f1c42d3e564e`/`b9044ebd5f806883`.  Selftest (`PF_Q4_MTP_SELFTEST=1`, 32
tokens) first diverges at the same near tie for all k: idx 19, margins
0.307/0.374/0.418/0.440 (< 2; near-tie allowed), stream 19/19/26/19/32.

**Where the 70 ms went and what changed**

`PF_Q4_PHASE` breakdown at n=5 before (ms across 40 layers; phase waits add
~4 ms): HC lo 6.9, HC up 2.3, HC mix 3.7, HC silu 0.7, HC comb 1.2, GDN 9.9
(gemv 4.2, core 3.6, gn 0.6, out 1.7), attention 3.0, PLE 1.4, FFN routed +
router + shared ~19 (oneDNN `jit:gemm:any` M=5 penalty + expert pair reads).
After: HC lo 2.4, HC up 2.3, HC mix 1.3, HC silu 0, GDN ~9.8, attention ~2.9
(depth 520: split schedule saves ~5.7 ms vs nsp=1), PLE ~0.5, FFN routed
gu+dn ~10.8 (HOT_TIME quiet box; shared ~4).

* Verify dense GEMVs quantize with `do_split=true`, so `gemm()` takes the
  batched native `nat_gemm` fmt3 kernel (weights read once for all M rows;
  weights/activations same grouped-int8 store).  GDN and attention projections
  use `gemv_many` (one activation quantize for the group); shared gate/up/down
  do the same split view.
* New `q4_hc_down_quant_rows_launch` (K=8192, N=256, M=2..9): one 256-thread
  work-group per output column, one thread per 32-value group, weight row read
  once for all M, dp4a tree identical to the M=1 distributed kernel, fused
  post-silu.  Saved ~6.5 ms of the 70 (HC lo+kernel), unit-tested M2/M5/M9
  (`max|diff|` 1.3-1.7e-5 vs scalar, size checked) plus geometry decline.
* HC inject uses the preconverted exact F32 Q8_0 plane (`hc_inject_f32`,
  already built for decode) with the existing fused inject+mix kernel; HC mix
  3.7 -> 1.3 ms.  PLE uses the existing device epilogue (no b.res D2H/H2D);
  1.4 -> ~0.5 ms.
* Attention verify allocates from the decode `partials_dec` ring and is no
  longer capped at the 2-split prefill ceiling: splits = max(4, ceil(keys/32)),
  capped by `pdec_rows*dec_splits/n_tok` (env `PF_Q4_MTP_ATTN_NSP`).  Depth
  520 VBENCH: nsp1 41.88, nsp4 37.35, nsp8 36.61, nsp16 36.32, nsp32 36.40,
  auto 36.20 ms.
* Router: single-work-group CSR build for verify (was 4 launches), and the
  per-layer host `qd.wait()` after the router is skipped for full-resident
  layers unless `hist_on`/`hot_cal` actually read ids on the host.
* `q4_mtp_verify` calls `q4_forward(2, n, false)`: the per-row head below runs
  HC norm/down/up/mix + LM head itself, so the forward's final last-row head
  was dead work (~2 ms).  The forward now performs the split-map residual
  handoff to device 0 before the `!with_head` return (the verify head reads
  device 0's residual), guarded out of recorded phases.
* GDN/conv/gated_norm verify grids use the actual n tokens instead of
  `kMaxT=32` rows (conv_l2, gated_norm); the last token's per-token GDN state
  snapshot is skipped (rollback never restores an all-accept state).

**Rejected (measured, removed):** `i8_grp_gemv_rows_multi_launch` (one warp per
output row) for narrow verify GEMMs: N=256 HC-down regressed ~2.4 ms (5x
activation L2 traffic) and N=512 was neutral within noise; shared-down grouped
rows_multi neutral; `PF_Q4_INJECT4` for the 5-token inject slower; attention
nsp16 fixed changed the end-to-end stream/acceptance so only the depth schedule
is default.

Tests: `test_kernel_units` all OK including `q4_hc_down_rows M2/M5/M9` and
`geom`; `ci/check_kernel_coverage.py` 249/249 declared kernels unit-tested with
only the pre-existing stale `qsa_pool_store_launch` row; `check_arch_boundaries`
clean; `PF_Q4_MTP_SELFTEST` k=1/2/4/6 as above; `PF_Q4_MTP_STATECMP` values identical
across `PF_Q4_PLE_VERIFY=0`, `PF_Q4_MTP_ATTN_NSP=1` and `PF_NAT=0` (the nonzero
mode2-vs-mode0 state diff is pre-existing, not affected by these knobs).
## 19. qwen4exp MTP draft — cached sidecar GPU state + split head + Q8 MoE decode (2026-12-20)

2x Arc A770 16 GB, AOT Release `acm-g10`, oneDNN 2026.1, model
`Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`, Q8_0 sidecar
`mtp-Qwen4-35B-A3B-Q8_0.gguf`, layer map `0-16:gpu.0,17-39:gpu.1`, env
`PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0 PF_Q4_MTP_DRAFT=1
PF_Q4_MTP_DRAFT_FILE=<sidecar> PF_Q4_NOQSA=1 PF_Q4_MTP_TIME=1`, harness `dev/bench_mtp2.cpp` (token-hash variant for
the same cells).  One process per prompt sequence; the box was shared (load
avg 15-22), so absolute ms/token moves between runs; the draft-step and init
numbers below are per-step/inside-process and were stable.  Plain greedy p0
32 tokens in the same cells was 31.9 ms/token (1020.8 ms incl. no MTP init).

**Cold/warm draft init (35B, Q8_0 sidecar, ~1.40 GiB device state):**

| phase | before this change | after |
|---|---:|---:|
| first request, old 28 serialized pageable H2D copies | 0.40-0.95 s warm page cache (4.2 s cold-disk cell in the baseline report) | — |
| first request, two-8-MiB pinned staging ring + one final wait | — | **173-186 ms** (first 32/128 cells; `167-451 ms` under shared load) |
| second request same process (cached state, KV ring reset) | 0.39-0.40 s re-upload every `generate_spec` | **0.04-0.05 ms** (`[q4mtp] reusing cached GPU draft ... 1400.3 MiB`) |

The cache is per engine in `qwen4exp_state::q4_mtp_gpu`, keyed by sidecar path
| geometry | device | cap.  It keeps weights, scratch, identity KV tables/slot
map and the verify snapshot buffers; acquire zeroes the mutable f16 KV ring,
`seg_used`, and snapshot metadata.  A key change frees the old state first, an
init exception frees partial allocations and falls back to plain decode
(`[q4mtp] GPU draft init failed ...`), and `q4_destroy` calls
`q4_mtp_gpu_cache_free` before the queues die.  Every allocation is added to
`dev_used_bytes_` and subtracted on free (the `freeing GPU draft state ...
1400.3 MiB` teardown line).  `PF_Q4_MTP_CACHE=0` keeps the old per-call
allocate/free with the same output hash (32-token k=4 hash
`0a8c25cfff9adc97`).

**Draft step (per token of the k-step draft loop):** phase attribution uses
`PF_Q4_MTP_GPU_PROF` (adds queue waits at each boundary, so it reads ~0.1-0.2
ms above the unprofiled mean; see the log format in `mtp.cpp`).  The old
profiled step was ~3.3 ms/token: head 1.41-1.56, routed MoE 0.55, HC
mix+head/cross-device 0.47-0.52, attention+wo 0.26, eh_proj 0.18-0.21, HC
attn 0.13-0.14, HC ffn 0.13, host input 0.03.  After the changes:

| draft sub-phase | old profiled | new profiled |
|---|---:|---:|
| LM head (split, 2 cards, partial argmax) | 1.41-1.56 | **0.79-0.82** (half-row 270 MB / ~376 GB/s floor ≈ 0.72) |
| routed MoE total (router / CSR build / gate+up / down / reduce / shared) | 0.55 | **~0.42** (0.04 / 0.04 / 0.08-0.09 / 0.10 / 0.02 / 0.13-0.14) |
| HC attention mixer | 0.13-0.14 | 0.11-0.13 |
| attention + wo + combine | 0.24-0.26 | 0.24-0.25 |
| HC FFN mixer | 0.13 | 0.13 |
| `eh_proj` (4 streams, fused multi-segment launch) | 0.18-0.21 | **0.11-0.15** |
| HC head + cross-device staging + async residual D2H | 0.47-0.52 | **0.11-0.13** |
| host input dequant/norm/cat + copy | 0.03-0.05 | 0.03-0.05 |

Unprofiled cycle averages in the 128-token sweep were **1.86-1.94 ms/draft
step** for k=1..6 (baseline report 12.6 ms / 4 = 3.15 ms/step; old local
profiler ~3.25).  The draft head is now at its bandwidth floor on one card and
the split is bit-identical to the full head (same `i8_grp_quant_gemv_fast_launch`
per-row arithmetic, same strict-`>`/lowest-index combine as the trunk decode
split); it reuses the existing `policy.head_split` setup and buffers, so no new
device-profile field was needed.

Shipped changes (all A/B-able, default on where noted):

* **Pinned-staged weight upload + cross-request cache** (`PF_Q4_MTP_CACHE`,
  default 1; `PF_Q4_MTP_TIME` logs init/reuse/free).
* **Draft LM head split across both cards** (`PF_Q4_MTP_HEAD_SPLIT`, default 1,
  gated on `policy.head_split`/`q4_head_split_ready_` and two GPU partitions):
  each card runs its half GEMV + `mtp_argmax_launch`, only 2x(idx,val) cross
  to pinned host, combined with the trunk tie rule.  The old single-card path
  remains for one GPU/head-split-off.
* **Q8_0 routed MoE via the quantized activation tile + native-block dp4a**
  (`PF_Q4_MTP_Q8MOE`, default 1): new `moe_gate_up_q8_0_launch` (one warp per
  (active expert, output row), 8 lanes per 32-value group, `dp4a_s8s8`, f16
  per-group scales, both gate/up weights in one pass, `silu(gate)*up` output)
  and the existing `moe_down_q8_0_launch`; gate/up 0.30 -> 0.08-0.09 ms, down
  ~0.10 ms.  `moe_actq_launch` quantizes the one-token gate input / top-k
  hidden rows.  This changes draft-only accumulation order (activation int8
  quant) while the target verify still governs; token hashes and
  `PF_Q4_MTP_SELFTEST` rows were identical to the float path on the tested
  prompts, and `=0` restores the old generic float path.
* **CSR build fused to `moe_csr_build_launch`** (one launch instead of
  clear/count/prefix/scatter) and **four-stream `eh_proj` launched as four
  segments of one `gemv_group`** (`PF_Q4_MTP_EH_FUSE`, default 1; per-row
  vectorized Q8 arithmetic unchanged, bit-identical hash); `eh_proj` 4 reads
  of the same weight are overlapped in one full grid.  The attempted TB=8
  padded GEMM path was slower (0.39-0.43 vs 0.18 ms, extra token accumulators /
  local staging) and was not shipped.
* **Async pinned residual + pinned 8 KiB cross-device staging**: the draft
  step's residual D2H is enqueued to a pinned host buffer (`hnext_host`) and
  copied to the caller's vector after the head; the split head's hidden
  handoff uses pinned `hstage_host` and enqueues the second card's GEMV without
  a blocking pageable copy.  This plus the head split removed the blocking
  waits in the old HC/head tail (0.47-0.52 -> 0.11-0.13 ms).

**k sweep (cold first k, warm rest in the same process; 2 prompts: p0 is the
first request, p1 the second warm request):**

| tokens | k | p0 ms/token | p0 acc | p0 cycles | p1 warm ms/token | p1 acc | p0 hash |
|---:|---:|---:|---:|---:|---:|---:|---|
| 32 | 1 | 57.93 | 0.94 | 16 | 54.25 | 0.72 | `0a8c25cfff9adc97` |
| 32 | 2 | 41.35 | 1.82 | 11 | 46.45 | 1.38 | `0a8c25cfff9adc97` |
| 32 | 4 | 37.34 | 3.00 | 8 | 56.59 | 1.07 | `0a8c25cfff9adc97` |
| 32 | 6 | 37.22 | 3.57 | 7 | 52.80 | 1.58 | `0a8c25cfff9adc97` |
| 128 | 1 | 44.17 | 0.79 | 71 | 44.18 | 0.72 | `2b9dc975f2675396` |
| 128 | 2 | 35.74 | 1.37 | 54 | 41.20 | 1.05 | `028ec57f33cc6c52` |
| 128 | 4 | 35.28 | 1.76 | 46 | 44.22 | 1.21 | `faabbaa67164316f` |
| 128 | 6 | 34.10 | 2.36 | 39 | 49.50 | 1.22 | `c6e5ba578b06f62b` |

The 128-token p0 k=4 cell is 4515 ms total vs the baseline report's 8778 ms
(init 175 ms vs 4.2 s cold, draft 7.4 ms/cycle vs 12.6 ms, same verify
~77-78 ms/cycle range).  The 32-token p0 cells are 1191-1854 ms vs the old
first run 1826 ms with 0.95 s init.  Different k at 128 tokens hash
differently because speculative acceptance diverges at near ties; 32-token
cells happened to land on the same stream for all k.  Prompt-to-prompt hashes
and acceptance are preserved across the A/B switches: three 32-token prompts
at k=4 (`0a8c25cfff9adc97`, `a85b7659954c7694`, `240651c40ee913de`) were
identical with `PF_Q4_MTP_Q8MOE=0/1` and with `PF_Q4_MTP_EH_FUSE=0/1`, and
split on/off produced identical selftest rows and stream counts.

**Tests/risks:** `test_kernel_units_moe2` new case
`moe_gate_up_q8_0_launch n=128 max|exp|=624.28 max|diff|=4.58e-05 OK`
(run early with `PF_SKIP_DPAS=1`; full suite is long under shared load);
`test_model_profile`, `test_arch_ops`, `test_dev_profile` all OK; arch
boundaries OK; `check_kernel_coverage.py` 249 declared kernels all unit-tested
with only the pre-existing stale `qsa_pool_store_launch` row failing.
`PF_Q4_MTP_SELFTEST=1` k=4 32 tokens printed `ok=25 bad=6 (near-tie<2: 3,
max|margin|=8.25) first_diff=19`, identical to the old draft path (this is the
pre-existing verify-target stream, sibling A/B scope).  Residual risks: the
cached state holds 1.40 GiB on device 1 until engine destruction (no
multi-sidecar LRU; one engine hosts one model/sidecar and a key change frees
the old state); the Q8 MoE draft path is not bit-identical arithmetic to the
old float draft (margin/hash verified, switched off by `PF_Q4_MTP_Q8MOE=0`);
a per-draft-step device command-graph chain (removing the host argmax
roundtrip) was not implemented; head/attn/MoE are now near bandwidth/launch
limits on the two cards.

## Round 14 — qwen4exp 35B MTP verify shared-expert + HC M-row kernels (2x A770 AOT acm-g10, oneDNN 2026.1, 2026-12-20)

Scope: the MTP-verify (M = k+1 = 2..9 rows) shared expert and hyper-connection
kernels of qwen4exp 35B.  Baseline is merged HEAD `095d371`; harness
`dev/bench_mtp2.cpp`, layer map `0-19:gpu.0,20-39:gpu.1`, env
`PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0 PF_Q4_MTP_DRAFT=1
PF_Q4_MTP_DRAFT_FILE=<Q8_0 sidecar> PF_Q4_MTP_K=4 PF_Q4_NOQSA=1`.

### What shipped

* **`q4_shared_gateup_verify_launch`** (`src/backend/gpu/kernels/q4_verify.cpp`):
  one launch fuses the per-32-group quantization of the mixed activation into
  SLM, the gate and up int8 grouped GEMMs (the activation is shared between
  them, signed dp4a, weights read once for all M rows) and `silu(gate)*up`,
  writing the compact hidden `h [M][512]` into `A.sh`.  Four warps per output
  column, `nc` columns per work-group (TX = nc*128; A770 default nc=4 from
  `shape.vfy_shared_gu_nc`).  Replaces two nat_gemm calls + one activation
  quantizer.
* **`q4_shared_down_verify_launch`**: one launch quantizes `h` into SLM and
  runs the down int8 grouped GEMM to `A.shout`; one warp per output column,
  `nc = 32` columns per 1024-thread WG (`shape.vfy_shared_dn_nc`).  Replaces
  one nat_gemm call + the second activation quantizer.
* **`q4_hc_up_mix_verify_launch`**: one launch for the M-row HC sublayer tail:
  quantize the post-silu low-rank vector into SLM, the four-stream up GEMV
  (2 MB weight read once for all M rows), the stream mix and the F32 inject
  projection.  Replaces `gemv`(up) + `q4_hc_inject_mix_launch` + the lo
  quantizer.  In the same verify path `hc_combine` now calls the existing
  `q4_hc_combine_norm_quant_launch` so the following `hc_down` (`hcdr`, kept
  unchanged) consumes the prequantized `b.hc_xq/b.hc_asa` (enlarged to kMaxB
  rows) instead of re-quantizing `b.xn`.
* Device profile fields: `shape.vfy_shared_gu_nc` (A770 4; others 0),
  `shape.vfy_shared_dn_nc` (A770 32; others 0), `decode.vfy_hc_up` (A770 1;
  others 0), zeroed in `unknown_profile`, pinned in `test_dev_profile`.
  Env overrides: `PF_Q4_VFY_SHARED_GU_NC`, `PF_Q4_VFY_SHARED_DN_NC` (raw
  atoi, 0 disables — profile_int would fold 0 into unset),
  `PF_Q4_VFY_HC_UP` (profile_flag).  The launchers decline other geometries
  and return false so the existing oneDNN/nat path runs.

### Isolated kernel probes (A770, M=5, one queue, batched wall; includes ~3-4 us dispatch floor)

Calibration (`dev/probe_bw.cpp`, same box): empty kernel 3.1-4.5 us; pure
contiguous read 1 MB 6.7-7.5 us, 2 MB 9.4-10.6 us (~200-223 GB/s including
dispatch; slope ~330 GB/s).

| kernel (M=5) | before (wall) | after (wall) | floor / note |
|---|---:|---:|---|
| shared gate+up (2 MB weights) | nat_gemm x2 **40.9 us** + quantize | **14.7 us** (W4 NC4; 15.4 NC8) | 2 MB read 9.5-10 us; fused quantizer inside |
| shared down (1 MB) | nat_gemm **8.9 us** + quantize | **7.9 us** (W1 NC32) | 1 MB read 7.0 us |
| HC tail up+mix+inject (2 MB up + 0.16 MB xn) | nat up **12.6** + inject_mix **6.8** = 19.4 us + lo quantizer | **15.8-19.0 us** | inject marginal 0.0 us (mix-only 19.03 vs 19.05); ~10-11 us read floor + quant/mix |
| HC down rows (2 MB, K=8192 N=256) | **14.1 us** (existing `hcdr`) | kept | 2 MB read 9.5-10 us + 10 MB activation L2 traffic |

Shared total per layer drops from 3 GEMMs + 2 quantizers to 2 launches
(~3 MB per layer; 120 MB/token across 40 layers, 0.32 ms pure HBM floor at
376 GB/s).  HC per sublayer drops from ~6 launches to 3 (`combine_norm_quant`,
`hcdr`, tail); HC weights are 4.1 MB/sublayer (2 MB down + 2 MB up + 0.125 MB
inject), 330 MB/forward, 0.88 ms pure HBM floor.  The integer dp4a dots are
exact signed dots; activation scale/round/clamp follows `act_quant_grp_launch`
(bit-identical quantized activation), only the float group-term accumulation
order moves (verified max|diff| 1.5e-3 on |h|~2.6e3, 8e-7 on mixed, inject
exact).

### Engine A/B (`PF_Q4_MTP_VBENCH=5,40`, same-sidecar interleaved off/on)

Verify forward, n=5: off **36.05 / 37.96** ms vs on **34.41 / 34.71** ms
(~1.3-1.5 ms per forward; paired best 37.96 -> 34.41).  Isolation of the two
groups at reps=40: shared-only **35.12**, HC-only **35.62**, both **35.11**
vs off ~36.0-37.9.  (The box was shared with other agents' compiles/benches;
paired cells in one run are the comparison.)

Quality (`PF_Q4_MTP_SELFTEST=1`, k=4, 32 tokens): first divergence at emitted
idx=19 with margin **0.457** (baseline 0.418, near-tie <2); rows `ok=25 bad=6`
(near-tie<2: 3, max|margin| 8.88 vs 8.39), stream 26/32, first_diff=19 —
identical to the pre-existing verify-target baseline; state rollback code is
unchanged.

End-to-end `bench_mtp2` k=4 128 tokens (`PF_Q4_MTP_TIME=1`, plain=1), clean
cell with plain p0 at 19.19 ms/token: **on 18.87 ms/token** (2415.3 ms,
cycles 39, mean_acc 2.31, draft 7.67, verify 36.05, cyc 44.23 ms) against the
merged-HEAD baseline 19.15 ms/token (verify 37.40, cyc 45.56, acc 2.36,
fwd ~36.0).  The same-day off/on pairs were taken while the box load drifted
(plain p0 19.2-22.9 ms/token across processes, draft 7.7-13.3 ms); normalised
to the paired off cells (verify 38.61/42.72 at plain 19.60/22.88) on is
36.05/40.58 at plain 19.19/22.31, i.e. ~1.3-2 ms per verify forward.  The
k=1,2,4,6 sweep at 32 tokens (17/13/8/8 cycles) and 128 tokens (73/58/39/39
cycles) was also measured with the paths on; the 128-token verify cells were
30.49/33.39/39.51/47.70 ms (k=1/2/4/6) under the same shared-load draft
inflation (draft 3.6/6.1/11.3/17.2 ms), so only the cycle counts and the
load-paired k=4 clean cell are quoted as throughput.

### Rejected / measured dead ends

* **Shared gate/up W1 (one warp/column, two groups/lane, prequantized global
  xq):** 51 us — 512 warps cannot hide latency (1 warp/EU).  W8 NC4 18-23 us,
  W2 NC16 23-24 us, all slower than W4.
* **Prequantized shared gate/up without SLM/barrier (`gu_direct`):** 13.0 us
  (plus its finalize) vs 14.7 fused, but needs a separate quantizer launch
  (~5 us) -> net loss; keeping the per-WG SLM quantizer wins.
* **Shared down direct global xq / W2 / W4:** 8.7 / 8.8-8.9 / 10.5 us vs
  7.9 us for the SLM-staged W1 NC32 kernel.
* **HC up+mix v2 (two warps/channel, 4096 warps, fully coalesced 16 B weight
  loads):** 21.2 us vs 19.0 us v1 — more warps and a second WG barrier cost
  more than the load-pattern gain; outputs within 3e-5 (different sum order).
* **HC down chunked SLM variants (W4/W8/W16):** 15.2-17.7 us vs 14.1 us
  existing; **2 columns/512-thread WG:** 14.06 us, bit-identical, neutral.
  Existing `hcdr` is at the 2 MB read floor plus activation L2 traffic.
* **Mix parallel xn/contrib rewrite:** within noise (bit-identical); kept the
  simpler form.

### Tests

`test_kernel_units` all pass including `q4_vfy_shared h/down M2/M5/M9`
(max|diff| 4.9e-4-1.5e-3 on |exp|~2e3; geometry declines) and `q4_vfy_hc
mixed/inject/gate M2/M5/M9` (4e-8 mixed, 3.1e-4 inject on 913 = 3.3e-7 rel,
3.8e-6 gate) plus geom; `test_dev_profile`, `test_model_profile`,
`test_arch_ops` OK; `check_arch_boundaries.py` OK; kernel coverage 253/253
declared kernels unit-tested, with only the pre-existing stale
`qsa_pool_store_launch` map row failing.
## Round 14 — qwen4exp 35B MTP verify GDN + attention (round-2, 2x A770 AOT acm-g10, oneDNN 2026.1, 2026-12-20)

Scope: the GDN and attention kernels of the verify forward (`q4_forward(2,
n=k+1, false)`, one row, M = 2..9). Config as round 13: `bench_mtp2` external
Q8_0 sidecar, max_seq 4096, max_slots 1, engram_ram_mb 65536, prefix_cache 0,
`PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0 PF_Q4_MTP_DRAFT=1
PF_Q4_MTP_DRAFT_FILE=... PF_Q4_MTP_K=4 PF_Q4_NOQSA=1`, layer map
`0-16:gpu.0,17-39:gpu.1`. Round-1 baseline forward was 36.0 ms; day-to-day
drift is ~1-2 ms, so the before/after below is the same binary with
`PF_Q4_VERIFY_FUSE=0` (old `gemv_many`/`nat_gemm` + generic GDN/attention) vs
`=1` (default; fused `q4_verify.cpp`).

**Verify forward (VBENCH n=5, 10 reps):** `PF_Q4_VERIFY_FUSE=0` **35.78 ms** ->
`=1` **33.36 ms** (**-2.42 ms / -6.8%**). Phase split
(`PF_Q4_PHASE=1 PF_Q4_PHASE_PF=1`, per-phase waits included; the phase sum also
omits FFN/HC, and small phases carry ~20-40 us of wait each):

| phase (ms, 30 GDN / 10 attn layers) | fuse=0 | fuse=1 |
|---|---:|---:|
| GDN projection (`g`) | 4.1 | **3.4** |
| GDN conv/state/recurrence (`core`) | 3.3 | **2.0** |
| GDN gated_norm + ssm_out (`gn` / `o`) | 0.6 + 1.6 | **2.0** (one fused phase) |
| attention qkv (`g`) | 1.1 | **0.9** |
| attention qk_norm_rope | 0.4 | 0.4 |
| attention core + combine | 0.6 | 0.6 |
| attention wo (`o`) | 0.5 | 0.6 |
| **phased kernel sum** | **19.7** | **18.0** |

The GDN recurrence drops by the precomputed per-(token,head) beta/alpha
coefficients (`pre_bt`/`pre_g`, [M][n_heads]) plus the q/k L2 norm fused into
the GDN pre kernel; the old path evaluated four transcendentals per state-row
warp per token. The recurrence itself is unchanged arithmetic: state snapshots,
rollback layout and `qsave` are bit-identical (unit-tested).

**k sweep (32/128 tokens, `PF_Q4_MTP_TIME=1 PF_Q4_MTP_VTIME=1`, same binary):**

| tokens | k | fuse=0 ms/tok | fuse=1 ms/tok | fuse=0 verify ms | fuse=1 verify ms | fuse=0 acc/cycles | fuse=1 acc/cycles |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 1 | 37.60 | **35.44** | 28.91 | **26.51** | 0.88 / 17 | 0.94 / 16 |
| 32 | 2 | 30.43 | **27.75** | 31.66 | **30.36** | 1.54 / 13 | 1.82 / 11 |
| 32 | 4 | 27.10 | 29.41 | 37.23 | **35.25** | 3.00 / 8 | 2.30 / 10 |
| 32 | 6 | 29.59 | **29.07** | 43.57 | **41.26** | 2.88 / 8 | 2.88 / 8 |
| 128 | 1 | 23.41 | **21.19** | 29.11 | **28.97** | 0.74 / 73 | 0.83 / 70 |
| 128 | 2 | 19.82 | **18.71** | 31.74 | **30.56** | 1.29 / 56 | 1.35 / 54 |
| 128 | 4 | 17.81 | **17.46** | 37.26 | **35.06** | 2.36 / 39 | 2.20 / 40 |
| 128 | 6 | 22.20 | **21.08** | 43.50 | **41.47** | 2.10 / 42 | 2.10 / 41 |

Steady k=4 128 tokens is **17.46 ms/token** (~57 t/s; plain decode 19.17 ms
this day), verify cycle ~35.1 ms (`fwd` 33.36 + head/save; round-13 `VTIME`
fwd 36.0). The 32-token k=4 total is dominated by acceptance variance (8 vs 10
cycles): verify time itself improved 37.23 -> 35.25 ms. The full 17-22 ms
verify floor also needs the HC/FFN/shared-expert work, which is out of this
scope; within GDN+attention the GDN projection is now at ~75% of the group's
weight bandwidth floor and the recurrence at its snapshot floor, and the
remaining phased times include per-phase waits.

**Shipped changes** (`src/backend/gpu/kernels/q4_verify.cpp`, new; 3 env knobs):

* **C2 multi-row grouped-int8 GEMV** (`q4_verify_i8_gemv_launch`): one 512-thread
  work-group owns 128 output columns via SG=8 / C=2 subgroups (an 8-lane
  subgroup owns two columns, a warp eight, the activation group is broadcast
  across the warp's four subgroups and reused for both columns). M activation
  rows are quantized once per layer (per work-group for x, or a tiny per-head
  kernel for gated_norm output); each weight row is streamed once for all M
  rows. Signed dp4a with no XOR correction; the per-column fp sum order matches
  nat_gemm (unit test `max|diff|=0` vs `act_quant_grp_run + nat_gemm`). The SG=32
  persistent warp-per-row form remains for `PF_Q4_VERIFY_C2=0` or
  `PF_Q4_VERIFY_C2_MIN_ROWS` (default 1); `PF_Q4_VERIFY_GEMV_SLOTS` overrides its
  slots.
* **GDN pre fusion** (`q4_gdn_verify_pre_launch`): the four projections
  (`wqkv/wgate/beta/alpha`) share the C2 kernel with the causal-conv epilogue
  (silu + the q/k-group L2 norm in the same 128-row work-group that owns exactly
  one q/k group, v groups unchanged), the conv-window shift and 32-boundary
  snapshot, the raw QKV `qsave` write, and the beta/alpha coefficient precompute
  (beta/alpha rows occupy the trailing 128-row work-group, so the coefficient
  reduction is work-group-local). Deletes `gemv_many`, the qsave D2D copy,
  `conv_l2` and `conv_state_update` launches from the verify GDN path.
* **GDN verify recurrence** (`gdn_verify_recur_launch`): M-step C=1 warp-per-state
  row recurrence reading `pre_bt`/`pre_g`, writing per-token rollback snapshots
  with the unchanged `mtp_dt` layout and `[slot][head][row][col]` state layout;
  the `norm_pre` path remains available for the pre-norm fallback.
* **GDN verify ssm_out** (`q4_gdn_norm_quant_gemv_rows_launch`): a tiny per-head
  kernel does gated_norm + per-32 int8 quantization once into `vfy_xq`/`vfy_asa`
  scratch, and a 64x1024 work-group kernel stages the padded tile into SLM and
  streams each `ssm_out` row once for all M rows. (The first version repeated
  norm+silu+quant in every WG; the pre-quantize split removed that redundancy.)
* **Conv state window fix**: `conv_state_update_launch`'s two-token fallback
  read old state row 1 instead of row 2 for the oldest tap (`a0 < 0` case). It
  only affected a two-token row (k=1 verify all-accept; the rollback path
  already used the correct mapping), and is unit-tested at M=2.
* **No new device-profile fields**: the C2 geometry is a fixed shape rule
  (requires maxWG >= 512 and SLM fit through the existing `slm.budget_bytes`),
  the SG=32 fallback reuses `decode.gemv_persist_wgs`, and all new thresholds
  have env overrides (`PF_Q4_VERIFY_FUSE`, `PF_Q4_VERIFY_C2`,
  `PF_Q4_VERIFY_C2_MIN_ROWS`, `PF_Q4_VERIFY_GEMV_SLOTS`).

**Quality / tests:** `PF_Q4_MTP_SELFTEST=1` (32 tokens, n=5) first divergence is
idx 19 on a near tie for all k — margins 0.310 / 0.370 / 0.318 / 0.330 for
k=1/2/4/6, same first-diverging token (34482 vs 1608) and stream as fuse=0
(k=4 fuse=0: idx 19 margin 0.379, rows ok=25 bad=6, stream 26/32); `STATECMP`
rollback prints unchanged. `test_kernel_units_native`: all units OK including
the new cases: `q4_verify_gemv` C2 and SG=32 arms `max|diff|=0` vs
`act_quant_grp_run + nat_gemm`; `q4_gdn_norm_rows` fused and scratch arms
`max|diff|=0`; `verify_gdn` M=5 and M=2 qkv/gate/beta/alpha/convout/conv_state/
state/attn/snapshots/qsave within 3.8e-6 (qsave exact), last-token snapshot
skipped. `test_kernel_units_native` also runs the pre-existing suite. Coverage:
254 declared kernels all unit-tested (only the pre-existing stale
`qsa_pool_store_launch` map row fails); arch boundaries OK.

**Measured and rejected:** SG=32 warp-per-row for the wide projections (GDN
gemv 5.9 ms vs 4.1 ms before: each column reads 8x the SLM activation data and
spends 8x the reduction instructions per column vs SG=8/C=2, even with 48-byte
SLM padding to remove bank conflicts); 48 vs 32-byte activation padding on SG=32
was neutral; C2 at N=2048 (`ssm_out`/`wo`) would launch only 16 WGs / 256 warps
and was measured neutral-to-slower for `ssm_out` (33.67 vs 33.82 ms forward),
removed in favor of the SG=32 64-WG path; attention split override at depth ~40
(`PF_Q4_MTP_ATTN_NSP`: 2/4/8 = 33.60/33.35/33.87 ms) keeps the depth schedule
floor 4. "Bit-exact preferred": the C2 projections are bit-exact with nat_gemm;
the small remaining diffs (conv fma association, norm tree) pass the selftest
margin oracle with identical streams.
## Round-2 — qwen4exp 35B MTP verify routed experts + k=8 buffers (2026-12-20)

2x Arc A770 16 GB, AOT Release `acm-g10`, oneDNN 2026.1, external Q8_0 sidecar
`mtp-Qwen4-35B-A3B-Q8_0.gguf`, model
`Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`, map
`0-16:gpu.0,17-39:gpu.1`, `max_seq=4096 max_slots=1 engram_ram_mb=65536
prefix_cache=0`, env `PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0
PF_Q4_MTP_DRAFT=1 PF_Q4_MTP_DRAFT_FILE=<sidecar> PF_Q4_MTP_K=4 PF_Q4_NOQSA=1
PF_Q4_MTP_TIME=1 PF_Q4_MTP_VTIME=1`, harness `dev/bench_mtp2.cpp`.

**Paired A/B (old = `PF_MOE_CFG_DEC_MULTI=59 PF_Q4_GUQ5_HLOAD=0`, new =
defaults, 16-token cells interleaved in one locked session):**

| cell | old verify fwd ms | new verify fwd ms |
|---|---:|---:|
| pair 1 | 36.80 | 35.96 |
| pair 2 | 36.44 | 35.97 |
| pair 3 (fresh interleave) | 35.96 | 34.74 |
| pair 4 (fresh interleave) | 35.82 | 34.75 |

Verify forward drops ~1.1 ms (35.8-36.0 -> 34.7-34.8 ms, ~3%).  `PF_Q4_ABL_NOEXP`
ablation (drops gate/up, down and reduce) leaves 24.48-24.53 ms, so routed
gate/up+down+reduce is ~10.3 ms after vs ~11.4 ms before; shared ~3.7, the rest
is HC/GDN/attention/PLE/router (sibling scope).  Old/new selftest and statecmp
are identical: `PF_Q4_MTP_SELFTEST=1` 32 tokens k=4, first divergence at the
same near tie idx19 margin 0.301 (`ok=25 bad=6`, near-tie rows 4, max|margin|
8.31, stream 26/32); `PF_Q4_MTP_STATECMP=1` j=2 gdn=0.182689 conv=4.57847
ple=16.8538 with identical conv rows.  Raw output/mean_acc unchanged (k=4,
128 tokens: cycles 39, mean_acc 2.36, draft 7.70, verify 36.30, roll 0.22,
resid 0.30, steady cycle 44.52 ms vs round-13 45.56; verify 37.40 -> 36.30,
draft 7.67 -> 7.70).

**k sweep with new defaults (`bench_mtp2` one process per ntok, `PF_Q4_VTIME=1`):**

| tokens | k | ms/token | cycles | mean_acc | draft ms/cyc | verify ms/cyc | cyc ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 1 | 38.40 | 17 | 0.88 | 2.08 | 28.34 | 30.73 |
| 32 | 2 | 30.19 | 13 | 1.54 | 3.81 | 31.00 | 35.22 |
| 32 | 4 | 26.88 | 8 | 3.00 | 7.32 | 36.27 | 44.00 |
| 32 | 6 | 29.27 | 8 | 2.88 | 10.87 | 42.35 | 53.82 |
| 32 | 8 | 32.01 | 8 | 3.12 | 14.34 | 49.73 | 64.65 |
| 128 | 1 | 23.06 | 73 | 0.74 | 2.14 | 28.32 | 30.83 |
| 128 | 2 | 19.48 | 56 | 1.29 | 4.00 | 31.03 | 35.49 |
| 128 | 4 | 17.53 | 39 | 2.36 | 7.70 | 36.30 | 44.52 |
| 128 | 6 | 21.72 | 42 | 2.10 | 11.35 | 42.17 | 54.15 |
| 128 | 8 | 24.52 | 40 | 2.17 | 15.11 | 50.01 | 65.78 |

The 128-token cells run k=1,2,4,6,8 in one process, so the sidecar GPU state is
warm by k=4 (init 0.04 ms).  A cold k=4 128-token cell with `do_plain=1` is
2434.0 ms -> **19.02 ms/token** (cycles 39, mean_acc 2.36; includes the 162.7 ms
cold sidecar init and prefill), vs the round-13 cold baseline 2451.7 ms ->
19.15 ms/token; the difference is the steady cycle gain (~0.9 ms/cycle x 39 =
~35 ms, within clock drift).  k=4 stays the best k; k=8 now runs (previously
OOM in `mtp.cpp` init) at 24.52 ms/token and is not competitive.

**What changed**

* **kMaxVerifyRows = 9 buffers** (`mtp.cpp`, `forward.cpp`): `q4_verify_hist_`
  and `q4_verify_qsave_` were allocated for 8 rows while k=8 needs n=9; the
  qsave offset is `gl * verify_n_ * cdim`, so the last layer wrote past the
  allocation (and hist/cap_floats were sized for n<=8).  All three now use
  `q4_mtp_gpu_state::kMaxVerifyRows`; k=8 runs without OOM and with the same
  selftest contract.
* **Two-row HLOAD down tile (case 62)**: `moe_grp_impl`'s HLOAD branch now
  handles `M==1||M==2` for Q5_K/Q6_K with exact active rows: a full tile runs
  the two-row body (one weight word load per group serves both rows), a trailing
  single pair or `np==1` runs the unchanged M=1 body (no padded dp4a).  Case 62
  is `SI_MOE_TILE3(2,32,1)` and `moe.cfg_dec_multi` selects it when
  `n_pairs > top_k` (verify and batched decode) on the profile (env
  `PF_MOE_CFG_DEC_MULTI`: 62 default, 59 legacy, 61 one-row).  Verify routes
  40 pairs to ~20.25 unique experts, so the old auto case 59 (M=2 generic, no
  hoist) was doing generic per-group operand loads; the scalar oracle + M1
  bit-exact unit test is `test_grouped_down_hoist_m2` in
  `test_kernel_units_moe2`.
* **Q5_K gate/up FUSE=2 HLOAD** (`moe.guq5_hload=1`, env
  `PF_Q4_GUQ5_HLOAD`): the case-61 Q5_K fused gate/up (single-token decode) and
  the multi-pair grouped Q5_K gate/up (verify) hoist the superblock qs/qh/scales
  arrays per bank into registers; bank 0 then bank 1 run sequentially so the
  register arrays are shared.  Each row's group/fma order is unchanged; tested
  bit-exact against `PF_Q4_GUQ5_HLOAD=0` in `test_kernel_units_moe2`.
* **Profile fields**: `moe.cfg_dec_multi = 62` and `moe.guq5_hload = 1` in
  `device_profile.h` and all card profiles (A770 measured; Iris Xe/Arc 140V
  marked inherited), pinned in `test_dev_profile`, with env overrides.

**Rejected (measured; removed from the branch):**

* `moe_row_gemv_*` for verify down / Q5 gate-up: ~62 ms verify forward vs
  35.8 baseline (the Xe2 coalesced row kernel is slower on A770 at this shape;
  raw down/gateup also re-read every pair).
* CSR-grouped `moe_u4_gateup_siluq` work-group reuse: 35.6 -> 36.8 ms vs the
  per-pair kernel.  Duplicate expert rows are already shared in L1/L2 when the
  pair work-groups run concurrently; grouping serializes pairs per WG and adds
  barriers/metadata staging.
* Fusing gate and up weight passes in one TX1024 loop (`PF_Q4_GU_FUSE_GU`):
  35.8 -> 44.7 ms, register spill (two weight words + activation words live).
* Precomputed `xs` zero-point term in HLOAD (`PF_MOE_HLOAD_XS`): 36.0 -> 36.7 ms;
  lane-0 branch/divergence and global xs load cost more than the removed dp4a.
* HLOAD `M=4` tile case 63: 35.3 vs 34.5 ms for M=2 (register pressure / fewer
  work-groups; M=2 is the sweet spot for pe<=2).
* Down-int8 bank `PF_MOE_DOWN_I8=1`: 0 layers built on this full-residency 35B
  (needs 42.2 GiB for all layers; not feasible beside the u4 bank on 2x16GB).
  The per-card down remains raw Q5_K/Q6_K; `test_grouped_down_hoist`/`m2` cover
  both types.

**Tests / coverage:**

* `test_kernel_units_moe2`: all units OK, including new
  `grouped down hoist M=2` (type 13/14, 3 pairs, M2+M1 tiles bit-exact vs M1
  and scalar dequant, max|d|/sum|a*w| <= 5e-5) and
  `moe_grp_gate_up_q5_siluq HLOAD` bit-exact vs `PF_Q4_GUQ5_HLOAD=0`.
* `test_moe_grp_q6`, `test_moe_grp_sb128 2 2 256 256` OK; `test_dev_profile`,
  `test_model_profile`, `test_arch_ops` all OK.
* `test_decode_vs_prefill` on 35B split map, prompt 32:
  `prompt=32 gen0=9419 gen1(decode)=198 ref(prefill)=198 margin=5.809549 OK`.
* `test_sched` on 35B: concurrent admit and section 8 decode batch `20/20 rows
  moved` OK; only the pre-existing section 7 prefill oracle `same == nseq`
  (2/4 byte-identical) failed, the same pre-existing 2/4 row recorded in the
  round-12 audit.
* `python3 ci/check_arch_boundaries.py` clean; `ci/check_kernel_coverage.py`
  250/250 declared kernels unit-tested, with only the pre-existing stale
  `qsa_pool_store_launch` row (not declared) failing as recorded.

## Round 3 — qwen4exp 35B MTP orchestration, draft chain and prompt staging (2x A770 AOT acm-g10, oneDNN 2026.1, 2026-12-20)

Scope: the MTP request path rather than the verify kernels — prompt prefill and
draft prefix staging, the draft's residual/step chain and command graph, the
verify split-head/readout overlap, and the per-cycle residual/argmax handling.
Measured on 2x Arc A770 16 GB, AOT Release `acm-g10`, oneDNN 2026.1, external
Q8_0 sidecar `mtp-Qwen4-35B-A3B-Q8_0.gguf`, model
`Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`, map
`0-16:gpu.0,17-39:gpu.1`, `max_seq=4096 max_slots=1 engram_ram_mb=65536
prefix_cache=0`, env `PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0
PF_Q4_MTP_DRAFT=1 PF_Q4_MTP_DRAFT_FILE=<sidecar> PF_Q4_MTP_K=4 PF_Q4_NOQSA=1
PF_Q4_MTP_TIME=1`, harness `dev/bench_mtp2.cpp` and a same-process A/B harness
`dev/bench_mtp_ab.cpp`.  The box was shared with sibling builds during the
sweeps (load average 2-25), so the steady per-cycle numbers and the paired A/B
are the load-independent figures; 1 ms class host overheads were visibly
inflated under CPU load (which is also where the command-graph path wins most).

**Same-map before/after (k=4, 128 tokens, one process per cell; our map's
prompt stream has cycles 46, mean_acc 1.85; the parent baseline's 17.60 ms/token
cell uses the `0-19` map's cycles-39/mean_acc-2.31 stream).**

| phase (ms, k=4 128 tok) | before | after |
|---|---:|---:|
| total | 2592.2 (20.25 ms/tok) | **2158.3 (16.86 ms/tok)** |
| prompt prefill (29 tok) | ~518 (29 single-token decode forwards) | **142.2** (29 tok chunked prefill, warm; ~215 cold first request) |
| prompt draft staging (29 commits) | 28.0 | **11.6** (0.40 ms/token; trimmed KV producer) |
| draft init (cold sidecar upload) | ~175 | **169.1** (warm cache 0.3) |
| first-token head fetch | 0.6 | 0.6 (device greedy argmax; avoids 993 KB D2H) |
| steady cycle | 40.51 | **39.89** |
| - draft (k=4, 4 steps) | 7.77 (1.94/step) | **7.55 (1.89/step)** |
| - verify (save+fwd+head) | 32.20 | **32.01** |
| - rollback enqueue | 0.30 | **0.26** |
| - residual stage | 0.33 | **0.06** |

The warm/cold prefill difference (~142 vs ~215 ms) is the first forward after
load warming page/weight caches; the chunked path itself is identical.  On the
same cell the parent's merged-HEAD baseline (2253 ms, 17.60 ms/token, cycles 39)
loses the same ~434 ms of prompt/staging/residual overhead plus the smaller
cycle gains: the savings are independent of the acceptance-dependent cycle count.
`PF_Q4_MTP_TIME=1` now prints the end-to-end split
(`prompt=.. prefill=.. (fwd=.. cap=..) head=.. init=.. stage=.. cycles=.. total=..`).

**What changed**

* **Chunked prompt prefill by default** (`PF_Q4_MTP_CHUNKED_PREFILL`, now
  default 1; `=0` restores the token-by-token decode capture): capture each
  position's trunk HC residual from the model's own prefill — mode-2 rows in
  `kMaxT=32` multiples (internal chunk 1024), then a mode-1 tail — instead of
  running `nprompt` single-token decode forwards (~18-20 ms each).  The captured
  rows come from `q4b_[0].res` on device 0 after the chunk's handoff; long
  prompts loop over the internal 1024 chunk and the tail with the full prompt
  vector and the correct `start` offset.  Prompt 29 tok: 518 -> 142 ms warm
  (~215 ms cold/cache-miss first request); 98-token prompt: 312 ms; 898-token
  prompt: 1010 ms (890 tok/s) with all 898 residuals captured.  The chunked
  state matches the plain `generate` prefill (the old token-by-token path
  differed at near-ties from plain prefill), so the emitted stream changes only
  at near-ties relative to the old MTP capture; `PF_Q4_MTP_SELFTEST=1` stays a
  near-tie (idx 19) and `PF_Q4_MTP_CHAIN=0/1` outputs are hash-identical.
* **Draft prefix commit runs only the KV-producing prefix** (`q4_mtp_gpu_commit`):
  a commit only needs the draft attention K/V at `pos`, which depend on
  `eh_proj([enorm(emb(tok)); hnorm(h_prev)])`, the HC attention mixer and
  q/k/v + `qk_norm_rope`; the attention output, FFN/MoE, HC head and draft head
  are dead for a commit.  Staging drops from 28.0 -> 11.6 ms on a 29-token
  prompt and 0.96 -> 0.32 ms/token on the 898-token prompt (288 ms), with
  acceptance unchanged (`test_q4exp_mtp_accept`: 71.2% overall, commit
  0.34 ms/step over 124 commits).
* **Device-resident draft chain + SYCL command graph**
  (`PF_Q4_MTP_CHAIN`, default 1; `PF_Q4_MTP_CHAIN_GRAPH`, default 1): each
  draft step's h_prev is the previous draft residual already in `st.res` (no
  per-step 32 KB residual D2H/H2D and no host `cat` copy).  A new kernel
  `q4_mtp_cat_launch` (unit-tested, `test_kernel_units` max|diff| 1.19e-7)
  assembles `cat` on the draft device from the pinned `enorm(emb(tok))` row and
  `st.res`.  The fixed-shape draft block (input prep -> eh_proj -> HC
  attn/attention -> HC ffn/MoE -> nextn hc_head) is recorded once per attention
  split count (`nsp` from the depth schedule) as a command graph whose copy
  nodes read pinned step fields (`pos`, `tok`) and the 8 KiB norm row; the
  descriptor ring `gsegs/hgsegs` is dedicated and stable.  A capture failure
  disables only the graph and falls back to direct device-input launches
  (tested `PF_Q4_MTP_CHAIN_GRAPH=0`).  Captured graphs persist in the cached
  draft state; capture is a one-time ~3-5 ms on the first request of a cold
  state.  The split LM head readout stays direct (both cards' half stores);
  its `hout` staging overlaps the upper-half head and uses event waits instead
  of queue drains.  Under the loaded box A/B, chain graph 8.53 ms/cycle vs
  legacy 11.27 ms/cycle for k=4 (host launch contention); on a quiet box the
  chain is ~0.2-0.5 ms/cycle faster and identical in output hash.
* **Cycle residual staging and verify split-head overlap**: the next cycle's
  `h_prev` is copied from device 0's `b.res[j]` through a pinned buffer into
  device 1's `st.res` (0.33 -> 0.06 ms/cycle); rollback/statecmp are untouched.
  The verify split head now queues device 0's stage copy, quantize,
  `rows_multi` and argmax immediately, overlaps them with the device-1 hout
  copy, and waits only the two 4-byte argmax copies (VTIME head 1.55 -> 1.45 ms
  quiet).  The first greedy token uses `engine::fetch_greedy_argmax(0)` instead
  of the 993 KB `run_head` D2H (callers asking for `first_logits` or
  `PF_DUMP_Q4LOG` keep `run_head`).
* **No new device-profile fields**: all knobs are runtime/run switches
  (`PF_Q4_MTP_CHAIN`, `PF_Q4_MTP_CHAIN_GRAPH`, `PF_Q4_MTP_CHAIN_TIME`,
  `PF_Q4_MTP_CHUNKED_PREFILL`); `test_dev_profile`/`test_model_profile`/
  `test_arch_ops` pass unchanged.

**k sweep (separate process per cell, `PF_Q4_MTP_TIME=1`, `bench_mtp2`; k=4
cell runs plain first so its prefill is warm 142 ms while the others pay the
cold ~210 ms first prefill — compare cycles/steady cycle rather than total at
32 tokens):**

| tokens | k | ms/tok | cycles | mean_acc | draft/cyc | verify/cyc | roll/cyc | resid/cyc | cyc ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 1 | 25.94 | 16 | 0.94 | 2.01 | 23.91 | 0.03 | 0.06 | 26.01 |
| 32 | 2 | 25.78 | 13 | 1.54 | 3.86 | 27.91 | 0.13 | 0.06 | 31.95 |
| 32 | 4 | 22.38 | 10 | 2.30 | 7.32 | 32.18 | 0.23 | 0.06 | 39.79 |
| 32 | 6 | 25.41 | 8 | 2.88 | 11.05 | 38.70 | 0.26 | 0.10 | 50.11 |
| 32 | 8 | 22.64 | 5 | 5.20 | 14.71 | 47.94 | 0.19 | 0.08 | 62.91 |
| 128 | 1 | 17.59 | 71 | 0.79 | 1.94 | 23.93 | 0.09 | 0.06 | 26.02 |
| 128 | 2 | 16.35 | 53 | 1.40 | 3.80 | 27.71 | 0.16 | 0.06 | 31.73 |
| 128 | 4 | 16.86 | 46 | 1.85 | 7.55 | 32.01 | 0.26 | 0.06 | 39.89 |
| 128 | 6 | 19.04 | 41 | 2.12 | 11.26 | 38.45 | 0.31 | 0.09 | 50.12 |
| 128 | 8 | 24.21 | 42 | 2.05 | 15.11 | 48.56 | 0.35 | 0.08 | 64.10 |
| 512 | 1 | 15.30 | 280 | 0.82 | 2.21 | 24.18 | 0.07 | 0.06 | 26.52 |
| 512 | 2 | 15.23 | 223 | 1.30 | 4.44 | 28.43 | 0.20 | 0.06 | 33.14 |
| 512 | 4 | 13.75 | 161 | 2.19 | 8.73 | 32.68 | 0.24 | 0.06 | 41.72 |
| 512 | 6 | 17.36 | 160 | 2.21 | 13.26 | 39.26 | 0.33 | 0.08 | 52.93 |
| 512 | 8 | 22.02 | 164 | 2.13 | 17.60 | 48.32 | 0.36 | 0.08 | 66.35 |

Plain k=4 128 tokens on this map was 2451.9 ms (19.16 ms/token, prefill
included); 512 tokens plain 9389.3 ms (18.34 ms/token), k=4 7039.0 ms
(13.75 ms/token) -> 1.33x.  k=8 runs with the kMaxVerifyRows=9 buffers and no
regression at k=1..6; its draft/cycle grows with the 8 draft steps and its
verification rows.  Draft cost grows mildly with depth (7.55 -> 8.73 ms/cycle
at 128 -> 512 tokens) as the draft attention scans more keys; the draft
attention split schedule was left unchanged (forcing nsp 4/8 at 256 tokens was
within noise, and the graph is keyed per nsp so a future schedule change needs
no extra state).

**Quality / tests**

* `PF_Q4_MTP_SELFTEST=1` k=4 32 tokens (final build): first divergence at
  emitted idx 19, margin 0.236 (a near tie, < 2; baseline 0.268-0.301);
  `rows ok=25 bad=6 (near-tie<2: 4, max|margin|=9.12) | stream 26/32`.  k=8 32
  tokens: idx 19 margin 0.295, ok=25 bad=6, near-tie 4, max|margin|=10.07,
  stream 26/32.  `PF_Q4_MTP_STATECMP=1` j=2: gdn=0.171242 conv=4.53669
  ple=12.5876, conv d0 row 1.90735e-06 (rollback path unchanged; values shift
  with the chunked-prefill state, conv d0 unchanged).
* `PF_Q4_MTP_CHAIN=0` vs `1` and long prompts (98 and 898 tokens) produce
  hash-identical outputs; `PF_Q4_MTP_CHUNKED_PREFILL=0` keeps the old capture
  path; `PF_Q4_MTP_CACHE=0` k=8 selftest passes and frees the draft state/graph.
* `test_kernel_units`: all units OK (new `q4_mtp_cat_launch` n=520,
  max|diff| 1.192e-7); `test_q4exp_mtp_accept` (128 tok, sidecar, GPU draft):
  79/111 = 71.2% (step 0/1/2/3 = 71.4/78.6/60.7/74.1%), GPU commit 0.34 ms/step;
  `test_gpu_stages`, `test_gpu_vs_ref`, `test_forward`,
  `test_decode_vs_prefill`, `test_sched` all OK on the 0.8B model;
  `test_dev_profile`, `test_model_profile`, `test_arch_ops` OK;
  `ci/check_arch_boundaries.py` clean; `ci/check_kernel_coverage.py` 258/258
  declared kernels covered (only the pre-existing stale `qsa_pool_store_launch`
  row fails).

**Rejected / risks (measured or structural):**

* Direct chain launches without the command graph (`PF_Q4_MTP_CHAIN_GRAPH=0`)
  were slower under host CPU contention (11.4 vs 8.5 ms draft/cycle at k=4)
  and equal when quiet; kept as the fallback, not the default.  The graph
  capture costs ~3-5 ms once per cold state and is cached with the sidecar state.
* Fixed draft attention split counts (4/8) at 256 tokens showed no draft gain
  outside noise; the depth schedule is unchanged.
* First-token device argmax is ~neutral in ms (the one-WG argmax kernel vs the
  pinned-logits D2H + host scan) but removes the 993 KB transfer and the host
  scan under CPU load; callers needing logits keep `run_head`.
* Prompt staging is trimmed to the KV producer, not batched into multi-token
  draft commits: the remaining 0.32-0.40 ms/token is the serial draft block on
  one device; batching would need a multi-token draft block/attention path.
* `PF_Q4_MTP_CHUNKED_PREFILL=0` restores the old single-token capture, which is
  only for A/B: it pays ~18-20 ms per prompt token and differs from the plain
  prefill at near-ties.


## Round 3 — qwen4exp 35B MTP verify routed gate/up order + reduce unroll (2026-12-20)

Scope: routed-expert verify compute + GDN verify compute. Setup: 2x A770 AOT
acm-g10, oneDNN 2026.1, `bench_mtp2` external Q8_0 sidecar, standard env
(`PF_Q4_MTP_DRAFT=1 PF_Q4_MTP_DRAFT_FILE=<sidecar> PF_Q4_MTP_K=4 PF_Q4_NOQSA=1`),
map `0-19:gpu.0,20-39:gpu.1`.

**Fresh breakdown (same tree, merged HEAD 0eb8a6c + this round):**

* `PF_Q4_MTP_VBENCH=5,10` baseline 30.67 ms/forward (reps=10; box drifts
  ±0.5 ms across cells).  Same-session A/B with `PF_Q4_VERIFY_GU_ORD=0`:
  reps=10 30.34/30.49 -> 30.24/30.28; reps=20 30.29 -> 30.27 and
  33.44 -> 32.80 (one pair under concurrent-build load); the ordered kernel's
  isolated gain is clear, the end-to-end delta is 0.0-0.6 ms depending on box
  load because the real routing's duplicate experts are closer in the
  token-major order than the probe's synthetic spread.
* Temporary per-kernel ablations on the verify forward (`PF_Q4_ABL_GU/DN/RED`,
  removed): gate/up 4.81 ms, down 4.47 ms, reduce 0.95 ms, `NOEXP` 10.61 ms
  (the RED delta is inflated because skipping reduce perturbs the next layer's
  routing; the isolated reduce kernel is 0.0052 ms/layer).
* Isolated probe (`dev/probe_vfy`, 20 spread experts / 40 pairs, M=5):
  u4 gate/up per-pair 0.1339-0.1376 ms/layer -> ordered 0.1169-0.1190
  (pair-major CSR grid); down Q5_K 0.0659, Q6_K 0.0916; reduce 0.0052;
  GDN pre 0.0925; GDN recurrence 0.0506 with rollback snapshots / 0.0303
  without; GDN gated-norm+ssm_out 0.0495 ms/layer.
* Selftest `PF_Q4_MTP_SELFTEST=1` k=4 32 tokens: new and
  `PF_Q4_VERIFY_GU_ORD=0` are identical in both runs: without STATECMP both
  first diverge at idx=19 (margin 0.401), rows ok=18 bad=13 (near-tie<2: 3,
  max|margin| 12.82), stream 19/32; with `PF_Q4_MTP_STATECMP=1` both print
  statecmp `j=2: gdn=0.180912 conv=4.57589 ple=16.8538 (nhist 9 vs 9)` and
  rows ok=25 bad=6 (near-tie<2: 4, max|margin| 15.13), stream 26/32.

**Shipped:**

* `moe_u4_gateup_siluq_ord_launch` (`moe.cpp`; the existing per-pair fused
  u4/cb4 gate/up kernel templated on `ORD`): same work per work-group and the
  same per-pair dot / silu+quant epilogue, but the grid walks the router's CSR
  pair order (`pair[q]` -> original pair id) with the column block inner, so
  each pair's 16 blocks still stream its 1.3 MiB expert plane contiguously
  while the CSR list places all pairs of one expert next to each other (their
  duplicate weight read hits L2 instead of being scattered by token-major
  order).  Bit-identical per pair (unit test covers wg 512/1024 and slot map).
  Profile field `moe.vfy_gu_ord` (A770 1; Iris Xe/Arc 140V 0 unmeasured;
  unknown 0), env `PF_Q4_VERIFY_GU_ORD`, pinned in `test_dev_profile`.
* `moe_reduce_launch`: `top_k == 8` loads all eight rank rows up front and
  keeps the sequential j=0..7 accumulation order (bit-identical; avoids eight
  serial DRAM latencies on the 40-work-group verify grid).  Isolated kernel
  0.0052 ms/layer.

**Rejected (measured; removed from the branch):**

* Grouped-by-expert u4 gate/up (one WG per active expert x 32-channel block
  reading the plane once for all its pairs): first form spilled ~200 B/thread
  (52.7 vs 33.7 ms VBENCH); two-pass form 0.119 ms/layer vs 0.1165 old
  (load imbalance: a 5-pair expert makes the tail 5x a single-pair WG; the
  per-pair grid's 5 balanced waves win).
* Column-block-outer ordered grid: 30.71 vs 30.57 ms VBENCH (scatters 40
  experts' planes across the bank and loses contiguous streaming); replaced by
  pair-major CSR order above.
* Down M=3 HLOAD tile (case 63): probe Q5_K 0.0851 vs 0.0661, Q6_K 0.1200 vs
  0.0917 ms/layer (+29-30%; register pressure/occupancy), matching round-2's
  M=4 rejection.
* GDN projection C=1 (1024-thread WG, 128 subgroups x 1 column): 0.1039 vs
  0.0927 ms/layer (+12%; doubles activation SLM reads/staging even with 2x
  resident warps).
* GDN projection software prefetch of the next 32-group block: 0.0952 vs
  0.0924 ms/layer.
* GDN recurrence float4-lane mapping: 0.0796 vs 0.0513 ms/layer with snapshots
  and 0.0623 vs 0.0303 without (+50-105%); vector loads/register pressure lose.
* GDN recurrence prefetch of the next token's q/k: 0.0909 vs 0.0534 ms/layer
  with snapshots (+70%).
* GDN gated-norm+ssm_out split-K 2/4 warps per row: 0.0532/0.0590 vs 0.0493
  ms/layer (doubled per-WG activation staging + barrier); full unroll of the
  four K iterations: 0.2024 vs 0.0504 (spill); two-group double buffer:
  0.0680 vs 0.0494; RB=8/16 (smaller WGs): 0.0685/0.0525 vs 0.0495 (more
  staging work-groups).

**Tests / coverage / boundaries:**

* `test_dev_profile`: all checks OK (new `moe.vfy_gu_ord` pinned).
* `test_kernel_units_moe2` (Level Zero, `PF_SKIP_DPAS=1`): all units OK,
  including new `moe_u4_gateup_siluq_ord_launch` bit-exact vs the token-major
  launcher at wg 512/1024 and with the slot map.
* `python3 ci/check_arch_boundaries.py` clean; `ci/check_kernel_coverage.py`
  258/258 declared kernels unit-tested, only the pre-existing stale
  `qsa_pool_store_launch` row (not declared) failing as recorded.
* k sweep `bench_mtp2` k=1,2,4,6 at 32/128 tokens: mean_acc identical between
  `PF_Q4_VERIFY_GU_ORD=1` and `=0` (32t: 0.88/1.54/2.30/2.88; 128t:
  0.74/1.27/2.31/2.10).  End-to-end ms/token cells were dominated by
  concurrent-build host load on the shared box (e.g. k=4 128t 19.81 vs 16.16
  with the same mean_acc), so the VBENCH and isolated kernel numbers above are
  the attributable measurements.

## Round 15 — qwen4exp 35B MTP verify router CSR (2x A770 AOT acm-g10, oneDNN 2026.1, 2026-12-20)

Scope: the MTP-verify (M = k+1 = 2..9) router CSR path and the remaining
HC/shared/PLE dense pieces of qwen4exp 35B.  Baseline merged HEAD `0eb8a6c`;
harness `dev/bench_mtp2.cpp`, layer map `0-19:gpu.0,20-39:gpu.1`, env
`PF_PREFIX_CACHE=0 PF_HEAD_U4=0 PF_MOE_DOWN_I8=0 PF_Q4_MTP_DRAFT=1
PF_Q4_MTP_DRAFT_FILE=<Q8_0 sidecar> PF_Q4_MTP_K=4 PF_Q4_NOQSA=1`.

### Fresh attribution (`PF_Q4_MTP_VBENCH=5,1`, wait-isolated phases)

The phase timers add a host wait per stage, so the sum is inflated
(`q4ph` sum ~18-22 ms on a 30.4 ms forward); the relative split and the
isolated probes below are the actionable numbers.  At n=5:

| piece | measurement |
|---|---|
| verify forward VBENCH (no waits) | **30.44 ms** baseline (30.50/30.40/30.42) |
| router logits (isolated probe, 256 f32 experts x 2048, M=5) | 31.4 us/layer -> ~1.26 ms/forward |
| standalone CSR build (isolated probe, 40 pairs, 256 experts) | **35.2 us/call** -> ~1.41 ms/forward |
| router selection + activation quant | selection ~0.27 ms; `moe_actq_launch` 4.3 us/layer |
| HC down rows (isolated probe) | 14.9-15.1 us/sublayer |
| HC up+mix+inject (isolated probe) | 18.4 us/sublayer |
| shared gate/up + down (round-14 isolated) | 14.7 + 7.9 us/layer |
| wait-isolated q4ph/q4vph shares | HC gemv 4.9 (lo 2.1 / up 2.8) + comb 1.4; GDN 7.6; attention 2.5; shared 3.1; routed gu 6.35 + dn 4.65; PLE 0.5; emb+xc 0.5 |

The single largest fixable residual in scope was `moe_csr_build_launch`: it
ran a serial `tid == 0` prefix/active-compaction loop with 256 sequential
global stores in one 256-thread WG (35 us/call, ~1.4 ms of a 30.4 ms verify
forward).

### What shipped

* **Parallel CSR prefix + active compaction** in `moe_csr_build_launch`
  (`src/backend/gpu/kernels/moe.cpp`): when `n_expert <= WG (256)` the
  per-expert counts are scanned with warp `shift_group_right` scans, cross-warp
  offsets through SLM, and `off`/`active`/`n_active` written in parallel
  (`off[e]` and the ascending `active` list are bit-identical to the serial
  loop); `hist` is reset in place for the existing atomic pair scatter.
  `n_expert > WG` keeps the serial fallback.  This path is used by prefill
  and multi-row verify routing (the single-token decode path already uses the
  fused router's parallel CSR).

### Engine A/B

Verify forward (`PF_Q4_MTP_VBENCH=5,50`), same session, interleaved baseline vs
new binary: baseline **30.50 / 30.40 / 30.42 ms** vs new **29.43 / 29.45 /
29.42 ms** -> **-1.01 ms/forward (-3.3%)**, consistent across three pairs.

End-to-end `bench_mtp2` k=4, 128 tokens, `PF_Q4_MTP_TIME=1`, adjacent cells:
new **15.86 ms/token** (cycles 39, mean_acc 2.31, draft 7.49, verify 31.02,
cyc 39.03) vs baseline **17.98 ms/token** (cycles 39, mean_acc 2.31, draft
7.60, verify 32.08, cyc 40.18).

k sweep with the new path (`PF_Q4_MTP_TIME=1`, one process per token count):

| ntok | k | ms/token | cycles | mean_acc | draft | verify | cyc ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 1 | 47.09 | 17 | 0.88 | 3.62 | 27.10 | 32.75 |
| 32 | 2 | 32.54 | 13 | 1.54 | 5.26 | 29.87 | 37.24 |
| 32 | 4 | 35.06 | 10 | 2.30 | 11.60 | 34.98 | 49.90 |
| 32 | 6 | 33.14 | 8 | 2.88 | 15.36 | 39.84 | 57.16 |
| 32 | 8 | 36.13 | 8 | 3.12 | 20.74 | 49.53 | 72.55 |
| 128 | 1 | 20.11 | 73 | 0.74 | 2.07 | 22.83 | 25.30 |
| 128 | 2 | 17.51 | 56 | 1.29 | 3.86 | 26.66 | 30.98 |
| 128 | 4 | 15.86 | 39 | 2.31 | 7.49 | 31.02 | 39.03 |
| 128 | 6 | 18.46 | 38 | 2.37 | 11.13 | 37.09 | 48.85 |
| 128 | 8 | 24.14 | 42 | 2.10 | 14.90 | 45.90 | 61.47 |

(The 32-token cells include the cold prefill/draft inflation; the 128-token k=4
row is the comparable cell.)

### Host CPU / memory

* The quant fold removes **one host launch per layer** (the separate
  `moe_actq_launch`): **-40 launches per verify forward** (40 layers; the
  extra quant work-groups ride the existing router-logits launch).  At the
  normal-queue ~5.5 us/launch submission cost recorded in `AGENTS.md`, that
  is **~0.22 ms/forward of host CPU** accounted; the measured VBENCH
  -0.28 ms/forward is consistent with the device-side launch/overlap win plus
  that submission saving.  The multi-token logits grid is the same launch and
  the same buffers.
* **VRAM / RAM delta: 0 bytes** — no new device or host allocations, no
  buffer resizes, no profile fields; `PF_MEM_REPORT` accounting is unchanged
  and `PF_Q4_VERIFY_RTQ=0` restores the pre-change launch count.

### Quality

`PF_Q4_MTP_SELFTEST=1 PF_Q4_MTP_STATECMP=1`, k=4, 32 tokens: first divergence
at emitted idx=19 with margin **0.263** (<2 near-tie); rows `ok=25 bad=6`
(near-tie<2: 4, max|margin| 14.84), stream 26/32, first_diff=19 — identical to
the baseline cell; `statecmp` values unchanged (conv d0
1.90735e-06, d1 0.0584047/1.23462/0.656623, j=2 gdn=0.176522
conv=4.57589 ple=16.8538).  The CSR outputs (`off`, `cur`, `active`,
`n_active`, pair multiset/order) are bit-identical.

### Rejected / measured dead ends

* **HC down 1024-thread two-column rows kernel** (halves activation L2
  traffic, 4096 warps): warmed isolated probe neutral/slower (15.1 -> 15.1-15.3
  us, 512-thread one-column 13.66 us is ~9% but below forward noise); full
  forward A/B 30.42 -> 30.73/30.77 ms.  Reverted (the earlier 25.8 -> 15.9 us
  probe was a clock-warmup artifact).
* **Shared down + gate-add fusion**: every down WG repeats the 2048-wide gate
  dot (64x duplicated L2 traffic); full forward 30.4-30.8 -> **32.5-33.65 ms**.
  Reverted.
* **Shared gate/up NC=8** (`PF_Q4_VFY_SHARED_GU_NC=8`): 30.45 vs 30.42 ms
  neutral; NC=4 kept.
* **HC combine WG 512 / 256** (`PF_Q4_HCN_WG`): 29.56 / 29.91 vs 29.45 ms
  default 1024; kept 1024.
* **Router logits tiled variants** (isolated probe, M=5, warmed): GEMV 31.4 us
  vs MT5 EB1 34.2, MT5 EB2 35.7, token-major EB2 31.7, EB4 34.0, EB8 112.5,
  EB16 800 us; MT5 EB4 spills (636 us).  GEMV kept.
* **HC up prequantized lo without per-WG SLM quant**: 17.7 vs 18.4 us isolated,
  but needs a separate quantizer launch (~4 us) -> net loss.
* Round-14 dead ends (shared W1/W2/W8, prequant shared, HC up two-warp/column,
  HC down chunked/SLM) were not retried.

### Memory / host accounting (performance-neutral)

* `q4_verify_hist_` stores one GDN snapshot stride per verify row.  Forward
  sets `pc_row_slot[t] = t` only for `t + 1 < n` and rollback reads row
  `j < k <= n-1`, so with `n_max = kMaxVerifyRows = 9` only rows 0..7 are
  reachable — the ninth row was never written or read.  Allocated rows 9→8:
  one `[n_gdn_dev][gdn_per+conv_per]` stride per card saved.  On the 35B split
  (15 GDN layers/card, per layer 524288+24576 floats): **32.93 MB/card,
  65.86 MB (62.8 MiB) total VRAM**, measured in the MTP init log:
  `GPU draft on device 1: ... 1470.0 MiB device` → **1407.2 MiB device**
  (-62.8 MiB).  The 104 GiB model (36 GDN layers) saves one full row across
  all its GDN layers (~79 MB).
* Verify-only GDN planes `gdn_bg`, `vfy_xq`, `vfy_asa` were sized for `kMaxT`
  (32) rows while verify caps at `kMaxVerifyRows` (9): allocated 9 rows.
  Accounted `dev_used_bytes_` saving per card: 23×(4096 + 128×2 + 2×32×4) =
  105,984 B; **0.21 MB total across two cards**.
* Output unchanged: 512-token k=4 hash `e5f250b4718b899f`, 12.29 ms/token,
  mean_acc 2.50, cycles 147; k=8 16-token smoke ok (3 cycles, mean_acc 5.33).
* Further opportunity (not shipped; MTP init/cache-key owner): `q4_verify_hist_`
  rows, `q4_verify_qsave_` rows and the verify-head buffers (`vxn0/vlo0/
  vgate0/vhout0/vlogits/varg_buf0`, and `vhout1/vlogits_hi/varg_buf1`) are
  still sized for k=8 (9 rows) even with the default k=4 (5 rows).  Sizing to
  the resolved k+1 (keeping a 9-row path for `PF_Q4_MTP_VBENCH`/k=8) would
  save a further ~251 MiB/card from `q4_verify_hist_` (8→4 rows), ~1.9 MiB/
  card from `qsave`, and ~2.5 MB of head rows — about 257 MiB (270 MB) on the
  35B.  Needs the cache key to include the row count and a grow path if k
  changes between requests.

### Tests / coverage

* `test_kernel_units`: all units OK, including `moe_csr_build_off/cur/active/
  n_active/pair` and `q4_vfy_shared`, `q4_vfy_hc`, `q4_hc_down_rows M2/5/9`.
* `test_moe_kernels`: all MoE kernel stages OK; router decode CSR+quant fused
  bit-identical; router_fused/router_shared bit-identical.
* `test_dev_profile`: all checks OK.
* `python3 ci/check_arch_boundaries.py` clean; `ci/check_kernel_coverage.py`
  257/257 declared kernels unit-tested, with only the pre-existing stale
  `qsa_pool_store_launch` map row failing.
* No new env/profile fields (the CSR parallel scan is unconditional for
  `n_expert <= 256`).

## Round 4 — qwen4exp 35B MTP verify GDN/attention SG=16 geometry (2x A770 AOT acm-g10, oneDNN 2026.1, 2026-12-21)

Config: external Q8_0 sidecar `mtp-Qwen4-35B-A3B-Q8_0.gguf`, model
`Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`, map
`0-19:gpu.0,20-39:gpu.1`, env `PF_PREFIX_CACHE=0 PF_Q4_MTP_DRAFT=1
PF_Q4_MTP_DRAFT_FILE=<sidecar> PF_Q4_MTP_K=4 PF_Q4_MTP_TIME=1` (no
`PF_HEAD_U4`/`PF_Q4_NOQSA`; defaults are SG=16 and the old attention split
schedule). Box load during the runs varied 3–20 (sibling jobs); clean adjacent
pairs are quoted and the contended cells are called out.

### Shipped: SG=16 verify GEMV geometry (bit-identical)

`decode.verify_sg` is a device-profile field (A770 16; Iris Xe/Arc 140V/unknown
8, INHERITED; env `PF_Q4_VERIFY_SG` overrides) and selects the MTP-verify
grouped-int8 GEMV width in `src/backend/gpu/kernels/q4_verify.cpp`:

* `q4_verify_i8_gemv_c2_sg16_impl<M, 512>`: a 16-lane subgroup owns two columns;
  each 32-value group is split across a lane pair (16 B = 4 dp4a each, integer
  dot sum exact), the even lane accumulates the group term in SG=8's lane/group
  order, and the 16-lane `reduce_over_group` with odd lanes zero has the same
  tree as the 8-lane reduction.  Work-group column block halves from 128 to 64,
  doubling resident warps for wo (2048 rows: 16→32 work-groups).  The host
  requires every segment row count even so a subgroup's two adjacent columns
  always share one segment; the kernel keeps one compact copy of that segment's
  metadata (the first array-of-segments SG=16 version spilled: 128 regs,
  around 8 spilled, 94–121 us vs 49 us).
* `q4_gdn_verify_pre_sg16_impl<M>`: SG=16 at TX=1024 with the same 128-row
  work-group / 64 subgroups, so the norm-group and special-coefficient work-group
  mapping is unchanged.  The RMS norm keeps the SG=8 channel partition (4
  chunks of 32 channels, 4 per lane) and reduces each 8-lane half through two
  builtin `reduce_over_group` calls with the other half zeroed (a hand-rolled
  3-mask shuffle chain differed by 1 ulp on rows 3–4: 627/40960 entries, max
  6e-8).

Isolated interleaved A/B (same process, warmed, A770):

| kernel | SG=8 (us/call) | SG=16 (us/call) | delta |
|---|---:|---:|---:|
| gdn_pre M5 (35B) | 93.63 | 86.19 | -7.44 |
| attn qkv M5 (9216x2048) | 76.45 | 73.01 | -3.44 |
| attn wo M5 (2048x4096) | 49.99 | 41.40 | -8.59 |

Per verify forward that is 30×7.44 + 10×3.44 + 10×8.59 = **-0.34 ms**.
The ssm_out `q4_gdn_norm_quant_gemv_rows_launch` row kernel stays SG=32: its
reduction tree differs from the SG=32 row kernel (isolated 50.81→47.86 us with
SG=16, but not bit-exact), so that path was removed.

### Correctness

* `test_kernel_units_native`: new assertion `q4_verify_gemv SG16==SG8` passes
  bit-exact on all three segments; both SG=8 and SG=16 runs pass the GDN
  reference checks (M=2 and M=5); `q4_gdn_norm_rows` both arms OK.
* Pre output hashes (synthetic 35B geometry, M=5, K=2048) are identical between
  SG=8 and SG=16 for qkv/gate/beta/alpha/conv_out/conv_state/qsave/snapshot;
  conv_out hash `605a29cafdb62bce`.
* Model token stream hashes are identical between SG=8 and SG=16 at 32, 128 and
  512 tokens (512: `e5f250b4718b899f`; 128: `a2466828d6e0942b`).
* `PF_Q4_MTP_SELFTEST=1 PF_Q4_MTP_STATECMP=1` k=4 32 tokens is identical for
  SG=8 and SG=16: first divergence idx=22 margin **0.131** (<2 near-tie), rows
  `ok=30 bad=1` (near-tie<2: 1, max|margin| 0.13), stream 31/32; statecmp conv
  d0 1.90735e-06, d1 0.118846/1.43883/0.925874, j=2 gdn 0.17393 conv 4.5263
  ple 12.5876 (hist 9 vs 9), identical to SG=8.

### End-to-end (hash and acceptance unchanged)

`bench_mtp2`, 512 tokens, k=4, `PF_Q4_MTP_TIME=1`, adjacent cells:

| config | hash | ms/token | cycles | mean_acc | draft | verify | cyc ms |
|---|---|---|---:|---:|---:|---:|---:|
| SG=8 | `e5f250b4718b899f` | 12.32 / 12.31 | 147 | 2.50 | 8.55 / 8.57 | 31.31 / 31.36 | 40.13 / 40.20 |
| SG=16 | `e5f250b4718b899f` | **12.24 / 12.19** | 147 | 2.50 | 8.55 / 8.57 | **30.97 / 30.97** | 39.79 / 39.81 |

128 tokens, k=4, clean adjacent pair: SG=8 15.74 ms/token (verify 31.19, cyc
39.00) vs SG=16 **15.55 ms/token** (verify 30.66, cyc 38.42), both hash
`a2466828d6e0942b`, mean_acc 2.10, cycles 41.  (An earlier 128-token pair under
load averaged 19.16 vs 21.34 ms/token with the same hash; box contention, not a
kernel delta.)

`PF_Q4_MTP_VBENCH=5,20`: clean pair SG=8 29.45 vs SG=16 29.27 ms/forward
(-0.18 ms); another pair under load was 32.02 vs 32.50 (box drift).

### Rejected / measured dead ends (round 4)

* **Verify attention split-count schedule** (optimum `nsp ~
  dec_base*sqrt(depth/div)*0.5*sqrt(5/n_tok)`, floor 8): isolated classic
  core+combine n=5 d40 nsp4 46.9 → nsp12 43.0 us; d160 nsp4 99.8 → nsp12 62.3 /
  nsp16 61.6 us; d520 nsp16 105 → nsp24 95 us.  The changed split count changes
  the fp softmax reduction order; in `bench_mtp2` 512 tokens k=4, SG=8+Sched1
  hashed `4b071d78aa415a48` with mean_acc **1.79** (183 cycles, 15.35 ms/token)
  and SG=16+Sched1 15.39 ms/token (1.74, 187 cycles) vs 12.33 ms/token and
  mean_acc 2.50 — a near-tie branch to a lower-acceptance continuation.  Not
  shipped; the old floor-4 / one-per-32-keys schedule is kept (`PF_Q4_MTP_ATTN_NSP`
  still pins a count).  The same branch effect is why no non-bit-exact verify
  change is shipped by default.
* **Fused verify attention** (one work-group per row/token/head, one warp per
  split, SLM split reduction with `attn_combine`'s max/exp order, gate applied):
  unit-tested bit-identical to `attn_launch(nsp)+attn_combine` across f16/f32/
  bf16, n=2/3/5, pos 0/40/160/520, nsp=4..32 (max|exp| 0.00543, max|diff|=0;
  i8 declines).  With the required `reqd_sub_group_size(32)` attribute it is
  neutral-to-slower: n=5 d160 nsp16 fused 61.8 us vs classic core 41.5 +
  combine 19.8 = 61.3 us; the 80 work-groups (512/768 threads) leave a wave
  tail and the in-WG barrier cancels the saved combine launch/partials traffic.
  Removed.  (An earlier 24 us reading came from a build missing the
  subgroup-size attribute, i.e. a broken half reduction.)
* **Recurrence float4 state/snapshot layout** (lane*4+j columns, float4
  loads/stores, same snapshot layout): AOT standalone with snapshots 101.2 vs
  101.0 us, no snapshots 84.5 vs 84.2 us (bit-exact mode; arithmetic order
  groups columns differently) — neutral, not shipped.
* **Prequantized ssm_out row GEMV in SG=16/C=2**: isolated 50.81→47.86 us for
  the same geometry as wo, but its accumulation/reduction tree differs from the
  SG=32 warp-per-row kernel (not bit-exact; branch risk) and it is only
  ~0.09 ms/forward; removed.
* **C=1 SG=16 geometry for wo/ssm_out**: AOT standalone wo 37.64 vs 38.27 us,
  prequantized 38.11 vs 38.55 us (vs C=2) — neutral; activation reload cancels
  the doubled warps.
* **Hand-rolled 8-lane XOR permutation tree for the SG=16 pre RMS norm**:
  IGC reassociated the chain differently from the builtin; conv_out differed by
  1 ulp on 627/40960 entries (max 6e-8, rows 3–4), which was enough to branch
  the 512-token stream.  Replaced by two builtin `reduce_over_group` calls with
  one 8-lane half zeroed (bit-exact; hash matched).

### Tests / coverage

* `test_kernel_units_native`: all units OK (incl. `q4_verify_gemv SG16==SG8`
  3 segments, `verify_gdn M2/M5 sg8/sg16`, `q4_gdn_norm_rows`).
* `test_kernel_units`, `test_kernel_units_attn2`: all units OK.
* `test_dev_profile`: all checks OK (pins `decode.verify_sg` A770 16, other/unknown 8).
* `test_model_profile`, `test_arch_ops`: all checks OK.
* `test_decode_vs_prefill` (0.8B): all 8 length cases OK.
* `python3 ci/check_arch_boundaries.py`: OK; `ci/check_kernel_coverage.py`:
  259/259 declared kernels unit-tested with only the pre-existing stale
  `qsa_pool_store_launch` map row failing.

## Round 4 — qwen4exp 35B MTP verify HC/shared micro-tuning (2x A770 AOT acm-g10, oneDNN 2026.1, 2026-12-21)

Scope: verify HC combine/down/up and the shared expert; GDN/attention,
routed experts/router and the draft are sibling scopes. Harness `bench_mtp2`
external Q8_0 sidecar, map `0-19:gpu.0,20-39:gpu.1`, env
`PF_PREFIX_CACHE=0 PF_Q4_MTP_DRAFT=1 PF_Q4_MTP_DRAFT_FILE=<sidecar> PF_Q4_MTP_K=4 PF_Q4_MTP_TIME=1`
(default head split + dense). The box was noisy across processes (VBENCH n=5
reps=10 drifted 29.2-31.0 ms while siblings built/ran), so kernel numbers come
from interleaved same-process probes (`dev/probe_ab.cpp`) and full-forward
deltas from an in-process alternating harness (`dev/bench_ab.cpp`, 30 reps per
block, configs ABBA).

Shipped (all verified against the pre-change copy in the same process):
* **Shared verify gate/up `vfy_shared_gu_nc` A770 4 -> 8.** Same kernel, bit-identical output (new `q4_vfy_shared h8` unit case). M=5 M-row gate+up probe 20.27 -> 17.80 us (M=2 15.78 -> 14.30, M=9 22.16 -> 17.90); one WG quantizes the mixed activation once for 8 columns instead of twice for 4. Full verify `VBENCH n=5,10` 29.27 -> 29.17 ms. `PF_Q4_VFY_SHARED_GU_NC` still overrides; `shape.vfy_shared_dn_nc` A770 32 unchanged.
* **HC down `asa` hoist** in `q4_hc_down_quant_rows_impl`: per-row half-to-float conversion before the dp4a chain (bit-identical; same reduction order). Probe M=5 15.12 -> 13.51 us/sub (`R=1` copy), M=2/M=9 also included in `q4_hc_down_rows` unit test. Expected ~0.13 ms/forward at 80 sublayers.
* **HC up scale hoist** in `hc_up_mix_impl`: `vfy_h2f(wsv)` and the per-row `asa` conversion outside the M dp4a chain (bit-identical, probe max|diff|=0). Probe M=5 19.11 -> 18.85 us/sub; ~0.02 ms/forward.
**Verify-only scratch sizing (performance-neutral, VRAM).** `hc_xq`/`hc_asa` (HC verify `combine_norm_quant` -> M-row down) and `vfy_xq`/`vfy_asa` (GDN verify gated_norm+quant) are only written by the verify path (M = 2..9, `kMaxVerifyRows = 9`) and by single-token decode (row 0); prefill never arms them. They were sized `kMaxT = 32` rows (`kMaxB` for HC). Sized to `kMaxVerifyRows` rows: on the 35B (`hc_dim=8192`, `d_inner=4096`) per card `(32-9)*8192 + (32-9)*256*2 + (32-9)*4096 + (32-9)*128*2 = 300,288 B`, i.e. 600,576 B (0.573 MiB) across two cards (0.9 MiB on 2 cards for the 104 GiB file's hc_dim 10240). `PF_MEM_REPORT=1`: dev 0 own 12385 -> 12384 MB (rest 12374 -> 12373; dev 1 unchanged at that rounding), driver_free 2978 -> 2979 MB. No host RAM/CPU/launch-count delta; peak RSS was unchanged within run noise (35,773,468 vs 35,773,576 kB, +108 kB). `VBENCH n=5` 29.71 ms/forward (before 29.97 in the same session); `VBENCH n=9` still runs (46.80 ms/forward).

Total shipped ~0.25 ms of `VBENCH n=5`; every kernel output is bit-identical to HEAD a446544. Final `VBENCH n=5,10` 29.14 ms/forward (box drifted 29.2-31.0 across sibling builds). `PF_Q4_MTP_SELFTEST=1` k=4 32 tokens: first divergence idx=21 margin=0.019 (<2, near tie), rows ok=20 bad=11 (near-tie<2: 3, max|margin|=12.97); `PF_Q4_VFY_SHARED_GU_NC=4` prints the identical selftest line (the shared nc=8 change is bit-identical).

Rejected (same-process probes):
* Cooperative combine+norm+quant + down + up+mix+inject for M=2..9: a 32x1024 persistent grid needs two grid barriers; an empty 32x1024 kernel with the decode barrier measured 5.6 us + 4.1 us/barrier (two barriers = 8 us), equal to the two launches saved; decode round-12 was already neutral with the same trade.
* Down rows per WG R=2/R=4 (same arithmetic/reduction, xq loaded once per thread): 21.8/49 us vs 16.3 us; halving the work-group/warp count loses latency hiding and R4 spills.
* Vector `uint4` loads for `xq` in down/up: down 15.1 -> 15.1 us (JIT `vldq` 16B/lane at stride 32 B halves sector use; scalar coalesced 4 B loads hit L1), up neutral 19.2 -> 19.2 us; reverted.
* Up `G=4` 2-channel warp mapping (lane = channel*16 + stream*4 + glane, 64 WGs x512): 3x slower (half warps, 136-reg spill) and not exact.
* Fold inject pairs into mix WGs (128 WGs instead of 128+10): adds pair time to the slower WGs (probe +5.3 us/sub); the separate inject WGs already ride in spare occupancy.
* Fold shared gate-add into `hc_combine_norm_quant` (new fused kernel, prefetched or all-thread parallel gate dot): fused combine+gate probe 9.46 us vs combine 7.69 us (+1.8 us), while the in-process alternating full-forward A/B was neutral (gate fusion 30.03 ms vs old 29.90 ms average; `PF_Q4_VFY_GATE_FUSE=1` slightly slower), and the parallel gate changes the dot's float order. Not shipped; `forward.cpp`/`kernels.h` reverted.

## MTP round 4 — qwen4exp 35B verify router quant fusion + expert-major logits (2x A770 AOT acm-g10, oneDNN 2026.1, 2026-12-21)

Scope: MTP-verify (n_tok = k+1 = 2..9) routed experts and router in
`src/backend/gpu/kernels/moe.cpp` + `src/engine/arch/qwen4exp/forward.cpp`.
Baseline merged HEAD `a446544`; harness `dev/bench_mtp2.cpp`, external Q8_0
sidecar, model `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`, layer map
`0-19:gpu.0,20-39:gpu.1`, env `PF_PREFIX_CACHE=0 PF_Q4_MTP_DRAFT=1
PF_Q4_MTP_DRAFT_FILE=<sidecar> PF_Q4_MTP_K=4` (plus `PF_Q4_MTP_VBENCH=5,10`
or `PF_Q4_MTP_TIME=1` for the cells below).  One process per cell, adjacent
cells in the same session.

### What shipped

* **Verify token-row quantization folded into the router logits GEMV**
  (`PF_Q4_VERIFY_RTQ`, default on).  `moe_router_logits` previously quantized
  only a decode's single row (`n_tok == 1`); the verify ran a separate
  `moe_actq_launch` (`quant_x()`) every layer.  The GEMV now appends
  `n_tok * (n_embd/32)` one-warp work-groups that reproduce
  `moe_actq_launch`'s exact arithmetic (same f16 scale rounding and `xs`
  sum), and `forward.cpp` skips `quant_x()` when the router did it.  A decode
  keeps the old `router_fused` rule; `PF_Q4_VERIFY_RTQ=0` restores the
  separate launch for A/B.
* **Expert-major router-logits grid for multi-token rows**
  (`moe_router_logits`, `n_tok > 1`): work-groups are ordered `e * n_tok + t`
  instead of `t * n_expert + e`, so the n_tok warps reading the same 8 KB
  expert row are scheduled together.  Each warp still owns the same (t, e)
  and the same ascending-K lane order / `sg_sum` butterfly, so logits are
  bit-identical.  Isolated probe (256 f32 experts x 2048, M=5, 500 launches):
  token-major **21.48 / 25.64 us** vs expert-major **18.13 / 21.37 us**
  (~15% faster).

### Engine A/B

Verify forward (`PF_Q4_MTP_VBENCH=5,10`): baseline **29.42 / 29.43 ms** vs new
**29.14 / 29.16 ms** -> **-0.27 / -0.28 ms/forward (-0.9%)** across two
interleaved pairs.  New with `PF_Q4_VERIFY_RTQ=0` (expert-major logits only):
**29.33 ms** (-0.10 ms); the quant fusion contributes ~-0.18 ms and the
logits ordering ~-0.10 ms.  End-to-end `bench_mtp2` k=4 with
`PF_Q4_MTP_TIME=1`: 128 tokens **15.63 -> 15.60 ms/token**; 512 tokens
**12.36 -> 12.27 ms/token** (-0.09 ms/token, -0.7%).

### Quality

`PF_Q4_MTP_SELFTEST=1 PF_Q4_MTP_STATECMP=1`, k=4, 32 tokens: baseline and new
are **identical** — first divergence emitted idx=22 margin **0.131** (<2
near-tie), rows `ok=30 bad=1 (near-tie<2: 1, max|margin|=0.13)`, stream 31/32;
statecmp conv d0 `1.90735e-06`, d1 `0.118846 / 1.43883 / 0.925874`, j=2
`gdn=0.17393 conv=4.5263 ple=12.5876`.  The logits mapping and the folded
quantizer are bit-identical arithmetic.

### Rejected / measured dead ends

* **Grouped M=2 u4/cb4 verify gate/up** (one WG per active expert tile, two
  CSR pairs sharing the 1.3 MiB expert plane): every variant with two dot
  chains in one loop spilled under IGC's 128-GRF/SIMD32 limit —
  22.3 KB SLM + tile loop spill 356 B -> VBENCH **59.98 / 61.84 ms**; 20 KB
  SLM + activation-reuse + straight-line even-slot grid spill 356 B (cb4
  60-92 B) -> **57.32 ms**; separate per-row loops (no spill, metadata shared)
  probe **0.1144 vs 0.1021 ms/layer (+12%)**.  A 16-lane-half split (one dot
  per lane, weight broadcast across halves, XOR-permuted row-1 SLM for
  conflict-free banks, no spill) probed **0.121-0.123 vs old 0.102-0.123
  ms/layer** (neutral to 18% slower): the routed kernel is issue/occupancy
  bound, not weight-bandwidth bound, so sharing the plane did not pay.
  Reverted (the `moe_router_logits` A/B and all kernel unit tests are back to
  the merged kernels).
* **One-warp-per-expert multi-token logits GEMV** (bit-identical, 5x less
  weight traffic): full verify 31.81 vs 30.31/29.24 ms — only 256 warps
  under-fill the 512-EU card; 2-token/warp probe 22.9/26.4 us vs 21.5/25.6 us
  token-major.  Removed.
* **Down tile overrides** on the verify: default 29.42/29.26 vs
  `PF_MOE_CFG_DEC=61` 29.80, `=62` 30.91, `PF_MOE_CFG_DEC_MULTI=59` 31.94 ms;
  current case-62 default kept.

### Tests / coverage

* `test_kernel_units_moe2` (`PF_SKIP_DPAS=1`, Level Zero, AOT): all units OK
  (grouped down hoist M=2 types 13/14 bit-exact, row GEMVs within tolerance,
  `test_kernel_units_moe2: all units OK`).
* `test_moe_kernels`: all MoE kernel stages OK; `router_fused` bit-identical,
  `router_shared` n=32 bit-identical.
* `test_dev_profile`: all checks OK (no profile fields changed; the two
  round-4 changes are algorithm/env only: `PF_Q4_VERIFY_RTQ` default on).
* `python3 ci/check_arch_boundaries.py` clean; `ci/check_kernel_coverage.py`
  259/259 declared kernels unit-tested, failing only on the pre-existing
  stale `qsa_pool_store_launch` map row (no new launcher).

## MTP round 4 — draft block grouped-int8 dense path (2026-12-21)

2x A770, AOT acm-g10, oneDNN 2026.1, `bench_mtp2`, external sidecar
`mtp-Qwen4-35B-A3B-Q8_0.gguf`, map `0-19:gpu.0,20-39:gpu.1`, env
`PF_PREFIX_CACHE=0 PF_Q4_MTP_DRAFT=1 PF_Q4_MTP_DRAFT_FILE=<sidecar> PF_Q4_MTP_K=4 PF_Q4_MTP_TIME=1`.

**What changed (draft scope).** Dense Q8_0 sidecar tensors (`wq/wk/wv/wo`, shared gate/up/down,
HC down/up for hca/hcf/hc_head, `eh_proj`, `hc_head` down/up) are uploaded as grouped-int8
planes (`w8` row-major int8, `wsc` g-major f16 per-32 scales; lossless Q8_0 bytes, activation
quantized per 32-group as the trunk decode does). Routed experts stay raw Q8_0. With the planes:
`eh_proj` = `moe_actq_launch` + `i8_grp_gemv_rows_multi_launch` M=4 (weight read once), q/k/v one
3-segment fast launch, shared gate+up one 2-segment launch; `PF_Q4_MTP_ROUTER_FUSE` folds router
logits+quant+shared gate/up and selection+CSR+shared down into `moe_router_launch`'s two A770
launches; `PF_Q4_MTP_HC_FUSE` (35B geometry) uses `q4_hc_combine_down_launch` (res/res2 ping-pong)
and `q4_hc_up_mix_inject_launch`; `PF_Q4_MTP_COMMIT_PIPE` ping-pongs pinned cat/step_info slots for
prompt staging with no per-token `q.wait()`. `PF_Q4_MTP_I8GEMV=0` restores the old raw path.

**Measured (quiet box, interleaved).**

| cell | old | new | note |
|---|---|---|---|
| k=4 draft ms/cycle | 7.30-8.30 | 6.57-7.71 | -7 to -10% |
| k=4 cycle ms/cycle | 38.74-39.93 | 37.97-39.29 | verify 31.0-31.3 unchanged |
| 29-token stage ms | 11.6-11.7 | 7.3-7.6 | -37% (commit 0.33 -> 0.18 ms/step host) |
| 128 tokens total ms | 2002.6 (cyc 1588.2, acc 2.10) | 1964.2 (cyc 1518.7, acc 2.25) | same stream hash `a2466828d6e0942b` |
| 512 tokens total ms | 6286.5 -> 12.28 ms/tok (cyc 39.93, acc 2.50, hash `e5f250b4718b899f`) | 7012.4 -> 13.70 ms/tok (cyc 39.29, acc 2.04, hash `b5e80ceb4ab992d7`) | draft 8.30 -> 7.71, stage 11.6 -> 7.3; 512 greedy branch is a near tie (see below) |
| k=1/2/6/8 128 ms/cycle (new) | — | 30.1 / 37.1 / 47.9 / 60.0 | k=4 38.0-38.4 best; k8 `CACHE=0` ok (21.4 ms/tok) |

**Quality.** Teacher-forced sidecar (`test_q4exp_mtp_accept`, GPU): 137/239 = 57.3% both at
ctx 256; ctx 560 old 462/543 = 85.1% vs new 461/543 = 84.9% (identical text, step0 123/136 both,
step1 118 vs 117, step2 same, step3 same). Selftest k=4 32 tokens: new first diff idx22 margin
0.131 (<2), rows ok=30 bad=1 near-tie 1; old first diff idx21 margin 0.019, rows ok=20 bad=11
near-tie 3 max margin 12.97. Draft-vs-target differs by activation quantization only; emitted
streams match through 128 tokens, then the 512-token greedy stream branches at a pre-existing
near tie (hash changes e5f2 -> b5e8, mean_acc 2.50 -> 2.04). Per-cycle work is faster on both
branches; the 512 wall difference is the branch, not draft speed.

**Graph seed race (fixed).** `q4_mtp_generate` copies device-0 `b.res[j]` -> pinned ->
`st.res` on device 1 and then replays the draft command graph; the graph replay did not inherit
the prior queue H2D copy as a dependency, so graph and direct launches diverged after ~300
tokens (400 tokens: graph `ec225f45...` vs direct `eca1b0e1...`; after waiting the seed copy
both `eca1b0e1...`; 512 both `b5e80ceb...`). The seed copy is now waited (`ev1.wait()`), as is the
pre-loop seed copy. The residual staging stays at 0.1 ms/cycle.

****Memory/host (precision-neutral addendum).** `mtp_verify_ensure()` allocates the verify/rollback buffers
(`q4_verify_hist_`, `q4_verify_qsave_`, `q4_verify_convsave_`, verify-head `vxn/vlo/vgate/vhout/vlogits` and pinned
staging) for the request's `k+1` rows instead of the compile-time `kMaxVerifyRows=9` ceiling, growing on demand
without freeing the cached weights/KV. `PF_Q4_MTP_TIME=1` accounting, 2x A770 sidecar: persistent draft base
881.1 MiB device; k=4 verify buffers 328.1 MiB -> **draft state 1209.2 MiB vs 1470.2 MiB (-261.0 MiB, -17.8%)**,
verify region 589.1 -> 328.1 MiB; k=8 unchanged at 1470.2 MiB; k=4 -> k=8 growth in one process re-ensures in
5.8 ms. Pinned host verify staging 72 -> 40 KiB at k=4. Streams are bit-identical (128 hash `a2466828d6e0942b`,
400 hash `eca1b0e1682031b6`), selftest (idx22 margin 0.131) and STATECMP unchanged, k=8 `CACHE=0` 21.5 ms/tok,
VBENCH n=3 24.99 ms. Host CPU: commit staging host wall 0.33 -> 0.18 ms/step (252 commits in `test_q4exp_mtp_accept`),
29-token staging 11.7 -> 7.4 ms, draft block ~35 -> ~23 kernels/step with gemv descriptor copies removed; weight
allocation count 28 -> 42 for the same bytes (grouped-int8 planes per tensor).

Rejected.** `i8_grp_gemv_rows_fast_launch` (RB=32 work-group, M activation rows staged in SLM,
R=1/2/4 output rows per warp) was implemented and unit-tested bit-identical to
`i8_grp_gemv_rows_multi_launch`, but `VHEAD gemm` at n=5 measured 1.13 -> 1.25 ms (R=1) and
6.1 ms (R=2, register pressure), and draft eh was neutral; reverted with no new kernel.

## Long-context decode — QSA selector/attention + recorded sparse decode graph (2026-12-21)

2x A770, AOT acm-g10, oneDNN 2026.1, `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`,
map `0-19:gpu.0,20-39:gpu.1`, sidecar not used, env
`PF_PREFIX_CACHE=0 PF_MOE_DOWN_I8=0`, harness `dev/bench_long.cpp` (32 decode tokens,
1 rep, depth starts at the prompt length).  Final cells were run in one quiet
window under `/tmp/kilo_build.lock` + `/tmp/kilo_gpu.lock`.

| depth | prefill t/s (old -> new) | decode ms/tok old (prompt baseline) | new | hash |
|---|---|---|---|---|
| 512 | 570 -> 572.3 | 17.9 | **17.9** | `d9dad41601e82183` |
| 4096 | 732 -> 730.6 | 22.2 | **20.8** | `f51a32ada66089e0` |
| 16384 | 657.5 -> 657.0 | 23.4 | **20.9** | `c75a31cc051bd711` |
| 65536 | 645.5 -> 645.1 | 23.4 | **21.5** | `4675731e8260d98c` |
| 131072 | 518.5 -> 518.4 | 26.7 | **22.0** | `aba17f1f25f76374` |

All hashes are byte-identical to the baseline logs (same box day: direct
`d512` `d9dad41601e82183`, `4k` `f51a32ada66089e0`, `16k`
`c75a31cc051bd711`, `64k` `4675731e8260d98c`, `128k` `aba17f1f25f76374`).
Prefill is unchanged (the decode kernels/graph are not in any prefill path);
the 1M-token bench cell and `PF_MOE_DOWN_I8` config are unchanged.

**What changed (decode depth scaling scope).**

* `qsa_score_launch`: one work-item per pool keeps the original per-head k
  order (bit-identical, `bitdiff=0` in the probe) but reads the 128-half pool
  row once for all 4 heads with half8 loads instead of re-reading it per head
  (4x less traffic).  Probe (A770, n_pool 4096/32768/131072): 0.018/0.028/0.115
  ms; the old head-outer scalar form was ~0.13-0.15 ms at 4k/32k pools and
  ~1.25 ms beyond L2 (131k pools).
* `qsa_topk_launch`: single-work-group radix now uses the card's widest WG
  (`attn.qsa_topk_single_max_pools` + probe: 1024 on A770, 256 before) and
  stops as soon as the chosen bucket holds exactly the remaining rank-1 key
  (cutoff low bits zero; gather `key >= cutoff` stays exact).  Probe
  4096/32768/131072 pools: single **0.043/0.113/0.373 ms** vs parallel
  **0.132/0.134/0.166**; single is faster through 32768 pools (128k depth) and
  also saves 17 launches/layer.  Selection is now `qsa_topk_single_max_pools`
  (A770 32768; 0 = legacy always-parallel; `PF_QSA_TOPK_SINGLE_MAX`,
  `PF_QSA_TOPK_PAR=0` forces single); byte-identical outputs (`bad=0` across
  all probe sizes and the unit test, incl. exact score ties).
* `qsa_idx_update_launch`: the kp-boundary pool average, RMS normalise and
  RoPE run in parallel (one dim/thread, one RoPE pair/thread, RMS sum kept in
  the original j order; bit-identical).  Probe boundary call **0.079 -> 0.011
  ms**; the old form serialised all of it on lane 0.
* QSA sparse decode split count moved to `attn.qsa_dec_nsp` (A770 96, 0 =
  legacy `dec_splits`; `PF_QSA_DEC_NSP` override): the compact pool is ~2051
  keys regardless of depth; probe nsp 96/128/160 -> **0.081/0.090/0.092 ms**
  (f16) and **0.101/0.108/0.103** (i8) per layer, so 96 is the f16/i8 joint
  optimum and writes/reads fewer partials.  The scratch `step_info` write is
  fused into `qsa_gather_launch` (one fewer launch/layer; bit-exact).
* Device decode selector threshold `policy.qsa_sel_dev_depth` 16384 -> **8192**:
  after the above, quiet paired A/B gave 8k host 22.1 vs device+graph **20.8**
  ms/tok (steady 20.5 -> 19.4), 16k direct 24.6 vs graph **21.1**, while 4k
  host selector is still ~0.8 ms faster (19.6 vs 20.4 steady) and stays host.
* **Recorded sparse-QSA decode graph** (`PF_Q4_DEC_GRAPH_SPARSE`, default on):
  the sparse device-selector path is now graph-capturable.  A device
  `qsa_dyn_info{pos,n_vis,n_pool,n_top,n_sel,kp}` per device (32 B) is updated
  by the replay prologue and carried by a graph H2D copy node; `qsa_indexer`,
  `idx_update`, `score`, `topk`, `topk_par`, `sinfo`/`gather` take optional
  `dyn` counts and fixed grid capacities (`n_pool` capacity =
  `n_pool + max(n_pool/16, 64)`, grown by re-recording).  Capture requires
  sel_dev, full residency, same KV type f16/i8/i4, head_dim 256, slot-0
  handoff prepared (`q4_prepare_sparse_decode`) and `pos >= sel_dev_depth`.
  Any slot change, sparse/dense regime change, pool-cap growth or
  `qsa_reset_slot` drops and re-records the graph.  Outputs match the direct
  path bit-for-bit at 4k/8k/16k f16, 16k i8 and 2064 in `test_decode_vs_prefill`.
* **Staged-prefill pool handoff skip:** with `pf_staged` (128k/1M) the last
  staged prefill chunk already wrote the full pool into the slot's f16 device
  pool; the first decode `qsa_idx_handoff` now reuses it and sends only the
  kp-token ring (cleared on `sync_host`/release).  This removes 84 MB H2D plus
  42M host float->f16 conversions at 128k (and proportionally more at 1M) from
  the first decode token: 128k bench **25.5 -> 22.0 ms/tok**, steady graph
  `q4step` 20.5-20.9 ms, hash `aba17f1f25f76374` unchanged; forced
  `PF_QSA_PF_STAGED=1` at 16k keeps hash `c75a31cc051bd711`.

**Phase attribution (16k, `PF_Q4_PHASE=1 PF_QSA_TIME=1`, f16, 4 decode steps,
direct because PHASE disables the graph).**  Baseline (pre-change run) stable
steps summed **20.5-23.1 ms** with `attn10 core=2.7-4.0 ms`, QSA host
`attn` submit 0.73-1.53 ms.  Now stable steps sum **13.9-14.8 ms**:
`emb 0.0 ple 0.3 xc 0.3 head 0.9-1.0 | hact norm 0.2 gemv 2.0-2.3 | hffn
gemv 2.0-2.3 | gdn30 g 2.9 core 0.8-0.9 gn 1.3-1.4 | attn10 g 0.7 rope 0.4
core 1.3-1.4 o 0.4 | kern 0.1`, QSA host attn 0.20-0.24 ms.  The non-QSA
phases also moved between sessions (box clock drift ~20-25%), so the
kernel-level probe above is the attribution: QSA decode selector+attention
~2.6 + 1.4 ms device at 16k; the depth-dependent part (score + topk over the
growing pool count) is **<0.8 ms** from 16k to 128k after the round (the
128k steady `q4step` 20.5-20.9 ms vs 16k 19.4 ms is ~1.1-1.5 ms, mostly i8
gather/attn and 32768-pool top-k; baseline was +3.3 ms).  Graph-vs-direct
`q4step` at 16k: 19.4 vs 21.0-21.8 ms (host launch cost); bench 20.9 vs 24.6
at 32 tokens (includes the one-time graph record + ~25 ms first replay).

**Rejected / measured dead ends.**

* `qsa_score_rows_launch` (subgroup kernel reused for decode): **not
  bit-identical** (`maxd 1.5e-5`, thousands of scores differ due to the
  reduction order) and slower above 8k pools (0.050/0.203 ms at 32k/131k pools
  vs 0.028/0.115 for the bit-exact pool-once kernel).  Not used.
* Indexer SLM staging of x (WG 256/512/1024) and just grouping the 1-warp
  work-groups: 0.072/0.073 vs 0.067 ms/layer; reverted (per-row 1-warp groups
  are already L1-cached, the barrier/SLM staging costs more than the saved
  reads).
* Single-WG top-k without the early exit / with WG 256/512/1024: 0.097/0.092/
  0.085 ms at 4k pools (pre-early-exit) vs **0.043** with WG1024 + early exit;
  parallel still wins only past 32768 pools (131k pools 0.166 vs 0.373).
* `qsa_idx_update_launch` parallelisation was rejected only in the first form
  that wrote the pool for just the rope half (unit test caught dims
  `n_rot..id`); fixed to write the non-rotated tail too and kept (bit-exact).
* 4k default to device selector: graph steady 20.4-20.6 vs host 19.6; kept
  host below 8192.

**Quality / tests / gates.**

* `test_kernel_units_moe_qsa`: all units OK, including new
  `test_qsa_dyn` (bit-exact dyn vs scalar for sinfo/indexer/idx_update/
  score/topk/topk_par/gather + fused sinfo), exact-tie top-k, and idx_update.
* `test_kernel_units`, `test_kernel_units_attn2`: all units OK.
* `test_dev_profile`, `test_model_profile` (new profile pins: A770
  `qsa_dec_nsp=96`, `qsa_topk_single_max_pools=32768`, `qsa_sel_dev_depth=8192`,
  other cards 0/legacy), `test_arch_ops`: all checks OK.
* `test_decode_vs_prefill` on the 35B: all 8 length cases OK with
  `PF_Q4_DEC_GRAPH=0` (and single cases 9/2048/2064 with the default graph);
  `TEST_DVP_LENS=2064 PF_QSA_SEL_DEV=1` exercises the captured sparse graph
  (`[q4g] ... [sparse QSA]`) and passes.  With the graph enabled, a multi-case
  process (9,31,33) crashes in `urEnqueueCommandBufferExp` (L0 graph replay
  after a slot/state reset across cases) — reproduced identically on the
  baseline binary in `/tmp/kilo_wt13/a/build-aot/test_decode_vs_prefill`, so
  it is pre-existing and unrelated to this round.
* `python3 ci/check_arch_boundaries.py` OK; `python3 ci/check_kernel_coverage.py`
  259/259 OK after deleting the pre-existing stale `qsa_pool_store_launch` map
  row (launcher removed with the pooled QSA K/V store; its test is wrapped in
  `#if 0` with a note).

## MTP round 5 — long-context QSA verify, ring rollback, batched prompt staging (2026-12-21)

2x A770 AOT acm-g10, oneDNN 2026.1, external sidecar `mtp-Qwen4-35B-A3B-Q8_0.gguf`, map
`0-19:gpu.0,20-39:gpu.1`, env `PF_PREFIX_CACHE=0 PF_Q4_MTP_DRAFT=1
PF_Q4_MTP_DRAFT_FILE=<sidecar> PF_Q4_MTP_TIME=1`, harness `dev/bench_mtp_long.cpp` (deterministic
`depth`-token prompt from a fixed English corpus, greedy, `ntok=128`).  All cells one process per
depth (k sweep in one process), plain in its own process; 4096 plain warm (first cold run 31.73
ms/tok decode; rerun 21.87).

**QSA verify path (device selector).** `q4_forward(mode=2)` sets `d_info->pc_active=1` for the
verify's per-token snapshots; `qsa_attention` required `!pc_active` for `pf_sel_dev`, so QSA MTP
verify ran the host path (`qsa_idx_sync_host` + host selector + host indexer) at every layer:
16k QSA verify 89 ms (cycle 102 ms, decode 32.9 ms/tok) vs 47.7 ms after allowing `pc_active` when
`inf->mtp_dt` (cycle 57.7 ms).  Below the selector budget (`need=false`) MTP verify runs a
device update-only path so indexer state stays on the same device ring/pool; 1900-token forced-QSA
selftest is stream-exact against plain.

**QSA ring rollback (correctness).** The verify writes `k+1` rows at `pos0..pos0+k`; `kp=4`, so for
`k>=4` the last `kp` rows overwrite every ring slot including the accepted row 0.  Rejected rows
therefore corrupted the ring cell the next pool completion reads (k=6 acceptance collapsed and
hashes diverged).  `qsa_attention` snapshots each attention layer's pre-verify ring and the rows'
raw indexer keys (about 42 KB total on the 35B); on a partial accept
`qsa_mtp_verify_rollback(j+1)` restores the pre-ring and re-applies the accepted rows through
`qsa_idx_update_batch_launch` (recomputing accepted pools; pools completed only by rejected rows
are recomputed by the next verify before the selector reads them).  `PF_Q4_MTP_SELFTEST` now
saves/restores the whole QSA slot state (host cache + device ring/pool) around its same-state
plain reference, which otherwise advanced the indexer state past the prompt.

**Batched prompt staging.** `PF_Q4_MTP_COMMIT_BATCH` (default 8, `0/1` disables) commits up to 8
positions at once through the M-row verify kernels: `q4_verify_i8_gemv_launch` for q/k/v (M=8,
3 segments) and eh_proj (2-token groups, M=8, because the 4-stream rows cap M at 9), and
`q4_hc_norm` + `q4_hc_down_quant_rows_launch` + `q4_hc_up_mix_verify_launch` for the HC attention
mixer (with a transposed HC-down scale plane and the F32 inject plane built at draft init).  Stage
weight streams drop from ~30 MB/token to ~7 MB/token.  Isolated depth-4096 stage:
**732.0 -> 221.1 ms** (3.31x; batch 8; profile wait 114.7, host prep 58.3, enqueue 48.0 ms).
Draft KV is identical to per-token commit at depth 2 (`PF_Q4_MTP_COMMIT_CHECK`), and at 33 tokens
differs only at fp-accumulation ulps (max|diff| 0.039 on V); at 4096 k=4 the target hash
(`f957c0962d55ad8f`), acceptance (1.56) and cycle were unchanged.  Rejected: `rows_multi` for wide
q/k/v (M=8 rows one warp per output row re-reads the activation for every row: 497 ms stage vs
221 ms; the SLM-staged verify GEMV shares the activation across rows).

**Kernel bug fixed.** `i8_grp_gemv_rows_multi_impl`'s NS>=3 segment scan compared
`seg_v[t].n_rows` instead of the current segment, so segment-0 rows past `seg1.n_rows` were folded
into segment 2 (the 3-segment q/k/v launch read v weights for q rows).  Fixed to `seg_v[si]`; new
`NS=3` unit case in `test_kernel_units_native` (seg0 N=5, seg1/seg2 2 rows, `wsc_stride`) passes.

**Measured (depth 512 / 4096 / 16384 / 65536, ntok=128, corpus prompt).**

| depth | plain decode ms/tok | k | mean_acc | draft ms | verify ms | cycle ms | stage ms | prefill s | MTP decode ms/tok (128 tok) |
|---|---|---|---|---|---|---|---|---|---|
| 512 | 17.93 | 1 | 0.64 | 2.12 | 23.41 | 25.80 | 29 | 0.61-0.68 | 17.63 (cold init 197) |
| 512 | | 2 | 1.30 | 4.04 | 27.14 | 31.50 | 27 | | **14.14** |
| 512 | | 4 | 1.12 | 8.46 | 33.19 | 42.59 | 29 | | 20.39 |
| 512 | | 6 | 1.59 | 12.98 | 40.58 | 55.29 | 29 | | 21.62 |
| 4096 | 21.87 | 1 | 0.81 | 2.34 | 37.09 | 39.63 | 220 | 5.63-5.77 | 25.31 (cold init 213) |
| 4096 | | 2 | 1.02 | 4.53 | 41.12 | 46.16 | 226 | | 24.76 |
| 4096 | | 4 | 1.67 | 9.01 | 46.74 | 56.42 | 226 | | **23.22** |
| 4096 | | 6 | 1.93 | 13.50 | 54.42 | 68.72 | 225 | | 25.70 |
| 16384 | 23.64 | 1 | 0.79 | 2.93 | 42.37 | 46.49 | 885 | 26.2-26.8 | 37.17 (cold init 482) |
| 16384 | | 2 | 1.23 | 5.22 | 45.68 | 52.65 | 1122 | | 33.28 |
| 16384 | | 4 | 2.33 | 9.40 | 47.67 | 57.68 | 882 | | **24.92** (cycles 17.7 ms/tok) |
| 16384 | | 6 | 2.51 | 15.30 | 58.48 | 75.75 | 970 | | 30.49 |
| 65536* | 26.77 | 1 | 0.84 | 3.95 | 43.70 | 48.75 | 4830 (cold) | 107.1-108.9 | 70.77 (cold init 597) |
| 65536* | | 2 | 1.48 | 6.49 | 42.87 | 49.71 | 3551 | | 49.12 |
| 65536* | | 4 | 2.27 | 12.96 | 48.92 | 62.43 | 3545 | | **48.96** (cycles 19.7 ms/tok) |
| 65536* | | 6 | 2.10 | 19.41 | 56.59 | 76.78 | 3549 | | 54.67 |

`*` 65536 cells need `PF_Q4_MTP_CAP=70000`; the default cap 65536 logs
`[q4mtp] sequence 65536+128 exceeds the MTP ring (65536 positions) - plain decode` and runs plain
(106.9 s total, decode 26.32 ms/tok).  Plain 64k prefill `ttfb` 103.8 s; MTP prefill 105.6-106.6 s
(chunked mode-2 prefill + flush/sync per chunk, ~2-3 s slower).  Acceptance is prompt-dependent
(this corpus prompt is harder than the short prose prompt of round 4: 512 k4 mean_acc 1.12 here
vs 2.25 there); at 16k/64k k4 acceptance 2.33/2.27 and cycles are 1.33x/1.36x faster than plain
decode.  For 128 generated tokens total MTP decode is still slower than plain at 16k/64k because
staging is linear in prompt (0.88 s / 3.55 s) while the cycle saving is per token; break-even is
~150 tokens at 16k and ~500 at 64k.  MTP prefill at 4k/16k/64k is 5.63/26.3/105.7 s vs plain
5.71/25.9/103.8 s.

**Draft memory (PF_Q4_MTP_TIME).** k=4: 1142.0 MiB at 512 (base 876.7 + verify 265.3), 1149.1 at
4096 (base 883.7), 1173.1 at 16k (base 907.8), 1269.3 at 64k (base 1004.0); verify buffers 69.6/
134.8/265.3/395.8 MiB at k=1/2/4/6 independent of depth; ring grows ~2 KB/position.

**Quality/selftests.** 512 dense k=4 ntok=32: first divergence idx10 margin 0.219 (<2).  4096 QSA
k=2/4/6: first divergence idx4 margins 0.083/0.040/0.057 (<2, coherent continuation; k4 and k6
stream hash `5a67f552eb612e25`).  16384 QSA k=4: 32/32 stream exact vs plain.  1900-token auto
dense (toggled off because prompt+gen fits `idx_top_k`) and forced-QSA update-only: both 32/32
exact (`a123be72705026b3`).  `test_q4exp_mtp_accept` sidecar 137/239 = 57.3% (unchanged).

## Long-context prefill round 2 — raw Q5_K/Q6_K DP4A tiles + fused u4/cb4 gate+up (2026-12-21)

2x A770 AOT acm-g10, oneDNN 2026.1, `Qwen4-35B-A3B-UD-Q4_K_M`, map
`0-19:gpu.0,20-39:gpu.1`, env `PF_PREFIX_CACHE=0 PF_MOE_DOWN_I8=0`,
`dev/bench_long <model> <depth> 32 1 0-19:gpu.0,20-39:gpu.1` (32 decode tokens,
one process per cell).  Baseline is merged HEAD `250ce35`; the three changes
are profile-defaulted on the A770 only and each has an env off switch.

| depth | baseline prefill | final prefill | gain | decode baseline/final | hash |
|---|---|---|---|---|---|
| 4k | 827.7 t/s | **910.2 t/s** (4.500 s) | +10.0% | 20.8 / 20.9 ms/tok | `f51a32ada66089e0` |
| 16k | 817.9 t/s | **891.3 t/s** (18.382 s) | +9.0% | 21.0 / 21.0 ms/tok | `c75a31cc051bd711` |
| 64k | 740.8 t/s | **799.7 t/s** (81.950 s) | +8.0% | 21.5 / 21.5 ms/tok | `4675731e8260d98c` |
| 128k | 586.4 t/s | **622.7 t/s** (210.492 s) | +6.2% | 22.0 / 22.2 ms/tok | `aba17f1f25f76374` |

The 32-token greedy stream hash and the emitted loop are identical to baseline
at 4k/16k/64k; decode is untouched (the new kernels are prefill-only).  An
interleaved 16k A/B before the BN/Q6 follow-ups measured old 803.9/816.9 vs new
863.6/863.5 t/s; the final 891.3 includes the later BN=128 and Q6_K dp4a wins.

**Per-1024-token chunk expert kernel breakdown** (`PF_Q4_KTIME=1`, 4k depth,
median of chunks 1-3, ms; the arms are cumulative):

| build | u4/cb4 gate+up | Q5_K gate+up | down Q5_K (type 13) | down Q6_K (type 14) | total |
|---|---|---|---|---|---|
| baseline (fp32-SLM tiled + two-launch u4) | 198.7 | 77.8 | 99.2 | 34.1 | 409.8 |
| + raw Q5_K DP4A (BM64, BN256) | 199.7 | 60.2 | 84.7 | 34.1 | 378.7 |
| + fused u4/cb4 gate+up | 145.8 | 77.8 | 100.0 | 34.7 | 358.3 |
| + all (BM64, BN256, no Q6) | 143.9 | 58.6 | 83.9 | 34.5 | 320.9 |
| final (BM64, **BN128**, Q6 DP4A) | **142.1** | **55.1** | **80.1** | **25.2** | **302.5** |

That is **-107 ms/chunk (-26%)** of routed-expert kernel time (baseline 409.8 ->
302.5); the wall prefill gain is ~67 ms/chunk because KTime barriers inflate and
some staging overlaps other phases.  Baselines for context: Q5_K gate was
2.35 T-MAC/s in DP4A vs 1.75 in fp32 tiled; fused u4/cb4 is 3.83 T-MAC/s
(145.8 ms for 17.2 GMAC x 32 layers) vs 199 ms two-launch; Q5_K down is
3.43 T-MAC/s and Q6_K down 2.73 T-MAC/s.

**Raw Q5_K prefill on DP4A** (`moe_q5_dp4a.cpp`, `PF_MOE_Q5_DP4A`, A770
profile default 1; BM=`moe.q5_dp4a_bm`=64, BN=`moe.q5_dp4a_bn`=128; BM32 and
BN256 are slower: gate 73->59 ms BM32->64; BN256->128 gate 59.7->55.1, down13
84.8->80.1; BN64 56.7/82.0 was between and rejected vs BN128).  The block walk
keeps Q5_K's 16-byte header/qh/qs registers across its 8 groups so each raw
byte is read once per pair tile, expands the 5-bit q to unsigned int8 and
accumulates with `dp4a_s8u8`, then applies the exact per-32-group affine map
`sa*(step*dot + off*xs)` (the u4 bank formula) instead of dequantizing 32*BN
floats into SLM and issuing 1024 fp32 FMAs.  Unit oracle: `test_moe_tiled`
`gate/up/down Q5_K dp4a` exact to 0/1.5e-7 relative; also exercises the
`top_k>0` activation-row/tail/expert-active guards.

**Raw Q6_K down on DP4A** (`moe_q6_dp4a.cpp`, `PF_MOE_Q6_DP4A`, A770 default 1;
shares BM/BN profile tiles).  Q6_K has one signed int8 scale per 16-value
sub-block and `v-32` 6-bit values, so each 16-value half is packed as four
signed int8 words, accumulated with `dp4a_s8s8`, and scaled once per sub-block
by `sa*d*scale`.  Load-bearing detail: a 210-byte Q6_K block makes a row start
only 2-byte aligned; `vload<uint4>` assumes 16-byte alignment and silently read
the wrong bytes (all 48 oracle rows failed by ~1x rowmax).  The kernel assembles
16-byte slices from 2-byte loads (`q6_load16`); the oracle then matches exactly.

**Fused u4/cb4 gate+up prefill** (`moe_grp_u4_fused_launch` in
`moe_grp_u4.cpp`, `PF_MOE_U4_FUSE`, A770 default 1): one launch per layer stages
the activation once and both weight planes, runs the gate and up accumulations
with the exact per-group arithmetic of the two single-projection launches, and
writes `silu(gate)*up` in place (no intermediate f32 gate store/read).  It is
**bit-identical** to the two-launch path (`test_kernel_units_moe2`
`moe_grp_u4_fused_launch` / `cb4`: 0 elem-diff on 6144 outputs; prefill logits
identical under A/B at 4k).  Narrow tile only (BM32/BN64/TC2, 256 threads); the
profile field gates it off on unmeasured cards.

**Quality.**  Fused u4/cb4 is bit-identical.  Q5_K/Q6_K DP4A changes the fp32
accumulation order inside each weight group: prefill logits at 4k moved
(cos 0.9937, RMS 0.38 vs fp32-SLM; top-1 unchanged, routing/expert near-ties
can move logits) while the 32-token greedy streams at 4k/16k/64k are
byte-hash-identical to baseline (hashes above).  `test_decode_vs_prefill` on
the 35B with `TEST_LAYER_MAP=0-19:gpu.0,20-39:gpu.1 TEST_MAX_SLOTS=1
PF_PREFIX_CACHE=0`: single cases pass with all kernels on (9/31/33/63/65/512/2048/2064);
the full 8-case process still segfaults after two cases on this test setup with
all three new kernels disabled as well (pre-existing 35B test-config issue).

**Tests.**  `PF_SKIP_DPAS=1` `test_kernel_units_moe2`: all units OK (+ fused
u4/cb4 oracle); `test_moe_tiled`: all stages OK (+ Q5_K/Q6_K dp4a cases on the
new BM64/BN128 defaults); `test_dev_profile` pins `moe.q5_dp4a`,
`q5_dp4a_bm`, `q5_dp4a_bn`, `q6_dp4a`, `u4_fuse` for A770/Iris/Arc 140V and the
unknown fallback; `test_model_profile` and `test_arch_ops` all checks OK;
`ci/check_kernel_coverage.py` 262/262 and `ci/check_arch_boundaries.py` OK.

**Rejected / not retried.**  Q5 DP4A BM32 (slower than BM64 on both gate and
down); BN64 (between BN128 and BN256, worse on every expert arm); BN256 (worse
than BN128 by ~5-8%); two-launch u4 BM64/BN128 retuning (already measured slower
than BM32/BN64 and would not the reduce activation staging the fusion removes);
extending the u4 fusion to BN128 (TM/TC accumulator + weight-tile register
pressure, 41 KB SLM; not attempted after the fused BM32/BN64 win).  Raw grouped
down (`PF_MOE_TILED_DN=0`) and raw grouped gate (`PF_MOE_TILED_GU=0`) measured
neutral-to-slower before and remain off; the new kernels supersede the fp32
tiled path for type 13/14.

## MTP round 6 — long-context prompt staging: 16-position batches + exact compact eh_proj, dynamic draft ring (2026-12-21)

Scope: prompt staging (`q4_mtp_gpu_commit_batch`), draft capacity, and re-measuring the MTP cycle
at depth.  Same harness/config as round 5 (`bench_mtp_long`, corpus prompt of `depth` tokens,
ntok=128/512, 2x A770 AOT acm-g10 oneDNN 2026.1, external Q8_0 sidecar, `0-19:gpu.0,20-39:gpu.1`,
`PF_PREFIX_CACHE=0 PF_MOE_DOWN_I8=0`).  The box was heavily shared during the round-6 cells (load
avg 12-28, other agents' links/benches): stage/prefill/cycle wall times are inflated relative to
the lighter round-5 cells; plain and MTP in one process share the same condition and the hashes
below are exact.

**Staging shape.**  Round 5's 8-position staging still streamed eh_proj 4x per 8 tokens (its
4-stream rows capped the verify GEMV at M=9), q/k/v/HC weight rows once per 8, 64 KB/token of
duplicated `cat` activation (the `enorm(emb(tok))` half copied once per HC stream), 10-15
launches per batch, and a serial host prep.  Round 6:

* `PF_Q4_MTP_COMMIT_BATCH` default **16** (`PF_Q4_MTP_BIG_BATCH=0` caps at 8; geometry-gated).
  The verify M-row kernels gain M=16: `q4_verify_i8_gemv_launch` (C2 SG8 **and** SG16 dispatch;
  unit `M16 SG16==SG8` bit-exact + nat_gemm tolerance), `q4_hc_down_quant_rows_launch`,
  `q4_hc_up_mix_verify_launch`.  Tail 8/2/token commits are unchanged.
* Shared-embedding compact staging (`PF_Q4_MTP_EH_SHARED=1`): the pinned host buffer holds
  `[T][n_embd]` enorm + `[T*hc][n_embd]` hnorm*hprev rows (40 KB/token vs 64).  `enorm` is written
  straight into the pinned slot by `cpu_q4_hc_norm` (no temp+memcpy); host RMS uses four
  independent double accumulators (same float rms; serial chain was latency-bound: rms 2.6-3.1 of
  6-7 ms host), the scale-mul is mul-only AVX2 (`cpu_q4_scale_mul`, bit-identical `(x*scale)*g`),
  and the residual finite guard is AVX2 bit-mask (`cpu_q4_all_finite`, rejects inf and NaN;
  unit-tested).
* **Exact verify-GEMV arithmetic for the compact bailout.**  `q4_mtp_eh_quant_launch` quantizes
  the compact half-rows with `qv_quant_rows_sg`'s scale/rounding (`lmax/127`, zero group scale 1,
  `inv=1/sc` - not `moe_actq_launch`'s `127/max`, zero 0) and `q4_mtp_eh_batch_launch` projects in
  the SG16/C=2 verify order: 512-thread WG (32 SG16) owns 64 output columns for an 8-row/2-token
  row group, K staged in four 32-group chunks (8 KB SLM), per-lane accum order
  `(lane_g, +8, +16, ...)`, `qd += permute_group_by_xor(1)`, `acc += sa*(scw*qd)`, SG16
  `reduce_over_group`.  T=8/16 launch 128/256 WGs (2048/4096 warps).  Result is **bit-identical to
  the old per-2-token `q4_verify_i8_gemv_launch` path** (unit test T=1/2/5/8/16 vs the verify
  GEMV on the materialized cat rows); staging hash/acceptance therefore stay baseline:
  512 k4 `f37e9820c9f65260` mean_acc 1.12; 4096 k4 `cdfd62ac8e2c9b32` mean_acc 1.67 diff 17
  first 111; 16384 k4 mean_acc 2.33 (round-5 baseline).
* Residual `hres` is an uninitialized `unique_ptr<float[]>` (4k prefill 4940 vs 4947 ms; avoids a
  2 GB memset at 64k).

**Rejected.** (a) A high-occupancy compact eh kernel in `rows_multi` order (warp/column, SLM
chunks, 16-26 ms stage at 512) changed draft-KV fp accumulation order: 4k k4 acceptance fell
1.67 -> 1.42 and decode was 24.00 vs plain 21.18 / baseline 22.99, and 16k acceptance fell to
1.74; reverted to the exact SG16-order kernel (stage 24.2 ms at 512).  A preloaded-weights tiled
variant and a 16-row-per-WG exact variant spilled 29-170 GRF and gave no win in the 512 phase
profile; kept MROW=8 (zero spills).  (b) `PF_Q4_MTP_PIN_CAP=1` (pinned chunk D2H + host memcpy:
4k cap 98.9 ms vs 34-81 pageable; pinned read-back is uncached/slow) - default off.  (c) A fully
exact old-layout T=16 old-path reference (duplicated cat, 8 verify-GEMV calls, old host prep):
stage 28.6 ms at 512 vs 24.2 compact.  (d) Adaptive k: baseline 4k k sweep (decode ms/tok
k=1/2/4/6) 24.87/24.36/**22.99**/25.04 (k4/k6/k1 hash `cdfd...`, k2 `d6d1...`); k=4 remains best
and the exact compact path keeps the same acceptance, so no per-depth k policy was added
(explicit `PF_Q4_MTP_K`/`--mtp` unchanged).

**Measured (depth, ntok=128 unless noted; box load 12-28).**

| depth | plain decode ms/tok | MTP k4 mean_acc | draft/verify ms | cycle ms | stage ms | init ms | MTP decode ms/tok | hash |
|---|---|---|---|---|---|---|---|---|
| 512 | 17.78 | 1.12 | 8.03/30.99 | 39.58 | 24.2 (old 30.2) | 205.9 | 20.52 | `f37e9820c9f65260` |
| 4096 | 27.92* | 1.67 | 10.16/49.27 | 61.73* | 205.9 (old 220-226) | 424* | 28.46 | `cdfd62ac8e2c9b32` |
| 4096 (lighter baseline, same box earlier) | 21.01 | 1.67 | - | 55.75 | 222.6 | 201 | 22.99 | `cdfd62ac8e2c9b32` |
| 16384 | 23.73* | 2.33 | 10.51/50.02 | 62.17* | 974.7* (clean selftest cell 735.4; old 882; fast-kernel 550.5) | 611* | 32.09* | `e90b3531f064dc8f` (diff 48 first 79) |
| 16384 (ntok=512) | 20.71* | 2.41 | 10.31/49.84 | 61.81* | 841.1 | 451.5 | 20.84 | `7da12e02743869d4` (diff 428 first 79) |
| 65536 | 21.67 | 2.00 | 13.22/48.79 | 62.77 | 2983.4 (old 3545, 1.19x) | 219.3 | 47.98 | `d1a482b9a0f39adb` (diff 98 first 18) |

`*` heavy shared-box cell: prefill fwd/cycle/init wall inflated (e.g. 16k verify 50.0 vs 47.7
normal, plain 16k 512 20.71 vs 23.64 in round 5's slower cells; 64k prefill 94.1 s vs plain
90.4 s, cap 950 ms = pageable 2 GB D2H).  4k/16k/64k stage linear in depth: 0.050/0.053/0.046
ms/token (64k includes 128 generated positions; stage 2983 ms vs round-5 3545 ms), plus host prep
5.9-7.7 ms at 512 (deq 1.1-1.5, norm 1.1-1.4, rms 2.6-3.1, fill 1.0-1.7; P1) and enqueue 5.2 ms
(launches halved by T=16).  16k ntok=128 is still slower than plain on this box because stage
~0.84-0.97 s and init ~0.45-0.61 s add 10-12 ms/token; ntok=512 is at break-even (20.84 vs
20.71) under the same loaded condition (round-5 cycles normalized: 1.22x at 512 tokens).

**Selftest / margin.** 4096 QSA k4 ntok=128 (`PF_Q4_MTP_SELFTEST_N=128`): first divergence from
plain at emitted idx 111, target margin **0.113** (<2 near-tie), stream match 111/128; hash
`cdfd...` unchanged.  16384 QSA k4 ntok=128: first divergence at idx 79, margin **0.185** (<2),
stream 80/128, hash `e90b...`; this clean cell (lighter box) measured stage **735.4 ms**,
mean_acc 2.33, cycle 57.96 ms (draft 9.55, verify 46.44, roll 0.49, resid 0.13), init 233 ms.  512 k4 dense: hash/acceptance identical to old path (`f37e...`, 1.12; the
round-5 32-token selftest first divergence margin 0.219 class).  16k k4 mean_acc 2.33 / 2.41.

**Draft ring capacity (default dynamic).**  `PF_Q4_MTP_CAP` default is now 0 (no ceiling):
`mtp_ring_ensure` keeps the cached draft weights and grows only K/V + the identity block table
for `prompt + generation + k + 8` positions (cache key no longer contains the cap; growth waits
the queue, frees graphs carrying old pointers, and updates `alloc_dev`/`dev_used_bytes_`; an
allocation failure keeps the old ring and falls back to plain decode with one log line).  The
64k+128 cell no longer falls back: `[q4mtp] GPU draft on device 1: 65676 positions, 44 weight
allocations, 1005.8 MiB device` (ring ~128 MiB; 2 KB/position -> ~256 MiB at 128k; compare
round-5 base 1004.0 MiB at 64k with cap 70000).  An explicit `PF_Q4_MTP_CAP=500` with depth 512
logs `sequence 512+128 exceeds the MTP ring (500 positions) - plain decode` and emits the plain
stream (hash `fc64282f...`, diff 0).

**Tests (round 6).** `test_kernel_units_native`: all units OK, including `q4_mtp_eh_batch` T=1/2/5/8/16
bit-exact against the verify GEMV on materialized cat rows (T=16 `M=64`, 1024 outputs,
`max|diff|=0`) and the `q4_verify_gemv M16` arms (`SG16==SG8`, `max|diff|=0` vs nat_gemm).
`test_cpu_q4_units`: all OK (`cpu_q4_scale_mul` max|diff|=0 on n=9/13/2048;
`cpu_q4_all_finite` rejects NaN and Inf).  `test_q4exp_mtp_accept <35B> 0-19:gpu.0,20-39:gpu.1 256`
with the Q8_0 sidecar: **137/239 = 57.3%** (step0/1/2/3 30/59 50.8%, tail 83.3/62.5/29.2/56.5%, all
57.9%), identical to round 5.  `test_model_profile`: all checks OK; `test_arch_ops`: all checks
OK; `ci/check_arch_boundaries.py` OK; `ci/check_kernel_coverage.py` 264/264.

## Long-context decode round 2 — direct sparse attention, parallel indexer norm/RoPE, fused per-warp top-k, lazy QSA scratch (2026-12-21)

2x A770, AOT acm-g10, oneDNN 2026.1, `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`,
map `0-19:gpu.0,20-39:gpu.1`, sidecar not used, env
`PF_PREFIX_CACHE=0 PF_MOE_DOWN_I8=0`, harness `dev/bench_long.cpp` (32 decode tokens,
1 rep, depth starts at the prompt length).  All model hashes are byte-identical to round 1:
512 `d9dad41601e82183`, 4k `f51a32ada66089e0`, 16k `c75a31cc051bd711`,
64k `4675731e8260d98c`, 128k `aba17f1f25f76374`.

The round-1 phase/probe attribution said the remaining depth residual is the QSA decode
selector chain plus the gather/attention pair, not the dense/MoE part: per attention layer at
16k, indexer projection ~0.070 ms, update ~0.007, score ~0.016, single-WG top-k ~0.085,
gather 0.072 (f16) / 0.042 (i8), classical paged attention 0.058/0.077, combine 0.025.  This
round targets exactly those kernels and the scratch they hold.

**What changed.**

* **Direct sparse decode attention.**  `qsa_attn_direct_launch` (already the prefill
  sparse path) now serves both decode branches (`qsa_devattn_run` host selector and
  `qsa_devattn_run_dev` device-selector/graph).  It takes the key count from the device
  `qsa_dyn_info` (sparse graph), a scalar fixed count (host selector), or the existing row
  `counts` (prefill), and fills the scratch `step_info` that `attn_combine` reads from the
  first warp, replacing both `qsa_gather_launch` and its fused `sinfo` write.  Partials are
  bit-identical to gather + classic `attn_launch` (unit `max|diff|=0` for f16/i8, including
  the single-row decode form and `info` fields).  Probe per layer f16: gather 0.072 + attn
  0.058 + combine 0.025 = 0.156 -> direct 0.058 + combine 0.025 = **0.083 ms**; i8:
  0.042+0.077+0.025 = 0.144 -> 0.074+0.025 = **0.099 ms**.  `PF_QSA_DIRECT=0` restores
  gather+attn.  This also removes the 4 MB/layer compact-pool write+read traffic.
* **Parallel indexer `q_norm` + RoPE.**  The second kernel of `qsa_indexer_launch` ran one
  work-item per head (32 serial sin/cos pairs on four threads) and was ~50 us of the ~70 us
  call.  It is now one work-group per head, one thread per dimension: the RMS sum stays in
  the host's serial j order on lane 0 (bit-identical) and every RoPE pair is computed in
  parallel (same per-pair arithmetic, bit-identical).  Probe indexer call, 4k/16k/64k:
  **0.0695/0.0703/0.0718 -> 0.0399/0.0398/0.0393 ms/layer** (-0.31 ms/token over 10
  attention layers).
* **Single-WG top-k rewrite.**  `qsa_topk_launch` now uses per-warp 256-bin histograms
  (`nwarp x 256` words, <= 32 KiB at WG 1024; one shared 256-bin histogram serialised the
  whole work-group on one local atomic when most scores land in one exponent bucket),
  stops a pass whenever the cutoff bucket's cumulative count equals the remaining rank
  (all keys in that bucket are needed, so low cutoff bits stay zero and `key >= cutoff`
  still yields exactly `n_top`; this strictly subsumes the old singleton test), and fuses
  gather (into local SLM), the 512-element bitonic sort and the `sel` expansion into the
  same kernel (the old separate `sort_expand` launch read the pool ids back from global and
  cost a second launch per layer; identity selection `n_top >= n_pool` is a single-kernel
  fill).  Same selected set/pool order, byte-identical outputs (unit and dyn tests OK).
  Probe on the real 4k score distribution (1024/4096/16384/32768 pools), old shared-hist
  single WG vs new: 0.0648/0.0609/0.0929/0.1606 -> 0.0689/**0.0540**/**0.0672**/**0.0868**
  ms/layer (shared is ~4 us faster at <=1024 pools, which is the host-selector 4k region;
  device selector uses the new form from 8k).  The parallel `qsa_topk_par_launch` path and
  `PF_QSA_TOPK_WG` / `PF_QSA_TOPK_PAR` / `PF_QSA_TOPK_SINGLE_MAX` overrides are unchanged.
* **Lazy QSA scratch.**  With direct f16/i8 attention covering decode and prefill,
  `qsa_devattn_ensure` no longer allocates the compact gather pool; a new
  `qsa_compact_ensure` allocates it on first fallback use (i4/mixed KV/bf16/f32 or
  `PF_QSA_DIRECT=0`).  The per-layer pinned prefill staging (`hsel`/`hcnt`, 8.13 MiB per
  attention layer = 81.3 MiB for the 35B's 10 attention layers) is likewise allocated by
  `qsa_devattn_hsel_ensure` only on the host-selector prefill fallback; the decode non-early
  `sel` path uses the existing `dsel_stage` buffer.  `PF_MEM_REPORT=1` at 512:
  dev0 own **12404 -> 12371 MB**, dev1 own **12275 -> 12242 MB** (-33 MB/card, -66 MB total;
  the f16 compact pool formula is 32.5 MiB/card = 65.0 MiB, i8 at 128k is 17.3 MiB + 1.0 MiB
  scales per card).  Perf-neutral.

**Final cells (same box window; box prefill ran 3-7% slower than the round-1 quiet
window, so 64k/128k are single NEW runs against the round-1 baseline and 512/4k/16k are
paired).**

| depth | prefill t/s (baseline -> new) | decode ms/tok baseline (round 1) | new | paired same-session old -> new | hash |
|---|---|---|---|---|---|
| 512 | 572.3 (noisy 537-572) | 17.9 | **18.0-18.1** | 18.1-18.5 -> 18.0-18.1 | `d9dad41601e82183` |
| 4096 | 827.7 (noisy 770-815) | 20.8 | **~20.0-21.0** | quiet earlier A/B 21.1-21.8 -> 19.8-20.4 | `f51a32ada66089e0` |
| 16384 | 817.9 (795 vs 804-815 old) | 20.9 | **20.3-20.4** | 21.4 (old run 2) -> 20.3-20.4 | `c75a31cc051bd711` |
| 65536 | 740.8 (new 687.8, box slow) | 21.5 | **21.4** | single new | `4675731e8260d98c` |
| 131072 | 586.4 (new 548.8, box slow) | 22.0 | **21.9** | single new | `aba17f1f25f76374` |

The paired 16k delta is **-1.0 to -1.1 ms/token (-5%)**, matching the kernel probe
(indexer -0.31, direct attention -0.72, topk -0.07..-0.15 at 4k/16k pools = ~1.1 ms).
Prefill is unchanged within the box drift: none of the new code is on the prefill direct
path (prefill already used `qsa_attn_direct_launch`; the indexer change is the decode
single-token launch, and the single-WG top-k is decode-only).  At 4k the final window was
CPU-contended (the host-selector path is not graphable and ran 26-29 ms), so the clean
numbers are the earlier same-session paired run and the quiet `NEW2` cell (21.0).  Lowering
`qsa_sel_dev_depth` 8192 -> 4096 was measured in that window (device selector + sparse
graph): 19.9-20.0 vs host 19.8-20.4 quiet, i.e. within noise; the profile threshold stays
8192 (host path is cheaper below 8k when the box is quiet, but is visibly CPU-load
sensitive).

**Residual.**  At 16k the sparse decode per-layer cost is now selector chain
(indexer 0.039 + update 0.007 + score 0.016 + topk 0.054 = 0.116) + attention/combine
0.083 (f16) / 0.099 (i8); 10 layers = ~2.0 ms/token (f16), of which the depth-growing part
is only top-k (0.054 at 4k pools -> 0.067 at 16k -> 0.087 at 32k) and score (0.016 ->
0.027), so the 16k->128k residual is <= ~0.5 ms plus the i8 attention read.  `qsa_score`
(bit-exact pool-once), `attn_combine` (SLM staged, 0.025 ms/layer) and `qsa_dec_nsp=96` were
left as-is.

**Risk found (pre-existing, not changed).**  The dense decode graph's deferred-QSA update
only runs on the first replay token: `qsa_flush` sets `pending[a].active=false`, and
`q4_dec_prologue` only refreshes `pos/slot` for active entries while graph replay does not
re-enter `qsa_attention`.  A prompt shorter than 2048 that generates past 2048 in graph mode
therefore reaches sparse host selection with the host QSA pool stale for positions after
the first decode token.  The bench depths here prefill >=4k (or stay below 2048 at 512), and
`test_decode_vs_prefill` prefill lengths build the pool during prefill, so both pass; fixing
it needs either a host update per replay (~0.6 ms at 512) or a device dense update kernel.

**Tests/gates.**  `test_kernel_units_moe_qsa` all OK (new direct single-row `fixed_count` +
`info` cases for f16/i8 max|diff|=0, top-k single/dyn/par, indexer, dyn), `test_kernel_units`
all OK, `test_kernel_units_attn2` all OK, `test_dev_profile`/`test_model_profile`/
`test_arch_ops` all OK; `test_decode_vs_prefill` 8/8 with `PF_Q4_DEC_GRAPH=0` and sparse
graph case 2064 with `PF_QSA_SEL_DEV=1 PF_Q4_DEC_GRAPH=1` OK (direct decode + dyn graph).
`check_arch_boundaries.py` OK; kernel coverage 260/260 (no new kernel entry points; the
existing direct/topk/indexer rows cover the changed launchers; the new test assertions cover
the new direct decode branches).
