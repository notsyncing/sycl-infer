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
* **decode** is reported in tok/s for every table (aggregate over all N rows in a batch); step latencies are secondary diagnostic quantities, not the primary unit.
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
| the decode at depth 512 | `bench_tg`, 128 tokens, 3 reps | **78.7 tok/s** |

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

| depth | prompt | prefill wall | prefill rate | decode |
|---:|---:|---:|---:|---:|
| 512 | 384 | 0.413 s | 929.7 tok/s | 44.61 tok/s |
| 4 096 | 3 968 | 2.128 s | 1 865.0 tok/s | 43.88 tok/s |
| 16 384 | 16 256 | 7.612 s | 2 135.6 tok/s | 40.97 tok/s |
| 65 536 | 65 408 | 34.065 s | 1 920.1 tok/s | 32.63 tok/s |
| 131 072 | 130 944 | 85.433 s | 1 532.7 tok/s | 24.24 tok/s |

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

* **The decode rate falls smoothly with depth and has no knee.**  From 44.61 tok/s at depth
  512 to 24.24 tok/s at 131 072, the loss comes from the attention over the growing KV; the
  weight pass is the fixed floor of the step, and only attention grows with context, so its
  share of the step grows with depth.
* **The prefill's rate peaks around 16k of prompt and falls off after it.**  The rate
  *rises* with the prompt length first (929.7 tok/s for 384 tokens → 1 865.0 for 3 968 and
  2 135.6 for 16 256) because the fixed per-forward cost is amortised over more tokens, and
  then falls (1 920.1 at 65 408, 1 532.7 at 130 944) as the prompt attends to its own KV.
  **A "prefill tok/s" without the prompt length is not a number.**

### 4.2 By batch size, at depth 512

`dev/bench_conc <gguf> 0-19:gpu.0,20-39:gpu.1 <N> 384 128 2`, one process per cell
(best of 2, N=32 one rep; aggregate decode rate over the batch), measured
2026-11-28 on the current default — both A770 prefill defaults on: tiled expert GEMM
(`moe.tiled=1`) and grouped-u4 gate/up (`PF_MOE_GRP_U4_PF=1` after the fused-plane fix) — with
the same Release AOT `acm-g10`, oneDNN 2026.1, i8 KV, `PF_PREFIX_CACHE=0` core as §4.1.  The
pre-tiled curve is in [§11](#11-history-superseded-cells-and-builds).  Grouped-u4 is
confirmed active: at N=1 the default prefills 384 tokens in 0.414 s (928.2 tok/s) against 0.678 s
(566.3 tok/s) with `PF_MOE_GRP_U4_PF=0`, same first-step argmax 3575; the tiled path prints 37
`[tiled]` lines under `PF_MOE_TILED_DBG=1` (BM=32).  Grouped-u4 is prefill-only, so decode at
N=1 matches §4.1's ~44.6 tok/s.

| N | prefill | decode (aggregate) |
|---:|---:|---:|
| 1 | 928.2 tok/s | 44.70 tok/s |
| 2 | 1 236.0 | 48.14 |
| 4 | 1 453.1 | 80.59 |
| 8 | 1 588.0 | 136.11 |
| 16 | 1 673.9 | 141.97 |
| 32 | 1 294.3 | 150.85 |

* **Aggregate decode grows with the batch, then flattens.**  Aggregate decode rises from
  44.70 tok/s at N=1 to 136.11 tok/s at N=8, then only 141.97 tok/s at N=16 and 150.85 tok/s
  at N=32.  The 9-to-16 segment is the routed experts' decode path: the weight re-read factor
  is `ceil(pairs/M)` per expert, so rows landing on the same experts re-read their weights.
  The older build's curve is in [§11](#11-history-superseded-cells-and-builds).
* **The prefill rate rises with N up to 16, then falls** (928 tok/s at N=1 → 1 236 at N=2 →
  1 453 at N=4 → 1 588 at N=8 → 1 674 at N=16, then 1 294 at N=32) — the grouped-u4 path
  removes the old nearly flat 560–568 tok/s ceiling.  N=32 is a single rep, so its rate still
  carries first-touch cost; the mode-2 batch is capped at `kMaxB * kMaxT` tokens, so prefill
  stops scaling past 16 rows while decode still grows to 150.9 tok/s.

### 4.3 Batched at depth 16 384

Also from the build before the tiled default; see [§11](#11-history-superseded-cells-and-builds).

| N | prefill | decode (aggregate) |
|---|---:|---:|
| 8 | 1 429.8 tok/s (8 × 16 256 tok, 90.955 s) | 76.42 tok/s |

This cell predates the tiled default and is not directly comparable to §4.2's current N=8
(136.11 tok/s); the older same-depth comparison (§11) showed batched decode about 24 % slower
at 16k than at 512, because eight rows' worth of attention over a 16k KV costs extra step work.

The profiling queue property is opt-in and off by default: on oneAPI 2026.2 it costs 0.133 ms
per launch instead of 0.0055 ms (24x), which is why mode-2 prefill submits unprofiled.

### 4.2.1 Grouped expert GEMM: 128-byte superblock fetch (`PF_MOE_SB128`)

Measured 2026-12-05 on the 35B A3B / 2×A770 (same Release AOT `acm-g10`, i8 KV, ctx 512,
`--max-slots 1`).  The default config keeps the u4 gate/up bank on both cards and runs the raw
grouped kernel only for card0's down, so SB128 barely moves it; the all-raw config is where the
grouped kernel does all the expert work.

| config | decode (tok/s) | vs baseline |
|---|---:|---:|
| default banks (shipped) | **45.5** | — |
| all raw, SB128 off | 43.2 | -5.1 % |
| all raw, SB128 on | **44.5** | -2.3 % (SB128 recovers ~3 % of the raw penalty) |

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
~40 GB.  Against the measured host cost (~17.2 tok/s decode, ~7.75 s/chunk prefill) the
break-even is **~23 GB/s for decode** and **~5 GB/s for prefill**, *if the u4 pack is off the
critical path*; the GPU-side compute is only ~1 ms of work per token and ~0.3 s/chunk (secondary
latency estimate).  So PCIe4 x16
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

| configuration | map | R (dev0/dev1) | 662-tok prefill | decode (tok/s) |
|---|---|---:|---:|---:|
| `--moe-vram-mb 17500`, off | 24/24 | 121 / 121 | 38.6 tok/s | 10.6 |
| `--moe-vram-mb 17500`, on | 17/31 | 175 / 92 | **47.8 tok/s** | **13.0** |
| `auto_capacity`, 2nd repeat, off | 24/24 | 156 / 166 | 78.4 tok/s | 14.2 |
| `auto_capacity`, 2nd repeat, on | 17/31 | 232 / 121 | **82.6 tok/s** | **15.5** |

The finite-budget pair used 128 generated tokens and identical greedy streams; the
`auto_capacity` pair used `PF_GEN_REPEAT=2`, 96 generated tokens, and the second repeat is
reported because the first also fills the bank.  The explicit-budget gain is the larger one
(the unskewed 121-slot bank leaves the slow card carrying half the miss traffic); with
`auto_capacity` both cards are full and the tilt mainly moves decode misses to the fast link.
The first repeat of the auto cell is noisier and should not be quoted as a binding result.

**Column definitions.**  `pp` is `prompt tokens / the process's first prefill`, from the engine's
own `[q4] fwd n=<rows>` rows.  One process per cell, so the first prefill also calibrates the
expert bank (~2-3 s): the 373-token cell reads low and the deeper cells amortize it.  `tg` is
the decode rate (tok/s) over the last 64 of 95 decode forwards (`[q4] fwd n=1`), steady-state
after the bank warms.  The box drifts ~10 % between runs; each cell is the best of two.

#### 4.4.1 By context depth, one stream

| depth | prompt | pp | tg | conditions |
|---:|---:|---:|---:|---|
| 373 | 373-token prose | **41.1 tok/s** (9.08 s) | **11.49 tok/s** | `--ctx 4096`, 95 steps, f16; host PLE (`PF_Q4_PLE_DEV=0`) so the greedy stream reaches 95 tokens |
| 4 114 | 4 114-token repeated prose | **67.6 tok/s** (60.8 s) | **10.27 tok/s** | `--ctx 8192`, pooled/sparse QSA, 95 steps |
| 14 960 | 14 960-token repeated prose | **68.7 tok/s** (217.7 s) | **8.70 tok/s** | `--ctx 32768`, sparse QSA, 63 steps |

The two deeper prompts are **synthetic** (the prose repeated; a 15k-token unique document exceeds
the 128 KB single-argument limit), so their routing is degenerate and they are not directly
comparable to a document.  `pp` rises with depth because the one-time bank calibration is
amortized: the 373-token cell's 9.08 s is ~2-3 s calibration, while the 4k/15k cells are the
steady regime at ~68 tok/s.  The 373-token cell is the dense QSA path (the selector is
dense-equivalent under 2 048 keys); the 4k/15k cells take the sparse path (top 2 048 pooled keys
attended on the device) and the device indexer projection.  Decode rate falls from 11.49 tok/s
at 373 tokens to 10.27 at 4 114 and 8.70 at 14 960 as the QSA selector and attention cost grows
with depth.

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
256k).  Its cost is measured at ~2.5k context (ctx 4096, 2 300-token prompt): the f16
**device** path decodes at **6.7-9.1 tok/s**, the i8 **host** path at **4.5-6.7 tok/s**, with
the host QSA split dominated by gather, f32 attention, indexer/update and copies.  The i8
sparse 480-token prefill chunk is 12.7 s against the device path's 8.5 s.  The
default/recommended f16 device path is unchanged by the mirror removal.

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

**Measured configuration** (2026-12-21, final code): 2 × Arc A770 16 GB, AOT Release
(`-DSYCL_INFER_AOT=ON`, device image `acm-g10`), oneDNN 2026.1, driver 12.55.8; model
`/path/to/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`, layer map
`0-19:gpu.0,20-39:gpu.1`, env `PF_PREFIX_CACHE=0 PF_MOE_DOWN_I8=0`, KV auto by context
(**f16 ≤ 64k, i8 > 64k, i4 > 256k**; an explicit `--kv-type` wins).  The depth table uses
`dev/bench_long <gguf> <depth> 32 1 <layer-map>` (prompt = depth, then 32 greedy decode tokens,
one process per cell); the MTP cells use `dev/bench_mtp2` (short context) and
`dev/bench_mtp_long` (depth) with the external Q8_0 sidecar
`/path/to/mtp-Qwen4-35B-A3B-Q8_0.gguf`.

**Current defaults.**

* **Placement and memory.**  `policy.auto_capacity = true` fills each card's expert bank when no
  `--moe-vram-mb` is given: at the measured contexts every cell holds **40/40 layers × 256/256
  experts** resident.  The fused u4 gate/up bank is **capacity-gated** (`policy.u4_expert_bank =
  true`): it packs on the 35B when the whole expert set fits beside the KV pool, and is declined
  at 1M i4 KV where the ~1.0 GiB extra does not fit, keeping the raw bank fully resident.  The
  `--moe-vram-mb` budget is still a ceiling, not a guarantee (`PF_Q4_BANK_RESERVE_MB=128`).
  Profile `policy.kv_tiers` selects the KV type by context (`n_embd=2048`: f16 ≤ 64k, i8 above
  64k, i4 above 256k); `--kv-type` overrides.  The profile prefix cache is enabled
  (`policy.prefix_cache = true`, checkpoints at the 1024-token `kMaxB*kMaxT` chunk boundary,
  carrying GDN/conv state plus PLE history and QSA pool/ring in host USM); `PF_PREFIX_CACHE=0`
  is only the benchmark convention.
* **Scheduler.**  `policy.max_decode_rows = 1`: the scheduler decodes one row per forward and
  serialises sequences (two rows select roughly twice the distinct experts; a 2-row forward is
  not a win).
* **Decode graph.**  `policy.decode_graph = true` records the decode phases
  (`PF_Q4_DEC_GRAPH=1`); the dense decode graph re-arms the deferred QSA indexer update on
  every replay, so a dense prompt that crosses the 2048-key boundary keeps the pool current,
  and the sparse decode path is recorded too (`PF_Q4_DEC_GRAPH_SPARSE`, default on).
  `attn_xmx` now receives the host `step_info` on the i8-KV long-prefill path (fixes the
  long-prefill crash).
* **LM head.**  `policy.head_split = true`: on a two-GPU map the 248320 × 2048 int8 LM head
  is split across the cards (lower/upper half rows, per-row partial argmax merged on the host,
  bit-identical to the full-row head).  `PF_HEAD_U4` defaults **off** when this two-GPU split
  is available and explicit environment values (`PF_HEAD_U4`, `PF_Q4_HEAD_SPLIT`) win.
* **MTP / NextN.**  Opt-in (`--mtp`; `PF_Q4_MTP_DRAFT=1` for the model-owned draft path), with
  draft count default `policy.mtp_k = 4` (`--mtp N` / `PF_Q4_MTP_K` override).  An external
  sidecar is selected with `PF_Q4_MTP_DRAFT_FILE=<mtp-sidecar.gguf>`.  Attention is **dense below
  `idx_top_k = 2048` keys and QSA above** (mathematically identical in the dense region and no
  indexer state there); `PF_Q4_MTP_QSA=1` forces QSA, `PF_Q4_MTP_QSA=0` or `PF_Q4_NOQSA=1`
  forces dense.  The CLI no longer forces `PF_Q4_NOQSA=1` for `--mtp`; the verify chooses
  dense/QSA from its own key budget.  The draft KV ring is **dynamic**: `PF_Q4_MTP_CAP` defaults to **0** (grow on
  demand at ~2 KB/position while keeping cached weights); an explicit value sets a hard ceiling
  and falls back to plain decode with one log line.  Verify state is ensured lazily for the
  request's `k+1` rows, and prompt staging commits **16 positions per batch** by default
  (`PF_Q4_MTP_COMMIT_BATCH=16`; `PF_Q4_MTP_BIG_BATCH=0` caps at 8; `PF_Q4_MTP_EH_SHARED=1`
  stages the compact `eh_proj` activation).
* **QSA.**  Sparse prefill and decode attend the selected pooled cells through
  `qsa_attn_direct_launch` (f16 and i8 read the paged KV rows directly; i4 keeps the compact
  gather; `PF_QSA_DIRECT=0` restores gather + classic attention).  The device selector is used
  at/above `policy.qsa_sel_dev_depth = 8192` (`PF_QSA_SEL_DEV` overrides).  QSA scratch is lazy:
  the compact gather pool and per-layer prefill selector scratch are allocated only on the
  fallback paths, saving **66 MB total** (33 MB/card at 512) and neutral to timing.

### 5.1 By context depth, one stream

Warm cells on the 2026-12-21 final code, conditions above, 32 greedy tokens per cell:

| depth | KV | prefill (tok/s) | decode (tok/s) | stream hash |
|---:|:--:|---:|---:|---|
| 512 | f16 | **925.6** best-of-2 warm (mean 742.1 incl. first-rep calibration) | **56.5** best (mean 55.3) | `d9dad41601e82183` |
| 4 096 | f16 | **895.8** | **49.8** | `f51a32ada66089e0` |
| 16 384 | f16 | **863.8** | **49.5** | `c75a31cc051bd711` |
| 65 536 | i8 | **740.0** | **47.6** | `4675731e8260d98c` |
| 131 072 | i8 | **583.1** | **46.9** | `aba17f1f25f76374` |

Decode is flat across depth (56.5 → 46.9 tok/s from 512 to 128k); the long-context decode
stream hashes are unchanged from the baseline.  The prefill cells above the 2048-key dense
boundary include the direct QSA sparse prefill and the Q5_K/Q6_K DP4A expert kernels; the
long-decode cells include direct
sparse QSA attention, parallel indexer norm/RoPE, fused per-warp top-k, the recorded sparse
decode graph and lazy QSA scratch.  The box drifts ~13 % with thermal/load: an earlier
quiet-window repeat of the same expert-kernel branch measured prefill 4k 910 / 16k 891 / 64k 800
/ 128k 623 tok/s; compare cells only within one run.

**Prefill expert kernels.**  For one 1024-token chunk the routed-expert kernel time is
**302.5 ms** (previously 409.8 ms): fused u4/cb4 gate+up **142.1**, raw Q5_K gate/up DP4A
**55.1**, Q5_K down DP4A **80.1**, Q6_K down DP4A **25.2 ms**.  Q5_K/Q6_K DP4A changes the
fp32 accumulation order (4k prefill logits cosine 0.9937 / RMS 0.38 vs fp32-SLM; top-1 and the
32-token stream hashes are unchanged) and is accepted on the near-tie contract (§7.3), not as
bit-identity.  **Q6_K blocks are 210 bytes, so row starts are only 2-byte aligned**:
`moe_q6_dp4a.cpp` assembles 16-byte loads from 2-byte loads (`q6_load16`); never use an
assume-aligned `vload<uint4>` on a Q6_K row.

### 5.2 Long context, QSA and residency

QSA uses **exact per-token KV** (the pooled main K/V experiment was removed): the sparse
path selects `idx_top_k = 2048` pools of `idx_kpool = 4` indexer keys per query and attends
the full per-token K/V cells of those pools.  The device selector/attention/gather paths
support **f16, i8 and i4** KV.  The recorded sparse decode graph keeps the selector state
across replays, and the dense decode graph repeats its deferred QSA indexer update on every
replay (fixing a stale pool at the 2048-key boundary).  The i8-KV long-prefill path passes
the host `step_info` into `attn_xmx`.

Direct sparse attention (`qsa_attn_direct_launch`) reads each selected paged-KV row through
`dsel`/`src_table` inside the attention warp with the classic arithmetic/split order
(`max|diff|=0` vs gather + `attn_launch` in `test_kernel_units_moe_qsa`, f16 and i8).  The
model-free probe at the 16k shape (T=8, nsp=32, 2051 keys, one 1024-token attention layer):

| per attention layer | gather | classic attn | combine | old total | direct | new total |
|---|---:|---:|---:|---:|---:|---:|
| f16 | 33.1 ms | 29.4 | 4.7 | 67.2 | 22.7 | **27.4 ms** |
| i8 | 18.2 ms | 33.9 | 4.7 | 56.8 | 30.5 | **35.1 ms** |

At 1M context the profile selects i4 KV (5120 MiB total), the raw expert bank remains fully
resident on 2 × 16 GB, and `--max-slots 1` is required because per-slot selector pools grow
with depth; the u4 gate/up bank does not fit there and is declined.  Below 128k the u4 gate/up
bank packs normally (for example 20 + 12 layers across the two cards).

### 5.3 MTP / NextN speculative decode

The 35B bundles its NextN block (`blk.40.nextn.*`); an external Q8_0 sidecar is preferred for
sharper acceptance.  The draft runs on a device K/V ring and the verify runs a batched
multi-row forward (M-row verify kernels, compact `eh_proj`, 16-position prompt staging) with
exact GDN/conv/PLE rollback and QSA indexer-ring rollback on partial accepts.  Below 2048 keys
the verify uses dense attention; above it uses QSA.  The isolated `VBENCH` n=5 verify forward
is **~28.6–29.2 ms per cycle** on this final kernel family (2 × A770 AOT, external sidecar,
with `PF_Q4_VERIFY_RTQ`, verify head split and batched argmax enabled; secondary latency —
the decode rates below are end-to-end).

Short context, 128 tokens, `dev/bench_mtp2`, plain decode **50.4 tok/s**:

| k | MTP tok/s | mean accepted |
|---:|---:|---:|
| 1 | 58.98 | 0.76 |
| 2 | 61.25 | 1.29 |
| 4 | **64.35** | 1.89 |
| 6 | 52.92 | 1.95 |

k=4 detail at 128 tokens: **64.35 tok/s** total (including prefill/stage/init), 44 cycles,
mean accepted 1.89; verify cycle 37.33 ms (draft 6.57, verify 30.36, roll 0.27, resid 0.13 ms;
secondary latency), verify buffers sized to 5 rows, draft device 1143–1151 MiB (verify
265.3 MiB).  At 512 tokens, k=4: **80.31 tok/s** vs plain **53.11 tok/s** (**1.51×**), 156
cycles, mean accepted 2.29, cycle 38.65 ms (draft 7.60, verify 30.70, roll 0.23, resid 0.12 ms;
secondary latency); steady cycle-only `cycle/(1+acc)` = **85.1 tok/s**.

Long-context MTP, 128 tokens, k=4, corpus prompt, external sidecar, same 2 × A770 config:

| depth | prefill (tok/s) | cycles | mean acc | cycle-only (tok/s) | decode incl. stage/init (tok/s) | total incl. prefill (tok/s) | draft device MiB | hash |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 4 096 | 864.0 | 49 | 1.65 | ~48.0 | 41.0 | 16.33 | 1150.9 | `4cf3aaafdef4c3af` |
| 16 384 | 803.1 | 48 | 1.67 | ~47.5 | 34.7 | 5.32 | 1175.0 | `5fe6994cd7403125` |

`cycle-only` is the steady speculative decode rate excluding prompt prefill/staging/init
(labeled cycle-only; derived from cycle/(1+mean_acc)); `decode incl. stage/init` amortises the
prompt staging and request init over the 128 generated tokens; `total incl. prefill` amortises
the prompt prefill too.  One-time staging and init are 182.4 + 203.4 ms at 4k and 731.5 +
203.5 ms at 16k (secondary latency), linear in depth while the cycle saving is per generated
token: short generations at long prompts carry that cost, so break-even grows with depth
(hundreds of tokens).

**Quality contract.**  The speculative path is judged by the margin oracle
([§7.3](#73-the-quality-criterion-the-margin-oracle)), not byte-identical streams: a flip at a
near-tie step (top-1 minus top-2 logit below ~2) is allowed, a confident flip is a defect.
Teacher-forced sidecar acceptance is **137/239 = 57.3 %** (`test_q4exp_mtp_accept`).
`PF_Q4_MTP_SELFTEST` on the final code: 512 dense k=4 first divergence at idx 10, margin
0.219; 4k N=128 at idx 111, margin 0.113; 16k N=128 at idx 79, margin 0.185 — all near-tie
continuations (<2), not confident flips.

**Memory.**  The draft state at k=4 is **1143–1151 MiB** device (previously 1470 MiB with
fixed 9-row buffers); verify buffers for 5 rows are **265.3 MiB** and snapshot rows are
`k+1` (`n-1` written), ensured lazily.  The dynamic ring grows on demand (~2 KB/position;
16k reaches ~1175 MiB) while cached draft weights stay resident; `PF_Q4_MTP_CAP` default 0.
The lazy QSA scratch saves 66 MB total.

### 5.4 Arc 140V (Lunar Lake), one shared-memory iGPU

The same 35B file on a 31.8 GiB-RAM Arc 140V (64 Xe2 EUs, ~28 GiB shared GTT).  The current
default is the **raw expert bank with XMX int8 DPAS gate/up** (`moe.dpas_expert=1`, covering
raw Q4_K and IQ4_XS; Q5_K stays tiled/grouped) and **full residency 40/40 layers**; the u4
gate/up bank is a dead end here (it hangs SYCL-graph replay and is slower: ~190.8 tok/s
prefill / ~13.9 tok/s decode vs the raw bank).  Warm end-to-end cell (`--ctx 1024 --max-slots 1
--moe-vram-mb 26000 --engram-ram-mb 0`, `PF_Q4_PIN_SRC=0 PF_Q4_KEEPCACHE=0
PF_Q4_STREAM_SRC=1 PF_Q4_FREE_FILLED=1 PF_Q4_PLE_DONTNEED=1 PF_PREFIX_CACHE=0`, clean boot,
repeat 1 of the same process): **388.8 tok/s prefill** on a 511-token repeated-sentence prompt
and **~19.2 tok/s decode** (16 greedy tokens).  Repeat 0 is JIT + full-bank upload and is not
a throughput number; one process per boot because the driver does not return GTT after exit.

The PLE/engram table stays on SSD (`--engram-ram-mb 0`): parallel `pread` (`PF_Q4_PLE_THREADS`,
default 16) plus `posix_fadvise(DONTNEED)` keeps the table out of the shared pool; the PLE
block was 59–62 ms per 512-token prefill at 16 threads (486 ms with serial mmap faults).
`PF_Q4_STREAM_SRC`/`PF_Q4_FREE_FILLED` stage the expert fill without holding source and device
copies at once.  The `arc_140v` profile records `trust_free_mem=0`, `ple_device=0`,
`desc_ring=0` and `u4_bank=0` for the Xe2 faults/workarounds (host PLE, blocking copies, aligned
SB128 loads).  The full campaign log is in the history archive.

### 5.5 Verification

Current gates: `test_kernel_units_moe_qsa` (direct f16/i8 decode/prefill, top-k, indexer,
dyn), `test_kernel_units_native`, `test_kernel_units_attn2`, `test_kernel_units`,
`test_kernel_units_moe2` (`PF_SKIP_DPAS=1`), `test_moe_tiled`, `test_q4_ple`, `test_cpu_q4_units`,
`test_dev_profile` / `test_model_profile` / `test_arch_ops`, `test_q4_graph`
(`max|diff|=0`, 8/8), `test_decode_vs_prefill` and the mandatory 0.8B suite;
`ci/check_kernel_coverage.py` 267/267 and `ci/check_arch_boundaries.py` clean.

### 5.6 A770 single-stream prefill round (2026-12-21, supersedes §5.1 prefill column)

Conditions: 2 × Arc A770 16 GB, AOT Release (`acm-g10`), oneDNN 2026.1, same model and
`--layer-map 0-19:gpu.0,20-39:gpu.1`, **ctx 4096**, `--max-slots 1 --engram-ram-mb 65536`,
f16 KV, `PF_PREFIX_CACHE=0`, a fixed **992-token** repeated-sentence prompt, warm repeat after
the first (cold calibration) run, one process per configuration.  This is a single-stream
prefill cell (not the depth-512/4096 decode table above).  The measured wall fell from
**1.057 s → 0.712 s** for 992 tokens (**~950 → ~1417 tok/s**, prefill-progress 1406–1417 tok/s,
best repeat); 24-token greedy output is byte-identical across the round
(`cff6985f071802d346ca24e550a14278`), and a 2114-token prompt crossing the 2048 QSA boundary
matches the host-indexer path exactly.

Per-phase (with `PF_Q4_PHASE=1` waits; ms, 992 tokens, ctx 4096; indicative not absolute):

| phase | before | after | note |
|---|---:|---:|---|
| PLE (layer 1) | 43.7 | **4.8** | PLE buffers kept on device (`PF_Q4_PLE_DEVBUF=1`): device projections + epilogue, only small history/normed D2H; multi-chunk output identical to `PF_Q4_PLE_DEVBUF=0` |
| GDN 30 layers | g 41 core 216 gn 8 o 14 | g 38 **core 92** gn 4 o 12 | `gdn_row_kernel` left 1 warp/EU on 512 EUs; A770 profile `gdn_pf_shared=1` + `gdn_cols=1` uses the shared-SLM float4 recurrence (4096 warps) with 8-token q/k staging (`TB=8`, 91.2 ms) and precomputed beta/g in `gdn_conv_launch`; `TB=4` measured 96.4 ms (more barriers), C=2 115 ms |
| attention 10 layers | g 10.6 core 74.5 rope 2.5 o 6.6 | g 9.8 **core 68.9** rope 1.9 o 4.0 | classic f16 vectorized kernel kept: the 512-EU card wins from its 31k warps; the 16-token tiled f16 GQA8 kernel measured 65.1 ms core vs 59.0 classic at ctx 2048 (10 % slower; `attn_g8_pf=0` on A770, 1 on Iris Xe where it measured 1.45x), HPG-grouped 2/4-head variants measured 807/531 tok/s vs 1337 (env `PF_Q4_ATTN_HPG`, rejected), 2-key unroll 77.8 ms (register pressure, reverted) |
| HC 80 sublayers | ~117–140 | ~96 | status quo after A/B: vectorized `q4_hc_mix_launch` and `PF_Q4_INJECT4=1` were both slower on A770 (mix 13→20 ms, total 0.730→0.715 s when reverted); left opt-in (`PF_Q4_HCNORM_WG=256` default) |
| QSA deferred k-proj | 40.1 (copy .3, gemv 33.1, upd 6.7) | **6.7** | dense-equivalent prefill stages `mixed` 8 MB/layer to host and runs a host BF16 GEMV; now device k-only `qsa_indexer_batch_launch` (`inh=0`, per-device `b.k`) → D2H 0.5 MB/layer into staging, host ring/pool update order unchanged; `PF_QSA_DEV_KPF=0` restores host path |
| final HC + LM head | head phase ~69–73 (incl. qsa flush) | **6.3** | final HC head runs only the last token row with raw Q8_0 f32 GEMV (`q4_up_gemv_launch`); prefill LM head uses the existing lossless Q8_0→int8 grouped GEMV (`i8_grp_quant_gemv_fast_launch`, 1.3 ms); 24-token stream identical |
| routed experts (incl. other FFN) | ~350 | ~300 (residual) | Q5_K/Q6_K DP4A active-row skip + vector loads; fused u4 gate/up kept (`PF_MOE_U4_FUSE=1`); `PF_MOE_U4_FUSE_SEQ=1` (one weight tile, 14.3 KB SLM, 4 WGs/core, bit-exact) was **slower** (0.746 vs 0.712 s) from extra barriers/staging; `PF_MOE_GRP_BN=32` neutral/slower; `PF_MOE_Q5_DP4A_BM=32`/`PF_MOE_Q6_DP4A_BM=32` slower on A770 (keep 64) |

Hardware context measured on the same card: DP4A peak ~8.5 T-MAC/s, pure-read bandwidth
320–380 GB/s (D2D copy 433 GB/s), `bench_dp4a_peak` macro-op peak 7.6–8.7 T-MAC/s, ESIMD DPAS
probe 8.2 T-MAC/s; the oneDNN per-expert u4 path is dominated by ~50 µs fixed cost per call
(M=32: 33.5 ms/layer; M=128: 37.5 ms/layer) and the repo's DPAS expert path stalled >400 s on
A770.  The two-card layer map is strictly serial for a single stream (one card active at a
time), so these cells are per-active-card; real double-card scaling would need tensor
parallelism/pipelined requests.  The current 1417 tok/s is roughly 2.85 GMAC/token × 1417 =
4.05 T-MAC/s aggregate on the active card (about 48 % of the measured DP4A peak, ~10 % of
oneDNN's large-shape XMX capability, and ~17 % of the 1024-token weight-stream bandwidth
ceiling).  `PF_GDN_PF_SHARED`, `PF_GDN_ROWK`, `PF_QSA_DEV_KPF`, `PF_Q4_PLE_DEVBUF` and
`PF_MOE_U4_FUSE_SEQ` are the A/B switches; `gdn_pf_shared=1/gdn_cols=1` and
`attn_g8_pf=0` are pinned in the `arc_a770` profile and `test_dev_profile`.

### 5.7 A770 prefill second round (2026-12-22, measured current code)

Same test conventions as §5.6 (992-token repeated-sentence prompt, warm repeat,
`--ctx 4096 --max-slots 1 --engram-ram-mb 65536`, layer map `0-19:gpu.0,20-39:gpu.1`,
f16 KV, `PF_PREFIX_CACHE=0`), AOT `acm-g10`, oneDNN 2026.1:

- **1417 -> 1805 tok/s** (0.712 s -> 0.557 s wall; prefill-progress 1798-1805 tok/s,
  cold repeat 0.760 s).  24-token greedy md5 with `PF_Q4_DPAS_OCL=0` remains
  `cff6985f071802d346ca24e550a14278`; with the default OpenCL/L0 DPAS expert path
  it differs at a near-tie on that prompt (`f62dea79267c7f7fa5f242848cfa569c`) while
  `test_decode_vs_prefill` passes for both lengths, the layer-0 FFN oracle is cos
  0.99994, and scalar-ref u4/cb4 samples agree to 2.6e-7 / 8.8e-8 relative.
- **GDN**: core 76.8 -> 37.3 ms (2.04x) — `gdn_pf_l16_kernel` SLM-stages q/k/v/beta/g,
  WPW=32 (1024-thread WG, two WGs/head), TB=32 blocks (40.25 KiB SLM/WG), q read after
  state update; bit-identical (`max|diff|=0`).  Envs: `PF_GDN_PF_L16`, `PF_GDN_PF_STAGE`,
  `PF_GDN_PF_WPW`, `PF_GDN_PF_TB`.
- **HC/PLE**: HC 103.6 -> 77.2 ms (−25.5%): prequantized HC down (`combine_norm_quant`
  + `gemm_i8_csr_nocorr`, `PF_Q4_HC_PF_Q=1`), fused silu+quant up input
  (`PF_Q4_HC_SILUQ=1`), token-batched inject/mix (`PF_Q4_INJECT_TOKS=4`) with identical
  md5.  PLE stays ~4.4-5 ms on the device-buffer path.
- **Attention/QSA**: exact f16 prefill kernel `PF_ATTN_F16V2=2` + prefill-gated
  unstaged combine (`PF_ATTN_COMBINE_STAGE=0`): dense attn core 76.3 -> 55.8 ms
  (43.5 ms in the integrated tree), bit-identical.  Default exact set also enables
  `PF_QSA_IDX_GEMM=1`, `PF_QSA_UPD_BATCH_PAR=1`, `PF_QSA_TOPK_ROWS_FAST=1`; 3107-token
  sparse chunk −10.2%, tail −50%.  QSA sparse wave default is kMaxB for moderate
  contexts (`PF_QSA_PF_WAVE`, 1467 -> 1504 tok/s sparse chunk, identical md5; long
  1M contexts keep 8).  Near-exact opt-ins (`PF_ATTN_F16V2=1`, `PF_QSA_DIRECT_V2=1`,
  `PF_QSA_SCORE_TILE=1`) remain optional because they flip low-margin routes.
- **Routed experts (A770 256-GRF OpenCL/L0 DPAS, `arc_a770.moe.dpas_ocl=1`)**:
  embedded build-time `ocloc` zebin loaded into the SYCL queue's native Level-Zero
  context; grouped u4/cb4 gate/up with mixed hot-MT4/cold-MT2 tiles, variable pair
  counts, bank keyed u4 layout unchanged, fused epilogue.  Kernel prototype 10.14 T-MAC/s
  uniform-32 (vs grouped DP4A ~3.9 T-MAC/s), 5.15 T-MAC/s on routing-like skew;
  full model warm A/B +6-9.5% (1420 -> 1555 tok/s before other tracks).  The bucket
  oneDNN u4 prototype (`PF_MOE_BATCH_U4=1`) gives ~25% gate/up on skew but stays
  opt-in (cold oneDNN shape creation ~80 ms; +3% warm); cb4 Q5_K/Q6_K down and the
  expert-upload paths are unchanged.
- Tests: `test_dev_profile`, `test_kernel_units`, `test_kernel_units_attn2`,
  `test_kernel_units_moe_qsa`, `test_kernel_units_moe2`, `test_moe_tiled`,
  `test_q4_ple`, `test_moe_dpas_ocl`, `test_moe_batch_units`,
  `test_decode_vs_prefill` (35B, 65/512 tokens), kernel coverage 271/271,
  arch boundaries clean.  Rejected: tiled f16 GQA8/HPG grouped/2-key-unroll attention
  on A770, ESIMD DPAS M>8 tiling (128-GRF spill wall), GDN double-buffer/prefetch/TB4,
  vectorized HC mix, custom DP4A HC up/down, oneDNN u4 per-expert calls.

### 5.8 A770 prefill third round (2026-12-22, current code)

Same 992-token repeated-sentence prompt and conditions as §5.7, AOT `acm-g10`,
oneDNN 2026.1, context 4096, f16 KV, `PF_PREFIX_CACHE=0`:

- **Short prompt: 2399 -> 2486-2511 -> 2601 -> 2715 -> 2797 tok/s** (warm prefill
  0.413 -> ~0.391 -> 0.381 -> 0.365 -> 0.355 s).  The 3098-token
  `docs/architecture.md` excerpt measures **2119 -> 2253 -> 2330 tok/s**.
  Includes: parallel warm-hit PLE gather (`PF_Q4_PLE_HIT_THREADS=8`, PLE 4.4 -> 4.1 ms,
  bit-identical), dense f16 DPAS attention enabled from 512 keys
  (`PF_XMX_F16_MIN_KEYS=512`; greedy flips only at near ties, step0/step1 margins
  0.02/0.08; output max|dlogit| ~2, cos 0.987), parallel deferred QSA host
  pool/ring update across attention layers (`PF_QSA_UPD_THREADS=8`, greedy output
  identical to 1/8/10 threads; +~20 tok/s wall), and a predecoded signed-int8
  Q6_K down store for the OCL DPAS prefill path (`PF_Q4_DN_I8`, 2176 MiB on
  device 1, 3.9 s setup): down 66.2 -> 55.0 ms, expert total 164.3 -> 153.6 ms,
  greedy output identical on the 992 prompt, layer-39 FFCMP oracle cos 0.999932
  vs CPU int8 reference.  Extending the same predecoded store to Q5_K fits 18
  layers at the default 512 MiB reserve (20 at 64 MiB; 4896-5440 MiB device),
  bringing the short prompt to 2647 tok/s and layer-0 FFCMP cos 0.999939.
  `forward.cpp` now copies only the last residual row for the prefill head
  (32 KiB instead of 32 MiB) and skips the unused chunk-end residual copy for
  non-last chunks, taking short/long to 2715/2253 tok/s with identical greedy
  outputs.  The f16 DPAS attention path now uses a 32x16 tile at 128-GRF
  occupancy, fused softmax+DPAS-A pack (no intermediate p16), padded SLM, and a
  vectorized output kernel: dense per-layer attention 2.07-2.10 -> 1.57-1.62 ms
  (24% faster; short logits max|diff|=0, unit tests bit-exact), sparse QSA
  chunk 7.68 -> 6.48 ms.  D2H/H2D residual handoff is pipelined in 4 MiB
  full-duplex chunks across the two queues, saving another ~7 ms per chunk on
  the 992 prompt.  `PF_QSA_IDX_GEMM_WG=512` is slightly slower than the 1024
  default on the 3098-token prompt and stays unset.
- **GDN DPAS (opt-in `PF_GDN_DPAS`, not shipped):** the WG32 register-state f16 DPAS
  core is 13.27 ms vs l16 24.6 ms for 30 layers, but device prep is 23.12 ms
  (prep+kernel 39.76 ms, full prefill -1.8%; 992-token greedy output byte-identical,
  logits cos 0.9935; flips on the 3091-token prompt are near ties).  The patch is
  archived in `dev/dpas_grouped/p6_gdn_dpas_integration.patch`; keep default off until
  prep drops below the ~11 ms core saving.
- **Validation:** `test_q4_ple` OK, `test_moe_dpas_ocl` incl. new down-int8 unit
  case OK, kernel coverage 279/279, arch boundaries OK; PLE/QSA changes are
  bit-identical and dense XMX near-tie evidence is in the logits comparison above.

### History

All earlier qwen4exp campaign logs — decode rounds 1–12, MTP rounds 1–6, long-context QSA
rounds, the Arc 140V experiments, superseded tables, rejected ideas and their conditions — are
archived in [history/qwen4exp-performance.md](history/qwen4exp-performance.md).  That file is
**historical only**; do not quote its numbers as current.  The design-level record is
[design 18](design/18-qwen4exp.md).

## 6. Qwen3.8-27B — the dense model

`Qwen3.8-27B-UD-Q4_K_M.gguf`, `qwen35`: 64 layers, 16 full-attention (24 query heads over 4 kv
heads, head_dim 256) and the rest Gated DeltaNet, 15.4 GiB of weights, `--layer-map
0-31:gpu.0,32-63:gpu.1`.

### 6.1 By context depth, one stream

`dev/bench_tg <gguf> <depth> 64 3 0-31:gpu.0,32-63:gpu.1`, one process per cell,
i8 KV, `PF_PREFIX_CACHE=0`.

| depth | decode |
|---:|---:|
| 1 024 | 15.08 tok/s |
| 4 096 | 14.88 tok/s |
| 8 192 | 14.60 tok/s |
| 16 384 | 14.06 tok/s |

The **isolated 512-token prefill** from an empty KV (`bench_pf`, 5 reps) is **507 tok/s** (1.010
s, the mean 504), argmax 4821.

* **The decode rate falls smoothly with depth.**  From 15.08 tok/s at 1 024 to 14.06 tok/s at
  16 384, the loss is the attention over the growing KV: the 27B's 16 attention layers have
  head_dim 256 over 4 kv heads, so the decode's kv-head read is re-read 6 times per layer.
  The depth sweep with the older prefill columns is in [§11](#11-history-superseded-cells-and-builds).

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

| N | prefill | decode (aggregate) |
|---:|---:|---:|
| 8 | 823.7 tok/s (8 × 16 256 tok, 157.889 s) | 41.07 tok/s |

Against the same batch at depth 512 (62.48 tok/s), batched decode is **34 % slower** at 16k of
context; per row the 16k batch delivers ~5.1 tok/s against 12.26 tok/s single-stream, i.e. at
16k of context the eight rows have stopped paying for each other: the attention over the 16k KV
dominates and does not amortise over the batch the way the weight pass does.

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
| first prompt (5 tokens), incremental | ~14.3 s first-token load, then **1.08 tok/s** steady |
| same, whole-sequence recompute (`--naive`) | **0.35 tok/s** (worsens with T) |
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
prompt **5.81 tok/s at 18000 MB** (bank hit 70.3 %) and **5.44 tok/s at 16000 MB** (hit 67.1 %);
a 12-token prompt (`The capital of
France is Paris and the capital of Germany is`, 16 words) reads 3.82 tok/s on its first forward
and ~5.00 tok/s steady (hit 58.0 %).  Decode, differenced over 64 forward-only
tokens from an 80-token prompt: **7.35 tok/s** at 18000 MB.  The dense
projections sum to **28.8 ms of per-token component work** (sum of per-call microbench times
over 40 layers: `wq_a` 0.117, `wq_b` 0.125, `wkv` 0.024, `wo_a` 8x0.027, `wo_b` 0.123, shared
ffn 0.113 ms per layer), against an `attn` phase that also contains the MLA core.  The batched-dense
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

| cell | raw (`PF_DS41_DENSE_STORE=0`) | k5 store | delta (rate) |
|---|---:|---:|---:|
| decode, ctx 512 (tok/s) | 5.82 | **8.05** | +38.3% |
| prefill, 320-token prompt (tok/s) | 5.55 | **7.51** | +35.3% |
| decode, 3.6k depth (tok/s, 1 rep each) | 4.81 | **5.37** | +11.7% |
| k5 + Q8_0 int8, decode ctx 512 | - | 8.00 | Q8 neutral |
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
decode is prompt-independent within noise (14.35 tok/s here; 14.88 / 14.86 / 14.14 on the same
three prompts), so it is quoted once.

| prompt | plain (tok/s) | MTP k=4 (tok/s) | speedup | acceptance |
|---|---:|---:|---:|---:|
| technical explanation | 14.35 | **25.48** | 1.78x | 1.84 |
| story opener | 14.35 | **19.00** | 1.32x | 0.84 |
| code continuation | 14.35 | **27.43** | 1.91x | 2.08 |

(the acceptance column is the engine's own `acc` (`PF_MTP_TIME=1`): 1.84, 0.84 and 2.08 on the
three prompts)

Re-measured on the bench box (AOT, 2x A770, greedy, `Explain in detail how attention works in a
transformer model, step by step.`, **400 generated tokens**, one process per cell):
**14.33 tok/s plain, 20.96 tok/s with MTP k=4 = 1.46x**, and 15.87 tok/s at k=2 (1.11x).
The plain figure matches the table above (14.35), so the difference is the depth: at 400 keys the
verify's attention costs more than a 128-token decode's, and the speedup shrinks with it.  The
acceptance is what moves, and the acceptance is prompt-dependent.

**Acceptance, not the engine, is what moves the speedup.**  The cycle cost is nearly constant
across the three prompts, while the speedup spans 1.32x-1.91x.  Nothing about the engine differs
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
| decode (tok/s) | 21.7 | 29.6 | 38.3 | 41.7 | **45.9** | 49.8 |

`n_max=5` is the shipped default, and the *prompt* is the headline:

| prompt at `n_max=5` | acceptance | decode (tok/s) | vs its own plain baseline |
|---|---:|---:|---:|
| code continuation | 4.25 | 45.9 | **3.08x** |
| technical explanation | 2.19 | 27.9 | 1.88x |
| story opener | 0.49 | 13.0 | **0.92x — slower than no drafter** |

At an acceptance of 0.49 each cycle emits 1.49 tokens (~13.1 tok/s, against ~14.35 tok/s plain),
and **no `n_max` rescues it** — the whole sweep above is slower than 45.9 tok/s on the story
prompt. Acceptance has to be checked per workload before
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
| page text decode (676 tokens) | **4.60 s** (**147 tok/s**) |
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

**The decode rate falls smoothly with depth, with no knee.** The weight pass sets the
empty-KV ceiling and the attention over the KV lowers the rate as depth grows: the 27B runs
15.08 tok/s at 1024 and 14.06 tok/s at 16384; the 35B A3B runs 44.61 tok/s at 512 and 24.24
tok/s at 131072.  The 27B re-reads each kv head more often per token: its 16 full-attention
layers have 24 query / 4 kv heads at head_dim 256 (six query heads per kv head), while the 35B
has 10 full-attention layers with 16 query / 2 kv heads at the same head_dim 256 (eight query
heads per kv head).

**qwen4exp is the exception: its decode rate falls at the sparse-QSA boundary and with
depth.**  The 2026-12-19 cells showed 11.3 tok/s at 512 (dense), 9.1 tok/s at 3.6k and 8.4
tok/s at 14.6k; the current code (§5.1) runs 56.5 tok/s at 512 and 46.9 tok/s at 128k.  The
selector scores every pooled key before choosing the top 2 048, so its cost grows with the key
count while the device attention stays fixed at 2 048 rows.

**Batching amortises the weight pass, then the per-row gain shrinks.**  Aggregate decode grows
with the batch, from 44.70 tok/s at N=1 to 150.85 at N=32 on the 35B A3B (§4.2), with the
smallest increments in the 9-to-16 segment (routed experts' `ceil(pairs/M)` re-read).  On the
27B's current AOT serving table, N=8 is 47.00 tok/s and N=16 is 40.18 tok/s.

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

| depth | prompt | prefill | prefill rate | decode |
|---:|---:|---:|---:|---:|
| 512 | 384 | 0.806 s | 476 tok/s | 13.41 tok/s |
| 16 384 | 16 256 | 16.522 s | **984 tok/s** | 12.26 tok/s |
| 65 536 | 65 408 | 74.154 s | 882 tok/s | 9.70 tok/s |

The average prefill rate peaks at ~16k of prompt (984 tok/s) and then falls as
the prompt attends to its own KV.  §6.1 carries the current decode-only sweep.

### Dense batched decode on the 27B (pre-nat_gemm_big)

`dev/bench_conc <gguf> 0-31:gpu.0,32-63:gpu.1 <N> 384 128 3`, one process per cell, measured on
the build before `nat_gemm_big`:

| N | prefill | decode (aggregate) |
|---:|---:|---:|
| 1 | 476.3 tok/s | 13.41 tok/s |
| 2 | 628.5 tok/s | 18.93 tok/s |
| 4 | 748.7 tok/s | 34.36 tok/s |
| 8 | 826.8 tok/s | **62.48 tok/s** |
| 16 | 872.7 tok/s | **45.20 tok/s** |
| 32 | 898.3 tok/s | 76.45 tok/s |

* **The aggregate is not monotone: it drops 28 % from 8 rows to 16.**  On the
  measured build the cause was the native GEMM's **M ≤ 13 boundary**
  (`nat_gemm_launch`): above 13 rows the dense layers left the native u4 path
  for oneDNN's int8 matmul, a different cost shape that cannot be recorded into
  a SYCL command graph.  This is the same boundary the 35B's measurement found on
  the *prefill* side, and on a dense model it is worth far more than on the MoE.
* Throughput recovers to 76.45 tok/s aggregate at 32 rows: the weight pass is
  amortised over 32 rows and the attention over the KV is shared.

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

* decode **3.6-3.7 tok/s** against **2.8-3.0 tok/s** before the performance pass;
* prefill **5.7-6.4 tok/s** (5.6-6.1 at 16000 MB), against **3.6-4.1 tok/s** before;
* a 320-token prompt: 6.09 tok/s at 16000 MB (hit 88.0 %) and 6.39 tok/s at
  18000 MB (hit 90.7 %);
* same-stream phase split (`PF_DS41_TIME=2`): attention 90 ms, MoE 173 ms (about 140
  of it H2D), head 2.2 ms, other ~10 ms per token (secondary component latency);
* startup: 15.4 s JIT / 14.45 s AOT with the pinned staging ring (30.1 s with
  pageable copies).

These are superseded by the cells in §6.4 (decode 7.35-8.05 tok/s, prefill 5.8-7.5 tok/s).

The opt-in `PF_DS41_BATCH_PF=8|16|32` implements the layer-major `forward_chunk` predicted at
1.15-1.18x in the dense projections. On two A770 (AOT Release, IQ2_XS shards, bank 18000 MB, ctx
512, greedy) prefill is **9.04 -> 11.1-11.2 tok/s (1.21-1.23x)** at 234 tokens, 8.00 -> 9.72
tok/s at 84, and 9.19 -> 11.09 tok/s at 514, with bank hit and VRAM unchanged. The output is NOT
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

| depth | prompt | prefill | prefill rate | decode |
|---:|---:|---:|---:|---:|
| 512 | 384 | 0.515 s | 745 tok/s | 26.38 tok/s |
| 4 096 | 3 968 | 3.127 s | 1 269 tok/s | 25.91 tok/s |
| 16 384 | 16 256 | 11.008 s | **1 477 tok/s** | 24.54 tok/s |
| 65 536 | 65 408 | 46.764 s | 1 399 tok/s | 20.20 tok/s |
| 131 072 | 130 944 | 105.466 s | 1 242 tok/s | 15.54 tok/s |

Batch at depth 512, `dev/bench_conc <gguf> 0-19:gpu.0,20-39:gpu.1 <N> 384 128 3`, one process
per cell:

| N | prefill | decode (aggregate) |
|---:|---:|---:|
| 1 | 745.1 tok/s | 26.38 tok/s |
| 2 | 993.1 tok/s | 35.70 tok/s |
| 4 | 1 184.2 tok/s | 60.91 tok/s |
| 8 | 1 309.9 tok/s | 101.12 tok/s |
| 16 | 1 382.9 tok/s | 122.05 tok/s |
| 32 | 1 417.4 tok/s | **168.33 tok/s** |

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
| **difference** | 100 | 17.37 s | **5.7 tok/s** |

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
the pure model path (two rows in one step vs two single-row steps).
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
**800 generated tokens**, one process per cell): **4.74 tok/s plain,
5.63 tok/s with the drafter at n_max 3 = 1.19x**, and 5.31 tok/s at
n_max 4 (1.12x) - n_max 3 is still the sweet spot.  The absolute numbers are
higher than the 200-token table below because the decode runs at depth 800;
the ratio is the comparable figure.  A 200-token cell is too short to measure
this drafter: its oneDNN primitives are JIT-compiled at first use and the arch's
direct path cannot be warmed inside one process (see below).

Measured (AOT, 2x A770, greedy, `The quick brown fox...` over 200 generated
tokens): **5.59 tok/s plain, 6.80 tok/s with the drafter = 1.22x**.  The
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

### 5.9 Long-context prefill (qwen4exp 35B, 2x A770, 2026-12-23)

Conditions: AOT Release `acm-g10`, oneDNN 2026.1, `PF_PREFIX_CACHE=0`,
`--ctx 65536`/`131072`, `--max-slots 1 --engram-ram-mb 65536
--layer-map 0-19:gpu.0,20-39:gpu.1`, greedy `--temp 0 --top-k 1`, repeat 2.
Prompts are repetitions of a 12.5 KB architecture paragraph; actual token
counts are from `[prefill] N/N`.

| context | tokens | KV tier | warm prefill | notes |
|---|---:|---|---:|---|
| 3.5k | 3,508 | f16 | 2239 tok/s | |
| 64k | 63,144 | f16 (policy) | **1526 tok/s** | KV 1280 MB total; i8 1382 tok/s (−9.4%) |
| 128k default (per-layer selector) | 126,288 | i8 (policy) | **1232 tok/s** | KV 1280 MB; driver free 673/475 MB; fits |
| 128k staged selector | 126,288 | i8 | 907 tok/s | old automatic path; host D2H/full H2D costs ~37 s |

The 128k staged-vs-per-layer difference is the largest long-context win:
per-layer selector pools are 40 MB/card and still fit beside the full-residency
expert bank and committed i8 KV, so the automatic crossover is now 48 MB/card
(~>155k context); `PF_QSA_PF_STAGED=0/1` still forces the choice. At 64k,
QSA sparse selection + attention is ~42% of prefill wall (selection grows
linearly with depth ~10 ms/chunk at 3k to ~148 ms/chunk at 62k; sparse
attention ~225 ms/chunk once selection saturates). Routed expert gate/up +
down are ~25% of 64k segtime, HC ~12%, GDN ~11%; i8 KV's direct-attention
path is ~9% slower than f16 at the same 64k depth.

### 5.10 Two-stage chunk prefill pipeline (`PF_Q4_PP`, 2026-12-23)

**Auto-on** (`PF_Q4_PP` unset; `=0` disables, `=1` forces) for eligible full-resident
oneDNN configurations: gpu0 runs embed/PLE + layers 0-19 for chunk k+1 while
gpu1 runs layers 20-39 for chunk k; in-flight capped at 2 chunks with two
32 MiB pinned boundary buffers (chunk 1024; chunk 512 halves to 16 MiB and
costs +~12-17% from doubled chunk overhead, so 1024 is chosen). QSA
flush/finalize is partitioned by attention layer, per-parity pending
prefix-cache checkpoints commit in chunk order, and cancel/error releases
pending states and clears `pc_active`. MTP/verify, multimodal, host-router,
non-oneDNN shared fallback, bad layer maps, and prefix-cache non-cold-grid
chunks still fall back to serial. Warm greedy prefill, `PF_PREFIX_CACHE=0`,
repeat 2:

| prompt | serial | PP 1024 | speedup | stage0 / stage1 |
|---|---:|---:|---:|---|
| 3,508 (4k ctx) | 2242 tok/s | **3326 tok/s** | **1.48x** | 187 / 179 ms avg |
| 63,144 (64k) | 1529 tok/s | **2974 tok/s** | **1.94x** | 330 / 335 ms avg |
| 126,288 (128k) | 1238 tok/s | **2396 tok/s** | **1.93x** | 403 / 421 ms avg |

4k/64k greedy outputs are byte-identical serial vs PP; at 128k the first-step
flip is a near tie (serial margin 0.483, PP 0.510, `max|dlogit|` 2.18).
Stage balance is within ~1% at 64k and ~4% at 128k; wavefront wall vs max
stage sum is 0.35-0.41 s (fill/drain + tail).`
`test_q4_pp` validates serial vs auto/forced PP, prefix-cache cold/hit/resume
(4k and 128k `TEST_Q4_PP_BIG=1`; deterministic-router logits `max|d|=0`),
slot reuse/multi-slot, cancellation cleanup, fallback gates, and PC-off/PC-chunk
paths; `test_q4_pp_units` pins the gate matrix/chunk planner hermetically.
Server PC-on cold path measured: 4k 2.846 s PP vs 3.522 s serial (1.24x), 64k
48.289 vs 77.942 (1.61x), 128k 122.544 vs 246.719 (2.01x); 128k PC memory
fits (KV 1231/1280 MB, device free ~700 MB, checkpoint extras ~1.20 GB, host
peak RSS 7.1 GB at default engram tier). With PC off, PP is 1.10x e2e at 4k
(cold first request; repeat1 1.44x) and 1.90-1.94x at 64k, 1.93x at 128k.
Next extensions: arbitrary stage/card count.

### 5.11 Long-context QSA / prefix-cache PP / decode updates (2026-12-23)

- QSA long-context selectors: tiled `R=8 x P=64` f32-pool score kernel,
  flat sparse-prefill split cap (`nsp=4` on A770), hardware-exp/fma direct-v2
  online softmax. Serial warm prefill: 64k 1538 -> **1751 tok/s (+13.8%)**,
  128k 1246 -> **1429 tok/s (+14.7%)**; short 992/3098 ~unchanged; 64k/128k
  generated token identical. With `PF_Q4_PP=1` the new 64k cell is
  **3392 tok/s** (4k 3331). Unit `test_kernel_units_moe_qsa` and
  `test_decode_vs_prefill` 8/8 pass; coverage 282/282.
- `PF_Q4_PP=1` now permits prefix-cache capture on the cold chunk grid with
  per-parity pending checkpoints, ordered commit after both stages, QSA
  checkpoint finalize, and a reentrant CPU `par()` pool. Measured cold PP+PC:
  4k 1227 vs serial 1031 tok/s (1.19x), 64k 1329 vs 755 (1.75x); repeated
  4k/64k warm hits return correct cached counts/output. Remains opt-in; warm
  hit paths are unchanged (~0.79 s 4k, ~0.98 s 64k request).
- Pure decode audit: decode graphs already contain no oneDNN (grouped-int8
  SYCL GEMV); cold prompt PLE miss page faults were ~7.8 ms/token. New default
  `PF_Q4_PLE_PREAD=1` resolves non-resident 16-gram rows with parallel pread
  before the original in-order dequant/cache update: cold prompt gen
  1.008 -> 0.844 s (24 tokens, -16%), steady step ~25.2 -> 18.7 ms; warm
  OS-cache path essentially unchanged (0.10 -> 0.13 ms). `bank.cpp` reserves
  VRAM for MTP draft/verify when MTP is on.

### 5.12 Decode/MTP audit and fixes (2026-12-23)

- **Decode profile (short context, warm):** ~17-19 ms/token (~54-58 tps);
  HC ~4.0-4.4 ms (cooperative `hc_coop` already fuses down/up/mix/inject),
  GDN ~5.3 ms (state is fp32: 32*128*128 floats = 2 MiB/layer, 60 MiB total;
  recurrence core ~1.0 ms, projections already fused), MoE ~4-6 ms (router/
  shared fusion, u4/cb4 gate+up+SiLU+quant one launch, fused down+weighted
  reduce; no per-expert launches), attention/QSA ~2.6 ms, head ~1.0 ms,
  PLE ~0.3-1.2 ms. 64-WG HC and fp16 GDN-state experiments did not pay off.
  A770 `decode.gdn_conv_persist_wgs` 64 -> **128** is bit-identical and
  ~0.10 ms/token (~0.5%) faster; default profile and test updated.
  Grouped-int4 crossbar packing would cut dense weight bytes ~47% but needs
  re-quantisation from source Q4_K and a second store for prefill (VRAM tight);
  deferred.
- **MTP audit (prompt992, max64):** Verify M=5 already uses single-weight-read
  M-row kernels (`q4_verify_i8_gemv_launch`, fused shared/verify/GDN kernels,
  split `i8_grp_gemv_rows_multi_launch` head), not looped M=1 GEMV/oneDNN.
  VBENCH M=5 29.30 ms vs M=1 22.78 ms (+6.5 ms, mostly routed experts);
  phases at n=5: dense ~18.6, routed/shared/router ~15.5, head 1.47 ms;
  4 draft steps 12.0 ms.  Root cause of bundled MTP acceptance 0 was the Q5_K
  draft path treating type 13 as F32 and Q8_0 expert kernels on Q5_K; fixed
  with `gemv_group` + `q4_hc_mix` and type gating -> bundled acceptance
  2.15/4; Q8_0 sidecar 3.64/4 gives **111.9 tok/s (2.03x plain 55.1 tok/s)**.
  `PF_QSA_VFY_DIRECT=1`: verify rows skip dense-masked XMX for direct
  selected-key attention; depth-3098 verify 50.12 -> **35.98 ms (-28%)**,
  cycle 60.42 -> 46.24 ms, 16-token output identical to baseline; GDN verify
  weight-scale staging via SLM is bit-exact.  PLE overlap (<=0.5-2.5 ms) and
  grouped-int4 (could save ~18% of Q5_K down stream) are low-ROI for now.
