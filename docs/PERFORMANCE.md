# PERFORMANCE.md — measured throughput

This is the project's **latest-only** throughput table: prefill and decode by context depth and
by batch size, per model and per speculative path, on one fixed piece of hardware.

**Do not append measurement rounds here.**  Update the existing table/cell in place and every
sentence/doc/comment that quotes the old number; move superseded measurements to
[`history/`](history/) (currently [`history/qwen4exp-performance.md`](history/qwen4exp-performance.md)).
Every model section must have a context-depth table (512 / 4k / 16k / 64k / 128k / maximum
supported context, pp and tg in **tok/s**), a 0-context concurrency table (N=1/2/4/8/16/32,
pp512 and tg128 in tok/s; reduce with a capacity/speed reason if required), and a drafter
off/on decode table (MTP/DSpark/DFlash as supported, tok/s).  Missing cells need an explicit
reason; never invent a number.  The full rule is in
[`../AGENTS.md`](../AGENTS.md#performancemd-is-the-single-latest-measurement-table).

**HARD REQUIREMENT: prefix cache enabled** is the baseline for every official performance
number; report cold-miss and warm-hit separately. `PF_PREFIX_CACHE=0` is diagnostic-only and may
never be the condition for a published table or used to hide a prefix-cache regression.

Current numeric refresh scope: **qwen4exp-family** (§4.4 Qwen3.8-Flash-Next, §5 Qwen4-35B-A3B) and **§6.4 DeepSeek-V4.1-Flash**; other model sections retain their last measured tables until their measurement window.  Every number here carries the
conditions it was taken under: a different `PF_*` switch selects a different kernel, and the
same binary measures ~13 % apart on different days.  Reproduce commands are in
[§10](#10-reproducing); §5 cells were measured 2026-12-28 on oneAPI 2026.3/oneDNN 2026.1, §4.4 retains 2026-12-26 cells, and §5.3 MTP retains 2026-12-26 (oneAPI 2026.2) unless a row says otherwise.

## 1. The measurement conditions

| | |
|---|---|
| hardware | 2 × Intel Arc A770 16 GB (DG2), i9-10940X, 247 GB host RAM |
| driver | 12.55.8, as shipped on the box |
| build | AOT Release (`-DSYCL_INFER_AOT=ON`, the device image baked for `acm-g10`), `-O2` device code |
| device profile | `arc_a770` on both cards (`PF_DEVICE_INFO=1` prints the resolved profile and its provenance) |
| KV cache | per-model policy / `--kv-type`; qwen4exp §5 auto f16 ≤64k, i8 >64k, i4 >256k |
| prefix cache | **per section**: current §4.4/§5 cells are PC-on with cold/warm split; older model sections retain their last recorded conditions until their measurement window |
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
| Qwen4-35B-A3B | `Qwen4-35B-A3B-UD-Q4_K_M-0000N-of-00002.gguf` | `qwen4exp` - HC + PLE + QSA, 40 layers + bundled NextN, 256 experts (top-8), merged tensors | two cards; all 40 layers resident, native raw gate/up bank, 40/40 experts/layer with `--kv-cap-mb 5184` (native raw default; ~251/256 at 6144) at 1M i4 KV — see §5 |
| DeepSeek-V4.1-Flash | `DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-0000N-of-00007.gguf` (+ Engram) | `deepseek41` - all-MoE, MLA/DSA, mHC, Engram, DSpark sidecar | two cards + host Engram bank (§6.4) |
| Inkling-2-Mini | `Inkling-2-Mini-UD-Q4_K_M.gguf` | `inkling2_loop` - looped-MoE, no RoPE, DSpark sidecar | two cards (§12) |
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
cards.  **Configuration** (AOT Release, 2x Arc A770, main `5556a78`, oneAPI 2026.2, oneDNN
2026.1; 2026-12-26 bench): `--layer-map 0-19:gpu.0,20-47:gpu.1 --moe-vram-mb 14000 --kv-type f16
--max-slots 16`, tail-skip 0 (exact expert set), exact per-token QSA KV with the device
selector, PC **on** for the current table (PC-off diagnostic listed separately), the defaults
`PF_Q4_PREFILL_K32=1`, `PF_Q4_PF_SUPER=0` and PLE auto IO selecting buffered io_uring on the
disk-backed table (RAM tier 2560 MiB).  The 20/28 split is the x8 slot, so the x16 card gets
more layers.  The previous 2026-12-17 PC-off table is retained in the history section.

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

**Startup and footprint (2026-12-26 shared-host bench).**  Init-to-ready varied **50.5-73.3 s**
for the PC-on cells (PC-off cells 50.5-172.0 s); the 71.7 GiB pinned source load took
**22.4-158.1 s (0.49-3.44 GB/s)** because the host was shared, so startup is not a clean cell
here.  Peak RSS was 3.38/4.13/4.49 GiB at depth 512/4096/16384.  The shards stay in page
cache (~99 GiB) because the pinned expert source is locked physical memory; the cold floor is
the drive (~1.0-1.15 GB/s sequential).  The 71.7 GiB routed bank stays host-resident; the
routed-down host int8 store is built only for layers that do not bank (0.9 GiB).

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

**Column definitions (latest bench).**  `pp` is prompt tokens / the bench prefill wall (one
forward, timing excludes decode); `tg` is the decode rate over the `--tg 128` steps including
per-step sync, logit fetch and host argmax.  `--warmup 1` absorbs bank calibration; cold cells
use a fresh nonce, warm cells prime the same prompt and report `cached_tokens`.  One process per
depth (`reps 2` for 512/4096, `1` for 16384) on the shared box; the box drifts ~10 % between
runs.  A 512-token prompt is below the 1024-token checkpoint grid and has no resumable state.

#### 4.4.1 By context depth, one stream (PC on, latest default)

Command per depth: `sycl-infer --model Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf
--layer-map 0-19:gpu.0,20-47:gpu.1 --moe-vram-mb 14000 --max-slots 16 --kv-type f16 bench --json
--pp 1 --tg 128 --depths D --reps R --warmup 1 --prefix-cache on` (bench build `5556a78`, AOT
Release `acm-g10`; prompt = D - 128 from the bench's fixed filler, unique nonce for cold).

| depth | prompt | cached / suffix | pp cold tok/s (wall) | warm suffix / effective pp | tg cold | tg warm |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 384 | 0 / 384 (no state) | **80.89** (4.747 s) | 79.92 (full recompute) | **9.92** | **9.87** |
| 4 096 | 3 968 | 3 072 / 896 | **135.90** (29.197 s) | 896 at 135.7 → **600.93 eff** (6.603 s) | **10.64** | **9.45** |
| 16 384 | 16 256 | 15 360 / 896 | **127.97** (127.025 s) | 896 at 109.6 → **1988.79 eff** (8.174 s) | **8.08** | **7.87** |

PC-off diagnostic on the same binary/prompts: 512 **80.78 pp / 9.78 tg**, 4096 **135.77 /
10.69**, 16384 **130.66 / 8.13** — cold prefill is unchanged by PC capture (within run noise);
the latest PC-on table is the binding one.  The 2026-12-17 pre-K32/PLE table (373/4114/14960;
41.1/67.6/68.7 pp, 11.49/10.27/8.70 tg) is archived in the history section.

`pp` roughly doubled at 4k/16k versus the old table because `PF_Q4_PREFILL_K32=1` moves the
K=320 HC `up` off the per-token decode GEMV onto the oneDNN grouped-int8 GEMM (hc_attn
2.27→0.40 s, hc_ffn 1.91→0.08 s in the super-chunk A/B) and PLE's disk-backed gather now uses
parallel dequant/sorted offsets/buffered io_uring.  The 512 cell is the dense QSA path and
reports lower decode than 4k because the bench's 128 decode steps include per-step sync/logit
fetch/host argmax and the 512 prompt has no prefix checkpoint; the 16k cell pays the sparse QSA
selector/attention over 16k keys (7.87-8.08 tok/s).  Warm `pp` is the suffix (`896` tokens at
4k/16k) plus the effective full-prompt rate including cached tokens.

**KV type.**  The model defaults to **f16** (`prefer_f16_kv`): this model's ungraphed
QSA/attention dequantizes i8 KV per key at every step, so i8 is slower on both axes here.
`--kv-type i8` still works for capacity; `PF_KV_TYPE`/`--kv-type` override the default.

**Numerics.**  Tail-skip 0 is the exact expert set.  The two QSA device paths are numerically
reordered: the sparse prefill attention can flip a near-tie on a full prompt (the dense
<=2,048-key path is byte-identical), and the indexer is a device dot (its selected pools and
32-token stream are identical on the measured cells).  `PF_QSA_PF_DEV=0` / `PF_QSA_IDX_DEV=0`
restore the host paths.  The device PLE epilogue is likewise a near-tie vs the host path
(`PF_Q4_PLE_DEV=0` restores host).

**The HC `up` M>1 K=320 path now uses the oneDNN int8 GEMM.**  The grouped-int8 store
supports K%32, so `PF_Q4_PREFILL_K32=1` (default) sends this file's K=320 HC `up` through
`gemv()` / `nat_gemm` instead of the decode `q4_up_gemv_launch` one-workgroup-per-token-column
kernel; `PF_Q4_PREFILL_K32=0` restores the old path.  Earlier the K=320 weight fell through a
raw per-segment GEMV and corrupted the whole forward while K=256 worked; the old K%256 gate was
removed once the K%32 store made the oneDNN path correct for K=320.  This is a near-tie
activation-quantisation change like the shipped K=256 35B path (4k confident answer/PC
cold/warm logits preserved).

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
  included, after the QSA verify-direct restore): warm **221.9 / 272.5 / 352.2 / 352.7 / 419.2 /
  406.0 ms** at n=1..6, against kill lines of 190 ms (n=3) and 230 ms (n=5) - the verify alone
  still costs >1.8× what the whole draft path may spend.

**Prefix cache (text-only, enabled by default).**  Latest PC-on cells (2026-12-26 bench,
build `5556a78`): depth 4096 cold 29.197 s → warm 6.603 s (cached 3,072/3,968; 896-token suffix
at 135.7 tok/s), depth 16384 cold 127.025 s → warm 8.174 s (cached 15,360/16,256; suffix 896 at
109.6 tok/s); 512 has no resumable checkpoint (`matched 352`, `reason=no-checkpoint-state`) and
recomputes.  PC capture is negligible on cold prefill (PC-on vs PC-off diagnostic:
80.89/80.78, 135.90/135.77, 127.97/130.66 tok/s).  The cache resumes only at qwen4exp's own
prefill chunk boundaries (`kMaxB*kMaxT` = 1 024 tokens), so a prompt shorter than that has no
resumable prefix.  The state blob is 112.2 MB per checkpoint (GDN/conv) plus the PLE history and
QSA pool, and the default VRAM pool holds 8.  The host QSA path keeps **no K/V mirror**; the
older 2048/4096 host-vs-device QSA and 128k measurements are kept in the history archive and
design 18.  PC-on remains the hard baseline requirement for every official cell.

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

## 5. Qwen4-35B-A3B (`qwen4exp`)

Conditions for all cells unless stated: 2x Intel Arc A770 16 GB, AOT Release
`acm-g10`, oneAPI 2026.3, oneDNN 2026.1, C++23 build, model
`Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` (sidecar auto-detected at
`mtp-Qwen4-35B-A3B-Q8_0.gguf`), layer map `0-19:gpu.0,20-39:gpu.1`,
`--max-slots 1 --engram-ram-mb 65536`, **prefix cache enabled (default)**,
greedy `--temp 0 --top-k 1 --raw`, one process per cell, measured 2026-12-28
(§5.3 MTP cells last measured 2026-12-26 on oneAPI 2026.2).
**pp** and **tg** are in **tok/s**; ms/step is a secondary diagnostic. Cold =
prefix-cache-enabled fresh request (capture cost included); warm = identical
request in the same process (prefix-cache hit where a checkpoint exists).
The model's maximum context is 1M (i4 KV); the sweep stops at 128k because a
1M prefill takes hours (the permitted slow-model reduction).

### 5.1 Context depth, one stream (PC on, latest bench)

Conditions: 2x Intel Arc A770 16 GB, AOT Release `acm-g10`, oneAPI 2026.3, oneDNN 2026.1, C++23,
working tree 2026-12-28 (HEAD `1e58554` + oneAPI 2026.3 / C++23 / selective `grf_size<256>`
QSA/softmax kernel properties), model `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`, layer map
`0-19:gpu.0,20-39:gpu.1`, `--max-slots 1 --engram-ram-mb 65536`, PC on, greedy; final combined
sweep measured 2026-12-28 with `sycl-infer bench --json --pp 512 --tg 128 --depths D --reps 2
--warmup 1 --prefix-cache on` (64k/128k `--reps 1`; 512 used `--ctx 1024 --kv-type f16`, others
bench-auto ctx/auto KV except explicit `--kv-type f16` <=64k and `--kv-type i8` at 128k; one
process per depth). Prompt = D-128 from the bench's fixed 27-text filler; cold uses a unique
nonce, warm primes the same prompt, and `--warmup 1` absorbs bank calibration. `pp`/`tg` are
tok/s; ms/token shown secondary. The three QSA/softmax kernels cited below are now spill-free
(IGC `grf_size<256>` + `sub_group_size<32>` compile-time kernel properties, see
[hardware/arc-a770.md](../hardware/arc-a770.md) §4.11); long-context prefill gained at 16k/128k
and decode at 4k with identical generated output. Per-change paired A/B (QSA DP4A/score-P32,
expert DPAS, GDN DPAS, HC decode, GRF-256) are in
[history/qwen4exp-performance.md](history/qwen4exp-performance.md).

| ctx | prompt tok | KV | down-i8 | cold pp tok/s (wall) | warm cached / suffix | warm pp eff / suffix | cold tg | warm tg |
|---:|---:|---:|:--:|---:|---|---:|---:|---:|
| 512 | 384 | f16 | 21 | **1777.9** (0.216 s) | 0 / 384 (no state) | 1787.7 / 1787.7 (0.215 s) | **56.35** | **56.27** |
| 4 096 | 3 968 | f16 | 20 | **3909.3** (1.015 s) | 3 072 / 896 | **10219.8** / 2307.7 (0.388 s) | **51.05** | **51.03** |
| 16 384 | 16 256 | f16 | 20 | **3755.0** (4.329 s) | 15 360 / 896 | **31714.4** / 1748.0 (0.513 s) | **50.59** | **50.58** |
| 65 536 | 65 408 | f16 | 16 | **3491.1** (18.736 s) | 64 512 / 896 | **115345.0** / 1580.1 (0.567 s) | **49.81** | **49.92** |
| 131 072 | 130 944 | i8 | 15 | **3090.9** (42.364 s) | 130 048 / 896 | **194720.8** / 1332.4 (0.672 s) | **48.62** | **48.61** |

`pp` is prompt tokens / prefill wall; `tg` is the best of the `--tg 128` decode steps including
per-step sync, logit fetch and host argmax; 64k/128k are single rep (`reps 1`).  The 128k i8
cell gains from `PF_QSA_I8_DP4A` (32-dim query int8 group + dp4a K dot; V stays f32-scaled),
`PF_QSA_SCORE_P=32` (tile SLM), DPAS raw-Q5/cb4 experts and GDN DPAS prefill; f16 tg also gains
from the separate HC decode kernels.  The new spill-free QSA direct/indexer and fused
softmax+pack kernels give +25% 128k cold prefill (2466.8 -> 3088.3 tok/s), +13.8% 16k cold
prefill (3298.9 -> 3755.0) and +1.2-2.0% 4k decode (50.06-50.15 -> 50.62-51.12) in paired
same-session A/B on the final binary; 512 and 4k prefill are unchanged within noise.  The old
381-token cells are archived; the 512 prompt is below the 1024-token checkpoint grid, so warm
has `cached=0` and full recompute.  PC-on cold and warm cells are separated; the warm effective
column is full prompt / warm prefill wall (cached tokens counted), suffix is uncached tokens /
prefill wall.  128k uses i8 KV (f16 pool too large), 64k/128k shed more down-i8 layers with
the full KV pools.  The superseded 2026-12-27 table is in
[history/qwen4exp-performance.md](history/qwen4exp-performance.md).

### 5.2 Concurrency at 0 initial context (PC on, latest bench)

`sycl-infer bench --json --pp 512 --tg 64 --depths 512 --batch N --reps 1 --warmup 0
--prefix-cache on --ctx 1024 --blocks 640 --max-slots 32 --kv-type f16`; independent cold
512-token prompts with distinct first token, `cached=0`, one process per N, shared box.
`bench` prefills rows serially then runs one `decode_batch` loop (`decode_aggregate =
N*64 / decode wall`; `prefill_aggregate = N*512 / sum row prefill`), so these are direct-engine
cells, not server queue-overlap cells; the fixed 32-slot pool keeps down-i8 at 9 layers.
Old server table (128 gen tokens, per-N slot pools, 92/140/190/204 agg) is archived in history.
Measured 2026-12-28, AOT Release `acm-g10`, oneAPI 2026.3, oneDNN 2026.1, C++23 working tree
(paired base/final binaries in one session; the superseded §5.2 table is in
[history/qwen4exp-performance.md](history/qwen4exp-performance.md)).

| N | prefill agg tok/s | prefill / stream | decode agg tok/s | decode / stream | derived total wall s |
|---:|---:|---:|---:|---:|---:|
| 1 | 2169.28 | 2169.28 | 56.01 | 56.01 | 1.379 |
| 2 | 2168.85 | 1084.43 | 55.29 | 27.64 | 2.787 |
| 4 | 2171.36 | 542.84 | **90.59** | 22.65 | 3.769 |
| 8 | 2175.64 | 271.96 | **129.96** | 16.24 | 5.822 |
| 16 | 2179.87 | 136.24 | **169.91** | 10.62 | 9.785 |
| 32 | 2179.84 | 68.12 | **207.53** | 6.49 | 17.385 |

N=1/2 stay on the one-row recorded graph (`min_decode_batch=3`, so N=2 decode aggregate ~55 is
serial); N>=3 batch rows in one direct forward: aggregate decode 90.6/130.0/169.9/207.5 tok/s at
N=4/8/16/32 vs ~56 serialized.  Serial prefill aggregate stays ~2170 tok/s across N; steady
state N=32 is higher than the aggregate (ramp-up rows decode 1-row while others prefill).
Batched-decode A/B (paired base -> final on 2026-12-27) was N=20 182.7 -> 186.7 (+2.2%), N=24
190.9 -> 201.1 (+5.3%), N=28 172.4 -> 202.2 (+17.3%), N=32 179.7 -> 214.1 (+19.1% cold;
179.9 -> 213.8 warm); two changes: `nat_gemm_big` uses KT=16 for M>=28 (bit-identical: M=32
unit test max|diff|=0; M=28 172.4 -> 191.2 alone) and batched decode `n_tok>=20` routes routed
experts through the prefill-shaped grouped path (each expert's weight read once per tile;
`PF_Q4_DEC_MROW_MIN=20` default, 0/33 restores per-pair decode kernels).  Validation on the
2026-12-28 final build: `test_q4_pp`, `test_sched` (incl. decode batch of 20 rows) and
`test_decode_vs_prefill` (8/8 length cases) pass on 35B; `test_kernel_units_attn2` and
`test_kernel_units_moe_qsa` pass (model-free); `test_q4_concurrent` passes its 8- and 17-row phases
(max-slots 32, 16 down-i8 layers; worst margins 0.5865/0.6274).  Its 32-row phase measures
margin 2.348 at that resident/down-i8 configuration (threshold <2) identically on the clean
HEAD `1e58554` 2026.2 baseline; the earlier 12-down-i8-layer run measured 1.416, so the
pre-existing serial-vs-batch near-tie margin depends on the resident/down-i8 configuration and
is not a regression from the 2026.3/C++23/GRF-256 changes.  Rejected: forcing oneDNN int8 dense at M=28/32 (`PF_Q4_NAT_MAX_M=24`) reached 202.9
tok/s at N=32 but flipped a confident row (margin 2.047 >= 2) in `test_q4_concurrent`; routing
16-row HC through the verify M-row kernels (M=16 exists) was slower to pass for the same
confident flip (2.047) and was reverted.

### 5.3 Decode drafter off/on (MTP, PC on)

MTP `--mtp 4`; sidecar auto-detected (`mtp-Qwen4-35B-A3B-Q8_0.gguf`, preferred) vs bundled
`blk.40.nextn.*`; prompts `prompt_512.txt`=305 tok, `prompt_1000.txt`=641 tok,
`prompt_real3k.txt`=4,290 tok and a 61,051-token docs prompt, `--raw --temp 0 --top-k 1
--max-tokens 64`, f16 KV, `--max-slots 1`, `PF_Q4_MTP_TIME=1`, one process per cell
(2026-12-26, build `5556a78`).  Values are end-to-end decode tok/s (prefill excluded) with mean
accepted draft tokens per cycle; cycle-only = 64 / (cycles × cyc ms).  MTP direct CLI bypasses
scheduler PC admission/capture; PC on/off share the same engine path.

| prompt (tok) | plain tg | sidecar MTP tg (acc) | bundled MTP tg (acc) | notes |
|---|---:|---:|---:|---|
| 512 / 305 | 56.09 | **126.73** (4.00) | 86.89 (2.72) | prefill plain 998 ms, sidecar 633 ms; cycles 13; sidecar cycle-only 131.4 |
| 1000 / 641 | 54.21 | **100.55** (3.06) | 76.44 (2.20) | prefill 711 ms / 608 ms; cycles 16; sidecar cycle-only 105.8 |
| 4 096 / 4,290 | 49.31 | **61.58** (2.15) | 40.54 (1.10) | prefill 2385 ms / 1757 ms; cycles 20; sidecar cycle-only 75.7 |
| 65 536 / 61,051 | 49.12 | **16.65** (1.86) | 15.25 (1.25) | prefill plain 20.84 s, sidecar 21.56 s; stage 2.75 s; cycle-only 58.8 / 44.0 |

Sidecar beats bundled at every cell; MTP is a clear win on short/mid prompts (up to 2.26× at
305 tok) and still 1.25× at 4,290 tok, but at 61k the 2.75 s MTP prompt-stage dominates and
end-to-end decode is slower than plain (cycle-only 58.8 vs 49.1).  Verify M=5 is ~30-40 ms
(draft ~6-8 ms); sidecar drops one more down-i8 layer than bundled at ≤16k.  Old prompt
381/3508/992/63144 table is archived in history.

### 5.4 Prefix-cache behavior (128k)

Same bench 128k cell (ctx 131072, i8 KV, PC on, down-i8 15, prompt 130,944 tokens):

| arm | request | prefill+decode s | prefill ms | pp tok/s | cached tokens | tg tok/s |
|---:|---|---:|---:|---:|---:|---:|
| PC on | cold | 44.996 | 42 364.0 | **3090.9** | 0 (8 captured states) | 48.62 |
| PC on | warm hit | 3.305 | **672.0** | **194 721** (eff; suffix 1332.4) | **130 048 / 130 944** (99.32%) | 48.61 |

The warm hit replaces a 42.4 s full recompute with a 672 ms suffix prefill (896 uncached
tokens); PC-on cold vs warm logits/stream parity is covered by `test_q4_pp`/prefix-cache tests
(old byte-identical 128k server cell and PC-off diagnostic archived in history).  Checkpoint
mechanism is unchanged: resume only at the 1024-token chunk grid, state blob 112.2 MB per
checkpoint (GDN/conv) plus PLE history/QSA pool, default pool 8.

### 5.5 Two-stage PP pipeline notes

The two-stage PP pipeline remains auto-on for eligible full-resident configs (20/20 split,
1024-token chunks, in-flight 2, 2×32 MiB pinned boundary buffers; gates/fallbacks in
AGENTS.md and design 18 §4.2.1).  Latest overall PC-on prefill/decode cells are in §5.1;
PP chunk breakdowns from the pre-refresh build are archived in
[history/qwen4exp-performance.md](history/qwen4exp-performance.md).

### 5.6 Model-free dense native-block kernel microbench (2026-12-30)

A770 (one card), AOT-free model-free `bench_dense_native` with fixed seed weights
(K=2048, N=16384); output is the GEMM kernel only (`gemm_T-MAC/s`), one process per
type/cell, GPU idle (qwen4 server stopped), prefix cache not applicable (no model).
This is the per-type dense native-width block-kernel microbench, not an
end-to-end server cell. Old = `HEAD 26084a6`; new = dual-module
`dense_ocl.cl` (wide/tail 256-GRF + compact 128-GRF Q5 shared-B).
Command per cell: `./build/bench_dense_native --types <t> --Ms 512` (and
`--Ms 1,7,32,128,512,1024` for the M sweep).

**M = 512 (ms / T-MAC/s, engine GEMM kernel):**

| type | store / path | old ms | new ms | old T-MAC/s | new T-MAC/s | change |
|---|---|---:|---:|---:|---:|---:|
| Q5_0 (6) | native k5 OCL, 128-GRF shared-B | 1.913 | 1.284 | 8.98 | 13.38 | +49% |
| Q5_K (13) | native k5 OCL, 128-GRF shared-B | 1.907 | 1.271 | 9.01 | 13.51 | +50% |
| Q6_K (14) | native Q6 OCL, 256-GRF MT8×NT2 | 2.518 | 2.228 | 6.82 | 7.71 | +13% |
| Q3_K (11) | native Q3 OCL, 256-GRF MT8×NT2 | 2.626 | 2.207 | 6.54 | 7.78 | +19% |
| IQ4_NL (20) | native cb4 OCL, 256-GRF MT8×NT2 | 1.834 | 1.417 | 9.37 | 12.12 | +29% |
| IQ4_XS (23) | native cb4 OCL, 256-GRF MT8×NT2 | 1.862 | 1.454 | 9.23 | 11.82 | +28% |
| IQ3_S (21) | native IQ3_S OCL, 256-GRF MT8×NT2 | 1.912 | 1.805 | 8.98 | 9.52 | +6% |
| Q2_0 (42) | native Q2 OCL, 256-GRF MT8×NT2 | 1.558 | 1.468 | 11.03 | 11.70 | +6% |
| Q8_0 (8) | native oneDNN grouped Q8 (lossless) | 0.533 | 0.518 | 32.23 | 33.19 | unchanged |
| BF16 (30) | native oneDNN BF16 XMX | 0.584 | 0.573 | 29.41 | 30.01 | unchanged |
| Q4_0/Q4_1/Q4_K (2/3/12) | native oneDNN grouped u4 | 0.909–0.931 | 0.919–0.928 | 18.45–18.90 | 18.51–18.70 | unchanged |

**M sweep (T-MAC/s; same per-type isolated process, K=2048/N=16384):**

| type | old M128 | new M128 | old M1024 | new M1024 |
|---|---:|---:|---:|---:|
| Q5_0 (6) | 7.47 | 10.86 | 9.31 | 13.89 |
| Q5_K (13) | 7.49 | 10.81 | 9.33 | 14.01 |
| Q6_K (14) | 5.06 | 5.35 | 7.22 | 8.25 |
| Q3_K (11) | 5.73 | 6.41 | 6.95 | 8.34 |
| IQ4_NL (20) | 8.34 | 10.18 | 9.84 | 13.00 |
| IQ4_XS (23) | 8.24 | 10.00 | 9.70 | 12.67 |
| IQ3_S (21) | 7.17 | 8.23 | 9.23 | 10.12 |
| Q2_0 (42) | 9.42 | 10.16 | 11.76 | 12.81 |

Partial-M small shapes keep baseline speed through the separately compiled
`DENSE_TAIL_GUARD` wide-tail module (e.g. M=32 Q6_K 3.24→3.31, cb4 4.47→4.44,
Q2_0 5.75→5.84; M=7 Q5_0 1.42→1.43, Q6_K 1.06→1.10, Q3_K 1.13→1.30).
M=1 still uses the native GEMV paths (no regression; Q2_0 0.28→0.28 T-MAC/s).

**Spill gate (IGC `IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=... ocloc compile`
at the actual build options):** wide 256-GRF and wide-tail 256-GRF: all 17
`dense_ocl.cl` kernels have no `//.spill size` and no `spilled -> Scratch` (0 B).
Compact 128-GRF `dense_k5_gemm_sb`: `//.spill size 64`, 2×32B spilled vectors
(4 scratch send/fill ops in the group loop). At 256-GRF that kernel is also 0 B
spill but falls from 13.4 to ~9.0 T-MAC/s at M=512 (4 vs 8 warps/EU), so the
64B/128-GRF form is the measured default; other kernels stay 256-GRF because
their MT8×NT2 (128 accumulator registers) spills 2.3–4.3 KB at 128-GRF.

**Hardware limits still standing:** A770 pure DPAS loop ~47 T-MAC/s; adding
per-group A global loads ~15 T-MAC/s; removing A loads from shared-B Q5 ~31.8
T-MAC/s; removing scale/offset epilogue or decode only ~12%/~5%. Custom native
block types are limited by A-tile re-read/issue latency (NT≤2 at 128-GRF
register budget), and Q6/Q3 pay two DPAS per K=32 group for per-16 scales
(~2× lower ceiling). oneDNN native grouped paths remain the limit for Q8
28–33, BF16 26–30, u4 17–19 T-MAC/s. A 2-D SLM A+B tile was slower (6.5–8.3
T-MAC/s) from reduced residency and is not enabled.

### 5.7 512k / 1M context / 4 slots combined check (2026-12-30)

This is the current 2×A770 deployment cell with all native-width dense stores,
i4 dense-prefix/short full-attention DPAS, i4 sparse direct DPAS K+f16-PV, native
two-stage PP, dynamic QSA per-layer/staged selector, and the **native raw
Q4_K/IQ4_XS gate/up kernels** (A770 default: raw 144/136-byte GGUF superblocks
read in place, no fused-u4 expansion copy). Conditions: `Qwen4-35B-A3B`
UD-Q4_K_M + Q8_0 MTP sidecar, AOT Release (oneAPI 2026.3, oneDNN 2026.1),
`--layer-map 0-19:gpu.0,20-39:gpu.1`, 512k cell `--ctx 524288 --kv-cap-mb 3072
--max-slots 4`, `kv_type=i4:i4` (5 KB/token), `PF_PREFIX_CACHE=1`,
`PF_HEAD_U4=0`, `PF_MOE_DOWN_I8=0`, greedy, one process, GPU idle before the
cell.  QSA layout is per-layer at 512k (dynamic +1745/+1146 MB margin);
full-residency bank is 40/40 × 256 experts; raw gate/up device bytes are
5635 MiB (dev0) / 3459 MiB (dev1) = 9094 MiB versus 6400/3840 = 10240 MiB for
the fused-u4 bank (−1146 MiB); PP auto-on (`[q4pp] split=20+20 chunks=4`); MTP
draft remains disabled (full bank + raw does not fit beside the 1.9 GiB draft),
so decode is plain.  The freed memory is reinvested by the down-i8 governor: 7
Q5_K/Q6_K down layers (1904 MiB) at 512k vs 3 layers (816 MiB) under u4.

Command:
`./build-aot/sycl-infer --model <gguf> --device gpu --layer-map ... --ctx 524288
--max-slots 4 --kv-cap-mb 3072 --pc-vram-mb 128 --pc-ram-mb 16384
--pc-disk-mb 65536 --engram-ram-mb 65536 --mtp 4 bench --pp 4096 --tg 32
--depths 4096 --reps 1 --warmup 1 --prefix-cache on --json`

| cell | result |
|---|---:|
| cold prefill 4096 | **3775.1 tok/s** (1.085 s; u4-bank A/B 3703.8) |
| warm PC hit 3072 + suffix 1024 | bench total **6997.1 tok/s** (suffix effective ~1749 tok/s; u4-bank A/B 6650.7 total) |
| decode at depth 4096 | **47.53 tok/s** (warm 47.84; u4-bank A/B 47.90) |
| GPU used / free_bytes / driver_free | 15.466/15.311 GB / 1.613/1.768 GB / 0.546/0.661 GB |

The `[prefill]` cumulative log lines for the cold cell progress from sparse
entries to 3775 tok/s; the 2k cell (`--pp 2048 --depths 2048 --reps 2`) gives
cold prefill 2607.4 / warm total 5168.8 tok/s versus u4-bank 2673.7 / 4997.6
(within ±3%, no measurable regression).

**1M/4-slot recovery with the native raw bank (2026-12-30).** Same command with
`--ctx 1048576 --kv-cap-mb 5184`, `PF_Q4_U4BANK` unset (raw default): the raw
gate/up bank removes the ~1.1 GiB u4 store and the trimmed KV pool brings back
40/40 × 256 experts and PP auto-on (`[q4pp] split=20+20 chunks=4`) with
`[ctx] device free memory 724 MB`; QSA selector is staged at 1M.  Measured
cold 4096 prefill **2578.1 tok/s** (warm PC hit 3072+1024 total **4580.4**),
decode at depth 4096 **48.0 tok/s**; startup log confirms `[q4] full-residency
bank: 40/40 layer(s) hold all 256 experts`.  This is the documented 1M
configuration (before this change the u4 bank was capacity-rejected and the raw
bank held 251/256 with PP serial).

### 5.8 Native raw Q4_K/IQ4_XS gate/up expert kernels (model-free A/B, 2026-12-30)

Isolated routed-expert shapes: real Qwen4-35B geometry K=2048, N=512,
E=256 experts top-8; `test_moe_raw_native --bench` on one A770 (AOT Release
`acm-g10`), synthetic skewed routing (`e%37==0` 8x, `e%7==0` 3x), one process.
`old` = pre-existing raw fallback (Q4_K/IQ4_XS grouped/tiled DP4A prefill;
grouped DP4A + separate actq decode); `u4` = fused u4/cb4 bank kernel
(OCL DPAS prefill, fused u4/cb4 GEMV decode); `native` = raw GGUF-layout
`moe_dpas_raw4_ocl.cl` OCL DPAS gate/up+SiLU prefill (Q4_K MT2/NT4 256-GRF,
IQ4_XS MT4/NT2 128-GRF) and `moe_raw_gemv.cpp` fused raw GEMV+silu+quant
decode.  T-MAC/s uses the logical 2N gate/up MAC count.

| prefill tokens (np) | Q4_K old | Q4_K u4 | Q4_K native | IQ4_XS old | IQ4_XS u4 | IQ4_XS native |
|---:|---:|---:|---:|---:|---:|---:|
| 100 (800) | 0.79 | 1.08 | **1.47** | 0.73 | 0.85 | **0.94** |
| 200 (1600) | 1.11 | 2.16 | **2.84** | 1.04 | 1.63 | **1.78** |
| 400 (3200) | 1.32 | 4.05 | **5.15** | 1.23 | 3.13 | **3.30** |
| 800 (6400) | 1.46 | 6.32 | **7.97** | 1.36 | 4.91 | **5.07** |
| 1024 (8192) | 1.41 | 7.38 | **8.22** | 1.26 | 5.75 | **5.87** |

Wall ms/layer at np=8192: Q4_K old 12.227 / u4 2.326 / native **2.090**;
IQ4_XS old 13.609 / u4 2.987 / native **2.928**.  Q4_K native at np=8192 is
~303 GB/s of weight read (near the A770 ~310 GB/s read ceiling); IQ4_XS is
codebook/LUT-bound at ~6 T-MAC/s.

| decode pairs (tokens×top-8) | Q4_K old ms | Q4_K u4 ms | Q4_K native ms | IQ4_XS old | IQ4_XS u4 | IQ4_XS native |
|---:|---:|---:|---:|---:|---:|---:|
| 8 (1) | 0.0579 | 0.0355 | **0.0324** | 0.0626 | 0.0525 | **0.0495** |
| 16 (2) | 0.0917 | 0.0612 | **0.0565** | 0.0994 | 0.0949 | **0.0895** |
| 24 (3) | 0.1534 | 0.0869 | **0.0812** | 0.1322 | 0.1369 | **0.1282** |
| 32 (4) | 0.1674 | 0.1119 | **0.1056** | 0.1757 | 0.1765 | **0.1660** |
| 64 (8) | 0.2965 | 0.2120 | **0.1995** | 0.3124 | 0.3343 | **0.3171** |

Q4_K native M=1 top-8 is ~295 GB/s weight read; correctness in
`test_moe_raw_native` matches the dequant reference to max rel 1.8e-7 (decode)
/ 1.7e-7 (prefill) with `max_qdiff=0` across all six prefill variants, permuted
CSR pairs and inactive slots.  Memory: raw gate/up is 9094 MiB total
(5635/3459 dev0/dev1) versus 10240 MiB (6400/3840) for fused u4 at 20/20,
with no offset/scale expansion copy.  Backing files and test: `moe_dpas_raw4_ocl.cl`,
`moe_raw_gemv.cpp`, `test_moe_raw_native.cpp`.

### 5.9 Down fusion and MTP draft ring (2026-12-30)

Down prefill fusion (`moe_dpas.cpp`; default hybrid `PF_Q4_DN_NATIVE` unset/1 =
Q6_K native fused N8 DPAS + Q5_K raw OCL, `=2` both native, `=0` both OCL):
`moe_dpas_down_q{5,6}_f32_layer_launch` quantizes f32 hidden into pair-major
int8 AP + transposed scales/xsum in one launch, removing `moe_actq_launch`.
Isolated E=256 K=512 N=2048 np=8192 ms/layer: Q6_K **2.044** fused vs 2.502
OCL raw and 1.176 lossy store; Q5_K 1.592 OCL raw vs 1.748 native (kept OCL).
Full-model 512k/4 slots default (store auto-off, hybrid): cold prefill
**3744.1 tok/s**, warm PC 6868.2 total, decode@4096 **47.92 tok/s**, 0 store
layers/0 MiB (store forced `PF_Q4_DN_I8=1`: 3748.9 / 6720.5 / 48.19, 4 layers
1088 MiB; cold within 0.13%, warm +2.2% without store). 1M (`--ctx 1048576
--kv-cap-mb 5184`, raw gate/up default): cold **2585.3 tok/s**, warm 4553.6,
decode 47.95, 40/40 bank, PP on, free 996 MB. Store default remains on below
256k ctx (8k cold +1.5% vs off). Coverage 315/315.

MTP (`mtp.cpp/.h`; confirms `mtp` remains opt-in and plain when i4 draft
prewarm/full-bank cannot fit, e.g. 1M full bank): draft QSA sparse above
`max(4096,idx_top_k)`, ring prewarm clamp (`PF_Q4_MTP_PREWARM_CAP`/`PF_Q4_MTP_CAP`/32k),
`PF_Q4_MTP_DRAFT_KV=f16|i8|i4` auto i8 <=256k / i4 >256k, adaptive auto gate/
k/fallback. Controlled acceptance ctx512 f16 84.8% / i8 85.1% / i4 69.7%;
512k/1-slot full-bank ring grow f16 919.9 MiB fails vs i8 502.8 / i4 280.3 MiB
succeeds (total draft 1648.5/1426.0 MiB); 512k/4-slot `--kv-cap-mb 3072` auto
i4 fits 524288 positions (ring 322.5 MiB, total draft 1468.2 MiB, dev1 free 277
MiB before grow). Cycle-only draft cost drops from ~140 to 7.8 ms/cycle at176k
with draft QSA, verify ~39-41 ms/cycle; prompt staging (~68 us/token, GPU-bound)
still dominates short-generation end-to-end, auto gate falls back plain. As
measured with 64 docs-prompt tokens fixed k4: 4k plain 49.2 vs MTP cycle-only
81.6 / e2e incl stage 61.7 tok/s; 64k 48.3 vs 48.1 cycle-only / 11.3 e2e;
128k 45.0 vs 74.4 / 7.1; 512k 42.8 vs i4 76.7 / 2.0 (stage 31.8 s vs cycles
0.83 s).  `[tg]` logs cumulative decode `N tokens, T s, rate tok/s` no total.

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

**Current model: `DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL`** (334.8 GB total: 185.7 GiB trunk +
126.1 GiB Engram; 40 layers, 64x512 MLA, group-shared compressed KV, 384 experts top-6,
IQ2/IQ3 + 7 MXFP4 down planes).  The rewritten 1214 path is current; the pre-rewrite 1017 host
and GPU measurements are archived in
[docs/history/deepseek41-performance.md](history/deepseek41-performance.md).

Conditions: **AOT Release (`build-aot`, acm-g10)**, i9-10940X + 2x Arc A770 16 GB (shared host),
`--device gpu --layer-map 0-19:gpu.0,20-39:gpu.1 --moe-vram-mb 16000 --ctx 512 --max-slots 1`,
greedy (`--raw --temp 0 --top-k 1 --top-p 1`), **prefix cache enabled (default; 512 MB RAM
tier)**, one process per cell, model pages warm, 2026-12-25 (shared host under other builds;
load average ~376 during the run).  Prompt p20 = 900-byte repeated
`The quick brown fox...` = **201 raw tokens** (257 with chat template).  Dense stores: 602
Q8_0/Q6_K oneDNN int8 tensors, 6885 MB; expert bank R=31/384 per owned layer (15230.7 MiB);
272 MB free device memory at the default 256-row short-context chunk.

| cell | measured | rate |
|---|---:|---:|
| cold miss (prefix capture): p20 201-token prefill + 1 decode | **10.529 s** | prefill **19.2 tok/s** |
| prefix-cache prompt hit + 1 decode | **0.453 s** | -- |
| cold miss + 9 decode | **11.008 s** | -- |
| prefix-cache prompt hit + 9 decode | **3.533 s** | **2.6 tok/s** incl. resume |
| opt-in `PF_DS41_HYBRID=1`, cold + 1 decode | **10.379 s** | prefill 19.4 tok/s |
| cold prefill phase split | **10.495 s** = encoder M=201 6.688 + decoder M=128 3.807 | -- |

Cold p20 phases: encoder layers 0..20 M=201 (prep 0.475 s, attention 1.583, mHC 0.265,
FFN 0.044, MoE 4.314); decoder layers 21..39 over the trailing 128-token window (prep 0.122,
attention 0.801, mHC 0.140, FFN 0.022, MoE 2.720).  The phase split logs 10.495 s prefill vs
10.529 s total including 1 decoded token.  Cross-chunk routing merge is default on
(`PF_DS41_CHUNK_MERGE=0` disables for A/B) and was measured at `--ctx 16384` (the batch-128 long-context
regime, same 16000 MB bank, prefix cache on): p20 12.819 -> 10.555 s (1.21x) and
`prompt_1000.txt` 621 tokens 38.135 -> 24.888 s (1.53x, uploads 27525 -> 11799, miss bytes
104589 -> 46358 MiB); natural-prompt output matched (` Paris`) and prefix-cache exact repeat hit
in 0.019 s.  Full conditions, budget-64/hybrid cells and PC-off diagnostic are in design 23 §6.  Correctness on the same path: raw greedy
continuation starts `The quick brown fox jumps over the lazy...`; prior chat `2+2` emitted
`4`; `test_cpu_ds41_units` (grouped CPU experts + clamp) and `test_ds41_ops` (51/51) pass;
arch-boundary and 288/288 kernel coverage checks pass.

**Cell coverage (not invented).**  This is a 334.8 GB model with a 15.2 GiB resident expert
bank; only the short p20 context has been measured in this window:
- Context depth: 512/p20 only; 4k/16k/64k/128k rows are **not measured** (compressed-cache
  and indexer growth plus cold expert H2D need a separate long-context campaign; no cells
  are guessed).
- Concurrency: N=1 only.  The `deepseek41` profile is a single-sequence/streaming opt-out
  (`max_slots 1`, no continuous-batching row path), so N=2..32 are **unsupported/not measured**.
- Decode drafter: off by default; opt-in DSpark sidecar is wired and measured below.  The
  packed target's 32-expert host bank and 15.2 GiB card budgets keep drafting a quality win
  on favorable prompts but not a default throughput win (see DSpark table).
- Expert placement: non-split bank default (`PF_DS41_SPLIT=0`; split measured slower on
  decode); `PF_DS41_SPLIT=1`, `PF_DS41_DENSE_STORE=0`, `PF_DS41_BATCH_PF=128|256` remain A/B
  switches documented in [design/23-deepseek41.md](design/23-deepseek41.md).

**Current rewrite behavior behind those cells.**  The encoder/decoder split runs layers 0..20
over all prompt tokens (M=201 in one chunk at the default short-context 256-row chunk) and
layers 21..39 only over the trailing 128-token window, with a GPU prompt-prefix snapshot for
the 0.45 s warm resume.  All Q8_0/Q6_K dense tensors use oneDNN int8 stores; routed experts use
the raw IQ2/IQ3/MXFP4 kernels with a per-layer resident bank (R=31/384 at 16000 MB).  The
remaining prefill wall is the cold-expert PCIe H2D stream (~4.3 s encoder + ~2.7 s decoder
MoE); `PF_DS41_HYBRID=1` balances the smallest-token-group cold experts onto the host CPU
while the GPU uploads the rest and measures neutral/slightly faster on the shared host
(10.379 vs 10.529 s cold; merged auto 10.423 s), so it stays opt-in.  The shared CPU grouped
path defaults to **AVX-512 VNNI prefill for every expert group with P>=3 tokens**
(`PF_DS41_VNNI_PREFILL=0` restores the fp32 tile): synthetic 14-core M=201 cells measured
1.14x/1.19x/1.41x/1.48x for 32/64/128/384 cold experts (112.8/128.1, 132.9/158.7,
161.8/227.9, 260.2/385.1 ms VNNI-on/off); P=1/P=2 groups use the row-split small-group path
and VNNI decode kernel, with synthetic single-expert P=1 9.5 -> 2.4 ms and six active experts
still capped near 7.4 GB/s by fused IQ codebook decode.  Prefix cache is on for every cell
above; the earlier PC-off A/B (batch 128 -> 256: 11.5 -> 10.9 s warm) is diagnostic-only and
lives in design/23-deepseek41.md.

**Opt-in DSpark sidecar (`--spec-type dspark` / `PF_DS41_DSPARK=1`).**  The 7.4 GiB
`dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` sidecar uses the target's embedding/head, a 3-stage
draft forward with host MXFP4 expert planes, batched target verify and prefix-cache snapshot of
the private draft rings.  Measured on the same 2x A770 box (`--ctx 512 --max-slots 1
--moe-vram-mb 16000`, PC on cold capture, shared host, smoke-grade; same-window pairs are the
signal):

| prompt (tokens) | path | decode | acceptance | notes |
|---|---:|---:|---:|---|
| fox (8) | plain | 5.33 tok/s (32 tok), prefill 2.18 s | -- | bank hit 76.9%, miss 27.2 GiB |
| fox (8) | spec nmax=4 | 4.83 tok/s (32 tok), prefill 2.20 s | 3.43/4 = 85.7% | verify 5.89 s / 35 rows, draft 0.72 s |
| fox (8) | spec nmax=5 | 3.85 tok/s (32 tok), prefill 2.19 s | 4.14/5 = 82.9% | verify 7.42 s / 42 rows, draft 0.87 s |
| prose (15) | plain | 3.77 tok/s (32 tok), prefill 4.04 s | -- | bank hit 65.2%, miss 48.4 GiB |
| prose (15) | spec nmax=4 | 0.78 tok/s (32 tok), prefill 17.31 s | 0.78/4 = 19.4% | verify 38.92 s / 90 rows |

`test_ds41_spec` passes (fox 24 tokens, greedy diff=0, prefix-cache warm hit diff=0); on
low-acceptance prose, verify computes ~2.8 target rows per emitted token and is slower than
plain regardless of warm pages.  DSpark is correct and opt-in, not a default throughput win on
this bank-limited 16 GiB box.  Earlier PC-off/CPU/VNNI/Engram-cache measurements and rejected
variants are in [design/23-deepseek41.md](design/23-deepseek41.md) §6 / current rewrite status.

#### Shared vision tower cells (A770; not the 1214 text path)

| cell | result |
|---|---|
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


#### A770 kernel microbench (ds41 geometry)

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

The current public harness is `sycl-infer bench` (documented in
[design 29](design/29-bench-score.md)); the older `dev/` harnesses are gitignored and are only
referenced where an older table names them.  Current qwen4exp tables are PC-on cold/warm cells
from `bench`; per-cell conditions are in the section headings.  Commands below produced the
refreshed 2026-12-28 cells (`acm-g10`, oneAPI 2026.3, oneDNN 2026.1; C++23 build; build rev in JSON):

```bash
source /opt/intel/oneapi/setvars.sh
export LD_LIBRARY_PATH=/opt/intel/oneapi/umf/1.3/lib:/opt/intel/oneapi/compiler/2026.3/lib:/opt/intel/oneapi/redist/lib:/opt/intel/oneapi/dnnl/2026.1/lib:$LD_LIBRARY_PATH

M35=/path/to/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
M27=/path/to/Qwen3.8-27B-UD-Q4_K_M.gguf
LM35=0-19:gpu.0,20-39:gpu.1
LM27=0-31:gpu.0,32-63:gpu.1

# depth cells, prefix cache on (cold and warm are separate cells; one process per depth)
./build-aot/sycl-infer --model "$M35" --layer-map "$LM35" --kv-type i8 \
  bench --json --pp 512 --tg 128 --depths 512,4096,16384,65536,131072 --reps 2

# Qwen3.8-Flash-Next / Qwen4-35B-A3B instead use --layer-map 0-19:gpu.0,20-39:gpu.1 or
# 0-19:gpu.0,20-47:gpu.1, --moe-vram-mb 14000/16000, --kv-type f16 (i8 at 128k for 35B);
# bench --pp 1 --tg 128 --depths D --reps 2 --warmup 1 --prefix-cache on

# concurrency (one process per N; direct engine, serial per-row prefill)
./build-aot/sycl-infer --model /path/to/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --layer-map 0-19:gpu.0,20-39:gpu.1 --max-slots 32 --ctx 1024 --blocks 640 \
  bench --json --pp 512 --tg 64 --depths 512 --batch N --prefix-cache on   # one process per N

# Qwen4-35B MTP off/on (sidecar auto next to trunk; bundled via sidecar-free dir)
PF_Q4_MTP_TIME=1 ./build-aot/sycl-infer --model <trunk.gguf> --layer-map 0-19:gpu.0,20-39:gpu.1 \
  --max-slots 1 --kv-type f16 gen --mtp 4 --raw --temp 0 --top-k 1 --max-tokens 64 \
  --prompt "$(cat prompt_real3k.txt)"

# llama-perplexity protocol / reference comparison (design 29)
./build-aot/sycl-infer --model "$M35" --ctx 2048 perplexity --protocol llama-perplexity \
  --corpus wiki.test.raw --chunks 8 --json

# legacy dev harness forms (older model tables):
# ./dev/bench_pf "$M35" 512 5 "$LM35"
# ./dev/bench_conc "$M35" "$LM35" 1 $((16384-128)) 128 2
# ./dev/bench_mtp "$M35" "$LM35" 128 4 3
```

**One process per cell**, and never two GPU jobs at once: a prefix-cache hit inside one process
moves the numbers, and two stacked GPU jobs make a card drop out with
`UR_RESULT_ERROR_DEVICE_LOST`, which looks exactly like a regression. Only compare cells
measured in the same run — the box drifts ~13 % over hours.

The build these numbers come from is an AOT Release build (`-DSYCL_INFER_AOT=ON`, the device
image baked for `acm-g10`); see [`../AGENTS.md`](../AGENTS.md#build-and-run) for the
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
