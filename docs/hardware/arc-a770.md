# Intel Arc A770 (DG2 / Xe-HPG) — hardware guide and measured tuning lessons

This is the working engineering guide for the Intel Arc A770 16 GB in **sycl-infer**.
It separates two kinds of claims:

* **Article fact** — published in Chips and Cheese, "Microbenchmarking Intel's Arc A770"
  (2022-10-20), <https://chipsandcheese.com/p/microbenchmarking-intels-arc-a770>.
* **Project measurement** — measured in this repository on the 2× Arc A770 16 GB
  benchmark box (AOT Release, `-DSYCL_INFER_AOT_DEVICE=acm-g10`, oneDNN 2026.1 unless
  stated; one process per cell, `PF_PREFIX_CACHE=0`, layer split and `PF_*` env as
  cited).  Full tables and per-round conditions are in
  [PERFORMANCE.md](../PERFORMANCE.md); the qwen4exp history is archived in
  [qwen4exp-performance.md](../history/qwen4exp-performance.md) and
  [qwen4exp-design.md](../history/qwen4exp-design.md).

The card's defaults are the implementation in
[`src/device/profiles/arc_a770.cpp`](../../src/device/profiles/arc_a770.cpp), not a
list of literals spread through kernels.  Read
[design/03-kernels.md](../design/03-kernels.md) for how kernels are structured and
[design/18-qwen4exp.md](../design/18-qwen4exp.md) for the current qwen4exp forward.

---

## 1. Hardware profile (A770 16 GB, DG2-512)

### 1.1 Compute organization

| property | value | source |
|---|---|---|
| Xe Cores | 32 | Article fact |
| Vector Engines / EUs | 512 (`hw.compute_units = 512`) | Article fact; profile |
| FP32 lanes | 4096 (512 EUs × 8 lanes; Xe Core = 16 EUs = 128 lanes) | Article fact |
| Xe Core internal | 16 Vector Engines, organized as 8 pairs | Article fact |
| Send port / L1 arbitration | each pair shares one Send port → 8 Send ports per Xe Core; the L1 arbitrates between them round-robin (Intel oneAPI GPU Optimization Guide, quoted by the article) | Article fact |
| Threads in flight | up to 8 threads per Vector Engine → **8-warps/EU occupancy ceiling** | Article fact; profile stores the measured effective 7.5 as `occ.warps_per_eu_x2 = 15` |
| Work-group limit | 1024 threads in the SYCL profile (`hw.max_work_group_size = 1024`); the article's 2022 OpenCL tests were capped at 512 threads.  Iris Xe is 512, so every width is a profile-selected template parameter | Profile; article note |
| SLM | 64 KiB per work-group hardware limit (`hw.local_mem_size = 65536`); the engine reserves a **48 KiB budget** (`slm.budget_bytes = 48*1024`) | Profile |
| XMX / DPAS | present on Xe-HPG (the article notes Xe-HPG adds matrix units); `hw.has_dpas = 1`, queried per device at runtime | Article fact; profile |
| Sub-group sizes | `{8, 16, 32}` (`hw.sub_group8 = 1`) | Profile |
| FP64 | not supported on A770 | Article fact |
| FP8 / TF32 | no tensor FP8/TF32 path in this stack; int8 and packed u4 are the relevant formats | Project fact |

**Execution latency.**  The article measures Arc's FP32 add/FMA and integer
latency as generally higher than contemporary AMD/Nvidia parts (FMA latency around
11–12 cycles) and concludes that Xe-HPG needs **higher occupancy** than Vega-class
hardware to hide its own execution latency.  The project sees the same practical
effect: kernel changes that reduce resident warps or add register spills lose even
when they remove instructions (see §4.1 and §7).  The article's aggregate FP32
FMA test also showed Arc achieving a lower fraction of theoretical FMA throughput
than competing architectures; in project microbenchmarks FP32 FMA peaks near
~5 T-FMA/s on one A770.

**DPAS vs DP4A.**  The DPAS unit exists, but its usable role is specific:
oneDNN's int8 GEMM selects `jit:xe_hp:gemm:any` on oneDNN 3.13.2 and measures
**41–44 T-MAC/s** for plain s8 at M=512 (22–30 T-MAC/s with grouped scales).
DP4A is the shipped vector path: a register-resident `dp4a` probe measures ~4.9
T-MAC/s with u4 nibble decode, the real u4 weight-stream replay reaches 7.1–7.6
T-MAC/s, and the card's measured DP4A arithmetic peak is on the order of
**~8.5 T-MAC/s/card**.  Hand-written ESIMD DPAS is not competitive on the A770
(0.18–0.21 T-MAC/s in a real GEMM; `wt.dpas_in_gemm = 0`, measured 37× slower
than DP4A in a real GEMM).  The rule is therefore: **large dense int8 matmuls go
through oneDNN so the XMX path can select; everything else that must stream
native quantized weights through DP4A does so deliberately.**  The exception is
QSA i4 sparse attention, where the mixed `intel_sub_group_i8_i4_matrix_mad_k32`
DPAS builtin tiles the small 8-head × 8-key × K32 K dots and beats the
nibble-unpack+simd scalar kernel ~1.86× at prefill (see §4.2/§4.11); older
notes found no XMX kernel at all — that was true of oneDNN 3.11.4 only.

### 1.2 Cache, memory and host link

| property | value | source |
|---|---|---|
| L1 | **at least 192 KiB**, shared with SLM/local memory | Article fact |
| L2 | **16 MiB**, larger than the competing 2–8 MiB parts, with competitive L2 latency | Article fact |
| VRAM | 16 GB GDDR6, 256-bit bus, nominal ~560 GB/s | Article/standard product spec |
| VRAM latency | higher than contemporary AMD/Nvidia cards; a single work-group has very low memory-level parallelism (the article measures ~8 GB/s from one Xe Core) | Article fact |
| Occupancy requirement | Arc scales badly at low parallelism and needs a large amount of work in flight to approach its cache and VRAM bandwidth | Article fact; confirmed by project curves |
| PCIe/host link | the article tested PCIe 3.0 with ReBAR enabled; the host link is distinctly slower than iGPU shared memory | Article fact |
| Project measured streaming read (one A770) | **220 GB/s pure read**, **310 GB/s vectorized read**, **393 GB/s device-to-device copy** (`dev/bench_bw`); kernel probes quote a **376 GB/s** practical streaming ceiling (and ~405 GB/s for the tightest int8 stream loop) | Project measurement |
| Project measured host H2D on the two-card box | a 64 MiB pinned H2D probe measured **5.13 GB/s on gpu.0** and **9.74–9.89 GB/s on gpu.1** (ratio ~1.90–1.92×) | Project measurement (`docs/PERFORMANCE.md` §5, link-aware bank) |
| Occupancy cliff | 27B decode attention at 64k depth: split count 160 (8 warps/EU) → 176 (8.25 warps/EU) makes that layer **~1.58× slower** | Project measurement (profile `occ.warps_per_eu_x2`) |

The idle Linux `sysfs` PCIe width/speed is not used for the link fact: an A770
can report `x1 / 2.5 GT/s` even when the link is faster.  The engine measures the
actual pinned H2D rate at startup instead (one warm-up + best of three copies).

**What the memory hierarchy means in practice.**  The large L1/L2 help regular
re-reads and SLM staging, but the card does not have a huge GDDR bandwidth budget
(220 GB/s measured sustained read is well below the nominal ~560 GB/s) and low
occupancy exposes both VRAM latency and the high execution latency.  Kernels must
therefore be designed for **many resident warps and wide, coalesced weight
loads simultaneously**.  This single point explains most of the wins and dead
ends in §4 and §7.

---

## 2. Two-card topology

The reference box has two A770 16 GB cards and the 35B qwen4exp model uses a
pipeline-parallel split such as `--layer-map 0-19:gpu.0,20-39:gpu.1`.

* **Each card owns the paged KV of the attention layers it computes**, plus its
  recurrent state, QSA indexer state, expert slots/banks and per-device scratch.
  A card never reads the other card's KV for its own layers; a full forward
  crosses the link at the layer boundary with the residual/activation handoff.
* **A single sequence is a serial chain across the cards.**  Even though the two
  cards can overlap independent copies in a few places, the next layer on card 1
  needs the residual written by card 0.  This is pipeline parallelism for
  capacity and weight placement, not tensor parallelism; it does not make one
  sequence faster for free.  Multiple sequences get throughput through the
  scheduler/continuous-batching path, subject to each model's declared policy.
  For qwen4exp the profile sets `policy.max_decode_rows = 1` and serialises
  decode sequences; other architectures can batch multiple rows on the scheduler
  path.
* **Link asymmetry is real and large.**  The measured H2D rates above differ by
  ~1.9× between the two cards.  The link-aware expert bank measures each card
  with a 64 MiB pinned copy and gives the slower-link card more layers and a
  proportionally larger expert slot budget per layer in the auto map
  (on the box, 24/24 → **17/31** layers with `R = 232/121` slots/layer, ~1.92×,
  22.5 GiB total).  `--no-expert-link-skew` disables the probe and tilt; the
  sysfs width is never trusted.
* **Splitting the LM head across cards doubles head bandwidth.**  The decode head
  is a 124160-row-per-card half store (each card keeps half the rows and runs a
  local partial argmax; host merges the two results).  A half head is ~254 MB
  and streams at **~339 GB/s of the 376 GB/s measured streaming peak**.  The
  draft readout reuses the same split stores and is about **1.8–1.9× faster
  than the single-card head**, bit-identical.  The split costs ~258 MiB of
  extra device memory on gpu.1 for the upper head rows.
* **Host staging is a first-class cost.**  Full-residency expert banks exist
  because decode reads ~3.59 GB/token on the 35B while the host link is only
  ~5–10 GB/s.  Transient tensors use a 32-slot pinned upload ring; the MTP draft
  sidecar uses two 8 MiB pinned staging slots and one wait (cold init 173–186 ms
  vs 0.40–0.95 s warm-cache / 4.2 s cold serialized copies; warm request init
  0.04–0.05 ms once the draft state is cached).  Small per-step metadata such as
  `step_info` is mirrored to device memory rather than read over PCIe per
  work-group, and staged residual/activation handoffs use pinned host buffers
  with event waits rather than pageable synchronous copies.  Sequence-level
  round trips stay asynchronous; never add a per-token host sync on the hot path.

---

## 3. What the limits mean for LLM kernels (roofline)

### 3.1 Decode is a weight-stream problem at small M

For qwen4exp 35B the decoded weights total **23.6 GB** (20.7 GB experts + 2.05 GB
dense + 0.89 GB head).  One decode token reads **3.59 GB** (0.65 GB top-8
experts + 2.94 GB dense/head), 1.79 GB per card.  At the measured 220 GB/s
sustained read the pure memory floor is **~125–167 tok/s** (3.59 GB/token at
the measured read ceiling); current single-stream cells measure **56.5 / 49.8 /
49.5 / 47.6 / 46.9 tok/s** at 512 / 4k / 16k / 64k / 128k depth, so a
substantial gap to the floor remains and it is dominated by
launch/occupancy/SLM overhead rather than achieved bandwidth.  (Older
`bench_conc` cells sit lower, at ~22–26 tok/s; see `PERFORMANCE.md` §5 for the
exact shapes and the withdrawn graph-bug cell.)
The useful mental model is:

* **Make each weight byte count.**  Native stores reduce bytes per weight: u4
  0.625 B/w, k5 0.75 B/w, cb4 codebook; int8 is 1 B/w plus scales.  Use the
  `w4`/`k5`/`cb4`/DP4A paths selected by the profile rather than an fp32
  dequantization fallback.
* **Read in full cache lines/superblocks.**  Raw Q4_K grouped DP4A reads 32 B per
  8-lane group, effective ~43 GB/s on the prefill expert set; `PF_MOE_SB128`
  reads a whole 128-byte Q4_K superblock per 8-lane slice (16 B/lane) on a
  decode and is worth ~3% on the all-raw path (neutral on the banked config).
* **One split head half is near the practical ceiling:** ~254 MB at ~339 GB/s
  of ~376 GB/s measured peak.  Do not expect large gains from reshuffling a
  kernel already at that floor; the win is removing extra bytes or extra
  passes.
* **At M=1/2 decode the expert tile shape matters:** the M=8 prefill tile is
  7/8 empty on a decode.  The decode tile is its own one/two-row geometry; the
  profile's `moe.cfg_dec`, `cfg_dec_multi`, `row_gemv` and `cfg_*` fields are
  card/shape choices.

### 3.2 Prefill is compute/issue bound, with a routed-expert core

* **Large dense matmuls:** oneDNN int8 with XMX reaches 41–44 T-MAC/s
  (`jit:xe_hp:gemm:any`, oneDNN 3.13.2) — far above vector DP4A.  Use oneDNN
  for dense projections at large M; at small M and batched native-store shapes
  use `nat_gemm` (measured 11× faster than oneDNN's grouped-scale matmul at
  M=512 and ~1.4× faster at the verify's M on A770, because DG2 oneDNN 3.11 had
  no XMX GEMM kernel; the profile keeps `nat_gemm=1` on Xe-LP/Xe-HPG).
* **Routed experts:** grouped DP4A is the default.  At the 16k QSA-prefill chunk
  the routed experts were ~32% of prefill; raw Q5_K/Q6_K tiled DP4A and fused
  u4/cb4 gate+up moved the fused u4/cb4 gate+up to **3.83 T-MAC/s** and cut
  combined expert kernel time **~26% (1.35× faster)** by 2026-12-21.  Dense
  prefill attention uses oneDNN int8 matmuls; the gather's block-max reduction
  must be spread over ~64 work-groups (one work-group over a 64k key block was
  about half the layer's time).

### 3.3 Attention is occupancy-bound on decode and sparse at long context

Decode attention launches `n_head × n_splits` warps; on the A770 the ceiling is
8 warps/EU.  The split count is a hardware occupancy schedule, not an accuracy
knob (though changing split order changes fp accumulation order and is subject
to the near-tie contract).  At long context the full per-token KV attend is
replaced by QSA: select pools of indexer keys (top 2048, pool 4) and attend
the selected cells with exact per-token KV, directly from the paged store for
f16/i8/i4 (`qsa_attn_direct_launch`; A770 i4 defaults to the mixed-DPAS K path).

* Direct sparse prefill at the 16k shape cuts f16 attention time **~2.45×** and
  i8 **~1.6×** (gather+classic+combine → direct+combine); partials are
  bit-identical for f16/i8 and near-exact for i4 (DPAS rel 3.8e-4, scalar HPT2
  max|diff|≈1e-5).  A770 i4 DPAS at the 320-row/128k-pool shape measured
  3.20 ms attention / 3.36 ms + flat combine at nsp=4 (3.145/3.347 ms at
  nsp=8) vs scalar HPT2 5.984/6.109 ms and gather fallback 68.83/69.21 ms.
* Direct sparse decode cuts f16 attention time **~1.9×** and i8 **~1.45×**
  (including combine), also removing the 4 MB/layer compact-pool write/read
  traffic; i4 DPAS decode measured 0.0704 ms + combine vs scalar 0.0789 ms
  and gather fallback 0.1399 ms.
* QSA selector pieces: parallel indexer norm/RoPE is **~1.8× faster**;
  parallel indexer update is **~7× faster**; single-WG 1024-thread top-k with
  early exit is faster than the parallel form through 32768 pools (**~3× faster
  at 4k pools, ~1.2× at 32k**, while the parallel form leads ~2.2× at 131k)
  and saves 17 launches/layer; the single/per-layer top-k decision is
  `attn.qsa_topk_single_max_pools = 32768`.
* The device decode selector is used for every sparse decode position
  (`pos+1 > idx_top_k`, `policy.qsa_sel_dev_depth = 2048`) only when the
  per-slot f16 selector pools for all `max_slots` fit beside the full bank,
  head split and reserve; at 1M/4 slots it auto-disables to the host selector
  (staged shared pool, saves the lazy per-slot pools; `PF_QSA_SEL_DEV=1`
  forces).  The older 8192
  crossover only compared device-selector kernel time to host selection while
  ignoring host submission: on a CPU-contended host the ungraphed host-selector
  path measured 27–28 ms/token at 4290 tokens vs 18.7–19.1 ms with the recorded
  sparse device-selector graph (idle-host device chain is within noise of host
  but has no CPU-load cliff; `PF_QSA_SEL_DEV_DEPTH` still restores host).
  The sparse device-selector path is captured as a command graph
  (`PF_Q4_DEC_GRAPH_SPARSE`, default on).
* **Greedy readout on device.** qwen4exp's in-forward device argmax is enabled
  by default (`PF_Q4_ARGMAX_DEV=0` restores host): the split head keeps logits
  halves on device and copies only (idx, val).  At 993 dense tokens this
  removed ~0.7–0.9 ms sample + ~0.5–0.8 ms logits fetch per step, stream
  identical to host on pure-greedy requests.  Scheduler host argmax remains
  `PF_GREEDY_DEV_ARGMAX`/`fetch_greedy_argmax`; MTP verify uses its own split
  argmax.
* **Native Level Zero submission is not the remaining decode cost.** oneAPI
  2026.2 exposes no public `get_native` for an executable SYCL graph; the
  graph implementation already records UR command buffers (L0 command lists),
  and the third (head) phase graph submission measured ~0.03–0.06 ms while the
  two device phases are ~8 ms each plus the dependency handoff wait.  A single
  native L0 regular command list cannot span the two cards anyway (the residual
  handoff is device-to-device over host staging), so native-list work would
  save at most ~0.1 ms of submit cost; per-layer fusion/bandwidth is the real
  device lever.
* KV precision auto-scales with context: for qwen4exp by `n_embd` tier, f16 at
  ≤64k, i8 above 64k, i4 above 256k (1M uses i4, ~5.1 GiB KV total).  The i4 K
  path uses the Hadamard rotation (`attn.kv_rot = 1`) to spread outliers; i4 is
  a capacity choice, not a correctness guarantee, so keep i8 for greedy fact
  extraction when precision matters.  The 35B's depth curve is flat only on f16
  KV; the ungraphed i8 path historically dequantized per key and degraded badly.

### 3.4 Host launch and graph cost

The direct 35B decode path issued **~705 kernel launches/token** before the
latest fusions (HC 248, routed experts 200, shared 80, GDN 120, attention 50,
head 1, PLE 4, embed/repeat 2).  Host submission and one queue ordering are
therefore a real cost even when device spans are small.  Recorded command
graphs remove host launch cost and reduce process CPU cost by **~17%** in the
measured dense graph; they do **not** make oneDNN matmuls or host decisions
graphable (see §4.4).

---

## 4. Optimization playbook (measured lessons)

These are the lessons from the recent qwen4exp / MTP / long-context campaigns,
written as current rules.  Numeric detail lives in `PERFORMANCE.md` and the
history archive.

### 4.1 Occupancy first

* **Prefer 1024-thread work-groups on A770 when the shape has enough warps to
  fill the machine.**  The fused u4/cb4 decode gate/up kernel at 512 threads
  held 2048 warps (50% of the 4096-warp card model); the 1024-thread form
  doubles resident warps to 4096 and halves each warp's serial row chain:
  bit-exact; graph decode moves **~55.6/54.6 → ~56.8/55.6 tok/s at depth 512**
  and **~55.6/53.5 → ~56.5/55.2 tok/s at depth 1024** (`moe.gu_siluq_wg =
  1024`).  The same width change is neutral or worse on shapes that already
  fill or where rows/warp barely drops (router softmax, PLE gate/norm), so
  this is a measured shape trade, not a universal "use 1024".
* **Respect the 8-warps/EU cliff.**  The decode attention split schedule is
  derived from EU count and warps/EU (`occ.warps_per_eu_x2 = 15`, measured
  7.5 effective).  Past 8.25 warps/EU, time steps up sharply (~1.58× slower at
  176 vs 160 splits).  Never add warps without checking the resident-warp
  total.
* **Persistent grids save launch overhead and can improve occupancy, but only
  within the resident ceiling.**  A770 wins: persistent embed grid (128 WGs ×
  256; exact row limit for decode cuts the launch from 8192 to 8 WGs),
  persistent GDN conv+GEMV grid (128 × 1024; measured ~0.5% decode overall over 64 × 1024, **~4.5% faster per layer** than non-persistent),
  persistent attention QKV fast GEMV (32 × 1024, **~13% faster per layer**),
  HC combine width 1024 (**~1.3× / ~2.1× faster per call** than 512 / 256).
  Device-wide grid barriers need all participating WGs co-resident: the
  32×1024 HC cooperative grid and optionally 64×1024 GDN mega-kernel are
  A770-only and fall back on unmeasured cards; above ~128 resident WGs a
  device-scope barrier can deadlock.
* **Persistent work stealing and extra partial reduction usually lose**
  (§7).  A wave/launch reduction only wins when it does not lower resident
  occupancy.

### 4.2 Memory load width, layout and alignment

* **Use the native layout's full width.**  u4/cb4/k5 stores cut bytes/weight
  and are the reason A770 prefers native u4 over fp32 dequant for quantized
  dense/MoE weights; SB128 reads a full 128 B superblock on a decode.  The
  width choice is in `wt.*` / `moe.sb128` profile fields.
* **Watch row alignment, not just row size.**  Q6_K blocks are 210 bytes, so
  row starts are only 2-byte aligned: a `vload<uint4>` assume-aligned load
  silently reads the wrong bytes.  `moe_q6_dp4a.cpp` assembles 16-value loads
  from 2-byte loads (`q6_load16`); the Q6_K DP4A oracle test catches a
  regression.  Q5_1 nibbles are interleaved halves, not consecutive pairs.
* **Stage scales/metadata in the order the lanes read them.**  HC-down f16
  scales stored g-major in SLM, signed-dp4a direct reads, hoisting per-row
  `asa` half→float conversion and `wsv` conversion out of the M loop were
  bit-exact micro-wins (**~1% off a verify forward**).  If a vectorized
  `uint4` load halves sector utilization or the lane layout is strided,
  scalar coalesced loads can win (measured on `xq` in the HC down/up kernels).
* **Don't transpose weights on these cards.**  Transposing costs +18 GiB and
  measured 2.6× slower overall; a transposed superblock layout also hit
  `DEVICE_LOST` at setup.
* **Scratch right-sizing matters as much as store size.**  Lazy QSA scratch
  saved 33 MB/card (12404 → 12371 MB dev0, 12275 → 12242 MB dev1); verify
  snapshot rows 9 → 8 saved 65.86 MB total on the 35B split; sizing verify
  buffers to the request's `k+1` rows saved **261 MiB** on the MTP draft state
  (1470.2 → 1209.2 MiB).  Reserve memory only where the request can actually
  use it.

### 4.3 Fusion trade-offs: what won and what did not

**Fusion is a host-launch and memory-traffic trade, not automatically a device
win.**  A fused kernel that lowers occupancy, adds a grid barrier, or serialises
independent work can lose even when it removes launches.

Wins (most bit-identical):

* **Router + shared expert**: folding the shared expert's gate/up GEMV into
  the router-logits launch, and shared down into the selection launch, cut
  596 → 554 launches/token and moved depth-512 decode from
  **~56.2/55.9 → ~57.5/57.1 tok/s direct** and **~57.5/56.2 → ~58.1/57.1 tok/s
  graphed** (A770 profile `decode.router_fuse`).
* **Router CSR build** as one launch with a parallel warp/SLM prefix scan
  (n_expert ≤ 256): removed the serial `tid == 0` prefix scan; the verify
  forward became **~3.4% faster** and the k=4 128-token decode moved from
  ~55.6 to ~63.1 tok/s at that stage (later cells reach 64.35 tok/s).
* **Routed down + weighted reduce + shared-gate tail**, **GDN conv/window
  folded into the QKV grouped-int8 GEMV**, **GDN gated-norm folded into the
  ssm_out GEMV**, **HC combine+norm+down** (default off where slower), and
  **HC combine+norm quant → prequantized HC down** (`decode.hc_combine_quant`:
  the combine+down pair was **~17% faster per call** and full decode **~1.5%
  faster at depth 512**).
* **HC Q8_0 inject preconverted to exact-order F32**: **~1.74× faster per
  call** and **~5% faster decode at depth 512/1024**, bit-identical; the F32
  plane is 10 MiB extra total.
* **MTP verify shared/HC M-row kernels** (gate+up and down fused kernels,
  HC up+mix+inject in one launch) cut verify forward **~4.6%** (VBENCH n=5),
  while keeping quantization arithmetic identical; the fused shared gate/up
  `nc=8` and HC scale hoists trimmed another **~1%**.
* **MTP verify head batching + split**: one LM-head read for all k+1 rows,
  two-card half head, one batched argmax launch/copy: head readout is
  **~5.4× faster split / ~3.3× faster single-card**; rollback merge reduces
  copies and drops the trailing sync.
* **Verify router quant folded into router logits** (exact arithmetic) and
  expert-major logits grid: **~1% faster verify forward**.
* **PLE persistent-grid and epilogue fusions**: the persistent BF16 PLE
  projection grid (`decode.ple_gemv_wgs = 512`, 42 MB) is **~1.2× faster per
  layer**; the PLE gate+norm+conv one-launch epilogue (`decode.ple_fuse`,
  three launches → one) is kept for launch count even though its device time
  is neutral/slightly higher (~11% slower in the probe).
* **MTP draft**: grouped-int8 dense draft weights, Q8_0 native-block DP4A
  experts (gate/up **~3.3–3.8× faster per step**), CSR in one launch,
  `eh_proj` streams as one grouped launch, draft state cached across requests
  (**warm init 0.04–0.05 ms**), fixed-shape draft block as a command graph
  (**~1.32× faster draft cycle under CPU load; ~2–6% faster quiet**).  The
  draft step rate rose from ~317 to **~515–538 tok/s**.

Neutral / negative (keep off unless a new measurement overrides):

* **32×1024 cooperative HC sublayer** (combine+norm+quant, down, up+mix+inject
  with two device-scope grid barriers): launches 240 → ~86/token and
  bit-identical, but decode tok/s is **unchanged within noise** in direct and
  graph cells — the barrier cost cancels the launch saving.  It is the
  precedent for not calling launch-count reductions device wins.
* **GDN three-stage mega-kernel** (64×1024 resident grid, one barrier): bit-exact
  but **~0.5% slower per layer**; default off (`PF_Q4_GDN_MEGA=1` opts in).
* **Fusing gate+up per warp** in verify spills registers and is **~25% slower**;
  a fused gate+up ILP2 variant loses **~2 tok/s at depth 512**; fused HC
  combine+down (`PF_Q4_FUSE_HCD`) loses **~0.3–0.6 tok/s**; shared-down+gate
  fusion is **~7–11% slower verify**; HC register caching was neutral and not
  bit-exact; PLE WG512/1024, PLE x-SLM and persistent LM head are
  neutral/reverted.
* **Packed BF16 router rows** were bit-identical but **~1 tok/s slower** at
  depth 512 (256 warps, 2-byte lane loads + bf16→f32 shift cost more than the
  bytes saved).
* **MTP verify row_gemv** (a Xe2 shape) measured **~1.7× slower** on A770.

### 4.4 Command graphs

* **Use graphs to remove host submission, not as a correctness shortcut.**
  The dense decode graph records three phases — dev0 embed + layers 0..19,
  dev1 layers 20..39, dev0 head — and moves host enqueue+handoff off the
  critical path; it also reduces process CPU cost by **~17%**.
* **Capture freezes host values.**  Every per-step scalar (position, slot,
  row count, QSA counts) must either be read from a host-USM `step_info`
  inside the kernel or arrive as a graph H2D copy node.  The engine records a
  per-phase `step_info` device mirror; kernels that need host-side decisions
  must not dereference the device pointer — pass an explicit host copy
  (`attn_xmx_launch(..., info_host)`; commit 4663adb fixed an i8-KV long-prefill
  crash caused by host-side decisions reading the device mirror).
* **A partial recorded forward starts its call cursor at the phase's first
  layer** (`seg_plan::layer_c0`), and phase-local indices must be seeded across
  the layer map.  The historical constant-stream phase-1 bug was a phase-local
  `attn_idx` reset that made dev1 attention layers read dev0 KV pointers;
  `test_q4_graph` is the regression check.
* **Graph input copies race with the replay seed if not waited.**  The MTP
  cycle's residual H2D copy must be waited before graph replay; otherwise a
  near-tie divergence appeared after ~300 tokens.  The engine waits the event
  before replay now.
* **Overlap the host graph epilogue with the head-split GEMVs.**  The
  head-split submit blocks on the final mixer D2H, so all phase graphs have
  completed when it returns; running the PLE commit and deferred dense QSA
  flush between that submit and `sync_all` hides them under the two head
  GEMVs (`PF_Q4_EPI_OVERLAP`, default on; measured at 992 tokens: epilogue
  0.64 -> 0.00 ms/step, total 17.42 -> 17.29 ms/step, identical stream).
  The direct path already overlapped them; the graph replay used to
  serialize them after the drain.
* **oneDNN matmuls cannot be recorded** into a SYCL command graph.  Dense
  decode is graphed per contiguous device run only for `n_rows == 1`; verify /
  batched mode-2 paths use direct launches or nat_gemm.  Plan for this when
  choosing oneDNN for small-M shapes.
* **Sparse-QSA decode graph.**  `PF_Q4_DEC_GRAPH_SPARSE` (default on) records
  the device-selector sparse path with a device `qsa_dyn_info` carried by an
  H2D copy node; grids are fixed to `n_pool + max(n_pool/16, 64)` and the graph
  is dropped/re-recorded on slot change, sparse/dense regime change, pool-cap
  growth or reset.  A recorded dense graph must also keep the QSA indexer
  update pending across dense replays (HEAD 207a925 fixed a stale pool at the
  2048-token QSA boundary).
* **OneDNN path is lazy and staged:** int8 weight conversion uses a
  vectorized round, two pinned staging slots overlap the next tensor's H2D
  with dequantization, and the tied-embedding copy stays on CPU.  Memory
  accounting counts those staging buffers; do not assume oneDNN allocation is
  free when sizing an expert bank or QSA scratch.

### 4.5 MTP / speculative decoding lessons

* **Default draft length is k=4** (`model_profile::policy.mtp_k = 4`, CLI
  `--mtp N` overrides).  k=4 is the measured best shape at 512–2048 context;
  k=5 adds cost without acceptance.  Acceptance is prompt-dependent; judge the
  path with the margin oracle, not by expected acceptance alone.
* **Verify is a batched forward and needs M-row kernels**, not the M=8 prefill
  tile or one-launch-per-row fallback.  M-row shared/HC kernels, SG=16
  verify GEMV geometry (bit-identical to SG=8; gdn_pre **~1.09×** and wo
  **~1.21×** faster, ~1% off the verify forward), batched head/argmax, and
  router CSR parallelism improved the verify forward **~2–2.4× over the
  campaign**.  Current prompt992/max64 cells: Q8_0 sidecar 3.64/4 accepted,
  **111.9 tok/s** vs plain 55.1 tok/s; bundled NextN after the Q5_K draft fix
  2.15/4, 69.8 tok/s (bundled draft staging still slower).  Verify M=5 is
  already single-weight-read M-row kernels (VBENCH 29.30 vs M=1 22.78 ms, the
  +6.5 ms mostly routed experts); do not expect a 5× M=1 GEMV fallback.
* **MTP sidecar selection and prompt path (2026-12).** `--mtp` now auto-scans
  the trunk directory for `mtp*.gguf` and prefers Q8_0; `PF_Q4_MTP_DRAFT_FILE`
  implies MTP, and an explicit bad file errors while a bad auto candidate
  falls back to the bundled `blk.40` NextN.  The old chunked prompt capture
  read `q4b_[0].res`, which after the head-single optimization held only the
  last row; `q4_prefill_text_capture` now copies every chunk's final-layer HC
  residual from the last device into a pinned buffer (64k stage 51.6 s ->
  2.86 s, prompt992 sidecar acceptance 3.78/cycle, cycle-only 114.8 tok/s and
  decode incl stage 109.2 tok/s).  Model-owned MTP prompt prefill is allowed
  through the two-stage PP pipeline; verify stays serial.  Draft state and
  split head are prewarmed before the down-int8 store (blanket MTP reserve
  removed, default 0) and the extra paged KV slice is only for generic
  `spec.mtp`; `q4_mtp_generate` now retires its paged blocks with a RAII
  `pc_retire` guard, fixing the 64k repeat-2 `out of KV blocks` leak.  Bundled
  Q5_K draft dense weights keep their native k5t planes (packed once via
  `k5_pack`, consumed by `dense_k5_gemm_launch` for M=1/M-row steps and the
  batched prompt commit) with the HC inject slice packed natively as k5 (no
  dense int8 re-quantisation or F32 inject dequant); the Q8_0 sidecar remains
  verbatim grouped-int8.  Q8-only fused router/shared and HC combine+down/up+
  mix kernels are skipped for the native k5 path; draft attention uses the
  device decode split schedule (draft step ~6-9 ms vs 9-13 ms).
* **Head split across both cards** is mandatory for the verify readout when
  the decode head split is ready; local partial argmaxes are merged on the
  host with the lowest-index tie rule.  `PF_Q4_MTP_HEAD_SPLIT=0` keeps the
  single-card fallback for A/B.
* **Prompt staging must be batched and exact.**  `PF_Q4_MTP_COMMIT_BATCH = 16`
  stages 16 prompt positions through the M-row verify kernels;
  `PF_Q4_MTP_EH_SHARED=1` passes only `[T][n_embd]` enorm plus
  `[T*hc][n_embd]` hnorm*hprev (40 KB/token vs 64) and
  `q4_mtp_eh_quant_launch` + `q4_mtp_eh_batch_launch` reproduce the SG16/C=2
  verify accumulation order; draft KV is bit-identical to the old 2-token
  path.  Stage speedups: 512 tokens **1.25×**, 4k **~1.07–1.10×**, 64k
  **~1.19×**.  The non-exact compact variant was **~1.82× faster at 512** but
  changed draft rounding/acceptance and was rejected.
* **Draft KV ring is dynamic by default.**  `PF_Q4_MTP_CAP` default 0 grows the
  draft f16 KV ring on demand while cached weights stay resident (~2 KB/position,
  ~256 MiB at 128k); allocation failure logs once and falls back to plain decode.
  Cached sidecar state is ~1400.3 MiB, accounted in `dev_used_bytes_`; only the
  ring/metadata reset per request.  Cache key covers sidecar path/geometry/device;
  key change or init failure frees partial state.
* **Long-context MTP uses QSA**, dense attention only below the
  `idx_top_k = 2048` dense-equivalence budget.  The verify must run the device
  selector same as decode; snapshot the per-layer indexer ring and replay only
  accepted rows on partial accept (`qsa_mtp_verify_rollback`), otherwise
  rejected speculative keys poison the next pool completion.  `PF_QSA_VFY_DIRECT=1`
  additionally skips dense-masked XMX for the 2–9 verify rows: depth-3098 n=5
  verify attention/forward **50.12→35.98 ms**, with identical 16-token output.
  Acceptance at that depth was only ~1.0, so MTP is still slower than plain
  (23.1 vs ~46.5 tok/s); staging is linear in prompt depth and short
  generations at long prompts may not break even.
* **Correctness gate is the margin oracle.**  The target's top1−top2 logit gap
  is recorded at emitted tokens (`PF_SPEC_MARGIN=1`); any difference from the
  plain greedy stream must lie on a step with gap <2 and keep the continuation
  coherent/decisive.  `PF_Q4_MTP_SELFTEST=1` compares against a same-state
  plain reference and reports the first divergence and margin (measured
  divergences are near ties, e.g. idx 19/22, margins ~0.13–0.46);
  `PF_Q4_MTP_STATECMP=1` checks component-wise GDN/conv/PLE rollback diffs.
  Do not gate a speculative path on token-hash equality alone, and never
  accept a confident flip (margin ≥2) as a near-tie.

### 4.6 Long context and sparse attention

* **KV tiering is automatic for qwen4exp** (`policy.kv_tiers` by `n_embd`):
  f16 ≤64k, i8 >64k, i4 >256k.  Explicit `--kv-type` wins.  At 1M, i4 KV is
  ~5.1 GiB total; the deployment (`docker/router.qwen4-35b.json`) uses the
  balanced `0-19/20-39` split with `--max-slots 4` (`kv_cap_mb 6144`,
  `PF_HEAD_U4=0`, `PF_MOE_DOWN_I8=0`) and the hot bank holds ~251/256 experts
  per layer; trimming `kv_cap_mb` to 5184 with the native raw Q4_K/IQ4_XS
  gate/up default (no u4 store) recovers 40/40 experts + PP auto-on, measured
  cold 4096 prefill 2578 tok/s with QSA staged.  Measured 1M at one slot: a
  1,032,505-token prefill completes at 106.6 tok/s average (~2.6 h), a 301k
  prompt at 222 tok/s, a 98k prompt at 381 tok/s.
* **QSA selector must be on device at depth.**  `policy.qsa_sel_dev_depth =
  2048` (the dense-equivalence boundary) puts every sparse decode position on
  the recorded device-selector graph; the host selector is O(depth), runs
  ungraphed and on a loaded CPU turns a 4k sparse decode into ~27–28 ms/token.
  Keep `PF_QSA_SEL_DEV=0` / `PF_QSA_SEL_DEV_DEPTH=N` as the explicit host
  fallback.  The parallel single-WG 1024-thread
  top-k has an exact early exit when a radix bucket holds the remaining rank-1
  key (low cutoff bits stay zero; `key >= cutoff` stays exact), and per-warp
  256-bin histograms + fused SLM gather + 512-element bitonic sort + `sel`
  expansion remove the separate sort/expand launch.  Outputs are byte-identical
  to the parallel form and to scalar.
* **Direct sparse attention removed the compact gather** for f16/i8/i4 in
  prefill and decode.  Keep `PF_QSA_DIRECT=0` only as the A/B fallback;
  mixed-KV and unsupported dtypes still use the compact pool.  Lazy allocation
  means the compact pool and per-layer host prefill staging are only allocated
  on the fallback path.  A770 i4 defaults to the DPAS K path
  (`PF_QSA_I4_DPAS=1`); `=0` uses scalar HPT2 (`PF_QSA_I4_HPT=2` on A770,
  classic-order V2 off) and retains the older shape-wide `grf_size<256>`
  scalar kernel.
* **i8 direct attention is instruction-bound; A770 defaults the DP4A query
  quantization on.**  16k sparse i8 attention measured 22.6 ms/layer (~constant
  with depth) vs f16 13 ms/layer, not bandwidth-bound: per-key K int8->f32
  conversion and four half scale loads dominate.  `attn.qsa_i8_dp4a=1`
  (`PF_QSA_I8_DP4A`) quantizes the warp's query per 32-dim group (absmax/127)
  and computes the K dot with two `dp4a_s8s8` on raw int8 words; V stays
  f32-scaled.  Measured 22.6 -> 17.0 ms/layer at16k, 128k i8 cold prefill
  2803 -> 3166 tok/s (+12.9%), 0 confident flips / PPL delta +0.0008 vs exact.
  Also default `attn.qsa_score_p=32` halves the score tile SLM (32->16 KiB):
  0.94 -> 0.73 ms/layer at 16k, 64k cold/warm pp +1.4%/+1.8% (bit-identical).
* **i4 direct attention: 32-key mixed s8×i4 DPAS K + f16 DPAS P×V.**
  `qsa_i4_dpas.cl` runs at 128-GRF (256-GRF measured 5.48 vs 3.15 ms before
  the rewrite; 8 vs 4 warps/EU).  The rewritten sparse kernel processes a
  32-key chunk per work-group: four SG8 subgroups run one 8-key K-score
  `intel_sub_group_i8_i4_matrix_mad_k32` tile each (2× K-DPAS parallelism,
  half the chunks/barriers); softmax is computed four-way across subgroups;
  and V accumulation uses f16 DPAS `intel_sub_group_f16_f16_matrix_mad_k16`
  (M=8 output dims × N=8 heads × K=16 keys, per-subgroup 64 output dims /
  two 32-dim scale groups, per-key/group probabilities rounded to f16, V i4
  nibbles exact small integers) instead of scalar lanes.  K/V/scales load via
  `uint4`/`half8`; SLM rows padded (stride 36) for conflict-free float4; tail
  paths skip unused K/V subgroups.  Remote A770 (320 rows, nsel=2051, 16
  heads/2 KV, 128k/512k i4 pool): prefill attention **3.163→1.511 ms
  (2.09×)**, attention+flat-combine **3.374→1.704 ms (1.98×)**; decode
  nsp96 attention **46.3→35.9 µs**, +combine **72.1→61.1 µs**.  Correctness
  vs classic oracle `rel=5.20255e-4` (baseline 5.20193e-4), unit test
  `rel=3.84e-4`; `test_decode_vs_prefill` i4 lengths 9..2064 all OK with no
  confident flips.  Memory traffic ≈425 MB/call → ≈281 GB/s at 1.511 ms,
  near the ≈310 GB/s A770 vectorized read ceiling; further gains would need
  fewer bytes/compressed partials, not more kernel math.  `PF_QSA_I4_DPAS=0`
  restores scalar HPT2.  `intel_sub_group_i4_i4_matrix_mad_k64` (pure INT4
  K64) compiles but IGC silently drops it on DG2 (final asm has 0 DPAS);
  query i4 quantization with mixed DPAS gave rel 7.7e-3 (~15× worse) and no
  speed benefit, so mixed s8×i4 with i8 quantized query stays default.
* **i4 dense-prefix attention (`qsa_i4_dense_dpas`, `PF_ATTN_I4_DPAS`).**
  QSA dense prefix / short-context full attention for hpg=8, head_dim=256,
  i4/i4 now takes a second kernel in `qsa_i4_dpas.cl` from `attn_launch`
  (default profile `attn.qsa_i4_dpas=1`; `=0` falls back to classic).
  Isolated 1024-token dense chunk: 4.263→0.945 ms (maxkv1024, 4.5×),
  12.861→2.427 ms (maxkv2048, 5.3×), +combine 4.433→1.183 / 13.031→2.661 ms.
  Full model (35B, i4:i4): 2048-token dense prompt prefill 0.758 s / 2683
  tok/s vs 1.271 s / 1605 (1.68×); 4k prompt at 512k ctx/3072 cap 1.493 s /
  2572.6 tok/s vs 4k f16 reference 1.510 s / 2546.3 tok/s.  Partials rel
  3.62e-4; unit/partial/inactive/non-identity table cases pass.  Final
  embedded kernels `qsa_i4_dpas` (4202 inst) and `qsa_i4_dense_dpas` (5162
  inst) are 0 B spill at 128-GRF.  `PF_ATTN_COMBINE_VEC=1` opt-in float2
  flat combine: 0.1388→0.1367 ms (1.5%), no-gate bit-identical; default off.
* **Staged-prefill pool handoff:** at 128k/1M the last staged prefill chunk
  already wrote the full pool into the slot's f16 device pool; the first decode
  `qsa_idx_handoff` reuses it and sends only the kp-token ring, removing 84 MB
  H2D and 42M host float→f16 conversions at 128k and moving the 128k bench
  decode from **~39 to ~45 tok/s**.
* **Never resurrect the pooled main KV approximation.**  Keeping only one
  main K/V per 8 tokens lost the request's own facts on long prompts (18k
  prompt + long system/tools kept 0–2 of 7 facts vs 6 of 7 with exact KV, and
  the reference implementation also kept 6/7).  QSA selects pools of indexer
  keys; the attended main K/V remains exact per token.
* **Host metadata for device-selected kernels.**  `attn_xmx` runs on the host
  path for i8/f16 long prefill and must read host `step_info` for `max_nkv`,
  slot table and `Mtot`; the engine's device mirror is for kernels.  Passing
  `info_host` explicitly fixed a long i8-KV prefill crash (4663adb).
* **Per-layer vs staged selector pool (2026-12 update).** The layout is chosen
  from actual per-device free memory after KV/dense/activations, comparing
  the full per-layer QSA footprint (`R`-row score scratch + slot pools)
  against the full raw expert bank, head split and bank reserve; there is no
  fixed context/megabyte crossover. Measured 512k/4-slot per-layer fits
  (+1.2-1.8 GiB margin) and runs **3008 tok/s** cold vs **2393 tok/s** staged
  (+26%), while 1M/4-slot is short (-0.6/-1.2 GiB) and stages. At 128k
  per-layer is **1232 tok/s** vs staged **907 tok/s (+36.5%)**; the staged
  path's host D2H + full-pool H2D and per-tile selection dominate. Keep
  `PF_QSA_PF_STAGED=0/1` as the forced A/B.

### 4.10 Recent qwen4exp hardware lessons (2026-12)

These are the current A770 measurements; where an older cell in §4.5–§4.7
differs (pre-2026-12 builds), this section and `docs/PERFORMANCE.md` §5 are
authoritative.

* **Dense native-width stores replace the int8 conversion copy (2026-12).**
  On A770 `wt.dense_native=1` (`PF_DENSE_NATIVE`): Q8_0 dense linears keep
  their native grouped s8 + g-major f16-scale layout and run the lossless
  oneDNN grouped-int8 `nq8` matmul (~28–33 T-MAC/s) with `i8_grp_gemv` at
  M=1; BF16 PLE/indexer linears keep raw BF16 and run oneDNN BF16 XMX
  (~26–30 T-MAC/s, exact, `gemv_dec_vt` at M=1); Q5_K/Q6_K/Q3_K/cb4/u4/Q2_0/
  raw-FP use their native kernels (`dense_k5_gemm_launch` etc.).  No dense
  int8 copy is built on the default path, and `has_weight_native`/`weight_kind`
  expose the selected store to the PP gate and shared-expert selection.  The
  dense OCL state is per-queue (lock-free thread-local after guarded first
  init), and oneDNN stores/scratch are per-device, so the two PP stage threads
  run native dense stores safely; `weight_concat_token` is disabled under PP
  and capture because it lazily allocates and waits.  `PF_DENSE_Q8_DNNL=0`
  selects the native DPAS Q8 kernel for A/B; `PF_DENSE_NATIVE=0` restores the
  legacy int8 conversion.
* **Dense oneDNN int8 XMX vs custom OpenCL DPAS.** Large dense shapes (shared
  expert gate/up/down, HC) are faster on oneDNN int8 XMX (shared gate/up
  ~18.4–19.4 T-MAC/s) than the OpenCL DPAS prototype (6.5–7.1 T-MAC/s).
  Routed experts are different: u4/cb4 + Q5/Q6 native stores with small
  per-expert M (~32) are faster in the grouped OpenCL int8 DPAS kernel; its
  effective rate is ~7–10 T-MAC/s (core-only ~14). Do not replace oneDNN dense
  with the expert kernel or vice versa.
* **Native-width dense block GEMM retune (2026-12-30, model-free
  `bench_dense_native`, K=2048/N=16384, one process per type/cell).** The
  custom SG8 block kernels now build as three embedded `dense_ocl.cl` modules:
  256-GRF wide and 256-GRF wide-tail (`-DDENSE_TAIL_GUARD`, partial-M row skip)
  plus 128-GRF compact (`dense_k5_gemm_sb` only). Wide tiles are per-type
  MT/NT=8×2 for u4/Q5/cb4/Q6/Q3/IQ3_S/Q2 and 4×4 for s8; 128-GRF was rejected
  globally because MT8×NT2's 128 accumulator registers spill 2.3–4.3 KB per
  kernel, and at 256-GRF a 4-warps/EU tile beats the 128-GRF 8-warps/EU 8×2
  alternative only by about 5–8% at M=512 (e.g. Q6 7.7 vs 7.5; Q2 11.7 vs
  9.7), so the per-type split is intentional. Q5/Q5_K additionally gets a
  128-GRF shared-decoded-B workgroup kernel (`MT4×NT2`, NSUB=8 at wg64 for
  M>=256, NSUB=4 at wg32 for M=128; B decoded once into SLM and shared across
  M-tiles), which removes 4–8× B decode/load work. Measured M=512 T-MAC/s
  (baseline -> new): Q5_0 9.0→13.4, Q5_K 9.0→13.4, Q6_K 6.8→7.7, Q3_K
  6.5→7.8, IQ4_NL 9.4→12.1, IQ4_XS 9.2→11.7, IQ3_S 9.0→9.5, Q2_0 11.0→11.7;
  Q8_0/BF16/Q4 stay on the native oneDNN grouped paths (33.2/29.9/18.5
  T-MAC/s). M=128 and M=1024 cells scale similarly (M=1024 Q5_K 9.3→14.0,
  Q6_K 7.2→8.3, cb4 9.8→13.0). M=7/32 partial tiles keep baseline speed via
  the tail module (Q6 M=32 3.24→3.31, Q5 M=7 1.42→1.43, cb4 M=32 4.47→4.44).
  **Limit/lower bound diagnosis:** a pure DPAS register loop reaches ~47
  T-MAC/s on this A770; adding the per-group A vector global load drops it to
  ~15 T-MAC/s, while removing A loads from the shared-B Q5 kernel raises it to
  ~31.8 T-MAC/s. Removing scale/offset epilogue or decode only gives ~12%/~5%
  (decode was already shared), so the remaining ceiling is A-tile re-read
  bandwidth/latency and instruction issue, not DPAS issue rate or epilogue ALU.
  Q6/Q3 use two DPAS per K=32 group (per-16 scales) and therefore have an
  inherent ~2× lower ceiling. A 2-D SLM A+B shared prototype (MG2×NG4,
  4.5–9 KB SLM/workgroup) dropped to 6.5–8.3 T-MAC/s because it cut resident
  EUs/Xe-core; it was rejected, not hidden.
* **MoE tile/register facts.** The u4/cb4 gate/up kernel uses MT=4/NT=4
  (32-row tile) and unpacks weights once per 32 rows; MT8/NT2 and MT4/NT8 were
  slower from register pressure/spills. `-cl-fast-relaxed-math` helps only
  marginally; f16-DPAS u4 (B scaled in f16) is slower (~7.8 vs ~9.6 T-MAC/s).
  **Native raw GGUF gate/up (`moe_dpas_raw4_ocl.cl`, 2026-12-30):** Q4_K's
  shared 32-byte qs chunk makes low/high nibble extraction a single mask; MT4/NT4
  at 256-GRF spills 14048 B (rejected), MT4/NT2 and MT2/NT4 are 0 spill, and
  MT2/NT4 256-GRF is the fastest (isolated np=8192: 2.090 ms, 8.22 T-MAC/s,
  ~303 GB/s weight read vs ~310 GB/s ceiling; MT4/NT2 ~2.07-2.1 ms). IQ4_XS
  expands its split-half codebook through a packed two-value LUT; MT4/NT4
  256-GRF is 0 spill (2.86 ms), while MT4/NT2 128-GRF keeps 1504 B spill but
  doubles occupancy 8->4 warps/EU and wins (2.93 ms, 5.87 T-MAC/s). The old raw
  fallback (tiled/grouped DP4A) is 12.23 ms / 1.41 T-MAC/s; the fused u4/cb4
  bank OCL kernels are 2.33 / 2.99 ms (7.38 / 5.75 T-MAC/s). Raw gate/up stores
  exact GGUF bytes (no expansion copy): 5635/3459 MiB dev0/dev1 at the 20/20
  split vs 6400/3840 MiB for u4, saving 1146 MiB. Decode raw fused
  gate/up+silu+quant (`moe_raw_gemv.cpp`, 1024 threads) is 0 spill after
  streaming one dp4a word pair at a time; M=1 top-8 is 0.032 ms/layer Q4_K
  (~295 GB/s weight read) and 0.0495 ms IQ4_XS.
  A770 Xe-HPG XMX does support INT4/INT2 DPAS datatypes (512 INT4/INT2 ops/clock
  vs 256 INT8; DPAS K=64 for INT4) and IGC/OpenCL exposes the mixed
  `intel_sub_group_i8_i4_matrix_mad_k32` builtin.  On this A770 compiler the
  mixed builtin's 4-bit operand is signed i4 (a 0xF nibble multiplies as -1),
  not the u4 offset encoding some sample docs name, so QSA i4 feeds packed
  two's-complement nibbles directly.  Q4_K/TQ4_K-style block formats still need
  nibble decode/scale handling (source Q4_K re-quant + register unpack, not
  int8 truncation); the native raw kernels read the source superblocks directly
  so the 35B no longer spends ~1 GiB on a second prefill store.
* **f16 DPAS attention.** The 32x16 tile at 128-GRF occupancy with fused
  softmax + DPAS-A pack (no intermediate p16) and 32x33 SLM padding cut dense
  attention ~2.08 -> ~1.60 ms/layer (~24%); `PF_XMX_F16_MIN_KEYS=512` enables
  it for the 992-token prompt (short prompt +4%). Keep the exact/direct fallback
  for verify rows (`PF_QSA_VFY_DIRECT=1` skips dense XMX for M<=9; depth-3098
  verify 50.12 -> 35.98 ms).
* **HC is residual-bandwidth bound.** Prefill HC is near its DRAM floor
  (~69–70 ms/992 tokens measured): combine+norm+quant ~25 ms, mix/inject
  ~19 ms, down/up oneDNN ~31 ms. No-xn (`PF_Q4_HC_NOXN=1`) and inject-combine
  (`PF_Q4_HC_INJCOMB=1`) save ~4–5 ms/chunk; cooperative decode HC already
  fuses down/up/mix/inject, and a 64-WG variant was slower. Fusing HC into
  adjacent attention/MoE projections is the only larger structural lever.
* **Two-stage PP pipeline.** Two contiguous stages (20/20 layers) with
  in-flight 2 chunks and 2x32 MiB pinned boundary buffers cut 4k 1.48× and
  64k/128k 1.96×; stage balance is within 1–4%. 512-token chunks are
  12–17% slower from extra routing/quant/PLE/launch overhead and lower expert
  M; 1024 is the operating point. Boundary copies pipeline full-duplex in
  4 MiB chunks (~7 ms saved per chunk). Auto-on requires the hard gates in
  design 18 §4.2.1; a 2-stage pipeline maxes at `2M/(M+1)` (1.6x for 4 chunks).
* **QSA long-context selector/attention.** The new score kernel (R=8 x P=64,
  f32 pool tile in SLM once per WG), flat sparse split cap nsp=4 on A770
  (i4 DPAS uses nsp=8; `PF_QSA_PF_NSP` overrides), and direct-v2 hardware
  exp/fma online softmax (f16/i8; i4 scalar profile default classic order)
  give 64k 1538 -> 1751 tok/s and 128k
  1246 -> 1429 tok/s serial (+14–15%; with PP auto: 64k 3404, 128k 2798 tok/s). At 64k the post-opt split is sparse
  attention ~29%, selector ~6%, routed experts ~33%, HC ~14%, GDN ~13%.
  Selector pools are f16; int8 selector is a quality-sensitive approximation,
  not a drop-in layout change. GQA SLM sharing (2/4/8 heads) and contiguous
  8-dim warp loads were slower.
* **Decode weight/bandwidth picture.** Warm plain decode is ~17–19 ms/token
  (~54–58 tps), with no oneDNN in the recorded graph (3 pure-SYCL phases):
  HC ~4.0–4.4 ms, GDN ~5.3 ms, MoE ~4–6 ms, attention ~2.6 ms, head ~1.0 ms,
  PLE ~0.3–1.2 ms. GDN state is fp32 (2 MiB/layer, 60 MiB total); recurrence
  core is only ~1 ms, so fp16 state is not worth rollback/quality risk.
  Persistent GDN conv+GEMV grid 128 WGs beats 64 by ~0.5% (bit-identical).
  Grouped-int4 would halve dense grouped-int8 bytes; Xe-HPG has INT4/INT2 DPAS
  datatypes, but the Q4_K source still needs nibble/scale re-quantization and a
  new kernel, and dense prefill needs int8 XMX.
* **Concurrent decode (2026-12).** qwen4exp's old `max_decode_rows=1` was a
  profile/scheduler policy, not a state-model limitation: per-row KV/state
  paths already support distinct slots/positions.  With multi-row decode
  enabled (`max_decode_rows=0`, `min_decode_batch=3`; dense M>1 uses
  `nat_gemm` padded to 16/20/24/28/32 and device PLE projections instead of
  oneDNN small-M), PC-on server aggregate tg scales 57 tok/s serialized ->
  92/140/190/204 tok/s at N=4/8/16/32; N=8 same-binary speedup 2.06x wall /
  2.49x tg.  Two rows still stay on the one-row recorded graph (35.8 vs
  34.6 ms for two graph steps).  Multi-row sparse decode past `idx_top_k`
  uses host selector/attention (correct, slower).
* **MTP adaptive KV precision (2026-12).**  MTP draft/verify memory + full
  bank can exceed device memory (e.g. explicit f32 KV at128k or 1M ctx);
  startup prewarms split head + draft before bank sizing and steps the unused
  KV pool down f32/bf16/f16 -> i8 -> i4, rebuilding pool/accounting/PC bytes
  (`PF_KV_MTP_ADAPT=0` disables).  At i4 if even draft does not fit, draft is
  freed and plain decode runs.  MTP blocks alloc prompt only and grow per
  verify cycle (`ensure_block_headroom`), fixing near-context over-reservation
  and the 64k repeat-2 block leak (`block_guard`/`pc_retire`).
* **Prefix-cache capture must keep the fast device path.** Forcing the host
  QSA prefill selector and host PLE epilogue whenever `pc_active` was set made
  128k PC-on cold prefill 1023 tok/s / 124 s vs PC-off 2726 tok/s / 46.9 s;
  every long prompt also captured 123 boundaries into 8 slots (115 state
  evictions), repeating O(depth) pool copies.  Fix: run the device selector/PLE
  during PC capture, snapshot device pools/rings asynchronously to pinned
  buffers at retained boundaries, and keep only the latest `pc_max_states` grid
  boundaries.  PC-on cold prefill is now 4k ~1680, 64k ~3219, 128k ~2715 tok/s
  (vs PC-off 1495/3205/2738 in the same cold-cell comparison; within variance
  for 64k/128k), 128k warm hit resumes 125,952 tokens in ~1.1 s wall; state
  evictions drop 115 -> 0.  PC-off is diagnostic only, never an official table
  condition.

* **PLE and memory.** Cold PLE 16-gram misses were serial mmap page faults
  (~7.8 ms/token, 30% of a cold decode step); `PF_Q4_PLE_PREAD=1` (default)
  uses `mincore` + parallel pread into host buffers then the original in-order
  cache update (cold step ~25.2 -> 18.7 ms, gen -16%; warm unchanged).
  Down int8 store fits only ~18–20 Q5/Q6 layers at 512 MiB reserve; reserve
  1800 MiB when MTP is on (`PF_Q4_MTP_MEM_RESERVE_MB`). 128k PC PP measured
  ~1.20 GB QSA/PLE checkpoint extras, KV 1231/1280 MB, host peak RSS ~7.1 GB
  at default 4 GiB engram tier.

### 4.7 Memory and resource budget

* **Full-residency banks beat streaming.**  With `policy.auto_capacity = true`
  and no `--moe-vram-mb`, the expert bank fills to each card's free memory;
  a full-residency bank uses a static identity slot map uploaded once, so
  prefill/decode skip per-chunk expert re-uploads (7 GB/chunk, `enq` 2.4 s +
  `dma` 1.4 s) and per-layer id D2H.  The 32-slot pinned upload ring handles
  misses.  At 1M the raw bank still covers all 40 layers; with the native raw gate/up
  default and `--kv-cap-mb 5184` (down from 6144) it holds all 256 experts
  (40/40 full residency) and PP auto-on, 2578 tok/s cold 4096 prefill with the
  QSA selector staged.  The u4 bank is declined there.
* **`--moe-vram-mb` is a ceiling, not a guarantee.**  The KV pool and
  activation sets are allocated before the bank is sized; `q4_alloc_banks`
  clamps each card to actually free memory (`PF_Q4_BANK_CLAMP=0` restores the
  unclamped budget for A/B).  Never plan on an over-commit; the clamp prints
  a `[q4] hot bank ... clamping` line.  `PF_Q4_BANK_RESERVE_MB` (default
  128 MiB) leaves room for the driver/primitives.
* **The fused u4 gate/up bank is capacity-gated per device.**  It needs the
  whole expert set's packed planes plus KV/QSA scratch: the 104 GiB model's
  full set needs 19–28 GiB/device and does not fit on 2×16 GB (it skips and
  logs `[moe] u4 gate/up bank ... keeping the raw routed experts`); the 35B
  packs (~5.4 + 4.8 GiB) but A770 now defaults to the native raw Q4_K/IQ4_XS
  kernels (`PF_Q4_U4BANK=1` forces the fused store for A/B).  This is
  deliberately not a profile size tier — fit depends on card count and KV pool.
* **Account bytes in the component that allocates them.**  `PF_MEM_REPORT=1`
  prints deterministic engine accounting (`dev_used_bytes_`); the Level Zero
  driver `free_memory` aspect ignores or misreports SYCL allocations and is
  not an oracle (`caps.trust_free_mem`).  The link-aware bank uses measured
  H2D, not sysfs.  Scratch/state freed at teardown must be counted and released;
  the round-9 audit released 18.8 GiB of pinned source, skipped unneeded host
  store, cut peak RSS by 3.89 GiB and fixed teardown leaks.  A stale server
  holding the cards is the usual silent OOM/`DEVICE_LOST` cause — free it
  first.

### 4.8 Precision and quality contract

* **A numeric change is judged by semantic quality and the near-tie contract,
  not token-hash equality.**  Changing reduction order, split counts, native
  DP4A order or fusion can move fp accumulation; near ties (top1−top2 logit gap
  below ~2) may flip and branch.  A confident flip (margin ≥ ~2), degraded
  meaning/coherence, or a dequantizer/CPU-oracle mismatch is a defect.  Record
  KL/`max|dlogit|` where available, run `test_decode_vs_prefill` (it classifies
  near-tie vs hard fail), and read the stream.
* **Bit-exactness is still the default where the arithmetic is integer or the
  order is preserved.**  Most shipped A770 kernel changes are bit-exact
  (reduction trees, signed DP4A, same group order); unit tests assert
  `max|diff|=0` or bit equality and `test_dev_profile` pins the profile field.
  When an order changes (Q5_K/Q6_K DP4A prefill, PLE device path, DP4A split
  sums), state the measured logit drift (e.g. 4k prefill cos 0.9937 / RMS 0.38
  vs fp32-SLM, top-1 and stream unchanged on the measured prompts) and rely on
  the near-tie oracle.
* **Rollback tests must compare state as well as tokens.**  MTP uses
  `PF_Q4_MTP_SELFTEST` (same-state plain reference) and `PF_Q4_MTP_STATECMP`
  (component-wise GDN/conv/PLE diffs) after a forced/partial reject; a test
  that only checks emitted tokens will miss stale recurrent/indexer state.
  The verify SG=16 change was accepted only because unit assertions showed
  SG16 == SG8 bit-for-bit and the model stream hash was identical at 32/128/512
  tokens.
* **Run a forced-token cross-check as well as free-running streams.**  Feed a
  fixed/teacher-forced token sequence into both the reference and the candidate
  path and compare per-step logits/ids; this localises a divergence to the
  exact step and margin (used for the deepseek41 store comparison and the MTP
  selftest).  A free-running stream can hide the first divergence behind a
  branch, while a forced stream shows whether the step was a genuine confident
  flip or a near tie.
* **KV precision is a capacity setting, not a correctness guarantee.**  Keep
  i8 for greedy extraction; i4 uses Hadamard rotation (`attn.kv_rot = 1`) and
  is for capacity (1M).  TurboQuant/QJL at 3–4 bits measured 13.5× worse than
  i8 and are not implemented.

### 4.9 Measurement discipline

The box drifts between runs and days (commonly 5–8%, up to ~13% over hours;
thermal/load state changes).  Follow these rules when claiming a number:

* **Measure with an AOT build** (`-DSYCL_INFER_AOT=ON -DSYCL_INFER_AOT_DEVICE=acm-g10`).
  A JIT binary re-lowers device images and compiles oneDNN primitives at first
  use; short runs include those costs and can differ by orders of magnitude
  (a stale JIT image measured 492 s against 1.48 s AOT for a 4-token Inkling-2
  run).  Rebuild after every kernel change; `touch` synced sources so `make`
  does not skip.
* **One process per cell, one heavy job at a time.**  A prefix-cache hit inside
  one process changes acceptance/throughput; two GPU jobs on the box can drop
  a card with `UR_RESULT_ERROR_DEVICE_LOST` that looks like a code regression.
  Use `setsid` for background servers.  Compare alternating/interleaved A/B
  pairs or same-session cells, report best-of/median and conditions (model,
  layer map, depth/prompt, KV type, `PF_*` env, build, oneDNN version, harness).
  `PF_PREFIX_CACHE=0` is the benchmark convention.
* **Know the oneDNN version.**  Numbers before oneDNN 3.13.2 (2026.1) are stale:
  3.11.4 had no XMX GEMM kernel; 3.13.2 selects `jit:xe_hp:gemm:any` and
  reaches 41–44 T-MAC/s at M=512.  The 2026.2 runtime makes `enable_profiling`
  cost ~24× per launch; `PF_QUEUE_PROF` is opt-in/off by default and a
  profiling-enabled queue is not a throughput configuration.
* **Host timers inside a recorded graph attribute the capture, not the step.**
  A phase timer callback runs only during `record_forward`; replay does not
  call it.  Use `PF_NOGRAPH=1` for a relative phase split, or check a breakdown
  against an independent total (`steps × per-step time`, device timeline
  `devspan`).
  Do not treat A/B subtraction as attribution on an in-order queue; the device
  timeline's `sum ≈ devspan` is the cross-check.
* **Do not merge diagnostics into the generated text** (e.g. `2>&1` interleaves
  timing lines and breaks byte comparison).  Keep stream hashes as a diagnostic,
  not as the sole quality gate.
* **`PF_*` switches are part of the measurement.**  Every quoted number must
  name the env switches that select its kernel variant, because defaults and
  profile fields decide between materially different paths.  Conversely, a
  hardware constant measured on A770 belongs in the device profile, not in a
  source literal or a generic-file `if (model == ...)`.

### 4.11 Register spills and selective GRF-256 kernels (qwen4exp, 2026-12-28)

IGC reports spills through shader dumps, not a normal build log: compile embedded CL
kernels with `ocloc compile -device acm-g10` under `IGC_ShaderDumpEnable=1
IGC_DumpToCustomDir=...`, and SYCL AOT kernels by compiling each TU with
`-fsycl-targets=spir64_gen` and linking with `-Xs "-device acm-g10"` plus the same dump
env.  A TU can emit several `.progbin` images; disassemble all of them and match
`dis/.text.*.asm` to the dump header.  `//.spill size N` in the final image header is the
per-thread scratch footprint in bytes (`numGRF=128` for all SYCL kernels by default);
the `ocloc` warning `spilled around Y` equals `N/32` and is not emitted for every
spilling kernel or may describe a rejected retry.  Dynamic-indexed local arrays count
as scratch too; check `spilled -> Scratch` declarations before assuming pure RA spill.

Audit inventory (qwen4exp-relevant TUs, 2026-12-28, all 128-GRF unless noted):
`q4_ple` 0/22, `attn_xmx` 0/16, `moe_tiled` 0/19, `moe_q6_dp4a` 0/6,
`moe_batch` 0/4, `moe_dpas` 0/10, `rmsnorm`/`embed`/`mtp`/`conv`/`gated_norm`/`copy_row`
0; `moe_dpas_ocl` CL 0 at 256-GRF (128-GRF mt4 would spill 112/16 B); `attn_dpas_f16`
CL `gemm_f16_dpas` 64 B, `qsa_i4_dpas`/`qsa_i4_dense_dpas` CL 0 B at 128-GRF; `moe_grp_u4` 4/19 max 256 B; `moe_q5_dp4a` 2/6 max 128 B;
raw gate/up (`moe_dpas_raw4_ocl.cl`, 12 zebins): Q4_K MT2/NT4 256-GRF 0 B, Q4_K MT4/NT4 14048 B (rejected), IQ4_XS MT4/NT4 256-GRF 0 B, IQ4_XS MT4/NT2 128-GRF 1504 B (occupancy win, kept default); raw decode `moe_raw_gemv` 0 B at 1024 threads after streaming dp4a words (was 126 B IQ4_XS);
`dense_ocl.cl` wide 0/17 and wide-tail 0/17 at 256-GRF (all `//.spill size` absent,
no `spilled -> Scratch`); compact `dense_k5_gemm_sb` 64 B at 128-GRF (2×32B vectors,
4 scratch send/fill ops in the group loop; 0 B at 256-GRF but throughput drops
13.4→~9.0 T-MAC/s from 8→4 warps/EU, so 128-GRF is the measured best default);
`q4exp` 21/74 max 8512 B (`hc_down_quant_rows_impl<9>`, MTP-verify multi-row; default
decode HC kernels `hc_combine_norm_quant` etc. are spill-free or small); `qsa` 6/47 max
2368 B (`qsa_indexer_batch_gemm`, direct int8 V2 1312-1760 B, direct f16 288-544 B,
i4 HPT2/DPAS add two template kernels; DPAS itself is the CL module);
`attn_dpas_f16` SYCL `softmax_pack_impl<8/16/32,false>` 4064-4288 B; `qk_norm_rope`
25/26 max 6240 B on 21 KV variants; `gdn` 86/94 max 12000 B (default prefill
`gdn_row_kernel<8>` 6784 B; default decode `gdn_f4_shared_kernel<1,8,true,true,2>`
128 B); `q4_mixer` 8/15 max 1408 B; `q4_verify` 42/86 max 3840 B (MTP verify);
`moe` grouped prefill 69/387 max 13984 B (`moe_grp_impl<13u,...>`, Q5_K);
`gemv` 675/685 max 10336 B (`gemv_multi_kernel` TB=8 fallback, not the recorded
decode path); `w4_gemv` default max 3488 B (opt-in `w4_gemm_tn` 42848 B);
`dp4a_gemm` is generic backend, no qwen4exp call site.  `raw_q6_mt8` CL remains
544 B at 256-GRF.

**Applied:** `si::grf_kernel_sg32<Fn>` in `src/backend/gpu/kernels/kernel_utils.h`
passes compile-time kernel properties `grf_size<256>` + `sub_group_size<32>` to the
kernel functor.  It wraps the three hot QSA/attention lambdas: `qsa_direct_impl`
(all f16/i8/i4/V2/QDP4A variants, 288-1760 B), `qsa_indexer_batch_gemm` (2368 B) and
`softmax_pack_impl<8/16/32,false>` (4064-4288 B).  The separate i4 DPAS OpenCL
kernel stays at default 128-GRF (see the i4 direct-attention bullet above; 3.15
vs 5.48 ms at 256-GRF on the 320-row prefill wave).  All become spill-free (0 B;
no IGC spill warnings), generated tokens are identical, and paired same-session A/B
on the final build gives: 4k decode 50.06-50.15 -> 50.62-51.12 tok/s (+1.2-2.0%),
16k cold prefill 3298.9 -> 3755.0 (+13.8%), 128k cold prefill 2466.8 -> 3088.3
(+25.0%) and 128k warm tg 47.94 -> 48.52 (+1.2%); 512 and 4k prefill unchanged
within noise (current cells in `docs/PERFORMANCE.md` §5).

Validation: `test_kernel_units_moe_qsa` (qsa_direct incl. i4 HPT2/DPAS/indexer/softmax pack) and
`test_kernel_units_attn2` pass; `test_q4_pp`, `test_sched`, `test_decode_vs_prefill`
(8/8) pass on 35B; `test_q4_concurrent` 8/17-row phases pass at max-slots 32 (its 32-row
near-tie margin 2.348 at 16 down-i8 layers is identical on the clean HEAD baseline, see
`PERFORMANCE.md` §5.2).

**Explored and not enabled:** `qk_norm_rope` at 256-GRF cuts 6240 -> 544-800 B but is
end-to-end neutral (its spills are mostly cold-branch/array scratch, and occupancy
halves); `gdn_row_kernel<8>` at 256-GRF clears 6784 -> 0 B but prefill is neutral.
Persistent grids must keep their 128-GRF residency assumptions (`gdn_conv_persist_wgs`
128 WGs); a global `-cl-intel-256-GRF-per-thread` flag is not used because it halves
warps/EU for every kernel (A770 8 -> 4 warps/EU at 256-GRF).  The 256-GRF property
only pays where per-thread scratch was on a hot path large enough to dominate.
Dense block GEMMs are split per module instead of flipping the whole binary: wide
256-GRF kernels are spill-free with MT8×NT2 (or s8 MT4×NT4) accumulators, while the
128-GRF compact Q5 shared-B kernel (64B spill) is 1.5× faster than its spill-free
256-GRF form (13.4 vs 9.0 T-MAC/s at M=512) because 8 warps/EU hide the A-load and
shared-B latency; 256-GRF remains the measured choice for every other block type.

---

## 5. Rejected / dead-end patterns (quick list)

Full measurements and reasons are in [PERFORMANCE.md](../PERFORMANCE.md) and the
history archive; do not re-try without a new measurement that changes the
conditions.

* **Hand-written ESIMD DPAS GEMM** — 37× slower than DP4A in a real GEMM;
  ESIMD DPAS 0.18–0.21 T-MAC/s.  Use oneDNN int8 (XMX) for large dense
  matmuls.  OpenCL `intel_sub_group_i8_i8_matrix_mad_k32` DPAS is the shipped
  grouped u4/cb4 expert path on A770 (`moe.dpas_ocl=1`); ESIMD remains off
  (`moe.dpas_expert=0`).
* **One GEMM/dispatch per expert** — dispatch overhead exceeds the layer's
  compute.  Group over pairs/experts in one kernel.
* **Fusing gate+up per warp** — register spills; **~25% slower verify**.
* **Transposing weights** — 2.6× worse and +18 GiB; transposed superblock layout
  hit `DEVICE_LOST` at setup.
* **Persistent work-stealing** — exact but ~3% slower; pair-tiling >8 loses.
* **row_gemv (warp-per-row) on A770** — a Xe2 shape; **~1.7× slower verify**.
* **Sharing K/V loads across query heads in decode attention** — ~5× slower;
  unrolling the key loop or widening a lane to 16 dims spills registers;
  `PF_ATTN_STREAM=1` is a data race, not a speedup.
* **Decode-only tweaks applied broadly** — SB128 on prefill/down regresses, and
  its benefit is only on the all-raw decode path; Q5/Q6 DP4A fusion BN128
  regresses; `PF_MOE_GRP_BN=128` loses to 64.
* **QSA pooled main K/V** — lost request facts (0–2/7 vs 6/7); the main KV
  must stay exact per token.
* **Cooperative HC/GDN mega-kernels** — bit-identical and fewer launches, but
  grid-barrier cost makes them neutral/slower on this card; leave the GDN
  mega-kernel off.
* **Pinned residual D2H capture** — **~2.9× slower capture** at 4k; rejected.
* **2-bit draft/head, candidate-restricted heads, merging commit/rollback
  barriers** — measured losses in MTP; do not retry.
* **Vision M-bucket padding** — bit-exact but regresses end-to-end; delay/memory
  tradeoffs are documented in the vision history.
* **oneDNN expansion cache on 27B/2x A770** — additional per-card weight bytes
  exceed free memory and trigger `DEVICE_LOST`; keep off.
* **2-card single-sequence overlap** — structurally prevented by the layer
  chain; use the scheduler for concurrent sequences, not hacks around the
  residual dependency.

---

## 6. Practical checklist for new A770 kernels / tuning

1. **Resolve the card through the profile, not literals.**
   * Use `si::dev::for_queue(q)` (or the per-queue profile accessor) in every
     launcher; never `active()` / `wg_clamped()` inside a kernel/launcher —
     `--layer-map` may mix devices and querying the device can cost ms.
   * Hardware facts (`compute_units`, `max_work_group_size`, `local_mem_size`,
     `sub_group8`, `has_dpas`) live in `hw.*`; tuned shapes/thresholds live in
     `shape.*`, `attn.*`, `moe.*`, `decode.*`, `wt.*`, `occ`, `slm`, `split`;
     capabilities are `caps.*`.
   * Work-group widths that vary by card must be template parameters; clamp
     against the device limit (`wg_clamped_for_queue`) and fall back to the
     512-thread form on Iris Xe/Arc 140V where needed.  An uncached profile or
     device query in a launcher is a real cost (a uncached `get_devices()` was
     3.2 ms/call; an UNCACHED env/profile read in `rmsnorm` cost 210 ms in a
     verify).
   * `profile_int` folds env `0` into "unset"; a field whose `0` is a real value
     (`moe.cfg_dec`, `vfy_*_nc`) must read the raw env with a `-1` sentinel.
2. **Check occupancy before writing code.**
   * Compute resident warps = WGs × threads/32 against the card's warp model
     and the **8-warps/EU ceiling**; the profile stores measured
     `occ.warps_per_eu_x2 = 15` (7.5 effective).  Above the cliff, adding warps
     loses.
   * Prefer 1024-thread WGs only when the shape has enough independent rows/
     columns to fill 4096 warps; verify on a decode-shaped and a prefill-shaped
     cell.
   * Persistent grids must fit the resident set; grid barriers need all WGs
     co-resident (A770 32×1024 HC grid; ≤~128 WGs for a device barrier).  If
     unmeasured, gate the path off and keep the multi-launch fallback.
3. **Respect SLM, registers and boundaries.**
   * The hardware limit is 64 KiB/WG; the engine's budget is 48 KiB
     (`slm.budget_bytes`), with exact fit checks (e.g. `nat_gemm` APAD 32/48,
     `w4` rows/WG 8/16/32, MTP verify SLM paths).  Do not assume the whole 64 KiB.
   * Keep accumulator/register pressure under the 128-register pressure point;
     vector lanes wider than 16 dims or extra preload often spill (measured). For a
     hot kernel whose spill cannot be removed at 128-GRF, test the compile-time
     `grf_size<256>` property selectively (see §4.11 for the QSA/softmax win and
     the `qk_norm_rope`/`gdn_row` neutral cases); check persistent-grid occupancy
     before applying it.
   * Handle tails, partial tiles, inactive rows/slots and partial work-groups
     with fixed seeds; a tail bug in a wide kernel can be invisible on aligned
     shapes.
4. **Get load width and alignment right.**
   * Prefer native 0.625/0.75 B/w stores and 128-byte superblock loads where
     the card profile enables them; check that each row starts at the required
     alignment (Q6_K 210-byte blocks are 2-byte aligned — assemble from 2-byte
     loads, never assume-aligned `uint4`).
   * Per-32-group scales must be staged in the lane order the dot consumes;
     hoist conversions out of M loops; test both scalar-coalesced and vector
     loads on the real stride.
   * For decode, choose the M=1/M=2 decode tile; never use the M=8 prefill tile
     for 1–2 rows.
5. **Decide fusion with measurement.**
   * Fuse only when it removes a launch, a D2H/H2D copy or redundant
     activation quantization without lowering occupancy or adding a grid
     barrier.  Prefer loop-level/launch-level fusions inside one WG; keep the
     old two-launch path behind a `PF_*` A/B until proven.
   * Verify arithmetic order: bit-exact where integer, or document the fp
     order change and run the near-tie oracle.
6. **Respect graph capture rules.**
   * No host callbacks, host loops or host `step_info` dereferences on the
     recorded path.  Carry per-step state through host-USM `step_info` or a
     graph H2D copy node.  No oneDNN matmul in the graph; n_rows must be 1 for
     the recorded decode path.  Wait input copies before replay; re-record when
     capacity/regime/slot changes.
7. **Precision and test gates.**
   * Add a model-free unit test for every kernel entry point and a row in
     `ci/kernel_test_map.txt`; run `python3 ci/check_kernel_coverage.py`.
   * Pin the new profile defaults in `test_dev_profile` and, if a profile
     capability changed, `test_model_profile`/`test_arch_ops`; keep
     `ci/check_arch_boundaries.py` clean.
   * Run the mandatory model tests touched by the change (`test_gpu_stages`,
     `test_gpu_vs_ref` where applicable, `test_forward`,
     `test_decode_vs_prefill`, `test_sched`; for MTP/DFlash2/Inkling use
     `test_spec`/`test_inkling2_spec` with the margin oracle).  The single
     decisive test for any single-token change is `test_decode_vs_prefill`.
   * Use an AOT build; A/B with one process per cell; state the `PF_*` env and
     conditions; check stream hashes, selftest/statecmp, and (for speculative
     paths) the margin oracle.
8. **Check memory accounting.**  Count allocations in `dev_used_bytes_`/the
   engine's own report, free them in order at teardown, and do not rely on the
   driver's free-memory query.  Leave headroom for driver/primitives (default
   128 MiB reserve); remember that `--moe-vram-mb` is clamped to actual free.

---

## 7. References / further reading

* **External:** Chips and Cheese, "Microbenchmarking Intel's Arc A770",
  Chester Lam and George Cozma, 2022-10-20,
  <https://chipsandcheese.com/p/microbenchmarking-intels-arc-a770>.
  Used for: 32 Xe Cores / 512 EUs / 4096 FP32 lanes, Xe Core 16 EUs in 8 pairs
  sharing Send ports with round-robin L1 arbitration, 8 threads/EU, ≥192 KiB
  L1 / 16 MiB L2, 256-bit GDDR6, high VRAM and execution latency, single-WG
  low bandwidth and high-occupancy requirement, no FP64, Xe-HPG matrix units.
* **In-repo hardware/profile:** [`src/device/profiles/arc_a770.cpp`](../../src/device/profiles/arc_a770.cpp),
  [`src/device/device_profile.h`](../../src/device/device_profile.h),
  [`docs/architecture.md`](../architecture.md),
  [`docs/design/03-kernels.md`](../design/03-kernels.md).
* **Measurements and model path:**
  [`docs/PERFORMANCE.md`](../PERFORMANCE.md) (current tables and conditions) and the history archives,
  [`docs/design/18-qwen4exp.md`](../design/18-qwen4exp.md),
  [`docs/design/23-deepseek41.md`](../design/23-deepseek41.md),
  [`docs/design/12-build-and-testing.md`](../design/12-build-and-testing.md).
* **Project rules / development guide:** [`AGENTS.md`](../../AGENTS.md)
  (conventions, environment variables, invariants, mandatory tests and the
  "How to measure here" rules).
* **History archive (current narrative stays current-state only):**
  [`docs/history/qwen4exp-performance.md`](../history/qwen4exp-performance.md)
  and [`docs/history/qwen4exp-design.md`](../history/qwen4exp-design.md).
