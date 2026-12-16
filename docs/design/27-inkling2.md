# Inkling-2-Mini (`inkling2_loop`)

Inkling-2-Mini is a 24-physical-layer, 128-expert MoE transformer whose middle
12 layers run **three times**.  It has no RoPE: positions are carried by a
learned relative-position bias table and, on the five full-attention visits, by
a per-query log-scale multiplier.  The forward is model-owned (the deepseek41
shape, not the generic `seg_plan`): it walks **48 visits**, each with its own KV
ring and short-convolution state, mixes the attention-residual depth blocks, and
owns its prefix cache.

## Facts (from `Inkling-2-Mini-UD-Q4_K_M.gguf`)

| | |
|---|---|
| key | `inkling2_loop` |
| physical layers | 24; loop core `[6,18)` × 3 → **48 visits/slots** |
| width | n_embd 2304, 24 query / 8 KV heads × 128, no RoPE |
| FFN | 128 experts top-8, ff 1152, SiTU (`beta=4`, `linear_beta=25`), sigmoid router, bias on selection only, weights normalised then ×8 |
| attention | 5 SWA visits (window 1024) + full visits; learned relative bias extent 1024 × 16, Q/K/R L2 clip, per-query/head sink, log-scale `1+0.1·log(max(1,(pos+1)/8192))` |
| depth | attention-residual block 6 with learned per-layer queries (1 for SWA, 3 for full), output query |
| conv | causal depthwise short conv, kernel 4, on K, V, attn-out, ffn-out; input-dependent taps on full layers |
| loop | four low-rank controllers (`q,k,v,ffn`) gate each repeated visit from the previous pass's depth blocks + output |
| vocab | 201024 padded / 200058 real, GPT-4o tokenizer (`pre=inkling2`) |
| output | final logit softcap 30 |

Weights: dense tensors Q8_0/F32/BF16; experts **NVFP4** (ggml type 40, four
E4M3 sub-block scales + a per-expert F32 `.scale`) on layers 0-19, Q5_K gate/up
and Q8_0 down on layers 20-23.

## Files

| file | role |
|---|---|
| `src/model/arch/inkling2/{hparams,tensors,accessors,load,profile}.cpp` | loader, tensor views, visit map, profile |
| `src/backend/gpu/kernels/inkling2.cpp` | NVFP4/Q8 expert GEMV, sigmoid router, SiTU, Q/K/R clip + V norm, short conv, relative-bias/sink attention, depth mix, controller, elementwise/reduce |
| `src/engine/arch/inkling2/forward_host.cpp` | CPU oracle (full math, same visit order) |
| `src/engine/arch/inkling2/forward_gpu.cpp` | GPU forward, owned f16 KV rings + conv state, per-visit device ownership |
| `src/engine/arch/inkling2/runtime.cpp` | arch_ops row: owns KV pool and request path |

The model profile sets `fwd=inkling2`, `vision=inkling2v`, `prefill=whole_prompt`,
`max_decode_rows=1`, `prefix_cache=true`, `auto_layer_map=true`, `sin_w8=false`,
`dnnl_int8=false`.  `--layer-map 0-11:gpu.0,12-23:gpu.1` places the prelude and
early core on card 0 and the rest of the core + postlude on card 1; every logical
visit's KV/conv state lives with the physical layer that owns it, so no weight is
replicated.  The residual stream and depth blocks are **device-resident per
card** and moved through pinned host staging on the ~8 layer-map switches per
chunk.  They were originally host USM (the queues share one context, so no
handoff copy was needed), but that made every elementwise/mix/norm pay a host
read - measured 17x a local device read, and `mix` alone 19% of a chunk.  A peer
card's device memory reads at ~0.2 GB/s and shared USM does not migrate, so
per-card copies are the only fast option.  A queue `memcpy` between two host USM
pointers fails with `OUT_OF_DEVICE_MEMORY`; the handoff stages device->pinned
host->device explicitly.

## Build / run

```bash
source /opt/intel/oneapi/setvars.sh
cmake -S . -B build -DDNNL_ROOT=/opt/intel/oneapi/dnnl/2026.1
cmake --build build -j8
./build/sycl-infer --model /path/to/Inkling-2-Mini-UD-Q4_K_M.gguf \
  --device gpu --layer-map 0-11:gpu.0,12-23:gpu.1 --ctx 8192 --max-slots 1 serve
```

CPU: `--device cpu` (the host oracle; no layer map).  The test machine has the
four GGUFs under a model directory such as `/path/to/Inkling-2-Mini/` on the bench host.

## Prefix cache

`PF_PREFIX_CACHE` (default on) drives an architecture-owned exact-prefix
snapshot.  The KV rings are stored as f16 and the conv history as f32; a prompt
that extends the cached token list resumes after the longest common prefix, and a
fully cached prompt reuses the cached final logits.  The first request warms it;
the next reports `prompt_cache_hit_tokens` in the OpenAI usage block.  The budget
is 1 GiB per snapshot (a 32k-context seed is ~0.85 GiB; deeper seeds are not
cached).

## Multimodal

`mmproj-BF16.gguf` is a `clip.projector_type = inkling2v` tower: 23 blocks,
1024-wide, 16×64 heads, patch 20, image 640 (32×32 learned position grid),
spatial merge 2, projection 2304.  The structural chat renderer emits
`<|content_image|><|unused_200054|>`; the second token is the mm pad row.  The
tower is implemented in `src/mm/vision.cpp` with CPU and GPU paths; image rows
enter the text forward through `mm_prompt::img_row` and use linear positions
(the text model has no M-RoPE).

## DSpark

The separate `dspark-Inkling-2-Mini-Q8_0.gguf` is a 3-layer DFlash backbone with
a markov head and target-feature context injection.  The trunk already has the
visit points its `dflash.target_layers` names, and the markov/context head is
**wired end to end**: `model_profile.spec.dflash` is true, the arch owns the
drafter (`arch_ops::draft_setup`), the model-owned forward captures the taps and
runs the draft/verify/rollback loop.  Do not treat the drafter GGUF as a generic
DFlash2 file — it needs `attn_k_ctx`/`attn_v_ctx`, `ctx_mix`/`ctx_norm`,
`markov_w1/w2`, `joint_proj` and per-position `mask_embd`.

**What is implemented** (a non-regressing checkpoint; plain Inkling-2 decode and
the CLI golden are byte-identical, `test_inkling2_batch` unchanged):

* **Loader** (`src/model/dflash.cpp`): a DSpark GGUF is detected by `markov_w1`
  (`hp.is_dspark`) and every tensor bound — `markov_w1`/`markov_w2` (`[R,
  n_vocab]`, R=256), `markov_w2.bias`, `joint_proj` (`[2R+2E, 3R]`, 5120×768)
  and its bias, `markov_ctx_mix`/`markov_ctx_norm`, `mask_embd`
  (`[n_embd, block_size-1]`), `token_embd_norm`, and per layer `ctx_mix`,
  `ctx_norm`, `attn_k_ctx_norm`, `attn_k_ctx`, `attn_v_ctx`.  `fc` and the
  mask-token id are *not* required (DSpark has neither), and `is_dflash2` stays
  false (no selector tensors).  `dflash_model::probe_variant` reports the variant
  from the header alone so the engine prints `[dspark] <model>: <reason>`.
* **Kernels** (`src/backend/gpu/kernels/dspark.cpp`, model-free unit test
  `test_dspark_kernels`): `dspark_block_input_launch` (row 0 = `tok_norm`-ed
  anchor embedding, rows 1.. = `mask_embd`, never a mask token id),
  `dspark_ctx_mix_launch` (weighted sum with softmax already folded in),
  `dspark_pack_joint_launch`, `dspark_rnn_state_launch` (gate/cand/state + tanh
  markov) and `dspark_logit_fold_launch` (base+bias+w2_bias, softcap AFTER bias,
  optional argmax).  The two GEMMs (`joint_proj`, `markov_w2`) and the
  `markov_w1[prev]` gather go through the shared `df_gemm`/embedding path.

**The drafter runs end to end and is opt-in.**  Supplying
`--spec-type dflash2 --spec-draft-model dspark-*.gguf --spec-draft-n-max 3` makes
the target capture its four hidden taps, the drafter inject them through its
per-layer ctx mix into a private KV ring, one block forward propose candidates,
and a batched target verify accept the greedy-matching prefix (then roll back the
target conv state).  Measured **1.22x** decode (179 -> 147 ms/token); the stream
is greedy-equivalent in intent, not byte-identical (batched vs single-row GEMM
summation order), and on the prompts checked the diverged continuations are
coherent and on-topic - the same contract MTP and DFlash2 record.  That contract
is mechanical now: the engine records the target's own top1-top2 margin at every
emitted token and `test_inkling2_spec` judges the run with the margin oracle
(`tests/engine/spec_oracle.h`) - a difference is a defect only when the target
was confident at that step.  Deep draft
positions are weak (the 4th/5th candidate never accepted at 1024-token chunks),
so n_max 3 is the sweet spot.  Fixes landed while wiring it: a use-after-move of
the drafter model, the output-tap capture on the wrong device partition, the
anchor embedding fetched through a cross-partition `wptr`, a dropped `tok =
bonus`, and a conv-snapshot sized to `kMaxB` rows per visit.  The remaining
quality lever is the mask rows' ctx feature construction (see
docs/PERFORMANCE.md 11.5).

## Measured

The current numbers are in `docs/PERFORMANCE.md` §12: 2× A770 AOT Release,
**4500-token prefill 11.0 s (408 tok/s)**, **174 ms/token decode**, and **2.6x**
aggregate throughput on four concurrent rows.  `PF_INK_TIME=1` prints the phase
breakdown (it waits the queues at each boundary); `PF_INK_DBG=1` prints
per-layer residuals and the head row-0 CPU/GPU check.  The DSpark drafter is
wired (§DSpark) and needs the drafter GGUF to be supplied; without it the
stream and the decode time are unchanged.

## Environment

* `PF_INK_GPU` — `0` forces the host oracle even when the layer map is all-GPU.
* `PF_INK_DBG` — per-layer residuals, upload checks and the head row-0 comparison.
* `PF_INK_TIME` — per-phase timing (it waits the queues at each boundary, so use
  it as an attribution tool, not as a throughput measurement).
* `PF_INK_CHUNK` — prefill chunk width (the `kInkT` constant, currently 1024,
  32-rounded; dense GEMVs are sub-chunked internally).  A 1024 chunk is worth
  ~5% on a 4.8k prompt because the expert weights are streamed once per layer
  per chunk; the prompt tail below 32 goes token-at-a-time.
* `PF_INK_XMX_KEYS` — cap on the XMX attention key range (32-rounded, <= 8192).
  The scratch (`xqk`/`xsc`, `M = 3*T*n_kv`) costs ~780 B per key per card, so
  this is the attention path's only real VRAM knob.  Default covers `max_seq`
  (deep full-attention visits are worth ~11% of a 4.8k prefill); set it to the
  sliding window (1024+chunk-1) on a host that cannot spare the ~630 MB, which
  pushes deeper full-attention visits back to the scalar kernel.
* `PF_INK_ATTN_XMX` — oneDNN int8 QK/PV prefill attention (`head_dim=128`,
  custom relative-bias/sink softmax) in `kernels/inkling2_attn.cpp`, using the
  dimension-parameterized `dnnl_gemm::attn_qk_dim` / `attn_pv_dim`. Its unit
  probe (`test_inkling2_xmx_units`) matches the scalar kernel to `max|d|` 1.3e-3
  on `max|s|` 0.296. Default on above the `PF_INK_ATTN_XMX_MIN` key threshold
  (default 256); below that the scalar kernel is faster. The non-blocking path
  rounds the key width to 256 and covers up to 8192 keys per visit.
  `PF_INK_ATTN_XMX=0` disables it.
* `PF_DSPARK_STEP` — diagnostic: per speculative cycle prints the anchor position,
  accepted-candidate count, bonus token and the running acceptance rate
  (`acc_rate`).  The acceptance is the whole story for DSpark speed; a low rate
  (single digits) means the drafter's injected context is not reaching its
  block attention, not that the verify is wrong.

* `PF_INK_NO_DGEMM` — diagnostic: disable the dense oneDNN int8 GEMM path so the
  forward falls back to GEMV.  Bisects "wrong logit in the dense projections"
  from the expert/attention paths.
* `PF_INK_DUMP_IP=<phys>` — diagnostic: dump the residual-stream statistics after
  physical layer `<phys>` (dense/attention/expert/FFN checkpoints).  The general
  form of `PF_INK_TRACE` for one layer; a device wait, so it moves the schedule.
* `PF_INK_SERIAL` — diagnostic: `q.wait()` after each core layer and before the
  host `tau` consumer.  Serialising the in-order queue hides a missing sync and
  converts an intermittent wrong logit into a stable one, which is how the
  batch-decode contamination was localised; never a timing mode.
* `PF_INK_TRACE` — per-phase residual-stream fingerprint (sum of squares after
  embed/prelude/each pass/post).  A model-owned forward with a shared activation
  stream has no cheap per-layer oracle; this is the bisection probe for a wrong
  logit (it forces a device wait per phase, so it changes the schedule - use it
  to localise, not to time).

* `PF_INK_EXPERT_U4` — native u4 expert bank + grouped u4 prefill / u4 GEMV
  decode; **default on** (the faster path). `0` restores the scalar/CSR experts. The hang was `moe_actq_launch` (its subgroup-maximum reduction hangs
  IGC on the A770); the engine's `act_quant_grp_run` replaces it. The down bank
  uses the `single=true` layout (fused gate/up needs `2*vb`). With the oneDNN
  int8 dense GEMM, the fused controller and the XMX attention path this is the
  default: 4500-token prefill 11.0 s (408 tok/s), decode 174 ms/token,
  2.6x aggregate on 4 concurrent rows.  `0` restores the scalar/CSR experts.
  The current measured table is in `docs/PERFORMANCE.md` §12.

## Where the time goes vs qwen35moe

Inkling-2-Mini is a 24-layer (48-visit), 128-expert top-8, 2304-wide model, yet
its **decode is slower than the 104 GiB qwen4exp** (174 ms/token against 88) and
its prefill is ~418 tok/s against the 35B A3B's 929-2136 tok/s.  The gap is not
the kernel arithmetic (both use the same `moe_grp_u4_launch`, and inkling2's is
at the same ~10 T-MAC/s); it is the **per-visit cross-device synchronisation**.

The 35B / 27B forwards are model-owned only in name: they build one
`record_forward` per contiguous device run (`split_md_phases`), replay the
whole device-0 segment as one command graph, then the device-1 segment, and
`sync_all()` only between segments and at step boundaries.  A 40-layer forward
therefore pays **2-3 host synchronisations per token**.

Inkling-2's `run_layer` calls `wait_switch(s, dev)` **before every layer that
changes card**, and `wait_switch` does `qf.wait()` + a host-staged copy + a
second queue's copies.  The visit order alternates gpu0/gpu1 inside every core
pass (phys 6-11 then 12-17, three times), so a decode token pays **~7-8 full
host synchronisations**, and each one drains both an in-order queue and its
pending oneDNN work.  Measured: decode phase split is embed 19 + prelude 5 +
pass0 25 + pass1 57 + pass2 56 + post 5 + output 2.5 ms ~= 170 ms; the
non-pass0 passes are 2x pass0 because they add the cross-pass controller *and*
two more card switches.

Concrete differences that matter, in order of cost:

1. **Per-layer card switch vs per-segment graph.**  `wait_switch`'s host drain
   is the single largest structural difference.  The engine avoids it by
   splitting the layer loop into contiguous device runs and replaying each run
   as one graph.  Inkling-2 cannot do that today because its visit order
   interleaves the cards within a pass.
2. **`embed_launch` uses a fixed `kMaxB*kMaxT*n_sb*256` grid** (2.4M work-items)
   even at T=1, because the row count is device-side state for graph capture.
   Measured, this is *not* a decode cost: a host-known-count variant
   (`embed_launch_hostn`) gave a byte-identical 42.73 vs 42.74 s at N=240, so
   the `[inktime] embed ~19 ms` line is the phase timer attributing the
   preceding queue drain, not the kernel.  Reverted; the fixed grid stays.
3. **Single-sequence only (`max_decode_rows = 1`).**  The 35B batches up to 8
   rows in one `decode_batch`, so its per-token GEMMs are amortised over 8
   requests; inkling2 hands the whole request to its own forward and the
   scheduler's batch path never runs.  Its KV ring is `[visit][cap]` with no
   slot axis and the conv state is one per visit, so batching needs a slot
   dimension on both.
4. **The controller runs once per core layer per pass** (3 passes x 16 layers =
   48 controller invocations per chunk, 5 per decode token), where the 35B has
   no cross-pass controller at all.  It is now fused (1.35 s -> 1.11 s at 4.8k)
   but it is still the reason pass1/pass2 are 2x pass0 in a decode step.

The kernel arithmetic itself is not the problem: the expert GEMM, XMX attention
and dense oneDNN GEMM all match the 35B's per-MAC rates.  The work item is the
synchronisation model (batch + fewer switches), which is what `max_decode_rows
> 1` and a per-slot KV/conv layout unlock.

## Batched decode (enabled)

Inkling-2 now serves text through the engine scheduler and batches decode,
matching the 35B's model.  What this required:

* **Per-slot KV/conv.**  `VisitBuf` is `[slot][cap]` (`k_of/v_of/conv_of`),
  sized by `state_slots()`.
* **Per-row batch kernels.**  `ink_kv_store_batch_launch` (bit-exact unit test)
  and `ink_attn_batch_launch` (`max|d|` 4.2e-7) take per-row `pos[]`/`slot[]` and
  a KV stride; the bulk dense/expert GEMMs run once for all rows.
* **Model-owned hooks.**  `inkling2_prefill_text` (prefill a slot),
  `inkling2_gpu_decode_batch` (n rows, per-row logits into `d_logits[row*vocab]`)
  and `inkling2_slot_zero`; wired into `arch_ops` and the registry.
* **Block-id-only pool.**  The scheduler hands out one KV block id per sequence
  per chunk, but Inkling-2 never reads the paged pool (it has per-visit rings).
  `kv_setup` now, for a `owns_kv_pool` model that also has a `decode_batch`,
  sizes the *id space* to `max_slots * blocks_per_seq` while committing the real
  pool at one block (`kv_bookkeeping_only`).  Without this, `alloc_block()`
  returned only block 0 and the scheduler could admit just one sequence.
* **Registry.**  `owns_request_path = false` and `policy.max_decode_rows = 4`.
  Multimodal requests are unaffected: the chat handler runs `run_mm_choice`
  (the direct `generate_mm` path) before the direct-vs-scheduler decision.

Correctness: a single request through the scheduler (`/v1/completions`, greedy)
is **byte-identical** to the CLI golden `\n\nThe quick brown fox jumps over the
lazy dog`, i.e. `prefill_text` + `decode_batch(n=1)` equals the model's own
`generate`.  Concurrent rows are *near*-greedy, not byte-identical to a
single-row run: batched and single-row GEMMs sum in a different order, and a
sequence that is admitted after another has already taken one decode step runs
at a different position, so a greedy near-tie can branch differently.  This is
the same contract the engine documents for qwen4exp's 2-row batch ("correct but
0.85x"): compare batch cells by throughput, not by asserting token equality
across rows of different batch size.

Measured (AOT, 2x A770, default 4 slots): four concurrent 100-token greedy
requests take 26.4 s (15.2 tok/s aggregate) against 17.2 s for one alone
(5.8 tok/s) - **2.6x** aggregate throughput.  The gain is sub-linear because each row selects its own top-8 of
128 experts, so the expert weight read grows with the number of *distinct*
experts across rows; the dense/attention/controller GEMMs are what amortise.

**Verification.**  `tests/engine/test_inkling2_batch` primes the same prompt into
slots 0 and 1, then decodes the same teacher-forced stream two ways (one row per
`decode_batch`, then two rows) and compares each row's logits to its
single-row baseline.  Gate: finite, KL mean < 5e-3, max|dlogit| < 2, top-1 and
greedy agreement within one near-tie step per row (batched vs single GEMMs sum
in a different order, so this is `near`-equal, not byte-equal - the same
contract as the engine's qwen4exp 2-row batch).  Measured **1.70x** (2 rows,
210 ms/step against 360 ms for two single-row steps).

A re-run of the same forward does not reproduce its logits bit-for-bit
(`max|dlogit|` ~1.0-1.3 at the same positions), including across two processes
whose *generated text* is nevertheless identical (md5) and whose argmax is always
the same.  Two slots prefilling the same prompt are bit-identical to each other,
so this is not cross-slot interference; it is the parallel float reduction in
the int8 GEMM / expert kernels - the same non-associativity the engine documents
for batch vs single-row ("near-greedy, not byte-identical").  It only matters
for a byte-equality oracle, not for greedy output: `test_inkling2_batch`
therefore gates on finite + KL < 5e-3 + bounded `max|dlogit|` + top-1 and greedy
agreement to within one near-tie step per row, and the CLI 40-token greedy
stream is stable across runs.

**Memory.**  The per-visit KV ring is `state_slots() * cap * kv_dim * 2` per
visit, and `state_slots()` is `min(max_slots, kMaxB)`, not `max_decode_rows`.
`inkling2_setup` therefore calls `engine::cap_state_slots(4)` before allocating
the visit rings: decode can never exceed `max_decode_rows` (4) rows, so the
slot axis - and the scheduler's admission - is capped to it.  Without that cap a
default `serve` reserved 16 slots' worth of visit KV and `ctx 8192` died with
`DEVICE_LOST` on a card already holding the u4 expert banks; capped, `ctx 16384`
runs and a 4.8k prefill is unchanged at ~11.1 s.  `--max-slots N` with N < 4
still lowers it further.  Raising the cap is a deliberate memory trade (visit
KV is ~80 MB/slot/visit at window+chunk-1 keys), not a free knob.
