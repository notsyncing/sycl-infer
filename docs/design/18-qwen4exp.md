# 18 — Qwen3.8-Flash-Next (`qwen4exp`)

`qwen4exp` is the Qwen3.5-family hybrid GDN/full-attention architecture with
hyper-connections (HC), a per-layer n-gram embedding (PLE), query-side sparse
attention (QSA) and a routed MoE FFN.  One architecture key covers two files:

* **`Qwen3.8-Flash-Next`** — the 104 GiB reference model (four shards, 48 trunk
  layers, 512 routed experts top-10, 26.8 GiB PLE table).  The dense trunk is
  only ~5.3 GiB, so a 2x16 GB host keeps the expert bank host-resident behind a
  per-expert LRU.  Its NextN head ships as a separate GGUF and is not wired into
  the model-owned MTP path.
* **`Qwen4-35B-A3B`** — the 35B variant (two shards, 40 trunk layers plus a
  bundled `blk.40.nextn.*` block, 256 routed experts top-8, `n_embd` 2048).
  On 2x16 GB all 40 layers are resident and the hot expert bank fills to nearly
  all 256 experts per layer at short context; with the native raw gate/up bank
  and `--kv-cap-mb 5184`, the 1M i4-KV deployment reaches 40/40 × 256 experts
  with `--max-slots 4` and PP auto-on (measured 2026-12-30: 2578 tok/s cold
  4096 prefill, QSA selector staged).  The native raw Q4_K/IQ4_XS gate/up
  kernels are the A770 default; the fused u4 gate/up bank remains
  capacity-gated and opt-in (`PF_Q4_U4BANK=1`).  This is the model that uses
  the model-owned MTP/NextN path.

The forward is model-owned (`arch_ops` row `hc_ple_qsa`): the generic
`seg_plan`/`record_forward` machinery cannot express HC/PLE/QSA, so the walk,
decode command graph, prefix-cache extras and multimodal chunker live under
`src/engine/arch/qwen4exp/`.  It still reuses the shared GDN, attention, GEMV,
paged-KV, routed-expert, sampler and scheduler machinery.  Historical
campaigns, rejected ideas and superseded numbers are in
[`../history/qwen4exp-design.md`](../history/qwen4exp-design.md).  Performance
tables with their exact build/command conditions are in
[`../PERFORMANCE.md`](../PERFORMANCE.md).

## 1. Variants and geometry

| item | Qwen3.8-Flash-Next (104 GiB) | Qwen4-35B-A3B (35B) |
|---|---|---|
| file | 4 shards, `UD-Q4_K_XL`, ~104 GiB | 2 shards, `UD-Q4_K_M`, ~22.6 GiB |
| trunk layers | 48 (36 Gated DeltaNet + 12 full attention, every 4th) | 40 (30 GDN + 10 full attention), plus `blk.40.nextn.*` |
| `n_embd` | 2560 | 2048 |
| attention | GQA full attention plus QSA on full layers | 16 query / 2 KV heads x 256, QSA on full layers |
| hyper-connections | 4 streams, low-rank gate 320 | 4 streams, low-rank gate 256 |
| routed experts | 512, top-10, expert FFN width 640, plus shared expert | 256, top-8, expert FFN width 512, plus shared expert |
| expert types | mixed per layer (Q4_K/Q5_K/Q5_1/Q8_0 down) | gate/up: IQ4_XS 0-7, Q4_K 8-31, Q5_K 32-39; down: Q5_K 0-31 and Q5_1/Q8_0 elsewhere, Q6_K on the last eight |
| PLE | one layer (layer 1), 16 n-gram-hash rows of a 160-wide IQ4_NL table (~28.8 GB) | same PLE mechanism on one layer |
| QSA | 4 heads x 128, top 2048 keys, pool `compress_ratios = 4` | same |
| NextN / MTP | separate GGUF head, not bound by this loader; MTP not enabled | bundled `blk.40.nextn.*`, optional external Q8_0 sidecar |
| default KV tier | f16 at every context | f16 <= 64k, i8 > 64k, i4 > 256k |

Hyper-connections replace every layer norm.  The residual is `hc` parallel
streams `[n_embd][hc]`; each block mixes them through a grouped RMSNorm, the
low-rank gate and a per-stream scatter projection (`hc_*_norm/down/up/inject`;
the inject projection is `[hc_dim, hc]`).  GDN gated normalization uses a
sigmoid gate (`gdn_sigmoid_gate`).  PLE gathers 16 n-gram hash rows, projects
them (`ple_key`/`ple_value`), gates them and applies a depthwise convolution
into the residual.  QSA keeps a 128-wide raw indexer key per full-attention
token and attends the top-`idx_top_k` keys pooled in blocks of `idx_kpool`
plus the incomplete tail.  The 35B file's `tokenizer.ggml.pre = "qwen4"` is
the Qwen3.5 pre-tokenizer type with `ignore_merges`.

## 2. Loading and tensor layout

### 2.1 Split GGUF reservation

`gguf_file::load` recognises the `-NNNNN-of-MMMMM.gguf` suffix, opens every
sibling, and validates `split.no` against the file index and `split.count`
against the file names.  It reserves one contiguous
`PROT_NONE | MAP_NORESERVE` range and maps each shard into it with `MAP_FIXED`
at a page-aligned slot.  Consequently `tensor.data - map_base` is a valid
offset across the whole multi-file model, so `dev_ptr`, page-out and the
per-tensor upload path need no special case; the gaps between shards are
padding, not file bytes.

`is_split()` is the predicate.  The single-blob upload refuses a split file
because its `memcpy` would read the `PROT_NONE` gaps, so qwen4exp always takes
the per-tensor (multi-device) upload even when the layer map is one GPU.
`drop_cache` translates a reservation-relative range into each shard's own
file range before `posix_fadvise`.

### 2.2 Loader and merged tensors

`src/model/arch/qwen4exp/load.cpp` (`load_qwen4exp`) fills the shared
`hparams`, owns geometry in `qwen4exp_hparams`/`qwen4exp_model_extras`/
`qwen4exp_layer` (`src/model/arch/qwen4exp/{hparams,tensors,accessors}.h`),
and registers in the internal loader table with the exact architecture key
`qwen4exp`.  `validate_hparams`/`validate_profile` cross-check the profile:
HC streams 4, QSA top-k 2048, pool 4, indexer 4 x 128; low-rank is a per-file
fact (320 on the 104 GiB file, 256 on the 35B) so the profile leaves it 0 as
a wildcard and every use reads `q4_hp(hp).hc_low_rank`.

`load_qwen4exp` reads `block_count`, subtracts `nextn_predict_layers` for the
trunk (`n_layer`; both the 104 GiB file with 0 and the 35B file with 41-1=40
get the right trunk), attention/GDN/MoE/ple metadata, PLE hash constants, and
binds the tensors:

* `token_embd`/`output` (tied when `output.weight` is absent); there is no
  `output_norm` — the final hyper-connection mixer carries the norm; the
  `output_hc_{norm,down,up}` tensors collapse the HC streams before the LM
  head.
* Per layer: HC tensors, GDN (`wqkv`/`wgate`, `ssm_beta`/`ssm_alpha`,
  `ssm_out`, `ssm_a`, `ssm_dt`, `ssm_norm`, `ssm_conv1d`) or full attention
  (`wq/wk/wv/wo`, `q_norm/k_norm`, `indexer.{q_proj,k_proj,q_norm,k_norm}`),
  the shared expert (`ffn_{gate,up,down}_shexp` mapped to the dense FFN slots),
  the routed tensors (`ffn_{gate,up,down}_exps` with per-layer type/stride,
  `ffn_gate_inp`, `ffn_gate_inp_shexp`), and the PLE layer's
  `ple_{key,value,conv1d,norm_key,norm_query,norm_conv}`.
* The 35B file uses **merged tensors**: `attn_qkv_gate` (`[qkv | z]`),
  `ssm_beta_alpha` (`beta | alpha`), and `hc_*_down_inject` (`down | inject`)
  are row-concatenations.  `bind_pair`/`bind_tensor_rows` bind the halves as
  interior-view `wt` slices (contiguous rows, so `weight_store::ptr` and the
  multi-device map resolve them; teardown skips them via
  `weight_map_aliases_`).  Separate-tensor files load through the same slots.

The GGUF mmap is paged out once non-host weights reach a device; the loader
keeps the host-side expert/PLE/indexer pages according to the bank policy.

### 2.3 Bundled NextN block and sidecar

A file with `nextn_predict_layers > 0` carries `blk.<n_layer>.nextn.*`
tensors (the 35B's `blk.40`).  They are bound only when
`PF_Q4_MTP_DRAFT=1` (what `--mtp` sets), and always into
`qwen4exp_model_extras::draft_layer`, **outside `m.layers`**, so `hp.n_layer`
stays 40 and every trunk upload/forward loop stays at 40.  The draft block is
a full-attention qwen4exp layer plus `nextn.eh_proj`, `nextn.enorm`,
`nextn.hnorm` and its own HC head (`nextn.hc_head_{norm,down,up}`); the
trunk's `token_embd`/`output` are shared.

`PF_Q4_MTP_DRAFT_FILE=<mtp-sidecar.gguf>` selects a sharper Q8_0 sidecar
(`mtp-Qwen4-35B-A3B-Q8_0.gguf`); its geometry is checked against the trunk
(`n_embd`, HC streams, low-rank), the extras keep its mmap alive, and only the
draft block's quantisation changes.  The 104 GiB model's NextN head is a
separate 32-tensor GGUF (`block_count 49`, `nextn_shared_target_tensors`) with
no `blk.<n_layer>.nextn.*` block in the trunk; there is no loader for that
external-head format, so the model-owned draft path is not available for that
file and MTP remains off for it.

## 3. Model profile and device policy

The declarative profile is `src/model/arch/qwen4exp/profile.cpp`
(`model_profile`: `fwd = hc_ple_qsa`, `moe = runtime_bank`, capability/policy
values, provenance string).  `model::load` requires the key to be byte-exact
with `general.architecture`; environment variables and CLI flags override
profile *defaults*, never a declared capability.  `PF_MODEL_INFO=1` prints
the resolved profile; `test_model_profile` pins it.

| profile field | current value / meaning |
|---|---|
| `fwd` / `moe` | `hc_ple_qsa` model-owned walk / `runtime_bank` |
| `vision` | `qwen3vl` (the `qwen3vl_merger` mmproj) |
| `residual` | hyper-connections, 4 streams, `low_rank = 0` wildcard (loader fills 320 or 256) |
| `extras` | PLE on; QSA on, top 2048, pool 4, indexer 4 x 128 |
| `policy.max_decode_rows` / `min_decode_batch` | **0** (engine ceiling `kMaxB`) / **3** — N=1/2 stay on the one-row recorded graph; N>=3 use one multi-row direct forward. PC-on N=4/8/16/32 aggregate tg 90.5/133.0/174.0/214.1 tok/s (2026-12-27 bench) vs ~57 serialized; N>=20 routes routed experts through the prefill-shaped grouped path (`PF_Q4_DEC_MROW_MIN=20`), and `nat_gemm_big` uses KT=16 at M>=28 |
| `policy.prefill` / `prefill_chunk` | `whole_prompt` / internal 1024-token chunk (`kMaxB*kMaxT`); `prefill_attn_splits = 2` caps dense prefill partials |
| `policy.prefix_cache` | **true** — checkpoints carry GDN/conv state plus PLE history and QSA pool/ring |
| `policy.auto_layer_map` / `auto_layer_map_one_gpu` | true / false; `md_split_tiers` = 35B 17/40 layers on gpu.0, 104 GiB even; `md_splits = true` |
| `policy.auto_capacity` | **true** — with no `--moe-vram-mb`, fill each card's expert bank to what fits |
| `policy.link_aware_bank` | **true** — host-resident banks tilt the auto split by measured per-card H2D bandwidth |
| `policy.mtp_k` / `auto_mtp` | **4** / **false** — draft count default; MTP is opt-in (`--mtp N` / `PF_Q4_MTP_K` override) |
| `policy.engram_ram_mb_default` / `keep_file_cache` | 4096 MiB / true |
| `policy.u4_expert_bank` / `bank_q5k` | true / true — capabilities; the u4 store is capacity-gated per device |
| `policy.decode_graph` / `ple_device` / `full_residency_slotmap` | true / true / true |
| `policy.qsa_sel_dev_depth` | **2048** — every sparse decode position (pos+1 > idx_top_k) uses the recorded device selector graph |
| `policy.kv_tiers` | 104 GiB (`n_embd` 2560): f16 at every context; 35B (`n_embd` 2048): f16 <= 64k, i8 > 64k, i4 > 256k (`--kv-type`/`PF_KV_TYPE` wins) |
| `policy.head_split` | **true** — prefer two-GPU int8 LM-head split when available; `PF_HEAD_U4` defaults off for that split, explicit env wins |
| `rep` | `sin_w8 = false`, `dnnl_int8 = true`, `raw_gemv_decode = false`, `dense_bf16_int8 = true`, `split_per_tensor_upload = true` |
| `spec` | `mtp = false` (generic NextN path), `mtp_owned = true` (model-owned `--mtp` direct path), `dflash = false`, `multimodal = true`, `mm_owned_prefill = true` |
| `sampling` | model-card presets: thinking temp 1.0/top_p 0.95/top_k 20/presence 0; instruct temp 0.7/top_p 0.80/top_k 20/presence 1.5 |

The dense trunk uses the shared oneDNN int8 store for prefill and decode
(`rep.dnnl_int8`); there is no separate raw decode copy.  `spec.why` records
the declared opt-outs (generic MTP off, no DFlash, multimodal
chunker); its prose is older than the code's exact-KV QSA and QSA-above-2048
MTP changes described below.  The MTP attention regime is code policy in
`q4_mtp_generate` (§7.1), not a profile capability flip.

Per-card constants live in the device profile, not at call sites:
`src/device/profiles/arc_a770.cpp` carries the measured A770 values for the
qwen4exp decode fields (`decode.*`, `shape.*`, `moe.*`, `attn.*`).  Other
cards inherit or zero the unmeasured groups; `si::dev::for_queue(q)` and
`wg_clamped_for_queue` resolve per queue so heterogeneous layer maps and
different work-group limits are handled.  `PF_*` environment variables remain
the per-field A/B overrides; `test_dev_profile` pins the A770 values and the
inheritance/fallback rows.  The Arc 140V profile records `trust_free_mem=0`,
`ple_device=0`, `desc_ring=0`, `u4_bank=0` and `moe.dpas_expert=1` for its Xe2
workarounds; the 35B raw-bank deployment there is described in
[`../PERFORMANCE.md`](../PERFORMANCE.md) §5.4.

## 4. Forward path, prefill and decode

### 4.1 Forward walk and placement

`arch_ops` exposes the scheduler-driven interface (`prefill_text`, `prefill_mm`,
`decode_batch`, `slot_zero`, `run_head`, the `pc_*` prefix-cache hooks and
`mtp_generate`); `owns_request_path` is false.  `q4_forward(mode, n_tok,
with_head)` walks the trunk itself:

* `mode 0` — single-row decode (`n_tok = 1`);
* `mode 1` — one row of up to `kMaxT` real tokens (prefill tail);
* `mode 2` — several rows of `kMaxT` tokens (full prefill chunks and MTP
  verify rows).

Each call runs the layer loop in the contiguous device runs produced by the
layer map (`split_md_phases`); a residual crossing between devices goes through
pinned host staging (`q4_handoff_res`).  The dense trunk is uploaded to the
GPUs named by `--layer-map`; the PLE table and non-resident expert source stay
in host memory/disk; a routed pair with a bank slot runs on the card that owns
it.  A map is synthesised when none is given (35B tier 17/40, 104 GiB even; the
104 GiB host-resident bank may be link-skewed at startup; an explicit
`--layer-map` wins and skips the H2D probe/skew).  Typical commands:

```bash
./build/sycl-infer \
  --model /path/to/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --layer-map 0-19:gpu.0,20-39:gpu.1 \
  --ctx 4096 gen --prompt "..."

./build/sycl-infer \
  --model /path/to/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  --layer-map 0-19:gpu.0,20-47:gpu.1 --moe-vram-mb 14000 --cpu-threads 28 \
  --ctx 4096 --kv-type f16 gen --prompt "..."
```

`--moe-vram-mb` is a ceiling, not a guarantee: KV/activation/u4-head stores are
allocated before the bank is sized, so `q4_alloc_banks` clamps each card to
what is free and logs the fit (`PF_Q4_BANK_RESERVE_MB`, default 128).
`--max-slots` bounds recurrent state and QSA per-slot pools as well as
sequences; the 1M deployment (`docker/router.qwen4-35b.json`) uses
`--max-slots 4` with the balanced `0-19/20-39` split (~251/256 experts per
layer at `--kv-cap-mb 6144`; trimming to 5184 with the native raw gate/up
bank reaches 40/40 experts and PP auto-on, see §6.3/PERFORMANCE §5.7).

### 4.2 Prefill chunking and dense path

The scheduler calls `prefill_text` for the whole remaining prompt
(`policy.prefill = whole_prompt`); `q4_prefill_common` chunks internally:

* `CH` is the profile's `prefill_chunk` (1024, rounded to a multiple of
  `kMaxT`; `PF_Q4_PF_CHUNK` is only an override when the expert bank is
  active).  Full `kMaxT` rows use mode 2; a `< kMaxT` tail uses mode 1 with
  exactly its real token count (the CPU kernels do not mask padding rows).
* Each internal chunk is a separate `q4_forward` call; the prefix cache
  captures and commits its end boundary after it finishes, and prefill
  progress/cancel is checked at chunk boundaries (`PF_PF_PROGRESS` prints the
  throttled progress line).
* Multimodal prompts use the same chunker (`q4_prefill_mm`); see §4.6.

Dense prefill uses per-device native-width dense stores (`wt.dense_native=1`
on A770; `PF_DENSE_NATIVE=0` restores the legacy oneDNN int8 conversion copy).
A Q8_0 tensor keeps its native grouped layout (s8 values + g-major f16 scales)
and runs the lossless oneDNN grouped-int8 `nq8` matmul (`PF_DENSE_Q8_DNNL=1`,
~28–33 T-MAC/s) or `i8_grp_gemv`/fast GEMV at M==1; BF16 stays raw BF16 and
runs oneDNN BF16 XMX (`~26–30 T-MAC/s`) with `gemv_dec_vt` at M==1; Q5_K/Q6_K/
Q3_K/cb4/u4/Q2_0/raw-F16/F32 use their native kernels (`dense_k5_gemm_launch`,
`dense_q6_gemm_launch`, `dense_q3_gemm_launch`, `dense_cb4_gemm_launch`,
`w4_gemv`/u4 GEMM, raw FP).  There is no dense int8 expansion copy on the
default A770 path.  `q4_dense_dnnl_dec_` defaults on when `rep.dnnl_int8` or
any device resolves `dense_native`; `PF_Q4_DNNL_DEC=0/1` overrides only the
diagnostic A/B.  The dense stores are per-device (`dnnl_for(d)`), including
the native OCL/oneDNN scratch and per-queue `dense_ocl` state, so the two PP
stage threads keep isolated stores/scratch.
`q4_forward` quantizes with `do_split=true` for prefill/verify and for native
u4/k5/q3 M==1 GEMVs so `dnnl_gemm::gemm` selects the batched `nat_gemm` path
and the split-native GEMV branches; GDN/attention groups share activation
quantisation.  A `mode 1` tail with exactly one token is the edge case: `M==1`
makes `dnnl_gemm::gemm` select its grouped-GEMV branch, which consumes
activation group sums.  The dense `gemv()`, shared-expert and shared-down
quantizers therefore request `need_sums=true` whenever `nr == 1` (or
`ntok == 1`), and the native split planes need `do_split=true` even at M==1
(one row cannot reuse the unsplit grouped form for u4/k5/q3); otherwise that
tail token reads stale sums/planes and the whole stream degenerates
(regression `tail_one` in `test_q4_concurrent`).  Shared prefill uses the
grouped-int8 CSR GEMM for Q8/int8 stores directly on the routed activation
tile; a non-Q8 native shared store quantizes into the per-device `dnnl_gemm`
instance scratch and runs the native GEMM path instead (no engine-global host
buffer; `weight_concat_token` is disabled under PP/capture because it lazily
allocates and waits on its queue).  The HC `up` M>1 path through `gemv()` now takes the
oneDNN int8 GEMM (`nat_gemm`, grouped K%32 store) for the 104 GiB K=320 weight
too (`PF_Q4_PREFILL_K32=1` default; `=0` restores the decode
`q4_up_gemv_launch` one-workgroup-per-token-column kernel).  This is a
near-tie activation-quantisation change like the already-shipped K=256 35B
path: 4k super pre dropped 17.4 s -> ~4.8 s (hc_attn 2.27 s -> 0.40 s,
hc_ffn 1.91 s -> 0.08 s) and the 4k confident answer and PC cold/warm
bit-identical logits are preserved (`17/4`, logits `16(25.6465) ...`); the 1k
prompt top1-top2 margin is <1 (near-tie policy).  PLE prefill
projections default to the device (`PF_Q4_PLEGPU_PF=1`) and BF16 PLE weights
use the native BF16 store (exact raw BF16; the legacy int8 conversion is only
built when `PF_DENSE_NATIVE=0`).

Dense attention above `idx_top_k` is only reached when QSA is off or a
prefix-cache/unsupported path falls back; the shared `attn_xmx_launch` path
uses oneDNN int8 QKV matmuls and f16 DPAS attention (`PF_XMX_F16_MIN_KEYS=512`,
`PF_XMX_F16_MIN_M=512`) with a 32x16 tile at 128-GRF occupancy, fused
softmax+DPAS-A pack (no intermediate p16) and 32x33 SLM padding; dense
attention measured ~2.08→1.60 ms/layer.  It receives the host `step_info`
separately from the device mirror (`info_host`), because host-side extent/table
decisions must never dereference the device USM mirror; this fixed the
long-prefill i8-KV crash.  At full prompt length above the QSA budget the
sparse QSA path replaces dense attention (§5).

### 4.2.1 Two-stage prefill pipeline (`PF_Q4_PP`)

Two contiguous GPU partitions can overlap the two halves of a chunk on the
two cards: stage 0 owns layers `[0, split)` on `gpu.0` and stage 1 owns
`[split, n_layer)` on `gpu.1`.  With an in-flight depth of two, stage 0
processes chunk `k+1` while stage 1 processes chunk `k`; each chunk is the
same complete-row mode-2 batch the serial loop uses (`CH`/`R`, default 1024
tokens).  The boundary residual is handed over through two pinned host
buffers (`2 * pp_chunk * hc_dim` floats, 2 x 32 MiB at the default chunk),
each thread owns its own device queue/residual/scratch and parity
`step_info` (`d_info`/`d_info2_`), and the QSA deferred flush is partitioned
by attention-layer range.  The CPU `par` pool is reentrant because both stage
threads can flush their QSA ranges at once.

`PF_Q4_PP` is **auto-on** (`pp.h` `parse_policy`/`evaluate`), with `PF_Q4_PP=0`
forcing the serial loop and `PF_Q4_PP=1` forcing the pipeline past the
auto-only short-prompt heuristic (at least 1.5 chunks of overlap).  Hard
safety gates always fall back to serial, even when forced:

* two GPU backends with a contiguous `0..split-1` / `split..n-1` layer map
  and a valid slot (`slot < state_slots_`, so multi-slot servers work when the
  bank is full-resident);
* every layer has the full-residency expert bank and every dense weight that a
  stage thread can consume resolves to a per-device GPU store (native-width
  or the oneDNN int8 fallback store) on that layer's device, including the
  shared-expert gate/up/down (`has_dense_store`/`all_shared_dense`); the PP
  gate records `dense_native` from the resolved stores rather than requiring
  oneDNN int8 conversion.  Non-DNNL, host-router, `PF_Q4_NO_SHGPU`,
  `PF_Q4_HIST`, `PF_Q4_FFCMP`, `PF_Q4_PREF_DEV_IDS=0`, ablation flags all
  refuse; the shared-expert host fallback and engine-global `q4_host_mix_`/
  `q4_moe_sh_`/`q4_moe_shout_` scratch are never used by a stage thread;
* no multimodal prompt (`q4_prefill_mm` passes a non-null `mm_prompt`), no
  MTP/NextN draft (`mtp.mtp_on`, `draft_requested_`, `q4_mtp_enabled`), no
  verify (`q4_verify_on_`), PLE layer in stage 0;
* with the prefix cache on, the PP chunk must equal `R` and the policy chunk
  grid (`pc_grid_ok`), because checkpoints are only resumable on the cold
  chunk grid (so `PF_Q4_PP_CHUNK=512` with PC falls back serial; without PC
  it runs with a semantic near-tie difference from the 1024 batch M).

Prefix-cache interaction: each parity has its own pending checkpoint group;
main commits chunk `k-2` only after both stages of that chunk finished,
which keeps the hash chain ordered while stage 0 runs `k`.  QSA/PLE/GDN/conv
snapshots are captured per stage into the same numbered state slot (the
stages own disjoint attention layers and stage 0 alone runs PLE).  On cancel
or a stage exception the pending groups are released, any deferred QSA
update is discarded after waiting its event (`qsa_discard_pending`), and both
parity `step_info::pc_active` flags are cleared so a later decode/prefill
cannot write into a released checkpoint slot.  A captured chunk forces the
host PLE epilogue and disables the device QSA prefill selector, so a PC-on
cold run differs from a no-PC run at near ties; a warm resume must reproduce
the cold PC run exactly (validated at 4k and 128k with both f16 and i8 KV).

The integration test is `test_q4_pp` (`tests/engine/test_q4_pp.cpp`); its
hermetic gate/chunk planner test is `test_q4_pp_units`.

### 4.2.2 Layer-major super-chunk prefill (`PF_Q4_PF_SUPER`, experimental)

Off by default.  On the 104 GiB partial-bank geometry (`n_embd=2560`,
`hc_low_rank=320`, all layers in a partial raw bank, layer 0 on `gpu.0`), the
experimental driver groups up to `PF_Q4_PF_SUPER` tokens (multiples of
`kMaxT`, split into mode-2 sub-batches of at most `R=1024` tokens) into one
layer-major super-chunk.  For each layer it walks every sub-batch through the
existing R-row PLE/GDN/QSA/HC kernels (`q4_forward_impl` pre phase) while
saving the FFN input, router ids/weights, HC inject vector and pre-FFN
residual in per-device super staging buffers, then runs the routed experts
expert-major over all sub-batches and finally runs the post-FFN phase
(shared expert + HC combine) per sub-batch.  The routing ids live in a device
buffer and one whole-chunk CSR/activation quantization is built per layer
over all `S` tokens (contiguous FFN inputs); each expert batch runs gate/up,
active-pair `quant_h` and down over the whole chunk at once, so weight tiles
are read once per batch instead of once per (batch, sub-batch).  A compact
per-batch active list keeps grids at batch width, and the grouped gate/up
launcher automatically switches from the flat grid to the active-indexed looped
grid when the active batch is a small subset (`2*active <= E` with a large
whole-chunk `n_pairs`), avoiding the flat grid's all-pair sizing and expert
prefix scan.  The bank slots are split into two halves so the copy queue
prefetches batch `b+1` into the other half while batch `b` computes.  Each
active expert is uploaded once for the whole super-chunk; the final merged
slot map keeps the two hottest batches resident for a following decode or
short tail chunk.  Active experts are sorted by id and grouped into adjacent-id
slabs of at most half the bank slots; each contiguous run of expert ids is one
H2D copy per plane because the pinned host mirror and the bank slot layout
share the same per-expert stride and order.  The slabs are ordered cold-to-hot
by total routed-pair weight so the two hottest slabs are still processed last
and remain mapped in the bank.  Slabs are capped at `floor(R/2)` so either
bank half can hold any of them; when `R` is odd the top slot (`R-1`) stays
unused (one resident expert per layer at most, no measurable wall effect).
`PF_Q4_PF_COALESCE=0` restores the old
frequency-sorted per-expert upload A/B.  Back-to-back same-binary A/B runs
(`PF_PREFIX_CACHE=0` diagnostic) on the 1k prompt (`S=1408`) dropped upload
calls 52,503 -> 17,124, DMA 9.24-9.30 -> 8.32 s (5.8 -> 6.45 GB/s), MoE
13.75-14.58 -> 10.14-10.16 s, and wall 17.50-17.83 -> 12.68-12.70 s; on 4k
(`S=4288`) calls dropped 59,778 -> 14,187, DMA 10.31-10.55 -> 9.07 s
(5.8-5.9 -> 6.73 GB/s), and MoE was 15.47-15.50 s vs 14.50-18.46 s for the
old path.  The arithmetic is unchanged because each routed pair writes its own
accumulator row and its expert tile computation does not depend on batch order.

The down-channel `quant_h` uses the compact active-pair grid (optional
`off/pair/active` arguments to `moe_actq_launch`: one warp per active expert
and 32-value group walking that expert's CSR pairs), which is bit-identical to
the dense-row quantizer and skips inactive pair rows without surplus
workgroups.

Staging costs `S * (hc_dim + 2*n_embd + k + hc + k)` floats per card (~240
MiB/card at S=4096, ~480 MiB/card at S=8192) plus the whole-chunk CSR/token
activation cache (`S*n_embd + S*n_embd/32*(2+4) + (E+1)*4 + S*k*4` bytes,
~16 MiB at S=4096 / ~28 MiB at S=8192), allocated before bank sizing so the
bank clamp sees them.  The `< kMaxT` remainder is left to the normal tail path
(it keeps the super chunk on the canonical mode-2 grid and avoids a mode-1
sub-batch).  Folding a 16..31 token tail was prototyped and reverted: the
cold super folded-tail logits diverged from the chunked single-pass tail
(~1 logit on the 1k prompt, breaking PC cold/warm stream parity) and the
saved ~1.6 s was not safe without resolving that canonical arithmetic
difference.  Lazy per-chunk routed buffers allocated after the bank:
the f32 accumulator (`S*k*n_embd` floats: ~146 MiB/card for 1k, 430 MiB for
4k, 800 MiB for a full 8K chunk) plus the f32 gate/up hidden tile and
active-pair quantized hidden (`S*k*n_ff_exp` f32 + int8 + meta: ~142 MiB for
4k, ~270 MiB for 8K).  Each sub-batch is reduced once in the post-FFN phase
with the same fused routed+shared `sgate_pre = b.lo` launch as the chunk path
(`b.lo` saved through the idle routed buffer); `PF_Q4_PF_SUPER_SACC=0` restores
the old per-batch shared-`A.acc` A/B path and `PF_Q4_PF_SACC_FUSED=0` disables
the fused reduce.  Together with the per-layer HC norm work-group match (fused
combine_norm WG only when the chunked forward would have fused the next norm)
and the single-pass `shared_prefill_gu/down` mirror for sub-batches whose own
active set fits the bank, the super path reproduces the chunked prefill's exact
routed/shared/HC arithmetic.

Gates: MTP/verify, residual capture/MM, diagnostics/ablations, `d_i8`
full-store down, unsupported bank, or a non-grid-aligned prefix start fall
back to the existing serial/PP path unchanged; with the flag off no super
buffers are allocated.  Prefix cache: when tracking is active and the chunk
grid equals `R=1024` and `start % grid == 0`, `pc_capture_begin(grid_multi)`
takes checkpoints at every 1024-token sub-batch boundary inside the super
chunk (bounded by `pc_max_states`) and commits at the chunk end; every layer's
GDN/conv snapshot, PLE history and QSA pool/ring are captured when that layer
finishes the sub-batch ending at the boundary.  The super span's
`pc_row_slot` entries outside the selected grid targets are cleared before the
pre/batch calls so later sub-batches cannot snapshot into a target slot through
a stale map entry, and the finalize/commit copy has the same map cleared.  PC
state checksums (PLE/QSA/GDN) match the normal chunk path exactly.  Verified
PC-on stream parity: `17/4` cold/warm/warm bit-identical logits with 4096
cached tokens on the 4k prompt (warm 194-token suffix); on prompt1k cold and
the first 1024-resumed request emit `\n\nd path is` (both near-tie, baseline
top1-top2 <1, so another replay may flip a near-tie token exactly as normal
PC run jitter does).  Cancel is checked at layer boundaries and mid-super
cancellation returns without advancing the prefill cursor.

### 4.3 Routed-expert prefill

Routed experts use the shared grouped/tiled DP4A machinery over native GGUF
blocks; the expert strides and types are per layer.  The bank is
`runtime_bank` (not the generic three-tier cache), and full-residency layers
use the static identity slot map (§6.3), so a prefill does not re-upload
experts it already holds.  For a partial bank, a chunk's active set is split
into batches of at most `R` slots; the activation is re-quantized at the start
of every batch (gate/up overwrites the quantized activation), and the next
batch's expert planes are prefetched on a per-device in-order copy queue
(`PF_Q4_PF_PIPE=1`).  The full-residency 35B needs no per-chunk upload.

**Tiled 640-dim geometry.** `moe_tiled_gemm_launch` supports the native
Q4_K/Q5_K/Q6_K 256-value superblocks and the 32-value group blocks Q5_1/Q8_0,
and clamps the last BN=256 column block with per-column load/store guards (and
skips the FMA loop for lanes past N), so N=640 no longer needs a multiple of
256.  Q4_K N=640 defaults to BN=256: the padded third column block skips
invalid lanes, and its 512-thread workgroup measured 4k super-chunk MoE
15.95-16.07 s vs 16.08-16.23 s for the exact 5-block BN=128 tile across four
paired runs (bit-identical rows); `PF_MOE_TILED_GU_BN128=1` restores BN=128.
On the 3.8 model (gate/up Q4_K K=2560,N=640; down Q5_1/Q8_0 K=640,N=2560)
raw prefill `q4_moe_gate_up` and `q4_moe_down` route through the tiled BM-row
GEMM when `p.tiled_gu`/`p.tiled_dn` are set (BM=64 at super-chunk pair
density), instead of the grouped dp4a gate/up and the per-column-warp Q5_1/Q8_0
down that re-read the activation per output column.  Tiled accumulation order
differs from grouped dp4a (near-tie reordering, 4k `17/4` and PC parity
preserved; Q4_K/Q5_K/Q6_K grouped kernels remain the fallback for decode,
unsupported shapes and the `PF_Q4_TILED_*` / `PF_MOE_TILED_GU` A/B switches).
Super-chunk MoE passes a per-batch cumulative pair-tile prefix
(`PF_MOE_TILED_SPLIT=1` default) so the grid is one workgroup per
(expert, BM=64 pair tile, column block) instead of one workgroup looping all
pair tiles of an expert.  This removes the skewed-routing tail (experts with
>128 pairs looped 3+ tiles while small experts retired after one, leaving SMs
idle): 4k pinned split=0 vs split=1 MoE 14.62 -> 10.77 s and wall 19.43 ->
15.69 s, with bit-identical rows (unit skew case) and PC4k cold/warm logits.
`PF_MOE_TILED_SPLIT=0` restores the per-expert loop; a pinned `PF_MOE_TILED_BM`
override disables the split schedule because the prefix assumes BM=64.

**Current A770 routed prefill path.** The shipped A770 profile uses
`moe.dpas_ocl=1`: routed gate/up runs native raw GGUF Q4_K/IQ4_XS OpenCL int8
DPAS over the raw bank by default (`moe_dpas_raw4_ocl.cl`: fused gate/up+SiLU
to pair rows, Q4_K MT2/NT4 256-GRF 0-spill, IQ4_XS MT4/NT2 128-GRF) plus raw
Q5_K layers 32-39, with token-permute/CSR constructed by
`moe_csr_build_actq_launch` (fused build + activation quantization,
`PF_Q4_CSR_ACTQ_FUSE=0` fallback); routed down fuses the f32 activation
quantization/AP packing.  The fused u4/cb4 bank kernels remain selectable with
`PF_Q4_U4BANK=1` (raw defaults to `PF_Q4_DPAS_OCL_Q4_V=2`/`_IQ4_V=4`; u4/cb4
gate/up uses MT4/NT4 32-row tiles; the cb4 fused kernel selects the
offset-free zebin (`cb4_fuse_nooff`, offsets are structurally zero for the
IQ4_XS/IQ4_NL codebook; `PF_Q4_DPAS_OCL_CB4_NOOFF=0` restores WITH_OFF=1)).
Raw Q5_K gate/up/down uses MT4/NT2 tiles (`PF_Q4_DPAS_OCL_Q5_TILE4=0` restores
the older MT8/NT2 variant) and loads each block's two 16-byte `qs` halves once
for both the low- and high-nibble 32-value sub-blocks. Q5_K/Q6_K down
projections use a predecoded signed-int8 store beside the raw bank only below
`max_seq < 262144` (default off at 512k/1M; `PF_Q4_DN_I8=0/1` override; 512 MiB
reserve), with the native/fused path otherwise: `moe_dpas_down_q6_f32_layer_launch`
(fused f32 activation quant+AP pack into N8 DPAS, Q6_K) and default hybrid
`PF_Q4_DN_NATIVE` unset/1 = Q6_K native fused + Q5_K raw OCL (`=2` both native,
`=0` both OCL).  Measured 512k default (store off, hybrid) cold prefill
**3744 tok/s** vs forced store 3749 (noise) and frees 1088 MiB; 8k keeps store
default on (+1.5% cold).  Dense shared
prefill reuses the routed activation `A.xq/A.asa/A.xs` via
`dnnl_gemm::gemm_i8_csr` (`PF_Q4_SH_REUSE=0` fallback).  The
DP4A kernels below remain the native fallback/raw path:

Prefill-specific routed kernels, all profile-defaulted on the A770 and
bit-gated where stated:

* **u4/cb4 gate+up fusion** (`moe_grp_u4_fused_launch`, `moe.u4_fuse=1`,
  `PF_MOE_U4_FUSE`): one launch stages the activation and both weight planes,
  runs gate then up with the same per-group arithmetic and writes
  `silu(gate)*up` directly.  Bit-identical to the two-launch path
  (`test_kernel_units_moe2`: zero element diff for u4 and cb4 on 6144
  outputs; prefill logits identical).
* **Raw Q5_K gate/up/down DP4A** (`moe_q5_dp4a.cpp`, `moe.q5_dp4a=1`,
  `moe.q5_dp4a_bm=64`, `moe.q5_dp4a_bn=128`): keeps the Q5_K block metadata
  in registers, expands 5-bit values to unsigned int8, uses `dp4a_s8u8`, then
  applies the per-32-group affine `sa*(step*dot + off*xs)` instead of
  dequantizing into fp32 SLM.  `test_moe_tiled` checks exact/1.5e-7 relative
  against the reference.
* **Raw Q6_K down DP4A** (`moe_q6_dp4a.cpp`, `moe.q6_dp4a=1`, same BM/BN):
  per-16-value signed scale, `v-32` bytes with `dp4a_s8s8`, scaled once per
  16-value sub-block.  **Q6_K blocks are 210 bytes, so row starts are only
  2-byte aligned**; `q6_load16` assembles 16-byte slices from 2-byte loads.
  Never use an assume-aligned `vload<uint4>` on a Q6_K row — it silently reads
  the wrong bytes.
* The shared expert runs through the shared grouped-int8/oneDNN path and its
  gate/up/down shapes use the fast grouped-int8 geometry.

Q5_K/Q6_K DP4A changes the fp32 accumulation order inside each weight group.
It is accepted on the semantic-quality/near-tie contract, not as bit-identity:
at 4k depth, prefill logits moved cos 0.9937 / RMS 0.38 against the fp32-SLM
path while top-1 and the 32-token greedy stream hashes stayed identical on the
measured prompts.  The fused u4/cb4 path is bit-identical.

Measured on the current A770 configuration (`PF_Q4_KTIME=1`, 992-token
chunk, 2x A770 AOT `acm-g10`, oneDNN 2026.1, layer map 0-19/20-39): routed
gate/up ~98–110 ms and down ~55 ms after Q5_K/Q6_K down int8 predecode
(expert total ~154 ms/chunk; box drift ~13%).  Current end-to-end prefill
tables live in [`../PERFORMANCE.md`](../PERFORMANCE.md); older DP4A/DPAS
campaigns are in [`../history/qwen4exp-design.md`](../history/qwen4exp-design.md).

### 4.4 Decode command graph and LM-head split

**Recorded decode graph** (`policy.decode_graph`, `PF_Q4_DEC_GRAPH`, default
on).  The layer loop is split into contiguous device phases (for the 35B map:
embed+layers 0-19 on gpu.0, layers 20-39 on gpu.1, head on gpu.0; one phase
on a single device) and each phase is recorded once as a SYCL command graph;
replay submits one graph per phase and hands the residual across phases with
`q4_handoff_res`.  The graph is usable only for a one-row, all-GPU decode with
a fully resident bank (no router-id D2H, no LRU upload, no host expert path)
and a device PLE path; diagnostics that read host state inside the layer loop
(`PF_Q4_FFCMP`, `PF_QSA_ATTN_DUMP`, `PF_Q4_PHASE`, etc.) force the direct
path.  Build failure disables the graph and falls back to direct launches.

Per-step host work runs in `q4_dec_prologue`/`q4_dec_epilogue`: the PLE gather
and persistent staging arrays, conv slot/pos refresh, and the deferred dense
QSA update flush.  On the head-split graph replay, `q4_head_split_submit`
blocks on the final mixer D2H (so every phase graph has completed) and
`q4_dec_epilogue` runs before `sync_all` to overlap the PLE commit and
deferred QSA flush with the two head GEMVs; `PF_Q4_EPI_OVERLAP=0` restores the
serialized order (measured 992-token graph: epilogue 0.64 -> 0.00 ms/step,
total 17.42 -> 17.29 ms/step; identical stream).  Every device kernel reads a per-device `step_info` mirror
(`q4_bufs::info_dev`); the H2D copy of that mirror is a graph node in the
recorded phase, so replay reads current `pos/slot/active` without a host-USM
per-work-group read.  Host-side metadata decisions use the host `step_info`
explicitly.  A dense graph's deferred QSA update is a host update captured as
a `mixed` D2H; `qsa_flush` applies it once and clears the pending entry, so
the prologue reactivates pending entries on every dense replay and refreshes
`pos/slot`.  Without that fix a prompt shorter than 2048 that generated past
the QSA budget reached host selection with a stale pool.

The recorded dense phase also captures pointers into QSA staging, indexer,
handoff, priority/prefill scratch and PC-cap buffers.  Every reallocation or
free of one of those buffers calls `q4_invalidate_decode_graph()` first
(thread-safe, no-op while recording or without a graph); the next one-row
decode records a fresh graph.  A long prefill that grows `stage.mixed` would
otherwise leave graph nodes copying into freed pinned USM and Level Zero
faults inside `q4_replay_decode_graphs` on the following short request.

**Sparse QSA decode graph** (`PF_Q4_DEC_GRAPH_SPARSE`, default on) is the
recorded form at every sparse decode position (`pos+1 > idx_top_k`, i.e.
`pos >= policy.qsa_sel_dev_depth = 2048`) once the device selector is active; automatic use also requires the per-slot f16 selector pools for all `max_slots` to fit beside the full raw expert bank + head split + bank reserve (at 1M/4 slots it falls back to the host selector and staged shared pool, saving the lazy slot pools)
and the KV type/geometry qualifies (§5.3).  It carries the per-token QSA
geometry through a per-device `qsa_dyn_info` H2D copy node and fixed kernel
grids; the graph is dropped and re-recorded on a slot change, sparse/dense
regime change, pool-capacity growth or `qsa_reset_slot`.  The host-selector
sparse decode path is not graphable and runs directly; it is now only the
explicit fallback (`PF_QSA_SEL_DEV=0` or `PF_QSA_SEL_DEV_DEPTH > pos`).

**Two-GPU LM-head split** (`policy.head_split = true`, `PF_Q4_HEAD_SPLIT`).
On a two-GPU all-GPU map with an untied int8 head, device 0 reuses the lower
rows `[0, N/2)` of its existing full int8 head store (with the full `N` scale
stride), and device 1 registers the upper `N - half` rows as a half store
(258 MiB extra for the 35B's 248320-row head).  After the final HC mixer, the
8 KiB activation crosses through pinned host staging; each card runs its
half GEMV with the same grouped-int8 kernel.  Pure greedy decode writes both
halves into device-local logits, runs `mtp_argmax_launch` on each card, and
copies only (idx, val) back (default `PF_Q4_ARGMAX_DEV=1`; `=0` restores the
host readout); other sampling paths write each half straight into host-USM
`d_logits`.  The in-forward device argmax is enabled for qwen4exp's
`arch_ops` row; it matches the host strict-`>` / lowest-index tie rule and at
993 dense tokens measured ~0.01 vs 0.7–0.9 ms sample plus 0 vs 0.5–0.8 ms
logits fetch per step (stream identical).  Step 0 samples the prefill
`run_head()` row on the host (no decode batch has run yet; a repeated
`generate()` call must not read a stale `h_logits`).  MTP verify has its own
split readout with per-row partial argmax and host merge (§7.3).
A native u4/k5/cb4 head store has its own GEMV and is not split:
`head_u4_enabled()` returns false by default when the profile's two-GPU split
is available, so `PF_HEAD_U4` defaults off for this split; an explicit
`PF_HEAD_U4=1` or `PF_Q4_HEAD_SPLIT=0` wins.  `PF_Q4_HEAD_W4=1` remains an
opt-in, lossy raw-u4 head path; it is not the default.

### 4.5 Decode kernels, fusions and profile fields

The decode path is a long chain of bit-exact specialisations (stream hashes
unchanged in the measured decode rounds) plus a few explicitly accepted
reduction-order changes.  Current defaults:

* **Dense GEMV / occupancy.** The grouped-int8 fast GEMV uses signed
  `dp4a_s8s8` and direct g-major weight-scale reads (`decode.i8q_fast`),
  warp-split geometries for the 35B shapes (`i8q_w2` shared gate/up,
  `i8q_w4` HC down, `i8q_dn` shared down; row tiles default 1, RB knobs
  profile-backed).  Persistent grids: `decode.gemv_persist` for >=4096-row
  grouped-int8 calls (32 WGs on A770, one 1024-thread WG per 16-VE core,
  quantizes x once per WG), `decode.gdn_conv_persist_wgs=128` for the GDN
  qkv+conv GEMV, and the exact persistent `embed_launch` grid
  (`decode.embed_persist`, `shape.embed_wgs=128`, optional exact `max_rows`).
* **Hyper-connections.** `decode.hcn_fast` + `shape.hc_combine_wg=1024`
  combine+norm (fixed-geometry 35B kernel bit-exact at each width).
  `decode.hc_combine_quant` (`PF_Q4_HC_PREQ`) also writes the normalized
  activation's int8 `xq`/f16 `asa`; the prequantized down kernel reads them
  (`decode.hc_combine_quant`, `decode.hcdn_meta` coalesced scale staging,
  `decode.i8q_hcdn_vs` signed vsplit, `decode.hcdn_dist` distributed exact
  finalize with transposed scale plane).  `decode.hc_inj_f32` preconverts the
  Q8_0 HC inject weights to an exact-order F32 buffer.  The fused
  `q4_hc_up_mix_inject_launch` runs the up GEMV, inject and stream mix in one
  launch; `q4_hc_combine_norm_launch` fuses combine+norm.  The cooperative HC
  sublayer kernel (`decode.hc_coop`, `decode.hc_coop_combine`,
  `shape.hc_coop_wgs=32`) fuses combine+norm+quant, down+silu and
  up+mix+inject into one persistent 32x1024 grid with device-scope barriers
  for 77/80 sublayers on the 35B (bit-identical, launch count 240 -> ~86,
  per-sublayer barrier slots graph-safe).  It is opt-in on the A770
  (`decode.hc_coop=0` default): with the decode graph replaying the launches,
  its grid-barrier phases measured ~0.1 ms/token slower at 512 and ~0.05 ms at
  4k than the separate kernel stream (`PF_Q4_HC_COOP=1` restores it).
  `PF_Q4_FUSE_HCD` (combine+down) remains default off; `PF_Q4_HCFUSE=0`
  restores the legacy multi-launch HC path.
* **GDN.** The decode qkv+gate+beta/alpha grouped-int8 GEMV folds the causal
  conv + 3-tap window shift and coefficient precompute into the QKV row
  epilogue (`decode.gdn_conv_gemv_fuse`, `decode.gdn_precomp`,
  `decode.gdn_conv_beta_early`); the q/k L2 norm moves into the recurrence
  (`decode.gdn_norm_spec`, `decode.gdn_shared_qk`), which has a compile-time
  single-token template (`decode.gdn_single`).  `decode.gn_gemv_fast` /
  `decode.gn_gemv_spec` fold `gated_norm` + activation quantize into the
  `ssm_out` dense-int8 GEMV.  `decode.gdn_conv_wg4` is the 128-thread
  per-channel conv fast path.  The bit-exact three-stage GDN mega-kernel
  exists as an opt-in (`decode.gdn_mega=0` default; `PF_Q4_GDN_MEGA`), with
  a resident 64-WG (up to 128) barrier; it is not a default because it is
  neutral/slower and >128 resident WGs deadlock the barrier.  Chunked
  prefill (mode 2, `n_heads == 2*n_k_heads` geometry) uses the WG32
  register-state f16 XMX DPAS recurrence by default (`PF_GDN_DPAS=1`;
  `=0` restores the bit-exact l16 kernel).  Its device prep stages
  half-rounded Q/K in a conflict-free `[dim][33]` float SLM layout, computes
  only the lower-triangle DK/DQ dots, runs both value heads' log-decay scans
  and meta planes in parallel, builds L/M and a fully-defined LI, and packs
  B1/B2/LM as 64-bit half stores (0.29 ms/layer at 1024 tokens); the core is
  ~0.54 ms/layer vs ~1.4 ms/layer for l16.  Prefix-cache snapshots are
  written at every 32-token chunk boundary into the shared GDN checkpoint
  layout; a PC-active forward whose base token is not 32-aligned falls back
  to l16.  The per-device workspace (~17 MB at R=1024) is allocated only for
  that geometry.  Arithmetic is the DPAS f16 state/matmul path (near-tie
  quality contract, not bit-identical).
* **Attention.** `decode.qk_norm_split` launches one 32-thread WG per
  (row, token, head group), bit-identical.  Dense decode split count follows
  `attn.dec_nsp_min=16`, `attn.dec_nsp_depth_base=16`, `dec_nsp_depth_div=50`
  (48 splits at 512 keys, 80 at 1024; `PF_Q4_ATTN_DEC_NS` caps/overrides, 0
  uses `dec_splits`).  `decode.attn_combine_fast` stages up to the card's SLM
  budget (`attn.combine_loaders_max=16`) with the same sequential split
  accumulation.  Attention qkv uses the persistent fast GEMV for >=4096 rows;
  `wo` uses the fast grouped-int8 path.  Attention qkv + `qk_norm_rope` fusion
  is not attempted (a head spans 8 WGs under the row-per-warp grid; a
  head-owned WG would serialize the GEMV) and combine+wo was measured 2.4x
  slower; both remain separate launches.
* **Router, shared expert and routed MoE.** The router logits launch fuses
  activation quantisation (`PF_Q4_FUSE_RTQ`); selection/top-k/CSR uses the
  rank scan (`moe.rt_rank`, `n_expert <= 256`, `top_k <= 8`), the trimmed
  schedule (`moe.rt_fast2`) and parallel CSR prefix (`moe.rt_csrpar`).  On
  the A770 `decode.router_fuse` folds router logits + quant + shared gate/up
  into one launch and selection + shared down into a second (596 -> 554
  launches/token, bit-identical); the shared gate/up is hidden under the
  selection WG when not fused.  The shared expert uses the fast grouped-int8
  GEMVs (`decode.i8q_fast`, `PF_Q4_SHOVER`, `PF_Q4_SHPREF`), and the FFN tail
  fuses routed reduce + shared gate add with the next HC combine/norm
  (`PF_Q4_FUSE_FFN`).  Routed decode gate/up+silu+quant is fused for raw native
  Q4_K/IQ4_XS (`moe_raw_gemv.cpp`, `PF_Q4_RAW_DEC=1`), u4/cb4
  (`moe.gu_siluq_wg=1024` on A770: 32 warps, one channel/warp, full 4096-warp
  occupancy) and Q5_K (`PF_Q4_FUSE_GUQ5`); the down+reduce+shared-gate tail
  is one launch (`moe.down_tail`).  Routed down uses the case-61 M=1 tile
  with superblock hoist (`moe.down_hoist`, auto case 61) and two-row HLOAD
  case 62 for multi-pair/verify decode (`moe.cfg_dec_multi=62`,
  `moe.guq5_hload=1`).  `moe.sb128=1` reads a whole 128-byte Q4_K superblock
  per 8-lane slice on decode; `moe.grp_bn=64` is the u4 grouped gate/up tile.
  `moe.dpas_expert=0`/`moe.tiled_wide=0` are the SYCL/Xe2 fallbacks; the
  A770 routed prefill path is OpenCL grouped int8 DPAS (`moe.dpas_ocl=1`).
  The bank predicates in `q4_alloc_banks` (`bankable`/`down_bankable`) must
  stay in step with the forward's gate/up/down types or the model silently
  falls to the host path.
* **PLE and embeddings.** The PLE device gate/apply (`policy.ple_device`,
  `caps.ple_device`, `PF_Q4_PLE_DEV`) defaults on for the A770; it is a
  near-tie path versus the host epilogue.  `PF_Q4_PLE_XACT` (default on when
  the host ISA is AVX-512 and the PLE weights are BF16) runs a bit-exact
  device projection from raw BF16 copies (~42 MiB on the 35B; host hash
  unchanged).  `decode.ple_fuse` fuses the single-token PLE gate+norm+conv
  into one launch (`q4_ple_apply_fused_launch`); `decode.ple_gemv_wgs=512`
  is the persistent BF16 key/value GEMV grid.  `PF_Q4_PLEGPU` can move the
  decode projections to the device (opt-in, not byte-identical); the host
  fallback uses chunked GEMV (`PF_Q4_PLE_CHUNK`) and serial small apply
  loops.  The PLE conv layout is `[kernel][channel]`, tap `k` of channel `c`
  at `w[k + kern*c]`.  Prefill PLE gather (26.8 GiB disk-tier table with a
  4 GiB RAM tier) was the largest dense stage: per-miss `mincore` cost ~80 us
  (mmap_lock), so the default now queues every RAM-tier miss directly for the
  parallel pread instead of probing residency (`PF_Q4_PLE_MINCORE=1` restores),
  dequantizes the pread rows inside the worker threads (`PF_Q4_PLE_PARDEQ=0`
  disables; it now falls back to dequantizing the pread raw buffer), and raises
  `PF_Q4_PLE_THREADS`/`PF_Q4_PLE_MAX_THREADS` default to 128 (the gather is
  I/O-latency bound, so 128 threads oversubscribe a 28-core host intentionally
  to keep more SSD reads in flight; env override caps it).  On the disk-backed
  io_uring path `PF_Q4_PLE_URING_DEPTH` defaults to 1024 (8 MiB of registered
  8 KiB fixed buffers): 128/512-depth cold gathers measured 1.55-1.65/1.40 s
  before sorting.  The queue now runs buffered io_uring on a dup of the shard
  fd (`PF_Q4_PLE_URING_BUFFERED=0` restores O_DIRECT): sorted cold gathers
  measured 1.02-1.22 s buffered vs 1.03-1.30 s O_DIRECT (no cold regression),
  while a follow-up process gather over the now page-cached table rows dropped
  1.31 s -> 0.11 s with no startup prefault.  Unique miss rows are read in
  ascending table-row (file-offset) order while the destination slots,
  duplicate copies and direct-mapped cache install keep query/miss order
  (`PF_ENGRAM_SORT_IO=0` restores query-order reads): paired 4k cold gathers
  dropped 1.20 s -> 1.04 s (pre 4.26 -> 4.12 s, same outputs).
  `PF_Q4_PLE_HASH=1`
  prints an FNV hash of the gathered PLE embeddings; prefill hashes are
  identical across default, PARDEQ=0, MINCORE=1 and PREAD=0.  Same bytes/dequantizer, so output and PC checkpoints are unchanged;
  measured PLE gather 1.02 s -> 0.36 s per 1024-token chunk (4k super chunk
  wall ~34.97 -> 30.90 s).

The profile fields and env switches pin measured A770 choices; a change to
the 104 GiB geometry (`hc_low_rank=320`) or other cards falls back to the
generic grouped-int8/up paths.  The decode kernel stack remains launch/queue
bound on the 35B (the weight-stream roofline is ~125-165 tok/s versus the
~45-56 tok/s measured; the decode graph removes host submission, and the
cooperative/occupancy work removes or hides launches).  Do not read the
historical ~14-22 tok/s graph regression as current: that was the phase-local
attention-index bug, fixed and covered by `test_q4_graph` (`max|diff|=0`).

### 4.6 Multimodal and the shared chunker

The text GGUF has no vision/audio tensors; towers are separate mmproj GGUFs.
qwen4exp declares `spec.multimodal = true` with `vision = qwen3vl` (the same
`qwen3vl_merger` tower/projector as the 27B, `projection_dim` 2560 = text
`n_embd`) and `spec.mm_owned_prefill = true`.  `generate_impl` calls
`q4_prefill_mm` for the whole expanded prompt; `q4_prefill_common` is the
shared chunker: full `kMaxT` rows use mode 2, the tail uses mode 1, and each
chunk slices `mm->mrope`/`mm->img_row` with `mm_write_step` so an image block
may span rows without shifting a position or embedding row.  With
`mm == nullptr` the text path is the same layout/positions.  The decode loop
sets `mm_decode_rope_` so the forward's `step_info` reset keeps the per-step
M-RoPE row; text-only runs and `reset_state` clear it.  Media tokens are
embedding rows (`img_embd[img_row[t]]`) and bypass `tok_embd`.

A prompt with media rows but no encoder output throws a clear error (`missing
--mmproj`/`--audio-mmproj`); at startup a tokenizer lacking image/video/audio
pad tokens prints one `[mm]` line so a media request fails at expansion rather
than in the forward.  `test_mm_step` (hermetic) pins the slice, a chunk
boundary inside an image block and the error paths.  Vision VRAM is a real
constraint: the projector blob is ~866 MiB on the primary card.  On 2x16 GB use
a smaller bank (e.g. `--moe-vram-mb 12000`, measured dev0 own 13.15 GiB) for
multimodal; a 17500 bank plus the projector can fault in the first vision
kernel.  Media prompts take the single-sequence `generate_mm` path and bypass
the prefix cache.

### 4.7 Prefix-cache checkpoint

The generic checkpoint blob holds the GDN/conv state.  qwen4exp appends its
own host state to the same numbered checkpoint slot (`pc_extra_floats`,
`pc_serialize`/`pc_deserialize`, `pc_restore`):

* **PLE rolling history** — the last `(ple_conv - 1) * ple_ngram` normalised
  rows (right-aligned) plus the previous-token ring.  A boundary's history is
  reconstructed from the chunk's `normed` rows and the pre-call slot copy, so
  no extra kernel is needed.
* **QSA indexer pool and ring** — the raw 128-wide indexer keys, which are not
  in the paged KV and cannot be recomputed without the prefix hidden states.
  The sparse-prefill device selector snapshots its device pool/ring into a
  per-layer pinned buffer asynchronously (no mid-layer wait), and
  `q4_forward_impl` converts the pending layers into the checkpoint slot after
  the layer loop; the host fallback/`qsa_apply_update` path snapshots the host
  state.  The serialized record carries the pool/ring for every attention
  layer.  On a long prompt only the latest `pc_max_states` grid boundaries are
  captured, matching the retained checkpoint window and avoiding repeated
  snapshot/eviction work for boundaries that would be evicted before the prompt
  finishes.
* There is **no host attention mirror**.  The host sparse fallback gathers and
  dequantizes the selected rows from the same paged KV pool the device path
  reads, so a quantized KV type resumes exactly.  Restore calls
  `qsa_reset_slot` and installs the host pool/ring; the device pool is
  handed off lazily on the first sparse decode.  Prefix-cache capture runs the
  same device prefill selector, sparse attention, and if available device PLE
  epilogue as a no-PC run; cold PC prefill therefore matches a no-PC prefill.

The prefix-cache capture/restore is exact for the model-owned extras: a
warm PP resume (including QSA ring/pool, PLE history and GDN/conv state) was
verified bit-identical to the cold PC run at 4k and 128k (f16 and i8 KV).
`test_q4_pp` asserts that equality, plus slot reuse, mixed prompts and
cancellation cleanup; its `TEST_Q4_PP_BIG=1` mode runs the 128k acceptance
case.  The capture path intentionally routes captured chunks through the host
PLE epilogue and host QSA selector, which is a deterministic near-tie
difference against a no-PC run.

A checkpoint resumes only at **qwen4exp's own chunk boundaries**
(`kMaxB*kMaxT` = 1024 tokens, or `PF_Q4_PF_CHUNK` when the bank is active):
the suffix must be prefilled with the same batch M as a cold run, so each
internal chunk commits its end boundary and `pc_admit` only accepts those
prefixes.  A prompt shorter than 1024 has no resumable prefix.  The server
reports resumed tokens in `usage.prompt_tokens_details.cached_tokens` /
`prompt_cache_hit_tokens`.  Measured resume times and checkpoint sizes under
their historical build/conditions are in [`../PERFORMANCE.md`](../PERFORMANCE.md)
§4.4; the mechanism is unchanged.

## 5. QSA

### 5.1 Exact KV, dense equivalence and selector state

The main K/V is always **exact per-token paged storage**.  QSA pools only the
indexer keys: `idx_kpool = 4` raw keys per pool (from
`attention.compress_ratios`, read as `q4_hp(hp).idx_kpool`; every pool
expression uses `qsa_pool_div`/`kp`, with a grep guard against hard-coded
`/4` arithmetic).  The selector keeps the top `idx_top_k = 2048` keys as
`idx_top_k / idx_kpool` = 512 selected pools of 4 for each query, plus the
incomplete tail; each selected pool expands to its full per-token K/V cells,
which are attended with the normal paged-attention kernels.  QSA is enabled
only when `max_seq > idx_top_k`,
`idx_kpool > 1`, `idx_top_k > 0`, `idx_n_head > 0`, and `!PF_Q4_NOQSA`; at
`--ctx 2048` it is off and dense attention is used for the whole context.

Up to 2048 keys the selector covers every key, so dense attention is exactly
equivalent.  Above it the selector runs and selects the canonical rank order
(score descending, pool index ascending), including ties; the host selector
uses `std::partial_sort` with ggml's comparator, and the device kernels
implement the same canonical rule.  The cache stores the **raw** indexer key
(the reference pools raw keys before `k_norm`+RoPE), a host `slot_state` pool
and ring per (attention layer, slot).  The fixed 4/8/... pool width is a
loader fact, not a literal.  Selection sets are exact on the measured cells;
sparse device prefill/decode attention is bit-identical to the gather path
for f16/i8 and near-exact for A770 i4 DPAS/scalar HPT2 (`rel≈3.8e-4` DPAS,
`max|diff|≈1e-5` HPT2; see §5.2), while dense <=2048-key output is byte-identical.  `PF_Q4_QSADBG`
and the `PF_QSA_*` dump variables are diagnostics.

### 5.2 Device selector, sparse prefill and decode attention

Current QSA uses device indexer/selector/attention wherever the shape and KV
type qualify, with host fallbacks:

* **Indexer projection** (`PF_QSA_IDX_DEV`, default on): the BF16 indexer
  projections and q `norm`+RoPE run on the card from the live `mixed`
  activation; only the 2.5 KB `iq`/`ik` result is copied to the host for the
  host pool/selector path.  The q-norm/RoPE kernel is one work-group per head
  with per-dimension threads: the RMS sum stays in the host's serial order on
  lane 0 (bit-identical) while RoPE pairs run in parallel; the full indexer
  call drops from ~70 us to ~40 us/layer.  `PF_QSA_EARLY` (default on) issues
  the `mixed` D2H right after `hc_mix` and the `sel` H2D without a host wait,
  overlapping the layer's QKV/rope chain.
* **Sparse prefill selector on the device** (`PF_QSA_PF_SEL_DEV`, default on
  when dev-attn/indexer caps allow): `qsa_indexer_batch_launch`,
  `qsa_idx_update_batch_launch` (parallel pool completion), `qsa_score_rows_launch`
  and `qsa_topk_rows_launch` run the whole sparse chunk on the device; the
  device ring/pool owns the slot while it runs and the host `slot_state` is
  synced back lazily (`qsa_idx_sync_host`) before the host selector/update
  reads it.  The selector/update kernels are KV-type independent; i8/i4 are
  supported.  Per-layer f16 device pools are the default while they fit;
  the layout is chosen dynamically at startup from each device's free memory
  after KV/dense/activation allocations, comparing the full per-layer QSA
  footprint (slot pools plus the whole-chunk score scratch, `R` rows x all
  pools) against the full raw expert bank, head-split half and bank reserve.
  If any device cannot hold that, the host keeps the pool authoritative,
  updates it from the device's raw keys, and stages the current layer's pool
  into one per-device f16 buffer (`kQsaSelRows = 8` tiles, with
  `PF_QSA_PF_WAVE` default 8 and `PF_QSA_PF_NSP` override).  Measured 512k /
  4 slots: per-layer fits (+1.2-1.8 GiB margin) and runs 3008 tok/s cold vs
  2393 staged; 1M / 4 slots is short (-0.6/-1.2 GiB) and stages.  At 128k
  the per-layer path is 1232 tok/s vs staged 907 tok/s (+36.5%).
* **Sparse prefill attention — direct selection** (`qsa_attn_direct_launch`,
  `PF_QSA_DIRECT`, default on): each attention warp resolves a selected key
  (`sp = sel[r][kk]`, block `src_table[sp/32]`, offset `sp%32`) directly from
  the paged KV rows, using the classic per-(row, head, split) arithmetic and
  key order.  Partials are bit-identical to gather + classic attention for
  f16/i8 (`max|diff|=0`) and for the scalar i4 HPT2 fallback to ~1e-5; the A770
  i4 DPAS default is near-exact (`rel≈3.8e-4`) from its 32-dim int8 query
  quantization.  `test_kernel_units_moe_qsa` pins all f16/i8/i4 arms with
  non-identity source table, ragged counts and block crossings.  The direct,
  indexer-batch and fused softmax+pack kernels use `grf_size<256>` +
  `sub_group_size<32>` kernel properties (`grf_kernel_sg32`) and are
  spill-free; paired A/B measured +13.8% 16k and +25% 128k cold prefill and
  +1.2-2.0% 4k decode (see [`../hardware/arc-a770.md`](../hardware/arc-a770.md)
  §4.11).  It covers f16, i8 and i4 when `head_dim == 256` and K/V dtypes are
  equal: i4 rows are packed nibbles (loaded through `i4_ld4` in the scalar
  path) and both K and V apply the per-32 f16 scale plane; i4 scalar fallback
  defaults to HPT2 (two query heads sharing one K/V unpack, `max|diff|≈1e-5`)
  and classic-order V2 off (`PF_QSA_I4_HPT`, `PF_QSA_I4_V2`).  **Mixed K:V and
  unsupported geometries keep the compact gather fallback**
  (`qsa_gather_rows_launch` + classic attention), and `PF_QSA_DIRECT=0`
  restores gather for all.  The model-free 16k-shape probe measured f16
  67.2 -> 27.4 ms/attention layer and i8 56.8 -> 35.1 ms (gather + attention
  + combine vs direct + combine).  Both host-selected and device-selected
  prefill entry points use it.
* **i4 direct attention: 32-key mixed s8×i4 DPAS K + f16 DPAS P×V
  (`PF_QSA_I4_DPAS`, A770 profile `attn.qsa_i4_dpas=1`):** the embedded
  `qsa_i4_dpas.cl` kernel (128-GRF, 8 warps/EU; 256-GRF measured slower)
  processes 32 keys per work-group: four SG8 subgroups each compute an 8-key
  K-score tile with `intel_sub_group_i8_i4_matrix_mad_k32` (M=8 query heads
  of one KV head, N=8 keys, K=32 per-32-scale group), softmax runs four-way
  across subgroups, and V accumulation uses f16 DPAS
  `intel_sub_group_f16_f16_matrix_mad_k16` (per-key/group probabilities
  rounded to f16, V i4 nibbles exact) instead of scalar lanes.  Signed i4
  nibbles are consumed directly (no +8 bias); K uses the same per-32 int8
  query quantization as i8 DP4A.  Remote A770 (320 rows, nsel=2051, 16
  heads/2 KV): prefill **3.163→1.511 ms (2.09×)**, +flat-combine
  **3.374→1.704 ms (1.98×)**; decode nsp96 **46.3→35.9 µs**, +combine
  **72.1→61.1 µs**; correctness vs classic rel 5.20255e-4 (baseline
  5.20193e-4), unit test rel=3.84e-4, `test_decode_vs_prefill` i4 all OK.
  ≈425 MB/call at 1.511 ms ≈281 GB/s, near the ≈310 GB/s vectorized read
  ceiling.  Pure int4×int4 K64 builtin is silently dropped by IGC on DG2
  (0 DPAS in asm); query-i4 quantization gave rel 7.7e-3 and no gain, so
  mixed s8×i4 + i8 query stays default.  `PF_QSA_I4_DPAS=0` restores scalar
  HPT2.  nsp sweep confirms nsp=8 optimum; `PF_ATTN_COMBINE_VEC=1` is an
  opt-in float2 flat combine (0.139→0.137 ms, default off).
* **i4 dense-prefix attention (`PF_ATTN_I4_DPAS`, default profile
  `attn.qsa_i4_dpas=1`):** the QSA dense prefix / short-context full
  attention for hpg=8, head_dim=256, i4/i4 takes `qsa_i4_dense_dpas` from
  `attn_launch` (same embedded module, 128-GRF, 0 spill) with `step_info`
  driven rows/tpb/pos/slot/active and classic fallback for unsupported shapes
  (`PF_ATTN_I4_DPAS=0`).  Isolated 1024-token chunk: **4.263→0.945 ms**
  (maxkv1024 4.5×), **12.861→2.427 ms** (maxkv2048 5.3×); full model 2048
  dense prompt prefill **0.758 s / 2683 tok/s** vs 1.271 s / 1605 (1.68×),
  and 4k prompt at 512k ctx / 3072 cap **1.493 s / 2572.6 tok/s** vs 4k f16
  reference 1.510 s / 2546.3 tok/s.  Partials rel 3.62e-4; non-identity
  block tables, partial/inactive rows and empty splits covered by
  `test_kernel_units_attn2`.
* **i8 K dot DP4A (`PF_QSA_I8_DP4A`, A770 profile `attn.qsa_i8_dp4a=1`):** the
  i8 direct kernel was instruction-bound (16k sparse attention 22.6 ms/layer
  vs f16 13 ms).  Each warp now quantizes its query per 32-dim group
  (absmax/127, packed int8) once per row/head; per selected key the K dot is
  two `dp4a_s8s8` on raw int8 K words scaled by `q_group_scale * k_scale`, while
  V still accumulates in f32 with the i8 scale.  K conversions are gone: i8
  sparse attention 22.6 -> 17.0 ms/layer at 16k, 128k i8 cold prefill
  2803 -> 3166 tok/s (+12.9%), decode tg +0.7%.  Quality vs the exact
  f32-scaled i8 K path on the 3x8k docs chunk: PPL delta +0.0008 (6.7289 ->
  6.7277), 594 near-tie flips, **0 confident flips** (`--reference` dump); the
  model-free unit pins the dp4a arm to rel <= 1e-2 (measured max|diff|=0.0089,
  rel=0.0065).  `PF_QSA_I8_DP4A=0` restores the exact f32-scaled i8 path; f16
  KV takes the unquantized branch.
* **Long-context selector kernels (current defaults).** The selector score
  kernel uses `PF_QSA_SCORE_TILE=2`: R=8 rows × P pools per work-group, with
  the f32 pool tile in SLM converted once per WG and the 4-head query row in
  registers.  A770 profile `attn.qsa_score_p=32` (`PF_QSA_SCORE_P=16/32/64`)
  halves the 32 KiB SLM tile to 16 KiB for more resident WGs (score 0.94 ->
  0.73 ms/layer at 16k, 64k cold/warm pp +1.4%/+1.8%; arithmetic per pair
  unchanged).  Flat sparse prefill caps the split count at 4 on the A770
  (`PF_QSA_PF_NSP` overrides; i4 DPAS defaults to 8), and the direct path
  defaults to the hardware-exp/fma online-softmax V2 for f16/i8
  (`PF_QSA_DIRECT_V2=1`; i4 scalar fallback profile default is classic order 0,
  V2 on/off measured equal on i4 within noise).  These cut serial
  64k prefill 1538→1751 tok/s and 128k 1246→1429 tok/s (+14–15%) with
  identical generated tokens; the selector pool is **f16**, so an int8
  selector is a separate quality-sensitive approximation, not a layout change
  (an in-SLM int8 dp4a score prototype measured no faster than f32 tile=2).
* **Decode selector and attention.** Every sparse decode position
  (`pos+1 > idx_top_k`, hence `pos >= policy.qsa_sel_dev_depth = 2048`) uses
  the recorded device selector graph; the host selector remains only as the
  explicit fallback (`PF_QSA_SEL_DEV=0`, or `PF_QSA_SEL_DEV_DEPTH` above the
  position).  At/above 2048 the per-(layer, slot) raw key ring/pool lives on
  the card; `qsa_idx_handoff` copies the host pool/ring once at the first
  sparse decode token, `qsa_idx_update_launch` handles the token update, and
  `qsa_score_launch` + `qsa_topk_launch` select on the device.  Switching
  4k-class sparse decode (4290-token prompt, ctx 8192) from the ungraphed
  host-selector path to the device-selector sparse graph measured 27–28 ms vs
  18.7–19.1 ms/token on a CPU-contended box; idle-host device chain cost is
  within noise of host but has no per-token host submission/selection cliff.
  `qsa_score_launch` reads each pool row once for all 4 heads with half8
  loads in the original k order; the update kernel parallelises the
  kp-boundary average/norm/RoPE with the same arithmetic order.  Both decode
  entry points (`qsa_devattn_run` host-selected and `qsa_devattn_run_dev`
  device-selected/graph) use `qsa_attn_direct_launch` for f16/i8/i4 when
  `head_dim == 256` and K/V dtypes match; it takes the key count from a fixed
  scalar, the row counts, or the device `qsa_dyn_info` (sparse graph) and
  fills the scratch `step_info` that `attn_combine` reads from warp 0.  QSA
  sparse decode splits use `attn.qsa_dec_nsp` (A770 96; `PF_QSA_DEC_NSP`
  overrides, 0 falls back to `dec_splits`).  A host-selected sparse decode
  uses the host selector only; the device selector is the path captured by
  the sparse decode graph.

### 5.3 Top-k, staging handoff, lazy scratch and sparse decode graph

* **Exact top-k.** `qsa_topk_launch` is a single-work-group exact radix
  select using per-warp 256-bin histograms (<=32 KiB SLM at WG1024), early
  exit when a bucket's cumulative count equals the remaining rank (the cutoff
  low bits stay zero, so the selected count is exact), and a fused
  gather-to-SLM + 512-element bitonic sort + `sel` expansion; identity
  selection (`n_top >= n_pool`) is a single-kernel fill.  The profile field
  `attn.qsa_topk_single_max_pools` (A770 32768 pools = 128k depth;
  `PF_QSA_TOPK_SINGLE_MAX`, `PF_QSA_TOPK_PAR=0`, `PF_QSA_TOPK_WG`) selects the
  single-WG form up to the crossover and the parallel multi-WG exact radix
  (`qsa_topk_par_launch`, global 256-bin histograms + finalize + parallel
  gather) above it.  Both produce the same canonical selected set/order;
  `test_kernel_units_moe_qsa` covers exact ties and the dynamic variant.
* **Staged prefill handoff.** On the staged (`pf_staged`) path the device
  prefill selector writes the full f16 pool into the slot's device pool and
  sets `idx_slot_dev::pool_synced`; the first sparse decode handoff then
  skips the O(pos) host-to-f16 conversion and pool H2D and sends only the kp
  ring.  `sync_host`/slot release clears the flag.  At 128k this removes 84
  MB of H2D and ~42M host conversions.
* **Lazy scratch.** With direct f16/i8/i4 attention covering decode and prefill,
  `qsa_devattn_ensure` does not allocate the compact gather pool; a new
  `qsa_compact_ensure` allocates it only on the mixed/bf16/f32 or
  `PF_QSA_DIRECT=0` fallback.  The per-layer pinned prefill staging
  (`hsel`/`hcnt`, 8.13 MiB/layer = 81.3 MiB for the 35B's 10 attention layers)
  is allocated only on the host-selector prefill fallback
  (`qsa_devattn_hsel_ensure`); decode non-early selection uses the existing
  `dsel_stage` buffer.  At 512 context this saved 66 MB total (33 MB/card);
  the staged/pool scratch is still sized to the full context up front so a
  long run never reallocates every chunk.
* **Recorded sparse decode graph** (`PF_Q4_DEC_GRAPH_SPARSE`, default on).
  When QSA is on, sparse (`pos+1 > idx_top_k`), the device selector/attn/
  indexer paths are active, `pos0 >= qsa_sel_dev_depth`, pool geometry is
  valid (`kp > 1`, top_k % kp == 0, head_dim 256) and KV is equal f16/i8/i4,
  `q4_build_decode_graphs` calls `q4_prepare_sparse_decode` to hand each
  layer's pool/ring to its device, then records phases with fixed grids
  (`n_pool + max(n_pool/16, 64)`, capped by scratch) and a per-device
  `qsa_dyn_info` H2D node carrying `pos/n_vis/n_pool/n_top/n_sel/kp` from
  `qsa_dyn_fill` in the prologue.  The graph drops and re-records on pool-cap
  growth, slot change, sparse/dense regime change or `qsa_reset_slot`; build
  failure falls back to direct launches.  `PF_Q4_DEC_GRAPH_SPARSE=0` and
  `PF_QSA_SEL_TIME` disable it.

### 5.4 MTP verify integration and rollback

The MTP verify is a mode-2 forward with `inf->mtp_dt = 1` and a per-layer
snapshot path.  Current behaviour:

* **Device selector allowed with `pc_active` for verify.** The verify sets
  `pc_active=1` for its snapshot map; `qsa_attention`'s device prefill
  selector check allows `pc_active` when `inf->mtp_dt` is set, so long-context
  verify runs the device selector/update rather than falling back to the
  per-layer host selector.  `mtp_v` also skips the deferred dense update.
* **Verify direct attention (`PF_QSA_VFY_DIRECT=1`).** For verify rows
  (`n_tok <= 9`) the dense-masked XMX-f16 sparse path pays fixed per-block
  launch/epilogue cost for a tiny row count; the verify path skips it and
  uses the selected-key flat direct kernel with a depth-fit split count
  (`PF_QSA_VFY_NSP` overrides).  At depth 3098, n=5 verify attention/forward
  measured 50.12 → 35.98 ms (−28%) with identical 16-token output.
* **Dense below the budget, QSA above.** In `q4_mtp_generate`, if
  `prompt + max_tokens + k + 4 <= idx_top_k` the run disables QSA and uses
  dense attention (mathematically identical to the selector and no indexer
  state to maintain).  Above that budget it uses QSA if the device prefill
  selector is available, the pool is **not** in the staged layout,
  `head_dim == 256` and KV is equal f16/i8/i4; otherwise it prints one line
  and falls back to plain decode.  `PF_Q4_MTP_QSA=1` forces QSA,
  `PF_Q4_MTP_QSA=0` or `PF_Q4_NOQSA=1` forces dense.  The main path no longer
  sets `PF_Q4_NOQSA=1` for `--mtp`; `q4_alloc` no longer disables QSA for
  `mtp_on`.
* **Update-only below the selector budget.** When `mtp_v` is true but the
  verify rows do not cross `idx_top_k` (`need=false`), the device path still
  runs the indexer update-only phase so the indexer ring/pool stays
  consistent with later positions, then returns dense.
* **Ring rollback.** The verify writes `n = k+1` rows at `pos0..pos0+k`; with
  `kp = 4` the last kp rows overwrite every ring slot, including the accepted
  row 0.  `qsa_attention` snapshots each attention layer's pre-verify ring
  (`kp * idx_head_dim` f16) and the verify rows' raw indexer keys
  (`rows * idx_head_dim` f32) — ~42 KB total on the 35B.  On a partial accept
  `qsa_mtp_verify_rollback(j+1)` restores the pre-ring and re-applies the
  accepted rows through `qsa_idx_update_batch_launch`, recomputing accepted
  pools; pools completed only by rejected rows are recomputed by the next
  verify before selection.  On an all-accept no rollback is needed.
* **Selftest save/restore.** `PF_Q4_MTP_SELFTEST` saves and restores the whole
  QSA slot state (host pool/ring and per-layer device pool/ring) around its
  same-state plain reference, which otherwise advances the indexer past the
  prompt.  `qsa_reset_slot` flushes pending updates and releases every layer's
  host/device state for the slot.

## 6. Long context, memory and residency

### 6.1 KV auto tiers and 1M

KV precision is selected from context and model size by `policy.kv_tiers`
(explicit `--kv-type`/`PF_KV_TYPE` always wins): the 104 GiB model keeps f16;
the 35B uses f16 <= 64k, i8 above 64k, i4 above 256k.  `prefer_f16_kv` keeps
f16 as the default when no tier/key override applies (the i8 per-key
dequantisation in the un-graphed attention path decays deeply with context).
`--max-slots` bounds concurrent sequences and the per-slot recurrent state and
QSA pools.

The 1M-context 35B deployment (`docker/router.qwen4-35b.json`) uses i4 KV
(`kv_cap_mb 6144`; ~5.1 GiB total KV), the balanced
`0-19:gpu.0,20-39:gpu.1` split, `--max-slots 4`, `--engram-ram-mb 65536`, and
`PF_HEAD_U4=0`/`PF_MOE_DOWN_I8=0` to leave VRAM for the hot expert bank.  With
the A770 native raw Q4_K/IQ4_XS gate/up default (no fused u4 store) all 40
layers are resident; trimming `--kv-cap-mb 5184` frees enough for the 4 slots to
hold all 256 experts/layer and PP auto-on (see §6.3; measured cold 4096
prefill 2578 tok/s, device free memory 724 MB).  At 6144 the hot bank holds
~251/256 per layer.  QSA decode selector/attention buffers are allocated before
the expert bank is sized (allocating them after bank sizing OOMs at long
context).  The split LM head and model-owned MTP draft state are now prewarmed
**before** the bank is sized so the bank sees their real footprint.
If the selected/auto KV type (including explicit `--kv-type f32/bf16/f16`)
leaves too little room for the full bank plus draft, `kv_downgrade_for_mtp()`
steps K/V down (f32 -> f16 -> i8 -> i4, bf16 -> i8) before bank allocation,
rebuilding the still-unused KV pool and updating device/PC byte accounting
(`[kv] MTP memory adaptation ...`; `PF_KV_MTP_ADAPT=0` disables).  At i4 (1M
context) nothing lower exists: the draft is freed and the model runs plain
decode with the full bank instead of failing the MTP prewarm.  MTP block
planning allocates only prompt blocks up front and grows the table per verify
cycle via `ensure_block_headroom(pos, k+1)` (capped at `max_seq-k-1`), so a
near-limit prompt no longer over-reserves prompt+max_tokens+k+slack; prompt
block exhaustion releases partial blocks and retries once after the same KV
downgrade.  The full 1M prefill is on exact per-token KV, not a pooled
approximation; pooled main K/V was measured to lose request facts and was
removed.

### 6.2 Long-context QSA measurements

The current 512/4k/16k/64k/128k depth, concurrency and drafter-off/on tables
are maintained **in place** in [`../PERFORMANCE.md`](../PERFORMANCE.md) §5;
older depth sweeps and pre-PP/QSA campaigns are archived in
[`../history/qwen4exp-performance.md`](../history/qwen4exp-performance.md).
Current operating points measured on 2x A770 AOT `acm-g10`, oneDNN 2026.1,
layer map 0-19/20-39, `PF_PREFIX_CACHE=0`, greedy:

* Prefill scales with context: at 4k PP auto runs 4x1024 chunks (~1.5x serial);
  at 64k/128k PP auto runs 62/124 chunks (~1.9x serial).  Prefix-cache-on cold
  PP is slower than PC-off because capture routes chunks through the host PLE
  epilogue/host QSA selector, but still 1.24x/1.61x/2.01x vs serial PC at
  4k/64k/128k; warm hits resume the suffix with the same state.
* Long-context QSA selection/attention is the dominant depth-growing cost:
  post-optimization 64k is roughly sparse attention 29%, selector 6%, routed
  experts 33%, HC 14%, GDN 13%.  The selector layout is chosen dynamically
  from free memory (per-layer if the whole-chunk score scratch still leaves
  room for the full raw expert bank + head split + reserve; otherwise
  staged).  At 512k/4-slot per-layer fits (+1.2-1.8 GiB) and is ~26% faster
  cold than staged; at 1M/4-slot it is short and stages.  At 128k per-layer
  fits and is 36.5% faster than staged.  `PF_QSA_PF_STAGED` forces either
  path for A/B.
* Decode is depth-flat in the short-to-128k range once QSA direct sparse
  attention, parallel indexer norm/RoPE, fused top-k, sparse decode graph and
  lazy scratch are active; see PERFORMANCE §5 for the current tok/s by depth.

### 6.3 Expert bank placement, u4 bank and startup

The generic three-tier `moe_cache` is inactive (`moe = runtime_bank`); the q4
forward allocates its own banks:

* `--moe-vram-mb` budgets per-device banks (`PF_Q4_PERDEV_R=1`); slots per
  layer are per device because the cards can own different layer counts.
  `auto_capacity` with no explicit budget fills each card to the capacity
  clamp.  The budget is clamped to free memory after a reserve; an
  under-covered partial bank drops non-resident experts and warns.  The bank
  carries a per-expert LRU for partial banks, calibrated from the first
  prefill's routing; the full-bank path uses `q4_full_`.
* **Full residency** (`policy.full_residency_slotmap`, `PF_Q4_FULLRES=1`): a
  layer whose per-card slot count reaches the expert count uploads expert e
  into slot e once and uses a **static identity slot map** for prefill and
  decode.  No router ids reach the host for that layer and no per-chunk
  re-upload occurs.  If the model is fully resident, the pinned host expert
  source is released after init (`PF_Q4_PIN_KEEP=1` keeps it; CPU-miss/FFCMP
  oracles imply keeping it), and the upload staging ring is skipped when no
  layer needs runtime LRU/on-demand u4 uploads (`PF_Q4_STAGE=0` keeps the
  pageable path for A/B).
* **Link-aware expert-slot skew** (`policy.link_aware_bank`, default on; probe
  in `src/device/h2d_probe.cpp`): when the routed-expert bytes exceed total
  GPU memory and no explicit `--layer-map` is given, startup measures each
  card's pinned H2D bandwidth (64 MiB copy, one warm-up + best of three), and
  tilts the auto layer split and finite-budget slot shares toward the slower
  link (clamped at `kMaxSlotSkew = 2.5`).  The sysfs link width is not an
  input (idle A770 reports x1/2.5 GT/s).  `--no-expert-link-skew` or an
  explicit layer map disables it; on the 2x A770 host the measured ~1.9x ratio
  turned the 104 GiB default 24/24 into 17/31 and improved the measured
  prefill/decode cells (see [`../PERFORMANCE.md`](../PERFORMANCE.md) §4.4,
  conditions there).
* **Native raw gate/up (A770 default)** (`moe_dpas_raw4_ocl.cl`,
  `moe_raw_gemv.cpp`): raw 144-byte Q4_K and 136-byte IQ4_XS superblocks are
  read directly, with no fused-u4 expansion copy.  Prefill runs the OpenCL/L0
  SG8 DPAS fused gate/up+SiLU kernel (`moe_dpas_ocl_gate_up_q4_layer_launch` /
  `_iq4xs_`): Q4_K reads the shared 32-byte qs chunk with low/high nibble
  groups, IQ4_XS expands its split-half codebook through a packed two-value
  LUT; defaults are Q4_K MT2/NT4 256-GRF (0 spill) and IQ4_XS MT4/NT2
  128-GRF (1504 B spill, 2× occupancy tradeoff).  Decode runs the fused raw
  GEMV+silu+per-32 quant kernel `moe_raw_gateup_siluq_launch` (bit-compatible
  CSR output contract with the u4 decode kernel, optional router-ordered grid).
  Raw gate/up device bytes are exact GGUF bytes: 9094 MiB total (5635 dev0 /
  3459 dev1 at the 20/20 map) versus 10240 MiB (6400/3840) for the fused u4
  bank — 1146 MiB saved, with no offset/scale plane duplication.  Measured
  512k/4-slot cold 4096 prefill is 3775 tok/s raw vs 3704 tok/s u4-bank
  (warm 6997 vs 6651), and the freed memory lets the 1M/4-slot configuration
  recover 40/40 residency + PP with `--kv-cap-mb 5184`.  `PF_Q4_DPAS_OCL_Q4`
  / `_IQ4=0` and `PF_Q4_RAW_DEC=0` restore the legacy raw fallbacks for A/B.
* **u4 gate/up bank** (`policy.u4_expert_bank`, `PF_Q4_U4BANK`): Q4_K or
  IQ4_XS gate/up planes repack into the fused u4 device store (15-bit nibble /
  codebook indices).  It is **capacity-gated per device** in
  `setup_moe_u4_bank`: the whole-expert-set device bytes are measured against
  free memory after KV/activation; the 35B packs (~5.4 + 4.8 GiB), the 104 GiB
  file on 2x16 GB does not (needs ~19/28 GiB) and keeps raw routed experts
  with a log line.  This is not a size tier: the same file can pack on a box
  with more per-device memory.  A770 now defaults to the native raw bank;
  `PF_Q4_U4BANK=1` forces this fused store for A/B (and stays the default on
  profiles without the DPAS OCL raw kernels).  IQ4_XS layers 0-7 use the
  signed codebook grouped-DP4A path (`dp4a_s8s8`, `dmin=0`, `d*(ls-32)` scale)
  rather than the fp32-lane fallback.  On-demand u4 (`PF_Q4_U4_STAGE=1`) is an
  experimental, default-off slot-bank path for high-bandwidth links; it packs
  raw gate/up on the CPU during H2D and is bit-identical on the 35B but uses
  a different accumulation order on the 104 GiB raw-dp4a path.
* **Uniform 4-bit expert store** (`PF_Q4_U4_ALL=1`, default off): builds one
  per-expert 4-bit plane for both gate/up (fused) and down on each device
  (`q4_setup_uniform_all`, all-or-nothing per device, capacity-gated like the
  u4 bank).  IQ4_XS/IQ4_NL keep their native codebook (cb4, G=32); Q4_K keeps
  its native u4 grid; Q5_K/Q6_K/Q5_1/Q8_0 are re-quantized onto the affine u4
  grid (`common/w4.cpp` generic pack, ~8.2% relative L2 on sampled Q5_K/Q6_K
  rows).  `PF_Q4_U4_ALL_LS=1` (default off) replaces min/max with a
  least-squares affine fit per 32 group (sampled 8.3->7.0% on Q5_K, Q6_K
  7.8->7.3%, synthetic hermetic test `test_w4_ls` 7.86->7.30%); it is
  layout-identical but doubles uniform startup packing (~17->41 s on the 35B),
  and on tested prompts gives the same first-divergence points and margins, so
  it stays opt-in.  The down plane uses the existing single-plane u4 layout: decode runs
  `moe_u4_gemv_launch`/`moe_cb4_gemv_launch` (`top_k=1`), prefill runs the A770
  direct-pair DPAS variant `moe_dpas_ocl_down_u4_layer_launch` (or grouped
  `moe_grp_u4_launch(..., single=true)`), and gate/up keeps the existing u4/cb4
  decode/OCL/grouped kernels.  Layers are marked full-resident with identity
  slot maps; `q4_build_down_i8` skips them.  On the 35B this replaces the raw
  down planes, raw Q5_K gate/up planes and optional down-int8 store:
  19200 MiB = 18.75 GiB device bytes (12.5 GiB gate/up + 6.25 GiB down) versus
  18.77 GiB raw routed bytes (0.08% smaller) and 23.2 GiB of default device
  expert stores + 13-layer down-int8 (~19% smaller); measured `PF_MEM_REPORT`
  driver-free rises from ~0.6 GiB to ~2.8-3.1 GiB per card.  On one 16 GB card
  the 19200 MiB store does not fit and the code logs a fallback to the default
  partial bank (137 of 256 experts/layer).  On the combined L0+uniform build,
  same-branch warm 4302-token prefill is 3307->3439 tok/s (+4%) and the warm
  64-token cell 2.68->2.53 s (-5.6%); cold prefill 1731->2177 tok/s (+26%,
  noisy but uniform faster in every paired run).  Server prefix-cache-on cold
  4302-token prompt is 1391->3285 tok/s prefill and warm cache_n=4096
  306->287 ms, cold/warm text identical.  Quality across six prompts (short
  TCP/UDP, 4290-token docs, C++ reverse, math reasoning, sky explanation,
  translation): code and translate argmax identical for 32/32 tokens;
  math/chat first flip at off-path top1-top2 margins 0.27/0.37, docs step 1 at
  1.32, short step 10 at 0.45 (all <2 near-tie; no confident >=2 flip,
  coherent output).  Off-path logits also jitter run-to-run enough to flip a
  0.26-margin token (offA/offB), so near-tie flips are within existing noise.
  `--mtp 4` fits both paths; uniform leaves 4765 MiB driver-free vs 1417 MiB
  at ctx 8192 and still loads MTP+64k ctx with 2109/1437 MiB free vs
  700/588 MiB (baseline reserve exceeds free), and warm MTP short-prompt
  repeat 0.923->0.861 s.  Giraffe `qwen4-more` (access/serving/correctness/
  first_output/json/context/consistency/cancellation/tools/sessions/prefix/
  prefill) and sequential `qwen4-thinking` pass identically on=0/1:
  correctness 6/6, JSON 6/6, context recall 6/6, sessions/consistency/tools
  pass, prefix 0/5 repeat misses, identical 194-row cancellation traces
  (8 aborts), first-answer p95 375/378 ms (non-thinking) and 2198/2859 ms
  (thinking); the `prefill` check stays inconclusive as before (timings not
  recognized in that config).  The ~8% weight re-quantization is an opt-in
  trade, not a default store.
  Broader validation: document-mode perplexity on 9422 scored tokens
  (docs/code/math) gave PPL +0.47% and BPB +0.43% with 4 confident (>=2) flips
  in docs and none in code/math; aligned `--protocol llama-perplexity` on
  wiki.test.raw (`--ctx 2048 --chunks 8`, count 8184, no BOS) gives OFF->ON PPL
  5.3362 +/- 0.1468 -> 5.4594 +/- 0.1513 (+2.31%), NLL +186.78
  (+0.02282/token), BPB 0.015319->0.015528 (+1.36%), top-1 agreement 0.9187,
  flips 655 near-tie (<2) + 10 confident (>=2, 0.25% of 3943 confident
  positions), mean/max |dlogp| 0.177/4.399, top-k KL 0.043/3.589 (mean/max),
  JS 0.0098/0.452, token mismatch 0, first divergence position 1030
  (211388->695); OFF-vs-OFF and ON-vs-ON were bit-exact in this run (no
  backend drift).  Aligned wiki evaluates harder/formatting-heavy text and
  strengthens the quality concern, so the ~8% re-quantization remains an
  opt-in trade, not a default store.
* **Q5_K bank** (`policy.bank_q5k`, `PF_Q4_BANK_Q5K=1`): banks the 35B's eight
  Q5_K gate/up layers without a host fallback; without it a 1k-token prefill
  drops from ~856 to 71 tok/s.  The bankable/down-bankable type predicates
  accept Q4_K(12)/IQ4_XS(23)/Q5_K(13) up with Q5_1(7)/Q8_0(8)/Q5_K(13)/
  Q6_K(14)/IQ4_XS(23) down.  Keep these in step with the forward's gate/up/
  down dispatch.
* **Pinned source and I/O.** Banked expert planes are copied into a pinned
  host source (`PF_Q4_PIN_SRC`, default on) with parallel `pread` from each
  shard fd (`PF_Q4_PREAD=1`, 8 workers; serial fallback `=0`), and the bank
  H2D reads that source directly.  The prefault touches only pages that are
  not already pinned/device-resident (`PF_Q4_PREFAULT_ALL=1` restores the
  old every-tensor touch); `PF_Q4_KEEPCACHE=1` (profile default) drops PTEs
  in `page_out_host` but keeps the shard page cache warm.  Shared-memory iGPU
  paths use `PF_Q4_FREE_FILLED` / `PF_Q4_STREAM_SRC` to `MADV_DONTNEED` mmap
  source pages after a fill so host and device do not double-hold them.
  Startup on 2x A770 for the 104 GiB model: 28.0-28.7 s warm, 109.4 s cold
  (page caches dropped), ~5.8 GiB peak RSS; the cold floor is the drive
  (~1.0-1.15 GB/s sequential), not the engine.

### 6.4 PLE engram/disk tier and scratch right-sizing

`--engram-ram-mb` (unset = profile default 4096 MiB; 0 disables) selects a
direct-mapped host-RAM cache of already-dequantised PLE rows backed by the
shared, architecture-neutral `src/engine/engram_cache.{h,cpp}` (also used by
DeepSeek-V4.1 Engram; see design 23).  The table is 320,001,536 IQ4_NL rows
(~28.8 GB, 26.8 GiB / 90 B per row); cache capacity is a power of two (slot
`row & (cap - 1)`, tag is the row id, minimum 1024 rows), and the hit rate is
essentially `cap / rows`.  `q4_ple_engram_options()` in `ple.cpp` maps the
`PF_Q4_PLE_*` env into `engram_options`; `ple.cpp` keeps the 16-gram hash and
calls `engram_cache::gather()` into the historical `q4_ple_emb_` `[token][n_embd]`
layout (row stride `ple_head_dim`; for models where `n_heads*head_dim == n_embd`
this is one contiguous gather, otherwise the wrapper gathers per token).  The
cache is read-only and process-wide; PLE per-sequence history/previous-token
state is still what prefix-cache checkpoints snapshot, never the table rows.
Generic cache options/API: `init(model, wt, head_dim, ram_mb, options)`,
`release/ready/io_mode/hits/misses/capacity_rows`, `gather(rows, n_rows, out,
out_stride_floats = 0)`, `prefetch(rows, n_rows)`.  Direct-mapped installation
keeps the caller's miss order after unique-miss dedup, so collision owners and
hit contents match the serial loop; parallel hit copy uses the reentrant
`par()` pool (no per-gather `std::thread` spawn).  IO selection is static at
`init`: `engram_options::io_policy` is the tri-state `autoselect | pread | uring`
and `table_resident_at_load` lets the architecture wrapper declare a known
resident table (qwen sets it from `PF_Q4_PLE_PREFAULT=1`).  Auto selects
buffered pread/mmap when `cap_ >= table_rows` (full-table RAM tier) or
`table_resident_at_load`, else disk-backed io_uring+O_DIRECT with clean
pread/mmap fallback; there is no runtime mincore/page-cache probe or periodic
re-probing.  `select_io_policy()` logs the reason, chosen path and actual
`io_mode()`; `pread=0` keeps mmap precedence over auto/uring.

**Environment mapping (qwen wrapper -> shared options):**

| env | default | shared cache semantics |
|---|---|---|
| `PF_Q4_PLE_PREAD` | 1 | buffered parallel pread when the shard fd is resolved; `0` = mmap dequant path (takes precedence over auto/uring) |
| `PF_Q4_PLE_PREFETCH` | 0 | opt-in `prefetch()` before gather; on the direct path it batches reads/installs rows, on the buffered path it issues `posix_fadvise(WILLNEED)` |
| `PF_Q4_PLE_DONTNEED` | 1 iff `--engram-ram-mb 0`, else 0 | per-row `fadvise`/`madvise(DONTNEED)` after a miss (`POSIX_FADV_RANDOM` is set when the fd is resolved) |
| `PF_Q4_PLE_MINCORE` | 0 | skip pread for mmap-resident rows (`mincore`, ~80 us `mmap_lock` per miss; off by default) |
| `PF_Q4_PLE_PARDEQ` | 1 | dequantize in the parallel pread workers; `0` preads raw rows then dequantizes serially in miss order |
| `PF_Q4_PLE_THREADS` / `PF_Q4_PLE_MAX_THREADS` | 128 / 128 | miss worker jobs, clamped `1..MAX_THREADS` (I/O latency bound; the reentrant pool caps actual threads) |
| `PF_Q4_PLE_HIT_THREADS` | 8 | parallel hit-copy jobs (clamped `1..16`) once `n_rows >= 512`; `1` keeps serial hits |
| `PF_Q4_PLE_IOURING` | unset = auto | explicit `0` forces pread, explicit `1` forces batched io_uring (depth `PF_Q4_PLE_URING_DEPTH`, registered fixed buffers when allowed, clean pread/mmap fallback); auto picks buffered pread when the table is known resident at load (full-table RAM tier or `PF_Q4_PLE_PREFAULT=1`), else io_uring |
| `PF_Q4_PLE_URING_DEPTH` | 1024 | io_uring batch/queue depth clamped `1..4096` (`1024` fixed 8 KiB buffers = 8 MiB); deeper queues keep more sorted cold rows in flight |
| `PF_Q4_PLE_URING_BUFFERED` | 1 | io_uring reads through the buffered shard fd so table rows populate the page cache; `0` opens O_DIRECT for an A/B |
| `PF_ENGRAM_SORT_IO` | 1 | read unique miss rows in ascending file-offset order (destinations/dedup/cache install keep query order); `0` restores query-order IO |
| `PF_Q4_PLE_IO_AUTO` | unset = auto | optional override when `PF_Q4_PLE_IOURING` is unset: `0` disables auto and restores the historical qwen pread default; explicit `IOURING` always wins |
| `PF_Q4_PLE_HASH` | 0 | stays in `ple.cpp`: FNV/sum over each gathered embedding buffer (`[q4plehash]`) |
| `PF_Q4_PLE_PREFAULT` | 0 | stays in `forward.cpp`: startup prefault of the mmap table; also marks `table_resident_at_load` so auto selects buffered pread |

The wrapper keeps `clamp_ram=false` (qwen does not clamp the 4 GiB budget to
25% physical RAM) and `capacity_tag_bytes=4` to preserve the historical
capacity estimate; the shared cache stores int64 tags.  `PF_Q4_PLE_PARDEQ=0`,
`PREAD=0`, `MINCORE=1`, `PREFETCH=1`, cap=0 (`--engram-ram-mb 0`) and the new
io_uring path all produce the same gathered rows as the default path.

**Validation (bench-host 2×A770, AOT Release `acm-g10`).**  Model
`Qwen3.8-Flash-Next-UD-Q4_K_XL` (4 shards), layer map
`0-19:gpu.0,20-47:gpu.1`, `--moe-vram-mb 14000 --max-slots 16 --kv-type f16`,
prefix cache on default, greedy `--temp 0 --top-p 1 --top-k 1`, prompt files
`prompt_real1k.txt` / `prompt_real3k.txt` rendered with the chat template
(1436 / 4301 tokens).  `PF_Q4_PLE_HASH=1` shows bit-identical 1k gathers across
auto cold (uring), forced pread and forced uring: chunk hashes
`d650245b033f0343` (n=1024, sum -56.9295802), `889d0ebd93d0f783` (n=384,
-4.92170095), `622f93d7a4307cc3` (n=28, 5.28281176); output `Based` identical.
Auto decisions log `reason=disk-backed, chosen=io_uring+O_DIRECT` on cold cells
(0/512 sampled shard-4 pages resident before, 0/512 after) and
`reason=table-resident-at-load, chosen=pread` with `PF_Q4_PLE_PREFAULT=1`
(512/512 sampled pages resident after prefault).  PC-on 4k server with auto cold
(uring) and `PF_Q4_HEAD_LOGITS=1`: cold request `cache_n=0 prompt_n=4301`,
warm prefix request `cache_n=4096 prompt_n=205`; both stream
`Based on the provided` and prefill logits
`27775(17.9152) 2(16.0834) 1919(16.0170) 760(14.7606) 332(13.5799)` are
identical (chat template with `enable_thinking=false`); PC exit `hits=1/2
reused=4096 tok captured=4`.  The same server with `PF_Q4_PLE_PREFAULT=1`
(auto -> pread) produced the same cold/warm streams and logits, so buffered
pread and io_uring+O_DIRECT are output-identical on this path.

**Prefill A/B: static auto (current default) vs forced pread / uring (one
process per cell, GPU lock held, same host load; PLE gather = sum of `[q4ple]
idx=...` lines from `PF_Q4_PLEFAULT=1`, full wall = `[gen] repeat`):**

| cell (table state, tokens, decode) | auto gather | auto wall | forced pread gather | pread wall | forced uring gather | uring wall |
|---|---:|---:|---:|---:|---:|---:|
| 1k, cold shard-4 page cache, 1 decode | 711.9 ms | 18.325 s | 1111.3 ms | 18.381 s | 555.4 ms | 17.847 s |
| 1k, prefault warm, 1 decode | 21.8 ms | 17.659 s | 23.0 ms | 18.247 s | 717.1 ms | 17.885 s |
| 4k, cold shard-4 page cache, 4 decode | 1648.8 ms | 41.322 s | 1790.9 ms | 39.791 s | 1882.0 ms | 40.248 s |
| 4k, prefault warm, 4 decode | 40.3 ms | 37.982 s | 41.6 ms | 38.060 s | 1509.5 ms | 39.452 s |

Cold cells dropped shard-4 page cache via `posix_fadvise(DONTNEED)` and
sampled 0/512 pages resident before the run; prefault cells read all 512/512
sampled pages after startup prefault (prefault startup is outside `[gen]
repeat`).  Auto cold selects io_uring+O_DIRECT, auto warm selects buffered
pread, and the auto gather matches the corresponding forced path.  Cold 4k
uring-mode cells showed 1.4-3.4 s gather variance under concurrent host I/O
load (pread 1.76-1.79 s); representative values above are from a single
repeat, and even on this run uring beats pread on cold 1k.  With the table
resident, pread is an order of magnitude faster than O_DIRECT (the direct path
bypasses page cache) and avoids the ~0.2-1.5 s prefill penalty; hence the auto
policy selects pread for full-RAM/prefaulted tables and uring for disk-backed
tables.  The previous explicit-only opt-in A/B table is archived in
`docs/history/qwen4exp-performance.md`.
The PLE projection is on the device in prefill; decode uses the exact BF16
XACT projection (AVX-512 host guard) with the host chunked GEMV fallback; the
device apply epilogue is a near-tie versus the host path (`PF_Q4_PLE_DEV=0`
restores host).

Scratch is right-sized rather than allocated at the chunk ceiling:
verify-only `hc_xq/hc_asa` and `vfy_xq/vfy_asa` are sized
`kMaxVerifyRows = 9` (also used by single-token row 0; prefill never arms
them), `gdn_bg` is `2*dt_rank` plus the verify coefficient region; QSA compact
gather pool and per-layer `hsel` scratch are lazy (66 MB saved at 512), QSA
selector/pool buffers are sized to the full context once; MTP verify buffers
are ensured lazily for the request's `k+1` rows and MTP snapshots store `n-1`
GDN rows (§7.4).  Memory accounting is the engine's own `dev_used_bytes_`
(`PF_MEM_REPORT`); the driver's free-memory query is not an oracle.


## 7. MTP / NextN (35B)

### 7.1 Loader, mode, policy and QSA rule

MTP is **opt-in**: `--mtp N` (CLI direct path) / `PF_Q4_MTP_DRAFT=1` plus
`PF_Q4_MTP_DRAFT_FILE=<sidecar.gguf>` binds the bundled or sidecar draft
block (§2.3).  `policy.mtp_k = 4` is the default draft count;
`--mtp N` and `PF_Q4_MTP_K` override it (`k` is clamped 1..8, so verify has
at most 9 rows).  `policy.auto_mtp = false`; the server keeps MTP off by
default (`PF_MTP_SERVER=1` restores it), and only a single greedy request goes
through the architecture's `mtp_generate` hook (`engine::generate_spec`).
`spec.mtp = false` gates the generic MTP loop, so a model-owned forward never
enters it; `spec.mtp_owned = true` declares this direct path.  The 104 GiB
model has no bound bundled draft block and its separate NextN file is not
supported; MTP remains off there.

The direct path runs `q4_mtp_generate`, which is greedy (the accept test is
argmax equality).  It resets trunk state, captures the prompt's trunk HC
residuals with the model's own chunked prefill, stages the draft prefix, then
loops: draft `k` tokens on the device, verify `k+1` positions with one mode-2
`q4_forward(2, k+1, false)`, compare argmaxes, roll back on a partial accept,
emit accepted tokens plus the bonus row, and hand the next residual to the
draft chain.  First-token greedy uses `fetch_greedy_argmax` when no
full-logits consumer is requested; head-split handling is shared with decode.

Attention policy is **dense below `idx_top_k = 2048` keys and QSA above**
(`prompt + max_tokens + k + 4 <= idx_top_k` chooses dense; above it QSA if
the device selector path is available, non-staged, head_dim 256 and equal
f16/i8/i4 KV).  `PF_Q4_MTP_QSA=1` forces QSA; `PF_Q4_MTP_QSA=0` or
`PF_Q4_NOQSA=1` forces dense.  If QSA is wanted but unavailable (staged pool
or unsupported selector/KV), one `[q4mtp]` line is logged and the request
falls back to plain decode.  Below the selector budget the verify still
maintains the device indexer ring on the update-only path (§5.4).
Long-context verify uses the QSA device selector with ring rollback; dense
MTP beyond the QSA budget is not used because dense prefill is quadratic and
diverges from the reference beyond 2048 keys.

### 7.2 Draft state, cache, graph and staging

* **Sidecar selection, prewarm and memory.** `PF_Q4_MTP_DRAFT_FILE` now
  implies MTP requested; with `--mtp` / `PF_Q4_MTP_DRAFT=1` and no explicit
  file, the loader scans the trunk directory for `mtp*.gguf`, prefers Q8_0,
  validates geometry, and falls back to the bundled `blk.<n>.nextn.*` if an
  auto candidate is bad (an explicit file still errors).  The split LM head
  and cached draft/verify state are prewarmed before `q4_build_down_i8()` so
  the down-int8 store sees their real footprint; `PF_Q4_MTP_MEM_RESERVE_MB`
  defaults to **0** (A/B only).  The generic extra paged KV slice is allocated
  only for generic `spec.mtp`, not model-owned qwen4exp MTP (KV stays
  20 KB/token).  `q4_mtp_generate` owns its paged blocks through an RAII
  `pc_retire(0, blocks)` guard on every return/exception (fixing the 64k
  repeat-2 `out of KV blocks` leak).
* **Cached GPU draft state.** The sidecar/trunk draft block is uploaded once
  to the draft device (`PF_Q4_MTP_GPU_DEV`, default 1) and cached across
  `generate_spec` calls in `qwen4exp_state::q4_mtp_gpu` (`PF_Q4_MTP_CACHE=1`).
  The cache key is the sidecar path, device, geometry (`n_embd`, HC streams,
  low-rank, draft layer pointer) and `PF_Q4_MTP_I8GEMV`; the mutable state
  reset zeroes the f16 KV ring/step metadata while weights, scratch and
  verify buffers stay resident.  Cold init overlaps host memcpy and H2D
  through two 8 MiB pinned staging slots; measured init is ~170-200 ms cold
  (199 ms in the final 128-token cell) and ~0.04-0.05 ms warm.  A key change
  or allocation failure frees partial state and falls back to plain decode.
  Device bytes are accounted in `dev_used_bytes_` and freed by `q4_destroy`
  before the queues.
* **Dynamic draft KV ring.** The draft's private f16 K/V ring (~2 KB/position)
  grows on demand via `mtp_ring_ensure`; `PF_Q4_MTP_CAP` defaults to **0**
  (no ceiling), while an explicit positive value is a hard position ceiling
  that logs and falls back to plain decode.  Growth waits the queue, keeps
  cached weights, reallocates only K/V + identity block table, clears
  recorded graphs that carry old pointers, updates accounting, and keeps the
  old ring on allocation failure.  The cache key no longer contains the ring
  cap.
* **Device draft chain and command graph.** The draft step's `h_prev` stays on
  the draft device in `st.res`; `q4_mtp_cat_launch` assembles the NextN input
  from a pinned `enorm(emb(tok))` row and the device residual.  The fixed-shape
  draft block (input prep -> eh_proj -> HC attn/attention -> HC ffn/MoE ->
  nextn HC head) is recorded once per attention split count as a SYCL command
  graph (`PF_Q4_MTP_CHAIN`, `PF_Q4_MTP_CHAIN_GRAPH`, default on), reading
  pinned `pos/token` fields and a dedicated stable descriptor ring.  Graph
  capture failure falls back to direct device-input launches.  The residual
  H2D seed for the next cycle is waited before replay because graph replay
  does not inherit the prior queue copy's dependency (`ev1.wait()`).
  Per-cycle residual staging falls from 0.33 to 0.06 ms.
* **Draft dense weights and fusions.** Sidecar Q8_0 dense matrices
  (`wq/wk/wv/wo`, shared expert gate/up/down, HC down/up/inject, `eh_proj`,
  `hc_head` down/up) are uploaded verbatim as grouped-int8 planes (`w8`
  row-major int8 + g-major f16 `wsc`; `PF_Q4_MTP_I8GEMV=1`); bundled Q5_K
  dense planes keep their native 5-bit layout (`k5_pack` -> `k5t` vals/hi/
  scale/off) and run `dense_k5_gemm_launch` for single-row draft steps,
  M-row HC/MoE prefixes and batched prompt commit (`PF_Q4_MTP_EH_SHARED` is
  Q8-only; the native k5 scratch `k5_xq/asa/xs` and `cb_gate` are preallocated
  for the graph/commit shapes).  There is no dense int8 re-quantisation copy
  for the bundled Q5_K block; the HC inject slice keeps its packed native
  k5/GQ8 planes instead of an F32 dequant plane.  The Q8-only fused router/
  shared and HC combine+down/up+mix kernels are gated off for k5 (the native
  path runs norm -> dense_k5 down -> silu(x/hc) -> dense_k5 up -> mix, with
  inject as a separate native k5 GEMM); activation quantisation follows the
  trunk 32-group rule (`moe_actq_launch`), and routed experts stay raw
  Q8_0/Q5_K.  Draft dense attention now uses the device decode occupancy
  schedule (`decode.attn_nsp_depth`, floor 16, cap 64) instead of
  `(nkv+511)/512`, cutting draft steps from ~9-13 ms to ~6-9 ms.  `eh_proj` is
  the four HC streams as four segments of one `gemv_group`
  (`PF_Q4_MTP_EH_FUSE=1`) or `moe_actq_launch` + `i8_grp_gemv_rows_multi_launch`;
  q/k/v is one 3-segment fast launch; shared gate+up one 2-segment launch.
  `PF_Q4_MTP_ROUTER_FUSE=1` uses the fused router/shared group
  (logits+quant+shared gate/up; selection+CSR+shared down);
  `PF_Q4_MTP_HC_FUSE=1` (35B geometry) fuses combine+norm+down+silu with a
  ping-pong residual and up+mix+inject; routed Q8_0 experts use
  `moe_actq_launch` + native-block dp4a (`moe_gate_up_q8_0_launch` /
  `moe_down_q8_0_launch`, `PF_Q4_MTP_Q8MOE=1`); CSR is one
  `moe_csr_build_launch`.  The draft runs at ~530 tok/s (~1.9 ms per draft
  step).
* **Prompt prefill and draft staging.** The prompt is prefilled through
  `q4_prefill_text_capture`: every chunk copies its **final-layer HC residual**
  from the last device buffer into a pinned staging buffer and then the host
  matrix (the old `q4b_[0].res` path only had the last row after the head-single
  optimization, collapsing prefix acceptance).  The whole prompt is passed at
  once so model-owned MTP prompt prefill can run the two-stage PP pipeline
  (PP stage1 worker captures each chunk; verify remains serial).  Residuals are
  finite-checked; non-finite falls back to plain decode.  `PF_Q4_MTP_CHUNKED_PREFILL=0` restores the old
  token-by-token capture (~53 tok/s) for A/B.  Draft prompt staging runs only
  the KV producer prefix (`eh_proj` + HC attention mixer + q/k/v +
  `qk_norm_rope`; no attention output/FFN/MoE/head).  Staging commits up to
  `PF_Q4_MTP_COMMIT_BATCH` = **16** positions per batch (`PF_Q4_MTP_BIG_BATCH=0`
  caps 8; geometry-gated) through the M-row verify kernels, with 8/2/token
  tails.  `PF_Q4_MTP_EH_SHARED=1` stages compact `[T][n_embd]` enorm +
  `[T*hc][n_embd]` hnorm*hprev rows (40 KB/token vs 64): `q4_mtp_eh_quant_launch`
  reproduces the verify GEMV quantisation (`lmax/127`, zero-group scale 1,
  `inv=1/sc`) and `q4_mtp_eh_batch_launch` reproduces the SG16/C=2 verify
  accumulation order, making draft KV **bit-identical** to the per-2-token
  path (`test_kernel_units_native` T=1/2/5/8/16 vs materialised cat rows,
  `max|diff|=0`).  Prompt staging also ping-pongs pinned cat/step_info slots
  (`PF_Q4_MTP_COMMIT_PIPE=1`) without a per-token drain.  Staging cost is
  linear in prompt depth; measured ~24 ms at 512, ~206 ms at 4k, ~735 ms
  clean at 16k, ~2983 ms at 64k (conditions in [`../PERFORMANCE.md`](../PERFORMANCE.md)).

### 7.3 Verify kernels, head and rollback

The verify is `q4_forward(mode=2, n=k+1, with_head=false)` with a
`step_info` snapshot map (`pc_row_slot[t] = t` only for `t+1 < n`, so the
final row skips its GDN snapshot); the per-row head runs the trunk HC head +
LM head afterwards.  `PF_Q4_VERIFY_FUSE=1` (default; `=0` restores the
generic path) selects the M-row kernel family:

* **M-row grouped-int8 GEMV** `q4_verify_i8_gemv_launch` (SG8/SG16, C=2;
  `decode.verify_sg` = 16 on A770, 8 elsewhere; `PF_Q4_VERIFY_SG`,
  `PF_Q4_VERIFY_C2`/`_MIN_ROWS`, `PF_Q4_VERIFY_GEMV_SLOTS`): one activation
  quantisation serves all M rows, weight rows are read once, the SG16 variant
  splits each 32-value group across a lane pair and preserves the integer dot
  and 8-lane reduction (bit-identical SG16==SG8; `test_kernel_units_native`
  M5/M16 arms).  GDN/attention projections share activation quantisation in
  one group; the native batches use `do_split=true` to select the batched
  `nat_gemm` fmt3 path instead of oneDNN small-M jit.  The M-row verify kernel
  family is parameterized for M=2..16: the verify forward's k+1 rows cover
  M=2..9 (`kMaxVerifyRows`), while the same grouped-int8 GEMV, HC down/up-mix
  and compact `eh_proj` batch are extended and unit-tested through M=16 for
  16-position prompt staging.
* **Fused GDN verify:** `q4_gdn_verify_pre_launch` runs the four GDN
  projections + causal-conv epilogue + q/k L2 norm + conv-window shift +
  32-boundary snapshot + `qsave` raw-QKV write + beta/alpha precompute in
  128-row work-groups (`conv_k=4`, row multiples of 128, beta/alpha in the
  trailing WG); `gdn_verify_recur_launch` runs the M-step recurrence from
  precomputed coefficients with unchanged state snapshot layout; the
  `conv_state_update_launch` two-token oldest-tap fallback was fixed to read
  state row 1.  `q4_gdn_norm_quant_gemv_rows_launch` computes per-head norm/
  quantise into `vfy_xq/vfy_asa`, then a 64x1024 grouped-int8 `ssm_out`
  kernel stages the padded tile into SLM and reads each weight row once.
  All preserve exact snapshot/trajectory semantics.
* **Fused HC verify:** `q4_hc_norm` + `q4_hc_down_quant_rows_launch` (one
  256-thread WG per output column, thread per 32-value group, one weight row
  shared across M rows, fused post-silu; `PF_Q4_HCDN_ROWS`) +
  `q4_hc_up_mix_verify_launch` (up GEMV + mix + F32 inject in one launch;
  `decode.vfy_hc_up`, `PF_Q4_VFY_HC_UP`).  The HC verify prequantises
  combine+norm+quant into `hc_xq/hc_asa` (`q4_hc_combine_norm_quant_launch`).
* **Fused shared expert verify:** `q4_shared_gateup_verify_launch` (one
  launch quantises the mixed activation per 32-group into SLM, runs gate+up
  sharing it and writes compact `silu(gate)*up` into `A.sh`; `nc` columns/WG
  from `shape.vfy_shared_gu_nc`, A770 8) and
  `q4_shared_down_verify_launch` (`shape.vfy_shared_dn_nc`, A770 32);
  `PF_Q4_VFY_SHARED_*_NC` (raw atoi, 0 disables).
* **Router and expert verify:** `PF_Q4_VERIFY_RTQ=1` folds the verify's
  `moe_actq_launch` quantisation into `moe_router_logits` as extra groups and
  uses an expert-major multi-token logits grid (bit-identical per token;
  `=0` restores the separate launch).  Multi-pair decode uses the two-row
  HLOAD down tile `moe.cfg_dec_multi=62` with exact active-row branches and
  Q5_K gate/up superblock hoist `moe.guq5_hload=1`; the ordered CSR pair
  gate/up grid `moe.vfy_gu_ord=1` (`PF_Q4_VERIFY_GU_ORD`) orders the fused u4
  gate/up pairs, and `moe_reduce_launch`'s `top_k=8` path loads the eight rank
  rows up front.  The decode-shaped expert kernels are used
  (`dec = mode==0 || q4_verify_on_`), not the M=8 prefill tile.
* **Attention verify:** the decode `partials_dec` ring is reused; the split
  count is `max(4, ceil(max_nkv/32))` (one split per 32 keys, floor 4,
  `PF_Q4_MTP_ATTN_NSP` override) capped by the ring capacity.  The M-row GEMV
  handles q/k/v and `wo`; attention runs per layer over the k+1 rows.
* **Verify head:** the trunk HC head is batched across rows (one norm/silu/
  up/mix; the down GEMV keeps the per-row raw path for bit-exactness).  The
  shared LM head reads its int8 weights once for all n rows through
  `i8_grp_gemv_rows_multi_launch` (`PF_Q4_MTP_HEAD_BATCH=1`; bit-identical per
  row to M=1).  When the trunk head split is ready (`policy.head_split`),
  device 0's lower half and device 1's upper half run in parallel with local
  partial argmaxes merged on the host (`PF_Q4_MTP_HEAD_SPLIT=1`); paths that
  fetch logits read both halves.  One `mtp_argmax_launch` call and one D2H
  copy argmax all n rows (`PF_Q4_MTP_ARGMAX_BATCH=1`); `q4_mtp_verify_argmax`
  reads the cached array.  `q4_mtp_verify` calls the forward with
  `with_head=false` and hands the split residual to device 0 for the per-row
  head.
* **Rollback.** `q4_mtp_rollback(j, toks)` restores each GDN state from
  `q4_verify_hist_` row `j`, rebuilds the conv window from the pre-verify
  `convsave` and the accepted raw taps in `q4_verify_qsave_` (merged
  contiguous copies for `j>=2`/`j==1`/`j==0`), restores the PLE history and
  appends the accepted rows, and leaves the state copies queue-ordered ahead
  of the next cycle (no trailing `sync_all`).  QSA rollback is
  `qsa_mtp_verify_rollback(j+1)` (§5.4).  `PF_Q4_MTP_STATECMP` prints the
  component-wise remainder; `PF_Q4_MTP_FORCE_REJECT` forces `j=0` for the
  full-reject identity proof.

### 7.4 Precision contract, measurements and memory

Speculative decoding is judged by the **margin oracle**
(`tests/engine/spec_oracle.h`), not byte-identical streams: every difference
from the plain greedy stream must fall on a step whose target top1-top2 gap
is below ~2 (a near tie), the continuation must stay coherent/on-topic, and a
confident flip is a defect.  Teacher-forced acceptance of the Q8_0 sidecar is
**137/239 = 57.3%** (`test_q4exp_mtp_accept`, ctx 256); selftests on the final
code show first divergences at near ties: 512 dense k=4 idx 10 margin 0.219;
4k N=128 idx 111 margin 0.113; 16k N=128 idx 79 margin 0.185.
`PF_Q4_MTP_SELFTEST` saves/restores trunk and QSA state so the plain reference
starts from the same post-prefill state.

Current measurements (2x A770 AOT `acm-g10`, oneDNN 2026.1, PC ON, 128
generated greedy tokens; full tables in [`../PERFORMANCE.md`](../PERFORMANCE.md)
§5.3): sidecar auto-detected, acceptance prompt-dependent (e.g. 512/prompt381
~1.27/cycle, 4k/prompt3508 ~1.21-1.63, 4k/prompt992 **3.78**, 64k ~1.87).
Prompt992 warm sidecar cycle-only **114.8 tok/s**, e2e decode incl stage
**109.2 tok/s**; bundled Q5_K draft 82.7/80.4 tok/s at the same prompt
(pre-native-k5-plane measurement; see history; the ctx-96 harness now gives
sidecar 1.65 ms/step draft / 0.17 ms/commit, bundled native k5 7.91 / 1.12 ms,
acceptance 72.2% vs 74.7%).  At 512/4k/64k measured prose MTP is slower than plain decode
(plain warm 58.6/53.6/53.0 tok/s vs sidecar 47/35/47 cycle-only; acceptance is
prompt-dependent).  Verify M=5 already uses single-weight-read M-row kernels;
VBENCH M=5 29.3 ms vs M=1 22.8 ms; 64k repeat-2 now completes after the block
guard fix, with PP prompt prefill (~21-22 s vs 38-39 s before).  Verify QSA
direct path depth3098 50.12→35.98 ms.  MTP CLI direct path does not enter
scheduler prefix-cache admission/capture; PC on/off use the same engine path
in those cells.  Verify buffers at k=4 are 265.3 MiB; draft+verify device
state is ~1144-1151 MiB sidecar / ~862-983 MiB bundled; snapshot history stores
n-1 GDN rows, ring growth ~2 KB/position.  Startup prewarm runs before the
bank is sized; an OOM/full-bank shortfall steps KV down before bank allocation
(updating pool/accounting/PC blob budget), and blocks are grown per verify
cycle with `ensure_block_headroom`; partial prompt-block allocation is
released and retried once after the same downgrade.  A key change,
non-memory init failure, or lowest-tier allocation failure falls back to plain
decode with one log line; all blocks release through the `block_guard` on every
return (64k repeat-2 leak fixed).

**Long-context MTP: draft QSA, quantized ring and adaptive policy.** Above
`PF_Q4_MTP_DRAFT_QSA_MIN` (default `max(4096, idx_top_k)`) the draft block uses
its own QSA indexer pool/ring + sparse direct attention; below it keeps the
dense draft graph and skips indexer work.  Prewarm ring is clamped to
`PF_Q4_MTP_PREWARM_CAP` > `PF_Q4_MTP_CAP` > 32768 and grows on demand
(`mtp_ring_ensure`).  `PF_Q4_MTP_DRAFT_KV=f16|i8|i4` (auto i8 <=256k, i4 >256k
on QSA-i4-DPAS) uses shared KV scales/rotation; draft indexer stays f16; cache
key includes ring type.  `PF_Q4_MTP_AUTO=1` exits to plain before capture when
staging cannot amortise, `PF_Q4_MTP_ADAPT_K=1` drops k 4->2->1 on low
acceptance, `PF_Q4_MTP_FALLBACK=1` continues plain below break-even; ring-grow
failure after prefill continues plain from existing KV without re-prefill.
If draft prewarm/full-bank fit fails even at i4, startup sets no-MTP
(`q4_mtp_no_mem_`) and requests remain plain by default.  Measured ctx512
acceptance f16 84.8% / i8 85.1% / i4 69.7%; i8/i4 512k ring-grow 502.8/280.3 MiB
succeeds where f16 919.9 MiB fails.  At 512k/1 slot full bank MTP fits with i8/i4;
at 1M full bank draft prewarm still does not fit (plain).  Long-context draft
QSA cut draft cost ~140->7.8 ms/cycle at 176k while verify ~39-41 ms and prompt
staging (~68 us/token) limit short-generation end-to-end (auto gate rejects);
cycle-only wins for sufficient generation.  Tooling: `[tg] N tokens, T s, rate
tok/s` cumulative decode log (`PF_TG_PROGRESS`, `PF_TG_PROGRESS_TOKENS`=32).

**Native raw down (Q5_K/Q6_K) and fusion (2026-12-30).** Raw Q5_K/Q6_K down
prefill has an ESIMD N8 DPAS kernel (`moe_dpas.cpp`, transposed activation
staging, SWAR decode, 128-GRF; Q5 0 spill / Q6 128 B) and DP4A kernels in
`moe_q5/q6_dp4a.cpp`; standalone Q6 N8 2.044 ms/layer beats raw OCL 2.502 ms,
Q5 OCL raw 1.592 beats N8 1.748 (N8 column strips re-read activation).  The
fused f32 launchers quantize the hidden tile directly into pair-major int8 AP +
transposed scales/xsum, removing the separate `moe_actq_launch`; default
hybrid keeps Q6 native fused and Q5 OCL raw.  `test_moe_tiled` covers full/cap/
0-pair f32 cases (0.00 diff).

## 8. Flags

The load-bearing current switches (unset/`0` = profile default unless noted;
full one-off diagnostics are in
[`../../AGENTS.md`](../../AGENTS.md#environment-variables)).  Device-profile
fields are overridden by the same-named `PF_*` env; a field whose `0` is a
meaningful value reads the raw env with a `-1` sentinel.

**Model, placement, memory and prefix cache**

| flag / env | default | meaning |
|---|---|---|
| `PF_MODEL_INFO=1` | off | print the resolved model profile, policy, capabilities and provenance |
| `--layer-map`, `--no-expert-link-skew` | auto | explicit map wins; otherwise auto tier (35B 17/40, 104 GiB even) and link-aware skew for host banks |
| `--moe-vram-mb MB` | auto_capacity | per-device bank ceiling; capacity-clamped to free memory (`PF_Q4_BANK_CLAMP`, `PF_Q4_BANK_RESERVE_MB=128`) |
| `PF_Q4_AUTO_BANK=0` | profile true | disable auto-capacity fill when no budget is given |
| `--engram-ram-mb MB` | 4096 | PLE row cache in host RAM; 0 disables; miss reads the GGUF disk tier |
| `PF_Q4_PLE_DONTNEED` | on when engram=0 | `MADV_DONTNEED` gathered PLE pages on a shared-memory iGPU |
| `--max-slots N`, `--kv-type K:V` | profile | concurrent slots/state sizing; explicit KV type overrides auto tiers |
| `PF_Q4_BANK=0` / `PF_Q4_BANK_LAYER=1` | bank on | all-host or whole-layer bank A/B |
| `PF_Q4_BANK_Q5K=0` | profile true | keep Q5_K gate/up layers banked; `=0` reverts to the host path |
| `PF_Q4_U4BANK=0/1` (unset profile) | A770 raw native default | fused u4 gate/up store: `=1` force A/B, `=0` raw; unset selects raw on DPAS OCL profiles and the capacity-gated u4 default elsewhere |
| `PF_Q4_DPAS_OCL_Q4` / `_IQ4` (default on), `_Q4_V` / `_IQ4_V` (2 / 4), `PF_Q4_DPAS_OCL_RAW4_W` | raw native gate/up | A/B disable / variant select for raw Q4_K/IQ4_XS prefill OCL DPAS; work-group thread override |
| `PF_Q4_RAW_DEC` (on A770), `PF_Q4_RAW_GUQ_WG` | raw fused decode | A/B disable / work-group width for raw Q4_K/IQ4_XS gate/up+silu+quant GEMV |
| `PF_Q4_U4_STAGE=1` | off | experimental on-demand u4 slot bank (35B bit-identical; 104 GiB different order) |
| `PF_Q4_U4_ALL=1` | off | experimental uniform 4-bit gate/up+down device store for all routed experts (35B 18.75 GiB; re-quantizes Q5_K/Q6_K; near-tie stream flips; default off) |
| `PF_Q4_U4_ALL_LS=1` | off | with `PF_Q4_U4_ALL`: least-squares affine per-group fit instead of min/max (better sampled weight L2, ~2.3x uniform startup pack, same observed near-tie behavior) |
| `PF_Q4_FULLRES=0` | profile true | disable static identity map / full-residency slot map |
| `PF_Q4_PERDEV_R=0` | on | single shared R instead of per-device slots/layer |
| `PF_Q4_PIN_SRC=0` / `PF_Q4_PIN_KEEP=1` | on / off | use pinned source vs mmap staging / keep pinned source after full-residency fill |
| `PF_Q4_PREAD=0` / `PF_Q4_PREAD_WORKERS=N` | on / 8 | parallel shard-fd `pread` for the pinned source |
| `PF_Q4_PREFAULT=0` / `PF_Q4_PREFAULT_ALL=1` / `PF_Q4_PLE_PREFAULT=1` | on / off / off | page-fault policy for host-resident tensors |
| `PF_Q4_KEEPCACHE=0` | on | keep shard page cache across `page_out_host` |
| `PF_Q4_FREE_FILLED=0` / `PF_Q4_STREAM_SRC=0` | on | shared-memory iGPU mmap source release during/after fill |
| `PF_Q4_STAGE=0` | on | pageable expert uploads instead of the pinned ring (`moe.upload_ring=32`) |
| `PF_Q4_TAIL_SKIP=N` / `--q4-tail-skip N` | 0 | drop a miss whose best batch rank is >= N (0 = exact expert set) |
| `PF_Q4_PF_CHUNK=N` | profile 1024 | prefill chunk override (only honoured with the active bank) |
| `PF_Q4_PF_PIPE=0` / `PF_Q4_PF_ONEPASS=1` / `PF_Q4_PF_WMIN=N` | on / off / profile | two-pass prefill prefetch and batching controls |
| `PF_PREFIX_CACHE=0` / `PF_Q4_PF_STATS=1` | on / off | disable prefix cache / prefill stats |
| `PF_Q4_PP=0/1` (unset auto) / `PF_Q4_PP_CHUNK=N` | auto / 1024 | two-stage PP pipeline (unset auto when gates pass; 0 serial; 1 force; 512 only PC off) |
| `PF_DENSE_NATIVE=0/1` (unset profile) / `PF_DENSE_Q8_DNNL=0/1` / `PF_Q4_DNNL_DEC=0/1` | A770 profile on / on / auto (on with native or int8 store) | per-device native dense stores (Q8 lossless grouped, BF16 raw, Q5/Q6/Q3/cb4/u4 native); Q8 oneDNN grouped-int8 `nq8` vs native DPAS A/B; dense decode GEMM switch A/B |
| `PF_Q4_PF_SUPER=N` | 0 (off) | experimental layer-major super-chunk up to N tokens (partial-bank 3.8 geometry; PC-on captures 1024-grid checkpoints) |
| `PF_Q4_PF_SUPER_SACC=0` | 1 | A/B only: old per-batch shared-acc zero+reduce instead of the lazy per-chunk accumulator |
| `PF_Q4_PF_COALESCE=0` | 1 | A/B only: old frequency-sorted per-expert super-chunk uploads instead of adjacent-id slabs with coalesced plane copies |
| `PF_Q4_PF_SACC_FUSED=0` | 1 | A/B only: separate routed-only reduce + `moe_gate_add_launch` instead of the fused sgate/shared reduce |
| `PF_Q4_PF_TIME=1` | off | diagnostic: per-super-chunk host phase timing (pre/moe/post) |
| `PF_Q4_HEAD_LOGITS=1` | off | diagnostic: print top-5 prefill head logits (near-tie/margin checks) |
| `PF_Q4_DN_I8=0` / `PF_Q4_DN_I8_RESERVE_MB=N` / `PF_Q4_MTP_MEM_RESERVE_MB=N` | on / 512 / 1800 | Q5_K/Q6_K down predecoded int8 store and VRAM reserves |
| `PF_Q4_MTP_I8GEMV=0/1` (unset on) | on | dense draft path: Q8_0 sidecar verbatim grouped-int8 planes, bundled Q5_K native k5t planes via `dense_k5_gemm_launch`; no dense int8 conversion copy |
| `PF_Q4_SH_REUSE=0` / `PF_Q4_CSR_ACTQ_FUSE=0` / `PF_Q4_DOWN_F32=0` | on | shared-prefill activation reuse, fused CSR+actq, fused down quantize+AP pack |
| `PF_Q4_HC_NOXN=0`, `PF_Q4_HC_INJCOMB=0`, `PF_Q4_HC_MIXQ=1`, `PF_Q4_HC_PF=0`, `PF_Q4_HC_PF_Q=0`, `PF_Q4_HC_SILUQ=0`, `PF_Q4_INJECT_TOKS=N` | on / on / off(opt-in) / on / on / on / 4 | HC prefill no-xn, inject-combine, opt-in quantized mix, fusion knobs |
| `PF_Q4_PLE_PREAD=0` / `PF_Q4_PLE_THREADS=N` / `PF_Q4_PLE_HIT_THREADS=N` | on / 128 / 8 | cold-miss parallel pread (`PF_Q4_PLE_MINCORE=1` old filter, `PF_Q4_PLE_PARDEQ=0` serial dequant) and warm-hit parallel gather |
| `PF_Q4_PLE_IOURING` / `PF_Q4_PLE_URING_DEPTH` / `PF_Q4_PLE_URING_BUFFERED` / `PF_Q4_PLE_IO_AUTO` / `PF_ENGRAM_SORT_IO` / `PF_Q4_PLE_PREFAULT=1` | auto / 1024 / 1 / auto / 1 / off | auto selects pread when resident (full RAM tier or prefault) else buffered io_uring; explicit `IOURING=0/1` forces, depth clamped 1..4096, `URING_BUFFERED=0` forces O_DIRECT, sorted unique-row offset IO default on (`SORT_IO=0` query order), `IO_AUTO=0` restores legacy pread, prefault marks resident-at-load |

**Decode, kernels and QSA**

| flag / env | default | meaning |
|---|---|---|
| `PF_Q4_DEC_GRAPH=0` | profile true | disable the recorded dense decode graph |
| `PF_Q4_DEC_GRAPH_SPARSE=0` | on | disable the recorded sparse-QSA decode graph |
| `PF_Q4_EPI_OVERLAP=0` | on | disable overlapping the graph-replay epilogue (PLE commit + QSA flush) with the head-split GEMVs |
| `PF_Q4_HEAD_SPLIT=0/1`, `PF_HEAD_U4=0/1` | profile split, u4 preferred off | two-GPU int8 LM-head split; explicit env wins |
| `PF_Q4_HEAD_W4=1` | off | opt-in lossy native-u4 decode head |
| `PF_Q4_ARGMAX_DEV=0` | on (`arch_ops::device_argmax=true`) | `=0` restores the host logits fetch + 248320-way scan for pure-greedy decode; device argmax keeps `(idx,val)` per split half and matches the host tie rule |
| `PF_QSA_DEV_KPF1=1` | off | device BF16 k-only projection in the n_tok==1 dense deferred QSA path (host path hidden by epilogue overlap; device batch kernel measured ~1.3 ms slower per token) |
| `PF_Q4_HC_PREQ=0`, `PF_Q4_HCDN_DIST=0`, `PF_Q4_HC_COOP=0`, `PF_Q4_HC_COOP_COMBINE=0`, `PF_Q4_HC_COOP_WGS=32`, `PF_Q4_HCN_FAST=0`, `PF_Q4_HCN_WG=1024`, `PF_Q4_HC_INJ_F32=0`, `PF_Q4_HCFUSE=0`, `PF_Q4_FUSE_HCD=1` (off by default) | profile defaults | HC combine+norm+quant, distributed down, cooperative sublayer, width, exact F32 inject, fused up/mix/inject, opt-in combine+down |
| `PF_Q4_GDN_PRE=0`, `PF_Q4_GDN_CONV_FUSE=0`, `PF_GDN_CONV_FAST=0`, `PF_Q4_FUSE_GN=0`, `PF_Q4_GDN_MEGA` (off by default), `PF_Q4_GDN_MEGA_MODE`, `PF_Q4_GDN_MEGA_WGS`, `PF_GDN_DPAS=0` | profile defaults; DPAS prefill on | GDN coefficient precompute, conv+GEMV fusion, fast conv, gated_norm+ssm_out, opt-in mega-kernel/grid, opt-out chunked-prefill DPAS recurrence |
| profile-backed: `PF_Q4_GN_GEMV_FAST=0`, `PF_Q4_GN_SPEC=0`, `PF_Q4_GDN_BETA_EARLY=0`, `PF_Q4_GDN_CONV_PERSIST=0`, `PF_GDN_SHARED_QK=0`, `PF_GDN_SINGLE=0`, `PF_GDN_NORM_SPEC=0` | profile fields | per-kernel GDN form overrides |
| `PF_Q4_ATTN_NSP_DEPTH=0`, `PF_Q4_ATTN_DEC_NS=N`, `PF_Q4_ATTN_NSP_MIN=N`, `PF_Q4_ATTN_NSP_PF=N`, `PF_ATTN_COMBINE_FAST=0`, `PF_QK_NORM_SPLIT=0`, `PF_Q4_GEMV_PERSIST=0`, `PF_Q4_GEMV_SLOTS=N` | profile defaults | attention split schedule/cap, combine staging, split qk norm, persistent fast GEMV |
| `PF_Q4_ROUTER_FUSE=0`, `PF_Q4_FUSE_RTQ=0`, `PF_MOE_RT_FAST2=0`, `PF_MOE_RT_RANK=0`, `PF_MOE_RT_CSRPAR=0`, `PF_Q4_SHROUTER=0`, `PF_Q4_SHOVER=0`, `PF_Q4_SHPREF=0`, `PF_Q4_FUSE_FFN=0`, `PF_Q4_FUSE_GUQ=0`, `PF_Q4_FUSE_GUQ5=0`, `PF_MOE_DOWN_TAIL=0`, `PF_MOE_DOWN_HOIST=0`, `PF_Q4_GUQ_WG=512/1024`, `PF_MOE_SB128=0` | profile A770 on | router/shared/tail/gate-up fusions and tile/hoist controls |
| `PF_Q4_PLE_DEV=0`, `PF_Q4_PLE_XACT=0`, `PF_Q4_PLEGPU=1`, `PF_Q4_PLEGPU_PF=0`, `PF_Q4_PLE_FUSE=0`, `PF_Q4_PLE_GEMV_WGS=N`, `PF_Q4_PLE_CHUNK=0`, `PF_Q4_PLE_THREADS=N`, `PF_Q4_PREFILL_K32=0` | profile/on; PLEGPU off | PLE device epilogue, exact device BF16 projection, opt-in device GEMV, fusion/grid, gather threads |
| `PF_QSA_DIRECT=0` | on | restore compact gather + classic attention (mixed/unsupported KV types always gather; f16/i8/i4 direct) |
| `PF_QSA_DEVATTN=0` | on | force the host sparse decode/prefill attention |
| `PF_QSA_IDX_DEV=0` | on | host indexer projection instead of the device indexer |
| `PF_QSA_EARLY=0`, `PF_QSA_DEFER=0` | on | old copy placement/blocking waits; inline dense indexer update |
| `PF_QSA_SEL_DEV=0/1`, `PF_QSA_SEL_DEV_DEPTH=N` | auto memory-gated, profile 2048 | host/device decode selector (auto needs all `max_slots` per-slot selector pools to fit beside full bank/head/reserve; 1M/4 slots falls back host; =0/1 forces) |
| `PF_QSA_PF_SEL_DEV=0`, `PF_QSA_PF_DEV=0` | on | host sparse-prefill selector / host sparse-prefill attention |
| `PF_QSA_PF_STAGED=0/1`, `PF_QSA_PF_WAVE=N`, `PF_QSA_PF_NSP=N` | auto dynamic, 8, profile | staged/ per-layer pool chosen from free memory vs full bank+reserve, prefill wave and split count |
| `PF_QSA_DIRECT_V2=0/1`, `PF_QSA_DIRECT_ORDER=0/1`, `PF_QSA_I4_V2=0/1` | profile: f16/i8 V2 on, i4 V2 off; order on | direct-v2 online softmax, GQA-head-adjacent grid, i4 scalar fallback V2 arm |
| `PF_QSA_I4_DPAS=0/1` | profile 1 A770 (0 else) | A770 i4 direct attention 32-key mixed s8×i4 DPAS K + f16 DPAS P×V (128-GRF embedded OCL); `=0` restores scalar HPT2 unpack+simd |
| `PF_QSA_I4_HPT=1/2` | profile 2 A770 (1 else) | scalar i4 fallback query heads sharing one K/V unpack per warp; `=1` exact-classic arm |
| `PF_ATTN_I4_DPAS=0/1` | profile `attn.qsa_i4_dpas` (1 A770) | i4 dense-prefix/short full attention DPAS kernel (`qsa_i4_dense_dpas`); `=0` classic |
| `PF_ATTN_COMBINE_VEC=0/1` | 0 (opt-in) | float2 flat combine for head_dim%64==0 (1.5% faster, gate diff 6e-8) |
| `PF_QSA_SCORE_TILE=0/1/2`, `PF_QSA_SCORE_P=16/32/64`, `PF_QSA_VFY_DIRECT=0`, `PF_QSA_VFY_NSP=N` | 2 / profile 32 A770 (64 else) / on / 0 | tiled selector score and pool tile width, verify direct attention/split |
| `PF_QSA_I8_DP4A=0/1` | profile 1 A770 (0 else) | i8 direct attention query-quantized dp4a K dot (V f32-scaled); `=0` restores f32-scaled int8 K |
| `PF_QSA_TOPK_PAR=0`, `PF_QSA_TOPK_SINGLE_MAX=N`, `PF_QSA_TOPK_WG=N` | par on, profile 32768, card WG | exact top-k single-WG vs parallel and width |
| `PF_QSA_DEC_NSP=N`, `PF_QSA_TIME=1` | profile 96 / off | QSA sparse split count, split timing |
| `PF_Q4_NOQSA=1` | off | force dense attention everywhere (MTP/QSA off) |
| `PF_Q4_QSADBG`, `PF_QSA_MIX`, `PF_QSA_Q`, `PF_QSA_SCORE`, `PF_QSA_POOLS`, `PF_QSA_ATTN_DUMP`, `PF_QSA_PF_SYNC`, `PF_QSA_SEL_TIME` | off | diagnostics only; never use `PF_QSA_PF_SYNC` for throughput |

**Prefill experts and MTP**

| flag / env | default | meaning |
|---|---|---|
| `PF_Q4_DPAS_OCL_Q5_TILE4=0`, `PF_Q4_DPAS_OCL_CB4_NOOFF=0` | on | raw Q5_K DPAS MT4/NT2 tiles vs legacy MT8/NT2; cb4 fused kernel without the zero offset plane / offset mad |
| `PF_MOE_Q5_DP4A=0`, `PF_MOE_Q5_DP4A_BM`, `PF_MOE_Q5_DP4A_BN` | profile 1/64/128 on A770 | raw Q5_K prefill gate/up/down DP4A tiled kernel |
| `PF_MOE_Q6_DP4A=0`, `PF_MOE_Q6_DP4A_BM`, `PF_MOE_Q6_DP4A_BN` | profile 1 / same tiles | raw Q6_K down DP4A tiled kernel |
| `PF_MOE_U4_FUSE=0`, `PF_Q4_TILED_DN=0`, `PF_MOE_TILED_GU=0`, `PF_MOE_TILED_GU_BN128=1`, `PF_MOE_TILED_SPLIT=0` | on | fused u4/cb4 prefill gate+up and tiled-gate/down controls; `GU_BN128` restores the exact 128-column N=640 gate/up tile (BN=256 default); `SPLIT=0` restores one-WG-per-expert pair-tile looping in the super chunk |
| `--mtp N`, `PF_Q4_MTP_DRAFT=1`, `PF_Q4_MTP_DRAFT_FILE=<sidecar>`, `PF_Q4_MTP_K=N` | off / 4 | opt-in model-owned MTP, sidecar selection, override draft count |
| `PF_Q4_MTP_QSA=1/0`, `PF_Q4_NOQSA=1` | dense <=2048, QSA above | force QSA / dense for an MTP run |
| `PF_Q4_MTP_GPU_DEV=1`, `PF_Q4_MTP_CACHE=1`, `PF_Q4_MTP_CAP=0` | device 1, cached, dynamic | draft device, cross-request cache, ring ceiling (0 = grow on demand) |
| `PF_KV_MTP_ADAPT=0` | on | startup MTP OOM/full-bank fallback may step KV down (f32/bf16/f16 -> i8 -> i4); `0` keeps selected type |
| `PF_Q4_MTP_CHAIN=0`, `PF_Q4_MTP_CHAIN_GRAPH=0` | on | direct device-input draft chain / no draft command graph |
| `PF_Q4_MTP_CHUNKED_PREFILL=0`, `PF_Q4_MTP_COMMIT_BATCH=16`, `PF_Q4_MTP_BIG_BATCH=0`, `PF_Q4_MTP_EH_SHARED=0`, `PF_Q4_MTP_COMMIT_PIPE=0` | on / 16 / on / 1 / on | prompt residual capture via chunked prefill, batched staging controls, compact shared-embedding staging, pipelined commits |
| `PF_Q4_MTP_I8GEMV=0`, `PF_Q4_MTP_Q8MOE=0`, `PF_Q4_MTP_EH_FUSE=0`, `PF_Q4_MTP_ROUTER_FUSE=0`, `PF_Q4_MTP_HC_FUSE=0` | 1 | draft grouped-int8 dense/raw map, Q8_0 routed dp4a, eh_proj fusion, router/shared fusion, HC fusion |
| `PF_Q4_VERIFY_FUSE=0`, `PF_Q4_VERIFY_SG=8/16`, `PF_Q4_VERIFY_C2=0`, `PF_Q4_VERIFY_C2_MIN_ROWS`, `PF_Q4_VERIFY_GEMV_SLOTS`, `PF_Q4_VERIFY_RTQ=0`, `PF_Q4_HCDN_ROWS=0`, `PF_Q4_PLE_VERIFY=0`, `PF_Q4_VFY_HC_UP=0`, `PF_Q4_VFY_SHARED_GU_NC`, `PF_Q4_VFY_SHARED_DN_NC`, `PF_Q4_VERIFY_GU_ORD=0` | profile/on | M-row verify GEMV, GDN/attention fusion, HC/shared verify, router quant folding, ordered CSR gate/up |
| `PF_MOE_CFG_DEC_MULTI`, `PF_Q4_GUQ5_HLOAD`, `PF_Q4_MTP_ATTN_NSP` | profile 62 / on / 0 | multi-pair decode tile, Q5_K gate/up hoist, verify attention split override |
| `PF_Q4_MTP_HEAD_BATCH=0`, `PF_Q4_MTP_HEAD_SPLIT=0`, `PF_Q4_MTP_ARGMAX_BATCH=0` | on | batched verify head / split head / batched argmax restores |
| `PF_Q4_MTP_PIN_CAP=1` | off | rejected pinned chunk-D2H experiment; normal chunk capture uses pageable D2H |
| `PF_MTP_SERVER=1` | off | server may use the model-owned MTP hook for a single greedy request |
| `PF_Q4_MTP_TIME`, `PF_Q4_MTP_STAGE_PROF`, `PF_Q4_MTP_VTIME`, `PF_Q4_MTP_VBENCH`, `PF_Q4_MTP_GPU_PROF`, `PF_Q4_MTP_SELFTEST`, `PF_Q4_MTP_SELFTEST_N=32`, `PF_Q4_MTP_STATECMP`, `PF_Q4_MTP_FORCE_REJECT`, `PF_Q4_MTP_DBG`, `PF_Q4_MTP_DBG2`, `PF_Q4_MTP_PROGRESS` | off | MTP diagnostics, state comparison and margin-oracle selftest |

## 9. Tests and coverage

Current qwen4exp gates and model-free kernel tests:

* **Kernel units.** `test_kernel_units_moe_qsa` covers QSA
  `qsa_attn_direct_launch` prefill/decode f16+i8 exact (`max|diff|=0` vs
  gather+classic), scalar i4 HPT2 (`max|diff|≈1e-5`) and A770 i4 DPAS
  (`max|diff|=0.00463`, `rel=3.84e-4`), fixed/dynamic counts with fused `step_info` fill, exact-tie
  top-k, single-WG/parallel top-k, indexer norm/RoPE, parallel update and the
  dynamic `qsa_dyn` path.  `test_kernel_units_native` covers `q4_verify_gemv`
  (SG8/SG16, C2, M5/M16 arms, bit-exact SG16==SG8), `q4_mtp_eh_batch`
  (T=1/2/5/8/16 vs materialised cat rows, `max|diff|=0`), GDN verify
  pre/recurrence/gated_norm+ssm_out, HC verify, persistent fast GEMV, embed
  grid and the cooperative HC sublayer; `test_kernel_units`,
  `test_kernel_units_attn2` and `test_kernel_units_moe2` (`PF_SKIP_DPAS=1`)
  cover the decode/token-mixer/router/MoE shapes, including IQ4_XS grouped
  DP4A and fused u4/cb4 prefill gate+up (`moe_grp_u4_fused_launch`, zero
  element diff on 6144 outputs).  `test_moe_tiled` covers raw Q5_K/Q6_K DP4A
  (exact, tail/active guards) and `test_cpu_q4_units` is the CPU twin for the
  host PLE/Q4 helpers and scalar references.
* **Device/profile pins.** `test_dev_profile` pins the A770 fields
  (`moe.q5_dp4a/q5_dp4a_bm/q5_dp4a_bn`, `moe.q6_dp4a`, `moe.u4_fuse`,
  `moe.cfg_dec_multi`, `moe.guq5_hload`, `moe.vfy_gu_ord`,
  `shape.vfy_shared_*_nc`, `decode.verify_sg`, `decode.hc_coop*`,
  `attn.qsa_dec_nsp`, `attn.qsa_topk_single_max_pools`, etc.) and the unknown
  fallbacks; `test_model_profile` pins the qwen4exp profile (policy, head
  split, KV tiers, QSA depth, mtp_k/auto_mtp, `spec`) and
  `test_arch_ops` pins the model-owned row (`owns_request_path=false`,
  `owns_kv_pool=false`, `max_decode_rows=0`, `min_decode_batch=3`, scheduler hooks,
  `prefer_f16_kv`, device argmax).
* **Graph/engine gates.** `test_q4_graph` reproduces the 35B depth-128 decode
  graph bit-exactly (`max|diff|=0`, 8/8).  `test_q4exp_mtp_accept` measures the
  teacher-forced sidecar acceptance (137/239 = 57.3% at ctx 256) and
  `tests/engine/spec_oracle.h` is the near-tie margin oracle for speculative
  runs.  `test_decode_vs_prefill` (including the 35B map and sparse-graph
  case), `test_sched`, `test_forward`, `test_gpu_stages`, `test_gpu_vs_ref`,
  `test_q4_batch` (4-shard qwen4exp + AOT), `test_mm_step` (shared chunker
  slice/error paths), the prefix-cache tests and the mandatory 0.8B suite
  complete the gates.  `test_q4_verify` remains the isolated verify-forward
  timing harness for the 104 GiB file (used for the MTP no-go gate there, not
  as a speed assertion).
* **Mechanical checks.** `python3 ci/check_kernel_coverage.py` reports
  **267/267** rows mapped; `python3 ci/check_arch_boundaries.py` is clean;
  the five mandatory kernel/engine tests pass on the 0.8B model, and
  `test_decode_vs_prefill` passes its cases on the 35B map with the QSA
  graph/sparse path (the multi-case 35B process crash in
  `urEnqueueCommandBufferExp` with the graph enabled is a pre-existing test
  configuration issue, see the history file).

## 10. History

The historical record is archived separately:
[`../history/qwen4exp-design.md`](../history/qwen4exp-design.md).  It contains
the decode optimisation rounds 1-12, MTP draft/verify rounds, long-context
QSA/prefill/decode rounds, the 104 GiB startup/bank/link-skew campaigns, the
Arc 140V experiments, superseded measurement tables, and the rejected ideas
with their reasons.  Numbers in that archive are historical; the current
tables and their exact conditions live in [`../PERFORMANCE.md`](../PERFORMANCE.md).
