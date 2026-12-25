# DeepSeek-V4.1-Flash — superseded performance cells

These are the pre-rewrite 1017 host/GPU measurements previously in PERFORMANCE.md §6.4.
They are kept for comparison only; current 1214 measurements are in PERFORMANCE.md §6.4.

### 6.4 DeepSeek-V4.1-Flash (deepseek41)

The measurements below use `DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS` (40 layers, 64x512 MLA,
group-shared compressed KV, 384 experts top-6, Engram); the 1214 `UD-Q2_K_XL` file has the same
core geometry (311.8 GiB total, 185.7 GiB trunk + 126.1 GiB Engram, IQ2/IQ3 + 7 MXFP4 expert
planes and a 7.4 GiB DSpark sidecar) and has **not been measured** on this platform.  The 1017
file does **not** fit the 2x16 GB cards: 155 GiB of text weights plus a 110 GiB Engram table.  The measured path is therefore the host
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
ffn 0.113 ms per layer), against an `attn` phase that also contains the MLA core.  The old batched-dense
alternative, its per-shape oneDNN microbench and the 1.15-1.18x ceiling are in
`design/23-deepseek41.md`; the current forward now has a chunked layer-major prefill
(`PF_DS41_BATCH_PF=8|16|32`, default 32) with the encoder/decoder split and no fresh
measurement table in this window.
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
without a chunked forward; the rewrite adds `forward_chunk` with `PF_DS41_BATCH_PF` plus the
encoder/decoder split (see design/23-deepseek41.md), and the MoE's IQ2/MXFP4 format blocks
s8/u4 without tripling the bank footprint.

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

