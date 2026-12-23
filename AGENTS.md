# AGENTS.md

Guidance for AI coding agents working on **sycl-infer**.

This file has three jobs, in this order:

1. **The reference** — what the engine is, how to build/test/extend it, the conventions, the environment variables.
2. **The measurement archive** — the conclusions a change must be read against, each with the condition it was measured under. The full tables live in `docs/PERFORMANCE.md`; this file keeps the *conclusions*, not a second copy.
3. **The invariants** — the rules that are not obvious from the code, and what breaks when they are broken. Every one was broken once, or fails silently.

**`reports/` is not part of this repository.** It is in `.gitignore` and stays that way: no committed document may link to it — not this file, `README.md`, nor `docs/`. A `reports/` reference in a committed doc is a dead link for everyone who clones the tree.

## Contents

| | |
|---|---|
| [What this is](#what-this-is) | the engine in one paragraph |
| [Documentation](#documentation) | the design-doc index |
| [Build](#build) / [Run](#run) | toolchain, AOT, CLI |
| [Testing](#testing) | hermetic layer, GPU layer, five mandatory tests, kernel coverage gates |
| [Repository layout](#repository-layout) | where each module lives |
| [How to extend](#how-to-extend) | a model, an embedding model, a pipeline, a kernel, multimodal |
| [Model capability contract](#model-capability-contract-acceptance-criteria) | required engine integrations and reuse rules for a new model |
| [Major subsystems](#major-subsystems) | qwen4exp, deepseek41, qwen2vl, MTP, DFlash2, ONNX service |
| [Device profiles](#device-profiles) / [Model profiles](#model-profiles) | the two policy layers and their boundary |
| [Conventions](#conventions) | style and repo rules |
| [Environment variables](#environment-variables) | every `PF_*` knob in condensed form |
| [Measured results and dead ends](#measured-results-and-dead-ends) | what not to retry |
| [Invariants and gotchas](#invariants-and-gotchas) | rules that fail silently |
| [Quick verification](#quick-verification-before-finishing-a-change) | the pre-commit run |

## What this is

A from-scratch C++17 + SYCL LLM inference engine for quantized GGUF models on
Intel GPUs, with a host CPU backend (`--device cpu`, AVX2 / AVX-VNNI / AVX-512
selected at run time) and a separate path for GGUF BERT embedding models
(`src/embedding/`, CPU / GPU / NPU through the ONNX executor). The reference
model is Qwen3.5-0.8B (Q4_K_M) on Iris Xe-LP, but the engine is
architecture-agnostic: types are selected through `src/model/arch/registry.h`
and the internal `kLoaders[]` table in `src/model/arch/registry.cpp`. It
contains a GGUF loader, a quantized SYCL kernel library, a paged-KV
continuous-batching engine with a reusable prefix cache, an OpenAI-compatible
HTTP server, a CLI, a router for multiple models, and an ONNX model service.

The GPU path prefers a Level Zero device and otherwise falls back to
`sycl::gpu_selector_v` (`src/device/device_select.h`); an explicit
`ONEAPI_DEVICE_SELECTOR` still wins. This is not cosmetic: on a host exposing
the same card through OpenCL and Level Zero, `gpu_selector_v` picks OpenCL,
which has no SYCL Graph extension, and the decode exits with a graph error.
Dense (or hybrid) models can be split by layer with `--layer-map` (pipeline
parallel); each device owns the paged KV of the attention layers it computes.

## Documentation

`docs/` is the source of truth for *why*; the index is
[`docs/README.md`](docs/README.md). Read the relevant doc before changing a
subsystem.

| doc | subject |
|---|---|
| `docs/architecture.md` | module map, runtime object model, data flow, threading, invariants |
| `docs/design/01-model-loading.md` | GGUF parser, mmap, registry, tensor binding, dev_ptr, CLI flags |
| `docs/design/02-quantization.md` | ggml K-quants, SIn int8, u4/k5/cb4 stores, `xq`, DP4A, oneDNN |
| `docs/design/03-kernels.md` | every kernel: layout, geometry, tuning, how to add one |
| `docs/design/04-engine.md` | `seg_plan`, `build_plan`, `record_forward`, graphs, prefill/decode, `step_info` |
| `docs/design/05-kv-cache.md` | paged KV, virtual-USM block pool, KV types |
| `docs/design/06-prefix-cache.md` | chained hashes, recurrent checkpoints, VRAM/RAM/disk tiers |
| `docs/design/07-sampler.md` / `08-tokenizer.md` | sampling; byte-level BPE and chat templates |
| `docs/design/09-server.md` | OpenAI HTTP API, scheduler, SSE, stop strings, field matrix |
| `docs/design/10-multimodal.md` / `13-audio-video.md` / `21-mineru-qwen2vl.md` | image / audio / video towers and MinerU |
| `docs/design/11-qwen35-model.md` / `18-qwen4exp.md` / `23-deepseek41.md` / `24-arch-modules.md` | the model architectures and the arch contract |
| `docs/design/12-build-and-testing.md` | build targets, test matrix, verification, debugging |
| `docs/design/14-dflash2.md` / `15-moe-ncmoe.md` / `16-router.md` | drafter, routed experts, multi-model front end |
| `docs/design/17-onnx-service.md` | ONNX graph, transforms, operators, executor, NPU path, wire protocol |
| `docs/design/19-c-api.md` / `20-python-binding.md` / `22-pipelines.md` | embedded ABI, Python wheel, request pipelines |
| `docs/design/25-embeddings.md` / `26-research.md` | GGUF BERT encoders; isolated FFN research C API and the worker's C API plane |
| `docs/design/27-inkling2.md` | Inkling-2-Mini: 48-visit looped MoE, relative attention, shortconv, NVFP4, prefix cache, inkling2v |
| `docs/PERFORMANCE.md` | **the measured throughput table** with hardware, build, harness, command |
| `docs/hardware/arc-a770.md` | **Intel Arc A770 (DG2/Xe-HPG) hardware guide**: article facts vs project measurements, two-card topology, roofline, measured tuning playbook, dead ends and a new-kernel checklist |

## Build

```bash
source /opt/intel/oneapi/setvars.sh
cmake -S . -B build
cmake --build build -j$(nproc)
```

* `icpx` is required; CMake sets `CMAKE_CXX_COMPILER` to it **before** `project()`. Setting it afterwards leaves `g++` cached and the first `-fsycl` fails.
* oneDNN is expected at `/opt/intel/oneapi/dnnl/2026.0` (`-DDNNL_ROOT=` overrides). The binary's RUNPATH points at that removed path; without `setvars.sh` the 3.13.2 library from `dnnl/2026.1/lib` is not found at all. `PF_ONNX_*` numbers taken before the library change are stale.
* The Docker base is `intel/oneapi-toolkit` (2026 rename of `oneapi-basekit`); the 2026.2 tag is `2026.2.0-devel-ubuntu26.04`. `ocloc` comes from `ppa:kobuk-team/intel-graphics`, not the toolkit image. The 2026.2 runtime makes `enable_profiling` cost 24x per launch; that queue property is now opt-in.
* Debug builds force `-O2` for device code — at `-O0` IGC's image becomes huge and translation looks like a hang.
* Source files are listed explicitly in `CMakeLists.txt` (no globbing). Add new `.cpp` files there.
* **Watch the memory.** A 20-way parallel Debug SYCL build OOM-kills on a 30 GB box; use `-j4`. A killed build looks like a compile error with no message.

### AOT builds

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSYCL_INFER_AOT=ON -DSYCL_INFER_AOT_JOBS=6
cmake --build build --target sycl-infer -j$(nproc)
```

* Device lowering (`llvm-foreach` → `ocloc`) runs at **final link**, never at `-c`; `make -j` does not parallelise it. `-DSYCL_INFER_AOT_JOBS=N` sets `-fsycl-max-parallel-link-jobs=N`; lower it on memory-constrained hosts. `-fsycl-device-code-split=per_kernel` lets images be skipped individually.
* **AOT flags and the library you link must agree.** Linking the AOT `libsycl_infer_core.a` into a JIT binary crashes in `DeviceKernelInfo::setCompileTimeInfoIfNeeded`. Build hand-written tools against a JIT archive (`build-opencode-jit/libsycl_infer_core.a`). See *Benchmarking*.
* An Xe2 AOT target (`lnl`/`bmg`) must omit `nat_gemm`'s SG=8 image (`SI_NO_SG8`); ocloc rejects `reqd_sub_group_size(8)` there.
* Use Release: Debug `-g` makes each device image several times larger to lower.
* The `ocloc` compiler cache does not work on the distro driver. The runtime JIT cache (`SYCL_CACHE_PERSISTENT=1`) crashes every GPU test binary on the 2x A770 box; use AOT there.

## Run

Binary startup needs the oneAPI runtime libraries; `source /opt/intel/oneapi/setvars.sh`
handles it, or:

```bash
export LD_LIBRARY_PATH=/opt/intel/oneapi/2026.2/lib:/opt/intel/oneapi/compiler/2026.2/lib:$LD_LIBRARY_PATH
```

```bash
./build/sycl-infer --model /path/to/Qwen3.5-0.8B-Q4_K_M.gguf serve
./build/sycl-infer --model ... gen --prompt "Hello" --max-tokens 32
./build/sycl-infer --model /path/to/bge-m3.gguf --device cpu embed --prompt "hello"
```

The router is a separate binary with no SYCL/oneDNN dependency:
`cmake -S . -B build-router-only -DSI_ROUTER_ONLY=ON ...`, then
`./build-router-only/sycl-infer-router --config router.json [--check]`.

`--kv-type K:V` sizes K and V independently. **The attention error is dominated by V, not K**: on the 27B, `i4:i8` measures mean|diff| 0.061 vs i8's 0.035 and i4's 0.183. But `i4:i8` is a *capacity* setting, not a correctness guarantee — a KG-extraction prompt returned `{"facts":[]}` under `i4:i8` where `i8` returned facts; the i4 K Hadamard rotation (`PF_KV_ROT`, default on for GPU i4) fixes some prompts but not that one. Keep `i8` for greedy extraction. TurboQuant/QJL at 3-4 bits are still 13.5x worse than i8; do not implement them for this.

`--max-slots N` bounds concurrent sequences and sizes the **recurrent** state (1.125 GiB/card at the default 16 on the 27B) — the cheapest context headroom there is. It is not the row ceiling: `kMaxB` (32) is the compile-time ceiling, `--max-slots` (16) is policy.

`--yarn` enables NTK-by-parts context extension, **default off**; a factor <= 1 prints one line and disables itself. It extends the window but does not save KV memory and zero-shot costs quality. `--ctx 1048576 --yarn` on a 32k-trained model derives factor 32.

## Testing

Tests default to the 0.8B model and need the GPU. Strict kernel tests set `PF_DP4A=0`. The exceptions (`test_k5_gemv`, `test_quant_audit`, `test_w4*`, `test_gemv_stride`, `test_iq_dequant`, `test_27b_prefill`, `test_spec`) default to the 27B as `argv[1]`. `test_q4_batch`/`test_q4_verify` need the 4-shard qwen4exp GGUF and an AOT build.

```bash
ctest --test-dir build -L hermetic --output-on-failure        # no GPU, no model
ctest --test-dir build -L gpu --output-on-failure             # -DSI_REGISTER_GPU_TESTS=ON + model path
```

Useful hermetic tests: `test_tokenizer`, `test_chat_template`, `test_response_parser`, `test_sse_cancel`, `test_sampler`, `test_guided`, `test_model_profile`, `test_dev_profile`, `test_hparams`, `test_f16conv`, `test_yarn`, `test_kv_type`, `test_quant_synth`, `test_w8_layout`, `test_chat_builtin`, `test_request_parse`/`test_response_json`/`test_control`, `test_url_fetch_*`, `test_router_*`, `test_embed_tokenizer`, `test_arch_ops`, `test_mm_step`, `test_quant_synth`.

**Five tests are mandatory after touching a kernel or the engine**:
`test_gpu_stages`, `test_gpu_vs_ref`, `test_forward`, `test_decode_vs_prefill`, `test_sched`.
The first three are prefill-only and blind to decode bugs; **any single-token change must run `test_decode_vs_prefill`**. `test_sched` is the only batched-decode coverage — its last section decodes 20 rows and requires every row's logits to move between steps.

### Kernel unit tests (mandatory)

Every kernel entry point has a model-free unit test that is part of the change that adds or changes the kernel. An end-to-end run cannot attribute a moved logit to one of ~500 launchers, and a stage test needs a model and a forward.

| launcher tree | declaration | test location |
|---|---|---|
| `src/backend/gpu/kernels/*.cpp` | `src/backend/gpu/kernels/kernels.h` | `tests/backend/gpu/kernels/test_*_units.cpp` |
| `src/backend/cpu/kernels/*.cpp` | `src/backend/cpu/cpu_types.h` | `tests/backend/cpu/kernels/test_cpu_*_units.cpp` (hermetic) |

Reference ladder: (1) hermetic scalar reference, (2) CPU twin that itself has a scalar test, (3) exactness/property for data movement. Use a fixed seed, tail shapes, an inactive row/slot, a partial tile; assert value **and** size and print `max|diff|` against `max|expected|`; use the kernel's own tolerance (bit-exact for copy/pack, documented quantized error for int8/u4). `ci/kernel_test_map.txt` names the test for every declaration; `ci/check_kernel_coverage.py` (the `kernel_coverage` ctest) fails when a row is missing, names a non-existent test, or an `!integration` row has no reason. `python3 ci/check_kernel_coverage.py` before finishing a kernel change. `ci/check_arch_boundaries.py` enforces the model/engine boundary.

## Repository layout

```
src/common/     quant.h, w8.cpp, w4.cpp, dp4a.h, cpu_isa.*, jsonrpc.h, exit_codes.h,
                onnx_wire.*, onnx_activation.h, onnx_types.h
src/device/     device_profile.h, device_select.h, device_registry.cpp, profiles/<card>.cpp
src/backend/    backend.h, dnnl_gemm.*, weight_store.{h,cpp} (the single device weight store;
                model.h includes no SYCL), gpu/gpu_backend.cpp, cpu/cpu_backend.cpp
src/backend/gpu/kernels/  kernels.h, kernel_utils.h, kv_type.*, one .cpp per kernel
src/backend/cpu/kernels/  one .cpp per host kernel (compiled -fno-sycl, ISA variants)
src/backend/npu/          Level Zero NPU executor + IR frontend + constant folding
src/model/      gguf.*, model.*, model_types.h, arch_util.h, arch/registry.*,
                model_profile.h, tokenizer.*, dflash.*, onnx/ (graph, transforms)
src/model/arch/<arch>/    load.{h,cpp}, profile.cpp (+ tensors/accessors/hparams for owned forwards)
src/embedding/  GGUF BERT encoders: sp_tokenizer.*, bert_model.*, embedding_engine.*, embedding_http.*
src/mm/         vision/image/video/audio/audio_model/multimodal.{h,cpp}
src/engine/     engine.*, engine_types.h, graph.cpp, engine_kvpool.cpp,
                engine_prefix_cache.cpp, moe_cache.*, pc_ram.*, pc_disk.*, sampler.*,
                guided.*; spec/ (mtp, dflash, state headers); arch/<arch>/ (model-owned forwards)
src/server/     chat.*, chat_template.*, response_parser.*, sse.h, scheduler.*, server.*,
                control.cpp, pipeline_http.*, onnx/
src/main.cpp    CLI (serve/gen/embed); MinerU lives in tools/mineru/
src/pipeline/   request-level multi-step orchestration (registry empty by default)
src/router/     sycl-infer-router: config, registry, rpc_client, supervisor, proxy
src/ui/         sycl-infer-ui: Python 3.14 web dashboard/chat + /v1 gateway (no SYCL; own pytest suite)
src/capi/       C ABI implementation + thread-local kv_scope (embedding in capi_embedding.cpp)
src/onnx_api/   libsycl_infer_onnx: graph/executor + onnxwire
include/sycl_infer/  sycl_infer.h, onnx.h, sycl_infer_research.h (research only)
research/       isolated FFN capture / pattern / similarity C API + its own test
python/         ctypes binding, wheel packaging, research.py (explicit import only)
tests/          mirrors src/; tests/backend, tests/model, tests/server, tests/engine, tests/mm,
                tests/router, tests/onnx, tests/embedding
ci/             check_arch_boundaries.py, check_kernel_coverage.py + kernel_test_map.txt, Dockerfiles
tools/mineru/   standalone sycl-infer-mineru client (not a server pipeline)
third_party/    httplib, json, minja, unicode tables, stb, level_zero_npu (do not edit)
dev/            gitignored one-file harnesses and probes; they rot silently
```

## How to extend

### Add a model architecture

**Declare architecture-specific facts; never hardcode them at the use site.** Enumerate what can differ (RoPE layout, M-RoPE axis mapping, image floors, attention geometry, pad tokens, KV/recurrent layout) and give each a name in `model_profile` (policy/capabilities) or loader-filled `hparams` (file/geometry facts). This is not style: Qwen3.5's `rope.dimension_sections = [11,11,10,0]` sums to `n_rot/2` exactly like Qwen2-VL's *blocked* sections, so a `sum == n_rot/2` predicate sent 35B image prompts through the wrong M-RoPE (`WORLD` → `VOWEL`). `hparams::mrope_interleaved` is now a loader fact carried into `step_info`.

1. Create `src/model/arch/<arch>/load.cpp` (`si::arch::load_<arch>`) and `profile.cpp` (complete `model_profile`, `key` byte-identical to `general.architecture`), declared in `load.h`. Use `arch::bind_tensor` / `bind_f32` from `arch_util.h`.
2. Register the row in the **internal** `kLoaders[]` in `src/model/arch/registry.cpp`. The public `registry.h` and `model_profile.h` need no change.
3. A generic-plan architecture stops there (`arch_ops_for(generic_plan)` is null). A model-owned forward also needs `src/model/arch/<arch>/{hparams,tensors,accessors}.h`, `src/engine/arch/<arch>/{forward*,runtime.cpp,state.h}` and a `kArchOps[]` row in `src/engine/arch/registry.cpp`. Declare forward entry points in a local `forward.h`, never `engine.h`. See design 24.
4. Add every `.cpp` to `CMakeLists.txt`. Unknown architecture still throws `unsupported architecture: <name>`.
5. `validate_hparams` runs after every loader — a memory-safety guard, not precision: `attn.cpp`'s generic kernel needs `head_dim` a multiple of 32 and <= 256 or it overruns its register array. Wide heads opt in via `arch_hparams::wide_head_ok`.
6. Pin the profile in `test_model_profile`, a model-owned row in `test_arch_ops`, keep `check_arch_boundaries.py` clean. The qwen35/qwen35moe provenance strings intentionally cite the pre-move loader paths — do not "fix" them.

**A new architecture is not accepted until it satisfies the capability
contract in the next section.** Adding only a loader + generic plan is the
floor, not the deliverable: the model must either use every engine mechanism
below or declare an explicit, measured opt-out in its profile.

### Model capability contract (acceptance criteria)

This is the acceptance bar for any new architecture, and the rule for changing
an existing one. The engine's value is its shared machinery; a model that
re-implements it is a regression even if its logits are right. **Reuse is
mandatory, opt-out is evidence-based.**

Every capability below is a *declared* property, not an accident of leaving a
default in place. State it in `src/model/arch/<arch>/profile.cpp`, pin it in
`test_model_profile`, and back it with the named test. A capability that is
genuinely unsupported is allowed, but it must set the profile field false and
carry a specific measured/structural reason in `spec.why`; a silent fallback is
not.

| capability | how a model gets it | required evidence |
|---|---|---|
| generic forward | `fwd = generic_plan`, no `arch_ops` row | runs `test_forward`, `test_gpu_vs_ref`, `test_decode_vs_prefill` |
| **continuous batching** | the scheduler path: admission + per-slot state (`max_slots`/`state_slots`), chunked prefill, round-robin batched decode. A model-owned forward sets `owns_request_path = false` and wires `prefill_text` + `decode_batch` (+ `slot_zero`); `owns_request_path = true` (direct `generate`) is a serialising opt-out | `test_sched` (concurrent admit §6, prefill oracle §7, 20-row §8) or the model's own batch oracle (`test_inkling2_batch`) |
| chunked prefill | `policy.prefill = chunk32` and a chunk-aware `prefill_text`; `whole_prompt` only when the forward chunks internally | `test_decode_vs_prefill`, `test_27b_prefill` |
| paged KV / paged attention | generic `engine_kvpool` + shared attention kernels; a model-owned KV must be block-addressed with a real block id space (`kv_bookkeeping_only`) | `test_decode_vs_prefill` at depth, `test_pc_gpu` |
| batched decode | generic `decode_batch` at `max_decode_rows = 0` (ceiling `kMaxB`), or a model-owned `decode_batch` with `max_decode_rows > 1`; rows must be exactly `n_rows`, never a rounded bucket | `test_sched` (20-row oracle) or the model's own batch oracle (e.g. `test_inkling2_batch`) |
| prefix cache | `policy.prefix_cache = true`; generic GDN/conv checkpoint, or `pc_*` hooks that serialize/restore the model's extra state at a 32-token boundary | `test_pc_gpu` / `test_pc_ram` / `test_pc_disk`, plus a model-specific resume test |
| sampler features | route through the shared `sample_token`/`sample_and_emit` so temperature/top-p/top-k/min-p, repeat/presence/frequency penalties, `logit_bias`, `logprobs`/`best_of` scoring and JSON-schema guided decoding all work; a direct-path forward that drops one states it (ds41 reports `logprobs: null`) | `test_sampler`, `test_guided`, `test_sched` logprobs section |
| KV type / quantization | the shared paged KV must honour `--kv-type K:V` (i4/i8/bf16/f16/f32) and the i4 K Hadamard rotation; a model-owned KV names its fixed type in `policy.kv_type` (Inkling/`f16`, ds41's `f32 (K==V latent)`) | `test_kv_type`, `test_decode_vs_prefill` with a non-default `--kv-type` |
| quantized weight stores | `rep.sin_w8` / `rep.dnnl_int8` / `rep.raw_gemv_decode` select the shared SIn int8, oneDNN int8 and native u4/k5/cb4 stores, decoded by the shared DP4A kernels — never a private dequantize+GEMV.  A model whose geometry has no shared store says so with `rep.arch_dnnl_int8 = true` (the architecture owns a oneDNN int8 store for its own expert planes) | `test_gpu_vs_ref`, `test_w4*`, `test_k5_gemv`, `test_gemv_stride` |
| multimodal | `spec.multimodal = true` + a `vision` kind matching the mmproj; `spec.mm_owned_prefill` if the forward owns its chunker | `test_multimodal`, `test_mm_step`, model tower test |
| MTP / NextN | `spec.mtp = true` (generic trunk NextN) or `spec.mtp_owned = true` when the model-owned forward runs its own draft/verify (qwen4exp 35B, `--mtp`); the GGUF must bundle `blk.<n>.nextn.*` (a Q8_0 sidecar for qwen4exp) | `test_spec` (margin oracle), `--mtp` smoke run, `test_q4exp_mtp_accept` |
| DFlash2 | `spec.dflash = true`; a compatible drafter GGUF | `test_spec` |
| YaRN context extension | consume `rope_freqs_for(dev)` / `d_rope_mscale_` from the shared `build_rope_freqs`; a no-RoPE or owned-RoPE forward states it (Inkling has no RoPE; ds41 passes its own YaRN params) | `test_yarn`, plus a model-specific RoPE check if the forward owns it |
| multi-GPU | `--layer-map` / `policy.auto_layer_map` + `policy.md_split_tiers` (per-`n_embd` recommended split) + `md_splits`; per-device KV/state and per-tensor upload where the blob cannot be split (`split_per_tensor_upload`) | run the two-card split in `test_decode_vs_prefill`; `test_dev_resolve` |
| XMX / oneDNN int8 | `rep.dnnl_int8 = true` so the shared int8 matmul store and attention XMX path apply, or `rep.arch_dnnl_int8 = true` when the architecture owns the store for its own geometry; never hand-write a parallel GEMM | cosine/logit check against the reference store; `test_gpu_vs_ref` |
| CPU backend | a generic-plan model runs on `--device cpu`; a routed-MoE model must also reach the CPU kernel twin | `test_cpu_*_units` for any new CPU kernel |

Rules that make the contract real:

* **Reuse before adding.** A new model may add loaders, `arch_hparams`,
  `arch_layer`/`arch_model_extras`, profile fields and `arch_ops` hooks. It may
  add a kernel only when no shared kernel expresses the geometry; that kernel
  then needs a `ci/kernel_test_map.txt` row and `check_kernel_coverage.py`
  passes. A model-owned `forward*` is the last resort, permitted only when the
  generic `seg_plan`/`record_forward` cannot represent the math (as with
  qwen4exp's HC/PLE/QSA, ds41's cross-layer compressed caches, Inkling's 48
  visits) — and it must still call the shared kernel library and the shared
  KV/prefix/scheduler machinery rather than a private copy.
* **Continuous batching is the default, not an add-on.** A scheduler-driven
  forward (`owns_request_path = false`) must provide `prefill_text` +
  `decode_batch` + `slot_zero`; `test_arch_ops` refuses a row that routes
  requests through `generate` by omission. A model that can only run one
  sequence end-to-end (ds41's per-sequence compressed caches) sets
  `owns_request_path = true` and says why; it then serialises every request and
  cannot serve concurrent clients, which is a deliberate, measured cost.
* **A model-owned forward must still wire the scheduler path**:
  `decode_batch`/`prefill_text`/`slot_zero` (or `owns_request_path` with
  `generate`) plus the prefix-cache hooks it needs. It does not get to bypass
  paged KV, continuous batching, batched decode or the prefix cache by omission.
* **Opt-outs are declared and tested, not inferred.** `max_decode_rows = 1`,
  `prefix_cache = false`, `owns_request_path = true`, `spec.mtp/dflash = false`
  are acceptable only with a concrete reason (measured throughput, missing
  checkpoint state, no NextN block, per-sequence state that cannot be batched)
  in `spec.why`, pinned by `test_model_profile`. qwen4exp (two rows 0.85x),
  qwen2vl (per-page crops, no GDN state) and deepseek41 (per-sequence
  compressed caches, direct request path) are the precedents; "not implemented
  yet" is not a reason that ships.
* **No generic-file escape hatch.** Capability differences go through
  `model_profile`, `arch_ops` or an arch virtual — never an
  `if (model == ...)` in `engine.cpp`/`scheduler.cpp`. `check_arch_boundaries.py`
  enforces the naming half; the arch-ops test pins the row shape.
* **A capability claim without its test is not a claim.** If you enable
  continuous batching, chunked prefill, prefix cache, batched decode,
  multimodal, sampler features, a KV type or MTP for a model, the named test
  must exercise that model's path; a green generic test elsewhere is not
  evidence for a model-owned forward.

### Add an embedding model

GGUF `general.architecture == bert` is **not** loaded through `model::load`: a bidirectional encoder has no LM head, KV pool or sampler. The CLI detects it with `embedding::is_embedding_model()` before `engine` is built. One GGUF is lowered once to an in-memory ONNX graph shared by CPU/GPU and NPU. **Embedding tables are copied, not transposed**; matrix weights are transposed; the attention output transpose is `{0,2,1,3}`. The graph must stay in opset1 primitives: Lunar Lake rejects IR `LayerNorm` and ONNX `Gelu`, so both are decomposed. BGE-M3's tokenizer is SentencePiece Unigram (`t5`), not BPE. The graph axis is `--embed-max-seq`, not `--ctx`. See design 25 and `docs/guides/c-api.md`.

### Add a pipeline

Admission rule: only when it needs in-process engine/prefix/verify state, has a measured server-side win, or shares the server's concurrency/cancel/resource account. A client-side "call the model several times" workflow belongs in `tools/`. Implement the `pipeline` interface (`src/pipeline/pipeline.h`), keep prompts/grammars in TU without `engine`/SYCL, register at `serve()` startup, expose only `GET /v1/pipelines` and `POST /v1/pipelines/{id}/run`. MinerU is deliberately **not** a pipeline. See design 22.

### Add a kernel

1. Add `src/backend/gpu/kernels/<name>.cpp` with the launcher and kernel lambdas in the same TU; include `"kernels.h"` and `"kernel_utils.h"`; device helpers live in `si::kd` in `kernel_utils.h`. Do not put kernel bodies in headers.
2. Declare the launcher in `kernels.h`, add the `.cpp` to CMake, add a model-free unit test and a row in `ci/kernel_test_map.txt`, run `ci/check_kernel_coverage.py`.
3. A tuned constant measured on one card belongs in that card's device profile, read through `si::dev::for_queue(q)` — never a literal in the launcher.
4. CPU kernels add a `.cpp` in `src/backend/cpu/kernels/`, a declaration in `cpu_types.h`, forwarding in `cpu_backend.cpp`, and **both** the CMake source list and `SI_CPU_SOURCES` (`-fno-sycl`). Use `par(...)` and `isa().dot_f32` / `dot_i8`.

### Add a kernel stage test

Add `tests/backend/gpu/kernels/<kernel>_stage.cpp` defining `void stage_<kernel>(si::stage_env&)`, declare it in `stage_tests.h`, call it from `test_gpu_stages.cpp`, add the file to that test's CMake source list.

### Multimodal input

The vision encoder is driven by a separate `clip` mmproj GGUF (`--mmproj`). One `vision_model` serves qwen3vl and qwen2vl; `model_profile::vision` selects the tower and the mmproj's `clip.projector_type` is cross-checked. Image preprocessing does Qwen-VL smart resize, Pillow-compatible bicubic resample and CHW normalization. Both host and device encoders must agree to ~2e-4 (`test_multimodal`). The vision linears run on oneDNN int8 by default for qwen2vl/deepseek41v, **off for qwen3vl** (2.17x faster but cos 0.9976 and drops page OCR). The 80-wide attention default is the bit-exact ILP shape `BQ=48,BK=32,WG=1024,SG16,RQ2/RQP2` (`PF_VIT_ATTN=70`). Multimodal prefill uses chunk-batched mode 2 (`PF_MM_BATCH_PREFILL`, off on the pipelined two-GPU path). The M=1 decode fuses activation quantization into the int8 GEMV group (`i8_grp_quant_gemv_launch`). MinerU's 21 content crops are encoded in one `encode_device_batch` call by default (`PF_MINERU_BATCH_VISION=1`; `=0` restores per-crop calls): linears/per-row kernels see all rows, RoPE and attention stay per crop with offsets, and the page md5 is unchanged. An image consumes `max(nx,ny)` positions but contributes `4*nx*ny` tokens, and media tokens never reach `tok_embd` (the embed kernel copies `img_embd[img_row[t]]`).

Audio: WAV native or ffmpeg fallback → log-mel (16 kHz, 25/10 ms, 128 bins) → AuT-style tower from a **separate** `--audio-mmproj`. Its int5 linears stay on `vit_gemm` by default (`PF_AUDIO_DNNL` is opt-in: int8 moves the host/device error to 7.2e-2 against a 1.7e-2 gate). Video: uniform frame sampling (max 16 frames, side 768), M-RoPE `(frame,row,col)`. Mixed media is assembled by `mm_build_prompt_mixed_device`; media paths bypass the prefix cache and use single-sequence `generate_mm`.

## Major subsystems

### qwen4exp (`Qwen3.8-Flash-Next`)

Two files share the `qwen4exp` architecture key. **Qwen3.8-Flash-Next** is the 104 GiB
four-shard model: 48 layers (36 GDN + 12 full attention), `n_embd` 2560, hyper-connections
(4 streams, low rank 320), PLE on layer 1 (16 n-gram hash rows from a 26.8 GiB IQ4_NL table),
QSA on the 12 full-attention layers, and 512 routed experts top-10. Its separate NextN GGUF
(`block_count 49`, `nextn_shared_target_tensors`) is not bound by the loader, so model-owned
MTP stays off. **Qwen4-35B-A3B** is the 35B two-shard sibling: 40 trunk layers plus a bundled
`blk.40.nextn.*` block (`nextn_predict_layers = 1`), `n_embd` 2048, 16 query / 2 KV heads x
256, HC 4 streams / low rank 256, 256 experts top-8, expert FFN 512, merged tensors
(`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject` bound as interior-view `wt` slices) and
per-layer expert types (gate/up IQ4_XS 0-7, Q4_K 8-31, Q5_K 32-39; down Q5_K/Q5_1/Q8_0 and
Q6_K on the last eight). On 2x16 GB it is fully resident 40/40 layers; the u4 gate/up bank is
capacity-gated (`policy.u4_expert_bank`) and the fused u4/cb4 prefill kernel is A770-default.

**Policy is the model profile** (`src/model/arch/qwen4exp/profile.cpp`): `fwd = hc_ple_qsa`,
`max_decode_rows = 1`, chunked prefill (`kMaxB*kMaxT` internally), prefix cache on (checkpoint
carries GDN/conv state plus PLE history and QSA pool/ring), `policy.mtp_k = 4`,
`policy.head_split = true`, `policy.decode_graph = true`, `auto_capacity = true`, KV tiers f16
<= 64k / i8 > 64k / i4 > 256k, `qsa_sel_dev_depth = 8192`. `spec.mtp_owned = true` and the
generic `spec.mtp = false`; `--mtp` is opt-in. `--moe-vram-mb` is a ceiling, not a guarantee:
the bank is clamped to actual free memory after the KV/activation allocations, `PF_Q4_BANK_CLAMP=0`
disables the clamp only for A/B, and the u4 gate/up store is skipped when the whole expert set
does not fit beside KV. `--max-slots 1` is required at 1M context (per-slot selector pools grow
with depth). **Current performance tables and exact commands are in
[`docs/PERFORMANCE.md`](docs/PERFORMANCE.md) §5; design details and invariants are in
[`docs/design/18-qwen4exp.md`](docs/design/18-qwen4exp.md); the detailed campaign/decision log
is archived in [`docs/history/qwen4exp-performance.md`](docs/history/qwen4exp-performance.md)
and [`docs/history/qwen4exp-design.md`](docs/history/qwen4exp-design.md). Do not quote the
history archive as current.**

**Decode path (current).** The model-owned `q4_forward` runs a recorded two-phase decode graph
(`PF_Q4_DEC_GRAPH`; dense QSA region and recorded sparse QSA graph `PF_Q4_DEC_GRAPH_SPARSE`
with `qsa_dyn_info`), re-arms the deferred QSA indexer update on every dense replay (so a short
prompt crossing 2048 keeps the host pool current), and splits the int8 LM head across both
GPUs (`policy.head_split`; `PF_HEAD_U4` defaults off when the two-GPU int8 split is available,
explicit env wins). QSA decode uses direct paged-KV attention (`qsa_attn_direct_launch`, f16/i8;
i4/mixed gathers), parallel indexer norm/RoPE, exact top-k (single-WG 1024-thread packed
histogram/top-k or parallel), and parallel kp-boundary update; selector threshold 8192. Sparse
prefill uses the same direct attention path (`PF_QSA_DIRECT=0` restores gather+classic). Decode
kernel defaults live in `arc_a770.cpp`/`device_profile.h`: HC cooperative sublayer, GDN/attention
persistent/fused paths, router+shared fusion, PLE fused/grid, head split, ordered u4 pair
verify gate/up, two-row HLOAD down, Q5_K gate/up HLOAD; `test_q4_graph` requires graph/direct
bit equality. Prefill is chunked at 1024; routed experts use DP4A Q5_K/Q6_K tiled kernels
(`moe_q5_dp4a.cpp`/`moe_q6_dp4a.cpp`) and fused u4/cb4 gate+up (`moe_grp_u4_fused_launch`),
with the Q6_K 210-byte block alignment invariant (2-byte loads via `q6_load16`). Q5_K/Q6_K
DP4A changes fp32 accumulation order and is accepted on the near-tie contract, not bit-identity.

**MTP / NextN (35B).** `--mtp` binds the bundled block (or `PF_Q4_MTP_DRAFT_FILE=<sidecar>`
Q8_0 sidecar) into `qwen4exp_model_extras::draft_layer` outside `m.layers`; the draft runs on
the second device with a cached grouped-int8 dense store, command graph, device token chain,
Q8_0 routed-expert dp4a, split head and router/HC fusions. Verify is a batched `q4_forward`
mode-2 with M=2..16 fused kernels (GDN pre/recur/gn+out, attention, HC/shared, SG=16 grouped
int8, ordered CSR gate/up, two-row down, batched/split head and argmax), exact GDN/conv/PLE
rollback and QSA ring rollback. Prompt preparation uses chunked prefill and 16-position
staging batches with exact compact `eh_proj` activation (`PF_Q4_MTP_COMMIT_BATCH=16`,
`PF_Q4_MTP_EH_SHARED=1`); the draft KV ring is dynamic (`PF_Q4_MTP_CAP=0`), and verify/rollback
buffers are lazily sized to the request's `k+1` rows (`n-1` GDN snapshot rows). Dense verify
below `idx_top_k = 2048`, QSA verify above (device selector + update-only path; unsupported
selector/staged KV logs and falls back to plain); `PF_Q4_MTP_QSA=1/0`, `PF_Q4_NOQSA=1`
override. The qwen4exp draft count defaults from `policy.mtp_k = 4` (CLI/env override). Quality is
judged by the margin oracle/selftest (`PF_Q4_MTP_SELFTEST`, `STATECMP`); teacher-forced sidecar
acceptance and latest throughput are in design 18 / PERFORMANCE §5. Defaults no longer require
`PF_HEAD_U4=0` or `PF_Q4_NOQSA=1` — the CLI keeps dense-below-2048/QSA-above policy.

**Placement and long context.** 35B dense trunk + full-residency expert bank (and capacity-gated
u4 gate/up bank) live on the cards; PLE and non-resident experts (104 GiB model) stay in host
RAM/disk; link-aware expert-slot tilt measures pinned H2D at startup. 1M context runs exact
per-token KV on the i4 tier with one slot and raw fully-resident experts. `attn_xmx_launch`
receives host `step_info` separately from the device `step_info` mirror on i8-KV prefill
(fixes the long-prefill crash); dense/sparse QSA paths keep `max|diff|=0` graph/direct tests.

**Two-stage prefill pipeline (`PF_Q4_PP`, auto-on).** Two contiguous GPU partitions split the
layers at the first `gpu.1` layer: stage 0 runs layers `[0,split)` on chunk `k+1` while stage 1
runs `[split,n_layer)` on chunk `k`, handing the boundary residual through two pinned host buffers
(2 x 32 MiB at the default 1024-token chunk) and two parity `step_info` slots. `PF_Q4_PP` defaults
to auto-on for eligible files (`PF_Q4_PP=0` disables; `PF_Q4_PP=1` forces past the auto-only >=1.5
chunk overlap heuristic). Every hard safety gate falls back to serial: two contiguous GPU
partitions, full-residency expert bank + on-device oneDNN shared-expert store for every layer,
stage-0 PLE layer, valid slot (`slot < state_slots_`), no multimodal/`mm_prompt`, no MTP/NextN
draft or verify, no host-router/`PF_Q4_HIST`/`PF_Q4_FFCMP`/`PF_Q4_NO_SHGPU`/`PF_Q4_PREF_DEV_IDS=0`/
ablation, and with the prefix cache on the PP chunk must equal `R`/the cold chunk grid
(`PF_Q4_PP_CHUNK=512` with PC falls back serial). Per-parity pending checkpoints commit in chunk
order (`k-2` after both stages of `k-2`), QSA flush/finalize is partitioned by attention layer,
and cancel/error releases pending states, discards deferred QSA updates and clears `pc_active`.
PC-on cold chunks use the host PLE epilogue/host QSA selector (near-tie vs no-PC); warm resumes
reproduce the cold PC run exactly (verified bit-exact at 4k and 128k, f16 and i8 KV; 128k PC host
peak ~7 GB with the default 4 GiB engram tier and GPU KV 1.28 GiB). Tests: `test_q4_pp`,
`test_q4_pp_units`; details in design 18 §4.2.1 and `docs/PERFORMANCE.md` §5.8.

**Bring-up defects that fail silently:** Q5_1 nibbles are interleaved halves
(`qs[i%16] >> 4*(i/16)`); K=320 (HC up) and K=640 (shared down) overflow the generic
256-superblock GEMV; Q6_K rows are 210-byte aligned (only 2-byte row starts, never assume-aligned
`vload<uint4>`); `ple_conv1d` is `[kernel][channel]`; the mode-1 prefill tail must take the head
from the last token; the host activation quantizer rounds its stored scale to f16; a missing
`mads`/QSA ring snapshot or a dense-graph replay that does not re-arm the deferred indexer update
fails silently. Further measurements/rejects live in the history archive and
[`docs/design/18-qwen4exp.md`](docs/design/18-qwen4exp.md).

### deepseek41 (`DeepSeek-V4.1-Flash`)

40-layer all-MoE, 64 query / **1** KV head, K==V 512-wide latent, 128-token sliding window, compressed KV owners `[2,8,14,20]`, DSA indexer 32x128 top 512, mHC 4 streams / 24 mix outputs / Sinkhorn 20, 384 experts top-6 + shared, Engram on layers 1 and 14, RMSNorm eps 1e-20.

Facts that fail silently: RoPE rotates the **last** 64 of 512 dims; K and V are the same latent and the attention output is de-roped before `wo_a`; compressed rows are group-shared (only owners write); candidate blocks only at layer 20; mHC's attention pre-mix is lagged one sublayer; router uses `sqrt(softplus)` with bias affecting selection only and weights `score/(Σ+1e-20)*1.5`; SwiGLU clamp is one-sided; the Engram table (110 GiB) is never uploaded; IQ3_XXS is a real type (layer 23); the GGUF chat transition is `<|Assistant|>` + `<think>`/`</think>`; `mm_prompt::n_rows` counts embedding rows.

The prefix cache is the **host** forward's: the GPU forward reports `cached_tokens = 0`, so a GPU run re-prefills.  The profile says so rather than letting a reader assume the shared cache reaches it.

Measured (2x A770): routed experts split across both cards (`PF_DS41_SPLIT`) following the link asymmetry, with a 4-way spin-waited staging crew (condvar wakes cost more than the copy); the generic KV pool is **not** allocated for ds41 (`[mem] kv=1`). Decode 353 → 124 ms/token with native Q5_K oneDNN stores; prefill 180 → 133. The store is exact in weights but not activation; the 32-token greedy text is identical on natural prompts, a forced stream diverges at a near-tie. See design 23.

### MinerU (`qwen2vl`)

24-layer dense Qwen2-VL, head_dim 64, no attention gate. Two load-bearing bugs: the q projection's head stride follows the presence of the attention gate (`qgate = gate ? 2 : 1`; a fixed `2*head_dim` makes every head read the next head's q, while a single-token teacher-forced result is still right), and K=896 is not a 256 multiple so those tensors are Q5_0/Q8_0 and must take the per-tensor/multi-device path. On one A770 the whole 1036x1036 page is 10.99/11.23 s warm with byte-identical output. MinerU image/chart extraction is always on.

### MTP / NextN

`--mtp N` drafts N tokens with the model's NextN head and verifies in one batched forward. Hard gates: the GGUF must bundle `blk.<n>.nextn.*` and the run must be a multi-device oneDNN int8 partition; otherwise one `[mtp]` line and plain decode. The draft consumes the trunk hidden *before* `output_norm`; the verify is dry (`step_info::mtp_dry`) with GDN/conv snapshots in `d_mtp_hist_`. The prefix cache commits after each completed prefill batch including the MTP layer's KV writes.

Measured 27B/2x A770: acceptance is the entire story; cycle cost is constant (~106 ms with adapt off) across prompts and speedup spans 1.33x–1.96x. MTP does not compose with batching (at S=8 plain batching wins 0.72x), so the server keeps it off by default (`PF_MTP_SERVER=1` restores it); with it on, a single greedy choice runs the architecture's own loop through `engine::generate_spec` (the `mtp_generate` arch hook) instead of `generate()`. It is a short-context win: at 128k the verify costs 1390 ms/cycle. Emitted stream is *greedy-equivalent in intent*, not byte-guaranteed (one ~130-token prompt diverges from token 11); the criterion is the margin oracle (`tests/engine/spec_oracle.h`), so a divergence counts only when the target was confident at that step. The recurrent-state stride bug (`kMaxB` vs `state_slots_`) caused all three historical USM-copy segfaults and is fixed. Do not retry: 2-bit draft/head, candidate-restricted head, head split across cards, merging commit/rollback barriers.

### DFlash2 (`--spec-type dflash2`)

A 5-layer draft head runs one non-causal forward over `[anchor, MASK x n_max]` in a private K/V ring and a selector scores top-K candidate sets per block position plus ordered pairs. Model: block 8, `n_max` 5, selector rank 256/top 16. Acceptance is prompt-dependent: at n_max=5, code 4.25 → 21.8 ms/token (3.08x), technical 2.19 → 35.8 (1.88x), story 0.49 → 77.0 (**0.92x, slower than no drafter**). The emitted stream is greedy-equivalent in *intent*, not byte-identical: the verify is a batched forward and a plain decode is a single-row one, so the two sum in a different order and a near tie can flip. `test_spec` judges it with the margin oracle (`tests/engine/spec_oracle.h`): a difference at a step whose top1-top2 gap is below 2 is a near tie and is benign, a difference at a confident step is a defect. The verify uses `mtp_verify`'s recorded graphs. Load-bearing bugs found by diffing against llama.cpp: `wk`/`wv` were never projected; the conv composed two coefficient tensors with mirrored axes; the draft's rope rotated 64 dims instead of 128. The top-k was 6 workgroups on a 512-EU GPU; slicing into 8 partials per row took 2.06 → 1.39 ms (S=8 is the optimum, not the occupancy maximum). **`PF_DFLASH_OPTIME` must not be read as device time** — A/B subtraction is not attribution on an in-order queue; the device timeline's `sum ≈ devspan` is the check.

### Inkling-2-Mini (`inkling2_loop`)

24 physical layers, core `[6,18)` visited three times (48 KV/conv slots), no RoPE:
learned relative bias (extent 1024 × 16), Q/K/R clip, per-query sink, log-scaled
queries on the 5 full-attention visits.  n_embd 2304, 24/8 heads × 128, 128 experts
top-8 with SiTU and NVFP4 (type 40, per-expert `.scale`), Q5_K/Q8_0 on layers 20-23.
Depth blocks (6) with learned queries, cross-pass low-rank controllers, causal
shortconv (k=4) on K/V/attn/ffn, final softcap 30.  The forward is model-owned
(deepseek41 shape): arch-owned f16 KV rings (SWA 1024, full ctx) and conv state,
an exact-prefix cache, and a host-USM residual stream across the two cards.  CPU
oracle in `forward_host.cpp`, GPU in `forward_gpu.cpp` + kernels/inkling2.cpp.
`--layer-map 0-11:gpu.0,12-23:gpu.1`; no weight replication.  The DSpark drafter
(markov/context head) is **wired end to end** behind `--spec-type dflash2
--spec-draft-model <dspark gguf>`: the arch owns the drafter (`arch_ops::
draft_setup`), the model-owned forward captures the four target taps, the drafter
proposes a block, a batched target verify accepts the greedy-matching prefix and
rolls back.  Measured **1.22x** decode at n_max 3 (179 → 147 ms/token, AOT, 2x
A770); the divergences from plain greedy are near ties whose continuations stay
coherent and on-topic, which is the same contract MTP and DFlash2 record (the
margin oracle, `tests/engine/spec_oracle.h`, decides).  It runs on the
model-owned request path (the CLI and the direct `generate` entry point); the
scheduler's batched decode does not draft yet.  Its GGUF loads (`markov_w1`
detects it; the loader binds `markov_w1/w2`, `joint_proj`,
`markov_ctx_mix/norm`, `mask_embd`, `token_embd_norm`, and per-layer
`ctx_mix/norm` + `attn_k_ctx`/`attn_v_ctx`), and its math is in
`kernels/dspark.cpp` with `test_dspark_kernels`; the end-to-end quality gate is
`test_inkling2_spec`.  See design 27.

Two defects were found in Inkling-2's own paths while wiring the capability
contract, and both fail silently:

* **The arch's prefix-cache restore left stale ring cells.**  The cache captured
  each sliding-window visit's *whole* ring, including the cells the sequence never
  wrote (a 12-token prompt fills 12 of 2047 cells), and the restore copied them
  back.  A fresh run has them zeroed (`reset_visits`), so the restore made the
  sliding-window attention read the *previous* run's keys: a cache hit produced a
  degenerate continuation ("1.1.1.1...") instead of the answer.  The restore now
  copies only the written cells and zeroes the tail, and `test_inkling2_spec`
  gates the resume (`a prefix-cache hit reproduces the plain answer`).
* **A second *fresh* prefill in one process diverges from the first.**  On 2x
  A770: the first generate is correct, the second differs from the first token
  ("## 1" instead of "The quick brown").  The prefix-cache path is unaffected
  (a full hit skips the prefill), the scheduler path is unaffected (it resets per
  slot), and the arch's direct path (`inkling2_gpu_generate`) is.  Not yet
  root-caused; the candidate is the per-forward scratch that `reset_visits` does
  not clear.  Until it is, do not read `PF_GEN_REPEAT>1` on this architecture as
  a reproducibility check - measure one cell per process.

### ONNX model service

Runs the document pipeline's layout/OCR/formula/table models. No OpenVINO/ONNX Runtime: a protobuf reader, graph IR with fixed-point transforms, operator library, SYCL kernels and a memory-planning executor. Every kernel takes shapes at runtime — the *graph* JIT is absent, the SYCL runtime JIT still applies to non-AOT builds. Inference is f32: bf16 made the layout detector 17% wrong. All twelve models load; seven covered by the corpus are exact or within f32 noise, the formula recogniser is integer-exact.

Key invariants: `q_copy_dev` from pageable memory is synchronous on this backend, so uploads are staged through pinned USM; a host value moved into the operator loop as a temporary is a use-after-free. The layout mask head is one `MaskBox` scan (9.5 → 0.2 ms) whose output keeps the leading batch axis `[B,300]`. oneDNN's matmul *bias* primitive is 4.5x slower, so bias stays in `bias_act_launch`. `Resize`'s source index must be integer arithmetic (a float reciprocal made 33/45 tables drop a leading character). Buffer borrowing is disabled in `Loop` bodies; carried values are device-resident, body inputs pinned, and a produced carried value gets a dedicated device buffer with its shape/count/dtype copied. Model results: end to end 865-893 ms/page on the bank report; the in-process pipeline is 0.996 s/page over 957 pages. VRAM: layout executor 443 MiB at N=1, ~0.42 GiB per image, N=24 fits. The NPU path (`src/backend/npu/`) is a separate Level Zero graph-extension executor: fixed-shape stages (OCR recogniser, classifiers) run there, precision-sensitive layout and dynamic-shape detectors do not. See design 17 and `docs/guides/onnx-inprocess.md`.

## Device profiles

**A constant measured on a particular GPU lives in that GPU's profile, not as a literal at its use site.** `src/device/profiles/<card>.cpp` is a complete implementation (values, key, matcher); `device_registry.cpp` holds `kDevices[]`; `device_profile.h` holds the struct and API. What belongs: occupancy, SLM budget, split heuristics, per-kernel shapes, vision tile, DFlash slices, i4 K rotation, and the *default* of measured on/off switches. What does not: model/run/host properties (`PF_Q4_TAIL_SKIP`, `--moe-vram-mb`, `--cpu-threads`, TB buckets, prefill chunk, QSA host flags), which would make a value look measured on a card it never was. A field marked INHERITED was not re-measured; say so.

Launchers use `si::dev::for_queue(q)` and `wg_clamped_for_queue(q, want)`, never `active()`/`wg_clamped()` — those resolve once from the first GPU, so a heterogeneous `--layer-map` would mis-tune the second card and could launch a work-group it cannot accept (A770 1024 threads vs Iris Xe 512). The lookup costs 0.039 us; an uncached `get_devices()` in `rmsnorm_launch` cost 3.2 ms/launch = 210 ms in one MTP verify. Do not put a profile read behind `static const = []{ ... active() ... }()`; use `profile_int`/`profile_flag`. `profile_int` folds env `0` into "unset", so a field whose `0` is a real value (`moe.cfg_dec`, split count 0) must read the raw env with a `-1` sentinel. `shape.rmsnorm_wg` is a hardware boundary; an unknown card warns with `key = unknown`. `PF_DEVICE_PROFILE` pins a profile, `-DSYCL_INFER_AOT_PROFILE=` bakes one; `PF_DEVICE_INFO=1` dumps it. Work-group widths must be template parameters. Write every field with a designated initializer. A layer map may mix profiles — this is supported, not an error. `CMakeLists.txt`'s `SYCL_INFER_AOT_DEVICE` is card-specific for the same reason.

## Model profiles

**A property of the model file or architecture lives in that architecture's profile, not in a model-flag ternary at the use site.** `model_profile.h` declares it; `src/model/arch/<arch>/profile.cpp` implements it completely with a `provenance` string. Geometry/file facts (RoPE layout, image floors, pad tokens, KV layout) go in loader-filled `hparams`, not profile policy. What belongs: forward kind, `policy.*` (max_decode_rows, prefill, prefix_cache, auto_layer_map, link_aware_bank, the per-size `md_split_tiers` that the synthesised map uses, md_splits, engram default, keep_file_cache, and the qwen4exp forward mechanisms `decode_graph`/`ple_device`/`full_residency_slotmap`/`u4_expert_bank`/`bank_q5k`/`qsa_pool`/`qsa_sel_dev_depth`, each still overridable by its `PF_*` A/B), `rep.*`, `moe` owner, `spec.*` capabilities with one `why`, the model card's sampling presets (`sampling.thinking` / `sampling.instruct`), and HC/PLE/QSA geometry. **Same-architecture, different-size models are expressed as tiers keyed by `n_embd`** (`policy.kv_tiers`, `policy.md_split_tiers`), so one profile covers e.g. the 35B and the 104 GiB `qwen4exp` without naming either file. What does not: per-card numbers, or per-file/run facts such as expert plane sizes, bank budget, KV type, a specific run's `--layer-map`, TB buckets, prefill chunk.

Exact-key detection: every `kLoaders[]` row carries a `const model_profile*`, and `model::load` refuses a row without one and refuses a key that is not byte-identical to `general.architecture`. An env var/CLI flag overrides a profile *default*, never a capability: `policy.prefix_cache == false` cannot be turned on by `PF_PREFIX_CACHE=1`, and `spec.mtp == false` prints `[mtp] <key>: <why> - MTP disabled` and stays off. There is deliberately no `PF_MODEL_PROFILE` pin. Runtime dispatch goes through `arch_ops_for(...)` (`engine::aops_`), not through the profile. `PF_MODEL_INFO=1` prints the resolved profile. Pin values in `test_model_profile` / `test_arch_ops`.

## Conventions

* C++17, `namespace si`, 4-space indent, Allman braces. Types/functions `snake_case`, constants `kFoo`, device pointers `d_foo`, host copies `h_foo`.
* Comments explain *why* (often a measurement) — keep them when refactoring.
* Reuse or extend existing engine machinery before building a parallel path; a new subsystem needs a measured improvement recorded in `docs/PERFORMANCE.md`. The q4 CPU-miss path (`PF_Q4_CPU_MISS`, 1.49x slower) is the cautionary example.
* Keep CMake source lists updated; no globbing. Do not edit `third_party/`; one documented exception is a 2-line `is undefined` patch in `third_party/minja/minja.hpp`.
* `Diagnostics.UnusedIncludes: Strict` must stay clean; check with `clang-tidy -p build -checks='-*,misc-include-cleaner' <file>`.
* **Never write a real IP address, host name, SSH account or private home path into a doc, comment, source file or commit message.** Use `bench-host`, `proxy.internal:8118`, `/path/to/<file>.gguf`. RFC1918 *ranges* used by the SSRF classifier are constants and must stay.
* **A numeric change is accepted on semantic quality, not bit-identity.** An optimization that changes floating-point accumulation order (a reduction split, a weight-fetch shape, a batched-vs-single GEMM, a tile) is judged by whether the generated text stays fluent and on-topic and keeps the answer's meaning; it need not reproduce the baseline token-for-token. A *near-tie* (top-1 minus top-2 logit below ~2 at some step) may flip and branch the continuation; that alone is not a regression. What IS a regression: a confident step (margin ≥ ~2, i.e. the baseline reproduces) that flips, a drop in meaning/coherence, or a quality drop a dequantizer/CPU oracle shows. State the KL or `max|dlogit|` where measured, run `test_decode_vs_prefill` (it classifies near-tie vs hard fail), and read the stream - do not gate a correctness claim on token-hash equality.
* **The speculative paths are judged by the margin oracle, not by stream equality.** The engine records the target's own top1-top2 gap at every emitted token (`engine::spec_margins`, `src/engine/spec/spec_quality.h`); `tests/engine/spec_oracle.h` decides that every difference from the plain greedy stream must fall on a step whose gap is below 2 (a near tie), that the branch stays as decisive as the baseline, that the output is not degenerate, and that the answer keeps its content. A confident flip is a defect; a near-tie flip is not. `test_spec` (MTP, DFlash2) and `test_inkling2_spec` (DSpark) are the gates. This is what makes "enable the speculative path" an evidence-based decision: the acceptance rate is not the criterion, and neither is byte-identity.
* Do not commit unless explicitly asked.

## Environment variables

Unset/`0` = default unless noted. These select different kernel variants, so a performance number must state the env used. The full list, including the many one-off diagnostics, is in the original subsystem docs; the load-bearing ones:

**Model / memory**
`PF_INK_GPU` (0 = host oracle), `PF_INK_DBG`, `PF_INK_TIME`, `PF_CTX`, `PF_KV_CAP_MB`, `PF_KV_GROW` (default 64 blocks), `PF_MAX_SLOTS` (default 16; sizes recurrent state), `PF_KV_TYPE` (`i4|i8|bf16|f16|f32`, `K:V` mixing; `--kv-type` overrides), `PF_KV_ROT` (i4 K Hadamard rotation; on by default for GPU i4 via `attn.kv_rot`, opt-in on CPU; `pc_disk` v2 records skip v1), `PF_SI4`, `PF_META`.

**Compute / attention**
`PF_F32`, `PF_VISION_F32`, `PF_DEVICE` (`cpu|gpu`),
`PF_Q4_HCDN_DIST` (default `decode.hcdn_dist`: 1 A770, 0 other cards; distributed exact HC-down finalize with the `[N][NG]` scale transpose; `=0` restores the one-warp finalize), `PF_Q4_HC_COOP` / `PF_Q4_HC_COOP_COMBINE` / `PF_Q4_HC_COOP_WGS` (default `decode.hc_coop`/`decode.hc_coop_combine`/`shape.hc_coop_wgs`: 1/1/32 A770, 0/0/0 others & unknown; the 32x1024 cooperative HC sublayer kernel; `COMBINE=0` only fuses down+up+mix+inject; WGS !=32 falls back), `PF_EMBED_PERSIST` (default `decode.embed_persist`=1; persistent-grid embed_launch, `=0` old max grid), `PF_EMBED_WGS` (default `shape.embed_wgs`, persistent embed grid work-groups x 256 threads), `PF_CPU_ISA` (`scalar|avx2|avx512|avxvnni`), `PF_CPU_THREADS`, `PF_DP4A` / `PF_DP4A_DEC` (default on), `PF_W4` / `PF_K5` / `PF_CB4` (native stores, default on; `PF_W4_K5` and `PF_W4_ALL` are lossy and off), `PF_W4_GROUP` (32/64/128; 64/128 flip near-ties), `PF_HEAD_U4` (default off when the profile-declared two-GPU int8 head split is available, on otherwise; explicit `0/1` wins), `PF_GEMM_DNNL`, `PF_ATTN_XMX` (default on above 2048 keys), `PF_ATTN_XMX_MIN` (2048), `PF_ATTN_SPLIT_KEYS` (512), `PF_DEC_SPLIT` (from device profile; 160 on a 512-EU A770 for 27B's 24 heads — past 8 warps/EU the time steps up), `PF_DEC_GROUP`, `PF_ATTN_STREAM=1` (data race), `PF_QUEUE_PROF` (off by default on 2026.2), `PF_GDN_COLS` / `_WG` / `_VEC` / `_FUSE` (default fused mode 2; float4 only when `n_real < 2`), `PF_NAT` (0 disables `nat_gemm`), `PF_GREEDY_DEV_ARGMAX` (default on; `=0` keeps the host argmax; the device path reuses `mtp_argmax_launch` with a separate `d_greedy_argmax_` scratch and is gated to pure greedy — guided/penalties/bias/logprobs fall back), `PF_Q4_GUQ_WG` (`512|1024`, default from device profile `moe.gu_siluq_wg`: A770 1024, Iris Xe/Arc 140V 512; fused decode gate/up+silu+quant work-group width, falls back to 512 when maxWG<1024; bit-exact), `PF_Q4_PP` (default **auto-on** for eligible two-GPU full-resident configs; `=0` disables, `=1` forces past the short-prompt heuristic; design 18 §4.2.1) / `PF_Q4_PP_CHUNK` (default 1024, multiple of 32; with the prefix cache on must equal `R`/policy chunk), `PF_Q4_HCDN_ROWS` (default 1; verify multi-row HC-down kernel), `PF_Q4_PLE_VERIFY` (default 1; verify uses the device PLE epilogue; 0 restores host), `PF_Q4_MTP_ATTN_NSP` (0 = depth-scheduled verify attention splits with floor 4, one per 32 keys; >0 pins), `PF_NAT_BIG_ALL` (default on; `=0` restores the old path; extends `nat_gemm_big` to k5/cb4 at `M > 13`, removing the oneDNN `jit:gemm:any` fallback behind the 27B 8→16 cliff; k5 rel ~4.3e-4, cb4 ~7e-8 against fp32 at M=16, within the 2e-3 kernel tolerance).
`PF_Q4_GDN_MEGA` (bit-exact 35B-geometry GDN decode mega-kernel, 3 launches -> 1 via a resident device-wide barrier; default off, profile `decode.gdn_mega`; `PF_Q4_GDN_MEGA_MODE=2` keeps stage A separate, `PF_Q4_GDN_MEGA_WGS=64|128|129` selects the grid; 64 tested safe; the A770 resident ceiling is ~128 WGs and more deadlocks the barrier, docs/PERFORMANCE.md §17).

**Prefix cache / server**
`PF_PREFIX_CACHE` (on), `PF_PC_STATES` (8), `PF_PC_VRAM_MB` (`PF_PC_MEM_MB` alias), `PF_PC_RAM_MB` (512), `PF_PC_DIR`, `PF_PC_DISK_MB` (1024), `PF_MM_URL_FETCH` (off), `PF_MM_URL_ALLOW_PRIVATE` (off), `PF_AV_FFMPEG` (`ffmpeg`), `PF_YARN` / `PF_YARN_FACTOR` / `_ORIG_CTX` / `_BETA_FAST` / `_BETA_SLOW` / `_ATTN_FACTOR`.

**Speculative quality**: `PF_SPEC_MARGIN=1` records the target's own top1-top2 gap at every emitted token (`engine::spec_margins`) so the near-tie oracle can judge a speculative run.  It is a diagnostic: the plain path already holds the row on the host, but a speculative path has to download the verify's rows, so the recording costs a host copy per cycle.

**ONNX path**
`PF_ONNX_CONV_DNNL` (1 = second sighting of a key and `N >= 8`; 0 = SYCL always), `PF_ONNX_DNNL=0`, `PF_ONNX_MATMUL1X1=0`, `PF_ONNX_MM_DNNL_MIN`, `PF_ONNX_DNNL_BF16=1` (A/B, not default). Stream ordering: `conv_dnnl.cpp` waits the queue before `execute` and the stream after it; `exec.cpp` waits the queue per operator when oneDNN is enabled plus once before readback. `SI_ONNX_NO_OPBARRIER=1` removes that wait, `SI_ONNX_OPBARRIER_ALL=1` forces it with oneDNN off, `SI_ONNX_END_WAIT=1` adds an end-of-call wait — all A/Bs. Skipping them produced all-NaN logits in the recogniser.

**NPU device** (no `PF_*` knob): `device: "npu"` in a model's config, `--model id=path:npu`, or `syi_onnx_create(..., "npu", ...)` selects the independent Level Zero graph path; `"map:<file>"` routes each ONNX basename to a device. Static shapes: `PF_NPU_STATIC_DIMS`, `PF_NPU_INPUT_SHAPES`, `PF_NPU_IR_FILE`; `PF_NPU_BUILD_FLAGS`, `PF_NPU_DBG`, `PF_NPU_IRDBG`, `PF_NPU_SHAPE_MAP`, `PF_NPU_NO_BN_FOLD`, `PF_NPU_NO_BN_BIAS`, `PF_NPU_PAD_ZERO`, `PF_NPU_STRIDED`, `PF_NPU_SLICE_SAFE` are development switches. No OpenVINO is linked.

**MoE experts**
`PF_MOE_RESIDENT`, `PF_MOE_VRAM_MB`, `PF_MOE_RAM_MB`, `PF_MOE_DP4A` / `_DEC` (default from profile, on), `PF_MOE_CFG` / `_DOWN` / `_DEC` (tile case; `_DEC` 0 = auto: M=1 single decode, M=2 batched), `PF_MOE_CFG_DEC_MULTI` (multi-pair decode tile: 62 = two-row HLOAD, default on A770/inherited; 59 forces legacy M=2), `PF_Q4_GUQ5_HLOAD` (Q5_K gate/up FUSE=2 superblock hoist, default on), `PF_MOE_FLAT` / `_DEC`, `PF_MOE_PERSIST` (exact but 3% slower — off), `PF_MOE_NPB` (6-7% then occupancy loss), `PF_MOE_SB128` (grouped dp4a reads a whole 128 B Q4_K superblock per 8-lane slice on a decode; off by default, `test_moe_grp_sb128` is the oracle — a memory/startup win, not a speed one), `PF_MOE_HIST`, `PF_MOE_REFDUMP_ALL` (layer-0-only dumps are a verifier that agrees with the bug). `PF_MOE_BANK_AUTO` / `_RESERVE_MB` / `_DOWN_I8` / `_U4BANK` (Arc 140V governor).
`PF_MOE_Q5_DP4A` / `_BM` / `_BN` (A770 profile defaults 1/64/128: raw Q5_K prefill gate/up and down DP4A tiled kernel, `test_moe_tiled` oracle), `PF_MOE_Q6_DP4A` / `_BM` / `_BN` (A770 1/same BM/BN: Q6_K down DP4A; block rows are 2-byte aligned), `PF_MOE_U4_FUSE` (A770 1; bit-identical fused u4/cb4 gate+up prefill).

**Diagnostics**
`PF_Q4_ROUTER_FUSE` (default `decode.router_fuse`: A770 on, Iris Xe/Arc 140V off; qwen4exp decode router+shared two-launch fusion, 596->554 launches/token, bit-exact), `PF_Q4_PLE_FUSE` (default `decode.ple_fuse`, A770 on; n_tok==1 PLE gate+norm+conv one-launch fusion, bit-exact), `PF_Q4_PLE_GEMV_WGS` (default `decode.ple_gemv_wgs`, A770 512, others 0; persistent BF16 PLE projection grid, 0=old grid), `PF_Q4_MTP_K` (qwen4exp phase-2 MTP draft count; default from `model_profile::policy.mtp_k` = 4, CLI `--mtp N` overrides), `PF_Q4_VFY_SHARED_GU_NC` / `PF_Q4_VFY_SHARED_DN_NC` (MTP-verify shared gate/up and down columns per WG; profile `shape.vfy_shared_*_nc`, A770 4/32, 0 disables; raw atoi so 0 really disables), `PF_Q4_VFY_HC_UP` (default `decode.vfy_hc_up`, A770 1; MTP-verify fused HC up+mix+inject and prequantized combine+norm+quant), `PF_Q4_VERIFY_SG` (default `decode.verify_sg`: A770 16, Iris Xe/Arc 140V/unknown 8; MTP-verify grouped-int8 GEMV subgroup width SG=8|16, bit-identical to SG=8), `PF_Q4_MTP_GPU_DEV` (device the draft block runs on, default 1), `PF_Q4_MTP_HEAD_BATCH` / `PF_Q4_MTP_HEAD_SPLIT` / `PF_Q4_MTP_ARGMAX_BATCH` (all default on: batched rows_multi verify LM head, split across the two GPUs' head halves when the decode head split is ready, and one M-row argmax + D2H per verify; `=0` restores the old per-row/per-call path for A/B), `PF_Q4_NOQSA` (force dense attention everywhere; qwen4exp MTP uses dense below the QSA dense-equivalence budget `idx_top_k = 2048` keys and QSA above it, with the indexer ring rolled back on a partial accept; `PF_Q4_MTP_QSA=1` forces QSA, `PF_Q4_MTP_QSA=0` forces dense), `PF_Q4_MTP_COMMIT_BATCH` (default 16; batched draft prompt staging over M-row verify kernels, `0/1` restores per-token commit), `PF_Q4_MTP_BIG_BATCH` (default 1; enables the 16-position batch where the geometry supports it; `=0` caps at 8), `PF_Q4_MTP_EH_SHARED` (default 1; shared-embedding compact activation + exact verify-GEMV-order `q4_mtp_eh_batch_launch`; `=0` old duplicated-cat verify path), `PF_Q4_MTP_STAGE_PROF` (0/1/2 staging phase profiler), `PF_Q4_MTP_PIN_CAP` (default 0; rejected pinned residual D2H experiment), `PF_Q4_MTP_SELFTEST_N` (default 32; long selftest margin-reference tokens), and the MTP diagnostics `PF_Q4_MTP_TIME`, `PF_Q4_MTP_PROGRESS`, `PF_Q4_MTP_DBG`, `PF_Q4_MTP_DBG2`, `PF_Q4_MTP_GPU_DBG`, `PF_Q4_MTP_TRACE`.

`PF_Q4_ROUTER_FUSE` (default `decode.router_fuse`: A770 on, Iris Xe/Arc 140V off; qwen4exp decode router+shared two-launch fusion, 596->554 launches/token, bit-exact), `PF_Q4_PLE_FUSE` (default `decode.ple_fuse`, A770 on; n_tok==1 PLE gate+norm+conv one-launch fusion, bit-exact), `PF_Q4_PLE_GEMV_WGS` (default `decode.ple_gemv_wgs`, A770 512, others 0; persistent BF16 PLE projection grid, 0=old grid), `PF_Q4_MTP_K` (qwen4exp phase-2 MTP draft count; default from `model_profile::policy.mtp_k` = 4, CLI `--mtp N` overrides), `PF_Q4_VFY_SHARED_GU_NC` / `PF_Q4_VFY_SHARED_DN_NC` (MTP-verify shared gate/up and down columns per WG; profile `shape.vfy_shared_*_nc`, A770 8/32, 0 disables; raw atoi so 0 really disables), `PF_Q4_VFY_HC_UP` (default `decode.vfy_hc_up`, A770 1; MTP-verify fused HC up+mix+inject and prequantized combine+norm+quant), `PF_Q4_MTP_GPU_DEV` (device the draft block runs on, default 1), `PF_Q4_MTP_HEAD_BATCH` / `PF_Q4_MTP_HEAD_SPLIT` / `PF_Q4_MTP_ARGMAX_BATCH` (all default on: batched rows_multi verify LM head, split across the two GPUs' head halves when the decode head split is ready, and one M-row argmax + D2H per verify; `=0` restores the old per-row/per-call path for A/B), `PF_Q4_NOQSA` (force dense attention everywhere; qwen4exp MTP uses dense below the QSA dense-equivalence budget `idx_top_k = 2048` keys and QSA above it, with the indexer ring rolled back on a partial accept; `PF_Q4_MTP_QSA=1` forces QSA, `PF_Q4_MTP_QSA=0` forces dense), `PF_Q4_MTP_COMMIT_BATCH` (default 16; batched draft prompt staging over M-row verify kernels, `0/1` restores per-token commit), `PF_Q4_MTP_BIG_BATCH` (default 1; enables the 16-position batch where the geometry supports it; `=0` caps at 8), `PF_Q4_MTP_EH_SHARED` (default 1; shared-embedding compact activation + exact verify-GEMV-order `q4_mtp_eh_batch_launch`; `=0` old duplicated-cat verify path), `PF_Q4_MTP_STAGE_PROF` (0/1/2 staging phase profiler), `PF_Q4_MTP_PIN_CAP` (default 0; rejected pinned residual D2H experiment), `PF_Q4_MTP_SELFTEST_N` (default 32; long selftest margin-reference tokens), and the MTP diagnostics `PF_Q4_MTP_TIME`, `PF_Q4_MTP_PROGRESS`, `PF_Q4_MTP_DBG`, `PF_Q4_MTP_DBG2`, `PF_Q4_MTP_GPU_DBG`, `PF_Q4_MTP_TRACE`.
`PF_Q4_MTP_CACHE` (default 1; cache the sidecar draft GPU state across `generate_spec` calls), `PF_Q4_MTP_Q8MOE` (default 1; Q8_0 draft experts via quantized activation + native-block dp4a; `=0` old float path), `PF_Q4_MTP_EH_FUSE` (default 1; four `eh_proj` segments in one `gemv_group` launch), `PF_Q4_MTP_GPU_PROF` (per-draft-step phase timing with boundaries waited).
`PF_Q4_MTP_SELFTEST` (same-state plain reference: runs the verify, rolls back, then compares the emitted stream and per-step target margins), `PF_Q4_MTP_FORCE_REJECT` (force j=0, for the full-reject identity proof), `PF_Q4_MTP_STATECMP` (component-wise GDN/conv/PLE diff of the rollback vs a plain decode), `PF_Q4_MTP_CHUNKED_PREFILL` (rebuild the draft prefix from mode-2 chunks instead of the validated token-by-token decode), `PF_Q4_MTP_VTIME` (per-verify phase split: snapshot / mode-2 forward / head; `=2` adds waits for the `VHEAD hc/gemm/argmax` split), `PF_Q4_MTP_VBENCH=n,R` (run the mode-2 verify forward R times in isolation and exit, for the n=1..4 scaling curve).
`PF_Q4_VERIFY_RTQ` (default on; the verify's multi-token router logits GEMV also quantizes all token rows in the same launch — exact `moe_actq_launch` arithmetic — so `forward` skips the separate `quant_x()`; `=0` restores it; the multi-token logits grid is expert-major `e*n_tok+t`, bit-identical, ~15% faster isolated), `PF_GUIDED_DEBUG`, `PF_MODEL_INFO`, `PF_MEM_REPORT` (deterministic own accounting; the driver's `free_memory` is not an oracle), `PF_NOGRAPH`, `PF_PROF`, `PF_HOSTPROF` (host submission cost without device waits), `PF_TIME`, `PF_QUEUE_PROF`, `PF_DUMP_LAYERS` (a round trip *inside* the forward that can supply a missing sync), `PF_DUMP_PROMPT`, `PF_DUMP_GEN`, `PF_DUMP_KV`, `PF_DUMP_DEC_LOGITS` (tests only), `PF_PF_PROGRESS` (default on; the `[prefill] <done>/<n> tokens (<pct>%) <rate> tok/s` stderr line per chunk, throttled to ~32 checkpoints per prompt; prompts under 64 tokens stay silent, `=0` silences it for a clean benchmark stream), `PF_Q4_PLE_DONTNEED` (default on when `--engram-ram-mb 0`; `MADV_DONTNEED`s each gathered engram row's page so the PLE table stays on SSD and does not evict the weights on a shared-memory iGPU; `=0` keeps the page cache), `PF_Q4_FREE_FILLED` (default on; after the prefill fills a full-residency expert bank, `MADV_DONTNEED`s that layer's expert mmap pages so host+device are not doubled on a shared-memory iGPU; only with `PF_Q4_PIN_SRC=0` and `PF_Q4_KEEPCACHE=0`, and `PF_Q4_STREAM_SRC` (default on; during the expert-bank fill, `MADV_DONTNEED`s each GGUF-mmap source page right after it is staged into the pinned ring, so a full-residency fill on a shared-memory iGPU never holds the source and the device copy at once; `=0` disables). The many `PF_MTP_*`, `PF_DFLASH_*`, `PF_Q4_*`, `PF_QSA_*` switches are A/Bs and dumps named in the subsystem docs above; `PF_Q4_TAIL_SKIP` defaults to 0, `PF_QSA_DEVATTN`/`_IDX_DEV`/`_EARLY`/`_PF_DEV` are on, `PF_QSA_PF_SEL_DEV` (device sparse-prefill selector; measured 8k/16k/64k prefill 616/575/546 vt 1021/516/465/410 host, decode unchanged) is on, `PF_QSA_PF_SYNC` (serialised per-phase diagnostic, never for a throughput number) is off, `PF_QSA_SEL_DEV` (device decode selector: unset = host below `policy.qsa_sel_dev_depth` [qwen4exp 8192] and device at/above, `=1` forces device everywhere, `=0` host everywhere) auto-switches at 8k (quiet A/B: 8k host 45.2 vs device+graph 48.1 tok/s, steady 48.8 -> 51.5; 16k direct 40.7 vs graph 47.4 tok/s; host still ~0.8 ms faster at 4k), `PF_QSA_TOPK_PAR` (default 1) / `PF_QSA_TOPK_SINGLE_MAX` (pool-count crossover; profile `attn.qsa_topk_single_max_pools`, A770 32768; `=0` legacy always parallel) select the single-WG (1024-thread WG, early exit when a radix bucket holds the last key; bit-identical to the full 8 passes and to par) vs multi-WG exact radix top-k, `PF_QSA_TOPK_WG` overrides the single-WG width (default the card's max WG <=1024), `PF_QSA_DEC_NSP` overrides the QSA sparse decode split count (profile `attn.qsa_dec_nsp`, A770 96, 0 = legacy EU-derived `dec_splits`), `PF_QSA_UPD_PAR=0` restores the lane-0 serial pool-boundary update, `PF_QSA_SEL_TIME=1` inserts waits to time the device selector chain, and `PF_Q4_DEC_GRAPH_SPARSE=0` disables the recorded sparse decode graph., and `PF_QSA_DIRECT` (default 1; f16/i8 sparse prefill reads selected paged KV rows directly and skips the compact gather, bit-identical; `=0` restores gather+classic; i4 always gathers) Older kernel-variant A/Bs still read: `PF_MOE_GRP_BN` (grouped-u4 gate/up output tile; `moe.grp_bn` = 64 on A770 beats 128), `PF_MOE_TILED_BM` (pin the tiled GEMM's BM to 8/32/64; 0 = auto `tiled_bm`), `PF_MOE_TILED_GU` (default on: Q5_K gate/up through the tiled BM-row GEMM; `=0` raw grouped), and the decode GEMV A/Bs `PF_Q4_DEC_NATIVE`/`PF_Q4_VT_GEMV` (measured neutral here).

## Measured results and dead ends

A throughput number belongs in `docs/PERFORMANCE.md`, not only here. When a change moves a number: update that table with model/layer split/KV type/harness/command/date; update this file only if the *shape* changed; fix every quote of the old number in the same change.

**Round-11 occupancy scope result (2x A770, AOT, qwen4exp 35B, depth512/1024, graph+direct, hashes unchanged):** the fused u4/cb4 decode gate/up kernel was half-occupied on the A770's 4096-warp model — 128 work-groups x 512 threads = 2048 warps (16 warps/WG, 2 channels/warp, 4 row passes/warp) for the 35B's K=2048, n_ff=512 tile. A 1024-thread form (32 warps, one channel/warp, gate then up, same 64-row tile/SLM metadata/quant epilogue, same per-row loop and reduction) doubles it to 4096 warps and halves the serial row chain: bit-exact (`test_kernel_units_moe2` both widths), graph depth512 18.0/18.3 -> 17.6/18.0, depth1024 18.0/18.7 -> 17.7/18.1, direct depth512 18.3/18.4 -> 18.0/18.2, depth1024 18.6/18.8 -> 18.2/18.5 ms/tok (`docs/PERFORMANCE.md` §17). It lives in `device_profile::moe.gu_siluq_wg` (A770 1024, Iris Xe/Arc 140V 512; `PF_Q4_GUQ_WG`). The rest of the scope is already at its structural occupancy/bandwidth limit: down-tail Q5_K/Q6_K is 512 WGs x 256 = 4096 warps; shared-down dn16 is lane-split exact (2048 warps, 2.6% lane-split gain, launch/floor bound); LM head split halves are ~254 MB in 0.75-0.8 ms (~339 GB/s of 376 measured peak); router logits is 256 x 1-warp (6%) and its bit-exact chain cannot be split, so packed BF16 rows (1 MB/layer, 40/40 layers valid for e>0, verified bit-identical) ran **+0.4 ms slower** from the bf16->f32 shift and 2-byte lane loads — rejected. Also neutral/rejected: fused gate/up ILP2 preloading both groups (+0.7 ms, registers), PLE gate/norm WG512/1024 (neutral), PLE x-SLM (neutral), LM-head persistent GEMV cap (neutral), shared-down FFN-tail fusion `PF_Q4_FUSE_SHDN=1` (mean neutral), and PLE transposed-superblock layout (setup 40 MB single copy `DEVICE_LOST`, dropped). `embed_launch` now takes an optional exact `max_rows` (qwen4exp passes `n_tok`: decode 8 WGs instead of 8192; prefill exact; `0` keeps the fixed graph-safe grid); neutral in time, bit-identical streams, ships as work removal.

**Round-12 router/shared + PLE launch audit (2x A770, AOT, qwen4exp 35B, depth512/1024 direct+graph, hashes unchanged `d9dad41601e82183` / `0d2b24dad5e83d3f`):** UR tracing on merged round-11 measured 596 launches/token (scope: 3/layer router+shared = 120; PLE 4). Shipped `decode.router_fuse` (A770 1, others 0, `PF_Q4_ROUTER_FUSE`): launch 1 = router logits + quant + shared gate dot + shared gate/up (105 WGs x 256 = 840 warps); launch 2 = exact selection WG0 + shared down (129 WGs x 256 = 1032 warps, shared down hidden under selection); no grid barrier/cooperative launch, bit-identical to the old three launches (`test_moe_kernels` `router_fused` bad=0), 596->554 launches/token, final A/B d512 direct 17.8/17.9->17.4/17.5, graph 17.4/17.8->17.2/17.5, d1024 direct 18.0/18.1->17.6/17.8, graph 17.6/18.2->17.3/17.8 ms/tok (router-only d1024 direct 17.6/17.9, so the router fusion carries most of the 0.3-0.4 ms). Shipped `decode.ple_gemv_wgs=512` (persistent bit-exact BF16 PLE projection, probe 0.240->0.201 ms, env 0/1 bit-identical in `test_q4_ple`) and `decode.ple_fuse` (A770 1; n_tok==1 PLE gate+norm+conv one launch, bit-identical `q4_ple_apply_fused` bad=0, probe 36.2->40.1 us device but two fewer launches, end-to-end neutral; kept). Rejected: single cooperative grid-barrier launch (co-residency/wider-WG barrier risk; two launches already remove 40 launches), split-K router logits (reassociation), head small-kernel fusion (<0.04 ms, bandwidth-bound split head). Scope audit table and details in `docs/PERFORMANCE.md` §18; kernel coverage 245/245 with only pre-existing stale `qsa_pool_store_launch`; `test_q4_graph` 35B depth128 max|diff|=0 (8/8), `test_decode_vs_prefill` 8/8, `test_forward` 35B, `test_sched` 20/20 rows moved (2/4 prefill oracle pre-existing), `test_dev_profile`/`test_model_profile`/`test_arch_ops` OK.

**MTP verify router (round 4, 2026-12-21):** the verify's `quant_x()` launch is folded into `moe_router_logits` (`PF_Q4_VERIFY_RTQ`, exact arithmetic) and the multi-token logits grid is expert-major (`e*n_tok+t`, bit-identical; isolated probe 21.5/25.6 -> 18.1/21.4 us at M=5). 2x A770 AOT VBENCH n=5: 29.42/29.43 -> 29.14/29.16 ms (-0.28 ms, -0.9%); k=4 512 tokens 12.36 -> 12.27 ms/token; selftest/statecmp identical (near-tie idx 22 margin 0.131). Rejected: grouped M=2 verify gate/up (two dot chains spill >128 GRF: 57-62 ms; 16-lane-half split neutral/slower), one-warp/expert multi-token logits (31.8 ms, 256 warps under-fill). See `docs/PERFORMANCE.md` round 4.

**Long-context prefill routed experts (2026-12-21, 2x A770 AOT acm-g10, oneDNN 2026.1, 35B):** routed-expert kernels were ~32% of the 1024-token prefill chunk.  Three profile-default A770 wins: (1) raw **Q5_K gate/up and down** in a new DP4A tiled kernel (`moe_q5_dp4a.cpp`, `moe.q5_dp4a=1`, `moe.q5_dp4a_bm=64`, `moe.q5_dp4a_bn=128`; env `PF_MOE_Q5_DP4A`/`_BM`/`_BN`) replaces the fp32-SLM tiled GEMM for type 13: block metadata cached per 256/value superblock, 5-bit values expanded to unsigned int8, `dp4a_s8u8`, then the u4-bank per-32-group affine `sa*(step*dot+off*xs)`; gate+up 77.8->55.1 ms and down type13 99.2->80.1 ms per chunk. (2) raw **Q6_K down** (`moe_q6_dp4a.cpp`, `moe.q6_dp4a=1`, same BM/BN fields; env `PF_MOE_Q6_DP4A`/`_BM`/`_BN`): per-16-value signed scale, bytes are `v-32` with `dp4a_s8s8`, scaled once per 16-value sub-block; down type14 34.1->25.2 ms.  **Q6_K's 210-byte block leaves row starts only 2-byte aligned - never use `vload<uint4>` (assume-aligned) on it; `q6_load16` assembles from 2-byte loads (otherwise all rows silently read wrong bytes).** (3) **fused u4/cb4 gate+up prefill** (`moe_grp_u4_fused_launch`, `moe.u4_fuse=1`, env `PF_MOE_U4_FUSE`; narrow BM32/BN64/TC2 only): one launch stages activation once and both weight planes, runs gate then up with the same per-group arithmetic, writes `silu(gate)*up` directly; **bit-identical** to the two-launch path, u4/cb4 gate+up 198.7->142.1 ms/chunk (3.83 T-MAC/s).  Combined expert kernel time 409.8->302.5 ms/chunk (-26%); wall prefill 4k 827.7->910.2 t/s (+10.0%), 16k 817.9->891.3 (+9.0%), 64k 740.8->799.7 (+8.0%), 128k measured once in `docs/PERFORMANCE.md`; decode unchanged 20.9/21.0/21.5/22.0 ms/tok and 32-token greedy hashes identical (`f51a32ada66089e0`, `c75a31cc051bd711`, `4675731e8260d98c`).  Q5/Q6 DP4A changes fp32 accumulation order (prefill logits 4k cos 0.9937/RMS 0.38 vs fp32-SLM; top-1 and emitted stream unchanged on these prompts) - near-tie contract; oracle tests `test_moe_tiled`/`test_kernel_units_moe2`, profile pins in `test_dev_profile` (`q5_dp4a_bm=64`, `q5_dp4a_bn=128` on A770, 32/256 elsewhere; unknowns 0).  Rejected: BM32, BN64, BN256 (BN128 wins all three expert arms); u4 fusion BN128 (register/SLM); raw grouped gate/down (already slower).  `test_decode_vs_prefill` 35B single cases pass with all kernels on; its full 8-case process crashes after two cases with the kernels off too (pre-existing test-config issue).

**35B A3B prefill on 2x A770 (2026-12-22, measured current code):** the 2026-12-21
round measured ~1417 tok/s; the next round (docs/PERFORMANCE.md §5.7) reaches
**~1805 tok/s** (0.557 s) with GDN 16-lane staged recurrence (37 ms core),
HC prequant/siluq/inject batching (77 ms), exact f16 attention V2 + combine
(43.5 ms core), exact QSA switches, and the **256-GRF OpenCL/L0 DPAS grouped-u4/cb4
expert gate/up** (`arc_a770.moe.dpas_ocl=1`, 10.1 T-MAC/s uniform-32 prototype).
The detailed 2026-12-21 list below remains valid for the previous commit.  Rejected
second-round items: GDN double-buffer/prefetch/TB4, vectorized HC mix, custom DP4A
HC up/down, ESIMD DPAS M>8 tiling (128-GRF spill wall), attention HPG/2-key tiling,
bucket oneDNN experts default (opt-in `PF_MOE_BATCH_U4`).

**35B A3B prefill on 2x A770 (2026-12-21, measured current code):** with
`--ctx 4096 --max-slots 1 --engram-ram-mb 65536`, f16 KV, layer map
`0-19:gpu.0,20-39:gpu.1`, `PF_PREFIX_CACHE=0`, a fixed 992-token prompt warms to
**~0.71 s (1406-1417 tok/s)**, down from 1.057 s (950 tok/s) before the round.
The wins are measured, not theoretical: `arc_a770` profile `gdn_pf_shared=1`+
`gdn_cols=1` uses the shared-SLM float4 GDN recurrence with 8-token q/k staging
(core 216→92 ms; `gdn_row_kernel` was one warp/EU on 512 EUs), PLE buffers stay
device-side (`PF_Q4_PLE_DEVBUF=1`, PLE 44→4.8 ms), dense-equivalent QSA k_proj
runs as a device k-only projection (`PF_QSA_DEV_KPF=1`, QSA flush 40→6.7 ms),
and prefill HC/LM head computes one row with raw Q8_0/int8 grouped GEMV (head
73→6 ms).  A770 `attn_g8_pf=0`: the tiled f16 GQA8 kernel is 10% slower here
(classic's 31k warps win; keep it for Iris Xe).  Rejected A/Bs: GDN `TB=4`
(96 vs 91 ms), HPG-grouped attention (807/531 vs 1337 tok/s), attention 2-key
unroll (core 78 vs 69 ms), fused-u4 sequential one-tile (`PF_MOE_U4_FUSE_SEQ=1`,
0.746 vs 0.712 s), BN32/BF32/BM32 expert tiles, vectorized HC mix and
`PF_Q4_INJECT4=1` (both slower on A770), per-expert oneDNN u4 (fixed ~50 µs/call)
and DPAS expert (stalled >400 s).  Full table and conditions:
`docs/PERFORMANCE.md` §5.6.  Single-stream still uses one card at a time (the
layer map is serial); the remaining ~300 ms is routed experts, ~96 ms HC,
~92 ms GDN core, ~69 ms attention core.

**35B A3B on Arc 140V** (single device, `PF_W4_ALL=1`): prefill 641 tok/s at 3.4k, decode ~30 tok/s; decode is 70% weight stream at 87-92 GB/s of 107.4. The dense u4 store is quality-neutral there. The expert banks are a prefill/decode trade; the memory governor sheds the down bank first.

**Routed experts**: the grouped dp4a GEMM over native GGUF blocks is default for prefill and decode. The experts are 18.22 GiB; decode reads `8/256` per token per layer at 16-26 GB/s against a 376 GB/s card because the K-quant layout gives 32 B per load instruction instead of 128. The decode's tile is a *shape*: M=1 for one token, M=2 for batched — the prefill's M=8 is seven eighths empty on decode. `dec_step` must mean `mode == 0`, not `n_tok <= 1`. **`PF_MOE_SB128` reads a whole 128-byte Q4_K superblock per 8-lane slice on a decode** (16 B/lane, `qs+32*(lane>>1)+16*(lane&1)`; the even/odd groups of the default shape re-read the same 32 B block). It is decode+Q4_K only (the M=8 prefill tile and the down projection regress), **on for A770** (`moe.sb128 = 1`), off elsewhere, and worth ~3% on the all-raw 35B and ~0 on the default banked config — its real value is letting the raw gate/up plane replace the u4 bank (6400 vs 5760 MiB/card, ~13 s less packing), which costs a measured ~2.4% all-raw decode (21.96 banked vs 22.48 raw+SB128 on A770). Dead ends: dp4a rewriting the fp32 path (13x slower), SLM row staging, pair-tiling >8, transposing the weights (2.6x worse and 18 GiB more), persistent work-stealing (exact, 3% slower), DPAS (loses at the MoE's register ceiling), router top-k multi-partial (`PF_MOE_TOPK_SPLIT`, S=2/4/8: S=1 fastest in both shapes and both runs on A770; S=8 1.76-3.04x slower from extra launch overhead — keep off).

**Batched decode**: run exactly `n_rows` rows — the old bucket set `{1,2,4,8,16}` rounded up, so 20 rows silently computed 16 and the sampler read stale logits. The native GEMM's M<=13 cliff is gone by default: `nat_gemm_big` now covers M=14..32 for u4/k5/cb4/int8 (`PF_NAT_BIG_ALL=1`; `=0` restores u4/int8-only), and the re-measured N=1/8/16 curve is in `docs/PERFORMANCE.md` §6.2. The ~0.45 ms/row host argmax remains a harness cost, but pure-greedy server decode now uses the device argmax (`PF_GREEDY_DEV_ARGMAX=1`).

**oneDNN expansion cache** (`PF_DNNL_EXPAND_CACHE`): caching the k5/cb4 -> int8 expansion is locally bit-exact, but on the 27B/2x A770 the run dies at weight registration with `DEVICE_LOST` — the extra +8.1/+10.1 GiB per card exceeds the 15.5 GiB available. Keep off.

**Vision M-bucket** (`PF_VIT_M_BUCKET`): padding each vision int8 linear's M to {64,128,256,512,1024} is bit-exact (MinerU page md5 unchanged, 9/9 unit cases `max|diff|=0`), but on 2x A770 the 21 content crops' vision time goes 1.13 -> 6.20 s and the page wall 12.10 -> 17.27 s (+42%), because the padded small-M rows and their `q.memset` tails dominate. Keep off; the remaining crop-batching idea needs a vision-API change and must preserve output positions.

**Attention**: prefill uses oneDNN int8 matmuls (8.3/14.4 T-MAC/s), the fastest thing there. The gather's block-max reduction must be spread over `kGatherRed = 64` work-groups (single group: 18.1 of 37.8 ms). Decode attention is **occupancy** bound, not bandwidth: `n_head * n_splits` warps, 8/EU, with a cliff at 8.25 warps/EU (27B: 1.70 ms at 160 splits, 2.68 at 176). Do not share K/V loads across query heads (5x slower), unroll the key loop, or widen a lane to 16 dims (128 registers and spill). `PF_DEC_GROUP` is unavailable on models with 8:1 GQA. Whether the 8x GQA re-read hits L2 is **not measured** — the next step there is a counter, not a kernel.

**Long context**: decode is `~22 ms + 0.145 us * depth` for the 35B (current A770 default; the older 37.8 ms floor is in docs/PERFORMANCE.md §11), with no knee; at 256k, 43% is attention. The 35B's current prefill peaks at ~16k (2 136 tok/s) and falls after (1 533 at 131k). At 131k the routed experts are 62% of prefill and the oneDNN attention is worth 10x. Capacity arithmetic, `--max-slots` headroom, 1M/4-card conclusion and the PCIe measurements are in the tables.

**Inkling-2-Mini** (2× A770, JIT Release, `--layer-map 0-11:gpu.0,12-23:gpu.1`,
greedy): **174 ms/token** decode, **408 tok/s** prefill at 4.5k (338 at 1.1k),
**2.6x** aggregate on 4 concurrent rows (15.2 vs 5.7 tok/s).  Prefill is
1024-token chunks.  Default path (oneDNN int8 dense + native-u4 experts + fused
controller + XMX attention above 256 keys + device-resident residual stream +
scheduler-driven batched decode).  The
XMX attention scratch is `M = 3*T*n_kv` x keys and was allocated for
`window + chunk - 1` keys while the launch admitted up to `max_seq` (8192), a
silent out-of-bounds write past ~1536 keys on a full-attention visit; the launch
is now hard-capped at the allocation and the default covers `max_seq`
(`PF_INK_XMX_KEYS` lowers it: ~780 B/key/card, ~630 MB at 8192, worth ~11% of a
4.8k prefill).  The chunk (`kInkT` 1024) gains ~5% over 512 on 4.8k tokens;
2048 collapses.  The residual stream/depth
blocks being host USM was the single largest prefill cost: every
elementwise/mix/norm paid a host read (17x a local device read, and removing
`mix` alone was 19% of a chunk).  They are now per-card device buffers, rebound
on the ~8 layer-map switches per chunk; a queue `memcpy` between two host USM
pointers fails with `OUT_OF_DEVICE_MEMORY`, so the switch stages through pinned
host memory.  The XMX attention pair is worth ~15-25% on a long prompt and
matches the scalar kernel to `max|d|` 1.3e-3; scalar attention is used below
256 keys.  The controller (`ink_ctrl_fused_launch`) was the largest single
phase (4.53 s of a 4.8k prefill): R = 64 ranks each had one thread and a
2E-long dependent FMA chain; splitting each rank four ways and unrolling the
gain/forget dot took it to 1.11 s.  A microbench of `moe_grp_u4_launch` at the
real geometry puts the expert GEMM at ~10 T-MAC/s already (BM=64 is slower), so
the expert path is not the bandwidth wall the K-quant note implies at this
size.  The observed phase split at 4.8k is experts 33%, attention 15%, mix 9%, dense
8%; the output head ran mix+norm over the whole chunk to get one row's logits
and is now a single-row `ink_mix_row_launch` (471 ms -> ~80 ms).  1000+ tok/s
needs the expert GEMM's issue rate (a microbench at the real geometry is
5.30 ms, staging-only 1.64 ms / compute-only 3.39 ms: DP4A-bound, not
weight-bandwidth-bound) and the mix's per-state reads, not a wider weight load.
**The expert GEMM does not go to XMX, measured:** oneDNN's u4 matmul is emulated
(4.8-5.7 T-MAC/s batched, below DP4A's 12.8); int8 XMX is 13.4 T-MAC/s at the
real M=64 (chunk*topk/n_expert), only matching DP4A, and the full int8 bank is
+5.7 GiB/card that does not fit. M=128 (21.7 T-MAC/s) needs a 2048-token chunk
and M=512 (34.3) an 8192 one, both beyond the attention scratch. Do not re-try
one-GEMM-per-expert either: 128 dispatches cost 3.8-10 ms, the layer's whole
compute.
The 35B is the same: its gate/up is the grouped DP4A kernel, only `moe_down_i8`
uses oneDNN int8 (down is 1/3 the FLOPs so its int8 bank fits).  Chunks other
than 1024 regress badly (1280 measured 74.9 s against 11.5 s at 4.8k), and the
per-layer cross-card copy is only 0.27 s of 11.5 s - a single-GPU run is the
same 11.51 s, so the switches serialise the cards rather than costing copies.


**Inkling-2 now batches decode through the scheduler**, like the 35B: per-slot
KV/conv (`VisitBuf [slot][cap]`), per-row batch attention/KV kernels, and
`inkling2_decode_batch`/`prefill_text`/`slot_zero` are wired with
`owns_request_path = false`, `max_decode_rows = 4`.  Single requests are
byte-identical to the CLI golden (`prefill_text` + `decode_batch(n=1)` ==
`generate`); concurrent rows are near-greedy, not byte-identical (batch vs
single GEMM summation order, and a later-admitted sequence runs at a different
position) - the same contract as qwen4exp.  Four concurrent 100-token requests
are **2.6x** aggregate throughput (15.2 vs 5.8 tok/s single); sub-linear because
each row selects its own top-8 of 128 experts so the expert read grows with the
number of distinct experts.  The scheduler needed a **block-id-only KV pool**
(`kv_bookkeeping_only`): a `owns_kv_pool` model with a `decode_batch` gets an id
space sized `max_slots * blocks_per_seq` while the real paged pool is committed
at one block; without it `alloc_block()` yields only block 0 and only one
sequence is admitted.  Visit KV is sized by `state_slots()` = `min(max_slots,
kMaxB)`, not `max_decode_rows`; `inkling2_setup` caps it to 4 via
`engine::cap_state_slots(4)` so a default `serve` does not reserve 16 slots'
visit KV (that over-commit died with `DEVICE_LOST` at ctx 8192).  A single sequence is still serialised
across the two cards (the 48-visit order alternates gpu0/gpu1 within each pass),
so per-sequence latency is unchanged; the win is throughput on concurrent rows.
**The two cards do not overlap on a single sequence, structurally.** The 48
visits alternate gpu0/gpu1 *within every core pass* (phys 6-11 then 12-17, three
times), and a pass's gpu1 half reads the residual its gpu0 half just wrote, so
the forward is serialised by that chain. One GPU is the same 11.51 s as two at
both 512 and 1024 chunks; removing the drain saved 0.19 s. The residual stream
is double-buffered by chunk parity now (`cur_d[2][dev]`, `info_p[2]`), but the
visit order still forbids overlap - a real 2x needs batching (concurrent
requests) or a forward that runs all gpu0 visits of a chunk before any gpu1
visit, which breaks the pass dependency.
The DSpark drafter is wired end to end (opt-in via `--spec-type dflash2
--spec-draft-model`), **1.22x** decode at n_max 3, near-greedy (coherent, not
byte-identical; see design 27).  Conditions and the phase table
are in `docs/PERFORMANCE.md`.
`tests/engine/test_inkling2_batch` is the acceptance oracle: two slots, same
prompt, 12 teacher-forced steps, each row compared to its single-row baseline.
It gates on finite + KL mean < 5e-3 + `max|dlogit|` < 2 + top-1 and greedy
agreement within one near-tie step per row (not byte-equality: the parallel
float reduction differs between a batched and a single-row GEMM, and a re-run of
the same forward is bit-identical only across processes, not across two calls in
one).  A single request via the scheduler is byte-identical to the CLI golden.
The visit KV is `state_slots() * cap * kv_dim * 2` per visit; `inkling2_setup`
caps the slot axis to 4 (`engine::cap_state_slots(4)`) so a default `serve`
does not reserve 16 slots' worth and OOM at ctx 8192.

### How to measure here

**Measure with an AOT build** (`build-aot`, `-DSYCL_INFER_AOT=ON
-DSYCL_INFER_AOT_DEVICE=acm-g10` for the A770 box), not the JIT `build`: a
JIT binary re-lowers the device image per process and every oneDNN primitive is
compiled at first use, so a short run spends tens of seconds in startup and the
first chunk's time is not representative (a 4-token Inkling-2 run measured 492 s
on a stale JIT image against 1.48 s AOT; small-N differentials drift 5-10% run
to run).  Rebuild the AOT binary after a kernel change (`ocloc` lowers at final
link), and touch the sources first if they were rsynced.

Everything below, and the README's throughput table, was measured on `bench-host`
(two Arc A770 16 GB, `--layer-map 0-31:gpu.0,32-63:gpu.1`, i8 KV, AOT Release,
ctx 131072, `PF_PREFIX_CACHE=0`). Five things about that setup silently produce a
wrong number rather than an error:

* **Verify the remote runs the code you think it is.** The box is a source
  snapshot without git, synced file by file, so it drifts: `md5sum -c` a manifest
  of `src`/`tests`/`CMakeLists.txt` before trusting a number, and `touch` the
  sources after syncing (`rsync` preserves mtimes, so make otherwise skips the
  recompile and you read a stale binary's output).
* **Do not pin OpenCL to "make the selector deterministic".** `gpu_selector_v`
  used to pick this box's OpenCL GPU, where the decode graph does not exist
  (exit 78). `src/device/device_select.h` now prefers Level Zero; an explicit
  `ONEAPI_DEVICE_SELECTOR` still wins. `OPENCL` as a workaround measures a path
  the engine cannot run.
* **`llama-benchy` needs `--tokenizer Qwen/Qwen3.8-27B` and only `https_proxy`.**
  The reported model id is not a Hub repo id — asking for it 401s and burns
  minutes with the GPU idle. Never set `http_proxy`: the endpoint is
  `http://127.0.0.1:<port>` and a proxy there measures an error page. Use
  `PYTHONUNBUFFERED=1` and `--emit-progress` too.
* **Its `pp512` column is wrong at depth > 0 and must not be quoted.** It divides
  the prompt length by the time to the first SSE chunk, which the server sends
  *before* prefill (73 830 tok/s at 16k). The only surviving number at depth > 0
  is `prompt_tokens / e2e_ttft`; at depth 0 the isolated prefill is `est_ppt`.
* **A wall-clock plain-decode baseline includes model load.** The 27B takes ~80 s
  to load, so timing `gen` end to end gives ~690 ms/token (a 10x error). Instead
  difference two runs: `wall(N+128) - wall(N)` cancels the load, page-out and
  prefill. Differencing beats subtracting a 1-token run because it keeps the
  load jitter out rather than dividing it by the token count.

Two more traps: **one process per cell, heavy jobs serial** — a prefix-cache hit
inside one process moves acceptance enough to change the ranking, and two GPUs
jobs stacked drop a card with `UR_RESULT_ERROR_DEVICE_LOST` that looks like a code
regression; `set -u`/`set -e` must come **after** `source setvars.sh`, and a
backgrounded server needs `setsid`. **Do not merge a diagnostic stream into the
generated text** (`2>&1` interleaves timing lines mid-token and breaks a byte
comparison), and remember a speedup is a ratio — both sides need the same shape
(graphed decode against graphed decode).

An oracle ladder from token hash (too weak) to per-layer fingerprint (worse than
useless — it supplies a missing sync) is how these bugs were chased. An
instrument that changes the schedule moves the bug. A/B subtraction is not
attribution on an in-order queue; check a breakdown against an independent total
(`devspan`). The box drifts ~13% between days — compare cells in one run and
quote best-of.

`dev/` harnesses are gitignored, so they rot silently. `dev/bench_mtp.cpp` once
stopped compiling after the MTP state moved to `spec/mtp_state.h`; the bare
`engine::mtp_k` that remains is the *config* field, so `e.mtp_k = k` silently
became a no-op that would have measured a plain decode as speculative. They are
one-file tools compiled by hand against a **current JIT** archive
(`-Lbuild-opencode-jit`; linking the AOT library dies in the runtime — see *AOT
builds*), re-lowering the device image at each link.

## Invariants and gotchas

* **Q6_K block rows are 210 bytes: row starts are only 2-byte aligned.** A `vload<uint4>` (assume-aligned) on `wrow + b` reads the wrong bytes silently; `moe_q6_dp4a.cpp` assembles ql/qh slices with `q6_load16` from 2-byte loads (`test_moe_tiled` Q6_K dp4a oracle catches this). Q5_K/Q6_K DP4A arithmetic is the per-group affine map, not fp32-SLM per-element FMA - a numeric change on the near-tie contract; pin the profile fields `moe.q5_dp4a`, `q5_dp4a_bm`, `q5_dp4a_bn`, `q6_dp4a`, `u4_fuse` in `test_dev_profile` and the kernels in `test_moe_tiled`/`test_kernel_units_moe2`.
* **A kernel without a unit test is not finished.** `ci/kernel_test_map.txt` + `ci/check_kernel_coverage.py` are the mechanical gate; the `ggml_float_to_half` subnormal bug and the Q6_K 8-lane expert index bug both changed numbers no aggregate could see.
* **A new architecture must satisfy the model capability contract, and every opt-out is declared and pinned.** Paged KV, continuous batching, batched decode, prefix cache, sampler features, KV-type quantization, multimodal, multi-GPU and XMX/oneDNN int8 are expected; a model that does not use one states the measured/structural reason in `spec.why`, and `test_model_profile`/`test_arch_ops` enforce the declaration. A private forward that bypasses the scheduler is a regression even with correct logits.
* **A generic engine/model file must not name an architecture, a per-model state member or a model-owned `fwd_kind`.** Reach architecture behaviour only through `model_profile`, `arch_ops`, `arch_hparams`/`arch_layer`/`arch_model_extras` virtuals, or the architecture's own code. `ci/check_arch_boundaries.py` enforces it.
* **A request that names no sampling takes the model card's preset for its mode.** `parse_params`/the CLI record the fields the client set in `gen_params::sampling_set`; `apply_profile_sampling` fills the rest from `model_profile::sampling` (`thinking` or `instruct`, chosen from the mode the rendered prompt really opens). An explicit value always wins, and a profile that declares no recipe is a no-op. Do not hard-code a per-model temperature at a use site - that is what the profile is for.
* **`model.h` describes the file, not the device representation.** No `<sycl/sycl.hpp>`, `sycl::`, `dev_weights`, `upload()`, `build_w8` or `dev_ptr` — those belong to `src/backend/weight_store.*`. The gate also fails on a reintroduced `src/model/model_w8.cpp`.
* **The single raw device weight store is shared by the media towers and the drafter** via `upload_contiguous`/`upload_spans`; their headers must not declare `dev_weights`, `dev_weights_size` or `dev_reserved`.
* **A profiling-enabled queue is not free on 2026.2**: 0.133 ms vs 0.0055 ms per launch (24x), 109 vs 700 tok/s for 35B prefill. Created only for device-timeline diagnostics; `PF_QUEUE_PROF=1/0` overrides.
* **Each child process has exactly one owner and one `waitpid`.** Two waiters race; the loser sees `ECHILD` and SIGKILLs a worker mid-flush. `test_router_control`'s graceful-shutdown case is the regression.
* **A worker that cannot start exits 78 (`EX_CONFIG`) and is not retried**; otherwise phase decides (death before ready = startup, after = crash).
* **Count VRAM where it is allocated**: Level Zero's free-memory aspect either is missing or ignores SYCL allocations. The control plane reports `total - used` from the engine's own accounting.
* **`compute_backend::synchronize()` must actually wait.** The CPU override was empty (`-fno-sycl`, no queue) and turned ~24 call sites into a heap use-after-free; it was only visible in `test_pc_cpu` because the corruption was in a later copy, not the KV one. An override with no effect must assert, not be empty.
* **Heterogeneous `--layer-map` is supported.** `active()`/`wg_clamped()` resolve once from the first GPU; use `for_queue`/`wg_clamped_for_queue`. Do not put a profile read behind a `static const` lambda, and never query the device from a launcher (3.2 ms/launch uncached). `wg_clamped` guards the hardware work-group boundary (A770 1024 vs Iris Xe 512).
* **"The projector loaded" is not "the projector can run".** `vision_model::runnable()` must be extended with every new geometry constraint, or the failure comes after 23 checks have passed.
* **The GGUF mmap is paged out after weights reach a device.** `madvise(MADV_DONTNEED)` + `posix_fadvise` keep the mapping valid but any later host read re-faults from disk. CPU partitions stay in the keep set.
* **A converted tensor must have a device copy or a plan `xq` entry, never neither** — otherwise the GPU reads a released host VA and the run dies with `DEVICE_LOST`.
* **Graph capture freezes host values.** Per-step state must be read from host-USM `step_info` inside the kernel, never on the host. `record_forward`'s call order must stay in sync with `build_plan`. A recorded graph cannot contain a host pass (`moe_host_split()` has three replay sites), and the host must rebind device pointers on entry.
* **A host-side phase timer inside a recorded graph attributes the CAPTURE, not the step.** `PF_MOE_TIME`'s `moe_call` lambda only runs during `record_forward`; a decode replayed from the graph reports `calls` = capture count (3 × layers) and a phase `sum` far below `steps × ms/step`. Decode attribution needs `PF_NOGRAPH=1` (the absolute ms/step rises without the graph; the relative split is what to read). Check any phase sum against `steps × ms/step` before trusting it.
* **The recurrent state's slot axis is `state_slots_`, not `kMaxB`** (they differ by default: 16 vs 32). Mixing them is a silent out-of-bounds write into a USM pool. `zero_slot`, `pc_admit`, `pc_capture_begin`, `pc_commit` bound-check against `state_slots_`; the MTP verify sites do too.
* **A prefix-cache checkpoint is resumable only at a completed 32-token block**, and the capture takes the deepest one even if the batch ends mid-block (`cap_b = (L-1)/32` on the prompt's last batch); `pos0 % 32 == 0` stays a hard prerequisite. `kPcMapLen` is a ring indexed by `absolute_boundary % kPcMapLen`, not a depth cap.
* **YaRN's two blends are written in difference form and are exact at their anchors**; the convex form makes the untouched head a 1-ulp ramp and `test_yarn` fails.
* **A plan is a device-pointer snapshot.** The head is built after `bind_acts(0)`; `cur_dev` must be reset to 0 before the head so `gemv_at` reaches the primary device's oneDNN table (12.3 vs 3.4 ms/token). An untied head's key is the host pointer, a tied head's is the uploaded device pointer. `handoff_x` copies only live rows.
* **A partial `record_forward` starts its call cursor at the phase's first layer** (`seg_plan::layer_c0`); restarting at 0 makes later partitions read the first layer's call metadata.
* **Multi-device decode is graphed per contiguous device run, for `n_rows == 1` only** — oneDNN's int8 matmul cannot be recorded into a SYCL graph.
* **GDN head pairing is modulo, attention GQA is blocked** — do not unify them (they agree only on 0.8B). `qkv_dim()` is not `3*d_inner` and `m.output` is not always `m.tok_embd`.
* **"XMX" here names oneDNN's int8 matmul, not necessarily the XMX unit.** oneDNN 3.11.4 had no XMX kernel; 3.13.2 does. Hand-written DPAS was implemented, exact and 37x slower in a real GEMM — do not re-derive it.
* **A SYCL stream built from an in-order queue is not ordered against that queue's submissions.** Move attention matmuls to `p->st` (`PF_ATTN_STREAM=1` reproduces the bug); the ONNX path hit the same class independently (see *Environment variables*).
* **oneDNN eligibility is per call and all-or-nothing** — one f32 tensor takes the whole call to the fp32 GEMV (12.3 vs 3.4 ms/token). A partial mode-2 batch requires oneDNN. An all-`cpu` `--layer-map` must select the CPU queue.
* **The load path is lazy and staged.** Text primitives are built on first use (`PF_DNNL_LAZY`, default on for a multi-device partition with no MTP/DFlash; M=1 is still primed because it is recorded into the decode graph). The int8 converter uses a vectorised round (no `lround`; `PF_DNNL_QCHK=1` recomputes one reference row per tensor) and two pinned staging slots so a tensor's H2D overlaps the next tensor's dequantization (`PF_DNNL_NOSTAGE=1` / `PF_DNNL_SYNCCOPY=1` are the A/Bs). The tied-embedding copy stays on the CPU. `PF_LOAD_TIME=1` prints the split.
* **The fully-fused mode-2 GDN call used to process only the first chunk row** (fixed). `gdn_kernel`/`gdn_f4_kernel` ignored `nreal_arg` and used `row_nr(info, rr)`, so only row 0 got the recurrence and every later chunk row read a stale state; the CPU twin already honoured it. The scheduler also lets mode-2 prefill the tail (`>= kMaxT` instead of `>= 2*kMaxT`): a mode-1 chunk costs ~0.26 ms of handoff/sync per token slot on 2x A770, and a 553-token prompt went 327 → 399 tok/s. Mode-2 still costs ~0.26 s of fixed weight-stream per forward, so 512 tokens is the efficient unit.
* **A routed-MoE model's prefill is still the largest open item.** At 131k the routed experts are 62% of prefill and the oneDNN attention is worth 10x; do not "fix" it with a parallel path that has no measured win.
* **`ggml_float_to_half` flushed the f16 subnormal range to zero**, destroying weight-store scales (0.205% of columns in one 27B tensor at 240% relative L2). `test_f16conv` pins the bit patterns and the range property.
* **A criterion built on per-element relative error flags cancellation, not defects.** Judge survivors against the exact fp32 dot and `sum_k |w_k x_k|`; `PF_W4_NOCORR=1` is the red half.
* **Any activation feeding a native-store GEMV must be quantized with `do_split=true`.** `quantize()` now returns an `si::act_view` and every GEMM requires it, so forgetting the gate does not compile. A stale view returns `nullptr`.
* **The two drafters share exactly one piece of device state**, `verify_scratch` (argmax id + value). Allocate it through `mtp.verify.ensure(q)`; `test_spec` runs one drafter per process and cannot catch a null value side.
* **The scheduler used to serialise every request** (mutex held across engine calls). Releasing it gives 14.3 → 55.0 tok/s at N=8. Concurrency is deterministic but not bit-exact against a single request; do not assert greedy equality across a batch. Cross-sequence *prefill* batching corrupts and stays disabled.
* **`test_sched` is the only batched-decode test**, with a 20-row oracle — it has been red and is a verifier, not a decoration.
* **The host pass that fills a sparse buffer must run before its consumer** (`moe_down_launch` returns on `slot < 0`; stale rows were double-counted). A per-layer diagnostic that reports only layer 0 agrees with that bug; use `PF_MOE_REFDUMP_ALL`.
* **A handoff to a CPU partition must be waited** — CPU kernels are host `par()` workers with nothing to order them against the queue. Symptom: the GPU layer bit-identical, the next layer's MoE input 63% too large, prefill fine, first token wrong.
* **A hand-coded router that loops `n_expert` inside one work-item is a parallelism bug**: 4.4 s of a 4.6 s decode. One item per (token, expert) → 48 ms. K-parallel reduction changes its fp summation order and moves MTP at k>=2.
* **A MoE model's expert strides are per layer, not per tensor** (the 35B has Q4_K gate/up, Q5_K down and Q6_K on 3 layers); one `plane_bytes` reads wrong weights on exactly those layers. A Q6_K 32-value group is NOT 32 bytes and `moe_grp_impl` is an 8-lane split — the 32-lane index dropped half the superblock and cost mean 0.85 nat.
* **The GGUF's expert tensors are three separate tensors**; a packed `[gate][up][down]` cache needs different base pointers from the mmap path.
* **A page-release sweep that asks a component about itself must run after that component has decided** (`setup_moe_slots()` runs inside `alloc_buffers()`, before `release_host_weight_pages()`).
* **MTP's draft layer does not share the trunk's activation buffers** (`d_mtp_xnorm`); every launcher boundary taking "the activation" must be told which one.
* **A routed MoE model runs on the CPU backend too**; the MoE branch dispatches on the partition's kind, not `multi_dev`, and `src/backend/cpu/kernels/moe.cpp` mirrors every kernel step for step.
* **The HTTP API has no authentication.** `--host` defaults to loopback and `http(s)://` media fetch needs `PF_MM_URL_FETCH=1`. `url_fetch.cpp` requires every resolved address to be public and walks redirects by hand (httplib's `set_follow_location` re-resolves without a hook). Resolve, do not string-match (decimal/octal loopback, IPv4-mapped IPv6); a hostile DNS can still win the re-resolve race.
* **httplib signals client disconnect in one place**: `ContentProviderResourceReleaser`'s `bool` is false on a write failure *and* when the peer vanished between items. `serve_sse_chunked` is the wiring; `test_sse_cancel` drives a real TCP RST. The cancel must reach the producers (callback return is the only in-forward cancellation point).
* **Multimodal M-RoPE layout is a loader fact, not a derived one** (`hparams::mrope_interleaved`); blocked and interleaved sections can have the same sum. The Qwen3-VL preprocessing floor is `shortest_edge = 65536` (`vision_hparams::min_pixels`). Decode keeps `info->pos` = token count and carries the RoPE position in `step_info::mrope` with `mrope_on`.
* **ONNX invariants** (full detail and the oracle in design 17): a subgraph may read the enclosing graph's values (outer scope), copied once **per call** and kept alive until the copy; a `Loop` body's carried values are read next iteration, so per-op buffer borrowing is disabled there and body inputs are pinned; a `CumSum` keeps the axis (it is not a Reduce); a `Loop`'s trip count is optional (omitted = -1, not "unlimited"); a boolean is a float 0/1 on device and one byte on the wire; an `If` branch may declare an output produced by the enclosing scope (the formula recogniser's empty then-branch), and a constant inside a branch must run as an operator; `ScatterElements` updates have either the indices' or the data's shape; `GatherND` addresses with a flat trailing run; `TopK`'s `largest` is a runtime input for the layout decoder; `Split`'s sizes are an input since opset 13; `HardSwish` has no attributes and `HardSigmoid` is alpha=0.2 at every opset; a broadcast flag must say *which* operand varies, and the op is not commutative; `ConvTranspose` has `output_padding` and `output_shape`; `Tile`'s input can be int64; `Slice` keeps its rank; `Concat` promotes rank-0; `Gemm` has a bias; activation parameters travel by value; an integer value that is device-reduced must be reduced in its own type; a host-only integer value has no device copy; an operator's output type is not always its input's; an unimplemented operator in a folded subgraph is an error, not an empty output; a dead graph output still holds a buffer; a `TopK` quadratic in k looks like a hang (60 s/page); a `Cast` writes the output's width; a rank-0 value has no axis; `Loop` outputs are the final values and scans, the condition is an input; the guard band and per-op wait were 2.7x the formula model's device time and are off by default.

## Quick verification before finishing a change

```bash
cmake --build build -j$(nproc)          # warning-free except linker notes
ctest --test-dir build -L hermetic --output-on-failure
python3 ci/check_arch_boundaries.py
python3 ci/check_kernel_coverage.py     # or ctest -R kernel_coverage
ctest --test-dir build -R kernel_coverage --output-on-failure
./build/test_model_profile ./build/test_arch_ops   # the capability-contract pins
for t in test_cpu_elementwise_units test_cpu_attn_units test_cpu_gemv_units \
         test_cpu_moe_qsa_units test_cpu_q4_units; do ./build/$t; done
./build/test_kernel_units ./build/test_kernel_units_native
./build/test_kernel_units_moe_qsa ./build/test_kernel_units_moe2 ./build/test_kernel_units_attn2
./build/test_gpu_stages ./build/test_gpu_vs_ref ./build/test_forward
./build/test_decode_vs_prefill ./build/test_sched
./build/test_spec <27B.gguf> <dflash.gguf>        # the margin oracle on MTP + DFlash2
./build/test_inkling2_spec <inkling2.gguf> <dspark.gguf>
./build/test_capi <model.gguf>
./build/test_onnx_api <model.onnx> GPU
./build/test_embed_tokenizer
./build/test_embed_bge <bge-m3.gguf>
./build/test_capi_ffn <model.gguf>
./build/test_onnx_npu <model.onnx>      # NPU machine only
python3 -m sycl_infer.doctor
clang-tidy -p build --extra-arg=-I/opt/intel/oneapi/compiler/2026.2/include \
    -checks='-*,misc-include-cleaner' <changed files>
```

Router-only changes (no GPU, no model, no SYCL):

```bash
cmake --build build --target sycl-infer-router test_router_config test_router_proxy \
    test_router_supervisor test_router_control -j$(nproc)
ctest --test-dir build -R router --output-on-failure
ldd build/sycl-infer-router | grep -c sycl    # must be 0
cmake -S . -B build-router-only -DSI_ROUTER_ONLY=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-router-only -j$(nproc)
```

For the 27B (needs the layer split): `TEST_LAYER_MAP=0-31:gpu.0,32-63:gpu.1`
with `test_w4_vs_cpuref` and `test_decode_vs_prefill`. `test_decode_vs_prefill`
also has `TEST_MAX_SLOTS=1` (must be numerically invisible) and
`TEST_YARN_FACTOR=4` (margins move, argmax does not) hooks, plus
`TEST_LAYER_MAP=0-11:gpu.0,12-23:cpu` for the tied-head hybrid path. Run these
on an A770, not a laptop iGPU: a Debug build pays a multi-minute JIT per
process there. `rsync -a` preserves source mtimes — `touch` sources first.
