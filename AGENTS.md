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

104 GiB, 4 shards, 48 layers (36 GDN + 12 full attention), `n_embd` 2560; hyper-connections (4 streams, low rank 320), PLE on layer 1 (16 n-gram hash rows from a 26.8 GiB IQ4_NL table), QSA on the 12 full-attention layers (top 2048 of pooled-4 indexer keys), 512 routed experts top-10 + shared. The split GGUF is mapped into one reservation with `MAP_FIXED` per shard; the single-blob upload refuses it, so qwen4exp always uses per-tensor upload.

**Policy is the model profile** (`fwd = hc_ple_qsa`, `max_decode_rows = 1`, whole-prompt prefill, prefix cache on, `spec.multimodal = true` with `vision = qwen3vl`, `spec.mtp = false` for the generic NextN path while `spec.mtp_owned = true` on the 35B, `moe = runtime_bank`).

**The NextN head ships as a separate file, and that is why `spec.mtp` is false.**  `mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf` is a *second* GGUF (32 tensors, `block_count 49`, `nextn_shared_target_tensors`), not the trunk's `blk.48.nextn.*` block: the engine's production MTP head is bound from the **trunk** file by the qwen35 loader (`m.has_mtp`, `src/model/arch/qwen35/load.cpp:122`).  A CLI flag cannot flip a capability (a profile declares what the architecture supports; `--mtp N` prints `[mtp] <key>: <why> - MTP disabled` and stays off), so the file's presence does not enable it.  Enabling it would need a loader for an external MTP head *and* draft/verify hooks in the model-owned HC/PLE/QSA forward — and the measured verify cost is a no-go anyway (257/416/497 ms at n=1/3/5 against kill lines of 190/230 ms).  The separate-file mechanism that *is* supported is `--spec-draft-model` (DFlash2 / DSpark), which loads a drafter GGUF through `dflash_model`. The `--layer-map` is synthesised when absent from `policy.md_split_tiers` (per `n_embd`: the 35B auto-splits 17/40 layers onto gpu.0 = `0-16:gpu.0,17-39:gpu.1`, the 104 GiB model keeps the even split). Scheduler caps decode at one row and serialises sequences. MTP is gated with a printed reason.

**MTP / NextN (qwen4exp 35B) — wired, k=4 recommended, short-context win.**  The 35B's bundled `blk.40` NextN block (+ `nextn.{eh_proj,enorm,hnorm,hc_head_*}`) is bound into `qwen4exp_model_extras::draft_layer`, outside `m.layers`, so `hp.n_layer` stays 40; `PF_Q4_MTP_DRAFT_FILE=<mtp-*.gguf>` prefers the sharper Q8_0 sidecar over the trunk's Q4_K_M block (the Q4 head is a no-go, 40-55% step-0).  `--mtp N` with `PF_Q4_MTP_DRAFT=1` runs speculative decode on the model-owned direct path: a device draft (one blk.40 block + head, 4-5 ms/token, argmax-identical to the host reference; teacher-forced acceptance 62-83%/step on the Q8_0 sidecar) feeding a `q4_forward(mode=2, N+1)` verify with exact GDN/conv/PLE rollback (same-state selftest 20/20 at k=4/5, near-tie-only divergence).  The missing performance factor was that the verify took the **M=8 prefill expert tile** for 3-5 real rows; running it through the decode-shaped expert kernels (`dec = mode==0 || q4_verify_on_`) cut the verify ~84 -> ~70 ms.  Measured (2x A770, unique prose, same config both sides) MTP vs plain ms/token: **k=4 1.47x @256**, k=3 1.24x @536 / 1.18x @1280, k=4 1.22x @2048 (best k per depth; k=5 adds cost without acceptance).  The residual verify (~1.9 plain steps) was **not** the expert union (that is only ~2-3 ms/row): it was a fixed **oneDNN M>=2 int8 GEMM penalty** - M=1 (decode) takes the fast gemv-like kernel while any M>=2 took the general jit:gemm, ~28 ms across the 40 layers.  **Round-13 verify path**: `q4_forward(mode=2)` now quantizes with `do_split=true` on the verify so `dnnl_gemm::gemm` takes the batched native `nat_gemm` fmt3 kernel (M=2..9) instead of oneDNN jit:gemm; the shared expert does the same, GDN/attention projections use `gemv_many` (one quantize per group), the HC down uses the new `q4_hc_down_quant_rows_launch` (M=2..9, one 256-thread WG per column; M=5 2MB weight read), HC inject uses the preconverted exact F32 Q8_0 plane, PLE uses the device epilogue, attention verify uses the decode `partials_dec` ring with a depth-scheduled split count (floor 4, one per 32 keys; `PF_Q4_MTP_ATTN_NSP` overrides), the router CSR build is one launch, the full-resident per-layer router host wait is gone, the last token's GDN snapshot is skipped, and `q4_mtp_verify` calls the forward with `with_head=false` (the forward does the split residual handoff to device 0, and the verify's per-row head runs HC+LM head itself).  Measured 2x A770 AOT acm-g10 oneDNN 2026.1, bench_mtp2 external sidecar config (max_seq4096, max_slots1, engram_ram_mb65536, prefix_cache0, standard env): verify `VTIME` fwd **70.1 -> 36.0 ms** (n=5 depth~40; 36.3 ms at depth 520), k=4 end-to-end **68.58 -> 24.81 ms/token** (plain 19.18, cycles 39, mean_acc 2.36, hash `ac94f1c42d3e564e`); k=1/2/6 end-to-end 27.64/26.65/30.17 ms/token (fwd n=2/3/7 = 27.4/30.4/41.8 ms).  Selftest first divergence for k=1/2/4/6 is the same near tie at idx 19 (margins 0.31/0.37/0.42/0.44 < 2).  k=8 (n=9) still OOMs in draft/init because the verify buffers in `mtp.cpp` (`q4_verify_hist_`/`qsave_`/`vlogits`) are sized for 8 tokens - draft/init-owned, left for that owner; the new HC kernel unit-tests M=9.  Switch knobs: `PF_Q4_HCDN_ROWS` (default 1), `PF_Q4_PLE_VERIFY` (default 1), `PF_Q4_MTP_ATTN_NSP` (0 = depth schedule).  The MTP run is dense by default (`PF_Q4_NOQSA=1`); `PF_Q4_MTP_QSA=1` keeps QSA on (measured identical output to dense at a 3k prompt) - the paged part rolls back positionally, and the GDN/conv/PLE rollback is explicit.  The draft's private KV ring is capped by `PF_Q4_MTP_CAP` (default 65536 positions; a longer sequence falls back to plain decode with one log line), because the ring is sized by positions and a 1M `--ctx` otherwise fails with `UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY`.  `spec.mtp_owned` declares the capability; the generic `spec.mtp` stays false and `--mtp`-off runs are inert, and the generic `spec/mtp.cpp` loop is now gated on `spec.mtp` so a model-owned forward can never enter it.  **Verify shared/HC M-row kernels (round 14):** `src/backend/gpu/kernels/q4_verify.cpp` adds three M=2..9 launches for the verify's 35B dense parts: `q4_shared_gateup_verify_launch` (one launch quantizes the mixed activation per 32-group into SLM, runs gate+up signed-dp4a grouped GEMMs sharing that activation and writes compact `silu(gate)*up` h [M][512] into `A.sh`; 4 warps/column, `nc` columns per WG from `shape.vfy_shared_gu_nc` (A770 4, others 0, `PF_Q4_VFY_SHARED_GU_NC`)), `q4_shared_down_verify_launch` (quantize h + down GEMM to `A.shout`; 1 warp/column, `shape.vfy_shared_dn_nc` A770 32, `PF_Q4_VFY_SHARED_DN_NC`), and `q4_hc_up_mix_verify_launch` (quantize lo + 4-stream up GEMV read once for all rows + stream mix + F32 inject in one launch; `decode.vfy_hc_up` A770 1, `PF_Q4_VFY_HC_UP`).  `hc_combine` in the verify path calls `q4_hc_combine_norm_quant_launch` into the kMaxB-row `b.hc_xq/b.hc_asa`, and `hcdr` consumes it instead of re-quantizing `b.xn`; `hcdr` itself is unchanged (`test_q4_hc_down_rows`).  Activation quantization arithmetic is bit-identical to `act_quant_grp_launch`; signed dp4a is exact; only float group-term accumulation order moves.  Isolated A770 M=5 wall: shared gate+up 40.9 (2 nat_gemm) + quant -> 14.7 us, shared down 8.9 + quant -> 7.9 us, HC tail 12.6 + 6.8 + quant -> 15.8-19.0 us; `PF_Q4_MTP_VBENCH=5,40` verify forward off 36.05/37.96 -> on 34.41/34.71 ms (shared-only 35.12, HC-only 35.62); clean end-to-end k=4 128-token pair (plain 19.19 ms/token): 18.87 ms/token, cyc 44.23, verify 36.05, mean_acc 2.31 vs merged baseline 19.15, cyc 45.56, verify 37.40, acc 2.36; `PF_Q4_MTP_SELFTEST=1` k=4 32 tokens: first divergence idx=19 margin 0.457 (<2; baseline 0.418), rows ok=25 bad=6 near-tie 3 max|margin| 8.88, stream 26/32 (same pre-existing verify-target stream as baseline).  Rejected (numbers in `docs/PERFORMANCE.md` round 14): W1/W2/W8 shared gate-up geometries (18-51 us), prequantized no-SLM shared (13 us + separate quant launch), SLM chunked/2-col HC down (14.06-17.7 us vs 14.1 hcdr), two-warp/column coalesced HC up v2 (21.2 vs 19.0 us).  Unit tests `q4_vfy_shared` and `q4_vfy_hc` cover M=2/5/9 and geometry declines; profile fields pinned in `test_dev_profile`.    **Verify head + cycle orchestration (round 13):** the verify head reads the shared int8 LM head once for all k+1 rows through `i8_grp_gemv_rows_multi_launch` (bit-identical per row to the M=1 grouped GEMV; `PF_Q4_MTP_HEAD_BATCH=0` restores the per-row loop) and, when the decode head split is live (`policy.head_split` + `PF_Q4_HEAD_SPLIT`), runs device 0's lower half and device 1's upper half store in parallel and merges the per-row partial argmaxes on the host (`PF_Q4_MTP_HEAD_SPLIT=0` keeps it single-card). The trunk HC head is batched across rows (one norm/silu/up/mix; the down GEMV keeps the per-row raw path for bit-exactness). All n rows' logits are argmaxed by one `mtp_argmax_launch` call and one D2H copy (`PF_Q4_MTP_ARGMAX_BATCH=0` restores per-call launches); `q4_mtp_verify_argmax` reads the cached host array. Rollback merges the contiguous conv-window copies (3 rows -> 1 copy for j>=2, 2 -> 1 for j<=1) and drops the trailing `sync_all` (copies are queue-ordered ahead of the next cycle; the residual copy on device 0 is the only host wait). Measured 2x A770 AOT (`bench_mtp2`, sidecar, n=5): head 7.7-8.0 -> 1.45 ms split / 2.36 ms single-card, save 0.35 -> 0.16 ms; stream hashes and `PF_Q4_MTP_SELFTEST`/`STATECMP` output identical to baseline. `PF_Q4_MTP_VTIME=2` prints the `VHEAD hc/gemm/argmax` breakdown.  **Draft path (round-13, 2026-12-20):** the Q8_0 sidecar's 28 draft weights are cached in `qwen4exp_state::q4_mtp_gpu` across `generate_spec` calls (key: sidecar path/geometry/device/cap; `1400.3 MiB` counted in `dev_used_bytes_`, freed in `q4_destroy`; `PF_Q4_MTP_CACHE=0` disables; a key change or failed init frees partial state and falls back to plain decode).  Cold first-request upload is two-8-MiB pinned staging slots + one wait: 173-186 ms (old 28 serialized pageable copies 0.40-0.95 s warm-page-cache / 4.2 s cold baseline); warm request init is 0.04-0.05 ms (KV ring zeroed, weights/scratch/verify buffers kept).  The draft step is **1.86-1.94 ms/token** (baseline 3.15; old profiler ~3.3): the LM head reuses the trunk `policy.head_split` two-card half stores + local partial argmax (**1.41-1.56 -> 0.79-0.82 ms**, at the ~376 GB/s half-row floor) and is bit-identical to the full head; Q8_0 routed experts use `moe_actq_launch` + native-block dp4a (`moe_gate_up_q8_0_launch` + `moe_down_q8_0_launch`, gate/up 0.30 -> 0.08-0.09 ms, draft-only arithmetic, `PF_Q4_MTP_Q8MOE=0` reverts); CSR is one `moe_csr_build_launch`; four `eh_proj` streams are four segments of one `gemv_group` (`PF_Q4_MTP_EH_FUSE=1`, bit-identical); the residual D2H and 8 KiB cross-device staging go through pinned host buffers asynchronously.  No new device-profile field (reuses `policy.head_split`); `PF_Q4_MTP_GPU_PROF`/`PF_Q4_MTP_HEAD_SPLIT` are the A/B/diagnostic switches.  Measured k=1,2,4,6 at 32/128 tokens in `docs/PERFORMANCE.md` §19; `PF_Q4_MTP_SELFTEST` rows were identical to the old draft path on the same harness (remaining confident verify-target diffs are the verify sibling scope).  **Verify GDN + attention (round 14, 2026-12-20):** `q4_verify.cpp` adds fused M-row verify kernels for the GDN and attention token-mixers — SG=8/C=2/TX=512 multi-row grouped-int8 GEMV (128 columns per WG, activation broadcast/reused across columns, signed dp4a, same fp order as nat_gemm; bit-exact unit test), fused GDN pre (four projections + conv/norm/state snapshot/qsave/coeffs), precomputed-coefficient recurrence (no per-warp transcendentals; snapshots/trajectory unchanged) and staged gated_norm+ssm_out; `PF_Q4_VERIFY_FUSE` (default 1; 0 = old `gemv_many`+generic path), `PF_Q4_VERIFY_C2`/`PF_Q4_VERIFY_C2_MIN_ROWS`, `PF_Q4_VERIFY_GEMV_SLOTS` are the overrides.  Also fixes `conv_state_update_launch`'s two-token oldest-tap fallback (read state row 1 instead of 2; k=1 verify all-accept).  Measured 2x A770 AOT acm-g10: verify `VBENCH n=5` **35.78 -> 33.36 ms** (-2.42 ms, -6.8%); 128-token k=4 **17.81 -> 17.46 ms/token** (k=1 23.41 -> 21.19, k=2 19.82 -> 18.71, k=6 22.20 -> 21.08; verify cycle 37.26 -> 35.06 ms); selftest first divergence stays the same near tie at idx 19 for k=1/2/4/6 (margins 0.310-0.370, same k=4 stream); `test_kernel_units_native` new cases all OK; no new device-profile fields (existing SLM budget/maxWG checks and `decode.gemv_persist_wgs`).  Full tables/rejections: `docs/PERFORMANCE.md` round 14, design 18.
**Verify GDN/attention SG=16 geometry (round 4, 2026-12-21):** `decode.verify_sg` (profile field: A770 16, Iris Xe/Arc 140V/unknown 8, INHERITED; env `PF_Q4_VERIFY_SG` overrides) selects the MTP-verify grouped-int8 GEMV width: SG=16 splits each 32-value group across a lane pair (16 B each), halves the work-group column block (wo 2048 rows: 16→32 work-groups) and doubles resident warps; the GDN pre kernel uses SG=16 with TX=1024 (same 128-row work-group, same 64 subgroups) and keeps the SG=8 8-lane RMS chunk partition via two builtin half-zeroed `reduce_over_group` calls. It is **bit-identical to SG=8** (same integer per-group dot, same group order per effective lane, same 8-lane tree): unit assertion `q4_verify_gemv SG16==SG8` passes, all pre output hashes match (including conv_out `605a29cafdb62bce`), and the model token stream hash is identical at 32/128/512 tokens. Isolated interleaved A/B (A770): gdn_pre 93.63→86.19 us/layer, qkv 76.45→73.01, wo 49.99→41.40 (-0.34 ms/forward); 512-token k=4 end-to-end **12.32/12.31→12.24/12.19 ms/token** (verify 31.31/31.36→30.97/30.97 ms, hash `e5f250b4718b899f`, mean_acc 2.50, cycles 147 both); 128-token clean pair 15.74→15.55 ms/token (verify 31.19→30.66, hash `a2466828d6e0942b`); selftest/STATECMP identical between SG8/SG16 (first divergence idx22 margin 0.131, rows ok30 bad1, statecmp unchanged). The ssm_out row kernel stays SG=32 (different reduction tree; SG=16 was 50.8→47.9 us but not bit-exact, removed). Rejected (numbers in `docs/PERFORMANCE.md` round 4): verify attention split-count schedule (classic core+combine n=5 d160 99.8→62.3 us at nsp4→12, but the changed fp split order branches 512 k=4 to hash `4b071d78aa415a48`, mean_acc 1.79, 15.35 ms/token vs 12.33; old floor-4 /32 schedule kept, `PF_Q4_MTP_ATTN_NSP` still overrides), fused verify attention (bit-identical but 61.8 us vs classic 41.5+19.8=61.3 us at d160 nsp16 — 80-WG tail cancels the launch/partials saving; removed), recurrence float4 state layout (101 vs 101 us neutral), C=1 SG=16 wo/ssm_out (37.6 vs 38.3, 38.1 vs 38.6 us neutral), and the hand-rolled 8-lane pre-norm shuffle tree (1 ulp diff vs the builtin; replaced). Tests: `test_kernel_units_native` (both arms + bit-exact SG16==SG8), `test_kernel_units`, `test_kernel_units_attn2`, `test_dev_profile` (pins `decode.verify_sg`), `test_model_profile`, `test_arch_ops`, `test_decode_vs_prefill` all pass. **Memory (addendum, performance-neutral):** `q4_verify_hist_` rows 9→8 (only rows 0..n-2 are written; rollback reads j<k<=n-1) saves **32.93 MB/card = 65.86 MB (62.8 MiB)** on the 35B split, measured in the MTP init log `1470.0 MiB → 1407.2 MiB device`; verify-only `gdn_bg`/`vfy_xq`/`vfy_asa` sized 9 rows instead of kMaxT=32 saves 0.21 MB across two cards (accounted `dev_used_bytes_`); output hashes unchanged (512 k=4 `e5f250b4718b899f`, k=8 smoke ok). Further unshipped opportunity: sizing hist/qsave/head rows to the resolved k+1 (default k=4 uses 5 rows of 9) would save ~257 MiB more, but needs the MTP cache key/grow path owned by the draft scope.  **Round-2 verify routed experts (2026-12-20):** the verify buffers in `mtp.cpp` (`q4_verify_hist_`, `q4_verify_qsave_`, `snap.cap_floats`) are sized by `kMaxVerifyRows = 9`, so k=8 (n=9) runs (24.52 ms/token at 128 tokens; k=4 remains best at 17.53 warm / 19.02 cold-including-init vs the 19.15 cold baseline).  Multi-pair decode (`n_pairs > top_k`: verify routes ~40 pairs to ~20 unique experts, 55.6% single-pair) uses the two-row HLOAD down tile case 62 (`moe.cfg_dec_multi = 62`, env `PF_MOE_CFG_DEC_MULTI`) with exact active-row branches (a trailing single pair takes the M=1 body, no padded dp4a), and Q5_K gate/up uses the FUSE=2 superblock-hoist branch (`moe.guq5_hload = 1`, env `PF_Q4_GUQ5_HLOAD`).  Paired old/new verify `VTIME` forward 35.82-35.96 -> 34.74-34.75 ms (routed gate/up+down+reduce ablation ~11.4 -> ~10.3 ms); steady k=4 cycle 45.56 -> 44.52 ms, verify 37.40 -> 36.30 ms; 128-token warm 17.53 ms/token, cold new 19.02 (includes the 162.7 ms sidecar init).  Selftest/STATECMP output is identical to the old config (first divergence idx19 near tie margin 0.301; stream 26/32, rows ok25/bad6, near-tie rows 4, max|margin| 8.31; statecmp values identical).  Rejected (measured): row_gemv down/gate-up for verify (35.8 -> 62 ms, A770 is not its Xe2 shape), CSR-grouped u4 gate/up WG reuse (35.6 -> 36.8; duplicate reads already coalesce in L1/L2 and serializing pairs adds barriers), fused gate+up per warp (register spill, 35.8 -> 44.7), precomputed `xs` zero-point term (lane-0 divergence + load, 36.0 -> 36.7), M=4 HLOAD tile case63 (35.3 vs 34.5), and the down-int8 bank on this 35B (0 layers built under full residency; the full set 42.2 GiB does not fit).  New profile fields pinned in `test_dev_profile`: `moe.cfg_dec_multi`, `moe.guq5_hload`.  Switch knobs: `PF_Q4_HCDN_ROWS` (default 1), `PF_Q4_PLE_VERIFY` (default 1), `PF_Q4_MTP_ATTN_NSP` (0 = depth schedule).  The MTP run is dense by default (`PF_Q4_NOQSA=1`); `PF_Q4_MTP_QSA=1` keeps QSA on (measured identical output to dense at a 3k prompt) - the paged part rolls back positionally, and the GDN/conv/PLE rollback is explicit.  The draft's private KV ring is capped by `PF_Q4_MTP_CAP` (default 65536 positions; a longer sequence falls back to plain decode with one log line), because the ring is sized by positions and a 1M `--ctx` otherwise fails with `UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY`.  `spec.mtp_owned` declares the capability; the generic `spec.mtp` stays false and `--mtp`-off runs are inert, and the generic `spec/mtp.cpp` loop is now gated on `spec.mtp` so a model-owned forward can never enter it.  **Verify head + cycle orchestration (round 13):** the verify head reads the shared int8 LM head once for all k+1 rows through `i8_grp_gemv_rows_multi_launch` (bit-identical per row to the M=1 grouped GEMV; `PF_Q4_MTP_HEAD_BATCH=0` restores the per-row loop) and, when the decode head split is live (`policy.head_split` + `PF_Q4_HEAD_SPLIT`), runs device 0's lower half and device 1's upper half store in parallel and merges the per-row partial argmaxes on the host (`PF_Q4_MTP_HEAD_SPLIT=0` keeps it single-card). The trunk HC head is batched across rows (one norm/silu/up/mix; the down GEMV keeps the per-row raw path for bit-exactness). All n rows' logits are argmaxed by one `mtp_argmax_launch` call and one D2H copy (`PF_Q4_MTP_ARGMAX_BATCH=0` restores per-call launches); `q4_mtp_verify_argmax` reads the cached host array. Rollback merges the contiguous conv-window copies (3 rows -> 1 copy for j>=2, 2 -> 1 for j<=1) and drops the trailing `sync_all` (copies are queue-ordered ahead of the next cycle; the residual copy on device 0 is the only host wait). Measured 2x A770 AOT (`bench_mtp2`, sidecar, n=5): head 7.7-8.0 -> 1.45 ms split / 2.36 ms single-card, save 0.35 -> 0.16 ms; stream hashes and `PF_Q4_MTP_SELFTEST`/`STATECMP` output identical to baseline. `PF_Q4_MTP_VTIME=2` prints the `VHEAD hc/gemm/argmax` breakdown.  **Draft path (round-13, 2026-12-20):** the Q8_0 sidecar's 28 draft weights are cached in `qwen4exp_state::q4_mtp_gpu` across `generate_spec` calls (key: sidecar path/geometry/device/cap; `1400.3 MiB` counted in `dev_used_bytes_`, freed in `q4_destroy`; `PF_Q4_MTP_CACHE=0` disables; a key change or failed init frees partial state and falls back to plain decode).  Cold first-request upload is two-8-MiB pinned staging slots + one wait: 173-186 ms (old 28 serialized pageable copies 0.40-0.95 s warm-page-cache / 4.2 s cold baseline); warm request init is 0.04-0.05 ms (KV ring zeroed, weights/scratch/verify buffers kept).  The draft step is **1.86-1.94 ms/token** (baseline 3.15; old profiler ~3.3): the LM head reuses the trunk `policy.head_split` two-card half stores + local partial argmax (**1.41-1.56 -> 0.79-0.82 ms**, at the ~376 GB/s half-row floor) and is bit-identical to the full head; Q8_0 routed experts use `moe_actq_launch` + native-block dp4a (`moe_gate_up_q8_0_launch` + `moe_down_q8_0_launch`, gate/up 0.30 -> 0.08-0.09 ms, draft-only arithmetic, `PF_Q4_MTP_Q8MOE=0` reverts); CSR is one `moe_csr_build_launch`; four `eh_proj` streams are four segments of one `gemv_group` (`PF_Q4_MTP_EH_FUSE=1`, bit-identical); the residual D2H and 8 KiB cross-device staging go through pinned host buffers asynchronously.  No new device-profile field (reuses `policy.head_split`); `PF_Q4_MTP_GPU_PROF`/`PF_Q4_MTP_HEAD_SPLIT` are the A/B/diagnostic switches.  Measured k=1,2,4,6 at 32/128 tokens in `docs/PERFORMANCE.md` §19; `PF_Q4_MTP_SELFTEST` rows were identical to the old draft path on the same harness (remaining confident verify-target diffs are the verify sibling scope).

**MTP / NextN (qwen4exp 35B) — wired, k=4 recommended, short-context win.**  The 35B's bundled `blk.40` NextN block (+ `nextn.{eh_proj,enorm,hnorm,hc_head_*}`) is bound into `qwen4exp_model_extras::draft_layer`, outside `m.layers`, so `hp.n_layer` stays 40; `PF_Q4_MTP_DRAFT_FILE=<mtp-*.gguf>` prefers the sharper Q8_0 sidecar over the trunk's Q4_K_M block (the Q4 head is a no-go, 40-55% step-0).  `--mtp N` with `PF_Q4_MTP_DRAFT=1` runs speculative decode on the model-owned direct path: a device draft (one blk.40 block + head, 4-5 ms/token, argmax-identical to the host reference; teacher-forced acceptance 62-83%/step on the Q8_0 sidecar) feeding a `q4_forward(mode=2, N+1)` verify with exact GDN/conv/PLE rollback (same-state selftest 20/20 at k=4/5, near-tie-only divergence).  The missing performance factor was that the verify took the **M=8 prefill expert tile** for 3-5 real rows; running it through the decode-shaped expert kernels (`dec = mode==0 || q4_verify_on_`) cut the verify ~84 -> ~70 ms.  Measured (2x A770, unique prose, same config both sides) MTP vs plain ms/token: **k=4 1.47x @256**, k=3 1.24x @536 / 1.18x @1280, k=4 1.22x @2048 (best k per depth; k=5 adds cost without acceptance).  The residual verify (~1.9 plain steps) was **not** the expert union (that is only ~2-3 ms/row): it was a fixed **oneDNN M>=2 int8 GEMM penalty** - M=1 (decode) takes the fast gemv-like kernel while any M>=2 took the general jit:gemm, ~28 ms across the 40 layers.  **Round-13 verify path**: `q4_forward(mode=2)` now quantizes with `do_split=true` on the verify so `dnnl_gemm::gemm` takes the batched native `nat_gemm` fmt3 kernel (M=2..9) instead of oneDNN jit:gemm; the shared expert does the same, GDN/attention projections use `gemv_many` (one quantize per group), the HC down uses the new `q4_hc_down_quant_rows_launch` (M=2..9, one 256-thread WG per column; M=5 2MB weight read), HC inject uses the preconverted exact F32 Q8_0 plane, PLE uses the device epilogue, attention verify uses the decode `partials_dec` ring with a depth-scheduled split count (floor 4, one per 32 keys; `PF_Q4_MTP_ATTN_NSP` overrides), the router CSR build is one launch, the full-resident per-layer router host wait is gone, the last token's GDN snapshot is skipped, and `q4_mtp_verify` calls the forward with `with_head=false` (the forward does the split residual handoff to device 0, and the verify's per-row head runs HC+LM head itself).  Measured 2x A770 AOT acm-g10 oneDNN 2026.1, bench_mtp2 external sidecar config (max_seq4096, max_slots1, engram_ram_mb65536, prefix_cache0, standard env): verify `VTIME` fwd **70.1 -> 36.0 ms** (n=5 depth~40; 36.3 ms at depth 520), k=4 end-to-end **68.58 -> 24.81 ms/token** (plain 19.18, cycles 39, mean_acc 2.36, hash `ac94f1c42d3e564e`); k=1/2/6 end-to-end 27.64/26.65/30.17 ms/token (fwd n=2/3/7 = 27.4/30.4/41.8 ms).  Selftest first divergence for k=1/2/4/6 is the same near tie at idx 19 (margins 0.31/0.37/0.42/0.44 < 2).  k=8 (n=9) still OOMs in draft/init because the verify buffers in `mtp.cpp` (`q4_verify_hist_`/`qsave_`/`vlogits`) are sized for 8 tokens - draft/init-owned, left for that owner; the new HC kernel unit-tests M=9.  Switch knobs: `PF_Q4_HCDN_ROWS` (default 1), `PF_Q4_PLE_VERIFY` (default 1), `PF_Q4_MTP_ATTN_NSP` (0 = depth schedule).  The MTP run is dense by default (`PF_Q4_NOQSA=1`); `PF_Q4_MTP_QSA=1` keeps QSA on (measured identical output to dense at a 3k prompt) - the paged part rolls back positionally, and the GDN/conv/PLE rollback is explicit.  The draft's private KV ring is capped by `PF_Q4_MTP_CAP` (default 65536 positions; a longer sequence falls back to plain decode with one log line), because the ring is sized by positions and a 1M `--ctx` otherwise fails with `UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY`.  `spec.mtp_owned` declares the capability; the generic `spec.mtp` stays false and `--mtp`-off runs are inert, and the generic `spec/mtp.cpp` loop is now gated on `spec.mtp` so a model-owned forward can never enter it.  **Verify shared/HC M-row kernels (round 14):** `src/backend/gpu/kernels/q4_verify.cpp` adds three M=2..9 launches for the verify's 35B dense parts: `q4_shared_gateup_verify_launch` (one launch quantizes the mixed activation per 32-group into SLM, runs gate+up signed-dp4a grouped GEMMs sharing that activation and writes compact `silu(gate)*up` h [M][512] into `A.sh`; 4 warps/column, `nc` columns per WG from `shape.vfy_shared_gu_nc` (A770 8, others 0, `PF_Q4_VFY_SHARED_GU_NC`)), `q4_shared_down_verify_launch` (quantize h + down GEMM to `A.shout`; 1 warp/column, `shape.vfy_shared_dn_nc` A770 32, `PF_Q4_VFY_SHARED_DN_NC`), and `q4_hc_up_mix_verify_launch` (quantize lo + 4-stream up GEMV read once for all rows + stream mix + F32 inject in one launch; `decode.vfy_hc_up` A770 1, `PF_Q4_VFY_HC_UP`).  `hc_combine` in the verify path calls `q4_hc_combine_norm_quant_launch` into the kMaxB-row `b.hc_xq/b.hc_asa`, and `hcdr` consumes it instead of re-quantizing `b.xn`; `hcdr` itself is unchanged (`test_q4_hc_down_rows`).  Activation quantization arithmetic is bit-identical to `act_quant_grp_launch`; signed dp4a is exact; only float group-term accumulation order moves.  Isolated A770 M=5 wall: shared gate+up 40.9 (2 nat_gemm) + quant -> 14.7 us, shared down 8.9 + quant -> 7.9 us, HC tail 12.6 + 6.8 + quant -> 15.8-19.0 us; `PF_Q4_MTP_VBENCH=5,40` verify forward off 36.05/37.96 -> on 34.41/34.71 ms (shared-only 35.12, HC-only 35.62); clean end-to-end k=4 128-token pair (plain 19.19 ms/token): 18.87 ms/token, cyc 44.23, verify 36.05, mean_acc 2.31 vs merged baseline 19.15, cyc 45.56, verify 37.40, acc 2.36; `PF_Q4_MTP_SELFTEST=1` k=4 32 tokens: first divergence idx=19 margin 0.457 (<2; baseline 0.418), rows ok=25 bad=6 near-tie 3 max|margin| 8.88, stream 26/32 (same pre-existing verify-target stream as baseline).  Rejected (numbers in `docs/PERFORMANCE.md` round 14): W1/W2/W8 shared gate-up geometries (18-51 us), prequantized no-SLM shared (13 us + separate quant launch), SLM chunked/2-col HC down (14.06-17.7 us vs 14.1 hcdr), two-warp/column coalesced HC up v2 (21.2 vs 19.0 us).  Unit tests `q4_vfy_shared` and `q4_vfy_hc` cover M=2/5/9 and geometry declines; profile fields pinned in `test_dev_profile`.    **Verify head + cycle orchestration (round 13):** the verify head reads the shared int8 LM head once for all k+1 rows through `i8_grp_gemv_rows_multi_launch` (bit-identical per row to the M=1 grouped GEMV; `PF_Q4_MTP_HEAD_BATCH=0` restores the per-row loop) and, when the decode head split is live (`policy.head_split` + `PF_Q4_HEAD_SPLIT`), runs device 0's lower half and device 1's upper half store in parallel and merges the per-row partial argmaxes on the host (`PF_Q4_MTP_HEAD_SPLIT=0` keeps it single-card). The trunk HC head is batched across rows (one norm/silu/up/mix; the down GEMV keeps the per-row raw path for bit-exactness). All n rows' logits are argmaxed by one `mtp_argmax_launch` call and one D2H copy (`PF_Q4_MTP_ARGMAX_BATCH=0` restores per-call launches); `q4_mtp_verify_argmax` reads the cached host array. Rollback merges the contiguous conv-window copies (3 rows -> 1 copy for j>=2, 2 -> 1 for j<=1) and drops the trailing `sync_all` (copies are queue-ordered ahead of the next cycle; the residual copy on device 0 is the only host wait). Measured 2x A770 AOT (`bench_mtp2`, sidecar, n=5): head 7.7-8.0 -> 1.45 ms split / 2.36 ms single-card, save 0.35 -> 0.16 ms; stream hashes and `PF_Q4_MTP_SELFTEST`/`STATECMP` output identical to baseline. `PF_Q4_MTP_VTIME=2` prints the `VHEAD hc/gemm/argmax` breakdown.  **Draft path (round-13, 2026-12-20):** the Q8_0 sidecar's 28 draft weights are cached in `qwen4exp_state::q4_mtp_gpu` across `generate_spec` calls (key: sidecar path/geometry/device/cap; `1400.3 MiB` counted in `dev_used_bytes_`, freed in `q4_destroy`; `PF_Q4_MTP_CACHE=0` disables; a key change or failed init frees partial state and falls back to plain decode).  Cold first-request upload is two-8-MiB pinned staging slots + one wait: 173-186 ms (old 28 serialized pageable copies 0.40-0.95 s warm-page-cache / 4.2 s cold baseline); warm request init is 0.04-0.05 ms (KV ring zeroed, weights/scratch/verify buffers kept).  The draft step is **1.86-1.94 ms/token** (baseline 3.15; old profiler ~3.3): the LM head reuses the trunk `policy.head_split` two-card half stores + local partial argmax (**1.41-1.56 -> 0.79-0.82 ms**, at the ~376 GB/s half-row floor) and is bit-identical to the full head; Q8_0 routed experts use `moe_actq_launch` + native-block dp4a (`moe_gate_up_q8_0_launch` + `moe_down_q8_0_launch`, gate/up 0.30 -> 0.08-0.09 ms, draft-only arithmetic, `PF_Q4_MTP_Q8MOE=0` reverts); CSR is one `moe_csr_build_launch`; four `eh_proj` streams are four segments of one `gemv_group` (`PF_Q4_MTP_EH_FUSE=1`, bit-identical); the residual D2H and 8 KiB cross-device staging go through pinned host buffers asynchronously.  No new device-profile field (reuses `policy.head_split`); `PF_Q4_MTP_GPU_PROF`/`PF_Q4_MTP_HEAD_SPLIT` are the A/B/diagnostic switches.  Measured k=1,2,4,6 at 32/128 tokens in `docs/PERFORMANCE.md` §19; `PF_Q4_MTP_SELFTEST` rows were identical to the old draft path on the same harness (remaining confident verify-target diffs are the verify sibling scope).  **Verify GDN + attention (round 14, 2026-12-20):** `q4_verify.cpp` adds fused M-row verify kernels for the GDN and attention token-mixers — SG=8/C=2/TX=512 multi-row grouped-int8 GEMV (128 columns per WG, activation broadcast/reused across columns, signed dp4a, same fp order as nat_gemm; bit-exact unit test), fused GDN pre (four projections + conv/norm/state snapshot/qsave/coeffs), precomputed-coefficient recurrence (no per-warp transcendentals; snapshots/trajectory unchanged) and staged gated_norm+ssm_out; `PF_Q4_VERIFY_FUSE` (default 1; 0 = old `gemv_many`+generic path), `PF_Q4_VERIFY_C2`/`PF_Q4_VERIFY_C2_MIN_ROWS`, `PF_Q4_VERIFY_GEMV_SLOTS` are the overrides.  Also fixes `conv_state_update_launch`'s two-token oldest-tap fallback (read state row 1 instead of 2; k=1 verify all-accept).  Measured 2x A770 AOT acm-g10: verify `VBENCH n=5` **35.78 -> 33.36 ms** (-2.42 ms, -6.8%); 128-token k=4 **17.81 -> 17.46 ms/token** (k=1 23.41 -> 21.19, k=2 19.82 -> 18.71, k=6 22.20 -> 21.08; verify cycle 37.26 -> 35.06 ms); selftest first divergence stays the same near tie at idx 19 for k=1/2/4/6 (margins 0.310-0.370, same k=4 stream); `test_kernel_units_native` new cases all OK; no new device-profile fields (existing SLM budget/maxWG checks and `decode.gemv_persist_wgs`).  Full tables/rejections: `docs/PERFORMANCE.md` round 14, design 18.  **Round-2 verify routed experts (2026-12-20):** the verify buffers in `mtp.cpp` (`q4_verify_hist_`, `q4_verify_qsave_`, `snap.cap_floats`) are sized by `kMaxVerifyRows = 9`, so k=8 (n=9) runs (24.52 ms/token at 128 tokens; k=4 remains best at 17.53 warm / 19.02 cold-including-init vs the 19.15 cold baseline).  Multi-pair decode (`n_pairs > top_k`: verify routes ~40 pairs to ~20 unique experts, 55.6% single-pair) uses the two-row HLOAD down tile case 62 (`moe.cfg_dec_multi = 62`, env `PF_MOE_CFG_DEC_MULTI`) with exact active-row branches (a trailing single pair takes the M=1 body, no padded dp4a), and Q5_K gate/up uses the FUSE=2 superblock-hoist branch (`moe.guq5_hload = 1`, env `PF_Q4_GUQ5_HLOAD`).  Paired old/new verify `VTIME` forward 35.82-35.96 -> 34.74-34.75 ms (routed gate/up+down+reduce ablation ~11.4 -> ~10.3 ms); steady k=4 cycle 45.56 -> 44.52 ms, verify 37.40 -> 36.30 ms; 128-token warm 17.53 ms/token, cold new 19.02 (includes the 162.7 ms sidecar init).  Selftest/STATECMP output is identical to the old config (first divergence idx19 near tie margin 0.301; stream 26/32, rows ok25/bad6, near-tie rows 4, max|margin| 8.31; statecmp values identical).  Rejected (measured): row_gemv down/gate-up for verify (35.8 -> 62 ms, A770 is not its Xe2 shape), CSR-grouped u4 gate/up WG reuse (35.6 -> 36.8; duplicate reads already coalesce in L1/L2 and serializing pairs adds barriers), fused gate+up per warp (register spill, 35.8 -> 44.7), precomputed `xs` zero-point term (lane-0 divergence + load, 36.0 -> 36.7), M=4 HLOAD tile case63 (35.3 vs 34.5), and the down-int8 bank on this 35B (0 layers built under full residency; the full set 42.2 GiB does not fit).  New profile fields pinned in `test_dev_profile`: `moe.cfg_dec_multi`, `moe.guq5_hload`.  Switch knobs: `PF_Q4_HCDN_ROWS` (default 1), `PF_Q4_PLE_VERIFY` (default 1), `PF_Q4_MTP_ATTN_NSP` (0 = depth schedule).  The MTP run is dense by default (`PF_Q4_NOQSA=1`); `PF_Q4_MTP_QSA=1` keeps QSA on (measured identical output to dense at a 3k prompt) - the paged part rolls back positionally, and the GDN/conv/PLE rollback is explicit.  The draft's private KV ring is capped by `PF_Q4_MTP_CAP` (default 65536 positions; a longer sequence falls back to plain decode with one log line), because the ring is sized by positions and a 1M `--ctx` otherwise fails with `UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY`.  `spec.mtp_owned` declares the capability; the generic `spec.mtp` stays false and `--mtp`-off runs are inert, and the generic `spec/mtp.cpp` loop is now gated on `spec.mtp` so a model-owned forward can never enter it.  **Verify head + cycle orchestration (round 13):** the verify head reads the shared int8 LM head once for all k+1 rows through `i8_grp_gemv_rows_multi_launch` (bit-identical per row to the M=1 grouped GEMV; `PF_Q4_MTP_HEAD_BATCH=0` restores the per-row loop) and, when the decode head split is live (`policy.head_split` + `PF_Q4_HEAD_SPLIT`), runs device 0's lower half and device 1's upper half store in parallel and merges the per-row partial argmaxes on the host (`PF_Q4_MTP_HEAD_SPLIT=0` keeps it single-card). The trunk HC head is batched across rows (one norm/silu/up/mix; the down GEMV keeps the per-row raw path for bit-exactness). All n rows' logits are argmaxed by one `mtp_argmax_launch` call and one D2H copy (`PF_Q4_MTP_ARGMAX_BATCH=0` restores per-call launches); `q4_mtp_verify_argmax` reads the cached host array. Rollback merges the contiguous conv-window copies (3 rows -> 1 copy for j>=2, 2 -> 1 for j<=1) and drops the trailing `sync_all` (copies are queue-ordered ahead of the next cycle; the residual copy on device 0 is the only host wait). Measured 2x A770 AOT (`bench_mtp2`, sidecar, n=5): head 7.7-8.0 -> 1.45 ms split / 2.36 ms single-card, save 0.35 -> 0.16 ms; stream hashes and `PF_Q4_MTP_SELFTEST`/`STATECMP` output identical to baseline. `PF_Q4_MTP_VTIME=2` prints the `VHEAD hc/gemm/argmax` breakdown.  **Draft path (round-13, 2026-12-20):** the Q8_0 sidecar's 28 draft weights are cached in `qwen4exp_state::q4_mtp_gpu` across `generate_spec` calls (key: sidecar path/geometry/device/cap; `1400.3 MiB` counted in `dev_used_bytes_`, freed in `q4_destroy`; `PF_Q4_MTP_CACHE=0` disables; a key change or failed init frees partial state and falls back to plain decode).  Cold first-request upload is two-8-MiB pinned staging slots + one wait: 173-186 ms (old 28 serialized pageable copies 0.40-0.95 s warm-page-cache / 4.2 s cold baseline); warm request init is 0.04-0.05 ms (KV ring zeroed, weights/scratch/verify buffers kept).  The draft step is **1.86-1.94 ms/token** (baseline 3.15; old profiler ~3.3): the LM head reuses the trunk `policy.head_split` two-card half stores + local partial argmax (**1.41-1.56 -> 0.79-0.82 ms**, at the ~376 GB/s half-row floor) and is bit-identical to the full head; Q8_0 routed experts use `moe_actq_launch` + native-block dp4a (`moe_gate_up_q8_0_launch` + `moe_down_q8_0_launch`, gate/up 0.30 -> 0.08-0.09 ms, draft-only arithmetic, `PF_Q4_MTP_Q8MOE=0` reverts); CSR is one `moe_csr_build_launch`; four `eh_proj` streams are four segments of one `gemv_group` (`PF_Q4_MTP_EH_FUSE=1`, bit-identical); the residual D2H and 8 KiB cross-device staging go through pinned host buffers asynchronously.  No new device-profile field (reuses `policy.head_split`); `PF_Q4_MTP_GPU_PROF`/`PF_Q4_MTP_HEAD_SPLIT` are the A/B/diagnostic switches.  Measured k=1,2,4,6 at 32/128 tokens in `docs/PERFORMANCE.md` §19; `PF_Q4_MTP_SELFTEST` rows were identical to the old draft path on the same harness (remaining confident verify-target diffs are the verify sibling scope).

**Round-4 verify HC/shared micro-tuning (2026-12-21):** the A770 shared gate/up verify default moved from `nc=4` to `nc=8` (the same kernel, bit-identical, 17.8 vs 20.3 us at M=5 because one WG quantizes x once for 8 columns; `PF_Q4_VFY_SHARED_GU_NC` overrides, test pin updated). `q4_hc_down_quant_rows_impl` hoists the per-row `asa` half-to-float conversion before the dp4a chain (bit-identical; M=5 15.1 -> 13.5 us/sub) and `hc_up_mix_impl` hoists `wsv`/`asa` conversions outside the M loop (bit-identical; ~0.25 us/sub). Together ~0.25 ms of `VBENCH n=5`. Rejected in the same probe/in-process A/B: cooperative combine+down+up fusion (the 32x1024 grid barrier is ~4 us each, so it only trades launches; decode round-12 was already neutral), down 2/4 columns per WG (half the warps/occupancy, 21.8/49 us vs 16.3), vector `uint4` xq loads (15.1 vs 13.5 us; scalar coalesced loads are faster), up `G=4` 2-channel warps (register spill + half occupancy, 3x slower), folding the inject pairs into mix WGs (adds 5.3 us tail; old separate WGs hide in spare occupancy), and folding shared gate-add into `hc_combine` (a parallel-thread gate dot is bit-neutral but only ~1.8 us/sub overhead vs the ~2 us `moe_gate_add_launch`; in-process A/B was neutral/slightly slower, so it was not shipped). Verify-only row scratch (`hc_xq/hc_asa`, `vfy_xq/vfy_asa`) is now sized `kMaxVerifyRows=9` instead of `kMaxT=32` (prefill never arms it; decode uses row 0): 300,288 B less per A770 card (600,576 B total on the 35B), `PF_MEM_REPORT` dev0 12385->12384 MB, no timing/host/RSS delta (`VBENCH n=9` still runs).

**MTP orchestration / prompt staging / draft chain (round 3, 2026-12-20):** `q4_mtp_generate` now prepares the draft prefix with the model's own chunked prefill by default (`PF_Q4_MTP_CHUNKED_PREFILL=1`; `=0` restores the old `nprompt` single-token decode capture, ~18-20 ms/token) and captures every prompt position's trunk residual from `q4b_[0].res` (29-token prompt prefill 518 -> 142 ms warm, ~215 ms cold first request; 898-token prompt 1010 ms). `q4_mtp_gpu_commit` runs only the draft KV producer prefix (`eh_proj` + HC attention mixer + q/k/v + `qk_norm_rope`; no attention output/FFN/MoE/head): staging 28.0 -> 11.6 ms for 29 tokens and 0.32 ms/token on long prompts (acceptance unchanged, GPU commit 0.34 ms/step). The draft step's `h_prev` stays on the draft device in `st.res`; a new kernel `q4_mtp_cat_launch` (unit-tested) assembles `cat` on device from the pinned `enorm(emb(tok))` row and `st.res`, and the fixed-shape draft block is recorded once per attention `nsp` as a SYCL command graph (`PF_Q4_MTP_CHAIN`, default 1; `PF_Q4_MTP_CHAIN_GRAPH`, default 1, capture failure falls back to direct device-input launches). The next cycle's residual is staged device-0 `b.res[j]` -> pinned -> device-1 `st.res` (0.33 -> 0.06 ms/cycle). The verify split head overlaps device 0's half with the device-1 hout copy (VTIME head 1.55 -> 1.45 ms) and the first greedy token uses `engine::fetch_greedy_argmax(0)` instead of the 993 KB `run_head` D2H. Same-map k=4 128-token cell 2592 -> 2158 ms (20.25 -> 16.86 ms/token; cycles 46; draft 7.77 -> 7.55, verify 32.20 -> 32.01, roll 0.30 -> 0.26, resid 0.33 -> 0.06 ms/cycle); 512 tokens k=4 13.75 ms/token vs plain 18.34 (1.33x), k=1/2/6/8 15.30/15.23/17.36/22.02. k=8 selftest passes (`PF_Q4_MTP_CACHE=0` too). Selftest k=4 first divergence stays idx19 near tie (margin 0.236 < 2; rows ok25/bad6 near-tie4 max|margin| 9.12, stream 26/32); chain=0/1 hashes identical on all prompts including 98/898 tokens; `test_kernel_units` (+`q4_mtp_cat_launch`), `test_q4exp_mtp_accept`, `test_dev_profile`/`test_model_profile`/`test_arch_ops` and the five mandatory 0.8B tests pass; no new device-profile fields. Only `q4_mtp_cat_launch` was added to the kernel library; full tables, rejected direct-chain/no-graph and nsp experiments and risks are in `docs/PERFORMANCE.md` round 3 and design 18 §12.

**MTP draft round 4 — grouped-int8 dense draft + cycle/precision fixes (2026-12-21):** the Q8_0 sidecar's dense weights (`wq/wk/wv/wo`, shared expert gate/up/down, HC down/up, `eh_proj`, `hc_head` down/up) are now uploaded as the grouped-int8 planes the shared `i8_grp_*` GEMV kernels read (`w8` row-major int8 + g-major f16 `wsc`; the Q8_0 bytes are copied losslessly and only the activation is quantized per 32-group as the trunk decode does; routed experts stay raw Q8_0). `PF_Q4_MTP_I8GEMV` (default 1; `=0` restores the old raw path and its stream). With the planes present: eh_proj is `moe_actq_launch` + `i8_grp_gemv_rows_multi_launch` (M=4 reads the weight rows once), q/k/v are one 3-segment fast launch, shared gate+up one 2-segment launch; `PF_Q4_MTP_ROUTER_FUSE` (default 1) passes the optional A770 router/shared group to `moe_router_launch` (router logits+quant+shared gate/up, selection+CSR+shared down in two launches); `PF_Q4_MTP_HC_FUSE` (default 1, 35B geometry only) fuses combine+norm+down+silu via `q4_hc_combine_down_launch` (ping-pong res/res2) and up+mix+inject via `q4_hc_up_mix_inject_launch`; prompt staging (`PF_Q4_MTP_COMMIT_PIPE`, default 1) ping-pongs pinned cat/step_info slots and drops the per-token `q.wait()` (29-token staging 11.7 -> 7.4-7.6 ms). Draft-cycle k=4 7.30-8.30 -> 6.57-7.71 ms (-7 to -10%), per-cycle 38.7-39.9 -> 38.0-39.3 ms; verify unchanged (31.0-31.3). **Graph seed race:** the cycle's residual H2D copy (`b.res[j]` -> pinned -> `st.res`) must be waited before the command-graph replay (`ev1.wait()` now in `q4_mtp_generate`, plus the pre-loop seed) - graph replay does not inherit the prior queue copy, so without the wait graph and direct launches diverged at a near tie after ~300 tokens (`400 tokens: ec225f...` vs direct `eca1b0...`; after the wait both `eca1b0...`, 512 both `b5e80c...`). Teacher-forced sidecar acceptance is unchanged (137/239 = 57.3% both at ctx 256; 462/543 85.1% vs 461/543 84.9% at ctx 560, same text); selftest k=4 32 tokens first diff idx22 margin 0.131 (<2), rows ok=30 bad=1 near-tie 1 (old ok=20 bad=11 near-tie 3 max 12.97); streams are identical through 128 tokens. **The 512-token greedy stream branches differently** (near tie, plain/verify pre-existing): old hash `e5f250b4...` mean_acc 2.50 vs new `b5e80ceb...` mean_acc 2.04, so on that branch 512 goes 12.28 -> 13.70 ms/token despite the faster cycle (39.93 -> 39.29 ms); the 128-token cell improves 2002.6 -> 1964.2 ms (cycles 1588 -> 1519, mean_acc 2.10 -> 2.25). Rejected: a new batched fast rows GEMV (`RB=32` SLM-activation tile, R=1/2/4 row reuse) was built and unit-tested bit-identical to rows_multi but measured slower on the verify head (`VHEAD gemm` 1.13 -> 1.25 ms at R=1 and 6.1 ms at R=2 register pressure) and neutral on draft eh; reverted, no new kernel. k=1/2/4/6/8 at 128 k=4 remains best; k=8 `PF_Q4_MTP_CACHE=0` ok; chain=0 / chain_graph=0 / HC_FUSE=0 / ROUTER_FUSE=0 / COMMIT_PIPE=0 / I8GEMV=0 fallbacks all sane; `ci/check_arch_boundaries.py` clean, `check_kernel_coverage.py` unchanged (only pre-existing stale `qsa_pool_store_launch` row). Full measurements in `docs/PERFORMANCE.md` round 4 draft.

**MTP draft round 4 memory/host (precision-neutral):** the verify/rollback buffers (per-token GDN snapshots `q4_verify_hist_`/`q4_verify_qsave_` plus the verify-head logits/staging) are now allocated lazily in `mtp_verify_ensure()` for the request's actual `k+1` rows instead of the compile-time `kMaxVerifyRows=9` ceiling, and grown on demand without evicting the cached weights/KV. Measured (`PF_Q4_MTP_TIME=1`, 2x A770, sidecar): persistent draft base 881.1 MiB device; k=4 verify buffers 328.1 MiB -> draft state **1209.2 MiB vs 1470.2 MiB** (-261.0 MiB, -17.8%; verify region 589.1 -> 328.1 MiB); k=8 stays 1470.2 MiB; a k=4 -> k=8 growth re-ensures in 5.8 ms in-process without reloading weights. Pinned verify host staging shrinks 72 -> 40 KiB at k=4. Streams are bit-identical (128 hash `a2466828d6e0942b`, 400 hash `eca1b0e1682031b6`), selftest/statecmp/k=8 unchanged, and draft/verify cycle times (6.57/31.04 ms) are unchanged. Host CPU: prompt staging commit is 0.33 -> 0.18 ms/step host (29-token staging 11.7 -> 7.4 ms), draft block graph nodes ~35 -> ~23 launches with the gemv descriptor copies removed; weight allocations 28 -> 42 (same bytes; grouped-int8 planes split per tensor).

**Round-3 verify routed gate/up + reduce (2026-12-20):** the MTP verify's 32 u4-banked layers launch the per-pair fused u4 gate/up kernel in the router's CSR pair order with the column block inner (`moe_u4_gateup_siluq_ord_launch`, `moe.vfy_gu_ord` A770 1, env `PF_Q4_VERIFY_GU_ORD`): each pair's 16 blocks still stream its 1.3 MiB plane contiguously while duplicate experts' pairs sit adjacent in the grid and share the L2 read (bit-identical per pair; isolated 0.134 -> 0.117 ms/layer, VBENCH within ±0.5 ms box noise). `moe_reduce_launch`'s `top_k == 8` path loads the eight rank rows up front in the same accumulation order. Rejected with numbers in `docs/PERFORMANCE.md` round 3: grouped-by-expert u4 gate/up (WG imbalance, 0.119 vs 0.1165), column-block-outer order (plane scatter), down M=3 HLOAD (0.085 vs 0.066 ms/layer), GDN pre C=1 (0.104 vs 0.093), GDN pre/recur prefetch (slower), recur float4 lanes (0.080 vs 0.051), ssm_out split-K/unroll/double-buffer/RB<32 (all slower).  Selftest/statecmp identical (idx19 margin 0.401, stream 19/32).

**Verify router CSR (round 15, 2026-12-20):** `moe_csr_build_launch` now does a parallel warp/SLM prefix scan and active compaction when `n_expert <= 256` (serial fallback above), keeping `off`/`active`/pair outputs bit-identical; the old `tid == 0` loop was 35.2 us/call (~1.4 ms per 40-layer verify forward).  A/B `PF_Q4_MTP_VBENCH=5,50`: 30.44 -> 29.43 ms/forward (-1.01 ms, three interleaved pairs); k=4 128-token `bench_mtp2`: 17.98 -> 15.86 ms/token (mean_acc 2.31, cycles 39, verify 32.08 -> 31.02); selftest first divergence idx19 margin 0.263 (<2), statecmp unchanged.  Rejected: HC down 1024-thread two-column (forward 30.42 -> 30.73 ms; warmed probe neutral), shared down+gate fusion (repeats gate dot per WG, 30.4 -> 32.5-33.7 ms), shared gate/up NC8 (neutral), HC combine WG512/256 (slower), router logits EB tilings (GEMV 31.4 us beats EB1/2/4/8/16).  See `docs/PERFORMANCE.md` Round 15.

**Long context (16k/64k/128k) prefill** is now device-selector QSA: 16k/64k **682/651** tok/s (f16) and 128k **479** tok/s (i8), map `0-16/17-39` (the earlier 639/603/438.6 was the i8/other-map cell).  128k requires i8 KV (f16 OOMs) and auto-stages one per-device f16 pool at >80k (`PF_QSA_PF_STAGED`); the original device path was f16-only so i8 fell back to the host selector there (super-linear).  Decode tg at depth is MoE-bound (~21/16 tok/s at 16k/64k), not QSA.

**KV precision auto-scales with context** (`model_profile::policy.kv_i8_above`/`kv_i4_above`, explicit `--kv-type` still wins): qwen4exp f16 ≤64k, i8 >64k (128k), i4 >256k (1M). Replaces manual --kv-type for long ctx.

**1M context** runs on the exact per-token KV (i4 above 256k by the profile's auto tier, `kv_cap_mb 6144`): measured on 2x A770, one slot, a full 1,032,505-token prefill completes at 106.6 tok/s average (2.6 h), a 301k prompt at 222 tok/s, a 98k one at 381.  The **device decode selector** runs at/above `policy.qsa_sel_dev_depth` (qwen4exp 16384; `PF_QSA_SEL_DEV_DEPTH` overrides) and the parallel exact top-k (`PF_QSA_TOPK_PAR`, default on) keeps the selector from being a single-work-group wall; an *approximate* hierarchical score is the next step for very long decode, not a smaller KV.  The pooled main K/V (`PF_QSA_POOL`) is gone: keeping one main K/V per 8 tokens lost the request itself at depth (an 18k prompt with a long system prompt and tools kept 0-2 of 7 request facts against 6 of 7 with the exact KV, and the llama.cpp reference keeps 6 of 7 too) - QSA selects pools of *indexer* keys and then attends their whole cells with the full per-token K/V.  A stale sycl-infer serve holding the cards is the silent OOM/DEVICE_LOST cause - free it first.

**Placement**: dense trunk + per-expert LRU bank on the GPUs; PLE and non-resident experts in host RAM. `--moe-vram-mb` is a **ceiling, not a guarantee**: the KV pool/activation sets are already allocated when the bank is sized, so `q4_alloc_banks` clamps each card to what is actually free (a 14000 target on this 2x16GB box fits ~13.2 GiB / 81 slots/layer at the minimum card; a 17500 target lands on the same fit instead of faulting the first upload; `PF_Q4_BANK_CLAMP=0` restores the unclamped budget for an A/B). The bank is per device (`PF_Q4_PERDEV_R`, default on).  Link-aware expert-slot tilt (default on for a host-resident bank whose expert bytes exceed total GPU memory, `--no-expert-link-skew` disables): startup measures each GPU's pinned H2D rate and gives the slower link fewer layers / more expert slots per layer in the auto map (measured 17/31 vs 24/24 on the x16+x4-equivalent A770 box; `src/device/h2d_probe.cpp`, design 18 §6.3).  The sysfs link width is x1/2.5 GT/s while idle and is not used as the fact.  Expert uploads use a 32-slot pinned ring; the 69.8 GiB pinned source is filled with parallel `pread` (8 workers, 10.49 GB/s warm) and `PF_Q4_KEEPCACHE` keeps the page cache. Startup is 28 s warm / 109 s cold, peak RSS 5.8 GiB. Prefill is two-pass (a 512-token chunk selects up to 328 experts against R=111); the next batch's uploads are prefetched. `moe_reduce_launch` accumulates, so the banked branch must zero `b.block`. qwen4exp's own prefix-cache checkpoint adds PLE history and QSA pool/ring state; it resumes at q4 chunk boundaries.

**Measured (2x A770, recommended config)**: warm 3660-token prefill 65.4 s (55.9 tok/s), decode 88.2 ms/token at depth 512, 110.2 at 3.6k, 119.7 at 14.6k. `--q4-tail-skip` defaults to 0 (exact); N=7 measures 86.9 ms with a measured near-tie quality gate. 2-row batched decode is correct but 0.85x; MTP is a **no-go** for this 104 GiB model (`test_q4_verify` n=1/3/5 = 257/416/497 ms against kill lines 190/230) - the 35B variant uses the separate `spec.mtp_owned` path (~1.47x, above). QSA is implemented (host selector, device/paged KV gather; device indexer on by default); at `--ctx 2048` QSA is off entirely.

**Cooperative HC sublayer (round-12, A770 default on):** the three HC
launches per sublayer (`combine+norm+quant` 4 WGs, `down+silu` 32 WGs,
`up+mix+inject` 130 x 512) are fused into one persistent 32 x 1024 grid with
device-scope grid barriers after phase A and phase B (`q4_hc_sublayer_coop_launch`,
`shape.hc_coop_wgs=32`, `decode.hc_coop`/`hc_coop_combine`; `PF_Q4_HC_COOP`,
`PF_Q4_HC_COOP_COMBINE`, `PF_Q4_HC_COOP_WGS`).  77 of 80 sublayers use the
cooperative kernel (the 3 sequence/PLE/device-boundary sublayers stay on the
old path); HC launches fall from 240 to ~86/token and the result is
bit-identical (hashes unchanged), but time is neutral: d512 direct 17.9/18.0
vs 17.9/18.0, graph 17.5/17.8 vs 17.4/17.8; d1024 direct 17.9/18.2 vs
18.1/18.2, graph 17.5/18.1 vs 17.6/18.2 (old vs new best/mean).  The grid requires all 32 1024-thread WGs
co-resident (A770 only; unknown/other profiles zero it; `PF_Q4_FUSE_HCD`,
`HC_PREQ=0`, other fuse flags off, CPU and prefill fall back).  Phase C keeps
inject on two WGs (16 warps each, WG-local `red` reduce, no trailing grid
barrier) and the mix on the other visible warps with a conflict-free
`sw_s[lane][cl]` stride 70; one inject warp per WG was 1.2-3 ms slower
because the cold FP32 inject stream became a one-warp-per-core tail.  The
barrier slot is one per (layer, sublayer) with count[0]/gen[32] on separate
lines, zeroed once in `q4_alloc`; count returns to 0 and generation is
monotonic so graph replay and repeated launches are safe without host work
(`test_q4_graph` max|diff|=0 8/8).  Do not read the round-11/12 "launch
savings" as a device win: the two shipped grid barriers (the lab empty
3-barrier kernel cost +4.4 us) and the persistent-grid one-channel-per-warp
loop cost cancel it; direct is neutral because host launch submission is
saved.  Full numbers, rejects
(du-only, spread inject, GRF128, ILP2) and tests are in
`docs/PERFORMANCE.md` §18.

**Bring-up defects that fail silently**: Q5_1 nibbles are interleaved halves (`qs[i%16] >> 4*(i/16)`), not consecutive pairs; K=320 (HC up) and K=640 (shared down) overflow the generic 256-superblock GEMV; `ple_conv1d` is `[kernel][channel]`; the mode-1 prefill tail must take the head from the last token; the host activation quantizer rounds its stored scale to f16.

**Qwen4-35B-A3B is the same `qwen4exp` architecture in a 35B file** (2 shards, 40 trunk layers + a bundled `blk.40.nextn.*` block, `n_embd` 2048, 16/2 heads x 256, HC 4 streams / low_rank **256**, 256 experts top-8).  Three file-format differences from the 104 GiB model and how they load: (1) **merged tensors** — `attn_qkv_gate` (qkv|z), `ssm_beta_alpha` (beta|alpha), `hc_*_down_inject` (down|inject) are one row-concatenation each; `bind_tensor_rows` binds the halves as interior-view `wt` slices (contiguous rows, so `weight_store::ptr` and the multi-device map resolve them; the teardown free skips them via `weight_map_aliases_`). (2) **bundled NextN** — `n_layer = block_count - nextn_predict_layers` (41 - 1 = 40); the draft block is bound separately when `PF_Q4_MTP_DRAFT=1` (the `--mtp` path, `spec.mtp_owned`; see the MTP paragraph above), not as a 41st trunk layer. (3) `tokenizer.ggml.pre = "qwen4"` = the QWEN35 pre-type plus `ignore_merges`.  Expert types are per layer: gate/up IQ4_XS (layers 0-7), Q4_K (8-31), Q5_K (32-39); down Q5_1/Q8_0, Q5_K, Q6_K.  **IQ4_XS (23) IS a grouped-dp4a layout now** but only through its own path: the values are the SIGNED `kvalues_iq4nl` codebook, so `moe_dp4a_w<23>` returns four signed int8 and the inner dot uses `dp4a_s8s8` with `dmin=0` and the per-32-group `d*(ls-32)` scale.  Before that path existed the 8 IQ4_XS layers took the fp32-lane `moe_gate_up_launch` fallback, which was **329 ms of a 512-token prefill's 746 ms of expert time**; the dp4a path is 64 ms and pinned by `test_kernel_units_moe2` (`moe_grp_gate_up_launch IQ4_XS`).  `PF_Q4_BANK_Q5K` banks the Q5_K gate/up layers and is now default-on (`=0` reverts; without it the 8 Q5_K layers (32-39) run the host expert path and a 1024-token prefill drops to 71 tok/s vs 856).  **The one silent regression to know: if `q4_alloc_banks`'s `bankable` predicate rejects this file's expert types (IQ4_XS(23)/Q4_K(12) gate-up with Q5_K(13)/Q6_K(14) down, Q5_K gate-up with Q6_K down), NO layer banks and the decode silently falls to the host-expert path at ~219 ms/step - 3x slower.  The `[q4] hot expert bank: N slots/layer` line is the only evidence; keep that predicate in step with the forward's `gate_ok`.**  **Measured 2x A770, `--moe-vram-mb 22000` (full residency) + `PF_Q4_BANK_Q5K=1` + `--engram-ram-mb 20000`, f16 KV (this model's default): decode 40 ms/step @512 depth, 43 @4k, 45 @16k (qwen35moe 22/23/24); prefill 897 tok/s @512, 1006 @1k, 985 @2k warm (qwen35moe 1010/1860/1939 warm).  The PLE projections run on the device in a prefill by default (`PF_Q4_PLEGPU_PF`) and the Q4_K gate/up layers repack into a fused u4 bank (`PF_Q4_U4BANK`, 5.2x on the grouped expert GEMM) and the Q5_K down uses the tiled GEMM (`PF_Q4_TILED_DN`) and the BF16 PLE takes the int8 store (`rep.dense_bf16_int8`), 44 -> 897 @512.**  **The depth curve is flat only with f16 KV.**  The shared default (i8) decayed badly (prefill 457 -> 182 -> 104, decode 37 -> 64 -> 71 ms) because the ungraphed per-layer attention dequantizes i8 KV per key at every step; the row declares `prefer_f16_kv` and the engine honours it unless the user passed `--kv-type`.  Making it correct required a **decode-attention nsp fix**: the split count is the fp accumulation order, so a decode step with `dec_splits` (~120) diverged from a one-token prefill (nsp=1) at the near-tie boundary (prompt 512, decode 938 vs prefill 856, margin 2.24); decode now uses nsp=1 (perf-neutral at 4k) and `test_decode_vs_prefill` passes 8/8 on both f16 and i8.  The five changes that got here, each measured (full detail in `docs/PERFORMANCE.md` §5): (1) the bankable/gate_ok predicates must accept this file's expert types or it silently runs the host-expert path at 219 ms/step and 44 tok/s prefill; (2) Q5_K gate/up must bank in **prefill** too, not just decode - the old `mode==0` gate ran a CPU expert path for 8 layers in prefill (~250 ms/token), and removing it took prefill 62 -> 371 tok/s; (3) at full residency the bank uses a **static identity slot map** (`PF_Q4_FULLRES`, default on) uploaded once, so prefill/decode skip the per-chunk expert re-upload (7 GB/chunk, `enq` 2.4 s + `dma` 1.4 s) and the per-layer ids D2H; (4) the HC `down`/`up` dense linears go to the oneDNN int8 store (`arch_layer::visit_dense_wts`) and the HC `up` routes through `gemv()` at M>1 **only when `hc_low_rank % 256 == 0`** - a 512 prefill's HC time 1968 -> 155 ms on K=256, while K=320 (the 104 GiB file) stays on `q4_up_gemv_launch`, because `gemv()` falls through to a raw per-segment GEMV at M>1 that **silently corrupts the whole forward** on K=320 (garbage text, greedy and sampled alike; found by re-running the 104 GiB file after the change - the 35B gate suite is blind to it); (5) the IQ4_XS grouped dp4a above.  The `q4_up_gemv_launch` Q8_0 warp-per-column rewrite (HC up + inject) took the decode 69 -> 45 ms earlier.  **Roofline**: decode reads 3.59 GB/token (1.79/card) vs a 220 GB/s measured read - ~6-8 ms floor, so 40 ms is ~5x, and it is launch-bound (un-graphed, ~800 kernels/token), not bandwidth-bound; prefill expert GEMM reads the 20.7 GB expert set at ~43 GB/s (2x below the card) because the raw Q4_K grouped-dp4a reads 32 B per 8-lane group.  qwen35moe wins both because it keeps a **u4** expert bank (half the bytes, wide loads) driven by `moe_grp_u4_launch`, has no HC/PLE/QSA, and replays a decode graph.  Closing the rest needs a u4 prefill GEMM over the bank and a cellable decode graph.  With f16 KV the prefill now falls only gently with depth (457 -> 311 tok/s), not the i8 cliff.  Measured detail and the correctness gates (test_forward, test_decode_vs_prefill 8/8, test_sched, IQ4_XS in test_moe_kernels) are in `docs/PERFORMANCE.md` §5.  `test_gpu_vs_ref` does not apply — `cpu_ref` has no HC/PLE/QSA forward, the same as the 104 GiB model.

**The u4 gate/up bank is capacity-gated, and the 104 GiB model cannot hold it on 2x16GB.**  The fused u4 store is a *device* allocation (oneDNN registers a stable per-expert address), so `setup_moe_u4_bank` measures the whole-set bytes and skips it when it does not fit beside the KV pool, printing `[moe] u4 gate/up bank (dev N): needs X MiB, only Y MiB free ... - keeping the raw routed experts`.  The 35B packs (~5.4 + 4.8 GiB); the 104 GiB keeps the raw experts (correct, just not accelerated).  This is deliberately **not** a profile size tier: fit depends on card count and the KV pool (the same file packs on a box with more per-device memory), so the engine decides per device and the profile only declares the capability.  The per-expert hot bank is clamped to free memory the same way (`[q4] hot bank dev N: ... clamping`, `PF_Q4_BANK_CLAMP=0` disables), so `--moe-vram-mb` is a ceiling rather than an over-commit that faults the first upload.  The device PLE epilogue (`PF_Q4_PLE_DEV`) is numerically a near-tie vs the host path: confident prompts match, but a raw continuation's first-token EOS/`---`/`The` tie can flip to EOS and emit nothing (chat prompts are unaffected) - `PF_Q4_PLE_DEV=0` restores the host epilogue.  **On-demand u4 (`PF_Q4_U4_STAGE=1`, experimental, default off)** skips the full-resident bank and packs raw gate/up into a device u4 **slot** bank during the H2D: the CPU packs into the existing staging ring and only the packed bytes cross PCIe, and the prefill grouped-u4 kernel takes a nullable `slot_map` (the decode u4 GEMV already did) to address slots instead of expert ids.  It is *bit-identical* to the full-resident u4 bank on the 35B (32 tokens), but on the 104 GiB it is a different accumulation order from the raw dp4a path (a distinct kernel), and greedy can branch or degenerate there, so it is not a default and needs the 104-GiB margin oracle before it can be trusted.  It is the path that pays off on a faster PCIe link: the fused u4 plane is ~11% *larger* than the raw Q4_K gate/up, so on today's ~5-10 GB/s/card it is ~3.3x slower prefill (12.5 vs 41 tok/s at 373 tokens).

See design 18 for the full measurement log and the long dead-end list (host-spill split, whole-layer bank, full host mirror, frozen CPU misses, native 4-bit expert bank, Q5_1 panel repack — all measured and rejected).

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
`PF_Q4_HCDN_DIST` (default `decode.hcdn_dist`: 1 A770, 0 other cards; distributed exact HC-down finalize with the `[N][NG]` scale transpose; `=0` restores the one-warp finalize), `PF_Q4_HC_COOP` / `PF_Q4_HC_COOP_COMBINE` / `PF_Q4_HC_COOP_WGS` (default `decode.hc_coop`/`decode.hc_coop_combine`/`shape.hc_coop_wgs`: 1/1/32 A770, 0/0/0 others & unknown; the 32x1024 cooperative HC sublayer kernel; `COMBINE=0` only fuses down+up+mix+inject; WGS !=32 falls back), `PF_EMBED_PERSIST` (default `decode.embed_persist`=1; persistent-grid embed_launch, `=0` old max grid), `PF_EMBED_WGS` (default `shape.embed_wgs`, persistent embed grid work-groups x 256 threads), `PF_CPU_ISA` (`scalar|avx2|avx512|avxvnni`), `PF_CPU_THREADS`, `PF_DP4A` / `PF_DP4A_DEC` (default on), `PF_W4` / `PF_K5` / `PF_CB4` (native stores, default on; `PF_W4_K5` and `PF_W4_ALL` are lossy and off), `PF_W4_GROUP` (32/64/128; 64/128 flip near-ties), `PF_HEAD_U4` (default off when the profile-declared two-GPU int8 head split is available, on otherwise; explicit `0/1` wins), `PF_GEMM_DNNL`, `PF_ATTN_XMX` (default on above 2048 keys), `PF_ATTN_XMX_MIN` (2048), `PF_ATTN_SPLIT_KEYS` (512), `PF_DEC_SPLIT` (from device profile; 160 on a 512-EU A770 for 27B's 24 heads — past 8 warps/EU the time steps up), `PF_DEC_GROUP`, `PF_ATTN_STREAM=1` (data race), `PF_QUEUE_PROF` (off by default on 2026.2), `PF_GDN_COLS` / `_WG` / `_VEC` / `_FUSE` (default fused mode 2; float4 only when `n_real < 2`), `PF_NAT` (0 disables `nat_gemm`), `PF_GREEDY_DEV_ARGMAX` (default on; `=0` keeps the host argmax; the device path reuses `mtp_argmax_launch` with a separate `d_greedy_argmax_` scratch and is gated to pure greedy — guided/penalties/bias/logprobs fall back), `PF_Q4_GUQ_WG` (`512|1024`, default from device profile `moe.gu_siluq_wg`: A770 1024, Iris Xe/Arc 140V 512; fused decode gate/up+silu+quant work-group width, falls back to 512 when maxWG<1024; bit-exact), `PF_Q4_HCDN_ROWS` (default 1; verify multi-row HC-down kernel), `PF_Q4_PLE_VERIFY` (default 1; verify uses the device PLE epilogue; 0 restores host), `PF_Q4_MTP_ATTN_NSP` (0 = depth-scheduled verify attention splits with floor 4, one per 32 keys; >0 pins), `PF_NAT_BIG_ALL` (default on; `=0` restores the old path; extends `nat_gemm_big` to k5/cb4 at `M > 13`, removing the oneDNN `jit:gemm:any` fallback behind the 27B 8→16 cliff; k5 rel ~4.3e-4, cb4 ~7e-8 against fp32 at M=16, within the 2e-3 kernel tolerance).
`PF_Q4_GDN_MEGA` (bit-exact 35B-geometry GDN decode mega-kernel, 3 launches -> 1 via a resident device-wide barrier; default off, profile `decode.gdn_mega`; `PF_Q4_GDN_MEGA_MODE=2` keeps stage A separate, `PF_Q4_GDN_MEGA_WGS=64|128|129` selects the grid; 64 tested safe; the A770 resident ceiling is ~128 WGs and more deadlocks the barrier, docs/PERFORMANCE.md §17).

**Prefix cache / server**
`PF_PREFIX_CACHE` (on), `PF_PC_STATES` (8), `PF_PC_VRAM_MB` (`PF_PC_MEM_MB` alias), `PF_PC_RAM_MB` (512), `PF_PC_DIR`, `PF_PC_DISK_MB` (1024), `PF_MM_URL_FETCH` (off), `PF_MM_URL_ALLOW_PRIVATE` (off), `PF_AV_FFMPEG` (`ffmpeg`), `PF_YARN` / `PF_YARN_FACTOR` / `_ORIG_CTX` / `_BETA_FAST` / `_BETA_SLOW` / `_ATTN_FACTOR`.

**Speculative quality**: `PF_SPEC_MARGIN=1` records the target's own top1-top2 gap at every emitted token (`engine::spec_margins`) so the near-tie oracle can judge a speculative run.  It is a diagnostic: the plain path already holds the row on the host, but a speculative path has to download the verify's rows, so the recording costs a host copy per cycle.

**ONNX path**
`PF_ONNX_CONV_DNNL` (1 = second sighting of a key and `N >= 8`; 0 = SYCL always), `PF_ONNX_DNNL=0`, `PF_ONNX_MATMUL1X1=0`, `PF_ONNX_MM_DNNL_MIN`, `PF_ONNX_DNNL_BF16=1` (A/B, not default). Stream ordering: `conv_dnnl.cpp` waits the queue before `execute` and the stream after it; `exec.cpp` waits the queue per operator when oneDNN is enabled plus once before readback. `SI_ONNX_NO_OPBARRIER=1` removes that wait, `SI_ONNX_OPBARRIER_ALL=1` forces it with oneDNN off, `SI_ONNX_END_WAIT=1` adds an end-of-call wait — all A/Bs. Skipping them produced all-NaN logits in the recogniser.

**NPU device** (no `PF_*` knob): `device: "npu"` in a model's config, `--model id=path:npu`, or `syi_onnx_create(..., "npu", ...)` selects the independent Level Zero graph path; `"map:<file>"` routes each ONNX basename to a device. Static shapes: `PF_NPU_STATIC_DIMS`, `PF_NPU_INPUT_SHAPES`, `PF_NPU_IR_FILE`; `PF_NPU_BUILD_FLAGS`, `PF_NPU_DBG`, `PF_NPU_IRDBG`, `PF_NPU_SHAPE_MAP`, `PF_NPU_NO_BN_FOLD`, `PF_NPU_NO_BN_BIAS`, `PF_NPU_PAD_ZERO`, `PF_NPU_STRIDED`, `PF_NPU_SLICE_SAFE` are development switches. No OpenVINO is linked.

**MoE experts**
`PF_MOE_RESIDENT`, `PF_MOE_VRAM_MB`, `PF_MOE_RAM_MB`, `PF_MOE_DP4A` / `_DEC` (default from profile, on), `PF_MOE_CFG` / `_DOWN` / `_DEC` (tile case; `_DEC` 0 = auto: M=1 single decode, M=2 batched), `PF_MOE_CFG_DEC_MULTI` (multi-pair decode tile: 62 = two-row HLOAD, default on A770/inherited; 59 forces legacy M=2), `PF_Q4_GUQ5_HLOAD` (Q5_K gate/up FUSE=2 superblock hoist, default on), `PF_MOE_FLAT` / `_DEC`, `PF_MOE_PERSIST` (exact but 3% slower — off), `PF_MOE_NPB` (6-7% then occupancy loss), `PF_MOE_SB128` (grouped dp4a reads a whole 128 B Q4_K superblock per 8-lane slice on a decode; off by default, `test_moe_grp_sb128` is the oracle — a memory/startup win, not a speed one), `PF_MOE_HIST`, `PF_MOE_REFDUMP_ALL` (layer-0-only dumps are a verifier that agrees with the bug). `PF_MOE_BANK_AUTO` / `_RESERVE_MB` / `_DOWN_I8` / `_U4BANK` (Arc 140V governor).

**Diagnostics**
`PF_Q4_ROUTER_FUSE` (default `decode.router_fuse`: A770 on, Iris Xe/Arc 140V off; qwen4exp decode router+shared two-launch fusion, 596->554 launches/token, bit-exact), `PF_Q4_PLE_FUSE` (default `decode.ple_fuse`, A770 on; n_tok==1 PLE gate+norm+conv one-launch fusion, bit-exact), `PF_Q4_PLE_GEMV_WGS` (default `decode.ple_gemv_wgs`, A770 512, others 0; persistent BF16 PLE projection grid, 0=old grid), `PF_Q4_MTP_K` (qwen4exp phase-2 MTP draft count; default from `model_profile::policy.mtp_k` = 4, CLI `--mtp N` overrides), `PF_Q4_VFY_SHARED_GU_NC` / `PF_Q4_VFY_SHARED_DN_NC` (MTP-verify shared gate/up and down columns per WG; profile `shape.vfy_shared_*_nc`, A770 4/32, 0 disables; raw atoi so 0 really disables), `PF_Q4_VFY_HC_UP` (default `decode.vfy_hc_up`, A770 1; MTP-verify fused HC up+mix+inject and prequantized combine+norm+quant), `PF_Q4_VERIFY_SG` (default `decode.verify_sg`: A770 16, Iris Xe/Arc 140V/unknown 8; MTP-verify grouped-int8 GEMV subgroup width SG=8|16, bit-identical to SG=8), `PF_Q4_MTP_GPU_DEV` (device the draft block runs on, default 1), `PF_Q4_MTP_HEAD_BATCH` / `PF_Q4_MTP_HEAD_SPLIT` / `PF_Q4_MTP_ARGMAX_BATCH` (all default on: batched rows_multi verify LM head, split across the two GPUs' head halves when the decode head split is ready, and one M-row argmax + D2H per verify; `=0` restores the old per-row/per-call path for A/B), `PF_Q4_NOQSA` (force dense attention; qwen4exp MTP runs dense by default because the verify rolls the recurrent state back per token and has no indexer QSA state to unwind; `PF_Q4_MTP_QSA=1` opts back in), and the MTP diagnostics `PF_Q4_MTP_TIME`, `PF_Q4_MTP_PROGRESS`, `PF_Q4_MTP_DBG`, `PF_Q4_MTP_DBG2`, `PF_Q4_MTP_GPU_DBG`, `PF_Q4_MTP_TRACE`.

`PF_Q4_ROUTER_FUSE` (default `decode.router_fuse`: A770 on, Iris Xe/Arc 140V off; qwen4exp decode router+shared two-launch fusion, 596->554 launches/token, bit-exact), `PF_Q4_PLE_FUSE` (default `decode.ple_fuse`, A770 on; n_tok==1 PLE gate+norm+conv one-launch fusion, bit-exact), `PF_Q4_PLE_GEMV_WGS` (default `decode.ple_gemv_wgs`, A770 512, others 0; persistent BF16 PLE projection grid, 0=old grid), `PF_Q4_MTP_K` (qwen4exp phase-2 MTP draft count; default from `model_profile::policy.mtp_k` = 4, CLI `--mtp N` overrides), `PF_Q4_VFY_SHARED_GU_NC` / `PF_Q4_VFY_SHARED_DN_NC` (MTP-verify shared gate/up and down columns per WG; profile `shape.vfy_shared_*_nc`, A770 8/32, 0 disables; raw atoi so 0 really disables), `PF_Q4_VFY_HC_UP` (default `decode.vfy_hc_up`, A770 1; MTP-verify fused HC up+mix+inject and prequantized combine+norm+quant), `PF_Q4_MTP_GPU_DEV` (device the draft block runs on, default 1), `PF_Q4_MTP_HEAD_BATCH` / `PF_Q4_MTP_HEAD_SPLIT` / `PF_Q4_MTP_ARGMAX_BATCH` (all default on: batched rows_multi verify LM head, split across the two GPUs' head halves when the decode head split is ready, and one M-row argmax + D2H per verify; `=0` restores the old per-row/per-call path for A/B), `PF_Q4_NOQSA` (force dense attention; qwen4exp MTP runs dense by default because the verify rolls the recurrent state back per token and has no indexer QSA state to unwind; `PF_Q4_MTP_QSA=1` opts back in), and the MTP diagnostics `PF_Q4_MTP_TIME`, `PF_Q4_MTP_PROGRESS`, `PF_Q4_MTP_DBG`, `PF_Q4_MTP_DBG2`, `PF_Q4_MTP_GPU_DBG`, `PF_Q4_MTP_TRACE`.
`PF_Q4_MTP_CACHE` (default 1; cache the sidecar draft GPU state across `generate_spec` calls), `PF_Q4_MTP_Q8MOE` (default 1; Q8_0 draft experts via quantized activation + native-block dp4a; `=0` old float path), `PF_Q4_MTP_EH_FUSE` (default 1; four `eh_proj` segments in one `gemv_group` launch), `PF_Q4_MTP_GPU_PROF` (per-draft-step phase timing with boundaries waited).
`PF_Q4_MTP_SELFTEST` (same-state plain reference: runs the verify, rolls back, then compares the emitted stream and per-step target margins), `PF_Q4_MTP_FORCE_REJECT` (force j=0, for the full-reject identity proof), `PF_Q4_MTP_STATECMP` (component-wise GDN/conv/PLE diff of the rollback vs a plain decode), `PF_Q4_MTP_CHUNKED_PREFILL` (rebuild the draft prefix from mode-2 chunks instead of the validated token-by-token decode), `PF_Q4_MTP_VTIME` (per-verify phase split: snapshot / mode-2 forward / head; `=2` adds waits for the `VHEAD hc/gemm/argmax` split), `PF_Q4_MTP_VBENCH=n,R` (run the mode-2 verify forward R times in isolation and exit, for the n=1..4 scaling curve).
`PF_Q4_VERIFY_RTQ` (default on; the verify's multi-token router logits GEMV also quantizes all token rows in the same launch — exact `moe_actq_launch` arithmetic — so `forward` skips the separate `quant_x()`; `=0` restores it; the multi-token logits grid is expert-major `e*n_tok+t`, bit-identical, ~15% faster isolated), `PF_GUIDED_DEBUG`, `PF_MODEL_INFO`, `PF_MEM_REPORT` (deterministic own accounting; the driver's `free_memory` is not an oracle), `PF_NOGRAPH`, `PF_PROF`, `PF_HOSTPROF` (host submission cost without device waits), `PF_TIME`, `PF_QUEUE_PROF`, `PF_DUMP_LAYERS` (a round trip *inside* the forward that can supply a missing sync), `PF_DUMP_PROMPT`, `PF_DUMP_GEN`, `PF_DUMP_KV`, `PF_DUMP_DEC_LOGITS` (tests only), `PF_PF_PROGRESS` (default on; the `[prefill] <done>/<n> tokens (<pct>%) <rate> tok/s` stderr line per chunk, throttled to ~32 checkpoints per prompt; prompts under 64 tokens stay silent, `=0` silences it for a clean benchmark stream), `PF_Q4_PLE_DONTNEED` (default on when `--engram-ram-mb 0`; `MADV_DONTNEED`s each gathered engram row's page so the PLE table stays on SSD and does not evict the weights on a shared-memory iGPU; `=0` keeps the page cache), `PF_Q4_FREE_FILLED` (default on; after the prefill fills a full-residency expert bank, `MADV_DONTNEED`s that layer's expert mmap pages so host+device are not doubled on a shared-memory iGPU; only with `PF_Q4_PIN_SRC=0` and `PF_Q4_KEEPCACHE=0`, and `PF_Q4_STREAM_SRC` (default on; during the expert-bank fill, `MADV_DONTNEED`s each GGUF-mmap source page right after it is staged into the pinned ring, so a full-residency fill on a shared-memory iGPU never holds the source and the device copy at once; `=0` disables). The many `PF_MTP_*`, `PF_DFLASH_*`, `PF_Q4_*`, `PF_QSA_*` switches are A/Bs and dumps named in the subsystem docs above; `PF_Q4_TAIL_SKIP` defaults to 0, `PF_QSA_DEVATTN`/`_IDX_DEV`/`_EARLY`/`_PF_DEV` are on, `PF_QSA_PF_SEL_DEV` (device sparse-prefill selector; measured 8k/16k/64k prefill 616/575/546 vt 1021/516/465/410 host, decode unchanged) is on, `PF_QSA_PF_SYNC` (serialised per-phase diagnostic, never for a throughput number) is off, `PF_QSA_SEL_DEV` (device decode selector: unset = host below `policy.qsa_sel_dev_depth` [qwen4exp 16384] and device at/above, `=1` forces device everywhere, `=0` host everywhere) auto-switches at 16k (device 3.0/5.6/16.2/10.8 ms/token faster at 16k/32k/64k/128k, 0.8 ms slower at 4k), and `PF_QSA_TOPK_PAR` (default 1) selects the multi-work-group exact radix select for that selector; `=0` restores the single-work-group form (same cutoff, same `sel`/`pools`, both byte-identical; the parallel form removes the O(depth)-on-one-Xe-core wall at 1M). Older kernel-variant A/Bs still read: `PF_MOE_GRP_BN` (grouped-u4 gate/up output tile; `moe.grp_bn` = 64 on A770 beats 128), `PF_MOE_TILED_BM` (pin the tiled GEMM's BM to 8/32/64; 0 = auto `tiled_bm`), `PF_MOE_TILED_GU` (default on: Q5_K gate/up through the tiled BM-row GEMM; `=0` raw grouped), and the decode GEMV A/Bs `PF_Q4_DEC_NATIVE`/`PF_Q4_VT_GEMV` (measured neutral here).

## Measured results and dead ends

A throughput number belongs in `docs/PERFORMANCE.md`, not only here. When a change moves a number: update that table with model/layer split/KV type/harness/command/date; update this file only if the *shape* changed; fix every quote of the old number in the same change.

**Round-11 occupancy scope result (2x A770, AOT, qwen4exp 35B, depth512/1024, graph+direct, hashes unchanged):** the fused u4/cb4 decode gate/up kernel was half-occupied on the A770's 4096-warp model — 128 work-groups x 512 threads = 2048 warps (16 warps/WG, 2 channels/warp, 4 row passes/warp) for the 35B's K=2048, n_ff=512 tile. A 1024-thread form (32 warps, one channel/warp, gate then up, same 64-row tile/SLM metadata/quant epilogue, same per-row loop and reduction) doubles it to 4096 warps and halves the serial row chain: bit-exact (`test_kernel_units_moe2` both widths), graph depth512 18.0/18.3 -> 17.6/18.0, depth1024 18.0/18.7 -> 17.7/18.1, direct depth512 18.3/18.4 -> 18.0/18.2, depth1024 18.6/18.8 -> 18.2/18.5 ms/tok (`docs/PERFORMANCE.md` §17). It lives in `device_profile::moe.gu_siluq_wg` (A770 1024, Iris Xe/Arc 140V 512; `PF_Q4_GUQ_WG`). The rest of the scope is already at its structural occupancy/bandwidth limit: down-tail Q5_K/Q6_K is 512 WGs x 256 = 4096 warps; shared-down dn16 is lane-split exact (2048 warps, 2.6% lane-split gain, launch/floor bound); LM head split halves are ~254 MB in 0.75-0.8 ms (~339 GB/s of 376 measured peak); router logits is 256 x 1-warp (6%) and its bit-exact chain cannot be split, so packed BF16 rows (1 MB/layer, 40/40 layers valid for e>0, verified bit-identical) ran **+0.4 ms slower** from the bf16->f32 shift and 2-byte lane loads — rejected. Also neutral/rejected: fused gate/up ILP2 preloading both groups (+0.7 ms, registers), PLE gate/norm WG512/1024 (neutral), PLE x-SLM (neutral), LM-head persistent GEMV cap (neutral), shared-down FFN-tail fusion `PF_Q4_FUSE_SHDN=1` (mean neutral), and PLE transposed-superblock layout (setup 40 MB single copy `DEVICE_LOST`, dropped). `embed_launch` now takes an optional exact `max_rows` (qwen4exp passes `n_tok`: decode 8 WGs instead of 8192; prefill exact; `0` keeps the fixed graph-safe grid); neutral in time, bit-identical streams, ships as work removal.

**Round-12 router/shared + PLE launch audit (2x A770, AOT, qwen4exp 35B, depth512/1024 direct+graph, hashes unchanged `d9dad41601e82183` / `0d2b24dad5e83d3f`):** UR tracing on merged round-11 measured 596 launches/token (scope: 3/layer router+shared = 120; PLE 4). Shipped `decode.router_fuse` (A770 1, others 0, `PF_Q4_ROUTER_FUSE`): launch 1 = router logits + quant + shared gate dot + shared gate/up (105 WGs x 256 = 840 warps); launch 2 = exact selection WG0 + shared down (129 WGs x 256 = 1032 warps, shared down hidden under selection); no grid barrier/cooperative launch, bit-identical to the old three launches (`test_moe_kernels` `router_fused` bad=0), 596->554 launches/token, final A/B d512 direct 17.8/17.9->17.4/17.5, graph 17.4/17.8->17.2/17.5, d1024 direct 18.0/18.1->17.6/17.8, graph 17.6/18.2->17.3/17.8 ms/tok (router-only d1024 direct 17.6/17.9, so the router fusion carries most of the 0.3-0.4 ms). Shipped `decode.ple_gemv_wgs=512` (persistent bit-exact BF16 PLE projection, probe 0.240->0.201 ms, env 0/1 bit-identical in `test_q4_ple`) and `decode.ple_fuse` (A770 1; n_tok==1 PLE gate+norm+conv one launch, bit-identical `q4_ple_apply_fused` bad=0, probe 36.2->40.1 us device but two fewer launches, end-to-end neutral; kept). Rejected: single cooperative grid-barrier launch (co-residency/wider-WG barrier risk; two launches already remove 40 launches), split-K router logits (reassociation), head small-kernel fusion (<0.04 ms, bandwidth-bound split head). Scope audit table and details in `docs/PERFORMANCE.md` §18; kernel coverage 245/245 with only pre-existing stale `qsa_pool_store_launch`; `test_q4_graph` 35B depth128 max|diff|=0 (8/8), `test_decode_vs_prefill` 8/8, `test_forward` 35B, `test_sched` 20/20 rows moved (2/4 prefill oracle pre-existing), `test_dev_profile`/`test_model_profile`/`test_arch_ops` OK.

**MTP verify router (round 4, 2026-12-21):** the verify's `quant_x()` launch is folded into `moe_router_logits` (`PF_Q4_VERIFY_RTQ`, exact arithmetic) and the multi-token logits grid is expert-major (`e*n_tok+t`, bit-identical; isolated probe 21.5/25.6 -> 18.1/21.4 us at M=5). 2x A770 AOT VBENCH n=5: 29.42/29.43 -> 29.14/29.16 ms (-0.28 ms, -0.9%); k=4 512 tokens 12.36 -> 12.27 ms/token; selftest/statecmp identical (near-tie idx 22 margin 0.131). Rejected: grouped M=2 verify gate/up (two dot chains spill >128 GRF: 57-62 ms; 16-lane-half split neutral/slower), one-warp/expert multi-token logits (31.8 ms, 256 warps under-fill). See `docs/PERFORMANCE.md` round 4.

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
