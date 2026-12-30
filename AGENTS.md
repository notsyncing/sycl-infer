# AGENTS.md

Guidance for AI coding agents working on **sycl-infer**.

`reports/` is not part of this repository (it is gitignored and must never be linked from a committed document). All paths below are repository-relative.

## Contents

| | |
|---|---|
| [Repository map](#repository-map) | what lives where |
| [Build and run](#build-and-run) | toolchain, AOT, CLI |
| [Testing and gates](#testing-and-gates) | hermetic, GPU, kernel coverage, capability contract |
| [Giraffe validation](#giraffe-validation) | external OpenAI-server gate: protocol, correctness, timing |
| [Documentation standards](#documentation-standards) | **PERFORMANCE.md rules**, latest-only design docs, history rule |
| [Measurement method](#measurement-method) | how to take a trustworthy number |
| [Architecture boundaries and profiles](#architecture-boundaries-and-profiles) | device/model profiles, no architecture leaks |
| [Model capability contract](#model-capability-contract) | what a new model must integrate |
| [Extending the engine](#extending-the-engine) | model, embedding, pipeline, kernel, multimodal |
| [Major subsystems](#major-subsystems) | qwen4exp, deepseek41, Inkling-2, MTP/DFlash, ONNX |
| [Performance and quality rules](#performance-and-quality-rules) | near-tie contract, spec oracle, MTP rules |
| [Invariants and gotchas](#invariants-and-gotchas) | rules that fail silently |
| [Environment variables](#environment-variables) | load-bearing `PF_*` defaults |
| [Quick verification](#quick-verification) | checks before finishing a change |

## Repository map

```
src/common/     quant.h, w8/w4, dp4a, cpu_isa, jsonrpc, onnx wire/types
src/device/     profile structs + profiles/<card>.cpp, device registry/selector
src/backend/    backend.h, dnnl_gemm, weight_store (single device weight store);
                gpu/gpu_backend.cpp, cpu/cpu_backend.cpp, npu/ Level Zero executor
src/backend/gpu/kernels/   kernels.h, kernel_utils.h; one .cpp per launcher;
                           OpenCL/SYCL DPAS kernels and embedded CL
src/backend/cpu/kernels/   host kernels (-fno-sycl) with ISA variants
src/model/      gguf, model types/load, arch/<arch>/{load,profile,hparams,tensors,
                accessors}, tokenizer, ONNX graph/transforms
src/engine/     engine, graph/planning, KV pool, prefix cache, scheduler, shared
                engram_cache (Engram/PLE table); arch/<arch>/ forward/runtime/state;
                spec/ MTP/DFlash/quality oracle
src/server/     OpenAI HTTP server, chat templates, SSE, scheduler, parsers, onnx/
src/cli/        bench (direct deterministic pp/tg matrix) and perplexity/score CLI
src/embedding/  GGUF BERT encoders (CPU/GPU/NPU through ONNX executor)
src/mm/         vision/image/video/audio towers and multimodal prompt assembly
src/pipeline/   request-level multi-step pipelines (empty by default)
src/router/     standalone sycl-infer-router (no SYCL/oneDNN dependency)
src/ui/         Python web dashboard/chat gateway (no SYCL; own pytest)
src/capi/       C ABI and thread-local KV scope
src/onnx_api/   libsycl_infer_onnx
include/sycl_infer/  public C ABI headers
tests/          mirrors src/: backend, model, server, engine, mm, router, onnx, embedding
ci/             check_arch_boundaries.py, check_kernel_coverage.py + kernel_test_map.txt
tools/mineru/   standalone MinerU client
third_party/    httplib, json, minja, unicode tables, stb, level_zero_npu (do not edit)
dev/            gitignored harnesses/probes; they rot silently
docs/           source of truth for design and measured performance; docs/history/ is archive
```

C++23, `namespace si`, 4-space obvious style, Allman braces, `snake_case`, `kFoo` constants, device pointers `d_`, host copies `h_`. Comments explain *why* (usually with a measurement); keep them when refactoring. Never commit secrets, real hostnames/IPs, SSH accounts or private home paths into docs/code/commits — use `bench-host`, `proxy.internal:8118`, `<gguf>`.

## Build and run

```bash
source /opt/intel/oneapi/setvars.sh
cmake -S . -B build
cmake --build build -j$(nproc)
```

- `icpx` is required and must be set before `project()` in CMake; use `-DDNNL_ROOT=/opt/intel/oneapi/dnnl/2026.1` when needed. `ocloc` comes from the Intel graphics stack, not the base toolkit image.
- AOT: `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSYCL_INFER_AOT=ON -DSYCL_INFER_AOT_DEVICE=acm-g10 -DSYCL_INFER_AOT_JOBS=12`, then build with `-j16` on the 28-core benchmark host. device lowering happens at final link; lower AOT jobs on memory-constrained boxes. AOT archives must only be linked into AOT binaries; tools/dev patches that link the JIT archive use the JIT build.
- Debug builds force `-O2` for device code: `-O0` makes IGC images huge and looks like a hang. Watch memory with parallel builds; OOM-killed builds can look like a compiler failure with no message.
- Add every new `.cpp` explicitly in `CMakeLists.txt` (no globbing; CPU sources also go in `SI_CPU_SOURCES`).
- Run: `./build/sycl-infer --model <gguf> serve`, `... gen --prompt ...`, `... embed ...`; router-only builds with `-DSI_ROUTER_ONLY=ON` must not link SYCL (check `ldd ... | grep -c sycl == 0`).
- `--mtp [N]` / `--spec-type mtp` enables the model's NextN path (`PF_Q4_MTP_K` overrides N; profile default `mtp_k=4`). `--layer-map` splits contiguous layer groups across devices; `--max-slots` bounds sequences and sizes recurrent state.
- `--kv-type K:V` selects independent K/V types (`i4/i8/bf16/f16/f32`); `i4:i8` is a capacity setting, not a correctness guarantee. `--yarn` is default off.

## Testing and gates

```bash
ctest --test-dir build -L hermetic --output-on-failure
ctest --test-dir build -L gpu --output-on-failure   # needs GPU/model registration
```

- **Five mandatory checks after touching a kernel or engine**: `test_gpu_stages`, `test_gpu_vs_ref`, `test_forward`, `test_decode_vs_prefill`, `test_sched`. The first three are prefill-only and blind to decode bugs; any single-token change must run `test_decode_vs_prefill`. `test_sched` is the only batched-decode coverage (its 20-row section requires every row's logits to move).
- **Every kernel launcher has a model-free unit test** in the matching `tests/backend/{gpu,cpu}/kernels/` tree, a row in `ci/kernel_test_map.txt`, and passes `python3 ci/check_kernel_coverage.py` / `ctest -R kernel_coverage`. Tests use fixed seeds, tail shapes, inactive rows/slots, partial tiles and print `max|diff|`/`max|expected|`; exactness for copy/pack, documented tolerance for quantized DP4A/DPAS.
- New model capabilities must pass `test_model_profile` and `test_arch_ops`; `python3 ci/check_arch_boundaries.py` must stay clean.
- Relevant 2026-12 tests: `test_q4_pp` (GPU integration: PP auto/serial, prefix cache capture/hit/resume, slot reuse, cancellation, fallback gates, MTP prompt prefill/adaptive KV, 128k `TEST_Q4_PP_BIG=1`), `test_q4_pp_units` (hermetic policy/gate/chunk planner), `test_q4_concurrent` (35B multi-row decode: slots/positions movement, slot reuse, prefix-cache resume, long sparse decode, 8/17/32 rows), `test_cpu_par_units` (reentrant CPU `par()` pool), `test_kernel_units_native`, `test_kernel_units_moe_qsa`, `test_kernel_units_attn2`, `test_moe_dpas_ocl`, `test_q4_ple`, `test_dev_profile`, `test_decode_vs_prefill`, `test_spec`.
- Hermetic tests do not need a GPU/model: tokenizer/chat/parser/sampler/guided, model/device profiles, hparams, half conversion, yarn, kv types, quant synth/w8 layout, request JSON, router tests, embeddings tokenizer, arch ops, CPU kernel unit tests.

## Giraffe validation

Giraffe (`0dust/giraffe`, deployed outside this repo on the benchmark host) is the external end-to-end OpenAI-server validation harness. Its role is **protocol/API behavior + generation-correctness regression + end-to-end timing observation**, run as a nightly/pre-release gate. It is not the official performance benchmark and not a semantic-quality evaluation.

- Use it for: `access`, `serving`, `correctness`, `first_output`, `generation`, `json`, `context`, `consistency`, `cancellation`, `tools`, `sessions`, `prefix`, `load`, `recovery`, `multi_user`, `prefill`. Reports are JSON/HTML under the Giraffe checkout's `runs/` (never commit or link them from docs); keep the config YAMLs with the run.
- Do not replace: `docs/PERFORMANCE.md` numbers still come from AOT Release, one process per cell, prefix-cache-on `sycl-infer` runs; numerical/semantic gates remain `test_gpu_vs_ref`, `test_decode_vs_prefill`, `test_spec` margin oracle / FFCMP and reading the generated text. Giraffe timing is client-observed or self-reported and depends on SSE chunking, queueing, context, prompt and model.
- Server contract: start `serve` on `bench-host` under the GPU lock (`127.0.0.1:8080`); qwen4 35B 8k prefill needs `--ctx 16384` (8k prompt + 16 template tokens). The server returns `system_fingerprint: b1-<SI_SERVER_GIT_REV>` (fallback `b1-0000001` without git) and `timings: {prompt_n, cache_n, prompt_ms}` on final/usage SSE frames and non-stream responses. `prefill` reads those fields: run it in a config without a vLLM engine declaration (`checks: [access, serving, correctness, prefill]`; prefill-only runs are inconclusive by policy). `cancellation` server-stop evidence needs `targets[].metrics_profile: vllm-v1`, `test_options.cancellation.trace_file: <trace.jsonl>` and server `PF_SERVER_TRACE_FILE=<trace.jsonl>`. `score-reply` needs `POST /tokenize` and `/v1/completions` with `echo`, `max_tokens:0`, `prompt_logprobs`, `return_token_ids` (see design 29 §3); existing generation behavior must stay unchanged when `prompt_logprobs` is absent.
- Bench/score CLI: `sycl-infer bench [--json]` is direct-engine (no HTTP), deterministic, one process per configuration, PC cold/warm separated and PC-off diagnostic only; `perplexity` (aliases `ppl`, `score`) streams banded LM-head logprobs and never materializes the full logits matrix. `perplexity --protocol llama-perplexity` (`--llama-perplexity`, `--ppl-stride`, `--chunks`) matches llama.cpp v1/v2 chunk selection, GGUF BOS metadata, `-f` trailing-newline stripping and PPL uncertainty; default `document` behavior is unchanged. Both print logs to stderr only; see design 29. Server C ABI does not expose prompt-logprob scoring; CLI + `/tokenize` + completion `prompt_logprobs` are the external interfaces.
- Config rules: deterministic non-thinking exact-answer fixtures use `request_options: {temperature: 0, top_p: 1, top_k: 1, chat_template_kwargs: {enable_thinking: false}}` with 4 concurrent requests so overlap is verified; add a separate sequential (`default_concurrency: 1`) thinking-mode correctness pass. `load` needs an explicit workload/rate/profile selection: qwen4's long-input load fixture can return the right label with formatting `The box label is K7P4` and fail the "start with label" rule, so select short→short for the acceptance gate unless the failure is being studied; `recovery` needs `load_test`; `multi_user` runs 1/5/20 users. `prefix` needs prefix cache on (default). `gpu`/gateway/`scale_down` require an exporter/gateway/replicas and are out of scope for a single direct server.
- Workflow: clone/update on the host with proxy `git -c http.proxy=http://proxy.internal:8118 clone https://github.com/0dust/giraffe.git <giraffe>`, install in a venv with the same proxy, run `.venv/bin/giraffe run --config <yaml> --retention all --output runs/<name>`. Use `--baseline` only with the same config, endpoint and build; treat model format/sampling failures separately from engine/protocol failures, and never loosen thresholds or select away failures to hide a prefix-cache/latency regression.

## Documentation standards

### PERFORMANCE.md is the single latest measurement table

`docs/PERFORMANCE.md` is **current-state only: never incrementally maintained**. Do not append "round N" sections, do not leave superseded cells in the current body, and do not keep two tables for the same model/path. When a number moves:

1. Update the existing table/cell in place.
2. Update every sentence/doc/README/code comment that quotes the old number in the same change.
3. Move superseded measurements and dead-end A/B tables to a dedicated history chapter/file under `docs/history/` (currently `docs/history/` holds qwen4exp campaign/design archives; keep history out of the latest sections).

**HARD REQUIREMENT — prefix cache enabled is the baseline for correctness and performance.** A model/config is not considered working in this engine unless prefix-cache cold capture and warm resume are correct with the default `PF_PREFIX_CACHE` on. **All published/performance numbers must be measured with prefix cache enabled**; report cold-miss and warm-hit cells separately. `PF_PREFIX_CACHE=0` is diagnostic-only (A/B, isolation) and must never be the condition for an official performance table, nor may it be used as a fallback to hide a broken or slow prefix-cache path. A working model must pass prefix-cache tests (capture, hit, resume, slot reuse, cancellation where applicable) under its intended configuration; prefix-cache regressions/overhead are blockers, not footnotes. All tables below use prefix-cache-on conditions.

Every model documented in PERFORMANCE.md must have these tables (if a model's prefill is too slow or the machine cannot support a size/context, reduce the set and state the exact reason; never invent a cell):

- **Context depth, one stream**: contexts **512, 4k, 16k, 64k, 128k and the maximum supported context** (can stop at 64k/16k with a reason for very slow models), with **pp** and **tg**, both in **tok/s**. Include the KV tier and whether PP/prefix cache ran.
- **Concurrency at 0 initial context**: rows **N = 1, 2, 4, 8, 16, 32** (reduce N with a capacity/VRAM explanation if unsupported), with **pp512** and **tg128** in **tok/s** (aggregate over rows for concurrency).
- **Decode drafter off/on**: for every model with MTP, DSpark or DFlash2 support, `tg` in **tok/s** with the drafter off and on (state k/acceptance and near-tie caveats; include the sidecar/bundled choice where relevant).
- Each heading/caption records hardware, model file, build/AOT, layer map, KV type, prefix-cache setting, max slots, PF env and date. Every number is in **tok/s**; ms/token is allowed only as a secondary diagnostic.

Current refresh scope: **qwen4exp-family models**. Other model sections keep their latest measured tables until their own measurement window; do not fabricate missing cells.

### Design docs are latest-only; history is separate

Design docs (`docs/design/`) describe **current behavior and current defaults**. When an optimization/architecture changes:

- Update the relevant design section in the same change; remove/rewrite statements that are no longer true instead of appending a new "round".
- Move superseded designs, old measurements and rejected experiments to a dedicated **History** chapter (or `docs/history/<topic>.md`); link to it rather than mixing history into current design text.
- Hardware-specific lessons (A770/Xe occupancy, SLM, DPAS/DP4A, queue/graph, PCIe, memory budgets, measured kernel/format limits) go into `docs/hardware/<card>.md`; design docs reference hardware notes instead of duplicating them.
- Keep `docs/README.md` as the design-doc index; `reports/` remains unlinkable and gitignored.

## Measurement method

- **Use an AOT Release build** on the benchmark host (`build-aot`; `acm-g10` for A770). JIT lowers device images per process and compiles oneDNN primitives at first use; short runs spend tens of seconds in startup and the first cell is not representative. Rebuild AOT after kernel changes; `ocloc` lowers at final link.
- **One process per configuration/cell; heavy jobs serial.** Prefix cache inside one process changes acceptance/throughput; two GPU jobs stacked can cause `UR_RESULT_ERROR_DEVICE_LOST`. Use a GPU lock and a timeout.
- **Verify the binary/source.** Remote snapshots drift: checksum/touch synced files and make sure the binary was rebuilt. Never pin `ONEAPI_DEVICE_SELECTOR=OPENCL` to "stabilize"; device selection prefers Level Zero and OpenCL has no SYCL Graph support.
- **HARD REQUIREMENT: prefix cache enabled (default) for every performance and functional cell.** Keep `PF_PREFIX_CACHE` on; distinguish cold miss (capture/cold prefill) and warm hit (resumed prefix) in the caption. `PF_PREFIX_CACHE=0` is allowed only as a labelled diagnostic A/B and never as an official performance number; do not treat PC-off as a valid deliverable. Verify the binary/source is rebuilt after any prefix-cache/PP change.
- **Warm prefill** is `repeat 1` (`PF_GEN_REPEAT=2`) after load/calibration; report both warm and cold when relevant.
- **Best/representative, not mean**, and compare only cells measured in the same run: the box drifts ~13% between days. Difference two runs (`wall(N+128)-wall(N)`) when wall-clock includes load; do not attribute queue time via A/B subtraction on an in-order queue.
- Do not merge diagnostic stderr into generated text (`2>&1` breaks byte comparisons). `llama-benchy` style tools: first SSE *chunk* arrives before prefill, so prompt-length/first-chunk is not pp; use `prompt_tokens/e2e_ttft` or the engine's prefill events.
- Report conditions: model, layer map, KV tier, max slots, context, PP/PC/MTP settings, env overrides, prompt token count and date.

## Architecture boundaries and profiles

- **Device profiles** (`src/device/profiles/<card>.cpp`, `device_profile.h`) hold hardware-derived constants/defaults: occupancy, SLM budget, split heuristics, per-kernel shapes, vision tile, i4 K rotation, measured on/off defaults, `gdn_conv_persist_wgs`, `moe.*`, `attn.*`, `decode.*`. Read them via `si::dev::for_queue(q)` / `wg_clamped_for_queue(q, want)`; never `active()`/`wg_clamped()` in launchers, never query the device per launch, never put a profile read in `static const = []{active()...}`. Work-group widths must be template parameters. Unknown card prints `key = unknown`; every field is a designated initializer. A heterogeneous `--layer-map` may mix profiles. Pin fields in `test_dev_profile`.
- **Model profiles** (`src/model/arch/<arch>/profile.cpp`, `model_profile.h`) hold model-file/architecture facts and policy: `fwd`, `policy.*` (max_decode_rows, prefill, prefix_cache, auto_layer_map, md_split_tiers, keep_file_cache, decode_graph, HC/PLE/QSA policy, kv tiers), `rep.*`, `moe` owner, `spec.*` with `why`, sampling presets, geometry. Geometry/file facts belong in loader-filled `hparams`; per-card numbers belong in device profiles. Exact architecture key must match `general.architecture` byte-for-byte; no `PF_MODEL_PROFILE` pin. Overrides change a default, never a capability (`prefix_cache=false` / `spec.mtp=false` cannot be enabled by env). Runtime dispatch goes through `arch_ops_for(...)`, never `if (model == ...)` in generic files. Pin in `test_model_profile` / `test_arch_ops`.
- **No architecture names, model-owned state members or model paths in generic engine/model files** (`src/engine/engine.cpp`, `scheduler.cpp`, `src/model/model.*` etc.). `ci/check_arch_boundaries.py` enforces the naming half. `model.h` describes the file, not the device: no SYCL/`dev_weights`/`upload`/`build_w8`.
- The single raw device weight store (`src/backend/weight_store.*`) is shared by media towers and drafters; **add a device copy or plan `xq` entry for every converted tensor** or the GPU reads released host VA.

## Model capability contract

Every new/changed architecture declares capabilities in its profile and backs them with tests. Reuse the engine; opt-outs are declared with a concrete measured/structural reason in `spec.why`, pinned by tests, and enforced by `test_arch_ops`.

| capability | how a model gets it | required evidence |
|---|---|---|
| generic forward | `fwd = generic_plan`, no `arch_ops` row | `test_forward`, `test_gpu_vs_ref`, `test_decode_vs_prefill` |
| continuous batching | scheduler path: admission, chunked prefill, round-robin batched decode; `owns_request_path=false` wires `prefill_text`/`decode_batch`/`slot_zero` | `test_sched` (20-row oracle) or model batch oracle |
| chunked prefill | `policy.prefill = chunk32` + chunk-aware `prefill_text` (`whole_prompt` only if forward chunks internally) | `test_decode_vs_prefill`, `test_27b_prefill` |
| paged KV / attention | shared `engine_kvpool` + attention kernels; model-owned KV must use real block ids (`kv_bookkeeping_only` when needed) | `test_decode_vs_prefill`, `test_pc_gpu` |
| batched decode | generic `decode_batch` (`max_decode_rows=0`, ceiling `kMaxB`), or model-owned with `max_decode_rows>1`, rows exactly `n_rows` | `test_sched` / model batch oracle |
| prefix cache (hard requirement) | `policy.prefix_cache=true`; generic GDN/conv checkpoint or `pc_*` hooks at 32-token boundaries, serialize/restore extra state | `test_pc_gpu/ram/disk` + model-specific resume; PC-on capture/hit must work in default config |
| sampler features | shared `sample_token`/`sample_and_emit`: temperature/top-p/k/min-p, penalties, `logit_bias`, `logprobs`/`best_of`, guided JSON | `test_sampler`, `test_guided`, `test_sched` |
| KV quantization | shared paged KV honours `--kv-type K:V` and i4 K rotation; model-owned KV names fixed type in `policy.kv_type` | `test_kv_type`, decode-vs-prefill with non-default type |
| quantized weight stores | shared SIn int8 / oneDNN int8 / native u4/k5/cb4 stores decoded by shared DP4A/DPAS kernels; never a private dequantize+GEMV | `test_gpu_vs_ref`, `test_w4*`, `test_k5_gemv`, `test_gemv_stride` |
| multimodal | `spec.multimodal=true` + vision kind; `spec.mm_owned_prefill` if forward owns chunker | `test_multimodal`, `test_mm_step`, tower test |
| MTP / NextN | `spec.mtp=true` (generic trunk NextN) or `spec.mtp_owned=true` (model forward draft/verify); GGUF has `blk.<n>.nextn.*` / sidecar | `test_spec` margin oracle, `--mtp` smoke, model accept test |
| DFlash2 / DSpark | `spec.dflash=true` + drafter GGUF; DSpark is arch-owned via `arch_ops::draft_setup` | `test_spec` / `test_inkling2_spec` |
| YaRN | shared `rope_freqs_for(dev)` / `d_rope_mscale_`; no/owned-RoPE states it | `test_yarn` + model RoPE check |
| multi-GPU | `--layer-map` / `auto_layer_map` + `md_split_tiers`; per-device KV/state and per-tensor upload where blob can't split | two-card `test_decode_vs_prefill`; `test_dev_resolve` |
| XMX/oneDNN int8 | `rep.dnnl_int8=true` shared store, or `rep.arch_dnnl_int8=true` for arch-owned geometry | cosine/logit vs reference; `test_gpu_vs_ref` |
| CPU backend | generic-plan runs `--device cpu`; routed-MoE CPU twin | `test_cpu_*_units` for new CPU kernels |

Reuse before adding: a new model may add loader/hparams/profile/arch hooks; only add a kernel when no shared kernel expresses the geometry (then add unit test + coverage row). A model-owned forward is last resort only when `seg_plan`/`record_forward` cannot represent the math (qwen4exp HC/PLE/QSA, ds41 compressed caches, Inkling 48-visit loop) and must still use shared kernels, KV/prefix/scheduler machinery. Default continuous batching; a serializing `owns_request_path=true` or `max_decode_rows=1` is an opt-out with a reason. A capability claim without its named test is not a claim.

## Extending the engine

**New architecture**: `src/model/arch/<arch>/load.cpp` (`si::arch::load_<arch>`), `profile.cpp` (`model_profile`, key byte-identical to `general.architecture`), declared in `load.h`; register row in internal `kLoaders[]` (`src/model/arch/registry.cpp`). Model-owned forwards add `hparams/tensors/accessors.h`, `src/engine/arch/<arch>/{forward*,runtime.cpp,state.h}` and a `kArchOps[]` row; forward entry points stay local, never in `engine.h`. Add sources to CMake. `validate_hparams` guards memory geometry (`head_dim` multiple of 32/<=256 unless `wide_head_ok`). Pin profile in `test_model_profile`, row in `test_arch_ops`, coverage/arch checks.

**Embedding model**: detect GGUF BERT before building engine; lower one GGUF once to in-memory ONNX graph shared CPU/GPU/NPU. Opset1 primitives only (decompose LayerNorm/Gelu for Lunar Lake). Embedding tables copied (not transposed); matrix weights transposed; attention output transpose `{0,2,1,3}`; BGE-M3 tokenizer SentencePiece Unigram; graph axis `--embed-max-seq` not `--ctx`. See design 25.

**Pipeline**: only when it needs in-process engine/prefix/verify state, has a measured server win, or shares concurrency/cancel/resource accounting. Implement `src/pipeline/pipeline.h`, keep prompts/grammars in TU without engine/SYCL, register at `serve()`, expose `GET /v1/pipelines` and `POST /v1/pipelines/{id}/run`. MinerU is not a pipeline. See design 22.

**New kernel**: `src/backend/gpu/kernels/<name>.cpp` with launcher and kernel lambdas in the same TU; include `kernels.h`, `kernel_utils.h` (`si::kd`); never put kernel bodies in headers. Declare launcher, add source to CMake, add model-free unit test + `ci/kernel_test_map.txt` row, run coverage. Tuned constants go in device profile/`for_queue`. CPU kernels: `.cpp` under `src/backend/cpu/kernels/`, declaration in `cpu_types.h`, forwarding in `cpu_backend.cpp`, both CMake and `SI_CPU_SOURCES`; use `par(...)`, `isa().dot_f32`, `isa().dot_i8`.

**Stage test**: add `tests/backend/gpu/kernels/<kernel>_stage.cpp` with `stage_<kernel>(si::stage_env&)`, declare in `stage_tests.h`, call from `test_gpu_stages.cpp`, add source to that test target.

**Multimodal**: separate `clip` mmproj (`--mmproj`) and audio mmproj (`--audio-mmproj`); one `vision_model` serves qwen3vl/qwen2vl; `model_profile::vision` must match `clip.projector_type`; host/device encoders agree to ~2e-4. Qwen-VL smart resize, Pillow-compatible bicubic, CHW normalization. Vision linears on oneDNN int8 by default for qwen2vl/deepseek41v, **off for qwen3vl** (faster but drops page OCR). Media tokens never reach `tok_embd` (embed copies `img_embd[img_row[t]]`). Audio: WAV/ffmpeg -> log-mel (16 kHz, 25/10 ms, 128 bins) -> AuT-style tower; int5 linears on `vit_gemm` by default (`PF_AUDIO_DNNL` opt-in). Video: uniform sampling (<=16 frames, side 768), M-RoPE `(frame,row,col)`. `vision_model::runnable()` must include every new geometry constraint.

## Major subsystems

### qwen4exp (`Qwen3.8-Flash-Next` 104 GiB and Qwen4-35B-A3B)
Two GGUF variants share the key `qwen4exp`:
- **Qwen4-35B-A3B (35B)**: 40 trunk layers + bundled `blk.40.nextn.*` (`nextn_predict_layers=1`), `n_embd=2048`, 256 experts top-8, expert FFN 512, HC 4 streams / low-rank 256, 30 GDN + 10 QSA layers (QSA every 4 layers), PLE 16-gram on layer 1, merged tensors; per-layer expert types (gate/up IQ4_XS/Q4_K/Q5_K; down Q5_K/Q6_K). On 2×16 GB fully resident 40/40 layers; u4 gate/up bank for 32 layers; Q5_K/Q6_K down predecoded signed-int8 stores fit ~17 layers plain / ~12 sidecar at 512 (capacity-gated; `PF_Q4_DN_I8=1`, 512 MiB reserve; 0 blanket MTP reserve, draft state prewarmed first), greedy decode uses device argmax; MTP is opt-in `--mtp` (`policy.mtp_k=4`) and prefers an auto-detected `mtp*.gguf` Q8_0 sidecar next to the trunk, falling back to bundled `blk.40.nextn.*`; explicit `PF_Q4_MTP_DRAFT_FILE` wins and errors on bad geometry.
- **Qwen3.8-Flash-Next (104 GiB)**: 48 layers (36 GDN + 12 full attention), `n_embd=2560`, HC 4/low rank 320, PLE IQ4_NL 16-gram, QSA on full-attention layers, 512 experts top-10, separate NextN sidecar not bound by loader.

**Prefill path (current)**: chunked mode-2, `R=1024` (`kMaxB*kMaxT`). Two-stage chunk pipeline `PF_Q4_PP` is **auto-on** for eligible full-resident 2-GPU configs (`PF_Q4_PP=0` off, `=1` force; 20/20 split, in-flight 2 chunks, two 32 MiB pinned boundary buffers, QSA flush/finalize partitioned, per-parity prefix-cache pending checkpoints ordered commit, cancellation cleanup; unsupported configs serial). Measured 4k 1.48×, 64k/128k 1.96×; PC-on cold 4k 1.24×, 64k 1.61×, 128k 2.01×. Dense attention uses oneDNN int8 QKV and f16 DPAS attention (`PF_XMX_F16_MIN_KEYS=512`, fused softmax+pack 32×16 tile). QSA direct/indexer and fused softmax+pack run with `grf_size<256>`+`sub_group_size<32>` kernel properties (spill-free; +14% 16k/+25% 128k cold prefill, +1-2% 4k decode; see `docs/hardware/arc-a770.md` §4.11). Routed experts use token-permute/CSR + grouped u4/cb4 OpenCL int8 DPAS (`moe.dpas_ocl=1`) with fused gate/up+SiLU+quant and predecoded Q5/Q6 down int8 store; dense shared expert reuses routed activation quantization (`PF_Q4_SH_REUSE`). HC has prefill no-xn (`PF_Q4_HC_NOXN=1`), inject-combine fold (`PF_Q4_HC_INJCOMB=1`), optional `PF_Q4_HC_MIXQ` (default off). QSA long-context: tiled score kernel (`PF_QSA_SCORE_TILE=2`), flat sparse split cap nsp=4 (nsp=8 for the A770 i4 DPAS path), direct-v2 online softmax on; selector layout per-layer vs staged auto-picked from per-device free memory after KV/dense/act against per-layer score scratch (R x pools) + full raw expert bank + head split + bank reserve (512k/4-slot per-layer ~3008 tok/s cold; 1M/4-slot staged ~1032; `PF_QSA_PF_STAGED=0/1` forces). A770 i4 sparse direct attention defaults to the embedded 32-key mixed `s8 × i4` DPAS K + f16 DPAS P×V kernel (`PF_QSA_I4_DPAS=1`, 128-GRF, 0 spill; 1.51 vs 3.16 ms per 320-row prefill wave, decode 0.061 vs 0.072 ms/layer incl combine, ≈281 GB/s near the ≈310 GB/s read ceiling), and its dense prefix uses `qsa_i4_dense_dpas` (`PF_ATTN_I4_DPAS`, 4k prompt at 512k/3GB ~2573 tok/s matching 4k f16); `PF_QSA_I4_DPAS=0` restores scalar HPT2, `PF_ATTN_COMBINE_VEC=1` is opt-in float2 combine; pure i4×i4 K64 is dropped by IGC on DG2 and query-i4 quant fails quality. Decode optimizations: router/CSR fusion, GDN persistent grid `gdn_conv_persist_wgs=128`, GDN state fp32 2 MiB/layer, HC separate sublayer kernels (`PF_Q4_HC_COOP=1` cooperative opt-in), MoE fused decode, PLE table cache (`PF_Q4_PLE_PREAD=1` default; shared generic `src/engine/engram_cache`; static auto `PF_Q4_PLE_IOURING` unset selects buffered pread when full-RAM or `PF_Q4_PLE_PREFAULT=1`, else io_uring+O_DIRECT; explicit `IOURING=0/1` forces), Q8 split head; dense linears use per-device native-width stores (`wt.dense_native=1`, `PF_DENSE_NATIVE`; Q8_0 lossless grouped planes with oneDNN `nq8` at M>1 and grouped GEMV at M=1, BF16 exact native XMX, Q5/Q6/Q3/cb4/u4 native kernels; no dense int8 conversion copy; `PF_DENSE_Q8_DNNL=0` native Q8 DPAS A/B, `PF_Q4_DNNL_DEC` dense decode switch). Concurrent server decode: `policy.max_decode_rows=0`, `min_decode_batch=3` (N>=3 batches rows via multi-row direct forward with `nat_gemm` dense and device PLE; PC-on N=4/8/16/32 aggregate tg 90.5/133/174/214 tok/s vs ~57 serialized; `n_tok>=20` routed experts use the prefill-shaped grouped path `PF_Q4_DEC_MROW_MIN` (20, 0/33 restores per-pair decode), `nat_gemm_big` KT=16 at M>=28; `test_q4_concurrent`). MTP Verify uses single-weight-read M-row kernels; QSA verify direct path (`PF_QSA_VFY_DIRECT=1`) skips dense XMX for <=9 rows.  Model-owned MTP prompt prefill is captured from every chunk's final layer residual and runs the two-stage PP pipeline; verify stays serial.  Bundled Q5_K draft dense weights use native k5 planes (`k5_pack` + `dense_k5_gemm_launch`, HC inject included natively) with Q8-only fused router/HC kernels skipped; Q8_0 sidecar dense planes stay verbatim grouped-int8 and are auto-preferred with higher acceptance everywhere measured. See design 18 and `docs/hardware/arc-a770.md`.

### deepseek41 (`DeepSeek-V4.1-Flash`)
40-layer all-MoE, 64 query / 1 KV head, K==V 512-wide latent, 128-token sliding window, compressed KV owners `[2,8,14,20]`, DSA indexer 32×128 top 512, mHC 4 streams / 24 mix outputs / Sinkhorn 20, 384 experts top-6 + shared, Engram layers 1/14, RMSNorm eps 1e-20. Facts that fail silently: RoPE rotates the **last** 64 of 512 dims; K/V are the same latent and output is de-roped before `wo_a`; compressed rows group-shared (only owners write); candidate blocks only at layer 20; mHC attention pre-mix lagged one sublayer; router `sqrt(softplus)` bias selection-only, weights `score/(Σ+1e-20)*1.5`; SwiGLU clamp one-sided; Engram table never uploaded (read through the shared generic `src/engine/engram_cache` via the DS wrapper keeping `PF_DS41_ENGRAM_*` defaults; `IOURING` unset auto resolves disk-backed 126 GiB table to uring, explicit 0/1 forces pread/uring); IQ3_XXS is real (layer 23); chat transition `<|Assistant|>` + think tags; `mm_prompt::n_rows` counts embedding rows. Prefix cache is host forward's (GPU forward reports `cached_tokens=0`). GPU experts split across both cards (`PF_DS41_SPLIT`) with 4-way spin-waited staging; generic KV pool not allocated (`[mem] kv=1`). See design 23.

### Inkling-2-Mini (`inkling2_loop`)
24 physical layers, core `[6,18)` visited three times (48 KV/conv slots), no RoPE: learned relative bias (1024×16), Q/K/R clip, per-query sink, log-scaled queries on 5 full-attention visits. `n_embd=2304`, 24/8 heads ×128, 128 experts top-8 with SiTU and NVFP4 (type40 per-expert `.scale`), Q5_K/Q8_0 on layers 20-23. Depth blocks, learned queries, cross-pass low-rank controllers, causal shortconv k=4, softcap 30. Model-owned forward with f16 KV rings (SWA1024/full ctx), conv state, exact-prefix cache, host-USM residual across two cards; `--layer-map 0-11:gpu.0,12-23:gpu.1`, no weight replication. Scheduler-driven batched decode (`max_decode_rows=4`, `kv_bookkeeping_only` id pool, `cap_state_slots(4)`); single request byte-identical to CLI golden, concurrent near-greedy. 48 visits alternate cards within every core pass, so two cards do not overlap a single sequence. DSpark drafter wired via `--spec-type dflash2 --spec-draft-model <dspark gguf>` on model-owned request path; measured +1.22× at n_max3; CLI/direct path not scheduler batch drafting yet. Two silent Inkling defects fixed: prefix restore now copies only written ring cells and zeroes tail; repeated *fresh* prefill in one process still diverges on direct path (prefix/scheduler paths unaffected) — measure one cell per process. See design 27.

### MTP / NextN / DFlash2
- `--mtp N` drafts N tokens with model NextN and verifies in one batched forward; hard gates: GGUF must bundle `blk.<n>.nextn.*` or a geometry-valid `mtp*.gguf` sidecar, multi-device oneDNN int8 partition, otherwise one `[mtp]` line + plain decode. Draft consumes trunk hidden **before** `output_norm`; verify is dry (`step_info::mtp_dry`) with GDN/conv snapshots; prefix cache commits after each completed prefill batch including MTP layer KV.  For qwen4exp, `PF_Q4_MTP_DRAFT_FILE` implies MTP; unset `--mtp` auto-detects `mtp*.gguf` in the trunk directory preferring Q8_0 (bad auto candidate falls back to bundled, explicit file errors).  Model-owned prompt prefill uses `q4_prefill_text_capture` (per-chunk final HC residual) and may run PP; verify is still serial.  MTP owns its paged blocks through an RAII `pc_retire(0, blocks)` guard, and the generic extra KV attention slice is allocated only for `spec.mtp` (generic trunk NextN), not model-owned qwen4exp MTP.
- MTP does not compose with batching (server off by default; `PF_MTP_SERVER=1` restores; single greedy choice runs `engine::generate_spec` via `mtp_generate` arch hook). Short-context win; at 128k verify cost dominates. Emitted stream is greedy-equivalent in intent, not byte-guaranteed; judge by margin oracle (`tests/engine/spec_oracle.h`, target top1-top2 gap at every emitted token; difference only at margin <2, confident flip is defect).
- DFlash2 (`--spec-type dflash2`): 5-layer draft head one non-causal forward over `[anchor, MASK×n_max]` in private KV ring + selector top-K candidates/pairs; block 8, n_max5, selector rank256/top16. Acceptance prompt-dependent: at n_max5 code 4.25→21.8 ms/token (~3×), technical 2.19→35.8 (~1.9×), story 0.49→77.0 (**slower**). Load-bearing bugs fixed: `wk`/`wv` projected, conv coefficients axis, draft rope 64→128 dims. `PF_DFLASH_OPTIME` is not device time; check device timeline `sum≈devspan`.
- MTP 35B current audit: verify M=5 already single-weight-read M-row kernels, VBENCH M=5 29.30 vs M=1 22.78 ms; phases dense~18.6, routed/shared/router~15.5, head1.47, 4 draft steps~6-10 ms after decode-schedule draft attention splits.  Q8_0 sidecar auto-detected, acceptance prompt-dependent (e.g. prompt992 ~3.78/cycle, 381-token prose ~1.0-1.9); prompt992 warm sidecar cycle-only **114.8 tok/s**, decode incl stage **109.2 tok/s**, bundled cycle-only 82.7 tok/s.  At 512/4k/64k sidecar MTP is slower than plain decode on measured prose; MTP tables are in PERFORMANCE §5.  Prompt capture bug (only last residual row) fixed, 64k repeat2 KV block leak fixed (`pc_retire`), blanket MTP reserve removed, MTP prompt prefill runs PP at 4k/64k.  Verify QSA direct path depth3098 50.12→35.98 ms. See design 18 §7.

### ONNX document service
Runs layout/OCR/formula/table models; no OpenVINO/ONNX Runtime: protobuf reader, graph IR with fixed-point transforms, operator library, SYCL kernels, memory-planning executor. Every kernel takes runtime shapes; no graph JIT (SYCL runtime JIT still applies non-AOT). Inference f32 (bf16 made layout 17% wrong). 12 models load; corpus-covered 7 exact/within f32 noise, formula integer-exact. Invariants: `q_copy_dev` from pageable memory is synchronous, stage uploads through pinned USM; host temporary moved into operator loop is UAF; layout mask head is one `MaskBox` scan keeping `[B,300]`; oneDNN matmul bias is 4.5× slower (keep bias in `bias_act_launch`); `Resize` source index integer arithmetic; buffer borrowing disabled in `Loop` bodies; carried values device-resident, body inputs pinned, produced carried value dedicated device buffer with copied shape/count/dtype. NPU path (`src/backend/npu/`) is separate Level Zero graph-extension executor for fixed-shape stages (OCR recogniser/classifiers), not precision-sensitive layout/dynamic detectors. See design 17.

### Embeddings
GGUF `general.architecture == bert` is detected before model load; bidirectional encoder, no LM head/KV/sampler; one GGUF lowered once to in-memory ONNX graph shared CPU/GPU/NPU; MNLI/tokenizer rules in design 25. `--device cpu embed ...` reference CLI.

## Performance and quality rules

- **A numeric optimization is accepted on semantic quality, not bit-identity.** Floating-point reassociation (split reductions, tile/batch order, batched vs single GEMM) is judged by fluent/on-topic output and preserved meaning; near-tie flips (top1-top2 <~2) are allowed, confident flips (margin >=2 where baseline reproduces), coherence drop, or dequant/CPU-oracle regression are defects. State KL/`max|dlogit|`, run `test_decode_vs_prefill` (classifies near-tie vs hard fail), and read the stream.
- **Avoid register spills in hot GPU kernels.** The IGC default is 128-GRF; before/after a high-pressure kernel change verify with `IGC_ShaderDumpEnable=1` shader dumps (`//.spill size`; see `docs/hardware/arc-a770.md` §4.11). Prefer removing spills; if a hot kernel still spills, test a selective compile-time `grf_size<256>` + `sub_group_size<32>` kernel property (`si::grf_kernel_sg32`) and A/B the occupancy tradeoff (A770 8→4 warps/EU). Do not enable a global 256-GRF flag or apply it to persistent-grid kernels without a co-residency check. QSA direct/indexer and fused softmax+pack went from 288–4288 B spill to 0 and gained +14% 16k cold prefill, +25% 128k cold prefill and +1–2% 4k decode.
- Speculative paths (MTP, DFlash2, DSpark) use the margin oracle (`engine::spec_margins`, `tests/engine/spec_oracle.h`); acceptance rate is not the acceptance criterion, and byte-identity is not required.
- New capability/path needs A/B env switch and serial/fallback if unproven; default only when measured and validated. Prefill PP and prefix-cache combinations are auto-on only inside the documented gate; `PF_Q4_PP=0` must always work.
- No generic-file architecture escape hatches (`if (model == ...)`); no private dequant+GEMV; no hard-coded per-card constants outside device profiles.
- Request sampling: if client names no sampler, use `model_profile::sampling` preset (`thinking`/`instruct` chosen by rendered prompt); explicit client values win; do not hard-code model temperature.

## Invariants and gotchas

- **Q6_K/Q5_K block rows are 210/176 bytes; row starts are only 2-byte aligned** — never assume-aligned `vload<uint4>`; `moe_q6_dp4a.cpp` assembles with `q6_load16` from 2-byte loads. Q5/Q6 DP4A changes accumulation order (near-tie contract).
- **Recurrent state slot axis is `state_slots_`, not `kMaxB`** (16 vs 32 default); mixing them writes out of bounds. Bound-check `zero_slot`/`pc_admit`/`pc_capture_begin`/`pc_commit`/MTP verify.
- **Prefix-cache checkpoints resume only at completed 32-token blocks**; capture deepest block `(L-1)/32`; `pos0 % 32 == 0` hard prerequisite; mapping ring `absolute_boundary % kPcMapLen`. PP capture only on cold chunk grid (`pp_chunk == R == 1024` with PC); warm PP resumes must be bit-identical to cold PC.
- **Graph capture freezes host values.** Per-step state read from host-USM `step_info` inside kernel; `record_forward` call order must match `build_plan`; no host pass inside a recorded graph; rebind device pointers on entry. Multi-device decode graphs are per contiguous device run, `n_rows==1` only (oneDNN int8 matmul cannot be recorded; qwen4exp decode graph actually has zero oneDNN primitives). `step_info` parity buffers (`d_info`/`d_info2_`) are required for two-stage PP.
- **Two-stage PP state isolation**: stage0 layers `[0,split)`, stage1 `[split,N)`, QSA flush/finalize partitioned by attention layer, PLE only stage0, slot valid (`slot < state_slots_`), oneDNN shared stores on every layer, full-resident bank, generic MTP/DFlash/verify/mm/host-router/HIST/FFCMP/ablation stay serial (model-owned qwen4exp MTP prompt prefill is allowed; verify is serial), cancel/error releases pending groups and clears both `pc_active`. CPU `par()` pool is reentrant (`g_cpu_par_depth` + run mutex) because both stage threads may call host selection.
- **A plan is a device-pointer snapshot**; reset `cur_dev=0` before head; untied head key host pointer, tied head uploaded device pointer; handoff copies live rows only. Head prefill only needs last row (prefill head uses 1-row HC mixer; do not copy 32 MiB full residual).
- **Context/expert memory**: full-resident 35B bank ~9.9 GiB; Q5/Q6 down int8 store costs 272 MiB/layer, capacity-gated (~17 layers plain, ~12 sidecar at 512) with `PF_Q4_DN_I8_RESERVE_MB=512`; split LM head and MTP draft state are prewarmed before bank/down-int8 sizing, and `PF_Q4_MTP_MEM_RESERVE_MB` defaults 0 (A/B only). At startup, if MTP memory fits poorly, `kv_downgrade_for_mtp` may rebuild the unused KV pool at f32/bf16/f16 -> i8 -> i4 (`PF_KV_MTP_ADAPT=0` disables); at i4 the draft is freed and plain decode runs. 128k i8 KV pool ~1280 MB total; PC checkpoint extras ~1.2 GB at 128k, 8 slots base 62.8 MB×8. Do not assume all-expert int8 fits (18.8 GiB raw → ~37 GiB > 32 GiB).
- **A synthetic tensor converted must have a device copy or plan `xq`**; otherwise released host VA read -> `DEVICE_LOST`. **`compute_backend::synchronize()` must actually wait** (CPU override empty caused UAF).
- **Heterogeneous layer-map**: use `for_queue`/`wg_clamped_for_queue`; never `active()` in launcher/static caching; profile read uncached cost 3.2 ms/launch.
- **A custom W4/W8 activation feeding native-store GEMV must use `do_split=true`**; `si::act_view` enforces it. `M` GEMM must run exactly `n_rows` (old bucket rounded 20→16 and read stale logits).
- **MoE**: expert tensors are three separate tensors; strides per layer not per tensor (35B mixed Q4_K/Q5_K/Q6_K); packed cache needs distinct base pointers; `moe_grp_impl` is 8-lane split (32-lane drops half superblock); Q5_1 nibbles interleaved halves; `dec_step` means `mode==0`, not `n_tok<=1`; a hand-coded router looping experts inside one work-item is a parallelism bug; K-parallel reduction changes fp order and moves MTP k>=2. Prefill expert kernel `MT=4/NT=4` = 32-row tile (weights unpacked once per 32 rows); increasing MT spills 128-GRF.
- **Attention**: shared-K/V across query heads 5× slower; unroll key loop/wide lane 16 dims spills; decode occupancy cliff at >8.25 warps/EU; prefill uses oneDNN int8 dense/f16 DPAS (`MT=4/NT=2`, 128-GRF) and fused softmax+pack; never enable XMX-f16 on verify M<=9 rows (QSA direct path). Dense attention thresholds `PF_XMX_F16_MIN_KEYS=512`.
- **QSA/PP long context**: selector pool is f16 per layer per slot; per-layer vs staged layout is chosen dynamically from per-device free memory after KV/dense/act against the per-layer score scratch (`R` rows x pools), full raw expert bank, head split and bank reserve (512k/4-slot fits per-layer with +1.2-1.8 GiB margin; 1M/4-slot is short and stages; 128k per-layer is ~36% faster than staged). QSA flush ranges per stage; `qsa_discard_pending` on cancel; `QSA_PF_NSP` flat cap 4 by default on A770 (8 for i4 DPAS); `PF_QSA_I4_DPAS`/`PF_QSA_I4_HPT=2` scalar fallback; i4 dense prefix `PF_ATTN_I4_DPAS`; verify direct `PF_QSA_VFY_DIRECT=1`.
- **Hardware/kernel facts**: Xe-HPG/A770 XMX supports INT4/INT2 DPAS datatypes (512 INT4/INT2 ops/clock vs 256 INT8; DPAS K=64 for INT4) and IGC/OpenCL exposes the mixed `intel_sub_group_i8_i4_matrix_mad_k32` builtin (Intel sample/docs call the 4-bit side u4; on this A770 compiler it consumes signed i4 nibbles—measured nibble 0xF multiplies as -1—so packed two's-complement KV rows are passed directly without +8 bias). Q4_K/TQ4_K-style formats still require nibble decode/scale handling (source Q4_K re-quant + register unpack, not int8 truncation), and the shipped grouped-u4 expert kernel currently expands nibbles to int8 for the int8 DPAS builtin. The QSA i4 DPAS kernel is 128-GRF by default: the same kernel at 256-GRF measured 5.48 ms vs 3.15 ms at 128-GRF on a 320-row prefill wave (occupancy 8→4 warps/EU dominates). int8 DPAS dense ~18–44 T-MAC/s depending shape; expert OCL DPAS effective ~7–10 T-MAC/s, core-only ~14; f16 DPAS prototype for experts slower; 256-GRF opt-in lowers occupancy; L2 16 MB; SLM budget 48 KiB; PCIe host H2D ~5–10 GB/s (two hops ~7GB/s full duplex); pipeline handoff uses 4 MiB chunks. Profiling/queue property 24× launch cost.
- **Host/API**: HTTP API has no auth; `--host` defaults loopback; URL media fetch needs `PF_MM_URL_FETCH=1` and public-address resolution (resolve, not string-match; redirects walked by hand). SSE cancel reaches producers via `ContentProviderResourceReleaser`; `serve_sse_chunked` wiring. Each child process one owner/one `waitpid`; worker unable to start exits 78 and is not retried; `compute_backend::synchronize()` must wait.
- **ONNX**: outer-scope copy per call and keep alive; `Loop` carried values device-resident and body inputs pinned; `CumSum` keeps axis; optional `Loop` trip count -1; bool is float 0/1 on device, 1 byte wire; `If` branch may declare outer-produced output; constants inside branch run as operators; `ScatterElements` index/data shapes; `GatherND` flat trailing run; `TopK` largest runtime input; `Split` sizes input since opset13; `HardSwish` no attrs, `HardSigmoid` alpha .2; broad flags name varying operand; `ConvTranspose` output_padding/shape; `Tile` int64 input; `Slice` keeps rank; `Concat` rank0 promotion; `Gemm` bias; integer device reductions in own type; op output type not always input; unimplemented operator in folded subgraph is error; dead graph output still buffer; `TopK` quadratic k hangs (60 s/page); `Cast` writes output width; rank0 no axis; `Loop` outputs final values+scans, condition input; guard band/per-op wait off by default.
- **Qwen4exp** silent defects: Q5_1 nibble halves, K=320/640 overflow generic 256-superblock GEMV, Q6 210B alignment, ple_conv1d `[kernel][channel]`, mode-1 tail head last token, host activation quantizer rounds scale f16, missing QSA ring/mads snapshot or dense-graph replay not re-arming deferred indexer update. PLE cold misses are page faults (not sync); `PF_Q4_PLE_PREAD` parallel pread keeps exact order/cache. `PF_Q4_HC_NOXN/INJCOMB` reconstruct residual; `PF_Q4_HC_MIXQ` is opt-in quantization approximation. MTP verify uses M-row single-read kernels; bundled Q5_K draft must use `gemv_group` not F32/Q8 kernels; default Q8_0 sidecar acceptance higher.

## Environment variables

Defaults; `=0` disables unless noted. Full per-subsystem switches are in design docs/18/23/27/17; current load-bearing defaults:

| area | variables |
|---|---|
| model/memory | `PF_Q4_PP` (unset auto-on eligible, `=0` off, `=1` force), `PF_Q4_PP_CHUNK` (1024; 512 only PC off), `PF_DENSE_NATIVE` (unset = profile `wt.dense_native`, on A770; `=0` legacy dense int8 conversion), `PF_DENSE_Q8_DNNL` (on; Q8_0 native store oneDNN grouped-int8 vs native DPAS A/B), `PF_Q4_DNNL_DEC` (unset auto: on when `rep.dnnl_int8` or any device native; A/B dense decode), `PF_Q4_U4_ALL` (off; uniform 4-bit routed gate/up+down store), `PF_Q4_U4_ALL_LS` (off; LS-affine pack within uniform), `PF_PREFIX_CACHE` (on), `PF_KV_MTP_ADAPT` (on; startup MTP KV downgrade f32/bf16/f16 -> i8 -> i4), `PF_PC_STATES` (8), `PF_Q4_DN_I8` (Q5/Q6 down int8 store, on), `PF_Q4_DN_I8_RESERVE_MB` (512), `PF_Q4_MTP_MEM_RESERVE_MB` (0), `PF_Q4_MTP_DRAFT_FILE` (auto-detect Q8 sidecar), `PF_Q4_MTP_I8GEMV` (on; dense draft path: Q8 sidecar verbatim / bundled Q5_K native k5t planes via `dense_k5_gemm_launch`, no int8 copy), `PF_KV_TYPE` (`i4/i8/bf16/f16/f32`, `K:V`), `PF_KV_ROT` (i4 K rotation on GPU), `PF_MAX_SLOTS` (16; recurrent state), `PF_CTX`, `PF_KV_CAP_MB` |
| qwen4exp prefill | `PF_GDN_DPAS` (on; chunked-prefill GDN DPAS recurrence, `=0` exact l16), `PF_XMX_F16_MIN_KEYS` (512), `PF_XMX_F16_MIN_M` (512), `PF_XMX_F16_BLK` (1024, unless A/B), `PF_QSA_SCORE_TILE` (2), `PF_QSA_DIRECT_V2` (on), `PF_QSA_PF_STAGED` (auto; dynamic free-memory vs full bank+reserve; 0/1 forces), `PF_QSA_PF_NSP` (4 default on A770), `PF_QSA_DIRECT` (on), `PF_QSA_XMX_F16` (on for sparse), `PF_Q4_SH_REUSE` (on), `PF_Q4_HC_NOXN` (on), `PF_Q4_HC_INJCOMB` (on), `PF_Q4_HC_MIXQ` (off), `PF_Q4_ROUTER_FUSE` / `PF_Q4_PLE_FUSE` (A770 on), `PF_Q4_CSR_ACTQ_FUSE` (on), `PF_Q4_DOWN_F32` (on) |
| decode/MTP | `PF_Q4_DEC_MROW_MIN` (20; batched decode rows at/above this use grouped experts; 0/33 restores per-pair decode), `PF_Q4_MTP_K` (profile default 4; CLI `--mtp N`), `PF_Q4_PLE_PREAD` (on; `=0` mmap, takes precedence over auto/uring), `PF_Q4_PLE_PREFETCH` (off), `PF_Q4_PLE_IOURING` (unset = auto: buffered pread when full RAM tier or `PF_Q4_PLE_PREFAULT=1`, else io_uring+O_DIRECT; `=0` force pread, `=1` force uring), `PF_Q4_PLE_IO_AUTO` (unset auto; `=0` restores legacy qwen pread when IOURING unset), `PF_DS41_ENGRAM_IOURING` (unset = auto: disk-backed 126 GiB table vs 32 GiB tier -> uring same as legacy; `=0/1` force), `PF_DS41_ENGRAM_IO_AUTO` (unset auto; `=0` legacy uring default), `PF_Q4_PLE_PARDEQ` (on), `PF_Q4_PLE_MINCORE` (off), `PF_Q4_PLE_DONTNEED` (on only cap0 by default), `PF_Q4_PLE_THREADS`/`_MAX_THREADS`/`_HIT_THREADS` (128/128/8), `PF_QSA_VFY_DIRECT` (on), `PF_Q4_MTP_HEAD_SPLIT/BATCH/ARGMAX` (on), `PF_Q4_MTP_CHAIN_GRAPH` (on), `PF_Q4_MTP_CHAIN_TIME`, `PF_Q4_MTP_TIME`, `PF_Q4_MTP_VTIME`, `PF_Q4_MTP_Q8MOE` (on only when all expert types 8-bit), `PF_Q4_MTP_COMMIT_BATCH` (16), `PF_Q4_MTP_EH_SHARED` (on), `PF_Q4_MTP_HEAD_ASYNC` (off), `PF_Q4_HEAD_Q8_FUSED` (off), `PF_Q4_GDN_CONV_SLOTS` (profile 128), `PF_Q4_HC_COOP`/`_COMBINE`/`_WGS` (A770 0/1/32; coop opt-in), `PF_Q4_FUSE_HCD` (opt-in), `PF_Q4_HC_PF`/`_PF_Q`/`_SILUQ`/`_INJECT_TOKS` (on/4), `PF_GREEDY_DEV_ARGMAX` (on), `PF_Q4_ARGMAX_DEV` (on; qwen4exp split-head device greedy readout, `=0` host fallback), `PF_Q4_DEC_GRAPH` (on), `PF_Q4_EPI_OVERLAP` (on; overlaps graph-replay epilogue with head-split GEMVs), `PF_QUEUE_PROF` (off on 2026.2+) |
| QSA / KV / prefix | `PF_QSA_SEL_DEV` (auto at qwen4exp `qsa_sel_dev_depth` 2048 = every sparse position; `PF_QSA_SEL_DEV=0`/`_DEPTH` explicit host fallback), `PF_QSA_I8_DP4A` (A770 on; query-quantized dp4a i8 K dot, 128k pp +12.9%, 0 confident flips), `PF_QSA_I4_DPAS` (A770 on; 32-key mixed s8×i4 DPAS K + f16 DPAS P×V, 2.09x prefill / 1.18x decode vs baseline, 0 spill), `PF_QSA_I4_HPT` (A770 2 scalar fallback heads/warp; `PF_QSA_I4_V2` profile i4 scalar V2 default 0), `PF_ATTN_I4_DPAS` (profile `attn.qsa_i4_dpas`, i4 dense-prefix hpg8 DPAS, =0 classic), `PF_ATTN_COMBINE_VEC` (off opt-in float2 flat combine), `PF_QSA_SCORE_P` (A770 32 else 64; score tile SLM), `PF_QSA_DEV_KPF1` (off; n_tok==1 device k-proj opt-in), `PF_QSA_IDX_GEMM`, `PF_QSA_UPD_BATCH_PAR` (on), `PF_QSA_TOPK_ROWS_FAST` (on), `PF_QSA_FLAT` (on), `PF_MM_URL_FETCH` (off), `PF_MM_URL_ALLOW_PRIVATE` (off), `PF_YARN` (off) |
| experts/native | `PF_Q4_DPAS_OCL` (A770 profile `moe.dpas_ocl=1`), `PF_Q4_DPAS_OCL_Q5_TILE4` / `_CB4_NOOFF` (A770 on; raw Q5 MT4/NT2 and off-free cb4 fused gate/up zebins), `PF_MOE_Q5_DP4A`/`PF_MOE_Q6_DP4A` (A770 on, BM64/BN128), `PF_Q4_GUQ_WG` (A770 1024), `PF_MOE_U4_FUSE` (A770 on), `PF_MOE_SB128` (A770 on), `PF_MOE_DOWN_I8` (governor), `PF_MOE_ROUTER_F32DNNL` (on), `PF_W4`/`PF_K5`/`PF_CB4` (on), `PF_DP4A`/`PF_DP4A_DEC` (on) |
| diagnostics | `PF_SERVER_TRACE_FILE=<path>` (server: append per-request vLLM-scheduler-schema termination trace for external harness checks), `PF_Q4_PHASE=1 PF_Q4_PHASE_PF=1`, `PF_Q4_SEGTIME=1 PF_Q4_SEGTIME_PF=1`, `PF_Q4_KTIME`, `PF_Q4_HCTIME`, `PF_Q4_TIME`, `PF_Q4_STEP_TIME`, `PF_Q4_MTP_STAGE_PROF`, `PF_MODEL_INFO`, `PF_DEVICE_INFO`, `PF_MEM_REPORT`, `PF_PF_PROGRESS` (on), `PF_PROMPT_FILE` (long benchmark files); diagnostics can add barriers/overhead — never quote them as clean throughput without subtracting/checking |
| ONNX/NPU | `PF_ONNX_DNNL` (1), `PF_ONNX_CONV_DNNL` (second sighting & N>=8), `PF_ONNX_MATMUL1X1`, `PF_ONNX_MM_DNNL_MIN`; NPU selected by `device: "npu"` / `--model id=path:npu` / `syi_onnx_create`; no OpenVINO linked |

## Quick verification

```bash
cmake --build build -j16
ctest --test-dir build -L hermetic --output-on-failure
python3 ci/check_arch_boundaries.py
python3 ci/check_kernel_coverage.py
ctest --test-dir build -R kernel_coverage --output-on-failure
./build/test_model_profile && ./build/test_arch_ops
./build/test_cpu_par_units ./build/test_q4_pp_units ./build/test_dev_profile
for t in test_cpu_elementwise_units test_cpu_attn_units test_cpu_gemv_units \
         test_cpu_moe_qsa_units test_cpu_q4_units; do ./build/$t; done
./build/test_kernel_units ./build/test_kernel_units_native ./build/test_kernel_units_attn2 \
  ./build/test_kernel_units_moe_qsa ./build/test_kernel_units_moe2
./build/test_moe_dpas_ocl ./build/test_q4_ple ./build/test_engram_cache
./build/test_q4_pp <35B.gguf>          # GPU/model: PP auto/serial, PC, MTP, gates
./build/test_q4_concurrent <35B.gguf>  # GPU/model: concurrent decode rows
./build/test_gpu_stages ./build/test_gpu_vs_ref ./build/test_forward
./build/test_decode_vs_prefill ./build/test_sched
./build/test_spec <27B.gguf> <dflash.gguf>          # margin oracle
./build/test_inkling2_spec <inkling2.gguf> <dspark.gguf>
./build/test_capi <model.gguf>; ./build/test_onnx_api <model.onnx> GPU
./build/test_embed_tokenizer; ./build/test_embed_bge <bge-m3.gguf>
clang-tidy -p build --extra-arg=-I/opt/intel/oneapi/compiler/2026.3/include \
  -checks='-*,misc-include-cleaner' <changed files>
```

Router-only changes (no GPU/model/SYCL):

```bash
cmake --build build --target sycl-infer-router test_router_config test_router_proxy \
  test_router_supervisor test_router_control -j16
ctest --test-dir build -R router --output-on-failure
ldd build/sycl-infer-router | grep -c sycl   # must be 0
cmake -S . -B build-router-only -DSI_ROUTER_ONLY=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-router-only -j16
```

Before finishing: run the relevant hermetic tests, kernel coverage, arch boundaries, profile tests, and targeted GPU tests for any changed kernel/model path; update design/performance docs in the same change and move superseded results to `docs/history/`.
