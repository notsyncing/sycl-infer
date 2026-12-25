# 设计 29：Bench CLI 与 Perplexity / Score

覆盖 `src/cli/bench.{h,cpp}`、`src/cli/perplexity.{h,cpp}`、`src/engine/score.cpp`、`src/common/score_math.h`，
以及引擎和 HTTP 为其提供的逐位置 logprob 接口。本文只描述当前实现与对外契约。

---

## 1. 命令总览

```bash
sycl-infer [common flags] bench [bench flags]
sycl-infer [common flags] perplexity [score flags]     # aliases: ppl, score
```

公共 flag 与 `gen`/`serve` 相同：`--model`、`--device`、`--ctx`、`--max-slots`、`--layer-map`、
`--kv-type`、`--engram-ram-mb` 等；`PF_*` 环境变量照常继承并写入结果元数据。两个命令都不走 HTTP。
日志只写 stderr；`--json` 时 stdout 只有一个 JSON 文档（不要 `2>&1` 混入结果）。

### 1.1 `bench` flag

| flag | 默认 | 含义 |
|---|---|---|
| `--json` | off | stdout 输出单个 `sycl-infer-bench-v1` JSON；失败时输出 `{"schema":...,"error":{...}}` 并非零退出 |
| `--pp N[,N...]` | `512` | 独立 prefill 单元（从新状态预填充 N 个 token） |
| `--tg N[,N...]` | `128` | 每个深度单元的 decode 步数 |
| `--depths D[,D...]` | `512` | decode 的上下文深度；prompt 长度 = `D - tg`，要求 `D > tg` |
| `--batch N[,N...]`（别名 `--concurrency`） | `1` | 0 初始上下文的并发 decode 行数；`N <= --max-slots` 且 `N <= 32` |
| `--sweep` | off | 预设矩阵：pp 512，tg 128，depths 512,4096,16384,65536,131072，batch 1,2,4,8,16,32；显式列表覆盖预设 |
| `--reps N` / `--warmup N` | `3` / `1` | 计入统计的重复次数 / 不计入统计的预热次数（cold 每次用不同首 token 的 fresh prompt；warm 至少 prime 一次） |
| `--prefix-cache on\|off`（别名 `--pc`） | 继承 profile/env | 显式覆盖进程的 PC 策略。PC off 时只测 cold 单元（warm 无意义），用于诊断 A/B |
| `--ctx N` | 自动 | 未给 `--ctx` 时按所选单元需要的最大长度自动选择并懒提交 KV blocks；显式 `--ctx` 小于需求时干净失败 |

`--sweep` 会运行很大矩阵；单进程单配置跑法仍是用单独进程只选需要的 `--pp/--tg/--depths/--batch`。
每个请求列表都与其它列表做笛卡尔积（decode 为 `depths × tg`）。不支持配置（如 `depth <= tg`、
`ctx` 不够、`N > max-slots`、`max_tokens` 非法）在 preflight 或运行前返回清晰错误并非零退出。

### 1.2 bench 单元语义

* **prompt 确定性**：内置 27 段固定文本 token 化为循环 filler；cold 单元每个 rep 替换首 token 为
  唯一的 normal-vocab nonce（使块 0 哈希不同，强制 cold），warm 单元固定同一 nonce 并在计入统计前
  prime 一次。结果带 `prompt_hash` / `prompt_hashes`。
* **PC 三件套**：每个序列用 `engine::pc_admit` 恢复（PC on）→ `zero_slot`（未命中）→
  `alloc_block/set_table` → `prefill_text/prefill_flush/sync_all` → `pc_commit` → decode →
  `pc_retire`。PC on 时 cold/warm 分为两个独立 cell；`cached_tokens` 记录代表 run 的命中 token 数。
* **prefill 单元**：只测 `prefill_text + prefill_flush + sync_all` 墙钟；tok/s = `pp / wall`。
* **decode 单元**：先按深度 prompt（`prompt_len = depth - tg`）预填，首 token 由 prefill 后 logits
  host argmax 得到；计时只含 `tg` 次 `decode_batch(N=1)` + `sync_all` + `fetch_logits` + host argmax；
  `prefill` 与 `decode` 各自给出 tok/s 与统计。
* **并发单元**：`pp = --pp 首值`，`tg = --tg 首值`；N 行各用独立 slot/块表和不同 nonce prompt。
  prefill 为 N 行串行预填墙钟之和（每行独立 table/slot），decode 为 `decode_batch(N)` + 同步 +
  逐行读 logits/argmax。aggregate tok/s = `N * tokens / wall`；per-stream = aggregate / N。
* **统计**：每 rep 计算 tok/s，报告 `best`（representative）、`median`、`mean`、`worst` 与 `runs`；
  次要指标 `ms_per_token`（best tok/s 的倒数）。
* **已知引擎宽度行为**：单设备 generic GEMM decode 的 `gemv_group` 只实例化 TB=1/8/16/32，其他行数
  （N=2、4 等）落到 TB=32 的 padding 路径，这是当前引擎的实测行为，bench 原样报告而不隐藏；
  模型自有 decode（如 qwen4exp）走自己的 M-row 内核。published performance 必须 PC-on 且同时报告
  cold/warm；PC-off 仅诊断。
* **MTP**：本 CLI 只测普通 decode；MTP 性能仍用 `gen --mtp`/`test_spec` 路径，不在 bench 内。

### 1.3 bench JSON schema (`sycl-infer-bench-v1`)

顶层：`schema`, `command`, `timestamp`, `model{path,name,architecture,file_type,quant,n_layer,n_embd,n_vocab}`,
`build{git_rev,git_short,build_type,aot}`, `config{ctx,max_slots,kv_type,layer_map,engram_ram_mb,
prefix_cache,warmup,reps,pp,tg,depths,batch,backend,env{PF_*}}`, `gpu_memory[{index,name,total_bytes,
free_bytes,driver_free_bytes,used_bytes,kv_bytes}]`, `prompt{source,first_token}`, `cells[]`。

每个 cell 至少有 `mode`（`pp`/`decode`/`concurrency`）、`kind`（`cold`/`warm`）、`n`、`depth`、`pp`、`tg`、
`prompt_tokens`、`gen_tokens`、`prefix_cache`、`cached_tokens`（或并发 `cached_tokens_total` /
`cached_tokens_per_stream`）、`tok_per_s`、`stats{best,median,mean,worst,runs}`、`ms_per_token`。
decode 另有 `prefill`/`decode` 子对象（含 `tok_per_s`、`stats`、`ms_per_token`、`tokens`）；
concurrency 另有 `prefill_aggregate`、`prefill_per_stream`、`decode_aggregate`、`decode_per_stream`、
`decode_ms_per_step`、`ms_per_token_per_stream`。

Illustrative truncated sample（远程 smoke，非性能表数字）：

```json
{"schema":"sycl-infer-bench-v1","command":"bench","timestamp":1798180000,
 "model":{"path":".../Qwen3.5-0.8B-Q4_K_M.gguf","architecture":"qwen35","quant":"Q4_K_M","n_layer":24,"n_embd":1024,"n_vocab":248320},
 "build":{"git_rev":"b1-0000001","git_short":"0000001","build_type":"Release","aot":true},
 "config":{"ctx":512,"max_slots":16,"kv_type":"i8","layer_map":"","engram_ram_mb":-1,"prefix_cache":true,"warmup":1,"reps":1,"pp":[64],"tg":[8],"depths":[128],"batch":[1]},
 "gpu_memory":[{"index":0,"name":"Intel(R) Arc(TM) A770 Graphics","total_bytes":16227786752}],
 "cells":[{"mode":"pp","kind":"cold","n":1,"depth":0,"pp":64,"tg":0,"prompt_tokens":64,"gen_tokens":0,
           "prefix_cache":true,"cached_tokens":0,"suffix_tokens":64,"tok_per_s":2960.7,
           "stats":{"best":2960.7,"median":2960.7,"mean":2960.7,"worst":2960.7,"runs":[2960.7]},"ms_per_token":0.34},
          {"mode":"decode","kind":"warm","n":1,"depth":128,"pp":120,"tg":8,"cached_tokens":96,
           "prefill":{"tok_per_s":5994.3,"stats":{...}},"decode":{"tok_per_s":84.4,"stats":{...},"ms_per_token":11.84}}]}
```

---

## 2. Perplexity / Score

### 2.1 语料与窗口语义

* **语料**：`--corpus <file>` 可重复。扩展名 `.jsonl`/`.ndjson` 按 JSONL 读取：每行对象取
  `text`（或 `prompt`），可选 `category`（默认 `default`）和 `id`（默认 `path:line`）。其他文件按
  plain text 读取：空行分段的段落各自成为一个 document，category=`default`，id=`path:line`。
* **tokenizer / BOS / 首 token**：用 GGUF tokenizer `encode(text, parse_special=true)`；**不自动加 BOS**。
  每个窗口（长度 `ctx`）的第 0 个 token 只作上下文、不计 NLL；位置 `1..len-1` 计分，位置 i 的目标
  是 `tokens[i]`，分布来自位置 `i-1` 的 logits。单 token 窗口计 0 个 token。
* **窗口与状态重置**：document 按非重叠 `ctx`-token 窗口切分（`--ctx` 同时是引擎 `max_seq` 与窗口
  大小）。每个窗口调用 `engine::score_tokens`，它在锁内 `reset_single()`（清空所有 slot 的
  GDN/conv 递推态、QSA 镜像、step_info、PC tracking）与重新分配块表、预填、流式 head、释放块。
  因此文档之间、窗口之间完全确定且互不污染。`--max-tokens N`（>0）先把每个 document token 列表
  截断到 N 个 token；0 表示不截断。截断后的 BPB 字节数用保留 token 的 piece 长度和，未截断用
  document 原始 UTF-8 字节数。
* **无采样**：评分路径不调用 sampler；全程 greedy/全分布 logprob。
* **公式**：NLL（nats）为所有计分位置 `-log p(target)` 之和；`PPL = exp(NLL / scored_tokens)`；
  `BPB = NLL / (ln(2) * bytes)`。per-document / per-category / overall 都按各自的和再算。

### 2.2 流式带限 LM head（不落整块 logits 矩阵）

`engine::score_tokens(tokens, band_rows, cb)`：

1. 校验 `tokens.size() <= max_seq`、模型支持 scoring（generic plan 或 arch_ops `score_prefill`；
   没有 hook 的 model-owned forward 明确报不支持）。
2. `reset_single()`、分配 `ceil(n/32)` 个 KV block、`set_table(0, blocks)`。
3. generic 路径按 `batched_prefill_fit` 优先 mode-2 预填（CPU/尾部用 mode-1），每次前向后用
   `score_head_hidden(d_xnorm, chunk, pos)`；model-owned qwen4exp 走 `arch_ops::score_prefill`
   调 `q4_prefill_text`。scoring 激活时 q4 强制关闭 head_single（HC 最终 mixer 覆盖所有行）、
   强制串行（PP gate 新增 `reason::scoring`，不走两阶段 pipeline）；正常 prefill/decode/MTP/PC
   路径在 scoring 关闭时没有任何变化（`score_active_` 仅由 `engine::score_tokens` 在锁内临时
   置位）。注意：大窗口多 chunk 的 GPU oneDNN 路径在不同进程间可能有极小浮点漂移
   （实测同命令重复 dump 在 2048-token chunk 上偶发 max|Δlogp| ~0.1–0.4、top-1 相同、
   PPL 变化 <0.01%）；小窗口/单 chunk 可逐位复现。因此 reference 对比应固定模型、协议、
   chunk/stride/chunks，并把对比阈值按后端数值噪声理解。
4. `score_head_hidden` 每 `band_rows`（1..64，默认 32）行做一次 LM head：优先 oneDNN int8/w4 head
   store（按 host key 与 `wkey` 依次尝试），否则逐行 `gemv_group` 回退；每个 band D2H 到 pinned
   host 缓冲后回调，回调消费完即可丢弃，峰值显存为 `band_rows * vocab * 4`（band<=32 复用
   `d_logits/h_logits`；>32 懒分配专用缓冲）。回调拿到的是 `pos0..pos0+nrows-1` 位置的 logits，
   调用方用位置 `p` 预测 `tokens[p+1]`。
5. 退出时恢复 scoring 标志并释放块。HTTP `prompt_logprobs` 与 CLI 共用此接口。

`src/common/score_math.h` 提供纯数学：`analyze_row`（数值稳定 log-softmax、target logprob/rank、
top1/top2/margin、top-k，tie 按 id 升序）、`topk_kl_js`、`split_windows`、`ppl_from_nll`、
`bpb_from_nll`、`is_near_tie_margin`。

### 2.3 flag 与 dump

| flag | 含义 |
|---|---|
| `--corpus <file>` | 见上；至少一个 |
| `--ctx N` | 引擎最大序列长度 + 窗口大小（未给时沿用引擎默认 20480） |
| `--chunk-rows N` | LM-head band 行数，1..64，默认 32 |
| `--max-tokens N`（别名通用 `--max-tokens`） | 每个 document 截断 token 数；未给或 0 = 不限 |
| `--topk N`（别名 `--dump-topk-n`） | 每位置 top-k 项数 0..64，默认 20 |
| `--dump-logp <file>` | JSONL；写 meta 头/尾与每个计分位置的完整 row（含 top-k） |
| `--dump-topk <file>`（别名 `--dump-topk-file`） | 同 schema 的 JSONL（可与 logp 不同文件；不能与 `--dump-logp` 同路径） |
| `--reference <file>` | 读入一个 dump（`--dump-logp` 或 `--dump-topk` 产生）逐位置对比；同一次 run 生成的 dump 可复用给多个 candidate |
| `--protocol <name>`（别名 `--llama-perplexity`） | `document`（默认，行为/JSON 与既有完全一致）或 `llama-perplexity`（llama.cpp v1/v2 协议，见 §2.6） |
| `--ppl-stride N` | 仅 `llama-perplexity`：`N>0` 选 llama.cpp v2；有效 eval ctx = `--ctx + N/2`，每 chunk 评最后 N 个 token |
| `--chunks N` | 仅 `llama-perplexity`：最多 N 个 chunk（默认 -1 = 全部） |
| `--json` | stdout 输出 `sycl-infer-score-v1` JSON（失败时 JSON error） |

Dump JSONL 每行：`{"schema":"sycl-infer-score-v1","type":"meta","final":false,...}` 配置头；
position 行：
`{"type":"position","doc":0,"id":"...","category":"default","window":0,"position":12,
"token":123,"logprob":-1.23,"top1":45,"top1_logprob":-0.5,"top2_logprob":-0.9,"margin":0.4,
"topk":[{"id":45,"logprob":-0.5},...]}`；结尾 `final:true` meta 带 `nll/scored_tokens/ppl/bpb/
total_bytes`。`--reference` 只依赖 position 行与可选 meta totals；缺 top-k 时 KL/JS 报 unavailable。

### 2.4 参考对比指标

按 candidate 输出顺序与 reference position 行对齐（不匹配的 token 计入 `token_mismatch`）：

* `matched`、`token_mismatch`、`reference_unused_rows`
* `mean_dlogp`、`mean_abs_dlogp`、`max_abs_dlogp`：目标 token logprob 差（candidate - reference）
* `nll_delta`、`ppl_delta`、`bpb_delta`，并给出 `candidate`/`reference` 的 nll/ppl/bpb/scored_tokens/bytes
* **top-k KL/JS（nats，state formula）**：取 candidate 与 reference top-k id 的交集 `U`，把两者的
  分布限制到 `U` 后各自归一化（交集外的 id 不视作 0 概率项）：`p_i ∝ exp(lp_c(i))`,
  `q_i ∝ exp(lp_r(i))`；`KL(p||q)=Σ p_i ln(p_i/q_i)`；`JS=0.5 KL(p||m)+0.5 KL(q||m)`，
  `m=(p+q)/2`。交集为空/质量下溢时跳过该位置；报告 `topk_kl{mean,max,positions}` 与
  `topk_js{...}`。同一次计算/相同 dump 的 KL≈0（实测精确 0）。
* `top1_agreement`：candidate/reference top1 相同比例；
* **margin buckets / flips**：用 reference 的 `margin = top1_logprob - top2_logprob` 分桶：
  near-tie `< 2`，confident `>= 2`；`flips` 为 top1 改变的位置数，`flips_near_tie`、
  `flips_confident`、`flips_near_tie/confident` 为各自桶内 flip 数与 rate；
* `first_divergence`：第一个 top1 id 改变的位置 `{doc,position,reference_top1,candidate_top1}`；
  没有则为 null。

### 2.6 `--protocol llama-perplexity`（与 llama.cpp `llama-perplexity` 对齐）

默认 `document` 协议完全不变。`--protocol llama-perplexity`（或 `--llama-perplexity`）复刻
llama.cpp `tools/perplexity/perplexity.cpp` 的 v1（无/0 stride）与 v2（stride>0）：

* **语料**：仅接受**单个** raw 文本 `--corpus <file>`；多个 corpus 或 `.jsonl`/`.ndjson` 报错。
  读取原始字节后按 llama.cpp `-f/--file` 的语义**去掉恰好一个尾随 `'\n'`**（`strip_llama_prompt_newline`），
  再无分段地 tokenize（`parse_special=true`）。`--max-tokens >0` 可在 stream 级别截断（默认 0，不截断）。
* **tokenizer/BOS**：使用 GGUF tokenizer 元数据 `tokenizer.ggml.add_bos_token`（缺失时遵循
  llama.cpp 默认：`tokenizer.ggml.model=llama` 或若干 pre 类型为 true，否则 false）与
  `tokenizer.ggml.bos_token_id`（缺失时 BPE/gpt2 默认 11，其余 1）。`add_bos=true` 时在整条
  token stream 开头**加一次 BOS**（等同 `common_tokenize(..., add_special=true)`）。`add_eos=true`
  在 llama.cpp perplexity 中会断言失败，故本协议明确报错。
* **v1（stride=0）**：要求 `N_tokens >= 2*ctx`，否则干净报错（同 llama.cpp）。`n_chunk_max =
  floor(N_tokens / ctx)`，`n_chunk = chunks<0 ? n_chunk_max : min(chunks, n_chunk_max)`。
  每个 chunk：`start=i*ctx`；准备 `cal_chunk=ctx` 的 forward 输入；若 `add_bos` 把输入 position 0
  替换为 BOS（llama.cpp v1 语义；chunk 0 的 stream[0] 已是 BOS 时等价）；`score_tokens` 调用会
  重置全部引擎状态/KV/递推态后预填；只取 logits 行 `ctx/2 .. ctx-2`（`first=ctx/2`），目标为
  原 stream 的 `start + j + 1`，即每 chunk 计 `ctx - first - 1` 个 token。`NLL`/PPL 按这些位置
  累加；`uncertainty = PPL * sqrt((mean(v^2)-mean(v)^2)/(count-1))`，`v=-log p(target)`（与
  llama.cpp "Final estimate: PPL = X +/- Y" 公式一致）。
* **v2（stride>0）**：`eval_ctx = ctx + stride/2`（llama.cpp main 的 context 调整；engine
  `max_seq` 自动提升到该值），要求 `N_tokens >= 2*eval_ctx` 且 `stride < eval_ctx`。
  `n_chunk_max = ceil((N_tokens - eval_ctx)/stride)`；`start=i*stride`；只取 logits 行
  `eval_ctx-stride-1 .. eval_ctx-2`，评最后 `stride` 个 token。forward 输入保持 tokenized
  chunk 原样（匹配 llama.cpp v2 分支：其 host 侧 BOS 替换发生在 decode 之后，不影响 logits）。
* **输出**：JSON 顶层仍为 `sycl-infer-score-v1`，新增 `"protocol":"llama-perplexity"` 与
  `"llama_perplexity": {user_ctx, ctx, calc_chunk, stride, stride_mode, chunks, chunks_max,
  chunks_limit, add_bos, bos_id, bos_prepended, token_count, text_tokens, first, count_per_chunk,
  count, scored_tokens, nll, nll2, nll_mean, ppl, ppl_std, uncertainty, chunks_detail[...]}`；
  `overall` 也带 `ppl_std/uncertainty`；`documents`/`categories` 为单条 raw file 记录。
  表格首行打印 `protocol=llama-perplexity ... ppl=%.4f +/- %.5f`。默认 `--ctx` 在 llama 协议下
  为 512（同 llama-perplexity），显式 `--ctx`/`PF_CTX` 覆盖。
* **dump/reference**：`--dump-logp`/`--dump-topk` 每行额外带 `chunk/chunk_start/logits_row`，
  `position` 是原 stream 的绝对目标索引（v2 重叠窗口下同 position 可出现多次，按输出顺序对齐；
  因此 reference 应使用同协议、同 stride/chunks 的 dump）；`--reference` 对比、KL/JS/flips/
  首分歧继续工作。
* **对比实测（远程 Qwen3.5-0.8B-Q4_K_M，wiki.test.raw 1,290,590 bytes，SHA256
  `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`，tokens=297194）**：
  v1 `-c 2048 -b 2048 --chunks 8` llama `13.7975 ± 0.45551` vs 本工具 `13.7543 ± 0.45357`
  （ΔPPL −0.0432，count 8184、chunks 8/145 一致）；v2 `--ppl-stride 512 --chunks 8`
  llama `20.3036`（calc_ctx 2304，count 4096、chunks 8/576）vs 本工具
  `20.2266 ± 0.95644`（ΔPPL −0.0770）。token 数、BOS/add_bos、chunk 选择、count 与
  llama header token 逐 token 一致；剩余 PPL 差异来自不同后端量化 GEMM 的数值误差。

### 2.5 JSON schema (`sycl-infer-score-v1`)

顶层：`schema, command:"perplexity", timestamp, model, build, config{ctx,window,chunk_rows,topk,
max_tokens,bos_rule,window_rule,env}, corpus{files,documents,tokens,scored_tokens,bytes},
overall{documents,tokens,scored_tokens,bytes,nll,ppl,bpb}, documents[{index,id,category,tokens,
scored_tokens,bytes,nll,ppl,bpb}], categories[{category,documents,tokens,scored_tokens,bytes,nll,ppl,bpb}],
dumps{logp,topk,topk_n}, reference{...}|null`。

Illustrative sample：

```json
{"schema":"sycl-infer-score-v1","command":"perplexity","model":{"path":"...","architecture":"qwen35","quant":"Q4_K_M"},
 "config":{"ctx":256,"window":256,"chunk_rows":32,"topk":20,"max_tokens":0,
           "bos_rule":"no automatic BOS; the first token of every window is context-only and unscored",
           "window_rule":"non-overlapping ctx-token windows; fresh engine state reset per window"},
 "overall":{"documents":6,"tokens":120,"scored_tokens":114,"bytes":655,"nll":576.1645,"ppl":156.6596,"bpb":1.2690},
 "categories":[{"category":"prose","documents":2,"tokens":30,"scored_tokens":28,"nll":127.989,"ppl":96.644,"bpb":1.176}],
 "reference":{"matched":114,"token_mismatch":0,"mean_abs_dlogp":0.0,"max_abs_dlogp":0.0,
              "nll_delta":3.4e-13,"ppl_delta":5.7e-13,"bpb_delta":8.9e-16,"top1_agreement":1.0,
              "flips":0,"flips_near_tie":0,"flips_confident":0,
              "topk_kl":{"mean":0.0,"max":0.0,"positions":114},"topk_js":{"mean":0.0,"max":0.0,"positions":114},
              "first_divergence":null}}
```

---

## 3. HTTP / OpenAI 兼容接口（Giraffe score-reply）

两者都在 `src/server/server.cpp`；请求解析/响应构建的纯函数在 `request.{h,cpp}` /
`response.{h,cpp}` 并由 hermetic 单测覆盖。`/tokenize` 与带 `prompt_logprobs` 的 completion 在
engine 锁/调度器 quiesce 保护下运行，不改变无新字段时的既有行为。

### 3.1 `POST /tokenize`（别名 `/v1/tokenize`）

请求：`{"model": <可选>, "prompt": "<string>", "add_special_tokens": <bool, 可选>,
"return_token_strs": <bool, 可选>}`。
本 tokenizer 从不自动添加 BOS/EOS；prompt 中已有的特殊 token 总是按 GGUF 表解析，
`add_special_tokens` 仅作兼容接受。响应：

```json
{"count":7,"tokens":[760,6511,314,9338,369,11751,13],"max_model_len":1024,
 "token_strs":["The"," capital"," of"," France"," is"," Paris","."]}
```

`token_strs` 仅在 `return_token_strs:true` 时出现；`model` 存在时按 `model_id_accepted` 校验，未知模型 404。

### 3.2 `POST /v1/completions` scoring 契约

触发条件：body 含非 null `prompt_logprobs`（整数 N，0..64；bool 兼容 true=1/false=0）。要求
`max_tokens:0`（或 `max_completion_tokens:0`）、非流式、`best_of <= n`；`n` 可重复输出同一份
score choice。其余请求（无 `prompt_logprobs`）完全走原生成/流式路径（`max_tokens:0` 在无该字段时
仍保持历史上的“回退默认长度”行为）。

评分路径：关闭调度器准入并排空存量（`scheduler::quiesce`，30s 超时则 503）→ 对每个 prompt 调
`engine::score_tokens`（band 32）→ row 0 为 `null`，row i（i>=1）用位置 i-1 的 logits 对目标
`prompt_token_ids[i]` 计算 `{ "logprob", "rank", "decoded_token" }`（target 永远在 row 中，再加
top-N 项，键为 token id 字符串）。`choice` 返回：

* `index`, `text:""`（即使 `echo:true`；Giraffe 要求空文本）, `finish_reason:"length"`, `logprobs:null`
* `prompt_logprobs`: 长度 = prompt token 数的数组，row 0 为 null，其余为 token id 键对象
* `prompt_token_ids`（`return_token_ids:true` 时）与 `token_ids:[]`
* `prompt_token_strs`（`return_token_strs:true` 时）
* 顶层 `usage`（completion_tokens=0，缓存命中 0）、`id/object/created/model/system_fingerprint/timings`
  与既有 completion 响应一致。非有限/极低 logprob 夹到 `-9998`，保证 vLLM 形状且满足
  `-9999 < lp <= 0`。

错误：`stream:true` → 400 `stream is not supported with prompt_logprobs`；`max_tokens != 0` →
400 `prompt_logprobs requires max_tokens=0`；`best_of > n` → 400 `best_of is not supported with
prompt_logprobs`；非法 N/字段类型 → 400 invalid_request_error。

Giraffe 的 `score-reply` 会先 `/tokenize` 校验 prompt/continuation 边界，再发 `echo:true,
max_tokens:0, prompt_logprobs:1, return_token_ids:true` 的 completion 请求并对同一 replay 重复
打分；本实现已用 Giraffe `score-reply --preview` 与真实 live replay 验证（两次得分逐位相同）。

### 3.3 既有行为回归

`tests/server/test_request_parse.cpp` 与 `tests/server/test_response_json.cpp` 增加：
`parse_tokenize_request`、`parse_prompt_logprob_request`、`completion_zero_max_tokens`、
`tokenize_response_json`、`prompt_logprob_row_json` 的断言，并显式断言无 `prompt_logprobs` 时
`parse_params({"max_tokens":0})` 仍是 256。
