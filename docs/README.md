# sycl-infer 设计文档

本目录是 `sycl-infer` 的架构设计与各功能设计文档。文档以源码为准，关键结论标注对应的源文件与
符号（部分带行号；行号在同一次全量同步中更新）；遇到与注释冲突时，以代码实现为准。

**正文只描述当前代码，历史在 `docs/history/`。** 已被替换的设计、旧的测量数字和一次性诊断结论归档在
[`history/qwen4exp-performance.md`](history/qwen4exp-performance.md)、
[`history/qwen4exp-design.md`](history/qwen4exp-design.md) 以及各文档末尾的“历史记录 / History”节
（`PERFORMANCE.md` 是 §11），不混进当前状态的叙述里。最近一次全量同步：
2026-12-21（qwen4exp/MTP/长上下文优化后的文档重写与历史归档：PERFORMANCE §5、design/18、design/03–04、hardware/arc-a770）。

## 阅读顺序

| 顺序 | 文档 | 内容 |
|---|---|---|
| 1 | [architecture.md](architecture.md) | 总体架构、模块划分、运行时对象模型、数据流、线程模型、设备内存布局、命令行 flag、MTP 路径、全局不变量 |
| 2 | [design/01-model-loading.md](design/01-model-loading.md) | GGUF 解析、内存映射、架构注册表（qwen35/qwen35moe/qwen4exp/qwen2vl）、张量绑定（含 MTP/NextN 头）、权重一次性上传与主机页回收、CLI 参数 |
| 3 | [design/02-quantization.md](design/02-quantization.md) | ggml K-quant 布局、SIn int8 权重格式、原生位宽存储（u4 / 5-bit / codebook 4-bit / 2-bit）、DP4A 数学、激活量化（`do_split`）、oneDNN 路径 |
| 4 | [design/03-kernels.md](design/03-kernels.md) | 各 SYCL kernel 的设计与数据布局：norm/embed/gemv/nat_gemm/MoE 专家 GEMM（grouped dp4a 与它的 decode tile）/attn（含 oneDNN int8 prefill attention）/qk-rope/conv/gdn/gated-norm/vit/at/MTP，以及设备 profile 如何提供形状 |
| 5 | [design/04-engine.md](design/04-engine.md) | `engine` 编排、`seg_plan`、`record_forward`、SYCL command graph、prefill/decode、连续批处理、多设备分层交接、MTP/NextN 投机解码 |
| 6 | [design/05-kv-cache.md](design/05-kv-cache.md) | 分页 KV cache、动态虚拟内存块池、KV 存储类型与 K/V 独立定尺、块分配器、池的定尺 |
| 7 | [design/06-prefix-cache.md](design/06-prefix-cache.md) | 跨请求前缀缓存、链式哈希、递归状态检查点、VRAM/RAM/磁盘三层 LRU |
| 8 | [design/07-sampler.md](design/07-sampler.md) | 采样算法：penalty、temperature、top-k/top-p/min-p、`logit_bias`、logprobs、随机数与可复现性 |
| 9 | [design/08-tokenizer.md](design/08-tokenizer.md) | GPT-2 byte-level BPE、特殊 token、chat template |
| 10 | [design/09-server.md](design/09-server.md) | OpenAI 兼容 HTTP 服务（chat/completions/models、reasoning_content、工具调用、logprobs、usage 缓存统计）、连续批处理调度器、SSE 流式、CORS、字段级支持矩阵 |
| 11 | [design/10-multimodal.md](design/10-multimodal.md) | 图像预处理、统一的视觉编码器（host/device，`model_profile::vision` 选 qwen3vl/qwen2vl）、紧凑 mmproj 上传、ILP attention、M-RoPE 组装 |
| 12 | [design/11-qwen35-model.md](design/11-qwen35-model.md) | Qwen3.5 混合架构（Gated DeltaNet + full attention）的加载与执行 |
| 13 | [design/12-build-and-testing.md](design/12-build-and-testing.md) | 构建系统（含 AOT）、测试矩阵、验证流程、调试手册（27B 案例分析）与经验教训、实测数字的归档位置 |
| 14 | [design/13-audio-video.md](design/13-audio-video.md) | 音频与视频输入：解码、音频编码塔、视频/音频 M-RoPE、混合 prompt 装配 |
| 15 | [design/14-dflash2.md](design/14-dflash2.md) | DFlash2 块草稿器：块扩散前向、动态卷积、selector lattice、verify 定价、与参考实现逐元素对比 |
| 16 | [design/15-moe-ncmoe.md](design/15-moe-ncmoe.md) | MoE 架构加载（每层混合量化）、路由专家的 grouped dp4a GEMM（以及 **decode 自己的 tile**）、ncmoe 专家切分（GPU 固定部分 / CPU 可变部分）、disk→RAM→VRAM 三级专家缓存 |
| 17 | [design/16-router.md](design/16-router.md) | 多模型路由进程：JSON-with-comments 配置文件与模型注册表、JSON-RPC 控制面（模型身份/设备显存/优雅停机）、HTTP/SSE 数据面代理、worker 生命周期与显存预算的实测准入、远程 worker、Docker 部署 |
| 18 | [design/17-onnx-service.md](design/17-onnx-service.md) | 文档流水线的 ONNX 模型服务：自研的 ONNX protobuf 解析、常量折叠与算子融合（BatchNorm/激活融进卷积）、算子库与 SYCL kernel、执行器的内存计划、二进制线协议与 HTTP 端点 |
| 19 | [design/18-qwen4exp.md](design/18-qwen4exp.md) | Qwen3.8-Flash-Next（`qwen4exp`）：split GGUF 装载、hyper-connections、PLE/engram 缓存、QSA 主机选择器、每专家 LRU + 两遍预填充、K%256 的 down 规则与实测吞吐 |
| 20 | [design/19-c-api.md](design/19-c-api.md) | 嵌入式 C ABI：句柄/生命周期、批量窗口与 FIFO 排队、多线程提交、请求隔离、停止串/超时/取消、ABI 版本与错误模型、与现有 `engine`/`scheduler` 的映射 |
| 21 | [design/20-python-binding.md](design/20-python-binding.md) | Python binding 与 wheel：ctypes（v0.1）、流式/批量 API、setuptools、SYCL/oneDNN/oneAPI runtime 打包、JIT/AOT wheel、doctor |
| 22 | [design/21-mineru-qwen2vl.md](design/21-mineru-qwen2vl.md) | MinerU2.5 / Qwen2-VL 解码器（`qwen2vl`）：head_dim 64 的 classic attention、无 QK norm/门的 q 布局、Q5_0、视觉塔（patch 14 / 80 维头 / quick_gelu / 2D RoPE / 保序 ILP attention）、MinerU 两步抽取与特殊 prompt、性能历史 |
| 23 | [design/22-pipelines.md](design/22-pipelines.md) | **请求级 Pipeline 机制**：`src/pipeline/` 接口与注册表、准入规则（进程内状态/实测收益/资源账本）、worker 的 `/v1/pipelines/{id}/run`、router 的专用代理、与 `/v1/models`/`/v1/chat/completions` 的边界；MinerU 明确不是 pipeline，迁到 `tools/mineru/` |
| 24 | [design/23-deepseek41.md](design/23-deepseek41.md) | **DeepSeek-V4.1-Flash（`deepseek41`）**：MLA 注意力（K==V、512 宽、64 头）、组共享压缩 KV、两级 DSA 索引、4 流 mHC、Engram、384 专家 sqrt-softplus 路由；loader/hparams、model profile、host 前向与增量 DecState、前缀缓存、`deepseek41v` 视觉塔、GPU 内核（IQ2 GEMV / MLA / mHC / ops）与不变量 |
| 25 | [design/24-arch-modules.md](design/24-arch-modules.md) | **架构模块契约**：`src/model/`（文件是什么）与 `src/engine/`（怎么运行）的分层、每架构两层的目录、`kLoaders[]`/`kArchOps[]` 注册表、`arch_hparams`/`arch_layer`/`arch_model_extras` 数据模型、`model_profile` 与 `arch_ops` 的分工、新增 generic-plan / model-owned 架构的步骤，以及边界门禁与 `test_arch_ops` |
| 26 | [design/25-embeddings.md](design/25-embeddings.md) | **Embedding 模型（GGUF BERT / BGE-M3）**：独立的 SentencePiece tokenizer、GGUF→ONNX 图构建、CPU/GPU/NPU 三后端执行、CLS/mean 池化与 L2 归一化；`/v1/embeddings`、`embed` CLI、`syi_model_embed`，以及 NPU 的 opset1 限制与不变量 |
| 27 | [design/26-research.md](design/26-research.md) | **Research-only FFN C API**：`sycl_infer_research.h` 与 `research/` 的激活捕获 / top-K pattern / 0-1 相似度三层接口；刻意独立于推理 ABI |
| 28 | [design/29-bench-score.md](design/29-bench-score.md) | **Bench CLI、Perplexity/Score 与 HTTP score 契约**：`bench`（pp/tg 深度矩阵、PC cold/warm、并发 N、JSON/表格/元数据）、`perplexity`/`ppl`/`score`（窗口/NLL/PPL/BPB、banded LM-head 流式 logprob、`--protocol llama-perplexity` v1/v2/BOS/`--ppl-stride`/`--chunks`、dump/reference 对比 KL/JS/flips/margin 桶）、`/tokenize` 与 `/v1/completions` `prompt_logprobs` |
| 29 | [PERFORMANCE.md](PERFORMANCE.md) | **实测性能表**：prefill / decode 按上下文深度与 batch size 的吞吐，按模型、按投机解码路径；每个数字都带硬件、构建、harness 与复现命令 |
| 30 | [hardware/arc-a770.md](hardware/arc-a770.md) | **Intel Arc A770（DG2 / Xe-HPG）硬件与调优指南**：架构、缓存/带宽、双卡拓扑、LLM roofline、qwen4exp/MTP/长上下文实测经验、死胡同与 checklist（区分文章事实与仓库实测） |

面向使用者的说明：

* [guides/c-api.md](guides/c-api.md) — 如何构建/链接 C 库，单请求、流式、批量、多线程示例，调参与排查。
* [guides/python.md](guides/python.md) — 如何安装/构建 wheel，Python 快速开始、批量、线程、chat、doctor 与故障排查。
* [guides/onnx-inprocess.md](guides/onnx-inprocess.md) — 进程内 ONNX executor（`libsycl_infer_onnx`）的用法。

## 快速定位

* 想新增一个模型架构 → [design/24-arch-modules.md](design/24-arch-modules.md)、[design/01-model-loading.md](design/01-model-loading.md)、[design/11-qwen35-model.md](design/11-qwen35-model.md)
* 想新增一个 kernel（GPU 或 CPU）→ [design/03-kernels.md](design/03-kernels.md)、[design/12-build-and-testing.md](design/12-build-and-testing.md)
* 想新增一张 GPU 卡的调优，或改 launch 形状 → [architecture.md §11](architecture.md)、[design/03-kernels.md §1.3](design/03-kernels.md)、[hardware/arc-a770.md](hardware/arc-a770.md)
* 想在 Arc A770 上调 kernel / 改 occupancy、load 宽度、融合、command graph 或长上下文路径 → [hardware/arc-a770.md](hardware/arc-a770.md)、[design/03-kernels.md](design/03-kernels.md)、[PERFORMANCE.md](PERFORMANCE.md)
* 想加图像/视频/音频输入 → [design/10-multimodal.md](design/10-multimodal.md)、[design/13-audio-video.md](design/13-audio-video.md)
* 想动视觉塔（`vit_attn` 形状、紧凑上传、oneDNN 线性层）→ [design/10-multimodal.md](design/10-multimodal.md)、[design/03-kernels.md §12](design/03-kernels.md)
* 想跑 MinerU 的两步抽取 → [design/21-mineru-qwen2vl.md](design/21-mineru-qwen2vl.md)、`tools/mineru/`（[design/22-pipelines.md](design/22-pipelines.md) 说明为什么它不是 pipeline）
* 想新增一条请求级多步流程（不只是单次 chat）→ [design/22-pipelines.md](design/22-pipelines.md)
* 想跑 MinerU 参考客户端/复现页面输出 → `tools/mineru/`（独立二进制 `sycl-infer-mineru`）
* 想理解图捕获与模式 0/1/2 → [design/04-engine.md](design/04-engine.md)
* 想看设备选择 / CPU 后端 / 多设备（`--device`、`--layer-map`）→ [architecture.md §11](architecture.md)、[design/04-engine.md §11](design/04-engine.md)
* 想动权重存储（u4 / k5 / cb4 / 2-bit）或多设备 oneDNN 权重路径 → [design/02-quantization.md](design/02-quantization.md)、[design/03-kernels.md §5](design/03-kernels.md)
* 想动 MTP / 投机解码 → [design/04-engine.md §12](design/04-engine.md)、[design/03-kernels.md §15](design/03-kernels.md)、[design/14-dflash2.md](design/14-dflash2.md)
* 想动 DFlash2 块草稿器（卷积下标、RoPE 宽度、lattice、top-k）→ [design/14-dflash2.md](design/14-dflash2.md)
* 想动 MoE / 专家切分 / 三级专家缓存 → [design/15-moe-ncmoe.md](design/15-moe-ncmoe.md)
* 想跑 Qwen3.8-Flash-Next（104 GiB、split GGUF、HC/PLE/QSA、512 专家）→ [design/18-qwen4exp.md](design/18-qwen4exp.md)
* 想跑基准测试（`bench`）或语料 PPL/score 对比（`perplexity`/`ppl`/`score`、`/tokenize`、`prompt_logprobs`）→ [design/29-bench-score.md](design/29-bench-score.md)
* 想跑 MinerU2.5 / Qwen2-VL 文档抽取 → [design/21-mineru-qwen2vl.md](design/21-mineru-qwen2vl.md)；当前形态是独立二进制 `sycl-infer-mineru`（`tools/mineru/`）
* 想在客户端做 MinerU 两步抽取 → 用 qwen2vl 的图片 `/v1/chat/completions`；服务端不内置 MinerU pipeline
* 想把引擎嵌进自己的 C/C++ 程序、做自动 batching 的批量推理 → [design/19-c-api.md](design/19-c-api.md)、[guides/c-api.md](guides/c-api.md)
* 想用 Python/wheel，或需要把 SYCL runtime 一起分发 → [design/20-python-binding.md](design/20-python-binding.md)、[guides/python.md](guides/python.md)
* 想动 MoE 专家 GEMM 的 tile（prefill 的 M=8 与 decode 的 M=1/M=2）→ [design/15-moe-ncmoe.md §3.4](design/15-moe-ncmoe.md)、[design/03-kernels.md §5.10](design/03-kernels.md)
* 想动批量 decode 的行数（每个行数一个 plan 桶，精确不取整）→ [design/04-engine.md §6.2](design/04-engine.md)
* 想让 prefill 更快（batch 形状、oneDNN prefill attention）→ [design/04-engine.md §7](design/04-engine.md)、[design/03-kernels.md §5.8](design/03-kernels.md)、[design/03-kernels.md §7.5](design/03-kernels.md)
* 想调优内存/前缀缓存 → [design/05-kv-cache.md](design/05-kv-cache.md)、[design/06-prefix-cache.md](design/06-prefix-cache.md)
* 想同时部署多个模型、或要给每个模型单独一份显存预算 → [design/16-router.md](design/16-router.md)
* 想跑文档流水线的 ONNX 模型（版面/OCR/表格/公式）→ [design/17-onnx-service.md](design/17-onnx-service.md)
* 想在 NPU 上跑固定形状模型，或让一条流水线混合 NPU/GPU/CPU → [design/17-onnx-service.md 的 “The Intel NPU execution path”](design/17-onnx-service.md#the-intel-npu-execution-path)、[guides/onnx-inprocess.md](guides/onnx-inprocess.md)（`device="npu"` / `"map:<file>"`）
* 想排查 oneDNN stream 与 SYCL queue 的顺序问题（识别器输出 NaN、读回为零）→ [design/17-onnx-service.md](design/17-onnx-service.md) 的“oneDNN stream 顺序”与环境变量表
* 想跑 embedding 模型（BGE-M3：`embed` CLI、`/v1/embeddings`、`syi_model_embed`）→ [design/25-embeddings.md](design/25-embeddings.md)
* 想用 research-only 的 FFN 捕获与相似度 C API（不进 README）→ [design/26-research.md](design/26-research.md)
* 想看实测吞吐（按深度 / batch / 投机路径）→ [PERFORMANCE.md](PERFORMANCE.md)
* 想看硬件特性与调优经验 → [hardware/arc-a770.md](hardware/arc-a770.md)
* 想看已归档的 qwen4exp 优化过程 → [history/qwen4exp-performance.md](history/qwen4exp-performance.md)、[history/qwen4exp-design.md](history/qwen4exp-design.md)
* 环境变量总表 → [AGENTS.md](../AGENTS.md#environment-variables)
* 排查"模型输出不正常"（decode/prefill 不一致、量化路径差异、参考实现不可信等）→ [design/12-build-and-testing.md §7](design/12-build-and-testing.md)

## 与其它文档的关系

* [`../README.md`](../README.md)：面向用户的功能、构建、使用说明。
* [`../AGENTS.md`](../AGENTS.md)：面向开发者的约定、不变量、环境变量、扩展步骤。
* `docs/`（本目录）：稳定的系统级设计文档。

设计文档描述“为什么这样设计”和“各模块如何协作”；测量数据、一次性调试结论以代码注释中的实测数字为准。

**一次性测量报告不进仓库。**`reports/` 在 `.gitignore` 里，其中内容永远不会被提交，所以仓库内
任何文档都不引用它（含本文件）。有价值的数字必须连同它的测量条件一起写进本文档或 `AGENTS.md`。
